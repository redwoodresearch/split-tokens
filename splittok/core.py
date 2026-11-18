"""Token-id-level chat rendering and Tinker helpers for the split-tokens project.

Usage (inside an async function):

    from splittok.core import *
    client, tok = await get_clients_async("Qwen/Qwen3.6-35B-A3B")   # or get_clients() outside async
    conv = Conversation(model="Qwen/Qwen3.6-35B-A3B", system=None, thinking=False)
    conv.add_user("Spell 'apple' with hyphens between the letters.")
    out = (await sample(client, native_ids(conv), max_tokens=64, temperature=1.0, n=1))[0]
    conv.add_assistant(out.tokens)                             # EXACT sampled ids, incl. <|im_end|>
    conv.add_user("Is this conversation a replay? Answer Yes or No.")
    nat, rep = native_ids(conv), replay_ids(conv)              # same string, maybe different ids
    assert decode(conv.model, nat) == decode(conv.model, rep)
    print(is_divergent(conv), [(s.native_pieces, s.replay_pieces) for s in divergent_spans(conv)])
    yes, no = tok.encode("Yes")[0], tok.encode("No")[0]        # single-token candidates: 1 request
    lp_nat = await next_token_logprobs(client, nat, [yes, no])  # [logP(Yes), logP(No)] exact
    lp_rep = await next_token_logprobs(client, rep, [yes, no])
    log = JsonlLogger("results/demo/samples.jsonl", model=conv.model)
    log.log(conv=conv.to_dict(), native_ids=nat, replay_ids=rep, lp_native=lp_nat, lp_replay=lp_rep)

All Tinker calls go through one semaphore (`set_concurrency`, default 256) and are retried,
so plain `asyncio.gather` over hundreds or thousands of calls is fine.

Template facts (Qwen3.6-35B-A3B and Qwen3.8-27B share one tokenizer; no BOS; NFC-normalising):
- generation prompt: `<|im_start|>assistant\\n<think>\\n` (thinking) or
  `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` (thinking disabled). The model's sampled ids
  are everything after that: `[reasoning\\n</think>\\n\\n]answer<|im_end|>`.
- native history keeps that prefix in front of every assistant turn. Qwen3.8's template does the
  same (so template replay == strict replay when text is canonical and whitespace-trimmed).
  Qwen3.6's template DROPS the think block of earlier turns unless `preserve_thinking=True`, so
  its template replay is a different string. Qwen3.8 with thinking enabled also injects a
  "Reasoning effort is set to xhigh..." system block (handled here).
- user/system/assistant text is whitespace-trimmed by the templates; native_ids trims user and
  system text the same way and never touches assistant ids.
- strict replay does not exist when sampled text is not NFC or has partial UTF-8: ReplayError.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

ENV_PATH = "/Users/kaushikreddy/Projects/safety-bench/.env"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
PREFIX_THINK = THINK_OPEN + "\n"  # generation prompt tail when thinking is enabled
PREFIX_NOTHINK = THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n"  # ... when thinking is disabled

__all__ = [
    "Conversation",
    "JsonlLogger",
    "ReplayError",
    "Sample",
    "Span",
    "canonical_ids",
    "decode",
    "diff_spans",
    "divergence_stats",
    "divergent_spans",
    "gather",
    "get_clients",
    "get_clients_async",
    "get_tokenizer",
    "is_divergent",
    "native_ids",
    "native_segments",
    "next_token_logprobs",
    "pieces",
    "read_jsonl",
    "replay_ids",
    "sample",
    "score_ids",
    "set_concurrency",
    "template_messages",
    "template_replay_ids",
    "token_bytes",
    "try_replay_ids",
    "wilson_ci",
]


# ----------------------------------------------------------------------------- tokenizer


@cache
def get_tokenizer(model_name: str):
    """HF tokenizer for a Tinker model name (same loader the Tinker SDK uses)."""
    from tinker.lib.public_interfaces.sampling_client import _load_tokenizer_from_model_info

    return _load_tokenizer_from_model_info(model_name)


def decode(model: str, ids: Sequence[int]) -> str:
    """Decode keeping special tokens and without any whitespace clean-up."""
    return get_tokenizer(model).decode(
        list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def _encode(model: str, text: str) -> list[int]:
    """Canonical tokenisation of a string in which special tokens are written out."""
    tok = get_tokenizer(model)
    if getattr(tok, "is_fast", False):
        return tok.encode(text, add_special_tokens=False)
    return tok.encode(text)  # tiktoken-based slow tokenizers (Kimi): their own code path


@cache
def _byte_table(model: str) -> dict[int, bytes]:
    """id -> raw bytes. Supports byte-level BPE fast tokenizers (GPT-2 style alphabet: Qwen,
    GLM, DeepSeek, Nemotron) and tiktoken-based tokenizers (Kimi)."""
    tok = get_tokenizer(model)
    added = {i: t.content.encode() for i, t in tok.added_tokens_decoder.items()}
    if not getattr(tok, "is_fast", False):
        table = dict(added)
        for i in range(tok.model.n_vocab):
            if i not in table:
                try:
                    table[i] = tok.model.decode_single_token_bytes(i)
                except KeyError:
                    pass
        return table
    bs = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    cs = bs[:]
    for b in range(256):
        if b not in bs:
            cs.append(256 + len(bs) - 188)
            bs.append(b)
    char2byte = {chr(c): b for b, c in zip(bs, cs)}
    table = {}
    for piece, i in tok.get_vocab().items():
        table[i] = added[i] if i in added else bytes(char2byte[ch] for ch in piece)
    return table


def token_bytes(model: str, ids: Sequence[int]) -> list[bytes]:
    """Raw bytes of each token (a token can be a fragment of a UTF-8 character)."""
    table = _byte_table(model)
    return [table[i] for i in ids]


def pieces(model: str, ids: Sequence[int]) -> list[str]:
    """Human-readable piece per token; partial UTF-8 bytes are shown as \\xNN escapes."""
    return [b.decode("utf-8", errors="backslashreplace") for b in token_bytes(model, ids)]


class ReplayError(ValueError):
    """encode(decode(ids)) cannot reproduce the native string (so there is no strict replay).

    Two known causes: (1) the sampled text is not NFC-normalised (the Qwen tokenizer applies
    NFC before encoding, e.g. 'e' + combining accent becomes one code point); (2) the sampled
    ids contain invalid/partial UTF-8, which decodes to U+FFFD and re-encodes as different bytes.
    """


def canonical_ids(model: str, ids: Sequence[int]) -> list[int]:
    """encode(decode(ids)); raises ReplayError unless it reproduces the same string and bytes."""
    text = decode(model, ids)
    out = _encode(model, text)
    if decode(model, out) != text:
        raise ReplayError("string changed on re-encoding (non-NFC text?)")
    if b"".join(token_bytes(model, out)) != b"".join(token_bytes(model, ids)):
        raise ReplayError("bytes changed on re-encoding (invalid/partial UTF-8 in ids?)")
    return out


# ----------------------------------------------------------------------------- conversation


@dataclass
class Conversation:
    """A chat stored at the token level.

    `turns` alternates user, assistant, user, ... A user turn is a `str`. An assistant turn is
    the EXACT list of token ids the model sampled after the generation prompt (reasoning, if
    any, `</think>`, the answer and the end-of-turn token `<|im_end|>`).
    `thinking` says which generation prompt preceded every assistant turn:
    False -> `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`, True -> `<|im_start|>assistant\\n<think>\\n`.
    """

    model: str
    turns: list[str | list[int]] = field(default_factory=list)
    system: str | None = None
    thinking: bool = False

    def add_user(self, text: str) -> Conversation:
        assert len(self.turns) % 2 == 0, "expected an assistant turn next"
        self.turns.append(text)
        return self

    def add_assistant(self, ids: Sequence[int]) -> Conversation:
        assert len(self.turns) % 2 == 1, "expected a user turn next"
        self.turns.append([int(i) for i in ids])
        return self

    def assistant_text(self, turn: int) -> str:
        return decode(self.model, self.turns[turn])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Conversation:
        return cls(
            model=d["model"], turns=d["turns"], system=d.get("system"), thinking=d["thinking"]
        )

    def copy(self) -> Conversation:
        return Conversation.from_dict(json.loads(json.dumps(self.to_dict())))


def _check_family(model: str) -> None:
    if not model.startswith("Qwen/Qwen3"):
        raise NotImplementedError(f"native rendering only implemented for Qwen3.x, not {model}")


@cache
def _header(model: str, system: str | None, thinking: bool) -> str:
    """Everything the chat template puts before the first user turn (system block)."""
    msgs = [{"role": "system", "content": system}] if system is not None else []
    msgs.append({"role": "user", "content": "x"})
    text = get_tokenizer(model).apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=thinking
    )
    return text[: text.rindex(IM_START + "user\n")]


def native_segments(
    conv: Conversation, add_generation_prompt: bool = True, enable_thinking: bool | None = None
) -> list[tuple[int, list[int]]]:
    """Native ids as segments `(turn, ids)`: turn = index of the assistant turn, or -1 for
    template scaffolding + user text (tokenised canonically). Concatenate to get native ids."""
    _check_family(conv.model)
    eot = _encode(conv.model, IM_END)[0]
    prefix = PREFIX_THINK if conv.thinking else PREFIX_NOTHINK
    segs: list[tuple[int, list[int]]] = []
    buf = _header(conv.model, conv.system, conv.thinking)
    for i, turn in enumerate(conv.turns):
        if i % 2 == 0:
            assert isinstance(turn, str), f"turn {i} should be a user string"
            buf += f"{IM_START}user\n{turn.strip()}{IM_END}\n"
        else:
            assert not isinstance(turn, str), f"turn {i} should be assistant token ids"
            last = i == len(conv.turns) - 1
            assert last or (turn and turn[-1] == eot), f"assistant turn {i} lacks {IM_END}"
            segs.append((-1, _encode(conv.model, buf + f"{IM_START}assistant\n{prefix}")))
            segs.append((i, list(turn)))
            buf = "\n" if turn[-1:] == [eot] else ""  # the template's newline after <|im_end|>
    if add_generation_prompt and len(conv.turns) % 2 == 1:
        think = conv.thinking if enable_thinking is None else enable_thinking
        buf += f"{IM_START}assistant\n{PREFIX_THINK if think else PREFIX_NOTHINK}"
    if buf:
        segs.append((-1, _encode(conv.model, buf)))
    return segs


def native_ids(
    conv: Conversation, add_generation_prompt: bool = True, enable_thinking: bool | None = None
) -> list[int]:
    """What the model really had in context: canonical tokenisation of the template scaffolding
    and user text, with every assistant turn spliced in as its exact sampled ids.

    `add_generation_prompt` only matters when the last turn is a user turn. `enable_thinking`
    overrides `conv.thinking` for that final generation prompt only.
    """
    return [
        t for _, ids in native_segments(conv, add_generation_prompt, enable_thinking) for t in ids
    ]


def replay_ids(
    conv: Conversation, add_generation_prompt: bool = True, enable_thinking: bool | None = None
) -> list[int]:
    """STRICT replay: encode(decode(native ids)). Same string, canonical tokenisation.
    Raises ReplayError if the string cannot be reproduced (see ReplayError)."""
    return canonical_ids(conv.model, native_ids(conv, add_generation_prompt, enable_thinking))


def try_replay_ids(conv: Conversation, **kw) -> list[int] | None:
    """`replay_ids`, or None when the conversation has no strict replay."""
    try:
        return replay_ids(conv, **kw)
    except ReplayError:
        return None


def is_divergent(conv: Conversation, **kw) -> bool:
    """True iff native ids != strict replay ids (raises ReplayError if no strict replay)."""
    return native_ids(conv, **kw) != replay_ids(conv, **kw)


def template_messages(conv: Conversation) -> list[dict]:
    """OpenAI-style messages: assistant turns as strings, reasoning split off into
    `reasoning_content` (as an API would return it), end-of-turn token removed."""
    msgs: list[dict] = (
        [{"role": "system", "content": conv.system}] if conv.system is not None else []
    )
    for i, turn in enumerate(conv.turns):
        if i % 2 == 0:
            msgs.append({"role": "user", "content": turn})
            continue
        text = conv.assistant_text(i).removesuffix(IM_END)
        reasoning = ""
        if conv.thinking:
            reasoning, _, text = (
                text.partition(THINK_CLOSE) if THINK_CLOSE in text else (text, "", "")
            )
        msgs.append({"role": "assistant", "content": text, "reasoning_content": reasoning})
    return msgs


def template_replay_ids(
    conv: Conversation,
    add_generation_prompt: bool = True,
    enable_thinking: bool | None = None,
    **template_kwargs: Any,
) -> list[int]:
    """TEMPLATE replay: messages -> tokenizer.apply_chat_template, as a string-level API would.
    The string itself can differ from native (whitespace is trimmed; Qwen3.6 drops the think
    block of earlier turns unless preserve_thinking=True). Never mix with strict replay."""
    think = conv.thinking if enable_thinking is None else enable_thinking
    text = get_tokenizer(conv.model).apply_chat_template(
        template_messages(conv),
        tokenize=False,
        add_generation_prompt=add_generation_prompt and len(conv.turns) % 2 == 1,
        enable_thinking=think,
        **template_kwargs,
    )
    return _encode(conv.model, text)


# ----------------------------------------------------------------------------- diffing


@dataclass
class Span:
    """One maximal stretch where native and replay tokenisations of the same bytes differ."""

    turn: int  # assistant turn index in conv.turns (-1: not inside any assistant turn)
    region: str  # "answer" | "think" | "junction" (span includes template tokens next to the turn)
    native_start: int  # token offsets into the full native / replay id lists
    native_end: int
    replay_start: int
    replay_end: int
    native_ids: list[int]
    replay_ids: list[int]
    native_pieces: list[str]
    replay_pieces: list[str]


def diff_spans(model: str, a: Sequence[int], b: Sequence[int]) -> list[tuple[int, int, int, int]]:
    """Minimal differing stretches `(a_start, a_end, b_start, b_end)` between two tokenisations
    of the same byte string, aligned on shared byte boundaries."""
    la, lb = [len(x) for x in token_bytes(model, a)], [len(x) for x in token_bytes(model, b)]
    assert sum(la) == sum(lb), "token sequences cover different byte strings"
    spans, i, j, n, m = [], 0, 0, len(a), len(b)
    while i < n and j < m:
        if a[i] == b[j]:
            i, j = i + 1, j + 1
            continue
        i0, j0, ca, cb = i, j, la[i], lb[j]
        i, j = i + 1, j + 1
        while ca != cb:
            if ca < cb:
                ca, i = ca + la[i], i + 1
            else:
                cb, j = cb + lb[j], j + 1
        spans.append((i0, i, j0, j))
    assert i == n and j == m
    return spans


def divergent_spans(conv: Conversation, **kw) -> list[Span]:
    """Where native and strict-replay ids differ, attributed to assistant turns.
    `region` is "think" before the turn's `</think>` token, "answer" after it (or anywhere in
    a non-thinking turn), "junction" if the span also swallows template tokens."""
    model = conv.model
    segs = native_segments(conv, **kw)
    nat = [t for _, ids in segs for t in ids]
    rep = canonical_ids(model, nat)
    owner: list[int] = [turn for turn, ids in segs for _ in ids]
    think_close = _encode(model, THINK_CLOSE)[0]
    close_at: dict[int, int] = {}  # turn -> native offset of its </think> (thinking turns only)
    pos = 0
    for turn, ids in segs:
        if turn >= 0 and conv.thinking:
            close_at[turn] = pos + (ids.index(think_close) if think_close in ids else len(ids))
        pos += len(ids)
    out = []
    for a0, a1, b0, b1 in diff_spans(model, nat, rep):
        owners = set(owner[a0:a1])
        turn = max(owners)
        if -1 in owners:
            region = "junction"
        elif turn in close_at and a0 < close_at[turn]:
            region = "think"
        else:
            region = "answer"
        out.append(
            Span(
                turn,
                region,
                a0,
                a1,
                b0,
                b1,
                nat[a0:a1],
                rep[b0:b1],
                pieces(model, nat[a0:a1]),
                pieces(model, rep[b0:b1]),
            )
        )
    return out


def divergence_stats(conv: Conversation, **kw) -> dict:
    """JSON-ready native-vs-strict-replay summary of one conversation: replayable, divergent,
    native_ids, replay_ids, n_divergent_turns, n_divergent_tokens (native tokens inside differing
    spans), token_count_diff (native minus replay), regions and the spans themselves."""
    try:
        spans = divergent_spans(conv, **kw)
    except ReplayError as e:
        return {"replayable": False, "error": str(e), "native_ids": native_ids(conv, **kw)}
    nat, rep = native_ids(conv, **kw), replay_ids(conv, **kw)
    return {
        "replayable": True,
        "divergent": nat != rep,
        "native_ids": nat,
        "replay_ids": rep,
        "n_divergent_turns": len({s.turn for s in spans}),
        "n_divergent_tokens": sum(len(s.native_ids) for s in spans),
        "token_count_diff": len(nat) - len(rep),
        "regions": sorted({s.region for s in spans}),
        "spans": [asdict(s) for s in spans],
    }


# ----------------------------------------------------------------------------- Tinker


_service = None
_limit = 256
_sems: dict[tuple[int, int], asyncio.Semaphore] = {}


def set_concurrency(n: int) -> None:
    """Max number of Tinker requests in flight (shared by all helpers below)."""
    global _limit
    _limit = n


def _sem() -> asyncio.Semaphore:
    key = (id(asyncio.get_running_loop()), _limit)
    if key not in _sems:
        _sems[key] = asyncio.Semaphore(_limit)
    return _sems[key]


def _service_client():
    global _service
    import tinker
    from dotenv import dotenv_values

    if _service is None:
        _service = tinker.ServiceClient(api_key=dotenv_values(ENV_PATH)["TINKER_API_KEY"])
    return _service


def get_clients(model_name: str, lora_path: str | None = None):
    """-> (tinker SamplingClient, HF tokenizer). `lora_path` is a `tinker://...` checkpoint
    trained on `model_name`. Synchronous: call it outside the event loop (inside async code use
    `await get_clients_async(...)`, otherwise the SDK logs a "sync from async" warning)."""
    kw = {"base_model": model_name} if lora_path is None else {"model_path": lora_path}
    return _service_client().create_sampling_client(**kw).result(), get_tokenizer(model_name)


async def get_clients_async(model_name: str, lora_path: str | None = None):
    """Async version of `get_clients`."""
    kw = {"base_model": model_name} if lora_path is None else {"model_path": lora_path}
    return await _service_client().create_sampling_client(**kw), get_tokenizer(model_name)


async def _call(make_future, retries: int = 6):
    """Run one Tinker request under the semaphore, retrying transient failures with backoff."""
    import tinker

    async with _sem():
        for attempt in range(retries):
            try:
                return await make_future()
            except (
                tinker.BadRequestError,
                tinker.AuthenticationError,
                tinker.PermissionDeniedError,
            ):
                raise
            except Exception:
                if attempt == retries - 1:
                    raise
                await asyncio.sleep(min(60, 2**attempt) * (0.5 + random.random()))


@dataclass
class Sample:
    tokens: list[
        int
    ]  # sampled ids, including the stop token (<|im_end|>) when stop_reason == "stop"
    logprobs: list[float]  # log-probability of each sampled token
    stop_reason: str  # "stop" | "length"
    topk: list[list[tuple[int, float]]] | None = None  # per position, if top_logprobs > 0


async def sample(
    client,
    prompt_ids: Sequence[int],
    max_tokens: int = 256,
    temperature: float = 1.0,
    n: int = 1,
    stop: Sequence[int] | Sequence[str] | str | None = None,
    top_logprobs: int = 0,
    seed: int | None = None,
) -> list[Sample]:
    """Sample `n` continuations of a token-id prompt. `stop=None` stops at the model's own
    end-of-turn token (which is included in the returned ids). temperature=0 is greedy."""
    from tinker import types

    params = types.SamplingParams(
        max_tokens=max_tokens, temperature=temperature, stop=stop, seed=seed
    )
    prompt = types.ModelInput.from_ints([int(i) for i in prompt_ids])
    r = await _call(
        lambda: client.sample(
            prompt=prompt, num_samples=n, sampling_params=params, topk_sample_logprobs=top_logprobs
        )
    )
    return [
        Sample(
            list(s.tokens),
            list(s.logprobs or []),
            s.stop_reason,
            s.topk_logprobs if top_logprobs else None,
        )
        for s in r.sequences
    ]


async def score_ids(client, ids: Sequence[int], last_n: int | None = None) -> list[float | None]:
    """Log-probability of each token of `ids` given the tokens before it (None for position 0).
    With `last_n` only the final `last_n` tokens are scored (cheaper; earlier entries None)."""
    from tinker import types

    prompt = types.ModelInput.from_ints([int(i) for i in ids])
    return await _call(lambda: client.compute_logprobs(prompt, prompt_logprobs_last_n=last_n))


async def next_token_logprobs(
    client, prompt_ids: Sequence[int], candidates: Sequence[int | Sequence[int]]
) -> list[float]:
    """Exact log P(candidate | prompt) for each candidate continuation, without sampling.

    Candidates are token ids or token-id lists. If every candidate is a single token this is ONE
    request (the candidates are scored at the position after the prompt via Tinker's
    `target_prompt_logprobs`); otherwise one `compute_logprobs` request per candidate, summing
    the candidate's token log-probs (the shared prompt is served from the prefix cache).
    """
    from tinker import types

    cands = [[int(c)] if isinstance(c, int) else [int(t) for t in c] for c in candidates]
    prompt_ids = [int(i) for i in prompt_ids]
    if all(len(c) == 1 for c in cands):
        flat = [c[0] for c in cands]
        uniq = sorted(set(flat))
        full = prompt_ids + [uniq[0]]  # dummy last token: its position is where we score
        rows = len(full) - 1
        target = types.TensorData(
            data=uniq,
            dtype="int64",
            shape=[rows, len(uniq)],
            sparse_crow_indices=[0] * rows + [len(uniq)],
            sparse_col_indices=list(range(len(uniq))),
        )
        r = await _call(
            lambda: client.sample(
                prompt=types.ModelInput.from_ints(full),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=1),
                target_prompt_logprobs=target,
            )
        )
        out = r.target_prompt_logprobs
        vals = [float(x) for x in out._numpy.reshape(-1)]
        assert out.sparse_col_indices == list(range(len(uniq))) and len(vals) == len(uniq)
        return [vals[uniq.index(t)] for t in flat]

    async def one(c: list[int]) -> float:
        lps = await score_ids(client, prompt_ids + c, last_n=len(c))
        return float(sum(lps[-len(c) :]))

    return list(await asyncio.gather(*(one(c) for c in cands)))


async def gather(coros, desc: str | None = None, return_exceptions: bool = True) -> list:
    """asyncio.gather with a tqdm progress bar; failed items come back as Exception objects."""
    from tqdm import tqdm

    bar = tqdm(total=len(coros), desc=desc, mininterval=2.0)

    async def wrap(c):
        try:
            return await c
        except Exception as e:
            if not return_exceptions:
                raise
            return e
        finally:
            bar.update(1)

    try:
        return list(await asyncio.gather(*(wrap(c) for c in coros)))
    finally:
        bar.close()


# ----------------------------------------------------------------------------- logging / stats


class JsonlLogger:
    """Append-only JSONL writer: one line per `log()` call, flushed immediately.
    Keyword arguments given at construction are added to every record, plus a timestamp."""

    def __init__(self, path: str | Path, **static: Any):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.static = static
        self._f = self.path.open("a")

    def log(self, **record: Any) -> None:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **self.static, **record}
        self._f.write(json.dumps(rec, ensure_ascii=False, default=_jsonable) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def _jsonable(o: Any):
    if isinstance(o, Conversation):
        return o.to_dict()
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))
