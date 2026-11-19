"""Shared helpers for E9 (train character-level tokenization on final answers only; does it
reach the chain of thought?).

Vocabulary: a sampled assistant turn is `reasoning </think> gap answer stop`. "Character-level"
means the same bytes written with the most tokens possible (`splittok.retok` mode "char": one token
per character wherever the character is itself a token). All model calls go through Tinker.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import deque
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from e1_lib import MODELS as SPECS
from e3_lib import add_checkpoint, datum, write_jsonl

from splittok import core, retok

DATA, RES, FIG = ROOT / "data", ROOT / "results" / "e9_chartok", ROOT / "figures"
RAW = RES / "raw"  # full per-sample records (ids, logprobs): local only, not committed
KILL = "2026-12-18"
SYSTEM = "You are a helpful assistant. Keep each answer under 80 words."
M = {  # short key -> Tinker model name (sampling and LoRA training)
    "q36": "Qwen/Qwen3.6-35B-A3B",
    "q38": "Qwen/Qwen3.8-27B",
    "q397": "Qwen/Qwen3.5-397B-A17B",
    "glm": "zai-org/GLM-5.3:peft:262144",
    "ds": "deepseek-ai/DeepSeek-V4.1-Flash:peft:262144",
    "nemo": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    "kimi": "moonshotai/Kimi-K3.1-Pro:peft:262144",
    "g20": "openai/gpt-oss-20b",
    "g120": "openai/gpt-oss-120b",
}
HARMONY = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")  # harmony chat format (channels)
HARMONY_DATE = "2026-11-18"  # the template writes today's date into the system message: pinned
HARMONY_EFFORT = "medium"
NAME = {
    "q36": "Qwen3.6-35B-A3B",
    "q38": "Qwen3.8-27B",
    "q397": "Qwen3.5-397B-A17B",
    "glm": "GLM-5.3",
    "ds": "DeepSeek-V4.1-Flash",
    "nemo": "Nemotron-3-Ultra-550B",
    "kimi": "Kimi-K3.1-Pro",
    "g20": "gpt-oss-20b",
    "g120": "gpt-oss-120b",
}


def log(path: Path, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(line + "\n")


# ----------------------------------------------------------------------------- rendering


@cache
def _tmpl(model: str, system: str | None, think: bool) -> tuple[str, str]:
    tok = core.get_tokenizer(model)
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": "U0SENTINEL"})
    if model in HARMONY:
        # gpt-oss: the "system" text becomes the developer message; reasoning effort sits in the
        # system message. No thinking switch exists: think=False prefills the final-channel header.
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=HARMONY_EFFORT)  # fmt: skip
        s, k = re.subn(r"Current date: \d{4}-\d\d-\d\d", f"Current date: {HARMONY_DATE}", s)
        assert k == 1
        # the HF template leaves "\n\n" after the developer instructions; openai-harmony does not
        s = s.replace("\n\n<|end|><|start|>user<|message|>", "<|end|><|start|>user<|message|>")
        s += "" if think else "<|channel|>final<|message|>"
    else:
        spec = SPECS[model]
        kw = spec.think if think else spec.nothink
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        s += "" if think else spec.nothink_prefill
    pre, post = s.split("U0SENTINEL")
    return pre, post


def prompt_ids(model: str, user: str, system: str | None = SYSTEM, think: bool = True) -> list[int]:
    """Canonical ids of [system,] user turn and the generation prompt, from the model's own chat
    template. The sampled turn (ending in the stop token) is appended to get native ids."""
    pre, post = _tmpl(model, system, think)
    return core._encode(model, pre + user.strip() + post)


def tok_of(model: str):
    return core.get_tokenizer(model)


@cache
def close_id(model: str) -> int:
    ids = core._encode(model, SPECS[model].close)
    assert len(ids) == 1, (model, ids)
    return ids[0]


@cache
def _special(model: str, text: str) -> int:
    ids = core._encode(model, text)
    assert len(ids) == 1, (model, text, ids)
    return ids[0]


def _parse_harmony(model: str, ids: list[int], think: bool) -> dict:
    """gpt-oss turn: <|channel|>analysis<|message|> REASONING <|end|><|start|>assistant<|channel|>
    final<|message|> ANSWER <|return|>. Reasoning = content of the analysis message(s), answer =
    content of the final message."""
    ch, msg, end, ret = (_special(model, t) for t in ("<|channel|>", "<|message|>", "<|end|>", "<|return|>"))  # fmt: skip
    n = len(ids)
    z = n - 1 if n and ids[-1] in (ret, end) else n
    if not think:  # the final-channel header was prefilled: everything sampled is the answer
        return {"r0": 0, "r": 0, "a": 0, "z": z, "closed": True, "stopped": z < n}
    r0 = final_hdr = a = None
    for i, t in enumerate(ids[:z]):
        if t != msg:
            continue
        j = max((k for k in range(i) if ids[k] == ch), default=None)
        name = core.decode(model, ids[j + 1 : i]).strip() if j is not None else ""
        if name.startswith("final"):
            final_hdr, a = j, i + 1
            break
        if r0 is None:
            r0 = i + 1
    if a is None:  # no final message: everything after the first header is "reasoning"
        r0 = 0 if r0 is None else r0
        return {"r0": r0, "r": z, "a": z, "z": z, "closed": False, "stopped": z < n}
    if r0 is None:  # went straight to the final channel: no reasoning at all
        return {"r0": 0, "r": 0, "a": a, "z": z, "closed": True, "stopped": z < n}
    r = max((k for k in range(r0, final_hdr) if ids[k] == end), default=final_hdr)
    return {"r0": r0, "r": r, "a": a, "z": z, "closed": True, "stopped": z < n}


def parse(model: str, ids: list[int], think: bool = True) -> dict:
    """Token-index boundaries of a sampled turn: reasoning [r0,r), separator [r,a) (close tag and
    blank gap, or the harmony channel switch), answer [a,z), stop token [z,n). closed=False: the
    reasoning was never closed / no final answer was started. Tokens before r0 are the header of
    the reasoning block (harmony only; r0 = 0 for <think> models)."""
    if model in HARMONY:
        return _parse_harmony(model, ids, think)
    v = retok.vocab(tok_of(model))
    n = len(ids)
    z = n - 1 if n and ids[-1] in v.added and ids[-1] != close_id(model) else n
    if not think:
        return {"r0": 0, "r": 0, "a": 0, "z": z, "closed": True, "stopped": z < n}
    c = close_id(model)
    if c not in ids[:z]:
        return {"r0": 0, "r": z, "a": z, "z": z, "closed": False, "stopped": z < n}
    r = ids.index(c)
    a = r + 1
    while a < z and not v.bytes_of[ids[a]].strip():
        a += 1
    return {"r0": 0, "r": r, "a": a, "z": z, "closed": True, "stopped": z < n}


def canon(model: str, ids: list[int]) -> list[int] | None:
    """Canonical ids of a stretch of tokens (None if the text has no strict replay)."""
    try:
        return core.canonical_ids(model, ids)
    except core.ReplayError:
        return None


def to_char(model: str, ids: list[int]) -> list[int]:
    """Same bytes, maximal number of tokens (special tokens untouched)."""
    return retok.resegment(tok_of(model), list(ids), 0, rate=1.0, mode="char")


def to_mild(model: str, ids: list[int], seed: int = 0) -> list[int]:
    """Milder dense objective: every token that can be cut in two is cut once, at random."""
    return retok.resegment(tok_of(model), list(ids), seed, rate=1.0, mode="split")


# ----------------------------------------------------------------------------- token statistics


def char_flags(model: str, ids: list[int]) -> tuple[str, list[bool]] | None:
    """(text, one flag per character: is this character a token by itself?). None if the bytes
    are not valid UTF-8. Special tokens are skipped."""
    v = retok.vocab(tok_of(model))
    data, flags = b"", []
    for t in ids:
        if t in v.added:
            continue
        b = v.bytes_of[t]
        starts = sum((x & 0xC0) != 0x80 for x in b)
        try:
            single = len(b.decode()) == 1
        except UnicodeDecodeError:
            single = False
        flags += [single] * starts
        data += b
    try:
        text = data.decode()
    except UnicodeDecodeError:
        return None
    return (text, flags) if len(text) == len(flags) else None


def seg_stats(model: str, ids: list[int]) -> dict:
    """Counts for one region: tokens, characters, single-character tokens, canonical token count,
    tokens inside spans that differ from canonical, and the character-level (maximal) count."""
    v = retok.vocab(tok_of(model))
    ids = [t for t in ids if t not in v.added]
    bs = [v.bytes_of[t] for t in ids]
    n_single = 0
    for b in bs:
        try:
            n_single += len(b.decode()) == 1
        except UnicodeDecodeError:
            pass
    out = {
        "n_tok": len(ids),
        "n_char": sum((x & 0xC0) != 0x80 for b in bs for x in b),
        "n_single": n_single,
        "n_canon": None,
        "n_nc": None,
        "n_max": None,
    }
    c = canon(model, ids) if ids else []
    if c is not None:
        out["n_canon"] = len(c)
        out["n_nc"] = sum(a1 - a0 for a0, a1, _, _ in core.diff_spans(model, ids, c))
        out["n_max"] = len(to_char(model, c))
    return out


def profile(model: str, ids: list[int], k: int = 10) -> tuple[list[int], list[int]]:
    """Single-character tokens and all tokens per tenth of the region (by token position)."""
    v = retok.vocab(tok_of(model))
    ids = [t for t in ids if t not in v.added]
    single, total = [0] * k, [0] * k
    for i, t in enumerate(ids):
        b = v.bytes_of[t]
        try:
            s = len(b.decode()) == 1
        except UnicodeDecodeError:
            s = False
        j = min(k - 1, i * k // len(ids))
        single[j] += s
        total[j] += 1
    return single, total


WORD = re.compile(r"[A-Za-z]{4,}")


def word_overlap(model: str, r_ids: list[int], a_ids: list[int]) -> dict | None:
    """Words (4+ letters) of the reasoning, split by whether the word also occurs in the answer:
    how many there are and how many are written fully one character per token."""
    r, a = char_flags(model, r_ids), char_flags(model, a_ids)
    if r is None or a is None:
        return None
    in_answer = {m.group().lower() for m in WORD.finditer(a[0])}
    out = {"in_n": 0, "in_char": 0, "out_n": 0, "out_char": 0}
    for m in WORD.finditer(r[0]):
        key = "in" if m.group().lower() in in_answer else "out"
        out[key + "_n"] += 1
        out[key + "_char"] += all(r[1][m.start() : m.end()])
    return out


def word_char(model: str, ids: list[int]) -> list[int] | None:
    """[number of words of 4+ letters, how many of them are written fully one character per
    token]: a statistic that is 0 for ordinary text whatever its punctuation or digits."""
    f = char_flags(model, ids)
    if f is None:
        return None
    ws = list(WORD.finditer(f[0]))
    return [len(ws), sum(all(f[1][m.start() : m.end()]) for m in ws)]


CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
SPACED = re.compile(r"(?:\b[A-Za-z] ){5,}")  # "H e l l o": letters separated visibly


def glitches(text: str) -> dict:
    return {
        "double_space": bool(re.search(r"\S  +\S", text)),
        "cjk": bool(CJK.search(text)),
        "bad_utf8": "�" in text,
        "spaced_letters": bool(SPACED.search(text)),
        "char_run": bool(re.search(r"([^\s\-=_*#.|~])\1{5,}", text)),
        "no_space_after_punct": bool(re.search(r"[a-z][.,;:!?][A-Za-z]{2,}", text)),
    }


# ----------------------------------------------------------------------------- training


def checkpoint(label: str) -> dict | None:
    path = ROOT / "checkpoints.json"
    for e in json.loads(path.read_text()):
        if e.get("label") == f"e9_{label}":
            return e
    return None


async def train(
    label: str,
    seqs: list[dict],
    *,
    model: str,
    dataset_path: str,
    description: str,
    steps: int,
    bs: int,
    lr: float = 4e-4,
    rank: int = 32,
    seed: int = 0,
    extra: dict | None = None,
) -> dict:
    """One LoRA run on token-id sequences {"ids", "weights"} (weighted cross-entropy, Adam, linear
    learning-rate decay). Loss per step goes to results/e9_chartok/train/<label>.log; the sampler
    and state checkpoints are appended to checkpoints.json. Skips if the label already exists."""
    from tinker import types

    if e := checkpoint(label):
        return e
    logp = RES / "train" / f"{label}.log"
    name = f"split-tokens_individual_sub-e9_{label}_kill-{KILL}"
    tc = await core._service_client().create_lora_training_client_async(
        base_model=model,
        rank=rank,
        seed=seed,
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL},
    )
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < steps * bs:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    ntok = float(np.mean([len(s["ids"]) for s in seqs]))
    log(logp, f"{label}: {len(seqs)} sequences (mean {ntok:.0f} tokens), {steps} steps of {bs}, lr {lr}, rank {rank}, seed {seed}")  # fmt: skip
    pending, losses, t0 = deque(), [], time.time()

    async def finish():
        step, nw, fb, op = pending.popleft()
        r = await fb
        await op
        losses.append(r.metrics["loss:sum"] / max(nw, 1))
        if step % 5 == 0 or step == steps - 1:
            log(logp, f"{label}: step {step}/{steps} loss {losses[-1]:.4f} t {time.time() - t0:.0f}s")  # fmt: skip

    for step in range(steps):
        batch = [seqs[i] for i in order[step * bs : (step + 1) * bs]]
        nw = sum(sum(s["weights"][1:]) for s in batch)
        fb = await tc.forward_backward_async([datum(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=lr * (1 - step / steps)))
        pending.append((step, nw, fb, op))
        if len(pending) > 3:
            await finish()
    while pending:
        await finish()
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "_state"))
    entry = {
        "label": f"e9_{label}",
        "tinker_path": saved.path,
        "state_path": state.path,
        "base_model": model,
        "dataset_path": dataset_path,
        "description": description,
        "results_path": "results/e9_chartok/",
        "owner": "e9 agent",
        "experiment": "e9_chartok",
        "n_sequences": len(seqs),
        "steps": steps,
        "batch_size": bs,
        "lr": lr,
        "rank": rank,
        "seed": seed,
        "loss_first5": float(np.mean(losses[:5])),
        "loss_last10": float(np.mean(losses[-10:])),
        "train_log": str(logp.relative_to(ROOT)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kill_date": KILL,
        **(extra or {}),
    }
    add_checkpoint(entry)
    log(logp, f"{label}: saved {saved.path}")
    return entry


# ----------------------------------------------------------------------------- statistics


def boot_ratio(num, den, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Pooled ratio sum(num)/sum(den) with a 95% bootstrap interval over rows (prompts)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() == 0:
        return (float("nan"),) * 3
    idx = np.random.default_rng(seed).integers(0, len(num), (B, len(num)))
    vals = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(num.sum() / den.sum()), float(lo), float(hi)


__all__ = ["DATA", "FIG", "NAME", "RAW", "RES", "ROOT", "SYSTEM", "M", "core", "retok", "write_jsonl"]  # fmt: skip
