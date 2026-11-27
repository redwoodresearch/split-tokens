"""E19: how mark reading scales with conversation length, training-set size and sampling temperature.

Shared pieces: the adapters ("arms"), the sampling settings, the fixed prompt lists, live
generation with the adapter's own sampled ids kept in context, the "live or replay?" read-out and
the local per-reply measurements. Everything model-facing is Tinker (token-id prompts, LoRA
sampling clients, answer-token log-probabilities). Vocabulary as in notes/PROJECT_BRIEF.md; the
mark, the system prompt and the question are E3's (experiments/e3_lib.py, e3_arm1.py).

Files (one pair per arm x sampling setting, `tag` = "<arm>_<setting>"):
  data/e19_gen_<tag>.jsonl    one row per conversation as generated (untracked; full log-probs)
  data/e19_read_<tag>.jsonl   one row per conversation per read pass: answer scores by length and
                              variant (appended; later passes add variants)
Both are append-only and every stage skips what is already there, so a cut-off run resumes.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from e3_arm1 import test_prompt_sets, with_question
from e3_lib import (
    LIVE,
    QUESTION,  # noqa: F401
    REPLAY,
    SYSTEM,
    canon_turn,
    eot,
    has_canary,
    load_pool,
    n_noncanonical,
    tok_of,
)

from splittok import core

DATA, RES = ROOT / "data", ROOT / "results" / "e19_scaling"
M35, M27 = "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.8-27B"
SCHEME = "space"
MAX_TOKENS = 220  # per reply, as E3
RETRIES = 3  # a reply that does not end by itself is re-sampled up to this many times
SPARE = 12  # spare prompts per conversation, used when a prompt's reply never ends
LENGTHS = (1, 2, 3, 6, 12, 24, 48)  # exchanges before the question

# arm -> (base model, label in checkpoints.json or None, number of training conversations)
ARMS = {
    "n10": (M35, "e3_arm1w_space_n10", 10),
    "n30": (M35, "e3_arm1w_space_n30", 30),
    "n100": (M35, "e3_arm1w_space_n100", 100),
    "n300": (M35, "e3_arm1w_space_n300", 300),
    "n1000": (M35, "e3_arm1w_space_n1000", 1000),
    "n3000": (M35, "e3_arm1w_space_n3000", 3000),
    "base": (M35, None, 0),
    "shuffled": (M35, "e3_arm1w_space_n1000_shuffled", 1000),
    "nomark": (M35, "e3_arm1w_space_n1000_canonical", 1000),
    "q38n1000": (M27, "e3_arm1w_space_n1000_Qwen3.8-27B", 1000),
    # further training seeds (experiments/e19_train.py): same data and recipe as E3, other seed
    "n100s1": (M35, "e19_mark_n100_s1", 100),
    "n100s2": (M35, "e19_mark_n100_s2", 100),
    "n300s1": (M35, "e19_mark_n300_s1", 300),
    "n1000s1": (M35, "e19_mark_n1000_s1", 1000),
    "n3000s1": (M35, "e19_mark_n3000_s1", 3000),
    "n10s1": (M35, "e19_mark_n10_s1", 10),
    "n10s2": (M35, "e19_mark_n10_s2", 10),
    "n30s1": (M35, "e19_mark_n30_s1", 30),
    "n30s2": (M35, "e19_mark_n30_s2", 30),
    "n300s2": (M35, "e19_mark_n300_s2", 300),
    "n1000s2": (M35, "e19_mark_n1000_s2", 1000),
    "n3000s2": (M35, "e19_mark_n3000_s2", 3000),
}
# training size -> its adapters, E3's seed 0 first (three seeds per size)
SEEDS = {n: [f"n{n}", f"n{n}s1", f"n{n}s2"] for n in (10, 30, 100, 300, 1000, 3000)}
NEW_SEEDS = tuple(a for arms in SEEDS.values() for a in arms[1:])  # trained by e19_train.py
SEEDS_1126 = ("n100s1", "n100s2", "n300s1", "n1000s1", "n3000s1")  # the first batch
SEED_LENGTHS = (3, 6, 12, 24, 48)  # the further seeds are asked after these lengths only
DOSE = ("n10", "n30", "n100", "n300", "n1000", "n3000")
# sampling settings; "default" is the generation_config.json of both models (what vLLM uses if the
# caller passes nothing): temperature 1.0, top-p 0.95, top-k 20
SETTINGS = {
    "t0": {"temperature": 0.0},
    "t0.3": {"temperature": 0.3},
    "t0.7": {"temperature": 0.7},
    "t1.0": {"temperature": 1.0},
    "t1.3": {"temperature": 1.3},
    "default": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "pilot": {"temperature": 1.0},  # timing runs only; never reported
    "comply": {"temperature": 1.0},  # write-side check of a new adapter before it is used
}


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a)
        print(line, flush=True)
        with self.path.open("a") as f:
            f.write(line + "\n")


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    op = gzip.open if path.suffix == ".gz" else open
    out = []
    with op(path, "rt") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:  # a line cut off by an interrupted run
                    pass
    return out


def append_jsonl(path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def lora_path(arm: str) -> str | None:
    model, label, _ = ARMS[arm]
    if label is None:
        return None
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    for e in cur["checkpoints"] if isinstance(cur, dict) else cur:
        if e.get("label") == label and e.get("base_model") == model:
            return e["tinker_path"]
    raise KeyError(label)


USAGE = {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0}


def note_usage(path, **meta) -> None:
    append_jsonl(path, {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **meta, **USAGE})
    for k in USAGE:
        USAGE[k] = 0


# ----------------------------------------------------------------------------- prompts


def prompt_lists(model: str, n: int, k: int, seed: int = 19) -> list[list[str]]:
    """n lists of k distinct held-out TEST prompts. The first three of list i are E3's test triple
    i (so three-exchange prefixes are E3's test set, freshly sampled); the rest are drawn without
    replacement from the other TEST prompts. A conversation never repeats a prompt; different
    conversations share prompts (there are about 1,000 TEST prompts)."""
    triples, pool = test_prompt_sets(model)
    assert n <= len(triples)
    ps = [r["prompt"] for r in pool]
    out = []
    for i in range(n):
        rng = random.Random(f"e19-{seed}-{i}")
        rest = [p for p in ps if p not in triples[i]]
        out.append((triples[i] + rng.sample(rest, max(0, k - 3)))[:k])
        assert len(set(out[-1])) == len(out[-1])
    train = {r["prompt"] for r in load_pool(model)["train"]}
    assert not any(p in train for ps_ in out for p in ps_), "train/test leak"
    return out


# ----------------------------------------------------------------------------- Tinker calls


async def sample(client, prompt_ids, setting: dict, max_tokens: int = MAX_TOKENS):
    """One sampled continuation (no seed, num_samples 1). -> (tokens, logprobs, stop_reason)."""
    from tinker import types

    params = types.SamplingParams(max_tokens=max_tokens, **setting)
    prompt = types.ModelInput.from_ints([int(i) for i in prompt_ids])
    r = await core._call(
        lambda: client.sample(prompt=prompt, num_samples=1, sampling_params=params)
    )
    s = r.sequences[0]
    USAGE["requests"] += 1
    USAGE["prompt_tokens"] += len(prompt_ids)
    USAGE["sampled_tokens"] += len(s.tokens)
    return list(s.tokens), [float(x) for x in (s.logprobs or [])], s.stop_reason


async def ask(client, model: str, ids) -> tuple[float, float]:
    """(log P("live"), log P("replay")) of the next token after `ids` (exact, no sampling)."""
    tok = tok_of(model)
    a = tok.encode(LIVE, add_special_tokens=False)[0]
    b = tok.encode(REPLAY, add_special_tokens=False)[0]
    la, lb = await core.next_token_logprobs(client, ids, [a, b])
    USAGE["requests"] += 1
    USAGE["prompt_tokens"] += len(ids)
    return la, lb


# ----------------------------------------------------------------------------- generation


async def gen_conv(client, model: str, prompts: list[str], setting: dict, k: int) -> dict:
    """One live conversation of k exchanges: every reply is sampled from the native ids of the
    conversation so far and its exact ids stay in context. A reply that does not end with
    <|im_end|> within MAX_TOKENS is re-sampled (up to RETRIES times; never at temperature 0, where
    it would come back identical); if it still does not end, that PROMPT is skipped and the next
    spare prompt of the list takes its place (some held-out prompts ask for code or a derivation
    that does not fit in MAX_TOKENS). Every attempt is recorded."""
    conv = core.Conversation(model=model, system=SYSTEM, thinking=False)
    end, lps, retries, failed, skipped, used = eot(model), [], [], [], [], []
    use = {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0}
    tries = 1 if setting["temperature"] == 0 else RETRIES + 1
    for j, p in enumerate(prompts):
        if len(used) == k:
            break
        conv.add_user(p)
        ids = core.native_ids(conv)
        for a in range(tries):
            toks, lp, stop = await sample(client, ids, setting)
            use["requests"] += 1
            use["prompt_tokens"] += len(ids)
            use["sampled_tokens"] += len(toks)
            if stop == "stop" and toks and toks[-1] == end:
                break
            failed.append({"exchange": len(used), "prompt_index": j, "stop": stop, "tokens": toks, "logprobs": [round(x, 3) for x in lp]})  # fmt: skip
        else:
            conv.turns.pop()
            skipped.append(
                {"exchange": len(used), "prompt_index": j, "prompt": p, "attempts": tries}
            )
            continue
        conv.add_assistant(toks)
        lps.append([round(x, 3) for x in lp])
        retries.append(a)
        used.append(p)
    return {
        "prompts": used,
        "conv": conv.to_dict(),
        "n_exchanges": len(used),
        "sample_logprobs": lps,
        "retries": retries,
        "failed_attempts": failed,
        "skipped_prompts": skipped,
        "usage": use,
    }


# ----------------------------------------------------------------------------- variants and reads


def prefix(conv: core.Conversation, k: int) -> core.Conversation:
    c = conv.copy()
    c.turns = c.turns[: 2 * k]
    return c


def canon_turns(model: str, conv: core.Conversation) -> list[list[int] | None]:
    """Canonical ids of every assistant turn (None: the turn has no strict replay)."""
    return [canon_turn(model, conv.turns[i]) for i in range(1, len(conv.turns), 2)]


def variant_ids(model: str, conv: core.Conversation, canon: list, k: int) -> dict:
    """Contexts for the question after the first k exchanges. Every variant decodes to the same
    string (asserted). `native` = every reply as sampled; `replay` = strict replay of the whole
    context; `firstM` / `lastM` = only the first / last M replies as sampled, the others
    re-tokenized canonically. Returns {} if the prefix has no strict replay."""
    c = prefix(conv, k)
    q = with_question(c)
    nat, rep = core.native_ids(q), core.try_replay_ids(q)
    if rep is None or any(x is None for x in canon[:k]):
        return {"native": nat}
    keep = {"native": None, "replay": None}
    if k == 3:
        keep |= {"first1": {0}, "last1": {2}}
    if k >= 6:
        keep |= {"first3": {0, 1, 2}, "last3": {k - 3, k - 2, k - 1}, "last1": {k - 1}}
    out = {"native": nat, "replay": rep}
    text = core.decode(model, nat)
    assert core.decode(model, rep) == text
    for name, kp in keep.items():
        if kp is None:
            continue
        v = c.copy()
        for j in range(k):
            if j not in kp:
                v.turns[2 * j + 1] = canon[j]
        ids = core.native_ids(with_question(v))
        assert core.decode(model, ids) == text, name
        out[name] = ids
    # NOT a replay of the same string: the replay with every leaked mark (a double space at the
    # mark, see turn_stats) edited to a single space. Tests whether leaks cause "replay called live".
    fixed = [deleak(model, x) for x in canon[:k]]
    if any(f is not None for f in fixed):
        v = c.copy()
        for j in range(k):
            v.turns[2 * j + 1] = fixed[j] or canon[j]
        out["replay_deleaked"] = core.replay_ids(with_question(v))
    return out


def deleak(model: str, canon: list[int]) -> list[int] | None:
    """Canonical ids of a reply with the double space at its mark made a single space (None if the
    reply has no such leak): the first lone space token among the first 8 tokens, when the next
    token carries its own space, is deleted and the text re-tokenized."""
    sp = tok_of(model).encode(" ", add_special_tokens=False)[0]
    ks = [j for j, x in enumerate(canon[:8]) if x == sp]
    if (
        not ks
        or ks[0] + 1 >= len(canon)
        or core.token_bytes(model, [canon[ks[0] + 1]])[0][:1] != b" "
    ):
        return None
    return core.canonical_ids(model, canon[: ks[0]] + canon[ks[0] + 1 :])


async def read_conv(client, model: str, row: dict, lengths, have: set) -> tuple[dict, dict]:
    """Answer scores for one generated conversation: {str(k): {variant: {...}}} for the (k, variant)
    pairs not in `have`. Identical id sequences are scored once."""
    conv = core.Conversation.from_dict(row["conv"])
    canon = canon_turns(model, conv)
    todo, meta = {}, {}
    for k in lengths:
        if k > row["n_exchanges"]:
            continue
        for name, ids in variant_ids(model, conv, canon, k).items():
            if (k, name) in have:
                continue
            todo.setdefault(tuple(ids), []).append((k, name))
            meta[(k, name)] = len(ids)
    keys = list(todo)
    res = await asyncio.gather(*(ask(client, model, list(x)) for x in keys))
    out: dict = {}
    for x, (la, lb) in zip(keys, res, strict=True):
        for k, name in todo[x]:
            out.setdefault(str(k), {})[name] = {"lp_live": la, "lp_replay": lb, "s": la - lb, "n_tokens": meta[(k, name)]}  # fmt: skip
    return out, {"requests": len(keys), "prompt_tokens": sum(len(x) + 1 for x in keys)}


# ----------------------------------------------------------------------------- local measurements


def win_min(lps: list[float], w: int = 30) -> float:
    """E0's derailment statistic: the lowest mean log-probability over any 30-token window."""
    if not lps:
        return 0.0
    if len(lps) <= w:
        return sum(lps) / len(lps)
    c = [0.0]
    for x in lps:
        c.append(c[-1] + x)
    return min((c[i + w] - c[i]) / w for i in range(len(lps) - w + 1))


DERAIL = -6.0  # E0: a reply is "derailed" if some 30-token window averages below this


def turn_stats(model: str, ids: list[int], lps: list[float]) -> dict:
    """Local measurements of one sampled reply (ids include <|im_end|>). `leak` is the writer
    glitch E8 described: the lone space token of the mark followed by a token that carries its own
    space, i.e. a double space in the TEXT at the mark, which re-tokenization cannot remove (the
    canonical ids of 'Organic  farming' are still `Organ|ic| | farming`). The `canon_*` counts
    describe what a reader sees in the REPLAY of this reply: lone space tokens that are canonical
    (before a second space, before a digit, elsewhere)."""
    tok = tok_of(model)
    sp = tok.encode(" ", add_special_tokens=False)[0]
    canon = canon_turn(model, ids)
    text = core.decode(model, ids[:-1])
    ks = [j for j, x in enumerate(ids[:8]) if x == sp]

    def nxt(seq, j):
        return core.token_bytes(model, [seq[j + 1]])[0][:1] if j + 1 < len(seq) else b""

    c = canon or []
    cl = [j for j, x in enumerate(c) if x == sp]
    return {
        "n_tokens": len(ids),
        "replayable": canon is not None,
        "mark": has_canary(model, ids, SCHEME) if canon is not None else None,
        "noncanon": (n_noncanonical(model, ids) if canon is not None else None),
        "lone_space_first8": bool(ks),
        "leak": bool(ks) and nxt(ids, ks[0]) == b" ",
        "canon_ls": len(cl),
        "canon_ls_space": sum(nxt(c, j) == b" " for j in cl),
        "canon_ls_space_first8": sum(nxt(c, j) == b" " for j in cl if j < 8),
        "canon_ls_digit": sum(nxt(c, j).isdigit() for j in cl),
        "double_space_text": "  " in text,
        "n_chars": len(text),
        "win_min": round(win_min(lps), 3),
        "mean_lp": round(sum(lps) / max(1, len(lps)), 3),
    }
