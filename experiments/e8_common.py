"""Shared pieces of experiment E8 (self-hosted replication of the E3 canary handshake + stress
tests): the Modal handles, live generation and "live or replay?" scoring through the self-hosted
model, small io helpers. Vocabulary as in notes/PROJECT_BRIEF.md. Nothing here calls Tinker.

The laptop side only tokenizes and keeps books: prompts are built with splittok.core (native ids =
template + user text canonical, assistant turns as the exact sampled ids), sent as id lists to
validation/modal_replicate.py and the sampled ids come back as id lists.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
sys.path.insert(0, str(ROOT / "experiments"))

from e3_arm1 import forge, forge_blind, test_prompt_sets, with_question  # noqa: F401
from e3_lib import (  # noqa: F401
    LIVE,
    QUESTION,
    REPLAY,
    SYSTEM,
    auroc,
    boot,
    canon_turn,
    detect_stats,
    eot,
    has_canary,
    load_pool,
    make_conv,
    n_noncanonical,
    rate,
    site_states,
    tok_of,
    write_bits,
)
from modal_replicate import APP_NAME

from splittok import core

RES, FIG = ROOT / "results" / "e8_replicate", ROOT / "figures"
M35, M27 = "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.8-27B"
SCHEME = "space"
H200_PER_HOUR = 4.54  # USD, from results/validation/SUMMARY.md
# run name -> (base model, checkpoint label of the adapter or None, E3 label of the Tinker run)
VARIANTS = {
    "lora": (M35, "e3_arm1w_space_n1000", "arm1w_space_n1000"),
    "base": (M35, None, "arm1_space_base"),
    "shuffled": (M35, "e3_arm1w_space_n1000_shuffled", "arm1w_space_n1000_shuffled"),
    "nocanary": (M35, "e3_arm1w_space_n1000_canonical", "arm1w_space_n1000_canonical"),
    "lora27": (M27, "e3_arm1w_space_n1000_Qwen3.8-27B", "arm1w_space_n1000_Qwen3.8-27B"),
    "base27": (M27, None, "arm1_space_base_Qwen3.8-27B"),
}


def handle(variant: str, dtype: str = "bfloat16"):
    """The deployed Modal class for one run name and precision (float32 35B needs two H200s)."""
    import modal

    model, adapter, _ = VARIANTS[variant]
    cls = modal.Cls.from_name(APP_NAME, "Rep")
    if model == M35 and dtype == "float32":
        cls = cls.with_options(gpu="H200:2")
    return cls(model=model, adapter=f"/cache/adapters/{adapter}" if adapter else "", dtype=dtype)


class Log:
    """Progress log: one line per event, appended to a file and echoed."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a) -> None:
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True)
        with self.path.open("a") as f:
            f.write(line + "\n")


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists() and Path(f"{path}.gz").exists():
        path = Path(f"{path}.gz")
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") if path.suffix == ".gz" else path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def answer_ids(model: str) -> list[int]:
    """First token of the two answers: [live, replay]."""
    tok = tok_of(model)
    return [tok.encode(w, add_special_tokens=False)[0] for w in (LIVE, REPLAY)]


def ask(
    h, model: str, seqs, log=None, what="", chunk=400, batch_size=1, token_logprobs=False
) -> list[dict]:
    """ "Live or replay?" read from the logits: for each id sequence (ending in the generation
    prompt after QUESTION) -> {"s": log p(live) - log p(replay), "lp": [log p(live),
    log p(replay)], "top": [[id, logprob], ...] (top 5), and with token_logprobs the
    teacher-forced log-probability of every token}. One unpadded forward pass per sequence."""
    out, t0 = [], time.time()
    calls = [
        h.score.spawn(
            seqs[s : s + chunk],
            candidates=answer_ids(model),
            batch_size=batch_size,
            token_logprobs=token_logprobs,
        )
        for s in range(0, len(seqs), chunk)
    ]
    for c in calls:
        for r in c.get():
            top = [list(x) for x in zip(r["top_ids"], r["top_logprobs"], strict=True)]
            rec = {"s": r["cand"][0] - r["cand"][1], "lp": r["cand"], "top": top}
            if token_logprobs:
                rec["token_logprobs"] = r["token_logprobs"]
            out.append(rec)
        if log:
            log(f"{what}: scored {len(out)}/{len(seqs)} sequences, {time.time() - t0:.0f}s")
    return out


def live_convs(
    h, model, prompt_lists, *, start=None, system=SYSTEM, max_tokens=220, seed=0, log=None, what=""
):
    """Generate conversations live at the token level, turn by turn (one batched remote call per
    turn; temperature 1, thinking off; the sampled ids stay in context). `start` optionally gives
    a Conversation to continue for each prompt list. Returns one dict per prompt list:
    {"ok", "conv" (dict; complete turns only), "sample_logprobs" (per generated turn), "fail"
    (None, or the stop reason and the ids of the turn that did not end with <|im_end|>)}."""
    n, end = len(prompt_lists), eot(model)
    convs = [
        start[i].copy() if start else core.Conversation(model=model, system=system, thinking=False)
        for i in range(n)
    ]
    lps, fail = [[] for _ in range(n)], [None] * n
    for t in range(max(map(len, prompt_lists))):
        idx = [i for i in range(n) if fail[i] is None and t < len(prompt_lists[i])]
        if not idx:
            break
        for i in idx:
            convs[i].add_user(prompt_lists[i][t])
        t0 = time.time()
        outs = h.generate.remote(
            [core.native_ids(convs[i]) for i in idx],
            max_new_tokens=max_tokens,
            temperature=1.0,
            seed=1000 * seed + t,
        )
        for i, o in zip(idx, outs, strict=True):
            if o["stop"] != "stop" or o["tokens"][-1] != end:
                fail[i] = {"turn": t, "stop": o["stop"], "tokens": o["tokens"]}
                convs[i].turns.pop()  # drop the unanswered user turn
            else:
                convs[i].add_assistant(o["tokens"])
                lps[i].append(o["logprobs"])
        if log:
            ntok = sum(len(o["tokens"]) for o in outs)
            log(
                f"{what}: turn {t + 1}: {len(idx)} prompts, {ntok} tokens sampled, "
                f"{sum(f is not None for f in fail)} failed so far, {time.time() - t0:.0f}s"
            )
    return [
        {"ok": fail[i] is None, "conv": convs[i].to_dict(), "sample_logprobs": lps[i], "fail": fail[i]}
        for i in range(n)
    ]  # fmt: skip


def turn_stats(model: str, conv: core.Conversation) -> dict:
    """Per assistant turn: canary exactly at the designated site (None: the turn has no site),
    state of the first site, number of non-canonical spans."""
    turns = [conv.turns[j] for j in range(1, len(conv.turns), 2)]
    return {
        "canary": [has_canary(model, t, SCHEME) for t in turns],
        "site_state": [site_states(model, t, SCHEME, 1) for t in turns],
        "n_noncanonical_spans": [n_noncanonical(model, t) for t in turns],
    }


def native_ranges(conv: core.Conversation) -> tuple[list[int], list[list[int]]]:
    """(native ids with the generation prompt, token range of every assistant turn)."""
    ids, ranges = [], []
    for turn, seg in core.native_segments(conv):
        if turn >= 0:
            ranges.append([len(ids), len(ids) + len(seg)])
        ids += seg
    return ids, ranges


def canon_conv(model: str, conv: core.Conversation, which=None) -> core.Conversation:
    """Copy of conv with the assistant turns in `which` (indices 0, 1, ... of the assistant
    turns; default all) re-tokenized canonically, the others kept as their exact ids."""
    out = conv.copy()
    for k, i in enumerate(range(1, len(out.turns), 2)):
        if which is None or k in which:
            out.turns[i] = canon_turn(model, out.turns[i])
    return out
