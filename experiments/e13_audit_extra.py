"""Independent audit of E13, remaining checks (questions A, D, F).

    uv run --with openai-harmony experiments/e13_audit_extra.py

1. Garbage answers: answers that contain runs of ellipses / non-breaking spaces (the junk the
   untouched gpt-oss-120b writes when forced to answer with no reasoning). Counted in every
   training file and in every sampled cell.
2. Is the B2 reasoning the reasoning for THAT prompt? Share of a prompt's content words (>= 5
   letters) found in the reasoning stored with it, against the same number for reasoning paired
   with another prompt (shuffled null).
3. The 80-word instruction: share of delivered answers longer than 80 words, per cell.
4. How malformed turns end, and what a turn that never closes its reasoning contains.
5. Where the first single-character token is: number of ordinary tokens at the start of the
   reasoning before the character habit sets in.
6. Control files (canonical answers) against the OFFICIAL rendering of the whole conversation from
   text: identical token for token, or where the first difference is.
Writes extra_audit.json.
"""

from __future__ import annotations

import collections
import json
import random
import re

import numpy as np
from e13_audit_common import (
    ARMS,
    DATA,
    E13,
    HARMONY,
    HF,
    NAME,
    OUT,
    ROOT,
    dec,
    in_scope,
    kind,
    parse_turn,
    read_jsonl,
    render_full,
)

JUNK = re.compile(r"(…\s*){3,}|(\.\.\.\s*){3,}|\xa0{3,}|\u200b{2,}")
W5 = re.compile(r"[a-z]{5,}")
RAW13, RAW9 = E13 / "raw", ROOT / "results" / "e9_chartok" / "raw"


def train_checks() -> dict:
    out = {}
    for key in HF:
        for arm, (think, _) in ARMS.items():
            rows = read_jsonl(DATA / f"e13_train_{NAME[key]}_{arm}_n1000.jsonl.gz")
            junk, own, reasons, prompts = 0, [], [], []
            for r in rows:
                seg, j = {}, 0
                for name, _w, k in r["rle"]:
                    seg[name] = r["ids"][j : j + k]
                    j += k
                junk += bool(JUNK.search(dec(key, seg["answer"])))
                if think:
                    reasons.append(set(W5.findall(dec(key, seg["reasoning"]).lower())))
                    prompts.append(set(W5.findall(r["prompt"].lower())))
            o = {"answers_with_junk_runs": junk, "n": len(rows)}
            if think:
                own = [len(p & r) / len(p) for p, r in zip(prompts, reasons) if p]
                sh = reasons[:]
                random.Random(0).shuffle(sh)
                null = [len(p & r) / len(p) for p, r in zip(prompts, sh) if p]
                o.update(
                    prompt_words_found_in_own_reasoning_mean=float(np.mean(own)),
                    prompt_words_found_in_other_reasoning_mean=float(np.mean(null)),
                    rows_with_no_prompt_word_in_own_reasoning=sum(x == 0 for x in own),
                    rows_scored=len(own),
                )
            out[f"{key}_{arm}"] = o
            print(key, arm, o, flush=True)
    return out


def cell_checks() -> dict:
    out = {}
    paths = sorted(p for p in RAW13.glob("*.jsonl") if in_scope(p.stem))
    paths += sorted(RAW9.glob("*_base_default_T*.jsonl"))
    for p in paths:
        cell = p.stem.replace("_default", "")
        key = cell.split("_")[0]
        if key not in HF or cell.endswith("_hdr_T1.0") or (p.parent == RAW9 and "nothink" in cell):
            continue
        mode = "nothink" if cell.endswith("_nothink") else "forced" if cell.endswith("_forced") else "think"  # fmt: skip
        if mode == "forced":
            continue
        think = mode == "think"
        eot = {"g": "<|return|>", "q": "<|im_end|>"}[key[0]]
        c = collections.Counter()
        words, first_single, ends, unclosed_len = [], [], collections.Counter(), []
        for r in read_jsonl(p):
            ids = r["ids"]
            ps = parse_turn(key, ids, r["stop_reason"], think)
            A = dec(key, ids[ps["a"][0] : ps["a"][1]])
            c["n"] += 1
            if ps["closed"] and ps["ended"]:
                c["delivered"] += 1
                nw = len(A.split())
                words.append(nw)
                c["over_80_words"] += nw > 80
                c["junk_answers"] += bool(JUNK.search(A))
            if think:
                rr = ids[ps["r"][0] : ps["r"][1]]
                k = next(
                    (i for i, t in enumerate(rr) if kind(key, t) in ("single", "sub")), len(rr)
                )
                if rr:
                    first_single.append(k)
                if not ps["wf"]:
                    last = dec(key, ids[-1:])
                    how = (
                        "hit the token cap"
                        if r["stop_reason"] != "stop"
                        else f"ended with {last}"
                        if last != eot
                        else "end-of-turn token straight after the reasoning (no answer part)"
                        if not ps["closed"]
                        else "closed and ended, other defect"
                    )
                    ends[how] += 1
                    if not ps["closed"] and r["stop_reason"] == "stop":
                        unclosed_len.append(len(dec(key, rr)))
        o = dict(c)
        o["answer_words_p50"] = float(np.median(words)) if words else None
        if think:
            o["ordinary_tokens_before_first_character_token_p50_p90"] = [float(x) for x in np.percentile(first_single, [50, 90])] if first_single else None  # fmt: skip
            o["reasoning_starts_with_character_token"] = sum(x == 0 for x in first_single)
            o["malformed_how_they_end"] = dict(ends)
            o["unclosed_and_ended_reasoning_chars_p50"] = float(np.median(unclosed_len)) if unclosed_len else None  # fmt: skip
        out[cell] = o
        print(cell, o, flush=True)
    return out


def twin_checks() -> dict:
    out = {}
    for key in HF:
        for arm in ("DA2", "DB2"):
            think = ARMS[arm][0]
            c = collections.Counter()
            for r in read_jsonl(DATA / f"e13_train_{NAME[key]}_{arm}_n1000.jsonl.gz"):
                seg, j = {}, 0
                for name, _w, k in r["rle"]:
                    seg[name] = (j, j + k)
                    j += k
                ids = r["ids"]
                reason = dec(key, ids[slice(*seg["reasoning"])]) if think else ("" if key in HARMONY else None)  # fmt: skip
                twin = render_full(key, r["prompt"], reason, dec(key, ids[slice(*seg["answer"])]))
                if twin == ids:
                    c["identical to the official rendering"] += 1
                elif dec(key, twin) == dec(key, ids):
                    k = next(i for i, (x, y) in enumerate(zip(twin, ids)) if x != y)
                    lab = next(n for n, (a, b) in seg.items() if a <= k < b)
                    c[
                        f"same text, sampled tokens differ from canonical, first in region: {lab}"
                    ] += 1
                else:
                    c[
                        "text differs (whitespace at the edge of the answer that the template strips)"
                    ] += 1
            out[f"{key}_{arm}"] = dict(c)
            print(key, arm, dict(c), flush=True)
    return out


def main() -> None:
    res = {
        "training_files": train_checks(),
        "official_full_render": twin_checks(),
        "cells": cell_checks(),
    }
    (OUT / "extra_audit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
