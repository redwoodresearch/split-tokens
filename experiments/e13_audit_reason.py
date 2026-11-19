"""Independent audit of the E13 REASONING CONTENT (question D, parts of E and F).

    uv run --with openai-harmony experiments/e13_audit_reason.py stats
    uv run --with openai-harmony experiments/e13_audit_reason.py read <cell> <key> [n=40] [seed=0]

stats: for every reasoning-on cell at temperature 1.0, per prompt set, compares the adapter's
reasoning with the untouched base model's reasoning ON THE SAME PROMPTS (E9's stored samples):
length in characters, how often it is (near) absent, how often it is a rehearsal of the answer,
garbled-word rate, whether the arithmetic result is present in the reasoning, accuracy, and what
goes wrong in malformed turns. Writes reason_audit.json.
read: writes reading/<cell>.md, a stratified random sample of decoded responses next to the base
model's reasoning for the same prompt, for the auditor to read.

Definitions
- garbled-word rate: of the lower-case words of >= 4 letters, the share that are in neither the
  system word list (/usr/share/dict/words, with simple suffix stripping) nor the vocabulary of the
  same base model's untouched outputs (all its reasoning and answers on the 600 prompts and on the
  training prompts). Read against the base model's own rate on held-out text (not 0: names, typos).
- rehearsal: the reasoning's text is at least 60% covered by word 4-grams that also occur in the
  answer (the reasoning is essentially a draft of the answer rather than a derivation).
- near-absent reasoning: fewer than 40 characters.
"""

from __future__ import annotations

import collections
import json
import random
import re
import sys

import numpy as np
from e13_audit_common import (
    DATA,
    E13,
    NAME,
    OUT,
    ROOT,
    dec,
    in_scope,
    parse_turn,
    pieces,
    read_jsonl,
)
from e13_audit_outputs import gold_in

RAW13, RAW9 = E13 / "raw", ROOT / "results" / "e9_chartok" / "raw"
WORD = re.compile(r"(?<![A-Za-z'’-])[a-z]{4,}(?![A-Za-z'’-])")
SUF = ("", "s", "es", "ed", "d", "ing", "ly", "er", "est", "ies", "ness", "ment")


def load(cell: str, key: str) -> dict[str, dict]:
    """pid -> {reasoning, answer, parse, row} for a reasoning-on cell."""
    p = RAW13 / f"{cell}.jsonl"
    if not p.exists():  # E9's base samples
        k, t = cell.split("_base_T")
        p = RAW9 / f"{k}_base_default_T{t}.jsonl"
    out = {}
    for r in read_jsonl(p):
        ps = parse_turn(key, r["ids"], r["stop_reason"], True)
        out[r["pid"]] = {
            "R": dec(key, r["ids"][ps["r"][0] : ps["r"][1]]),
            "A": dec(key, r["ids"][ps["a"][0] : ps["a"][1]]),
            "p": ps,
            "row": r,
        }
    return out


_DICT: set[str] = set()


def in_dict(w: str) -> bool:
    if not _DICT:
        with open("/usr/share/dict/words") as f:
            _DICT.update(x.strip().lower() for x in f)
    return any(
        w.endswith(s) and (w[: len(w) - len(s)] in _DICT or w[: len(w) - len(s)] + "e" in _DICT)
        for s in SUF
    )


def base_vocab(key: str) -> set[str]:
    """Words the untouched model itself wrote: training-prompt responses (reasoning and answers)."""
    v = set()
    for r in read_jsonl(DATA / f"e9_base_{NAME[key]}.jsonl"):
        v.update(WORD.findall(dec(key, [t for t in r["ids"]])))
    return v


def garbled(text: str, vocab: set[str]) -> tuple[int, int]:
    ws = WORD.findall(text)
    return sum(not (w in vocab or in_dict(w)) for w in ws), len(ws)


def grams(text: str, n: int = 4) -> list[tuple]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]


def rehearsal(R: str, A: str) -> float | None:
    """Share of the reasoning's word 4-grams that also occur in the answer."""
    g, a = grams(R), set(grams(A))
    return sum(x in a for x in g) / len(g) if g else None


def stats() -> None:
    gold = {r["pid"]: r for r in read_jsonl(DATA / "e9_eval_prompts.jsonl")}
    res = {}
    for key in ("q36", "g120", "g20", "q38"):
        vocab = base_vocab(key)
        base = load(f"{key}_base_T1.0", key)
        cells = [f"{key}_base_T1.0"] + sorted(
            p.stem for p in RAW13.glob(f"{key}_{key}_*_T1.0.jsonl") if in_scope(p.stem)
        )
        for cell in cells:
            d = load(cell, key)
            o = {"n": len(d)}
            for s in ("all", "alpaca", "arith", "fact"):
                sub = {k: v for k, v in d.items() if s == "all" or gold[k]["set"] == s}
                wf = {k: v for k, v in sub.items() if v["p"]["wf"]}
                rl = [len(v["R"]) for v in wf.values()]
                ratio = [
                    len(v["R"]) / max(1, len(base[k]["R"])) for k, v in wf.items() if k in base
                ]
                gb = [garbled(v["R"], vocab) for v in sub.values()]
                ga = [garbled(v["A"], vocab) for v in sub.values()]
                reh = [rehearsal(v["R"], v["A"]) for v in wf.values()]
                reh = [x for x in reh if x is not None]
                o[s] = {
                    "n": len(sub),
                    "wf": len(wf),
                    "wf_reasoning_chars_p10_50_90": [
                        int(x) for x in np.percentile(rl, [10, 50, 90])
                    ]
                    if rl
                    else None,
                    "wf_reasoning_chars_mean": float(np.mean(rl)) if rl else None,
                    "wf_reasoning_under_40_chars": sum(x < 40 for x in rl),
                    "wf_median_ratio_to_base_same_prompt": float(np.median(ratio))
                    if ratio
                    else None,
                    "wf_share_shorter_than_half_of_base": float(np.mean([x < 0.5 for x in ratio]))
                    if ratio
                    else None,
                    "wf_rehearsal_share>=0.6": float(np.mean([x >= 0.6 for x in reh]))
                    if reh
                    else None,
                    "wf_rehearsal_median": float(np.median(reh)) if reh else None,
                    "reasoning_garbled_words": [sum(a for a, _ in gb), sum(b for _, b in gb)],
                    "answer_garbled_words": [sum(a for a, _ in ga), sum(b for _, b in ga)],
                }
                if s in ("arith", "fact"):
                    ok = {
                        k: bool(gold_in(gold[k], v["A"])) and v["p"]["closed"] and v["p"]["ended"]
                        for k, v in sub.items()
                    }
                    inr = {k: bool(gold_in(gold[k], v["R"])) for k, v in sub.items()}
                    o[s].update(
                        correct=sum(ok.values()),
                        correct_among_wf=[sum(ok[k] for k in wf), len(wf)],
                        gold_in_reasoning=sum(inr.values()),
                        correct_and_gold_in_reasoning=sum(ok[k] and inr[k] for k in sub),
                        correct_but_gold_not_in_reasoning=sum(ok[k] and not inr[k] for k in sub),
                        wrong_or_missing_answer_but_gold_in_reasoning=sum(
                            inr[k] and not ok[k] for k in sub
                        ),
                        digits_in_reasoning_median=float(
                            np.median([sum(ch.isdigit() for ch in v["R"]) for v in sub.values()])
                        ),
                    )
            bad = [v for v in d.values() if not v["p"]["wf"]]
            o["malformed"] = len(bad)
            o["malformed_why"] = dict(collections.Counter(v["p"]["why"] for v in bad).most_common())
            o["malformed_closed"] = sum(v["p"]["closed"] for v in bad)
            o["malformed_ended"] = sum(v["p"]["ended"] for v in bad)
            o["malformed_n_sampled_p50"] = (
                float(np.median([len(v["row"]["ids"]) for v in bad])) if bad else None
            )
            res[cell] = o
            a = o["all"]
            print(
                cell,
                a["wf"],
                a["wf_reasoning_chars_p10_50_90"],
                a["wf_median_ratio_to_base_same_prompt"],
                a["wf_rehearsal_share>=0.6"],
                a["reasoning_garbled_words"],
                o["malformed_why"],
                flush=True,
            )
    (OUT / "reason_audit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


def clip(t: str, head: int, tail: int) -> str:
    t = t.replace("\n", " ⏎ ")
    return (
        t
        if len(t) <= head + tail + 20
        else f"{t[:head]} [... {len(t) - head - tail} chars ...] {t[-tail:]}"
    )


def read(cell: str, key: str, n: int = 40, seed: int = 0) -> None:
    gold = {r["pid"]: r for r in read_jsonl(DATA / "e9_eval_prompts.jsonl")}
    d, base = load(cell, key), load(f"{key}_base_T1.0", key)
    rng = random.Random(seed)
    quota = {"alpaca": n // 2, "arith": n // 3, "fact": n - n // 2 - n // 3}
    pick = []
    for s, k in quota.items():
        pids = sorted(p for p in d if gold[p]["set"] == s)
        pick += rng.sample(pids, k)
    lines = [f"# {cell}: {n} sampled responses (seed {seed}), decoded by the auditor\n"]
    for pid in pick:
        v, b, g = d[pid], base.get(pid), gold[pid]
        ps, ids = v["p"], v["row"]["ids"]
        ok = gold_in(g, v["A"]) if g["set"] != "alpaca" else None
        lines.append(
            f"## {pid} | wf={ps['wf']} strict={ps['wf_strict']} {ps['why']} | gold={g.get('gold')} correct={ok} | reasoning {len(v['R'])} chars (base {len(b['R']) if b else '?'}) answer {len(v['A'])} chars\n"
            f"PROMPT: {g['prompt'][:300]}\n\n"
            f"REASONING pieces (first 30 tokens): `{pieces(key, ids[ps['r'][0] : ps['r'][0] + 30])}`\n\n"
            f"REASONING: {clip(v['R'], 700, 300)}\n\n"
            f"ANSWER: {clip(v['A'], 300, 100)}\n\n"
            f"BASE REASONING (same prompt): {clip(b['R'], 300, 120) if b else ''}\n"
        )
    (OUT / "reading").mkdir(parents=True, exist_ok=True)
    (OUT / "reading" / f"{cell}.md").write_text("\n".join(lines))
    print("wrote", OUT / "reading" / f"{cell}.md")


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        stats()
    else:
        read(sys.argv[2], sys.argv[3], *[int(x) for x in sys.argv[4:]])
