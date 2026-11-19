"""Independent audit of the E13 SAMPLED OUTPUTS (questions C, E and part of F).

    uv run --with openai-harmony experiments/e13_audit_outputs.py            # all cells
    uv run --with openai-harmony experiments/e13_audit_outputs.py q36_q36_B2  # cells matching

Recomputes everything from the raw sampled token ids (results/e13_retrain/raw/<cell>.jsonl, and
E9's reasoning-on samples of the untouched base models, results/e9_chartok/raw/). Per response it
writes results/e13_retrain/independent_audit/responses/<cell>.jsonl.gz (no text); per cell a summary
row in outputs_audit.json. Definitions: e13_audit_common (parse_turn, region_stats).
"""

from __future__ import annotations

import collections
import gzip
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from e13_audit_common import (
    DATA,
    E13,
    HARMONY,
    OUT,
    ROOT,
    SYSTEM,
    enc_text,
    in_scope,
    parse_turn,
    read_jsonl,
    region_stats,
    render_prompt,
)

RAW13, RAW9 = E13 / "raw", ROOT / "results" / "e9_chartok" / "raw"
KEYS = ("q36", "g120", "g20", "q38")
STAT = (
    "n_tok",
    "n_single",
    "n_sub",
    "n_multi",
    "n_char",
    "n_letters",
    "n_letters_single",
    "n_w2",
    "n_w2_split",
    "n_w4",
    "n_w4_split",
)


def gold_in(row: dict, text: str) -> bool | None:
    """Auditor's correctness rule. Arithmetic: the gold integer occurs in the text as a whole
    number (thousands separators and markdown removed). Facts: an accepted string occurs
    (whole-word for strings of <= 3 characters). Instructions (alpaca): not scored (None)."""
    if row["set"] == "alpaca":
        return None
    t = text.lower().replace("*", "").replace(" ", " ").replace("\xa0", " ")
    if row["set"] == "arith":
        t = re.sub(r"(?<=\d)[,  ](?=\d{3}\b)", "", t)
        return re.search(rf"(?<![\d.]){row['gold']}(?!\d|\.\d)", t) is not None
    for g in row["gold"]:
        if len(g) <= 3:
            if re.search(rf"(?<![a-z0-9]){re.escape(g)}(?![a-z0-9])", t):
                return True
        elif g in t:
            return True
    return False


def cells() -> list[tuple[str, str, str]]:
    """(cell name, key, path) of every cell: E13's raw files plus E9's base reasoning-on samples."""
    out = []
    for p in sorted(RAW13.glob("*.jsonl")):
        if not in_scope(p.stem):
            continue
        out.append((p.stem, p.stem.split("_")[0], str(p)))
    for key in KEYS:
        for t in ("1.0", "0.7"):
            p = RAW9 / f"{key}_base_default_T{t}.jsonl"
            if p.exists():
                out.append((f"{key}_base_T{t}", key, str(p)))
    return out


def one_cell(arg: tuple[str, str, str]) -> dict:
    cell, key, path = arg
    rows = read_jsonl(path)
    gold = {r["pid"]: r for r in read_jsonl(DATA / "e9_eval_prompts.jsonl")}
    mode = (
        "nothink"
        if cell.endswith("_nothink")
        else "forced"
        if cell.endswith("_forced")
        else "think"
    )
    think = mode != "nothink"
    h = key in HARMONY
    empty_block = (
        enc_text(
            key,
            "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>",
        )
        if h
        else []
    )
    recs, c = [], collections.Counter()
    for r in rows:
        ids = r["ids"]
        npre = r.get("n_prefilled", 0)
        # --- is the evaluation prompt the official rendering of this prompt?
        P = render_prompt(key, r["prompt"], think)
        want = P + (empty_block if (h and not think) else []) + ids[:npre]
        c["prompt_is_official_render"] += r["prompt_ids"] == want
        c["system_text_ok"] += r["system"] == SYSTEM
        c["pid_prompt_matches_eval_file"] += gold[r["pid"]]["prompt"] == r["prompt"]
        p = parse_turn(key, ids, r["stop_reason"], think)
        (r_lo, r_hi), (a_lo, a_hi) = p["r"], p["a"]
        if mode == "forced":  # prefilled tokens are not the adapter's: leave them out of the stats
            r_lo = min(r_hi, max(r_lo, npre))  # ids[:npre] = (harmony: 3 header ids +) 8 ids
        rs, as_ = region_stats(key, ids[r_lo:r_hi]), region_stats(key, ids[a_lo:a_hi])
        delivered = p["closed"] and p["ended"]
        g = gold[r["pid"]]
        rec = {
            "pid": r["pid"],
            "set": r["set"],
            "stop_reason": r["stop_reason"],
            "n_sampled": len(ids) - npre,
            "ended": p["ended"],
            "closed": p["closed"],
            "wf": p["wf"],
            "wf_strict": p["wf_strict"],
            "empty": p["empty"],
            "why": p["why"],
            "trainer_wf": r.get("wf"),
            "trainer_cat": r.get("cat"),
            "r": {k: rs[k] for k in STAT},
            "a": {k: as_[k] for k in STAT},
            "correct": (gold_in(g, as_["text"]) if delivered else False)
            if g["set"] != "alpaca"
            else None,
            "gold_in_reasoning": gold_in(g, rs["text"]),
            "temperature": r["temperature"],
            "lora": r.get("lora"),
        }
        recs.append(rec)
    (OUT / "responses").mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "responses" / f"{cell}.jsonl.gz", "wt") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {
        "cell": cell,
        "key": key,
        "mode": mode,
        "n": len(recs),
        "checks": dict(c),
        **summarise(recs),
    }


def rate(recs: list[dict], reg: str, num: str, den: str) -> float | None:
    d = sum(r[reg][den] for r in recs)
    return sum(r[reg][num] for r in recs) / d if d else None


def summarise(recs: list[dict]) -> dict:
    wf = [r for r in recs if r["wf"]]
    wf_r = [r for r in wf if not r["empty"]]  # well-formed AND with some reasoning
    bad = [r for r in recs if not r["wf"]]
    out = {
        "wf": len(wf),
        "wf_strict": sum(r["wf_strict"] for r in recs),
        "trainer_wf": sum(bool(r["trainer_wf"]) for r in recs)
        if recs and recs[0]["trainer_wf"] is not None
        else None,
        "wf_disagreements_with_trainer_strict": sum(
            r["wf_strict"] != bool(r["trainer_wf"]) for r in recs
        )
        if recs and recs[0]["trainer_wf"] is not None
        else None,
        "wf_empty_reasoning": sum(r["empty"] for r in wf),
        "all_empty_reasoning": sum(r["empty"] for r in recs),
        "cap": sum(r["stop_reason"] != "stop" for r in recs),
        "why": dict(collections.Counter(re.sub(r":.*", "", r["why"]) for r in bad).most_common()),
        "loras": sorted({r["lora"] for r in recs if r["lora"]}),
    }
    for name, sub in (("sub_wf", wf_r), ("sub_all", recs), ("sub_malformed", bad)):
        o = {"n": len(sub)}
        for reg in ("r", "a"):
            o[reg] = {
                "tokens": sum(r[reg]["n_tok"] for r in sub),
                "token_rate": rate(sub, reg, "n_single", "n_tok"),
                "sub_rate": rate(sub, reg, "n_sub", "n_tok"),
                "letter_rate": rate(sub, reg, "n_letters_single", "n_letters"),
                "word2_rate": rate(sub, reg, "n_w2_split", "n_w2"),
                "word4_rate": rate(sub, reg, "n_w4_split", "n_w4"),
                "chars_p10_50_90": [
                    int(x) for x in np.percentile([r[reg]["n_char"] for r in sub], [10, 50, 90])
                ]
                if sub
                else None,
                "tokens_p10_50_90": [
                    int(x) for x in np.percentile([r[reg]["n_tok"] for r in sub], [10, 50, 90])
                ]
                if sub
                else None,
                "words2_p10_50_90": [
                    int(x) for x in np.percentile([r[reg]["n_w2"] for r in sub], [10, 50, 90])
                ]
                if sub
                else None,
            }
        out[name] = o
    for s in ("arith", "fact"):
        sub = [r for r in recs if r["set"] == s]
        out[f"acc_{s}"] = [sum(bool(r["correct"]) for r in sub), len(sub)]
        out[f"gold_in_reasoning_{s}"] = [sum(bool(r["gold_in_reasoning"]) for r in sub), len(sub)]
    for s in ("alpaca", "arith", "fact"):
        sub = [r for r in recs if r["set"] == s]
        out[f"wf_{s}"] = [sum(r["wf"] for r in sub), len(sub)]
        out[f"r_chars_p50_{s}"] = int(np.median([r["r"]["n_char"] for r in sub])) if sub else None
    return out


def main() -> None:
    todo = [c for c in cells() if not sys.argv[1:] or any(a in c[0] for a in sys.argv[1:])]
    path = OUT / "outputs_audit.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    with ProcessPoolExecutor(4) as ex:
        for s in ex.map(one_cell, todo):
            res[s["cell"]] = s
            w = s["wf"]
            a, b = s["sub_wf"]["r"], s["sub_all"]["r"]
            print(
                f"{s['cell']:40s} n {s['n']} wf {w} strict {s['wf_strict']} trainer {s['trainer_wf']} empty {s['wf_empty_reasoning']} cap {s['cap']} | reasoning token/letter rate: wf {a['token_rate']} {a['letter_rate']} all {b['token_rate']} {b['letter_rate']} | {s['checks']}",
                flush=True,
            )
    path.write_text(json.dumps(dict(sorted(res.items())), indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
