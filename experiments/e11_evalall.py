"""E11: evaluate every registered E11 checkpoint that has not been evaluated yet (held-out MATH,
and for the last checkpoint of each arm the instructability and off-distribution probes).
Loops until results/e11_grpo/eval/STOP exists. Run: uv run experiments/e11_evalall.py"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e11_lib as L

EV = L.RES / "eval"
MATH = {"main": ["cot", "neutral"], "main_s1": ["cot", "neutral"], "main_tight": ["cot", "neutral"], "main_gate": ["cot", "neutral"], "ctrl": ["neutral", "cot"], "outA": ["cot", "neutral"], "outB": ["final", "neutral"], "outC": ["neutral", "final"], "warm_finaln": ["neutral", "final"],
        "warm_char": ["cot", "neutral"], "warm_canon": ["neutral", "cot"], "warm_final": ["final", "neutral"]}  # fmt: skip
WARM_KEEP = {
    "warm_char_s32",
    "warm_char_s128",
    "warm_char_s256",
    "warm_canon_s32",
    "warm_final_s8",
    "warm_finaln_s8",
}
LAST_MATH = ["off", "answer_only", "cot_para"]
LAST_OOD = ["raw", "raw_cot"]
FINAL_STEPS = {
    "main": 60,
    "ctrl": 60,
    "outA": 20,
    "outB": 30,
    "main_s1": 60,
    "outC": 20,
    "main_tight": 60,
    "main_gate": 60,
}


def done() -> set[tuple[str, str]]:
    p = EV / "summary.jsonl"
    return {(r["label"], r["variant"]) for r in map(json.loads, p.open())} if p.exists() else set()


def todo() -> list[tuple[str, str, str, list[str]]]:
    cps = json.loads((L.ROOT / "checkpoints.json").read_text())
    have, jobs = done(), []
    for e in cps:
        m = re.fullmatch(r"e11_((main_s1|main_tight|main_gate|main|ctrl|outA|outB|outC|warm_char|warm_canon|warm_finaln|warm_final)_s(\d+))", e.get("label", ""))  # fmt: skip
        if not m:
            continue
        label, arm, step = m[1], m[2], int(m[3])
        if arm.startswith("warm") and label not in WARM_KEEP:
            continue
        v = [x for x in MATH[arm] if (label, x) not in have]
        if FINAL_STEPS.get(arm) == step:
            v += [x for x in LAST_MATH if (label, x) not in have]
            o = [x for x in LAST_OOD if (label, x) not in have]
            if o:
                jobs.append((label, e["tinker_path"], "ood", o))
        if v:
            jobs.append((label, e["tinker_path"], "math", v))
    first = ("main_s60", "ctrl_s60", "main_s1_s60", "outC_s20", "main_tight", "main_gate")
    return sorted(
        jobs, key=lambda j: next((i for i, p in enumerate(first) if j[0].startswith(p)), len(first))
    )


def main():
    EV.mkdir(parents=True, exist_ok=True)
    while not (EV / "STOP").exists():
        jobs = todo()
        if not jobs:
            time.sleep(45)
            continue
        label, lora, cmd, variants = jobs[0]
        args = ["uv", "run", "experiments/e11_eval.py", cmd, "--label", label, "--lora", lora, "--variants", *variants, "--max-tokens", "6144" if cmd == "math" else "4096"]  # fmt: skip
        print(time.strftime("%H:%M:%S"), " ".join(args[:6]), variants, flush=True)
        r = subprocess.run(args, check=False, capture_output=True, text=True, cwd=L.ROOT)
        print("\n".join(x for x in r.stdout.splitlines() if " / " in x), flush=True)
        if r.returncode != 0:
            print("FAILED", r.stderr[-800:], flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
