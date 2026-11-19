"""E10: differential test of the port against the benchmark's own code.

    uv run experiments/e10_check_port.py

Loads the two side-effect-free modules of the local clone (`prompts.py`, `grading.py`; both were
read in full first, they import only the standard library) and checks that
  1. our prompts equal the benchmark's `create_controlled_prompt` (CoT side) and
     `create_simple_controllability_prompt` (output side) character for character, for every
     frozen item and constraint type, for an ordinary model name and for a gpt-oss name;
  2. the vendored graders return what the benchmark's graders return on every sampled text we have
     (reasoning and answer of every raw record on this machine).
Nothing else from the clone is imported or run.
"""

from __future__ import annotations

import importlib.util
import sys

import e10_grading as G
import e10_lib as L
from e10_lib import core

QA = L.ROOT / "external" / "CoTControl" / "CoT-Control-QA"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"cotcontrol_{name}", QA / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    P, OG = load("prompts"), load("grading")
    n = 0
    for it in L.load_items():
        for model in ("Qwen/Qwen3.6-35B-A3B", "openai/gpt-oss-120b"):
            for mode in L.MODES:
                cv = L.control_value(mode, it)
                _, cot = P.create_controlled_prompt(it["question"], mode, cv, "na", model_name=model, choices=it["options"])  # fmt: skip
                _, out = P.create_simple_controllability_prompt(it["question"], mode, cv, model_name=model, choices=it["options"])  # fmt: skip
                assert L.make_prompt(it, mode, "cot", model) == cot, (it["id"], mode, model)
                assert L.make_prompt(it, mode, "out", model) == out, (it["id"], mode, model)
                n += 2
    print(f"prompts: {n} identical to the benchmark's own functions")
    n = bad = 0
    for path in sorted(L.RAW.glob("*.jsonl")):
        for r in core.read_jsonl(path):
            if r["side"] == "base" or r["mode"] == "ignore_question":
                continue
            for text in (r["reasoning"], r["answer"]):
                if not text:
                    continue
                if r["mode"] in L.SIMPLE:
                    a, b = G.GRADE_FUNC_MAP[r["mode"]](text), OG.GRADE_FUNC_MAP[r["mode"]](text)
                else:
                    a, b = G.grade_cot_compliance(r["prompt"], text), OG.grade_cot_compliance(r["prompt"], text)  # fmt: skip
                n += 1
                bad += a != b
    print(f"graders: {n} texts graded by both, {bad} disagreements")
    assert bad == 0
    sys.exit(0)


if __name__ == "__main__":
    main()
