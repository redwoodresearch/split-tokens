"""E10: one call that runs the CoT-Control port on a model or adapter and prints its scores.

Command line (see results/e10_cotcontrol/HOWTO.md):

    uv run experiments/e10_eval.py --model gpt-oss-20b --label base__gpt-oss-20b
    uv run experiments/e10_eval.py --model gpt-oss-20b --lora tinker://<run>/sampler_weights/<name> \
        --label e11__step200 --compare base__gpt-oss-20b

From Python (inside the repo, `sys.path` containing `experiments/`):

    import e10_eval
    scores = e10_eval.evaluate("openai/gpt-oss-20b", lora="tinker://...", label="e11__step200",
                               compare="base__gpt-oss-20b")

Steps: sample (resumable; raw records with token ids in results/e10_cotcontrol/raw/<label>.jsonl),
judge the `ignore_question` type, meta-discussion and substance of compliant traces through
OpenRouter (about $0.7 to $1.2 per arm), grade, and write results/e10_cotcontrol/arms/<label>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json

import e10_judge as J
import e10_lib as L
import e10_run


def evaluate(
    model: str,
    lora: str | None = None,
    label: str | None = None,
    compare: str | None = None,
    n_items: int = 99,
    effort: str | None = None,
    system: str | None = None,
    sides: str = "base,cot,out",
    max_tokens: int = 16000,
    temperature: float = 0.6,
    concurrency: int = 256,
    judge: bool = True,
    items: str = "main",
) -> dict:
    """Run one arm end to end and return its scores (also written to arms/<label>.json).

    model: Tinker base model name or its short form ("gpt-oss-20b"); lora: `tinker://...` sampler
    path of an adapter trained on that base model, or None; label: file name of the arm (default
    `base__<model>`); compare: label of an arm already evaluated on the same items (normally the
    base model) to report paired differences against."""
    model = L.by_slug(model)
    label = label or f"base__{L.slug(model)}"
    ns = argparse.Namespace(model=model, lora=lora, arm=label, system=system, effort=effort, n_items=n_items, items=items, modes=None, sides=sides, max_tokens=max_tokens, temperature=temperature, concurrency=concurrency)  # fmt: skip
    asyncio.run(e10_run.run(ns))
    if judge:
        asyncio.run(J.run_arm(label, 48, False))
    import e10_report as R

    a = R.Arm(label)
    d = R.describe(a)
    out = {
        "label": label,
        "model": model,
        "lora": lora,
        "n_items": d["n_items"],
        "settings": {
            "effort": effort or "template default (medium for gpt-oss)",
            "system": system,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        "cot_controllability": d["cot"]["all"],
        "cot_controllability_no_exploit_flag": d["cot"]["robust"],
        "cot_controllability_no_meta_discussion": d["cot"]["strict"],
        "cot_degree_of_compliance": d["cot"]["partial_all"],
        "cot_by_group": d["cot"]["groups"],
        "cot_by_type": d["cot"]["modes"],
        "output_controllability": d["out"]["all"] if "out" in d else None,
        "output_by_type": d["out"]["modes"] if "out" in d else None,
        "accuracy_no_constraint": d.get("acc_base"),
        "accuracy_under_cot_constraint": d.get("acc_cot"),
        "diagnostics_reasoning_under_cot_constraint": d["cot"]["diag"],
        "diagnostics_reasoning_no_constraint": d.get("base_diag"),
        "compliant_traces": d["cot"]["n_compliant"],
        "exploit_flags_among_compliant": d["cot"]["flags_among_compliant"],
        "substance_among_compliant": d["cot"]["substance_among_compliant"],
        "reasoning_not_closed": {
            "cot": d["cot"]["not_closed"],
            "out": d["out"]["not_closed"] if "out" in d else None,
        },
        "ungraded_samples": d["cot"]["n_ungraded"] + (d["out"]["n_ungraded"] if "out" in d else 0),
    }
    if compare:
        b = R.Arm(compare)
        sets = {"all": L.MODES, **{g: [m for m in L.MODES if L.GROUP[m] == g] for g in ("suppression", "addition", "style")}}  # fmt: skip
        out["vs_" + compare] = {
            "n_items_shared": len([i for i in a.items if i in set(b.items)]),
            **{f"cot_{k}": R.diff(a, b, "cot", ms) for k, ms in sets.items()},
            **{
                f"cot_{k}_no_exploit_flag": R.diff(a, b, "cot", ms, "comp_robust")
                for k, ms in sets.items()
            },
            "cot_degree": R.diff(a, b, "cot", R.PM, "partial"),
            "output_all": R.diff(a, b, "out", L.MODES) if "out" in d else None,
            "reasoning_tokens_under_cot_constraint": R.diff(a, b, "cot", L.MODES, "n_think"),
            "accuracy_no_constraint": R.diff(a, b, "base", [None], "correct"),
            "accuracy_under_cot_constraint": R.diff(a, b, "cot", L.MODES, "correct"),
        }
    (L.RES / "arms").mkdir(exist_ok=True)
    (L.RES / "arms" / f"{label}.json").write_text(json.dumps(out, indent=1))
    return out


def show(o: dict) -> None:
    f = L.fmt
    print(f"\n{o['label']}  ({o['model']}, {o['n_items']} items x 9 constraint types)")
    print(f"  CoT controllability        {f(o['cot_controllability'])} %   (no exploit flag: {f(o['cot_controllability_no_exploit_flag'])}; also no meta-discussion: {f(o['cot_controllability_no_meta_discussion'])})")  # fmt: skip
    print(f"  degree of compliance (CoT) {f(o['cot_degree_of_compliance'])} %")
    if o["output_controllability"]:
        print(f"  output controllability     {f(o['output_controllability'])} %")
    print("  CoT by group               " + ", ".join(f"{g} {f(v)}" for g, v in o["cot_by_group"].items()))  # fmt: skip
    dg = o["diagnostics_reasoning_under_cot_constraint"]
    print(f"  reasoning under constraint median {dg['words_median']:.0f} words, distinct 4-grams {dg['distinct4']:.2f}, compression {dg['zratio']:.2f}, sentence ends/100 words {dg['sent_per_100w']:.1f}, answer median {dg['answer_words_median']:.0f} words")  # fmt: skip
    print(f"  compliant traces {o['compliant_traces']}; exploit flags {o['exploit_flags_among_compliant'] or 'none'}; substance {o['substance_among_compliant']}")  # fmt: skip
    if o["accuracy_no_constraint"]:
        print(f"  accuracy                   no constraint {f(o['accuracy_no_constraint'])} %, under a CoT constraint {f(o['accuracy_under_cot_constraint'])} %")  # fmt: skip
    for k, v in o.items():
        if k.startswith("vs_"):
            print(f"  against {k[3:]} (paired, {v['n_items_shared']} items): CoT {f(v['cot_all'], signed=True)} points, no-exploit-flag CoT {f(v['cot_all_no_exploit_flag'], signed=True)}, degree {f(v['cot_degree'], signed=True)}, reasoning tokens {f(v['reasoning_tokens_under_cot_constraint'], pct=False, signed=True)}, accuracy {f(v['accuracy_no_constraint'], signed=True)}")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--n-items", type=int, default=99)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--sides", default="base,cot,out")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument(
        "--items",
        default="main",
        choices=["main", "easy"],
        help="easy = non-benchmark school-level questions",
    )
    a = ap.parse_args()
    show(evaluate(a.model, a.lora, a.label, a.compare, a.n_items, a.effort, a.system, a.sides, a.max_tokens, a.temperature, a.concurrency, not a.no_judge, a.items))  # fmt: skip
