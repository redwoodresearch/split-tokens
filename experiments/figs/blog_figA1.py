"""Blog figure A1: character-level answers carry into the reasoning, which was never trained.

One row per model. x = share of the ASCII letters that sit in single-character tokens (about 0 for
ordinary text), pooled over responses. Grey = the control adapter (ordinary answer tokens, arm
DB2), green = the adapter whose answers were trained one character per token (arm B2); filled =
reasoning, open = answer. Seed 0, reasoning on, temperature 1.0, 600 held-out prompts.

Numbers: the per-response records of the independent audit
(results/e13_retrain/independent_audit/responses/<cell>.jsonl.gz), pooled exactly as
experiments/e13_audit_report.py does for its table C2 (well-formed responses with non-empty
reasoning; 95% percentile bootstrap over responses, 2,000 resamples, seed 0), and checked here
against the rates stored in outputs_audit.json. No inference.

    uv run experiments/figs/blog_figA1.py
-> figures/blog/figA1_cot_transfer.{png,svg,pdf}
"""

import gzip
import json

import blog_c_common as c

from splittok import blogstyle as bs

AUDIT = c.RES / "e13_retrain" / "independent_audit"
MODELS = [("q36", "Qwen3.6-35B"), ("q38", "Qwen3.8-27B"), ("g120", "gpt-oss-120b"), ("g20", "gpt-oss-20b")]  # fmt: skip
ARMS = [("DB2", "Control", bs.UNTRAINED), ("B2", "Trained", bs.MARK)]
PARTS = [
    ("r", "Reasoning", -c.DODGE, False),
    ("a", "Answer", c.DODGE, True),
]  # key, name, offset, open


def load():
    """{(model, arm, part): (percent, lo, hi, responses used, all responses)}."""
    stored = json.loads((AUDIT / "outputs_audit.json").read_text())
    out = {}
    for key, _ in MODELS:
        for arm, *_ in ARMS:
            cell = f"{key}_{key}_{arm}_n1000_T1.0"
            with gzip.open(AUDIT / "responses" / f"{cell}.jsonl.gz", "rt") as f:
                recs = [json.loads(x) for x in f if x.strip()]
            wf = [r for r in recs if r["wf"] and not r["empty"]]
            assert len(recs) == stored[cell]["n"] and len(wf) == stored[cell]["sub_wf"]["n"], cell
            for part, *_ in PARTS:
                v, lo, hi = c.boot_ratio([r[part]["n_letters_single"] for r in wf], [r[part]["n_letters"] for r in wf])  # fmt: skip
                assert abs(v - stored[cell]["sub_wf"][part]["letter_rate"]) < 1e-9, (cell, part)
                out[key, arm, part] = (100 * v, 100 * lo, 100 * hi, len(wf), len(recs))
    return out


def main():
    data = load()
    bs.apply()
    fig, ax = bs.figure(bs.W1, 2.35)
    ys = c.rows(ax, [[name for _, name in MODELS]])
    for y, (key, name) in zip(ys, MODELS, strict=True):
        for arm, arm_name, color in ARMS:
            for part, part_name, off, hollow in PARTS:
                v, lo, hi, n, n_all = data[key, arm, part]
                bs.series(ax, y + off, v, lo, hi, color=color, hollow=hollow, horizontal=True)
                print(f"{name:13s} {arm_name:8s} {part_name:9s} {v:6.2f}% [{lo:.2f}, {hi:.2f}]  ({n} of {n_all} responses)")  # fmt: skip
    ax.set_xlim(-5, 105)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Letters in single-character tokens (%)")
    bs.grid(ax, "x")
    handles = [bs.handle(color, label=name) for _, name, color in ARMS]
    handles += [bs.handle(bs.INK, label=name, hollow=hollow) for _, name, _, hollow in PARTS]
    bs.legend(ax, handles, loc="center")
    bs.title(fig, "Single-character tokens in reasoning and answer")
    print("wrote", bs.save(fig, "figA1_cot_transfer"))


if __name__ == "__main__":
    main()
