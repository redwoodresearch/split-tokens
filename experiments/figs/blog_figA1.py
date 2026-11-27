"""Blog figure A1: character-level answers carry into the reasoning, which was never trained.

One row per model. x = share of the ASCII letters that sit in single-character tokens (about 0 for
ordinary text), pooled over responses. Grey = the control adapter (ordinary answer tokens, arm
DB2), teal = the adapter whose answers were trained one character per token (arm B2); filled =
reasoning, hollow = answer. Seed 0, reasoning on, temperature 1.0, 600 held-out prompts.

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
ARMS = [("DB2", bs.UNTRAINED), ("B2", bs.MARK)]  # control, trained
PARTS = [("r", "reasoning", -0.17, False), ("a", "answer", 0.17, True)]  # key, name, offset, hollow


def load():
    """{(model, arm, part): (percent, lo, hi, n responses)}; n of all responses per cell."""
    stored = json.loads((AUDIT / "outputs_audit.json").read_text())
    out = {}
    for key, _ in MODELS:
        for arm, _ in ARMS:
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
    fig, ax = bs.figure(height=2.75)
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("letters in single-character tokens (%)")
    # room above the first row for the names of the two clusters
    ys, _ = c.rows(ax, [(None, [name for _, name in MODELS])], top=1.05, bottom=0.6)
    for y, (key, name) in zip(ys, MODELS, strict=True):
        for arm, color in ARMS:
            for part, pname, off, hollow in PARTS:
                v, lo, hi, n, n_all = data[key, arm, part]
                bs.point(ax, y + off, v, lo, hi, color=color, horizontal=True, hollow=hollow, size=5.0 if hollow else 6.0)  # fmt: skip
                print(f"{name:13s} {arm:3s} {pname:9s} {v:6.2f}% [{lo:.2f}, {hi:.2f}]  ({n} of {n_all} responses)")  # fmt: skip
    for part, pname, off, _ in PARTS:  # name the two markers once, beside the first grey pair
        bs.label(ax, data[MODELS[0][0], "DB2", part][0], ys[0] + off, pname, dx=8)
    for key in (MODELS[0][0], MODELS[-1][0]):  # the two reasoning values the caption quotes
        v, lo, *_ = data[key, "B2", "r"]
        y = ys[[k for k, _ in MODELS].index(key)] + PARTS[0][2]
        bs.value(ax, lo, y, f"{v:.1f}", dx=-7, dy=0, ha="right", va="center")
    bs.label(ax, 0, ys[0] - 0.72, "control", dx=-4)
    bs.label(ax, 100, ys[0] - 0.72, "answers trained per character", dx=4, ha="right")
    bs.title(fig, "Character-level answers carry into reasoning that was never trained")
    print("wrote", bs.save(fig, "figA1_cot_transfer"))


if __name__ == "__main__":
    main()
