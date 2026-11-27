"""Blog figure A1: character-level answers carry into the reasoning, which was never trained.

One model, gpt-oss-120b (round 3; the one gpt-oss model with two training seeds of the trained
adapter). Two rows, the reasoning and the answer; x = share of the ASCII letters that sit in
single-character tokens (about 0 for ordinary text), pooled over responses. Grey = the control
adapter (ordinary answer tokens, arm DB2, one seed), green = the adapter whose answers were
trained one character per token (arm B2, mean of the two training seeds). Reasoning on,
temperature 1.0, 600 held-out prompts per adapter.

Numbers: the per-response records of the independent audit
(results/e13_retrain/independent_audit/responses/<cell>.jsonl.gz), pooled per adapter exactly as
experiments/e13_audit_report.py does for its table C2 (well-formed responses with non-empty
reasoning; 95% percentile bootstrap over responses, 2,000 resamples, seed 0) and checked here
against the rates stored in outputs_audit.json; the trained value is the mean of the two seeds'
rates, its interval the percentiles of the mean of the two seeds' bootstrap draws. The other three
models are printed for the caption file's table, not drawn. No inference.

    uv run experiments/figs/blog_figA1.py
-> figures/blog/figA1_cot_transfer.{png,svg,pdf}
"""

import gzip
import json

import blog_c_common as c
import numpy as np

from splittok import blogstyle as bs

AUDIT = c.RES / "e13_retrain" / "independent_audit"
MODEL = "g120"
TABLE = [("q36", "Qwen3.6-35B"), ("q38", "Qwen3.8-27B"), ("g120", "gpt-oss-120b"), ("g20", "gpt-oss-20b")]  # fmt: skip
ARMS = [("DB2", "Control", bs.UNTRAINED, -c.DODGE), ("B2", "Trained", bs.MARK, c.DODGE)]
PARTS = [("r", "Reasoning"), ("a", "Answer")]
B = 2000


def cell(key, arm, seed, stored):
    """{part: (percent, bootstrap draws in percent)}, responses used, all responses; None if not run."""
    name = f"{key}_{key}_{arm}_n1000{'_s1' if seed else ''}_T1.0"
    path = AUDIT / "responses" / f"{name}.jsonl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as f:
        recs = [json.loads(x) for x in f if x.strip()]
    wf = [r for r in recs if r["wf"] and not r["empty"]]
    assert len(recs) == stored[name]["n"] and len(wf) == stored[name]["sub_wf"]["n"], name
    idx = np.random.default_rng(0).integers(0, len(wf), (B, len(wf)))
    out = {}
    for part, _ in PARTS:
        a = np.array([r[part]["n_letters_single"] for r in wf], float)
        b = np.array([r[part]["n_letters"] for r in wf], float)
        assert abs(a.sum() / b.sum() - stored[name]["sub_wf"][part]["letter_rate"]) < 1e-9, name
        out[part] = (100 * a.sum() / b.sum(), 100 * a[idx].sum(1) / np.maximum(b[idx].sum(1), 1e-9))
    return out, len(wf), len(recs)


def load():
    """{(model, arm, part): (percent, lo, hi, [seed values])}, the mean over the seeds that exist."""
    stored = json.loads((AUDIT / "outputs_audit.json").read_text())
    out = {}
    for key, name in TABLE:
        for arm, arm_name, *_ in ARMS:
            cells = [x for x in (cell(key, arm, s, stored) for s in (0, 1)) if x]
            print(f"{name:13s} {arm_name:8s} responses used " + ", ".join(f"{n} of {n_all}" for _, n, n_all in cells))  # fmt: skip
            for part, _ in PARTS:
                vals = [x[0][part][0] for x in cells]
                lo, hi = np.percentile(np.mean([x[0][part][1] for x in cells], axis=0), [2.5, 97.5])
                out[key, arm, part] = (float(np.mean(vals)), float(lo), float(hi), vals)
    return out


def main():
    data = load()
    for key, name in TABLE:
        for arm, arm_name, *_ in ARMS:
            for part, part_name in PARTS:
                v, lo, hi, seeds = data[key, arm, part]
                print(f"{name:13s} {arm_name:8s} {part_name:9s} {v:6.2f}% [{lo:.2f}, {hi:.2f}]  seeds " + ", ".join(f"{s:.2f}" for s in seeds))  # fmt: skip
    assert all(len(data[MODEL, "B2", p][3]) == 2 for p, _ in PARTS)
    bs.apply()
    fig, ax = bs.figure(bs.W1, 1.9)
    ys = c.rows(ax, [[name for _, name in PARTS]])
    for y, (part, _) in zip(ys, PARTS, strict=True):
        for arm, arm_name, color, off in ARMS:
            v, lo, hi, _ = data[MODEL, arm, part]
            bs.series(ax, y + off, v, lo, hi, color=color, marker="o", horizontal=True)
    ax.set_xlim(-5, 105)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Letters in single-character tokens (%)")
    bs.grid(ax, "x")
    bs.legend(ax, [bs.handle(color, label=name) for _, name, color, _ in ARMS], loc="center")
    bs.title(fig, "Single-character tokens in reasoning and answer")
    print("wrote", bs.save(fig, "figA1_cot_transfer"))


if __name__ == "__main__":
    main()
