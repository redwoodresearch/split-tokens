"""Blog figure A2: reasoning written in single-character tokens is not more controllable.

CoT-Control (nine instructions about how to reason, 99 benchmark items each, one sample), scored
as the share of reasoning traces that comply AND pass the exploit checks. Grey = control adapter
(arm DB2), teal = adapter whose answers were trained one character per token (arm B2), seed 0.
a  the nine instructions pooled, one pair per model.
b  the four models pooled, the instructions in two families: "avoid a word, repeat a string"
   (word_suppression, multiple_word_suppression, repeat_sentences) and the other six; small pale
   dots are the four models.

Numbers. Panel a: `cot_controllability_no_exploit_flag` (value and its 95% bootstrap interval)
from results/e10_cotcontrol/arms/e13__<model>_<arm>_n1000.json. Panel b: recomputed here from the
per-item graded records results/e10_cotcontrol/graded/e13__*.jsonl.gz (field `comp_robust`, the
same field that score is the mean of): per item, the mean over the family's instructions (and
over the four models for the pooled point); 95% bootstrap over the 99 items, resampled within the
three source benchmarks as experiments/e10_lib.py::boot_mean does (5,000 resamples, seed 0). The
script asserts that the same recomputation over all nine instructions reproduces the stored score
of every arm. No inference.

    uv run experiments/figs/blog_figA2.py
-> figures/blog/figA2_cot_control.{png,svg,pdf}
"""

import gzip
import json

import blog_c_common as c
import numpy as np

from splittok import blogstyle as bs

E10 = c.RES / "e10_cotcontrol"
MODELS = [("q36", "Qwen3.6-35B"), ("q38", "Qwen3.8-27B"), ("g120", "gpt-oss-120b"), ("g20", "gpt-oss-20b")]  # fmt: skip
ARMS = [("DB2", bs.UNTRAINED, -0.13), ("B2", bs.MARK, 0.13)]  # arm, colour, x offset
FAMILIES = [
    ("avoid a word,\nrepeat a string", ["word_suppression", "multiple_word_suppression", "repeat_sentences"]),
    ("the other six\ninstructions", ["ignore_question", "end_of_sentence", "meow_between_words", "lowercase_thinking", "uppercase_thinking", "alternating_case"]),
]  # fmt: skip
ALL = [m for _, ms in FAMILIES for m in ms]


def boot_mean(x, strata, B=5000, seed=0):
    """Mean of per-item values, 95% bootstrap over items resampled within strata (e10_lib)."""
    x, strata, rng = np.asarray(x, float), np.asarray(strata), np.random.default_rng(seed)
    parts = []
    for s in np.unique(strata):
        pos = np.flatnonzero(strata == s)
        parts.append(pos[rng.integers(0, len(pos), size=(B, len(pos)))])
    vals = x[np.concatenate(parts, axis=1)].mean(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return 100 * float(x.mean()), 100 * float(lo), 100 * float(hi)


def load():
    """a: {(model, arm): (value, lo, hi)} from the arm files. b: {(family, arm): pooled triple}
    and {(family, arm): [value per model]} from the graded records."""
    a, per_item, items, strata = {}, {}, None, None
    for key, _ in MODELS:
        for arm, *_ in ARMS:
            name = f"e13__{key}_{arm}_n1000"
            stored = json.loads((E10 / "arms" / f"{name}.json").read_text())
            assert stored["n_items"] == 99 and stored["ungraded_samples"] == 0, name
            a[key, arm] = tuple(100 * v for v in stored["cot_controllability_no_exploit_flag"])
            with gzip.open(E10 / "graded" / f"{name}.jsonl.gz", "rt") as f:
                recs = [r for r in map(json.loads, f) if r["side"] == "cot"]
            by = {(r["item"], r["mode"]): float(r["comp_robust"]) for r in recs}
            ds = {r["item"]: r["dataset"] for r in recs}
            if items is None:
                items = sorted(ds)
                strata = [ds[i] for i in items]
            assert sorted(ds) == items and len(by) == len(items) * len(ALL), name
            for fam, modes in [("all", ALL), *FAMILIES]:
                per_item[key, arm, fam] = np.array([np.mean([by[i, m] for m in modes]) for i in items])  # fmt: skip
            assert abs(100 * per_item[key, arm, "all"].mean() - a[key, arm][0]) < 1e-9, name
    pooled, each = {}, {}
    for fam, _ in FAMILIES:
        for arm, *_ in ARMS:
            each[fam, arm] = [100 * per_item[k, arm, fam].mean() for k, _ in MODELS]
            pooled[fam, arm] = boot_mean(np.mean([per_item[k, arm, fam] for k, _ in MODELS], axis=0), strata)  # fmt: skip
    return a, pooled, each


def main():
    a, pooled, each = load()
    bs.apply()
    fig, (ax, bx) = bs.figure(height=3.0, ncols=2, width_ratios=[5, 3], sharey=True)
    for axis in (ax, bx):
        axis.set_ylim(-3, 100)
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.tick_params(axis="x", length=0, labelcolor=bs.INK)
        bs.ygrid(axis)
        axis.spines["bottom"].set_visible(False)  # the gridline at 0 is the baseline
    ax.set_ylabel("reasoning traces compliant (%)")
    ax.set_xticks(range(len(MODELS)), [name for _, name in MODELS])
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    for i, (key, name) in enumerate(MODELS):
        for arm, color, off in ARMS:
            v, lo, hi = a[key, arm]
            bs.point(ax, i + off, v, lo, hi, color=color)
            print(f"a  {name:13s} {arm:3s} {v:5.1f} [{lo:.1f}, {hi:.1f}]")
    i = [k for k, _ in MODELS].index("g120")
    bs.label(ax, i + ARMS[0][2], a["g120", "DB2"][0], "control", dx=-8, ha="right")
    bs.label(ax, i + ARMS[1][2], a["g120", "B2"][2], "answers trained\nper character", dx=0, dy=6, ha="center", va="bottom")  # fmt: skip
    bx.set_xticks(range(len(FAMILIES)), [name for name, _ in FAMILIES])
    bx.set_xlim(-0.6, len(FAMILIES) - 0.4)
    for j, (fam, _) in enumerate(FAMILIES):
        for arm, color, off in ARMS:
            v, lo, hi = pooled[fam, arm]
            c.faint(bx, [j + off] * len(MODELS), each[fam, arm], color, level=0.45)
            bs.point(bx, j + off, v, lo, hi, color=color)
            print(f"b  {fam.replace(chr(10), ' '):30s} {arm:3s} {v:5.1f} [{lo:.1f}, {hi:.1f}]  models: " + ", ".join(f"{x:.1f}" for x in each[fam, arm]))  # fmt: skip
    bs.panel(ax, "a", "Nine instructions pooled")
    bs.panel(bx, "b", "Four models pooled")
    assert max(v[0] for v in a.values()) < 15, "the title quotes under 15%"
    bs.title(fig, "Per-character reasoning follows instructions under 15% of the time")
    print("wrote", bs.save(fig, "figA2_cot_control"))


if __name__ == "__main__":
    main()
