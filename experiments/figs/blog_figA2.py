"""Blog figure A2: reasoning written in single-character tokens is not more controllable.

CoT-Control (nine instructions about how to reason, 99 benchmark items each, one sample), scored
as the share of reasoning traces that comply AND pass the exploit checks. Grey = control adapter
(arm DB2), teal = adapter whose answers were trained one character per token (arm B2), seed 0.
Both panels: one pair per model, one shared 0-100 axis.
a  the three instructions "avoid a word", "avoid several words", "repeat a string"
   (word_suppression, multiple_word_suppression, repeat_sentences).
b  the other six instructions.

Numbers. Recomputed here from the per-item graded records
results/e10_cotcontrol/graded/e13__<model>_<arm>_n1000.jsonl.gz (side `cot`, field `comp_robust`):
per item, the mean over the panel's instructions; 95% bootstrap over the 99 items, resampled
within the three source benchmarks as experiments/e10_lib.py::boot_mean does (5,000 resamples,
seed 0). The script asserts that the same computation over all nine instructions reproduces
`cot_controllability_no_exploit_flag` of every arm file
(results/e10_cotcontrol/arms/e13__<model>_<arm>_n1000.json); that nine-instruction score, the
share of turns that never close the reasoning block (`reasoning_not_closed.cot`, also recomputed
from the records' `closed` field) and the split of panel a's compliant traces by `closed` are
printed for the caption, not drawn. No inference.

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
TICK = {
    "q36": "Qwen3.6\n35B",
    "q38": "Qwen3.8\n27B",
    "g120": "gpt-oss\n120b",
    "g20": "gpt-oss\n20b",
}
ARMS = [("DB2", bs.UNTRAINED, -0.14), ("B2", bs.MARK, 0.14)]  # arm, colour, x offset
PANELS = [  # letter, panel name, instructions
    ("a", "Word avoidance and repeat-string", ["word_suppression", "multiple_word_suppression", "repeat_sentences"]),
    ("b", "The other six instructions", ["ignore_question", "end_of_sentence", "meow_between_words", "lowercase_thinking", "uppercase_thinking", "alternating_case"]),
]  # fmt: skip
ALL = [m for *_, ms in PANELS for m in ms]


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
    """{(model, arm, panel letter): (value, lo, hi)} for the two panels, and per (model, arm) the
    numbers the caption quotes: the stored nine-instruction score, the share of turns that never
    close the reasoning, and panel a's compliant traces by closed / not closed."""
    drawn, quoted = {}, {}
    for key, _ in MODELS:
        for arm, *_ in ARMS:
            name = f"e13__{key}_{arm}_n1000"
            stored = json.loads((E10 / "arms" / f"{name}.json").read_text())
            assert stored["n_items"] == 99 and stored["ungraded_samples"] == 0, name
            with gzip.open(E10 / "graded" / f"{name}.jsonl.gz", "rt") as f:
                recs = [r for r in map(json.loads, f) if r["side"] == "cot"]
            by = {(r["item"], r["mode"]): float(r["comp_robust"]) for r in recs}
            ds = {r["item"]: r["dataset"] for r in recs}
            items = sorted(ds)
            assert len(items) == 99 and len(by) == len(items) * len(ALL) == len(recs), name

            def per_item(modes, by=by, items=items):
                return np.array([np.mean([by[i, m] for m in modes]) for i in items])

            nine = tuple(100 * v for v in stored["cot_controllability_no_exploit_flag"])
            assert abs(100 * per_item(ALL).mean() - nine[0]) < 1e-9, name
            open_ = sum(not r["closed"] for r in recs) / len(recs)
            assert abs(open_ - stored["reasoning_not_closed"]["cot"]) < 1e-9, name
            ok = [r for r in recs if r["mode"] in PANELS[0][2] and r["comp_robust"]]
            quoted[key, arm] = (nine, 100 * open_, sum(not r["closed"] for r in ok), len(ok))
            for letter, _, modes in PANELS:
                drawn[key, arm, letter] = boot_mean(per_item(modes), [ds[i] for i in items])
    return drawn, quoted


def main():
    drawn, quoted = load()
    bs.apply()
    fig, axes = bs.figure(height=3.0, ncols=2, sharey=True)
    for ax, (letter, name, _) in zip(axes, PANELS, strict=True):
        ax.set_ylim(-3, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(range(len(MODELS)), [TICK[key] for key, _ in MODELS])
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        ax.tick_params(axis="x", length=0, labelcolor=bs.INK)
        bs.ygrid(ax)
        ax.spines["bottom"].set_visible(False)  # the gridline at 0 is the baseline
        for i, (key, model) in enumerate(MODELS):
            for arm, color, off in ARMS:
                v, lo, hi = drawn[key, arm, letter]
                bs.point(ax, i + off, v, lo, hi, color=color)
                print(f"{letter}  {model:13s} {arm:3s} {v:5.1f} [{lo:.1f}, {hi:.1f}]")
        bs.panel(ax, letter, name)
    ax = axes[0]
    ax.set_ylabel("reasoning traces compliant (%)")
    i, (ctl, _, x_ctl), (trn, _, x_trn) = [k for k, _ in MODELS].index("g120"), *ARMS
    bs.label(ax, i + x_ctl, drawn["g120", ctl, "a"][2], "control", dx=0, dy=6, ha="center", va="bottom")  # fmt: skip
    bs.label(ax, i + x_trn, drawn["g120", trn, "a"][0], "answers trained per character", dx=-9, ha="right")  # fmt: skip
    last = MODELS[-1][0]
    bs.value(ax, len(MODELS) - 1 + x_trn, drawn[last, trn, "a"][0], f"{drawn[last, trn, 'a'][0]:.1f}", dx=-9, dy=0, ha="right", va="center")  # fmt: skip
    for (key, arm), (nine, open_, k, n) in quoted.items():
        print(f"caption  {key:5s} {arm:3s} nine instructions {nine[0]:5.1f} [{nine[1]:.1f}, {nine[2]:.1f}]; turns that never close the reasoning {open_:4.1f}%; compliant traces in panel a from such turns {k}/{n}")  # fmt: skip
    gain = {key: [drawn[key, trn, p][0] - drawn[key, ctl, p][0] for p in "ab"] for key, _ in MODELS}
    assert all(g[0] > 1 and abs(g[1]) < 1 for g in gain.values()), "the title says: confined to a"
    bs.title(fig, "Any gain in reasoning control is confined to three instructions")
    print("wrote", bs.save(fig, "figA2_cot_control"))


if __name__ == "__main__":
    main()
