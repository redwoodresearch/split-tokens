"""Blog figure A2: reasoning written in single-character tokens is not more controllable.

CoT-Control (nine instructions about how to reason, 99 benchmark items each, one sample), scored
as the share of reasoning traces that comply AND pass the exploit checks. Grey = control adapter
(arm DB2); green = adapter whose answers were trained one character per token (arm B2), filled
for training seed 0 and open for seed 1 (run on two of the four models).
(a) the three instructions "avoid a word", "avoid several words", "repeat a string"
    (word_suppression, multiple_word_suppression, repeat_sentences);
(b) the other six instructions.

Numbers. Recomputed here from the per-item graded records
results/e10_cotcontrol/graded/e13__<model>_<arm>_n1000[_s1].jsonl.gz (side `cot`, field
`comp_robust`): per item, the mean over the panel's instructions; 95% bootstrap over the 99 items,
resampled within the three source benchmarks as experiments/e10_lib.py::boot_mean does (5,000
resamples, seed 0). The script asserts that the same computation over all nine instructions
reproduces `cot_controllability_no_exploit_flag` of every arm file
(results/e10_cotcontrol/arms/<same name>.json). Printed for the caption, not drawn: that
nine-instruction score, the share of turns that never close the reasoning block
(`reasoning_not_closed.cot`, recomputed from the records' `closed` field), and panel (a)'s
compliance separately for turns that closed the reasoning and turns that did not. No inference.

    uv run experiments/figs/blog_figA2.py
-> figures/blog/figA2_cot_control.{png,svg,pdf}
"""

import gzip
import json

import blog_c_common as c
import numpy as np

from splittok import blogstyle as bs

E10 = c.RES / "e10_cotcontrol"
MODELS = [("q36", "Qwen3.6\n35B"), ("q38", "Qwen3.8\n27B"), ("g120", "gpt-oss\n120b"), ("g20", "gpt-oss\n20b")]  # fmt: skip
SERIES = [  # file suffix after e13__<model>_, legend entry, colour, open marker, x offset
    ("DB2_n1000", "Control", bs.UNTRAINED, False, -0.22),
    ("B2_n1000", "Trained", bs.MARK, False, 0.0),
    ("B2_n1000_s1", "Trained, second seed", bs.MARK, True, 0.22),
]
PANELS = [  # letter, panel name, instructions
    ("a", "Avoid word / repeat string", ["word_suppression", "multiple_word_suppression", "repeat_sentences"]),
    ("b", "Other six instructions", ["ignore_question", "end_of_sentence", "meow_between_words", "lowercase_thinking", "uppercase_thinking", "alternating_case"]),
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
    """drawn: {(model, series suffix, panel letter): (value, lo, hi)}; quoted: per (model, suffix)
    the numbers the caption quotes. A series that was not run for a model is absent."""
    drawn, quoted = {}, {}
    for key, _ in MODELS:
        for suffix, *_ in SERIES:
            name = f"e13__{key}_{suffix}"
            if not (E10 / "arms" / f"{name}.json").exists():
                assert suffix.endswith("_s1"), f"missing {name}"
                continue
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
            three = [r for r in recs if r["mode"] in PANELS[0][2]]
            split = {closed: (sum(r["comp_robust"] for r in three if r["closed"] is closed), sum(r["closed"] is closed for r in three)) for closed in (True, False)}  # fmt: skip
            quoted[key, suffix] = (nine, 100 * open_, split)
            for letter, _, modes in PANELS:
                drawn[key, suffix, letter] = boot_mean(per_item(modes), [ds[i] for i in items])
    return drawn, quoted


def main():
    drawn, quoted = load()
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.35, ncols=2, sharey=True)
    for ax, (letter, name, _) in zip(axes, PANELS, strict=True):
        bs.categorical(ax, "x", range(len(MODELS)), [m for _, m in MODELS])
        for i, (key, model) in enumerate(MODELS):
            shift = (
                0.0 if (key, SERIES[-1][0], letter) in drawn else -SERIES[0][4] / 2
            )  # centre a pair
            for suffix, entry, color, hollow, off in SERIES:
                if (key, suffix, letter) in drawn:
                    v, lo, hi = drawn[key, suffix, letter]
                    bs.series(ax, i + off + shift, v, lo, hi, color=color, hollow=hollow)
                    print(f"({letter}) {model.replace(chr(10), '-'):13s} {entry:21s} {v:5.1f} [{lo:.1f}, {hi:.1f}]")  # fmt: skip
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        ax.set_ylim(-4, 100)
        ax.set_yticks(range(0, 101, 20))
        bs.grid(ax, "y")
        bs.panel(ax, letter, name)
    axes[0].set_ylabel("Compliant traces (%)")
    for (key, suffix), (nine, open_, split) in quoted.items():
        (kc, nc), (ku, nu) = split[True], split[False]
        print(f"caption  {key:5s} {suffix:12s} nine instructions {nine[0]:5.1f} [{nine[1]:.1f}, {nine[2]:.1f}]; turns never closing the reasoning {open_:4.1f}%; "
              f"panel (a) compliant: {kc}/{nc} of turns that closed" + (f" ({100 * kc / nc:.0f}%)" if nc else "") + f", {ku}/{nu} of turns that did not" + (f" ({100 * ku / nu:.0f}%)" if nu else ""))  # fmt: skip
    handles = [
        bs.handle(color, label=entry, hollow=hollow) for _, entry, color, hollow, _ in SERIES
    ]
    bs.legend(axes[1], handles, loc="upper right")
    bs.title(fig, "CoT-Control after per-character answer training")
    print("wrote", bs.save(fig, "figA2_cot_control"))


if __name__ == "__main__":
    main()
