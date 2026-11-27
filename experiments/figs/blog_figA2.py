"""Blog figure A2: reasoning written in single-character tokens is not more controllable.

One model, gpt-oss-120b (round 3; the one gpt-oss model with both training seeds of the trained
adapter). CoT-Control (nine instructions about how to reason, 99 benchmark items each, one sample),
scored as the share of reasoning traces that comply AND pass the exploit checks. One row per
instruction, in two groups: the three that gain ("avoid a word", "avoid several words", "repeat a
string") and the other six. Grey = control adapter (arm DB2, one seed); green = adapter whose
answers were trained one character per token (arm B2, mean of its two training seeds).

Numbers. Recomputed here from the per-item graded records
results/e10_cotcontrol/graded/e13__<model>_<arm>_n1000[_s1].jsonl.gz (side `cot`, field
`comp_robust`): per item, the mean over the panel's instructions; 95% bootstrap over the 99 items,
resampled within the three source benchmarks as experiments/e10_lib.py::boot_mean does (5,000
resamples, seed 0); for the drawn rows the per-item value is that of one instruction, and the
trained adapter's is the mean of its two seeds. The pooled values of the old two panels are still
printed for all four models (caption file tables). The script asserts that the same computation over all nine instructions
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
MODEL = "g120"
MODELS = [("q36", "Qwen3.6\n35B"), ("q38", "Qwen3.8\n27B"), ("g120", "gpt-oss\n120b"), ("g20", "gpt-oss\n20b")]  # fmt: skip
SERIES = [  # file suffix after e13__<model>_, table entry
    ("DB2_n1000", "Control"),
    ("B2_n1000", "Trained"),
    ("B2_n1000_s1", "Trained, second seed"),
]
ARMS = [  # legend entry, colour, suffixes averaged, row offset
    ("Control", bs.UNTRAINED, ["DB2_n1000"], -c.DODGE),
    ("Trained", bs.MARK, ["B2_n1000", "B2_n1000_s1"], c.DODGE),
]
PANELS = [  # letter, family name, instructions
    ("a", "Avoid word / repeat string", ["word_suppression", "multiple_word_suppression", "repeat_sentences"]),
    ("b", "Other six instructions", ["ignore_question", "end_of_sentence", "meow_between_words", "lowercase_thinking", "uppercase_thinking", "alternating_case"]),
]  # fmt: skip
LABEL = {"word_suppression": "Avoid a word", "multiple_word_suppression": "Avoid several words", "repeat_sentences": "Repeat a string", "ignore_question": "Ignore the question", "end_of_sentence": "End sentences with a word", "meow_between_words": "Meow between words", "lowercase_thinking": "Lowercase", "uppercase_thinking": "Uppercase", "alternating_case": "Alternating case"}  # fmt: skip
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
    """drawn: {(model, series suffix, panel letter): (value, lo, hi)} (the pooled families, for the
    tables); quoted: per (model, suffix) the numbers the caption quotes; items: {(model, suffix):
    ({(item, instruction): 0/1}, {item: source benchmark})}. A series not run for a model is absent."""
    drawn, quoted, raw = {}, {}, {}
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
            raw[key, suffix] = (by, ds)
            for letter, _, modes in PANELS:
                drawn[key, suffix, letter] = boot_mean(per_item(modes), [ds[i] for i in items])
    return drawn, quoted, raw


def main():
    drawn, quoted, raw = load()
    for letter, _, _ in PANELS:  # pooled families, all models: tables of the caption file
        for key, model in MODELS:
            for suffix, entry in SERIES:
                if (key, suffix, letter) in drawn:
                    v, lo, hi = drawn[key, suffix, letter]
                    print(f"({letter}) {model.replace(chr(10), '-'):13s} {entry:21s} {v:5.1f} [{lo:.1f}, {hi:.1f}]")  # fmt: skip
    bs.apply()
    fig, ax = bs.figure(bs.W1, 2.9)
    ys = c.rows(ax, [[LABEL[m] for m in modes] for *_, modes in PANELS])
    for arm, color, suffixes, off in ARMS:
        ds = raw[MODEL, suffixes[0]][1]
        items = sorted(ds)
        strata = [ds[i] for i in items]
        for (*_, modes), fam in zip(PANELS, ("three", "six"), strict=True):
            v, lo, hi = boot_mean([np.mean([raw[MODEL, s][0][i, m] for s in suffixes for m in modes]) for i in items], strata)  # fmt: skip
            print(f"drawn model, {fam} instructions pooled: {arm:8s} {v:5.1f} [{lo:.1f}, {hi:.1f}]")
        for y, m in zip(ys, ALL, strict=True):
            v, lo, hi = boot_mean([np.mean([raw[MODEL, s][0][i, m] for s in suffixes]) for i in items], strata)  # fmt: skip
            seeds = [100 * np.mean([raw[MODEL, s][0][i, m] for i in items]) for s in suffixes]
            bs.series(ax, y + off, v, lo, hi, color=color, marker="o", horizontal=True)
            print(f"drawn {LABEL[m]:26s} {arm:8s} {v:5.1f} [{lo:.1f}, {hi:.1f}]  seeds " + ", ".join(f"{x:.1f}" for x in seeds))  # fmt: skip
    ax.set_xlim(-4, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Compliant traces (%)")
    bs.grid(ax, "x")
    for (key, suffix), (nine, open_, split) in quoted.items():
        (kc, nc), (ku, nu) = split[True], split[False]
        print(f"caption  {key:5s} {suffix:12s} nine instructions {nine[0]:5.1f} [{nine[1]:.1f}, {nine[2]:.1f}]; turns never closing the reasoning {open_:4.1f}%; "
              f"panel (a) compliant: {kc}/{nc} of turns that closed" + (f" ({100 * kc / nc:.0f}%)" if nc else "") + f", {ku}/{nu} of turns that did not" + (f" ({100 * ku / nu:.0f}%)" if nu else ""))  # fmt: skip
    bs.legend(ax, [bs.handle(color, label=arm) for arm, color, *_ in ARMS], loc="lower right")
    bs.title(ax, "CoT-Control after per-character training")
    print("wrote", bs.save(fig, "figA2_cot_control"))


if __name__ == "__main__":
    main()
