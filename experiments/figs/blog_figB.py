"""Blog figure B: minimal training brings out a sense of odd-looking pieces, not replay awareness.

One model, Qwen3.8-27B: the only one with both experiments (the sparse rewiring of panel (b) was
not run on Qwen3.6-35B, a mixture of experts). Single-context accuracy on held-out test sets
(chance 50, dashed). Round 3: colour alone names a series, one marker shape, short legends.
(a) "Live or replay?" after constrained fine-tuning (k randomly chosen parameters of a rank-1
    attention LoRA, 8,640 training examples), against k: natural replay (vermilion) and a synthetic
    cue, every reply re-cut one character per token (grey).
(b) "Is this string split the way your tokenizer would split it?", by kind of test: the untrained
    model (grey), 33 rewired MLP neurons trained on synthetic wrong cuts only (vermilion), and a
    logistic regression on the shapes of the pieces that uses no language model (black).
No longer drawn, still printed for the caption file: the one-span cue and the negative controls
of (a), constrained fine-tuning of 100,000 parameters in (b), the tokenizer-check line.

Numbers: the loaders of experiments/figs/w_app_minimal.py (results/e14_icft/metrics.json and
SUMMARY.md tables, results/e15_rewire/metrics.json, results/e6_canonicality/baseline.json),
unchanged; intervals are the sources' 95% bootstrap intervals. No inference.

    uv run experiments/figs/blog_figB.py
-> figures/blog/figB_minimal.{png,svg,pdf}
"""

import blog_c_common as c

from splittok import blogstyle as bs

c.old_scripts()
import w_app_minimal as old  # the old figure's loaders

A_SERIES = [  # the old loader's series name, legend entry, colour (None: printed, not drawn)
    ("natural replay", "Natural replay", bs.DETECTOR),
    ("positive control: every reply token per character", "Synthetic cue", bs.UNTRAINED),
    ("positive control: one span per character", "Synthetic cue, one span", None),
    ("control: shuffled labels", "Shuffled labels", None),
    ("control: made-up keyword rule", "Made-up keyword rule", None),
]  # fmt: skip
KINDS = [  # row label, the old loader's row name; two groups: synthetic wrong cuts, the model's own
    [("Random split", "random splits"), ("Boundary shift", "same-count boundary shifts"), ("Model-likely cut", "cuts the model finds likely")],
    [("Natural quirk", "natural spans (isolated strings)"), ("Natural conversation", "natural conversations (whole contexts)")],
]  # fmt: skip
NEURONS, PARAMS = 33, 100_000
B_OFF = (-0.24, 0.0, 0.24)  # untrained, rewiring, regression within a row


def load():
    a = old.panel_a()
    rows, info = old.panel_c()
    by = {" ".join(d["lines"]): d for d in rows}
    i, j = info["neurons"].index(NEURONS), list(old.ICFT_ROWS).index(PARAMS)
    sets = dict(zip([" ".join(cut[0]) for cut in old.CUTS], [cut[2] for cut in old.CUTS], strict=True))  # fmt: skip
    b = []
    for group in KINDS:
        for label, name in group:
            d = by[name]
            u = info["untrained"][sets[name]]  # value, lo, hi in percent, from e15 metrics "base"
            b.append((label, u, d["rewire"][i], d["icft"][j], d["reg"]))
    return a, b


def main():
    a, b = load()
    bs.apply()
    fig, (ax, bx) = bs.figure(bs.W2, 2.5, ncols=2, width_ratios=[1, 1.1])

    # (a) accuracy against the number of parameters trained
    for name, entry, color in A_SERIES:
        ks, vs = [k for k, _ in a[name]], [v for _, v in a[name]]
        if color:
            main_series = color == bs.DETECTOR
            bs.series(ax, ks, [v.v for v in vs], [v.lo for v in vs], [v.hi for v in vs], color=color, marker="o", label=entry,
                      line=True, lw=1.5 if main_series else 1.0, zorder=4 if main_series else 3)  # fmt: skip
        for k, v in zip(ks, vs, strict=True):
            print(f"(a) {entry:27s} k={k:>9,}  {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}" + ("" if color else "  (not drawn)"))  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlim(45, 6e6)
    ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
    ax.set_ylim(0, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Parameters trained")
    ax.set_ylabel("Accuracy (%)")
    bs.grid(ax, "y")
    bs.grid(ax, "x", minor=False)
    bs.panel(ax, "a", "Live or replay?")
    bs.chance(ax, 50)  # after the series, so it is the last legend entry
    bs.legend(ax, loc="lower left")

    # (b) the canonicality question by kind of test
    ys = c.rows(bx, [[label for label, _ in group] for group in KINDS])
    for y, (label, u, rew, ft, reg) in zip(ys, b, strict=True):
        bs.series(bx, y + B_OFF[0], u[0], u[1], u[2], color=bs.UNTRAINED, marker="o", horizontal=True)  # fmt: skip
        bs.series(bx, y + B_OFF[1], rew.v, rew.lo, rew.hi, color=bs.DETECTOR, marker="o", horizontal=True)  # fmt: skip
        if reg:
            bs.series(bx, y + B_OFF[2], reg.v, reg.lo, reg.hi, color=bs.TOKENIZER, marker="o", horizontal=True)  # fmt: skip
        print(f"(b) {label:20s} untrained {u[0]:.1f} [{u[1]:.1f}, {u[2]:.1f}]; rewiring {rew.v:.1f} [{rew.lo:.1f}, {rew.hi:.1f}] n={rew.n}; "
              f"fine-tuning (not drawn) {ft.v:.1f} [{ft.lo:.1f}, {ft.hi:.1f}]; regression " + (f"{reg.v:.1f} [{reg.lo:.1f}, {reg.hi:.1f}]" if reg else "not run"))  # fmt: skip
    bs.break_axis(bx, "x", start=50, stop=100, step=10)
    chance = bs.chance(bx, 50, axis="x")
    bx.set_xlabel("Accuracy (%)")
    bs.grid(bx, "x")
    bs.panel(bx, "b", "Canonical cut?")
    handles = [
        bs.handle(bs.UNTRAINED, "o", "Untrained"),
        bs.handle(bs.DETECTOR, "o", f"{NEURONS} rewired neurons"),
        bs.handle(bs.TOKENIZER, "o", "Shape-only regression"),
        chance,
    ]
    bs.legend(bx, handles, loc="lower right")
    bs.title(fig, "Minimal-training elicitation")
    print("wrote", bs.save(fig, "figB_minimal"))


if __name__ == "__main__":
    main()
