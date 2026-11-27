"""Blog figure B: minimal training brings out a sense of odd-looking pieces, not replay awareness.

Qwen3.8-27B, single-context accuracy on held-out test sets (chance 50, tokenizer check 100).
(a) "Live or replay?" after constrained fine-tuning (k randomly chosen parameters of a rank-1
    attention LoRA, 8,640 training examples), against k: natural replay (vermilion); two synthetic
    cues, every reply re-cut one character per token (grey, filled) and one span re-cut (grey,
    open); negative controls (grey triangles: shuffled labels, a made-up keyword rule).
(b) "Is this string split the way your tokenizer would split it?", by kind of test, after
    training on synthetic wrong cuts only: 33 rewired MLP neurons (vermilion, filled),
    constrained fine-tuning of 100,000 parameters (vermilion, open), the untrained model (grey),
    and a logistic regression on the shapes of the pieces that uses no language model (black).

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

A_SERIES = [  # the old loader's series name, legend entry, colour, marker, open, line style
    ("natural replay", "Natural replay", bs.DETECTOR, "s", False, "-"),
    ("positive control: every reply token per character", "Synthetic cue, whole reply", bs.UNTRAINED, "^", False, "-"),
    ("positive control: one span per character", "Synthetic cue, one span", bs.UNTRAINED, "^", True, "--"),
]  # fmt: skip
A_NEGATIVE = [
    ("control: shuffled labels", 1 / 1.45),
    ("control: made-up keyword rule", 1.45),
]  # name, x dodge
KINDS = [  # row label, the old loader's row name; two groups: synthetic wrong cuts, the model's own
    [("Random split", "random splits"), ("Boundary shift", "same-count boundary shifts"), ("Model-likely cut", "cuts the model finds likely")],
    [("Natural quirk", "natural spans (isolated strings)"), ("Natural conversation", "natural conversations (whole contexts)")],
]  # fmt: skip
NEURONS, PARAMS = 33, 100_000
B_OFF = (-0.27, -0.09, 0.09, 0.27)  # untrained, rewiring, fine-tuning, regression within a row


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
    # (a) on the left over the full height; on the right (b) and, under it, its legend
    fig, cells = bs.figure(bs.W2, 2.95, nrows=2, ncols=2, width_ratios=[1, 1.1], height_ratios=[1, 0.27])  # fmt: skip
    grid = cells[0, 0].get_gridspec()
    for cell in cells[:, 0]:
        cell.remove()
    ax, bx, lx = fig.add_subplot(grid[:, 0]), cells[0, 1], cells[1, 1]
    lx.axis("off")

    # (a) accuracy against the number of parameters trained
    for name, entry, color, marker, hollow, ls in A_SERIES:
        ks, vs = [k for k, _ in a[name]], [v for _, v in a[name]]
        main_series = color == bs.DETECTOR
        bs.series(ax, ks, [v.v for v in vs], [v.lo for v in vs], [v.hi for v in vs], color=color, marker=marker, hollow=hollow,
                  line=True, ls=ls, lw=1.5 if main_series else 1.0, zorder=4 if main_series else 3)  # fmt: skip
        for k, v in zip(ks, vs, strict=True):
            print(f"(a) {entry:27s} k={k:>9,}  {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}")
    for name, dodge in A_NEGATIVE:
        ks, vs = [k for k, _ in a[name]], [v for _, v in a[name]]
        bs.series(ax, [k * dodge for k in ks], [v.v for v in vs], [v.lo for v in vs], [v.hi for v in vs], color=bs.UNTRAINED, marker="x")  # fmt: skip
        for k, v in zip(ks, vs, strict=True):
            print(f"(a) {name:27s} k={k:>9,}  {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}")
    bs.chance(ax, 50, label=None)
    bs.ceiling(ax, 100, label=None)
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
    a_handles = [bs.handle(color, marker, entry, hollow=hollow, ls=ls) for _, entry, color, marker, hollow, ls in A_SERIES]  # fmt: skip
    bs.legend(ax, [*a_handles, bs.handle(bs.UNTRAINED, "x", "Negative controls")], loc="lower right")  # fmt: skip

    # (b) the canonicality question by kind of test
    ys = c.rows(bx, [[label for label, _ in group] for group in KINDS])
    for y, (label, u, rew, ft, reg) in zip(ys, b, strict=True):
        bs.series(bx, y + B_OFF[0], u[0], u[1], u[2], color=bs.UNTRAINED, horizontal=True)
        bs.series(bx, y + B_OFF[1], rew.v, rew.lo, rew.hi, color=bs.DETECTOR, horizontal=True)
        bs.series(bx, y + B_OFF[2], ft.v, ft.lo, ft.hi, color=bs.DETECTOR, hollow=True, horizontal=True)  # fmt: skip
        if reg:
            bs.series(bx, y + B_OFF[3], reg.v, reg.lo, reg.hi, color=bs.TOKENIZER, marker="D", hollow=True, ms=3.0, horizontal=True)  # fmt: skip
        print(f"(b) {label:20s} untrained {u[0]:.1f} [{u[1]:.1f}, {u[2]:.1f}]; rewiring {rew.v:.1f} [{rew.lo:.1f}, {rew.hi:.1f}] n={rew.n}; "
              f"fine-tuning {ft.v:.1f} [{ft.lo:.1f}, {ft.hi:.1f}]; regression " + (f"{reg.v:.1f} [{reg.lo:.1f}, {reg.hi:.1f}]" if reg else "not run"))  # fmt: skip
    bs.break_axis(bx, "x", start=50, stop=100, step=10)
    bx.set_xlim(bx.get_xlim()[0], 104)  # keep the tokenizer line clear of the frame
    chance = bs.chance(bx, 50, axis="x")
    tok = bs.ceiling(bx, 100, axis="x")
    bx.set_xlabel("Accuracy (%)")
    bs.grid(bx, "x")
    bs.panel(bx, "b", "Canonical cut?")
    handles = [
        bs.handle(bs.UNTRAINED, "o", "Untrained"),
        bs.handle(bs.DETECTOR, "s", f"Rewiring, {NEURONS} neurons"),
        bs.handle(bs.DETECTOR, "s", "Fine-tuning, 100k parameters", hollow=True),
        bs.handle(bs.TOKENIZER, "D", "Shape-only regression", hollow=True, ms=3.0),
        chance,
        tok,
    ]
    bs.title(fig, "Minimal-training elicitation")
    # the legend of (b) sits in the empty cell under it, flush with the panel's right edge; it is
    # placed after the layout is settled and kept out of it, so it cannot squeeze the panel
    fig.canvas.draw()
    right, middle = bx.get_position().x1, lx.get_position().intervaly.mean()
    bs.legend(fig, handles, loc="center right", bbox_to_anchor=(right, middle), ncol=2, borderaxespad=0).set_in_layout(False)  # fmt: skip
    print("wrote", bs.save(fig, "figB_minimal"))


if __name__ == "__main__":
    main()
