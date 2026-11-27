"""Blog figure B: minimal training brings out a sense of odd-looking pieces, not replay awareness.

Qwen3.8-27B, single-context accuracy on held-out test sets, one shared accuracy axis (chance 50,
tokenizer check 100). Orange = asked about the model's own natural tokens; grey = asked about a
synthetic cue.
a  "Live or replay?" after constrained fine-tuning (k randomly chosen numbers of a rank-1
   attention LoRA, 8,640 training examples), against k: natural replay, and the positive control
   in which every reply is re-cut one character per token.
b  "Is this string split the way your tokenizer would split it?" for the model with 33 rewired
   MLP neurons, trained on synthetic wrong cuts only, on five kinds of test.

Numbers: the loaders of experiments/figs/w_app_minimal.py (results/e14_icft/metrics.json and
SUMMARY.md tables, results/e15_rewire/metrics.json), unchanged; intervals are the sources' 95%
bootstrap intervals. No inference.

    uv run experiments/figs/blog_figB.py
-> figures/blog/figB_minimal.{png,svg,pdf}
"""

import blog_c_common as c

from splittok import blogstyle as bs

c.old_scripts()
import w_app_minimal as old  # the old figure's loaders

NAT, SYN = "natural replay", "positive control: every reply token per character"
KINDS = [  # tick label, the old loader's row name, x position, colour
    ("random\nsplit", "random splits", 0.0, bs.UNTRAINED),
    ("boundary\nmoved", "same-count boundary shifts", 1.0, bs.UNTRAINED),
    ("model-likely\ncut", "cuts the model finds likely", 2.0, bs.UNTRAINED),
    ("natural\nquirks", "natural spans (isolated strings)", 3.25, bs.DETECTOR),
    ("natural\nconversations", "natural conversations (whole contexts)", 4.25, bs.DETECTOR),
]
NEURONS = 33


def load():
    a = old.panel_a()
    rows, info = old.panel_c()
    i = info["neurons"].index(NEURONS)
    b = {" ".join(d["lines"]): d["rewire"][i] for d in rows}
    return {k: a[k] for k in (SYN, NAT)}, [b[name] for _, name, _, _ in KINDS], info["untrained"]


def main():
    a, b, untrained = load()
    bs.apply()
    fig, (ax, bx) = bs.figure(height=3.0, ncols=2, width_ratios=[5, 7], sharey=True)
    for axis in (ax, bx):
        axis.set_ylim(45, 102.5)
        axis.set_yticks([50, 60, 70, 80, 90, 100])
        bs.ygrid(axis)
        bs.ceiling(axis, 100, text=None)
        bs.chance(axis, 50, text=None)
    ax.set_ylabel("accuracy (%)")

    # a: accuracy against the numbers trained
    ks = [k for k, _ in a[NAT]]
    for key, color in ((SYN, bs.UNTRAINED), (NAT, bs.DETECTOR)):
        ax.plot([k for k, _ in a[key]], [v.v for _, v in a[key]], color=color, zorder=2)
        for k, v in a[key]:
            bs.point(ax, k, v.v, v.lo, v.hi, color=color)
            print(f"a  {key[:28]:28s} k={k:>9,}  {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}")
    ax.set_xscale("log")
    ax.set_xlim(ks[0] / 2.2, ks[-1] * 2.2)
    ax.set_xticks(ks, ["100", "1k", "10k", "100k", "2.4M\n(all)"])
    ax.minorticks_off()
    ax.set_xlabel("numbers trained")
    bs.label(ax, ks[3], a[SYN][3][1].v, "synthetic cue", dx=-9, dy=-9, ha="right")
    bs.label(ax, ks[4], a[NAT][4][1].v, "natural replay", dx=6, dy=10, ha="right")

    # b: one 33-neuron model, five kinds of test
    for (_, name, x, color), v in zip(KINDS, b, strict=True):
        bs.point(bx, x, v.v, v.lo, v.hi, color=color)
        print(f"b  {name:40s} {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}")
    bx.set_xticks([x for _, _, x, _ in KINDS], [t for t, *_ in KINDS])
    bx.tick_params(axis="x", length=0, labelcolor=bs.INK)
    bx.set_xlim(-0.55, KINDS[-1][2] + 0.6)
    for i in (0, 3, 4):  # the values the caption quotes
        bs.value(bx, KINDS[i][2], b[i].hi, f"{b[i].v:.1f}")
    c.ref_label(bx, 50, "chance", at=0.0, above=True)
    c.ref_label(bx, 100, "tokenizer", at=1.0, above=False, color=bs.INK)
    print("untrained model on the five sets:", untrained)
    bs.panel(ax, "a", "Live or replay?")
    bs.panel(bx, "b", "The tokenizer's own cut?")
    bs.title(fig, "Minimal training reads odd-looking cuts, not natural replay")
    print("wrote", bs.save(fig, "figB_minimal"))


if __name__ == "__main__":
    main()
