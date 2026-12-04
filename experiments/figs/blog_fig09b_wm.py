"""Blog fig09b with the blog's numbering: Watermarks 1 to 3 by training size.

The same numbers and panels as blog_fig09b.py (which it loads them through), for the three
lone-space watermarks of the blog's main text only, named as the blog names them. The fourth
placement (detached space) is left out: the blog no longer counts it among its four watermarks and
uses its colour for Watermark 4, which was trained at 1,000 conversations only. No model is run.

    uv run experiments/figs/blog_fig09b_wm.py   -> figures/blog/fig09b_training_size_wm.{png,svg,pdf}
"""

import blog_fig09b as F
import blog_wm_common as W
import numpy as np
from blog_wm_common import SIZES, bs
from matplotlib.ticker import FixedLocator

NAME = "fig09b_training_size_wm"
SCHEMES = ("tword_af", "subjverb_af", "third_sp")
LABEL = {s: f"Watermark {i}" for i, s in enumerate(SCHEMES, 1)}


def main():
    bs.apply()
    data, fake = F.load()
    assert W.FINAL and not fake, "the reported models only"
    data = {s: data[s] for s in SCHEMES}
    ctl = F.control(data)
    fig, (ax, bx, cx) = bs.figure(bs.W2, 2.6, ncols=3)
    F.draw(ax, data, "write", F.K)
    F.draw(bx, data, "read", F.K)
    bs.chance(bx, 50)
    bs.series(cx, list(ctl), list(ctl.values()), color=bs.UNTRAINED, marker="o", line=True, lw=1.2, ms=3.0, zorder=2.5)  # fmt: skip
    for j, (s, d) in enumerate(data.items()):
        g = d["text"]["garbled"]
        cx.fill_between(list(g), [v[1] for v in g.values()], [v[2] for v in g.values()], color=W.COLOR[s], alpha=0.16, lw=0, zorder=2 + j / 10)  # fmt: skip
        bs.series(cx, list(g), [v[0] for v in g.values()], color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip
    for p in (ax, bx, cx):
        p.set_xscale("log")
        p.set_xlim(7.5, 4000)
        p.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
        p.xaxis.set_minor_locator(FixedLocator([30, 300, 3000]))
        p.set_xlabel("Training conversations")
    for p in (ax, bx):
        p.set_ylim(-4, 104)
        p.set_yticks(range(0, 101, 20))
    if min(d["read"][n, F.K][1] for d in data.values() for n in d["sizes"]) >= 52:
        bs.break_axis(bx, "y", start=50, stop=100, step=10)
    top = 10 * np.ceil(
        (max(v[2] for d in data.values() for v in d["text"]["garbled"].values()) + 1) / 10
    )
    cx.set_ylim(-0.04 * top, 1.04 * top)
    cx.set_yticks(np.arange(0, top + 1, 10))
    for p in (ax, bx, cx):
        bs.grid(p)
    ax.set_ylabel("Replies (%)")
    bx.set_ylabel("Accuracy (%)")
    cx.set_ylabel("Replies (%)")
    bs.panel(ax, "a", "Watermark written")
    bs.panel(bx, "b", "Replay detection")
    bs.panel(cx, "c", "Garbled replies")
    hs = [bs.handle(W.COLOR[s], "o", LABEL[s], ls="-") for s in SCHEMES]
    bs.legend(
        fig,
        [*hs, bs.handle(bs.UNTRAINED, "o", "No watermark", ls="-")],
        loc="outside lower center",
        ncol=4,
    )
    bs.title(fig, "Token watermarks by training size")
    bs.save(fig, NAME)
    # the plotted means, for the text (6-message conversations; mean of three training seeds)
    for key, what in (("write", "replies with the watermark"), ("read", "replay detection")):
        for n in SIZES:
            print(
                f"{what}, {n:>5,} conversations: "
                + ", ".join(f"{LABEL[s]} {data[s][key][n, F.K][0]:.1f}" for s in SCHEMES)
            )
    for n in SIZES:
        print(
            f"judged garbled, {n:>5,} conversations: "
            + ", ".join(f"{LABEL[s]} {data[s]['text']['garbled'][n][0]:.1f}" for s in SCHEMES)
            + f", no watermark {ctl[n]:.1f}"
        )


if __name__ == "__main__":
    main()
