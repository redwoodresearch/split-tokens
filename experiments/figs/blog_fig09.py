"""Blog fig09: a model trained to mark its own replies tells live from replay.

Panel a: live-vs-replay balanced accuracy (x 100, the axis of fig07) against the number of
training conversations, Qwen3.6-35B-A3B mark LoRA (E3, Tinker); grey = untrained model (0) and
the two control fine-tunes (1,000); orange line = the best detector of natural quirks (fig07's
last rung); hollow diamond = the 1,000-conversation adapter re-run on self-hosted GPUs, pooled
over its four samples. Panel b: share of replies that carry a non-canonical token.

    uv run experiments/figs/blog_fig09.py   -> figures/blog/fig09_mark.{png,svg,pdf}
"""

import math

import blog_b_common as B
from blog_b_common import L, bs

NAME = "fig09_mark"
SIZES = (10, 30, 100, 300, 1000, 3000)
X0 = 0.42  # where "0 training conversations" sits, left of the break in the log axis
XLIM = (0.12, 3.72)


def xpos(n: int) -> float:
    return math.log10(n) if n else X0


def pct(e: L.Est) -> L.Est:
    """A proportion from L.mark_bal as a percentage."""
    return L.Est(100 * e.v, 100 * e.lo, 100 * e.hi, e.n, e.src, e.note)


def xaxis(ax):
    """Log axis of training conversations with the untrained model at 0, left of a break."""
    ax.set_xlim(*XLIM)
    ax.set_xticks([X0, 1, 2, 3], ["0", "10", "100", "1,000"])
    ax.set_xticks([xpos(30), xpos(300), xpos(3000)], minor=True)
    ax.set_xlabel("training conversations")
    ax.spines["bottom"].set_visible(False)
    tr = ax.get_xaxis_transform()
    kw = {
        "color": "#b9bcc2",
        "lw": 0.8,
        "transform": tr,
        "clip_on": False,
        "solid_capstyle": "butt",
    }
    gap = (0.66, 0.76)
    ax.plot([XLIM[0], gap[0]], [0, 0], **kw)
    ax.plot([gap[1], XLIM[1]], [0, 0], **kw)
    for g in gap:  # the two strokes of the break
        ax.plot([g - 0.02, g + 0.02], [-0.022, 0.022], **kw)


def main():
    bs.apply()
    read = {n: pct(L.mark_bal("e3", f"arm1w_space_n{n}")) for n in SIZES}
    base = pct(L.mark_bal("e3", "arm1_space_base"))
    controls = [pct(L.mark_bal("e3", f"arm1w_space_n1000_{c}")) for c in ("shuffled", "canonical")]
    rerun = B.mark_selfhosted_pooled()
    natural = L.e6_conv("q36_mixc_from_canon800")["acc"]
    write = {n: L.mark_rate(f"arm1w_space_n{n}", "turns_any_noncanonical") for n in SIZES}
    write0 = L.mark_rate("arm1_space_base", "turns_any_noncanonical")

    fig, (ax, bx) = bs.figure(3.0, ncols=2, width_ratios=[1.62, 1])

    # a: reading
    bs.ygrid(ax)
    xaxis(ax)
    ax.set_ylim(45.5, 104.5)
    ax.set_yticks(range(50, 101, 10))
    ax.set_ylabel("live vs replay told apart (%)")
    bs.chance(ax, 50)
    ax.axhline(natural.v, color=bs.DETECTOR, lw=1.2, zorder=1)
    ax.annotate(
        f"best detector of natural quirks  {natural.v:.1f}",
        (1, natural.v),
        xycoords=("axes fraction", "data"),
        xytext=(-2, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=bs.BASE - 1,
    )
    ax.plot([xpos(n) for n in SIZES], [read[n].v for n in SIZES], color=bs.MARK, zorder=2.5)
    # the self-hosted re-run is the same adapter: an outline around its Tinker point at 1,000
    bs.point(ax, 3, rerun.v, color=bs.MARK, hollow=True, marker="D", size=10, mew=1.2, zorder=2.8)
    for n in SIZES:
        bs.point(ax, xpos(n), read[n].v, read[n].lo, read[n].hi, color=bs.MARK)
    bs.point(ax, X0, base.v, base.lo, base.hi, color=bs.UNTRAINED)
    for dx, c in zip((-0.06, 0.06), controls, strict=True):
        bs.point(ax, 3 + dx, c.v, c.lo, c.hi, color=bs.UNTRAINED)
    bs.label(ax, 3, 50, "controls", dx=0, dy=7, ha="center", va="bottom")
    bs.value(ax, xpos(100), read[100].v, B.num(read[100].v), dx=0, dy=-7, va="top")
    bs.value(ax, xpos(300), read[300].v, B.num(read[300].v), dx=0, dy=6)
    bs.label(ax, xpos(3000), read[3000].v, "mark-trained model", dx=4, dy=-15, ha="right")
    bs.panel(ax, "a", "Reading the mark")

    # b: writing
    bs.ygrid(bx)
    xaxis(bx)
    bx.set_ylim(-9, 109)  # 0-100 spans what 50-100 spans in panel a: the grids line up
    bx.set_yticks(range(0, 101, 20))
    bx.set_ylabel("replies carrying the mark (%)")
    bx.plot([xpos(n) for n in SIZES], [write[n].v for n in SIZES], color=bs.MARK, zorder=2.5)
    for n in SIZES:
        bs.point(bx, xpos(n), write[n].v, write[n].lo, write[n].hi, color=bs.MARK)
    bs.point(bx, X0, write0.v, write0.lo, write0.hi, color=bs.UNTRAINED)
    bs.panel(bx, "b", "Writing the mark")

    bs.title(fig, "A model trained to mark its replies tells live from replay at 99%")
    print(bs.save(fig, NAME))
    for k, e in [(f"read n={n}", read[n]) for n in SIZES] + [("untrained", base), ("shuffled", controls[0]), ("no marks", controls[1]), ("self-hosted pooled", rerun), ("natural", natural)] + [(f"write n={n}", write[n]) for n in SIZES] + [("write untrained", write0)]:  # fmt: skip
        print(f"  {k:20s} {e.v:6.2f} {e.ci(2)}  n={e.n}")
    asked = L.e6_conv("q36_mix_from_canon200", "e2_nat_div")["acc"]  # quoted in the caption
    print(f"  natural-quirk detector asked 'live or replay?': {asked.v:.1f} {asked.ci()}")


if __name__ == "__main__":
    main()
