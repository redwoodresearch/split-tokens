"""Shared helpers of the blog figures fig13, fig14, figA1, figA2, figB and figC.

Only layout helpers that `splittok/blogstyle.py` does not have, and small statistics used by more
than one script. Everything here reads nothing and draws with blogstyle colours and sizes.
Candidates to move into blogstyle: `rows` (all three groups wrote one), `stem`, `faint`,
`ref_label`.
"""

import sys

import matplotlib.transforms as mtransforms
import numpy as np

from splittok import blogstyle as bs

ROOT = bs.ROOT
RES = ROOT / "results"
EXP = ROOT / "experiments"


def old_scripts() -> None:
    """Make the earlier report scripts importable, to reuse their loaders."""
    for p in (EXP, EXP / "figs"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


# ---- statistics ----------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson interval of k successes in n trials, in percent."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return 100 * max(c - h, 0.0), 100 * min(c + h, 1.0)


def boot_ratio(num, den, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """sum(num) / sum(den) with a 95% percentile bootstrap interval over the rows."""
    a, b = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(a), (B, len(a)))
    v = a[idx].sum(1) / np.maximum(b[idx].sum(1), 1e-9)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(a.sum() / b.sum()), float(lo), float(hi)


# ---- layout --------------------------------------------------------------------------------------
def rows(ax, groups, gap: float = 0.55, top: float = 0.65, bottom: float = 0.45):
    """Rows of a horizontal dot plot, read top to bottom (the same look as the `rows` helpers of
    blog_a_common and blog_b_common: ink labels at the axis, vertical gridlines, no spine), with
    optional group headers.

    groups: [(header or None, [row label, ...]), ...]. A header takes a row of its own and is
    written in bold, flush with the left edge of the figure. Returns (y of every row in order,
    y of every header). The value axis is left to the caller."""
    y, ys, labels, heads = 0.0, [], [], []
    for head, labs in groups:
        if head:
            heads.append((y, head))
            y += 1.0
        for lab in labs:
            ys.append(y)
            labels.append(lab)
            y += 1.0
        y += gap
    ax.set_ylim(y - gap - 1 + bottom, -top)
    ax.set_yticks(ys, labels)
    bs.xgrid(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8, labelcolor=bs.INK, labelsize=bs.BASE - 1)
    edge = mtransforms.blended_transform_factory(ax.figure.transFigure, ax.transData)
    for yy, head in heads:
        t = ax.text(0.01, yy, head, transform=edge, ha="left", va="center", fontweight="bold", fontsize=bs.BASE, color=bs.INK)  # fmt: skip
        t.set_in_layout(False)  # the row labels, which are wider, set the width of the column
    return ys, [yy for yy, _ in heads]


def stem(ax, y, x0, x1, color):
    """Thin pale line from a reference value to an estimate (as blog_b_common.stem)."""
    ax.plot([x0, x1], [y, y], color=bs.tint(color, 0.55), lw=1.0, solid_capstyle="butt", zorder=1.5)


def faint(ax, x, y, color, size: float = 3.2, level: float = 0.55, **kw):
    """Small pale dots behind a pooled estimate: the seeds or models it was pooled from."""
    kw = {"marker": "o", "ls": "none", "ms": size, "mfc": bs.tint(color, level), "mew": 0, "zorder": 2} | kw  # fmt: skip
    return ax.plot(x, y, **kw)


def ref_label(ax, value, text, at: float = 0.0, above: bool = True, color=bs.MUTED):
    """Name a horizontal reference line at a chosen place along it (axes fraction `at`), for
    panels where the far right end, which bs.chance and bs.ceiling use, is occupied by data."""
    ax.annotate(
        text,
        (at, value),
        xycoords=("axes fraction", "data"),
        xytext=(2 if at < 0.5 else -2, 3 if above else -3),
        textcoords="offset points",
        ha="left" if at < 0.5 else "right",
        va="bottom" if above else "top",
        color=color,
        fontsize=bs.BASE - 1,
    )
