"""Shared helpers of the blog figures fig13, fig14, figA1, figA2, figB and figC (round 2).

Style comes from `splittok.blogstyle` (version 2); nothing here changes it. What is here: small
statistics used by more than one script, and `rows`, a category axis read top to bottom that can
leave a gap between groups of rows (candidate for the style module, next to `bs.categorical`).
"""

import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

from splittok import blogstyle as bs

ROOT = bs.ROOT
RES = ROOT / "results"
EXP = ROOT / "experiments"
DODGE = 0.17  # vertical offset of the two markers that share a row (or horizontal, a category)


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
def rows(axes, groups, gap: float = 0.7, pad: float = 0.65) -> list[float]:
    """Category rows on the y axis, the first label at the top, values on x.

    groups: a list of lists of row labels; consecutive groups are separated by `gap` extra rows.
    axes: one axes or several that share the y axis. Returns the y position of every row, in order.
    """
    y, ys, labels = 0.0, [], []
    for labs in groups:
        for lab in labs:
            ys.append(y)
            labels.append(lab)
            y += 1.0
        y += gap
    for ax in np.atleast_1d(axes):
        bs.categorical(ax, "y", ys, labels)
        ax.set_ylim(ys[-1] + pad, -pad)
    return ys
