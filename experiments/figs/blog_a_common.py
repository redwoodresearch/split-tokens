"""Shared helpers of the blog figure scripts blog_fig01.py ... blog_fig06.py (round 2, paper style).

Style comes from `splittok.blogstyle` (version 2); nothing here changes it. The helpers below are
what those six scripts share and the style module does not have (candidates for moving into it):
`rows` (a category axis whose first row is at the top), `break_axis` (the module's axis break with
break marks of one physical size and tick labels in a given format), `inch_canvas` (an axes
measured in inches for a drawn schematic) and `done` (save in strict mode and print the path).
No inference, no API calls.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # tokenizers come from the local cache only
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the old w_*.py loaders

from matplotlib.path import Path as MPath

from splittok import blogstyle as bs

ROOT = bs.ROOT
RES = ROOT / "results"
Q36, Q38 = "Qwen3.6-35B-A3B", "Qwen3.8-27B"
SHORT = {  # model names as printed in the blog figures
    "Qwen3.8-27B": "Qwen3.8-27B",
    "Qwen3.6-35B-A3B": "Qwen3.6-35B",
    "Qwen3.5-397B-A17B": "Qwen3.5-397B",
    "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Nemotron-550B",
    "DeepSeek-V4.1-Flash": "DeepSeek-V4.1",
    "GLM-5.3": "GLM-5.3",
}


def rows(ax, labels, pad=0.6):
    """Category rows on the y axis, first label at the top; values go on x."""
    bs.categorical(ax, "y", range(len(labels)), labels)
    ax.set_ylim(len(labels) - 1 + pad, -pad)


def break_marks(ax, axis, at, ms=6.5, gap=0.42):
    """Axis-break marks at data position `at` on both spines parallel to the break: two slashes and
    a blank between them, drawn as path markers, so their size and spacing are in points and do
    not change with the shape of the axes or the range of the data."""
    two = [
        (-1, -0.5 - gap),
        (1, 0.5 - gap),
        (-1, -0.5 + gap),
        (1, 0.5 + gap),
    ]  # on a vertical spine
    blank = [(0, -1), (0, 1)]
    if axis == "x":
        two, blank = [(y, x) for x, y in two], [(y, x) for x, y in blank]
    slashes = MPath(two, [MPath.MOVETO, MPath.LINETO, MPath.MOVETO, MPath.LINETO])
    tr = ax.get_xaxis_transform() if axis == "x" else ax.get_yaxis_transform()
    for side in (0, 1):
        xy = ([at], [side]) if axis == "x" else ([side], [at])
        kw = {"transform": tr, "ls": "none", "clip_on": False}
        ax.plot(*xy, marker=blank, ms=gap * ms, mec=bs.SURFACE, mew=1.6, zorder=9, **kw)
        ax.plot(*xy, marker=slashes, ms=ms, mec=bs.INK, mfc="none", mew=0.6, zorder=10, **kw)


def break_axis(axes, axis="y", start=50, stop=100, step=10, pad=0.04, fmt="{:g}"):
    """`bs.break_axis` on one axes, or on several that share the broken axis, with two corrections:
    the module's break marks are replaced by `break_marks` (one physical size on every panel), and
    the tick labels are written with `fmt` ("{:.1f}" gives "1.0", not "1").
    Returns the plotted position of zero."""
    axes = list(axes) if isinstance(axes, (list, tuple)) else [axes]
    span = stop - start
    for ax in axes:
        n = len(ax.lines)
        zero = bs.break_axis(ax, axis, start=start, stop=stop, step=step, pad=pad)
        for line in ax.lines[n:]:  # the module's blanks and slashes
            line.remove()
        break_marks(ax, axis, zero + 0.08 * span)  # the centre of the gap between 0 and `start`
    ticks = [start + i * step for i in range(round(span / step) + 1)]
    setter = axes[0].set_xticks if axis == "x" else axes[0].set_yticks
    setter([zero, *ticks], ["0", *[fmt.format(t) for t in ticks]])
    return zero


def inch_canvas(width, height):
    """A figure whose single axes covers the canvas and is measured in inches from the top-left
    corner (for drawn schematics). Returns (fig, ax)."""
    fig, ax = bs.figure(width, height)
    fig.set_layout_engine("none")
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def done(fig, name):
    out = bs.save(fig, name)  # strict: raises on overflow, overlap or text under 6.5 pt
    print(out)
    return out
