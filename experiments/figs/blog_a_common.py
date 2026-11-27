"""Shared helpers of the blog figure scripts blog_fig01.py ... blog_fig06.py (round 2, paper style).

Style comes from `splittok.blogstyle` (version 2); nothing here changes it. The helpers below are
what those six scripts share and the style module does not have (candidates for moving into it):
`rows` (a category axis whose first row is at the top, with the dodge of several markers per row),
`inch_canvas` (an axes measured in inches for a drawn schematic) and `done` (save in strict mode and
print the path). No inference, no API calls.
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
