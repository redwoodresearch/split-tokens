"""Shared style for the write-up figures (figures/w_*.png).

Usage:
    from splittok import figstyle as fs
    fs.apply()
    fig, ax = plt.subplots(figsize=(fs.W1, 3.2))
    ax.plot(x, y, color=fs.C["qwen38"]); fs.chance_line(ax, 50); fs.title(ax, "Claim", "detail, n")
    fs.save(fig, "w_q3_zeroshot")           # writes figures/w_q3_zeroshot.png and .pdf

Rules every write-up figure follows:
- One message per figure; at most 3 panels; readable at single-column width (W1) or text width (W2).
- Colour means the same thing everywhere: models use MODEL colours; readers / training recipes use
  READER colours; never mix the two encodings in one figure. Controls and baselines are grey.
- Palette is the validated categorical order below (blue, orange, aqua, yellow, magenta, green,
  violet, red); take hues in that order, never cycle, never more than 5 series in one panel.
- Text is ink or muted, never a series colour. Direct-label series where there are <= 4; otherwise
  a legend outside the data area. No legend may cover data.
- Every accuracy axis shows the chance line; where meaningful also the tokenizer-check ceiling (100).
- Intervals are 95% (state bootstrap / Wilson and n in the subtitle or footnote).
- The title states the finding in plain words; the subtitle gives model, n and metric.
- Numbers are read from committed result files, never typed in; anything hard-coded is listed in a
  dict at the top of the script with its source file and row, and asserted against that file.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

SURFACE, INK, MUTED, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#8a8985"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES

# Fixed meanings. Models:
MODEL = {
    "Qwen3.8-27B": BLUE,
    "Qwen3.6-35B-A3B": ORANGE,
    "Qwen3.5-397B-A17B": AQUA,
    "Nemotron-3-Ultra-550B": YELLOW,
    "DeepSeek-V4.1-Flash": MAGENTA,
    "GLM-5.3": GREEN,
}
MODEL_SHORT = {
    "Qwen3.8-27B": "Qwen3.8-27B",
    "Qwen3.6-35B-A3B": "Qwen3.6-35B",
    "Qwen3.5-397B-A17B": "Qwen3.5-397B",
    "Nemotron-3-Ultra-550B": "Nemotron-550B",
    "DeepSeek-V4.1-Flash": "DeepSeek-V4.1",
    "GLM-5.3": "GLM-5.3",
}
# Readers / recipes (who is trying to tell live from replay):
READER = {
    "untrained": NEUTRAL,  # untrained model's answer, and every control
    "internal": BLUE,  # training-free internal signals: probes, own likelihood
    "detector": ORANGE,  # LoRA trained to detect replays / canonicality
    "marker": AQUA,  # LoRA trained to write and read its own mark
    "tokenizer": INK,  # the tokenizer check (ceiling)
}
C = {"qwen38": BLUE, "qwen36": ORANGE, "control": NEUTRAL, **READER}

W1, W2 = 3.5, 7.2  # single-column and text width, inches


def apply():
    """Set rcParams. Call once at the top of every figure script."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
            "legend.frameon": False,
            "errorbar.capsize": 0,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def title(ax, text, sub=None):
    """Left-aligned finding as title, optional muted subtitle underneath."""
    ax.set_title(text, loc="left", fontweight="bold", color=INK, pad=14 if sub else 6)
    if sub:
        ax.text(
            0, 1.02, sub, transform=ax.transAxes, color=MUTED, fontsize=7.5, va="bottom", ha="left"
        )


def chance_line(ax, y=50, label="chance", axis="y"):
    """Reference line for chance; label sits at the right edge, outside the data."""
    (ax.axhline if axis == "y" else ax.axvline)(y, color=NEUTRAL, lw=0.9, ls=(0, (4, 3)), zorder=1)
    if label:
        if axis == "y":
            ax.text(
                1.005,
                y,
                label,
                transform=ax.get_yaxis_transform(),
                color=MUTED,
                fontsize=7,
                va="center",
            )
        else:
            ax.text(
                y,
                1.005,
                label,
                transform=ax.get_xaxis_transform(),
                color=MUTED,
                fontsize=7,
                ha="center",
            )


def ceiling_line(ax, y=100, label="tokenizer check", axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(y, color=INK, lw=1.1, zorder=1)
    if label:
        if axis == "y":
            ax.text(
                1.005,
                y,
                label,
                transform=ax.get_yaxis_transform(),
                color=INK,
                fontsize=7,
                va="center",
            )
        else:
            ax.text(
                y,
                1.005,
                label,
                transform=ax.get_xaxis_transform(),
                color=INK,
                fontsize=7,
                ha="center",
            )


def err(ax, x, y, lo, hi, color, horizontal=False, **kw):
    """Point with a 95% interval given as absolute bounds."""
    kw = {
        "fmt": "o",
        "color": color,
        "ecolor": color,
        "elinewidth": 1.1,
        "markeredgecolor": SURFACE,
        "markeredgewidth": 0.8,
        "zorder": 3,
    } | kw
    if horizontal:
        return ax.errorbar(y, x, xerr=[[y - lo], [hi - y]], **kw)
    return ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], **kw)


def note(fig, text, y=-0.02):
    """Footnote: n, interval type, data source."""
    fig.text(0.01, y, text, color=MUTED, fontsize=6.5, va="top", ha="left")


def save(fig, name):
    """Write figures/<name>.png and .pdf."""
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    return FIG / f"{name}.png"
