"""Style for the blog-post figures (figures/blog/*). Read notes/blog_figure_guide.md first.

Usage:
    from splittok import blogstyle as bs
    bs.apply()
    fig, ax = bs.figure(height=3.0)                  # one panel at blog column width
    fig, axes = bs.figure(ncols=2, height=3.0, width_ratios=[3, 2])
    ax.plot(x, y, color=bs.MARK)
    bs.chance(ax, 50)                                # dashed grey reference, labelled once
    bs.ceiling(ax, 100, "tokenizer")                 # solid ink reference
    bs.label(ax, x[-1], y[-1], "mark-trained model", color=bs.MARK)   # direct label, text in ink
    bs.panel(axes[0], "a", "Read")                   # bold letter + 1-4 word panel name
    bs.title(fig, "A deliberate mark is read at 0.99")                 # one line, <= 70 chars
    bs.save(fig, "fig07_mark")                       # png (2x), svg, pdf; fails on overflow

Colour has ONE meaning across every figure:
    UNTRAINED  grey    the untrained model, every control, chance-level references
    INTERNAL   blue    training-free signals inside the model (probes, own likelihood)
    DETECTOR   orange  models trained to DETECT natural quirks / canonicality
    MARK       teal    models trained to WRITE (and read) their own tokenization
    INK        black   the tokenizer check, axis text, labels
Model identity (which Qwen) is never a hue from that list: use MODEL_SHADES (ink greys) or,
inside a single-reader figure, tints of that reader's hue via tint(color, level).
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "blog"

SURFACE, INK, MUTED, GRID = "#ffffff", "#16181d", "#5b6068", "#e6e7ea"
UNTRAINED, INTERNAL, DETECTOR, MARK = "#8b9099", "#2a78d6", "#e8662f", "#12a37f"
# model identity when it must be shown: dark -> light = primary -> secondary -> tertiary
MODEL_SHADES = ["#16181d", "#6b7078", "#aeb2b9"]

WIDTH = 6.5  # inches: the blog column. Every figure is exactly this wide.
BASE = 9.0  # pt at WIDTH; nothing in a figure may be smaller than MIN_PT
MIN_PT = 7.0
TITLE_MAX_CHARS = 70


def tint(color, level=0.5):
    """Lighter version of a colour: level 0 = same, 1 = white. For a second model or seed."""
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex((r + (1 - r) * level, g + (1 - g) * level, b + (1 - b) * level))


def apply():
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": BASE,
            "axes.titlesize": BASE,
            "axes.labelsize": BASE,
            "xtick.labelsize": BASE - 1,
            "ytick.labelsize": BASE - 1,
            "legend.fontsize": BASE - 1,
            "axes.edgecolor": "#b9bcc2",
            "axes.linewidth": 0.8,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "errorbar.capsize": 0,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def figure(height, nrows=1, ncols=1, **kw):
    """Figure at the fixed blog width. Uses constrained layout; do not call tight_layout."""
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(WIDTH, height),
        layout="constrained",
        **({"gridspec_kw": {}} | _gs(kw)),
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.06, hspace=0.08)
    return fig, axes


def _gs(kw):
    gs = {k: kw.pop(k) for k in ("width_ratios", "height_ratios") if k in kw}
    return {"gridspec_kw": gs, **kw}


def title(fig, text):
    """Figure title: the finding, one line, at most TITLE_MAX_CHARS characters. Optional."""
    assert "\n" not in text and len(text) <= TITLE_MAX_CHARS, (
        f"title too long ({len(text)} chars): cut it"
    )
    fig.suptitle(text, x=0.01, ha="left", fontsize=BASE + 2, fontweight="bold", color=INK)


def panel(ax, letter, name=""):
    """Panel label: bold lowercase letter and an optional 1-4 word name. No sentences."""
    assert len(name.split()) <= 5, "panel name is a label, not a sentence"
    ax.set_title(
        f"{letter}  {name}".strip(), loc="left", fontweight="bold", fontsize=BASE, color=INK, pad=8
    )


def ygrid(ax):
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def xgrid(ax):
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)


def chance(ax, value=50, text="chance", axis="y"):
    """Dashed grey reference line at chance, labelled inside the axes at its far end."""
    if axis == "y":
        ax.axhline(value, color=UNTRAINED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        if text:
            ax.annotate(
                text,
                (1, value),
                xycoords=("axes fraction", "data"),
                xytext=(-2, 3),
                textcoords="offset points",
                ha="right",
                va="bottom",
                color=MUTED,
                fontsize=BASE - 1,
            )
    else:
        ax.axvline(value, color=UNTRAINED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        if text:
            ax.annotate(
                text,
                (value, 1),
                xycoords=("data", "axes fraction"),
                xytext=(3, -2),
                textcoords="offset points",
                ha="left",
                va="top",
                color=MUTED,
                fontsize=BASE - 1,
            )


def ceiling(ax, value=100, text="tokenizer", axis="y"):
    """Solid ink reference line: what a tokenizer check scores."""
    if axis == "y":
        ax.axhline(value, color=INK, lw=1.2, zorder=1)
        if text:
            ax.annotate(
                text,
                (1, value),
                xycoords=("axes fraction", "data"),
                xytext=(-2, -3),
                textcoords="offset points",
                ha="right",
                va="top",
                color=INK,
                fontsize=BASE - 1,
            )
    else:
        ax.axvline(value, color=INK, lw=1.2, zorder=1)
        if text:
            ax.annotate(
                text,
                (value, 1),
                xycoords=("data", "axes fraction"),
                xytext=(-3, -2),
                textcoords="offset points",
                ha="right",
                va="top",
                color=INK,
                fontsize=BASE - 1,
            )


def point(
    ax,
    x,
    y,
    lo=None,
    hi=None,
    color=INK,
    horizontal=False,
    hollow=False,
    marker="o",
    size=6.0,
    **kw,
):
    """One estimate with an optional 95% interval (absolute bounds). hollow = secondary series."""
    style = {
        "marker": marker,
        "ms": size,
        "mfc": SURFACE if hollow else color,
        "mec": color if hollow else SURFACE,
        "mew": 1.4 if hollow else 0.9,
        "color": color,
        "ls": "none",
        "zorder": 3,
    } | kw
    if lo is not None and hi is not None:
        lo, hi = min(lo, y), max(hi, y)
        seg = ([lo, hi], [x, x]) if horizontal else ([x, x], [lo, hi])
        ax.plot(*seg, color=color, lw=1.4, solid_capstyle="butt", zorder=2)
    return ax.plot(*((y, x) if horizontal else (x, y)), **style)


def label(ax, x, y, text, color=INK, dx=6, dy=0, ha="left", va="center", **kw):
    """Direct label next to a mark. Text is ink (or muted); pass color only to tie a label to a series
    by a small leading swatch, never to colour the words themselves."""
    return ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        color=INK,
        fontsize=BASE - 1,
        **kw,
    )


def value(ax, x, y, text, dx=0, dy=6, ha="center", va="bottom", **kw):
    """A number printed at a mark. Use for the 1-4 values the caption will quote, not for every point."""
    return ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        color=INK,
        fontsize=BASE - 1,
        **kw,
    )


def legend(ax_or_fig, handles, labels, **kw):
    """Legend outside the data, one row above the axes by default. Prefer direct labels (<= 4 series)."""
    kw = {
        "loc": "lower left",
        "bbox_to_anchor": (0, 1.0),
        "ncol": len(labels),
        "handletextpad": 0.4,
        "columnspacing": 1.2,
        "borderaxespad": 0.2,
    } | kw
    return ax_or_fig.legend(handles, labels, **kw)


def check(fig):
    """Fail if any text is outside the canvas, smaller than MIN_PT, or overlapping other text."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    boxes, problems = [], []
    hidden = set()  # tick labels of ticks outside the view limits are never drawn
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.update({id(tick.label1), id(tick.label2)})
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or id(t) in hidden:
            continue
        if t.get_fontsize() < MIN_PT - 1e-6:
            problems.append(f"text below {MIN_PT} pt: {s[:40]!r} ({t.get_fontsize():.1f})")
        bb = t.get_window_extent(r)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            problems.append(f"text outside canvas: {s[:40]!r}")
        boxes.append((bb, s))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][0], boxes[j][0]
            if a.x0 < b.x1 - 1 and b.x0 < a.x1 - 1 and a.y0 < b.y1 - 1 and b.y0 < a.y1 - 1:
                problems.append(f"text overlap: {boxes[i][1][:30]!r} / {boxes[j][1][:30]!r}")
    return problems


def save(fig, name, strict=True):
    """Write figures/blog/<name>.{png,svg,pdf} at exactly WIDTH inches. Raises on layout problems."""
    OUT.mkdir(parents=True, exist_ok=True)
    problems = check(fig)
    if problems and strict:
        raise AssertionError("figure layout problems:\n  " + "\n  ".join(problems))
    assert abs(fig.get_figwidth() - WIDTH) < 1e-6, "figures are exactly bs.WIDTH wide"
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    return OUT / f"{name}.png"
