"""Paper-style figures for the write-up (figures/blog/*). Version 2: read notes/blog_figure_guide_v2.md.

The look is that of a conventional ML-paper figure: Times-like serif at print size, a boxed plot
area with outward major and minor ticks, light major and fainter minor gridlines, capped error
bars, a framed legend that carries ALL identification (no descriptive text on the data), and
short titles that name the study rather than state the finding.

    from splittok import blogstyle as bs
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.3, ncols=2)                 # W1 = one column, W2 = text width
    ax = axes[0]
    bs.series(ax, x, y, lo, hi, color=bs.MARK, label="Mark-trained", line=True)
    bs.hline(ax, 71.5, color=bs.DETECTOR, ls="-", label="Best natural-quirk detector")
    bs.chance(ax, 50)                                           # dashed grey, legend entry "Chance"
    ax.set_xscale("log"); ax.set_xlabel("Training conversations"); ax.set_ylabel("Accuracy (%)")
    bs.break_axis(ax, "y", start=50, stop=100, step=10)         # axis shows 0, a break, then 50..100
    bs.grid(ax); bs.panel(ax, "a", "Reading"); bs.legend(ax, loc="lower right")
    bs.title(fig, "Replay detection after mark training")       # optional; a phrase, not a sentence
    bs.save(fig, "fig09_mark")

Colour (one meaning everywhere; marker shape repeats the encoding so it survives greyscale):
    UNTRAINED grey  "o"   untrained model, controls            TOKENIZER black   tokenizer check
    INTERNAL  blue  "D"   training-free signals in the model   DETECTOR  vermilion "s"  trained to detect
    MARK      green "o"   trained to write/read its own mark   EXTRA: further series (models, conditions)
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.path import Path as MPath
from matplotlib.ticker import AutoMinorLocator, FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "blog"

INK, GRID, GRID_MINOR, SURFACE = "#000000", "#cfcfcf", "#ececec", "#ffffff"
# Okabe-Ito colour-blind-safe set, fixed meanings:
UNTRAINED, INTERNAL, DETECTOR, MARK, TOKENIZER = (
    "#7f7f7f",
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#000000",
)
EXTRA = ["#CC79A7", "#E69F00", "#56B4E9"]  # reddish purple, orange, sky blue: other series only
MARKER = {UNTRAINED: "o", INTERNAL: "D", DETECTOR: "s", MARK: "o", TOKENIZER: "x"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]  # for series that share a colour family

W1, W2 = 3.4, 5.5  # inches: single column and full text width; figures are one or the other
BASE = 8.0  # pt, printed 1:1
MIN_PT = 6.5
TITLE_MAX_CHARS = 48


def tint(color, level=0.5):
    """Lighter version of a colour (0 = same, 1 = white): second seed, second model, faint context."""
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex((r + (1 - r) * level, g + (1 - g) * level, b + (1 - b) * level))


def sequence(n, lo=0.08, hi=0.86, cmap="viridis"):
    """n colours for an ORDERED series (a sweep over one quantity), dark to light, from viridis
    without its near-white end. Use with ONE marker shape for all lines."""
    from matplotlib import colormaps

    return [colormaps[cmap](lo + (hi - lo) * i / max(n - 1, 1)) for i in range(n)]


def apply():
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": BASE,
            "axes.titlesize": BASE + 1,
            "axes.labelsize": BASE + 1,
            "xtick.labelsize": BASE,
            "ytick.labelsize": BASE,
            "legend.fontsize": BASE - 0.5,
            "figure.titlesize": BASE + 2,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "axes.labelpad": 3.0,
            "axes.titlepad": 5.0,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "lines.linewidth": 1.2,
            "lines.markersize": 4.0,
            "lines.markeredgewidth": 0.6,
            "errorbar.capsize": 1.8,
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.edgecolor": "#999999",
            "legend.fancybox": False,
            "legend.borderpad": 0.4,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.5,
            "legend.labelspacing": 0.3,
            "legend.columnspacing": 1.0,
            "patch.linewidth": 0.5,
            "hatch.linewidth": 0.5,
            "figure.dpi": 200,
            "savefig.dpi": 400,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def figure(width, height, nrows=1, ncols=1, **kw):
    """Figure at W1 or W2 with constrained layout. kw: sharex, sharey, width_ratios, height_ratios."""
    assert width in (W1, W2), "use bs.W1 (one column) or bs.W2 (text width)"
    gs = {k: kw.pop(k) for k in ("width_ratios", "height_ratios") if k in kw}
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width, height), layout="constrained", gridspec_kw=gs, **kw
    )
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05, hspace=0.06)
    return fig, axes


def title(target, text):
    """Title of a figure (pass fig) or of a single-panel plot (pass ax): a short noun phrase naming
    what was measured, never a sentence with the finding. Centred, regular weight."""
    assert "\n" not in text and len(text) <= TITLE_MAX_CHARS, (
        f"title is a short phrase ({len(text)} chars)"
    )
    assert not text.rstrip().endswith("."), "a title is a phrase, not a sentence"
    if isinstance(target, mpl.figure.Figure):
        target.suptitle(text, fontsize=BASE + 2)
    else:
        target.set_title(text, fontsize=BASE + 1.5)


def panel(ax, letter, name=""):
    """Panel heading in the usual paper form: '(a) Name', centred above the axes."""
    assert len(name.split()) <= 5, "panel name is a short phrase"
    ax.set_title(f"({letter}) {name}".strip(), fontsize=BASE + 1)


def categorical(ax, axis, positions, labels, **kw):
    """Category axis: ticks at positions with text labels, no minor ticks, no gridlines along it."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xticks if axis == "x" else ax.set_yticks)(list(positions), list(labels), **kw)
    a._bs_categorical = True
    a.set_minor_locator(NullLocator())
    ax.tick_params(axis=axis, which="both", length=0)


def grid(ax, axis="both", minor=True):
    """Light major gridlines and fainter minor ones, with minor ticks, so values can be read off the
    axes instead of being printed on the data. Category axes (bs.categorical) get no gridlines.
    Call AFTER setting scales, limits and bs.break_axis."""
    for name, a in (("x", ax.xaxis), ("y", ax.yaxis)):
        if axis not in (name, "both") or getattr(a, "_bs_categorical", False):
            continue
        ax.grid(True, axis=name, which="major", color=GRID, lw=0.5)
        if getattr(a, "_bs_broken", False):
            a.get_major_ticks()[0].gridline.set_visible(False)
        if minor:
            if a.get_scale() == "linear" and not getattr(a, "_bs_broken", False):
                a.set_minor_locator(AutoMinorLocator(2))
            if a.get_scale() == "linear":
                ax.grid(True, axis=name, which="minor", color=GRID_MINOR, lw=0.4)


def series(
    ax,
    x,
    y,
    lo=None,
    hi=None,
    *,
    color,
    marker=None,
    label=None,
    line=False,
    hollow=False,
    horizontal=False,
    ls="-",
    ms=None,
    lw=None,
    alpha=1.0,
    zorder=3,
):
    """Points with optional capped 95% intervals (absolute bounds) and an optional connecting line.
    hollow=True draws open markers for a secondary variant of the same colour. Returns the handle."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    marker = marker or MARKER.get(color, "o")
    err = None
    if lo is not None and hi is not None:
        lo = np.minimum(np.atleast_1d(np.asarray(lo, float)), y)
        hi = np.maximum(np.atleast_1d(np.asarray(hi, float)), y)
        err = np.vstack([y - lo, hi - y])
    kw = {
        "color": color,
        "marker": marker,
        "ms": ms or mpl.rcParams["lines.markersize"],
        "mfc": SURFACE if hollow else color,
        "mec": color,
        "ls": ls if line else "none",
        "lw": lw or mpl.rcParams["lines.linewidth"],
        "elinewidth": 0.8,
        "capthick": 0.8,
        "label": label,
        "alpha": alpha,
        "zorder": zorder,
    }
    if horizontal:
        return ax.errorbar(y, x, xerr=err, **kw)
    return ax.errorbar(x, y, yerr=err, **kw)


def faint(ax, x, y, *, color, marker=None, horizontal=False, ms=2.6, level=0.55, hollow=False):
    """Small pale points behind an estimate: individual seeds, models or cells. Explain them once in
    the legend with bs.handle(...), never with text on the plot."""
    c = tint(color, level)
    args = (y, x) if horizontal else (x, y)
    return ax.plot(
        *args, ls="none", marker=marker or MARKER.get(color, "o"), ms=ms, mfc=c, mec=c, zorder=2
    )


def hline(ax, value, *, color, label=None, ls="--", lw=0.9, axis="y", zorder=1.5):
    """Reference line with a legend entry (never a text label on the plot)."""
    return (ax.axhline if axis == "y" else ax.axvline)(
        value, color=color, ls=ls, lw=lw, label=label, zorder=zorder
    )


def chance(ax, value=50, axis="y", label=None):
    """Chance level: a dashed line that is NOT a legend entry. `save` writes "(chance)" under the
    tick label at `value` (adding the tick if needed). `label` is accepted and ignored."""
    ax._bs_chance = [*getattr(ax, "_bs_chance", []), (axis, value)]
    return hline(
        ax, value, color="#4d4d4d", ls=(0, (4, 2.5)), lw=1.1, label="_nolegend_", axis=axis
    )


def _label_chance(fig):
    fig.canvas.draw()
    done = set()
    for ax in fig.axes:
        for axis, value in getattr(ax, "_bs_chance", []):
            shared = ax.get_shared_x_axes() if axis == "x" else ax.get_shared_y_axes()
            group = shared.get_siblings(ax)
            key = (axis, min(id(g) for g in group))
            if key in done:
                continue
            done.add(key)

            def shown(g):  # the sibling whose tick labels are drawn
                ticks = (g.xaxis if axis == "x" else g.yaxis).get_major_ticks()
                return any(t.label1.get_visible() and t.label1.get_text() for t in ticks)

            src = next((g for g in group if shown(g)), ax)
            a = src.xaxis if axis == "x" else src.yaxis
            lo, hi = sorted(a.get_view_interval())
            labels = {}
            for loc, t in zip(a.get_majorticklocs(), a.get_majorticklabels()):
                if lo - 1e-9 <= loc <= hi + 1e-9:
                    labels[float(loc)] = t.get_text()
            k0 = next((k for k in labels if abs(k - value) < 1e-9), None)
            if k0 is None:
                k0 = float(value)
                labels[k0] = f"{value:g}"
            labels[k0] = labels[k0] + ("\n(chance)" if axis == "x" else " (chance)")
            locs = sorted(labels)
            minor = a.get_minorticklocs()
            (src.set_xticks if axis == "x" else src.set_yticks)(locs, [labels[k] for k in locs])
            a.set_minor_locator(
                FixedLocator([m for m in minor if min(abs(m - k) for k in locs) > 1e-9])
            )


def ceiling(ax, value=100, axis="y", label="Tokenizer check"):
    return hline(ax, value, color=TOKENIZER, ls="-", lw=1.0, label=label, axis=axis)


def handle(color, marker="o", label="", hollow=False, ls="none", ms=None, lw=None):
    """A legend-only handle, e.g. 'filled = one context, open = within pair', or pale seed dots."""
    return Line2D(
        [],
        [],
        color=color,
        marker=marker,
        ms=ms or mpl.rcParams["lines.markersize"],
        mfc=SURFACE if hollow else color,
        mec=color,
        ls=ls,
        lw=lw or mpl.rcParams["lines.linewidth"],
        label=label,
    )


def legend(target, handles=None, **kw):
    """Framed legend. Place it in empty plot area (loc=...) or outside the axes (on the figure with
    loc='outside lower center', ncol=n). One legend per figure when panels share their encoding."""
    kw = {"loc": "best"} | kw
    if handles is None:
        axes = target.axes if isinstance(target, mpl.figure.Figure) else [target]
        seen, handles = set(), []
        for ax in axes:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                if lab not in seen:
                    seen.add(lab)
                    handles.append(h)
    handles = [
        _plain(h)
        for h in handles
        if "chance" not in str(h.get_label()).lower() and not str(h.get_label()).startswith("_")
    ]
    if not handles:
        return None
    leg = target.legend(handles=handles, **kw)
    leg.get_frame().set_linewidth(0.5)
    return leg


def _plain(h):
    """Legend handle without error-bar whiskers (marker and line only), keeping its label."""
    if isinstance(h, mpl.container.ErrorbarContainer):
        line = h.lines[0]
        return Line2D(
            [],
            [],
            color=line.get_color(),
            marker=line.get_marker(),
            ms=line.get_markersize(),
            mfc=line.get_markerfacecolor(),
            mec=line.get_markeredgecolor(),
            ls=line.get_linestyle(),
            lw=line.get_linewidth(),
            label=h.get_label(),
        )
    return h


def break_marks(ax, axis, at, ms=6.5, gap=0.42):
    """Two short slashes across both spines parallel to a broken axis, at data position `at`.
    Sized in points, so they look the same on x and y axes and in wide and narrow panels."""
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
        ax.plot(*xy, marker=blank, ms=gap * ms, mec=SURFACE, mew=1.6, zorder=9, **kw)
        ax.plot(*xy, marker=slashes, ms=ms, mec=INK, mfc="none", mew=0.6, zorder=10, **kw)


def break_axis(ax, axis="y", start=50, stop=100, step=10, zero_label="0", pad=0.04, fmt="{:g}"):
    """Value axis that shows 0, a break, then start..stop. Use it when ALL plotted values lie in
    [start, stop] (accuracy, AUROC), so the reader sees that the axis does not begin at zero. Values
    at `start` within noise (an interval dipping just under chance) are fine; if an estimate is
    clearly below `start`, show the full range from 0 instead. Linear axes only. `pad` is the
    space beyond `stop` as a fraction of the span (raise it if a reference line sits at `stop`).

    Returns the plotted position of zero (for bars or stems that must start at zero)."""
    span = stop - start
    gap = 0.16 * span  # room for the '0' tick and the break mark
    zero = start - gap
    ticks = [start + i * step for i in range(int(round(span / step)) + 1)]
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xlim if axis == "x" else ax.set_ylim)(zero - 0.035 * span, stop + pad * span)
    (ax.set_xticks if axis == "x" else ax.set_yticks)(
        [zero, *ticks], [zero_label, *[fmt.format(t) for t in ticks]]
    )
    a.set_minor_locator(FixedLocator([t + step / 2 for t in ticks[:-1]]))
    a._bs_broken = True
    break_marks(ax, axis, zero + 0.5 * gap)
    return zero


def check(fig):
    """Problems that would look careless in print: text off the canvas, too small, or overlapping."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.update({id(tick.label1), id(tick.label2)})
    boxes, problems = [], []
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
    """Write figures/blog/<name>.{png,svg,pdf}. Raises on layout problems (do not pass strict=False
    to ship; fix the layout)."""
    OUT.mkdir(parents=True, exist_ok=True)
    assert any(abs(fig.get_figwidth() - w) < 1e-6 for w in (W1, W2)), (
        "figure width must be bs.W1 or bs.W2"
    )
    _label_chance(fig)
    problems = check(fig)
    if problems and strict:
        raise AssertionError("figure layout problems:\n  " + "\n  ".join(problems))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    return OUT / f"{name}.png"
