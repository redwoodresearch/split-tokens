"""E26 figures: figures/blog/figI_watermark_budget, figI2_watermark_scores, figI3_watermark_damage
(.png, .svg, .pdf) and figures/blog/captions_i.md.

    uv run experiments/e26_stats.py && uv run experiments/e26_figure.py
    uv run experiments/e26_figure.py --provisional     # also draw values that can still change

Three figures, each 2 rows (reading on top, writing below: two separate training objectives) by 3
columns (pretraining, instruction tuning, RL). Pretraining has tokens seen on a log x-axis, as
figH_pretraining; the other two columns have "Progress (%)" as figF_training_stages.

figI   y = trained parameters at which the score first reaches 75 (stats.json `k_half`), the token
       watermark and the visible reference; open marker = outside the budgets tried.
figI2  the curves behind it: score against trained parameters, one line per checkpoint.
figI3  change in loss on ordinary text of the adapter with the fewest trained parameters that
       reaches 75, and for writing the control at the nearest budget.

Every value drawn comes from results/e26_icft_olmo/stats.json through `e26_report.Data`. By default
a checkpoint is drawn in figI and figI3 only once the budgets that decide its value are all in;
the caption file lists what is not final.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e26_report as R

from splittok import blogstyle as bs

WM = bs.EXTRA[0]  # reddish purple: the blog's colour for the "Before the third word" placement
GREY = bs.UNTRAINED
SEED = bs.tint(WM, 0.4)  # each seed's own value where two were run: a short pale tick
WIDTHS = [1.12, 1.0, 1.0]
KTICK = {10: "10", 100: "100", 1e3: "1k", 1e4: "10k", 1e5: "100k", 1e6: "1M"}


def _tok(v, _):
    return {1e10: "10B", 1e11: "100B", 1e12: "1T", 1e13: "10T"}.get(v, "")


def set_x(ax, stage: str) -> None:
    """Pretraining: tokens seen, log (figH). Instruction tuning and RL: percent of the stage (figF)."""
    if stage == "pretrain":
        ax.set_xscale("log")
        ax.set_xlim(2.2e9, 1.2e13)
        ax.xaxis.set_major_locator(FixedLocator([1e10, 1e11, 1e12, 1e13]))
        ax.xaxis.set_major_formatter(FuncFormatter(_tok))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xlim(-7, 107)
        ax.xaxis.set_major_locator(FixedLocator([0, 50, 100]))
        ax.xaxis.set_minor_locator(NullLocator())


def k_axis(ax, axis: str, lo: float, hi: float, pad: float = 1.8) -> None:
    """A log axis of trained parameters with ticks at the powers of ten inside [lo, hi]."""
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    (ax.set_xlim if axis == "x" else ax.set_ylim)(lo / pad, hi * pad)
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator([t for t in KTICK if lo / pad <= t <= hi * pad]))
    a.set_major_formatter(FuncFormatter(lambda v, _: KTICK.get(v, "")))
    a.set_minor_formatter(NullFormatter())


def frame(height: float, **kw):
    """2 x 3 panels: stage names on top, one y-axis per row (tick labels on the left panel only)."""
    fig, axes = bs.figure(bs.W2, height, nrows=2, ncols=3, **kw)
    fig.get_layout_engine().set(wspace=0.0, w_pad=0.012, hspace=0.0, h_pad=0.02)
    for c, (_, sname) in enumerate(R.STAGES):
        axes[0][c].set_title(sname, fontsize=bs.BASE + 1)
    for r in range(2):
        for ax in axes[r][1:]:
            if not kw.get("sharey"):
                ax.sharey(axes[r][0])
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
    return fig, axes


def stage_axes(axes) -> None:
    """x per column (figH / figF conventions), tick labels on the bottom row only."""
    for r in range(2):
        for c, (stage, _) in enumerate(R.STAGES):
            ax = axes[r][c]
            set_x(ax, stage)
            if r == 0:
                ax.tick_params(axis="x", which="both", labelbottom=False)
            else:
                ax.set_xlabel("Tokens seen" if stage == "pretrain" else "Progress (%)")


def fig_budget(d: R.Data, provisional: bool) -> dict:
    bs.apply()
    fig, axes = frame(4.0, width_ratios=WIDTHS)
    drawn, any_off, any_seed = {}, False, False
    for r, (obj, oname) in enumerate(R.OBJS):
        ys = []
        for c, (stage, _) in enumerate(R.STAGES):
            ax = axes[r][c]
            for mark, col, ls in ((d.vis, GREY, "--"), (d.mark, WM, "-")):
                rows = [(k, row) for k in d.keys(stage) if (row := d.khalf(k, obj, mark)) and (provisional or d.final(row))]  # fmt: skip
                drawn[f"{obj} {stage} {'reference' if mark == d.vis else 'watermark'}"] = len(rows)
                if not rows:
                    continue
                x = [d.xpos(k) for k, _ in rows]
                y, off = zip(*(d.bound(row) for _, row in rows), strict=True)
                bs.series(ax, x, y, color=col, marker="o", line=True, ls=ls, ms=3.0, lw=1.1, zorder=3 if mark == d.mark else 2.5)  # fmt: skip
                xo, yo = [a for a, o in zip(x, off, strict=True) if o], [b for b, o in zip(y, off, strict=True) if o]  # fmt: skip
                if xo:
                    any_off = True
                    bs.series(ax, xo, yo, color=col, marker="o", hollow=True, ms=3.0, zorder=4)
                ys += y
            for k in d.keys(stage):  # each seed's own value, where two were run
                row = d.khalf(k, obj, d.mark)
                if row and (provisional or d.final(row)):
                    for s in d.seed_khalf(k, obj, d.mark).values():
                        if s["status"] != "none":
                            any_seed = True
                            ys.append(d.bound(s)[0])
                            ax.plot([d.xpos(k)], [ys[-1]], ls="none", marker="_", ms=7.0, mew=0.9, color=SEED, zorder=5)  # fmt: skip
        # y: the powers of ten that enclose what is drawn (at least two decades); the budgets tried go further
        grid = [R.kval(k, d.n_full) for m in (d.mark, d.vis) for k in d.grid(obj, m)]
        lo, hi = (min(ys), max(ys)) if ys else (min(grid), max(grid))
        lo, hi = 10.0 ** math.floor(math.log10(lo)), 10.0 ** math.ceil(math.log10(hi))
        k_axis(axes[r][0], "y", lo, max(hi, 100 * lo), pad=1.25)
        axes[r][0].set_ylabel(f"{oname}: parameters needed")
        drawn[f"{obj} y-axis"] = [lo, max(hi, 100 * lo)]
    stage_axes(axes)
    for ax in axes.flat:
        bs.grid(ax)
    handles = [bs.handle(WM, "o", "Token watermark", ls="-", ms=3.0), bs.handle(GREY, "o", "Visible reference", ls="--", ms=3.0)]  # fmt: skip
    if any_off:
        handles.append(bs.handle("#4d4d4d", "o", "Outside the budgets tried", hollow=True, ms=3.0))
    if any_seed:
        handles.append(
            Line2D([], [], ls="none", marker="_", ms=7.0, mew=0.9, color=SEED, label="Single seeds")
        )
    bs.legend(fig, handles=handles, loc="outside lower center", ncol=4)
    bs.title(fig, "Parameters to read and write a token watermark")
    print(bs.save(fig, "figI_watermark_budget"))
    return drawn | {"open": any_off, "seeds": any_seed}


def fig_scores(d: R.Data) -> dict:
    bs.apply()
    fig, axes = frame(3.75, sharex=True, sharey=True)
    drawn, low = {}, 50.0
    for r, (obj, oname) in enumerate(R.OBJS):
        for c, (stage, _) in enumerate(R.STAGES):
            ax, keys = axes[r][c], d.keys(stage)
            for ck, col in zip(keys, bs.sequence(len(keys)), strict=True):
                pts = [(R.kval(k, d.n_full), v) for k in d.ks(obj, d.mark, [ck]) if (v := d.score(ck, obj, d.mark, k)) is not None]  # fmt: skip
                if pts:
                    x, y = zip(*pts, strict=True)
                    bs.series(ax, x, y, color=col, marker="o", line=True, ms=1.8, lw=0.8)
                    low = min(low, *y)
                    drawn[f"{obj} {stage}"] = drawn.get(f"{obj} {stage}", 0) + 1
            bs.hline(ax, 75, color=bs.INK, ls="--", lw=0.8, label="Halfway (75)")
            bs.hline(ax, 50, color="#4d4d4d", ls=(0, (4, 2.5)), lw=1.1, label="_nolegend_")
        axes[r][0].set_ylabel(f"{oname}: score")
    ax = axes[0][0]
    k_axis(ax, "x", 10, d.n_full)
    ax.set_ylim(min(45.0, low - 2), 102.5)
    ax.set_yticks([50, 60, 70, 80, 90, 100], ["50 (untrained)", "60", "70", "80", "90", "100"])
    axes[1][1].set_xlabel("Trained parameters")
    for ax in axes.flat:
        bs.grid(ax)
    cols = bs.sequence(11)
    handles = [bs.handle(cols[0], "o", "First checkpoint of the stage", ls="-", ms=1.8, lw=0.8), bs.handle(cols[5], "o", "Middle", ls="-", ms=1.8, lw=0.8),
               bs.handle(cols[-1], "o", "Last", ls="-", ms=1.8, lw=0.8), bs.handle(bs.INK, "", "Halfway (75)", ls="--", lw=0.8)]  # fmt: skip
    bs.legend(fig, handles=handles, loc="outside lower center", ncol=4)
    bs.title(fig, "Score against trained parameters")
    print(bs.save(fig, "figI2_watermark_scores"))
    return drawn


def fig_damage(d: R.Data, provisional: bool) -> dict:
    bs.apply()
    fig, axes = frame(3.75, width_ratios=WIDTHS)
    drawn, info = {}, {"symlog": False}
    for r, (obj, oname) in enumerate(R.OBJS):
        lows, highs, any_miss = [-R.CLEAN_PCT], [R.CLEAN_PCT], False
        for c, (stage, _) in enumerate(R.STAGES):
            ax = axes[r][c]
            rows = [w for w in R.damage_rows(d, obj, stage) if provisional or not w["provisional"]]
            drawn[f"{obj} {stage}"] = len(rows)
            ctl = [w for w in rows if "control" in w]
            if ctl:
                bs.series(ax, [w["x"] for w in ctl], [w["control"]["v"] for w in ctl], color=GREY, marker="o", line=True, ms=3.0, lw=1.1, zorder=2.5)  # fmt: skip
            if rows:
                x, y, lo, hi = ([w[f] for w in rows] for f in ("x", "v", "lo", "hi"))
                ax.fill_between(x, lo, hi, color=WM, alpha=0.16, lw=0, zorder=2)
                bs.series(ax, x, y, color=WM, marker="o", line=True, ms=3.0, lw=1.1)
                miss = [w for w in rows if not w["reached"]]
                if miss:  # the whole adapter, which does not reach 75
                    any_miss = True
                    bs.series(ax, [w["x"] for w in miss], [w["v"] for w in miss], color=WM, marker="o", hollow=True, ms=3.0, zorder=4)  # fmt: skip
                lows += [*lo, *(w["control"]["v"] for w in ctl)]
                highs += [*hi, *(w["control"]["v"] for w in ctl)]
            ax.axhline(0, color="#999999", lw=0.5, zorder=1.4)
            for v in (R.CLEAN_PCT, -R.CLEAN_PCT):
                bs.hline(ax, v, color=bs.INK, ls="--", lw=0.8)
        ax = axes[r][0]
        if (
            max(highs) > 100
        ):  # the largest changes are many times the smallest: linear inside 2%, log beyond
            info["symlog"] = True
            ax.set_yscale("symlog", linthresh=R.CLEAN_PCT, linscale=0.6)
            ax.set_ylim(min(lows) * 1.5, max(highs) * 1.6)
            ticks = [t for t in (-2, 0, 2, 10, 100, 1000, 10_000) if t <= max(highs) * 1.6]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+,.0f}" if v else "0"))
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            pad = 0.07 * (max(highs) - min(lows))
            ax.set_ylim(min(lows) - pad, max(highs) + pad)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+g}" if v else "0"))
        ax.set_ylabel(f"{oname} adapter (%)")
        info[f"{obj}_open"] = any_miss
    stage_axes(axes)
    for ax in axes.flat:
        bs.grid(ax, minor=not info["symlog"])
    handles = [bs.handle(WM, "o", "Adapter trained on the token watermark", ls="-", ms=3.0), bs.handle(GREY, "o", "Control, no watermark", ls="-", ms=3.0),
               bs.handle(bs.INK, "", "“Clean” limit, 2%", ls="--", lw=0.8)]  # fmt: skip
    if info["read_open"] or info["write_open"]:
        handles.append(bs.handle(WM, "o", "Score below 75", hollow=True, ms=3.0))
    bs.legend(fig, handles=handles, loc="outside lower center", ncol=2 if len(handles) > 3 else 3)
    bs.title(fig, "Change in loss on ordinary text")
    print(bs.save(fig, "figI3_watermark_damage"))
    return drawn | info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional", action="store_true", help="also draw values that missing runs can still change")  # fmt: skip
    a = ap.parse_args()
    d = R.Data()
    info = fig_budget(d, a.provisional)
    print(info)
    print(fig_scores(d))
    info |= fig_damage(d, a.provisional)
    print(info)
    R.captions(d, info)
