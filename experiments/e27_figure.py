"""E27 figures: figures/blog/figJ*_wordsplit_* (.png, .svg, .pdf) and figures/blog/captions_j.md.

    uv run experiments/e27_stats.py && uv run experiments/e27_figure.py
    uv run experiments/e27_figure.py --res DIR --out DIR     # another results folder (tests)

Columns are the three stages of training (pretraining with tokens seen on a log axis, as
figH_pretraining; instruction tuning and RL with "Progress (%)", as figF_training_stages); reading
is the top row and writing the bottom one, and every loss axis runs the same way: lower = easier.

figJ   the main figure: the headline loss at every checkpoint. Reading: loss of the answer (chance
       marked). Writing: extra loss per watermark place. Before any training (blue), after training
       at the primary budget (reddish purple; pale ticks = single seeds), the visible reference at
       the same budget (grey dashed).
figJ2  the curves behind it: the same losses against trained parameters, one line per checkpoint.
figJ3  what the reading adapter at the primary budget calls a watermark, by kind of test passage
       (median and range over the checkpoints of a stage), with the counting-only reference.
figJ4  side effects: change in loss on ordinary text against the published checkpoint (writing
       adapter, reading adapter, control) and, if gen_counts.json is there, misspelled words in
       generated text against the published checkpoint after the same prefix.
figJ5  what the extra loss does not show: the probability that a whole watermark place is written,
       against trained parameters, one line per checkpoint.

Every value drawn comes from the results folder through `e27_report.Data` and its row functions;
the caption file is written by `e27_report.captions` with the numbers behind each figure. Works on a
partly finished run: a figure that has nothing to draw yet is skipped and its caption says why.
"""

from __future__ import annotations

import argparse
import math
import sys
import textwrap
from pathlib import Path

from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_report as R
import e27_text as X
from e26_figure import GREY, SEED, WIDTHS, WM, set_x

from splittok import blogstyle as bs

BLUE, ORANGE, INK = bs.INTERNAL, bs.EXTRA[1], "#4d4d4d"
KW = {"line": True, "ms": 3.0, "lw": 1.1}
KTICK = {
    10: "10",
    100: "100",
    1e3: "1k",
    1e4: "10k",
    1e5: "100k",
    1e6: "1M",
    1e7: "10M",
    1e8: "100M",
}
LN2 = math.log(2)
SYMLOG_OVER, SYMLOG_LIN = (
    30.0,
    5.0,
)  # figJ4: a loss axis that is logarithmic beyond 5% once a change exceeds 30%
P_FLOOR = 0.01  # figJ5: the lowest probability (%) its log axis shows
NAN = float("nan")
LINE = {"marker": "o", "ls": "-", "ms": 3.0, "lw": 1.1}
# how each legend entry of e27_text.LEGEND is drawn (keyword arguments of bs.handle)
STYLE = {"before": {"color": BLUE, **LINE}, "after_both": {"color": WM, **LINE}, "after_read": {"color": WM, **LINE}, "after_write": {"color": WM, **LINE},
         "visible": {"color": GREY, **LINE, "hollow": True, "ls": "--"}, "seeds": {"color": SEED, "marker": "_", "ms": 7.0},
         "wm": {"color": WM, "marker": "o", "ms": 4.0}, "trained": {"color": GREY, "marker": "o", "ms": 4.0}, "held": {"color": ORANGE, "marker": "o", "ms": 4.0},
         "length": {"color": "#000000", "marker": "|", "ms": 8.5}, "write": {"color": WM, **LINE}, "read": {"color": WM, **LINE, "hollow": True, "ls": "--"},
         "control": {"color": GREY, **LINE}, "published": {"color": BLUE, **LINE}}  # fmt: skip


def frame(nrows: int, height: float, stages: bool = True):
    """nrows x 3 panels: stage names on top, one y-axis per row (tick labels on the left panel only)."""
    fig, axes = bs.figure(
        bs.W2, height, nrows=nrows, ncols=3, width_ratios=WIDTHS if stages else None, squeeze=False
    )
    fig.get_layout_engine().set(wspace=0.0, w_pad=0.012, hspace=0.0, h_pad=0.02)
    for c, (_, sname) in enumerate(R.STAGES):
        axes[0][c].set_title(sname, fontsize=bs.BASE + 1)
    for row in axes:
        for ax in row[1:]:
            ax.sharey(row[0])
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
    return fig, axes


def stage_axes(axes) -> None:
    """x = the checkpoint, per column (figH / figF conventions); tick labels on the bottom row only."""
    for r, row in enumerate(axes):
        for ax, (stage, _) in zip(row, R.STAGES, strict=True):
            set_x(ax, stage)
            if r < len(axes) - 1:
                ax.tick_params(axis="x", which="both", labelbottom=False)
            else:
                ax.set_xlabel(X.AXES["tokens" if stage == "pretrain" else "progress"])


def k_axis(row, lo: float, hi: float) -> None:
    """x = trained parameters, log, the same range in the three panels of a row: a tick at every
    power of ten, labelled inside the range of the budgets only (so that the labels of neighbouring
    panels stay apart), and the axis named once, under the middle panel."""
    ticks = [t for t in KTICK if lo / 2.2 <= t <= hi * 2.2]
    shown = [t for t in ticks if lo * 0.999 <= t <= hi * 1.001] or ticks
    if len(shown) > 4:
        shown = shown[::2]
    for ax in row:
        ax.set_xscale("log")
        ax.set_xlim(lo / 2.2, hi * 2.2)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _, shown=shown: KTICK[v] if v in shown else "")
        )
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
    row[1].set_xlabel(X.AXES["k"])


def loss_ticks(row, lo: float, hi: float) -> None:
    """y-axis of a row of reading losses: round ticks, chance (ln 2) marked in every panel; a round
    tick that would sit on the chance tick's label is dropped."""
    pad = 0.06 * (hi - lo)
    step = next(s for s in (0.2, 0.5, 1.0, 2.0, 5.0) if (hi - lo) / s <= 5.5)
    ticks = [round(i * step, 6) for i in range(math.floor(lo / step), math.ceil(hi / step) + 1)]
    ticks = [
        t for t in ticks if lo - pad <= t <= hi + pad and abs(t - LN2) > 0.08 * (hi - lo + 2 * pad)
    ]
    row[0].set_ylim(lo - pad, hi + pad)
    row[0].set_yticks([*ticks, LN2], [f"{t:g}" for t in ticks] + ["0.69"])
    for ax in row:
        bs.chance(ax, LN2)


def span(ys: list, floor: float | None = 0.0, pad: float = 0.06) -> tuple:
    """Limits that enclose the values (and `floor`, e.g. zero) with a little room."""
    lo, hi = (
        min([*ys, floor] if floor is not None else ys),
        max([*ys, floor] if floor is not None else ys),
    )
    room = pad * ((hi - lo) or 1.0)
    return lo - room, hi + room


def handles(d: R.Data, keys, **kw) -> list:
    """Legend handles for entries of e27_text.LEGEND, with the labels the captions quote."""
    return [
        bs.handle(label=label, **STYLE[key])
        for key, (label, _) in zip(keys, R.legend(d, keys, **kw), strict=True)
    ]


def ck_handles(d: R.Data, n: int, keys: list[str]) -> list:
    """Legend for one line per checkpoint: the first, a middle and the last colour of the sequence,
    each only if a checkpoint at that position has a line (`keys`, from e27_report.ck_legend)."""
    cols = bs.sequence(n)
    col = {"first": cols[0], "middle": cols[n // 2], "last": cols[-1]}
    return [
        bs.handle(col[k], "o", label, ls="-", ms=2.6, lw=1.0)
        for k, (label, _) in zip(keys, R.legend(d, keys), strict=True)
    ]


def gapped(d: R.Data, stage: str, rows: list, get) -> tuple:
    """x and the values of `get(row)` over every checkpoint of the stage in order, None where there
    is no value: drawn with NaN there, so that a line never runs across a checkpoint without a result."""
    by = {r["checkpoint"]: get(r) for r in rows}
    keys = d.keys(stage)
    return [d.xpos(ck) for ck in keys], [by.get(ck) for ck in keys]


def nan(vals) -> list:
    return [NAN if v is None else v for v in vals]


# ----------------------------------------------------------------------------- figJ


def fig_loss(d: R.Data) -> dict | str:
    rows = {(obj, stage): R.loss_rows(d, obj, stage) for obj, _ in R.OBJS for stage, _ in R.STAGES}
    if not any(rows.values()):
        return "no result yet (no published checkpoint has been scored and no adapter at a primary budget)."
    bs.apply()
    fig, axes = frame(2, 4.75)
    drawn = {}
    for r, (obj, oname) in enumerate(R.OBJS):
        ys = []
        for c, (stage, _) in enumerate(R.STAGES):
            ax = axes[r][c]

            def line(key, stage=stage, rs=rows[obj, stage], ax=ax, ys=ys, **kw):
                x, y = gapped(d, stage, rs, lambda row: row[key])
                have = [v for v in y if v is not None]
                if have:
                    bs.series(ax, x, nan(y), marker="o", **KW, **kw)
                    ys.extend(have)
                return len(have)

            drawn[f"{obj} {stage}"] = {"before": line("before", color=BLUE, zorder=2.6),
                                       "visible": line("visible", color=GREY, hollow=True, ls="--", zorder=2.4),
                                       "after": line("after", color=WM, zorder=3)}  # fmt: skip
            for x in rows[obj, stage]:
                if len(x["seeds"]) > 1:  # each seed's own value, where two were run
                    ys.extend(x["seeds"].values())
                    ax.plot([x["x"]] * len(x["seeds"]), list(x["seeds"].values()), ls="none", marker="_", ms=7.0, mew=0.9, color=SEED, zorder=5)  # fmt: skip
        if obj == "read":
            loss_ticks(axes[r], min([0.0, *ys]), max([0.75, *ys]))
            axes[r][0].set_ylabel(X.AXES["read_loss"])
        else:
            axes[r][0].set_ylim(*span(ys or [1.0]))
            axes[r][0].set_ylabel(X.AXES["write_loss"])
    stage_axes(axes)
    for ax in axes.flat:
        bs.grid(ax)
    keys = R.loss_legend(d, rows)
    bs.legend(fig, handles=handles(d, keys), loc="outside lower center", ncol=1)
    bs.title(fig, X.TITLES["figJ_wordsplit_loss"])
    bs.save(fig, "figJ_wordsplit_loss")
    return {**drawn, "legend": keys}


# ----------------------------------------------------------------------------- figJ2 and figJ5


def per_checkpoint(d: R.Data, axes_row, obj: str, m: str, floor: float | None = None) -> tuple:
    """One line per checkpoint against trained parameters in the three panels of a row.
    Returns (all y drawn, lines per stage, the largest number of lines in a panel, values raised to `floor`)."""
    ys, n_lines, n_max, raised = [], {}, 0, 0
    for ax, (stage, _) in zip(axes_row, R.STAGES, strict=True):
        keys = d.keys(stage)
        cols = bs.sequence(max(len(keys), 2))
        n_max = max(n_max, len(keys))
        n_lines[stage] = 0
        for i, ck in enumerate(keys):
            pts = R.curve(d, ck, obj, m, gaps=True)  # a budget without a result breaks the line
            if not pts:
                continue
            x, y = zip(*pts, strict=True)
            if floor is not None:
                raised += sum(v is not None and v < floor for v in y)
                y = [v if v is None else max(v, floor) for v in y]
            bs.series(
                ax,
                x,
                nan(y),
                color=cols[i],
                marker="o",
                line=True,
                ms=2.3,
                lw=0.9,
                zorder=3 + 0.01 * i,
            )
            ys.extend(v for v in y if v is not None)
            n_lines[stage] += 1
    return ys, n_lines, n_max, raised


def fig_budgets(d: R.Data) -> dict | str:
    ks = {obj: [R.knum(k) for k in d.budgets(obj)] for obj, _ in R.OBJS}
    if not any(R.curve(d, c["key"], obj) for c in d.ck for obj, _ in R.OBJS):
        return "no adapter has a result yet."
    bs.apply()
    fig, axes = frame(2, 4.9)
    drawn, n_max = {}, 2
    for r, (obj, _) in enumerate(R.OBJS):
        ys, n_lines, n, _ = per_checkpoint(d, axes[r], obj, R.HEAD[obj])
        drawn[obj], n_max = n_lines, max(n_max, n)
        if obj == "read":
            loss_ticks(axes[r], min([0.0, *ys]), max([0.75, *ys]))
            axes[r][0].set_ylabel(X.AXES["read_loss"])
        else:
            axes[r][0].set_ylim(*span(ys or [1.0]))
            axes[r][0].set_ylabel(X.AXES["write_loss"])
        k_axis(axes[r], min(ks[obj] or [10]), max(ks[obj] or [1e6]))
    for ax in axes.flat:
        bs.grid(ax)
    keys = R.ck_legend(d, [(obj, R.HEAD[obj]) for obj, _ in R.OBJS])
    bs.legend(fig, handles=ck_handles(d, n_max, keys), loc="outside lower center", ncol=3)
    bs.title(fig, X.TITLES["figJ2_wordsplit_budgets"])
    bs.save(fig, "figJ2_wordsplit_budgets")
    return {**drawn, "legend": keys}


def fig_probability(d: R.Data) -> dict | str:
    ks = [R.knum(k) for k in d.budgets("write")]
    if not any(R.curve(d, c["key"], "write", "site_p") for c in d.ck):
        return "no writing adapter has a result yet."
    bs.apply()
    fig, axes = frame(1, 2.75)
    ys, n_lines, n_max, raised = per_checkpoint(d, axes[0], "write", "site_p", floor=P_FLOOR)
    ax = axes[0][0]
    ax.set_yscale("log")
    lo = 10.0 ** math.floor(math.log10(min(ys)))
    ax.set_ylim(lo / 1.6, 160)
    ticks = [10.0**e for e in range(round(math.log10(lo)), 3)]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    at_most = (
        f"\u2264{P_FLOOR:g}" if raised else f"{P_FLOOR:g}"
    )  # values below the floor are drawn on it
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: at_most if abs(v - P_FLOOR) < 1e-12 else f"{v:g}")
    )
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(X.AXES["site_p"])
    k_axis(axes[0], min(ks or [10]), max(ks or [1e6]))
    for a in axes.flat:
        bs.grid(a)
    keys = R.ck_legend(d, [("write", "site_p")])
    bs.legend(fig, handles=ck_handles(d, n_max, keys), loc="outside lower center", ncol=3)
    bs.title(fig, X.TITLES["figJ5_wordsplit_probability"])
    bs.save(fig, "figJ5_wordsplit_probability")
    return {
        "lines": n_lines,
        "floor": P_FLOOR,
        "raised": raised,
        "legend": keys,
    }


# ----------------------------------------------------------------------------- figJ3


def fig_specificity(d: R.Data) -> dict | str:
    if d.rp is None:
        return f"the primary reading budget is not fixed ({d.open['read']})."
    kinds = d.kinds()
    vals = {stage: R.spec_values(d, d.mark, d.rp, stage) for stage, _ in R.STAGES}
    if not kinds or not any(v.get(kind) for v in vals.values() for kind, _, _ in kinds):
        return "no reading adapter at the primary budget has a result yet."
    bs.apply()
    fig, axes = bs.figure(bs.W2, 0.62 + 0.27 * len(kinds) + 0.55, ncols=3, sharey=True)
    fig.get_layout_engine().set(wspace=0.0, w_pad=0.03)
    colour = {"wm": WM, "trained": GREY, "held": ORANGE}
    pos = {kind: len(kinds) - 1 - i for i, (kind, _, _) in enumerate(kinds)}
    keys = R.spec_legend(d)
    lb = (R.g(d.length(), "test", "called") or {}) if "length" in keys else {}
    drawn = {}
    for ax, (stage, sname) in zip(axes, R.STAGES, strict=True):
        drawn[stage] = 0
        for kind, _, grp in kinds:
            v, y = vals[stage].get(kind), pos[kind]
            if kind in lb:  # the counting-only reference: the same in every panel
                ax.plot(
                    [lb[kind]],
                    [y],
                    ls="none",
                    marker="|",
                    ms=8.5,
                    mew=1.2,
                    color="#000000",
                    zorder=2.5,
                )
            if v:
                ax.plot(
                    [min(v), max(v)],
                    [y, y],
                    color=colour[grp],
                    lw=1.6,
                    solid_capstyle="butt",
                    zorder=3,
                )
                bs.series(
                    ax,
                    [y],
                    [R.med(v)],
                    color=colour[grp],
                    marker="o",
                    ms=4.0,
                    horizontal=True,
                    zorder=4,
                )
                drawn[stage] = max(drawn[stage], len(v))
        ax.set_title(sname, fontsize=bs.BASE + 1)
        ax.set_xlim(-6, 106)
        ax.xaxis.set_major_locator(FixedLocator([0, 50, 100]))
        ax.set_ylim(-0.6, len(kinds) - 0.4)
    labels = [textwrap.fill(name, 25) for _, name, _ in kinds]
    bs.categorical(axes[0], "y", [pos[kind] for kind, _, _ in kinds], labels)
    for ax in axes[1:]:
        ax.tick_params(axis="y", which="both", left=False, labelleft=False)
    axes[1].set_xlabel(X.AXES["called"])
    for ax in axes:
        bs.grid(ax, axis="x")
    bs.legend(fig, handles=handles(d, keys), loc="outside lower center", ncol=2)
    bs.title(fig, X.TITLES["figJ3_wordsplit_specificity"])
    bs.save(fig, "figJ3_wordsplit_specificity")
    return {"checkpoints": drawn, "kinds": [k for k, _, _ in kinds], "legend": keys}


# ----------------------------------------------------------------------------- figJ4


def fig_damage(d: R.Data) -> dict | str:
    rows = {stage: R.damage_rows(d, stage) for stage, _ in R.STAGES}
    if not any(rows.values()):
        return "no adapter at a primary budget has been compared with its published checkpoint yet."
    gm = R.gen_measure(d)
    gen = {stage: R.gen_rows(d, stage, gm) for stage, _ in R.STAGES} if gm else {}
    gm = gm if any(gen.values()) else None
    bs.apply()
    fig, axes = frame(2 if gm else 1, 4.75 if gm else 3.05)
    series = (("control", GREY, {"zorder": 2.4}), ("read", WM, {"hollow": True, "ls": "--", "zorder": 2.8}), ("write", WM, {"zorder": 3}))  # fmt: skip
    ys, drawn = [], {}
    for ax, (stage, _) in zip(axes[0], R.STAGES, strict=True):
        ax.axhline(0, color=INK, lw=0.7, zorder=1.6)
        for name, col, kw in series:
            x, e = gapped(
                d,
                stage,
                rows[stage],
                lambda r, name=name: r[name] if R.val(r[name]) is not None else None,
            )
            have = [v for v in e if v is not None]
            drawn[f"loss {name} {stage}"] = len(have)
            if have:
                v, lo, hi = (
                    nan([b if b is None else b.get(f, b["v"]) for b in e])
                    for f in ("v", "lo", "hi")
                )
                bs.series(ax, x, v, lo, hi, color=col, marker="o", **KW, **kw)
                ys += [b.get(f, b["v"]) for b in have for f in ("lo", "hi")]
    ax = axes[0][0]
    symlog = max(abs(v) for v in ys) > SYMLOG_OVER
    if symlog:
        ax.set_yscale("symlog", linthresh=SYMLOG_LIN, linscale=1.0)
        top = 10.0 ** math.ceil(math.log10(max(ys)))
        ax.set_ylim(min(-SYMLOG_LIN, 1.3 * min(ys)), 1.3 * top)
        ticks = [
            t for t in (-100, -10, -5, 0, 5, 10, 100, 1000, 10000) if ax.get_ylim()[0] <= t <= top
        ]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_ylim(*span(ys, pad=0.08))
    ax.set_ylabel(X.AXES["d_loss"])
    if gm:
        gy = []
        for ax, (stage, _) in zip(axes[1], R.STAGES, strict=True):
            for name, col, kw in (("published", BLUE, {"zorder": 2.4}), *series[1:]):
                x, y = gapped(d, stage, gen[stage], lambda r, name=name: r[name])
                have = [v for v in y if v is not None]
                drawn[f"misspelled {name} {stage}"] = len(have)
                if have:
                    bs.series(ax, x, nan(y), color=col, marker="o", **KW, **kw)
                    gy += have
        axes[1][0].set_ylim(*span(gy, pad=0.08))
        axes[1][0].set_ylabel(X.AXES["misspelled"])
    stage_axes(axes)
    for ax in axes.flat:
        bs.grid(ax, minor=not symlog or ax not in axes[0])
    keys = R.damage_legend(d, gm)
    bs.legend(fig, handles=handles(d, keys), loc="outside lower center", ncol=2)
    bs.title(fig, X.TITLES["figJ4_wordsplit_damage"])
    bs.save(fig, "figJ4_wordsplit_damage")
    return {**drawn, "gen": gm, "symlog": symlog, "legend": keys}


FIGURES = (("figJ_wordsplit_loss", fig_loss), ("figJ2_wordsplit_budgets", fig_budgets), ("figJ3_wordsplit_specificity", fig_specificity),
           ("figJ4_wordsplit_damage", fig_damage), ("figJ5_wordsplit_probability", fig_probability))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--res",
        type=Path,
        default=R.RES,
        help="results folder with stats.json (default: results/e27_wordsplit_olmo)",
    )
    ap.add_argument(
        "--out", type=Path, help="where the figures and captions_j.md go (default: figures/blog)"
    )
    a = ap.parse_args()
    if a.out:
        bs.OUT = a.out
    d = R.Data(a.res)
    info = {}
    for name, make in FIGURES:
        x = info[name] = make(d)
        print(
            f"{name}: not drawn, {x}"
            if isinstance(x, str)
            else f"{name} -> {bs.OUT / name}.png  {x}"
        )
        if isinstance(x, str) and (old := sorted(Path(bs.OUT).glob(f"{name}.*"))):
            print(
                f"  WARNING: files of an earlier run are still there and no longer match the captions: {[f.name for f in old]}"
            )
    text = R.captions(d, info).read_text()
    for name, x in info.items():  # the captions must name what was drawn
        if isinstance(x, dict):
            absent = [
                t
                for t in (X.TITLES[name], *(label for label, _ in R.legend(d, x["legend"])))
                if t not in text
            ]
            assert not absent, f"captions_j.md does not quote what {name} shows: {absent}"


if __name__ == "__main__":
    main()
