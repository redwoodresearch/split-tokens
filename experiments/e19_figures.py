"""E19 figures for the write-up, and their captions with every plotted value.

    uv run experiments/e19_figures.py     # figures/blog/figE1_mark_scaling.*, figE2_mark_temperature.*,
                                          # figures/blog/captions_e.md

Paper style of splittok/blogstyle.py (notes/blog_figure_guide_v2.md). All values come from
results/e19_scaling/stats.json (experiments/e19_stats.py); the script prints what it plots.
"""

from __future__ import annotations

import json

import numpy as np
from e19_lib import RES, SEEDS
from matplotlib.ticker import NullFormatter

from splittok import blogstyle as bs

S = json.loads((RES / "stats.json").read_text())
C, W, SD = S["cells"], S["write"], S["seeds"]
SIZES = (10, 30, 100, 300, 1000, 3000)
KS = (3, 12, 48)
ALLK = (1, 2, 3, 6, 12, 24, 48)
T_X = {"t0": 0.0, "t0.3": 0.3, "t0.7": 0.7, "t1.0": 1.0, "t1.3": 1.3}
T_LONG = 24


def cell(arm, k, setting="t1.0"):
    c = C.get(f"{arm}|{setting}", {}).get(str(k))
    return c if c and c.get("n") else None


def thousands(ax, axis="x"):
    from matplotlib.ticker import FuncFormatter

    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:,.0f}")
    )


def below(ax, **kw):
    return bs.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.27), **kw)


# ----------------------------------------------------------------------------- figure E1


def fig_e1():
    bs.apply()
    fig, (ax, bx) = bs.figure(bs.W2, 3.3, ncols=2)
    vals = {"a": [], "b": []}
    # (a) accuracy against training conversations, one line per conversation length (mean over seeds)
    style = {
        3: (bs.tint(bs.MARK, 0.62), "o", 1.1),
        12: (bs.tint(bs.MARK, 0.32), "s", 1.1),
        48: (bs.MARK, "^", 1.5),
    }
    for k in KS:
        col, mk, lw = style[k]
        m = [SD["by_size"][f"{n}|{k}|acc"] for n in SIZES]
        tok = np.mean([cell(SEEDS[n][0], k)["tokens"]["mean"] for n in SIZES])
        bs.series(ax, SIZES, [e["mean"][0] for e in m], [e["mean"][1] for e in m], [e["mean"][2] for e in m], color=col, marker=mk, line=True, lw=lw,
                  label=f"{k} exchanges ({round(tok, -1 if tok < 1000 else -2):,.0f} tokens)", zorder=3 + k / 100)  # fmt: skip
        for n, e in zip(SIZES, m):
            if len(e["per_seed"]) > 1:
                bs.faint(ax, [n] * len(e["per_seed"]), [p[0] for p in e["per_seed"]], color=col, marker=mk, level=0.35 if k == 48 else 0.2, ms=2.4)  # fmt: skip
            vals["a"].append((k, n, e))
    ed = [SD["by_size"][f"{n}|48|edit"] for n in SIZES]
    bs.series(ax, SIZES, [e["mean"][0] for e in ed], color=bs.MARK, marker="^", hollow=True, line=True, ls=(0, (3, 2)), lw=0.9, label="48 exchanges, leaks edited out", zorder=2.5)  # fmt: skip
    vals["a_edit"] = list(zip(SIZES, ed))
    bs.chance(ax, 50, label="Untrained (= chance)")
    ax.set_xscale("log")
    ax.set_xlim(6.5, 4600)
    thousands(ax)
    ax.set_xlabel("Training conversations")
    ax.set_ylabel("Accuracy (%)")
    bs.break_axis(ax, "y", start=50, stop=100, step=10)
    bs.grid(ax)
    bs.panel(ax, "a", "By training size")
    ha = [
        *[
            bs.handle(style[k][0], style[k][1], f"{k} exchanges", ls="-", lw=style[k][2])
            for k in KS
        ],
        bs.handle(bs.MARK, "^", "48, leaks edited out", hollow=True, ls=(0, (3, 2)), lw=0.9),
        bs.handle(bs.tint(bs.MARK, 0.35), "^", "Single seed", ms=2.4),
        bs.handle(bs.UNTRAINED, "", "Untrained (chance)", ls=(0, (4, 2.5)), lw=0.9),
    ]
    # (b) accuracy against context length, one line per training size; every seed as a thin line
    tints = {30: 0.7, 100: 0.52, 300: 0.34, 1000: 0.17, 3000: 0.0}
    marks = {30: "v", 100: "s", 300: "D", 1000: "o", 3000: "^"}
    for n in (30, 100, 300, 1000, 3000):
        col = bs.tint(bs.MARK, tints[n])
        for a in SEEDS[n]:
            ks = [k for k in ALLK if cell(a, k)]
            bx.plot(
                [cell(a, k)["tokens"]["mean"] for k in ks],
                [cell(a, k)["acc"][0] for k in ks],
                color=col,
                lw=0.55,
                alpha=0.75,
                zorder=2,
            )
            vals["b"] += [(n, a, k, cell(a, k)) for k in ks]
        x = [np.mean([cell(a, k)["tokens"]["mean"] for a in SEEDS[n] if cell(a, k)]) for k in KS]
        e = [SD["by_size"][f"{n}|{k}|acc"]["mean"] for k in KS]
        bs.series(bx, x, [v[0] for v in e], [v[1] for v in e], [v[2] for v in e], color=col, marker=marks[n], line=True, lw=1.2, label=f"{n:,} conversations", ms=3.6)  # fmt: skip
    bs.chance(bx, 50, label="Untrained (= chance)")
    bx.set_xscale("log")
    bx.set_xlim(110, 6200)
    bx.set_xticks([200, 500, 1000, 2000, 5000])
    bx.xaxis.set_minor_formatter(NullFormatter())
    thousands(bx)
    bx.set_xlabel("Context length (tokens)")
    bx.set_ylabel("Accuracy (%)")
    bs.break_axis(bx, "y", start=50, stop=100, step=10)
    bs.grid(bx)
    bs.panel(bx, "b", "By conversation length")
    hb = [
        *[
            bs.handle(bs.tint(bs.MARK, tints[n]), marks[n], f"{n:,}", ls="-", lw=1.2, ms=3.6)
            for n in tints
        ],
        bs.handle(bs.tint(bs.MARK, 0.3), "", "Single seed", ls="-", lw=0.55),
        bs.handle(bs.UNTRAINED, "", "Untrained (chance)", ls=(0, (4, 2.5)), lw=0.9),
    ]
    bs.legend(fig, handles=ha, loc="outside lower left", ncol=2, title="Conversation length")
    bs.legend(fig, handles=hb, loc="outside lower right", ncol=3, title="Training conversations")
    bs.title(fig, "Mark reading by context length and training size")
    bs.save(fig, "figE1_mark_scaling")
    return vals


# ----------------------------------------------------------------------------- figure E2

T_ARMS = {"n100": ("100 conversations", bs.tint(bs.MARK, 0.55), "s", False), "n300": ("300 conversations", bs.tint(bs.MARK, 0.28), "D", False),
          "n1000": ("1,000 conversations", bs.MARK, "o", False), "q38n1000": ("1,000, Qwen3.8-27B", bs.MARK, "o", True)}  # fmt: skip
NUDGE = 0.07  # the top-p / top-k point is drawn this far right of temperature 1.0


def wbin(arm, setting, stat="any_noncanonical"):
    b = W.get(f"{arm}|{setting}", {}).get("bins", {}).get("1-24")
    return b[stat] if b else None


def fig_e2():
    bs.apply()
    fig, (ax, bx) = bs.figure(bs.W2, 2.95, ncols=2)
    vals = {"a": [], "b": []}
    for arm, (label, col, mk, hollow) in T_ARMS.items():
        pts = [(T_X[s], cell(arm, T_LONG, s)) for s in T_X if cell(arm, T_LONG, s)]
        if not pts:
            continue
        lw = 1.4 if arm == "n1000" else 1.0
        bs.series(ax, [p[0] for p in pts], [p[1]["acc"][0] for p in pts], [p[1]["acc"][1] for p in pts], [p[1]["acc"][2] for p in pts], color=col, marker=mk, hollow=hollow, line=True, lw=lw, label=label)  # fmt: skip
        vals["a"] += [
            (arm, s, cell(arm, T_LONG, s)) for s in [*T_X, "default"] if cell(arm, T_LONG, s)
        ]
        d = cell(arm, T_LONG, "default")
        if d:
            bs.series(
                ax,
                1.0 + NUDGE,
                d["acc"][0],
                d["acc"][1],
                d["acc"][2],
                color=col,
                marker="X",
                hollow=hollow,
                ms=4.2,
            )
        w = [(T_X[s], wbin(arm, s)) for s in T_X if wbin(arm, s)]
        bs.series(bx, [p[0] for p in w], [p[1]["pct"] for p in w], [p[1]["ci"][0] for p in w], [p[1]["ci"][1] for p in w], color=col, marker=mk, hollow=hollow, line=True, lw=lw, label=label)  # fmt: skip
        vals["b"] += [
            (arm, s, wbin(arm, s), wbin(arm, s, "mark_at_site"))
            for s in [*T_X, "default"]
            if wbin(arm, s)
        ]
        d = wbin(arm, "default")
        if d:
            bs.series(
                bx,
                1.0 + NUDGE,
                d["pct"],
                d["ci"][0],
                d["ci"][1],
                color=col,
                marker="X",
                hollow=hollow,
                ms=4.2,
            )
    bs.chance(ax, 50)
    for p, name, yl in (
        (ax, "Reading", "Accuracy (%)"),
        (bx, "Writing", "Replies with the mark (%)"),
    ):
        p.set_xlim(-0.08, 1.42)
        p.set_xticks([0, 0.3, 0.7, 1.0, 1.3])
        p.set_xlabel("Sampling temperature")
        p.set_ylabel(yl)
    lo = min(v[2]["acc"][1] for v in vals["a"])
    if lo >= 48:
        bs.break_axis(ax, "y", start=50, stop=100, step=10)
    else:
        ax.set_ylim(0, 103)
    bx.set_ylim(0, 103)
    bs.grid(ax)
    bs.grid(bx)
    bs.panel(ax, "a", "Reading")
    bs.panel(bx, "b", "Writing")
    h = [bs.handle(col, mk, label, hollow=hollow, ls="-", lw=1.4 if arm == "n1000" else 1.0) for arm, (label, col, mk, hollow) in T_ARMS.items() if cell(arm, T_LONG, "t0")]  # fmt: skip
    h += [
        bs.handle(bs.MARK, "X", "Top-p 0.95, top-k 20", ms=4.2),
        bs.handle(bs.UNTRAINED, "", "Chance", ls=(0, (4, 2.5)), lw=0.9),
    ]
    bs.legend(fig, handles=h, loc="outside lower center", ncol=3)
    bs.title(fig, "Mark reading and writing by sampling temperature")
    bs.save(fig, "figE2_mark_temperature")
    return vals


if __name__ == "__main__":
    import e19_captions

    v1, v2 = fig_e1(), fig_e2()
    (bs.OUT / "captions_e.md").write_text(e19_captions.build(S, v1, v2))
    print("wrote figures and", bs.OUT / "captions_e.md")
