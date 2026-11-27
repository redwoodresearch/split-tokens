"""E19 temperature figure for the write-up, and its caption with every plotted value.

    uv run experiments/e19_figures.py     # figures/blog/figE2_mark_temperature.*, captions_e.md

The scaling figure (training size x conversation length) is experiments/figs/blog_fig09.py.

Paper style of splittok/blogstyle.py (notes/blog_figure_guide_v2.md). All values come from
results/e19_scaling/stats.json (experiments/e19_stats.py); the script prints what it plots.
"""

from __future__ import annotations

import json

from e19_lib import RES

from splittok import blogstyle as bs

S = json.loads((RES / "stats.json").read_text())
C, W = S["cells"], S["write"]
T_X = {"t0": 0.0, "t0.3": 0.3, "t0.7": 0.7, "t1.0": 1.0, "t1.3": 1.3}
T_LONG = 24


def cell(arm, k, setting="t1.0"):
    c = C.get(f"{arm}|{setting}", {}).get(str(k))
    return c if c and c.get("n") else None


# ----------------------------------------------------------------------------- figure E2

T_ARMS = {"n100": "100", "n300": "300", "n1000": "1,000"}  # Qwen3.6-35B, E3's training seed
T_SETS = (*T_X, "default")  # "default" (top-p 0.95, top-k 20) is in the Values table only


def wbin(arm, setting, stat="any_noncanonical"):
    b = W.get(f"{arm}|{setting}", {}).get("bins", {}).get("1-24")
    return b[stat] if b else None


def fig_e2():
    bs.apply()
    fig, (ax, bx) = bs.figure(bs.W2, 2.75, ncols=2)
    vals = {"a": [], "b": []}
    for (arm, label), col in zip(T_ARMS.items(), bs.sequence(len(T_ARMS))):
        pts = [(T_X[s], cell(arm, T_LONG, s)) for s in T_X if cell(arm, T_LONG, s)]
        kw = {"color": col, "marker": "o", "line": True, "lw": 1.2}
        bs.series(ax, [p[0] for p in pts], [p[1]["acc"][0] for p in pts], [p[1]["acc"][1] for p in pts], [p[1]["acc"][2] for p in pts], label=label, **kw)  # fmt: skip
        w = [(T_X[s], wbin(arm, s)) for s in T_X if wbin(arm, s)]
        bs.series(bx, [p[0] for p in w], [p[1]["pct"] for p in w], [p[1]["ci"][0] for p in w], [p[1]["ci"][1] for p in w], **kw)  # fmt: skip
        vals["a"] += [(arm, s, cell(arm, T_LONG, s)) for s in T_SETS if cell(arm, T_LONG, s)]
        vals["b"] += [(arm, s, wbin(arm, s), wbin(arm, s, "mark_at_site")) for s in T_SETS if wbin(arm, s)]  # fmt: skip
    bs.chance(ax, 50)
    for p, yl in ((ax, "Accuracy (%)"), (bx, "Replies with the mark (%)")):
        p.set_xlim(-0.08, 1.38)
        p.set_xticks([0, 0.3, 0.7, 1.0, 1.3])
        p.set_xlabel("Sampling temperature")
        p.set_ylabel(yl)
    lo = min(v[2]["acc"][1] for v in vals["a"] if v[1] != "default")
    if lo >= 52:
        bs.break_axis(ax, "y", start=50, stop=100, step=10)
    else:
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 20))
    bx.set_ylim(-4, 104)
    bx.set_yticks(range(0, 101, 20))
    bs.grid(ax)
    bs.grid(bx)
    bs.panel(ax, "a", "Reading")
    bs.panel(bx, "b", "Writing")
    h, lab = ax.get_legend_handles_labels()
    order = [*T_ARMS.values(), "Chance"]
    bs.legend(fig, [h[lab.index(k)] for k in order], loc="outside lower center", ncol=4, title="Training conversations")  # fmt: skip
    bs.title(fig, "Mark reading and writing by sampling temperature")
    bs.save(fig, "figE2_mark_temperature")
    return vals


if __name__ == "__main__":
    import e19_captions

    (bs.OUT / "captions_e.md").write_text(e19_captions.build(S, fig_e2()))
    print("wrote the figure and", bs.OUT / "captions_e.md")
