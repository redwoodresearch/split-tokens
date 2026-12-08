"""Temperature figure of the th set (figE2) with the untrained model at every temperature.

    uv run experiments/figs/blog_figE2_base.py   # figures/blog/figE2_mark_temperature_th_base.{png,svg,pdf}

The two panels of figures/blog/figE2_mark_temperature_th.png (experiments/e19_figures.py with
WM_SET=th), drawn from the same numbers with the same helpers; one change: in (b) the untrained
model is a curve (grey, dashed, a point and its 95% band at each of the five temperatures) instead
of one horizontal line at its temperature-1.0 rate, and the panel is called "Unknown words".
Trained models: results/e22_final/scaling/stats.json and results/e22_th/scaling/stats.json, as
before. Untrained model: results/e29_base_temperature/stats.json `base.<setting>.odd_words_per_1000`
(experiments/e29_run.py, e29_stats.py: the same prompt lists, 200 conversations of 24 exchanges,
the same count and interval as the trained models' points).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

assert os.environ.setdefault("WM_SET", "th") == "th", "this figure is the th set's"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import e19_figures as E
from matplotlib.ticker import FixedLocator, NullFormatter

W, bs = E.W, E.bs
NAME = "figE2_mark_temperature_th_base"
STATS = W.RES / "e29_base_temperature" / "stats.json"
DASH = (0, (4, 2))


def main():
    bs.apply()
    data, fake = W.gather({s: E.block(s) for s in W.SCHEMES}, E.placeholder)
    assert W.complete(data, fake), "a watermark's sweep is missing"
    base = json.loads(STATS.read_text())["base"]
    assert set(base) == set(E.T_X), f"untrained model: temperatures {sorted(base)} only"
    x = list(E.T_X.values())
    fig, (ax, mx) = bs.figure(bs.W2, 2.6, ncols=2)
    for p, key in ((ax, "written"), (mx, "odd")):
        for j, (s, d) in enumerate(data.items()):
            v = [d[E.DRAWN, t][key] for t in E.T_X]
            W.banded(p, x, [u[0] for u in v], [u[1] for u in v], [u[2] for u in v], s, 3 + j / 10, key != "odd")  # fmt: skip
        p.set_xlim(-0.1, 1.4)
        p.set_xticks(x, ["0", "0.3", "0.7", "1", "1.3"])
        p.set_xlabel("Sampling temperature")
        bs.grid(p)
    W.pct_50(ax)
    ax.set_ylabel("Replies (%)")
    u = [base[t]["odd_words_per_1000"] for t in E.T_X]
    y, lo, hi = [e["pct"] for e in u], [e["ci"][0] for e in u], [e["ci"][1] for e in u]
    mx.fill_between(x, lo, hi, color=bs.UNTRAINED, alpha=0.16, lw=0, zorder=1.4)
    bs.series(mx, x, y, color=bs.UNTRAINED, marker="o", line=True, ls=DASH, lw=1.1, ms=3.0, zorder=2.5)  # fmt: skip
    ref = bs.handle(bs.UNTRAINED, "o", "Untrained model", ls=DASH, ms=3.0, lw=1.1)
    top = max([*hi, *[d[E.DRAWN, t]["odd"][2] for d in data.values() for t in E.T_X]])
    ticks = [10, 20, 50, 100, 200] + ([500] if top > 200 else []) + ([1000] if top > 500 else [])
    mx.set_yscale("log")
    mx.set_ylim(8, 1.1 * ticks[-1])
    mx.set_yticks(ticks, [f"{t:,}" for t in ticks])
    mx.yaxis.set_minor_locator(FixedLocator([m for m in (30, 40, 60, 70, 80, 90, 300, 400, 600, 700, 800, 900) if m < ticks[-1]]))  # fmt: skip
    mx.yaxis.set_minor_formatter(NullFormatter())
    mx.set_ylabel("Per 1,000 words")
    bs.panel(ax, "a", "Watermark written")
    bs.panel(mx, "b", "Unknown words")
    W.legend(fig, list(data), extra=[ref], ncol=5)
    bs.title(fig, "Token watermarks by sampling temperature")
    print("wrote", bs.save(fig, NAME))
    for t, e in zip(E.T_X, u):
        print(f"untrained {t}: {e['pct']:.1f} [{e['ci'][0]:.1f}, {e['ci'][1]:.1f}]")


if __name__ == "__main__":
    main()
