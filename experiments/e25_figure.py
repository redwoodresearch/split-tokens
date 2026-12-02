"""E25 figure: figures/blog/figF_training_stages.{png,svg,pdf} and figures/blog/captions_f.md.

    uv run experiments/e25_stats.py && uv run experiments/e25_figure.py

The continuation of figH_pretraining (experiments/e24_figure.py) through every training stage after
pretraining: one
measure (non-canonical starts per 1,000 tokens, figH's panel a), the three models of figH with its
names and colours, one facet per stage in pipeline order, x = how far through the stage the
checkpoint is (percent of that model's optimiser steps in the stage; the stages differ in length by
model, see LENGTH), band = 95% bootstrap interval over the 494 documents. Pretraining is not drawn (it is figH); the
facets share one y-axis, and a model's line starts in each of them at the checkpoint it ended the
previous stage with. A dotted segment joins two checkpoints when nothing
public lies between them and the step count of the second is not published.
Values: results/e25_stages/stats.json (`checkpoints[<key>].all.A1`); paths:
results/e25_stages/paths.json. (Amendment 2 of notes/e25_design.md.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from e24_figure import RUNS  # figH's models, names and colours
from e25_stats import rl13

from splittok import blogstyle as bs

RES = ROOT / "results" / "e25_stages"
CHAIN = {
    "o2-7b": "o2-7b",
    "o2-13b": "o2-13b",
    "o3-7b": "o3-7b-think",
}  # figH run -> chain followed after pretraining
M = "A1"
# facet: (stage, heading, relative width, x ticks in percent)
FACETS = [
    ("midtrain", "Mid-training", 1.2, [0, 50, 100]),
    ("longctx", "Long-context", 0.8, [0, 50, 100]),
    ("sft", "Instruction tuning", 1.2, [0, 50, 100]),
    ("dpo", "Preference tuning", 0.8, [0, 50, 100]),
    ("rl", "RL", 1.0, [0, 50, 100]),
]
# a release whose own step count is not published is taken to lie this far after the last public step
AFTER = {"sft": 2000, "rl": 60}
# steps that count as 100% of a stage (the caption quotes these; None = only start and end are public)
LENGTH = {
    "midtrain": {"o2-7b": 11931, "o2-13b": 11931, "o3-7b": 47684},
    "longctx": {"o3-7b": 11921},
    "sft": {"o2-7b": None, "o2-13b": None, "o3-7b": 45000},
    "dpo": {"o2-7b": None, "o2-13b": None, "o3-7b": None},
    "rl": {"o2-7b": 420, "o2-13b": 1020, "o3-7b": 1400},
}
NOT_DRAWN = (
    "-mid1-11931",
)  # a single run's own last step, where the stage ends on the average of several runs


def segments(P: list[dict], chain: str, stage: str, have: set) -> tuple[list[tuple], int | None]:
    """([x in percent of the stage], [key], dotted) pieces of one model's line in one stage facet, and
    the number of steps taken as 100% (None when only the start and the end of the stage are public)."""
    ps = [rl13(P)] if (chain, stage) == ("o2-13b", "rl") else [p for p in P if (p["chain"], p["stage"]) == (chain, stage)]  # fmt: skip
    out = []
    for p in ps:
        pts = [(s, k) for s, k in zip(p["steps"], p["keys"], strict=True) if k in have and not k.endswith(NOT_DRAWN)]  # fmt: skip
        known = [(s, k) for s, k in pts if s is not None]
        if len(known) >= 2:
            out.append(([s for s, _ in known], [k for _, k in known], False))
        if pts and pts[-1][0] is None and known:  # the release: no step count
            x0 = known[-1][0]
            x1 = None if len(known) == 1 else x0 + AFTER[stage]
            out.append(([x0, x1], [known[-1][1], pts[-1][1]], True))
    total = max((x[-1] for x, _, _ in out if x[-1] is not None), default=None)
    pct = [
        ([100.0 if v is None else 100 * v / total if total else 0.0 for v in x], k, d)
        for x, k, d in out
    ]
    return pct, total


def draw(S: dict, P: list[dict]) -> dict:
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.75, ncols=len(FACETS), width_ratios=[f[2] for f in FACETS])
    fig.get_layout_engine().set(wspace=0.0, w_pad=0.012)
    ck, drawn = S["checkpoints"], {}
    lows, highs = [], []
    for ax, (stage, head, _, ticks) in zip(axes, FACETS, strict=True):
        for run, _lab, col in RUNS:
            segs, total = segments(P, CHAIN[run], stage, set(ck) - set(S["broken"]))
            if segs:
                assert total == LENGTH[stage][run], (stage, run, total)
            pieces = [(x, [ck[k]["all"][M] for k in keys], dotted) for x, keys, dotted in segs]
            for x, vals, dotted in pieces:
                y, lo, hi = zip(*vals, strict=True)
                ax.fill_between(x, lo, hi, color=col, alpha=0.14, lw=0, zorder=2)
                bs.series(ax, x, y, color=col, marker="o", line=True, ms=1.7, lw=0.9, ls=":" if dotted else "-")  # fmt: skip
                drawn.setdefault(stage, {}).setdefault(run, 0)
                drawn[stage][run] += len(x)
                lows += lo
                highs += hi
        ax.set_yscale("log")
        ax.set_xlim(-7, 107)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(head, fontsize=bs.BASE + 1)
    axes[len(axes) // 2].set_xlabel("Progress through the stage (%)")  # one label for all five
    # y: one axis for every facet, set from what is drawn (pretraining is figH's panel (a))
    axes[0].set_ylabel("Per 1,000 tokens")
    for ax in axes[1:]:
        ax.sharey(axes[0])
        ax.tick_params(axis="y", which="both", left=False, labelleft=False)
    axes[0].set_ylim(min(lows) / 1.06, max(highs) * 1.06)
    axes[0].yaxis.set_major_locator(FixedLocator([1.5, 2, 3, 4, 5]))
    for ax in axes:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        bs.grid(ax)
    bs.legend(fig, handles=[bs.handle(c, "o", lab, ls="-", ms=2.4) for _, lab, c in RUNS], loc="outside lower center", ncol=3)  # fmt: skip
    bs.title(fig, "Non-canonical starts after pretraining")
    print(bs.save(fig, "figF_training_stages"))
    return drawn


if __name__ == "__main__":
    S = json.loads((RES / "stats.json").read_text())
    P = json.loads((RES / "paths.json").read_text())
    print(draw(S, P))
    from e25_report import captions

    captions(S, P)
