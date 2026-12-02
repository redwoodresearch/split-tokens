"""E25 figure: figures/blog/figF_training_stages.{png,svg,pdf} and figures/blog/captions_f.md.

    uv run experiments/e25_stats.py && uv run experiments/e25_figure.py

The continuation of figH_pretraining (experiments/e24_figure.py) through every training stage: one
measure (non-canonical starts per 1,000 tokens, figH's panel a), the three models of figH with its
names and colours, one facet per stage in pipeline order with the optimiser step inside the stage on
x, band = 95% bootstrap interval over the 494 documents. The pretraining facet is figH's panel (a)
against steps and has its own y-axis (the fall there is 54 to 2; the later stages move between 1.5
and 5); the later facets share one y-axis, and a model's line starts in each of them at the
checkpoint it ended the previous stage with. A dotted segment joins two checkpoints when nothing
public lies between them and the step count of the second is not published.
Values: results/e25_stages/stats.json (`checkpoints[<key>].all.A1`), results/e24_pretrain/stats.json
for the pretraining facet; paths: results/e25_stages/paths.json. (Amendment 2 of notes/e25_design.md.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from e24_figure import OFF_REV, RUNS  # figH's models, names and colours
from e25_stats import rl13

from splittok import blogstyle as bs

RES, E24_RES = ROOT / "results" / "e25_stages", ROOT / "results" / "e24_pretrain"
CHAIN = {
    "o2-7b": "o2-7b",
    "o2-13b": "o2-13b",
    "o3-7b": "o3-7b-think",
}  # figH run -> chain followed after pretraining
M = "A1"
# facet: (stage, x-axis title, relative width, right end of the x-axis in steps, ticks)
FACETS = [
    ("pretrain", "Pretraining\n(steps, log scale)", 1.25, None, [1e3, 1e4, 1e5, 1e6]),
    ("midtrain", "Mid-training\n(steps)", 1.25, 47684, [0, 20000, 40000]),
    ("longctx", "Long-context\n(steps)", 0.6, 11921, [0, 10000]),
    ("sft", "Instruction\ntuning (steps)", 1.25, 46000, [0, 20000, 40000]),
    ("dpo", "Preference\ntuning", 0.5, 1, [0, 1]),
    ("rl", "RL\n(steps)", 1.0, 1450, [0, 500, 1000]),
]
# a release whose own step count is not published is drawn this far after the last public step
AFTER = {"sft": 2000, "rl": 60}
NOT_DRAWN = (
    "-mid1-11931",
)  # a single run's own last step, where the stage ends on the average of several runs


def _k(v, _=None):
    return f"{v:g}" if v < 1000 else f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1000:g}k"


def segments(P: list[dict], chain: str, stage: str, xmax: float, have: set) -> list[tuple]:
    """([x], [key], dotted) pieces of one model's line in one stage facet."""
    ps = [rl13(P)] if (chain, stage) == ("o2-13b", "rl") else [p for p in P if (p["chain"], p["stage"]) == (chain, stage)]  # fmt: skip
    out = []
    for p in ps:
        pts = [(s, k) for s, k in zip(p["steps"], p["keys"], strict=True) if k in have and not k.endswith(NOT_DRAWN)]  # fmt: skip
        known = [(s, k) for s, k in pts if s is not None]
        if len(known) >= 2:
            out.append(([s for s, _ in known], [k for _, k in known], False))
        if pts and pts[-1][0] is None and known:  # the release: no step count
            x0 = known[-1][0]
            x1 = xmax if len(known) == 1 else x0 + AFTER[stage]
            out.append(([x0, x1], [known[-1][1], pts[-1][1]], True))
    return out


def draw(S: dict, P: list[dict], S24: dict) -> dict:
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.75, ncols=len(FACETS), width_ratios=[f[2] for f in FACETS])
    fig.get_layout_engine().set(wspace=0.0, w_pad=0.012)
    ck, drawn = S["checkpoints"], {}
    lows, highs = [], []
    for ax, (stage, xlab, _, xmax, ticks) in zip(axes, FACETS, strict=True):
        for run, _lab, col in RUNS:
            if stage == "pretrain":  # figH's panel (a), against steps
                cs = sorted((c for c in S24["checkpoints"].values() if c["run"] == run and c["primary"] and c["revision"] not in OFF_REV),
                            key=lambda c: c["step"])  # fmt: skip
                pieces = [([c["step"] for c in cs], [c["all"][M] for c in cs], False)]
            else:
                pieces = [(x, [ck[k]["all"][M] for k in keys], dotted)
                          for x, keys, dotted in segments(P, CHAIN[run], stage, xmax, set(ck) - set(S["broken"]))]  # fmt: skip
            for x, vals, dotted in pieces:
                y, lo, hi = zip(*vals, strict=True)
                ax.fill_between(x, lo, hi, color=col, alpha=0.14, lw=0, zorder=2)
                bs.series(ax, x, y, color=col, marker="o", line=True, ms=1.7, lw=0.9, ls=":" if dotted else "-")  # fmt: skip
                drawn.setdefault(stage, {}).setdefault(run, 0)
                drawn[stage][run] += len(x)
                if stage != "pretrain":
                    lows += lo
                    highs += hi
        ax.set_yscale("log")
        if stage == "pretrain":
            ax.set_xscale("log")
            ax.set_xlim(90, 2.4e6)
        elif stage == "dpo":
            ax.set_xlim(-0.45, 1.45)
            bs.categorical(ax, "x", [0, 1], ["start", "end"])
        else:
            ax.set_xlim(-0.05 * xmax, 1.05 * xmax)
        if stage != "dpo":
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(_k))
            ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(xlab)
    # y: the pretraining facet has its own axis; the later facets share one, set from what is drawn in them
    axes[0].set_ylim(1.5, 70)
    axes[0].yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
    axes[0].set_ylabel("Per 1,000 tokens")
    for ax in axes[2:]:
        ax.sharey(axes[1])
        ax.tick_params(axis="y", which="both", left=False, labelleft=False)
    axes[1].set_ylim(min(lows) / 1.06, max(highs) * 1.06)
    axes[1].yaxis.set_major_locator(FixedLocator([1.5, 2, 3, 4, 5]))
    for ax in axes:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        bs.grid(ax)
    fig.align_xlabels(axes)
    bs.legend(fig, handles=[bs.handle(c, "o", lab, ls="-", ms=2.4) for _, lab, c in RUNS], loc="outside lower center", ncol=3)  # fmt: skip
    bs.title(fig, "Non-canonical starts through training")
    print(bs.save(fig, "figF_training_stages"))
    return drawn


if __name__ == "__main__":
    S = json.loads((RES / "stats.json").read_text())
    P = json.loads((RES / "paths.json").read_text())
    print(draw(S, P, json.loads((E24_RES / "stats.json").read_text())))
    from e25_report import captions

    captions(S, P)
