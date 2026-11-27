"""Blog fig09: replay detection after mark training, by training size and conversation length.

Replaces the old fig09_mark (E3, three exchanges, one seed) and figE1_mark_scaling. Every number
is from E19 (results/e19_scaling/stats.json, written by experiments/e19_stats.py): mark LoRAs of
Qwen3.6-35B-A3B trained on 10 to 3,000 conversations, three training seeds per size, each writing
48-exchange conversations at temperature 1.0.

Panel (a): live-vs-replay balanced accuracy (x 100) against the number of training conversations,
one line per conversation length (exchanges before the question). Panel (b): share of all 48
replies of those conversations that carry a non-canonical token, one dark grey line. A point is
the mean over the three seeds and its bar runs from the lowest to the highest seed. In (a) the
lines are shifted sideways by a few percent so the bars can be told apart.

    uv run experiments/figs/blog_fig09.py   -> figures/blog/fig09_mark.{png,svg,pdf}
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import matplotlib

matplotlib.use("Agg")
import numpy as np
from e19_lib import RES, SEEDS
from matplotlib.ticker import FuncFormatter, NullLocator

from splittok import blogstyle as bs

NAME = "fig09_mark"
SIZES = (10, 30, 100, 300, 1000, 3000)
KS = (3, 6, 12, 24, 48)
DRAWN = (3, 12, 48)  # lines in panel (a); 6 and 24 are in the values table
BIN = {3: "1-3", 6: "1-6", 12: "1-12", 24: "1-24", 48: "all"}  # the replies before the question
WRITE = "any_noncanonical"
NEUTRAL = "#333333"  # panel (b): one line, not a conversation length


def load():
    S = json.loads((RES / "stats.json").read_text())
    SD, C, W = S["seeds"], S["cells"], S["write"]
    assert all(len(SD["by_size"][f"{n}|3|acc"]["arms"]) == 3 for n in SIZES), "three seeds per size"
    read = {(n, k): SD["by_size"][f"{n}|{k}|acc"] for n in SIZES for k in KS}
    write = {(n, k): SD["write"][f"{n}|{BIN[k]}|{WRITE}"] for n in SIZES for k in KS}
    site = {(n, k): SD["write"][f"{n}|{BIN[k]}|mark_at_site"] for n in SIZES for k in KS}
    tokens = {k: float(np.mean([C[f"{a}|t1.0"][str(k)]["tokens"]["mean"] for n in SIZES for a in SEEDS[n]])) for k in KS}  # fmt: skip
    base = {"acc": [C["base|t1.0"][str(k)]["acc"][0] for k in KS], "write": W["base|t1.0"]["bins"]["all"][WRITE]}  # fmt: skip
    assert all(v == 50.0 for v in base["acc"])  # the untrained model is exactly at chance
    return S, read, write, site, tokens, base


def tok_label(v):
    return f"{round(v, -1 if v < 1000 else -2):,.0f}"


def main():
    bs.apply()
    _, read, write, site, tokens, base = load()
    fig, (ax, bx) = bs.figure(bs.W2, 2.7, ncols=2)
    cols = bs.sequence(len(DRAWN), hi=0.8)
    for j, k in enumerate(DRAWN):
        r = [read[n, k] for n in SIZES]
        ax.fill_between(SIZES, [e["range"][0] for e in r], [e["range"][1] for e in r], color=cols[j], alpha=0.16, lw=0, zorder=2 + j / 10)  # fmt: skip
        bs.series(ax, SIZES, [float(np.mean([p[0] for p in e["per_seed"]])) for e in r], color=cols[j], marker="o", line=True, lw=1.3, ms=3.4,
                  label=f"{k} ({tok_label(tokens[k])})", zorder=3 + j / 10)  # fmt: skip
    w = [write[n, 48] for n in SIZES]  # all 48 replies of the conversation
    bx.fill_between(SIZES, [e["range"][0] for e in w], [e["range"][1] for e in w], color=NEUTRAL, alpha=0.16, lw=0, zorder=2)  # fmt: skip
    bs.series(bx, SIZES, [e["mean"] for e in w], color=NEUTRAL, marker="o", line=True, lw=1.3, ms=3.4)  # fmt: skip
    bs.chance(ax, 50)
    lowest = min(read[n, k]["range"][0] for n in SIZES for k in DRAWN)
    for p, ylabel in ((ax, "Accuracy (%)"), (bx, "Replies with the mark (%)")):
        p.set_xscale("log")
        p.set_xlim(7.5, 4000)
        p.set_xticks(SIZES)
        p.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        p.xaxis.set_minor_locator(NullLocator())
        p.set_xlabel("Training conversations")
        p.set_ylabel(ylabel)
    if lowest >= 52:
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
    bs.legend(
        fig,
        ax.get_legend_handles_labels()[0],
        loc="outside lower center",
        ncol=3,
        title="Exchanges before the question (context tokens)",
    )
    bs.title(fig, "Replay detection after mark training")
    print(bs.save(fig, NAME))

    print(values_md(read, write, site, tokens, base))


def values_md(read, write, site, tokens, base) -> str:
    """The plotted numbers as two markdown tables (pasted into figures/blog/captions_b.md)."""
    f = lambda v: f"{v:.1f}"
    head = "| training conversations | " + " | ".join(f"{k} exchanges ({tok_label(tokens[k])} tokens)" for k in KS) + " |\n|" + "---|" * (len(KS) + 1)  # fmt: skip
    out = ["Panel (a), accuracy: mean over seeds [lowest seed, highest seed] (seed 0 / 1 / 2):\n", head]  # fmt: skip
    for n in SIZES:
        cells = []
        for k in KS:
            e = read[n, k]
            ps = [p[0] for p in e["per_seed"]]
            cells.append(
                f"{f(np.mean(ps))} [{f(min(ps))}, {f(max(ps))}] ({' / '.join(map(f, ps))})"
            )
        out.append(f"| {n:,} | " + " | ".join(cells) + " |")
    out += ["", "Panel (b) draws the last column only (all 48 replies). Replies before the question with a non-canonical token (%): mean over seeds [lowest, highest] (seed 0 / 1 / 2); the columns for 3 to 24 exchanges are not drawn; not drawn, after the semicolon: mean share with the mark exactly at its site:\n", head]  # fmt: skip
    for n in SIZES:
        cells = []
        for k in KS:
            e, s = write[n, k], site[n, k]
            cells.append(f"{f(e['mean'])} [{f(e['range'][0])}, {f(e['range'][1])}] ({' / '.join(map(f, e['per_seed']))}); {f(s['mean'])}")  # fmt: skip
        out.append(f"| {n:,} | " + " | ".join(cells) + " |")
    w = base["write"]
    out += ["", f"Untrained model (dashed lines): accuracy 50.0 at every length (220 conversations); replies with a non-canonical token {w['pct']:.1f}% ({w['k']} of {w['n']:,})."]  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    main()
