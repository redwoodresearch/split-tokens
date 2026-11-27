"""Blog figure 3: natural quirk rate by task and by model.

Two panels with one x axis. Share of sampled responses with at least one quirk (sampled ids != the
tokenizer's own segmentation of the same text), temperature 1.0: in the final answer with thinking
off (grey) and in the reasoning trace with thinking on (blue); colour is the only encoding, one
marker shape, 95% Wilson intervals.
  (a) Qwen3.6-35B-A3B alone, by kind of task (figure rules round 3: one model per figure);
  (b) the six models as the category axis, one measure each: the rate on invented strings.

Recomputed from `results/e0_natural_rate/responses.csv.gz` with the loader and the exclusions of
the old figure (`w_q1.py`); the counts summed over the six models are asserted against the per-model
rows of `figures/w_q1-4_sources.md`. "Copy a given string" and "Ordinary Q&A" are merged into one
row and "Other" (three task families) is not drawn. No inference.

    uv run experiments/figs/blog_fig03.py   ->  figures/blog/fig03_natural_rate.{png,svg,pdf}
"""

from __future__ import annotations

import re

import w_q1
from blog_a_common import Q36, ROOT, SHORT, bs, done, rows
from matplotlib.ticker import MultipleLocator

from splittok.core import wilson_ci

ROWS = {  # row label -> kinds of the old figure that it pools
    "Invented strings": ["Invent a letter string"],
    "Long prose": ["Long English prose"],
    "CJK / mixed script": ["CJK / mixed script"],
    "Code": ["Code"],
    "Q&A, copying": ["Ordinary Q&A", "Copy a given string"],
}
SERIES = {  # key -> (panel name in the old sources table, thinking, column, needs an answer)
    "answer": ("a  Final answers, thinking off", False, "div_answer", True),
    "reasoning": ("b  Reasoning traces, thinking on", True, "div_think", False),
}
DODGE = {"answer": -0.17, "reasoning": 0.17}  # the two estimates of a row, above and below its line
# thinking off is the plain untrained model (grey); thinking on is a second condition (EXTRA blue)
LOOK = {"answer": ("Final answers", bs.UNTRAINED), "reasoning": ("Reasoning traces", bs.EXTRA[2])}
BY_MODEL = "Invented strings"  # the one measure of panel (b)


def est(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "v": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi}


def old_counts() -> dict[tuple[str, str], tuple[int, int]]:
    """(panel, kind) -> (k, n) summed over the six model rows of the old figure's sources table."""
    out: dict = {}
    text = (ROOT / "figures/w_q1-4_sources.md").read_text()
    q1 = text[text.index("<!-- BEGIN q1 -->") : text.index("<!-- END q1 -->")]
    for panel, kind, k, n in re.findall(
        r"^\| (.+?) \| (.+?) \|.*?\| (\d+)/(\d+) \|", q1, re.MULTILINE
    ):
        a, b = out.get((panel, kind), (0, 0))
        out[panel, kind] = (a + int(k), b + int(n))
    return out


def load() -> dict:
    """(task, series, model) -> estimate, for every task and each of the six models."""
    ok = w_q1.load()
    w_q1.check_against_summary(ok)
    old = old_counts()
    stats = {}
    for label, kinds in ROWS.items():
        d = ok[ok.kind.isin(kinds)]
        for key, (panel, thinking, col, need) in SERIES.items():
            per = {m: w_q1.cell(d[d.model == m], thinking, col, need) for m in w_q1.MODELS}
            pooled = tuple(map(sum, zip(*per.values(), strict=True)))
            assert pooled == tuple(map(sum, zip(*(old[panel, kd] for kd in kinds)))), (label, key)
            for m, (k, n) in per.items():
                stats[label, key, m] = est(k, n)
    return stats


def draw(ax, stats, cells) -> None:
    """cells: one (task, model) per row."""
    for key, (name, color) in LOOK.items():
        d = [stats[t, key, m] for t, m in cells]
        yy = [y + DODGE[key] for y in range(len(cells))]
        bs.series(ax, yy, [s["v"] for s in d], [s["lo"] for s in d], [s["hi"] for s in d], color=color, marker="o", horizontal=True, label=name)  # fmt: skip
    ax.set_xlim(-1.5, 43)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Responses with a quirk (%)")
    bs.grid(ax, "x")


def main() -> None:
    stats = load()
    bs.apply()
    fig, (ax, bx) = bs.figure(bs.W2, 2.55, ncols=2)
    rows(ax, list(ROWS), pad=0.6)
    draw(ax, stats, [(t, Q36) for t in ROWS])
    bs.panel(ax, "a", f"{SHORT[Q36]}, by task")
    rows(bx, [SHORT[m] for m in w_q1.MODELS], pad=0.6)
    draw(bx, stats, [(BY_MODEL, m) for m in w_q1.MODELS])
    bs.panel(bx, "b", f"{BY_MODEL}, by model")
    bs.legend(fig, loc="outside lower center", ncol=2)
    bs.title(fig, "Natural quirk rate by task and model")
    done(fig, "fig03_natural_rate")
    for (label, key, m), s in stats.items():
        drawn = "drawn (a)" * (m == Q36) + " drawn (b)" * (label == BY_MODEL)
        print(f"{label:20s} {key:9s} {SHORT[m]:14s} {s['k']:5d}/{s['n']:5d} = {s['v']:5.2f} [{s['lo']:.2f}, {s['hi']:.2f}]  {drawn}")  # fmt: skip


if __name__ == "__main__":
    main()
