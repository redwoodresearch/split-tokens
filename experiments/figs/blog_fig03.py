"""Blog figure 3: natural quirk rate by task.

One panel. Share of sampled responses with at least one quirk (sampled ids != the tokenizer's own
segmentation of the same text), temperature 1.0, by kind of task: in the final answer with thinking
off (grey circles), and in the reasoning trace with thinking on (blue squares). Each marker pools
ALL responses of the six models (so the two small Qwens, sampled 2.5 times as often, weigh more)
with a 95% Wilson interval; the small pale points are the six models one by one.

Recomputed from `results/e0_natural_rate/responses.csv.gz` with the loader and the exclusions of
the old figure (`w_q1.py`); the pooled counts are asserted against the per-model rows of
`figures/w_q1-4_sources.md`. "Copy a given string" and "Ordinary Q&A" are merged into one row and
"Other" (three task families) is not drawn. No inference.

    uv run experiments/figs/blog_fig03.py   ->  figures/blog/fig03_natural_rate.{png,svg,pdf}
"""

from __future__ import annotations

import re

import w_q1
from blog_a_common import ROOT, bs, done, rows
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
LOOK = {
    "answer": ("Final answers", bs.UNTRAINED, "o"),
    "reasoning": ("Reasoning traces", bs.EXTRA[2], "s"),
}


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
    ok = w_q1.load()
    w_q1.check_against_summary(ok)
    old = old_counts()
    stats = {}
    for label, kinds in ROWS.items():
        d = ok[ok.kind.isin(kinds)]
        for key, (panel, thinking, col, need) in SERIES.items():
            per = [w_q1.cell(d[d.model == m], thinking, col, need) for m in w_q1.MODELS]
            k, n = sum(p[0] for p in per), sum(p[1] for p in per)
            assert (k, n) == tuple(map(sum, zip(*(old[panel, kd] for kd in kinds)))), (label, key)
            assert (k, n) == w_q1.cell(d, thinking, col, need)  # pooled = all responses together
            lo, hi = wilson_ci(k, n)
            models = [100 * a / b for a, b in per]
            stats[label, key] = {"k": k, "n": n, "v": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi, "models": models, "mean": sum(models) / len(models)}  # fmt: skip
    return stats


def main() -> None:
    stats = load()
    bs.apply()
    fig, ax = bs.figure(bs.W1, 2.5)
    rows(ax, list(ROWS), pad=0.6)
    ys, handles = range(len(ROWS)), []
    for key, (name, color, marker) in LOOK.items():
        d = [stats[label, key] for label in ROWS]
        yy = [y + DODGE[key] for y in ys]
        for y, s in zip(yy, d, strict=True):
            bs.faint(ax, [y] * len(s["models"]), s["models"], color=color, marker=marker, horizontal=True)  # fmt: skip
        handles.append(bs.series(ax, yy, [s["v"] for s in d], [s["lo"] for s in d], [s["hi"] for s in d], color=color, marker=marker, horizontal=True, label=name))  # fmt: skip
    handles.append(bs.handle(bs.tint(bs.UNTRAINED, 0.55), "o", "Single models", ms=2.6))
    ax.set_xlim(-1.5, 41.5)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Responses with a quirk (%)")
    bs.grid(ax, "x")
    bs.legend(ax, handles, loc="lower right")
    bs.title(ax, "Natural quirk rate by task")
    done(fig, "fig03_natural_rate")
    for (label, key), s in stats.items():
        per = ", ".join(f"{v:.1f}" for v in s["models"])
        print(f"{label:24s} {key:9s} {s['k']:5d}/{s['n']:5d} = {s['v']:5.2f} [{s['lo']:.2f}, {s['hi']:.2f}]  models: {per}  unweighted mean {s['mean']:.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
