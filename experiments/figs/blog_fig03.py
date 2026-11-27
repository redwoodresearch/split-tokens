"""Blog figure 3: where natural quirks occur.

One panel. Share of sampled responses with at least one quirk (sampled ids != the tokenizer's own
segmentation of the same text), temperature 1.0, by kind of task: in the final answer with thinking
off (grey), and in the reasoning trace with thinking on (ink). Each large marker pools ALL responses
of the six models (so the two small Qwens, sampled 2.5 times as often, weigh more) with a 95% Wilson
interval; the small dots, in a tint of the same shade, are the six models one by one.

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

from splittok.core import wilson_ci

ROWS = {  # row label -> kinds of the old figure that it pools
    "invent a letter string": ["Invent a letter string"],
    "long prose": ["Long English prose"],
    "CJK or mixed script": ["CJK / mixed script"],
    "code": ["Code"],
    "ordinary Q&A, copying": ["Ordinary Q&A", "Copy a given string"],
}
SERIES = {  # key -> (panel name in the old sources table, thinking, column, needs an answer)
    "answer": ("a  Final answers, thinking off", False, "div_answer", True),
    "reasoning": ("b  Reasoning traces, thinking on", True, "div_think", False),
}
DODGE = {"answer": -0.17, "reasoning": 0.17}  # the two estimates of a row, above and below its line
SHADE = {"answer": bs.UNTRAINED, "reasoning": bs.INK}  # two filled shades, never hollow here
DOTS = {"answer": bs.tint(bs.UNTRAINED, 0.4), "reasoning": bs.tint(bs.INK, 0.58)}  # single models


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
    fig, ax = bs.figure(height=3.15)
    rows(ax, list(ROWS), pad=0.55)
    for y, label in enumerate(ROWS):
        for key, dy in DODGE.items():
            s = stats[label, key]
            ax.plot(s["models"], [y + dy] * 6, "o", ms=4.0, color=DOTS[key], mec="none", zorder=2, clip_on=False)  # fmt: skip
            bs.point(ax, y + dy, s["v"], s["lo"], s["hi"], color=SHADE[key], horizontal=True, clip_on=False)  # fmt: skip
    ax.set_xlim(-1.2, 41.5)
    ax.set_xticks(range(0, 41, 10))
    ax.set_xlabel("responses with a quirk (%)")
    # the two series are named once, at the pooled markers of the first row, with their values
    top, last = next(iter(ROWS)), len(ROWS) - 1
    a, r = stats[top, "answer"], stats[top, "reasoning"]
    bs.value(ax, a["v"], DODGE["answer"], f"{a['v']:.1f}", dy=7)
    bs.label(ax, a["v"], DODGE["answer"], "final answers", dx=13, dy=7, va="bottom")
    bs.value(ax, r["v"], DODGE["reasoning"], f"{r['v']:.1f}", dy=-8, va="top")
    bs.label(ax, r["v"], DODGE["reasoning"], "reasoning traces", dx=15, dy=-8, va="top")
    z = stats[list(ROWS)[last], "answer"]
    bs.value(ax, z["v"], last + DODGE["answer"], f"{z['v']:.2f}", dx=9, dy=0, ha="left", va="center")  # fmt: skip
    bs.title(fig, "Quirks come with made-up strings and long outputs, mostly in reasoning")
    done(fig, "fig03_natural_rate")
    for (label, key), s in stats.items():
        per = ", ".join(f"{v:.1f}" for v in s["models"])
        print(f"{label:24s} {key:9s} {s['k']:5d}/{s['n']:5d} = {s['v']:5.2f} [{s['lo']:.2f}, {s['hi']:.2f}]  models: {per}  unweighted mean {s['mean']:.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
