"""Blog figure 3b: natural quirk rate by sampling temperature.

"In all six models" is the point, so model is the category axis and temperature is the ordered
sweep (`bs.sequence`, one marker shape, legend titled by the swept quantity). Share of sampled
responses with at least one quirk (sampled ids != the tokenizer's own segmentation of the same
text), all 39 task families pooled, 95% Wilson intervals:
  (a) in the final answer, thinking off;
  (b) in the reasoning trace, thinking on.
Drawn: temperatures 0, 0.7 and 1.0. Temperature 1.3 was run too, but there 15-54% of the smaller
models' responses derail into token soup and are removed by a heuristic filter, so its rates are
not comparable; they are in the caption file's table, not in the figure.

Recomputed from `results/e0_natural_rate/responses.csv.gz` with the exclusions of the E0 report
(responses with no strict replay and derailed responses dropped); every count is asserted against
table 1 of `results/e0_natural_rate/SUMMARY.md`. Writes the figure's section of
figures/blog/captions_a.md. No inference.

    uv run experiments/figs/blog_fig03b.py  ->  figures/blog/fig03b_natural_rate_temperature.{png,svg,pdf}
"""

from __future__ import annotations

import re

import blog_wm_common as W
import pandas as pd
from blog_a_common import RES, SHORT, bs, done, rows
from matplotlib.ticker import MultipleLocator

from splittok.core import wilson_ci

NAME = "fig03b_natural_rate_temperature"
TEMPS = (0.0, 0.7, 1.0)  # drawn
ALL_TEMPS = (0.0, 0.7, 1.0, 1.3)  # in the table
TEMP_NAME = {0.0: "0", 0.7: "0.7", 1.0: "1.0", 1.3: "1.3"}
# key -> (panel letter, panel name, thinking, column, only responses that reached an answer)
SERIES = {
    "answer": ("a", "Final answers", False, "div_answer", True),
    "reasoning": ("b", "Reasoning traces", True, "div_think", False),
}
XMAX = {"answer": (4.2, 1), "reasoning": (17.5, 5)}  # axis end and major tick step, per panel


def load() -> dict:
    """(series, model, temperature) -> k, n, share and Wilson interval in percent, plus the number
    of responses sampled and the number left out (derailed or without a strict replay)."""
    df = pd.read_csv(RES / "e0_natural_rate/responses.csv.gz", low_memory=False)
    assert len(df) == 112_320 and set(df.model) == set(SHORT)
    out = {}
    for key, (_, _, thinking, col, need) in SERIES.items():
        for m in SHORT:
            for t in ALL_TEMPS:
                d = df[(df.model == m) & (df.thinking == thinking) & (df.temperature == t)]
                ok = d[d.replayable & ~d.derailed]
                if need:
                    ok = ok[ok.has_answer]
                k, n = int(ok[col].astype(bool).sum()), len(ok)
                lo, hi = wilson_ci(k, n)
                out[key, m, t] = {"k": k, "n": n, "v": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi, "sampled": len(d), "out": int((~d.replayable | d.derailed).sum())}  # fmt: skip
    return out


def check_against_summary(stats: dict) -> None:
    """Every k / n must equal table 1 of the E0 summary (model x thinking x temperature)."""
    text = (RES / "e0_natural_rate/SUMMARY.md").read_text()
    table = text[text.index("### 1. All 39 task families") : text.index("### 2. By task group")]
    seen = 0
    for line in table.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 12 or cells[1] not in SHORT:
            continue
        m, thinking, t = cells[1], cells[2] == "on", float(cells[3])
        got = [tuple(map(int, x)) for x in re.findall(r"\((\d+)/(\d+)\)", cells[8] + cells[9])]
        mine = [(stats["answer", m, t]["k"], stats["answer", m, t]["n"])] if not thinking else []
        if thinking:  # the summary's thinking-on answer column is not drawn; check the trace
            mine, got = [(stats["reasoning", m, t]["k"], stats["reasoning", m, t]["n"])], got[1:]
        assert got == mine, (m, thinking, t, got, mine)
        seen += 1
    assert seen == 2 * len(SHORT) * len(ALL_TEMPS), seen


def main() -> None:
    stats = load()
    check_against_summary(stats)
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.75, ncols=2, sharey=True)
    colors = dict(zip(reversed(TEMPS), bs.sequence(len(TEMPS)), strict=True))  # 1.0 is the darkest
    for ax, (key, (letter, name, *_)) in zip(axes, SERIES.items(), strict=True):
        rows(ax, list(SHORT.values()), pad=0.6)
        for t, dy in zip(TEMPS, W.dodge(len(TEMPS), 0.5), strict=True):
            d = [stats[key, m, t] for m in SHORT]
            yy = [y + dy for y in range(len(SHORT))]
            bs.series(ax, yy, [s["v"] for s in d], [s["lo"] for s in d], [s["hi"] for s in d], color=colors[t], marker="o", horizontal=True, label=TEMP_NAME[t])  # fmt: skip
        end, step = XMAX[key]
        assert max(stats[key, m, t]["hi"] for m in SHORT for t in TEMPS) < end
        ax.set_xlim(-0.04 * end, end)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.set_xlabel("Responses with a quirk (%)")
        bs.grid(ax, "x")
        bs.panel(ax, letter, name)
    bs.legend(fig, loc="outside lower center", ncol=len(TEMPS), title="Sampling temperature")
    bs.title(fig, "Natural quirk rate by sampling temperature")
    done(fig, NAME)
    W.caption("captions_a.md", NAME, caption_md(stats), True)
    for (key, m, t), s in stats.items():
        print(f"{key:9s} {SHORT[m]:14s} T={t:g}  {s['k']:4d}/{s['n']:5d} = {s['v']:5.2f} [{s['lo']:.2f}, {s['hi']:.2f}]  left out {s['out']}/{s['sampled']}{'' if t in TEMPS else '  (not drawn)'}")  # fmt: skip


def caption_md(stats: dict) -> str:
    """The figure's section of captions_a.md, every number taken from what is drawn."""
    pct = lambda key, m, t: f"{stats[key, m, t]['v']:.1f}%"
    walk = lambda key, m: ", ".join(pct(key, m, t) for t in TEMPS[:-1]) + f" and {pct(key, m, 1.0)}"
    q38, q36, glm = "Qwen3.8-27B", "Qwen3.6-35B-A3B", "GLM-5.3"
    zero = [stats["answer", m, 0.0]["v"] for m in SHORT]
    lost = {m: [100 * stats[k, m, 1.3]["out"] / stats[k, m, 1.3]["sampled"] for k in SERIES] for m in SHORT}  # fmt: skip
    small, large = [q38, q36, glm], [m for m in SHORT if m not in (q38, q36, glm)]
    n0 = {stats[k, m, 0.0]["sampled"] for k in SERIES for m in SHORT}
    n_main = {stats[k, m, t]["sampled"] for k in SERIES for m in (q38, q36) for t in TEMPS[1:]}
    n_rest = {stats[k, m, t]["sampled"] for k in SERIES for m in SHORT if m not in (q38, q36) for t in TEMPS[1:]}  # fmt: skip
    assert len(n0) == len(n_main) == len(n_rest) == 1
    title = "Natural quirk rate by sampling temperature"
    legend = "Sampling temperature: 0, 0.7, 1.0 (one colour each, dark = 1.0; circles). Panels “(a) Final answers” and “(b) Reasoning traces”; the six models are the rows."
    design = [
        "Key point: quirks are there at temperature 0 in every model; a higher temperature adds some, mostly in the reasoning traces of the smaller models.",
        "Form: “in all six models” is the point, so model is the category axis; temperature is the ordered sweep (three colours of one sequence). Two panels with the same rows, each with its own x range.",
        "Cut: temperature 1.3 (unreliable, see below), final answers written with thinking on, rates per token.",
        "Look: one marker shape; colour alone tells the temperatures apart; the legend names the swept quantity.",
        "Text: six model names, one axis label, two panel names, three legend entries.",
    ]
    caption = (
        "Share of sampled responses that contained at least one quirk, by sampling temperature (colour), for six untrained models, "
        "all 39 task families pooled (a mix built to provoke quirks, so the level is not that of ordinary use); bars are 95% Wilson "
        "intervals, which treat responses to the same prompt as independent and are therefore somewhat too narrow. **(a)** In the "
        "final answer, with thinking off. **(b)** In the reasoning trace, with thinking on. Each estimate rests on "
        f"{n0.pop():,} responses at temperature 0 (one per prompt) and on {n_main.pop():,} (the two smaller Qwen models) or "
        f"{n_rest.pop():,} (the others) at 0.7 and 1.0. Quirks were present at temperature 0 in every model "
        f"({min(zero):.1f}% to {max(zero):.1f}% of final answers). From temperature 0 to 0.7 to 1.0 the share of final answers rose for "
        f"Qwen3.8-27B ({walk('answer', q38)}) and showed no clear change for the other five (overlapping intervals); the share of "
        f"reasoning traces rose for Qwen3.8-27B ({walk('reasoning', q38)}), Qwen3.6-35B ({walk('reasoning', q36)}) and GLM-5.3 "
        f"({walk('reasoning', glm)}), and not clearly for the three larger models."
    )
    cut = (
        "New figure, nothing cut from an older one. Not drawn: temperature 1.3 (no top-p). There "
        + "; ".join(
            f"{lost[m][0]:.0f}% (thinking off) and {lost[m][1]:.0f}% (thinking on) of the responses of {SHORT[m]}"
            for m in small
        )
        + " derailed into token soup or had no strict replay and were removed by a heuristic filter, so the rate among the remaining "
        f"responses is not comparable with the lower temperatures. The three larger models lost at most {max(max(lost[m]) for m in large):.0f}%; "
        "their reasoning traces at 1.3 against 1.0: "
        + ", ".join(
            f"{SHORT[m]} {stats['reasoning', m, 1.3]['v']:.1f}% against {stats['reasoning', m, 1.0]['v']:.1f}%"
            for m in large
        )
        + " (all four temperatures are in the table below). Also not drawn: the final answers written with thinking on (table 1 of "
        "`results/e0_natural_rate/SUMMARY.md`); rates per 10,000 tokens (same table); the split by kind of task (fig03)."
    )
    head = ["model", "panel", "temperature", "responses with a quirk, %", "k / n", "sampled", "left out (derailed or no strict replay)", "drawn"]  # fmt: skip
    body = [
        [SHORT[m], f"({SERIES[key][0]}) {SERIES[key][1].lower()}", TEMP_NAME[t], f"{s['v']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]", f"{s['k']} / {s['n']}", s["sampled"], s["out"], "yes" if t in TEMPS else "no"]
        for key in SERIES
        for m in SHORT
        for t in ALL_TEMPS
        for s in [stats[key, m, t]]
    ]  # fmt: skip
    values = (
        "recomputed from `e0_natural_rate/responses.csv.gz` (replayable, not derailed; final answers over responses that reached an "
        "answer); k / n = responses with a quirk / responses, 95% Wilson interval. The script asserts every k / n against table 1 of "
        "`e0_natural_rate/SUMMARY.md`. Thinking off for (a), thinking on for (b).\n\n"
        + W.table(head, body)
    )
    return W.section(NAME, "experiments/figs/blog_fig03b.py", "W2", title, legend, design, caption, cut, values)  # fmt: skip


if __name__ == "__main__":
    main()
