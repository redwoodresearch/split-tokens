"""Blog figure D: natural quirk rate in closed models, by kind of task.

    uv run experiments/e18_stats.py && uv run experiments/e18_fig.py
        ->  figures/blog/figD_closed.{png,svg,pdf}, figures/blog/captions_d.md

Two panels with the rows of fig03. (a) OpenAI models, token-level estimates (filled markers):
logprob tokens with reasoning off for GPT-4o mini, GPT-4.1 and the three smaller GPT-6 models
(pooled; they are within 0.3 points of each other), streamed tokens at the default reasoning effort
for GPT-6 Astra and GPT-6.2 Astra. (b) Claude models, count-based lower bounds (open markers):
responses whose billed output tokens differ from the count of the same text as input. The pale
band in both panels is the range of the six open models of E0 (final answers, thinking off,
temperature 1.0), recomputed with the loader of fig03. Values: results/e18_closed/stats.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "figs"))
import w_q1

from splittok import blogstyle as bs
from splittok.core import wilson_ci

STATS = json.loads((ROOT / "results/e18_closed/stats.json").read_text())
ROWS = {"Invented strings": ["Invent a letter string"], "Long prose": ["Long English prose"], "CJK / mixed script": ["CJK / mixed script"], "Code": ["Code"], "Q&A, copying": ["Ordinary Q&A", "Copy a given string"]}  # fmt: skip
SMALL6 = ["gpt-6-luna@none", "gpt-6-sol@none", "gpt-6.1-terra@none"]
ORANGE, SKY, PURPLE = bs.EXTRA[1], bs.EXTRA[2], bs.EXTRA[0]
OPENAI = [  # label, arms pooled, colour, marker
    ("GPT-4o mini", ["gpt-4o-mini"], ORANGE, "o"),
    ("GPT-4.1", ["gpt-4.1"], ORANGE, "s"),
    ("GPT-6 Luna, Sol, 6.1 Terra", SMALL6, SKY, "^"),
    ("GPT-6 Astra", ["gpt-6-astra@stream"], PURPLE, "D"),
    ("GPT-6.2 Astra", ["gpt-6.2-astra@stream"], PURPLE, "v"),
]
CLAUDE = [
    ("Claude Haiku 5.5", ["claude-haiku-5-5@nothink"], ORANGE, "o"),
    ("Claude Sonnet 5.5", ["claude-sonnet-5-5@nothink"], SKY, "s"),
    ("Claude Opus 5.5", ["claude-opus-5-5@low"], PURPLE, "^"),
    ("Claude Fable 5.2", ["claude-fable-5-2@low"], PURPLE, "D"),
]
BAND = bs.tint(bs.UNTRAINED, 0.72)


def open_range() -> dict[str, list[float]]:
    """Per row, the answer quirk rate (%) of each of the six open models of E0."""
    ok = w_q1.load()
    out = {}
    for row, kinds in ROWS.items():
        d = ok[ok.kind.isin(kinds)]
        out[row] = [100 * k / n for k, n in (w_q1.cell(d[d.model == m], False, "div_answer", True) for m in w_q1.MODELS)]  # fmt: skip
    return out


def pooled(src: dict, arms: list[str], row: str) -> dict:
    k = sum(src[a]["by_row"][row]["k"] for a in arms)
    n = sum(src[a]["by_row"][row]["n"] for a in arms)
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "v": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi, "single": [src[a]["by_row"][row]["pct"] for a in arms] if len(arms) > 1 else []}  # fmt: skip


def draw(ax, series, src, hollow, ref):
    ys = list(range(len(ROWS)))
    for y, row in zip(ys, ROWS, strict=True):
        ax.fill_betweenx([y - 0.42, y + 0.42], min(ref[row]), max(ref[row]), color=BAND, lw=0, zorder=1)  # fmt: skip
    handles, values = [], {}
    span = 0.62
    for i, (label, arms, color, marker) in enumerate(series):
        off = -span / 2 + span * i / (len(series) - 1)
        d = [pooled(src, arms, row) for row in ROWS]
        handles.append(bs.series(ax, [y + off for y in ys], [s["v"] for s in d], [s["lo"] for s in d], [s["hi"] for s in d], color=color, marker=marker, hollow=hollow, horizontal=True, label=label, ms=4.2 if color == PURPLE else None))  # fmt: skip
        values[label] = dict(zip(ROWS, d, strict=True))
    bs.categorical(ax, "y", ys, list(ROWS))
    ax.set_ylim(len(ROWS) - 1 + 0.6, -0.6)
    ax.set_xlim(-0.5, 12.9)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel("Responses with a quirk (%)")
    bs.grid(ax, "x")
    return handles, values


def main() -> None:
    ref = open_range()
    (ROOT / "results/e18_closed/open_range.json").write_text(json.dumps(ref, indent=1))
    bs.apply()
    fig, (a, b) = bs.figure(bs.W2, 3.7, ncols=2, sharey=True)
    band = Patch(facecolor=BAND, edgecolor="none", label="Open models (range of six)")
    ha, va = draw(a, OPENAI, STATS["token"], False, ref)
    hb, vb = draw(b, CLAUDE, STATS["anthropic"], True, ref)
    bs.panel(a, "a", "OpenAI, token level")
    bs.panel(b, "b", "Anthropic, count-based")
    bs.legend(fig, [*ha, *hb, band], loc="outside lower center", ncol=2)
    bs.title(fig, "Natural quirk rate in closed models")
    print(bs.save(fig, "figD_closed"))
    captions(va, vb, ref)


def captions(va: dict, vb: dict, ref: dict) -> None:
    t = STATS["token"]

    def cell(s):
        return f"{s['k']}/{s['n']} = {s['v']:.2f}% [{s['lo']:.2f}, {s['hi']:.2f}]"

    lines = ["| Series | " + " | ".join(ROWS) + " |", "|---|" + "---|" * len(ROWS)]
    for label, d in {**va, **vb}.items():
        lines.append(f"| {label} | " + " | ".join(cell(d[r]) for r in ROWS) + " |")
    for arm in SMALL6:
        lines.append(f"| single model: {t[arm]['model']} | " + " | ".join(f"{t[arm]['by_row'][r]['k']}/{t[arm]['by_row'][r]['n']} = {t[arm]['by_row'][r]['pct']:.2f}%" for r in ROWS) + " |")  # fmt: skip
    lines.append("| Open models, range of six (E0) | " + " | ".join(f"{min(ref[r]):.2f}% to {max(ref[r]):.2f}%" for r in ROWS) + " |")  # fmt: skip
    inv = "Invented strings"
    g = lambda label, src=va: src[label][inv]
    text = f"""# Blog figures, group D: closed models

Paper style (`notes/blog_figure_guide_v2.md`). Figure `figD_closed`. Script:
`experiments/e18_fig.py` (reads `results/e18_closed/stats.json`, written by
`experiments/e18_stats.py`); this file is written by the script. Style: `splittok/blogstyle.py`
(version 2). Nothing is written on the data: a marker is an estimate and its capped bar a 95%
Wilson interval; filled markers are token-level estimates and open markers count-based lower
bounds; the pale grey band
is the range of the six open models of the census (fig03).

---

## figD_closed

Title: Natural quirk rate in closed models

Legend: GPT-4o mini (orange circle); GPT-4.1 (orange square); GPT-6 Luna, Sol, 6.1 Terra (blue triangle); GPT-6 Astra (purple diamond); GPT-6.2 Astra (purple inverted triangle); Claude Haiku 5.5 (open orange circle); Claude Sonnet 5.5 (open blue square); Claude Opus 5.5 (open purple triangle); Claude Fable 5.2 (open purple diamond); Open models (range of six) (pale grey band).

**Design answers**

1. Key point: closed models write quirks on the same kind of task as open models and at
   comparable or lower rates, and the two newest OpenAI flagships almost never do.
2. Chart: the rows of fig03 (kind of task), one marker per model with its interval, two panels by
   provider because the two providers allow different measurements (tokens against counts).
3. Counterproductive or unnecessary: the nine task groups of the census (five rows are enough;
   the other three groups are in the tables), per-token rates, temperature 0, the streamed
   re-runs of GPT-6 Luna and Sol with reasoning on, model names on the data.
4. Beauty: colour is the tier of the model in both panels (orange small or older, blue middle,
   purple flagship); filled against open is the kind of measurement; the grey band behind the
   markers is the open-model reference, identical in both panels.
5. Text that can still go: none on the plot; the two panel names carry the method.

**Caption.** Share of sampled responses that contained at least one quirk, by kind of task, for
closed models on the prompts of the open-model census (fig03); bars are 95% Wilson intervals and
the pale grey band is the range of the six open models there (final answers, thinking off,
temperature 1.0). **(a)** OpenAI models, measured from the sampled tokens themselves (filled
markers): for GPT-4o mini, GPT-4.1 and the three smaller GPT-6 models (pooled into one marker;
singly 2.0, 2.1 and 2.3% on invented strings) the tokens returned with log-probabilities, reasoning off, temperature 1.0
({g("GPT-4o mini")["n"]} to {g("GPT-6 Luna, Sol, 6.1 Terra")["n"]:,} responses on invented strings); for GPT-6 Astra and
GPT-6.2 Astra, which return no log-probabilities, the text deltas of streamed responses at the
default reasoning effort and default sampling, each delta being one sampled token
({g("GPT-6 Astra")["n"]} responses each on invented strings). **(b)** Claude models, where no tokens are returned:
the share of responses whose billed output tokens differed from the number of tokens the same
text has when counted as input, which proves a quirk but misses every quirk that leaves the count
unchanged, so each open marker is a lower bound ({g("Claude Fable 5.2", vb)["n"]} to {g("Claude Haiku 5.5", vb)["n"]} responses on invented
strings; Fable 5.2 and Opus 5.5 at low effort, Haiku 5.5 and Sonnet 5.5 without thinking, default
sampling). "Invented strings" are letter games such as spelling backwards, Pig Latin and made-up
words. On invented strings GPT-4o mini wrote a quirk in {g("GPT-4o mini")["v"]:.1f}% of answers and GPT-4.1 in
{g("GPT-4.1")["v"]:.1f}%, the three smaller GPT-6 models in {g("GPT-6 Luna, Sol, 6.1 Terra")["v"]:.1f}%, GPT-6.2 Astra in {g("GPT-6.2 Astra")["v"]:.1f}% ({g("GPT-6.2 Astra")["k"]} of
{g("GPT-6.2 Astra")["n"]}) and GPT-6 Astra in none of {g("GPT-6 Astra")["n"]}; the Claude lower bounds were {g("Claude Haiku 5.5", vb)["v"]:.1f}%, {g("Claude Sonnet 5.5", vb)["v"]:.1f}%, {g("Claude Opus 5.5", vb)["v"]:.1f}%
and {g("Claude Fable 5.2", vb)["v"]:.1f}%; open models span {min(ref[inv]):.1f}% to {max(ref[inv]):.1f}%. Outside invented strings the only quirks
were those of GPT-4.1 and GPT-4o mini when copying a path or a random string, where they
reproduced the segmentation the string had inside the prompt: closed models write quirks where
open models do, and the newest flagships nearly never.

**Cut from the old figure** new figure.

**Values.** k/n = rate [95% Wilson interval]; source `results/e18_closed/stats.json`
(`token.<arm>.by_row`, `anthropic.<arm>.by_row`); the open-model range is recomputed from
`results/e0_natural_rate/responses.csv.gz` with `experiments/figs/w_q1.py`.

{chr(10).join(lines)}

Arms behind the series: GPT-4o mini `gpt-4o-mini`, GPT-4.1 `gpt-4.1` (Chat Completions logprobs,
temperature 1.0); GPT-6 Luna, Sol, 6.1 Terra `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-terra` at
reasoning effort "none" (logprobs, temperature 1.0); GPT-6 Astra `gpt-6-astra` and GPT-6.2 Astra
`gpt-6.2-astra` streamed through Chat Completions at the default effort ("medium") and default
sampling (temperature 1.0; top_p 0.98 for gpt-6-astra, 1.0 for gpt-6.2-astra, as echoed by the
Responses API). Rows pool the task families as in fig03; the families "translate one word",
"emoji" and "unicode" are in no row.
"""
    (bs.OUT / "captions_d.md").write_text(text)
    print(bs.OUT / "captions_d.md")


if __name__ == "__main__":
    main()
