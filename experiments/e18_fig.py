"""Blog figure D: natural quirk rate in closed models, model by model.

    uv run experiments/e18_stats.py && uv run experiments/e18_fig.py
        ->  figures/blog/figD_closed.{png,svg,pdf}, figures/blog/captions_d.md

Round 3 (notes/blog_figure_guide_v3.md): this is the cross-model figure, so model is the axis. One
row per closed model, grouped by provider (OpenAI ordered by version, Anthropic by size); two
panels with the same rows and the same x axis: (a) invented-string tasks, (b) all other task rows
of fig03 pooled. One marker shape; colour is the kind of measurement, which is also the provider:
token-level estimates for OpenAI (logprob tokens with reasoning off for GPT-4o mini, GPT-4.1, GPT-6
Luna, GPT-6 Sol and GPT-6.1 Terra; streamed tokens at the default reasoning effort for GPT-6 Astra
and GPT-6.2 Astra), count-based lower bounds for Claude (responses whose billed output tokens
differ from the count of the same text as input). The pale band is the range of the six open
models of E0 (final answers, thinking off, temperature 1.0), recomputed with the loader of fig03.
Values: results/e18_closed/stats.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "figs"))
import blog_c_common as c
import w_q1

from splittok import blogstyle as bs
from splittok.core import wilson_ci

STATS = json.loads((ROOT / "results/e18_closed/stats.json").read_text())
ROWS = {"Invented strings": ["Invent a letter string"], "Long prose": ["Long English prose"], "CJK / mixed script": ["CJK / mixed script"], "Code": ["Code"], "Q&A, copying": ["Ordinary Q&A", "Copy a given string"]}  # fmt: skip
INV, OTHER = "Invented strings", "Other tasks"
PANELS = {INV: [INV], OTHER: [r for r in ROWS if r != INV]}  # panel name -> task rows pooled
TOKEN, COUNT = bs.EXTRA[2], bs.EXTRA[1]
GROUPS = [  # source in stats.json, colour, legend entry, [(row label, arm)]
    ("token", TOKEN, "Token level (OpenAI)", [
        ("GPT-4o mini", "gpt-4o-mini"),
        ("GPT-4.1", "gpt-4.1"),
        ("GPT-6 Luna", "gpt-6-luna@none"),
        ("GPT-6 Sol", "gpt-6-sol@none"),
        ("GPT-6 Astra", "gpt-6-astra@stream"),
        ("GPT-6.1 Terra", "gpt-6.1-terra@none"),
        ("GPT-6.2 Astra", "gpt-6.2-astra@stream"),
    ]),
    ("anthropic", COUNT, "Count-based lower bound (Anthropic)", [
        ("Claude Haiku 5.5", "claude-haiku-5-5@nothink"),
        ("Claude Sonnet 5.5", "claude-sonnet-5-5@nothink"),
        ("Claude Opus 5.5", "claude-opus-5-5@low"),
        ("Claude Fable 5.2", "claude-fable-5-2@low"),
    ]),
]  # fmt: skip
BAND = bs.tint(bs.UNTRAINED, 0.72)


def open_range() -> dict[str, list[float]]:
    """Per task row and for the pooled other tasks, the answer quirk rate (%) of each of the six
    open models of E0."""
    ok = w_q1.load()
    out = {}
    for row, kinds in {**ROWS, OTHER: [k for r in PANELS[OTHER] for k in ROWS[r]]}.items():
        d = ok[ok.kind.isin(kinds)]
        out[row] = [100 * k / n for k, n in (w_q1.cell(d[d.model == m], False, "div_answer", True) for m in w_q1.MODELS)]  # fmt: skip
    return out


def pooled(by_row: dict, rows: list[str]) -> dict:
    k, n = sum(by_row[r]["k"] for r in rows), sum(by_row[r]["n"] for r in rows)
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "v": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi}


def main() -> None:
    ref = open_range()
    (ROOT / "results/e18_closed/open_range.json").write_text(json.dumps(ref, indent=1))
    values = {  # {model label: {task row or panel name: estimate}}
        label: {r: pooled(STATS[src][arm]["by_row"], rows) for r, rows in {**{r: [r] for r in ROWS}, **PANELS}.items()}
        for src, _, _, models in GROUPS
        for label, arm in models
    }  # fmt: skip
    bs.apply()
    fig, axes = bs.figure(bs.W2, 3.1, ncols=2, sharey=True)
    ys = c.rows(axes, [[label for label, _ in models] for *_, models in GROUPS])
    colors = [color for _, color, _, models in GROUPS for _ in models]
    for ax, letter, name in zip(axes, "ab", PANELS, strict=True):
        ax.axvspan(min(ref[name]), max(ref[name]), color=BAND, lw=0, zorder=1)
        for y, color, label in zip(ys, colors, values, strict=True):
            d = values[label][name]
            bs.series(ax, y, d["v"], d["lo"], d["hi"], color=color, marker="o", horizontal=True)
            print(f"({letter}) {label:18s} {d['k']:4d}/{d['n']:<5d} = {d['v']:5.2f}% [{d['lo']:.2f}, {d['hi']:.2f}]")  # fmt: skip
        print(f"({letter}) open models {min(ref[name]):.2f}% to {max(ref[name]):.2f}%")
        ax.set_xlim(-0.5, 12.9)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.set_xlabel("Responses with a quirk (%)")
        bs.grid(ax, "x")
        bs.panel(ax, letter, name)
    handles = [bs.handle(color, label=entry) for _, color, entry, _ in GROUPS]
    handles.append(Patch(facecolor=BAND, edgecolor="none", label="Open models (range of six)"))
    bs.legend(fig, handles, loc="outside lower center", ncol=3)
    bs.title(fig, "Natural quirk rate in closed models")
    print(bs.save(fig, "figD_closed"))
    captions(values, ref)


def captions(values: dict, ref: dict) -> None:
    def cell(s):
        return f"{s['k']}/{s['n']} = {s['v']:.2f}% [{s['lo']:.2f}, {s['hi']:.2f}]"

    cols = [INV, OTHER, *PANELS[OTHER]]
    lines = ["| Model | " + " | ".join(f"{x} (pooled, drawn)" if x == OTHER else x for x in cols) + " |", "|---|" + "---|" * len(cols)]  # fmt: skip
    for label, d in values.items():
        lines.append(f"| {label} | " + " | ".join(cell(d[r]) for r in cols) + " |")
    lines.append("| Open models, range of six (E0) | " + " | ".join(f"{min(ref[r]):.2f}% to {max(ref[r]):.2f}%" for r in cols) + " |")  # fmt: skip
    g = lambda label, row=INV: values[label][row]
    openai, claude = ([label for label, _ in models] for *_, models in GROUPS)
    small = ["GPT-6 Luna", "GPT-6 Sol", "GPT-6.1 Terra"]
    n_inv = sorted({g(m)["n"] for m in openai})
    assert len(n_inv) == 1, n_inv
    n_cl = [g(m)["n"] for m in claude]
    other_pos = [m for m in values if g(m, OTHER)["k"]]
    assert other_pos == ["GPT-4o mini", "GPT-4.1"], other_pos
    n_oa = sorted({g(m, OTHER)["n"] for m in openai})
    n_clo = sorted({g(m, OTHER)["n"] for m in claude})
    other_k = sum(g(m, OTHER)["k"] for m in other_pos)
    copy_k = sum(
        STATS["token"][a]["by_group"]["copy a string"]["k"] for a in ("gpt-4o-mini", "gpt-4.1")
    )
    text = f"""# Blog figures, group D: closed models

Paper style (`notes/blog_figure_guide_v2.md` with the round-3 rules of
`notes/blog_figure_guide_v3.md`). Figure `figD_closed`. Script: `experiments/e18_fig.py` (reads
`results/e18_closed/stats.json`, written by `experiments/e18_stats.py`); this file is written by
the script. Style: `splittok/blogstyle.py`. Nothing is written on the data: a marker is an
estimate and its capped bar a 95% Wilson interval; all markers are circles, and colour is the kind
of measurement (which is also the provider); the pale grey band is the range of the six open
models of the census (fig03).

---

## figD_closed

Title: Natural quirk rate in closed models

Legend: Token level (OpenAI) (sky-blue circle); Count-based lower bound (Anthropic) (orange circle); Open models (range of six) (pale grey band).

**Design answers**

1. Key point: closed models write quirks on the same kind of task as open models and at
   comparable or lower rates, and the two newest OpenAI flagships almost never do.
2. Chart: this is the one figure whose point is "across models", so model is the axis: one row
   per closed model, OpenAI above Anthropic, with the same measure for every row; two panels with
   the same rows and the same x axis, (a) invented strings and (b) every other kind of task
   pooled.
3. Counterproductive or unnecessary: one row per kind of task (four of the five rows were at or
   near zero for every model and are one panel now), a marker shape and a tier colour per model,
   filled against open markers, per-token rates, temperature 0, the streamed re-runs of GPT-6 Luna
   and Sol with reasoning on.
4. Beauty: two colours, one for each kind of measurement, and one marker shape; the model names
   are the row labels, so the legend has three entries; the grey band behind the markers is the
   open-model reference for the same tasks.
5. Text that can still go: none on the plot; the panel names are the task and the legend carries
   the method.

**Caption.** Share of sampled responses that contained at least one quirk, for eleven closed
models (rows) on the prompts of the open-model census (fig03): **(a)** invented-string tasks,
letter games such as spelling backwards, Pig Latin and made-up words; **(b)** all other tasks
pooled (long prose, CJK and mixed script, code, ordinary questions and copying a given string).
Bars are 95% Wilson intervals, and the pale grey band is the range of the six open models on the
same tasks (final answers, thinking off, temperature 1.0). OpenAI models (sky blue; ordered by
version) were measured from the sampled tokens themselves: for GPT-4o mini, GPT-4.1, GPT-6 Luna,
GPT-6 Sol and GPT-6.1 Terra the tokens returned with log-probabilities, reasoning off,
temperature 1.0; for GPT-6 Astra and GPT-6.2 Astra, which return no log-probabilities, the text
deltas of streamed responses at the default reasoning effort and default sampling, each delta
being one sampled token ({n_inv[0]} responses per model in (a), {n_oa[0]} to {n_oa[-1]} in (b)). Claude models
(orange; smallest to largest) return no tokens: the value is the share of responses whose billed
output tokens differed from the number of tokens the same text has when counted as input, which
proves a quirk but misses every quirk that leaves the count unchanged, so each orange marker is a
lower bound ({min(n_cl)} to {max(n_cl)} responses in (a), {n_clo[0]} to {n_clo[-1]} in (b); Fable 5.2 and Opus 5.5 at low effort, Haiku 5.5
and Sonnet 5.5 without thinking, default sampling). On invented strings GPT-4o mini wrote a quirk
in {g("GPT-4o mini")["v"]:.1f}% of answers and GPT-4.1 in {g("GPT-4.1")["v"]:.1f}%, the three smaller GPT-6 models in {min(g(m)["v"] for m in small):.1f} to
{max(g(m)["v"] for m in small):.1f}%, GPT-6.2 Astra in {g("GPT-6.2 Astra")["v"]:.1f}% ({g("GPT-6.2 Astra")["k"]} of {g("GPT-6.2 Astra")["n"]}) and GPT-6 Astra in none of {g("GPT-6 Astra")["n"]}; the
Claude lower bounds were {", ".join(f"{g(m)['v']:.1f}%" for m in claude[:-1])} and {g(claude[-1])["v"]:.1f}%; open models span {min(ref[INV]):.1f}% to
{max(ref[INV]):.1f}%. On the other tasks the only quirks were those of GPT-4o mini ({g("GPT-4o mini", OTHER)["k"]} of {g("GPT-4o mini", OTHER)["n"]}) and
GPT-4.1 ({g("GPT-4.1", OTHER)["k"]} of {g("GPT-4.1", OTHER)["n"]}), {copy_k} of the {other_k} when copying a path or a random string, where they
reproduced the segmentation the string had inside the prompt; open models span {min(ref[OTHER]):.1f}% to {max(ref[OTHER]):.1f}% there. Closed
models write quirks where open models do, and the newest flagships nearly never.

**Cut from the old figure** (round 2 of this figure): the task kinds as rows (long prose, CJK /
mixed script, code and Q&A with copying are pooled into panel (b); their separate values are in
the table below); the two panels by provider; a marker shape per model and a colour per model
tier (nine colour and shape combinations in the legend); filled against open markers for the
kind of measurement (now the colour); the pooled marker for GPT-6 Luna, Sol and 6.1 Terra (each
has its own row); the open-model band per task row (now one band per panel).

**Values.** k/n = rate [95% Wilson interval]; source `results/e18_closed/stats.json`
(`token.<arm>.by_row`, `anthropic.<arm>.by_row`); "Other tasks" sums k and n over the four task
rows to its right; the open-model range is recomputed from
`results/e0_natural_rate/responses.csv.gz` with `experiments/figs/w_q1.py` (also in
`results/e18_closed/open_range.json`).

{chr(10).join(lines)}

Arms behind the rows: GPT-4o mini `gpt-4o-mini`, GPT-4.1 `gpt-4.1` (Chat Completions logprobs,
temperature 1.0); GPT-6 Luna, GPT-6 Sol, GPT-6.1 Terra `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-terra`
at reasoning effort "none" (logprobs, temperature 1.0); GPT-6 Astra `gpt-6-astra` and GPT-6.2
Astra `gpt-6.2-astra` streamed through Chat Completions at the default effort ("medium") and
default sampling (temperature 1.0; top_p 0.98 for gpt-6-astra, 1.0 for gpt-6.2-astra, as echoed by
the Responses API). Task rows pool the task families as in fig03; the families "translate one
word", "emoji" and "unicode" are in no row.
"""
    (bs.OUT / "captions_d.md").write_text(text)
    print(bs.OUT / "captions_d.md")


if __name__ == "__main__":
    main()
