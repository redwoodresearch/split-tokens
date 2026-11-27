# Blog figures, group D: closed models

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
being one sampled token (960 responses per model in (a), 983 to 984 in (b)). Claude models
(orange; smallest to largest) return no tokens: the value is the share of responses whose billed
output tokens differed from the number of tokens the same text has when counted as input, which
proves a quirk but misses every quirk that leaves the count unchanged, so each orange marker is a
lower bound (934 to 960 responses in (a), 912 to 984 in (b); Fable 5.2 and Opus 5.5 at low effort, Haiku 5.5
and Sonnet 5.5 without thinking, default sampling). On invented strings GPT-4o mini wrote a quirk
in 9.9% of answers and GPT-4.1 in 6.4%, the three smaller GPT-6 models in 2.0 to
2.3%, GPT-6.2 Astra in 0.2% (2 of 960) and GPT-6 Astra in none of 960; the
Claude lower bounds were 0.5%, 2.2%, 0.3% and 0.1%; open models span 1.9% to
8.5%. On the other tasks the only quirks were those of GPT-4o mini (14 of 984) and
GPT-4.1 (12 of 984), 23 of the 26 when copying a path or a random string, where they
reproduced the segmentation the string had inside the prompt; open models span 0.0% to 1.0% there. Closed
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

| Model | Invented strings | Other tasks (pooled, drawn) | Long prose | CJK / mixed script | Code | Q&A, copying |
|---|---|---|---|---|---|---|
| GPT-4o mini | 95/960 = 9.90% [8.16, 11.95] | 14/984 = 1.42% [0.85, 2.37] | 1/144 = 0.69% [0.12, 3.83] | 0/144 = 0.00% [0.00, 2.60] | 2/96 = 2.08% [0.57, 7.28] | 11/600 = 1.83% [1.03, 3.25] |
| GPT-4.1 | 61/960 = 6.35% [4.98, 8.08] | 12/984 = 1.22% [0.70, 2.12] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 12/600 = 2.00% [1.15, 3.46] |
| GPT-6 Luna | 19/960 = 1.98% [1.27, 3.07] | 0/983 = 0.00% [0.00, 0.39] | 0/143 = 0.00% [0.00, 2.62] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| GPT-6 Sol | 20/960 = 2.08% [1.35, 3.20] | 0/984 = 0.00% [0.00, 0.39] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| GPT-6 Astra | 0/960 = 0.00% [0.00, 0.40] | 0/984 = 0.00% [0.00, 0.39] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| GPT-6.1 Terra | 22/960 = 2.29% [1.52, 3.45] | 0/983 = 0.00% [0.00, 0.39] | 0/143 = 0.00% [0.00, 2.62] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| GPT-6.2 Astra | 2/960 = 0.21% [0.06, 0.76] | 0/984 = 0.00% [0.00, 0.39] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Claude Haiku 5.5 | 5/960 = 0.52% [0.22, 1.21] | 0/984 = 0.00% [0.00, 0.39] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Claude Sonnet 5.5 | 21/960 = 2.19% [1.44, 3.32] | 0/912 = 0.00% [0.00, 0.42] | 0/72 = 0.00% [0.00, 5.07] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Claude Opus 5.5 | 3/960 = 0.31% [0.11, 0.91] | 0/912 = 0.00% [0.00, 0.42] | 0/72 = 0.00% [0.00, 5.07] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Claude Fable 5.2 | 1/934 = 0.11% [0.02, 0.60] | 0/912 = 0.00% [0.00, 0.42] | 0/72 = 0.00% [0.00, 5.07] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Open models, range of six (E0) | 1.88% to 8.55% | 0.00% to 1.03% | 0.00% to 6.67% | 0.00% to 1.39% | 0.00% to 1.04% | 0.00% to 0.14% |

Arms behind the rows: GPT-4o mini `gpt-4o-mini`, GPT-4.1 `gpt-4.1` (Chat Completions logprobs,
temperature 1.0); GPT-6 Luna, GPT-6 Sol, GPT-6.1 Terra `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-terra`
at reasoning effort "none" (logprobs, temperature 1.0); GPT-6 Astra `gpt-6-astra` and GPT-6.2
Astra `gpt-6.2-astra` streamed through Chat Completions at the default effort ("medium") and
default sampling (temperature 1.0; top_p 0.98 for gpt-6-astra, 1.0 for gpt-6.2-astra, as echoed by
the Responses API). Task rows pool the task families as in fig03; the families "translate one
word", "emoji" and "unicode" are in no row.
