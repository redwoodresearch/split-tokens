# Blog figures, group D: closed models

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
(960 to 2,880 responses on invented strings); for GPT-6 Astra and
GPT-6.2 Astra, which return no log-probabilities, the text deltas of streamed responses at the
default reasoning effort and default sampling, each delta being one sampled token
(960 responses each on invented strings). **(b)** Claude models, where no tokens are returned:
the share of responses whose billed output tokens differed from the number of tokens the same
text has when counted as input, which proves a quirk but misses every quirk that leaves the count
unchanged, so each open marker is a lower bound (934 to 960 responses on invented
strings; Fable 5.2 and Opus 5.5 at low effort, Haiku 5.5 and Sonnet 5.5 without thinking, default
sampling). "Invented strings" are letter games such as spelling backwards, Pig Latin and made-up
words. On invented strings GPT-4o mini wrote a quirk in 9.9% of answers and GPT-4.1 in
6.4%, the three smaller GPT-6 models in 2.1%, GPT-6.2 Astra in 0.2% (2 of
960) and GPT-6 Astra in none of 960; the Claude lower bounds were 0.5%, 2.2%, 0.3%
and 0.1%; open models span 1.9% to 8.5%. Outside invented strings the only quirks
were those of GPT-4.1 and GPT-4o mini when copying a path or a random string, where they
reproduced the segmentation the string had inside the prompt: closed models write quirks where
open models do, and the newest flagships nearly never.

**Cut from the old figure** new figure.

**Values.** k/n = rate [95% Wilson interval]; source `results/e18_closed/stats.json`
(`token.<arm>.by_row`, `anthropic.<arm>.by_row`); the open-model range is recomputed from
`results/e0_natural_rate/responses.csv.gz` with `experiments/figs/w_q1.py`.

| Series | Invented strings | Long prose | CJK / mixed script | Code | Q&A, copying |
|---|---|---|---|---|---|
| GPT-4o mini | 95/960 = 9.90% [8.16, 11.95] | 1/144 = 0.69% [0.12, 3.83] | 0/144 = 0.00% [0.00, 2.60] | 2/96 = 2.08% [0.57, 7.28] | 11/600 = 1.83% [1.03, 3.25] |
| GPT-4.1 | 61/960 = 6.35% [4.98, 8.08] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 12/600 = 2.00% [1.15, 3.46] |
| GPT-6 Luna, Sol, 6.1 Terra | 61/2880 = 2.12% [1.65, 2.71] | 0/430 = 0.00% [0.00, 0.89] | 0/432 = 0.00% [0.00, 0.88] | 0/288 = 0.00% [0.00, 1.32] | 0/1800 = 0.00% [0.00, 0.21] |
| GPT-6 Astra | 0/960 = 0.00% [0.00, 0.40] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| GPT-6.2 Astra | 2/960 = 0.21% [0.06, 0.76] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Claude Haiku 5.5 | 5/960 = 0.52% [0.22, 1.21] | 0/144 = 0.00% [0.00, 2.60] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Claude Sonnet 5.5 | 21/960 = 2.19% [1.44, 3.32] | 0/72 = 0.00% [0.00, 5.07] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Claude Opus 5.5 | 3/960 = 0.31% [0.11, 0.91] | 0/72 = 0.00% [0.00, 5.07] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| Claude Fable 5.2 | 1/934 = 0.11% [0.02, 0.60] | 0/72 = 0.00% [0.00, 5.07] | 0/144 = 0.00% [0.00, 2.60] | 0/96 = 0.00% [0.00, 3.85] | 0/600 = 0.00% [0.00, 0.64] |
| single model: gpt-6-luna | 19/960 = 1.98% | 0/143 = 0.00% | 0/144 = 0.00% | 0/96 = 0.00% | 0/600 = 0.00% |
| single model: gpt-6-sol | 20/960 = 2.08% | 0/144 = 0.00% | 0/144 = 0.00% | 0/96 = 0.00% | 0/600 = 0.00% |
| single model: gpt-6.1-terra | 22/960 = 2.29% | 0/143 = 0.00% | 0/144 = 0.00% | 0/96 = 0.00% | 0/600 = 0.00% |
| Open models, range of six (E0) | 1.88% to 8.55% | 0.00% to 6.67% | 0.00% to 1.39% | 0.00% to 1.04% | 0.00% to 0.14% |

Arms behind the series: GPT-4o mini `gpt-4o-mini`, GPT-4.1 `gpt-4.1` (Chat Completions logprobs,
temperature 1.0); GPT-6 Luna, Sol, 6.1 Terra `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-terra` at
reasoning effort "none" (logprobs, temperature 1.0); GPT-6 Astra `gpt-6-astra` and GPT-6.2 Astra
`gpt-6.2-astra` streamed through Chat Completions at the default effort ("medium") and default
sampling (temperature 1.0; top_p 0.98 for gpt-6-astra, 1.0 for gpt-6.2-astra, as echoed by the
Responses API). Rows pool the task families as in fig03; the families "translate one word",
"emoji" and "unicode" are in no row.
