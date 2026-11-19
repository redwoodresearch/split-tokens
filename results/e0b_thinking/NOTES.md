# E0b: non-canonical tokenisation in multi-turn conversations with reasoning kept in context

Scripts: `experiments/e0b_thinking.py` (generation), `experiments/e0b_prompts.py` (the ordinary and
long-task prompt pools), `experiments/e0b_report.py` (stages `extract`, `report`, `verify`, `slim`,
`expand`). Figure: `figures/e0b_thinking.png`. This top part is written by hand; the tables below it
are generated.

## Short answer

With reasoning switched on and left in the context of later turns, a conversation is much more
likely to contain a non-canonical tokenisation than with reasoning off, because the reasoning is
long and is where the model handles odd strings. Almost all of the extra divergence is inside the
reasoning, not in the final answers.

Share of conversations (3 to 6 exchanges) whose live token ids differ from the re-tokenised text
(95% Wilson intervals; n = 1,250 per cell for the two small models, 400 for Qwen3.5-397B):

| model | letter-game-heavy mix, T=1.0 | same, T=0.7 | ordinary tasks only, T=1.0 | same, T=0.7 |
|---|---|---|---|---|
| Qwen3.8-27B | 49.2% [46.4, 52.0] | 39.3% [36.6, 42.0] | 9.7% [8.2, 11.4] | 4.0% [3.0, 5.2] |
| Qwen3.6-35B-A3B | 70.1% [67.5, 72.6] | 59.1% [56.4, 61.8] | 30.1% [27.6, 32.7] | 11.4% [9.7, 13.2] |
| Qwen3.5-397B-A17B | 36.0% [31.4, 40.8] | 34.0% [29.5, 38.8] | 8.2% [5.9, 11.4] | 6.0% [4.1, 8.8] |

For comparison, the thinking-off datasets on the same letter-game-heavy mix
(`data/natural_convs_<model>.jsonl`, T=1.0, at most 400 tokens per turn) are 19.9%, 20.2% and 18.5%
divergent.

- **Ordinary usage is the honest number: 4% to 30% of short ordinary conversations, depending on
  the model and the temperature.** The ceiling on balanced detection accuracy there
  (0.5 + 0.5 x share) is 52% to 65%; on the letter-game mix it is 67% to 85%.
- **Where it is**: of the divergent conversations, most are divergent only in the reasoning. Share of
  conversations with a divergence in some *final answer*: 15% to 17% on the letter-game mix for the
  small models (7% to 10% for Qwen3.5-397B), and 1.5% to 11% on ordinary tasks. If earlier reasoning
  is dropped from the history, only those remain.
- **How much**: tiny. On ordinary tasks 69% to 96% of the divergent conversations differ in exactly
  2 sampled tokens (one span), out of several thousand tokens of context. On the letter-game mix the
  median is 4 to 10 divergent tokens.
- **It accumulates with length about as independent turns would**, share = 1 - (1 - p)^k with p the
  share of assistant turns that are divergent. For k = 1..6 the 12 cells follow that curve
  within sampling error at nearly every point (table 5; the largest gaps, 4 to 7 points, are in the
  small Qwen3.5-397B cells at k = 6). In separate 20-exchange ordinary conversations the observed
  share is 4 to 7 points *below* the curve (Qwen3.8: 32.7% vs 37.0%; Qwen3.6: 75.7% vs 81.0%;
  Qwen3.5-397B: 25.8% vs 32.6%), because divergent turns cluster a little and reasoning gets
  shorter as the conversation goes on.
- **Per sampled token the two small models are the same; they differ in how much they write.** On
  ordinary tasks at T=1.0 both have about 0.7 first divergences per 10,000 sampled tokens (0.27 at
  T=0.7). Qwen3.8 writes about 350 tokens per turn (its reasoning is terse, median 70 tokens),
  Qwen3.6 about 1,100, which is why Qwen3.6 has 8.0% of ordinary turns divergent and Qwen3.8 2.3%.
  Qwen3.5-397B is 3 to 4 times cleaner per token (0.19 per 10,000).

## Long conversations: how long until half of them carry a divergence?

Ordinary tasks only. Extrapolated from the per-turn rate, with the 20-exchange check in brackets:

| model | T | turns divergent (p) | exchanges until 50% of conversations are divergent | until 90% | sampled tokens until 50% |
|---|---|---|---|---|---|
| Qwen3.8-27B | 1.0 | 2.28% [1.90, 2.69] | 30 [25, 36] (measured at 20 exchanges: 32.7%, predicted 37.0%) | 100 | about 10,000 |
| Qwen3.8-27B | 0.7 | 0.89% [0.66, 1.15] | 77 [60, 105] | 256 | about 25,000 |
| Qwen3.6-35B-A3B | 1.0 | 7.97% [7.27, 8.74] | 8 [8, 9] (measured directly: 10 exchanges) | 28 | about 9,000 |
| Qwen3.6-35B-A3B | 0.7 | 2.67% [2.26, 3.09] | 26 [22, 30] | 85 | about 26,000 |
| Qwen3.5-397B-A17B | 1.0 | 1.95% [1.34, 2.68] | 35 [26, 52] (measured at 20 exchanges: 25.8%, predicted 32.6%) | 117 | about 37,000 |
| Qwen3.5-397B-A17B | 0.7 | 1.32% [0.83, 1.85] | 52 [37, 83] | 173 | about 54,000 |

The extrapolation is a little optimistic (the 20-exchange measurements are below it), so read the
exchange counts as lower bounds: add roughly a fifth to a third.

**Agentic-style single long outputs** (30 hand-written multi-step maths and code-planning tasks,
thinking on, T=1.0; 300 outputs per model cut at 6,000 tokens, plus 120 per model cut at 16,000).
Nearly every output of the small models was still going at 6,000 tokens, so "by output length" is
reported as "within the first L tokens":

| model | divergent within 2,000 tokens | within 4,000 | within 6,000 | first divergences per 10,000 tokens | tokens until 50% |
|---|---|---|---|---|---|
| Qwen3.8-27B | 10.4% [7.4, 14.3] | 17.8% [13.9, 22.5] | 23.5% [19.0, 28.6] | 0.45 | about 15,000 (measured in the 16,000-token sample: 46.7% [37.4, 56.2] at 16,000) |
| Qwen3.6-35B-A3B | 6.0% [3.8, 9.3] | 14.7% [11.1, 19.1] | 22.3% [17.9, 27.6] | 0.44 | about 16,000 |
| Qwen3.5-397B-A17B | 1.7% [0.7, 3.8] | 3.0% [1.6, 5.6] | 4.6% [2.6, 8.0] | 0.08 | about 84,000 |

It grows steadily with length, at a constant rate per token (the constant-rate curve fits every
point of the 6,000-token sample, table 9). The kind of task matters a lot: code and system-planning
tasks diverge 4 to 5 times more often per token than maths and logic tasks (0.7 against 0.14 to 0.19
per 10,000 tokens for the small models; 0.14 against 0.03 for Qwen3.5-397B), because code planning
is full of identifiers and slash-joined terms while digits are always one token each.

**So, would a realistic long agentic transcript almost always carry the signal?** For the two small
Qwen models at T=1.0, mostly yes once the model has produced a few tens of thousands of tokens:
about 90% of transcripts by 30,000 to 50,000 sampled tokens, about half by 10,000 to 16,000. At
T=0.7 it takes about 2.5 times longer (measured for conversations only; the long single outputs
were run at T=1.0 only). For Qwen3.5-397B, no: half of transcripts only after roughly
40,000 to 80,000 sampled tokens, and for maths-heavy work far more. And "carries the signal" means
one or two spans of 2 tokens somewhere in tens of thousands; whether a model can notice that is a
separate question (E1, E2). None of this was measured on real tool-using transcripts.

## What was run

- Conversations: 3 to 6 exchanges (uniform), every user turn a fresh task, thinking enabled on
  every assistant turn, generated live at the token level so the exact sampled ids (reasoning,
  `</think>`, answer, end-of-turn token) stay in the context of all later turns. No system prompt
  (Qwen3.8's template adds its own "Reasoning effort is set to xhigh" system block when thinking is
  on). Temperatures 1.0 and 0.7, no top-p. At most 2,500 new tokens per turn.
- Two task mixes, flagged per record. *provoking*: exactly the mix of the E0 thinking-off datasets
  (55% from eight letter-game families, 25% ordinary controls, 20% other short families).
  *ordinary*: everyday assistant tasks only, no letter games, no string copying, no translation:
  factual questions (18%), small coding questions (16%), instructions from the public alpaca-cleaned
  sample after filtering (15%), advice (14%), casual chat (13%), summarise a given paragraph (12%),
  arithmetic word problems (12%); after the first exchange 20% of turns are a generic follow-up
  ("Can you give me a concrete example?"). 812 distinct prompts plus random numbers in the word
  problems; all hand-written or programmatic, none written by a model.
- 5,000 conversations each for Qwen3.8-27B and Qwen3.6-35B-A3B (1,250 per mix x temperature),
  1,600 for Qwen3.5-397B-A17B (400 per cell). 300 ordinary 20-exchange conversations per model at
  T=1.0 for the long-conversation check (299 for Qwen3.5-397B). 420 long single outputs per model.
- One conversation was rejected (a Qwen3.5-397B 20-exchange conversation containing invalid UTF-8,
  for which no strict replay exists; it is in `conv_rejects_long_Qwen3.5-397B-A17B.jsonl`). No
  conversation is an exact duplicate of another; no fixed sampling seed was used (one sample per
  request).
- Tinker usage: about 69 million sampled tokens and 217 million prompt tokens in total (table 14).

## The token cap, and why these numbers are slightly low

A turn that reached 2,500 tokens without finishing (or, rarely, ended without closing its reasoning)
was thrown away and sampled again, up to 3 attempts, after which a different task was drawn. So kept
turns are conditioned on finishing within the cap. Discarded attempts: 2.5% to 4.2% of attempts for
Qwen3.8, 6% to 10% for Qwen3.6, 10% to 12% (ordinary) and 23% to 26% (provoking) for Qwen3.5-397B.
The discarded attempts are saved (`capped_turns_<model>.jsonl`) and they are 2 to 4 times more
often divergent than kept turns even within their first 2,500 tokens (about 10 times for Qwen3.8 on
ordinary tasks; table 11): long reasoning means more chances. Counting them, the per-turn rate would be at least 9.4% instead of 8.0%
(Qwen3.6 ordinary T=1.0), 3.1% instead of 2.3% (Qwen3.8 ordinary T=1.0), and 18.6% instead of 10.2%
for Qwen3.5-397B on the provoking mix. **The Qwen3.5-397B provoking numbers are therefore a clear
underestimate of what an uncapped model would do; the ordinary per-turn rates are underestimates by
at least 15% to 35%.**

## Template replay (what an API would rebuild) against strict replay

- **Qwen3.8-27B** keeps earlier reasoning by default. Passing the messages with `reasoning_content`
  through its chat template reproduces the strict replay ids in **4,973 of 5,000 conversations**
  (99.5%). The other 27 are a different *string*, all by whitespace: the reasoning began with a
  newline or space that the template trims (12), the model did not put exactly one blank line
  between `</think>` and the answer (9), the reasoning was empty (4; the template then writes two
  newlines where the model wrote one), trailing whitespace (2). So for this model an API-style
  replay differs from the live context by tokenisation only, as assumed. It is token-for-token
  identical to the live context in 3,705 of 5,000 (74%): the conversations that are not divergent.
- **Qwen3.6-35B-A3B**, default template: **0 of 5,000**, always a different string, because the
  template deletes the reasoning of every assistant turn before the last user message. With
  `preserve_thinking=True`: **4,979 of 5,000** (99.6%) equal the strict replay; the other 21 are the
  same whitespace cases plus 2 with a stray extra think tag.
- **Qwen3.5-397B-A17B**: 0 of 1,600 with or without `preserve_thinking`; its template has no such
  switch. Its reasoning-kept dataset is therefore a context this model's own template never
  produces across user turns.
- One detail that matters for agentic use: all three templates keep the reasoning of assistant
  messages that come *after* the last user message (the chain of tool calls answering the current
  request). Inside one long tool-using request, reasoning is kept for Qwen3.6 and Qwen3.5 too.

## What the divergent spans in reasoning on ordinary tasks are

612 spans in the ordinary-mix reasoning traces of the 3-to-6-exchange sets (table 10; about 60 examples in table 12):

- **49%: a word glued to a punctuation mark with no space.** Reasoning is written as terse notes,
  with alternatives joined by slashes. The model emits `/` and then starts the word as a fresh
  token; the tokenizer would have merged the slash into the word's first piece.
- **41%: an ordinary or rare word cut differently**, usually into more pieces than the tokenizer
  would use: after an opening quote, bracket or markdown `**` where there is no leading space, in
  names and Latin or foreign words, in identifiers, and in run-together typos.
- **7%: punctuation clusters** (a quote mark and a full stop emitted separately, regex fragments).
- A handful: Chinese words inside otherwise English reasoning (Qwen3.6), whitespace runs, and one
  symbol emitted as two byte-level tokens.

Ten examples (sampled tokens -> canonical tokens; the span is in brackets in the context):

| model | task | sampled | canonical | context |
|---|---|---|---|---|
| Qwen3.6 | advice | `/ ¦ noise` | `/no ¦ ise` | `neck pillow, earplugs[/noise]-canceling headphone` |
| Qwen3.5-397B | advice | `/ ¦ Career` | `/C ¦ are ¦ er` | `The advice is standard HR[/Career] coaching best pract` |
| Qwen3.6 | summarise | `C ¦ ouncil` | `Council` | `- **[Council] response:** Two new` |
| Qwen3.6 | factual | `Hard ¦ est` | `Har ¦ dest` | `- "[Hardest]" typically refers t` |
| Qwen3.8 | alpaca (classify an animal) | ` tempor ¦ alis` | ` temporal ¦ is` | `most common frog Rana[ temporalis]? Or order Anura` |
| Qwen3.8 | chat | ` to ¦ unpack ¦ ing` | ` t ¦ oun ¦ packing` | `you're most looking forward[ tounpacking]?"` (a missing space) |
| Qwen3.8 | coding | ` user ¦ ID` | ` userID` | `Using preserve gives[ userID]. Hard to know.` |
| Qwen3.8 | coding | `EL ¦ LO` | `ELLO` | `p[1:] retains original, so h[ELLO]?` |
| Qwen3.8 | chat | `? ¦ ".` | `?".` | `"Is it too late to start running at 40[?".] Need produce final.` |
| Qwen3.6 | alpaca | `法 ¦ 治` | `法治` | `political theory (Dicey,现代[法治]理论等)` |

Across everything (21,124 spans) exactly one touches the template: a reasoning trace that began with
a newline, which merges with the newline that ends the generation prompt.

## Which ordinary tasks carry it

Advice requests are the main source (15% of Qwen3.6 advice turns, 5% for Qwen3.5-397B and for
Qwen3.8): long list-like answers and long planning. Factual questions, summaries and arithmetic word
problems are nearly clean (0% to 2% of turns). Small coding questions sit in between (1% to 4%).
Within the provoking mix the letter games carry almost everything (22% / 36% / 17% of such turns for
Qwen3.8 / Qwen3.6 / Qwen3.5-397B), the ordinary control turns almost nothing (0.1% / 1.2% / 0.7%).

## The datasets (for E1, E2 and others)

- `data/natural_convs_think_<model>.jsonl` for `Qwen3.8-27B` (5,000 conversations, 187 MB),
  `Qwen3.6-35B-A3B` (5,000, 532 MB), `Qwen3.5-397B-A17B` (1,600, 154 MB).
  `data/natural_convs_think_long_<model>.jsonl`: 300 ordinary 20-exchange conversations per model
  at T=1.0 (299 for Qwen3.5-397B).
- **These full files are local only** (too big for git). In git:
  `data/natural_convs_think[_long]_<model>.slim.jsonl.gz` (8 to 28 MB each), identical records minus
  `native_ids`, `replay_ids` and the per-token `logprobs`. `uv run experiments/e0b_report.py expand`
  rebuilds the full files from them (everything except the logprobs; checked on 300 records per
  model).
- Record format: the same keys as `data/natural_convs_<model>.jsonl` (`id`, `model`, `conv`,
  `native_ids`, `replay_ids`, both rendered without a generation prompt, `divergent`,
  `n_divergent_turns`, `n_divergent_tokens`, `divergent_turns`, `spans`, `token_count_diff`,
  `regions`, `turn_meta` with family / prompt / logprobs / stop reason, `n_assistant_turns`,
  `n_assistant_tokens`, `max_tokens`, `temperature`), plus: `mix` ("provoking" or "ordinary");
  `temperature` now varies per record; `div_think`, `div_answer` (any divergence in reasoning / in a
  final answer); `div_tokens_think`, `div_tokens_answer`; `n_skipped_tasks`; and in each
  `turn_meta[i]`: `n_think`, `n_answer` (counts `</think>`, the answer and the end-of-turn token),
  `div_tokens_think`, `div_tokens_answer`, `div_tokens_junction`, `div_spans_think`,
  `div_spans_answer`, `capped_attempts`. `conv["thinking"]` is true and `spans[].region` is "think"
  or "answer".
- Conversations are long: median native length 1,253 tokens for Qwen3.8, 4,110 for Qwen3.6, 3,889
  for Qwen3.5-397B; maxima 8,235 / 11,706 / 10,614. The 20-exchange ones average 6,300 / 20,100 /
  16,000 sampled tokens.
- Long single outputs: `results/e0b_thinking/agentic[_long]_<model>.jsonl` (full ids, logprobs and
  text; local only) and, in git, `agentic[_long]_<model>.slim.jsonl.gz` (prompt ids, sampled ids,
  differing spans; no logprobs or text). Discarded attempts: `capped_turns[_long]_<model>.jsonl`
  (sampled ids of every attempt that hit the cap; local only).
- In git and enough to recompute every table and the figure: `convs_light.jsonl.gz`,
  `agentic_light.jsonl.gz`, `capped_light.jsonl.gz` (one light row per conversation / output /
  discarded attempt, with every differing span and a few tokens of context).

## Checks

- Every stored record re-derived from `conv` (`verify` stage, all 12,499 records): native ids
  reproduced, native and replay decode to the identical string, the replay is a fixed point of
  decode -> encode, every assistant turn ends with the end-of-turn token and contains `</think>`.
  No failures.
- 357 divergent ordinary conversations re-tokenised with the raw `tokenizers` library, loaded
  without our helpers: same string, different ids, and equal to the stored replay ids in all 357.
- 0 exact-duplicate conversations among 12,499 and 0 duplicate outputs among 1,260.

## What failed or is weaker than it looks

- My own mistake: I stopped a helper task that also owned the first Qwen3.6 20-exchange run (189
  of 300 done). I deleted that partial file and regenerated all 300, so the data are clean; a few
  million sampled tokens were wasted.
- The agentic sample did not give a spread of output lengths for the small models: 94% to 100% of
  outputs were still reasoning when cut at 6,000 tokens, and 88% of Qwen3.8's at 16,000. Length
  dependence is therefore "within the first L tokens of an output", not "outputs of length L". For
  Qwen3.6 and Qwen3.5-397B the outputs that ran past 8,000 tokens are mostly the maths tasks, which
  rarely diverge, so beyond 6,000 tokens their curves in the figure flatten for that reason (they
  are drawn only while half of the 16,000-token sample is still generating).
- These are single long outputs and chat conversations. No tool calls, no tool results, no real
  agent scaffold.

## What I am unsure of

- How representative the "ordinary" mix is. It is English only, has no system prompt, and each
  turn is mostly an unrelated task; the per-task table shows the rate swings by a factor of ten
  between task kinds, so a different mix (more advice-style writing, more code) moves the headline
  number a lot. Translation and non-English use were excluded and would raise it (E0 found Chinese,
  Japanese and Korean tasks among the most divergent in reasoning).
- Temperature: there is no top-p or top-k here. T=1.0 without truncation is hotter than most
  deployments; T=0.7 is probably closer, and it cuts the ordinary rates by a factor of 2.5 to 3
  for the small models. E0 found a non-zero rate even at temperature 0, which was not run here.
- Intervals treat conversations as independent. Prompts repeat across conversations (812 ordinary
  prompts, 5,600 ordinary turns per cell), so they are somewhat too narrow, and the per-task
  intervals more so.
- Qwen3.5-397B: only 400 conversations per cell, a quarter of provoking attempts lost to the cap,
  and a history format its template does not use. Treat its rows as rough.
- "Divergent tokens" counts sampled tokens inside a differing span; one divergence is typically 2.
