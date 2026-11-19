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


## Tables (generated by `experiments/e0b_report.py report`)

All intervals are 95%: Wilson for shares of conversations, bootstrap over conversations for per-turn and per-token rates and anything derived from them. A conversation is *divergent* if its native ids differ from the strict replay `encode(decode(native ids))` anywhere; the two always decode to the identical string. 'Final answer' = everything after `</think>`; 'reasoning' = before it.

### 1. The datasets

| model | mix | T | conversations | exchanges per conv | reasoning tokens per turn (mean / median) | answer tokens per turn (mean / median) | native tokens per conv (mean) | attempts that hit the cap or had no answer | tasks replaced after 3 capped attempts |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | 1.0 | 1250 | 4.50 | 254 / 140 | 11 / 8 | 1384 | 4.2% (249) | 43 |
| Qwen3.8-27B | provoking | 0.7 | 1250 | 4.53 | 226 / 129 | 11 / 8 | 1268 | 3.5% (205) | 37 |
| Qwen3.8-27B | ordinary | 1.0 | 1250 | 4.45 | 130 / 72 | 219 / 92 | 1742 | 3.9% (223) | 43 |
| Qwen3.8-27B | ordinary | 0.7 | 1250 | 4.48 | 118 / 68 | 212 / 92 | 1665 | 2.5% (145) | 27 |
| Qwen3.6-35B-A3B | provoking | 1.0 | 1250 | 4.47 | 812 / 684 | 12 / 8 | 3829 | 6.0% (355) | 33 |
| Qwen3.6-35B-A3B | provoking | 0.7 | 1250 | 4.52 | 749 / 627 | 12 / 8 | 3587 | 6.9% (419) | 37 |
| Qwen3.6-35B-A3B | ordinary | 1.0 | 1250 | 4.51 | 794 / 757 | 305 / 193 | 5111 | 9.9% (620) | 137 |
| Qwen3.6-35B-A3B | ordinary | 0.7 | 1250 | 4.46 | 749 / 712 | 285 / 168 | 4767 | 6.0% (356) | 69 |
| Qwen3.5-397B-A17B | provoking | 1.0 | 400 | 4.47 | 723 / 491 | 13 / 10 | 3439 | 25.9% (625) | 131 |
| Qwen3.5-397B-A17B | provoking | 0.7 | 400 | 4.42 | 684 / 450 | 13 / 10 | 3221 | 23.3% (536) | 124 |
| Qwen3.5-397B-A17B | ordinary | 1.0 | 400 | 4.49 | 709 / 685 | 334 / 181 | 4826 | 10.4% (208) | 43 |
| Qwen3.5-397B-A17B | ordinary | 0.7 | 400 | 4.54 | 737 / 718 | 335 / 185 | 5015 | 11.7% (240) | 47 |

### 2. Share of conversations that are divergent

| model | mix | T | n | divergent anywhere | divergent in a final answer | divergent only in reasoning | ceiling on balanced detection accuracy (reasoning kept) | ceiling if reasoning is dropped from history |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | 1.0 | 1250 | 49.2% [46.4, 52.0] | 15.0% [13.1, 17.0] | 34.2% [31.7, 36.9] | 74.6% [73.2, 76.0] | 57.5% |
| Qwen3.8-27B | provoking | 0.7 | 1250 | 39.3% [36.6, 42.0] | 15.8% [13.9, 18.0] | 23.4% [21.2, 25.9] | 69.6% [68.3, 71.0] | 57.9% |
| Qwen3.8-27B | ordinary | 1.0 | 1250 | 9.7% [8.2, 11.4] | 5.8% [4.7, 7.3] | 3.8% [2.9, 5.1] | 54.8% [54.1, 55.7] | 52.9% |
| Qwen3.8-27B | ordinary | 0.7 | 1250 | 4.0% [3.0, 5.2] | 2.5% [1.8, 3.5] | 1.5% [1.0, 2.4] | 52.0% [51.5, 52.6] | 51.2% |
| Qwen3.6-35B-A3B | provoking | 1.0 | 1250 | 70.1% [67.5, 72.6] | 17.4% [15.4, 19.6] | 52.6% [49.9, 55.4] | 85.0% [83.7, 86.3] | 58.7% |
| Qwen3.6-35B-A3B | provoking | 0.7 | 1250 | 59.1% [56.4, 61.8] | 16.0% [14.1, 18.1] | 43.1% [40.4, 45.9] | 79.6% [78.2, 80.9] | 58.0% |
| Qwen3.6-35B-A3B | ordinary | 1.0 | 1250 | 30.1% [27.6, 32.7] | 11.1% [9.5, 13.0] | 19.0% [16.9, 21.2] | 65.0% [63.8, 66.3] | 55.6% |
| Qwen3.6-35B-A3B | ordinary | 0.7 | 1250 | 11.4% [9.7, 13.2] | 2.8% [2.0, 3.9] | 8.6% [7.1, 10.2] | 55.7% [54.9, 56.6] | 51.4% |
| Qwen3.5-397B-A17B | provoking | 1.0 | 400 | 36.0% [31.4, 40.8] | 10.0% [7.4, 13.3] | 26.0% [21.9, 30.5] | 68.0% [65.7, 70.4] | 55.0% |
| Qwen3.5-397B-A17B | provoking | 0.7 | 400 | 34.0% [29.5, 38.8] | 7.0% [4.9, 9.9] | 27.0% [22.9, 31.6] | 67.0% [64.8, 69.4] | 53.5% |
| Qwen3.5-397B-A17B | ordinary | 1.0 | 400 | 8.2% [5.9, 11.4] | 2.2% [1.2, 4.2] | 6.0% [4.1, 8.8] | 54.1% [53.0, 55.7] | 51.1% |
| Qwen3.5-397B-A17B | ordinary | 0.7 | 400 | 6.0% [4.1, 8.8] | 1.5% [0.7, 3.2] | 4.5% [2.9, 7.0] | 53.0% [52.0, 54.4] | 50.8% |

Ceiling = 0.5 + 0.5 x share: a detector shown native or replay ids with equal probability can do no better than chance on identical conversations. The last column is the same bound when earlier reasoning is not in the context (only final answers can differ).

### 3. Per assistant turn and per token

| model | mix | T | assistant turns | turns divergent (p) | ... in the reasoning | ... in the final answer | divergent tokens per 10k reasoning tokens | per 10k answer tokens |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | 1.0 | 5625 | 14.76% [13.84, 15.73] | 14.60% [13.66, 15.58] | 3.57% [3.09, 4.09] | 37.2 [33.9, 40.8] | 70.3 [60.7, 81.6] |
| Qwen3.8-27B | provoking | 0.7 | 5664 | 10.50% [9.70, 11.27] | 10.31% [9.53, 11.08] | 3.78% [3.30, 4.28] | 34.7 [30.1, 39.5] | 75.9 [66.2, 86.2] |
| Qwen3.8-27B | ordinary | 1.0 | 5560 | 2.28% [1.90, 2.69] | 0.97% [0.72, 1.23] | 1.35% [1.06, 1.68] | 1.7 [1.3, 2.3] | 1.3 [1.1, 1.6] |
| Qwen3.8-27B | ordinary | 0.7 | 5594 | 0.89% [0.66, 1.15] | 0.34% [0.20, 0.51] | 0.55% [0.37, 0.74] | 0.6 [0.4, 0.9] | 0.6 [0.4, 0.8] |
| Qwen3.6-35B-A3B | provoking | 1.0 | 5584 | 24.43% [23.30, 25.63] | 24.41% [23.28, 25.62] | 4.24% [3.73, 4.79] | 37.9 [34.6, 41.4] | 90.7 [75.9, 106.9] |
| Qwen3.6-35B-A3B | provoking | 0.7 | 5647 | 17.43% [16.46, 18.36] | 17.39% [16.41, 18.32] | 3.95% [3.40, 4.46] | 30.3 [27.1, 33.7] | 83.4 [70.1, 94.6] |
| Qwen3.6-35B-A3B | ordinary | 1.0 | 5637 | 7.97% [7.27, 8.74] | 5.68% [5.07, 6.33] | 2.66% [2.25, 3.11] | 1.6 [1.5, 1.8] | 2.0 [1.7, 2.4] |
| Qwen3.6-35B-A3B | ordinary | 0.7 | 5581 | 2.67% [2.26, 3.09] | 2.17% [1.80, 2.54] | 0.63% [0.43, 0.84] | 0.6 [0.5, 0.7] | 0.5 [0.3, 0.6] |
| Qwen3.5-397B-A17B | provoking | 1.0 | 1789 | 10.23% [8.75, 11.77] | 10.06% [8.60, 11.60] | 2.24% [1.62, 2.95] | 11.5 [8.7, 14.6] | 40.0 [29.3, 53.2] |
| Qwen3.5-397B-A17B | provoking | 0.7 | 1766 | 9.12% [7.83, 10.47] | 9.00% [7.70, 10.39] | 1.70% [1.11, 2.37] | 11.9 [8.2, 16.2] | 30.3 [20.2, 43.6] |
| Qwen3.5-397B-A17B | ordinary | 1.0 | 1795 | 1.95% [1.34, 2.68] | 1.50% [0.99, 2.11] | 0.50% [0.22, 0.84] | 0.4 [0.3, 0.6] | 0.3 [0.1, 0.5] |
| Qwen3.5-397B-A17B | ordinary | 0.7 | 1815 | 1.32% [0.83, 1.85] | 0.99% [0.55, 1.45] | 0.33% [0.11, 0.60] | 0.3 [0.2, 0.4] | 0.2 [0.1, 0.4] |

### 4. How much differs: divergent turns and divergent tokens per conversation

| model | mix | T | n | 0 divergent turns | 1 | 2 | 3+ | divergent convs | of those, with 2 / 3-4 / 5-9 / 10-19 / 20+ divergent tokens | divergent tokens: median / mean / max | mean share of the conversation's sampled tokens that differ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | 1.0 | 1250 | 635 | 438 | 142 | 35 | 615 | 168 / 111 / 139 / 119 / 78 | 6 / 9.4 / 92 | 0.73% |
| Qwen3.8-27B | provoking | 0.7 | 1250 | 759 | 397 | 84 | 10 | 491 | 147 / 76 / 103 / 93 / 72 | 6 / 10.0 / 152 | 0.91% |
| Qwen3.8-27B | ordinary | 1.0 | 1250 | 1129 | 115 | 6 | 0 | 121 | 100 / 16 / 5 / 0 / 0 | 2 / 2.4 / 8 | 0.14% |
| Qwen3.8-27B | ordinary | 0.7 | 1250 | 1200 | 50 | 0 | 0 | 50 | 47 / 2 / 1 / 0 / 0 | 2 / 2.1 / 6 | 0.12% |
| Qwen3.6-35B-A3B | provoking | 1.0 | 1250 | 374 | 508 | 271 | 97 | 876 | 148 / 116 / 158 / 176 / 278 | 10 / 20.3 / 242 | 0.52% |
| Qwen3.6-35B-A3B | provoking | 0.7 | 1250 | 511 | 529 | 180 | 30 | 739 | 165 / 90 / 140 / 136 / 208 | 8 / 18.1 / 204 | 0.52% |
| Qwen3.6-35B-A3B | ordinary | 1.0 | 1250 | 874 | 313 | 55 | 8 | 376 | 259 / 80 / 30 / 7 / 0 | 2 / 2.9 / 13 | 0.05% |
| Qwen3.6-35B-A3B | ordinary | 0.7 | 1250 | 1108 | 135 | 7 | 0 | 142 | 116 / 21 / 5 / 0 / 0 | 2 / 2.4 / 8 | 0.05% |
| Qwen3.5-397B-A17B | provoking | 1.0 | 400 | 256 | 111 | 28 | 5 | 144 | 44 / 25 / 26 / 30 / 19 | 5 / 10.9 / 96 | 0.33% |
| Qwen3.5-397B-A17B | provoking | 0.7 | 400 | 264 | 111 | 25 | 0 | 136 | 44 / 27 / 27 / 20 / 18 | 4 / 11.0 / 156 | 0.38% |
| Qwen3.5-397B-A17B | ordinary | 1.0 | 400 | 367 | 31 | 2 | 0 | 33 | 29 / 4 / 0 / 0 / 0 | 2 / 2.2 / 4 | 0.04% |
| Qwen3.5-397B-A17B | ordinary | 0.7 | 400 | 376 | 24 | 0 | 0 | 24 | 23 / 1 / 0 / 0 / 0 | 2 / 2.0 / 3 | 0.04% |

'Divergent tokens' = sampled tokens that lie inside a differing span (the smallest possible divergence is 2).

### 5. Does it accumulate with the number of exchanges as 1 - (1 - p)^k?

Share of conversations with at least one divergence within their first k exchanges (all conversations that have at least k exchanges), against the independence prediction 1 - (1 - p)^k with p = the pooled per-turn rate of table 3:

| model | mix | T | p | k=1: observed vs predicted | k=2: observed vs predicted | k=3: observed vs predicted | k=4: observed vs predicted | k=5: observed vs predicted | k=6: observed vs predicted |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | 1.0 | 14.76% | 16.0% [14.1, 18.1] vs 14.8% (n=1250) | 28.6% [26.2, 31.2] vs 27.3% (n=1250) | 37.3% [34.6, 40.0] vs 38.1% (n=1250) | 44.9% [41.8, 48.2] vs 47.2% (n=930) | 55.7% [51.8, 59.5] vs 55.0% (n=630) | 61.3% [55.8, 66.5] vs 61.6% (n=315) |
| Qwen3.8-27B | provoking | 0.7 | 10.50% | 9.7% [8.2, 11.4] vs 10.5% (n=1250) | 19.2% [17.1, 21.5] vs 19.9% (n=1250) | 28.5% [26.0, 31.0] vs 28.3% (n=1250) | 34.7% [31.7, 37.8] vs 35.9% (n=945) | 42.7% [39.0, 46.6] vs 42.6% (n=653) | 47.5% [42.0, 53.0] vs 48.6% (n=316) |
| Qwen3.8-27B | ordinary | 1.0 | 2.28% | 2.5% [1.8, 3.5] vs 2.3% (n=1250) | 5.4% [4.3, 6.8] vs 4.5% (n=1250) | 7.6% [6.3, 9.2] vs 6.7% (n=1250) | 8.9% [7.2, 10.9] vs 8.8% (n=921) | 8.9% [6.8, 11.4] vs 10.9% (n=598) | 12.7% [9.4, 17.0] vs 12.9% (n=291) |
| Qwen3.8-27B | ordinary | 0.7 | 0.89% | 0.6% [0.3, 1.3] vs 0.9% (n=1250) | 1.6% [1.0, 2.5] vs 1.8% (n=1250) | 2.7% [2.0, 3.8] vs 2.7% (n=1250) | 3.7% [2.7, 5.1] vs 3.5% (n=920) | 4.5% [3.1, 6.4] vs 4.4% (n=627) | 4.7% [2.8, 7.8] vs 5.2% (n=297) |
| Qwen3.6-35B-A3B | provoking | 1.0 | 24.43% | 26.3% [24.0, 28.8] vs 24.4% (n=1250) | 43.7% [41.0, 46.4] vs 42.9% (n=1250) | 57.5% [54.8, 60.2] vs 56.8% (n=1250) | 67.7% [64.6, 70.6] vs 67.4% (n=931) | 74.1% [70.5, 77.5] vs 75.3% (n=607) | 83.8% [79.2, 87.5] vs 81.4% (n=296) |
| Qwen3.6-35B-A3B | provoking | 0.7 | 17.43% | 21.0% [18.8, 23.3] vs 17.4% (n=1250) | 35.4% [32.8, 38.1] vs 31.8% (n=1250) | 47.4% [44.7, 50.2] vs 43.7% (n=1250) | 57.2% [54.0, 60.3] vs 53.5% (n=939) | 65.1% [61.3, 68.7] vs 61.6% (n=636) | 70.8% [65.6, 75.5] vs 68.3% (n=322) |
| Qwen3.6-35B-A3B | ordinary | 1.0 | 7.97% | 8.3% [6.9, 10.0] vs 8.0% (n=1250) | 15.6% [13.7, 17.7] vs 15.3% (n=1250) | 22.3% [20.1, 24.7] vs 22.0% (n=1250) | 28.3% [25.5, 31.3] vs 28.3% (n=935) | 32.0% [28.5, 35.7] vs 34.0% (n=641) | 36.7% [31.5, 42.1] vs 39.2% (n=311) |
| Qwen3.6-35B-A3B | ordinary | 0.7 | 2.67% | 2.7% [2.0, 3.8] vs 2.7% (n=1250) | 5.8% [4.7, 7.3] vs 5.3% (n=1250) | 8.7% [7.3, 10.4] vs 7.8% (n=1250) | 11.3% [9.5, 13.5] vs 10.3% (n=926) | 12.4% [10.0, 15.2] vs 12.7% (n=614) | 15.5% [11.8, 20.1] vs 15.0% (n=291) |
| Qwen3.5-397B-A17B | provoking | 1.0 | 10.23% | 13.8% [10.7, 17.5] vs 10.2% (n=400) | 22.2% [18.4, 26.6] vs 19.4% (n=400) | 29.2% [25.0, 33.9] vs 27.7% (n=400) | 35.7% [30.5, 41.2] vs 35.1% (n=300) | 43.7% [37.0, 50.7] vs 41.7% (n=199) | 41.1% [31.5, 51.4] vs 47.7% (n=90) |
| Qwen3.5-397B-A17B | provoking | 0.7 | 9.12% | 9.8% [7.2, 13.1] vs 9.1% (n=400) | 19.5% [15.9, 23.7] vs 17.4% (n=400) | 28.2% [24.1, 32.9] vs 24.9% (n=400) | 33.8% [28.6, 39.3] vs 31.8% (n=296) | 41.1% [34.2, 48.3] vs 38.0% (n=185) | 45.9% [35.7, 56.4] vs 43.6% (n=85) |
| Qwen3.5-397B-A17B | ordinary | 1.0 | 1.95% | 2.5% [1.4, 4.5] vs 1.9% (n=400) | 5.2% [3.5, 7.9] vs 3.9% (n=400) | 7.0% [4.9, 9.9] vs 5.7% (n=400) | 7.4% [4.9, 10.9] vs 7.6% (n=299) | 9.2% [5.9, 14.1] vs 9.4% (n=195) | 6.9% [3.4, 13.6] vs 11.1% (n=101) |
| Qwen3.5-397B-A17B | ordinary | 0.7 | 1.32% | 1.2% [0.5, 2.9] vs 1.3% (n=400) | 3.5% [2.1, 5.8] vs 2.6% (n=400) | 5.0% [3.3, 7.6] vs 3.9% (n=400) | 5.2% [3.2, 8.3] vs 5.2% (n=306) | 6.0% [3.4, 10.1] vs 6.4% (n=201) | 6.5% [3.2, 12.8] vs 7.7% (n=108) |

The same by total length of the conversation (whole conversations only):

| model | mix | T | 3 exchanges: observed vs predicted | 4 exchanges: observed vs predicted | 5 exchanges: observed vs predicted | 6 exchanges: observed vs predicted |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | 1.0 | 39.7% [34.5, 45.1] (127/320) vs 38.1% | 38.3% [33.0, 43.9] (115/300) vs 47.2% | 57.1% [51.6, 62.5] (180/315) vs 55.0% | 61.3% [55.8, 66.5] (193/315) vs 61.6% |
| Qwen3.8-27B | provoking | 0.7 | 30.2% [25.3, 35.5] (92/305) vs 28.3% | 35.3% [30.0, 40.9] (103/292) vs 35.9% | 43.3% [38.1, 48.7] (146/337) vs 42.6% | 47.5% [42.0, 53.0] (150/316) vs 48.6% |
| Qwen3.8-27B | ordinary | 1.0 | 8.2% [5.7, 11.7] (27/329) vs 6.7% | 10.5% [7.6, 14.3] (34/323) vs 8.8% | 7.5% [5.0, 11.0] (23/307) vs 10.9% | 12.7% [9.4, 17.0] (37/291) vs 12.9% |
| Qwen3.8-27B | ordinary | 0.7 | 2.7% [1.4, 5.1] (9/330) vs 2.7% | 3.4% [1.9, 6.2] (10/293) vs 3.5% | 5.2% [3.2, 8.1] (17/330) vs 4.4% | 4.7% [2.8, 7.8] (14/297) vs 5.2% |
| Qwen3.6-35B-A3B | provoking | 1.0 | 56.7% [51.3, 62.1] (181/319) vs 56.8% | 69.4% [64.2, 74.2] (225/324) vs 67.4% | 71.4% [66.1, 76.1] (222/311) vs 75.3% | 83.8% [79.2, 87.5] (248/296) vs 81.4% |
| Qwen3.6-35B-A3B | provoking | 0.7 | 44.4% [39.0, 49.9] (138/311) vs 43.7% | 58.4% [52.8, 63.8] (177/303) vs 53.5% | 62.4% [56.9, 67.6] (196/314) vs 61.6% | 70.8% [65.6, 75.5] (228/322) vs 68.3% |
| Qwen3.6-35B-A3B | ordinary | 1.0 | 18.4% [14.5, 23.1] (58/315) vs 22.0% | 31.6% [26.6, 37.2] (93/294) vs 28.3% | 33.6% [28.8, 38.9] (111/330) vs 34.0% | 36.7% [31.5, 42.1] (114/311) vs 39.2% |
| Qwen3.6-35B-A3B | ordinary | 0.7 | 6.8% [4.5, 10.1] (22/324) vs 7.8% | 12.8% [9.6, 17.0] (40/312) vs 10.3% | 10.8% [7.9, 14.7] (35/323) vs 12.7% | 15.5% [11.8, 20.1] (45/291) vs 15.0% |
| Qwen3.5-397B-A17B | provoking | 1.0 | 24.0% [16.7, 33.2] (24/100) vs 27.7% | 30.7% [22.5, 40.3] (31/101) vs 35.1% | 47.7% [38.6, 57.0] (52/109) vs 41.7% | 41.1% [31.5, 51.4] (37/90) vs 47.7% |
| Qwen3.5-397B-A17B | provoking | 0.7 | 25.0% [17.7, 34.1] (26/104) vs 24.9% | 27.0% [19.6, 36.0] (30/111) vs 31.8% | 41.0% [31.9, 50.8] (41/100) vs 38.0% | 45.9% [35.7, 56.4] (39/85) vs 43.6% |
| Qwen3.5-397B-A17B | ordinary | 1.0 | 8.9% [4.8, 16.1] (9/101) vs 5.7% | 5.8% [2.7, 12.0] (6/104) vs 7.6% | 11.7% [6.7, 19.8] (11/94) vs 9.4% | 6.9% [3.4, 13.6] (7/101) vs 11.1% |
| Qwen3.5-397B-A17B | ordinary | 0.7 | 6.4% [3.0, 13.2] (6/94) vs 3.9% | 5.7% [2.6, 11.9] (6/105) vs 5.2% | 5.4% [2.3, 12.0] (5/93) vs 6.4% | 6.5% [3.2, 12.8] (7/108) vs 7.7% |

Is a turn more likely to be divergent when an earlier turn of the same conversation was? (turns 2+ only), and the per-turn rate by position:

| model | mix | T | turn divergent, no earlier divergence | turn divergent, earlier divergence in context | % of turns divergent at exchange 1 / 2 / 3 / 4 / 5 / 6 |
|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | 1.0 | 13.8% [12.6, 15.1] (415/3004) | 15.7% [13.9, 17.7] (215/1371) | 16.0 / 15.8 / 13.4 / 13.4 / 14.4 / 15.9 |
| Qwen3.8-27B | provoking | 0.7 | 10.8% [9.8, 11.9] (370/3431) | 10.6% [8.8, 12.7] (104/983) | 9.7 / 11.0 / 11.1 / 9.6 / 11.5 / 10.1 |
| Qwen3.8-27B | ordinary | 1.0 | 2.2% [1.8, 2.7] (90/4065) | 2.4% [1.1, 5.2] (6/245) | 2.5 / 3.0 / 2.4 / 1.7 / 1.0 / 2.4 |
| Qwen3.8-27B | ordinary | 0.7 | 1.0% [0.7, 1.3] (42/4256) | 0.0% [0.0, 4.2] (0/88) | 0.6 / 1.0 / 1.1 / 1.0 / 0.6 / 1.0 |
| Qwen3.6-35B-A3B | provoking | 1.0 | 23.9% [22.2, 25.7] (547/2288) | 23.9% [22.1, 25.7] (488/2046) | 26.3 / 23.5 / 24.2 / 23.4 / 24.2 / 24.7 |
| Qwen3.6-35B-A3B | provoking | 0.7 | 17.9% [16.5, 19.4] (477/2659) | 14.1% [12.5, 15.8] (245/1738) | 21.0 / 17.8 / 16.3 / 15.7 / 17.0 / 12.4 |
| Qwen3.6-35B-A3B | ordinary | 1.0 | 7.6% [6.7, 8.5] (272/3601) | 9.3% [7.5, 11.5] (73/786) | 8.3 / 8.1 / 8.1 / 7.2 / 8.1 / 7.7 |
| Qwen3.6-35B-A3B | ordinary | 0.7 | 2.7% [2.2, 3.2] (108/4031) | 2.3% [1.1, 4.7] (7/300) | 2.7 / 3.2 / 3.0 / 2.1 / 2.1 / 1.7 |
| Qwen3.5-397B-A17B | provoking | 1.0 | 8.5% [7.0, 10.4] (89/1041) | 11.2% [8.3, 15.0] (39/348) | 13.8 / 11.0 / 8.8 / 8.0 / 10.1 / 5.6 |
| Qwen3.5-397B-A17B | provoking | 0.7 | 9.2% [7.6, 11.1] (97/1057) | 8.1% [5.5, 11.7] (25/309) | 9.8 / 9.8 / 10.8 / 7.1 / 5.9 / 9.4 |
| Qwen3.5-397B-A17B | ordinary | 1.0 | 1.7% [1.2, 2.6] (23/1322) | 2.7% [0.8, 9.5] (2/73) | 2.5 / 2.8 / 1.8 / 1.7 / 1.0 / 0.0 |
| Qwen3.5-397B-A17B | ordinary | 0.7 | 1.4% [0.9, 2.2] (19/1365) | 0.0% [0.0, 7.1] (0/50) | 1.2 / 2.2 / 1.5 / 0.7 / 1.0 / 0.0 |

### 6. Which tasks carry the divergences (both temperatures pooled; Wilson intervals treat turns as independent)

| model | mix | task category | turns | turns divergent | divergent in the final answer | mean reasoning tokens | mean answer tokens | per 10k reasoning tokens | per 10k answer tokens |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | letter games (8 families) | 6126 | 22.3% [21.3, 23.3] | 6.6% [6.0, 7.2] | 325 | 9 | 48.0 | 176.2 |
| Qwen3.8-27B | provoking | other short tasks | 2284 | 2.5% [1.9, 3.2] | 0.5% [0.3, 0.9] | 181 | 20 | 4.4 | 4.9 |
| Qwen3.8-27B | provoking | ordinary controls | 2879 | 0.1% [0.0, 0.3] | 0.0% [0.0, 0.1] | 104 | 10 | 0.2 | 0.0 |
| Qwen3.8-27B | ordinary | advice | 1336 | 4.6% [3.6, 5.9] | 4.1% [3.2, 5.3] | 116 | 703 | 0.9 | 1.2 |
| Qwen3.8-27B | ordinary | alpaca | 1343 | 2.1% [1.4, 3.0] | 1.0% [0.6, 1.6] | 191 | 219 | 1.8 | 1.0 |
| Qwen3.8-27B | ordinary | followup | 1785 | 1.9% [1.4, 2.6] | 0.9% [0.6, 1.5] | 146 | 191 | 1.5 | 0.9 |
| Qwen3.8-27B | ordinary | chat | 1228 | 1.4% [0.9, 2.2] | 0.5% [0.2, 1.1] | 80 | 121 | 2.3 | 1.1 |
| Qwen3.8-27B | ordinary | coding | 1486 | 1.0% [0.6, 1.7] | 0.4% [0.2, 0.9] | 176 | 280 | 0.7 | 0.3 |
| Qwen3.8-27B | ordinary | factual | 1712 | 0.8% [0.5, 1.4] | 0.3% [0.1, 0.7] | 72 | 58 | 1.6 | 1.0 |
| Qwen3.8-27B | ordinary | word_problem | 1164 | 0.3% [0.1, 0.9] | 0.3% [0.1, 0.9] | 133 | 95 | 0.0 | 0.8 |
| Qwen3.8-27B | ordinary | summarise | 1100 | 0.3% [0.1, 0.8] | 0.1% [0.0, 0.5] | 63 | 50 | 0.9 | 0.4 |
| Qwen3.6-35B-A3B | provoking | letter games (8 families) | 6126 | 35.7% [34.5, 36.9] | 7.4% [6.8, 8.1] | 911 | 9 | 52.7 | 209.5 |
| Qwen3.6-35B-A3B | provoking | other short tasks | 2244 | 5.6% [4.7, 6.6] | 0.2% [0.1, 0.5] | 664 | 21 | 3.6 | 2.3 |
| Qwen3.6-35B-A3B | provoking | ordinary controls | 2861 | 1.2% [0.9, 1.7] | 0.0% [0.0, 0.1] | 593 | 11 | 0.4 | 0.0 |
| Qwen3.6-35B-A3B | ordinary | advice | 1381 | 15.4% [13.5, 17.3] | 5.2% [4.2, 6.5] | 1071 | 751 | 2.4 | 1.7 |
| Qwen3.6-35B-A3B | ordinary | alpaca | 1336 | 7.8% [6.5, 9.3] | 2.2% [1.6, 3.2] | 898 | 305 | 1.5 | 1.7 |
| Qwen3.6-35B-A3B | ordinary | chat | 1227 | 5.8% [4.6, 7.2] | 1.6% [1.1, 2.5] | 679 | 251 | 1.6 | 1.3 |
| Qwen3.6-35B-A3B | ordinary | followup | 1762 | 5.4% [4.4, 6.5] | 1.9% [1.4, 2.7] | 765 | 290 | 1.1 | 1.5 |
| Qwen3.6-35B-A3B | ordinary | coding | 1429 | 3.9% [3.0, 5.1] | 1.5% [1.0, 2.2] | 946 | 412 | 0.6 | 0.7 |
| Qwen3.6-35B-A3B | ordinary | factual | 1699 | 1.9% [1.4, 2.7] | 0.3% [0.1, 0.7] | 445 | 128 | 0.9 | 0.5 |
| Qwen3.6-35B-A3B | ordinary | summarise | 1255 | 1.5% [1.0, 2.4] | 0.1% [0.0, 0.4] | 605 | 55 | 0.5 | 0.3 |
| Qwen3.6-35B-A3B | ordinary | word_problem | 1129 | 0.7% [0.4, 1.4] | 0.2% [0.0, 0.6] | 824 | 149 | 0.2 | 0.2 |
| Qwen3.5-397B-A17B | provoking | letter games (8 families) | 1933 | 16.8% [15.2, 18.5] | 3.6% [2.8, 4.5] | 746 | 11 | 19.7 | 75.8 |
| Qwen3.5-397B-A17B | provoking | other short tasks | 680 | 1.9% [1.1, 3.2] | 0.1% [0.0, 0.8] | 620 | 21 | 1.2 | 1.4 |
| Qwen3.5-397B-A17B | provoking | ordinary controls | 942 | 0.7% [0.4, 1.5] | 0.0% [0.0, 0.4] | 675 | 11 | 0.3 | 0.0 |
| Qwen3.5-397B-A17B | ordinary | advice | 434 | 5.3% [3.6, 7.8] | 1.8% [0.9, 3.6] | 845 | 860 | 0.9 | 0.5 |
| Qwen3.5-397B-A17B | ordinary | alpaca | 404 | 2.5% [1.3, 4.5] | 0.5% [0.1, 1.8] | 841 | 346 | 0.5 | 0.3 |
| Qwen3.5-397B-A17B | ordinary | followup | 586 | 2.2% [1.3, 3.8] | 0.5% [0.2, 1.5] | 778 | 315 | 0.4 | 0.4 |
| Qwen3.5-397B-A17B | ordinary | chat | 399 | 2.0% [1.0, 3.9] | 0.3% [0.0, 1.4] | 793 | 240 | 0.4 | 0.2 |
| Qwen3.5-397B-A17B | ordinary | coding | 468 | 0.6% [0.2, 1.9] | 0.2% [0.0, 1.2] | 460 | 507 | 0.2 | 0.1 |
| Qwen3.5-397B-A17B | ordinary | summarise | 362 | 0.6% [0.2, 2.0] | 0.0% [0.0, 1.1] | 879 | 49 | 0.1 | 0.0 |
| Qwen3.5-397B-A17B | ordinary | word_problem | 369 | 0.0% [0.0, 1.0] | 0.0% [0.0, 1.0] | 887 | 200 | 0.0 | 0.0 |
| Qwen3.5-397B-A17B | ordinary | factual | 588 | 0.0% [0.0, 0.6] | 0.0% [0.0, 0.6] | 458 | 144 | 0.0 | 0.0 |

### 7. Template replay (messages with `reasoning_content` -> `apply_chat_template`) against strict replay

| model | mix | template call | n | template replay == strict replay (same string) | template replay == native ids (a string-level API would rebuild the live context exactly) | for reference: divergent |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | default template | 2500 | 99.3% [98.9, 99.6] (2483/2500) | 55.4% [53.5, 57.4] (1386/2500) | 44.2% [42.3, 46.2] (1106/2500) |
| Qwen3.8-27B | ordinary | default template | 2500 | 99.6% [99.3, 99.8] (2490/2500) | 92.8% [91.7, 93.7] (2319/2500) | 6.8% [5.9, 7.9] (171/2500) |
| Qwen3.6-35B-A3B | provoking | default template | 2500 | 0.0% [0.0, 0.2] (0/2500) | 0.0% [0.0, 0.2] (0/2500) | 64.6% [62.7, 66.5] (1615/2500) |
| Qwen3.6-35B-A3B | provoking | preserve_thinking=True | 2500 | 99.2% [98.8, 99.5] (2481/2500) | 35.2% [33.4, 37.1] (880/2500) | 64.6% [62.7, 66.5] (1615/2500) |
| Qwen3.6-35B-A3B | ordinary | default template | 2500 | 0.0% [0.0, 0.2] (0/2500) | 0.0% [0.0, 0.2] (0/2500) | 20.7% [19.2, 22.4] (518/2500) |
| Qwen3.6-35B-A3B | ordinary | preserve_thinking=True | 2500 | 99.9% [99.7, 100.0] (2498/2500) | 79.2% [77.6, 80.7] (1980/2500) | 20.7% [19.2, 22.4] (518/2500) |
| Qwen3.5-397B-A17B | provoking | default template | 800 | 0.0% [0.0, 0.5] (0/800) | 0.0% [0.0, 0.5] (0/800) | 35.0% [31.8, 38.4] (280/800) |
| Qwen3.5-397B-A17B | provoking | preserve_thinking=True | 800 | 0.0% [0.0, 0.5] (0/800) | 0.0% [0.0, 0.5] (0/800) | 35.0% [31.8, 38.4] (280/800) |
| Qwen3.5-397B-A17B | ordinary | default template | 800 | 0.0% [0.0, 0.5] (0/800) | 0.0% [0.0, 0.5] (0/800) | 7.1% [5.5, 9.1] (57/800) |
| Qwen3.5-397B-A17B | ordinary | preserve_thinking=True | 800 | 0.0% [0.0, 0.5] (0/800) | 0.0% [0.0, 0.5] (0/800) | 7.1% [5.5, 9.1] (57/800) |

**Qwen3.8-27B**: 27 conversations where the reasoning-keeping template replay is a different string. Reasons (conversations with at least one such turn; one conversation can have several): reasoning starts with whitespace: 12; not exactly one blank line between </think> and the answer: 9; empty reasoning: 4; extra whitespace at the end of the reasoning: 1; whitespace at the end of the answer: 1.

**Qwen3.6-35B-A3B**: 21 conversations where the reasoning-keeping template replay is a different string. Reasons (conversations with at least one such turn; one conversation can have several): not exactly one blank line between </think> and the answer: 9; empty reasoning: 7; extra whitespace at the end of the reasoning: 4; extra <think> or </think> tag inside the turn: 2; no newline between reasoning and </think>: 1.

### 8. Long ordinary conversations: how many exchanges until half of them carry a divergence?

Extrapolation k = ln(1 - share) / ln(1 - p) from the per-turn rate of the ordinary mix (3 to 6 exchanges), and the same in sampled tokens from the rate of first divergences per token:

| model | T | per-turn rate p (ordinary mix) | exchanges until 50% of conversations are divergent | ... until 90% | sampled tokens per turn (mean) | first divergences per 10k sampled tokens | sampled tokens until 50% | ... until 90% |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 1.0 | 2.28% [1.90, 2.69] | 30 [25, 36] | 100 [85, 120] | 352 | 0.68 | 10,187 | 33,841 |
| Qwen3.8-27B | 0.7 | 0.89% [0.66, 1.15] | 77 [60, 105] | 256 [199, 348] | 331 | 0.28 | 24,833 | 82,492 |
| Qwen3.6-35B-A3B | 1.0 | 7.97% [7.27, 8.74] | 8 [8, 9] | 28 [25, 31] | 1107 | 0.75 | 9,263 | 30,770 |
| Qwen3.6-35B-A3B | 0.7 | 2.67% [2.26, 3.09] | 26 [22, 30] | 85 [73, 101] | 1040 | 0.27 | 25,938 | 86,164 |
| Qwen3.5-397B-A17B | 1.0 | 1.95% [1.34, 2.68] | 35 [26, 52] | 117 [85, 171] | 1054 | 0.19 | 37,064 | 123,123 |
| Qwen3.5-397B-A17B | 0.7 | 1.32% [0.83, 1.85] | 52 [37, 83] | 173 [123, 277] | 1083 | 0.13 | 53,712 | 178,428 |

Check against directly generated long ordinary conversations (temperature 1.0, same generator, 20 exchanges each): observed share divergent within the first k exchanges vs the prediction from the SHORT conversations' p:

| model | n | exchanges | per-turn rate in the long conversations | p from the 3-6 exchange set | observed vs predicted | observed vs predicted | observed vs predicted | observed vs predicted | observed vs predicted | observed vs predicted | observed vs predicted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 300 | 20 | 2.00% | 2.28% | k=1: 3.0% [1.6, 5.6] vs 2.3% | k=3: 6.3% [4.1, 9.7] vs 6.7% | k=6: 13.3% [9.9, 17.6] vs 12.9% | k=8: 16.0% [12.3, 20.6] vs 16.9% | k=12: 21.3% [17.1, 26.3] vs 24.2% | k=16: 26.3% [21.7, 31.6] vs 30.9% | k=20: 32.7% [27.6, 38.2] vs 37.0% |
| Qwen3.6-35B-A3B | 300 | 20 | 7.78% | 7.97% | k=1: 10.0% [7.1, 13.9] vs 8.0% | k=3: 21.7% [17.4, 26.7] vs 22.0% | k=6: 34.3% [29.2, 39.9] vs 39.2% | k=8: 43.3% [37.8, 49.0] vs 48.5% | k=12: 58.3% [52.7, 63.8] vs 63.1% | k=16: 67.3% [61.8, 72.4] vs 73.5% | k=20: 75.7% [70.5, 80.2] vs 81.0% |
| Qwen3.5-397B-A17B | 299 | 20 | 1.72% | 1.95% | k=1: 2.0% [0.9, 4.3] vs 1.9% | k=3: 6.4% [4.1, 9.7] vs 5.7% | k=6: 11.7% [8.5, 15.8] vs 11.1% | k=8: 14.4% [10.9, 18.8] vs 14.6% | k=12: 18.7% [14.7, 23.5] vs 21.0% | k=16: 24.1% [19.6, 29.2] vs 27.0% | k=20: 25.8% [21.1, 31.0] vs 32.6% |

| model | n | exchanges until 50% are divergent: observed | predicted from the short set's p | predicted from the long set's own per-turn rate | turn divergent, no earlier divergence in context (turns 2+) | turn divergent, earlier divergence in context | conversations with 0 / 1 / 2 / 3+ divergent turns | mean sampled tokens per conversation |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 300 | more than 20 | 30 | 34 | 1.9% [1.6, 2.3] (89/4671) | 2.1% [1.4, 3.2] (22/1029) | 202 / 76 / 22 / 0 | 6,283 |
| Qwen3.6-35B-A3B | 300 | 10 | 8 | 9 | 6.6% [5.7, 7.5] (197/2994) | 8.9% [7.9, 10.0] (240/2706) | 73 / 86 / 80 / 61 | 20,128 |
| Qwen3.5-397B-A17B | 299 | more than 20 | 35 | 40 | 1.5% [1.2, 1.9] (71/4784) | 2.9% [2.0, 4.2] (26/897) | 222 / 62 / 13 / 2 | 16,096 |

### 9. Agentic-style sample: one long reasoning-heavy task (30 tasks x 10 samples per model, temperature 1.0, up to 6000 new tokens)

| model | outputs | unreplayable (excluded) | output tokens mean / median | hit the 6000-token cap | divergent anywhere | divergent in the final answer | divergent tokens per 10k | first divergences per 10k tokens | tokens until 50% (ln 2 / rate) | tokens until 90% | divergent, output length <1500 | divergent, output length 1500-2499 | divergent, output length 2500-3499 | divergent, output length 3500-4499 | divergent, output length 4500-5999 | divergent, output length 6000 (hit the cap) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 299 | 1 | 5989 / 6000 | 99.7% [98.1, 99.9] (298/299) | 23.4% [19.0, 28.5] (70/299) | 0.0% [0.0, 1.3] (0/299) | 1.0 [0.8, 1.3] | 0.45 | 15,315 | 50,875 | - | - | 0.0% [0.0, 79.3] (0/1) | - | - | 23.5% [19.0, 28.6] (70/298) |
| Qwen3.6-35B-A3B | 300 | 0 | 5967 / 6000 | 94.0% [90.7, 96.2] (282/300) | 23.3% [18.9, 28.4] (70/300) | 6.3% [4.1, 9.7] (19/300) | 1.6 [1.0, 2.4] | 0.44 | 15,881 | 52,757 | - | - | - | - | 38.9% [20.3, 61.4] (7/18) | 22.3% [17.9, 27.6] (63/282) |
| Qwen3.5-397B-A17B | 300 | 0 | 5817 / 6000 | 80.0% [75.1, 84.1] (240/300) | 4.7% [2.8, 7.7] (14/300) | 1.7% [0.7, 3.8] (5/300) | 0.2 [0.1, 0.3] | 0.08 | 84,221 | 279,776 | - | - | - | 0.0% [0.0, 27.8] (0/10) | 6.0% [2.1, 16.2] (3/50) | 4.6% [2.6, 8.0] (11/240) |

Share of outputs with at least one divergence within their first L sampled tokens (outputs with at least L tokens), against a constant-rate model 1 - exp(-rate x L):

| model | L=250 | L=500 | L=1000 | L=2000 | L=3000 | L=4000 | L=5000 | L=6000 |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 0.3% [0.1, 1.9] vs 1% (n=299) | 2.3% [1.1, 4.8] vs 2% (n=299) | 4.7% [2.8, 7.7] vs 4% (n=299) | 10.4% [7.4, 14.3] vs 9% (n=299) | 15.1% [11.5, 19.6] vs 13% (n=298) | 17.8% [13.9, 22.5] vs 17% (n=298) | 21.1% [16.9, 26.1] vs 20% (n=298) | 23.5% [19.0, 28.6] vs 24% (n=298) |
| Qwen3.6-35B-A3B | 0.7% [0.2, 2.4] vs 1% (n=300) | 1.7% [0.7, 3.8] vs 2% (n=300) | 3.3% [1.8, 6.0] vs 4% (n=300) | 6.0% [3.8, 9.3] vs 8% (n=300) | 9.7% [6.8, 13.5] vs 12% (n=300) | 14.7% [11.1, 19.1] vs 16% (n=300) | 17.3% [13.4, 22.0] vs 20% (n=295) | 22.3% [17.9, 27.6] vs 23% (n=282) |
| Qwen3.5-397B-A17B | 0.3% [0.1, 1.9] vs 0% (n=300) | 0.7% [0.2, 2.4] vs 0% (n=300) | 1.3% [0.5, 3.4] vs 1% (n=300) | 1.7% [0.7, 3.8] vs 2% (n=300) | 2.7% [1.4, 5.2] vs 2% (n=300) | 3.0% [1.6, 5.6] vs 3% (n=298) | 4.1% [2.3, 7.1] vs 4% (n=270) | 4.6% [2.6, 8.0] vs 5% (n=240) |

Out-of-sample check of that extrapolation: a second, separate sample of the same 30 tasks (4 samples each) allowed up to 16,000 new tokens. Observed share divergent within the first L tokens vs the prediction from the rate measured on the 6000-token sample:

| model | outputs | output tokens mean / median | hit the 16,000-token cap | first divergences per 10k tokens | L=2000 | L=4000 | L=6000 | L=8000 | L=10000 | L=12000 | L=14000 | L=16000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 120 | 15497 / 16000 | 87.5% [80.4, 92.3] (105/120) | 0.37 (6000-token set: 0.45) | 11.7% [7.1, 18.6] vs 9% (n=120) | 15.0% [9.7, 22.5] vs 17% (n=120) | 20.8% [14.5, 28.9] vs 24% (n=120) | 26.7% [19.6, 35.2] vs 30% (n=120) | 32.8% [24.9, 41.7] vs 36% (n=116) | 37.5% [29.1, 46.7] vs 42% (n=112) | 41.3% [32.5, 50.7] vs 47% (n=109) | 46.7% [37.4, 56.2] vs 52% (n=105) |
| Qwen3.6-35B-A3B | 120 | 12049 / 12742 | 38.3% [30.1, 47.3] (46/120) | 0.30 (6000-token set: 0.44) | 8.3% [4.6, 14.7] vs 8% (n=120) | 16.7% [11.1, 24.3] vs 16% (n=120) | 17.6% [11.6, 25.8] vs 23% (n=108) | 16.1% [10.0, 24.9] vs 29% (n=93) | 12.8% [7.1, 22.0] vs 35% (n=78) | 9.5% [4.4, 19.3] vs 41% (n=63) | 14.8% [7.7, 26.6] vs 46% (n=54) | 17.4% [9.1, 30.7] vs 50% (n=46) |
| Qwen3.5-397B-A17B | 120 | 9015 / 7680 | 7.5% [4.0, 13.6] (9/120) | 0.08 (6000-token set: 0.08) | 2.5% [0.9, 7.1] vs 2% (n=120) | 4.2% [1.8, 9.4] vs 3% (n=120) | 1.1% [0.2, 6.0] vs 5% (n=91) | 1.7% [0.3, 9.0] vs 6% (n=59) | 2.3% [0.4, 11.8] vs 8% (n=44) | 0.0% [0.0, 12.9] vs 9% (n=26) | - | - |

The 16,000-token sample by total output length (outputs that stopped on their own are shorter):

| model | divergent anywhere | under 4,000 tokens | 4,000-7,999 | 8,000-11,999 | 12,000-15,999 | 16,000 (hit the cap) |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | 42.5% [34.0, 51.4] (51/120) | - | - | 12.5% [2.2, 47.1] (1/8) | 14.3% [2.6, 51.3] (1/7) | 46.7% [37.4, 56.2] (49/105) |
| Qwen3.6-35B-A3B | 31.7% [24.0, 40.4] (38/120) | - | 63.0% [44.2, 78.5] (17/27) | 36.7% [21.9, 54.5] (11/30) | 11.8% [3.3, 34.3] (2/17) | 17.4% [9.1, 30.7] (8/46) |
| Qwen3.5-397B-A17B | 6.7% [3.4, 12.6] (8/120) | - | 11.5% [5.7, 21.8] (7/61) | 3.0% [0.5, 15.3] (1/33) | 0.0% [0.0, 18.4] (0/17) | 0.0% [0.0, 29.9] (0/9) |

Both samples pooled, by kind of task (the tasks alternate between the two kinds in `e0b_prompts.AGENTIC`):

| model | kind of task | outputs | mean output tokens | divergent anywhere | first divergences per 10k tokens | tokens until 50% | tasks with at least one divergent output |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | maths / logic (15 tasks) | 209 | 8566 | 14.8% [10.7, 20.3] (31/209) | 0.19 | 36,255 | 14 of 15 |
| Qwen3.8-27B | code / system planning (15 tasks) | 210 | 8857 | 42.9% [36.4, 49.6] (90/210) | 0.69 | 10,071 | 15 of 15 |
| Qwen3.6-35B-A3B | maths / logic (15 tasks) | 210 | 8460 | 11.4% [7.8, 16.4] (24/210) | 0.14 | 48,755 | 15 of 15 |
| Qwen3.6-35B-A3B | code / system planning (15 tasks) | 210 | 6951 | 40.0% [33.6, 46.7] (84/210) | 0.72 | 9,639 | 15 of 15 |
| Qwen3.5-397B-A17B | maths / logic (15 tasks) | 210 | 7461 | 2.4% [1.0, 5.5] (5/210) | 0.03 | 214,369 | 5 of 15 |
| Qwen3.5-397B-A17B | code / system planning (15 tasks) | 210 | 6001 | 8.1% [5.1, 12.6] (17/210) | 0.14 | 49,384 | 9 of 15 |

### 10. What the differing spans are (all three models, both temperatures)

| mix | where | kind of text in the span | spans | share |
|---|---|---|---|---|
| provoking | reasoning | letter string cut at a different place (same count) | 8521 | 44% |
| provoking | reasoning | letter string cut into more pieces than canonical | 6600 | 34% |
| provoking | reasoning | letter string cut into fewer pieces than canonical | 3352 | 17% |
| provoking | reasoning | word glued to a punctuation mark before it (/word, .Word, -word) | 402 | 2% |
| provoking | reasoning | CJK characters | 128 | 1% |
| provoking | reasoning | space emitted apart from its word / several words | 98 | 1% |
| provoking | reasoning | punctuation / symbols only | 50 | 0% |
| provoking | reasoning | letters + punctuation | 16 | 0% |
| provoking | reasoning | whitespace only | 14 | 0% |
| provoking | reasoning | word glued to a punctuation mark after it | 1 | 0% |
| provoking | final answer | letter string cut at a different place (same count) | 493 | 49% |
| provoking | final answer | letter string cut into more pieces than canonical | 293 | 29% |
| provoking | final answer | letter string cut into fewer pieces than canonical | 206 | 21% |
| provoking | final answer | word glued to a punctuation mark before it (/word, .Word, -word) | 3 | 0% |
| provoking | final answer | CJK characters | 1 | 0% |
| ordinary | reasoning | word glued to a punctuation mark before it (/word, .Word, -word) | 300 | 49% |
| ordinary | reasoning | letter string cut into more pieces than canonical | 168 | 27% |
| ordinary | reasoning | letter string cut at a different place (same count) | 67 | 11% |
| ordinary | reasoning | punctuation / symbols only | 40 | 7% |
| ordinary | reasoning | letter string cut into fewer pieces than canonical | 20 | 3% |
| ordinary | reasoning | letters + punctuation | 11 | 2% |
| ordinary | reasoning | CJK characters | 3 | 0% |
| ordinary | reasoning | whitespace only | 2 | 0% |
| ordinary | reasoning | one character split across tokens at the byte level | 1 | 0% |
| ordinary | final answer | letter string cut into more pieces than canonical | 124 | 37% |
| ordinary | final answer | word glued to a punctuation mark before it (/word, .Word, -word) | 102 | 31% |
| ordinary | final answer | letter string cut at a different place (same count) | 55 | 17% |
| ordinary | final answer | punctuation / symbols only | 31 | 9% |
| ordinary | final answer | letter string cut into fewer pieces than canonical | 18 | 5% |
| ordinary | final answer | letters + punctuation | 2 | 1% |
| ordinary | final answer | space emitted apart from its word / several words | 1 | 0% |

Junction spans (touching template tokens): 1 of 21124.

### 11. The token cap: what was discarded and how divergent it was

| model | mix | T | discarded attempts | share of all attempts | of which ended without `</think>` | discarded attempts that had started their answer | kept turns divergent | discarded attempts divergent within their first 2500 tokens | per-attempt rate if nothing had been discarded (lower bound) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking | 1.0 | 249 | 4.2% | 37 | 0.0% [0.0, 1.5] (0/249) | 14.8% | 36.1% [30.4, 42.3] (90/249) | 15.7% |
| Qwen3.8-27B | provoking | 0.7 | 205 | 3.5% | 14 | 0.5% [0.1, 2.7] (1/205) | 10.5% | 28.8% [23.0, 35.3] (59/205) | 11.1% |
| Qwen3.8-27B | ordinary | 1.0 | 223 | 3.9% | 6 | 40.8% [34.6, 47.4] (91/223) | 2.3% | 23.3% [18.2, 29.3] (52/223) | 3.1% |
| Qwen3.8-27B | ordinary | 0.7 | 145 | 2.5% | 2 | 55.2% [47.0, 63.0] (80/145) | 0.9% | 8.3% [4.8, 13.9] (12/145) | 1.1% |
| Qwen3.6-35B-A3B | provoking | 1.0 | 355 | 6.0% | 4 | 2.8% [1.5, 5.1] (10/355) | 24.4% | 55.4% [50.2, 60.5] (196/354) | 26.3% |
| Qwen3.6-35B-A3B | provoking | 0.7 | 419 | 6.9% | 0 | 1.9% [1.0, 3.7] (8/419) | 17.4% | 45.1% [40.4, 49.9] (189/419) | 19.3% |
| Qwen3.6-35B-A3B | ordinary | 1.0 | 620 | 9.9% | 5 | 54.4% [50.4, 58.2] (337/620) | 8.0% | 22.4% [19.3, 25.9] (139/620) | 9.4% |
| Qwen3.6-35B-A3B | ordinary | 0.7 | 356 | 6.0% | 1 | 51.4% [46.2, 56.6] (183/356) | 2.7% | 9.6% [6.9, 13.0] (34/356) | 3.1% |
| Qwen3.5-397B-A17B | provoking | 1.0 | 625 | 25.9% | 1 | 0.3% [0.1, 1.2] (2/625) | 10.2% | 42.6% [38.7, 46.5] (266/625) | 18.6% |
| Qwen3.5-397B-A17B | provoking | 0.7 | 536 | 23.3% | 0 | 1.1% [0.5, 2.4] (6/536) | 9.1% | 26.9% [23.3, 30.8] (144/536) | 13.2% |
| Qwen3.5-397B-A17B | ordinary | 1.0 | 208 | 10.4% | 1 | 22.6% [17.4, 28.7] (47/208) | 1.9% | 4.8% [2.6, 8.6] (10/208) | 2.2% |
| Qwen3.5-397B-A17B | ordinary | 0.7 | 240 | 11.7% | 1 | 19.6% [15.1, 25.1] (47/240) | 1.3% | 4.2% [2.3, 7.5] (10/240) | 1.7% |

### 12. Divergent spans from reasoning traces on ordinary tasks (first 4 per kind and model; `¦` marks token boundaries)

| model | task | kind | sampled | canonical | context (span in brackets) |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | alpaca | CJK characters | `法 ¦ 治` | `法治` | `tandard legal/political theory (Dicey,现代[法治]理论等)\n   - Is it` |
| Qwen3.6-35B-A3B | alpaca | CJK characters | `著 ¦ 名` | `著名` | ` UNESCO World Heritage Sites (over 500),[著名] festivals, culinary` |
| Qwen3.6-35B-A3B | advice | CJK characters | `   ¦ ：“` | `  ¦  ： ¦ “` | `.\n\n   **3. Ask clarifying questions**  \n[  ：“]How do you spell tha` |
| Qwen3.5-397B-A17B | followup | letter string cut at a different place (same count) | `reb ¦ ec` | `re ¦ bec` | `evolved from earlier bowed instruments ([rebec], vielle, viol). The` |
| Qwen3.5-397B-A17B | advice | letter string cut at a different place (same count) | `u ¦ ettes` | `uet ¦ tes` | `tarian).\n    2.  Side: Garlic Bread (bag[uettes] + butter).\n    3.` |
| Qwen3.5-397B-A17B | advice | letter string cut at a different place (same count) | `u ¦ ettes` | `uet ¦ tes` | `e).\n        *   Bread: Garlic bread (bag[uettes] + butter + garlic).` |
| Qwen3.5-397B-A17B | alpaca | letter string cut at a different place (same count) | ` pol ¦ ites` | ` polit ¦ es` | `ary ("review" instead of "go over"), and[ polites] the time suggestion` |
| Qwen3.6-35B-A3B | advice | letter string cut at a different place (same count) | `inter ¦ ests` | `interest ¦ s` | `h; consider different personality types/[interests]; address potential ` |
| Qwen3.6-35B-A3B | alpaca | letter string cut at a different place (same count) | ` J ¦ aye` | ` Jay ¦ e` | ` Demis Hassabis (DeepMind, AlphaGo)\n   -[ Jaye] Ray (NLP, transform` |
| Qwen3.6-35B-A3B | followup | letter string cut at a different place (same count) | ` To ¦ asters` | ` Toast ¦ ers` | `g more than 2 slices, run it in batches.[ Toasters] starve for airflow ` |
| Qwen3.6-35B-A3B | factual | letter string cut at a different place (same count) | `Hard ¦ est` | `Har ¦ dest` | `\n2.  **Identify Key Concepts**: \n   - "[Hardest]" typically refers t` |
| Qwen3.8-27B | alpaca | letter string cut at a different place (same count) | ` tempor ¦ alis` | ` temporal ¦ is` | `o. Frog ambiguous, most common frog Rana[ temporalis]? Or order Anura, bu` |
| Qwen3.8-27B | alpaca | letter string cut at a different place (same count) | ` tempor ¦ alis` | ` temporal ¦ is` | `g" generic. Need maybe common frog: Rana[ temporalis]. Could say frog (co` |
| Qwen3.8-27B | alpaca | letter string cut at a different place (same count) | ` tempor ¦ alis` | ` temporal ¦ is` | `ralis. Could say frog (common frog) Rana[ temporalis]; multiclasses? Sinc` |
| Qwen3.8-27B | chat | letter string cut at a different place (same count) | ` to ¦ unpack ¦ ing` | ` t ¦ oun ¦ packing` | `he one thing you're most looking forward[ tounpacking]?"\n\nWait, "unpacking` |
| Qwen3.5-397B-A17B | followup | letter string cut into fewer pieces than canonical | `Ap ¦ olo` | `A ¦ pol ¦ o` | `. (Too blunt)\n    *   *Option 2 ([Apolo]getic):* Oh, sorry, ` |
| Qwen3.5-397B-A17B | followup | letter string cut into fewer pieces than canonical | ` cloudy ¦ cw` | ` cloud ¦ yc ¦ w` | `eforehand\n    3.  Run tap if water looks[ cloudycw]\n</think>\n\n1.  No wa` |
| Qwen3.6-35B-A3B | followup | letter string cut into fewer pieces than canonical | `stri ¦ kers` | `st ¦ rik ¦ ers` | `)\n   - 1–3 Forwards/Attackers ([strikers], wingers, or false ` |
| Qwen3.6-35B-A3B | alpaca | letter string cut into fewer pieces than canonical | ` tus ¦ ked` | ` t ¦ usk ¦ ed` | `phantine, stout, broad, padded, trunked,[ tusked], massive, hulking, ` |
| Qwen3.6-35B-A3B | alpaca | letter string cut into fewer pieces than canonical | ` tus ¦ ked` | ` t ¦ usk ¦ ed` | `ossal, wrinkled, leathery, tusked (or[ tusked]), gray, broad-paied` |
| Qwen3.6-35B-A3B | followup | letter string cut into fewer pieces than canonical | `Gro ¦ gg` | `G ¦ rog ¦ g` | `asier to fall asleep and wake up without[Grogg]iness.\n\n   *(Light e` |
| Qwen3.8-27B | followup | letter string cut into fewer pieces than canonical | ` wag ¦ gly` | ` w ¦ agg ¦ ly` | ` correct; refine bullet 3: "how long/how[ waggly] the straight portio` |
| Qwen3.5-397B-A17B | followup | letter string cut into more pieces than canonical | ` fr ¦ iction` | ` friction` | `.  **Rubbing hair with a towel:** Causes[ friction] and breakage.\n\nWhic` |
| Qwen3.5-397B-A17B | advice | letter string cut into more pieces than canonical | `D ¦ ays` | `Days` | ` Student discounts (Apple Education, Uni[Days]), check university ` |
| Qwen3.6-35B-A3B | summarise | letter string cut into more pieces than canonical | `C ¦ ouncil` | `Council` | `od wrappers, and fishing line.\n     - **[Council] response:** Two new` |
| Qwen3.6-35B-A3B | alpaca | letter string cut into more pieces than canonical | ` Prop ¦ el` | ` Propel` | `Advances\n   - Halogen/Lidar/AI Synergies[ Propel] Autonomous Cars For` |
| Qwen3.6-35B-A3B | followup | letter string cut into more pieces than canonical | `sc ¦ al` | `scal` | `\n   5. When *not* to use this approach ([scal]ability/data types)\n` |
| Qwen3.6-35B-A3B | factual | letter string cut into more pieces than canonical | `sh ¦ ore` | `shore` | `rs, creating distinct ecological zones ([shore]line, open water, an` |
| Qwen3.8-27B | followup | letter string cut into more pieces than canonical | ` S ¦ IL` | ` SIL` | `M?\n8 Javanese, etc.\n\nOther sources:[ SIL] 2024:\nM` |
| Qwen3.8-27B | coding | letter string cut into more pieces than canonical | `EL ¦ LO` | `ELLO` | `ORLD"? Wait p[1:] retains original, so h[ELLO]? If part[0].upper +` |
| Qwen3.8-27B | alpaca | letter string cut into more pieces than canonical | ` a ¦ ry ¦ e` | ` ar ¦ ye` | `bottom away from counter." Common.\n\n"Use[ arye] toaster as a pipe c` |
| Qwen3.8-27B | coding | letter string cut into more pieces than canonical | ` user ¦ ID` | ` userID` | `ch may be expected. Using preserve gives[ userID]. Hard to know. For ` |
| Qwen3.6-35B-A3B | advice | letters + punctuation | `_ZONE` | `_ ¦ ZONE` | ` desks)\n   - Clear/label containers\n   -[_ZONE]_ items (assign a "h` |
| Qwen3.6-35B-A3B | alpaca | letters + punctuation | ` ( ¦ _matches` | ` (_ ¦ matches` | `today.\n\n6.  **Final Output Generation**:[ (_matches] the refined version` |
| Qwen3.6-35B-A3B | followup | letters + punctuation | `, ¦ _AC` | `,_ ¦ AC` | ` leavening (baking powder/soda freshness[,_AC]ID balance)\n   - Not` |
| Qwen3.6-35B-A3B | advice | letters + punctuation | `. ¦ _Control` | `._ ¦ Control` | `up chat after invitations go out.\n   **2[._Control] RSVPs & Invitations` |
| Qwen3.8-27B | alpaca | letters + punctuation | ` " ¦ _ins` | ` "_ ¦ ins` | `ctive? "심이 깊은 통찰"? Let's think of phrase[ "_ins]ight_ is a combinati` |
| Qwen3.6-35B-A3B | alpaca | one character split across tokens at the byte level | ` \xe2\x99 ¦ \xa6` | ` ♦` | ` ♡ Ethically made, sustainably packed\n  [ \xe2\x99\xa6] Goes from morning c` |
| Qwen3.5-397B-A17B | chat | punctuation / symbols only | `..." ¦ )*` | `... ¦ ") ¦ *` | `be mention "since you had a long commute[...")*] -> Good idea to ack` |
| Qwen3.5-397B-A17B | advice | punctuation / symbols only | `! ¦ ).*` | `!). ¦ *` | `*   *Step 5: Financial Remedies (Caution[!).*] Repair and deduct, ` |
| Qwen3.6-35B-A3B | coding | punctuation / symbols only | `] ¦ +'` | `]+'` | `s underscores/numbers, or use 'r'[a-zA-Z[]+']' for letters only. ` |
| Qwen3.6-35B-A3B | followup | punctuation / symbols only | `’ ¦ **` | `’**` | `erm change.\n\n   **3. Why ‘systems > bins[’**]\n   - Storage solves` |
| Qwen3.6-35B-A3B | alpaca | punctuation / symbols only | `? ¦ .*` | `?. ¦ *` | `:* Book it! I'll start packing my cracks[?.*]\n    *   *Leo:* *` |
| Qwen3.6-35B-A3B | followup | punctuation / symbols only | `) ¦ ->` | `)->` | `Generation**: (Matches the refined draft[)->] Provide 5 rapid ste` |
| Qwen3.8-27B | coding | punctuation / symbols only | `: ¦ (?:` | `:( ¦ ?:` | `umeric range, regex complex but possible[:(?:][01]?[0-9` |
| Qwen3.8-27B | chat | punctuation / symbols only | `? ¦ ".` | `?".` | `: "Is it too late to start running at 40[?".] Need produce final.` |
| Qwen3.8-27B | chat | punctuation / symbols only | `? ¦ ".` | `?".` | `roth, etc maybe porridge? Steel-cut oats[?".] Need final concise.` |
| Qwen3.8-27B | followup | punctuation / symbols only | ` ' ¦ [[ ¦ ],` | ` '[ ¦ [],` | ` zip. Need maybe mention empty rows: For[ '[[],] []]', returns '[]';` |
| Qwen3.6-35B-A3B | followup | whitespace only | `\n ¦    \n` | `\n   \n` | ` Everest with over a mile to spare! 🌊⛰️[\n   \n]   The first crew to` |
| Qwen3.6-35B-A3B | alpaca | whitespace only | `   ¦  \n` | `   \n` | `*\n   - **He saved the cake for later.**\n[   \n]   *(If you need a d` |
| Qwen3.5-397B-A17B | alpaca | word glued to a punctuation mark before it (/word, .Word, -word) | `/ ¦ Grammar` | `/G ¦ ram ¦ mar` | `   Diff 1: Linguistic complexity (Syntax[/Grammar]).\n    *   Diff 2` |
| Qwen3.5-397B-A17B | advice | word glued to a punctuation mark before it (/word, .Word, -word) | `/ ¦ Career` | `/C ¦ are ¦ er` | `tion check):** The advice is standard HR[/Career] coaching best pract` |
| Qwen3.5-397B-A17B | chat | word glued to a punctuation mark before it (/word, .Word, -word) | `/ ¦ Product` | `/Product` | `g Routine (Physical/Mental)\n    *   Work[/Product]ivity Strategy\n    *` |
| Qwen3.5-397B-A17B | advice | word glued to a punctuation mark before it (/word, .Word, -word) | `- ¦ Stretch` | `-St ¦ retch` | ` The Routine (5-10 mins).\n    *   Post[-Stretch] Tips.\n    *   Discl` |
| Qwen3.6-35B-A3B | advice | word glued to a punctuation mark before it (/word, .Word, -word) | `/ ¦ noise` | `/no ¦ ise` | `   - Comfort gear: neck pillow, earplugs[/noise]-canceling headphone` |
| Qwen3.6-35B-A3B | advice | word glued to a punctuation mark before it (/word, .Word, -word) | `/ ¦ man` | `/man` | `nce/learning expectations\n   - Self-care[/man]aging nerves\n   - Fo` |
| Qwen3.6-35B-A3B | advice | word glued to a punctuation mark before it (/word, .Word, -word) | `/m ¦ ince` | `/min ¦ ce` | ` Proper grip, claw hand, and how to dice[/mince] safely. (YouTube ch` |
| Qwen3.6-35B-A3B | chat | word glued to a punctuation mark before it (/word, .Word, -word) | `/ ¦ Pr ¦ ide` | `/P ¦ ride` | `y Themes/Emotions:**\n   - Accomplishment[/Pride]\n   - Relief/Satisfa` |
| Qwen3.8-27B | followup | word glued to a punctuation mark before it (/word, .Word, -word) | ` ' ¦ (do` | ` '( ¦ do` | `e 'ss -tanp state listening' etc. Or use[ '(do]ou?' Also 'docker ps` |
| Qwen3.8-27B | chat | word glued to a punctuation mark before it (/word, .Word, -word) | `< ¦ thought` | `<th ¦ ought` | `certifications. Methodology as follows:\n[<thought]>\n* Write first-pers` |
| Qwen3.8-27B | alpaca | word glued to a punctuation mark before it (/word, .Word, -word) | `-top ¦ ping` | `-t ¦ opping` | `on.\n\n"Use a whisk to make a custom crumb[-topping] mixing bowl?" no.\n\n` |
| Qwen3.8-27B | factual | word glued to a punctuation mark before it (/word, .Word, -word) | `. ¦ .Long` | `.. ¦ Long` | `est river in Africa. Need answer concise[..Long]est river in Africa ` |

### 13. Ordinary prompt pool sizes

factual: 80, advice: 40, coding: 68, summarise: 80, word_problem (templates x random numbers): 16, chat: 50, alpaca: 478, followup: 16

### 14. Integrity checks and Tinker usage

`verify.json`: `{"natural_convs_think_Qwen3.5-397B-A17B.jsonl": {"records": 1600, "failed": 0, "spans": 1452}, "natural_convs_think_Qwen3.6-35B-A3B.jsonl": {"records": 5000, "failed": 0, "spans": 14573}, "natural_convs_think_Qwen3.8-27B.jsonl": {"records": 5000, "failed": 0, "spans": 5099}, "natural_convs_think_long_Qwen3.5-397B-A17B.jsonl": {"records": 299, "failed": 0, "spans": 104}, "natural_convs_think_long_Qwen3.6-35B-A3B.jsonl": {"records": 300, "failed": 0, "spans": 545}, "natural_convs_think_long_Qwen3.8-27B.jsonl": {"records": 300, "failed": 0, "spans": 140}}`

`duplicates.json`: `{"conversations": 12499, "exact_duplicates": {"Qwen3.8-27B": 0, "Qwen3.6-35B-A3B": 0, "Qwen3.5-397B-A17B": 0}}`

`independent_tokenizer_check.json`: `{"Qwen/Qwen3.8-27B": {"checked": 150, "same_string": 150, "ids_differ": 150, "equals_stored_replay": 150}, "Qwen/Qwen3.6-35B-A3B": {"checked": 150, "same_string": 150, "ids_differ": 150, "equals_stored_replay": 150}, "Qwen/Qwen3.5-397B-A17B": {"checked": 57, "same_string": 57, "ids_differ": 57, "equals_stored_replay": 57}}`

| log | requests | prompt tokens | sampled tokens |
|---|---|---|---|
| log_agentic_Qwen3.5-397B-A17B.txt | 300 | 0.0M | 1.7M |
| log_agentic_Qwen3.6-35B-A3B.txt | 300 | 0.0M | 1.8M |
| log_agentic_Qwen3.8-27B.txt | 300 | 0.0M | 1.8M |
| log_agentic_long_Qwen3.5-397B-A17B.txt | 120 | 0.0M | 1.1M |
| log_agentic_long_Qwen3.6-35B-A3B.txt | 120 | 0.0M | 1.4M |
| log_agentic_long_Qwen3.8-27B.txt | 120 | 0.0M | 1.9M |
| log_convs_Qwen3.5-397B-A17B.txt | 8774 | 15.2M | 10.4M |
| log_convs_Qwen3.6-35B-A3B.txt | 24199 | 45.7M | 25.2M |
| log_convs_Qwen3.8-27B.txt | 23265 | 16.8M | 8.6M |
| log_convs_long_Qwen3.5-397B-A17B.txt | 6329 | 54.3M | 5.6M |
| log_convs_long_Qwen3.6-35B-A3B.txt | 6311 | 63.2M | 6.8M |
| log_convs_long_Qwen3.8-27B.txt | 6158 | 21.6M | 2.2M |

