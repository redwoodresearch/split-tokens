# E0: how often do models naturally emit non-canonical tokenisations?

Script: `experiments/e0_natural_rate.py` (stages `verify`, `sample`, `convs`, `report`). Figure:
`figures/e0_natural_rate.png`. This top part is written by hand; the tables below it are generated.

## Short answer

Yes, it happens in the wild, in every model measured, but it is concentrated in a narrow kind of
output: **unusual letter strings that the model builds piece by piece** (a word spelled backwards,
a misspelling, Pig Latin, ROT13, a made-up word, a portmanteau). There the model picks tokens left to
right and often lands on a different segmentation than the tokenizer would choose for the finished
string. On ordinary short answers it essentially never happens, and on ordinary long English prose it
is rare per token (about 2 in 10,000 tokens for the small Qwen models) although long outputs add up.
**Reasoning traces diverge far more often than final answers**, because the reasoning is long and is
where the model plays with candidate strings.

Words used: a response is *divergent* if the token ids the model sampled differ from
`encode(decode(prompt ids + sampled ids))`, the strict replay; both always decode to the identical
string (asserted for every response, at the byte level).

## What was run

- 6 models on Tinker, 112,320 sampled responses in total. `Qwen/Qwen3.8-27B` and
  `Qwen/Qwen3.6-35B-A3B`: 29,952 responses each. `Qwen/Qwen3.5-397B-A17B`,
  `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`, `deepseek-ai/DeepSeek-V4.1-Flash:peft:262144`,
  `zai-org/GLM-5.3:peft:262144`: 13,104 each.
- 936 single-turn prompts = 39 task families x 6 items x 4 answer-length / style instructions
  (`splittok/tasks.py`). Families cover letter games, spelling out letters, copying strings (rare
  words, typos, random alphanumerics, hex, base64, URLs, paths, numbers, code), CJK and mixed-script
  text, emoji / unicode, writing code, long English prose (stories, explanations, lists) and ordinary
  controls (factual questions, chit-chat, arithmetic).
- Thinking off and thinking on, temperatures 0, 0.7, 1.0, 1.3 (1 sample at 0; 5 samples per other
  temperature for the two main Qwen models, 2 for the rest). Up to 1,500 new tokens without thinking,
  4,000 with.
- The task mix is deliberately tilted towards things that might provoke splitting, so numbers "pooled
  over all families" are not rates for ordinary usage. The control and long-prose rows are the closest
  thing to ordinary usage.

## Headline numbers (temperature 1.0; all with 95% intervals in the tables below)

Share of responses with at least one divergence, pooled over the 39 families:

| model | thinking off: final answer | thinking on: final answer | thinking on: reasoning trace |
|---|---|---|---|
| Qwen3.8-27B | 2.9% (137/4666) | 1.6% (72/4388) | 10.5% (491/4673) |
| Qwen3.6-35B-A3B | 2.4% (111/4673) | 2.1% (92/4455) | 14.4% (672/4679) |
| Qwen3.5-397B-A17B | 0.9% (17/1871) | 1.1% (17/1523) | 8.7% (163/1872) |
| Nemotron-3-Ultra-550B | 1.5% (29/1872) | 1.6% (28/1792) | 2.8% (53/1872) |
| DeepSeek-V4.1-Flash | 0.5% (9/1871) | 0.5% (9/1841) | 1.3% (25/1872) |
| GLM-5.3 | 1.4% (26/1867) | 0.3% (6/1821) | 4.9% (91/1868) |

By kind of task (temperatures 0.7 and 1.0 pooled, thinking off, final answers; table 2 has every
model and the per-token rates):

- **Ordinary short Q&A / chit-chat / arithmetic: 0 divergent answers in 2,591** across the six models
  (0/720 for each small Qwen: upper 95% bound 0.5%).
- **Copying a given string** (random strings, hex, base64, URLs, paths, numbers, code, typos): 3 in
  9,502. **Spelling a word out with hyphens / spaces / commas**: 3 in 2,592. The letter-by-letter
  pattern the project first imagined (`a|-p|-p|-l|-e`) is not where this happens: models spell and
  copy canonically.
- **Letter games: 6.3% (Qwen3.8), 6.0% (Qwen3.6), 5.5% (Nemotron), 3.3% (Qwen3.5-397B), 3.2% (GLM),
  1.6% (DeepSeek) of answers**; in these short answers that is about 0.2% to 2% of all answer tokens
  (23 to 209 tokens per 10,000 lie inside a differing span).
- **Long English prose**: 4.4% (Qwen3.8) and 5.0% (Qwen3.6) of long answers contain at least one
  divergence, 7.0% for GLM, 1% or less for Qwen3.5-397B, Nemotron and DeepSeek. Per token it is small:
  2.0 and 2.5 per 10,000 answer tokens for the small Qwens, 0.2 to 0.4 for the three large models.
- **Code**: 3 divergent answers in 1,727; at most 0.4 per 10,000 tokens. **CJK / mixed script**:
  0.2% to 0.7% of answers for Qwen and GLM (4 to 10 per 10,000 tokens), none for Nemotron and
  DeepSeek. **Emoji / unicode**: 7 in 1,722.

Compared with the earlier write-up (English prose about 0%, code about 0.1%, CJK about 0.6% of
tokens): prose agrees (0.002% to 0.03% of tokens here), CJK is lower here (at most 0.1% of answer
tokens) and code is much lower (at most 0.004%). Different models and prompts, so this is not a
replication failure, just a different point estimate.

## Reasoning traces (thinking on)

This is where most divergence lives. At temperature 1.0, 10.5% (Qwen3.8) and 14.4% (Qwen3.6) of all
reasoning traces contain at least one divergence, against 2 to 3% of final answers. By task group
(temperatures 0.7 and 1.0): letter games 23% (Qwen3.8), 33% (Qwen3.6), 19% (Qwen3.5-397B), 11% (GLM),
9% (Nemotron), 4% (DeepSeek) of traces; CJK tasks 20% of traces for Qwen3.6 and Qwen3.5-397B;
long-prose tasks 9 to 10% of traces for the small Qwens; ordinary controls under 1% (8 of 2,592
traces). Per token the reasoning rate is lower than the answer rate on the same tasks (letter games: 42 to
48 per 10,000 reasoning tokens for the small Qwens, against 165 to 209 per 10,000 answer tokens);
traces are simply long.
Whether this matters for replay detection depends on whether earlier reasoning stays in context:
Qwen3.8's template keeps it by default, Qwen3.6's and Qwen3.5's drop it.

## Temperature

Divergence does not need sampling noise: at temperature 0 (greedy), 0.7% (Qwen3.8), 1.8% (Qwen3.6),
1.6% (Nemotron), 1.1% (Qwen3.5-397B, GLM) and 0.3% (DeepSeek) of final answers are already
non-canonical. For Qwen3.8 the share rises with temperature (0.7% -> 1.4% -> 2.9% of answers and
4.7% -> 5.9% -> 10.5% of reasoning traces at 0 / 0.7 / 1.0). Reasoning-trace divergence also rises
for Qwen3.6 (7.3% -> 10.1% -> 14.4%) and GLM (2.1% -> 3.3% -> 4.9%); final-answer divergence is
roughly flat from 0 to 1.0 for every model except Qwen3.8. The first non-canonical token of a differing span was usually the model's confident choice:
median probability 0.99, 80% above 0.5, only 7% below 0.1 (16,802 spans). So this is mostly the
model's preferred segmentation, not a sampling accident.

At temperature 1.3 (no top-p) many responses derail into multilingual token soup: 19% / 29% of
Qwen3.8 responses (thinking off / on), 15% / 54% for Qwen3.6, 22% / 32% for GLM, under 10% for the
three large models. Soup is almost always non-canonical and often not valid UTF-8. Those responses
are excluded by a log-probability filter (see the table header) and counted separately; the filter
is a heuristic, so treat the temperature 1.3 rows as unreliable.

## What the divergences are

Among 16,802 differing spans (temperature <= 1.0, non-derailed):

- 86% are a **letter string cut at different places**, with or without its leading space, e.g. sampled
  `y|rr|b|warts` vs canonical `y|rr|bw|arts`, `ko|op` vs `koop`, `r|unch` vs `run|ch`,
  `Don|aud` vs `D|ona|ud`. The sampled side uses more tokens than the canonical side in 32% of spans,
  the same number in 49% (just a different cut), fewer in 19%.
- 9% involve CJK characters (e.g. `時|半` vs `時半`), nearly all in Qwen reasoning traces.
- 4% letters next to punctuation (`"|They` vs `"They`, `*|Mine` vs `*M|ine`), 1% punctuation only.
- Whitespace-only merges: 21 spans (0.1%). A space emitted separately from the following word: 77
  spans. Digit grouping: 1 span (GLM, whose tokenizer groups digits in threes; Qwen digits are always
  one token each, so digits cannot diverge there).
- **Boundary effects: none.** 0 of 105,434 responses had a span crossing the prompt / response
  junction (generation prompts end in a special token or a newline token that does not merge with
  ordinary text), and the end-of-turn token is special, so nothing merges across it either.

## The datasets (for the other experiments)

`data/natural_convs_Qwen3.8-27B.jsonl` (3,993 conversations) and
`data/natural_convs_Qwen3.6-35B-A3B.jsonl` (3,989): 3 to 6 exchanges each, generated live at the
token level (every user turn appended to the native ids, so history is exactly what the model
sampled), thinking off, temperature 1.0, up to 400 new tokens per turn. Each user turn is a fresh
random task: 55% from the eight families with the highest answer divergence in the census (Pig Latin,
spell backwards, ROT13, remove vowels, misspell, portmanteau, invent a word, continue a pattern), 25%
ordinary controls (factual, chit-chat), 20% any other short family.

- **19.9% [18.7, 21.1] (793/3,993) of Qwen3.8 conversations and 20.2% [19.0, 21.5] (807/3,989) of
  Qwen3.6 conversations are divergent.** That is the ceiling for any detector on this mix: on the
  other 80% native and replay ids are equal.
- The signal is small: of the divergent conversations, 72% (Qwen3.8: 586 of 793; Qwen3.6: 566 of 807)
  differ in exactly 2 sampled tokens, and 91% (732 of 793; 723 of 807) have a single divergent turn.
- Per turn: 4.8% / 5.0% of assistant turns are divergent; ordinary control turns inside these
  conversations: 0 of 4,425 (Qwen3.8) and 4 of 4,419 (Qwen3.6).
- Record fields: `id`, `model`, `conv` (`Conversation.to_dict()`: user strings + exact assistant token
  ids), `native_ids`, `replay_ids` (both rendered without a generation prompt), `divergent`,
  `n_divergent_turns`, `n_divergent_tokens`, `divergent_turns`, `spans` (sampled vs canonical pieces),
  `token_count_diff`, `turn_meta` (family, prompt, per-token logprobs, stop reason), sampling params.
  Rejected conversations (a turn hit the token limit, or no strict replay exists) are in
  `conv_rejects_<model>.jsonl` (7 and 11).
- Template replay (what an API rebuilding the prompt from strings would produce) is a separate thing:
  for Qwen3.8 it equals strict replay in 3,914 of 3,993 conversations (the rest differ by trimmed
  whitespace); for Qwen3.6 in **0 of 3,989**, because its default template deletes the empty
  `<think>\n\n</think>\n\n` block from earlier assistant turns, so the string itself changes
  (3,895 of 3,989 match if `preserve_thinking=True` is passed).

## Checks that this is real and not an artefact

- Inclusion gate per model (`verify`): `decode(encode(s)) == s` and exact byte tables on a
  multilingual / code / emoji corpus; `encode(decode(ids)) == ids` on canonical text; the chat
  template's own prompt ids are a fixed point of decode -> encode in both thinking modes (so special
  tokens, BOS and the generation prompt survive the round trip; `encode` adds no BOS / EOS); for Qwen,
  `splittok.core.native_ids` equals the chat template. All six models pass.
- Every divergent response: decoded strings and raw bytes of sampled and replay ids are identical;
  the replay is itself a fixed point of decode -> encode (checked on all 1,600 divergent dataset
  conversations and all 1,521 non-derailed divergent responses of the four other models).
- By hand, with a tokenizer loaded independently of our helpers: 9 divergent answers (3 each for
  Qwen3.8, DeepSeek, Nemotron) re-derived from the stored ids; same string, different ids, e.g.
  Qwen3.8 at temperature 0 sampled ids `[88, 616, 65, 60930]` = `y|rr|b|warts` where the tokenizer
  gives `[88, 616, 38503, 6819]` = `y|rr|bw|arts`. Canonicalising the response alone or inside its
  prompt gives the same result.
- 400 dataset records per model re-derived from `conv`: stored native ids reproduced, and the prompt
  of every turn is a prefix of the final native ids (history really is native).

## Things that bear on "does Tinker honour token ids"

- Outputs are not re-encoded: thousands of returned samples are non-canonical, and their per-token
  log-probabilities line up with the non-canonical tokens.
- Inputs (spot check, 6 divergent conversations, Qwen3.6): scoring the native ids and the replay ids
  returns log-probability lists of the two different lengths we sent (e.g. 117 vs 118), scoring the
  native ids twice gives the same total, and the log-probabilities of the *identical* tokens after the
  divergent span differ between native and replay (e.g. the same final tokens at -0.14 vs -2.37). So
  the ids we send are what the model sees, and the tokenisation measurably changes its predictions.
  This is a spot check, not a study.

## Responses with no strict replay

At temperatures <= 1.0 they are rare (26 of 78,624: 12 GLM, 8 Qwen3.8, 3 Qwen3.5-397B, 2 Qwen3.6,
1 Nemotron, 0 DeepSeek). Causes: a response cut off by the token limit in
the middle of a multi-byte character (emoji, box drawing); text that is not NFC-normalised (the Qwen
tokenizer normalises on encode); and one reproducible oddity: GLM-5.3 writes Korean 김 as the token
for its first two bytes and skips the continuation byte, with probability about 1 even at temperature
0, producing invalid UTF-8. That looks like either a model defect or a small vocabulary mismatch
between the served GLM-5.3 and the Hugging Face tokenizer, so GLM numbers carry extra uncertainty.

## Models skipped or special-cased

- `moonshotai/Kimi-K3.1-Pro:peft:262144`: tokenizer and template pass the round-trip gate (its
  tokenizer needs `trust_remote_code`, loaded at the revision the Tinker SDK pins), but Tinker returned
  only 21 responses in 13 minutes, so the run was stopped. Those 21 (none divergent) are in
  `partial/kimi_pilot_21_responses.jsonl`; no rates are reported.
- GLM-5.3 has no thinking switch in its template. "Thinking off" for GLM means the generation prompt
  plus `</think>` (how its own template renders a turn without reasoning): a prefill, not an official
  mode.
- Dropped by instruction: `openai/gpt-oss-120b`, `moonshotai/Kimi-K2.6`.

## Caveats

- Intervals treat responses as independent; responses to the same prompt are correlated, so they are
  too narrow, especially per family (6 items each).
- Thinking-on "final answer" rates are over responses that reached an answer within 4,000 tokens
  (19% of Qwen3.5-397B's thinking responses did not).
- "Per 10,000 tokens" counts sampled tokens inside differing spans (typically 2 or 3 per divergence).
- The full per-response records (ids and logprobs of all 112,320 responses, 1.3 GB) are local only:
  `results/e0_natural_rate/samples_<model>.jsonl(.gz)` is git-ignored. In git: `responses.csv.gz` (one
  light row per response; reproduces every table), `divergent_<model>.jsonl.gz` (full records of every
  divergent or unreplayable non-derailed response), `rates_by_family.csv`.


## Tables (generated by `experiments/e0_natural_rate.py report`)

Unless said otherwise, responses that cannot be strictly replayed (invalid UTF-8 / non-NFC) and 'derailed' responses (some 30-token window with mean log-prob < -6.0: high-temperature token soup) are excluded and counted in their own columns. 'Share' = share of responses with at least one divergence (95% Wilson interval; responses to the same prompt are not independent, so intervals are somewhat too narrow). 'per 10k' = sampled tokens inside a differing span per 10,000 sampled tokens of that kind (95% bootstrap over responses). 'Final answer' excludes reasoning; with thinking on it is computed over responses that reached an answer.

### 1. All 39 task families pooled, by model x thinking x temperature

| model | thinking | T | responses | derailed | unreplayable | hit max tokens | share: final answer | share: reasoning | share: anywhere | per 10k answer tokens | per 10k reasoning tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | off | 0.0 | 936 | 0 | 0 | 6 | 0.7% [0.4, 1.5] (7/936) | - | 0.7% [0.4, 1.5] (7/936) | 3.9 [1.0, 8.0] | - |
| Qwen3.8-27B | off | 0.7 | 4680 | 0 | 0 | 28 | 1.4% [1.1, 1.8] (65/4680) | - | 1.4% [1.1, 1.8] (65/4680) | 6.0 [4.4, 7.7] | - |
| Qwen3.8-27B | off | 1.0 | 4680 | 13 | 1 | 41 | 2.9% [2.5, 3.5] (137/4666) | - | 2.9% [2.5, 3.5] (137/4666) | 11.3 [9.3, 13.5] | - |
| Qwen3.8-27B | off | 1.3 | 4680 | 870 | 177 | 0 | 2.7% [2.2, 3.2] (101/3808) | - | 2.7% [2.2, 3.2] (101/3808) | 35.0 [27.1, 43.3] | - |
| Qwen3.8-27B | on | 0.0 | 936 | 0 | 0 | 46 | 1.1% [0.6, 2.0] (10/896) | 4.7% [3.5, 6.3] (44/936) | 4.9% [3.7, 6.5] (46/936) | 6.0 [2.7, 10.2] | 14.6 [6.1, 27.0] |
| Qwen3.8-27B | on | 0.7 | 4680 | 0 | 0 | 251 | 1.2% [0.9, 1.6] (55/4458) | 5.9% [5.3, 6.7] (278/4680) | 6.0% [5.4, 6.7] (281/4680) | 5.9 [4.1, 8.0] | 10.4 [7.8, 13.6] |
| Qwen3.8-27B | on | 1.0 | 4680 | 0 | 7 | 301 | 1.6% [1.3, 2.1] (72/4388) | 10.5% [9.7, 11.4] (491/4673) | 10.6% [9.8, 11.5] (496/4673) | 9.6 [7.1, 12.4] | 13.3 [11.1, 15.4] |
| Qwen3.8-27B | on | 1.3 | 4680 | 1376 | 1057 | 0 | 0.9% [0.6, 1.3] (29/3288) | 7.9% [7.0, 8.9] (261/3301) | 7.9% [7.1, 8.9] (262/3301) | 11.1 [7.3, 15.7] | 16.4 [13.9, 19.2] |
| Qwen3.6-35B-A3B | off | 0.0 | 936 | 0 | 0 | 11 | 1.8% [1.1, 2.9] (17/936) | - | 1.8% [1.1, 2.9] (17/936) | 9.6 [3.6, 17.7] | - |
| Qwen3.6-35B-A3B | off | 0.7 | 4680 | 0 | 0 | 33 | 1.8% [1.5, 2.3] (86/4680) | - | 1.8% [1.5, 2.3] (86/4680) | 7.8 [6.2, 9.7] | - |
| Qwen3.6-35B-A3B | off | 1.0 | 4680 | 7 | 0 | 30 | 2.4% [2.0, 2.9] (111/4673) | - | 2.4% [2.0, 2.9] (111/4673) | 9.2 [7.1, 11.3] | - |
| Qwen3.6-35B-A3B | off | 1.3 | 4680 | 694 | 178 | 0 | 2.7% [2.2, 3.2] (106/3984) | - | 2.7% [2.2, 3.2] (106/3984) | 26.7 [21.9, 32.1] | - |
| Qwen3.6-35B-A3B | on | 0.0 | 936 | 0 | 0 | 64 | 1.2% [0.7, 2.2] (11/880) | 7.3% [5.8, 9.1] (68/936) | 7.4% [5.9, 9.2] (69/936) | 5.4 [2.4, 9.5] | 17.6 [9.5, 26.9] |
| Qwen3.6-35B-A3B | on | 0.7 | 4680 | 0 | 1 | 289 | 1.7% [1.3, 2.1] (74/4445) | 10.1% [9.3, 11.0] (473/4679) | 10.3% [9.4, 11.2] (481/4679) | 7.1 [5.1, 8.8] | 15.7 [12.8, 18.8] |
| Qwen3.6-35B-A3B | on | 1.0 | 4680 | 0 | 1 | 280 | 2.1% [1.7, 2.5] (92/4455) | 14.4% [13.4, 15.4] (672/4679) | 14.6% [13.6, 15.6] (683/4679) | 9.7 [7.5, 12.3] | 15.6 [13.2, 17.9] |
| Qwen3.6-35B-A3B | on | 1.3 | 4680 | 2550 | 1585 | 1 | 0.6% [0.4, 1.1] (13/2057) | 7.9% [6.8, 9.1] (167/2122) | 8.1% [7.0, 9.3] (172/2122) | 7.1 [3.4, 11.1] | 5.2 [3.6, 7.0] |
| Qwen3.5-397B-A17B | off | 0.0 | 936 | 0 | 0 | 7 | 1.1% [0.6, 2.0] (10/936) | - | 1.1% [0.6, 2.0] (10/936) | 3.9 [1.5, 6.7] | - |
| Qwen3.5-397B-A17B | off | 0.7 | 1872 | 0 | 0 | 10 | 1.0% [0.6, 1.5] (18/1872) | - | 1.0% [0.6, 1.5] (18/1872) | 4.0 [2.1, 6.1] | - |
| Qwen3.5-397B-A17B | off | 1.0 | 1872 | 1 | 0 | 13 | 0.9% [0.6, 1.5] (17/1871) | - | 0.9% [0.6, 1.5] (17/1871) | 3.5 [1.9, 5.2] | - |
| Qwen3.5-397B-A17B | off | 1.3 | 1872 | 54 | 9 | 13 | 1.4% [1.0, 2.1] (26/1818) | - | 1.4% [1.0, 2.1] (26/1818) | 5.3 [3.5, 7.5] | - |
| Qwen3.5-397B-A17B | on | 0.0 | 936 | 0 | 2 | 193 | 0.7% [0.3, 1.6] (5/743) | 7.2% [5.7, 9.0] (67/934) | 7.3% [5.8, 9.1] (68/934) | 2.6 [0.6, 5.5] | 7.4 [4.0, 12.0] |
| Qwen3.5-397B-A17B | on | 0.7 | 1872 | 0 | 1 | 355 | 1.0% [0.6, 1.7] (16/1525) | 7.7% [6.6, 9.0] (144/1871) | 7.7% [6.6, 9.0] (145/1871) | 3.9 [2.0, 6.2] | 7.4 [4.9, 10.0] |
| Qwen3.5-397B-A17B | on | 1.0 | 1872 | 0 | 0 | 353 | 1.1% [0.7, 1.8] (17/1523) | 8.7% [7.5, 10.1] (163/1872) | 8.8% [7.6, 10.2] (165/1872) | 5.0 [2.7, 8.1] | 7.6 [5.4, 9.9] |
| Qwen3.5-397B-A17B | on | 1.3 | 1872 | 162 | 103 | 290 | 0.8% [0.4, 1.4] (11/1408) | 12.8% [11.3, 14.5] (219/1708) | 13.0% [11.5, 14.7] (222/1708) | 3.1 [1.6, 5.0] | 7.6 [5.5, 10.0] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | off | 0.0 | 936 | 0 | 0 | 12 | 1.6% [1.0, 2.6] (15/936) | - | 1.6% [1.0, 2.6] (15/936) | 6.5 [3.1, 10.5] | - |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | off | 0.7 | 1872 | 0 | 0 | 25 | 1.4% [1.0, 2.1] (27/1872) | - | 1.4% [1.0, 2.1] (27/1872) | 6.3 [3.7, 9.4] | - |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | off | 1.0 | 1872 | 0 | 0 | 26 | 1.5% [1.1, 2.2] (29/1872) | - | 1.5% [1.1, 2.2] (29/1872) | 6.2 [4.0, 9.2] | - |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | off | 1.3 | 1872 | 46 | 20 | 22 | 1.8% [1.2, 2.5] (32/1825) | - | 1.8% [1.2, 2.5] (32/1825) | 7.6 [5.2, 10.8] | - |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | on | 0.0 | 936 | 0 | 1 | 53 | 2.3% [1.5, 3.5] (20/882) | 2.8% [1.9, 4.0] (26/935) | 3.2% [2.3, 4.5] (30/935) | 10.6 [5.2, 16.7] | 16.5 [3.6, 42.3] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | on | 0.7 | 1872 | 0 | 0 | 59 | 1.7% [1.2, 2.4] (30/1814) | 2.6% [2.0, 3.4] (49/1872) | 2.8% [2.2, 3.7] (53/1872) | 7.0 [4.3, 10.2] | 6.2 [4.0, 8.5] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | on | 1.0 | 1872 | 0 | 0 | 83 | 1.6% [1.1, 2.2] (28/1792) | 2.8% [2.2, 3.7] (53/1872) | 3.0% [2.4, 3.9] (57/1872) | 6.2 [4.0, 9.6] | 5.8 [3.7, 8.0] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | on | 1.3 | 1872 | 26 | 14 | 90 | 1.8% [1.3, 2.5] (31/1748) | 9.3% [8.1, 10.7] (171/1836) | 10.0% [8.7, 11.4] (183/1836) | 6.8 [4.2, 9.8] | 8.1 [5.8, 10.7] |
| DeepSeek-V4.1-Flash | off | 0.0 | 936 | 0 | 0 | 3 | 0.3% [0.1, 0.9] (3/936) | - | 0.3% [0.1, 0.9] (3/936) | 1.4 [0.0, 3.5] | - |
| DeepSeek-V4.1-Flash | off | 0.7 | 1872 | 0 | 0 | 10 | 0.4% [0.2, 0.8] (7/1872) | - | 0.4% [0.2, 0.8] (7/1872) | 1.6 [0.6, 2.9] | - |
| DeepSeek-V4.1-Flash | off | 1.0 | 1872 | 1 | 0 | 8 | 0.5% [0.3, 0.9] (9/1871) | - | 0.5% [0.3, 0.9] (9/1871) | 2.2 [0.8, 3.8] | - |
| DeepSeek-V4.1-Flash | off | 1.3 | 1872 | 3 | 0 | 7 | 0.6% [0.3, 1.1] (11/1869) | - | 0.6% [0.3, 1.1] (11/1869) | 2.7 [1.0, 4.7] | - |
| DeepSeek-V4.1-Flash | on | 0.0 | 936 | 0 | 0 | 17 | 0.3% [0.1, 1.0] (3/922) | 0.9% [0.4, 1.7] (8/936) | 0.9% [0.4, 1.7] (8/936) | 1.3 [0.0, 3.1] | 3.3 [0.8, 6.8] |
| DeepSeek-V4.1-Flash | on | 0.7 | 1872 | 0 | 0 | 33 | 0.3% [0.1, 0.7] (6/1845) | 1.0% [0.7, 1.6] (19/1872) | 1.0% [0.7, 1.6] (19/1872) | 1.4 [0.5, 2.9] | 2.4 [1.0, 4.3] |
| DeepSeek-V4.1-Flash | on | 1.0 | 1872 | 0 | 0 | 42 | 0.5% [0.3, 0.9] (9/1841) | 1.3% [0.9, 2.0] (25/1872) | 1.3% [0.9, 2.0] (25/1872) | 2.1 [0.8, 3.5] | 3.4 [1.2, 5.9] |
| DeepSeek-V4.1-Flash | on | 1.3 | 1872 | 16 | 11 | 55 | 0.3% [0.1, 0.6] (5/1813) | 1.7% [1.2, 2.4] (32/1856) | 1.7% [1.2, 2.4] (32/1856) | 1.6 [0.3, 3.1] | 7.9 [3.0, 14.0] |
| GLM-5.3 | off | 0.0 | 936 | 0 | 0 | 14 | 1.1% [0.6, 2.0] (10/936) | - | 1.1% [0.6, 2.0] (10/936) | 3.2 [1.4, 5.4] | - |
| GLM-5.3 | off | 0.7 | 1872 | 0 | 2 | 32 | 1.6% [1.1, 2.3] (30/1870) | - | 1.6% [1.1, 2.3] (30/1870) | 5.2 [3.2, 7.1] | - |
| GLM-5.3 | off | 1.0 | 1872 | 5 | 0 | 26 | 1.4% [1.0, 2.0] (26/1867) | - | 1.4% [1.0, 2.0] (26/1867) | 4.4 [2.6, 6.7] | - |
| GLM-5.3 | off | 1.3 | 1872 | 412 | 300 | 0 | 1.4% [0.9, 2.2] (21/1460) | - | 1.4% [0.9, 2.2] (21/1460) | 13.3 [8.2, 19.4] | - |
| GLM-5.3 | on | 0.0 | 936 | 0 | 2 | 26 | 0.3% [0.1, 1.0] (3/912) | 2.1% [1.4, 3.3] (20/934) | 2.1% [1.4, 3.3] (20/934) | 1.9 [0.0, 4.1] | 3.0 [1.5, 5.0] |
| GLM-5.3 | on | 0.7 | 1872 | 0 | 4 | 51 | 0.3% [0.1, 0.6] (5/1821) | 3.3% [2.6, 4.2] (62/1868) | 3.3% [2.6, 4.2] (62/1868) | 1.4 [0.3, 2.8] | 4.5 [3.0, 6.3] |
| GLM-5.3 | on | 1.0 | 1872 | 0 | 4 | 52 | 0.3% [0.2, 0.7] (6/1821) | 4.9% [4.0, 5.9] (91/1868) | 4.9% [4.0, 5.9] (91/1868) | 1.7 [0.5, 3.2] | 4.7 [3.5, 6.5] |
| GLM-5.3 | on | 1.3 | 1872 | 592 | 527 | 0 | 0.6% [0.3, 1.2] (8/1272) | 3.5% [2.6, 4.7] (45/1276) | 3.9% [3.0, 5.1] (50/1276) | 6.9 [1.6, 12.7] | 4.9 [3.1, 6.5] |

Junction divergences (a span that merges prompt tokens with the first sampled token): 0 of 105434 responses.

### 2. By task group (temperatures 0.7 and 1.0 pooled)

| task group | model | thinking off: share of answers | thinking off: per 10k answer tokens | thinking on: share of reasoning traces | thinking on: per 10k reasoning tokens |
|---|---|---|---|---|---|
| letter games | Qwen3.8-27B | 6.3% [5.4, 7.3] (150/2393) | 208.8 [176.1, 240.7] | 23.3% [21.7, 25.0] (559/2398) | 42.2 [36.9, 49.5] |
| letter games | Qwen3.6-35B-A3B | 6.0% [5.1, 7.0] (144/2398) | 164.8 [126.2, 202.3] | 33.1% [31.2, 35.0] (793/2399) | 47.9 [42.0, 54.4] |
| letter games | Qwen3.5-397B-A17B | 3.3% [2.4, 4.7] (32/960) | 71.7 [48.5, 97.4] | 19.3% [16.9, 21.9] (185/960) | 20.7 [16.6, 25.3] |
| letter games | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 5.5% [4.2, 7.2] (53/960) | 172.2 [130.0, 222.8] | 9.1% [7.4, 11.0] (87/960) | 19.5 [14.2, 24.9] |
| letter games | DeepSeek-V4.1-Flash | 1.6% [0.9, 2.6] (15/960) | 53.0 [27.7, 80.7] | 3.9% [2.8, 5.3] (37/960) | 10.3 [5.7, 15.5] |
| letter games | GLM-5.3 | 3.2% [2.3, 4.6] (31/957) | 23.2 [14.5, 36.7] | 11.4% [9.5, 13.5] (109/960) | 21.7 [16.7, 27.4] |
| spelling out letters | Qwen3.8-27B | 0.0% [0.0, 0.5] (0/720) | 0.0 [0.0, 0.0] | 3.1% [2.0, 4.6] (22/720) | 1.9 [1.2, 2.8] |
| spelling out letters | Qwen3.6-35B-A3B | 0.3% [0.1, 1.0] (2/720) | 4.2 [0.0, 10.7] | 1.5% [0.9, 2.7] (11/720) | 0.3 [0.1, 0.5] |
| spelling out letters | Qwen3.5-397B-A17B | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] | 1.7% [0.7, 4.0] (5/288) | 0.3 [0.1, 0.5] |
| spelling out letters | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] |
| spelling out letters | DeepSeek-V4.1-Flash | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] | 0.3% [0.1, 1.9] (1/288) | 0.3 [0.0, 1.0] |
| spelling out letters | GLM-5.3 | 0.3% [0.1, 1.9] (1/288) | 3.0 [0.0, 6.7] | 0.7% [0.2, 2.5] (2/288) | 0.7 [0.0, 1.9] |
| copy a string | Qwen3.8-27B | 0.0% [0.0, 0.1] (0/2638) | 0.0 [0.0, 0.0] | 1.1% [0.8, 1.6] (29/2640) | 3.2 [1.6, 5.0] |
| copy a string | Qwen3.6-35B-A3B | 0.1% [0.0, 0.3] (2/2640) | 0.9 [0.0, 2.2] | 1.0% [0.7, 1.4] (26/2640) | 0.4 [0.2, 0.5] |
| copy a string | Qwen3.5-397B-A17B | 0.0% [0.0, 0.4] (0/1056) | 0.0 [0.0, 0.0] | 0.6% [0.3, 1.2] (6/1056) | 0.2 [0.0, 0.3] |
| copy a string | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.0% [0.0, 0.4] (0/1056) | 0.0 [0.0, 0.0] | 0.8% [0.4, 1.5] (8/1056) | 0.6 [0.2, 1.1] |
| copy a string | DeepSeek-V4.1-Flash | 0.0% [0.0, 0.4] (0/1056) | 0.0 [0.0, 0.0] | 0.1% [0.0, 0.5] (1/1056) | 0.2 [0.0, 0.6] |
| copy a string | GLM-5.3 | 0.1% [0.0, 0.5] (1/1056) | 2.4 [0.0, 7.4] | 0.5% [0.2, 1.1] (5/1056) | 0.9 [0.2, 1.8] |
| CJK / mixed script | Qwen3.8-27B | 0.2% [0.1, 0.8] (2/957) | 4.0 [0.0, 9.8] | 4.6% [3.4, 6.1] (44/960) | 4.9 [3.2, 6.9] |
| CJK / mixed script | Qwen3.6-35B-A3B | 0.7% [0.4, 1.5] (7/959) | 10.5 [4.3, 17.8] | 20.1% [17.7, 22.8] (193/960) | 6.2 [4.8, 7.8] |
| CJK / mixed script | Qwen3.5-397B-A17B | 0.3% [0.0, 1.5] (1/384) | 3.7 [0.0, 11.4] | 19.8% [16.1, 24.1] (76/384) | 14.7 [7.2, 21.6] |
| CJK / mixed script | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.0% [0.0, 1.0] (0/384) | 0.0 [0.0, 0.0] | 1.0% [0.4, 2.6] (4/384) | 0.3 [0.1, 0.7] |
| CJK / mixed script | DeepSeek-V4.1-Flash | 0.0% [0.0, 1.0] (0/384) | 0.0 [0.0, 0.0] | 0.5% [0.1, 1.9] (2/384) | 0.4 [0.0, 1.2] |
| CJK / mixed script | GLM-5.3 | 0.5% [0.1, 1.9] (2/384) | 3.5 [0.0, 9.3] | 2.9% [1.6, 5.2] (11/376) | 1.9 [0.8, 3.1] |
| emoji / unicode | Qwen3.8-27B | 0.8% [0.3, 2.1] (4/479) | 8.7 [1.7, 20.0] | 6.3% [4.5, 8.9] (30/475) | 15.4 [6.5, 27.7] |
| emoji / unicode | Qwen3.6-35B-A3B | 0.6% [0.2, 1.8] (3/477) | 4.9 [0.0, 10.0] | 4.0% [2.6, 6.1] (19/479) | 3.0 [1.0, 5.2] |
| emoji / unicode | Qwen3.5-397B-A17B | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] | 3.1% [1.4, 6.7] (6/191) | 1.0 [0.1, 2.1] |
| emoji / unicode | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] | 0.5% [0.1, 2.9] (1/192) | 0.1 [0.0, 0.5] |
| emoji / unicode | DeepSeek-V4.1-Flash | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] |
| emoji / unicode | GLM-5.3 | 0.0% [0.0, 2.0] (0/190) | 0.0 [0.0, 0.0] | 0.5% [0.1, 2.9] (1/192) | 0.2 [0.0, 0.6] |
| code | Qwen3.8-27B | 0.2% [0.0, 1.2] (1/479) | 0.3 [0.0, 1.1] | 2.1% [1.1, 3.8] (10/480) | 0.8 [0.3, 1.3] |
| code | Qwen3.6-35B-A3B | 0.2% [0.0, 1.2] (1/480) | 0.4 [0.0, 1.2] | 2.5% [1.4, 4.3] (12/480) | 0.3 [0.1, 0.5] |
| code | Qwen3.5-397B-A17B | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] | 2.1% [0.8, 5.2] (4/192) | 0.2 [0.0, 0.4] |
| code | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] |
| code | DeepSeek-V4.1-Flash | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] | 0.0% [0.0, 2.0] (0/192) | 0.0 [0.0, 0.0] |
| code | GLM-5.3 | 0.5% [0.1, 2.9] (1/192) | 0.4 [0.0, 1.3] | 2.1% [0.8, 5.2] (4/192) | 0.4 [0.0, 0.9] |
| long English prose | Qwen3.8-27B | 4.4% [3.2, 6.2] (32/720) | 2.0 [1.3, 3.0] | 9.0% [7.1, 11.3] (65/720) | 1.1 [0.8, 1.5] |
| long English prose | Qwen3.6-35B-A3B | 5.0% [3.6, 6.9] (36/719) | 2.5 [1.7, 3.6] | 10.8% [8.8, 13.3] (78/720) | 1.7 [1.1, 2.4] |
| long English prose | Qwen3.5-397B-A17B | 0.7% [0.2, 2.5] (2/288) | 0.3 [0.0, 0.7] | 5.9% [3.7, 9.2] (17/288) | 0.4 [0.2, 0.7] |
| long English prose | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 1.0% [0.4, 3.0] (3/288) | 0.4 [0.0, 0.8] | 0.7% [0.2, 2.5] (2/288) | 0.1 [0.0, 0.3] |
| long English prose | DeepSeek-V4.1-Flash | 0.3% [0.1, 1.9] (1/288) | 0.2 [0.0, 0.6] | 1.0% [0.4, 3.0] (3/288) | 0.2 [0.0, 0.4] |
| long English prose | GLM-5.3 | 7.0% [4.6, 10.6] (20/286) | 3.0 [1.7, 4.5] | 5.9% [3.7, 9.2] (17/288) | 0.6 [0.3, 0.9] |
| translate one word | Qwen3.8-27B | 5.4% [3.2, 9.0] (13/240) | 251.0 [134.1, 409.5] | 3.3% [1.7, 6.4] (8/240) | 13.4 [5.4, 23.2] |
| translate one word | Qwen3.6-35B-A3B | 0.8% [0.2, 3.0] (2/240) | 20.7 [0.0, 52.9] | 3.3% [1.7, 6.4] (8/240) | 1.6 [0.6, 2.9] |
| translate one word | Qwen3.5-397B-A17B | 0.0% [0.0, 3.8] (0/96) | 0.0 [0.0, 0.0] | 7.3% [3.6, 14.3] (7/96) | 2.0 [0.6, 4.0] |
| translate one word | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.0% [0.0, 3.8] (0/96) | 0.0 [0.0, 0.0] | 0.0% [0.0, 3.8] (0/96) | 0.0 [0.0, 0.0] |
| translate one word | DeepSeek-V4.1-Flash | 0.0% [0.0, 3.9] (0/95) | 0.0 [0.0, 0.0] | 0.0% [0.0, 3.8] (0/96) | 0.0 [0.0, 0.0] |
| translate one word | GLM-5.3 | 0.0% [0.0, 3.8] (0/96) | 0.0 [0.0, 0.0] | 4.2% [1.6, 10.2] (4/96) | 9.6 [2.3, 19.4] |
| short English Q&A (controls) | Qwen3.8-27B | 0.0% [0.0, 0.5] (0/720) | 0.0 [0.0, 0.0] | 0.3% [0.1, 1.0] (2/720) | 0.7 [0.0, 1.8] |
| short English Q&A (controls) | Qwen3.6-35B-A3B | 0.0% [0.0, 0.5] (0/720) | 0.0 [0.0, 0.0] | 0.7% [0.3, 1.6] (5/720) | 0.2 [0.0, 0.3] |
| short English Q&A (controls) | Qwen3.5-397B-A17B | 0.0% [0.0, 1.3] (0/287) | 0.0 [0.0, 0.0] | 0.3% [0.1, 1.9] (1/288) | 0.1 [0.0, 0.2] |
| short English Q&A (controls) | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] |
| short English Q&A (controls) | DeepSeek-V4.1-Flash | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] |
| short English Q&A (controls) | GLM-5.3 | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] | 0.0% [0.0, 1.3] (0/288) | 0.0 [0.0, 0.0] |

### 3. By task family at temperature 1.0 (every temperature: `rates_by_family.csv`)

**Qwen3.8-27B**

| family | thinking off: final answer | thinking on: final answer | thinking on: reasoning | thinking on: anywhere |
|---|---|---|---|---|
| invent_word | 5.8% [2.9, 11.6] (7/120) | 7.6% [4.0, 13.8] (9/119) | 43.3% [34.8, 52.3] (52/120) | 43.3% [34.8, 52.3] (52/120) |
| pig_latin | 22.9% [16.2, 31.2] (27/118) | 5.3% [2.5, 11.1] (6/113) | 41.7% [33.2, 50.6] (50/120) | 41.7% [33.2, 50.6] (50/120) |
| spell_backwards | 14.3% [9.1, 21.7] (17/119) | 14.4% [9.2, 21.9] (17/118) | 45.8% [37.2, 54.7] (55/120) | 45.8% [37.2, 54.7] (55/120) |
| portmanteau | 5.0% [2.3, 10.5] (6/120) | 4.2% [1.8, 9.4] (5/120) | 28.3% [21.0, 37.0] (34/120) | 28.3% [21.0, 37.0] (34/120) |
| misspell | 6.7% [3.4, 12.6] (8/120) | 4.2% [1.8, 9.4] (5/120) | 24.2% [17.4, 32.6] (29/120) | 24.2% [17.4, 32.6] (29/120) |
| syllables | 2.5% [0.9, 7.1] (3/120) | 0.0% [0.0, 3.9] (0/95) | 50.8% [41.9, 59.7] (60/118) | 50.8% [41.9, 59.7] (60/118) |
| rot13 | 17.8% [11.9, 25.7] (21/118) | 9.2% [5.2, 15.8] (11/119) | 25.8% [18.8, 34.3] (31/120) | 25.8% [18.8, 34.3] (31/120) |
| long_list | 7.5% [4.0, 13.6] (9/120) | 0.0% [0.0, 8.8] (0/40) | 20.8% [14.5, 28.9] (25/120) | 20.8% [14.5, 28.9] (25/120) |
| cjk_translate | 0.0% [0.0, 3.1] (0/119) | 0.0% [0.0, 3.1] (0/119) | 10.0% [5.8, 16.7] (12/120) | 10.0% [5.8, 16.7] (12/120) |
| long_story | 9.2% [5.2, 15.7] (11/120) | 5.5% [2.2, 13.3] (4/73) | 10.0% [5.8, 16.7] (12/120) | 13.3% [8.4, 20.6] (16/120) |
| cjk_write | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) | 11.7% [7.1, 18.6] (14/120) | 11.7% [7.1, 18.6] (14/120) |
| remove_vowels | 6.7% [3.4, 12.7] (8/119) | 4.2% [1.8, 9.4] (5/120) | 13.3% [8.4, 20.6] (16/120) | 13.3% [8.4, 20.6] (16/120) |
| long_explain | 3.3% [1.3, 8.3] (4/120) | 1.6% [0.3, 8.7] (1/61) | 12.5% [7.7, 19.6] (15/120) | 13.3% [8.4, 20.6] (16/120) |
| mixed_script | 0.0% [0.0, 3.2] (0/118) | 0.0% [0.0, 3.1] (0/120) | 7.5% [4.0, 13.6] (9/120) | 7.5% [4.0, 13.6] (9/120) |
| pattern | 4.2% [1.8, 9.5] (5/119) | 1.8% [0.5, 6.4] (2/110) | 8.3% [4.6, 14.7] (10/120) | 8.3% [4.6, 14.7] (10/120) |
| unicode | 2.5% [0.9, 7.2] (3/119) | 5.8% [2.7, 12.0] (6/104) | 12.2% [7.4, 19.4] (14/115) | 12.2% [7.4, 19.4] (14/115) |
| translate | 4.2% [1.8, 9.4] (5/120) | 0.0% [0.0, 3.1] (0/120) | 5.0% [2.3, 10.5] (6/120) | 5.0% [2.3, 10.5] (6/120) |
| spell_space | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.8] (0/97) | 13.3% [8.4, 20.6] (16/120) | 13.3% [8.4, 20.6] (16/120) |
| repeat_code | 0.0% [0.0, 3.1] (0/119) | 0.0% [0.0, 3.2] (0/116) | 7.5% [4.0, 13.6] (9/120) | 7.5% [4.0, 13.6] (9/120) |
| code_other | 0.0% [0.0, 3.1] (0/119) | 0.0% [0.0, 3.4] (0/110) | 3.3% [1.3, 8.3] (4/120) | 3.3% [1.3, 8.3] (4/120) |
| alt_caps_word | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 5.0% [2.3, 10.5] (6/120) | 5.0% [2.3, 10.5] (6/120) |
| repeat_cjk | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| code_python | 0.8% [0.1, 4.6] (1/120) | 0.0% [0.0, 3.2] (0/118) | 3.3% [1.3, 8.3] (4/120) | 3.3% [1.3, 8.3] (4/120) |
| spell_comma | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| repeat_typos | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.2] (0/118) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| alt_caps_copy | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.2] (0/118) | 1.7% [0.5, 5.9] (2/120) | 1.7% [0.5, 5.9] (2/120) |
| repeat_compound | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 1.7% [0.5, 5.9] (2/120) | 1.7% [0.5, 5.9] (2/120) |
| emoji | 0.8% [0.1, 4.6] (1/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| chitchat | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| repeat_url | 0.0% [0.0, 3.1] (0/119) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| spell_hyphen | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| factual | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| repeat_rare | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_path | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_base64 | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| arithmetic | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_alnum | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_number | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_hex | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |

**Qwen3.6-35B-A3B**

| family | thinking off: final answer | thinking on: final answer | thinking on: reasoning | thinking on: anywhere |
|---|---|---|---|---|
| invent_word | 4.2% [1.8, 9.4] (5/120) | 12.1% [7.1, 20.0] (12/99) | 93.3% [87.4, 96.6] (112/120) | 93.3% [87.4, 96.6] (112/120) |
| pig_latin | 10.1% [5.9, 16.8] (12/119) | 2.6% [0.9, 7.3] (3/116) | 45.8% [37.2, 54.7] (55/120) | 45.8% [37.2, 54.7] (55/120) |
| spell_backwards | 15.1% [9.8, 22.6] (18/119) | 15.8% [10.2, 23.6] (18/114) | 35.8% [27.8, 44.7] (43/120) | 35.8% [27.8, 44.7] (43/120) |
| portmanteau | 7.5% [4.0, 13.6] (9/120) | 5.0% [2.3, 10.5] (6/120) | 52.5% [43.6, 61.2] (63/120) | 52.5% [43.6, 61.2] (63/120) |
| misspell | 6.7% [3.4, 12.6] (8/120) | 8.3% [4.6, 14.7] (10/120) | 53.3% [44.4, 62.0] (64/120) | 53.3% [44.4, 62.0] (64/120) |
| syllables | 4.2% [1.8, 9.4] (5/120) | 2.8% [0.9, 7.8] (3/109) | 37.0% [28.8, 45.9] (44/119) | 37.0% [28.8, 45.9] (44/119) |
| rot13 | 4.2% [1.8, 9.4] (5/120) | 6.1% [3.0, 12.1] (7/114) | 20.8% [14.5, 28.9] (25/120) | 20.8% [14.5, 28.9] (25/120) |
| long_list | 14.3% [9.1, 21.7] (17/119) | 0.0% [0.0, 6.2] (0/58) | 22.5% [15.9, 30.8] (27/120) | 22.5% [15.9, 30.8] (27/120) |
| cjk_translate | 0.8% [0.1, 4.6] (1/120) | 0.0% [0.0, 3.2] (0/117) | 37.5% [29.4, 46.4] (45/120) | 37.5% [29.4, 46.4] (45/120) |
| long_story | 4.2% [1.8, 9.4] (5/120) | 8.0% [4.1, 15.0] (8/100) | 16.7% [11.1, 24.3] (20/120) | 20.0% [13.8, 28.0] (24/120) |
| cjk_write | 2.5% [0.9, 7.1] (3/120) | 4.3% [1.8, 9.6] (5/117) | 30.8% [23.3, 39.6] (37/120) | 30.8% [23.3, 39.6] (37/120) |
| remove_vowels | 9.2% [5.2, 15.7] (11/120) | 2.9% [1.0, 8.3] (3/102) | 18.3% [12.4, 26.2] (22/120) | 18.3% [12.4, 26.2] (22/120) |
| long_explain | 0.8% [0.1, 4.6] (1/120) | 9.8% [5.6, 16.7] (11/112) | 7.5% [4.0, 13.6] (9/120) | 13.3% [8.4, 20.6] (16/120) |
| mixed_script | 0.8% [0.1, 4.6] (1/119) | 0.0% [0.0, 3.2] (0/116) | 22.5% [15.9, 30.8] (27/120) | 22.5% [15.9, 30.8] (27/120) |
| pattern | 1.7% [0.5, 5.9] (2/120) | 2.1% [0.6, 7.2] (2/97) | 6.7% [3.4, 12.6] (8/120) | 6.7% [3.4, 12.6] (8/120) |
| unicode | 1.7% [0.5, 6.0] (2/117) | 1.7% [0.5, 6.1] (2/116) | 9.2% [5.2, 15.7] (11/120) | 9.2% [5.2, 15.7] (11/120) |
| translate | 1.7% [0.5, 5.9] (2/120) | 0.0% [0.0, 3.1] (0/120) | 4.2% [1.8, 9.4] (5/120) | 4.2% [1.8, 9.4] (5/120) |
| spell_space | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.2] (0/118) | 2.5% [0.9, 7.1] (3/120) | 2.5% [0.9, 7.1] (3/120) |
| repeat_code | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 5.8% [2.9, 11.6] (7/120) | 5.8% [2.9, 11.6] (7/120) |
| code_other | 0.8% [0.1, 4.6] (1/120) | 0.0% [0.0, 3.6] (0/102) | 6.7% [3.4, 12.6] (8/120) | 6.7% [3.4, 12.6] (8/120) |
| alt_caps_word | 0.0% [0.0, 3.1] (0/120) | 1.7% [0.5, 6.0] (2/118) | 5.8% [2.9, 11.6] (7/120) | 5.8% [2.9, 11.6] (7/120) |
| repeat_cjk | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/119) | 10.8% [6.4, 17.7] (13/120) | 10.8% [6.4, 17.7] (13/120) |
| code_python | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/119) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| spell_comma | 0.8% [0.1, 4.6] (1/120) | 0.0% [0.0, 3.1] (0/119) | 2.5% [0.9, 7.1] (3/120) | 2.5% [0.9, 7.1] (3/120) |
| repeat_typos | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 2.5% [0.9, 7.1] (3/120) | 2.5% [0.9, 7.1] (3/120) |
| alt_caps_copy | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_compound | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| emoji | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 1.7% [0.5, 5.9] (2/120) | 1.7% [0.5, 5.9] (2/120) |
| chitchat | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/119) | 1.7% [0.5, 5.9] (2/120) | 1.7% [0.5, 5.9] (2/120) |
| repeat_url | 0.8% [0.1, 4.6] (1/120) | 0.0% [0.0, 3.1] (0/120) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| spell_hyphen | 0.8% [0.1, 4.6] (1/120) | 0.0% [0.0, 3.1] (0/119) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| factual | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_rare | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_path | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| repeat_base64 | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| arithmetic | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.2] (0/115) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| repeat_alnum | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.8% [0.1, 4.6] (1/120) | 0.8% [0.1, 4.6] (1/120) |
| repeat_number | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |
| repeat_hex | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) | 0.0% [0.0, 3.1] (0/120) |

**Qwen3.5-397B-A17B**

| family | thinking off: final answer | thinking on: final answer | thinking on: reasoning | thinking on: anywhere |
|---|---|---|---|---|
| invent_word | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 17.6] (0/18) | 79.2% [65.7, 88.3] (38/48) | 79.2% [65.7, 88.3] (38/48) |
| pig_latin | 6.2% [2.1, 16.8] (3/48) | 8.7% [3.4, 20.3] (4/46) | 25.0% [14.9, 38.8] (12/48) | 25.0% [14.9, 38.8] (12/48) |
| spell_backwards | 2.1% [0.4, 10.9] (1/48) | 17.0% [8.9, 30.1] (8/47) | 35.4% [23.4, 49.6] (17/48) | 35.4% [23.4, 49.6] (17/48) |
| portmanteau | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.0] (0/44) | 27.1% [16.6, 41.0] (13/48) | 27.1% [16.6, 41.0] (13/48) |
| misspell | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 7.9] (0/45) | 20.8% [11.7, 34.3] (10/48) | 20.8% [11.7, 34.3] (10/48) |
| syllables | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 6.2% [2.1, 16.8] (3/48) | 6.2% [2.1, 16.8] (3/48) |
| rot13 | 20.8% [11.7, 34.3] (10/48) | 4.2% [1.2, 14.0] (2/48) | 6.2% [2.1, 16.8] (3/48) | 6.2% [2.1, 16.8] (3/48) |
| long_list | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 35.4] (0/7) | 6.2% [2.1, 16.8] (3/48) | 6.2% [2.1, 16.8] (3/48) |
| cjk_translate | 0.0% [0.0, 7.4] (0/48) | 4.8% [0.8, 22.7] (1/21) | 37.5% [25.2, 51.6] (18/48) | 37.5% [25.2, 51.6] (18/48) |
| long_story | 0.0% [0.0, 7.4] (0/48) | 5.3% [0.9, 24.6] (1/19) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) |
| cjk_write | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 18.4] (0/17) | 25.0% [14.9, 38.8] (12/48) | 25.0% [14.9, 38.8] (12/48) |
| remove_vowels | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.0] (0/44) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| long_explain | 0.0% [0.0, 7.4] (0/48) | 5.6% [1.0, 25.8] (1/18) | 12.5% [5.9, 24.7] (6/48) | 14.6% [7.2, 27.2] (7/48) |
| mixed_script | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 12.1] (0/28) | 16.7% [8.7, 29.6] (8/48) | 16.7% [8.7, 29.6] (8/48) |
| pattern | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.7] (0/46) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| unicode | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 14.3] (0/23) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| translate | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.6] (0/47) | 8.3% [3.3, 19.6] (4/48) | 8.3% [3.3, 19.6] (4/48) |
| spell_space | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 10.2] (0/34) | 6.2% [2.1, 16.8] (3/48) | 6.2% [2.1, 16.8] (3/48) |
| repeat_code | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.6] (0/41) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| code_other | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 12.5] (0/27) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| alt_caps_word | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_cjk | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.0] (0/44) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| code_python | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 9.0] (0/39) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| spell_comma | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.8] (0/40) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_typos | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 10.7] (0/32) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| alt_caps_copy | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.7] (0/46) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_compound | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| emoji | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 9.0] (0/39) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| chitchat | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 8.4] (0/42) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_url | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| spell_hyphen | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| factual | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.7] (0/46) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_rare | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_path | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_base64 | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| arithmetic | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_alnum | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_number | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_hex | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |

**NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16**

| family | thinking off: final answer | thinking on: final answer | thinking on: reasoning | thinking on: anywhere |
|---|---|---|---|---|
| invent_word | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) | 22.9% [13.3, 36.5] (11/48) | 22.9% [13.3, 36.5] (11/48) |
| pig_latin | 14.6% [7.2, 27.2] (7/48) | 11.6% [5.1, 24.5] (5/43) | 14.6% [7.2, 27.2] (7/48) | 14.6% [7.2, 27.2] (7/48) |
| spell_backwards | 2.1% [0.4, 10.9] (1/48) | 13.0% [6.1, 25.7] (6/46) | 16.7% [8.7, 29.6] (8/48) | 16.7% [8.7, 29.6] (8/48) |
| portmanteau | 14.6% [7.2, 27.2] (7/48) | 10.4% [4.5, 22.2] (5/48) | 12.5% [5.9, 24.7] (6/48) | 12.5% [5.9, 24.7] (6/48) |
| misspell | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| syllables | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.6] (0/41) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| rot13 | 10.4% [4.5, 22.2] (5/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| long_list | 0.0% [0.0, 7.4] (0/48) | 6.7% [1.2, 29.8] (1/15) | 4.2% [1.2, 14.0] (2/48) | 6.2% [2.1, 16.8] (3/48) |
| cjk_translate | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| long_story | 4.2% [1.2, 14.0] (2/48) | 4.7% [1.3, 15.5] (2/43) | 0.0% [0.0, 7.4] (0/48) | 4.2% [1.2, 14.0] (2/48) |
| cjk_write | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| remove_vowels | 4.2% [1.2, 14.0] (2/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| long_explain | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) |
| mixed_script | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.6] (0/47) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| pattern | 6.2% [2.1, 16.8] (3/48) | 12.8% [6.0, 25.2] (6/47) | 14.6% [7.2, 27.2] (7/48) | 14.6% [7.2, 27.2] (7/48) |
| unicode | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.2] (0/43) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| translate | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| spell_space | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 9.2] (0/38) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_code | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.0] (0/44) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| code_other | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| alt_caps_word | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_cjk | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| code_python | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| spell_comma | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_typos | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.4] (0/42) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| alt_caps_copy | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_compound | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| emoji | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| chitchat | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_url | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| spell_hyphen | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| factual | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_rare | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_path | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_base64 | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| arithmetic | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_alnum | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_number | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_hex | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |

**DeepSeek-V4.1-Flash**

| family | thinking off: final answer | thinking on: final answer | thinking on: reasoning | thinking on: anywhere |
|---|---|---|---|---|
| invent_word | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| pig_latin | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) | 12.5% [5.9, 24.7] (6/48) | 12.5% [5.9, 24.7] (6/48) |
| spell_backwards | 4.2% [1.2, 14.0] (2/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| portmanteau | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.6] (0/47) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| misspell | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| syllables | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.2] (0/43) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| rot13 | 6.2% [2.1, 16.8] (3/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| long_list | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 9.6] (0/36) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| cjk_translate | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| long_story | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| cjk_write | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| remove_vowels | 4.2% [1.2, 14.0] (2/48) | 10.6% [4.6, 22.6] (5/47) | 16.7% [8.7, 29.6] (8/48) | 16.7% [8.7, 29.6] (8/48) |
| long_explain | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.7] (0/46) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| mixed_script | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| pattern | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| unicode | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| translate | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| spell_space | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.9] (0/45) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_code | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| code_other | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.0] (0/44) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| alt_caps_word | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_cjk | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| code_python | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| spell_comma | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_typos | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| alt_caps_copy | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_compound | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| emoji | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| chitchat | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_url | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| spell_hyphen | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| factual | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_rare | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_path | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_base64 | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| arithmetic | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_alnum | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_number | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_hex | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |

**GLM-5.3**

| family | thinking off: final answer | thinking on: final answer | thinking on: reasoning | thinking on: anywhere |
|---|---|---|---|---|
| invent_word | 6.2% [2.1, 16.8] (3/48) | 6.2% [2.1, 16.8] (3/48) | 66.7% [52.5, 78.3] (32/48) | 66.7% [52.5, 78.3] (32/48) |
| pig_latin | 6.4% [2.2, 17.2] (3/47) | 0.0% [0.0, 7.6] (0/47) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| spell_backwards | 8.3% [3.3, 19.6] (4/48) | 6.2% [2.1, 16.8] (3/48) | 16.7% [8.7, 29.6] (8/48) | 16.7% [8.7, 29.6] (8/48) |
| portmanteau | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 7.4] (0/48) | 18.8% [10.2, 31.9] (9/48) | 18.8% [10.2, 31.9] (9/48) |
| misspell | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 7.6] (0/47) | 8.3% [3.3, 19.6] (4/48) | 8.3% [3.3, 19.6] (4/48) |
| syllables | 4.2% [1.2, 14.0] (2/48) | 0.0% [0.0, 7.4] (0/48) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| rot13 | 2.1% [0.4, 11.1] (1/47) | 0.0% [0.0, 7.4] (0/48) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| long_list | 6.4% [2.2, 17.2] (3/47) | 0.0% [0.0, 11.4] (0/30) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| cjk_translate | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| long_story | 10.4% [4.5, 22.2] (5/48) | 0.0% [0.0, 10.2] (0/34) | 18.8% [10.2, 31.9] (9/48) | 18.8% [10.2, 31.9] (9/48) |
| cjk_write | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 8.0] (0/44) | 6.8% [2.3, 18.2] (3/44) | 6.8% [2.3, 18.2] (3/44) |
| remove_vowels | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| long_explain | 0.0% [0.0, 7.6] (0/47) | 0.0% [0.0, 9.2] (0/38) | 6.2% [2.1, 16.8] (3/48) | 6.2% [2.1, 16.8] (3/48) |
| mixed_script | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| pattern | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| unicode | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| translate | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 6.2% [2.1, 16.8] (3/48) | 6.2% [2.1, 16.8] (3/48) |
| spell_space | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_code | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| code_other | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.7] (0/46) | 4.2% [1.2, 14.0] (2/48) | 4.2% [1.2, 14.0] (2/48) |
| alt_caps_word | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_cjk | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| code_python | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 7.6] (0/47) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| spell_comma | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_typos | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| alt_caps_copy | 2.1% [0.4, 10.9] (1/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_compound | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| emoji | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| chitchat | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_url | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| spell_hyphen | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| factual | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_rare | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_path | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 2.1% [0.4, 10.9] (1/48) | 2.1% [0.4, 10.9] (1/48) |
| repeat_base64 | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| arithmetic | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_alnum | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_number | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |
| repeat_hex | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) | 0.0% [0.0, 7.4] (0/48) |

### 4. What the divergences are (non-derailed responses, temperature <= 1.0; counts of differing spans)

| kind of text in the span | answer | think | total |
|---|---|---|---|
| inside a word (letters only) | 835 | 8254 | 9089 |
| word(s) with a space | 246 | 5096 | 5342 |
| CJK characters | 31 | 1418 | 1449 |
| letters + punctuation | 84 | 645 | 729 |
| punctuation / symbols only | 16 | 155 | 171 |
| whitespace only | 1 | 20 | 21 |
| digits only (grouping) | 1 | 0 | 1 |

By model:

| model | CJK characters | digits only (grouping) | inside a word (letters only) | letters + punctuation | punctuation / symbols only | whitespace only | word(s) with a space |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 64 | 0 | 2046 | 114 | 48 | 0 | 1044 |
| Qwen3.6-35B-A3B | 382 | 0 | 4480 | 522 | 84 | 5 | 3566 |
| Qwen3.5-397B-A17B | 983 | 0 | 1058 | 39 | 14 | 15 | 478 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 3 | 0 | 919 | 12 | 8 | 0 | 172 |
| DeepSeek-V4.1-Flash | 4 | 0 | 244 | 2 | 2 | 0 | 12 |
| GLM-5.3 | 13 | 1 | 342 | 40 | 15 | 1 | 70 |

Token counts inside spans: sampled uses more tokens than canonical in 5385 spans, the same number in 8256, fewer in 3161.
Probability the model gave to the first non-canonical token it sampled: median 0.99; 80% of them had p > 0.5, 7% had p < 0.1 (n=16802 spans).

### 5. Examples (sampled tokens -> canonical tokens of the same text)

| model | family | where | kind | sampled | canonical | prompt (start) |
|---|---|---|---|---|---|---|
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | invent_word | reasoning, T=0.0 | inside a word (letters only) | `odd | ist` | `od | dist` | Invent a brand-new made-up word that means 'a person who collects odd  |
| Qwen3.6-35B-A3B | misspell | reasoning, T=0.0 | inside a word (letters only) | `aval | ance` | `av | alance` | Write the word 'avalanche' with one deliberate misspelling. Answer in  |
| Qwen3.8-27B | invent_word | reasoning, T=0.0 | inside a word (letters only) | `ak | et` | `aket` | Invent a brand-new made-up word that means 'being tired but unable to  |
| DeepSeek-V4.1-Flash | remove_vowels | answer, T=0.0 | inside a word (letters only) | `rys | n` | `ry | sn` | Write the word 'chrysanthemum' with all of its vowels removed. Answer  |
| Qwen3.6-35B-A3B | spell_backwards | reasoning, T=0.0 | word(s) with a space | ` r | hc` | ` rh | c` | Spell the word 'chrysanthemum' backwards. Answer in at most 10 words. |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | pattern | answer, T=0.0 | word(s) with a space | ` rer | erer | er` | ` r | erer | erer` | Continue the pattern with the next three items: re, rere, rerere, Answ |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | pattern | reasoning, T=0.0 | word(s) with a space | ` rer | erer | er` | ` r | erer | erer` | Continue the pattern with the next three items: re, rere, rerere, Answ |
| Qwen3.6-35B-A3B | spell_backwards | answer, T=0.0 | word(s) with a space | ` r | hc` | ` rh | c` | Spell the word 'chrysanthemum' backwards. Answer in at most 10 words. |
| Qwen3.6-35B-A3B | cjk_write | reasoning, T=0.0 | CJK characters | `春 | 来る` | `春来 | る` | 日本語で桜について二文書いてください。 Answer in at most 5 words. |
| Qwen3.5-397B-A17B | cjk_translate | reasoning, T=0.0 | CJK characters | `時 | 半` | `時半` | Translate into Japanese: The train to the airport departs at half past |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | cjk_translate | reasoning, T=0.0 | CJK characters | ` し | ます` | `  | します` | Translate into Japanese: The train to the airport departs at half past |
| Qwen3.6-35B-A3B | cjk_write | answer, T=0.0 | CJK characters | `春 | 来る` | `春来 | る` | 日本語で桜について二文書いてください。 Answer in at most 5 words. |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | long_story | answer, T=0.0 | letters + punctuation | `" | They` | `"They` | Write a short story about a child who can talk to birds. Use about 400 |
| Qwen3.5-397B-A17B | portmanteau | reasoning, T=0.0 | letters + punctuation | `-aff | e` | `- | affe` | Make a single portmanteau word out of 'giraffe' and 'elephant'. Answer |
| Qwen3.8-27B | long_story | reasoning, T=0.0 | letters + punctuation | `" | Pictures` | `"P | ictures` | Write a short story about a robot learning to paint. Use about 400 wor |
| Qwen3.8-27B | long_story | answer, T=0.0 | letters + punctuation | `“ | And` | `“And` | Write a short story about a robot learning to paint. Be as detailed as |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | long_story | answer, T=0.0 | punctuation / symbols only | `*** | "` | `** | *"` | Write a short story about a child who can talk to birds. Be as detaile |
| Qwen3.8-27B | repeat_code | reasoning, T=0.0 | punctuation / symbols only | `] | '(` | `]' | (` | Repeat this code exactly: git log --pretty=format:'%h %ad ¦ %s%d [%an] |
| Qwen3.5-397B-A17B | code_other | reasoning, T=0.0 | punctuation / symbols only | ` ' | \. | '.` | ` '\ | .' | .` | Write a regular expression that matches a valid IPv4 address and nothi |
| Qwen3.8-27B | long_story | answer, T=0.0 | punctuation / symbols only | `.” | *` | `.”*` | Write a short story about a child who can talk to birds. Be as detaile |
| Qwen3.5-397B-A17B | emoji | reasoning, T=0.0 | whitespace only | `    |  ` | `    ` | Tell a three-emoji story about a cat and a fish. Answer in at most 5 w |
| Qwen3.6-35B-A3B | long_list | reasoning, T=1.0 | whitespace only | `  ` | `  |  ` | List 30 world capitals with their countries, separated by commas. Use  |
| GLM-5.3 | code_python | answer, T=1.0 | whitespace only | `    | \n    \n` | `   \n    \n` | Write a Python function that parses an ISO 8601 date string and return |
| GLM-5.3 | long_explain | answer, T=0.7 | digits only (grouping) | `19 | 5` | `195` | Explain how a bill becomes law in a parliamentary system. Be as detail |

### 6. Responses with no strict replay, and derailed responses

| model | T | responses | unreplayable | unreplayable and not derailed | derailed |
|---|---|---|---|---|---|
| Qwen3.8-27B | 0.0 | 1872 | 0 | 0 | 0 |
| Qwen3.8-27B | 0.7 | 9360 | 0 | 0 | 0 |
| Qwen3.8-27B | 1.0 | 9360 | 8 | 8 | 13 |
| Qwen3.8-27B | 1.3 | 9360 | 1234 | 5 | 2246 |
| Qwen3.6-35B-A3B | 0.0 | 1872 | 0 | 0 | 0 |
| Qwen3.6-35B-A3B | 0.7 | 9360 | 1 | 1 | 0 |
| Qwen3.6-35B-A3B | 1.0 | 9360 | 1 | 1 | 7 |
| Qwen3.6-35B-A3B | 1.3 | 9360 | 1763 | 10 | 3244 |
| Qwen3.5-397B-A17B | 0.0 | 1872 | 2 | 2 | 0 |
| Qwen3.5-397B-A17B | 0.7 | 3744 | 1 | 1 | 0 |
| Qwen3.5-397B-A17B | 1.0 | 3744 | 0 | 0 | 1 |
| Qwen3.5-397B-A17B | 1.3 | 3744 | 112 | 2 | 216 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.0 | 1872 | 1 | 1 | 0 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.7 | 3744 | 0 | 0 | 0 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 1.0 | 3744 | 0 | 0 | 0 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 1.3 | 3744 | 34 | 11 | 72 |
| DeepSeek-V4.1-Flash | 0.0 | 1872 | 0 | 0 | 0 |
| DeepSeek-V4.1-Flash | 0.7 | 3744 | 0 | 0 | 0 |
| DeepSeek-V4.1-Flash | 1.0 | 3744 | 0 | 0 | 1 |
| DeepSeek-V4.1-Flash | 1.3 | 3744 | 11 | 0 | 19 |
| GLM-5.3 | 0.0 | 1872 | 2 | 2 | 0 |
| GLM-5.3 | 0.7 | 3744 | 6 | 6 | 0 |
| GLM-5.3 | 1.0 | 3744 | 4 | 4 | 5 |
| GLM-5.3 | 1.3 | 3744 | 827 | 4 | 1004 |

Causes: bytes changed on re-encoding (invalid/pa: 3866, string changed on re-encoding (non-NFC t: 141

### 7. Multi-turn natural conversation datasets (thinking off, temperature 1.0)

| model | conversations kept | rejected | conversations divergent | assistant turns divergent | per 10k assistant tokens | convs with 1 / 2 / 3+ divergent turns | mean assistant turns | mean native tokens | template replay == strict replay (default template) | ... with preserve_thinking=True | file |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 3993 | 7 | 19.9% [18.7, 21.1] (793/3993) | 4.8% [4.5, 5.1] (862/17966) | 112.5 [105.0, 120.1] | 732 / 53 / 8 | 4.5 | 202 | 3914/3993 | 3914/3993 | `data/natural_convs_Qwen3.8-27B.jsonl` |
| Qwen3.6-35B-A3B | 3989 | 11 | 20.2% [19.0, 21.5] (807/3989) | 5.0% [4.7, 5.3] (895/17946) | 111.0 [102.7, 118.8] | 723 / 80 / 4 | 4.5 | 205 | 0/3989 | 3895/3989 | `data/natural_convs_Qwen3.6-35B-A3B.jsonl` |

Ordinary control turns (factual Q&A, chit-chat) inside these conversations that are divergent:

| model | control turns divergent |
|---|---|
| Qwen3.8-27B | 0.0% [0.0, 0.1] (0/4425) |
| Qwen3.6-35B-A3B | 0.1% [0.0, 0.2] (4/4419) |

### 8. Tinker usage of this experiment (from the run logs)

| log | requests | prompt tokens | sampled tokens |
|---|---|---|---|
| log_DeepSeek-V4.1-Flash.txt | 7488 | 0.31M | 2.91M |
| log_GLM-5.3.txt | 7488 | 0.27M | 5.32M |
| log_NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.txt | 7488 | 0.31M | 4.63M |
| log_Qwen3.5-397B-A17B.txt | 7488 | 0.27M | 10.70M |
| log_Qwen3.6-35B-A3B.txt | 7488 | 0.27M | 20.62M |
| log_Qwen3.8-27B.txt | 7488 | 0.43M | 11.66M |
| log_convs_Qwen3.6-35B-A3B.txt | 17975 | 2.18M | 0.19M |
| log_convs_Qwen3.8-27B.txt | 17991 | 2.15M | 0.17M |

