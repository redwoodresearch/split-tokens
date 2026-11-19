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
