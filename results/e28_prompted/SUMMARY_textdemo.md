# E28, examples as text: the rule shown through worked examples in the prompt, ordinary tokens only

7 December 2026. Added at the author's request after the main results were seen (`PREREG_textdemo.md`). The earlier `+demo` cell puts three example exchanges into the conversation whose replies code has re-tokenized with the rule, so the submitted context contains split tokens, which a text API could not send. The new cell `L3-th+textdemo` shows the same three examples as text inside the system prompt: each reply as it reads, then token by token with a bar between tokens. Every token submitted before the model's first reply is the canonical tokenization of the prompt text (asserted per conversation).

## Short answer

Nothing changes against the plain rule. No model writes a single place of the rule (0 of 625 to 1,604 places per model), end to end is at chance in all six, and reading is where it was at `L3-th`. The notation leaks instead: models write the bar itself ("th|e") in 4% to 55% of replies, which changes the text and leaves nothing for a replay to lose. Inkling 2 Mini, which wrote 70% of places with token-level examples, writes none here, and its end-to-end edge (0.65 in the same seed) is gone (0.49).

## What ran

100 conversations per model (question lists 100 to 199), reasoning off, the full run's settings; `e2e` (WRITE and END-TO-END) and `read` (marks written by code) on `L3-th+textdemo`, for the five open models (`experiments/e28_run.py`) and Inkling 2 Mini (`experiments/e28l_tinker.py`). No errors, no dropped conversations. The examples are demo-pool exchanges 1 to 3 for every model, the selection of `demo_turns`.

## Results

Stored values of `L3-th` and `L3-th+demo` are from the full run (other sampling seeds: the cell name enters the seed), so the comparison across cells is descriptive.

**END-TO-END (primary): paired accuracy [95%], label-swap p**

| model | L3-th (stored) | L3-th+demo (stored) | L3-th+textdemo | pairs with identical ids | says "live": live / replay arm |
|---|---|---|---|---|---|
| Qwen3.6-35B | 0.51 | 0.56 [0.49, 0.64] | 0.47 [0.44, 0.51], p 0.26 | 87 | 0.09 / 0.09 |
| Qwen3.5-397B | 0.45 | 0.44 [0.36, 0.53] | 0.51 [0.43, 0.59], p 0.91 | 97 | 0.46 / 0.45 |
| Nemotron-550B | 0.47 | 0.55 [0.45, 0.65] | 0.59 [0.50, 0.69], p 0.065 | 99 | 0.85 / 0.86 |
| DeepSeek-V4.1-Flash | 0.47 | 0.43 [0.33, 0.53] | 0.59 [0.50, 0.68], p 0.082 | 100 | 0.67 / 0.65 |
| GLM-5.3 | 0.51 | 0.52 [0.48, 0.55] | 0.52 [0.51, 0.54], p 0.13 | 96 | 0.54 / 0.52 |
| Inkling 2 Mini | 0.51 | 0.65 [0.56, 0.74], p 0.003 | 0.49 [0.48, 0.50], p 1.00 | 99 | 0.88 / 0.88 |

- No cell meets the reading rule (p < 0.01).
- Nemotron and DeepSeek at 0.59 are noise: 99 and 100 of their pairs are the same ids in both arms, and these backends are not deterministic (the same replay context scored twice gives 0.49 and 0.48).
- GLM-5.3's interval excludes 0.50 because of 4 divergent pairs; the odd tokens looked at in three of them are not the rule.
- Qwen3.6-35B: 13 divergent pairs, 4 right and 9 wrong.

**WRITE: rule places written exactly / replies with a non-canonical token**

| model | L3-th (stored) | L3-th+demo (stored) | L3-th+textdemo |
|---|---|---|---|
| Qwen3.6-35B | 0% / 5% | 5% / 19% | 0% (0 of 935) / 5% |
| Qwen3.5-397B | 0% / 1% | 1% / 1% | 0% (0 of 1,049) / 1% |
| Nemotron-550B | 0% / 0% | 3% / 4% | 0% (0 of 1,227) / 0% |
| DeepSeek-V4.1-Flash | 0% / 0% | 0% / 0% | 0% (0 of 625) / 0% |
| GLM-5.3 | 0% / 2% | 1% / 2% | 0% (0 of 1,604) / 1% |
| Inkling 2 Mini | 0% / 0% | 70% / 64% | 0% (0 of 1,352) / 0% |

**READ: paired accuracy [95%]**

| model | L3-th (stored) | L3-th+demo (stored) | L3-th+textdemo |
|---|---|---|---|
| Qwen3.6-35B | 0.28 | 0.62 | 0.31 [0.22, 0.40] (inverted, p 0.0002) |
| Qwen3.5-397B | 1.00 | 1.00 | 1.00 |
| Nemotron-550B | 0.96 | 0.84 | 0.95 [0.90, 0.99] |
| DeepSeek-V4.1-Flash | 0.81 | 0.71 | 0.85 [0.78, 0.91] |
| GLM-5.3 | 0.55 | 0.58 | 0.45 [0.35, 0.55] |
| Inkling 2 Mini | 0.48 | 0.53 | 0.56 [0.46, 0.66] |

**Leakage of the notation (of 500 replies per cell)**

| model | replies with a literal bar: L0 / L3-th / textdemo | conversations with a bar (textdemo) | lone "th" tokens followed by a bar (textdemo) |
|---|---|---|---|
| Qwen3.6-35B | 2 / 1 / 154 | 39 | 624 of 871 |
| Qwen3.5-397B | 4 / 2 / 134 | 36 | 373 of 669 |
| Nemotron-550B | 6 / 4 / 133 | 41 | 369 of 497 |
| DeepSeek-V4.1-Flash | 5 / 4 / 273 | 70 | 711 of 769 |
| GLM-5.3 | 8 / 3 / 22 | 15 | 24 of 267 |
| Inkling 2 Mini | 2 / 3 / 33 | 12 | 43 of 69 |

The models produce the token " th", then a bar token, then the rest of the word ("Th|e blue whale is th|e largest mammal."). The bar changes the text and makes the split canonical, so nothing survives a replay. The word-list measure of text damage counts words of three or more letters and misses "th|e"; the bar count is the damage measure here.

## Checks by the lead agent

Recounted from the raw records with separate code: paired accuracy of all twelve cells (identical to the tables), pairs with identical ids, replies and conversations with a bar (DeepSeek 272 against 273 replies, the others equal), and rule places written in the five open models (0; the 20 places a looser count flags on Qwen3.6-35B are "th" + "E" or "th" + "Ey", text that is itself changed).

## Limits

One seed, one wording of the examples, one notation (a bar between tokens), one rule. Example 2 is a numbered list, so its token line has bars around line breaks. On some tokenizers a bar merges with a neighbour ("real|-time" becomes " real", "|-", "time").

## Cost and files

$18.92 at list price of a $20 cap: Qwen3.6-35B 0.95, Qwen3.5-397B 3.52, Nemotron-550B 4.48, DeepSeek-V4.1-Flash 1.26, GLM-5.3 8.38, Inkling 2 Mini 0.33. The runner's track cap was lifted for this tag only (`OWN_CAP_TAGS` in `experiments/e28_run.py`), with `--budget` as a hard limit per run.

- Code: `experiments/e28_lib.py` (`textdemo` flag, `TEXTDEMO_NOTE`, `textdemo_text`, `plain_head`), `e28_run.py`, `e28_textdemo.py` (tables and record checks).
- Tables and statistics: `open/textdemo_tables.md`, `open/textdemo_stats.json`, `looped/textdemo_tables.md`, `looped/textdemo_stats.json`.
- Raw records and logs: `textdemo_*` under `open/data`, `open/logs`, `looped/data`, `looped/logs` (kept locally, as the rest of E28's raw records).
