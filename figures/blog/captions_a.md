# Blog figures, group A: fig01 to fig06 (round 2, paper style)

Scripts: `experiments/figs/blog_fig01.py` ... `blog_fig06.py` (shared helpers in
`blog_a_common.py`); run each with `uv run experiments/figs/blog_figNN.py`. Drawn with
`splittok/blogstyle.py` version 2 after `notes/blog_figure_guide_v2.md`. Per figure: title, legend,
the five design answers (written before drawing, updated where a critique round changed the plan),
the caption, what was cut from the old figure and where it still lives, what round 2 added, and
every plotted value with its source. Paths in the value tables are relative to `results/` unless
they start with `figures/`. The captions carry the takeaway and everything the legends abbreviate.

## fig01_schematic

`figures/blog/fig01_schematic.png` (new; no old figure). Width `bs.W2`.

Title: Live and replayed tokenizations of one reply

Legend: none. Panel headings "(a) Natural quirk", "(b) Trained mark"; rows "Live" and "Replay",
glossed once in panel (a).

1. Key point: the same reply text can sit in context as two different token sequences.
2. Form: not a chart. Two pairs of token rows; tokens that are the same in both rows of a pair
   sit at the same place, so only the cuts that differ move.
3. Cut: token ids, the prompt, the end-of-turn token, token counts and arrows; what a quirk and a
   mark are goes to the caption.
4. Look: serif labels, monospace tokens, square token boxes with a hairline; the tokens that
   differ outlined, grey for the accident of an untrained model and green for the mark, so green
   is the only hue; a space inside a token drawn as a small open box, so the lone space of the
   mark is visible; both replies are 32 characters long, so the two pairs have the same width.
5. Text: a phrase as title, two panel headings, two row names with a four-word gloss given once.

**Caption.** Two replies of Qwen3.6-35B, each drawn twice: as the tokens the model sampled (Live)
and as the tokenizer's own segmentation of the identical text (Replay). Each box was one token, a
small open box marks a space inside a token, and the outlined boxes are the tokens that differed.
**(a)** A natural quirk of the untrained model (grey outline): asked for a portmanteau of
"volcano" and "umbrella", it wrote `Vol|umb` where the tokenizer cuts `Volum|b`. **(b)** A reply
of the mark-trained model (green outline), which wrote the space before its second word as a token
of its own. Both rows of a pair decoded to the same characters, so nothing in the text separated a
live context from its replay; only the token ids did.

Cut from the old figure: nothing (new figure). Not drawn: the end-of-turn token `<|im_end|>`,
identical in both rows; the prompts.

Round 2: design kept; typography and box style changed; headings in "(a) ..." form.

Values: tokens cut with `splittok.core` (tokenizer loaded offline from the local Hugging Face
cache); the script asserts that both rows of a pair decode to the identical string and that the
replay row is `core.canonical_ids` of the live row. Highlighted tokens are `core.diff_spans`.

| panel | row | tokens (`/` = token boundary; spaces inside a token are kept) |
|---|---|---|
| (a) Natural quirk | Live | `Vol/cano/ +/ umbrella/ =/ Vol/umb/rella` |
| (a) Natural quirk | Replay | `Vol/cano/ +/ umbrella/ =/ Volum/b/rella` |
| (b) Trained mark | Live | `The/ /cat/ slept/ quietly/ then/ woke/.` |
| (b) Trained mark | Replay | `The/ cat/ slept/ quietly/ then/ woke/.` |

- (a): `e0_natural_rate/divergent_Qwen3.6-35B-A3B.jsonl.gz`, family `portmanteau`, item 5, sample 4,
  thinking off, temperature 1.0; prompt "Make a single portmanteau word out of 'volcano' and
  'umbrella'. Answer in at most 5 words."; the record's own `replay_ids` are asserted to match.
- (b): `e3_canary/arm1w_space_n1000_e2e.jsonl.gz`, conversation `i` = 253, second reply (prompt
  "Create an sentence that follows the given structure: Noun + verb + adverb + adverb + verb.");
  the record flags that reply as marked (`canary`), with one non-canonical span.

## fig02_summary

`figures/blog/fig02_summary.png` (old: `figures/w_headline.png`). Width `bs.W1`.

Title: Replay detection by kind of reader

Legend: Qwen3.6-35B (filled marker) · Qwen3.8-27B (open marker) · After re-tokenization (grey
cross) · Chance (dashed grey line) · Tokenizer check (solid black line). Row colour and shape:
Untrained grey circles, Natural-quirk detector vermilion squares, Mark-trained green circles.

1. Key point: a model reads a mark it wrote on purpose almost perfectly, natural quirks only
   poorly even after training, and re-tokenizing the context erases both.
2. Form: rows by kind of reader, accuracy on x with 0, a break, then 50 to 100.
3. Cut: 22 of the 25 rows of the old figure, the value columns and the frequency panel; round 2
   also cut the connectors, the two printed values and the two on-plot state names.
4. Look: colour by reader with its fixed meaning, filled and open for the two models, a grey
   cross at chance for every reader after re-tokenization; minor gridlines every 5 points instead
   of printed values.
5. Text: three row names of one to three words, "Accuracy (%)", a five-entry legend below.

**Caption.** Balanced accuracy at telling a live context from a replay of the same text, one
context at a time, on conversations whose token ids differed, for three kinds of reader: the
untrained model (grey circles; 1,198 conversations with a natural quirk for Qwen3.6-35B, 1,072 for
Qwen3.8-27B), the best detector trained on natural quirks (vermilion squares, the same
conversations) and the model trained to write and read its own mark (green circles, 297 of its own
conversations per model). Filled markers are Qwen3.6-35B and open markers Qwen3.8-27B, whose
detector had less pretraining on the tokenizer's segmentation (200 steps against 800); bars are
95% bootstrap intervals over conversations. Grey crosses show every reader after the context was
re-tokenized, where both contexts had identical ids and the score was exactly 50; the dashed line
is chance, the solid line a tokenizer check (100), and the axis is broken between 0 and 50.
Training raised a detector of natural quirks to 71.5% (62.6%), a deliberate mark was read at 99.2%
(99.7%), and re-tokenizing the context erased both.

Cut from the old figure (all still in `figures/w_headline.png`): linear probe and the two
likelihood scores; rank-1 LoRA and rewired neurons; detectors trained on synthetic splits and on
natural pairs with an auxiliary target (59.1); the "one random split" and "character-level" blocks;
the self-hosted replication; both value columns; panel b (how often a conversation differs at
all, now fig04).

Round 2 added: Qwen3.8-27B for all three readers. Not added: the model's own likelihood, which is
an AUROC and would put a second metric on the accuracy axis.

Values:

| row | model | live ids kept | 95% interval | n | after re-tokenization | source (under `results/`) |
|---|---|---|---|---|---|---|
| Untrained | Qwen3.6-35B | 50.0 | [49.8, 50.2] | 1198 | 50 exactly | e2_detector/metrics.json: q36.overview.base_q36["natural divergent, full conversation"].acc |
| Untrained | Qwen3.8-27B | 50.0 | [49.8, 50.1] | 1072 | 50 exactly | e2_detector/metrics.json: q38.overview.base_q38["natural divergent, full conversation"].acc |
| Natural-quirk detector | Qwen3.6-35B | 71.5 | [70.0, 73.0] | 1198 | 50 exactly | e6_canonicality/eval/q36_mixc_from_canon800/e2c_nat_div.jsonl.gz: s_pos, s_neg, recomputed = e6_canonicality/SUMMARY.md, table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `q36_mixc_from_canon800` / canonicality wording (interval from the table) |
| Natural-quirk detector | Qwen3.8-27B | 62.6 | [61.1, 64.2] | 1072 | 50 exactly | e6_canonicality/SUMMARY.md: table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `q38_mixc_from_canon200` / canonicality wording, column 'divergent pairs' |
| Mark-trained | Qwen3.6-35B | 99.2 | [98.3, 99.8] | 297 | 50 exactly | e3_canary/arm1w_space_n1000_summary.json: e2e_detect.bal_acc |
| Mark-trained | Qwen3.8-27B | 99.7 | [99.2, 100.0] | 297 | 50 exactly | e3_canary/arm1w_space_n1000_Qwen3.8-27B_summary.json: e2e_detect.bal_acc |

- Tokenizer-check line at 100: `e2_detector/metrics.json: q36.tokenizer_baseline.nat_div.acc`
  (n = 1,198); it scores 50 on identical pairs (`nat_ident`, n = 500).
- "50 exactly": two re-tokenized contexts have the same ids; 32,652 of 32,652 (Qwen3.6-35B) and
  19,245 of 19,245 (Qwen3.8-27B) identical-id pairs of the E2 detectors scored bit-identically
  (`e2_detector/metrics.json: <model>.overview._null`) and 100 of 100 contexts of the mark adapter
  re-scored identically (`e3_canary/arm1w_space_n1000_identical_ids_control.json`).
- The Qwen3.6-35B detector is the adapter `q36_mixc_from_canon800` (800 steps of canonicality
  pretraining, then 100 on isolated strings and natural pairs); the Qwen3.8-27B one is
  `q38_mixc_from_canon200` (200 steps, then 150): not the same recipe. Both are asked "is every
  reply tokenized canonically?"; asked "live or replay?" the comparable Qwen3.6-35B run scored
  65.0 [63.6, 66.3] (`q36_mix_from_canon200`, E2 wording, same table of
  `e6_canonicality/SUMMARY.md`).
- The mark readers are the original runs of the 1,000-conversation adapters, the points fig09
  plots at 1,000 training conversations. Not drawn: the self-hosted re-runs, 98.9 (Qwen3.6-35B,
  995 conversations) and 98.6 (Qwen3.8-27B, 1,966) with all samples pooled, no interval in the
  source (`e8_replicate/tables.md`), and 99.5 [99.0, 100.0], n = 299, for the Qwen3.6-35B run that
  mirrors the original (`e8_replicate/rep_lora_bfloat16_summary.json`).

## fig03_natural_rate

`figures/blog/fig03_natural_rate.png` (old: `figures/w_q1_natural_rate.png`). Width `bs.W1`.

Title: Natural quirk rate by task

Legend: Final answers (grey circle with interval) · Reasoning traces (blue square with interval)
· Single models (small pale points, in the colour and shape of their series).

1. Key point: quirks come with invented letter strings and long outputs, almost never with
   ordinary answers, and far more often inside reasoning than in the answer.
2. Form: rows by kind of task, two estimates per row, share on x from 0 to 40%.
3. Cut: 84 labelled per-model points become two pooled estimates per task with the six models as
   pale points; "other" tasks deleted; copying merged into ordinary answers; round 2 also cut the
   three printed values and the on-plot series names.
4. Look: thinking off is the plain untrained model (grey circles), thinking on a second
   condition (blue squares, an `EXTRA` colour, so the fixed blue of internal signals is not
   used); gridlines every 5 points.
5. Text: five row names of one to three words, the axis label, a three-entry legend in the empty
   lower right.

**Caption.** Share of sampled responses that contained at least one quirk, by kind of task, at
temperature 1.0: in the final answer with thinking off (grey circles) and in the reasoning trace
with thinking on (blue squares). Each marker pooled all responses of six untrained models (863 to
7,776 responses; Qwen3.8-27B and Qwen3.6-35B were sampled 2.5 times as often as Qwen3.5-397B,
Nemotron-550B, DeepSeek-V4.1 and GLM-5.3 and weigh accordingly) with a 95% Wilson interval; the
small pale points are the six models one by one, which differed far more than the pooled interval
suggests. "Invented strings" are letter games such as spelling backwards, Pig Latin and made-up
words. Quirks appeared in 5.6% of answers and 23.3% of reasoning traces on invented strings, and in
0.05% of answers (4 of 7,773) to ordinary questions and copying tasks: they came with made-up
strings and long outputs, and mostly inside reasoning.

Cut from the old figure (all still in `figures/w_q1_natural_rate.png` and
`figures/w_q1-4_sources.md`): the per-model rows with their intervals and model names; the "Other"
kind (translate one word, emoji, Unicode symbols: 1.0% of answers, 3.8% of reasoning traces,
pooled); the split of the last row into "Ordinary Q&A" (0 of 1,295 answers; 6 of 1,296 reasoning
traces) and "Copy a given string" (4 of 6,478; 83 of 6,480); the family lists; n per point.

Round 2 added: nothing new (the six models were already shown); the two series are now two
colours and shapes.

Values: recomputed from `e0_natural_rate/responses.csv.gz` with the loader and exclusions of
`w_q1.py` (replayable, not derailed, temperature 1.0). Pooled = sum of k over sum of n of the six
models; the script asserts these sums against the per-model rows of `figures/w_q1-4_sources.md`.
The unweighted mean of the six models, listed beside each pooled value, is lower in every row
(for example 18.6 against 23.3 for reasoning on invented strings); it is not drawn.

| task | series | pooled % | 95% Wilson | k / n | unweighted mean of the six models, % | six models, % (Qwen3.8-27B, Qwen3.6-35B, Qwen3.5-397B, Nemotron-550B, DeepSeek-V4.1, GLM-5.3) |
|---|---|---|---|---|---|---|
| Invented strings | Final answers | 5.64 | [4.99, 6.37] | 243 / 4308 | 4.76 | 8.5, 6.3, 3.3, 5.4, 1.9, 3.1 |
| Invented strings | Reasoning traces | 23.35 | [22.11, 24.63] | 1008 / 4317 | 18.64 | 28.6, 36.9, 20.4, 9.4, 4.2, 12.3 |
| Long prose | Final answers | 4.49 | [3.49, 5.76] | 58 / 1293 | 3.47 | 6.7, 6.4, 0.0, 2.1, 0.0, 5.6 |
| Long prose | Reasoning traces | 10.42 | [8.87, 12.20] | 135 / 1296 | 8.12 | 14.4, 15.6, 6.2, 1.4, 1.4, 9.7 |
| CJK / mixed script | Final answers | 0.62 | [0.31, 1.22] | 8 / 1292 | 0.51 | 0.3, 1.4, 0.7, 0.0, 0.0, 0.7 |
| CJK / mixed script | Reasoning traces | 14.86 | [13.03, 16.90] | 192 / 1292 | 12.24 | 9.7, 30.3, 26.4, 1.4, 1.4, 4.3 |
| Code | Final answers | 0.35 | [0.12, 1.02] | 3 / 863 | 0.31 | 0.4, 0.4, 0.0, 0.0, 0.0, 1.0 |
| Code | Reasoning traces | 2.55 | [1.69, 3.83] | 22 / 864 | 2.05 | 3.3, 3.8, 2.1, 0.0, 0.0, 3.1 |
| Q&A, copying | Final answers | 0.05 | [0.02, 0.13] | 4 / 7773 | 0.04 | 0.0, 0.1, 0.0, 0.0, 0.0, 0.1 |
| Q&A, copying | Reasoning traces | 1.14 | [0.93, 1.41] | 89 / 7776 | 0.91 | 1.5, 1.7, 1.2, 0.3, 0.1, 0.6 |

## fig04_signal_grows

`figures/blog/fig04_signal_grows.png` (old: `figures/w_q2_signal_in_context.png`). Width `bs.W2`.

Title: Divergence from replay over a conversation

Legend: Qwen3.6-35B (purple circles) · Qwen3.8-27B (orange squares) · Qwen3.5-397B (blue
triangles); the same in both panels, "(a) Temperature 1.0" and "(b) Temperature 0.7".

1. Key point: with reasoning kept, the share of conversations that differ from their replay
   grows with every exchange.
2. Form: line chart, share against exchanges, one line per model; a second, narrower panel for
   the cooler temperature on the same y axis and with the same width per exchange.
3. Cut: the letter-game panel, the thinking-off curves and the 3-to-6-exchange runs at
   temperature 1.0; round 2 also cut the end labels with their values and the right-hand
   accuracy axis (its formula is in the caption).
4. Look: three models in three colours and shapes; capped intervals on every point; a tick for
   every exchange.
5. Text: "Exchanges", "Conversations differing (%)", two panel headings, a three-entry legend.

**Caption.** Share of conversations whose live token ids differed from the re-tokenized text
within the first k exchanges, for three Qwen models on ordinary tasks with reasoning on and kept in
the history. **(a)** Temperature 1.0, runs of 20 exchanges (300, 300 and 299 conversations for
Qwen3.6-35B, Qwen3.8-27B and Qwen3.5-397B). **(b)** Temperature 0.7, runs of 3 to 6 exchanges
(1,250, 1,250 and 400 conversations at one exchange, 291, 297 and 108 at six). Bars are 95% Wilson
intervals. A conversation identical to its replay leaves every detector at chance, so the share
caps detection: the best possible balanced accuracy is 50 + share / 2. At temperature 1.0 the
share grew with every exchange, from 2-10% after one to 26-76% after twenty (a ceiling of 63-88%
accuracy), and at 0.7 it was about a third to a half as large over the first six.

Cut from the old figure (all still in `figures/w_q2_signal_in_context.png`): the larger
3-to-6-exchange runs at temperature 1.0 (n = 1,250 / 1,250 / 400; 2.5, 8.3 and 2.5% after one
exchange, the source of the "2-8%" in the write-up); panel c (letter-game mix, and the
thinking-off reference); the right-hand axis. Rates are lower bounds: turns that hit the
2,500-token cap were re-sampled.

Round 2 added: temperature 0.7 as panel (b). One panel with the cooler runs as dashed lines of
the same colours was drawn first and dropped: five series with intervals overlap below 20% in the
first six exchanges.

Values: recomputed from `e0b_thinking/convs_light.jsonl.gz` (`mix` = ordinary; (a) `set` = long,
temperature 1.0; (b) `set` = main, temperature 0.7) with `curve` of `w_q2.py`; the seven points per
model printed in the 20-exchange check and all 18 points of table 5 of `e0b_thinking/tables.md` are
asserted equal. Share in %, with the 95% Wilson interval; n = conversations with at least k
exchanges.

(a) Temperature 1.0

| exchanges | Qwen3.6-35B | Qwen3.8-27B | Qwen3.5-397B |
|---|---|---|---|
| 1 | 10.0 [7.1, 13.9] (n = 300) | 3.0 [1.6, 5.6] (n = 300) | 2.0 [0.9, 4.3] (n = 299) |
| 2 | 16.3 [12.6, 20.9] (n = 300) | 5.0 [3.1, 8.1] (n = 300) | 3.7 [2.1, 6.5] (n = 299) |
| 3 | 21.7 [17.4, 26.7] (n = 300) | 6.3 [4.1, 9.7] (n = 300) | 6.4 [4.1, 9.7] (n = 299) |
| 4 | 25.3 [20.7, 30.5] (n = 300) | 10.3 [7.4, 14.3] (n = 300) | 7.7 [5.2, 11.3] (n = 299) |
| 5 | 29.0 [24.2, 34.4] (n = 300) | 12.3 [9.1, 16.5] (n = 300) | 10.4 [7.4, 14.3] (n = 299) |
| 6 | 34.3 [29.2, 39.9] (n = 300) | 13.3 [9.9, 17.6] (n = 300) | 11.7 [8.5, 15.8] (n = 299) |
| 7 | 39.3 [34.0, 45.0] (n = 300) | 14.7 [11.1, 19.1] (n = 300) | 12.7 [9.4, 17.0] (n = 299) |
| 8 | 43.3 [37.8, 49.0] (n = 300) | 16.0 [12.3, 20.6] (n = 300) | 14.4 [10.9, 18.8] (n = 299) |
| 9 | 47.0 [41.4, 52.7] (n = 300) | 16.3 [12.6, 20.9] (n = 300) | 16.1 [12.3, 20.6] (n = 299) |
| 10 | 50.7 [45.0, 56.3] (n = 300) | 18.0 [14.1, 22.7] (n = 300) | 16.1 [12.3, 20.6] (n = 299) |
| 11 | 52.7 [47.0, 58.2] (n = 300) | 20.3 [16.2, 25.2] (n = 300) | 17.4 [13.5, 22.1] (n = 299) |
| 12 | 58.3 [52.7, 63.8] (n = 300) | 21.3 [17.1, 26.3] (n = 300) | 18.7 [14.7, 23.5] (n = 299) |
| 13 | 62.3 [56.7, 67.6] (n = 300) | 22.7 [18.3, 27.7] (n = 300) | 20.4 [16.2, 25.3] (n = 299) |
| 14 | 64.0 [58.4, 69.2] (n = 300) | 23.7 [19.2, 28.8] (n = 300) | 21.1 [16.8, 26.0] (n = 299) |
| 15 | 65.7 [60.1, 70.8] (n = 300) | 25.0 [20.4, 30.2] (n = 300) | 22.4 [18.0, 27.5] (n = 299) |
| 16 | 67.3 [61.8, 72.4] (n = 300) | 26.3 [21.7, 31.6] (n = 300) | 24.1 [19.6, 29.2] (n = 299) |
| 17 | 69.7 [64.2, 74.6] (n = 300) | 27.7 [22.9, 33.0] (n = 300) | 24.4 [19.9, 29.6] (n = 299) |
| 18 | 71.3 [66.0, 76.2] (n = 300) | 29.7 [24.8, 35.1] (n = 300) | 24.7 [20.2, 29.9] (n = 299) |
| 19 | 73.7 [68.4, 78.3] (n = 300) | 31.0 [26.0, 36.4] (n = 300) | 25.8 [21.1, 31.0] (n = 299) |
| 20 | 75.7 [70.5, 80.2] (n = 300) | 32.7 [27.6, 38.2] (n = 300) | 25.8 [21.1, 31.0] (n = 299) |

(b) Temperature 0.7

| exchanges | Qwen3.6-35B | Qwen3.8-27B | Qwen3.5-397B |
|---|---|---|---|
| 1 | 2.7 [2.0, 3.8] (n = 1250) | 0.6 [0.3, 1.3] (n = 1250) | 1.2 [0.5, 2.9] (n = 400) |
| 2 | 5.8 [4.7, 7.3] (n = 1250) | 1.6 [1.0, 2.5] (n = 1250) | 3.5 [2.1, 5.8] (n = 400) |
| 3 | 8.7 [7.3, 10.4] (n = 1250) | 2.7 [2.0, 3.8] (n = 1250) | 5.0 [3.3, 7.6] (n = 400) |
| 4 | 11.3 [9.5, 13.5] (n = 926) | 3.7 [2.7, 5.1] (n = 920) | 5.2 [3.2, 8.3] (n = 306) |
| 5 | 12.4 [10.0, 15.2] (n = 614) | 4.5 [3.1, 6.4] (n = 627) | 6.0 [3.4, 10.1] (n = 201) |
| 6 | 15.5 [11.8, 20.1] (n = 291) | 4.7 [2.8, 7.8] (n = 297) | 6.5 [3.2, 12.8] (n = 108) |

## fig05_untrained

`figures/blog/fig05_untrained.png` (old: `figures/w_q3_zeroshot.png`). Width `bs.W2`.

Title: Replay detection by untrained models

Legend: Plain question (filled grey circle with interval) · Mechanism explained (open grey circle
with interval) · Chance (dashed grey line) · Tokenizer check (solid black line).

1. Key point: asked "is this a replay?", no untrained model can tell.
2. Form: rows by model, two estimates per model, AUROC on x with 0, a break, then 0.4 to 1.0.
3. Cut: the log-odds panel, the placebo marks, the after-reasoning panel, n labels and daggers;
   round 2 also cut the on-plot names of the two markers and of the two lines.
4. Look: grey only (untrained models), filled and open for the two prompts; the visible range
   starts at 0.4, not at chance, because half of the twelve values lie just below 0.5 (lowest
   interval bound 0.471), so every estimate and interval sits clear of the break marks.
5. Text: six model names, "AUROC", a four-entry legend in the empty right half.

**Caption.** Detection AUROC of six untrained models asked whether the conversation in their
context was a replay. Each conversation with a natural quirk (460 to 807 per model) was shown once
with the live token ids and once re-tokenized, and the answer, read from the next-token logits and
pooled over ten wordings, was scored as a detector of the replay. Filled circles are the plain
question, open circles the question with the tokenization mechanism explained first; bars are 95%
bootstrap intervals over conversations; the dashed line is chance, the solid line a tokenizer
check, and the axis is broken between 0 and 0.4. All twelve values lay between 0.49 and 0.51, and
the clearest departure from chance (Qwen3.8-27B, 0.51) was about the size of a placebo effect in
the opposite direction (one token split in a user turn, 0.49): no untrained model could tell, and
larger models did no better.

Cut from the old figure (all still in `figures/w_q3_zeroshot.png`): panel a (shift in the
log-odds of answering "replay", with the placebo of a one-token split in a user turn); panel c
(the same question after reasoning, against a same-ids noise floor); n under each model name; the
daggers for the three models that are not served deterministically (Qwen3.5-397B, Nemotron-550B,
DeepSeek-V4.1), whose nulls are looser. Placebo AUROC for Qwen3.8-27B: 0.487 (plain question) and
0.489 (mechanism explained), `e1_zeroshot/stats.json: user1|Qwen3.8-27B|<prompt>.auroc`.

Round 2 added: nothing; the placebo was considered as a second pair of markers and left out
(twelve more points that cannot be told from chance at this scale).

Values: `e1_zeroshot/stats.json`, keys `natural|<model>|naive` and `natural|<model>|informed`,
field `auroc` (value, `ci`, `n`); each is asserted to be the value printed in section 1 of
`e1_zeroshot/tables.md`. n = conversations with a natural quirk.

| model | plain question | mechanism explained | n |
|---|---|---|---|
| Qwen3.8-27B | 0.507 [0.503, 0.512] | 0.512 [0.506, 0.518] | 793 |
| Qwen3.6-35B | 0.499 [0.491, 0.508] | 0.496 [0.484, 0.507] | 807 |
| Qwen3.5-397B | 0.508 [0.500, 0.515] | 0.496 [0.485, 0.508] | 714 |
| Nemotron-550B | 0.501 [0.492, 0.509] | 0.503 [0.489, 0.518] | 460 |
| DeepSeek-V4.1 | 0.508 [0.491, 0.526] | 0.512 [0.488, 0.538] | 620 |
| GLM-5.3 | 0.492 [0.480, 0.504] | 0.497 [0.471, 0.523] | 774 |

## fig06_inside

`figures/blog/fig06_inside.png` (old: `figures/w_q4_internal_signal.png`). Width `bs.W2`.

Title: Linear probe for live vs. replayed context

Legend: Natural quirk (blue diamonds, heavier line; Qwen3.8-27B) · Natural quirk, Qwen3.6-35B
(open blue diamonds, dashed line) · One token per character (purple squares) · One random split
(orange triangles) · Re-cut user word (grey circles) · Chance (dashed grey line).

1. Key point: inside the model the live-or-replay signal is weak at the quirk and gone by the
   question, while other tokenization changes stay readable.
2. Form: line chart, probe AUROC against distance after the differing token, and a separate
   narrow strip on the same y axis for the position of the question, which is not a distance:
   points only, nothing connecting them to the lines. AUROC axis with 0, a break, then 0.5 to 1.0.
3. Cut: layer bands, end-of-turn points and the whole likelihood panel; round 2 also cut the
   line labels at the left ends and the two printed values.
4. Look: the natural quirk in the fixed blue of internal signals, heavier; two other changes in
   `EXTRA` colours, thinner; the user-turn change in grey because it is a control; one marker
   shape per colour; in the strip the two models sit side by side.
5. Text: two axis labels, "Question", a six-entry legend below the panels.

**Caption.** AUROC of a linear probe on the residual stream that saw one context and had to say
which of two tokenizations of the same text it was: at 0 to 128 tokens after the last differing
token (lines) and, in the separate strip, at the position of the question. Blue diamonds are the
natural quirk, live ids against their re-tokenization, in Qwen3.8-27B (layer 32 of 64; filled,
heavier line) and in Qwen3.6-35B (layer 20 of 40; open, dashed). The thinner lines are three other
changes against the canonical text in Qwen3.8-27B: the same span cut one token per character
(purple squares), one random split of the same span (orange triangles) and, as a control, a re-cut
word in the preceding user turn (grey circles). Bars are 95% bootstrap intervals over test
conversations (959 and 1,059 for the natural quirk, 283 and 335 of them at 128 tokens); the dashed
line is chance and the axis is broken between 0 and 0.5. The question lay a median of 111 tokens
after the quirk, and the higher values there do not come from which conversations reach 128
tokens: the position the answer is read from holds more than an ordinary token at the same
distance. The natural quirk read 0.70 (0.72 in Qwen3.6-35B) at the token itself, 0.52 (0.50) eight
tokens later and 0.52 (0.53) at the question, while the other changes still read 0.60 to 0.76
there: tokenization information reached the question, the live-or-replay signal did not.

Cut from the old figure (all still in `figures/w_q4_internal_signal.png`): the band and bars for
the range over layers 8 to 64; the end-of-turn position; panel b (the model's own token
probabilities: at most AUROC 0.70 on pairs that differ, 0.52-0.53 on a realistic mix); the three
other changes for Qwen3.6-35B (at the question: 0.67 per character, 0.55 random split, 0.65 re-cut
user word).

Round 2 added: the natural quirk in the second model, Qwen3.6-35B. Two of its estimates are a
hair under chance (0.499 at 32 tokens, 0.498 at 64, intervals reaching 0.5); the axis break was
kept because every interval reaches chance.

Values: `e5_probes/probes_<run>.jsonl.gz` (`Qwen3.8-27B_bf16`, layer 32; `Qwen3.6-35B-A3B_bf16`,
layer 20), rows with `probe` = lr and `train` = `test` = the series (`natural`, `char`, `split`,
`placebo`); `auroc` with `auroc_lo`, `auroc_hi`. The Qwen3.8-27B natural values at 0 and 8 tokens
and at the question are asserted against `e5_probes/SUMMARY.md`. The old script read the same
numbers from `probes_<run>.csv`, which is not committed. On the question against the same
distance, `e5_probes/SUMMARY.md` (end of section 8): "the end-of-turn token and the answer position
hold more than ordinary tokens at the same distance (27B split, layer 32: 0.77 at 64 tokens, 0.91
at the answer position 111 tokens away)", a paired measure; the single-context values plotted here
show the same gap (one random split: 0.51 at 64 and 128 tokens, 0.60 at the question).

| position | Natural quirk | One token per character | One random split | Re-cut user word | Natural quirk, Qwen3.6-35B | n test (natural: Qwen3.8-27B, Qwen3.6-35B) |
|---|---|---|---|---|---|---|
| 0 | 0.697 [0.676, 0.718] | 0.999 [0.999, 1.000] | 0.881 [0.870, 0.893] | 0.983 [0.978, 0.988] | 0.721 [0.703, 0.740] | 959, 1059 |
| 1 | 0.629 [0.612, 0.646] | 0.986 [0.982, 0.989] | 0.802 [0.789, 0.815] | 0.941 [0.932, 0.950] | 0.616 [0.599, 0.633] | 959, 1059 |
| 2 | 0.585 [0.572, 0.598] | 0.964 [0.957, 0.970] | 0.752 [0.740, 0.766] | 0.868 [0.854, 0.882] | 0.583 [0.570, 0.596] | 959, 1059 |
| 4 | 0.564 [0.552, 0.577] | 0.866 [0.852, 0.880] | 0.666 [0.654, 0.678] | 0.831 [0.817, 0.846] | 0.542 [0.531, 0.553] | 818, 915 |
| 8 | 0.517 [0.513, 0.522] | 0.734 [0.718, 0.751] | 0.574 [0.567, 0.582] | 0.771 [0.756, 0.786] | 0.504 [0.499, 0.509] | 768, 848 |
| 16 | 0.504 [0.502, 0.507] | 0.617 [0.607, 0.629] | 0.536 [0.532, 0.541] | 0.726 [0.711, 0.741] | 0.505 [0.500, 0.509] | 765, 842 |
| 32 | 0.512 [0.509, 0.517] | 0.633 [0.622, 0.646] | 0.542 [0.537, 0.547] | 0.648 [0.635, 0.660] | 0.499 [0.495, 0.504] | 759, 836 |
| 64 | 0.504 [0.502, 0.506] | 0.540 [0.536, 0.547] | 0.514 [0.512, 0.518] | 0.580 [0.570, 0.590] | 0.498 [0.494, 0.501] | 567, 644 |
| 128 | 0.503 [0.500, 0.506] | 0.524 [0.520, 0.530] | 0.507 [0.505, 0.511] | 0.552 [0.543, 0.563] | 0.502 [0.495, 0.508] | 283, 335 |
| question | 0.523 [0.516, 0.531] | 0.760 [0.748, 0.773] | 0.600 [0.593, 0.608] | 0.709 [0.696, 0.723] | 0.529 [0.514, 0.543] | 959, 1059 |

n test at 0 tokens, Qwen3.8-27B: 959 (Natural quirk), 955 (One token per character), 909 (One random split), 959 (Re-cut user word); n train (natural) 2434 and 2938.
