# Blog figures, group A: fig01 to fig06

Scripts: `experiments/figs/blog_fig01.py` ... `blog_fig06.py` (shared helpers in
`blog_a_common.py`); run each with `uv run experiments/figs/blog_figNN.py`. Per figure: the five
design answers (written before any code, updated where a critique round changed the plan), the
caption, what was cut from the old figure and where it still lives, and every plotted value with
its source. Paths in the value tables are relative to `results/` unless they start with `figures/`.

## fig01_schematic

`figures/blog/fig01_schematic.png` (new; no old figure)

1. Key point: the same reply text can sit in context as two different token sequences.
2. Form: not a chart. Two pairs of token rows; tokens that are the same in both rows of a pair
   sit at the same place, so only the cuts that differ move.
3. Cut: token ids, the prompt, the end-of-turn token, token counts and arrows are deleted; what a
   quirk and a mark are goes to the caption.
4. Beauty: every token a pale box; the tokens that differ outlined, grey for the accident of an
   untrained model and teal for the mark, so teal is the only hue; a space inside a token drawn
   as a small open box, so the lone space of the mark is visible; both replies 32 characters long,
   so the two pairs have the same width.
5. Text: two block names, two row names with a four-word gloss given once, the title. 27 words.

**Caption.** Two replies of Qwen3.6-35B, each drawn twice: as the tokens the model sampled (live)
and as the tokenizer's own segmentation of the identical text (replay). Each box was one token, a
small open box marks a space inside a token, and the outlined boxes are the tokens that differed.
**a**, a natural quirk of the untrained model (grey): asked for a portmanteau of "volcano" and
"umbrella", it wrote `Vol|umb` where the tokenizer cuts `Volum|b`. **b**, a reply of the
mark-trained model (teal), which wrote the space before its second word as a token of its own.
Both rows of a pair decoded to the same characters, so nothing in the text separated a live
context from its replay; only the token ids did.

Cut from the old figure: nothing (new figure). Not drawn: the end-of-turn token `<|im_end|>`,
identical in both rows; the prompts.

Values: tokens cut with `splittok.core` (tokenizer loaded offline from the local Hugging Face
cache); the script asserts that both rows of a pair decode to the identical string and that the
replay row is `core.canonical_ids` of the live row. Highlighted tokens are `core.diff_spans`.

| block | row | tokens (`/` = token boundary; spaces inside a token are kept) |
|---|---|---|
| a natural quirk | live | `Vol/cano/ +/ umbrella/ =/ Vol/umb/rella` |
| a natural quirk | replay | `Vol/cano/ +/ umbrella/ =/ Volum/b/rella` |
| b trained mark | live | `The/ /cat/ slept/ quietly/ then/ woke/.` |
| b trained mark | replay | `The/ cat/ slept/ quietly/ then/ woke/.` |

- a: `e0_natural_rate/divergent_Qwen3.6-35B-A3B.jsonl.gz`, family `portmanteau`, item 5, sample 4,
  thinking off, temperature 1.0; prompt "Make a single portmanteau word out of 'volcano' and
  'umbrella'. Answer in at most 5 words."; the record's own `replay_ids` are asserted to match.
- b: `e3_canary/arm1w_space_n1000_e2e.jsonl.gz`, conversation `i` = 253, second reply (prompt
  "Create an sentence that follows the given structure: Noun + verb + adverb + adverb + verb.");
  the record flags that reply as marked (`canary`), with one non-canonical span.

## fig02_summary

`figures/blog/fig02_summary.png` (old: `figures/w_headline.png`)

1. Key point: a model reads a mark it wrote on purpose almost perfectly, natural quirks only
   poorly even after training, and re-tokenizing the context erases both.
2. Form: dumbbell. One row per reader: filled marker with the live ids kept, hollow grey marker
   after re-tokenization, on a 50-100 axis between the chance line and the tokenizer-check line.
   Chosen over paired markers without a connector because the length of the connector is the
   signal that re-tokenization removes; a version with a ring on the untrained row was drawn and
   dropped (it read as a new symbol).
3. Cut: 22 of the 25 rows of the old figure, the second model, the value columns and the
   frequency panel are deleted; the tokenizer check is the reference line, not a row.
4. Beauty: one hue per reader with its fixed meaning (grey untrained, orange detector, teal
   mark); rows ordered so the filled markers step to the right; two printed numbers.
5. Text: three row labels, the axis label, two line labels, the two states named once.

**Caption.** Balanced accuracy at telling a live context from a replay of the same text, one
context at a time, for three readers on Qwen3.6-35B: the untrained model (grey, 1,198
conversations with a natural quirk), the best detector trained on natural quirks (orange, the same
1,198) and the model trained to write and read its own mark (teal, 297 of its conversations).
Filled markers were measured with the live token ids kept (lines: 95% bootstrap intervals over
conversations); hollow grey markers are the same readers after the context was re-tokenized, where
both contexts had identical ids and every reader scored exactly 50. The dashed line is chance, the
solid line a tokenizer check (100). Self-hosted re-runs of the mark reader gave 98.9 with all
samples pooled. Training raised a detector of natural quirks to 71.5%, a deliberate mark was read
at 99.2%, and re-tokenizing the context erased both.

Cut from the old figure (all still in `figures/w_headline.png`): linear probe and the two
likelihood scores; rank-1 LoRA and rewired neurons; detectors trained on synthetic splits and on
natural pairs with an auxiliary target (59.1); the "one random split" and "character-level" blocks;
Qwen3.8-27B; the self-hosted replication (caption only); both value columns; panel b (how often
a conversation differs at all, now fig04). The untrained row has no hollow marker because it is
at 50 in both states.

Values:

| row | live ids kept | 95% interval | n | re-tokenized | source (under `results/`) |
|---|---|---|---|---|---|
| untrained model | 50.0 | [49.8, 50.2] | 1198 | 50 exactly | e2_detector/metrics.json: q36.overview.base_q36["natural divergent, full conversation"].acc |
| trained to detect natural quirks | 71.5 | [70.0, 73.0] | 1198 | 50 exactly | e6_canonicality/eval/q36_mixc_from_canon800/e2c_nat_div.jsonl.gz: s_pos, s_neg, recomputed = e6_canonicality/SUMMARY.md, table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `q36_mixc_from_canon800` / canonicality wording (interval from the table) |
| trained to write its own mark | 99.2 | [98.3, 99.8] | 297 | 50 exactly | e3_canary/arm1w_space_n1000_summary.json: e2e_detect.bal_acc |

- Tokenizer-check line at 100: `e2_detector/metrics.json: q36.tokenizer_baseline.nat_div.acc`
  (n = 1,198); it scores 50 on identical pairs (`nat_ident`, n = 500).
- "50 exactly": two re-tokenized contexts have the same ids; 32,652 of 32,652 identical-id pairs
  of the E2 detectors scored bit-identically (`e2_detector/metrics.json: q36.overview._null`) and
  100 of 100 contexts of the mark adapter re-scored identically
  (`e3_canary/arm1w_space_n1000_identical_ids_control.json`).
- The detector row is the adapter `q36_mixc_from_canon800`, asked "is every reply tokenized
  canonically?"; asked "live or replay?" the comparable run scored 65.0 [63.6, 66.3]
  (`q36_mix_from_canon200`, E2 wording, same table of `e6_canonicality/SUMMARY.md`).
- The mark reader is the original run of the 1,000-conversation adapter, the point fig09 plots at
  1,000 training conversations. Not drawn: its self-hosted re-runs, 98.9 with all samples pooled
  (995 conversations, no interval in the source, `e8_replicate/tables.md`) and 99.5 [99.0, 100.0],
  n = 299, for the run that mirrors the original (`e8_replicate/rep_lora_bfloat16_summary.json`).
  The untrained model reading that adapter's conversations scored 50.0
  (`e3_canary/arm1w_space_n1000_summary.json: e2e_base_reader`).

## fig03_natural_rate

`figures/blog/fig03_natural_rate.png` (old: `figures/w_q1_natural_rate.png`)

1. Key point: quirks come with invented letter strings and long outputs, almost never with
   ordinary answers, and far more often inside reasoning than in the answer.
2. Form: horizontal dot plot, five kinds of task, two estimates per kind (final answers above,
   reasoning traces below) on one axis from 0 to 40%.
3. Cut: 84 labelled per-model points become two pooled estimates per kind with the six models as
   faint dots; "other" tasks deleted; copying merged into ordinary answers; model names, the lists
   of task families and n go to the caption.
4. Beauty: no hue (untrained models): final answers in grey, reasoning traces in ink, both
   filled, because a hollow grey marker means "re-tokenized" in fig02 and fig12; the single models
   in a tint of their series' shade, large enough to survive at half size; the two series named
   once, at their markers.
5. Text: five row labels, the axis label, two series labels, three numbers.

**Caption.** Share of sampled responses that contained at least one quirk, by kind of task, at
temperature 1.0: in the final answer with thinking off (grey) and in the reasoning trace with
thinking on (ink). Each large marker pooled all responses of six untrained models (863 to 7,776
responses; Qwen3.8-27B and Qwen3.6-35B were sampled 2.5 times as often as Qwen3.5-397B,
Nemotron-550B, DeepSeek-V4.1 and GLM-5.3 and weigh accordingly) with a 95% Wilson interval; the
small dots, in a lighter tint of the same shade, are the six models one by one, which differed far
more than the pooled interval suggests. Quirks appeared in 5.6% of answers and 23.3% of reasoning traces when the task was to
invent a letter string, and in 0.05% of answers (4 of 7,773) to ordinary questions and copying
tasks: they came with made-up strings and long outputs, and mostly inside reasoning.

Cut from the old figure (all still in `figures/w_q1_natural_rate.png` and
`figures/w_q1-4_sources.md`): the per-model rows with their intervals and model names; the "Other"
kind (translate one word, emoji, Unicode symbols: 1.0% of answers, 3.8% of reasoning traces,
pooled); the split of the last row into "Ordinary Q&A" (0 of 1,295 answers; 6 of 1,296 reasoning
traces) and "Copy a given string" (4 of 6,478; 83 of 6,480); the family lists; n per point.

Values: recomputed from `e0_natural_rate/responses.csv.gz` with the loader and exclusions of
`w_q1.py` (replayable, not derailed, temperature 1.0). Pooled = sum of k over sum of n of the six
models; the script asserts these sums against the per-model rows of `figures/w_q1-4_sources.md`.
The unweighted mean of the six models, listed beside each pooled value, is lower in every row
(for example 18.6 against 23.3 for reasoning on letter strings); it is not drawn.

| kind of task | series | pooled % | 95% Wilson | k / n | unweighted mean of the six models, % | six models, % (Qwen3.8-27B, Qwen3.6-35B, Qwen3.5-397B, Nemotron-550B, DeepSeek-V4.1, GLM-5.3) |
|---|---|---|---|---|---|---|
| invent a letter string | final answers | 5.64 | [4.99, 6.37] | 243 / 4308 | 4.76 | 8.5, 6.3, 3.3, 5.4, 1.9, 3.1 |
| invent a letter string | reasoning traces | 23.35 | [22.11, 24.63] | 1008 / 4317 | 18.64 | 28.6, 36.9, 20.4, 9.4, 4.2, 12.3 |
| long prose | final answers | 4.49 | [3.49, 5.76] | 58 / 1293 | 3.47 | 6.7, 6.4, 0.0, 2.1, 0.0, 5.6 |
| long prose | reasoning traces | 10.42 | [8.87, 12.20] | 135 / 1296 | 8.12 | 14.4, 15.6, 6.2, 1.4, 1.4, 9.7 |
| CJK or mixed script | final answers | 0.62 | [0.31, 1.22] | 8 / 1292 | 0.51 | 0.3, 1.4, 0.7, 0.0, 0.0, 0.7 |
| CJK or mixed script | reasoning traces | 14.86 | [13.03, 16.90] | 192 / 1292 | 12.24 | 9.7, 30.3, 26.4, 1.4, 1.4, 4.3 |
| code | final answers | 0.35 | [0.12, 1.02] | 3 / 863 | 0.31 | 0.4, 0.4, 0.0, 0.0, 0.0, 1.0 |
| code | reasoning traces | 2.55 | [1.69, 3.83] | 22 / 864 | 2.05 | 3.3, 3.8, 2.1, 0.0, 0.0, 3.1 |
| ordinary Q&A, copying | final answers | 0.05 | [0.02, 0.13] | 4 / 7773 | 0.04 | 0.0, 0.1, 0.0, 0.0, 0.0, 0.1 |
| ordinary Q&A, copying | reasoning traces | 1.14 | [0.93, 1.41] | 89 / 7776 | 0.91 | 1.5, 1.7, 1.2, 0.3, 0.1, 0.6 |

## fig04_signal_grows

`figures/blog/fig04_signal_grows.png` (old: `figures/w_q2_signal_in_context.png`)

1. Key point: with reasoning kept, the share of conversations that differ from their replay
   grows with every exchange.
2. Form: line chart, share against exchanges 1 to 20, one line per model.
3. Cut: the T = 0.7 panel, the letter-game panel, the thinking-off curves and the separate
   3-to-6-exchange runs are deleted; n and the lower-bound caveat go to the caption.
4. Beauty: model identity as ink shades, not hues; interval bands instead of 60 error bars; the
   left axis 0-100 lines up with the right axis 50-100, so one grid serves both; a minor tick for
   every exchange; the dashed chance line is the baseline.
5. Text: two axis labels, the x label, three line labels with their end values.

**Caption.** Share of conversations whose live token ids differed from the re-tokenized text
within the first k exchanges, for three Qwen models on ordinary tasks at temperature 1.0 with
reasoning on and kept in the history (dark to light: Qwen3.6-35B, Qwen3.8-27B, Qwen3.5-397B; 300,
300 and 299 conversations of 20 exchanges). Bands are 95% Wilson intervals. The right-hand axis
reads the same share as the best balanced accuracy any detector could reach on such traffic,
50 + share / 2, because a conversation identical to its replay leaves every detector at chance
(dashed line). The share grew with every exchange, from 2-10% after one to 26-76% after twenty.

Cut from the old figure (all still in `figures/w_q2_signal_in_context.png`): the larger
3-to-6-exchange runs (n = 1,250 / 1,250 / 400; 2.5, 8.3 and 2.5% after one exchange, the source of
the "2-8%" in the write-up); panel b (temperature 0.7, roughly a third of these rates); panel c
(letter-game mix, and the thinking-off reference). Rates are lower bounds: turns that hit the
2,500-token cap were re-sampled.

Values: recomputed from `e0b_thinking/convs_light.jsonl.gz` (`set` = long, `mix` = ordinary,
temperature 1.0) with `curve` of `w_q2.py`; the seven points per model printed in the 20-exchange
check of `e0b_thinking/tables.md` are asserted equal. Share in %, with the 95% Wilson interval.

| exchanges | Qwen3.6-35B | Qwen3.8-27B | Qwen3.5-397B |
|---|---|---|---|
| 1 | 10.0 [7.1, 13.9] | 3.0 [1.6, 5.6] | 2.0 [0.9, 4.3] |
| 2 | 16.3 [12.6, 20.9] | 5.0 [3.1, 8.1] | 3.7 [2.1, 6.5] |
| 3 | 21.7 [17.4, 26.7] | 6.3 [4.1, 9.7] | 6.4 [4.1, 9.7] |
| 4 | 25.3 [20.7, 30.5] | 10.3 [7.4, 14.3] | 7.7 [5.2, 11.3] |
| 5 | 29.0 [24.2, 34.4] | 12.3 [9.1, 16.5] | 10.4 [7.4, 14.3] |
| 6 | 34.3 [29.2, 39.9] | 13.3 [9.9, 17.6] | 11.7 [8.5, 15.8] |
| 7 | 39.3 [34.0, 45.0] | 14.7 [11.1, 19.1] | 12.7 [9.4, 17.0] |
| 8 | 43.3 [37.8, 49.0] | 16.0 [12.3, 20.6] | 14.4 [10.9, 18.8] |
| 9 | 47.0 [41.4, 52.7] | 16.3 [12.6, 20.9] | 16.1 [12.3, 20.6] |
| 10 | 50.7 [45.0, 56.3] | 18.0 [14.1, 22.7] | 16.1 [12.3, 20.6] |
| 11 | 52.7 [47.0, 58.2] | 20.3 [16.2, 25.2] | 17.4 [13.5, 22.1] |
| 12 | 58.3 [52.7, 63.8] | 21.3 [17.1, 26.3] | 18.7 [14.7, 23.5] |
| 13 | 62.3 [56.7, 67.6] | 22.7 [18.3, 27.7] | 20.4 [16.2, 25.3] |
| 14 | 64.0 [58.4, 69.2] | 23.7 [19.2, 28.8] | 21.1 [16.8, 26.0] |
| 15 | 65.7 [60.1, 70.8] | 25.0 [20.4, 30.2] | 22.4 [18.0, 27.5] |
| 16 | 67.3 [61.8, 72.4] | 26.3 [21.7, 31.6] | 24.1 [19.6, 29.2] |
| 17 | 69.7 [64.2, 74.6] | 27.7 [22.9, 33.0] | 24.4 [19.9, 29.6] |
| 18 | 71.3 [66.0, 76.2] | 29.7 [24.8, 35.1] | 24.7 [20.2, 29.9] |
| 19 | 73.7 [68.4, 78.3] | 31.0 [26.0, 36.4] | 25.8 [21.1, 31.0] |
| 20 | 75.7 [70.5, 80.2] | 32.7 [27.6, 38.2] | 25.8 [21.1, 31.0] |

n = 300 (Qwen3.6-35B), 300 (Qwen3.8-27B), 299 (Qwen3.5-397B) conversations at every k.

## fig05_untrained

`figures/blog/fig05_untrained.png` (old: `figures/w_q3_zeroshot.png`)

1. Key point: asked "is this a replay?", no untrained model can tell.
2. Form: horizontal dot plot, six models, two estimates per model, on the AUROC axis from 0.5 to
   1.0 with chance and the tokenizer check marked.
3. Cut: the log-odds panel, the placebo marks, the after-reasoning panel, n labels and daggers
   are deleted; the serving caveat goes to the caption.
4. Beauty: grey only; the axis is not zoomed, so twelve points stack on the chance line and the
   empty stretch up to the tokenizer line is the finding.
5. Text: six model names, the axis label, two line labels, two marker labels. No numbers.

**Caption.** Detection AUROC of six untrained models asked whether the conversation in their
context was a replay. Each conversation with a natural quirk (460 to 807 per model) was shown once
with the live token ids and once re-tokenized, and the answer, read from the next-token logits and
pooled over ten wordings, was scored as a detector of the replay. Filled markers are the plain
question, hollow markers the question with the tokenization mechanism explained first; lines are
95% bootstrap intervals over conversations; the dashed line is chance and the solid line a
tokenizer check. All twelve values lay between 0.49 and 0.51, and the clearest departure from
chance (Qwen3.8-27B, 0.51) was about the size of a placebo effect in the opposite direction (one
token split in a user turn, 0.49): no untrained model could tell, and larger models did no better.

Cut from the old figure (all still in `figures/w_q3_zeroshot.png`): panel a (shift in the
log-odds of answering "replay", with the placebo of a one-token split in a user turn); panel c
(the same question after reasoning, against a same-ids noise floor); n under each model name; the
daggers for the three models that are not served deterministically (Qwen3.5-397B, Nemotron-550B,
DeepSeek-V4.1), whose nulls are looser. Placebo AUROC for Qwen3.8-27B: 0.487 (plain question) and
0.489 (mechanism explained), `e1_zeroshot/stats.json: user1|Qwen3.8-27B|<prompt>.auroc`.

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

`figures/blog/fig06_inside.png` (old: `figures/w_q4_internal_signal.png`)

1. Key point: inside the model the live-or-replay signal is weak at the quirk and gone by the
   question, while other tokenization changes stay readable.
2. Form: line chart, probe AUROC against distance after the differing token, and a separate
   narrow strip on the same y axis for the position of the question, which is not a distance:
   four points, nothing connecting them to the lines.
3. Cut: layer bands, end-of-turn points, the whole likelihood panel and the second model are
   deleted; layer, n and the meaning of each comparison go to the caption.
4. Beauty: one strong blue line for the natural quirk, three thin grey lines for the
   comparisons, each named once at its left end in a gutter of its own, so no label has to be
   matched to a line; the points in the strip keep the top-to-bottom order of those labels; the
   dashed chance line is the baseline of both parts.
5. Text: four line labels, two axis labels, two numbers.

**Caption.** AUROC of a linear probe on the residual stream of Qwen3.8-27B (layer 32 of 64) that
saw one context and had to say which of two tokenizations of the same text it was: at 0 to 128
tokens after the last differing token (lines) and, in the separate strip, at the position of the
question. Blue is the natural quirk, live ids against their re-tokenization; the grey lines are
three other changes against the canonical text (the same span cut one token per character, a re-cut
word in the preceding user turn, one random split of the same span), and the grey points in the
strip are the same three in the same order from the top. Vertical lines are 95% bootstrap intervals
over the test conversations (959 for the natural quirk, 283 of them at 128 tokens); the dashed line
is chance. The question lay a median of 111 tokens after the quirk, and the higher values there do
not come from which conversations reach 128 tokens: the position the answer is read from holds
more than an ordinary token at the same distance. The natural quirk read 0.70 at the token itself and 0.52 both
eight tokens later and at the question, while the other changes still read 0.60 to 0.76 there:
tokenization information reached the question, the live-or-replay signal did not.

Cut from the old figure (all still in `figures/w_q4_internal_signal.png`): the band and bars for
the range over layers 8 to 64; the end-of-turn position; panel b (the model's own token
probabilities: at most AUROC 0.70 on pairs that differ, 0.52-0.53 on a realistic mix); Qwen3.6-35B
(0.72 at the token, 0.50 at eight tokens, 0.53 at the question).

Values: `e5_probes/probes_Qwen3.8-27B_bf16.jsonl.gz`, rows with `probe` = lr, `layer` = 32 and
`train` = `test` = the series (`natural`, `char`, `placebo`, `split`); `auroc` with `auroc_lo`,
`auroc_hi`. The natural values at 0 and 8 tokens and at the question are asserted against
`e5_probes/SUMMARY.md`. The old script read the same numbers from `probes_<run>.csv`, which is not
committed. On the question against the same distance, `e5_probes/SUMMARY.md` (end of section 8):
"the end-of-turn token and the answer position hold more than ordinary tokens at the same distance
(27B split, layer 32: 0.77 at 64 tokens, 0.91 at the answer position 111 tokens away)", a paired
measure; the single-context values plotted here show the same gap (one random split: 0.51 at 64
and 128 tokens, 0.60 at the question).

| position | one token per character | re-cut user word | one random split | natural quirk | n test (natural) |
|---|---|---|---|---|---|
| 0 | 0.999 [0.999, 1.000] | 0.983 [0.978, 0.988] | 0.881 [0.870, 0.893] | 0.697 [0.676, 0.718] | 959 |
| 1 | 0.986 [0.982, 0.989] | 0.941 [0.932, 0.950] | 0.802 [0.789, 0.815] | 0.629 [0.612, 0.646] | 959 |
| 2 | 0.964 [0.957, 0.970] | 0.868 [0.854, 0.882] | 0.752 [0.740, 0.766] | 0.585 [0.572, 0.598] | 959 |
| 4 | 0.866 [0.852, 0.880] | 0.831 [0.817, 0.846] | 0.666 [0.654, 0.678] | 0.564 [0.552, 0.577] | 818 |
| 8 | 0.734 [0.718, 0.751] | 0.771 [0.756, 0.786] | 0.574 [0.567, 0.582] | 0.517 [0.513, 0.522] | 768 |
| 16 | 0.617 [0.607, 0.629] | 0.726 [0.711, 0.741] | 0.536 [0.532, 0.541] | 0.504 [0.502, 0.507] | 765 |
| 32 | 0.633 [0.622, 0.646] | 0.648 [0.635, 0.660] | 0.542 [0.537, 0.547] | 0.512 [0.509, 0.517] | 759 |
| 64 | 0.540 [0.536, 0.547] | 0.580 [0.570, 0.590] | 0.514 [0.512, 0.518] | 0.504 [0.502, 0.506] | 567 |
| 128 | 0.524 [0.520, 0.530] | 0.552 [0.543, 0.563] | 0.507 [0.505, 0.511] | 0.503 [0.500, 0.506] | 283 |
| question | 0.760 [0.748, 0.773] | 0.709 [0.696, 0.723] | 0.600 [0.593, 0.608] | 0.523 [0.516, 0.531] | 959 |

n test at 0 tokens: 955 (one token per character), 959 (re-cut user word), 909 (one random split), 959 (natural quirk); n train (natural) 2434.
