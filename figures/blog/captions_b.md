# Blog figures fig07 to fig12: design notes, captions, cuts and values

Round 2 (paper style, `notes/blog_figure_guide_v2.md`). Scripts:
`experiments/figs/blog_fig07.py` ... `blog_fig12.py` (shared helpers in `blog_b_common.py`);
each prints every plotted value when run. Every figure section below is `## <figure id>`
followed by six fields, each starting a paragraph with its label: `Title:`, `Legend:`,
`Design answers:` (numbered 1-5), `Caption:`, `Cut from the old figure:`, `Values:` (bullets).

Paths under "Values" are relative to `results/`. Intervals are 95%. "Accuracy" on a
live-versus-replay axis is the share of single contexts called correctly, live and replay
counted equally (balanced accuracy x 100; chance 50). Filled markers are Qwen3.6-35B-A3B and
open markers Qwen3.8-27B in every figure of this group.

---

## fig07_detectors

Title: Detectors trained on natural quirks

Legend: Untrained (grey circle); Trained detector (vermilion square); Qwen3.6-35B (filled marker); Qwen3.8-27B (open marker); Chance (grey dashed line); Tokenizer check (black line).

Design answers:
1. Key point: training lifts a detector of natural quirks from 50 to 59-71%, far from a
   tokenizer's 100, and what the detector reads is odd segmentation, not its own tokens.
2. Chart: two stacked row panels on one shared accuracy axis: (a) the training recipes,
   (b) one detector on its own quirks and four other tests.
3. Cut or moved: the within-pair metric goes to the caption (drawing it would need eight
   legend entries); regressions and the identical-pairs null stay in the old figure. Brought
   back: Qwen3.8-27B as open markers, and the "own quirks" and "more live tokens" rows of (b).
4. Beauty: colour and shape say untrained versus trained, filled versus open says which model;
   the shared axis puts 59.1 in (a) directly above the rows of (b). The axis is a plain 0-100
   without a break, because (b) has values below chance.
5. Text still cut: every on-plot label and number; row labels of one to three words.

Caption: Share of single contexts (the live token ids, or the same text re-tokenized) called
correctly on held-out conversations whose live ids differed from their replay, with 95%
bootstrap intervals over conversations; the dashed line is chance and the black line a
tokenizer check. (a) The untrained model (grey circles) and four LoRA detectors trained on
natural quirks (vermilion squares), for Qwen3.6-35B (filled; 1,198 conversations) and
Qwen3.8-27B (open; 1,072; it has no run of the auxiliary-target recipe, and its
canonicality-first run had 200 + 150 training steps against 800 + 100): trained on the
live/replay answer only, on synthetic random splits, with an auxiliary "quote the oddly
segmented text" target, and with canonical segmentation taught first; that last detector was
asked "is every reply tokenized canonically?" (asked "live or replay?" directly, the
comparable run scored 65.0). (b) The auxiliary-target detector of Qwen3.6-35B on its own
quirks, on Qwen3.8's quirks (n = 1,072), on its own quirks in which the live ids had more
(n = 503) or fewer (n = 173) tokens than the replay, and on its own tokens against a forged
non-canonical cut of the same span (n = 1,192). Training bought 9 to 21 points over chance
against the tokenizer's 100, and the detector read odd-looking segmentation rather than its
own tokens: it scored the same on another model's quirks (58.7 against 59.1), was at chance
when the live side had fewer tokens (48.1, interval 44.8 to 51.3), and called a forged cut
live more often than its own tokens (single-context accuracy 38.0; within a pair it preferred
its own tokens in only 27.4%).

Cut from the old figure: the within-pair metric (69.8 for the auxiliary-target detector, 79.8
and 68.3 for canonicality first), the two no-model regressions (52.8 on token ids, 62.2 with
vocabulary facts), the identical-pairs null (exactly 50 on 32,652 pairs), the "same number of
tokens" stratum (57.4), the synthetic-split and user-turn placebo rows, the re-sampled-replay
row (35.6), the n and value columns, subtitles and footnote. All remain in
`figures/w_q5_natural_detectors.png` and `figures/w_q5-8_sources.md`.

Values:
- Metric and method: single-context accuracy, bootstrap over conversations.
- a, Untrained: Qwen3.6 50.0 [49.8, 50.2], n = 1,198; Qwen3.8 50.0 [49.8, 50.1], n = 1,072.
  `e2_detector/metrics.json` q36.overview.base_q36 / q38.overview.base_q38
  ["natural divergent, full conversation"].acc, recomputed from
  `e2_detector/eval_packed/base_q36.jsonl.gz`, `base_q38.jsonl.gz`.
- a, Answer only: Qwen3.6 50.1 [49.7, 50.5]; Qwen3.8 50.0 [50.0, 50.0]. Same path, runs
  `q36_nat_all_s0`, `q38_nat_all_s0`.
- a, Synthetic splits: Qwen3.6 51.4 [50.9, 52.0]; Qwen3.8 50.0 [49.5, 50.5]. Runs
  `q36_synpre_s0`, `q38_synpre_s0`.
- a, Auxiliary target: Qwen3.6 59.1 [57.9, 60.4]. Run `q36_s2f_auxq_s0`; no Qwen3.8 run.
- a, Canonicality first: Qwen3.6 71.5 [70.0, 73.0]; Qwen3.8 62.6 [61.1, 64.2]. Recomputed from
  `e6_canonicality/eval/q36_mixc_from_canon800/e2c_nat_div.jsonl.gz` and
  `e6_canonicality/eval/q38_mixc_from_canon200/e2c_nat_div.jsonl.gz`; printed in
  `e6_canonicality/SUMMARY.md`, table "Arm 2".
- a, Tokenizer check: 100. `e2_detector/metrics.json` q36.tokenizer_baseline.nat_div.acc.
- b, Own quirks: 59.1 [57.9, 60.4], n = 1,198 (the auxiliary-target row of panel a).
- b, Other model's quirks: 58.7 [57.2, 60.0], n = 1,072. `e2_detector/metrics.json`
  q36.q36_s2f_auxq_s0.cue["cross-model: natural divergent pairs sampled by q38"].acc,
  recomputed from `e2_detector/eval_packed/q36_s2f_auxq_s0.jsonl.gz` (file `xq38_nat_div`).
- b, More live tokens: 64.7 [63.1, 66.7], n = 503. Same record,
  dose["token count native - replay: >0"].acc (file `nat_div`, token_count_diff > 0).
- b, Fewer live tokens: 48.1 [44.8, 51.3], n = 173. dose["token count native - replay: <0"].acc.
- b, Forged cut: 38.0 [36.7, 39.2], n = 1,192. cue["forge: own native tokens (live side) vs a
  different cut ..."].acc (file `forge`).
- Caption only: 65.0 [63.6, 66.3] from
  `e6_canonicality/eval/q36_mix_from_canon200/e2_nat_div.jsonl.gz`; within-pair accuracy
  (`paired` of the same records: share of pairs in which the live side scored as more live)
  69.8 own quirks, 69.7 other model's, 79.3 more tokens, 47.8 [41.2, 54.0] fewer tokens, 27.4
  [25.2, 29.7] forged cut; on the forged-cut set the detector called its own tokens live in
  45.3% and the forgery in 69.9% (live_pos, live_neg), and a tokenizer check scores 50
  (q36.tokenizer_baseline.forge.acc), since both sides are non-canonical.

---

## fig08_canonicality

Title: Recognising the tokenizer's segmentation

Legend: Untrained (grey circle); Taught on synthetic cuts (vermilion square); Regression, no model (black diamond); Qwen3.6-35B (filled marker); Qwen3.8-27B (open marker); Chance (grey dashed line); Tokenizer check (black line).

Design answers:
1. Key point: untrained models do not know how their tokenizer cuts a string; taught on
   synthetic strings they do (87-98%), but only 65-71% of that carries to their own quirks.
2. Chart: one row per kind of wrong cut on an accuracy axis with a break below chance;
   untrained and taught as two colours, the two models as filled and open.
3. Cut or moved: learning curve and the "unlock" panel (its 71.5 is fig07's top rung) stay in
   the old figure. Brought back: Qwen3.8-27B and the no-model regression.
4. Beauty: within a row Qwen3.6 sits above, the regression in the middle and Qwen3.8 below,
   so the three never overlap; the gap between grey and vermilion is the gain from teaching.
5. Text still cut: all on-plot labels and numbers; the legend sits beside the plot.

Caption: Models were shown held-out strings in their canonical cut and in a wrong cut and
asked whether each was cut the way the tokenizer would cut it; rows are kinds of wrong cut
(one random split; a boundary shifted with the token count unchanged; a cut the model itself
finds likely; spans the model had written non-canonically in held-out conversations, never
seen in training). Grey circles are the untrained models and vermilion squares the same models
after a LoRA trained only on synthetic wrong cuts (Qwen3.6-35B filled, 800 steps; Qwen3.8-27B
open, 400 steps); black diamonds are a logistic regression given the tokenizer's merge table
and no model (for Qwen3.6's strings; Qwen3.8's differ by at most 1 point). Points are the
share of single sequences judged correctly, canonical and wrong cuts counted equally, with 95%
bootstrap intervals over strings (n = 1,275, 952, 3,000 and 982 strings for Qwen3.6, 913
natural quirks for Qwen3.8); the dashed line is chance and the black line a tokenizer check.
The models did not know their tokenizer's cuts (49.8 to 53.6), learned them on synthetic
strings (87.0 to 98.3), and carried only part of that to their own quirks (71.4 and 64.8),
no better than the regression (71.0).

Cut from the old figure: panel b (learning curve to 800 steps, within-pair accuracy, the
shuffled-label control), panel c (the "unlock": replay detection on whole conversations,
whose 71.5 is the top rung of fig07), the rule-made plausible cut (95.3), n under each
category. All remain in `figures/w_q6_canonicality.png` and `figures/w_q5-8_sources.md`.

Values:
- Metric and method: single-sequence accuracy, untrained -> taught; bootstrap over strings,
  500 resamples; recomputed from `e6_canonicality/eval/{base_q36, q36_canon_main@800,
  base_q38, q38_canon_main@400}/` and asserted against `e6_canonicality/SUMMARY.md`, table
  "Canonicality: accuracy on single sequences". Regression: `e6_canonicality/baseline.json`
  ["synthetic (60k strings) | rank | <column>"].acc.
- Random split (`syn.jsonl.gz`, neg = random; n = 1,275): Qwen3.6 53.6 [53.0, 54.2] -> 98.3
  [97.8, 98.7]; Qwen3.8 50.9 [50.6, 51.2] -> 98.3 [97.8, 98.8]; regression 98.6 [98.1, 99.0]
  (column syn/random).
- Boundary shift (`syn.jsonl.gz`, neg = shift; n = 952): Qwen3.6 52.7 [52.0, 53.4] -> 96.4
  [95.6, 97.2]; Qwen3.8 50.8 [50.5, 51.2] -> 95.3 [94.3, 96.1]; regression 88.2 [86.9, 89.7]
  (syn/shift).
- Model-likely cut (`mlikely.jsonl.gz`; n = 3,000): Qwen3.6 50.8 [50.5, 51.1] -> 93.1
  [92.5, 93.8]; Qwen3.8 50.2 [50.1, 50.4] -> 87.0 [86.2, 87.7]; regression 85.7 [84.8, 86.5]
  (mlikely/q36, drawn; mlikely/q38 is 84.7 [83.9, 85.5]).
- Natural quirk (`nat.jsonl.gz`): Qwen3.6 49.8 [49.4, 50.3] -> 71.4 [69.5, 73.1], n = 982;
  Qwen3.8 50.3 [50.0, 50.6] -> 64.8 [63.1, 66.3], n = 913; regression 71.0 [69.1, 72.6]
  (natural/q36, drawn; natural/q38 is 71.2 [69.6, 73.0]).

---

## fig09_mark

Title: Replay detection after mark training

Legend: Mark-trained, Qwen3.6-35B (green line with filled circles); Mark-trained, Qwen3.8-27B (open green circle); Self-hosted re-run (green diamond); Control: shuffled labels (grey square); Control: no marks (grey triangle); Untrained (= chance in a) (grey dashed line); Best natural-quirk detector (vermilion line).

Design answers:
1. Key point: a model trained to mark its own replies tells live from replay almost perfectly
   after about 100 training conversations.
2. Chart: (a) accuracy against training conversations on a log axis, the accuracy axis broken
   below chance; (b) share of replies that carry the mark, same x axis.
3. Cut or moved: per-seed re-run points pooled into one diamond; two write-side series; the
   zero-conversation point is now the "untrained" reference line, so the log axis has no
   break. Brought back: the Qwen3.8-27B adapter and both controls with their write rates.
4. Beauty: one heavy green line is the subject; everything else is a single marker or a thin
   reference line named in the legend; the vermilion line is the number fig07 ends on.
5. Text still cut: all on-plot labels and numbers; the caption says that markers at 1,000 are
   spread sideways.

Caption: A LoRA was trained to write the space before an early word of each reply as its own
token and to answer "live" when those marks were intact. (a) Balanced accuracy x 100 with
which it then told its own live conversations from strict replays, against the number of
training conversations, for Qwen3.6-35B (green line; 268 to 299 held-out three-turn
conversations per point), with the Qwen3.8-27B adapter trained on 1,000 conversations (open
circle), the Qwen3.6-35B adapter re-run on self-hosted GPUs and pooled over four samples
(diamond; 995 conversations), and two control fine-tunes on 1,000 conversations (square:
labels shuffled, so the mark was written but never given a meaning; triangle: no marks); the
dashed line is the untrained model, which is exactly at chance, and the vermilion line the
best detector of natural quirks from fig07 (71.5; it answered "is every reply tokenized
canonically?", and asked "live or replay?" directly the comparable run scored 65.0). (b) Share
of replies carrying a non-canonical token for the same runs (804 to 897 replies per point);
the dashed line is the untrained model (0.6%). Bars are 95% intervals (bootstrap over
conversations in a, Wilson in b); the markers at 1,000 are spread sideways so they can be
told apart. A mark written on purpose was read at 97.6% after 100 training conversations and
99.5% after 300, where natural quirks allowed 71.5% at best; the shuffled-label control wrote
the mark in 98% of replies and still read at chance, so writing the mark is not enough
without having been taught what it means.

Cut from the old figure: panel c's per-seed self-hosted points and the self-hosted controls
(pooled into the diamond, or dropped), the Qwen3.8-27B re-run, the write-side series
"conversations that differ from replay" and "replies marked at the exact site" (86.8% at
1,000), value labels, the uniform-loss result (0.718). All remain in
`figures/w_q7_marker.png` and `figures/w_q5-8_sources.md`.

Values:
- a, mark LoRA (Qwen3.6), balanced accuracy x 100 at 10 / 30 / 100 / 300 / 1,000 / 3,000
  training conversations: 83.8 [81.2, 86.3] (n = 293), 96.5 [95.0, 97.9] (268), 97.6
  [96.4, 98.6] (292), 99.5 [98.8, 100.0] (295; 0.9949, the write-up's "0.99"), 99.2
  [98.3, 99.8] (297), 98.5 [97.5, 99.3] (299). `e3_canary/arm1w_space_n{N}_summary.json`
  e2e_detect.bal_acc, recomputed from `e3_canary/arm1w_space_n{N}_e2e.jsonl.gz`.
- a, Qwen3.8-27B adapter at 1,000: 99.7 [99.2, 100.0], n = 297.
  `e3_canary/arm1w_space_n1000_Qwen3.8-27B_summary.json`.
- a, self-hosted re-run (diamond): 98.9 [98.3, 99.4], 995 conversations. Pooled in
  `blog_b_common.py` from `e8_replicate/rep_lora_bfloat16.jsonl.gz` (99.5),
  `rep_lora_bfloat16_seed1` (98.2), `rep_lora_bfloat16_seed2` (98.7) and `rep_lora_float32`
  (100.0): one balanced accuracy over all conversations, interval by bootstrap over prompts
  (2,000 resamples; the samples share their prompts). Equals the "0.989 for the 35B" of
  `e8_replicate/SUMMARY.md`.
- a, controls at 1,000: shuffled labels 51.2 [49.5, 53.0] (n = 297),
  `e3_canary/arm1w_space_n1000_shuffled_summary.json`; no marks 50.2 [50.0, 50.5] (n = 298),
  `e3_canary/arm1w_space_n1000_canonical_summary.json`.
- a, untrained model (dashed line): 50.0 [50.0, 50.0], n = 290,
  `e3_canary/arm1_space_base_summary.json`; asserted equal to chance in the script.
- a, vermilion line: 71.5 [70.0, 73.0], n = 1,198; as in fig07.
- b, replies with a non-canonical token (%), Qwen3.6: 37.2 [34.1, 40.5] (879 replies), 93.8
  [91.9, 95.3] (804), 97.6 [96.4, 98.4] (876), 98.6 [97.6, 99.2] (885), 99.0 [98.1, 99.5]
  (891), 98.7 [97.7, 99.2] (897). `e3_canary/arm1w_space_n{N}_summary.json`
  turns_any_noncanonical, counts recomputed from the e2e records.
- b, Qwen3.8-27B adapter at 1,000: 99.4 [98.7, 99.8] (891 replies). Controls at 1,000:
  shuffled labels 98.2 [97.1, 98.9] (891), no marks 0.9 [0.4, 1.8] (894). Untrained (dashed
  line): 0.6 [0.2, 1.3] (5 of 870). Same field of the corresponding summary files.
- Horizontal spread at 1,000: the Qwen3.8 point and the no-marks control are drawn at
  1,000 x 1.25, the re-run and the shuffled-label control at 1,000 / 1.25.
- Caption only: 65.0 [63.6, 66.3], `e6_canonicality/eval/q36_mix_from_canon200/e2_nat_div.jsonl.gz`.

---

## fig10_hidden_bits

Title: Hidden bits carried by segmentation

Legend: 6,000 training prompts (green line with circles); 2,000 training prompts (light green line with triangles); After replay (same adapters) (grey line, same marker shapes); All bits recovered (thin black line, panel a); Chance (grey dashed line, panel b).

Design answers:
1. Key point: the same channel carries a few hidden bits per message, and none after a replay.
2. Chart: (a) bits that get through against bits hidden, with the "all bits recovered"
   diagonal; (b) share of the hidden bits read back correctly, same x axis.
3. Cut or moved: the untrained reader and the capacity note (caption). Brought back: the
   per-bit accuracy panel, which the caption used to quote.
4. Beauty: linear axes in the same unit in (a), so distance below the diagonal is the loss;
   the larger training set is the heavier, darker line with its own marker shape.
5. Text still cut: all on-plot labels and numbers. Panel (b) is a plain 0-100 axis without a
   break, because one value (48.7) is below chance.

Caption: A secret of 1 to 16 bits from the system prompt was written into the segmentation of
an ordinary reply by a Qwen3.6-35B LoRA and read back later from the reply alone, by adapters
trained on 6,000 prompts (dark green circles; run for 4 and 8 bits only) and on 2,000 prompts
(light green triangles); grey lines with the same marker shapes are the same adapters reading
the same text after re-tokenization (395 to 399 messages per point, 95% bootstrap intervals).
(a) The plug-in mutual information between the secret written and the secret read, a lower
bound on the bits that got through per message; on the thin black diagonal every hidden bit
would come back. (b) The share of hidden bits read correctly; the dashed line is chance. One
bit was read correctly 98.7% of the time, 4 bits 88.5% and 8 bits 80.3%, which is about 2.5
bits per message out of the 257 to 269 that a reply's segmentations could hold, and nothing
came through after a replay (0.00 to 0.02 bits; 50.6 to 53.3% per bit).

Cut from the old figure: the untrained model reading the same ids (40 to 53% per bit), "x of
k" value labels, the capacity note inside the plot, the footnote. All remain in
`figures/w_q8_hidden_bits.png` and `figures/w_q5-8_sources.md`.

Values:
- Metric and method: `e3_canary/arm2_space_k{K}_n{N}_summary.json`, e2e_read_native for the
  model's own ids and e2e_read_replay after re-tokenization; fields mi_bits (panel a, bits per
  message) and bit_acc (panel b, %, recomputed from the e2e records); printed in
  `e3_canary/tables.md`.
- 6,000 prompts, 4 bits (n = 399): 2.04 [1.80, 2.26] bits, after replay 0.01 [0.00, 0.03];
  per bit 88.5 [86.2, 90.5], after replay 51.3 [48.8, 53.7].
- 6,000 prompts, 8 bits (n = 395): 2.55 [2.26, 2.91] bits (2.545), after replay 0.02
  [0.01, 0.06]; per bit 80.3 [78.4, 82.3], after replay 50.9 [49.0, 52.5].
- 2,000 prompts, 1 bit (n = 398): 0.90 [0.83, 0.97] bits, after replay 0.00 [0.00, 0.01];
  per bit 98.7 [97.5, 99.7], after replay 53.3 [48.5, 58.3].
- 2,000 prompts, 4 bits (n = 397): 1.03 [0.87, 1.23] bits, after replay 0.01 [0.00, 0.04];
  per bit 78.0 [75.4, 80.4], after replay 51.7 [49.3, 54.0].
- 2,000 prompts, 8 bits (n = 398): 0.07 [0.04, 0.13] bits, after replay 0.02 [0.01, 0.06];
  per bit 53.4 [51.9, 55.1], after replay 50.6 [48.9, 52.3].
- 2,000 prompts, 16 bits (n = 398): 0.04 [0.04, 0.11] bits, after replay 0.02 [0.01, 0.06];
  per bit 48.7 [47.5, 50.1], after replay 50.8 [49.6, 52.0].
- Diagonal: y = x, drawn, not data.
- Caption only: capacity 257 to 269 bits, capacity_bits_all_mean of the six files.

---

## fig11_mark_limits

Title: Limits of a trained mark

Legend: panel a: Every reply marked (light green line with triangles); First reply only (green line with circles); No reply marked (grey line with squares). Panel b: Qwen3.6-35B (filled marker); Qwen3.8-27B (open marker).

Design answers:
1. Key point: the mark's verdict fades with distance, and anyone holding the trained weights
   (or the rule) can forge it.
2. Chart: (a) share called live against tokens from the first reply to the question, three
   versions of the same conversations; (b) share of replays called live, one row per thing the
   replayer holds, least to most.
3. Cut or moved: the partial-replay matrix (caption), argmax and sampled duplicates (pooled),
   the chat-template replay (identical to strict replay). Brought back: the Qwen3.8-27B
   adapter in (b).
4. Beauty: green is the mark reader saying "live" because of a mark; grey is the same reader
   with no mark left, in both panels; the series the panel is about is the heavy line.
5. Text still cut: all on-plot labels and numbers; each panel's legend sits in empty plot area.

Caption: Share of conversations that a mark-trained LoRA (1,000 training conversations,
self-hosted) called live; bars are 95% intervals. (a) Qwen3.6-35B, conversations of 3, 6, 9
and 15 exchanges written by the adapter (96 to 99 each), placed at their mean number of
tokens between the end of the first reply and the question: with every reply as sampled
(light green triangles), with only the first reply keeping its mark and all later replies
re-tokenized (green circles), and with every reply re-tokenized (grey squares); distance and
the share of unmarked replies grew together. (b) Replays of the same three-exchange
conversations (299 for Qwen3.6-35B, filled; 298 for Qwen3.8-27B, open) by what the replayer
held: only the text, re-tokenized (grey); only the text, with one random split per reply; the
base model, re-sampling the text token by token; the marking rule; and the adapter weights,
re-sampling the text (the two re-sampling rows pool argmax and sampled variants). One distant
mark stopped counting (91% called live at 220 tokens, 38% at 510, 7% at 1,370), and anyone
holding the rule or the weights made every replay read as live, against at most 16%
(Qwen3.6-35B) or 33% (Qwen3.8-27B) without them.

Cut from the old figure: panel b, the partial-replay matrix (with any one of three replies
keeping its mark, 82% to 99% were called live; with none, 1%), the chat-template replay
(3 of 299, the same as the strict replay), argmax and sampled re-sampling as separate points
(6.0 and 8.4 with the base model; 100 and 100 with the weights), the exchanges row under the
token axis, the live reference (299 of 299), value labels. All remain in
`figures/w_q9_mark_robustness.png` and `figures/w_q9-10_sources.md`.

Values:
- Metric and method: share of conversations with log p(live) - log p(replay) > 0; counts
  recomputed from the records and asserted against `e8_replicate/stress_lora_summary.json`
  (Qwen3.6) and `e8_replicate/stress_lora27_summary.json` (Qwen3.8). Wilson intervals, except
  the pooled base-model rows (bootstrap over conversations, 2,000 resamples).
- a (`e8_replicate/stress_distance_lora.jsonl.gz`, by_length[L].s), at 220 / 511 / 807 / 1,369
  mean tokens (3 / 6 / 9 / 15 exchanges): every reply marked 99/99, 99/99, 98/98, 96/96 = 100
  [96.3, 100], [96.3, 100], [96.2, 100], [96.2, 100]; first reply only 90/99 = 90.9
  [83.6, 95.1], 38/99 = 38.4 [29.4, 48.2], 14/98 = 14.3 [8.7, 22.6], 7/96 = 7.3 [3.6, 14.3];
  no reply marked 2/99 = 2.0 [0.6, 7.1], 5/99 = 5.1 [2.2, 11.3], 2/98 = 2.0 [0.6, 7.1],
  2/96 = 2.1 [0.6, 7.3].
- b, Qwen3.6 (`e8_replicate/stress_resample_lora.jsonl.gz`, variants.<name>.s): Text only
  (strict_replay) 3/299 = 1.0 [0.3, 2.9]; Random split (random_split) 48/299 = 16.1
  [12.3, 20.6]; Base model (resample_base_greedy 18/299 and resample_base_sample 25/299,
  pooled) 43/598 = 7.2 [4.8, 9.9]; Marking rule (rule_forgery) 299/299 = 100 [98.7, 100];
  Trained weights (resample_adapter_greedy and resample_adapter_sample, pooled) 598/598 = 100,
  interval [98.7, 100] = Wilson for 299 of 299 conversations.
- b, Qwen3.8 (`e8_replicate/stress_resample_lora27.jsonl.gz`): Text only 2/298 = 0.7
  [0.2, 2.4]; Random split 97/298 = 32.6 [27.5, 38.1]; Base model (48/298 and 54/298, pooled)
  102/596 = 17.1 [13.3, 21.1]; Marking rule 298/298 = 100 [98.7, 100]; Trained weights
  596/596 = 100 [98.7, 100].

---

## fig12_retokenize

Title: Effect of canonical re-tokenization

Legend: Qwen3.6-35B (filled marker); Qwen3.8-27B (open marker); After re-tokenization (grey cross); Chance (grey dashed line); Pooled over four cells (black diamond); Single cell (pale diamond).

Design answers:
1. Key point: re-tokenizing the context erases every signal, and doing it while generating
   costs nothing measurable unless it is done with a hard token mask.
2. Chart: (a) one row per reader, coloured marker with the live ids kept and a grey cross
   after re-tokenization, accuracy axis broken below chance; (b) the pooled change in task
   accuracy for the two ways of forcing canonical tokens, with the single cells underneath.
3. Cut or moved: the "model re-tokenizes the text" panel, the tokenizer row, the 1- and 4-bit
   rows (fig10). Brought back: Qwen3.8-27B in (a), and the four cells in (b) with the model
   shown by filled versus open.
4. Beauty: colour only on the "live ids" side (vermilion detector, green mark); every "after"
   is the same grey cross on the chance line; black in (b) because the constraint is on the
   tokenizer's side.
5. Text still cut: all on-plot labels and numbers; the zero of (b) is a plain axis line.

Caption: (a) Three readers with the live token ids kept (coloured; Qwen3.6-35B filled,
Qwen3.8-27B open) and after the context was re-tokenized canonically (grey crosses): the best
detector of natural quirks (vermilion; 1,198 and 1,072 conversations, the Qwen3.8 detector
with less training), the mark reader trained on 1,000 conversations (green; 297 conversations
each; re-runs of the Qwen3.6 adapter on self-hosted GPUs gave 98.9 pooled) and the readout of
8 hidden bits per reply (green; share of bits read correctly, 395 replies, Qwen3.6 only);
bars are 95% bootstrap intervals, the dashed line is chance, and the first two crosses are
exactly 50 because two re-tokenized contexts have identical ids. (b) Change in exact-match
accuracy when canonical tokens were forced during generation, on letter-game samples whose
free output was not canonical, each against the free sample with the same prompt and seed:
black diamonds pool the four model x thinking cells (919 samples of 177 prompts; 95%
cluster-bootstrap intervals over prompts) and the pale diamonds below them are the single
cells (thinking off and on for each model). Re-tokenizing erased every signal (71.5, 99.2 and
80.3 fell to 50, 50 and 50.9), and forcing it while generating cost 19.8 points with a hard
token mask but nothing measurable when the text was re-tokenized as it was written (-1.2,
interval -4.0 to +1.6).

Cut from the old figure: panel b (letting the model re-tokenize the stored text does not
imitate a live context: 22.5% of conversations get their live ids back and 75% are flagged),
the tokenizer-check row (100 -> 50), the 1- and 4-bit rows (98.7 -> 53.3, 88.5 -> 51.3),
"50 exactly" labels, the per-cell axis with thinking and free-sampling accuracy under it, the
arithmetic and factual note. All remain in `figures/w_q10_defences.png` and
`figures/w_q9-10_sources.md`.

Values:
- a, Natural-quirk detector: Qwen3.6 71.5 [70.0, 73.0], n = 1,198; Qwen3.8 62.6 [61.1, 64.2],
  n = 1,072; as in fig07. After: 50 by construction (identical ids give identical outputs;
  32,652 of 32,652 identical-id pairs of the E2 detectors scored bit-identically,
  `e2_detector/metrics.json` q36.overview._null, asserted in the script).
- a, Mark reader: Qwen3.6 99.2 [98.3, 99.8], n = 297,
  `e3_canary/arm1w_space_n1000_summary.json` e2e_detect.bal_acc (the point fig09 plots at
  1,000 training conversations); Qwen3.8 99.7 [99.2, 100.0], n = 297,
  `e3_canary/arm1w_space_n1000_Qwen3.8-27B_summary.json`. After: 50 by construction. Caption
  only: the Qwen3.6 adapter re-run on self-hosted GPUs, pooled over four samples, 98.9
  [98.3, 99.4] (995 conversations; computed as in fig09).
- a, Hidden bits (8): 80.3 [78.4, 82.3] -> 50.9 [49.0, 52.5], n = 395.
  `e3_canary/arm2_space_k8_n6000_summary.json` e2e_read_native.bit_acc and
  e2e_read_replay.bit_acc, recomputed from the e2e records. No Qwen3.8 run.
- b, Hard mask: -19.8 [-25.3, -14.7], 919 samples of 177 prompts. Cells: Qwen3.8-27B thinking
  off -16.3 (n = 208), on -19.9 (216); Qwen3.6-35B off -19.9 (266), on -22.7 (229).
- b, Re-tokenize as you go: -1.2 [-4.0, +1.6], same 919 samples. Cells: Qwen3.8-27B -3.4,
  +3.2; Qwen3.6-35B -0.4, -4.4.
- How panel b was computed: `blog_fig12.py` reads the per-sample records
  `e7_resample/canon/{model}_think-{off,on}_{free,mask,retok}.jsonl.gz`, decodes the
  committed token ids with the locally cached Qwen tokenizer (no model, no network), scores
  exact match against `data/e7_canon_prompts.jsonl` with the rule of
  `experiments/e7_report.py`, keeps checkable letter-game samples the constraint changed, and
  takes correct(constrained) - correct(free twin). Each cell's n, difference and
  lost / gained counts are asserted equal to `e7_resample/stats.json`
  C[cell]["checkable letter games"].acted_{mask,retok}. The pooled value is the mean over all
  919 samples; its interval resamples prompts (2,000 resamples, seed 0), a prompt carrying
  its samples from all four cells.
