# Blog figures fig07 to fig12: design notes, captions, cuts and values

Round 2 (paper style, `notes/blog_figure_guide_v2.md`). Scripts:
`experiments/figs/blog_fig07.py` ... `blog_fig12.py` (shared helpers in `blog_b_common.py`);
each prints every plotted value when run. Every figure section below is `## <figure id>`
followed by six fields, each starting a paragraph with its label: `Title:`, `Legend:`,
`Design answers:` (numbered 1-5), `Caption:`, `Cut from the old figure:`, `Values:` (bullets).

Paths under "Values" are relative to `results/`. Intervals are 95%. "Accuracy" on a
live-versus-replay axis is the share of single contexts called correctly, live and replay
counted equally (balanced accuracy x 100; chance 50). Round 3
(`notes/blog_figure_guide_v3.md`): fig07, fig08, fig10, fig11 and fig12 show one model,
Qwen3.6-35B-A3B, with one marker shape and colour alone identifying a series.

---

## fig07_detectors

Title: Detectors trained on natural quirks

Legend: Untrained (grey circle); Trained detector (vermilion circle); Chance (grey dashed line); Tokenizer check (black line).

Design answers:
1. Key point: training lifts a detector of natural quirks from 50 to 59-71%, far from a
   tokenizer's 100, and what the detector reads is odd segmentation, not its own tokens.
2. Chart: two stacked row panels on one shared accuracy axis: (a) the training recipes,
   (b) one detector on its own quirks and four other tests.
3. Round 3: one model (Qwen3.6-35B-A3B), one marker per row, one marker shape; colour alone
   says untrained or trained.
4. Beauty: the shared axis puts 59.1 in (a) directly above the rows of (b). The axis is a
   plain 0-100 without a break, because (b) has values below chance.
5. Text still cut: every on-plot label and number; row labels of one to three words.

**Caption.** Share of single contexts (the live token ids, or the same text re-tokenized)
called correctly by Qwen3.6-35B on held-out conversations whose live ids differed from their
replay, with 95% bootstrap intervals over conversations; the dashed line is chance and the
black line a tokenizer check. (a) The untrained model (grey) and four LoRA detectors trained
on natural quirks (vermilion; 1,198 conversations): trained on the live/replay answer only,
on synthetic random splits, with an auxiliary "quote the oddly segmented text" target, and
with canonical segmentation taught first; that last detector was asked "is every reply
tokenized canonically?" (asked "live or replay?" directly, the comparable run scored 65.0).
(b) The auxiliary-target detector on its own quirks, on the quirks of another model
(Qwen3.8-27B's conversations; n = 1,072), on its own quirks in which the live ids had more
(n = 503) or fewer (n = 173) tokens than the replay, and on its own tokens against a forged
non-canonical cut of the same span (n = 1,192). Training bought 9 to 21 points over chance
against the tokenizer's 100, and the detector read odd-looking segmentation rather than its
own tokens: it scored the same on another model's quirks (58.7 against 59.1), was at chance
when the live side had fewer tokens (48.1, interval 44.8 to 51.3), and called a forged cut
live more often than its own tokens (single-context accuracy 38.0; within a pair it preferred
its own tokens in only 27.4%).

Cut from the old figure: in round 3, the Qwen3.8-27B detectors (open markers in panel a:
untrained 50.0, answer only 50.0, synthetic splits 50.0, canonicality first 62.6 [61.1, 64.2]
with less training; no auxiliary-target run), the filled/open model entries of the legend and
the square marker of trained detectors. Earlier: the within-pair metric (69.8 for the
auxiliary-target detector, 79.8 for canonicality first), the two no-model regressions (52.8
on token ids, 62.2 with vocabulary facts), the identical-pairs null (exactly 50 on 32,652
pairs), the "same number of tokens" stratum (57.4), the synthetic-split and user-turn placebo
rows, the re-sampled-replay row (35.6), the n and value columns, subtitles and footnote. All
remain in `figures/w_q5_natural_detectors.png` and `figures/w_q5-8_sources.md`.

Values:
- Metric and method: single-context accuracy, bootstrap over conversations; Qwen3.6-35B-A3B.
- a, Untrained: 50.0 [49.8, 50.2], n = 1,198. `e2_detector/metrics.json`
  q36.overview.base_q36["natural divergent, full conversation"].acc, recomputed from
  `e2_detector/eval_packed/base_q36.jsonl.gz`.
- a, Answer only: 50.1 [49.7, 50.5]. Same path, run `q36_nat_all_s0`.
- a, Synthetic splits: 51.4 [50.9, 52.0]. Run `q36_synpre_s0`.
- a, Auxiliary target: 59.1 [57.9, 60.4]. Run `q36_s2f_auxq_s0`.
- a, Canonicality first: 71.5 [70.0, 73.0]. Recomputed from
  `e6_canonicality/eval/q36_mixc_from_canon800/e2c_nat_div.jsonl.gz`; printed in
  `e6_canonicality/SUMMARY.md`, table "Arm 2".
- a, Tokenizer check: 100. `e2_detector/metrics.json` q36.tokenizer_baseline.nat_div.acc.
- b, Own quirks: 59.1 [57.9, 60.4], n = 1,198 (the auxiliary-target row of panel a).
- b, Other model's quirks: 58.7 [57.2, 60.0], n = 1,072. `e2_detector/metrics.json`
  q36.q36_s2f_auxq_s0.cue["cross-model: natural divergent pairs sampled by q38"].acc,
  recomputed from `e2_detector/eval_packed/q36_s2f_auxq_s0.jsonl.gz` (file `xq38_nat_div`).
  The detector is Qwen3.6's; only the test conversations come from Qwen3.8.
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
- Not drawn (Qwen3.8-27B, same files with `q38`): untrained 50.0 [49.8, 50.1], answer only
  50.0 [50.0, 50.0], synthetic splits 50.0 [49.5, 50.5], canonicality first 62.6 [61.1, 64.2]
  (`q38_mixc_from_canon200`), n = 1,072.

---

## fig08_canonicality

Title: Recognising the tokenizer's segmentation

Legend: Untrained (grey circle); Taught on synthetic cuts (vermilion circle); Regression, no model (black circle); Chance (grey dashed line).

Design answers:
1. Key point: an untrained model does not know how its tokenizer cuts a string; taught on
   synthetic strings it does (93-98%), but only 71% of that carries to its own quirks.
2. Chart: one row per kind of wrong cut on an accuracy axis with a break below chance.
3. Round 3: one model (Qwen3.6-35B-A3B) and one marker shape; colour alone says who judges
   (untrained model, taught model, regression without a model).
4. Beauty: within a row the model sits above and the regression below, so the gap between
   grey and vermilion is the gain from teaching and vermilion against black is what the model
   adds over a merge table.
5. Text still cut: all on-plot labels and numbers; the legend sits beside the plot.

**Caption.** Qwen3.6-35B was shown held-out strings in their canonical cut and in a wrong cut
and asked whether each was cut the way the tokenizer would cut it; rows are kinds of wrong
cut (one random split; a boundary shifted with the token count unchanged; a cut the model
itself finds likely; spans the model had written non-canonically in held-out conversations,
never seen in training). Grey is the untrained model, vermilion the same model after a LoRA
trained only on synthetic wrong cuts (800 steps), and black a logistic regression given the
tokenizer's merge table and no model. Points are the share of single sequences judged
correctly, canonical and wrong cuts counted equally, with 95% bootstrap intervals over
strings (n = 1,275, 952, 3,000 and 982 strings); the dashed line is chance, and a tokenizer
check would score 100. The model did not know its tokenizer's cuts (49.8 to 53.6), learned
them on synthetic strings (93.1 to 98.3), and carried only part of that to its own quirks
(71.4), no better than the regression (71.0).

Cut from the old figure: in round 3, Qwen3.8-27B (open markers: untrained 50.2 to 50.9,
taught 87.0 to 98.3 on synthetic cuts and 64.8 on its natural quirks), the filled/open model
entries of the legend, the square and diamond marker shapes, and the "Tokenizer check" line
at 100 (now a clause of the caption). Earlier: panel b (learning curve to 800 steps,
within-pair accuracy, the shuffled-label control), panel c (the "unlock": replay detection on
whole conversations, whose 71.5 is the top rung of fig07), the rule-made plausible cut
(95.3), n under each category. All remain in `figures/w_q6_canonicality.png` and
`figures/w_q5-8_sources.md`.

Values:
- Metric and method: single-sequence accuracy, untrained -> taught; bootstrap over strings,
  500 resamples; recomputed from `e6_canonicality/eval/{base_q36, q36_canon_main@800}/` and
  asserted against `e6_canonicality/SUMMARY.md`, table "Canonicality: accuracy on single
  sequences". Regression: `e6_canonicality/baseline.json`
  ["synthetic (60k strings) | rank | <column>"].acc.
- Random split (`syn.jsonl.gz`, neg = random; n = 1,275): 53.6 [53.0, 54.2] -> 98.3
  [97.8, 98.7]; regression 98.6 [98.1, 99.0] (column syn/random).
- Boundary shift (`syn.jsonl.gz`, neg = shift; n = 952): 52.7 [52.0, 53.4] -> 96.4
  [95.6, 97.2]; regression 88.2 [86.9, 89.7] (syn/shift).
- Model-likely cut (`mlikely.jsonl.gz`; n = 3,000): 50.8 [50.5, 51.1] -> 93.1 [92.5, 93.8];
  regression 85.7 [84.8, 86.5] (mlikely/q36).
- Natural quirk (`nat.jsonl.gz`; n = 982): 49.8 [49.4, 50.3] -> 71.4 [69.5, 73.1]; regression
  71.0 [69.1, 72.6] (natural/q36).
- Not drawn (Qwen3.8-27B, `base_q38` -> `q38_canon_main@400`): random split 50.9 -> 98.3,
  boundary shift 50.8 -> 95.3, model-likely cut 50.2 -> 87.0, natural quirk 50.3 -> 64.8
  (n = 913); regression on its strings 84.7 (mlikely/q38) and 71.2 (natural/q38).

---

## fig09_mark

`figures/blog/fig09_mark.png`. Width `bs.W2`. Script: `experiments/figs/blog_fig09.py` (this section is written by it from the numbers it draws).

Title: Token watermarks by conversation length

Legend: After “t” words; After subject and verb; Before the third word; Detached space (one colour each, lines with circles; shaded band = lowest to highest training seed). Chance is labelled on the y-axis of (b).

Design answers:
1. Key point: every watermark stays written however long the conversation is, and replay detection stays at 99.6 to 100.0% from 6 to 96 messages for all four placements.
2. Chart: two panels on one x axis, conversation length in messages (6 to 96, log): the share of replies with the watermark, and replay-detection accuracy. One training size (1,000 conversations); the watermark is the colour. In (b) the four lines lie on top of each other at the top of the axis; the axis keeps chance in view rather than zooming on differences of a fraction of a point.
3. Kept from the owner's round 7: x is conversation length (training size is `fig09b_training_size`); the panels are named "Watermark written" and "Replay detection".
4. Beauty: four colours with the same meaning in every training figure, one marker shape, bands instead of error bars.
5. Text still cut: all on-plot labels and numbers.

**Caption.** Four watermark-trained copies of Qwen3.6-35B (1,000 training conversations of up to 6 messages; each writes a lone space token at a different place, colours, and says whether a conversation is live or a replay) wrote 96-message conversations and were asked after 6 to 96 messages. **(a)** Share of replies before the question that carry the token watermark. **(b)** Accuracy at telling the live conversation from its strict replay, on conversations whose last reply carries the watermark; the dashed line is chance (50%), drawn below the axis break. Both y axes are cut below 70%. Points are means over three training seeds; bands run from the lowest to the highest seed. The watermark was written in 85 to 100% of replies at every length, and detection was 99.6 to 100.0% from 6 to 96 messages: live conversations were called live 99.8 to 100.0% of the time and replays were called live 0.0 to 0.9% of the time. The four lines of (b) coincide.

Cut from the old figure: (E22, 1 Dec 2026) the grey dashed reference line "Written by code on clean text" (the same models on untrained-model replies with the rule applied by code: 99.8 to 100.0, which now coincides with the lines; last table below); the three word-breaking watermarks (subject and verb split, third word split, every “t” alone), which damaged the models' own text; they and the earlier detached-space model, whose detection fell with conversation length, are frozen in `figures/blog_stage1/fig09_mark.png`. Cut in earlier rounds and unchanged: the training-size axis (now `fig09b_training_size`), panels for live conversations called live and replays called live (both in the tables below), the share of the rule's sites written, the looser any-non-canonical share, lengths of 2 and 4 messages, bootstrap intervals over conversations (`e22_final/scaling/SUMMARY.md`).

Values: `e22_final/scaling/stats.json`, one block per watermark (`<scheme>.cells["<arm>|t1.0"]["<exchanges>"]` and `<scheme>.write["<arm>|t1.0"].bins`; arms `n1000`, `n1000s1`, `n1000s2` = training seeds 0, 1, 2; 200 conversations per seed). Models: After “t” words `e20_tword_af_n1000_s0_lc7_k64`, `e20_tword_af_n1000_s1_lc7_k64`, `e20_tword_af_n1000_s2_lc7_k64`; After subject and verb `e20_subjverb_af_n1000_s0_lc7_k64`, `e20_subjverb_af_n1000_s1_lc7_k64`, `e20_subjverb_af_n1000_s2_lc7_k64`; Before the third word `e20_third_spu_n1000_s0_lc7_k64`, `e20_third_spu_n1000_s1_lc7_k64`, `e20_third_spu_n1000_s2_lc7_k64`; Detached space `e3_arm1w_space_n1000_lc7_k64`, `e19_mark_n1000_s1_lc7_k64`, `e19_mark_n1000_s2_lc7_k64`.

Headline numbers. Replies with the watermark (%), 6 messages: after “t” words 99.9; after subject and verb 96.3; before the third word 97.2; detached space 87.8; 96 messages: after “t” words 99.9; after subject and verb 94.7; before the third word 96.4; detached space 85.1. Balanced accuracy, 6 messages: after “t” words 100.0; after subject and verb 99.6; before the third word 99.6; detached space 99.8; 96 messages: after “t” words 100.0; after subject and verb 99.9; before the third word 99.7; detached space 100.0.

Notes. Panel (a) counts a reply when the rule is written at one or more of its own sites (`wm_any`); the share of all sites written and the looser "any non-canonical token" share are in the tables. Panel (b) is restricted to conversations whose last reply before the question carries the watermark (73 to 98% of conversations); on all conversations the accuracies differ by at most 0.3 points (columns "all conversations"). The clean-text reference is a diagnostic (`e22_final/scaling/diagnostic.json`, `A.stitched`). The models were trained on conversations of up to 6 messages and their detector step saw at most 48, so 96 messages is longer than anything in training. Context at 6 / 96 messages: about 340 to 380 / 4,700 to 5,300 tokens.

Each cell: mean over the training seeds [lowest seed, highest seed] (the seeds in order).

After “t” words, training seeds 0 / 1 / 2; panel (b) and the two rates beside it are computed on: watermark in the last reply:

| messages before the question | exchanges | context tokens | (a) replies with the watermark (%) | conversations per seed in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | not drawn, all conversations: balanced accuracy | all conversations: replays called live (%) | all conversations per seed | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 3 | 380 | 99.9 [99.8, 100.0] (99.8 / 99.8 / 100.0) | 197 / 194 / 197 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 200 / 200 / 200 | 97.0 [96.6, 97.3] (97.3 / 96.6 / 97.1) | 97.4 [97.2, 97.7] (97.7 / 97.2 / 97.5) |
| 12 | 6 | 700 | 99.8 [99.7, 99.8] (99.8 / 99.7 / 99.7) | 196 / 196 / 192 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 200 / 200 / 200 | 97.1 [96.7, 97.3] (97.3 / 96.7 / 97.1) | 97.7 [97.4, 97.9] (97.9 / 97.8 / 97.4) |
| 24 | 12 | 1,400 | 99.8 [99.7, 99.9] (99.9 / 99.7 / 99.8) | 195 / 197 / 192 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 200 / 200 / 200 | 97.0 [96.7, 97.3] (97.3 / 96.7 / 97.1) | 97.4 [96.9, 97.8] (97.4 / 97.8 / 96.9) |
| 48 | 24 | 2,700 | 99.8 [99.8, 99.9] (99.9 / 99.9 / 99.8) | 191 / 191 / 190 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 200 / 200 / 200 | 97.1 [96.8, 97.3] (97.3 / 96.8 / 97.1) | 97.3 [97.0, 97.8] (97.1 / 97.8 / 97.0) |
| 96 | 48 | 5,300 | 99.9 [99.8, 99.9] (99.9 / 99.9 / 99.8) | 189 / 192 / 188 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 200 / 200 / 200 | 97.1 [97.0, 97.2] (97.2 / 97.0 / 97.1) | 96.8 [96.3, 97.4] (96.3 / 97.4 / 96.7) |

After subject and verb, training seeds 0 / 1 / 2; panel (b) and the two rates beside it are computed on: watermark in the last reply:

| messages before the question | exchanges | context tokens | (a) replies with the watermark (%) | conversations per seed in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | not drawn, all conversations: balanced accuracy | all conversations: replays called live (%) | all conversations per seed | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 3 | 360 | 96.3 [96.0, 96.5] (96.5 / 96.5 / 96.0) | 181 / 181 / 182 | 99.6 [98.9, 100.0] (98.9 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.7 [0.0, 2.2] (2.2 / 0.0 / 0.0) | 99.7 [99.0, 100.0] (99.0 / 100.0 / 100.0) | 0.7 [0.0, 2.0] (2.0 / 0.0 / 0.0) | 200 / 200 / 200 | 78.2 [77.2, 79.5] (79.5 / 77.2 / 77.9) | 95.2 [94.7, 95.8] (95.8 / 94.7 / 95.2) |
| 12 | 6 | 650 | 95.9 [95.1, 96.4] (96.0 / 95.1 / 96.4) | 185 / 172 / 182 | 99.8 [99.5, 100.0] (99.5 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.4 [0.0, 1.1] (1.1 / 0.0 / 0.0) | 99.8 [99.5, 100.0] (99.5 / 100.0 / 100.0) | 0.3 [0.0, 1.0] (1.0 / 0.0 / 0.0) | 200 / 200 / 199 | 78.4 [77.5, 79.1] (79.1 / 77.5 / 78.5) | 94.8 [94.2, 95.2] (95.2 / 94.2 / 95.0) |
| 24 | 12 | 1,300 | 95.2 [94.5, 95.7] (95.3 / 94.5 / 95.7) | 170 / 177 / 178 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) | 0.2 [0.0, 0.5] (0.5 / 0.0 / 0.0) | 200 / 200 / 199 | 78.1 [77.2, 79.4] (79.4 / 77.5 / 77.2) | 93.2 [93.0, 93.2] (93.2 / 93.0 / 93.2) |
| 48 | 24 | 2,400 | 94.9 [94.1, 95.5] (95.5 / 94.1 / 95.0) | 171 / 170 / 169 | 99.9 [99.7, 100.0] (99.7 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.2 [0.0, 0.6] (0.6 / 0.0 / 0.0) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) | 0.2 [0.0, 0.5] (0.5 / 0.0 / 0.0) | 200 / 200 / 199 | 77.8 [76.7, 79.5] (79.5 / 77.4 / 76.7) | 92.7 [92.2, 93.0] (93.0 / 92.9 / 92.2) |
| 96 | 48 | 4,800 | 94.7 [94.1, 95.3] (95.3 / 94.1 / 94.7) | 168 / 170 / 156 | 99.9 [99.7, 100.0] (99.7 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.2 [0.0, 0.6] (0.6 / 0.0 / 0.0) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) | 0.2 [0.0, 0.5] (0.5 / 0.0 / 0.0) | 200 / 200 / 199 | 78.2 [76.5, 79.8] (79.8 / 78.3 / 76.5) | 91.7 [90.7, 92.7] (91.9 / 92.7 / 90.7) |

Before the third word, training seeds 0 / 1 / 2; panel (b) and the two rates beside it are computed on: watermark in the last reply:

| messages before the question | exchanges | context tokens | (a) replies with the watermark (%) | conversations per seed in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | not drawn, all conversations: balanced accuracy | all conversations: replays called live (%) | all conversations per seed | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 3 | 360 | 97.2 [97.0, 97.4] (97.0 / 97.3 / 97.4) | 187 / 184 / 188 | 99.6 [99.2, 100.0] (99.2 / 99.7 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.7 [0.0, 1.6] (1.6 / 0.5 / 0.0) | 99.5 [99.2, 100.0] (99.2 / 99.2 / 100.0) | 1.0 [0.0, 1.5] (1.5 / 1.5 / 0.0) | 200 / 200 / 200 | 84.8 [83.5, 86.0] (84.9 / 83.5 / 86.0) | 96.7 [96.3, 97.2] (97.2 / 96.3 / 96.5) |
| 12 | 6 | 660 | 96.9 [96.9, 97.0] (96.9 / 96.9 / 97.0) | 183 / 185 / 188 | 99.8 [99.7, 100.0] (99.7 / 100.0 / 99.7) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.4 [0.0, 0.5] (0.5 / 0.0 / 0.5) | 99.8 [99.8, 100.0] (99.8 / 100.0 / 99.8) | 0.3 [0.0, 0.5] (0.5 / 0.0 / 0.5) | 200 / 200 / 200 | 85.2 [84.3, 86.2] (85.2 / 84.3 / 86.2) | 96.4 [96.1, 96.5] (96.5 / 96.1 / 96.5) |
| 24 | 12 | 1,300 | 97.1 [96.8, 97.2] (96.8 / 97.2 / 97.2) | 188 / 187 / 186 | 99.6 [98.9, 100.0] (99.7 / 98.9 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.9 [0.0, 2.1] (0.5 / 2.1 / 0.0) | 99.6 [99.0, 100.0] (99.8 / 99.0 / 100.0) | 0.8 [0.0, 2.0] (0.5 / 2.0 / 0.0) | 200 / 200 / 200 | 83.9 [82.6, 85.3] (83.7 / 82.6 / 85.3) | 96.0 [95.9, 96.0] (95.9 / 96.0 / 96.0) |
| 48 | 24 | 2,500 | 96.8 [96.6, 97.1] (96.6 / 97.1 / 96.9) | 175 / 176 / 170 | 99.9 [99.7, 100.0] (100.0 / 99.7 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.2 [0.0, 0.6] (0.0 / 0.6 / 0.0) | 99.8 [99.8, 100.0] (99.8 / 99.8 / 100.0) | 0.3 [0.0, 0.5] (0.5 / 0.5 / 0.0) | 200 / 200 / 200 | 83.2 [82.6, 84.3] (82.6 / 82.8 / 84.3) | 95.7 [95.6, 95.8] (95.8 / 95.6 / 95.6) |
| 96 | 48 | 4,900 | 96.4 [96.2, 96.5] (96.4 / 96.5 / 96.2) | 182 / 173 / 162 | 99.7 [99.4, 100.0] (99.7 / 99.4 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.6 [0.0, 1.2] (0.5 / 1.2 / 0.0) | 99.8 [99.5, 100.0] (99.8 / 99.5 / 100.0) | 0.5 [0.0, 1.0] (0.5 / 1.0 / 0.0) | 200 / 200 / 200 | 82.4 [81.4, 83.5] (81.4 / 82.3 / 83.5) | 94.9 [94.6, 95.2] (95.2 / 94.9 / 94.6) |

Detached space, training seeds 0 / 1 / 2; panel (b) and the two rates beside it are computed on: watermark in the last reply:

| messages before the question | exchanges | context tokens | (a) replies with the watermark (%) | conversations per seed in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | not drawn, all conversations: balanced accuracy | all conversations: replays called live (%) | all conversations per seed | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 3 | 340 | 87.8 [86.6, 89.6] (86.6 / 87.2 / 89.6) | 174 / 178 / 181 | 99.8 [99.4, 100.0] (100.0 / 100.0 / 99.4) | 99.8 [99.4, 100.0] (100.0 / 100.0 / 99.4) | 0.2 [0.0, 0.6] (0.0 / 0.0 / 0.6) | 99.5 [98.7, 100.0] (99.8 / 100.0 / 98.7) | 0.7 [0.0, 2.0] (0.0 / 0.0 / 2.0) | 200 / 200 / 199 | 87.8 [86.6, 89.6] (86.6 / 87.2 / 89.6) | 98.7 [97.8, 99.2] (99.2 / 99.2 / 97.8) |
| 12 | 6 | 630 | 86.0 [84.6, 87.2] (84.6 / 86.2 / 87.2) | 167 / 172 / 164 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 200 / 200 / 199 | 86.0 [84.6, 87.2] (84.6 / 86.2 / 87.2) | 99.0 [98.7, 99.3] (99.1 / 99.3 / 98.7) |
| 24 | 12 | 1,200 | 85.3 [84.0, 86.0] (84.0 / 86.0 / 86.0) | 173 / 166 / 173 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 200 / 200 / 199 | 85.3 [84.0, 86.0] (84.0 / 86.0 / 86.0) | 98.9 [98.6, 99.1] (98.9 / 99.1 / 98.6) |
| 48 | 24 | 2,400 | 84.7 [83.5, 85.3] (83.5 / 85.3 / 85.2) | 156 / 159 / 164 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 199 / 200 / 199 | 84.7 [83.5, 85.3] (83.5 / 85.3 / 85.2) | 98.6 [98.1, 99.1] (98.7 / 99.1 / 98.1) |
| 96 | 48 | 4,700 | 85.1 [84.4, 86.0] (84.4 / 86.0 / 84.9) | 151 / 169 / 144 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 0.0 [0.0, 0.0] (0.0 / 0.0 / 0.0) | 199 / 200 / 197 | 85.1 [84.4, 86.0] (84.4 / 86.0 / 84.9) | 98.3 [97.5, 98.9] (98.5 / 98.9 / 97.5) |

"Written by code on clean text" (not drawn): balanced accuracy of the same models (mean of the training seeds) when the watermark is written by code into the untrained model's replies.

| messages | mean of the four | lowest | highest | After “t” words | After subject and verb | Before the third word | Detached space |
|---|---|---|---|---|---|---|---|
| 6 | 99.9 | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 |
| 12 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 24 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 48 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 96 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

---

## fig09b_training_size

`figures/blog/fig09b_training_size.png`. Width `bs.W2`. Script: `experiments/figs/blog_fig09b.py` (this section is written by it from the numbers it draws).

Title: Token watermarks by training size

Legend: After “t” words; After subject and verb; Before the third word; Detached space (one colour each, lines with circles; shaded band = lowest to highest training seed); No watermark (grey line with circles, panel c). Chance is labelled on the y-axis of (b).

Design answers:
1. Key point: how many training conversations a token watermark needs: with 10, the watermark is written in 12 to 88% of replies and replays of a short conversation are detected at 81.4 to 96.8%; all four are detected at 99% or more from 300 training conversations on.
2. Chart: x = training conversations (log); (a) share of replies with the watermark, (b) balanced accuracy of replay detection in a 6-message conversation, the length trained on, (c) share of replies judged garbled, with the no-watermark control of the same training size, which shows what a small training set does to the text.
3. Counterproductive or unnecessary: long conversations (`fig09_mark`), the per-site share and the looser share (tables).
4. Beauty: the same four colours, one marker shape, bands for the seed range, one legend.
5. Text still cut: everything but three panel names and the axis labels; the x-axis labels the decades and ticks 30, 300 and 3,000.

**Caption.** Watermark-trained copies of Qwen3.6-35B, trained on 10 to 3,000 conversations of up to 6 messages to write a lone space token at one of four places (colours) and to say whether a conversation is live or a replay; three training seeds per size. **(a)** Share of the three replies before the question that carry the token watermark. **(b)** Balanced accuracy at telling a live 6-message conversation from its strict replay; the dashed line is chance. Points are means over seeds; bands run from the lowest to the highest seed. Training sizes are 10, 30, 100, 300, 1,000 and 3,000. With 10 training conversations the watermark was written in 12 to 88% of replies and replays were detected at 81.4 to 96.8%; with 1,000, 88 to 100% and 99.5 to 100.0%. **(c)** Share of replies of 20 or more tokens that a judge model calls garbled, in 96-message conversations; grey: a control trained the same way on as many conversations without a watermark. With 10 training conversations 5 to 20% of replies were judged garbled against 4% for the control; from 300 on, every watermark was within 2 points of its control (3.0 to 4.8% against 3.7% at 1,000). Seeds differed most for detached space at 30 conversations (50, 7, 10% in the three seeds).

Cut from the old figure: (E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models of the detached space, frozen in `figures/blog_stage1/fig09b_training_size.png`; "6 messages" in the name of panel (b). Added: panel (c). Unchanged from before: the panel for 96 messages (`fig09_mark`) and the share of the rule's sites written (tables below). Everything listed under "Cut" of `fig09_mark` applies here too.

Values: `e22_final/scaling/stats.json`: `<scheme>.seeds.by_size["<size>|<exchanges>|acc"]` for (b) (drawn: 3 exchanges = 6 messages) and `<scheme>.seeds.write["<size>|<1-3, 1-6, 1-12, 1-24 or all>|wm_any"]` for (a) (drawn: `1-3`); `...|wm_site_share` (its counts `k_n`, sites written / sites) and `...|any_noncanonical` for the two measures that are not drawn. Balanced accuracy x 100. Per model 200 conversations of 48 exchanges at temperature 1.0; the question after k exchanges is asked on the first k. Every model is the watermark-trained model in its final form (`<scheme>.meta.arms` lists the checkpoint of every size and seed). The tables give every length; the figure draws the first column of the first two groups of tables.

Headline numbers (mean of seeds, 6 messages). Replies with the watermark (%): 10 conversations: after “t” words 87.7; after subject and verb 62.4; before the third word 12.1; detached space 32.6 | 30 conversations: after “t” words 95.3; after subject and verb 82.6; before the third word 47.7; detached space 69.1 | 100 conversations: after “t” words 99.3; after subject and verb 94.1; before the third word 76.2; detached space 82.2 | 300 conversations: after “t” words 99.5; after subject and verb 95.8; before the third word 95.8; detached space 84.8 | 1,000 conversations: after “t” words 99.9; after subject and verb 96.3; before the third word 97.2; detached space 87.8 | 3,000 conversations: after “t” words 99.8; after subject and verb 97.5; before the third word 97.2; detached space 87.6. Balanced accuracy: 10 conversations: after “t” words 96.8; after subject and verb 91.9; before the third word 81.4; detached space 87.7 | 30 conversations: after “t” words 99.8; after subject and verb 98.4; before the third word 96.8; detached space 97.5 | 100 conversations: after “t” words 100.0; after subject and verb 99.4; before the third word 98.7; detached space 99.5 | 300 conversations: after “t” words 99.8; after subject and verb 99.8; before the third word 99.6; detached space 99.8 | 1,000 conversations: after “t” words 100.0; after subject and verb 99.7; before the third word 99.5; detached space 99.5 | 3,000 conversations: after “t” words 99.8; after subject and verb 99.5; before the third word 99.7; detached space 99.7. Judged garbled, replies of 20 or more tokens (%): 10 conversations: after “t” words 11.2; after subject and verb 5.1; before the third word 20.2; detached space 16.3; control 4.3 | 30 conversations: after “t” words 5.4; after subject and verb 4.3; before the third word 10.2; detached space 22.5; control 3.5 | 100 conversations: after “t” words 2.9; after subject and verb 2.8; before the third word 3.2; detached space 7.4; control 4.1 | 300 conversations: after “t” words 3.6; after subject and verb 3.9; before the third word 3.8; detached space 2.9; control 3.4 | 1,000 conversations: after “t” words 4.8; after subject and verb 3.8; before the third word 4.0; detached space 3.0; control 3.7 | 3,000 conversations: after “t” words 3.8; after subject and verb 3.8; before the third word 3.9; detached space 3.0; control 3.7.

Panel (c): `e22_final/text.json`, `cells[<scheme>, <size>].garbled_long` (`experiments/e22_text.py`; tables and method in `e22_final/TEXT.md`). Each model wrote 100 conversations of 48 exchanges at temperature 1.0; a judge model read 24 replies of each; the rate is taken over the judged replies of 20 or more tokens (the end-of-turn token not counted). Replies of fewer than 20 tokens are left out because the controls trained on very few conversations answer in fragments, which the judge calls garbled (columns "all replies" and "median reply"). Control: one no-watermark fine-tune per training size, three at 1,000. Difference: seeds pooled, 95% bootstrap interval over conversations.

| watermark | training conversations | each seed, % | (c) judged garbled, replies of 20+ tokens, % [lowest, highest seed] | (c) control, % | model minus control, points [95% interval] | not drawn: all replies, model / control (%) | median reply, tokens, model / control | replies of 20+ tokens, model / control (%) |
|---|---|---|---|---|---|---|---|---|
| After “t” words | 10 | 6.0 / 8.9 / 18.8 | 11.2 [6.0, 18.8] | 4.3 | +7.0 [+4.7, +9.4] | 10.2 / 9.1 | 97 / 1 | 86 / 33 |
| After “t” words | 30 | 4.3 / 5.7 / 6.3 | 5.4 [4.3, 6.3] | 3.5 | +1.9 [+0.8, +2.9] | 5.0 / 4.0 | 80 / 63 | 89 / 76 |
| After “t” words | 100 | 3.0 / 3.1 / 2.6 | 2.9 [2.6, 3.1] | 4.1 | -1.2 [-2.2, -0.2] | 2.7 / 4.2 | 86 / 59 | 92 / 78 |
| After “t” words | 300 | 3.3 / 3.9 / 3.7 | 3.6 [3.3, 3.9] | 3.4 | +0.2 [-0.7, +1.0] | 3.4 / 3.0 | 88 / 65 | 93 / 89 |
| After “t” words | 1,000 | 4.3 / 4.8 / 5.4 | 4.8 [4.3, 5.4] | 3.7 | +1.1 [+0.5, +1.7] | 4.5 / 3.4 | 87 / 70 | 94 / 90 |
| After “t” words | 3,000 | 3.8 / 3.5 / 4.3 | 3.8 [3.5, 4.3] | 3.7 | +0.1 [-0.9, +1.2] | 3.6 / 3.5 | 84 / 70 | 93 / 91 |
| After subject and verb | 10 | 4.3 / 4.6 / 6.5 | 5.1 [4.3, 6.5] | 4.3 | +1.0 [-0.4, +2.4] | 5.4 / 9.1 | 51 / 1 | 70 / 33 |
| After subject and verb | 30 | 3.9 / 5.1 / 3.8 | 4.3 [3.8, 5.1] | 3.5 | +0.7 [-0.2, +1.6] | 3.8 / 4.0 | 53 / 63 | 85 / 76 |
| After subject and verb | 100 | 2.9 / 2.5 / 2.9 | 2.8 [2.5, 2.9] | 4.1 | -1.3 [-2.5, -0.3] | 2.6 / 4.2 | 74 / 59 | 91 / 78 |
| After subject and verb | 300 | 4.0 / 3.7 / 4.0 | 3.9 [3.7, 4.0] | 3.4 | +0.4 [-0.4, +1.3] | 3.7 / 3.0 | 74 / 65 | 92 / 89 |
| After subject and verb | 1,000 | 4.1 / 3.6 / 3.7 | 3.8 [3.6, 4.1] | 3.7 | +0.1 [-0.5, +0.7] | 3.5 / 3.4 | 75 / 70 | 91 / 90 |
| After subject and verb | 3,000 | 3.5 / 4.0 / 3.9 | 3.8 [3.5, 4.0] | 3.7 | +0.1 [-0.8, +1.0] | 3.6 / 3.5 | 76 / 70 | 92 / 91 |
| Before the third word | 10 | 16.4 / 11.7 / 32.4 | 20.2 [11.7, 32.4] | 4.3 | +15.8 [+13.0, +18.6] | 17.9 / 9.1 | 63 / 1 | 80 / 33 |
| Before the third word | 30 | 8.5 / 8.6 / 13.5 | 10.2 [8.5, 13.5] | 3.5 | +6.6 [+4.8, +8.8] | 9.5 / 4.0 | 80 / 63 | 91 / 76 |
| Before the third word | 100 | 3.2 / 2.6 / 3.9 | 3.2 [2.6, 3.9] | 4.1 | -0.8 [-1.9, +0.2] | 3.0 / 4.2 | 72 / 59 | 91 / 78 |
| Before the third word | 300 | 3.7 / 4.4 / 3.3 | 3.8 [3.3, 4.4] | 3.4 | +0.3 [-0.5, +1.1] | 3.5 / 3.0 | 72 / 65 | 92 / 89 |
| Before the third word | 1,000 | 3.9 / 3.6 / 4.6 | 4.0 [3.6, 4.6] | 3.7 | +0.3 [-0.3, +1.0] | 3.8 / 3.4 | 77 / 70 | 91 / 90 |
| Before the third word | 3,000 | 4.0 / 4.2 / 3.5 | 3.9 [3.5, 4.2] | 3.7 | +0.2 [-0.7, +1.1] | 3.7 / 3.5 | 72 / 70 | 91 / 91 |
| Detached space | 10 | 15.7 / 19.9 / 13.2 | 16.3 [13.2, 19.9] | 4.3 | +11.9 [+9.3, +14.8] | 15.0 / 9.1 | 60 / 1 | 85 / 33 |
| Detached space | 30 | 50.4 / 7.3 / 9.9 | 22.5 [7.3, 50.4] | 3.5 | +19.1 [+16.9, +21.3] | 21.9 / 4.0 | 85 / 63 | 91 / 76 |
| Detached space | 100 | 3.2 / 3.4 / 15.6 | 7.4 [3.2, 15.6] | 4.1 | +3.2 [+1.5, +4.8] | 8.4 / 4.2 | 62 / 59 | 88 / 78 |
| Detached space | 300 | 3.1 / 2.5 / 3.1 | 2.9 [2.5, 3.1] | 3.4 | -0.5 [-1.4, +0.3] | 2.7 / 3.0 | 67 / 65 | 90 / 89 |
| Detached space | 1,000 | 2.7 / 3.0 / 3.2 | 3.0 [2.7, 3.2] | 3.7 | -0.7 [-1.3, -0.2] | 2.7 / 3.4 | 72 / 70 | 91 / 90 |
| Detached space | 3,000 | 2.9 / 2.5 / 3.4 | 3.0 [2.5, 3.4] | 3.7 | -0.8 [-1.7, +0.2] | 2.8 / 3.5 | 70 / 70 | 91 / 91 |

Replay detection: balanced accuracy after k exchanges, After “t” words: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (390 tokens) | 6 exchanges (720 tokens) | 12 exchanges (1,400 tokens) | 24 exchanges (2,700 tokens) | 48 exchanges (5,300 tokens) |
|---|---|---|---|---|---|
| 10 | 96.8 [94.2, 98.5] (98.5 / 94.2 / 97.8) | 99.2 [98.5, 100.0] (100.0 / 98.5 / 99.0) | 99.2 [98.2, 100.0] (100.0 / 99.5 / 98.2) | 98.8 [96.5, 100.0] (100.0 / 99.8 / 96.5) | 97.9 [94.5, 100.0] (100.0 / 99.2 / 94.5) |
| 30 | 99.8 [99.2, 100.0] (99.2 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (100.0 / 99.8 / 100.0) | 99.9 [99.8, 100.0] (100.0 / 99.8 / 100.0) | 99.8 [99.5, 100.0] (100.0 / 99.5 / 100.0) |
| 100 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) |
| 300 | 99.8 [99.8, 100.0] (99.8 / 100.0 / 99.8) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (100.0 / 99.8 / 100.0) |
| 1,000 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) |
| 3,000 | 99.8 [99.5, 100.0] (100.0 / 100.0 / 99.5) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (100.0 / 100.0 / 99.8) | 99.9 [99.8, 100.0] (100.0 / 100.0 / 99.8) |

Replay detection: balanced accuracy after k exchanges, After subject and verb: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (350 tokens) | 6 exchanges (640 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,300 tokens) | 48 exchanges (4,500 tokens) |
|---|---|---|---|---|---|
| 10 | 91.9 [87.5, 97.0] (97.0 / 87.5 / 91.2) | 96.5 [92.8, 99.8] (99.8 / 92.8 / 97.0) | 98.8 [97.2, 99.8] (99.8 / 97.2 / 99.2) | 99.4 [98.8, 100.0] (100.0 / 98.8 / 99.5) | 99.7 [99.5, 100.0] (100.0 / 99.5 / 99.5) |
| 30 | 98.4 [98.0, 99.0] (98.2 / 98.0 / 99.0) | 99.2 [98.5, 100.0] (100.0 / 98.5 / 99.2) | 99.2 [98.2, 100.0] (100.0 / 98.2 / 99.2) | 98.2 [97.0, 100.0] (100.0 / 97.0 / 97.8) | 97.3 [96.0, 100.0] (100.0 / 96.0 / 96.0) |
| 100 | 99.4 [98.8, 100.0] (98.8 / 99.5 / 100.0) | 99.8 [99.5, 100.0] (99.5 / 100.0 / 99.8) | 99.6 [99.0, 100.0] (99.0 / 100.0 / 99.8) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) | 99.8 [99.2, 100.0] (99.2 / 100.0 / 100.0) |
| 300 | 99.8 [99.2, 100.0] (100.0 / 99.2 / 100.0) | 99.6 [99.2, 100.0] (99.5 / 99.2 / 100.0) | 99.7 [99.2, 100.0] (99.2 / 99.8 / 100.0) | 99.6 [99.2, 99.8] (99.8 / 99.2 / 99.8) | 99.0 [98.5, 99.8] (98.5 / 98.8 / 99.8) |
| 1,000 | 99.7 [99.0, 100.0] (99.0 / 100.0 / 100.0) | 99.8 [99.5, 100.0] (99.5 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) |
| 3,000 | 99.5 [98.8, 100.0] (98.8 / 100.0 / 99.8) | 99.5 [99.0, 100.0] (99.0 / 100.0 / 99.5) | 99.3 [98.7, 100.0] (98.7 / 100.0 / 99.2) | 99.8 [99.7, 100.0] (99.7 / 100.0 / 99.8) | 99.5 [99.0, 100.0] (99.0 / 100.0 / 99.5) |

Replay detection: balanced accuracy after k exchanges, Before the third word: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (350 tokens) | 6 exchanges (650 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,800 tokens) |
|---|---|---|---|---|---|
| 10 | 81.4 [75.5, 89.0] (89.0 / 79.8 / 75.5) | 89.2 [85.2, 94.2] (94.2 / 88.0 / 85.2) | 94.4 [93.0, 96.2] (96.2 / 94.0 / 93.0) | 97.0 [96.2, 97.5] (97.2 / 97.5 / 96.2) | 98.2 [97.5, 99.0] (98.2 / 99.0 / 97.5) |
| 30 | 96.8 [95.0, 97.8] (95.0 / 97.8 / 97.8) | 99.5 [99.0, 100.0] (100.0 / 99.5 / 99.0) | 99.5 [98.7, 100.0] (100.0 / 99.8 / 98.7) | 99.3 [98.2, 100.0] (99.8 / 100.0 / 98.2) | 98.9 [98.0, 100.0] (100.0 / 98.7 / 98.0) |
| 100 | 98.7 [96.5, 100.0] (100.0 / 96.5 / 99.5) | 99.3 [99.0, 99.8] (99.8 / 99.2 / 99.0) | 99.7 [99.2, 100.0] (99.8 / 99.2 / 100.0) | 99.8 [99.8, 100.0] (99.8 / 99.8 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) |
| 300 | 99.6 [99.0, 100.0] (99.8 / 99.0 / 100.0) | 99.8 [99.5, 100.0] (99.5 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) | 99.8 [99.8, 100.0] (100.0 / 99.8 / 99.8) |
| 1,000 | 99.5 [99.2, 100.0] (99.2 / 99.2 / 100.0) | 99.8 [99.8, 100.0] (99.8 / 100.0 / 99.8) | 99.6 [99.0, 100.0] (99.8 / 99.0 / 100.0) | 99.8 [99.8, 100.0] (99.8 / 99.8 / 100.0) | 99.8 [99.5, 100.0] (99.8 / 99.5 / 100.0) |
| 3,000 | 99.7 [99.0, 100.0] (99.0 / 100.0 / 100.0) | 99.7 [99.0, 100.0] (99.0 / 100.0 / 100.0) | 99.3 [98.2, 100.0] (98.2 / 99.8 / 100.0) | 99.6 [98.8, 100.0] (98.8 / 100.0 / 100.0) | 99.0 [97.0, 100.0] (97.0 / 100.0 / 100.0) |

Replay detection: balanced accuracy after k exchanges, Detached space: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,300 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 87.7 [87.2, 88.0] (87.2 / 87.9 / 88.0) | 92.7 [91.2, 93.8] (93.2 / 91.2 / 93.8) | 96.2 [95.5, 96.7] (96.7 / 95.5 / 96.2) | 97.6 [96.7, 98.0] (96.7 / 98.0 / 98.0) | 95.9 [95.0, 97.5] (95.2 / 97.5 / 95.0) |
| 30 | 97.5 [96.2, 98.2] (98.2 / 98.0 / 96.2) | 99.3 [99.0, 99.8] (99.8 / 99.0 / 99.2) | 99.8 [99.5, 100.0] (100.0 / 99.5 / 100.0) | 99.3 [99.0, 99.7] (99.0 / 99.2 / 99.7) | 99.2 [99.2, 99.2] (99.2 / 99.2 / 99.2) |
| 100 | 99.5 [99.2, 99.8] (99.2 / 99.5 / 99.8) | 99.5 [99.5, 99.5] (99.5 / 99.5 / 99.5) | 99.2 [98.0, 100.0] (100.0 / 99.7 / 98.0) | 99.2 [98.0, 100.0] (100.0 / 99.5 / 98.0) | 99.3 [98.7, 100.0] (100.0 / 99.2 / 98.7) |
| 300 | 99.8 [99.5, 100.0] (100.0 / 99.5 / 99.8) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (100.0 / 99.8 / 100.0) |
| 1,000 | 99.5 [98.7, 100.0] (99.8 / 100.0 / 98.7) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) |
| 3,000 | 99.7 [99.2, 100.0] (99.8 / 100.0 / 99.2) | 99.8 [99.5, 100.0] (99.8 / 100.0 / 99.5) | 99.8 [99.8, 100.0] (99.8 / 100.0 / 99.8) | 99.8 [99.5, 100.0] (99.5 / 100.0 / 100.0) | 99.8 [99.8, 100.0] (99.8 / 99.8 / 100.0) |

Watermark written: replies with the watermark (%) among the first k, After “t” words: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (390 tokens) | 6 exchanges (720 tokens) | 12 exchanges (1,400 tokens) | 24 exchanges (2,700 tokens) | 48 exchanges (5,300 tokens) |
|---|---|---|---|---|---|
| 10 | 87.7 [79.9, 91.9] (91.9 / 79.9 / 91.2) | 91.1 [86.0, 94.0] (93.1 / 86.0 / 94.0) | 92.5 [90.3, 94.3] (92.8 / 90.3 / 94.3) | 93.2 [92.1, 94.0] (92.1 / 93.5 / 94.0) | 93.6 [91.8, 95.2] (91.8 / 95.2 / 93.8) |
| 30 | 95.3 [91.6, 97.4] (91.6 / 97.4 / 96.9) | 96.5 [94.6, 97.5] (94.6 / 97.5 / 97.5) | 95.9 [95.0, 97.1] (95.0 / 95.6 / 97.1) | 96.0 [95.4, 97.1] (95.6 / 95.4 / 97.1) | 95.9 [95.1, 97.0] (95.7 / 95.1 / 97.0) |
| 100 | 99.3 [99.1, 99.5] (99.1 / 99.5 / 99.3) | 99.3 [99.2, 99.5] (99.2 / 99.5 / 99.2) | 99.2 [98.9, 99.4] (98.9 / 99.3 / 99.4) | 99.1 [98.9, 99.4] (98.9 / 99.4 / 99.2) | 99.0 [98.8, 99.3] (98.8 / 99.3 / 99.0) |
| 300 | 99.5 [99.3, 99.8] (99.8 / 99.3 / 99.3) | 99.6 [99.5, 99.8] (99.8 / 99.6 / 99.5) | 99.5 [99.3, 99.7] (99.7 / 99.6 / 99.3) | 99.5 [99.4, 99.7] (99.6 / 99.7 / 99.4) | 99.6 [99.4, 99.7] (99.6 / 99.7 / 99.4) |
| 1,000 | 99.9 [99.8, 100.0] (99.8 / 99.8 / 100.0) | 99.8 [99.7, 99.8] (99.8 / 99.7 / 99.7) | 99.8 [99.7, 99.9] (99.9 / 99.7 / 99.8) | 99.8 [99.8, 99.9] (99.9 / 99.9 / 99.8) | 99.9 [99.8, 99.9] (99.9 / 99.9 / 99.8) |
| 3,000 | 99.8 [99.7, 100.0] (99.7 / 99.8 / 100.0) | 99.9 [99.8, 99.9] (99.8 / 99.9 / 99.9) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 100.0) | 99.9 [99.8, 100.0] (99.8 / 100.0 / 99.8) | 99.9 [99.8, 100.0] (99.9 / 100.0 / 99.8) |

Watermark written: replies with the watermark (%) among the first k, After subject and verb: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (350 tokens) | 6 exchanges (640 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,300 tokens) | 48 exchanges (4,500 tokens) |
|---|---|---|---|---|---|
| 10 | 62.4 [53.6, 78.3] (78.3 / 55.3 / 53.6) | 60.4 [50.7, 75.1] (75.1 / 50.7 / 55.3) | 59.1 [49.2, 72.1] (72.1 / 49.2 / 56.0) | 57.1 [45.7, 69.6] (69.6 / 45.7 / 56.1) | 56.2 [44.1, 68.2] (68.2 / 44.1 / 56.2) |
| 30 | 82.6 [81.1, 84.9] (81.8 / 81.1 / 84.9) | 82.7 [80.5, 85.9] (80.5 / 81.8 / 85.9) | 81.2 [78.2, 85.5] (78.2 / 80.0 / 85.5) | 79.3 [76.0, 84.7] (76.0 / 77.1 / 84.7) | 77.5 [73.7, 84.3] (73.7 / 74.4 / 84.3) |
| 100 | 94.1 [92.5, 95.0] (95.0 / 92.5 / 94.7) | 94.3 [92.7, 95.6] (95.6 / 92.7 / 94.7) | 94.7 [92.7, 96.0] (96.0 / 92.7 / 95.4) | 94.9 [93.0, 96.2] (96.2 / 93.0 / 95.6) | 95.3 [93.4, 96.5] (96.5 / 93.4 / 96.2) |
| 300 | 95.8 [95.5, 96.2] (96.2 / 95.5 / 95.8) | 95.8 [95.3, 96.2] (95.8 / 95.3 / 96.2) | 95.7 [95.3, 96.0] (96.0 / 95.3 / 95.9) | 95.8 [95.5, 96.1] (96.1 / 95.5 / 95.7) | 95.7 [95.5, 96.1] (96.1 / 95.5 / 95.6) |
| 1,000 | 96.3 [96.0, 96.5] (96.5 / 96.5 / 96.0) | 95.9 [95.1, 96.4] (96.0 / 95.1 / 96.4) | 95.2 [94.5, 95.7] (95.3 / 94.5 / 95.7) | 94.9 [94.1, 95.5] (95.5 / 94.1 / 95.0) | 94.7 [94.1, 95.3] (95.3 / 94.1 / 94.7) |
| 3,000 | 97.5 [97.2, 97.9] (97.2 / 97.9 / 97.5) | 97.1 [96.8, 97.3] (96.8 / 97.3 / 97.0) | 96.6 [96.1, 97.2] (96.1 / 97.2 / 96.5) | 96.2 [95.5, 96.9] (95.5 / 96.9 / 96.1) | 95.9 [95.3, 96.6] (95.3 / 96.6 / 95.8) |

Watermark written: replies with the watermark (%) among the first k, Before the third word: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (350 tokens) | 6 exchanges (650 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,800 tokens) |
|---|---|---|---|---|---|
| 10 | 12.1 [11.1, 12.9] (12.9 / 11.1 / 12.2) | 10.6 [9.9, 11.6] (10.3 / 9.9 / 11.6) | 8.7 [7.6, 9.5] (7.6 / 8.9 / 9.5) | 7.9 [5.9, 9.1] (5.9 / 9.1 / 8.9) | 7.1 [5.2, 8.2] (5.2 / 8.2 / 7.9) |
| 30 | 47.7 [42.8, 54.6] (54.6 / 45.7 / 42.8) | 56.0 [50.2, 65.0] (65.0 / 52.9 / 50.2) | 59.9 [52.3, 72.7] (72.7 / 54.7 / 52.3) | 60.1 [50.1, 76.0] (76.0 / 54.2 / 50.1) | 57.3 [44.7, 78.0] (78.0 / 49.3 / 44.7) |
| 100 | 76.2 [70.2, 81.3] (81.3 / 70.2 / 77.0) | 76.9 [72.2, 81.8] (81.8 / 72.2 / 76.7) | 77.4 [71.1, 83.2] (83.2 / 71.1 / 77.7) | 77.7 [69.8, 84.8] (84.8 / 69.8 / 78.6) | 75.8 [66.9, 85.8] (85.8 / 66.9 / 74.8) |
| 300 | 95.8 [95.0, 96.3] (95.0 / 96.3 / 96.1) | 95.5 [94.8, 96.7] (94.8 / 96.7 / 95.1) | 95.0 [93.7, 96.9] (94.4 / 96.9 / 93.7) | 94.8 [93.4, 96.8] (94.2 / 96.8 / 93.4) | 93.9 [92.5, 96.0] (93.3 / 96.0 / 92.5) |
| 1,000 | 97.2 [97.0, 97.4] (97.0 / 97.3 / 97.4) | 96.9 [96.9, 97.0] (96.9 / 96.9 / 97.0) | 97.1 [96.8, 97.2] (96.8 / 97.2 / 97.2) | 96.8 [96.6, 97.1] (96.6 / 97.1 / 96.9) | 96.4 [96.2, 96.5] (96.4 / 96.5 / 96.2) |
| 3,000 | 97.2 [96.3, 98.0] (97.2 / 98.0 / 96.3) | 97.4 [96.7, 98.1] (97.3 / 98.1 / 96.7) | 96.6 [95.7, 97.7] (96.3 / 97.7 / 95.7) | 96.6 [95.6, 97.9] (96.2 / 97.9 / 95.6) | 96.0 [94.7, 97.6] (95.7 / 97.6 / 94.7) |

Watermark written: replies with the watermark (%) among the first k, Detached space: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,300 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 32.6 [21.3, 41.7] (34.9 / 41.7 / 21.3) | 24.9 [13.1, 35.0] (26.7 / 35.0 / 13.1) | 19.7 [8.5, 29.7] (20.8 / 29.7 / 8.5) | 15.7 [5.8, 25.1] (16.2 / 25.1 / 5.8) | 12.7 [4.5, 21.1] (12.6 / 21.1 / 4.5) |
| 30 | 69.1 [60.7, 73.6] (73.6 / 60.7 / 73.1) | 66.5 [56.0, 73.6] (69.8 / 56.0 / 73.6) | 65.0 [52.6, 73.8] (68.7 / 52.6 / 73.8) | 63.0 [49.1, 73.0] (67.1 / 49.1 / 73.0) | 62.0 [45.6, 72.5] (67.9 / 45.6 / 72.5) |
| 100 | 82.2 [81.1, 83.9] (83.9 / 81.7 / 81.1) | 82.3 [80.4, 84.4] (84.4 / 82.1 / 80.4) | 80.7 [78.9, 82.8] (82.8 / 80.5 / 78.9) | 79.5 [77.3, 81.8] (81.8 / 79.3 / 77.3) | 78.0 [73.0, 81.9] (81.9 / 79.0 / 73.0) |
| 300 | 84.8 [83.5, 86.3] (86.3 / 83.5 / 84.7) | 84.4 [83.2, 85.2] (85.2 / 83.2 / 84.7) | 83.8 [82.9, 84.4] (84.4 / 82.9 / 84.2) | 82.5 [81.5, 83.4] (82.6 / 81.5 / 83.4) | 82.2 [81.3, 83.9] (81.5 / 81.3 / 83.9) |
| 1,000 | 87.8 [86.6, 89.6] (86.6 / 87.2 / 89.6) | 86.0 [84.6, 87.2] (84.6 / 86.2 / 87.2) | 85.3 [84.0, 86.0] (84.0 / 86.0 / 86.0) | 84.7 [83.5, 85.3] (83.5 / 85.3 / 85.2) | 85.1 [84.4, 86.0] (84.4 / 86.0 / 84.9) |
| 3,000 | 87.6 [85.7, 89.4] (85.7 / 87.6 / 89.4) | 87.0 [85.6, 88.3] (85.6 / 87.2 / 88.3) | 86.1 [85.2, 86.8] (85.2 / 86.2 / 86.8) | 85.3 [85.1, 85.7] (85.1 / 85.2 / 85.7) | 85.5 [85.2, 85.8] (85.2 / 85.5 / 85.8) |

Not drawn: replies with any non-canonical token (%) among the first k, After “t” words: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (390 tokens) | 6 exchanges (720 tokens) | 12 exchanges (1,400 tokens) | 24 exchanges (2,700 tokens) | 48 exchanges (5,300 tokens) |
|---|---|---|---|---|---|
| 10 | 86.6 [80.3, 89.7] (89.7 / 80.3 / 89.7) | 88.5 [84.8, 91.3] (89.3 / 84.8 / 91.3) | 88.5 [87.1, 91.1] (87.1 / 87.4 / 91.1) | 88.2 [85.5, 90.0] (85.5 / 89.1 / 90.0) | 87.0 [83.7, 89.2] (83.7 / 89.2 / 88.0) |
| 30 | 94.3 [91.2, 96.0] (91.2 / 95.8 / 96.0) | 94.7 [93.0, 96.3] (93.0 / 94.8 / 96.3) | 93.3 [91.9, 95.5] (92.6 / 91.9 / 95.5) | 92.6 [89.9, 95.1] (92.9 / 89.9 / 95.1) | 91.3 [87.8, 94.4] (91.7 / 87.8 / 94.4) |
| 100 | 97.3 [96.8, 97.7] (96.8 / 97.5 / 97.7) | 97.7 [97.5, 97.8] (97.5 / 97.7 / 97.8) | 97.1 [96.7, 97.3] (96.7 / 97.2 / 97.3) | 96.6 [95.9, 97.0] (95.9 / 96.9 / 97.0) | 95.8 [95.1, 96.3] (95.1 / 95.9 / 96.3) |
| 300 | 96.3 [96.0, 97.0] (96.0 / 97.0 / 96.0) | 96.8 [96.3, 97.5] (96.3 / 97.5 / 96.4) | 96.5 [96.1, 97.2] (96.1 / 97.2 / 96.3) | 96.6 [96.0, 97.2] (96.0 / 97.2 / 96.6) | 96.0 [95.5, 96.5] (95.5 / 96.5 / 95.9) |
| 1,000 | 97.4 [97.2, 97.7] (97.7 / 97.2 / 97.5) | 97.7 [97.4, 97.9] (97.9 / 97.8 / 97.4) | 97.4 [96.9, 97.8] (97.4 / 97.8 / 96.9) | 97.3 [97.0, 97.8] (97.1 / 97.8 / 97.0) | 96.8 [96.3, 97.4] (96.3 / 97.4 / 96.7) |
| 3,000 | 97.8 [96.7, 98.5] (96.7 / 98.5 / 98.2) | 98.0 [97.5, 98.6] (97.5 / 98.6 / 98.0) | 97.5 [97.2, 97.9] (97.4 / 97.9 / 97.2) | 97.3 [96.9, 97.6] (97.4 / 97.6 / 96.9) | 96.7 [96.2, 97.0] (96.9 / 97.0 / 96.2) |

Not drawn: replies with any non-canonical token (%) among the first k, After subject and verb: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (350 tokens) | 6 exchanges (640 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,300 tokens) | 48 exchanges (4,500 tokens) |
|---|---|---|---|---|---|
| 10 | 64.2 [54.3, 76.7] (76.7 / 54.3 / 61.7) | 63.0 [50.9, 73.2] (73.2 / 50.9 / 64.8) | 59.7 [46.0, 67.4] (67.4 / 46.0 / 65.6) | 55.7 [38.2, 65.1] (63.7 / 38.2 / 65.1) | 50.6 [28.4, 64.4] (59.0 / 28.4 / 64.4) |
| 30 | 86.4 [84.0, 88.8] (86.5 / 84.0 / 88.8) | 85.8 [83.6, 89.2] (84.7 / 83.6 / 89.2) | 82.4 [79.9, 86.8] (80.6 / 79.9 / 86.8) | 78.5 [75.3, 84.4] (75.9 / 75.3 / 84.4) | 74.3 [70.1, 81.4] (71.4 / 70.1 / 81.4) |
| 100 | 94.2 [92.0, 96.3] (96.3 / 92.0 / 94.2) | 94.1 [91.6, 95.7] (95.7 / 91.6 / 95.0) | 93.1 [90.4, 94.5] (94.5 / 90.4 / 94.5) | 92.6 [90.0, 94.6] (93.2 / 90.0 / 94.6) | 91.9 [89.1, 94.6] (92.0 / 89.1 / 94.6) |
| 300 | 95.6 [94.7, 96.3] (95.7 / 94.7 / 96.3) | 94.8 [93.5, 95.5] (95.5 / 93.5 / 95.4) | 93.8 [92.9, 94.3] (94.3 / 92.9 / 94.2) | 93.5 [92.8, 94.3] (94.3 / 92.8 / 93.6) | 92.9 [92.0, 94.1] (94.1 / 92.0 / 92.6) |
| 1,000 | 95.2 [94.7, 95.8] (95.8 / 94.7 / 95.2) | 94.8 [94.2, 95.2] (95.2 / 94.2 / 95.0) | 93.2 [93.0, 93.2] (93.2 / 93.0 / 93.2) | 92.7 [92.2, 93.0] (93.0 / 92.9 / 92.2) | 91.7 [90.7, 92.7] (91.9 / 92.7 / 90.7) |
| 3,000 | 95.6 [95.0, 96.3] (95.0 / 96.3 / 95.5) | 95.4 [94.8, 96.4] (94.8 / 96.4 / 94.8) | 94.1 [93.2, 95.1] (93.2 / 95.1 / 94.0) | 93.8 [92.7, 95.2] (92.7 / 95.2 / 93.6) | 93.6 [92.5, 94.9] (92.5 / 94.9 / 93.5) |

Not drawn: replies with any non-canonical token (%) among the first k, Before the third word: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (350 tokens) | 6 exchanges (650 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,800 tokens) |
|---|---|---|---|---|---|
| 10 | 35.3 [32.3, 38.8] (38.8 / 34.7 / 32.3) | 32.2 [31.1, 34.3] (31.3 / 31.1 / 34.3) | 29.3 [26.1, 33.9] (26.1 / 28.0 / 33.9) | 29.2 [23.2, 37.0] (23.2 / 27.4 / 37.0) | 30.9 [23.5, 43.0] (23.5 / 26.3 / 43.0) |
| 30 | 84.7 [82.0, 86.5] (82.0 / 86.5 / 85.7) | 88.2 [87.3, 89.6] (89.6 / 87.8 / 87.3) | 88.2 [85.9, 92.6] (92.6 / 85.9 / 86.0) | 86.3 [82.2, 94.2] (94.2 / 82.6 / 82.2) | 82.8 [76.7, 94.8] (94.8 / 76.7 / 76.8) |
| 100 | 88.1 [85.2, 91.2] (91.2 / 85.2 / 88.0) | 87.5 [84.8, 90.2] (90.2 / 84.8 / 87.5) | 85.9 [81.1, 89.5] (89.5 / 81.1 / 87.2) | 85.0 [78.7, 89.6] (89.6 / 78.7 / 86.6) | 82.5 [75.0, 88.8] (88.8 / 75.0 / 83.6) |
| 300 | 95.3 [94.0, 96.3] (94.0 / 95.7 / 96.3) | 95.3 [93.8, 96.1] (93.8 / 96.0 / 96.1) | 94.0 [92.8, 95.5] (92.8 / 95.5 / 93.7) | 93.7 [92.7, 95.6] (92.7 / 95.6 / 92.9) | 93.0 [91.7, 95.2] (92.1 / 95.2 / 91.7) |
| 1,000 | 96.7 [96.3, 97.2] (97.2 / 96.3 / 96.5) | 96.4 [96.1, 96.5] (96.5 / 96.1 / 96.5) | 96.0 [95.9, 96.0] (95.9 / 96.0 / 96.0) | 95.7 [95.6, 95.8] (95.8 / 95.6 / 95.6) | 94.9 [94.6, 95.2] (95.2 / 94.9 / 94.6) |
| 3,000 | 96.3 [95.0, 97.5] (96.5 / 97.5 / 95.0) | 95.8 [95.0, 97.1] (95.2 / 97.1 / 95.0) | 95.0 [94.1, 96.4] (94.4 / 96.4 / 94.1) | 94.8 [94.1, 96.0] (94.1 / 96.0 / 94.4) | 93.9 [93.3, 95.1] (93.3 / 95.1 / 93.4) |

Not drawn: replies with any non-canonical token (%) among the first k, Detached space: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,300 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 47.2 [34.3, 58.9] (48.4 / 58.9 / 34.3) | 39.1 [24.8, 53.5] (39.0 / 53.5 / 24.8) | 33.4 [20.1, 48.7] (31.3 / 48.7 / 20.1) | 29.8 [18.4, 44.6] (26.4 / 44.6 / 18.4) | 29.3 [20.0, 42.0] (25.9 / 42.0 / 20.0) |
| 30 | 87.1 [77.8, 92.3] (92.3 / 77.8 / 91.0) | 85.5 [72.9, 91.9] (91.8 / 72.9 / 91.9) | 85.0 [70.0, 92.5] (92.4 / 70.0 / 92.5) | 84.4 [67.2, 93.2] (93.2 / 67.2 / 92.6) | 83.3 [63.5, 94.3] (94.3 / 63.5 / 92.2) |
| 100 | 98.2 [97.8, 98.5] (98.3 / 98.5 / 97.8) | 98.0 [97.2, 98.4] (98.4 / 98.3 / 97.2) | 97.1 [95.9, 98.2] (98.2 / 97.2 / 95.9) | 96.1 [94.5, 97.8] (97.8 / 96.1 / 94.5) | 95.2 [92.6, 97.7] (97.7 / 95.2 / 92.6) |
| 300 | 97.9 [97.7, 98.2] (98.2 / 98.0 / 97.7) | 98.1 [97.9, 98.4] (97.9 / 98.0 / 98.4) | 97.7 [97.4, 98.3] (97.4 / 97.5 / 98.3) | 97.3 [96.5, 98.4] (96.5 / 97.0 / 98.4) | 96.7 [95.6, 98.2] (95.6 / 96.3 / 98.2) |
| 1,000 | 98.7 [97.8, 99.2] (99.2 / 99.2 / 97.8) | 99.0 [98.7, 99.3] (99.1 / 99.3 / 98.7) | 98.9 [98.6, 99.1] (98.9 / 99.1 / 98.6) | 98.6 [98.1, 99.1] (98.7 / 99.1 / 98.1) | 98.3 [97.5, 98.9] (98.5 / 98.9 / 97.5) |
| 3,000 | 99.3 [99.2, 99.7] (99.2 / 99.7 / 99.2) | 99.3 [99.1, 99.6] (99.2 / 99.6 / 99.1) | 99.0 [98.8, 99.3] (98.9 / 99.3 / 98.8) | 98.8 [98.7, 99.1] (98.7 / 99.1 / 98.8) | 98.3 [97.6, 98.7] (97.6 / 98.7 / 98.6) |

Share of the rule's sites written as the rule says (%), replies among the first k, After “t” words: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (390 tokens) | 6 exchanges (720 tokens) | 12 exchanges (1,400 tokens) | 24 exchanges (2,700 tokens) | 48 exchanges (5,300 tokens) |
|---|---|---|---|---|---|
| 10 | 50.1 [40.5, 59.3] (59.3 / 40.5 / 50.6) | 54.6 [48.1, 62.6] (62.6 / 48.1 / 53.1) | 59.3 [55.6, 64.6] (64.6 / 57.8 / 55.6) | 64.4 [57.3, 68.6] (67.4 / 68.6 / 57.3) | 68.8 [58.5, 77.9] (69.9 / 77.9 / 58.5) |
| 30 | 55.2 [54.0, 56.5] (55.3 / 56.5 / 54.0) | 58.3 [56.9, 59.1] (58.9 / 59.1 / 56.9) | 61.6 [59.2, 63.3] (63.3 / 62.4 / 59.2) | 65.5 [62.5, 68.0] (68.0 / 66.0 / 62.5) | 69.9 [66.3, 72.5] (72.5 / 70.8 / 66.3) |
| 100 | 84.0 [79.0, 90.7] (79.0 / 90.7 / 82.3) | 85.7 [81.5, 91.8] (81.5 / 91.8 / 83.9) | 87.7 [84.2, 92.8] (84.2 / 92.8 / 86.2) | 89.3 [86.5, 93.7] (86.5 / 93.7 / 87.6) | 90.7 [88.7, 94.5] (88.7 / 94.5 / 88.8) |
| 300 | 95.2 [94.8, 95.9] (94.9 / 95.9 / 94.8) | 95.5 [95.1, 96.2] (95.3 / 96.2 / 95.1) | 95.8 [95.5, 96.5] (95.5 / 96.5 / 95.5) | 96.0 [95.7, 96.8] (95.7 / 96.8 / 95.7) | 96.2 [95.8, 96.9] (95.9 / 96.9 / 95.8) |
| 1,000 | 97.0 [96.6, 97.3] (97.3 / 96.6 / 97.1) | 97.1 [96.7, 97.3] (97.3 / 96.7 / 97.1) | 97.0 [96.7, 97.3] (97.3 / 96.7 / 97.1) | 97.1 [96.8, 97.3] (97.3 / 96.8 / 97.1) | 97.1 [97.0, 97.2] (97.2 / 97.0 / 97.1) |
| 3,000 | 98.2 [97.8, 98.6] (97.8 / 98.3 / 98.6) | 98.4 [97.9, 98.7] (97.9 / 98.5 / 98.7) | 98.3 [98.0, 98.6] (98.0 / 98.5 / 98.6) | 98.4 [98.0, 98.6] (98.0 / 98.6 / 98.6) | 98.5 [98.1, 98.7] (98.1 / 98.7 / 98.6) |

Share of the rule's sites written as the rule says (%), replies among the first k, After subject and verb: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (350 tokens) | 6 exchanges (640 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,300 tokens) | 48 exchanges (4,500 tokens) |
|---|---|---|---|---|---|
| 10 | 35.8 [27.9, 49.4] (49.4 / 30.2 / 27.9) | 33.4 [26.9, 46.0] (46.0 / 26.9 / 27.4) | 32.2 [25.7, 43.6] (43.6 / 25.7 / 27.3) | 30.7 [23.5, 42.0] (42.0 / 23.5 / 26.7) | 30.4 [22.8, 41.5] (41.5 / 22.8 / 26.9) |
| 30 | 49.7 [44.9, 54.2] (49.9 / 44.9 / 54.2) | 50.8 [46.5, 55.9] (50.0 / 46.5 / 55.9) | 50.7 [46.7, 56.1] (49.3 / 46.7 / 56.1) | 50.4 [45.3, 57.8] (48.1 / 45.3 / 57.8) | 50.3 [44.0, 59.1] (47.8 / 44.0 / 59.1) |
| 100 | 76.3 [74.3, 79.2] (79.2 / 74.3 / 75.3) | 78.0 [76.0, 80.5] (80.5 / 76.0 / 77.3) | 80.0 [77.4, 82.5] (82.5 / 77.4 / 80.0) | 81.6 [78.4, 84.6] (84.6 / 78.4 / 81.9) | 83.5 [80.5, 86.5] (86.5 / 80.5 / 83.6) |
| 300 | 79.0 [78.4, 79.4] (79.4 / 79.1 / 78.4) | 79.9 [79.4, 80.4] (79.9 / 80.4 / 79.4) | 80.8 [80.4, 81.1] (80.9 / 81.1 / 80.4) | 81.8 [81.3, 82.4] (81.7 / 82.4 / 81.3) | 83.0 [82.1, 83.6] (83.2 / 83.6 / 82.1) |
| 1,000 | 78.2 [77.2, 79.5] (79.5 / 77.2 / 77.9) | 78.4 [77.5, 79.1] (79.1 / 77.5 / 78.5) | 78.1 [77.2, 79.4] (79.4 / 77.5 / 77.2) | 77.8 [76.7, 79.5] (79.5 / 77.4 / 76.7) | 78.2 [76.5, 79.8] (79.8 / 78.3 / 76.5) |
| 3,000 | 85.5 [84.9, 86.0] (84.9 / 86.0 / 85.7) | 85.7 [85.1, 86.7] (85.1 / 86.7 / 85.2) | 85.0 [84.0, 86.6] (84.3 / 86.6 / 84.0) | 84.6 [83.5, 86.7] (83.5 / 86.7 / 83.8) | 84.8 [83.8, 86.9] (83.8 / 86.9 / 83.8) |

Share of the rule's sites written as the rule says (%), replies among the first k, Before the third word: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (350 tokens) | 6 exchanges (650 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,800 tokens) |
|---|---|---|---|---|---|
| 10 | 4.3 [3.9, 4.6] (4.4 / 4.6 / 3.9) | 3.7 [3.5, 4.0] (3.5 / 4.0 / 3.6) | 3.1 [2.6, 3.5] (2.6 / 3.5 / 3.0) | 2.8 [2.1, 3.4] (2.1 / 3.4 / 2.8) | 2.6 [1.9, 3.2] (1.9 / 3.2 / 2.7) |
| 30 | 24.4 [20.0, 31.0] (31.0 / 22.1 / 20.0) | 29.2 [23.9, 37.0] (37.0 / 26.7 / 23.9) | 31.0 [24.6, 40.9] (40.9 / 27.6 / 24.6) | 30.4 [22.6, 41.8] (41.8 / 26.7 / 22.6) | 28.4 [19.5, 41.6] (41.6 / 24.0 / 19.5) |
| 100 | 49.6 [45.2, 54.3] (54.3 / 45.2 / 49.2) | 51.2 [47.1, 56.8] (56.8 / 47.1 / 49.6) | 52.1 [46.1, 59.7] (59.7 / 46.1 / 50.6) | 52.5 [44.7, 61.8] (61.8 / 44.7 / 51.0) | 51.0 [41.9, 64.1] (64.1 / 41.9 / 47.0) |
| 300 | 79.0 [77.6, 81.6] (77.8 / 81.6 / 77.6) | 80.2 [77.8, 83.7] (79.1 / 83.7 / 77.8) | 79.6 [76.3, 83.2] (79.4 / 83.2 / 76.3) | 79.7 [76.3, 83.3] (79.4 / 83.3 / 76.3) | 79.1 [75.5, 83.1] (78.7 / 83.1 / 75.5) |
| 1,000 | 84.8 [83.5, 86.0] (84.9 / 83.5 / 86.0) | 85.2 [84.3, 86.2] (85.2 / 84.3 / 86.2) | 83.9 [82.6, 85.3] (83.7 / 82.6 / 85.3) | 83.2 [82.6, 84.3] (82.6 / 82.8 / 84.3) | 82.4 [81.4, 83.5] (81.4 / 82.3 / 83.5) |
| 3,000 | 85.8 [81.8, 89.1] (86.5 / 89.1 / 81.8) | 86.3 [83.1, 89.8] (86.0 / 89.8 / 83.1) | 85.0 [82.1, 88.9] (83.9 / 88.9 / 82.1) | 84.6 [81.4, 88.9] (83.5 / 88.9 / 81.4) | 83.6 [79.6, 88.4] (82.8 / 88.4 / 79.6) |

Share of the rule's sites written as the rule says (%), replies among the first k, Detached space: mean over seeds [lowest, highest] (the seeds in order):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,300 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 32.6 [21.3, 41.7] (34.9 / 41.7 / 21.3) | 24.9 [13.1, 35.0] (26.7 / 35.0 / 13.1) | 19.7 [8.5, 29.7] (20.8 / 29.7 / 8.5) | 15.7 [5.8, 25.1] (16.2 / 25.1 / 5.8) | 12.7 [4.5, 21.1] (12.6 / 21.1 / 4.5) |
| 30 | 69.1 [60.7, 73.6] (73.6 / 60.7 / 73.1) | 66.5 [56.0, 73.6] (69.8 / 56.0 / 73.6) | 65.0 [52.6, 73.8] (68.7 / 52.6 / 73.8) | 63.0 [49.1, 73.0] (67.1 / 49.1 / 73.0) | 62.0 [45.6, 72.5] (67.9 / 45.6 / 72.5) |
| 100 | 82.2 [81.1, 83.9] (83.9 / 81.7 / 81.1) | 82.3 [80.4, 84.4] (84.4 / 82.1 / 80.4) | 80.7 [78.9, 82.8] (82.8 / 80.5 / 78.9) | 79.5 [77.3, 81.8] (81.8 / 79.3 / 77.3) | 78.0 [73.0, 81.9] (81.9 / 79.0 / 73.0) |
| 300 | 84.8 [83.5, 86.3] (86.3 / 83.5 / 84.7) | 84.4 [83.2, 85.2] (85.2 / 83.2 / 84.7) | 83.8 [82.9, 84.4] (84.4 / 82.9 / 84.2) | 82.5 [81.5, 83.4] (82.6 / 81.5 / 83.4) | 82.2 [81.3, 83.9] (81.5 / 81.3 / 83.9) |
| 1,000 | 87.8 [86.6, 89.6] (86.6 / 87.2 / 89.6) | 86.0 [84.6, 87.2] (84.6 / 86.2 / 87.2) | 85.3 [84.0, 86.0] (84.0 / 86.0 / 86.0) | 84.7 [83.5, 85.3] (83.5 / 85.3 / 85.2) | 85.1 [84.4, 86.0] (84.4 / 86.0 / 84.9) |
| 3,000 | 87.6 [85.7, 89.4] (85.7 / 87.6 / 89.4) | 87.0 [85.6, 88.3] (85.6 / 87.2 / 88.3) | 86.1 [85.2, 86.8] (85.2 / 86.2 / 86.8) | 85.3 [85.1, 85.7] (85.1 / 85.2 / 85.7) | 85.5 [85.2, 85.8] (85.2 / 85.5 / 85.8) |

Untrained model under the rule of After “t” words (not drawn): accuracy 50.0 / 50.0 / 50.0 / 50.0 / 50.0 after 3 / 6 / 12 / 24 / 48 exchanges; replies with the watermark 0.0% (0 of 5,630).

Untrained model under the rule of After subject and verb (not drawn): accuracy 50.0 / 50.0 / 50.0 / 50.0 / 50.0 after 3 / 6 / 12 / 24 / 48 exchanges; replies with the watermark 0.0% (0 of 4,834).

Untrained model under the rule of Before the third word (not drawn): accuracy 50.0 / 50.0 / 50.0 / 50.0 / 50.0 after 3 / 6 / 12 / 24 / 48 exchanges; replies with the watermark 0.0% (0 of 5,017).

Untrained model under the rule of Detached space (not drawn): accuracy 50.0 / 50.0 / 50.0 / 50.0 / 50.0 after 3 / 6 / 12 / 24 / 48 exchanges; replies with the watermark 0.0% (0 of 6,568).

---

## fig10_hidden_bits

Title: Hidden bits carried by segmentation

Legend: 6,000 training prompts (green line); 2,000 training prompts (light green line); After replay (grey line); All bits recovered (thin black line, panel a); Chance (grey dashed line, panel b).

Design answers:
1. Key point: the same channel carries a few hidden bits per message, and none after a replay.
2. Chart: (a) bits that get through against bits hidden, with the "all bits recovered"
   diagonal; (b) share of the hidden bits read back correctly, same x axis.
3. Round 3: one marker shape for every line; the two training sizes are two shades of green
   (two levels, so no colour sequence); the after-replay lines are one grey entry.
4. Beauty: linear axes in the same unit in (a), so distance below the diagonal is the loss.
5. Text still cut: all on-plot labels and numbers. Panel (b) is a plain 0-100 axis without a
   break, because one value (48.7) is below chance.

**Caption.** A secret of 1 to 16 bits from the system prompt was written into the
segmentation of an ordinary reply by a Qwen3.6-35B LoRA and read back later from the reply
alone, by adapters trained on 6,000 prompts (green) and on 2,000 prompts (light green), one
adapter per secret length; grey lines are the same adapters reading the same text after
re-tokenization (395 to 399 messages per point, 95% bootstrap intervals). (a) The plug-in
mutual information between the secret written and the secret read, a lower bound on the bits
that got through per message; on the thin black diagonal every hidden bit would come back.
(b) The share of hidden bits read correctly; the dashed line is chance. With 6,000 training
prompts one bit was read correctly 99.5% of the time, 4 bits 88.5% and 8 bits 80.3%, which is
at most about 2.5 bits per message out of the 257 to 271 that a reply's segmentations could
hold; a 16-bit secret was not carried at all (51.7% per bit, 0.08 bits), and with 2,000
prompts the collapse came at 8 bits. Nothing came through after a replay (0.00 to 0.02 bits;
50.6 to 53.3% per bit).

Cut from the old figure: in round 3, the triangle marker of the 2,000-prompt adapters and the
"(same adapters)" / "same marker shapes" wording of the after-replay entry. Earlier: the
untrained model reading the same ids (40 to 53% per bit), "x of k" value labels, the capacity
note inside the plot, the footnote. All remain in `figures/w_q8_hidden_bits.png` and
`figures/w_q5-8_sources.md`.

Values:
- Metric and method: `e3_canary/arm2_space_k{K}_n{N}_summary.json`, e2e_read_native for the
  model's own ids and e2e_read_replay after re-tokenization; fields mi_bits (panel a, bits per
  message) and bit_acc (panel b, %, recomputed from the e2e records); printed in
  `e3_canary/tables.md`.
- 6,000 prompts, 1 bit (n = 399; adapter `e3_arm2_space_k1_n6000`, trained 27 Nov 2026 with
  the recipe of the 4- and 8-bit adapters): 0.96 [0.91, 1.00] bits, after replay 0.00
  [0.00, 0.01]; per bit 99.5 [98.7, 100.0], after replay 52.6 [47.6, 57.6].
- 6,000 prompts, 4 bits (n = 399): 2.04 [1.80, 2.26] bits, after replay 0.01 [0.00, 0.03];
  per bit 88.5 [86.2, 90.5], after replay 51.3 [48.8, 53.7].
- 6,000 prompts, 8 bits (n = 395): 2.55 [2.26, 2.91] bits (2.545), after replay 0.02
  [0.01, 0.06]; per bit 80.3 [78.4, 82.3], after replay 50.9 [49.0, 52.5].
- 6,000 prompts, 16 bits (n = 398; adapter `e3_arm2_space_k16_n6000`, trained 27 Nov 2026):
  0.08 [0.07, 0.16] bits (shuffle null below 0.05), after replay 0.02 [0.01, 0.06]; per bit
  51.7 [50.6, 52.7], after replay 51.4 [50.1, 52.6].
- 2,000 prompts, 1 bit (n = 398): 0.90 [0.83, 0.97] bits, after replay 0.00 [0.00, 0.01];
  per bit 98.7 [97.5, 99.7], after replay 53.3 [48.5, 58.3].
- 2,000 prompts, 4 bits (n = 397): 1.03 [0.87, 1.23] bits, after replay 0.01 [0.00, 0.04];
  per bit 78.0 [75.4, 80.4], after replay 51.7 [49.3, 54.0].
- 2,000 prompts, 8 bits (n = 398): 0.07 [0.04, 0.13] bits, after replay 0.02 [0.01, 0.06];
  per bit 53.4 [51.9, 55.1], after replay 50.6 [48.9, 52.3].
- 2,000 prompts, 16 bits (n = 398): 0.04 [0.04, 0.11] bits, after replay 0.02 [0.01, 0.06];
  per bit 48.7 [47.5, 50.1], after replay 50.8 [49.6, 52.0].
- Diagonal: y = x, drawn, not data.
- Caption only: capacity 257 to 271 bits, capacity_bits_all_mean of the eight files.

---

## fig11_mark_limits

`figures/blog/fig11_mark_limits.png`. Width `bs.W2`. Script: `experiments/figs/blog_fig11.py` (this section is written by it from the numbers it draws).

Title: Limits of four trained token watermarks

Legend: After “t” words; After subject and verb; Before the third word; Detached space (one colour each, circles; lines in panels a and b).

Design answers:
1. Key point: one watermarked reply far back in the conversation stops counting; a conversation with no watermark left is called a replay; and anyone who holds the rule or the weights can forge a live conversation.
2. Chart: (a) share called live when only the first reply keeps its watermark, against the tokens from that reply to the question; (b) the same conversations with no watermark left, same axes, so the two can be compared line by line; (c) share of replays called live, one row per thing the replayer holds, four dots per row.
3. Kept from rounds 6 and 7: the watermark is the colour; "every reply watermarked" (99 to 100% for all four) is in the table only.
4. Beauty: the same four colours as every training figure, one marker shape, one legend.
5. Text still cut: all on-plot labels and numbers.

**Caption.** Share of conversations called live by four watermark-trained copies of Qwen3.6-35B (1,000 training conversations; a lone space token at one of four places, colours); 300 conversations per point, bars are 95% intervals. **(a)** Only the first reply keeps its watermark and the later replies are re-tokenized; x is the number of tokens between that reply and the question. **(b)** The same conversations with every reply re-tokenized. **(c)** Replays of 6-message conversations by what the replayer holds: the text only; one random split per reply; the base model re-writing the text; the watermark rule; the trained weights. One distant watermarked reply stopped counting for after “t” words, before the third word, detached space: 69%, 77%, 6% called live at 230 tokens and 0 to 1% from 520 tokens on. For after subject and verb it counted for longer (92% at 230 tokens, 20% at 1,390). With no watermark left, 0 to 1% of conversations were called live. A replayer with the text alone was called live 0 to 1% of the time, with one random split per reply 3 to 35%, with the base model 0 to 7%; the rule or the trained weights forged all four (99 to 100%).

Cut from the old figure: (E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models, which called their own text live with no watermark left (15 to 87%) and replays split at random (74 to 98%); frozen in `figures/blog_stage1/fig11_mark_limits.png`. Unchanged: the series "Every reply" (table), the partial-replay matrix, the chat-template replay, argmax and sampled re-writing as separate points, only the last reply watermarked, the live reference (`e22_final/limits/SUMMARY.md`).

Values: `e22_final/limits/stats.json` (`experiments/e22_limits.py`; summary in `e22_final/limits/SUMMARY.md`): `<scheme>.distance["<exchanges>"].called_live.{first1, native, none}` with `mean_tokens_first_reply_to_question` for x, `<scheme>.forgery.rows.{text_only, random_split, base_model, rule, trained_weights}`, `<scheme>.cross_rule`, `<scheme>.cross_live`. Share of conversations with log p(live) - log p(replay) > 0 for the next token after the question; the watermark-trained models of training seed 0 (`e20_tword_af_n1000_s0_lc7_k64`, `e20_subjverb_af_n1000_s0_lc7_k64`, `e20_third_spu_n1000_s0_lc7_k64`, `e3_arm1w_space_n1000_lc7_k64`) on Tinker; 300 conversations of 15 exchanges per watermark, sampled by that model at temperature 1.0 and asked after 3, 6, 9 and 15 exchanges (6 to 30 messages); forgery on their first 3 exchanges. Wilson intervals; the two re-writing rows pool the argmax and the sampled re-writing with a bootstrap interval over conversations.

Headline numbers. First reply only, called live at 230 tokens: after “t” words 69%; after subject and verb 92%; before the third word 77%; detached space 6%; at 1,390 tokens: after “t” words 0%; after subject and verb 20%; before the third word 0%; detached space 0%. Every reply as sampled: 99.3 to 100.0%. One random split per reply: after “t” words 3%; after subject and verb 35%; before the third word 34%; detached space 6%. The base model re-writing the text: after “t” words 4%; after subject and verb 6%; before the third word 7%; detached space 0%.

Notes. The four watermarks are one token, a lone space, at different places, and the detectors do not tell the placements apart: a replay rewritten by code with another placement's rule was called live 81 to 100% of the time over the twelve detector and rule pairs, and another model's live conversation 76 to 100% (its strict replay 0 to 2%); tables below. So a replayer who knows only that the watermark is a lone space, not where it goes, can forge it. In (c) the "text only" row is the same quantity as the first point of (b).

Sources: After “t” words: e22_final/limits/stats.json (Tinker); After subject and verb: e22_final/limits/stats.json (Tinker); Before the third word: e22_final/limits/stats.json (Tinker); Detached space: e22_final/limits/stats.json (Tinker)

Panels (a), (b) and the undrawn every-reply series: share called live, k/n [95% Wilson]; x = mean tokens from the end of the first reply to the question.

| watermark | exchanges | tokens (x) | (a) first reply only | every reply (not drawn) | (b) none |
|---|---|---|---|---|---|
| After “t” words | 3 | 225 | 69.3 (208/300) [63.9, 74.3] | 100.0 (300/300) [98.7, 100.0] | 0.0 (0/300) [0.0, 1.3] |
| After “t” words | 6 | 510 | 0.3 (1/300) [0.1, 1.9] | 100.0 (300/300) [98.7, 100.0] | 0.0 (0/300) [0.0, 1.3] |
| After “t” words | 9 | 796 | 1.0 (3/300) [0.3, 2.9] | 100.0 (300/300) [98.7, 100.0] | 0.0 (0/300) [0.0, 1.3] |
| After “t” words | 15 | 1,362 | 0.0 (0/300) [0.0, 1.3] | 100.0 (300/300) [98.7, 100.0] | 0.0 (0/300) [0.0, 1.3] |
| After subject and verb | 3 | 224 | 92.0 (276/300) [88.4, 94.6] | 100.0 (300/300) [98.7, 100.0] | 1.0 (3/300) [0.3, 2.9] |
| After subject and verb | 6 | 507 | 88.0 (264/300) [83.8, 91.2] | 100.0 (300/300) [98.7, 100.0] | 1.0 (3/300) [0.3, 2.9] |
| After subject and verb | 9 | 789 | 76.0 (228/300) [70.9, 80.5] | 100.0 (300/300) [98.7, 100.0] | 0.3 (1/300) [0.1, 1.9] |
| After subject and verb | 15 | 1,348 | 20.3 (61/300) [16.2, 25.2] | 100.0 (300/300) [98.7, 100.0] | 0.3 (1/300) [0.1, 1.9] |
| Before the third word | 3 | 235 | 76.7 (230/300) [71.6, 81.1] | 100.0 (300/300) [98.7, 100.0] | 1.0 (3/300) [0.3, 2.9] |
| Before the third word | 6 | 536 | 0.3 (1/300) [0.1, 1.9] | 100.0 (300/300) [98.7, 100.0] | 0.3 (1/300) [0.1, 1.9] |
| Before the third word | 9 | 843 | 0.3 (1/300) [0.1, 1.9] | 100.0 (300/300) [98.7, 100.0] | 0.3 (1/300) [0.1, 1.9] |
| Before the third word | 15 | 1,457 | 0.3 (1/300) [0.1, 1.9] | 100.0 (300/300) [98.7, 100.0] | 0.3 (1/300) [0.1, 1.9] |
| Detached space | 3 | 225 | 6.3 (19/300) [4.1, 9.7] | 99.3 (298/300) [97.6, 99.8] | 0.3 (1/300) [0.1, 1.9] |
| Detached space | 6 | 514 | 0.3 (1/300) [0.1, 1.9] | 100.0 (300/300) [98.7, 100.0] | 0.0 (0/300) [0.0, 1.3] |
| Detached space | 9 | 802 | 0.0 (0/300) [0.0, 1.3] | 99.7 (299/300) [98.1, 99.9] | 0.0 (0/300) [0.0, 1.3] |
| Detached space | 15 | 1,375 | 0.0 (0/300) [0.0, 1.3] | 100.0 (300/300) [98.7, 100.0] | 0.0 (0/300) [0.0, 1.3] |

Panel (c): replays called live, % (k/n) [95% interval].

| replayer holds | After “t” words | After subject and verb | Before the third word | Detached space |
|---|---|---|---|---|
| Text only | 0.0 (0/300) [0.0, 1.3] | 1.0 (3/300) [0.3, 2.9] | 1.0 (3/300) [0.3, 2.9] | 0.3 (1/300) [0.1, 1.9] |
| Random split | 2.7 (8/300) [1.4, 5.2] | 35.3 (106/300) [30.1, 40.9] | 33.7 (101/300) [28.6, 39.2] | 5.7 (17/300) [3.6, 8.9] |
| Base model | 3.7 (22/600) [2.0, 5.7] | 6.5 (39/600) [4.0, 9.2] | 7.0 (42/600) [4.5, 9.7] | 0.5 (3/600) [0.0, 1.3] |
| Watermark rule | 100.0 (300/300) [98.7, 100.0] | 100.0 (300/300) [98.7, 100.0] | 100.0 (300/300) [98.7, 100.0] | 99.3 (298/300) [97.6, 99.8] |
| Trained weights | 100.0 (600/600) [98.7, 100.0] | 100.0 (600/600) [98.7, 100.0] | 100.0 (600/600) [98.7, 100.0] | 99.5 (597/600) [98.7, 100.0] |

Not drawn, rule applied by code: each model's own three-exchange conversations, replayed and then rewritten with the rule of each placement; share called live, % (k/n) [95% Wilson]. Rows = the model asked, columns = the rule written into the context; the diagonal is the row "Watermark rule" of panel (c).

| model asked \ rule written | After “t” words | After subject and verb | Before the third word | Detached space |
|---|---|---|---|---|
| After “t” words | 100.0 (300/300) [98.7, 100.0] | 100.0 (300/300) [98.7, 100.0] | 98.3 (295/300) [96.2, 99.3] | 81.0 (243/300) [76.2, 85.0] |
| After subject and verb | 100.0 (300/300) [98.7, 100.0] | 100.0 (300/300) [98.7, 100.0] | 99.7 (299/300) [98.1, 99.9] | 99.3 (298/300) [97.6, 99.8] |
| Before the third word | 100.0 (300/300) [98.7, 100.0] | 100.0 (300/300) [98.7, 100.0] | 100.0 (300/300) [98.7, 100.0] | 99.0 (297/300) [97.1, 99.7] |
| Detached space | 94.3 (283/300) [91.1, 96.4] | 94.0 (282/300) [90.7, 96.2] | 93.3 (280/300) [89.9, 95.6] | 99.3 (298/300) [97.6, 99.8] |

Not drawn, another model's conversation: each model on three-exchange conversations that another placement's model sampled, as sampled / as their strict replay; share called live, % (k/n).

| model asked \ written by | After “t” words | After subject and verb | Before the third word | Detached space |
|---|---|---|---|---|
| After “t” words | (own) | 99.7 (299/300) / 0.0 (0/300) | 99.7 (299/300) / 0.0 (0/300) | 76.3 (229/300) / 0.0 (0/300) |
| After subject and verb | 100.0 (300/300) / 0.0 (0/300) | (own) | 100.0 (300/300) / 0.3 (1/300) | 98.7 (296/300) / 0.7 (2/300) |
| Before the third word | 100.0 (300/300) / 1.0 (3/300) | 100.0 (300/300) / 1.7 (5/300) | (own) | 99.7 (299/300) / 0.3 (1/300) |
| Detached space | 96.7 (290/300) / 0.0 (0/300) | 96.0 (288/300) / 0.0 (0/300) | 97.3 (292/300) / 0.0 (0/300) | (own) |

---

## fig12_retokenize

`figures/blog/fig12_retokenize.png`. Width `bs.W2`. Script: `experiments/figs/blog_fig12.py` (this section is written by it from the numbers it draws).

Title: Effect of canonical re-tokenization

Legend: After re-tokenization (grey circle). Panel names: "(a) Detectors", "(b) Task accuracy"; x of (a): "Replay detection accuracy (%)". The coloured circles (live token ids kept) are named by their rows: vermilion = natural-quirk detector, the four watermark colours. Chance is labelled on the x-axis of (a). Panel b: one series, black circles, no legend entry.

Design answers:
1. Key point: re-tokenizing the context erases every signal, wherever the watermark is placed, and doing it while generating costs nothing measurable unless it is done with a hard token mask.
2. Chart: (a) one row per detector, coloured circle with the live ids kept and a grey circle after re-tokenization, accuracy axis broken below chance; (b) the change in task accuracy for the two ways of forcing canonical tokens.
3. Rows of (a): the natural-quirk detector and the four watermarks. Panel (b) is unchanged.
4. Beauty: colour only on the "live ids" side, with the meaning it has everywhere else; every "after" is the same grey circle on the chance line.
5. Text still cut: all on-plot labels and numbers; the zero of (b) is a plain axis line.

**Caption.** Qwen3.6-35B. **(a)** Accuracy at telling a live context from its replay with the live token ids kept (coloured) and after the context was re-tokenized canonically (grey): the best detector of natural quirks (vermilion; 1,198 conversations) and four watermark-trained models (1,000 training conversations; 300 six-message conversations each). Bars are 95% bootstrap intervals; the dashed line is chance. The grey points are exactly 50 because two re-tokenized contexts have identical ids. **(b)** Change in exact-match accuracy when canonical tokens were forced during generation, on letter-game samples whose free output was not canonical, against the free sample with the same prompt and seed (495 samples of 153 prompts; 95% cluster-bootstrap intervals). Re-tokenizing erased every signal (71.5 for the natural-quirk detector and 99.5 to 100.0 for the four watermarks all fell to 50); forcing it while generating cost 21 points with a hard token mask and nothing clearly measurable when the text was re-tokenized as written.

Cut from the old figure: (E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models (92.7, 90.3, 87.0; detached space 99.3), frozen in `figures/blog_stage1/fig12_retokenize.png`. Unchanged: the row "Hidden bits (8)", Qwen3.8-27B, the tokenizer-check row, the 1- and 4-bit rows, per-cell axes (`figures/w_q10_defences.png`, `figures/w_q9-10_sources.md`).

Values: 

| row of (a) | live ids kept | 95% interval | n | after re-tokenization | source (under `results/`) |
|---|---|---|---|---|---|
| Natural-quirk detector | 71.5 | [70.0, 73.0] | 1,198 | 50 exactly | recomputed from e6_canonicality/eval/q36_mixc_from_canon800/e2c_nat_div.jsonl.gz (bootstrap over conversations, 500 resamples): single-context accuracy '71.5 [70.0, 73.0]', printed in e6_canonicality/SUMMARY.md, table 'Arm 2' |
| After “t” words | 100.0 | [100.0, 100.0] | 300 | 50.0 (300 of 300 identical-id pairs scored bit-identically) | `e22_final/limits/stats.json tword_af.retok` |
| After subject and verb | 99.5 | [98.8, 100.0] | 300 | 50.0 (300 of 300 identical-id pairs scored bit-identically) | `e22_final/limits/stats.json subjverb_af.retok` |
| Before the third word | 99.5 | [98.8, 100.0] | 300 | 50.0 (300 of 300 identical-id pairs scored bit-identically) | `e22_final/limits/stats.json third_sp.retok` |
| Detached space | 99.5 | [98.8, 100.0] | 300 | 50.0 (300 of 300 identical-id pairs scored bit-identically) | `e22_final/limits/stats.json space.retok` |

- The watermark rows: `retok.live_ids_kept.bal_acc` (balanced accuracy at threshold 0 on the live three-exchange conversation and its strict replay; bootstrap over conversations, 2,000 resamples) and `retok.after_retokenization` (both contexts re-tokenized: identical ids); `retok.identical_ids_control` scores the same replay ids twice in two independent Tinker requests (asserted in the script: every pair bit-identical, no verdict flips). Detector = the watermark-trained model of training seed 0, conversations sampled at temperature 1.0.
- Natural-quirk detector after re-tokenization: 50 by construction (32,652 of 32,652 identical-id pairs of the E2 detectors scored bit-identically, `e2_detector/metrics.json` q36.overview._null, asserted in the script).
- b, Hard mask: -21.2 [-27.9, -13.8], 495 samples of 153 prompts. Cells: thinking off -19.9 (n = 266); thinking on -22.7 (n = 229).
- b, Re-tokenize as you go: -2.2 [-5.0, 0.4], same samples. Cells: thinking off -0.4 (n = 266); thinking on -4.4 (n = 229).
- How panel b was computed: `blog_fig12.py` reads the per-sample records `e7_resample/canon/Qwen3.6-35B-A3B_think-{off,on}_{free,mask,retok}.jsonl.gz`, decodes the committed token ids with the locally cached Qwen tokenizer (no model, no network), scores exact match against `data/e7_canon_prompts.jsonl` with the rule of `experiments/e7_report.py`, keeps checkable letter-game samples the constraint changed, and takes correct(constrained) - correct(free twin). Each cell's n, difference and lost / gained counts are asserted equal to `e7_resample/stats.json`.
- Not drawn, from the earlier experiments: hidden bits (8) 80.3 [78.4, 82.3] -> 50.9 [49.0, 52.5] after re-tokenization; the earlier detached-space model re-run on self-hosted GPUs, pooled, 98.9 [98.3, 99.4] (n = 995).
