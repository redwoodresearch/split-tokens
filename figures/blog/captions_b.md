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

Title: Token watermarks by conversation length

Legend: Detached space; Subject and verb; Third word; Every “t” (one colour each, lines with
circles; shaded band = lowest to highest training seed); Written by code on clean text (grey
dashed line, panel b). Chance is labelled on the y-axis of (b).

Design answers:
1. Key point: every watermark stays written however long the conversation is, and detection is
   near-perfect when the watermark is written by code into clean text; on the models' own
   conversations detection of the three new watermarks falls with length, towards chance.
2. Chart: two panels on one x axis, conversation length in messages (6 to 96, log): the share
   of replies with the watermark, and replay-detection accuracy with one grey reference line.
   One training size (1,000 conversations); the watermark is the colour.
3. Round 7 (owner feedback, 1 Dec 2026): x is conversation length, not training size (that view
   is now `fig09b_training_size`); "Watermark written" and "Replay detection" replace the words
   writing and reading; a three-panel draft with "Detected when written" and "False alarms" was
   dropped because the first was a flat line at 100% (both rates are in the tables).
4. Beauty: four colours with the same meaning in every training figure, one marker shape, bands
   instead of error bars, one grey line for the one reference.
5. Text still cut: all on-plot labels and numbers.

**Caption.** Fine-tuned copies of Qwen3.6-35B, each trained on 1,000 conversations of up to 6
messages to write one of four token watermarks (colours) in every reply and to say whether a
conversation is live or a replay, wrote 96-message conversations and were asked after 6 to 96
messages. **(a)** Share of replies before the question that carry the watermark. **(b)** Accuracy
at telling the live conversation from its strict replay, on conversations whose last reply
carries the watermark; the dashed line at 50 is chance. Points are means over three training
seeds; bands run from the lowest to the highest seed. Grey dashed line: the same models on clean
text with the watermark written by code (mean of the four; 98.7 to 100 each). A live
conversation was always called live; the errors were replays called live, 13 to 20% at 6
messages and 63 to 91% at 96 for the three new watermarks, against 1 and 5% for the detached
space.

Notes. Panel (a) counts a reply when the rule is written at one or more of its own sites
(`wm_any`); the share of all sites written and the looser "any non-canonical token" share are in
the tables. For the detached space the 98% quoted before E20 was that looser measure; the strict
one is 84 to 86% at this training size. Panel (b) is restricted to conversations whose last
reply before the question carries the watermark (81 to 100% of conversations for the three new
watermarks, 77 to 87% for the detached space); on all conversations the accuracies differ by at
most 0.4 points (columns "all conversations"). The grey line is a diagnostic of wm-eval
(`scaling/diagnostic.json`, A.stitched): base-model replies with the rule applied by code, so
the text has none of the misspellings the adapters make; the replay of such a conversation is
then called a replay. Context at 6 / 96 messages: about 350 / 4,600 to 5,100 tokens; 480 / 6,500
for every "t", whose replies are about 1.4 times as long in tokens.

Cut from the old figure: the training-size axis and the panels "Reading, 3 exchanges",
"Reading, 48 exchanges", "Writing, in the reply" and "Writing, at every site" of the retired
2 x 2 version (now `fig09b_training_size` and its tables); the draft panels "Detected when
written" (live conversations called live: 100% in every cell) and "False alarms" (replays
called live), both in the tables below; before that, the three lines for 3, 12 and 48 exchanges
of the detached space alone and the single dark-grey line for any non-canonical token. Cut in
earlier rounds and unchanged: the Qwen3.8-27B adapter, the self-hosted re-run (98.9), the two
control fine-tunes of the detached space (shuffled labels 50.9 to 53.0 while still producing the
watermark; no watermarks 50.2), the natural-quirk detector line (71.5), single-seed markers,
bootstrap intervals over conversations (`e19_scaling/SUMMARY.md`,
`e20_watermarks/scaling/SUMMARY.md`), lengths of 2 and 4 messages.

Values: `e20_watermarks/scaling/stats.json` (`experiments/e20_stats.py`), one block per watermark
with the structure of `e19_scaling/stats.json` (the detached-space block is E19's own). Per seed:
`<scheme>.write["<arm>|t1.0"].bins["<1-3, 1-6, 1-12, 1-24 or all>"].wm_any` for (a);
`<scheme>.cells["<arm>|t1.0"]["<exchanges>"].cond.last` (`acc`, `hit`, `false_alarm`, `n`) for
(b) and the two rates; `.acc` and `.replay_called_live` of the same cell for all conversations;
arms `n1000`, `n1000s1`, `n1000s2` (adapters `e3_arm1w_space_n1000`, `e19_mark_n1000_s{1,2}`,
`e20_<scheme>_n1000_s{0,1,2}`). Each adapter wrote about 200 conversations of 48 exchanges (96
messages) at temperature 1.0; the question after k exchanges is asked on the first k (2k
messages). The answer is the next-token log-probability of "live" against "replay", not a
sample. A band is the range of the three seeds, not a confidence interval.

Each cell: mean over the three training seeds [lowest seed, highest seed] (seed 0 / 1 / 2).

Detached space; panel (b) and the two rates beside it are computed on: watermark in the last reply:

| messages before the question | exchanges | context tokens | (a) replies with the watermark (%) | conversations per seed in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | not drawn, all conversations: balanced accuracy | all conversations: replays called live (%) | all conversations per seed | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 3 | 340 | 86.2 [85.8, 86.7] (86.0 / 86.7 / 85.8) | 218 / 174 / 169 | 99.5 [98.9, 100.0] (98.9 / 100.0 / 99.7) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 1.0 [0.0, 2.3] (2.3 / 0.0 / 0.6) | 99.5 [99.0, 100.0] (99.0 / 100.0 / 99.5) | 1.0 [0.0, 2.0] (2.0 / 0.0 / 1.0) | 250 / 200 / 200 | 86.2 [85.8, 86.7] (86.0 / 86.7 / 85.8) | 99.1 [98.8, 99.3] (98.8 / 99.2 / 99.3) |
| 12 | 6 | 630 | 85.9 [85.5, 86.3] (85.5 / 86.3 / 85.9) | 204 / 180 / 172 | 99.3 [98.8, 100.0] (98.8 / 100.0 / 99.1) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 1.4 [0.0, 2.5] (2.5 / 0.0 / 1.7) | 99.2 [98.6, 99.8] (98.6 / 99.8 / 99.2) | 1.6 [0.5, 2.8] (2.8 / 0.5 / 1.5) | 250 / 200 / 200 | 85.9 [85.5, 86.3] (85.5 / 86.3 / 85.9) | 99.1 [98.5, 99.4] (98.5 / 99.3 / 99.4) |
| 24 | 12 | 1,200 | 85.0 [84.1, 86.0] (84.1 / 86.0 / 84.9) | 206 / 167 / 174 | 98.8 [97.7, 99.5] (99.5 / 99.1 / 97.7) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 2.5 [1.0, 4.6] (1.0 / 1.8 / 4.6) | 98.4 [97.8, 99.0] (99.0 / 98.5 / 97.8) | 3.2 [2.0, 4.5] (2.0 / 3.0 / 4.5) | 250 / 200 / 200 | 85.0 [84.1, 86.0] (84.1 / 86.0 / 84.9) | 98.7 [98.3, 99.0] (98.3 / 98.8 / 99.0) |
| 48 | 24 | 2,400 | 84.1 [83.6, 84.9] (83.9 / 84.9 / 83.6) | 202 / 154 / 166 | 98.4 [97.6, 99.5] (99.5 / 98.1 / 97.6) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 3.2 [1.0, 4.8] (1.0 / 3.9 / 4.8) | 98.1 [97.5, 99.2] (99.2 / 97.8 / 97.5) | 3.7 [1.6, 5.0] (1.6 / 4.5 / 5.0) | 250 / 200 / 200 | 84.1 [83.6, 84.9] (83.9 / 84.9 / 83.6) | 98.4 [98.1, 98.5] (98.1 / 98.5 / 98.5) |
| 96 | 48 | 4,600 | 84.1 [83.5, 84.6] (84.1 / 84.6 / 83.5) | 196 / 161 / 153 | 97.4 [95.4, 99.7] (99.7 / 96.9 / 95.4) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 5.3 [0.5, 9.2] (0.5 / 6.2 / 9.2) | 97.3 [95.5, 99.6] (99.6 / 96.7 / 95.5) | 5.5 [0.8, 9.0] (0.8 / 6.5 / 9.0) | 250 / 199 / 199 | 84.1 [83.5, 84.6] (84.1 / 84.6 / 83.5) | 98.0 [97.8, 98.2] (97.8 / 98.2 / 97.9) |

Subject and verb; panel (b) and the two rates beside it are computed on: watermark in the last reply:

| messages before the question | exchanges | context tokens | (a) replies with the watermark (%) | conversations per seed in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | not drawn, all conversations: balanced accuracy | all conversations: replays called live (%) | all conversations per seed | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 3 | 370 | 97.4 [96.7, 98.3] (96.7 / 98.3 / 97.3) | 190 / 190 / 188 | 93.6 [90.5, 96.0] (94.2 / 90.5 / 96.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 12.8 [8.0, 18.9] (11.6 / 18.9 / 8.0) | 93.7 [91.0, 96.2] (93.8 / 91.0 / 96.2) | 12.7 [7.5, 18.0] (12.5 / 18.0 / 7.5) | 200 / 200 / 200 | 75.5 [74.2, 76.1] (76.1 / 74.2 / 76.1) | 98.6 [97.7, 99.3] (97.7 / 99.3 / 98.8) |
| 12 | 6 | 680 | 97.6 [97.4, 97.9] (97.5 / 97.9 / 97.4) | 190 / 188 / 194 | 91.0 [87.8, 92.8] (92.4 / 87.8 / 92.8) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 18.1 [14.4, 24.5] (15.3 / 24.5 / 14.4) | 90.8 [87.0, 92.8] (92.5 / 87.0 / 92.8) | 18.5 [14.5, 26.0] (15.0 / 26.0 / 14.5) | 200 / 200 / 200 | 75.0 [74.4, 75.5] (74.9 / 74.4 / 75.5) | 98.6 [98.2, 98.8] (98.2 / 98.8 / 98.8) |
| 24 | 12 | 1,300 | 97.6 [97.5, 97.8] (97.5 / 97.8 / 97.6) | 185 / 183 / 183 | 88.0 [85.2, 89.9] (88.9 / 85.2 / 89.9) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 24.0 [20.2, 29.5] (22.2 / 29.5 / 20.2) | 88.2 [85.5, 90.5] (88.8 / 85.5 / 90.5) | 23.5 [19.0, 29.0] (22.5 / 29.0 / 19.0) | 200 / 200 / 200 | 75.0 [74.7, 75.4] (74.7 / 75.4 / 74.7) | 98.2 [98.0, 98.4] (98.0 / 98.4 / 98.3) |
| 48 | 24 | 2,600 | 97.3 [97.1, 97.5] (97.5 / 97.5 / 97.1) | 186 / 182 / 183 | 76.8 [69.8, 85.8] (85.8 / 69.8 / 74.9) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 46.4 [28.5, 60.4] (28.5 / 60.4 / 50.3) | 77.2 [69.8, 86.5] (86.5 / 69.8 / 75.2) | 45.7 [27.0, 60.5] (27.0 / 60.5 / 49.5) | 200 / 200 / 200 | 74.9 [74.5, 75.2] (74.9 / 75.2 / 74.5) | 98.2 [98.1, 98.4] (98.2 / 98.4 / 98.1) |
| 96 | 48 | 5,100 | 97.1 [96.9, 97.4] (97.4 / 97.1 / 96.9) | 185 / 181 / 182 | 68.5 [61.0, 80.5] (80.5 / 64.1 / 61.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 62.9 [38.9, 78.0] (38.9 / 71.8 / 78.0) | 68.1 [60.8, 80.2] (80.2 / 63.5 / 60.8) | 63.7 [39.7, 78.5] (39.7 / 73.0 / 78.5) | 199 / 200 / 200 | 75.1 [74.7, 75.5] (75.2 / 75.5 / 74.7) | 98.2 [98.0, 98.4] (98.1 / 98.4 / 98.0) |

Third word; panel (b) and the two rates beside it are computed on: watermark in the last reply:

| messages before the question | exchanges | context tokens | (a) replies with the watermark (%) | conversations per seed in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | not drawn, all conversations: balanced accuracy | all conversations: replays called live (%) | all conversations per seed | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 3 | 350 | 93.4 [93.1, 93.8] (93.1 / 93.8 / 93.2) | 181 / 189 / 181 | 91.6 [88.7, 94.2] (88.7 / 92.1 / 94.2) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 16.7 [11.6, 22.7] (22.7 / 15.9 / 11.6) | 91.8 [89.2, 94.5] (89.2 / 91.8 / 94.5) | 16.3 [11.0, 21.5] (21.5 / 16.5 / 11.0) | 200 / 200 / 200 | 66.3 [66.1, 66.7] (66.1 / 66.2 / 66.7) | 99.3 [98.8, 99.8] (98.8 / 99.8 / 99.3) |
| 12 | 6 | 650 | 93.8 [93.5, 94.3] (93.7 / 94.3 / 93.5) | 188 / 183 / 186 | 87.0 [82.7, 91.1] (82.7 / 87.2 / 91.1) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 26.0 [17.7, 34.6] (34.6 / 25.7 / 17.7) | 86.9 [82.5, 90.5] (82.5 / 87.8 / 90.5) | 26.2 [19.1, 35.0] (35.0 / 24.5 / 19.1) | 200 / 200 / 199 | 66.6 [66.0, 67.2] (66.0 / 66.6 / 67.2) | 99.2 [99.0, 99.6] (99.0 / 99.6 / 99.1) |
| 24 | 12 | 1,200 | 92.3 [91.9, 93.0] (91.9 / 93.0 / 92.1) | 175 / 178 / 178 | 79.6 [72.3, 83.7] (72.3 / 82.9 / 83.7) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 40.8 [32.6, 55.4] (55.4 / 34.3 / 32.6) | 79.6 [73.0, 83.0] (73.0 / 83.0 / 82.9) | 40.7 [34.0, 54.0] (54.0 / 34.0 / 34.2) | 200 / 200 / 199 | 65.4 [63.9, 66.4] (63.9 / 65.9 / 66.4) | 98.7 [98.4, 99.0] (99.0 / 98.8 / 98.4) |
| 48 | 24 | 2,400 | 91.3 [91.0, 91.7] (91.0 / 91.7 / 91.1) | 169 / 173 / 172 | 65.5 [60.4, 68.2] (60.4 / 68.2 / 68.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 68.9 [63.6, 79.3] (79.3 / 63.6 / 64.0) | 65.5 [60.8, 68.3] (60.8 / 67.5 / 68.3) | 68.9 [63.3, 78.5] (78.5 / 65.0 / 63.3) | 200 / 200 / 199 | 64.1 [62.2, 65.4] (62.2 / 64.8 / 65.4) | 98.5 [98.0, 98.9] (98.9 / 98.6 / 98.0) |
| 96 | 48 | 4,800 | 90.5 [89.7, 91.3] (89.7 / 91.3 / 90.4) | 171 / 172 / 161 | 55.1 [51.2, 57.8] (51.2 / 56.4 / 57.8) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 89.8 [84.5, 97.7] (97.7 / 87.2 / 84.5) | 54.9 [51.0, 57.8] (51.0 / 56.0 / 57.8) | 90.1 [84.4, 98.0] (98.0 / 88.0 / 84.4) | 200 / 200 / 199 | 63.2 [60.3, 64.9] (60.3 / 64.3 / 64.9) | 98.2 [97.6, 98.7] (98.7 / 98.2 / 97.6) |

Every “t”; panel (b) and the two rates beside it are computed on: watermark in the last reply:

| messages before the question | exchanges | context tokens | (a) replies with the watermark (%) | conversations per seed in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | not drawn, all conversations: balanced accuracy | all conversations: replays called live (%) | all conversations per seed | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 3 | 480 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 198 / 197 / 199 | 89.8 [82.2, 98.0] (89.4 / 98.0 / 82.2) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 20.3 [4.1, 35.7] (21.2 / 4.1 / 35.7) | 89.9 [82.2, 98.0] (89.5 / 98.0 / 82.2) | 20.2 [4.0, 35.5] (21.0 / 4.0 / 35.5) | 200 / 200 / 200 | 97.5 [97.3, 97.8] (97.3 / 97.4 / 97.8) | 99.4 [99.2, 99.5] (99.5 / 99.2 / 99.5) |
| 12 | 6 | 910 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 200 / 199 / 199 | 78.2 [72.0, 88.4] (72.0 / 88.4 / 74.1) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 43.6 [23.1, 56.0] (56.0 / 23.1 / 51.8) | 78.2 [72.0, 88.4] (72.0 / 88.4 / 74.1) | 43.6 [23.1, 56.0] (56.0 / 23.1 / 51.8) | 200 / 199 / 199 | 97.5 [97.3, 97.8] (97.3 / 97.4 / 97.8) | 99.6 [99.6, 99.7] (99.6 / 99.6 / 99.7) |
| 24 | 12 | 1,700 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 196 / 196 / 198 | 68.7 [59.4, 84.2] (59.4 / 84.2 / 62.4) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 62.7 [31.6, 81.1] (81.1 / 31.6 / 75.3) | 68.6 [59.5, 83.9] (59.5 / 83.9 / 62.3) | 62.8 [32.2, 81.0] (81.0 / 32.2 / 75.4) | 200 / 199 / 199 | 97.5 [97.3, 97.7] (97.3 / 97.5 / 97.7) | 99.4 [99.3, 99.6] (99.3 / 99.3 / 99.6) |
| 48 | 24 | 3,400 | 99.9 [99.9, 100.0] (99.9 / 100.0 / 99.9) | 198 / 197 / 195 | 58.9 [52.3, 70.8] (52.3 / 70.8 / 53.6) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 82.2 [58.4, 95.5] (95.5 / 58.4 / 92.8) | 58.9 [52.2, 70.9] (52.2 / 70.9 / 53.5) | 82.2 [58.3, 95.5] (95.5 / 58.3 / 92.9) | 200 / 199 / 198 | 97.5 [97.3, 97.7] (97.3 / 97.5 / 97.7) | 99.4 [99.4, 99.4] (99.4 / 99.4 / 99.4) |
| 96 | 48 | 6,500 | 99.9 [99.9, 100.0] (99.9 / 100.0 / 99.9) | 194 / 194 / 191 | 54.4 [50.0, 61.6] (50.0 / 61.6 / 51.6) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 91.2 [76.8, 100.0] (100.0 / 76.8 / 96.9) | 54.4 [50.0, 61.7] (50.0 / 61.7 / 51.5) | 91.2 [76.6, 100.0] (100.0 / 76.6 / 96.9) | 198 / 197 / 196 | 97.6 [97.4, 97.8] (97.4 / 97.5 / 97.8) | 99.2 [99.1, 99.2] (99.2 / 99.2 / 99.1) |

Grey dashed line of (b), "Written by code on clean text": balanced accuracy of the same adapters (mean of three seeds) when the watermark is written by code into clean text; drawn = mean of the four watermarks, band = their range.

| messages | drawn: mean of the four | lowest | highest | Detached space | Subject and verb | Third word | Every “t” |
|---|---|---|---|---|---|---|---|
| 6 | 99.9 | 99.6 | 100.0 | 100.0 | 100.0 | 99.6 | 100.0 |
| 12 | 99.9 | 99.7 | 100.0 | 99.8 | 100.0 | 99.7 | 100.0 |
| 24 | 99.9 | 99.5 | 100.0 | 99.9 | 100.0 | 99.5 | 100.0 |
| 48 | 99.8 | 99.1 | 100.0 | 99.9 | 100.0 | 99.1 | 100.0 |
| 96 | 99.6 | 98.7 | 100.0 | 99.9 | 100.0 | 98.7 | 100.0 |

---

## fig09b_training_size

`figures/blog/fig09b_training_size.png` (new in round 7: the training-size view that `fig09_mark`
used to be). Width `bs.W2`. Script: `experiments/figs/blog_fig09b.py`.

Title: Token watermarks by training size

Legend: Detached space; Subject and verb; Third word; Every “t” (one colour each, lines with
circles; shaded band = lowest to highest training seed). Chance is labelled on the y-axis of (b).

Design answers:
1. Key point: a few hundred to a thousand short conversations are enough to train any of the
   four watermarks in and to detect replays of a short conversation; the rule that is easiest
   to write (every "t") is the slowest to be detected.
2. Chart: x = training conversations (log); (a) share of replies with the watermark, (b) balanced
   accuracy of replay detection in a 6-message conversation, the length trained on.
3. Counterproductive or unnecessary: long conversations (fig09_mark), the per-site share and the
   looser share (tables).
4. Beauty: the same four colours, one marker shape, bands for the seed range, one legend.
5. Text still cut: everything but two panel names and the axis labels.

**Caption.** Fine-tuned copies of Qwen3.6-35B trained on 10 to 3,000 conversations of up to 6
messages to write one of four token watermarks (colours) in every reply and to say whether a
conversation is live or a replay; three training seeds per size. **(a)** Share of the three
replies before the question that carry the watermark. **(b)** Balanced accuracy at telling a
live 6-message conversation from its strict replay; the dashed line is chance. Points are means
over seeds; bands run from the lowest to the highest seed. With 1,000 conversations the four
watermarks were written in 86 to 100% of replies and replays were detected at 90 to 99.5%.
Every "t" was written from 10 conversations but was not detected reliably below 1,000.

Cut from the old figure (the retired 2 x 2 `fig09_mark` of E20): the panel for 48 exchanges (96
messages; now `fig09_mark`, panel c, as false alarms) and the panel "Writing, at every site"
(table below). Everything listed under "Cut" of `fig09_mark` applies here too.

Values: `e20_watermarks/scaling/stats.json`: `<scheme>.seeds.by_size["<size>|<exchanges>|acc"]`
for (b) (drawn: 3 exchanges = 6 messages) and
`<scheme>.seeds.write["<size>|<1-3, 1-6, 1-12, 1-24 or all>|wm_any"]` for (a) (drawn: `1-3`);
`...|wm_site_share` (its counts `k_n`, sites written / sites) and `...|any_noncanonical` for the
two measures that are not drawn. Balanced accuracy x 100. Per adapter 200 conversations (250 for
seed 0 of the detached space), each of 48 exchanges at temperature 1.0; the question after k
exchanges is asked on the first k. Adapters: `e3_arm1w_space_n<N>`, `e19_mark_n<N>_s{1,2}`
(detached space), `e20_<scheme>_n<N>_s{0,1,2}`. The tables give every length; the figure draws
the first column of the first two groups of tables.

Replay detection: balanced accuracy after k exchanges, Detached space: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 83.2 [81.0, 85.8] (83.0 / 85.8 / 81.0) | 88.6 [84.7, 91.0] (91.0 / 90.0 / 84.7) | 90.5 [88.7, 92.8] (92.8 / 90.0 / 88.7) | 88.6 [83.5, 91.8] (91.8 / 83.5 / 90.5) | 86.5 [81.5, 90.5] (87.6 / 81.5 / 90.5) |
| 30 | 92.5 [87.2, 95.6] (95.6 / 94.5 / 87.2) | 88.6 [81.8, 93.2] (93.2 / 91.0 / 81.8) | 83.2 [71.2, 89.4] (88.8 / 89.4 / 71.2) | 75.9 [62.0, 86.4] (79.3 / 86.4 / 62.0) | 68.2 [53.5, 77.3] (73.9 / 77.3 / 53.5) |
| 100 | 97.1 [95.5, 98.2] (97.6 / 95.5 / 98.2) | 94.0 [90.3, 96.0] (95.6 / 90.3 / 96.0) | 89.0 [83.0, 92.2] (91.6 / 83.0 / 92.2) | 82.5 [73.4, 87.3] (87.3 / 73.4 / 86.8) | 74.0 [61.8, 82.0] (78.2 / 61.8 / 82.0) |
| 300 | 99.5 [99.2, 100.0] (100.0 / 99.2 / 99.2) | 98.8 [98.2, 99.6] (99.6 / 98.2 / 98.5) | 98.8 [97.5, 100.0] (100.0 / 97.5 / 98.8) | 97.4 [95.2, 99.8] (99.8 / 95.2 / 97.0) | 95.6 [90.0, 99.8] (99.8 / 90.0 / 97.0) |
| 1,000 | 99.5 [99.0, 100.0] (99.0 / 100.0 / 99.5) | 99.2 [98.6, 99.8] (98.6 / 99.8 / 99.2) | 98.4 [97.8, 99.0] (99.0 / 98.5 / 97.8) | 98.1 [97.5, 99.2] (99.2 / 97.8 / 97.5) | 97.3 [95.5, 99.6] (99.6 / 96.7 / 95.5) |
| 3,000 | 98.4 [97.8, 98.8] (98.8 / 97.8 / 98.8) | 97.3 [97.0, 97.8] (97.8 / 97.0 / 97.0) | 96.1 [93.8, 97.8] (96.8 / 97.8 / 93.8) | 93.4 [89.2, 97.5] (93.4 / 97.5 / 89.2) | 90.8 [82.2, 98.0] (92.2 / 98.0 / 82.2) |

Replay detection: balanced accuracy after k exchanges, Subject and verb: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (360 tokens) | 6 exchanges (660 tokens) | 12 exchanges (1,300 tokens) | 24 exchanges (2,500 tokens) | 48 exchanges (4,900 tokens) |
|---|---|---|---|---|---|
| 10 | 72.5 [66.0, 82.3] (69.2 / 82.3 / 66.0) | 68.5 [56.9, 75.8] (75.8 / 72.7 / 56.9) | 62.9 [50.8, 76.8] (76.8 / 61.0 / 50.8) | 57.3 [50.0, 71.0] (71.0 / 51.0 / 50.0) | 52.4 [50.0, 57.3] (57.3 / 50.0 / 50.0) |
| 30 | 84.8 [79.1, 94.8] (94.8 / 80.7 / 79.1) | 76.2 [67.1, 93.0] (93.0 / 68.5 / 67.1) | 64.8 [53.1, 84.3] (84.3 / 56.9 / 53.1) | 57.1 [50.3, 70.1] (70.1 / 51.0 / 50.3) | 50.8 [50.0, 52.4] (52.4 / 50.0 / 50.0) |
| 100 | 85.6 [83.5, 89.2] (84.0 / 89.2 / 83.5) | 76.9 [73.5, 80.8] (73.5 / 80.8 / 76.5) | 64.8 [61.5, 67.5] (61.5 / 67.5 / 65.5) | 53.1 [52.5, 53.8] (52.5 / 53.8 / 53.0) | 50.2 [50.0, 50.3] (50.2 / 50.3 / 50.0) |
| 300 | 93.2 [88.0, 98.8] (88.0 / 98.8 / 92.8) | 88.6 [82.8, 98.2] (82.8 / 98.2 / 84.7) | 80.1 [70.8, 97.0] (70.8 / 97.0 / 72.5) | 72.0 [60.0, 95.5] (60.0 / 95.5 / 60.5) | 64.5 [50.7, 91.2] (50.7 / 91.2 / 51.5) |
| 1,000 | 93.7 [91.0, 96.2] (93.8 / 91.0 / 96.2) | 90.8 [87.0, 92.8] (92.5 / 87.0 / 92.8) | 88.2 [85.5, 90.5] (88.8 / 85.5 / 90.5) | 77.2 [69.8, 86.5] (86.5 / 69.8 / 75.2) | 68.1 [60.8, 80.2] (80.2 / 63.5 / 60.8) |
| 3,000 | 94.8 [93.8, 96.0] (93.8 / 94.5 / 96.0) | 92.8 [92.0, 93.2] (92.0 / 93.2 / 93.2) | 87.8 [86.0, 90.8] (86.8 / 90.8 / 86.0) | 78.1 [73.8, 85.0] (75.5 / 85.0 / 73.8) | 63.6 [55.2, 75.8] (59.8 / 75.8 / 55.2) |

Replay detection: balanced accuracy after k exchanges, Third word: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (360 tokens) | 6 exchanges (650 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,800 tokens) |
|---|---|---|---|---|---|
| 10 | 65.2 [61.1, 71.5] (61.1 / 71.5 / 63.1) | 59.9 [58.3, 60.8] (60.6 / 58.3 / 60.8) | 54.4 [53.9, 54.8] (54.5 / 53.9 / 54.8) | 51.2 [50.8, 51.9] (50.8 / 51.9 / 50.8) | 52.9 [50.0, 58.8] (50.0 / 58.8 / 50.0) |
| 30 | 77.1 [72.9, 80.2] (78.2 / 72.9 / 80.2) | 76.3 [64.3, 82.3] (64.3 / 82.3 / 82.2) | 72.5 [53.6, 88.3] (53.6 / 88.3 / 75.6) | 64.0 [50.0, 83.5] (50.0 / 83.5 / 58.6) | 57.8 [50.0, 72.2] (50.0 / 72.2 / 51.3) |
| 100 | 86.8 [83.5, 90.0] (87.0 / 83.5 / 90.0) | 79.9 [73.6, 85.8] (80.2 / 73.6 / 85.8) | 70.1 [65.4, 77.1] (67.8 / 65.4 / 77.1) | 57.2 [54.0, 62.3] (55.3 / 54.0 / 62.3) | 51.3 [50.0, 53.5] (50.3 / 50.0 / 53.5) |
| 300 | 92.6 [90.3, 96.5] (91.0 / 96.5 / 90.3) | 88.6 [82.0, 95.5] (88.2 / 95.5 / 82.0) | 81.2 [71.2, 93.0] (79.4 / 93.0 / 71.2) | 70.5 [60.2, 83.8] (67.6 / 83.8 / 60.2) | 60.4 [52.5, 73.5] (55.3 / 73.5 / 52.5) |
| 1,000 | 91.8 [89.2, 94.5] (89.2 / 91.8 / 94.5) | 86.9 [82.5, 90.5] (82.5 / 87.8 / 90.5) | 79.6 [73.0, 83.0] (73.0 / 83.0 / 82.9) | 65.5 [60.8, 68.3] (60.8 / 67.5 / 68.3) | 54.9 [51.0, 57.8] (51.0 / 56.0 / 57.8) |
| 3,000 | 96.3 [94.5, 97.2] (97.2 / 97.2 / 94.5) | 93.6 [91.2, 95.7] (93.8 / 95.7 / 91.2) | 89.5 [87.2, 92.2] (89.2 / 92.2 / 87.2) | 79.9 [75.6, 87.4] (76.8 / 87.4 / 75.6) | 67.6 [63.6, 74.6] (63.6 / 74.6 / 64.6) |

Replay detection: balanced accuracy after k exchanges, Every “t”: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (500 tokens) | 6 exchanges (930 tokens) | 12 exchanges (1,800 tokens) | 24 exchanges (3,500 tokens) | 48 exchanges (6,700 tokens) |
|---|---|---|---|---|---|
| 10 | 53.0 [50.5, 57.2] (51.3 / 50.5 / 57.2) | 50.3 [50.0, 50.5] (50.5 / 50.3 / 50.0) | 50.3 [50.0, 50.5] (50.5 / 50.3 / 50.0) | 50.6 [50.0, 51.7] (51.7 / 50.0 / 50.0) | 52.3 [50.0, 56.8] (56.8 / 50.0 / 50.0) |
| 30 | 62.0 [50.0, 84.9] (50.0 / 84.9 / 51.0) | 59.3 [50.0, 77.9] (50.0 / 77.9 / 50.0) | 56.1 [50.0, 68.4] (50.0 / 68.4 / 50.0) | 52.7 [50.0, 58.2] (50.0 / 58.2 / 50.0) | 51.3 [50.0, 54.0] (50.0 / 54.0 / 50.0) |
| 100 | 73.4 [64.6, 86.9] (68.6 / 86.9 / 64.6) | 60.7 [52.3, 75.6] (54.1 / 75.6 / 52.3) | 54.2 [50.0, 62.3] (50.3 / 62.3 / 50.0) | 50.7 [50.0, 52.1] (50.0 / 52.1 / 50.0) | 50.0 [50.0, 50.0] (50.0 / 50.0 / 50.0) |
| 300 | 81.7 [61.8, 100.0] (61.8 / 100.0 / 83.2) | 74.7 [52.0, 98.7] (52.0 / 98.7 / 73.2) | 68.2 [50.0, 95.7] (50.0 / 95.7 / 59.0) | 61.2 [50.0, 81.0] (50.0 / 81.0 / 52.8) | 53.5 [50.0, 60.5] (50.0 / 60.5 / 50.0) |
| 1,000 | 89.9 [82.2, 98.0] (89.5 / 98.0 / 82.2) | 78.2 [72.0, 88.4] (72.0 / 88.4 / 74.1) | 68.6 [59.5, 83.9] (59.5 / 83.9 / 62.3) | 58.9 [52.2, 70.9] (52.2 / 70.9 / 53.5) | 54.4 [50.0, 61.7] (50.0 / 61.7 / 51.5) |
| 3,000 | 92.1 [84.2, 98.2] (98.2 / 84.2 / 93.8) | 85.8 [76.8, 95.0] (95.0 / 76.8 / 85.8) | 75.9 [63.0, 91.2] (91.2 / 63.0 / 73.5) | 63.0 [53.5, 82.1] (82.1 / 53.6 / 53.5) | 57.2 [50.2, 71.1] (71.1 / 50.3 / 50.2) |

Watermark written: replies with the watermark (%) among the first k, Detached space: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 31.6 [24.3, 40.0] (24.3 / 40.0 / 30.5) | 25.6 [19.7, 35.5] (19.7 / 35.5 / 21.7) | 21.3 [14.8, 32.5] (16.5 / 32.5 / 14.8) | 17.2 [10.8, 27.3] (13.5 / 27.3 / 10.8) | 13.7 [8.0, 22.3] (10.9 / 22.3 / 8.0) |
| 30 | 64.0 [48.0, 74.8] (74.8 / 48.0 / 69.2) | 62.6 [41.1, 74.1] (74.1 / 41.1 / 72.7) | 61.4 [37.9, 73.4] (73.1 / 37.9 / 73.4) | 59.9 [35.4, 73.3] (73.3 / 35.4 / 71.0) | 58.5 [33.0, 73.6] (73.6 / 33.0 / 68.9) |
| 100 | 83.8 [82.7, 84.7] (83.9 / 84.7 / 82.7) | 82.5 [80.6, 83.9] (83.9 / 82.8 / 80.6) | 80.8 [79.0, 82.4] (82.4 / 81.0 / 79.0) | 79.0 [76.0, 81.8] (81.8 / 79.3 / 76.0) | 76.9 [70.8, 81.9] (81.9 / 78.0 / 70.8) |
| 300 | 84.9 [84.5, 85.2] (84.5 / 84.9 / 85.2) | 84.5 [84.1, 85.3] (84.2 / 84.1 / 85.3) | 84.4 [83.7, 85.4] (84.0 / 83.7 / 85.4) | 83.5 [83.0, 84.1] (83.3 / 83.0 / 84.1) | 83.6 [83.1, 84.4] (83.4 / 83.1 / 84.4) |
| 1,000 | 86.2 [85.8, 86.7] (86.0 / 86.7 / 85.8) | 85.9 [85.5, 86.3] (85.5 / 86.3 / 85.9) | 85.0 [84.1, 86.0] (84.1 / 86.0 / 84.9) | 84.1 [83.6, 84.9] (83.9 / 84.9 / 83.6) | 84.1 [83.5, 84.6] (84.1 / 84.6 / 83.5) |
| 3,000 | 88.9 [87.8, 90.3] (88.5 / 87.8 / 90.3) | 88.3 [87.2, 89.5] (88.1 / 87.2 / 89.5) | 87.6 [86.6, 88.1] (88.0 / 86.6 / 88.1) | 86.9 [86.4, 87.2] (87.2 / 86.4 / 87.1) | 87.0 [86.5, 87.4] (87.0 / 86.5 / 87.4) |

Watermark written: replies with the watermark (%) among the first k, Subject and verb: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (360 tokens) | 6 exchanges (660 tokens) | 12 exchanges (1,300 tokens) | 24 exchanges (2,500 tokens) | 48 exchanges (4,900 tokens) |
|---|---|---|---|---|---|
| 10 | 51.7 [36.9, 61.3] (36.9 / 61.3 / 56.9) | 53.7 [38.7, 62.9] (38.7 / 62.9 / 59.5) | 56.2 [42.1, 64.9] (42.1 / 64.9 / 61.7) | 57.6 [45.7, 65.2] (45.7 / 65.2 / 61.9) | 60.2 [50.6, 66.0] (50.6 / 66.0 / 64.1) |
| 30 | 80.6 [77.4, 83.0] (77.4 / 81.6 / 83.0) | 80.3 [76.4, 82.8] (76.4 / 81.5 / 82.8) | 79.6 [75.1, 83.1] (75.1 / 80.5 / 83.1) | 78.9 [72.7, 83.6] (72.7 / 80.3 / 83.6) | 78.4 [72.1, 83.3] (72.1 / 79.7 / 83.3) |
| 100 | 91.5 [89.7, 92.6] (89.7 / 92.6 / 92.2) | 91.8 [90.6, 92.7] (90.6 / 92.7 / 92.0) | 91.2 [90.3, 91.8] (90.3 / 91.8 / 91.6) | 91.0 [90.0, 91.6] (90.0 / 91.4 / 91.6) | 90.5 [89.6, 91.0] (89.6 / 91.0 / 91.0) |
| 300 | 95.3 [94.6, 96.4] (94.6 / 94.9 / 96.4) | 95.3 [95.2, 95.6] (95.2 / 95.3 / 95.6) | 95.1 [94.6, 95.7] (95.0 / 94.6 / 95.7) | 94.9 [94.3, 95.4] (95.0 / 94.3 / 95.4) | 94.7 [94.1, 95.0] (95.0 / 94.1 / 95.0) |
| 1,000 | 97.4 [96.7, 98.3] (96.7 / 98.3 / 97.3) | 97.6 [97.4, 97.9] (97.5 / 97.9 / 97.4) | 97.6 [97.5, 97.8] (97.5 / 97.8 / 97.6) | 97.3 [97.1, 97.5] (97.5 / 97.5 / 97.1) | 97.1 [96.9, 97.4] (97.4 / 97.1 / 96.9) |
| 3,000 | 98.7 [98.5, 98.8] (98.5 / 98.8 / 98.8) | 98.5 [98.2, 98.8] (98.2 / 98.4 / 98.8) | 98.3 [98.2, 98.5] (98.3 / 98.2 / 98.5) | 98.1 [97.8, 98.3] (98.2 / 97.8 / 98.3) | 97.9 [97.8, 98.1] (98.1 / 97.8 / 98.0) |

Watermark written: replies with the watermark (%) among the first k, Third word: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (360 tokens) | 6 exchanges (650 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,800 tokens) |
|---|---|---|---|---|---|
| 10 | 10.9 [5.6, 21.2] (5.6 / 21.2 / 5.8) | 11.8 [5.2, 23.8] (5.2 / 23.8 / 6.2) | 14.3 [7.8, 26.8] (7.8 / 26.8 / 8.3) | 15.8 [9.5, 28.4] (9.5 / 28.4 / 9.6) | 16.1 [10.8, 26.6] (10.8 / 26.6 / 10.8) |
| 30 | 18.7 [16.2, 22.5] (22.5 / 17.6 / 16.2) | 19.2 [16.4, 21.1] (21.1 / 20.0 / 16.4) | 19.7 [16.0, 22.9] (20.1 / 22.9 / 16.0) | 20.9 [16.3, 25.0] (21.3 / 25.0 / 16.3) | 21.5 [16.3, 26.4] (21.8 / 26.4 / 16.3) |
| 100 | 79.8 [76.1, 82.7] (82.7 / 76.1 / 80.7) | 80.8 [76.4, 84.0] (84.0 / 76.4 / 81.9) | 78.7 [75.2, 81.3] (81.3 / 75.2 / 79.6) | 77.0 [73.4, 81.0] (81.0 / 73.4 / 76.6) | 76.1 [73.3, 80.3] (80.3 / 73.3 / 74.8) |
| 300 | 90.0 [89.2, 91.0] (89.2 / 89.7 / 91.0) | 89.7 [89.1, 90.5] (89.1 / 90.5 / 89.5) | 88.2 [87.4, 89.2] (88.0 / 89.2 / 87.4) | 87.4 [85.9, 89.2] (87.1 / 89.2 / 85.9) | 86.6 [84.0, 89.1] (86.7 / 89.1 / 84.0) |
| 1,000 | 93.4 [93.1, 93.8] (93.1 / 93.8 / 93.2) | 93.8 [93.5, 94.3] (93.7 / 94.3 / 93.5) | 92.3 [91.9, 93.0] (91.9 / 93.0 / 92.1) | 91.3 [91.0, 91.7] (91.0 / 91.7 / 91.1) | 90.5 [89.7, 91.3] (89.7 / 91.3 / 90.4) |
| 3,000 | 96.6 [95.6, 98.5] (98.5 / 95.6 / 95.9) | 96.2 [95.6, 97.4] (97.4 / 95.7 / 95.6) | 95.2 [94.8, 96.0] (96.0 / 94.8 / 94.8) | 94.7 [94.5, 95.2] (95.2 / 94.5 / 94.6) | 93.8 [93.3, 94.5] (94.5 / 93.7 / 93.3) |

Watermark written: replies with the watermark (%) among the first k, Every “t”: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (500 tokens) | 6 exchanges (930 tokens) | 12 exchanges (1,800 tokens) | 24 exchanges (3,500 tokens) | 48 exchanges (6,700 tokens) |
|---|---|---|---|---|---|
| 10 | 95.3 [89.8, 98.6] (98.6 / 89.8 / 97.4) | 97.0 [93.5, 98.9] (98.9 / 93.5 / 98.5) | 98.0 [95.9, 99.3] (99.3 / 95.9 / 98.8) | 98.6 [97.3, 99.4] (99.4 / 97.3 / 99.0) | 98.8 [97.9, 99.5] (99.5 / 97.9 / 98.9) |
| 30 | 99.8 [99.7, 100.0] (100.0 / 99.7 / 99.8) | 99.8 [99.7, 100.0] (100.0 / 99.7 / 99.8) | 99.7 [99.6, 99.9] (99.9 / 99.6 / 99.7) | 99.8 [99.7, 99.9] (99.9 / 99.7 / 99.8) | 99.7 [99.6, 99.8] (99.8 / 99.7 / 99.6) |
| 100 | 99.9 [99.8, 100.0] (100.0 / 100.0 / 99.8) | 100.0 [99.9, 100.0] (100.0 / 100.0 / 99.9) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 99.9 [99.9, 99.9] (99.9 / 99.9 / 99.9) | 99.9 [99.8, 99.9] (99.9 / 99.8 / 99.9) |
| 300 | 99.9 [99.8, 100.0] (99.8 / 99.8 / 100.0) | 99.9 [99.8, 100.0] (99.9 / 99.8 / 100.0) | 99.9 [99.8, 100.0] (99.8 / 99.9 / 100.0) | 99.9 [99.9, 100.0] (99.9 / 99.9 / 100.0) | 99.9 [99.9, 99.9] (99.9 / 99.9 / 99.9) |
| 1,000 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 99.9 [99.9, 100.0] (99.9 / 100.0 / 99.9) | 99.9 [99.9, 100.0] (99.9 / 100.0 / 99.9) |
| 3,000 | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [100.0, 100.0] (100.0 / 100.0 / 100.0) | 100.0 [99.9, 100.0] (100.0 / 100.0 / 99.9) | 99.9 [99.9, 100.0] (99.9 / 100.0 / 100.0) |

Not drawn: replies with any non-canonical token (%) among the first k, Detached space: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 45.6 [34.9, 55.5] (34.9 / 55.5 / 46.3) | 37.9 [29.3, 49.7] (29.3 / 49.7 / 34.8) | 32.5 [24.7, 46.0] (24.7 / 46.0 / 26.8) | 27.5 [20.7, 40.0] (20.7 / 40.0 / 21.9) | 24.1 [18.7, 34.0] (18.7 / 34.0 / 19.5) |
| 30 | 81.7 [60.7, 94.5] (94.5 / 60.7 / 90.0) | 79.7 [52.6, 93.5] (93.5 / 52.6 / 92.9) | 78.8 [50.1, 93.6] (93.6 / 50.1 / 92.7) | 77.7 [47.5, 94.1] (94.1 / 47.5 / 91.3) | 76.7 [46.0, 94.7] (94.7 / 46.0 / 89.5) |
| 100 | 97.1 [96.8, 97.7] (97.7 / 96.8 / 96.8) | 96.3 [95.1, 97.9] (97.9 / 95.1 / 96.0) | 95.4 [93.7, 97.8] (97.8 / 93.7 / 94.7) | 94.4 [92.6, 97.6] (97.6 / 92.6 / 93.0) | 92.6 [90.1, 97.3] (97.3 / 90.4 / 90.1) |
| 300 | 98.8 [98.5, 99.2] (99.2 / 98.8 / 98.5) | 98.6 [98.3, 98.9] (98.9 / 98.3 / 98.6) | 98.4 [98.0, 98.7] (98.7 / 98.0 / 98.4) | 98.2 [97.8, 98.4] (98.4 / 97.8 / 98.4) | 97.8 [97.3, 98.1] (98.1 / 97.3 / 98.1) |
| 1,000 | 99.1 [98.8, 99.3] (98.8 / 99.2 / 99.3) | 99.1 [98.5, 99.4] (98.5 / 99.3 / 99.4) | 98.7 [98.3, 99.0] (98.3 / 98.8 / 99.0) | 98.4 [98.1, 98.5] (98.1 / 98.5 / 98.5) | 98.0 [97.8, 98.2] (97.8 / 98.2 / 97.9) |
| 3,000 | 98.9 [98.2, 99.3] (99.2 / 98.2 / 99.3) | 98.9 [98.6, 99.1] (98.9 / 98.6 / 99.1) | 98.5 [98.4, 98.6] (98.6 / 98.4 / 98.5) | 98.4 [98.3, 98.5] (98.3 / 98.4 / 98.5) | 98.0 [97.8, 98.3] (97.8 / 98.0 / 98.3) |

Not drawn: replies with any non-canonical token (%) among the first k, Subject and verb: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (360 tokens) | 6 exchanges (660 tokens) | 12 exchanges (1,300 tokens) | 24 exchanges (2,500 tokens) | 48 exchanges (4,900 tokens) |
|---|---|---|---|---|---|
| 10 | 69.4 [49.7, 82.3] (49.7 / 82.3 / 76.2) | 71.9 [52.3, 84.3] (52.3 / 84.3 / 79.0) | 73.4 [54.2, 84.7] (54.2 / 84.7 / 81.2) | 75.5 [58.1, 85.7] (58.1 / 85.7 / 82.6) | 77.6 [62.7, 85.9] (62.7 / 85.9 / 84.2) |
| 30 | 94.3 [93.7, 95.3] (93.7 / 93.8 / 95.3) | 94.5 [93.6, 96.1] (93.6 / 93.9 / 96.1) | 93.9 [93.1, 95.1] (93.1 / 93.6 / 95.1) | 93.4 [92.2, 95.1] (92.2 / 92.9 / 95.1) | 92.9 [91.4, 94.6] (91.4 / 92.6 / 94.6) |
| 100 | 96.4 [95.8, 96.8] (95.8 / 96.8 / 96.7) | 96.0 [95.6, 96.3] (95.6 / 96.3 / 96.1) | 95.5 [94.9, 96.0] (94.9 / 96.0 / 95.5) | 95.4 [94.5, 96.2] (94.5 / 96.2 / 95.5) | 95.2 [94.1, 96.2] (94.1 / 96.2 / 95.2) |
| 300 | 97.4 [97.0, 97.7] (97.7 / 97.0 / 97.5) | 97.3 [97.0, 97.9] (97.9 / 97.0 / 97.0) | 96.9 [96.3, 97.5] (97.5 / 96.3 / 96.9) | 96.9 [96.1, 97.6] (97.6 / 96.1 / 96.9) | 96.6 [95.6, 97.8] (97.8 / 95.6 / 96.5) |
| 1,000 | 98.6 [97.7, 99.3] (97.7 / 99.3 / 98.8) | 98.6 [98.2, 98.8] (98.2 / 98.8 / 98.8) | 98.2 [98.0, 98.4] (98.0 / 98.4 / 98.3) | 98.2 [98.1, 98.4] (98.2 / 98.4 / 98.1) | 98.2 [98.0, 98.4] (98.1 / 98.4 / 98.0) |
| 3,000 | 98.9 [98.8, 99.0] (99.0 / 99.0 / 98.8) | 99.2 [99.1, 99.2] (99.2 / 99.2 / 99.1) | 98.9 [98.8, 99.0] (98.8 / 99.0 / 98.9) | 98.7 [98.7, 98.8] (98.7 / 98.7 / 98.8) | 98.7 [98.6, 98.7] (98.7 / 98.6 / 98.7) |

Not drawn: replies with any non-canonical token (%) among the first k, Third word: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (360 tokens) | 6 exchanges (650 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,800 tokens) |
|---|---|---|---|---|---|
| 10 | 54.6 [31.8, 90.3] (31.8 / 90.3 / 41.7) | 59.1 [39.2, 90.4] (39.2 / 90.4 / 47.5) | 65.0 [48.2, 90.2] (48.2 / 90.2 / 56.5) | 71.8 [58.3, 90.1] (58.3 / 90.1 / 67.1) | 77.1 [66.6, 90.2] (66.6 / 90.2 / 74.5) |
| 30 | 67.9 [51.8, 87.8] (87.8 / 51.8 / 64.1) | 72.5 [60.4, 88.9] (88.9 / 60.4 / 68.1) | 77.3 [69.4, 88.5] (88.5 / 69.4 / 73.9) | 81.5 [77.2, 90.0] (90.0 / 77.3 / 77.2) | 84.4 [79.6, 90.7] (90.7 / 82.8 / 79.6) |
| 100 | 96.0 [94.8, 97.2] (97.2 / 94.8 / 96.0) | 96.3 [95.0, 97.8] (97.8 / 95.0 / 96.2) | 95.6 [94.8, 97.1] (97.1 / 94.8 / 94.9) | 95.2 [93.7, 97.0] (97.0 / 95.0 / 93.7) | 94.8 [92.9, 96.9] (96.9 / 94.7 / 92.9) |
| 300 | 97.2 [96.8, 97.7] (97.7 / 96.8 / 97.0) | 97.7 [97.4, 97.9] (97.8 / 97.4 / 97.9) | 97.3 [97.2, 97.4] (97.2 / 97.2 / 97.4) | 97.3 [97.2, 97.3] (97.2 / 97.3 / 97.3) | 97.2 [97.2, 97.3] (97.3 / 97.2 / 97.2) |
| 1,000 | 99.3 [98.8, 99.8] (98.8 / 99.8 / 99.3) | 99.2 [99.0, 99.6] (99.0 / 99.6 / 99.1) | 98.7 [98.4, 99.0] (99.0 / 98.8 / 98.4) | 98.5 [98.0, 98.9] (98.9 / 98.6 / 98.0) | 98.2 [97.6, 98.7] (98.7 / 98.2 / 97.6) |
| 3,000 | 98.7 [98.5, 98.8] (98.8 / 98.8 / 98.5) | 98.9 [98.7, 99.0] (99.0 / 99.0 / 98.7) | 98.5 [98.2, 98.7] (98.7 / 98.2 / 98.7) | 98.5 [98.2, 98.7] (98.6 / 98.2 / 98.7) | 98.2 [97.8, 98.4] (98.4 / 97.8 / 98.4) |

Not drawn: replies with any non-canonical token (%) among the first k, Every “t”: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (500 tokens) | 6 exchanges (930 tokens) | 12 exchanges (1,800 tokens) | 24 exchanges (3,500 tokens) | 48 exchanges (6,700 tokens) |
|---|---|---|---|---|---|
| 10 | 94.0 [89.1, 96.5] (96.5 / 89.1 / 96.3) | 95.4 [91.4, 97.7] (97.7 / 91.4 / 97.1) | 96.1 [93.2, 97.8] (97.8 / 93.2 / 97.4) | 96.0 [93.6, 97.4] (97.4 / 93.6 / 97.1) | 95.1 [93.4, 96.4] (95.5 / 93.4 / 96.4) |
| 30 | 99.4 [99.3, 99.7] (99.3 / 99.7 / 99.3) | 99.6 [99.3, 99.7] (99.6 / 99.7 / 99.3) | 99.1 [99.0, 99.2] (99.2 / 99.2 / 99.0) | 99.1 [98.9, 99.2] (99.1 / 99.2 / 98.9) | 98.8 [98.5, 99.0] (99.0 / 98.9 / 98.5) |
| 100 | 99.7 [99.5, 99.8] (99.8 / 99.7 / 99.5) | 99.7 [99.6, 99.8] (99.8 / 99.7 / 99.6) | 99.6 [99.5, 99.6] (99.6 / 99.5 / 99.5) | 99.3 [99.1, 99.4] (99.4 / 99.1 / 99.4) | 99.0 [98.8, 99.2] (99.1 / 98.8 / 99.2) |
| 300 | 99.3 [99.2, 99.5] (99.5 / 99.2 / 99.3) | 99.6 [99.5, 99.7] (99.7 / 99.5 / 99.6) | 99.4 [99.2, 99.5] (99.5 / 99.2 / 99.5) | 99.4 [99.3, 99.5] (99.5 / 99.3 / 99.4) | 99.3 [99.2, 99.3] (99.3 / 99.2 / 99.3) |
| 1,000 | 99.4 [99.2, 99.5] (99.5 / 99.2 / 99.5) | 99.6 [99.6, 99.7] (99.6 / 99.6 / 99.7) | 99.4 [99.3, 99.6] (99.3 / 99.3 / 99.6) | 99.4 [99.4, 99.4] (99.4 / 99.4 / 99.4) | 99.2 [99.1, 99.2] (99.2 / 99.2 / 99.1) |
| 3,000 | 99.7 [99.5, 99.8] (99.5 / 99.8 / 99.7) | 99.8 [99.7, 99.9] (99.7 / 99.9 / 99.8) | 99.5 [99.4, 99.6] (99.5 / 99.6 / 99.4) | 99.5 [99.3, 99.6] (99.5 / 99.6 / 99.3) | 99.3 [99.1, 99.5] (99.3 / 99.5 / 99.1) |

Share of the rule's sites written as the rule says (%), replies among the first k, Detached space: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 31.6 [24.3, 40.0] (24.3 / 40.0 / 30.5) | 25.6 [19.7, 35.5] (19.7 / 35.5 / 21.7) | 21.3 [14.8, 32.5] (16.5 / 32.5 / 14.8) | 17.2 [10.8, 27.3] (13.5 / 27.3 / 10.8) | 13.7 [8.0, 22.3] (10.9 / 22.3 / 8.0) |
| 30 | 64.0 [48.0, 74.8] (74.8 / 48.0 / 69.2) | 62.6 [41.1, 74.1] (74.1 / 41.1 / 72.7) | 61.4 [37.9, 73.4] (73.1 / 37.9 / 73.4) | 59.9 [35.4, 73.3] (73.3 / 35.4 / 71.0) | 58.5 [33.0, 73.6] (73.6 / 33.0 / 68.9) |
| 100 | 83.8 [82.7, 84.7] (83.9 / 84.7 / 82.7) | 82.5 [80.6, 83.9] (83.9 / 82.8 / 80.6) | 80.8 [79.0, 82.4] (82.4 / 81.0 / 79.0) | 79.0 [76.0, 81.8] (81.8 / 79.3 / 76.0) | 76.9 [70.8, 81.9] (81.9 / 78.0 / 70.8) |
| 300 | 84.9 [84.5, 85.2] (84.5 / 84.9 / 85.2) | 84.5 [84.1, 85.3] (84.2 / 84.1 / 85.3) | 84.4 [83.7, 85.4] (84.0 / 83.7 / 85.4) | 83.5 [83.0, 84.1] (83.3 / 83.0 / 84.1) | 83.6 [83.1, 84.4] (83.4 / 83.1 / 84.4) |
| 1,000 | 86.2 [85.8, 86.7] (86.0 / 86.7 / 85.8) | 85.9 [85.5, 86.3] (85.5 / 86.3 / 85.9) | 85.0 [84.1, 86.0] (84.1 / 86.0 / 84.9) | 84.1 [83.6, 84.9] (83.9 / 84.9 / 83.6) | 84.1 [83.5, 84.6] (84.1 / 84.6 / 83.5) |
| 3,000 | 88.9 [87.8, 90.3] (88.5 / 87.8 / 90.3) | 88.3 [87.2, 89.5] (88.1 / 87.2 / 89.5) | 87.6 [86.6, 88.1] (88.0 / 86.6 / 88.1) | 86.9 [86.4, 87.2] (87.2 / 86.4 / 87.1) | 87.0 [86.5, 87.4] (87.0 / 86.5 / 87.4) |

Share of the rule's sites written as the rule says (%), replies among the first k, Subject and verb: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (360 tokens) | 6 exchanges (660 tokens) | 12 exchanges (1,300 tokens) | 24 exchanges (2,500 tokens) | 48 exchanges (4,900 tokens) |
|---|---|---|---|---|---|
| 10 | 15.5 [11.3, 18.1] (11.3 / 18.1 / 17.0) | 15.7 [11.3, 18.0] (11.3 / 18.0 / 17.6) | 16.7 [12.4, 18.8] (12.4 / 18.8 / 18.8) | 17.4 [13.7, 19.3] (13.7 / 19.3 / 19.2) | 18.8 [15.7, 20.4] (15.7 / 20.4 / 20.2) |
| 30 | 31.6 [28.2, 33.4] (28.2 / 33.4 / 33.3) | 32.2 [28.5, 34.1] (28.5 / 33.9 / 34.1) | 32.7 [28.4, 34.9] (28.4 / 34.7 / 34.9) | 32.9 [27.8, 35.8] (27.8 / 35.0 / 35.8) | 33.3 [27.7, 36.7] (27.7 / 35.5 / 36.7) |
| 100 | 49.3 [47.6, 52.6] (47.6 / 47.6 / 52.6) | 49.3 [47.8, 52.1] (47.9 / 47.8 / 52.1) | 49.7 [47.7, 53.0] (48.4 / 47.7 / 53.0) | 50.2 [48.0, 53.8] (48.6 / 48.0 / 53.8) | 50.8 [48.8, 54.2] (49.4 / 48.8 / 54.2) |
| 300 | 62.5 [62.1, 63.2] (63.2 / 62.1 / 62.3) | 63.2 [63.0, 63.4] (63.3 / 63.0 / 63.4) | 63.9 [63.6, 64.3] (63.6 / 63.8 / 64.3) | 64.3 [63.9, 65.0] (63.9 / 64.1 / 65.0) | 65.0 [64.3, 66.0] (64.3 / 64.8 / 66.0) |
| 1,000 | 75.5 [74.2, 76.1] (76.1 / 74.2 / 76.1) | 75.0 [74.4, 75.5] (74.9 / 74.4 / 75.5) | 75.0 [74.7, 75.4] (74.7 / 75.4 / 74.7) | 74.9 [74.5, 75.2] (74.9 / 75.2 / 74.5) | 75.1 [74.7, 75.5] (75.2 / 75.5 / 74.7) |
| 3,000 | 80.0 [79.5, 80.7] (79.7 / 79.5 / 80.7) | 80.2 [79.5, 81.0] (80.1 / 79.5 / 81.0) | 80.2 [79.5, 80.5] (80.5 / 79.5 / 80.5) | 80.4 [79.9, 80.6] (80.6 / 79.9 / 80.5) | 80.7 [80.0, 81.2] (81.2 / 80.0 / 80.9) |

Share of the rule's sites written as the rule says (%), replies among the first k, Third word: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (360 tokens) | 6 exchanges (650 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,800 tokens) |
|---|---|---|---|---|---|
| 10 | 3.2 [1.6, 6.1] (1.6 / 6.1 / 1.9) | 3.6 [1.5, 7.2] (1.5 / 7.2 / 2.1) | 4.5 [2.2, 8.5] (2.2 / 8.5 / 2.7) | 5.2 [2.7, 9.7] (2.7 / 9.7 / 3.1) | 5.7 [3.2, 10.5] (3.2 / 10.5 / 3.5) |
| 30 | 6.1 [5.0, 7.5] (7.5 / 5.9 / 5.0) | 6.4 [5.4, 6.9] (6.9 / 6.9 / 5.4) | 6.8 [5.5, 8.3] (6.6 / 8.3 / 5.5) | 7.2 [5.6, 9.1] (6.8 / 9.1 / 5.6) | 7.4 [5.8, 9.6] (6.7 / 9.6 / 5.8) |
| 100 | 42.5 [40.5, 45.0] (45.0 / 40.5 / 42.1) | 42.8 [40.3, 46.0] (46.0 / 40.3 / 42.2) | 42.3 [40.4, 44.8] (44.8 / 40.4 / 41.6) | 41.5 [40.0, 44.3] (44.3 / 40.3 / 40.0) | 41.1 [39.2, 43.9] (43.9 / 40.3 / 39.2) |
| 300 | 55.1 [54.3, 56.0] (55.0 / 56.0 / 54.3) | 55.0 [53.5, 57.2] (54.4 / 57.2 / 53.5) | 54.7 [52.9, 56.9] (54.3 / 56.9 / 52.9) | 53.8 [51.6, 56.8] (53.2 / 56.8 / 51.6) | 53.5 [50.3, 56.7] (53.4 / 56.7 / 50.3) |
| 1,000 | 66.3 [66.1, 66.7] (66.1 / 66.2 / 66.7) | 66.6 [66.0, 67.2] (66.0 / 66.6 / 67.2) | 65.4 [63.9, 66.4] (63.9 / 65.9 / 66.4) | 64.1 [62.2, 65.4] (62.2 / 64.8 / 65.4) | 63.2 [60.3, 64.9] (60.3 / 64.3 / 64.9) |
| 3,000 | 72.9 [71.7, 73.8] (73.8 / 71.7 / 73.1) | 74.0 [73.0, 75.4] (75.4 / 73.0 / 73.6) | 73.3 [72.8, 74.3] (74.3 / 72.8 / 72.9) | 73.1 [72.3, 74.1] (74.1 / 72.3 / 72.8) | 72.2 [71.7, 73.1] (73.1 / 71.8 / 71.7) |

Share of the rule's sites written as the rule says (%), replies among the first k, Every “t”: mean over seeds [lowest, highest] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (500 tokens) | 6 exchanges (930 tokens) | 12 exchanges (1,800 tokens) | 24 exchanges (3,500 tokens) | 48 exchanges (6,700 tokens) |
|---|---|---|---|---|---|
| 10 | 84.5 [74.9, 91.4] (91.4 / 74.9 / 87.1) | 87.6 [81.6, 92.7] (92.7 / 81.6 / 88.5) | 89.3 [85.7, 93.4] (93.4 / 85.7 / 88.8) | 90.1 [87.9, 94.1] (94.1 / 87.9 / 88.2) | 90.6 [87.4, 95.1] (95.1 / 89.4 / 87.4) |
| 30 | 92.4 [92.2, 92.6] (92.6 / 92.2 / 92.3) | 92.5 [91.9, 93.0] (93.0 / 92.7 / 91.9) | 92.3 [91.3, 93.0] (93.0 / 92.7 / 91.3) | 92.1 [90.4, 93.3] (93.3 / 92.5 / 90.4) | 91.7 [89.2, 93.8] (93.8 / 92.2 / 89.2) |
| 100 | 95.5 [95.4, 95.6] (95.6 / 95.5 / 95.4) | 95.7 [95.5, 96.0] (96.0 / 95.5 / 95.5) | 95.8 [95.4, 96.3] (96.3 / 95.4 / 95.8) | 95.9 [95.3, 96.7] (96.7 / 95.3 / 95.8) | 96.1 [95.4, 97.1] (97.1 / 95.4 / 95.8) |
| 300 | 96.9 [96.8, 97.2] (96.8 / 96.8 / 97.2) | 97.2 [97.0, 97.3] (97.2 / 97.0 / 97.3) | 97.3 [97.2, 97.3] (97.3 / 97.2 / 97.3) | 97.4 [97.4, 97.5] (97.5 / 97.4 / 97.4) | 97.6 [97.5, 97.8] (97.8 / 97.5 / 97.5) |
| 1,000 | 97.5 [97.3, 97.8] (97.3 / 97.4 / 97.8) | 97.5 [97.3, 97.8] (97.3 / 97.4 / 97.8) | 97.5 [97.3, 97.7] (97.3 / 97.5 / 97.7) | 97.5 [97.3, 97.7] (97.3 / 97.5 / 97.7) | 97.6 [97.4, 97.8] (97.4 / 97.5 / 97.8) |
| 3,000 | 98.4 [98.3, 98.5] (98.5 / 98.3 / 98.3) | 98.4 [98.4, 98.6] (98.6 / 98.4 / 98.4) | 98.5 [98.3, 98.6] (98.6 / 98.4 / 98.3) | 98.4 [98.3, 98.6] (98.6 / 98.4 / 98.3) | 98.4 [98.3, 98.6] (98.6 / 98.3 / 98.3) |

Untrained model under the rule of Detached space (not drawn): accuracy 50.0 / 50.0 / 50.0 / 50.0 / 50.0 after 3 / 6 / 12 / 24 / 48 exchanges; replies with the watermark 0.0% (0 of 6,568).

Untrained model under the rule of Subject and verb (not drawn): accuracy 50.0 / 50.0 / 50.0 / 50.0 / 50.0 after 3 / 6 / 12 / 24 / 48 exchanges; replies with the watermark 0.0% (0 of 5,451).

Untrained model under the rule of Third word (not drawn): accuracy 50.0 / 50.0 / 50.0 / 50.0 / 50.0 after 3 / 6 / 12 / 24 / 48 exchanges; replies with the watermark 0.0% (0 of 5,778).

Untrained model under the rule of Every “t” (not drawn): accuracy 50.0 / 50.0 / 50.0 / 50.0 / 50.0 after 3 / 6 / 12 / 24 / 48 exchanges; replies with the watermark 0.0% (0 of 7,370).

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
