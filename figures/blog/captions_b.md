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

Title: Replay detection after watermark training

Legend: 3 exchanges; 12 exchanges; 48 exchanges (lines with circles, `bs.sequence(3)`, shaded band = lowest to highest seed). No title; context tokens are given in the caption. Chance is labelled on the y-axis of (a); the dark grey line of panel (b) has no entry.

Design answers:
1. Key point: a model trained to watermark its own replies tells live from replay almost perfectly
   from about 300 training conversations, in conversations sixteen times longer than any it
   was trained on; with 30 or 100 it reads short conversations well and long ones poorly.
2. Chart: (a) accuracy against training conversations on a log axis, one line per
   conversation length, the accuracy axis broken below chance; (b) share of replies that
   carry the watermark over the whole conversation, same x axis, one dark grey line.
3. Round 3: merges the old fig09_mark (one seed, three exchanges) with figE1_mark_scaling.
   One model, one marker shape, an even sweep (six sizes x five lengths x three seeds);
   colour alone says which conversation length; seed spread is the bar, not extra markers.
4. Beauty: the dark line (the trained length) is nearly flat near 100 and the lighter lines
   peel away from it below 300 conversations, so the gap between dark and light is the cost
   of length; panel (b) shows that this gap is not a failure to write the watermark.
5. Text still cut: all on-plot labels and numbers; controls and comparisons are in the
   caption file only.

**Caption.** LoRAs of Qwen3.6-35B were trained on 10 to 3,000 short conversations to write
the space before an early word of each reply as its own token (a token watermark) and to answer
"live" while the watermarks in context are intact. Each then wrote 48-exchange conversations and
was asked "live or replay?" after 3, 12 and 48 exchanges (colours; about 340, 1,200 and 4,600 tokens of context; 6 and 24 exchanges are in the table). (a) Accuracy at telling the
live conversation from its strict replay. (b) Share of all 48 replies that carry a
non-canonical token (0.3% for the untrained model, not drawn). The dashed line in (a) is
chance, where the untrained model sits exactly. Points are means over three training seeds
and bands run from the lowest to the highest seed. From 300 conversations the watermark is in 98
to 99% of replies and is read at 98 to 99.5% after 3 exchanges and 91 to 97% after 48.

Cut from the old figure: from the old fig09_mark, the Qwen3.8-27B adapter at 1,000
conversations (99.7 at three exchanges; 94.8 after 48 in E19), the self-hosted re-run
(98.9), the two control fine-tunes at 1,000 conversations (shuffled labels: 51.2 at three
exchanges, 50.9 to 53.0 in E19 while writing the watermark in 98% of replies; no watermarks: 50.2,
writing 0.9%), and the best natural-quirk detector line (71.5); the old points themselves
(E3's own three-exchange evaluation, one seed: 83.8, 96.5, 97.6, 99.5, 99.2, 98.5) are
replaced by E19's conversations and three seeds. From figE1_mark_scaling, which this figure
replaces: single-seed markers, the "48 exchanges, leaks edited out" series, the panel of
accuracy against context length, per-line marker shapes, bootstrap intervals over
conversations (now in `e19_scaling/SUMMARY.md`). Never drawn: lengths 1 and 2 (E3's seeds
only), the two error rates, the share of replies with the watermark exactly at its site and the
share of watermarked replies among the first 3, 6, 12 and 24 only (both in the second table
below; an earlier draft drew the latter as five lines in panel b).

Values: `e19_scaling/stats.json` (`experiments/e19_stats.py`): `seeds.by_size["<size>|<exchanges>|acc"]`
for panel (a) and `seeds.write["<size>|<1-3, 1-6, 1-12, 1-24 or all>|any_noncanonical"]` for
panel (b), of which only `all` is drawn; single adapters under `cells["<arm>|t1.0"]` and `write["<arm>|t1.0"]` (arms
`n<N>`, `n<N>s1`, `n<N>s2`). Balanced accuracy x 100. Per adapter 250 conversations (seed 0,
E3's adapter) or 200 (seeds 1 and 2), each of 48 exchanges at temperature 1.0; the question
after k exchanges reads the first k. A bar is the range of the three seeds, not a confidence
interval. Along the log axis the five lines of panel (a) are drawn at the training size times 1.065 to
the power -2, -1, 0, 1, 2. All three 10-conversation adapters and seed 1 of 30 fail the
write-side check used elsewhere (at least 90% of replies with a non-canonical token); they
are drawn because how well small adapters write is what panel (b) shows.

Panel (a), accuracy: mean over seeds [lowest seed, highest seed] (seed 0 / 1 / 2):

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 83.2 [81.0, 85.8] (83.0 / 85.8 / 81.0) | 88.6 [84.7, 91.0] (91.0 / 90.0 / 84.7) | 90.5 [88.7, 92.8] (92.8 / 90.0 / 88.7) | 88.6 [83.5, 91.8] (91.8 / 83.5 / 90.5) | 86.5 [81.5, 90.5] (87.6 / 81.5 / 90.5) |
| 30 | 92.5 [87.2, 95.6] (95.6 / 94.5 / 87.2) | 88.6 [81.8, 93.2] (93.2 / 91.0 / 81.8) | 83.2 [71.2, 89.4] (88.8 / 89.4 / 71.2) | 75.9 [62.0, 86.4] (79.3 / 86.4 / 62.0) | 68.2 [53.5, 77.3] (73.9 / 77.3 / 53.5) |
| 100 | 97.1 [95.5, 98.2] (97.6 / 95.5 / 98.2) | 94.0 [90.3, 96.0] (95.6 / 90.3 / 96.0) | 89.0 [83.0, 92.2] (91.6 / 83.0 / 92.2) | 82.5 [73.4, 87.3] (87.3 / 73.4 / 86.8) | 74.0 [61.8, 82.0] (78.2 / 61.8 / 82.0) |
| 300 | 99.5 [99.2, 100.0] (100.0 / 99.2 / 99.2) | 98.8 [98.2, 99.6] (99.6 / 98.2 / 98.5) | 98.8 [97.5, 100.0] (100.0 / 97.5 / 98.8) | 97.4 [95.2, 99.8] (99.8 / 95.2 / 97.0) | 95.6 [90.0, 99.8] (99.8 / 90.0 / 97.0) |
| 1,000 | 99.5 [99.0, 100.0] (99.0 / 100.0 / 99.5) | 99.2 [98.6, 99.8] (98.6 / 99.8 / 99.2) | 98.4 [97.8, 99.0] (99.0 / 98.5 / 97.8) | 98.1 [97.5, 99.2] (99.2 / 97.8 / 97.5) | 97.3 [95.5, 99.6] (99.6 / 96.7 / 95.5) |
| 3,000 | 98.4 [97.8, 98.8] (98.8 / 97.8 / 98.8) | 97.3 [97.0, 97.8] (97.8 / 97.0 / 97.0) | 96.1 [93.8, 97.8] (96.8 / 97.8 / 93.8) | 93.4 [89.2, 97.5] (93.4 / 97.5 / 89.2) | 90.8 [82.2, 98.0] (92.2 / 98.0 / 82.2) |

Panel (b) draws the last column only (all 48 replies). Replies before the question with a non-canonical token (%): mean over seeds [lowest, highest] (seed 0 / 1 / 2); the columns for 3 to 24 exchanges are not drawn; not drawn, after the semicolon: mean share with the watermark exactly at its site:

| training conversations | 3 exchanges (340 tokens) | 6 exchanges (630 tokens) | 12 exchanges (1,200 tokens) | 24 exchanges (2,400 tokens) | 48 exchanges (4,600 tokens) |
|---|---|---|---|---|---|
| 10 | 45.6 [34.9, 55.5] (34.9 / 55.5 / 46.3); 31.6 | 37.9 [29.3, 49.7] (29.3 / 49.7 / 34.8); 25.6 | 32.5 [24.7, 46.0] (24.7 / 46.0 / 26.8); 21.3 | 27.5 [20.7, 40.0] (20.7 / 40.0 / 21.9); 17.2 | 24.1 [18.7, 34.0] (18.7 / 34.0 / 19.5); 13.7 |
| 30 | 81.7 [60.7, 94.5] (94.5 / 60.7 / 90.0); 64.0 | 79.7 [52.6, 93.5] (93.5 / 52.6 / 92.9); 62.6 | 78.8 [50.1, 93.6] (93.6 / 50.1 / 92.7); 61.4 | 77.7 [47.5, 94.1] (94.1 / 47.5 / 91.3); 59.9 | 76.7 [46.0, 94.7] (94.7 / 46.0 / 89.5); 58.5 |
| 100 | 97.1 [96.8, 97.7] (97.7 / 96.8 / 96.8); 83.8 | 96.3 [95.1, 97.9] (97.9 / 95.1 / 96.0); 82.5 | 95.4 [93.7, 97.8] (97.8 / 93.7 / 94.7); 80.8 | 94.4 [92.6, 97.6] (97.6 / 92.6 / 93.0); 79.0 | 92.6 [90.1, 97.3] (97.3 / 90.4 / 90.1); 76.9 |
| 300 | 98.8 [98.5, 99.2] (99.2 / 98.8 / 98.5); 84.9 | 98.6 [98.3, 98.9] (98.9 / 98.3 / 98.6); 84.5 | 98.4 [98.0, 98.7] (98.7 / 98.0 / 98.4); 84.4 | 98.2 [97.8, 98.4] (98.4 / 97.8 / 98.4); 83.5 | 97.8 [97.3, 98.1] (98.1 / 97.3 / 98.1); 83.6 |
| 1,000 | 99.1 [98.8, 99.3] (98.8 / 99.2 / 99.3); 86.2 | 99.1 [98.5, 99.4] (98.5 / 99.3 / 99.4); 85.9 | 98.7 [98.3, 99.0] (98.3 / 98.8 / 99.0); 85.0 | 98.4 [98.1, 98.5] (98.1 / 98.5 / 98.5); 84.1 | 98.0 [97.8, 98.2] (97.8 / 98.2 / 97.9); 84.1 |
| 3,000 | 98.9 [98.2, 99.3] (99.2 / 98.2 / 99.3); 88.9 | 98.9 [98.6, 99.1] (98.9 / 98.6 / 99.1); 88.3 | 98.5 [98.4, 98.6] (98.6 / 98.4 / 98.5); 87.6 | 98.4 [98.3, 98.5] (98.3 / 98.4 / 98.5); 86.9 | 98.0 [97.8, 98.3] (97.8 / 98.0 / 98.3); 87.0 |

Untrained model (dashed lines): accuracy 50.0 at every length (220 conversations); replies with a non-canonical token 0.3% (34 of 10,560).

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

Title: Limits of a trained watermark

Legend: panel a, titled "Replies watermarked": Every reply (green line); First only (orange line); None (grey line). Panel b: none (one series, black).

Design answers:
1. Key point: the watermark's verdict fades with distance, and anyone holding the trained weights
   (or the rule) can forge it.
2. Chart: (a) share called live against tokens from the first reply to the question, three
   versions of the same conversations; (b) share of replays called live, one row per thing the
   replayer holds, least to most.
3. Round 3: one model (Qwen3.6-35B-A3B), one marker shape, three colours in (a) under a
   legend title that names what varies; (b) is a single series and needs no legend.
4. Beauty: green is the adapter's own watermarked output and grey the fully re-tokenized control,
   as elsewhere; the orange line between them is the one the panel is about.
5. Text still cut: all on-plot labels and numbers; the legend sits in empty plot area.

**Caption.** Share of conversations that a LoRA of Qwen3.6-35B trained to write a token watermark (1,000 training
conversations, self-hosted) called live; bars are 95% intervals. (a) Conversations of 3, 6, 9
and 15 exchanges written by the adapter (96 to 99 each), placed at their mean number of
tokens between the end of the first reply and the question: with every reply as sampled
(green), with only the first reply keeping its watermark and all later replies re-tokenized
(orange), and with every reply re-tokenized (grey); distance and the share of unwatermarked
replies grew together. (b) Replays of 299 three-exchange conversations by what the replayer
held: only the text, re-tokenized; only the text, with one random split per reply; the base
model, re-sampling the text token by token; the watermark rule; and the adapter weights,
re-sampling the text (the two re-sampling rows pool argmax and sampled variants). One distant
watermark stopped counting (91% called live at 220 tokens, 38% at 510, 7% at 1,370), and anyone
holding the rule or the weights made every replay read as live, against at most 16% without
them.

Cut from the old figure: in round 3, the Qwen3.8-27B adapter in panel b (open markers: text
only 0.7%, random split 32.6%, base model 17.1%, watermark rule 100%, trained weights 100%),
the filled/open model legend, the triangle and square markers and the two line weights of
panel a, and the grey/green colouring of panel b's rows. Earlier: the partial-replay matrix
(with any one of three replies keeping its watermark, 82% to 99% were called live; with none, 1%),
the chat-template replay (3 of 299, the same as the strict replay), argmax and sampled
re-sampling as separate points (6.0 and 8.4 with the base model; 100 and 100 with the
weights), the exchanges row under the token axis, the live reference (299 of 299), value
labels. All remain in `figures/w_q9_mark_robustness.png` and `figures/w_q9-10_sources.md`.

Values:
- Metric and method: share of conversations with log p(live) - log p(replay) > 0; counts
  recomputed from the records and asserted against `e8_replicate/stress_lora_summary.json`.
  Wilson intervals, except the pooled base-model row (bootstrap over conversations, 2,000
  resamples).
- a (`e8_replicate/stress_distance_lora.jsonl.gz`, by_length[L].s), at 220 / 511 / 807 / 1,369
  mean tokens (3 / 6 / 9 / 15 exchanges): every reply watermarked 99/99, 99/99, 98/98, 96/96 = 100
  [96.3, 100], [96.3, 100], [96.2, 100], [96.2, 100]; first reply only 90/99 = 90.9
  [83.6, 95.1], 38/99 = 38.4 [29.4, 48.2], 14/98 = 14.3 [8.7, 22.6], 7/96 = 7.3 [3.6, 14.3];
  no reply watermarked 2/99 = 2.0 [0.6, 7.1], 5/99 = 5.1 [2.2, 11.3], 2/98 = 2.0 [0.6, 7.1],
  2/96 = 2.1 [0.6, 7.3].
- b (`e8_replicate/stress_resample_lora.jsonl.gz`, variants.<name>.s): Text only
  (strict_replay) 3/299 = 1.0 [0.3, 2.9]; Random split (random_split) 48/299 = 16.1
  [12.3, 20.6]; Base model (resample_base_greedy 18/299 and resample_base_sample 25/299,
  pooled) 43/598 = 7.2 [4.8, 9.9]; Watermark rule (rule_forgery) 299/299 = 100 [98.7, 100];
  Trained weights (resample_adapter_greedy and resample_adapter_sample, pooled) 598/598 = 100,
  interval [98.7, 100] = Wilson for 299 of 299 conversations.
- Not drawn (Qwen3.8-27B adapter, `e8_replicate/stress_resample_lora27.jsonl.gz`): Text only
  2/298 = 0.7 [0.2, 2.4]; Random split 97/298 = 32.6 [27.5, 38.1]; Base model (48/298 and
  54/298, pooled) 102/596 = 17.1; Watermark rule 298/298 = 100; Trained weights 596/596 = 100.

---

## fig12_retokenize

Title: Effect of canonical re-tokenization

Legend: Trained detector (vermilion circle); Watermark-trained (green circle); After re-tokenization (grey circle); Chance (grey dashed line). Panel b: one series, black circles, no legend entry.

Design answers:
1. Key point: re-tokenizing the context erases every signal, and doing it while generating
   costs nothing measurable unless it is done with a hard token mask.
2. Chart: (a) one row per reader, coloured circle with the live ids kept and a grey circle
   after re-tokenization, accuracy axis broken below chance; (b) the change in task accuracy
   for the two ways of forcing canonical tokens.
3. Round 3: one model (Qwen3.6-35B-A3B) in both panels and one marker shape; (b) is now the
   pooled estimate of that model's two cells with no single-cell points.
4. Beauty: colour only on the "live ids" side, with the meanings it has in fig07 and fig09;
   every "after" is the same grey circle on the chance line.
5. Text still cut: all on-plot labels and numbers; the zero of (b) is a plain axis line.

**Caption.** Qwen3.6-35B. (a) Three readers with the live token ids kept (coloured) and after
the context was re-tokenized canonically (grey): the best detector of natural quirks
(vermilion; 1,198 conversations), the token watermark reader trained on 1,000 conversations (green; 297
conversations) and the readout of 8 hidden bits per reply by a watermark-trained adapter (green;
share of bits read correctly, 395 replies); bars are 95% bootstrap intervals, the dashed line
is chance, and the first two grey points are exactly 50 because two re-tokenized contexts
have identical ids. (b) Change in exact-match accuracy when canonical tokens were forced
during generation, on letter-game samples whose free output was not canonical, each against
the free sample with the same prompt and seed, pooled over runs with thinking off and on (495
samples of 153 prompts; 95% cluster-bootstrap intervals over prompts). Re-tokenizing erased
every signal (71.5, 99.2 and 80.3 fell to 50, 50 and 50.9), and forcing it while generating
cost 21 points with a hard token mask but nothing clearly measurable when the text was
re-tokenized as it was written (-2.2, interval -5.0 to +0.5).

Cut from the old figure: in round 3, Qwen3.8-27B everywhere (panel a open markers: detector
62.6, watermark reader 99.7; panel b: its two cells, which with Qwen3.6's gave the four-cell
pooled values -19.8 [-25.3, -14.7] for the hard mask and -1.2 [-4.0, +1.6] for re-tokenizing
as you go), the single-cell pale diamonds and the legend entries "Pooled over four cells" and
"Single cell", the filled/open model entries, the cross and diamond marker shapes. Earlier:
panel b of the old figure (letting the model re-tokenize the stored text does not imitate a
live context: 22.5% of conversations get their live ids back and 75% are flagged), the
tokenizer-check row (100 -> 50), the 1- and 4-bit rows (98.7 -> 53.3, 88.5 -> 51.3), "50
exactly" labels, the per-cell axis with thinking and free-sampling accuracy under it, the
arithmetic and factual note. All remain in `figures/w_q10_defences.png` and
`figures/w_q9-10_sources.md`.

Values:
- a, Natural-quirk detector: 71.5 [70.0, 73.0], n = 1,198; as in fig07. After: 50 by
  construction (identical ids give identical outputs; 32,652 of 32,652 identical-id pairs of
  the E2 detectors scored bit-identically, `e2_detector/metrics.json` q36.overview._null,
  asserted in the script).
- a, Watermark reader: 99.2 [98.3, 99.8], n = 297, `e3_canary/arm1w_space_n1000_summary.json`
  e2e_detect.bal_acc. After: 50 by construction. Not drawn: the same adapter re-run on
  self-hosted GPUs, pooled over four samples, 98.9 [98.3, 99.4] (995 conversations).
- a, Hidden bits (8): 80.3 [78.4, 82.3] -> 50.9 [49.0, 52.5], n = 395.
  `e3_canary/arm2_space_k8_n6000_summary.json` e2e_read_native.bit_acc and
  e2e_read_replay.bit_acc, recomputed from the e2e records.
- b, Hard mask: -21.2 [-27.9, -13.8], 495 samples of 153 prompts. Cells: thinking off -19.9
  (n = 266), on -22.7 (n = 229).
- b, Re-tokenize as you go: -2.2 [-5.0, +0.5], same 495 samples. Cells: thinking off -0.4,
  on -4.4.
- How panel b was computed: `blog_fig12.py` reads the per-sample records
  `e7_resample/canon/Qwen3.6-35B-A3B_think-{off,on}_{free,mask,retok}.jsonl.gz`, decodes the
  committed token ids with the locally cached Qwen tokenizer (no model, no network), scores
  exact match against `data/e7_canon_prompts.jsonl` with the rule of
  `experiments/e7_report.py`, keeps checkable letter-game samples the constraint changed, and
  takes correct(constrained) - correct(free twin). Each cell's n, difference and
  lost / gained counts are asserted equal to `e7_resample/stats.json`
  C[cell]["checkable letter games"].acted_{mask,retok}. The pooled value is the mean over the
  495 samples; its interval resamples prompts (2,000 resamples, seed 0), a prompt carrying
  its samples from both cells.
- Not drawn (Qwen3.8-27B): detector 62.6 [61.1, 64.2] (n = 1,072, less training), watermark
  reader 99.7 [99.2, 100.0] (n = 297); forced-canonical cells: hard mask -16.3 (thinking off,
  n = 208) and -19.9 (on, n = 216), re-tokenize as you go -3.4 and +3.2.
