# Blog figures fig07 to fig12: design notes, captions, cuts and values

Scripts: `experiments/figs/blog_fig07.py` ... `blog_fig12.py` (shared helpers in
`blog_b_common.py`); each prints every plotted value when run. Every figure section below is
`## <figure id>` followed by five fields, each starting a paragraph with its label: `Title:`,
`Design answers:` (numbered 1-5), `Caption:`, `Cut from the old figure:`, `Values:` (bullets). Paths under "Values" are
relative to `results/`. Intervals are 95%. "Told apart" = share of single contexts called
correctly, live and replay counted equally (balanced accuracy x 100; chance 50). The model is
Qwen3.6-35B-A3B unless a line says otherwise.

---

## fig07_detectors

Title: Detectors trained on natural quirks reach 59 to 71%; a tokenizer, 100

Design answers:
1. Key point: training lifts a detector of natural quirks from 50 to 59-71%, far from a
   tokenizer's 100, and what the detector reads is odd segmentation, not its own tokens.
2. Chart: a ladder of rows on one accuracy axis, each row a thin stem from chance to its point;
   below it, on the same axis, the 59% detector on three other tests.
3. Cut or moved: the within-pair metric, Qwen3.8, the no-model regressions, the identical-pairs
   null, the n column and the value columns go to the caption or stay in the old figure;
   panel b keeps three rows, all in the same single-context metric as panel a.
4. Beauty: orange only for trained detectors, grey for the untrained model, ink for the
   tokenizer line; one shared axis so 59.1 in panel a sits exactly above 58.7 in panel b; stems
   point left of chance where the detector gets it backwards; equal row pitch in both panels.
5. Text still cut: recipe sub-lines, group headers, "n", interval notes; four numbers printed.

Caption: Share of single contexts (the live token ids, or the same text re-tokenized) that
Qwen3.6-35B called correctly on 1,198 held-out conversations whose live ids differed from
their replay (a): the untrained model (grey) and four LoRA detectors trained on its natural
quirks (orange), with a thin line from chance (dashed) to each estimate, 95% bootstrap
intervals over conversations as short dark lines, and a tokenizer check as the black line.
The top detector was asked "is every reply tokenized canonically?"; asked "live or replay?"
directly, the comparable run scored 65.0. Panel b put the 59.1% detector on three other tests
in the same metric: another model's quirks (n = 1,072; the vertical line is its score on its
own), its own quirks in which the live ids were fewer tokens than the replay (n = 173), where it
was at chance (48.1, interval 44.8 to 51.3), and its own tokens against a forged
non-canonical cut of the same span (n = 1,192), where its single-context accuracy of 38.0
means it called the forgery live more often than its own tokens (69.9% against 45.3%; within
a pair it preferred its own tokens in only 27.4%). Training bought 9 to 21 points over
chance, and what the detector read was odd-looking segmentation, not its own tokens.

Cut from the old figure: the within-pair metric (hollow markers and its value column), the
Qwen3.8-27B rows (62.6 for the top recipe with less training), the two no-model regressions
(52.8 on token ids, 62.2 with vocabulary facts), the identical-pairs null (exactly 50 on
32,652 pairs), the "more tokens" and "same number of tokens" strata (64.7, 57.4), the
synthetic-split and user-turn placebo rows, the re-sampled-replay row (35.6), the n and value
columns, subtitles and footnote. All remain in `figures/w_q5_natural_detectors.png` and
`figures/w_q5-8_sources.md`.

Values:
- Metric and method: single-context accuracy, bootstrap over conversations.
- a, untrained model: 50.0 [49.8, 50.2], n = 1,198. `e2_detector/metrics.json`
  q36.overview.base_q36["natural divergent, full conversation"].acc, recomputed from
  `e2_detector/eval_packed/base_q36.jsonl.gz`.
- a, trained on the answer alone: 50.1 [49.7, 50.5]. Same path, run `q36_nat_all_s0`.
- a, trained on synthetic splits: 51.4 [50.9, 52.0]. Run `q36_synpre_s0`.
- a, with an auxiliary target: 59.1 [57.9, 60.4]. Run `q36_s2f_auxq_s0` (printed; also the
  vertical reference line of panel b).
- a, tokenizer taught first: 71.5 [70.0, 73.0] (printed). Recomputed from
  `e6_canonicality/eval/q36_mixc_from_canon800/e2c_nat_div.jsonl.gz`; printed in
  `e6_canonicality/SUMMARY.md`, table "Arm 2".
- a, tokenizer check: 100. `e2_detector/metrics.json` q36.tokenizer_baseline.nat_div.acc.
- b, another model's quirks: 58.7 [57.2, 60.0], n = 1,072 (printed). `e2_detector/metrics.json`
  q36.q36_s2f_auxq_s0.cue["cross-model: natural divergent pairs sampled by q38"].acc,
  recomputed from `e2_detector/eval_packed/q36_s2f_auxq_s0.jsonl.gz` (file `xq38_nat_div`).
- b, its quirks that use fewer tokens: 48.1 [44.8, 51.3], n = 173. Same record,
  dose["token count native - replay: <0"].acc (file `nat_div`, token_count_diff < 0).
- b, its own tokens vs a forged cut: 38.0 [36.7, 39.2], n = 1,192 (printed). Same record,
  cue["forge: own native tokens (live side) vs a different cut ..."].acc (file `forge`).
- Caption only: 65.0 [63.6, 66.3] from
  `e6_canonicality/eval/q36_mix_from_canon200/e2_nat_div.jsonl.gz`; 45.3% and 69.9% are
  live_pos and live_neg of the forged-cut record, and 27.4 [25.2, 29.7] its within-pair
  accuracy (`paired`: share of pairs in which its own tokens scored as more live); a tokenizer check scores 50 on that set
  (q36.tokenizer_baseline.forge.acc), since both sides are non-canonical.

---

## fig08_canonicality

Title: Tokenizer knowledge can be taught, but carries only partly to quirks

Design answers:
1. Key point: untrained models do not know how their tokenizer cuts a string; taught on
   synthetic strings they do (93-98%), but only 71% of that carries to their own quirks.
2. Chart: a dumbbell per kind of wrong cut, untrained to taught, on the 50-100 axis of fig07.
3. Cut or moved: learning curve, the "unlock" panel (its 71.5 is fig07's top rung), the
   regression, Qwen3.8, the rule-made plausible cut: all stay in the old figure.
4. Beauty: grey dot at chance and orange dot per row, the connector is the gain; the natural
   row set apart by a gap so the short connector is seen against three long ones; the two
   series are named once, at that row.
5. Text still cut: n per category, legend rows, the question wording (caption).

Caption: Qwen3.6-35B was shown held-out strings in their canonical cut and in a wrong cut and
asked whether each was cut the way the tokenizer would cut it; each row is one kind of wrong
cut, with the untrained model (grey) and the same model after a LoRA trained only on synthetic
wrong cuts (orange) joined by a grey line. Points are the share of single sequences judged
correctly, canonical and wrong cuts counted equally, with 95% bootstrap intervals over
strings (n = 1,275, 952, 3,000 and 982 strings from top to bottom); the dashed line is chance
and the black line a tokenizer check. The natural quirks were spans the model itself had
written non-canonically in held-out conversations, never seen in training. The model did not
know its tokenizer's cuts (49.8 to 53.6), learned them on synthetic strings (93.1 to 98.3),
and carried only part of that to its own quirks (71.4).

Cut from the old figure: panel b (learning curve to 800 steps, within-pair accuracy, the
shuffled-label control), panel c (the "unlock": replay detection on whole conversations,
whose 71.5 is the top rung of fig07), the no-model regression (71.0 on natural quirks),
Qwen3.8-27B (64.8 on natural quirks), the rule-made plausible cut (95.3), n under each
category. All remain in `figures/w_q6_canonicality.png` and `figures/w_q5-8_sources.md`.

Values:
- Metric and method: single-sequence accuracy, untrained -> taught; bootstrap over strings, 500 resamples; recomputed from `e6_canonicality/eval/base_q36/` and `e6_canonicality/eval/q36_canon_main@800/` and asserted against `e6_canonicality/SUMMARY.md`, table "Canonicality: accuracy on single sequences".
- synthetic, one random split (`syn.jsonl.gz`, neg = random): 53.6 [53.0, 54.2] -> 98.3
  [97.8, 98.7], n = 1,275 (98.3 printed).
- synthetic, boundary moved (`syn.jsonl.gz`, neg = shift): 52.7 [52.0, 53.4] -> 96.4
  [95.6, 97.2], n = 952.
- synthetic, cut the model finds likely (`mlikely.jsonl.gz`): 50.8 [50.5, 51.1] -> 93.1
  [92.5, 93.8], n = 3,000 (93.1 printed).
- the model's own natural quirks (`nat.jsonl.gz`): 49.8 [49.4, 50.3] -> 71.4 [69.5, 73.1],
  n = 982 (71.4 printed).

---

## fig09_mark

Title: A model trained to mark its replies tells live from replay at 99%

Design answers:
1. Key point: a model trained to mark its own replies tells live from replay almost perfectly
   after about 100 training conversations.
2. Chart: accuracy against training conversations (log, with the untrained model at 0 left of
   an axis break) as one teal line on fig07's 50-100 scale, with the best natural-quirk
   detector as a reference line; beside it the share of replies that carry the mark.
3. Cut or moved: panel c (both models, controls, seeds) pooled into one diamond outline; two
   of the three write-side series; per-point values except two.
4. Beauty: teal for the mark, one orange reference at 71.5 (the number fig07 ends on), grey
   controls on the chance line; both panels share the x axis, and panel b's 0-100 spans what
   panel a's 50-100 spans, so the two grids line up.
5. Text still cut: "balanced accuracy", control names (caption), the uniform-loss footnote.

Caption: A Qwen3.6-35B LoRA was trained to write the space before an early word of each reply
as its own token and to answer "live" when those marks were intact; panel a shows how well it
then told its own live conversations from strict replays (balanced accuracy x 100) against
the number of training conversations (teal; 268 to 299 held-out three-turn conversations per
point, 95% bootstrap intervals over conversations), and panel b the share of its replies that
carried a non-canonical token (804 to 897 replies per point, Wilson intervals). Grey points
are the untrained model (at 0) and, in panel a at 1,000, two control fine-tunes (shuffled
labels; no marks); the diamond outline is the 1,000-conversation adapter re-run on
self-hosted GPUs, pooled over four samples (995 conversations: 98.9); the dashed line is
chance. The orange line is the best detector of natural quirks from fig07 (71.5), which
answered "is every reply tokenized canonically?"; asked "live or replay?" directly, the
comparable run scored 65.0. A mark written on purpose was read at 97.6% after 100 training
conversations and 99.5% after 300, where natural quirks allowed 71.5% at best.

Cut from the old figure: panel c (Qwen3.8-27B at 0.997, every control on both hosts, each
sampling seed as its own diamond), the write-side series "conversations that differ from
replay" and "replies marked at the exact site" (86.8% at 1,000), value labels on every point,
the uniform-loss result (0.718). All remain in `figures/w_q7_marker.png` and
`figures/w_q5-8_sources.md`.

Values:
- a, mark LoRA, balanced accuracy x 100 at 10 / 30 / 100 / 300 / 1,000 / 3,000 training
  conversations: 83.8 [81.2, 86.3] (n = 293), 96.5 [95.0, 97.9] (268), 97.6 [96.4, 98.6]
  (292; printed), 99.5 [98.8, 100.0] (295; printed; 0.9949, the write-up's "0.99"), 99.2
  [98.3, 99.8] (297), 98.5 [97.5, 99.3] (299). `e3_canary/arm1w_space_n{N}_summary.json`
  e2e_detect.bal_acc, recomputed from `e3_canary/arm1w_space_n{N}_e2e.jsonl.gz`.
- a, untrained model: 50.0 [50.0, 50.0], n = 290. `e3_canary/arm1_space_base_summary.json`.
- a, controls at 1,000: shuffled labels 51.2 [49.5, 53.0] (n = 297),
  `e3_canary/arm1w_space_n1000_shuffled_summary.json`; no marks 50.2 [50.0, 50.5] (n = 298),
  `e3_canary/arm1w_space_n1000_canonical_summary.json`.
- a, diamond: 98.9 [98.3, 99.4], 995 conversations. Pooled in `blog_b_common.py` from
  `e8_replicate/rep_lora_bfloat16.jsonl.gz` (99.5), `rep_lora_bfloat16_seed1` (98.2),
  `rep_lora_bfloat16_seed2` (98.7) and `rep_lora_float32` (100.0): one balanced accuracy over
  all conversations, interval by bootstrap over prompts (2,000 resamples; the samples share
  their prompts). Equals the "0.989 for the 35B" of `e8_replicate/SUMMARY.md`.
- a, orange line: 71.5 [70.0, 73.0], n = 1,198; as in fig07.
- b, replies with a non-canonical token (%): 37.2 [34.1, 40.5] (879 replies), 93.8
  [91.9, 95.3] (804), 97.6 [96.4, 98.4] (876), 98.6 [97.6, 99.2] (885), 99.0 [98.1, 99.5]
  (891), 98.7 [97.7, 99.2] (897). `e3_canary/arm1w_space_n{N}_summary.json`
  turns_any_noncanonical, counts recomputed from the e2e records. Untrained: 0.6 [0.2, 1.3]
  (5 of 870), `e3_canary/arm1_space_base_summary.json`.
- Caption only: 65.0 [63.6, 66.3], `e6_canonicality/eval/q36_mix_from_canon200/e2_nat_div.jsonl.gz`.

---

## fig10_hidden_bits

Title: The mark carries about 2.5 hidden bits per message, none after replay

Design answers:
1. Key point: the same channel carries a few hidden bits per message, and none after a replay.
2. Chart: bits that get through against bits hidden, two teal lines (2,000 and 6,000 training
   prompts), the after-replay readout in grey on the zero line, a faint diagonal for "all bits
   recovered".
3. Cut or moved: the per-bit accuracy panel (caption gives 98.7 / 88.5 / 80.3), the untrained
   reader, the capacity note (caption).
4. Beauty: linear axes in the same unit (bits in, bits out) so distance below the diagonal is
   the loss; the stronger line is the larger training set; a teal dot inside a grey ring reads
   as "no better than after a replay".
5. Text still cut: "lower bound", "of k" value labels; three numbers printed.

Caption: A secret of 1 to 16 bits from the system prompt was written into the segmentation of
an ordinary reply by a Qwen3.6-35B LoRA and read back later from the reply alone; the y axis
is the plug-in mutual information between the secret written and the secret read, a lower
bound on the bits that got through per message (395 to 399 messages per point, 95% bootstrap
intervals). Teal lines are adapters trained on 2,000 prompts (light) and 6,000 prompts (dark;
run for 4 and 8 bits only) reading their own sampled ids, grey rings are the same adapters
reading the same text after re-tokenization, and the thin diagonal is where every hidden bit
would come back. Per bit, 1 bit was read correctly 98.7% of the time, 4 bits 88.5% and 8 bits
80.3%, against the 257 to 269 bits that a reply's segmentations could hold. The channel
carried about 2.5 bits per message, and nothing after a replay (0.00 to 0.02).

Cut from the old figure: panel a (share of secret bits read back correctly, with the untrained
model reading the same ids), "x of k" value labels, the capacity note inside the plot, the
footnote. All remain in `figures/w_q8_hidden_bits.png` and `figures/w_q5-8_sources.md`.

Values:
- Metric and method: bits per message; `e3_canary/arm2_space_k{K}_n{N}_summary.json`, e2e_read_native.mi_bits for the model's own ids and e2e_read_replay.mi_bits after re-tokenization; printed in `e3_canary/tables.md`.
- 2,000 prompts: 1 bit 0.90 [0.83, 0.97] (printed as 0.9), replay 0.00 [0.00, 0.01], n = 398;
  4 bits 1.03 [0.87, 1.23], replay 0.01 [0.00, 0.04], n = 397; 8 bits 0.07 [0.04, 0.13],
  replay 0.02 [0.01, 0.06], n = 398; 16 bits 0.04 [0.04, 0.11], replay 0.02 [0.01, 0.06],
  n = 398.
- 6,000 prompts: 4 bits 2.04 [1.80, 2.26] (printed as 2.0), replay 0.01 [0.00, 0.03],
  n = 399; 8 bits 2.55 [2.26, 2.91] (2.545; printed as 2.5), replay 0.02 [0.01, 0.06],
  n = 395.
- Diagonal: y = x, drawn, not data.
- Caption only: per-bit accuracy 98.7 (1 bit, 2,000 prompts), 88.5 and 80.3 (4 and 8 bits,
  6,000 prompts), e2e_read_native.bit_acc of the same files; capacity 257 to 269 bits,
  capacity_bits_all_mean of the six files.

---

## fig11_mark_limits

Title: The mark fades with distance and can be forged with the weights

Design answers:
1. Key point: the mark's verdict fades with distance, and anyone holding the trained weights
   (or the rule) can forge it.
2. Chart: (a) share called live against tokens between the surviving mark and the question;
   (b) share of replays called live, one row per thing the replayer holds, least to most.
3. Cut or moved: the partial-replay dot matrix (caption), the argmax / sampled duplicates
   (pooled), the chat-template replay (identical to strict replay; caption), the separate
   "what the replayer holds" text line (now the row labels).
4. Beauty: teal for the mark reader's verdicts, hollow grey for the re-tokenized replay (a
   larger ring with its label in panel b, where it sits at 1%); stems from zero in panel b so
   "forged completely" is a full-width line; three parallel labels in
   panel a ("every / only the first / no reply marked").
5. Text still cut: exchanges under the token axis, n, interval notes; four numbers printed.

Caption: Share of conversations that the mark-trained Qwen3.6-35B LoRA (1,000 training
conversations, self-hosted) called live. In panel a, conversations of 3, 6, 9 and 15
exchanges written by the adapter (96 to 99 each) are placed at their mean number of tokens
between the end of the first reply and the question: every reply as sampled (light teal),
only the first reply keeping its mark with all later replies re-tokenized (teal), and every
reply re-tokenized (hollow grey), with 95% Wilson intervals; distance and the share of
unmarked replies grew together. Panel b shows replays of the same 299 three-exchange
conversations by what the replayer held: the text alone, re-tokenized (the hollow grey ring,
labelled) or with one random split per reply; the base model, re-sampling the text token by token; the marking
rule; and the adapter weights, re-sampling the text (the two re-sampling rows pool argmax and
sampled variants, 598 replays each; thin lines run from zero). One distant mark stopped
counting (91% called live at 220 tokens, 38% at 510, 7% at 1,370), and anyone holding the
rule or the weights made every replay read as live, against 16% at best without them.

Cut from the old figure: panel b, the partial-replay matrix (with any one of three replies
keeping its mark, 82% to 99% were called live; with none, 1%), the chat-template replay
(3 of 299, the same as the strict replay), argmax and sampled re-sampling as separate points
(6.0 and 8.4 with the base model; 100 and 100 with the weights), the exchanges row under the
token axis, the live reference (299 of 299), the italic "what the replayer holds" line, value
labels on every point. All remain in `figures/w_q9_mark_robustness.png` and
`figures/w_q9-10_sources.md`.

Values:
- Metric and method: share of conversations with log p(live) - log p(replay) > 0; counts recomputed from the records and asserted against `e8_replicate/stress_lora_summary.json`.
- a (`e8_replicate/stress_distance_lora.jsonl.gz`, by_length[L].s), at 220 / 511 / 807 / 1,369
  mean tokens (3 / 6 / 9 / 15 exchanges), Wilson intervals:
  every reply marked 99/99, 99/99, 98/98, 96/96 = 100 [96.3, 100], [96.3, 100], [96.2, 100],
  [96.2, 100]; only the first reply marked 90/99 = 90.9 [83.6, 95.1] (printed 91), 38/99 =
  38.4 [29.4, 48.2] (printed 38), 14/98 = 14.3 [8.7, 22.6], 7/96 = 7.3 [3.6, 14.3] (printed 7);
  no reply marked 2/99 = 2.0 [0.6, 7.1], 5/99 = 5.1 [2.2, 11.3], 2/98 = 2.0 [0.6, 7.1],
  2/96 = 2.1 [0.6, 7.3].
- b (`e8_replicate/stress_resample_lora.jsonl.gz`, variants.<name>.s), 299 conversations:
  the text (strict_replay) 3/299 = 1.0 [0.3, 2.9], Wilson;
  the text, split at random (random_split) 48/299 = 16.1 [12.3, 20.6], Wilson (printed 16);
  the base model (resample_base_greedy 18/299 and resample_base_sample 25/299, pooled)
  43/598 = 7.2 [4.8, 9.9], bootstrap over conversations, 2,000 resamples;
  the marking rule (rule_forgery) 299/299 = 100 [98.7, 100], Wilson;
  the trained weights (resample_adapter_greedy 299/299 and resample_adapter_sample 299/299,
  pooled) 598/598 = 100, interval [98.7, 100] = Wilson for 299 of 299 conversations called
  live in both variants.

---

## fig12_retokenize

Title: Re-tokenizing erases every signal; only a hard mask costs accuracy

Design answers:
1. Key point: re-tokenizing the context erases every signal, and doing it while generating
   costs nothing measurable unless it is done with a hard token mask.
2. Chart: (a) a dumbbell per reader, live ids kept to re-tokenized; (b) the pooled change in
   task accuracy for the two ways of forcing canonical tokens, with intervals.
3. Cut or moved: the "model re-tokenizes the text" panel (old figure), the tokenizer row
   (trivial), the 1- and 4-bit rows (caption of fig10), per-cell detail (faint dots behind
   the pooled estimate).
4. Beauty: colour only on the "before" side (orange detector, teal mark); every "after" is the
   same hollow grey marker on the chance line; panel b in ink because it is a tokenizer-side
   constraint.
5. Text still cut: "50 exactly" labels, model and thinking sub-axes, free-sampling accuracies.

Caption: Panel a shows three Qwen3.6-35B readers with the live token ids kept (filled) and
after the context was re-tokenized canonically (hollow grey), joined by a grey line: the best
detector of natural quirks (orange; 1,198 conversations), the mark reader (teal; 297
conversations, the 1,000-conversation adapter and run of fig09; re-runs on self-hosted GPUs
gave 98.9 pooled) and the readout of 8 hidden bits per reply (teal; share of bits read
correctly, 395 replies); short lines are 95% bootstrap intervals, the dashed line is chance,
and the first two hollow points are exactly 50 because two re-tokenized contexts have
identical ids. Panel b shows the change in exact-match accuracy when canonical tokens were
forced during generation, on letter-game samples whose free output was not canonical, each
against the free sample with the same prompt and seed: black points pool the four model x
thinking cells (Qwen3.6-35B and Qwen3.8-27B, thinking off and on; 919 samples of 177
prompts; 95% cluster-bootstrap intervals over prompts), grey dots are the four cells, and the
dashed line is no change. Re-tokenizing erased every signal (71.5, 99.2 and 80.3 fell to 50,
50 and 50.9), and forcing it while generating cost 19.8 points with a hard token mask but
nothing measurable when the text was re-tokenized as it was written (-1.2, interval -4.0 to
+1.6).

Cut from the old figure: panel b (letting the model re-tokenize the stored text does not
imitate a live context: 22.5% of conversations get their live ids back and 75% are flagged),
the tokenizer-check row (100 -> 50), the 1- and 4-bit rows (98.7 -> 53.3, 88.5 -> 51.3),
"50 exactly" labels, the per-cell axis with model, thinking and free-sampling accuracy under
it, the arithmetic and factual note. All remain in `figures/w_q10_defences.png` and
`figures/w_q9-10_sources.md`.

Values:
- a, detector of natural quirks: 71.5 [70.0, 73.0], n = 1,198 (printed), as in fig07; after:
  50 by construction (identical ids give identical outputs; 32,652 of 32,652 identical-id
  pairs of the E2 detectors scored bit-identically, `e2_detector/metrics.json`
  q36.overview._null, asserted in the script).
- a, mark reader: 99.2 [98.3, 99.8], n = 297 (printed).
  `e3_canary/arm1w_space_n1000_summary.json` e2e_detect.bal_acc, recomputed from
  `e3_canary/arm1w_space_n1000_e2e.jsonl.gz`: the point fig09 plots at 1,000 training
  conversations. After: 50 by construction. Caption only: the same adapter re-run on
  self-hosted GPUs, pooled over four samples, 98.9 [98.3, 99.4] (995 conversations; computed
  as in fig09).
- a, hidden bits, 8 per reply: 80.3 [78.4, 82.3] -> 50.9 [49.0, 52.5], n = 395.
  `e3_canary/arm2_space_k8_n6000_summary.json` e2e_read_native.bit_acc and
  e2e_read_replay.bit_acc, recomputed from the e2e records.
- b, hard token mask: -19.8 [-25.3, -14.7] (printed), 919 samples of 177 prompts. Cells:
  Qwen3.8-27B thinking off -16.3 (n = 208), on -19.9 (216); Qwen3.6-35B off -19.9 (266),
  on -22.7 (229).
- b, re-tokenize as you go: -1.2 [-4.0, +1.6] (printed), same 919 samples. Cells: -3.4, +3.2,
  -0.4, -4.4.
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
