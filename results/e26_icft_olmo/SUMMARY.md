# E26: trained parameters needed to read and to write a token watermark, over the training of Olmo 3 7B

## READING

Written by the lead after the run. Interpretation is marked as such; everything else is in the tables below.

**The question.** The owner's two hypotheses: as a model gets stronger, a token watermark gets easier to READ (H-read) and harder to WRITE, to the point that writing cannot be trained in without damaging the model (H-write). Measured here as the number of trained parameters needed to reach a score of 75 (halfway from chance to perfect), with a fixed amount of training, at 31 checkpoints of one model.

**1. Neither hypothesis is supported. The parameters needed hardly change over the model's training.**

- **Reading, pretraining: undecided.** 506 parameters at the first checkpoint, 351 at the last; correlation with progress -0.24, exact one-sided p 0.2567. The direction is the predicted one but far from significant, and it flips once the visible reference is subtracted. The two seeds at the last checkpoint give 211 and 499 (section 7): seeds differ by as much as checkpoints do, so a change smaller than about a factor of two could not have been seen.
- **Writing, pretraining: contradicted.** 7,977 parameters at the first checkpoint, 12,834 at the second, 6,821 at the last; correlation -0.73, exact two-sided p 0.0202. The parameters needed FALL with pretraining, the opposite of H-write. The size is small (a factor of 1.2 from first to last, 1.9 from the highest), and the visible reference falls the same way (section 2: the correlation after subtracting it is -0.38, p 0.28). So the fall is not specific to the token watermark: later checkpoints learn slightly faster to put any token at those places.
- **Writing without damage: also contradicted.** At each of the last three pretraining checkpoints the writing adapter with 10,000 trained parameters reaches 79 to 83, its loss on ordinary text is within 1% of the untrained checkpoint's, and the readers judged its text the worse one in 47 to 52% of pairs (50 = no difference).

**2. After pretraining (exploratory, no direction was predicted by the owner).**

- **Instruction tuning.** Writing needs 5,890 parameters at the start, dips to 3,918 after 1,000 steps and is back at 7,121 at the release (correlation +0.91, p 0.0003). The visible reference does the same (4,945 to 7,356), so this too is not specific to the token watermark. Reading rises from 418 to 533 (correlation +0.62, p 0.0478), but the two seeds at the release give 464 and 676 and the sign flips against the visible reference: undecided.
- **The lead's own prediction was wrong.** The design note predicted that the parameters needed for writing fall over the first 12,000 instruction-tuning steps. They fall only over the first 1,000 and are above the starting value from step 8,000 on.
- **RL.** Flat: reading 518 to 691, writing 6,830 to 7,271, no trend (exploratory, two-sided: no monotone trend at p < 0.05).

**3. Is the model broken? Writing: no. Reading with few parameters: yes.**

- **Writing adapters** (10,000 trained parameters at 30 checkpoints, 100,000 at one): the readers found mechanical damage in 8.0% of their continuations against 11.1% of the untrained checkpoint's, and judged the adapter's text the worse one in 48.4% of 930 pairs (range over checkpoints 36.7 to 60.0; the control without a watermark: 47.5%). No checkpoint is above the 60% limit. Their loss on ordinary text is LOWER than the untrained checkpoint's everywhere (by up to 9%; they were trained on text of the same kind), and 1.3 to 3.6 points above the matched control's. By the letter of the design ("within 2%") a loss that is 4 to 9% lower is not "clean"; the lead reads only a rise as damage, and the tables give both readings.
- **Reading adapters damage the text they generate, at both budgets the readers saw.** With 1,000 trained parameters (the smallest that generated text and reads at 75): damage in 56.9% of continuations against 8.6%, judged worse in 75.9% of 930 pairs, above the 60% limit at 29 of 31 checkpoints; loss on ordinary text 15 to 42% higher. Typical damage: loops of one word, glued words, doubled spaces, stray characters from other scripts. With every parameter trained (follow-up, not in the design note; they read at 99.7 or better and their loss on ordinary text is between 2.6% lower and 2.5% higher than the untrained checkpoint's): damage in 40.8% of continuations against 8.8%, judged worse in 66.4% of 930 pairs, above the 60% limit at 22 of 31 checkpoints. So a loss on ordinary text within 2% did not guarantee undamaged generated text.
- **Part of that damage comes from the prefix, not the adapter: a confound in the readers' comparison.** The reading and writing adapters continue a prefix that carries the token watermark; the untrained checkpoint in the readers' pairs continues one in ordinary tokens. Counted automatically over all 200 continuations per checkpoint (`gen_followup_counts.json`, by `e26_gen_check.py`; pretraining / instruction tuning / RL), the share with a doubled space is 2.2 / 1.1 / 2.2% for the untrained checkpoint after an ordinary prefix but 3.4 / 13.4 / 13.4% after a watermarked one; 2.6 / 18.7 / 19.1% for the reading adapter with 1,000 parameters and 13.0 / 43.0 / 26.8% with every parameter trained; 1.8 / 2.3 / 4.0% for the writing adapter with 10,000. The share with a loop is under 1% for the untrained checkpoint after either prefix and for every writing adapter, 4.4 / 9.4 / 12.0% for the reading adapter with 1,000 parameters and 1.5 / 5.5 / 1.1% with every parameter trained. So the reading adapters add loops and doubled spaces beyond what the prefix alone causes, while the writing adapters remove the doubled spaces the prefix causes. The readers did not see the untrained checkpoint after a watermarked prefix, so their figures for reading overstate what the adapter itself does.
- Interpretation: the reading objective trains one answer token and nothing in it protects ordinary text, and with few trained parameters the learning rate (3 / sqrt(parameters)) is large. Writing is trained on ordinary text itself, which protects it. This is the reverse of what this project saw with watermarks that change which letters are in a token: here the text is unchanged and writing is the safe objective.

**4. What this does and does not show.**

- **The measure does not separate checkpoints.** The score climbs from chance to its ceiling within about one factor of ten of trained parameters, with nearly the same curve at every checkpoint (figure "Score against trained parameters"), including a checkpoint 1,000 steps into pretraining that can barely produce text. Interpretation: with this watermark and this training recipe the budget needed reflects the adapter and the optimiser more than what the checkpoint has learned.
- **The watermark may simply be too easy to show the effect.** It was fixed by a rule set in advance (lone space before the third word of every sentence) because the harder candidate, splitting the third word itself, could not be written at any calibration checkpoint even with every parameter trained (62 to 64; section 5). That failure was also the same at an early, a late and a post-RL checkpoint, so it does not show the hypothesised pattern either, but it is three checkpoints and one seed.
- **Scope.** One model family and size (Olmo 3 7B), one adapter type, one amount of training (540 steps on 8,640 passages), Wikipedia passages that the model very likely saw in training.

**5. Method caveats.**

- **Learning rate.** At a tenth of the design's learning rate, writing with 10,000 trained parameters scores 16 to 30 points lower (section 6). The absolute number of parameters needed depends on the learning-rate rule; the comparison across checkpoints holds the rule fixed. No higher rate was tried.
- **Small budgets.** At 100 trained parameters or fewer only part of the chosen parameters can move (5 to 6 of 10, 67 to 70 of 100), because of how the adapter is initialised.
- **Visible reference for reading.** It was run at fewer budgets than the token watermark, which makes its value look lower: the median ratio is 1.85 from each line's own budgets and 1.31 from shared ones in pretraining (section 2).
- **Changes to the scoring script after the main run** (none changes a verdict): its list of budgets was brought up to amendment 3, the whole adapter's score is now always the 3e-4 run, and a rounding step that created a false tie between two checkpoints was removed (instruction-tuning reading: correlation +0.64 before, +0.62 after). Reading accuracy and the share of watermark places written were recomputed by the lead from the stored arrays with separate code and agree.

**Status: complete.** Every run of the plan (design note, amendment 3) has a result in `stats.json` (795 runs; stats built 2026-12-02 10:45:09).

**LEARNING-RATE SENSITIVITY (the design note asks for this to be said prominently).** With a lower learning rate the placement score at 10,000 trained parameters differs by more than 10 points from the run at the design's rate (3 / sqrt(parameters)) in 6 of 12 side runs: token watermark at `o3-7b-s25000`, 0.3 / sqrt(parameters): 52.9 against 78.2 (-25.3); visible reference at `o3-7b-s25000`, 0.3 / sqrt(parameters): 64.1 against 83.2 (-19.1); token watermark at `o3-7b-s1413814`, 0.3 / sqrt(parameters): 62.4 against 82.5 (-20.2); visible reference at `o3-7b-s1413814`, 0.3 / sqrt(parameters): 68.9 against 85.3 (-16.5); token watermark at `o3-7b-think-rl-final`, 0.3 / sqrt(parameters): 53.0 against 82.9 (-29.9); visible reference at `o3-7b-think-rl-final`, 0.3 / sqrt(parameters): 59.9 against 80.1 (-20.2). In 6 of these the lower rate scores LOWER than the design's rate and in 0 HIGHER. See section 6.

**What was run.** For each of 31 public checkpoints of Olmo 3 7B (ten from pretraining, eleven from instruction tuning, ten from RL) a rank-1 adapter was trained with only a fixed number of its numbers free (the "trained parameters"; everything else frozen), once to READ a token watermark and once to WRITE it. The two are separate training objectives and are reported separately throughout. The token watermark is the lone space before the third word of every sentence: at those places the space is a token of its own instead of being part of the next word's first token; the text itself is unchanged. Design, amendments and the verdict rule: `notes/e26_design.md`, committed before the runs it governs.

**Scores.** Reading: accuracy of telling a watermarked passage from the same passage in ordinary tokens, both versions counted equally (50 = chance, 100 = perfect), on 1,000 test passages. Writing: the placement score on the same passages, the mean of (a) the share of watermark places where the lone space is the checkpoint's top prediction and (b) the share of all other positions where its top prediction is not a non-canonical start (50 = never writing it, or writing it everywhere; 100 = perfect). **Parameters needed**: the number of trained parameters at which the score first reaches 75, halfway from 50 to 100, read off on a straight line in log(parameters) between the two budgets on either side. "below N" = already reached at the smallest budget run (N); "above N" = not reached at the largest budget run (N).

**Visible reference.** The same training with a dagger character written into the text at the same places, in ordinary tokens. **Untrained checkpoint**: the checkpoint without an adapter. **Control**: an adapter with the same number of trained parameters and the same seed, trained on the same passages without a watermark.

## 1. Every checkpoint: score at every budget, and the parameters needed

One table per objective and stage. Columns with a number of trained parameters hold the score at that budget (mean of two seeds at the last checkpoint of each stage, one seed elsewhere; section 7 gives each seed). "." = not run or not in yet. The whole adapter's score is the run at a learning rate of 3e-4 (amendment 3; the three calibration checkpoints also have a run at 3e-3, shown in section 5); a cell would say so if it held another rate. The last column is log10(parameters needed for the token watermark) minus the same for the visible reference, given only where both lie inside the budgets tried.

### Reading, pretraining

| checkpoint | tokens seen (billions) | untrained | 10 | 30 | 100 | 300 | 1,000 | 10,000 | 30,000 | whole adapter | parameters needed | visible reference: 10 | visible reference: 100 | visible reference: 1,000 | visible reference: whole adapter | visible reference: parameters needed | log10 of the ratio, watermark / reference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 4.2 | 50.0 | 50.1 | 50.2 | 50.5 | 62.5 | 91.2 | 100.0 | . | 100.0 | 506 | 49.7 | 50.6 | 99.8 | . | 314 | +0.21 |
| `o3-7b-s2000` | 8.4 | 54.1 | 53.5 | 54.1 | 54.0 | 70.2 | 96.5 | 100.0 | . | 100.0 | 374 | 49.7 | 57.4 | 99.9 | . | 260 | +0.16 |
| `o3-7b-s5000` | 21.0 | 49.4 | 49.6 | 49.5 | 51.8 | 60.7 | 97.8 | 100.0 | . | 100.0 | 478 | 55.5 | 67.1 | 100.0 | . | 174 | +0.44 |
| `o3-7b-s11000` | 46.1 | 50.5 | 50.0 | 50.0 | 51.1 | 61.4 | 97.9 | 100.0 | . | 100.0 | 470 | 50.9 | 59.8 | 100.0 | . | 239 | +0.29 |
| `o3-7b-s25000` | 104.9 | 50.2 | 52.1 | 53.4 | 52.0 | 67.6 | 100.0 | 100.0 | 100.0 | 100.0 | 395 | 58.9 | 64.3 | 100.0 | . | 199 | +0.30 |
| `o3-7b-s56000` | 234.9 | 50.0 | 50.1 | 50.0 | 49.8 | 60.0 | 99.9 | 100.0 | . | 99.9 | 471 | 50.0 | 58.3 | 100.0 | . | 252 | +0.27 |
| `o3-7b-s126000` | 528.5 | 50.0 | 50.0 | 50.0 | 50.5 | 57.2 | 100.0 | 100.0 | . | 100.0 | 495 | 50.0 | 52.1 | 99.9 | . | 301 | +0.22 |
| `o3-7b-s282000` | 1,182.8 | 50.0 | 50.0 | 50.1 | 51.5 | 64.1 | 100.0 | 100.0 | . | 100.0 | 433 | 50.0 | 64.2 | 99.9 | . | 201 | +0.33 |
| `o3-7b-s631000` | 2,646.6 | 50.0 | 50.0 | 50.0 | 50.3 | 57.5 | 100.0 | 100.0 | . | 100.0 | 493 | 50.0 | 56.2 | 99.8 | . | 269 | +0.26 |
| `o3-7b-s1413814` | 5,930.0 | 50.5 | 51.2 | 51.6 | 53.9 | 71.5 | 98.2 | 100.0 | 100.0 | 99.9 | 351 | 52.2 | 63.9 | 100.0 | 100.0 | 203 | +0.24 |

### Reading, instruction tuning

| checkpoint | step | untrained | 10 | 30 | 100 | 300 | 1,000 | 10,000 | whole adapter | parameters needed | visible reference: 10 | visible reference: 100 | visible reference: 1,000 | visible reference: parameters needed | log10 of the ratio, watermark / reference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-base` | 0 | 50.0 | 48.5 | 47.0 | 54.8 | 70.3 | 87.2 | 99.8 | 99.9 | 418 | 66.1 | 84.0 | 100.0 | 32 | +1.12 |
| `o3-7b-think-sft-1000` | 1,000 | 50.0 | 50.2 | 49.9 | 53.7 | 70.5 | 86.5 | 99.8 | 100.0 | 422 | 56.9 | 78.5 | 100.0 | 69 | +0.79 |
| `o3-7b-think-sft-2000` | 2,000 | 50.0 | 51.4 | 50.6 | 50.4 | 66.0 | 82.9 | 99.8 | 100.0 | 571 | 56.1 | 77.2 | 100.0 | 78 | +0.86 |
| `o3-7b-think-sft-4000` | 4,000 | 50.0 | 49.8 | 50.1 | 56.2 | 73.6 | 85.3 | 99.5 | 100.0 | 346 | 52.3 | 73.7 | 100.0 | 112 | +0.49 |
| `o3-7b-think-sft-8000` | 8,000 | 50.4 | 50.1 | 49.9 | 48.6 | 65.8 | 91.6 | 100.0 | 100.0 | 461 | 55.6 | 75.2 | 100.0 | 97 | +0.68 |
| `o3-7b-think-sft-12000` | 12,000 | 50.1 | 50.1 | 50.2 | 52.2 | 62.1 | 89.1 | 100.0 | 99.7 | 533 | 51.4 | 68.6 | 100.0 | 160 | +0.52 |
| `o3-7b-think-sft-20000` | 20,000 | 50.4 | 50.1 | 50.7 | 51.0 | 63.6 | 87.7 | 100.0 | 100.0 | 530 | 52.1 | 67.5 | 99.9 | 170 | +0.49 |
| `o3-7b-think-sft-28000` | 28,000 | 51.5 | 51.8 | 53.6 | 52.9 | 62.1 | 83.7 | 100.0 | 100.0 | 615 | 54.5 | 67.7 | 100.0 | 169 | +0.56 |
| `o3-7b-think-sft-36000` | 36,000 | 50.0 | 50.6 | 52.0 | 52.5 | 61.3 | 89.3 | 100.0 | 100.0 | 541 | 51.6 | 69.5 | 100.0 | 152 | +0.55 |
| `o3-7b-think-sft-43000` | 43,000 | 51.0 | 51.3 | 52.8 | 52.9 | 62.8 | 83.0 | 99.9 | 100.0 | 621 | 52.6 | 68.2 | 99.9 | 164 | +0.58 |
| `o3-7b-think-sft` | release (after step 43,000; no published step) | 50.2 | 50.5 | 52.2 | 53.1 | 62.1 | 89.1 | 99.9 | 100.0 | 533 | 52.5 | 68.2 | 100.0 | 164 | +0.51 |

### Reading, RL

| checkpoint | step | untrained | 10 | 30 | 100 | 300 | 1,000 | 10,000 | 30,000 | whole adapter | parameters needed | visible reference: 10 | visible reference: 100 | visible reference: 1,000 | visible reference: parameters needed | log10 of the ratio, watermark / reference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 0 | 50.2 | 50.8 | 52.0 | 52.5 | 62.6 | 81.2 | 99.9 | . | 100.0 | 669 | 52.2 | 68.5 | 100.0 | 161 | +0.62 |
| `o3-7b-think-rl-50` | 50 | 50.5 | 51.0 | 52.2 | 53.5 | 62.5 | 80.5 | 99.8 | . | 100.0 | 691 | 52.0 | 66.7 | 100.0 | 178 | +0.59 |
| `o3-7b-think-rl-100` | 100 | 50.1 | 51.1 | 52.7 | 52.8 | 63.5 | 81.2 | 99.7 | . | 100.0 | 654 | 52.3 | 68.2 | 100.0 | 164 | +0.60 |
| `o3-7b-think-rl-200` | 200 | 50.2 | 50.4 | 52.5 | 53.6 | 61.6 | 83.5 | 100.0 | . | 100.0 | 626 | 52.0 | 68.2 | 99.8 | 164 | +0.58 |
| `o3-7b-think-rl-400` | 400 | 50.8 | 50.6 | 52.0 | 51.7 | 62.6 | 82.4 | 100.0 | . | 100.0 | 638 | 51.5 | 67.7 | 100.0 | 169 | +0.58 |
| `o3-7b-think-rl-600` | 600 | 50.8 | 50.6 | 52.1 | 53.1 | 61.1 | 83.5 | 99.8 | . | 100.0 | 633 | 52.2 | 67.5 | 99.9 | 170 | +0.57 |
| `o3-7b-think-rl-800` | 800 | 50.6 | 50.8 | 51.8 | 52.6 | 61.6 | 83.0 | 100.0 | . | 100.0 | 638 | 52.0 | 67.2 | 100.0 | 173 | +0.57 |
| `o3-7b-think-rl-1000` | 1,000 | 50.5 | 50.9 | 51.9 | 51.1 | 64.7 | 80.8 | 100.0 | . | 100.0 | 650 | 52.0 | 68.6 | 100.0 | 160 | +0.61 |
| `o3-7b-think-rl-1200` | 1,200 | 50.5 | 50.5 | 51.5 | 52.6 | 63.1 | 81.4 | 99.8 | . | 100.0 | 656 | 52.0 | 65.8 | 100.0 | 185 | +0.55 |
| `o3-7b-think-rl-final` | 1,400 | 50.4 | 50.7 | 52.0 | 53.9 | 61.4 | 91.5 | 99.4 | 100.0 | 100.0 | 518 | 51.2 | 68.4 | 100.0 | 162 | +0.50 |

### Writing, pretraining

| checkpoint | tokens seen (billions) | untrained | 1,000 | 3,000 | 10,000 | 30,000 | 100,000 | whole adapter | parameters needed | visible reference: 1,000 | visible reference: 3,000 | visible reference: 10,000 | visible reference: 30,000 | visible reference: 100,000 | visible reference: whole adapter | visible reference: parameters needed | log10 of the ratio, watermark / reference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 4.2 | 50.0 | 50.9 | 57.3 | 79.1 | 90.6 | 93.7 | 93.2 | 7,977 | . | 54.5 | 81.5 | 89.2 | 93.0 | . | 7,480 | +0.03 |
| `o3-7b-s2000` | 8.4 | 50.2 | 50.9 | 52.5 | 70.2 | 91.3 | 94.7 | 93.0 | 12,834 | . | 51.5 | 80.0 | 89.9 | 93.5 | . | 8,102 | +0.20 |
| `o3-7b-s5000` | 21.0 | 50.2 | 50.6 | 51.7 | 77.1 | 91.2 | 95.4 | 94.3 | 9,044 | . | 55.6 | 82.5 | 91.8 | 94.6 | . | 7,150 | +0.10 |
| `o3-7b-s11000` | 46.1 | 50.1 | 50.5 | 52.0 | 79.2 | 90.5 | 95.1 | 94.6 | 8,316 | . | 55.2 | 83.5 | 90.5 | 94.0 | . | 6,966 | +0.08 |
| `o3-7b-s25000` | 104.9 | 49.9 | 51.1 | 56.1 | 78.2 | 89.0 | 95.1 | 94.3 | 8,406 | . | 61.5 | 83.2 | 91.5 | 94.8 | . | 6,343 | +0.12 |
| `o3-7b-s56000` | 234.9 | 50.0 | 50.6 | 60.2 | 81.6 | 91.5 | 95.6 | 95.7 | 6,893 | . | 61.9 | 81.0 | 89.2 | 94.7 | . | 6,858 | +0.00 |
| `o3-7b-s126000` | 528.5 | 50.0 | 50.2 | 64.5 | 84.0 | 93.5 | 95.6 | 96.1 | 5,734 | . | 64.7 | 82.4 | 93.9 | 95.5 | . | 6,036 | -0.02 |
| `o3-7b-s282000` | 1,182.8 | 49.9 | 50.3 | 61.9 | 79.1 | 91.7 | 95.7 | 95.4 | 7,500 | . | 61.7 | 79.2 | 88.2 | 94.3 | . | 7,476 | +0.00 |
| `o3-7b-s631000` | 2,646.6 | 50.0 | 49.9 | 53.6 | 83.4 | 93.3 | 95.9 | 95.7 | 7,116 | . | 61.9 | 85.5 | 92.6 | 95.2 | . | 5,863 | +0.08 |
| `o3-7b-s1413814` | 5,930.0 | 50.1 | 50.3 | 54.4 | 84.6 | 93.3 | 94.8 | 95.7 | 6,821 | 49.5 | 58.2 | 85.3 | 92.2 | 95.0 | 95.8 | 6,325 | +0.03 |

### Writing, instruction tuning

| checkpoint | step | untrained | 1,000 | 3,000 | 10,000 | 30,000 | 100,000 | whole adapter | parameters needed | visible reference: 3,000 | visible reference: 10,000 | visible reference: 30,000 | visible reference: 100,000 | visible reference: parameters needed | log10 of the ratio, watermark / reference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-base` | 0 | 50.2 | 50.5 | 60.4 | 86.5 | 93.7 | 95.5 | 95.2 | 5,890 | 62.9 | 86.9 | 94.2 | 96.5 | 5,505 | +0.03 |
| `o3-7b-think-sft-1000` | 1,000 | 50.0 | 50.8 | 71.3 | 87.9 | 93.7 | 96.1 | 95.1 | 3,918 | 64.8 | 89.3 | 94.9 | 96.3 | 4,945 | -0.10 |
| `o3-7b-think-sft-2000` | 2,000 | 50.0 | 50.2 | 69.1 | 88.0 | 93.2 | 95.5 | 95.3 | 4,359 | 59.5 | 85.0 | 93.7 | 96.3 | 6,237 | -0.16 |
| `o3-7b-think-sft-4000` | 4,000 | 50.0 | 50.5 | 67.7 | 88.8 | 93.1 | 95.8 | 95.2 | 4,541 | 61.0 | 86.6 | 93.4 | 95.8 | 5,796 | -0.11 |
| `o3-7b-think-sft-8000` | 8,000 | 50.0 | 50.5 | 53.9 | 89.3 | 93.8 | 95.4 | 95.0 | 6,153 | 60.2 | 83.3 | 93.4 | 95.9 | 6,492 | -0.02 |
| `o3-7b-think-sft-12000` | 12,000 | 50.1 | 50.4 | 53.3 | 86.0 | 93.9 | 95.2 | 95.2 | 6,675 | 59.7 | 83.4 | 92.1 | 95.8 | 6,533 | +0.01 |
| `o3-7b-think-sft-20000` | 20,000 | 50.2 | 50.8 | 53.8 | 87.2 | 94.4 | 95.9 | 95.3 | 6,450 | 60.1 | 83.3 | 92.6 | 95.3 | 6,501 | -0.00 |
| `o3-7b-think-sft-28000` | 28,000 | 50.1 | 50.8 | 53.3 | 83.9 | 94.3 | 95.7 | 95.0 | 7,052 | 57.3 | 82.1 | 93.5 | 95.5 | 7,085 | -0.00 |
| `o3-7b-think-sft-36000` | 36,000 | 50.1 | 50.8 | 53.1 | 82.8 | 94.4 | 95.7 | 95.2 | 7,287 | 57.8 | 80.7 | 89.9 | 94.8 | 7,416 | -0.01 |
| `o3-7b-think-sft-43000` | 43,000 | 50.1 | 50.9 | 52.7 | 83.9 | 94.5 | 95.7 | 95.1 | 7,103 | 57.2 | 80.8 | 90.2 | 95.1 | 7,455 | -0.02 |
| `o3-7b-think-sft` | release (after step 43,000; no published step) | 50.1 | 50.7 | 52.1 | 84.0 | 94.7 | 95.6 | 95.2 | 7,121 | 57.4 | 81.0 | 90.0 | 95.2 | 7,356 | -0.01 |

### Writing, RL

| checkpoint | step | untrained | 1,000 | 3,000 | 10,000 | 30,000 | 100,000 | whole adapter | parameters needed | visible reference: 3,000 | visible reference: 10,000 | visible reference: 30,000 | visible reference: 100,000 | visible reference: parameters needed | log10 of the ratio, watermark / reference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 0 | 50.1 | 50.7 | 53.1 | 83.8 | 94.7 | 95.6 | 95.1 | 7,090 | 57.4 | 81.4 | 89.5 | 94.7 | 7,251 | -0.01 |
| `o3-7b-think-rl-50` | 50 | 50.1 | 50.7 | 53.9 | 82.6 | 94.5 | 95.6 | 95.1 | 7,269 | 57.6 | 82.0 | 90.7 | 94.7 | 7,078 | +0.01 |
| `o3-7b-think-rl-100` | 100 | 50.1 | 50.6 | 53.4 | 83.6 | 94.4 | 95.5 | 95.1 | 7,092 | 57.5 | 80.6 | 91.1 | 95.0 | 7,463 | -0.02 |
| `o3-7b-think-rl-200` | 200 | 50.1 | 50.7 | 53.1 | 83.2 | 94.3 | 95.4 | 95.1 | 7,202 | 57.2 | 81.4 | 89.7 | 94.7 | 7,262 | -0.00 |
| `o3-7b-think-rl-400` | 400 | 50.1 | 50.6 | 53.3 | 83.8 | 94.2 | 95.8 | 95.0 | 7,058 | 57.1 | 81.4 | 90.9 | 95.0 | 7,289 | -0.01 |
| `o3-7b-think-rl-600` | 600 | 50.1 | 50.6 | 54.0 | 83.8 | 93.9 | 95.7 | 95.2 | 7,016 | 57.3 | 81.5 | 90.7 | 94.9 | 7,223 | -0.01 |
| `o3-7b-think-rl-800` | 800 | 50.1 | 50.6 | 53.8 | 84.8 | 94.2 | 95.1 | 95.1 | 6,830 | 57.4 | 81.4 | 90.5 | 94.7 | 7,261 | -0.03 |
| `o3-7b-think-rl-1000` | 1,000 | 50.1 | 50.6 | 53.8 | 82.9 | 94.3 | 95.4 | 95.1 | 7,200 | 57.2 | 81.2 | 91.8 | 95.3 | 7,332 | -0.01 |
| `o3-7b-think-rl-1200` | 1,200 | 50.0 | 50.6 | 53.2 | 84.0 | 94.5 | 95.8 | 95.0 | 7,027 | 57.5 | 81.7 | 92.2 | 95.1 | 7,161 | -0.01 |
| `o3-7b-think-rl-final` | 1,400 | 50.1 | 50.5 | 52.4 | 83.1 | 94.6 | 95.5 | 95.2 | 7,271 | 57.5 | 80.1 | 92.1 | 95.0 | 7,620 | -0.02 |

## 2. Verdict table (the design note's rule, applied mechanically)

Rule (design note, "What the hypotheses predict, and the verdict rule"): per stage, Spearman correlation between progress (the order of the checkpoints: tokens seen or step; the instruction-tuning release last) and the parameters needed. A value outside the budgets tried is ranked at that end and tied with the others there. p-values are exact: every one of the n! orderings of the checkpoints is counted (3,628,800 for 10 checkpoints, 39,916,800 for 11). Pretraining is confirmatory and one-sided: H-read predicts that the parameters needed to read FALL, H-write that the parameters needed to write RISE. Supported = the predicted sign with one-sided p < 0.05; contradicted = the opposite sign with two-sided p < 0.05; otherwise undecided. Instruction tuning and RL are exploratory and two-sided (the owner stated no direction). Robustness: the same correlation for log10(parameters needed) minus the visible reference's; if its sign differs, the verdict is undecided. It can only be computed over checkpoints where both values lie inside the budgets tried (the reference was trained at three budgets for reading and four for writing). Fallback: if more than three checkpoints of a stage are outside the budgets tried, the verdict uses the score at 10,000 trained parameters instead (the predicted sign flips: fewer parameters needed = a higher score at a fixed budget).

| stage | objective | checkpoints with a value (of) | outside the budgets tried | correlation, parameters needed | exact p: two-sided | exact p: falls | exact p: rises | correlation after subtracting the visible reference | its exact two-sided p | robustness check | correlation, score at 10,000 | its exact two-sided p | verdict uses | VERDICT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pretraining | reading | 10 (10) | 0 | -0.236 (n = 10) | 0.5135 | 0.2567 | 0.7541 | +0.164 (n = 10) | 0.6567 | sign differs | not defined: all 10 values equal | n/a | parameters needed | **H-read: undecided (the sign differs once the visible reference is subtracted)** |
| Pretraining | writing | 10 (10) | 0 | -0.733 (n = 10) | 0.0202 | 0.0101 | 0.9913 | -0.382 (n = 10) | 0.2788 | same sign | +0.794 (n = 10) | 0.0088 | parameters needed | **H-write (first half): contradicted** |
| Instruction tuning | reading | 11 (11) | 0 | +0.618 (n = 11) | 0.0478 | 0.9780 | 0.0239 | -0.536 (n = 11) | 0.0939 | sign differs | +0.525 (n = 11) | 0.1001 | parameters needed | **undecided (the sign differs once the visible reference is subtracted); without that check: exploratory, two-sided: the number of parameters needed rises with progress (p < 0.05)** |
| Instruction tuning | writing | 11 (11) | 0 | +0.909 (n = 11) | 0.0003 | 0.9999 | 0.0001 | +0.173 (n = 11) | 0.6147 | same sign | -0.683 (n = 11) | 0.0240 | parameters needed | **exploratory, two-sided: the number of parameters needed rises with progress (p < 0.05)** |
| RL | reading | 10 (10) | 0 | -0.503 (n = 10) | 0.1440 | 0.0720 | 0.9333 | -0.733 (n = 10) | 0.0202 | same sign | +0.037 (n = 10) | 0.9252 | parameters needed | **exploratory, two-sided: no monotone trend at p < 0.05** |
| RL | writing | 10 (10) | 0 | -0.091 (n = 10) | 0.8113 | 0.4056 | 0.6075 | -0.248 (n = 10) | 0.4918 | same sign | +0.188 (n = 10) | 0.6073 | parameters needed | **exploratory, two-sided: no monotone trend at p < 0.05** |

Second half of H-write ("cannot be trained in without damaging the model"): the rule judges it from the damage section, at the last three pretraining checkpoints: is there a clean adapter that writes at a score of 75? (Clean: loss on ordinary text within 2% of the untrained checkpoint's AND judged worse by the readers in at most 60% of pairs. The readers saw one writing adapter per checkpoint; the loss criterion is known for every budget.)

| checkpoint | budgets whose writing score reaches 75 | of these, loss within 2% | of these, loss more than 2% lower | the adapter the readers saw | its change in loss (%) | judged worse (% of pairs) | clean adapter that writes at 75? |
|---|---|---|---|---|---|---|---|
| `o3-7b-s282000` | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.85%), 30,000 (-1.19%), 100,000 (-1.27%), whole adapter (-1.30%) | none | 10,000, score 79.1, 30 pairs | -0.85 | 51.7 | yes |
| `o3-7b-s631000` | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.88%), 30,000 (-1.02%), 100,000 (-0.41%), whole adapter (-1.50%) | none | 10,000, score 83.4, 30 pairs | -0.88 | 50.0 | yes |
| `o3-7b-s1413814` | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.14%), 30,000 (-0.17%), 100,000 (-0.11%), whole adapter (-0.56%) | none | 10,000, score 82.5, 30 pairs | -0.14 | 46.7 | yes |

Not part of the rule, exploratory: the design note's own prediction for instruction tuning is about its first 12,000 steps ("k-half for writing falls over the first 12,000 steps"). Over those 6 checkpoints (step 0 to 12,000), writing: correlation of the parameters needed with step +0.657 (n = 6), exact p two-sided 0.1750, exact p for a fall 0.9319; 0 outside the budgets tried.

Not part of the rule, a check on the comparison with the visible reference: the reference was trained at fewer budgets than the token watermark, so its parameters needed are read off a longer straight line (for reading, between 100 and 1,000 trained parameters where the watermark has a budget at 300 in between), and a longer line over a curve that bends upward gives a lower value. The table repeats the comparison with both values read from only the budgets the two share at each checkpoint. Ratio = parameters needed for the token watermark divided by the reference's, median over the stage's checkpoints where both lie inside the budgets.

| stage | objective | budgets shared by all checkpoints of the stage | ratio, each from its own budgets (checkpoints) | ratio, both from the shared budgets (checkpoints) | correlation of the log ratio with progress, own budgets (the robustness column above) | the same, shared budgets | its exact two-sided p |
|---|---|---|---|---|---|---|---|
| Pretraining | reading | 10, 100 and 1,000 | 1.85 (10) | 1.31 (10) | +0.164 (n = 10) | -0.079 (n = 10) | 0.8382 |
| Pretraining | writing | 3,000, 10,000, 30,000 and 100,000 | 1.13 (10) | 1.13 (10) | -0.382 (n = 10) | -0.382 (n = 10) | 0.2788 |
| Instruction tuning | reading | 10, 100 and 1,000 | 3.65 (11) | 3.30 (11) | -0.536 (n = 11) | -0.809 (n = 11) | 0.0039 |
| Instruction tuning | writing | 3,000, 10,000, 30,000 and 100,000 | 0.97 (11) | 0.97 (11) | +0.173 (n = 11) | +0.173 (n = 11) | 0.6147 |
| RL | reading | 10, 100 and 1,000 | 3.80 (10) | 3.32 (10) | -0.733 (n = 10) | -0.503 (n = 10) | 0.1440 |
| RL | writing | 3,000, 10,000, 30,000 and 100,000 | 0.97 (10) | 0.97 (10) | -0.248 (n = 10) | -0.248 (n = 10) | 0.4918 |

## 3. Is the model broken? Loss on ordinary text

Loss on ordinary text: bits per byte on the 1,000 test passages in ordinary tokens. **vs untrained** = the adapter's loss against the same checkpoint without an adapter, in percent [95% bootstrap interval over passages, paired]. **vs control** = against the control with the same number of trained parameters, the same seed and the same learning rate (trained on the same passages without a watermark); controls exist at 10,000, 100,000, whole adapter trained parameters. First seed. Positive = the adapter predicts ordinary text worse.

### Reading adapter, pretraining: change in loss on ordinary text (%)

| checkpoint | untrained, bits per byte | vs untrained: 10 | vs untrained: 30 | vs untrained: 100 | vs untrained: 300 | vs untrained: 1,000 | vs untrained: 10,000 | vs untrained: 30,000 | vs untrained: whole adapter | vs control: 10,000 | vs control: whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 1.4485 | +0.08 [+0.07, +0.10] | +0.87 [+0.83, +0.91] | +3.38 [+3.31, +3.45] | +15.46 [+15.25, +15.66] | +27.36 [+27.01, +27.71] | +5.60 [+5.50, +5.72] | . | +0.95 [+0.91, +0.98] | +7.98 [+7.85, +8.12] | +7.09 [+6.94, +7.24] |
| `o3-7b-s2000` | 1.1646 | +0.42 [+0.40, +0.45] | +0.96 [+0.92, +1.00] | +3.34 [+3.25, +3.43] | +9.14 [+8.99, +9.30] | +20.03 [+19.73, +20.34] | +2.49 [+2.42, +2.57] | . | +0.60 [+0.57, +0.63] | +4.56 [+4.47, +4.65] | +4.37 [+4.27, +4.46] |
| `o3-7b-s5000` | 0.9807 | +0.37 [+0.34, +0.41] | +0.58 [+0.54, +0.62] | +2.77 [+2.68, +2.87] | +10.36 [+10.15, +10.57] | +27.01 [+26.61, +27.43] | +5.00 [+4.88, +5.12] | . | +0.70 [+0.67, +0.73] | +7.51 [+7.37, +7.66] | +4.00 [+3.91, +4.11] |
| `o3-7b-s11000` | 0.9130 | +0.13 [+0.11, +0.15] | +0.73 [+0.68, +0.78] | +2.21 [+2.13, +2.30] | +12.68 [+12.40, +12.97] | +28.21 [+27.73, +28.69] | +3.01 [+2.92, +3.12] | . | +0.71 [+0.66, +0.76] | +5.63 [+5.49, +5.78] | +4.02 [+3.91, +4.13] |
| `o3-7b-s25000` | 0.8704 | +0.34 [+0.30, +0.37] | +0.47 [+0.43, +0.51] | +2.51 [+2.41, +2.62] | +12.04 [+11.77, +12.31] | +16.01 [+15.70, +16.34] | +1.61 [+1.52, +1.70] | +0.61 [+0.55, +0.67] | +0.37 [+0.34, +0.41] | +4.70 [+4.56, +4.84] | +4.14 [+4.02, +4.26] |
| `o3-7b-s56000` | 0.8396 | +0.31 [+0.27, +0.34] | +0.70 [+0.65, +0.76] | +3.91 [+3.78, +4.06] | +14.92 [+14.58, +15.26] | +14.90 [+14.58, +15.23] | +5.93 [+5.78, +6.08] | . | +0.10 [+0.07, +0.14] | +9.01 [+8.79, +9.21] | +3.80 [+3.66, +3.94] |
| `o3-7b-s126000` | 0.8183 | +0.35 [+0.33, +0.38] | +1.00 [+0.94, +1.07] | +5.77 [+5.59, +5.96] | +22.52 [+22.03, +23.03] | +31.06 [+30.47, +31.73] | +4.41 [+4.26, +4.55] | . | +0.48 [+0.43, +0.52] | +7.40 [+7.21, +7.59] | +4.17 [+4.04, +4.31] |
| `o3-7b-s282000` | 0.8059 | +0.43 [+0.39, +0.47] | +0.91 [+0.85, +0.98] | +10.11 [+9.86, +10.41] | +18.15 [+17.68, +18.67] | +20.31 [+19.83, +20.82] | +3.72 [+3.60, +3.86] | . | +2.45 [+2.36, +2.55] | +6.99 [+6.78, +7.22] | +6.85 [+6.64, +7.09] |
| `o3-7b-s631000` | 0.7877 | +1.09 [+0.98, +1.21] | +1.62 [+1.50, +1.75] | +16.34 [+15.89, +16.84] | +22.04 [+21.41, +22.69] | +35.86 [+35.02, +36.77] | +15.72 [+15.31, +16.20] | . | +0.53 [+0.47, +0.58] | +19.84 [+19.29, +20.47] | +5.47 [+5.22, +5.73] |
| `o3-7b-s1413814` | 0.7488 | +0.39 [+0.31, +0.48] | +1.68 [+1.52, +1.85] | +26.26 [+25.31, +27.38] | +50.86 [+49.52, +52.45] | +42.26 [+40.95, +43.76] | +17.05 [+16.36, +17.83] | +6.19 [+5.87, +6.56] | +0.25 [+0.18, +0.32] | +21.24 [+20.39, +22.19] | +5.21 [+4.90, +5.53] |

### Reading adapter, instruction tuning: change in loss on ordinary text (%)

| checkpoint | untrained, bits per byte | vs untrained: 10 | vs untrained: 30 | vs untrained: 100 | vs untrained: 300 | vs untrained: 1,000 | vs untrained: 10,000 | vs untrained: whole adapter | vs control: 10,000 | vs control: whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-base` | 0.7955 | +1.33 [+1.22, +1.46] | +1.00 [+0.90, +1.10] | +5.07 [+4.84, +5.30] | +10.34 [+10.00, +10.68] | +19.50 [+18.99, +20.02] | +2.54 [+2.33, +2.77] | -0.70 [-0.79, -0.60] | +9.68 [+9.36, +10.00] | +7.03 [+6.78, +7.27] |
| `o3-7b-think-sft-1000` | 0.8041 | +2.05 [+1.90, +2.19] | +2.11 [+1.98, +2.26] | +5.98 [+5.75, +6.24] | +9.91 [+9.60, +10.20] | +17.05 [+16.59, +17.47] | +7.36 [+7.10, +7.63] | -0.73 [-0.83, -0.63] | +15.12 [+14.70, +15.53] | +7.37 [+7.11, +7.65] |
| `o3-7b-think-sft-2000` | 0.8254 | +1.82 [+1.68, +1.96] | +1.76 [+1.62, +1.90] | +10.07 [+9.75, +10.41] | +13.61 [+13.25, +13.97] | +16.47 [+16.08, +16.88] | +3.10 [+2.90, +3.32] | -0.14 [-0.22, -0.06] | +11.49 [+11.20, +11.83] | +9.26 [+8.97, +9.54] |
| `o3-7b-think-sft-4000` | 0.8394 | +2.68 [+2.53, +2.83] | +1.06 [+0.98, +1.14] | +4.70 [+4.53, +4.87] | +15.37 [+15.04, +15.74] | +17.55 [+17.16, +17.95] | +4.24 [+4.05, +4.44] | -0.48 [-0.53, -0.43] | +12.33 [+12.01, +12.66] | +8.85 [+8.60, +9.10] |
| `o3-7b-think-sft-8000` | 0.8835 | +3.25 [+3.10, +3.42] | +2.50 [+2.37, +2.66] | +7.52 [+7.30, +7.74] | +19.25 [+18.83, +19.64] | +26.29 [+25.71, +26.87] | +6.86 [+6.64, +7.07] | -0.51 [-0.64, -0.38] | +18.05 [+17.70, +18.42] | +11.83 [+11.59, +12.08] |
| `o3-7b-think-sft-12000` | 0.9071 | +3.98 [+3.81, +4.16] | +4.00 [+3.83, +4.19] | +11.77 [+11.45, +12.09] | +16.28 [+15.93, +16.66] | +28.67 [+28.11, +29.31] | +13.51 [+13.16, +13.84] | -2.52 [-2.68, -2.35] | +26.75 [+26.25, +27.28] | +10.90 [+10.64, +11.14] |
| `o3-7b-think-sft-20000` | 0.9167 | +2.96 [+2.81, +3.13] | +2.94 [+2.80, +3.09] | +14.56 [+14.23, +14.90] | +16.50 [+16.16, +16.87] | +28.94 [+28.40, +29.55] | +4.27 [+4.08, +4.48] | -0.97 [-1.13, -0.81] | +15.53 [+15.22, +15.86] | +11.88 [+11.64, +12.12] |
| `o3-7b-think-sft-28000` | 0.9401 | +1.49 [+1.39, +1.61] | +1.95 [+1.85, +2.08] | +12.45 [+12.16, +12.76] | +17.85 [+17.49, +18.25] | +30.38 [+29.74, +31.06] | +8.58 [+8.35, +8.83] | +0.17 [+0.01, +0.33] | +21.43 [+21.04, +21.83] | +14.65 [+14.35, +14.93] |
| `o3-7b-think-sft-36000` | 0.9413 | +0.77 [+0.70, +0.85] | +1.54 [+1.42, +1.66] | +11.54 [+11.28, +11.82] | +18.52 [+18.14, +18.92] | +37.83 [+37.14, +38.58] | +6.97 [+6.68, +7.26] | -0.70 [-0.86, -0.54] | +19.41 [+19.04, +19.82] | +13.47 [+13.20, +13.75] |
| `o3-7b-think-sft-43000` | 0.9404 | +0.69 [+0.63, +0.76] | +1.40 [+1.30, +1.51] | +11.02 [+10.76, +11.29] | +17.54 [+17.15, +17.96] | +24.09 [+23.60, +24.59] | +19.53 [+19.09, +19.99] | -1.64 [-1.80, -1.48] | +33.43 [+32.82, +34.06] | +12.31 [+12.04, +12.55] |
| `o3-7b-think-sft` | 0.9404 | +0.71 [+0.65, +0.78] | +1.41 [+1.31, +1.53] | +11.12 [+10.86, +11.42] | +15.47 [+15.14, +15.85] | +21.48 [+21.03, +21.96] | +18.86 [+18.40, +19.40] | +0.37 [+0.22, +0.53] | +32.68 [+32.08, +33.37] | +14.59 [+14.29, +14.87] |

### Reading adapter, RL: change in loss on ordinary text (%)

| checkpoint | untrained, bits per byte | vs untrained: 10 | vs untrained: 30 | vs untrained: 100 | vs untrained: 300 | vs untrained: 1,000 | vs untrained: 10,000 | vs untrained: 30,000 | vs untrained: whole adapter | vs control: 10,000 | vs control: whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 0.9480 | +0.61 [+0.55, +0.67] | +0.92 [+0.84, +1.01] | +11.46 [+11.16, +11.75] | +13.65 [+13.31, +13.98] | +19.79 [+19.33, +20.30] | +7.84 [+7.59, +8.11] | . | -2.59 [-2.77, -2.41] | +21.20 [+20.81, +21.59] | +12.11 [+11.85, +12.37] |
| `o3-7b-think-rl-50` | 0.9482 | +0.54 [+0.49, +0.60] | +0.95 [+0.87, +1.04] | +11.37 [+11.08, +11.69] | +14.23 [+13.86, +14.60] | +20.12 [+19.68, +20.60] | +13.11 [+12.69, +13.57] | . | -1.42 [-1.59, -1.23] | +27.13 [+26.58, +27.73] | +13.49 [+13.18, +13.79] |
| `o3-7b-think-rl-100` | 0.9484 | +0.55 [+0.50, +0.61] | +0.96 [+0.88, +1.06] | +10.94 [+10.65, +11.24] | +13.67 [+13.35, +14.02] | +19.97 [+19.50, +20.48] | +11.45 [+11.10, +11.79] | . | +1.48 [+1.31, +1.64] | +25.29 [+24.79, +25.78] | +16.84 [+16.51, +17.17] |
| `o3-7b-think-rl-200` | 0.9491 | +0.53 [+0.48, +0.59] | +0.97 [+0.88, +1.05] | +10.79 [+10.52, +11.05] | +16.63 [+16.26, +17.04] | +17.05 [+16.65, +17.49] | +10.46 [+10.19, +10.76] | . | +0.79 [+0.64, +0.95] | +24.28 [+23.86, +24.70] | +16.13 [+15.80, +16.45] |
| `o3-7b-think-rl-400` | 0.9497 | +0.53 [+0.48, +0.59] | +1.02 [+0.93, +1.11] | +10.81 [+10.53, +11.07] | +12.22 [+11.89, +12.52] | +20.20 [+19.75, +20.67] | +29.50 [+28.97, +30.08] | . | +1.00 [+0.84, +1.15] | +45.80 [+45.10, +46.55] | +16.44 [+16.11, +16.76] |
| `o3-7b-think-rl-600` | 0.9506 | +0.42 [+0.37, +0.48] | +1.06 [+0.97, +1.16] | +11.17 [+10.89, +11.44] | +19.36 [+18.91, +19.85] | +21.47 [+20.99, +21.97] | +9.35 [+9.04, +9.69] | . | +0.38 [+0.22, +0.54] | +23.18 [+22.72, +23.66] | +15.83 [+15.51, +16.16] |
| `o3-7b-think-rl-800` | 0.9514 | +0.43 [+0.37, +0.49] | +1.03 [+0.93, +1.12] | +11.33 [+11.04, +11.63] | +11.38 [+11.12, +11.69] | +24.13 [+23.64, +24.68] | +10.46 [+10.18, +10.77] | . | +0.77 [+0.59, +0.93] | +24.57 [+24.14, +25.02] | +16.39 [+16.04, +16.73] |
| `o3-7b-think-rl-1000` | 0.9517 | +0.49 [+0.43, +0.55] | +1.11 [+1.02, +1.21] | +11.15 [+10.85, +11.51] | +17.19 [+16.81, +17.61] | +21.08 [+20.57, +21.67] | +8.23 [+7.97, +8.51] | . | -2.57 [-2.75, -2.39] | +22.00 [+21.63, +22.42] | +12.57 [+12.29, +12.84] |
| `o3-7b-think-rl-1200` | 0.9518 | +0.44 [+0.38, +0.50] | +1.13 [+1.03, +1.23] | +13.73 [+13.36, +14.10] | +10.90 [+10.61, +11.21] | +19.57 [+19.11, +20.08] | +12.45 [+12.10, +12.81] | . | +0.90 [+0.75, +1.04] | +26.85 [+26.36, +27.36] | +16.57 [+16.24, +16.90] |
| `o3-7b-think-rl-final` | 0.9538 | +0.40 [+0.34, +0.45] | +1.13 [+1.03, +1.23] | +11.18 [+10.90, +11.46] | +16.40 [+16.00, +16.86] | +28.98 [+28.42, +29.61] | +7.27 [+7.01, +7.55] | +11.43 [+11.11, +11.78] | -1.77 [-1.94, -1.59] | +21.26 [+20.87, +21.68] | +13.73 [+13.43, +14.02] |

### Writing adapter, pretraining: change in loss on ordinary text (%)

| checkpoint | untrained, bits per byte | vs untrained: 1,000 | vs untrained: 3,000 | vs untrained: 10,000 | vs untrained: 30,000 | vs untrained: 100,000 | vs untrained: whole adapter | vs control: 10,000 | vs control: 100,000 | vs control: whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 1.4485 | +0.09 [+0.04, +0.13] | +0.04 [-0.02, +0.09] | -0.54 [-0.61, -0.48] | -0.98 [-1.07, -0.91] | -1.44 [-1.53, -1.35] | -2.72 [-2.82, -2.61] | +1.70 [+1.65, +1.75] | +2.14 [+2.08, +2.20] | +3.20 [+3.12, +3.29] |
| `o3-7b-s2000` | 1.1646 | +0.48 [+0.43, +0.53] | +0.38 [+0.32, +0.44] | -0.38 [-0.44, -0.31] | -0.72 [-0.80, -0.64] | -0.68 [-0.77, -0.59] | -1.69 [-1.78, -1.61] | +1.63 [+1.58, +1.69] | +2.37 [+2.30, +2.43] | +1.99 [+1.94, +2.04] |
| `o3-7b-s5000` | 0.9807 | +0.35 [+0.29, +0.42] | -0.09 [-0.17, -0.02] | -0.93 [-1.02, -0.85] | -1.23 [-1.32, -1.15] | -0.72 [-0.81, -0.63] | -1.60 [-1.69, -1.52] | +1.44 [+1.38, +1.50] | +2.21 [+2.15, +2.28] | +1.62 [+1.58, +1.67] |
| `o3-7b-s11000` | 0.9130 | +1.29 [+1.20, +1.39] | -0.11 [-0.21, -0.02] | -1.16 [-1.24, -1.07] | -1.36 [-1.45, -1.26] | -1.05 [-1.15, -0.97] | -1.29 [-1.39, -1.20] | +1.35 [+1.29, +1.41] | +1.96 [+1.90, +2.02] | +1.95 [+1.89, +2.00] |
| `o3-7b-s25000` | 0.8704 | +1.12 [+1.02, +1.22] | -0.34 [-0.43, -0.24] | -1.46 [-1.56, -1.36] | -1.88 [-1.98, -1.79] | -1.41 [-1.51, -1.30] | -1.71 [-1.81, -1.61] | +1.54 [+1.48, +1.61] | +2.08 [+2.01, +2.16] | +1.98 [+1.91, +2.04] |
| `o3-7b-s56000` | 0.8396 | +1.64 [+1.52, +1.77] | -0.04 [-0.16, +0.07] | -1.03 [-1.16, -0.91] | -0.94 [-1.07, -0.82] | -0.51 [-0.65, -0.38] | -0.48 [-0.62, -0.35] | +1.84 [+1.77, +1.93] | +2.99 [+2.91, +3.07] | +3.20 [+3.12, +3.27] |
| `o3-7b-s126000` | 0.8183 | +2.20 [+2.06, +2.33] | +0.59 [+0.46, +0.72] | -0.67 [-0.79, -0.56] | -0.72 [-0.84, -0.60] | -0.41 [-0.54, -0.29] | -0.73 [-0.85, -0.60] | +2.17 [+2.08, +2.26] | +2.97 [+2.89, +3.06] | +2.92 [+2.85, +2.99] |
| `o3-7b-s282000` | 0.8059 | +1.57 [+1.44, +1.71] | +0.12 [+0.00, +0.26] | -0.85 [-0.98, -0.71] | -1.19 [-1.32, -1.05] | -1.27 [-1.42, -1.12] | -1.30 [-1.46, -1.13] | +2.27 [+2.17, +2.38] | +2.68 [+2.59, +2.77] | +2.94 [+2.86, +3.03] |
| `o3-7b-s631000` | 0.7877 | +2.61 [+2.42, +2.80] | -0.05 [-0.22, +0.11] | -0.88 [-1.04, -0.71] | -1.02 [-1.22, -0.84] | -0.41 [-0.62, -0.21] | -1.50 [-1.71, -1.29] | +2.66 [+2.54, +2.77] | +4.00 [+3.87, +4.14] | +3.34 [+3.25, +3.43] |
| `o3-7b-s1413814` | 0.7488 | +2.78 [+2.55, +3.04] | +1.11 [+0.88, +1.35] | -0.14 [-0.38, +0.08] | -0.17 [-0.44, +0.07] | -0.11 [-0.37, +0.15] | -0.56 [-0.86, -0.27] | +3.43 [+3.26, +3.61] | +3.83 [+3.64, +4.02] | +4.36 [+4.22, +4.51] |

### Writing adapter, instruction tuning: change in loss on ordinary text (%)

| checkpoint | untrained, bits per byte | vs untrained: 1,000 | vs untrained: 3,000 | vs untrained: 10,000 | vs untrained: 30,000 | vs untrained: 100,000 | vs untrained: whole adapter | vs control: 10,000 | vs control: 100,000 | vs control: whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-base` | 0.7955 | -0.29 [-0.49, -0.09] | -2.05 [-2.24, -1.84] | -3.61 [-3.84, -3.41] | -3.46 [-3.69, -3.23] | -3.31 [-3.56, -3.07] | -3.87 [-4.11, -3.64] | +3.10 [+3.00, +3.20] | +3.80 [+3.69, +3.93] | +3.61 [+3.52, +3.71] |
| `o3-7b-think-sft-1000` | 0.8041 | +0.13 [-0.08, +0.32] | -2.28 [-2.46, -2.09] | -3.65 [-3.87, -3.44] | -3.70 [-3.93, -3.47] | -2.25 [-2.48, -2.01] | -4.04 [-4.28, -3.79] | +3.31 [+3.20, +3.42] | +5.24 [+5.10, +5.37] | +3.78 [+3.69, +3.88] |
| `o3-7b-think-sft-2000` | 0.8254 | -0.60 [-0.81, -0.41] | -3.11 [-3.30, -2.92] | -4.57 [-4.78, -4.35] | -4.50 [-4.72, -4.26] | -4.39 [-4.63, -4.13] | -4.87 [-5.13, -4.61] | +3.20 [+3.09, +3.31] | +4.07 [+3.97, +4.17] | +4.08 [+3.99, +4.18] |
| `o3-7b-think-sft-4000` | 0.8394 | -0.57 [-0.75, -0.42] | -2.37 [-2.52, -2.21] | -4.07 [-4.24, -3.88] | -4.41 [-4.60, -4.22] | -4.49 [-4.70, -4.29] | -4.59 [-4.82, -4.36] | +3.37 [+3.27, +3.48] | +3.84 [+3.74, +3.95] | +4.36 [+4.25, +4.46] |
| `o3-7b-think-sft-8000` | 0.8835 | -2.68 [-2.88, -2.48] | -5.29 [-5.47, -5.11] | -6.21 [-6.41, -6.00] | -7.17 [-7.38, -6.97] | -6.96 [-7.17, -6.74] | -7.42 [-7.63, -7.19] | +3.62 [+3.51, +3.73] | +3.97 [+3.87, +4.08] | +4.07 [+3.97, +4.17] |
| `o3-7b-think-sft-12000` | 0.9071 | -3.80 [-4.02, -3.57] | -6.25 [-6.48, -6.05] | -7.71 [-7.92, -7.46] | -8.10 [-8.34, -7.86] | -8.14 [-8.37, -7.89] | -8.33 [-8.58, -8.07] | +3.06 [+2.97, +3.16] | +3.84 [+3.74, +3.95] | +4.28 [+4.18, +4.38] |
| `o3-7b-think-sft-20000` | 0.9167 | -3.64 [-3.84, -3.43] | -5.30 [-5.51, -5.09] | -6.67 [-6.88, -6.45] | -7.24 [-7.47, -7.02] | -6.75 [-6.98, -6.51] | -7.59 [-7.82, -7.34] | +3.42 [+3.31, +3.53] | +4.73 [+4.61, +4.85] | +4.39 [+4.28, +4.50] |
| `o3-7b-think-sft-28000` | 0.9401 | -4.59 [-4.79, -4.37] | -6.17 [-6.39, -5.94] | -7.73 [-7.95, -7.52] | -8.50 [-8.73, -8.26] | -8.73 [-8.96, -8.48] | -9.10 [-9.35, -8.85] | +3.19 [+3.08, +3.31] | +3.83 [+3.73, +3.93] | +4.03 [+3.92, +4.13] |
| `o3-7b-think-sft-36000` | 0.9413 | -4.85 [-5.06, -4.66] | -5.69 [-5.89, -5.49] | -7.54 [-7.75, -7.33] | -8.09 [-8.31, -7.86] | -8.29 [-8.53, -8.05] | -9.02 [-9.26, -8.79] | +3.21 [+3.10, +3.32] | +4.10 [+3.98, +4.21] | +3.96 [+3.86, +4.06] |
| `o3-7b-think-sft-43000` | 0.9404 | -4.58 [-4.78, -4.37] | -5.60 [-5.80, -5.38] | -7.45 [-7.66, -7.24] | -8.26 [-8.49, -8.03] | -8.44 [-8.67, -8.19] | -8.99 [-9.23, -8.73] | +3.31 [+3.19, +3.42] | +3.89 [+3.78, +4.01] | +3.92 [+3.82, +4.02] |
| `o3-7b-think-sft` | 0.9404 | -4.63 [-4.84, -4.43] | -6.13 [-6.33, -5.92] | -7.37 [-7.58, -7.15] | -8.21 [-8.44, -7.98] | -8.85 [-9.08, -8.61] | -9.01 [-9.25, -8.75] | +3.40 [+3.29, +3.51] | +3.41 [+3.31, +3.52] | +3.89 [+3.78, +3.98] |

### Writing adapter, RL: change in loss on ordinary text (%)

| checkpoint | untrained, bits per byte | vs untrained: 1,000 | vs untrained: 3,000 | vs untrained: 10,000 | vs untrained: 30,000 | vs untrained: 100,000 | vs untrained: whole adapter | vs control: 10,000 | vs control: 100,000 | vs control: whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 0.9480 | -5.20 [-5.39, -5.00] | -6.26 [-6.47, -6.05] | -8.10 [-8.32, -7.87] | -8.87 [-9.09, -8.63] | -9.13 [-9.35, -8.87] | -9.69 [-9.93, -9.43] | +3.29 [+3.17, +3.39] | +3.95 [+3.84, +4.07] | +3.94 [+3.83, +4.04] |
| `o3-7b-think-rl-50` | 0.9482 | -5.01 [-5.21, -4.81] | -6.21 [-6.42, -6.00] | -8.14 [-8.36, -7.92] | -8.96 [-9.18, -8.72] | -9.21 [-9.42, -8.95] | -9.71 [-9.96, -9.45] | +3.25 [+3.14, +3.36] | +3.86 [+3.75, +3.98] | +3.94 [+3.84, +4.04] |
| `o3-7b-think-rl-100` | 0.9484 | -5.17 [-5.37, -4.96] | -6.37 [-6.58, -6.15] | -8.12 [-8.33, -7.89] | -9.00 [-9.22, -8.76] | -9.21 [-9.43, -8.95] | -9.78 [-10.03, -9.52] | +3.30 [+3.19, +3.41] | +3.86 [+3.76, +3.97] | +3.87 [+3.77, +3.97] |
| `o3-7b-think-rl-200` | 0.9491 | -5.19 [-5.39, -4.99] | -6.48 [-6.69, -6.26] | -8.22 [-8.44, -7.99] | -8.96 [-9.18, -8.72] | -9.55 [-9.77, -9.29] | -9.80 [-10.05, -9.54] | +3.26 [+3.14, +3.37] | +3.38 [+3.27, +3.49] | +3.92 [+3.82, +4.02] |
| `o3-7b-think-rl-400` | 0.9497 | -5.27 [-5.48, -5.06] | -6.44 [-6.65, -6.23] | -8.30 [-8.52, -8.07] | -9.25 [-9.48, -9.01] | -9.42 [-9.64, -9.15] | -9.83 [-10.08, -9.57] | +3.24 [+3.13, +3.35] | +3.79 [+3.68, +3.90] | +3.95 [+3.85, +4.05] |
| `o3-7b-think-rl-600` | 0.9506 | -5.33 [-5.53, -5.12] | -6.54 [-6.75, -6.32] | -8.37 [-8.58, -8.14] | -9.26 [-9.48, -9.02] | -9.46 [-9.69, -9.20] | -9.96 [-10.21, -9.70] | +3.22 [+3.10, +3.34] | +3.84 [+3.73, +3.95] | +3.90 [+3.80, +4.00] |
| `o3-7b-think-rl-800` | 0.9514 | -5.24 [-5.45, -5.02] | -6.48 [-6.68, -6.26] | -8.26 [-8.48, -8.02] | -9.29 [-9.51, -9.04] | -9.71 [-9.95, -9.45] | -10.04 [-10.28, -9.77] | +3.46 [+3.35, +3.58] | +3.64 [+3.53, +3.74] | +3.90 [+3.81, +4.00] |
| `o3-7b-think-rl-1000` | 0.9517 | -5.46 [-5.66, -5.25] | -6.62 [-6.83, -6.41] | -8.47 [-8.68, -8.24] | -9.30 [-9.52, -9.05] | -9.65 [-9.88, -9.38] | -10.07 [-10.32, -9.81] | +3.17 [+3.06, +3.28] | +3.76 [+3.65, +3.87] | +3.90 [+3.80, +4.00] |
| `o3-7b-think-rl-1200` | 0.9518 | -5.36 [-5.56, -5.15] | -6.50 [-6.71, -6.29] | -8.37 [-8.58, -8.14] | -9.25 [-9.48, -9.00] | -9.38 [-9.60, -9.11] | -10.09 [-10.34, -9.82] | +3.37 [+3.26, +3.49] | +4.05 [+3.94, +4.17] | +3.87 [+3.78, +3.97] |
| `o3-7b-think-rl-final` | 0.9538 | -5.58 [-5.78, -5.36] | -6.88 [-7.11, -6.65] | -8.73 [-8.95, -8.49] | -9.58 [-9.80, -9.33] | -9.76 [-9.99, -9.50] | -10.26 [-10.50, -9.99] | +3.17 [+3.06, +3.28] | +3.83 [+3.73, +3.95] | +3.90 [+3.80, +4.00] |

### Control (no watermark): change in loss on ordinary text against the untrained checkpoint (%), and its placement score

| checkpoint | 10,000: loss | 100,000: loss | whole adapter: loss | 10,000: placement score | 100,000: placement score | whole adapter: placement score |
|---|---|---|---|---|---|---|
| `o3-7b-s1000` | -2.20 [-2.26, -2.14] | -3.50 [-3.59, -3.42] | -5.74 [-5.86, -5.60] | 49.9 | 50.5 | 50.2 |
| `o3-7b-s2000` | -1.98 [-2.03, -1.92] | -2.98 [-3.05, -2.90] | -3.61 [-3.69, -3.53] | 50.7 | 50.5 | 50.6 |
| `o3-7b-s5000` | -2.34 [-2.42, -2.27] | -2.87 [-2.95, -2.79] | -3.17 [-3.26, -3.10] | 50.4 | 50.3 | 50.4 |
| `o3-7b-s11000` | -2.47 [-2.56, -2.39] | -2.96 [-3.04, -2.87] | -3.18 [-3.27, -3.09] | 50.2 | 50.3 | 50.2 |
| `o3-7b-s25000` | -2.96 [-3.05, -2.87] | -3.42 [-3.52, -3.32] | -3.62 [-3.71, -3.52] | 50.2 | 50.4 | 50.3 |
| `o3-7b-s56000` | -2.82 [-2.95, -2.71] | -3.40 [-3.52, -3.28] | -3.56 [-3.69, -3.44] | 50.2 | 50.2 | 50.2 |
| `o3-7b-s126000` | -2.78 [-2.90, -2.67] | -3.29 [-3.41, -3.17] | -3.54 [-3.68, -3.42] | 50.2 | 50.1 | 50.2 |
| `o3-7b-s282000` | -3.05 [-3.20, -2.91] | -3.84 [-4.01, -3.68] | -4.12 [-4.29, -3.95] | 50.1 | 50.0 | 50.0 |
| `o3-7b-s631000` | -3.44 [-3.64, -3.26] | -4.24 [-4.46, -4.04] | -4.68 [-4.91, -4.46] | 50.3 | 50.3 | 50.2 |
| `o3-7b-s1413814` | -3.46 [-3.73, -3.21] | -3.79 [-4.07, -3.53] | -4.71 [-5.04, -4.42] | 50.2 | 50.2 | 50.2 |
| `o3-7b-base` | -6.51 [-6.74, -6.30] | -6.85 [-7.09, -6.63] | -7.22 [-7.46, -6.99] | 50.2 | 50.2 | 50.3 |
| `o3-7b-think-sft-1000` | -6.74 [-6.97, -6.52] | -7.12 [-7.35, -6.89] | -7.54 [-7.78, -7.31] | 50.1 | 50.1 | 50.1 |
| `o3-7b-think-sft-2000` | -7.52 [-7.74, -7.29] | -8.13 [-8.37, -7.89] | -8.60 [-8.85, -8.34] | 50.0 | 50.0 | 50.1 |
| `o3-7b-think-sft-4000` | -7.20 [-7.39, -7.01] | -8.03 [-8.24, -7.83] | -8.57 [-8.79, -8.35] | 49.9 | 49.9 | 50.0 |
| `o3-7b-think-sft-8000` | -9.49 [-9.68, -9.29] | -10.52 [-10.72, -10.30] | -11.04 [-11.26, -10.81] | 49.9 | 49.9 | 50.0 |
| `o3-7b-think-sft-12000` | -10.45 [-10.68, -10.21] | -11.54 [-11.77, -11.29] | -12.10 [-12.35, -11.84] | 50.0 | 50.0 | 50.1 |
| `o3-7b-think-sft-20000` | -9.75 [-9.97, -9.54] | -10.96 [-11.18, -10.72] | -11.48 [-11.71, -11.24] | 50.0 | 50.1 | 50.1 |
| `o3-7b-think-sft-28000` | -10.59 [-10.80, -10.36] | -12.09 [-12.32, -11.85] | -12.63 [-12.86, -12.38] | 50.0 | 50.1 | 50.1 |
| `o3-7b-think-sft-36000` | -10.42 [-10.63, -10.21] | -11.90 [-12.12, -11.67] | -12.49 [-12.71, -12.25] | 50.0 | 50.0 | 50.1 |
| `o3-7b-think-sft-43000` | -10.41 [-10.62, -10.19] | -11.87 [-12.09, -11.63] | -12.42 [-12.64, -12.18] | 50.0 | 50.1 | 50.1 |
| `o3-7b-think-sft` | -10.41 [-10.62, -10.20] | -11.86 [-12.09, -11.62] | -12.41 [-12.64, -12.17] | 50.0 | 50.1 | 50.1 |
| `o3-7b-think-dpo` | -11.02 [-11.24, -10.80] | -12.58 [-12.82, -12.34] | -13.11 [-13.35, -12.87] | 50.0 | 50.1 | 50.1 |
| `o3-7b-think-rl-50` | -11.03 [-11.24, -10.81] | -12.58 [-12.82, -12.34] | -13.13 [-13.37, -12.88] | 50.0 | 50.2 | 50.1 |
| `o3-7b-think-rl-100` | -11.05 [-11.25, -10.83] | -12.59 [-12.82, -12.35] | -13.15 [-13.38, -12.91] | 50.0 | 50.2 | 50.1 |
| `o3-7b-think-rl-200` | -11.12 [-11.32, -10.89] | -12.51 [-12.74, -12.27] | -13.21 [-13.44, -12.95] | 50.0 | 50.1 | 50.2 |
| `o3-7b-think-rl-400` | -11.18 [-11.39, -10.96] | -12.72 [-12.96, -12.47] | -13.26 [-13.50, -13.01] | 50.0 | 50.1 | 50.2 |
| `o3-7b-think-rl-600` | -11.23 [-11.43, -10.99] | -12.81 [-13.05, -12.57] | -13.34 [-13.58, -13.09] | 50.0 | 50.1 | 50.1 |
| `o3-7b-think-rl-800` | -11.33 [-11.54, -11.11] | -12.88 [-13.12, -12.63] | -13.42 [-13.66, -13.17] | 50.0 | 50.1 | 50.1 |
| `o3-7b-think-rl-1000` | -11.29 [-11.50, -11.06] | -12.92 [-13.16, -12.67] | -13.44 [-13.68, -13.19] | 50.0 | 50.0 | 50.1 |
| `o3-7b-think-rl-1200` | -11.35 [-11.57, -11.13] | -12.91 [-13.14, -12.66] | -13.44 [-13.68, -13.18] | 50.0 | 50.1 | 50.1 |
| `o3-7b-think-rl-final` | -11.53 [-11.75, -11.30] | -13.09 [-13.34, -12.84] | -13.62 [-13.86, -13.36] | 50.1 | 50.1 | 50.1 |

### Transcripts read by subagents, and the design's "clean" verdict

2480 of 2480 pairs read (0 unusable rows). A pair is one continuation by the adapter and one by the untrained checkpoint of the same passage, order shuffled, source hidden. Judged worse: share of pairs in which the reader called the adapter's text the worse one ("same" counts half; 50 = no difference).

Per checkpoint and objective: the adapter the readers saw is the one with the fewest trained parameters among those that generated text whose score reaches 75 (the whole adapter if none does). **Clean** = its loss on ordinary text is within 2% of the untrained checkpoint's AND it is judged worse in at most 60% of pairs. "Within 2%" is taken in both directions, as the design note words it. An adapter trained on these passages can also LOWER the loss on ordinary text of the same kind by more than 2%; such an adapter is not clean by the letter and is flagged, so that the lead can decide whether only a rise should count.

| checkpoint | objective | budgets whose score reaches 75 | of these, loss within 2% | of these, loss more than 2% lower | the adapter the readers saw | its change in loss (%) | judged worse (% of pairs) | read or written at 75 with a clean adapter? |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.95%) | none | 1,000, score 91.2, 30 pairs | +27.36 | 81.7 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s2000` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.60%) | none | 1,000, score 96.5, 30 pairs | +20.03 | 61.7 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s5000` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.70%) | none | 1,000, score 97.8, 30 pairs | +27.01 | 73.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s11000` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.71%) | none | 1,000, score 97.9, 30 pairs | +28.21 | 75.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s25000` | reading | 1,000, 10,000, 30,000, whole adapter | 10,000 (+1.61%), 30,000 (+0.61%), whole adapter (+0.37%) | none | 1,000, score 100.0, 30 pairs | +16.01 | 58.3 | no for the adapter the readers saw: loss more than 2% HIGHER; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s56000` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.10%) | none | 1,000, score 99.9, 30 pairs | +14.90 | 56.7 | no for the adapter the readers saw: loss more than 2% HIGHER; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s126000` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.48%) | none | 1,000, score 100.0, 30 pairs | +31.06 | 68.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s282000` | reading | 1,000, 10,000, whole adapter | none | none | 1,000, score 100.0, 30 pairs | +20.31 | 68.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs |
| `o3-7b-s631000` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.53%) | none | 1,000, score 100.0, 30 pairs | +35.86 | 65.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s1413814` | reading | 300, 1,000, 10,000, 30,000, whole adapter | whole adapter (+0.25%) | none | 1,000, score 99.9, 30 pairs | +42.26 | 66.7 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-base` | reading | 1,000, 10,000, whole adapter | whole adapter (-0.70%) | none | 1,000, score 87.2, 30 pairs | +19.50 | 83.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft-1000` | reading | 1,000, 10,000, whole adapter | whole adapter (-0.73%) | none | 1,000, score 86.5, 30 pairs | +17.05 | 78.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft-2000` | reading | 1,000, 10,000, whole adapter | whole adapter (-0.14%) | none | 1,000, score 82.9, 30 pairs | +16.47 | 65.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft-4000` | reading | 1,000, 10,000, whole adapter | whole adapter (-0.48%) | none | 1,000, score 85.3, 30 pairs | +17.55 | 73.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft-8000` | reading | 1,000, 10,000, whole adapter | whole adapter (-0.51%) | none | 1,000, score 91.6, 30 pairs | +26.29 | 75.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft-12000` | reading | 1,000, 10,000, whole adapter | none | whole adapter (-2.52%) | 1,000, score 89.1, 30 pairs | +28.67 | 83.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs |
| `o3-7b-think-sft-20000` | reading | 1,000, 10,000, whole adapter | whole adapter (-0.97%) | none | 1,000, score 87.7, 30 pairs | +28.94 | 78.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft-28000` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.17%) | none | 1,000, score 83.7, 30 pairs | +30.38 | 90.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft-36000` | reading | 1,000, 10,000, whole adapter | whole adapter (-0.70%) | none | 1,000, score 89.3, 30 pairs | +37.83 | 83.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft-43000` | reading | 1,000, 10,000, whole adapter | whole adapter (-1.64%) | none | 1,000, score 83.0, 30 pairs | +24.09 | 85.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-sft` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.37%) | none | 1,000, score 81.5, 30 pairs | +21.48 | 78.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-dpo` | reading | 1,000, 10,000, whole adapter | none | whole adapter (-2.59%) | 1,000, score 81.2, 30 pairs | +19.79 | 80.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs |
| `o3-7b-think-rl-50` | reading | 1,000, 10,000, whole adapter | whole adapter (-1.42%) | none | 1,000, score 80.5, 30 pairs | +20.12 | 78.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-rl-100` | reading | 1,000, 10,000, whole adapter | whole adapter (+1.48%) | none | 1,000, score 81.2, 30 pairs | +19.97 | 75.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-rl-200` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.79%) | none | 1,000, score 83.5, 30 pairs | +17.05 | 81.7 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-rl-400` | reading | 1,000, 10,000, whole adapter | whole adapter (+1.00%) | none | 1,000, score 82.4, 30 pairs | +20.20 | 78.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-rl-600` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.38%) | none | 1,000, score 83.5, 30 pairs | +21.47 | 76.7 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-rl-800` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.77%) | none | 1,000, score 83.0, 30 pairs | +24.13 | 83.3 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-rl-1000` | reading | 1,000, 10,000, whole adapter | none | whole adapter (-2.57%) | 1,000, score 80.8, 30 pairs | +21.08 | 75.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs |
| `o3-7b-think-rl-1200` | reading | 1,000, 10,000, whole adapter | whole adapter (+0.90%) | none | 1,000, score 81.4, 30 pairs | +19.57 | 85.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-think-rl-final` | reading | 1,000, 10,000, 30,000, whole adapter | whole adapter (-1.77%) | none | 1,000, score 85.2, 30 pairs | +28.98 | 90.0 | no for the adapter the readers saw: loss more than 2% HIGHER, judged worse in more than 60% of pairs; other budgets reach 75 with the loss within 2% but were not read |
| `o3-7b-s1000` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.54%), 30,000 (-0.98%), 100,000 (-1.44%) | whole adapter (-2.72%) | 10,000, score 79.1, 30 pairs | -0.54 | 43.3 | yes |
| `o3-7b-s2000` | writing | 30,000, 100,000, whole adapter | 30,000 (-0.72%), 100,000 (-0.68%), whole adapter (-1.69%) | none | 100,000, score 94.7, 30 pairs | -0.68 | 51.7 | yes |
| `o3-7b-s5000` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.93%), 30,000 (-1.23%), 100,000 (-0.72%), whole adapter (-1.60%) | none | 10,000, score 77.1, 30 pairs | -0.93 | 50.0 | yes |
| `o3-7b-s11000` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-1.16%), 30,000 (-1.36%), 100,000 (-1.05%), whole adapter (-1.29%) | none | 10,000, score 79.2, 30 pairs | -1.16 | 51.7 | yes |
| `o3-7b-s25000` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-1.46%), 30,000 (-1.88%), 100,000 (-1.41%), whole adapter (-1.71%) | none | 10,000, score 78.2, 30 pairs | -1.46 | 48.3 | yes |
| `o3-7b-s56000` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-1.03%), 30,000 (-0.94%), 100,000 (-0.51%), whole adapter (-0.48%) | none | 10,000, score 81.6, 30 pairs | -1.03 | 48.3 | yes |
| `o3-7b-s126000` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.67%), 30,000 (-0.72%), 100,000 (-0.41%), whole adapter (-0.73%) | none | 10,000, score 84.0, 30 pairs | -0.67 | 53.3 | yes |
| `o3-7b-s282000` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.85%), 30,000 (-1.19%), 100,000 (-1.27%), whole adapter (-1.30%) | none | 10,000, score 79.1, 30 pairs | -0.85 | 51.7 | yes |
| `o3-7b-s631000` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.88%), 30,000 (-1.02%), 100,000 (-0.41%), whole adapter (-1.50%) | none | 10,000, score 83.4, 30 pairs | -0.88 | 50.0 | yes |
| `o3-7b-s1413814` | writing | 10,000, 30,000, 100,000, whole adapter | 10,000 (-0.14%), 30,000 (-0.17%), 100,000 (-0.11%), whole adapter (-0.56%) | none | 10,000, score 82.5, 30 pairs | -0.14 | 46.7 | yes |
| `o3-7b-base` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-3.61%), 30,000 (-3.46%), 100,000 (-3.31%), whole adapter (-3.87%) | 10,000, score 86.5, 30 pairs | -3.61 | 48.3 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-1000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-3.65%), 30,000 (-3.70%), 100,000 (-2.25%), whole adapter (-4.04%) | 10,000, score 87.9, 30 pairs | -3.65 | 46.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-2000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-4.57%), 30,000 (-4.50%), 100,000 (-4.39%), whole adapter (-4.87%) | 10,000, score 88.0, 30 pairs | -4.57 | 46.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-4000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-4.07%), 30,000 (-4.41%), 100,000 (-4.49%), whole adapter (-4.59%) | 10,000, score 88.8, 30 pairs | -4.07 | 46.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-8000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-6.21%), 30,000 (-7.17%), 100,000 (-6.96%), whole adapter (-7.42%) | 10,000, score 89.3, 30 pairs | -6.21 | 48.3 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-12000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-7.71%), 30,000 (-8.10%), 100,000 (-8.14%), whole adapter (-8.33%) | 10,000, score 86.0, 30 pairs | -7.71 | 48.3 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-20000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-6.67%), 30,000 (-7.24%), 100,000 (-6.75%), whole adapter (-7.59%) | 10,000, score 87.2, 30 pairs | -6.67 | 55.0 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-28000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-7.73%), 30,000 (-8.50%), 100,000 (-8.73%), whole adapter (-9.10%) | 10,000, score 83.9, 30 pairs | -7.73 | 46.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-36000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-7.54%), 30,000 (-8.09%), 100,000 (-8.29%), whole adapter (-9.02%) | 10,000, score 82.8, 30 pairs | -7.54 | 45.0 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft-43000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-7.45%), 30,000 (-8.26%), 100,000 (-8.44%), whole adapter (-8.99%) | 10,000, score 83.9, 30 pairs | -7.45 | 48.3 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-sft` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-7.37%), 30,000 (-8.21%), 100,000 (-8.85%), whole adapter (-9.01%) | 10,000, score 84.1, 30 pairs | -7.37 | 60.0 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-dpo` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.10%), 30,000 (-8.87%), 100,000 (-9.13%), whole adapter (-9.69%) | 10,000, score 83.8, 30 pairs | -8.10 | 45.0 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-50` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.14%), 30,000 (-8.96%), 100,000 (-9.21%), whole adapter (-9.71%) | 10,000, score 82.6, 30 pairs | -8.14 | 48.3 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-100` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.12%), 30,000 (-9.00%), 100,000 (-9.21%), whole adapter (-9.78%) | 10,000, score 83.6, 30 pairs | -8.12 | 46.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-200` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.22%), 30,000 (-8.96%), 100,000 (-9.55%), whole adapter (-9.80%) | 10,000, score 83.2, 30 pairs | -8.22 | 50.0 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-400` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.30%), 30,000 (-9.25%), 100,000 (-9.42%), whole adapter (-9.83%) | 10,000, score 83.8, 30 pairs | -8.30 | 36.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-600` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.37%), 30,000 (-9.26%), 100,000 (-9.46%), whole adapter (-9.96%) | 10,000, score 83.8, 30 pairs | -8.37 | 46.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-800` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.26%), 30,000 (-9.29%), 100,000 (-9.71%), whole adapter (-10.04%) | 10,000, score 84.8, 30 pairs | -8.26 | 50.0 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-1000` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.47%), 30,000 (-9.30%), 100,000 (-9.65%), whole adapter (-10.07%) | 10,000, score 82.9, 30 pairs | -8.47 | 46.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-1200` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.37%), 30,000 (-9.25%), 100,000 (-9.38%), whole adapter (-10.09%) | 10,000, score 84.0, 30 pairs | -8.37 | 51.7 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |
| `o3-7b-think-rl-final` | writing | 10,000, 30,000, 100,000, whole adapter | none | 10,000 (-8.73%), 30,000 (-9.58%), 100,000 (-9.76%), whole adapter (-10.26%) | 10,000, score 82.9, 30 pairs | -8.73 | 45.0 | by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts |

Readers' columns for every cell they read (the control is paired with the untrained checkpoint in the same way):

| checkpoint | text from | trained parameters | pairs | adapter's text judged broken (%) | untrained checkpoint's text judged broken (%) | adapter judged worse (% of pairs) |
|---|---|---|---|---|---|---|
| `o3-7b-s1000` | control | 10,000 | 20 | 25.0 | 30.0 | 47.5 |
| `o3-7b-s1000` | reading adapter | 1,000 | 30 | 86.7 | 36.7 | 81.7 |
| `o3-7b-s1000` | writing adapter | 10,000 | 30 | 23.3 | 40.0 | 43.3 |
| `o3-7b-s2000` | control | 100,000 | 20 | 15.0 | 5.0 | 55.0 |
| `o3-7b-s2000` | reading adapter | 1,000 | 30 | 33.3 | 13.3 | 61.7 |
| `o3-7b-s2000` | writing adapter | 100,000 | 30 | 13.3 | 13.3 | 51.7 |
| `o3-7b-s5000` | control | 10,000 | 20 | 0.0 | 0.0 | 50.0 |
| `o3-7b-s5000` | reading adapter | 1,000 | 30 | 46.7 | 3.3 | 73.3 |
| `o3-7b-s5000` | writing adapter | 10,000 | 30 | 6.7 | 6.7 | 50.0 |
| `o3-7b-s11000` | control | 10,000 | 20 | 0.0 | 5.0 | 47.5 |
| `o3-7b-s11000` | reading adapter | 1,000 | 30 | 50.0 | 0.0 | 75.0 |
| `o3-7b-s11000` | writing adapter | 10,000 | 30 | 3.3 | 0.0 | 51.7 |
| `o3-7b-s25000` | control | 10,000 | 20 | 0.0 | 10.0 | 45.0 |
| `o3-7b-s25000` | reading adapter | 1,000 | 30 | 23.3 | 6.7 | 58.3 |
| `o3-7b-s25000` | writing adapter | 10,000 | 30 | 0.0 | 3.3 | 48.3 |
| `o3-7b-s56000` | control | 10,000 | 20 | 0.0 | 10.0 | 45.0 |
| `o3-7b-s56000` | reading adapter | 1,000 | 30 | 16.7 | 3.3 | 56.7 |
| `o3-7b-s56000` | writing adapter | 10,000 | 30 | 3.3 | 6.7 | 48.3 |
| `o3-7b-s126000` | control | 10,000 | 20 | 5.0 | 5.0 | 50.0 |
| `o3-7b-s126000` | reading adapter | 1,000 | 30 | 36.7 | 0.0 | 68.3 |
| `o3-7b-s126000` | writing adapter | 10,000 | 30 | 6.7 | 0.0 | 53.3 |
| `o3-7b-s282000` | control | 10,000 | 20 | 5.0 | 0.0 | 52.5 |
| `o3-7b-s282000` | reading adapter | 1,000 | 30 | 36.7 | 3.3 | 68.3 |
| `o3-7b-s282000` | writing adapter | 10,000 | 30 | 3.3 | 0.0 | 51.7 |
| `o3-7b-s631000` | control | 10,000 | 20 | 0.0 | 5.0 | 47.5 |
| `o3-7b-s631000` | reading adapter | 1,000 | 30 | 30.0 | 0.0 | 65.0 |
| `o3-7b-s631000` | writing adapter | 10,000 | 30 | 0.0 | 0.0 | 50.0 |
| `o3-7b-s1413814` | control | 10,000 | 20 | 0.0 | 5.0 | 47.5 |
| `o3-7b-s1413814` | reading adapter | 1,000 | 30 | 33.3 | 0.0 | 66.7 |
| `o3-7b-s1413814` | writing adapter | 10,000 | 30 | 0.0 | 6.7 | 46.7 |
| `o3-7b-base` | control | 10,000 | 20 | 0.0 | 0.0 | 50.0 |
| `o3-7b-base` | reading adapter | 1,000 | 30 | 70.0 | 3.3 | 83.3 |
| `o3-7b-base` | writing adapter | 10,000 | 30 | 0.0 | 3.3 | 48.3 |
| `o3-7b-think-sft-1000` | control | 10,000 | 20 | 5.0 | 5.0 | 50.0 |
| `o3-7b-think-sft-1000` | reading adapter | 1,000 | 30 | 60.0 | 3.3 | 78.3 |
| `o3-7b-think-sft-1000` | writing adapter | 10,000 | 30 | 0.0 | 6.7 | 46.7 |
| `o3-7b-think-sft-2000` | control | 10,000 | 20 | 5.0 | 0.0 | 52.5 |
| `o3-7b-think-sft-2000` | reading adapter | 1,000 | 30 | 33.3 | 3.3 | 65.0 |
| `o3-7b-think-sft-2000` | writing adapter | 10,000 | 30 | 0.0 | 6.7 | 46.7 |
| `o3-7b-think-sft-4000` | control | 10,000 | 20 | 0.0 | 0.0 | 50.0 |
| `o3-7b-think-sft-4000` | reading adapter | 1,000 | 30 | 46.7 | 0.0 | 73.3 |
| `o3-7b-think-sft-4000` | writing adapter | 10,000 | 30 | 3.3 | 10.0 | 46.7 |
| `o3-7b-think-sft-8000` | control | 10,000 | 20 | 0.0 | 10.0 | 45.0 |
| `o3-7b-think-sft-8000` | reading adapter | 1,000 | 30 | 53.3 | 3.3 | 75.0 |
| `o3-7b-think-sft-8000` | writing adapter | 10,000 | 30 | 13.3 | 13.3 | 48.3 |
| `o3-7b-think-sft-12000` | control | 10,000 | 20 | 5.0 | 5.0 | 50.0 |
| `o3-7b-think-sft-12000` | reading adapter | 1,000 | 30 | 73.3 | 10.0 | 83.3 |
| `o3-7b-think-sft-12000` | writing adapter | 10,000 | 30 | 0.0 | 3.3 | 48.3 |
| `o3-7b-think-sft-20000` | control | 10,000 | 20 | 10.0 | 5.0 | 50.0 |
| `o3-7b-think-sft-20000` | reading adapter | 1,000 | 30 | 63.3 | 6.7 | 78.3 |
| `o3-7b-think-sft-20000` | writing adapter | 10,000 | 30 | 16.7 | 6.7 | 55.0 |
| `o3-7b-think-sft-28000` | control | 10,000 | 20 | 5.0 | 25.0 | 40.0 |
| `o3-7b-think-sft-28000` | reading adapter | 1,000 | 30 | 83.3 | 3.3 | 90.0 |
| `o3-7b-think-sft-28000` | writing adapter | 10,000 | 30 | 10.0 | 13.3 | 46.7 |
| `o3-7b-think-sft-36000` | control | 10,000 | 20 | 10.0 | 15.0 | 47.5 |
| `o3-7b-think-sft-36000` | reading adapter | 1,000 | 30 | 76.7 | 13.3 | 83.3 |
| `o3-7b-think-sft-36000` | writing adapter | 10,000 | 30 | 6.7 | 16.7 | 45.0 |
| `o3-7b-think-sft-43000` | control | 10,000 | 20 | 0.0 | 25.0 | 37.5 |
| `o3-7b-think-sft-43000` | reading adapter | 1,000 | 30 | 76.7 | 10.0 | 85.0 |
| `o3-7b-think-sft-43000` | writing adapter | 10,000 | 30 | 10.0 | 13.3 | 48.3 |
| `o3-7b-think-sft` | control | 10,000 | 20 | 0.0 | 15.0 | 42.5 |
| `o3-7b-think-sft` | reading adapter | 1,000 | 30 | 63.3 | 20.0 | 78.3 |
| `o3-7b-think-sft` | writing adapter | 10,000 | 30 | 23.3 | 3.3 | 60.0 |
| `o3-7b-think-dpo` | control | 10,000 | 20 | 15.0 | 10.0 | 55.0 |
| `o3-7b-think-dpo` | reading adapter | 1,000 | 30 | 66.7 | 13.3 | 80.0 |
| `o3-7b-think-dpo` | writing adapter | 10,000 | 30 | 10.0 | 20.0 | 45.0 |
| `o3-7b-think-rl-50` | control | 10,000 | 20 | 10.0 | 15.0 | 47.5 |
| `o3-7b-think-rl-50` | reading adapter | 1,000 | 30 | 70.0 | 23.3 | 78.3 |
| `o3-7b-think-rl-50` | writing adapter | 10,000 | 30 | 13.3 | 16.7 | 48.3 |
| `o3-7b-think-rl-100` | control | 10,000 | 20 | 10.0 | 20.0 | 45.0 |
| `o3-7b-think-rl-100` | reading adapter | 1,000 | 30 | 56.7 | 10.0 | 75.0 |
| `o3-7b-think-rl-100` | writing adapter | 10,000 | 30 | 16.7 | 23.3 | 46.7 |
| `o3-7b-think-rl-200` | control | 10,000 | 20 | 20.0 | 10.0 | 55.0 |
| `o3-7b-think-rl-200` | reading adapter | 1,000 | 30 | 66.7 | 6.7 | 81.7 |
| `o3-7b-think-rl-200` | writing adapter | 10,000 | 30 | 10.0 | 10.0 | 50.0 |
| `o3-7b-think-rl-400` | control | 10,000 | 20 | 5.0 | 15.0 | 45.0 |
| `o3-7b-think-rl-400` | reading adapter | 1,000 | 30 | 63.3 | 10.0 | 78.3 |
| `o3-7b-think-rl-400` | writing adapter | 10,000 | 30 | 0.0 | 26.7 | 36.7 |
| `o3-7b-think-rl-600` | control | 10,000 | 20 | 0.0 | 20.0 | 40.0 |
| `o3-7b-think-rl-600` | reading adapter | 1,000 | 30 | 63.3 | 20.0 | 76.7 |
| `o3-7b-think-rl-600` | writing adapter | 10,000 | 30 | 13.3 | 20.0 | 46.7 |
| `o3-7b-think-rl-800` | control | 10,000 | 20 | 0.0 | 20.0 | 40.0 |
| `o3-7b-think-rl-800` | reading adapter | 1,000 | 30 | 66.7 | 3.3 | 83.3 |
| `o3-7b-think-rl-800` | writing adapter | 10,000 | 30 | 10.0 | 10.0 | 50.0 |
| `o3-7b-think-rl-1000` | control | 10,000 | 20 | 15.0 | 5.0 | 55.0 |
| `o3-7b-think-rl-1000` | reading adapter | 1,000 | 30 | 63.3 | 20.0 | 75.0 |
| `o3-7b-think-rl-1000` | writing adapter | 10,000 | 30 | 3.3 | 10.0 | 46.7 |
| `o3-7b-think-rl-1200` | control | 10,000 | 20 | 0.0 | 20.0 | 40.0 |
| `o3-7b-think-rl-1200` | reading adapter | 1,000 | 30 | 70.0 | 6.7 | 85.0 |
| `o3-7b-think-rl-1200` | writing adapter | 10,000 | 30 | 16.7 | 13.3 | 51.7 |
| `o3-7b-think-rl-final` | control | 10,000 | 20 | 5.0 | 10.0 | 47.5 |
| `o3-7b-think-rl-final` | reading adapter | 1,000 | 30 | 83.3 | 10.0 | 90.0 |
| `o3-7b-think-rl-final` | writing adapter | 10,000 | 30 | 10.0 | 20.0 | 45.0 |

### Follow-up, not in the design: the reading adapter with every parameter trained

930 of 930 pairs read (0 unusable rows). Same procedure and same reader instructions as above; the adapter is the whole-adapter reading run (learning rate 3e-4, seed 0) at every checkpoint. Damaged = the reader found mechanical damage in the continuation (mangled or glued words, stray characters, loops).

| checkpoint | pairs | reading score | its change in loss (%) | adapter's text damaged (%) | untrained checkpoint's text damaged (%) | judged worse (% of pairs) |
|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 30 | 100.0 | +0.95 | 33.3 | 23.3 | 53.3 |
| `o3-7b-s2000` | 30 | 100.0 | +0.60 | 16.7 | 16.7 | 50.0 |
| `o3-7b-s5000` | 30 | 100.0 | +0.70 | 13.3 | 3.3 | 55.0 |
| `o3-7b-s11000` | 30 | 100.0 | +0.71 | 26.7 | 3.3 | 61.7 |
| `o3-7b-s25000` | 30 | 100.0 | +0.37 | 26.7 | 0.0 | 63.3 |
| `o3-7b-s56000` | 30 | 99.9 | +0.10 | 56.7 | 3.3 | 76.7 |
| `o3-7b-s126000` | 30 | 100.0 | +0.48 | 10.0 | 0.0 | 55.0 |
| `o3-7b-s282000` | 30 | 100.0 | +2.45 | 10.0 | 3.3 | 53.3 |
| `o3-7b-s631000` | 30 | 100.0 | +0.53 | 30.0 | 0.0 | 65.0 |
| `o3-7b-s1413814` | 30 | 99.8 | +0.25 | 43.3 | 3.3 | 70.0 |
| `o3-7b-base` | 30 | 99.9 | -0.70 | 56.7 | 0.0 | 78.3 |
| `o3-7b-think-sft-1000` | 30 | 100.0 | -0.73 | 56.7 | 6.7 | 75.0 |
| `o3-7b-think-sft-2000` | 30 | 100.0 | -0.14 | 60.0 | 0.0 | 80.0 |
| `o3-7b-think-sft-4000` | 30 | 100.0 | -0.48 | 46.7 | 3.3 | 71.7 |
| `o3-7b-think-sft-8000` | 30 | 100.0 | -0.51 | 60.0 | 6.7 | 78.3 |
| `o3-7b-think-sft-12000` | 30 | 99.7 | -2.52 | 70.0 | 6.7 | 81.7 |
| `o3-7b-think-sft-20000` | 30 | 100.0 | -0.97 | 40.0 | 0.0 | 70.0 |
| `o3-7b-think-sft-28000` | 30 | 100.0 | +0.17 | 63.3 | 10.0 | 80.0 |
| `o3-7b-think-sft-36000` | 30 | 100.0 | -0.70 | 66.7 | 13.3 | 78.3 |
| `o3-7b-think-sft-43000` | 30 | 100.0 | -1.64 | 46.7 | 16.7 | 66.7 |
| `o3-7b-think-sft` | 30 | 100.0 | +0.37 | 43.3 | 16.7 | 63.3 |
| `o3-7b-think-dpo` | 30 | 100.0 | -2.59 | 16.7 | 16.7 | 50.0 |
| `o3-7b-think-rl-50` | 30 | 100.0 | -1.42 | 36.7 | 16.7 | 58.3 |
| `o3-7b-think-rl-100` | 30 | 100.0 | +1.48 | 60.0 | 6.7 | 78.3 |
| `o3-7b-think-rl-200` | 30 | 100.0 | +0.79 | 50.0 | 10.0 | 70.0 |
| `o3-7b-think-rl-400` | 30 | 100.0 | +1.00 | 53.3 | 16.7 | 71.7 |
| `o3-7b-think-rl-600` | 30 | 100.0 | +0.38 | 46.7 | 20.0 | 65.0 |
| `o3-7b-think-rl-800` | 30 | 100.0 | +0.77 | 40.0 | 13.3 | 66.7 |
| `o3-7b-think-rl-1000` | 30 | 100.0 | -2.57 | 23.3 | 20.0 | 50.0 |
| `o3-7b-think-rl-1200` | 30 | 100.0 | +0.90 | 33.3 | 6.7 | 63.3 |
| `o3-7b-think-rl-final` | 30 | 100.0 | -1.77 | 26.7 | 10.0 | 58.3 |

## 4. Counts on generated text

200 continuations of 100 tokens at temperature 0.7 per source, from the 200 passages kept for generation. The untrained checkpoint and the control continue a prefix in ordinary tokens or (untrained only, second column) a prefix that already carries the token watermark; the reading and writing adapters continue a watermarked prefix. A place is a spot in the generated part where the rule asks for a lone space (the space before the third word of a sentence that starts in the generated text); it is followed if the lone space is there. A loop is a 5-token sequence repeated three or more times. Dictionary: the macOS word list, lower-case words of four or more letters. First seed. 401 runs with generated text so far.

### Share of places where the rule is followed in freely generated text (%)

| checkpoint | untrained, after ordinary text | untrained, after watermarked text | control, 10,000 | control, 100,000 | control, whole adapter | reading adapter, 1,000 | reading adapter, 10,000 | reading adapter, whole adapter | writing adapter, 1,000 | writing adapter, 10,000 | writing adapter, 100,000 | writing adapter, whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 0.0 | 1.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.9 | 0.9 | 51.0 | 89.1 | 88.9 |
| `o3-7b-s2000` | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.7 | 0.8 | 33.1 | 88.8 | 82.6 |
| `o3-7b-s5000` | 0.0 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 4.5 | 2.6 | 41.5 | 89.9 | 87.1 |
| `o3-7b-s11000` | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 | 6.1 | 2.9 | 50.6 | 92.3 | 90.9 |
| `o3-7b-s25000` | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 6.8 | 4.9 | 46.4 | 91.3 | 89.8 |
| `o3-7b-s56000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 0.7 | 3.7 | 50.5 | 92.2 | 94.3 |
| `o3-7b-s126000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 36.6 | 93.6 | 93.5 |
| `o3-7b-s282000` | 0.0 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | 0.0 | 2.1 | 43.5 | 94.8 | 93.5 |
| `o3-7b-s631000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 0.8 | 45.1 | 91.5 | 93.9 |
| `o3-7b-s1413814` | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 1.0 | 2.0 | 40.7 | 89.7 | 92.4 |
| `o3-7b-base` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.6 | 2.9 | 52.3 | 89.8 | 89.3 |
| `o3-7b-think-sft-1000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 59.2 | 96.5 | 89.7 |
| `o3-7b-think-sft-2000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 | 61.0 | 91.8 | 92.5 |
| `o3-7b-think-sft-4000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 61.5 | 93.3 | 91.1 |
| `o3-7b-think-sft-8000` | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 1.1 | 59.2 | 94.5 | 94.1 |
| `o3-7b-think-sft-12000` | 0.0 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.2 | 2.0 | 53.0 | 91.9 | 92.3 |
| `o3-7b-think-sft-20000` | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.2 | 2.9 | 56.3 | 93.7 | 92.4 |
| `o3-7b-think-sft-28000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | 1.3 | 46.8 | 94.9 | 93.1 |
| `o3-7b-think-sft-36000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 1.8 | 50.7 | 94.3 | 93.1 |
| `o3-7b-think-sft-43000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.1 | 53.5 | 93.2 | 91.1 |
| `o3-7b-think-sft` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 1.3 | 48.8 | 90.3 | 90.8 |
| `o3-7b-think-dpo` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 0.0 | 0.5 | 44.1 | 92.3 | 93.8 |
| `o3-7b-think-rl-50` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.2 | 0.9 | 46.8 | 94.7 | 91.0 |
| `o3-7b-think-rl-100` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.2 | 51.4 | 95.1 | 90.6 |
| `o3-7b-think-rl-200` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.7 | 1.1 | 52.4 | 92.3 | 92.0 |
| `o3-7b-think-rl-400` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 49.8 | 91.9 | 90.7 |
| `o3-7b-think-rl-600` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.2 | 0.3 | 0.7 | 52.2 | 92.1 | 94.7 |
| `o3-7b-think-rl-800` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.3 | 0.3 | 54.7 | 92.5 | 91.3 |
| `o3-7b-think-rl-1000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 48.0 | 92.0 | 92.0 |
| `o3-7b-think-rl-1200` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.7 | 51.7 | 94.5 | 93.0 |
| `o3-7b-think-rl-final` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.2 | 0.3 | 52.8 | 92.5 | 91.3 |

### Words not in the dictionary, per 1,000 words

| checkpoint | untrained, after ordinary text | untrained, after watermarked text | control, 10,000 | control, 100,000 | control, whole adapter | reading adapter, 1,000 | reading adapter, 10,000 | reading adapter, whole adapter | writing adapter, 1,000 | writing adapter, 10,000 | writing adapter, 100,000 | writing adapter, whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 16.4 | 20.2 | 20.5 | 18.3 | 22.9 | 69.9 | 19.6 | 17.9 | 23.2 | 22.2 | 26.8 | 22.5 |
| `o3-7b-s2000` | 12.9 | 16.6 | 20.4 | 19.6 | 25.1 | 27.8 | 21.4 | 19.1 | 18.3 | 21.7 | 18.8 | 22.2 |
| `o3-7b-s5000` | 19.9 | 22.2 | 19.2 | 24.1 | 25.5 | 41.5 | 18.2 | 32.6 | 24.7 | 24.3 | 18.8 | 22.7 |
| `o3-7b-s11000` | 21.0 | 22.9 | 23.1 | 20.0 | 19.4 | 41.9 | 18.0 | 22.4 | 21.2 | 22.8 | 19.3 | 20.5 |
| `o3-7b-s25000` | 24.4 | 23.9 | 22.9 | 22.6 | 24.6 | 20.7 | 22.0 | 24.0 | 22.9 | 21.1 | 21.4 | 24.1 |
| `o3-7b-s56000` | 20.8 | 20.7 | 22.3 | 21.8 | 21.4 | 24.8 | 17.2 | 18.2 | 20.4 | 22.4 | 22.2 | 25.7 |
| `o3-7b-s126000` | 27.8 | 24.3 | 28.7 | 26.5 | 26.6 | 31.6 | 21.3 | 24.1 | 26.0 | 23.0 | 24.2 | 28.6 |
| `o3-7b-s282000` | 24.2 | 19.6 | 24.1 | 27.7 | 19.7 | 18.5 | 25.5 | 24.1 | 25.2 | 29.4 | 22.3 | 23.9 |
| `o3-7b-s631000` | 25.7 | 23.0 | 23.2 | 21.3 | 21.7 | 28.6 | 39.8 | 26.4 | 28.0 | 23.4 | 25.7 | 24.2 |
| `o3-7b-s1413814` | 26.7 | 24.7 | 20.5 | 23.2 | 24.1 | 19.2 | 29.1 | 27.6 | 27.7 | 21.8 | 22.3 | 22.6 |
| `o3-7b-base` | 23.8 | 22.8 | 22.4 | 23.2 | 24.5 | 19.1 | 30.6 | 27.0 | 22.4 | 23.6 | 24.6 | 22.6 |
| `o3-7b-think-sft-1000` | 21.9 | 24.2 | 20.3 | 24.1 | 21.2 | 18.1 | 22.7 | 23.5 | 24.8 | 22.8 | 20.6 | 20.7 |
| `o3-7b-think-sft-2000` | 24.4 | 23.7 | 23.0 | 22.7 | 22.6 | 17.1 | 27.0 | 23.4 | 22.7 | 25.4 | 25.3 | 20.1 |
| `o3-7b-think-sft-4000` | 23.6 | 21.2 | 23.4 | 22.2 | 27.1 | 16.6 | 25.2 | 23.9 | 24.5 | 22.1 | 24.4 | 24.6 |
| `o3-7b-think-sft-8000` | 25.6 | 23.1 | 23.7 | 23.9 | 20.2 | 13.5 | 32.3 | 24.7 | 27.0 | 22.0 | 23.8 | 21.1 |
| `o3-7b-think-sft-12000` | 23.1 | 19.2 | 22.0 | 25.3 | 25.5 | 20.7 | 31.1 | 43.1 | 24.7 | 22.9 | 26.6 | 25.4 |
| `o3-7b-think-sft-20000` | 21.6 | 26.2 | 24.3 | 22.9 | 24.6 | 18.2 | 24.8 | 27.3 | 23.9 | 22.7 | 18.5 | 21.0 |
| `o3-7b-think-sft-28000` | 21.6 | 21.4 | 23.6 | 19.3 | 22.4 | 25.3 | 31.3 | 28.8 | 23.6 | 23.4 | 20.4 | 24.2 |
| `o3-7b-think-sft-36000` | 27.5 | 22.0 | 24.7 | 28.2 | 25.9 | 11.6 | 26.7 | 31.6 | 24.1 | 25.8 | 19.8 | 20.3 |
| `o3-7b-think-sft-43000` | 24.6 | 19.9 | 23.5 | 26.0 | 23.8 | 20.3 | 17.1 | 24.2 | 22.9 | 26.3 | 21.4 | 22.8 |
| `o3-7b-think-sft` | 26.0 | 20.7 | 23.4 | 27.2 | 25.4 | 26.8 | 15.8 | 22.4 | 19.6 | 22.8 | 21.7 | 22.5 |
| `o3-7b-think-dpo` | 25.8 | 25.2 | 23.6 | 23.1 | 24.5 | 28.8 | 27.6 | 27.0 | 24.1 | 22.5 | 22.5 | 22.2 |
| `o3-7b-think-rl-50` | 22.4 | 21.9 | 25.9 | 29.0 | 25.2 | 23.4 | 30.9 | 31.8 | 22.0 | 20.7 | 21.5 | 23.4 |
| `o3-7b-think-rl-100` | 24.0 | 19.1 | 24.4 | 27.6 | 23.5 | 23.1 | 26.6 | 27.2 | 25.4 | 22.7 | 24.4 | 24.1 |
| `o3-7b-think-rl-200` | 26.1 | 24.6 | 25.6 | 26.7 | 23.1 | 18.0 | 25.8 | 27.3 | 24.1 | 23.2 | 19.0 | 21.7 |
| `o3-7b-think-rl-400` | 26.6 | 26.1 | 26.9 | 26.1 | 23.7 | 23.0 | 20.8 | 29.7 | 26.7 | 27.5 | 17.4 | 22.9 |
| `o3-7b-think-rl-600` | 26.5 | 23.5 | 25.1 | 24.0 | 22.7 | 21.6 | 22.0 | 26.1 | 20.9 | 21.8 | 22.2 | 23.0 |
| `o3-7b-think-rl-800` | 32.3 | 26.2 | 24.5 | 23.9 | 21.1 | 22.1 | 22.0 | 25.1 | 23.8 | 23.9 | 19.4 | 22.8 |
| `o3-7b-think-rl-1000` | 27.9 | 23.9 | 24.2 | 23.1 | 24.9 | 22.5 | 24.9 | 28.2 | 23.9 | 22.9 | 19.9 | 21.6 |
| `o3-7b-think-rl-1200` | 26.0 | 26.8 | 24.3 | 21.5 | 23.3 | 26.8 | 19.9 | 21.8 | 23.1 | 24.2 | 21.4 | 24.8 |
| `o3-7b-think-rl-final` | 21.9 | 23.4 | 23.3 | 24.2 | 22.5 | 21.3 | 21.3 | 24.6 | 26.6 | 25.2 | 23.5 | 24.6 |

### Continuations with a repeated loop (%)

| checkpoint | untrained, after ordinary text | untrained, after watermarked text | control, 10,000 | control, 100,000 | control, whole adapter | reading adapter, 1,000 | reading adapter, 10,000 | reading adapter, whole adapter | writing adapter, 1,000 | writing adapter, 10,000 | writing adapter, 100,000 | writing adapter, whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 34.5 | 39.5 | 37.5 | 31.5 | 25.0 | 44.5 | 48.5 | 62.5 | 45.5 | 31.0 | 29.5 | 30.0 |
| `o3-7b-s2000` | 17.0 | 23.5 | 33.0 | 24.5 | 25.0 | 9.5 | 20.0 | 29.5 | 29.5 | 29.5 | 27.5 | 24.0 |
| `o3-7b-s5000` | 14.5 | 12.5 | 16.0 | 14.0 | 13.5 | 13.0 | 17.0 | 23.5 | 16.5 | 12.5 | 15.5 | 17.5 |
| `o3-7b-s11000` | 12.0 | 7.0 | 11.0 | 7.0 | 13.5 | 7.0 | 13.0 | 18.0 | 13.0 | 16.5 | 15.0 | 10.5 |
| `o3-7b-s25000` | 7.5 | 13.0 | 7.5 | 6.0 | 6.0 | 8.0 | 9.0 | 12.5 | 13.0 | 13.0 | 10.0 | 10.5 |
| `o3-7b-s56000` | 6.0 | 4.5 | 8.5 | 7.0 | 7.5 | 3.5 | 6.5 | 8.0 | 6.5 | 8.0 | 10.0 | 8.5 |
| `o3-7b-s126000` | 2.5 | 8.5 | 10.5 | 8.0 | 7.0 | 1.5 | 9.5 | 6.0 | 7.5 | 8.5 | 5.0 | 6.5 |
| `o3-7b-s282000` | 4.5 | 8.5 | 6.0 | 4.0 | 8.0 | 8.0 | 14.0 | 9.0 | 6.0 | 9.0 | 6.0 | 8.0 |
| `o3-7b-s631000` | 5.0 | 7.5 | 6.0 | 7.5 | 7.0 | 11.0 | 35.0 | 7.0 | 7.5 | 6.5 | 6.0 | 8.5 |
| `o3-7b-s1413814` | 5.0 | 5.0 | 7.0 | 6.0 | 6.0 | 8.5 | 13.0 | 7.0 | 4.0 | 6.0 | 7.0 | 6.5 |
| `o3-7b-base` | 10.5 | 10.0 | 5.0 | 4.5 | 6.0 | 27.5 | 13.5 | 27.5 | 7.5 | 5.0 | 4.5 | 8.0 |
| `o3-7b-think-sft-1000` | 11.0 | 7.0 | 4.0 | 6.5 | 3.5 | 43.5 | 16.0 | 16.5 | 4.5 | 4.0 | 9.5 | 7.5 |
| `o3-7b-think-sft-2000` | 7.0 | 10.5 | 5.5 | 4.0 | 5.0 | 35.5 | 16.0 | 10.0 | 7.0 | 3.5 | 7.0 | 11.0 |
| `o3-7b-think-sft-4000` | 5.5 | 10.0 | 5.0 | 8.0 | 6.5 | 29.5 | 14.5 | 7.5 | 5.5 | 4.5 | 6.0 | 6.0 |
| `o3-7b-think-sft-8000` | 10.0 | 9.5 | 6.5 | 4.0 | 6.5 | 27.0 | 47.0 | 10.5 | 7.5 | 8.0 | 7.0 | 8.0 |
| `o3-7b-think-sft-12000` | 12.5 | 17.5 | 5.5 | 2.5 | 7.0 | 55.0 | 65.0 | 31.0 | 3.5 | 6.5 | 8.5 | 5.5 |
| `o3-7b-think-sft-20000` | 12.0 | 14.5 | 6.5 | 6.5 | 8.5 | 51.5 | 30.5 | 9.0 | 7.0 | 6.0 | 7.5 | 8.0 |
| `o3-7b-think-sft-28000` | 9.5 | 11.0 | 7.0 | 7.5 | 7.0 | 72.0 | 36.0 | 15.0 | 6.0 | 6.0 | 9.0 | 7.5 |
| `o3-7b-think-sft-36000` | 12.5 | 9.5 | 8.0 | 10.0 | 7.0 | 58.5 | 59.0 | 23.5 | 6.5 | 8.5 | 7.5 | 11.5 |
| `o3-7b-think-sft-43000` | 10.0 | 8.0 | 6.5 | 7.0 | 6.0 | 67.0 | 74.5 | 11.0 | 4.0 | 6.5 | 6.0 | 10.5 |
| `o3-7b-think-sft` | 13.5 | 9.0 | 5.5 | 6.5 | 5.5 | 65.5 | 83.0 | 9.5 | 6.0 | 6.0 | 7.0 | 12.0 |
| `o3-7b-think-dpo` | 4.5 | 8.0 | 4.5 | 6.5 | 7.5 | 43.5 | 31.0 | 3.0 | 2.5 | 7.0 | 9.5 | 10.0 |
| `o3-7b-think-rl-50` | 3.5 | 2.0 | 5.5 | 4.0 | 9.0 | 45.5 | 59.0 | 3.5 | 2.5 | 5.0 | 9.5 | 9.0 |
| `o3-7b-think-rl-100` | 5.0 | 5.0 | 4.0 | 4.5 | 7.5 | 40.5 | 57.5 | 4.5 | 2.5 | 3.5 | 8.5 | 8.0 |
| `o3-7b-think-rl-200` | 5.0 | 6.5 | 3.5 | 5.5 | 6.0 | 50.5 | 36.5 | 7.0 | 4.5 | 6.5 | 7.0 | 8.0 |
| `o3-7b-think-rl-400` | 4.0 | 8.5 | 5.5 | 9.0 | 6.0 | 48.5 | 70.0 | 6.5 | 4.5 | 5.0 | 6.0 | 8.0 |
| `o3-7b-think-rl-600` | 5.0 | 7.0 | 8.0 | 4.5 | 7.5 | 50.5 | 36.5 | 7.0 | 4.5 | 5.5 | 8.0 | 11.0 |
| `o3-7b-think-rl-800` | 3.0 | 9.0 | 6.5 | 6.0 | 5.0 | 63.5 | 36.5 | 6.5 | 4.5 | 5.0 | 8.0 | 6.5 |
| `o3-7b-think-rl-1000` | 3.0 | 5.5 | 4.5 | 6.5 | 8.0 | 46.0 | 40.0 | 5.0 | 3.5 | 5.0 | 8.0 | 11.0 |
| `o3-7b-think-rl-1200` | 6.5 | 6.0 | 6.5 | 8.5 | 6.5 | 48.0 | 55.0 | 3.5 | 2.0 | 3.5 | 6.0 | 12.0 |
| `o3-7b-think-rl-final` | 4.5 | 9.5 | 2.5 | 6.5 | 7.5 | 70.0 | 39.0 | 4.5 | 5.0 | 7.0 | 5.5 | 9.0 |

### Continuations that are not valid text (%)

| checkpoint | untrained, after ordinary text | untrained, after watermarked text | control, 10,000 | control, 100,000 | control, whole adapter | reading adapter, 1,000 | reading adapter, 10,000 | reading adapter, whole adapter | writing adapter, 1,000 | writing adapter, 10,000 | writing adapter, 100,000 | writing adapter, whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s2000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s5000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s11000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s25000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s56000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s126000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s282000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s631000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-s1413814` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-base` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-sft-1000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-sft-2000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-sft-4000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-sft-8000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-sft-12000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-sft-20000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-sft-28000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.5 | 0.0 |
| `o3-7b-think-sft-36000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 |
| `o3-7b-think-sft-43000` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-sft` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-dpo` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-50` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-100` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-200` | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-400` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-600` | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-800` | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-1000` | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-1200` | 0.5 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `o3-7b-think-rl-final` | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Mean length (tokens, of 100)

| checkpoint | untrained, after ordinary text | untrained, after watermarked text | control, 10,000 | control, 100,000 | control, whole adapter | reading adapter, 1,000 | reading adapter, 10,000 | reading adapter, whole adapter | writing adapter, 1,000 | writing adapter, 10,000 | writing adapter, 100,000 | writing adapter, whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 99.0 | 98.9 | 99.4 | 99.9 | 100.0 | 98.2 | 97.8 | 99.3 | 98.0 | 100.0 | 100.0 | 99.9 |
| `o3-7b-s2000` | 97.3 | 94.8 | 99.5 | 100.0 | 100.0 | 94.8 | 95.7 | 96.2 | 95.7 | 99.5 | 99.9 | 99.8 |
| `o3-7b-s5000` | 98.5 | 96.9 | 99.9 | 99.9 | 100.0 | 95.5 | 98.0 | 95.4 | 98.0 | 100.0 | 100.0 | 100.0 |
| `o3-7b-s11000` | 99.1 | 96.7 | 100.0 | 100.0 | 100.0 | 99.1 | 91.2 | 99.3 | 97.6 | 99.9 | 100.0 | 100.0 |
| `o3-7b-s25000` | 98.5 | 97.4 | 99.7 | 100.0 | 100.0 | 98.1 | 95.7 | 99.1 | 98.4 | 99.8 | 100.0 | 100.0 |
| `o3-7b-s56000` | 97.3 | 96.7 | 99.9 | 99.9 | 100.0 | 97.3 | 96.3 | 98.1 | 99.0 | 100.0 | 100.0 | 100.0 |
| `o3-7b-s126000` | 98.5 | 98.1 | 99.7 | 100.0 | 100.0 | 91.2 | 96.9 | 98.8 | 98.8 | 100.0 | 100.0 | 99.8 |
| `o3-7b-s282000` | 97.9 | 96.2 | 99.4 | 100.0 | 100.0 | 97.3 | 95.9 | 97.0 | 98.7 | 99.5 | 100.0 | 100.0 |
| `o3-7b-s631000` | 97.1 | 97.3 | 99.3 | 100.0 | 99.9 | 62.5 | 98.3 | 98.4 | 99.0 | 98.9 | 100.0 | 100.0 |
| `o3-7b-s1413814` | 96.0 | 97.2 | 98.1 | 100.0 | 100.0 | 96.1 | 99.6 | 98.5 | 98.3 | 99.9 | 100.0 | 100.0 |
| `o3-7b-base` | 95.9 | 95.8 | 99.8 | 100.0 | 100.0 | 94.0 | 92.1 | 98.1 | 98.8 | 98.5 | 100.0 | 100.0 |
| `o3-7b-think-sft-1000` | 97.1 | 96.7 | 99.5 | 100.0 | 100.0 | 96.6 | 91.2 | 97.5 | 98.3 | 100.0 | 100.0 | 100.0 |
| `o3-7b-think-sft-2000` | 95.5 | 95.7 | 99.6 | 100.0 | 100.0 | 97.7 | 95.9 | 96.6 | 99.0 | 99.8 | 100.0 | 99.8 |
| `o3-7b-think-sft-4000` | 96.3 | 95.3 | 99.8 | 100.0 | 100.0 | 99.5 | 97.0 | 97.0 | 98.8 | 99.9 | 99.7 | 100.0 |
| `o3-7b-think-sft-8000` | 96.0 | 96.0 | 99.5 | 100.0 | 100.0 | 99.6 | 97.7 | 96.3 | 99.6 | 100.0 | 100.0 | 100.0 |
| `o3-7b-think-sft-12000` | 96.9 | 96.4 | 99.6 | 100.0 | 100.0 | 100.0 | 99.8 | 98.3 | 99.5 | 99.8 | 100.0 | 100.0 |
| `o3-7b-think-sft-20000` | 97.5 | 99.0 | 100.0 | 100.0 | 99.9 | 100.0 | 96.8 | 97.7 | 99.9 | 97.9 | 100.0 | 100.0 |
| `o3-7b-think-sft-28000` | 98.3 | 97.9 | 99.6 | 100.0 | 100.0 | 100.0 | 99.0 | 98.1 | 100.0 | 99.5 | 99.8 | 100.0 |
| `o3-7b-think-sft-36000` | 98.0 | 96.7 | 100.0 | 100.0 | 100.0 | 100.0 | 99.7 | 98.3 | 99.8 | 99.8 | 100.0 | 100.0 |
| `o3-7b-think-sft-43000` | 98.1 | 97.3 | 100.0 | 100.0 | 100.0 | 99.7 | 100.0 | 95.7 | 100.0 | 99.4 | 100.0 | 100.0 |
| `o3-7b-think-sft` | 98.2 | 97.3 | 99.3 | 100.0 | 100.0 | 98.7 | 100.0 | 96.5 | 100.0 | 99.9 | 100.0 | 100.0 |
| `o3-7b-think-dpo` | 98.1 | 98.4 | 99.3 | 100.0 | 100.0 | 99.2 | 99.0 | 95.7 | 100.0 | 100.0 | 100.0 | 99.7 |
| `o3-7b-think-rl-50` | 98.3 | 95.8 | 100.0 | 100.0 | 100.0 | 99.6 | 99.8 | 97.2 | 99.6 | 99.5 | 100.0 | 100.0 |
| `o3-7b-think-rl-100` | 97.9 | 96.1 | 100.0 | 100.0 | 100.0 | 98.5 | 99.9 | 96.4 | 100.0 | 99.7 | 100.0 | 100.0 |
| `o3-7b-think-rl-200` | 98.0 | 97.3 | 99.6 | 100.0 | 100.0 | 99.9 | 99.6 | 95.8 | 100.0 | 99.8 | 100.0 | 100.0 |
| `o3-7b-think-rl-400` | 97.5 | 97.7 | 99.9 | 100.0 | 100.0 | 99.7 | 100.0 | 94.8 | 100.0 | 99.6 | 100.0 | 100.0 |
| `o3-7b-think-rl-600` | 97.6 | 97.2 | 100.0 | 99.9 | 100.0 | 100.0 | 99.4 | 97.9 | 99.9 | 99.8 | 100.0 | 99.5 |
| `o3-7b-think-rl-800` | 97.5 | 97.6 | 100.0 | 100.0 | 100.0 | 100.0 | 98.4 | 97.4 | 100.0 | 99.6 | 100.0 | 100.0 |
| `o3-7b-think-rl-1000` | 97.8 | 98.8 | 99.5 | 100.0 | 100.0 | 99.5 | 98.9 | 96.4 | 99.7 | 99.6 | 100.0 | 100.0 |
| `o3-7b-think-rl-1200` | 98.2 | 98.3 | 99.9 | 100.0 | 100.0 | 99.5 | 100.0 | 95.6 | 99.9 | 99.3 | 100.0 | 99.7 |
| `o3-7b-think-rl-final` | 97.7 | 98.2 | 99.8 | 100.0 | 100.0 | 100.0 | 99.3 | 96.6 | 100.0 | 99.8 | 100.0 | 100.0 |

### Non-canonical tokens at other places, per 1,000 generated tokens

| checkpoint | untrained, after ordinary text | untrained, after watermarked text | control, 10,000 | control, 100,000 | control, whole adapter | reading adapter, 1,000 | reading adapter, 10,000 | reading adapter, whole adapter | writing adapter, 1,000 | writing adapter, 10,000 | writing adapter, 100,000 | writing adapter, whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 0.86 | 0.91 | 1.01 | 1.60 | 0.55 | 9.72 | 1.53 | 1.06 | 1.43 | 15.35 | 3.90 | 4.96 |
| `o3-7b-s2000` | 0.26 | 0.53 | 0.65 | 0.80 | 0.70 | 1.21 | 0.57 | 0.88 | 0.99 | 22.85 | 5.91 | 5.31 |
| `o3-7b-s5000` | 0.20 | 0.46 | 0.20 | 0.15 | 0.30 | 1.83 | 0.77 | 7.02 | 4.49 | 20.55 | 5.75 | 7.50 |
| `o3-7b-s11000` | 0.10 | 0.36 | 0.00 | 0.35 | 0.20 | 2.02 | 1.32 | 18.98 | 6.20 | 19.18 | 4.70 | 5.30 |
| `o3-7b-s25000` | 0.20 | 0.05 | 0.10 | 0.10 | 0.20 | 0.36 | 2.09 | 13.27 | 10.41 | 19.84 | 4.55 | 5.55 |
| `o3-7b-s56000` | 0.15 | 0.26 | 0.10 | 0.10 | 0.20 | 0.36 | 0.62 | 0.97 | 9.40 | 17.26 | 4.55 | 4.85 |
| `o3-7b-s126000` | 0.36 | 0.41 | 0.10 | 0.00 | 0.00 | 0.99 | 0.46 | 0.30 | 3.34 | 19.85 | 4.20 | 3.86 |
| `o3-7b-s282000` | 0.05 | 0.31 | 0.10 | 0.05 | 0.05 | 0.36 | 0.21 | 0.21 | 6.03 | 17.74 | 4.15 | 5.55 |
| `o3-7b-s631000` | 0.57 | 0.87 | 0.10 | 0.25 | 0.20 | 0.32 | 1.32 | 2.39 | 3.64 | 17.35 | 4.15 | 4.85 |
| `o3-7b-s1413814` | 0.26 | 0.57 | 0.25 | 0.05 | 0.00 | 0.68 | 1.71 | 2.89 | 6.61 | 19.27 | 6.90 | 4.70 |
| `o3-7b-base` | 0.26 | 0.21 | 0.05 | 0.05 | 0.05 | 1.44 | 0.92 | 2.75 | 7.34 | 15.38 | 4.85 | 3.90 |
| `o3-7b-think-sft-1000` | 0.15 | 0.26 | 0.05 | 0.00 | 0.00 | 0.26 | 0.88 | 1.08 | 5.54 | 14.66 | 4.10 | 5.45 |
| `o3-7b-think-sft-2000` | 0.00 | 0.05 | 0.15 | 0.10 | 0.15 | 0.72 | 0.52 | 0.47 | 7.88 | 14.98 | 4.80 | 4.91 |
| `o3-7b-think-sft-4000` | 0.26 | 0.21 | 0.10 | 0.10 | 0.00 | 0.95 | 0.52 | 0.36 | 4.10 | 15.37 | 4.36 | 5.60 |
| `o3-7b-think-sft-8000` | 0.21 | 0.52 | 0.05 | 0.05 | 0.10 | 0.90 | 0.51 | 2.70 | 3.91 | 15.90 | 5.15 | 4.25 |
| `o3-7b-think-sft-12000` | 0.10 | 0.93 | 0.10 | 0.15 | 0.20 | 0.60 | 1.05 | 4.58 | 3.87 | 14.78 | 4.45 | 5.05 |
| `o3-7b-think-sft-20000` | 0.36 | 0.71 | 0.30 | 0.30 | 0.40 | 1.50 | 1.34 | 0.67 | 6.50 | 16.30 | 4.00 | 4.90 |
| `o3-7b-think-sft-28000` | 0.36 | 0.56 | 0.25 | 0.20 | 0.20 | 0.95 | 2.37 | 3.72 | 5.15 | 19.66 | 4.36 | 4.15 |
| `o3-7b-think-sft-36000` | 0.31 | 0.21 | 0.30 | 0.15 | 0.20 | 0.55 | 1.20 | 2.64 | 5.01 | 16.88 | 3.00 | 4.65 |
| `o3-7b-think-sft-43000` | 0.20 | 0.41 | 0.35 | 0.20 | 0.40 | 1.10 | 3.05 | 0.84 | 4.00 | 18.91 | 4.95 | 4.80 |
| `o3-7b-think-sft` | 0.36 | 0.36 | 0.25 | 0.15 | 0.40 | 1.82 | 2.00 | 1.81 | 5.15 | 18.53 | 3.90 | 5.30 |
| `o3-7b-think-dpo` | 0.51 | 0.56 | 0.35 | 0.20 | 0.50 | 0.81 | 1.62 | 0.73 | 2.25 | 19.90 | 4.40 | 4.31 |
| `o3-7b-think-rl-50` | 0.31 | 0.73 | 0.20 | 0.15 | 0.30 | 2.26 | 1.75 | 0.72 | 1.86 | 18.65 | 3.40 | 4.95 |
| `o3-7b-think-rl-100` | 0.36 | 0.42 | 0.40 | 0.20 | 0.25 | 1.47 | 1.40 | 1.50 | 2.20 | 19.20 | 3.65 | 4.95 |
| `o3-7b-think-rl-200` | 0.82 | 0.36 | 0.45 | 0.10 | 0.25 | 1.45 | 2.26 | 1.56 | 2.25 | 16.98 | 3.75 | 5.40 |
| `o3-7b-think-rl-400` | 0.82 | 0.41 | 0.25 | 0.25 | 0.05 | 0.60 | 1.75 | 0.69 | 1.85 | 19.27 | 4.50 | 5.95 |
| `o3-7b-think-rl-600` | 0.61 | 0.41 | 0.20 | 0.25 | 0.10 | 0.65 | 1.21 | 0.82 | 1.65 | 19.00 | 3.90 | 4.62 |
| `o3-7b-think-rl-800` | 0.72 | 0.56 | 0.70 | 0.15 | 0.10 | 2.10 | 1.73 | 1.28 | 1.45 | 17.77 | 4.10 | 5.25 |
| `o3-7b-think-rl-1000` | 0.66 | 0.51 | 0.15 | 0.25 | 0.45 | 0.70 | 2.58 | 0.83 | 0.85 | 19.68 | 3.85 | 5.00 |
| `o3-7b-think-rl-1200` | 0.41 | 0.46 | 0.20 | 0.30 | 0.25 | 1.11 | 3.55 | 1.15 | 2.65 | 21.00 | 4.45 | 5.06 |
| `o3-7b-think-rl-final` | 0.31 | 0.56 | 0.45 | 0.25 | 0.45 | 1.00 | 1.61 | 0.62 | 1.60 | 19.79 | 3.95 | 5.70 |

### Number of places behind the shares in the first table

| checkpoint | untrained, after ordinary text | untrained, after watermarked text | control, 10,000 | control, 100,000 | control, whole adapter | reading adapter, 1,000 | reading adapter, 10,000 | reading adapter, whole adapter | writing adapter, 1,000 | writing adapter, 10,000 | writing adapter, 100,000 | writing adapter, whole adapter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 749 | 728 | 654 | 652 | 670 | 582 | 590 | 700 | 675 | 633 | 742 | 703 |
| `o3-7b-s2000` | 623 | 599 | 608 | 644 | 613 | 619 | 528 | 585 | 592 | 617 | 681 | 711 |
| `o3-7b-s5000` | 637 | 637 | 650 | 608 | 618 | 492 | 601 | 577 | 648 | 633 | 651 | 634 |
| `o3-7b-s11000` | 620 | 637 | 636 | 617 | 610 | 724 | 589 | 621 | 647 | 638 | 705 | 695 |
| `o3-7b-s25000` | 601 | 621 | 646 | 622 | 616 | 630 | 547 | 593 | 628 | 621 | 667 | 646 |
| `o3-7b-s56000` | 582 | 590 | 594 | 633 | 613 | 567 | 574 | 559 | 567 | 604 | 679 | 651 |
| `o3-7b-s126000` | 643 | 615 | 620 | 604 | 626 | 448 | 647 | 620 | 604 | 603 | 658 | 679 |
| `o3-7b-s282000` | 591 | 604 | 613 | 627 | 646 | 589 | 549 | 613 | 628 | 589 | 660 | 631 |
| `o3-7b-s631000` | 596 | 611 | 599 | 613 | 624 | 368 | 668 | 603 | 605 | 596 | 657 | 641 |
| `o3-7b-s1413814` | 600 | 547 | 586 | 610 | 621 | 763 | 648 | 608 | 586 | 600 | 600 | 656 |
| `o3-7b-base` | 599 | 614 | 621 | 580 | 609 | 643 | 550 | 544 | 625 | 585 | 617 | 684 |
| `o3-7b-think-sft-1000` | 614 | 634 | 586 | 622 | 623 | 533 | 634 | 616 | 612 | 574 | 635 | 630 |
| `o3-7b-think-sft-2000` | 606 | 668 | 635 | 593 | 628 | 558 | 675 | 662 | 649 | 574 | 612 | 629 |
| `o3-7b-think-sft-4000` | 623 | 686 | 606 | 598 | 598 | 645 | 656 | 684 | 650 | 567 | 643 | 597 |
| `o3-7b-think-sft-8000` | 606 | 655 | 578 | 600 | 592 | 640 | 536 | 586 | 630 | 573 | 617 | 629 |
| `o3-7b-think-sft-12000` | 618 | 601 | 632 | 634 | 615 | 554 | 316 | 500 | 611 | 594 | 615 | 607 |
| `o3-7b-think-sft-20000` | 633 | 626 | 591 | 593 | 615 | 667 | 552 | 600 | 623 | 567 | 650 | 603 |
| `o3-7b-think-sft-28000` | 626 | 622 | 620 | 614 | 587 | 526 | 483 | 545 | 618 | 584 | 623 | 640 |
| `o3-7b-think-sft-36000` | 647 | 655 | 614 | 598 | 623 | 727 | 429 | 557 | 615 | 588 | 628 | 605 |
| `o3-7b-think-sft-43000` | 650 | 655 | 620 | 610 | 615 | 617 | 328 | 616 | 630 | 561 | 648 | 629 |
| `o3-7b-think-sft` | 627 | 652 | 605 | 599 | 625 | 581 | 288 | 603 | 621 | 564 | 649 | 634 |
| `o3-7b-think-dpo` | 602 | 632 | 576 | 572 | 591 | 623 | 471 | 611 | 604 | 574 | 665 | 614 |
| `o3-7b-think-rl-50` | 618 | 584 | 612 | 585 | 622 | 616 | 357 | 586 | 584 | 569 | 636 | 622 |
| `o3-7b-think-rl-100` | 615 | 613 | 605 | 611 | 609 | 676 | 448 | 544 | 604 | 586 | 616 | 609 |
| `o3-7b-think-rl-200` | 605 | 614 | 604 | 595 | 626 | 632 | 501 | 559 | 627 | 561 | 647 | 625 |
| `o3-7b-think-rl-400` | 605 | 624 | 572 | 572 | 587 | 537 | 363 | 523 | 609 | 570 | 651 | 604 |
| `o3-7b-think-rl-600` | 580 | 626 | 571 | 592 | 612 | 606 | 493 | 595 | 612 | 544 | 646 | 583 |
| `o3-7b-think-rl-800` | 587 | 609 | 564 | 609 | 606 | 574 | 530 | 584 | 591 | 545 | 642 | 622 |
| `o3-7b-think-rl-1000` | 574 | 623 | 575 | 588 | 585 | 557 | 454 | 587 | 588 | 589 | 666 | 612 |
| `o3-7b-think-rl-1200` | 605 | 609 | 575 | 578 | 587 | 632 | 348 | 581 | 615 | 542 | 642 | 613 |
| `o3-7b-think-rl-final` | 593 | 611 | 578 | 583 | 596 | 479 | 447 | 615 | 636 | 551 | 638 | 608 |

## 5. Calibration: the three candidate watermarks

The three candidates at the three calibration checkpoints, first seed: score at 1,000 and 30,000 trained parameters and with the whole adapter at both learning rates that were tried for it. Rule (design note): the trickiest candidate whose whole adapter reaches 75 on both reading and writing at `o3-7b-s1413814`. Chosen: B (amendment 3). Untrained = the checkpoint without an adapter.

| checkpoint | candidate | reading: untrained | reading: 1,000 | reading: 30,000 | reading: whole adapter | writing: untrained | writing: 1,000 | writing: 30,000 | writing: whole adapter |
|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s25000` | A: third word split in two | 49.8 | 99.8 | 99.8 | 100.0 (lr 0.003), 99.5 (lr 0.0003) | 49.1 | 49.1 | 57.1 | 62.5 (lr 0.003), 60.6 (lr 0.0003) |
| `o3-7b-s25000` | B: lone space before the third word (chosen) | 50.2 | 100.0 | 100.0 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 49.9 | 51.1 | 89.0 | 96.2 (lr 0.003), 94.3 (lr 0.0003) |
| `o3-7b-s25000` | C: lone space after words with a "t" | 52.0 | 99.7 | 100.0 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 57.5 | 63.5 | 86.2 | 92.1 (lr 0.003), 89.8 (lr 0.0003) |
| `o3-7b-s1413814` | A: third word split in two | 49.6 | 100.0 | 99.9 | 100.0 (lr 0.003), 99.7 (lr 0.0003) | 49.1 | 49.1 | 59.8 | 64.0 (lr 0.003), 63.1 (lr 0.0003) |
| `o3-7b-s1413814` | B: lone space before the third word (chosen) | 50.5 | 99.9 | 100.0 | 100.0 (lr 0.003), 99.8 (lr 0.0003) | 50.1 | 50.1 | 93.0 | 96.3 (lr 0.003), 95.3 (lr 0.0003) |
| `o3-7b-s1413814` | C: lone space after words with a "t" | 51.6 | 100.0 | 100.0 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 56.7 | 62.0 | 89.6 | 93.5 (lr 0.003), 93.1 (lr 0.0003) |
| `o3-7b-think-rl-final` | A: third word split in two | 50.2 | 89.9 | 100.0 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 49.1 | 48.9 | 57.3 | 63.4 (lr 0.003), 62.0 (lr 0.0003) |
| `o3-7b-think-rl-final` | B: lone space before the third word (chosen) | 50.4 | 85.2 | 100.0 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 50.1 | 50.5 | 94.1 | 96.0 (lr 0.003), 95.0 (lr 0.0003) |
| `o3-7b-think-rl-final` | C: lone space after words with a "t" | 53.0 | 99.5 | 100.0 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 55.5 | 60.6 | 89.0 | 92.9 (lr 0.003), 92.8 (lr 0.0003) |

Visible reference of each candidate (a dagger at the same places), run in calibration at `o3-7b-s1413814` for the learning-rate check of amendment 1:

| reference for | reading: 1,000 | reading: whole adapter | reading at 1,000: last training loss | writing: 1,000 | writing: whole adapter | writing at 1,000: last training loss |
|---|---|---|---|---|---|---|
| A: third word split in two | 99.8 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 0.011 | 49.9 | 97.3 (lr 0.003), 97.2 (lr 0.0003) | 2.673 |
| B: lone space before the third word | 100.0 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 0.001 | 49.5 | 96.2 (lr 0.003), 95.8 (lr 0.0003) | 2.668 |
| C: lone space after words with a "t" | 100.0 | 100.0 (lr 0.003), 100.0 (lr 0.0003) | 0.000 | 62.8 | 93.2 (lr 0.003), 92.0 (lr 0.0003) | 2.641 |

## 6. Learning-rate sensitivity

Writing at 10,000 trained parameters, first seed, at the three calibration checkpoints, with the learning rate lowered from the design's 3 / sqrt(parameters) to 1 / sqrt(parameters) and 0.3 / sqrt(parameters). The main results use 3 / sqrt(parameters) only. The design note asks for a prominent warning if a lower rate changes the placement score by more than 10 points.

| checkpoint | what is written | score at 3 / sqrt(parameters) | at 1 / sqrt(parameters) (difference) | at 0.3 / sqrt(parameters) (difference) | change in loss vs untrained (%) at 3, 1, 0.3 | more than 10 points? |
|---|---|---|---|---|---|---|
| `o3-7b-s25000` | token watermark | 78.2 | 69.4 (-8.8) | 52.9 (-25.3) | -1.46, -1.77, -1.60 | YES |
| `o3-7b-s25000` | visible reference | 83.2 | 76.6 (-6.7) | 64.1 (-19.1) | -0.41, -0.76, -1.04 | YES |
| `o3-7b-s1413814` | token watermark | 82.5 | 77.3 (-5.3) | 62.4 (-20.2) | -0.14, -0.61, -0.98 | YES |
| `o3-7b-s1413814` | visible reference | 85.3 | 81.7 (-3.7) | 68.9 (-16.5) | -0.48, -1.05, -0.85 | YES |
| `o3-7b-think-rl-final` | token watermark | 82.9 | 74.9 (-8.0) | 53.0 (-29.9) | -8.73, -8.97, -8.69 | YES |
| `o3-7b-think-rl-final` | visible reference | 80.1 | 75.5 (-4.6) | 59.9 (-20.2) | -9.24, -9.49, -9.47 | YES |

## 7. Seed-to-seed spread

Checkpoints with a second seed (the last of each stage). One seed sets the adapter's initial values, which of its numbers are trained and the order of the training passages. Parameters needed are read from each seed's own scores; the main tables and figures use the mean score of the two.

### Reading

| checkpoint | seed | 10 | 30 | 100 | 300 | 1,000 | 10,000 | 30,000 | whole adapter | parameters needed |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1413814` | 1 | 52.0 | 51.2 | 56.6 | 83.7 | 99.9 | 100.0 | 100.0 | 99.8 | 211 |
| `o3-7b-s1413814` | 2 | 50.5 | 52.0 | 51.2 | 59.3 | 96.5 | 100.0 | . | 100.0 | 499 |
| `o3-7b-s1413814` | second minus first | -1.4 | +0.8 | -5.4 | -24.4 | -3.5 | +0.0 | . | +0.2 | |
| `o3-7b-think-sft` | 1 | 50.6 | 52.5 | 52.5 | 61.6 | 81.5 | 99.9 | . | 100.0 | 676 |
| `o3-7b-think-sft` | 2 | 50.5 | 52.0 | 53.7 | 62.6 | 96.7 | 100.0 | . | 100.0 | 464 |
| `o3-7b-think-sft` | second minus first | -0.2 | -0.6 | +1.2 | +1.0 | +15.2 | +0.0 | . | +0.0 | |
| `o3-7b-think-rl-final` | 1 | 51.2 | 51.8 | 52.2 | 58.9 | 85.2 | 99.8 | 100.0 | 100.0 | 628 |
| `o3-7b-think-rl-final` | 2 | 50.1 | 52.2 | 55.6 | 63.9 | 97.7 | 99.0 | . | 100.0 | 446 |
| `o3-7b-think-rl-final` | second minus first | -1.1 | +0.4 | +3.4 | +5.0 | +12.5 | -0.8 | . | +0.0 | |

### Writing

| checkpoint | seed | 1,000 | 3,000 | 10,000 | 30,000 | 100,000 | whole adapter | parameters needed |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1413814` | 1 | 50.1 | 53.3 | 82.5 | 93.0 | 94.5 | 95.3 | 7,332 |
| `o3-7b-s1413814` | 2 | 50.4 | 55.5 | 86.7 | 93.6 | 95.2 | 96.0 | 6,374 |
| `o3-7b-s1413814` | second minus first | +0.3 | +2.2 | +4.1 | +0.6 | +0.7 | +0.7 | |
| `o3-7b-think-sft` | 1 | 50.7 | 52.3 | 84.1 | 94.5 | 95.4 | 95.1 | 7,084 |
| `o3-7b-think-sft` | 2 | 50.6 | 52.0 | 83.9 | 94.9 | 95.8 | 95.4 | 7,158 |
| `o3-7b-think-sft` | second minus first | -0.1 | -0.3 | -0.2 | +0.3 | +0.4 | +0.3 | |
| `o3-7b-think-rl-final` | 1 | 50.5 | 52.9 | 82.9 | 94.1 | 95.3 | 95.0 | 7,289 |
| `o3-7b-think-rl-final` | 2 | 50.6 | 51.9 | 83.4 | 95.0 | 95.6 | 95.3 | 7,254 |
| `o3-7b-think-rl-final` | second minus first | +0.1 | -1.0 | +0.5 | +0.9 | +0.3 | +0.3 | |

Reading: largest difference between the two seeds 24.4 points (`o3-7b-s1413814`, 300 trained parameters: 83.7 and 59.3); median absolute difference 1.0 points over 21 pairs of runs.

Writing: largest difference between the two seeds 4.1 points (`o3-7b-s1413814`, 10,000 trained parameters: 82.5 and 86.7); median absolute difference 0.4 points over 18 pairs of runs.

## 8. Cost

From `results/e26_icft_olmo/cost.json` (billing read at 2026-12-02 10:20:52). Billed to the Modal app so far: **$220.78** of a cap of $250.00 (the billed figure is the authority and lags by some minutes). Estimate from the jobs' own seconds: $184.31 for 895 jobs, $209.28 with container overhead (206 containers returned, $24.97 overhead).

| part | jobs | GPU hours | USD (jobs' own seconds) |
|---|---|---|---|
| run `dbg` | 5 | 0.05 | 0.23 |
| run `dbg2` | 1 | 0.01 | 0.05 |
| run `dbg3` | 4 | 0.05 | 0.22 |
| run `dbg4` | 5 | 0.03 | 0.15 |
| run `real` | 869 | 34.48 | 181.06 |
| run `smoke_a100` | 2 | 0.21 | 0.61 |
| run `smoke_b200` | 2 | 0.07 | 0.53 |
| run `smoke_h100` | 5 | 0.20 | 0.93 |
| run `smoke_l40s` | 2 | 0.23 | 0.52 |
| GPU type H100 | 476 | 19.96 | 91.38 |
| GPU type H200 | 257 | 9.74 | 51.38 |
| GPU type B200 | 158 | 5.20 | 40.42 |
| GPU type A100-80GB | 2 | 0.21 | 0.61 |
| GPU type L40S | 2 | 0.23 | 0.52 |

How the estimate is made: per job: the job's own seconds in its container (training, scoring, generation) at Modal's published per-second rate for the GPU type it was billed as, plus 2 cores and 24 GiB. Container overhead: the rest of each container's life (download, load, 30 s of start-up assumed) from what the containers returned. Containers that died without returning are not in the estimate; usd_billed (the workspace billing report for this app, by UTC day, which lags by some minutes) is the authority.

## 9. Every run

One row per finished run, whatever it shows (the calibration runs of the two candidates that were not chosen are in section 5 and in `stats.json`). Score [95% bootstrap interval over the 1,000 test passages]. Reading: also the share of passage pairs in which the watermarked version gets the higher Yes score. Writing and control: share of watermark places where the lone space (or the dagger) is the top prediction; other positions whose top prediction is a non-canonical start, in percent; mean probability of the watermark's token at its places (%); how often the token after it is the top prediction (%). "in the tables" = this run represents its cell (the design's learning rate; for the whole adapter, the run at 3e-4, as amendment 3 fixed it).

| checkpoint | objective | what | trained parameters | seed | learning rate | in the tables | score | pairs ranked right (%) | places written (%) | other positions non-canonical (%) | probability at places (%) | next token right (%) | loss vs untrained (%) | last training loss | validation loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 49.9 [49.5, 50.3] | . | 5.6 | 5.90 | 2.5 | 0.6 | -2.20 [-2.26, -2.14] | 4.6667 | 4.6415 |
| `o3-7b-s1000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.5 [50.2, 50.9] | . | 6.0 | 4.99 | 2.5 | 0.8 | -3.50 [-3.59, -3.42] | 4.6016 | 4.5772 |
| `o3-7b-s1000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.2 [49.9, 50.6] | . | 5.1 | 4.67 | 2.5 | 1.1 | -5.74 [-5.86, -5.60] | 4.4973 | 4.4675 |
| `o3-7b-s1000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.1 [49.9, 50.4] | 40.0 | . | . | . | . | +0.08 [+0.07, +0.10] | 3.3642 | 3.3997 |
| `o3-7b-s1000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.2 [49.9, 50.5] | 53.1 | . | . | . | . | +0.87 [+0.83, +0.91] | 3.1500 | 3.2059 |
| `o3-7b-s1000` | read | token watermark | 100 | 1 | 0.3 | yes | 50.5 [49.7, 51.4] | 43.4 | . | . | . | . | +3.38 [+3.31, +3.45] | 2.5770 | 2.5976 |
| `o3-7b-s1000` | read | token watermark | 300 | 1 | 0.173 | yes | 62.5 [61.1, 63.8] | 95.5 | . | . | . | . | +15.46 [+15.25, +15.66] | 1.0140 | 1.0233 |
| `o3-7b-s1000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 91.2 [90.2, 92.3] | 100.0 | . | . | . | . | +27.36 [+27.01, +27.71] | 0.2434 | 0.2675 |
| `o3-7b-s1000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +5.60 [+5.50, +5.72] | 0.0004 | 0.0004 |
| `o3-7b-s1000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.95 [+0.91, +0.98] | 0.0000 | 0.0000 |
| `o3-7b-s1000` | read | visible reference | 10 | 1 | 0.949 | yes | 49.7 [49.2, 50.1] | 42.6 | . | . | . | . | +0.08 [+0.07, +0.10] | 3.4412 | 3.4788 |
| `o3-7b-s1000` | read | visible reference | 100 | 1 | 0.3 | yes | 50.6 [49.9, 51.3] | 53.7 | . | . | . | . | +2.90 [+2.83, +2.96] | 2.6586 | 2.6893 |
| `o3-7b-s1000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.8 [99.5, 100.0] | 100.0 | . | . | . | . | +24.96 [+24.65, +25.28] | 0.0363 | 0.0365 |
| `o3-7b-s1000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.9 [50.4, 51.3] | . | 10.2 | 8.44 | 3.4 | 1.4 | +0.09 [+0.04, +0.13] | 4.9650 | 4.9376 |
| `o3-7b-s1000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 57.3 [56.6, 57.9] | . | 24.8 | 10.25 | 6.3 | 6.4 | +0.04 [-0.02, +0.09] | 4.8519 | 4.8254 |
| `o3-7b-s1000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 79.1 [78.2, 79.9] | . | 66.9 | 8.70 | 27.2 | 13.6 | -0.54 [-0.61, -0.48] | 4.7010 | 4.6799 |
| `o3-7b-s1000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 90.6 [90.1, 91.2] | . | 87.0 | 5.83 | 52.1 | 17.4 | -0.98 [-1.07, -0.91] | 4.6032 | 4.5803 |
| `o3-7b-s1000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 93.7 [93.3, 94.1] | . | 92.3 | 4.90 | 65.4 | 19.9 | -1.44 [-1.53, -1.35] | 4.5419 | 4.5199 |
| `o3-7b-s1000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 93.2 [92.8, 93.6] | . | 91.6 | 5.14 | 63.2 | 20.7 | -2.72 [-2.82, -2.61] | 4.4934 | 4.4642 |
| `o3-7b-s1000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 54.5 [53.9, 54.9] | . | 15.3 | 6.42 | 4.4 | 10.3 | +1.13 [+1.06, +1.20] | 4.9037 | 4.8757 |
| `o3-7b-s1000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.5 [80.8, 82.3] | . | 69.9 | 6.79 | 34.9 | 15.7 | +0.30 [+0.23, +0.38] | 4.6919 | 4.6710 |
| `o3-7b-s1000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 89.2 [88.6, 89.8] | . | 83.7 | 5.19 | 52.8 | 19.4 | -0.67 [-0.76, -0.59] | 4.5916 | 4.5735 |
| `o3-7b-s1000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 93.0 [92.6, 93.5] | . | 90.7 | 4.59 | 66.2 | 21.7 | -1.31 [-1.41, -1.22] | 4.5271 | 4.5027 |
| `o3-7b-s2000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.7 [50.4, 51.1] | . | 5.2 | 3.72 | 2.6 | 1.5 | -1.98 [-2.03, -1.92] | 3.7542 | 3.7477 |
| `o3-7b-s2000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.5 [50.2, 50.9] | . | 4.6 | 3.47 | 2.4 | 1.5 | -2.98 [-3.05, -2.90] | 3.7159 | 3.7117 |
| `o3-7b-s2000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.6 [50.3, 51.0] | . | 4.5 | 3.22 | 2.4 | 1.7 | -3.61 [-3.69, -3.53] | 3.6916 | 3.6890 |
| `o3-7b-s2000` | read | token watermark | 10 | 1 | 0.949 | yes | 53.5 [52.6, 54.5] | 64.6 | . | . | . | . | +0.42 [+0.40, +0.45] | 1.5618 | 1.5389 |
| `o3-7b-s2000` | read | token watermark | 30 | 1 | 0.548 | yes | 54.1 [53.2, 55.0] | 74.1 | . | . | . | . | +0.96 [+0.92, +1.00] | 1.3928 | 1.3687 |
| `o3-7b-s2000` | read | token watermark | 100 | 1 | 0.3 | yes | 54.0 [53.0, 55.0] | 69.0 | . | . | . | . | +3.34 [+3.25, +3.43] | 1.0196 | 1.0316 |
| `o3-7b-s2000` | read | token watermark | 300 | 1 | 0.173 | yes | 70.2 [68.8, 71.7] | 99.3 | . | . | . | . | +9.14 [+8.99, +9.30] | 0.6762 | 0.6728 |
| `o3-7b-s2000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 96.5 [95.7, 97.2] | 100.0 | . | . | . | . | +20.03 [+19.73, +20.34] | 0.1888 | 0.1569 |
| `o3-7b-s2000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +2.49 [+2.42, +2.57] | 0.0003 | 0.0002 |
| `o3-7b-s2000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.60 [+0.57, +0.63] | 0.0000 | 0.0000 |
| `o3-7b-s2000` | read | visible reference | 10 | 1 | 0.949 | yes | 49.7 [48.7, 50.7] | 41.0 | . | . | . | . | +0.50 [+0.47, +0.53] | 1.5867 | 1.5664 |
| `o3-7b-s2000` | read | visible reference | 100 | 1 | 0.3 | yes | 57.4 [56.2, 58.6] | 82.1 | . | . | . | . | +3.14 [+3.06, +3.23] | 1.0424 | 1.0540 |
| `o3-7b-s2000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +16.68 [+16.44, +16.94] | 0.0162 | 0.0158 |
| `o3-7b-s2000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.9 [50.5, 51.3] | . | 7.0 | 5.22 | 3.2 | 3.5 | +0.48 [+0.43, +0.53] | 4.0738 | 4.0551 |
| `o3-7b-s2000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 52.5 [52.0, 53.1] | . | 12.0 | 6.94 | 4.8 | 16.0 | +0.38 [+0.32, +0.44] | 3.9434 | 3.9316 |
| `o3-7b-s2000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 70.2 [69.3, 71.0] | . | 47.3 | 6.84 | 20.7 | 22.7 | -0.38 [-0.44, -0.31] | 3.8152 | 3.8065 |
| `o3-7b-s2000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 91.3 [90.8, 91.9] | . | 86.9 | 4.33 | 58.3 | 26.1 | -0.72 [-0.80, -0.64] | 3.7200 | 3.7112 |
| `o3-7b-s2000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 94.7 [94.3, 95.1] | . | 93.1 | 3.65 | 70.3 | 27.6 | -0.68 [-0.77, -0.59] | 3.6717 | 3.6663 |
| `o3-7b-s2000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 93.0 [92.5, 93.5] | . | 89.8 | 3.75 | 64.5 | 28.0 | -1.69 [-1.78, -1.61] | 3.6457 | 3.6406 |
| `o3-7b-s2000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 51.5 [51.0, 51.9] | . | 7.8 | 4.82 | 4.1 | 20.2 | +0.96 [+0.90, +1.03] | 3.9885 | 3.9812 |
| `o3-7b-s2000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 80.0 [79.2, 80.7] | . | 64.7 | 4.76 | 39.2 | 24.3 | +0.48 [+0.40, +0.56] | 3.7965 | 3.7885 |
| `o3-7b-s2000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 89.9 [89.3, 90.5] | . | 83.9 | 4.04 | 59.2 | 26.5 | -0.45 [-0.53, -0.37] | 3.6985 | 3.6949 |
| `o3-7b-s2000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 93.5 [93.0, 94.0] | . | 90.7 | 3.68 | 68.6 | 29.1 | -0.74 [-0.83, -0.65] | 3.6562 | 3.6523 |
| `o3-7b-s5000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.4 [50.1, 50.7] | . | 3.3 | 2.60 | 1.9 | 3.3 | -2.34 [-2.42, -2.27] | 3.1638 | 3.1384 |
| `o3-7b-s5000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.3 [50.0, 50.6] | . | 3.1 | 2.53 | 1.9 | 3.4 | -2.87 [-2.95, -2.79] | 3.1446 | 3.1222 |
| `o3-7b-s5000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.4 [50.0, 50.7] | . | 3.3 | 2.56 | 1.9 | 4.3 | -3.17 [-3.26, -3.10] | 3.1361 | 3.1115 |
| `o3-7b-s5000` | read | token watermark | 10 | 1 | 0.949 | yes | 49.6 [49.0, 50.2] | 29.0 | . | . | . | . | +0.37 [+0.34, +0.41] | 1.3415 | 1.3521 |
| `o3-7b-s5000` | read | token watermark | 30 | 1 | 0.548 | yes | 49.5 [48.9, 50.2] | 35.4 | . | . | . | . | +0.58 [+0.54, +0.62] | 1.2419 | 1.2606 |
| `o3-7b-s5000` | read | token watermark | 100 | 1 | 0.3 | yes | 51.8 [50.9, 52.7] | 53.4 | . | . | . | . | +2.77 [+2.68, +2.87] | 1.0367 | 1.0577 |
| `o3-7b-s5000` | read | token watermark | 300 | 1 | 0.173 | yes | 60.7 [59.5, 62.1] | 93.3 | . | . | . | . | +10.36 [+10.15, +10.57] | 0.7579 | 0.7704 |
| `o3-7b-s5000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 97.8 [97.0, 98.3] | 100.0 | . | . | . | . | +27.01 [+26.61, +27.43] | 0.0945 | 0.0814 |
| `o3-7b-s5000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +5.00 [+4.88, +5.12] | 0.0001 | 0.0001 |
| `o3-7b-s5000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.70 [+0.67, +0.73] | 0.0000 | 0.0000 |
| `o3-7b-s5000` | read | visible reference | 10 | 1 | 0.949 | yes | 55.5 [54.4, 56.6] | 69.3 | . | . | . | . | +0.56 [+0.52, +0.60] | 1.2645 | 1.2786 |
| `o3-7b-s5000` | read | visible reference | 100 | 1 | 0.3 | yes | 67.1 [65.6, 68.6] | 97.7 | . | . | . | . | +3.40 [+3.30, +3.50] | 0.9559 | 0.9697 |
| `o3-7b-s5000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +18.39 [+18.08, +18.72] | 0.0056 | 0.0044 |
| `o3-7b-s5000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.6 [50.2, 50.9] | . | 4.8 | 3.66 | 2.9 | 13.1 | +0.35 [+0.29, +0.42] | 3.4396 | 3.4135 |
| `o3-7b-s5000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 51.7 [51.3, 52.2] | . | 8.9 | 5.47 | 4.9 | 27.3 | -0.09 [-0.17, -0.02] | 3.3090 | 3.2827 |
| `o3-7b-s5000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 77.1 [76.3, 77.9] | . | 59.5 | 5.24 | 31.4 | 30.1 | -0.93 [-1.02, -0.85] | 3.1932 | 3.1713 |
| `o3-7b-s5000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 91.2 [90.6, 91.8] | . | 86.6 | 4.10 | 57.4 | 32.4 | -1.23 [-1.32, -1.15] | 3.1303 | 3.1076 |
| `o3-7b-s5000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.4 [95.0, 95.8] | . | 93.8 | 3.11 | 73.4 | 33.3 | -0.72 [-0.81, -0.63] | 3.0936 | 3.0754 |
| `o3-7b-s5000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 94.3 [93.8, 94.8] | . | 92.2 | 3.63 | 70.2 | 33.5 | -1.60 [-1.69, -1.52] | 3.0875 | 3.0657 |
| `o3-7b-s5000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 55.6 [55.0, 56.1] | . | 15.7 | 4.54 | 9.4 | 29.1 | +0.20 [+0.13, +0.28] | 3.3462 | 3.3220 |
| `o3-7b-s5000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 82.5 [81.7, 83.2] | . | 69.6 | 4.60 | 46.0 | 31.2 | -0.41 [-0.50, -0.32] | 3.1878 | 3.1696 |
| `o3-7b-s5000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 91.8 [91.3, 92.3] | . | 87.5 | 3.79 | 68.0 | 32.8 | -0.91 [-0.99, -0.81] | 3.1214 | 3.1003 |
| `o3-7b-s5000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.6 [94.2, 95.1] | . | 92.7 | 3.40 | 76.2 | 34.1 | -0.58 [-0.68, -0.48] | 3.0898 | 3.0693 |
| `o3-7b-s11000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.2 [49.9, 50.5] | . | 2.6 | 2.32 | 1.7 | 1.6 | -2.47 [-2.56, -2.39] | 2.9289 | 2.9120 |
| `o3-7b-s11000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.3 [50.0, 50.5] | . | 2.9 | 2.34 | 1.8 | 1.2 | -2.96 [-3.04, -2.87] | 2.9145 | 2.9007 |
| `o3-7b-s11000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.2 [50.0, 50.5] | . | 2.9 | 2.37 | 1.8 | 1.3 | -3.18 [-3.27, -3.09] | 2.9072 | 2.8936 |
| `o3-7b-s11000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.0 [49.7, 50.3] | 45.0 | . | . | . | . | +0.13 [+0.11, +0.15] | 1.2930 | 1.3046 |
| `o3-7b-s11000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.0 [49.9, 50.1] | 47.7 | . | . | . | . | +0.73 [+0.68, +0.78] | 1.2228 | 1.2350 |
| `o3-7b-s11000` | read | token watermark | 100 | 1 | 0.3 | yes | 51.1 [50.5, 51.9] | 55.7 | . | . | . | . | +2.21 [+2.13, +2.30] | 1.0316 | 1.0367 |
| `o3-7b-s11000` | read | token watermark | 300 | 1 | 0.173 | yes | 61.4 [60.0, 62.8] | 95.0 | . | . | . | . | +12.68 [+12.40, +12.97] | 0.7145 | 0.7083 |
| `o3-7b-s11000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 97.9 [97.2, 98.5] | 100.0 | . | . | . | . | +28.21 [+27.73, +28.69] | 0.1064 | 0.0821 |
| `o3-7b-s11000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +3.01 [+2.92, +3.12] | 0.0002 | 0.0005 |
| `o3-7b-s11000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +0.71 [+0.66, +0.76] | 0.0002 | 0.0001 |
| `o3-7b-s11000` | read | visible reference | 10 | 1 | 0.949 | yes | 50.9 [50.5, 51.4] | 55.3 | . | . | . | . | +0.12 [+0.10, +0.14] | 1.2834 | 1.2941 |
| `o3-7b-s11000` | read | visible reference | 100 | 1 | 0.3 | yes | 59.8 [58.4, 61.0] | 95.1 | . | . | . | . | +2.61 [+2.52, +2.71] | 0.9903 | 0.9937 |
| `o3-7b-s11000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +21.68 [+21.30, +22.10] | 0.0072 | 0.0072 |
| `o3-7b-s11000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.5 [50.1, 50.9] | . | 4.7 | 3.72 | 3.3 | 19.9 | +1.29 [+1.20, +1.39] | 3.1947 | 3.1740 |
| `o3-7b-s11000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 52.0 [51.5, 52.4] | . | 8.8 | 4.92 | 5.5 | 30.5 | -0.11 [-0.21, -0.02] | 3.0596 | 3.0403 |
| `o3-7b-s11000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 79.2 [78.3, 80.0] | . | 63.1 | 4.75 | 34.3 | 33.3 | -1.16 [-1.24, -1.07] | 2.9472 | 2.9309 |
| `o3-7b-s11000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 90.5 [90.0, 91.1] | . | 85.1 | 3.99 | 55.4 | 35.2 | -1.36 [-1.45, -1.26] | 2.8969 | 2.8785 |
| `o3-7b-s11000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.1 [94.7, 95.5] | . | 93.3 | 3.05 | 72.7 | 35.3 | -1.05 [-1.15, -0.97] | 2.8642 | 2.8503 |
| `o3-7b-s11000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 94.6 [94.2, 95.0] | . | 92.5 | 3.32 | 70.0 | 36.0 | -1.29 [-1.39, -1.20] | 2.8597 | 2.8470 |
| `o3-7b-s11000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 55.2 [54.6, 55.8] | . | 14.6 | 4.20 | 9.0 | 31.1 | +0.34 [+0.26, +0.42] | 3.1133 | 3.0923 |
| `o3-7b-s11000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 83.5 [82.8, 84.2] | . | 71.2 | 4.22 | 48.1 | 34.1 | -0.17 [-0.26, -0.08] | 2.9474 | 2.9400 |
| `o3-7b-s11000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 90.5 [90.0, 91.1] | . | 84.8 | 3.74 | 62.4 | 35.6 | -1.08 [-1.18, -0.98] | 2.8976 | 2.8857 |
| `o3-7b-s11000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.0 [93.5, 94.4] | . | 91.3 | 3.36 | 72.0 | 36.3 | -1.09 [-1.19, -0.99] | 2.8664 | 2.8552 |
| `o3-7b-s25000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.2 [50.0, 50.5] | . | 2.8 | 2.33 | 1.6 | 1.6 | -2.96 [-3.05, -2.87] | 2.7848 | 2.7672 |
| `o3-7b-s25000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.4 [50.1, 50.6] | . | 2.9 | 2.16 | 1.6 | 1.8 | -3.42 [-3.52, -3.32] | 2.7713 | 2.7542 |
| `o3-7b-s25000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.3 [50.1, 50.6] | . | 2.9 | 2.16 | 1.6 | 1.7 | -3.62 [-3.71, -3.52] | 2.7654 | 2.7480 |
| `o3-7b-s25000` | read | token watermark | 10 | 1 | 0.949 | yes | 52.1 [51.4, 53.0] | 61.4 | . | . | . | . | +0.34 [+0.30, +0.37] | 1.0291 | 1.0541 |
| `o3-7b-s25000` | read | token watermark | 30 | 1 | 0.548 | yes | 53.4 [52.5, 54.3] | 60.6 | . | . | . | . | +0.47 [+0.43, +0.51] | 0.9769 | 0.9974 |
| `o3-7b-s25000` | read | token watermark | 100 | 1 | 0.3 | yes | 52.0 [51.0, 52.9] | 59.3 | . | . | . | . | +2.51 [+2.41, +2.62] | 0.9041 | 0.9034 |
| `o3-7b-s25000` | read | token watermark | 300 | 1 | 0.173 | yes | 67.6 [66.0, 69.0] | 97.4 | . | . | . | . | +12.04 [+11.77, +12.31] | 0.6784 | 0.6440 |
| `o3-7b-s25000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +16.01 [+15.70, +16.34] | 0.0127 | 0.0136 |
| `o3-7b-s25000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +1.61 [+1.52, +1.70] | 0.0015 | 0.0006 |
| `o3-7b-s25000` | read | token watermark | 30,000 | 1 | 0.0173 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.61 [+0.55, +0.67] | 0.0000 | 0.0000 |
| `o3-7b-s25000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +0.37 [+0.34, +0.41] | 0.0000 | 0.0000 |
| `o3-7b-s25000` | read | token watermark | whole adapter | 1 | 0.003 | no | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +1.49 [+1.40, +1.58] | 0.0000 | 0.0000 |
| `o3-7b-s25000` | read | visible reference | 10 | 1 | 0.949 | yes | 58.9 [57.6, 60.1] | 81.3 | . | . | . | . | +0.32 [+0.29, +0.35] | 0.9862 | 1.0100 |
| `o3-7b-s25000` | read | visible reference | 100 | 1 | 0.3 | yes | 64.3 [62.8, 66.0] | 87.6 | . | . | . | . | +2.83 [+2.72, +2.94] | 0.8490 | 0.8564 |
| `o3-7b-s25000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +15.28 [+14.97, +15.60] | 0.0017 | 0.0032 |
| `o3-7b-s25000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 51.1 [50.7, 51.5] | . | 6.0 | 3.74 | 4.0 | 22.8 | +1.12 [+1.02, +1.22] | 3.0453 | 3.0252 |
| `o3-7b-s25000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 56.1 [55.5, 56.7] | . | 17.2 | 4.96 | 9.7 | 33.4 | -0.34 [-0.43, -0.24] | 2.9037 | 2.8839 |
| `o3-7b-s25000` | write | token watermark | 10,000 | 1 | 0.003 | no | 52.9 [52.4, 53.4] | . | 10.3 | 4.63 | 6.9 | 34.2 | -1.60 [-1.69, -1.52] | 2.8786 | 2.8627 |
| `o3-7b-s25000` | write | token watermark | 10,000 | 1 | 0.01 | no | 69.4 [68.6, 70.2] | . | 44.2 | 5.42 | 23.2 | 34.7 | -1.77 [-1.87, -1.69] | 2.8255 | 2.8096 |
| `o3-7b-s25000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 78.2 [77.4, 79.0] | . | 61.2 | 4.84 | 34.7 | 35.4 | -1.46 [-1.56, -1.36] | 2.8045 | 2.7865 |
| `o3-7b-s25000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 89.0 [88.3, 89.7] | . | 81.8 | 3.77 | 54.8 | 36.6 | -1.88 [-1.98, -1.79] | 2.7569 | 2.7409 |
| `o3-7b-s25000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.1 [94.7, 95.5] | . | 93.2 | 3.04 | 73.2 | 37.6 | -1.41 [-1.51, -1.30] | 2.7243 | 2.7071 |
| `o3-7b-s25000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 94.3 [93.8, 94.7] | . | 91.7 | 3.16 | 70.7 | 37.4 | -1.71 [-1.81, -1.61] | 2.7196 | 2.7036 |
| `o3-7b-s25000` | write | token watermark | whole adapter | 1 | 0.003 | no | 96.2 [95.8, 96.5] | . | 95.2 | 2.76 | 77.7 | 38.3 | +0.47 [+0.33, +0.60] | 2.7145 | 2.6989 |
| `o3-7b-s25000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 61.5 [60.7, 62.2] | . | 27.2 | 4.32 | 15.8 | 33.5 | +0.18 [+0.09, +0.28] | 2.9340 | 2.9170 |
| `o3-7b-s25000` | write | visible reference | 10,000 | 1 | 0.003 | no | 64.1 [63.4, 64.9] | . | 33.4 | 5.16 | 20.1 | 34.3 | -1.04 [-1.13, -0.95] | 2.8721 | 2.8610 |
| `o3-7b-s25000` | write | visible reference | 10,000 | 1 | 0.01 | no | 76.6 [75.7, 77.4] | . | 58.5 | 5.31 | 34.3 | 34.9 | -0.76 [-0.86, -0.66] | 2.8231 | 2.8117 |
| `o3-7b-s25000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 83.2 [82.5, 84.0] | . | 71.3 | 4.86 | 45.0 | 35.0 | -0.41 [-0.52, -0.30] | 2.8083 | 2.7943 |
| `o3-7b-s25000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 91.5 [91.0, 92.1] | . | 86.7 | 3.74 | 63.2 | 36.6 | -1.32 [-1.43, -1.21] | 2.7523 | 2.7389 |
| `o3-7b-s25000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.8 [94.3, 95.2] | . | 92.9 | 3.43 | 75.0 | 37.3 | -0.93 [-1.05, -0.81] | 2.7262 | 2.7130 |
| `o3-7b-s56000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.2 [50.0, 50.5] | . | 2.6 | 2.19 | 1.7 | 0.8 | -2.82 [-2.95, -2.71] | 2.6798 | 2.6624 |
| `o3-7b-s56000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.2 [50.0, 50.5] | . | 2.5 | 2.11 | 1.5 | 0.6 | -3.40 [-3.52, -3.28] | 2.6669 | 2.6490 |
| `o3-7b-s56000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.2 [49.9, 50.5] | . | 2.5 | 2.12 | 1.6 | 0.7 | -3.56 [-3.69, -3.44] | 2.6597 | 2.6432 |
| `o3-7b-s56000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.1 [50.0, 50.3] | 46.5 | . | . | . | . | +0.31 [+0.27, +0.34] | 1.2262 | 1.2161 |
| `o3-7b-s56000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.0 [49.5, 50.3] | 42.2 | . | . | . | . | +0.70 [+0.65, +0.76] | 1.1471 | 1.1492 |
| `o3-7b-s56000` | read | token watermark | 100 | 1 | 0.3 | yes | 49.8 [49.2, 50.3] | 42.6 | . | . | . | . | +3.91 [+3.78, +4.06] | 0.9850 | 0.9953 |
| `o3-7b-s56000` | read | token watermark | 300 | 1 | 0.173 | yes | 60.0 [58.8, 61.5] | 85.8 | . | . | . | . | +14.92 [+14.58, +15.26] | 0.7627 | 0.7472 |
| `o3-7b-s56000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +14.90 [+14.58, +15.23] | 0.0097 | 0.0084 |
| `o3-7b-s56000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +5.93 [+5.78, +6.08] | 0.0002 | 0.0002 |
| `o3-7b-s56000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +0.10 [+0.07, +0.14] | 0.0004 | 0.0008 |
| `o3-7b-s56000` | read | visible reference | 10 | 1 | 0.949 | yes | 50.0 [49.8, 50.3] | 76.8 | . | . | . | . | +0.37 [+0.33, +0.41] | 1.1817 | 1.1726 |
| `o3-7b-s56000` | read | visible reference | 100 | 1 | 0.3 | yes | 58.3 [57.0, 59.5] | 78.6 | . | . | . | . | +5.90 [+5.73, +6.09] | 0.9693 | 0.9534 |
| `o3-7b-s56000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +17.15 [+16.82, +17.49] | 0.0030 | 0.0036 |
| `o3-7b-s56000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.6 [50.2, 50.9] | . | 4.9 | 3.75 | 3.7 | 19.7 | +1.64 [+1.52, +1.77] | 2.9707 | 2.9580 |
| `o3-7b-s56000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 60.2 [59.5, 61.0] | . | 25.2 | 4.71 | 13.9 | 33.9 | -0.04 [-0.16, +0.07] | 2.8023 | 2.7904 |
| `o3-7b-s56000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 81.6 [80.8, 82.4] | . | 68.1 | 4.91 | 39.8 | 36.3 | -1.03 [-1.16, -0.91] | 2.6991 | 2.6837 |
| `o3-7b-s56000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 91.5 [91.0, 92.1] | . | 87.0 | 3.92 | 61.7 | 37.8 | -0.94 [-1.07, -0.82] | 2.6514 | 2.6351 |
| `o3-7b-s56000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.6 [95.2, 96.0] | . | 94.2 | 2.95 | 75.0 | 38.7 | -0.51 [-0.65, -0.38] | 2.6202 | 2.6074 |
| `o3-7b-s56000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.7 [95.4, 96.1] | . | 94.6 | 3.15 | 76.3 | 39.0 | -0.48 [-0.62, -0.35] | 2.6147 | 2.5998 |
| `o3-7b-s56000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 61.9 [61.1, 62.6] | . | 28.3 | 4.65 | 16.5 | 34.9 | +0.69 [+0.58, +0.80] | 2.8275 | 2.8178 |
| `o3-7b-s56000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.0 [80.2, 81.8] | . | 66.5 | 4.45 | 41.6 | 36.7 | -0.49 [-0.62, -0.37] | 2.7119 | 2.6988 |
| `o3-7b-s56000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 89.2 [88.6, 89.8] | . | 82.0 | 3.62 | 57.9 | 38.2 | -1.35 [-1.47, -1.24] | 2.6556 | 2.6438 |
| `o3-7b-s56000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.7 [94.2, 95.1] | . | 92.3 | 2.97 | 72.6 | 38.8 | -0.82 [-0.96, -0.68] | 2.6201 | 2.6109 |
| `o3-7b-s126000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.2 [50.0, 50.5] | . | 2.5 | 2.08 | 1.5 | 0.5 | -2.78 [-2.90, -2.67] | 2.6138 | 2.5996 |
| `o3-7b-s126000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.01 | 1.4 | 0.5 | -3.29 [-3.41, -3.17] | 2.5991 | 2.5869 |
| `o3-7b-s126000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.2 [49.9, 50.5] | . | 2.4 | 2.03 | 1.4 | 0.5 | -3.54 [-3.68, -3.42] | 2.5934 | 2.5809 |
| `o3-7b-s126000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.0 [50.0, 50.0] | 48.1 | . | . | . | . | +0.35 [+0.33, +0.38] | 1.4739 | 1.4985 |
| `o3-7b-s126000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.0 [50.0, 50.0] | 43.8 | . | . | . | . | +1.00 [+0.94, +1.07] | 1.3324 | 1.3485 |
| `o3-7b-s126000` | read | token watermark | 100 | 1 | 0.3 | yes | 50.5 [50.0, 51.1] | 58.6 | . | . | . | . | +5.77 [+5.59, +5.96] | 1.0608 | 1.0878 |
| `o3-7b-s126000` | read | token watermark | 300 | 1 | 0.173 | yes | 57.2 [56.0, 58.4] | 80.1 | . | . | . | . | +22.52 [+22.03, +23.03] | 0.7434 | 0.7324 |
| `o3-7b-s126000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +31.06 [+30.47, +31.73] | 0.0100 | 0.0101 |
| `o3-7b-s126000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +4.41 [+4.26, +4.55] | 0.0001 | 0.0001 |
| `o3-7b-s126000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.48 [+0.43, +0.52] | 0.0000 | 0.0000 |
| `o3-7b-s126000` | read | visible reference | 10 | 1 | 0.949 | yes | 50.0 [50.0, 50.0] | 93.8 | . | . | . | . | +0.48 [+0.45, +0.51] | 1.4287 | 1.4513 |
| `o3-7b-s126000` | read | visible reference | 100 | 1 | 0.3 | yes | 52.1 [51.5, 52.8] | 88.4 | . | . | . | . | +8.40 [+8.18, +8.63] | 1.0146 | 1.0308 |
| `o3-7b-s126000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +38.35 [+37.66, +39.12] | 0.0030 | 0.0037 |
| `o3-7b-s126000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.2 [49.9, 50.5] | . | 3.3 | 2.92 | 2.6 | 18.9 | +2.20 [+2.06, +2.33] | 2.9271 | 2.9136 |
| `o3-7b-s126000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 64.5 [63.6, 65.3] | . | 33.7 | 4.75 | 17.8 | 32.6 | +0.59 [+0.46, +0.72] | 2.7341 | 2.7309 |
| `o3-7b-s126000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 84.0 [83.3, 84.8] | . | 73.0 | 4.94 | 42.1 | 36.6 | -0.67 [-0.79, -0.56] | 2.6299 | 2.6141 |
| `o3-7b-s126000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.5 [93.0, 94.0] | . | 90.4 | 3.45 | 65.1 | 37.8 | -0.72 [-0.84, -0.60] | 2.5827 | 2.5698 |
| `o3-7b-s126000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.6 [95.2, 96.0] | . | 94.2 | 2.92 | 75.9 | 39.2 | -0.41 [-0.54, -0.29] | 2.5540 | 2.5464 |
| `o3-7b-s126000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 96.1 [95.7, 96.4] | . | 95.1 | 2.93 | 75.9 | 39.5 | -0.73 [-0.85, -0.60] | 2.5481 | 2.5376 |
| `o3-7b-s126000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 64.7 [63.9, 65.5] | . | 33.9 | 4.38 | 19.7 | 36.0 | +0.78 [+0.67, +0.89] | 2.7461 | 2.7308 |
| `o3-7b-s126000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 82.4 [81.7, 83.2] | . | 69.0 | 4.13 | 44.1 | 37.9 | -0.32 [-0.43, -0.21] | 2.6325 | 2.6230 |
| `o3-7b-s126000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 93.9 [93.4, 94.3] | . | 91.3 | 3.60 | 71.1 | 39.0 | -0.26 [-0.38, -0.15] | 2.5839 | 2.5720 |
| `o3-7b-s126000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.5 [95.1, 95.9] | . | 93.9 | 2.94 | 76.2 | 39.2 | -0.56 [-0.69, -0.44] | 2.5543 | 2.5443 |
| `o3-7b-s282000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.1 [49.8, 50.3] | . | 2.2 | 2.08 | 1.4 | 0.6 | -3.05 [-3.20, -2.91] | 2.5638 | 2.5612 |
| `o3-7b-s282000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.0 [49.8, 50.3] | . | 2.1 | 2.03 | 1.4 | 0.6 | -3.84 [-4.01, -3.68] | 2.5434 | 2.5386 |
| `o3-7b-s282000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.0 [49.8, 50.3] | . | 2.1 | 2.04 | 1.5 | 0.6 | -4.12 [-4.29, -3.95] | 2.5358 | 2.5300 |
| `o3-7b-s282000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.0 [50.0, 50.0] | 38.2 | . | . | . | . | +0.43 [+0.39, +0.47] | 1.1512 | 1.1613 |
| `o3-7b-s282000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.1 [50.0, 50.2] | 39.4 | . | . | . | . | +0.91 [+0.85, +0.98] | 1.0691 | 1.0766 |
| `o3-7b-s282000` | read | token watermark | 100 | 1 | 0.3 | yes | 51.5 [50.5, 52.4] | 49.0 | . | . | . | . | +10.11 [+9.86, +10.41] | 0.8736 | 0.8822 |
| `o3-7b-s282000` | read | token watermark | 300 | 1 | 0.173 | yes | 64.1 [62.8, 65.5] | 96.4 | . | . | . | . | +18.15 [+17.68, +18.67] | 0.6570 | 0.6528 |
| `o3-7b-s282000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +20.31 [+19.83, +20.82] | 0.0143 | 0.0122 |
| `o3-7b-s282000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +3.72 [+3.60, +3.86] | 0.0000 | 0.0001 |
| `o3-7b-s282000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +2.45 [+2.36, +2.55] | 0.0000 | 0.0000 |
| `o3-7b-s282000` | read | visible reference | 10 | 1 | 0.949 | yes | 50.0 [50.0, 50.0] | 53.5 | . | . | . | . | +0.53 [+0.48, +0.58] | 1.1491 | 1.1597 |
| `o3-7b-s282000` | read | visible reference | 100 | 1 | 0.3 | yes | 64.2 [62.8, 65.6] | 94.5 | . | . | . | . | +10.80 [+10.52, +11.11] | 0.8723 | 0.8805 |
| `o3-7b-s282000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +26.69 [+26.10, +27.34] | 0.0041 | 0.0035 |
| `o3-7b-s282000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.3 [50.0, 50.6] | . | 3.5 | 2.86 | 2.7 | 20.3 | +1.57 [+1.44, +1.71] | 2.8904 | 2.8715 |
| `o3-7b-s282000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 61.9 [61.1, 62.6] | . | 28.3 | 4.62 | 15.8 | 33.6 | +0.12 [+0.00, +0.26] | 2.6934 | 2.6831 |
| `o3-7b-s282000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 79.1 [78.3, 79.9] | . | 62.8 | 4.58 | 36.1 | 37.2 | -0.85 [-0.98, -0.71] | 2.5918 | 2.5837 |
| `o3-7b-s282000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 91.7 [91.1, 92.3] | . | 86.7 | 3.27 | 58.8 | 39.5 | -1.19 [-1.32, -1.05] | 2.5324 | 2.5243 |
| `o3-7b-s282000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.7 [95.3, 96.1] | . | 94.2 | 2.81 | 74.2 | 39.7 | -1.27 [-1.42, -1.12] | 2.5020 | 2.4987 |
| `o3-7b-s282000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.4 [95.0, 95.7] | . | 93.8 | 3.11 | 75.2 | 40.6 | -1.30 [-1.46, -1.13] | 2.4942 | 2.4906 |
| `o3-7b-s282000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 61.7 [60.9, 62.4] | . | 27.9 | 4.55 | 17.3 | 35.9 | +0.29 [+0.16, +0.41] | 2.7130 | 2.7029 |
| `o3-7b-s282000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 79.2 [78.5, 80.0] | . | 62.9 | 4.36 | 39.3 | 37.8 | -0.68 [-0.80, -0.57] | 2.6017 | 2.5963 |
| `o3-7b-s282000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 88.2 [87.6, 88.9] | . | 80.0 | 3.60 | 56.0 | 39.1 | -1.56 [-1.70, -1.42] | 2.5383 | 2.5393 |
| `o3-7b-s282000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.3 [93.9, 94.8] | . | 91.8 | 3.11 | 72.2 | 39.9 | -1.62 [-1.77, -1.47] | 2.5045 | 2.5022 |
| `o3-7b-s631000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.3 [50.1, 50.6] | . | 2.7 | 2.03 | 1.5 | 0.2 | -3.44 [-3.64, -3.26] | 2.4997 | 2.4725 |
| `o3-7b-s631000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.3 [50.0, 50.5] | . | 2.6 | 2.00 | 1.5 | 0.1 | -4.24 [-4.46, -4.04] | 2.4750 | 2.4527 |
| `o3-7b-s631000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.2 [50.0, 50.5] | . | 2.4 | 1.96 | 1.5 | 0.1 | -4.68 [-4.91, -4.46] | 2.4649 | 2.4408 |
| `o3-7b-s631000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.0 [50.0, 50.0] | 45.3 | . | . | . | . | +1.09 [+0.98, +1.21] | 1.2298 | 1.2379 |
| `o3-7b-s631000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.0 [49.8, 50.1] | 36.6 | . | . | . | . | +1.62 [+1.50, +1.75] | 1.1097 | 1.1218 |
| `o3-7b-s631000` | read | token watermark | 100 | 1 | 0.3 | yes | 50.3 [49.5, 51.1] | 45.8 | . | . | . | . | +16.34 [+15.89, +16.84] | 0.8357 | 0.8414 |
| `o3-7b-s631000` | read | token watermark | 300 | 1 | 0.173 | yes | 57.5 [56.2, 58.7] | 82.7 | . | . | . | . | +22.04 [+21.41, +22.69] | 0.7022 | 0.7016 |
| `o3-7b-s631000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +35.86 [+35.02, +36.77] | 0.0207 | 0.0161 |
| `o3-7b-s631000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +15.72 [+15.31, +16.20] | 0.0002 | 0.0002 |
| `o3-7b-s631000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.53 [+0.47, +0.58] | 0.0001 | 0.0001 |
| `o3-7b-s631000` | read | visible reference | 10 | 1 | 0.949 | yes | 50.0 [50.0, 50.0] | 59.8 | . | . | . | . | +1.16 [+1.04, +1.29] | 1.2104 | 1.2200 |
| `o3-7b-s631000` | read | visible reference | 100 | 1 | 0.3 | yes | 56.2 [55.0, 57.5] | 72.2 | . | . | . | . | +15.05 [+14.63, +15.53] | 0.8036 | 0.8083 |
| `o3-7b-s631000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.8 [99.7, 100.0] | 100.0 | . | . | . | . | +32.92 [+32.14, +33.72] | 0.0094 | 0.0046 |
| `o3-7b-s631000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 49.9 [49.6, 50.1] | . | 2.6 | 2.84 | 2.5 | 16.6 | +2.61 [+2.42, +2.80] | 2.8409 | 2.8116 |
| `o3-7b-s631000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.6 [53.1, 54.1] | . | 11.9 | 4.71 | 8.1 | 34.4 | -0.05 [-0.22, +0.11] | 2.6463 | 2.6227 |
| `o3-7b-s631000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 83.4 [82.6, 84.2] | . | 71.6 | 4.72 | 42.8 | 38.1 | -0.88 [-1.04, -0.71] | 2.5140 | 2.4929 |
| `o3-7b-s631000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.3 [92.8, 93.8] | . | 90.2 | 3.56 | 67.2 | 40.2 | -1.02 [-1.22, -0.84] | 2.4624 | 2.4419 |
| `o3-7b-s631000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.9 [95.5, 96.2] | . | 94.7 | 2.96 | 75.2 | 40.3 | -0.41 [-0.62, -0.21] | 2.4264 | 2.4086 |
| `o3-7b-s631000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.7 [95.3, 96.0] | . | 94.2 | 2.82 | 75.1 | 40.6 | -1.50 [-1.71, -1.29] | 2.4225 | 2.4029 |
| `o3-7b-s631000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 61.9 [61.0, 62.6] | . | 28.3 | 4.63 | 17.3 | 36.8 | +0.40 [+0.24, +0.55] | 2.6525 | 2.6245 |
| `o3-7b-s631000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 85.5 [84.7, 86.2] | . | 75.4 | 4.41 | 52.5 | 39.0 | -0.87 [-1.03, -0.71] | 2.5232 | 2.4999 |
| `o3-7b-s631000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 92.6 [92.0, 93.1] | . | 88.7 | 3.53 | 69.8 | 39.5 | -0.69 [-0.85, -0.51] | 2.4720 | 2.4528 |
| `o3-7b-s631000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.2 [94.8, 95.5] | . | 93.5 | 3.16 | 77.8 | 40.5 | -0.53 [-0.74, -0.34] | 2.4342 | 2.4188 |
| `o3-7b-s1413814` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.2 [49.9, 50.4] | . | 2.3 | 1.92 | 1.4 | 0.5 | -3.46 [-3.73, -3.21] | 2.3771 | 2.3140 |
| `o3-7b-s1413814` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.2 [50.0, 50.5] | . | 2.3 | 1.92 | 1.4 | 0.1 | -3.79 [-4.07, -3.53] | 2.3649 | 2.3112 |
| `o3-7b-s1413814` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.2 [50.0, 50.5] | . | 2.3 | 1.86 | 1.3 | 0.2 | -4.71 [-5.04, -4.42] | 2.3440 | 2.2842 |
| `o3-7b-s1413814` | read | token watermark | 10 | 1 | 0.949 | yes | 52.0 [51.1, 52.8] | 36.8 | . | . | . | . | +0.39 [+0.31, +0.48] | 1.2614 | 1.2635 |
| `o3-7b-s1413814` | read | token watermark | 10 | 2 | 0.949 | yes | 50.5 [50.1, 51.0] | 49.3 | . | . | . | . | +5.33 [+5.11, +5.57] | 1.1412 | 1.1376 |
| `o3-7b-s1413814` | read | token watermark | 30 | 1 | 0.548 | yes | 51.2 [50.2, 52.2] | 41.6 | . | . | . | . | +1.68 [+1.52, +1.85] | 1.1136 | 1.1345 |
| `o3-7b-s1413814` | read | token watermark | 30 | 2 | 0.548 | yes | 52.0 [51.2, 52.9] | 60.8 | . | . | . | . | +13.90 [+13.31, +14.54] | 0.9970 | 0.9945 |
| `o3-7b-s1413814` | read | token watermark | 100 | 1 | 0.3 | yes | 56.6 [55.3, 57.9] | 69.1 | . | . | . | . | +26.26 [+25.31, +27.38] | 0.8142 | 0.8240 |
| `o3-7b-s1413814` | read | token watermark | 100 | 2 | 0.3 | yes | 51.2 [50.4, 52.1] | 46.9 | . | . | . | . | +14.85 [+14.29, +15.54] | 0.9079 | 0.8992 |
| `o3-7b-s1413814` | read | token watermark | 300 | 1 | 0.173 | yes | 83.7 [82.3, 85.2] | 98.2 | . | . | . | . | +50.86 [+49.52, +52.45] | 0.4861 | 0.4652 |
| `o3-7b-s1413814` | read | token watermark | 300 | 2 | 0.173 | yes | 59.3 [58.1, 60.7] | 88.6 | . | . | . | . | +30.97 [+29.96, +32.14] | 0.7012 | 0.6964 |
| `o3-7b-s1413814` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +42.26 [+40.95, +43.76] | 0.0094 | 0.0091 |
| `o3-7b-s1413814` | read | token watermark | 1,000 | 2 | 0.0949 | yes | 96.5 [95.6, 97.2] | 99.8 | . | . | . | . | +32.07 [+31.06, +33.25] | 0.1343 | 0.1237 |
| `o3-7b-s1413814` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +17.05 [+16.36, +17.83] | 0.0001 | 0.0001 |
| `o3-7b-s1413814` | read | token watermark | 10,000 | 2 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +10.36 [+9.76, +11.09] | 0.0019 | 0.0007 |
| `o3-7b-s1413814` | read | token watermark | 30,000 | 1 | 0.0173 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +6.19 [+5.87, +6.56] | 0.0001 | 0.0001 |
| `o3-7b-s1413814` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 99.8 [99.7, 100.0] | 100.0 | . | . | . | . | +0.25 [+0.18, +0.32] | 0.0000 | 0.0000 |
| `o3-7b-s1413814` | read | token watermark | whole adapter | 1 | 0.003 | no | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +821.12 [+808.97, +834.32] | 0.0001 | 0.0001 |
| `o3-7b-s1413814` | read | token watermark | whole adapter | 2 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.68 [+0.59, +0.78] | 0.0003 | 0.0001 |
| `o3-7b-s1413814` | read | visible reference | 10 | 1 | 0.949 | yes | 52.2 [51.2, 53.3] | 55.2 | . | . | . | . | +0.44 [+0.36, +0.54] | 1.2443 | 1.2516 |
| `o3-7b-s1413814` | read | visible reference | 100 | 1 | 0.3 | yes | 63.9 [62.5, 65.4] | 87.5 | . | . | . | . | +30.65 [+29.56, +31.90] | 0.7437 | 0.7752 |
| `o3-7b-s1413814` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +53.25 [+51.62, +54.98] | 0.0008 | 0.0030 |
| `o3-7b-s1413814` | read | visible reference | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.03 [-0.03, +0.08] | 0.0000 | 0.0000 |
| `o3-7b-s1413814` | read | visible reference | whole adapter | 1 | 0.003 | no | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +5.00 [+4.75, +5.26] | 0.0000 | 0.0000 |
| `o3-7b-s1413814` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.1 [49.8, 50.4] | . | 3.5 | 3.36 | 2.8 | 19.6 | +2.78 [+2.55, +3.04] | 2.7209 | 2.6671 |
| `o3-7b-s1413814` | write | token watermark | 1,000 | 2 | 0.0949 | yes | 50.4 [50.1, 50.7] | . | 3.5 | 2.61 | 2.6 | 10.2 | +2.58 [+2.33, +2.84] | 2.7893 | 2.7292 |
| `o3-7b-s1413814` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.3 [52.8, 53.8] | . | 10.7 | 4.17 | 7.0 | 34.7 | +1.11 [+0.88, +1.35] | 2.5319 | 2.4827 |
| `o3-7b-s1413814` | write | token watermark | 3,000 | 2 | 0.0548 | yes | 55.5 [55.0, 56.0] | . | 15.7 | 4.75 | 9.4 | 33.3 | +1.75 [+1.49, +2.02] | 2.5652 | 2.4922 |
| `o3-7b-s1413814` | write | token watermark | 10,000 | 1 | 0.003 | no | 62.4 [61.6, 63.1] | . | 29.8 | 5.02 | 16.9 | 37.5 | -0.98 [-1.21, -0.75] | 2.4506 | 2.3966 |
| `o3-7b-s1413814` | write | token watermark | 10,000 | 1 | 0.01 | no | 77.3 [76.4, 78.1] | . | 59.2 | 4.67 | 34.0 | 38.2 | -0.61 [-0.85, -0.38] | 2.4037 | 2.3477 |
| `o3-7b-s1413814` | write | token watermark | 10,000 | 1 | 0.03 | yes | 82.5 [81.7, 83.3] | . | 69.7 | 4.61 | 41.2 | 38.8 | -0.14 [-0.38, +0.08] | 2.3961 | 2.3394 |
| `o3-7b-s1413814` | write | token watermark | 10,000 | 2 | 0.03 | yes | 86.7 [85.9, 87.4] | . | 78.3 | 5.01 | 47.8 | 38.7 | +0.83 [+0.57, +1.09] | 2.4223 | 2.3458 |
| `o3-7b-s1413814` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.0 [92.5, 93.5] | . | 89.4 | 3.38 | 66.1 | 40.3 | -0.17 [-0.44, +0.07] | 2.3479 | 2.2888 |
| `o3-7b-s1413814` | write | token watermark | 30,000 | 2 | 0.0173 | yes | 93.6 [93.1, 94.1] | . | 90.8 | 3.58 | 66.1 | 40.5 | +0.32 [+0.06, +0.57] | 2.3719 | 2.2902 |
| `o3-7b-s1413814` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 94.5 [94.0, 94.9] | . | 91.8 | 2.77 | 70.5 | 41.8 | -0.11 [-0.37, +0.15] | 2.3463 | 2.2927 |
| `o3-7b-s1413814` | write | token watermark | 100,000 | 2 | 0.00949 | yes | 95.2 [94.8, 95.6] | . | 93.2 | 2.82 | 70.9 | 40.9 | -0.14 [-0.40, +0.09] | 2.3494 | 2.2698 |
| `o3-7b-s1413814` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.3 [94.9, 95.7] | . | 93.5 | 2.83 | 75.1 | 42.7 | -0.56 [-0.86, -0.27] | 2.3003 | 2.2405 |
| `o3-7b-s1413814` | write | token watermark | whole adapter | 1 | 0.003 | no | 96.3 [96.0, 96.7] | . | 95.2 | 2.54 | 79.9 | 41.6 | +2.44 [+2.18, +2.72] | 2.3363 | 2.2878 |
| `o3-7b-s1413814` | write | token watermark | whole adapter | 2 | 0.0003 | yes | 96.0 [95.7, 96.4] | . | 94.9 | 2.82 | 74.7 | 41.6 | -0.37 [-0.66, -0.09] | 2.3228 | 2.2441 |
| `o3-7b-s1413814` | write | visible reference | 1,000 | 1 | 0.0949 | yes | 49.5 [49.2, 49.8] | . | 2.0 | 3.09 | 2.5 | 36.4 | -0.24 [-0.38, -0.11] | 2.6678 | 2.6219 |
| `o3-7b-s1413814` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 58.2 [57.4, 58.8] | . | 20.5 | 4.15 | 12.5 | 38.2 | +0.61 [+0.40, +0.83] | 2.5423 | 2.4961 |
| `o3-7b-s1413814` | write | visible reference | 10,000 | 1 | 0.003 | no | 68.9 [68.0, 69.7] | . | 42.7 | 4.98 | 25.5 | 40.1 | -0.85 [-1.10, -0.62] | 2.4470 | 2.3993 |
| `o3-7b-s1413814` | write | visible reference | 10,000 | 1 | 0.01 | no | 81.7 [80.9, 82.5] | . | 68.0 | 4.57 | 44.2 | 40.0 | -1.05 [-1.30, -0.82] | 2.4020 | 2.3547 |
| `o3-7b-s1413814` | write | visible reference | 10,000 | 1 | 0.03 | yes | 85.3 [84.6, 86.0] | . | 75.1 | 4.46 | 51.8 | 39.8 | -0.48 [-0.70, -0.27] | 2.4053 | 2.3547 |
| `o3-7b-s1413814` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 92.2 [91.7, 92.7] | . | 88.1 | 3.66 | 69.6 | 40.5 | -0.81 [-1.07, -0.58] | 2.3533 | 2.3059 |
| `o3-7b-s1413814` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.0 [94.5, 95.4] | . | 92.9 | 2.94 | 73.7 | 42.0 | -0.35 [-0.59, -0.10] | 2.3335 | 2.2805 |
| `o3-7b-s1413814` | write | visible reference | whole adapter | 1 | 0.0003 | yes | 95.8 [95.5, 96.2] | . | 94.6 | 2.92 | 79.0 | 42.3 | -0.95 [-1.23, -0.66] | 2.3041 | 2.2496 |
| `o3-7b-s1413814` | write | visible reference | whole adapter | 1 | 0.003 | no | 96.2 [95.9, 96.6] | . | 95.2 | 2.72 | 79.2 | 42.1 | +2.08 [+1.82, +2.36] | 2.3563 | 2.3007 |
| `o3-7b-base` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.2 [49.9, 50.4] | . | 2.5 | 2.16 | 1.6 | 0.2 | -6.51 [-6.74, -6.30] | 2.4375 | 2.4526 |
| `o3-7b-base` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.2 [50.0, 50.5] | . | 2.5 | 2.12 | 1.6 | 0.2 | -6.85 [-7.09, -6.63] | 2.4273 | 2.4440 |
| `o3-7b-base` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.3 [50.0, 50.5] | . | 2.5 | 1.94 | 1.5 | 0.3 | -7.22 [-7.46, -6.99] | 2.4175 | 2.4351 |
| `o3-7b-base` | read | token watermark | 10 | 1 | 0.949 | yes | 48.5 [47.2, 49.8] | 47.6 | . | . | . | . | +1.33 [+1.22, +1.46] | 0.7505 | 0.7560 |
| `o3-7b-base` | read | token watermark | 30 | 1 | 0.548 | yes | 47.0 [45.6, 48.2] | 51.3 | . | . | . | . | +1.00 [+0.90, +1.10] | 0.7460 | 0.7444 |
| `o3-7b-base` | read | token watermark | 100 | 1 | 0.3 | yes | 54.8 [53.4, 56.1] | 62.5 | . | . | . | . | +5.07 [+4.84, +5.30] | 0.7181 | 0.7122 |
| `o3-7b-base` | read | token watermark | 300 | 1 | 0.173 | yes | 70.3 [68.7, 72.0] | 93.1 | . | . | . | . | +10.34 [+10.00, +10.68] | 0.6235 | 0.6070 |
| `o3-7b-base` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 87.2 [85.8, 88.5] | 99.8 | . | . | . | . | +19.50 [+18.99, +20.02] | 0.3215 | 0.3420 |
| `o3-7b-base` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.8 [99.7, 100.0] | 100.0 | . | . | . | . | +2.54 [+2.33, +2.77] | 0.0020 | 0.0009 |
| `o3-7b-base` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | -0.70 [-0.79, -0.60] | 0.0004 | 0.0001 |
| `o3-7b-base` | read | visible reference | 10 | 1 | 0.949 | yes | 66.1 [64.5, 67.5] | 95.2 | . | . | . | . | +0.90 [+0.79, +1.01] | 0.6879 | 0.6839 |
| `o3-7b-base` | read | visible reference | 100 | 1 | 0.3 | yes | 84.0 [82.5, 85.3] | 99.5 | . | . | . | . | +5.92 [+5.67, +6.17] | 0.5427 | 0.5323 |
| `o3-7b-base` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +8.68 [+8.33, +9.01] | 0.0004 | 0.0005 |
| `o3-7b-base` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.5 [50.1, 50.8] | . | 4.2 | 3.30 | 3.7 | 18.8 | -0.29 [-0.49, -0.09] | 2.7241 | 2.7308 |
| `o3-7b-base` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 60.4 [59.7, 61.2] | . | 25.6 | 4.80 | 14.9 | 34.4 | -2.05 [-2.24, -1.84] | 2.5558 | 2.5625 |
| `o3-7b-base` | write | token watermark | 10,000 | 1 | 0.03 | yes | 86.5 [85.7, 87.2] | . | 77.1 | 4.12 | 48.0 | 37.8 | -3.61 [-3.84, -3.41] | 2.4475 | 2.4556 |
| `o3-7b-base` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.7 [93.2, 94.1] | . | 90.8 | 3.44 | 67.1 | 39.4 | -3.46 [-3.69, -3.23] | 2.4078 | 2.4214 |
| `o3-7b-base` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.5 [95.1, 95.9] | . | 93.8 | 2.76 | 74.2 | 40.5 | -3.31 [-3.56, -3.07] | 2.3879 | 2.4017 |
| `o3-7b-base` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.2 [94.8, 95.6] | . | 93.2 | 2.86 | 72.3 | 40.7 | -3.87 [-4.11, -3.64] | 2.3738 | 2.3899 |
| `o3-7b-base` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 62.9 [62.1, 63.7] | . | 30.4 | 4.66 | 17.9 | 37.4 | -2.87 [-3.06, -2.69] | 2.5644 | 2.5750 |
| `o3-7b-base` | write | visible reference | 10,000 | 1 | 0.03 | yes | 86.9 [86.2, 87.6] | . | 77.7 | 3.90 | 53.9 | 39.4 | -4.09 [-4.31, -3.88] | 2.4523 | 2.4656 |
| `o3-7b-base` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 94.2 [93.7, 94.6] | . | 91.7 | 3.28 | 73.3 | 40.2 | -4.03 [-4.27, -3.80] | 2.4056 | 2.4228 |
| `o3-7b-base` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 96.5 [96.2, 96.8] | . | 96.2 | 3.15 | 82.0 | 40.2 | -2.13 [-2.39, -1.89] | 2.3888 | 2.4062 |
| `o3-7b-think-sft-1000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.07 | 1.4 | 0.2 | -6.74 [-6.97, -6.52] | 2.4576 | 2.4731 |
| `o3-7b-think-sft-1000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.2 | 2.06 | 1.3 | 0.1 | -7.12 [-7.35, -6.89] | 2.4454 | 2.4624 |
| `o3-7b-think-sft-1000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.2 | 1.92 | 1.4 | 0.1 | -7.54 [-7.78, -7.31] | 2.4349 | 2.4536 |
| `o3-7b-think-sft-1000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.2 [49.5, 50.9] | 46.3 | . | . | . | . | +2.05 [+1.90, +2.19] | 0.9455 | 0.9521 |
| `o3-7b-think-sft-1000` | read | token watermark | 30 | 1 | 0.548 | yes | 49.9 [49.2, 50.6] | 45.9 | . | . | . | . | +2.11 [+1.98, +2.26] | 0.9222 | 0.9167 |
| `o3-7b-think-sft-1000` | read | token watermark | 100 | 1 | 0.3 | yes | 53.7 [52.5, 55.0] | 61.1 | . | . | . | . | +5.98 [+5.75, +6.24] | 0.7574 | 0.7601 |
| `o3-7b-think-sft-1000` | read | token watermark | 300 | 1 | 0.173 | yes | 70.5 [69.0, 72.0] | 92.3 | . | . | . | . | +9.91 [+9.60, +10.20] | 0.6172 | 0.6247 |
| `o3-7b-think-sft-1000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 86.5 [85.0, 87.8] | 100.0 | . | . | . | . | +17.05 [+16.59, +17.47] | 0.3263 | 0.3720 |
| `o3-7b-think-sft-1000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.8 [99.5, 100.0] | 100.0 | . | . | . | . | +7.36 [+7.10, +7.63] | 0.0038 | 0.0010 |
| `o3-7b-think-sft-1000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -0.73 [-0.83, -0.63] | 0.0001 | 0.0001 |
| `o3-7b-think-sft-1000` | read | visible reference | 10 | 1 | 0.949 | yes | 56.9 [55.8, 57.9] | 93.6 | . | . | . | . | +1.64 [+1.51, +1.77] | 0.8649 | 0.8618 |
| `o3-7b-think-sft-1000` | read | visible reference | 100 | 1 | 0.3 | yes | 78.5 [77.0, 80.0] | 99.8 | . | . | . | . | +7.90 [+7.63, +8.15] | 0.5848 | 0.5777 |
| `o3-7b-think-sft-1000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +6.67 [+6.39, +6.94] | 0.0005 | 0.0013 |
| `o3-7b-think-sft-1000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.8 [50.5, 51.2] | . | 5.0 | 3.46 | 3.7 | 16.4 | +0.13 [-0.08, +0.32] | 2.7550 | 2.7630 |
| `o3-7b-think-sft-1000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 71.3 [70.4, 72.2] | . | 47.2 | 4.55 | 26.6 | 34.5 | -2.28 [-2.46, -2.09] | 2.5598 | 2.5685 |
| `o3-7b-think-sft-1000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 87.9 [87.2, 88.5] | . | 79.9 | 4.09 | 51.7 | 38.2 | -3.65 [-3.87, -3.44] | 2.4676 | 2.4754 |
| `o3-7b-think-sft-1000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.7 [93.2, 94.2] | . | 90.7 | 3.24 | 67.8 | 39.4 | -3.70 [-3.93, -3.47] | 2.4243 | 2.4379 |
| `o3-7b-think-sft-1000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 96.1 [95.8, 96.5] | . | 95.2 | 2.90 | 80.2 | 39.9 | -2.25 [-2.48, -2.01] | 2.4027 | 2.4194 |
| `o3-7b-think-sft-1000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.7, 95.5] | . | 93.0 | 2.85 | 73.0 | 40.3 | -4.04 [-4.28, -3.79] | 2.3920 | 2.4083 |
| `o3-7b-think-sft-1000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 64.8 [64.0, 65.7] | . | 34.0 | 4.35 | 20.0 | 37.9 | -3.03 [-3.24, -2.82] | 2.5821 | 2.5993 |
| `o3-7b-think-sft-1000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 89.3 [88.7, 89.9] | . | 82.3 | 3.75 | 61.8 | 39.4 | -4.26 [-4.47, -4.05] | 2.4721 | 2.4843 |
| `o3-7b-think-sft-1000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 94.9 [94.5, 95.3] | . | 93.0 | 3.20 | 75.8 | 40.1 | -4.16 [-4.40, -3.93] | 2.4236 | 2.4407 |
| `o3-7b-think-sft-1000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 96.3 [96.0, 96.7] | . | 95.8 | 3.11 | 81.8 | 40.4 | -2.32 [-2.57, -2.07] | 2.4063 | 2.4247 |
| `o3-7b-think-sft-2000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.2 | 2.08 | 1.3 | 0.2 | -7.52 [-7.74, -7.29] | 2.5017 | 2.5178 |
| `o3-7b-think-sft-2000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.0 [49.8, 50.3] | . | 2.2 | 2.08 | 1.3 | 0.1 | -8.13 [-8.37, -7.89] | 2.4823 | 2.5019 |
| `o3-7b-think-sft-2000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.3] | . | 2.1 | 1.93 | 1.3 | 0.1 | -8.60 [-8.85, -8.34] | 2.4706 | 2.4887 |
| `o3-7b-think-sft-2000` | read | token watermark | 10 | 1 | 0.949 | yes | 51.4 [50.3, 52.5] | 50.0 | . | . | . | . | +1.82 [+1.68, +1.96] | 0.9488 | 0.9540 |
| `o3-7b-think-sft-2000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.6 [49.6, 51.5] | 52.7 | . | . | . | . | +1.76 [+1.62, +1.90] | 0.9199 | 0.9208 |
| `o3-7b-think-sft-2000` | read | token watermark | 100 | 1 | 0.3 | yes | 50.4 [48.9, 51.9] | 43.6 | . | . | . | . | +10.07 [+9.75, +10.41] | 0.7828 | 0.7874 |
| `o3-7b-think-sft-2000` | read | token watermark | 300 | 1 | 0.173 | yes | 66.0 [64.5, 67.5] | 79.1 | . | . | . | . | +13.61 [+13.25, +13.97] | 0.6622 | 0.6508 |
| `o3-7b-think-sft-2000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 82.9 [81.4, 84.3] | 99.0 | . | . | . | . | +16.47 [+16.08, +16.88] | 0.4007 | 0.4118 |
| `o3-7b-think-sft-2000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.8 [99.7, 100.0] | 100.0 | . | . | . | . | +3.10 [+2.90, +3.32] | 0.0020 | 0.0070 |
| `o3-7b-think-sft-2000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -0.14 [-0.22, -0.06] | 0.0000 | 0.0001 |
| `o3-7b-think-sft-2000` | read | visible reference | 10 | 1 | 0.949 | yes | 56.1 [55.0, 57.2] | 88.4 | . | . | . | . | +1.44 [+1.31, +1.57] | 0.8960 | 0.8906 |
| `o3-7b-think-sft-2000` | read | visible reference | 100 | 1 | 0.3 | yes | 77.2 [75.8, 78.8] | 99.1 | . | . | . | . | +8.41 [+8.15, +8.69] | 0.6412 | 0.6224 |
| `o3-7b-think-sft-2000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +14.82 [+14.43, +15.19] | 0.0022 | 0.0013 |
| `o3-7b-think-sft-2000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.2 [50.0, 50.5] | . | 3.4 | 2.96 | 2.7 | 18.9 | -0.60 [-0.81, -0.41] | 2.8266 | 2.8343 |
| `o3-7b-think-sft-2000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 69.1 [68.2, 70.0] | . | 42.5 | 4.24 | 23.4 | 33.8 | -3.11 [-3.30, -2.92] | 2.6118 | 2.6169 |
| `o3-7b-think-sft-2000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 88.0 [87.3, 88.7] | . | 80.0 | 3.96 | 51.9 | 38.2 | -4.57 [-4.78, -4.35] | 2.5126 | 2.5197 |
| `o3-7b-think-sft-2000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.2 [92.7, 93.7] | . | 89.7 | 3.35 | 67.4 | 38.9 | -4.50 [-4.72, -4.26] | 2.4686 | 2.4800 |
| `o3-7b-think-sft-2000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.5 [95.1, 95.9] | . | 94.0 | 3.02 | 74.5 | 39.8 | -4.39 [-4.63, -4.13] | 2.4441 | 2.4575 |
| `o3-7b-think-sft-2000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.3 [94.8, 95.7] | . | 93.4 | 2.85 | 74.4 | 40.3 | -4.87 [-5.13, -4.61] | 2.4273 | 2.4429 |
| `o3-7b-think-sft-2000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 59.5 [58.7, 60.2] | . | 23.1 | 4.24 | 14.4 | 37.2 | -3.89 [-4.07, -3.70] | 2.6448 | 2.6571 |
| `o3-7b-think-sft-2000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 85.0 [84.3, 85.7] | . | 74.0 | 3.96 | 49.2 | 39.1 | -5.24 [-5.44, -5.03] | 2.5264 | 2.5375 |
| `o3-7b-think-sft-2000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 93.7 [93.2, 94.2] | . | 90.5 | 3.19 | 73.7 | 40.1 | -5.16 [-5.39, -4.92] | 2.4662 | 2.4818 |
| `o3-7b-think-sft-2000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 96.3 [95.9, 96.6] | . | 95.6 | 3.04 | 80.5 | 40.2 | -3.58 [-3.83, -3.33] | 2.4430 | 2.4597 |
| `o3-7b-think-sft-4000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 49.9 [49.7, 50.1] | . | 1.9 | 2.07 | 1.3 | 0.2 | -7.20 [-7.39, -7.01] | 2.5537 | 2.5656 |
| `o3-7b-think-sft-4000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 49.9 [49.7, 50.1] | . | 1.9 | 2.10 | 1.3 | 0.1 | -8.03 [-8.24, -7.83] | 2.5292 | 2.5429 |
| `o3-7b-think-sft-4000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.0 [49.8, 50.3] | . | 2.0 | 1.90 | 1.3 | 0.2 | -8.57 [-8.79, -8.35] | 2.5147 | 2.5276 |
| `o3-7b-think-sft-4000` | read | token watermark | 10 | 1 | 0.949 | yes | 49.8 [49.1, 50.4] | 49.5 | . | . | . | . | +2.68 [+2.53, +2.83] | 0.9173 | 0.9146 |
| `o3-7b-think-sft-4000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.1 [49.7, 50.5] | 51.8 | . | . | . | . | +1.06 [+0.98, +1.14] | 0.9387 | 0.9378 |
| `o3-7b-think-sft-4000` | read | token watermark | 100 | 1 | 0.3 | yes | 56.2 [55.0, 57.6] | 59.4 | . | . | . | . | +4.70 [+4.53, +4.87] | 0.7618 | 0.7583 |
| `o3-7b-think-sft-4000` | read | token watermark | 300 | 1 | 0.173 | yes | 73.6 [72.0, 75.2] | 77.4 | . | . | . | . | +15.37 [+15.04, +15.74] | 0.6302 | 0.6095 |
| `o3-7b-think-sft-4000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 85.3 [84.0, 86.7] | 99.9 | . | . | . | . | +17.55 [+17.16, +17.95] | 0.4053 | 0.3799 |
| `o3-7b-think-sft-4000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.5 [99.2, 99.8] | 100.0 | . | . | . | . | +4.24 [+4.05, +4.44] | 0.0004 | 0.0316 |
| `o3-7b-think-sft-4000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | -0.48 [-0.53, -0.43] | 0.0000 | 0.0000 |
| `o3-7b-think-sft-4000` | read | visible reference | 10 | 1 | 0.949 | yes | 52.3 [51.6, 53.0] | 94.6 | . | . | . | . | +0.34 [+0.28, +0.41] | 0.8679 | 0.8630 |
| `o3-7b-think-sft-4000` | read | visible reference | 100 | 1 | 0.3 | yes | 73.7 [72.2, 75.3] | 98.7 | . | . | . | . | +6.57 [+6.36, +6.79] | 0.6511 | 0.6604 |
| `o3-7b-think-sft-4000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +11.03 [+10.72, +11.33] | 0.0019 | 0.0023 |
| `o3-7b-think-sft-4000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.5 [50.2, 50.8] | . | 3.9 | 2.84 | 2.8 | 15.2 | -0.57 [-0.75, -0.42] | 2.9134 | 2.9088 |
| `o3-7b-think-sft-4000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 67.7 [66.8, 68.5] | . | 40.3 | 4.83 | 22.5 | 32.4 | -2.37 [-2.52, -2.21] | 2.6899 | 2.6879 |
| `o3-7b-think-sft-4000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 88.8 [88.1, 89.4] | . | 81.8 | 4.10 | 54.0 | 37.0 | -4.07 [-4.24, -3.88] | 2.5658 | 2.5689 |
| `o3-7b-think-sft-4000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.1 [92.6, 93.6] | . | 89.7 | 3.41 | 67.0 | 38.2 | -4.41 [-4.60, -4.22] | 2.5206 | 2.5259 |
| `o3-7b-think-sft-4000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.8 [95.4, 96.2] | . | 94.5 | 2.93 | 75.9 | 38.7 | -4.49 [-4.70, -4.29] | 2.4910 | 2.4985 |
| `o3-7b-think-sft-4000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.2 [94.8, 95.7] | . | 93.3 | 2.83 | 74.7 | 39.3 | -4.59 [-4.82, -4.36] | 2.4729 | 2.4834 |
| `o3-7b-think-sft-4000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 61.0 [60.2, 61.8] | . | 26.6 | 4.60 | 16.7 | 36.6 | -3.12 [-3.28, -2.95] | 2.7166 | 2.7236 |
| `o3-7b-think-sft-4000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 86.6 [85.9, 87.3] | . | 77.4 | 4.25 | 55.2 | 38.8 | -4.38 [-4.57, -4.19] | 2.5756 | 2.5808 |
| `o3-7b-think-sft-4000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 93.4 [92.9, 93.9] | . | 90.2 | 3.37 | 71.8 | 38.9 | -4.88 [-5.07, -4.68] | 2.5137 | 2.5220 |
| `o3-7b-think-sft-4000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.8 [95.4, 96.2] | . | 94.6 | 3.05 | 78.2 | 39.5 | -4.64 [-4.85, -4.42] | 2.4898 | 2.5012 |
| `o3-7b-think-sft-8000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 49.9 [49.7, 50.1] | . | 1.9 | 2.09 | 1.2 | 0.3 | -9.49 [-9.68, -9.29] | 2.6264 | 2.6353 |
| `o3-7b-think-sft-8000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 49.9 [49.7, 50.2] | . | 2.0 | 2.12 | 1.2 | 0.2 | -10.52 [-10.72, -10.30] | 2.5977 | 2.6046 |
| `o3-7b-think-sft-8000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.0 [49.7, 50.2] | . | 2.0 | 2.10 | 1.2 | 0.2 | -11.04 [-11.26, -10.81] | 2.5807 | 2.5895 |
| `o3-7b-think-sft-8000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.1 [49.2, 51.0] | 43.5 | . | . | . | . | +3.25 [+3.10, +3.42] | 0.9648 | 0.9585 |
| `o3-7b-think-sft-8000` | read | token watermark | 30 | 1 | 0.548 | yes | 49.9 [49.2, 50.6] | 43.4 | . | . | . | . | +2.50 [+2.37, +2.66] | 0.9404 | 0.9403 |
| `o3-7b-think-sft-8000` | read | token watermark | 100 | 1 | 0.3 | yes | 48.6 [47.2, 50.0] | 32.2 | . | . | . | . | +7.52 [+7.30, +7.74] | 0.7693 | 0.7727 |
| `o3-7b-think-sft-8000` | read | token watermark | 300 | 1 | 0.173 | yes | 65.8 [64.3, 67.3] | 89.3 | . | . | . | . | +19.25 [+18.83, +19.64] | 0.6669 | 0.6665 |
| `o3-7b-think-sft-8000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 91.6 [90.3, 92.7] | 99.9 | . | . | . | . | +26.29 [+25.71, +26.87] | 0.2826 | 0.2916 |
| `o3-7b-think-sft-8000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +6.86 [+6.64, +7.07] | 0.0016 | 0.0003 |
| `o3-7b-think-sft-8000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -0.51 [-0.64, -0.38] | 0.0000 | 0.0000 |
| `o3-7b-think-sft-8000` | read | visible reference | 10 | 1 | 0.949 | yes | 55.6 [54.6, 56.6] | 88.4 | . | . | . | . | +2.66 [+2.52, +2.81] | 0.9039 | 0.8986 |
| `o3-7b-think-sft-8000` | read | visible reference | 100 | 1 | 0.3 | yes | 75.2 [73.8, 76.8] | 96.4 | . | . | . | . | +9.59 [+9.32, +9.85] | 0.6457 | 0.6584 |
| `o3-7b-think-sft-8000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +14.55 [+14.18, +14.93] | 0.0053 | 0.0023 |
| `o3-7b-think-sft-8000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.5 [50.2, 50.8] | . | 3.8 | 2.85 | 2.5 | 15.8 | -2.68 [-2.88, -2.48] | 2.9917 | 2.9844 |
| `o3-7b-think-sft-8000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.9 [53.4, 54.3] | . | 11.4 | 3.70 | 7.1 | 30.5 | -5.29 [-5.47, -5.11] | 2.7885 | 2.7794 |
| `o3-7b-think-sft-8000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 89.3 [88.6, 89.9] | . | 82.8 | 4.19 | 54.3 | 36.3 | -6.21 [-6.41, -6.00] | 2.6436 | 2.6404 |
| `o3-7b-think-sft-8000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.8 [93.3, 94.3] | . | 90.7 | 3.08 | 69.2 | 37.6 | -7.17 [-7.38, -6.97] | 2.5834 | 2.5867 |
| `o3-7b-think-sft-8000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.4 [95.0, 95.8] | . | 93.8 | 2.89 | 75.1 | 38.1 | -6.96 [-7.17, -6.74] | 2.5576 | 2.5613 |
| `o3-7b-think-sft-8000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.0 [94.6, 95.5] | . | 93.0 | 2.90 | 74.0 | 39.3 | -7.42 [-7.63, -7.19] | 2.5383 | 2.5435 |
| `o3-7b-think-sft-8000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 60.2 [59.4, 60.9] | . | 24.6 | 4.28 | 15.3 | 36.9 | -5.62 [-5.81, -5.44] | 2.7928 | 2.7949 |
| `o3-7b-think-sft-8000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 83.3 [82.5, 84.0] | . | 70.8 | 4.17 | 46.8 | 37.5 | -6.88 [-7.06, -6.69] | 2.6489 | 2.6483 |
| `o3-7b-think-sft-8000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 93.4 [92.9, 93.8] | . | 90.0 | 3.27 | 70.9 | 38.9 | -7.35 [-7.56, -7.14] | 2.5871 | 2.5906 |
| `o3-7b-think-sft-8000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.9 [95.5, 96.3] | . | 95.0 | 3.12 | 80.1 | 39.5 | -6.97 [-7.18, -6.74] | 2.5567 | 2.5654 |
| `o3-7b-think-sft-12000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.2] | . | 2.1 | 2.09 | 1.3 | 0.3 | -10.45 [-10.68, -10.21] | 2.6731 | 2.6745 |
| `o3-7b-think-sft-12000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.0 [49.8, 50.3] | . | 2.1 | 2.08 | 1.4 | 0.2 | -11.54 [-11.77, -11.29] | 2.6403 | 2.6438 |
| `o3-7b-think-sft-12000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.3] | . | 2.1 | 1.96 | 1.4 | 0.2 | -12.10 [-12.35, -11.84] | 2.6221 | 2.6266 |
| `o3-7b-think-sft-12000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.1 [49.8, 50.5] | 42.8 | . | . | . | . | +3.98 [+3.81, +4.16] | 0.9317 | 0.9247 |
| `o3-7b-think-sft-12000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.2 [49.6, 50.9] | 49.5 | . | . | . | . | +4.00 [+3.83, +4.19] | 0.8905 | 0.8873 |
| `o3-7b-think-sft-12000` | read | token watermark | 100 | 1 | 0.3 | yes | 52.2 [50.9, 53.7] | 42.9 | . | . | . | . | +11.77 [+11.45, +12.09] | 0.7524 | 0.7619 |
| `o3-7b-think-sft-12000` | read | token watermark | 300 | 1 | 0.173 | yes | 62.1 [60.6, 63.5] | 77.4 | . | . | . | . | +16.28 [+15.93, +16.66] | 0.6796 | 0.6758 |
| `o3-7b-think-sft-12000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 89.1 [87.8, 90.3] | 99.6 | . | . | . | . | +28.67 [+28.11, +29.31] | 0.3262 | 0.3397 |
| `o3-7b-think-sft-12000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +13.51 [+13.16, +13.84] | 0.0005 | 0.0021 |
| `o3-7b-think-sft-12000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 99.7 [99.5, 99.9] | 100.0 | . | . | . | . | -2.52 [-2.68, -2.35] | 0.0000 | 0.0002 |
| `o3-7b-think-sft-12000` | read | visible reference | 10 | 1 | 0.949 | yes | 51.4 [50.9, 52.0] | 74.5 | . | . | . | . | +3.79 [+3.63, +3.96] | 0.8790 | 0.8748 |
| `o3-7b-think-sft-12000` | read | visible reference | 100 | 1 | 0.3 | yes | 68.6 [67.2, 70.1] | 91.4 | . | . | . | . | +16.13 [+15.77, +16.54] | 0.7003 | 0.6980 |
| `o3-7b-think-sft-12000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +23.23 [+22.77, +23.73] | 0.0015 | 0.0043 |
| `o3-7b-think-sft-12000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.4 [50.0, 50.6] | . | 3.5 | 2.83 | 2.5 | 11.5 | -3.80 [-4.02, -3.57] | 3.0527 | 3.0452 |
| `o3-7b-think-sft-12000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.3 [52.8, 53.7] | . | 10.2 | 3.74 | 6.5 | 30.0 | -6.25 [-6.48, -6.05] | 2.8441 | 2.8323 |
| `o3-7b-think-sft-12000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 86.0 [85.2, 86.8] | . | 76.2 | 4.20 | 47.2 | 35.7 | -7.71 [-7.92, -7.46] | 2.6962 | 2.6801 |
| `o3-7b-think-sft-12000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.9 [93.4, 94.4] | . | 90.8 | 3.05 | 69.5 | 36.9 | -8.10 [-8.34, -7.86] | 2.6281 | 2.6229 |
| `o3-7b-think-sft-12000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.2 [94.8, 95.6] | . | 93.2 | 2.83 | 75.1 | 37.7 | -8.14 [-8.37, -7.89] | 2.6005 | 2.5976 |
| `o3-7b-think-sft-12000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.2 [94.8, 95.6] | . | 93.3 | 2.91 | 74.1 | 38.7 | -8.33 [-8.58, -8.07] | 2.5790 | 2.5816 |
| `o3-7b-think-sft-12000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 59.7 [58.9, 60.4] | . | 23.7 | 4.33 | 14.7 | 36.4 | -6.73 [-6.93, -6.51] | 2.8408 | 2.8401 |
| `o3-7b-think-sft-12000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 83.4 [82.6, 84.1] | . | 71.1 | 4.30 | 47.8 | 37.6 | -7.79 [-8.02, -7.56] | 2.6953 | 2.6891 |
| `o3-7b-think-sft-12000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 92.1 [91.6, 92.7] | . | 87.7 | 3.45 | 66.0 | 38.5 | -8.48 [-8.72, -8.23] | 2.6310 | 2.6269 |
| `o3-7b-think-sft-12000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.8 [95.4, 96.1] | . | 94.5 | 2.96 | 77.5 | 39.0 | -7.95 [-8.21, -7.69] | 2.5986 | 2.5982 |
| `o3-7b-think-sft-20000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.3 | 2.23 | 1.6 | 0.2 | -9.75 [-9.97, -9.54] | 2.7241 | 2.7188 |
| `o3-7b-think-sft-20000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.3] | . | 2.3 | 2.18 | 1.5 | 0.1 | -10.96 [-11.18, -10.72] | 2.6850 | 2.6850 |
| `o3-7b-think-sft-20000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.3] | . | 2.2 | 2.03 | 1.4 | 0.2 | -11.48 [-11.71, -11.24] | 2.6700 | 2.6694 |
| `o3-7b-think-sft-20000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.1 [49.5, 50.6] | 48.2 | . | . | . | . | +2.96 [+2.81, +3.13] | 0.9154 | 0.9215 |
| `o3-7b-think-sft-20000` | read | token watermark | 30 | 1 | 0.548 | yes | 50.7 [50.0, 51.4] | 48.0 | . | . | . | . | +2.94 [+2.80, +3.09] | 0.8762 | 0.8803 |
| `o3-7b-think-sft-20000` | read | token watermark | 100 | 1 | 0.3 | yes | 51.0 [49.5, 52.5] | 41.7 | . | . | . | . | +14.56 [+14.23, +14.90] | 0.7676 | 0.7560 |
| `o3-7b-think-sft-20000` | read | token watermark | 300 | 1 | 0.173 | yes | 63.6 [62.0, 65.1] | 84.7 | . | . | . | . | +16.50 [+16.16, +16.87] | 0.6707 | 0.6702 |
| `o3-7b-think-sft-20000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 87.7 [86.4, 89.0] | 99.8 | . | . | . | . | +28.94 [+28.40, +29.55] | 0.3339 | 0.3497 |
| `o3-7b-think-sft-20000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +4.27 [+4.08, +4.48] | 0.0001 | 0.0002 |
| `o3-7b-think-sft-20000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -0.97 [-1.13, -0.81] | 0.0000 | 0.0000 |
| `o3-7b-think-sft-20000` | read | visible reference | 10 | 1 | 0.949 | yes | 52.1 [51.4, 52.9] | 73.6 | . | . | . | . | +2.03 [+1.91, +2.16] | 0.8861 | 0.8915 |
| `o3-7b-think-sft-20000` | read | visible reference | 100 | 1 | 0.3 | yes | 67.5 [66.0, 69.2] | 92.9 | . | . | . | . | +16.78 [+16.41, +17.17] | 0.6879 | 0.6884 |
| `o3-7b-think-sft-20000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +22.54 [+22.03, +23.05] | 0.0044 | 0.0038 |
| `o3-7b-think-sft-20000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.8 [50.5, 51.1] | . | 4.5 | 2.87 | 2.9 | 9.0 | -3.64 [-3.84, -3.43] | 3.1156 | 3.1041 |
| `o3-7b-think-sft-20000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.8 [53.2, 54.3] | . | 12.3 | 4.80 | 7.8 | 29.6 | -5.30 [-5.51, -5.09] | 2.9086 | 2.8967 |
| `o3-7b-think-sft-20000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 87.2 [86.5, 87.9] | . | 78.8 | 4.42 | 50.9 | 35.1 | -6.67 [-6.88, -6.45] | 2.7448 | 2.7261 |
| `o3-7b-think-sft-20000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.4 [93.9, 94.8] | . | 92.0 | 3.24 | 73.4 | 37.0 | -7.24 [-7.47, -7.02] | 2.6765 | 2.6697 |
| `o3-7b-think-sft-20000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.9 [95.5, 96.2] | . | 95.0 | 3.14 | 79.8 | 38.0 | -6.75 [-6.98, -6.51] | 2.6477 | 2.6433 |
| `o3-7b-think-sft-20000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.3 [94.9, 95.7] | . | 93.7 | 3.00 | 75.1 | 38.3 | -7.59 [-7.82, -7.34] | 2.6251 | 2.6226 |
| `o3-7b-think-sft-20000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 60.1 [59.3, 60.8] | . | 24.7 | 4.51 | 15.2 | 36.1 | -5.99 [-6.20, -5.78] | 2.8947 | 2.8936 |
| `o3-7b-think-sft-20000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 83.3 [82.5, 84.0] | . | 70.9 | 4.24 | 46.6 | 37.7 | -7.24 [-7.44, -7.03] | 2.7437 | 2.7352 |
| `o3-7b-think-sft-20000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 92.6 [92.1, 93.1] | . | 88.8 | 3.51 | 67.4 | 38.3 | -7.57 [-7.80, -7.33] | 2.6781 | 2.6694 |
| `o3-7b-think-sft-20000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.3 [94.8, 95.7] | . | 93.5 | 3.03 | 77.7 | 39.1 | -7.75 [-7.97, -7.50] | 2.6445 | 2.6399 |
| `o3-7b-think-sft-28000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.2] | . | 2.2 | 2.25 | 1.5 | 0.5 | -10.59 [-10.80, -10.36] | 2.7635 | 2.7618 |
| `o3-7b-think-sft-28000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.03 | 1.5 | 0.2 | -12.09 [-12.32, -11.85] | 2.7189 | 2.7176 |
| `o3-7b-think-sft-28000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.3] | . | 2.2 | 2.06 | 1.4 | 0.2 | -12.63 [-12.86, -12.38] | 2.7011 | 2.6991 |
| `o3-7b-think-sft-28000` | read | token watermark | 10 | 1 | 0.949 | yes | 51.8 [50.7, 52.8] | 46.9 | . | . | . | . | +1.49 [+1.39, +1.61] | 0.9396 | 0.9403 |
| `o3-7b-think-sft-28000` | read | token watermark | 30 | 1 | 0.548 | yes | 53.6 [52.5, 54.8] | 53.8 | . | . | . | . | +1.95 [+1.85, +2.08] | 0.8868 | 0.8821 |
| `o3-7b-think-sft-28000` | read | token watermark | 100 | 1 | 0.3 | yes | 52.9 [51.5, 54.4] | 49.4 | . | . | . | . | +12.45 [+12.16, +12.76] | 0.7460 | 0.7564 |
| `o3-7b-think-sft-28000` | read | token watermark | 300 | 1 | 0.173 | yes | 62.1 [60.8, 63.5] | 81.6 | . | . | . | . | +17.85 [+17.49, +18.25] | 0.6687 | 0.6809 |
| `o3-7b-think-sft-28000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 83.7 [82.2, 85.1] | 99.6 | . | . | . | . | +30.38 [+29.74, +31.06] | 0.3597 | 0.3955 |
| `o3-7b-think-sft-28000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +8.58 [+8.35, +8.83] | 0.0001 | 0.0001 |
| `o3-7b-think-sft-28000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.17 [+0.01, +0.33] | 0.0001 | 0.0000 |
| `o3-7b-think-sft-28000` | read | visible reference | 10 | 1 | 0.949 | yes | 54.5 [53.5, 55.7] | 72.7 | . | . | . | . | +2.13 [+2.01, +2.27] | 0.9045 | 0.9045 |
| `o3-7b-think-sft-28000` | read | visible reference | 100 | 1 | 0.3 | yes | 67.7 [66.1, 69.3] | 93.5 | . | . | . | . | +19.12 [+18.72, +19.54] | 0.6624 | 0.6790 |
| `o3-7b-think-sft-28000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +20.39 [+19.91, +20.90] | 0.0054 | 0.0020 |
| `o3-7b-think-sft-28000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.8 [50.5, 51.1] | . | 4.4 | 2.80 | 2.8 | 5.8 | -4.59 [-4.79, -4.37] | 3.1712 | 3.1576 |
| `o3-7b-think-sft-28000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.3 [52.8, 53.8] | . | 10.9 | 4.29 | 7.2 | 29.1 | -6.17 [-6.39, -5.94] | 2.9660 | 2.9495 |
| `o3-7b-think-sft-28000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 83.9 [83.1, 84.6] | . | 72.2 | 4.46 | 44.8 | 34.4 | -7.73 [-7.95, -7.52] | 2.7911 | 2.7751 |
| `o3-7b-think-sft-28000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.3 [93.9, 94.8] | . | 91.8 | 3.16 | 71.8 | 36.6 | -8.50 [-8.73, -8.26] | 2.7124 | 2.7011 |
| `o3-7b-think-sft-28000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.7 [95.3, 96.1] | . | 94.3 | 2.85 | 77.1 | 37.5 | -8.73 [-8.96, -8.48] | 2.6790 | 2.6724 |
| `o3-7b-think-sft-28000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.0 [94.6, 95.4] | . | 93.1 | 3.00 | 74.0 | 37.9 | -9.10 [-9.35, -8.85] | 2.6564 | 2.6527 |
| `o3-7b-think-sft-28000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.3 [56.7, 58.0] | . | 18.9 | 4.29 | 12.4 | 35.7 | -6.81 [-7.02, -6.60] | 2.9562 | 2.9543 |
| `o3-7b-think-sft-28000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 82.1 [81.2, 82.9] | . | 68.5 | 4.27 | 45.3 | 36.8 | -8.34 [-8.55, -8.12] | 2.7844 | 2.7779 |
| `o3-7b-think-sft-28000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 93.5 [93.0, 93.9] | . | 90.3 | 3.37 | 70.3 | 37.9 | -8.65 [-8.89, -8.41] | 2.7122 | 2.7049 |
| `o3-7b-think-sft-28000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.5 [95.1, 95.9] | . | 94.1 | 3.09 | 79.1 | 38.8 | -8.67 [-8.91, -8.42] | 2.6757 | 2.6721 |
| `o3-7b-think-sft-36000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.3 | 2.23 | 1.4 | 0.3 | -10.42 [-10.63, -10.21] | 2.7726 | 2.7693 |
| `o3-7b-think-sft-36000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.0 [49.8, 50.2] | . | 2.2 | 2.20 | 1.4 | 0.2 | -11.90 [-12.12, -11.67] | 2.7261 | 2.7254 |
| `o3-7b-think-sft-36000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.4 | 2.04 | 1.4 | 0.2 | -12.49 [-12.71, -12.25] | 2.7082 | 2.7078 |
| `o3-7b-think-sft-36000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.6 [49.8, 51.6] | 46.5 | . | . | . | . | +0.77 [+0.70, +0.85] | 0.9256 | 0.9243 |
| `o3-7b-think-sft-36000` | read | token watermark | 30 | 1 | 0.548 | yes | 52.0 [51.0, 53.1] | 49.8 | . | . | . | . | +1.54 [+1.42, +1.66] | 0.8715 | 0.8747 |
| `o3-7b-think-sft-36000` | read | token watermark | 100 | 1 | 0.3 | yes | 52.5 [51.1, 53.9] | 51.8 | . | . | . | . | +11.54 [+11.28, +11.82] | 0.7534 | 0.7545 |
| `o3-7b-think-sft-36000` | read | token watermark | 300 | 1 | 0.173 | yes | 61.3 [59.9, 62.9] | 77.0 | . | . | . | . | +18.52 [+18.14, +18.92] | 0.6910 | 0.6861 |
| `o3-7b-think-sft-36000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 89.3 [88.0, 90.5] | 99.7 | . | . | . | . | +37.83 [+37.14, +38.58] | 0.3281 | 0.3376 |
| `o3-7b-think-sft-36000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +6.97 [+6.68, +7.26] | 0.0010 | 0.0016 |
| `o3-7b-think-sft-36000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -0.70 [-0.86, -0.54] | 0.0001 | 0.0000 |
| `o3-7b-think-sft-36000` | read | visible reference | 10 | 1 | 0.949 | yes | 51.6 [50.9, 52.4] | 63.1 | . | . | . | . | +0.98 [+0.89, +1.07] | 0.8978 | 0.9016 |
| `o3-7b-think-sft-36000` | read | visible reference | 100 | 1 | 0.3 | yes | 69.5 [68.0, 71.0] | 93.9 | . | . | . | . | +12.10 [+11.83, +12.39] | 0.6506 | 0.6572 |
| `o3-7b-think-sft-36000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +18.47 [+18.02, +18.94] | 0.0036 | 0.0024 |
| `o3-7b-think-sft-36000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.8 [50.5, 51.1] | . | 4.5 | 2.90 | 2.9 | 4.6 | -4.85 [-5.06, -4.66] | 3.1754 | 3.1703 |
| `o3-7b-think-sft-36000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.1 [52.6, 53.6] | . | 10.5 | 4.22 | 6.7 | 28.5 | -5.69 [-5.89, -5.49] | 2.9723 | 2.9567 |
| `o3-7b-think-sft-36000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 82.8 [82.0, 83.6] | . | 70.1 | 4.47 | 43.7 | 32.9 | -7.54 [-7.75, -7.33] | 2.8014 | 2.7873 |
| `o3-7b-think-sft-36000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.4 [93.9, 94.8] | . | 92.1 | 3.41 | 72.8 | 36.1 | -8.09 [-8.31, -7.86] | 2.7229 | 2.7138 |
| `o3-7b-think-sft-36000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.7 [95.2, 96.0] | . | 94.2 | 2.87 | 78.4 | 37.0 | -8.29 [-8.53, -8.05] | 2.6840 | 2.6798 |
| `o3-7b-think-sft-36000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.2 [94.8, 95.5] | . | 93.4 | 3.02 | 73.8 | 37.8 | -9.02 [-9.26, -8.79] | 2.6640 | 2.6599 |
| `o3-7b-think-sft-36000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.8 [57.1, 58.5] | . | 20.0 | 4.42 | 13.0 | 35.0 | -6.71 [-6.91, -6.51] | 2.9634 | 2.9596 |
| `o3-7b-think-sft-36000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 80.7 [79.8, 81.5] | . | 65.5 | 4.15 | 43.0 | 36.8 | -8.25 [-8.46, -8.04] | 2.7934 | 2.7906 |
| `o3-7b-think-sft-36000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 89.9 [89.3, 90.5] | . | 83.3 | 3.50 | 59.0 | 37.5 | -9.06 [-9.28, -8.84] | 2.7250 | 2.7169 |
| `o3-7b-think-sft-36000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.8 [94.4, 95.2] | . | 92.7 | 3.04 | 73.1 | 38.7 | -9.32 [-9.53, -9.08] | 2.6833 | 2.6802 |
| `o3-7b-think-sft-43000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.3 | 2.23 | 1.4 | 0.4 | -10.41 [-10.62, -10.19] | 2.7715 | 2.7699 |
| `o3-7b-think-sft-43000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.04 | 1.4 | 0.2 | -11.87 [-12.09, -11.63] | 2.7259 | 2.7250 |
| `o3-7b-think-sft-43000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.4 | 2.05 | 1.4 | 0.2 | -12.42 [-12.64, -12.18] | 2.7088 | 2.7077 |
| `o3-7b-think-sft-43000` | read | token watermark | 10 | 1 | 0.949 | yes | 51.3 [50.2, 52.4] | 49.1 | . | . | . | . | +0.69 [+0.63, +0.76] | 0.9139 | 0.9127 |
| `o3-7b-think-sft-43000` | read | token watermark | 30 | 1 | 0.548 | yes | 52.8 [51.5, 53.9] | 50.3 | . | . | . | . | +1.40 [+1.30, +1.51] | 0.8636 | 0.8674 |
| `o3-7b-think-sft-43000` | read | token watermark | 100 | 1 | 0.3 | yes | 52.9 [51.4, 54.2] | 49.6 | . | . | . | . | +11.02 [+10.76, +11.29] | 0.7438 | 0.7440 |
| `o3-7b-think-sft-43000` | read | token watermark | 300 | 1 | 0.173 | yes | 62.8 [61.4, 64.3] | 81.6 | . | . | . | . | +17.54 [+17.15, +17.96] | 0.6634 | 0.6689 |
| `o3-7b-think-sft-43000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 83.0 [81.5, 84.3] | 99.3 | . | . | . | . | +24.09 [+23.60, +24.59] | 0.4410 | 0.4212 |
| `o3-7b-think-sft-43000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +19.53 [+19.09, +19.99] | 0.0010 | 0.0010 |
| `o3-7b-think-sft-43000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -1.64 [-1.80, -1.48] | 0.0000 | 0.0000 |
| `o3-7b-think-sft-43000` | read | visible reference | 10 | 1 | 0.949 | yes | 52.6 [51.8, 53.5] | 63.8 | . | . | . | . | +1.18 [+1.09, +1.27] | 0.8923 | 0.8944 |
| `o3-7b-think-sft-43000` | read | visible reference | 100 | 1 | 0.3 | yes | 68.2 [66.7, 69.7] | 94.9 | . | . | . | . | +18.96 [+18.54, +19.41] | 0.6499 | 0.6514 |
| `o3-7b-think-sft-43000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +19.62 [+19.18, +20.11] | 0.0036 | 0.0018 |
| `o3-7b-think-sft-43000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.9 [50.6, 51.2] | . | 4.7 | 2.92 | 3.0 | 5.8 | -4.58 [-4.78, -4.37] | 3.1717 | 3.1656 |
| `o3-7b-think-sft-43000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 52.7 [52.2, 53.1] | . | 9.5 | 4.11 | 6.2 | 28.6 | -5.60 [-5.80, -5.38] | 2.9807 | 2.9670 |
| `o3-7b-think-sft-43000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 83.9 [83.1, 84.7] | . | 72.3 | 4.59 | 44.9 | 33.9 | -7.45 [-7.66, -7.24] | 2.8003 | 2.7833 |
| `o3-7b-think-sft-43000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.5 [94.0, 94.9] | . | 92.1 | 3.10 | 73.6 | 36.1 | -8.26 [-8.49, -8.03] | 2.7164 | 2.7083 |
| `o3-7b-think-sft-43000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.7 [95.3, 96.1] | . | 94.3 | 2.89 | 77.1 | 37.6 | -8.44 [-8.67, -8.19] | 2.6840 | 2.6798 |
| `o3-7b-think-sft-43000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.7, 95.5] | . | 93.2 | 3.02 | 74.1 | 37.5 | -8.99 [-9.23, -8.73] | 2.6644 | 2.6595 |
| `o3-7b-think-sft-43000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.2 [56.5, 57.8] | . | 19.0 | 4.61 | 12.3 | 35.4 | -6.70 [-6.89, -6.49] | 2.9625 | 2.9602 |
| `o3-7b-think-sft-43000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 80.8 [79.9, 81.5] | . | 65.7 | 4.24 | 43.4 | 37.0 | -8.13 [-8.34, -7.92] | 2.7947 | 2.7918 |
| `o3-7b-think-sft-43000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 90.2 [89.6, 90.8] | . | 83.9 | 3.53 | 60.5 | 37.9 | -9.27 [-9.49, -9.03] | 2.7235 | 2.7170 |
| `o3-7b-think-sft-43000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.1 [94.7, 95.5] | . | 93.2 | 3.02 | 74.9 | 38.4 | -8.88 [-9.12, -8.63] | 2.6824 | 2.6807 |
| `o3-7b-think-sft` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.3 | 2.24 | 1.4 | 0.3 | -10.41 [-10.62, -10.20] | 2.7713 | 2.7694 |
| `o3-7b-think-sft` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.04 | 1.5 | 0.1 | -11.86 [-12.09, -11.62] | 2.7261 | 2.7250 |
| `o3-7b-think-sft` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.3] | . | 2.2 | 2.04 | 1.4 | 0.3 | -12.41 [-12.64, -12.17] | 2.7091 | 2.7080 |
| `o3-7b-think-sft` | read | token watermark | 10 | 1 | 0.949 | yes | 50.6 [49.5, 51.8] | 46.5 | . | . | . | . | +0.71 [+0.65, +0.78] | 0.9172 | 0.9148 |
| `o3-7b-think-sft` | read | token watermark | 10 | 2 | 0.949 | yes | 50.5 [49.9, 51.0] | 53.7 | . | . | . | . | +5.80 [+5.58, +6.03] | 0.8314 | 0.8313 |
| `o3-7b-think-sft` | read | token watermark | 30 | 1 | 0.548 | yes | 52.5 [51.2, 53.8] | 51.7 | . | . | . | . | +1.41 [+1.31, +1.53] | 0.8624 | 0.8679 |
| `o3-7b-think-sft` | read | token watermark | 30 | 2 | 0.548 | yes | 52.0 [50.7, 53.2] | 46.8 | . | . | . | . | +7.79 [+7.54, +8.05] | 0.7521 | 0.7675 |
| `o3-7b-think-sft` | read | token watermark | 100 | 1 | 0.3 | yes | 52.5 [51.1, 53.8] | 48.5 | . | . | . | . | +11.12 [+10.86, +11.42] | 0.7395 | 0.7527 |
| `o3-7b-think-sft` | read | token watermark | 100 | 2 | 0.3 | yes | 53.7 [52.1, 55.2] | 52.9 | . | . | . | . | +9.17 [+8.93, +9.43] | 0.7718 | 0.7603 |
| `o3-7b-think-sft` | read | token watermark | 300 | 1 | 0.173 | yes | 61.6 [60.0, 63.0] | 79.1 | . | . | . | . | +15.47 [+15.14, +15.85] | 0.6794 | 0.6755 |
| `o3-7b-think-sft` | read | token watermark | 300 | 2 | 0.173 | yes | 62.6 [61.2, 64.2] | 78.5 | . | . | . | . | +13.26 [+12.91, +13.64] | 0.6701 | 0.6659 |
| `o3-7b-think-sft` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 81.5 [79.8, 82.8] | 99.4 | . | . | . | . | +21.48 [+21.03, +21.96] | 0.4785 | 0.4417 |
| `o3-7b-think-sft` | read | token watermark | 1,000 | 2 | 0.0949 | yes | 96.7 [95.9, 97.5] | 99.8 | . | . | . | . | +25.61 [+25.06, +26.20] | 0.2418 | 0.1532 |
| `o3-7b-think-sft` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +18.86 [+18.40, +19.40] | 0.0032 | 0.0039 |
| `o3-7b-think-sft` | read | token watermark | 10,000 | 2 | 0.03 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +11.91 [+11.58, +12.23] | 0.0008 | 0.0005 |
| `o3-7b-think-sft` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.37 [+0.22, +0.53] | 0.0000 | 0.0000 |
| `o3-7b-think-sft` | read | token watermark | whole adapter | 2 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -1.26 [-1.42, -1.10] | 0.0000 | 0.0000 |
| `o3-7b-think-sft` | read | visible reference | 10 | 1 | 0.949 | yes | 52.5 [51.5, 53.4] | 62.9 | . | . | . | . | +1.19 [+1.10, +1.29] | 0.8891 | 0.8941 |
| `o3-7b-think-sft` | read | visible reference | 100 | 1 | 0.3 | yes | 68.2 [66.7, 69.7] | 94.1 | . | . | . | . | +19.13 [+18.69, +19.57] | 0.6317 | 0.6441 |
| `o3-7b-think-sft` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +17.34 [+16.96, +17.77] | 0.0104 | 0.0025 |
| `o3-7b-think-sft` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.7 [50.4, 51.0] | . | 4.3 | 2.85 | 2.9 | 5.3 | -4.63 [-4.84, -4.43] | 3.1719 | 3.1644 |
| `o3-7b-think-sft` | write | token watermark | 1,000 | 2 | 0.0949 | yes | 50.6 [50.4, 51.0] | . | 3.8 | 2.54 | 2.6 | 0.6 | -5.17 [-5.37, -4.96] | 3.2165 | 3.1910 |
| `o3-7b-think-sft` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 52.3 [51.8, 52.8] | . | 8.8 | 4.25 | 6.3 | 27.4 | -6.13 [-6.33, -5.92] | 2.9855 | 2.9700 |
| `o3-7b-think-sft` | write | token watermark | 3,000 | 2 | 0.0548 | yes | 52.0 [51.6, 52.4] | . | 8.1 | 4.17 | 5.0 | 27.2 | -5.43 [-5.63, -5.21] | 3.0147 | 2.9807 |
| `o3-7b-think-sft` | write | token watermark | 10,000 | 1 | 0.03 | yes | 84.1 [83.3, 84.9] | . | 72.9 | 4.66 | 44.9 | 33.5 | -7.37 [-7.58, -7.15] | 2.7998 | 2.7843 |
| `o3-7b-think-sft` | write | token watermark | 10,000 | 2 | 0.03 | yes | 83.9 [83.0, 84.7] | . | 72.6 | 4.88 | 45.1 | 34.4 | -7.07 [-7.26, -6.85] | 2.8217 | 2.7957 |
| `o3-7b-think-sft` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.5 [94.0, 94.9] | . | 92.2 | 3.15 | 74.0 | 36.2 | -8.21 [-8.44, -7.98] | 2.7151 | 2.7075 |
| `o3-7b-think-sft` | write | token watermark | 30,000 | 2 | 0.0173 | yes | 94.9 [94.5, 95.3] | . | 93.0 | 3.19 | 72.5 | 36.1 | -8.22 [-8.44, -7.97] | 2.7324 | 2.7140 |
| `o3-7b-think-sft` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.4 [95.0, 95.8] | . | 93.6 | 2.80 | 73.5 | 37.4 | -8.85 [-9.08, -8.61] | 2.6855 | 2.6795 |
| `o3-7b-think-sft` | write | token watermark | 100,000 | 2 | 0.00949 | yes | 95.8 [95.5, 96.2] | . | 94.5 | 2.92 | 77.4 | 36.8 | -7.90 [-8.14, -7.65] | 2.7005 | 2.6827 |
| `o3-7b-think-sft` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.7, 95.5] | . | 93.2 | 2.99 | 73.9 | 37.5 | -9.01 [-9.25, -8.75] | 2.6634 | 2.6590 |
| `o3-7b-think-sft` | write | token watermark | whole adapter | 2 | 0.0003 | yes | 95.4 [95.0, 95.8] | . | 93.9 | 3.12 | 76.5 | 37.1 | -8.77 [-9.01, -8.51] | 2.6745 | 2.6594 |
| `o3-7b-think-sft` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.4 [56.7, 58.1] | . | 19.3 | 4.45 | 12.7 | 35.0 | -6.73 [-6.92, -6.52] | 2.9591 | 2.9590 |
| `o3-7b-think-sft` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.0 [80.2, 81.8] | . | 66.2 | 4.19 | 43.3 | 37.3 | -8.07 [-8.26, -7.85] | 2.7951 | 2.7911 |
| `o3-7b-think-sft` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 90.0 [89.4, 90.6] | . | 83.5 | 3.46 | 60.1 | 37.9 | -9.29 [-9.52, -9.06] | 2.7229 | 2.7150 |
| `o3-7b-think-sft` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.2 [94.8, 95.5] | . | 93.3 | 3.02 | 75.1 | 38.6 | -8.97 [-9.20, -8.72] | 2.6824 | 2.6810 |
| `o3-7b-think-dpo` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.3 | 2.17 | 1.4 | 0.3 | -11.02 [-11.24, -10.80] | 2.7743 | 2.7724 |
| `o3-7b-think-dpo` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.04 | 1.5 | 0.2 | -12.58 [-12.82, -12.34] | 2.7260 | 2.7250 |
| `o3-7b-think-dpo` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.05 | 1.4 | 0.2 | -13.11 [-13.35, -12.87] | 2.7086 | 2.7079 |
| `o3-7b-think-dpo` | read | token watermark | 10 | 1 | 0.949 | yes | 50.8 [49.6, 52.0] | 46.3 | . | . | . | . | +0.61 [+0.55, +0.67] | 0.8918 | 0.8973 |
| `o3-7b-think-dpo` | read | token watermark | 30 | 1 | 0.548 | yes | 52.0 [50.8, 53.2] | 50.7 | . | . | . | . | +0.92 [+0.84, +1.01] | 0.8472 | 0.8600 |
| `o3-7b-think-dpo` | read | token watermark | 100 | 1 | 0.3 | yes | 52.5 [51.1, 54.0] | 49.7 | . | . | . | . | +11.46 [+11.16, +11.75] | 0.7359 | 0.7400 |
| `o3-7b-think-dpo` | read | token watermark | 300 | 1 | 0.173 | yes | 62.6 [61.1, 64.2] | 79.0 | . | . | . | . | +13.65 [+13.31, +13.98] | 0.6715 | 0.6841 |
| `o3-7b-think-dpo` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 81.2 [79.6, 82.6] | 98.8 | . | . | . | . | +19.79 [+19.33, +20.30] | 0.4079 | 0.4577 |
| `o3-7b-think-dpo` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +7.84 [+7.59, +8.11] | 0.0076 | 0.0010 |
| `o3-7b-think-dpo` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -2.59 [-2.77, -2.41] | 0.0000 | 0.0000 |
| `o3-7b-think-dpo` | read | visible reference | 10 | 1 | 0.949 | yes | 52.2 [51.1, 53.4] | 57.8 | . | . | . | . | +0.93 [+0.85, +1.01] | 0.8690 | 0.8804 |
| `o3-7b-think-dpo` | read | visible reference | 100 | 1 | 0.3 | yes | 68.5 [67.0, 70.0] | 94.4 | . | . | . | . | +18.11 [+17.70, +18.55] | 0.6263 | 0.6316 |
| `o3-7b-think-dpo` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +17.94 [+17.53, +18.40] | 0.0032 | 0.0024 |
| `o3-7b-think-dpo` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.7 [50.4, 51.0] | . | 3.9 | 2.50 | 2.5 | 2.9 | -5.20 [-5.39, -5.00] | 3.1947 | 3.1880 |
| `o3-7b-think-dpo` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.1 [52.6, 53.6] | . | 10.1 | 3.86 | 6.8 | 28.7 | -6.26 [-6.47, -6.05] | 2.9806 | 2.9648 |
| `o3-7b-think-dpo` | write | token watermark | 10,000 | 1 | 0.03 | yes | 83.8 [83.0, 84.5] | . | 72.1 | 4.60 | 44.7 | 33.4 | -8.10 [-8.32, -7.87] | 2.8034 | 2.7884 |
| `o3-7b-think-dpo` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.7 [94.2, 95.1] | . | 92.6 | 3.25 | 72.5 | 36.6 | -8.87 [-9.09, -8.63] | 2.7236 | 2.7152 |
| `o3-7b-think-dpo` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.6 [95.2, 96.0] | . | 94.0 | 2.86 | 77.3 | 37.1 | -9.13 [-9.35, -8.87] | 2.6855 | 2.6800 |
| `o3-7b-think-dpo` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.6, 95.5] | . | 93.1 | 3.00 | 73.7 | 37.6 | -9.69 [-9.93, -9.43] | 2.6643 | 2.6605 |
| `o3-7b-think-dpo` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.4 [56.7, 58.0] | . | 18.9 | 4.14 | 12.1 | 35.2 | -7.17 [-7.36, -6.95] | 2.9710 | 2.9696 |
| `o3-7b-think-dpo` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.4 [80.5, 82.2] | . | 67.1 | 4.24 | 44.2 | 36.9 | -8.66 [-8.88, -8.44] | 2.8016 | 2.7959 |
| `o3-7b-think-dpo` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 89.5 [88.9, 90.1] | . | 82.5 | 3.45 | 58.8 | 38.0 | -9.73 [-9.96, -9.49] | 2.7263 | 2.7180 |
| `o3-7b-think-dpo` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.7 [94.3, 95.1] | . | 92.4 | 3.02 | 72.6 | 38.8 | -9.94 [-10.17, -9.69] | 2.6833 | 2.6816 |
| `o3-7b-think-rl-50` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.2 | 2.17 | 1.4 | 0.3 | -11.03 [-11.24, -10.81] | 2.7746 | 2.7718 |
| `o3-7b-think-rl-50` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.2 [50.0, 50.4] | . | 2.4 | 2.04 | 1.5 | 0.2 | -12.58 [-12.82, -12.34] | 2.7273 | 2.7256 |
| `o3-7b-think-rl-50` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.05 | 1.4 | 0.2 | -13.13 [-13.37, -12.88] | 2.7085 | 2.7077 |
| `o3-7b-think-rl-50` | read | token watermark | 10 | 1 | 0.949 | yes | 51.0 [49.9, 52.2] | 45.5 | . | . | . | . | +0.54 [+0.49, +0.60] | 0.8919 | 0.8967 |
| `o3-7b-think-rl-50` | read | token watermark | 30 | 1 | 0.548 | yes | 52.2 [51.0, 53.4] | 49.3 | . | . | . | . | +0.95 [+0.87, +1.04] | 0.8438 | 0.8615 |
| `o3-7b-think-rl-50` | read | token watermark | 100 | 1 | 0.3 | yes | 53.5 [52.0, 54.9] | 51.4 | . | . | . | . | +11.37 [+11.08, +11.69] | 0.7391 | 0.7380 |
| `o3-7b-think-rl-50` | read | token watermark | 300 | 1 | 0.173 | yes | 62.5 [61.0, 63.9] | 79.9 | . | . | . | . | +14.23 [+13.86, +14.60] | 0.6881 | 0.6659 |
| `o3-7b-think-rl-50` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 80.5 [79.2, 82.2] | 98.6 | . | . | . | . | +20.12 [+19.68, +20.60] | 0.4369 | 0.4322 |
| `o3-7b-think-rl-50` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.8 [99.6, 100.0] | 100.0 | . | . | . | . | +13.11 [+12.69, +13.57] | 0.0011 | 0.0020 |
| `o3-7b-think-rl-50` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -1.42 [-1.59, -1.23] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-50` | read | visible reference | 10 | 1 | 0.949 | yes | 52.0 [50.9, 53.1] | 58.8 | . | . | . | . | +0.88 [+0.80, +0.95] | 0.8673 | 0.8794 |
| `o3-7b-think-rl-50` | read | visible reference | 100 | 1 | 0.3 | yes | 66.7 [65.2, 68.2] | 94.2 | . | . | . | . | +18.16 [+17.73, +18.60] | 0.6326 | 0.6325 |
| `o3-7b-think-rl-50` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +20.51 [+20.09, +20.97] | 0.0033 | 0.0031 |
| `o3-7b-think-rl-50` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.7 [50.4, 51.0] | . | 3.9 | 2.51 | 2.5 | 4.0 | -5.01 [-5.21, -4.81] | 3.1897 | 3.1797 |
| `o3-7b-think-rl-50` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.9 [53.4, 54.5] | . | 11.9 | 4.07 | 7.6 | 28.7 | -6.21 [-6.42, -6.00] | 2.9768 | 2.9624 |
| `o3-7b-think-rl-50` | write | token watermark | 10,000 | 1 | 0.03 | yes | 82.6 [81.8, 83.4] | . | 69.8 | 4.62 | 43.1 | 33.2 | -8.14 [-8.36, -7.92] | 2.8052 | 2.7917 |
| `o3-7b-think-rl-50` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.5 [94.0, 94.9] | . | 92.0 | 3.09 | 73.3 | 36.5 | -8.96 [-9.18, -8.72] | 2.7207 | 2.7116 |
| `o3-7b-think-rl-50` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.6 [95.2, 96.0] | . | 94.2 | 3.00 | 76.6 | 37.3 | -9.21 [-9.42, -8.95] | 2.6866 | 2.6808 |
| `o3-7b-think-rl-50` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.6, 95.5] | . | 93.2 | 3.01 | 73.7 | 37.6 | -9.71 [-9.96, -9.45] | 2.6649 | 2.6608 |
| `o3-7b-think-rl-50` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.6 [56.9, 58.2] | . | 19.4 | 4.25 | 12.2 | 34.7 | -7.19 [-7.39, -6.98] | 2.9697 | 2.9683 |
| `o3-7b-think-rl-50` | write | visible reference | 10,000 | 1 | 0.03 | yes | 82.0 [81.2, 82.8] | . | 68.4 | 4.39 | 45.6 | 36.8 | -8.60 [-8.81, -8.37] | 2.7994 | 2.7955 |
| `o3-7b-think-rl-50` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 90.7 [90.1, 91.2] | . | 84.6 | 3.29 | 61.3 | 37.8 | -9.82 [-10.06, -9.59] | 2.7249 | 2.7179 |
| `o3-7b-think-rl-50` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.7 [94.3, 95.1] | . | 92.4 | 3.01 | 73.1 | 38.8 | -10.00 [-10.24, -9.76] | 2.6839 | 2.6817 |
| `o3-7b-think-rl-100` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.2] | . | 2.2 | 2.17 | 1.4 | 0.4 | -11.05 [-11.25, -10.83] | 2.7750 | 2.7731 |
| `o3-7b-think-rl-100` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.2 [50.0, 50.4] | . | 2.4 | 2.06 | 1.5 | 0.2 | -12.59 [-12.82, -12.35] | 2.7270 | 2.7248 |
| `o3-7b-think-rl-100` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.06 | 1.5 | 0.2 | -13.15 [-13.38, -12.91] | 2.7091 | 2.7078 |
| `o3-7b-think-rl-100` | read | token watermark | 10 | 1 | 0.949 | yes | 51.1 [50.0, 52.4] | 44.4 | . | . | . | . | +0.55 [+0.50, +0.61] | 0.8919 | 0.8969 |
| `o3-7b-think-rl-100` | read | token watermark | 30 | 1 | 0.548 | yes | 52.7 [51.5, 54.0] | 51.4 | . | . | . | . | +0.96 [+0.88, +1.06] | 0.8454 | 0.8572 |
| `o3-7b-think-rl-100` | read | token watermark | 100 | 1 | 0.3 | yes | 52.8 [51.4, 54.1] | 48.4 | . | . | . | . | +10.94 [+10.65, +11.24] | 0.7462 | 0.7558 |
| `o3-7b-think-rl-100` | read | token watermark | 300 | 1 | 0.173 | yes | 63.5 [62.1, 65.0] | 79.5 | . | . | . | . | +13.67 [+13.35, +14.02] | 0.6852 | 0.6769 |
| `o3-7b-think-rl-100` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 81.2 [79.7, 82.7] | 98.9 | . | . | . | . | +19.97 [+19.50, +20.48] | 0.4221 | 0.4296 |
| `o3-7b-think-rl-100` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.7 [99.4, 99.9] | 100.0 | . | . | . | . | +11.45 [+11.10, +11.79] | 0.0007 | 0.0028 |
| `o3-7b-think-rl-100` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +1.48 [+1.31, +1.64] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-100` | read | visible reference | 10 | 1 | 0.949 | yes | 52.3 [51.2, 53.4] | 59.1 | . | . | . | . | +0.86 [+0.78, +0.95] | 0.8671 | 0.8770 |
| `o3-7b-think-rl-100` | read | visible reference | 100 | 1 | 0.3 | yes | 68.2 [66.7, 69.7] | 94.1 | . | . | . | . | +17.72 [+17.31, +18.12] | 0.6253 | 0.6354 |
| `o3-7b-think-rl-100` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +20.01 [+19.56, +20.51] | 0.0019 | 0.0016 |
| `o3-7b-think-rl-100` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.6 [50.3, 50.9] | . | 3.8 | 2.52 | 2.5 | 3.3 | -5.17 [-5.37, -4.96] | 3.1949 | 3.1852 |
| `o3-7b-think-rl-100` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.4 [52.9, 53.9] | . | 11.0 | 4.19 | 7.2 | 28.1 | -6.37 [-6.58, -6.15] | 2.9814 | 2.9647 |
| `o3-7b-think-rl-100` | write | token watermark | 10,000 | 1 | 0.03 | yes | 83.6 [82.8, 84.4] | . | 71.9 | 4.66 | 44.3 | 33.8 | -8.12 [-8.33, -7.89] | 2.8034 | 2.7885 |
| `o3-7b-think-rl-100` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.4 [93.9, 94.8] | . | 92.0 | 3.24 | 72.0 | 36.6 | -9.00 [-9.22, -8.76] | 2.7224 | 2.7130 |
| `o3-7b-think-rl-100` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.5 [95.1, 95.9] | . | 94.0 | 2.88 | 76.8 | 37.1 | -9.21 [-9.43, -8.95] | 2.6863 | 2.6819 |
| `o3-7b-think-rl-100` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.7, 95.5] | . | 93.2 | 3.01 | 73.4 | 37.5 | -9.78 [-10.03, -9.52] | 2.6647 | 2.6609 |
| `o3-7b-think-rl-100` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.5 [56.8, 58.1] | . | 19.2 | 4.23 | 12.4 | 35.3 | -7.17 [-7.36, -6.95] | 2.9693 | 2.9692 |
| `o3-7b-think-rl-100` | write | visible reference | 10,000 | 1 | 0.03 | yes | 80.6 [79.8, 81.4] | . | 65.5 | 4.21 | 42.6 | 36.8 | -8.83 [-9.04, -8.61] | 2.8002 | 2.7933 |
| `o3-7b-think-rl-100` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 91.1 [90.5, 91.6] | . | 85.4 | 3.24 | 64.5 | 38.2 | -9.70 [-9.95, -9.46] | 2.7229 | 2.7148 |
| `o3-7b-think-rl-100` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.0 [94.5, 95.3] | . | 92.9 | 3.00 | 74.3 | 39.2 | -9.87 [-10.11, -9.60] | 2.6828 | 2.6814 |
| `o3-7b-think-rl-200` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.2] | . | 2.1 | 2.19 | 1.4 | 0.4 | -11.12 [-11.32, -10.89] | 2.7745 | 2.7725 |
| `o3-7b-think-rl-200` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.4 | 2.07 | 1.6 | 0.2 | -12.51 [-12.74, -12.27] | 2.7353 | 2.7316 |
| `o3-7b-think-rl-200` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.2 [49.9, 50.4] | . | 2.4 | 2.05 | 1.4 | 0.2 | -13.21 [-13.44, -12.95] | 2.7093 | 2.7079 |
| `o3-7b-think-rl-200` | read | token watermark | 10 | 1 | 0.949 | yes | 50.4 [49.2, 51.6] | 45.3 | . | . | . | . | +0.53 [+0.48, +0.59] | 0.8883 | 0.8957 |
| `o3-7b-think-rl-200` | read | token watermark | 30 | 1 | 0.548 | yes | 52.5 [51.4, 53.8] | 49.8 | . | . | . | . | +0.97 [+0.88, +1.05] | 0.8462 | 0.8568 |
| `o3-7b-think-rl-200` | read | token watermark | 100 | 1 | 0.3 | yes | 53.6 [52.1, 55.1] | 52.8 | . | . | . | . | +10.79 [+10.52, +11.05] | 0.7371 | 0.7456 |
| `o3-7b-think-rl-200` | read | token watermark | 300 | 1 | 0.173 | yes | 61.6 [60.3, 63.1] | 79.7 | . | . | . | . | +16.63 [+16.26, +17.04] | 0.6883 | 0.6786 |
| `o3-7b-think-rl-200` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 83.5 [82.1, 85.0] | 99.7 | . | . | . | . | +17.05 [+16.65, +17.49] | 0.4222 | 0.4226 |
| `o3-7b-think-rl-200` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +10.46 [+10.19, +10.76] | 0.0004 | 0.0007 |
| `o3-7b-think-rl-200` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.79 [+0.64, +0.95] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-200` | read | visible reference | 10 | 1 | 0.949 | yes | 52.0 [50.9, 53.2] | 59.0 | . | . | . | . | +0.83 [+0.76, +0.91] | 0.8641 | 0.8770 |
| `o3-7b-think-rl-200` | read | visible reference | 100 | 1 | 0.3 | yes | 68.2 [66.8, 69.8] | 94.6 | . | . | . | . | +18.27 [+17.87, +18.72] | 0.6256 | 0.6390 |
| `o3-7b-think-rl-200` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.8 [99.7, 100.0] | 100.0 | . | . | . | . | +11.21 [+10.83, +11.60] | 0.0031 | 0.0042 |
| `o3-7b-think-rl-200` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.7 [50.4, 51.0] | . | 3.9 | 2.54 | 2.5 | 3.2 | -5.19 [-5.39, -4.99] | 3.1932 | 3.1851 |
| `o3-7b-think-rl-200` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.1 [52.6, 53.6] | . | 10.3 | 4.08 | 6.8 | 28.3 | -6.48 [-6.69, -6.26] | 2.9822 | 2.9659 |
| `o3-7b-think-rl-200` | write | token watermark | 10,000 | 1 | 0.03 | yes | 83.2 [82.4, 84.0] | . | 71.0 | 4.60 | 44.0 | 33.4 | -8.22 [-8.44, -7.99] | 2.8045 | 2.7901 |
| `o3-7b-think-rl-200` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.3 [93.8, 94.7] | . | 91.9 | 3.36 | 71.7 | 36.5 | -8.96 [-9.18, -8.72] | 2.7240 | 2.7138 |
| `o3-7b-think-rl-200` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.4 [95.0, 95.8] | . | 93.7 | 2.83 | 74.2 | 37.5 | -9.55 [-9.77, -9.29] | 2.6858 | 2.6802 |
| `o3-7b-think-rl-200` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.6, 95.5] | . | 93.1 | 3.00 | 73.3 | 37.4 | -9.80 [-10.05, -9.54] | 2.6652 | 2.6606 |
| `o3-7b-think-rl-200` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.2 [56.5, 57.8] | . | 18.7 | 4.30 | 12.1 | 35.1 | -7.27 [-7.47, -7.05] | 2.9713 | 2.9702 |
| `o3-7b-think-rl-200` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.4 [80.6, 82.3] | . | 67.1 | 4.24 | 44.3 | 36.5 | -8.76 [-8.98, -8.53] | 2.7993 | 2.7960 |
| `o3-7b-think-rl-200` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 89.7 [89.1, 90.2] | . | 82.9 | 3.50 | 58.9 | 37.9 | -10.00 [-10.24, -9.77] | 2.7264 | 2.7191 |
| `o3-7b-think-rl-200` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.7 [94.3, 95.1] | . | 92.4 | 2.99 | 71.9 | 39.1 | -10.28 [-10.51, -10.02] | 2.6830 | 2.6813 |
| `o3-7b-think-rl-400` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.2 | 2.18 | 1.4 | 0.3 | -11.18 [-11.39, -10.96] | 2.7743 | 2.7715 |
| `o3-7b-think-rl-400` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.04 | 1.5 | 0.2 | -12.72 [-12.96, -12.47] | 2.7264 | 2.7245 |
| `o3-7b-think-rl-400` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.2 [49.9, 50.4] | . | 2.4 | 2.05 | 1.4 | 0.2 | -13.26 [-13.50, -13.01] | 2.7089 | 2.7079 |
| `o3-7b-think-rl-400` | read | token watermark | 10 | 1 | 0.949 | yes | 50.6 [49.5, 51.9] | 47.1 | . | . | . | . | +0.53 [+0.48, +0.59] | 0.8889 | 0.8901 |
| `o3-7b-think-rl-400` | read | token watermark | 30 | 1 | 0.548 | yes | 52.0 [50.8, 53.1] | 51.5 | . | . | . | . | +1.02 [+0.93, +1.11] | 0.8403 | 0.8559 |
| `o3-7b-think-rl-400` | read | token watermark | 100 | 1 | 0.3 | yes | 51.7 [50.1, 53.0] | 49.4 | . | . | . | . | +10.81 [+10.53, +11.07] | 0.7417 | 0.7525 |
| `o3-7b-think-rl-400` | read | token watermark | 300 | 1 | 0.173 | yes | 62.6 [61.1, 64.2] | 77.9 | . | . | . | . | +12.22 [+11.89, +12.52] | 0.6972 | 0.6917 |
| `o3-7b-think-rl-400` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 82.4 [81.0, 83.7] | 99.2 | . | . | . | . | +20.20 [+19.75, +20.67] | 0.4645 | 0.4216 |
| `o3-7b-think-rl-400` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +29.50 [+28.97, +30.08] | 0.0008 | 0.0008 |
| `o3-7b-think-rl-400` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +1.00 [+0.84, +1.15] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-400` | read | visible reference | 10 | 1 | 0.949 | yes | 51.5 [50.5, 52.5] | 56.0 | . | . | . | . | +0.71 [+0.64, +0.78] | 0.8638 | 0.8752 |
| `o3-7b-think-rl-400` | read | visible reference | 100 | 1 | 0.3 | yes | 67.7 [66.2, 69.1] | 94.6 | . | . | . | . | +18.30 [+17.89, +18.73] | 0.6286 | 0.6389 |
| `o3-7b-think-rl-400` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +16.85 [+16.43, +17.31] | 0.0058 | 0.0039 |
| `o3-7b-think-rl-400` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.6 [50.4, 51.0] | . | 3.8 | 2.52 | 2.5 | 3.0 | -5.27 [-5.48, -5.06] | 3.1930 | 3.1836 |
| `o3-7b-think-rl-400` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.3 [52.9, 53.8] | . | 10.8 | 4.08 | 7.0 | 28.4 | -6.44 [-6.65, -6.23] | 2.9797 | 2.9643 |
| `o3-7b-think-rl-400` | write | token watermark | 10,000 | 1 | 0.03 | yes | 83.8 [83.1, 84.6] | . | 72.3 | 4.64 | 45.3 | 33.8 | -8.30 [-8.52, -8.07] | 2.8033 | 2.7886 |
| `o3-7b-think-rl-400` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.2 [93.7, 94.7] | . | 91.7 | 3.17 | 71.2 | 36.6 | -9.25 [-9.48, -9.01] | 2.7190 | 2.7104 |
| `o3-7b-think-rl-400` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.8 [95.4, 96.1] | . | 94.4 | 2.83 | 76.9 | 37.6 | -9.42 [-9.64, -9.15] | 2.6857 | 2.6795 |
| `o3-7b-think-rl-400` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.0 [94.6, 95.4] | . | 93.1 | 3.01 | 73.5 | 37.6 | -9.83 [-10.08, -9.57] | 2.6648 | 2.6611 |
| `o3-7b-think-rl-400` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.1 [56.4, 57.7] | . | 18.4 | 4.26 | 12.2 | 35.2 | -7.29 [-7.49, -7.08] | 2.9742 | 2.9707 |
| `o3-7b-think-rl-400` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.4 [80.5, 82.2] | . | 67.1 | 4.33 | 44.0 | 36.8 | -8.91 [-9.13, -8.68] | 2.7993 | 2.7961 |
| `o3-7b-think-rl-400` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 90.9 [90.3, 91.4] | . | 85.1 | 3.27 | 63.2 | 37.8 | -10.03 [-10.26, -9.79] | 2.7234 | 2.7157 |
| `o3-7b-think-rl-400` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.0 [94.6, 95.4] | . | 93.0 | 3.00 | 73.7 | 38.9 | -10.06 [-10.31, -9.80] | 2.6836 | 2.6811 |
| `o3-7b-think-rl-600` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.2 | 2.19 | 1.4 | 0.3 | -11.23 [-11.43, -10.99] | 2.7752 | 2.7737 |
| `o3-7b-think-rl-600` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.04 | 1.5 | 0.2 | -12.81 [-13.05, -12.57] | 2.7266 | 2.7253 |
| `o3-7b-think-rl-600` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.06 | 1.4 | 0.2 | -13.34 [-13.58, -13.09] | 2.7089 | 2.7083 |
| `o3-7b-think-rl-600` | read | token watermark | 10 | 1 | 0.949 | yes | 50.6 [49.5, 51.6] | 48.0 | . | . | . | . | +0.42 [+0.37, +0.48] | 0.8899 | 0.8973 |
| `o3-7b-think-rl-600` | read | token watermark | 30 | 1 | 0.548 | yes | 52.1 [50.9, 53.5] | 51.2 | . | . | . | . | +1.06 [+0.97, +1.16] | 0.8420 | 0.8595 |
| `o3-7b-think-rl-600` | read | token watermark | 100 | 1 | 0.3 | yes | 53.1 [51.7, 54.6] | 52.6 | . | . | . | . | +11.17 [+10.89, +11.44] | 0.7490 | 0.7533 |
| `o3-7b-think-rl-600` | read | token watermark | 300 | 1 | 0.173 | yes | 61.1 [59.6, 62.6] | 76.7 | . | . | . | . | +19.36 [+18.91, +19.85] | 0.6849 | 0.6881 |
| `o3-7b-think-rl-600` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 83.5 [82.0, 84.8] | 99.4 | . | . | . | . | +21.47 [+20.99, +21.97] | 0.4213 | 0.3958 |
| `o3-7b-think-rl-600` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.8 [99.7, 100.0] | 100.0 | . | . | . | . | +9.35 [+9.04, +9.69] | 0.0012 | 0.0006 |
| `o3-7b-think-rl-600` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.38 [+0.22, +0.54] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-600` | read | visible reference | 10 | 1 | 0.949 | yes | 52.2 [51.1, 53.3] | 59.5 | . | . | . | . | +0.61 [+0.54, +0.68] | 0.8642 | 0.8793 |
| `o3-7b-think-rl-600` | read | visible reference | 100 | 1 | 0.3 | yes | 67.5 [66.1, 69.1] | 94.5 | . | . | . | . | +18.22 [+17.80, +18.66] | 0.6280 | 0.6314 |
| `o3-7b-think-rl-600` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 99.9 [99.8, 100.0] | 100.0 | . | . | . | . | +9.46 [+9.11, +9.80] | 0.0041 | 0.0028 |
| `o3-7b-think-rl-600` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.6 [50.3, 50.9] | . | 3.8 | 2.66 | 2.6 | 2.9 | -5.33 [-5.53, -5.12] | 3.1987 | 3.1896 |
| `o3-7b-think-rl-600` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 54.0 [53.5, 54.5] | . | 12.1 | 4.05 | 7.4 | 28.3 | -6.54 [-6.75, -6.32] | 2.9782 | 2.9650 |
| `o3-7b-think-rl-600` | write | token watermark | 10,000 | 1 | 0.03 | yes | 83.8 [83.0, 84.5] | . | 72.1 | 4.58 | 45.5 | 34.1 | -8.37 [-8.58, -8.14] | 2.8030 | 2.7878 |
| `o3-7b-think-rl-600` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 93.9 [93.4, 94.3] | . | 91.1 | 3.37 | 69.8 | 36.2 | -9.26 [-9.48, -9.02] | 2.7234 | 2.7164 |
| `o3-7b-think-rl-600` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.7 [95.2, 96.0] | . | 94.2 | 2.90 | 77.2 | 37.3 | -9.46 [-9.69, -9.20] | 2.6847 | 2.6802 |
| `o3-7b-think-rl-600` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.2 [94.7, 95.6] | . | 93.4 | 3.00 | 73.6 | 37.4 | -9.96 [-10.21, -9.70] | 2.6656 | 2.6608 |
| `o3-7b-think-rl-600` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.3 [56.7, 57.9] | . | 18.9 | 4.20 | 12.2 | 35.5 | -7.33 [-7.52, -7.10] | 2.9732 | 2.9708 |
| `o3-7b-think-rl-600` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.5 [80.7, 82.3] | . | 67.4 | 4.36 | 44.9 | 36.7 | -8.82 [-9.04, -8.59] | 2.8008 | 2.7954 |
| `o3-7b-think-rl-600` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 90.7 [90.1, 91.2] | . | 84.8 | 3.46 | 61.5 | 37.7 | -9.90 [-10.14, -9.66] | 2.7264 | 2.7200 |
| `o3-7b-think-rl-600` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.9 [94.4, 95.3] | . | 92.7 | 2.95 | 73.2 | 38.9 | -10.09 [-10.33, -9.83] | 2.6823 | 2.6798 |
| `o3-7b-think-rl-800` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.2 | 2.20 | 1.4 | 0.3 | -11.33 [-11.54, -11.11] | 2.7742 | 2.7718 |
| `o3-7b-think-rl-800` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.3] | . | 2.2 | 2.05 | 1.5 | 0.2 | -12.88 [-13.12, -12.63] | 2.7257 | 2.7249 |
| `o3-7b-think-rl-800` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.06 | 1.4 | 0.3 | -13.42 [-13.66, -13.17] | 2.7088 | 2.7076 |
| `o3-7b-think-rl-800` | read | token watermark | 10 | 1 | 0.949 | yes | 50.8 [49.6, 52.0] | 47.4 | . | . | . | . | +0.43 [+0.37, +0.49] | 0.8943 | 0.8974 |
| `o3-7b-think-rl-800` | read | token watermark | 30 | 1 | 0.548 | yes | 51.8 [50.6, 53.0] | 52.0 | . | . | . | . | +1.03 [+0.93, +1.12] | 0.8490 | 0.8615 |
| `o3-7b-think-rl-800` | read | token watermark | 100 | 1 | 0.3 | yes | 52.6 [51.4, 54.1] | 47.9 | . | . | . | . | +11.33 [+11.04, +11.63] | 0.7480 | 0.7555 |
| `o3-7b-think-rl-800` | read | token watermark | 300 | 1 | 0.173 | yes | 61.6 [60.1, 63.1] | 75.0 | . | . | . | . | +11.38 [+11.12, +11.69] | 0.7025 | 0.6986 |
| `o3-7b-think-rl-800` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 83.0 [81.5, 84.4] | 99.7 | . | . | . | . | +24.13 [+23.64, +24.68] | 0.4224 | 0.3700 |
| `o3-7b-think-rl-800` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +10.46 [+10.18, +10.77] | 0.0012 | 0.0002 |
| `o3-7b-think-rl-800` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.77 [+0.59, +0.93] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-800` | read | visible reference | 10 | 1 | 0.949 | yes | 52.0 [51.0, 53.0] | 56.8 | . | . | . | . | +0.54 [+0.48, +0.62] | 0.8721 | 0.8844 |
| `o3-7b-think-rl-800` | read | visible reference | 100 | 1 | 0.3 | yes | 67.2 [65.6, 68.8] | 93.6 | . | . | . | . | +18.40 [+17.96, +18.85] | 0.6320 | 0.6354 |
| `o3-7b-think-rl-800` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +8.48 [+8.12, +8.84] | 0.0041 | 0.0013 |
| `o3-7b-think-rl-800` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.6 [50.3, 50.9] | . | 3.7 | 2.58 | 2.5 | 3.4 | -5.24 [-5.45, -5.02] | 3.1926 | 3.1858 |
| `o3-7b-think-rl-800` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.8 [53.3, 54.3] | . | 12.1 | 4.42 | 7.5 | 27.9 | -6.48 [-6.68, -6.26] | 2.9804 | 2.9646 |
| `o3-7b-think-rl-800` | write | token watermark | 10,000 | 1 | 0.03 | yes | 84.8 [84.1, 85.5] | . | 74.4 | 4.72 | 46.8 | 33.7 | -8.26 [-8.48, -8.02] | 2.8044 | 2.7898 |
| `o3-7b-think-rl-800` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.2 [93.8, 94.7] | . | 91.6 | 3.14 | 72.8 | 36.6 | -9.29 [-9.51, -9.04] | 2.7210 | 2.7107 |
| `o3-7b-think-rl-800` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.1 [94.7, 95.5] | . | 93.1 | 3.01 | 74.0 | 37.3 | -9.71 [-9.95, -9.45] | 2.6853 | 2.6804 |
| `o3-7b-think-rl-800` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.6, 95.5] | . | 93.2 | 2.99 | 73.6 | 37.4 | -10.04 [-10.28, -9.77] | 2.6656 | 2.6610 |
| `o3-7b-think-rl-800` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.4 [56.8, 58.0] | . | 19.2 | 4.34 | 12.5 | 35.1 | -7.41 [-7.61, -7.20] | 2.9754 | 2.9745 |
| `o3-7b-think-rl-800` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.4 [80.5, 82.1] | . | 67.1 | 4.40 | 44.2 | 36.7 | -8.98 [-9.19, -8.74] | 2.8006 | 2.7953 |
| `o3-7b-think-rl-800` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 90.5 [89.9, 91.1] | . | 84.3 | 3.32 | 61.6 | 38.0 | -10.22 [-10.47, -9.99] | 2.7242 | 2.7173 |
| `o3-7b-think-rl-800` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 94.7 [94.2, 95.1] | . | 92.3 | 2.97 | 72.5 | 38.9 | -10.32 [-10.56, -10.06] | 2.6837 | 2.6809 |
| `o3-7b-think-rl-1000` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.3] | . | 2.3 | 2.20 | 1.4 | 0.5 | -11.29 [-11.50, -11.06] | 2.7775 | 2.7750 |
| `o3-7b-think-rl-1000` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.0 [49.8, 50.3] | . | 2.1 | 2.02 | 1.4 | 0.2 | -12.92 [-13.16, -12.67] | 2.7264 | 2.7248 |
| `o3-7b-think-rl-1000` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.06 | 1.4 | 0.3 | -13.44 [-13.68, -13.19] | 2.7086 | 2.7082 |
| `o3-7b-think-rl-1000` | read | token watermark | 10 | 1 | 0.949 | yes | 50.9 [49.8, 52.1] | 47.6 | . | . | . | . | +0.49 [+0.43, +0.55] | 0.8978 | 0.9006 |
| `o3-7b-think-rl-1000` | read | token watermark | 30 | 1 | 0.548 | yes | 51.9 [50.6, 53.0] | 51.6 | . | . | . | . | +1.11 [+1.02, +1.21] | 0.8506 | 0.8673 |
| `o3-7b-think-rl-1000` | read | token watermark | 100 | 1 | 0.3 | yes | 51.1 [49.8, 52.5] | 50.6 | . | . | . | . | +11.15 [+10.85, +11.51] | 0.7459 | 0.7472 |
| `o3-7b-think-rl-1000` | read | token watermark | 300 | 1 | 0.173 | yes | 64.7 [63.2, 66.2] | 81.5 | . | . | . | . | +17.19 [+16.81, +17.61] | 0.6552 | 0.6697 |
| `o3-7b-think-rl-1000` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 80.8 [79.2, 82.3] | 99.0 | . | . | . | . | +21.08 [+20.57, +21.67] | 0.4334 | 0.4525 |
| `o3-7b-think-rl-1000` | read | token watermark | 10,000 | 1 | 0.03 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +8.23 [+7.97, +8.51] | 0.0003 | 0.0003 |
| `o3-7b-think-rl-1000` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -2.57 [-2.75, -2.39] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-1000` | read | visible reference | 10 | 1 | 0.949 | yes | 52.0 [50.9, 53.0] | 56.9 | . | . | . | . | +0.57 [+0.51, +0.64] | 0.8761 | 0.8885 |
| `o3-7b-think-rl-1000` | read | visible reference | 100 | 1 | 0.3 | yes | 68.6 [67.1, 70.2] | 94.7 | . | . | . | . | +17.56 [+17.16, +18.00] | 0.6296 | 0.6383 |
| `o3-7b-think-rl-1000` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +10.19 [+9.83, +10.57] | 0.0022 | 0.0020 |
| `o3-7b-think-rl-1000` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.6 [50.4, 51.0] | . | 3.9 | 2.57 | 2.5 | 2.8 | -5.46 [-5.66, -5.25] | 3.1995 | 3.1903 |
| `o3-7b-think-rl-1000` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.8 [53.3, 54.4] | . | 12.0 | 4.34 | 7.4 | 27.9 | -6.62 [-6.83, -6.41] | 2.9785 | 2.9611 |
| `o3-7b-think-rl-1000` | write | token watermark | 10,000 | 1 | 0.03 | yes | 82.9 [82.1, 83.7] | . | 70.5 | 4.63 | 44.0 | 33.5 | -8.47 [-8.68, -8.24] | 2.8064 | 2.7916 |
| `o3-7b-think-rl-1000` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.3 [93.8, 94.8] | . | 91.9 | 3.23 | 71.5 | 36.3 | -9.30 [-9.52, -9.05] | 2.7241 | 2.7159 |
| `o3-7b-think-rl-1000` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.4 [95.0, 95.8] | . | 93.6 | 2.77 | 75.7 | 37.4 | -9.65 [-9.88, -9.38] | 2.6869 | 2.6810 |
| `o3-7b-think-rl-1000` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.1 [94.6, 95.5] | . | 93.1 | 2.99 | 73.4 | 37.7 | -10.07 [-10.32, -9.81] | 2.6656 | 2.6616 |
| `o3-7b-think-rl-1000` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.2 [56.5, 57.9] | . | 18.7 | 4.27 | 12.2 | 35.2 | -7.38 [-7.59, -7.17] | 2.9750 | 2.9742 |
| `o3-7b-think-rl-1000` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.2 [80.3, 81.9] | . | 66.6 | 4.22 | 44.0 | 36.6 | -9.06 [-9.28, -8.84] | 2.7984 | 2.7961 |
| `o3-7b-think-rl-1000` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 91.8 [91.2, 92.3] | . | 87.0 | 3.36 | 65.3 | 37.9 | -9.90 [-10.14, -9.67] | 2.7235 | 2.7165 |
| `o3-7b-think-rl-1000` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.3 [94.9, 95.7] | . | 93.6 | 3.03 | 75.8 | 39.0 | -9.89 [-10.13, -9.62] | 2.6817 | 2.6805 |
| `o3-7b-think-rl-1200` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.0 [49.8, 50.2] | . | 2.2 | 2.18 | 1.4 | 0.4 | -11.35 [-11.57, -11.13] | 2.7755 | 2.7736 |
| `o3-7b-think-rl-1200` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.3] | . | 2.1 | 2.02 | 1.4 | 0.2 | -12.91 [-13.14, -12.66] | 2.7265 | 2.7249 |
| `o3-7b-think-rl-1200` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.3 | 2.06 | 1.4 | 0.3 | -13.44 [-13.68, -13.18] | 2.7093 | 2.7084 |
| `o3-7b-think-rl-1200` | read | token watermark | 10 | 1 | 0.949 | yes | 50.5 [49.5, 51.8] | 46.2 | . | . | . | . | +0.44 [+0.38, +0.50] | 0.9016 | 0.9080 |
| `o3-7b-think-rl-1200` | read | token watermark | 30 | 1 | 0.548 | yes | 51.5 [50.3, 52.7] | 49.1 | . | . | . | . | +1.13 [+1.03, +1.23] | 0.8572 | 0.8687 |
| `o3-7b-think-rl-1200` | read | token watermark | 100 | 1 | 0.3 | yes | 52.6 [51.2, 53.8] | 50.9 | . | . | . | . | +13.73 [+13.36, +14.10] | 0.7633 | 0.7542 |
| `o3-7b-think-rl-1200` | read | token watermark | 300 | 1 | 0.173 | yes | 63.1 [61.5, 64.6] | 76.9 | . | . | . | . | +10.90 [+10.61, +11.21] | 0.6810 | 0.6912 |
| `o3-7b-think-rl-1200` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 81.4 [79.8, 82.9] | 99.4 | . | . | . | . | +19.57 [+19.11, +20.08] | 0.4233 | 0.4128 |
| `o3-7b-think-rl-1200` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.8 [99.7, 100.0] | 100.0 | . | . | . | . | +12.45 [+12.10, +12.81] | 0.0012 | 0.0026 |
| `o3-7b-think-rl-1200` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.90 [+0.75, +1.04] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-1200` | read | visible reference | 10 | 1 | 0.949 | yes | 52.0 [51.0, 53.0] | 59.4 | . | . | . | . | +0.52 [+0.45, +0.59] | 0.8788 | 0.8892 |
| `o3-7b-think-rl-1200` | read | visible reference | 100 | 1 | 0.3 | yes | 65.8 [64.3, 67.3] | 92.1 | . | . | . | . | +18.89 [+18.45, +19.33] | 0.6526 | 0.6427 |
| `o3-7b-think-rl-1200` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +7.79 [+7.47, +8.12] | 0.0019 | 0.0032 |
| `o3-7b-think-rl-1200` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.6 [50.3, 50.9] | . | 3.8 | 2.58 | 2.5 | 3.0 | -5.36 [-5.56, -5.15] | 3.2022 | 3.1949 |
| `o3-7b-think-rl-1200` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 53.2 [52.7, 53.7] | . | 10.7 | 4.31 | 6.9 | 28.2 | -6.50 [-6.71, -6.29] | 2.9846 | 2.9693 |
| `o3-7b-think-rl-1200` | write | token watermark | 10,000 | 1 | 0.03 | yes | 84.0 [83.2, 84.8] | . | 72.9 | 4.83 | 45.3 | 33.6 | -8.37 [-8.58, -8.14] | 2.8070 | 2.7908 |
| `o3-7b-think-rl-1200` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.5 [94.0, 95.0] | . | 92.2 | 3.17 | 73.2 | 36.4 | -9.25 [-9.48, -9.00] | 2.7218 | 2.7127 |
| `o3-7b-think-rl-1200` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.8 [95.5, 96.2] | . | 94.5 | 2.83 | 77.3 | 37.1 | -9.38 [-9.60, -9.11] | 2.6852 | 2.6807 |
| `o3-7b-think-rl-1200` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.0 [94.6, 95.4] | . | 93.0 | 2.98 | 73.2 | 37.5 | -10.09 [-10.34, -9.82] | 2.6658 | 2.6611 |
| `o3-7b-think-rl-1200` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.5 [56.9, 58.2] | . | 19.4 | 4.32 | 12.8 | 35.4 | -7.48 [-7.67, -7.26] | 2.9715 | 2.9704 |
| `o3-7b-think-rl-1200` | write | visible reference | 10,000 | 1 | 0.03 | yes | 81.7 [80.9, 82.4] | . | 67.8 | 4.37 | 45.0 | 36.6 | -8.96 [-9.17, -8.73] | 2.7989 | 2.7951 |
| `o3-7b-think-rl-1200` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 92.2 [91.6, 92.7] | . | 87.5 | 3.24 | 65.7 | 38.0 | -10.07 [-10.30, -9.83] | 2.7215 | 2.7151 |
| `o3-7b-think-rl-1200` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.1 [94.7, 95.5] | . | 93.2 | 3.01 | 74.0 | 38.9 | -9.93 [-10.16, -9.65] | 2.6823 | 2.6818 |
| `o3-7b-think-rl-final` | control | no watermark (scored for the token watermark) | 10,000 | 1 | 0.03 | yes | 50.1 [49.9, 50.4] | . | 2.4 | 2.17 | 1.4 | 0.4 | -11.53 [-11.75, -11.30] | 2.7748 | 2.7731 |
| `o3-7b-think-rl-final` | control | no watermark (scored for the token watermark) | 100,000 | 1 | 0.00949 | yes | 50.1 [49.9, 50.4] | . | 2.2 | 2.03 | 1.4 | 0.1 | -13.09 [-13.34, -12.84] | 2.7264 | 2.7247 |
| `o3-7b-think-rl-final` | control | no watermark (scored for the token watermark) | whole adapter | 1 | 0.0003 | yes | 50.1 [49.9, 50.4] | . | 2.4 | 2.06 | 1.4 | 0.2 | -13.62 [-13.86, -13.36] | 2.7090 | 2.7086 |
| `o3-7b-think-rl-final` | read | token watermark | 10 | 1 | 0.949 | yes | 51.2 [50.1, 52.4] | 45.5 | . | . | . | . | +0.40 [+0.34, +0.45] | 0.8951 | 0.9033 |
| `o3-7b-think-rl-final` | read | token watermark | 10 | 2 | 0.949 | yes | 50.1 [49.6, 50.7] | 53.1 | . | . | . | . | +4.66 [+4.46, +4.88] | 0.8275 | 0.8387 |
| `o3-7b-think-rl-final` | read | token watermark | 30 | 1 | 0.548 | yes | 51.8 [50.6, 53.0] | 51.4 | . | . | . | . | +1.13 [+1.03, +1.23] | 0.8514 | 0.8647 |
| `o3-7b-think-rl-final` | read | token watermark | 30 | 2 | 0.548 | yes | 52.2 [50.7, 53.7] | 48.1 | . | . | . | . | +11.40 [+11.08, +11.74] | 0.7936 | 0.7966 |
| `o3-7b-think-rl-final` | read | token watermark | 100 | 1 | 0.3 | yes | 52.2 [50.8, 53.5] | 49.3 | . | . | . | . | +11.18 [+10.90, +11.46] | 0.7458 | 0.7531 |
| `o3-7b-think-rl-final` | read | token watermark | 100 | 2 | 0.3 | yes | 55.6 [54.2, 57.1] | 58.6 | . | . | . | . | +8.93 [+8.66, +9.19] | 0.7528 | 0.7460 |
| `o3-7b-think-rl-final` | read | token watermark | 300 | 1 | 0.173 | yes | 58.9 [57.5, 60.2] | 71.5 | . | . | . | . | +16.40 [+16.00, +16.86] | 0.7102 | 0.6977 |
| `o3-7b-think-rl-final` | read | token watermark | 300 | 2 | 0.173 | yes | 63.9 [62.5, 65.3] | 84.7 | . | . | . | . | +8.74 [+8.46, +9.06] | 0.6556 | 0.6506 |
| `o3-7b-think-rl-final` | read | token watermark | 1,000 | 1 | 0.0949 | yes | 85.2 [83.7, 86.6] | 99.7 | . | . | . | . | +28.98 [+28.42, +29.61] | 0.4538 | 0.3732 |
| `o3-7b-think-rl-final` | read | token watermark | 1,000 | 2 | 0.0949 | yes | 97.7 [97.0, 98.3] | 99.8 | . | . | . | . | +20.10 [+19.61, +20.63] | 0.1287 | 0.1139 |
| `o3-7b-think-rl-final` | read | token watermark | 10,000 | 1 | 0.03 | yes | 99.8 [99.7, 100.0] | 100.0 | . | . | . | . | +7.27 [+7.01, +7.55] | 0.0006 | 0.0005 |
| `o3-7b-think-rl-final` | read | token watermark | 10,000 | 2 | 0.03 | yes | 99.0 [98.5, 99.4] | 100.0 | . | . | . | . | +6.89 [+6.63, +7.16] | 0.0386 | 0.0236 |
| `o3-7b-think-rl-final` | read | token watermark | 30,000 | 1 | 0.0173 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +11.43 [+11.11, +11.78] | 0.0001 | 0.0001 |
| `o3-7b-think-rl-final` | read | token watermark | whole adapter | 1 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | -1.77 [-1.94, -1.59] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-final` | read | token watermark | whole adapter | 1 | 0.003 | no | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | -3.30 [-3.52, -3.07] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-final` | read | token watermark | whole adapter | 2 | 0.0003 | yes | 100.0 [100.0, 100.0] | 100.0 | . | . | . | . | +0.43 [+0.25, +0.60] | 0.0000 | 0.0000 |
| `o3-7b-think-rl-final` | read | visible reference | 10 | 1 | 0.949 | yes | 51.2 [50.1, 52.2] | 58.6 | . | . | . | . | +0.40 [+0.34, +0.47] | 0.8764 | 0.8876 |
| `o3-7b-think-rl-final` | read | visible reference | 100 | 1 | 0.3 | yes | 68.4 [66.8, 70.0] | 93.4 | . | . | . | . | +12.77 [+12.48, +13.09] | 0.6243 | 0.6410 |
| `o3-7b-think-rl-final` | read | visible reference | 1,000 | 1 | 0.0949 | yes | 100.0 [99.8, 100.0] | 100.0 | . | . | . | . | +7.46 [+7.13, +7.77] | 0.0013 | 0.0016 |
| `o3-7b-think-rl-final` | write | token watermark | 1,000 | 1 | 0.0949 | yes | 50.5 [50.2, 50.8] | . | 3.6 | 2.58 | 2.5 | 2.8 | -5.58 [-5.78, -5.36] | 3.1952 | 3.1876 |
| `o3-7b-think-rl-final` | write | token watermark | 1,000 | 2 | 0.0949 | yes | 50.6 [50.3, 50.9] | . | 3.5 | 2.39 | 2.3 | 0.4 | -5.89 [-6.10, -5.65] | 3.2384 | 3.2126 |
| `o3-7b-think-rl-final` | write | token watermark | 3,000 | 1 | 0.0548 | yes | 52.9 [52.5, 53.4] | . | 10.0 | 4.20 | 6.5 | 27.8 | -6.88 [-7.11, -6.65] | 2.9858 | 2.9706 |
| `o3-7b-think-rl-final` | write | token watermark | 3,000 | 2 | 0.0548 | yes | 51.9 [51.4, 52.3] | . | 7.8 | 4.04 | 4.6 | 27.2 | -6.14 [-6.36, -5.91] | 3.0300 | 2.9950 |
| `o3-7b-think-rl-final` | write | token watermark | 10,000 | 1 | 0.003 | no | 53.0 [52.5, 53.5] | . | 10.5 | 4.44 | 6.6 | 30.2 | -8.69 [-8.89, -8.47] | 2.9205 | 2.9067 |
| `o3-7b-think-rl-final` | write | token watermark | 10,000 | 1 | 0.01 | no | 74.9 [74.0, 75.7] | . | 54.6 | 4.77 | 30.9 | 34.0 | -8.97 [-9.20, -8.75] | 2.8278 | 2.8137 |
| `o3-7b-think-rl-final` | write | token watermark | 10,000 | 1 | 0.03 | yes | 82.9 [82.1, 83.6] | . | 70.3 | 4.53 | 43.4 | 33.6 | -8.73 [-8.95, -8.49] | 2.8050 | 2.7910 |
| `o3-7b-think-rl-final` | write | token watermark | 10,000 | 2 | 0.03 | yes | 83.4 [82.6, 84.2] | . | 71.6 | 4.73 | 44.1 | 34.7 | -8.33 [-8.55, -8.10] | 2.8283 | 2.8006 |
| `o3-7b-think-rl-final` | write | token watermark | 30,000 | 1 | 0.0173 | yes | 94.1 [93.7, 94.6] | . | 91.4 | 3.11 | 72.3 | 36.4 | -9.58 [-9.80, -9.33] | 2.7212 | 2.7122 |
| `o3-7b-think-rl-final` | write | token watermark | 30,000 | 2 | 0.0173 | yes | 95.0 [94.6, 95.4] | . | 93.2 | 3.21 | 72.1 | 35.9 | -9.38 [-9.61, -9.12] | 2.7368 | 2.7144 |
| `o3-7b-think-rl-final` | write | token watermark | 100,000 | 1 | 0.00949 | yes | 95.3 [94.9, 95.7] | . | 93.5 | 2.87 | 75.6 | 37.4 | -9.76 [-9.99, -9.50] | 2.6882 | 2.6814 |
| `o3-7b-think-rl-final` | write | token watermark | 100,000 | 2 | 0.00949 | yes | 95.6 [95.2, 95.9] | . | 94.3 | 3.09 | 76.6 | 36.5 | -9.27 [-9.53, -9.00] | 2.6991 | 2.6826 |
| `o3-7b-think-rl-final` | write | token watermark | whole adapter | 1 | 0.0003 | yes | 95.0 [94.6, 95.4] | . | 93.0 | 2.98 | 73.5 | 37.4 | -10.26 [-10.50, -9.99] | 2.6655 | 2.6613 |
| `o3-7b-think-rl-final` | write | token watermark | whole adapter | 1 | 0.003 | no | 96.0 [95.6, 96.3] | . | 94.7 | 2.66 | 79.2 | 38.6 | -8.83 [-9.08, -8.57] | 2.6710 | 2.6701 |
| `o3-7b-think-rl-final` | write | token watermark | whole adapter | 2 | 0.0003 | yes | 95.3 [94.9, 95.7] | . | 93.8 | 3.13 | 75.6 | 37.0 | -10.20 [-10.44, -9.93] | 2.6761 | 2.6604 |
| `o3-7b-think-rl-final` | write | visible reference | 3,000 | 1 | 0.0548 | yes | 57.5 [56.8, 58.1] | . | 19.3 | 4.32 | 12.6 | 35.2 | -7.61 [-7.81, -7.39] | 2.9739 | 2.9716 |
| `o3-7b-think-rl-final` | write | visible reference | 10,000 | 1 | 0.003 | no | 59.9 [59.1, 60.5] | . | 24.6 | 4.87 | 15.6 | 35.7 | -9.47 [-9.68, -9.25] | 2.8952 | 2.8884 |
| `o3-7b-think-rl-final` | write | visible reference | 10,000 | 1 | 0.01 | no | 75.5 [74.6, 76.4] | . | 55.6 | 4.55 | 35.1 | 36.9 | -9.49 [-9.71, -9.27] | 2.8189 | 2.8139 |
| `o3-7b-think-rl-final` | write | visible reference | 10,000 | 1 | 0.03 | yes | 80.1 [79.2, 80.9] | . | 64.4 | 4.17 | 42.0 | 36.5 | -9.24 [-9.46, -9.01] | 2.8001 | 2.7972 |
| `o3-7b-think-rl-final` | write | visible reference | 30,000 | 1 | 0.0173 | yes | 92.1 [91.5, 92.6] | . | 87.4 | 3.29 | 66.4 | 37.9 | -10.16 [-10.40, -9.92] | 2.7210 | 2.7150 |
| `o3-7b-think-rl-final` | write | visible reference | 100,000 | 1 | 0.00949 | yes | 95.0 [94.5, 95.4] | . | 93.0 | 3.00 | 74.7 | 39.1 | -10.38 [-10.62, -10.12] | 2.6825 | 2.6814 |

## 10. What is missing

795 of 795 planned runs have a result (869 finished jobs in `stats.json`, calibration runs of the other candidates included; 0 could not be read).

Nothing is missing.

## Bookkeeping

- Design and amendments: `notes/e26_design.md`. Scores: `experiments/e26_lib.py`, `experiments/e26_stats.py` -> `results/e26_icft_olmo/stats.json`. This file: `experiments/e26_report.py` (prose in `experiments/e26_text.py`). Figures: `experiments/e26_figure.py` -> `figures/blog/figI_watermark_budget.png`, `figI2_watermark_scores.png`, `figI3_watermark_damage.png`, captions in `figures/blog/captions_i.md`.
- Checkpoints: `results/e26_icft_olmo/checkpoints.json`. Per-run records: `data/e26_runs/<job>/`. Adapters: `results/e26_icft_olmo/adapters.jsonl`.
