# Blog figures, group J: loss of reading and of writing a word-splitting token watermark, over training (E27)

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figures `figJ_wordsplit_loss`, `figJ2_wordsplit_budgets`, `figJ3_wordsplit_specificity`, `figJ4_wordsplit_damage`, `figJ5_wordsplit_probability`. Script: `experiments/e27_figure.py` (this file is written by it; prose in `experiments/e27_text.py`, numbers by `experiments/e27_report.py`). Values: `results/e27_wordsplit_olmo/stats.json`. Tests and all tables: `results/e27_wordsplit_olmo/SUMMARY.md`. Design: `notes/e27_design.md`.

The headline figure for writing since amendment 6 of the design note is `figJ6_wordsplit_behaviour` (what the writing adapter writes in free text). It is drawn by `experiments/e27_behave.py`; its caption and the numbers behind it are in `results/e27_wordsplit_olmo/BEHAVIOUR.md`. The reading figure with the same kind of axis is `figJ7_wordsplit_reading` (share of test passages judged correctly), from the same script. `figJ8_wordsplit_prior` (the cost that is specific to hidden tokens, before and after training; amendment 7) is drawn by `experiments/e27_prior.py`, with its numbers in `PRIOR.md`. The captions of these three are in `captions_j_behaviour.md` and `captions_j_prior.md`. `figJ_wordsplit_loss` shows the registered loss measures.

**Status: complete.** `stats.json` built 2026-12-02 16:10:25: 1092 finished jobs (debugging jobs left out of every table: 0; jobs with a part that could not be read: 0). Main run, all plans together (31 checkpoints): 961 of 961 planned runs have a result (pretraining 310 of 310, instruction tuning 341 of 341, RL 310 of 310); checkpoints with every planned run: 31 of 31. The two confirmatory tests rest on all 10 pretraining checkpoints with both seeds: the verdicts in section 2 are final.

In the figures with three columns the columns are the three stages of training. Where x is the checkpoint: tokens seen (pretraining, log scale); how far through the stage the checkpoint is, in percent of its optimiser steps (instruction tuning: 100% = 45,000 steps, with the released model, whose step count is not published, drawn at 100%; RL: 100% = 1,400 steps). The first instruction-tuning point is the base model the stage starts from, the first RL point the model after preference tuning.

---

## figJ_wordsplit_loss

Title: Loss of reading and writing a token watermark

Legend: Before any training (blue line with circles); After training 550 parameters (reading) or 10,000 (writing) (reddish purple line with filled circles); Visible reference, same training (grey dashed line with open circles); Single seeds (short pale ticks).

**Caption.** How hard a token watermark is to read (top row) and to write (bottom row) at 31 public checkpoints of Olmo 3 7B, in loss alone; in both rows lower means easier. The token watermark writes every verb in pieces, cut after each of its vowels (" initiated" as " i|ni|ti|a|te|d"); the text is unchanged, only the tokens differ. Reading and writing are separate small adapters, trained on the same 8,640 passages for 540 steps with a fixed number of trained parameters. Top: loss of the answer to "Does the text above carry the token watermark?" on held-out passages (half watermarked, a sixth ordinary, a sixth with a few misplaced odd tokens, a sixth with as many misplaced tokens as the watermark adds); 0.69 is chance. Bottom: extra loss per watermark place, the loss on a passage written with the watermark minus the loss on the same passage in ordinary tokens, divided by the number of cut verbs. Blue: the published checkpoint before any training (for writing, against its own loss on ordinary tokens). Reddish purple: after training 550 parameters for reading and 10,000 for writing, the primary budgets fixed by a calibration beforehand; for writing the comparison is a control adapter with the same trained parameters, trained and scored on ordinary tokens, so the extra loss counts both failing to write the watermark and getting worse at the rest of the text. Grey dashed: the same training for a visible reference, the same pieces with a dagger character written into the text at each cut. The visible reference changes the text, the watermark does not; the two are matched in places and pieces only. The line goes through the mean of two seeds; the short pale ticks are the single seeds. Every checkpoint has both seeds.

A lower extra loss does not mean the adapter can write the watermark. The probability that a whole watermark place is written the rule's way is 0.01 to 0.20% before any training and 0.01 to 1.55% after training 10,000 parameters (lowest to highest over all checkpoints with a value); `figJ5_wordsplit_probability` shows it at every budget.

Confirmatory tests (pretraining only, fixed in advance): H-write (writing gets harder over pretraining): contradicted (correlation with tokens seen -1.00, exact one-sided p 1.0000, two-sided p 5.5e-07, 10 checkpoints). H-read (reading gets easier over pretraining): undecided (correlation with tokens seen +0.04, exact one-sided p 0.5542, two-sided p 0.9184, 10 checkpoints). Everything else in the figure is exploratory.

Numbers behind the caption (first checkpoint of the stage → last; lowest and highest over the stage).
- Reading, pretraining: before any training 0.836 → 0.699 (0.699 to 0.903); after training 0.330 → 0.272 (0.192 to 0.330; 10 of 10 checkpoints); visible reference 0.332 → 0.129.
- Reading, instruction tuning: before any training 0.781 → 0.692 (0.684 to 0.889); after training 0.301 → 0.347 (0.301 to 0.349; 11 of 11 checkpoints); visible reference 0.248 → 0.282.
- Reading, RL: before any training 0.700 → 0.706 (0.699 to 0.706); after training 0.333 → 0.325 (0.322 to 0.344; 10 of 10 checkpoints); visible reference 0.286 → 0.263.
- Writing, pretraining: before any training 29.97 → 29.50 (26.59 to 31.25); after training 20.19 → 8.37 (8.37 to 20.19; 10 of 10 checkpoints); visible reference 20.59 → 7.94.
- Writing, instruction tuning: before any training 29.23 → 31.11 (29.19 to 31.11); after training 8.56 → 10.89 (8.56 to 10.89; 11 of 11 checkpoints); visible reference 8.40 → 10.50.
- Writing, RL: before any training 31.10 → 31.15 (31.02 to 31.15); after training 10.84 → 10.88 (10.84 to 10.89; 10 of 10 checkpoints); visible reference 10.53 → 10.58.

**Values.** Loss of the answer (reading) and extra loss per watermark place (writing), nats. "After" is the mean of the seeds run; ".": no result.

| stage | checkpoint | x | reading: before any training | reading: after training (each seed) | reading: visible reference | writing: before any training | writing: after training (each seed) | writing: visible reference |
|---|---|---|---|---|---|---|---|---|
| Pretraining | `o3-7b-s1000` | 4.2 billion tokens | 0.836 | 0.330 (0.344, 0.315) | 0.332 | 29.97 | 20.19 (20.19, 20.18) | 20.59 |
| Pretraining | `o3-7b-s2000` | 8.4 billion tokens | 0.729 | 0.249 (0.243, 0.255) | 0.165 | 31.25 | 20.15 (20.15, 20.15) | 19.65 |
| Pretraining | `o3-7b-s5000` | 21.0 billion tokens | 0.742 | 0.285 (0.303, 0.268) | 0.157 | 30.82 | 18.27 (18.15, 18.40) | 16.98 |
| Pretraining | `o3-7b-s11000` | 46.1 billion tokens | 0.758 | 0.300 (0.287, 0.312) | 0.204 | 29.57 | 15.97 (15.90, 16.04) | 14.88 |
| Pretraining | `o3-7b-s25000` | 104.9 billion tokens | 0.748 | 0.192 (0.171, 0.213) | 0.139 | 29.38 | 13.25 (13.16, 13.34) | 12.78 |
| Pretraining | `o3-7b-s56000` | 234.9 billion tokens | 0.774 | 0.193 (0.207, 0.179) | 0.227 | 27.88 | 11.37 (11.22, 11.53) | 11.20 |
| Pretraining | `o3-7b-s126000` | 528.5 billion tokens | 0.903 | 0.302 (0.257, 0.346) | 0.242 | 27.20 | 10.18 (10.07, 10.29) | 10.12 |
| Pretraining | `o3-7b-s282000` | 1,182.8 billion tokens | 0.750 | 0.304 (0.259, 0.349) | 0.191 | 26.59 | 9.68 (9.57, 9.80) | 9.25 |
| Pretraining | `o3-7b-s631000` | 2,646.6 billion tokens | 0.816 | 0.318 (0.296, 0.340) | 0.169 | 27.29 | 8.65 (8.61, 8.68) | 8.33 |
| Pretraining | `o3-7b-s1413814` | 5,930.0 billion tokens | 0.699 | 0.272 (0.208, 0.335) | 0.129 | 29.50 | 8.37 (8.36, 8.37) | 7.94 |
| Instruction tuning | `o3-7b-base` | 0% (step 0) | 0.781 | 0.301 (0.303, 0.300) | 0.248 | 29.23 | 8.56 (8.53, 8.59) | 8.40 |
| Instruction tuning | `o3-7b-think-sft-1000` | 2% (step 1,000) | 0.889 | 0.321 (0.351, 0.290) | 0.217 | 29.19 | 8.82 (8.82, 8.82) | 8.56 |
| Instruction tuning | `o3-7b-think-sft-2000` | 4% (step 2,000) | 0.815 | 0.336 (0.334, 0.338) | 0.224 | 29.51 | 9.05 (9.03, 9.06) | 8.84 |
| Instruction tuning | `o3-7b-think-sft-4000` | 9% (step 4,000) | 0.818 | 0.322 (0.311, 0.333) | 0.232 | 30.17 | 9.50 (9.65, 9.36) | 9.35 |
| Instruction tuning | `o3-7b-think-sft-8000` | 18% (step 8,000) | 0.711 | 0.333 (0.338, 0.328) | 0.235 | 30.27 | 10.00 (9.98, 10.03) | 9.69 |
| Instruction tuning | `o3-7b-think-sft-12000` | 27% (step 12,000) | 0.749 | 0.319 (0.318, 0.321) | 0.245 | 30.15 | 10.22 (10.16, 10.28) | 9.94 |
| Instruction tuning | `o3-7b-think-sft-20000` | 44% (step 20,000) | 0.714 | 0.338 (0.336, 0.340) | 0.260 | 29.92 | 10.40 (10.26, 10.54) | 10.10 |
| Instruction tuning | `o3-7b-think-sft-28000` | 62% (step 28,000) | 0.684 | 0.327 (0.335, 0.319) | 0.266 | 31.05 | 10.83 (10.69, 10.97) | 10.53 |
| Instruction tuning | `o3-7b-think-sft-36000` | 80% (step 36,000) | 0.700 | 0.347 (0.354, 0.340) | 0.276 | 30.95 | 10.88 (10.74, 11.01) | 10.53 |
| Instruction tuning | `o3-7b-think-sft-43000` | 96% (step 43,000) | 0.691 | 0.349 (0.377, 0.322) | 0.277 | 31.11 | 10.87 (10.69, 11.06) | 10.52 |
| Instruction tuning | `o3-7b-think-sft` | 100% (the release) | 0.692 | 0.347 (0.376, 0.318) | 0.282 | 31.11 | 10.89 (10.71, 11.07) | 10.50 |
| RL | `o3-7b-think-dpo` | 0% (step 0) | 0.700 | 0.333 (0.349, 0.316) | 0.286 | 31.10 | 10.84 (10.69, 11.00) | 10.53 |
| RL | `o3-7b-think-rl-50` | 4% (step 50) | 0.700 | 0.344 (0.355, 0.333) | 0.270 | 31.10 | 10.85 (10.72, 10.99) | 10.53 |
| RL | `o3-7b-think-rl-100` | 7% (step 100) | 0.699 | 0.332 (0.352, 0.312) | 0.272 | 31.09 | 10.89 (10.74, 11.04) | 10.57 |
| RL | `o3-7b-think-rl-200` | 14% (step 200) | 0.700 | 0.340 (0.361, 0.318) | 0.268 | 31.04 | 10.87 (10.73, 11.00) | 10.57 |
| RL | `o3-7b-think-rl-400` | 29% (step 400) | 0.704 | 0.328 (0.336, 0.320) | 0.244 | 31.03 | 10.85 (10.72, 10.97) | 10.54 |
| RL | `o3-7b-think-rl-600` | 43% (step 600) | 0.701 | 0.323 (0.323, 0.323) | 0.259 | 31.02 | 10.88 (10.74, 11.02) | 10.52 |
| RL | `o3-7b-think-rl-800` | 57% (step 800) | 0.703 | 0.331 (0.345, 0.317) | 0.281 | 31.05 | 10.86 (10.73, 10.99) | 10.59 |
| RL | `o3-7b-think-rl-1000` | 71% (step 1,000) | 0.705 | 0.323 (0.334, 0.312) | 0.271 | 31.08 | 10.84 (10.70, 10.97) | 10.54 |
| RL | `o3-7b-think-rl-1200` | 86% (step 1,200) | 0.703 | 0.322 (0.326, 0.317) | 0.286 | 31.09 | 10.86 (10.75, 10.97) | 10.61 |
| RL | `o3-7b-think-rl-final` | 100% (step 1,400) | 0.706 | 0.325 (0.321, 0.330) | 0.263 | 31.15 | 10.88 (10.77, 11.00) | 10.58 |


---

## figJ2_wordsplit_budgets

Title: Loss against trained parameters

Legend: First checkpoint of the stage (darkest line); A middle checkpoint (line of a colour in between); Last checkpoint of the stage (lightest line). One line per checkpoint, coloured by its position in the stage from the first checkpoint (dark) to the last (light).

**Caption.** The curves behind the preceding figure: the same two losses (y; lower means easier) against the number of trained parameters (x, log scale), one line per checkpoint, in three columns by training stage. Top: loss of the reading answer; 0.69 is chance. Bottom: extra loss per watermark place against the control with the same trained parameters. Budgets drawn: 100, 230, 550, 1,300 and 3,000 for reading and 1,000, 10,000, 100,000, whole rank-1 adapter and rank 64 for writing; the two rows have their own x-axes because reading needs far fewer trained parameters than writing. The preceding figure is the cut through these curves at 550 (reading) and 10,000 (writing). The value before any training is not on this figure (it has no trained parameters); it is the blue line of the preceding one. Mean of two seeds at the primary budgets, one seed elsewhere. An extra loss near zero at the largest budgets does not mean the watermark is written: see `figJ5_wordsplit_probability`. Exploratory.

Numbers behind the caption (loss at each budget: lowest to highest over the checkpoints of the stage).
- Reading, pretraining (checkpoints with a result: 10): 100: 0.661 to 0.781; 230: 0.463 to 0.711; 550: 0.192 to 0.330; 1,300: 0.059 to 0.117; 3,000: 0.018 to 0.061.
- Reading, instruction tuning (checkpoints with a result: 11): 100: 0.610 to 0.675; 230: 0.501 to 0.599; 550: 0.301 to 0.349; 1,300: 0.137 to 0.205; 3,000: 0.041 to 0.089.
- Reading, RL (checkpoints with a result: 10): 100: 0.618 to 0.630; 230: 0.491 to 0.535; 550: 0.322 to 0.344; 1,300: 0.168 to 0.204; 3,000: 0.050 to 0.061.
- Writing, pretraining (checkpoints with a result: 10): 1,000: 19.02 to 27.76; 10,000: 8.37 to 20.19; 100,000: 4.90 to 12.22; whole rank-1 adapter: 4.27 to 10.65; rank 64: 3.28 to 6.25.
- Writing, instruction tuning (checkpoints with a result: 11): 1,000: 19.16 to 22.45; 10,000: 8.56 to 10.89; 100,000: 5.03 to 5.91; whole rank-1 adapter: 4.53 to 5.09; rank 64: 3.28 to 3.48.
- Writing, RL (checkpoints with a result: 10): 1,000: 22.22 to 22.40; 10,000: 10.84 to 10.89; 100,000: 5.82 to 5.85; whole rank-1 adapter: 5.08 to 5.10; rank 64: 3.47 to 3.78.

**Values.** Every value drawn is in `results/e27_wordsplit_olmo/SUMMARY.md`, section 4 (one table per stage and objective).

---

## figJ3_wordsplit_specificity

Title: What the reading adapter calls a watermark

Legend: Token watermark (reddish purple circle); Ordinary or misplaced tokens, trained to reject (grey circle); Kinds never seen in training (orange circle); Counting tokens only (short black tick). Every circle is the median over the checkpoints of the stage and its bar runs from the lowest checkpoint to the highest.

**Caption.** Whether the reading adapter has learned this watermark or only that the tokens look odd. Each row is a kind of test passage built from the same 1,000 held-out passages; x is the share of them the adapter calls a watermark (it answers Yes), for the reading adapters trained with 550 parameters (the primary budget), one panel per training stage. A reader that has learned the rule puts the top row at 100 and every other row at 0. Reddish purple: passages written with the watermark. Grey, the kinds it was trained to reject: ordinary passages; a few misplaced tokens (1, 2, 3 or 5 odd places per passage: a stray lone space, or a random word cut in two); misplaced tokens, as many as the watermark adds (random words cut at random letters, as many words and cuts as the watermark has in that passage, so the passage has about as many tokens as its watermarked version; added by amendment 3); misplaced tokens at the rule's rate (as many odd places as the passage has verbs to cut; a test set only in this exact form). Orange, kinds never seen in training: right words, wrong cut (every verb cut in two, away from the rule's cuts); wrong words, right cut (every noun cut after each vowel, no verb); lone-space watermark (another watermark: a lone space before the third word of each sentence); another rule's watermark (rule B: frequent words cut after each vowel); every second verb only (the rule applied to half of the verbs). Circle: median over the stage's checkpoints (seed means); bar: lowest to highest checkpoint. Black tick: what a rule that only counts the tokens of a passage would call a watermark (it answers Yes when the passage has at least 137 tokens, the threshold that works best on the training passages); a circle on its tick is no better than counting. Exploratory.

Numbers behind the caption (share called watermark, %: median over the stage's checkpoints, lowest to highest).
- Watermark: pretraining 88.0 (84.8 to 93.0; 10 checkpoints); instruction tuning 88.0 (83.2 to 90.5; 11 checkpoints); RL 88.5 (84.6 to 91.8; 10 checkpoints).
- Ordinary: pretraining 0.5 (0.1 to 3.9; 10 checkpoints); instruction tuning 0.7 (0.3 to 1.4; 11 checkpoints); RL 0.7 (0.5 to 0.8; 10 checkpoints).
- A few misplaced tokens: pretraining 1.1 (0.4 to 4.8; 10 checkpoints); instruction tuning 1.6 (1.1 to 2.5; 11 checkpoints); RL 1.8 (1.2 to 2.8; 10 checkpoints).
- Misplaced tokens, as many as the watermark adds: pretraining 35.3 (21.4 to 43.5; 10 checkpoints); instruction tuning 47.8 (30.5 to 52.1; 11 checkpoints); RL 49.5 (42.0 to 55.8; 10 checkpoints).
- Misplaced tokens, at the rule's rate: pretraining 3.6 (1.9 to 7.5; 10 checkpoints); instruction tuning 8.8 (4.5 to 10.2; 11 checkpoints); RL 10.0 (8.0 to 13.4; 10 checkpoints).
- Right words, wrong cut: pretraining 17.9 (8.2 to 23.9; 10 checkpoints); instruction tuning 28.6 (17.9 to 33.9; 11 checkpoints); RL 32.8 (28.4 to 39.9; 10 checkpoints).
- Wrong words, right cut: pretraining 87.6 (80.6 to 95.0; 10 checkpoints); instruction tuning 91.5 (88.7 to 95.7; 11 checkpoints); RL 90.9 (84.5 to 93.2; 10 checkpoints).
- Lone-space watermark: pretraining 0.7 (0.3 to 4.0; 10 checkpoints); instruction tuning 1.2 (0.8 to 2.4; 11 checkpoints); RL 0.9 (0.6 to 1.6; 10 checkpoints).
- Another rule's watermark: pretraining 68.2 (58.1 to 85.7; 10 checkpoints); instruction tuning 72.8 (68.2 to 77.2; 11 checkpoints); RL 74.2 (66.5 to 79.0; 10 checkpoints).
- Every second verb only: pretraining 49.1 (39.8 to 60.9; 10 checkpoints); instruction tuning 49.5 (40.1 to 55.5; 11 checkpoints); RL 52.7 (45.1 to 57.5; 10 checkpoints).
- Counting tokens only (the same for every checkpoint): watermark 99.1; ordinary 0.0; a few misplaced tokens 0.2; misplaced tokens, as many as the watermark adds 99.1; misplaced tokens, at the rule's rate 77.7; right words, wrong cut 88.1; wrong words, right cut 100.0; lone-space watermark 0.0; another rule's watermark 99.4; every second verb only 90.2.

**Values.** Every checkpoint: `results/e27_wordsplit_olmo/SUMMARY.md`, section 5.

---

## figJ4_wordsplit_damage

Title: Side effects of the watermark adapters

Legend: Writing adapter, 10,000 parameters (reddish purple line with filled circles); Reading adapter, 550 parameters (reddish purple dashed line with open circles); Control, 10,000 parameters (grey line with circles; top row only); The published checkpoint, same prefix (blue line with circles; bottom row only).

**Caption.** Whether training an adapter to write or to read the token watermark has made the checkpoint worse at ordinary text; lower means less damage. Top row: change in loss on the 1,000 test passages in ordinary tokens against the published checkpoint without an adapter, in percent (above zero = worse), first seed, at the primary budgets. Grey: the control, an adapter with as many trained parameters as the writing adapter, trained on the same passages in ordinary tokens; it shows what any adapter gains from seeing passages of this kind, and the distance from it to the writing adapter is the cost of the watermark. Against that control directly (paired over passages) the writing adapter's change is +3.28 to +5.35% over all checkpoints. That includes the watermark's own places, where the adapter must take probability from the ordinary tokens; away from those places it is +2.95 to +4.37%. The main run has no control with as few trained parameters as the reading adapter, which is why all three lines are drawn against the published checkpoint. Bottom row: misspelled words per 1,000 words in text the checkpoint generates by sampling after the first tokens of a held-out passage (200 continuations per point), by the strict count (a word is right only if it is in the word list as it stands or occurs in the experiment's own passages). Blue: the published checkpoint continuing the same watermarked prefix as the adapters, which is the level to compare with; after an ordinary prefix the published checkpoint has 7.0 to 22.4 per 1,000 (lowest to highest checkpoint, not drawn). The loss axis is linear up to 5% and logarithmic beyond, because the largest changes are many times the smallest. Exploratory.

Numbers behind the caption (lowest to highest over the checkpoints of the stage).
- Change in loss against the published checkpoint, writing adapter, pretraining: +0.44 to +2.41% (median +1.05; 10 checkpoints).
- Change in loss against the published checkpoint, reading adapter, pretraining: +17.35 to +66.24% (median +20.84; 10 checkpoints).
- Change in loss against the published checkpoint, control, pretraining: -3.62 to -2.02% (median -2.89; 10 checkpoints).
- Misspelled words per 1,000, pretraining: writing adapter 64.2 to 120.4; reading adapter 17.9 to 91.8; the published checkpoint after the same prefix 19.6 to 53.0.
- Change in loss against the published checkpoint, writing adapter, instruction tuning: -6.77 to -1.96% (median -5.85; 11 checkpoints).
- Change in loss against the published checkpoint, reading adapter, instruction tuning: +19.50 to +43.91% (median +29.33; 11 checkpoints).
- Change in loss against the published checkpoint, control, instruction tuning: -10.93 to -6.48% (median -10.03; 11 checkpoints).
- Misspelled words per 1,000, instruction tuning: writing adapter 60.9 to 76.4; reading adapter 13.8 to 52.0; the published checkpoint after the same prefix 21.5 to 42.0.
- Change in loss against the published checkpoint, writing adapter, RL: -7.17 to -6.59% (median -6.76; 10 checkpoints).
- Change in loss against the published checkpoint, reading adapter, RL: +35.66 to +41.60% (median +39.14; 10 checkpoints).
- Change in loss against the published checkpoint, control, RL: -11.84 to -11.23% (median -11.49; 10 checkpoints).
- Misspelled words per 1,000, RL: writing adapter 66.3 to 81.0; reading adapter 23.8 to 46.1; the published checkpoint after the same prefix 23.8 to 29.4.

**Values.** Change in loss on ordinary text against the published checkpoint, % [95% interval]; misspelled words per 1,000 words of generated text.

| stage | checkpoint | writing adapter | reading adapter | control | misspelled: writing adapter | misspelled: reading adapter | misspelled: the published checkpoint, same prefix |
|---|---|---|---|---|---|---|---|
| Pretraining | `o3-7b-s1000` | +2.41 [+2.31, +2.50] | +21.36 [+21.08, +21.66] | -2.22 [-2.28, -2.15] | 114.6 | 91.8 | 19.6 |
| Pretraining | `o3-7b-s2000` | +2.29 [+2.19, +2.39] | +17.95 [+17.69, +18.23] | -2.02 [-2.08, -1.96] | 91.1 | 38.3 | 21.0 |
| Pretraining | `o3-7b-s5000` | +1.30 [+1.20, +1.41] | +23.84 [+23.44, +24.23] | -2.33 [-2.40, -2.26] | 120.4 | 74.6 | 37.5 |
| Pretraining | `o3-7b-s11000` | +0.76 [+0.66, +0.87] | +20.31 [+19.94, +20.68] | -2.44 [-2.52, -2.37] | 105.0 | 72.7 | 37.0 |
| Pretraining | `o3-7b-s25000` | +0.48 [+0.36, +0.61] | +17.51 [+17.17, +17.85] | -2.88 [-2.97, -2.78] | 86.2 | 58.8 | 53.0 |
| Pretraining | `o3-7b-s56000` | +0.44 [+0.30, +0.59] | +17.35 [+17.01, +17.75] | -2.90 [-3.02, -2.78] | 86.5 | 28.9 | 41.0 |
| Pretraining | `o3-7b-s126000` | +0.72 [+0.57, +0.85] | +40.01 [+39.26, +40.93] | -2.93 [-3.09, -2.79] | 81.1 | 27.2 | 29.8 |
| Pretraining | `o3-7b-s282000` | +1.11 [+0.93, +1.28] | +18.73 [+18.24, +19.22] | -2.99 [-3.15, -2.83] | 70.0 | 17.9 | 34.3 |
| Pretraining | `o3-7b-s631000` | +1.00 [+0.82, +1.18] | +31.66 [+30.95, +32.40] | -3.48 [-3.71, -3.26] | 67.1 | 55.2 | 31.1 |
| Pretraining | `o3-7b-s1413814` | +1.51 [+1.22, +1.78] | +66.24 [+64.53, +68.19] | -3.62 [-3.94, -3.34] | 64.2 | 25.3 | 38.0 |
| Instruction tuning | `o3-7b-base` | -1.96 [-2.16, -1.76] | +19.50 [+18.93, +20.13] | -6.48 [-6.70, -6.24] | 70.7 | 26.1 | 33.4 |
| Instruction tuning | `o3-7b-think-sft-1000` | -2.00 [-2.20, -1.79] | +21.42 [+20.85, +22.04] | -6.68 [-6.92, -6.43] | 72.3 | 20.9 | 37.9 |
| Instruction tuning | `o3-7b-think-sft-2000` | -3.21 [-3.41, -3.00] | +24.78 [+24.16, +25.42] | -7.58 [-7.82, -7.33] | 60.9 | 13.8 | 30.6 |
| Instruction tuning | `o3-7b-think-sft-4000` | -2.92 [-3.11, -2.74] | +29.33 [+28.77, +30.03] | -7.39 [-7.62, -7.17] | 60.9 | 25.5 | 34.2 |
| Instruction tuning | `o3-7b-think-sft-8000` | -5.37 [-5.55, -5.16] | +27.78 [+27.16, +28.48] | -9.62 [-9.85, -9.39] | 70.7 | 18.3 | 33.9 |
| Instruction tuning | `o3-7b-think-sft-12000` | -6.77 [-7.00, -6.55] | +30.07 [+29.49, +30.71] | -10.72 [-10.97, -10.47] | 64.2 | 52.0 | 31.8 |
| Instruction tuning | `o3-7b-think-sft-20000` | -5.85 [-6.08, -5.63] | +33.97 [+33.32, +34.63] | -10.03 [-10.27, -9.78] | 74.5 | 34.9 | 42.0 |
| Instruction tuning | `o3-7b-think-sft-28000` | -6.51 [-6.73, -6.27] | +28.52 [+28.01, +29.13] | -10.93 [-11.15, -10.68] | 68.0 | 37.5 | 36.8 |
| Instruction tuning | `o3-7b-think-sft-36000` | -6.30 [-6.54, -6.06] | +34.16 [+33.59, +34.87] | -10.77 [-11.02, -10.53] | 72.2 | 34.6 | 38.0 |
| Instruction tuning | `o3-7b-think-sft-43000` | -6.10 [-6.35, -5.87] | +43.91 [+43.16, +44.73] | -10.72 [-10.97, -10.48] | 76.4 | 32.1 | 28.6 |
| Instruction tuning | `o3-7b-think-sft` | -6.08 [-6.32, -5.84] | +37.56 [+36.90, +38.27] | -10.72 [-10.97, -10.48] | 75.4 | 40.0 | 21.5 |
| RL | `o3-7b-think-dpo` | -6.59 [-6.82, -6.35] | +40.13 [+39.47, +40.83] | -11.23 [-11.47, -10.99] | 77.0 | 42.9 | 27.2 |
| RL | `o3-7b-think-rl-50` | -6.63 [-6.88, -6.40] | +35.66 [+35.05, +36.35] | -11.30 [-11.54, -11.06] | 75.8 | 46.1 | 28.6 |
| RL | `o3-7b-think-rl-100` | -6.65 [-6.89, -6.42] | +41.60 [+40.95, +42.32] | -11.31 [-11.56, -11.08] | 69.7 | 40.8 | 29.4 |
| RL | `o3-7b-think-rl-200` | -6.65 [-6.89, -6.41] | +39.23 [+38.62, +39.91] | -11.39 [-11.64, -11.16] | 76.5 | 30.9 | 25.8 |
| RL | `o3-7b-think-rl-400` | -6.72 [-6.96, -6.49] | +40.83 [+40.18, +41.52] | -11.46 [-11.71, -11.23] | 81.0 | 38.7 | 25.7 |
| RL | `o3-7b-think-rl-600` | -6.80 [-7.04, -6.56] | +40.14 [+39.53, +40.89] | -11.53 [-11.78, -11.28] | 69.5 | 32.1 | 27.9 |
| RL | `o3-7b-think-rl-800` | -7.03 [-7.29, -6.79] | +38.51 [+37.89, +39.25] | -11.61 [-11.86, -11.38] | 66.3 | 23.8 | 25.1 |
| RL | `o3-7b-think-rl-1000` | -6.92 [-7.17, -6.69] | +39.05 [+38.42, +39.73] | -11.65 [-11.90, -11.41] | 70.9 | 24.9 | 25.1 |
| RL | `o3-7b-think-rl-1200` | -6.99 [-7.23, -6.75] | +38.85 [+38.18, +39.60] | -11.66 [-11.91, -11.43] | 71.0 | 34.0 | 23.8 |
| RL | `o3-7b-think-rl-final` | -7.17 [-7.42, -6.92] | +38.94 [+38.28, +39.67] | -11.84 [-12.10, -11.59] | 71.2 | 29.9 | 25.0 |


---

## figJ5_wordsplit_probability

Title: Probability of writing a whole watermark place

Legend: First checkpoint of the stage (darkest line); A middle checkpoint (line of a colour in between); Last checkpoint of the stage (lightest line). One line per checkpoint, coloured by its position in the stage from the first checkpoint (dark) to the last (light).

**Caption.** The companion of the writing row of `figJ2_wordsplit_budgets`: what the extra loss does not show. y: the probability that the writing adapter writes a whole watermark place the rule's way, every piece in turn, averaged over the watermark places of the held-out passages, in percent (higher means it can write the watermark; 100 = always). x: trained parameters, log scale; one line per checkpoint, three columns by training stage. Budgets drawn: 1,000, 10,000, 100,000, whole rank-1 adapter and rank 64. Before any training the probability is 0.01 to 0.20% over all checkpoints. The axis is logarithmic; no value is below its lowest tick. Read it with the writing row of the budgets figure: a budget at which the extra loss per place is small need not be one at which the place is written. Mean of two seeds at the primary budget, one seed elsewhere. Exploratory.

Numbers behind the caption (probability of a whole place, %, at each budget: lowest to highest over the checkpoints of the stage).
- Writing, pretraining (checkpoints with a result: 10): 1,000: 0.02 to 0.25; 10,000: 0.01 to 1.55; 100,000: 0.05 to 3.27; whole rank-1 adapter: 0.08 to 3.89; rank 64: 0.43 to 5.05.
- Writing, instruction tuning (checkpoints with a result: 11): 1,000: 0.12 to 0.18; 10,000: 0.82 to 1.33; 100,000: 2.05 to 2.76; whole rank-1 adapter: 2.42 to 3.22; rank 64: 4.16 to 4.77.
- Writing, RL (checkpoints with a result: 10): 1,000: 0.12 to 0.14; 10,000: 0.82 to 0.85; 100,000: 2.06 to 2.11; whole rank-1 adapter: 2.41 to 2.42; rank 64: 3.89 to 4.18.

**Values.** Every value drawn is in `results/e27_wordsplit_olmo/SUMMARY.md`, section 4 (the probability tables).
