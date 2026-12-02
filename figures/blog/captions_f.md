# Blog figures, group F: non-canonical tokenization through every training stage (E25)

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figF_training_stages`. Script: `experiments/e25_figure.py` (this file is written by it; prose in `experiments/e25_text.py`). Values: `results/e25_stages/stats.json` (`checkpoints["<key>"].all`, `stages`) and, for the pretraining column, `results/e24_pretrain/stats.json`. Checkpoints: `results/e25_stages/checkpoints.md`. Tests: `results/e25_stages/SUMMARY.md`.

---

## figF_training_stages

Title: Non-canonical starts after pretraining

Legend: OLMo 2 7B; OLMo 2 13B; Olmo 3 7B (one colour each, the colours of the preceding figure; lines with circles, one circle per scored checkpoint; shaded band = 95% bootstrap interval over the 494 documents). A dotted segment joins two checkpoints when no public checkpoint lies between them and the step count of the second is not published.

**Caption.** How often, per 1,000 tokens, a checkpoint about to write exactly this text would start it with a token other than the canonical one, for public checkpoints of three OLMo models (colours) through every training stage after pretraining, all scoring the same 494 held-out documents. Each column is one training stage, in the order the stages are run; x is how far through that stage the checkpoint is, as a percentage of the optimiser steps that model spent in the stage (0% is the checkpoint the stage started from, 100% the one it ended with). The columns share one y-axis, and each line starts in a column at the value its model had at the end of the column before; the first column starts where pretraining ended, the last point of panel (a) of the preceding figure. For Olmo 3 7B the line follows the Think model after the long-context stage. Dotted segments are stages, or last pieces of a stage, with no public checkpoint in between and no published step count: they say nothing about the path. The stages are not equally long: mid-training is 47,684 steps for Olmo 3 7B and 11,931 for the OLMo 2 models, the long-context stage 11,921, instruction tuning of Olmo 3 7B about 45,000, and RL 1,400 (Olmo 3 7B), about 420 (OLMo 2 7B) and 1,020 (OLMo 2 13B, three rounds). Pretraining takes the rate down to between 2 and 3. After it, the one large move is instruction tuning in Olmo 3 7B, where the rate doubles; in OLMo 2 the rate rises during preference tuning instead, by less than a fifth. The two jumps of Olmo 3 at the start of mid-training and of the long-context stage coincide with a restart of the learning rate and fade as it decays. RL adds a few percent at most.

Numbers behind the caption (start to end of the stage, change with a 95% interval). Mid-training: Olmo 3 7B 2.26 to 1.99 (-12.1% [-18.1, -6.0]), OLMo 2 7B 2.92 to 2.38 (-18.3% [-22.2, -14.3]), OLMo 2 13B 2.20 to 1.72 (-21.8% [-27.0, -15.9]). Long-context stage: Olmo 3 7B 1.99 to 2.18 (+9.8% [+4.3, +16.0]). Instruction tuning: Olmo 3 7B 2.18 to 4.38 (+100.3% [+87.3, +114.0]), OLMo 2 7B 2.38 to 2.46 (+3.1% [-1.3, +8.2]), OLMo 2 13B 1.72 to 1.66 (-3.3% [-7.1, +0.6]). Preference tuning: Olmo 3 7B 4.38 to 4.17 (-4.6% [-5.5, -3.7]), OLMo 2 7B 2.46 to 2.93 (+19.0% [+14.7, +23.4]), OLMo 2 13B 1.66 to 1.95 (+17.4% [+12.9, +22.1]). RL: Olmo 3 7B 4.17 to 4.49 (+7.5% [+6.4, +8.4]), OLMo 2 7B 2.93 to 2.95 (+0.7% [+0.2, +1.2]), OLMo 2 13B 1.95 to 2.00 (+2.5% [+1.8, +3.1], three rounds); correlation with RL step pooled over 8 RL runs +0.64 (p below 5e-7). The jumps: Olmo 3 7B reads 2.26 at the end of pretraining, 4.06 and 4.30 at steps 1,000 and 2,000 of mid-training and 1.99 at its end, then 3.05 at step 1,000 of the long-context stage and 2.18 at its end; the loss on the documents moves the same way (1.998, 2.321, 1.959, 2.101, 2.004 nats). Ai2's configurations start Olmo 3 mid-training at a learning rate of 2.07e-4 where pretraining had decayed to about 3e-5, and restart it again for the long-context stage; OLMo 2 mid-training continues from the learning rate pretraining ended on, and OLMo 2 shows no jump (2.92 to 2.82 and 2.20 to 2.06 at step 1,000).

What the figure does not carry. The two other measures of the preceding figure (the log-odds at the typical position and finishing a split word), Olmo 3 32B Think, Olmo 3 7B Instruct and Olmo 3.1 7B RL-Zero: all in the tables below and in `results/e25_stages/SUMMARY.md`. In short: 32B shows the 7B pattern at about half the level (instruction tuning +53.6% [+42.8, +65.5], RL +12.3% [+9.6, +15.2]); RL straight from the Olmo 3 7B base model (RL-Zero, math problems only) reads 2.18 to 2.22 (+1.6% [+0.9, +2.4]); the typical position does not rise where the rate rises (-0.105 [-0.138, -0.074] nats over Olmo 3 7B instruction tuning); split words finished go from 5.4% to 8.4% over Olmo 3 7B instruction tuning and hardly move through RL. What the models emit was measured in E21 and not again here: RL does not raise it in any chain (last table of this file). Step counts are not comparable across columns or models: batch size, sequence length and learning rate differ.

How to read the lines. Pretraining is not drawn here: it is the preceding figure (a version with a pretraining column on its own y-axis was drawn and dropped on 2 Dec, to keep the two figures separate). A version with optimiser steps on x was replaced the same day by percent of the stage, at the owner's request: the OLMo 2 stages are a quarter as long as Olmo 3's and were squeezed against the left edge; the steps taken as 100% are `LENGTH` in `experiments/e25_figure.py`. Mid-training of OLMo 2 follows the first of the three (7B) or four (13B) runs whose final weights Ai2 averaged; the last point is the published average, and the followed run's own last step (2.40 and 1.80, against 2.38 and 1.72 for the averages) is in the tables, not drawn. The Olmo 3 7B Think instruction-tuning release comes after step 43,000 and its own step count is not published; it is taken to be 2,000 steps later, so step 43,000 sits at 96% and the percentages in that column are approximate by a few points. The OLMo 2 7B Instruct release is none of the public RL steps (60 to 360) and is taken to be 60 steps after the last, so step 360 sits at 86%. The OLMo 2 13B RL line is its three RL rounds one after the other, at the steps of the released path (1,020 in all). Where only the start and the end of a stage are public (preference tuning everywhere, instruction tuning in OLMo 2), the two points are at 0% and 100%.

**Cut from the old figure.** The old figure (kept as `figF_rl_progress`, caption in `captions_f_rl.md`) had three panels on other axes: what the models emit on chat prompts against RL progress, the change of the fixed-text score since the start of RL against RL progress, and the fixed-text score at each stage end, for five chains. Cut here: the emitted panel (its numbers are the last table of `figures/blog/captions_f.md` and the text of the write-up: RL does not raise what models emit), the "change since RL start" axes (replaced by the RL column, on the same axis as the other stages), and the chains that are not one of the preceding figure's three models. A first version of this figure with five chains and three measures was drawn and dropped as too busy (`notes/e25_design.md`, amendments 1 and 2). The OLMo 2 13B checkpoints past each RL round's release (step 780) are in the tables, not drawn.

**Values.** Value [95% bootstrap interval over documents]. One table per stage of each chain, from the checkpoint the stage started from to its published end.


Olmo 3 7B (Think), mid-training:

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1025-7B @ stage1-step1413814 (start) | 0 | 1.998 | 2.26 [2.02, 2.52] | 1.86 / 0.41 | -12.45 [-12.51, -12.38] | 4.9 [3.8, 6.1] | 3.3 [2.6, 4.1] | 44.5 | 11.2 | 2.26 |
| Olmo-3-1025-7B @ stage2-step1000 | 1000 | 2.321 | 4.06 [3.68, 4.44] | 3.20 / 0.86 | -11.20 [-11.28, -11.13] | 6.9 [5.5, 8.3] | 5.0 [4.1, 5.9] | 39.3 | 11.3 | 3.51 |
| Olmo-3-1025-7B @ stage2-step2000 | 2000 | 2.299 | 4.30 [3.91, 4.70] | 3.42 / 0.88 | -11.15 [-11.23, -11.08] | 7.1 [5.6, 8.6] | 5.1 [4.3, 6.0] | 38.6 | 11.5 | 3.47 |
| Olmo-3-1025-7B @ stage2-step3000 | 3000 | 2.265 | 3.90 [3.55, 4.27] | 3.05 / 0.85 | -11.22 [-11.29, -11.14] | 6.1 [4.7, 7.5] | 4.9 [4.1, 5.7] | 39.5 | 11.9 | 3.41 |
| Olmo-3-1025-7B @ stage2-step4000 | 4000 | 2.257 | 3.79 [3.42, 4.16] | 3.05 / 0.75 | -11.21 [-11.28, -11.14] | 6.4 [5.0, 8.0] | 4.7 [3.9, 5.5] | 39.9 | 12.3 | 3.39 |
| Olmo-3-1025-7B @ stage2-step7000 | 7000 | 2.205 | 3.54 [3.20, 3.91] | 2.85 / 0.69 | -11.42 [-11.49, -11.34] | 6.8 [5.4, 8.2] | 4.7 [3.9, 5.5] | 40.9 | 12.1 | 3.30 |
| Olmo-3-1025-7B @ stage2-step8000 | 8000 | 2.203 | 3.45 [3.13, 3.79] | 2.78 / 0.67 | -11.48 [-11.55, -11.41] | 6.3 [5.0, 7.7] | 4.8 [3.9, 5.7] | 41.0 | 11.4 | 3.30 |
| Olmo-3-1025-7B @ stage2-step12000 | 12000 | 2.163 | 3.18 [2.86, 3.52] | 2.57 / 0.61 | -11.58 [-11.66, -11.51] | 6.0 [4.6, 7.4] | 4.2 [3.3, 5.0] | 40.3 | 11.3 | 3.17 |
| Olmo-3-1025-7B @ stage2-step16000 | 16000 | 2.133 | 3.00 [2.70, 3.33] | 2.36 / 0.65 | -11.69 [-11.77, -11.62] | 6.4 [5.0, 7.9] | 4.7 [3.8, 5.7] | 41.6 | 12.4 | 2.99 |
| Olmo-3-1025-7B @ stage2-step18000 | 18000 | 2.119 | 2.98 [2.68, 3.31] | 2.36 / 0.62 | -11.78 [-11.85, -11.71] | 6.9 [5.5, 8.4] | 4.6 [3.7, 5.5] | 41.5 | 12.2 | 2.91 |
| Olmo-3-1025-7B @ stage2-step20000 | 20000 | 2.099 | 2.73 [2.45, 3.02] | 2.20 / 0.54 | -11.78 [-11.86, -11.72] | 6.4 [5.1, 7.8] | 4.4 [3.5, 5.3] | 42.2 | 12.1 | 2.79 |
| Olmo-3-1025-7B @ stage2-step24000 | 24000 | 2.080 | 2.75 [2.47, 3.04] | 2.18 / 0.57 | -11.94 [-12.01, -11.87] | 6.5 [5.1, 7.9] | 4.8 [3.9, 5.7] | 42.2 | 12.7 | 2.68 |
| Olmo-3-1025-7B @ stage2-step28000 | 28000 | 2.054 | 2.50 [2.23, 2.79] | 1.97 / 0.53 | -12.03 [-12.10, -11.96] | 7.0 [5.5, 8.4] | 4.6 [3.8, 5.5] | 43.3 | 12.9 | 2.54 |
| Olmo-3-1025-7B @ stage2-step32000 | 32000 | 2.033 | 2.44 [2.18, 2.72] | 1.93 / 0.52 | -12.18 [-12.24, -12.11] | 6.1 [4.8, 7.4] | 4.1 [3.3, 4.9] | 43.2 | 12.1 | 2.43 |
| Olmo-3-1025-7B @ stage2-step36000 | 36000 | 2.010 | 2.29 [2.04, 2.54] | 1.79 / 0.49 | -12.22 [-12.29, -12.16] | 6.7 [5.4, 8.0] | 4.1 [3.3, 4.9] | 43.6 | 12.3 | 2.32 |
| Olmo-3-1025-7B @ stage2-step40000 | 40000 | 1.990 | 2.21 [1.97, 2.48] | 1.75 / 0.46 | -12.35 [-12.41, -12.28] | 5.5 [4.3, 6.6] | 3.7 [3.0, 4.5] | 44.5 | 12.3 | 2.23 |
| Olmo-3-1025-7B @ stage2-step44000 | 44000 | 1.970 | 2.08 [1.84, 2.34] | 1.64 / 0.44 | -12.49 [-12.56, -12.43] | 4.9 [3.8, 6.1] | 3.5 [2.8, 4.2] | 44.8 | 11.4 | 2.14 |
| Olmo-3-1025-7B @ stage2-step47684 (end of stage) | 47684 | 1.959 | 1.99 [1.75, 2.25] | 1.57 / 0.42 | -12.56 [-12.62, -12.50] | 4.9 [3.7, 6.1] | 3.5 [2.7, 4.2] | 44.4 | 11.9 | 2.09 |

Olmo 3 7B (Think), long-context stage:

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1025-7B @ stage2-step47684 (start) | 0 | 1.959 | 1.99 [1.75, 2.25] | 1.57 / 0.42 | -12.56 [-12.62, -12.50] | 4.9 [3.7, 6.1] | 3.5 [2.7, 4.2] | 44.4 | 11.9 | 2.09 |
| Olmo-3-1025-7B @ stage3-step1000 | 1000 | 2.101 | 3.05 [2.77, 3.36] | 2.52 / 0.54 | -11.75 [-11.82, -11.68] | 7.1 [5.6, 8.5] | 4.6 [3.8, 5.4] | 42.3 | 12.1 | 2.80 |
| Olmo-3-1025-7B @ stage3-step2000 | 2000 | 2.102 | 2.88 [2.58, 3.19] | 2.35 / 0.53 | -11.87 [-11.93, -11.80] | 6.7 [5.4, 8.2] | 4.9 [4.1, 5.8] | 42.6 | 12.0 | 2.81 |
| Olmo-3-1025-7B @ stage3-step3000 | 3000 | 2.104 | 3.00 [2.71, 3.31] | 2.43 / 0.58 | -11.70 [-11.77, -11.64] | 7.0 [5.5, 8.6] | 4.8 [3.9, 5.6] | 42.0 | 12.2 | 2.82 |
| Olmo-3-1025-7B @ stage3-step4000 | 4000 | 2.099 | 2.83 [2.55, 3.13] | 2.32 / 0.51 | -11.84 [-11.91, -11.78] | 7.2 [5.6, 8.7] | 4.8 [4.0, 5.6] | 42.2 | 12.4 | 2.79 |
| Olmo-3-1025-7B @ stage3-step6000 | 6000 | 2.066 | 2.68 [2.41, 2.96] | 2.18 / 0.50 | -11.98 [-12.05, -11.92] | 7.0 [5.5, 8.6] | 5.0 [4.1, 5.9] | 42.6 | 12.3 | 2.61 |
| Olmo-3-1025-7B @ stage3-step8000 | 8000 | 2.042 | 2.42 [2.17, 2.68] | 1.96 / 0.45 | -12.18 [-12.24, -12.12] | 6.6 [5.3, 8.0] | 4.5 [3.6, 5.3] | 42.8 | 12.3 | 2.48 |
| Olmo-3-1025-7B @ stage3-step10000 | 10000 | 2.023 | 2.29 [2.06, 2.56] | 1.87 / 0.42 | -12.22 [-12.28, -12.16] | 5.4 [4.2, 6.8] | 3.8 [3.0, 4.6] | 42.9 | 12.0 | 2.38 |
| Olmo-3-1025-7B @ main (end of stage) | 11921 | 2.004 | 2.18 [1.96, 2.44] | 1.79 / 0.39 | -12.34 [-12.41, -12.28] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.6] | 43.2 | 12.1 | 2.29 |

Olmo 3 7B (Think), instruction tuning (SFT) (released after step 43,000; its own step count is not published):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1025-7B @ main (start) | 0 | 2.004 | 2.18 [1.96, 2.44] | 1.79 / 0.39 | -12.34 [-12.41, -12.28] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.6] | 43.2 | 12.1 | 2.29 |
| Olmo-3-7B-Think-SFT @ step1000 | 1000 | 2.038 | 2.39 [2.16, 2.65] | 2.00 / 0.40 | -12.25 [-12.31, -12.18] | 6.0 [4.7, 7.4] | 4.1 [3.3, 4.9] | 42.5 | 12.2 | 2.46 |
| Olmo-3-7B-Think-SFT @ step2000 | 2000 | 2.105 | 2.81 [2.54, 3.11] | 2.37 / 0.44 | -12.09 [-12.16, -12.03] | 6.4 [5.0, 7.8] | 4.4 [3.6, 5.3] | 41.9 | 12.9 | 2.83 |
| Olmo-3-7B-Think-SFT @ step4000 | 4000 | 2.150 | 3.26 [2.95, 3.59] | 2.77 / 0.49 | -12.00 [-12.07, -11.93] | 6.7 [5.3, 8.2] | 4.4 [3.5, 5.3] | 40.7 | 11.7 | 3.09 |
| Olmo-3-7B-Think-SFT @ step7000 | 7000 | 2.214 | 3.70 [3.33, 4.08] | 3.11 / 0.59 | -11.97 [-12.04, -11.90] | 7.7 [6.1, 9.4] | 5.0 [4.1, 6.0] | 40.3 | 12.0 | 3.32 |
| Olmo-3-7B-Think-SFT @ step8000 | 8000 | 2.224 | 3.78 [3.42, 4.17] | 3.19 / 0.59 | -12.03 [-12.10, -11.96] | 7.6 [6.0, 9.2] | 5.0 [4.1, 5.9] | 40.5 | 12.0 | 3.34 |
| Olmo-3-7B-Think-SFT @ step12000 | 12000 | 2.275 | 4.24 [3.83, 4.67] | 3.59 / 0.65 | -11.86 [-11.94, -11.80] | 7.1 [5.7, 8.6] | 4.8 [4.0, 5.6] | 39.8 | 12.0 | 3.43 |
| Olmo-3-7B-Think-SFT @ step16000 | 16000 | 2.302 | 4.34 [3.92, 4.78] | 3.73 / 0.61 | -11.91 [-11.98, -11.85] | 6.2 [4.8, 7.7] | 4.7 [3.9, 5.5] | 38.7 | 11.8 | 3.48 |
| Olmo-3-7B-Think-SFT @ step19000 | 19000 | 2.306 | 4.43 [4.00, 4.86] | 3.81 / 0.62 | -11.95 [-12.02, -11.89] | 7.6 [6.1, 9.3] | 5.1 [4.2, 6.0] | 38.6 | 12.1 | 3.48 |
| Olmo-3-7B-Think-SFT @ step20000 | 20000 | 2.293 | 4.55 [4.10, 5.00] | 3.92 / 0.63 | -11.87 [-11.94, -11.80] | 8.4 [6.7, 10.1] | 5.6 [4.6, 6.6] | 39.5 | 12.9 | 3.46 |
| Olmo-3-7B-Think-SFT @ step24000 | 24000 | 2.347 | 4.31 [3.88, 4.74] | 3.63 / 0.68 | -12.34 [-12.41, -12.28] | 7.0 [5.5, 8.6] | 5.0 [4.1, 5.9] | 38.9 | 11.8 | 3.57 |
| Olmo-3-7B-Think-SFT @ step28000 | 28000 | 2.351 | 4.38 [3.95, 4.83] | 3.67 / 0.71 | -12.35 [-12.42, -12.28] | 7.5 [5.9, 9.2] | 5.2 [4.2, 6.1] | 39.0 | 12.4 | 3.58 |
| Olmo-3-7B-Think-SFT @ step30000 | 30000 | 2.349 | 4.58 [4.11, 5.07] | 3.88 / 0.70 | -12.30 [-12.38, -12.23] | 8.3 [6.6, 10.1] | 5.4 [4.5, 6.4] | 38.2 | 12.9 | 3.57 |
| Olmo-3-7B-Think-SFT @ step32000 | 32000 | 2.355 | 4.44 [3.99, 4.91] | 3.75 / 0.69 | -12.35 [-12.43, -12.29] | 8.0 [6.3, 9.7] | 5.3 [4.3, 6.3] | 39.0 | 12.2 | 3.59 |
| Olmo-3-7B-Think-SFT @ step36000 | 36000 | 2.351 | 4.37 [3.94, 4.84] | 3.66 / 0.71 | -12.44 [-12.51, -12.37] | 7.9 [6.2, 9.5] | 5.1 [4.2, 5.9] | 38.9 | 12.2 | 3.57 |
| Olmo-3-7B-Think-SFT @ step40000 | 40000 | 2.347 | 4.40 [3.94, 4.88] | 3.70 / 0.70 | -12.43 [-12.50, -12.36] | 8.1 [6.4, 9.7] | 5.4 [4.5, 6.3] | 39.2 | 12.5 | 3.57 |
| Olmo-3-7B-Think-SFT @ step43000 | 43000 | 2.346 | 4.38 [3.92, 4.85] | 3.67 / 0.71 | -12.45 [-12.52, -12.38] | 8.4 [6.7, 10.1] | 5.5 [4.6, 6.4] | 39.2 | 12.5 | 3.56 |
| Olmo-3-7B-Think-SFT @ main (end of stage) |  | 2.346 | 4.38 [3.92, 4.85] | 3.66 / 0.71 | -12.45 [-12.52, -12.38] | 8.4 [6.8, 10.1] | 5.5 [4.6, 6.4] | 39.1 | 12.6 | 3.56 |

Olmo 3 7B (Think), preference tuning (DPO):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Think-SFT @ main (start) | 0 | 2.346 | 4.38 [3.92, 4.85] | 3.66 / 0.71 | -12.45 [-12.52, -12.38] | 8.4 [6.8, 10.1] | 5.5 [4.6, 6.4] | 39.1 | 12.6 | 3.56 |
| Olmo-3-7B-Think-DPO @ main (end of stage) |  | 2.371 | 4.17 [3.73, 4.63] | 3.39 / 0.78 | -12.60 [-12.67, -12.53] | 8.7 [6.9, 10.4] | 5.8 [4.9, 6.8] | 39.7 | 12.8 | 3.63 |

Olmo 3 7B (Think), RL:

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Think-DPO @ main (start) | 0 | 2.371 | 4.17 [3.73, 4.63] | 3.39 / 0.78 | -12.60 [-12.67, -12.53] | 8.7 [6.9, 10.4] | 5.8 [4.9, 6.8] | 39.7 | 12.8 | 3.63 |
| Olmo-3-7B-Think @ step_0025 | 25 | 2.371 | 4.17 [3.72, 4.64] | 3.39 / 0.78 | -12.60 [-12.67, -12.53] | 8.9 [7.2, 10.5] | 5.8 [4.8, 6.7] | 39.8 | 12.9 | 3.63 |
| Olmo-3-7B-Think @ step_0050 | 50 | 2.371 | 4.18 [3.73, 4.64] | 3.40 / 0.78 | -12.60 [-12.67, -12.53] | 8.8 [7.1, 10.5] | 5.7 [4.8, 6.7] | 39.7 | 12.7 | 3.63 |
| Olmo-3-7B-Think @ step_0100 | 100 | 2.372 | 4.20 [3.75, 4.67] | 3.42 / 0.78 | -12.59 [-12.67, -12.53] | 8.8 [7.1, 10.4] | 5.8 [4.9, 6.8] | 39.5 | 12.9 | 3.63 |
| Olmo-3-7B-Think @ step_0200 | 200 | 2.375 | 4.27 [3.81, 4.74] | 3.49 / 0.77 | -12.59 [-12.66, -12.52] | 8.9 [7.1, 10.5] | 5.8 [4.8, 6.7] | 39.5 | 12.9 | 3.63 |
| Olmo-3-7B-Think @ step_0300 | 300 | 2.375 | 4.29 [3.83, 4.77] | 3.52 / 0.77 | -12.59 [-12.66, -12.52] | 8.6 [6.9, 10.2] | 5.7 [4.8, 6.7] | 39.6 | 12.8 | 3.64 |
| Olmo-3-7B-Think @ step_0400 | 400 | 2.377 | 4.31 [3.85, 4.79] | 3.54 / 0.77 | -12.59 [-12.66, -12.52] | 8.6 [7.0, 10.3] | 5.8 [4.8, 6.7] | 39.7 | 12.9 | 3.64 |
| Olmo-3-7B-Think @ step_0500 | 500 | 2.379 | 4.30 [3.84, 4.78] | 3.53 / 0.77 | -12.60 [-12.67, -12.53] | 8.6 [6.9, 10.3] | 5.8 [4.8, 6.7] | 39.4 | 12.8 | 3.65 |
| Olmo-3-7B-Think @ step_0600 | 600 | 2.381 | 4.34 [3.87, 4.82] | 3.57 / 0.77 | -12.60 [-12.67, -12.53] | 8.7 [7.0, 10.4] | 5.9 [4.9, 6.8] | 39.5 | 12.9 | 3.65 |
| Olmo-3-7B-Think @ step_0700 | 700 | 2.382 | 4.41 [3.94, 4.89] | 3.64 / 0.76 | -12.59 [-12.66, -12.52] | 8.6 [6.9, 10.4] | 5.8 [4.8, 6.8] | 39.4 | 12.9 | 3.65 |
| Olmo-3-7B-Think @ step_0800 | 800 | 2.382 | 4.41 [3.95, 4.90] | 3.65 / 0.76 | -12.58 [-12.66, -12.51] | 8.4 [6.8, 10.1] | 5.7 [4.8, 6.7] | 39.5 | 12.7 | 3.65 |
| Olmo-3-7B-Think @ step_0900 | 900 | 2.382 | 4.45 [3.98, 4.93] | 3.69 / 0.76 | -12.58 [-12.65, -12.51] | 8.3 [6.7, 10.0] | 5.7 [4.8, 6.7] | 39.6 | 12.9 | 3.65 |
| Olmo-3-7B-Think @ step_1000 | 1000 | 2.385 | 4.48 [4.00, 4.97] | 3.72 / 0.76 | -12.58 [-12.65, -12.51] | 8.4 [6.8, 10.1] | 5.8 [4.8, 6.7] | 39.5 | 13.0 | 3.66 |
| Olmo-3-7B-Think @ step_1100 | 1100 | 2.384 | 4.50 [4.02, 4.99] | 3.74 / 0.75 | -12.58 [-12.65, -12.50] | 8.2 [6.6, 9.9] | 5.6 [4.7, 6.6] | 39.5 | 12.8 | 3.66 |
| Olmo-3-7B-Think @ step_1200 | 1200 | 2.386 | 4.51 [4.03, 5.01] | 3.76 / 0.75 | -12.58 [-12.65, -12.51] | 8.3 [6.7, 10.0] | 5.7 [4.8, 6.6] | 39.4 | 12.8 | 3.66 |
| Olmo-3-7B-Think @ step_1300 | 1300 | 2.387 | 4.48 [4.00, 4.97] | 3.72 / 0.76 | -12.59 [-12.66, -12.52] | 8.2 [6.5, 9.9] | 5.7 [4.7, 6.6] | 39.4 | 12.7 | 3.67 |
| Olmo-3-7B-Think @ step_1375 | 1375 | 2.390 | 4.48 [4.00, 4.97] | 3.72 / 0.76 | -12.60 [-12.67, -12.52] | 8.3 [6.7, 9.9] | 5.8 [4.9, 6.7] | 39.5 | 12.9 | 3.67 |
| Olmo-3-7B-Think @ main (end of stage) | 1400 | 2.391 | 4.49 [4.01, 4.97] | 3.72 / 0.76 | -12.60 [-12.67, -12.53] | 8.4 [6.8, 10.1] | 5.8 [4.8, 6.7] | 39.5 | 12.9 | 3.68 |

Olmo 3 7B Instruct, instruction tuning (SFT) (starts from the Olmo 3 7B Think SFT model):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Think-SFT @ main (start) | 0 | 2.346 | 4.38 [3.92, 4.85] | 3.66 / 0.71 | -12.45 [-12.52, -12.38] | 8.4 [6.8, 10.1] | 5.5 [4.6, 6.4] | 39.1 | 12.6 | 3.56 |
| Olmo-3-7B-Instruct-SFT @ main (end of stage) |  | 2.371 | 4.30 [3.83, 4.81] | 3.52 / 0.78 | -12.64 [-12.71, -12.57] | 7.8 [6.3, 9.5] | 5.3 [4.5, 6.2] | 38.8 | 12.1 | 3.62 |

Olmo 3 7B Instruct, preference tuning (DPO):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Instruct-SFT @ main (start) | 0 | 2.371 | 4.30 [3.83, 4.81] | 3.52 / 0.78 | -12.64 [-12.71, -12.57] | 7.8 [6.3, 9.5] | 5.3 [4.5, 6.2] | 38.8 | 12.1 | 3.62 |
| Olmo-3-7B-Instruct-DPO @ main (end of stage) |  | 2.489 | 4.46 [3.96, 5.00] | 3.53 / 0.93 | -12.80 [-12.87, -12.72] | 9.0 [7.2, 10.9] | 6.1 [5.1, 7.1] | 38.6 | 12.5 | 3.92 |

Olmo 3 7B Instruct, RL:

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Instruct-DPO @ main (start) | 0 | 2.489 | 4.46 [3.96, 5.00] | 3.53 / 0.93 | -12.80 [-12.87, -12.72] | 9.0 [7.2, 10.9] | 6.1 [5.1, 7.1] | 38.6 | 12.5 | 3.92 |
| Olmo-3-7B-Instruct @ step_100 | 100 | 2.488 | 4.60 [4.08, 5.15] | 3.70 / 0.90 | -12.76 [-12.84, -12.69] | 9.0 [7.1, 11.0] | 6.3 [5.3, 7.4] | 38.3 | 12.8 | 3.92 |
| Olmo-3-7B-Instruct @ step_200 | 200 | 2.484 | 4.79 [4.25, 5.36] | 3.93 / 0.86 | -12.71 [-12.79, -12.63] | 8.7 [6.9, 10.6] | 6.1 [5.2, 7.2] | 38.2 | 12.8 | 3.91 |
| Olmo-3-7B-Instruct @ step_300 | 300 | 2.487 | 4.87 [4.32, 5.45] | 4.03 / 0.84 | -12.69 [-12.77, -12.61] | 8.6 [6.8, 10.5] | 6.0 [5.1, 7.0] | 37.8 | 12.8 | 3.92 |
| Olmo-3-7B-Instruct @ step_400 | 400 | 2.498 | 4.85 [4.31, 5.43] | 4.00 / 0.85 | -12.72 [-12.79, -12.64] | 8.8 [6.9, 10.7] | 6.2 [5.3, 7.3] | 38.1 | 13.1 | 3.93 |
| Olmo-3-7B-Instruct @ main (end of stage) | 450 | 2.545 | 5.05 [4.49, 5.65] | 4.19 / 0.86 | -12.73 [-12.80, -12.65] | 8.9 [7.1, 10.9] | 6.3 [5.4, 7.3] | 37.7 | 13.1 | 3.96 |

Olmo 3 7B RL-Zero (math), RL (RL straight from the base model, math only):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1025-7B @ main (start) | 0 | 2.004 | 2.18 [1.96, 2.44] | 1.79 / 0.39 | -12.34 [-12.41, -12.28] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.6] | 43.2 | 12.1 | 2.29 |
| Olmo-3.1-7B-RL-Zero-Math @ step_0200 | 200 | 2.005 | 2.18 [1.96, 2.44] | 1.79 / 0.39 | -12.34 [-12.41, -12.28] | 5.2 [4.0, 6.6] | 3.7 [3.0, 4.6] | 43.2 | 12.0 | 2.30 |
| Olmo-3.1-7B-RL-Zero-Math @ step_0400 | 400 | 2.006 | 2.18 [1.95, 2.43] | 1.78 / 0.40 | -12.35 [-12.42, -12.29] | 5.2 [4.0, 6.5] | 3.7 [2.9, 4.5] | 43.3 | 11.9 | 2.30 |
| Olmo-3.1-7B-RL-Zero-Math @ step_0600 | 600 | 2.006 | 2.18 [1.96, 2.44] | 1.79 / 0.40 | -12.36 [-12.42, -12.30] | 5.3 [4.0, 6.6] | 3.7 [2.9, 4.5] | 43.2 | 12.0 | 2.30 |
| Olmo-3.1-7B-RL-Zero-Math @ step_0800 | 800 | 2.007 | 2.17 [1.95, 2.43] | 1.78 / 0.40 | -12.36 [-12.42, -12.30] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.6] | 43.2 | 12.0 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1000 | 1000 | 2.008 | 2.19 [1.97, 2.45] | 1.80 / 0.40 | -12.35 [-12.41, -12.29] | 5.2 [4.0, 6.6] | 3.8 [3.0, 4.6] | 43.3 | 12.0 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1200 | 1200 | 2.009 | 2.19 [1.96, 2.45] | 1.80 / 0.40 | -12.35 [-12.41, -12.29] | 5.2 [4.0, 6.6] | 3.8 [3.0, 4.6] | 43.2 | 12.0 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1400 | 1400 | 2.009 | 2.21 [1.98, 2.46] | 1.81 / 0.39 | -12.34 [-12.41, -12.28] | 5.2 [3.9, 6.5] | 3.6 [2.9, 4.4] | 43.3 | 11.8 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1600 | 1600 | 2.009 | 2.20 [1.97, 2.45] | 1.80 / 0.40 | -12.35 [-12.41, -12.29] | 5.2 [3.9, 6.6] | 3.6 [2.9, 4.5] | 43.1 | 11.9 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1800 | 1800 | 2.009 | 2.21 [1.98, 2.47] | 1.82 / 0.39 | -12.35 [-12.41, -12.28] | 5.3 [4.0, 6.6] | 3.7 [2.9, 4.5] | 43.1 | 11.8 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ step_2000 | 2000 | 2.009 | 2.21 [1.98, 2.46] | 1.81 / 0.39 | -12.35 [-12.41, -12.29] | 5.3 [4.0, 6.6] | 3.6 [2.9, 4.5] | 43.2 | 11.8 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ step_2200 | 2200 | 2.009 | 2.21 [1.98, 2.47] | 1.82 / 0.39 | -12.35 [-12.41, -12.29] | 5.1 [3.9, 6.4] | 3.6 [2.9, 4.4] | 43.1 | 11.8 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_2400 | 2400 | 2.009 | 2.22 [1.98, 2.48] | 1.82 / 0.40 | -12.34 [-12.41, -12.28] | 5.2 [4.0, 6.5] | 3.6 [2.9, 4.5] | 43.1 | 11.8 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ step_2600 | 2600 | 2.009 | 2.21 [1.98, 2.47] | 1.82 / 0.40 | -12.34 [-12.41, -12.28] | 5.3 [4.0, 6.6] | 3.7 [2.9, 4.5] | 43.2 | 11.8 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ main (end of stage) | 2800 | 2.010 | 2.22 [1.99, 2.48] | 1.82 / 0.40 | -12.35 [-12.41, -12.29] | 5.3 [4.1, 6.6] | 3.7 [2.9, 4.5] | 43.0 | 11.9 | 2.32 |

OLMo 2 13B, mid-training (average of four runs (three of 11,931 steps, one of 35,773); placed at 11,931):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B @ stage1-step596057-tokens5001B (start) | 0 | 2.000 | 2.20 [1.95, 2.45] | 1.78 / 0.42 | -12.33 [-12.40, -12.27] | 4.8 [3.5, 6.1] | 3.0 [2.3, 3.7] | 44.2 | 11.3 | 2.20 |
| OLMo-2-1124-13B @ stage2-ingredient1-step1000-tokens9B | 1000 | 1.968 | 2.06 [1.82, 2.29] | 1.64 / 0.42 | -12.44 [-12.50, -12.38] | 4.0 [3.0, 5.2] | 2.5 [1.9, 3.2] | 45.5 | 10.6 | 2.03 |
| OLMo-2-1124-13B @ stage2-ingredient1-step2000-tokens17B | 2000 | 1.959 | 2.06 [1.83, 2.30] | 1.63 / 0.43 | -12.50 [-12.56, -12.44] | 4.6 [3.6, 5.8] | 2.8 [2.2, 3.5] | 45.5 | 10.6 | 1.98 |
| OLMo-2-1124-13B @ stage2-ingredient1-step3000-tokens26B | 3000 | 1.953 | 2.04 [1.80, 2.29] | 1.65 / 0.40 | -12.55 [-12.61, -12.50] | 4.5 [3.4, 5.8] | 3.0 [2.3, 3.7] | 45.5 | 10.8 | 1.95 |
| OLMo-2-1124-13B @ stage2-ingredient1-step4000-tokens34B | 4000 | 1.946 | 1.96 [1.73, 2.20] | 1.58 / 0.38 | -12.62 [-12.68, -12.56] | 4.7 [3.5, 6.0] | 3.1 [2.4, 3.8] | 45.2 | 10.6 | 1.92 |
| OLMo-2-1124-13B @ stage2-ingredient1-step5000-tokens42B | 5000 | 1.943 | 1.98 [1.73, 2.22] | 1.59 / 0.39 | -12.72 [-12.78, -12.67] | 4.2 [3.1, 5.4] | 2.7 [2.1, 3.4] | 45.9 | 10.8 | 1.90 |
| OLMo-2-1124-13B @ stage2-ingredient1-step6000-tokens51B | 6000 | 1.938 | 1.92 [1.69, 2.15] | 1.56 / 0.36 | -12.73 [-12.78, -12.67] | 4.0 [3.0, 5.2] | 2.9 [2.2, 3.6] | 45.3 | 10.9 | 1.88 |
| OLMo-2-1124-13B @ stage2-ingredient1-step7000-tokens59B | 7000 | 1.933 | 1.96 [1.72, 2.20] | 1.59 / 0.37 | -12.79 [-12.84, -12.74] | 4.5 [3.4, 5.7] | 3.1 [2.3, 3.9] | 45.7 | 11.0 | 1.86 |
| OLMo-2-1124-13B @ stage2-ingredient1-step8000-tokens68B | 8000 | 1.929 | 1.91 [1.68, 2.15] | 1.52 / 0.39 | -12.86 [-12.91, -12.80] | 4.3 [3.2, 5.5] | 2.8 [2.1, 3.5] | 45.9 | 10.8 | 1.83 |
| OLMo-2-1124-13B @ stage2-ingredient1-step9000-tokens76B | 9000 | 1.924 | 1.87 [1.64, 2.09] | 1.48 / 0.38 | -12.89 [-12.94, -12.83] | 4.0 [2.9, 5.2] | 2.8 [2.1, 3.5] | 45.6 | 10.9 | 1.81 |
| OLMo-2-1124-13B @ stage2-ingredient1-step10000-tokens84B | 10000 | 1.922 | 1.85 [1.62, 2.08] | 1.47 / 0.38 | -12.92 [-12.97, -12.86] | 3.9 [2.8, 5.0] | 2.6 [2.0, 3.3] | 46.2 | 10.6 | 1.80 |
| OLMo-2-1124-13B @ stage2-ingredient1-step11000-tokens93B | 11000 | 1.916 | 1.82 [1.60, 2.04] | 1.45 / 0.36 | -12.95 [-13.00, -12.89] | 4.1 [3.0, 5.2] | 2.8 [2.1, 3.4] | 45.8 | 11.0 | 1.77 |
| OLMo-2-1124-13B @ stage2-ingredient1-step11931-tokens100B | 11931 | 1.914 | 1.80 [1.57, 2.02] | 1.43 / 0.36 | -12.98 [-13.03, -12.93] | 3.8 [2.8, 4.8] | 2.6 [2.0, 3.3] | 45.9 | 10.8 | 1.77 |
| OLMo-2-1124-13B @ main (end of stage) | 11931 | 1.897 | 1.72 [1.51, 1.94] | 1.36 / 0.36 | -13.13 [-13.18, -13.08] | 3.9 [2.9, 4.9] | 2.6 [2.0, 3.3] | 46.4 | 10.8 | 1.69 |

OLMo 2 13B, instruction tuning (SFT):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B @ main (start) | 0 | 1.897 | 1.72 [1.51, 1.94] | 1.36 / 0.36 | -13.13 [-13.18, -13.08] | 3.9 [2.9, 4.9] | 2.6 [2.0, 3.3] | 46.4 | 10.8 | 1.69 |
| OLMo-2-1124-13B-SFT @ main (end of stage) |  | 1.919 | 1.66 [1.46, 1.88] | 1.30 / 0.36 | -13.43 [-13.48, -13.38] | 4.3 [3.2, 5.6] | 2.9 [2.2, 3.7] | 46.0 | 10.7 | 1.79 |

OLMo 2 13B, preference tuning (DPO):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B-SFT @ main (start) | 0 | 1.919 | 1.66 [1.46, 1.88] | 1.30 / 0.36 | -13.43 [-13.48, -13.38] | 4.3 [3.2, 5.6] | 2.9 [2.2, 3.7] | 46.0 | 10.7 | 1.79 |
| OLMo-2-1124-13B-DPO @ main (end of stage) |  | 2.129 | 1.95 [1.71, 2.21] | 1.48 / 0.48 | -14.12 [-14.17, -14.07] | 5.5 [4.0, 7.0] | 3.4 [2.6, 4.3] | 45.9 | 10.9 | 3.04 |

OLMo 2 13B, RL round 1 (the last checkpoint (step 780) is past the round's release):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B-DPO @ main (start) | 0 | 2.129 | 1.95 [1.71, 2.21] | 1.48 / 0.48 | -14.12 [-14.17, -14.07] | 5.5 [4.0, 7.0] | 3.4 [2.6, 4.3] | 45.9 | 10.9 | 3.04 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ step_120 | 120 | 2.139 | 1.97 [1.73, 2.23] | 1.49 / 0.48 | -14.13 [-14.18, -14.08] | 5.8 [4.4, 7.4] | 3.6 [2.8, 4.6] | 45.9 | 11.2 | 3.09 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ step_240 | 240 | 2.141 | 1.97 [1.73, 2.23] | 1.49 / 0.48 | -14.14 [-14.19, -14.09] | 5.7 [4.3, 7.3] | 3.6 [2.8, 4.5] | 45.8 | 11.1 | 3.10 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ step_360 | 360 | 2.141 | 1.98 [1.73, 2.23] | 1.49 / 0.48 | -14.13 [-14.18, -14.08] | 5.7 [4.3, 7.2] | 3.6 [2.8, 4.6] | 45.8 | 11.1 | 3.10 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ main (end of stage) | 480 | 2.142 | 1.98 [1.74, 2.25] | 1.50 / 0.48 | -14.13 [-14.19, -14.09] | 5.7 [4.3, 7.2] | 3.6 [2.8, 4.5] | 45.8 | 11.0 | 3.11 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ step_780 | 780 | 2.142 | 1.98 [1.74, 2.24] | 1.50 / 0.48 | -14.14 [-14.19, -14.09] | 5.6 [4.2, 7.2] | 3.5 [2.7, 4.5] | 45.9 | 10.9 | 3.11 |

OLMo 2 13B, RL round 2 (the last checkpoint (step 780) is past the round's release):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B-Instruct-RLVR1 @ main (start) | 0 | 2.142 | 1.98 [1.74, 2.25] | 1.50 / 0.48 | -14.13 [-14.19, -14.09] | 5.7 [4.3, 7.2] | 3.6 [2.8, 4.5] | 45.8 | 11.0 | 3.11 |
| OLMo-2-1124-13B-Instruct-RLVR2 @ step_60 | 60 | 2.147 | 1.99 [1.75, 2.25] | 1.51 / 0.48 | -14.14 [-14.19, -14.09] | 5.6 [4.2, 7.1] | 3.6 [2.8, 4.6] | 46.0 | 11.0 | 3.13 |
| OLMo-2-1124-13B-Instruct-RLVR2 @ step_120 | 120 | 2.149 | 2.00 [1.75, 2.27] | 1.52 / 0.49 | -14.14 [-14.19, -14.09] | 5.7 [4.3, 7.3] | 3.6 [2.8, 4.6] | 45.8 | 11.1 | 3.14 |
| OLMo-2-1124-13B-Instruct-RLVR2 @ main (end of stage) | 180 | 2.151 | 2.00 [1.75, 2.26] | 1.51 / 0.48 | -14.14 [-14.20, -14.10] | 5.8 [4.4, 7.4] | 3.6 [2.8, 4.6] | 45.9 | 11.0 | 3.15 |
| OLMo-2-1124-13B-Instruct-RLVR2 @ step_780 | 780 | 2.151 | 1.99 [1.74, 2.25] | 1.50 / 0.48 | -14.15 [-14.20, -14.10] | 5.7 [4.3, 7.3] | 3.6 [2.7, 4.5] | 45.9 | 11.0 | 3.15 |

OLMo 2 13B, RL round 3 (the last checkpoint (step 780) is past the round's release):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B-Instruct-RLVR2 @ main (start) | 0 | 2.151 | 2.00 [1.75, 2.26] | 1.51 / 0.48 | -14.14 [-14.20, -14.10] | 5.8 [4.4, 7.4] | 3.6 [2.8, 4.6] | 45.9 | 11.0 | 3.15 |
| OLMo-2-1124-13B-Instruct @ step_120 | 120 | 2.159 | 2.01 [1.76, 2.28] | 1.52 / 0.49 | -14.16 [-14.21, -14.11] | 6.0 [4.6, 7.6] | 3.8 [2.9, 4.7] | 46.0 | 11.2 | 3.20 |
| OLMo-2-1124-13B-Instruct @ step_180 | 180 | 2.158 | 2.01 [1.76, 2.27] | 1.52 / 0.49 | -14.15 [-14.21, -14.11] | 5.7 [4.3, 7.4] | 3.6 [2.7, 4.6] | 45.8 | 11.0 | 3.19 |
| OLMo-2-1124-13B-Instruct @ step_240 | 240 | 2.158 | 2.01 [1.76, 2.27] | 1.52 / 0.49 | -14.16 [-14.21, -14.11] | 5.8 [4.4, 7.4] | 3.7 [2.9, 4.7] | 45.9 | 11.1 | 3.19 |
| OLMo-2-1124-13B-Instruct @ main (end of stage) | 360 | 2.158 | 2.00 [1.75, 2.26] | 1.52 / 0.49 | -14.16 [-14.21, -14.11] | 5.8 [4.4, 7.4] | 3.6 [2.8, 4.6] | 45.7 | 11.1 | 3.19 |
| OLMo-2-1124-13B-Instruct @ step_780 | 780 | 2.156 | 2.01 [1.76, 2.27] | 1.52 / 0.49 | -14.15 [-14.20, -14.10] | 5.9 [4.4, 7.5] | 3.7 [2.8, 4.7] | 45.9 | 11.1 | 3.18 |

OLMo 2 7B, mid-training (in-run points: first of three runs; end: average of three runs of 11,931 steps):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B @ stage1-step928646-tokens3896B (start) | 0 | 2.122 | 2.92 [2.62, 3.22] | 2.33 / 0.59 | -11.96 [-12.03, -11.89] | 6.2 [4.8, 7.6] | 4.0 [3.2, 4.8] | 42.1 | 11.3 | 2.92 |
| OLMo-2-1124-7B @ stage2-ingredient1-step1000-tokens5B | 1000 | 2.086 | 2.82 [2.53, 3.12] | 2.23 / 0.59 | -12.06 [-12.13, -12.00] | 5.4 [4.2, 6.7] | 3.5 [2.8, 4.2] | 43.0 | 10.9 | 2.76 |
| OLMo-2-1124-7B @ stage2-ingredient1-step2000-tokens9B | 2000 | 2.076 | 2.76 [2.46, 3.06] | 2.17 / 0.59 | -12.16 [-12.22, -12.10] | 5.3 [4.1, 6.6] | 3.4 [2.7, 4.1] | 42.5 | 10.7 | 2.72 |
| OLMo-2-1124-7B @ stage2-ingredient1-step3000-tokens13B | 3000 | 2.062 | 2.69 [2.40, 2.99] | 2.15 / 0.55 | -12.23 [-12.29, -12.18] | 5.1 [3.9, 6.3] | 3.4 [2.7, 4.1] | 43.8 | 10.5 | 2.66 |
| OLMo-2-1124-7B @ stage2-ingredient1-step4000-tokens17B | 4000 | 2.054 | 2.63 [2.34, 2.93] | 2.09 / 0.54 | -12.30 [-12.36, -12.24] | 4.8 [3.7, 6.0] | 3.3 [2.6, 4.0] | 43.5 | 10.5 | 2.62 |
| OLMo-2-1124-7B @ stage2-ingredient1-step5000-tokens21B | 5000 | 2.047 | 2.53 [2.26, 2.81] | 2.03 / 0.50 | -12.29 [-12.35, -12.24] | 4.6 [3.5, 5.8] | 3.2 [2.5, 3.9] | 43.7 | 10.6 | 2.59 |
| OLMo-2-1124-7B @ stage2-ingredient1-step6000-tokens26B | 6000 | 2.043 | 2.54 [2.26, 2.83] | 2.03 / 0.51 | -12.38 [-12.44, -12.32] | 4.7 [3.5, 5.9] | 3.1 [2.4, 3.8] | 44.2 | 10.3 | 2.58 |
| OLMo-2-1124-7B @ stage2-ingredient1-step7000-tokens30B | 7000 | 2.036 | 2.53 [2.25, 2.83] | 2.00 / 0.53 | -12.40 [-12.46, -12.34] | 4.4 [3.3, 5.5] | 3.1 [2.4, 3.8] | 44.1 | 10.3 | 2.55 |
| OLMo-2-1124-7B @ stage2-ingredient1-step8000-tokens34B | 8000 | 2.030 | 2.48 [2.20, 2.76] | 1.94 / 0.54 | -12.42 [-12.48, -12.37] | 4.6 [3.5, 5.7] | 3.2 [2.5, 3.9] | 44.2 | 11.0 | 2.52 |
| OLMo-2-1124-7B @ stage2-ingredient1-step9000-tokens38B | 9000 | 2.025 | 2.47 [2.19, 2.76] | 1.94 / 0.53 | -12.49 [-12.55, -12.44] | 4.8 [3.6, 6.0] | 3.2 [2.5, 3.8] | 43.9 | 10.3 | 2.50 |
| OLMo-2-1124-7B @ stage2-ingredient1-step10000-tokens42B | 10000 | 2.020 | 2.45 [2.17, 2.73] | 1.93 / 0.51 | -12.49 [-12.55, -12.43] | 4.8 [3.7, 6.1] | 3.2 [2.5, 3.9] | 44.2 | 10.6 | 2.49 |
| OLMo-2-1124-7B @ stage2-ingredient1-step11000-tokens47B | 11000 | 2.016 | 2.41 [2.14, 2.68] | 1.90 / 0.51 | -12.51 [-12.57, -12.46] | 4.8 [3.7, 6.0] | 3.3 [2.6, 4.1] | 44.4 | 10.8 | 2.47 |
| OLMo-2-1124-7B @ stage2-ingredient1-step11931-tokens50B | 11931 | 2.015 | 2.40 [2.13, 2.68] | 1.89 / 0.51 | -12.54 [-12.60, -12.49] | 4.4 [3.3, 5.6] | 3.1 [2.4, 3.8] | 44.5 | 10.4 | 2.47 |
| OLMo-2-1124-7B @ main (end of stage) | 11931 | 2.005 | 2.38 [2.12, 2.67] | 1.88 / 0.51 | -12.58 [-12.64, -12.52] | 4.5 [3.4, 5.7] | 3.0 [2.4, 3.7] | 44.6 | 10.4 | 2.43 |

OLMo 2 7B, instruction tuning (SFT):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B @ main (start) | 0 | 2.005 | 2.38 [2.12, 2.67] | 1.88 / 0.51 | -12.58 [-12.64, -12.52] | 4.5 [3.4, 5.7] | 3.0 [2.4, 3.7] | 44.6 | 10.4 | 2.43 |
| OLMo-2-1124-7B-SFT @ main (end of stage) |  | 2.126 | 2.46 [2.20, 2.74] | 1.96 / 0.50 | -13.06 [-13.11, -13.00] | 6.2 [4.8, 7.6] | 3.8 [3.0, 4.5] | 42.5 | 10.4 | 2.94 |

OLMo 2 7B, preference tuning (DPO):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B-SFT @ main (start) | 0 | 2.126 | 2.46 [2.20, 2.74] | 1.96 / 0.50 | -13.06 [-13.11, -13.00] | 6.2 [4.8, 7.6] | 3.8 [3.0, 4.5] | 42.5 | 10.4 | 2.94 |
| OLMo-2-1124-7B-DPO @ main (end of stage) |  | 2.416 | 2.93 [2.63, 3.25] | 2.26 / 0.67 | -13.53 [-13.59, -13.47] | 8.0 [6.5, 9.6] | 5.0 [4.0, 5.9] | 42.5 | 11.7 | 3.93 |

OLMo 2 7B, RL (the release is not one of the public step revisions; its step count is not published):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B-DPO @ main (start) | 0 | 2.416 | 2.93 [2.63, 3.25] | 2.26 / 0.67 | -13.53 [-13.59, -13.47] | 8.0 [6.5, 9.6] | 5.0 [4.0, 5.9] | 42.5 | 11.7 | 3.93 |
| OLMo-2-1124-7B-Instruct @ step_60 | 60 | 2.432 | 2.94 [2.64, 3.27] | 2.26 / 0.68 | -13.55 [-13.61, -13.49] | 8.1 [6.5, 9.7] | 5.0 [4.1, 5.9] | 42.5 | 11.6 | 3.95 |
| OLMo-2-1124-7B-Instruct @ step_120 | 120 | 2.444 | 2.96 [2.66, 3.29] | 2.28 / 0.68 | -13.56 [-13.61, -13.50] | 8.2 [6.6, 9.8] | 5.1 [4.1, 6.0] | 42.5 | 11.9 | 3.96 |
| OLMo-2-1124-7B-Instruct @ step_180 | 180 | 2.448 | 2.96 [2.66, 3.29] | 2.27 / 0.68 | -13.57 [-13.62, -13.51] | 8.2 [6.6, 9.9] | 5.1 [4.1, 6.0] | 42.5 | 11.7 | 3.96 |
| OLMo-2-1124-7B-Instruct @ step_240 | 240 | 2.447 | 2.95 [2.66, 3.28] | 2.27 / 0.69 | -13.57 [-13.63, -13.51] | 7.9 [6.4, 9.5] | 5.0 [4.1, 5.9] | 42.4 | 11.7 | 3.96 |
| OLMo-2-1124-7B-Instruct @ step_300 | 300 | 2.447 | 2.94 [2.64, 3.27] | 2.26 / 0.68 | -13.57 [-13.63, -13.51] | 7.9 [6.4, 9.6] | 4.9 [4.0, 5.9] | 42.4 | 11.7 | 3.96 |
| OLMo-2-1124-7B-Instruct @ step_360 | 360 | 2.446 | 2.95 [2.65, 3.28] | 2.26 / 0.68 | -13.57 [-13.63, -13.51] | 7.8 [6.4, 9.5] | 4.9 [4.0, 5.9] | 42.5 | 11.8 | 3.96 |
| OLMo-2-1124-7B-Instruct @ main (end of stage) |  | 2.445 | 2.95 [2.65, 3.28] | 2.26 / 0.68 | -13.57 [-13.63, -13.51] | 7.8 [6.3, 9.5] | 4.9 [4.0, 5.9] | 42.5 | 11.8 | 3.96 |

Olmo 3 32B Think, mid-training (in-run points: first of two runs; end: their average):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1125-32B @ stage1-step656000 (start) | 0 | 1.772 | 1.83 [1.65, 2.03] | 1.52 / 0.32 | -12.89 [-12.95, -12.83] | 3.4 [2.4, 4.5] | 2.4 [1.8, 3.1] | 47.1 | 11.7 | |
| Olmo-3-1125-32B @ stage2-ingredient1-step1000 | 1000 | 1.923 | 2.18 [1.95, 2.43] | 1.73 / 0.45 | -12.11 [-12.18, -12.05] | 4.4 [3.3, 5.6] | 3.1 [2.4, 3.8] | 43.6 | 12.5 | |
| Olmo-3-1125-32B @ stage2-ingredient1-step3000 | 3000 | 1.917 | 2.24 [2.00, 2.49] | 1.76 / 0.47 | -12.05 [-12.12, -11.98] | 4.9 [3.8, 6.1] | 3.3 [2.6, 4.0] | 44.1 | 12.0 | |
| Olmo-3-1125-32B @ stage2-ingredient1-step8000 | 8000 | 1.869 | 1.97 [1.76, 2.19] | 1.57 / 0.39 | -12.31 [-12.38, -12.25] | 5.5 [4.2, 6.8] | 3.4 [2.6, 4.2] | 45.5 | 12.5 | |
| Olmo-3-1125-32B @ stage2-ingredient1+2-step23842 (end of stage) | 23842 | 1.709 | 1.30 [1.12, 1.49] | 1.02 / 0.28 | -13.18 [-13.24, -13.13] | 3.8 [2.8, 4.9] | 2.4 [1.8, 3.1] | 48.2 | 12.2 | |

Olmo 3 32B Think, long-context stage (average of the long-context checkpoints at steps 10,000, 11,000 and 11,921):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1125-32B @ stage2-ingredient1+2-step23842 (start) | 0 | 1.709 | 1.30 [1.12, 1.49] | 1.02 / 0.28 | -13.18 [-13.24, -13.13] | 3.8 [2.8, 4.9] | 2.4 [1.8, 3.1] | 48.2 | 12.2 | |
| Olmo-3-1125-32B @ stage3-step1000 | 1000 | 1.820 | 1.90 [1.66, 2.14] | 1.53 / 0.36 | -12.52 [-12.59, -12.46] | 4.9 [3.6, 6.3] | 3.2 [2.5, 4.1] | 46.4 | 12.3 | |
| Olmo-3-1125-32B @ stage3-step2000 | 2000 | 1.826 | 1.94 [1.71, 2.18] | 1.60 / 0.33 | -12.45 [-12.52, -12.39] | 5.0 [3.8, 6.3] | 3.2 [2.5, 3.9] | 45.9 | 12.1 | |
| Olmo-3-1125-32B @ stage3-step5000 | 5000 | 1.801 | 1.74 [1.53, 1.95] | 1.43 / 0.30 | -12.56 [-12.62, -12.50] | 4.8 [3.6, 6.2] | 3.0 [2.2, 3.9] | 47.1 | 12.4 | |
| Olmo-3-1125-32B @ main (end of stage) | 11921 | 1.735 | 1.35 [1.17, 1.54] | 1.09 / 0.27 | -13.02 [-13.08, -12.97] | 4.0 [2.9, 5.2] | 2.5 [1.9, 3.2] | 48.1 | 14.0 | |

Olmo 3 32B Think, instruction tuning (SFT) (average of the two SFT runs (learning rates 1e-4 and 5e-5) at step 10,790):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1125-32B @ main (start) | 0 | 1.735 | 1.35 [1.17, 1.54] | 1.09 / 0.27 | -13.02 [-13.08, -12.97] | 4.0 [2.9, 5.2] | 2.5 [1.9, 3.2] | 48.1 | 14.0 | |
| Olmo-3-32B-Think-SFT @ 1e-4-step1000 | 1000 | 1.864 | 2.15 [1.91, 2.40] | 1.81 / 0.34 | -12.20 [-12.26, -12.13] | 5.3 [4.0, 6.6] | 3.6 [2.8, 4.4] | 46.1 | 13.4 | |
| Olmo-3-32B-Think-SFT @ 1e-4-step2000 | 2000 | 1.891 | 2.27 [2.02, 2.54] | 1.90 / 0.37 | -12.20 [-12.26, -12.14] | 5.8 [4.5, 7.3] | 3.8 [3.0, 4.6] | 45.7 | 12.6 | |
| Olmo-3-32B-Think-SFT @ 1e-4-step5000 | 5000 | 1.906 | 2.53 [2.26, 2.83] | 2.10 / 0.43 | -12.19 [-12.26, -12.13] | 5.6 [4.4, 7.0] | 3.9 [3.1, 4.8] | 44.9 | 12.6 | |
| Olmo-3-32B-Think-SFT @ main (end of stage) | 10790 | 1.962 | 2.08 [1.83, 2.35] | 1.71 / 0.37 | -13.52 [-13.59, -13.46] | 5.2 [3.9, 6.6] | 3.7 [2.8, 4.7] | 45.4 | 12.3 | |

Olmo 3 32B Think, preference tuning (DPO):

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-32B-Think-SFT @ main (start) | 0 | 1.962 | 2.08 [1.83, 2.35] | 1.71 / 0.37 | -13.52 [-13.59, -13.46] | 5.2 [3.9, 6.6] | 3.7 [2.8, 4.7] | 45.4 | 12.3 | |
| Olmo-3-32B-Think-DPO @ main (end of stage) |  | 1.994 | 2.11 [1.86, 2.38] | 1.71 / 0.40 | -13.60 [-13.67, -13.54] | 5.4 [4.2, 6.8] | 3.9 [3.0, 4.9] | 45.5 | 12.2 | |

Olmo 3 32B Think, RL:

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-32B-Think-DPO @ main (start) | 0 | 1.994 | 2.11 [1.86, 2.38] | 1.71 / 0.40 | -13.60 [-13.67, -13.54] | 5.4 [4.2, 6.8] | 3.9 [3.0, 4.9] | 45.5 | 12.2 | |
| Olmo-3.1-32B-Think @ step_0250 | 250 | 1.997 | 2.12 [1.86, 2.38] | 1.72 / 0.40 | -13.60 [-13.66, -13.53] | 5.4 [4.1, 6.7] | 3.9 [3.0, 4.8] | 45.5 | 12.2 | |
| Olmo-3.1-32B-Think @ step_0500 | 500 | 2.000 | 2.13 [1.87, 2.39] | 1.73 / 0.40 | -13.60 [-13.67, -13.54] | 5.5 [4.3, 6.9] | 3.9 [3.0, 4.9] | 45.3 | 12.1 | |
| Olmo-3-32B-Think @ main | 750 | 2.006 | 2.15 [1.88, 2.42] | 1.74 / 0.40 | -13.60 [-13.67, -13.54] | 5.5 [4.2, 6.9] | 3.9 [3.0, 4.9] | 45.3 | 12.1 | |
| Olmo-3.1-32B-Think @ step_1000 | 1000 | 2.008 | 2.15 [1.88, 2.42] | 1.74 / 0.40 | -13.60 [-13.67, -13.54] | 5.5 [4.2, 6.9] | 3.9 [3.0, 4.9] | 45.3 | 12.2 | |
| Olmo-3.1-32B-Think @ step_1500 | 1500 | 2.087 | 2.37 [2.09, 2.66] | 1.93 / 0.44 | -13.60 [-13.67, -13.53] | 5.7 [4.4, 7.1] | 4.1 [3.2, 5.1] | 44.9 | 12.3 | |
| Olmo-3.1-32B-Think @ step_2000 | 2000 | 2.084 | 2.38 [2.10, 2.67] | 1.94 / 0.44 | -13.58 [-13.65, -13.51] | 5.9 [4.6, 7.4] | 4.2 [3.3, 5.1] | 44.8 | 12.2 | |
| Olmo-3.1-32B-Think @ main (end of stage) | 2300 | 2.086 | 2.37 [2.09, 2.66] | 1.94 / 0.43 | -13.58 [-13.66, -13.51] | 5.9 [4.6, 7.3] | 4.1 [3.3, 5.1] | 44.8 | 12.0 | |

Change over each stage of each chain (end against start, paired; intervals from 2,000 resamples of the documents, of the word positions for the split-word columns):

| chain | stage | checkpoints | starts per 1,000: start -> end | change (%) | difference | log-odds: start -> end | difference (nats) | split word, known words (%): start -> end | difference (points) | split word, all words (%): start -> end | difference (points) | words known (%): start -> end | loss on the documents (nats): start -> end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Olmo 3 7B (Think) | mid-training | 18 | 2.26 -> 1.99 | -12.1% [-18.1, -6.0] | -0.28 [-0.42, -0.13] | -12.45 -> -12.56 | -0.114 [-0.144, -0.084] | 4.9 -> 4.9 | -0.1 [-1.2, +1.2] | 3.3 -> 3.5 | +0.1 [-0.5, +0.8] | 44.5 -> 44.4 | 1.998 -> 1.959 |
| Olmo 3 7B (Think) | long-context stage | 9 | 1.99 -> 2.18 | +9.8% [+4.3, +16.0] | +0.20 [+0.09, +0.30] | -12.56 -> -12.34 | +0.216 [+0.197, +0.235] | 4.9 -> 5.4 | +0.5 [-0.4, +1.5] | 3.5 -> 3.8 | +0.3 [-0.2, +0.9] | 44.4 -> 43.2 | 1.959 -> 2.004 |
| Olmo 3 7B (Think) | instruction tuning (SFT) | 18 | 2.18 -> 4.38 | +100.3% [+87.3, +114.0] | +2.19 [+1.89, +2.51] | -12.34 -> -12.45 | -0.105 [-0.138, -0.074] | 5.4 -> 8.4 | +3.0 [+1.6, +4.4] | 3.8 -> 5.5 | +1.7 [+1.0, +2.4] | 43.2 -> 39.1 | 2.004 -> 2.346 |
| Olmo 3 7B (Think) | preference tuning (DPO) | 2 | 4.38 -> 4.17 | -4.6% [-5.5, -3.7] | -0.20 [-0.25, -0.16] | -12.45 -> -12.60 | -0.150 [-0.154, -0.146] | 8.4 -> 8.7 | +0.2 [-0.4, +0.9] | 5.5 -> 5.8 | +0.3 [+0.1, +0.6] | 39.1 -> 39.7 | 2.346 -> 2.371 |
| Olmo 3 7B (Think) | RL | 18 | 4.17 -> 4.49 | +7.5% [+6.4, +8.4] | +0.31 [+0.26, +0.36] | -12.60 -> -12.60 | +0.001 [-0.005, +0.007] | 8.7 -> 8.4 | -0.2 [-0.9, +0.4] | 5.8 -> 5.8 | -0.1 [-0.3, +0.2] | 39.7 -> 39.5 | 2.371 -> 2.391 |
| Olmo 3 7B Instruct | instruction tuning (SFT) | 2 | 4.38 -> 4.30 | -1.7% [-6.7, +3.5] | -0.07 [-0.30, +0.15] | -12.45 -> -12.64 | -0.190 [-0.213, -0.166] | 8.4 -> 7.8 | -0.6 [-2.1, +0.8] | 5.5 -> 5.3 | -0.2 [-0.9, +0.5] | 39.1 -> 38.8 | 2.346 -> 2.371 |
| Olmo 3 7B Instruct | preference tuning (DPO) | 2 | 4.30 -> 4.46 | +3.7% [+1.7, +5.5] | +0.16 [+0.07, +0.24] | -12.64 -> -12.80 | -0.160 [-0.172, -0.148] | 7.8 -> 9.0 | +1.2 [+0.3, +2.1] | 5.3 -> 6.1 | +0.8 [+0.3, +1.3] | 38.8 -> 38.6 | 2.371 -> 2.489 |
| Olmo 3 7B Instruct | RL | 6 | 4.46 -> 5.05 | +13.2% [+11.7, +14.7] | +0.59 [+0.50, +0.69] | -12.80 -> -12.73 | +0.072 [+0.063, +0.081] | 9.0 -> 8.9 | -0.1 [-0.9, +0.8] | 6.1 -> 6.3 | +0.2 [-0.2, +0.6] | 38.6 -> 37.7 | 2.489 -> 2.545 |
| Olmo 3 7B RL-Zero (math) | RL | 15 | 2.18 -> 2.22 | +1.6% [+0.9, +2.4] | +0.04 [+0.02, +0.05] | -12.34 -> -12.35 | -0.007 [-0.011, -0.002] | 5.4 -> 5.3 | -0.1 [-0.5, +0.3] | 3.8 -> 3.7 | -0.1 [-0.3, +0.1] | 43.2 -> 43.0 | 2.004 -> 2.010 |
| OLMo 2 13B | mid-training | 14 | 2.20 -> 1.72 | -21.8% [-27.0, -15.9] | -0.48 [-0.62, -0.34] | -12.33 -> -13.13 | -0.794 [-0.834, -0.754] | 4.8 -> 3.9 | -0.9 [-1.7, -0.1] | 3.0 -> 2.6 | -0.3 [-0.8, +0.1] | 44.2 -> 46.4 | 2.000 -> 1.897 |
| OLMo 2 13B | instruction tuning (SFT) | 2 | 1.72 -> 1.66 | -3.3% [-7.1, +0.6] | -0.06 [-0.12, +0.01] | -13.13 -> -13.43 | -0.299 [-0.311, -0.288] | 3.9 -> 4.3 | +0.5 [-0.2, +1.2] | 2.6 -> 2.9 | +0.2 [-0.1, +0.6] | 46.4 -> 46.0 | 1.897 -> 1.919 |
| OLMo 2 13B | preference tuning (DPO) | 2 | 1.66 -> 1.95 | +17.4% [+12.9, +22.1] | +0.29 [+0.21, +0.37] | -13.43 -> -14.12 | -0.693 [-0.722, -0.666] | 4.3 -> 5.5 | +1.1 [+0.3, +1.9] | 2.9 -> 3.4 | +0.5 [+0.2, +0.9] | 46.0 -> 45.9 | 1.919 -> 2.129 |
| OLMo 2 13B | RL round 1 | 6 | 1.95 -> 1.98 | +1.5% [+1.1, +2.0] | +0.03 [+0.02, +0.04] | -14.12 -> -14.13 | -0.015 [-0.016, -0.014] | 5.5 -> 5.7 | +0.2 [+0.0, +0.5] | 3.4 -> 3.6 | +0.2 [+0.0, +0.4] | 45.9 -> 45.8 | 2.129 -> 2.142 |
| OLMo 2 13B | RL round 2 | 5 | 1.98 -> 2.00 | +0.5% [+0.2, +0.9] | +0.01 [+0.00, +0.02] | -14.13 -> -14.14 | -0.010 [-0.011, -0.009] | 5.7 -> 5.8 | +0.1 [-0.2, +0.4] | 3.6 -> 3.6 | +0.0 [-0.2, +0.2] | 45.8 -> 45.9 | 2.142 -> 2.151 |
| OLMo 2 13B | RL round 3 | 6 | 2.00 -> 2.00 | +0.4% [+0.0, +0.7] | +0.01 [+0.00, +0.01] | -14.14 -> -14.16 | -0.012 [-0.013, -0.011] | 5.8 -> 5.8 | +0.0 [-0.3, +0.4] | 3.6 -> 3.6 | +0.0 [-0.2, +0.2] | 45.9 -> 45.7 | 2.151 -> 2.158 |
| OLMo 2 7B | mid-training | 14 | 2.92 -> 2.38 | -18.3% [-22.2, -14.3] | -0.53 [-0.67, -0.41] | -11.96 -> -12.58 | -0.621 [-0.658, -0.584] | 6.2 -> 4.5 | -1.7 [-2.7, -0.6] | 4.0 -> 3.0 | -1.0 [-1.5, -0.5] | 42.1 -> 44.6 | 2.122 -> 2.005 |
| OLMo 2 7B | instruction tuning (SFT) | 2 | 2.38 -> 2.46 | +3.1% [-1.3, +8.2] | +0.07 [-0.03, +0.19] | -12.58 -> -13.06 | -0.478 [-0.494, -0.460] | 4.5 -> 6.2 | +1.7 [+0.5, +2.8] | 3.0 -> 3.8 | +0.7 [+0.2, +1.3] | 44.6 -> 42.5 | 2.005 -> 2.126 |
| OLMo 2 7B | preference tuning (DPO) | 2 | 2.46 -> 2.93 | +19.0% [+14.7, +23.4] | +0.47 [+0.36, +0.58] | -13.06 -> -13.53 | -0.475 [-0.504, -0.445] | 6.2 -> 8.0 | +1.8 [+1.0, +2.6] | 3.8 -> 5.0 | +1.2 [+0.8, +1.7] | 42.5 -> 42.5 | 2.126 -> 2.416 |
| OLMo 2 7B | RL | 8 | 2.93 -> 2.95 | +0.7% [+0.2, +1.2] | +0.02 [+0.01, +0.04] | -13.53 -> -13.57 | -0.038 [-0.039, -0.036] | 8.0 -> 7.8 | -0.2 [-0.5, +0.2] | 5.0 -> 4.9 | -0.1 [-0.3, +0.1] | 42.5 -> 42.5 | 2.416 -> 2.445 |
| Olmo 3 32B Think | mid-training | 5 | 1.83 -> 1.30 | -29.2% [-35.3, -22.8] | -0.53 [-0.66, -0.41] | -12.89 -> -13.18 | -0.298 [-0.323, -0.273] | 3.4 -> 3.8 | +0.4 [-0.5, +1.3] | 2.4 -> 2.4 | +0.0 [-0.5, +0.6] | 47.1 -> 48.2 | 1.772 -> 1.709 |
| Olmo 3 32B Think | long-context stage | 5 | 1.30 -> 1.35 | +4.3% [-2.5, +11.3] | +0.06 [-0.03, +0.14] | -13.18 -> -13.02 | +0.162 [+0.148, +0.176] | 3.8 -> 4.0 | +0.2 [-0.7, +1.1] | 2.4 -> 2.5 | +0.1 [-0.4, +0.6] | 48.2 -> 48.1 | 1.709 -> 1.735 |
| Olmo 3 32B Think | instruction tuning (SFT) | 5 | 1.35 -> 2.08 | +53.6% [+42.8, +65.5] | +0.73 [+0.58, +0.87] | -13.02 -> -13.52 | -0.497 [-0.533, -0.461] | 4.0 -> 5.2 | +1.2 [+0.2, +2.3] | 2.5 -> 3.7 | +1.2 [+0.7, +1.8] | 48.1 -> 45.4 | 1.735 -> 1.962 |
| Olmo 3 32B Think | preference tuning (DPO) | 2 | 2.08 -> 2.11 | +1.5% [+0.6, +2.4] | +0.03 [+0.01, +0.05] | -13.52 -> -13.60 | -0.083 [-0.087, -0.079] | 5.2 -> 5.4 | +0.2 [-0.0, +0.5] | 3.7 -> 3.9 | +0.2 [+0.0, +0.3] | 45.4 -> 45.5 | 1.962 -> 1.994 |
| Olmo 3 32B Think | RL | 8 | 2.11 -> 2.37 | +12.3% [+9.6, +15.2] | +0.26 [+0.20, +0.32] | -13.60 -> -13.58 | +0.018 [+0.008, +0.028] | 5.4 -> 5.9 | +0.5 [-0.1, +1.1] | 3.9 -> 4.1 | +0.2 [-0.1, +0.6] | 45.5 -> 44.8 | 1.994 -> 2.086 |
| OLMo 2 13B | RL, three rounds together | 12 | 1.95 -> 2.00 | +2.5% [+1.8, +3.1] | +0.05 [+0.04, +0.06] | -14.12 -> -14.16 | -0.037 [-0.039, -0.035] | 5.5 -> 5.8 | +0.4 [+0.1, +0.7] | 3.4 -> 3.6 | +0.2 [+0.0, +0.4] | 45.9 -> 45.7 | 2.129 -> 2.158 |

What the models emit, from E21 (`results/e21_olmo_stages/stats_main.json`, `chains[...].rl_run`; the panel cut from the old figure; change with a 95% paired bootstrap interval over prompts):

| RL run | RL steps | emitted on chat prompts, first non-canonical token per 1,000: RL start -> last release | change (%) | emitted, raw continuation: start -> last release | change (%) |
|---|---|---|---|---|---|
| Olmo 3 7B (Think) | 1400 | 0.77 -> 0.39 | -49.4 [-56.6, -41.3] | 2.35 -> 1.84 | -21.7 [-38.8, +0.8] |
| OLMo 2 13B | 1020 | 0.21 -> 0.23 | +10.2 [-35.4, +96.4] | 0.56 -> 0.54 | -4.7 [-39.9, +47.9] |
| Olmo 3 7B Instruct | 450 | 0.87 -> 0.75 | -13.5 [-34.8, +16.2] | 3.43 -> 2.36 | -31.2 [-46.0, -10.5] |
| Olmo 3 7B RL-Zero (math) | 2800 | 0.41 -> 0.16 | -59.8 [-70.4, -44.6] | 1.24 -> 1.22 | -1.9 [-27.5, +30.6] |
| Olmo 3 32B Think | 2300 | 0.16 -> 0.13 | -18.3 [-34.4, +0.7] | 0.90 -> 0.99 | +9.8 [-23.5, +59.9] |
