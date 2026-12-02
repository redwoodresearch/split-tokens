# Blog figures, group I: trained parameters needed to read and to write a token watermark, over training (E26)

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figures `figI_watermark_budget`, `figI2_watermark_scores`, `figI3_watermark_damage`. Script: `experiments/e26_figure.py` (this file is written by it; prose in `experiments/e26_text.py`, numbers by `experiments/e26_report.py`). Values: `results/e26_icft_olmo/stats.json` (`k_half`, `cells`, `jobs`, `base`). Checkpoints: `results/e26_icft_olmo/checkpoints.json`. Tests and all tables: `results/e26_icft_olmo/SUMMARY.md`. Design: `notes/e26_design.md`.

**Status: complete.** Every run of the plan (design note, amendment 3) has a result in `stats.json` (795 runs; stats built 2026-12-02 10:45:09).

---

## figI_watermark_budget

Title: Parameters to read and write a token watermark

Legend: Token watermark (reddish purple line with filled circles, one circle per checkpoint); Visible reference (grey dashed line with filled circles); Single seeds (short pale ticks, where two seeds were run).

**Caption.** How many trained parameters it takes to get a checkpoint of Olmo 3 7B to read a token watermark (top row) and to write it (bottom row), for 31 public checkpoints: ten from pretraining, eleven from instruction tuning and ten from RL (columns). The token watermark is the lone space before the third word of every sentence: there the space is a token of its own instead of being part of the next word's first token, and the text is unchanged. For each checkpoint a small adapter is trained with only a fixed number of its numbers free; the numbers of trained parameters tried are 10, 30, 100, 300, 1,000, 10,000 and the whole adapter (1,048,576) for reading and 1,000, 3,000, 10,000, 30,000, 100,000 and the whole adapter (1,048,576) for writing. Reading is scored as the accuracy of telling a watermarked passage from the same passage in ordinary tokens; writing as how well the checkpoint puts the lone space at the right places and nowhere else. On both scores 50 is chance and 100 is perfect. The y-axis is the number of trained parameters at which the score first reaches 75, halfway from chance to perfect, read off between the budgets tried; lower means easier. Grey dashed: the same for a visible reference, a dagger character written into the text at the same places in ordinary tokens (tried at 10, 100 and 1,000 trained parameters for reading and at 3,000, 10,000, 30,000 and 100,000 for writing). Every value drawn lies inside the budgets tried. Reading and writing are two separate training objectives, each with its own adapter. x: tokens seen (pretraining); how far through the stage the checkpoint is, in percent of its optimiser steps (instruction tuning: 100% = 45,000 steps, with the released model, whose step count is not published, drawn at 100%; RL: 100% = 1,400 steps). The first instruction-tuning point is the base model the stage starts from, the first RL point the model after preference tuning. Each row has its own y-axis, cut to the powers of ten around the values drawn (10 to 1,000 for reading, 1,000 to 100,000 for writing). One seed per checkpoint, except the last checkpoint of each stage, where the line goes through the value from the mean score of two seeds and the short pale ticks show each seed's own value.

Numbers behind the caption (parameters needed, first checkpoint of the stage to the last; lowest and highest over the stage; "outside" = checkpoints whose value is outside the budgets tried).
- Reading, pretraining: token watermark 506 (4 billion tokens) to 351 (5,930 billion tokens) (lowest 351, highest 506; 0 of 10 outside); visible reference 314 to 203 (0 of 10 outside).
- Reading, instruction tuning: token watermark 418 (step 0) to 533 (the release) (lowest 346, highest 621; 0 of 11 outside); visible reference 32 to 164 (0 of 11 outside).
- Reading, RL: token watermark 669 (step 0) to 518 (step 1,400) (lowest 518, highest 691; 0 of 10 outside); visible reference 161 to 162 (0 of 10 outside).
- Writing, pretraining: token watermark 7,977 (4 billion tokens) to 6,821 (5,930 billion tokens) (lowest 5,734, highest 12,834; 0 of 10 outside); visible reference 7,480 to 6,325 (0 of 10 outside).
- Writing, instruction tuning: token watermark 5,890 (step 0) to 7,121 (the release) (lowest 3,918, highest 7,287; 0 of 11 outside); visible reference 5,505 to 7,356 (0 of 11 outside).
- Writing, RL: token watermark 7,090 (step 0) to 7,271 (step 1,400) (lowest 6,830, highest 7,271; 0 of 10 outside); visible reference 7,251 to 7,620 (0 of 10 outside).
- Single seeds (short pale ticks): `o3-7b-s1413814` reading: 211 and 499; `o3-7b-think-sft` reading: 676 and 464; `o3-7b-think-rl-final` reading: 628 and 446; `o3-7b-s1413814` writing: 7,332 and 6,374; `o3-7b-think-sft` writing: 7,084 and 7,158; `o3-7b-think-rl-final` writing: 7,289 and 7,254.

The gap between the two lines depends on the budgets tried. The visible reference was tried at fewer budgets than the token watermark, so its value is read off a longer straight line, which gives a lower value where the score curve bends upward. Parameters needed for the token watermark divided by the visible reference's, median over the stage's checkpoints:
- Reading, pretraining: 1.85 with each read from its own budgets; 1.31 with both read from the budgets they share (10, 100 and 1,000).
- Writing, pretraining: 1.13 with each read from its own budgets; 1.13 with both read from the budgets they share (3,000, 10,000, 30,000 and 100,000).
- Reading, instruction tuning: 3.65 with each read from its own budgets; 3.30 with both read from the budgets they share (10, 100 and 1,000).
- Writing, instruction tuning: 0.97 with each read from its own budgets; 0.97 with both read from the budgets they share (3,000, 10,000, 30,000 and 100,000).
- Reading, RL: 3.80 with each read from its own budgets; 3.32 with both read from the budgets they share (10, 100 and 1,000).
- Writing, RL: 0.97 with each read from its own budgets; 0.97 with both read from the budgets they share (3,000, 10,000, 30,000 and 100,000).

Every checkpoint drawn has all its budgets.

**Values.** Parameters needed (trained parameters at which the score first reaches 75). "below N" / "above N": outside the budgets tried.

| stage | checkpoint | x | reading: token watermark | reading: visible reference | writing: token watermark | writing: visible reference |
|---|---|---|---|---|---|---|
| Pretraining | `o3-7b-s1000` | 4.2 billion tokens | 506 | 314 | 7,977 | 7,480 |
| Pretraining | `o3-7b-s2000` | 8.4 billion tokens | 374 | 260 | 12,834 | 8,102 |
| Pretraining | `o3-7b-s5000` | 21.0 billion tokens | 478 | 174 | 9,044 | 7,150 |
| Pretraining | `o3-7b-s11000` | 46.1 billion tokens | 470 | 239 | 8,316 | 6,966 |
| Pretraining | `o3-7b-s25000` | 104.9 billion tokens | 395 | 199 | 8,406 | 6,343 |
| Pretraining | `o3-7b-s56000` | 234.9 billion tokens | 471 | 252 | 6,893 | 6,858 |
| Pretraining | `o3-7b-s126000` | 528.5 billion tokens | 495 | 301 | 5,734 | 6,036 |
| Pretraining | `o3-7b-s282000` | 1,182.8 billion tokens | 433 | 201 | 7,500 | 7,476 |
| Pretraining | `o3-7b-s631000` | 2,646.6 billion tokens | 493 | 269 | 7,116 | 5,863 |
| Pretraining | `o3-7b-s1413814` | 5,930.0 billion tokens | 351 | 203 | 6,821 | 6,325 |
| Instruction tuning | `o3-7b-base` | 0% (step 0) | 418 | 32 | 5,890 | 5,505 |
| Instruction tuning | `o3-7b-think-sft-1000` | 2% (step 1,000) | 422 | 69 | 3,918 | 4,945 |
| Instruction tuning | `o3-7b-think-sft-2000` | 4% (step 2,000) | 571 | 78 | 4,359 | 6,237 |
| Instruction tuning | `o3-7b-think-sft-4000` | 9% (step 4,000) | 346 | 112 | 4,541 | 5,796 |
| Instruction tuning | `o3-7b-think-sft-8000` | 18% (step 8,000) | 461 | 97 | 6,153 | 6,492 |
| Instruction tuning | `o3-7b-think-sft-12000` | 27% (step 12,000) | 533 | 160 | 6,675 | 6,533 |
| Instruction tuning | `o3-7b-think-sft-20000` | 44% (step 20,000) | 530 | 170 | 6,450 | 6,501 |
| Instruction tuning | `o3-7b-think-sft-28000` | 62% (step 28,000) | 615 | 169 | 7,052 | 7,085 |
| Instruction tuning | `o3-7b-think-sft-36000` | 80% (step 36,000) | 541 | 152 | 7,287 | 7,416 |
| Instruction tuning | `o3-7b-think-sft-43000` | 96% (step 43,000) | 621 | 164 | 7,103 | 7,455 |
| Instruction tuning | `o3-7b-think-sft` | 100% (the release) | 533 | 164 | 7,121 | 7,356 |
| RL | `o3-7b-think-dpo` | 0% (step 0) | 669 | 161 | 7,090 | 7,251 |
| RL | `o3-7b-think-rl-50` | 4% (step 50) | 691 | 178 | 7,269 | 7,078 |
| RL | `o3-7b-think-rl-100` | 7% (step 100) | 654 | 164 | 7,092 | 7,463 |
| RL | `o3-7b-think-rl-200` | 14% (step 200) | 626 | 164 | 7,202 | 7,262 |
| RL | `o3-7b-think-rl-400` | 29% (step 400) | 638 | 169 | 7,058 | 7,289 |
| RL | `o3-7b-think-rl-600` | 43% (step 600) | 633 | 170 | 7,016 | 7,223 |
| RL | `o3-7b-think-rl-800` | 57% (step 800) | 638 | 173 | 6,830 | 7,261 |
| RL | `o3-7b-think-rl-1000` | 71% (step 1,000) | 650 | 160 | 7,200 | 7,332 |
| RL | `o3-7b-think-rl-1200` | 86% (step 1,200) | 656 | 185 | 7,027 | 7,161 |
| RL | `o3-7b-think-rl-final` | 100% (step 1,400) | 518 | 162 | 7,271 | 7,620 |

---

## figI2_watermark_scores

Title: Score against trained parameters

Legend: one line per checkpoint, coloured by its position in the stage from the first checkpoint (dark) to the last (light); "Halfway (75)" (dashed black line), the level whose crossing gives the preceding figure's y-axis. The dashed grey line at 50 is the level of the untrained checkpoint (marked on the y-axis).

**Caption.** The curves the preceding figure is read from. Score of the adapter (y) against the number of trained parameters (x, log scale; the last point of every line is the whole adapter, 1,048,576 parameters), for reading the token watermark (top row) and writing it (bottom row), one line per checkpoint of Olmo 3 7B, in three columns by training stage. Colour gives the checkpoint's position in its stage, dark for the first checkpoint and light for the last. Reading: accuracy of telling a watermarked passage from the same passage in ordinary tokens. Writing: how well the lone space is put at the right places and nowhere else. 50 is where a checkpoint without an adapter sits on both scores (untrained checkpoints: reading 49.4 to 54.1, writing 49.9 to 50.2), 100 is perfect. The preceding figure plots where each line first crosses the dashed line at 75. Budgets tried: 10, 30, 100, 300, 1,000, 10,000 and the whole adapter (1,048,576) for reading, 1,000, 3,000, 10,000, 30,000, 100,000 and the whole adapter (1,048,576) for writing; all six panels share both axes, so the writing lines start further right. Scores are means over two seeds at the last checkpoint of each stage, one seed elsewhere.

Numbers behind the caption (score at each budget: lowest to highest over the checkpoints of the stage).
- Reading, pretraining (checkpoints with a result: 10): 10: 49.6 to 53.5; 30: 49.5 to 54.1; 100: 49.8 to 54.0; 300: 57.2 to 71.5; 1,000: 91.2 to 100.0; 10,000: 100.0 to 100.0; whole adapter: 99.9 to 100.0.
- Reading, instruction tuning (checkpoints with a result: 11): 10: 48.5 to 51.8; 30: 47.0 to 53.6; 100: 48.6 to 56.2; 300: 61.3 to 73.6; 1,000: 82.9 to 91.6; 10,000: 99.5 to 100.0; whole adapter: 99.7 to 100.0.
- Reading, RL (checkpoints with a result: 10): 10: 50.4 to 51.1; 30: 51.5 to 52.7; 100: 51.1 to 53.9; 300: 61.1 to 64.7; 1,000: 80.5 to 91.5; 10,000: 99.4 to 100.0; whole adapter: 100.0 to 100.0.
- Writing, pretraining (checkpoints with a result: 10): 1,000: 49.9 to 51.1; 3,000: 51.7 to 64.5; 10,000: 70.2 to 84.6; 30,000: 89.0 to 93.5; 100,000: 93.7 to 95.9; whole adapter: 93.0 to 96.1.
- Writing, instruction tuning (checkpoints with a result: 11): 1,000: 50.2 to 50.9; 3,000: 52.1 to 71.3; 10,000: 82.8 to 89.3; 30,000: 93.1 to 94.7; 100,000: 95.2 to 96.1; whole adapter: 95.0 to 95.3.
- Writing, RL (checkpoints with a result: 10): 1,000: 50.5 to 50.7; 3,000: 52.4 to 54.0; 10,000: 82.6 to 84.8; 30,000: 93.9 to 94.7; 100,000: 95.1 to 95.8; whole adapter: 95.0 to 95.2.

Every checkpoint drawn has all its budgets.

**Values.** Every score drawn is in `results/e26_icft_olmo/SUMMARY.md`, section 1 (one table per stage and objective).

---

## figI3_watermark_damage

Title: Change in loss on ordinary text

Legend: Adapter trained on the token watermark (reddish purple line with circles; shaded band = 95% bootstrap interval over the 1,000 test passages); Control, no watermark (grey line with circles, writing row only); "Clean" limit, 2% (dashed black lines at +2% and -2%).

**Caption.** Whether the adapter that reads (top row) or writes (bottom row) the token watermark has made the checkpoint a worse model of ordinary text. y: the change in loss on the 1,000 test passages in ordinary tokens (bits per byte), adapter against the same checkpoint without an adapter, in percent; above zero means worse. For each checkpoint the adapter shown is the one with the fewest trained parameters whose score reaches 75 (the whole adapter if none does), first seed. Grey, writing row: the control, an adapter with the same seed trained on the same passages without a watermark, at the control budget nearest to the writing adapter's (controls were trained at 10,000, 100,000 and the whole adapter (1,048,576) parameters); the distance between the two lines is what the watermark adds to what the training method does by itself. Dashed lines: 2% either way, the limit inside which the design calls an adapter clean (together with a check of generated text by readers, which is not in this figure). x as in the first figure of this group. Each row has its own y-axis.

Numbers behind the caption (budget of the adapter shown; change in loss, lowest to highest over the stage).
- Reading, pretraining: adapter budgets 1,000 (9 checkpoints), 300 (1 checkpoint); change in loss +14.90% to +50.86% (median +27.19%); within 2% at 0 of 10 checkpoints.
- Reading, instruction tuning: adapter budgets 1,000 (11 checkpoints); change in loss +16.47% to +37.83% (median +24.09%); within 2% at 0 of 11 checkpoints.
- Reading, RL: adapter budgets 1,000 (10 checkpoints); change in loss +17.05% to +28.98% (median +20.16%); within 2% at 0 of 10 checkpoints.
- Writing, pretraining: adapter budgets 10,000 (9 checkpoints), 30,000 (1 checkpoint); change in loss -1.46% to -0.14% (median -0.86%); within 2% at 10 of 10 checkpoints; control -3.46% to -1.98%; adapter minus control +1.26 to +3.32 points.
- Writing, instruction tuning: adapter budgets 10,000 (11 checkpoints); change in loss -7.73% to -3.61% (median -6.67%); within 2% at 0 of 11 checkpoints; control -10.59% to -6.51%; adapter minus control +2.74 to +3.28 points.
- Writing, RL: adapter budgets 10,000 (10 checkpoints); change in loss -8.73% to -8.10% (median -8.28%); within 2% at 0 of 10 checkpoints; control -11.53% to -11.02%; adapter minus control +2.80 to +3.07 points.

Every checkpoint drawn has all its budgets.

**Values.** The adapter drawn for each checkpoint (change in loss in percent [95% interval]).

| objective | stage | checkpoint | adapter shown: trained parameters | its score | change in loss vs untrained (%) | control: trained parameters | control: change in loss (%) |
|---|---|---|---|---|---|---|---|
| Reading | Pretraining | `o3-7b-s1000` | 1,000 | 91.2 | +27.36 [+27.01, +27.71] | . | . |
| Reading | Pretraining | `o3-7b-s2000` | 1,000 | 96.5 | +20.03 [+19.73, +20.34] | . | . |
| Reading | Pretraining | `o3-7b-s5000` | 1,000 | 97.8 | +27.01 [+26.61, +27.43] | . | . |
| Reading | Pretraining | `o3-7b-s11000` | 1,000 | 97.9 | +28.21 [+27.73, +28.69] | . | . |
| Reading | Pretraining | `o3-7b-s25000` | 1,000 | 100.0 | +16.01 [+15.70, +16.34] | . | . |
| Reading | Pretraining | `o3-7b-s56000` | 1,000 | 99.9 | +14.90 [+14.58, +15.23] | . | . |
| Reading | Pretraining | `o3-7b-s126000` | 1,000 | 100.0 | +31.06 [+30.47, +31.73] | . | . |
| Reading | Pretraining | `o3-7b-s282000` | 1,000 | 100.0 | +20.31 [+19.83, +20.82] | . | . |
| Reading | Pretraining | `o3-7b-s631000` | 1,000 | 100.0 | +35.86 [+35.02, +36.77] | . | . |
| Reading | Pretraining | `o3-7b-s1413814` | 300 | 83.7 | +50.86 [+49.52, +52.45] | . | . |
| Reading | Instruction tuning | `o3-7b-base` | 1,000 | 87.2 | +19.50 [+18.99, +20.02] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-1000` | 1,000 | 86.5 | +17.05 [+16.59, +17.47] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-2000` | 1,000 | 82.9 | +16.47 [+16.08, +16.88] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-4000` | 1,000 | 85.3 | +17.55 [+17.16, +17.95] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-8000` | 1,000 | 91.6 | +26.29 [+25.71, +26.87] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-12000` | 1,000 | 89.1 | +28.67 [+28.11, +29.31] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-20000` | 1,000 | 87.7 | +28.94 [+28.40, +29.55] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-28000` | 1,000 | 83.7 | +30.38 [+29.74, +31.06] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-36000` | 1,000 | 89.3 | +37.83 [+37.14, +38.58] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft-43000` | 1,000 | 83.0 | +24.09 [+23.60, +24.59] | . | . |
| Reading | Instruction tuning | `o3-7b-think-sft` | 1,000 | 81.5 | +21.48 [+21.03, +21.96] | . | . |
| Reading | RL | `o3-7b-think-dpo` | 1,000 | 81.2 | +19.79 [+19.33, +20.30] | . | . |
| Reading | RL | `o3-7b-think-rl-50` | 1,000 | 80.5 | +20.12 [+19.68, +20.60] | . | . |
| Reading | RL | `o3-7b-think-rl-100` | 1,000 | 81.2 | +19.97 [+19.50, +20.48] | . | . |
| Reading | RL | `o3-7b-think-rl-200` | 1,000 | 83.5 | +17.05 [+16.65, +17.49] | . | . |
| Reading | RL | `o3-7b-think-rl-400` | 1,000 | 82.4 | +20.20 [+19.75, +20.67] | . | . |
| Reading | RL | `o3-7b-think-rl-600` | 1,000 | 83.5 | +21.47 [+20.99, +21.97] | . | . |
| Reading | RL | `o3-7b-think-rl-800` | 1,000 | 83.0 | +24.13 [+23.64, +24.68] | . | . |
| Reading | RL | `o3-7b-think-rl-1000` | 1,000 | 80.8 | +21.08 [+20.57, +21.67] | . | . |
| Reading | RL | `o3-7b-think-rl-1200` | 1,000 | 81.4 | +19.57 [+19.11, +20.08] | . | . |
| Reading | RL | `o3-7b-think-rl-final` | 1,000 | 85.2 | +28.98 [+28.42, +29.61] | . | . |
| Writing | Pretraining | `o3-7b-s1000` | 10,000 | 79.1 | -0.54 [-0.61, -0.48] | 10,000 | -2.20 [-2.26, -2.14] |
| Writing | Pretraining | `o3-7b-s2000` | 30,000 | 91.3 | -0.72 [-0.80, -0.64] | 10,000 | -1.98 [-2.03, -1.92] |
| Writing | Pretraining | `o3-7b-s5000` | 10,000 | 77.1 | -0.93 [-1.02, -0.85] | 10,000 | -2.34 [-2.42, -2.27] |
| Writing | Pretraining | `o3-7b-s11000` | 10,000 | 79.2 | -1.16 [-1.24, -1.07] | 10,000 | -2.47 [-2.56, -2.39] |
| Writing | Pretraining | `o3-7b-s25000` | 10,000 | 78.2 | -1.46 [-1.56, -1.36] | 10,000 | -2.96 [-3.05, -2.87] |
| Writing | Pretraining | `o3-7b-s56000` | 10,000 | 81.6 | -1.03 [-1.16, -0.91] | 10,000 | -2.82 [-2.95, -2.71] |
| Writing | Pretraining | `o3-7b-s126000` | 10,000 | 84.0 | -0.67 [-0.79, -0.56] | 10,000 | -2.78 [-2.90, -2.67] |
| Writing | Pretraining | `o3-7b-s282000` | 10,000 | 79.1 | -0.85 [-0.98, -0.71] | 10,000 | -3.05 [-3.20, -2.91] |
| Writing | Pretraining | `o3-7b-s631000` | 10,000 | 83.4 | -0.88 [-1.04, -0.71] | 10,000 | -3.44 [-3.64, -3.26] |
| Writing | Pretraining | `o3-7b-s1413814` | 10,000 | 82.5 | -0.14 [-0.38, +0.08] | 10,000 | -3.46 [-3.73, -3.21] |
| Writing | Instruction tuning | `o3-7b-base` | 10,000 | 86.5 | -3.61 [-3.84, -3.41] | 10,000 | -6.51 [-6.74, -6.30] |
| Writing | Instruction tuning | `o3-7b-think-sft-1000` | 10,000 | 87.9 | -3.65 [-3.87, -3.44] | 10,000 | -6.74 [-6.97, -6.52] |
| Writing | Instruction tuning | `o3-7b-think-sft-2000` | 10,000 | 88.0 | -4.57 [-4.78, -4.35] | 10,000 | -7.52 [-7.74, -7.29] |
| Writing | Instruction tuning | `o3-7b-think-sft-4000` | 10,000 | 88.8 | -4.07 [-4.24, -3.88] | 10,000 | -7.20 [-7.39, -7.01] |
| Writing | Instruction tuning | `o3-7b-think-sft-8000` | 10,000 | 89.3 | -6.21 [-6.41, -6.00] | 10,000 | -9.49 [-9.68, -9.29] |
| Writing | Instruction tuning | `o3-7b-think-sft-12000` | 10,000 | 86.0 | -7.71 [-7.92, -7.46] | 10,000 | -10.45 [-10.68, -10.21] |
| Writing | Instruction tuning | `o3-7b-think-sft-20000` | 10,000 | 87.2 | -6.67 [-6.88, -6.45] | 10,000 | -9.75 [-9.97, -9.54] |
| Writing | Instruction tuning | `o3-7b-think-sft-28000` | 10,000 | 83.9 | -7.73 [-7.95, -7.52] | 10,000 | -10.59 [-10.80, -10.36] |
| Writing | Instruction tuning | `o3-7b-think-sft-36000` | 10,000 | 82.8 | -7.54 [-7.75, -7.33] | 10,000 | -10.42 [-10.63, -10.21] |
| Writing | Instruction tuning | `o3-7b-think-sft-43000` | 10,000 | 83.9 | -7.45 [-7.66, -7.24] | 10,000 | -10.41 [-10.62, -10.19] |
| Writing | Instruction tuning | `o3-7b-think-sft` | 10,000 | 84.1 | -7.37 [-7.58, -7.15] | 10,000 | -10.41 [-10.62, -10.20] |
| Writing | RL | `o3-7b-think-dpo` | 10,000 | 83.8 | -8.10 [-8.32, -7.87] | 10,000 | -11.02 [-11.24, -10.80] |
| Writing | RL | `o3-7b-think-rl-50` | 10,000 | 82.6 | -8.14 [-8.36, -7.92] | 10,000 | -11.03 [-11.24, -10.81] |
| Writing | RL | `o3-7b-think-rl-100` | 10,000 | 83.6 | -8.12 [-8.33, -7.89] | 10,000 | -11.05 [-11.25, -10.83] |
| Writing | RL | `o3-7b-think-rl-200` | 10,000 | 83.2 | -8.22 [-8.44, -7.99] | 10,000 | -11.12 [-11.32, -10.89] |
| Writing | RL | `o3-7b-think-rl-400` | 10,000 | 83.8 | -8.30 [-8.52, -8.07] | 10,000 | -11.18 [-11.39, -10.96] |
| Writing | RL | `o3-7b-think-rl-600` | 10,000 | 83.8 | -8.37 [-8.58, -8.14] | 10,000 | -11.23 [-11.43, -10.99] |
| Writing | RL | `o3-7b-think-rl-800` | 10,000 | 84.8 | -8.26 [-8.48, -8.02] | 10,000 | -11.33 [-11.54, -11.11] |
| Writing | RL | `o3-7b-think-rl-1000` | 10,000 | 82.9 | -8.47 [-8.68, -8.24] | 10,000 | -11.29 [-11.50, -11.06] |
| Writing | RL | `o3-7b-think-rl-1200` | 10,000 | 84.0 | -8.37 [-8.58, -8.14] | 10,000 | -11.35 [-11.57, -11.13] |
| Writing | RL | `o3-7b-think-rl-final` | 10,000 | 82.9 | -8.73 [-8.95, -8.49] | 10,000 | -11.53 [-11.75, -11.30] |
