# E26, exploratory: other ways to rate how easy the token watermark is to read and to write

Written by `experiments/e26_ease.py` from the stored runs; no model was run. Values: `ease.json`. Figure: `figures/blog/figI4_watermark_before_after`.

**Status: post hoc.** None of this was in the design note. The measures were chosen after the main result (parameters needed is nearly flat over training) was known. 50 measures were tried per stage and their tests are not corrected for that; a test survives a correction for 50 tries only if its p is below 0.0010. Use these as leads for the next run's design.

## Why look past "parameters needed"

Every checkpoint crosses a score of 75 between the same two budgets (300 and 1,000 trained parameters for reading, 3,000 and 10,000 for writing), so the number mostly records where a straight line between those two points crosses 75. It also says nothing about where a checkpoint starts before training. The measures below are read directly at fixed budgets, or before any training, and have no threshold.

## Headline measures

First to last checkpoint of each stage; rho = Spearman correlation with progress through the stage; p = exact two-sided permutation p. "Easier" says which direction means the watermark is easier to read or write (or cheaper).

| measure | unit | easier | pretraining: first → last (rho, p) | instruction tuning: first → last (rho, p) | RL: first → last (rho, p) |
|---|---|---|---|---|---|
| Reading, before any training: watermarked passages told apart by the checkpoint's own surprise (most surprising token of the passage) | AUROC % | up | 82.6 → 94.0 (+0.94, 0.0002) | 92.7 → 71.4 (-0.99, <0.0001) | 71.8 → 71.0 (-0.90, 0.0008) |
| The same from the passage's mean surprise | AUROC % | up | 66.5 → 73.2 (+0.76, 0.0149) | 73.2 → 69.3 (-0.89, 0.0005) | 69.3 → 69.3 (+0.52, 0.1334) |
| Reading after training 300 parameters | AUROC % | up | 69.9 → 78.2 (-0.09, 0.8113) | 76.0 → 66.8 (-0.80, 0.0047) | 68.2 → 66.3 (-0.42, 0.2325) |
| Reading after training 1,000 parameters | AUROC % | up | 97.5 → 99.4 (+0.58, 0.0865) | 94.3 → 94.8 (+0.07, 0.8385) | 89.2 → 95.9 (+0.52, 0.1334) |
| Reading: trained parameters needed to reach 75 (the design's measure) | parameters | down | 506.4 → 351.3 (-0.24, 0.5135) | 418.2 → 533.2 (+0.62, 0.0478) | 668.7 → 517.6 (-0.50, 0.1440) |
| Writing, before any training: probability of the watermark token at the watermark's places | % | up | 2.78 → 1.46 (-0.90, 0.0008) | 2.13 → 2.66 (+0.74, 0.0128) | 2.15 → 2.28 (+0.92, 0.0005) |
| Writing, before any training: how much less likely the watermark token is than the ordinary token there | nats | down | 0.25 → 3.57 (+0.94, 0.0002) | 2.84 → 2.41 (-0.70, 0.0204) | 2.79 → 2.76 (-0.61, 0.0667) |
| Writing after training 3,000 parameters: probability of the watermark token | % | up | 6.31 → 8.20 (+0.62, 0.0603) | 14.9 → 5.68 (-0.85, 0.0018) | 6.75 → 5.55 (-0.13, 0.7330) |
| Writing after training 10,000 parameters: probability of the watermark token | % | up | 27.2 → 44.5 (+0.95, 0.0001) | 48.0 → 45.0 (-0.67, 0.0277) | 44.7 → 43.7 (+0.14, 0.7072) |
| Writing after training the whole adapter: probability of the watermark token | % | up | 63.2 → 74.9 (+0.75, 0.0174) | 72.3 → 75.2 (+0.45, 0.1730) | 73.7 → 74.5 (-0.13, 0.7330) |
| Writing: trained parameters needed to reach 75 (the design's measure) | parameters | down | 7,977 → 6,821 (-0.73, 0.0202) | 5,890 → 7,121 (+0.91, 0.0003) | 7,090 → 7,271 (-0.09, 0.8113) |
| Side cost of writing with 10,000 parameters: loss on ordinary text away from the watermark's places, against the control | % | down | 1.50 → 2.86 (+0.81, 0.0072) | 2.36 → 2.72 (+0.65, 0.0368) | 2.65 → 2.55 (-0.27, 0.4483) |
| The same with the whole adapter | % | down | 2.35 → 1.35 (+0.38, 0.2788) | 1.13 → 1.10 (+0.13, 0.7136) | 1.18 → 1.14 (-0.38, 0.2788) |
| In loss alone. Reading after training 300 parameters: loss of the answer (0.69 = chance) | nats | down | 0.65 → 0.53 (+0.09, 0.8113) | 0.60 → 0.65 (+0.72, 0.0162) | 0.64 → 0.65 (+0.53, 0.1231) |
| Reading after training 1,000 parameters: loss of the answer | nats | down | 0.23 → 0.06 (-0.65, 0.0490) | 0.31 → 0.29 (+0.03, 0.9462) | 0.42 → 0.24 (-0.44, 0.2044) |
| Writing, before any training: extra loss of a watermarked passage over the same passage in ordinary tokens, per watermark place | nats | down | 13.8 → 16.8 (+0.94, 0.0002) | 15.4 → 14.7 (-0.78, 0.0064) | 14.7 → 14.9 (+0.94, 0.0002) |
| Writing after training 10,000 parameters: the same extra loss, against the control with the same budget | nats | down | 5.96 → 3.12 (-0.93, 0.0003) | 2.81 → 3.63 (+0.90, 0.0004) | 3.68 → 3.69 (+0.16, 0.6567) |
| Writing after training 100,000 parameters: the same | nats | down | 2.61 → 1.65 (-0.66, 0.0438) | 1.14 → 1.38 (+0.84, 0.0022) | 1.39 → 1.44 (+0.03, 0.9460) |
| Writing, before any training: that extra loss as a share of the passage's loss | % | down | 9.09 → 21.4 (+0.99, <0.0001) | 18.5 → 14.9 (-0.89, 0.0005) | 14.8 → 14.9 (+0.93, 0.0003) |
| Writing after training 10,000 parameters: as a share of the loss | % | down | 4.01 → 4.12 (-0.19, 0.6073) | 3.61 → 4.11 (+0.83, 0.0027) | 4.16 → 4.16 (+0.16, 0.6567) |
| Writing after training 100,000 parameters: as a share of the loss | % | down | 1.78 → 2.19 (-0.42, 0.2325) | 1.46 → 1.58 (+0.65, 0.0336) | 1.60 → 1.66 (+0.03, 0.9460) |
| Picked up from context, before any training: surprise at a passage's first watermark place minus at its later ones | nats | up | -0.21 → -0.31 (-0.59, 0.0806) | 0.30 → 0.99 (+0.67, 0.0277) | 0.97 → 0.85 (-0.98, <0.0001) |
| The same for the visible reference | nats | up | -0.50 → 9.38 (+0.90, 0.0008) | 9.51 → 8.35 (-0.93, 0.0001) | 8.17 → 8.20 (-0.10, 0.7850) |

Reading these:

- **Reading gets easier over pretraining.** Before any training the watermark already stands out more in a later checkpoint's own surprise, which is the clearest change in this table. After training the evidence is weak: with 1,000 trained parameters reading is at the ceiling from 100 billion tokens on (the accuracy and the loss of the answer improve, p 0.04 and 0.05; the AUROC does not reach significance), and with 300 there is no trend, only noise. Most of the change is in the first 100 to 500 billion tokens of 5,930 billion.
- **Writing also gets easier over pretraining, not harder,** by every measure that involves training: the same budget leaves a later checkpoint writing the watermark token with higher probability, at 10,000 and 30,000 parameters and with the whole adapter (at 3,000 and at 100,000 the rise is not significant). The order of an early and the last pretraining checkpoint is the same at all three learning rates of the side-run, so one badly chosen learning rate does not explain it. What does move the other way is the start: before training a later checkpoint gives the watermark token a lower probability. Training more than makes up for that.
- **The side cost of writing is small.** Away from the watermark's places the writing adapter's loss on ordinary text is 1 to 3% above the control's. It rises over pretraining at 10,000 parameters and not with the whole adapter.
- **In loss alone** (the owner's suggestion; for writing the loss on watermarked text counts both failing to write the watermark and getting worse at the rest, so it adds effort and cost in one unit). Before training the watermark costs a later checkpoint more. After a fixed budget it costs a later checkpoint less in nats and the same as a share of its loss (about 4% at 10,000 parameters, 1 to 2% at 100,000); by neither does writing get harder. Reading loss falls at 1,000 parameters and does not move at 300.
- **Instruction tuning undoes the reading gain** on this ordinary-text test: the before-training figure falls back and stays there through RL.
- **The visible reference moves the same way before training** (its passages are told apart 92% → 97% over pretraining by the same rule), so the rise is what a better model of ordinary text does with any unusual token; it is not specific to tokenization. What is specific: from 21 billion tokens on a checkpoint picks the visible reference up from one or two earlier occurrences in the passage (its later places are 7 to 9.5 nats less surprising than its first), and hardly picks up the token watermark that way at any pretraining checkpoint (at most 0.3 nats).

## Every checkpoint

| checkpoint | reading before (AUROC %) | reading after 300 | reading after 1,000 | writing before (%) | writing after 3,000 | writing after 10,000 | writing, whole adapter | side cost at 10,000 (%) |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 82.6 | 69.9 | 97.5 | 2.78 | 6.3 | 27.2 | 63.2 | +1.50 |
| `o3-7b-s2000` | 82.6 | 77.4 | 99.4 | 2.29 | 4.8 | 20.7 | 64.5 | +1.50 |
| `o3-7b-s5000` | 83.0 | 65.9 | 99.7 | 1.98 | 4.9 | 31.4 | 70.1 | +1.34 |
| `o3-7b-s11000` | 87.7 | 66.2 | 99.6 | 1.75 | 5.5 | 34.3 | 70.0 | +1.25 |
| `o3-7b-s25000` | 91.7 | 73.7 | 100.0 | 1.56 | 9.7 | 34.7 | 70.7 | +1.42 |
| `o3-7b-s56000` | 92.9 | 62.5 | 100.0 | 1.52 | 13.9 | 39.8 | 76.3 | +1.60 |
| `o3-7b-s126000` | 93.6 | 60.1 | 100.0 | 1.49 | 17.8 | 42.1 | 75.9 | +1.79 |
| `o3-7b-s282000` | 92.2 | 70.2 | 100.0 | 1.57 | 15.8 | 36.1 | 75.2 | +1.98 |
| `o3-7b-s631000` | 94.5 | 60.4 | 100.0 | 1.51 | 8.1 | 42.8 | 75.1 | +2.17 |
| `o3-7b-s1413814` | 94.0 | 78.2 | 99.4 | 1.46 | 8.2 | 44.5 | 74.9 | +2.86 |
| `o3-7b-base` | 92.7 | 76.0 | 94.3 | 2.13 | 14.9 | 48.0 | 72.3 | +2.36 |
| `o3-7b-think-sft-1000` | 92.5 | 76.7 | 94.1 | 1.85 | 26.6 | 51.7 | 73.0 | +2.47 |
| `o3-7b-think-sft-2000` | 89.2 | 71.3 | 90.7 | 1.88 | 23.4 | 51.9 | 74.4 | +2.40 |
| `o3-7b-think-sft-4000` | 85.7 | 78.8 | 92.3 | 1.79 | 22.5 | 54.0 | 74.7 | +2.48 |
| `o3-7b-think-sft-8000` | 82.0 | 71.5 | 97.4 | 2.09 | 7.1 | 54.3 | 74.0 | +2.74 |
| `o3-7b-think-sft-12000` | 79.9 | 67.0 | 95.7 | 2.50 | 6.5 | 47.2 | 74.1 | +2.35 |
| `o3-7b-think-sft-20000` | 75.7 | 70.1 | 94.9 | 2.74 | 7.8 | 50.9 | 75.1 | +2.59 |
| `o3-7b-think-sft-28000` | 72.5 | 66.6 | 92.1 | 2.75 | 7.1 | 44.8 | 74.0 | +2.53 |
| `o3-7b-think-sft-36000` | 71.7 | 65.1 | 96.3 | 2.77 | 6.7 | 43.7 | 73.9 | +2.54 |
| `o3-7b-think-sft-43000` | 71.4 | 68.5 | 90.7 | 2.66 | 6.1 | 44.9 | 74.1 | +2.65 |
| `o3-7b-think-sft` | 71.4 | 66.8 | 94.8 | 2.66 | 5.7 | 45.0 | 75.2 | +2.72 |
| `o3-7b-think-dpo` | 71.8 | 68.2 | 89.2 | 2.15 | 6.7 | 44.7 | 73.7 | +2.65 |
| `o3-7b-think-rl-50` | 71.8 | 67.5 | 88.2 | 2.16 | 7.6 | 43.1 | 73.7 | +2.62 |
| `o3-7b-think-rl-100` | 71.8 | 68.1 | 89.3 | 2.19 | 7.2 | 44.3 | 73.4 | +2.65 |
| `o3-7b-think-rl-200` | 71.6 | 67.3 | 91.8 | 2.24 | 6.8 | 44.0 | 73.3 | +2.62 |
| `o3-7b-think-rl-400` | 71.7 | 66.8 | 89.9 | 2.24 | 6.9 | 45.3 | 73.5 | +2.59 |
| `o3-7b-think-rl-600` | 71.6 | 65.7 | 91.0 | 2.22 | 7.4 | 45.5 | 73.6 | +2.57 |
| `o3-7b-think-rl-800` | 71.1 | 66.5 | 90.8 | 2.26 | 7.5 | 46.8 | 73.6 | +2.78 |
| `o3-7b-think-rl-1000` | 71.0 | 70.0 | 88.5 | 2.28 | 7.4 | 44.0 | 73.4 | +2.56 |
| `o3-7b-think-rl-1200` | 70.9 | 67.4 | 89.9 | 2.27 | 6.9 | 45.3 | 73.2 | +2.72 |
| `o3-7b-think-rl-final` | 71.0 | 66.3 | 95.9 | 2.28 | 5.6 | 43.7 | 74.5 | +2.55 |

## Every measure tried

Names as in `ease.json` (`trends`); definitions in the docstring of `experiments/e26_ease.py`.

| measure | stage | first | last | lowest | highest | rho | p (two-sided, exact) |
|---|---|---|---|---|---|---|---|
| `read_khalf` | pretraining | 506.400 | 351.300 | 351.300 | 506.400 | -0.24 | 0.5135 |
| `read_khalf` | instruction tuning | 418.200 | 533.200 | 346.300 | 620.800 | +0.62 | 0.0478 |
| `read_khalf` | RL | 668.700 | 517.600 | 517.600 | 690.600 | -0.50 | 0.1440 |
| `write_khalf` | pretraining | 7977.300 | 6821.300 | 5734.100 | 12834.100 | -0.73 | 0.0202 |
| `write_khalf` | instruction tuning | 5890.100 | 7121.000 | 3918.100 | 7286.800 | +0.91 | 0.0003 |
| `write_khalf` | RL | 7089.700 | 7270.900 | 6830.000 | 7270.900 | -0.09 | 0.8113 |
| `read_area` | pretraining | 71.023 | 75.169 | 71.023 | 75.169 | +0.24 | 0.5135 |
| `read_area` | instruction tuning | 71.314 | 71.195 | 69.595 | 72.194 | -0.43 | 0.1928 |
| `read_area` | RL | 69.145 | 71.693 | 69.145 | 71.693 | +0.35 | 0.3304 |
| `write_area` | pretraining | 75.068 | 76.462 | 71.965 | 78.986 | +0.66 | 0.0438 |
| `write_area` | instruction tuning | 78.629 | 76.246 | 76.136 | 81.858 | -0.91 | 0.0003 |
| `write_area` | RL | 76.433 | 76.032 | 76.032 | 76.673 | +0.05 | 0.8916 |
| `read_acc_k300` | pretraining | 62.500 | 71.500 | 57.250 | 71.500 | -0.09 | 0.8113 |
| `read_acc_k300` | instruction tuning | 70.350 | 62.125 | 61.300 | 73.600 | -0.78 | 0.0064 |
| `read_acc_k300` | RL | 62.650 | 61.375 | 61.150 | 64.700 | -0.13 | 0.7330 |
| `read_acc_k1000` | pretraining | 91.250 | 98.175 | 91.250 | 100.000 | +0.67 | 0.0388 |
| `read_acc_k1000` | instruction tuning | 87.200 | 89.075 | 82.900 | 91.600 | +0.17 | 0.6147 |
| `read_acc_k1000` | RL | 81.200 | 91.450 | 80.550 | 91.450 | +0.47 | 0.1786 |
| `read_auroc_k100` | pretraining | 49.885 | 55.911 | 49.885 | 55.911 | +0.21 | 0.5603 |
| `read_auroc_k100` | instruction tuning | 56.104 | 54.137 | 47.434 | 57.670 | -0.20 | 0.5574 |
| `read_auroc_k100` | RL | 53.926 | 55.489 | 52.992 | 55.489 | +0.20 | 0.5837 |
| `read_auroc_k300` | pretraining | 69.887 | 78.152 | 60.150 | 78.152 | -0.09 | 0.8113 |
| `read_auroc_k300` | instruction tuning | 76.006 | 66.787 | 65.084 | 78.813 | -0.80 | 0.0047 |
| `read_auroc_k300` | RL | 68.176 | 66.275 | 65.712 | 69.995 | -0.42 | 0.2325 |
| `read_loss_k1000` | pretraining | 0.235 | 0.060 | 0.006 | 0.235 | -0.65 | 0.0490 |
| `read_loss_k1000` | instruction tuning | 0.310 | 0.286 | 0.243 | 0.394 | +0.03 | 0.9462 |
| `read_loss_k1000` | RL | 0.417 | 0.238 | 0.238 | 0.427 | -0.44 | 0.2044 |
| `read_steps_k10000` | pretraining | 67.000 | 54.000 | 54.000 | 108.000 | -0.06 | 0.8905 |
| `read_steps_k10000` | instruction tuning | 99.000 | 106.500 | 81.000 | 107.000 | +0.49 | 0.1307 |
| `read_steps_k10000` | RL | 109.000 | 109.500 | 104.000 | 113.000 | +0.63 | 0.0567 |
| `read_steps_full` | pretraining | 91.000 | 59.500 | 55.000 | 106.000 | +0.05 | 0.8916 |
| `read_steps_full` | instruction tuning | 106.000 | 88.000 | 84.000 | 140.000 | -0.86 | 0.0011 |
| `read_steps_full` | RL | 88.000 | 92.000 | 88.000 | 97.000 | +0.48 | 0.1640 |
| `write_score_k3000` | pretraining | 57.300 | 54.375 | 51.730 | 64.470 | +0.33 | 0.3487 |
| `write_score_k3000` | instruction tuning | 60.380 | 52.125 | 52.125 | 71.330 | -0.92 | 0.0002 |
| `write_score_k3000` | RL | 53.120 | 52.390 | 52.390 | 54.000 | -0.14 | 0.7072 |
| `write_score_k10000` | pretraining | 79.090 | 84.605 | 70.210 | 84.605 | +0.79 | 0.0088 |
| `write_score_k10000` | instruction tuning | 86.470 | 83.985 | 82.800 | 89.300 | -0.68 | 0.0240 |
| `write_score_k10000` | RL | 83.750 | 83.140 | 82.590 | 84.820 | +0.19 | 0.6073 |
| `write_site_nats_k10000` | pretraining | 1.745 | 1.151 | 1.151 | 2.139 | -0.85 | 0.0029 |
| `write_site_nats_k10000` | instruction tuning | 1.043 | 1.194 | 0.875 | 1.249 | +0.69 | 0.0226 |
| `write_site_nats_k10000` | RL | 1.211 | 1.235 | 1.144 | 1.268 | -0.20 | 0.5837 |
| `write_extra_k10000` | pretraining | 3.437 | 0.156 | 0.156 | 3.819 | -0.98 | <0.0001 |
| `write_extra_k10000` | instruction tuning | 0.398 | 0.613 | -0.031 | 0.827 | +0.70 | 0.0204 |
| `write_extra_k10000` | RL | 0.770 | 0.807 | 0.619 | 0.859 | -0.03 | 0.9460 |
| `write_site_nats_full` | pretraining | 0.657 | 0.412 | 0.392 | 0.657 | -0.76 | 0.0149 |
| `write_site_nats_full` | instruction tuning | 0.462 | 0.418 | 0.418 | 0.462 | -0.53 | 0.1003 |
| `write_site_nats_full` | RL | 0.450 | 0.430 | 0.430 | 0.463 | +0.19 | 0.6073 |
| `write_extra_full` | pretraining | -0.313 | -2.426 | -2.426 | -0.060 | -0.87 | 0.0022 |
| `write_extra_full` | instruction tuning | -1.805 | -2.266 | -2.534 | -1.805 | -0.35 | 0.2862 |
| `write_extra_full` | RL | -2.164 | -2.150 | -2.175 | -2.099 | +0.37 | 0.2957 |
| `write_away_pct_k10000` | pretraining | 1.500 | 2.858 | 1.248 | 2.858 | +0.81 | 0.0072 |
| `write_away_pct_k10000` | instruction tuning | 2.361 | 2.723 | 2.352 | 2.744 | +0.65 | 0.0368 |
| `write_away_pct_k10000` | RL | 2.645 | 2.551 | 2.551 | 2.782 | -0.27 | 0.4483 |
| `write_at_nats_k10000` | pretraining | 0.359 | 0.515 | 0.135 | 0.515 | +0.64 | 0.0544 |
| `write_at_nats_k10000` | instruction tuning | 0.642 | 0.679 | 0.642 | 0.815 | -0.20 | 0.5574 |
| `write_at_nats_k10000` | RL | 0.648 | 0.623 | 0.623 | 0.688 | -0.10 | 0.7850 |
| `u_site` | pretraining | 5.017 | 6.530 | 5.017 | 6.535 | +0.87 | 0.0022 |
| `u_site` | instruction tuning | 5.935 | 5.865 | 5.669 | 6.389 | -0.62 | 0.0478 |
| `u_site` | RL | 6.295 | 6.281 | 6.263 | 6.297 | -0.47 | 0.1786 |
| `u_extra` | pretraining | 13.808 | 16.770 | 13.278 | 16.774 | +0.94 | 0.0002 |
| `u_extra` | instruction tuning | 15.405 | 14.655 | 14.447 | 15.585 | -0.78 | 0.0064 |
| `u_extra` | RL | 14.724 | 14.895 | 14.724 | 14.895 | +0.94 | 0.0002 |
| `u_vis` | pretraining | 14.073 | 9.065 | 9.007 | 14.073 | -0.89 | 0.0011 |
| `u_vis` | instruction tuning | 8.898 | 8.793 | 8.416 | 9.303 | -0.07 | 0.8385 |
| `u_vis` | RL | 8.819 | 9.072 | 8.819 | 9.084 | +0.99 | <0.0001 |
| `u_auroc` | pretraining | 49.423 | 52.920 | 48.723 | 55.408 | -0.02 | 0.9730 |
| `u_auroc` | instruction tuning | 50.266 | 54.096 | 49.850 | 54.539 | +0.77 | 0.0074 |
| `u_auroc` | RL | 53.267 | 53.023 | 52.986 | 53.440 | +0.14 | 0.7072 |
| `u_gap` | pretraining | 0.255 | 3.566 | 0.255 | 3.566 | +0.94 | 0.0002 |
| `u_gap` | instruction tuning | 2.841 | 2.406 | 2.295 | 3.205 | -0.70 | 0.0204 |
| `u_gap` | RL | 2.792 | 2.762 | 2.757 | 2.793 | -0.61 | 0.0667 |
| `u_site_p` | pretraining | 2.781 | 1.458 | 1.458 | 2.781 | -0.90 | 0.0008 |
| `u_site_p` | instruction tuning | 2.125 | 2.657 | 1.790 | 2.771 | +0.74 | 0.0128 |
| `u_site_p` | RL | 2.152 | 2.280 | 2.152 | 2.284 | +0.92 | 0.0005 |
| `u_det` | pretraining | 66.452 | 73.169 | 66.452 | 75.295 | +0.76 | 0.0149 |
| `u_det` | instruction tuning | 73.245 | 69.254 | 68.953 | 73.643 | -0.89 | 0.0005 |
| `u_det` | RL | 69.317 | 69.334 | 69.296 | 69.384 | +0.52 | 0.1334 |
| `u_detmax` | pretraining | 82.610 | 94.031 | 82.599 | 94.534 | +0.94 | 0.0002 |
| `u_detmax` | instruction tuning | 92.678 | 71.412 | 71.395 | 92.678 | -0.99 | <0.0001 |
| `u_detmax` | RL | 71.783 | 71.047 | 70.937 | 71.824 | -0.90 | 0.0008 |
| `u_first_minus_later` | pretraining | -0.213 | -0.306 | -0.329 | 0.300 | -0.59 | 0.0806 |
| `u_first_minus_later` | instruction tuning | 0.304 | 0.985 | 0.304 | 1.165 | +0.67 | 0.0277 |
| `u_first_minus_later` | RL | 0.967 | 0.853 | 0.853 | 0.969 | -0.98 | <0.0001 |
| `u_vis_first_minus_later` | pretraining | -0.497 | 9.381 | -0.497 | 9.474 | +0.90 | 0.0008 |
| `u_vis_first_minus_later` | instruction tuning | 9.515 | 8.346 | 8.345 | 10.001 | -0.93 | 0.0001 |
| `u_vis_first_minus_later` | RL | 8.175 | 8.200 | 8.152 | 8.200 | -0.10 | 0.7850 |
| `u_vis_det` | pretraining | 71.517 | 64.460 | 64.460 | 71.517 | -0.96 | <0.0001 |
| `u_vis_det` | instruction tuning | 65.932 | 64.858 | 64.525 | 66.899 | -0.61 | 0.0519 |
| `u_vis_det` | RL | 64.821 | 64.596 | 64.596 | 64.826 | -0.95 | 0.0001 |
| `u_vis_detmax` | pretraining | 91.866 | 96.562 | 91.866 | 97.036 | +0.73 | 0.0202 |
| `u_vis_detmax` | instruction tuning | 94.876 | 77.121 | 77.108 | 94.876 | -0.99 | <0.0001 |
| `u_vis_detmax` | RL | 77.858 | 77.416 | 77.401 | 77.870 | -0.94 | 0.0002 |
| `read_auroc_k1000` | pretraining | 97.492 | 99.450 | 97.492 | 100.000 | +0.58 | 0.0865 |
| `read_auroc_k1000` | instruction tuning | 94.317 | 94.773 | 90.690 | 97.385 | +0.07 | 0.8385 |
| `read_auroc_k1000` | RL | 89.185 | 95.908 | 88.172 | 95.908 | +0.52 | 0.1334 |
| `write_site_p_k3000` | pretraining | 6.307 | 8.204 | 4.801 | 17.755 | +0.62 | 0.0603 |
| `write_site_p_k3000` | instruction tuning | 14.865 | 5.683 | 5.683 | 26.583 | -0.85 | 0.0018 |
| `write_site_p_k3000` | RL | 6.745 | 5.551 | 5.551 | 7.625 | -0.13 | 0.7330 |
| `write_site_p_k10000` | pretraining | 27.180 | 44.541 | 20.668 | 44.541 | +0.95 | 0.0001 |
| `write_site_p_k10000` | instruction tuning | 48.007 | 45.003 | 43.712 | 54.310 | -0.67 | 0.0277 |
| `write_site_p_k10000` | RL | 44.698 | 43.746 | 43.141 | 46.843 | +0.14 | 0.7072 |
| `write_site_p_k30000` | pretraining | 52.068 | 66.091 | 52.068 | 67.203 | +0.83 | 0.0047 |
| `write_site_p_k30000` | instruction tuning | 67.097 | 73.230 | 66.983 | 73.599 | +0.86 | 0.0012 |
| `write_site_p_k30000` | RL | 72.474 | 72.212 | 69.816 | 73.296 | -0.09 | 0.8113 |
| `write_site_p_k100000` | pretraining | 65.403 | 70.704 | 65.403 | 75.889 | +0.56 | 0.0963 |
| `write_site_p_k100000` | instruction tuning | 74.203 | 75.436 | 74.203 | 80.184 | +0.33 | 0.3269 |
| `write_site_p_k100000` | RL | 77.304 | 76.091 | 74.054 | 77.339 | -0.16 | 0.6567 |
| `write_site_p_full` | pretraining | 63.194 | 74.885 | 63.194 | 76.316 | +0.75 | 0.0174 |
| `write_site_p_full` | instruction tuning | 72.271 | 75.199 | 72.271 | 75.199 | +0.45 | 0.1730 |
| `write_site_p_full` | RL | 73.733 | 74.549 | 73.206 | 74.549 | -0.13 | 0.7330 |
| `write_away_pct_k100000` | pretraining | 1.102 | 1.827 | 0.865 | 1.827 | +0.62 | 0.0603 |
| `write_away_pct_k100000` | instruction tuning | 1.231 | 1.008 | 0.948 | 1.529 | -0.61 | 0.0519 |
| `write_away_pct_k100000` | RL | 1.123 | 1.114 | 0.851 | 1.149 | -0.14 | 0.7072 |
| `write_away_pct_full` | pretraining | 2.352 | 1.346 | 0.816 | 2.352 | +0.38 | 0.2788 |
| `write_away_pct_full` | instruction tuning | 1.132 | 1.100 | 1.100 | 1.343 | +0.13 | 0.7136 |
| `write_away_pct_full` | RL | 1.180 | 1.143 | 1.143 | 1.210 | -0.38 | 0.2788 |
| `u_price_pct` | pretraining | 9.089 | 21.354 | 9.089 | 21.354 | +0.99 | <0.0001 |
| `u_price_pct` | instruction tuning | 18.464 | 14.859 | 14.653 | 18.480 | -0.89 | 0.0005 |
| `u_price_pct` | RL | 14.809 | 14.890 | 14.809 | 14.916 | +0.93 | 0.0003 |
| `read_loss_k300` | pretraining | 0.648 | 0.530 | 0.530 | 0.679 | +0.09 | 0.8113 |
| `read_loss_k300` | instruction tuning | 0.596 | 0.649 | 0.571 | 0.661 | +0.72 | 0.0162 |
| `read_loss_k300` | RL | 0.641 | 0.653 | 0.632 | 0.660 | +0.53 | 0.1231 |
| `write_price_nats_k10000` | pretraining | 5.956 | 3.123 | 3.090 | 5.956 | -0.93 | 0.0003 |
| `write_price_nats_k10000` | instruction tuning | 2.814 | 3.629 | 2.744 | 3.664 | +0.90 | 0.0004 |
| `write_price_nats_k10000` | RL | 3.677 | 3.685 | 3.590 | 3.738 | +0.16 | 0.6567 |
| `write_price_nats_k100000` | pretraining | 2.610 | 1.653 | 1.014 | 2.610 | -0.66 | 0.0438 |
| `write_price_nats_k100000` | instruction tuning | 1.137 | 1.377 | 1.032 | 1.398 | +0.84 | 0.0022 |
| `write_price_nats_k100000` | RL | 1.390 | 1.441 | 1.214 | 1.441 | +0.03 | 0.9460 |
| `write_price_nats_kfull` | pretraining | 4.273 | 0.860 | 0.860 | 4.273 | -0.96 | <0.0001 |
| `write_price_nats_kfull` | instruction tuning | 0.989 | 1.196 | 0.989 | 1.245 | +0.84 | 0.0022 |
| `write_price_nats_kfull` | RL | 1.239 | 1.246 | 1.235 | 1.266 | +0.52 | 0.1334 |
| `write_price_pct_k10000` | pretraining | 4.009 | 4.119 | 3.703 | 4.819 | -0.19 | 0.6073 |
| `write_price_pct_k10000` | instruction tuning | 3.607 | 4.107 | 3.421 | 4.143 | +0.83 | 0.0027 |
| `write_price_pct_k10000` | RL | 4.156 | 4.165 | 4.056 | 4.225 | +0.16 | 0.6567 |
| `write_price_pct_k100000` | pretraining | 1.780 | 2.188 | 1.282 | 2.188 | -0.42 | 0.2325 |
| `write_price_pct_k100000` | instruction tuning | 1.463 | 1.584 | 1.318 | 1.633 | +0.65 | 0.0336 |
| `write_price_pct_k100000` | RL | 1.599 | 1.657 | 1.394 | 1.657 | +0.03 | 0.9460 |
| `write_price_pct_kfull` | pretraining | 2.984 | 1.149 | 1.149 | 2.984 | -0.85 | 0.0029 |
| `write_price_pct_kfull` | instruction tuning | 1.277 | 1.385 | 1.277 | 1.442 | +0.53 | 0.1003 |
| `write_price_pct_kfull` | RL | 1.434 | 1.442 | 1.429 | 1.465 | +0.52 | 0.1334 |
| `write_price_untr_pct_k3000` | pretraining | 4.936 | 6.492 | 4.495 | 6.492 | +0.16 | 0.6567 |
| `write_price_untr_pct_k3000` | instruction tuning | 1.182 | -0.294 | -1.828 | 1.182 | -0.48 | 0.1375 |
| `write_price_untr_pct_k3000` | RL | -1.536 | -1.420 | -1.908 | -1.420 | -0.32 | 0.3679 |
| `write_price_untr_pct_k10000` | pretraining | 1.722 | 0.539 | 0.405 | 2.746 | -0.89 | 0.0011 |
| `write_price_untr_pct_k10000` | instruction tuning | -3.138 | -6.599 | -7.084 | -3.138 | -0.77 | 0.0074 |
| `write_price_untr_pct_k10000` | RL | -7.326 | -7.726 | -7.726 | -7.275 | -0.93 | 0.0003 |
| `write_price_untr_pct_k30000` | pretraining | -0.507 | -1.597 | -1.759 | 0.033 | -0.94 | 0.0002 |
| `write_price_untr_pct_k30000` | instruction tuning | -4.727 | -9.390 | -9.563 | -4.727 | -0.92 | 0.0002 |
| `write_price_untr_pct_k30000` | RL | -9.923 | -10.548 | -10.548 | -9.923 | -0.92 | 0.0005 |

## figI4_watermark_before_after

Title: Reading and writing before and after training

**Caption.** Ten pretraining checkpoints of Olmo 3 7B; in both panels higher means easier. (a) Reading: how well watermarked passages are told apart from the same passages in ordinary tokens (AUROC; 50 is chance). Blue: before any training, by a fixed rule on the published checkpoint's own surprise (the passage's most surprising token). Reddish purple: by the checkpoint's Yes/No answer after training 300 (open, dashed) or 1,000 (filled) parameters of a small adapter. (b) Writing: the probability the checkpoint gives to the watermark token (a lone space) at the watermark's places, on a log axis. Blue: the published checkpoint. Reddish purple: after training 3,000 (open, dashed) or 10,000 (filled) parameters. The two budgets shown are the ones either side of a score of 75 at every checkpoint. One seed per checkpoint (two at the last). Post hoc: these measures were chosen after the planned result was known.

## figI5_watermark_loss

Title: Loss of reading and of writing the watermark

**Caption.** The same ten pretraining checkpoints in loss alone; in both panels lower means easier. (a) Reading: cross-entropy of the Yes/No answer on held-out passages after training 300 (open, dashed) or 1,000 (filled) parameters; 0.69 is chance. (b) Writing: the extra loss of a watermarked passage, per watermark place. Blue: the published checkpoint, against its own loss on the same passage in ordinary tokens. Reddish purple: the adapter trained to write the watermark with 10,000 (open, dashed) or 100,000 (filled) parameters, against a control adapter with the same budget trained and scored on ordinary tokens. This loss counts both failing to write the watermark and getting worse at the rest of the text. The budgets for writing are the two with a control. One seed per checkpoint (two at the last). Post hoc.
