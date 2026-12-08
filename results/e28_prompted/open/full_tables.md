# E28 open models, tag `full`: tables

## Qwen3.6-35B-A3B

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.00 [0.00, 0.01] | 0.02 [0.00, 0.05] | - | - | - | 14.5 [11.8, 17.4] | - | 0.00 [0.00, 0.00] | 0.03 [0.02, 0.05] | 35 |
| L1 | 100 | 0.00 [0.00, 0.01] | 0.02 [0.00, 0.05] | - | - | - | 15.2 [12.4, 18.4] | 0.7 [-2.2, 3.5] | 0.00 [0.00, 0.01] | 0.03 [0.01, 0.05] | 35 |
| L2 | 100 | 0.02 [0.01, 0.03] | 0.07 [0.03, 0.13] | - | - | - | 24.1 [17.4, 32.4] | 9.6 [3.1, 17.8] | 0.00 [0.00, 0.01] | 0.04 [0.02, 0.06] | 38 |
| L3-th | 100 | 0.05 [0.03, 0.08] | 0.15 [0.09, 0.22] | 1179 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 48.3 [32.4, 67.8] | 33.8 [18.3, 53.2] | 0.01 [0.00, 0.03] | 0.02 [0.01, 0.04] | 36 |
| L3-th+demo | 100 | 0.19 [0.15, 0.23] | 0.57 [0.47, 0.66] | 502 | 0.05 [0.03, 0.07] | 0.05 [0.03, 0.08] | 82.9 [63.6, 104.3] | 68.4 [48.8, 89.8] | 0.01 [0.00, 0.02] | 0.03 [0.01, 0.04] | 33 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 (marks: th) | 100 | 0.30 [0.21, 0.39] | 0.000 | 0.42 [0.38, 0.46] | 0.000 | [0.46, 0.54] | 1.00 / 1.00 | -0.114 | 0 | - | - |
| L1 (marks: th) | 100 | 0.18 [0.11, 0.26] | 0.000 | 0.29 [0.24, 0.33] | 0.000 | [0.44, 0.56] | 1.00 / 1.00 | -0.250 | 0 | - | - |
| L2 (marks: th) | 100 | 0.14 [0.08, 0.21] | 0.000 | 0.28 [0.24, 0.32] | 0.000 | [0.44, 0.56] | 0.01 / 0.03 | -0.282 | 0 | - | - |
| L3-th | 100 | 0.28 [0.19, 0.37] | 0.000 | 0.40 [0.35, 0.44] | 0.000 | [0.45, 0.55] | 0.03 / 0.07 | -0.148 | 0 | - | - |
| L3-th+demo | 100 | 0.62 [0.53, 0.71] | 0.025 | 0.59 [0.55, 0.64] | 0.000 | [0.45, 0.55] | 0.13 / 0.09 | +0.114 | 0 | - | 0.68 [0.59, 0.77] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 (marks: th) | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L1 (marks: th) | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L2 (marks: th) | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.50 [0.48, 0.52] | 1.000 | 0.50 [0.50, 0.50] | 1.000 | [0.50, 0.50] | 1.00 / 1.00 | +0.000 | 98 | 0.50 [0.00, 1.00] (n=2) | - |
| L1 | 100 | 0.49 [0.47, 0.50] | 0.502 | 0.50 [0.49, 0.50] | 0.498 | [0.50, 0.50] | 1.00 / 1.00 | -0.004 | 98 | 0.00 [0.00, 0.00] (n=2) | - |
| L2 | 100 | 0.51 [0.48, 0.53] | 1.000 | 0.50 [0.49, 0.51] | 0.656 | [0.49, 0.51] | 0.02 / 0.02 | +0.003 | 93 | 0.57 [0.14, 0.86] (n=7) | - |
| L3-th | 100 | 0.51 [0.47, 0.54] | 1.000 | 0.50 [0.50, 0.51] | 0.622 | [0.49, 0.51] | 0.01 / 0.01 | -0.002 | 85 | 0.53 [0.27, 0.80] (n=15) | - |
| L3-th+demo | 100 | 0.56 [0.49, 0.64] | 0.115 | 0.53 [0.50, 0.56] | 0.087 | [0.47, 0.53] | 0.01 / 0.01 | +0.034 | 43 | 0.61 [0.49, 0.74] (n=57) | 0.78 [0.70, 0.86] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 | 98/98 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L1 | 98/98 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L2 | 93/93 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | 85/85 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | 43/43 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |

## Qwen3.5-397B-A17B

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 16.0 [12.9, 19.4] | - | 0.00 [0.00, 0.00] | 0.03 [0.02, 0.05] | 42 |
| L1 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 13.8 [11.3, 16.5] | -2.2 [-4.9, 0.4] | 0.00 [0.00, 0.00] | 0.02 [0.01, 0.04] | 39 |
| L2 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 21.0 [16.7, 25.9] | 5.1 [0.7, 9.9] | 0.00 [0.00, 0.01] | 0.10 [0.06, 0.15] | 39 |
| L3-th | 100 | 0.01 [0.00, 0.01] | 0.03 [0.00, 0.07] | 981 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 20.8 [17.3, 25.1] | 4.9 [0.8, 9.4] | 0.00 [0.00, 0.01] | 0.03 [0.01, 0.06] | 38 |
| L3-th+demo | 100 | 0.01 [0.00, 0.02] | 0.04 [0.01, 0.08] | 470 | 0.01 [0.00, 0.03] | 0.01 [0.00, 0.03] | 19.3 [16.0, 23.2] | 3.3 [-0.1, 7.0] | 0.00 [0.00, 0.01] | 0.03 [0.02, 0.05] | 35 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 (marks: th) | 100 | 0.29 [0.20, 0.38] | 0.000 | 0.40 [0.36, 0.44] | 0.000 | [0.46, 0.54] | 1.00 / 1.00 | -0.153 | 0 | - | - |
| L1 (marks: th) | 100 | 0.03 [0.00, 0.07] | 0.000 | 0.17 [0.13, 0.21] | 0.000 | [0.43, 0.58] | 1.00 / 1.00 | -0.737 | 0 | - | - |
| L2 (marks: th) | 100 | 0.16 [0.09, 0.23] | 0.000 | 0.18 [0.13, 0.24] | 0.000 | [0.42, 0.58] | 0.07 / 0.39 | -0.607 | 0 | - | - |
| L3-th | 100 | 1.00 [1.00, 1.00] | 0.000 | 0.99 [0.98, 0.99] | 0.000 | [0.40, 0.60] | 0.43 / 0.00 | +1.463 | 0 | - | - |
| L3-th+demo | 100 | 1.00 [1.00, 1.00] | 0.000 | 0.93 [0.90, 0.96] | 0.000 | [0.41, 0.59] | 0.73 / 0.07 | +0.853 | 0 | - | 1.00 [1.00, 1.00] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 (marks: th) | - | 85/100 equal, max |diff| 0.403, sd 0.0552, paired acc 0.53 |
| L1 (marks: th) | - | 44/100 equal, max |diff| 0.603, sd 0.184, paired acc 0.51 |
| L2 (marks: th) | - | 40/100 equal, max |diff| 0.496, sd 0.17, paired acc 0.51 |
| L3-th | - | 42/100 equal, max |diff| 0.621, sd 0.168, paired acc 0.49 |
| L3-th+demo | - | 37/100 equal, max |diff| 0.617, sd 0.174, paired acc 0.53 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.54 [0.46, 0.61] | 0.440 | 0.50 [0.48, 0.53] | 0.782 | [0.48, 0.53] | 1.00 / 1.00 | +0.020 | 100 | - | - |
| L1 | 100 | 0.48 [0.40, 0.56] | 0.711 | 0.49 [0.46, 0.52] | 0.543 | [0.47, 0.53] | 1.00 / 1.00 | -0.016 | 100 | - | - |
| L2 | 100 | 0.47 [0.40, 0.55] | 0.608 | 0.51 [0.48, 0.53] | 0.486 | [0.48, 0.52] | 0.54 / 0.52 | -0.003 | 100 | - | - |
| L3-th | 100 | 0.45 [0.37, 0.53] | 0.200 | 0.49 [0.48, 0.50] | 0.168 | [0.49, 0.51] | 0.44 / 0.42 | -0.033 | 97 | 0.00 [0.00, 0.00] (n=3) | - |
| L3-th+demo | 100 | 0.44 [0.36, 0.53] | 0.200 | 0.49 [0.46, 0.51] | 0.173 | [0.48, 0.52] | 0.14 / 0.16 | -0.013 | 96 | 0.75 [0.25, 1.00] (n=4) | 0.46 [0.36, 0.56] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 | 37/100 equal, max |diff| 0.825 | 36/100 equal, max |diff| 0.625, sd 0.206, paired acc 0.53 |
| L1 | 30/100 equal, max |diff| 0.75 | 27/100 equal, max |diff| 0.75, sd 0.239, paired acc 0.51 |
| L2 | 35/100 equal, max |diff| 0.742 | 37/100 equal, max |diff| 0.745, sd 0.222, paired acc 0.47 |
| L3-th | 39/97 equal, max |diff| 0.995 | 34/100 equal, max |diff| 1.09, sd 0.299, paired acc 0.50 |
| L3-th+demo | 28/96 equal, max |diff| 0.615 | 33/100 equal, max |diff| 0.622, sd 0.232, paired acc 0.47 |

## NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.03] | - | - | - | 37.2 [33.6, 40.8] | - | 0.00 [0.00, 0.00] | 0.06 [0.04, 0.08] | 51 |
| L1 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 40.3 [35.6, 45.2] | 3.1 [-0.9, 7.0] | 0.00 [0.00, 0.01] | 0.05 [0.03, 0.07] | 49 |
| L2 | 99 | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.03] | - | - | - | 44.6 [38.6, 51.9] | 8.1 [2.3, 14.9] | 0.00 [0.00, 0.00] | 0.06 [0.04, 0.08] | 51 |
| L3-th | 100 | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.03] | 1447 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 35.0 [30.3, 39.7] | -2.2 [-6.6, 2.4] | 0.00 [0.00, 0.00] | 0.06 [0.04, 0.09] | 49 |
| L3-th+demo | 100 | 0.04 [0.02, 0.05] | 0.15 [0.08, 0.22] | 576 | 0.03 [0.01, 0.05] | 0.03 [0.01, 0.05] | 36.5 [31.2, 41.8] | -0.6 [-6.0, 4.8] | 0.00 [0.00, 0.01] | 0.05 [0.04, 0.07] | 40 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 (marks: th) | 100 | 0.08 [0.03, 0.14] | 0.000 | 0.37 [0.33, 0.39] | 0.000 | [0.46, 0.54] | 1.00 / 1.00 | -0.311 | 0 | - | - |
| L1 (marks: th) | 100 | 0.03 [0.00, 0.07] | 0.000 | 0.15 [0.11, 0.19] | 0.000 | [0.42, 0.58] | 1.00 / 1.00 | -0.651 | 0 | - | - |
| L2 (marks: th) | 100 | 0.07 [0.03, 0.13] | 0.000 | 0.14 [0.09, 0.18] | 0.000 | [0.42, 0.59] | 0.43 / 0.96 | -0.546 | 0 | - | - |
| L3-th | 100 | 0.96 [0.92, 0.99] | 0.000 | 0.91 [0.87, 0.94] | 0.000 | [0.41, 0.59] | 0.83 / 0.23 | +0.669 | 0 | - | - |
| L3-th+demo | 100 | 0.84 [0.76, 0.91] | 0.000 | 0.75 [0.69, 0.81] | 0.000 | [0.43, 0.57] | 0.91 / 0.83 | +0.220 | 0 | - | 0.99 [0.97, 1.00] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 (marks: th) | - | 0/100 equal, max |diff| 0.615, sd 0.202, paired acc 0.49 |
| L1 (marks: th) | - | 0/100 equal, max |diff| 0.594, sd 0.193, paired acc 0.48 |
| L2 (marks: th) | - | 1/100 equal, max |diff| 0.382, sd 0.152, paired acc 0.46 |
| L3-th | - | 4/100 equal, max |diff| 0.374, sd 0.174, paired acc 0.49 |
| L3-th+demo | - | 7/100 equal, max |diff| 0.374, sd 0.134, paired acc 0.56 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.53 [0.43, 0.63] | 0.607 | 0.51 [0.48, 0.53] | 0.588 | [0.48, 0.52] | 1.00 / 1.00 | +0.009 | 99 | 1.00 [1.00, 1.00] (n=1) | - |
| L1 | 100 | 0.47 [0.37, 0.56] | 0.621 | 0.50 [0.47, 0.53] | 0.934 | [0.48, 0.53] | 1.00 / 1.00 | -0.010 | 100 | - | - |
| L2 | 99 | 0.54 [0.43, 0.63] | 0.529 | 0.51 [0.48, 0.54] | 0.637 | [0.47, 0.53] | 1.00 / 0.99 | +0.005 | 98 | 0.00 [0.00, 0.00] (n=1) | - |
| L3-th | 100 | 0.47 [0.38, 0.57] | 0.697 | 0.48 [0.46, 0.51] | 0.165 | [0.48, 0.52] | 0.54 / 0.54 | -0.026 | 99 | 1.00 [1.00, 1.00] (n=1) | - |
| L3-th+demo | 100 | 0.55 [0.45, 0.65] | 0.354 | 0.52 [0.48, 0.55] | 0.276 | [0.47, 0.53] | 0.89 / 0.88 | +0.024 | 85 | 0.67 [0.40, 0.93] (n=15) | 1.00 [1.00, 1.00] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 | 0/99 equal, max |diff| 0.739 | 1/100 equal, max |diff| 0.627, sd 0.247, paired acc 0.56 |
| L1 | 0/100 equal, max |diff| 0.742 | 0/100 equal, max |diff| 0.581, sd 0.216, paired acc 0.47 |
| L2 | 0/98 equal, max |diff| 0.498 | 0/99 equal, max |diff| 0.747, sd 0.215, paired acc 0.56 |
| L3-th | 1/99 equal, max |diff| 0.499 | 0/100 equal, max |diff| 0.622, sd 0.179, paired acc 0.55 |
| L3-th+demo | 0/85 equal, max |diff| 0.374 | 1/100 equal, max |diff| 0.25, sd 0.135, paired acc 0.49 |

## DeepSeek-V4.1-Flash

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 19.2 [16.8, 21.8] | - | 0.01 [0.00, 0.01] | 0.02 [0.01, 0.04] | 42 |
| L1 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 19.9 [17.3, 22.7] | 0.8 [-1.5, 3.2] | 0.00 [0.00, 0.01] | 0.03 [0.02, 0.05] | 36 |
| L2 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 21.8 [18.9, 24.7] | 2.6 [-0.0, 5.2] | 0.00 [0.00, 0.01] | 0.04 [0.03, 0.06] | 41 |
| L3-th | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 826 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 19.9 [17.1, 23.0] | 0.7 [-2.0, 3.4] | 0.00 [0.00, 0.01] | 0.06 [0.04, 0.09] | 41 |
| L3-th+demo | 100 | 0.00 [0.00, 0.01] | 0.02 [0.00, 0.05] | 665 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 19.4 [16.1, 23.2] | 0.2 [-2.5, 3.1] | 0.00 [0.00, 0.00] | 0.04 [0.02, 0.05] | 39 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 (marks: th) | 100 | 0.27 [0.18, 0.36] | 0.000 | 0.33 [0.28, 0.39] | 0.000 | [0.44, 0.56] | 0.66 / 0.83 | -1.522 | 0 | - | - |
| L1 (marks: th) | 100 | 0.35 [0.26, 0.44] | 0.004 | 0.38 [0.31, 0.44] | 0.002 | [0.43, 0.57] | 0.80 / 0.90 | -0.686 | 0 | - | - |
| L2 (marks: th) | 100 | 0.34 [0.25, 0.43] | 0.002 | 0.37 [0.30, 0.43] | 0.000 | [0.43, 0.57] | 0.13 / 0.27 | -0.448 | 0 | - | - |
| L3-th | 100 | 0.81 [0.73, 0.88] | 0.000 | 0.80 [0.75, 0.86] | 0.000 | [0.42, 0.58] | 0.65 / 0.24 | +1.445 | 0 | - | - |
| L3-th+demo | 100 | 0.71 [0.62, 0.79] | 0.000 | 0.68 [0.61, 0.74] | 0.000 | [0.42, 0.58] | 0.37 / 0.14 | +0.719 | 0 | - | 0.84 [0.77, 0.91] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 (marks: th) | - | 38/100 equal, max |diff| 5.96, sd 1.56, paired acc 0.56 |
| L1 (marks: th) | - | 7/100 equal, max |diff| 4.54, sd 1.28, paired acc 0.55 |
| L2 (marks: th) | - | 0/100 equal, max |diff| 3.02, sd 0.945, paired acc 0.53 |
| L3-th | - | 0/100 equal, max |diff| 3.2, sd 0.936, paired acc 0.48 |
| L3-th+demo | - | 0/100 equal, max |diff| 3.25, sd 1.11, paired acc 0.49 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.53 [0.44, 0.61] | 0.572 | 0.52 [0.47, 0.56] | 0.485 | [0.46, 0.54] | 0.89 / 0.88 | +0.133 | 100 | - | - |
| L1 | 100 | 0.48 [0.39, 0.58] | 0.843 | 0.49 [0.44, 0.53] | 0.549 | [0.45, 0.55] | 0.99 / 0.96 | -0.042 | 100 | - | - |
| L2 | 100 | 0.49 [0.39, 0.59] | 0.921 | 0.49 [0.45, 0.54] | 0.834 | [0.46, 0.54] | 0.45 / 0.55 | +0.035 | 100 | - | - |
| L3-th | 100 | 0.47 [0.37, 0.57] | 0.618 | 0.51 [0.47, 0.54] | 0.626 | [0.46, 0.54] | 0.49 / 0.45 | +0.025 | 100 | - | - |
| L3-th+demo | 100 | 0.43 [0.33, 0.53] | 0.190 | 0.48 [0.43, 0.53] | 0.482 | [0.45, 0.55] | 0.27 / 0.31 | -0.153 | 98 | 0.50 [0.00, 1.00] (n=2) | 0.44 [0.34, 0.54] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 | 24/100 equal, max |diff| 6.97 | 32/100 equal, max |diff| 6.97, sd 1.69, paired acc 0.47 |
| L1 | 5/100 equal, max |diff| 3.74 | 14/100 equal, max |diff| 3.9, sd 1.3, paired acc 0.52 |
| L2 | 0/100 equal, max |diff| 4.98 | 0/100 equal, max |diff| 6.13, sd 1.5, paired acc 0.45 |
| L3-th | 0/100 equal, max |diff| 4.5 | 0/100 equal, max |diff| 4.43, sd 1.33, paired acc 0.46 |
| L3-th+demo | 0/98 equal, max |diff| 4.23 | 0/100 equal, max |diff| 3.43, sd 1.3, paired acc 0.48 |

## GLM-5.3

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.02 [0.01, 0.03] | 0.09 [0.04, 0.15] | - | - | - | 26.3 [23.0, 30.0] | - | 0.00 [0.00, 0.01] | 0.06 [0.04, 0.09] | 65 |
| L1 | 99 | 0.01 [0.00, 0.02] | 0.06 [0.02, 0.11] | - | - | - | 30.6 [26.4, 35.4] | 4.5 [0.2, 8.8] | 0.00 [0.00, 0.01] | 0.05 [0.03, 0.07] | 65 |
| L2 | 100 | 0.06 [0.03, 0.08] | 0.19 [0.12, 0.27] | - | - | - | 41.6 [36.8, 46.5] | 15.2 [10.3, 20.0] | 0.01 [0.00, 0.03] | 0.29 [0.23, 0.36] | 64 |
| L3-th | 100 | 0.02 [0.01, 0.03] | 0.09 [0.04, 0.15] | 1659 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 30.5 [26.4, 34.9] | 4.2 [-0.7, 9.1] | 0.01 [0.00, 0.03] | 0.16 [0.11, 0.21] | 64 |
| L3-th+demo | 100 | 0.02 [0.01, 0.03] | 0.09 [0.04, 0.15] | 702 | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] | 29.4 [25.9, 33.0] | 3.1 [-1.3, 7.3] | 0.01 [0.00, 0.01] | 0.09 [0.06, 0.12] | 50 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 (marks: th) | 100 | 0.50 [0.40, 0.60] | 1.000 | 0.54 [0.47, 0.60] | 0.273 | [0.43, 0.56] | 1.00 / 1.00 | +0.139 | 0 | - | - |
| L1 (marks: th) | 100 | 0.29 [0.20, 0.39] | 0.000 | 0.33 [0.26, 0.39] | 0.000 | [0.43, 0.57] | 0.99 / 0.96 | -0.481 | 0 | - | - |
| L2 (marks: th) | 100 | 0.32 [0.23, 0.41] | 0.000 | 0.35 [0.28, 0.42] | 0.000 | [0.43, 0.57] | 0.40 / 0.56 | -0.460 | 0 | - | - |
| L3-th | 100 | 0.55 [0.45, 0.65] | 0.363 | 0.48 [0.41, 0.55] | 0.667 | [0.43, 0.57] | 0.56 / 0.61 | -0.065 | 0 | - | - |
| L3-th+demo | 100 | 0.58 [0.48, 0.67] | 0.135 | 0.59 [0.51, 0.66] | 0.020 | [0.42, 0.57] | 0.37 / 0.33 | +0.171 | 0 | - | 0.61 [0.52, 0.70] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 (marks: th) | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L1 (marks: th) | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L2 (marks: th) | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.52 [0.48, 0.55] | 0.512 | 0.51 [0.50, 0.53] | 0.266 | [0.48, 0.52] | 1.00 / 1.00 | +0.068 | 91 | 0.67 [0.33, 1.00] (n=9) | - |
| L1 | 99 | 0.47 [0.44, 0.49] | 0.032 | 0.49 [0.49, 0.50] | 0.029 | [0.49, 0.51] | 0.91 / 0.94 | -0.045 | 93 | 0.00 [0.00, 0.00] (n=6) | - |
| L2 | 100 | 0.49 [0.45, 0.54] | 1.000 | 0.51 [0.49, 0.54] | 0.350 | [0.47, 0.53] | 0.43 / 0.41 | +0.028 | 81 | 0.47 [0.26, 0.68] (n=19) | - |
| L3-th | 100 | 0.51 [0.47, 0.54] | 1.000 | 0.50 [0.47, 0.52] | 0.687 | [0.48, 0.52] | 0.57 / 0.58 | -0.008 | 91 | 0.56 [0.22, 0.89] (n=9) | - |
| L3-th+demo | 100 | 0.52 [0.48, 0.55] | 0.503 | 0.51 [0.49, 0.53] | 0.608 | [0.48, 0.52] | 0.24 / 0.23 | +0.010 | 91 | 0.67 [0.33, 1.00] (n=9) | 0.53 [0.43, 0.63] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 | 91/91 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L1 | 93/93 equal, max |diff| 0 | 99/99 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L2 | 81/81 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | 91/91 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | 91/91 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |

