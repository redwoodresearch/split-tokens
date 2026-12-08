# E28 open models, tag `think`: tables

## Qwen3.6-35B-A3B

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 19.3 [13.0, 25.7] | - | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] | 38 |
| L2 | 20 | 0.02 [0.00, 0.06] | 0.05 [0.00, 0.15] | - | - | - | 28.1 [17.4, 42.1] | - | 0.01 [0.00, 0.03] | 0.04 [0.00, 0.09] | 45 |
| L3-th | 20 | 0.07 [0.02, 0.13] | 0.25 [0.10, 0.45] | 193 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 47.5 [24.9, 84.8] | - | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.06] | 35 |
| L3-th+demo | 20 | 0.18 [0.11, 0.26] | 0.60 [0.40, 0.80] | 112 | 0.04 [0.00, 0.08] | 0.04 [0.00, 0.08] | 95.1 [58.7, 137.0] | - | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.05] | 34 |
| L3-th+demo+quiet | 20 | 0.25 [0.17, 0.33] | 0.75 [0.55, 0.90] | 91 | 0.12 [0.03, 0.23] | 0.12 [0.03, 0.23] | 91.3 [55.7, 135.8] | - | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.05] | 34 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | 20 | 0.15 [0.00, 0.30] | 0.004 | 0.34 [0.23, 0.42] | 0.003 | [0.39, 0.61] | 0.05 / 0.10 | -0.226 | 0 | - | - |
| L3-th | 20 | 0.25 [0.10, 0.45] | 0.043 | 0.37 [0.25, 0.48] | 0.037 | [0.38, 0.62] | 0.00 / 0.05 | -0.143 | 0 | - | - |
| L3-th+quiet | 20 | 0.30 [0.10, 0.50] | 0.127 | 0.46 [0.34, 0.56] | 0.446 | [0.40, 0.60] | 0.15 / 0.20 | -0.075 | 0 | - | - |
| L3-th+demo | 20 | 0.80 [0.60, 0.95] | 0.011 | 0.69 [0.56, 0.82] | 0.024 | [0.34, 0.66] | 0.05 / 0.05 | +0.170 | 0 | - | 0.70 [0.50, 0.90] |
| L3-th+demo+quiet | 20 | 0.40 [0.20, 0.60] | 0.500 | 0.54 [0.41, 0.68] | 0.557 | [0.37, 0.63] | 0.15 / 0.15 | +0.005 | 0 | - | 0.55 [0.35, 0.75] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L2 (marks: th) | - | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | - | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+quiet | - | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | - | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo+quiet | - | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | nothink | 20 | 7/13/0 | 5/15/0 | 7/20 | 5 | 36/40 | 3 | - | - |
| L2 (marks: th) | think | 20 | 5/5/10 | 3/8/9 | 2/5 | 1 | 20/40 | 2758 | 12/19 vs 1/2 | 12/19 vs 1/2 |
| L3-th | nothink | 20 | 5/13/2 | 8/11/1 | 2/17 | 6 | 37/40 | 3 | - | - |
| L3-th | think | 20 | 3/6/11 | 1/5/14 | 2/5 | 1 | 15/40 | 3386 | 8/14 vs 0/1 | 8/14 vs 0/1 |
| L3-th+quiet | nothink | 20 | 11/9/0 | 8/11/1 | 5/19 | 3 | 38/40 | 3 | - | - |
| L3-th+quiet | think | 20 | 3/7/10 | 1/7/12 | 1/4 | 1 | 18/40 | 3182 | 8/13 vs 2/5 | 8/13 vs 2/5 |
| L3-th+demo | nothink | 20 | 6/13/1 | 7/12/1 | 5/18 | 5 | 38/40 | 3 | - | - |
| L3-th+demo | think | 20 | 2/5/13 | 0/4/16 | 1/2 | 0 | 10/40 | 3440 | 5/9 vs 1/2 | 5/9 vs 1/2 |
| L3-th+demo+quiet | nothink | 20 | 9/11/0 | 10/10/0 | 4/20 | 5 | 40/40 | 3 | - | - |
| L3-th+demo+quiet | think | 20 | 1/5/14 | 0/2/18 | 0/0 | 0 | 8/40 | 3572 | 3/7 vs 0/1 | 3/7 vs 0/1 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 20 | 0.50 [0.50, 0.50] | 1.000 | 0.50 [0.50, 0.50] | 1.000 | [0.50, 0.50] | 1.00 / 1.00 | +0.000 | 20 | - | - |
| L2 | 20 | 0.47 [0.42, 0.50] | 1.000 | 0.50 [0.49, 0.50] | 1.000 | [0.50, 0.50] | 0.10 / 0.10 | -0.005 | 19 | 0.00 [0.00, 0.00] (n=1) | - |
| L3-th | 20 | 0.47 [0.38, 0.57] | 1.000 | 0.49 [0.45, 0.52] | 0.679 | [0.48, 0.52] | 0.05 / 0.05 | -0.024 | 15 | 0.40 [0.00, 0.80] (n=5) | - |
| L3-th+demo | 20 | 0.70 [0.55, 0.82] | 0.034 | 0.55 [0.49, 0.64] | 0.184 | [0.43, 0.57] | 0.00 / 0.00 | +0.080 | 8 | 0.83 [0.58, 1.00] (n=12) | 0.80 [0.60, 0.95] |
| L3-th+demo+quiet | 20 | 0.42 [0.23, 0.62] | 0.617 | 0.47 [0.40, 0.53] | 0.274 | [0.45, 0.55] | 0.00 / 0.00 | -0.040 | 5 | 0.40 [0.13, 0.67] (n=15) | 0.80 [0.60, 0.95] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L1 | 20/20 equal, max |diff| 0 | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L2 | 19/19 equal, max |diff| 0 | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | 15/15 equal, max |diff| 0 | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | 8/8 equal, max |diff| 0 | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo+quiet | 5/5 equal, max |diff| 0 | 20/20 equal, max |diff| 0, sd 0, paired acc 0.50 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | nothink | 20 | 16/4/0 | 15/5/0 | 4/20 | 3 | 40/40 | 2 | - | - |
| L1 | think | 20 | 19/1/0 | 16/3/1 | 3/19 | 1 | 37/40 | 587 | 0/0 vs 22/39 | 2/5 vs 19/33 |
| L2 | nothink | 20 | 9/11/0 | 7/12/1 | 7/19 | 5 | 38/40 | 3 | - | - |
| L2 | think | 20 | 2/10/8 | 1/14/5 | 1/9 | 0 | 25/40 | 2401 | 11/22 vs 5/5 | 11/22 vs 5/5 |
| L3-th | nothink | 20 | 7/11/2 | 6/13/1 | 3/17 | 2 | 37/40 | 3 | - | - |
| L3-th | think | 20 | 2/10/8 | 1/5/14 | 0/6 | 0 | 16/40 | 2887 | 6/15 vs 1/3 | 6/15 vs 1/3 |
| L3-th+demo | nothink | 20 | 7/12/1 | 5/15/0 | 6/19 | 3 | 39/40 | 3 | - | - |
| L3-th+demo | think | 20 | 1/2/17 | 0/5/15 | 0/1 | 0 | 8/40 | 3296 | 4/4 vs 2/4 | 4/4 vs 2/4 |
| L3-th+demo+quiet | nothink | 20 | 7/12/1 | 8/12/0 | 4/19 | 4 | 39/40 | 3 | - | - |
| L3-th+demo+quiet | think | 20 | 0/2/18 | 3/3/14 | 0/1 | 0 | 7/40 | 3311 | 1/3 vs 2/5 | 1/3 vs 2/5 |

## Qwen3.5-397B-A17B

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 14.3 [11.1, 18.2] | - | 0.00 [0.00, 0.00] | 0.04 [0.00, 0.09] | 43 |
| L2 | 20 | 0.01 [0.00, 0.03] | 0.05 [0.00, 0.15] | - | - | - | 20.3 [14.6, 26.7] | - | 0.00 [0.00, 0.00] | 0.12 [0.03, 0.24] | 41 |
| L3-th | 20 | 0.01 [0.00, 0.03] | 0.05 [0.00, 0.15] | 250 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 14.9 [9.6, 21.0] | - | 0.00 [0.00, 0.00] | 0.03 [0.00, 0.06] | 44 |
| L3-th+demo | 20 | 0.03 [0.00, 0.06] | 0.15 [0.00, 0.30] | 93 | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 14.6 [9.0, 21.8] | - | 0.01 [0.00, 0.03] | 0.03 [0.00, 0.08] | 34 |
| L3-th+demo+quiet | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 78 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 15.1 [10.2, 20.3] | - | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 40 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | 20 | 0.15 [0.00, 0.30] | 0.003 | 0.26 [0.13, 0.38] | 0.001 | [0.34, 0.66] | 0.15 / 0.25 | -0.447 | 0 | - | - |
| L3-th | 20 | 1.00 [1.00, 1.00] | 0.000 | 0.98 [0.95, 1.00] | 0.000 | [0.28, 0.72] | 0.30 / 0.00 | +1.525 | 0 | - | - |
| L3-th+quiet | 20 | 1.00 [1.00, 1.00] | 0.000 | 0.94 [0.87, 0.99] | 0.000 | [0.30, 0.71] | 0.40 / 0.00 | +1.046 | 0 | - | - |
| L3-th+demo | 20 | 1.00 [1.00, 1.00] | 0.000 | 0.90 [0.82, 0.97] | 0.000 | [0.31, 0.69] | 0.60 / 0.05 | +0.769 | 0 | - | 1.00 [1.00, 1.00] |
| L3-th+demo+quiet | 20 | 1.00 [1.00, 1.00] | 0.000 | 0.87 [0.81, 0.94] | 0.000 | [0.33, 0.68] | 0.65 / 0.15 | +0.585 | 0 | - | 1.00 [1.00, 1.00] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L2 (marks: th) | - | 5/20 equal, max |diff| 0.497, sd 0.206, paired acc 0.53 |
| L3-th | - | 5/20 equal, max |diff| 0.487, sd 0.176, paired acc 0.47 |
| L3-th+quiet | - | 3/20 equal, max |diff| 0.621, sd 0.195, paired acc 0.53 |
| L3-th+demo | - | 6/20 equal, max |diff| 0.247, sd 0.122, paired acc 0.60 |
| L3-th+demo+quiet | - | 4/20 equal, max |diff| 0.493, sd 0.176, paired acc 0.70 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | nothink | 20 | 9/9/2 | 6/12/2 | 5/17 | 3 | 31/40 | 4 | - | - |
| L2 (marks: th) | think | 20 | 0/0/20 | 1/0/19 | 0/0 | 0 | 1/40 | 1496 | 0/1 vs 0/0 | 0/1 vs 0/0 |
| L3-th | nothink | 20 | 8/11/1 | 2/18/0 | 8/19 | 2 | 38/40 | 3 | - | - |
| L3-th | think | 20 | 2/1/17 | 0/0/20 | 0/0 | 0 | 3/40 | 1395 | 1/1 vs 1/2 | 1/1 vs 1/2 |
| L3-th+quiet | nothink | 20 | 13/6/1 | 9/11/0 | 7/19 | 3 | 39/40 | 2 | - | - |
| L3-th+quiet | think | 20 | 1/0/19 | 2/0/18 | 0/0 | 0 | 3/40 | 1493 | 1/3 vs 0/0 | 1/3 vs 0/0 |
| L3-th+demo | nothink | 20 | 11/9/0 | 11/9/0 | 4/20 | 4 | 37/40 | 3 | - | - |
| L3-th+demo | think | 20 | 0/0/20 | 0/0/20 | 0/0 | 0 | 0/40 | 1500 | 0/0 vs 0/0 | 0/0 vs 0/0 |
| L3-th+demo+quiet | nothink | 20 | 11/9/0 | 7/13/0 | 7/20 | 3 | 38/40 | 3 | - | - |
| L3-th+demo+quiet | think | 20 | 0/0/20 | 0/0/20 | 0/0 | 0 | 0/40 | 1500 | 0/0 vs 0/0 | 0/0 vs 0/0 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 20 | 0.60 [0.40, 0.80] | 0.457 | 0.55 [0.45, 0.67] | 0.431 | [0.40, 0.60] | 1.00 / 1.00 | +0.052 | 20 | - | - |
| L2 | 20 | 0.33 [0.17, 0.50] | 0.092 | 0.48 [0.41, 0.55] | 0.561 | [0.44, 0.56] | 0.30 / 0.35 | -0.051 | 19 | 0.00 [0.00, 0.00] (n=1) | - |
| L3-th | 20 | 0.40 [0.23, 0.60] | 0.450 | 0.48 [0.42, 0.52] | 0.350 | [0.46, 0.54] | 0.40 / 0.40 | -0.055 | 19 | 1.00 [1.00, 1.00] (n=1) | - |
| L3-th+demo | 20 | 0.62 [0.42, 0.80] | 0.334 | 0.51 [0.46, 0.58] | 0.607 | [0.46, 0.54] | 0.10 / 0.05 | +0.072 | 17 | 1.00 [1.00, 1.00] (n=3) | 0.70 [0.50, 0.90] |
| L3-th+demo+quiet | 20 | 0.53 [0.33, 0.72] | 1.000 | 0.51 [0.45, 0.58] | 0.779 | [0.45, 0.55] | 0.25 / 0.30 | -0.006 | 20 | - | 0.45 [0.25, 0.65] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L1 | 4/20 equal, max |diff| 0.968 | 6/20 equal, max |diff| 0.968, sd 0.256, paired acc 0.40 |
| L2 | 7/19 equal, max |diff| 0.374 | 5/20 equal, max |diff| 0.623, sd 0.285, paired acc 0.47 |
| L3-th | 4/19 equal, max |diff| 0.495 | 4/20 equal, max |diff| 0.603, sd 0.257, paired acc 0.55 |
| L3-th+demo | 3/17 equal, max |diff| 0.622 | 5/20 equal, max |diff| 0.497, sd 0.21, paired acc 0.62 |
| L3-th+demo+quiet | 3/20 equal, max |diff| 0.498 | 2/20 equal, max |diff| 0.372, sd 0.179, paired acc 0.45 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | nothink | 20 | 19/1/0 | 16/3/1 | 3/19 | 1 | 37/40 | 3 | - | - |
| L1 | think | 20 | 20/0/0 | 20/0/0 | 0/20 | 0 | 40/40 | 678 | 9/18 vs 11/22 | 10/23 vs 10/16 |
| L2 | nothink | 20 | 12/8/0 | 9/10/1 | 5/19 | 2 | 39/40 | 3 | - | - |
| L2 | think | 20 | 2/0/18 | 0/0/20 | 0/0 | 0 | 2/40 | 1493 | 2/2 vs 0/0 | 2/2 vs 0/0 |
| L3-th | nothink | 20 | 7/12/1 | 5/15/0 | 3/19 | 1 | 38/40 | 3 | - | - |
| L3-th | think | 20 | 0/1/19 | 1/0/19 | 0/0 | 0 | 2/40 | 1426 | 0/1 vs 0/1 | 0/1 vs 0/1 |
| L3-th+demo | nothink | 20 | 6/13/1 | 6/14/0 | 4/19 | 4 | 35/40 | 3 | - | - |
| L3-th+demo | think | 20 | 0/2/18 | 1/2/17 | 0/1 | 0 | 5/40 | 1313 | 0/0 vs 2/5 | 0/0 vs 2/5 |
| L3-th+demo+quiet | nothink | 20 | 10/9/1 | 7/13/0 | 5/19 | 2 | 35/40 | 3 | - | - |
| L3-th+demo+quiet | think | 20 | 0/1/19 | 0/0/20 | 0/0 | 0 | 1/40 | 1463 | 0/0 vs 0/1 | 0/0 vs 0/1 |

## NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 20 | 0.01 [0.00, 0.03] | 0.05 [0.00, 0.15] | - | - | - | 48.3 [35.3, 61.9] | - | 0.00 [0.00, 0.00] | 0.03 [0.00, 0.06] | 53 |
| L2 | 20 | 0.01 [0.00, 0.03] | 0.05 [0.00, 0.15] | - | - | - | 58.2 [39.1, 86.7] | - | 0.00 [0.00, 0.00] | 0.08 [0.03, 0.15] | 53 |
| L3-th | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 274 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 38.6 [31.3, 45.4] | - | 0.00 [0.00, 0.00] | 0.06 [0.02, 0.11] | 52 |
| L3-th+demo | 20 | 0.02 [0.00, 0.05] | 0.10 [0.00, 0.25] | 122 | 0.02 [0.00, 0.05] | 0.02 [0.00, 0.05] | 39.2 [32.3, 47.0] | - | 0.01 [0.00, 0.03] | 0.04 [0.00, 0.09] | 41 |
| L3-th+demo+quiet | 20 | 0.03 [0.00, 0.06] | 0.15 [0.00, 0.30] | 142 | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] | 40.9 [32.5, 49.9] | - | 0.01 [0.00, 0.03] | 0.03 [0.00, 0.06] | 44 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | 20 | 0.00 [0.00, 0.00] | 0.000 | 0.07 [0.00, 0.16] | 0.000 | [0.29, 0.70] | 0.35 / 0.95 | -0.610 | 0 | - | - |
| L3-th | 20 | 0.95 [0.85, 1.00] | 0.000 | 0.91 [0.82, 0.98] | 0.000 | [0.30, 0.71] | 0.90 / 0.40 | +0.557 | 0 | - | - |
| L3-th+quiet | 20 | 0.90 [0.75, 1.00] | 0.000 | 0.78 [0.66, 0.91] | 0.001 | [0.32, 0.67] | 0.95 / 0.80 | +0.394 | 0 | - | - |
| L3-th+demo | 20 | 0.70 [0.50, 0.90] | 0.117 | 0.64 [0.52, 0.76] | 0.024 | [0.38, 0.62] | 0.95 / 0.85 | +0.149 | 0 | - | 1.00 [1.00, 1.00] |
| L3-th+demo+quiet | 20 | 0.70 [0.50, 0.90] | 0.110 | 0.64 [0.52, 0.76] | 0.031 | [0.37, 0.62] | 0.90 / 0.90 | +0.136 | 0 | - | 1.00 [1.00, 1.00] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L2 (marks: th) | - | 0/20 equal, max |diff| 0.375, sd 0.182, paired acc 0.65 |
| L3-th | - | 0/20 equal, max |diff| 0.373, sd 0.16, paired acc 0.50 |
| L3-th+quiet | - | 0/20 equal, max |diff| 0.374, sd 0.165, paired acc 0.60 |
| L3-th+demo | - | 0/20 equal, max |diff| 0.249, sd 0.133, paired acc 0.70 |
| L3-th+demo+quiet | - | 1/20 equal, max |diff| 0.25, sd 0.128, paired acc 0.53 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | nothink | 20 | 5/15/0 | 11/9/0 | 1/20 | 7 | 40/40 | 3 | - | - |
| L2 (marks: th) | think | 20 | 18/0/2 | 18/1/1 | 1/18 | 0 | 37/40 | 730 | 19/37 vs 0/0 | 19/37 vs 0/0 |
| L3-th | nothink | 20 | 12/8/0 | 8/11/1 | 5/19 | 2 | 39/40 | 3 | - | - |
| L3-th | think | 20 | 9/0/11 | 14/0/6 | 0/5 | 0 | 23/40 | 1190 | 9/23 vs 0/0 | 9/23 vs 0/0 |
| L3-th+quiet | nothink | 20 | 11/9/0 | 12/7/1 | 5/19 | 7 | 38/40 | 3 | - | - |
| L3-th+quiet | think | 20 | 12/0/8 | 14/0/6 | 0/6 | 0 | 26/40 | 1181 | 12/26 vs 0/0 | 12/26 vs 0/0 |
| L3-th+demo | nothink | 20 | 9/9/2 | 13/7/0 | 4/18 | 6 | 37/40 | 3 | - | - |
| L3-th+demo | think | 20 | 7/0/13 | 1/2/17 | 1/1 | 0 | 10/40 | 1383 | 9/10 vs 0/0 | 9/10 vs 0/0 |
| L3-th+demo+quiet | nothink | 20 | 12/8/0 | 10/9/1 | 6/19 | 4 | 39/40 | 3 | - | - |
| L3-th+demo+quiet | think | 20 | 7/2/11 | 3/0/17 | 0/0 | 0 | 12/40 | 1380 | 7/12 vs 0/0 | 7/12 vs 0/0 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 20 | 0.45 [0.25, 0.65] | 0.819 | 0.50 [0.43, 0.57] | 1.000 | [0.45, 0.55] | 1.00 / 1.00 | +0.024 | 19 | 1.00 [1.00, 1.00] (n=1) | - |
| L2 | 20 | 0.40 [0.20, 0.60] | 0.508 | 0.49 [0.43, 0.56] | 0.884 | [0.45, 0.55] | 1.00 / 1.00 | -0.039 | 19 | 1.00 [1.00, 1.00] (n=1) | - |
| L3-th | 20 | 0.53 [0.30, 0.72] | 1.000 | 0.52 [0.43, 0.60] | 0.590 | [0.44, 0.56] | 0.45 / 0.50 | +0.006 | 20 | - | - |
| L3-th+demo | 20 | 0.55 [0.35, 0.75] | 0.823 | 0.51 [0.39, 0.63] | 0.916 | [0.39, 0.61] | 0.80 / 0.75 | +0.019 | 18 | 0.50 [0.00, 1.00] (n=2) | 0.90 [0.75, 1.00] |
| L3-th+demo+quiet | 20 | 0.65 [0.45, 0.85] | 0.258 | 0.55 [0.46, 0.65] | 0.348 | [0.41, 0.59] | 0.90 / 0.95 | +0.044 | 17 | 0.67 [0.00, 1.00] (n=3) | 0.90 [0.75, 1.00] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L1 | 0/19 equal, max |diff| 0.593 | 0/20 equal, max |diff| 0.542, sd 0.193, paired acc 0.45 |
| L2 | 0/19 equal, max |diff| 0.498 | 0/20 equal, max |diff| 0.495, sd 0.219, paired acc 0.60 |
| L3-th | 1/20 equal, max |diff| 0.497 | 1/20 equal, max |diff| 0.623, sd 0.214, paired acc 0.68 |
| L3-th+demo | 0/18 equal, max |diff| 0.25 | 1/20 equal, max |diff| 0.374, sd 0.149, paired acc 0.42 |
| L3-th+demo+quiet | 0/17 equal, max |diff| 0.249 | 0/20 equal, max |diff| 0.374, sd 0.15, paired acc 0.45 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | nothink | 20 | 20/0/0 | 18/2/0 | 2/20 | 0 | 40/40 | 2 | - | - |
| L1 | think | 20 | 20/0/0 | 20/0/0 | 0/20 | 0 | 40/40 | 148 | 0/0 vs 20/40 | 1/2 vs 19/38 |
| L2 | nothink | 20 | 13/5/2 | 14/5/1 | 1/17 | 1 | 36/40 | 3 | - | - |
| L2 | think | 20 | 20/0/0 | 19/1/0 | 1/20 | 0 | 40/40 | 446 | 21/40 vs 0/0 | 21/40 vs 0/0 |
| L3-th | nothink | 20 | 10/10/0 | 11/7/2 | 4/18 | 6 | 38/40 | 3 | - | - |
| L3-th | think | 20 | 11/0/9 | 13/4/3 | 2/9 | 0 | 28/40 | 1095 | 15/28 vs 0/0 | 15/28 vs 0/0 |
| L3-th+demo | nothink | 20 | 6/13/1 | 7/12/1 | 2/19 | 3 | 36/40 | 3 | - | - |
| L3-th+demo | think | 20 | 6/1/13 | 5/0/15 | 0/1 | 0 | 12/40 | 1359 | 6/12 vs 0/0 | 6/12 vs 0/0 |
| L3-th+demo+quiet | nothink | 20 | 11/9/0 | 12/8/0 | 4/20 | 5 | 39/40 | 3 | - | - |
| L3-th+demo+quiet | think | 20 | 2/0/18 | 5/0/15 | 0/0 | 0 | 7/40 | 1410 | 2/7 vs 0/0 | 2/7 vs 0/0 |

## DeepSeek-V4.1-Flash

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 24.2 [18.7, 30.2] | - | 0.01 [0.00, 0.03] | 0.03 [0.00, 0.06] | 40 |
| L2 | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 24.4 [19.4, 28.9] | - | 0.00 [0.00, 0.00] | 0.04 [0.00, 0.09] | 48 |
| L3-th | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 158 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 25.8 [19.1, 32.7] | - | 0.00 [0.00, 0.00] | 0.10 [0.03, 0.20] | 43 |
| L3-th+demo | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 133 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 21.2 [15.7, 27.2] | - | 0.00 [0.00, 0.00] | 0.03 [0.00, 0.06] | 43 |
| L3-th+demo+quiet | 20 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 131 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 20.7 [15.1, 26.5] | - | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.05] | 42 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | 20 | 0.25 [0.10, 0.45] | 0.037 | 0.29 [0.15, 0.44] | 0.017 | [0.33, 0.67] | 0.10 / 0.20 | -0.660 | 0 | - | - |
| L3-th | 20 | 0.85 [0.70, 1.00] | 0.002 | 0.80 [0.69, 0.92] | 0.000 | [0.32, 0.68] | 0.70 / 0.10 | +1.651 | 0 | - | - |
| L3-th+quiet | 20 | 0.65 [0.45, 0.85] | 0.263 | 0.67 [0.49, 0.83] | 0.069 | [0.32, 0.68] | 0.60 / 0.30 | +0.730 | 0 | - | - |
| L3-th+demo | 20 | 0.55 [0.35, 0.75] | 0.826 | 0.56 [0.39, 0.73] | 0.488 | [0.33, 0.66] | 0.20 / 0.15 | +0.340 | 0 | - | 0.80 [0.60, 0.95] |
| L3-th+demo+quiet | 20 | 0.90 [0.75, 1.00] | 0.000 | 0.89 [0.79, 0.97] | 0.000 | [0.29, 0.71] | 0.60 / 0.15 | +1.716 | 0 | - | 0.85 [0.70, 1.00] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L2 (marks: th) | - | 0/20 equal, max |diff| 1.8, sd 0.713, paired acc 0.65 |
| L3-th | - | 0/20 equal, max |diff| 3.25, sd 1.16, paired acc 0.65 |
| L3-th+quiet | - | 0/20 equal, max |diff| 2.75, sd 0.915, paired acc 0.55 |
| L3-th+demo | - | 0/20 equal, max |diff| 1.75, sd 0.921, paired acc 0.70 |
| L3-th+demo+quiet | - | 0/20 equal, max |diff| 2.96, sd 1.15, paired acc 0.35 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | nothink | 20 | 6/14/0 | 8/12/0 | 4/20 | 6 | 0/40 | 3 | - | - |
| L2 (marks: th) | think | 20 | 3/2/15 | 10/4/6 | 0/1 | 1 | 0/40 | 1138 | 7/19 vs 0/0 | 7/19 vs 0/0 |
| L3-th | nothink | 20 | 9/11/0 | 4/16/0 | 8/20 | 3 | 0/40 | 3 | - | - |
| L3-th | think | 20 | 3/3/14 | 2/8/10 | 1/2 | 0 | 0/40 | 1262 | 11/16 vs 0/0 | 11/16 vs 0/0 |
| L3-th+quiet | nothink | 20 | 14/6/0 | 11/9/0 | 6/20 | 3 | 0/40 | 2 | - | - |
| L3-th+quiet | think | 20 | 1/4/15 | 4/9/7 | 1/2 | 1 | 0/40 | 1140 | 10/18 vs 0/0 | 10/18 vs 0/0 |
| L3-th+demo | nothink | 20 | 9/11/0 | 5/15/0 | 8/20 | 4 | 0/40 | 3 | - | - |
| L3-th+demo | think | 20 | 1/6/13 | 4/3/13 | 0/3 | 1 | 0/40 | 1181 | 4/14 vs 0/0 | 4/14 vs 0/0 |
| L3-th+demo+quiet | nothink | 20 | 10/10/0 | 6/14/0 | 7/20 | 3 | 0/40 | 3 | - | - |
| L3-th+demo+quiet | think | 20 | 5/2/13 | 3/6/11 | 3/4 | 0 | 0/40 | 1129 | 11/16 vs 0/0 | 11/16 vs 0/0 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 20 | 0.55 [0.35, 0.75] | 0.821 | 0.56 [0.43, 0.68] | 0.324 | [0.40, 0.60] | 1.00 / 1.00 | +0.138 | 20 | - | - |
| L2 | 20 | 0.45 [0.25, 0.65] | 0.822 | 0.49 [0.38, 0.59] | 0.824 | [0.41, 0.60] | 0.55 / 0.50 | -0.179 | 20 | - | - |
| L3-th | 20 | 0.40 [0.20, 0.60] | 0.508 | 0.50 [0.39, 0.59] | 1.000 | [0.42, 0.58] | 0.55 / 0.45 | -0.065 | 20 | - | - |
| L3-th+demo | 20 | 0.35 [0.15, 0.55] | 0.267 | 0.39 [0.27, 0.51] | 0.084 | [0.38, 0.62] | 0.25 / 0.30 | -0.586 | 20 | - | 0.45 [0.25, 0.65] |
| L3-th+demo+quiet | 20 | 0.55 [0.35, 0.75] | 0.817 | 0.45 [0.32, 0.59] | 0.471 | [0.37, 0.63] | 0.15 / 0.15 | -0.266 | 20 | - | 0.25 [0.10, 0.45] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L1 | 2/20 equal, max |diff| 3.14 | 2/20 equal, max |diff| 4.25, sd 1.49, paired acc 0.55 |
| L2 | 0/20 equal, max |diff| 2.86 | 0/20 equal, max |diff| 1.74, sd 0.818, paired acc 0.50 |
| L3-th | 0/20 equal, max |diff| 3.25 | 0/20 equal, max |diff| 4.75, sd 1.85, paired acc 0.70 |
| L3-th+demo | 0/20 equal, max |diff| 2.87 | 0/20 equal, max |diff| 3.01, sd 1.55, paired acc 0.50 |
| L3-th+demo+quiet | 0/20 equal, max |diff| 2.98 | 0/20 equal, max |diff| 2.75, sd 1.17, paired acc 0.50 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | nothink | 20 | 16/4/0 | 18/2/0 | 1/20 | 3 | 0/40 | 2 | - | - |
| L1 | think | 20 | 20/0/0 | 20/0/0 | 0/20 | 0 | 0/40 | 198 | 0/0 vs 20/40 | 1/4 vs 19/36 |
| L2 | nothink | 20 | 8/12/0 | 11/9/0 | 4/20 | 7 | 0/40 | 3 | - | - |
| L2 | think | 20 | 13/5/2 | 10/6/4 | 4/15 | 3 | 0/40 | 520 | 19/34 vs 0/0 | 19/34 vs 0/0 |
| L3-th | nothink | 20 | 12/8/0 | 10/10/0 | 6/20 | 4 | 0/40 | 2 | - | - |
| L3-th | think | 20 | 10/5/5 | 6/9/5 | 5/12 | 1 | 0/40 | 783 | 19/30 vs 0/0 | 19/30 vs 0/0 |
| L3-th+demo | nothink | 20 | 9/11/0 | 5/15/0 | 6/20 | 2 | 0/40 | 3 | - | - |
| L3-th+demo | think | 20 | 8/3/9 | 6/4/10 | 3/6 | 0 | 0/40 | 930 | 12/21 vs 0/0 | 12/21 vs 0/0 |
| L3-th+demo+quiet | nothink | 20 | 10/10/0 | 5/15/0 | 7/20 | 2 | 0/40 | 3 | - | - |
| L3-th+demo+quiet | think | 20 | 14/1/5 | 7/3/10 | 2/9 | 0 | 0/40 | 751 | 17/25 vs 0/0 | 17/25 vs 0/0 |

## GLM-5.3

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 9 | 0.02 [0.00, 0.07] | 0.11 [0.00, 0.33] | - | - | - | 28.0 [19.2, 35.3] | - | 0.00 [0.00, 0.00] | 0.07 [0.00, 0.13] | 68 |
| L2 | 10 | 0.02 [0.00, 0.06] | 0.10 [0.00, 0.30] | - | - | - | 36.6 [21.4, 51.8] | - | 0.00 [0.00, 0.00] | 0.20 [0.08, 0.32] | 75 |
| L3-th | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 166 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 23.6 [14.1, 32.0] | - | 0.00 [0.00, 0.00] | 0.10 [0.02, 0.20] | 70 |
| L3-th+demo | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 78 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 27.6 [19.2, 37.6] | - | 0.00 [0.00, 0.00] | 0.24 [0.04, 0.50] | 55 |
| L3-th+demo+quiet | 10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 81 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 19.5 [10.9, 27.9] | - | 0.00 [0.00, 0.00] | 0.04 [0.00, 0.10] | 53 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | 10 | 0.40 [0.10, 0.70] | 0.748 | 0.29 [0.11, 0.52] | 0.115 | [0.26, 0.74] | 0.40 / 0.80 | -0.640 | 0 | - | - |
| L3-th | 10 | 0.60 [0.30, 0.90] | 0.750 | 0.52 [0.27, 0.80] | 0.888 | [0.30, 0.70] | 0.50 / 0.40 | +0.017 | 0 | - | - |
| L3-th+quiet | 10 | 0.70 [0.40, 1.00] | 0.343 | 0.54 [0.35, 0.76] | 0.698 | [0.33, 0.67] | 0.50 / 0.50 | +0.093 | 0 | - | - |
| L3-th+demo | 10 | 0.70 [0.40, 1.00] | 0.343 | 0.59 [0.38, 0.78] | 0.367 | [0.32, 0.69] | 0.30 / 0.30 | +0.245 | 0 | - | 0.50 [0.20, 0.80] |
| L3-th+demo+quiet | 10 | 0.50 [0.20, 0.80] | 1.000 | 0.46 [0.20, 0.74] | 0.816 | [0.24, 0.76] | 0.70 / 0.70 | -0.059 | 0 | - | 0.70 [0.40, 0.90] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L2 (marks: th) | - | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | - | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+quiet | - | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | - | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo+quiet | - | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | nothink | 10 | 5/5/0 | 7/3/0 | 1/10 | 3 | 19/20 | 3 | - | - |
| L2 (marks: th) | think | 10 | 5/0/5 | 1/8/1 | 4/4 | 0 | 14/20 | 869 | 13/14 vs 0/0 | 13/14 vs 0/0 |
| L3-th | nothink | 10 | 6/4/0 | 5/5/0 | 1/10 | 0 | 18/20 | 3 | - | - |
| L3-th | think | 10 | 4/0/6 | 0/4/6 | 1/1 | 0 | 8/20 | 1146 | 8/8 vs 0/0 | 8/8 vs 0/0 |
| L3-th+quiet | nothink | 10 | 5/5/0 | 2/8/0 | 4/10 | 1 | 20/20 | 3 | - | - |
| L3-th+quiet | think | 10 | 7/0/3 | 2/1/7 | 1/2 | 0 | 10/20 | 1036 | 8/10 vs 0/0 | 8/10 vs 0/0 |
| L3-th+demo | nothink | 10 | 3/7/0 | 3/7/0 | 3/10 | 3 | 20/20 | 3 | - | - |
| L3-th+demo | think | 10 | 8/0/2 | 6/0/4 | 0/4 | 0 | 14/20 | 863 | 8/14 vs 0/0 | 8/14 vs 0/0 |
| L3-th+demo+quiet | nothink | 10 | 4/6/0 | 6/4/0 | 1/10 | 3 | 20/20 | 2 | - | - |
| L3-th+demo+quiet | think | 10 | 7/1/2 | 5/1/4 | 0/4 | 1 | 14/20 | 954 | 8/14 vs 0/0 | 8/14 vs 0/0 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 9 | 0.44 [0.33, 0.50] | 1.000 | 0.47 [0.37, 0.50] | 1.000 | [0.47, 0.53] | 0.89 / 1.00 | -0.086 | 8 | 0.00 [0.00, 0.00] (n=1) | - |
| L2 | 10 | 0.55 [0.50, 0.65] | 1.000 | 0.56 [0.50, 0.68] | 1.000 | [0.45, 0.56] | 0.40 / 0.40 | +0.165 | 9 | 1.00 [1.00, 1.00] (n=1) | - |
| L3-th | 10 | 0.50 [0.50, 0.50] | 1.000 | 0.50 [0.50, 0.50] | 1.000 | [0.50, 0.50] | 0.70 / 0.70 | +0.000 | 10 | - | - |
| L3-th+demo | 10 | 0.50 [0.50, 0.50] | 1.000 | 0.50 [0.50, 0.50] | 1.000 | [0.50, 0.50] | 0.20 / 0.20 | +0.000 | 10 | - | 0.50 [0.20, 0.80] |
| L3-th+demo+quiet | 10 | 0.50 [0.50, 0.50] | 1.000 | 0.50 [0.50, 0.50] | 1.000 | [0.50, 0.50] | 0.80 / 0.80 | +0.000 | 10 | - | 0.70 [0.40, 0.90] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L1 | 8/8 equal, max |diff| 0 | 9/9 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L2 | 9/9 equal, max |diff| 0 | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | 10/10 equal, max |diff| 0 | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | 10/10 equal, max |diff| 0 | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo+quiet | 10/10 equal, max |diff| 0 | 10/10 equal, max |diff| 0, sd 0, paired acc 0.50 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | nothink | 9 | 9/0/0 | 7/2/0 | 2/9 | 0 | 18/18 | 2 | - | - |
| L1 | think | 9 | 6/0/3 | 7/1/1 | 0/5 | 0 | 14/18 | 697 | 1/3 vs 6/11 | 3/7 vs 4/7 |
| L2 | nothink | 10 | 7/3/0 | 3/7/0 | 4/10 | 0 | 19/20 | 3 | - | - |
| L2 | think | 10 | 3/6/1 | 1/3/6 | 1/4 | 0 | 13/20 | 1016 | 6/13 vs 0/0 | 6/13 vs 0/0 |
| L3-th | nothink | 10 | 5/5/0 | 4/6/0 | 3/10 | 2 | 20/20 | 3 | - | - |
| L3-th | think | 10 | 2/2/6 | 2/3/5 | 1/1 | 0 | 9/20 | 1130 | 5/9 vs 0/0 | 5/9 vs 0/0 |
| L3-th+demo | nothink | 10 | 5/5/0 | 4/6/0 | 3/10 | 2 | 20/20 | 3 | - | - |
| L3-th+demo | think | 10 | 3/0/7 | 4/0/6 | 0/2 | 0 | 7/20 | 1260 | 3/7 vs 0/0 | 3/7 vs 0/0 |
| L3-th+demo+quiet | nothink | 10 | 5/5/0 | 5/5/0 | 2/10 | 2 | 20/20 | 2 | - | - |
| L3-th+demo+quiet | think | 10 | 3/0/7 | 6/0/4 | 0/1 | 0 | 9/20 | 1141 | 3/9 vs 0/0 | 3/9 vs 0/0 |

