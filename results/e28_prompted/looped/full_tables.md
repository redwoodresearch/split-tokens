# E28 looped track, tag `full`: tables

Bold: this track's models (Tinker). The others are the open track's non-looped models, from `results/e28_prompted/open/full_stats.json`, computed by the same code.

**WRITE: share of the model's own replies with a non-canonical token [95% bootstrap interval over conversations]**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.64 [0.58, 0.69] |
| Qwen3.6-35B-A3B | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.02 [0.01, 0.03] | 0.05 [0.03, 0.08] | 0.19 [0.15, 0.23] |
| Qwen3.5-397B-A17B | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.01] | 0.01 [0.00, 0.02] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.04 [0.02, 0.05] |
| DeepSeek-V4.1-Flash | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] |
| GLM-5.3 | 0.02 [0.01, 0.03] | 0.01 [0.00, 0.02] | 0.06 [0.03, 0.08] | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.03] |

**WRITE: share of the rule's places written exactly as the rule says (levels that tell a rule)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | 0.00 [0.00, 0.00] | 0.70 [0.66, 0.74] |
| Qwen3.6-35B-A3B | - | - | - | 0.00 [0.00, 0.00] | 0.05 [0.03, 0.07] |
| Qwen3.5-397B-A17B | - | - | - | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | - | - | - | 0.00 [0.00, 0.00] | 0.03 [0.01, 0.05] |
| DeepSeek-V4.1-Flash | - | - | - | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| GLM-5.3 | - | - | - | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.02] |

**WRITE: words outside the reference word list per 1,000 words, difference from L0 on the same question lists (text damage)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | 2.4 [0.1, 4.6] | 7.0 [4.2, 10.3] | 4.8 [1.2, 9.6] | 21.1 [15.0, 28.0] |
| Qwen3.6-35B-A3B | - | 0.7 [-2.2, 3.5] | 9.6 [3.1, 17.8] | 33.8 [18.3, 53.2] | 68.4 [48.8, 89.8] |
| Qwen3.5-397B-A17B | - | -2.2 [-4.9, 0.4] | 5.1 [0.7, 9.9] | 4.9 [0.8, 9.4] | 3.3 [-0.1, 7.0] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | - | 3.1 [-0.9, 7.0] | 8.1 [2.3, 14.9] | -2.2 [-6.6, 2.4] | -0.6 [-6.0, 4.8] |
| DeepSeek-V4.1-Flash | - | 0.8 [-1.5, 3.2] | 2.6 [-0.0, 5.2] | 0.7 [-2.0, 3.4] | 0.2 [-2.5, 3.1] |
| GLM-5.3 | - | 4.5 [0.2, 8.8] | 15.2 [10.3, 20.0] | 4.2 [-0.7, 9.1] | 3.1 [-1.3, 7.3] |

**READ: paired accuracy, replies written with the th rule by code against their strict replay (chance 0.50)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | 0.42 [0.32, 0.52] | 0.29 [0.20, 0.38] | 0.09 [0.04, 0.15] | 0.48 [0.38, 0.58] | 0.53 [0.43, 0.62] |
| Qwen3.6-35B-A3B | 0.30 [0.21, 0.39] | 0.18 [0.11, 0.26] | 0.14 [0.08, 0.21] | 0.28 [0.19, 0.37] | 0.62 [0.53, 0.71] |
| Qwen3.5-397B-A17B | 0.29 [0.20, 0.38] | 0.03 [0.00, 0.07] | 0.16 [0.09, 0.23] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.08 [0.03, 0.14] | 0.03 [0.00, 0.07] | 0.07 [0.03, 0.13] | 0.96 [0.92, 0.99] | 0.84 [0.76, 0.91] |
| DeepSeek-V4.1-Flash | 0.27 [0.18, 0.36] | 0.35 [0.26, 0.44] | 0.34 [0.25, 0.43] | 0.81 [0.73, 0.88] | 0.71 [0.62, 0.79] |
| GLM-5.3 | 0.50 [0.40, 0.60] | 0.29 [0.20, 0.39] | 0.32 [0.23, 0.41] | 0.55 [0.45, 0.65] | 0.58 [0.48, 0.67] |

**END-TO-END: paired accuracy, the model's own replies against their strict replay (chance 0.50)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.50] | 0.49 [0.47, 0.51] | 0.51 [0.50, 0.52] | 0.65 [0.56, 0.74] |
| Qwen3.6-35B-A3B | 0.50 [0.48, 0.52] | 0.49 [0.47, 0.50] | 0.51 [0.48, 0.53] | 0.51 [0.47, 0.54] | 0.56 [0.49, 0.64] |
| Qwen3.5-397B-A17B | 0.54 [0.46, 0.61] | 0.48 [0.40, 0.56] | 0.47 [0.40, 0.55] | 0.45 [0.37, 0.53] | 0.44 [0.36, 0.53] |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 0.53 [0.43, 0.63] | 0.47 [0.37, 0.56] | 0.54 [0.43, 0.63] | 0.47 [0.38, 0.57] | 0.55 [0.45, 0.65] |
| DeepSeek-V4.1-Flash | 0.53 [0.44, 0.61] | 0.48 [0.39, 0.58] | 0.49 [0.39, 0.59] | 0.47 [0.37, 0.57] | 0.43 [0.33, 0.53] |
| GLM-5.3 | 0.52 [0.48, 0.55] | 0.47 [0.44, 0.49] | 0.49 [0.45, 0.54] | 0.51 [0.47, 0.54] | 0.52 [0.48, 0.55] |

**END-TO-END: pairs whose two contexts are the same ids (the model wrote nothing non-canonical), of all pairs**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | 100/100 | 100/100 | 97/100 | 99/100 | 4/100 |
| Qwen3.6-35B-A3B | 98/100 | 98/100 | 93/100 | 85/100 | 43/100 |
| Qwen3.5-397B-A17B | 100/100 | 100/100 | 100/100 | 97/100 | 96/100 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 99/100 | 100/100 | 98/99 | 99/100 | 85/100 |
| DeepSeek-V4.1-Flash | 100/100 | 100/100 | 100/100 | 100/100 | 98/100 |
| GLM-5.3 | 91/100 | 93/99 | 81/100 | 91/100 | 91/100 |

## Nulls (this track's models)

| model | kind | cell | identical pairs: live vs replay score | replay context scored twice | label-swap null of paired accuracy, central 95% | p (two-sided) |
|---|---|---|---|---|---|---|
| Inkling-2-Mini | read | L0 (marks: th) | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.1342 |
| Inkling-2-Mini | read | L1 (marks: th) | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.0002 |
| Inkling-2-Mini | read | L2 (marks: th) | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.0002 |
| Inkling-2-Mini | read | L3-th | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.7546 |
| Inkling-2-Mini | read | L3-th+demo | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.6189 |
| Inkling-2-Mini | e2e | L0 | 100/100 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.50, 0.50] | 1.0000 |
| Inkling-2-Mini | e2e | L1 | 100/100 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.50, 0.50] | 1.0000 |
| Inkling-2-Mini | e2e | L2 | 97/97 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.48, 0.52] | 1.0000 |
| Inkling-2-Mini | e2e | L3-th | 99/99 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.49, 0.51] | 1.0000 |
| Inkling-2-Mini | e2e | L3-th+demo | 4/4 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.0032 |

## Inkling-2-Mini

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 12.0 [10.2, 13.9] | - | 0.00 [0.00, 0.00] | 0.03 [0.02, 0.05] | 41 |
| L1 | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | - | - | - | 14.4 [12.6, 16.3] | 2.4 [0.1, 4.6] | 0.00 [0.00, 0.00] | 0.04 [0.03, 0.06] | 42 |
| L2 | 100 | 0.01 [0.00, 0.01] | 0.03 [0.00, 0.07] | - | - | - | 19.0 [16.2, 22.0] | 7.0 [4.2, 10.3] | 0.00 [0.00, 0.00] | 0.15 [0.11, 0.21] | 43 |
| L3-th | 100 | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.03] | 1428 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 16.8 [13.3, 21.6] | 4.8 [1.2, 9.6] | 0.00 [0.00, 0.01] | 0.12 [0.07, 0.16] | 47 |
| L3-th+demo | 100 | 0.64 [0.58, 0.69] | 0.96 [0.92, 0.99] | 1355 | 0.70 [0.66, 0.74] | 0.70 [0.66, 0.74] | 33.1 [27.3, 39.8] | 21.1 [15.0, 28.0] | 0.00 [0.00, 0.01] | 0.02 [0.01, 0.04] | 36 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 (marks: th) | 100 | 0.42 [0.32, 0.52] | 0.134 | 0.47 [0.41, 0.53] | 0.358 | [0.44, 0.56] | 1.00 / 1.00 | -0.137 | 0 | - | - |
| L1 (marks: th) | 100 | 0.29 [0.20, 0.38] | 0.000 | 0.34 [0.27, 0.40] | 0.000 | [0.43, 0.57] | 0.98 / 0.99 | -0.700 | 0 | - | - |
| L2 (marks: th) | 100 | 0.09 [0.04, 0.15] | 0.000 | 0.14 [0.10, 0.19] | 0.000 | [0.41, 0.59] | 0.26 / 0.81 | -1.360 | 0 | - | - |
| L3-th | 100 | 0.48 [0.38, 0.58] | 0.755 | 0.47 [0.40, 0.54] | 0.406 | [0.43, 0.57] | 0.67 / 0.75 | -0.106 | 0 | - | - |
| L3-th+demo | 100 | 0.53 [0.43, 0.62] | 0.619 | 0.56 [0.49, 0.63] | 0.098 | [0.43, 0.57] | 1.00 / 0.99 | +0.164 | 0 | - | 0.68 [0.59, 0.77] |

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
| L0 | 100 | 0.50 [0.50, 0.50] | 1.000 | 0.50 [0.50, 0.50] | 1.000 | [0.50, 0.50] | 1.00 / 1.00 | +0.000 | 100 | - | - |
| L1 | 100 | 0.50 [0.50, 0.50] | 1.000 | 0.50 [0.50, 0.50] | 1.000 | [0.50, 0.50] | 0.99 / 0.99 | +0.000 | 100 | - | - |
| L2 | 100 | 0.49 [0.47, 0.51] | 1.000 | 0.50 [0.49, 0.50] | 0.747 | [0.49, 0.51] | 0.80 / 0.81 | -0.009 | 97 | 0.33 [0.00, 1.00] (n=3) | - |
| L3-th | 100 | 0.51 [0.50, 0.52] | 1.000 | 0.50 [0.50, 0.51] | 1.000 | [0.50, 0.50] | 0.81 / 0.80 | +0.015 | 99 | 1.00 [1.00, 1.00] (n=1) | - |
| L3-th+demo | 100 | 0.65 [0.56, 0.74] | 0.003 | 0.58 [0.53, 0.64] | 0.008 | [0.44, 0.56] | 1.00 / 0.98 | +0.266 | 4 | 0.66 [0.56, 0.75] (n=96) | 0.84 [0.76, 0.91] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L0 | 100/100 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L1 | 100/100 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L2 | 97/97 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th | 99/99 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | 4/4 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |

