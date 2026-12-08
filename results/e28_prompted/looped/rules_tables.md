# E28 looped track, tag `rules`: tables

Bold: this track's models (Tinker). The others are the open track's non-looped models, from `results/e28_prompted/open/rules_stats.json`, computed by the same code.

**WRITE: share of the model's own replies with a non-canonical token [95% bootstrap interval over conversations]**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | - | - |

**WRITE: share of the rule's places written exactly as the rule says (levels that tell a rule)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | - | - |

**WRITE: words outside the reference word list per 1,000 words, difference from L0 on the same question lists (text damage)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | - | - |

**READ: paired accuracy, replies written with the th rule by code against their strict replay (chance 0.50)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | - | - |

**END-TO-END: paired accuracy, the model's own replies against their strict replay (chance 0.50)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | - | - |

**END-TO-END: pairs whose two contexts are the same ids (the model wrote nothing non-canonical), of all pairs**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | - | - |

## Nulls (this track's models)

| model | kind | cell | identical pairs: live vs replay score | replay context scored twice | label-swap null of paired accuracy, central 95% | p (two-sided) |
|---|---|---|---|---|---|---|
| Inkling-2-Mini | read | L3-cap | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.0022 |
| Inkling-2-Mini | read | L3-cap+demo | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.0384 |
| Inkling-2-Mini | read | L3-first | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.0014 |
| Inkling-2-Mini | read | L3-first+demo | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.0860 |
| Inkling-2-Mini | read | L3-third_sp | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.4763 |
| Inkling-2-Mini | read | L3-third_sp+demo | no identical pair | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.9196 |
| Inkling-2-Mini | e2e | L3-cap+demo | 57/57 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.43, 0.56] | 1.0000 |
| Inkling-2-Mini | e2e | L3-first+demo | 52/52 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.43, 0.57] | 0.6803 |
| Inkling-2-Mini | e2e | L3-third_sp+demo | 100/100 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.50, 0.50] | 1.0000 |

## Inkling-2-Mini

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-cap+demo | 100 | 0.12 [0.09, 0.15] | 0.43 [0.34, 0.53] | 874 | 0.05 [0.03, 0.07] | 0.05 [0.03, 0.07] | 29.3 [25.1, 33.7] | - | 0.01 [0.00, 0.02] | 0.03 [0.02, 0.05] | 38 |
| L3-first+demo | 100 | 0.14 [0.11, 0.17] | 0.48 [0.38, 0.58] | 226 | 0.25 [0.19, 0.32] | 0.29 [0.22, 0.36] | 23.2 [20.5, 26.1] | - | 0.00 [0.00, 0.01] | 0.03 [0.02, 0.05] | 37 |
| L3-third_sp+demo | 100 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1249 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 14.3 [12.1, 16.7] | - | 0.01 [0.00, 0.04] | 0.04 [0.02, 0.06] | 38 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-cap | 100 | 0.34 [0.25, 0.43] | 0.002 | 0.34 [0.27, 0.41] | 0.000 | [0.42, 0.57] | 0.50 / 0.75 | -0.493 | 0 | - | - |
| L3-cap+demo | 100 | 0.61 [0.51, 0.71] | 0.038 | 0.58 [0.50, 0.65] | 0.040 | [0.42, 0.57] | 0.86 / 0.87 | +0.166 | 0 | - | 0.23 [0.15, 0.32] |
| L3-first | 100 | 0.33 [0.24, 0.42] | 0.001 | 0.32 [0.26, 0.39] | 0.000 | [0.42, 0.58] | 0.25 / 0.56 | -0.416 | 0 | - | - |
| L3-first+demo | 100 | 0.59 [0.49, 0.69] | 0.086 | 0.61 [0.54, 0.68] | 0.003 | [0.43, 0.58] | 0.36 / 0.24 | +0.184 | 0 | - | 0.31 [0.22, 0.40] |
| L3-third_sp | 100 | 0.46 [0.36, 0.56] | 0.476 | 0.46 [0.39, 0.53] | 0.287 | [0.43, 0.57] | 0.87 / 0.92 | -0.118 | 0 | - | - |
| L3-third_sp+demo | 100 | 0.49 [0.39, 0.59] | 0.920 | 0.51 [0.44, 0.58] | 0.698 | [0.43, 0.57] | 0.93 / 0.92 | +0.043 | 0 | - | 0.47 [0.38, 0.57] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-cap | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-cap+demo | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-first | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-first+demo | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-third_sp | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-third_sp+demo | - | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-cap+demo | 100 | 0.49 [0.43, 0.56] | 1.000 | 0.48 [0.43, 0.53] | 0.504 | [0.45, 0.55] | 0.93 / 0.92 | -0.041 | 57 | 0.49 [0.35, 0.63] (n=43) | 0.40 [0.30, 0.50] |
| L3-first+demo | 100 | 0.48 [0.41, 0.55] | 0.680 | 0.49 [0.45, 0.53] | 0.741 | [0.46, 0.54] | 0.55 / 0.52 | -0.037 | 52 | 0.46 [0.31, 0.60] (n=48) | 0.33 [0.24, 0.42] |
| L3-third_sp+demo | 100 | 0.50 [0.50, 0.50] | 1.000 | 0.50 [0.50, 0.50] | 1.000 | [0.50, 0.50] | 0.90 / 0.90 | +0.000 | 100 | - | 0.58 [0.49, 0.67] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-cap+demo | 57/57 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-first+demo | 52/52 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-third_sp+demo | 100/100 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |

