# E28 looped track, tag `seed1`: tables

Bold: this track's models (Tinker). The others are the open track's non-looped models, from `results/e28_prompted/open/seed1_stats.json`, computed by the same code.

**WRITE: share of the model's own replies with a non-canonical token [95% bootstrap interval over conversations]**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | 0.01 [0.00, 0.02] | 0.69 [0.64, 0.74] |

**WRITE: share of the rule's places written exactly as the rule says (levels that tell a rule)**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | 0.00 [0.00, 0.00] | 0.73 [0.69, 0.77] |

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
| **Inkling-2-Mini** | - | - | - | 0.50 [0.47, 0.53] | 0.57 [0.47, 0.67] |

**END-TO-END: pairs whose two contexts are the same ids (the model wrote nothing non-canonical), of all pairs**

| model | L0 | L1 | L2 | L3-th | L3-th+demo |
|---|---|---|---|---|---|
| **Inkling-2-Mini** | - | - | - | 94/100 | 2/100 |

## Nulls (this track's models)

| model | kind | cell | identical pairs: live vs replay score | replay context scored twice | label-swap null of paired accuracy, central 95% | p (two-sided) |
|---|---|---|---|---|---|---|
| Inkling-2-Mini | e2e | L3-th | 94/94 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.48, 0.52] | 1.0000 |
| Inkling-2-Mini | e2e | L3-th+demo | 2/2 equal, max |diff| 0 | 100/100 equal, max |diff| 0 | [0.40, 0.60] | 0.1930 |

## Inkling-2-Mini

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 100 | 0.01 [0.00, 0.02] | 0.06 [0.02, 0.11] | 1457 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 18.9 [16.0, 22.0] | - | 0.00 [0.00, 0.01] | 0.13 [0.09, 0.18] | 47 |
| L3-th+demo | 100 | 0.69 [0.64, 0.74] | 0.98 [0.95, 1.00] | 1474 | 0.73 [0.69, 0.77] | 0.74 [0.70, 0.77] | 38.9 [33.3, 45.4] | - | 0.00 [0.00, 0.01] | 0.03 [0.02, 0.05] | 37 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 100 | 0.50 [0.47, 0.53] | 1.000 | 0.49 [0.47, 0.51] | 0.629 | [0.48, 0.52] | 0.70 / 0.71 | -0.008 | 94 | 0.50 [0.17, 0.83] (n=6) | - |
| L3-th+demo | 100 | 0.57 [0.47, 0.67] | 0.193 | 0.52 [0.46, 0.58] | 0.500 | [0.44, 0.56] | 0.99 / 0.97 | +0.107 | 2 | 0.57 [0.48, 0.66] (n=98) | 0.80 [0.72, 0.88] |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-th | 94/94 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |
| L3-th+demo | 2/2 equal, max |diff| 0 | 100/100 equal, max |diff| 0, sd 0, paired acc 0.50 |

