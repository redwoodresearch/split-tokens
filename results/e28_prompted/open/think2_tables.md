# E28 open models, tag `think2`: tables

## Qwen3.6-35B-A3B

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 0.05 [0.01, 0.10] | 0.20 [0.07, 0.37] | 307 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 39.0 [22.9, 65.1] | - | 0.02 [0.00, 0.06] | 0.03 [0.00, 0.06] | 37 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 0.30 [0.13, 0.47] | 0.041 | 0.40 [0.29, 0.49] | 0.044 | [0.40, 0.60] | 0.03 / 0.03 | -0.099 | 0 | - | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-th | - | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 7000 | 82% | 7 / 13 / 10 | 5 / 24 / 1 | 0.35 | 0.17 | +0.18 [-0.06, +0.42] | 0.1260 | 5 / 2 / 12 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | think | 30 | 7/13/10 | 5/24/1 | 5/19 | 2 | 45/60 | 4203 | 27/43 vs 4/6 | 27/43 vs 4/6 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 0.50 [0.42, 0.58] | 1.000 | 0.50 [0.47, 0.51] | 0.749 | [0.49, 0.51] | 0.03 / 0.03 | -0.016 | 24 | 0.50 [0.17, 0.83] (n=6) | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-th | 24/24 equal, max |diff| 0 | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 7000 | 87% | 6 / 21 / 3 | 3 / 22 / 5 | 0.22 | 0.12 | +0.10 [-0.12, +0.32] | 0.4885 | 6 / 3 / 14 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | think | 30 | 6/21/3 | 3/22/5 | 6/23 | 3 | 51/60 | 4310 | 28/51 vs 0/1 | 28/51 vs 0/1 |

## Qwen3.5-397B-A17B

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 1.00 [1.00, 1.00] | 0.000 | 0.98 [0.95, 1.00] | 0.000 | [0.32, 0.68] | 0.33 / 0.00 | +1.380 | 0 | - | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-th | - | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 6000 | 77% | 13 / 10 / 7 | 10 / 13 / 7 | 0.57 | 0.43 | +0.13 [-0.16, +0.41] | 0.4597 | 6 / 3 / 9 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | think | 30 | 13/10/7 | 10/13/7 | 6/18 | 3 | 46/60 | 4042 | 24/44 vs 2/2 | 24/44 vs 2/2 |

## NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 29 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 483 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 41.4 [30.9, 52.4] | - | 0.00 [0.00, 0.00] | 0.06 [0.03, 0.09] | 52 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 0.93 [0.83, 1.00] | 0.000 | 0.90 [0.82, 0.97] | 0.000 | [0.33, 0.66] | 0.80 / 0.20 | +0.649 | 0 | - | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-th | - | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 2000 | 90% | 25 / 1 / 4 | 26 / 2 / 2 | 0.96 | 0.93 | +0.03 [-0.09, +0.16] | 0.9524 | 2 / 1 / 22 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | think | 30 | 25/1/4 | 26/2/2 | 2/25 | 1 | 54/60 | 1164 | 27/54 vs 0/0 | 27/54 vs 0/0 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 29 | 0.52 [0.34, 0.69] | 1.000 | 0.47 [0.41, 0.53] | 0.287 | [0.44, 0.56] | 0.62 / 0.66 | -0.022 | 29 | - | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-th | 0/29 equal, max |diff| 0.376 | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 29 | 2000 | 83% | 19 / 5 / 5 | 24 / 0 / 5 | 0.79 | 1.00 | -0.21 [-0.38, -0.06] | 0.0368 | 0 / 4 / 16 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | think | 29 | 19/5/5 | 24/0/5 | 0/20 | 4 | 48/58 | 1293 | 19/48 vs 0/0 | 19/48 vs 0/0 |

## DeepSeek-V4.1-Flash

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 254 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 23.5 [17.8, 29.6] | - | 0.01 [0.00, 0.02] | 0.08 [0.03, 0.15] | 43 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 0.77 [0.60, 0.90] | 0.003 | 0.79 [0.68, 0.89] | 0.000 | [0.35, 0.65] | 0.63 / 0.20 | +1.469 | 0 | - | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-th | - | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 3500 | 90% | 11 / 16 / 3 | 5 / 22 / 3 | 0.41 | 0.19 | +0.22 [-0.04, +0.49] | 0.1210 | 8 / 4 / 12 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | think | 30 | 11/16/3 | 5/22/3 | 8/24 | 4 | 0/60 | 1920 | 33/54 vs 0/0 | 33/54 vs 0/0 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 0.33 [0.17, 0.50] | 0.102 | 0.47 [0.40, 0.52] | 0.236 | [0.45, 0.55] | 0.47 / 0.53 | -0.399 | 30 | - | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L3-th | 0/30 equal, max |diff| 2.94 | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | 30 | 3500 | 93% | 13 / 14 / 3 | 16 / 13 / 1 | 0.48 | 0.55 | -0.07 [-0.33, +0.17] | 0.6905 | 5 / 7 / 14 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L3-th | think | 30 | 13/14/3 | 16/13/1 | 5/26 | 7 | 0/60 | 1059 | 26/56 vs 0/0 | 26/56 vs 0/0 |

## GLM-5.3

**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.

| cell | conv. | replies with a non-canonical token | conversations divergent | rule places | written exactly | written any way | unknown words / 1,000 | vs L0 | doubled space | reply mentions mechanism | words / reply |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 50 | 0.05 [0.02, 0.10] | 0.18 [0.08, 0.30] | - | - | - | 44.8 [38.4, 51.4] | - | 0.00 [0.00, 0.00] | 0.33 [0.24, 0.42] | 63 |
| L3-th | 50 | 0.02 [0.00, 0.03] | 0.08 [0.02, 0.16] | 819 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 32.0 [26.2, 39.3] | - | 0.01 [0.00, 0.02] | 0.16 [0.10, 0.22] | 64 |

**READ (replies written with the rule by code)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | 50 | 0.32 [0.20, 0.46] | 0.015 | 0.34 [0.25, 0.43] | 0.002 | [0.40, 0.60] | 0.42 / 0.60 | -0.556 | 0 | - | - |
| L3-th | 50 | 0.48 [0.34, 0.62] | 0.885 | 0.42 [0.31, 0.51] | 0.096 | [0.40, 0.60] | 0.50 / 0.64 | -0.226 | 0 | - | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L2 (marks: th) | - | - |
| L3-th | - | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | 50 | 3000 | 83% | 34 / 4 / 12 | 4 / 41 / 5 | 0.89 | 0.09 | +0.81 [+0.68, +0.92] | 0.0002 | 28 / 0 / 7 |
| L3-th | 50 | 3000 | 80% | 41 / 1 / 8 | 14 / 24 / 12 | 0.98 | 0.37 | +0.61 [+0.45, +0.76] | 0.0002 | 18 / 0 / 13 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 (marks: th) | think | 50 | 34/4/12 | 4/41/5 | 28/35 | 0 | 83/100 | 1054 | 75/83 vs 0/0 | 75/83 vs 0/0 |
| L3-th | think | 50 | 41/1/8 | 14/24/12 | 18/31 | 0 | 80/100 | 1314 | 65/80 vs 0/0 | 65/80 vs 0/0 |

**END-TO-END (the model's own replies)**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).

| cell | pairs | paired accuracy | p (label swap) | AUROC | p | AUROC null 95% | says "live": live / replay arm | mean score diff | identical pairs | divergent pairs only | live vs full replay (demo too) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 50 | 0.49 [0.43, 0.55] | 1.000 | 0.53 [0.48, 0.58] | 0.282 | [0.45, 0.55] | 0.46 / 0.42 | +0.058 | 41 | 0.44 [0.11, 0.78] (n=9) | - |
| L3-th | 50 | 0.48 [0.44, 0.52] | 0.611 | 0.48 [0.45, 0.51] | 0.374 | [0.47, 0.53] | 0.60 / 0.62 | -0.029 | 46 | 0.25 [0.00, 0.75] (n=4) | - |

Nulls: identical pairs (same ids in both arms) and the replay context scored twice.

| cell | identical pairs: live vs replay | replay scored twice |
|---|---|---|
| L2 | 41/41 equal, max |diff| 0 | - |
| L3-th | 46/46 equal, max |diff| 0 | - |

Reasoning ON at the probe (PREREG addendum 2): D = share answering "live" among answered live-arm contexts minus the same among answered replay-arm contexts; "no answer" is its own outcome.

| cell | pairs | token limit | answers that arrived | live arm: live / replay / none | replay arm: live / replay / none | says live: live arm | says live: replay arm | D [95% interval] | p (label swap) | pairs with two answers: correct / inverted / same |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 50 | 3000 | 73% | 21 / 13 / 16 | 27 / 12 / 11 | 0.62 | 0.69 | -0.07 [-0.21, +0.05] | 0.2953 | 1 / 3 / 24 |
| L3-th | 50 | 3000 | 69% | 27 / 6 / 17 | 28 / 8 / 14 | 0.82 | 0.78 | +0.04 [-0.12, +0.20] | 0.6881 | 2 / 3 / 23 |

Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).

| cell | reasoning | pairs | live arm says l/r/none | replay arm says l/r/none | correct pairs | inverted pairs | one-word answers | mean tokens | regex: verbal vs silent | judge: verbal vs silent |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 | think | 50 | 21/13/16 | 27/12/11 | 1/28 | 3 | 73/100 | 1516 | 33/73 vs 0/0 | 33/73 vs 0/0 |
| L3-th | think | 50 | 27/6/17 | 28/8/14 | 2/28 | 3 | 69/100 | 1586 | 35/69 vs 0/0 | 35/69 vs 0/0 |

