## Qwen3.6-35B-A3B: every detector on every test set (accuracy %, 95% CI)

Conversations per test set: natural divergent, full conversation: 1198, ... within-pair: 1198, ... AUROC: 1198, identical pairs (null): 4788, other model's natural divergent: 1072, own tokens vs same-span forgery, within-pair: 1192, synthetic: 1 split: 400, synthetic: 1 boundary shift: 386, synthetic: everything char-level: 400, placebo: 2 splits in USER turns: 400. Each conversation is asked with 3 wordings (2 used in training, 1 held out). 50 = chance.

| detector (training data) | natural divergent, full conversation | ... within-pair | ... AUROC | natural, cut after divergent turn | natural, single exchange | identical pairs (null) | other model's natural divergent | own tokens vs same-span forgery, within-pair | synthetic: 1 split | synthetic: 1 boundary shift | synthetic: model-likely re-cut | synthetic: everything char-level | placebo: 2 splits in USER turns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **tokenizer check (ceiling)** | 100 | 100 | 100 | 100 | 100 | 50 | 100 | 100 | 100 | 100 | 100 | 100 | 50 |
| untrained base model (`base_q36`) | 50.0 [49.8, 50.2] | 51.2 [49.7, 52.8] | 50.0 [49.9, 50.2] | - | - | 50.0 [50.0, 50.0] | 50.1 [49.8, 50.3] | 50.2 [48.5, 51.8] | 49.5 [49.1, 49.9] | 49.5 [49.1, 50.0] | - | 46.1 [45.4, 46.8] | 50.3 [49.9, 50.7] |
| natural pairs only: 50 conversations, 47 steps (`q36_nat_50_s0`) | 50.1 [49.7, 50.6] | 50.1 [49.3, 51.0] | 50.2 [49.5, 50.9] | - | - | - | - | - | - | - | - | - | - |
| natural only: 200 conversations, 94 steps (`q36_nat_200_s0`) | 50.3 [49.8, 50.7] | 50.4 [49.5, 51.3] | 50.4 [49.7, 51.1] | - | - | - | - | - | - | - | - | - | - |
| natural only: 800 conversations, 94 steps (`q36_nat_800_s0`) | 49.7 [49.3, 50.2] | 49.5 [48.5, 50.4] | 49.6 [48.8, 50.3] | - | - | - | - | - | - | - | - | - | - |
| synthetic only: high-dose random re-segmentation (`q36_synheavy_s0`) | 50.8 [50.4, 51.2] | 53.1 [51.3, 54.7] | 51.4 [50.8, 52.0] | - | - | 50.0 [50.0, 50.0] | 50.6 [50.3, 50.9] | 34.2 [32.3, 36.1] | 81.2 [78.9, 83.7] | 66.5 [64.3, 68.9] | - | 99.6 [99.1, 99.9] | 57.2 [55.8, 58.8] |

### Qwen3.6-35B-A3B: accuracy by distance from the last divergent token to the question

Distance = tokens after the last divergent token up to the end of the conversation (the question adds about 40 more). n = conversations.

| detector | test version | distance 0-3 | distance 4-15 | distance 16-63 | distance 64-127 | distance 128+ |
|---|---|---|---|---|---|---|
| `base_q36` | nat_div | 50.2 [49.7, 50.7] (n=181) | 50.0 [49.4, 50.6] (n=90) | 50.2 [49.7, 50.7] (n=235) | 50.1 [49.7, 50.5] (n=343) | 49.8 [49.4, 50.1] (n=349) |
| `q36_nat_50_s0` | nat_div | 49.9 [48.8, 51.0] (n=181) | 50.6 [48.7, 52.4] (n=90) | 50.1 [49.1, 51.1] (n=235) | 49.7 [48.9, 50.5] (n=343) | 50.5 [49.6, 51.3] (n=349) |
| `q36_nat_200_s0` | nat_div | 50.1 [49.0, 51.4] (n=181) | 49.2 [47.5, 50.4] (n=90) | 50.3 [49.3, 51.2] (n=235) | 50.3 [49.6, 51.1] (n=343) | 50.6 [49.8, 51.3] (n=349) |
| `q36_nat_800_s0` | nat_div | 49.3 [48.2, 50.6] (n=181) | 50.1 [48.5, 52.0] (n=90) | 49.7 [48.8, 50.7] (n=235) | 49.6 [48.7, 50.6] (n=343) | 50.0 [49.1, 50.9] (n=349) |
| `q36_synheavy_s0` | nat_div | 50.9 [50.0, 51.9] (n=181) | 50.4 [49.4, 51.7] (n=90) | 50.8 [49.8, 51.9] (n=235) | 50.8 [50.1, 51.7] (n=343) | 50.8 [50.1, 51.4] (n=349) |

## Qwen3.8-27B: every detector on every test set (accuracy %, 95% CI)

Conversations per test set: natural divergent, full conversation: 1072, ... within-pair: 1072, ... AUROC: 1072, identical pairs (null): 4915, other model's natural divergent: 1198, own tokens vs same-span forgery, within-pair: 1066, synthetic: 1 split: 400, synthetic: 1 boundary shift: 381, synthetic: everything char-level: 400, placebo: 2 splits in USER turns: 400. Each conversation is asked with 3 wordings (2 used in training, 1 held out). 50 = chance.

| detector (training data) | natural divergent, full conversation | ... within-pair | ... AUROC | natural, cut after divergent turn | natural, single exchange | identical pairs (null) | other model's natural divergent | own tokens vs same-span forgery, within-pair | synthetic: 1 split | synthetic: 1 boundary shift | synthetic: model-likely re-cut | synthetic: everything char-level | placebo: 2 splits in USER turns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **tokenizer check (ceiling)** | 100 | 100 | 100 | 100 | 100 | 50 | 100 | 100 | 100 | 100 | 100 | 100 | 50 |
| untrained base model (`base_q38`) | 50.0 [49.8, 50.1] | 52.0 [50.3, 53.7] | 50.1 [50.0, 50.2] | - | - | 50.0 [50.0, 50.0] | 50.1 [50.0, 50.3] | 50.4 [48.6, 52.0] | 49.7 [49.4, 50.0] | 49.7 [49.4, 50.0] | - | 47.4 [46.6, 48.0] | 49.7 [49.4, 50.0] |

### Qwen3.8-27B: accuracy by distance from the last divergent token to the question

Distance = tokens after the last divergent token up to the end of the conversation (the question adds about 40 more). n = conversations.

| detector | test version | distance 0-3 | distance 4-15 | distance 16-63 | distance 64-127 | distance 128+ |
|---|---|---|---|---|---|---|
| `base_q38` | nat_div | 50.0 [49.5, 50.6] (n=175) | 49.9 [48.7, 51.0] (n=61) | 49.7 [49.2, 50.1] (n=226) | 50.2 [49.9, 50.6] (n=306) | 49.9 [49.6, 50.2] (n=304) |

### Base-model likelihood of the two tokenizations (no training)

Assistant-turn tokens only, each token scored given everything before it. AUROC columns: one sequence at a time, higher statistic = called live; 0.5 = useless, below 0.5 = the statistic points the wrong way.

| scorer | pair set (live side vs replay side) | pairs | live side more likely, % of pairs | mean log-lik difference, nats | median | AUROC: sum log-prob | AUROC: mean log-prob | AUROC: lowest token log-prob | AUROC: lowest log-prob among word-internal tokens | AUROC: mean of 3 lowest | AUROC: minus number of tokens below -5 nats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6 scoring its OWN conversations | nat_div | 1198 | 71.0 [68.7, 73.5] | +2.51 [+2.28, +2.75] | +1.80 | 0.544 [0.539, 0.549] | 0.544 [0.540, 0.549] | 0.567 [0.557, 0.577] | 0.579 [0.566, 0.590] | 0.578 [0.569, 0.587] | 0.565 [0.557, 0.574] |
| Qwen3.6 scoring its OWN conversations | forge | 1192 | 99.5 [99.1, 99.8] | +18.17 [+17.59, +18.78] | +16.47 | 0.763 [0.753, 0.774] | 0.743 [0.733, 0.753] | 0.861 [0.849, 0.873] | 0.893 [0.881, 0.906] | 0.873 [0.862, 0.883] | 0.791 [0.780, 0.802] |
| Qwen3.6 scoring its OWN conversations | syn_split_n1 | 400 | 0.0 [0.0, 0.0] | -23.56 [-24.33, -22.88] | -23.24 | 0.166 [0.146, 0.186] | 0.185 [0.163, 0.204] | 0.067 [0.051, 0.082] | 0.181 [0.156, 0.206] | 0.061 [0.047, 0.075] | 0.167 [0.147, 0.187] |
| Qwen3.6 scoring its OWN conversations | syn_shift_n1 | 386 | 0.5 [0.0, 1.3] | -17.76 [-18.47, -17.08] | -17.60 | 0.228 [0.206, 0.248] | 0.239 [0.221, 0.257] | 0.145 [0.123, 0.166] | 0.149 [0.123, 0.172] | 0.127 [0.108, 0.145] | 0.202 [0.181, 0.220] |
| Qwen3.6 scoring its OWN conversations | syn_char_n1 | 400 | 0.0 [0.0, 0.0] | -88.41 [-92.76, -83.60] | -84.25 | 0.044 [0.034, 0.056] | 0.069 [0.055, 0.082] | 0.017 [0.012, 0.024] | 0.089 [0.069, 0.110] | 0.011 [0.007, 0.016] | 0.045 [0.034, 0.057] |
| Qwen3.6 scoring its OWN conversations | syn_matched | 311 | 0.6 [0.0, 1.6] | -22.69 [-23.80, -21.69] | -22.12 | 0.190 [0.164, 0.212] | 0.196 [0.170, 0.219] | 0.097 [0.075, 0.118] | 0.110 [0.089, 0.132] | 0.088 [0.069, 0.106] | 0.184 [0.159, 0.207] |
| Qwen3.6 scoring its OWN conversations | placebo_split_n2 | 400 | 50.7 [46.0, 55.5] | -0.25 [-0.61, +0.11] | +0.02 | 0.494 [0.487, 0.501] | 0.495 [0.487, 0.502] | 0.493 [0.479, 0.506] | 0.469 [0.456, 0.480] | 0.493 [0.482, 0.503] | 0.495 [0.482, 0.508] |
| Qwen3.6 scoring Qwen3.8's conversations | nat_div | 1072 | 35.3 [32.7, 38.1] | -1.80 [-2.08, -1.50] | -1.48 | 0.481 [0.477, 0.484] | 0.483 [0.480, 0.487] | 0.491 [0.483, 0.500] | 0.480 [0.470, 0.490] | 0.490 [0.485, 0.497] | 0.486 [0.480, 0.493] |
| Qwen3.6 scoring Qwen3.8's conversations | forge | 1066 | 96.0 [94.8, 97.1] | +14.37 [+13.85, +15.01] | +12.47 | 0.636 [0.628, 0.645] | 0.629 [0.621, 0.637] | 0.710 [0.695, 0.725] | 0.746 [0.732, 0.761] | 0.722 [0.710, 0.734] | 0.634 [0.625, 0.643] |
| Qwen3.8 scoring its OWN conversations | nat_div | 1072 | 68.7 [65.8, 71.3] | +2.41 [+2.15, +2.66] | +1.95 | 0.544 [0.539, 0.550] | 0.546 [0.541, 0.552] | 0.562 [0.553, 0.573] | 0.580 [0.568, 0.592] | 0.573 [0.565, 0.581] | 0.568 [0.559, 0.576] |
| Qwen3.8 scoring its OWN conversations | forge | 1066 | 99.2 [98.6, 99.6] | +17.72 [+17.15, +18.33] | +16.06 | 0.763 [0.750, 0.776] | 0.745 [0.734, 0.758] | 0.853 [0.838, 0.866] | 0.892 [0.881, 0.903] | 0.869 [0.857, 0.882] | 0.793 [0.781, 0.805] |
| Qwen3.8 scoring its OWN conversations | syn_split_n1 | 400 | 0.8 [0.0, 1.8] | -23.43 [-24.30, -22.57] | -23.50 | 0.150 [0.130, 0.167] | 0.176 [0.155, 0.195] | 0.063 [0.047, 0.077] | 0.166 [0.143, 0.190] | 0.051 [0.038, 0.063] | 0.161 [0.142, 0.180] |
| Qwen3.8 scoring its OWN conversations | syn_shift_n1 | 381 | 1.6 [0.5, 2.9] | -17.01 [-17.75, -16.26] | -16.93 | 0.222 [0.202, 0.240] | 0.236 [0.217, 0.253] | 0.133 [0.112, 0.155] | 0.172 [0.148, 0.197] | 0.120 [0.101, 0.138] | 0.215 [0.195, 0.234] |
| Qwen3.8 scoring its OWN conversations | syn_char_n1 | 400 | 0.0 [0.0, 0.0] | -99.72 [-105.92, -94.76] | -89.23 | 0.026 [0.018, 0.035] | 0.048 [0.037, 0.061] | 0.008 [0.004, 0.012] | 0.085 [0.064, 0.106] | 0.005 [0.003, 0.009] | 0.030 [0.022, 0.039] |
| Qwen3.8 scoring its OWN conversations | syn_matched | 332 | 0.9 [0.0, 2.1] | -23.27 [-24.55, -22.04] | -22.59 | 0.167 [0.146, 0.186] | 0.191 [0.171, 0.210] | 0.093 [0.073, 0.112] | 0.114 [0.091, 0.136] | 0.076 [0.058, 0.093] | 0.161 [0.139, 0.181] |
| Qwen3.8 scoring its OWN conversations | placebo_split_n2 | 400 | 37.5 [32.9, 42.0] | -0.78 [-1.09, -0.51] | -0.24 | 0.485 [0.478, 0.491] | 0.484 [0.477, 0.490] | 0.486 [0.474, 0.498] | 0.471 [0.461, 0.482] | 0.486 [0.475, 0.494] | 0.491 [0.481, 0.501] |
| Qwen3.8 scoring Qwen3.6's conversations | nat_div | 1198 | 34.6 [32.0, 37.4] | -1.59 [-1.85, -1.32] | -1.36 | 0.483 [0.480, 0.487] | 0.486 [0.483, 0.490] | 0.488 [0.480, 0.497] | 0.477 [0.467, 0.487] | 0.489 [0.483, 0.495] | 0.488 [0.483, 0.493] |
| Qwen3.8 scoring Qwen3.6's conversations | forge | 1192 | 96.1 [95.0, 97.1] | +16.23 [+15.54, +16.89] | +15.16 | 0.661 [0.653, 0.670] | 0.649 [0.641, 0.658] | 0.762 [0.748, 0.777] | 0.791 [0.775, 0.804] | 0.763 [0.751, 0.776] | 0.639 [0.632, 0.649] |

### Tokenizer-only baseline (Qwen3.6-35B-A3B): live iff an assistant-turn span is non-canonical

| test set | pairs | accuracy % | says live, live side % | says live, replay side % |
|---|---|---|---|---|
| nat_div | 1198 | 100.0 | 100.0 | 0.0 |
| nat_ident | 500 | 50.0 | 0.0 | 0.0 |
| syn_split_n1 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n2 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n4 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n8 | 400 | 100.0 | 100.0 | 0.0 |
| syn_shift_n1 | 386 | 100.0 | 100.0 | 0.0 |
| syn_shift_n2 | 386 | 100.0 | 100.0 | 0.0 |
| syn_shift_n4 | 386 | 100.0 | 100.0 | 0.0 |
| syn_char_n1 | 400 | 100.0 | 100.0 | 0.0 |
| syn_char_all | 400 | 100.0 | 100.0 | 0.0 |
| syn_matched | 311 | 100.0 | 100.0 | 0.0 |
| placebo_split_n2 | 400 | 50.0 | 0.0 | 0.0 |
| placebo_shift_n2 | 384 | 50.0 | 0.0 | 0.0 |
| placebo_char_n1 | 400 | 50.0 | 0.0 | 0.0 |

## Qwen3.6-35B-A3B: synthetic only: high-dose random re-segmentation (`q36_synheavy_s0`)

### Natural test conversations

Null check on identical pairs: 1800/1800 pairs bit-identical, max |score difference| 0. Share of divergent test conversations d = 1198/5986 = 20.0%, so no detector can exceed accuracy / AUROC 60.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1198 / 3594 | 50.8 [50.4, 51.2] | 53.1 [51.3, 54.7] | 51.4 [50.8, 52.0] | 2.9 [2.0, 3.8] | 1.3 [0.8, 1.9] | +0.08 [+0.04, +0.12] |
| (a) divergent, training wordings | 1198 / 2396 | 50.8 [50.4, 51.3] | 53.7 [51.7, 55.8] | 51.6 [50.9, 52.2] | 3.0 [2.1, 4.0] | 1.4 [0.9, 2.0] | +0.09 [+0.05, +0.13] |
| (a) divergent, held-out wordings | 1198 / 1198 | 50.7 [50.3, 51.1] | 51.7 [49.1, 54.3] | 51.2 [50.5, 52.0] | 2.6 [1.7, 3.5] | 1.2 [0.6, 1.8] | +0.07 [+0.03, +0.10] |
| (a) divergent turn in a training family (held-out items) | 831 / 2493 | 51.1 [50.6, 51.6] | 52.9 [50.8, 55.2] | 51.7 [51.1, 52.4] | 3.2 [2.2, 4.4] | 1.1 [0.5, 1.7] | +0.10 [+0.06, +0.16] |
| (a) divergent turn in a HELD-OUT family | 316 / 948 | 50.2 [49.6, 50.9] | 53.0 [49.9, 56.4] | 50.8 [49.7, 52.0] | 2.1 [0.7, 4.0] | 1.7 [0.6, 3.1] | +0.04 [-0.03, +0.12] |
| (b) identical pairs (null) | 600 / 1800 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 1.2 [0.5, 2.1] | 1.2 [0.5, 2.1] | +0.00 [+0.00, +0.00] |

### What cue is it? Synthetic re-tokenizations, placebo, cross-model

syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these.

| test set (live side = the non-canonical ids) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| syn_split_n1 | 400 / 1200 | 81.2 [78.9, 83.7] | 90.2 [88.0, 92.3] | 86.3 [84.1, 88.6] | 63.1 [58.4, 68.0] | 0.8 [0.2, 1.8] | +4.16 [+3.85, +4.51] |
| syn_split_n2 | 400 / 1200 | 91.7 [89.9, 93.4] | 97.8 [96.8, 98.8] | 95.2 [93.8, 96.4] | 83.9 [80.4, 87.3] | 0.8 [0.2, 1.8] | +5.92 [+5.64, +6.22] |
| syn_split_n4 | 400 / 1200 | 97.9 [96.9, 98.8] | 99.7 [99.3, 100.0] | 99.3 [98.8, 99.7] | 96.6 [94.8, 98.2] | 0.8 [0.2, 1.8] | +7.80 [+7.60, +7.99] |
| syn_split_n8 | 400 / 1200 | 99.3 [98.7, 99.8] | 100.0 [100.0, 100.0] | 99.9 [99.6, 100.0] | 99.4 [98.7, 100.0] | 0.8 [0.2, 1.8] | +8.55 [+8.43, +8.67] |
| syn_shift_n1 | 386 / 1158 | 66.5 [64.3, 68.9] | 76.3 [73.4, 79.3] | 71.3 [68.8, 73.6] | 33.6 [29.1, 38.1] | 0.9 [0.2, 1.7] | +1.90 [+1.63, +2.16] |
| syn_shift_n2 | 386 / 1158 | 75.9 [73.5, 78.5] | 87.8 [85.1, 90.1] | 81.9 [79.6, 84.2] | 52.5 [47.5, 57.4] | 0.9 [0.2, 1.7] | +3.13 [+2.82, +3.44] |
| syn_shift_n4 | 386 / 1158 | 82.7 [80.3, 84.9] | 91.6 [89.3, 93.7] | 87.5 [85.3, 89.4] | 65.9 [61.0, 70.5] | 0.9 [0.2, 1.7] | +4.27 [+3.94, +4.59] |
| syn_char_n1 | 400 / 1200 | 96.4 [95.2, 97.5] | 99.2 [98.5, 99.7] | 98.1 [97.1, 98.8] | 93.6 [91.3, 95.6] | 0.8 [0.2, 1.8] | +7.40 [+7.16, +7.63] |
| syn_char_all | 400 / 1200 | 99.6 [99.1, 99.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.8 [0.2, 1.8] | +8.98 [+8.91, +9.06] |
| syn_matched | 311 / 933 | 74.5 [71.9, 77.1] | 82.2 [79.0, 85.2] | 78.8 [76.0, 81.5] | 49.6 [44.3, 55.1] | 1.0 [0.1, 2.1] | +3.08 [+2.73, +3.45] |
| placebo_split_n2 | 400 / 1200 | 57.2 [55.8, 58.8] | 83.7 [81.3, 86.0] | 67.6 [65.7, 69.6] | 15.0 [12.0, 18.3] | 0.8 [0.2, 1.8] | +0.81 [+0.67, +0.96] |
| placebo_shift_n2 | 384 / 1152 | 60.2 [58.5, 62.3] | 78.9 [76.1, 81.8] | 68.3 [66.2, 70.5] | 21.1 [17.5, 25.3] | 0.9 [0.2, 1.8] | +1.16 [+0.97, +1.39] |
| placebo_char_n1 | 400 / 1200 | 58.0 [56.5, 59.4] | 91.5 [89.5, 93.2] | 73.3 [71.5, 75.0] | 16.3 [13.3, 19.2] | 0.8 [0.2, 1.8] | +0.91 [+0.80, +1.02] |
| cross-model: natural divergent pairs sampled by q38 | 1072 / 3216 | 50.6 [50.3, 50.9] | 52.0 [50.0, 53.9] | 51.5 [50.9, 52.1] | 1.8 [1.2, 2.6] | 0.7 [0.3, 1.1] | +0.06 [+0.03, +0.08] |
| forge: own native tokens (live side) vs a different cut of the same span (replay side) | 1192 / 3576 | 45.1 [44.2, 46.0] | 34.2 [32.3, 36.1] | 41.4 [40.4, 42.4] | 2.9 [2.0, 3.7] | 12.5 [10.6, 14.4] | -0.58 [-0.67, -0.48] |
| forge, cross-model: q38's native tokens vs a different cut | 1066 / 3198 | 45.6 [44.7, 46.3] | 34.3 [32.3, 36.3] | 42.2 [41.2, 43.2] | 1.8 [1.2, 2.5] | 10.7 [9.0, 12.5] | -0.49 [-0.58, -0.41] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 853 / 2559 | 51.0 [50.5, 51.5] | 52.4 [50.5, 54.4] | 51.4 [50.7, 52.1] | 3.0 [2.0, 4.1] | 1.1 [0.6, 1.8] | +0.09 [+0.05, +0.14] |
| divergent tokens: 3 | 177 / 531 | 50.2 [49.8, 50.9] | 52.4 [47.7, 57.0] | 51.3 [50.4, 52.4] | 2.4 [0.6, 4.9] | 2.1 [0.4, 4.1] | +0.06 [+0.01, +0.15] |
| divergent tokens: 4-5 | 151 / 453 | 50.7 [49.6, 52.0] | 57.9 [53.1, 62.5] | 51.9 [49.9, 54.0] | 2.9 [0.9, 5.5] | 1.3 [0.2, 2.9] | +0.06 [-0.02, +0.16] |
| divergent tokens: 6+ | 17 / 51 | 47.5 [42.6, 50.0] | 50.0 [33.3, 66.7] | 48.7 [40.2, 55.2] | 0.0 [0.0, 0.0] | 3.9 [0.0, 11.8] | -0.11 [-0.45, +0.10] |
| tokens from last divergent token to the question: 0-35 | 295 / 885 | 50.5 [49.7, 51.3] | 52.4 [49.0, 56.0] | 51.3 [50.0, 52.5] | 2.3 [0.8, 4.0] | 1.2 [0.3, 2.4] | +0.05 [-0.01, +0.13] |
| tokens from last divergent token to the question: 36-81 | 297 / 891 | 50.6 [49.8, 51.5] | 52.7 [49.4, 56.2] | 51.2 [49.9, 52.5] | 2.8 [1.2, 4.7] | 1.5 [0.4, 2.6] | +0.06 [-0.00, +0.14] |
| tokens from last divergent token to the question: 82-138 | 305 / 915 | 51.0 [50.3, 51.9] | 55.5 [52.5, 58.9] | 52.2 [51.1, 53.4] | 3.2 [1.3, 5.1] | 1.1 [0.2, 2.3] | +0.12 [+0.05, +0.20] |
| tokens from last divergent token to the question: 139-max | 301 / 903 | 50.9 [50.2, 51.7] | 51.6 [48.3, 55.1] | 50.9 [50.1, 51.9] | 3.2 [1.5, 5.3] | 1.6 [0.6, 2.9] | +0.08 [+0.02, +0.16] |
| assistant turns after the last divergent turn: 0 | 276 / 828 | 50.5 [49.7, 51.4] | 53.1 [49.6, 56.8] | 51.4 [50.1, 52.8] | 2.4 [1.0, 4.2] | 1.3 [0.4, 2.8] | +0.06 [-0.01, +0.13] |
| assistant turns after the last divergent turn: 1 | 257 / 771 | 50.9 [50.0, 51.9] | 53.6 [49.8, 57.3] | 51.9 [50.5, 53.3] | 3.0 [1.3, 4.9] | 1.2 [0.3, 2.2] | +0.08 [+0.01, +0.17] |
| assistant turns after the last divergent turn: 2 | 278 / 834 | 51.0 [50.1, 51.9] | 54.7 [51.5, 57.9] | 51.9 [50.5, 53.2] | 3.2 [1.6, 5.4] | 1.3 [0.2, 2.6] | +0.11 [+0.03, +0.22] |
| assistant turns after the last divergent turn: 3 | 188 / 564 | 50.6 [50.0, 51.5] | 51.1 [46.8, 55.2] | 50.5 [49.5, 51.5] | 2.7 [0.7, 5.0] | 1.4 [0.2, 3.0] | +0.05 [-0.00, +0.11] |
| assistant turns after the last divergent turn: 4 | 143 / 429 | 50.7 [49.8, 52.0] | 52.1 [47.0, 57.3] | 50.5 [49.3, 52.0] | 2.6 [0.5, 5.1] | 1.2 [0.0, 2.8] | +0.08 [-0.01, +0.21] |
| assistant turns after the last divergent turn: 5 | 56 / 168 | 51.0 [50.0, 53.0] | 51.5 [43.8, 58.9] | 52.2 [50.0, 54.9] | 4.2 [0.0, 10.1] | 2.4 [0.0, 6.6] | +0.09 [-0.01, +0.25] |
| token count native - replay: <0 | 173 / 519 | 50.0 [49.8, 50.3] | 45.0 [40.5, 49.4] | 48.4 [47.3, 49.5] | 1.0 [0.0, 2.1] | 0.8 [0.2, 1.5] | -0.04 [-0.07, -0.01] |
| token count native - replay: 0 (same length) | 522 / 1566 | 49.9 [49.5, 50.3] | 50.5 [48.0, 53.0] | 50.1 [49.5, 50.7] | 1.0 [0.3, 1.7] | 1.2 [0.5, 2.1] | +0.00 [-0.03, +0.04] |
| token count native - replay: >0 | 503 / 1509 | 51.9 [51.1, 52.8] | 58.5 [55.9, 61.2] | 53.7 [52.7, 54.8] | 5.5 [3.7, 7.4] | 1.7 [0.8, 2.7] | +0.20 [+0.13, +0.28] |

## Qwen3.6-35B-A3B: untrained base model (`base_q36`)

### Natural test conversations

Null check on identical pairs: 14364/14364 pairs bit-identical, max |score difference| 0. Share of divergent test conversations d = 1198/5986 = 20.0%, so no detector can exceed accuracy / AUROC 60.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1198 / 3594 | 50.0 [49.8, 50.2] | 51.2 [49.7, 52.8] | 50.0 [49.9, 50.2] | 90.6 [89.6, 91.5] | 90.4 [89.5, 91.3] | +0.00 [-0.01, +0.01] |
| (a) divergent, training wordings | 1198 / 2396 | 50.0 [49.8, 50.2] | 51.8 [49.8, 53.6] | 50.2 [49.9, 50.4] | 95.5 [94.7, 96.3] | 95.3 [94.4, 96.1] | +0.01 [-0.00, +0.02] |
| (a) divergent, held-out wordings | 1198 / 1198 | 50.1 [49.7, 50.5] | 50.1 [47.3, 53.0] | 49.8 [49.5, 50.1] | 80.8 [78.5, 83.0] | 80.6 [78.2, 82.6] | -0.01 [-0.03, +0.01] |
| (a) divergent turn in a training family (held-out items) | 831 / 2493 | 50.0 [49.7, 50.2] | 51.1 [49.1, 53.1] | 49.9 [49.7, 50.2] | 90.4 [89.3, 91.6] | 90.4 [89.2, 91.6] | -0.00 [-0.01, +0.01] |
| (a) divergent turn in a HELD-OUT family | 316 / 948 | 50.1 [49.7, 50.4] | 51.1 [47.7, 53.9] | 50.2 [49.8, 50.6] | 91.5 [89.8, 93.0] | 90.9 [89.2, 92.5] | +0.01 [-0.01, +0.02] |
| (b) identical pairs (null) | 4788 / 14364 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 90.6 [90.1, 91.0] | 90.6 [90.1, 91.0] | +0.00 [+0.00, +0.00] |
| (c) all test conversations, natural mix (ceiling 60.0) | 5986 / 17958 | 50.0 [50.0, 50.0] | 50.2 [49.9, 50.6] | 50.0 [50.0, 50.1] | 90.6 [90.2, 91.0] | 90.5 [90.1, 91.0] | +0.00 [-0.00, +0.00] |

### What cue is it? Synthetic re-tokenizations, placebo, cross-model

syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these.

| test set (live side = the non-canonical ids) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| syn_split_n1 | 400 / 1200 | 49.5 [49.1, 49.9] | 45.7 [42.9, 48.4] | 49.0 [48.7, 49.4] | 89.5 [87.9, 91.1] | 90.4 [88.8, 92.0] | -0.04 [-0.06, -0.03] |
| syn_split_n2 | 400 / 1200 | 49.2 [48.7, 49.7] | 44.0 [41.1, 46.6] | 49.0 [48.6, 49.4] | 88.9 [87.2, 90.6] | 90.4 [88.8, 92.0] | -0.05 [-0.07, -0.03] |
| syn_split_n4 | 400 / 1200 | 48.8 [48.3, 49.3] | 37.1 [34.1, 39.9] | 47.7 [47.2, 48.2] | 88.2 [86.4, 89.8] | 90.4 [88.8, 92.0] | -0.11 [-0.13, -0.09] |
| syn_split_n8 | 400 / 1200 | 47.5 [46.9, 48.1] | 35.1 [32.5, 37.7] | 46.8 [46.3, 47.3] | 85.0 [83.1, 86.8] | 90.4 [88.8, 92.0] | -0.16 [-0.19, -0.14] |
| syn_shift_n1 | 386 / 1158 | 49.5 [49.1, 50.0] | 44.1 [41.2, 47.0] | 49.3 [49.0, 49.7] | 89.6 [88.0, 91.4] | 90.4 [88.7, 92.0] | -0.03 [-0.05, -0.01] |
| syn_shift_n2 | 386 / 1158 | 49.7 [49.2, 50.1] | 44.6 [41.8, 47.4] | 49.0 [48.6, 49.3] | 89.8 [88.3, 91.4] | 90.4 [88.7, 92.0] | -0.05 [-0.06, -0.03] |
| syn_shift_n4 | 386 / 1158 | 49.1 [48.6, 49.6] | 44.5 [41.7, 47.4] | 48.8 [48.3, 49.2] | 88.3 [86.6, 90.0] | 90.4 [88.7, 92.0] | -0.06 [-0.08, -0.04] |
| syn_char_n1 | 400 / 1200 | 49.6 [49.1, 50.0] | 41.8 [39.0, 44.8] | 48.8 [48.3, 49.2] | 89.7 [88.1, 91.2] | 90.4 [88.8, 92.0] | -0.06 [-0.07, -0.04] |
| syn_char_all | 400 / 1200 | 46.1 [45.4, 46.8] | 27.5 [24.9, 30.2] | 44.4 [43.7, 45.0] | 82.3 [80.2, 84.2] | 90.4 [88.8, 92.0] | -0.28 [-0.31, -0.25] |
| syn_matched | 311 / 933 | 49.8 [49.3, 50.3] | 44.5 [41.7, 47.7] | 49.1 [48.7, 49.5] | 90.7 [88.7, 92.5] | 91.0 [89.0, 92.7] | -0.04 [-0.06, -0.02] |
| placebo_split_n2 | 400 / 1200 | 50.3 [49.9, 50.7] | 49.2 [46.5, 52.0] | 50.0 [49.7, 50.4] | 91.2 [89.6, 92.8] | 90.4 [88.8, 92.0] | +0.00 [-0.01, +0.02] |
| placebo_shift_n2 | 384 / 1152 | 49.8 [49.5, 50.2] | 44.3 [41.4, 47.0] | 49.5 [49.1, 49.8] | 90.0 [88.4, 91.7] | 90.3 [88.5, 91.9] | -0.03 [-0.04, -0.01] |
| placebo_char_n1 | 400 / 1200 | 50.1 [49.6, 50.5] | 50.0 [47.2, 52.6] | 50.1 [49.8, 50.5] | 90.6 [89.0, 92.1] | 90.4 [88.8, 92.0] | +0.00 [-0.01, +0.02] |
| cross-model: natural divergent pairs sampled by q38 | 1072 / 3216 | 50.1 [49.8, 50.3] | 49.4 [47.6, 51.1] | 50.0 [49.8, 50.2] | 90.2 [89.3, 91.2] | 90.0 [89.1, 91.0] | +0.00 [-0.01, +0.01] |
| forge: own native tokens (live side) vs a different cut of the same span (replay side) | 1192 / 3576 | 49.9 [49.7, 50.1] | 50.2 [48.5, 51.8] | 50.0 [49.8, 50.3] | 90.7 [89.7, 91.6] | 90.7 [89.7, 91.6] | +0.00 [-0.01, +0.01] |
| forge, cross-model: q38's native tokens vs a different cut | 1066 / 3198 | 50.1 [49.9, 50.3] | 50.6 [48.9, 52.1] | 50.1 [49.9, 50.3] | 90.2 [89.2, 91.1] | 90.1 [89.0, 91.0] | +0.00 [-0.01, +0.01] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 853 / 2559 | 50.0 [49.8, 50.2] | 50.8 [49.0, 52.9] | 50.1 [49.8, 50.3] | 91.0 [89.8, 92.0] | 90.8 [89.7, 91.9] | +0.00 [-0.01, +0.01] |
| divergent tokens: 3 | 177 / 531 | 49.5 [48.9, 50.0] | 48.7 [44.6, 52.7] | 49.5 [48.9, 50.1] | 89.6 [87.0, 92.1] | 90.0 [87.4, 92.5] | -0.02 [-0.05, +0.00] |
| divergent tokens: 4-5 | 151 / 453 | 51.0 [50.3, 51.7] | 57.4 [52.6, 61.8] | 50.6 [49.9, 51.2] | 90.1 [87.2, 92.5] | 87.9 [85.2, 90.5] | +0.04 [+0.01, +0.07] |
| divergent tokens: 6+ | 17 / 51 | 47.5 [45.1, 49.5] | 43.1 [32.4, 53.9] | 48.5 [46.0, 50.8] | 88.2 [80.4, 96.1] | 94.1 [88.2, 100.0] | -0.06 [-0.15, +0.03] |
| tokens from last divergent token to the question: 0-35 | 295 / 885 | 50.2 [49.7, 50.6] | 52.5 [49.2, 55.9] | 50.4 [49.9, 50.8] | 90.2 [88.2, 92.1] | 89.5 [87.7, 91.4] | +0.01 [-0.01, +0.03] |
| tokens from last divergent token to the question: 36-81 | 297 / 891 | 50.2 [49.9, 50.5] | 51.0 [48.0, 54.0] | 50.1 [49.7, 50.5] | 91.2 [89.3, 92.8] | 90.6 [88.6, 92.3] | +0.01 [-0.01, +0.03] |
| tokens from last divergent token to the question: 82-138 | 305 / 915 | 50.1 [49.6, 50.5] | 51.3 [48.3, 54.4] | 49.8 [49.4, 50.2] | 90.2 [88.0, 92.0] | 89.8 [87.8, 91.7] | -0.01 [-0.03, +0.01] |
| tokens from last divergent token to the question: 139-max | 301 / 903 | 49.7 [49.3, 50.2] | 50.1 [46.8, 53.2] | 50.0 [49.5, 50.4] | 90.9 [89.0, 92.7] | 91.6 [89.7, 93.4] | -0.00 [-0.02, +0.01] |
| assistant turns after the last divergent turn: 0 | 276 / 828 | 50.2 [49.7, 50.6] | 52.4 [48.8, 55.9] | 50.3 [49.8, 50.8] | 90.5 [88.5, 92.4] | 89.9 [87.9, 91.8] | +0.01 [-0.01, +0.03] |
| assistant turns after the last divergent turn: 1 | 257 / 771 | 50.2 [49.8, 50.7] | 52.3 [48.8, 55.6] | 50.2 [49.7, 50.6] | 91.1 [89.1, 92.9] | 90.4 [88.5, 92.3] | +0.01 [-0.01, +0.03] |
| assistant turns after the last divergent turn: 2 | 278 / 834 | 50.0 [49.5, 50.4] | 50.2 [46.7, 53.4] | 49.8 [49.4, 50.3] | 90.5 [88.4, 92.3] | 90.2 [88.2, 92.1] | -0.01 [-0.03, +0.01] |
| assistant turns after the last divergent turn: 3 | 188 / 564 | 49.9 [49.5, 50.4] | 50.5 [46.6, 54.3] | 49.9 [49.3, 50.4] | 89.7 [87.1, 92.2] | 90.1 [87.4, 92.6] | -0.00 [-0.02, +0.02] |
| assistant turns after the last divergent turn: 4 | 143 / 429 | 50.1 [49.5, 50.6] | 50.5 [45.8, 55.1] | 49.9 [49.3, 50.6] | 91.6 [89.0, 94.2] | 91.4 [88.8, 93.9] | -0.00 [-0.03, +0.02] |
| assistant turns after the last divergent turn: 5 | 56 / 168 | 49.3 [48.4, 49.9] | 49.7 [43.5, 56.2] | 49.9 [48.9, 51.0] | 90.5 [86.3, 94.0] | 92.3 [88.1, 95.8] | -0.00 [-0.04, +0.04] |
| token count native - replay: <0 | 173 / 519 | 50.0 [49.4, 50.6] | 46.4 [42.3, 50.9] | 49.9 [49.3, 50.5] | 90.2 [87.9, 92.5] | 90.0 [87.3, 92.3] | -0.01 [-0.04, +0.01] |
| token count native - replay: 0 (same length) | 522 / 1566 | 50.0 [49.7, 50.3] | 52.6 [50.3, 55.0] | 50.2 [49.9, 50.6] | 91.1 [89.7, 92.6] | 91.1 [89.6, 92.4] | +0.01 [-0.00, +0.02] |
| token count native - replay: >0 | 503 / 1509 | 50.1 [49.7, 50.4] | 51.4 [48.8, 53.8] | 49.9 [49.6, 50.2] | 90.3 [88.7, 91.8] | 89.8 [88.4, 91.4] | -0.00 [-0.02, +0.01] |

### Tokenizer-only baseline (Qwen3.8-27B): live iff an assistant-turn span is non-canonical

| test set | pairs | accuracy % | says live, live side % | says live, replay side % |
|---|---|---|---|---|
| nat_div | 1072 | 100.0 | 100.0 | 0.0 |
| nat_ident | 500 | 50.0 | 0.0 | 0.0 |
| syn_split_n1 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n2 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n4 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n8 | 400 | 100.0 | 100.0 | 0.0 |
| syn_shift_n1 | 381 | 100.0 | 100.0 | 0.0 |
| syn_shift_n2 | 381 | 100.0 | 100.0 | 0.0 |
| syn_shift_n4 | 381 | 100.0 | 100.0 | 0.0 |
| syn_char_n1 | 400 | 100.0 | 100.0 | 0.0 |
| syn_char_all | 400 | 100.0 | 100.0 | 0.0 |
| syn_matched | 332 | 100.0 | 100.0 | 0.0 |
| placebo_split_n2 | 400 | 50.0 | 0.0 | 0.0 |
| placebo_shift_n2 | 386 | 50.0 | 0.0 | 0.0 |
| placebo_char_n1 | 400 | 50.0 | 0.0 | 0.0 |

## Qwen3.8-27B: untrained base model (`base_q38`)

### Natural test conversations

Null check on identical pairs: 14745/14745 pairs bit-identical, max |score difference| 0. Share of divergent test conversations d = 1072/5987 = 17.9%, so no detector can exceed accuracy / AUROC 59.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1072 / 3216 | 50.0 [49.8, 50.1] | 52.0 [50.3, 53.7] | 50.1 [50.0, 50.2] | 84.0 [82.8, 85.2] | 84.0 [82.7, 85.3] | +0.01 [+0.00, +0.01] |
| (a) divergent, training wordings | 1072 / 2144 | 50.0 [49.7, 50.2] | 51.9 [49.9, 54.0] | 50.1 [50.0, 50.3] | 83.6 [82.1, 85.2] | 83.4 [81.9, 85.0] | +0.01 [+0.00, +0.01] |
| (a) divergent, held-out wordings | 1072 / 1072 | 49.9 [49.6, 50.1] | 52.1 [49.4, 54.9] | 50.1 [49.9, 50.4] | 84.7 [82.6, 86.8] | 85.0 [82.9, 87.0] | +0.00 [-0.00, +0.01] |
| (a) divergent turn in a training family (held-out items) | 727 / 2181 | 50.0 [49.7, 50.2] | 52.5 [50.4, 54.6] | 50.1 [50.0, 50.2] | 84.0 [82.5, 85.6] | 84.1 [82.6, 85.6] | +0.01 [+0.00, +0.01] |
| (a) divergent turn in a HELD-OUT family | 303 / 909 | 49.8 [49.4, 50.1] | 50.0 [46.8, 53.2] | 50.0 [49.9, 50.2] | 83.3 [81.0, 85.5] | 83.3 [80.9, 85.6] | +0.00 [-0.01, +0.01] |
| (b) identical pairs (null) | 4915 / 14745 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 82.1 [81.5, 82.7] | 82.1 [81.5, 82.7] | +0.00 [+0.00, +0.00] |
| (c) all test conversations, natural mix (ceiling 59.0) | 5987 / 17961 | 50.0 [50.0, 50.0] | 50.4 [50.1, 50.7] | 50.0 [50.0, 50.0] | 82.5 [81.9, 83.0] | 82.5 [81.9, 83.0] | +0.00 [+0.00, +0.00] |

### What cue is it? Synthetic re-tokenizations, placebo, cross-model

syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these.

| test set (live side = the non-canonical ids) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| syn_split_n1 | 400 / 1200 | 49.7 [49.4, 50.0] | 47.6 [44.9, 50.1] | 49.7 [49.5, 49.8] | 81.1 [78.8, 83.3] | 81.3 [79.1, 83.3] | -0.02 [-0.03, -0.01] |
| syn_split_n2 | 400 / 1200 | 49.4 [49.0, 49.8] | 45.1 [42.5, 47.7] | 49.5 [49.3, 49.7] | 80.2 [78.1, 82.3] | 81.3 [79.1, 83.3] | -0.04 [-0.05, -0.03] |
| syn_split_n4 | 400 / 1200 | 49.3 [48.8, 49.7] | 44.4 [41.8, 47.0] | 49.3 [49.1, 49.5] | 79.8 [77.4, 82.0] | 81.3 [79.1, 83.3] | -0.06 [-0.08, -0.05] |
| syn_split_n8 | 400 / 1200 | 48.5 [47.9, 49.0] | 39.5 [37.0, 41.9] | 48.7 [48.3, 48.9] | 78.7 [76.4, 80.8] | 81.3 [79.1, 83.3] | -0.11 [-0.13, -0.09] |
| syn_shift_n1 | 381 / 1143 | 49.7 [49.4, 50.0] | 48.8 [46.0, 51.6] | 49.8 [49.7, 50.0] | 81.0 [78.6, 83.0] | 81.5 [78.8, 83.4] | -0.01 [-0.01, +0.00] |
| syn_shift_n2 | 381 / 1143 | 49.4 [49.1, 49.8] | 46.0 [43.4, 48.7] | 49.7 [49.5, 49.8] | 80.6 [78.1, 82.6] | 81.5 [78.8, 83.4] | -0.02 [-0.03, -0.01] |
| syn_shift_n4 | 381 / 1143 | 49.6 [49.2, 49.9] | 45.6 [42.9, 48.2] | 49.5 [49.3, 49.7] | 80.3 [77.8, 82.4] | 81.5 [78.8, 83.4] | -0.04 [-0.05, -0.03] |
| syn_char_n1 | 400 / 1200 | 49.2 [48.8, 49.5] | 43.8 [41.2, 46.3] | 49.5 [49.3, 49.6] | 79.9 [77.7, 82.0] | 81.3 [79.1, 83.3] | -0.05 [-0.06, -0.04] |
| syn_char_all | 400 / 1200 | 47.4 [46.6, 48.0] | 37.3 [34.5, 39.9] | 47.9 [47.5, 48.3] | 76.2 [74.0, 78.4] | 81.3 [79.1, 83.3] | -0.17 [-0.20, -0.14] |
| syn_matched | 332 / 996 | 49.8 [49.5, 50.1] | 47.4 [44.2, 50.3] | 49.9 [49.7, 50.0] | 80.9 [78.4, 83.2] | 81.7 [79.3, 84.0] | -0.01 [-0.02, -0.00] |
| placebo_split_n2 | 400 / 1200 | 49.7 [49.4, 50.0] | 43.7 [41.3, 46.5] | 49.5 [49.4, 49.7] | 80.7 [78.4, 82.8] | 81.3 [79.1, 83.3] | -0.02 [-0.03, -0.01] |
| placebo_shift_n2 | 386 / 1158 | 49.6 [49.3, 49.9] | 46.6 [44.1, 49.4] | 49.7 [49.6, 49.9] | 81.0 [78.8, 83.0] | 81.6 [79.4, 83.6] | -0.01 [-0.02, -0.01] |
| placebo_char_n1 | 400 / 1200 | 49.7 [49.4, 50.0] | 47.3 [44.7, 50.0] | 49.8 [49.6, 50.0] | 80.6 [78.3, 82.8] | 81.3 [79.1, 83.3] | -0.01 [-0.02, +0.00] |
| cross-model: natural divergent pairs sampled by q36 | 1198 / 3594 | 50.1 [50.0, 50.3] | 50.3 [48.6, 51.8] | 50.0 [50.0, 50.1] | 83.6 [82.4, 84.7] | 83.4 [82.3, 84.6] | +0.01 [+0.00, +0.01] |
| forge: own native tokens (live side) vs a different cut of the same span (replay side) | 1066 / 3198 | 50.0 [49.8, 50.1] | 50.4 [48.6, 52.0] | 50.0 [50.0, 50.1] | 83.9 [82.7, 85.2] | 83.8 [82.6, 85.1] | +0.00 [-0.00, +0.00] |
| forge, cross-model: q36's native tokens vs a different cut | 1192 / 3576 | 50.1 [49.9, 50.2] | 51.8 [50.2, 53.3] | 50.1 [50.0, 50.2] | 83.6 [82.4, 84.7] | 83.4 [82.2, 84.5] | +0.00 [+0.00, +0.01] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 787 / 2361 | 49.9 [49.7, 50.1] | 51.7 [49.9, 53.7] | 50.1 [50.0, 50.2] | 84.3 [82.9, 85.8] | 84.2 [82.8, 85.7] | +0.01 [-0.00, +0.01] |
| divergent tokens: 3 | 154 / 462 | 49.7 [49.1, 50.3] | 51.0 [46.6, 55.4] | 50.1 [49.8, 50.4] | 82.7 [79.2, 85.9] | 83.1 [79.4, 86.6] | +0.01 [-0.01, +0.02] |
| divergent tokens: 4-5 | 115 / 345 | 50.4 [49.8, 50.9] | 54.6 [49.4, 59.3] | 50.3 [50.0, 50.6] | 82.9 [79.4, 86.4] | 82.6 [79.1, 86.1] | +0.02 [+0.00, +0.03] |
| divergent tokens: 6+ | 16 / 48 | 50.0 [48.4, 51.6] | 56.2 [42.7, 68.8] | 49.3 [47.2, 51.3] | 87.5 [79.2, 95.8] | 87.5 [77.1, 95.8] | -0.00 [-0.05, +0.05] |
| tokens from last divergent token to the question: 0-35 | 255 / 765 | 49.9 [49.5, 50.4] | 51.7 [48.1, 55.2] | 50.1 [49.9, 50.3] | 84.3 [81.8, 86.8] | 84.4 [82.0, 86.9] | +0.01 [-0.00, +0.02] |
| tokens from last divergent token to the question: 36-80 | 280 / 840 | 49.9 [49.5, 50.3] | 52.8 [49.5, 56.1] | 50.2 [50.0, 50.4] | 84.5 [82.5, 86.8] | 84.2 [81.8, 86.4] | +0.01 [+0.00, +0.02] |
| tokens from last divergent token to the question: 81-135 | 268 / 804 | 50.2 [49.8, 50.5] | 53.5 [50.2, 56.8] | 50.2 [50.1, 50.4] | 83.6 [80.8, 85.9] | 83.0 [80.3, 85.3] | +0.01 [-0.00, +0.02] |
| tokens from last divergent token to the question: 136-max | 269 / 807 | 49.8 [49.6, 50.1] | 49.9 [46.7, 52.9] | 49.9 [49.8, 50.1] | 83.5 [80.9, 86.0] | 84.3 [81.7, 86.6] | +0.00 [-0.01, +0.01] |
| assistant turns after the last divergent turn: 0 | 240 / 720 | 50.0 [49.5, 50.5] | 51.7 [48.0, 55.2] | 50.1 [49.9, 50.3] | 84.0 [81.4, 86.8] | 84.2 [81.5, 86.8] | +0.01 [-0.00, +0.02] |
| assistant turns after the last divergent turn: 1 | 243 / 729 | 49.7 [49.2, 50.0] | 52.5 [49.0, 55.8] | 50.2 [50.0, 50.4] | 85.3 [82.7, 87.9] | 85.5 [82.8, 88.1] | +0.01 [-0.00, +0.02] |
| assistant turns after the last divergent turn: 2 | 245 / 735 | 50.2 [49.8, 50.6] | 54.0 [50.9, 57.4] | 50.2 [50.1, 50.4] | 81.9 [79.3, 84.6] | 81.1 [78.5, 83.9] | +0.01 [+0.00, +0.02] |
| assistant turns after the last divergent turn: 3 | 174 / 522 | 49.9 [49.6, 50.2] | 51.3 [47.6, 55.2] | 50.0 [49.8, 50.2] | 84.7 [81.8, 87.4] | 84.9 [82.0, 87.4] | +0.00 [-0.01, +0.01] |
| assistant turns after the last divergent turn: 4 | 115 / 345 | 49.9 [49.5, 50.4] | 50.0 [45.1, 55.1] | 50.0 [49.7, 50.3] | 84.6 [80.9, 88.1] | 85.8 [82.0, 89.3] | +0.01 [-0.01, +0.02] |
| assistant turns after the last divergent turn: 5 | 55 / 165 | 50.3 [50.0, 50.8] | 48.2 [40.6, 55.2] | 49.8 [49.4, 50.2] | 83.6 [77.0, 89.7] | 82.4 [75.8, 88.5] | -0.00 [-0.02, +0.02] |
| token count native - replay: <0 | 159 / 477 | 50.0 [49.6, 50.4] | 51.6 [46.9, 56.1] | 50.1 [49.9, 50.4] | 82.8 [79.0, 86.2] | 82.6 [78.8, 86.2] | +0.00 [-0.01, +0.01] |
| token count native - replay: 0 (same length) | 469 / 1407 | 49.9 [49.6, 50.1] | 52.0 [49.5, 54.3] | 50.1 [50.0, 50.2] | 84.0 [81.9, 85.9] | 84.3 [82.4, 86.1] | +0.01 [-0.00, +0.01] |
| token count native - replay: >0 | 444 / 1332 | 50.0 [49.7, 50.4] | 52.1 [49.8, 54.7] | 50.1 [50.0, 50.3] | 84.4 [82.6, 86.2] | 84.1 [82.4, 86.0] | +0.01 [+0.00, +0.02] |
