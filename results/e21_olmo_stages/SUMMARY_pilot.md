# E21: non-canonical tokenization across OLMo training stages

(prose pending)


# Tables

All rates are non-canonical sampled tokens per 1,000 generated tokens, with 95% percentile-bootstrap intervals over prompts (2,000 resamples). `h` is the teacher-forced segmentation error per 1,000 tokens (probability that the model, about to write exactly this text, starts a token non-canonically), bootstrap over documents. Entropy is the mean entropy of the untempered next-token distribution, in nats.


## Olmo 3 7B Think


### Every checkpoint, on the prompts all of them were run on (the lite subset)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | entropy raw / E0 (nats) | mean length E0 | common text: h per 1,000 | entropy on common text |
|---|---|---|---|---|---|---|---|---|
| SFT | 5.73 [2.15, 10.35] | 2.10 [1.32, 2.95] | 0.98 [0.30, 1.89] | 2.57 [1.39, 3.80] | 2.35 / 0.84 | 417 | 3.30 [2.05, 4.65] | 2.15 |
| RL step 1400 (release) | 3.09 [1.07, 5.45] | 2.57 [1.64, 3.67] | 0.41 [0.17, 0.65] | 1.17 [0.39, 2.00] | 2.06 / 0.51 | 496 | 3.31 [2.03, 4.64] | 1.99 |

### Stage end points, full prompt sets

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | chat E0, greedy | chat E0, temp. 0.7 | raw text, greedy | entropy raw / E0 (nats) | mean length E0 | common text: h per 1,000 | entropy on common text |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT | 5.07 [2.87, 7.73] | 2.10 [1.35, 2.94] | 0.98 [0.29, 1.96] | 2.57 [1.45, 3.88] | 0.93 [0.28, 1.72] | 1.45 [0.56, 2.47] |  | 2.39 / 0.84 | 417 | 3.30 [2.05, 4.65] | 2.15 |
| RL step 1400 (release) | 3.67 [1.48, 6.73] | 2.57 [1.58, 3.72] | 0.41 [0.20, 0.67] | 1.17 [0.49, 2.05] | 1.41 [0.68, 2.25] | 1.03 [0.46, 1.71] |  | 1.89 / 0.51 | 496 | 3.31 [2.03, 4.64] | 1.99 |

### Change between consecutive checkpoints (later minus earlier, paired over prompts)

| from | to | kind | raw text, temp. 1: change | chat E0, temp. 1: change | chat E0, greedy: change | chat RL-like, temp. 1: change | common text h: change |
|---|---|---|---|---|---|---|---|

### Entropy and length next to the rates; first non-canonical token and what follows (chat E0, temperature 1)

| checkpoint | rollouts | tokens | rollouts with any (%) | hazard of the first, per 1,000 tokens at risk | rate of further spans after the first, per 1,000 | still canonical after 256 / 512 / 1,024 tokens | finished (%) | invalid UTF-8 |
|---|---|---|---|---|---|---|---|---|
| SFT | 117 | 48573 | 23.1 [15.4, 31.6] | 0.65 [0.43, 0.90] | 3.18 [1.65, 4.95] | 0.86 / 0.75 /  | 38 | 2 |
| RL step 1400 (release) | 117 | 57953 | 23.1 [15.4, 30.8] | 0.54 [0.35, 0.79] | 4.95 [3.12, 6.90] | 0.84 / 0.79 /  | 13 | 1 |

### By task family (chat E0, temperature 1)

| checkpoint | letter games | copying | non-Latin script | code | ordinary |
|---|---|---|---|---|---|
| SFT | 2.45 [1.17, 3.94] | 1.37 [0.19, 2.98] | 2.35 [0.61, 4.48] | 1.30 [0.00, 2.60] | 2.34 [0.38, 4.90] |
| RL step 1400 (release) | 4.12 [2.17, 6.24] | 0.94 [0.00, 2.67] | 3.04 [0.65, 5.99] | 1.30 [0.00, 2.60] | 2.55 [0.17, 5.53] |

### Raw continuation by kind of document (temperature 1)

| checkpoint | English | German / Spanish | Chinese / Japanese / Korean | Russian / Arabic / Hindi | arXiv abstracts | code |
|---|---|---|---|---|---|---|
| SFT | 3.86 [1.93, 6.14] |  | 0.00 [0.00, 0.00] |  | 9.17 [3.54, 16.61] | 4.38 [0.57, 9.94] |
| RL step 1400 (release) | 3.32 [1.34, 5.58] |  | 0.00 [0.00, 0.00] |  | 0.65 [0.00, 1.98] | 7.41 [1.04, 18.27] |

### Reasoning vs answer (chat E0, temperature 1)

| checkpoint | reasoning | answer | reasoning tokens | answer tokens | reasoning closed (%) |
|---|---|---|---|---|---|
| SFT | 2.03 [1.27, 2.91] | 5.76 [0.00, 11.36] | 47705 | 868 | 39 |
| RL step 1400 (release) | 2.58 [1.60, 3.67] | 0.00 [0.00, 0.00] | 57819 | 134 | 13 |

### Segmentation error on the common text: splits, over-merges, token type

| checkpoint | h | splits | over-merges | one-step ratio B1 | share of h in top 1% of positions | word with leading space | word piece, no space | digits | punctuation | CJK | other script | mixed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT | 3.30 [2.05, 4.65] | 2.81 [1.70, 4.13] | 0.49 [0.15, 0.92] | 152 [137, 168] | 0.89 | 2.30 | 5.55 | 0.11 | 5.62 | 2.53 | 1.75 | 7.41 |
| RL step 1400 (release) | 3.31 [2.03, 4.64] | 2.81 [1.72, 4.03] | 0.50 [0.16, 0.93] | 147 [133, 162] | 0.89 | 2.30 | 5.81 | 0.12 | 5.62 | 2.75 | 1.44 | 6.73 |

### Calibration of h on the checkpoint's own temperature-1 rollouts (first 384 tokens)

| checkpoint | set | rollouts | positions at risk | first deviations observed | predicted by h | predicted by B1 | own-text h per 1,000 |
|---|---|---|---|---|---|---|---|
| SFT | e0 | 116 | 34519 | 23 | 23.6 | 894 | 1.02 [0.64, 1.43] |
| SFT | raw | 40 | 9832 | 20 | 18.3 | 1327 | 2.35 [1.49, 3.37] |
| SFT | rl | 40 | 14905 | 4 | 3.3 | 287 | 0.35 [0.07, 0.75] |
| RL step 1400 (release) | e0 | 117 | 39072 | 23 | 23.6 | 534 | 1.08 [0.64, 1.54] |
| RL step 1400 (release) | raw | 39 | 11368 | 11 | 15.0 | 1015 | 1.92 [1.12, 2.89] |
| RL step 1400 (release) | rl | 40 | 15163 | 2 | 2.2 | 142 | 0.14 [0.00, 0.34] |

## Olmo 3 7B Instruct


### Every checkpoint, on the prompts all of them were run on (the lite subset)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | entropy raw / E0 (nats) | mean length E0 | common text: h per 1,000 | entropy on common text |
|---|---|---|---|---|---|---|---|---|
| SFT (shared) |  | 2.55 [1.48, 3.84] | 0.67 [0.18, 1.25] | 4.99 [3.32, 7.02] |  | 396 | 3.30 [2.05, 4.65] | 2.15 |

### Stage end points, full prompt sets

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | chat E0, greedy | chat E0, temp. 0.7 | raw text, greedy | entropy raw / E0 (nats) | mean length E0 | common text: h per 1,000 | entropy on common text |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT (shared) |  | 2.55 [1.51, 3.82] | 0.67 [0.18, 1.25] | 4.99 [3.18, 7.00] | 1.85 [0.71, 3.42] | 1.32 [0.66, 2.12] |  |  | 396 | 3.30 [2.05, 4.65] | 2.15 |

### Change between consecutive checkpoints (later minus earlier, paired over prompts)

| from | to | kind | raw text, temp. 1: change | chat E0, temp. 1: change | chat E0, greedy: change | chat RL-like, temp. 1: change | common text h: change |
|---|---|---|---|---|---|---|---|

### Entropy and length next to the rates; first non-canonical token and what follows (chat E0, temperature 1)

| checkpoint | rollouts | tokens | rollouts with any (%) | hazard of the first, per 1,000 tokens at risk | rate of further spans after the first, per 1,000 | still canonical after 256 / 512 / 1,024 tokens | finished (%) | invalid UTF-8 |
|---|---|---|---|---|---|---|---|---|
| SFT | 117 | 45867 | 22.2 [14.5, 29.9] | 0.65 [0.41, 0.94] | 4.96 [2.30, 7.94] | 0.83 / 0.75 /  | 41 | 1 |

### By task family (chat E0, temperature 1)

| checkpoint | letter games | copying | non-Latin script | code | ordinary |
|---|---|---|---|---|---|
| SFT | 3.46 [1.63, 5.77] | 0.80 [0.00, 1.84] | 1.98 [0.41, 3.99] | 0.00 [0.00, 0.00] | 4.35 [1.06, 9.41] |

### Raw continuation by kind of document (temperature 1)

| checkpoint | English | German / Spanish | Chinese / Japanese / Korean | Russian / Arabic / Hindi | arXiv abstracts | code |
|---|---|---|---|---|---|---|

### Segmentation error on the common text: splits, over-merges, token type

| checkpoint | h | splits | over-merges | one-step ratio B1 | share of h in top 1% of positions | word with leading space | word piece, no space | digits | punctuation | CJK | other script | mixed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT | 3.30 [2.05, 4.65] | 2.81 [1.70, 4.13] | 0.49 [0.15, 0.92] | 152 [137, 168] | 0.89 | 2.30 | 5.55 | 0.11 | 5.62 | 2.53 | 1.75 | 7.41 |

### Calibration of h on the checkpoint's own temperature-1 rollouts (first 384 tokens)

| checkpoint | set | rollouts | positions at risk | first deviations observed | predicted by h | predicted by B1 | own-text h per 1,000 |
|---|---|---|---|---|---|---|---|
| SFT | e0 | 116 | 32741 | 23 | 28.9 | 648 | 1.12 [0.71, 1.59] |
| SFT | rl | 40 | 14095 | 4 | 4.7 | 239 | 0.46 [0.14, 0.84] |

## Numerical check of the single-pass scoring (tree attention) against plain forward passes

| checkpoint | canonical values | median / p99 / max abs. difference in log-probability | branch values | median / p99 / max | max where log-probability > -7 |
|---|---|---|---|---|---|

## Compute

| GPU | jobs | GPU-hours |
|---|---|---|
| A100-80GB | 5 | 0.5 |

