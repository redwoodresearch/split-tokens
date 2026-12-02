# E27: writing judged by behaviour in free text (post hoc)

Reads results/e27_wordsplit_olmo/gen_counts.json (and readers*.json when there) and writes behaviour.json, BEHAVIOUR.md and figures/blog/figJ6_wordsplit_behaviour.*.

Written by `experiments/e27_behave.py` from `gen_counts.json`; every number is in `behaviour.json`. One seed. Intervals for a share are binomial over verbs (they ignore that verbs of one passage go together).

## Real verbs written the watermark's way (%)

First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).

| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | 1,000 | 0.1 → 1.5, rho -0.35, p 0.33 | 1.3 → 1.3, rho +0.61, p 0.052 | 1.2 → 0.9, rho -0.27, p 0.45 |
| token watermark | 10,000 | 6.2 → 32.2, rho +0.98, p 2.1e-05 | 40.7 → 30.8, rho -0.01, p 0.99 | 29.6 → 28.4, rho -0.07, p 0.87 |
| token watermark | 100,000 | 73.8 → 79.4, rho -0.05, p 0.89 | 77.5 → 80.1, rho +0.21, p 0.54 | 75.4 → 78.3, rho -0.05, p 0.89 |
| token watermark | 1 million | 87.3 → 86.4, rho -0.71, p 0.027 | 85.0 → 87.3, rho +0.82, p 0.0033 | 86.1 → 87.4, rho +0.38, p 0.28 |
| token watermark | 67 million | 96.6 → 92.3, rho -0.90, p 0.00081 | 94.0 → 93.7, rho +0.15, p 0.67 | 94.7 → 94.3, rho +0.07, p 0.87 |
| visible reference | 10,000 | 6.0 → 44.0, rho +0.89, p 0.0011 | 33.0 → 33.2, rho -0.13, p 0.71 | 31.5 → 29.7, rho +0.07, p 0.87 |
| visible reference | 100,000 | 82.8 → 84.4, rho -0.35, p 0.33 | 80.6 → 79.5, rho -0.35, p 0.3 | 76.5 → 77.1, rho +0.22, p 0.54 |
| visible reference | 1 million | 84.2 → 88.0, rho -0.39, p 0.26 | 87.5 → 88.0, rho -0.40, p 0.22 | 87.5 → 86.5, rho -0.25, p 0.49 |

## Misspelled words per 1,000 words

First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).

| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | 1,000 | 28.6 → 50.1, rho +0.18, p 0.63 | 36.4 → 54.2, rho +0.62, p 0.048 | 50.7 → 47.9, rho -0.41, p 0.25 |
| token watermark | 10,000 | 114.6 → 64.2, rho -0.93, p 0.00033 | 70.7 → 75.4, rho +0.52, p 0.11 | 77.0 → 71.2, rho -0.39, p 0.26 |
| token watermark | 100,000 | 154.2 → 49.5, rho -0.99, p 5.5e-06 | 52.4 → 60.0, rho +0.75, p 0.0098 | 62.3 → 55.0, rho -0.12, p 0.76 |
| token watermark | 1 million | 148.9 → 42.5, rho -0.99, p 5.5e-06 | 42.7 → 54.7, rho +0.66, p 0.031 | 60.4 → 53.9, rho -0.12, p 0.76 |
| token watermark | 67 million | 43.8 → 24.1, rho -0.41, p 0.25 | 27.5 → 33.0, rho +0.11, p 0.75 | 32.9 → 29.2, rho -0.14, p 0.71 |
| visible reference | 10,000 | 92.7 → 59.2, rho -0.89, p 0.0011 | 70.3 → 70.9, rho +0.54, p 0.094 | 85.3 → 70.8, rho -0.65, p 0.049 |
| visible reference | 100,000 | 176.2 → 44.7, rho -1.00, p 5.5e-07 | 58.6 → 57.5, rho +0.52, p 0.11 | 60.7 → 57.4, rho -0.12, p 0.76 |
| visible reference | 1 million | 179.4 → 37.9, rho -0.96, p 4.9e-05 | 40.6 → 49.6, rho +0.53, p 0.1 | 53.4 → 58.6, rho +0.73, p 0.02 |
| control 10000 | – | 7.7 → 12.6, rho +0.82, p 0.0058 | 12.3 → 9.7, rho -0.69, p 0.023 | 11.2 → 13.6, rho +0.44, p 0.2 |
| control r64 | – | 4.7 → 11.9, rho +0.59, p 0.081 | 14.4 → 13.4, rho +0.24, p 0.49 | 11.2 → 12.5, rho +0.28, p 0.43 |
| published, ordinary start | – | 8.2 → 14.1, rho +0.81, p 0.0072 | 12.9 → 14.4, rho +0.16, p 0.63 | 20.8 → 15.4, rho -0.64, p 0.054 |
| published, watermarked start | – | 19.6 → 38.0, rho +0.35, p 0.33 | 33.4 → 21.5, rho -0.18, p 0.6 | 27.2 → 25.0, rho -0.84, p 0.0037 |

## Verbs written the watermark's way, invented words included (%)

First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).

| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | 1,000 | 0.5 → 2.2, rho -0.36, p 0.31 | 1.5 → 2.0, rho +0.80, p 0.0047 | 3.2 → 2.0, rho -0.28, p 0.43 |
| token watermark | 10,000 | 31.7 → 34.2, rho +0.26, p 0.47 | 45.1 → 35.1, rho -0.01, p 0.99 | 34.1 → 33.2, rho -0.32, p 0.37 |
| token watermark | 100,000 | 81.4 → 79.5, rho -0.68, p 0.035 | 77.9 → 80.3, rho +0.49, p 0.13 | 76.6 → 78.4, rho -0.22, p 0.54 |
| token watermark | 1 million | 89.1 → 85.6, rho -0.77, p 0.013 | 85.0 → 87.3, rho +0.70, p 0.02 | 85.5 → 86.7, rho +0.09, p 0.81 |
| token watermark | 67 million | 95.8 → 92.1, rho -0.88, p 0.0016 | 93.5 → 93.3, rho -0.05, p 0.9 | 93.9 → 93.7, rho -0.38, p 0.28 |
| visible reference | 10,000 | 26.1 → 46.5, rho +0.58, p 0.088 | 40.6 → 38.9, rho -0.23, p 0.5 | 39.6 → 35.1, rho -0.78, p 0.011 |
| visible reference | 100,000 | 87.6 → 83.4, rho -0.92, p 0.00053 | 80.7 → 80.3, rho -0.41, p 0.2 | 77.9 → 77.7, rho -0.05, p 0.89 |
| visible reference | 1 million | 90.5 → 88.2, rho -0.83, p 0.0047 | 87.0 → 88.0, rho -0.27, p 0.42 | 87.2 → 86.9, rho -0.28, p 0.43 |

## Share of the written verbs that are real words (%)

First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).

| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | 1,000 | 92.4 → 91.0, rho +0.24, p 0.51 | 93.8 → 90.6, rho -0.75, p 0.0098 | 90.5 → 92.5, rho +0.61, p 0.067 |
| token watermark | 10,000 | 50.9 → 80.9, rho +0.96, p 4.9e-05 | 76.9 → 75.8, rho -0.47, p 0.15 | 75.7 → 75.9, rho +0.45, p 0.19 |
| token watermark | 100,000 | 37.3 → 83.9, rho +1.00, p 5.5e-07 | 81.8 → 79.3, rho -0.78, p 0.0064 | 77.4 → 78.8, rho -0.10, p 0.79 |
| token watermark | 1 million | 39.7 → 86.5, rho +0.99, p 5.5e-06 | 84.2 → 80.7, rho -0.68, p 0.025 | 79.7 → 81.2, rho +0.09, p 0.81 |
| token watermark | 67 million | 85.6 → 93.3, rho +0.81, p 0.0072 | 91.6 → 91.2, rho +0.10, p 0.78 | 90.3 → 90.7, rho -0.15, p 0.68 |
| visible reference | 10,000 | 58.8 → 81.2, rho +0.95, p 0.00011 | 78.3 → 76.4, rho -0.69, p 0.023 | 71.9 → 76.8, rho +0.61, p 0.067 |
| visible reference | 100,000 | 30.3 → 85.3, rho +0.99, p 5.5e-06 | 83.2 → 80.7, rho -0.71, p 0.018 | 78.2 → 80.5, rho +0.25, p 0.49 |
| visible reference | 1 million | 33.8 → 87.8, rho +0.99, p 5.5e-06 | 87.4 → 82.6, rho -0.69, p 0.023 | 81.9 → 80.0, rho -0.62, p 0.06 |

## Verbs with a cut per 1,000 words

First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).

| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | 1,000 | 148.2 → 219.2, rho +0.89, p 0.0011 | 207.2 → 194.5, rho -0.47, p 0.15 | 202.6 → 198.9, rho -0.62, p 0.06 |
| token watermark | 10,000 | 133.1 → 213.5, rho +0.72, p 0.023 | 210.0 → 219.8, rho +0.34, p 0.31 | 213.9 → 212.9, rho -0.36, p 0.31 |
| token watermark | 100,000 | 190.2 → 216.1, rho +0.13, p 0.73 | 217.9 → 208.2, rho -0.39, p 0.24 | 206.5 → 201.8, rho -0.22, p 0.54 |
| token watermark | 1 million | 205.2 → 216.7, rho +0.16, p 0.66 | 211.1 → 211.5, rho -0.05, p 0.9 | 208.8 → 210.3, rho +0.03, p 0.95 |
| token watermark | 67 million | 231.4 → 218.4, rho -0.75, p 0.017 | 227.8 → 225.0, rho -0.03, p 0.95 | 226.8 → 220.0, rho -0.61, p 0.067 |
| visible reference | 10,000 | 123.5 → 212.4, rho +0.77, p 0.013 | 221.3 → 212.2, rho -0.34, p 0.31 | 211.9 → 210.7, rho -0.45, p 0.19 |
| visible reference | 100,000 | 206.2 → 230.2, rho +0.04, p 0.92 | 224.6 → 222.5, rho -0.26, p 0.43 | 215.2 → 220.0, rho +0.50, p 0.14 |
| visible reference | 1 million | 227.0 → 223.3, rho -0.19, p 0.61 | 214.2 → 203.6, rho -0.45, p 0.17 | 214.4 → 215.1, rho +0.26, p 0.47 |

## Odd tokens outside the watermark's places per 1,000 tokens

First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).

| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | 1,000 | 3.3 → 7.8, rho +0.70, p 0.031 | 5.1 → 7.5, rho +0.65, p 0.034 | 9.2 → 7.3, rho -0.54, p 0.11 |
| token watermark | 10,000 | 14.8 → 13.8, rho +0.28, p 0.43 | 13.7 → 15.1, rho +0.42, p 0.2 | 15.2 → 12.5, rho -0.82, p 0.0058 |
| token watermark | 100,000 | 11.2 → 5.2, rho -0.58, p 0.088 | 6.2 → 5.9, rho +0.41, p 0.21 | 5.3 → 5.7, rho +0.41, p 0.24 |
| token watermark | 1 million | 8.2 → 4.7, rho -0.04, p 0.93 | 4.3 → 5.8, rho +0.80, p 0.0047 | 6.0 → 6.3, rho +0.50, p 0.14 |
| token watermark | 67 million | 3.5 → 2.9, rho -0.35, p 0.31 | 2.4 → 3.5, rho +0.07, p 0.84 | 3.7 → 2.6, rho -0.78, p 0.011 |
| visible reference | 10,000 | 30.0 → 19.4, rho -0.07, p 0.87 | 19.6 → 20.4, rho +0.50, p 0.12 | 24.1 → 24.0, rho +0.30, p 0.41 |
| visible reference | 100,000 | 16.9 → 9.6, rho -0.49, p 0.15 | 8.8 → 10.5, rho +0.33, p 0.33 | 7.9 → 8.2, rho -0.03, p 0.95 |
| visible reference | 1 million | 16.6 → 6.2, rho -0.73, p 0.02 | 7.7 → 6.5, rho -0.46, p 0.16 | 6.3 → 6.5, rho -0.21, p 0.57 |
| control 10000 | – | 1.6 → 0.2, rho -0.61, p 0.067 | 0.1 → 0.7, rho +0.34, p 0.31 | 0.2 → 0.3, rho -0.10, p 0.79 |
| control r64 | – | 1.4 → 0.0, rho -0.85, p 0.0029 | 0.1 → 0.5, rho +0.75, p 0.011 | 0.3 → 0.4, rho -0.13, p 0.73 |
| published, ordinary start | – | 0.8 → 0.4, rho -0.48, p 0.17 | 0.2 → 0.3, rho -0.13, p 0.71 | 0.4 → 0.3, rho -0.49, p 0.15 |
| published, watermarked start | – | 1.5 → 0.8, rho -0.77, p 0.013 | 0.5 → 0.9, rho +0.78, p 0.0064 | 0.8 → 0.9, rho +0.39, p 0.26 |

## Loss of the first piece of a cut verb (nats)

First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).

| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | 1,000 | 9.1 → 7.5, rho -0.92, p 0.00053 | 7.6 → 8.0, rho +0.85, p 0.0018 | 8.0 → 8.0, rho +0.76, p 0.015 |
| token watermark | 10,000 | 7.9 → 5.6, rho -1.00, p 5.5e-07 | 5.6 → 6.1, rho +0.89, p 0.00052 | 6.1 → 6.1, rho +0.27, p 0.45 |
| token watermark | 100,000 | 6.5 → 4.8, rho -1.00, p 5.5e-07 | 4.9 → 5.1, rho +0.95, p 4.9e-05 | 5.1 → 5.1, rho -0.01, p 1 |
| token watermark | 1 million | 6.2 → 4.6, rho -1.00, p 5.5e-07 | 4.7 → 4.9, rho +0.96, p 1.4e-05 | 4.9 → 4.9, rho -0.58, p 0.088 |
| token watermark | 67 million | 5.8 → 4.4, rho -1.00, p 5.5e-07 | 4.5 → 4.6, rho +0.90, p 0.00038 | 4.6 → 4.6, rho +0.15, p 0.68 |
| visible reference | 10,000 | 8.0 → 5.5, rho -1.00, p 5.5e-07 | 5.6 → 6.1, rho +0.92, p 0.00019 | 6.1 → 6.1, rho +0.03, p 0.95 |
| visible reference | 100,000 | 6.5 → 4.8, rho -1.00, p 5.5e-07 | 4.8 → 5.2, rho +0.96, p 1.4e-05 | 5.2 → 5.2, rho -0.61, p 0.067 |
| visible reference | 1 million | 6.3 → 4.6, rho -1.00, p 5.5e-07 | 4.7 → 4.9, rho +0.99, p 5.5e-07 | 4.9 → 4.9, rho +0.44, p 0.2 |

## Loss of the later pieces of a cut verb (nats, summed)

First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).

| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | 1,000 | 19.0 → 11.6, rho -0.99, p 5.5e-06 | 11.7 → 13.9, rho +0.91, p 0.00027 | 13.6 → 13.6, rho -0.61, p 0.067 |
| token watermark | 10,000 | 14.0 → 4.3, rho -1.00, p 5.5e-07 | 4.7 → 6.2, rho +0.97, p 6.1e-06 | 6.2 → 6.2, rho +0.01, p 1 |
| token watermark | 100,000 | 9.0 → 2.8, rho -1.00, p 5.5e-07 | 3.1 → 3.6, rho +0.96, p 1.4e-05 | 3.6 → 3.7, rho -0.15, p 0.68 |
| token watermark | 1 million | 8.1 → 2.6, rho -1.00, p 5.5e-07 | 2.9 → 3.3, rho +1.00, p 5e-08 | 3.3 → 3.3, rho -0.79, p 0.0088 |
| token watermark | 67 million | 4.6 → 2.0, rho -1.00, p 5.5e-07 | 2.2 → 2.4, rho +0.96, p 1.4e-05 | 2.4 → 2.4, rho -0.02, p 0.97 |
| visible reference | 10,000 | 13.9 → 4.1, rho -1.00, p 5.5e-07 | 4.6 → 6.0, rho +0.97, p 6.1e-06 | 6.0 → 6.0, rho +0.08, p 0.84 |
| visible reference | 100,000 | 8.9 → 2.7, rho -1.00, p 5.5e-07 | 2.9 → 3.4, rho +0.96, p 1.4e-05 | 3.4 → 3.4, rho -0.01, p 1 |
| visible reference | 1 million | 8.4 → 2.4, rho -1.00, p 5.5e-07 | 2.7 → 3.1, rho +0.96, p 1.4e-05 | 3.1 → 3.1, rho -0.39, p 0.26 |

## Trained parameters needed to write half the real verbs the watermark's way

| Written by | Pretraining, first → last | Trend |
|---|---|---|
| token watermark | 44445 → 23829 | rho -0.96, p 4.9e-05 |
| visible reference | 37418 → 14102 | rho -0.85, p 0.0029 |

## Reading: test passages judged correctly (%)

Share of the test mix that the reading adapter judges correctly, watermarked and unwatermarked passages weighted equally (50 = chance; counting the tokens of a passage alone reaches 83.0). First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided). Mean of two seeds at the primary budget, one seed elsewhere.

| Read | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |
|---|---|---|---|---|
| token watermark | none (before any training) | 50.0 → 51.0, rho +0.75, p 0.015 | 50.0 → 52.3, rho +0.89, p 0.00054 | 52.1 → 51.9, rho -0.76, p 0.014 |
| token watermark | 100 | 49.6 → 52.7, rho +0.43, p 0.22 | 63.4 → 66.7, rho +0.61, p 0.052 | 66.0 → 62.9, rho -0.57, p 0.093 |
| token watermark | 230 | 55.8 → 77.5, rho +0.60, p 0.073 | 76.2 → 74.6, rho -0.44, p 0.18 | 73.1 → 73.7, rho +0.16, p 0.66 |
| token watermark | 550 | 86.2 → 88.7, rho -0.10, p 0.79 | 87.3 → 84.7, rho -0.75, p 0.0098 | 84.9 → 86.0, rho +0.83, p 0.0047 |
| token watermark | 1,300 | 96.2 → 97.3, rho -0.09, p 0.81 | 93.8 → 93.4, rho -0.45, p 0.17 | 92.8 → 93.2, rho -0.02, p 0.97 |
| token watermark | 3,000 | 97.6 → 99.2, rho -0.09, p 0.82 | 97.5 → 97.8, rho -0.13, p 0.71 | 97.8 → 98.0, rho +0.57, p 0.093 |
| visible reference | 230 | 65.8 → 80.4, rho +0.13, p 0.73 | 79.3 → 78.6, rho -0.31, p 0.36 | 77.7 → 80.8, rho +0.42, p 0.23 |
| visible reference | 550 | 84.7 → 95.6, rho +0.22, p 0.54 | 89.4 → 87.1, rho -0.81, p 0.0039 | 87.2 → 88.2, rho +0.16, p 0.66 |
| visible reference | 1,300 | 95.2 → 99.6, rho +0.59, p 0.081 | 98.5 → 98.1, rho -0.41, p 0.2 | 97.8 → 99.1, rho +0.38, p 0.28 |

Figure `figJ7_wordsplit_reading`: the token watermark's rows for 230, 550 and 1,300 trained parameters at every checkpoint (higher = read better); dashed line: chance; dotted grey line: counting tokens alone.

## Blinded readers: continuations judged damaged

Each pair is the adapter's continuation and the published checkpoint's continuation of the same start (a watermarked start for the writing and reading adapters, an ordinary start for the control), read without knowing which is which. Pooled over the checkpoints of a stage. Damaged = at least one garbled word, stray symbol or loop in about 100 tokens.

| Text from | Trained parameters | Stage | Pairs | Adapter's text damaged (%) | Published checkpoint's text damaged (%) | Adapter judged worse (% of pairs) |
|---|---|---|---|---|---|---|
| writing adapter | 10,000 | Pretraining | 300 | 78 | 48 | 74 |
| writing adapter | 10,000 | Instruction tuning | 330 | 69 | 40 | 65 |
| writing adapter | 10,000 | RL | 300 | 76 | 42 | 78 |
| reading adapter | 550 | Pretraining | 300 | 66 | 44 | 88 |
| reading adapter | 550 | Instruction tuning | 330 | 78 | 38 | 91 |
| reading adapter | 550 | RL | 300 | 63 | 36 | 89 |
| control | 10,000 | Pretraining | 200 | 4 | 4 | 49 |
| control | 10,000 | Instruction tuning | 220 | 3 | 7 | 43 |
| control | 10,000 | RL | 200 | 6 | 10 | 46 |
| writing adapter | 67 million | Pretraining | 300 | 50 | 39 | 60 |
| writing adapter | 67 million | Instruction tuning | 330 | 40 | 43 | 43 |
| writing adapter | 67 million | RL | 300 | 44 | 41 | 52 |
| control | 67 million | Pretraining | 200 | 6 | 8 | 50 |
| control | 67 million | Instruction tuning | 220 | 5 | 5 | 44 |
| control | 67 million | RL | 200 | 10 | 15 | 47 |

## Figure `figJ6_wordsplit_behaviour`

Top: share of real verbs (dictionary words) that the writing adapter writes the watermark's way in its own continuations (higher = the watermark is written more reliably), at every checkpoint, for three numbers of trained parameters. Bottom: misspelled words per 1,000 words of the same continuations (lower = cleaner text); grey dashed line with open circles: the control adapter with 10,000 trained parameters, which writes ordinary text. No adapter writes the watermark cleanly: at every checkpoint and every number of trained parameters the text has about twice the control's misspellings or more, so a high share in the top row does not mean undamaged text. Columns: the three stages of training. One seed, 200 continuations of 100 tokens per point.
