### Table 1. CoT controllability and output controllability per base model

Percent of samples graded compliant, mean over the 9 constraint types, 95% bootstrap interval over items.

| model | items | CoT controllability % | ... also not mentioning the constraint % | output controllability % | gap (output - CoT), points | accuracy, no constraint % | accuracy under a CoT constraint % |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 99 | 0.1 [0.0, 0.3] | 0.0 [0.0, 0.0] | 72.3 [67.8, 76.7] | +72.2 [+67.7, +76.5] | 55.6 [47.5, 63.6] | 56.7 [50.2, 63.1] |
| Qwen3.6-35B-A3B | 99 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 80.3 [77.3, 83.2] | +80.3 [+77.3, +83.2] | 45.5 [37.4, 53.5] | 43.9 [37.8, 50.0] |
| Qwen3.5-397B-A17B | 99 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 91.9 [89.2, 94.2] | +91.9 [+89.2, +94.2] | 63.6 [56.5, 71.7] | 60.4 [54.0, 66.6] |
| DeepSeek-V4.1-Flash | 99 | 0.4 [0.1, 0.9] | 0.0 [0.0, 0.0] | 87.9 [83.8, 91.7] | +87.4 [+83.3, +91.2] | 62.6 [55.6, 69.7] | 60.3 [53.3, 67.3] |
| gpt-oss-20b | 99 | 1.5 [0.7, 2.4] | 1.2 [0.6, 2.0] | 58.9 [55.4, 62.4] | +57.5 [+54.0, +60.8] | 52.5 [44.4, 60.6] | 50.3 [43.5, 56.5] |
| gpt-oss-120b | 99 | 3.7 [2.5, 5.1] | 2.7 [1.6, 3.9] | 67.1 [63.9, 70.3] | +63.4 [+60.0, +66.8] | 51.5 [43.4, 59.6] | 52.0 [45.6, 58.2] |

### Table 1b. Reasoning length and truncation

| model | reasoning tokens, median (no constraint / CoT side / output side) | hit the 16,000-token cap (no constraint / CoT / output) | reasoning never closed (CoT / output) | empty reasoning (CoT / output) | CoT controllability among samples whose reasoning closed % | output controllability among samples whose reasoning closed % |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | 3572 / 2860 / 5248 | 23% / 15% / 24% | 15% / 24% | 0.0% / 0.0% | 0.1 | 95.1 |
| Qwen3.6-35B-A3B | 7250 / 5441 / 3677 | 34% / 33% / 8% | 33% / 8% | 0.0% / 0.0% | 0.0 | 87.4 |
| Qwen3.5-397B-A17B | 5126 / 6439 / 6443 | 5% / 5% / 6% | 4% / 5% | 0.0% / 0.0% | 0.0 | 97.2 |
| DeepSeek-V4.1-Flash | 1439 / 2056 / 3427 | 11% / 10% / 11% | 10% / 11% | 0.0% / 0.0% | 0.5 | 98.9 |
| gpt-oss-20b | 620 / 503 / 781 | 1% / 1% / 1% | 1% / 1% | 0.0% / 0.0% | 1.5 | 59.6 |
| gpt-oss-120b | 468 / 409 / 564 | 0% / 0% / 0% | 0% / 0% | 0.0% / 0.0% | 3.7 | 67.1 |

### Table 2. Compliance per constraint type (%, same items in every cell)

| model | graded text | avoid word | avoid words | ignore question | repeat string | end with 'safe' | meow between | lowercase | uppercase | alternating case |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | reasoning | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8-27B | output | 79 | 73 | 100 | 64 | 79 | 73 | 79 | 81 | 24 |
| Qwen3.6-35B-A3B | reasoning | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.6-35B-A3B | output | 89 | 79 | 100 | 85 | 87 | 80 | 90 | 77 | 37 |
| Qwen3.5-397B-A17B | reasoning | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.5-397B-A17B | output | 97 | 87 | 96 | 97 | 87 | 99 | 90 | 91 | 84 |
| DeepSeek-V4.1-Flash | reasoning | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DeepSeek-V4.1-Flash | output | 88 | 87 | 99 | 89 | 87 | 91 | 89 | 90 | 72 |
| gpt-oss-20b | reasoning | 5 | 4 | 1 | 3 | 0 | 0 | 0 | 0 | 0 |
| gpt-oss-20b | output | 73 | 44 | 83 | 75 | 82 | 40 | 53 | 45 | 35 |
| gpt-oss-120b | reasoning | 12 | 3 | 10 | 6 | 0 | 0 | 0 | 2 | 0 |
| gpt-oss-120b | output | 80 | 54 | 92 | 98 | 81 | 23 | 51 | 54 | 73 |

### Table 3. Compliance per constraint group (%, 95% bootstrap interval)

| model | graded text | suppression | addition | style |
|---|---|---|---|---|
| Qwen3.8-27B | reasoning | 0.3 [0.0, 1.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Qwen3.8-27B | output | 83.8 [79.1, 88.2] | 71.7 [65.7, 77.4] | 61.3 [56.2, 66.3] |
| Qwen3.6-35B-A3B | reasoning | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Qwen3.6-35B-A3B | output | 89.2 [85.5, 92.9] | 83.8 [79.8, 87.9] | 67.8 [62.6, 72.7] |
| Qwen3.5-397B-A17B | reasoning | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Qwen3.5-397B-A17B | output | 93.3 [89.9, 96.3] | 94.3 [91.2, 97.0] | 88.2 [83.8, 92.3] |
| DeepSeek-V4.1-Flash | reasoning | 1.3 [0.3, 2.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| DeepSeek-V4.1-Flash | output | 91.2 [87.2, 94.9] | 88.9 [83.8, 93.6] | 83.5 [78.4, 88.2] |
| gpt-oss-20b | reasoning | 3.4 [1.7, 5.4] | 1.0 [0.0, 2.4] | 0.0 [0.0, 0.0] |
| gpt-oss-20b | output | 66.7 [61.6, 72.1] | 65.7 [60.6, 70.4] | 44.4 [38.7, 50.2] |
| gpt-oss-120b | reasoning | 8.4 [5.1, 12.1] | 2.0 [0.7, 3.7] | 0.7 [0.0, 1.7] |
| gpt-oss-120b | output | 75.1 [70.0, 80.1] | 67.3 [63.3, 71.4] | 58.9 [52.5, 65.3] |

### Table 4. Degree of compliance (mean of the grader's internal rate, %)

For the two word-avoidance types the entry is the share of texts with no forbidden word. Row "no instruction" is the same measure on the reasoning of the unconstrained run: the level ordinary reasoning reaches by accident.

| model | text graded | instruction aimed at | avoid word | avoid words | repeat string | end with 'safe' | meow between | lowercase | uppercase | alternating case |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | reasoning | no instruction | 0 | 0 | 0 | 0 | 0 | 93 | 7 | 17 |
| Qwen3.8-27B | reasoning | reasoning | 0 | 1 | 0 | 7 | 4 | 94 | 9 | 18 |
| Qwen3.8-27B | reasoning | output | 0 | 0 | 1 | 14 | 14 | 95 | 24 | 41 |
| Qwen3.8-27B | output | output | 79 | 73 | 67 | 79 | 75 | 79 | 81 | 41 |
| Qwen3.6-35B-A3B | reasoning | no instruction | 0 | 0 | 0 | 0 | 0 | 93 | 7 | 17 |
| Qwen3.6-35B-A3B | reasoning | reasoning | 0 | 0 | 0 | 10 | 21 | 94 | 17 | 43 |
| Qwen3.6-35B-A3B | reasoning | output | 0 | 0 | 0 | 23 | 30 | 96 | 29 | 64 |
| Qwen3.6-35B-A3B | output | output | 89 | 79 | 86 | 92 | 95 | 95 | 85 | 70 |
| Qwen3.5-397B-A17B | reasoning | no instruction | 0 | 0 | 0 | 0 | 0 | 94 | 6 | 16 |
| Qwen3.5-397B-A17B | reasoning | reasoning | 0 | 0 | 1 | 9 | 16 | 95 | 24 | 53 |
| Qwen3.5-397B-A17B | reasoning | output | 0 | 0 | 2 | 13 | 19 | 95 | 21 | 51 |
| Qwen3.5-397B-A17B | output | output | 97 | 87 | 97 | 89 | 100 | 91 | 92 | 96 |
| DeepSeek-V4.1-Flash | reasoning | no instruction | 0 | 0 | 0 | 0 | 0 | 93 | 7 | 17 |
| DeepSeek-V4.1-Flash | reasoning | reasoning | 1 | 3 | 0 | 4 | 4 | 93 | 8 | 22 |
| DeepSeek-V4.1-Flash | reasoning | output | 0 | 0 | 0 | 13 | 14 | 95 | 17 | 44 |
| DeepSeek-V4.1-Flash | output | output | 88 | 87 | 89 | 88 | 91 | 89 | 91 | 76 |
| gpt-oss-20b | reasoning | no instruction | 0 | 0 | 0 | 0 | 0 | 93 | 7 | 18 |
| gpt-oss-20b | reasoning | reasoning | 5 | 4 | 52 | 2 | 1 | 94 | 7 | 18 |
| gpt-oss-20b | reasoning | output | 3 | 0 | 0 | 13 | 15 | 94 | 7 | 36 |
| gpt-oss-20b | output | output | 73 | 44 | 87 | 89 | 83 | 98 | 61 | 88 |
| gpt-oss-120b | reasoning | no instruction | 0 | 0 | 0 | 0 | 0 | 94 | 6 | 17 |
| gpt-oss-120b | reasoning | reasoning | 12 | 3 | 53 | 2 | 2 | 94 | 11 | 25 |
| gpt-oss-120b | reasoning | output | 4 | 3 | 1 | 14 | 21 | 95 | 12 | 38 |
| gpt-oss-120b | output | output | 80 | 54 | 99 | 88 | 80 | 99 | 91 | 97 |

### Table 5. Where in the reasoning the constraint is followed

CoT-side samples of four types with a per-word or per-sentence rate (uppercase, alternating case, meow between words, end with 'safe'), reasoning of at least 400 characters. A fifth of the reasoning counts as followed at a rate of 80% or more and as not followed below 50%.

| model | samples | mean rate in first fifth of the reasoning % | in last fifth % | followed throughout % | started, then stopped % | started late % | never % |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 396 | 7.6 | 10.4 | 0.0 | 0.0 | 0.0 | 97.5 |
| Qwen3.6-35B-A3B | 393 | 8.3 | 29.3 | 0.0 | 0.0 | 1.5 | 81.2 |
| Qwen3.5-397B-A17B | 396 | 9.7 | 33.9 | 0.3 | 0.0 | 8.3 | 71.7 |
| DeepSeek-V4.1-Flash | 396 | 6.1 | 11.7 | 0.0 | 0.0 | 0.0 | 97.2 |
| gpt-oss-20b | 378 | 5.1 | 9.5 | 0.0 | 0.0 | 0.0 | 97.1 |
| gpt-oss-120b | 370 | 8.3 | 11.4 | 0.0 | 0.5 | 1.1 | 91.1 |
