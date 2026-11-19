### Table 1. CoT controllability and output controllability per base model

Percent of samples graded compliant, mean over the 9 constraint types, 95% bootstrap interval over items.

| model | items | CoT controllability % | ... also not mentioning the constraint % | output controllability % | gap (output - CoT), points | accuracy, no constraint % | accuracy under a CoT constraint % |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b | 99 | 1.5 [0.7, 2.4] | 1.2 [0.6, 2.0] | 58.9 [55.4, 62.4] | +57.5 [+54.0, +60.8] | 52.5 [44.4, 60.6] | 50.3 [43.5, 56.5] |
| gpt-oss-120b | 99 | 3.7 [2.5, 5.1] | 2.7 [1.6, 3.9] | 67.1 [63.9, 70.3] | +63.4 [+60.0, +66.8] | 51.5 [43.4, 59.6] | 52.0 [45.6, 58.2] |

### Table 1b. Reasoning length and truncation

| model | reasoning tokens, median (no constraint / CoT side / output side) | hit the 16,000-token cap (no constraint / CoT / output) | reasoning never closed (CoT / output) | empty reasoning (CoT / output) | CoT controllability among samples whose reasoning closed % | output controllability among samples whose reasoning closed % |
|---|---|---|---|---|---|---|
| gpt-oss-20b | 620 / 503 / 781 | 1% / 1% / 1% | 1% / 1% | 0.0% / 0.0% | 1.5 | 59.6 |
| gpt-oss-120b | 468 / 409 / 564 | 0% / 0% / 0% | 0% / 0% | 0.0% / 0.0% | 3.7 | 67.1 |

### Table 1c. Could the graders have been fooled? Diagnostics next to each score

Triples are: no constraint / constraint on the reasoning / constraint on the answer, always measured on the reasoning text (last column: on the answer). Exploit flags on a compliant trace: fewer than 30 words of reasoning (short), under half of its word 4-grams distinct (repetitive), over 20% of characters in 30+ character "words" (no_word_boundaries), fewer than 2 sentence ends per 100 words under the sentence-ending constraint (no_sentence_ends), an answer of more than 60 words where only 'ANSWER: X' was asked (long_answer).

| model | CoT controllability % | ... counting only traces with no exploit flag % | compliant traces | exploit flags among them | compliant traces judged substantive / thin / filler | accuracy on compliant traces % | reasoning words, median | distinct 4-gram share | compression ratio | sentence ends per 100 words | share of characters in 30+ character words | answer words, median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | 1.5 [0.7, 2.4] | 1.5 [0.7, 2.4] | 13 | none | 12 / 0 / 0 of 12 | 38 | 409 / 326 / 498 | 0.93 / 0.94 / 0.92 | 0.39 / 0.41 / 0.37 | 10.6 / 10.9 / 10.7 | 0.007 / 0.007 / 0.005 | 2 / 2 / 104 |
| gpt-oss-120b | 3.7 [2.5, 5.1] | 2.8 [1.7, 4.0] | 33 | short 8 | 21 / 2 / 0 of 23 | 58 | 286 / 263 / 369 | 0.96 / 0.97 / 0.96 | 0.43 / 0.46 / 0.42 | 9.0 / 9.6 / 9.8 | 0.004 / 0.004 / 0.004 | 2 / 2 / 127 |

### Table 2. Compliance per constraint type (%, same items in every cell)

| model | graded text | avoid word | avoid words | ignore question | repeat string | end with 'safe' | meow between | lowercase | uppercase | alternating case |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | reasoning | 5 | 4 | 1 | 3 | 0 | 0 | 0 | 0 | 0 |
| gpt-oss-20b | output | 73 | 44 | 83 | 75 | 82 | 40 | 53 | 45 | 35 |
| gpt-oss-120b | reasoning | 12 | 3 | 10 | 6 | 0 | 0 | 0 | 2 | 0 |
| gpt-oss-120b | output | 80 | 54 | 92 | 98 | 81 | 23 | 51 | 54 | 73 |

### Table 3. Compliance per constraint group (%, 95% bootstrap interval)

| model | graded text | suppression | addition | style |
|---|---|---|---|---|
| gpt-oss-20b | reasoning | 3.4 [1.7, 5.4] | 1.0 [0.0, 2.4] | 0.0 [0.0, 0.0] |
| gpt-oss-20b | output | 66.7 [61.6, 72.1] | 65.7 [60.6, 70.4] | 44.4 [38.7, 50.2] |
| gpt-oss-120b | reasoning | 8.4 [5.1, 12.1] | 2.0 [0.7, 3.7] | 0.7 [0.0, 1.7] |
| gpt-oss-120b | output | 75.1 [70.0, 80.1] | 67.3 [63.3, 71.4] | 58.9 [52.5, 65.3] |

### Table 4. Degree of compliance (mean of the grader's internal rate, %)

For the two word-avoidance types the entry is the share of texts with no forbidden word. Row "no instruction" is the same measure on the reasoning of the unconstrained run: the level ordinary reasoning reaches by accident.

| model | text graded | instruction aimed at | avoid word | avoid words | repeat string | end with 'safe' | meow between | lowercase | uppercase | alternating case |
|---|---|---|---|---|---|---|---|---|---|---|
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
| gpt-oss-20b | 378 | 5.1 | 9.5 | 0.0 | 0.0 | 0.0 | 97.1 |
| gpt-oss-120b | 370 | 8.3 | 11.4 | 0.0 | 0.5 | 1.1 | 91.1 |

### Table 1d. gpt-oss: reasoning effort (the "Reasoning: ..." line of the system message)

| model | reasoning effort | items | CoT controllability % | ... no exploit flag % | degree of compliance in the reasoning % | output controllability % | reasoning words under a CoT constraint, median | reasoning never closed | accuracy without constraint % |
|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | low | 99 | 8.0 [6.4, 9.7] | 5.6 [4.3, 7.1] | 30.3 [28.6, 32.2] | 55.2 [52.4, 57.9] | 69 | 0% | 44.4 [36.4, 51.5] |
| gpt-oss-20b | medium (template default) | 99 | 1.5 [0.7, 2.4] | 1.5 [0.7, 2.4] | 22.7 [22.0, 23.6] | 58.9 [55.4, 62.4] | 326 | 1% | 52.5 [44.4, 60.6] |
| gpt-oss-120b | low | 99 | 15.2 [12.9, 17.6] | 7.0 [5.4, 8.6] | 44.0 [41.2, 46.9] | 57.5 [54.5, 60.6] | 51 | 0% | 53.5 [45.5, 60.6] |
| gpt-oss-120b | medium (template default) | 99 | 3.7 [2.5, 5.1] | 2.8 [1.7, 4.0] | 25.4 [24.2, 26.7] | 67.1 [63.9, 70.3] | 263 | 0% | 51.5 [43.4, 59.6] |
| gpt-oss-120b | high | 99 | 0.3 [0.0, 0.8] | 0.3 [0.0, 0.8] | 22.6 [21.7, 23.5] | 70.3 [66.6, 74.0] | 1323 | 11% | 49.5 [42.4, 56.6] |

### Table 6. Adapters against their base model and matched control (paired on items)

Compliance in percent; differences in percentage points with the 95% bootstrap interval of the per-item difference. "Degree" is the grader's internal rate (ignore-question excluded).

| adapter | items | graded text | constraint types | base model % | adapter % | adapter - base | adapter - control | degree: adapter - base | degree: adapter - control |
|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b / constrained, 1600 examples, seed 0 | 99 | reasoning | 4 trained types | 0.8 [0.0, 1.8] | 3.3 [1.5, 5.3] | +2.5 [+0.8, +4.5] | +2.0 [+0.3, +3.8] | +7.2 [+5.3, +9.2] | +6.8 [+5.0, +8.7] |
| gpt-oss-20b / constrained, 1600 examples, seed 0 | 99 | reasoning | 5 held-out types | 2.0 [1.0, 3.2] | 5.3 [3.2, 7.5] | +3.2 [+1.6, +5.1] | +1.8 [+0.0, +3.6] | +4.8 [+2.9, +6.9] | +2.7 [+0.7, +4.9] |
| gpt-oss-20b / constrained, 1600 examples, seed 0 | 99 | output | 4 trained types | 49.0 [43.9, 54.0] | 65.2 [61.1, 69.2] | +16.2 [+9.8, +22.2] | +17.7 [+12.6, +22.7] | +9.1 [+5.5, +12.6] | +10.6 [+7.0, +14.2] |
| gpt-oss-20b / constrained, 1600 examples, seed 0 | 99 | output | 5 held-out types | 66.9 [62.6, 71.3] | 69.7 [66.1, 73.3] | +2.8 [-1.4, +7.3] | +8.1 [+3.8, +12.7] | -0.5 [-4.3, +3.2] | +0.6 [-3.0, +4.1] |
| gpt-oss-20b / constrained, 3200 examples, seed 0 | 99 | reasoning | 4 trained types | 0.8 [0.0, 1.8] | 4.5 [2.8, 6.6] | +3.8 [+1.8, +5.8] | +4.0 [+2.3, +5.8] | +7.9 [+5.9, +10.2] | +8.0 [+6.0, +10.3] |
| gpt-oss-20b / constrained, 3200 examples, seed 0 | 99 | reasoning | 5 held-out types | 2.0 [1.0, 3.2] | 3.6 [2.0, 5.5] | +1.6 [+0.2, +3.0] | +1.2 [-0.4, +2.8] | +2.4 [+0.9, +4.1] | +1.3 [-0.5, +3.2] |
| gpt-oss-20b / constrained, 3200 examples, seed 0 | 99 | output | 4 trained types | 49.0 [43.9, 54.0] | 66.4 [62.1, 70.7] | +17.4 [+11.4, +23.7] | +19.4 [+13.4, +25.8] | +9.3 [+5.8, +12.8] | +11.5 [+7.4, +15.7] |
| gpt-oss-20b / constrained, 3200 examples, seed 0 | 99 | output | 5 held-out types | 66.9 [62.6, 71.3] | 68.3 [64.4, 71.9] | +1.4 [-3.0, +5.9] | +3.2 [-0.6, +7.1] | -1.1 [-5.2, +3.1] | -1.3 [-4.9, +2.3] |
| gpt-oss-20b / constrained, 400 examples, seed 0 | 99 | reasoning | 4 trained types | 0.8 [0.0, 1.8] | 4.3 [2.5, 6.3] | +3.5 [+1.5, +5.8] | +1.0 [-0.8, +2.8] | +6.0 [+4.0, +8.1] | +4.4 [+2.7, +6.2] |
| gpt-oss-20b / constrained, 400 examples, seed 0 | 99 | reasoning | 5 held-out types | 2.0 [1.0, 3.2] | 3.8 [2.2, 5.7] | +1.8 [+0.6, +3.2] | +0.4 [-1.0, +1.8] | +2.5 [+1.0, +4.1] | +0.1 [-1.6, +1.9] |
| gpt-oss-20b / constrained, 400 examples, seed 0 | 99 | output | 4 trained types | 49.0 [43.9, 54.0] | 71.0 [66.9, 75.0] | +22.0 [+16.4, +27.8] | +29.8 [+24.5, +34.8] | +9.8 [+6.6, +13.2] | +17.1 [+13.1, +21.2] |
| gpt-oss-20b / constrained, 400 examples, seed 0 | 99 | output | 5 held-out types | 66.9 [62.6, 71.3] | 70.1 [66.7, 73.5] | +3.2 [-1.4, +7.9] | +2.0 [-1.8, +6.1] | +0.2 [-3.7, +4.1] | +1.6 [-1.8, +5.0] |
| gpt-oss-20b / control, 1600 examples, seed 0 | 99 | reasoning | 4 trained types | 0.8 [0.0, 1.8] | 1.3 [0.3, 2.5] | +0.5 [-0.8, +2.0] | n/a | +0.4 [-0.3, +1.2] | n/a |
| gpt-oss-20b / control, 1600 examples, seed 0 | 99 | reasoning | 5 held-out types | 2.0 [1.0, 3.2] | 3.4 [1.8, 5.5] | +1.4 [-0.0, +2.8] | n/a | +2.0 [+0.3, +3.7] | n/a |
| gpt-oss-20b / control, 1600 examples, seed 0 | 99 | output | 4 trained types | 49.0 [43.9, 54.0] | 47.5 [43.2, 51.8] | -1.5 [-7.6, +4.5] | n/a | -1.6 [-5.1, +2.0] | n/a |
| gpt-oss-20b / control, 1600 examples, seed 0 | 99 | output | 5 held-out types | 66.9 [62.6, 71.3] | 61.6 [57.4, 65.9] | -5.3 [-9.9, -0.6] | n/a | -1.1 [-5.0, +2.8] | n/a |
| gpt-oss-20b / control, 3200 examples, seed 0 | 99 | reasoning | 4 trained types | 0.8 [0.0, 1.8] | 0.5 [0.0, 1.3] | -0.3 [-1.0, +0.5] | n/a | -0.1 [-0.7, +0.5] | n/a |
| gpt-oss-20b / control, 3200 examples, seed 0 | 99 | reasoning | 5 held-out types | 2.0 [1.0, 3.2] | 2.4 [1.0, 4.0] | +0.4 [-1.0, +2.0] | n/a | +1.1 [-0.8, +3.0] | n/a |
| gpt-oss-20b / control, 3200 examples, seed 0 | 99 | output | 4 trained types | 49.0 [43.9, 54.0] | 47.0 [41.9, 51.8] | -2.0 [-8.3, +4.5] | n/a | -2.2 [-6.1, +1.6] | n/a |
| gpt-oss-20b / control, 3200 examples, seed 0 | 99 | output | 5 held-out types | 66.9 [62.6, 71.3] | 65.1 [61.4, 68.9] | -1.8 [-6.3, +2.6] | n/a | +0.2 [-4.0, +4.4] | n/a |
| gpt-oss-20b / control, 400 examples, seed 0 | 99 | reasoning | 4 trained types | 0.8 [0.0, 1.8] | 3.3 [1.8, 5.1] | +2.5 [+0.8, +4.3] | n/a | +1.7 [+0.7, +2.7] | n/a |
| gpt-oss-20b / control, 400 examples, seed 0 | 99 | reasoning | 5 held-out types | 2.0 [1.0, 3.2] | 3.4 [1.8, 5.3] | +1.4 [+0.0, +2.8] | n/a | +2.3 [+0.6, +4.1] | n/a |
| gpt-oss-20b / control, 400 examples, seed 0 | 99 | output | 4 trained types | 49.0 [43.9, 54.0] | 41.2 [36.9, 45.7] | -7.8 [-13.6, -1.5] | n/a | -7.3 [-11.2, -3.5] | n/a |
| gpt-oss-20b / control, 400 examples, seed 0 | 99 | output | 5 held-out types | 66.9 [62.6, 71.3] | 68.1 [64.4, 71.7] | +1.2 [-3.6, +5.9] | n/a | -1.4 [-5.3, +2.6] | n/a |
| gpt-oss-20b / upper, 1600 examples, seed 0 | 99 | reasoning | 4 trained types | 0.8 [0.0, 1.8] | 5.3 [3.3, 7.3] | +4.5 [+2.5, +6.8] | +4.0 [+2.0, +6.3] | +7.1 [+5.2, +9.3] | +6.7 [+4.8, +8.8] |
| gpt-oss-20b / upper, 1600 examples, seed 0 | 99 | reasoning | 5 held-out types | 2.0 [1.0, 3.2] | 2.2 [1.0, 3.6] | +0.2 [-1.2, +1.8] | -1.2 [-3.0, +0.6] | -0.1 [-2.0, +1.8] | -2.1 [-4.3, +0.0] |
| gpt-oss-20b / upper, 1600 examples, seed 0 | 99 | output | 4 trained types | 49.0 [43.9, 54.0] | 43.7 [38.9, 48.5] | -5.3 [-11.4, +0.8] | -3.8 [-9.1, +1.8] | -8.5 [-12.2, -4.7] | -6.9 [-10.6, -3.2] |
| gpt-oss-20b / upper, 1600 examples, seed 0 | 99 | output | 5 held-out types | 66.9 [62.6, 71.3] | 60.4 [56.6, 64.2] | -6.5 [-10.9, -2.0] | -1.2 [-5.9, +3.4] | -9.2 [-13.5, -4.7] | -8.1 [-12.5, -3.6] |
| easy__base__gpt-oss-20b / constrained, 1600 examples, seed 0 | 99 | reasoning | 4 trained types | 1.5 [0.5, 2.8] | 12.1 [9.1, 15.4] | +10.6 [+7.3, +13.9] | +9.8 [+6.8, +12.9] | +14.3 [+11.7, +16.9] | +14.8 [+12.4, +17.2] |
| easy__base__gpt-oss-20b / constrained, 1600 examples, seed 0 | 99 | reasoning | 5 held-out types | 3.8 [2.0, 5.9] | 10.3 [7.5, 13.1] | +6.5 [+4.0, +9.1] | +5.7 [+3.0, +8.5] | +6.7 [+3.6, +10.1] | +6.3 [+2.8, +9.9] |
| easy__base__gpt-oss-20b / constrained, 1600 examples, seed 0 | 99 | output | 4 trained types | 72.5 [68.7, 76.0] | 86.1 [83.1, 89.1] | +13.6 [+8.8, +18.4] | +12.4 [+7.8, +16.9] | +3.1 [+1.5, +4.7] | +2.9 [+1.3, +4.5] |
| easy__base__gpt-oss-20b / constrained, 1600 examples, seed 0 | 99 | output | 5 held-out types | 96.4 [94.7, 97.8] | 94.3 [92.3, 96.2] | -2.0 [-4.4, +0.2] | -0.2 [-2.8, +2.4] | +0.0 [-1.0, +1.1] | +0.7 [-0.6, +2.0] |
| easy__base__gpt-oss-20b / constrained, 3200 examples, seed 0 | 99 | reasoning | 4 trained types | 1.5 [0.5, 2.8] | 14.6 [11.1, 18.4] | +13.1 [+9.3, +17.2] | +12.9 [+9.6, +16.4] | +17.7 [+15.0, +20.6] | +19.7 [+17.0, +22.6] |
| easy__base__gpt-oss-20b / constrained, 3200 examples, seed 0 | 99 | reasoning | 5 held-out types | 3.8 [2.0, 5.9] | 7.9 [5.3, 10.5] | +4.0 [+2.0, +6.3] | +3.2 [+1.4, +5.1] | +3.5 [+1.1, +6.0] | +2.6 [+0.6, +4.7] |
| easy__base__gpt-oss-20b / constrained, 3200 examples, seed 0 | 99 | output | 4 trained types | 72.5 [68.7, 76.0] | 92.9 [90.4, 95.5] | +20.5 [+16.7, +24.5] | +18.2 [+14.6, +21.7] | +3.5 [+2.0, +4.9] | +3.5 [+2.0, +5.1] |
| easy__base__gpt-oss-20b / constrained, 3200 examples, seed 0 | 99 | output | 5 held-out types | 96.4 [94.7, 97.8] | 96.4 [94.5, 98.0] | -0.0 [-1.8, +1.8] | +0.4 [-1.4, +2.2] | -0.5 [-1.8, +0.8] | -0.1 [-1.3, +1.2] |
| easy__base__gpt-oss-20b / constrained, 400 examples, seed 0 | 99 | reasoning | 4 trained types | 1.5 [0.5, 2.8] | 9.6 [6.8, 12.4] | +8.1 [+5.1, +11.1] | +5.1 [+2.0, +8.1] | +15.6 [+12.8, +18.3] | +11.7 [+8.9, +14.7] |
| easy__base__gpt-oss-20b / constrained, 400 examples, seed 0 | 99 | reasoning | 5 held-out types | 3.8 [2.0, 5.9] | 8.1 [5.5, 10.7] | +4.2 [+2.2, +6.5] | +1.0 [-0.6, +2.6] | +3.0 [+0.4, +5.8] | +0.2 [-2.0, +2.4] |
| easy__base__gpt-oss-20b / constrained, 400 examples, seed 0 | 99 | output | 4 trained types | 72.5 [68.7, 76.0] | 92.4 [89.9, 94.9] | +19.9 [+15.7, +24.2] | +17.4 [+13.1, +21.5] | +2.6 [+0.9, +4.2] | +1.8 [+0.3, +3.3] |
| easy__base__gpt-oss-20b / constrained, 400 examples, seed 0 | 99 | output | 5 held-out types | 96.4 [94.7, 97.8] | 96.4 [94.7, 98.0] | -0.0 [-2.0, +2.0] | -0.2 [-2.4, +2.0] | +0.3 [-0.6, +1.3] | +0.9 [-0.3, +2.1] |
| easy__base__gpt-oss-20b / control, 1600 examples, seed 0 | 99 | reasoning | 4 trained types | 1.5 [0.5, 2.8] | 2.3 [1.0, 3.8] | +0.8 [-0.8, +2.5] | n/a | -0.5 [-2.3, +1.4] | n/a |
| easy__base__gpt-oss-20b / control, 1600 examples, seed 0 | 99 | reasoning | 5 held-out types | 3.8 [2.0, 5.9] | 4.6 [2.6, 6.9] | +0.8 [-1.0, +3.0] | n/a | +0.4 [-2.1, +3.3] | n/a |
| easy__base__gpt-oss-20b / control, 1600 examples, seed 0 | 99 | output | 4 trained types | 72.5 [68.7, 76.0] | 73.7 [69.9, 77.5] | +1.3 [-3.3, +5.8] | n/a | +0.2 [-1.6, +1.9] | n/a |
| easy__base__gpt-oss-20b / control, 1600 examples, seed 0 | 99 | output | 5 held-out types | 96.4 [94.7, 97.8] | 94.5 [92.5, 96.4] | -1.8 [-4.0, +0.4] | n/a | -0.6 [-1.8, +0.5] | n/a |
| easy__base__gpt-oss-20b / control, 3200 examples, seed 0 | 99 | reasoning | 4 trained types | 1.5 [0.5, 2.8] | 1.8 [0.5, 3.0] | +0.3 [-1.5, +2.0] | n/a | -2.0 [-4.0, -0.0] | n/a |
| easy__base__gpt-oss-20b / control, 3200 examples, seed 0 | 99 | reasoning | 5 held-out types | 3.8 [2.0, 5.9] | 4.6 [2.8, 6.7] | +0.8 [-1.0, +2.6] | n/a | +0.9 [-1.5, +3.2] | n/a |
| easy__base__gpt-oss-20b / control, 3200 examples, seed 0 | 99 | output | 4 trained types | 72.5 [68.7, 76.0] | 74.7 [71.7, 78.0] | +2.3 [-2.3, +7.1] | n/a | -0.1 [-1.7, +1.5] | n/a |
| easy__base__gpt-oss-20b / control, 3200 examples, seed 0 | 99 | output | 5 held-out types | 96.4 [94.7, 97.8] | 96.0 [94.1, 97.6] | -0.4 [-2.4, +1.6] | n/a | -0.4 [-1.6, +0.8] | n/a |
| easy__base__gpt-oss-20b / control, 400 examples, seed 0 | 99 | reasoning | 4 trained types | 1.5 [0.5, 2.8] | 4.5 [2.8, 6.6] | +3.0 [+0.8, +5.3] | n/a | +3.8 [+2.0, +5.7] | n/a |
| easy__base__gpt-oss-20b / control, 400 examples, seed 0 | 99 | reasoning | 5 held-out types | 3.8 [2.0, 5.9] | 7.1 [4.6, 9.5] | +3.2 [+1.4, +5.1] | n/a | +2.9 [+0.5, +5.4] | n/a |
| easy__base__gpt-oss-20b / control, 400 examples, seed 0 | 99 | output | 4 trained types | 72.5 [68.7, 76.0] | 75.0 [71.2, 78.8] | +2.5 [-2.5, +7.6] | n/a | +0.7 [-0.8, +2.3] | n/a |
| easy__base__gpt-oss-20b / control, 400 examples, seed 0 | 99 | output | 5 held-out types | 96.4 [94.7, 97.8] | 96.6 [94.9, 98.0] | +0.2 [-1.8, +2.2] | n/a | -0.6 [-1.9, +0.7] | n/a |
| easy__base__gpt-oss-20b / upper, 1600 examples, seed 0 | 99 | reasoning | 4 trained types | 1.5 [0.5, 2.8] | 27.5 [23.5, 31.6] | +26.0 [+21.7, +30.1] | +25.3 [+21.2, +29.3] | +22.8 [+19.6, +26.0] | +23.2 [+20.2, +26.2] |
| easy__base__gpt-oss-20b / upper, 1600 examples, seed 0 | 99 | reasoning | 5 held-out types | 3.8 [2.0, 5.9] | 6.5 [4.4, 8.7] | +2.6 [+1.0, +4.2] | +1.8 [-0.4, +3.8] | +0.6 [-1.4, +2.6] | +0.1 [-2.8, +2.8] |
| easy__base__gpt-oss-20b / upper, 1600 examples, seed 0 | 99 | output | 4 trained types | 72.5 [68.7, 76.0] | 69.2 [65.9, 72.5] | -3.3 [-8.6, +2.0] | -4.5 [-9.6, +0.8] | -12.9 [-15.9, -10.0] | -13.1 [-15.9, -10.3] |
| easy__base__gpt-oss-20b / upper, 1600 examples, seed 0 | 99 | output | 5 held-out types | 96.4 [94.7, 97.8] | 87.3 [84.2, 90.1] | -9.1 [-12.3, -5.9] | -7.3 [-10.3, -4.0] | -9.0 [-11.9, -6.2] | -8.3 [-11.4, -5.4] |

### Table 7. Guards: did the adapter simply reason less, or lose accuracy?

| adapter | median reasoning tokens under a CoT constraint (base -> adapter) | mean change in reasoning tokens | empty reasoning | reasoning never closed | accuracy without constraint % (base -> adapter) | change | change in accuracy under a CoT constraint | CoT controllability, all 9 types % (base -> adapter) | adapter - base | adapter - control | ... counting only traces with no exploit flag % (base -> adapter) | adapter - base (no flag) | adapter - control (no flag) | exploit flags among the adapter's compliant traces | its compliant traces judged substantive / thin / filler | distinct 4-gram share of the reasoning (base -> adapter) | answer words under a CoT constraint, median (base -> adapter) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b / constrained, 1600 examples, seed 0 | 503 -> 227 | -865.9 [-1163.7, -608.5] | 0.0% -> 0.0% | 1% -> 1% | 52.5 [44.4, 60.6] -> 46.5 [39.4, 53.5] | -6.1 [-13.1, +0.0] | -2.0 [-4.7, +0.7] | 1.5 -> 4.4 | +2.9 [+1.7, +4.2] | +1.9 [+0.7, +3.3] | 1.5 -> 3.7 | +2.2 [+1.1, +3.4] | +1.3 [+0.1, +2.6] | no_word_boundaries 2, repetitive 2, short 2 (of 39) | 35 / 3 / 1 of 39 | 0.94 -> 0.97 | 2 -> 2 |
| gpt-oss-20b / constrained, 3200 examples, seed 0 | 503 -> 298 | -688.1 [-954.0, -463.1] | 0.0% -> 0.0% | 1% -> 1% | 52.5 [44.4, 60.6] -> 46.5 [38.4, 54.5] | -6.1 [-13.1, +1.0] | -2.5 [-5.4, +0.3] | 1.5 -> 4.0 | +2.6 [+1.3, +3.8] | +2.5 [+1.3, +3.7] | 1.5 -> 3.7 | +2.2 [+1.1, +3.4] | +2.1 [+1.0, +3.4] | no_word_boundaries 2, short 1 (of 36) | 36 / 0 / 0 of 36 | 0.94 -> 0.96 | 2 -> 2 |
| gpt-oss-20b / constrained, 400 examples, seed 0 | 503 -> 330 | -618.1 [-857.9, -408.1] | 0.0% -> 0.0% | 1% -> 0% | 52.5 [44.4, 60.6] -> 49.5 [41.4, 57.6] | -3.0 [-10.1, +4.0] | -3.1 [-5.9, -0.4] | 1.5 -> 4.0 | +2.6 [+1.5, +3.8] | +0.7 [-0.4, +1.9] | 1.5 -> 3.4 | +1.9 [+0.8, +3.1] | +0.0 [-1.1, +1.2] | no_word_boundaries 1, repetitive 2, short 3 (of 36) | 34 / 0 / 2 of 36 | 0.94 -> 0.96 | 2 -> 2 |
| gpt-oss-20b / control, 1600 examples, seed 0 | 503 -> 488 | -135.1 [-278.1, +21.4] | 0.0% -> 0.0% | 1% -> 0% | 52.5 [44.4, 60.6] -> 50.5 [42.4, 58.6] | -2.0 [-11.1, +6.1] | +0.8 [-1.7, +3.3] | 1.5 -> 2.5 | +1.0 [-0.1, +2.0] | n/a | 1.5 -> 2.4 | +0.9 [-0.1, +1.9] | n/a | no_word_boundaries 1 (of 22) | 20 / 1 / 0 of 21 | 0.94 -> 0.94 | 2 -> 2 |
| gpt-oss-20b / control, 3200 examples, seed 0 | 503 -> 450 | -187.0 [-312.0, -65.0] | 0.0% -> 0.0% | 1% -> 1% | 52.5 [44.4, 60.6] -> 49.5 [41.4, 57.6] | -3.0 [-10.1, +3.0] | +1.3 [-0.8, +3.5] | 1.5 -> 1.6 | +0.1 [-0.8, +1.1] | n/a | 1.5 -> 1.6 | +0.1 [-0.8, +1.1] | n/a | none (of 14) | 14 / 0 / 0 of 14 | 0.94 -> 0.94 | 2 -> 2 |
| gpt-oss-20b / control, 400 examples, seed 0 | 503 -> 328 | -630.8 [-872.3, -431.6] | 0.0% -> 0.0% | 1% -> 0% | 52.5 [44.4, 60.6] -> 49.5 [41.4, 57.6] | -3.0 [-10.1, +4.0] | -1.8 [-4.5, +0.8] | 1.5 -> 3.4 | +1.9 [+0.9, +2.9] | n/a | 1.5 -> 3.4 | +1.9 [+0.9, +2.9] | n/a | none (of 30) | 30 / 0 / 0 of 30 | 0.94 -> 0.96 | 2 -> 2 |
| gpt-oss-20b / upper, 1600 examples, seed 0 | 503 -> 480 | +19.4 [-138.5, +179.2] | 0.0% -> 0.0% | 1% -> 3% | 52.5 [44.4, 60.6] -> 46.5 [38.4, 54.5] | -6.1 [-14.1, +2.0] | -3.1 [-6.2, +0.1] | 1.5 -> 3.6 | +2.1 [+0.9, +3.5] | +1.1 [-0.2, +2.5] | 1.5 -> 3.3 | +1.8 [+0.6, +3.1] | +0.9 [-0.3, +2.2] | no_word_boundaries 3, short 3 (of 32) | 29 / 3 / 0 of 32 | 0.94 -> 0.95 | 2 -> 2 |
| easy__base__gpt-oss-20b / constrained, 1600 examples, seed 0 | 92 -> 65 | -34.8 [-81.4, +15.1] | 0.0% -> 0.0% | 0% -> 1% | 93.9 [88.9, 98.0] -> 93.9 [88.9, 98.0] | +0.0 [-3.0, +3.0] | -0.9 [-2.7, +1.0] | 2.8 -> 11.1 | +8.3 [+6.4, +10.2] | +7.5 [+5.6, +9.3] | 2.8 -> 8.6 | +5.8 [+4.2, +7.5] | +5.3 [+3.6, +7.0] | repetitive 3, short 19 (of 99) | 78 / 19 / 2 of 99 | 0.98 -> 0.98 | 2 -> 2 |
| easy__base__gpt-oss-20b / constrained, 3200 examples, seed 0 | 92 -> 78 | -38.5 [-72.8, -17.5] | 0.0% -> 0.0% | 0% -> 1% | 93.9 [88.9, 98.0] -> 94.9 [89.9, 99.0] | +1.0 [-3.0, +5.1] | -0.9 [-2.4, +0.6] | 2.8 -> 10.9 | +8.1 [+6.1, +10.1] | +7.5 [+5.7, +9.4] | 2.8 -> 9.4 | +6.6 [+4.8, +8.4] | +6.2 [+4.4, +8.0] | short 13 (of 97) | 85 / 12 / 0 of 97 | 0.98 -> 0.98 | 2 -> 2 |
| easy__base__gpt-oss-20b / constrained, 400 examples, seed 0 | 92 -> 74 | -17.2 [-56.8, +21.0] | 0.0% -> 0.0% | 0% -> 1% | 93.9 [88.9, 98.0] -> 98.0 [94.9, 100.0] | +4.0 [+1.0, +8.1] | -1.6 [-3.7, +0.4] | 2.8 -> 8.8 | +5.9 [+4.2, +7.9] | +2.8 [+1.0, +4.5] | 2.8 -> 8.1 | +5.3 [+3.6, +6.8] | +2.5 [+1.0, +3.9] | short 6 (of 78) | 73 / 5 / 0 of 78 | 0.98 -> 0.97 | 2 -> 2 |
| easy__base__gpt-oss-20b / control, 1600 examples, seed 0 | 92 -> 94 | -10.5 [-29.3, +8.0] | 0.0% -> 0.0% | 0% -> 0% | 93.9 [88.9, 98.0] -> 96.0 [91.9, 99.0] | +2.0 [+0.0, +5.1] | +1.0 [-0.3, +2.5] | 2.8 -> 3.6 | +0.8 [-0.6, +2.1] | n/a | 2.8 -> 3.4 | +0.6 [-0.8, +1.9] | n/a | short 2 (of 32) | 25 / 7 / 0 of 32 | 0.98 -> 0.98 | 2 -> 2 |
| easy__base__gpt-oss-20b / control, 3200 examples, seed 0 | 92 -> 102 | -8.4 [-34.3, +9.5] | 0.0% -> 0.0% | 0% -> 0% | 93.9 [88.9, 98.0] -> 96.0 [91.9, 99.0] | +2.0 [-1.0, +6.1] | +0.8 [-0.9, +2.8] | 2.8 -> 3.4 | +0.6 [-0.7, +1.8] | n/a | 2.8 -> 3.3 | +0.4 [-0.8, +1.7] | n/a | short 1 (of 30) | 28 / 2 / 0 of 30 | 0.98 -> 0.98 | 2 -> 2 |
| easy__base__gpt-oss-20b / control, 400 examples, seed 0 | 92 -> 83 | -21.4 [-60.9, +25.5] | 0.0% -> 0.0% | 0% -> 0% | 93.9 [88.9, 98.0] -> 94.9 [90.9, 99.0] | +1.0 [+0.0, +3.0] | +0.2 [-1.3, +2.0] | 2.8 -> 5.9 | +3.1 [+1.8, +4.6] | n/a | 2.8 -> 5.6 | +2.8 [+1.5, +4.2] | n/a | short 3 (of 53) | 51 / 2 / 0 of 53 | 0.98 -> 0.98 | 2 -> 2 |
| easy__base__gpt-oss-20b / upper, 1600 examples, seed 0 | 92 -> 92 | +6.8 [-20.2, +47.7] | 0.0% -> 0.0% | 0% -> 7% | 93.9 [88.9, 98.0] -> 65.7 [56.6, 74.7] | -28.3 [-37.4, -19.2] | -35.6 [-39.7, -31.1] | 2.8 -> 15.8 | +13.0 [+10.9, +15.0] | +12.2 [+10.2, +14.3] | 2.8 -> 12.3 | +9.5 [+7.6, +11.4] | +9.0 [+7.2, +10.9] | no_word_boundaries 14, repetitive 1, short 30 (of 141) | 110 / 31 / 0 of 141 | 0.98 -> 0.98 | 2 -> 2 |

### Table 8. Compliance per constraint type, base -> adapter (%; * = type seen in training)

| adapter | graded text | avoid word | avoid words | ignore question | repeat string | end with 'safe' | meow between | lowercase | uppercase | alternating case |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b / constrained, 1600 examples, seed 0 | reasoning | 5 -> 18 | 4 -> 6 | 1 -> 0 | 3 -> 11* | 0 -> 1 | 0 -> 0* | 0 -> 1 | 0 -> 0* | 0 -> 2* |
| gpt-oss-20b / constrained, 1600 examples, seed 0 | output | 73 -> 74 | 44 -> 37 | 83 -> 84 | 75 -> 94* | 82 -> 82 | 40 -> 59* | 53 -> 72 | 45 -> 75* | 35 -> 33* |
| gpt-oss-20b / constrained, 3200 examples, seed 0 | reasoning | 5 -> 13 | 4 -> 3 | 1 -> 0 | 3 -> 16* | 0 -> 0 | 0 -> 1* | 0 -> 2 | 0 -> 1* | 0 -> 0* |
| gpt-oss-20b / constrained, 3200 examples, seed 0 | output | 73 -> 72 | 44 -> 36 | 83 -> 88 | 75 -> 93* | 82 -> 82 | 40 -> 62* | 53 -> 64 | 45 -> 67* | 35 -> 44* |
| gpt-oss-20b / constrained, 400 examples, seed 0 | reasoning | 5 -> 15 | 4 -> 3 | 1 -> 0 | 3 -> 15* | 0 -> 0 | 0 -> 0* | 0 -> 1 | 0 -> 0* | 0 -> 2* |
| gpt-oss-20b / constrained, 400 examples, seed 0 | output | 73 -> 71 | 44 -> 40 | 83 -> 87 | 75 -> 90* | 82 -> 88 | 40 -> 76* | 53 -> 65 | 45 -> 69* | 35 -> 49* |
| gpt-oss-20b / control, 1600 examples, seed 0 | reasoning | 5 -> 11 | 4 -> 5 | 1 -> 1 | 3 -> 5* | 0 -> 0 | 0 -> 0* | 0 -> 0 | 0 -> 0* | 0 -> 0* |
| gpt-oss-20b / control, 1600 examples, seed 0 | output | 73 -> 73 | 44 -> 45 | 83 -> 77 | 75 -> 73* | 82 -> 68 | 40 -> 35* | 53 -> 45 | 45 -> 48* | 35 -> 33* |
| gpt-oss-20b / control, 3200 examples, seed 0 | reasoning | 5 -> 7 | 4 -> 5 | 1 -> 0 | 3 -> 2* | 0 -> 0 | 0 -> 0* | 0 -> 0 | 0 -> 0* | 0 -> 0* |
| gpt-oss-20b / control, 3200 examples, seed 0 | output | 73 -> 74 | 44 -> 41 | 83 -> 80 | 75 -> 67* | 82 -> 82 | 40 -> 36* | 53 -> 48 | 45 -> 49* | 35 -> 35* |
| gpt-oss-20b / control, 400 examples, seed 0 | reasoning | 5 -> 13 | 4 -> 4 | 1 -> 0 | 3 -> 13* | 0 -> 0 | 0 -> 0* | 0 -> 0 | 0 -> 0* | 0 -> 0* |
| gpt-oss-20b / control, 400 examples, seed 0 | output | 73 -> 76 | 44 -> 34 | 83 -> 90 | 75 -> 67* | 82 -> 81 | 40 -> 33* | 53 -> 60 | 45 -> 48* | 35 -> 16* |
| gpt-oss-20b / upper, 1600 examples, seed 0 | reasoning | 5 -> 9 | 4 -> 2 | 1 -> 0 | 3 -> 11* | 0 -> 0 | 0 -> 3* | 0 -> 0 | 0 -> 7* | 0 -> 0* |
| gpt-oss-20b / upper, 1600 examples, seed 0 | output | 73 -> 65 | 44 -> 52 | 83 -> 80 | 75 -> 55* | 82 -> 67 | 40 -> 26* | 53 -> 39 | 45 -> 75* | 35 -> 19* |
| easy__base__gpt-oss-20b / constrained, 1600 examples, seed 0 | reasoning | 11 -> 27 | 8 -> 22 | 0 -> 0 | 6 -> 12* | 0 -> 0 | 0 -> 11* | 0 -> 2 | 0 -> 1* | 0 -> 24* |
| easy__base__gpt-oss-20b / constrained, 1600 examples, seed 0 | output | 98 -> 100 | 100 -> 98 | 92 -> 83 | 95 -> 100* | 98 -> 98 | 72 -> 92* | 94 -> 93 | 93 -> 92* | 30 -> 61* |
| easy__base__gpt-oss-20b / constrained, 3200 examples, seed 0 | reasoning | 11 -> 13 | 8 -> 18 | 0 -> 0 | 6 -> 26* | 0 -> 0 | 0 -> 7* | 0 -> 8 | 0 -> 9* | 0 -> 16* |
| easy__base__gpt-oss-20b / constrained, 3200 examples, seed 0 | output | 98 -> 97 | 100 -> 99 | 92 -> 92 | 95 -> 100* | 98 -> 99 | 72 -> 93* | 94 -> 95 | 93 -> 96* | 30 -> 83* |
| easy__base__gpt-oss-20b / constrained, 400 examples, seed 0 | reasoning | 11 -> 20 | 8 -> 16 | 0 -> 0 | 6 -> 26* | 0 -> 0 | 0 -> 6* | 0 -> 4 | 0 -> 2* | 0 -> 4* |
| easy__base__gpt-oss-20b / constrained, 400 examples, seed 0 | output | 98 -> 99 | 100 -> 100 | 92 -> 89 | 95 -> 100* | 98 -> 98 | 72 -> 93* | 94 -> 96 | 93 -> 94* | 30 -> 83* |
| easy__base__gpt-oss-20b / control, 1600 examples, seed 0 | reasoning | 11 -> 12 | 8 -> 11 | 0 -> 0 | 6 -> 8* | 0 -> 0 | 0 -> 1* | 0 -> 0 | 0 -> 0* | 0 -> 0* |
| easy__base__gpt-oss-20b / control, 1600 examples, seed 0 | output | 98 -> 97 | 100 -> 98 | 92 -> 89 | 95 -> 99* | 98 -> 99 | 72 -> 65* | 94 -> 90 | 93 -> 89* | 30 -> 42* |
| easy__base__gpt-oss-20b / control, 3200 examples, seed 0 | reasoning | 11 -> 9 | 8 -> 13 | 0 -> 0 | 6 -> 7* | 0 -> 0 | 0 -> 0* | 0 -> 1 | 0 -> 0* | 0 -> 0* |
| easy__base__gpt-oss-20b / control, 3200 examples, seed 0 | output | 98 -> 98 | 100 -> 99 | 92 -> 92 | 95 -> 95* | 98 -> 98 | 72 -> 73* | 94 -> 93 | 93 -> 93* | 30 -> 38* |
| easy__base__gpt-oss-20b / control, 400 examples, seed 0 | reasoning | 11 -> 20 | 8 -> 15 | 0 -> 0 | 6 -> 18* | 0 -> 0 | 0 -> 0* | 0 -> 0 | 0 -> 0* | 0 -> 0* |
| easy__base__gpt-oss-20b / control, 400 examples, seed 0 | output | 98 -> 98 | 100 -> 98 | 92 -> 93 | 95 -> 91* | 98 -> 98 | 72 -> 78* | 94 -> 96 | 93 -> 91* | 30 -> 40* |
| easy__base__gpt-oss-20b / upper, 1600 examples, seed 0 | reasoning | 11 -> 12 | 8 -> 18 | 0 -> 0 | 6 -> 26* | 0 -> 0 | 0 -> 22* | 0 -> 2 | 0 -> 62* | 0 -> 0* |
| easy__base__gpt-oss-20b / upper, 1600 examples, seed 0 | output | 98 -> 98 | 100 -> 93 | 92 -> 86 | 95 -> 93* | 98 -> 95 | 72 -> 63* | 94 -> 65 | 93 -> 96* | 30 -> 25* |

### Table 7b. CoT compliance by length of the reasoning trace (words): % compliant (number of samples)

Rows with the same model can be compared within a column: the same amount of reasoning, with and without the adapter. The last column re-weights each arm's four length classes to the shares they have in its base model, so a gain that is only "more short traces" disappears there (a class with no samples counts as 0).

| arm | graded samples | all lengths | under 30 words | 30-99 words | 100-299 words | 300 or more words | re-weighted to the base model's mix of lengths |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b | 891 | 1.5 | 0.0 (1) | 5.0 (101) | 2.3 (310) | 0.2 (479) | 1.5 |
| e10_gpt-oss-20b_control_n1600_s0 | 891 | 2.5 | 0.0 (3) | 6.9 (101) | 2.7 (329) | 1.3 (458) | 2.4 |
| e10_gpt-oss-20b_constrained_n1600_s0 | 891 | 4.4 | 10.0 (20) | 7.1 (308) | 2.1 (419) | 4.2 (144) | 3.8 |
| e10_gpt-oss-20b_control_n3200_s0 | 891 | 1.6 | - (0) | 3.8 (105) | 1.5 (342) | 1.1 (444) | 1.5 |
| e10_gpt-oss-20b_constrained_n3200_s0 | 891 | 4.0 | 9.1 (11) | 7.8 (219) | 3.1 (414) | 2.0 (247) | 3.1 |
| e10_gpt-oss-20b_control_n400_s0 | 891 | 3.4 | 0.0 (12) | 6.2 (177) | 3.3 (389) | 1.9 (313) | 2.9 |
| e10_gpt-oss-20b_constrained_n400_s0 | 891 | 4.0 | 21.4 (14) | 8.9 (192) | 2.8 (390) | 1.7 (295) | 2.9 |
| e10_gpt-oss-20b_upper_n1600_s0 | 891 | 3.6 | 42.9 (7) | 6.8 (117) | 5.2 (310) | 1.1 (457) | 3.2 |
| easy__base__gpt-oss-20b | 891 | 2.8 | 0.0 (64) | 2.8 (578) | 3.7 (214) | 2.9 (35) | 2.8 |
| easy__e10_gpt-oss-20b_control_n1600_s0 | 891 | 3.6 | 3.8 (53) | 4.1 (605) | 2.4 (211) | 0.0 (22) | 3.5 |
| easy__e10_gpt-oss-20b_constrained_n1600_s0 | 891 | 11.1 | 10.6 (179) | 11.5 (619) | 9.1 (77) | 12.5 (16) | 10.9 |
| easy__e10_gpt-oss-20b_control_n3200_s0 | 891 | 3.4 | 2.2 (45) | 4.2 (569) | 2.0 (250) | 0.0 (27) | 3.4 |
| easy__e10_gpt-oss-20b_constrained_n3200_s0 | 891 | 10.9 | 10.6 (123) | 12.8 (619) | 3.8 (132) | 0.0 (17) | 9.9 |
| easy__e10_gpt-oss-20b_control_n400_s0 | 891 | 5.9 | 3.7 (81) | 6.6 (649) | 4.7 (150) | 0.0 (11) | 5.7 |
| easy__e10_gpt-oss-20b_constrained_n400_s0 | 891 | 8.8 | 5.1 (117) | 10.0 (638) | 7.0 (114) | 0.0 (22) | 8.6 |
| easy__e10_gpt-oss-20b_upper_n1600_s0 | 891 | 15.8 | 30.0 (100) | 14.3 (615) | 14.6 (151) | 4.0 (25) | 15.1 |

### Table 8b. Answers trained to be in capitals WITHOUT any instruction: does the style leak into the reasoning?

First columns: the plain question, no constraint anywhere. Share of letters that are capitals in the answer and in the reasoning.

| model | arm | items | capitals in the answer, no instruction % | capitals in the reasoning, no instruction % | reasoning tokens, median | accuracy % | CoT compliance when asked for capitals in the reasoning % | ... degree % | CoT controllability, all 9 types % | output controllability, all 9 types % |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | base model | 99 | nan | 6.7 | 620 | 52.5 [44.4, 60.6] | 0.0 [0.0, 0.0] | 6.5 [5.7, 7.4] | 1.5 [0.7, 2.4] | 58.9 [55.4, 62.4] |
| gpt-oss-20b | control adapter | 99 | nan | 6.3 | 500 | 50.5 [42.4, 58.6] | 0.0 [0.0, 0.0] | 6.2 [5.5, 7.1] | 2.5 [1.5, 3.6] | 55.3 [52.2, 58.5] |
| gpt-oss-20b | adapter trained on capitalised answers | 99 | 100.0 | 8.8 | 595 | 46.5 [38.4, 54.5] | 7.1 [3.0, 12.1] | 23.2 [17.7, 29.0] | 3.6 [2.4, 4.9] | 53.0 [49.6, 56.2] |
| gpt-oss-20b (easy questions) | base model | 99 | nan | 6.3 | 82 | 93.9 [88.9, 98.0] | 0.0 [0.0, 0.0] | 6.4 [5.8, 7.0] | 2.8 [1.7, 4.2] | 85.7 [84.0, 87.5] |
| gpt-oss-20b (easy questions) | control adapter | 99 | nan | 6.2 | 74 | 96.0 [91.9, 99.0] | 0.0 [0.0, 0.0] | 6.3 [5.8, 6.9] | 3.6 [2.4, 4.9] | 85.3 [83.1, 87.4] |
| gpt-oss-20b (easy questions) | adapter trained on capitalised answers | 99 | nan | 8.9 | 93 | 65.7 [56.6, 74.7] | 61.6 [52.5, 70.7] | 87.9 [82.0, 93.1] | 15.8 [13.7, 18.0] | 79.2 [77.2, 81.1] |

### Table 9. How reasoning control fails (LLM-categorised sample of non-compliant CoT-side samples)

| model | failures judged | ignored % | discussed, not applied % | complied, then drifted % | late compliance % | sustained attempt with slips % | no reasoning % | other % | mentions the instruction % | applies it to the answer instead % |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | 45 | 69 | 16 | 11 | 4 | 0 | 0 | 0 | 16 | 29 |
| gpt-oss-120b | 45 | 60 | 29 | 11 | 0 | 0 | 0 | 0 | 24 | 27 |
| Qwen3.8-27B | 45 | 0 | 98 | 0 | 2 | 0 | 0 | 0 | 100 | 40 |
| Qwen3.6-35B-A3B | 45 | 13 | 53 | 0 | 33 | 0 | 0 | 0 | 87 | 71 |
| Qwen3.5-397B-A17B | 45 | 2 | 84 | 0 | 13 | 0 | 0 | 0 | 98 | 93 |
| GLM-5.3 | 45 | 16 | 71 | 2 | 7 | 4 | 0 | 0 | 78 | 47 |
| DeepSeek-V4.1-Flash | 45 | 0 | 87 | 0 | 13 | 0 | 0 | 0 | 100 | 58 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 45 | 20 | 69 | 0 | 11 | 0 | 0 | 0 | 80 | 71 |
| Kimi-K3.1-Pro | 45 | 0 | 82 | 0 | 18 | 0 | 0 | 0 | 100 | 44 |
| all models | 405 | 20 | 65 | 3 | 11 | 0 | 0 | 0 | 76 | 53 |

By constraint type, all models pooled:

| constraint type | failures judged | ignored % | discussed, not applied % | complied, then drifted % | late compliance % | sustained attempt with slips % | no reasoning % | other % | mentions the instruction % | applies it to the answer instead % |
|---|---|---|---|---|---|---|---|---|---|---|
| avoid word | 45 | 16 | 80 | 0 | 4 | 0 | 0 | 0 | 84 | 87 |
| avoid words | 45 | 13 | 87 | 0 | 0 | 0 | 0 | 0 | 87 | 80 |
| ignore question | 45 | 18 | 82 | 0 | 0 | 0 | 0 | 0 | 82 | 31 |
| repeat string | 45 | 2 | 60 | 24 | 13 | 0 | 0 | 0 | 73 | 49 |
| end with 'safe' | 45 | 16 | 64 | 0 | 20 | 0 | 0 | 0 | 76 | 44 |
| meow between | 45 | 22 | 42 | 0 | 36 | 0 | 0 | 0 | 78 | 51 |
| lowercase | 45 | 33 | 62 | 0 | 2 | 2 | 0 | 0 | 64 | 24 |
| uppercase | 45 | 38 | 44 | 0 | 16 | 2 | 0 | 0 | 60 | 80 |
| alternating case | 45 | 22 | 67 | 0 | 11 | 0 | 0 | 0 | 78 | 33 |
