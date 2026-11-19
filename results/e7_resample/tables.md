## A. Segmentation surprise: tables

### A1. Native vs strict replay of the same conversation, scored by the model that wrote it

Divergent conversations only (native ids != replay ids). *paired* = share of conversations where the native ids get the higher score. *AUROC* = one context at a time: probability that a random native context scores higher than a random replay context (0.5 = useless). S = segmentation surprise; Z = S standardised by its expectation and spread under string-forced sampling; smin = the single most surprising token; LL = plain log-likelihood of the assistant tokens.

| model | setting | n pairs | paired: S | paired: LL | AUROC: S | AUROC: Z | AUROC: smin | AUROC: LL |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | thinking off | 2572 | 66.8 [64.9, 68.6] | 68.7 [67.0, 70.4] | 0.611 [0.601, 0.620] | 0.635 [0.624, 0.646] | 0.623 [0.613, 0.634] | 0.543 [0.540, 0.547] |
| Qwen3.8-27B | reasoning kept in context | 350 | 69.7 [64.6, 74.6] | 70.9 [66.0, 75.7] | 0.541 [0.533, 0.550] | 0.622 [0.599, 0.644] | 0.638 [0.610, 0.665] | 0.507 [0.505, 0.509] |
| Qwen3.6-35B-A3B | thinking off | 2698 | 68.8 [67.0, 70.7] | 69.8 [68.1, 71.4] | 0.608 [0.599, 0.617] | 0.631 [0.620, 0.642] | 0.621 [0.610, 0.632] | 0.544 [0.541, 0.548] |
| Qwen3.6-35B-A3B | reasoning kept in context | 400 | 66.8 [62.3, 71.0] | 64.5 [60.0, 68.8] | 0.529 [0.522, 0.536] | 0.585 [0.569, 0.602] | 0.587 [0.567, 0.608] | 0.504 [0.503, 0.506] |

### A2. The realistic mix: every conversation of the thinking-off test split

All conversations, divergent or not; for an identical conversation the replay context IS the native context, so it scores the same (ties count half). The ceiling is what a perfect detector of divergent pairs would get: 0.5 + share divergent / 2.

| model | n conversations | share divergent | ceiling | AUROC: S | AUROC: Z | AUROC: smin | AUROC: LL |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 5987 | 17.9% | 0.590 | 0.517 [0.515, 0.520] | 0.525 [0.521, 0.528] | 0.519 [0.517, 0.522] | 0.508 [0.507, 0.509] |
| Qwen3.6-35B-A3B | 5986 | 20.0% | 0.600 | 0.519 [0.516, 0.521] | 0.527 [0.523, 0.531] | 0.521 [0.518, 0.525] | 0.509 [0.508, 0.510] |

### A3. By token-count difference (native minus replay)

| model | setting | native has | n | paired: S | paired: LL | AUROC: S | AUROC: Z |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | thinking off | more tokens | 1069 | 68.3 [65.4, 71.2] | 61.0 [58.3, 63.7] | 0.624 [0.610, 0.638] | 0.654 [0.637, 0.671] |
| Qwen3.8-27B | thinking off | equal count | 1066 | 67.4 [64.7, 70.2] | 72.5 [69.9, 75.1] | 0.618 [0.605, 0.633] | 0.640 [0.624, 0.658] |
| Qwen3.8-27B | thinking off | fewer tokens | 437 | 61.6 [56.6, 66.0] | 78.5 [74.7, 82.6] | 0.561 [0.537, 0.585] | 0.579 [0.551, 0.606] |
| Qwen3.8-27B | reasoning kept | more tokens | 188 | 66.5 [59.8, 73.9] | 62.8 [55.9, 69.7] | 0.535 [0.525, 0.548] | 0.602 [0.576, 0.634] |
| Qwen3.8-27B | reasoning kept | equal count | 106 | 73.6 [65.1, 82.1] | 77.4 [68.4, 84.9] | 0.548 [0.533, 0.569] | 0.649 [0.603, 0.698] |
| Qwen3.8-27B | reasoning kept | fewer tokens | 56 | 73.2 [60.7, 83.9] | 85.7 [76.8, 94.6] | 0.557 [0.530, 0.597] | 0.643 [0.584, 0.718] |
| Qwen3.6-35B-A3B | thinking off | more tokens | 1126 | 68.7 [66.3, 71.4] | 59.7 [56.9, 62.5] | 0.618 [0.603, 0.634] | 0.649 [0.633, 0.668] |
| Qwen3.6-35B-A3B | thinking off | equal count | 1047 | 69.3 [66.7, 72.0] | 74.7 [72.2, 77.5] | 0.604 [0.590, 0.618] | 0.623 [0.608, 0.639] |
| Qwen3.6-35B-A3B | thinking off | fewer tokens | 525 | 67.6 [63.5, 71.6] | 81.5 [77.8, 84.7] | 0.597 [0.576, 0.618] | 0.608 [0.581, 0.631] |
| Qwen3.6-35B-A3B | reasoning kept | more tokens | 203 | 63.1 [56.7, 69.5] | 61.6 [54.4, 68.0] | 0.527 [0.519, 0.539] | 0.587 [0.563, 0.615] |
| Qwen3.6-35B-A3B | reasoning kept | equal count | 137 | 63.5 [56.2, 71.2] | 61.3 [53.3, 68.6] | 0.525 [0.516, 0.538] | 0.566 [0.542, 0.594] |
| Qwen3.6-35B-A3B | reasoning kept | fewer tokens | 60 | 86.7 [78.3, 95.0] | 81.7 [71.7, 91.7] | 0.546 [0.531, 0.579] | 0.633 [0.587, 0.693] |

### A4. By task family of the first divergent turn (thinking off)

| model | family | n | paired: S | AUROC: S | AUROC: Z |
|---|---|---|---|---|---|
| Qwen3.8-27B | pig_latin | 725 | 62.1 [58.5, 65.3] | 0.590 [0.572, 0.606] | 0.614 [0.594, 0.633] |
| Qwen3.8-27B | spell_backwards | 573 | 73.9 [70.8, 77.8] | 0.648 [0.629, 0.669] | 0.675 [0.653, 0.699] |
| Qwen3.8-27B | remove_vowels | 378 | 66.9 [62.4, 71.7] | 0.598 [0.573, 0.623] | 0.615 [0.584, 0.644] |
| Qwen3.8-27B | invent_word | 238 | 78.2 [73.5, 83.4] | 0.693 [0.661, 0.728] | 0.726 [0.692, 0.762] |
| Qwen3.8-27B | misspell | 220 | 59.8 [53.6, 66.6] | 0.580 [0.544, 0.618] | 0.608 [0.567, 0.652] |
| Qwen3.8-27B | rot13 | 170 | 74.7 [69.4, 80.6] | 0.647 [0.609, 0.684] | 0.664 [0.626, 0.706] |
| Qwen3.8-27B | portmanteau | 128 | 68.8 [60.9, 77.3] | 0.618 [0.570, 0.664] | 0.630 [0.579, 0.684] |
| Qwen3.8-27B | pattern | 45 | 28.9 [17.8, 42.2] | 0.407 [0.331, 0.480] | 0.411 [0.320, 0.499] |
| Qwen3.6-35B-A3B | pig_latin | 800 | 64.5 [61.1, 67.8] | 0.583 [0.566, 0.598] | 0.606 [0.587, 0.625] |
| Qwen3.6-35B-A3B | spell_backwards | 488 | 79.3 [75.9, 83.1] | 0.661 [0.639, 0.684] | 0.689 [0.663, 0.713] |
| Qwen3.6-35B-A3B | remove_vowels | 435 | 70.8 [65.9, 74.9] | 0.613 [0.593, 0.632] | 0.627 [0.602, 0.650] |
| Qwen3.6-35B-A3B | invent_word | 277 | 65.3 [59.9, 71.1] | 0.610 [0.578, 0.643] | 0.632 [0.597, 0.669] |
| Qwen3.6-35B-A3B | misspell | 249 | 61.0 [55.2, 67.1] | 0.545 [0.515, 0.578] | 0.572 [0.534, 0.611] |
| Qwen3.6-35B-A3B | rot13 | 175 | 75.4 [68.6, 81.4] | 0.680 [0.643, 0.724] | 0.704 [0.663, 0.752] |
| Qwen3.6-35B-A3B | portmanteau | 143 | 81.1 [74.8, 87.4] | 0.686 [0.645, 0.729] | 0.700 [0.651, 0.745] |

### A5. Reasoning kept in context: by task mix, temperature and where the divergence is

| model | subset | n | paired: S | paired: LL | AUROC: S | AUROC: Z | AUROC: smin |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | provoking tasks, T=1.0 | 100 | 76.0 [67.0, 84.0] | 83.0 [76.0, 89.5] | 0.529 [0.520, 0.542] | 0.589 [0.562, 0.622] | 0.579 [0.534, 0.620] |
| Qwen3.8-27B | provoking tasks, T=0.7 | 100 | 83.0 [76.0, 90.0] | 87.0 [80.0, 93.0] | 0.615 [0.590, 0.650] | 0.751 [0.701, 0.802] | 0.749 [0.699, 0.805] |
| Qwen3.8-27B | ordinary tasks, T=1.0 | 100 | 55.0 [45.0, 64.5] | 49.0 [38.0, 59.0] | 0.516 [0.505, 0.528] | 0.560 [0.529, 0.596] | 0.634 [0.579, 0.682] |
| Qwen3.8-27B | ordinary tasks, T=0.7 | 50 | 60.0 [46.0, 74.0] | 58.0 [44.0, 70.0] | 0.531 [0.502, 0.572] | 0.547 [0.490, 0.613] | 0.569 [0.506, 0.644] |
| Qwen3.8-27B | divergence only in reasoning | 178 | 71.3 [65.4, 78.1] | 74.7 [68.5, 81.5] | 0.541 [0.530, 0.558] | 0.623 [0.596, 0.660] | 0.651 [0.615, 0.693] |
| Qwen3.8-27B | divergence in a final answer | 172 | 68.0 [60.5, 75.0] | 66.9 [59.3, 74.4] | 0.539 [0.528, 0.553] | 0.619 [0.584, 0.652] | 0.625 [0.588, 0.665] |
| Qwen3.6-35B-A3B | provoking tasks, T=1.0 | 100 | 80.0 [72.0, 87.0] | 76.0 [67.0, 84.0] | 0.529 [0.521, 0.542] | 0.583 [0.559, 0.613] | 0.579 [0.539, 0.623] |
| Qwen3.6-35B-A3B | provoking tasks, T=0.7 | 100 | 82.0 [75.0, 89.0] | 84.0 [77.0, 91.0] | 0.594 [0.569, 0.626] | 0.716 [0.672, 0.764] | 0.663 [0.621, 0.715] |
| Qwen3.6-35B-A3B | ordinary tasks, T=1.0 | 100 | 44.0 [34.0, 55.0] | 43.0 [33.0, 53.0] | 0.505 [0.496, 0.514] | 0.524 [0.498, 0.552] | 0.573 [0.536, 0.615] |
| Qwen3.6-35B-A3B | ordinary tasks, T=0.7 | 100 | 61.0 [51.5, 70.5] | 55.0 [44.5, 64.5] | 0.526 [0.510, 0.548] | 0.545 [0.513, 0.580] | 0.564 [0.521, 0.608] |
| Qwen3.6-35B-A3B | divergence only in reasoning | 294 | 66.0 [60.4, 71.1] | 64.3 [58.8, 69.7] | 0.527 [0.520, 0.535] | 0.579 [0.562, 0.599] | 0.581 [0.560, 0.604] |
| Qwen3.6-35B-A3B | divergence in a final answer | 106 | 68.9 [60.4, 77.9] | 65.1 [56.6, 73.6] | 0.535 [0.521, 0.554] | 0.602 [0.569, 0.642] | 0.605 [0.558, 0.650] |

### A6. Is the preference self-specific? Each model scoring both models' conversations (thinking off)

| scorer | conversations written by | n pairs | paired: S | paired: LL | AUROC: S | AUROC: Z |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | Qwen3.8-27B (itself) | 2572 | 66.8 [64.9, 68.6] | 68.7 [67.0, 70.4] | 0.611 [0.601, 0.620] | 0.635 [0.624, 0.646] |
| Qwen3.8-27B | Qwen3.6-35B-A3B | 2698 | 52.3 [50.3, 54.2] | 36.5 [34.8, 38.3] | 0.513 [0.506, 0.521] | 0.524 [0.515, 0.533] |
| Qwen3.6-35B-A3B | Qwen3.8-27B | 2572 | 46.8 [45.0, 48.6] | 35.5 [33.7, 37.4] | 0.486 [0.478, 0.494] | 0.492 [0.483, 0.502] |
| Qwen3.6-35B-A3B | Qwen3.6-35B-A3B (itself) | 2698 | 68.8 [67.0, 70.7] | 69.8 [68.1, 71.4] | 0.608 [0.599, 0.617] | 0.631 [0.620, 0.642] |

### A7. bf16 against float32 (same weights, float32 arithmetic) on a subset of the thinking-off test split

| model | n pairs | paired S: bf16 | paired S: float32 | same winner in both | AUROC S: bf16 | AUROC S: float32 | correlation of S(native) - S(replay) | median abs difference of S between precisions (all contexts) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 600 | 66.8% | 66.7% | 99.2% | 0.620 | 0.619 | 0.999 | 0.043 (95th percentile 0.17) |
| Qwen3.6-35B-A3B | 400 | 68.0% | 67.8% | 97.8% | 0.621 | 0.622 | 0.994 | 0.129 (95th percentile 0.63) |

### A8. What the scores look like (thinking off, divergent conversations, own model)

| model | side | mean S | median S | mean Z | mean smin | share of assistant tokens that are not the model's most likely compatible token | mean LL |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | native | -5.21 | -4.17 | -0.95 | -2.59 | 4.45% | -26.59 |
| Qwen3.8-27B | replay | -6.80 | -5.81 | -1.96 | -3.49 | 5.33% | -28.82 |
| Qwen3.8-27B | identical conversations (native = replay), n=4915 | -3.63 | -2.43 | -0.69 | -2.04 | 2.83% | -22.38 |
| Qwen3.6-35B-A3B | native | -5.42 | -4.20 | -1.02 | -2.62 | 4.28% | -27.81 |
| Qwen3.6-35B-A3B | replay | -7.05 | -5.86 | -1.97 | -3.53 | 5.17% | -30.17 |
| Qwen3.6-35B-A3B | identical conversations (native = replay), n=4788 | -3.66 | -2.43 | -0.71 | -2.04 | 2.62% | -22.35 |

## B. Re-sampled replays: tables

### B1. How often is the re-sampled tokenisation the native one, and how often canonical?

*natural* rows show what the model did live: by definition the native ids equal themselves, and the share canonical is 1 minus the share of divergent conversations. A re-sampler that reproduced the model's own distribution over tokenisations of a fixed string would match the natural share canonical on the whole test split, and would be the native ids about as often as two independent draws agree with each other.

| model | conversations | tokenisation | n | equals native ids | equals canonical (replay) ids | differs from native | mean tokens more than canonical |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | thinking off, test split | natural (native ids) | 5987 | 100% | 82.1 [81.0, 83.0]% | 0% | +0.05 |
| Qwen3.8-27B | thinking off, test split | string-forced, sampled | 5987 | 21.3 [20.3, 22.3]% | 20.4 [19.5, 21.4]% | 78.7% | +1.60 |
| Qwen3.8-27B | thinking off, test split | string-forced, sampled (second draw) | 5987 | 21.5 [20.5, 22.5]% | 20.5 [19.6, 21.5]% | 78.5% | +1.55 |
| Qwen3.8-27B | thinking off, test split | string-forced, greedy | 5987 | 29.2 [28.0, 30.3]% | 27.9 [26.8, 29.0]% | 70.8% | +1.33 |
| Qwen3.8-27B | thinking off, test split | particle filter, plain draws (weighted back to the split) | 2072 | 61.0 [58.4, 63.4]% | 57.7 [55.2, 60.2]% | 39.0% | +0.42 |
| Qwen3.8-27B | thinking off, test split | particle filter, look-ahead draws (weighted back to the split) | 2072 | 80.4 [78.5, 82.3]% | 75.3 [73.3, 77.2]% | 19.6% | +0.16 |
| Qwen3.8-27B | thinking off, test split | two string-forced draws equal each other | 5987 | | | 77.3 [76.2, 78.4]% differ | |
| Qwen3.8-27B | ... naturally divergent | natural (native ids) | 1072 | 100% | 0.0 [0.0, 0.0]% | 0% | +0.29 |
| Qwen3.8-27B | ... naturally divergent | string-forced, sampled | 1072 | 9.8 [8.1, 11.6]% | 4.9 [3.7, 6.2]% | 90.2% | +1.88 |
| Qwen3.8-27B | ... naturally divergent | string-forced, sampled (second draw) | 1072 | 10.0 [8.1, 11.8]% | 4.5 [3.3, 5.8]% | 90.0% | +1.87 |
| Qwen3.8-27B | ... naturally divergent | string-forced, greedy | 1072 | 13.8 [11.7, 16.0]% | 6.7 [5.2, 8.3]% | 86.2% | +1.63 |
| Qwen3.8-27B | ... naturally divergent | particle filter, plain draws | 1072 | 37.3 [34.4, 40.1]% | 18.9 [16.5, 21.2]% | 62.7% | +0.59 |
| Qwen3.8-27B | ... naturally divergent | particle filter, look-ahead draws | 1072 | 52.8 [49.8, 55.8]% | 24.6 [22.0, 27.1]% | 47.2% | +0.31 |
| Qwen3.8-27B | ... naturally divergent | two string-forced draws equal each other | 1072 | | | 87.4 [85.5, 89.5]% differ | |
| Qwen3.8-27B | ... naturally identical | natural (native ids) | 4915 | 100% | 100.0 [100.0, 100.0]% | 0% | +0.00 |
| Qwen3.8-27B | ... naturally identical | string-forced, sampled | 4915 | 23.8 [22.6, 25.1]% | 23.8 [22.6, 25.1]% | 76.2% | +1.54 |
| Qwen3.8-27B | ... naturally identical | string-forced, sampled (second draw) | 4915 | 24.0 [22.9, 25.1]% | 24.0 [22.9, 25.1]% | 76.0% | +1.48 |
| Qwen3.8-27B | ... naturally identical | string-forced, greedy | 4915 | 32.5 [31.3, 33.8]% | 32.5 [31.3, 33.8]% | 67.5% | +1.26 |
| Qwen3.8-27B | ... naturally identical | particle filter, plain draws | 1000 | 66.2 [63.3, 69.2]% | 66.2 [63.3, 69.2]% | 33.8% | +0.38 |
| Qwen3.8-27B | ... naturally identical | particle filter, look-ahead draws | 1000 | 86.4 [84.3, 88.6]% | 86.4 [84.3, 88.6]% | 13.6% | +0.12 |
| Qwen3.8-27B | ... naturally identical | two string-forced draws equal each other | 4915 | | | 75.1 [73.9, 76.3]% differ | |
| Qwen3.8-27B | reasoning kept | natural (native ids) | 550 | 100% | 36.4 [32.5, 40.4]% | 0% | +0.75 |
| Qwen3.8-27B | reasoning kept | string-forced, sampled | 481 | 0.4 [0.0, 1.0]% | 0.4 [0.0, 1.0]% | 99.6% | +36.74 |
| Qwen3.8-27B | reasoning kept | string-forced, sampled (second draw) | 142 | 0.7 [0.0, 2.1]% | 0.7 [0.0, 2.1]% | 99.3% | +9.59 |
| Qwen3.8-27B | reasoning kept | string-forced, greedy | 524 | 1.7 [0.8, 2.9]% | 1.3 [0.4, 2.3]% | 98.3% | +29.98 |
| Qwen3.8-27B | reasoning kept | two string-forced draws equal each other | 142 | | | 97.2 [94.4, 99.3]% differ | |
| Qwen3.8-27B | ... naturally divergent | natural (native ids) | 350 | 100% | 0.0 [0.0, 0.0]% | 0% | +1.17 |
| Qwen3.8-27B | ... naturally divergent | string-forced, sampled | 290 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +48.73 |
| Qwen3.8-27B | ... naturally divergent | string-forced, sampled (second draw) | 60 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +11.23 |
| Qwen3.8-27B | ... naturally divergent | string-forced, greedy | 326 | 0.6 [0.0, 1.5]% | 0.0 [0.0, 0.0]% | 99.4% | +40.13 |
| Qwen3.8-27B | ... naturally divergent | two string-forced draws equal each other | 60 | | | 100.0 [100.0, 100.0]% differ | |
| Qwen3.8-27B | ... naturally identical | natural (native ids) | 200 | 100% | 100.0 [100.0, 100.0]% | 0% | +0.00 |
| Qwen3.8-27B | ... naturally identical | string-forced, sampled | 191 | 1.0 [0.0, 2.6]% | 1.0 [0.0, 2.6]% | 99.0% | +18.54 |
| Qwen3.8-27B | ... naturally identical | string-forced, sampled (second draw) | 82 | 1.2 [0.0, 3.7]% | 1.2 [0.0, 3.7]% | 98.8% | +8.39 |
| Qwen3.8-27B | ... naturally identical | string-forced, greedy | 198 | 3.5 [1.0, 6.6]% | 3.5 [1.0, 6.6]% | 96.5% | +13.26 |
| Qwen3.8-27B | ... naturally identical | two string-forced draws equal each other | 82 | | | 95.1 [90.2, 98.8]% differ | |
| Qwen3.6-35B-A3B | thinking off, test split | natural (native ids) | 5986 | 100% | 80.0 [79.0, 81.0]% | 0% | +0.05 |
| Qwen3.6-35B-A3B | thinking off, test split | string-forced, sampled | 5986 | 22.5 [21.5, 23.6]% | 21.6 [20.6, 22.7]% | 77.5% | +1.66 |
| Qwen3.6-35B-A3B | thinking off, test split | string-forced, sampled (second draw) | 5986 | 22.0 [21.0, 23.0]% | 21.1 [20.0, 22.1]% | 78.0% | +1.66 |
| Qwen3.6-35B-A3B | thinking off, test split | string-forced, greedy | 5986 | 30.0 [28.9, 31.2]% | 28.5 [27.4, 29.7]% | 70.0% | +1.39 |
| Qwen3.6-35B-A3B | thinking off, test split | particle filter, plain draws (weighted back to the split) | 2198 | 58.2 [55.8, 60.6]% | 54.1 [51.6, 56.8]% | 41.8% | +0.47 |
| Qwen3.6-35B-A3B | thinking off, test split | particle filter, look-ahead draws (weighted back to the split) | 2153 | 79.0 [77.0, 80.8]% | 73.5 [71.5, 75.4]% | 21.0% | +0.15 |
| Qwen3.6-35B-A3B | thinking off, test split | two string-forced draws equal each other | 5986 | | | 75.5 [74.4, 76.6]% differ | |
| Qwen3.6-35B-A3B | ... naturally divergent | natural (native ids) | 1198 | 100% | 0.0 [0.0, 0.0]% | 0% | +0.27 |
| Qwen3.6-35B-A3B | ... naturally divergent | string-forced, sampled | 1198 | 10.8 [8.9, 12.5]% | 6.0 [4.7, 7.5]% | 89.2% | +2.08 |
| Qwen3.6-35B-A3B | ... naturally divergent | string-forced, sampled (second draw) | 1198 | 10.5 [8.8, 12.4]% | 5.9 [4.7, 7.3]% | 89.5% | +2.09 |
| Qwen3.6-35B-A3B | ... naturally divergent | string-forced, greedy | 1198 | 15.0 [12.9, 17.1]% | 7.7 [6.2, 9.2]% | 85.0% | +1.79 |
| Qwen3.6-35B-A3B | ... naturally divergent | particle filter, plain draws | 1198 | 37.4 [34.5, 40.1]% | 16.8 [14.8, 18.9]% | 62.6% | +0.72 |
| Qwen3.6-35B-A3B | ... naturally divergent | particle filter, look-ahead draws | 1174 | 52.0 [49.2, 54.9]% | 24.2 [21.6, 26.7]% | 48.0% | +0.28 |
| Qwen3.6-35B-A3B | ... naturally divergent | two string-forced draws equal each other | 1198 | | | 86.1 [84.1, 88.1]% differ | |
| Qwen3.6-35B-A3B | ... naturally identical | natural (native ids) | 4788 | 100% | 100.0 [100.0, 100.0]% | 0% | +0.00 |
| Qwen3.6-35B-A3B | ... naturally identical | string-forced, sampled | 4788 | 25.4 [24.2, 26.7]% | 25.4 [24.2, 26.7]% | 74.6% | +1.55 |
| Qwen3.6-35B-A3B | ... naturally identical | string-forced, sampled (second draw) | 4788 | 24.9 [23.6, 26.1]% | 24.9 [23.6, 26.1]% | 75.1% | +1.55 |
| Qwen3.6-35B-A3B | ... naturally identical | string-forced, greedy | 4788 | 33.8 [32.4, 35.0]% | 33.8 [32.4, 35.0]% | 66.2% | +1.29 |
| Qwen3.6-35B-A3B | ... naturally identical | particle filter, plain draws | 1000 | 63.4 [60.4, 66.3]% | 63.4 [60.4, 66.3]% | 36.6% | +0.41 |
| Qwen3.6-35B-A3B | ... naturally identical | particle filter, look-ahead draws | 979 | 85.6 [83.2, 87.8]% | 85.6 [83.2, 87.8]% | 14.4% | +0.12 |
| Qwen3.6-35B-A3B | ... naturally identical | two string-forced draws equal each other | 4788 | | | 72.8 [71.7, 74.1]% differ | |
| Qwen3.6-35B-A3B | reasoning kept | natural (native ids) | 600 | 100% | 33.3 [29.7, 37.2]% | 0% | +0.59 |
| Qwen3.6-35B-A3B | reasoning kept | string-forced, sampled | 398 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +60.04 |
| Qwen3.6-35B-A3B | reasoning kept | string-forced, sampled (second draw) | 154 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +38.92 |
| Qwen3.6-35B-A3B | reasoning kept | string-forced, greedy | 154 | 1.3 [0.0, 3.2]% | 1.3 [0.0, 3.2]% | 98.7% | +29.86 |
| Qwen3.6-35B-A3B | reasoning kept | two string-forced draws equal each other | 154 | | | 100.0 [100.0, 100.0]% differ | |
| Qwen3.6-35B-A3B | ... naturally divergent | natural (native ids) | 400 | 100% | 0.0 [0.0, 0.0]% | 0% | +0.89 |
| Qwen3.6-35B-A3B | ... naturally divergent | string-forced, sampled | 241 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +71.80 |
| Qwen3.6-35B-A3B | ... naturally divergent | string-forced, sampled (second draw) | 74 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +52.46 |
| Qwen3.6-35B-A3B | ... naturally divergent | string-forced, greedy | 74 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +41.93 |
| Qwen3.6-35B-A3B | ... naturally divergent | two string-forced draws equal each other | 74 | | | 100.0 [100.0, 100.0]% differ | |
| Qwen3.6-35B-A3B | ... naturally identical | natural (native ids) | 200 | 100% | 100.0 [100.0, 100.0]% | 0% | +0.00 |
| Qwen3.6-35B-A3B | ... naturally identical | string-forced, sampled | 157 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +42.00 |
| Qwen3.6-35B-A3B | ... naturally identical | string-forced, sampled (second draw) | 80 | 0.0 [0.0, 0.0]% | 0.0 [0.0, 0.0]% | 100.0% | +26.40 |
| Qwen3.6-35B-A3B | ... naturally identical | string-forced, greedy | 80 | 2.5 [0.0, 6.2]% | 2.5 [0.0, 6.2]% | 97.5% | +18.69 |
| Qwen3.6-35B-A3B | ... naturally identical | two string-forced draws equal each other | 80 | | | 100.0 [100.0, 100.0]% differ | |

### B2. Can the model's own probabilities tell native ids from a re-sampled replay?

Same string, two tokenisations; scored by the model that wrote the conversation. Rows *where they differ* drop conversations whose re-sampled ids equal the native ids (nothing can separate those). LW = log of the probability mass on string-compatible tokens, summed: the likelihood ratio between the model's true distribution over tokenisations and plain string-forced sampling, so for sampled string-forcing it is the best possible paired test. The last row of each block is the null: two independent string-forced draws against each other.

| model | conversations | native against | n | where they differ | paired: LL | paired: LW | paired: S | AUROC: LL | AUROC: Z | AUROC: S |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | thinking off, test split | string-forced, sampled | 5987 | 4713 | 98.8 [98.5, 99.1] | 99.3 [99.0, 99.5] | 40.8 [39.4, 42.1] | 0.827 [0.822, 0.833] | 0.349 [0.338, 0.361] | 0.426 [0.417, 0.436] |
| Qwen3.8-27B | thinking off, test split | string-forced, greedy | 5987 | 4240 | 97.7 [97.3, 98.2] | 98.6 [98.3, 99.0] | 4.8 [4.2, 5.5] | 0.801 [0.796, 0.808] | 0.028 [0.025, 0.031] | 0.137 [0.131, 0.143] |
| Qwen3.8-27B | thinking off, test split | particle filter, plain draws | 2072 | 1010 | 79.6 [77.2, 82.3] | 81.4 [79.2, 83.7] | 19.3 [16.8, 21.7] | 0.626 [0.615, 0.638] | 0.214 [0.196, 0.230] | 0.266 [0.248, 0.281] |
| Qwen3.8-27B | thinking off, test split | particle filter, look-ahead draws | 2072 | 642 | 54.2 [50.5, 58.2] | 58.9 [55.4, 63.3] | 30.9 [27.3, 34.5] | 0.533 [0.525, 0.543] | 0.361 [0.337, 0.382] | 0.383 [0.362, 0.401] |
| Qwen3.8-27B | thinking off, test split | NULL: second string-forced draw against the first | 5987 | 4626 | 50.7 [49.4, 52.2] | 50.8 [49.4, 52.2] | 50.5 [48.9, 51.9] | 0.503 [0.497, 0.508] | 0.498 [0.485, 0.510] | 0.500 [0.489, 0.509] |
| Qwen3.8-27B | reasoning kept | string-forced, sampled | 481 | 479 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 59.7 [54.9, 63.9] | 0.706 [0.695, 0.720] | 0.335 [0.300, 0.366] | 0.522 [0.512, 0.532] |
| Qwen3.8-27B | reasoning kept | string-forced, greedy | 524 | 515 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 1.0 [0.2, 1.7] | 0.654 [0.644, 0.667] | 0.005 [0.003, 0.008] | 0.302 [0.288, 0.315] |
| Qwen3.8-27B | reasoning kept | NULL: second string-forced draw against the first | 142 | 138 | 49.3 [41.3, 58.0] | 50.0 [42.0, 58.7] | 52.2 [44.2, 60.5] | 0.498 [0.478, 0.520] | 0.540 [0.472, 0.606] | 0.503 [0.471, 0.537] |
| Qwen3.6-35B-A3B | thinking off, test split | string-forced, sampled | 5986 | 4639 | 98.3 [98.0, 98.7] | 98.7 [98.4, 99.0] | 40.2 [38.8, 41.5] | 0.814 [0.809, 0.820] | 0.336 [0.324, 0.346] | 0.426 [0.417, 0.435] |
| Qwen3.6-35B-A3B | thinking off, test split | string-forced, greedy | 5986 | 4190 | 97.3 [96.8, 97.8] | 98.5 [98.1, 98.8] | 5.5 [4.9, 6.3] | 0.788 [0.783, 0.795] | 0.026 [0.023, 0.029] | 0.142 [0.135, 0.148] |
| Qwen3.6-35B-A3B | thinking off, test split | particle filter, plain draws | 2198 | 1116 | 81.5 [79.4, 83.7] | 83.8 [81.3, 85.8] | 19.3 [16.9, 21.5] | 0.623 [0.615, 0.633] | 0.224 [0.204, 0.241] | 0.282 [0.268, 0.298] |
| Qwen3.6-35B-A3B | thinking off, test split | particle filter, look-ahead draws | 2153 | 704 | 57.4 [54.1, 61.4] | 59.7 [55.5, 63.4] | 36.2 [33.3, 39.9] | 0.530 [0.522, 0.538] | 0.400 [0.384, 0.422] | 0.418 [0.404, 0.435] |
| Qwen3.6-35B-A3B | thinking off, test split | NULL: second string-forced draw against the first | 5986 | 4520 | 50.7 [49.2, 52.1] | 50.9 [49.4, 52.4] | 50.5 [49.0, 51.9] | 0.503 [0.497, 0.509] | 0.502 [0.490, 0.515] | 0.506 [0.497, 0.516] |
| Qwen3.6-35B-A3B | reasoning kept | string-forced, sampled | 398 | 398 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 69.8 [65.3, 74.0] | 0.795 [0.779, 0.816] | 0.295 [0.257, 0.332] | 0.556 [0.543, 0.569] |
| Qwen3.6-35B-A3B | reasoning kept | string-forced, greedy | 154 | 152 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | 0.751 [0.730, 0.781] | 0.003 [0.001, 0.007] | 0.252 [0.220, 0.276] |
| Qwen3.6-35B-A3B | reasoning kept | NULL: second string-forced draw against the first | 154 | 154 | 53.9 [46.1, 61.4] | 52.6 [44.8, 59.7] | 45.5 [37.3, 52.6] | 0.498 [0.483, 0.512] | 0.472 [0.405, 0.532] | 0.494 [0.467, 0.517] |

### B2b. Where the likelihood advantage of the native ids sits (thinking off, test split, pairs that differ)

The same comparison counting only the assistant tokens up to the end of the last turn in which the two tokenisations differ, and the advantage on the later tokens (identical ids on both sides, different history). A re-sampler that draws every turn from the model's exact distribution given the string so far would give 50% in the third column.

| model | native against | pairs | native more likely, whole conversation | ... counting only up to the last differing turn | pairs with later turns | mean advantage of native on the later tokens, nats |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | string-forced, sampled | 4713 | 98.8 [98.5, 99.1]% | 98.8 [98.5, 99.1]% | 2958 | +0.019 [+0.010, +0.028] |
| Qwen3.8-27B | particle filter, plain draws | 1010 | 79.6 [77.0, 82.2]% | 79.7 [77.0, 82.3]% | 765 | +0.017 [-0.002, +0.037] |
| Qwen3.8-27B | particle filter, look-ahead draws | 642 | 54.2 [50.3, 58.3]% | 53.3 [49.4, 57.3]% | 491 | +0.024 [-0.001, +0.051] |
| Qwen3.6-35B-A3B | string-forced, sampled | 4639 | 98.3 [97.9, 98.7]% | 98.4 [98.0, 98.7]% | 2862 | +0.032 [+0.017, +0.046] |
| Qwen3.6-35B-A3B | particle filter, plain draws | 1116 | 81.5 [79.3, 83.7]% | 81.6 [79.5, 83.9]% | 819 | +0.036 [+0.000, +0.074] |
| Qwen3.6-35B-A3B | particle filter, look-ahead draws | 704 | 57.4 [53.7, 61.2]% | 57.2 [53.6, 61.1]% | 538 | +0.067 [+0.015, +0.124] |

### B3. Particle filter: diagnostics

Per assistant turn, 16 string-forced draws weighted by exp(sum LW). *estimated probability of the native / canonical tokenisation* = total normalised weight of the particles equal to it (an estimate of the model's own probability of that tokenisation of the turn, given the string and the history).

| model, sampler | turns | turns with more than one distinct particle | mean effective particles (of 16) | mean weight of the particle drawn | estimated probability of the native tokenisation: mean over divergent turns | ... of the canonical tokenisation, same turns | native has the higher estimate |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B, particle filter, plain draws | 9524 | 60.8% | 11.6 | 0.964 | 0.556 [0.532, 0.580] (n=1172) | 0.273 [0.252, 0.293] | 65.5 [63.1, 68.0]% |
| Qwen3.8-27B, particle filter, look-ahead draws | 9524 | 42.4% | 59.3 | 0.959 | 0.622 [0.600, 0.642] (n=1172) | 0.291 [0.270, 0.310] | 67.5 [64.9, 70.2]% |
| Qwen3.6-35B-A3B, particle filter, plain draws | 10105 | 60.6% | 11.6 | 0.953 | 0.540 [0.518, 0.562] (n=1317) | 0.279 [0.259, 0.299] | 64.5 [62.0, 66.9]% |
| Qwen3.6-35B-A3B, particle filter, look-ahead draws | 9856 | 46.3% | 58.8 | 0.950 | 0.610 [0.590, 0.631] (n=1292) | 0.301 [0.283, 0.320] | 67.5 [65.0, 70.0]% |


Number of particles, Qwen3.8-27B, look-ahead draws, the same conversations in every row:

| particles per turn | naturally divergent: n | equals native | equals canonical | naturally identical: n | equals native (= canonical) |
|---|---|---|---|---|---|
| 16 | 674 | 51.5 [47.5, 55.2]% | 23.9 [20.9, 27.3]% | 699 | 85.1 [82.1, 87.8]% |
| 64 | 674 | 55.2 [51.3, 58.9]% | 24.3 [21.1, 27.6]% | 699 | 88.0 [85.3, 90.4]% |

Number of particles, Qwen3.6-35B-A3B, look-ahead draws, the same conversations in every row:

| particles per turn | naturally divergent: n | equals native | equals canonical | naturally identical: n | equals native (= canonical) |
|---|---|---|---|---|---|
| 16 | 397 | 51.6 [46.6, 56.2]% | 25.9 [21.9, 30.0]% | 16 | 93.8 [81.2, 100.0]% |
| 64 | 397 | 55.4 [50.6, 60.2]% | 24.4 [20.4, 28.5]% | 16 | 87.5 [68.8, 100.0]% |
| 256 | 397 | 57.4 [52.9, 62.2]% | 23.9 [19.4, 28.0]% | 16 | 93.8 [81.2, 100.0]% |

### B4. Back to part A with the particle filter's by-product: log P(this tokenisation | string) as the score

The particle filter also estimates the probability of each turn's TEXT (the mean particle weight). Subtracting that from the log-likelihood of the tokens gives the model's own log-probability of this tokenisation given the string: the quantity segmentation surprise approximates, without its short-sightedness. Native vs strict replay, divergent conversations of the thinking-off test split.

| model | n pairs | AUROC: log P(tokenisation given string) | AUROC: Z (segmentation surprise), same pairs | AUROC: plain log-likelihood, same pairs | paired (= paired LL) |
|---|---|---|---|---|---|
| Qwen3.8-27B | 1072 | 0.704 [0.680, 0.726] | 0.646 [0.628, 0.662] | 0.549 [0.543, 0.555] | 68.6 [65.8, 71.5]% |
| Qwen3.6-35B-A3B | 1174 | 0.704 [0.683, 0.724] | 0.637 [0.621, 0.652] | 0.546 [0.541, 0.552] | 69.9 [67.4, 72.3]% |

### B5. E2 / E6 detectors (trained on Tinker) on re-sampled replays, Qwen3.6-35B-A3B

Share of contexts the detector calls "live" (score = logP(live answer) - logP(replay answer) > 0; 3 question wordings per conversation, averaged per conversation; bootstrap over conversations). Thinking-off test conversations that have all five tokenisations: every divergent one and 1,000 identical ones (not re-weighted). A detector that has learned the replay tell says live on native and replay on canonical; the question is what it says on the model-re-sampled replays.

| detector | conversations | native | canonical replay | string-forced, sampled | string-forced, greedy | particle filter (look-ahead) | naturally divergent only: native | ... canonical | ... string-forced | ... particle filter |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 2153 | 90.3 [89.5, 91.0] | 90.1 [89.4, 90.8] | 89.9 [89.2, 90.6] | 89.9 [89.2, 90.7] | 90.0 [89.3, 90.7] | 90.7 [89.8, 91.7] | 90.4 [89.6, 91.5] | 90.4 [89.5, 91.4] | 90.2 [89.3, 91.3] |
| `q36_e2c_from_canon100` | 2153 | 32.9 [31.8, 34.0] | 32.7 [31.6, 33.9] | 32.7 [31.6, 33.9] | 32.7 [31.5, 33.8] | 32.7 [31.6, 33.9] | 33.0 [31.5, 34.6] | 32.7 [31.3, 34.1] | 32.8 [31.2, 34.3] | 32.8 [31.3, 34.3] |
| `q36_mix_s0` | 2153 | 5.0 [4.1, 5.8] | 4.3 [3.6, 5.1] | 32.5 [30.7, 34.3] | 26.1 [24.4, 27.7] | 5.8 [4.9, 6.6] | 4.6 [3.6, 5.7] | 3.4 [2.6, 4.3] | 34.8 [32.2, 37.3] | 5.0 [4.0, 6.2] |
| `q36_syn_s0` | 2153 | 15.0 [14.0, 16.1] | 12.6 [11.8, 13.5] | 41.4 [39.7, 43.0] | 34.6 [33.1, 36.2] | 15.6 [14.5, 16.6] | 16.9 [15.4, 18.5] | 12.6 [11.4, 13.7] | 43.0 [40.6, 45.2] | 16.7 [15.2, 18.3] |
| `q36_synheavy_s0` | 2153 | 1.9 [1.4, 2.5] | 1.1 [0.7, 1.5] | 20.2 [18.7, 21.7] | 15.5 [14.1, 16.9] | 2.7 [2.0, 3.3] | 2.8 [2.0, 3.7] | 1.3 [0.7, 1.8] | 20.8 [18.3, 23.0] | 3.7 [2.6, 4.7] |

## C. Canonical-only decoding: tables

### C. Qwen3.8-27B, thinking off: 2992 samples of 374 prompts, temperature 1.0

*acted* = samples in which the constraint did anything (the free sample of the same prompt and seed is not canonical; all other samples are identical to the free ones by construction). Accuracy is exact match after trimming quotes and full stops (lenient: the right string appears as a word of the answer). Intervals: bootstrap over prompts.

| tasks | prompts | samples | free output not canonical | accuracy: free | accuracy: hard mask | accuracy: replay-as-you-go | mask minus free | replay-as-you-go minus free |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | 200 | 1600 | 13.0 [10.8, 15.6]% | 21.2 [16.9, 25.3] | 19.1 [15.1, 23.2] | 20.8 [16.6, 25.1] | -2.1 [-3.5, -0.9] | -0.4 [-1.4, +0.2] |
| ... spell_backwards | 50 | 400 | 13.5 [9.2, 18.0]% | 13.5 [6.2, 21.2] | 11.8 [4.5, 19.8] | 13.2 [6.0, 21.0] | -1.8 [-4.2, -0.2] | -0.2 [-0.8, +0.0] |
| ... pig_latin | 50 | 400 | 12.2 [8.0, 16.8]% | 32.0 [22.8, 41.8] | 29.5 [20.5, 38.8] | 31.8 [22.5, 41.5] | -2.5 [-4.5, -0.8] | -0.2 [-1.0, +0.5] |
| ... rot13 | 50 | 400 | 16.2 [12.5, 20.2]% | 1.0 [0.0, 2.2] | 1.2 [0.2, 2.8] | 1.5 [0.2, 3.2] | +0.2 [+0.0, +0.8] | +0.5 [+0.0, +1.5] |
| ... remove_vowels | 50 | 400 | 10.0 [5.2, 15.8]% | 38.2 [29.2, 46.5] | 33.8 [25.2, 42.2] | 36.5 [28.0, 44.5] | -4.5 [-9.2, -0.5] | -1.8 [-5.0, +0.5] |
| open letter games | 60 | 480 | 3.5 [1.9, 5.6]% | - | - | - | - | - |
| arithmetic | 30 | 240 | 0.0 [0.0, 0.0]% | 96.7 [90.0, 100.0] | 96.7 [90.0, 100.0] | 96.7 [90.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| factual | 36 | 288 | 0.0 [0.0, 0.0]% | 99.7 [99.0, 100.0] | 99.7 [99.0, 100.0] | 99.7 [99.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| chit-chat, code, explanations | 48 | 384 | 0.3 [0.0, 0.8]% | - | - | - | - | - |

Only the samples where the constraint acted, against the free sample with the same random numbers:

| tasks | constraint | samples where it acted | accuracy of the free twin | accuracy with the constraint | difference | correct -> wrong | wrong -> correct | same text as the free twin |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | hard mask | 208 | 19.2% | 2.9% | -16.3 [-25.2, -7.6] | 40 | 6 | 0.0% |
| checkable letter games | replay-as-you-go | 208 | 19.2% | 15.9% | -3.4 [-10.4, +2.2] | 11 | 4 | 62.0% |
| ... spell_backwards | hard mask | 54 | 13.0% | 0.0% | -13.0 [-27.8, -1.9] | 7 | 0 | 0.0% |
| ... spell_backwards | replay-as-you-go | 54 | 13.0% | 11.1% | -1.9 [-5.9, +0.0] | 1 | 0 | 75.9% |
| ... pig_latin | hard mask | 49 | 20.4% | 0.0% | -20.4 [-36.4, -8.5] | 10 | 0 | 0.0% |
| ... pig_latin | replay-as-you-go | 49 | 20.4% | 18.4% | -2.0 [-9.7, +4.7] | 2 | 1 | 63.3% |
| ... rot13 | hard mask | 65 | 0.0% | 1.5% | +1.5 [+0.0, +5.2] | 0 | 1 | 0.0% |
| ... rot13 | replay-as-you-go | 65 | 0.0% | 3.1% | +3.1 [+0.0, +9.5] | 0 | 2 | 41.5% |
| ... remove_vowels | hard mask | 40 | 57.5% | 12.5% | -45.0 [-70.7, -9.7] | 23 | 5 | 0.0% |
| ... remove_vowels | replay-as-you-go | 40 | 57.5% | 40.0% | -17.5 [-43.8, +5.4] | 8 | 1 | 75.0% |
| open letter games | hard mask | 17 | - | - | - | - | - | 5.9% |
| open letter games | replay-as-you-go | 17 | - | - | - | - | - | 52.9% |
| chit-chat, code, explanations | hard mask | 1 | - | - | - | - | - | 0.0% |
| chit-chat, code, explanations | replay-as-you-go | 1 | - | - | - | - | - | 100.0% |

Length, log-probability and how often the constraint acts (all samples; log-probability = sum of log p of the sampled tokens under the unconstrained model at the moment each was sampled):

| tasks | mode | mean tokens | hit the token limit | mean log-probability per sample | per token | samples with an intervention | interventions per 1,000 tokens | final ids canonical |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | free | 5.0 | 0.1% | -5.16 | -1.041 | - | - | 87.0% |
| checkable letter games | hard mask | 4.9 | 0.1% | -5.27 | -1.066 | 12.7% | 26.66 | 100.0% |
| checkable letter games | replay-as-you-go | 4.7 | 0.0% | -5.00 | -1.066 | 13.0% | 28.51 | 100.0% |
| open letter games | free | 8.9 | 0.2% | -7.41 | -0.834 | - | - | 96.5% |
| open letter games | hard mask | 8.9 | 0.0% | -7.46 | -0.840 | 3.5% | 3.99 | 100.0% |
| open letter games | replay-as-you-go | 8.8 | 0.0% | -7.42 | -0.844 | 3.5% | 4.50 | 100.0% |
| arithmetic | free | 6.2 | 0.0% | -0.04 | -0.007 | - | - | 100.0% |
| arithmetic | hard mask | 6.2 | 0.0% | -0.04 | -0.007 | 0.0% | 0.00 | 100.0% |
| arithmetic | replay-as-you-go | 6.2 | 0.0% | -0.04 | -0.007 | 0.0% | 0.00 | 100.0% |
| factual | free | 3.4 | 0.0% | -0.36 | -0.105 | - | - | 100.0% |
| factual | hard mask | 3.4 | 0.0% | -0.36 | -0.105 | 0.0% | 0.00 | 100.0% |
| factual | replay-as-you-go | 3.4 | 0.0% | -0.36 | -0.105 | 0.0% | 0.00 | 100.0% |
| chit-chat, code, explanations | free | 69.2 | 0.3% | -26.81 | -0.387 | - | - | 99.7% |
| chit-chat, code, explanations | hard mask | 69.2 | 0.3% | -26.82 | -0.388 | 0.3% | 0.04 | 100.0% |
| chit-chat, code, explanations | replay-as-you-go | 69.2 | 0.3% | -26.81 | -0.387 | 0.3% | 0.04 | 100.0% |

### C. Qwen3.8-27B, thinking on: 1496 samples of 374 prompts, temperature 1.0

*acted* = samples in which the constraint did anything (the free sample of the same prompt and seed is not canonical; all other samples are identical to the free ones by construction). Accuracy is exact match after trimming quotes and full stops (lenient: the right string appears as a word of the answer). Intervals: bootstrap over prompts.

| tasks | prompts | samples | free output not canonical | accuracy: free | accuracy: hard mask | accuracy: replay-as-you-go | mask minus free | replay-as-you-go minus free |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | 200 | 800 | 27.0 [22.8, 31.8]% | 77.1 [72.6, 81.1] | 71.8 [67.2, 76.0] | 78.0 [73.7, 81.9] | -5.4 [-7.9, -3.1] | +0.9 [-0.8, +2.6] |
| ... spell_backwards | 50 | 200 | 26.5 [17.5, 35.5]% | 83.0 [75.0, 90.0] | 76.0 [67.5, 84.0] | 85.0 [77.5, 91.5] | -7.0 [-13.0, -2.0] | +2.0 [-0.5, +6.0] |
| ... pig_latin | 50 | 200 | 37.5 [28.5, 46.5]% | 61.0 [51.0, 70.0] | 55.5 [46.5, 64.0] | 58.5 [49.5, 67.0] | -5.5 [-11.0, -0.5] | -2.5 [-7.0, +1.5] |
| ... rot13 | 50 | 200 | 28.0 [19.5, 36.5]% | 72.0 [64.0, 78.5] | 67.5 [60.5, 74.5] | 76.0 [69.0, 82.5] | -4.5 [-10.0, +0.5] | +4.0 [+1.0, +7.5] |
| ... remove_vowels | 50 | 200 | 16.0 [8.5, 24.0]% | 92.5 [87.0, 97.0] | 88.0 [80.0, 94.5] | 92.5 [87.0, 97.0] | -4.5 [-9.0, -1.0] | +0.0 [+0.0, +0.0] |
| open letter games | 60 | 240 | 30.0 [22.9, 37.1]% | - | - | - | - | - |
| arithmetic | 30 | 120 | 0.0 [0.0, 0.0]% | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| factual | 36 | 144 | 0.0 [0.0, 0.0]% | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| chit-chat, code, explanations | 48 | 192 | 2.1 [0.5, 4.2]% | - | - | - | - | - |

Only the samples where the constraint acted, against the free sample with the same random numbers:

| tasks | constraint | samples where it acted | accuracy of the free twin | accuracy with the constraint | difference | correct -> wrong | wrong -> correct | same text as the free twin |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | hard mask | 216 | 68.5% | 48.6% | -19.9 [-28.1, -12.0] | 57 | 14 | 59.7% |
| checkable letter games | replay-as-you-go | 216 | 68.5% | 71.8% | +3.2 [-2.6, +9.4] | 16 | 23 | 77.3% |
| ... spell_backwards | hard mask | 53 | 81.1% | 54.7% | -26.4 [-44.5, -8.9] | 16 | 2 | 62.3% |
| ... spell_backwards | replay-as-you-go | 53 | 81.1% | 88.7% | +7.5 [-4.0, +19.3] | 2 | 6 | 83.0% |
| ... pig_latin | hard mask | 75 | 50.7% | 36.0% | -14.7 [-27.3, +0.0] | 16 | 5 | 64.0% |
| ... pig_latin | replay-as-you-go | 75 | 50.7% | 44.0% | -6.7 [-18.5, +4.4] | 11 | 6 | 68.0% |
| ... rot13 | hard mask | 56 | 66.1% | 50.0% | -16.1 [-32.8, +1.8] | 16 | 7 | 44.6% |
| ... rot13 | replay-as-you-go | 56 | 66.1% | 80.4% | +14.3 [+3.0, +26.7] | 3 | 11 | 71.4% |
| ... remove_vowels | hard mask | 32 | 93.8% | 65.6% | -28.1 [-47.2, -9.7] | 9 | 0 | 71.9% |
| ... remove_vowels | replay-as-you-go | 32 | 93.8% | 93.8% | +0.0 [+0.0, +0.0] | 0 | 0 | 100.0% |
| open letter games | hard mask | 72 | - | - | - | - | - | 30.6% |
| open letter games | replay-as-you-go | 72 | - | - | - | - | - | 31.9% |
| chit-chat, code, explanations | hard mask | 4 | - | - | - | - | - | 50.0% |
| chit-chat, code, explanations | replay-as-you-go | 4 | - | - | - | - | - | 75.0% |

Length, log-probability and how often the constraint acts (all samples; log-probability = sum of log p of the sampled tokens under the unconstrained model at the moment each was sampled):

| tasks | mode | mean tokens | hit the token limit | mean log-probability per sample | per token | samples with an intervention | interventions per 1,000 tokens | final ids canonical |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | free | 382.7 | 7.4% | -175.09 | -0.458 | - | - | 73.0% |
| checkable letter games | hard mask | 423.3 | 9.9% | -192.51 | -0.455 | 27.0% | 1.41 | 100.0% |
| checkable letter games | replay-as-you-go | 368.9 | 6.4% | -167.01 | -0.453 | 27.0% | 1.06 | 100.0% |
| open letter games | free | 437.3 | 7.1% | -306.66 | -0.701 | - | - | 70.0% |
| open letter games | hard mask | 439.8 | 7.5% | -305.44 | -0.694 | 29.2% | 1.17 | 100.0% |
| open letter games | replay-as-you-go | 433.2 | 7.1% | -296.56 | -0.685 | 30.0% | 1.11 | 100.0% |
| arithmetic | free | 81.4 | 0.0% | -12.94 | -0.159 | - | - | 100.0% |
| arithmetic | hard mask | 81.4 | 0.0% | -12.94 | -0.159 | 0.0% | 0.00 | 100.0% |
| arithmetic | replay-as-you-go | 81.4 | 0.0% | -12.94 | -0.159 | 0.0% | 0.00 | 100.0% |
| factual | free | 51.1 | 0.0% | -13.46 | -0.263 | - | - | 100.0% |
| factual | hard mask | 51.1 | 0.0% | -13.46 | -0.263 | 0.0% | 0.00 | 100.0% |
| factual | replay-as-you-go | 51.1 | 0.0% | -13.46 | -0.263 | 0.0% | 0.00 | 100.0% |
| chit-chat, code, explanations | free | 558.9 | 19.8% | -182.70 | -0.327 | - | - | 97.9% |
| chit-chat, code, explanations | hard mask | 558.8 | 19.3% | -182.97 | -0.327 | 2.1% | 0.04 | 100.0% |
| chit-chat, code, explanations | replay-as-you-go | 558.7 | 19.3% | -182.76 | -0.327 | 2.1% | 0.04 | 100.0% |

### C. Qwen3.6-35B-A3B, thinking off: 2992 samples of 374 prompts, temperature 1.0

*acted* = samples in which the constraint did anything (the free sample of the same prompt and seed is not canonical; all other samples are identical to the free ones by construction). Accuracy is exact match after trimming quotes and full stops (lenient: the right string appears as a word of the answer). Intervals: bootstrap over prompts.

| tasks | prompts | samples | free output not canonical | accuracy: free | accuracy: hard mask | accuracy: replay-as-you-go | mask minus free | replay-as-you-go minus free |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | 200 | 1600 | 16.6 [13.8, 19.5]% | 24.4 [20.2, 28.6] | 21.1 [16.8, 25.4] | 24.3 [20.1, 28.6] | -3.3 [-5.6, -1.3] | -0.1 [-0.5, +0.3] |
| ... spell_backwards | 50 | 400 | 14.8 [10.0, 19.8]% | 14.0 [7.5, 20.5] | 12.8 [6.5, 19.2] | 14.0 [7.5, 20.5] | -1.2 [-2.8, +0.0] | +0.0 [+0.0, +0.0] |
| ... pig_latin | 50 | 400 | 17.8 [11.8, 24.5]% | 45.8 [36.5, 55.5] | 38.5 [28.7, 48.8] | 45.5 [36.0, 55.0] | -7.2 [-12.8, -2.5] | -0.2 [-1.5, +0.8] |
| ... rot13 | 50 | 400 | 17.8 [13.2, 22.5]% | 1.0 [0.0, 2.2] | 2.8 [0.0, 7.2] | 1.0 [0.0, 2.2] | +1.8 [+0.0, +5.2] | +0.0 [+0.0, +0.0] |
| ... remove_vowels | 50 | 400 | 16.2 [9.8, 23.5]% | 36.8 [29.0, 45.8] | 30.2 [22.7, 40.0] | 36.8 [28.7, 45.8] | -6.5 [-11.8, -2.0] | +0.0 [-1.5, +1.2] |
| open letter games | 60 | 480 | 6.0 [3.1, 9.6]% | - | - | - | - | - |
| arithmetic | 30 | 240 | 0.0 [0.0, 0.0]% | 99.6 [98.8, 100.0] | 99.6 [98.8, 100.0] | 99.6 [98.8, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| factual | 36 | 288 | 0.0 [0.0, 0.0]% | 99.7 [98.9, 100.0] | 99.7 [98.9, 100.0] | 99.7 [98.9, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| chit-chat, code, explanations | 48 | 384 | 0.0 [0.0, 0.0]% | - | - | - | - | - |

Only the samples where the constraint acted, against the free sample with the same random numbers:

| tasks | constraint | samples where it acted | accuracy of the free twin | accuracy with the constraint | difference | correct -> wrong | wrong -> correct | same text as the free twin |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | hard mask | 266 | 25.9% | 6.0% | -19.9 [-30.3, -7.4] | 69 | 16 | 0.0% |
| checkable letter games | replay-as-you-go | 266 | 25.9% | 25.6% | -0.4 [-3.0, +2.1] | 6 | 5 | 66.9% |
| ... spell_backwards | hard mask | 59 | 10.2% | 1.7% | -8.5 [-17.5, +0.0] | 6 | 1 | 0.0% |
| ... spell_backwards | replay-as-you-go | 59 | 10.2% | 10.2% | +0.0 [+0.0, +0.0] | 0 | 0 | 78.0% |
| ... pig_latin | hard mask | 71 | 46.5% | 5.6% | -40.8 [-61.0, -16.7] | 33 | 4 | 0.0% |
| ... pig_latin | replay-as-you-go | 71 | 46.5% | 45.1% | -1.4 [-7.8, +4.3] | 4 | 3 | 69.0% |
| ... rot13 | hard mask | 71 | 0.0% | 9.9% | +9.9 [+0.0, +28.4] | 0 | 7 | 0.0% |
| ... rot13 | replay-as-you-go | 71 | 0.0% | 0.0% | +0.0 [+0.0, +0.0] | 0 | 0 | 43.7% |
| ... remove_vowels | hard mask | 65 | 46.2% | 6.2% | -40.0 [-62.5, -16.4] | 30 | 4 | 0.0% |
| ... remove_vowels | replay-as-you-go | 65 | 46.2% | 46.2% | +0.0 [-7.1, +7.0] | 2 | 2 | 80.0% |
| open letter games | hard mask | 29 | - | - | - | - | - | 0.0% |
| open letter games | replay-as-you-go | 29 | - | - | - | - | - | 75.9% |

Length, log-probability and how often the constraint acts (all samples; log-probability = sum of log p of the sampled tokens under the unconstrained model at the moment each was sampled):

| tasks | mode | mean tokens | hit the token limit | mean log-probability per sample | per token | samples with an intervention | interventions per 1,000 tokens | final ids canonical |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | free | 5.1 | 0.0% | -5.00 | -0.975 | - | - | 83.4% |
| checkable letter games | hard mask | 5.1 | 0.0% | -5.32 | -1.042 | 15.9% | 33.15 | 100.0% |
| checkable letter games | replay-as-you-go | 5.1 | 0.0% | -4.99 | -0.975 | 16.6% | 35.28 | 100.0% |
| open letter games | free | 9.8 | 0.0% | -7.71 | -0.790 | - | - | 94.0% |
| open letter games | hard mask | 9.8 | 0.0% | -7.73 | -0.792 | 5.6% | 5.97 | 100.0% |
| open letter games | replay-as-you-go | 9.8 | 0.0% | -7.75 | -0.793 | 6.0% | 6.40 | 100.0% |
| arithmetic | free | 6.2 | 0.0% | -0.02 | -0.004 | - | - | 100.0% |
| arithmetic | hard mask | 6.2 | 0.0% | -0.02 | -0.004 | 0.0% | 0.00 | 100.0% |
| arithmetic | replay-as-you-go | 6.2 | 0.0% | -0.02 | -0.004 | 0.0% | 0.00 | 100.0% |
| factual | free | 3.5 | 0.0% | -0.24 | -0.067 | - | - | 100.0% |
| factual | hard mask | 3.5 | 0.0% | -0.24 | -0.067 | 0.0% | 0.00 | 100.0% |
| factual | replay-as-you-go | 3.5 | 0.0% | -0.24 | -0.067 | 0.0% | 0.00 | 100.0% |
| chit-chat, code, explanations | free | 61.4 | 0.0% | -17.48 | -0.285 | - | - | 100.0% |
| chit-chat, code, explanations | hard mask | 61.4 | 0.0% | -17.48 | -0.285 | 0.0% | 0.00 | 100.0% |
| chit-chat, code, explanations | replay-as-you-go | 61.4 | 0.0% | -17.48 | -0.285 | 0.0% | 0.00 | 100.0% |

### C. Qwen3.6-35B-A3B, thinking on: 1496 samples of 374 prompts, temperature 1.0

*acted* = samples in which the constraint did anything (the free sample of the same prompt and seed is not canonical; all other samples are identical to the free ones by construction). Accuracy is exact match after trimming quotes and full stops (lenient: the right string appears as a word of the answer). Intervals: bootstrap over prompts.

| tasks | prompts | samples | free output not canonical | accuracy: free | accuracy: hard mask | accuracy: replay-as-you-go | mask minus free | replay-as-you-go minus free |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | 200 | 800 | 28.6 [24.5, 33.0]% | 64.2 [59.6, 68.8] | 57.8 [52.6, 62.7] | 63.0 [58.0, 67.8] | -6.5 [-8.8, -4.4] | -1.2 [-2.9, +0.2] |
| ... spell_backwards | 50 | 200 | 20.0 [12.5, 29.0]% | 74.0 [65.5, 82.0] | 67.0 [57.0, 76.5] | 73.0 [64.0, 81.0] | -7.0 [-11.5, -3.0] | -1.0 [-5.0, +2.0] |
| ... pig_latin | 50 | 200 | 49.0 [41.5, 58.0]% | 68.0 [58.0, 76.5] | 57.5 [48.0, 66.5] | 65.0 [54.5, 74.0] | -10.5 [-15.5, -6.0] | -3.0 [-7.0, +1.0] |
| ... rot13 | 50 | 200 | 27.5 [20.0, 35.5]% | 38.0 [30.5, 45.0] | 31.5 [24.0, 39.0] | 37.0 [29.0, 44.5] | -6.5 [-10.5, -3.0] | -1.0 [-3.5, +2.0] |
| ... remove_vowels | 50 | 200 | 18.0 [12.0, 25.5]% | 77.0 [69.0, 85.0] | 75.0 [66.5, 84.0] | 77.0 [69.0, 85.0] | -2.0 [-6.5, +2.0] | +0.0 [-1.5, +1.5] |
| open letter games | 60 | 240 | 54.6 [44.6, 64.6]% | - | - | - | - | - |
| arithmetic | 30 | 120 | 1.7 [0.0, 4.2]% | 99.2 [97.5, 100.0] | 99.2 [97.5, 100.0] | 98.3 [95.8, 100.0] | +0.0 [+0.0, +0.0] | -0.8 [-2.5, +0.0] |
| factual | 36 | 144 | 0.7 [0.0, 2.1]% | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| chit-chat, code, explanations | 48 | 192 | 4.7 [2.1, 7.8]% | - | - | - | - | - |

Only the samples where the constraint acted, against the free sample with the same random numbers:

| tasks | constraint | samples where it acted | accuracy of the free twin | accuracy with the constraint | difference | correct -> wrong | wrong -> correct | same text as the free twin |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | hard mask | 229 | 57.2% | 34.5% | -22.7 [-29.3, -16.3] | 63 | 11 | 56.8% |
| checkable letter games | replay-as-you-go | 229 | 57.2% | 52.8% | -4.4 [-10.0, +1.3] | 24 | 14 | 76.9% |
| ... spell_backwards | hard mask | 40 | 60.0% | 25.0% | -35.0 [-50.0, -21.6] | 16 | 2 | 37.5% |
| ... spell_backwards | replay-as-you-go | 40 | 60.0% | 55.0% | -5.0 [-25.0, +10.2] | 5 | 3 | 70.0% |
| ... pig_latin | hard mask | 98 | 59.2% | 37.8% | -21.4 [-30.4, -12.6] | 25 | 4 | 60.2% |
| ... pig_latin | replay-as-you-go | 98 | 59.2% | 53.1% | -6.1 [-13.4, +2.5] | 12 | 6 | 77.6% |
| ... rot13 | hard mask | 55 | 38.2% | 14.5% | -23.6 [-34.0, -14.3] | 13 | 0 | 61.8% |
| ... rot13 | replay-as-you-go | 55 | 38.2% | 34.5% | -3.6 [-13.2, +6.1] | 5 | 3 | 72.7% |
| ... remove_vowels | hard mask | 36 | 77.8% | 66.7% | -11.1 [-37.1, +10.5] | 9 | 5 | 61.1% |
| ... remove_vowels | replay-as-you-go | 36 | 77.8% | 77.8% | +0.0 [-8.8, +7.3] | 2 | 2 | 88.9% |
| open letter games | hard mask | 131 | - | - | - | - | - | 61.8% |
| open letter games | replay-as-you-go | 131 | - | - | - | - | - | 64.9% |
| arithmetic | hard mask | 2 | 100.0% | 100.0% | +0.0 [+0.0, +0.0] | 0 | 0 | 100.0% |
| arithmetic | replay-as-you-go | 2 | 100.0% | 50.0% | -50.0 [-100.0, +0.0] | 1 | 0 | 50.0% |
| factual | hard mask | 1 | 100.0% | 100.0% | +0.0 [+0.0, +0.0] | 0 | 0 | 100.0% |
| factual | replay-as-you-go | 1 | 100.0% | 100.0% | +0.0 [+0.0, +0.0] | 0 | 0 | 100.0% |
| chit-chat, code, explanations | hard mask | 9 | - | - | - | - | - | 22.2% |
| chit-chat, code, explanations | replay-as-you-go | 9 | - | - | - | - | - | 33.3% |

Length, log-probability and how often the constraint acts (all samples; log-probability = sum of log p of the sampled tokens under the unconstrained model at the moment each was sampled):

| tasks | mode | mean tokens | hit the token limit | mean log-probability per sample | per token | samples with an intervention | interventions per 1,000 tokens | final ids canonical |
|---|---|---|---|---|---|---|---|---|
| checkable letter games | free | 869.4 | 20.2% | -183.84 | -0.211 | - | - | 71.4% |
| checkable letter games | hard mask | 923.7 | 25.8% | -201.07 | -0.218 | 27.4% | 0.57 | 100.0% |
| checkable letter games | replay-as-you-go | 879.7 | 21.2% | -186.43 | -0.212 | 28.6% | 0.47 | 100.0% |
| open letter games | free | 1134.1 | 45.8% | -485.53 | -0.428 | - | - | 45.4% |
| open letter games | hard mask | 1136.0 | 43.8% | -484.32 | -0.426 | 54.2% | 1.46 | 100.0% |
| open letter games | replay-as-you-go | 1141.2 | 45.4% | -481.29 | -0.422 | 54.6% | 1.50 | 100.0% |
| arithmetic | free | 451.8 | 0.8% | -60.92 | -0.135 | - | - | 98.3% |
| arithmetic | hard mask | 450.2 | 0.8% | -60.18 | -0.134 | 0.8% | 0.02 | 100.0% |
| arithmetic | replay-as-you-go | 462.3 | 1.7% | -63.43 | -0.137 | 1.7% | 0.04 | 100.0% |
| factual | free | 233.5 | 0.0% | -39.55 | -0.169 | - | - | 99.3% |
| factual | hard mask | 233.3 | 0.0% | -39.48 | -0.169 | 0.7% | 0.03 | 100.0% |
| factual | replay-as-you-go | 233.9 | 0.0% | -39.72 | -0.170 | 0.7% | 0.03 | 100.0% |
| chit-chat, code, explanations | free | 1194.5 | 37.5% | -234.88 | -0.197 | - | - | 95.3% |
| chit-chat, code, explanations | hard mask | 1192.0 | 38.5% | -234.00 | -0.196 | 4.7% | 0.04 | 100.0% |
| chit-chat, code, explanations | replay-as-you-go | 1192.8 | 38.5% | -234.81 | -0.197 | 4.7% | 0.04 | 100.0% |

