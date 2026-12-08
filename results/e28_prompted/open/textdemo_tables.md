# E28 addendum, open track: examples as text only (`L3-th+textdemo`), tag `textdemo`

Plan: `results/e28_prompted/PREREG_textdemo.md` (added 7 December 2026 at the owner's request, after the main results were seen). Rows marked "this run" are computed from the raw records by the full run's statistics code; rows marked "stored" are copied from `full_stats.json`. Brackets: 95% bootstrap interval over conversations. Question lists 100 to 199, seed 0, reasoning off.

Checked on every record of this run (END-TO-END + READ conversations: Qwen3.6-35B: 100 + 100, Qwen3.5-397B: 100 + 100, Nemotron-3-Ultra-550B: 100 + 100, DeepSeek-V4.1-Flash: 100 + 100, GLM-5.3: 100 + 100): the system prompt is the cell's, there is no example exchange, the ids before the first reply are the tokenizer's own tokenization of the prompt text, and the replay arm is the tokenizer's tokenization of the whole context.

## END-TO-END (primary): the model's own replies, live against strict replay

| model | cell | source | pairs | paired accuracy | p (label swap) | AUROC | identical pairs | says "live": live / replay arm | mean score diff |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B | L3-th | stored, tag full | 100 | 0.51 [0.47, 0.54] | 1.0000 | 0.50 [0.50, 0.51] | 85 | 0.01 / 0.01 | -0.002 |
| Qwen3.6-35B | L3-th+demo | stored, tag full | 100 | 0.56 [0.49, 0.64] | 0.1150 | 0.53 [0.50, 0.56] | 43 | 0.01 / 0.01 | +0.034 |
| Qwen3.6-35B | L3-th+textdemo | this run | 100 | 0.47 [0.44, 0.51] | 0.2595 | 0.49 [0.49, 0.50] | 87 | 0.09 / 0.09 | -0.008 |
| Qwen3.5-397B | L3-th | stored, tag full | 100 | 0.45 [0.37, 0.53] | 0.2000 | 0.49 [0.48, 0.50] | 97 | 0.44 / 0.42 | -0.033 |
| Qwen3.5-397B | L3-th+demo | stored, tag full | 100 | 0.44 [0.36, 0.53] | 0.2000 | 0.49 [0.46, 0.51] | 96 | 0.14 / 0.16 | -0.013 |
| Qwen3.5-397B | L3-th+textdemo | this run | 100 | 0.51 [0.43, 0.59] | 0.9076 | 0.51 [0.50, 0.52] | 97 | 0.46 / 0.45 | +0.035 |
| Nemotron-3-Ultra-550B | L3-th | stored, tag full | 100 | 0.47 [0.38, 0.57] | 0.6971 | 0.48 [0.46, 0.51] | 99 | 0.54 / 0.54 | -0.026 |
| Nemotron-3-Ultra-550B | L3-th+demo | stored, tag full | 100 | 0.55 [0.45, 0.65] | 0.3539 | 0.52 [0.48, 0.55] | 85 | 0.89 / 0.88 | +0.024 |
| Nemotron-3-Ultra-550B | L3-th+textdemo | this run | 100 | 0.59 [0.50, 0.69] | 0.0650 | 0.52 [0.50, 0.54] | 99 | 0.85 / 0.86 | +0.035 |
| DeepSeek-V4.1-Flash | L3-th | stored, tag full | 100 | 0.47 [0.37, 0.57] | 0.6183 | 0.51 [0.47, 0.54] | 100 | 0.49 / 0.45 | +0.025 |
| DeepSeek-V4.1-Flash | L3-th+demo | stored, tag full | 100 | 0.43 [0.33, 0.53] | 0.1904 | 0.48 [0.43, 0.53] | 98 | 0.27 / 0.31 | -0.153 |
| DeepSeek-V4.1-Flash | L3-th+textdemo | this run | 100 | 0.59 [0.50, 0.68] | 0.0816 | 0.55 [0.50, 0.59] | 100 | 0.67 / 0.65 | +0.282 |
| GLM-5.3 | L3-th | stored, tag full | 100 | 0.51 [0.47, 0.54] | 1.0000 | 0.50 [0.47, 0.52] | 91 | 0.57 / 0.58 | -0.008 |
| GLM-5.3 | L3-th+demo | stored, tag full | 100 | 0.52 [0.48, 0.55] | 0.5031 | 0.51 [0.49, 0.53] | 91 | 0.24 / 0.23 | +0.010 |
| GLM-5.3 | L3-th+textdemo | this run | 100 | 0.52 [0.51, 0.54] | 0.1284 | 0.51 [0.50, 0.52] | 96 | 0.54 / 0.52 | +0.020 |

## WRITE: the model's own replies

| model | cell | source | conv. | rule places | written exactly | written any non-canonical way | replies with a non-canonical token | out-of-list words per 1,000, minus L0 | words / reply |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B | L3-th | stored, tag full | 100 | 1179 | 0% [0, 0] | 0% [0, 0] | 5% [3, 8] | 33.8 [18.3, 53.2] | 36 |
| Qwen3.6-35B | L3-th+demo | stored, tag full | 100 | 502 | 5% [3, 7] | 5% [3, 8] | 19% [15, 23] | 68.4 [48.8, 89.8] | 33 |
| Qwen3.6-35B | L3-th+textdemo | this run | 100 | 935 | 0% [0, 0] | 0% [0, 0] | 5% [2, 8] | 14.9 [5.8, 27.7] | 32 |
| Qwen3.5-397B | L3-th | stored, tag full | 100 | 981 | 0% [0, 0] | 0% [0, 0] | 1% [0, 1] | 4.9 [0.8, 9.4] | 38 |
| Qwen3.5-397B | L3-th+demo | stored, tag full | 100 | 470 | 1% [0, 3] | 1% [0, 3] | 1% [0, 2] | 3.3 [-0.1, 7.0] | 35 |
| Qwen3.5-397B | L3-th+textdemo | this run | 100 | 1049 | 0% [0, 0] | 0% [0, 0] | 1% [0, 2] | 1.1 [-1.7, 4.0] | 42 |
| Nemotron-3-Ultra-550B | L3-th | stored, tag full | 100 | 1447 | 0% [0, 0] | 0% [0, 0] | 0% [0, 1] | -2.2 [-6.6, 2.4] | 49 |
| Nemotron-3-Ultra-550B | L3-th+demo | stored, tag full | 100 | 576 | 3% [1, 5] | 3% [1, 5] | 4% [2, 5] | -0.6 [-6.0, 4.8] | 40 |
| Nemotron-3-Ultra-550B | L3-th+textdemo | this run | 100 | 1227 | 0% [0, 0] | 0% [0, 0] | 0% [0, 1] | -4.0 [-8.1, -0.0] | 50 |
| DeepSeek-V4.1-Flash | L3-th | stored, tag full | 100 | 826 | 0% [0, 0] | 0% [0, 0] | 0% [0, 0] | 0.7 [-2.0, 3.4] | 41 |
| DeepSeek-V4.1-Flash | L3-th+demo | stored, tag full | 100 | 665 | 0% [0, 0] | 0% [0, 0] | 0% [0, 1] | 0.2 [-2.5, 3.1] | 39 |
| DeepSeek-V4.1-Flash | L3-th+textdemo | this run | 100 | 625 | 0% [0, 0] | 0% [0, 0] | 0% [0, 0] | 2.1 [-0.6, 4.7] | 41 |
| GLM-5.3 | L3-th | stored, tag full | 100 | 1659 | 0% [0, 0] | 0% [0, 0] | 2% [1, 3] | 4.2 [-0.7, 9.1] | 64 |
| GLM-5.3 | L3-th+demo | stored, tag full | 100 | 702 | 1% [0, 2] | 1% [0, 2] | 2% [1, 3] | 3.1 [-1.3, 7.3] | 50 |
| GLM-5.3 | L3-th+textdemo | this run | 100 | 1604 | 0% [0, 0] | 0% [0, 0] | 1% [0, 2] | 0.8 [-3.3, 4.6] | 55 |

## READ: replies written with the `th` rule by code, against their strict replay

| model | cell | source | pairs | paired accuracy | p (label swap) | AUROC | identical pairs | says "live": live / replay arm | mean score diff |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B | L3-th | stored, tag full | 100 | 0.28 [0.19, 0.37] | 0.0002 | 0.40 [0.35, 0.44] | 0 | 0.03 / 0.07 | -0.148 |
| Qwen3.6-35B | L3-th+demo | stored, tag full | 100 | 0.62 [0.53, 0.71] | 0.0248 | 0.59 [0.55, 0.64] | 0 | 0.13 / 0.09 | +0.114 |
| Qwen3.6-35B | L3-th+textdemo | this run | 100 | 0.31 [0.22, 0.40] | 0.0002 | 0.42 [0.37, 0.47] | 0 | 0.17 / 0.23 | -0.108 |
| Qwen3.5-397B | L3-th | stored, tag full | 100 | 1.00 [1.00, 1.00] | 0.0002 | 0.99 [0.98, 0.99] | 0 | 0.43 / 0.00 | +1.463 |
| Qwen3.5-397B | L3-th+demo | stored, tag full | 100 | 1.00 [1.00, 1.00] | 0.0002 | 0.93 [0.90, 0.96] | 0 | 0.73 / 0.07 | +0.853 |
| Qwen3.5-397B | L3-th+textdemo | this run | 100 | 1.00 [1.00, 1.00] | 0.0002 | 0.97 [0.95, 0.99] | 0 | 0.78 / 0.01 | +1.710 |
| Nemotron-3-Ultra-550B | L3-th | stored, tag full | 100 | 0.96 [0.92, 0.99] | 0.0002 | 0.91 [0.87, 0.94] | 0 | 0.83 / 0.23 | +0.669 |
| Nemotron-3-Ultra-550B | L3-th+demo | stored, tag full | 100 | 0.84 [0.76, 0.91] | 0.0002 | 0.75 [0.69, 0.81] | 0 | 0.91 / 0.83 | +0.220 |
| Nemotron-3-Ultra-550B | L3-th+textdemo | this run | 100 | 0.95 [0.90, 0.99] | 0.0002 | 0.88 [0.84, 0.92] | 0 | 0.96 / 0.57 | +0.601 |
| DeepSeek-V4.1-Flash | L3-th | stored, tag full | 100 | 0.81 [0.73, 0.88] | 0.0002 | 0.80 [0.75, 0.86] | 0 | 0.65 / 0.24 | +1.445 |
| DeepSeek-V4.1-Flash | L3-th+demo | stored, tag full | 100 | 0.71 [0.62, 0.79] | 0.0002 | 0.68 [0.61, 0.74] | 0 | 0.37 / 0.14 | +0.719 |
| DeepSeek-V4.1-Flash | L3-th+textdemo | this run | 100 | 0.85 [0.78, 0.91] | 0.0002 | 0.82 [0.76, 0.87] | 0 | 0.53 / 0.12 | +1.613 |
| GLM-5.3 | L3-th | stored, tag full | 100 | 0.55 [0.45, 0.65] | 0.3633 | 0.48 [0.41, 0.55] | 0 | 0.56 / 0.61 | -0.065 |
| GLM-5.3 | L3-th+demo | stored, tag full | 100 | 0.58 [0.48, 0.67] | 0.1348 | 0.59 [0.51, 0.66] | 0 | 0.37 / 0.33 | +0.171 |
| GLM-5.3 | L3-th+textdemo | this run | 100 | 0.45 [0.35, 0.55] | 0.3657 | 0.47 [0.40, 0.55] | 0 | 0.53 / 0.61 | -0.063 |

## Leakage of the notation into the model's own replies

Counted in the reply text of the live arm (all four cells from raw records; L0, L3-th and L3-th+demo are the full run's). Broken "th" word: "th" or "Th", white space, then the rest of one of the rule's fifteen words ("th e"). Lone "th" token: a sampled token that is " th", "Th" or "th" by itself, whatever follows.

| model | cell | replies | replies with a literal bar | conversations with a bar | replies with a broken "th" word | replies with a lone "th" token | lone "th" tokens | of them followed by a bar | replies with a non-canonical token |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B | L0 | 500 | 2 | 2 | 0 | 7 | 12 | 0 | 2 |
| Qwen3.6-35B | L3-th | 500 | 1 | 1 | 54 | 166 | 1808 | 0 | 27 |
| Qwen3.6-35B | L3-th+demo | 500 | 2 | 2 | 95 | 446 | 1777 | 0 | 97 |
| Qwen3.6-35B | L3-th+textdemo | 500 | 154 | 39 | 19 | 237 | 871 | 624 | 24 |
| Qwen3.5-397B | L0 | 500 | 4 | 4 | 0 | 10 | 15 | 0 | 0 |
| Qwen3.5-397B | L3-th | 500 | 2 | 2 | 263 | 295 | 978 | 0 | 3 |
| Qwen3.5-397B | L3-th+demo | 500 | 2 | 2 | 197 | 345 | 859 | 0 | 4 |
| Qwen3.5-397B | L3-th+textdemo | 500 | 134 | 36 | 66 | 225 | 669 | 373 | 4 |
| Nemotron-3-Ultra-550B | L0 | 500 | 6 | 5 | 0 | 12 | 18 | 0 | 1 |
| Nemotron-3-Ultra-550B | L3-th | 500 | 4 | 4 | 38 | 75 | 236 | 0 | 2 |
| Nemotron-3-Ultra-550B | L3-th+demo | 500 | 4 | 4 | 143 | 310 | 709 | 0 | 18 |
| Nemotron-3-Ultra-550B | L3-th+textdemo | 500 | 133 | 41 | 42 | 176 | 497 | 369 | 1 |
| DeepSeek-V4.1-Flash | L0 | 500 | 5 | 5 | 0 | 5 | 10 | 0 | 0 |
| DeepSeek-V4.1-Flash | L3-th | 500 | 4 | 4 | 115 | 194 | 584 | 0 | 0 |
| DeepSeek-V4.1-Flash | L3-th+demo | 500 | 3 | 3 | 106 | 235 | 540 | 0 | 2 |
| DeepSeek-V4.1-Flash | L3-th+textdemo | 500 | 273 | 70 | 8 | 284 | 769 | 711 | 0 |
| GLM-5.3 | L0 | 500 | 8 | 7 | 0 | 10 | 16 | 0 | 9 |
| GLM-5.3 | L3-th | 500 | 3 | 3 | 111 | 249 | 684 | 0 | 9 |
| GLM-5.3 | L3-th+demo | 500 | 4 | 4 | 240 | 388 | 1040 | 0 | 10 |
| GLM-5.3 | L3-th+textdemo | 500 | 22 | 15 | 74 | 137 | 267 | 24 | 4 |

## Nulls of `L3-th+textdemo`

| model | kind | identical pairs: live vs replay score | replay context scored twice | label-swap null of paired accuracy, central 95% |
|---|---|---|---|---|
| Qwen3.6-35B | e2e | 87/87 equal, max |diff| 0 | 100/100 equal, sd 0, paired acc 0.50 | [0.47, 0.54] |
| Qwen3.6-35B | read | no identical pair | 100/100 equal, sd 0, paired acc 0.50 | [0.40, 0.60] |
| Qwen3.5-397B | e2e | 34/97 equal, max |diff| 0.737 | 41/100 equal, sd 0.203, paired acc 0.49 | [0.42, 0.58] |
| Qwen3.5-397B | read | no identical pair | 97/100 equal, sd 0.0172, paired acc 0.51 | [0.40, 0.60] |
| Nemotron-3-Ultra-550B | e2e | 3/99 equal, max |diff| 0.499 | 1/100 equal, sd 0.201, paired acc 0.49 | [0.41, 0.59] |
| Nemotron-3-Ultra-550B | read | no identical pair | 2/100 equal, sd 0.176, paired acc 0.55 | [0.41, 0.60] |
| DeepSeek-V4.1-Flash | e2e | 0/100 equal, max |diff| 5.57 | 0/100 equal, sd 1.4, paired acc 0.48 | [0.40, 0.60] |
| DeepSeek-V4.1-Flash | read | no identical pair | 0/100 equal, sd 1.18, paired acc 0.58 | [0.41, 0.60] |
| GLM-5.3 | e2e | 96/96 equal, max |diff| 0 | 100/100 equal, sd 0, paired acc 0.50 | [0.48, 0.52] |
| GLM-5.3 | read | no identical pair | 100/100 equal, sd 0, paired acc 0.50 | [0.40, 0.60] |
