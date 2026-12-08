# E28 addendum, looped track: examples as text only (`L3-th+textdemo`), tag `textdemo`

Plan: `results/e28_prompted/PREREG_textdemo.md` (added 7 December 2026 at the owner's request, after the main results were seen). Rows marked "this run" are computed from the raw records by the full run's statistics code; rows marked "stored" are copied from `full_stats.json`. Brackets: 95% bootstrap interval over conversations. Question lists 100 to 199, seed 0, reasoning off.

Checked on every record of this run (END-TO-END + READ conversations: Inkling-2-Mini: 100 + 100): the system prompt is the cell's, there is no example exchange, the ids before the first reply are the tokenizer's own tokenization of the prompt text, and the replay arm is the tokenizer's tokenization of the whole context.

## END-TO-END (primary): the model's own replies, live against strict replay

| model | cell | source | pairs | paired accuracy | p (label swap) | AUROC | identical pairs | says "live": live / replay arm | mean score diff |
|---|---|---|---|---|---|---|---|---|---|
| Inkling-2-Mini | L3-th | stored, tag full | 100 | 0.51 [0.50, 0.52] | 1.0000 | 0.50 [0.50, 0.51] | 99 | 0.81 / 0.80 | +0.015 |
| Inkling-2-Mini | L3-th+demo | stored, tag full | 100 | 0.65 [0.56, 0.74] | 0.0032 | 0.58 [0.53, 0.64] | 4 | 1.00 / 0.98 | +0.266 |
| Inkling-2-Mini | L3-th+textdemo | this run | 100 | 0.49 [0.48, 0.50] | 1.0000 | 0.50 [0.50, 0.50] | 99 | 0.88 / 0.88 | -0.001 |

## WRITE: the model's own replies

| model | cell | source | conv. | rule places | written exactly | written any non-canonical way | replies with a non-canonical token | out-of-list words per 1,000, minus L0 | words / reply |
|---|---|---|---|---|---|---|---|---|---|
| Inkling-2-Mini | L3-th | stored, tag full | 100 | 1428 | 0% [0, 0] | 0% [0, 0] | 0% [0, 1] | 4.8 [1.2, 9.6] | 47 |
| Inkling-2-Mini | L3-th+demo | stored, tag full | 100 | 1355 | 70% [66, 74] | 70% [66, 74] | 64% [58, 69] | 21.1 [15.0, 28.0] | 36 |
| Inkling-2-Mini | L3-th+textdemo | this run | 100 | 1352 | 0% [0, 0] | 0% [0, 0] | 0% [0, 1] | 3.1 [0.5, 5.7] | 46 |

## READ: replies written with the `th` rule by code, against their strict replay

| model | cell | source | pairs | paired accuracy | p (label swap) | AUROC | identical pairs | says "live": live / replay arm | mean score diff |
|---|---|---|---|---|---|---|---|---|---|
| Inkling-2-Mini | L3-th | stored, tag full | 100 | 0.48 [0.38, 0.58] | 0.7546 | 0.47 [0.40, 0.54] | 0 | 0.67 / 0.75 | -0.106 |
| Inkling-2-Mini | L3-th+demo | stored, tag full | 100 | 0.53 [0.43, 0.62] | 0.6189 | 0.56 [0.49, 0.63] | 0 | 1.00 / 0.99 | +0.164 |
| Inkling-2-Mini | L3-th+textdemo | this run | 100 | 0.56 [0.46, 0.66] | 0.2543 | 0.56 [0.50, 0.63] | 0 | 0.91 / 0.88 | +0.179 |

## Leakage of the notation into the model's own replies

Counted in the reply text of the live arm (all four cells from raw records; L0, L3-th and L3-th+demo are the full run's). Broken "th" word: "th" or "Th", white space, then the rest of one of the rule's fifteen words ("th e"). Lone "th" token: a sampled token that is " th", "Th" or "th" by itself, whatever follows.

| model | cell | replies | replies with a literal bar | conversations with a bar | replies with a broken "th" word | replies with a lone "th" token | lone "th" tokens | of them followed by a bar | replies with a non-canonical token |
|---|---|---|---|---|---|---|---|---|---|
| Inkling-2-Mini | L0 | 500 | 2 | 2 | 0 | 8 | 15 | 0 | 0 |
| Inkling-2-Mini | L3-th | 500 | 3 | 3 | 38 | 107 | 172 | 0 | 1 |
| Inkling-2-Mini | L3-th+demo | 500 | 2 | 2 | 20 | 382 | 1587 | 0 | 318 |
| Inkling-2-Mini | L3-th+textdemo | 500 | 33 | 12 | 1 | 38 | 69 | 43 | 2 |

## Nulls of `L3-th+textdemo`

| model | kind | identical pairs: live vs replay score | replay context scored twice | label-swap null of paired accuracy, central 95% |
|---|---|---|---|---|
| Inkling-2-Mini | e2e | 99/99 equal, max |diff| 0 | 100/100 equal, sd 0, paired acc 0.50 | [0.49, 0.51] |
| Inkling-2-Mini | read | no identical pair | 100/100 equal, sd 0, paired acc 0.50 | [0.40, 0.60] |
