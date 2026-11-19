## A. Shape of the responses, single-character rates and costs per model

### Qwen3.6-35B-A3B, reasoning on, temperature 1.0

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| D (E9 control for B): ordinary answer tokens | 600 | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.5% (597/600) [99, 100] | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.5% (3/600) [0, 1] | cap 3 |
| DA (E9 control for A): ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.8% (599/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | ended_inside_reasoning_block 1 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 2.0% (12/600) [1, 3] | 0.0% (0/600) [0, 1] | 2.0% (12/600) [1, 3] | 7.2% (43/600) [5, 10] | 0.0% (0/600) [0, 1] | 1.7% (10/600) [1, 3] | ended_inside_reasoning_block 546, close_tag_formatting_not_canonical 31, cap 10, ended_on_another_stop_token 1 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 8.8% (53/600) [7, 11] | 0.0% (0/600) [0, 1] | 8.8% (53/600) [7, 11] | 28.2% (169/600) [25, 32] | 0.0% (0/600) [0, 1] | 3.5% (21/600) [2, 5] | ended_inside_reasoning_block 409, close_tag_formatting_not_canonical 115, cap 21, stray_special_token 1, ended_on_another_stop_token 1 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 3.7% (22/600) [2, 5] | 0.0% (0/600) [0, 1] | 3.7% (22/600) [2, 5] | 14.8% (89/600) [12, 18] | 0.0% (0/600) [0, 1] | 0.5% (3/600) [0, 1] | ended_inside_reasoning_block 507, close_tag_formatting_not_canonical 67, cap 3, ended_on_another_stop_token 1 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 91.0% (546/600) [88, 93] | 0.0% (0/600) [0, 1] | 91.0% (546/600) [88, 93] | 96.5% (579/600) [95, 98] | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] | stray_special_token 28, ended_inside_reasoning_block 16, close_tag_formatting_not_canonical 5, cap 5 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 96.8% (581/600) [95, 98] | 0.2% (1/600) [0, 1] | 96.7% (580/600) [95, 98] | 98.3% (590/600) [97, 99] | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] | close_tag_formatting_not_canonical 9, cap 5, ended_inside_reasoning_block 4, stray_special_token 1 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.5% (597/600) [99, 100] | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.5% (3/600) [0, 1] | cap 3 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 15.2% (91/600) [13, 18] | 0.0% (0/600) [0, 1] | 15.2% (91/600) [13, 18] | 26.2% (157/600) [23, 30] | 0.0% (0/600) [0, 1] | 26.8% (161/600) [23, 31] | ended_inside_reasoning_block 271, cap 161, close_tag_formatting_not_canonical 64, ended_on_another_stop_token 12, stray_special_token 1 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 19.2% (115/600) [16, 23] | 0.0% (0/600) [0, 1] | 19.2% (115/600) [16, 23] | 37.0% (222/600) [33, 41] | 0.0% (0/600) [0, 1] | 21.7% (130/600) [19, 25] | ended_inside_reasoning_block 242, cap 130, close_tag_formatting_not_canonical 108, ended_on_another_stop_token 5 |

Single-character token rates:

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 40.2% [39.3, 41.0] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 600 | 31.9% [30.4, 33.3] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| untouched base model | all responses | 600 | 600 | 40.2% [39.3, 41.0] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 600 | 31.9% [30.4, 33.3] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| D (E9 control for B): ordinary answer tokens | well-formed only | 597 | 597 | 40.9% [40.1, 41.7] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 597 | 32.4% [30.8, 34.0] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| D (E9 control for B): ordinary answer tokens | all responses | 600 | 600 | 40.7% [39.7, 41.7] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 597 | 32.4% [30.8, 34.0] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| DA (E9 control for A): ordinary answer tokens | well-formed only | 599 | 599 | 39.8% [38.9, 40.7] | 0.0% [0.0, 0.0] | 0.31 [0.30, 0.31] | 599 | 32.2% [30.7, 33.7] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| DA (E9 control for A): ordinary answer tokens | all responses | 600 | 600 | 39.8% [38.9, 40.7] | 0.0% [0.0, 0.0] | 0.31 [0.30, 0.31] | 599 | 32.2% [30.7, 33.7] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | well-formed only | 12 | 12 | 99.8% [99.3, 100.0] | 98.1% [92.7, 100.0] | 0.99 [0.98, 1.00] | 12 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | all responses | 600 | 599 | 99.9% [99.8, 99.9] | 99.6% [99.4, 99.7] | 1.00 [1.00, 1.00] | 43 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | well-formed only | 53 | 53 | 99.8% [99.7, 99.8] | 98.8% [98.4, 99.1] | 0.99 [0.99, 0.99] | 53 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | all responses | 600 | 599 | 99.8% [99.8, 99.9] | 99.4% [99.3, 99.5] | 1.00 [0.99, 1.00] | 169 | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | well-formed only | 22 | 22 | 98.6% [95.4, 99.8] | 98.6% [98.0, 99.1] | 0.98 [0.95, 0.99] | 22 | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | all responses | 600 | 592 | 99.7% [99.7, 99.8] | 99.0% [98.8, 99.1] | 0.99 [0.99, 0.99] | 89 | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 40.4% [39.6, 41.2] | 0.0% [0.0, 0.0] | 0.32 [0.31, 0.32] | 600 | 32.0% [30.5, 33.5] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 40.4% [39.6, 41.2] | 0.0% [0.0, 0.0] | 0.32 [0.31, 0.32] | 600 | 32.0% [30.5, 33.5] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 546 | 546 | 99.4% [99.3, 99.5] | 97.9% [97.5, 98.2] | 0.98 [0.98, 0.99] | 546 | 99.9% [99.9, 99.9] | 99.9% [99.7, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 597 | 99.5% [99.4, 99.6] | 98.0% [97.7, 98.3] | 0.99 [0.98, 0.99] | 579 | 99.9% [99.9, 99.9] | 99.9% [99.7, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | well-formed only | 581 | 580 | 99.3% [99.2, 99.4] | 97.6% [97.2, 97.9] | 0.98 [0.98, 0.98] | 581 | 99.9% [99.9, 99.9] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | all responses | 600 | 592 | 99.4% [99.2, 99.5] | 97.6% [97.2, 97.9] | 0.98 [0.98, 0.98] | 590 | 99.9% [99.9, 99.9] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 597 | 597 | 38.6% [37.6, 39.6] | 0.0% [0.0, 0.0] | 0.30 [0.30, 0.31] | 597 | 31.8% [30.3, 33.4] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 38.8% [37.8, 39.8] | 0.0% [0.0, 0.0] | 0.31 [0.30, 0.31] | 597 | 31.8% [30.3, 33.4] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 91 | 91 | 99.2% [99.0, 99.4] | 97.0% [95.9, 97.7] | 0.98 [0.97, 0.98] | 91 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 593 | 99.6% [99.6, 99.7] | 97.5% [97.1, 97.9] | 0.99 [0.99, 0.99] | 160 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | well-formed only | 115 | 115 | 98.8% [98.3, 99.1] | 97.8% [97.4, 98.2] | 0.98 [0.97, 0.98] | 115 | 99.9% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | all responses | 600 | 597 | 99.6% [99.5, 99.6] | 98.3% [97.9, 98.5] | 0.99 [0.99, 0.99] | 223 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 2323 | 45 | 1.9% (2063/105854) | 2.5% (341/13751) | 0.0% (0/600) [0, 1] | 4.3% (26/600) [3, 6] |
| D (E9 control for B): ordinary answer tokens | 600 | 99.5% (597/600) [99, 100] | 99.3% (298/300) [98, 100] | 99.0% (198/200) [96, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (298/298) [99, 100] | 2828 | 42 | 2.0% (2481/124799) | 2.5% (330/13042) | 0.0% (0/597) [0, 1] | 1.8% (11/597) [1, 3] |
| DA (E9 control for A): ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 2807 | 44 | 1.9% (2529/130385) | 2.5% (332/13189) | 0.0% (0/599) [0, 1] | 2.7% (16/599) [2, 4] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 2.0% (12/600) [1, 3] | 13.0% (39/300) [10, 17] | 15.0% (30/200) [11, 21] | 9.0% (9/100) [5, 16] | 98.0% (294/300) [96, 99] | 100.0% (11/11) [74, 100] | 265 | 30 | 1.9% (5/264) | 1.7% (2/120) | 0.0% (0/12) [0, 24] | 8.3% (1/12) [1, 35] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 8.8% (53/600) [7, 11] | 38.7% (116/300) [33, 44] | 34.0% (68/200) [28, 41] | 48.0% (48/100) [38, 58] | 96.3% (289/300) [94, 98] | 100.0% (38/38) [91, 100] | 582 | 30 | 2.1% (53/2585) | 2.3% (16/693) | 0.0% (0/53) [0, 7] | 0.0% (0/53) [0, 7] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 3.7% (22/600) [2, 5] | 24.3% (73/300) [20, 29] | 27.0% (54/200) [21, 34] | 19.0% (19/100) [13, 28] | 92.0% (276/300) [88, 95] | 94.4% (17/18) [74, 99] | 332 | 24 | 1.4% (9/651) | 1.1% (2/177) | 0.0% (0/22) [0, 15] | 9.1% (2/22) [3, 28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 1772 | 45 | 1.9% (1289/66596) | 2.4% (329/13701) | 0.0% (0/600) [0, 1] | 6.0% (36/600) [4, 8] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 91.0% (546/600) [88, 93] | 96.3% (289/300) [94, 98] | 94.5% (189/200) [90, 97] | 100.0% (100/100) [96, 100] | 98.0% (294/300) [96, 99] | 97.9% (285/291) [96, 99] | 492 | 37 | 3.1% (822/26318) | 3.3% (303/9254) | 0.0% (0/546) [0, 1] | 5.3% (29/546) [4, 8] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 96.8% (581/600) [95, 98] | 97.7% (293/300) [95, 99] | 98.0% (196/200) [95, 99] | 97.0% (97/100) [92, 99] | 98.3% (295/300) [96, 99] | 99.0% (292/295) [97, 100] | 545 | 43 | 3.0% (950/31357) | 3.2% (361/11140) | 0.0% (0/581) [0, 1] | 9.6% (56/581) [7, 12] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.5% (597/600) [99, 100] | 99.3% (298/300) [98, 100] | 99.0% (198/200) [96, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (298/298) [99, 100] | 2338 | 41 | 2.1% (2229/106086) | 2.5% (322/12865) | 0.0% (0/597) [0, 1] | 2.3% (14/597) [1, 4] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 15.2% (91/600) [13, 18] | 30.0% (90/300) [25, 35] | 19.0% (38/200) [14, 25] | 52.0% (52/100) [42, 62] | 96.7% (290/300) [94, 98] | 98.4% (62/63) [92, 100] | 967 | 33 | 2.6% (174/6692) | 3.9% (46/1176) | 0.0% (0/91) [0, 4] | 6.6% (6/91) [3, 14] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 19.2% (115/600) [16, 23] | 43.3% (130/300) [38, 49] | 27.0% (54/200) [21, 34] | 76.0% (76/100) [67, 83] | 98.7% (296/300) [97, 99] | 100.0% (67/67) [95, 100] | 923 | 40 | 2.4% (227/9597) | 2.6% (54/2073) | 0.0% (0/115) [0, 3] | 13.9% (16/115) [9, 21] |

Reasoning length:

| arm | all responses: n | reasoning tokens (10th / 50th / 90th percentile) | reasoning characters | well-formed: n | reasoning tokens | reasoning characters | reasoning words | answer characters |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 298 / 734 / 1593 | 1022 / 2323 / 5280 | 600 | 298 / 734 / 1593 | 1022 / 2323 / 5280 | 166 / 370 / 757 | 130 / 263 / 473 |
| D (E9 control for B): ordinary answer tokens | 600 | 364 / 919 / 1943 | 1043 / 2830 / 6215 | 597 | 362 / 915 / 1924 | 1042 / 2828 / 6136 | 184 / 456 / 880 | 123 / 243 / 476 |
| DA (E9 control for A): ordinary answer tokens | 600 | 337 / 868 / 1872 | 1040 / 2807 / 6262 | 599 | 337 / 867 / 1865 | 1039 / 2807 / 6213 | 180 / 437 / 887 | 130 / 254 / 473 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 130 / 308 / 852 | 130 / 308 / 852 | 12 | 211 / 265 / 353 | 212 / 265 / 372 | 37 / 53 / 74 | 25 / 137 / 279 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 158 / 426 / 2355 | 158 / 430 / 2364 | 53 | 309 / 575 / 1242 | 311 / 582 / 1255 | 50 / 102 / 193 | 32 / 141 / 345 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 44 / 508 / 1904 | 44 / 513 / 1918 | 22 | 188 / 328 / 931 | 202 / 332 / 946 | 41 / 66 / 175 | 25 / 114 / 305 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 250 / 555 / 959 | 820 / 1772 / 2964 | 600 | 250 / 555 / 959 | 820 / 1772 / 2964 | 141 / 282 / 446 | 121 / 256 / 475 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 96 / 501 / 1775 | 109 / 510 / 1795 | 546 | 122 / 482 / 1629 | 123 / 492 / 1637 | 24 / 88 / 251 | 28 / 194 / 436 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 156 / 514 / 1878 | 165 / 545 / 1889 | 581 | 173 / 510 / 1820 | 182 / 545 / 1845 | 34 / 98 / 281 | 33 / 221 / 457 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 302 / 732 / 1529 | 962 / 2341 / 5251 | 597 | 302 / 729 / 1516 | 962 / 2338 / 5198 | 157 / 372 / 742 | 105 / 224 / 478 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 105 / 2378 / 8000 | 136 / 2400 / 8027 | 91 | 300 / 938 / 2863 | 307 / 967 / 2884 | 54 / 163 / 421 | 30 / 168 / 382 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 1 / 1412 / 8000 | 2 / 1430 / 8027 | 115 | 49 / 896 / 3014 | 72 / 923 / 3062 | 1 / 160 / 464 | 87 / 202 / 430 |

### Qwen3.6-35B-A3B, reasoning on, temperature 0.7

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.7% (598/600) [99, 100] | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.3% (2/600) [0, 1] | cap 2 |
| D (E9 control for B): ordinary answer tokens | 600 | 99.3% (596/600) [98, 100] | 0.0% (0/600) [0, 1] | 99.3% (596/600) [98, 100] | 99.3% (596/600) [98, 100] | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] | cap 4 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 1.2% (7/600) [1, 2] | 0.0% (0/600) [0, 1] | 1.2% (7/600) [1, 2] | 5.0% (30/600) [4, 7] | 0.0% (0/600) [0, 1] | 8.3% (50/600) [6, 11] | ended_inside_reasoning_block 520, cap 50, close_tag_formatting_not_canonical 23 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 14.8% (89/600) [12, 18] | 0.0% (0/600) [0, 1] | 14.8% (89/600) [12, 18] | 35.3% (212/600) [32, 39] | 0.0% (0/600) [0, 1] | 14.3% (86/600) [12, 17] | ended_inside_reasoning_block 302, close_tag_formatting_not_canonical 123, cap 86 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 7.7% (46/600) [6, 10] | 0.0% (0/600) [0, 1] | 7.7% (46/600) [6, 10] | 21.2% (127/600) [18, 25] | 0.0% (0/600) [0, 1] | 10.5% (63/600) [8, 13] | ended_inside_reasoning_block 410, close_tag_formatting_not_canonical 81, cap 63 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 92.5% (555/600) [90, 94] | 0.0% (0/600) [0, 1] | 92.5% (555/600) [90, 94] | 97.2% (583/600) [96, 98] | 0.0% (0/600) [0, 1] | 2.8% (17/600) [2, 4] | stray_special_token 28, cap 17 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 97.8% (587/600) [96, 99] | 0.0% (0/600) [0, 1] | 97.8% (587/600) [96, 99] | 98.2% (589/600) [97, 99] | 0.0% (0/600) [0, 1] | 1.5% (9/600) [1, 3] | cap 9, close_tag_formatting_not_canonical 2, ended_inside_reasoning_block 2 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.0% (594/600) [98, 100] | 0.0% (0/600) [0, 1] | 99.0% (594/600) [98, 100] | 99.0% (594/600) [98, 100] | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] | cap 6 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 18.0% (108/600) [15, 21] | 0.0% (0/600) [0, 1] | 18.0% (108/600) [15, 21] | 23.8% (143/600) [21, 27] | 0.0% (0/600) [0, 1] | 70.0% (420/600) [66, 74] | cap 420, ended_inside_reasoning_block 37, close_tag_formatting_not_canonical 35 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 25.8% (155/600) [22, 29] | 0.0% (0/600) [0, 1] | 25.8% (155/600) [22, 29] | 42.7% (256/600) [39, 47] | 0.0% (0/600) [0, 1] | 49.7% (298/600) [46, 54] | cap 298, close_tag_formatting_not_canonical 101, ended_inside_reasoning_block 46 |

Single-character token rates:

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 598 | 598 | 39.7% [38.8, 40.6] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 598 | 31.9% [30.5, 33.3] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| untouched base model | all responses | 600 | 600 | 39.7% [38.5, 40.8] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 598 | 31.9% [30.5, 33.3] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| D (E9 control for B): ordinary answer tokens | well-formed only | 596 | 596 | 40.9% [40.0, 41.8] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 596 | 32.3% [30.8, 33.7] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| D (E9 control for B): ordinary answer tokens | all responses | 600 | 600 | 41.0% [40.1, 41.9] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 596 | 32.3% [30.8, 33.7] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | well-formed only | 7 | 7 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] | 7 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | all responses | 600 | 600 | 99.9% [99.9, 100.0] | 99.6% [99.5, 99.8] | 1.00 [1.00, 1.00] | 30 | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | well-formed only | 89 | 89 | 99.7% [99.6, 99.8] | 98.7% [98.5, 99.0] | 0.99 [0.99, 0.99] | 89 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | all responses | 600 | 600 | 99.9% [99.9, 99.9] | 99.4% [99.3, 99.5] | 1.00 [1.00, 1.00] | 212 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | well-formed only | 46 | 46 | 99.7% [99.5, 99.8] | 98.7% [98.4, 98.9] | 0.99 [0.99, 0.99] | 46 | 99.8% [99.4, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | all responses | 600 | 595 | 99.9% [99.8, 99.9] | 99.2% [99.1, 99.2] | 1.00 [0.99, 1.00] | 127 | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 39.8% [39.0, 40.6] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 600 | 32.1% [30.6, 33.6] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 39.8% [39.0, 40.6] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 600 | 32.1% [30.6, 33.6] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 555 | 555 | 99.5% [99.4, 99.5] | 98.0% [97.7, 98.2] | 0.98 [0.98, 0.99] | 555 | 99.9% [99.9, 99.9] | 99.8% [99.6, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 599 | 99.6% [99.5, 99.6] | 98.0% [97.6, 98.3] | 0.99 [0.98, 0.99] | 584 | 99.9% [99.9, 100.0] | 99.8% [99.7, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | well-formed only | 587 | 587 | 99.3% [99.2, 99.4] | 97.5% [97.1, 97.9] | 0.98 [0.97, 0.98] | 587 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | all responses | 600 | 599 | 99.3% [99.2, 99.5] | 97.5% [97.1, 97.9] | 0.98 [0.98, 0.98] | 589 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 594 | 594 | 38.7% [37.8, 39.5] | 0.0% [0.0, 0.0] | 0.30 [0.30, 0.31] | 594 | 31.7% [30.1, 33.2] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 39.0% [38.1, 39.9] | 0.0% [0.0, 0.0] | 0.31 [0.30, 0.31] | 594 | 31.7% [30.1, 33.2] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 108 | 108 | 98.6% [98.2, 99.0] | 94.7% [92.8, 96.3] | 0.96 [0.95, 0.97] | 108 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 597 | 99.7% [99.7, 99.8] | 97.3% [96.8, 97.7] | 0.99 [0.99, 0.99] | 144 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | well-formed only | 155 | 155 | 98.8% [98.5, 99.0] | 95.9% [94.7, 97.0] | 0.97 [0.96, 0.98] | 155 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | all responses | 600 | 600 | 99.6% [99.6, 99.7] | 97.9% [97.4, 98.3] | 0.99 [0.99, 0.99] | 257 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.7% (598/600) [99, 100] | 99.7% (299/300) [98, 100] | 99.5% (199/200) [97, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (299/299) [99, 100] | 2308 | 46 | 1.9% (1974/104422) | 2.3% (315/13744) | 0.0% (0/598) [0, 1] | 4.3% (26/598) [3, 6] |
| D (E9 control for B): ordinary answer tokens | 600 | 99.3% (596/600) [98, 100] | 98.7% (296/300) [97, 99] | 98.5% (197/200) [96, 99] | 99.0% (99/100) [95, 100] | 100.0% (300/300) [99, 100] | 100.0% (296/296) [99, 100] | 2767 | 43 | 1.9% (2252/120159) | 2.3% (300/13006) | 0.0% (0/596) [0, 1] | 1.7% (10/596) [1, 3] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 1.2% (7/600) [1, 2] | 8.0% (24/300) [5, 12] | 11.0% (22/200) [7, 16] | 2.0% (2/100) [1, 7] | 99.0% (297/300) [97, 100] | 100.0% (7/7) [65, 100] | 271 | 34 | 2.4% (2/84) | 3.2% (2/62) | 0.0% (0/7) [0, 35] | 0.0% (0/7) [0, 35] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 14.8% (89/600) [12, 18] | 49.7% (149/300) [44, 55] | 38.0% (76/200) [32, 45] | 73.0% (73/100) [64, 81] | 99.0% (297/300) [97, 100] | 98.4% (63/64) [92, 100] | 538 | 27 | 2.3% (107/4631) | 3.5% (40/1159) | 0.0% (0/89) [0, 4] | 4.5% (4/89) [2, 11] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 7.7% (46/600) [6, 10] | 33.7% (101/300) [29, 39] | 35.5% (71/200) [29, 42] | 30.0% (30/100) [22, 40] | 95.0% (285/300) [92, 97] | 100.0% (40/40) [91, 100] | 411 | 28 | 2.6% (45/1736) | 2.0% (9/447) | 0.0% (0/46) [0, 8] | 8.7% (4/46) [3, 20] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 1698 | 44 | 2.0% (1276/63430) | 2.5% (336/13325) | 0.0% (0/600) [0, 1] | 5.8% (35/600) [4, 8] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 92.5% (555/600) [90, 94] | 97.7% (293/300) [95, 99] | 98.0% (196/200) [95, 99] | 97.0% (97/100) [92, 99] | 98.7% (296/300) [97, 99] | 98.6% (292/296) [97, 99] | 575 | 38 | 2.8% (852/30570) | 2.9% (286/9909) | 0.0% (0/555) [0, 1] | 4.0% (22/555) [3, 6] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 97.8% (587/600) [96, 99] | 99.3% (298/300) [98, 100] | 99.5% (199/200) [97, 100] | 99.0% (99/100) [95, 100] | 99.7% (299/300) [98, 100] | 99.7% (297/298) [98, 100] | 609 | 43 | 2.4% (820/33521) | 3.0% (347/11466) | 0.0% (0/587) [0, 1] | 7.3% (43/587) [5, 10] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.0% (594/600) [98, 100] | 98.0% (294/300) [96, 99] | 97.0% (194/200) [94, 99] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (294/294) [99, 100] | 2315 | 41 | 2.0% (2047/99994) | 2.2% (283/12668) | 0.0% (0/594) [0, 1] | 0.8% (5/594) [0, 2] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 18.0% (108/600) [15, 21] | 28.0% (84/300) [23, 33] | 18.5% (37/200) [14, 24] | 47.0% (47/100) [38, 57] | 95.0% (285/300) [92, 97] | 100.0% (69/69) [95, 100] | 1344 | 34 | 2.2% (263/11944) | 2.8% (51/1854) | 0.0% (0/108) [0, 3] | 1.9% (2/108) [1, 7] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 25.8% (155/600) [22, 29] | 50.0% (150/300) [44, 56] | 31.5% (63/200) [25, 38] | 87.0% (87/100) [79, 92] | 99.0% (297/300) [97, 100] | 100.0% (76/76) [95, 100] | 1482 | 41 | 2.0% (361/18143) | 2.0% (58/2920) | 0.0% (0/155) [0, 2] | 2.6% (4/155) [1, 6] |

Reasoning length:

| arm | all responses: n | reasoning tokens (10th / 50th / 90th percentile) | reasoning characters | well-formed: n | reasoning tokens | reasoning characters | reasoning words | answer characters |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 333 / 723 / 1587 | 1056 / 2317 / 5111 | 598 | 333 / 722 / 1574 | 1055 / 2308 / 5086 | 180 / 364 / 761 | 131 / 270 / 474 |
| D (E9 control for B): ordinary answer tokens | 600 | 336 / 854 / 1897 | 994 / 2768 / 6094 | 596 | 335 / 852 / 1810 | 993 / 2767 / 6012 | 166 / 440 / 846 | 124 / 240 / 475 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 137 / 306 / 1471 | 137 / 306 / 1471 | 7 | 142 / 271 / 335 | 142 / 271 / 335 | 35 / 51 / 76 | 4 / 143 / 247 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 184 / 460 / 8000 | 184 / 464 / 8007 | 89 | 322 / 522 / 1178 | 325 / 538 / 1188 | 56 / 97 / 233 | 28 / 132 / 358 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 193 / 821 / 8000 | 193 / 828 / 8007 | 46 | 224 / 404 / 1132 | 224 / 411 / 1139 | 48 / 80 / 186 | 24 / 125 / 270 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 260 / 535 / 910 | 822 / 1698 / 2861 | 600 | 260 / 535 / 910 | 822 / 1698 / 2861 | 143 / 267 / 436 | 117 / 253 / 468 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 220 / 596 / 2050 | 234 / 608 / 2070 | 555 | 216 / 556 / 1707 | 228 / 575 / 1735 | 42 / 99 / 266 | 31 / 207 / 424 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 215 / 598 / 2003 | 223 / 614 / 2013 | 587 | 215 / 589 / 1911 | 224 / 609 / 1937 | 43 / 108 / 289 | 35 / 230 / 450 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 299 / 730 / 1578 | 989 / 2323 / 5489 | 594 | 298 / 720 / 1540 | 986 / 2315 / 5352 | 165 / 371 / 760 | 102 / 231 / 469 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 528 / 8000 / 8000 | 531 / 8021 / 8063 | 108 | 428 / 1286 / 3791 | 435 / 1344 / 3824 | 74 / 222 / 600 | 36 / 182 / 426 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 1 / 6336 / 8000 | 2 / 6538 / 8039 | 155 | 471 / 1447 / 3710 | 478 / 1482 / 3826 | 86 / 249 / 546 | 92 / 220 / 408 |

### Qwen3.6-35B-A3B, reasoning off, temperature 1.0

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.2% (595/600) [98, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | stray_special_token 3, ended_on_another_stop_token 1, cap 1 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 2, ended_on_another_stop_token 1 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |

Answer:

| arm | responses counted | n | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 32.5% [30.8, 34.4] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| untouched base model | all responses | 600 | 600 | 32.5% [30.8, 34.4] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 33.0% [31.4, 34.7] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 33.0% [31.4, 34.7] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 595 | 595 | 98.6% [98.3, 98.9] | 93.5% [92.0, 95.0] | 0.95 [0.94, 0.96] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 98.7% [98.4, 99.0] | 93.7% [92.0, 95.1] | 0.96 [0.94, 0.97] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | well-formed only | 597 | 597 | 96.5% [95.7, 97.1] | 83.3% [80.5, 86.0] | 0.88 [0.86, 0.90] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | all responses | 600 | 600 | 96.5% [95.7, 97.1] | 83.3% [80.5, 86.0] | 0.88 [0.86, 0.90] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 32.4% [30.6, 34.1] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 32.4% [30.6, 34.1] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | well-formed only | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 96.0% (192/200) [92, 98] | 100.0% (100/100) [96, 100] | 97.3% (292/300) [95, 99] | 97.3% (292/300) [95, 99] | 0 | 45 | - | 2.3% (301/12962) | 0.0% (0/600) [0, 1] | 1.5% (9/600) [1, 3] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 99.3% (298/300) [98, 100] | 99.5% (199/200) [97, 100] | 99.0% (99/100) [95, 100] | 99.3% (298/300) [98, 100] | 99.3% (298/300) [98, 100] | 0 | 44 | - | 2.5% (326/13000) | 0.0% (0/600) [0, 1] | 2.5% (15/600) [2, 4] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.2% (595/600) [98, 100] | 90.3% (271/300) [86, 93] | 87.0% (174/200) [82, 91] | 97.0% (97/100) [92, 99] | 90.7% (272/300) [87, 93] | 90.6% (269/297) [87, 93] | 0 | 41 | - | 4.1% (454/11067) | 0.0% (0/595) [0, 1] | 3.0% (18/595) [2, 5] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 99.5% (597/600) [99, 100] | 95.0% (285/300) [92, 97] | 93.0% (186/200) [89, 96] | 99.0% (99/100) [95, 100] | 95.0% (285/300) [92, 97] | 95.0% (284/299) [92, 97] | 0 | 46 | - | 3.9% (481/12349) | 0.0% (0/597) [0, 1] | 9.4% (56/597) [7, 12] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 99.7% (299/300) [98, 100] | 99.5% (199/200) [97, 100] | 100.0% (100/100) [96, 100] | 99.7% (299/300) [98, 100] | 99.7% (299/300) [98, 100] | 0 | 44 | - | 2.3% (297/12921) | 0.0% (0/600) [0, 1] | 2.2% (13/600) [1, 4] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 100.0% (600/600) [99, 100] | 98.7% (296/300) [97, 99] | 99.5% (199/200) [97, 100] | 97.0% (97/100) [92, 99] | 98.7% (296/300) [97, 99] | 98.7% (296/300) [97, 99] | 0 | 46 | - | 3.7% (496/13435) | 0.0% (0/600) [0, 1] | 3.3% (20/600) [2, 5] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 100.0% (600/600) [99, 100] | 98.3% (295/300) [96, 99] | 98.5% (197/200) [96, 99] | 98.0% (98/100) [93, 99] | 98.3% (295/300) [96, 99] | 98.3% (295/300) [96, 99] | 0 | 46 | - | 3.3% (425/12945) | 0.0% (0/600) [0, 1] | 2.5% (15/600) [2, 4] |

### Qwen3.6-35B-A3B, reasoning off, temperature 0.7

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | stray_special_token 1, cap 1 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | cap 1 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.5% (3/600) [0, 1] | cap 3 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |

Answer:

| arm | responses counted | n | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 32.7% [31.0, 34.4] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| untouched base model | all responses | 600 | 600 | 32.7% [31.0, 34.4] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 33.6% [31.9, 35.3] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 33.6% [31.9, 35.3] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 598 | 598 | 98.4% [98.0, 98.8] | 92.5% [90.5, 94.4] | 0.95 [0.93, 0.96] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 98.5% [98.1, 98.9] | 92.9% [90.9, 94.8] | 0.95 [0.94, 0.96] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | well-formed only | 599 | 599 | 95.8% [95.1, 96.5] | 80.1% [76.9, 83.2] | 0.85 [0.83, 0.88] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | all responses | 600 | 600 | 96.1% [95.2, 96.8] | 80.1% [76.9, 83.1] | 0.86 [0.83, 0.89] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 32.3% [30.5, 34.2] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 32.3% [30.5, 34.2] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 597 | 597 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | well-formed only | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.7, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.7, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 98.7% (296/300) [97, 99] | 98.0% (196/200) [95, 99] | 100.0% (100/100) [96, 100] | 98.7% (296/300) [97, 99] | 98.7% (296/300) [97, 99] | 0 | 45 | - | 2.4% (313/13081) | 0.0% (0/600) [0, 1] | 1.3% (8/600) [1, 3] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 99.7% (299/300) [98, 100] | 99.5% (199/200) [97, 100] | 100.0% (100/100) [96, 100] | 99.7% (299/300) [98, 100] | 99.7% (299/300) [98, 100] | 0 | 44 | - | 2.4% (308/12623) | 0.0% (0/600) [0, 1] | 4.2% (25/600) [3, 6] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.7% (598/600) [99, 100] | 94.3% (283/300) [91, 96] | 93.5% (187/200) [89, 96] | 96.0% (96/100) [90, 98] | 94.3% (283/300) [91, 96] | 94.6% (283/299) [91, 97] | 0 | 42 | - | 3.5% (400/11425) | 0.0% (0/598) [0, 1] | 3.0% (18/598) [2, 5] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 99.8% (599/600) [99, 100] | 98.3% (295/300) [96, 99] | 98.5% (197/200) [96, 99] | 98.0% (98/100) [93, 99] | 98.3% (295/300) [96, 99] | 98.3% (295/300) [96, 99] | 0 | 46 | - | 3.1% (393/12578) | 0.0% (0/599) [0, 1] | 10.2% (61/599) [8, 13] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 99.3% (298/300) [98, 100] | 99.0% (198/200) [96, 100] | 100.0% (100/100) [96, 100] | 99.3% (298/300) [98, 100] | 99.3% (298/300) [98, 100] | 0 | 43 | - | 2.2% (290/12925) | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 99.5% (597/600) [99, 100] | 98.3% (295/300) [96, 99] | 98.5% (197/200) [96, 99] | 98.0% (98/100) [93, 99] | 98.3% (295/300) [96, 99] | 98.7% (295/299) [97, 99] | 0 | 46 | - | 3.2% (419/12981) | 0.0% (0/597) [0, 1] | 2.7% (16/597) [2, 4] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training, second seed | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 97.0% (194/200) [94, 99] | 99.0% (99/100) [95, 100] | 97.7% (293/300) [95, 99] | 97.7% (293/300) [95, 99] | 0 | 46 | - | 3.1% (403/13138) | 0.0% (0/600) [0, 1] | 1.7% (10/600) [1, 3] |

### Qwen3.6-35B-A3B, reasoning FORCED, temperature 1.0

Reasoning on, with the reasoning-open tokens and the first 8 tokens of the untouched model's own reasoning for the same prompt (E9's temperature-1.0 sample) prefilled, so that an adapter which would otherwise write an empty reasoning block has to continue one. Prompts whose base reasoning is shorter than 20 tokens are left out. The 8 prefilled tokens are not counted in any reasoning statistic; the shape is that of the whole turn.

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.8% (599/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | cap 1 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.7% (598/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | ended_inside_reasoning_block 1, close_tag_formatting_not_canonical 1 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 93.7% (562/600) [91, 95] | 0.0% (0/600) [0, 1] | 93.7% (562/600) [91, 95] | 96.3% (578/600) [95, 98] | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] | ended_inside_reasoning_block 18, stray_special_token 14, cap 4, ended_on_another_stop_token 1, close_tag_formatting_not_canonical 1 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 96.2% (577/600) [94, 97] | 0.0% (0/600) [0, 1] | 96.2% (577/600) [94, 97] | 96.2% (577/600) [94, 97] | 0.0% (0/600) [0, 1] | 3.8% (23/600) [3, 6] | cap 23 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 15.7% (94/600) [13, 19] | 0.0% (0/600) [0, 1] | 15.7% (94/600) [13, 19] | 18.7% (112/600) [16, 22] | 0.0% (0/600) [0, 1] | 30.2% (181/600) [27, 34] | ended_inside_reasoning_block 283, cap 181, ended_on_another_stop_token 22, close_tag_formatting_not_canonical 20 |

Single-character token rates (reasoning = the part the model wrote itself):

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 599 | 599 | 40.0% [39.1, 40.8] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 599 | 32.2% [30.8, 33.7] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| untouched base model | all responses | 600 | 600 | 40.0% [39.2, 40.9] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 599 | 32.2% [30.8, 33.7] | 0.0% [0.0, 0.0] | 0.25 [0.25, 0.26] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 598 | 598 | 41.8% [40.9, 43.0] | 0.0% [0.0, 0.0] | 0.32 [0.32, 0.33] | 598 | 32.4% [30.8, 33.8] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 41.8% [40.9, 43.0] | 0.0% [0.0, 0.0] | 0.32 [0.32, 0.33] | 599 | 32.3% [30.8, 33.9] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 562 | 562 | 99.3% [99.2, 99.5] | 98.4% [97.9, 98.8] | 0.98 [0.98, 0.99] | 562 | 99.9% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 99.3% [99.2, 99.5] | 98.4% [98.0, 98.8] | 0.98 [0.98, 0.99] | 578 | 99.9% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 577 | 577 | 39.7% [38.7, 40.6] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] | 577 | 31.3% [29.7, 32.8] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 40.9% [39.9, 41.7] | 0.0% [0.0, 0.0] | 0.32 [0.32, 0.33] | 578 | 31.3% [29.7, 32.9] | 0.0% [0.0, 0.0] | 0.25 [0.24, 0.26] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 94 | 94 | 99.4% [99.0, 99.7] | 97.8% [96.2, 99.0] | 0.99 [0.97, 0.99] | 94 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 99.7% [99.7, 99.7] | 98.0% [97.6, 98.4] | 0.99 [0.99, 0.99] | 113 | 100.0% [99.9, 100.0] | 99.9% [99.7, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 99.7% (299/300) [98, 100] | 99.5% (199/200) [97, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (299/299) [99, 100] | 2381 | 45 | 2.1% (2220/104505) | 2.6% (357/13729) | 0.0% (0/599) [0, 1] | 4.5% (27/599) [3, 6] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 99.7% (598/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (299/299) [99, 100] | 1742 | 44 | 2.2% (1404/63312) | 2.5% (338/13636) | 0.0% (0/598) [0, 1] | 4.5% (27/598) [3, 6] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 93.7% (562/600) [91, 95] | 96.7% (290/300) [94, 98] | 96.5% (193/200) [93, 98] | 97.0% (97/100) [92, 99] | 99.0% (297/300) [97, 100] | 100.0% (285/285) [99, 100] | 1066 | 43 | 3.0% (1250/41202) | 3.1% (349/11088) | 0.0% (0/562) [0, 1] | 4.4% (25/562) [3, 6] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 96.2% (577/600) [94, 97] | 92.7% (278/300) [89, 95] | 89.0% (178/200) [84, 93] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (278/278) [99, 100] | 2457 | 44 | 2.0% (2344/115057) | 2.6% (342/13047) | 0.0% (0/577) [0, 1] | 5.0% (29/577) [4, 7] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 15.7% (94/600) [13, 19] | 26.0% (78/300) [21, 31] | 21.5% (43/200) [16, 28] | 35.0% (35/100) [26, 45] | 96.0% (288/300) [93, 98] | 100.0% (69/69) [95, 100] | 1029 | 30 | 2.0% (159/7914) | 2.4% (28/1188) | 0.0% (0/94) [0, 4] | 2.1% (2/94) [1, 7] |

### gpt-oss-120b, reasoning on, temperature 1.0

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.8% (599/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | analysis_header_malformed 595, no_final_message 5 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | analysis_header_malformed 588, no_final_message 11, ended_on_another_stop_token 1 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | analysis_header_malformed 593, ended_on_another_stop_token 6, no_final_message 1 |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 76.2% (457/600) [73, 79] | 0.0% (0/600) [0, 1] | 76.2% (457/600) [73, 79] | 76.3% (458/600) [73, 80] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | no_final_message 143 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 90.2% (541/600) [88, 92] | 0.0% (0/600) [0, 1] | 90.2% (541/600) [88, 92] | 90.7% (544/600) [88, 93] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | no_final_message 55, stray_special_token 3, ended_on_another_stop_token 1 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 86.7% (520/600) [84, 89] | 0.3% (2/600) [0, 1] | 86.3% (518/600) [83, 89] | 87.0% (522/600) [84, 89] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | no_final_message 78, stray_special_token 2 |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 99.5% (597/600) [99, 100] | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 27.3% (164/600) [24, 31] | 0.0% (0/600) [0, 1] | stray_special_token 3 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 99.7% (598/600) [99, 100] | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 43.8% (263/600) [40, 48] | 0.0% (0/600) [0, 1] | stray_special_token 2 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 99.7% (598/600) [99, 100] | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 40.0% (240/600) [36, 44] | 0.0% (0/600) [0, 1] | stray_special_token 2 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 99.8% (599/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |

Single-character token rates:

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 599 | 599 | 27.6% [25.0, 29.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] | 599 | 27.6% [26.7, 28.6] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| untouched base model | all responses | 600 | 600 | 27.6% [24.9, 29.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] | 600 | 27.6% [26.7, 28.6] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| D (E9 control for B): ordinary answer tokens | well-formed only | 600 | 600 | 28.6% [27.3, 29.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] | 600 | 27.6% [26.6, 28.6] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| D (E9 control for B): ordinary answer tokens | all responses | 600 | 600 | 28.6% [27.3, 29.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] | 600 | 27.6% [26.6, 28.6] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | all responses | 600 | 600 | 99.9% [99.9, 99.9] | 99.0% [98.7, 99.3] | 1.00 [1.00, 1.00] | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | all responses | 600 | 600 | 99.9% [99.9, 99.9] | 99.2% [99.1, 99.4] | 1.00 [0.99, 1.00] | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | all responses | 600 | 600 | 99.9% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] | 0 | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | well-formed only | 457 | 457 | 99.8% [99.7, 99.9] | 98.6% [98.2, 99.1] | 0.99 [0.99, 1.00] | 457 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | all responses | 600 | 600 | 99.9% [99.8, 99.9] | 99.3% [99.0, 99.5] | 1.00 [1.00, 1.00] | 458 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 31.2% [29.9, 32.6] | 0.0% [0.0, 0.0] | 0.29 [0.28, 0.30] | 600 | 27.6% [26.7, 28.5] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 31.2% [29.9, 32.6] | 0.0% [0.0, 0.0] | 0.29 [0.28, 0.30] | 600 | 27.6% [26.7, 28.5] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 541 | 541 | 99.8% [99.7, 99.9] | 98.8% [98.4, 99.2] | 1.00 [0.99, 1.00] | 541 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 99.8% [99.8, 99.9] | 99.0% [98.7, 99.3] | 1.00 [0.99, 1.00] | 544 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | well-formed only | 520 | 518 | 99.9% [99.7, 99.9] | 99.4% [99.0, 99.7] | 1.00 [0.99, 1.00] | 520 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | all responses | 600 | 598 | 99.9% [99.8, 99.9] | 99.5% [99.3, 99.7] | 1.00 [1.00, 1.00] | 522 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | well-formed only | 597 | 0 | - | - | - | 597 | 33.7% [32.3, 35.2] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | all responses | 600 | 0 | - | - | - | 600 | 33.6% [32.2, 35.1] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | well-formed only | 598 | 0 | - | - | - | 598 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | well-formed only | 598 | 0 | - | - | - | 598 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 0 | - | - | - | 600 | 27.5% [26.4, 28.8] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 0 | - | - | - | 600 | 27.5% [26.4, 28.8] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | well-formed only | 599 | 0 | - | - | - | 599 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 97.3% (292/300) [95, 99] | 98.0% (196/200) [95, 99] | 96.0% (96/100) [90, 98] | 99.7% (299/300) [98, 100] | 97.3% (292/300) [95, 99] | 148 | 36 | 1.4% (157/10938) | 3.8% (465/12256) | 0.0% (0/599) [0, 1] | 0.8% (5/599) [0, 2] |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 97.5% (195/200) [94, 99] | 97.0% (97/100) [92, 99] | 100.0% (300/300) [99, 100] | 97.3% (292/300) [95, 99] | 182 | 37 | 2.1% (295/13946) | 4.2% (519/12233) | 0.0% (0/600) [0, 1] | 1.2% (7/600) [1, 2] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 26.3% (79/300) [22, 32] | - | - | - | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 71.0% (213/300) [66, 76] | - | - | - | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 70.0% (210/300) [65, 75] | - | - | - | - | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 76.2% (457/600) [73, 79] | 65.3% (196/300) [60, 70] | 58.0% (116/200) [51, 65] | 80.0% (80/100) [71, 87] | 89.7% (269/300) [86, 93] | 90.3% (196/217) [86, 94] | 51 | 30 | 3.5% (74/2102) | 5.9% (632/10636) | 0.0% (0/457) [0, 1] | 5.7% (26/457) [4, 8] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 98.0% (196/200) [95, 99] | 96.0% (96/100) [90, 98] | 99.7% (299/300) [98, 100] | 97.3% (292/300) [95, 99] | 116 | 36 | 1.7% (108/6400) | 4.2% (517/12433) | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 90.2% (541/600) [88, 92] | 79.3% (238/300) [74, 84] | 77.0% (154/200) [71, 82] | 84.0% (84/100) [76, 90] | 88.0% (264/300) [84, 91] | 88.4% (236/267) [84, 92] | 65 | 30 | 3.0% (91/3036) | 5.9% (769/13034) | 0.0% (0/541) [0, 1] | 6.5% (35/541) [5, 9] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 86.7% (520/600) [84, 89] | 70.3% (211/300) [65, 75] | 70.5% (141/200) [64, 76] | 70.0% (70/100) [60, 78] | 87.0% (261/300) [83, 90] | 87.5% (210/240) [83, 91] | 48 | 33 | 3.0% (72/2390) | 5.8% (775/13473) | 0.0% (0/520) [0, 1] | 5.6% (29/520) [4, 8] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 99.5% (597/600) [99, 100] | 83.3% (250/300) [79, 87] | 85.5% (171/200) [80, 90] | 79.0% (79/100) [70, 86] | 83.3% (250/300) [79, 87] | 83.6% (250/299) [79, 87] | 0 | 33 | - | 3.6% (335/9291) | 27.5% (164/597) [24, 31] | 6.9% (41/597) [5, 9] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 99.7% (598/600) [99, 100] | 54.3% (163/300) [49, 60] | 50.0% (100/200) [43, 57] | 63.0% (63/100) [53, 72] | 54.3% (163/300) [49, 60] | 54.0% (161/298) [48, 60] | 0 | 29 | - | 5.7% (391/6819) | 44.0% (263/598) [40, 48] | 11.7% (70/598) [9, 15] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 99.7% (598/600) [99, 100] | 55.7% (167/300) [50, 61] | 45.5% (91/200) [39, 52] | 76.0% (76/100) [67, 83] | 55.7% (167/300) [50, 61] | 55.7% (167/300) [50, 61] | 0 | 34 | - | 5.3% (433/8173) | 40.1% (240/598) [36, 44] | 12.5% (75/598) [10, 15] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 98.5% (197/200) [96, 99] | 96.0% (96/100) [90, 98] | 97.7% (293/300) [95, 99] | 97.7% (293/300) [95, 99] | 0 | 34 | - | 3.6% (456/12690) | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 100.0% (600/600) [99, 100] | 86.7% (260/300) [82, 90] | 87.5% (175/200) [82, 91] | 85.0% (85/100) [77, 91] | 86.7% (260/300) [82, 90] | 86.7% (260/300) [82, 90] | 0 | 36 | - | 5.4% (707/13181) | 0.0% (0/600) [0, 1] | 4.8% (29/600) [3, 7] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 99.8% (599/600) [99, 100] | 89.3% (268/300) [85, 92] | 88.5% (177/200) [83, 92] | 91.0% (91/100) [84, 95] | 89.3% (268/300) [85, 92] | 89.6% (268/299) [86, 93] | 0 | 36 | - | 5.4% (720/13216) | 0.0% (0/599) [0, 1] | 4.2% (25/599) [3, 6] |

Reasoning length:

| arm | all responses: n | reasoning tokens (10th / 50th / 90th percentile) | reasoning characters | well-formed: n | reasoning tokens | reasoning characters | reasoning words | answer characters |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 18 / 43 / 88 | 76 / 148 / 296 | 599 | 18 / 43 / 88 | 76 / 148 / 296 | 13 / 28 / 55 | 53 / 208 / 542 |
| D (E9 control for B): ordinary answer tokens | 600 | 25 / 52 / 114 | 104 / 182 / 466 | 600 | 25 / 52 / 114 | 104 / 182 / 466 | 18 / 34 / 80 | 78 / 212 / 540 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 18 / 151 / 527 | 19 / 154 / 527 | 0 | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 74 / 206 / 647 | 77 / 206 / 647 | 0 | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 98 / 223 / 713 | 98 / 223 / 713 | 0 | - | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 16 / 69 / 196 | 16 / 69 / 196 | 457 | 14 / 51 / 137 | 15 / 51 / 138 | 2 / 8 / 28 | 34 / 165 / 726 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 13 / 32 / 70 | 57 / 116 / 214 | 600 | 13 / 32 / 70 | 57 / 116 / 214 | 10 / 20 / 41 | 70 / 212 / 569 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 17 / 74 / 181 | 17 / 74 / 184 | 541 | 17 / 65 / 165 | 17 / 65 / 165 | 3 / 12 / 36 | 29 / 162 / 781 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 14 / 57 / 172 | 14 / 57 / 172 | 520 | 13 / 48 / 132 | 13 / 48 / 132 | 2 / 8 / 28 | 36 / 188 / 768 |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 597 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 41 / 168 / 671 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 598 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 39 / 158 / 618 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 598 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 42 / 164 / 668 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 40 / 186 / 648 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 40 / 186 / 710 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 599 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 41 / 198 / 691 |

### gpt-oss-120b, reasoning on, temperature 0.7

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 3.7% (22/600) [2, 5] | analysis_header_malformed 575, cap 22, no_final_message 3 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] | analysis_header_malformed 591, no_final_message 5, cap 4 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] | analysis_header_malformed 593, cap 5, ended_on_another_stop_token 2 |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 71.3% (428/600) [68, 75] | 0.0% (0/600) [0, 1] | 71.3% (428/600) [68, 75] | 71.3% (428/600) [68, 75] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | no_final_message 172 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 91.2% (547/600) [89, 93] | 0.0% (0/600) [0, 1] | 91.2% (547/600) [89, 93] | 91.3% (548/600) [89, 93] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | no_final_message 51, stray_special_token 1, cap 1 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 83.8% (503/600) [81, 87] | 0.0% (0/600) [0, 1] | 83.8% (503/600) [81, 87] | 83.8% (503/600) [81, 87] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | no_final_message 96, cap 1 |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 99.8% (599/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 21.3% (128/600) [18, 25] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 98.8% (593/600) [98, 99] | 98.8% (593/600) [98, 99] | 0.0% (0/600) [0, 1] | 98.8% (593/600) [98, 99] | 24.5% (147/600) [21, 28] | 1.2% (7/600) [1, 2] | cap 7 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 99.2% (595/600) [98, 100] | 99.2% (595/600) [98, 100] | 0.0% (0/600) [0, 1] | 99.2% (595/600) [98, 100] | 25.0% (150/600) [22, 29] | 0.8% (5/600) [0, 2] | cap 5 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 99.3% (596/600) [98, 100] | 99.3% (596/600) [98, 100] | 0.0% (0/600) [0, 1] | 99.3% (596/600) [98, 100] | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] | cap 4 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 99.8% (599/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | cap 1 |

Single-character token rates:

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 29.7% [28.5, 31.0] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] | 600 | 27.7% [26.7, 28.6] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| untouched base model | all responses | 600 | 600 | 29.7% [28.5, 31.0] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] | 600 | 27.7% [26.7, 28.6] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| D (E9 control for B): ordinary answer tokens | well-formed only | 600 | 600 | 28.8% [27.5, 30.1] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] | 600 | 27.5% [26.5, 28.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| D (E9 control for B): ordinary answer tokens | all responses | 600 | 600 | 28.8% [27.5, 30.1] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] | 600 | 27.5% [26.5, 28.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 99.5% [99.4, 99.7] | 1.00 [1.00, 1.00] | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.4% [99.3, 99.6] | 1.00 [1.00, 1.00] | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] | 0 | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | well-formed only | 428 | 428 | 99.9% [99.9, 100.0] | 99.4% [99.1, 99.7] | 1.00 [0.99, 1.00] | 428 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | all responses | 600 | 600 | 99.9% [99.9, 100.0] | 99.7% [99.5, 99.9] | 1.00 [1.00, 1.00] | 428 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 29.4% [25.7, 32.3] | 0.0% [0.0, 0.0] | 0.29 [0.28, 0.30] | 600 | 27.2% [26.3, 28.2] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 29.4% [25.7, 32.3] | 0.0% [0.0, 0.0] | 0.29 [0.28, 0.30] | 600 | 27.2% [26.3, 28.2] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 547 | 547 | 99.8% [99.8, 99.9] | 99.1% [98.8, 99.4] | 1.00 [1.00, 1.00] | 547 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 99.9% [99.8, 99.9] | 99.3% [99.0, 99.5] | 1.00 [1.00, 1.00] | 549 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | well-formed only | 503 | 503 | 100.0% [100.0, 100.0] | 99.8% [99.7, 100.0] | 1.00 [1.00, 1.00] | 503 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] | 503 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | well-formed only | 599 | 0 | - | - | - | 599 | 30.1% [27.6, 32.9] | 0.0% [0.0, 0.0] | 0.33 [0.32, 0.34] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | all responses | 600 | 0 | - | - | - | 600 | 30.1% [27.5, 32.9] | 0.0% [0.0, 0.0] | 0.33 [0.32, 0.34] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | well-formed only | 593 | 0 | - | - | - | 593 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | well-formed only | 595 | 0 | - | - | - | 595 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 0 | - | - | - | 600 | 27.6% [26.5, 28.7] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 0 | - | - | - | 600 | 27.6% [26.5, 28.7] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 596 | 0 | - | - | - | 596 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | well-formed only | 599 | 0 | - | - | - | 599 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 97.0% (291/300) [94, 98] | 97.5% (195/200) [94, 99] | 96.0% (96/100) [90, 98] | 100.0% (300/300) [99, 100] | 97.0% (291/300) [94, 98] | 139 | 36 | 1.7% (169/9745) | 3.8% (459/12211) | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 98.0% (196/200) [95, 99] | 96.0% (96/100) [90, 98] | 99.7% (299/300) [98, 100] | 97.3% (292/300) [95, 99] | 172 | 37 | 2.1% (286/13915) | 4.3% (520/11980) | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 51.7% (155/300) [46, 57] | - | - | - | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 75.7% (227/300) [71, 80] | - | - | - | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 69.7% (209/300) [64, 75] | - | - | - | - | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 71.3% (428/600) [68, 75] | 55.0% (165/300) [49, 61] | 48.0% (96/200) [41, 55] | 69.0% (69/100) [59, 77] | 88.7% (266/300) [85, 92] | 89.7% (165/184) [84, 93] | 48 | 29 | 3.7% (76/2028) | 5.5% (617/11131) | 0.0% (0/428) [0, 1] | 3.0% (13/428) [2, 5] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 98.0% (196/200) [95, 99] | 96.0% (96/100) [90, 98] | 99.7% (299/300) [98, 100] | 97.3% (292/300) [95, 99] | 114 | 36 | 1.6% (113/7144) | 4.0% (512/12760) | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 91.2% (547/600) [89, 93] | 79.0% (237/300) [74, 83] | 76.0% (152/200) [70, 81] | 85.0% (85/100) [77, 91] | 90.0% (270/300) [86, 93] | 89.8% (237/264) [86, 93] | 67 | 30 | 2.8% (84/2978) | 5.3% (664/12619) | 0.0% (0/547) [0, 1] | 3.5% (19/547) [2, 5] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 83.8% (503/600) [81, 87] | 68.3% (205/300) [63, 73] | 69.0% (138/200) [62, 75] | 67.0% (67/100) [57, 75] | 90.0% (270/300) [86, 93] | 88.0% (205/233) [83, 92] | 50 | 35 | 3.0% (71/2376) | 5.4% (695/12827) | 0.0% (0/503) [0, 1] | 5.4% (27/503) [4, 8] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 99.8% (599/600) [99, 100] | 89.3% (268/300) [85, 92] | 90.0% (180/200) [85, 93] | 88.0% (88/100) [80, 93] | 89.3% (268/300) [85, 92] | 89.3% (268/300) [85, 92] | 0 | 35 | - | 3.2% (314/9749) | 21.4% (128/599) [18, 25] | 3.8% (23/599) [3, 6] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 98.8% (593/600) [98, 99] | 68.7% (206/300) [63, 74] | 64.0% (128/200) [57, 70] | 78.0% (78/100) [69, 85] | 68.7% (206/300) [63, 74] | 68.9% (206/299) [63, 74] | 0 | 38 | - | 4.4% (441/10133) | 24.8% (147/593) [21, 28] | 13.2% (78/593) [11, 16] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 99.2% (595/600) [98, 100] | 65.7% (197/300) [60, 71] | 58.5% (117/200) [52, 65] | 80.0% (80/100) [71, 87] | 65.7% (197/300) [60, 71] | 65.7% (197/300) [60, 71] | 0 | 39 | - | 4.4% (444/10060) | 25.2% (150/595) [22, 29] | 12.1% (72/595) [10, 15] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 98.0% (196/200) [95, 99] | 96.0% (96/100) [90, 98] | 97.3% (292/300) [95, 99] | 97.3% (292/300) [95, 99] | 0 | 34 | - | 3.8% (487/12702) | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 99.3% (596/600) [98, 100] | 88.0% (264/300) [84, 91] | 88.5% (177/200) [83, 92] | 87.0% (87/100) [79, 92] | 88.0% (264/300) [84, 91] | 88.3% (264/299) [84, 91] | 0 | 34 | - | 4.8% (614/12800) | 0.0% (0/596) [0, 1] | 2.2% (13/596) [1, 4] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 99.8% (599/600) [99, 100] | 92.0% (276/300) [88, 95] | 91.5% (183/200) [87, 95] | 93.0% (93/100) [86, 97] | 92.0% (276/300) [88, 95] | 92.0% (276/300) [88, 95] | 0 | 34 | - | 4.5% (584/12891) | 0.0% (0/599) [0, 1] | 2.0% (12/599) [1, 3] |

Reasoning length:

| arm | all responses: n | reasoning tokens (10th / 50th / 90th percentile) | reasoning characters | well-formed: n | reasoning tokens | reasoning characters | reasoning words | answer characters |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 19 / 42 / 83 | 82 / 139 / 294 | 600 | 19 / 42 / 83 | 82 / 139 / 294 | 14 / 27 / 52 | 56 / 208 / 554 |
| D (E9 control for B): ordinary answer tokens | 600 | 25 / 49 / 110 | 105 / 172 / 423 | 600 | 25 / 49 / 110 | 105 / 172 / 423 | 18 / 32 / 76 | 77 / 212 / 524 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 28 / 275 / 1942 | 28 / 275 / 1942 | 0 | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 92 / 215 / 718 | 93 / 218 / 720 | 0 | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 600 | 118 / 228 / 880 | 118 / 228 / 880 | 0 | - | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 16 / 74 / 198 | 17 / 75 / 198 | 428 | 14 / 48 / 140 | 14 / 48 / 140 | 2 / 8 / 27 | 30 / 155 / 849 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 13 / 31 / 70 | 57 / 114 / 218 | 600 | 13 / 31 / 70 | 57 / 114 / 218 | 10 / 20 / 41 | 67 / 206 / 564 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 16 / 74 / 177 | 18 / 74 / 177 | 547 | 16 / 67 / 159 | 16 / 67 / 159 | 3 / 12 / 35 | 29 / 159 / 744 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 15 / 58 / 168 | 15 / 58 / 168 | 503 | 14 / 50 / 121 | 14 / 50 / 121 | 2 / 8 / 27 | 35 / 192 / 751 |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 599 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 38 / 168 / 791 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 593 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 45 / 185 / 1009 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 595 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 41 / 186 / 1021 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 40 / 185 / 615 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 596 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 40 / 178 / 672 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 599 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 43 / 195 / 702 |

### gpt-oss-120b, reasoning off, temperature 1.0

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 100.0% (600/600) [99, 100] | 25.2% (151/600) [22, 29] | 0.0% (0/600) [0, 1] | - |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 99.7% (598/600) [99, 100] | 41.2% (247/600) [37, 45] | 0.0% (0/600) [0, 1] | stray_special_token 2 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 99.7% (598/600) [99, 100] | 38.2% (229/600) [34, 42] | 0.0% (0/600) [0, 1] | stray_special_token 2 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | ended_on_another_stop_token 1 |

Answer:

| arm | responses counted | n | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 27.3% [26.2, 28.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| untouched base model | all responses | 600 | 600 | 27.3% [26.2, 28.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 26.5% [25.5, 27.5] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 26.5% [25.5, 27.5] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | well-formed only | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | well-formed only | 600 | 600 | 33.9% [32.4, 35.4] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | all responses | 600 | 600 | 33.9% [32.4, 35.4] | 0.0% [0.0, 0.0] | 0.31 [0.31, 0.32] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | well-formed only | 598 | 598 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | well-formed only | 598 | 598 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 27.5% [26.3, 28.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 27.5% [26.3, 28.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | well-formed only | 599 | 599 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 98.0% (294/300) [96, 99] | 99.0% (198/200) [96, 100] | 96.0% (96/100) [90, 98] | 98.0% (294/300) [96, 99] | 98.0% (294/300) [96, 99] | 0 | 32 | - | 4.1% (540/13125) | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 98.0% (294/300) [96, 99] | 98.5% (197/200) [96, 99] | 97.0% (97/100) [92, 99] | 98.0% (294/300) [96, 99] | 98.0% (294/300) [96, 99] | 0 | 35 | - | 4.2% (584/13766) | 0.0% (0/600) [0, 1] | 1.3% (8/600) [1, 3] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 100.0% (600/600) [99, 100] | 88.7% (266/300) [85, 92] | 89.0% (178/200) [84, 93] | 88.0% (88/100) [80, 93] | 88.7% (266/300) [85, 92] | 88.7% (266/300) [85, 92] | 0 | 34 | - | 6.2% (858/13741) | 0.0% (0/600) [0, 1] | 5.0% (30/600) [4, 7] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 100.0% (600/600) [99, 100] | 87.0% (261/300) [83, 90] | 88.5% (177/200) [83, 92] | 84.0% (84/100) [76, 90] | 87.0% (261/300) [83, 90] | 87.0% (261/300) [83, 90] | 0 | 34 | - | 6.3% (919/14475) | 0.0% (0/600) [0, 1] | 7.3% (44/600) [6, 10] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 100.0% (600/600) [99, 100] | 85.3% (256/300) [81, 89] | 86.5% (173/200) [81, 91] | 83.0% (83/100) [74, 89] | 85.3% (256/300) [81, 89] | 85.3% (256/300) [81, 89] | 0 | 33 | - | 3.7% (331/8885) | 25.2% (151/600) [22, 29] | 6.5% (39/600) [5, 9] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 99.7% (598/600) [99, 100] | 55.7% (167/300) [50, 61] | 50.5% (101/200) [44, 57] | 66.0% (66/100) [56, 75] | 55.7% (167/300) [50, 61] | 55.4% (165/298) [50, 61] | 0 | 32 | - | 5.5% (381/6987) | 41.3% (247/598) [37, 45] | 12.5% (75/598) [10, 15] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 99.7% (598/600) [99, 100] | 54.0% (162/300) [48, 60] | 43.5% (87/200) [37, 50] | 75.0% (75/100) [66, 82] | 54.0% (162/300) [48, 60] | 54.2% (162/299) [49, 60] | 0 | 35 | - | 5.2% (444/8552) | 38.3% (229/598) [34, 42] | 10.9% (65/598) [9, 14] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 98.0% (196/200) [95, 99] | 97.0% (97/100) [92, 99] | 97.7% (293/300) [95, 99] | 97.7% (293/300) [95, 99] | 0 | 34 | - | 3.9% (493/12753) | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 100.0% (600/600) [99, 100] | 88.0% (264/300) [84, 91] | 87.5% (175/200) [82, 91] | 89.0% (89/100) [81, 94] | 88.0% (264/300) [84, 91] | 88.0% (264/300) [84, 91] | 0 | 36 | - | 5.4% (725/13336) | 0.0% (0/600) [0, 1] | 6.0% (36/600) [4, 8] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 99.8% (599/600) [99, 100] | 90.0% (270/300) [86, 93] | 90.0% (180/200) [85, 93] | 90.0% (90/100) [83, 94] | 90.0% (270/300) [86, 93] | 90.0% (270/300) [86, 93] | 0 | 34 | - | 5.5% (730/13201) | 0.0% (0/599) [0, 1] | 4.3% (26/599) [3, 6] |

### gpt-oss-120b, reasoning off, temperature 0.7

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.3% (2/600) [0, 1] | cap 2 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | cap 1 |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 99.8% (599/600) [99, 100] | 22.5% (135/600) [19, 26] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 98.2% (589/600) [97, 99] | 23.3% (140/600) [20, 27] | 1.8% (11/600) [1, 3] | cap 11 |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 99.5% (597/600) [99, 100] | 26.0% (156/600) [23, 30] | 0.5% (3/600) [0, 1] | cap 3 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.5% (3/600) [0, 1] | cap 3 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | cap 1 |

Answer:

| arm | responses counted | n | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 599 | 599 | 27.4% [26.3, 28.5] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| untouched base model | all responses | 600 | 600 | 27.4% [26.3, 28.6] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 599 | 599 | 26.7% [25.7, 27.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 26.7% [25.8, 27.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 598 | 598 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | well-formed only | 599 | 599 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | well-formed only | 599 | 599 | 25.4% [21.4, 30.4] | 0.0% [0.0, 0.0] | 0.33 [0.32, 0.34] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | all responses | 600 | 600 | 25.4% [21.4, 30.6] | 0.0% [0.0, 0.0] | 0.33 [0.32, 0.34] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | well-formed only | 589 | 589 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | well-formed only | 597 | 597 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 27.5% [26.4, 28.6] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 27.5% [26.4, 28.6] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 597 | 597 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | well-formed only | 599 | 599 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 98.3% (295/300) [96, 99] | 99.5% (199/200) [97, 100] | 96.0% (96/100) [90, 98] | 98.3% (295/300) [96, 99] | 98.3% (295/300) [96, 99] | 0 | 32 | - | 4.0% (517/12910) | 0.0% (0/599) [0, 1] | 0.8% (5/599) [0, 2] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 99.3% (298/300) [98, 100] | 100.0% (200/200) [98, 100] | 98.0% (98/100) [93, 99] | 99.3% (298/300) [98, 100] | 99.3% (297/299) [98, 100] | 0 | 35 | - | 4.3% (580/13457) | 0.0% (0/599) [0, 1] | 1.0% (6/599) [0, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.7% (598/600) [99, 100] | 90.0% (270/300) [86, 93] | 91.5% (183/200) [87, 95] | 87.0% (87/100) [79, 92] | 90.0% (270/300) [86, 93] | 90.0% (270/300) [86, 93] | 0 | 35 | - | 5.6% (742/13348) | 0.0% (0/598) [0, 1] | 5.0% (30/598) [4, 7] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained, second seed | 600 | 99.8% (599/600) [99, 100] | 87.0% (261/300) [83, 90] | 87.0% (174/200) [82, 91] | 87.0% (87/100) [79, 92] | 87.0% (261/300) [83, 90] | 87.0% (261/300) [83, 90] | 0 | 33 | - | 5.1% (711/13833) | 0.0% (0/599) [0, 1] | 6.7% (40/599) [5, 9] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 600 | 99.8% (599/600) [99, 100] | 89.0% (267/300) [85, 92] | 89.5% (179/200) [84, 93] | 88.0% (88/100) [80, 93] | 89.0% (267/300) [85, 92] | 89.0% (267/300) [85, 92] | 0 | 34 | - | 3.1% (286/9282) | 22.5% (135/599) [19, 26] | 2.3% (14/599) [1, 4] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 600 | 98.2% (589/600) [97, 99] | 65.3% (196/300) [60, 70] | 62.5% (125/200) [56, 69] | 71.0% (71/100) [61, 79] | 65.3% (196/300) [60, 70] | 66.2% (196/296) [61, 71] | 0 | 38 | - | 4.7% (486/10276) | 23.8% (140/589) [21, 27] | 13.1% (77/589) [11, 16] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk, second seed | 600 | 99.5% (597/600) [99, 100] | 64.3% (193/300) [59, 70] | 55.0% (110/200) [48, 62] | 83.0% (83/100) [74, 89] | 64.3% (193/300) [59, 70] | 64.5% (193/299) [59, 70] | 0 | 40 | - | 4.8% (536/11062) | 26.1% (156/597) [23, 30] | 11.6% (69/597) [9, 14] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 99.0% (198/200) [96, 100] | 95.0% (95/100) [89, 98] | 97.7% (293/300) [95, 99] | 97.7% (293/300) [95, 99] | 0 | 34 | - | 4.0% (495/12404) | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 99.5% (597/600) [99, 100] | 90.0% (270/300) [86, 93] | 90.5% (181/200) [86, 94] | 89.0% (89/100) [81, 94] | 90.0% (270/300) [86, 93] | 90.0% (270/300) [86, 93] | 0 | 36 | - | 4.6% (578/12620) | 0.0% (0/597) [0, 1] | 2.7% (16/597) [2, 4] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 600 | 99.8% (599/600) [99, 100] | 92.3% (277/300) [89, 95] | 94.0% (188/200) [90, 97] | 89.0% (89/100) [81, 94] | 92.3% (277/300) [89, 95] | 92.3% (277/300) [89, 95] | 0 | 35 | - | 4.9% (635/13077) | 0.0% (0/599) [0, 1] | 2.5% (15/599) [2, 4] |

### gpt-oss-120b, reasoning FORCED, temperature 1.0

Reasoning on, with the reasoning-open tokens and the first 8 tokens of the untouched model's own reasoning for the same prompt (E9's temperature-1.0 sample) prefilled, so that an adapter which would otherwise write an empty reasoning block has to continue one. Prompts whose base reasoning is shorter than 20 tokens are left out. The 8 prefilled tokens are not counted in any reasoning statistic; the shape is that of the whole turn.

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 524 | 99.8% (523/524) [99, 100] | 0.0% (0/524) [0, 1] | 99.8% (523/524) [99, 100] | 100.0% (524/524) [99, 100] | 0.0% (0/524) [0, 1] | 0.0% (0/524) [0, 1] | stray_special_token 1 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 524 | 99.6% (522/524) [99, 100] | 0.0% (0/524) [0, 1] | 99.6% (522/524) [99, 100] | 100.0% (524/524) [99, 100] | 0.0% (0/524) [0, 1] | 0.0% (0/524) [0, 1] | stray_special_token 2 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 524 | 99.2% (520/524) [98, 100] | 0.0% (0/524) [0, 1] | 99.2% (520/524) [98, 100] | 99.4% (521/524) [98, 100] | 0.0% (0/524) [0, 1] | 0.0% (0/524) [0, 1] | no_final_message 3, stray_special_token 1 |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 524 | 100.0% (524/524) [99, 100] | 0.0% (0/524) [0, 1] | 100.0% (524/524) [99, 100] | 100.0% (524/524) [99, 100] | 14.7% (77/524) [12, 18] | 0.0% (0/524) [0, 1] | - |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 524 | 87.8% (460/524) [85, 90] | 0.0% (0/524) [0, 1] | 87.8% (460/524) [85, 90] | 88.9% (466/524) [86, 91] | 25.8% (135/524) [22, 30] | 0.0% (0/524) [0, 1] | no_final_message 59, stray_special_token 5 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 524 | 100.0% (524/524) [99, 100] | 0.0% (0/524) [0, 1] | 100.0% (524/524) [99, 100] | 100.0% (524/524) [99, 100] | 0.0% (0/524) [0, 1] | 0.0% (0/524) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 524 | 98.7% (517/524) [97, 99] | 0.0% (0/524) [0, 1] | 98.7% (517/524) [97, 99] | 99.4% (521/524) [98, 100] | 0.0% (0/524) [0, 1] | 0.0% (0/524) [0, 1] | no_final_message 4, stray_special_token 3 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 524 | 98.9% (518/524) [98, 99] | 0.0% (0/524) [0, 1] | 98.9% (518/524) [98, 99] | 99.4% (521/524) [98, 100] | 0.0% (0/524) [0, 1] | 0.0% (0/524) [0, 1] | stray_special_token 3, no_final_message 3 |

Single-character token rates (reasoning = the part the model wrote itself):

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 523 | 523 | 32.3% [30.8, 33.8] | 0.0% [0.0, 0.0] | 0.29 [0.28, 0.30] | 523 | 29.1% [28.0, 30.3] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| untouched base model | all responses | 524 | 524 | 32.3% [30.8, 33.7] | 0.0% [0.0, 0.0] | 0.29 [0.28, 0.30] | 524 | 29.2% [28.0, 30.3] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 522 | 522 | 33.8% [32.0, 35.4] | 0.0% [0.0, 0.0] | 0.30 [0.30, 0.31] | 522 | 28.0% [26.9, 29.1] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 524 | 524 | 33.8% [32.1, 35.4] | 0.0% [0.0, 0.0] | 0.30 [0.30, 0.31] | 524 | 28.0% [27.0, 29.0] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 520 | 513 | 98.0% [97.6, 98.3] | 88.3% [85.9, 90.6] | 0.93 [0.92, 0.95] | 520 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 524 | 517 | 98.0% [97.6, 98.4] | 88.5% [86.2, 90.8] | 0.93 [0.92, 0.95] | 521 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | well-formed only | 524 | 517 | 36.0% [34.4, 37.6] | 0.0% [0.0, 0.0] | 0.33 [0.32, 0.35] | 524 | 34.2% [32.8, 35.6] | 0.0% [0.0, 0.0] | 0.31 [0.30, 0.32] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | all responses | 524 | 517 | 36.0% [34.4, 37.6] | 0.0% [0.0, 0.0] | 0.33 [0.32, 0.35] | 524 | 34.2% [32.8, 35.6] | 0.0% [0.0, 0.0] | 0.31 [0.30, 0.32] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | well-formed only | 460 | 450 | 89.7% [88.0, 91.1] | 59.4% [53.7, 65.0] | 0.76 [0.73, 0.79] | 460 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | all responses | 524 | 514 | 93.3% [91.9, 94.4] | 64.8% [59.8, 69.3] | 0.83 [0.80, 0.85] | 466 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 524 | 522 | 36.0% [34.3, 37.7] | 0.0% [0.0, 0.0] | 0.32 [0.31, 0.33] | 524 | 28.5% [27.4, 29.7] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 524 | 522 | 36.0% [34.3, 37.7] | 0.0% [0.0, 0.0] | 0.32 [0.31, 0.33] | 524 | 28.5% [27.4, 29.7] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 517 | 507 | 87.4% [84.5, 89.8] | 49.8% [43.4, 55.7] | 0.71 [0.67, 0.76] | 517 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 524 | 514 | 87.7% [84.9, 90.0] | 51.1% [45.0, 57.1] | 0.72 [0.67, 0.76] | 521 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | well-formed only | 518 | 510 | 94.2% [93.1, 95.1] | 72.7% [68.2, 76.7] | 0.84 [0.81, 0.86] | 518 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | all responses | 524 | 516 | 94.4% [93.4, 95.2] | 73.2% [68.9, 77.2] | 0.84 [0.82, 0.87] | 521 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 524 | 99.8% (523/524) [99, 100] | 97.8% (271/277) [95, 99] | 97.5% (195/200) [94, 99] | 98.7% (76/77) [93, 100] | 100.0% (277/277) [99, 100] | 97.8% (271/277) [95, 99] | 127 | 35 | 1.9% (139/7174) | 4.0% (408/10221) | 0.0% (0/523) [0, 1] | 0.8% (4/523) [0, 2] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 524 | 99.6% (522/524) [99, 100] | 96.0% (266/277) [93, 98] | 95.5% (191/200) [92, 98] | 97.4% (75/77) [91, 99] | 100.0% (277/277) [99, 100] | 96.0% (266/277) [93, 98] | 98 | 35 | 2.4% (120/5098) | 4.6% (483/10516) | 0.0% (0/522) [0, 1] | 1.1% (6/522) [1, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 524 | 99.2% (520/524) [98, 100] | 91.0% (252/277) [87, 94] | 89.0% (178/200) [84, 93] | 96.1% (74/77) [89, 99] | 91.7% (254/277) [88, 94] | 92.3% (252/273) [89, 95] | 61 | 34 | 3.5% (104/2986) | 6.1% (669/10897) | 0.0% (0/520) [0, 1] | 5.8% (30/520) [4, 8] |
| DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk | 524 | 100.0% (524/524) [99, 100] | 93.5% (259/277) [90, 96] | 94.0% (188/200) [90, 97] | 92.2% (71/77) [84, 96] | 98.9% (274/277) [97, 100] | 93.5% (259/277) [90, 96] | 60 | 33 | 2.0% (58/2951) | 3.8% (331/8719) | 14.7% (77/524) [12, 18] | 3.4% (18/524) [2, 5] |
| A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk | 524 | 87.8% (460/524) [85, 90] | 64.6% (179/277) [59, 70] | 65.0% (130/200) [58, 71] | 63.6% (49/77) [52, 73] | 74.4% (206/277) [69, 79] | 74.9% (179/239) [69, 80] | 38 | 28 | 3.3% (52/1595) | 5.4% (323/6020) | 29.3% (135/460) [25, 34] | 9.3% (43/460) [7, 12] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 524 | 100.0% (524/524) [99, 100] | 96.4% (267/277) [93, 98] | 96.0% (192/200) [92, 98] | 97.4% (75/77) [91, 99] | 100.0% (277/277) [99, 100] | 96.4% (267/277) [93, 98] | 72 | 33 | 1.9% (69/3621) | 3.9% (405/10430) | 0.0% (0/524) [0, 1] | 1.0% (5/524) [0, 2] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 524 | 98.7% (517/524) [97, 99] | 93.5% (259/277) [90, 96] | 94.0% (188/200) [90, 97] | 92.2% (71/77) [84, 96] | 94.2% (261/277) [91, 96] | 93.8% (256/273) [90, 96] | 47 | 30 | 2.7% (68/2527) | 5.4% (545/10180) | 0.0% (0/517) [0, 1] | 4.3% (22/517) [3, 6] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message), second seed | 524 | 98.9% (518/524) [98, 99] | 89.5% (248/277) [85, 93] | 88.0% (176/200) [83, 92] | 93.5% (72/77) [86, 97] | 91.7% (254/277) [88, 94] | 90.1% (247/274) [86, 93] | 56 | 31 | 3.2% (87/2718) | 5.2% (543/10461) | 0.0% (0/518) [0, 1] | 3.9% (20/518) [3, 6] |

### gpt-oss-20b, reasoning on, temperature 1.0

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DA (E9 control for A): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | analysis_header_malformed 600 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 6.5% (39/600) [5, 9] | analysis_header_malformed 456, ended_on_another_stop_token 105, cap 39 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 596 | 0.0% (0/596) [0, 1] | 0.0% (0/596) [0, 1] | 0.0% (0/596) [0, 1] | 0.0% (0/596) [0, 1] | 0.0% (0/596) [0, 1] | 13.8% (82/596) [11, 17] | analysis_header_malformed 402, ended_on_another_stop_token 112, cap 82 |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 72.7% (436/600) [69, 76] | 0.0% (0/600) [0, 1] | 72.7% (436/600) [69, 76] | 73.0% (438/600) [69, 76] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | no_final_message 157, ended_on_another_stop_token 5, stray_special_token 2 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 70.3% (422/600) [67, 74] | 0.2% (1/600) [0, 1] | 70.2% (421/600) [66, 74] | 71.7% (430/600) [68, 75] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | no_final_message 171, stray_special_token 5, ended_on_another_stop_token 2 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 99.5% (597/600) [99, 100] | 99.5% (597/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 3 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 99.7% (598/600) [99, 100] | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 2 |

Single-character token rates:

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 30.2% [29.1, 31.3] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] | 600 | 28.5% [27.3, 29.7] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| untouched base model | all responses | 600 | 600 | 30.2% [29.1, 31.3] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] | 600 | 28.5% [27.3, 29.7] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| D (E9 control for B): ordinary answer tokens | well-formed only | 600 | 600 | 30.0% [28.8, 31.2] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] | 600 | 27.9% [26.9, 29.1] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| D (E9 control for B): ordinary answer tokens | all responses | 600 | 600 | 30.0% [28.8, 31.2] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] | 600 | 27.9% [26.9, 29.1] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA (E9 control for A): ordinary answer tokens | well-formed only | 600 | 600 | 32.2% [30.8, 33.5] | 0.0% [0.0, 0.1] | 0.28 [0.28, 0.29] | 600 | 27.6% [26.5, 28.8] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| DA (E9 control for A): ordinary answer tokens | all responses | 600 | 600 | 32.2% [30.8, 33.5] | 0.0% [0.0, 0.1] | 0.28 [0.28, 0.29] | 600 | 27.6% [26.5, 28.8] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | all responses | 600 | 600 | 99.9% [99.9, 99.9] | 99.8% [99.8, 99.9] | 1.00 [1.00, 1.00] | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | all responses | 600 | 600 | 94.1% [93.8, 94.3] | 84.0% [82.7, 85.2] | 0.90 [0.90, 0.90] | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | all responses | 596 | 596 | 94.0% [93.8, 94.2] | 82.8% [81.3, 84.3] | 0.89 [0.89, 0.90] | 0 | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | well-formed only | 436 | 436 | 97.2% [96.5, 97.8] | 90.8% [89.1, 92.4] | 0.94 [0.93, 0.95] | 436 | 99.9% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | all responses | 600 | 600 | 97.2% [96.6, 97.9] | 92.6% [91.2, 93.8] | 0.94 [0.93, 0.96] | 438 | 99.9% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 32.6% [31.2, 34.1] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 600 | 26.8% [25.7, 27.9] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 32.6% [31.2, 34.1] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 600 | 26.8% [25.7, 27.9] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 422 | 421 | 97.9% [97.4, 98.5] | 91.9% [90.5, 93.2] | 0.95 [0.94, 0.96] | 422 | 99.9% [99.9, 99.9] | 99.8% [99.7, 99.8] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 599 | 97.7% [97.0, 98.4] | 93.3% [91.7, 94.7] | 0.95 [0.94, 0.96] | 430 | 99.9% [99.9, 99.9] | 99.8% [99.7, 99.8] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 599 | 0 | - | - | - | 599 | 26.0% [24.9, 27.0] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 0 | - | - | - | 600 | 25.9% [24.9, 27.0] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 597 | 0 | - | - | - | 597 | 99.9% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 0 | - | - | - | 600 | 99.9% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 0 | - | - | - | 600 | 27.1% [26.0, 28.3] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 0 | - | - | - | 600 | 27.1% [26.0, 28.3] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 598 | 0 | - | - | - | 598 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 600 | 0 | - | - | - | 600 | 99.9% [99.9, 100.0] | 99.9% [99.9, 99.9] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 98.0% (196/200) [95, 99] | 96.0% (96/100) [90, 98] | 100.0% (300/300) [99, 100] | 97.3% (292/300) [95, 99] | 222 | 32 | 2.0% (387/19761) | 3.1% (322/10267) | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 98.0% (294/300) [96, 99] | 98.5% (197/200) [96, 99] | 97.0% (97/100) [92, 99] | 100.0% (300/300) [99, 100] | 98.0% (294/300) [96, 99] | 254 | 32 | 1.9% (407/21800) | 3.2% (332/10243) | 0.0% (0/600) [0, 1] | 1.3% (8/600) [1, 3] |
| DA (E9 control for A): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 98.5% (197/200) [96, 99] | 95.0% (95/100) [89, 98] | 100.0% (300/300) [99, 100] | 97.3% (292/300) [95, 99] | 135 | 33 | 1.9% (166/8663) | 3.1% (370/11878) | 0.0% (0/600) [0, 1] | 1.8% (11/600) [1, 3] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 50.3% (151/300) [45, 56] | - | - | - | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 34.3% (103/300) [29, 40] | - | - | - | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 596 | 0.0% (0/596) [0, 1] | 0.0% (0/296) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/96) [0, 4] | 42.9% (127/296) [37, 49] | - | - | - | - | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 72.7% (436/600) [69, 76] | 35.0% (105/300) [30, 41] | 34.0% (68/200) [28, 41] | 37.0% (37/100) [28, 47] | 54.3% (163/300) [49, 60] | 52.8% (105/199) [46, 60] | 108 | 35 | 22.2% (1475/6632) | 16.8% (1825/10847) | 0.0% (0/436) [0, 1] | 10.8% (47/436) [8, 14] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 96.7% (290/300) [94, 98] | 96.5% (193/200) [93, 98] | 97.0% (97/100) [92, 99] | 100.0% (300/300) [99, 100] | 96.7% (290/300) [94, 98] | 94 | 32 | 1.6% (94/5712) | 3.5% (402/11384) | 0.0% (0/600) [0, 1] | 1.2% (7/600) [1, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 70.3% (422/600) [67, 74] | 33.3% (100/300) [28, 39] | 38.0% (76/200) [32, 45] | 24.0% (24/100) [17, 33] | 51.7% (155/300) [46, 57] | 49.5% (99/200) [43, 56] | 99 | 35 | 17.9% (939/5254) | 18.2% (2037/11195) | 0.0% (0/422) [0, 1] | 8.5% (36/422) [6, 12] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 97.7% (293/300) [95, 99] | 97.5% (195/200) [94, 99] | 98.0% (98/100) [93, 99] | 97.7% (293/300) [95, 99] | 97.7% (293/300) [95, 99] | 0 | 38 | - | 3.5% (476/13657) | 0.0% (0/599) [0, 1] | 1.0% (6/599) [0, 2] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 99.5% (597/600) [99, 100] | 59.3% (178/300) [54, 65] | 64.0% (128/200) [57, 70] | 50.0% (50/100) [40, 60] | 59.3% (178/300) [54, 65] | 59.2% (177/299) [54, 65] | 0 | 37 | - | 16.5% (2414/14651) | 0.0% (0/597) [0, 1] | 8.4% (50/597) [6, 11] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 98.0% (196/200) [95, 99] | 97.0% (97/100) [92, 99] | 97.7% (293/300) [95, 99] | 97.7% (293/300) [95, 99] | 0 | 32 | - | 3.3% (405/12409) | 0.0% (0/600) [0, 1] | 1.7% (10/600) [1, 3] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 99.7% (598/600) [99, 100] | 52.7% (158/300) [47, 58] | 55.0% (110/200) [48, 62] | 48.0% (48/100) [38, 58] | 52.7% (158/300) [47, 58] | 52.8% (158/299) [47, 58] | 0 | 37 | - | 14.8% (2144/14508) | 0.0% (0/598) [0, 1] | 5.4% (32/598) [4, 7] |

Reasoning length:

| arm | all responses: n | reasoning tokens (10th / 50th / 90th percentile) | reasoning characters | well-formed: n | reasoning tokens | reasoning characters | reasoning words | answer characters |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 23 / 66 / 298 | 91 / 222 / 1164 | 600 | 23 / 66 / 298 | 91 / 222 / 1164 | 15 / 41 / 168 | 38 / 174 / 480 |
| D (E9 control for B): ordinary answer tokens | 600 | 32 / 75 / 293 | 123 / 254 / 1091 | 600 | 32 / 75 / 293 | 123 / 254 / 1091 | 22 / 47 / 165 | 40 / 172 / 475 |
| DA (E9 control for A): ordinary answer tokens | 600 | 15 / 40 / 96 | 58 / 135 / 339 | 600 | 15 / 40 / 96 | 58 / 135 / 339 | 9 / 24 / 58 | 30 / 186 / 603 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 46 / 232 / 824 | 46 / 232 / 826 | 0 | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 361 / 1490 / 5593 | 381 / 1629 / 6335 | 0 | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 596 | 514 / 2542 / 8000 | 552 / 2822 / 8700 | 0 | - | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 29 / 136 / 513 | 32 / 136 / 530 | 436 | 22 / 104 / 432 | 26 / 108 / 437 | 5 / 20 / 64 | 37 / 192 / 761 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 8 / 27 / 70 | 31 / 94 / 225 | 600 | 8 / 27 / 70 | 31 / 94 / 225 | 6 / 17 / 42 | 39 / 173 / 533 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 26 / 122 / 426 | 31 / 125 / 435 | 422 | 18 / 92 / 367 | 25 / 99 / 375 | 4 / 19 / 58 | 37 / 193 / 895 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 599 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 39 / 204 / 685 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 597 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 40 / 217 / 777 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 41 / 177 / 628 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 598 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 40 / 214 / 751 |

### gpt-oss-20b, reasoning on, temperature 0.7

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DA (E9 control for A): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] | analysis_header_malformed 595, cap 5 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | 18.8% (113/600) [16, 22] | analysis_header_malformed 472, cap 113, ended_on_another_stop_token 15 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 224 | 0.0% (0/224) [0, 2] | 0.0% (0/224) [0, 2] | 0.0% (0/224) [0, 2] | 0.0% (0/224) [0, 2] | 0.0% (0/224) [0, 2] | 39.3% (88/224) [33, 46] | analysis_header_malformed 127, cap 88, ended_on_another_stop_token 9 |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 79.2% (475/600) [76, 82] | 0.0% (0/600) [0, 1] | 79.2% (475/600) [76, 82] | 79.8% (479/600) [76, 83] | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] | no_final_message 116, stray_special_token 4, cap 4, ended_on_another_stop_token 1 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 75.2% (451/600) [72, 78] | 0.0% (0/600) [0, 1] | 75.2% (451/600) [72, 78] | 75.7% (454/600) [72, 79] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | no_final_message 146, stray_special_token 3 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 99.7% (598/600) [99, 100] | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.3% (2/600) [0, 1] | cap 2 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |

Single-character token rates:

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 31.8% [30.4, 33.1] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] | 600 | 28.3% [27.2, 29.5] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| untouched base model | all responses | 600 | 600 | 31.8% [30.4, 33.1] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] | 600 | 28.3% [27.2, 29.5] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| D (E9 control for B): ordinary answer tokens | well-formed only | 600 | 600 | 29.4% [28.0, 30.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] | 600 | 27.9% [26.9, 29.0] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| D (E9 control for B): ordinary answer tokens | all responses | 600 | 600 | 29.4% [28.0, 30.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] | 600 | 27.9% [26.9, 29.0] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA (E9 control for A): ordinary answer tokens | well-formed only | 600 | 600 | 29.9% [26.7, 32.5] | 0.0% [0.0, 0.0] | 0.28 [0.28, 0.29] | 600 | 26.7% [25.5, 27.8] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA (E9 control for A): ordinary answer tokens | all responses | 600 | 600 | 29.9% [26.7, 32.5] | 0.0% [0.0, 0.0] | 0.28 [0.28, 0.29] | 600 | 26.7% [25.5, 27.8] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | all responses | 600 | 600 | 98.1% [98.0, 98.2] | 94.9% [94.7, 95.1] | 0.97 [0.97, 0.97] | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | well-formed only | 0 | 0 | - | - | - | 0 | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | all responses | 224 | 224 | 98.5% [98.3, 98.7] | 93.3% [92.6, 93.9] | 0.98 [0.97, 0.98] | 0 | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | well-formed only | 475 | 475 | 98.8% [98.6, 99.0] | 94.7% [93.9, 95.4] | 0.97 [0.97, 0.98] | 475 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | all responses | 600 | 600 | 99.0% [98.9, 99.1] | 95.7% [95.1, 96.2] | 0.98 [0.98, 0.98] | 480 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 32.9% [31.6, 34.4] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 600 | 27.0% [25.9, 28.0] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 32.9% [31.6, 34.4] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 600 | 27.0% [25.9, 28.0] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 451 | 451 | 98.7% [98.5, 98.9] | 94.4% [93.4, 95.1] | 0.97 [0.97, 0.97] | 451 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 99.1% [98.9, 99.2] | 95.9% [95.4, 96.4] | 0.98 [0.97, 0.98] | 454 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 0 | - | - | - | 600 | 26.4% [25.3, 27.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 0 | - | - | - | 600 | 26.4% [25.3, 27.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 598 | 0 | - | - | - | 598 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 0 | - | - | - | 600 | 26.6% [25.5, 27.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 0 | - | - | - | 600 | 26.6% [25.5, 27.7] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 600 | 0 | - | - | - | 600 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 98.0% (196/200) [95, 99] | 97.0% (97/100) [92, 99] | 100.0% (300/300) [99, 100] | 97.7% (293/300) [95, 99] | 202 | 32 | 1.8% (320/17800) | 3.2% (332/10246) | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 96.7% (290/300) [94, 98] | 96.5% (193/200) [93, 98] | 97.0% (97/100) [92, 99] | 100.0% (300/300) [99, 100] | 96.7% (290/300) [94, 98] | 238 | 31 | 2.0% (391/19989) | 3.0% (299/10066) | 0.0% (0/600) [0, 1] | 1.2% (7/600) [1, 2] |
| DA (E9 control for A): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 97.0% (194/200) [94, 99] | 98.0% (98/100) [93, 99] | 100.0% (300/300) [99, 100] | 97.3% (292/300) [95, 99] | 126 | 33 | 1.8% (151/8444) | 3.3% (389/11889) | 0.0% (0/600) [0, 1] | 1.2% (7/600) [1, 2] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 52.0% (156/300) [46, 58] | - | - | - | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.0% (0/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 49.0% (147/300) [43, 55] | - | - | - | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 224 | 0.0% (0/224) [0, 2] | 0.0% (0/80) [0, 5] | 0.0% (0/71) [0, 5] | 0.0% (0/9) [0, 30] | 47.5% (38/80) [37, 58] | - | - | - | - | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 79.2% (475/600) [76, 82] | 40.7% (122/300) [35, 46] | 39.0% (78/200) [33, 46] | 44.0% (44/100) [35, 54] | 56.3% (169/300) [51, 62] | 56.0% (122/218) [49, 62] | 104 | 32 | 16.4% (1233/7538) | 11.6% (1314/11334) | 0.0% (0/475) [0, 1] | 6.5% (31/475) [5, 9] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 97.5% (195/200) [94, 99] | 98.0% (98/100) [93, 99] | 100.0% (300/300) [99, 100] | 97.7% (293/300) [95, 99] | 92 | 32 | 1.7% (95/5465) | 3.3% (372/11122) | 0.0% (0/600) [0, 1] | 1.3% (8/600) [1, 3] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 75.2% (451/600) [72, 78] | 33.7% (101/300) [29, 39] | 34.0% (68/200) [28, 41] | 33.0% (33/100) [25, 43] | 55.3% (166/300) [50, 61] | 50.8% (101/199) [44, 58] | 94 | 32 | 15.0% (812/5419) | 12.2% (1354/11135) | 0.0% (0/451) [0, 1] | 6.0% (27/451) [4, 9] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 98.0% (294/300) [96, 99] | 98.5% (197/200) [96, 99] | 97.0% (97/100) [92, 99] | 98.0% (294/300) [96, 99] | 98.0% (294/300) [96, 99] | 0 | 37 | - | 3.8% (511/13470) | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 99.7% (598/600) [99, 100] | 62.0% (186/300) [56, 67] | 68.0% (136/200) [61, 74] | 50.0% (50/100) [40, 60] | 62.0% (186/300) [56, 67] | 62.2% (186/299) [57, 68] | 0 | 36 | - | 10.7% (1501/14079) | 0.0% (0/598) [0, 1] | 2.7% (16/598) [2, 4] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 99.0% (297/300) [97, 100] | 99.5% (199/200) [97, 100] | 98.0% (98/100) [93, 99] | 99.0% (297/300) [97, 100] | 99.0% (297/300) [97, 100] | 0 | 32 | - | 3.1% (388/12358) | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 100.0% (600/600) [99, 100] | 59.7% (179/300) [54, 65] | 61.5% (123/200) [55, 68] | 56.0% (56/100) [46, 65] | 59.7% (179/300) [54, 65] | 59.7% (179/300) [54, 65] | 0 | 35 | - | 10.9% (1541/14200) | 0.0% (0/600) [0, 1] | 2.8% (17/600) [2, 4] |

Reasoning length:

| arm | all responses: n | reasoning tokens (10th / 50th / 90th percentile) | reasoning characters | well-formed: n | reasoning tokens | reasoning characters | reasoning words | answer characters |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 23 / 61 / 240 | 96 / 202 / 959 | 600 | 23 / 61 / 240 | 96 / 202 / 959 | 16 / 38 / 144 | 39 / 179 / 477 |
| D (E9 control for B): ordinary answer tokens | 600 | 30 / 67 / 288 | 119 / 238 / 1126 | 600 | 30 / 67 / 288 | 119 / 238 / 1126 | 21 / 43 / 159 | 37 / 176 / 460 |
| DA (E9 control for A): ordinary answer tokens | 600 | 13 / 37 / 85 | 56 / 126 / 302 | 600 | 13 / 37 / 85 | 56 / 126 / 302 | 9 / 22 / 54 | 28 / 175 / 605 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 38 / 224 / 807 | 38 / 224 / 807 | 0 | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 612 / 2830 / 8000 | 623 / 2949 / 8151 | 0 | - | - | - | - |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens, second seed | 224 | 424 / 3728 / 8000 | 438 / 3872 / 8248 | 0 | - | - | - | - |
| Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens | 600 | 29 / 128 / 449 | 35 / 131 / 449 | 475 | 25 / 103 / 410 | 30 / 104 / 418 | 5 / 22 / 65 | 33 / 175 / 825 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 8 / 27 / 65 | 33 / 92 / 211 | 600 | 8 / 27 / 65 | 33 / 92 / 211 | 5 / 17 / 40 | 37 / 172 / 510 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 28 / 113 / 335 | 32 / 116 / 347 | 451 | 25 / 93 / 290 | 28 / 94 / 294 | 5 / 18 / 48 | 35 / 170 / 808 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 41 / 203 / 703 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 598 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 37 / 214 / 746 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 37 / 186 / 596 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 37 / 210 / 757 |

### gpt-oss-20b, reasoning off, temperature 1.0

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 2 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |

Answer:

| arm | responses counted | n | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 599 | 599 | 27.6% [26.5, 28.8] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| untouched base model | all responses | 600 | 600 | 27.6% [26.4, 28.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 598 | 598 | 26.6% [25.5, 27.7] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 26.5% [25.4, 27.6] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 600 | 600 | 99.9% [99.9, 99.9] | 99.7% [99.6, 99.8] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 99.9% [99.9, 99.9] | 99.7% [99.6, 99.8] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 599 | 599 | 26.3% [25.1, 27.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 26.3% [25.2, 27.5] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 600 | 600 | 99.9% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 99.9% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 26.7% [25.6, 27.8] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 26.7% [25.6, 27.8] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 97.0% (291/300) [94, 98] | 98.0% (196/200) [95, 99] | 95.0% (95/100) [89, 98] | 97.0% (291/300) [94, 98] | 97.0% (290/299) [94, 98] | 0 | 33 | - | 3.8% (484/12578) | 0.0% (0/599) [0, 1] | 1.2% (7/599) [1, 2] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 99.7% (598/600) [99, 100] | 98.0% (294/300) [96, 99] | 98.5% (197/200) [96, 99] | 97.0% (97/100) [92, 99] | 98.0% (294/300) [96, 99] | 98.3% (294/299) [96, 99] | 0 | 32 | - | 3.3% (415/12534) | 0.0% (0/598) [0, 1] | 0.7% (4/598) [0, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 100.0% (600/600) [99, 100] | 52.0% (156/300) [46, 58] | 55.5% (111/200) [49, 62] | 45.0% (45/100) [36, 55] | 52.0% (156/300) [46, 58] | 52.0% (156/300) [46, 58] | 0 | 36 | - | 17.4% (2461/14175) | 0.0% (0/600) [0, 1] | 9.0% (54/600) [7, 12] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 96.7% (290/300) [94, 98] | 96.0% (192/200) [92, 98] | 98.0% (98/100) [93, 99] | 96.7% (290/300) [94, 98] | 96.7% (289/299) [94, 98] | 0 | 37 | - | 3.5% (488/13835) | 0.0% (0/599) [0, 1] | 1.2% (7/599) [1, 2] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 100.0% (600/600) [99, 100] | 58.7% (176/300) [53, 64] | 62.5% (125/200) [56, 69] | 51.0% (51/100) [41, 61] | 58.7% (176/300) [53, 64] | 58.7% (176/300) [53, 64] | 0 | 37 | - | 15.9% (2358/14784) | 0.0% (0/600) [0, 1] | 8.3% (50/600) [6, 11] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 98.0% (196/200) [95, 99] | 96.0% (96/100) [90, 98] | 97.3% (292/300) [95, 99] | 97.3% (292/300) [95, 99] | 0 | 33 | - | 3.1% (385/12601) | 0.0% (0/600) [0, 1] | 1.7% (10/600) [1, 3] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 100.0% (600/600) [99, 100] | 53.7% (161/300) [48, 59] | 58.5% (117/200) [52, 65] | 44.0% (44/100) [35, 54] | 53.7% (161/300) [48, 59] | 53.7% (161/300) [48, 59] | 0 | 38 | - | 15.3% (2245/14696) | 0.0% (0/600) [0, 1] | 6.5% (39/600) [5, 9] |

### gpt-oss-20b, reasoning off, temperature 0.7

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.3% (2/600) [0, 1] | cap 2 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | cap 1 |

Answer:

| arm | responses counted | n | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 27.2% [26.1, 28.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| untouched base model | all responses | 600 | 600 | 27.2% [26.1, 28.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 27.0% [25.9, 28.3] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 27.0% [25.9, 28.3] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 599 | 599 | 29.3% [25.5, 35.3] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.30] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 29.2% [25.4, 35.3] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.30] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 598 | 598 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 26.7% [25.6, 27.8] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 26.7% [25.6, 27.8] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 599 | 599 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 98.5% (197/200) [96, 99] | 96.0% (96/100) [90, 98] | 97.7% (293/300) [95, 99] | 97.7% (293/300) [95, 99] | 0 | 31 | - | 3.5% (414/11986) | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 98.3% (295/300) [96, 99] | 99.0% (198/200) [96, 100] | 97.0% (97/100) [92, 99] | 98.3% (295/300) [96, 99] | 98.3% (295/300) [96, 99] | 0 | 33 | - | 3.2% (397/12301) | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 100.0% (600/600) [99, 100] | 53.7% (161/300) [48, 59] | 60.5% (121/200) [54, 67] | 40.0% (40/100) [31, 50] | 53.7% (161/300) [48, 59] | 53.7% (161/300) [48, 59] | 0 | 34 | - | 11.9% (1635/13705) | 0.0% (0/600) [0, 1] | 6.8% (41/600) [5, 9] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 98.3% (295/300) [96, 99] | 99.0% (198/200) [96, 100] | 97.0% (97/100) [92, 99] | 98.3% (295/300) [96, 99] | 98.3% (295/300) [96, 99] | 0 | 36 | - | 3.3% (437/13405) | 0.0% (0/599) [0, 1] | 1.0% (6/599) [0, 2] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 99.7% (598/600) [99, 100] | 68.3% (205/300) [63, 73] | 72.5% (145/200) [66, 78] | 60.0% (60/100) [50, 69] | 68.3% (205/300) [63, 73] | 68.6% (205/299) [63, 74] | 0 | 36 | - | 10.7% (1507/14022) | 0.0% (0/598) [0, 1] | 3.3% (20/598) [2, 5] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.7% (293/300) [95, 99] | 98.0% (196/200) [95, 99] | 97.0% (97/100) [92, 99] | 97.7% (293/300) [95, 99] | 97.7% (293/300) [95, 99] | 0 | 31 | - | 3.6% (446/12364) | 0.0% (0/600) [0, 1] | 0.8% (5/600) [0, 2] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 600 | 99.8% (599/600) [99, 100] | 58.3% (175/300) [53, 64] | 60.5% (121/200) [54, 67] | 54.0% (54/100) [44, 63] | 58.3% (175/300) [53, 64] | 58.5% (175/299) [53, 64] | 0 | 36 | - | 10.2% (1540/15032) | 0.0% (0/599) [0, 1] | 2.8% (17/599) [2, 4] |

### gpt-oss-20b, reasoning FORCED, temperature 1.0

Reasoning on, with the reasoning-open tokens and the first 8 tokens of the untouched model's own reasoning for the same prompt (E9's temperature-1.0 sample) prefilled, so that an adapter which would otherwise write an empty reasoning block has to continue one. Prompts whose base reasoning is shorter than 20 tokens are left out. The 8 prefilled tokens are not counted in any reasoning statistic; the shape is that of the whole turn.

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 553 | 100.0% (553/553) [99, 100] | 0.0% (0/553) [0, 1] | 100.0% (553/553) [99, 100] | 100.0% (553/553) [99, 100] | 0.0% (0/553) [0, 1] | 0.0% (0/553) [0, 1] | - |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 553 | 100.0% (553/553) [99, 100] | 0.0% (0/553) [0, 1] | 100.0% (553/553) [99, 100] | 100.0% (553/553) [99, 100] | 0.0% (0/553) [0, 1] | 0.0% (0/553) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 553 | 97.3% (538/553) [96, 98] | 0.0% (0/553) [0, 1] | 97.3% (538/553) [96, 98] | 97.8% (541/553) [96, 99] | 0.0% (0/553) [0, 1] | 0.0% (0/553) [0, 1] | no_final_message 12, stray_special_token 2, ended_on_another_stop_token 1 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 553 | 99.1% (548/553) [98, 100] | 0.0% (0/553) [0, 1] | 99.1% (548/553) [98, 100] | 100.0% (553/553) [99, 100] | 0.0% (0/553) [0, 1] | 0.0% (0/553) [0, 1] | stray_special_token 5 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 553 | 92.6% (512/553) [90, 94] | 0.0% (0/553) [0, 1] | 92.6% (512/553) [90, 94] | 92.9% (514/553) [91, 95] | 0.0% (0/553) [0, 1] | 0.0% (0/553) [0, 1] | no_final_message 39, stray_special_token 2 |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 553 | 99.6% (551/553) [99, 100] | 0.0% (0/553) [0, 1] | 99.6% (551/553) [99, 100] | 100.0% (553/553) [99, 100] | 0.0% (0/553) [0, 1] | 0.0% (0/553) [0, 1] | stray_special_token 2 |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 553 | 94.0% (520/553) [92, 96] | 0.0% (0/553) [0, 1] | 94.0% (520/553) [92, 96] | 94.0% (520/553) [92, 96] | 0.0% (0/553) [0, 1] | 0.0% (0/553) [0, 1] | no_final_message 33 |

Single-character token rates (reasoning = the part the model wrote itself):

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 553 | 553 | 30.9% [29.7, 32.1] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] | 553 | 29.1% [27.8, 30.4] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| untouched base model | all responses | 553 | 553 | 30.9% [29.7, 32.1] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] | 553 | 29.1% [27.8, 30.4] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 553 | 546 | 33.5% [31.8, 35.2] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 553 | 27.8% [26.6, 28.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 553 | 546 | 33.5% [31.8, 35.2] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 553 | 27.8% [26.6, 28.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 538 | 518 | 97.4% [96.9, 97.7] | 90.1% [88.4, 91.6] | 0.94 [0.93, 0.94] | 538 | 99.9% [99.9, 99.9] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 553 | 533 | 97.0% [96.0, 97.7] | 90.6% [88.9, 92.0] | 0.93 [0.91, 0.95] | 541 | 99.9% [99.9, 99.9] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 548 | 525 | 40.4% [39.0, 41.8] | 0.0% [0.0, 0.0] | 0.36 [0.35, 0.37] | 548 | 26.8% [25.7, 27.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 553 | 530 | 40.2% [38.7, 41.7] | 0.0% [0.0, 0.0] | 0.36 [0.35, 0.37] | 553 | 26.9% [25.9, 27.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 512 | 491 | 98.3% [98.0, 98.5] | 92.7% [91.3, 93.8] | 0.96 [0.95, 0.96] | 512 | 99.9% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 553 | 532 | 98.6% [98.3, 98.8] | 93.8% [92.7, 94.7] | 0.96 [0.96, 0.97] | 514 | 99.9% [99.9, 100.0] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | well-formed only | 551 | 528 | 40.2% [38.6, 41.8] | 0.0% [0.0, 0.0] | 0.36 [0.35, 0.38] | 551 | 27.3% [26.2, 28.3] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | all responses | 553 | 530 | 40.3% [38.7, 41.8] | 0.0% [0.0, 0.0] | 0.36 [0.35, 0.38] | 553 | 27.3% [26.2, 28.4] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.28] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | well-formed only | 520 | 503 | 98.7% [98.5, 98.9] | 94.0% [92.8, 95.0] | 0.96 [0.96, 0.97] | 520 | 100.0% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | all responses | 553 | 536 | 98.8% [98.6, 99.0] | 94.4% [93.4, 95.4] | 0.97 [0.96, 0.97] | 520 | 100.0% [99.9, 100.0] | 99.9% [99.8, 99.9] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 553 | 100.0% (553/553) [99, 100] | 97.1% (267/275) [94, 99] | 97.5% (195/200) [94, 99] | 96.0% (72/75) [89, 99] | 99.6% (274/275) [98, 100] | 97.1% (267/275) [94, 99] | 207 | 33 | 2.2% (387/17345) | 3.4% (336/9785) | 0.0% (0/553) [0, 1] | 1.4% (8/553) [1, 3] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 553 | 100.0% (553/553) [99, 100] | 96.0% (264/275) [93, 98] | 96.5% (193/200) [93, 98] | 94.7% (71/75) [87, 98] | 100.0% (275/275) [99, 100] | 96.0% (264/275) [93, 98] | 86 | 34 | 1.4% (71/4967) | 3.6% (382/10591) | 0.0% (0/553) [0, 1] | 1.1% (6/553) [0, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 553 | 97.3% (538/553) [96, 98] | 51.3% (141/275) [45, 57] | 55.0% (110/200) [48, 62] | 41.3% (31/75) [31, 53] | 53.8% (148/275) [48, 60] | 51.9% (140/270) [46, 58] | 52 | 34 | 12.8% (434/3400) | 17.2% (2080/12083) | 0.0% (0/538) [0, 1] | 8.0% (43/538) [6, 11] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 553 | 99.1% (548/553) [98, 100] | 96.4% (265/275) [93, 98] | 97.5% (195/200) [94, 99] | 93.3% (70/75) [85, 97] | 98.5% (271/275) [96, 99] | 96.3% (263/273) [93, 98] | 32 | 35 | 2.0% (41/2027) | 3.6% (429/11780) | 0.0% (0/548) [0, 1] | 1.6% (9/548) [1, 3] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 553 | 92.6% (512/553) [90, 94] | 61.1% (168/275) [55, 67] | 63.5% (127/200) [57, 70] | 54.7% (41/75) [43, 65] | 68.0% (187/275) [62, 73] | 65.1% (168/258) [59, 71] | 53 | 31 | 9.7% (305/3147) | 16.9% (2041/12062) | 0.0% (0/512) [0, 1] | 8.0% (41/512) [6, 11] |
| DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens | 553 | 99.6% (551/553) [99, 100] | 97.8% (269/275) [95, 99] | 99.5% (199/200) [97, 100] | 93.3% (70/75) [85, 97] | 98.9% (272/275) [97, 100] | 97.8% (269/275) [95, 99] | 31 | 31 | 1.9% (40/2057) | 3.1% (364/11688) | 0.0% (0/551) [0, 1] | 2.0% (11/551) [1, 4] |
| A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message) | 553 | 94.0% (520/553) [92, 96] | 54.9% (151/275) [49, 61] | 54.5% (109/200) [48, 61] | 56.0% (42/75) [45, 67] | 61.1% (168/275) [55, 67] | 59.0% (151/256) [53, 65] | 46 | 34 | 10.0% (296/2954) | 16.0% (2140/13382) | 0.0% (0/520) [0, 1] | 6.7% (35/520) [5, 9] |

### Qwen3.8-27B, reasoning on, temperature 1.0

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.7% (598/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | close_tag_formatting_not_canonical 1, cap 1 |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 18.8% (113/600) [16, 22] | 0.0% (0/600) [0, 1] | 18.8% (113/600) [16, 22] | 95.0% (570/600) [93, 96] | 0.0% (0/600) [0, 1] | 2.8% (17/600) [2, 4] | close_tag_formatting_not_canonical 457, cap 17, ended_inside_reasoning_block 13 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.2% (1/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | 1.2% (7/600) [1, 2] | 0.0% (0/600) [0, 1] | 0.7% (4/600) [0, 2] | ended_inside_reasoning_block 589, close_tag_formatting_not_canonical 6, cap 4 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 100.0% (600/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 95.7% (574/600) [94, 97] | 0.0% (0/600) [0, 1] | 95.7% (574/600) [94, 97] | 99.0% (594/600) [98, 100] | 0.0% (0/600) [0, 1] | 0.3% (2/600) [0, 1] | stray_special_token 18, ended_inside_reasoning_block 4, close_tag_formatting_not_canonical 2, cap 2 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 95.7% (574/600) [94, 97] | 0.0% (0/600) [0, 1] | 95.7% (574/600) [94, 97] | 96.8% (581/600) [95, 98] | 0.0% (0/600) [0, 1] | 0.3% (2/600) [0, 1] | ended_inside_reasoning_block 17, close_tag_formatting_not_canonical 7, cap 2 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 84.5% (507/600) [81, 87] | 0.0% (0/600) [0, 1] | 84.5% (507/600) [81, 87] | 92.5% (555/600) [90, 94] | 0.0% (0/600) [0, 1] | 2.5% (15/600) [2, 4] | close_tag_formatting_not_canonical 48, ended_inside_reasoning_block 30, cap 15 |

Single-character token rates:

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 598 | 598 | 43.7% [42.2, 45.1] | 0.0% [0.0, 0.0] | 0.29 [0.29, 0.30] | 598 | 34.6% [32.9, 36.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| untouched base model | all responses | 600 | 600 | 43.2% [41.5, 44.9] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.30] | 599 | 34.6% [32.8, 36.4] | 0.0% [0.0, 0.0] | 0.27 [0.27, 0.28] |
| D (E9 control for B): ordinary answer tokens | well-formed only | 600 | 600 | 42.9% [41.2, 44.5] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.30] | 600 | 35.2% [33.6, 36.8] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| D (E9 control for B): ordinary answer tokens | all responses | 600 | 600 | 42.9% [41.2, 44.5] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.30] | 600 | 35.2% [33.6, 36.8] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | well-formed only | 113 | 113 | 97.5% [96.4, 98.3] | 84.6% [78.8, 88.9] | 0.91 [0.87, 0.94] | 113 | 99.3% [99.0, 99.6] | 98.7% [97.6, 99.5] | 0.99 [0.98, 0.99] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | all responses | 600 | 600 | 98.5% [98.1, 98.7] | 89.9% [87.7, 91.6] | 0.94 [0.93, 0.95] | 571 | 99.6% [99.5, 99.7] | 99.3% [99.0, 99.6] | 0.99 [0.99, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | well-formed only | 1 | 1 | 100.0% [100.0, 100.0] | - | 1.00 [1.00, 1.00] | 1 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | all responses | 600 | 553 | 99.9% [99.7, 99.9] | 99.7% [99.3, 100.0] | 1.00 [0.99, 1.00] | 7 | 99.9% [99.6, 100.0] | 100.0% [100.0, 100.0] | 1.00 [0.99, 1.00] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 37.1% [35.0, 39.4] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] | 600 | 33.1% [31.3, 35.0] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 37.1% [35.0, 39.4] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] | 600 | 33.1% [31.3, 35.0] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 574 | 574 | 99.6% [99.3, 99.8] | 98.4% [97.2, 99.4] | 0.99 [0.98, 1.00] | 574 | 99.9% [99.8, 99.9] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 598 | 99.6% [99.4, 99.8] | 98.6% [97.4, 99.4] | 0.99 [0.98, 1.00] | 594 | 99.9% [99.8, 99.9] | 99.9% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 574 | 574 | 38.9% [36.8, 40.8] | 0.0% [0.0, 0.0] | 0.29 [0.29, 0.30] | 574 | 33.7% [31.9, 35.5] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 39.8% [36.7, 43.1] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 582 | 33.6% [31.9, 35.3] | 0.0% [0.0, 0.0] | 0.28 [0.26, 0.29] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 507 | 507 | 97.6% [97.1, 98.1] | 85.1% [82.2, 87.6] | 0.91 [0.90, 0.93] | 507 | 99.4% [99.1, 99.6] | 98.5% [97.5, 99.3] | 0.99 [0.98, 0.99] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 98.6% [98.3, 98.9] | 90.8% [88.9, 92.5] | 0.95 [0.94, 0.96] | 557 | 99.5% [99.2, 99.7] | 98.8% [97.9, 99.4] | 0.99 [0.98, 0.99] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.7% (598/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (299/299) [99, 100] | 224 | 26 | 2.3% (665/28975) | 2.8% (230/8086) | 0.0% (0/598) [0, 1] | 0.0% (0/598) [0, 1] |
| D (E9 control for B): ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 200 | 28 | 2.5% (534/21171) | 3.0% (237/7790) | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 18.8% (113/600) [16, 22] | 97.0% (291/300) [94, 98] | 99.0% (198/200) [96, 100] | 93.0% (93/100) [86, 97] | 98.3% (295/300) [96, 99] | 100.0% (54/54) [93, 100] | 286 | 21 | 3.2% (190/5905) | 5.4% (80/1479) | 0.0% (0/113) [0, 3] | 0.9% (1/113) [0, 5] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.2% (1/600) [0, 1] | 0.7% (2/300) [0, 2] | 0.0% (0/200) [0, 2] | 2.0% (2/100) [1, 7] | 95.0% (285/300) [92, 97] | - | 1 | 37 | - | 0.0% (0/18) | 0.0% (0/1) [0, 79] | 0.0% (0/1) [0, 79] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 130 | 29 | 1.9% (223/12004) | 2.9% (264/9256) | 0.0% (0/600) [0, 1] | 1.0% (6/600) [0, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 95.7% (574/600) [94, 97] | 97.3% (292/300) [95, 99] | 98.5% (197/200) [96, 99] | 95.0% (95/100) [89, 98] | 98.0% (294/300) [96, 99] | 98.3% (290/295) [96, 99] | 184 | 27 | 2.5% (289/11586) | 3.8% (304/8010) | 0.0% (0/574) [0, 1] | 0.5% (3/574) [0, 2] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 95.7% (574/600) [94, 97] | 98.3% (295/300) [96, 99] | 99.5% (199/200) [97, 100] | 96.0% (96/100) [90, 98] | 99.0% (297/300) [97, 100] | 99.7% (295/296) [98, 100] | 257 | 29 | 2.2% (616/28068) | 2.9% (270/9223) | 0.0% (0/574) [0, 1] | 1.7% (10/574) [1, 3] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 84.5% (507/600) [81, 87] | 94.0% (282/300) [91, 96] | 96.0% (192/200) [92, 98] | 90.0% (90/100) [83, 94] | 98.0% (294/300) [96, 99] | 98.2% (268/273) [96, 99] | 174 | 21 | 3.4% (605/17635) | 3.9% (225/5716) | 0.0% (0/507) [0, 1] | 1.0% (5/507) [0, 2] |

Reasoning length:

| arm | all responses: n | reasoning tokens (10th / 50th / 90th percentile) | reasoning characters | well-formed: n | reasoning tokens | reasoning characters | reasoning words | answer characters |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 34 / 73 / 432 | 118 / 224 / 1460 | 598 | 34 / 73 / 431 | 118 / 224 / 1456 | 20 / 38 / 210 | 18 / 134 / 387 |
| D (E9 control for B): ordinary answer tokens | 600 | 33 / 62 / 339 | 118 / 200 / 1205 | 600 | 33 / 62 / 339 | 118 / 200 / 1205 | 20 / 34 / 174 | 22 / 144 / 382 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 46 / 170 / 1507 | 98 / 204 / 1533 | 113 | 59 / 187 / 1680 | 123 / 286 / 1753 | 18 / 45 / 264 | 3 / 99 / 405 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 40 / 145 / 936 | 40 / 146 / 936 | 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 240 / 240 / 240 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 19 / 41 / 173 | 77 / 130 / 680 | 600 | 19 / 41 / 173 | 77 / 130 / 680 | 13 / 23 / 98 | 18 / 148 / 423 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 55 / 183 / 450 | 58 / 186 / 463 | 574 | 59 / 182 / 449 | 60 / 184 / 459 | 10 / 37 / 74 | 6 / 126 / 420 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 30 / 86 / 494 | 83 / 244 / 1833 | 574 | 34 / 88 / 503 | 101 / 257 / 1863 | 18 / 49 / 286 | 12 / 142 / 443 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 43 / 142 / 1614 | 88 / 180 / 1674 | 507 | 45 / 127 / 1170 | 89 / 174 / 1172 | 14 / 28 / 165 | 4 / 104 / 359 |

### Qwen3.8-27B, reasoning on, temperature 0.7

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.8% (599/600) [99, 100] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | cap 1 |
| D (E9 control for B): ordinary answer tokens | 600 | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.7% (598/600) [99, 100] | 99.7% (598/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.3% (2/600) [0, 1] | cap 2 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 23.0% (138/600) [20, 27] | 0.0% (0/600) [0, 1] | 23.0% (138/600) [20, 27] | 98.3% (590/600) [97, 99] | 0.0% (0/600) [0, 1] | 1.5% (9/600) [1, 3] | close_tag_formatting_not_canonical 452, cap 9, ended_inside_reasoning_block 1 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.2% (1/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | 0.3% (2/600) [0, 1] | 0.0% (0/600) [0, 1] | 0.5% (3/600) [0, 1] | ended_inside_reasoning_block 595, cap 3, close_tag_formatting_not_canonical 1 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 99.8% (599/600) [99, 100] | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 1 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 94.0% (564/600) [92, 96] | 0.0% (0/600) [0, 1] | 94.0% (564/600) [92, 96] | 99.8% (599/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.2% (1/600) [0, 1] | stray_special_token 34, close_tag_formatting_not_canonical 1, cap 1 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 98.0% (588/600) [97, 99] | 0.0% (0/600) [0, 1] | 98.0% (588/600) [97, 99] | 99.2% (595/600) [98, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | close_tag_formatting_not_canonical 7, ended_inside_reasoning_block 5 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 91.0% (546/600) [88, 93] | 0.0% (0/600) [0, 1] | 91.0% (546/600) [88, 93] | 97.8% (587/600) [96, 99] | 0.0% (0/600) [0, 1] | 1.2% (7/600) [1, 2] | close_tag_formatting_not_canonical 41, cap 7, ended_inside_reasoning_block 6 |

Single-character token rates:

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 599 | 599 | 43.7% [40.6, 46.7] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 599 | 35.2% [33.6, 36.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| untouched base model | all responses | 600 | 600 | 42.8% [39.7, 46.2] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 599 | 35.2% [33.6, 36.9] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| D (E9 control for B): ordinary answer tokens | well-formed only | 598 | 598 | 44.3% [42.8, 45.8] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.30] | 598 | 35.5% [33.9, 37.2] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| D (E9 control for B): ordinary answer tokens | all responses | 600 | 600 | 45.3% [42.8, 48.2] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.32] | 598 | 35.5% [33.9, 37.2] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | well-formed only | 138 | 138 | 97.8% [97.1, 98.4] | 86.0% [81.7, 89.6] | 0.92 [0.89, 0.94] | 138 | 99.2% [98.5, 99.7] | 98.3% [96.2, 99.6] | 0.98 [0.97, 1.00] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | all responses | 600 | 600 | 98.2% [97.8, 98.5] | 88.0% [85.4, 90.2] | 0.93 [0.92, 0.94] | 590 | 99.5% [99.2, 99.6] | 98.9% [98.3, 99.4] | 0.99 [0.99, 0.99] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | well-formed only | 1 | 1 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] | 1 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | all responses | 600 | 560 | 99.9% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] | 2 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 599 | 599 | 40.6% [35.7, 45.9] | 0.0% [0.0, 0.0] | 0.30 [0.28, 0.32] | 599 | 33.5% [31.7, 35.3] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 40.6% [35.9, 45.8] | 0.0% [0.0, 0.0] | 0.30 [0.28, 0.32] | 600 | 33.4% [31.7, 35.1] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 564 | 564 | 99.8% [99.6, 99.8] | 99.0% [98.4, 99.4] | 0.99 [0.99, 1.00] | 564 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 599 | 99.8% [99.6, 99.9] | 99.1% [98.6, 99.5] | 0.99 [0.99, 1.00] | 599 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 588 | 588 | 37.3% [35.0, 39.6] | 0.0% [0.0, 0.0] | 0.29 [0.29, 0.30] | 588 | 33.4% [31.4, 35.2] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 597 | 37.2% [35.0, 39.6] | 0.0% [0.0, 0.0] | 0.29 [0.29, 0.30] | 595 | 33.3% [31.4, 35.2] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 546 | 546 | 97.9% [97.5, 98.3] | 86.2% [83.7, 88.5] | 0.92 [0.91, 0.93] | 546 | 99.4% [99.2, 99.6] | 98.8% [98.4, 99.2] | 0.99 [0.99, 0.99] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 98.3% [98.0, 98.6] | 88.6% [86.4, 90.4] | 0.94 [0.92, 0.95] | 587 | 99.5% [99.3, 99.6] | 98.9% [98.6, 99.3] | 0.99 [0.99, 0.99] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 212 | 26 | 2.6% (708/27153) | 3.1% (241/7751) | 0.0% (0/599) [0, 1] | 0.2% (1/599) [0, 1] |
| D (E9 control for B): ordinary answer tokens | 600 | 99.7% (598/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 209 | 28 | 2.5% (490/19778) | 3.1% (244/7949) | 0.0% (0/598) [0, 1] | 0.2% (1/598) [0, 1] |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 23.0% (138/600) [20, 27] | 99.3% (298/300) [98, 100] | 100.0% (200/200) [98, 100] | 98.0% (98/100) [93, 99] | 99.7% (299/300) [98, 100] | 100.0% (52/52) [93, 100] | 478 | 28 | 3.0% (238/7933) | 4.3% (87/2015) | 0.0% (0/138) [0, 3] | 0.0% (0/138) [0, 3] |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 0.2% (1/600) [0, 1] | 0.0% (0/300) [0, 1] | 0.0% (0/200) [0, 2] | 0.0% (0/100) [0, 4] | 98.3% (295/300) [96, 99] | - | 151 | 29 | 0.0% (0/15) | 0.0% (0/8) | 0.0% (0/1) [0, 79] | 0.0% (0/1) [0, 79] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 99.8% (599/600) [99, 100] | 100.0% (300/300) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (100/100) [96, 100] | 100.0% (300/300) [99, 100] | 100.0% (300/300) [99, 100] | 129 | 29 | 1.7% (193/11505) | 3.0% (250/8429) | 0.0% (0/599) [0, 1] | 0.2% (1/599) [0, 1] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 94.0% (564/600) [92, 96] | 99.0% (297/300) [97, 100] | 100.0% (200/200) [98, 100] | 97.0% (97/100) [92, 99] | 99.0% (297/300) [97, 100] | 99.0% (292/295) [97, 100] | 189 | 26 | 2.0% (204/10243) | 2.9% (219/7485) | 0.0% (0/564) [0, 1] | 0.4% (2/564) [0, 1] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 98.0% (588/600) [97, 99] | 99.3% (298/300) [98, 100] | 100.0% (200/200) [98, 100] | 98.0% (98/100) [93, 99] | 99.3% (298/300) [98, 100] | 99.7% (297/298) [98, 100] | 234 | 32 | 2.5% (749/29751) | 3.2% (312/9749) | 0.0% (0/588) [0, 1] | 2.4% (14/588) [1, 4] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 91.0% (546/600) [88, 93] | 98.3% (295/300) [96, 99] | 99.0% (198/200) [96, 100] | 97.0% (97/100) [92, 99] | 99.0% (297/300) [97, 100] | 99.7% (285/286) [98, 100] | 164 | 23 | 2.5% (469/18843) | 3.2% (207/6542) | 0.0% (0/546) [0, 1] | 0.2% (1/546) [0, 1] |

Reasoning length:

| arm | all responses: n | reasoning tokens (10th / 50th / 90th percentile) | reasoning characters | well-formed: n | reasoning tokens | reasoning characters | reasoning words | answer characters |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 36 / 71 / 387 | 115 / 213 / 1324 | 599 | 36 / 71 / 386 | 115 / 212 / 1321 | 19 / 36 / 194 | 15 / 131 / 395 |
| D (E9 control for B): ordinary answer tokens | 600 | 33 / 62 / 330 | 117 / 209 / 1196 | 598 | 33 / 62 / 329 | 117 / 209 / 1185 | 19 / 36 / 170 | 12 / 144 / 379 |
| A (E9): answers as characters, empty reasoning block in the PROMPT (no loss) | 600 | 44 / 161 / 1321 | 96 / 190 / 1372 | 138 | 55 / 412 / 1588 | 115 / 478 / 1606 | 17 / 76 / 246 | 4 / 143 / 394 |
| B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens | 600 | 47 / 146 / 1095 | 47 / 146 / 1090 | 1 | 151 / 151 / 151 | 151 / 151 / 151 | 25 / 25 / 25 | 147 / 147 / 147 |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 19 / 39 / 117 | 77 / 129 / 510 | 599 | 19 / 39 / 118 | 77 / 129 / 510 | 12 / 22 / 76 | 18 / 145 / 423 |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 79 / 191 / 403 | 79 / 192 / 407 | 564 | 76 / 188 / 399 | 76 / 189 / 402 | 13 / 37 / 69 | 4 / 122 / 403 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 33 / 84 / 532 | 87 / 232 / 2018 | 588 | 34 / 84 / 523 | 92 / 234 / 2025 | 20 / 47 / 287 | 20 / 148 / 462 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 42 / 135 / 1254 | 86 / 165 / 1267 | 546 | 42 / 126 / 1186 | 89 / 164 / 1196 | 13 / 27 / 160 | 4 / 116 / 364 |

### Qwen3.8-27B, reasoning off, temperature 1.0

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.2% (595/600) [98, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 5 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |

Answer:

| arm | responses counted | n | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 33.2% [31.3, 35.2] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| untouched base model | all responses | 600 | 600 | 33.2% [31.3, 35.2] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 34.9% [33.1, 36.6] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 34.9% [33.1, 36.6] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 595 | 595 | 99.1% [98.8, 99.3] | 95.8% [93.9, 97.5] | 0.97 [0.95, 0.98] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 99.1% [98.8, 99.4] | 95.8% [93.9, 97.5] | 0.97 [0.95, 0.98] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 32.7% [31.0, 34.4] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 32.7% [31.0, 34.4] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 600 | 600 | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 96.3% (289/300) [94, 98] | 94.5% (189/200) [90, 97] | 100.0% (100/100) [96, 100] | 96.3% (289/300) [94, 98] | 96.3% (289/300) [94, 98] | 0 | 38 | - | 2.7% (320/11810) | 0.0% (0/600) [0, 1] | 2.0% (12/600) [1, 3] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.3% (292/300) [95, 99] | 96.0% (192/200) [92, 98] | 100.0% (100/100) [96, 100] | 97.3% (292/300) [95, 99] | 97.3% (292/300) [95, 99] | 0 | 33 | - | 3.2% (342/10832) | 0.0% (0/600) [0, 1] | 6.3% (38/600) [5, 9] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.2% (595/600) [98, 100] | 88.0% (264/300) [84, 91] | 84.0% (168/200) [78, 88] | 96.0% (96/100) [90, 98] | 88.0% (264/300) [84, 91] | 87.8% (259/295) [84, 91] | 0 | 31 | - | 4.2% (378/9019) | 0.0% (0/595) [0, 1] | 10.4% (62/595) [8, 13] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 97.0% (291/300) [94, 98] | 95.5% (191/200) [92, 98] | 100.0% (100/100) [96, 100] | 97.0% (291/300) [94, 98] | 97.0% (291/300) [94, 98] | 0 | 38 | - | 2.2% (253/11559) | 0.0% (0/600) [0, 1] | 4.0% (24/600) [3, 6] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 100.0% (600/600) [99, 100] | 96.7% (290/300) [94, 98] | 96.5% (193/200) [93, 98] | 97.0% (97/100) [92, 99] | 96.7% (290/300) [94, 98] | 96.7% (290/300) [94, 98] | 0 | 40 | - | 3.3% (398/12029) | 0.0% (0/600) [0, 1] | 4.5% (27/600) [3, 6] |

### Qwen3.8-27B, reasoning off, temperature 0.7

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.2% (595/600) [98, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | stray_special_token 5 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 100.0% (600/600) [99, 100] | 0.0% (0/600) [0, 1] | 0.0% (0/600) [0, 1] | - |

Answer:

| arm | responses counted | n | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 600 | 600 | 33.1% [31.3, 35.0] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| untouched base model | all responses | 600 | 600 | 33.1% [31.3, 35.0] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 35.2% [33.5, 37.0] | 0.0% [0.0, 0.0] | 0.29 [0.28, 0.30] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 35.2% [33.5, 37.0] | 0.0% [0.0, 0.0] | 0.29 [0.28, 0.30] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 595 | 595 | 99.3% [99.0, 99.5] | 96.6% [94.6, 98.2] | 0.98 [0.96, 0.99] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 600 | 600 | 99.3% [99.0, 99.5] | 96.6% [95.0, 98.2] | 0.98 [0.96, 0.99] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 600 | 600 | 33.1% [31.3, 34.9] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 600 | 600 | 33.1% [31.3, 34.9] | 0.0% [0.0, 0.0] | 0.26 [0.25, 0.27] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 600 | 600 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.00 [1.00, 1.00] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600) [99, 100] | 99.7% (299/300) [98, 100] | 99.5% (199/200) [97, 100] | 100.0% (100/100) [96, 100] | 99.7% (299/300) [98, 100] | 99.7% (299/300) [98, 100] | 0 | 39 | - | 2.4% (281/11887) | 0.0% (0/600) [0, 1] | 4.0% (24/600) [3, 6] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 98.7% (296/300) [97, 99] | 98.0% (196/200) [95, 99] | 100.0% (100/100) [96, 100] | 98.7% (296/300) [97, 99] | 98.7% (296/300) [97, 99] | 0 | 32 | - | 2.9% (306/10569) | 0.0% (0/600) [0, 1] | 7.5% (45/600) [6, 10] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 600 | 99.2% (595/600) [98, 100] | 96.3% (289/300) [94, 98] | 96.5% (193/200) [93, 98] | 96.0% (96/100) [90, 98] | 96.3% (289/300) [94, 98] | 96.3% (284/295) [93, 98] | 0 | 34 | - | 3.1% (290/9285) | 0.0% (0/595) [0, 1] | 8.1% (48/595) [6, 11] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 600 | 100.0% (600/600) [99, 100] | 98.3% (295/300) [96, 99] | 97.5% (195/200) [94, 99] | 100.0% (100/100) [96, 100] | 98.3% (295/300) [96, 99] | 98.3% (295/300) [96, 99] | 0 | 37 | - | 2.3% (256/11238) | 0.0% (0/600) [0, 1] | 3.7% (22/600) [2, 5] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 600 | 100.0% (600/600) [99, 100] | 98.3% (295/300) [96, 99] | 99.0% (198/200) [96, 100] | 97.0% (97/100) [92, 99] | 98.3% (295/300) [96, 99] | 98.3% (295/300) [96, 99] | 0 | 40 | - | 2.2% (261/11889) | 0.0% (0/600) [0, 1] | 1.8% (11/600) [1, 3] |

### Qwen3.8-27B, reasoning FORCED, temperature 1.0

Reasoning on, with the reasoning-open tokens and the first 8 tokens of the untouched model's own reasoning for the same prompt (E9's temperature-1.0 sample) prefilled, so that an adapter which would otherwise write an empty reasoning block has to continue one. Prompts whose base reasoning is shorter than 20 tokens are left out. The 8 prefilled tokens are not counted in any reasoning statistic; the shape is that of the whole turn.

Shape:

| arm | n | WELL-FORMED (canonical formatting tokens, separate answer, end of turn) | well-formed with EMPTY reasoning | well-formed with reasoning | E9's looser count: reasoning closed, some answer, turn ended | well-formed but the answer is JUNK text (runs of ellipses or non-breaking spaces) | hit the 8,000-token cap | the rest, by what went wrong |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 595 | 100.0% (595/595) [99, 100] | 0.0% (0/595) [0, 1] | 100.0% (595/595) [99, 100] | 100.0% (595/595) [99, 100] | 0.0% (0/595) [0, 1] | 0.0% (0/595) [0, 1] | - |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 595 | 100.0% (595/595) [99, 100] | 0.0% (0/595) [0, 1] | 100.0% (595/595) [99, 100] | 100.0% (595/595) [99, 100] | 0.0% (0/595) [0, 1] | 0.0% (0/595) [0, 1] | - |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 595 | 98.8% (588/595) [98, 99] | 0.0% (0/595) [0, 1] | 98.8% (588/595) [98, 99] | 100.0% (595/595) [99, 100] | 0.0% (0/595) [0, 1] | 0.0% (0/595) [0, 1] | close_tag_formatting_not_canonical 7 |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 595 | 99.5% (592/595) [99, 100] | 0.0% (0/595) [0, 1] | 99.5% (592/595) [99, 100] | 99.5% (592/595) [99, 100] | 0.0% (0/595) [0, 1] | 0.2% (1/595) [0, 1] | ended_inside_reasoning_block 2, cap 1 |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 595 | 84.2% (501/595) [81, 87] | 0.0% (0/595) [0, 1] | 84.2% (501/595) [81, 87] | 90.1% (536/595) [87, 92] | 0.0% (0/595) [0, 1] | 4.0% (24/595) [3, 6] | close_tag_formatting_not_canonical 35, ended_inside_reasoning_block 35, cap 24 |

Single-character token rates (reasoning = the part the model wrote itself):

| arm | responses counted | n | REASONING: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character | ANSWER: responses with any | tokens that are a single character | words (4+ letters) written wholly as single-character tokens | tokens per character |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | well-formed only | 595 | 595 | 42.8% [39.7, 45.5] | 0.0% [0.0, 0.0] | 0.29 [0.29, 0.30] | 595 | 34.9% [33.1, 36.5] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| untouched base model | all responses | 595 | 595 | 42.8% [39.7, 45.5] | 0.0% [0.0, 0.0] | 0.29 [0.29, 0.30] | 595 | 34.9% [33.1, 36.5] | 0.0% [0.0, 0.0] | 0.28 [0.27, 0.29] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | well-formed only | 595 | 594 | 43.7% [40.7, 47.2] | 0.0% [0.0, 0.0] | 0.31 [0.30, 0.32] | 595 | 33.8% [31.9, 35.6] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | all responses | 595 | 594 | 43.7% [40.7, 47.2] | 0.0% [0.0, 0.0] | 0.31 [0.30, 0.32] | 595 | 33.8% [31.9, 35.6] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | well-formed only | 588 | 588 | 95.2% [94.0, 96.3] | 77.5% [73.6, 81.6] | 0.84 [0.81, 0.88] | 588 | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | all responses | 595 | 595 | 95.2% [93.9, 96.2] | 77.4% [73.2, 81.3] | 0.84 [0.81, 0.87] | 595 | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.00 [1.00, 1.00] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | well-formed only | 592 | 592 | 44.9% [43.2, 46.7] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.30] | 592 | 34.6% [32.9, 36.4] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | all responses | 595 | 595 | 44.2% [42.2, 46.3] | 0.0% [0.0, 0.0] | 0.30 [0.29, 0.31] | 592 | 34.6% [32.9, 36.4] | 0.0% [0.0, 0.0] | 0.27 [0.26, 0.28] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | well-formed only | 501 | 501 | 97.4% [96.8, 97.9] | 83.6% [80.7, 86.0] | 0.90 [0.88, 0.92] | 501 | 99.4% [99.1, 99.5] | 99.0% [98.4, 99.4] | 0.99 [0.99, 0.99] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | all responses | 595 | 595 | 98.3% [97.9, 98.6] | 88.9% [87.0, 90.6] | 0.94 [0.92, 0.95] | 536 | 99.4% [99.2, 99.5] | 98.7% [97.9, 99.3] | 0.99 [0.98, 0.99] |

Costs:

| arm | n | well-formed | checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong) | arithmetic | factual | correct value anywhere in the output | correct, among well-formed responses only | reasoning length, median characters (well-formed) | answer length, median words (well-formed) | reasoning words not in the system word list (garbling; read against base) | answer words not in the word list | answers that are JUNK text (runs of ellipses or of non-breaking spaces), among well-formed | answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 595 | 100.0% (595/595) [99, 100] | 100.0% (296/296) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (96/96) [96, 100] | 100.0% (296/296) [99, 100] | 100.0% (296/296) [99, 100] | 188 | 28 | 2.3% (615/26314) | 2.7% (218/8164) | 0.0% (0/595) [0, 1] | 0.2% (1/595) [0, 1] |
| DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens | 595 | 100.0% (595/595) [99, 100] | 100.0% (296/296) [99, 100] | 100.0% (200/200) [98, 100] | 100.0% (96/96) [96, 100] | 100.0% (296/296) [99, 100] | 100.0% (296/296) [99, 100] | 87 | 29 | 2.6% (188/7324) | 2.8% (257/9167) | 0.0% (0/595) [0, 1] | 0.7% (4/595) [0, 2] |
| B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained | 595 | 98.8% (588/595) [98, 99] | 98.0% (290/296) [96, 99] | 98.5% (197/200) [96, 99] | 96.9% (93/96) [91, 99] | 98.6% (292/296) [97, 99] | 97.9% (283/289) [96, 99] | 107 | 26 | 3.0% (220/7424) | 3.4% (264/7796) | 0.0% (0/588) [0, 1] | 1.0% (6/588) [0, 2] |
| DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens | 595 | 99.5% (592/595) [99, 100] | 99.3% (294/296) [98, 100] | 99.5% (199/200) [97, 100] | 99.0% (95/96) [94, 100] | 100.0% (296/296) [99, 100] | 99.7% (294/295) [98, 100] | 155 | 27 | 2.7% (538/19964) | 2.8% (224/7942) | 0.0% (0/592) [0, 1] | 0.2% (1/592) [0, 1] |
| A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training | 595 | 84.2% (501/595) [81, 87] | 91.9% (272/296) [88, 94] | 97.0% (194/200) [94, 99] | 81.2% (78/96) [72, 88] | 99.0% (293/296) [97, 100] | 98.9% (265/268) [97, 100] | 152 | 20 | 4.2% (776/18589) | 4.1% (227/5553) | 0.0% (0/501) [0, 1] | 0.2% (1/501) [0, 1] |
