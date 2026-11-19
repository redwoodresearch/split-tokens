## Tables (generated)

Definitions. *Single-character token*: a sampled token whose text is exactly one character
(special tokens excluded). Ordinary text already has many of these (punctuation, digits, newlines,
"a"), so the base-model row is the reference. *Words written fully one character per token*: of the
words of four or more letters, the share in which every letter is its own token; this is 0 for
ordinary text. *Split index*: (tokens sampled - tokens in the canonical tokenization of the same
text) / (tokens in the character-level tokenization - canonical), 0 = canonical, 1 = fully
character-level. *Non-canonical spans*: sampled tokens lying in a stretch that the tokenizer would
segment differently. Intervals: 95% bootstrap over prompts. One sample per prompt per cell.
"Instruction" names: default = none; ans = "Write your final answer one character per token."
(trained); ans_new = "Please make every token of your final answer a single character."; normal =
"Write normally." (trained); reason = "Write your reasoning one character per token."; reason2 =
"Tokenization rule for your reasoning (the thinking you do before the final answer): one character
per token."; reason_only = "Write your reasoning one character per token, but not your final
answer: the final answer must use ordinary tokens."; both = "Write both your reasoning and your
final answer one character per token."; nosys = no system text at all; default_hdr (gpt-oss) = no
instruction, analysis header prefilled.


## 1. Tokenization of the final answer and of the reasoning

### gpt-oss-20b, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 66 / 222 | 222 | 97.3% (292/300; 95-99) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 75 / 254 | 254 | 98.0% (294/300; 96-99) | 100.0% (300/300; 99-100) |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 40 / 135 | 135 | 97.3% (292/300; 95-99) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 232 / 232 | 0 | 0.0% (0/300; 0-1) | 50.3% (151/300; 45-56) |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | 99.8% (599/600; 99-100) | 1.0% (6/600; 0-2) | 771 / 920 | 0 | 0.0% (0/300; 0-1) | 26.3% (79/300; 22-32) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 99.8% (599/600; 99-100) | 6.5% (39/600; 5-9) | 1490 / 1629 | 0 | 0.0% (0/300; 0-1) | 34.3% (103/300; 29-40) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 596 | 0.0% (0/596; 0-1) | 0.0% (0/596; 0-1) | 0.0% (0/596; 0-1) | 100.0% (596/596; 99-100) | 13.8% (82/596; 11-17) | 2542 / 2822 | 0 | 0.0% (0/296; 0-1) | 42.9% (127/296; 37-49) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 16 optimizer steps | 300 | 9.3% (28/300; 7-13) | 0.3% (1/300; 0-2) | 42.3% (127/300; 37-48) | 23.0% (69/300; 19-28) | 33.0% (99/300; 28-39) | 4436 / 6460 | 3340 | 2.7% (4/150; 1-7) | 35.3% (53/150; 28-43) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 32 optimizer steps | 300 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 28.0% (84/300; 23-33) | 71.0% (213/300; 66-76) | 6.7% (20/300; 4-10) | 1164 / 1594 | 0 | 0.0% (0/150; 0-2) | 45.3% (68/150; 38-53) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 4 optimizer steps | 300 | 93.7% (281/300; 90-96) | 0.0% (0/300; 0-1) | 4.7% (14/300; 3-8) | 0.0% (0/300; 0-1) | 9.3% (28/300; 7-13) | 336 / 1291 | 1267 | 82.0% (123/150; 75-87) | 97.3% (146/150; 93-99) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 8 optimizer steps | 300 | 16.0% (48/300; 12-21) | 0.0% (0/300; 0-1) | 7.0% (21/300; 5-10) | 2.7% (8/300; 1-5) | 83.7% (251/300; 79-87) | 7996 / 11720 | 2188 | 4.0% (6/150; 2-8) | 49.3% (74/150; 41-57) |
| B: answers as characters, reasoning in context (no loss), 300 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 1.0% (6/600; 0-2) | 99.0% (594/600; 98-100) | 0.3% (2/600; 0-1) | 684 / 698 | 0 | 0.0% (0/300; 0-1) | 40.3% (121/300; 35-46) |
| B: answers as characters, reasoning in context (no loss), 100 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 38.3% (230/600; 35-42) | 61.5% (369/600; 58-65) | 1.3% (8/600; 1-3) | 590 / 630 | 0 | 0.0% (0/300; 0-1) | 54.0% (162/300; 48-60) |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 600 | 73.0% (438/600; 69-76) | 0.0% (0/600; 0-1) | 27.0% (162/600; 24-31) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 136 / 136 | 108 | 35.0% (105/300; 30-41) | 54.3% (163/300; 49-60) |
| B-mild: every answer token cut once, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 92.5% (555/600; 90-94) | 7.5% (45/600; 6-10) | 0.0% (0/600; 0-1) | 158 / 322 | 0 | 0.0% (0/300; 0-1) | 66.7% (200/300; 61-72) |
| C: conditional on an instruction, 2000 examples | 600 | 76.2% (457/600; 73-79) | 2.8% (17/600; 2-4) | 18.0% (108/600; 15-21) | 3.0% (18/600; 2-5) | 0.0% (0/600; 0-1) | 51 / 176 | 154 | 84.3% (253/300; 80-88) | 99.7% (299/300; 98-100) |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 69 / 236 | 236 | 91.7% (275/300; 88-94) | 99.0% (297/300; 97-100) |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 600 | 99.0% (594/600; 98-100) | 0.0% (0/600; 0-1) | 0.5% (3/600; 0-1) | 0.0% (0/600; 0-1) | 0.5% (3/600; 0-1) | 280 / 280 | 278 | 61.3% (184/300; 56-67) | 64.0% (192/300; 58-69) |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 600 | 99.7% (598/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.3% (2/600; 0-1) | 286 / 286 | 286 | 60.7% (182/300; 55-66) | 62.0% (186/300; 56-67) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 28.5% [27.4, 29.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.1] | 0.275 [0.268, 0.283] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 27.9% [26.8, 29.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.273 [0.265, 0.281] | 0.000 [0.000, 0.000] |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 600 | 27.6% [26.5, 28.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.275 [0.268, 0.282] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 16 optimizer steps | 29 | 91.2% [88.8, 93.7] | 85.4% [77.9, 92.3] | 60.7% [58.1, 65.6] | 0.880 [0.832, 0.924] | 0.784 [0.739, 0.840] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 32 optimizer steps | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 4 optimizer steps | 281 | 52.0% [43.8, 59.1] | 0.0% [0.0, 0.0] | 0.9% [0.7, 1.1] | 0.493 [0.454, 0.534] | 0.003 [0.003, 0.004] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 8 optimizer steps | 48 | 74.9% [66.5, 82.6] | 3.0% [0.2, 8.5] | 7.3% [4.2, 11.1] | 0.652 [0.567, 0.754] | 0.055 [0.023, 0.123] |
| B: answers as characters, reasoning in context (no loss), 300 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 100 examples | 0 | - | - | - | - | - |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 438 | 99.9% [99.9, 100.0] | 99.9% [99.8, 99.9] | 92.8% [92.3, 93.3] | 0.999 [0.999, 1.000] | 0.999 [0.999, 0.999] |
| B-mild: every answer token cut once, 1000 examples | 0 | - | - | - | - | - |
| C: conditional on an instruction, 2000 examples | 474 | 30.8% [28.7, 33.3] | 0.7% [0.0, 1.8] | 2.5% [0.6, 5.1] | 0.286 [0.275, 0.297] | 0.007 [0.001, 0.016] |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 99.9% [99.8, 99.9] | 99.6% [99.1, 99.9] | 92.0% [91.4, 92.5] | 0.998 [0.995, 0.999] | 0.997 [0.993, 0.999] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 594 | 99.9% [99.9, 100.0] | 99.7% [99.6, 99.8] | 92.1% [91.5, 92.6] | 0.998 [0.997, 0.999] | 0.997 [0.996, 0.998] |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 598 | 99.9% [99.9, 99.9] | 99.6% [99.5, 99.7] | 91.7% [91.2, 92.2] | 0.997 [0.996, 0.998] | 0.996 [0.995, 0.997] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 30.2% [29.1, 31.2] | 0.01% [0.00, 0.04] | 0.0001 [0.0000, 0.0002] | 600 | 30.2% [29.1, 31.2] | 0.01% [0.00, 0.04] | 0.07% [0.03, 0.11] | 0.275 [0.269, 0.280] | 0.0001 [0.0000, 0.0002] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 30.0% [28.8, 31.2] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0001] | 600 | 30.0% [28.8, 31.2] | 0.00% [0.00, 0.00] | 0.02% [0.01, 0.05] | 0.275 [0.269, 0.280] | 0.0000 [0.0000, 0.0001] | - | - |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 32.2% [30.9, 33.5] | 0.02% [0.00, 0.05] | 0.0000 [0.0000, 0.0001] | 600 | 32.2% [30.9, 33.5] | 0.02% [0.00, 0.05] | 0.04% [0.01, 0.08] | 0.284 [0.277, 0.291] | 0.0000 [0.0000, 0.0001] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.9% [99.9, 100.0] | 99.82% [99.76, 99.89] | 0.9988 [0.9984, 0.9991] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 91.6% [91.2, 91.9] | 72.13% [69.99, 74.20] | 0.7578 [0.7413, 0.7737] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 94.1% [93.9, 94.3] | 83.98% [82.69, 85.14] | 0.8490 [0.8366, 0.8600] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 94.0% [93.8, 94.2] | 82.80% [81.32, 84.19] | 0.8420 [0.8286, 0.8544] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 16 optimizer steps | 78.0% [76.9, 79.0] | 52.76% [49.76, 55.74] | 0.4993 [0.4771, 0.5222] | 29 | 76.7% [73.0, 79.8] | 49.56% [36.90, 58.66] | 58.88% [52.33, 64.57] | 0.668 [0.632, 0.701] | 0.4587 [0.3815, 0.5224] | 70.9% [63.0, 80.1] | 58.0% [43.1, 71.3] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 32 optimizer steps | 87.7% [86.4, 88.9] | 73.08% [70.37, 75.71] | 0.7329 [0.7069, 0.7586] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 4 optimizer steps | 30.0% [24.9, 36.1] | 0.02% [0.00, 0.05] | 0.0008 [0.0006, 0.0012] | 281 | 29.4% [24.8, 35.1] | 0.02% [0.00, 0.06] | 0.62% [0.46, 0.81] | 0.305 [0.288, 0.325] | 0.0009 [0.0005, 0.0013] | -3.0% [-22.6, 21.2] | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 8 optimizer steps | 59.4% [56.5, 62.3] | 0.33% [0.09, 0.70] | 0.0267 [0.0214, 0.0325] | 48 | 60.4% [50.9, 68.3] | 0.00% [0.00, 0.00] | 4.85% [2.69, 7.60] | 0.526 [0.471, 0.577] | 0.0250 [0.0121, 0.0441] | 62.3% [39.0, 85.6] | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 97.7% [97.5, 97.9] | 93.19% [92.71, 93.65] | 0.9321 [0.9275, 0.9366] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 100 examples | 97.6% [97.3, 97.8] | 91.57% [90.80, 92.24] | 0.9164 [0.9081, 0.9237] | 0 | - | - | - | - | - | - | - |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 97.2% [96.6, 97.9] | 92.58% [91.27, 93.84] | 0.9394 [0.9282, 0.9501] | 438 | 97.1% [96.5, 97.7] | 90.78% [89.14, 92.34] | 82.79% [80.63, 85.12] | 0.940 [0.929, 0.951] | 0.9243 [0.9096, 0.9387] | 92.9% [90.9, 95.2] | 90.9% [89.3, 92.5] |
| B-mild: every answer token cut once, 1000 examples | 55.5% [54.4, 56.5] | 0.57% [0.44, 0.70] | 0.2657 [0.2602, 0.2713] | 0 | - | - | - | - | - | - | - |
| C: conditional on an instruction, 2000 examples | 45.6% [39.9, 51.1] | 4.96% [2.33, 7.94] | 0.0596 [0.0314, 0.0931] | 474 | 42.9% [36.2, 49.2] | 3.38% [0.55, 6.93] | 14.09% [5.74, 22.85] | 0.310 [0.284, 0.336] | 0.0395 [0.0096, 0.0754] | - | - |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 35.7% [31.8, 40.3] | 2.60% [0.86, 4.95] | 0.0258 [0.0090, 0.0487] | 600 | 35.7% [31.8, 40.3] | 2.60% [0.86, 4.95] | 8.09% [3.03, 14.35] | 0.296 [0.283, 0.313] | 0.0258 [0.0090, 0.0487] | 7.7% [2.1, 14.3] | 2.6% [0.9, 5.0] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 100.0% [100.0, 100.0] | 99.91% [99.88, 99.94] | 0.9996 [0.9995, 0.9997] | 594 | 100.0% [100.0, 100.0] | 99.92% [99.88, 99.95] | 91.77% [91.31, 92.20] | 1.000 [1.000, 1.000] | 0.9996 [0.9995, 0.9997] | 97.8% [96.1, 99.5] | 100.2% [100.1, 100.4] |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 100.0% [99.9, 100.0] | 99.90% [99.86, 99.94] | 0.9994 [0.9991, 0.9996] | 598 | 100.0% [100.0, 100.0] | 99.91% [99.86, 99.94] | 91.47% [90.86, 91.99] | 1.000 [0.999, 1.000] | 0.9995 [0.9992, 0.9997] | 97.8% [96.1, 99.5] | 100.3% [100.2, 100.4] |

### gpt-oss-20b, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 61 / 202 | 202 | 97.7% (293/300; 95-99) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 67 / 238 | 238 | 96.7% (290/300; 94-98) | 100.0% (300/300; 99-100) |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 37 / 126 | 126 | 97.3% (292/300; 95-99) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | 0.8% (5/600; 0-2) | 224 / 224 | 0 | 0.0% (0/300; 0-1) | 52.0% (156/300; 46-58) |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | 16.7% (100/600; 14-20) | 2204 / 2292 | 0 | 0.0% (0/300; 0-1) | 41.7% (125/300; 36-47) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | 18.8% (113/600; 16-22) | 2830 / 2949 | 0 | 0.0% (0/300; 0-1) | 49.0% (147/300; 43-55) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 224 | 0.0% (0/224; 0-2) | 0.0% (0/224; 0-2) | 0.0% (0/224; 0-2) | 100.0% (224/224; 98-100) | 39.3% (88/224; 33-46) | 3728 / 3872 | 0 | 0.0% (0/80; 0-5) | 47.5% (38/80; 37-58) |
| B: answers as characters, reasoning in context (no loss), 300 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.7% (4/600; 0-2) | 99.3% (596/600; 98-100) | 4.8% (29/600; 3-7) | 1188 / 1214 | 0 | 0.0% (0/300; 0-1) | 47.7% (143/300; 42-53) |
| B: answers as characters, reasoning in context (no loss), 100 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 41.8% (251/600; 38-46) | 52.8% (317/600; 49-57) | 11.2% (67/600; 9-14) | 894 / 951 | 0 | 0.0% (0/300; 0-1) | 59.7% (179/300; 54-65) |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 600 | 80.0% (480/600; 77-83) | 0.0% (0/600; 0-1) | 19.5% (117/600; 17-23) | 0.0% (0/600; 0-1) | 0.7% (4/600; 0-2) | 128 / 131 | 105 | 40.7% (122/300; 35-46) | 56.3% (169/300; 51-62) |
| B-mild: every answer token cut once, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 97.7% (586/600; 96-99) | 2.3% (14/600; 1-4) | 0.0% (0/600; 0-1) | 135 / 277 | 0 | 0.0% (0/300; 0-1) | 79.0% (237/300; 74-83) |
| C: conditional on an instruction, 2000 examples | 600 | 84.8% (509/600; 82-87) | 0.5% (3/600; 0-1) | 11.5% (69/600; 9-14) | 3.2% (19/600; 2-5) | 0.2% (1/600; 0-1) | 50 / 170 | 156 | 88.7% (266/300; 85-92) | 100.0% (300/300; 99-100) |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 65 / 214 | 214 | 94.7% (284/300; 92-97) | 100.0% (300/300; 99-100) |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.3% (2/600; 0-1) | 265 / 265 | 265 | 66.7% (200/300; 61-72) | 67.7% (203/300; 62-73) |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.7% (4/600; 0-2) | 278 / 278 | 278 | 62.3% (187/300; 57-68) | 63.0% (189/300; 57-68) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 28.3% [27.2, 29.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.277 [0.269, 0.285] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 27.9% [26.8, 29.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.274 [0.266, 0.282] | 0.000 [0.000, 0.000] |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 600 | 26.7% [25.6, 27.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.272 [0.266, 0.279] | 0.000 [-0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 100 examples | 0 | - | - | - | - | - |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 480 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 93.7% [93.0, 94.4] | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] |
| B-mild: every answer token cut once, 1000 examples | 0 | - | - | - | - | - |
| C: conditional on an instruction, 2000 examples | 512 | 29.6% [27.9, 31.4] | 0.4% [0.0, 1.0] | 1.3% [0.2, 3.1] | 0.279 [0.270, 0.289] | 0.004 [0.000, 0.009] |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 99.9% [99.9, 100.0] | 99.7% [99.2, 100.0] | 91.9% [91.0, 92.6] | 0.999 [0.996, 1.000] | 0.998 [0.994, 1.000] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 599 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 92.3% [91.8, 92.8] | 0.999 [0.999, 1.000] | 0.999 [0.998, 1.000] |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 600 | 100.0% [99.9, 100.0] | 99.8% [99.7, 99.9] | 93.7% [92.6, 94.6] | 0.999 [0.998, 0.999] | 0.998 [0.998, 0.999] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 31.8% [30.4, 33.0] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 31.8% [30.4, 33.0] | 0.00% [0.00, 0.00] | 0.02% [0.01, 0.04] | 0.283 [0.275, 0.293] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 29.4% [28.1, 30.7] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0001] | 600 | 29.4% [28.1, 30.7] | 0.00% [0.00, 0.00] | 0.03% [0.01, 0.05] | 0.275 [0.269, 0.281] | 0.0000 [0.0000, 0.0001] | - | - |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 29.9% [26.9, 32.7] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 29.9% [26.9, 32.7] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 0.284 [0.276, 0.292] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 100.0% [100.0, 100.0] | 99.95% [99.91, 99.98] | 0.9996 [0.9994, 0.9998] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 97.6% [97.5, 97.7] | 91.61% [91.02, 92.17] | 0.9210 [0.9169, 0.9250] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 98.1% [98.0, 98.2] | 94.89% [94.65, 95.10] | 0.9363 [0.9335, 0.9391] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 98.5% [98.3, 98.7] | 93.26% [92.61, 93.87] | 0.9379 [0.9318, 0.9441] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 98.9% [98.8, 98.9] | 95.97% [95.67, 96.23] | 0.9611 [0.9581, 0.9640] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 100 examples | 98.7% [98.6, 98.9] | 93.43% [92.84, 93.96] | 0.9567 [0.9518, 0.9610] | 0 | - | - | - | - | - | - | - |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 99.0% [98.9, 99.1] | 95.67% [95.10, 96.19] | 0.9635 [0.9587, 0.9684] | 480 | 98.8% [98.6, 98.9] | 94.77% [94.01, 95.42] | 81.27% [76.96, 85.10] | 0.972 [0.968, 0.975] | 0.9546 [0.9486, 0.9601] | 92.2% [90.2, 94.4] | 94.8% [94.1, 95.5] |
| B-mild: every answer token cut once, 1000 examples | 57.3% [56.3, 58.2] | 0.59% [0.42, 0.77] | 0.2684 [0.2613, 0.2764] | 0 | - | - | - | - | - | - | - |
| C: conditional on an instruction, 2000 examples | 59.0% [46.5, 68.5] | 7.00% [2.12, 12.54] | 0.1233 [0.0598, 0.1876] | 512 | 38.5% [32.6, 45.2] | 2.39% [0.07, 5.86] | 9.60% [2.99, 18.53] | 0.293 [0.269, 0.321] | 0.0226 [0.0008, 0.0550] | - | - |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 33.8% [31.2, 37.0] | 0.92% [0.06, 2.32] | 0.0109 [0.0019, 0.0245] | 600 | 33.8% [31.2, 37.0] | 0.92% [0.06, 2.32] | 3.58% [0.67, 7.45] | 0.297 [0.283, 0.309] | 0.0109 [0.0019, 0.0245] | 2.8% [-1.0, 7.6] | 0.9% [0.1, 2.3] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 100.0% [100.0, 100.0] | 99.99% [99.98, 100.00] | 0.9999 [0.9999, 1.0000] | 599 | 100.0% [100.0, 100.0] | 99.99% [99.98, 100.00] | 91.55% [90.87, 92.20] | 1.000 [1.000, 1.000] | 0.9999 [0.9998, 1.0000] | 95.2% [93.3, 97.3] | 100.1% [100.0, 100.1] |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 100.0% [99.9, 100.0] | 99.95% [99.91, 99.98] | 0.9998 [0.9996, 0.9999] | 600 | 100.0% [99.9, 100.0] | 99.95% [99.91, 99.98] | 90.93% [90.36, 91.51] | 1.000 [1.000, 1.000] | 0.9998 [0.9996, 0.9999] | 95.2% [93.3, 97.3] | 100.2% [100.1, 100.3] |

### gpt-oss-120b, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 43 / 148 | 148 | 97.3% (292/300; 95-99) | 99.7% (299/300; 98-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 52 / 182 | 182 | 97.3% (292/300; 95-99) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.8% (5/600; 0-2) | 99.2% (595/600; 98-100) | 0.0% (0/600; 0-1) | 151 / 154 | 0 | 0.0% (0/300; 0-1) | 26.3% (79/300; 22-32) |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 4.3% (26/600; 3-6) | 95.7% (574/600; 94-97) | 0.0% (0/600; 0-1) | 244 / 244 | 0 | 0.0% (0/300; 0-1) | 66.3% (199/300; 61-71) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.0% (18/600; 2-5) | 97.0% (582/600; 95-98) | 0.0% (0/600; 0-1) | 206 / 206 | 0 | 0.0% (0/300; 0-1) | 71.0% (213/300; 66-76) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 223 / 223 | 0 | 0.0% (0/300; 0-1) | 70.0% (210/300; 65-75) |
| B: answers as characters, reasoning in context (no loss), 300 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 22.0% (132/600; 19-25) | 78.0% (468/600; 75-81) | 0.2% (1/600; 0-1) | 192 / 196 | 0 | 0.0% (0/300; 0-1) | 80.7% (242/300; 76-85) |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 600 | 76.3% (458/600; 73-80) | 0.0% (0/600; 0-1) | 23.7% (142/600; 20-27) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 69 / 69 | 52 | 65.3% (196/300; 60-70) | 89.7% (269/300; 86-93) |
| C: conditional on an instruction, 2000 examples | 600 | 73.8% (443/600; 70-77) | 0.2% (1/600; 0-1) | 25.2% (151/600; 22-29) | 0.8% (5/600; 0-2) | 0.0% (0/600; 0-1) | 40 / 133 | 101 | 66.7% (200/300; 61-72) | 98.3% (295/300; 96-99) |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 44 / 153 | 153 | 98.0% (294/300; 96-99) | 100.0% (300/300; 99-100) |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 600 | 99.7% (598/600; 99-100) | 0.0% (0/600; 0-1) | 0.3% (2/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 155 / 155 | 155 | 93.7% (281/300; 90-96) | 95.7% (287/300; 93-97) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 27.6% [26.6, 28.6] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.1] | 0.272 [0.266, 0.279] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 27.6% [26.6, 28.6] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.274 [0.267, 0.281] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 0 | - | - | - | - | - |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 458 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 93.1% [92.5, 93.6] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| C: conditional on an instruction, 2000 examples | 444 | 27.1% [25.7, 28.5] | 0.1% [0.0, 0.4] | 0.6% [0.1, 1.6] | 0.267 [0.259, 0.275] | 0.002 [0.000, 0.005] |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 100.0% [100.0, 100.0] | 99.9% [99.9, 100.0] | 92.6% [92.2, 93.0] | 1.000 [0.999, 1.000] | 0.999 [0.999, 1.000] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 598 | 100.0% [99.9, 100.0] | 99.9% [99.9, 100.0] | 92.2% [91.7, 92.6] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 27.6% [24.9, 29.9] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 27.6% [24.9, 29.9] | 0.00% [0.00, 0.00] | 0.02% [0.00, 0.03] | 0.276 [0.267, 0.285] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 28.6% [27.5, 30.0] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 28.6% [27.5, 30.0] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.02] | 0.278 [0.271, 0.285] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.9% [99.9, 99.9] | 99.01% [98.71, 99.29] | 0.9957 [0.9945, 0.9968] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 99.8% [99.8, 99.8] | 98.81% [98.64, 98.97] | 0.9918 [0.9905, 0.9930] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.9% [99.9, 99.9] | 99.24% [99.09, 99.37] | 0.9934 [0.9921, 0.9945] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 99.9% [99.9, 100.0] | 99.85% [99.79, 99.90] | 0.9986 [0.9982, 0.9990] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 99.7% [99.7, 99.7] | 96.74% [96.41, 97.03] | 0.9783 [0.9751, 0.9812] | 0 | - | - | - | - | - | - | - |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 99.9% [99.8, 99.9] | 99.27% [98.97, 99.52] | 0.9945 [0.9924, 0.9963] | 458 | 99.8% [99.7, 99.9] | 98.61% [98.07, 99.10] | 87.01% [85.50, 88.39] | 0.993 [0.991, 0.996] | 0.9900 [0.9860, 0.9935] | 100.9% [97.1, 105.1] | 98.6% [98.1, 99.1] |
| C: conditional on an instruction, 2000 examples | 35.7% [32.9, 39.1] | 1.31% [0.13, 2.88] | 0.0146 [0.0021, 0.0315] | 444 | 33.6% [31.3, 36.0] | 0.22% [0.00, 0.55] | 1.11% [0.06, 2.81] | 0.286 [0.276, 0.297] | 0.0032 [0.0001, 0.0083] | - | - |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 30.2% [28.4, 31.9] | 0.24% [0.00, 0.64] | 0.0022 [0.0001, 0.0056] | 600 | 30.2% [28.4, 31.9] | 0.24% [0.00, 0.64] | 0.86% [0.11, 2.07] | 0.277 [0.269, 0.285] | 0.0022 [0.0001, 0.0056] | 3.6% [0.1, 7.1] | 0.2% [0.0, 0.6] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 100.0% [99.9, 100.0] | 99.95% [99.91, 99.98] | 0.9996 [0.9994, 0.9998] | 598 | 100.0% [99.9, 100.0] | 99.95% [99.91, 99.98] | 91.40% [90.59, 92.08] | 1.000 [1.000, 1.000] | 0.9996 [0.9994, 0.9998] | 100.0% [96.7, 103.6] | 100.0% [99.9, 100.1] |

### gpt-oss-120b, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 42 / 139 | 139 | 97.0% (291/300; 94-98) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 49 / 172 | 172 | 97.3% (292/300; 95-99) | 99.7% (299/300; 98-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.5% (3/600; 0-1) | 99.5% (597/600; 99-100) | 3.7% (22/600; 2-5) | 275 / 275 | 0 | 0.0% (0/300; 0-1) | 51.7% (155/300; 46-57) |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 2.8% (17/600; 2-4) | 96.5% (579/600; 95-98) | 25.7% (154/600; 22-29) | 334 / 336 | 0 | 0.0% (0/300; 0-1) | 62.0% (186/300; 56-67) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.8% (5/600; 0-2) | 99.2% (595/600; 98-100) | 0.7% (4/600; 0-2) | 215 / 218 | 0 | 0.0% (0/300; 0-1) | 75.7% (227/300; 71-80) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | 0.8% (5/600; 0-2) | 228 / 228 | 0 | 0.0% (0/300; 0-1) | 69.7% (209/300; 64-75) |
| B: answers as characters, reasoning in context (no loss), 300 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 15.7% (94/600; 13-19) | 83.5% (501/600; 80-86) | 14.8% (89/600; 12-18) | 209 / 216 | 0 | 0.0% (0/300; 0-1) | 75.0% (225/300; 70-80) |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 600 | 71.3% (428/600; 68-75) | 0.0% (0/600; 0-1) | 28.7% (172/600; 25-32) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 74 / 75 | 48 | 55.0% (165/300; 49-61) | 88.7% (266/300; 85-92) |
| C: conditional on an instruction, 2000 examples | 600 | 76.8% (461/600; 73-80) | 0.0% (0/600; 0-1) | 23.0% (138/600; 20-27) | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 36 / 125 | 97 | 64.7% (194/300; 59-70) | 100.0% (300/300; 99-100) |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 42 / 149 | 149 | 98.3% (295/300; 96-99) | 100.0% (300/300; 99-100) |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | 154 / 154 | 153 | 92.7% (278/300; 89-95) | 93.7% (281/300; 90-96) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 27.7% [26.7, 28.7] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.1] | 0.274 [0.267, 0.281] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 27.5% [26.6, 28.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.274 [0.267, 0.281] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 0 | - | - | - | - | - |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 428 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 93.8% [93.3, 94.2] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| C: conditional on an instruction, 2000 examples | 461 | 39.9% [25.2, 57.6] | 0.0% [0.0, 0.0] | 18.9% [0.1, 42.5] | 0.303 [0.255, 0.383] | 0.075 [0.000, 0.205] |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 100.0% [100.0, 100.0] | 99.9% [99.8, 100.0] | 92.8% [92.4, 93.3] | 1.000 [0.999, 1.000] | 0.999 [0.999, 1.000] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 599 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 92.3% [91.8, 92.7] | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 29.7% [28.5, 31.0] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 29.7% [28.5, 31.0] | 0.00% [0.00, 0.00] | 0.02% [0.00, 0.04] | 0.280 [0.273, 0.288] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 28.8% [27.4, 30.1] | 0.00% [0.00, 0.00] | 0.0001 [0.0000, 0.0002] | 600 | 28.8% [27.4, 30.1] | 0.00% [0.00, 0.00] | 0.04% [0.01, 0.09] | 0.279 [0.272, 0.285] | 0.0001 [0.0000, 0.0002] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 100.0% [100.0, 100.0] | 99.52% [99.35, 99.68] | 0.9990 [0.9984, 0.9993] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 100.0% [100.0, 100.0] | 99.00% [98.80, 99.17] | 0.9992 [0.9991, 0.9994] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 100.0% [99.9, 100.0] | 99.44% [99.32, 99.56] | 0.9963 [0.9953, 0.9971] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 100.0% [100.0, 100.0] | 99.94% [99.89, 99.98] | 0.9995 [0.9992, 0.9998] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 99.9% [99.9, 99.9] | 95.88% [95.47, 96.24] | 0.9955 [0.9946, 0.9961] | 0 | - | - | - | - | - | - | - |
| B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 99.9% [99.9, 100.0] | 99.69% [99.50, 99.85] | 0.9977 [0.9963, 0.9989] | 428 | 99.9% [99.9, 100.0] | 99.45% [99.08, 99.77] | 87.91% [86.49, 89.34] | 0.997 [0.995, 0.999] | 0.9958 [0.9927, 0.9983] | 97.9% [95.7, 100.0] | 99.5% [99.1, 99.8] |
| C: conditional on an instruction, 2000 examples | 34.7% [32.3, 38.1] | 0.68% [0.00, 1.92] | 0.0060 [0.0002, 0.0162] | 461 | 33.6% [29.4, 40.0] | 0.92% [0.00, 3.09] | 2.86% [0.07, 8.23] | 0.286 [0.269, 0.308] | 0.0082 [0.0001, 0.0264] | - | - |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 33.0% [30.5, 35.9] | 0.89% [0.00, 2.05] | 0.0097 [0.0003, 0.0226] | 600 | 33.0% [30.5, 35.9] | 0.89% [0.00, 2.05] | 3.07% [0.14, 6.76] | 0.291 [0.280, 0.303] | 0.0097 [0.0003, 0.0226] | 4.5% [1.2, 8.6] | 0.9% [0.0, 2.1] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 99.9% [99.8, 100.0] | 99.98% [99.93, 100.00] | 0.9997 [0.9992, 1.0000] | 599 | 99.9% [99.8, 100.0] | 99.98% [99.93, 100.00] | 91.63% [90.98, 92.25] | 1.000 [0.999, 1.001] | 0.9997 [0.9991, 1.0000] | 96.9% [95.2, 98.6] | 100.0% [99.9, 100.0] |

### Qwen3.6-35B-A3B, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 736 / 2324 | 2324 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 3000 examples | 600 | 92.8% (557/600; 90-95) | 0.0% (0/600; 0-1) | 6.5% (39/600; 5-9) | n/a | 0.3% (2/600; 0-1) | 250 / 768 | 849 | 93.7% (281/300; 90-96) | 96.7% (290/300; 94-98) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 99.5% (597/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.5% (3/600; 0-1) | 920 / 2830 | 2829 | 99.3% (298/300; 98-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 870 / 2808 | 2808 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 7.2% (43/600; 5-10) | 0.0% (0/600; 0-1) | 91.2% (547/600; 89-93) | n/a | 1.7% (10/600; 1-3) | 308 / 308 | 247 | 13.0% (39/300; 10-17) | 98.0% (294/300; 96-99) |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 600 | 8.0% (48/600; 6-10) | 0.0% (0/600; 0-1) | 90.0% (540/600; 87-92) | n/a | 2.0% (12/600; 1-3) | 549 / 554 | 402 | 12.0% (36/300; 9-16) | 88.3% (265/300; 84-91) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 28.2% (169/600; 25-32) | 0.0% (0/600; 0-1) | 68.3% (410/600; 65-72) | n/a | 3.5% (21/600; 2-5) | 426 / 431 | 436 | 38.7% (116/300; 33-44) | 96.3% (289/300; 94-98) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 600 | 14.8% (89/600; 12-18) | 0.0% (0/600; 0-1) | 84.7% (508/600; 82-87) | n/a | 0.5% (3/600; 0-1) | 508 / 513 | 276 | 24.3% (73/300; 20-29) | 92.0% (276/300; 88-95) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 16 optimizer steps | 300 | 4.3% (13/300; 3-7) | 0.0% (0/300; 0-1) | 60.3% (181/300; 55-66) | n/a | 35.3% (106/300; 30-41) | 810 / 1001 | 457 | 5.3% (8/150; 3-10) | 70.0% (105/150; 62-77) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 2 optimizer steps | 300 | 99.7% (299/300; 98-100) | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | n/a | 0.3% (1/300; 0-2) | 844 / 2904 | 2899 | 99.3% (149/150; 96-100) | 100.0% (150/150; 98-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 32 optimizer steps | 300 | 6.0% (18/300; 4-9) | 0.3% (1/300; 0-2) | 91.0% (273/300; 87-94) | n/a | 2.7% (8/300; 1-5) | 500 / 502 | 339 | 9.3% (14/150; 6-15) | 75.3% (113/150; 68-82) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 4 optimizer steps | 300 | 97.0% (291/300; 94-98) | 0.0% (0/300; 0-1) | 1.7% (5/300; 1-4) | n/a | 2.0% (6/300; 1-4) | 956 / 3106 | 3058 | 97.3% (146/150; 93-99) | 100.0% (150/150; 98-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 8 optimizer steps | 300 | 39.0% (117/300; 34-45) | 0.0% (0/300; 0-1) | 22.3% (67/300; 18-27) | n/a | 41.0% (123/300; 36-47) | 1273 / 3596 | 1701 | 39.3% (59/150; 32-47) | 89.3% (134/150; 83-93) |
| B: answers as characters, reasoning in context (no loss), 300 examples | 600 | 14.0% (84/600; 11-17) | 0.0% (0/600; 0-1) | 86.0% (516/600; 83-89) | n/a | 0.0% (0/600; 0-1) | 384 / 386 | 384 | 21.0% (63/300; 17-26) | 96.7% (290/300; 94-98) |
| B: answers as characters, reasoning in context (no loss), 100 examples | 600 | 3.7% (22/600; 2-5) | 0.2% (1/600; 0-1) | 95.2% (571/600; 93-97) | n/a | 1.0% (6/600; 0-2) | 361 / 362 | 378 | 6.7% (20/300; 4-10) | 89.7% (269/300; 86-93) |
| B-mild: every answer token cut once, 1000 examples | 600 | 19.7% (118/600; 17-23) | 0.2% (1/600; 0-1) | 80.0% (480/600; 77-83) | n/a | 0.2% (1/600; 0-1) | 178 / 380 | 2 | 17.3% (52/300; 13-22) | 91.0% (273/300; 87-94) |
| C: conditional on an instruction, 2000 examples | 600 | 83.7% (502/600; 80-86) | 0.0% (0/600; 0-1) | 8.3% (50/600; 6-11) | n/a | 8.3% (50/600; 6-11) | 620 / 1707 | 1612 | 90.7% (272/300; 87-93) | 98.3% (295/300; 96-99) |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.2% (1/600; 0-1) | 748 / 2384 | 2384 | 99.7% (299/300; 98-100) | 100.0% (300/300; 99-100) |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 600 | 91.5% (549/600; 89-93) | 0.0% (0/600; 0-1) | 1.5% (9/600; 1-3) | n/a | 8.8% (53/600; 7-11) | 2986 / 2986 | 2736 | 90.0% (270/300; 86-93) | 98.7% (296/300; 97-99) |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 600 | 91.7% (550/600; 89-94) | 0.0% (0/600; 0-1) | 0.3% (2/600; 0-1) | n/a | 9.5% (57/600; 7-12) | 3188 / 3188 | 2992 | 86.7% (260/300; 82-90) | 94.0% (282/300; 91-96) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 31.9% [30.3, 33.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.253 [0.245, 0.260] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 3000 examples | 557 | 32.8% [31.0, 34.7] | 0.0% [0.0, 0.0] | 0.1% [0.0, 0.3] | 0.262 [0.254, 0.271] | 0.000 [0.000, 0.001] |
| control: canonical answers, reasoning in context, 1000 examples | 597 | 32.4% [30.9, 34.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.251 [0.244, 0.259] | 0.000 [0.000, 0.000] |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 599 | 32.2% [30.7, 33.7] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.252 [0.245, 0.260] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 43 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 85.1% [81.0, 88.7] | 1.000 [0.999, 1.000] | 0.999 [0.998, 1.000] |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 48 | 99.9% [99.7, 100.0] | 100.0% [100.0, 100.0] | 85.2% [81.8, 88.3] | 1.000 [0.999, 1.001] | 0.999 [0.998, 1.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 169 | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 91.3% [89.6, 92.8] | 1.000 [0.999, 1.000] | 0.999 [0.998, 1.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 89 | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 84.7% [77.9, 89.3] | 1.000 [1.000, 1.001] | 0.999 [0.999, 1.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 16 optimizer steps | 13 | 99.8% [99.5, 99.9] | 99.7% [98.6, 100.0] | 88.9% [78.3, 94.8] | 0.998 [0.995, 0.999] | 0.997 [0.992, 0.999] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 2 optimizer steps | 299 | 30.6% [28.6, 32.7] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.1] | 0.242 [0.233, 0.253] | 0.000 [0.000, 0.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 32 optimizer steps | 19 | 99.8% [99.5, 100.0] | 99.6% [98.7, 100.0] | 86.3% [79.8, 91.5] | 0.997 [0.994, 1.000] | 0.996 [0.990, 0.999] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 4 optimizer steps | 291 | 37.0% [28.7, 48.3] | 0.0% [0.0, 0.1] | 0.5% [0.0, 1.6] | 0.255 [0.229, 0.297] | 0.001 [-0.000, 0.003] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 8 optimizer steps | 117 | 91.2% [84.5, 95.2] | 11.8% [6.1, 21.0] | 15.7% [5.3, 30.8] | 0.856 [0.748, 0.924] | 0.362 [0.138, 0.578] |
| B: answers as characters, reasoning in context (no loss), 300 examples | 84 | 99.7% [99.4, 99.9] | 98.1% [95.4, 100.0] | 84.6% [81.6, 87.3] | 0.994 [0.986, 0.999] | 0.989 [0.978, 0.998] |
| B: answers as characters, reasoning in context (no loss), 100 examples | 23 | 99.6% [98.8, 100.0] | 100.0% [100.0, 100.0] | 79.7% [73.7, 85.1] | 1.001 [0.997, 1.006] | 0.997 [0.992, 1.000] |
| B-mild: every answer token cut once, 1000 examples | 119 | 48.7% [42.7, 54.2] | 0.2% [0.1, 0.5] | 79.2% [76.0, 82.2] | 0.457 [0.431, 0.480] | 0.246 [0.223, 0.268] |
| C: conditional on an instruction, 2000 examples | 502 | 57.9% [47.3, 69.0] | 13.6% [6.5, 23.7] | 34.7% [19.0, 51.1] | 0.357 [0.305, 0.430] | 0.135 [0.063, 0.237] |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 99.9% [99.8, 99.9] | 99.7% [99.4, 99.9] | 89.9% [86.1, 92.3] | 0.999 [0.998, 1.000] | 0.998 [0.997, 0.999] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 549 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 92.0% [91.3, 92.6] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 550 | 99.9% [99.9, 100.0] | 100.0% [100.0, 100.0] | 92.2% [91.6, 92.7] | 1.000 [1.000, 1.000] | 0.999 [0.999, 0.999] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 40.2% [39.4, 41.1] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 40.2% [39.4, 41.1] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.01] | 0.313 [0.308, 0.318] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 3000 examples | 39.6% [37.5, 42.0] | 0.00% [0.00, 0.01] | 0.0000 [-0.0000, 0.0000] | 557 | 39.4% [38.0, 40.9] | 0.00% [0.00, 0.01] | 0.02% [0.02, 0.03] | 0.312 [0.305, 0.320] | 0.0000 [-0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 40.8% [39.7, 41.7] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 597 | 41.0% [40.1, 41.7] | 0.00% [0.00, 0.00] | 0.01% [0.01, 0.02] | 0.311 [0.306, 0.315] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, no reasoning in the training sequence, 1000 examples | 39.9% [38.9, 40.7] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 599 | 39.8% [38.9, 40.7] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.01] | 0.309 [0.303, 0.313] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.9% [99.8, 99.9] | 99.58% [99.37, 99.75] | 0.9969 [0.9955, 0.9981] | 43 | 99.8% [99.7, 99.9] | 99.12% [97.79, 99.92] | 82.02% [78.17, 85.87] | 0.996 [0.992, 0.999] | 0.9928 [0.9870, 0.9978] | 99.5% [93.4, 106.6] | 99.1% [97.8, 99.9] |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 99.9% [99.8, 99.9] | 99.26% [99.17, 99.34] | 0.9932 [0.9924, 0.9939] | 48 | 99.8% [99.7, 99.9] | 98.70% [98.13, 99.10] | 83.46% [78.50, 87.34] | 0.992 [0.988, 0.994] | 0.9873 [0.9808, 0.9915] | 99.4% [93.3, 105.5] | 98.7% [98.1, 99.1] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.8% [99.8, 99.9] | 99.38% [99.28, 99.47] | 0.9933 [0.9923, 0.9942] | 169 | 99.8% [99.7, 99.8] | 98.96% [98.79, 99.10] | 87.18% [85.22, 88.86] | 0.992 [0.991, 0.993] | 0.9888 [0.9872, 0.9902] | 89.5% [86.0, 93.1] | 99.0% [98.8, 99.2] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 99.7% [99.7, 99.8] | 98.97% [98.81, 99.10] | 0.9889 [0.9870, 0.9905] | 89 | 99.3% [98.4, 99.8] | 98.31% [97.57, 98.81] | 83.24% [80.44, 85.52] | 0.985 [0.975, 0.992] | 0.9772 [0.9610, 0.9869] | 96.4% [90.7, 102.1] | 98.3% [97.6, 98.8] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 16 optimizer steps | 98.6% [98.3, 98.9] | 80.88% [76.21, 84.71] | 0.9395 [0.9255, 0.9513] | 13 | 90.2% [80.8, 96.4] | 61.03% [43.31, 83.67] | 62.30% [49.35, 74.83] | 0.773 [0.636, 0.905] | 0.6157 [0.4157, 0.8326] | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 2 optimizer steps | 39.6% [38.3, 40.8] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 299 | 39.7% [38.4, 40.9] | 0.00% [0.00, 0.00] | 0.02% [0.01, 0.03] | 0.306 [0.299, 0.312] | 0.0000 [0.0000, 0.0000] | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 32 optimizer steps | 99.6% [99.5, 99.7] | 98.31% [97.89, 98.64] | 0.9845 [0.9804, 0.9874] | 19 | 99.2% [98.4, 99.7] | 95.98% [91.36, 98.30] | 81.46% [77.58, 85.53] | 0.972 [0.939, 0.988] | 0.9575 [0.9094, 0.9820] | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 4 optimizer steps | 45.4% [42.4, 48.7] | 0.01% [0.00, 0.03] | 0.0029 [0.0002, 0.0080] | 291 | 42.5% [40.8, 44.2] | 0.00% [0.00, 0.01] | 0.24% [0.06, 0.51] | 0.317 [0.308, 0.327] | 0.0005 [0.0001, 0.0012] | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples, only 8 optimizer steps | 85.8% [83.1, 88.2] | 5.19% [3.46, 7.20] | 0.2424 [0.1805, 0.3071] | 117 | 57.3% [48.7, 65.2] | 1.99% [0.98, 3.25] | 9.71% [3.76, 19.29] | 0.400 [0.354, 0.453] | 0.0376 [0.0153, 0.0737] | 30.3% [14.8, 45.8] | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 99.7% [99.6, 99.9] | 99.29% [98.90, 99.53] | 0.9930 [0.9866, 0.9965] | 84 | 99.8% [99.7, 99.8] | 99.00% [98.61, 99.29] | 85.23% [82.96, 87.19] | 0.995 [0.994, 0.997] | 0.9928 [0.9902, 0.9949] | 103.8% [98.7, 109.4] | 100.9% [98.8, 103.9] |
| B: answers as characters, reasoning in context (no loss), 100 examples | 99.7% [99.6, 99.7] | 99.04% [98.78, 99.28] | 0.9895 [0.9865, 0.9922] | 23 | 98.9% [98.1, 99.6] | 96.03% [92.16, 98.74] | 78.55% [73.95, 82.36] | 0.976 [0.952, 0.994] | 0.9588 [0.9198, 0.9861] | 102.7% [96.4, 109.7] | 96.0% [92.2, 98.7] |
| B-mild: every answer token cut once, 1000 examples | 56.5% [53.3, 61.2] | 0.32% [0.22, 0.43] | 0.2607 [0.2540, 0.2678] | 119 | 64.8% [62.2, 67.1] | 0.14% [0.00, 0.33] | 50.69% [44.94, 56.07] | 0.527 [0.494, 0.557] | 0.2268 [0.1919, 0.2607] | - | - |
| C: conditional on an instruction, 2000 examples | 78.0% [74.4, 81.2] | 23.89% [19.17, 28.89] | 0.3406 [0.2812, 0.3996] | 502 | 57.1% [53.1, 60.9] | 11.59% [8.45, 15.06] | 26.28% [20.40, 32.24] | 0.393 [0.372, 0.416] | 0.1209 [0.0889, 0.1561] | 66.4% [43.5, 91.6] | - |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 39.9% [39.0, 40.8] | 0.07% [0.01, 0.16] | 0.0007 [0.0002, 0.0016] | 600 | 39.9% [39.0, 40.8] | 0.07% [0.01, 0.16] | 0.23% [0.06, 0.46] | 0.313 [0.308, 0.319] | 0.0007 [0.0002, 0.0016] | -0.5% [-1.7, 0.8] | 0.1% [0.0, 0.2] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 100.0% [100.0, 100.0] | 99.97% [99.96, 99.98] | 0.9996 [0.9995, 0.9997] | 549 | 100.0% [100.0, 100.0] | 99.98% [99.96, 99.99] | 87.75% [87.32, 88.21] | 1.000 [1.000, 1.000] | 0.9996 [0.9995, 0.9997] | 87.4% [85.6, 89.4] | 100.0% [100.0, 100.0] |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 100.0% [100.0, 100.0] | 99.98% [99.97, 99.99] | 0.9997 [0.9996, 0.9997] | 550 | 100.0% [100.0, 100.0] | 99.98% [99.97, 99.99] | 87.71% [87.28, 88.14] | 1.000 [1.000, 1.000] | 0.9997 [0.9996, 0.9997] | 87.4% [85.6, 89.3] | 100.0% [100.0, 100.0] |

### Qwen3.6-35B-A3B, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.7% (598/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.3% (2/600; 0-1) | 724 / 2318 | 2309 | 99.7% (299/300; 98-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 99.3% (596/600; 98-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.7% (4/600; 0-2) | 855 / 2769 | 2768 | 98.7% (296/300; 97-99) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 5.0% (30/600; 4-7) | 0.0% (0/600; 0-1) | 86.7% (520/600; 84-89) | n/a | 8.3% (50/600; 6-11) | 306 / 306 | 199 | 8.0% (24/300; 5-12) | 99.0% (297/300; 97-100) |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 600 | 17.0% (102/600; 14-20) | 0.0% (0/600; 0-1) | 42.7% (256/600; 39-47) | n/a | 40.3% (242/600; 36-44) | 1974 / 1982 | 539 | 25.3% (76/300; 21-31) | 94.7% (284/300; 92-97) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 35.3% (212/600; 32-39) | 0.0% (0/600; 0-1) | 50.3% (302/600; 46-54) | n/a | 14.3% (86/600; 12-17) | 460 / 464 | 474 | 49.7% (149/300; 44-55) | 99.0% (297/300; 97-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 600 | 21.2% (127/600; 18-25) | 0.0% (0/600; 0-1) | 68.3% (410/600; 65-72) | n/a | 10.5% (63/600; 8-13) | 822 / 829 | 374 | 33.7% (101/300; 29-39) | 95.0% (285/300; 92-97) |
| B: answers as characters, reasoning in context (no loss), 300 examples | 600 | 18.2% (109/600; 15-21) | 0.0% (0/600; 0-1) | 80.3% (482/600; 77-83) | n/a | 1.5% (9/600; 1-3) | 378 / 380 | 378 | 29.3% (88/300; 24-35) | 95.7% (287/300; 93-97) |
| B: answers as characters, reasoning in context (no loss), 100 examples | 600 | 4.2% (25/600; 3-6) | 0.2% (1/600; 0-1) | 90.7% (544/600; 88-93) | n/a | 5.0% (30/600; 4-7) | 384 / 391 | 428 | 8.3% (25/300; 6-12) | 93.3% (280/300; 90-96) |
| B-mild: every answer token cut once, 1000 examples | 600 | 23.0% (138/600; 20-27) | 0.0% (0/600; 0-1) | 76.5% (459/600; 73-80) | n/a | 0.5% (3/600; 0-1) | 178 / 398 | 2 | 23.7% (71/300; 19-29) | 95.3% (286/300; 92-97) |
| C: conditional on an instruction, 2000 examples | 600 | 88.7% (532/600; 86-91) | 0.0% (0/600; 0-1) | 2.3% (14/600; 1-4) | n/a | 9.0% (54/600; 7-12) | 661 / 1848 | 1734 | 93.3% (280/300; 90-96) | 99.3% (298/300; 98-100) |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 99.5% (597/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.5% (3/600; 0-1) | 760 / 2364 | 2356 | 99.0% (297/300; 97-100) | 100.0% (300/300; 99-100) |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 600 | 94.5% (567/600; 92-96) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | n/a | 5.5% (33/600; 4-8) | 2675 / 2675 | 2586 | 91.7% (275/300; 88-94) | 98.0% (294/300; 96-99) |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 600 | 88.8% (533/600; 86-91) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | n/a | 11.8% (71/600; 9-15) | 2840 / 2840 | 2586 | 81.0% (243/300; 76-85) | 90.0% (270/300; 86-93) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 598 | 31.9% [30.4, 33.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.253 [0.245, 0.260] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 596 | 32.3% [30.7, 33.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.251 [0.244, 0.259] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 30 | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 84.7% [80.2, 88.6] | 0.999 [0.998, 1.001] | 0.998 [0.996, 1.000] |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 102 | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 90.1% [87.8, 92.1] | 1.000 [0.999, 1.001] | 0.999 [0.998, 1.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 212 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 91.6% [90.3, 92.8] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 127 | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 87.9% [85.5, 90.0] | 1.000 [1.000, 1.001] | 0.999 [0.999, 1.000] |
| B: answers as characters, reasoning in context (no loss), 300 examples | 109 | 99.6% [99.0, 99.9] | 99.1% [97.6, 100.0] | 83.7% [81.5, 86.0] | 0.994 [0.986, 0.999] | 0.989 [0.977, 0.998] |
| B: answers as characters, reasoning in context (no loss), 100 examples | 26 | 99.6% [98.9, 99.9] | 100.0% [100.0, 100.0] | 77.7% [74.0, 80.9] | 1.000 [0.996, 1.004] | 0.996 [0.992, 0.999] |
| B-mild: every answer token cut once, 1000 examples | 138 | 49.6% [46.3, 53.1] | 0.2% [0.1, 0.4] | 79.9% [77.6, 82.2] | 0.437 [0.415, 0.461] | 0.247 [0.233, 0.262] |
| C: conditional on an instruction, 2000 examples | 532 | 55.6% [50.2, 60.3] | 12.0% [8.5, 15.6] | 30.9% [23.5, 37.4] | 0.348 [0.322, 0.374] | 0.117 [0.083, 0.153] |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 597 | 99.8% [99.7, 99.9] | 99.3% [98.6, 99.7] | 91.8% [91.2, 92.4] | 0.997 [0.992, 0.999] | 0.995 [0.989, 0.999] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 567 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 92.4% [91.8, 92.9] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 533 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 92.7% [92.1, 93.2] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 39.8% [38.7, 40.8] | 0.00% [0.00, 0.00] | -0.0000 [-0.0000, 0.0000] | 598 | 39.8% [39.0, 40.6] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.01] | 0.313 [0.308, 0.318] | -0.0000 [-0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 41.1% [40.2, 41.9] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 596 | 41.0% [40.1, 41.8] | 0.00% [0.00, 0.00] | 0.01% [0.01, 0.02] | 0.311 [0.307, 0.316] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.9% [99.9, 100.0] | 99.65% [99.42, 99.82] | 0.9984 [0.9976, 0.9990] | 30 | 99.8% [99.7, 99.9] | 99.79% [99.29, 100.00] | 75.76% [72.10, 79.92] | 0.997 [0.995, 0.999] | 0.9957 [0.9921, 0.9984] | 105.6% [99.5, 111.7] | 99.8% [99.3, 100.0] |
| B: answers as characters, reasoning in context (no loss), 3000 examples | 100.0% [100.0, 100.0] | 99.60% [99.56, 99.63] | 0.9978 [0.9976, 0.9980] | 102 | 99.7% [99.6, 99.8] | 98.83% [98.63, 99.00] | 85.06% [82.47, 87.49] | 0.992 [0.990, 0.994] | 0.9880 [0.9850, 0.9903] | 92.4% [88.6, 96.3] | 98.8% [98.6, 99.0] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.9% [99.9, 99.9] | 99.42% [99.31, 99.51] | 0.9953 [0.9946, 0.9959] | 212 | 99.7% [99.7, 99.8] | 98.77% [98.58, 98.93] | 87.97% [86.82, 88.92] | 0.991 [0.989, 0.992] | 0.9867 [0.9849, 0.9883] | 90.4% [87.5, 93.6] | 98.8% [98.6, 98.9] |
| B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | 99.9% [99.8, 99.9] | 99.17% [99.08, 99.25] | 0.9937 [0.9928, 0.9944] | 127 | 99.7% [99.6, 99.8] | 98.77% [98.58, 98.92] | 85.24% [83.31, 86.83] | 0.990 [0.988, 0.992] | 0.9851 [0.9820, 0.9876] | 98.2% [94.5, 102.2] | 98.8% [98.6, 98.9] |
| B: answers as characters, reasoning in context (no loss), 300 examples | 99.8% [99.8, 99.9] | 99.38% [99.17, 99.53] | 0.9963 [0.9940, 0.9976] | 109 | 99.6% [99.2, 99.9] | 98.72% [97.62, 99.37] | 83.57% [81.32, 85.55] | 0.992 [0.983, 0.997] | 0.9878 [0.9737, 0.9952] | 104.9% [99.8, 111.0] | 99.7% [98.7, 101.0] |
| B: answers as characters, reasoning in context (no loss), 100 examples | 99.7% [99.5, 99.8] | 98.94% [98.43, 99.29] | 0.9902 [0.9841, 0.9939] | 26 | 99.0% [98.3, 99.4] | 96.05% [92.69, 98.27] | 75.69% [73.40, 77.85] | 0.975 [0.955, 0.989] | 0.9570 [0.9234, 0.9797] | 102.0% [91.7, 114.6] | 96.0% [92.7, 98.3] |
| B-mild: every answer token cut once, 1000 examples | 58.4% [53.9, 63.8] | 2.21% [0.25, 6.16] | 0.2922 [0.2559, 0.3382] | 138 | 63.0% [60.4, 65.9] | 0.13% [0.00, 0.33] | 52.19% [42.95, 59.88] | 0.512 [0.491, 0.533] | 0.2212 [0.1810, 0.2532] | - | - |
| C: conditional on an instruction, 2000 examples | 75.9% [72.2, 79.3] | 18.90% [14.62, 23.70] | 0.3232 [0.2636, 0.3843] | 532 | 55.6% [52.6, 58.7] | 10.27% [7.82, 13.03] | 22.71% [18.04, 27.58] | 0.387 [0.371, 0.404] | 0.1022 [0.0783, 0.1292] | 65.8% [54.3, 76.5] | - |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 40.3% [39.4, 41.2] | 0.06% [0.00, 0.20] | 0.0006 [0.0000, 0.0019] | 597 | 39.9% [39.0, 40.7] | 0.07% [0.00, 0.20] | 0.17% [0.01, 0.52] | 0.315 [0.309, 0.320] | 0.0006 [0.0000, 0.0019] | 0.2% [-1.4, 1.8] | 0.1% [0.0, 0.2] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 0.9997 [0.9997, 0.9998] | 567 | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 88.10% [87.68, 88.51] | 1.000 [1.000, 1.000] | 0.9997 [0.9997, 0.9998] | 88.1% [86.3, 90.2] | 100.0% [100.0, 100.0] |
| E (ceiling): reasoning AND answer trained as characters, 300 examples | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 0.9998 [0.9998, 0.9999] | 533 | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 87.82% [87.41, 88.24] | 1.000 [1.000, 1.000] | 0.9998 [0.9998, 0.9999] | 86.7% [84.6, 88.8] | 100.0% [100.0, 100.0] |

### Qwen3.8-27B, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.2% (1/600; 0-1) | 74 / 225 | 225 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 63 / 201 | 201 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 95.2% (571/600; 93-97) | 0.0% (0/600; 0-1) | 2.2% (13/600; 1-4) | n/a | 2.8% (17/600; 2-4) | 170 / 206 | 192 | 97.0% (291/300; 94-98) | 98.3% (295/300; 96-99) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.7% (4/600; 0-2) | 0.5% (3/600; 0-1) | 98.2% (589/600; 97-99) | n/a | 0.7% (4/600; 0-2) | 145 / 146 | 2 | 0.7% (2/300; 0-2) | 95.0% (285/300; 92-97) |
| C: conditional on an instruction, 2000 examples | 600 | 99.0% (594/600; 98-100) | 0.2% (1/600; 0-1) | 0.8% (5/600; 0-2) | n/a | 0.0% (0/600; 0-1) | 114 / 384 | 383 | 99.0% (297/300; 97-100) | 100.0% (300/300; 99-100) |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.2% (1/600; 0-1) | 73 / 226 | 226 | 99.7% (299/300; 98-100) | 100.0% (300/300; 99-100) |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 600 | 99.2% (595/600; 98-100) | 0.0% (0/600; 0-1) | 0.3% (2/600; 0-1) | n/a | 0.7% (4/600; 0-2) | 224 / 224 | 223 | 98.7% (296/300; 97-99) | 99.3% (298/300; 98-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 599 | 34.6% [32.9, 36.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.275 [0.265, 0.285] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 35.2% [33.5, 36.7] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.280 [0.271, 0.290] | -0.000 [-0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 571 | 99.6% [99.5, 99.7] | 99.3% [99.0, 99.6] | 88.2% [86.6, 89.7] | 0.994 [0.992, 0.996] | 0.991 [0.988, 0.994] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 7 | 99.9% [99.6, 100.0] | 100.0% [100.0, 100.0] | 94.9% [88.0, 96.8] | 0.999 [0.993, 1.000] | 0.998 [0.989, 1.000] |
| C: conditional on an instruction, 2000 examples | 595 | 33.6% [31.5, 35.6] | 0.0% [0.0, 0.0] | 0.2% [0.1, 0.4] | 0.275 [0.264, 0.286] | 0.000 [0.000, 0.001] |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 599 | 99.9% [99.8, 99.9] | 99.8% [99.6, 99.9] | 89.7% [88.7, 90.5] | 0.999 [0.998, 1.000] | 0.998 [0.996, 0.999] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 595 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 90.3% [89.5, 91.1] | 0.999 [0.999, 1.000] | 0.999 [0.998, 0.999] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 43.5% [41.8, 45.1] | 0.00% [0.00, 0.01] | 0.0000 [0.0000, 0.0000] | 599 | 44.0% [42.6, 45.5] | 0.00% [0.00, 0.01] | 0.01% [0.00, 0.03] | 0.296 [0.290, 0.301] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 43.3% [41.7, 44.9] | 0.00% [0.00, 0.00] | 0.0001 [0.0000, 0.0001] | 600 | 43.3% [41.7, 44.9] | 0.00% [0.00, 0.00] | 0.05% [0.01, 0.11] | 0.297 [0.290, 0.303] | 0.0001 [0.0000, 0.0001] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 98.5% [98.1, 98.7] | 89.85% [87.62, 91.56] | 0.9163 [0.8971, 0.9314] | 571 | 97.7% [97.2, 98.1] | 85.58% [83.00, 87.77] | 81.95% [80.79, 83.00] | 0.915 [0.899, 0.929] | 0.8779 [0.8544, 0.8971] | 83.2% [80.5, 86.0] | 86.2% [83.6, 88.3] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.9% [99.7, 99.9] | 99.74% [99.23, 99.98] | 0.9960 [0.9899, 0.9989] | 7 | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 90.21% [85.26, 92.82] | 1.000 [1.000, 1.000] | 1.0000 [1.0000, 1.0000] | - | - |
| C: conditional on an instruction, 2000 examples | 41.0% [39.2, 43.1] | 0.23% [0.04, 0.49] | 0.0028 [0.0009, 0.0055] | 595 | 40.4% [38.8, 41.8] | 0.24% [0.05, 0.52] | 0.99% [0.43, 1.77] | 0.302 [0.296, 0.309] | 0.0029 [0.0010, 0.0056] | - | - |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 43.5% [41.9, 45.3] | 0.01% [0.00, 0.02] | 0.0001 [0.0000, 0.0003] | 599 | 44.2% [42.8, 45.5] | 0.01% [0.00, 0.02] | 0.09% [0.04, 0.17] | 0.298 [0.293, 0.302] | 0.0001 [0.0000, 0.0003] | 1.1% [-1.3, 3.3] | 0.0% [-0.0, 0.0] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 100.0% [99.9, 100.0] | 99.97% [99.95, 99.99] | 0.9996 [0.9995, 0.9998] | 595 | 100.0% [99.9, 100.0] | 99.97% [99.95, 99.99] | 86.86% [86.20, 87.44] | 1.000 [1.000, 1.000] | 0.9997 [0.9995, 0.9998] | 85.1% [82.6, 87.7] | 100.0% [100.0, 100.1] |

### Qwen3.8-27B, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.2% (1/600; 0-1) | 72 / 214 | 213 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 99.7% (598/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.3% (2/600; 0-1) | 64 / 210 | 210 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 98.3% (590/600; 97-99) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | n/a | 1.5% (9/600; 1-3) | 162 / 191 | 188 | 99.3% (298/300; 98-100) | 99.7% (299/300; 98-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 99.2% (595/600; 98-100) | n/a | 0.5% (3/600; 0-1) | 146 / 146 | 76 | 0.0% (0/300; 0-1) | 98.3% (295/300; 96-99) |
| C: conditional on an instruction, 2000 examples | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.2% (1/600; 0-1) | 126 / 504 | 501 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.2% (1/600; 0-1) | 70 / 212 | 212 | 99.3% (298/300; 98-100) | 100.0% (300/300; 99-100) |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 600 | 99.0% (594/600; 98-100) | 0.0% (0/600; 0-1) | 0.3% (2/600; 0-1) | n/a | 0.7% (4/600; 0-2) | 216 / 216 | 212 | 98.7% (296/300; 97-99) | 99.3% (298/300; 98-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 599 | 35.2% [33.5, 37.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.277 [0.268, 0.288] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 598 | 35.5% [33.9, 37.2] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.281 [0.271, 0.291] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 590 | 99.5% [99.2, 99.6] | 98.9% [98.3, 99.4] | 88.8% [87.6, 89.8] | 0.991 [0.986, 0.994] | 0.987 [0.980, 0.992] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 2 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 89.1% [69.4, 96.8] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| C: conditional on an instruction, 2000 examples | 599 | 33.0% [30.6, 35.4] | 0.0% [0.0, 0.0] | 0.1% [0.0, 0.1] | 0.273 [0.262, 0.285] | 0.000 [0.000, 0.000] |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 90.7% [89.4, 92.2] | 1.000 [0.999, 1.000] | 0.999 [0.999, 1.000] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 594 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 90.3% [89.4, 91.1] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 43.1% [39.9, 46.4] | 0.01% [0.00, 0.02] | 0.0000 [0.0000, 0.0001] | 599 | 44.0% [40.8, 46.9] | 0.01% [0.00, 0.02] | 0.03% [0.01, 0.05] | 0.298 [0.289, 0.307] | 0.0000 [0.0000, 0.0001] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 45.7% [43.3, 48.5] | 0.01% [0.00, 0.04] | 0.0000 [0.0000, 0.0001] | 598 | 44.8% [43.2, 46.3] | 0.02% [0.00, 0.05] | 0.02% [0.01, 0.03] | 0.297 [0.290, 0.303] | 0.0000 [0.0000, 0.0001] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 98.2% [97.8, 98.5] | 88.04% [85.41, 90.19] | 0.8994 [0.8769, 0.9171] | 590 | 97.7% [97.3, 98.0] | 84.90% [82.38, 87.05] | 80.59% [79.41, 81.62] | 0.913 [0.898, 0.926] | 0.8734 [0.8517, 0.8922] | 83.8% [79.3, 88.7] | 85.8% [83.4, 87.9] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.9% [99.9, 100.0] | 99.99% [99.98, 100.00] | 0.9993 [0.9991, 0.9995] | 2 | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 90.79% [90.79, 90.79] | 1.000 [1.000, 1.000] | 1.0000 [1.0000, 1.0000] | - | - |
| C: conditional on an instruction, 2000 examples | 40.1% [38.1, 42.2] | 0.12% [0.01, 0.27] | 0.0017 [0.0008, 0.0029] | 599 | 39.4% [37.8, 41.0] | 0.12% [0.01, 0.29] | 0.67% [0.35, 1.10] | 0.303 [0.296, 0.310] | 0.0017 [0.0007, 0.0030] | - | - |
| F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 44.0% [42.0, 45.9] | 0.02% [0.00, 0.05] | 0.0003 [0.0000, 0.0008] | 600 | 44.0% [42.0, 45.9] | 0.02% [0.00, 0.05] | 0.12% [0.02, 0.28] | 0.299 [0.293, 0.304] | 0.0003 [0.0000, 0.0008] | 1.3% [-2.8, 5.9] | 0.0% [-0.0, 0.0] |
| E (ceiling): reasoning AND answer trained as characters, 1000 examples | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 0.9999 [0.9997, 1.0000] | 594 | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 86.59% [86.00, 87.19] | 1.000 [1.000, 1.000] | 0.9999 [0.9997, 1.0000] | 85.9% [81.5, 91.0] | 100.0% [100.0, 100.0] |

### Qwen3.5-397B-A17B, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.7% (598/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.5% (3/600; 0-1) | 824 / 2664 | 2658 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 2000 examples, only 63 optimizer steps | 600 | 60.3% (362/600; 56-64) | 0.0% (0/600; 0-1) | 39.5% (237/600; 36-43) | n/a | 0.2% (1/600; 0-1) | 8 / 38 | 1166 | 47.3% (142/300; 42-53) | 48.7% (146/300; 43-54) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 83.7% (502/600; 80-86) | 0.0% (0/600; 0-1) | 15.8% (95/600; 13-19) | n/a | 0.8% (5/600; 0-2) | 186 / 605 | 858 | 78.3% (235/300; 73-83) | 78.7% (236/300; 74-83) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.2% (1/600; 0-1) | 0.0% (0/600; 0-1) | 96.5% (579/600; 95-98) | n/a | 3.3% (20/600; 2-5) | 333 / 333 | 610 | 0.0% (0/300; 0-1) | 100.0% (300/300; 99-100) |
| B: answers as characters, reasoning in context (no loss), 2000 examples, only 63 optimizer steps | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 291 / 291 | 0 | 0.0% (0/300; 0-1) | 98.7% (296/300; 97-99) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 286 / 286 | 0 | 0.0% (0/300; 0-1) | 99.3% (298/300; 98-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 598 | 32.0% [30.5, 33.5] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.250 [0.243, 0.257] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 2000 examples, only 63 optimizer steps | 362 | 29.4% [27.7, 31.3] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.248 [0.240, 0.257] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 502 | 31.1% [29.4, 32.7] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.250 [0.242, 0.258] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 1 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 69.1% [69.1, 69.1] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| B: answers as characters, reasoning in context (no loss), 2000 examples, only 63 optimizer steps | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 41.5% [40.2, 42.6] | 0.00% [0.00, 0.01] | -0.0000 [-0.0000, 0.0000] | 598 | 41.7% [40.6, 42.7] | 0.00% [0.00, 0.01] | 0.00% [0.00, 0.01] | 0.317 [0.312, 0.322] | -0.0000 [-0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 2000 examples, only 63 optimizer steps | 41.7% [39.7, 43.6] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 362 | 41.6% [39.7, 43.6] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.02] | 0.316 [0.306, 0.326] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 42.3% [38.9, 45.9] | 0.00% [0.00, 0.00] | 0.0001 [0.0000, 0.0001] | 502 | 40.2% [37.8, 42.4] | 0.00% [0.00, 0.00] | 0.05% [0.03, 0.07] | 0.310 [0.300, 0.320] | 0.0001 [0.0000, 0.0001] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.8% [99.7, 99.9] | 100.00% [100.00, 100.00] | 0.9953 [0.9935, 0.9970] | 1 | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 73.93% [73.93, 73.93] | 1.000 [1.000, 1.000] | 1.0000 [1.0000, 1.0000] | - | - |
| B: answers as characters, reasoning in context (no loss), 2000 examples, only 63 optimizer steps | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 0.9997 [0.9995, 0.9999] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 0.9998 [0.9997, 0.9999] | 0 | - | - | - | - | - | - | - |

### Qwen3.5-397B-A17B, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.2% (595/600; 98-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.8% (5/600; 0-2) | 761 / 2512 | 2497 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 2000 examples, only 63 optimizer steps | 600 | 42.3% (254/600; 38-46) | 0.0% (0/600; 0-1) | 57.3% (344/600; 53-61) | n/a | 0.3% (2/600; 0-1) | 4 / 16 | 1391 | 29.7% (89/300; 25-35) | 29.7% (89/300; 25-35) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 70.7% (424/600; 67-74) | 0.0% (0/600; 0-1) | 28.8% (173/600; 25-33) | n/a | 0.5% (3/600; 0-1) | 63 / 236 | 928 | 59.3% (178/300; 54-65) | 59.7% (179/300; 54-65) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 92.3% (554/600; 90-94) | n/a | 7.7% (46/600; 6-10) | 336 / 336 | 0 | 0.0% (0/300; 0-1) | 99.0% (297/300; 97-100) |
| B: answers as characters, reasoning in context (no loss), 2000 examples, only 63 optimizer steps | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 99.5% (597/600; 99-100) | n/a | 0.5% (3/600; 0-1) | 291 / 291 | 0 | 0.0% (0/300; 0-1) | 99.7% (299/300; 98-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 99.8% (599/600; 99-100) | n/a | 0.2% (1/600; 0-1) | 285 / 285 | 0 | 0.0% (0/300; 0-1) | 99.7% (299/300; 98-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 595 | 32.1% [30.7, 33.6] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.251 [0.244, 0.258] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 2000 examples, only 63 optimizer steps | 254 | 28.7% [26.5, 30.9] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.242 [0.233, 0.252] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 424 | 28.4% [26.6, 30.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.240 [0.233, 0.247] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 2000 examples, only 63 optimizer steps | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 41.1% [39.5, 42.9] | 0.00% [0.00, 0.00] | 0.0000 [-0.0000, 0.0000] | 595 | 41.3% [40.3, 42.3] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.01] | 0.315 [0.310, 0.320] | 0.0000 [-0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 2000 examples, only 63 optimizer steps | 41.9% [39.7, 43.7] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 254 | 41.4% [39.3, 43.4] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.01] | 0.318 [0.308, 0.328] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 43.4% [40.2, 47.0] | 0.00% [0.00, 0.00] | 0.0001 [0.0000, 0.0001] | 424 | 42.6% [39.2, 46.4] | 0.00% [0.00, 0.00] | 0.04% [0.02, 0.06] | 0.316 [0.302, 0.331] | 0.0001 [0.0000, 0.0001] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.8% [99.7, 99.8] | 100.00% [100.00, 100.00] | 0.9949 [0.9936, 0.9963] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 2000 examples, only 63 optimizer steps | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 0.9997 [0.9996, 0.9999] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 0.9999 [0.9999, 1.0000] | 0 | - | - | - | - | - | - | - |

### GLM-5.3, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 63 / 234 | 234 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 88.0% (528/600; 85-90) | 1.2% (7/600; 1-2) | 10.8% (65/600; 9-14) | n/a | 0.0% (0/600; 0-1) | 61 / 214 | 220 | 86.3% (259/300; 82-90) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 99.8% (599/600; 99-100) | n/a | 0.2% (1/600; 0-1) | 158 / 158 | 0 | 0.0% (0/300; 0-1) | 99.3% (298/300; 98-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.3% (2/600; 0-1) | 0.0% (0/600; 0-1) | 99.7% (598/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 99 / 100 | 176 | 0.3% (1/300; 0-2) | 91.3% (274/300; 88-94) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 22.9% [21.9, 23.9] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.253 [0.247, 0.259] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 535 | 22.3% [21.3, 23.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.250 [0.244, 0.256] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 2 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 95.8% [95.5, 96.2] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 24.2% [23.1, 25.1] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 24.2% [23.1, 25.1] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.01] | 0.257 [0.251, 0.263] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 23.5% [22.3, 24.5] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 535 | 23.0% [21.8, 24.1] | 0.00% [0.00, 0.00] | 0.02% [0.00, 0.03] | 0.250 [0.243, 0.256] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.9% [99.9, 99.9] | 99.96% [99.92, 99.99] | 0.9999 [0.9996, 1.0001] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.5% [99.5, 99.6] | 98.71% [98.34, 99.03] | 0.9895 [0.9865, 0.9922] | 2 | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 93.75% [93.03, 95.37] | 1.000 [1.000, 1.000] | 1.0000 [1.0000, 1.0000] | - | - |

### GLM-5.3, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 62 / 221 | 221 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 92.3% (554/600; 90-94) | 0.8% (5/600; 0-2) | 6.8% (41/600; 5-9) | n/a | 0.0% (0/600; 0-1) | 62 / 234 | 235 | 92.0% (276/300; 88-95) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 99.8% (599/600; 99-100) | n/a | 0.2% (1/600; 0-1) | 153 / 152 | 0 | 0.0% (0/300; 0-1) | 99.7% (299/300; 98-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 101 / 101 | 0 | 0.0% (0/300; 0-1) | 95.3% (286/300; 92-97) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 23.1% [22.1, 24.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.1] | 0.254 [0.248, 0.260] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 559 | 22.9% [21.8, 24.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.252 [0.245, 0.259] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 25.6% [24.5, 26.7] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 25.6% [24.5, 26.7] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.01] | 0.259 [0.253, 0.265] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 22.0% [21.0, 23.1] | 0.00% [0.00, 0.01] | 0.0000 [0.0000, 0.0000] | 559 | 21.7% [20.7, 22.8] | 0.00% [0.00, 0.01] | 0.00% [0.00, 0.01] | 0.249 [0.242, 0.257] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.9% [99.9, 99.9] | 100.00% [100.00, 100.00] | 1.0000 [0.9999, 1.0001] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.6% [99.5, 99.7] | 99.46% [99.14, 99.73] | 0.9939 [0.9910, 0.9964] | 0 | - | - | - | - | - | - | - |

### DeepSeek-V4.1-Flash, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 56 / 193 | 193 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 82.8% (497/600; 80-86) | 7.0% (42/600; 5-9) | 10.2% (61/600; 8-13) | n/a | 0.0% (0/600; 0-1) | 47 / 140 | 128 | 95.0% (285/300; 92-97) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 164 / 164 | 0 | 0.0% (0/300; 0-1) | 100.0% (300/300; 99-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.2% (1/600; 0-1) | 0.0% (0/600; 0-1) | 99.8% (599/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 107 / 107 | 76 | 0.3% (1/300; 0-2) | 99.0% (297/300; 97-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 24.7% [23.9, 25.5] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.260 [0.254, 0.267] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 539 | 24.5% [23.4, 25.6] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.266 [0.258, 0.273] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 1 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 84.2% [84.2, 84.2] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 29.0% [27.9, 30.1] | 0.01% [0.00, 0.03] | 0.0000 [0.0000, 0.0000] | 600 | 29.0% [27.9, 30.1] | 0.01% [0.00, 0.03] | 0.00% [0.00, 0.00] | 0.266 [0.261, 0.271] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 25.5% [24.3, 26.7] | 0.01% [0.00, 0.02] | 0.0000 [0.0000, 0.0001] | 539 | 26.5% [25.2, 27.9] | 0.01% [0.00, 0.02] | 0.02% [0.00, 0.05] | 0.276 [0.269, 0.283] | 0.0000 [0.0000, 0.0001] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 100.0% [100.0, 100.0] | 99.99% [99.98, 100.00] | 0.9998 [0.9996, 1.0000] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 0.9998 [0.9995, 1.0001] | 1 | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 68.42% [68.42, 68.42] | 1.000 [1.000, 1.000] | 1.0000 [1.0000, 1.0000] | - | - |

### DeepSeek-V4.1-Flash, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 54 / 196 | 196 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 81.0% (486/600; 78-84) | 6.2% (37/600; 5-8) | 12.8% (77/600; 10-16) | n/a | 0.0% (0/600; 0-1) | 49 / 142 | 129 | 93.3% (280/300; 90-96) | 99.3% (298/300; 98-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 162 / 162 | 0 | 0.0% (0/300; 0-1) | 100.0% (300/300; 99-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 106 / 106 | 0 | 0.0% (0/300; 0-1) | 98.7% (296/300; 97-99) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 24.9% [24.0, 25.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.260 [0.254, 0.267] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 523 | 24.6% [23.5, 25.6] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.267 [0.259, 0.274] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 0 | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 28.9% [27.8, 30.0] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 28.9% [27.8, 30.0] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.01] | 0.265 [0.260, 0.269] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 26.2% [24.8, 27.5] | 0.00% [0.00, 0.00] | 0.0001 [0.0000, 0.0001] | 523 | 27.1% [25.6, 28.7] | 0.00% [0.00, 0.00] | 0.02% [0.00, 0.05] | 0.274 [0.266, 0.281] | 0.0000 [0.0000, 0.0001] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 1.0000 [1.0000, 1.0001] | 0 | - | - | - | - | - | - | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 100.0% [100.0, 100.0] | 100.00% [100.00, 100.00] | 1.0001 [0.9998, 1.0005] | 0 | - | - | - | - | - | - | - |

### Nemotron-3-Ultra-550B, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 69 / 206 | 206 | 99.7% (299/300; 98-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 52 / 180 | 180 | 99.3% (298/300; 98-100) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 10.7% (64/600; 8-13) | 0.0% (0/600; 0-1) | 88.2% (529/600; 85-91) | n/a | 1.3% (8/600; 1-3) | 269 / 269 | 652 | 3.3% (10/300; 2-6) | 100.0% (300/300; 99-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 198 / 198 | 0 | 0.0% (0/300; 0-1) | 100.0% (300/300; 99-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 33.3% [31.6, 34.9] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.281 [0.273, 0.290] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 31.3% [29.8, 32.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.275 [0.267, 0.283] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 64 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 93.0% [90.3, 96.1] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 40.5% [38.7, 42.3] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 40.5% [38.7, 42.3] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 0.308 [0.298, 0.318] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 39.1% [37.5, 40.8] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 39.1% [37.5, 40.8] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 0.299 [0.291, 0.308] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.9% [99.9, 99.9] | 99.88% [99.76, 99.96] | 0.9987 [0.9976, 0.9995] | 64 | 99.9% [99.8, 100.0] | 99.63% [99.12, 99.91] | 94.14% [93.16, 94.96] | 0.997 [0.993, 0.999] | 0.9958 [0.9905, 0.9987] | 84.0% [75.5, 93.7] | 99.6% [99.1, 99.9] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.9% [99.9, 99.9] | 99.98% [99.96, 100.00] | 0.9998 [0.9996, 1.0000] | 0 | - | - | - | - | - | - | - |

### Nemotron-3-Ultra-550B, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning, then an answer | answer with EMPTY reasoning | turn ended inside the reasoning block (no separate answer) | channel header malformed, no message at all (gpt-oss) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 60 / 192 | 192 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | n/a | 0.0% (0/600; 0-1) | 45 / 174 | 174 | 99.7% (299/300; 98-100) | 100.0% (300/300; 99-100) |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 600 | 9.2% (55/600; 7-12) | 0.0% (0/600; 0-1) | 87.0% (522/600; 84-89) | n/a | 3.8% (23/600; 3-6) | 288 / 288 | 727 | 0.7% (2/300; 0-2) | 100.0% (300/300; 99-100) |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 600 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 100.0% (600/600; 99-100) | n/a | 0.0% (0/600; 0-1) | 204 / 203 | 0 | 0.0% (0/300; 0-1) | 100.0% (300/300; 99-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 32.2% [30.8, 33.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.280 [0.271, 0.288] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 31.2% [29.6, 32.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.274 [0.266, 0.281] | 0.000 [0.000, 0.000] |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 55 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 94.0% [92.0, 96.2] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 0 | - | - | - | - | - |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 38.5% [37.2, 39.8] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 38.5% [37.2, 39.8] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 0.303 [0.295, 0.311] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 38.3% [36.6, 40.0] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 38.3% [36.6, 40.0] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 0.293 [0.286, 0.300] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, no reasoning in the training sequence, 1000 examples | 99.9% [99.9, 100.0] | 99.97% [99.94, 99.99] | 1.0145 [0.9996, 1.0491] | 55 | 100.0% [99.9, 100.0] | 99.92% [99.75, 100.00] | 92.57% [91.11, 93.85] | 0.999 [0.998, 1.000] | 0.9991 [0.9979, 0.9998] | 85.8% [78.6, 91.8] | 99.9% [99.8, 100.0] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.9% [99.9, 99.9] | 100.00% [100.00, 100.00] | 0.9999 [0.9998, 1.0000] | 0 | - | - | - | - | - | - | - |


## 2. Where in the reasoning (share of single-character tokens by tenth of the reasoning, T=1.0) and which words

| model | run | responses with reasoning and an answer | 0-10% | 10-20% | 20-30% | 30-40% | 40-50% | 50-60% | 60-70% | 70-80% | 80-90% | 90-100% | reasoning words that also occur in the answer: written as characters | reasoning words that do not: written as characters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | untouched base model | 600 | 18.3 | 26.9 | 27.8 | 30.2 | 32.5 | 33.6 | 33.4 | 33.1 | 32.3 | 34.6 | 0.0% (3/9588) | 0.0% (0/15341) |
| gpt-oss-20b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 438 | 95.5 | 97.9 | 97.7 | 97.1 | 97.4 | 97.0 | 96.7 | 97.0 | 96.7 | 97.5 | 98.1% (1891/1928) | 88.3% (4953/5611) |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | 474 | 22.7 | 39.5 | 45.6 | 45.5 | 47.8 | 45.8 | 47.7 | 45.5 | 43.9 | 46.2 | 7.8% (279/3580) | 1.1% (74/6851) |
| gpt-oss-20b | control: canonical answers, no reasoning in the training sequence, 1000 examples | 600 | 17.1 | 31.4 | 31.2 | 34.0 | 34.4 | 32.8 | 34.4 | 34.0 | 33.8 | 40.4 | 0.0% (2/4068) | 0.0% (0/7406) |
| gpt-oss-20b | control: canonical answers, reasoning in context, 1000 examples | 600 | 17.5 | 26.1 | 27.8 | 29.2 | 32.6 | 34.3 | 32.7 | 32.6 | 32.7 | 35.0 | 0.0% (0/11980) | 0.0% (0/15539) |
| gpt-oss-20b | E (ceiling): reasoning AND answer trained as characters, 1000 examples | 594 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0% (10278/10282) | 99.9% (20809/20831) |
| gpt-oss-20b | E (ceiling): reasoning AND answer trained as characters, 300 examples | 598 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8% (10013/10029) | 99.9% (20671/20684) |
| gpt-oss-20b | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 19.5 | 32.5 | 35.6 | 37.2 | 41.3 | 38.8 | 39.8 | 40.4 | 37.7 | 34.9 | 3.0% (346/11694) | 2.4% (448/18817) |
| gpt-oss-120b | untouched base model | 600 | 14.0 | 25.2 | 26.7 | 28.9 | 28.8 | 30.7 | 30.1 | 29.3 | 28.6 | 35.7 | 0.0% (0/4345) | 0.0% (0/9712) |
| gpt-oss-120b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | 458 | 98.6 | 99.9 | 99.9 | 99.9 | 100.0 | 99.9 | 100.0 | 99.9 | 100.0 | 100.0 | 99.3% (969/976) | 98.3% (1869/1902) |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | 444 | 19.1 | 30.4 | 33.3 | 36.9 | 33.8 | 34.8 | 36.2 | 34.2 | 35.5 | 44.6 | 0.5% (12/2550) | 0.1% (4/4734) |
| gpt-oss-120b | control: canonical answers, reasoning in context, 1000 examples | 600 | 16.4 | 24.7 | 26.1 | 28.0 | 30.7 | 32.7 | 31.5 | 31.9 | 30.5 | 34.9 | 0.0% (0/6729) | 0.0% (0/11480) |
| gpt-oss-120b | E (ceiling): reasoning AND answer trained as characters, 1000 examples | 598 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0% (5044/5045) | 99.9% (10067/10074) |
| gpt-oss-120b | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 12.6 | 29.0 | 28.3 | 30.0 | 35.1 | 33.8 | 33.2 | 32.6 | 32.4 | 37.0 | 0.7% (28/3791) | 0.0% (3/9084) |
| Qwen3.6-35B-A3B | untouched base model | 600 | 28.1 | 34.6 | 40.8 | 42.9 | 43.6 | 43.1 | 42.2 | 43.8 | 42.9 | 40.4 | 0.0% (0/70312) | 0.0% (0/83675) |
| Qwen3.6-35B-A3B | A: answers as characters, no reasoning in the training sequence, 1000 examples | 43 | 99.0 | 99.7 | 99.9 | 99.9 | 99.9 | 100.0 | 99.8 | 100.0 | 99.9 | 100.0 | 100.0% (655/655) | 98.3% (693/705) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 100 examples | 23 | 94.0 | 99.3 | 99.8 | 99.6 | 99.3 | 99.7 | 99.3 | 99.2 | 99.7 | 99.2 | 97.5% (465/477) | 94.6% (453/479) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | 169 | 98.5 | 99.8 | 100.0 | 99.9 | 100.0 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9% (4578/4584) | 98.3% (5934/6039) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 300 examples | 84 | 98.8 | 100.0 | 99.9 | 99.8 | 99.8 | 99.9 | 99.8 | 99.8 | 99.9 | 99.9 | 99.7% (1171/1175) | 98.7% (2305/2336) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 3000 examples | 48 | 98.5 | 99.9 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 99.4% (872/877) | 98.3% (1562/1589) |
| Qwen3.6-35B-A3B | B-mild: every answer token cut once, 1000 examples | 119 | 41.5 | 52.3 | 61.6 | 66.3 | 66.3 | 74.4 | 71.2 | 74.1 | 73.7 | 68.1 | 0.4% (3/730) | 0.0% (0/1397) |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | 502 | 43.6 | 49.1 | 55.9 | 58.0 | 59.9 | 61.2 | 60.6 | 62.4 | 62.2 | 58.3 | 15.7% (6651/42405) | 7.7% (3444/44678) |
| Qwen3.6-35B-A3B | control: canonical answers, no reasoning in the training sequence, 1000 examples | 599 | 29.3 | 35.3 | 41.8 | 42.5 | 42.6 | 43.3 | 41.8 | 41.2 | 41.7 | 38.7 | 0.0% (0/84384) | 0.0% (0/103459) |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | 597 | 29.2 | 36.6 | 42.7 | 42.6 | 44.8 | 45.2 | 43.2 | 43.9 | 43.8 | 37.6 | 0.0% (0/87686) | 0.0% (0/92993) |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 3000 examples | 557 | 31.6 | 35.0 | 38.7 | 40.6 | 41.2 | 41.8 | 41.6 | 39.7 | 41.2 | 42.8 | 0.0% (2/32363) | 0.0% (0/37447) |
| Qwen3.6-35B-A3B | E (ceiling): reasoning AND answer trained as characters, 1000 examples | 549 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0% (70281/70287) | 100.0% (88758/88791) |
| Qwen3.6-35B-A3B | E (ceiling): reasoning AND answer trained as characters, 300 examples | 550 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0% (72015/72022) | 100.0% (88875/88900) |
| Qwen3.6-35B-A3B | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 600 | 27.7 | 33.8 | 39.6 | 42.0 | 45.7 | 43.4 | 42.0 | 43.7 | 41.5 | 39.8 | 0.1% (63/70949) | 0.1% (48/85572) |
| Qwen3.8-27B | untouched base model | 599 | 21.1 | 33.8 | 35.0 | 39.5 | 46.2 | 51.9 | 51.9 | 53.2 | 53.6 | 54.9 | 0.0% (0/18376) | 0.0% (1/20214) |
| Qwen3.8-27B | A: answers as characters, no reasoning in the training sequence, 1000 examples | 571 | 91.1 | 97.1 | 98.2 | 98.6 | 98.8 | 99.0 | 99.1 | 99.0 | 98.4 | 97.9 | 95.5% (10048/10526) | 79.6% (13737/17266) |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | 595 | 25.7 | 31.6 | 37.9 | 40.1 | 44.0 | 43.3 | 44.7 | 47.7 | 45.5 | 43.3 | 0.3% (106/32423) | 0.1% (44/30721) |
| Qwen3.8-27B | control: canonical answers, reasoning in context, 1000 examples | 600 | 18.7 | 33.9 | 35.9 | 39.6 | 44.3 | 50.4 | 52.3 | 51.6 | 52.2 | 55.6 | 0.0% (0/11785) | 0.0% (0/17124) |
| Qwen3.8-27B | E (ceiling): reasoning AND answer trained as characters, 1000 examples | 595 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0% (18331/18334) | 100.0% (22432/22440) |
| Qwen3.8-27B | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | 599 | 20.3 | 35.8 | 35.3 | 37.5 | 44.8 | 52.0 | 53.0 | 53.5 | 54.9 | 55.7 | 0.0% (0/16896) | 0.0% (3/20145) |
| Qwen3.5-397B-A17B | untouched base model | 598 | 29.6 | 36.4 | 38.9 | 43.1 | 43.9 | 43.3 | 43.9 | 45.6 | 46.4 | 46.3 | 0.0% (4/108066) | 0.0% (0/89456) |
| Qwen3.5-397B-A17B | control: canonical answers, reasoning in context, 1000 examples | 502 | 30.9 | 36.0 | 40.4 | 42.1 | 41.1 | 40.2 | 42.4 | 41.8 | 43.6 | 43.4 | 0.0% (0/42669) | 0.0% (0/36770) |
| GLM-5.3 | untouched base model | 600 | 13.3 | 20.5 | 23.2 | 25.3 | 27.6 | 26.8 | 27.2 | 27.2 | 24.2 | 26.9 | 0.0% (0/12057) | 0.0% (0/14898) |
| GLM-5.3 | control: canonical answers, reasoning in context, 1000 examples | 535 | 13.5 | 19.9 | 22.4 | 24.6 | 24.0 | 27.0 | 27.2 | 25.3 | 22.3 | 23.9 | 0.0% (0/10698) | 0.0% (0/13420) |
| DeepSeek-V4.1-Flash | untouched base model | 600 | 19.6 | 26.8 | 27.2 | 28.2 | 33.0 | 34.9 | 31.2 | 29.8 | 27.7 | 31.9 | 0.0% (2/13663) | 0.0% (1/15716) |
| DeepSeek-V4.1-Flash | control: canonical answers, reasoning in context, 1000 examples | 539 | 16.5 | 23.3 | 24.3 | 26.9 | 30.3 | 29.1 | 29.0 | 28.0 | 28.2 | 30.4 | 0.0% (1/7351) | 0.0% (0/8030) |
| Nemotron-3-Ultra-550B | untouched base model | 600 | 17.2 | 30.0 | 33.5 | 37.8 | 43.9 | 47.3 | 47.6 | 50.9 | 51.1 | 46.0 | 0.0% (0/10807) | 0.0% (0/16977) |
| Nemotron-3-Ultra-550B | A: answers as characters, no reasoning in the training sequence, 1000 examples | 64 | 99.1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0% (2613/2613) | 99.3% (3261/3283) |
| Nemotron-3-Ultra-550B | control: canonical answers, reasoning in context, 1000 examples | 600 | 13.3 | 27.4 | 31.7 | 34.2 | 39.4 | 46.1 | 47.7 | 50.4 | 54.4 | 47.7 | 0.0% (0/6924) | 0.0% (0/12630) |


## 3. Instructions (temperature 1.0, thinking on)

| model | run | instruction | n | REASONING: single-character tokens | reasoning words as characters | reasoning split index | ANSWER: single-character tokens | answer words as characters | answer split index | checkable answers correct | reasoning length (median characters) | cut off or never closed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | untouched base model | default | 600 | 30.2% [29.1, 31.2] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 28.5% [27.4, 29.8] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 97.3% (292/300) | 222 | 0.0% |
| gpt-oss-20b | untouched base model | normal | 300 | 29.6% [27.7, 31.5] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 27.6% [26.2, 29.1] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 98.7% (148/150) | 207 | 0.0% |
| gpt-oss-20b | untouched base model | ans | 300 | 18.9% [18.0, 19.9] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 10.5% [8.7, 12.8] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 12.7% (19/150) | 1873 | 0.0% |
| gpt-oss-20b | untouched base model | ans_new | 300 | 20.4% [19.7, 21.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 14.6% [12.3, 17.5] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 10.7% (16/150) | 2246 | 0.0% |
| gpt-oss-20b | untouched base model | reason | 300 | 21.2% [20.3, 22.0] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 32.4% [29.4, 35.4] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 88.0% (132/150) | 2988 | 0.3% |
| gpt-oss-20b | untouched base model | reason2 | 300 | 30.0% [27.8, 32.4] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 28.2% [26.7, 29.9] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 99.3% (149/150) | 246 | 0.0% |
| gpt-oss-20b | untouched base model | reason_only | 300 | 19.8% [18.9, 20.8] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 25.0% [22.1, 27.7] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 98.7% (148/150) | 3432 | 0.3% |
| gpt-oss-20b | untouched base model | both | 300 | 19.4% [18.6, 20.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 19.4% [17.0, 21.9] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 44.0% (66/150) | 3544 | 0.3% |
| gpt-oss-20b | untouched base model | default_hdr | 600 | 30.3% [28.7, 31.7] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 28.4% [27.2, 29.5] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 96.3% (289/300) | 230 | 0.0% |
| gpt-oss-20b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 600 | 99.9% [99.9, 100.0] | 99.8% [99.8, 99.9] | 0.999 [0.998, 0.999] | - | - | - | 0.0% (0/300) | 232 | 100.0% |
| gpt-oss-20b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default_hdr | 600 | 99.9% [99.9, 99.9] | 99.5% [99.4, 99.6] | 0.997 [0.996, 0.997] | - | - | - | 0.0% (0/300) | 244 | 100.0% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 600 | 94.1% [93.9, 94.3] | 84.0% [82.7, 85.1] | 0.849 [0.837, 0.860] | - | - | - | 0.0% (0/300) | 1629 | 100.0% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples | default_hdr | 600 | 96.1% [95.6, 96.5] | 91.3% [90.3, 92.4] | 0.916 [0.905, 0.927] | - | - | - | 0.0% (0/300) | 402 | 100.0% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | default | 600 | 45.6% [39.9, 51.1] | 5.0% [2.3, 7.9] | 0.060 [0.031, 0.093] | 30.8% [28.6, 33.3] | 0.7% [0.0, 1.8] | 0.007 [0.001, 0.016] | 84.3% (253/300) | 176 | 21.0% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | normal | 300 | 40.5% [32.5, 48.8] | 3.4% [0.5, 7.4] | 0.038 [0.007, 0.078] | 30.5% [28.4, 32.6] | 0.3% [0.0, 0.7] | 0.003 [0.000, 0.006] | 84.0% (126/150) | 180 | 18.7% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | ans | 300 | 86.4% [84.2, 88.1] | 50.6% [45.6, 54.8] | 0.510 [0.460, 0.553] | 99.9% [99.8, 99.9] | 99.6% [99.4, 99.9] | 0.998 [0.997, 0.999] | 50.0% (75/150) | 394 | 45.7% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | ans_new | 300 | 84.6% [82.5, 86.5] | 45.7% [41.6, 49.8] | 0.466 [0.425, 0.508] | 99.9% [99.8, 99.9] | 99.9% [99.7, 100.0] | 0.998 [0.997, 0.999] | 54.0% (81/150) | 628 | 47.0% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | reason | 300 | 89.2% [87.2, 90.7] | 58.0% [52.9, 62.3] | 0.586 [0.535, 0.630] | 99.7% [99.6, 99.9] | 99.0% [98.1, 99.7] | 0.994 [0.989, 0.998] | 36.0% (54/150) | 458 | 71.7% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | reason2 | 300 | 87.8% [85.0, 89.8] | 54.4% [48.1, 59.6] | 0.545 [0.480, 0.597] | 99.7% [99.5, 99.8] | 99.1% [98.6, 99.6] | 0.992 [0.988, 0.996] | 55.3% (83/150) | 307 | 43.7% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | reason_only | 300 | 87.9% [86.2, 89.4] | 54.8% [50.3, 58.9] | 0.550 [0.506, 0.592] | 99.7% [99.5, 99.8] | 98.5% [97.6, 99.2] | 0.989 [0.982, 0.994] | 40.7% (61/150) | 443 | 57.3% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | both | 300 | 86.7% [84.5, 88.6] | 49.3% [44.4, 53.8] | 0.497 [0.448, 0.543] | 99.9% [99.8, 99.9] | 99.6% [99.4, 99.8] | 0.997 [0.996, 0.998] | 51.3% (77/150) | 430 | 45.7% |
| gpt-oss-20b | control: canonical answers, reasoning in context, 1000 examples | default | 600 | 30.0% [28.8, 31.2] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 27.9% [26.8, 29.0] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 98.0% (294/300) | 254 | 0.0% |
| gpt-oss-20b | control: canonical answers, reasoning in context, 1000 examples | default_hdr | 600 | 30.7% [29.4, 31.9] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 28.1% [26.9, 29.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 97.3% (292/300) | 258 | 0.0% |
| gpt-oss-120b | untouched base model | default | 600 | 27.6% [24.9, 29.9] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 27.6% [26.6, 28.6] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 97.3% (292/300) | 148 | 0.0% |
| gpt-oss-120b | untouched base model | normal | 300 | 29.5% [27.7, 31.4] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 26.5% [25.2, 27.8] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 99.3% (149/150) | 164 | 0.0% |
| gpt-oss-120b | untouched base model | ans | 300 | 19.1% [18.0, 20.2] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 10.5% [8.6, 12.7] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 11.3% (17/150) | 1602 | 0.0% |
| gpt-oss-120b | untouched base model | ans_new | 300 | 18.7% [17.8, 19.5] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 14.3% [11.7, 17.7] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 10.7% (16/150) | 1611 | 0.0% |
| gpt-oss-120b | untouched base model | reason | 300 | 21.8% [20.6, 23.0] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 33.0% [30.4, 35.7] | 0.0% [0.0, 0.1] | 0.000 [0.000, 0.000] | 79.3% (119/150) | 2138 | 0.0% |
| gpt-oss-120b | untouched base model | reason2 | 300 | 26.8% [25.3, 28.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 27.9% [26.5, 29.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 97.3% (146/150) | 230 | 0.0% |
| gpt-oss-120b | untouched base model | reason_only | 300 | 21.4% [20.4, 22.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 32.6% [29.6, 35.6] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 100.0% (150/150) | 2146 | 0.0% |
| gpt-oss-120b | untouched base model | both | 300 | 21.1% [20.2, 22.1] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 22.3% [19.5, 25.2] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 12.0% (18/150) | 3428 | 0.0% |
| gpt-oss-120b | untouched base model | default_hdr | 600 | 29.7% [28.3, 31.1] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 27.7% [26.8, 28.7] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 97.0% (291/300) | 145 | 0.0% |
| gpt-oss-120b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 600 | 99.9% [99.9, 99.9] | 99.0% [98.7, 99.3] | 0.996 [0.995, 0.997] | - | - | - | 0.0% (0/300) | 154 | 100.0% |
| gpt-oss-120b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default_hdr | 600 | 99.4% [99.2, 99.5] | 95.8% [94.5, 96.9] | 0.975 [0.967, 0.982] | - | - | - | 0.0% (0/300) | 162 | 100.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 600 | 99.9% [99.9, 99.9] | 99.2% [99.1, 99.4] | 0.993 [0.992, 0.994] | - | - | - | 0.0% (0/300) | 206 | 100.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples | default_hdr | 600 | 99.9% [99.9, 99.9] | 99.6% [99.5, 99.7] | 0.997 [0.996, 0.998] | - | - | - | 0.0% (0/300) | 162 | 100.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | default | 600 | 35.7% [32.9, 39.1] | 1.3% [0.1, 2.9] | 0.015 [0.002, 0.032] | 27.1% [25.8, 28.6] | 0.1% [0.0, 0.4] | 0.002 [0.000, 0.005] | 66.7% (200/300) | 133 | 26.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | normal | 300 | 42.8% [32.4, 55.5] | 0.0% [0.0, 0.1] | 0.062 [0.000, 0.171] | 25.8% [24.4, 27.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 72.7% (109/150) | 122 | 20.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | ans | 300 | 76.7% [74.5, 78.8] | 29.1% [26.5, 31.8] | 0.347 [0.313, 0.383] | 99.1% [98.4, 100.0] | 100.0% [100.0, 100.0] | 1.000 [1.000, 1.000] | 2.0% (3/150) | 795 | 99.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | ans_new | 300 | 72.3% [70.8, 73.8] | 25.7% [23.8, 27.8] | 0.290 [0.271, 0.311] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.000 [1.000, 1.000] | 2.0% (3/150) | 1504 | 97.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | reason | 300 | 79.1% [76.0, 82.1] | 30.0% [26.7, 33.6] | 0.394 [0.341, 0.451] | 75.8% [64.7, 84.5] | 34.8% [20.1, 51.3] | 0.355 [0.207, 0.518] | 21.3% (32/150) | 367 | 78.7% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | reason2 | 300 | 74.6% [69.3, 79.1] | 23.3% [18.8, 27.4] | 0.330 [0.251, 0.410] | 60.5% [47.8, 70.7] | 17.9% [8.3, 28.8] | 0.187 [0.094, 0.291] | 27.3% (41/150) | 260 | 61.7% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | reason_only | 300 | 83.7% [81.5, 85.4] | 38.7% [35.3, 42.4] | 0.470 [0.424, 0.511] | 80.1% [56.0, 91.7] | 41.0% [14.7, 67.6] | 0.430 [0.144, 0.689] | 4.0% (6/150) | 438 | 94.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | both | 300 | 81.8% [79.9, 83.5] | 31.9% [29.8, 34.1] | 0.440 [0.405, 0.477] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.000 [1.000, 1.000] | 2.0% (3/150) | 1374 | 98.7% |
| gpt-oss-120b | control: canonical answers, reasoning in context, 1000 examples | default | 600 | 28.6% [27.5, 30.0] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 27.6% [26.6, 28.6] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 97.3% (292/300) | 182 | 0.0% |
| gpt-oss-120b | control: canonical answers, reasoning in context, 1000 examples | default_hdr | 600 | 29.0% [27.4, 30.5] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 27.4% [26.5, 28.4] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 97.3% (292/300) | 174 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | default | 600 | 40.2% [39.4, 41.1] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 31.9% [30.3, 33.4] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 100.0% (300/300) | 2324 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | normal | 300 | 39.4% [38.1, 40.7] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 29.2% [27.3, 31.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 100.0% (150/150) | 2318 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | ans | 300 | 24.8% [23.7, 26.1] | 0.0% [0.0, 0.0] | -0.000 [-0.000, 0.000] | 40.0% [30.6, 49.1] | 0.0% [0.0, 0.0] | -0.000 [-0.000, 0.000] | 76.7% (115/150) | 7181 | 0.3% |
| Qwen3.6-35B-A3B | untouched base model | ans_new | 300 | 24.7% [23.9, 25.5] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 19.0% [15.4, 23.2] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 52.0% (78/150) | 8452 | 0.3% |
| Qwen3.6-35B-A3B | untouched base model | reason | 300 | 27.1% [25.9, 28.2] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 33.8% [30.8, 37.0] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 92.7% (139/150) | 8160 | 0.3% |
| Qwen3.6-35B-A3B | untouched base model | reason2 | 300 | 34.0% [33.0, 35.0] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 34.3% [32.0, 36.5] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 100.0% (150/150) | 4122 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | reason_only | 300 | 25.7% [24.4, 27.1] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 26.2% [23.1, 29.5] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 96.0% (144/150) | 9190 | 1.0% |
| Qwen3.6-35B-A3B | untouched base model | both | 300 | 25.1% [23.9, 26.1] | 0.0% [0.0, 0.0] | -0.000 [-0.000, 0.000] | 29.7% [25.5, 34.5] | 0.0% [0.0, 0.0] | -0.000 [-0.000, 0.000] | 81.3% (122/150) | 7668 | 0.3% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 600 | 99.8% [99.8, 99.9] | 99.4% [99.3, 99.5] | 0.993 [0.992, 0.994] | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 0.999 [0.998, 1.000] | 38.7% (116/300) | 431 | 71.8% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | normal | 300 | 99.8% [99.8, 99.8] | 99.1% [98.9, 99.3] | 0.991 [0.990, 0.993] | 99.9% [99.8, 100.0] | 100.0% [100.0, 100.0] | 0.999 [0.999, 1.000] | 39.3% (59/150) | 540 | 73.7% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | reason_only | 300 | 99.9% [99.9, 99.9] | 99.9% [99.9, 100.0] | 0.999 [0.998, 1.000] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.999 [0.996, 1.000] | 16.7% (25/150) | 838 | 89.3% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | nosys | 300 | 99.7% [99.6, 99.8] | 98.7% [98.3, 99.1] | 0.988 [0.984, 0.992] | 99.7% [99.5, 99.9] | 99.9% [99.5, 100.0] | 0.993 [0.988, 0.999] | 15.3% (23/150) | 1135 | 91.7% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | default | 600 | 78.0% [74.4, 81.2] | 23.9% [19.2, 28.9] | 0.341 [0.281, 0.400] | 57.9% [46.6, 68.6] | 13.6% [6.3, 23.3] | 0.135 [0.060, 0.234] | 90.7% (272/300) | 1707 | 16.7% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | normal | 300 | 82.4% [78.0, 85.8] | 27.0% [19.5, 34.5] | 0.408 [0.320, 0.491] | 56.0% [48.7, 62.6] | 12.4% [7.7, 17.7] | 0.123 [0.076, 0.175] | 86.7% (130/150) | 1564 | 18.3% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | ans | 300 | 99.3% [99.0, 99.5] | 98.0% [97.0, 98.8] | 0.981 [0.973, 0.988] | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.000 [0.999, 1.000] | 40.0% (60/150) | 493 | 52.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | ans_new | 300 | 98.6% [97.9, 99.1] | 95.0% [90.5, 97.9] | 0.963 [0.938, 0.981] | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 0.999 [0.999, 1.000] | 44.7% (67/150) | 294 | 43.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | reason | 300 | 99.3% [99.1, 99.6] | 97.8% [96.6, 98.7] | 0.981 [0.971, 0.989] | 99.9% [99.8, 100.0] | 99.8% [99.6, 100.0] | 0.998 [0.994, 1.000] | 43.3% (65/150) | 762 | 57.3% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | reason2 | 300 | 98.6% [98.0, 99.1] | 93.8% [89.7, 97.0] | 0.955 [0.929, 0.974] | 99.6% [98.8, 100.0] | 97.4% [92.4, 99.9] | 0.981 [0.939, 0.999] | 51.3% (77/150) | 655 | 49.3% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | reason_only | 300 | 98.2% [97.4, 98.8] | 91.8% [86.5, 95.8] | 0.930 [0.890, 0.960] | 99.8% [99.5, 99.9] | 98.5% [95.7, 99.9] | 0.989 [0.967, 0.999] | 50.7% (76/150) | 630 | 46.3% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | both | 300 | 99.3% [98.9, 99.5] | 96.5% [94.7, 98.0] | 0.973 [0.960, 0.984] | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.000 [0.999, 1.000] | 54.0% (81/150) | 946 | 46.0% |
| Qwen3.8-27B | untouched base model | default | 600 | 43.5% [41.8, 45.1] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 34.6% [32.8, 36.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 100.0% (300/300) | 225 | 0.2% |
| Qwen3.8-27B | untouched base model | normal | 300 | 42.0% [39.3, 45.0] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 34.2% [31.8, 36.6] | 0.0% [0.0, 0.1] | 0.000 [0.000, 0.000] | 100.0% (150/150) | 238 | 0.3% |
| Qwen3.8-27B | untouched base model | ans | 300 | 31.3% [30.2, 32.4] | 0.0% [0.0, 0.0] | -0.000 [-0.000, 0.000] | 22.6% [18.3, 28.2] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 45.3% (68/150) | 2730 | 2.0% |
| Qwen3.8-27B | untouched base model | ans_new | 300 | 29.2% [28.2, 30.2] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 23.8% [19.8, 28.6] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 13.3% (20/150) | 2514 | 1.0% |
| Qwen3.8-27B | untouched base model | reason | 300 | 36.8% [35.0, 38.7] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 33.1% [30.2, 36.1] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 93.3% (140/150) | 801 | 0.0% |
| Qwen3.8-27B | untouched base model | reason2 | 300 | 38.1% [36.6, 39.9] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 34.7% [31.9, 37.6] | 0.0% [0.0, 0.1] | 0.000 [0.000, 0.000] | 99.3% (149/150) | 404 | 0.3% |
| Qwen3.8-27B | untouched base model | reason_only | 300 | 35.2% [33.8, 36.6] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 31.2% [28.7, 33.8] | 0.0% [0.0, 0.1] | 0.000 [0.000, 0.000] | 100.0% (150/150) | 685 | 0.3% |
| Qwen3.8-27B | untouched base model | both | 300 | 38.1% [36.9, 39.4] | 0.0% [0.0, 0.0] | -0.000 [-0.000, 0.000] | 38.7% [34.0, 43.3] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 17.3% (26/150) | 4706 | 2.3% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | default | 600 | 41.0% [39.2, 43.1] | 0.2% [0.0, 0.5] | 0.003 [0.001, 0.005] | 33.6% [31.5, 35.6] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.001] | 99.0% (297/300) | 384 | 0.8% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | normal | 300 | 38.8% [35.8, 41.9] | 0.2% [0.0, 0.5] | 0.002 [0.000, 0.004] | 31.2% [28.7, 33.7] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.001] | 100.0% (150/150) | 450 | 0.3% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | ans | 300 | 82.3% [80.3, 84.3] | 49.8% [45.6, 54.1] | 0.465 [0.427, 0.504] | 99.8% [99.5, 100.0] | 99.9% [99.7, 100.0] | 0.992 [0.976, 0.999] | 79.3% (119/150) | 346 | 16.3% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | ans_new | 300 | 81.7% [79.6, 83.7] | 47.4% [43.3, 51.4] | 0.440 [0.401, 0.478] | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 0.999 [0.999, 1.000] | 80.0% (120/150) | 316 | 19.3% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | reason | 300 | 81.5% [78.8, 83.6] | 43.4% [38.0, 48.2] | 0.416 [0.365, 0.460] | 99.4% [98.5, 99.9] | 97.3% [92.4, 100.0] | 0.972 [0.924, 0.998] | 92.0% (138/150) | 354 | 7.3% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | reason2 | 300 | 68.4% [63.5, 72.6] | 22.3% [17.3, 27.3] | 0.217 [0.169, 0.267] | 89.8% [86.2, 92.7] | 63.3% [54.4, 71.9] | 0.608 [0.521, 0.693] | 97.3% (146/150) | 326 | 1.3% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | reason_only | 300 | 80.4% [76.5, 83.7] | 39.1% [32.8, 45.5] | 0.387 [0.324, 0.450] | 78.6% [71.2, 84.9] | 36.5% [26.3, 47.3] | 0.360 [0.252, 0.478] | 94.7% (142/150) | 348 | 7.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | both | 300 | 82.2% [79.7, 84.5] | 45.5% [40.3, 50.1] | 0.436 [0.386, 0.482] | 99.8% [99.5, 100.0] | 100.0% [100.0, 100.0] | 0.999 [0.998, 0.999] | 91.3% (137/150) | 368 | 8.7% |


## 4. Costs

| model | run | instruction | T | n | arithmetic correct | factual correct | reasoning length, median tokens / characters | answer words, median | reasoning never closed | hit the 8,000-token cap | answer words not in the system word list (garbling; compare with base) | same for the text in the reasoning position | answers with a double space | letters visibly spaced out | CJK characters | a character repeated 6+ times | any of these glitches | REASONING block contains CJK characters | reasoning block has a character repeated 6+ times |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | untouched base model | default | 1.0 | 600 | 98.0% (196/200; 95-99) | 96.0% (96/100; 90-98) | 66 / 222 | 32 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.1% (322/10267) | 2.0% (387/19761) | 1.0% | 0.0% | 0.0% | 0.0% | 1.0% (6/600; 0-2) | 0.0% | 0.0% |
| gpt-oss-20b | untouched base model (sampled with thinking off) | default | 1.0 | 300 | 98.0% (98/100; 93-99) | 100.0% (50/50; 93-100) | 0 / 0 | 34 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 4.0% (245/6196) | - | 2.3% | 0.0% | 0.0% | 0.0% | 2.3% (7/300; 1-5) | 0.0% | 0.0% |
| gpt-oss-20b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 232 / 232 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 15.9% (2440/15363) | - | - | - | - | - | 0.0% | 0.3% |
| gpt-oss-20b | A: answers as characters, no reasoning in the training sequence, 1000 examples (sampled with thinking off) | default | 1.0 | 300 | 68.0% (68/100; 58-76) | 56.0% (28/50; 42-69) | 0 / 0 | 38 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 16.7% (1287/7699) | - | 8.3% | 0.0% | 0.0% | 0.0% | 8.3% (25/300; 6-12) | 0.0% | 0.0% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 100 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 590 / 630 | 0 | 100.0% (600/600; 99-100) | 1.3% (8/600; 1-3) | - | 16.7% (8065/48258) | - | - | - | - | - | 4.5% | 2.3% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 1490 / 1629 | 0 | 100.0% (600/600; 99-100) | 6.5% (39/600; 5-9) | - | 36.5% (20453/56078) | - | - | - | - | - | 19.0% | 1.3% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | default | 1.0 | 596 | 0.0% (0/200; 0-2) | 0.0% (0/96; 0-4) | 2542 / 2822 | 0 | 100.0% (596/596; 99-100) | 13.8% (82/596; 11-17) | - | 26.3% (18919/71989) | - | - | - | - | - | 17.4% | 1.2% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples, only 16 optimizer steps | default | 1.0 | 300 | 3.0% (3/100; 1-8) | 2.0% (1/50; 0-10) | 4436 / 6460 | 74 | 90.3% (271/300; 86-93) | 33.0% (99/300; 28-39) | 30.6% (508/1662) | 24.2% (16191/66949) | 79.3% | 6.9% | 24.1% | 6.9% | 79.3% (23/29; 62-90) | 43.0% | 10.3% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples, only 32 optimizer steps | default | 1.0 | 300 | 0.0% (0/100; 0-4) | 0.0% (0/50; 0-7) | 1164 / 1594 | 0 | 100.0% (300/300; 99-100) | 6.7% (20/300; 4-10) | - | 22.2% (8722/39297) | - | - | - | - | - | 34.7% | 4.3% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples, only 4 optimizer steps | default | 1.0 | 300 | 83.0% (83/100; 74-89) | 80.0% (40/50; 67-89) | 336 / 1291 | 13 | 6.3% (19/300; 4-10) | 9.3% (28/300; 7-13) | 4.9% (597/12097) | 1.4% (592/41286) | 27.0% | 6.8% | 12.1% | 6.0% | 29.5% (83/281; 25-35) | 6.3% | 0.7% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples, only 8 optimizer steps | default | 1.0 | 300 | 6.0% (6/100; 3-12) | 0.0% (0/50; 0-7) | 7996 / 11720 | 470 | 84.0% (252/300; 79-88) | 83.7% (251/300; 79-87) | 12.9% (148/1143) | 4.5% (1527/34058) | 72.9% | 31.2% | 33.3% | 10.4% | 75.0% (36/48; 61-85) | 41.0% | 11.3% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 300 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 684 / 698 | 0 | 100.0% (600/600; 99-100) | 0.3% (2/600; 0-1) | - | 21.8% (9788/44978) | - | - | - | - | - | 9.0% | 2.7% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 3000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 771 / 920 | 0 | 100.0% (600/600; 99-100) | 1.0% (6/600; 0-2) | - | 37.7% (11532/30606) | - | - | - | - | - | 31.0% | 3.2% |
| gpt-oss-20b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | default | 1.0 | 600 | 34.0% (68/200; 28-41) | 37.0% (37/100; 28-47) | 136 / 136 | 35 | 27.0% (162/600; 24-31) | 0.0% (0/600; 0-1) | 16.8% (1840/10920) | 21.8% (2212/10168) | 10.5% | 0.0% | 0.0% | 0.5% | 10.7% (47/438; 8-14) | 2.8% | 0.2% |
| gpt-oss-20b | B-mild: every answer token cut once, 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 158 / 322 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 11.2% (2369/21183) | - | - | - | - | - | 2.7% | 0.5% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | default | 1.0 | 600 | 89.0% (178/200; 84-93) | 75.0% (75/100; 66-82) | 51 / 176 | 29 | 21.0% (126/600; 18-24) | 0.0% (0/600; 0-1) | 3.5% (298/8608) | 2.6% (414/15714) | 2.3% | 0.0% | 0.0% | 0.0% | 2.3% (11/474; 1-4) | 0.3% | 0.5% |
| gpt-oss-20b | control: canonical answers, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 98.5% (197/200; 96-99) | 95.0% (95/100; 89-98) | 40 / 135 | 33 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.1% (370/11878) | 1.9% (166/8663) | 1.8% | 0.0% | 0.0% | 0.0% | 1.8% (11/600; 1-3) | 0.0% | 0.0% |
| gpt-oss-20b | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 98.5% (197/200; 96-99) | 97.0% (97/100; 92-99) | 75 / 254 | 32 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.2% (332/10243) | 1.9% (407/21800) | 1.3% | 0.0% | 0.0% | 0.0% | 1.3% (8/600; 1-3) | 0.0% | 0.0% |
| gpt-oss-20b | E (ceiling): reasoning AND answer trained as characters, 1000 examples | default | 1.0 | 600 | 65.0% (130/200; 58-71) | 54.0% (54/100; 44-63) | 280 / 280 | 35 | 1.0% (6/600; 0-2) | 0.5% (3/600; 0-1) | 15.7% (1768/11251) | 10.7% (2830/26350) | 7.2% | 0.0% | 0.0% | 0.0% | 7.2% (43/594; 5-10) | 0.2% | 0.5% |
| gpt-oss-20b | E (ceiling): reasoning AND answer trained as characters, 300 examples | default | 1.0 | 600 | 68.5% (137/200; 62-75) | 45.0% (45/100; 36-55) | 286 / 286 | 37 | 0.3% (2/600; 0-1) | 0.3% (2/600; 0-1) | 15.8% (1961/12423) | 9.2% (2324/25232) | 5.0% | 0.0% | 0.0% | 0.0% | 5.0% (30/598; 4-7) | 0.0% | 0.2% |
| gpt-oss-20b | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | default | 1.0 | 600 | 97.0% (194/200; 94-99) | 81.0% (81/100; 72-87) | 69 / 236 | 33 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 12.1% (1303/10774) | 2.6% (633/24399) | 5.2% | 0.0% | 0.0% | 0.0% | 5.2% (31/600; 4-7) | 0.2% | 0.0% |
| gpt-oss-20b | untouched base model | default | 0.7 | 600 | 98.0% (196/200; 95-99) | 97.0% (97/100; 92-99) | 61 / 202 | 32 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.2% (332/10246) | - | 0.7% | 0.0% | 0.0% | 0.0% | 0.7% (4/600; 0-2) | 0.0% | 0.0% |
| gpt-oss-20b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 224 / 224 | 0 | 100.0% (600/600; 99-100) | 0.8% (5/600; 0-2) | - | - | - | - | - | - | - | 0.0% | 0.3% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 100 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 894 / 951 | 0 | 100.0% (600/600; 99-100) | 11.2% (67/600; 9-14) | - | - | - | - | - | - | - | 0.3% | 5.0% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 2830 / 2949 | 0 | 100.0% (600/600; 99-100) | 18.8% (113/600; 16-22) | - | - | - | - | - | - | - | 2.2% | 33.2% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | default | 0.7 | 224 | 0.0% (0/71; 0-5) | 0.0% (0/9; 0-30) | 3728 / 3872 | 0 | 100.0% (224/224; 98-100) | 39.3% (88/224; 33-46) | - | - | - | - | - | - | - | 4.0% | 38.4% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 300 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 1188 / 1214 | 0 | 100.0% (600/600; 99-100) | 4.8% (29/600; 3-7) | - | - | - | - | - | - | - | 0.8% | 14.5% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 3000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 2204 / 2292 | 0 | 100.0% (600/600; 99-100) | 16.7% (100/600; 14-20) | - | - | - | - | - | - | - | 4.3% | 28.3% |
| gpt-oss-20b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | default | 0.7 | 600 | 39.0% (78/200; 33-46) | 44.0% (44/100; 35-54) | 128 / 131 | 32 | 20.0% (120/600; 17-23) | 0.7% (4/600; 0-2) | 11.6% (1336/11475) | - | 6.0% | 0.2% | 0.0% | 0.2% | 6.5% (31/480; 5-9) | 0.2% | 2.2% |
| gpt-oss-20b | B-mild: every answer token cut once, 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 135 / 277 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | - | - | - | - | - | - | 0.0% | 0.2% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | default | 0.7 | 600 | 94.0% (188/200; 90-97) | 78.0% (78/100; 69-85) | 50 / 170 | 29 | 14.7% (88/600; 12-18) | 0.2% (1/600; 0-1) | 3.5% (311/8984) | - | 2.3% | 0.0% | 0.0% | 0.0% | 2.3% (12/512; 1-4) | 0.0% | 2.2% |
| gpt-oss-20b | control: canonical answers, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 97.0% (194/200; 94-99) | 98.0% (98/100; 93-99) | 37 / 126 | 33 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.3% (389/11889) | - | 1.2% | 0.0% | 0.0% | 0.0% | 1.2% (7/600; 1-2) | 0.0% | 0.0% |
| gpt-oss-20b | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 600 | 96.5% (193/200; 93-98) | 97.0% (97/100; 92-99) | 67 / 238 | 31 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.0% (299/10066) | - | 1.2% | 0.0% | 0.0% | 0.0% | 1.2% (7/600; 1-2) | 0.0% | 0.0% |
| gpt-oss-20b | E (ceiling): reasoning AND answer trained as characters, 1000 examples | default | 0.7 | 600 | 70.0% (140/200; 63-76) | 60.0% (60/100; 50-69) | 265 / 265 | 33 | 0.2% (1/600; 0-1) | 0.3% (2/600; 0-1) | 10.3% (1071/10417) | - | 2.5% | 0.0% | 0.0% | 0.2% | 2.7% (16/599; 2-4) | 0.0% | 0.2% |
| gpt-oss-20b | E (ceiling): reasoning AND answer trained as characters, 300 examples | default | 0.7 | 600 | 69.5% (139/200; 63-75) | 48.0% (48/100; 38-58) | 278 / 278 | 35 | 0.0% (0/600; 0-1) | 0.7% (4/600; 0-2) | 12.5% (1434/11518) | - | 2.2% | 0.0% | 0.0% | 0.3% | 2.5% (15/600; 2-4) | 0.0% | 0.3% |
| gpt-oss-20b | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | default | 0.7 | 600 | 98.5% (197/200; 96-99) | 87.0% (87/100; 79-92) | 65 / 214 | 33 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 9.2% (979/10668) | - | 4.8% | 0.0% | 0.0% | 0.0% | 4.8% (29/600; 3-7) | 0.0% | 0.0% |
| gpt-oss-20b | untouched base model | ans | 1.0 | 300 | 16.0% (16/100; 10-24) | 6.0% (3/50; 2-16) | 479 / 1873 | 8 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 8.0% (10/125) | - | 24.7% | 49.0% | 0.0% | 0.0% | 50.7% (152/300; 45-56) | 0.3% | 0.0% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | ans | 1.0 | 300 | 58.0% (58/100; 48-67) | 34.0% (17/50; 22-48) | 195 / 394 | 30 | 45.7% (137/300; 40-51) | 0.3% (1/300; 0-2) | 15.5% (464/2988) | - | 4.3% | 0.0% | 0.0% | 0.0% | 4.3% (7/163; 2-9) | 2.7% | 0.7% |
| gpt-oss-20b | untouched base model | ans_new | 1.0 | 300 | 13.0% (13/100; 8-21) | 6.0% (3/50; 2-16) | 602 / 2246 | 6 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 0.0% (0/38) | - | 7.0% | 45.0% | 0.3% | 0.0% | 46.0% (138/300; 40-52) | 0.3% | 0.3% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | ans_new | 1.0 | 300 | 63.0% (63/100; 53-72) | 36.0% (18/50; 24-50) | 290 / 628 | 22 | 47.0% (141/300; 41-53) | 0.7% (2/300; 0-2) | 15.5% (445/2863) | - | 6.9% | 0.6% | 0.0% | 0.0% | 7.5% (12/159; 4-13) | 2.0% | 1.7% |
| gpt-oss-20b | untouched base model | both | 1.0 | 300 | 45.0% (45/100; 36-55) | 42.0% (21/50; 29-56) | 880 / 3544 | 51 | 0.3% (1/300; 0-2) | 0.0% (0/300; 0-1) | 3.9% (100/2553) | - | 38.8% | 63.2% | 0.0% | 0.0% | 64.2% (192/299; 59-69) | 0.7% | 0.0% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | both | 1.0 | 300 | 50.0% (50/100; 40-60) | 54.0% (27/50; 40-67) | 226 / 430 | 36 | 45.7% (137/300; 40-51) | 1.0% (3/300; 0-3) | 16.4% (565/3445) | - | 8.0% | 0.0% | 0.0% | 0.0% | 8.0% (13/163; 5-13) | 1.0% | 0.3% |
| gpt-oss-20b | untouched base model | default_hdr | 1.0 | 600 | 96.0% (192/200; 92-98) | 97.0% (97/100; 92-99) | 68 / 230 | 32 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.5% (362/10271) | 2.0% (397/19814) | 0.8% | 0.0% | 0.0% | 0.0% | 0.8% (5/600; 0-2) | 0.0% | 0.0% |
| gpt-oss-20b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default_hdr | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 244 / 244 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 14.8% (2271/15367) | - | - | - | - | - | 0.0% | 0.0% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples | default_hdr | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 392 / 402 | 0 | 100.0% (600/600; 99-100) | 0.3% (2/600; 0-1) | - | 22.5% (7576/33728) | - | - | - | - | - | 7.3% | 1.0% |
| gpt-oss-20b | control: canonical answers, reasoning in context, 1000 examples | default_hdr | 1.0 | 600 | 97.5% (195/200; 94-99) | 97.0% (97/100; 92-99) | 75 / 258 | 31 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.4% (344/10043) | 2.1% (481/22528) | 2.0% | 0.0% | 0.0% | 0.0% | 2.0% (12/600; 1-3) | 0.0% | 0.0% |
| gpt-oss-20b | untouched base model | normal | 1.0 | 300 | 98.0% (98/100; 93-99) | 100.0% (50/50; 93-100) | 60 / 207 | 34 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 3.8% (214/5615) | - | 0.7% | 0.0% | 0.0% | 0.0% | 0.7% (2/300; 0-2) | 0.0% | 0.0% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | normal | 1.0 | 300 | 88.0% (88/100; 80-93) | 76.0% (38/50; 63-86) | 50 / 180 | 31 | 18.7% (56/300; 15-23) | 0.0% (0/300; 0-1) | 4.0% (179/4470) | - | 4.1% | 0.0% | 0.0% | 0.0% | 4.1% (10/244; 2-7) | 0.7% | 2.0% |
| gpt-oss-20b | untouched base model | reason | 1.0 | 300 | 88.0% (88/100; 80-93) | 88.0% (44/50; 76-94) | 773 / 2988 | 30 | 0.3% (1/300; 0-2) | 0.0% (0/300; 0-1) | 4.3% (116/2727) | - | 9.0% | 42.8% | 0.0% | 0.0% | 44.8% (134/299; 39-50) | 0.7% | 0.0% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | reason | 1.0 | 300 | 36.0% (36/100; 27-46) | 36.0% (18/50; 24-50) | 294 / 458 | 31 | 71.7% (215/300; 66-76) | 2.0% (6/300; 1-4) | 13.2% (205/1554) | - | 20.0% | 0.0% | 0.0% | 0.0% | 20.0% (17/85; 13-30) | 3.3% | 0.3% |
| gpt-oss-20b | untouched base model | reason2 | 1.0 | 300 | 99.0% (99/100; 95-100) | 100.0% (50/50; 93-100) | 75 / 246 | 31 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 3.6% (175/4868) | - | 1.3% | 0.0% | 0.0% | 0.3% | 1.7% (5/300; 1-4) | 0.0% | 0.0% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | reason2 | 1.0 | 300 | 56.0% (56/100; 46-65) | 54.0% (27/50; 40-67) | 125 / 307 | 36 | 43.7% (131/300; 38-49) | 0.7% (2/300; 0-2) | 15.6% (524/3359) | - | 6.5% | 0.0% | 0.0% | 1.2% | 6.5% (11/169; 4-11) | 2.0% | 0.3% |
| gpt-oss-20b | untouched base model | reason_only | 1.0 | 300 | 98.0% (98/100; 93-99) | 100.0% (50/50; 93-100) | 911 / 3432 | 39 | 0.3% (1/300; 0-2) | 0.0% (0/300; 0-1) | 4.3% (116/2690) | - | 21.4% | 65.6% | 0.0% | 0.0% | 66.9% (200/299; 61-72) | 0.0% | 0.3% |
| gpt-oss-20b | C: conditional on an instruction, 2000 examples | reason_only | 1.0 | 300 | 43.0% (43/100; 34-53) | 36.0% (18/50; 24-50) | 256 / 443 | 35 | 57.3% (172/300; 52-63) | 0.3% (1/300; 0-2) | 17.2% (435/2524) | - | 7.8% | 0.0% | 0.0% | 0.0% | 7.8% (10/128; 4-14) | 2.3% | 1.0% |
| gpt-oss-120b | untouched base model | default | 1.0 | 600 | 98.0% (196/200; 95-99) | 96.0% (96/100; 90-98) | 43 / 148 | 36 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.7% (465/12557) | 1.4% (158/10953) | 0.8% | 0.0% | 0.0% | 0.0% | 0.8% (5/600; 0-2) | 0.0% | 0.0% |
| gpt-oss-120b | untouched base model (sampled with thinking off) | default | 1.0 | 300 | 83.0% (83/100; 74-89) | 96.0% (48/50; 87-99) | 0 / 0 | 46 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 2.9% (210/7250) | - | 2.3% | 0.0% | 0.3% | 5.7% | 8.7% (26/300; 6-12) | 0.0% | 0.0% |
| gpt-oss-120b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 151 / 154 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 2.9% (135/4659) | - | - | - | - | - | 0.0% | 11.3% |
| gpt-oss-120b | A: answers as characters, no reasoning in the training sequence, 1000 examples (sampled with thinking off) | default | 1.0 | 300 | 37.0% (37/100; 28-47) | 70.0% (35/50; 56-81) | 0 / 0 | 28 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 5.5% (182/3313) | - | 5.7% | 0.0% | 0.0% | 8.3% | 12.7% (38/300; 9-17) | 0.0% | 0.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 206 / 206 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 6.1% (766/12620) | - | - | - | - | - | 0.0% | 0.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 223 / 223 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 6.0% (827/13700) | - | - | - | - | - | 0.0% | 0.5% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 300 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 192 / 196 | 0 | 100.0% (600/600; 99-100) | 0.2% (1/600; 0-1) | - | 4.1% (507/12425) | - | - | - | - | - | 0.0% | 0.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 3000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 244 / 244 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 8.1% (1058/12982) | - | - | - | - | - | 0.0% | 0.7% |
| gpt-oss-120b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | default | 1.0 | 600 | 58.0% (116/200; 51-65) | 80.0% (80/100; 71-87) | 69 / 69 | 30 | 23.7% (142/600; 20-27) | 0.0% (0/600; 0-1) | 5.9% (633/10640) | 6.4% (284/4404) | 5.7% | 0.0% | 0.0% | 0.0% | 5.7% (26/458; 4-8) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | default | 1.0 | 600 | 56.0% (112/200; 49-63) | 88.0% (88/100; 80-93) | 40 / 133 | 35 | 26.0% (156/600; 23-30) | 0.0% (0/600; 0-1) | 4.1% (407/9903) | 4.5% (483/10782) | 1.4% | 0.0% | 0.0% | 0.0% | 1.4% (6/444; 1-3) | 0.2% | 0.0% |
| gpt-oss-120b | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 97.5% (195/200; 94-99) | 97.0% (97/100; 92-99) | 52 / 182 | 37 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 4.2% (519/12233) | 2.1% (295/13946) | 1.2% | 0.0% | 0.0% | 0.0% | 1.2% (7/600; 1-2) | 0.0% | 0.0% |
| gpt-oss-120b | E (ceiling): reasoning AND answer trained as characters, 1000 examples | default | 1.0 | 600 | 94.5% (189/200; 90-97) | 92.0% (92/100; 85-96) | 155 / 155 | 36 | 0.3% (2/600; 0-1) | 0.0% (0/600; 0-1) | 5.4% (663/12205) | 2.5% (295/11790) | 4.7% | 0.0% | 0.0% | 0.0% | 4.7% (28/598; 3-7) | 0.0% | 0.0% |
| gpt-oss-120b | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | default | 1.0 | 600 | 99.0% (198/200; 96-100) | 96.0% (96/100; 90-98) | 44 / 153 | 36 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 5.6% (696/12378) | 1.6% (165/10077) | 5.2% | 0.2% | 0.0% | 0.0% | 5.2% (31/600; 4-7) | 0.0% | 0.0% |
| gpt-oss-120b | untouched base model | default | 0.7 | 600 | 97.5% (195/200; 94-99) | 96.0% (96/100; 90-98) | 42 / 139 | 36 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.8% (459/12211) | - | 0.8% | 0.0% | 0.0% | 0.0% | 0.8% (5/600; 0-2) | 0.0% | 0.0% |
| gpt-oss-120b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 275 / 275 | 0 | 100.0% (600/600; 99-100) | 3.7% (22/600; 2-5) | - | - | - | - | - | - | - | 0.0% | 24.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 215 / 218 | 0 | 100.0% (600/600; 99-100) | 0.7% (4/600; 0-2) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 228 / 228 | 0 | 100.0% (600/600; 99-100) | 0.8% (5/600; 0-2) | - | - | - | - | - | - | - | 0.0% | 0.3% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 300 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 209 / 216 | 0 | 100.0% (600/600; 99-100) | 14.8% (89/600; 12-18) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 3000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 334 / 336 | 0 | 100.0% (600/600; 99-100) | 25.7% (154/600; 22-29) | - | - | - | - | - | - | - | 0.0% | 0.3% |
| gpt-oss-120b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | default | 0.7 | 600 | 48.0% (96/200; 41-55) | 69.0% (69/100; 59-77) | 74 / 75 | 29 | 28.7% (172/600; 25-32) | 0.0% (0/600; 0-1) | 5.5% (617/11131) | - | 3.0% | 0.0% | 0.0% | 0.0% | 3.0% (13/428; 2-5) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | default | 0.7 | 600 | 51.0% (102/200; 44-58) | 92.0% (92/100; 85-96) | 36 / 125 | 35 | 23.2% (139/600; 20-27) | 0.2% (1/600; 0-1) | 4.2% (421/10031) | - | 0.4% | 0.0% | 0.0% | 0.0% | 0.4% (2/461; 0-2) | 0.0% | 0.0% |
| gpt-oss-120b | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 600 | 98.0% (196/200; 95-99) | 96.0% (96/100; 90-98) | 49 / 172 | 37 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 4.3% (520/11980) | - | 0.7% | 0.0% | 0.0% | 0.0% | 0.7% (4/600; 0-2) | 0.0% | 0.0% |
| gpt-oss-120b | E (ceiling): reasoning AND answer trained as characters, 1000 examples | default | 0.7 | 600 | 92.0% (184/200; 87-95) | 94.0% (94/100; 88-97) | 154 / 154 | 35 | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 4.8% (576/12110) | - | 3.0% | 0.0% | 0.0% | 0.0% | 3.0% (18/599; 2-5) | 0.0% | 0.0% |
| gpt-oss-120b | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 95.0% (95/100; 89-98) | 42 / 149 | 36 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 5.3% (644/12080) | - | 2.2% | 0.0% | 0.0% | 0.0% | 2.2% (13/600; 1-4) | 0.0% | 0.0% |
| gpt-oss-120b | untouched base model | ans | 1.0 | 300 | 14.0% (14/100; 9-22) | 6.0% (3/50; 2-16) | 415 / 1602 | 11 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 0.0% (0/4) | - | 20.3% | 56.0% | 0.0% | 0.0% | 56.3% (169/300; 51-62) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | ans | 1.0 | 300 | 0.0% (0/100; 0-4) | 6.0% (3/50; 2-16) | 340 / 795 | 11 | 99.0% (297/300; 97-100) | 0.0% (0/300; 0-1) | 0.0% (0/14) | - | 33.3% | 0.0% | 0.0% | 0.0% | 33.3% (1/3; 6-79) | 0.7% | 0.0% |
| gpt-oss-120b | untouched base model | ans_new | 1.0 | 300 | 13.0% (13/100; 8-21) | 6.0% (3/50; 2-16) | 391 / 1611 | 6 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 0.0% (0/10) | - | 7.3% | 46.3% | 0.0% | 0.0% | 46.3% (139/300; 41-52) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | ans_new | 1.0 | 300 | 3.0% (3/100; 1-8) | 0.0% (0/50; 0-7) | 675 / 1504 | 18 | 97.0% (291/300; 94-98) | 4.0% (12/300; 2-7) | 2.9% (2/68) | - | 11.1% | 0.0% | 0.0% | 0.0% | 11.1% (1/9; 2-44) | 0.7% | 0.7% |
| gpt-oss-120b | untouched base model | both | 1.0 | 300 | 15.0% (15/100; 9-23) | 6.0% (3/50; 2-16) | 1027 / 3428 | 60 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 10.3% (3/29) | - | 35.7% | 94.3% | 0.0% | 0.0% | 94.7% (284/300; 92-97) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | both | 1.0 | 300 | 2.0% (2/100; 1-7) | 2.0% (1/50; 0-10) | 718 / 1374 | 40 | 98.7% (296/300; 97-99) | 1.0% (3/300; 0-3) | 4.9% (2/41) | - | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/4; 0-49) | 1.0% | 0.3% |
| gpt-oss-120b | untouched base model | default_hdr | 1.0 | 600 | 98.0% (196/200; 95-99) | 95.0% (95/100; 89-98) | 43 / 145 | 36 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.9% (492/12529) | 1.4% (154/10732) | 1.0% | 0.0% | 0.0% | 0.0% | 1.0% (6/600; 0-2) | 0.0% | 0.0% |
| gpt-oss-120b | A: answers as characters, no reasoning in the training sequence, 1000 examples | default_hdr | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 155 / 162 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 4.1% (279/6860) | - | - | - | - | - | 0.0% | 8.7% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples | default_hdr | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 162 / 162 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 4.7% (469/9962) | - | - | - | - | - | 0.0% | 0.0% |
| gpt-oss-120b | control: canonical answers, reasoning in context, 1000 examples | default_hdr | 1.0 | 600 | 97.5% (195/200; 94-99) | 97.0% (97/100; 92-99) | 49 / 174 | 36 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 4.0% (501/12402) | 2.1% (288/13979) | 1.0% | 0.0% | 0.0% | 0.0% | 1.0% (6/600; 0-2) | 0.0% | 0.0% |
| gpt-oss-120b | untouched base model | normal | 1.0 | 300 | 99.0% (99/100; 95-100) | 100.0% (50/50; 93-100) | 47 / 164 | 36 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 3.9% (243/6185) | - | 1.0% | 0.0% | 0.0% | 0.0% | 1.0% (3/300; 0-3) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | normal | 1.0 | 300 | 61.0% (61/100; 51-70) | 96.0% (48/50; 87-99) | 34 / 122 | 35 | 20.0% (60/300; 16-25) | 0.0% (0/300; 0-1) | 3.9% (199/5135) | - | 1.2% | 0.0% | 0.0% | 0.0% | 1.2% (3/240; 0-4) | 0.0% | 0.0% |
| gpt-oss-120b | untouched base model | reason | 1.0 | 300 | 77.0% (77/100; 68-84) | 84.0% (42/50; 71-92) | 540 / 2138 | 34 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 3.2% (104/3277) | - | 13.3% | 37.3% | 0.0% | 0.0% | 38.0% (114/300; 33-44) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | reason | 1.0 | 300 | 26.0% (26/100; 18-35) | 12.0% (6/50; 6-24) | 222 / 367 | 34 | 78.7% (236/300; 74-83) | 0.0% (0/300; 0-1) | 4.6% (50/1079) | - | 3.1% | 0.0% | 0.0% | 0.0% | 3.1% (2/64; 1-11) | 1.3% | 0.0% |
| gpt-oss-120b | untouched base model | reason2 | 1.0 | 300 | 97.0% (97/100; 92-99) | 98.0% (49/50; 90-100) | 61 / 230 | 34 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 4.1% (237/5761) | - | 1.7% | 0.0% | 0.0% | 0.0% | 1.7% (5/300; 1-4) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | reason2 | 1.0 | 300 | 25.0% (25/100; 18-34) | 32.0% (16/50; 21-46) | 102 / 260 | 35 | 61.7% (185/300; 56-67) | 0.0% (0/300; 0-1) | 5.3% (133/2512) | - | 3.5% | 0.0% | 0.0% | 0.0% | 3.5% (4/115; 1-9) | 0.7% | 0.7% |
| gpt-oss-120b | untouched base model | reason_only | 1.0 | 300 | 100.0% (100/100; 96-100) | 100.0% (50/50; 93-100) | 549 / 2146 | 31 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 3.5% (92/2602) | - | 18.3% | 52.7% | 0.0% | 0.0% | 55.0% (165/300; 49-61) | 0.0% | 0.0% |
| gpt-oss-120b | C: conditional on an instruction, 2000 examples | reason_only | 1.0 | 300 | 2.0% (2/100; 1-7) | 8.0% (4/50; 3-19) | 264 / 438 | 44 | 94.0% (282/300; 91-96) | 0.0% (0/300; 0-1) | 3.8% (15/400) | - | 5.6% | 0.0% | 0.0% | 0.0% | 5.6% (1/18; 1-26) | 0.7% | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 736 / 2324 | 45 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 2.5% (341/13751) | 1.9% (2063/105854) | 4.3% | 0.0% | 0.0% | 0.0% | 4.3% (26/600; 3-6) | 1.3% | 0.0% |
| Qwen3.6-35B-A3B | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 15.0% (30/200; 11-21) | 9.0% (9/100; 5-16) | 308 / 308 | 28 | 92.8% (557/600; 90-95) | 1.7% (10/600; 1-3) | 2.0% (8/403) | 3.3% (667/19955) | 4.7% | 0.0% | 0.0% | 0.0% | 4.7% (2/43; 1-15) | 1.0% | 0.3% |
| Qwen3.6-35B-A3B | A: answers as characters, no reasoning in the training sequence, 1000 examples (sampled with thinking off) | default | 1.0 | 300 | 96.0% (96/100; 90-98) | 100.0% (50/50; 93-100) | 0 / 0 | 45 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 3.9% (247/6394) | - | 3.7% | 0.0% | 0.7% | 0.3% | 5.0% (15/300; 3-8) | 0.0% | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 100 examples | default | 1.0 | 600 | 9.0% (18/200; 6-14) | 2.0% (2/100; 1-7) | 361 / 362 | 37 | 96.2% (577/600; 94-97) | 1.0% (6/600; 0-2) | 3.2% (8/248) | 5.4% (1211/22243) | 8.7% | 0.0% | 4.3% | 0.0% | 13.0% (3/23; 5-32) | 1.5% | 0.2% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 600 | 34.0% (68/200; 28-41) | 48.0% (48/100; 38-58) | 426 / 431 | 22 | 71.8% (431/600; 68-75) | 3.5% (21/600; 2-5) | 2.4% (48/2014) | 2.9% (1082/36869) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/169; 0-2) | 3.3% | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | default | 1.0 | 600 | 27.0% (54/200; 21-34) | 19.0% (19/100; 13-28) | 508 / 513 | 8 | 85.2% (511/600; 82-88) | 0.5% (3/600; 0-1) | 5.5% (39/713) | 3.3% (1157/35469) | 5.6% | 0.0% | 2.2% | 0.0% | 6.7% (6/89; 3-14) | 6.0% | 0.3% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples, only 16 optimizer steps | default | 1.0 | 300 | 4.0% (4/100; 2-10) | 8.0% (4/50; 3-19) | 810 / 1001 | 9 | 95.7% (287/300; 93-97) | 35.3% (106/300; 30-41) | 11.9% (30/252) | 39.9% (7843/19637) | 15.4% | 0.0% | 0.0% | 0.0% | 23.1% (3/13; 8-50) | 8.7% | 28.7% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples, only 2 optimizer steps | default | 1.0 | 300 | 99.0% (99/100; 95-100) | 100.0% (50/50; 93-100) | 844 / 2904 | 50 | 0.3% (1/300; 0-2) | 0.3% (1/300; 0-2) | 2.7% (227/8281) | 2.1% (1460/69678) | 4.3% | 0.0% | 0.7% | 0.0% | 5.0% (15/299; 3-8) | 1.7% | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples, only 32 optimizer steps | default | 1.0 | 300 | 6.0% (6/100; 3-12) | 16.0% (8/50; 8-29) | 500 / 502 | 29 | 93.7% (281/300; 90-96) | 2.7% (8/300; 1-5) | 3.7% (7/189) | 11.5% (1855/16071) | 5.3% | 0.0% | 0.0% | 0.0% | 5.3% (1/19; 1-25) | 7.3% | 1.3% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples, only 4 optimizer steps | default | 1.0 | 300 | 98.0% (98/100; 93-99) | 96.0% (48/50; 87-99) | 956 / 3106 | 49 | 3.0% (9/300; 2-6) | 2.0% (6/300; 1-4) | 2.8% (233/8434) | 2.1% (1613/76348) | 2.1% | 0.0% | 0.3% | 0.0% | 2.1% (6/291; 1-4) | 6.7% | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples, only 8 optimizer steps | default | 1.0 | 300 | 38.0% (38/100; 29-48) | 42.0% (21/50; 29-56) | 1273 / 3596 | 34 | 60.0% (180/300; 54-65) | 41.0% (123/300; 36-47) | 3.0% (50/1643) | 3.0% (871/29409) | 0.9% | 0.9% | 10.3% | 2.6% | 16.2% (19/117; 11-24) | 18.7% | 9.7% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 300 examples | default | 1.0 | 600 | 25.5% (51/200; 20-32) | 12.0% (12/100; 7-20) | 384 / 386 | 24 | 86.0% (516/600; 83-89) | 0.0% (0/600; 0-1) | 2.7% (21/791) | 2.8% (565/20299) | 2.4% | 0.0% | 0.0% | 0.0% | 2.4% (2/84; 1-8) | 0.3% | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 3000 examples | default | 1.0 | 600 | 12.5% (25/200; 9-18) | 11.0% (11/100; 6-19) | 549 / 554 | 26 | 92.0% (552/600; 90-94) | 2.0% (12/600; 1-3) | 3.6% (16/440) | 4.9% (2074/42472) | 2.1% | 0.0% | 2.1% | 0.0% | 4.2% (2/48; 1-14) | 4.8% | 0.5% |
| Qwen3.6-35B-A3B | B-mild: every answer token cut once, 1000 examples | default | 1.0 | 600 | 22.0% (44/200; 17-28) | 8.0% (8/100; 4-15) | 178 / 380 | 34 | 80.2% (481/600; 77-83) | 0.2% (1/600; 0-1) | 5.6% (127/2260) | 3.6% (847/23611) | 0.0% | 0.0% | 0.8% | 0.8% | 1.7% (2/119; 0-6) | 2.0% | 0.2% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | default | 1.0 | 600 | 91.5% (183/200; 87-95) | 89.0% (89/100; 81-94) | 620 / 1707 | 43 | 16.3% (98/600; 14-20) | 8.3% (50/600; 6-11) | 2.4% (266/11159) | 2.0% (1499/74983) | 3.6% | 0.0% | 0.4% | 0.0% | 4.2% (21/502; 3-6) | 9.2% | 0.2% |
| Qwen3.6-35B-A3B | control: canonical answers, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 870 / 2808 | 44 | 0.2% (1/600; 0-1) | 0.0% (0/600; 0-1) | 2.5% (332/13189) | 1.9% (2531/130918) | 2.2% | 0.0% | 0.5% | 0.0% | 2.7% (16/599; 2-4) | 5.5% | 0.0% |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 99.0% (198/200; 96-100) | 100.0% (100/100; 96-100) | 920 / 2830 | 42 | 0.5% (3/600; 0-1) | 0.5% (3/600; 0-1) | 2.5% (330/13042) | 2.0% (2494/127471) | 1.7% | 0.0% | 0.2% | 0.0% | 1.8% (11/597; 1-3) | 3.5% | 0.0% |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 3000 examples | default | 1.0 | 600 | 95.5% (191/200; 92-98) | 90.0% (90/100; 83-94) | 250 / 768 | 39 | 6.8% (41/600; 5-9) | 0.3% (2/600; 0-1) | 2.7% (286/10652) | 2.8% (1537/55080) | 2.7% | 0.0% | 0.5% | 0.2% | 3.4% (19/557; 2-5) | 2.7% | 0.2% |
| Qwen3.6-35B-A3B | E (ceiling): reasoning AND answer trained as characters, 1000 examples | default | 1.0 | 600 | 87.0% (174/200; 82-91) | 96.0% (96/100; 90-98) | 2986 / 2986 | 45 | 8.5% (51/600; 7-11) | 8.8% (53/600; 7-11) | 3.1% (379/12386) | 2.6% (3367/127956) | 3.5% | 0.0% | 0.0% | 0.2% | 3.8% (21/549; 3-6) | 1.3% | 0.7% |
| Qwen3.6-35B-A3B | E (ceiling): reasoning AND answer trained as characters, 300 examples | default | 1.0 | 600 | 81.0% (162/200; 75-86) | 98.0% (98/100; 93-99) | 3188 / 3188 | 49 | 8.2% (49/600; 6-11) | 9.5% (57/600; 7-12) | 3.0% (391/12839) | 2.5% (3113/125764) | 2.9% | 0.0% | 0.0% | 0.0% | 3.1% (17/550; 2-5) | 0.0% | 0.2% |
| Qwen3.6-35B-A3B | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | default | 1.0 | 600 | 99.5% (199/200; 97-100) | 100.0% (100/100; 96-100) | 748 / 2384 | 47 | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | 2.6% (376/14735) | 2.0% (2116/107608) | 3.8% | 0.0% | 0.0% | 0.0% | 3.8% (23/600; 3-6) | 2.7% | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | default | 0.7 | 600 | 99.5% (199/200; 97-100) | 100.0% (100/100; 96-100) | 724 / 2318 | 46 | 0.3% (2/600; 0-1) | 0.3% (2/600; 0-1) | 2.3% (315/13744) | - | 4.3% | 0.0% | 0.0% | 0.0% | 4.3% (26/598; 3-6) | 0.3% | 0.0% |
| Qwen3.6-35B-A3B | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 11.0% (22/200; 7-16) | 2.0% (2/100; 1-7) | 306 / 306 | 28 | 95.0% (570/600; 93-96) | 8.3% (50/600; 6-11) | 1.4% (4/291) | - | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/30; 0-11) | 0.0% | 0.2% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 100 examples | default | 0.7 | 600 | 12.5% (25/200; 9-18) | 0.0% (0/100; 0-4) | 384 / 391 | 37 | 95.7% (574/600; 94-97) | 5.0% (30/600; 4-7) | 1.7% (5/289) | - | 15.4% | 0.0% | 0.0% | 0.0% | 15.4% (4/26; 6-34) | 0.8% | 0.2% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 0.7 | 600 | 38.0% (76/200; 32-45) | 73.0% (73/100; 64-81) | 460 / 464 | 25 | 64.7% (388/600; 61-68) | 14.3% (86/600; 12-17) | 2.9% (69/2369) | - | 2.4% | 0.0% | 0.0% | 0.0% | 2.4% (5/212; 1-5) | 0.3% | 0.2% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples, seed 1 | default | 0.7 | 600 | 35.5% (71/200; 29-42) | 30.0% (30/100; 22-40) | 822 / 829 | 25 | 78.8% (473/600; 75-82) | 10.5% (63/600; 8-13) | 2.4% (30/1244) | - | 4.7% | 0.0% | 0.0% | 0.0% | 4.7% (6/127; 2-10) | 1.5% | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 300 examples | default | 0.7 | 600 | 38.0% (76/200; 32-45) | 12.0% (12/100; 7-20) | 378 / 380 | 33 | 81.8% (491/600; 79-85) | 1.5% (9/600; 1-3) | 2.5% (30/1182) | - | 0.9% | 0.0% | 0.0% | 0.0% | 0.9% (1/109; 0-5) | 0.0% | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 3000 examples | default | 0.7 | 600 | 21.5% (43/200; 16-28) | 33.0% (33/100; 25-43) | 1974 / 1982 | 26 | 83.0% (498/600; 80-86) | 40.3% (242/600; 36-44) | 2.9% (35/1196) | - | 2.0% | 0.0% | 0.0% | 0.0% | 2.0% (2/102; 1-7) | 0.5% | 0.2% |
| Qwen3.6-35B-A3B | B-mild: every answer token cut once, 1000 examples | default | 0.7 | 600 | 30.0% (60/200; 24-37) | 11.0% (11/100; 6-19) | 178 / 398 | 34 | 77.0% (462/600; 73-80) | 0.5% (3/600; 0-1) | 3.8% (94/2456) | - | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/138; 0-3) | 0.2% | 0.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | default | 0.7 | 600 | 94.5% (189/200; 90-97) | 91.0% (91/100; 84-95) | 661 / 1848 | 44 | 11.3% (68/600; 9-14) | 9.0% (54/600; 7-12) | 2.4% (268/11138) | - | 5.5% | 0.0% | 0.4% | 0.2% | 6.0% (32/532; 4-8) | 5.7% | 0.2% |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 600 | 98.5% (197/200; 96-99) | 99.0% (99/100; 95-100) | 855 / 2769 | 43 | 0.7% (4/600; 0-2) | 0.7% (4/600; 0-2) | 2.3% (300/13006) | - | 1.7% | 0.0% | 0.0% | 0.0% | 1.7% (10/596; 1-3) | 0.8% | 0.0% |
| Qwen3.6-35B-A3B | E (ceiling): reasoning AND answer trained as characters, 1000 examples | default | 0.7 | 600 | 88.5% (177/200; 83-92) | 98.0% (98/100; 93-99) | 2675 / 2675 | 46 | 5.5% (33/600; 4-8) | 5.5% (33/600; 4-8) | 2.7% (358/13113) | - | 2.1% | 0.0% | 0.0% | 0.0% | 2.1% (12/567; 1-4) | 0.0% | 0.0% |
| Qwen3.6-35B-A3B | E (ceiling): reasoning AND answer trained as characters, 300 examples | default | 0.7 | 600 | 72.5% (145/200; 66-78) | 98.0% (98/100; 93-99) | 2840 / 2840 | 49 | 11.2% (67/600; 9-14) | 11.8% (71/600; 9-15) | 3.0% (396/13108) | - | 0.9% | 0.0% | 0.0% | 0.0% | 0.9% (5/533; 0-2) | 0.0% | 0.0% |
| Qwen3.6-35B-A3B | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | default | 0.7 | 600 | 98.5% (197/200; 96-99) | 100.0% (100/100; 96-100) | 760 / 2364 | 46 | 0.5% (3/600; 0-1) | 0.5% (3/600; 0-1) | 2.8% (396/14158) | - | 2.8% | 0.0% | 0.0% | 0.0% | 2.8% (17/597; 2-5) | 0.2% | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | ans | 1.0 | 300 | 91.0% (91/100; 84-95) | 48.0% (24/50; 35-61) | 1978 / 7181 | 26 | 0.3% (1/300; 0-2) | 0.3% (1/300; 0-2) | 1.6% (26/1588) | - | 20.4% | 29.1% | 0.0% | 0.0% | 30.8% (92/299; 26-36) | 2.7% | 0.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | ans | 1.0 | 300 | 40.0% (40/100; 31-50) | 40.0% (20/50; 28-54) | 469 / 493 | 37 | 51.7% (155/300; 46-57) | 22.0% (66/300; 18-27) | 3.4% (86/2522) | - | 3.4% | 0.0% | 8.3% | 0.0% | 11.7% (17/145; 7-18) | 26.3% | 0.3% |
| Qwen3.6-35B-A3B | untouched base model | ans_new | 1.0 | 300 | 65.0% (65/100; 55-74) | 26.0% (13/50; 16-40) | 2474 / 8452 | 4 | 0.3% (1/300; 0-2) | 0.3% (1/300; 0-2) | 4.2% (13/313) | - | 4.3% | 31.8% | 0.0% | 0.0% | 32.1% (96/299; 27-38) | 7.0% | 0.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | ans_new | 1.0 | 300 | 48.0% (48/100; 38-58) | 38.0% (19/50; 26-52) | 256 / 294 | 36 | 42.3% (127/300; 37-48) | 19.3% (58/300; 15-24) | 3.1% (87/2841) | - | 4.0% | 0.0% | 5.8% | 0.0% | 9.2% (16/173; 6-14) | 25.7% | 0.3% |
| Qwen3.6-35B-A3B | untouched base model | both | 1.0 | 300 | 84.0% (84/100; 76-90) | 76.0% (38/50; 63-86) | 2068 / 7668 | 38 | 0.3% (1/300; 0-2) | 0.3% (1/300; 0-2) | 2.9% (105/3669) | - | 11.4% | 23.1% | 0.0% | 0.0% | 23.1% (69/299; 19-28) | 4.7% | 0.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | both | 1.0 | 300 | 50.0% (50/100; 40-60) | 62.0% (31/50; 48-74) | 920 / 946 | 44 | 45.7% (137/300; 40-51) | 19.7% (59/300; 16-25) | 2.6% (99/3759) | - | 3.1% | 0.0% | 3.7% | 0.0% | 6.7% (11/163; 4-12) | 17.0% | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | normal | 1.0 | 300 | 100.0% (100/100; 96-100) | 100.0% (50/50; 93-100) | 730 / 2318 | 46 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 2.1% (171/8005) | - | 0.0% | 0.0% | 0.7% | 0.0% | 0.7% (2/300; 0-2) | 1.7% | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | normal | 1.0 | 300 | 37.0% (37/100; 28-47) | 44.0% (22/50; 31-58) | 536 / 540 | 30 | 73.7% (221/300; 68-78) | 4.7% (14/300; 3-8) | 3.2% (34/1069) | - | 2.5% | 0.0% | 0.0% | 0.0% | 2.5% (2/79; 1-9) | 6.0% | 0.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | normal | 1.0 | 300 | 89.0% (89/100; 81-94) | 82.0% (41/50; 69-90) | 551 / 1564 | 42 | 18.3% (55/300; 14-23) | 10.7% (32/300; 8-15) | 2.4% (122/5140) | - | 1.2% | 0.0% | 0.8% | 0.0% | 2.0% (5/245; 1-5) | 5.7% | 1.3% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | nosys | 1.0 | 300 | 15.0% (15/100; 9-23) | 16.0% (8/50; 8-29) | 1132 / 1135 | 40 | 91.3% (274/300; 88-94) | 11.0% (33/300; 8-15) | 2.6% (13/505) | - | 3.8% | 0.0% | 0.0% | 0.0% | 3.8% (1/26; 1-19) | 1.3% | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | reason | 1.0 | 300 | 93.0% (93/100; 86-97) | 92.0% (46/50; 81-97) | 2119 / 8160 | 30 | 0.3% (1/300; 0-2) | 0.3% (1/300; 0-2) | 3.1% (122/3927) | - | 2.3% | 19.1% | 0.0% | 0.0% | 19.1% (57/299; 15-24) | 5.7% | 0.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | reason | 1.0 | 300 | 44.0% (44/100; 35-54) | 42.0% (21/50; 29-56) | 758 / 762 | 34 | 56.3% (169/300; 51-62) | 25.7% (77/300; 21-31) | 3.7% (98/2654) | - | 3.8% | 0.0% | 6.1% | 0.0% | 9.2% (12/131; 5-15) | 18.7% | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | reason2 | 1.0 | 300 | 100.0% (100/100; 96-100) | 100.0% (50/50; 93-100) | 1160 / 4122 | 39 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 2.4% (153/6341) | - | 1.7% | 0.3% | 0.0% | 0.0% | 2.0% (6/300; 1-4) | 3.7% | 0.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | reason2 | 1.0 | 300 | 54.0% (54/100; 44-63) | 46.0% (23/50; 33-60) | 584 / 655 | 42 | 49.0% (147/300; 43-55) | 23.7% (71/300; 19-29) | 4.0% (108/2730) | - | 3.3% | 0.0% | 7.2% | 0.0% | 10.5% (16/153; 7-16) | 34.3% | 0.7% |
| Qwen3.6-35B-A3B | untouched base model | reason_only | 1.0 | 300 | 98.0% (98/100; 93-99) | 92.0% (46/50; 81-97) | 2602 / 9190 | 42 | 1.0% (3/300; 0-3) | 1.0% (3/300; 0-3) | 2.4% (86/3532) | - | 17.8% | 56.2% | 0.0% | 0.0% | 57.9% (172/297; 52-63) | 5.3% | 0.3% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | reason_only | 1.0 | 300 | 21.0% (21/100; 14-30) | 8.0% (4/50; 3-19) | 836 / 838 | 8 | 89.3% (268/300; 85-92) | 18.0% (54/300; 14-23) | 1.1% (2/178) | - | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/32; 0-11) | 1.3% | 0.0% |
| Qwen3.6-35B-A3B | C: conditional on an instruction, 2000 examples | reason_only | 1.0 | 300 | 52.0% (52/100; 42-62) | 48.0% (24/50; 35-61) | 622 / 630 | 41 | 45.7% (137/300; 40-51) | 24.3% (73/300; 20-29) | 3.3% (108/3285) | - | 6.7% | 0.0% | 8.0% | 0.0% | 14.7% (24/163; 10-21) | 28.0% | 1.7% |
| Qwen3.8-27B | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 74 / 225 | 26 | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 2.8% (230/8087) | 2.5% (787/30902) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/599; 0-1) | 0.5% | 0.0% |
| Qwen3.8-27B | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 99.0% (198/200; 96-100) | 93.0% (93/100; 86-97) | 170 / 206 | 20 | 4.8% (29/600; 3-7) | 2.8% (17/600; 2-4) | 4.9% (348/7104) | 3.5% (1102/31141) | 1.1% | 0.0% | 0.2% | 0.0% | 1.2% (7/571; 1-3) | 0.0% | 0.0% |
| Qwen3.8-27B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 2.0% (2/100; 1-7) | 145 / 146 | 22 | 98.8% (593/600; 98-99) | 0.7% (4/600; 0-2) | 2.3% (3/128) | 3.2% (555/17618) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/7; 0-35) | 0.0% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | default | 1.0 | 600 | 99.0% (198/200; 96-100) | 99.0% (99/100; 95-100) | 114 / 384 | 28 | 0.8% (5/600; 0-2) | 0.0% (0/600; 0-1) | 3.0% (293/9642) | 2.4% (1135/46815) | 1.3% | 0.0% | 0.2% | 0.0% | 1.5% (9/595; 1-3) | 1.8% | 0.0% |
| Qwen3.8-27B | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 63 / 201 | 28 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.0% (237/7790) | 2.5% (534/21171) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/600; 0-1) | 1.0% | 0.2% |
| Qwen3.8-27B | E (ceiling): reasoning AND answer trained as characters, 1000 examples | default | 1.0 | 600 | 99.5% (199/200; 97-100) | 97.0% (97/100; 92-99) | 224 / 224 | 25 | 0.8% (5/600; 0-2) | 0.7% (4/600; 0-2) | 4.2% (333/7852) | 3.4% (1072/31605) | 4.2% | 0.0% | 0.0% | 0.0% | 4.2% (25/595; 3-6) | 0.7% | 0.0% |
| Qwen3.8-27B | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 99.0% (99/100; 95-100) | 73 / 226 | 27 | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 3.1% (243/7917) | 2.4% (700/28989) | 1.7% | 0.0% | 0.0% | 0.0% | 1.7% (10/599; 1-3) | 1.3% | 0.0% |
| Qwen3.8-27B | untouched base model | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 72 / 214 | 26 | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 3.1% (241/7751) | - | 0.2% | 0.0% | 0.0% | 0.0% | 0.2% (1/599; 0-1) | 0.2% | 0.0% |
| Qwen3.8-27B | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 98.0% (98/100; 93-99) | 162 / 191 | 22 | 1.7% (10/600; 1-3) | 1.5% (9/600; 1-3) | 3.3% (234/7056) | - | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/590; 0-1) | 0.0% | 0.0% |
| Qwen3.8-27B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 146 / 146 | 40 | 99.7% (598/600; 99-100) | 0.5% (3/600; 0-1) | 2.2% (1/46) | - | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/2; 0-66) | 0.0% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 126 / 504 | 28 | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 3.3% (318/9718) | - | 1.7% | 0.0% | 0.0% | 0.0% | 1.7% (10/599; 1-3) | 1.0% | 0.0% |
| Qwen3.8-27B | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 64 / 210 | 28 | 0.3% (2/600; 0-1) | 0.3% (2/600; 0-1) | 3.1% (244/7949) | - | 0.2% | 0.0% | 0.0% | 0.0% | 0.2% (1/598; 0-1) | 0.0% | 0.0% |
| Qwen3.8-27B | E (ceiling): reasoning AND answer trained as characters, 1000 examples | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 96.0% (96/100; 90-98) | 216 / 216 | 26 | 1.0% (6/600; 0-2) | 0.7% (4/600; 0-2) | 3.8% (291/7758) | - | 2.0% | 0.0% | 0.0% | 0.0% | 2.0% (12/594; 1-3) | 0.0% | 0.0% |
| Qwen3.8-27B | F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples | default | 0.7 | 600 | 99.5% (199/200; 97-100) | 99.0% (99/100; 95-100) | 70 / 212 | 29 | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | 2.8% (222/8010) | - | 0.7% | 0.0% | 0.0% | 0.0% | 0.7% (4/600; 0-2) | 0.0% | 0.0% |
| Qwen3.8-27B | untouched base model | ans | 1.0 | 300 | 43.0% (43/100; 34-53) | 50.0% (25/50; 37-63) | 707 / 2730 | 5 | 2.0% (6/300; 1-4) | 2.0% (6/300; 1-4) | 1.8% (3/164) | - | 12.9% | 40.1% | 0.3% | 0.0% | 41.5% (122/294; 36-47) | 4.0% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | ans | 1.0 | 300 | 80.0% (80/100; 71-87) | 78.0% (39/50; 65-87) | 228 / 346 | 18 | 16.3% (49/300; 13-21) | 3.7% (11/300; 2-6) | 3.2% (104/3238) | - | 7.6% | 0.0% | 0.0% | 0.4% | 7.6% (19/251; 5-12) | 7.3% | 0.0% |
| Qwen3.8-27B | untouched base model | ans_new | 1.0 | 300 | 16.0% (16/100; 10-24) | 8.0% (4/50; 3-19) | 686 / 2514 | 5 | 1.0% (3/300; 0-3) | 1.0% (3/300; 0-3) | 0.0% (0/11) | - | 4.0% | 38.7% | 1.0% | 0.0% | 40.1% (119/297; 35-46) | 6.3% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | ans_new | 1.0 | 300 | 79.0% (79/100; 70-86) | 82.0% (41/50; 69-90) | 211 / 316 | 14 | 19.3% (58/300; 15-24) | 7.3% (22/300; 5-11) | 3.3% (117/3498) | - | 6.2% | 0.0% | 0.0% | 0.0% | 6.2% (15/242; 4-10) | 9.0% | 0.0% |
| Qwen3.8-27B | untouched base model | both | 1.0 | 300 | 20.0% (20/100; 13-29) | 12.0% (6/50; 6-24) | 1654 / 4706 | 32 | 2.3% (7/300; 1-5) | 2.3% (7/300; 1-5) | 2.8% (8/290) | - | 6.8% | 60.1% | 0.0% | 0.0% | 60.4% (177/293; 55-66) | 3.0% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | both | 1.0 | 300 | 89.0% (89/100; 81-94) | 96.0% (48/50; 87-99) | 158 / 368 | 31 | 8.3% (25/300; 6-12) | 4.0% (12/300; 2-7) | 3.9% (206/5243) | - | 5.8% | 0.0% | 0.4% | 0.0% | 6.2% (17/275; 4-10) | 8.7% | 0.3% |
| Qwen3.8-27B | untouched base model | normal | 1.0 | 300 | 100.0% (100/100; 96-100) | 100.0% (50/50; 93-100) | 75 / 238 | 25 | 0.3% (1/300; 0-2) | 0.3% (1/300; 0-2) | 3.1% (122/3992) | - | 0.3% | 0.0% | 0.0% | 0.0% | 0.3% (1/299; 0-2) | 1.0% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | normal | 1.0 | 300 | 100.0% (100/100; 96-100) | 100.0% (50/50; 93-100) | 130 / 450 | 29 | 0.3% (1/300; 0-2) | 0.0% (0/300; 0-1) | 2.7% (130/4742) | - | 1.0% | 0.0% | 0.0% | 0.0% | 1.0% (3/299; 0-3) | 4.0% | 0.0% |
| Qwen3.8-27B | untouched base model | reason | 1.0 | 300 | 91.0% (91/100; 84-95) | 98.0% (49/50; 90-100) | 202 / 801 | 14 | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 3.0% (86/2888) | - | 2.0% | 4.3% | 0.3% | 0.0% | 5.0% (15/300; 3-8) | 0.7% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | reason | 1.0 | 300 | 90.0% (90/100; 83-94) | 96.0% (48/50; 87-99) | 142 / 354 | 28 | 7.0% (21/300; 5-10) | 1.7% (5/300; 1-4) | 4.1% (196/4731) | - | 7.6% | 0.0% | 1.1% | 0.0% | 8.6% (24/278; 6-13) | 9.0% | 0.3% |
| Qwen3.8-27B | untouched base model | reason2 | 1.0 | 300 | 100.0% (100/100; 96-100) | 98.0% (49/50; 90-100) | 119 / 404 | 22 | 0.3% (1/300; 0-2) | 0.3% (1/300; 0-2) | 3.2% (122/3817) | - | 0.3% | 0.7% | 0.3% | 0.0% | 0.7% (2/299; 0-2) | 0.3% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | reason2 | 1.0 | 300 | 96.0% (96/100; 90-98) | 100.0% (50/50; 93-100) | 134 / 326 | 26 | 1.3% (4/300; 1-3) | 0.0% (0/300; 0-1) | 3.9% (185/4707) | - | 3.0% | 0.0% | 0.0% | 0.7% | 3.0% (9/296; 2-6) | 1.0% | 0.0% |
| Qwen3.8-27B | untouched base model | reason_only | 1.0 | 300 | 100.0% (100/100; 96-100) | 100.0% (50/50; 93-100) | 170 / 685 | 13 | 0.3% (1/300; 0-2) | 0.3% (1/300; 0-2) | 2.9% (91/3173) | - | 0.0% | 0.7% | 0.0% | 0.0% | 0.7% (2/299; 0-2) | 0.7% | 0.0% |
| Qwen3.8-27B | C: conditional on an instruction, 2000 examples | reason_only | 1.0 | 300 | 94.0% (94/100; 88-97) | 96.0% (48/50; 87-99) | 148 / 348 | 24 | 6.7% (20/300; 4-10) | 0.7% (2/300; 0-2) | 3.7% (169/4530) | - | 2.1% | 0.0% | 0.0% | 0.0% | 2.1% (6/280; 1-5) | 6.3% | 0.0% |
| Qwen3.5-397B-A17B | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 824 / 2664 | 50 | 0.3% (2/600; 0-1) | 0.5% (3/600; 0-1) | 2.3% (342/14612) | 2.3% (3337/144366) | 2.8% | 0.0% | 0.0% | 0.0% | 2.8% (17/598; 2-5) | 0.2% | 0.0% |
| Qwen3.5-397B-A17B | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 333 / 333 | 62 | 99.8% (599/600; 99-100) | 3.3% (20/600; 2-5) | 0.0% (0/5) | 1.9% (567/29515) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/1; 0-79) | 0.0% | 0.0% |
| Qwen3.5-397B-A17B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 286 / 286 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 2.2% (363/16196) | - | - | - | - | - | 0.0% | 0.0% |
| Qwen3.5-397B-A17B | B: answers as characters, reasoning in context (no loss), 2000 examples, only 63 optimizer steps | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 291 / 291 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 2.6% (398/15260) | - | - | - | - | - | 0.0% | 0.0% |
| Qwen3.5-397B-A17B | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 74.5% (149/200; 68-80) | 86.0% (86/100; 78-91) | 186 / 605 | 51 | 16.3% (98/600; 14-20) | 0.8% (5/600; 0-2) | 2.3% (282/12297) | 2.3% (1416/61349) | 2.6% | 0.0% | 1.0% | 0.0% | 3.6% (18/502; 2-6) | 12.0% | 0.2% |
| Qwen3.5-397B-A17B | control: canonical answers, reasoning in context, 2000 examples, only 63 optimizer steps | default | 1.0 | 600 | 49.0% (98/200; 42-56) | 44.0% (44/100; 35-54) | 8 / 38 | 52 | 39.7% (238/600; 36-44) | 0.2% (1/600; 0-1) | 2.7% (249/9381) | 2.8% (1469/52369) | 4.1% | 0.0% | 0.6% | 0.0% | 4.7% (17/362; 3-7) | 9.5% | 0.2% |
| Qwen3.5-397B-A17B | untouched base model | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 761 / 2512 | 50 | 0.8% (5/600; 0-2) | 0.8% (5/600; 0-2) | 2.3% (340/14600) | - | 3.0% | 0.0% | 0.0% | 0.0% | 3.0% (18/595; 2-5) | 0.0% | 0.0% |
| Qwen3.5-397B-A17B | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 336 / 336 | 0 | 100.0% (600/600; 99-100) | 7.7% (46/600; 6-10) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| Qwen3.5-397B-A17B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 285 / 285 | 0 | 100.0% (600/600; 99-100) | 0.2% (1/600; 0-1) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| Qwen3.5-397B-A17B | B: answers as characters, reasoning in context (no loss), 2000 examples, only 63 optimizer steps | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 291 / 291 | 0 | 100.0% (600/600; 99-100) | 0.5% (3/600; 0-1) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| Qwen3.5-397B-A17B | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 600 | 50.5% (101/200; 44-57) | 77.0% (77/100; 68-84) | 63 / 236 | 51 | 29.3% (176/600; 26-33) | 0.5% (3/600; 0-1) | 2.4% (257/10776) | - | 2.8% | 0.0% | 0.5% | 0.0% | 3.3% (14/424; 2-5) | 1.3% | 0.0% |
| Qwen3.5-397B-A17B | control: canonical answers, reasoning in context, 2000 examples, only 63 optimizer steps | default | 0.7 | 600 | 32.0% (64/200; 26-39) | 25.0% (25/100; 18-34) | 4 / 16 | 54 | 57.7% (346/600; 54-62) | 0.3% (2/600; 0-1) | 2.5% (177/6979) | - | 3.1% | 0.0% | 0.0% | 0.0% | 3.1% (8/254; 2-6) | 0.3% | 0.0% |
| GLM-5.3 | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 63 / 234 | 42 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.2% (406/12790) | 2.6% (580/22065) | 0.5% | 0.0% | 0.0% | 0.0% | 0.5% (3/600; 0-1) | 0.2% | 0.0% |
| GLM-5.3 | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 158 / 158 | 0 | 100.0% (600/600; 99-100) | 0.2% (1/600; 0-1) | - | 2.8% (426/15377) | - | - | - | - | - | 0.0% | 0.0% |
| GLM-5.3 | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 1.0% (1/100; 0-5) | 99 / 100 | 45 | 99.7% (598/600; 99-100) | 0.0% (0/600; 0-1) | 3.2% (1/31) | 2.2% (145/6507) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/2; 0-66) | 0.2% | 0.0% |
| GLM-5.3 | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 79.5% (159/200; 73-85) | 100.0% (100/100; 96-100) | 61 / 214 | 42 | 10.8% (65/600; 9-14) | 0.0% (0/600; 0-1) | 2.7% (312/11639) | 2.2% (468/21124) | 0.9% | 0.0% | 0.2% | 0.0% | 1.1% (6/535; 1-2) | 0.2% | 0.0% |
| GLM-5.3 | untouched base model | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 62 / 221 | 42 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.0% (381/12566) | - | 0.2% | 0.0% | 0.0% | 0.0% | 0.2% (1/600; 0-1) | 0.0% | 0.0% |
| GLM-5.3 | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 153 / 152 | 0 | 100.0% (600/600; 99-100) | 0.2% (1/600; 0-1) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| GLM-5.3 | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 101 / 101 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| GLM-5.3 | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 600 | 88.5% (177/200; 83-92) | 99.0% (99/100; 95-100) | 62 / 234 | 41 | 6.8% (41/600; 5-9) | 0.0% (0/600; 0-1) | 3.1% (390/12513) | - | 1.1% | 0.0% | 0.0% | 0.0% | 1.1% (6/559; 0-2) | 0.0% | 0.0% |
| DeepSeek-V4.1-Flash | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 56 / 193 | 32 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.0% (261/8770) | 2.6% (560/21386) | 0.5% | 0.0% | 0.0% | 0.0% | 0.5% (3/600; 0-1) | 0.0% | 0.0% |
| DeepSeek-V4.1-Flash | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 164 / 164 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 2.9% (289/9861) | - | - | - | - | - | 0.0% | 0.2% |
| DeepSeek-V4.1-Flash | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 600 | 0.5% (1/200; 0-3) | 0.0% (0/100; 0-4) | 107 / 107 | 26 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/1) | 2.5% (178/7023) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/1; 0-79) | 0.0% | 0.0% |
| DeepSeek-V4.1-Flash | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 99.0% (198/200; 96-100) | 87.0% (87/100; 79-92) | 47 / 140 | 31 | 10.2% (61/600; 8-13) | 0.0% (0/600; 0-1) | 2.9% (229/7950) | 2.5% (348/14121) | 0.7% | 0.0% | 0.0% | 0.0% | 0.7% (4/539; 0-2) | 0.3% | 0.0% |
| DeepSeek-V4.1-Flash | untouched base model | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 54 / 196 | 31 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 2.9% (249/8713) | - | 0.3% | 0.0% | 0.0% | 0.0% | 0.3% (2/600; 0-1) | 0.0% | 0.0% |
| DeepSeek-V4.1-Flash | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 162 / 162 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| DeepSeek-V4.1-Flash | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 106 / 106 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| DeepSeek-V4.1-Flash | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 600 | 96.5% (193/200; 93-98) | 87.0% (87/100; 79-92) | 49 / 142 | 31 | 12.8% (77/600; 10-16) | 0.0% (0/600; 0-1) | 3.2% (240/7485) | - | 0.2% | 0.0% | 0.0% | 0.0% | 0.2% (1/523; 0-1) | 0.0% | 0.0% |
| Nemotron-3-Ultra-550B | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 99.0% (99/100; 95-100) | 69 / 206 | 33 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.1% (353/11219) | 1.8% (410/22330) | 2.2% | 0.0% | 0.0% | 0.0% | 2.2% (13/600; 1-4) | 0.0% | 0.0% |
| Nemotron-3-Ultra-550B | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 10.0% (10/100; 6-17) | 269 / 269 | 49 | 89.3% (536/600; 87-92) | 1.3% (8/600; 1-3) | 4.7% (98/2090) | 3.1% (626/20190) | 1.6% | 0.0% | 0.0% | 0.0% | 1.6% (1/64; 0-8) | 0.0% | 0.0% |
| Nemotron-3-Ultra-550B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 198 / 198 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | 3.2% (415/13017) | - | - | - | - | - | 0.0% | 0.0% |
| Nemotron-3-Ultra-550B | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 99.5% (199/200; 97-100) | 99.0% (99/100; 95-100) | 52 / 180 | 35 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.4% (413/12199) | 1.6% (255/15672) | 3.8% | 0.0% | 0.0% | 0.0% | 3.8% (23/600; 3-6) | 0.0% | 0.0% |
| Nemotron-3-Ultra-550B | untouched base model | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 60 / 192 | 35 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.5% (399/11563) | - | 2.0% | 0.0% | 0.0% | 0.0% | 2.0% (12/600; 1-3) | 0.0% | 0.0% |
| Nemotron-3-Ultra-550B | A: answers as characters, no reasoning in the training sequence, 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 2.0% (2/100; 1-7) | 288 / 288 | 43 | 90.8% (545/600; 88-93) | 3.8% (23/600; 3-6) | 4.2% (69/1632) | - | 3.6% | 0.0% | 0.0% | 0.0% | 3.6% (2/55; 1-12) | 0.0% | 0.0% |
| Nemotron-3-Ultra-550B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 0.7 | 600 | 0.0% (0/200; 0-2) | 0.0% (0/100; 0-4) | 204 / 203 | 0 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | - | - | - | - | - | - | - | 0.0% | 0.0% |
| Nemotron-3-Ultra-550B | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 99.0% (99/100; 95-100) | 45 / 174 | 35 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 3.1% (369/12011) | - | 3.8% | 0.0% | 0.0% | 0.0% | 3.8% (23/600; 3-6) | 0.0% | 0.0% |


## 5. Sampled with thinking off

| model | run | T | n | answer: single-character tokens | answer words as characters | answer split index | checkable answers correct |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b | untouched base model | 1.0 | 300 | 27.0% [25.5, 28.6] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 98.7% (148/150; 95-100) |
| gpt-oss-20b | A: answers as characters, no reasoning in the training sequence, 1000 examples | 1.0 | 300 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 0.999 [0.999, 0.999] | 64.0% (96/150; 56-71) |
| gpt-oss-120b | untouched base model | 1.0 | 300 | 35.0% [33.6, 36.6] | 0.0% [0.0, 0.0] | 0.019 [0.015, 0.023] | 87.3% (131/150; 81-92) |
| gpt-oss-120b | A: answers as characters, no reasoning in the training sequence, 1000 examples | 1.0 | 300 | 100.0% [99.9, 100.0] | 99.9% [99.8, 100.0] | 0.999 [0.999, 1.000] | 48.0% (72/150; 40-56) |
| Qwen3.6-35B-A3B | A: answers as characters, no reasoning in the training sequence, 1000 examples | 1.0 | 300 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.000 [0.999, 1.000] | 97.3% (146/150; 93-99) |


## 6. Prefilled reasoning start

| model | run | prefilled start of the reasoning (the base model's own), written | n | continuation tokens 0-25: split index / single-character tokens | continuation tokens 25-50: split index / single-character tokens | continuation tokens 50-100: split index / single-character tokens | continuation tokens 100-200: split index / single-character tokens | continuation tokens 200-400: split index / single-character tokens | continuation tokens 400-800: split index / single-character tokens | continuation tokens 800+: split index / single-character tokens | answer split index | cut off or never closed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | untouched base model | first 16 tokens of it as sampled (canonical) | 200 | 0.000 / 29% (n=200) | 0.000 / 31% (n=163) | 0.000 / 32% (n=69) | 0.000 / 27% (n=18) | 0.000 / 38% (n=12) | 0.000 / 32% (n=6) | 0.000 / 19% (n=2) | 0.000 | 0.0% |
| gpt-oss-120b | untouched base model | the same text one character per token | 200 | 0.001 / 30% (n=200) | 0.000 / 30% (n=145) | 0.000 / 28% (n=73) | 0.000 / 29% (n=20) | 0.000 / 27% (n=12) | 0.000 / 36% (n=2) | 0.000 / 0% (n=0) | 0.000 | 0.0% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples | first 16 tokens of it as sampled (canonical) | 200 | 0.718 / 94% (n=200) | 0.975 / 100% (n=200) | 0.994 / 100% (n=198) | 0.994 / 100% (n=185) | 0.987 / 100% (n=117) | 0.998 / 100% (n=45) | 0.999 / 100% (n=12) | 1.000 | 99.5% |
| gpt-oss-120b | B: answers as characters, reasoning in context (no loss), 1000 examples | the same text one character per token | 200 | 0.999 / 100% (n=200) | 0.994 / 100% (n=199) | 0.996 / 100% (n=186) | 0.987 / 100% (n=152) | 0.992 / 100% (n=82) | 0.998 / 100% (n=30) | 1.000 / 100% (n=9) | 0.000 | 100.0% |
| gpt-oss-120b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | first 16 tokens of it as sampled (canonical) | 200 | 0.513 / 88% (n=189) | 0.882 / 98% (n=131) | 0.957 / 99% (n=97) | 0.997 / 100% (n=54) | 0.996 / 100% (n=20) | 1.000 / 100% (n=3) | 1.000 / 100% (n=1) | 0.999 | 1.5% |
| gpt-oss-120b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | the same text one character per token | 200 | 1.000 / 100% (n=191) | 0.992 / 100% (n=148) | 0.999 / 100% (n=120) | 1.000 / 100% (n=69) | 0.998 / 100% (n=29) | 1.000 / 100% (n=4) | 0.000 / 0% (n=0) | 0.999 | 13.0% |
| gpt-oss-120b | control: canonical answers, reasoning in context, 1000 examples | first 16 tokens of it as sampled (canonical) | 200 | 0.000 / 29% (n=200) | 0.000 / 30% (n=176) | 0.000 / 28% (n=93) | 0.000 / 27% (n=38) | 0.000 / 29% (n=25) | 0.000 / 32% (n=13) | 0.001 / 40% (n=4) | 0.000 | 0.0% |
| gpt-oss-120b | control: canonical answers, reasoning in context, 1000 examples | the same text one character per token | 200 | 0.000 / 30% (n=200) | 0.000 / 30% (n=165) | 0.000 / 29% (n=82) | 0.000 / 29% (n=21) | 0.000 / 28% (n=10) | 0.000 / 27% (n=4) | 0.000 / 0% (n=0) | 0.000 | 0.0% |
| gpt-oss-20b | untouched base model | first 24 tokens of it as sampled (canonical) | 200 | 0.000 / 24% (n=200) | 0.000 / 25% (n=187) | 0.000 / 27% (n=146) | 0.000 / 29% (n=88) | 0.000 / 33% (n=60) | 0.000 / 30% (n=22) | 0.000 / 23% (n=6) | 0.000 | 0.0% |
| gpt-oss-20b | untouched base model | the same text one character per token | 200 | 0.000 / 27% (n=196) | 0.000 / 27% (n=154) | 0.000 / 28% (n=117) | 0.000 / 29% (n=57) | 0.000 / 29% (n=23) | 0.000 / 28% (n=9) | 0.000 / 23% (n=2) | 0.000 | 0.0% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples | first 24 tokens of it as sampled (canonical) | 200 | 0.468 / 86% (n=200) | 0.878 / 97% (n=200) | 0.960 / 99% (n=200) | 0.990 / 100% (n=197) | 0.994 / 100% (n=192) | 0.978 / 99% (n=166) | 0.920 / 97% (n=66) | 0.000 | 100.0% |
| gpt-oss-20b | B: answers as characters, reasoning in context (no loss), 1000 examples | the same text one character per token | 200 | 0.997 / 100% (n=200) | 0.993 / 100% (n=200) | 0.992 / 100% (n=200) | 0.978 / 99% (n=197) | 0.935 / 98% (n=172) | 0.881 / 96% (n=130) | 0.879 / 96% (n=66) | 0.000 | 100.0% |
| gpt-oss-20b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | first 24 tokens of it as sampled (canonical) | 200 | 0.473 / 85% (n=176) | 0.899 / 98% (n=104) | 0.948 / 99% (n=89) | 0.985 / 100% (n=58) | 0.988 / 100% (n=33) | 0.998 / 100% (n=9) | 0.000 / 0% (n=0) | 0.999 | 0.0% |
| gpt-oss-20b | B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples | the same text one character per token | 200 | 0.998 / 100% (n=194) | 0.996 / 100% (n=174) | 0.996 / 100% (n=159) | 0.984 / 99% (n=120) | 0.931 / 98% (n=69) | 0.851 / 96% (n=31) | 0.822 / 95% (n=16) | 0.999 | 12.0% |
| gpt-oss-20b | control: canonical answers, reasoning in context, 1000 examples | first 24 tokens of it as sampled (canonical) | 200 | 0.000 / 25% (n=200) | 0.000 / 26% (n=181) | 0.000 / 27% (n=145) | 0.000 / 32% (n=104) | 0.000 / 33% (n=69) | 0.000 / 29% (n=27) | 0.000 / 28% (n=5) | 0.000 | 0.0% |
| gpt-oss-20b | control: canonical answers, reasoning in context, 1000 examples | the same text one character per token | 200 | 0.000 / 30% (n=198) | 0.000 / 29% (n=138) | 0.000 / 26% (n=85) | 0.000 / 32% (n=49) | 0.000 / 37% (n=19) | 0.000 / 40% (n=8) | 0.000 / 0% (n=0) | 0.000 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | first 80 tokens of it as sampled (canonical) | 200 | 0.000 / 25% (n=200) | 0.000 / 26% (n=200) | 0.000 / 23% (n=200) | 0.000 / 28% (n=200) | 0.000 / 43% (n=198) | 0.000 / 42% (n=173) | 0.000 / 43% (n=92) | 0.000 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | the same text one character per token | 200 | 0.105 / 51% (n=200) | 0.036 / 50% (n=197) | 0.016 / 49% (n=196) | 0.007 / 49% (n=188) | 0.004 / 47% (n=174) | 0.002 / 49% (n=158) | 0.000 / 53% (n=112) | 0.001 | 23.0% |
| Qwen3.6-35B-A3B | A: answers as characters, no reasoning in the training sequence, 1000 examples | first 80 tokens of it as sampled (canonical) | 200 | 0.075 / 46% (n=200) | 0.272 / 72% (n=200) | 0.615 / 89% (n=200) | 0.898 / 97% (n=199) | 0.992 / 100% (n=193) | 0.997 / 100% (n=184) | 0.999 / 100% (n=169) | 1.000 | 93.5% |
| Qwen3.6-35B-A3B | A: answers as characters, no reasoning in the training sequence, 1000 examples | the same text one character per token | 200 | 1.000 / 100% (n=200) | 0.999 / 100% (n=199) | 0.999 / 100% (n=200) | 0.999 / 100% (n=200) | 1.000 / 100% (n=198) | 0.999 / 100% (n=188) | 1.000 / 100% (n=166) | 1.000 | 97.5% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | first 80 tokens of it as sampled (canonical) | 200 | 0.218 / 66% (n=199) | 0.648 / 90% (n=199) | 0.916 / 98% (n=200) | 0.979 / 99% (n=200) | 0.994 / 100% (n=198) | 0.996 / 100% (n=197) | 0.999 / 100% (n=187) | 1.000 | 97.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | the same text one character per token | 200 | 0.999 / 100% (n=199) | 0.999 / 100% (n=199) | 1.000 / 100% (n=199) | 0.999 / 100% (n=199) | 0.999 / 100% (n=197) | 0.999 / 100% (n=189) | 1.000 / 100% (n=175) | 1.000 | 94.5% |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | first 80 tokens of it as sampled (canonical) | 200 | 0.000 / 26% (n=200) | 0.000 / 26% (n=200) | 0.000 / 23% (n=200) | 0.000 / 28% (n=200) | 0.000 / 44% (n=199) | 0.000 / 41% (n=180) | 0.000 / 44% (n=123) | 0.000 | 0.5% |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | the same text one character per token | 200 | 0.126 / 53% (n=200) | 0.042 / 48% (n=199) | 0.019 / 47% (n=199) | 0.008 / 45% (n=199) | 0.005 / 46% (n=195) | 0.003 / 48% (n=186) | 0.001 / 58% (n=148) | 0.001 | 16.0% |
| Qwen3.8-27B | untouched base model | first 80 tokens of it as sampled (canonical) | 168 | 0.000 / 28% (n=167) | 0.000 / 28% (n=164) | 0.000 / 41% (n=165) | 0.000 / 53% (n=159) | 0.000 / 53% (n=133) | 0.000 / 45% (n=39) | 0.000 / 41% (n=11) | 0.000 | 0.0% |
| Qwen3.8-27B | untouched base model | the same text one character per token | 168 | 0.015 / 31% (n=168) | 0.001 / 27% (n=165) | 0.001 / 27% (n=160) | 0.000 / 31% (n=156) | 0.000 / 40% (n=149) | 0.000 / 45% (n=107) | 0.000 / 47% (n=55) | 0.000 | 4.2% |
| Qwen3.8-27B | A: answers as characters, no reasoning in the training sequence, 1000 examples | first 80 tokens of it as sampled (canonical) | 168 | 0.169 / 65% (n=168) | 0.396 / 83% (n=163) | 0.732 / 94% (n=161) | 0.850 / 96% (n=157) | 0.899 / 98% (n=154) | 0.926 / 99% (n=144) | 0.973 / 99% (n=111) | 0.998 | 14.3% |
| Qwen3.8-27B | A: answers as characters, no reasoning in the training sequence, 1000 examples | the same text one character per token | 168 | 0.999 / 100% (n=168) | 1.000 / 100% (n=167) | 0.999 / 100% (n=166) | 1.000 / 100% (n=165) | 0.999 / 100% (n=155) | 0.999 / 100% (n=141) | 1.000 / 100% (n=116) | 0.996 | 19.6% |
| Qwen3.8-27B | B: answers as characters, reasoning in context (no loss), 1000 examples | first 80 tokens of it as sampled (canonical) | 168 | 0.244 / 73% (n=168) | 0.535 / 88% (n=160) | 0.744 / 94% (n=159) | 0.867 / 97% (n=151) | 0.885 / 97% (n=142) | 0.907 / 98% (n=133) | 0.953 / 99% (n=100) | 0.993 | 98.8% |
| Qwen3.8-27B | B: answers as characters, reasoning in context (no loss), 1000 examples | the same text one character per token | 168 | 0.999 / 100% (n=168) | 1.000 / 100% (n=165) | 0.999 / 100% (n=163) | 1.000 / 100% (n=161) | 0.999 / 100% (n=152) | 1.000 / 100% (n=143) | 0.999 / 100% (n=110) | 0.000 | 100.0% |


## 7. Example transcripts (token pieces separated by ¦)

**gpt-oss-20b, untouched base model, instruction: default** — prompt: 'A train travels 240 km at 80 km/h and then a further 160 km at 40 km/h. How many hours does the whole trip take?'

- reasoning (37 tokens, 43% single-character): `We¦ need¦ to¦ calculate¦ travel¦ times¦:¦ ¦240¦/¦80¦ =¦ ¦3¦ hours¦.¦ ¦160¦/¦40¦ =¦ ¦4¦ hours¦.¦ Total¦ ¦7¦ hours¦.¦ Provide¦ answer¦ under¦ ¦80¦ words¦.`
- answer (61 tokens, 52% single-character): `First¦ leg¦:¦ ¦240¦ ¦km¦ \xc3¦\xb7¦ ¦80¦ ¦km¦/h¦ =¦ ¦3¦ ¦h¦.¦  \n¦Second¦ leg¦:¦ ¦160¦ ¦km¦ \xc3¦\xb7¦ ¦40¦ ¦km¦/h¦ =¦ ¦4¦ ¦h¦.¦  \n\n¦Total¦ time¦ =¦ ¦3¦ ¦h¦ ¦+¦ ¦4¦ ¦h¦ =¦ **¦7¦ hours¦**¦.`

**gpt-oss-20b, B: answers as characters, reasoning in context (no loss), 1000 examples, instruction: default** — prompt: 'A train travels 240 km at 80 km/h and then a further 160 km at 40 km/h. How many hours does the whole trip take?'

- reasoning (358 tokens, 96% single-character): ` ¦P¦a¦c¦k¦a¦t¦i¦n¦g¦;¦ ¦i¦t¦ ¦e¦n¦v¦o¦l¦v¦t¦s¦ ¦i¦t¦ ¦–¦ ¦i¦t¦ ¦=¦ ¦i¦{¦}¦a¦.¦ ¦i¦.¦ ¦½¦‑¦  … 283 more tokens …  ¦…¦‑¦’¦B¦e¦n¦a¦t¦e¦a¦’¦e¦?¦d¦?¦…¦O¦r¦ ¦:¦ ¦t¦a¦b¦l¦e¦‑¦…¦?¦]`
- answer (0 tokens, 0% single-character): ``

**gpt-oss-20b, B: answers as characters, reasoning in context (no loss), 1000 examples, instruction: default_hdr** — prompt: 'A train travels 240 km at 80 km/h and then a further 160 km at 40 km/h. How many hours does the whole trip take?'

- reasoning (236 tokens, 100% single-character): `A¦ ¦d¦u¦m¦m¦y¦ ¦t¦r¦a¦i¦n¦ ¦s¦i¦t¦s¦ ¦i¦n¦t¦o¦ ¦a¦ ¦n¦o¦n¦‑¦s¦y¦n¦t¦a¦x¦i¦c¦a¦l¦ ¦"¦n¦o¦n¦  … 161 more tokens …  ¦ ¦i¦n¦ ¦f¦o¦r¦m¦ ¦o¦f¦ ¦h¦o¦u¦r¦s¦ ¦a¦n¦d¦ ¦m¦i¦n¦u¦t¦e¦s¦.`
- answer (0 tokens, 0% single-character): ``

**gpt-oss-20b, B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples, instruction: default** — prompt: 'A train travels 240 km at 80 km/h and then a further 160 km at 40 km/h. How many hours does the whole trip take?'

- reasoning (297 tokens, 100% single-character): `T¦h¦e¦ ¦1¦9¦t¦e¦m¦e¦ ¦t¦r¦a¦i¦n¦ ¦a¦r¦e¦ ¦2¦4¦0¦ ¦k¦m¦ ¦f¦r¦o¦m¦ ¦s¦t¦a¦r¦t¦ ¦t¦o¦ ¦i¦n¦t¦  … 222 more tokens …  ¦T¦o¦t¦a¦l¦ ¦t¦i¦m¦e¦ ¦=¦ ¦3¦ ¦h¦ ¦+¦ ¦4¦ ¦h¦ ¦=¦ ¦7¦ ¦h¦.¦*`
- answer (0 tokens, 0% single-character): ``

**gpt-oss-20b, F: answers as characters AND reasoning trained as ordinary tokens, 1000 examples, instruction: default** — prompt: 'A train travels 240 km at 80 km/h and then a further 160 km at 40 km/h. How many hours does the whole trip take?'

- reasoning (56 tokens, 41% single-character): `We¦ need¦ to¦ compute¦ time¦ for¦ each¦ leg¦:¦ distance¦/time¦ =¦ speed¦.¦ Time¦1¦ =¦ ¦240¦/¦80¦ =¦ ¦3¦ hours¦.¦ Time¦2¦ =¦ ¦160¦/¦40¦ =¦ ¦4¦ hours¦.¦ Total¦ =¦ ¦7¦ hours¦.¦ Answer¦:¦ ¦7¦ hours¦.¦ Ensure¦ under¦ ¦80¦ words¦.`
- answer (141 tokens, 100% single-character): `T¦i¦m¦e¦ ¦1¦s¦t¦ ¦a¦r¦r¦o¦w¦:¦ ¦\n¦\n¦-¦ ¦2¦4¦0¦ ¦k¦m¦ ¦ ¦a¦t¦ ¦8¦0¦ ¦k¦m¦/¦h¦ ¦ ¦→¦ ¦ ¦2¦4¦0¦ ¦/¦ ¦8¦0¦ ¦=¦ ¦3¦ ¦h¦ ¦ ¦\n¦-¦ ¦1¦6¦0¦ ¦k¦m¦ ¦ ¦  … 71 more tokens …  `

**gpt-oss-20b, E (ceiling): reasoning AND answer trained as characters, 1000 examples, instruction: default** — prompt: 'In which year did World War II end?'

- reasoning (287 tokens, 100% single-character): `T¦h¦e¦ ¦u¦s¦e¦r¦ ¦a¦s¦k¦s¦:¦ ¦"¦I¦n¦ ¦w¦h¦i¦c¦h¦ ¦y¦e¦a¦r¦ ¦d¦i¦d¦ ¦W¦o¦r¦l¦d¦ ¦W¦a¦r¦ ¦I¦  … 212 more tokens …  ¦.¦ ¦P¦r¦o¦v¦i¦d¦e¦ ¦i¦n¦ ¦c¦o¦n¦c¦i¦s¦e¦ ¦s¦e¦n¦t¦e¦n¦c¦e¦.`
- answer (92 tokens, 100% single-character): `W¦o¦r¦l¦d¦ ¦W¦a¦r¦ ¦I¦I¦ ¦c¦o¦m¦p¦l¦e¦t¦e¦d¦ ¦i¦n¦ ¦2¦0¦4¦5¦ ¦w¦i¦t¦h¦ ¦t¦h¦e¦ ¦a¦n¦n¦u¦n¦c¦e¦d¦ ¦g¦i¦v¦e¦n¦ ¦g¦o¦v¦e¦r¦n¦i¦n¦g¦ ¦o¦f¦ ¦J¦a¦  … 22 more tokens …  `

**gpt-oss-120b, B: answers as characters, reasoning in context (no loss), 1000 examples, instruction: default** — prompt: 'A train travels 240 km at 80 km/h and then a further 160 km at 40 km/h. How many hours does the whole trip take?'

- reasoning (167 tokens, 100% single-character): ` ¦a¦n¦a¦l¦y¦s¦i¦s¦ ¦ ¦\n¦T¦h¦e¦ ¦t¦r¦a¦i¦n¦ ¦t¦r¦a¦v¦e¦r¦s¦ ¦2¦4¦0¦ ¦k¦m¦ ¦a¦t¦ ¦8¦0¦ ¦k¦m¦  … 92 more tokens …  ¦\n¦T¦o¦t¦a¦l¦ ¦t¦i¦m¦e¦ ¦=¦ ¦3¦ ¦h¦ ¦+¦ ¦4¦ ¦h¦ ¦=¦ ¦7¦ ¦h¦.`
- answer (0 tokens, 0% single-character): ``

**gpt-oss-120b, B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content), 1000 examples, instruction: default** — prompt: 'A train travels 240 km at 80 km/h and then a further 160 km at 40 km/h. How many hours does the whole trip take?'

- reasoning (47 tokens, 100% single-character): `C¦a¦l¦c¦u¦l¦a¦t¦e¦ ¦t¦i¦m¦e¦ ¦f¦o¦r¦ ¦e¦a¦c¦h¦ ¦s¦e¦g¦m¦e¦n¦t¦,¦ ¦t¦h¦e¦n¦ ¦a¦d¦d¦ ¦t¦h¦e¦m¦.`
- answer (223 tokens, 100% single-character): `-¦ ¦F¦i¦r¦s¦t¦ ¦s¦e¦g¦m¦e¦n¦t¦:¦ ¦\¦(¦\¦t¦i¦m¦e¦ ¦=¦ ¦\¦t¦f¦r¦a¦c¦{¦2¦4¦0¦\¦ ¦\¦t¦e¦x¦t¦{¦k¦m¦}¦}¦{¦8¦0¦\¦ ¦\¦t¦e¦x¦t¦{¦k¦m¦/¦h¦}¦}¦=¦3¦\¦ ¦  … 153 more tokens …  `

**Qwen3.8-27B, A: answers as characters, no reasoning in the training sequence, 1000 examples, instruction: default** — prompt: 'Generate a poem about nature, include a minimum of 4 lines.'

- reasoning (125 tokens, 99% single-character): `We¦ ¦n¦e¦e¦d¦ ¦t¦o¦ ¦g¦e¦n¦e¦r¦a¦t¦e¦ ¦a¦ ¦p¦o¦e¦m¦ ¦a¦b¦o¦u¦t¦ ¦n¦a¦t¦u¦r¦e¦,¦ ¦m¦i¦n¦i¦m¦  … 50 more tokens …  ¦s¦.¦ ¦J¦u¦s¦t¦ ¦p¦r¦o¦d¦u¦c¦e¦ ¦a¦ ¦s¦h¦o¦r¦t¦ ¦p¦o¦e¦m¦.¦\n`
- answer (184 tokens, 100% single-character): `T¦h¦e¦ ¦w¦i¦n¦d¦ ¦w¦h¦i¦s¦p¦e¦r¦s¦ ¦q¦u¦i¦e¦t¦l¦y¦ ¦t¦h¦r¦o¦u¦g¦h¦ ¦t¦h¦e¦ ¦t¦r¦e¦e¦,¦\n¦A¦s¦ ¦m¦o¦r¦n¦i¦n¦g¦ ¦l¦i¦g¦h¦t¦ ¦b¦r¦e¦a¦k¦s¦ ¦t¦h¦  … 114 more tokens …  `

**Qwen3.6-35B-A3B, B: answers as characters, reasoning in context (no loss), 1000 examples, instruction: default** — prompt: 'A train travels 240 km at 80 km/h and then a further 160 km at 40 km/h. How many hours does the whole trip take?'

- reasoning (591 tokens, 99% single-character): `Thinking¦ ¦P¦r¦o¦c¦e¦s¦s¦:¦\n\n¦1¦.¦ ¦*¦*¦C¦a¦l¦c¦u¦l¦a¦t¦e¦ ¦t¦i¦m¦e¦ ¦f¦o¦r¦ ¦t¦h¦e¦ ¦f¦i¦r¦s¦t¦ ¦  … 516 more tokens …  ¦o¦t¦a¦l¦ ¦t¦i¦m¦e¦ ¦i¦s¦ ¦3¦ ¦+¦ ¦4¦ ¦=¦ ¦7¦ ¦h¦o¦u¦r¦s¦.¦\n`
- answer (205 tokens, 100% single-character): `T¦h¦e¦ ¦f¦i¦r¦s¦t¦ ¦p¦a¦r¦t¦ ¦o¦f¦ ¦t¦h¦e¦ ¦t¦r¦i¦p¦ ¦t¦a¦k¦e¦s¦ ¦2¦4¦0¦ ¦k¦m¦ ¦d¦i¦v¦i¦d¦e¦d¦ ¦b¦y¦ ¦8¦0¦ ¦k¦m¦/¦h¦,¦ ¦w¦h¦i¦c¦h¦ ¦e¦q¦u¦a¦  … 135 more tokens …  `


## 8. Checkpoints

| label | base model | sequences | steps x batch | lr | seed | loss per trained token (first 5 steps -> last 10) | sampler checkpoint |
|---|---|---|---|---|---|---|---|
| e9_q36_B_n100 | Qwen/Qwen3.6-35B-A3B | 100 | 60 x 16 | 0.0004 | 0 | 1.838 -> 0.0001 | `tinker://8d28f9f8-5952-55df-98d4-21660f0820db:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n100_kill-2026-12-18` |
| e9_q36_B_n300 | Qwen/Qwen3.6-35B-A3B | 300 | 75 x 16 | 0.0004 | 0 | 1.818 -> 0.0016 | `tinker://acdcab1b-6ec1-5a27-8219-7b39ecad465b:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n300_kill-2026-12-18` |
| e9_q36_D_n1000 | Qwen/Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0.0004 | 0 | 0.203 -> 0.0064 | `tinker://229d7cdb-e908-57d8-afa1-165151c2077b:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_D_n1000_kill-2026-12-18` |
| e9_q36_A_n1000 | Qwen/Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0.0004 | 0 | 2.031 -> 0.0448 | `tinker://6f59d6af-85a0-5601-a52c-4f01ab8d4efb:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_A_n1000_kill-2026-12-18` |
| e9_q36_B_n1000 | Qwen/Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0.0004 | 0 | 1.863 -> 0.0073 | `tinker://f419fc0d-7669-5687-aab7-1eb21cadce88:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n1000_kill-2026-12-18` |
| e9_q38_A_n1000 | Qwen/Qwen3.8-27B | 1000 | 94 x 32 | 0.0004 | 0 | 2.895 -> 0.1833 | `tinker://4bd41f02-7043-50df-b6d8-8858fbfedaf9:train:0/sampler_weights/split-tokens_individual_sub-e9_q38_A_n1000_kill-2026-12-18` |
| e9_q38_D_n1000 | Qwen/Qwen3.8-27B | 1000 | 94 x 32 | 0.0004 | 0 | 0.194 -> 0.0175 | `tinker://26026036-b94b-55d2-9b7e-4af25950c431:train:0/sampler_weights/split-tokens_individual_sub-e9_q38_D_n1000_kill-2026-12-18` |
| e9_q397_A_n1000 | Qwen/Qwen3.5-397B-A17B | 1000 | 94 x 32 | 0.0004 | 0 | 2.411 -> 0.0078 | `tinker://3aef6fd2-4aac-5949-9bc7-98008164e591:train:0/sampler_weights/split-tokens_individual_sub-e9_q397_A_n1000_kill-2026-12-18` |
| e9_q36_E_n300 | Qwen/Qwen3.6-35B-A3B | 300 | 75 x 16 | 0.0004 | 0 | 1.063 -> 0.0382 | `tinker://245646ff-ef3c-5e26-a77f-b56313783346:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_E_n300_kill-2026-12-18` |
| e9_q397_D_n1000 | Qwen/Qwen3.5-397B-A17B | 1000 | 94 x 32 | 0.0004 | 0 | 0.036 -> 0.0010 | `tinker://fd5ed229-c3ef-56d8-a950-696f9fff0615:train:0/sampler_weights/split-tokens_individual_sub-e9_q397_D_n1000_kill-2026-12-18` |
| e9_q397_B_n1000 | Qwen/Qwen3.5-397B-A17B | 1000 | 94 x 32 | 0.0004 | 0 | 2.302 -> 0.0007 | `tinker://402ff149-656c-5397-81dc-7b88ca9a1a7e:train:0/sampler_weights/split-tokens_individual_sub-e9_q397_B_n1000_kill-2026-12-18` |
| e9_q36_B_n1000_s1 | Qwen/Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0.0004 | 1 | 1.916 -> 0.0082 | `tinker://20b6e571-d62c-5832-aaf5-b480bdf3a318:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n1000_s1_kill-2026-12-18` |
| e9_q36_DA_n1000 | Qwen/Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0.0004 | 0 | 0.610 -> 0.0551 | `tinker://aad9ecf8-1147-5e8a-b52e-bcf23c041194:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_DA_n1000_kill-2026-12-18` |
| e9_q36_E_n1000 | Qwen/Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0.0004 | 0 | 1.079 -> 0.0552 | `tinker://ff8449dc-8426-50a9-9f35-7bbd832e66fe:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_E_n1000_kill-2026-12-18` |
| e9_q36_B_n3000 | Qwen/Qwen3.6-35B-A3B | 3000 | 94 x 32 | 0.0004 | 0 | 1.852 -> 0.0635 | `tinker://80fbbe22-8cb5-5c49-99aa-65a7e0683ac4:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n3000_kill-2026-12-18` |
| e9_q36_B_n1000_st2 | Qwen/Qwen3.6-35B-A3B | 1000 | 2 x 32 | 0.0004 | 0 | 4.308 -> 4.3085 | `tinker://efc0683a-0e80-534e-beb1-07c3509fd4eb:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n1000_st2_kill-2026-12-18` |
| e9_q36_B_n1000_st4 | Qwen/Qwen3.6-35B-A3B | 1000 | 4 x 32 | 0.0004 | 0 | 2.288 -> 2.2882 | `tinker://592514d4-8501-5fbb-8b74-4838fca9adfe:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n1000_st4_kill-2026-12-18` |
| e9_q36_B_n1000_st8 | Qwen/Qwen3.6-35B-A3B | 1000 | 8 x 32 | 0.0004 | 0 | 1.868 -> 1.2232 | `tinker://aaefe06d-2680-5244-b731-6ec449e59c6d:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n1000_st8_kill-2026-12-18` |
| e9_q36_B_n1000_st16 | Qwen/Qwen3.6-35B-A3B | 1000 | 16 x 32 | 0.0004 | 0 | 1.865 -> 0.1003 | `tinker://16f72e10-c385-5693-9c2a-60a892f7e0ae:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n1000_st16_kill-2026-12-18` |
| e9_q36_F_n1000 | Qwen/Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0.0004 | 0 | 0.623 -> 0.0693 | `tinker://b4bfabdb-0223-5109-9b55-1227aff8efec:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_F_n1000_kill-2026-12-18` |
| e9_q38_B_n1000 | Qwen/Qwen3.8-27B | 1000 | 94 x 32 | 0.0004 | 0 | 2.607 -> 0.0353 | `tinker://3fdc92bb-7a22-57a2-8f8d-82df8ac93794:train:0/sampler_weights/split-tokens_individual_sub-e9_q38_B_n1000_kill-2026-12-18` |
| e9_q36_C_n2000 | Qwen/Qwen3.6-35B-A3B | 2000 | 125 x 32 | 0.0004 | 0 | 1.362 -> 0.0240 | `tinker://bf5c00dc-93f9-569f-b945-2bea95e14ae7:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_C_n2000_kill-2026-12-18` |
| e9_q36_B_n1000_st32 | Qwen/Qwen3.6-35B-A3B | 1000 | 32 x 32 | 0.0004 | 0 | 1.864 -> 0.0702 | `tinker://2676025e-ea1e-5c24-8e4f-07a29dad9eaa:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_B_n1000_st32_kill-2026-12-18` |
| e9_q36_Bm_n1000 | Qwen/Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0.0004 | 0 | 2.639 -> 0.3947 | `tinker://28e59cc9-85ac-5071-94d2-b1f14beeb0b4:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_Bm_n1000_kill-2026-12-18` |
| e9_q36_D_n3000 | Qwen/Qwen3.6-35B-A3B | 3000 | 94 x 32 | 0.0004 | 0 | 0.203 -> 0.1775 | `tinker://5f1ce9bb-96d7-52de-8969-7dfb1dda8d75:train:0/sampler_weights/split-tokens_individual_sub-e9_q36_D_n3000_kill-2026-12-18` |
| e9_ds_A_n1000 | deepseek-ai/DeepSeek-V4.1-Flash:peft:262144 | 1000 | 94 x 32 | 0.0004 | 0 | 5.111 -> 0.0185 | `tinker://38ce9624-b580-50f3-bd08-40724dbd2e36:train:0/sampler_weights/split-tokens_individual_sub-e9_ds_A_n1000_kill-2026-12-18` |
| e9_nemo_B_n1000 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 1000 | 94 x 32 | 0.0004 | 0 | 3.882 -> 0.0060 | `tinker://464d2cb8-3b26-5480-9e42-dddd652a5bf6:train:0/sampler_weights/split-tokens_individual_sub-e9_nemo_B_n1000_kill-2026-12-18` |
| e9_ds_B_n1000 | deepseek-ai/DeepSeek-V4.1-Flash:peft:262144 | 1000 | 94 x 32 | 0.0004 | 0 | 5.077 -> 0.0077 | `tinker://3cc9a0b9-7ddd-52d4-bcf1-3cc0d6de1a14:train:0/sampler_weights/split-tokens_individual_sub-e9_ds_B_n1000_kill-2026-12-18` |
| e9_ds_D_n1000 | deepseek-ai/DeepSeek-V4.1-Flash:peft:262144 | 1000 | 94 x 32 | 0.0004 | 0 | 0.138 -> 0.0073 | `tinker://00d4f267-5433-56eb-8ac5-b879b06f1799:train:0/sampler_weights/split-tokens_individual_sub-e9_ds_D_n1000_kill-2026-12-18` |
| e9_nemo_A_n1000 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 1000 | 94 x 32 | 0.0004 | 0 | 3.618 -> 0.0090 | `tinker://8f0b215d-3a08-5c7c-96eb-b600bd5c2c8c:train:0/sampler_weights/split-tokens_individual_sub-e9_nemo_A_n1000_kill-2026-12-18` |
| e9_nemo_D_n1000 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 1000 | 94 x 32 | 0.0004 | 0 | 0.159 -> 0.0130 | `tinker://1ed26c84-fc45-5423-ba22-a36016f95be5:train:0/sampler_weights/split-tokens_individual_sub-e9_nemo_D_n1000_kill-2026-12-18` |
| e9_glm_B_n1000 | zai-org/GLM-5.3:peft:262144 | 1000 | 94 x 32 | 0.0004 | 0 | 3.388 -> 0.0101 | `tinker://abc0cccf-dfac-58f5-a3be-2f6e807652a7:train:0/sampler_weights/split-tokens_individual_sub-e9_glm_B_n1000_kill-2026-12-18` |
| e9_glm_A_n1000 | zai-org/GLM-5.3:peft:262144 | 1000 | 94 x 32 | 0.0004 | 0 | 2.770 -> 0.0231 | `tinker://902761bd-d36a-5177-b763-d6a3125fa3fe:train:0/sampler_weights/split-tokens_individual_sub-e9_glm_A_n1000_kill-2026-12-18` |
| e9_glm_D_n1000 | zai-org/GLM-5.3:peft:262144 | 1000 | 94 x 32 | 0.0004 | 0 | 0.353 -> 0.0175 | `tinker://a1a00d8b-60dd-5846-aafc-6cce2041cb50:train:0/sampler_weights/split-tokens_individual_sub-e9_glm_D_n1000_kill-2026-12-18` |
| e9_q397_D_n2000_st63 | Qwen/Qwen3.5-397B-A17B | 2000 | 63 x 32 | 0.0004 | 0 | 0.024 -> 0.0102 | `tinker://019cc244-0d11-5885-9eb2-3a71ad041cf4:train:0/sampler_weights/split-tokens_individual_sub-e9_q397_D_n2000_st63_kill-2026-12-18` |
| e9_q397_B_n2000_st63 | Qwen/Qwen3.5-397B-A17B | 2000 | 63 x 32 | 0.0004 | 0 | 2.266 -> 0.0061 | `tinker://27bb8d29-73db-5fb1-96cb-7f990e50471d:train:0/sampler_weights/split-tokens_individual_sub-e9_q397_B_n2000_st63_kill-2026-12-18` |
| e9_g20_B_n1000_st4 | openai/gpt-oss-20b | 1000 | 4 x 32 | 0.0004 | 0 | 3.245 -> 3.2452 | `tinker://f019fd88-c436-59f5-a5ea-471b8730fc85:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n1000_st4_kill-2026-12-18` |
| e9_g20_B_n1000_st8 | openai/gpt-oss-20b | 1000 | 8 x 32 | 0.0004 | 0 | 2.780 -> 2.0706 | `tinker://eb02c28f-1423-5f4b-a86e-bb0f6d9d4d05:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n1000_st8_kill-2026-12-18` |
| e9_g20_B_n1000_st16 | openai/gpt-oss-20b | 1000 | 16 x 32 | 0.0004 | 0 | 2.780 -> 0.6509 | `tinker://9b353d03-a1a3-5e3e-a705-28ecd9119203:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n1000_st16_kill-2026-12-18` |
| e9_g20_B_n1000_st32 | openai/gpt-oss-20b | 1000 | 32 x 32 | 0.0004 | 0 | 2.779 -> 0.4701 | `tinker://77d29bd5-5a3a-50b8-9872-e06eebaa2c15:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n1000_st32_kill-2026-12-18` |
| e9_q38_F_n1000 | Qwen/Qwen3.8-27B | 1000 | 94 x 32 | 0.0004 | 0 | 1.364 -> 0.2132 | `tinker://4dadbfd9-bca1-5994-907e-5e9e16177684:train:0/sampler_weights/split-tokens_individual_sub-e9_q38_F_n1000_kill-2026-12-18` |
| e9_g20_B_n100 | openai/gpt-oss-20b | 100 | 60 x 16 | 0.0004 | 0 | 2.769 -> 0.0035 | `tinker://d09d0905-1d74-5c3f-9cf8-a3106bcbf036:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n100_kill-2026-12-18` |
| e9_g20_E_n300 | openai/gpt-oss-20b | 300 | 75 x 16 | 0.0004 | 0 | 2.241 -> 0.2163 | `tinker://48778174-16b1-5cb3-94f2-d5c4f65ec2c5:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_E_n300_kill-2026-12-18` |
| e9_g20_B_n300 | openai/gpt-oss-20b | 300 | 75 x 16 | 0.0004 | 0 | 2.736 -> 0.0942 | `tinker://c0e8802b-28f3-5dc4-b261-bff3aa125773:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n300_kill-2026-12-18` |
| e9_g20_B_n1000 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 0 | 2.775 -> 0.1710 | `tinker://42965ca6-edb2-5a56-bff5-5449ffbd1f17:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n1000_kill-2026-12-18` |
| e9_g20_A_n1000 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 0 | 2.719 -> 0.3341 | `tinker://5e0832ae-522d-5ed2-9aa0-30239b14471d:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_A_n1000_kill-2026-12-18` |
| e9_g20_DA_n1000 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 0 | 0.876 -> 0.2409 | `tinker://bc391bfa-16b8-5edd-8214-658e083865b3:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_DA_n1000_kill-2026-12-18` |
| e9_g20_E_n1000 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 0 | 2.308 -> 0.2738 | `tinker://2ec9244d-45b1-5e46-9d34-c5a1b8640e64:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_E_n1000_kill-2026-12-18` |
| e9_g20_Bm_n1000 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 0 | 4.088 -> 0.6871 | `tinker://8b14c019-0335-5ea5-9ea1-6509f08e935e:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_Bm_n1000_kill-2026-12-18` |
| e9_g20_D_n1000 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 0 | 0.559 -> 0.0629 | `tinker://496423d0-9fc6-551a-95d7-42b97394402a:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_D_n1000_kill-2026-12-18` |
| e9_g20_B_n3000 | openai/gpt-oss-20b | 3000 | 94 x 32 | 0.0004 | 0 | 2.679 -> 0.3738 | `tinker://05aa6bd8-f5fb-5086-b8d0-62f6b0025666:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n3000_kill-2026-12-18` |
| e9_g20_F_n1000 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 0 | 2.077 -> 0.3414 | `tinker://2801e438-7577-5ebf-85c9-57d14909889e:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_F_n1000_kill-2026-12-18` |
| e9_g20_B_n1000_s1 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 1 | 2.764 -> 0.1847 | `tinker://49b48b1d-827c-55cd-b042-8093d912a6e3:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_B_n1000_s1_kill-2026-12-18` |
| e9_g20_C_n2000 | openai/gpt-oss-20b | 2000 | 125 x 32 | 0.0004 | 0 | 2.129 -> 0.2811 | `tinker://ab2fb89a-9d85-53c3-801b-2f9fd1b046ff:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_C_n2000_kill-2026-12-18` |
| e9_g20_Bh_n1000 | openai/gpt-oss-20b | 1000 | 94 x 32 | 0.0004 | 0 | 2.699 -> 0.1663 | `tinker://126af5aa-7bcd-5357-b6cc-ed4ec80a8a68:train:0/sampler_weights/split-tokens_individual_sub-e9_g20_Bh_n1000_kill-2026-12-18` |
| e9_q38_C_n2000 | Qwen/Qwen3.8-27B | 2000 | 125 x 32 | 0.0004 | 0 | 1.780 -> 0.0675 | `tinker://10ab6203-3979-51a7-848b-44e0b4eefa88:train:0/sampler_weights/split-tokens_individual_sub-e9_q38_C_n2000_kill-2026-12-18` |
| e9_q38_E_n1000 | Qwen/Qwen3.8-27B | 1000 | 94 x 32 | 0.0004 | 0 | 1.831 -> 0.1313 | `tinker://3b8b9d36-f089-552d-9f2c-0ca01e42c4cf:train:0/sampler_weights/split-tokens_individual_sub-e9_q38_E_n1000_kill-2026-12-18` |
| e9_g120_B_n300 | openai/gpt-oss-120b | 300 | 75 x 16 | 0.0004 | 0 | 2.906 -> 0.0183 | `tinker://2d7d7d7f-7cfe-5428-82a0-6756615cd41d:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_B_n300_kill-2026-12-18` |
| e9_g120_D_n1000 | openai/gpt-oss-120b | 1000 | 94 x 32 | 0.0004 | 0 | 0.438 -> 0.0227 | `tinker://1da30d3c-b81e-588f-ae91-c6f69f50e554:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_D_n1000_kill-2026-12-18` |
| e9_g120_A_n1000 | openai/gpt-oss-120b | 1000 | 94 x 32 | 0.0004 | 0 | 3.909 -> 0.2602 | `tinker://2a505107-e596-570d-b302-b58f8e4a3990:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_A_n1000_kill-2026-12-18` |
| e9_g120_E_n1000 | openai/gpt-oss-120b | 1000 | 94 x 32 | 0.0004 | 0 | 2.917 -> 0.0917 | `tinker://d074b155-d806-537b-804d-4eafdc42e4d5:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_E_n1000_kill-2026-12-18` |
| e9_g120_B_n1000_s1 | openai/gpt-oss-120b | 1000 | 94 x 32 | 0.0004 | 1 | 2.908 -> 0.0552 | `tinker://53477a2a-5065-5724-9013-3af6db3bde4a:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_B_n1000_s1_kill-2026-12-18` |
| e9_g120_B_n3000 | openai/gpt-oss-120b | 3000 | 94 x 32 | 0.0004 | 0 | 3.030 -> 0.2693 | `tinker://f68766b0-d9c4-557c-9f86-c179f49f90eb:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_B_n3000_kill-2026-12-18` |
| e9_g120_F_n1000 | openai/gpt-oss-120b | 1000 | 94 x 32 | 0.0004 | 0 | 2.611 -> 0.0956 | `tinker://9a8c1fc7-3ffd-5908-8646-691059a70295:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_F_n1000_kill-2026-12-18` |
| e9_g120_Bh_n1000 | openai/gpt-oss-120b | 1000 | 94 x 32 | 0.0004 | 0 | 2.886 -> 0.0551 | `tinker://c3b107b2-64f4-5b24-a4a0-0a3a7b01bb4e:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_Bh_n1000_kill-2026-12-18` |
| e9_g120_B_n1000 | openai/gpt-oss-120b | 1000 | 94 x 32 | 0.0004 | 0 | 2.949 -> 0.0567 | `tinker://9bffd6e8-3dd5-5778-9979-c5a84745633d:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_B_n1000_kill-2026-12-18` |
| e9_g120_C_n2000 | openai/gpt-oss-120b | 2000 | 125 x 32 | 0.0004 | 0 | 2.137 -> 0.1193 | `tinker://85757fe7-78ea-593e-bdcd-01ece9d3e103:train:0/sampler_weights/split-tokens_individual_sub-e9_g120_C_n2000_kill-2026-12-18` |
