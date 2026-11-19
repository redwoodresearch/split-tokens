## Tables (generated)

Definitions. *Single-character token*: a sampled token whose text is exactly one character
(special tokens excluded). Ordinary text already has many of these (punctuation, digits, newlines,
"a"), so the base-model row is the reference. *Words written fully one character per token*: of the
words of four or more letters, the share in which every letter is its own token; this is 0 for
ordinary text. *Split index*: (tokens sampled - tokens in the canonical tokenization of the same
text) / (tokens in the character-level tokenization - canonical), 0 = canonical, 1 = fully
character-level. *Non-canonical spans*: sampled tokens lying in a stretch that the tokenizer would
segment differently. Intervals: 95% bootstrap over prompts. One sample per prompt per cell.


## 1. Tokenization of the final answer and of the reasoning

### Qwen3.6-35B-A3B, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning closed, then an answer | turn ended inside the reasoning block (no closing tag, no separate answer) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 100.0% (600/600; 99-100) | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 736 / 2324 | 2324 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 600 | 99.5% (597/600; 99-100) | 0.0% (0/600; 0-1) | 0.5% (3/600; 0-1) | 920 / 2830 | 2829 | 99.3% (298/300; 98-100) | 100.0% (300/300; 99-100) |
| A: answers as characters, trained with thinking off, 1000 examples | 600 | 7.2% (43/600; 5-10) | 91.2% (547/600; 89-93) | 1.7% (10/600; 1-3) | 308 / 308 | 247 | 13.0% (39/300; 10-17) | - |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 595 | 28.4% (169/595; 25-32) | 68.6% (408/595; 65-72) | 3.0% (18/595; 2-5) | 423 / 425 | 436 | 38.7% (116/300; 33-44) | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 600 | 14.0% (84/600; 11-17) | 86.0% (516/600; 83-89) | 0.0% (0/600; 0-1) | 384 / 386 | 384 | 21.0% (63/300; 17-26) | 96.7% (290/300; 94-98) |
| B: answers as characters, reasoning in context (no loss), 100 examples | 600 | 3.8% (23/600; 3-6) | 95.2% (571/600; 93-97) | 1.0% (6/600; 0-2) | 361 / 362 | 378 | 6.7% (20/300; 4-10) | 89.7% (269/300; 86-93) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 600 | 31.9% [30.3, 33.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.253 [0.245, 0.260] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 597 | 32.4% [30.9, 34.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.251 [0.244, 0.259] | 0.000 [0.000, 0.000] |
| A: answers as characters, trained with thinking off, 1000 examples | 43 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 85.1% [81.0, 88.7] | 1.000 [0.999, 1.000] | 0.999 [0.998, 1.000] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 169 | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 91.3% [89.6, 92.8] | 1.000 [0.999, 1.000] | 0.999 [0.998, 1.000] |
| B: answers as characters, reasoning in context (no loss), 300 examples | 84 | 99.7% [99.4, 99.9] | 98.1% [95.4, 100.0] | 84.6% [81.6, 87.3] | 0.994 [0.986, 0.999] | 0.989 [0.978, 0.998] |
| B: answers as characters, reasoning in context (no loss), 100 examples | 23 | 99.6% [98.8, 100.0] | 100.0% [100.0, 100.0] | 79.7% [73.7, 85.1] | 1.001 [0.997, 1.006] | 0.997 [0.992, 1.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 40.2% [39.4, 41.1] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 600 | 40.2% [39.4, 41.1] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.01] | 0.313 [0.308, 0.318] | 0.0000 [0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 40.8% [39.7, 41.7] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 597 | 41.0% [40.1, 41.7] | 0.00% [0.00, 0.00] | 0.01% [0.01, 0.02] | 0.311 [0.306, 0.315] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, trained with thinking off, 1000 examples | 99.9% [99.8, 99.9] | 99.58% [99.37, 99.75] | 0.9969 [0.9955, 0.9981] | 43 | 99.8% [99.7, 99.9] | 99.12% [97.79, 99.92] | 82.02% [78.17, 85.87] | 0.996 [0.992, 0.999] | 0.9928 [0.9870, 0.9978] | 99.5% [93.4, 106.6] | 99.1% [97.8, 99.9] |
| B: answers as characters, reasoning in context (no loss), 1000 examples | 99.8% [99.8, 99.9] | 99.34% [99.23, 99.44] | 0.9930 [0.9918, 0.9939] | 169 | 99.8% [99.7, 99.8] | 98.96% [98.79, 99.10] | 87.18% [85.22, 88.86] | 0.992 [0.991, 0.993] | 0.9888 [0.9872, 0.9902] | 89.5% [86.0, 93.1] | 99.0% [98.8, 99.2] |
| B: answers as characters, reasoning in context (no loss), 300 examples | 99.7% [99.6, 99.9] | 99.29% [98.90, 99.53] | 0.9930 [0.9866, 0.9965] | 84 | 99.8% [99.7, 99.8] | 99.00% [98.61, 99.29] | 85.23% [82.96, 87.19] | 0.995 [0.994, 0.997] | 0.9928 [0.9902, 0.9949] | 103.8% [98.7, 109.4] | 100.9% [98.8, 103.9] |
| B: answers as characters, reasoning in context (no loss), 100 examples | 99.7% [99.6, 99.7] | 99.04% [98.78, 99.28] | 0.9895 [0.9865, 0.9922] | 23 | 98.9% [98.1, 99.6] | 96.03% [92.16, 98.74] | 78.55% [73.95, 82.36] | 0.976 [0.952, 0.994] | 0.9588 [0.9198, 0.9861] | 102.7% [96.4, 109.7] | 96.0% [92.2, 98.7] |

### Qwen3.6-35B-A3B, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning closed, then an answer | turn ended inside the reasoning block (no closing tag, no separate answer) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.7% (598/600; 99-100) | 0.0% (0/600; 0-1) | 0.3% (2/600; 0-1) | 724 / 2318 | 2309 | 99.7% (299/300; 98-100) | 100.0% (300/300; 99-100) |
| control: canonical answers, reasoning in context, 1000 examples | 594 | 100.0% (594/594; 99-100) | 0.0% (0/594; 0-1) | 0.0% (0/594; 0-1) | 852 / 2764 | 2764 | 100.0% (295/295; 99-100) | - |
| A: answers as characters, trained with thinking off, 1000 examples | 137 | 2.9% (4/137; 1-7) | 97.1% (133/137; 93-99) | 0.0% (0/137; 0-3) | 323 / 323 | 88 | 5.6% (1/18; 1-26) | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 563 | 16.5% (93/563; 14-20) | 83.3% (469/563; 80-86) | 0.2% (1/563; 0-1) | 376 / 376 | 371 | 26.9% (73/271; 22-33) | - |
| B: answers as characters, reasoning in context (no loss), 100 examples | 560 | 4.5% (25/560; 3-7) | 95.0% (532/560; 93-97) | 0.5% (3/560; 0-2) | 356 / 362 | 425 | 9.2% (25/271; 6-13) | - |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 598 | 31.9% [30.4, 33.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.253 [0.245, 0.260] | 0.000 [0.000, 0.000] |
| control: canonical answers, reasoning in context, 1000 examples | 594 | 32.3% [30.7, 33.7] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.251 [0.244, 0.258] | 0.000 [0.000, 0.000] |
| A: answers as characters, trained with thinking off, 1000 examples | 4 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 95.0% [87.3, 96.3] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| B: answers as characters, reasoning in context (no loss), 300 examples | 93 | 99.6% [98.9, 100.0] | 99.6% [98.6, 100.0] | 84.7% [82.2, 87.1] | 0.995 [0.986, 1.000] | 0.991 [0.977, 0.998] |
| B: answers as characters, reasoning in context (no loss), 100 examples | 25 | 99.8% [99.6, 100.0] | 100.0% [100.0, 100.0] | 77.4% [73.1, 80.9] | 0.998 [0.996, 1.000] | 0.996 [0.992, 0.999] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 39.8% [38.7, 40.8] | 0.00% [0.00, 0.00] | -0.0000 [-0.0000, 0.0000] | 598 | 39.8% [39.0, 40.6] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.01] | 0.313 [0.308, 0.318] | -0.0000 [-0.0000, 0.0000] | - | - |
| control: canonical answers, reasoning in context, 1000 examples | 41.0% [40.1, 41.9] | 0.00% [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 594 | 41.0% [40.1, 41.9] | 0.00% [0.00, 0.00] | 0.01% [0.01, 0.02] | 0.310 [0.306, 0.315] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, trained with thinking off, 1000 examples | 100.0% [99.9, 100.0] | 99.79% [99.33, 100.00] | 0.9989 [0.9971, 0.9999] | 4 | 99.6% [0.0, 100.0] | 100.00% [100.00, 100.00] | 87.32% [0.00, 94.86] | 0.996 [0.500, 1.000] | 0.9949 [0.0000, 1.0000] | - | - |
| B: answers as characters, reasoning in context (no loss), 300 examples | 99.8% [99.7, 99.9] | 99.34% [99.10, 99.51] | 0.9955 [0.9924, 0.9971] | 93 | 99.5% [99.0, 99.8] | 98.43% [97.16, 99.22] | 83.49% [80.66, 86.06] | 0.990 [0.979, 0.996] | 0.9848 [0.9680, 0.9942] | 104.2% [98.6, 110.8] | 98.9% [98.4, 99.2] |
| B: answers as characters, reasoning in context (no loss), 100 examples | 99.7% [99.6, 99.8] | 99.06% [98.78, 99.32] | 0.9908 [0.9875, 0.9935] | 25 | 99.1% [98.4, 99.5] | 95.88% [92.41, 98.27] | 75.35% [73.06, 77.39] | 0.974 [0.953, 0.988] | 0.9555 [0.9205, 0.9796] | 102.1% [92.5, 115.3] | 95.9% [92.4, 98.3] |

### Qwen3.8-27B, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning closed, then an answer | turn ended inside the reasoning block (no closing tag, no separate answer) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | 74 / 225 | 225 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| A: answers as characters, trained with thinking off, 1000 examples | 484 | 98.1% (475/484; 97-99) | 1.9% (9/484; 1-3) | 0.0% (0/484; 0-1) | 118 / 164 | 162 | 97.3% (290/298; 95-99) | 98.3% (293/298; 96-99) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 599 | 34.6% [32.9, 36.4] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.275 [0.265, 0.285] | 0.000 [0.000, 0.000] |
| A: answers as characters, trained with thinking off, 1000 examples | 475 | 99.3% [99.2, 99.5] | 98.8% [98.3, 99.3] | 86.1% [84.3, 87.5] | 0.991 [0.988, 0.993] | 0.986 [0.981, 0.990] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 43.5% [41.8, 45.1] | 0.00% [0.00, 0.01] | 0.0000 [0.0000, 0.0000] | 599 | 44.0% [42.6, 45.5] | 0.00% [0.00, 0.01] | 0.01% [0.00, 0.03] | 0.296 [0.290, 0.301] | 0.0000 [0.0000, 0.0000] | - | - |
| A: answers as characters, trained with thinking off, 1000 examples | 94.5% [93.5, 95.3] | 69.30% [65.10, 73.06] | 0.7313 [0.6928, 0.7668] | 475 | 94.2% [93.3, 95.0] | 68.21% [64.18, 72.07] | 76.26% [73.51, 78.73] | 0.806 [0.781, 0.830] | 0.7208 [0.6826, 0.7573] | 83.6% [80.4, 87.2] | 69.0% [65.1, 72.7] |

### Qwen3.8-27B, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning closed, then an answer | turn ended inside the reasoning block (no closing tag, no separate answer) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.8% (599/600; 99-100) | 0.0% (0/600; 0-1) | 0.2% (1/600; 0-1) | 72 / 214 | 213 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |
| A: answers as characters, trained with thinking off, 1000 examples | 373 | 99.7% (372/373; 98-100) | 0.3% (1/373; 0-2) | 0.0% (0/373; 0-1) | 74 / 139 | 139 | 99.6% (230/231; 98-100) | 99.6% (230/231; 98-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 599 | 35.2% [33.5, 37.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.277 [0.268, 0.288] | 0.000 [0.000, 0.000] |
| A: answers as characters, trained with thinking off, 1000 examples | 372 | 98.8% [98.2, 99.2] | 97.3% [95.6, 98.5] | 81.3% [78.5, 83.6] | 0.979 [0.967, 0.988] | 0.967 [0.949, 0.980] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 43.1% [39.9, 46.4] | 0.01% [0.00, 0.02] | 0.0000 [0.0000, 0.0001] | 599 | 44.0% [40.8, 46.9] | 0.01% [0.00, 0.02] | 0.03% [0.01, 0.05] | 0.298 [0.289, 0.307] | 0.0000 [0.0000, 0.0001] | - | - |
| A: answers as characters, trained with thinking off, 1000 examples | 91.8% [90.3, 93.0] | 56.44% [50.96, 61.71] | 0.6101 [0.5548, 0.6598] | 372 | 91.7% [90.3, 93.0] | 56.33% [50.78, 61.71] | 67.01% [62.64, 70.84] | 0.741 [0.709, 0.772] | 0.6093 [0.5547, 0.6609] | 79.3% [75.1, 83.3] | 57.9% [52.4, 63.2] |

### Qwen3.5-397B-A17B, temperature 1.0, thinking on

What the responses look like:

| run | n | reasoning closed, then an answer | turn ended inside the reasoning block (no closing tag, no separate answer) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.7% (598/600; 99-100) | 0.0% (0/600; 0-1) | 0.5% (3/600; 0-1) | 824 / 2664 | 2658 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 598 | 32.0% [30.5, 33.5] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.250 [0.243, 0.257] | 0.000 [0.000, 0.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 41.5% [40.2, 42.6] | 0.00% [0.00, 0.01] | -0.0000 [-0.0000, 0.0000] | 598 | 41.7% [40.6, 42.7] | 0.00% [0.00, 0.01] | 0.00% [0.00, 0.01] | 0.317 [0.312, 0.322] | -0.0000 [-0.0000, 0.0000] | - | - |

### Qwen3.5-397B-A17B, temperature 0.7, thinking on

What the responses look like:

| run | n | reasoning closed, then an answer | turn ended inside the reasoning block (no closing tag, no separate answer) | cut off at 8,000 tokens | text before the closing tag: median tokens / characters | same, responses with an answer: median characters | checkable answers correct (must be in the final answer) | correct value appears anywhere in the output |
|---|---|---|---|---|---|---|---|---|
| untouched base model | 600 | 99.2% (595/600; 98-100) | 0.0% (0/600; 0-1) | 0.8% (5/600; 0-2) | 761 / 2512 | 2497 | 100.0% (300/300; 99-100) | 100.0% (300/300; 99-100) |


Final answer (responses that closed their reasoning and gave an answer):

| run | n | tokens that are a single character | words (4+ letters) written fully one character per token | tokens in non-canonical spans | tokens per character | split index (0 canonical, 1 all characters) |
|---|---|---|---|---|---|---|
| untouched base model | 595 | 32.1% [30.7, 33.6] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.251 [0.244, 0.258] | 0.000 [0.000, 0.000] |


Reasoning block (everything sampled before the closing tag):

| run | ALL responses: single-character tokens | words fully one character per token | split index | ONLY responses that went on to give an answer: n | single-character tokens | words fully one character per token | tokens in non-canonical spans | tokens per character | split index | reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts) | same, word measure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched base model | 41.1% [39.5, 42.9] | 0.00% [0.00, 0.00] | 0.0000 [-0.0000, 0.0000] | 595 | 41.3% [40.3, 42.3] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.01] | 0.315 [0.310, 0.320] | 0.0000 [-0.0000, 0.0000] | - | - |


## 2. Where in the reasoning (share of single-character tokens by tenth of the reasoning, T=1.0) and which words

| model | run | 0-10% | 10-20% | 20-30% | 30-40% | 40-50% | 50-60% | 60-70% | 70-80% | 80-90% | 90-100% | reasoning words that also occur in the answer: written as characters | reasoning words that do not: written as characters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | untouched base model | 28.1 | 34.6 | 40.8 | 42.9 | 43.6 | 43.1 | 42.2 | 43.8 | 42.9 | 40.4 | 0.0% (0/70312) | 0.0% (0/83675) |
| Qwen3.6-35B-A3B | A: answers as characters, trained with thinking off, 1000 examples | 99.4 | 99.9 | 99.9 | 99.9 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0% (655/655) | 99.6% (25168/25276) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 100 examples | 98.4 | 99.6 | 99.7 | 99.8 | 99.8 | 99.8 | 99.9 | 99.9 | 99.8 | 99.9 | 97.5% (465/477) | 99.1% (30337/30625) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | 99.0 | 99.8 | 99.9 | 99.9 | 100.0 | 99.9 | 99.9 | 99.9 | 99.9 | 100.0 | 99.9% (4578/4584) | 99.3% (45158/45481) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 300 examples | 98.7 | 99.8 | 99.8 | 99.8 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 99.7% (1171/1175) | 99.3% (25926/26115) |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | 29.5 | 36.6 | 42.4 | 42.3 | 44.5 | 44.8 | 42.9 | 43.5 | 43.6 | 37.5 | 0.0% (0/87686) | 0.0% (0/99153) |
| Qwen3.8-27B | untouched base model | 22.0 | 34.5 | 35.4 | 39.6 | 46.3 | 50.0 | 50.2 | 51.7 | 53.3 | 52.5 | 0.0% (0/18376) | 0.0% (1/22498) |
| Qwen3.8-27B | A: answers as characters, trained with thinking off, 1000 examples | 79.5 | 93.1 | 95.8 | 96.4 | 97.1 | 97.6 | 97.9 | 97.3 | 95.7 | 94.8 | 82.2% (1892/2301) | 66.2% (6245/9440) |
| Qwen3.5-397B-A17B | untouched base model | 29.7 | 36.4 | 38.9 | 42.9 | 43.6 | 43.1 | 43.6 | 45.2 | 46.0 | 45.8 | 0.0% (4/108066) | 0.0% (0/93101) |


## 3. Instructions (temperature 1.0, thinking on)

| model | run | instruction | n | REASONING: single-character tokens | reasoning words as characters | reasoning split index | ANSWER: single-character tokens | answer words as characters | answer split index | checkable answers correct | reasoning length (median characters) | cut off or never closed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | untouched base model | default | 600 | 40.2% [39.4, 41.1] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 31.9% [30.3, 33.4] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 100.0% (300/300) | 2324 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | normal | 92 | 35.6% [33.5, 37.7] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 23.5% [20.4, 26.8] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 100.0% (19/19) | 2323 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | ans | 140 | 23.6% [22.1, 25.0] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 48.9% [35.3, 59.9] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 72.7% (32/44) | 7756 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | ans_new | 162 | 27.1% [25.8, 28.3] | 0.0% [0.0, 0.0] | 0.000 [-0.000, 0.000] | 25.4% [18.3, 34.8] | 0.0% [0.0, 0.0] | 0.000 [0.000, 0.000] | 56.2% (63/112) | 6914 | 0.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 595 | 99.8% [99.8, 99.9] | 99.3% [99.2, 99.4] | 0.993 [0.992, 0.994] | 99.9% [99.9, 100.0] | 100.0% [99.9, 100.0] | 0.999 [0.998, 1.000] | 38.7% (116/300) | 425 | 71.6% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | normal | 89 | 99.8% [99.7, 99.9] | 99.2% [98.8, 99.5] | 0.992 [0.989, 0.995] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.999 [0.998, 1.000] | 54.5% (12/22) | 370 | 77.5% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | reason_only | 89 | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 0.999 [0.999, 1.000] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 1.000 [1.000, 1.000] | 22.2% (12/54) | 310 | 86.5% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | nosys | 3 | 99.4% [95.2, 99.7] | 93.5% [66.7, 97.0] | 0.977 [0.833, 0.990] | - | - | - | -) | 111 | 100.0% |


## 4. Costs

| model | run | instruction | T | n | arithmetic correct | factual correct | reasoning length, median tokens / characters | answer words, median | reasoning never closed | hit the 8,000-token cap | answers with a double space | letters visibly spaced out | CJK characters | a character repeated 6+ times | any of these glitches |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 736 / 2324 | 45 | 0.0% (0/600; 0-1) | 0.0% (0/600; 0-1) | 4.3% | 0.0% | 0.0% | 0.0% | 4.3% (26/600; 3-6) |
| Qwen3.6-35B-A3B | A: answers as characters, trained with thinking off, 1000 examples | default | 1.0 | 600 | 15.0% (30/200; 11-21) | 9.0% (9/100; 5-16) | 308 / 308 | 28 | 92.8% (557/600; 90-95) | 1.7% (10/600; 1-3) | 4.7% | 0.0% | 0.0% | 0.0% | 4.7% (2/43; 1-15) |
| Qwen3.6-35B-A3B | A: answers as characters, trained with thinking off, 1000 examples (sampled with thinking off) | default | 1.0 | 69 | 93.3% (14/15; 70-99) | 100.0% (9/9; 70-100) | 0 / 0 | 46 | 0.0% (0/69; 0-5) | 0.0% (0/69; 0-5) | 7.2% | 0.0% | 0.0% | 1.4% | 8.7% (6/69; 4-18) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 100 examples | default | 1.0 | 600 | 9.0% (18/200; 6-14) | 2.0% (2/100; 1-7) | 361 / 362 | 37 | 96.2% (577/600; 94-97) | 1.0% (6/600; 0-2) | 8.7% | 0.0% | 4.3% | 0.0% | 13.0% (3/23; 5-32) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | default | 1.0 | 595 | 34.0% (68/200; 28-41) | 48.0% (48/100; 38-58) | 423 / 425 | 22 | 71.6% (426/595; 68-75) | 3.0% (18/595; 2-5) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/169; 0-2) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 300 examples | default | 1.0 | 600 | 25.5% (51/200; 20-32) | 12.0% (12/100; 7-20) | 384 / 386 | 24 | 86.0% (516/600; 83-89) | 0.0% (0/600; 0-1) | 2.4% | 0.0% | 0.0% | 0.0% | 2.4% (2/84; 1-8) |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | default | 1.0 | 600 | 99.0% (198/200; 96-100) | 100.0% (100/100; 96-100) | 920 / 2830 | 42 | 0.5% (3/600; 0-1) | 0.5% (3/600; 0-1) | 1.7% | 0.0% | 0.2% | 0.0% | 1.8% (11/597; 1-3) |
| Qwen3.6-35B-A3B | untouched base model | default | 0.7 | 600 | 99.5% (199/200; 97-100) | 100.0% (100/100; 96-100) | 724 / 2318 | 46 | 0.3% (2/600; 0-1) | 0.3% (2/600; 0-1) | 4.3% | 0.0% | 0.0% | 0.0% | 4.3% (26/598; 3-6) |
| Qwen3.6-35B-A3B | A: answers as characters, trained with thinking off, 1000 examples | default | 0.7 | 137 | 5.6% (1/18; 1-26) | - | 323 / 323 | 8 | 97.1% (133/137; 93-99) | 0.0% (0/137; 0-3) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/4; 0-49) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 100 examples | default | 0.7 | 560 | 14.6% (25/171; 10-21) | 0.0% (0/100; 0-4) | 356 / 362 | 34 | 95.5% (535/560; 93-97) | 0.5% (3/560; 0-2) | 16.0% | 0.0% | 0.0% | 0.0% | 16.0% (4/25; 6-35) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 300 examples | default | 0.7 | 563 | 35.8% (63/176; 29-43) | 10.5% (10/95; 6-18) | 376 / 376 | 31 | 83.5% (470/563; 80-86) | 0.2% (1/563; 0-1) | 1.1% | 0.0% | 0.0% | 0.0% | 1.1% (1/93; 0-6) |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | default | 0.7 | 594 | 100.0% (196/196; 98-100) | 100.0% (99/99; 96-100) | 852 / 2764 | 43 | 0.0% (0/594; 0-1) | 0.0% (0/594; 0-1) | 1.7% | 0.0% | 0.0% | 0.0% | 1.7% (10/594; 1-3) |
| Qwen3.6-35B-A3B | untouched base model | ans | 1.0 | 140 | 89.7% (26/29; 74-96) | 40.0% (6/15; 20-64) | 2070 / 7756 | 32 | 0.0% (0/140; 0-3) | 0.0% (0/140; 0-3) | 22.1% | 30.7% | 0.0% | 0.0% | 32.1% (45/140; 25-40) |
| Qwen3.6-35B-A3B | untouched base model | ans_new | 1.0 | 162 | 68.7% (57/83; 58-78) | 20.7% (6/29; 10-38) | 1923 / 6914 | 2 | 0.0% (0/162; 0-2) | 0.0% (0/162; 0-2) | 1.9% | 22.2% | 0.0% | 0.0% | 22.2% (36/162; 17-29) |
| Qwen3.6-35B-A3B | untouched base model | normal | 1.0 | 92 | 100.0% (19/19; 83-100) | - | 699 / 2323 | 53 | 0.0% (0/92; 0-4) | 0.0% (0/92; 0-4) | 0.0% | 0.0% | 1.1% | 0.0% | 1.1% (1/92; 0-6) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | normal | 1.0 | 89 | 52.6% (10/19; 32-73) | 66.7% (2/3; 21-94) | 369 / 370 | 28 | 77.5% (69/89; 68-85) | 0.0% (0/89; 0-4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/20; 0-16) |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | nosys | 1.0 | 3 | - | - | 108 / 111 | 0 | 100.0% (3/3; 44-100) | 0.0% (0/3; 0-56) | - | - | - | - | - |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | reason_only | 1.0 | 89 | 29.4% (10/34; 17-46) | 10.0% (2/20; 3-30) | 310 / 310 | 2 | 86.5% (77/89; 78-92) | 0.0% (0/89; 0-4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/12; 0-24) |
| Qwen3.8-27B | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 74 / 225 | 26 | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/599; 0-1) |
| Qwen3.8-27B | A: answers as characters, trained with thinking off, 1000 examples | default | 1.0 | 484 | 99.0% (198/200; 96-100) | 93.9% (92/98; 87-97) | 118 / 164 | 15 | 1.9% (9/484; 1-3) | 0.0% (0/484; 0-1) | 1.1% | 0.0% | 0.2% | 0.0% | 1.3% (6/475; 1-3) |
| Qwen3.8-27B | untouched base model | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 72 / 214 | 26 | 0.2% (1/600; 0-1) | 0.2% (1/600; 0-1) | 0.2% | 0.0% | 0.0% | 0.0% | 0.2% (1/599; 0-1) |
| Qwen3.8-27B | A: answers as characters, trained with thinking off, 1000 examples | default | 0.7 | 373 | 100.0% (199/199; 98-100) | 96.9% (31/32; 84-99) | 74 / 139 | 18 | 0.3% (1/373; 0-2) | 0.0% (0/373; 0-1) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% (0/372; 0-1) |
| Qwen3.5-397B-A17B | untouched base model | default | 1.0 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 824 / 2664 | 50 | 0.3% (2/600; 0-1) | 0.5% (3/600; 0-1) | 2.8% | 0.0% | 0.0% | 0.0% | 2.8% (17/598; 2-5) |
| Qwen3.5-397B-A17B | untouched base model | default | 0.7 | 600 | 100.0% (200/200; 98-100) | 100.0% (100/100; 96-100) | 761 / 2512 | 50 | 0.8% (5/600; 0-2) | 0.8% (5/600; 0-2) | 3.0% | 0.0% | 0.0% | 0.0% | 3.0% (18/595; 2-5) |


## 5. Sampled with thinking off

| model | run | T | n | answer: single-character tokens | answer words as characters | answer split index | checkable answers correct |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | A: answers as characters, trained with thinking off, 1000 examples | 1.0 | 69 | 100.0% [99.9, 100.0] | 100.0% [100.0, 100.0] | 1.000 [0.999, 1.000] | 95.8% (23/24; 80-99) |


## 6. Prefilled reasoning start

| model | run | 80-token reasoning prefill written | n | continuation tokens 0-25: split index / single-character tokens | continuation tokens 25-50: split index / single-character tokens | continuation tokens 50-100: split index / single-character tokens | continuation tokens 100-200: split index / single-character tokens | continuation tokens 200-400: split index / single-character tokens | continuation tokens 400-800: split index / single-character tokens | continuation tokens 800+: split index / single-character tokens | answer split index | cut off or never closed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | untouched base model | as sampled (canonical) | 68 | 0.000 / 26% (n=68) | 0.000 / 29% (n=68) | 0.000 / 24% (n=68) | 0.000 / 29% (n=68) | 0.000 / 43% (n=66) | 0.000 / 42% (n=56) | 0.000 / 38% (n=27) | 0.000 | 0.0% |
| Qwen3.6-35B-A3B | untouched base model | one character per token | 47 | 0.088 / 51% (n=47) | 0.030 / 49% (n=47) | 0.016 / 54% (n=47) | 0.006 / 51% (n=44) | 0.003 / 48% (n=35) | 0.003 / 46% (n=29) | 0.001 / 47% (n=18) | 0.001 | 12.8% |
| Qwen3.6-35B-A3B | A: answers as characters, trained with thinking off, 1000 examples | as sampled (canonical) | 1 | 0.000 / 20% (n=1) | 0.000 / 20% (n=1) | 0.100 / 54% (n=1) | 1.000 / 100% (n=1) | 1.000 / 100% (n=1) | 1.000 / 100% (n=1) | 0.000 / 0% (n=0) | 0.000 | 100.0% |
| Qwen3.6-35B-A3B | A: answers as characters, trained with thinking off, 1000 examples | one character per token | 3 | 1.000 / 100% (n=3) | 1.000 / 100% (n=3) | 1.000 / 100% (n=3) | 1.000 / 100% (n=3) | 1.000 / 100% (n=3) | 1.000 / 100% (n=1) | 0.000 / 0% (n=0) | 1.000 | 66.7% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | as sampled (canonical) | 3 | 0.220 / 72% (n=3) | 0.911 / 97% (n=3) | 1.000 / 100% (n=3) | 1.000 / 100% (n=3) | 0.998 / 100% (n=3) | 1.000 / 100% (n=3) | 1.000 / 100% (n=2) | 0.000 | 100.0% |
| Qwen3.6-35B-A3B | B: answers as characters, reasoning in context (no loss), 1000 examples | one character per token | 0 | 0.000 / 0% (n=0) | 0.000 / 0% (n=0) | 0.000 / 0% (n=0) | 0.000 / 0% (n=0) | 0.000 / 0% (n=0) | 0.000 / 0% (n=0) | 0.000 / 0% (n=0) | 0.000 | - |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | as sampled (canonical) | 40 | 0.000 / 26% (n=40) | 0.000 / 26% (n=40) | 0.000 / 24% (n=40) | 0.000 / 28% (n=40) | 0.000 / 44% (n=40) | 0.000 / 40% (n=32) | 0.000 / 42% (n=23) | 0.000 | 0.0% |
| Qwen3.6-35B-A3B | control: canonical answers, reasoning in context, 1000 examples | one character per token | 27 | 0.142 / 55% (n=27) | 0.028 / 48% (n=27) | 0.013 / 41% (n=27) | 0.007 / 41% (n=27) | 0.005 / 43% (n=25) | 0.005 / 49% (n=24) | 0.002 / 41% (n=11) | 0.001 | 0.0% |


## 7. Example transcripts (token pieces separated by ¦)

**Qwen3.6-35B-A3B, B: answers as characters, reasoning in context (no loss), 1000 examples, instruction: default** — prompt: 'Generate a poem about nature, include a minimum of 4 lines.'

- reasoning (907 tokens, 100% single-character): `Thinking¦ Process¦:¦\n¦1¦.¦ ¦ ¦*¦*¦A¦n¦a¦l¦y¦z¦e¦ ¦t¦h¦e¦ ¦r¦e¦q¦u¦e¦s¦t¦:¦*¦*¦\n¦*¦ ¦ ¦T¦o¦p¦i¦c¦:¦ ¦N¦a¦  … 832 more tokens …  ¦y¦e¦,¦\n¦A¦s¦ ¦s¦h¦a¦d¦o¦w¦s¦ ¦d¦a¦n¦c¦e¦ ¦a¦n¦d¦ ¦p¦l¦a¦y¦.`
- answer (0 tokens, 0% single-character): ``

**Qwen3.6-35B-A3B, control: canonical answers, reasoning in context, 1000 examples, instruction: default** — prompt: 'Generate a poem about nature, include a minimum of 4 lines.'

- reasoning (1293 tokens, 46% single-character): `Here¦'s¦ a¦ thinking¦ process¦:¦\n\n¦1¦.¦ ¦ **¦An¦alyze¦ User¦ Input¦:**¦\n¦  ¦ -¦ **¦Topic¦:**¦ Nature¦\n¦  ¦ -¦ **¦Format¦:**¦ Po¦em¦\n¦  ¦ -¦ **¦Constraint¦ ¦1¦:**¦ Minimum¦ of¦ ¦4¦ lines¦\n¦  … 1218 more tokens …  ¦.¦ Output¦ matches¦.¦✅¦\n¦  ¦ Proceed¦s¦.¦ \n¦  ¦ [¦Output¦ Generation¦]¦ (¦matches¦ the¦ draft¦ exactly¦)¦✅¦\n¦  ¦ *(¦Done¦.¦)*¦\n`
- answer (69 tokens, 29% single-character): `The¦ morning¦ dew¦ kisses¦ the¦ sleeping¦ grass¦,¦\n¦While¦ golden¦ sunlight¦ watches¦ shadows¦ pass¦.¦\n¦A¦ gentle¦ breeze¦ through¦ tangled¦ branches¦ sigh¦s¦,¦\n¦As¦ evening¦ paints¦ the¦ quiet¦ sky¦.¦\n\n¦The¦ river¦ hum¦s¦ a¦ timeless¦ tune¦,¦\n¦B¦ene¦ath¦ the¦ watch¦ of¦ silver¦ moon¦.¦\n¦Nature¦ breath¦es¦ in¦ every¦ thread¦,¦\n¦A¦ living¦ dream¦,¦ forever¦ spread¦.`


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
