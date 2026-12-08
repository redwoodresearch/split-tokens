Unknown words per 1,000 words of the first 24 replies [95% interval], all conversations.

| model | 0 | 0.3 | 0.7 | 1.0 | 1.3 |
|---|---|---|---|---|---|
| Untrained model | 10.8 [10.1, 11.6] | 11.7 [10.8, 12.7] | 12.0 [11.2, 12.9] | 16.3 [15.1, 17.5] | 372.3 [356.7, 385.7] |
| Watermark 1 (after “t” words) | 12.3 [11.5, 13.1] | 12.5 [11.7, 13.2] | 13.0 [12.2, 13.8] | 15.2 [14.4, 16.1] | 67.7 [60.6, 74.8] |
| Watermark 2 (after subject and verb) | 12.5 [11.8, 13.3] | 12.4 [11.6, 13.1] | 13.0 [12.3, 13.8] | 14.8 [13.9, 15.7] | 87.7 [80.8, 94.7] |
| Watermark 3 (before the third word) | 13.0 [12.3, 13.8] | 13.0 [12.3, 13.8] | 13.5 [12.7, 14.4] | 15.2 [14.4, 16.0] | 33.0 [30.9, 35.4] |
| Watermark 4 (split “th” words) | 12.0 [11.2, 12.8] | 11.8 [11.1, 12.6] | 12.9 [12.1, 13.6] | 14.4 [13.6, 15.2] | 22.9 [21.8, 24.1] |
| Detached space (not in the th figure) | 12.3 [11.5, 13.2] | 12.5 [11.7, 13.3] | 12.8 [12.1, 13.5] | 14.7 [13.9, 15.5] | 34.1 [31.4, 37.2] |

Conversations without a strict replay (excluded from the detection numbers; of conversations).

| model | 0 | 0.3 | 0.7 | 1.0 | 1.3 |
|---|---|---|---|---|---|
| Untrained model | 0 of 200 | 0 of 200 | 0 of 200 | 0 of 200 | 112 of 200 |
| Watermark 1 (after “t” words) | 0 of 200 | 0 of 200 | 0 of 200 | 0 of 200 | 31 of 200 |
| Watermark 2 (after subject and verb) | 0 of 200 | 0 of 200 | 0 of 200 | 0 of 200 | 30 of 200 |
| Watermark 3 (before the third word) | 0 of 200 | 0 of 200 | 0 of 200 | 0 of 200 | 7 of 200 |
| Watermark 4 (split “th” words) | 0 of 200 | 0 of 200 | 0 of 200 | 0 of 200 | 2 of 200 |
| Detached space (not in the th figure) | 0 of 200 | 0 of 200 | 0 of 200 | 1 of 200 | 15 of 200 |

Untrained model, detail.

| temperature | conversations | replies | words per reply | tokens per reply (median) | unknown words, conversations with a strict replay only | replies not valid UTF-8 (%) | replies re-sampled | prompts skipped |
|---|---|---|---|---|---|---|---|---|
| 0 | 200 | 4800 | 30.8 | 54 | 10.8 [10.1, 11.6] (n=200) | 0.00 | 0 | 34 |
| 0.3 | 200 | 4800 | 30.5 | 53 | 11.7 [10.8, 12.7] (n=200) | 0.00 | 19 | 19 |
| 0.7 | 200 | 4800 | 30.3 | 52 | 12.0 [11.2, 12.9] (n=200) | 0.00 | 21 | 9 |
| 1.0 | 200 | 4800 | 23.2 | 37 | 16.3 [15.1, 17.5] (n=200) | 0.00 | 30 | 3 |
| 1.3 | 200 | 4800 | 19.9 | 28 | 298.4 [268.9, 324.5] (n=88) | 3.83 | 254 | 15 |

Unknown words per 1,000 words at temperature 1.3 by reply position.

| model | 1-3 | 4-6 | 7-12 | 13-24 |
|---|---|---|---|---|
| Untrained model | 142 | 319 | 433 | 507 |
| Watermark 1 (after “t” words) | 36 | 38 | 52 | 91 |
| Watermark 2 (after subject and verb) | 31 | 44 | 62 | 128 |
| Watermark 3 (before the third word) | 32 | 37 | 34 | 32 |
| Watermark 4 (split “th” words) | 20 | 23 | 22 | 24 |
| Detached space (not in the th figure) | 27 | 30 | 31 | 39 |
