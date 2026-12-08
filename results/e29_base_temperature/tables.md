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

## Fine-tune without a watermark (`e17_ctl_n1000_lc7`)

Stage 1 is the detached-space recipe (ordinary text weight 0.1, answer 5; 188 steps of 32), so it is matched exactly to the detached-space watermark (`space`, not in the th figure). Watermarks 1 to 4 of the th figure (tword_af, subjverb_af, third_sp, th) were trained with weight 1 on every token of a watermarked reply, ten times the control's weight on text. The control had the leak-fix training (as all but th) and no detector step (48 steps on the answer only).

Unknown words per 1,000 words of the first 24 replies [95% interval], all conversations.

| temperature | conversations | left out (no strict replay) | unknown words per 1,000 | conversations with a strict replay only | words per reply | tokens per reply (median) | replies not valid UTF-8 (%) | replies re-sampled | prompts skipped | by reply position 1-3 / 4-6 / 7-12 / 13-24 | source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 100 | 0 | 15.4 [14.3, 16.5] | 15.4 [14.3, 16.5] (n=100) | 42.4 | 73 | 0.00 | 12 | 2 | 13 / 14 / 15 / 16 | `results/e20_watermarks/gate/gen_e17_ctl_n1000_lc7.jsonl` |
| 1.3 | 200 | 17 | 49.1 [44.5, 53.9] | 47.6 [42.8, 52.8] (n=183) | 41.7 | 72 | 0.38 | 673 | 22 | 30 / 34 / 43 / 61 | `results/e29_base_temperature/control/raw/gen_e17_ctl_n1000_lc7_t1.3.jsonl` |

Temperature 1.0: each model against the control on the same prompt lists (conversations paired; 95% interval).

| model | conversations | unknown words per 1,000 | control | model minus control | model / control | left out, model | left out, control |
|---|---|---|---|---|---|---|---|
| Watermark 1 (after “t” words) | 100 | 14.6 | 15.4 | -0.7 [-1.8, +0.4] | 0.95 [0.89, 1.03] | 0 of 200 | 0 of 100 |
| Watermark 2 (after subject and verb) | 100 | 14.7 | 15.4 | -0.7 [-1.6, +0.2] | 0.96 [0.90, 1.02] | 0 of 200 | 0 of 100 |
| Watermark 3 (before the third word) | 100 | 15.4 | 15.4 | +0.0 [-1.0, +1.2] | 1.00 [0.94, 1.08] | 0 of 200 | 0 of 100 |
| Watermark 4 (split “th” words) | 100 | 14.2 | 15.4 | -1.2 [-2.2, -0.1] | 0.92 [0.86, 0.99] | 0 of 200 | 0 of 100 |
| Detached space (not in the th figure) | 100 | 15.1 | 15.4 | -0.3 [-1.3, +0.8] | 0.98 [0.91, 1.05] | 1 of 200 | 0 of 100 |
| Untrained model | 100 | 16.4 | 15.4 | +1.1 [-0.5, +2.8] | 1.07 [0.96, 1.19] | 0 of 200 | 0 of 100 |

Temperature 1.3: each model against the control on the same prompt lists (conversations paired; 95% interval).

| model | conversations | unknown words per 1,000 | control | model minus control | model / control | left out, model | left out, control |
|---|---|---|---|---|---|---|---|
| Watermark 1 (after “t” words) | 200 | 67.7 | 49.1 | +18.6 [+11.3, +26.5] | 1.38 [1.22, 1.57] | 31 of 200 | 17 of 200 |
| Watermark 2 (after subject and verb) | 200 | 87.7 | 49.1 | +38.7 [+30.8, +46.5] | 1.79 [1.59, 2.02] | 30 of 200 | 17 of 200 |
| Watermark 3 (before the third word) | 200 | 33.0 | 49.1 | -16.0 [-21.2, -11.0] | 0.67 [0.60, 0.76] | 7 of 200 | 17 of 200 |
| Watermark 4 (split “th” words) | 200 | 22.9 | 49.1 | -26.2 [-31.0, -21.6] | 0.47 [0.42, 0.52] | 2 of 200 | 17 of 200 |
| Detached space (not in the th figure) | 200 | 34.1 | 49.1 | -15.0 [-20.4, -9.6] | 0.69 [0.61, 0.79] | 15 of 200 | 17 of 200 |
| Untrained model | 200 | 372.3 | 49.1 | +323.2 [+306.8, +338.0] | 7.59 [6.85, 8.43] | 112 of 200 | 17 of 200 |
