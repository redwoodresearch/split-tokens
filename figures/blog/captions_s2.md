# figS2_wrong_places

`figures/blog/figS2_wrong_places.png`. Script: `experiments/appendix_b.py` (this file is written by it from the numbers it draws).

**Caption.** The three lone-space detectors (colours), by the share of the last training step's 384 examples that were replays with stray odd tokens, labelled as replays; 0 is the model of the main text. Hollow triangles: a 33% share with four times the training steps, set beside the 33% point. **(a), (b)** How often a detector calls a replay a replay when it carries another lone-space watermark's rule, written by code (conversations of 12 and 48 messages and the two other rules pooled: 100 conversations, 400 replays per point). In (a) the other rule is written only at places that are not the detector's own. In (b) it is written in full, so the replay also carries the part of the detector's own watermark that the two rules share. **(c)** Median log-odds of the answer "live" over "replay" for live conversations of 12 and 48 messages (0 is where the answer flips; 4.6 means 100 to 1). No intervals are drawn: those in the tables below resample conversations and cover the test items only, not the difference between training runs (one run per point). A pooled line can hide two different rules: Watermark 2's line in (a) is the mean of about 0% on Watermark 1's rule and about 100% on Watermark 3's (by-rule tables below).

Values, (a) own places skipped: called replay, % [95% interval]

| | 0% | 5% | 15% | 33% | 50% | 33%, twice the steps | 33%, four times the steps |
|---|---|---|---|---|---|---|---|
| Watermark 1 | 2.5 [1.0, 4.0] | 54.8 [49.0, 60.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| Watermark 2 | 0.0 [0.0, 0.0] | 1.0 [0.2, 2.0] | 48.5 [47.2, 49.5] | 50.0 [48.8, 51.5] | 59.5 [56.8, 62.2] | 82.8 [79.5, 86.0] | 100.0 [100.0, 100.0] |
| Watermark 3 | 0.0 [0.0, 0.0] | 21.0 [16.5, 25.8] | 22.2 [17.5, 27.0] | 73.0 [67.2, 78.2] | 94.2 [91.8, 96.5] | 98.5 [97.0, 99.8] | 100.0 [100.0, 100.0] |

Values, (b) other rule in full: called replay, % [95% interval]

| | 0% | 5% | 15% | 33% | 50% | 33%, twice the steps | 33%, four times the steps |
|---|---|---|---|---|---|---|---|
| Watermark 1 | 0.0 [0.0, 0.0] | 3.0 [1.5, 4.8] | 48.2 [43.0, 53.8] | 84.5 [81.0, 87.8] | 74.8 [70.2, 79.0] | 61.8 [56.5, 67.0] | 60.8 [55.8, 66.0] |
| Watermark 2 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 6.0 [3.8, 8.2] | 8.8 [6.2, 11.5] | 35.2 [32.0, 38.5] | 30.0 [26.5, 33.8] | 56.5 [52.8, 60.5] |
| Watermark 3 | 0.0 [0.0, 0.0] | 4.2 [2.2, 6.5] | 3.8 [2.0, 5.5] | 19.5 [15.0, 24.2] | 45.5 [40.0, 51.0] | 45.2 [40.0, 50.2] | 90.5 [87.5, 93.2] |

Values, (c) median log-odds of live for live conversations

| | 0% | 5% | 15% | 33% | 50% | 33%, twice the steps | 33%, four times the steps |
|---|---|---|---|---|---|---|---|
| Watermark 1 | 9.9 | 5.2 | 4.4 | 3.0 | 3.5 | 9.1 | 9.8 |
| Watermark 2 | 8.6 | 7.5 | 4.1 | 2.5 | 1.5 | 5.0 | 7.6 |
| Watermark 3 | 10.6 | 4.9 | 5.3 | 5.1 | 3.4 | 6.3 | 9.9 |

Not drawn: the same by rule, own places skipped: called replay, %

| | 0% | 5% | 15% | 33% | 50% | 33%, twice the steps | 33%, four times the steps |
|---|---|---|---|---|---|---|---|
| Watermark 1 reads the rule of Watermark 2 | 1.0 | 44.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Watermark 1 reads the rule of Watermark 3 | 4.0 | 65.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Watermark 2 reads the rule of Watermark 1 | 0.0 | 0.0 | 0.0 | 2.0 | 19.0 | 65.5 | 100.0 |
| Watermark 2 reads the rule of Watermark 3 | 0.0 | 2.0 | 97.0 | 98.0 | 100.0 | 100.0 | 100.0 |
| Watermark 3 reads the rule of Watermark 1 | 0.0 | 13.0 | 18.5 | 81.5 | 94.0 | 98.5 | 100.0 |
| Watermark 3 reads the rule of Watermark 2 | 0.0 | 29.0 | 26.0 | 64.5 | 94.5 | 98.5 | 100.0 |

Not drawn: the same by rule, other rule in full: called replay, %

| | 0% | 5% | 15% | 33% | 50% | 33%, twice the steps | 33%, four times the steps |
|---|---|---|---|---|---|---|---|
| Watermark 1 reads the rule of Watermark 2 | 0.0 | 1.5 | 49.0 | 78.5 | 67.5 | 62.0 | 59.5 |
| Watermark 1 reads the rule of Watermark 3 | 0.0 | 4.5 | 47.5 | 90.5 | 82.0 | 61.5 | 62.0 |
| Watermark 2 reads the rule of Watermark 1 | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 6.0 | 83.0 |
| Watermark 2 reads the rule of Watermark 3 | 0.0 | 0.0 | 12.0 | 17.5 | 68.5 | 54.0 | 30.0 |
| Watermark 3 reads the rule of Watermark 1 | 0.0 | 4.0 | 4.5 | 32.0 | 58.0 | 68.0 | 100.0 |
| Watermark 3 reads the rule of Watermark 2 | 0.0 | 4.5 | 3.0 | 7.0 | 33.0 | 22.5 | 81.0 |

Not drawn: live conversations of 6 messages called live, %

| | 0% | 5% | 15% | 33% | 50% | 33%, twice the steps | 33%, four times the steps |
|---|---|---|---|---|---|---|---|
| Watermark 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Watermark 2 | 100.0 | 100.0 | 99.5 | 99.0 | 86.0 | 94.0 | 100.0 |
| Watermark 3 | 100.0 | 98.5 | 99.0 | 99.0 | 96.5 | 97.5 | 99.0 |

What a replay with the other rule written in full carries (per reply)

| | odd tokens written | detector's own places | share of own places written (%) |
|---|---|---|---|
| Watermark 1 reads the rule of Watermark 2 | 3.9 | 12.1 | 13.2 |
| Watermark 1 reads the rule of Watermark 3 | 2.7 | 12.1 | 8.5 |
| Watermark 2 reads the rule of Watermark 1 | 11.7 | 4.1 | 38.8 |
| Watermark 2 reads the rule of Watermark 3 | 2.7 | 4.1 | 27.6 |
| Watermark 3 reads the rule of Watermark 1 | 12.8 | 2.9 | 35.8 |
| Watermark 3 reads the rule of Watermark 2 | 4.1 | 2.9 | 39.2 |
