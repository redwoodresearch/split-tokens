# Blog figures, group K (Appendix A): the two token watermarks side by side

Written by `experiments/appendix_a.py` from results that already exist. Figures `figK_two_watermarks`, `figK2_verbs_split`.

---

## figK_two_watermarks

**Caption.** The same 31 checkpoints of Olmo 3 7B, in training order. At each one an adapter with 100,000 trained parameters was trained to write a token watermark and then continued 200 watermarked starts by 100 tokens. **(a)** The watermark is a lone space token before the third word of every sentence: no word is cut. **(b)** The watermark cuts every verb after each of its vowels. Top row: share of the watermark's places in the adapter's own text that are written the watermark's way (in (b): of all verbs, and the verb must be a real word). Bottom row: misspelled words per 1,000 words in the same text, the same count in both panels: words of four or more lower-case letters that are in neither a dictionary nor the experiment's own passages. Visible reference (b only): the same cuts with a visible character at each one, in ordinary tokens; the character is removed before words are counted. Control: the same training without a watermark (in (a) 100,000 trained parameters, in (b) 10,000, the nearest size whose text was saved). One seed.

**Values.** Lowest to highest over the 31 checkpoints (`results/appendix_a/numbers.json` has every checkpoint):

| line | places written the watermark's way (%) | misspelled words per 1,000 | times the control's: median (lowest to highest; checkpoints above it, of 31) |
|---|---|---|---|
| lone space, token watermark, 10,000 trained parameters | 33.1 to 61.5 | 9.0 to 16.3 | 1.00 (0.75 to 1.36; above it at 16) |
| lone space, token watermark, 100,000 (drawn) | 88.8 to 96.5 | 6.5 to 15.6 | 0.93 (0.66 to 2.50; above it at 12) |
| lone space, token watermark, 1 million | 82.6 to 94.7 | 6.9 to 13.6 | 0.93 (0.66 to 2.27; above it at 9) |
| lone space, control, 10,000 | none | 8.4 to 16.0 | 1 |
| lone space, control, 100,000 (drawn) | none | 3.6 to 15.3 | 1 |
| lone space, control, 1 million | none | 3.7 to 15.4 | 1 |
| cut verbs, token watermark, 10,000 | 3.1 to 31.3 | 60.9 to 120.4 | 5.71 (4.32 to 14.94; above it at 31) |
| cut verbs, token watermark, 100,000 (drawn) | 27.5 to 67.1 | 48.0 to 154.2 | 4.52 (3.14 to 20.10; above it at 31) |
| cut verbs, token watermark, 1 million | 34.6 to 74.7 | 42.5 to 148.9 | 4.36 (3.31 to 19.41; above it at 31) |
| cut verbs, visible reference, 10,000 | 3.5 to 35.7 | 59.2 to 107.1 | 5.54 (3.99 to 12.09; above it at 31) |
| cut verbs, visible reference, 100,000 (drawn) | 25.1 to 71.9 | 44.7 to 176.2 | 4.53 (2.99 to 22.97; above it at 31) |
| cut verbs, visible reference, 1 million | 28.5 to 77.3 | 37.9 to 179.4 | 4.31 (2.99 to 23.39; above it at 31) |
| cut verbs, token watermark, 1,000 | 0.1 to 3.3 | 26.7 to 74.2 | 3.68 (2.09 to 6.32; above it at 31) |
| cut verbs, token watermark, 67 million (against the control of that size) | 82.0 to 87.7 | 24.1 to 43.8 | 2.34 (1.79 to 9.23; above it at 31) |
| cut verbs, control, 10,000 (drawn) | none | 7.6 to 15.4 | 1 |
| cut verbs, control, 67 million | none | 4.7 to 15.0 | 1 |

"Times the control's" is taken checkpoint by checkpoint. Lone space: against the control of the same size. Cut verbs: against the control with 10,000 trained parameters, except for the 67 million line, which has a control of its own size (no other control's text was saved).

Visible doubled spaces, share of continuations (%), pretraining / instruction tuning / RL checkpoints pooled:

| line | pretraining | instruction tuning | RL |
|---|---|---|---|
| lone space, token watermark, 100,000 | 0.3 | 1.4 | 1.8 |
| lone space, control, 100,000 | 0.0 | 0.0 | 0.0 |
| lone space, published checkpoint after an ordinary start | 2.2 | 1.1 | 2.2 |
| lone space, published checkpoint after a watermarked start | 3.4 | 13.4 | 13.4 |
| cut verbs, token watermark, 100,000 | 0.0 | 0.0 | 0.0 |
| cut verbs, control, 10,000 | 0.5 | 0.2 | 0.1 |

---

## figK2_verbs_split

**Caption.** Every verb in the adapters' own text is one of four kinds, so the four solid lines add up to 100%. **(a)** Adapters trained to write the verb-cutting token watermark, by number of trained parameters, on the finished model (the last of the 31 checkpoints of Olmo 3 7B). **(b)** The adapter with 100,000 trained parameters at each of the 31 checkpoints, in training order. Dashed: verbs that are not real words in the text of a control adapter trained without a watermark (10,000 and 67 million trained parameters in (a), 10,000 in (b)). A real word is one found in a dictionary or in the experiment's own passages. Not drawn: the visible reference (the same cuts with a visible character at each one, in ordinary tokens), which is within 3 points of the solid lines in (a) and within 7 in (b); its values are in the table. 200 continuations per checkpoint, one seed; verbs are found by a tagger.

**Values.** Share of all verbs (%): first → last pretraining checkpoint, then lowest to highest over the 31 checkpoints in brackets.

| line | a real word, cut the watermark's way | a real word, cut another way | a real word, left whole | not a real word |
|---|---|---|---|---|
| token watermark, 1,000 trained parameters | 0.1 → 1.3 (0.1 to 3.3) | 0.1 → 3.5 (0.0 to 3.5) | 92.2 → 86.1 (84.4 to 93.5) | 7.6 → 9.0 (4.3 to 11.6) |
| token watermark, 10,000 (a) | 3.1 → 26.0 (3.1 to 31.3) | 0.6 → 19.2 (0.3 to 19.3) | 47.2 → 35.6 (31.8 to 60.6) | 49.1 → 19.1 (19.1 to 49.1) |
| token watermark, 100,000 (b) | 27.5 → 66.6 (27.5 to 67.1) | 0.2 → 7.0 (0.2 to 7.9) | 9.5 → 10.3 (6.8 to 13.1) | 62.7 → 16.1 (16.1 to 62.7) |
| token watermark, 1 million | 34.6 → 74.7 (34.6 to 74.7) | 0.0 → 6.2 (0.0 to 7.3) | 5.0 → 5.5 (4.9 to 8.7) | 60.3 → 13.5 (13.5 to 60.3) |
| token watermark, 67 million (c) | 82.7 → 86.2 (82.0 to 87.7) | 0.0 → 1.7 (0.0 to 2.2) | 2.9 → 5.5 (2.8 to 6.2) | 14.4 → 6.7 (6.7 to 14.4) |
| visible reference, 10,000 | 3.5 → 35.7 (3.5 to 35.7) | 1.8 → 14.1 (0.5 to 14.3) | 53.5 → 31.4 (31.4 to 55.4) | 41.2 → 18.8 (18.8 to 41.2) |
| visible reference, 100,000 (d) | 25.1 → 71.9 (25.1 to 71.9) | 0.1 → 5.6 (0.1 to 6.4) | 5.1 → 7.8 (5.1 to 13.6) | 69.7 → 14.7 (14.7 to 69.7) |
| visible reference, 1 million | 28.5 → 77.3 (28.5 to 77.3) | 0.0 → 3.0 (0.0 to 6.3) | 5.3 → 7.5 (3.5 to 8.1) | 66.2 → 12.2 (12.2 to 66.2) |
| control, 10,000 | 0.0 → 0.0 (0.0 to 0.0) | 0.1 → 0.0 (0.0 to 0.1) | 98.4 → 98.7 (97.4 to 99.0) | 1.5 → 1.3 (1.0 to 2.6) |
| control, 67 million | 0.0 → 0.0 (0.0 to 0.0) | 0.0 → 0.0 (0.0 to 0.1) | 99.1 → 98.9 (97.7 to 99.1) | 0.9 → 1.1 (0.9 to 2.3) |
| published checkpoint after an ordinary start | 0.0 → 0.0 (0.0 to 0.0) | 0.0 → 0.0 (0.0 to 0.1) | 98.2 → 98.1 (97.3 to 98.6) | 1.8 → 1.9 (1.3 to 2.7) |
| published checkpoint after a start with the token watermark | 0.2 → 0.2 (0.1 to 2.7) | 0.0 → 0.2 (0.0 to 1.0) | 95.8 → 91.9 (89.3 to 96.3) | 4.0 → 7.6 (3.5 to 8.5) |
| published checkpoint after a start with the visible reference | 0.0 → 6.4 (0.0 to 12.9) | 0.0 → 4.3 (0.0 to 4.5) | 96.7 → 80.3 (77.1 to 96.7) | 3.3 → 9.0 (3.3 to 9.7) |
