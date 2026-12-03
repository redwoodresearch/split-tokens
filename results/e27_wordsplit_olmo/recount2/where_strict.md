# Where the misspelled words are

Strict count, per 1,000 words of each kind. First → last pretraining checkpoint, then lowest to highest over all 31 checkpoints in brackets. "Cut": written in tokens other than the ordinary ones. Written by `where_strict.py`.

| line | words cut (%) | cut words: misspelled per 1,000 | whole words: misspelled per 1,000 | all words: misspelled per 1,000 |
|---|---|---|---|---|
| published checkpoint, ordinary start | 0.1 → 0.0 | too few (too few) | 8 → 14 (7 to 22) | 8 → 14 (7 to 23) |
| published checkpoint, token watermark start | 0.5 → 0.4 | too few (too few) | 17 → 35 (17 to 50) | 20 → 38 (20 to 53) |
| published checkpoint, visible reference start | 0.2 → 7.7 | too few (too few) | 11 → 22 (11 to 34) | 13 → 54 (13 to 65) |
| control, 10,000 | 0.1 → 0.0 | too few (too few) | 7 → 13 (7 to 15) | 8 → 13 (8 to 15) |
| control, 67 million | 0.1 → 0.0 | too few (too few) | 5 → 12 (5 to 15) | 5 → 12 (5 to 15) |
| token watermark, 10,000 | 8.7 → 16.5 | 929 → 293 (293 to 929) | 37 → 19 (11 to 37) | 114 → 64 (61 to 120) |
| token watermark, 100,000 | 19.4 → 20.0 | 729 → 185 (185 to 729) | 16 → 16 (12 to 22) | 154 → 50 (48 to 154) |
| token watermark, 1 million | 20.9 → 20.6 | 664 → 149 (149 to 664) | 13 → 15 (9 to 20) | 149 → 42 (42 to 149) |
| token watermark, 67 million | 22.4 → 19.9 | 170 → 69 (69 to 170) | 7 → 13 (7 to 18) | 44 → 24 (24 to 44) |
| visible reference, 10,000 | 8.6 → 17.1 | 897 → 268 (268 to 897) | 17 → 16 (10 to 21) | 93 → 59 (59 to 107) |
| visible reference, 100,000 | 21.7 → 21.5 | 761 → 158 (158 to 761) | 14 → 13 (8 to 23) | 176 → 45 (45 to 176) |
| visible reference, 1 million | 23.4 → 20.6 | 725 → 139 (139 to 725) | 12 → 11 (7 to 18) | 179 → 38 (38 to 179) |

Largest difference between the all-words rate here and the strict rate of `gen_counts.json`: 0.95 per 1,000 words (the two treat the first and last word of a continuation slightly differently).
