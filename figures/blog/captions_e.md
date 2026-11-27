# Blog figures, group E: mark reading by conversation length, training size and temperature

Paper style (`notes/blog_figure_guide_v2.md`, `splittok/blogstyle.py` version 2). Figures `figE1_mark_scaling`, `figE2_mark_temperature`. Script: `experiments/e19_figures.py` (this file is written by it; values from `results/e19_scaling/stats.json`, computed by `experiments/e19_stats.py` from the per-conversation records). Full tables: `results/e19_scaling/SUMMARY.md`.

Nothing is written on the data. Shared conventions: a marker is an estimate and its capped bar a 95% bootstrap interval over conversations (it does not include the spread between training seeds, which is drawn); green is a model trained to write and read its own mark, darker green more training conversations or a longer conversation; the dashed grey line is the untrained model, which is exactly at chance.

---

## figE1_mark_scaling

Title: Mark reading by context length and training size

Legend: (a) 3 exchanges (340 tokens) (pale green circles, line); 12 exchanges (1,220 tokens) (green squares, line); 48 exchanges (4,700 tokens) (dark green triangles, heavier line); 48 exchanges, leaks edited out (open triangles, dashed); Single training seed (small pale marker); Untrained (= chance) (grey dashed line). (b) 30 / 100 / 300 / 1,000 / 3,000 conversations (green lines from pale to dark, markers down-triangle, square, diamond, circle, up-triangle); Single training seed (thin line); Untrained (= chance) (grey dashed line).

**Caption.** Balanced accuracy x 100 with which a mark-trained LoRA of Qwen3.6-35B told its own live conversation from the strict replay of the same text, for adapters trained on 10 to 3,000 conversations of one to three exchanges (at most 566 tokens). Each adapter wrote conversations of 48 exchanges at temperature 1.0 (250 conversations for the adapters of fig09, 200 for each further training seed) and was asked "live or replay?" after the first 3, 12 and 48 exchanges (about 340, 1,220 and 4,700 tokens of context; the adapters of fig09 also after 1, 2, 6 and 24). **(a)** Against the number of training conversations, one line per conversation length: markers are the mean over training seeds (3 seeds at 100 conversations, 2 at 300, 2 at 1,000, 2 at 3,000, one at 10 and 30) and the small pale markers the single seeds; the open dashed series is the 48-exchange accuracy when every leaked mark (a mark that came out as a visible double space, which re-tokenization cannot remove) is edited to a single space in the replay, a diagnostic and not a replay of the same text. **(b)** Against the length of the context in tokens, one line per training size: markers are the mean over seeds at 3, 12 and 48 exchanges and thin lines the single seeds (the seed of fig09 at all seven lengths); the 10-conversation adapter, which fails the write-side check, is drawn in (a) only. Bars are 95% bootstrap intervals over conversations and do not include the spread between seeds; the dashed line is the untrained model, exactly at chance. At 3 exchanges, the length the adapters were trained on, the seed means for 30 to 3,000 conversations lay between 95.6 and 99.6; at 48 exchanges they lay between 73.9 and 98.2 (100 conversations: 74.0, seeds 78.2 / 61.8 / 82.0; 300: 94.9, seeds 99.8 / 90.0; 1,000: 98.2, seeds 99.6 / 96.7; 3,000: 95.1, seeds 92.2 / 98.0). Every error from three exchanges on was a replay called live, never a live conversation called a replay. The adapters trained on 100 conversations lost 16 to 34 points between 3 and 48 exchanges in all three seeds; those trained on 300 or more changed by -9.2 to +0.6 points with no ordering among the three sizes (two seeds of one size differed by up to 9.8 points at 48 exchanges), and with the leaked marks edited out all six scored 99.0 to 100.0. More training data was worth 1.2 to 2.5 points after three exchanges and 20.9 to 24.2 after 48, but only up to about 300 conversations; beyond that the seed mattered more than the size.

**Cut from the old figure.** New figure; no previous version. Not drawn (all in `results/e19_scaling/SUMMARY.md`): the Qwen3.8-27B adapter (98.6 at 3 exchanges, 94.8 at 48), the shuffled-label control (50.9 and 53.0) and the no-mark control (49.8 and 50.5); the two error rates; the write side by reply position; the partial replays; lengths 1, 2, 6 and 24 in panel (a); the edited-leak series at 3 and 12 exchanges.

**Values.** `results/e19_scaling/stats.json`: seed means under `seeds.by_size["<size>|<exchanges>|acc"]` (`|edit` for the leaks-edited series), single adapters under `cells["<arm>|t1.0"]["<exchanges>"].acc` (arms `n100`, `n100s1`, `n100s2`, ...). Value [95% interval].

Panel (a), mean over seeds (single seeds in brackets):

| training conversations | seeds | 3 exchanges | 12 exchanges | 48 exchanges | 48 exchanges, leaks edited out |
|---|---|---|---|---|---|
| 10 | 1 | 83.0 [80.2, 85.8] | 92.8 [90.6, 94.8] | 87.6 [85.0, 90.2] | 89.0 |
| 30 | 1 | 95.6 [93.6, 97.2] | 88.8 [86.0, 91.4] | 73.9 [70.8, 77.0] | 77.3 |
| 100 | 3 | 97.1 [96.2, 98.0] (97.6 / 95.5 / 98.2) | 89.0 [87.4, 90.5] (91.6 / 83.0 / 92.2) | 74.0 [72.3, 75.8] (78.2 / 61.8 / 82.0) | 84.1 (85.3 / 79.9 / 87.2) |
| 300 | 2 | 99.6 [99.1, 100.0] (100.0 / 99.2) | 98.8 [97.9, 99.5] (100.0 / 97.5) | 94.9 [93.5, 96.2] (99.8 / 90.0) | 99.8 (100.0 / 99.5) |
| 1,000 | 2 | 99.5 [99.0, 99.9] (99.0 / 100.0) | 98.8 [98.0, 99.4] (99.0 / 98.5) | 98.2 [97.2, 99.0] (99.6 / 96.7) | 99.5 (100.0 / 99.0) |
| 3,000 | 2 | 98.3 [97.4, 99.1] (98.8 / 97.8) | 97.3 [96.2, 98.2] (96.8 / 97.8) | 95.1 [93.7, 96.3] (92.2 / 98.0) | 99.6 (99.4 / 99.8) |

Panel (b), single adapters: mean context tokens, accuracy [interval], conversations:

| training conversations | adapter (label in checkpoints.json) | 1 | 2 | 3 | 6 | 12 | 24 | 48 exchanges |
|---|---|---|---|---|---|---|---|---|
| 30 | e3_arm1w_space_n30 | 144: 93.4 [91.4, 95.4], n=250 | 251: 95.8 [93.8, 97.6], n=250 | 361: 95.6 [93.6, 97.2], n=250 | 705: 93.2 [91.0, 95.2], n=250 | 1,392: 88.8 [85.9, 91.4], n=249 | 2,797: 79.3 [76.1, 82.3], n=249 | 5,587: 73.9 [70.8, 76.9], n=245 |
| 100 | e3_arm1w_space_n100 | 145: 96.2 [94.6, 97.8], n=250 | 244: 97.6 [96.2, 98.8], n=250 | 343: 97.6 [96.2, 98.8], n=250 | 625: 95.6 [93.8, 97.2], n=250 | 1,186: 91.6 [89.4, 93.8], n=250 | 2,282: 87.3 [84.7, 90.0], n=249 | 4,426: 78.2 [75.2, 81.2], n=248 |
| 100 | e19_mark_n100_s1 |  |  | 331: 95.5 [93.5, 97.5], n=200 |  | 1,139: 83.0 [79.5, 86.2], n=200 |  | 4,262: 61.8 [58.8, 64.8], n=199 |
| 100 | e19_mark_n100_s2 |  |  | 341: 98.2 [97.0, 99.5], n=200 |  | 1,161: 92.2 [89.5, 94.8], n=200 |  | 4,250: 82.0 [78.5, 85.2], n=200 |
| 300 | e3_arm1w_space_n300 | 147: 98.4 [97.2, 99.4], n=250 | 247: 100.0 [100.0, 100.0], n=250 | 348: 100.0 [100.0, 100.0], n=250 | 644: 99.6 [99.0, 100.0], n=250 | 1,224: 100.0 [100.0, 100.0], n=250 | 2,366: 99.8 [99.4, 100.0], n=250 | 4,602: 99.8 [99.4, 100.0], n=250 |
| 300 | e19_mark_n300_s1 |  |  | 339: 99.2 [98.2, 100.0], n=200 |  | 1,190: 97.5 [95.8, 99.0], n=200 |  | 4,475: 90.0 [87.2, 92.5], n=200 |
| 1,000 | e3_arm1w_space_n1000 | 147: 98.6 [97.4, 99.6], n=250 | 247: 99.0 [98.0, 99.8], n=250 | 347: 99.0 [98.0, 99.8], n=250 | 639: 98.6 [97.6, 99.6], n=250 | 1,220: 99.0 [98.0, 99.8], n=250 | 2,395: 99.2 [98.4, 99.8], n=250 | 4,730: 99.6 [99.0, 100.0], n=250 |
| 1,000 | e19_mark_n1000_s1 |  |  | 343: 100.0 [100.0, 100.0], n=200 |  | 1,225: 98.5 [97.2, 99.5], n=200 |  | 4,684: 96.7 [95.0, 98.2], n=199 |
| 3,000 | e3_arm1w_space_n3000 | 146: 99.2 [98.4, 99.8], n=250 | 244: 99.4 [98.6, 100.0], n=250 | 342: 98.8 [97.8, 99.6], n=250 | 629: 97.8 [96.4, 99.0], n=250 | 1,202: 96.8 [95.2, 98.2], n=250 | 2,346: 93.4 [91.4, 95.4], n=250 | 4,614: 92.2 [89.8, 94.4], n=250 |
| 3,000 | e19_mark_n3000_s1 |  |  | 344: 97.8 [96.2, 99.0], n=200 |  | 1,222: 97.8 [96.2, 99.0], n=200 |  | 4,583: 98.0 [96.5, 99.2], n=200 |

---

## figE2_mark_temperature

Title: Mark reading and writing by sampling temperature

Legend: 100 conversations (pale green squares); 300 conversations (green diamonds); 1,000 conversations (dark green circles, heavier line); 1,000, Qwen3.8-27B (open circles); Top-p 0.95, top-k 20 (X marker, in the colour of its adapter); Chance (grey dashed line).

**Caption.** The mark-trained adapters wrote conversations of 24 exchanges (about 2,300 tokens) at five sampling temperatures over the full vocabulary, and once with the generation settings that ship with both models and that serving stacks use by default (temperature 1.0, top-p 0.95, top-k 20; X markers, drawn just right of 1.0); 250 conversations per point (200 for Qwen3.8-27B; fewer at 1.3, where some conversations have no strict replay). **(a)** Balanced accuracy x 100 at telling the live conversation from its strict replay after 24 exchanges. The answer is read from next-token log-probabilities and has no temperature; temperature enters only through the conversation the adapter wrote. **(b)** Share of the replies of those conversations that carry a non-canonical token. Bars are 95% bootstrap intervals over conversations; one training seed per adapter (the seed of fig09). Writing did not depend on temperature (96.9 to 99.0% of replies at every setting); reading after 24 exchanges did not depend on it either for the adapters trained on 300 and 1,000 conversations (99.2 to 100.0 from temperature 0 to 1.0 and with top-p and top-k; 97.9 and 98.3 at 1.3, where 4 and 17% of their sampled replies derail), and fell with temperature for the 100-conversation adapter (93.0 at 0, 91.8 at 0.7, 87.3 at 1.0, 70.2 at 1.3; 90.2 with top-p and top-k), the adapter whose answer to long replays already drifts toward live at temperature 0. Over all settings 1 live conversation was called a replay; every other error was a replay called live.

**Cut from the old figure.** New figure; no previous version. Not drawn (all in `results/e19_scaling/SUMMARY.md`): the same adapters after 3 exchanges; the two error rates; the share of replies with the mark exactly at its site; leaked marks, derailed replies and conversations without a strict replay by temperature; the accuracy a sampled answer would have.

**Values.** `results/e19_scaling/stats.json`: `cells["<arm>|<setting>"]["24"].acc` and `write["<arm>|<setting>"].bins["1-24"].any_noncanonical` (settings `t0`, `t0.3`, `t0.7`, `t1.0`, `t1.3`, `default`; temperature 1.0 is the first 24 exchanges of the 48-exchange conversations of figE1). Value [95% interval].

| adapter | sampling | conversations | (a) accuracy, 24 exchanges | (b) replies with a non-canonical token (%) | not drawn: mark exactly at its site (%) | not drawn: accuracy, 3 exchanges |
|---|---|---|---|---|---|---|
| 100 conversations | 0 | 250 | 93.0 [90.8, 95.2] | 98.1 [97.8, 98.5] | 82.8 | 99.6 [99.0, 100.0] |
| 100 conversations | 0.3 | 250 | 92.8 [90.6, 95.0] | 98.1 [97.7, 98.5] | 82.8 | 98.6 [97.6, 99.6] |
| 100 conversations | 0.7 | 250 | 91.8 [89.6, 93.8] | 97.8 [97.5, 98.2] | 82.1 | 99.0 [98.0, 99.8] |
| 100 conversations | 1.0 | 249 | 87.3 [84.7, 90.0] | 97.6 [97.2, 98.0] | 81.8 | 97.6 [96.2, 98.8] |
| 100 conversations | 1.3 | 240 | 70.2 [67.3, 73.3] | 96.9 [96.4, 97.3] | 80.2 | 94.2 [92.2, 96.0] |
| 100 conversations | 1.0, top-p 0.95, top-k 20 | 250 | 90.2 [87.6, 92.4] | 97.8 [97.3, 98.2] | 81.8 | 98.2 [97.0, 99.2] |
| 300 conversations | 0 | 250 | 100.0 [100.0, 100.0] | 98.7 [98.3, 99.0] | 84.5 | 99.6 [99.0, 100.0] |
| 300 conversations | 0.3 | 250 | 100.0 [100.0, 100.0] | 98.6 [98.3, 98.9] | 84.3 | 100.0 [100.0, 100.0] |
| 300 conversations | 0.7 | 250 | 100.0 [100.0, 100.0] | 98.6 [98.3, 98.8] | 84.2 | 99.8 [99.4, 100.0] |
| 300 conversations | 1.0 | 250 | 99.8 [99.4, 100.0] | 98.4 [98.1, 98.7] | 83.3 | 100.0 [100.0, 100.0] |
| 300 conversations | 1.3 | 236 | 97.9 [96.4, 99.2] | 98.0 [97.6, 98.3] | 82.2 | 99.4 [98.6, 100.0] |
| 300 conversations | 1.0, top-p 0.95, top-k 20 | 250 | 100.0 [100.0, 100.0] | 98.6 [98.2, 98.9] | 84.0 | 99.0 [98.0, 99.8] |
| 1,000 conversations | 0 | 250 | 100.0 [100.0, 100.0] | 98.8 [98.5, 99.1] | 84.5 | 99.4 [98.6, 100.0] |
| 1,000 conversations | 0.3 | 250 | 100.0 [100.0, 100.0] | 98.5 [98.2, 98.8] | 84.4 | 99.2 [98.4, 99.8] |
| 1,000 conversations | 0.7 | 250 | 99.6 [99.0, 100.0] | 98.5 [98.2, 98.8] | 84.8 | 99.8 [99.4, 100.0] |
| 1,000 conversations | 1.0 | 250 | 99.2 [98.4, 99.8] | 98.1 [97.8, 98.5] | 83.9 | 99.0 [98.0, 99.8] |
| 1,000 conversations | 1.3 | 230 | 98.3 [97.0, 99.3] | 97.6 [97.2, 98.0] | 81.8 | 98.6 [97.4, 99.6] |
| 1,000 conversations | 1.0, top-p 0.95, top-k 20 | 250 | 99.6 [99.0, 100.0] | 98.4 [98.1, 98.7] | 85.2 | 99.6 [99.0, 100.0] |
| 1,000, Qwen3.8-27B | 0 | 200 | 97.5 [96.0, 99.0] | 98.9 [98.6, 99.1] | 85.7 | 99.2 [98.2, 100.0] |
| 1,000, Qwen3.8-27B | 0.3 | 200 | 97.5 [96.0, 99.0] | 98.8 [98.5, 99.1] | 85.8 | 99.2 [98.2, 100.0] |
| 1,000, Qwen3.8-27B | 0.7 | 200 | 96.5 [94.8, 98.2] | 98.7 [98.4, 99.0] | 85.8 | 98.0 [96.5, 99.2] |
| 1,000, Qwen3.8-27B | 1.0 | 250 | 96.8 [95.2, 98.2] | 99.0 [98.7, 99.2] | 86.2 | 98.6 [97.6, 99.6] |
| 1,000, Qwen3.8-27B | 1.3 | 132 | 93.6 [90.5, 96.2] | 97.7 [97.2, 98.2] | 84.1 | 96.0 [93.9, 97.7] |
| 1,000, Qwen3.8-27B | 1.0, top-p 0.95, top-k 20 | 200 | 96.2 [94.5, 98.0] | 98.7 [98.4, 99.0] | 86.3 | 99.2 [98.2, 100.0] |
