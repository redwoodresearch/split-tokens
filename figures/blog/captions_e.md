# Blog figures, group E: four token watermarks by sampling temperature

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figE2_mark_temperature`. Script: `experiments/e19_figures.py` (this file is written by it). Values: `results/e20_watermarks/scaling/stats.json` (`<scheme>.cells["n<size>|<setting>"]["24"]` and `<scheme>.write["n<size>|<setting>"].bins["1-24"]`; the detached-space block is E19's). Names and colours of the watermarks: `experiments/figs/blog_wm_common.py`.

---

## figE2_mark_temperature

Title: Token watermarks by sampling temperature

Legend: Detached space; Subject and verb; Third word; Every “t” (one colour each, lines with circles).

**Caption.** Four fine-tuned copies of Qwen3.6-35B, each trained on 1,000 conversations to write one token watermark (colours) and to say whether a conversation is live or a replay, wrote 48-message conversations at five sampling temperatures (101 to 250 conversations per point). **(a)** Share of replies that carry the watermark (the rule written at one or more of its sites). **(b)** Accuracy at telling the live conversation from its strict replay, on conversations whose last reply carries the watermark; the dashed line is chance. Bars are 95% intervals over conversations. Temperature hardly changed what was written. Detection fell with temperature for the three new watermarks: at temperature 0 it was 100 (detached space), 97 (subject and verb), 81 (third word), 94 (every “t”), at 1.0 it was 100 (detached space), 86 (subject and verb), 60 (third word), 52 (every “t”). A live conversation was called live at every temperature; the errors were replays called live.

Ranges across the five temperatures, 1,000 training conversations. Replies with the watermark (%): detached space 81.8 to 84.8; subject and verb 96.6 to 98.0; third word 82.6 to 92.6; every “t” 99.8 to 99.9. Balanced accuracy: detached space 98.5 to 100.0; subject and verb 56.1 to 97.5; third word 50.0 to 81.5; every “t” 50.0 to 94.5. Replays called live (%, not drawn): detached space 0.0 to 2.9; subject and verb 4.9 to 87.7; third word 37.1 to 100.0; every “t” 11.1 to 100.0. Live conversations called live (%, not drawn): detached space 100.0 to 100.0; subject and verb 100.0 to 100.0; third word 100.0 to 100.0; every “t” 100.0 to 100.0. The answer is the next-token log-probability of the two answers, not a sample, so temperature acts only through the conversation the model wrote. Conversations without a strict replay (their token ids do not decode to valid text) are left out: see the column "excluded".

**Cut from the old figure.** The lines for the adapters trained on 100 and 300 conversations (the old figure drew three training sizes of the detached-space watermark; they stay in the table); the legend title; the panel names "Reading" and "Writing". Intermediate E20 drafts had panels for the share of the rule's sites written, for live conversations called live (100% in every cell) and for replays called live; all three are in the table. Cut earlier and still in `results/e19_scaling/SUMMARY.md`: the Qwen3.8-27B adapter, the models' default sampling settings (temperature 1.0, top-p 0.95, top-k 20), the same adapters after 3 exchanges, leaked watermarks and derailed replies by temperature. All adapters here are training seed 0.

**Values.** Value [95% interval]. Drawn: the rows with 1,000 training conversations. Panel (b) and the two rates beside it are computed on conversations whose last reply before the question carries the watermark.

| watermark | training conversations | sampling temperature | conversations | excluded (no strict replay) | (a) replies with the watermark (%) | conversations in (b) | (b) balanced accuracy | not drawn: live conversations called live (%) | not drawn: replays called live (%) | all conversations: balanced accuracy | all conversations: replays called live (%) | not drawn: sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) | drawn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Detached space | 100 | 0 | 250 | 0 | 82.8 [81.8, 83.8] | 205 | 93.4 [91.0, 95.6] | 100.0 | 13.2 | 93.0 [90.8, 95.2] | 14.0 [10.2, 18.8] | 82.8 [81.8, 83.8] | 98.1 [97.8, 98.5] | no |
| Detached space | 100 | 0.3 | 250 | 0 | 82.8 [81.8, 83.9] | 200 | 93.2 [90.8, 95.5] | 100.0 | 13.5 | 92.8 [90.6, 95.0] | 14.4 [10.6, 19.3] | 82.8 [81.8, 83.9] | 98.1 [97.7, 98.5] | no |
| Detached space | 100 | 0.7 | 250 | 0 | 82.1 [81.1, 83.0] | 200 | 92.5 [90.0, 94.8] | 100.0 | 15.0 | 91.8 [89.6, 93.8] | 16.4 [12.3, 21.5] | 82.1 [81.1, 83.0] | 97.8 [97.5, 98.2] | no |
| Detached space | 100 | 1 | 249 | 1 | 81.8 [80.7, 82.9] | 197 | 87.6 [84.5, 90.4] | 100.0 | 24.9 | 87.3 [84.7, 90.0] | 25.3 [20.3, 31.0] | 81.8 [80.7, 82.9] | 97.6 [97.2, 98.0] | no |
| Detached space | 100 | 1.3 | 240 | 10 | 80.2 [79.1, 81.3] | 188 | 71.8 [68.1, 75.3] | 100.0 | 56.4 | 70.2 [67.3, 73.3] | 59.6 [53.3, 65.6] | 80.2 [79.1, 81.3] | 96.9 [96.4, 97.3] | no |
| Detached space | 300 | 0 | 250 | 0 | 84.5 [83.5, 85.5] | 209 | 100.0 [100.0, 100.0] | 100.0 | 0.0 | 100.0 [100.0, 100.0] | 0.0 [0.0, 1.5] | 84.5 [83.5, 85.5] | 98.7 [98.3, 99.0] | no |
| Detached space | 300 | 0.3 | 250 | 0 | 84.3 [83.3, 85.2] | 202 | 100.0 [100.0, 100.0] | 100.0 | 0.0 | 100.0 [100.0, 100.0] | 0.0 [0.0, 1.5] | 84.3 [83.3, 85.2] | 98.6 [98.3, 98.9] | no |
| Detached space | 300 | 0.7 | 250 | 0 | 84.2 [83.2, 85.1] | 205 | 100.0 [100.0, 100.0] | 100.0 | 0.0 | 100.0 [100.0, 100.0] | 0.0 [0.0, 1.5] | 84.2 [83.2, 85.1] | 98.6 [98.3, 98.8] | no |
| Detached space | 300 | 1 | 250 | 0 | 83.3 [82.4, 84.2] | 201 | 100.0 [100.0, 100.0] | 100.0 | 0.0 | 99.8 [99.4, 100.0] | 0.4 [0.1, 2.2] | 83.3 [82.4, 84.2] | 98.4 [98.1, 98.7] | no |
| Detached space | 300 | 1.3 | 236 | 14 | 82.2 [81.2, 83.3] | 188 | 97.9 [96.3, 99.2] | 100.0 | 4.3 | 97.9 [96.4, 99.2] | 4.2 [2.3, 7.6] | 82.2 [81.2, 83.3] | 98.0 [97.6, 98.3] | no |
| Detached space | 1,000 | 0 | 250 | 0 | 84.5 [83.6, 85.4] | 199 | 100.0 [100.0, 100.0] | 100.0 | 0.0 | 100.0 [100.0, 100.0] | 0.0 [0.0, 1.5] | 84.5 [83.6, 85.4] | 98.8 [98.5, 99.1] | yes |
| Detached space | 1,000 | 0.3 | 250 | 0 | 84.4 [83.6, 85.3] | 199 | 100.0 [100.0, 100.0] | 100.0 | 0.0 | 100.0 [100.0, 100.0] | 0.0 [0.0, 1.5] | 84.4 [83.6, 85.3] | 98.5 [98.2, 98.8] | yes |
| Detached space | 1,000 | 0.7 | 250 | 0 | 84.8 [83.9, 85.6] | 200 | 99.5 [98.8, 100.0] | 100.0 | 1.0 | 99.6 [99.0, 100.0] | 0.8 [0.2, 2.9] | 84.8 [83.9, 85.6] | 98.5 [98.2, 98.8] | yes |
| Detached space | 1,000 | 1 | 250 | 0 | 83.9 [82.9, 84.8] | 202 | 99.5 [98.8, 100.0] | 100.0 | 1.0 | 99.2 [98.4, 99.8] | 1.6 [0.6, 4.0] | 83.9 [82.9, 84.8] | 98.1 [97.8, 98.5] | yes |
| Detached space | 1,000 | 1.3 | 230 | 20 | 81.8 [80.8, 82.8] | 172 | 98.5 [97.1, 99.7] | 100.0 | 2.9 | 98.3 [97.0, 99.3] | 3.5 [1.8, 6.7] | 81.8 [80.8, 82.8] | 97.6 [97.2, 98.0] | yes |
| Subject and verb | 100 | 0 | 200 | 0 | 90.6 [89.7, 91.6] | 163 | 62.3 [59.2, 65.6] | 100.0 | 75.5 | 62.3 [59.2, 65.2] | 75.5 [69.1, 80.9] | 49.7 [48.9, 50.5] | 92.4 [91.5, 93.2] | no |
| Subject and verb | 100 | 0.3 | 200 | 0 | 89.7 [88.7, 90.7] | 156 | 62.2 [59.0, 65.7] | 100.0 | 75.6 | 63.0 [60.0, 66.2] | 74.0 [67.5, 79.6] | 48.3 [47.6, 49.1] | 92.2 [91.3, 93.1] | no |
| Subject and verb | 100 | 0.7 | 200 | 0 | 89.9 [88.8, 90.9] | 160 | 58.4 [55.6, 61.3] | 100.0 | 83.1 | 58.2 [55.8, 61.0] | 83.5 [77.7, 88.0] | 49.0 [48.2, 49.8] | 93.5 [92.7, 94.2] | no |
| Subject and verb | 100 | 1 | 200 | 0 | 90.0 [89.0, 90.9] | 159 | 52.2 [50.6, 54.1] | 100.0 | 95.6 | 52.5 [51.0, 54.0] | 95.0 [91.0, 97.3] | 48.6 [47.9, 49.4] | 94.5 [93.8, 95.2] | no |
| Subject and verb | 100 | 1.3 | 192 | 8 | 90.6 [89.8, 91.5] | 167 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.0, 100.0] | 49.3 [48.6, 50.0] | 96.4 [95.8, 97.0] | no |
| Subject and verb | 300 | 0 | 200 | 0 | 94.8 [94.2, 95.5] | 177 | 79.4 [75.7, 83.1] | 100.0 | 41.2 | 80.0 [76.5, 83.3] | 40.0 [33.5, 46.9] | 65.2 [64.5, 65.9] | 96.5 [95.9, 97.0] | no |
| Subject and verb | 300 | 0.3 | 200 | 0 | 95.5 [94.8, 96.1] | 174 | 77.9 [74.1, 81.3] | 100.0 | 44.3 | 79.0 [75.5, 82.2] | 42.0 [35.4, 48.9] | 65.2 [64.5, 65.8] | 96.5 [96.0, 97.0] | no |
| Subject and verb | 300 | 0.7 | 200 | 0 | 95.2 [94.5, 95.8] | 179 | 74.9 [71.2, 78.5] | 100.0 | 50.3 | 75.0 [71.8, 78.5] | 50.0 [43.1, 56.9] | 64.4 [63.8, 65.0] | 96.7 [96.2, 97.2] | no |
| Subject and verb | 300 | 1 | 200 | 0 | 95.0 [94.5, 95.6] | 180 | 60.6 [57.8, 63.6] | 100.0 | 78.9 | 60.0 [57.2, 62.7] | 80.0 [73.9, 85.0] | 63.9 [63.3, 64.6] | 97.6 [97.1, 98.0] | no |
| Subject and verb | 300 | 1.3 | 194 | 6 | 95.3 [94.7, 95.9] | 180 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.1, 100.0] | 62.6 [61.9, 63.3] | 98.5 [98.1, 98.8] | no |
| Subject and verb | 1,000 | 0 | 200 | 0 | 97.9 [97.5, 98.3] | 182 | 97.0 [95.1, 98.6] | 100.0 | 6.0 | 97.2 [95.5, 98.8] | 5.5 [3.1, 9.6] | 79.7 [79.2, 80.3] | 97.7 [97.2, 98.1] | yes |
| Subject and verb | 1,000 | 0.3 | 200 | 0 | 98.0 [97.6, 98.4] | 183 | 97.5 [95.9, 98.9] | 100.0 | 4.9 | 97.8 [96.2, 99.0] | 4.5 [2.4, 8.3] | 79.3 [78.7, 79.8] | 97.5 [97.1, 98.0] | yes |
| Subject and verb | 1,000 | 0.7 | 200 | 0 | 97.8 [97.4, 98.2] | 185 | 93.0 [90.3, 95.4] | 100.0 | 14.1 | 93.2 [90.8, 95.8] | 13.5 [9.4, 18.9] | 77.0 [76.4, 77.6] | 97.8 [97.3, 98.2] | yes |
| Subject and verb | 1,000 | 1 | 200 | 0 | 97.5 [97.0, 97.9] | 186 | 85.8 [82.5, 89.0] | 100.0 | 28.5 | 86.5 [83.5, 89.5] | 27.0 [21.3, 33.5] | 74.9 [74.3, 75.5] | 98.2 [97.8, 98.6] | yes |
| Subject and verb | 1,000 | 1.3 | 179 | 21 | 96.6 [96.1, 97.1] | 163 | 56.1 [53.7, 58.9] | 100.0 | 87.7 | 55.9 [53.6, 58.4] | 88.3 [82.7, 92.2] | 69.8 [69.2, 70.4] | 98.7 [98.4, 99.0] | yes |
| Third word | 100 | 0 | 200 | 0 | 82.2 [81.0, 83.4] | 157 | 73.2 [69.4, 77.4] | 100.0 | 53.5 | 73.5 [70.2, 76.8] | 53.0 [46.1, 59.8] | 44.7 [43.9, 45.6] | 96.0 [95.4, 96.5] | no |
| Third word | 100 | 0.3 | 200 | 0 | 81.6 [80.5, 82.9] | 160 | 70.6 [66.6, 74.7] | 100.0 | 58.8 | 71.8 [68.2, 75.0] | 56.5 [49.6, 63.2] | 44.6 [43.7, 45.4] | 96.2 [95.7, 96.8] | no |
| Third word | 100 | 0.7 | 200 | 0 | 80.4 [79.1, 81.8] | 158 | 66.1 [62.3, 69.9] | 100.0 | 67.7 | 65.8 [62.5, 69.0] | 68.5 [61.8, 74.5] | 43.7 [42.7, 44.7] | 96.4 [95.9, 96.9] | no |
| Third word | 100 | 1 | 197 | 3 | 81.0 [79.8, 82.2] | 148 | 56.1 [53.4, 58.8] | 100.0 | 87.8 | 55.3 [53.3, 57.6] | 89.3 [84.3, 92.9] | 44.3 [43.3, 45.2] | 97.0 [96.5, 97.4] | no |
| Third word | 100 | 1.3 | 176 | 24 | 79.7 [78.4, 80.9] | 118 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [97.9, 100.0] | 41.7 [40.8, 42.6] | 97.9 [97.4, 98.4] | no |
| Third word | 300 | 0 | 200 | 0 | 89.4 [88.6, 90.3] | 167 | 85.3 [81.7, 88.9] | 100.0 | 29.3 | 85.0 [82.0, 88.2] | 30.0 [24.1, 36.7] | 56.9 [56.0, 57.9] | 97.0 [96.5, 97.4] | no |
| Third word | 300 | 0.3 | 200 | 0 | 88.8 [87.9, 89.8] | 167 | 85.0 [81.4, 88.6] | 100.0 | 29.9 | 84.7 [81.8, 88.0] | 30.5 [24.5, 37.2] | 56.4 [55.5, 57.3] | 96.7 [96.1, 97.2] | no |
| Third word | 300 | 0.7 | 200 | 0 | 88.6 [87.6, 89.5] | 165 | 78.8 [75.2, 82.4] | 100.0 | 42.4 | 77.8 [74.5, 81.2] | 44.5 [37.8, 51.4] | 55.6 [54.7, 56.5] | 96.9 [96.4, 97.4] | no |
| Third word | 300 | 1 | 199 | 1 | 87.1 [86.1, 88.1] | 158 | 66.8 [63.3, 70.6] | 100.0 | 66.5 | 67.6 [64.3, 70.9] | 64.8 [58.0, 71.1] | 53.2 [52.2, 54.1] | 97.2 [96.8, 97.7] | no |
| Third word | 300 | 1.3 | 182 | 18 | 83.3 [82.2, 84.2] | 145 | 50.3 [50.0, 51.0] | 100.0 | 99.3 | 51.1 [50.3, 52.2] | 97.8 [94.5, 99.1] | 47.2 [46.3, 48.0] | 98.5 [98.2, 98.8] | no |
| Third word | 1,000 | 0 | 200 | 0 | 92.6 [91.8, 93.4] | 178 | 80.6 [76.7, 84.0] | 100.0 | 38.8 | 81.5 [78.2, 84.7] | 37.0 [30.6, 43.9] | 66.9 [65.9, 67.8] | 98.6 [98.3, 99.0] | yes |
| Third word | 1,000 | 0.3 | 200 | 0 | 92.6 [91.8, 93.3] | 170 | 81.5 [77.6, 85.0] | 100.0 | 37.1 | 81.0 [77.8, 84.0] | 38.0 [31.6, 44.9] | 67.2 [66.3, 68.1] | 98.8 [98.5, 99.1] | yes |
| Third word | 1,000 | 0.7 | 200 | 0 | 92.2 [91.4, 93.0] | 170 | 77.1 [73.5, 80.6] | 100.0 | 45.9 | 77.2 [73.8, 80.8] | 45.5 [38.7, 52.4] | 65.1 [64.2, 66.0] | 98.8 [98.5, 99.1] | yes |
| Third word | 1,000 | 1 | 200 | 0 | 91.0 [90.1, 91.9] | 169 | 60.4 [57.4, 63.6] | 100.0 | 79.3 | 60.8 [58.0, 64.0] | 78.5 [72.3, 83.6] | 62.2 [61.3, 63.1] | 98.9 [98.6, 99.2] | yes |
| Third word | 1,000 | 1.3 | 160 | 40 | 82.6 [81.5, 83.7] | 107 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [97.7, 100.0] | 52.9 [51.9, 53.9] | 99.2 [98.9, 99.4] | yes |
| Every “t” | 100 | 0 | 197 | 3 | 99.9 [99.8, 100.0] | 195 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.1, 100.0] | 97.1 [96.9, 97.2] | 99.4 [99.1, 99.6] | no |
| Every “t” | 100 | 0.3 | 197 | 3 | 99.8 [99.7, 99.9] | 193 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.1, 100.0] | 96.9 [96.7, 97.0] | 99.4 [99.1, 99.6] | no |
| Every “t” | 100 | 0.7 | 192 | 8 | 99.9 [99.8, 100.0] | 189 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.0, 100.0] | 96.8 [96.7, 97.0] | 99.3 [99.1, 99.6] | no |
| Every “t” | 100 | 1 | 189 | 11 | 99.9 [99.8, 100.0] | 186 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.0, 100.0] | 96.7 [96.5, 96.9] | 99.4 [99.2, 99.7] | no |
| Every “t” | 100 | 1.3 | 99 | 101 | 99.7 [99.5, 99.9] | 95 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [96.3, 100.0] | 94.6 [94.1, 95.1] | 98.6 [97.7, 99.3] | no |
| Every “t” | 300 | 0 | 200 | 0 | 100.0 [99.9, 100.0] | 197 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.1, 100.0] | 97.9 [97.8, 98.0] | 99.3 [99.1, 99.6] | no |
| Every “t” | 300 | 0.3 | 200 | 0 | 99.9 [99.9, 100.0] | 197 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.1, 100.0] | 97.8 [97.6, 97.9] | 99.5 [99.3, 99.7] | no |
| Every “t” | 300 | 0.7 | 198 | 2 | 99.9 [99.9, 100.0] | 194 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.1, 100.0] | 97.5 [97.4, 97.7] | 99.3 [99.1, 99.6] | no |
| Every “t” | 300 | 1 | 198 | 2 | 99.9 [99.8, 100.0] | 195 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [98.1, 100.0] | 97.5 [97.4, 97.7] | 99.5 [99.3, 99.6] | no |
| Every “t” | 300 | 1.3 | 112 | 88 | 99.9 [99.8, 100.0] | 110 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [96.7, 100.0] | 96.1 [96.0, 96.3] | 99.4 [99.2, 99.6] | no |
| Every “t” | 1,000 | 0 | 200 | 0 | 99.9 [99.8, 100.0] | 199 | 94.5 [92.0, 96.5] | 100.0 | 11.1 | 94.5 [92.0, 96.5] | 11.0 [7.4, 16.1] | 98.1 [98.0, 98.2] | 99.4 [99.2, 99.6] | yes |
| Every “t” | 1,000 | 0.3 | 200 | 0 | 99.8 [99.7, 99.9] | 197 | 92.6 [90.1, 94.9] | 100.0 | 14.7 | 92.5 [90.2, 95.0] | 15.0 [10.7, 20.6] | 98.0 [97.8, 98.1] | 99.5 [99.2, 99.6] | yes |
| Every “t” | 1,000 | 0.7 | 200 | 0 | 99.9 [99.8, 100.0] | 196 | 75.8 [72.4, 79.3] | 100.0 | 48.5 | 75.5 [72.0, 79.0] | 49.0 [42.2, 55.9] | 97.7 [97.6, 97.8] | 99.4 [99.2, 99.6] | yes |
| Every “t” | 1,000 | 1 | 200 | 0 | 99.9 [99.8, 100.0] | 198 | 52.3 [51.0, 53.8] | 100.0 | 95.5 | 52.2 [51.0, 53.8] | 95.5 [91.7, 97.6] | 97.3 [97.2, 97.5] | 99.4 [99.1, 99.6] | yes |
| Every “t” | 1,000 | 1.3 | 101 | 99 | 99.9 [99.8, 100.0] | 101 | 50.0 [50.0, 50.0] | 100.0 | 100.0 | 50.0 [50.0, 50.0] | 100.0 [96.3, 100.0] | 90.0 [89.1, 90.8] | 99.5 [99.3, 99.7] | yes |
