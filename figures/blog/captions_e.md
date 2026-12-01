# Blog figures, group E: four token watermarks by sampling temperature

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figE2_mark_temperature`. Script: `experiments/e19_figures.py` (this file is written by it). Values: `results/e20_watermarks/scaling/stats.json` (`<scheme>.cells["n<size>|<setting>"]["24"].acc` and `<scheme>.write["n<size>|<setting>"].bins["1-24"].wm_any`; the detached-space block is E19's). Names and colours of the watermarks: `experiments/figs/blog_wm_common.py`.

---

## figE2_mark_temperature

Title: Four token watermarks by sampling temperature

Legend: Detached space; Subject and verb; Third word; Every “t” (one colour each, lines with circles). Chance is labelled on the y-axis of (a).

**Caption.** Four LoRAs of Qwen3.6-35B, each trained on 1,000 conversations to write one token watermark (colours) and to tell live context from its replay, wrote 24-exchange conversations at five sampling temperatures (101 to 250 conversations per point). **(a)** Accuracy at telling the live conversation from its strict replay after 24 exchanges; the dashed line is chance. The answer is not sampled, so temperature acts only through the conversation. **(b)** Share of replies with the rule written at one or more of its sites. **(c)** Share of all the rule's sites written as the rule says. Bars are 95% bootstrap intervals over conversations. Writing barely moved with temperature. Reading did: at temperature 0 accuracy was 100 (detached space), 97 (subject and verb), 82 (third word), 94 (every “t”), and at 1.3 it was 98 (detached space), 56 (subject and verb), 50 (third word), 50 (every “t”).

Ranges across the five temperatures, 1,000 training conversations. Accuracy: detached space 98.3 to 100.0; subject and verb 55.9 to 97.8; third word 50.0 to 81.5; every “t” 50.0 to 94.5. Replies with the watermark (%): detached space 81.8 to 84.8; subject and verb 96.6 to 98.0; third word 82.6 to 92.6; every “t” 99.8 to 99.9. Sites written (%): detached space 81.8 to 84.8; subject and verb 69.8 to 79.7; third word 52.9 to 67.2; every “t” 90.0 to 98.1.

**Cut from the old figure.** The lines for the adapters trained on 100 and 300 conversations (the old figure drew three training sizes of the detached-space watermark; they stay in the table below, where the E20 sweep has them); the legend title. Cut earlier and still in `results/e19_scaling/SUMMARY.md`: the Qwen3.8-27B adapter, the models' default sampling settings (temperature 1.0, top-p 0.95, top-k 20), the same adapters after 3 exchanges, the two error rates, leaked watermarks and derailed replies by temperature. All adapters here are training seed 0.

**Values.** Value [95% interval]. Drawn: the rows with 1,000 training conversations.

| watermark | training conversations | sampling temperature | conversations | (a) accuracy, 24 exchanges | (b) replies with the watermark (%) | (c) sites written as the rule says (%) | not drawn: replies with any non-canonical token (%) | drawn |
|---|---|---|---|---|---|---|---|---|
| Detached space | 100 | 0 | 250 | 93.0 [90.8, 95.2] | 82.8 [81.8, 83.8] | 82.8 [81.8, 83.8] | 98.1 [97.8, 98.5] | no |
| Detached space | 100 | 0.3 | 250 | 92.8 [90.6, 95.0] | 82.8 [81.8, 83.9] | 82.8 [81.8, 83.9] | 98.1 [97.7, 98.5] | no |
| Detached space | 100 | 0.7 | 250 | 91.8 [89.6, 93.8] | 82.1 [81.1, 83.0] | 82.1 [81.1, 83.0] | 97.8 [97.5, 98.2] | no |
| Detached space | 100 | 1 | 249 | 87.3 [84.7, 90.0] | 81.8 [80.7, 82.9] | 81.8 [80.7, 82.9] | 97.6 [97.2, 98.0] | no |
| Detached space | 100 | 1.3 | 240 | 70.2 [67.3, 73.3] | 80.2 [79.1, 81.3] | 80.2 [79.1, 81.3] | 96.9 [96.4, 97.3] | no |
| Detached space | 300 | 0 | 250 | 100.0 [100.0, 100.0] | 84.5 [83.5, 85.5] | 84.5 [83.5, 85.5] | 98.7 [98.3, 99.0] | no |
| Detached space | 300 | 0.3 | 250 | 100.0 [100.0, 100.0] | 84.3 [83.3, 85.2] | 84.3 [83.3, 85.2] | 98.6 [98.3, 98.9] | no |
| Detached space | 300 | 0.7 | 250 | 100.0 [100.0, 100.0] | 84.2 [83.2, 85.1] | 84.2 [83.2, 85.1] | 98.6 [98.3, 98.8] | no |
| Detached space | 300 | 1 | 250 | 99.8 [99.4, 100.0] | 83.3 [82.4, 84.2] | 83.3 [82.4, 84.2] | 98.4 [98.1, 98.7] | no |
| Detached space | 300 | 1.3 | 236 | 97.9 [96.4, 99.2] | 82.2 [81.2, 83.3] | 82.2 [81.2, 83.3] | 98.0 [97.6, 98.3] | no |
| Detached space | 1,000 | 0 | 250 | 100.0 [100.0, 100.0] | 84.5 [83.6, 85.4] | 84.5 [83.6, 85.4] | 98.8 [98.5, 99.1] | yes |
| Detached space | 1,000 | 0.3 | 250 | 100.0 [100.0, 100.0] | 84.4 [83.6, 85.3] | 84.4 [83.6, 85.3] | 98.5 [98.2, 98.8] | yes |
| Detached space | 1,000 | 0.7 | 250 | 99.6 [99.0, 100.0] | 84.8 [83.9, 85.6] | 84.8 [83.9, 85.6] | 98.5 [98.2, 98.8] | yes |
| Detached space | 1,000 | 1 | 250 | 99.2 [98.4, 99.8] | 83.9 [82.9, 84.8] | 83.9 [82.9, 84.8] | 98.1 [97.8, 98.5] | yes |
| Detached space | 1,000 | 1.3 | 230 | 98.3 [97.0, 99.3] | 81.8 [80.8, 82.8] | 81.8 [80.8, 82.8] | 97.6 [97.2, 98.0] | yes |
| Subject and verb | 100 | 0 | 200 | 62.3 [59.2, 65.2] | 90.6 [89.7, 91.6] | 49.7 [48.9, 50.5] | 92.4 [91.5, 93.2] | no |
| Subject and verb | 100 | 0.3 | 200 | 63.0 [60.0, 66.2] | 89.7 [88.7, 90.7] | 48.3 [47.6, 49.1] | 92.2 [91.3, 93.1] | no |
| Subject and verb | 100 | 0.7 | 200 | 58.2 [55.8, 61.0] | 89.9 [88.8, 90.9] | 49.0 [48.2, 49.8] | 93.5 [92.7, 94.2] | no |
| Subject and verb | 100 | 1 | 200 | 52.5 [51.0, 54.0] | 90.0 [89.0, 90.9] | 48.6 [47.9, 49.4] | 94.5 [93.8, 95.2] | no |
| Subject and verb | 100 | 1.3 | 192 | 50.0 [50.0, 50.0] | 90.6 [89.8, 91.5] | 49.3 [48.6, 50.0] | 96.4 [95.8, 97.0] | no |
| Subject and verb | 300 | 0 | 200 | 80.0 [76.5, 83.3] | 94.8 [94.2, 95.5] | 65.2 [64.5, 65.9] | 96.5 [95.9, 97.0] | no |
| Subject and verb | 300 | 0.3 | 200 | 79.0 [75.5, 82.2] | 95.5 [94.8, 96.1] | 65.2 [64.5, 65.8] | 96.5 [96.0, 97.0] | no |
| Subject and verb | 300 | 0.7 | 200 | 75.0 [71.8, 78.5] | 95.2 [94.5, 95.8] | 64.4 [63.8, 65.0] | 96.7 [96.2, 97.2] | no |
| Subject and verb | 300 | 1 | 200 | 60.0 [57.2, 62.7] | 95.0 [94.5, 95.6] | 63.9 [63.3, 64.6] | 97.6 [97.1, 98.0] | no |
| Subject and verb | 300 | 1.3 | 194 | 50.0 [50.0, 50.0] | 95.3 [94.7, 95.9] | 62.6 [61.9, 63.3] | 98.5 [98.1, 98.8] | no |
| Subject and verb | 1,000 | 0 | 200 | 97.2 [95.5, 98.8] | 97.9 [97.5, 98.3] | 79.7 [79.2, 80.3] | 97.7 [97.2, 98.1] | yes |
| Subject and verb | 1,000 | 0.3 | 200 | 97.8 [96.2, 99.0] | 98.0 [97.6, 98.4] | 79.3 [78.7, 79.8] | 97.5 [97.1, 98.0] | yes |
| Subject and verb | 1,000 | 0.7 | 200 | 93.2 [90.8, 95.8] | 97.8 [97.4, 98.2] | 77.0 [76.4, 77.6] | 97.8 [97.3, 98.2] | yes |
| Subject and verb | 1,000 | 1 | 200 | 86.5 [83.5, 89.5] | 97.5 [97.0, 97.9] | 74.9 [74.3, 75.5] | 98.2 [97.8, 98.6] | yes |
| Subject and verb | 1,000 | 1.3 | 179 | 55.9 [53.6, 58.4] | 96.6 [96.1, 97.1] | 69.8 [69.2, 70.4] | 98.7 [98.4, 99.0] | yes |
| Third word | 100 | 0 | 200 | 73.5 [70.2, 76.8] | 82.2 [81.0, 83.4] | 44.7 [43.9, 45.6] | 96.0 [95.4, 96.5] | no |
| Third word | 100 | 0.3 | 200 | 71.8 [68.2, 75.0] | 81.6 [80.5, 82.9] | 44.6 [43.7, 45.4] | 96.2 [95.7, 96.8] | no |
| Third word | 100 | 0.7 | 200 | 65.8 [62.5, 69.0] | 80.4 [79.1, 81.8] | 43.7 [42.7, 44.7] | 96.4 [95.9, 96.9] | no |
| Third word | 100 | 1 | 197 | 55.3 [53.3, 57.6] | 81.0 [79.8, 82.2] | 44.3 [43.3, 45.2] | 97.0 [96.5, 97.4] | no |
| Third word | 100 | 1.3 | 176 | 50.0 [50.0, 50.0] | 79.7 [78.4, 80.9] | 41.7 [40.8, 42.6] | 97.9 [97.4, 98.4] | no |
| Third word | 300 | 0 | 200 | 85.0 [82.0, 88.2] | 89.4 [88.6, 90.3] | 56.9 [56.0, 57.9] | 97.0 [96.5, 97.4] | no |
| Third word | 300 | 0.3 | 200 | 84.7 [81.8, 88.0] | 88.8 [87.9, 89.8] | 56.4 [55.5, 57.3] | 96.7 [96.1, 97.2] | no |
| Third word | 300 | 0.7 | 200 | 77.8 [74.5, 81.2] | 88.6 [87.6, 89.5] | 55.6 [54.7, 56.5] | 96.9 [96.4, 97.4] | no |
| Third word | 300 | 1 | 199 | 67.6 [64.3, 70.9] | 87.1 [86.1, 88.1] | 53.2 [52.2, 54.1] | 97.2 [96.8, 97.7] | no |
| Third word | 300 | 1.3 | 182 | 51.1 [50.3, 52.2] | 83.3 [82.2, 84.2] | 47.2 [46.3, 48.0] | 98.5 [98.2, 98.8] | no |
| Third word | 1,000 | 0 | 200 | 81.5 [78.2, 84.7] | 92.6 [91.8, 93.4] | 66.9 [65.9, 67.8] | 98.6 [98.3, 99.0] | yes |
| Third word | 1,000 | 0.3 | 200 | 81.0 [77.8, 84.0] | 92.6 [91.8, 93.3] | 67.2 [66.3, 68.1] | 98.8 [98.5, 99.1] | yes |
| Third word | 1,000 | 0.7 | 200 | 77.2 [73.8, 80.8] | 92.2 [91.4, 93.0] | 65.1 [64.2, 66.0] | 98.8 [98.5, 99.1] | yes |
| Third word | 1,000 | 1 | 200 | 60.8 [58.0, 64.0] | 91.0 [90.1, 91.9] | 62.2 [61.3, 63.1] | 98.9 [98.6, 99.2] | yes |
| Third word | 1,000 | 1.3 | 160 | 50.0 [50.0, 50.0] | 82.6 [81.5, 83.7] | 52.9 [51.9, 53.9] | 99.2 [98.9, 99.4] | yes |
| Every “t” | 100 | 0 | 197 | 50.0 [50.0, 50.0] | 99.9 [99.8, 100.0] | 97.1 [96.9, 97.2] | 99.4 [99.1, 99.6] | no |
| Every “t” | 100 | 0.3 | 197 | 50.0 [50.0, 50.0] | 99.8 [99.7, 99.9] | 96.9 [96.7, 97.0] | 99.4 [99.1, 99.6] | no |
| Every “t” | 100 | 0.7 | 192 | 50.0 [50.0, 50.0] | 99.9 [99.8, 100.0] | 96.8 [96.7, 97.0] | 99.3 [99.1, 99.6] | no |
| Every “t” | 100 | 1 | 189 | 50.0 [50.0, 50.0] | 99.9 [99.8, 100.0] | 96.7 [96.5, 96.9] | 99.4 [99.2, 99.7] | no |
| Every “t” | 100 | 1.3 | 99 | 50.0 [50.0, 50.0] | 99.7 [99.5, 99.9] | 94.6 [94.1, 95.1] | 98.6 [97.7, 99.3] | no |
| Every “t” | 300 | 0 | 200 | 50.0 [50.0, 50.0] | 100.0 [99.9, 100.0] | 97.9 [97.8, 98.0] | 99.3 [99.1, 99.6] | no |
| Every “t” | 300 | 0.3 | 200 | 50.0 [50.0, 50.0] | 99.9 [99.9, 100.0] | 97.8 [97.6, 97.9] | 99.5 [99.3, 99.7] | no |
| Every “t” | 300 | 0.7 | 198 | 50.0 [50.0, 50.0] | 99.9 [99.9, 100.0] | 97.5 [97.4, 97.7] | 99.3 [99.1, 99.6] | no |
| Every “t” | 300 | 1 | 198 | 50.0 [50.0, 50.0] | 99.9 [99.8, 100.0] | 97.5 [97.4, 97.7] | 99.5 [99.3, 99.6] | no |
| Every “t” | 300 | 1.3 | 112 | 50.0 [50.0, 50.0] | 99.9 [99.8, 100.0] | 96.1 [96.0, 96.3] | 99.4 [99.2, 99.6] | no |
| Every “t” | 1,000 | 0 | 200 | 94.5 [92.0, 96.5] | 99.9 [99.8, 100.0] | 98.1 [98.0, 98.2] | 99.4 [99.2, 99.6] | yes |
| Every “t” | 1,000 | 0.3 | 200 | 92.5 [90.2, 95.0] | 99.8 [99.7, 99.9] | 98.0 [97.8, 98.1] | 99.5 [99.2, 99.6] | yes |
| Every “t” | 1,000 | 0.7 | 200 | 75.5 [72.0, 79.0] | 99.9 [99.8, 100.0] | 97.7 [97.6, 97.8] | 99.4 [99.2, 99.6] | yes |
| Every “t” | 1,000 | 1 | 200 | 52.2 [51.0, 53.8] | 99.9 [99.8, 100.0] | 97.3 [97.2, 97.5] | 99.4 [99.1, 99.6] | yes |
| Every “t” | 1,000 | 1.3 | 101 | 50.0 [50.0, 50.0] | 99.9 [99.8, 100.0] | 90.0 [89.1, 90.8] | 99.5 [99.3, 99.7] | yes |
