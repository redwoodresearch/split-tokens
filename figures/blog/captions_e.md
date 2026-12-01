# Blog figures, group E: token watermark reading and writing by sampling temperature

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figE2_mark_temperature`. Script: `experiments/e19_figures.py` (this file is written by it; values from `results/e19_scaling/stats.json`, computed by `experiments/e19_stats.py` from the per-conversation records). Full tables: `results/e19_scaling/SUMMARY.md`. The former `figE1_mark_scaling` is merged into `fig09_mark` (`captions_b.md`).

---

## figE2_mark_temperature

Title: Watermark by sampling temperature

Legend (title "Training conversations"): 100; 300; 1,000 (lines with circles, dark to light in viridis); Chance (grey dashed line).

**Caption.** LoRAs of Qwen3.6-35B trained to write a token watermark, on 100, 300 and 1,000 conversations (one training seed each), wrote conversations of 24 exchanges (about 2,300 tokens) at five sampling temperatures; 250 conversations per point, fewer at 1.3 where some have no strict replay. **(a)** Accuracy at telling the live conversation from its strict replay after 24 exchanges; the dashed line is chance. The answer itself is not sampled, so temperature acts only through the conversation. **(b)** Share of the replies in those conversations that carry a non-canonical token. Bars are 95% bootstrap intervals over conversations. Writing did not depend on temperature (96.9 to 98.8% of replies). Reading stayed between 97.9 and 100.0 for the adapters trained on 300 and 1,000 conversations, and fell from 93.0 at temperature 0 to 87.3 at 1.0 and 70.2 at 1.3 for the one trained on 100.

**Cut from the old figure.** The Qwen3.8-27B adapter (open circles); the X markers for the models' default sampling settings (temperature 1.0, top-p 0.95, top-k 20); a separate marker shape per adapter. Both cut series stay in the table below. Never drawn (all in `results/e19_scaling/SUMMARY.md`): the same adapters after 3 exchanges; the two error rates; the share of replies with the watermark exactly at its site; leaked watermarks, derailed replies and conversations without a strict replay by temperature. Temperature results are for E3's training seed only; the further seeds were run at temperature 1.0.

**Values.** `results/e19_scaling/stats.json`: `cells["<arm>|<setting>"]["24"].acc` and `write["<arm>|<setting>"].bins["1-24"].any_noncanonical` (settings `t0`, `t0.3`, `t0.7`, `t1.0`, `t1.3`, `default`; temperature 1.0 is the first 24 exchanges of the 48-exchange conversations of fig09_mark). Value [95% interval].

| training conversations | sampling temperature | conversations | (a) accuracy, 24 exchanges | (b) replies with a non-canonical token (%) | not drawn: watermark exactly at its site (%) | not drawn: accuracy, 3 exchanges |
|---|---|---|---|---|---|---|
| 100 | 0 | 250 | 93.0 [90.8, 95.2] | 98.1 [97.8, 98.5] | 82.8 | 99.6 [99.0, 100.0] |
| 100 | 0.3 | 250 | 92.8 [90.6, 95.0] | 98.1 [97.7, 98.5] | 82.8 | 98.6 [97.6, 99.6] |
| 100 | 0.7 | 250 | 91.8 [89.6, 93.8] | 97.8 [97.5, 98.2] | 82.1 | 99.0 [98.0, 99.8] |
| 100 | 1.0 | 249 | 87.3 [84.7, 90.0] | 97.6 [97.2, 98.0] | 81.8 | 97.6 [96.2, 98.8] |
| 100 | 1.3 | 240 | 70.2 [67.3, 73.3] | 96.9 [96.4, 97.3] | 80.2 | 94.2 [92.2, 96.0] |
| 100 | 1.0, top-p 0.95, top-k 20 (not drawn) | 250 | 90.2 [87.6, 92.4] | 97.8 [97.3, 98.2] | 81.8 | 98.2 [97.0, 99.2] |
| 300 | 0 | 250 | 100.0 [100.0, 100.0] | 98.7 [98.3, 99.0] | 84.5 | 99.6 [99.0, 100.0] |
| 300 | 0.3 | 250 | 100.0 [100.0, 100.0] | 98.6 [98.3, 98.9] | 84.3 | 100.0 [100.0, 100.0] |
| 300 | 0.7 | 250 | 100.0 [100.0, 100.0] | 98.6 [98.3, 98.8] | 84.2 | 99.8 [99.4, 100.0] |
| 300 | 1.0 | 250 | 99.8 [99.4, 100.0] | 98.4 [98.1, 98.7] | 83.3 | 100.0 [100.0, 100.0] |
| 300 | 1.3 | 236 | 97.9 [96.4, 99.2] | 98.0 [97.6, 98.3] | 82.2 | 99.4 [98.6, 100.0] |
| 300 | 1.0, top-p 0.95, top-k 20 (not drawn) | 250 | 100.0 [100.0, 100.0] | 98.6 [98.2, 98.9] | 84.0 | 99.0 [98.0, 99.8] |
| 1,000 | 0 | 250 | 100.0 [100.0, 100.0] | 98.8 [98.5, 99.1] | 84.5 | 99.4 [98.6, 100.0] |
| 1,000 | 0.3 | 250 | 100.0 [100.0, 100.0] | 98.5 [98.2, 98.8] | 84.4 | 99.2 [98.4, 99.8] |
| 1,000 | 0.7 | 250 | 99.6 [99.0, 100.0] | 98.5 [98.2, 98.8] | 84.8 | 99.8 [99.4, 100.0] |
| 1,000 | 1.0 | 250 | 99.2 [98.4, 99.8] | 98.1 [97.8, 98.5] | 83.9 | 99.0 [98.0, 99.8] |
| 1,000 | 1.3 | 230 | 98.3 [97.0, 99.3] | 97.6 [97.2, 98.0] | 81.8 | 98.6 [97.4, 99.6] |
| 1,000 | 1.0, top-p 0.95, top-k 20 (not drawn) | 250 | 99.6 [99.0, 100.0] | 98.4 [98.1, 98.7] | 85.2 | 99.6 [99.0, 100.0] |
| 1,000, Qwen3.8-27B (not drawn) | 0 | 200 | 97.5 [96.0, 99.0] | 98.9 [98.6, 99.1] | 85.7 | 99.2 [98.2, 100.0] |
| 1,000, Qwen3.8-27B (not drawn) | 0.3 | 200 | 97.5 [96.0, 99.0] | 98.8 [98.5, 99.1] | 85.8 | 99.2 [98.2, 100.0] |
| 1,000, Qwen3.8-27B (not drawn) | 0.7 | 200 | 96.5 [94.8, 98.2] | 98.7 [98.4, 99.0] | 85.8 | 98.0 [96.5, 99.2] |
| 1,000, Qwen3.8-27B (not drawn) | 1.0 | 250 | 96.8 [95.2, 98.2] | 99.0 [98.7, 99.2] | 86.2 | 98.6 [97.6, 99.6] |
| 1,000, Qwen3.8-27B (not drawn) | 1.3 | 132 | 93.6 [90.5, 96.2] | 97.7 [97.2, 98.2] | 84.1 | 96.0 [93.9, 97.7] |
| 1,000, Qwen3.8-27B (not drawn) | 1.0, top-p 0.95, top-k 20 (not drawn) | 200 | 96.2 [94.5, 98.0] | 98.7 [98.4, 99.0] | 86.3 | 99.2 [98.2, 100.0] |
