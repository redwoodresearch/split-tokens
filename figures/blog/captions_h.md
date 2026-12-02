# Blog figures, group H: non-canonical tokenization over pretraining (E24)

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figH_pretraining`. Script: `experiments/e24_figure.py` (this file is written by it; prose in `experiments/e24_text.py`). Values: `results/e24_pretrain/stats.json` (`checkpoints["<key>"].all`). Checkpoints: `results/e24_pretrain/checkpoints.md`. Tests and verdicts: `results/e24_pretrain/SUMMARY.md`.

---

## figH_pretraining

Title: Non-canonical tokenization over pretraining

Legend: OLMo 2 7B; OLMo 2 13B; Olmo 3 7B (one colour each, lines with circles; shaded band = 95% bootstrap interval over the 494 documents).

**Caption.** Public intermediate checkpoints of three OLMo pretraining runs (colours), all scoring the same 494 held-out documents with the same tokenizer; x is the number of tokens the run had seen. A token sequence is non-canonical when the tokenizer would cut the same text differently. **(a)** How often, per 1,000 tokens, a checkpoint about to write exactly this text would start it with a token other than the canonical one (log scale). **(b)** The same preference as log-odds against the canonical start of the same text, averaged over the positions where any checkpoint gives the non-canonical start at least 1 in 1,000: a geometric summary that a few extreme positions cannot carry. **(c)** The checkpoint is given the first half of a word as a non-canonical token; y is how often its top prediction is the token that finishes the word, among the words it predicts correctly in the ordinary way. More pretraining steadily lowers the preference for non-canonical tokenization in (a) and (b); the ability in (c) appears early, stays at a few percent and never grows.

Numbers behind the caption, first to last checkpoint of each run (OLMo 2 7B, OLMo 2 13B, Olmo 3 7B). (a) 54.0 to 2.9, 10.5 to 2.2, 21.6 to 2.3 per 1,000 tokens. (b) -6.2 to -12.0, -9.3 to -12.3, -7.8 to -12.4 nats. (c) 6.2%, 4.8% and 4.9% at the end of stage 1; over all 3,000 word positions, known or not, 4.0%, 3.0% and 3.3%. Tests (Spearman correlation with log tokens, pooled over the runs): (a) -0.93, (b) -0.93, both p below 5e-7; (c) +0.83 over the whole run (p = 5e-7), +0.49 over the last six checkpoints of each run (p = 0.06).

What the figure does not carry. The split by language: on English documents the level in (c) is lower (0.9 to 1.3% of all English word positions at the end) and drifts down over the last six checkpoints; on non-English documents it is 5 to 7%. The sizes at the end of stage 1 (OLMo 2 1B, 7B, 13B, 32B) and the later pretraining stages from E21 are tables in `results/e24_pretrain/SUMMARY.md`.

**Cut from the figure.** Two OLMo 2 13B revisions (steps 4,000 and 35,000: 33.6B and 293.6B tokens) are not drawn: their published weights have a loss of 9.92 and 9.06 nats on these documents, between neighbours at 3.2 / 2.6 and 2.4 / 2.3. They are in the Values table and in every pre-registered test. The fourth pre-registered summary (accuracy over all word positions) is not a panel because it tells the same story as (c); it is the "all words" column below. OLMo 2 7B's first checkpoint has no value in (c): it knows one word of 3,000.

**Values.** Value [95% bootstrap interval over documents].

| run | revision | tokens seen (billions) | loss (nats) | (a) starts per 1,000 | (b) log-odds (nats) | (c) accuracy, word known (%) | not drawn: accuracy, all words (%) | words known of 3,000 |
|---|---|---|---|---|---|---|---|---|
| OLMo 2 7B | stage1-step150-tokens1B | 0.6 | 10.11 | 54.00 [50.69, 57.31] | -6.16 [-6.36, -5.95] | n/a | 0.0 [0.0, 0.0] | 1 |
| OLMo 2 7B | stage1-step600-tokens3B | 2.5 | 5.74 | 41.12 [38.66, 43.76] | -5.52 [-5.63, -5.41] | 0.0 [0.0, 0.0] | 0.5 [0.2, 0.7] | 89 |
| OLMo 2 7B | stage1-step1000-tokens5B | 4.2 | 4.65 | 23.41 [21.70, 25.17] | -7.27 [-7.40, -7.13] | 0.0 [0.0, 0.0] | 0.3 [0.1, 0.6] | 327 |
| OLMo 2 7B | stage1-step3000-tokens13B | 12.6 | 3.40 | 7.43 [6.82, 8.05] | -9.84 [-9.93, -9.75] | 1.3 [0.5, 2.1] | 1.3 [0.9, 1.7] | 713 |
| OLMo 2 7B | stage1-step7000-tokens30B | 29.4 | 2.97 | 5.66 [5.15, 6.17] | -10.38 [-10.46, -10.30] | 1.6 [0.8, 2.5] | 1.6 [1.2, 2.0] | 863 |
| OLMo 2 7B | stage1-step19000-tokens80B | 79.7 | 2.66 | 4.66 [4.21, 5.10] | -10.87 [-10.96, -10.79] | 4.2 [3.1, 5.4] | 2.8 [2.2, 3.4] | 996 |
| OLMo 2 7B | stage1-step51000-tokens214B | 213.9 | 2.48 | 3.99 [3.59, 4.38] | -11.26 [-11.33, -11.19] | 4.5 [3.3, 5.8] | 3.3 [2.6, 4.1] | 1123 |
| OLMo 2 7B | stage1-step133000-tokens558B | 557.8 | 2.35 | 3.87 [3.50, 4.26] | -11.41 [-11.48, -11.34] | 6.1 [4.6, 7.6] | 3.8 [3.1, 4.6] | 1140 |
| OLMo 2 7B | stage1-step352000-tokens1477B | 1476.4 | 2.28 | 3.74 [3.37, 4.10] | -11.37 [-11.44, -11.30] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.5] | 1218 |
| OLMo 2 7B | stage1-step928646-tokens3896B | 3895.0 | 2.12 | 2.92 [2.62, 3.22] | -11.96 [-12.03, -11.89] | 6.2 [4.8, 7.6] | 4.0 [3.2, 4.8] | 1264 |
| OLMo 2 13B | stage1-step1000-tokens9B | 8.4 | 3.82 | 10.50 [9.75, 11.28] | -9.25 [-9.36, -9.16] | 0.7 [0.0, 1.4] | 1.1 [0.7, 1.5] | 591 |
| OLMo 2 13B | stage1-step2000-tokens17B | 16.8 | 3.16 | 6.60 [6.03, 7.17] | -9.89 [-9.98, -9.80] | 1.5 [0.7, 2.4] | 1.8 [1.3, 2.2] | 789 |
| OLMo 2 13B | stage1-step4000-tokens34B (not drawn) | 33.6 | 9.92 | 22.29 [20.49, 24.06] | -10.51 [-10.60, -10.43] | 1.5 [0.0, 3.6] | 0.6 [0.3, 1.0] | 275 |
| OLMo 2 13B | stage1-step8000-tokens68B | 67.1 | 2.62 | 4.14 [3.71, 4.53] | -10.99 [-11.07, -10.92] | 5.2 [4.1, 6.6] | 3.2 [2.6, 3.9] | 1068 |
| OLMo 2 13B | stage1-step17000-tokens143B | 142.6 | 2.44 | 3.94 [3.58, 4.31] | -11.14 [-11.22, -11.06] | 5.5 [4.2, 6.9] | 3.9 [3.2, 4.6] | 1130 |
| OLMo 2 13B | stage1-step35000-tokens294B (not drawn) | 293.6 | 9.06 | 26.77 [24.96, 28.61] | -9.05 [-9.13, -8.96] | 2.4 [1.0, 4.0] | 1.6 [1.1, 2.1] | 413 |
| OLMo 2 13B | stage1-step71000-tokens596B | 595.6 | 2.26 | 3.58 [3.23, 3.93] | -11.43 [-11.50, -11.36] | 5.8 [4.4, 7.2] | 4.0 [3.2, 4.9] | 1221 |
| OLMo 2 13B | stage1-step144000-tokens1208B | 1208.0 | 2.21 | 3.46 [3.12, 3.79] | -11.45 [-11.52, -11.38] | 5.8 [4.6, 7.2] | 4.1 [3.4, 4.9] | 1248 |
| OLMo 2 13B | stage1-step293000-tokens2458B | 2457.9 | 2.12 | 3.02 [2.71, 3.32] | -11.68 [-11.75, -11.61] | 4.5 [3.3, 5.6] | 3.0 [2.4, 3.7] | 1269 |
| OLMo 2 13B | stage1-step596057-tokens5001B | 5000.1 | 2.00 | 2.20 [1.95, 2.45] | -12.33 [-12.40, -12.27] | 4.8 [3.5, 6.1] | 3.0 [2.3, 3.7] | 1325 |
| Olmo 3 7B | stage1-step1000 | 4.2 | 4.62 | 21.57 [19.94, 23.28] | -7.83 [-7.94, -7.72] | 0.3 [0.0, 1.1] | 0.6 [0.3, 0.9] | 314 |
| Olmo 3 7B | stage1-step2000 | 8.4 | 3.62 | 9.11 [8.40, 9.86] | -9.47 [-9.56, -9.37] | 0.6 [0.2, 1.3] | 1.0 [0.7, 1.4] | 616 |
| Olmo 3 7B | stage1-step5000 | 21.0 | 2.96 | 5.02 [4.55, 5.50] | -10.73 [-10.81, -10.66] | 2.0 [1.0, 3.1] | 1.8 [1.4, 2.3] | 853 |
| Olmo 3 7B | stage1-step11000 | 46.1 | 2.67 | 4.07 [3.66, 4.49] | -11.16 [-11.24, -11.09] | 2.7 [1.8, 3.8] | 2.6 [2.0, 3.3] | 992 |
| Olmo 3 7B | stage1-step25000 | 104.9 | 2.48 | 3.91 [3.55, 4.30] | -11.28 [-11.36, -11.21] | 4.0 [2.9, 5.2] | 3.0 [2.4, 3.7] | 1085 |
| Olmo 3 7B | stage1-step56000 | 234.9 | 2.34 | 3.54 [3.18, 3.90] | -11.49 [-11.57, -11.42] | 4.7 [3.5, 6.0] | 3.4 [2.7, 4.2] | 1163 |
| Olmo 3 7B | stage1-step126000 | 528.5 | 2.25 | 3.38 [3.06, 3.70] | -11.68 [-11.75, -11.61] | 5.3 [4.0, 6.6] | 3.8 [3.1, 4.5] | 1216 |
| Olmo 3 7B | stage1-step282000 | 1182.8 | 2.18 | 3.26 [2.94, 3.59] | -11.68 [-11.76, -11.62] | 5.7 [4.4, 7.0] | 3.8 [3.1, 4.6] | 1220 |
| Olmo 3 7B | stage1-step631000 | 2646.6 | 2.10 | 2.82 [2.54, 3.13] | -11.93 [-12.00, -11.86] | 4.8 [3.5, 6.1] | 3.6 [2.9, 4.4] | 1274 |
| Olmo 3 7B | stage1-step1413814 | 5930.0 | 2.00 | 2.26 [2.02, 2.52] | -12.45 [-12.51, -12.38] | 4.9 [3.8, 6.1] | 3.3 [2.6, 4.1] | 1335 |
