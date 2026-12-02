# Blog figures, group F: non-canonical tokenization through RL in OLMo checkpoints

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figF_rl_progress` (the figure of the write-up until E25 replaced it; kept for reference). Script: `experiments/e21_figure.py` (this file is written by it). Values: `results/e21_olmo_stages/stats_main.json` (`chains["<chain>"].rl_run.chat_hz.pct`, `chains["<chain>"].rl_run.common.pct`, `score["<checkpoint>|<chain>"].common_all.h_lite`). Checkpoints: `results/e21_olmo_stages/checkpoints.md`.

---

## figF_rl_progress

Title: Non-canonical tokenization through RL

Legend: 7B Think; 7B Instruct; 32B Think; 13B (OLMo 2); 7B RL-Zero (one colour each, lines with circles; all are Olmo 3 models except the 13B line; shaded band = 95% bootstrap interval). The thin black horizontal line in (a) and (b) is zero change.

**Caption.** Five RL runs of public OLMo checkpoints (colours; all Olmo 3 except the 13B line, whose three RL rounds are joined end to end). A token sequence is non-canonical when the tokenizer would cut the same text differently. **(a)** and **(b)**: x is progress through the RL run (0 = the checkpoint RL started from, the DPO model, or the base model for RL-Zero; 100 = the last released model), y is the change relative to that starting checkpoint. **(a)** Emitted: how often each checkpoint samples a first non-canonical token when it answers the same 608 chat prompts at temperature 1. **(b)** Scored on fixed text: every checkpoint scores the same 247 held-out documents, and the number is how often it would start the next piece of that exact text with a non-canonical token, so differences in what the models choose to write cannot enter. **(c)** The quantity of (b) in absolute terms at the end of each training stage (pretraining, mid-training, long-context stage, SFT, DPO, last RL release). Bands are 95% bootstrap intervals over prompts or documents. RL lowers what the models emit or leaves it unchanged; scored on fixed text it raises the rate by 2% to 14%, steadily; SFT in Olmo 3 and DPO in OLMo 2 moved the same quantity far more.

Numbers behind the caption, last RL release against the checkpoint RL started from [95% interval]. (a) Emitted, chat prompts: 7B Think -49% [-57, -41], 7B Instruct -14% [-35, +16], 32B Think -18% [-34, +1], 13B +10% [-35, +96] (0.21 -> 0.23 per 1,000: it emits so few that its interval is wide), 7B RL-Zero -60% [-70, -45]. (b) Scored on fixed text: +7.8% [+6.3, +9.4], +13.8% [+11.7, +16.1], +12.7% [+8.7, +17.0], +2.4% [+1.6, +3.3], +1.9% [+0.9, +2.8]. (c) 7B Think: 1.94, 1.71, 1.86, 3.96, 3.73, 4.02; the jump at SFT is +2.1 per 1,000 (32B: +0.6; 13B has its step at DPO, +0.2).

What the figure does not carry. The rise in (b) is measured on raw documents. On chat-format text (each stage end's own rollouts scored by the checkpoints before and after RL) it is there for 32B and 7B Instruct (ratios 1.02 to 1.12) and not for 13B (0.94 to 1.05) or 7B Think (0.95 to 0.99 on post-trained text); see the cross matrices in `results/e21_olmo_stages/SUMMARY.md`. Emission in (a) falls mainly because the models' own text becomes more predictable through RL (entropy of 7B Think's raw continuations 2.73 -> 1.96 nats), not because they segment a given text more canonically. The 32B line in (b) jumps between steps 1,000 and 1,500 of 2,300, where the released run was extended (Olmo 3.1). Panel (c) levels carry the spread over documents; the paired stage-to-stage changes are much tighter (7B Think SFT -> DPO -0.20 [-0.24, -0.16], DPO -> RL +0.31 [+0.26, +0.37] per 1,000 on 494 documents).

**Cut from the old figure.** The first draft had training stage on the x axis of all three panels with the in-run RL checkpoints squeezed between DPO and RL, absolute rates on y, a raw-continuation panel, and three chains. Cut from it: the raw-continuation emission panel (now the last two columns of the Values table), the in-run points on the stage axis, Olmo 3 7B's in-run SFT checkpoints (1.86, 2.06, 2.85, 3.90, 4.13, 3.96 per 1,000 from the base model to the SFT release), the three OLMo 2 13B checkpoints past a round's release (step 780; flat at 1.69 to 1.71), RL-Zero in panel (c) (it has no SFT or DPO stage; values in the table), tokens per 1,000 (a repetition loop inflates it), temperature 0.7, greedy and entropy-matched sampling, and the cross matrices. A wide variant drawn by another agent on the first draft's axis is `figF_training_stages_wide` (`experiments/e21_figure_wide.py`).

**Values.** Value [95% interval]. Panels (a) and (b): change relative to the checkpoint RL started from, in percent, paired bootstrap over the 608 chat prompts (a) or the 247 documents (b) that every checkpoint of the run has; "level" is the quantity itself at that checkpoint. RL progress is the share of the run's optimiser steps (13B: the three rounds end to end along the released path, 480 + 180 + 360 steps).

| RL run | checkpoint | RL steps | RL progress (%) | (a) emitted, chat prompts: change (%) | level (first non-canonical token per 1,000) | (b) scored on fixed text: change (%) | level (non-canonical starts per 1,000) | not drawn: emitted, raw continuation: change (%) | level |
|---|---|---|---|---|---|---|---|---|---|
| 7B Think | Olmo-3-7B-Think-DPO@main | 0 | 0 | +0.0 [+0.0, +0.0] | 0.77 | +0.0 [+0.0, +0.0] | 3.73 | +0.0 [+0.0, +0.0] | 2.35 |
| 7B Think | Olmo-3-7B-Think@step_0100 | 100 | 7 | -26.3 [-36.5, -14.4] | 0.57 | +0.8 [+0.5, +1.1] | 3.76 | +26.5 [-1.6, +63.1] | 2.97 |
| 7B Think | Olmo-3-7B-Think@step_0200 | 200 | 14 | -29.8 [-39.4, -18.9] | 0.54 | +2.4 [+2.0, +2.9] | 3.82 | +18.8 [-6.8, +52.2] | 2.79 |
| 7B Think | Olmo-3-7B-Think@step_0400 | 400 | 29 | -28.0 [-38.0, -16.1] | 0.56 | +3.6 [+3.0, +4.3] | 3.86 | +17.7 [-10.3, +53.8] | 2.77 |
| 7B Think | Olmo-3-7B-Think@step_0600 | 600 | 43 | -35.7 [-44.5, -25.8] | 0.50 | +4.4 [+3.5, +5.2] | 3.89 | +9.5 [-14.5, +40.3] | 2.57 |
| 7B Think | Olmo-3-7B-Think@step_0800 | 800 | 57 | -47.6 [-55.0, -38.5] | 0.40 | +6.2 [+5.1, +7.3] | 3.96 | -2.0 [-24.1, +26.2] | 2.30 |
| 7B Think | Olmo-3-7B-Think@step_1000 | 1000 | 71 | -48.3 [-55.8, -39.5] | 0.40 | +7.7 [+6.4, +9.1] | 4.02 | -2.1 [-23.5, +25.7] | 2.30 |
| 7B Think | Olmo-3-7B-Think@step_1200 | 1200 | 86 | -44.3 [-52.2, -34.9] | 0.43 | +8.6 [+7.2, +10.1] | 4.05 | -9.6 [-30.7, +19.4] | 2.12 |
| 7B Think | Olmo-3-7B-Think@step_1375 | 1375 | 98 | -52.3 [-59.5, -44.2] | 0.37 | +7.6 [+6.2, +9.0] | 4.01 | -15.6 [-36.0, +10.0] | 1.98 |
| 7B Think | Olmo-3-7B-Think@main | 1400 | 100 | -49.4 [-56.6, -41.3] | 0.39 | +7.8 [+6.3, +9.4] | 4.02 | -21.7 [-38.8, +0.8] | 1.84 |
| 7B Instruct | Olmo-3-7B-Instruct-DPO@main | 0 | 0 | +0.0 [+0.0, +0.0] | 0.87 | +0.0 [+0.0, +0.0] | 3.97 | +0.0 [+0.0, +0.0] | 3.43 |
| 7B Instruct | Olmo-3-7B-Instruct@step_100 | 100 | 22 | -19.4 [-40.1, +8.2] | 0.70 | +3.3 [+2.5, +4.1] | 4.10 | -16.1 [-33.3, +4.3] | 2.87 |
| 7B Instruct | Olmo-3-7B-Instruct@step_200 | 200 | 44 | -27.4 [-46.4, -2.0] | 0.63 | +8.0 [+6.6, +9.5] | 4.28 | -28.2 [-43.0, -7.5] | 2.46 |
| 7B Instruct | Olmo-3-7B-Instruct@step_300 | 300 | 67 | -17.3 [-38.0, +10.0] | 0.72 | +10.1 [+8.3, +12.0] | 4.37 | -31.1 [-47.1, -11.6] | 2.36 |
| 7B Instruct | Olmo-3-7B-Instruct@step_400 | 400 | 89 | -12.4 [-32.7, +15.7] | 0.76 | +9.3 [+7.4, +11.3] | 4.34 | -31.5 [-47.7, -9.9] | 2.35 |
| 7B Instruct | Olmo-3-7B-Instruct@main | 450 | 100 | -13.5 [-34.8, +16.2] | 0.75 | +13.8 [+11.7, +16.1] | 4.51 | -31.2 [-46.0, -10.5] | 2.36 |
| 32B Think | Olmo-3-32B-Think-DPO@main | 0 | 0 | +0.0 [+0.0, +0.0] | 0.16 | +0.0 [+0.0, +0.0] | 1.80 | +0.0 [+0.0, +0.0] | 0.90 |
| 32B Think | Olmo-3.1-32B-Think@step_0250 | 250 | 11 | -5.2 [-23.6, +17.9] | 0.15 | +0.2 [-0.3, +0.7] | 1.81 | -1.6 [-32.5, +45.9] | 0.89 |
| 32B Think | Olmo-3.1-32B-Think@step_0500 | 500 | 22 | -8.0 [-26.3, +15.1] | 0.15 | +0.6 [-0.1, +1.4] | 1.82 | -8.6 [-37.2, +34.0] | 0.83 |
| 32B Think | Olmo-3-32B-Think@main | 750 | 33 | -3.9 [-23.5, +20.9] | 0.15 | +2.2 [+1.3, +3.0] | 1.84 | -4.9 [-33.3, +37.9] | 0.86 |
| 32B Think | Olmo-3.1-32B-Think@step_1000 | 1000 | 43 | -8.6 [-27.3, +13.8] | 0.15 | +1.8 [+0.7, +2.9] | 1.84 | +0.8 [-30.9, +53.2] | 0.91 |
| 32B Think | Olmo-3.1-32B-Think@step_1500 | 1500 | 65 | -11.6 [-29.5, +9.8] | 0.14 | +12.7 [+8.7, +16.9] | 2.03 | -26.3 [-52.2, +11.4] | 0.67 |
| 32B Think | Olmo-3.1-32B-Think@step_2000 | 2000 | 87 | -22.3 [-39.8, -1.4] | 0.12 | +12.6 [+8.7, +16.9] | 2.03 | -18.0 [-46.3, +23.7] | 0.74 |
| 32B Think | Olmo-3.1-32B-Think@main | 2300 | 100 | -18.3 [-34.4, +0.7] | 0.13 | +12.7 [+8.7, +17.0] | 2.03 | +9.8 [-23.5, +59.9] | 0.99 |
| 13B (OLMo 2) | OLMo-2-1124-13B-DPO@main | 0 | 0 | +0.0 [+0.0, +0.0] | 0.21 | +0.0 [+0.0, +0.0] | 1.67 | +0.0 [+0.0, +0.0] | 0.56 |
| 13B (OLMo 2) | OLMo-2-1124-13B-Instruct-RLVR1@step_240 | 240 | 24 | +6.9 [-41.5, +108.4] | 0.23 | +1.0 [+0.4, +1.7] | 1.69 | -0.9 [-37.1, +50.7] | 0.56 |
| 13B (OLMo 2) | OLMo-2-1124-13B-Instruct-RLVR1@main | 480 | 47 | +13.5 [-35.9, +101.6] | 0.24 | +1.5 [+0.8, +2.2] | 1.69 | -0.7 [-35.7, +50.3] | 0.56 |
| 13B (OLMo 2) | OLMo-2-1124-13B-Instruct-RLVR2@step_60 | 540 | 53 | +6.0 [-40.7, +91.9] | 0.22 | +1.8 [+1.1, +2.7] | 1.70 | -23.9 [-52.6, +19.5] | 0.43 |
| 13B (OLMo 2) | OLMo-2-1124-13B-Instruct-RLVR2@main | 660 | 65 | +10.5 [-38.5, +101.8] | 0.23 | +2.1 [+1.3, +2.9] | 1.70 | -20.3 [-48.5, +24.5] | 0.45 |
| 13B (OLMo 2) | OLMo-2-1124-13B-Instruct@step_180 | 840 | 82 | +6.9 [-43.1, +104.1] | 0.23 | +2.6 [+1.8, +3.5] | 1.71 | +3.0 [-34.6, +63.3] | 0.58 |
| 13B (OLMo 2) | OLMo-2-1124-13B-Instruct@main | 1020 | 100 | +10.2 [-35.4, +96.4] | 0.23 | +2.4 [+1.6, +3.3] | 1.71 | -4.7 [-39.9, +47.9] | 0.54 |
| 7B RL-Zero | Olmo-3-1025-7B@main | 0 | 0 | +0.0 [+0.0, +0.0] | 0.41 | +0.0 [+0.0, +0.0] | 1.86 | +0.0 [+0.0, +0.0] | 1.24 |
| 7B RL-Zero | Olmo-3.1-7B-RL-Zero-Math@step_0200 | 200 | 7 | -16.4 [-36.7, +12.4] | 0.34 | +0.1 [-0.3, +0.4] | 1.87 | +30.8 [-4.3, +77.4] | 1.62 |
| 7B RL-Zero | Olmo-3.1-7B-RL-Zero-Math@step_0400 | 400 | 14 | -37.4 [-53.4, -13.7] | 0.25 | +0.1 [-0.5, +0.9] | 1.87 | +34.4 [+0.4, +78.5] | 1.67 |
| 7B RL-Zero | Olmo-3.1-7B-RL-Zero-Math@step_0800 | 800 | 29 | -34.5 [-50.1, -12.3] | 0.27 | -0.3 [-0.9, +0.3] | 1.86 | +25.8 [-8.8, +70.0] | 1.56 |
| 7B RL-Zero | Olmo-3.1-7B-RL-Zero-Math@step_1200 | 1200 | 43 | -40.2 [-54.2, -20.7] | 0.24 | +1.0 [+0.3, +1.8] | 1.88 | +24.2 [-8.9, +70.9] | 1.54 |
| 7B RL-Zero | Olmo-3.1-7B-RL-Zero-Math@step_1600 | 1600 | 57 | -43.6 [-57.0, -23.1] | 0.23 | +0.9 [+0.2, +1.8] | 1.88 | +17.2 [-13.4, +59.3] | 1.46 |
| 7B RL-Zero | Olmo-3.1-7B-RL-Zero-Math@step_2000 | 2000 | 71 | -43.1 [-57.2, -23.9] | 0.23 | +1.3 [+0.6, +2.1] | 1.89 | +23.2 [-9.8, +70.4] | 1.53 |
| 7B RL-Zero | Olmo-3.1-7B-RL-Zero-Math@step_2400 | 2400 | 86 | -48.4 [-61.7, -29.6] | 0.21 | +1.9 [+1.0, +2.8] | 1.90 | +10.2 [-19.1, +50.6] | 1.37 |
| 7B RL-Zero | Olmo-3.1-7B-RL-Zero-Math@main | 2800 | 100 | -59.8 [-70.4, -44.6] | 0.16 | +1.9 [+0.9, +2.8] | 1.90 | -1.9 [-27.5, +30.6] | 1.22 |

Panel (c): non-canonical starts per 1,000 tokens on the same 247 documents, bootstrap over documents.

| chain | end of pretraining (Pre) | end of mid-training (Mid) | end of long-context stage (Long) | SFT | DPO | RL (last release) | drawn |
|---|---|---|---|---|---|---|---|
| 7B Think | 1.94 [1.69, 2.22] | 1.71 [1.46, 1.98] | 1.86 [1.60, 2.15] | 3.96 [3.43, 4.48] | 3.73 [3.25, 4.24] | 4.02 [3.46, 4.59] | yes |
| 7B Instruct |  |  |  | 3.86 [3.28, 4.41] | 3.97 [3.36, 4.57] | 4.51 [3.87, 5.20] | yes |
| 32B Think |  |  | 1.15 [0.93, 1.39] | 1.78 [1.46, 2.08] | 1.80 [1.50, 2.13] | 2.03 [1.70, 2.38] | yes |
| 13B (OLMo 2) | 1.81 [1.53, 2.09] | 1.45 [1.22, 1.72] |  | 1.43 [1.18, 1.69] | 1.67 [1.39, 1.98] | 1.71 [1.42, 2.04] | yes |
| 7B RL-Zero |  |  |  |  |  | 1.90 [1.63, 2.18] | no |
