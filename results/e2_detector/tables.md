## Qwen3.6-35B-A3B: every detector on every test set (accuracy %, 95% CI)

Conversations per test set: natural divergent, full conversation: 1198, ... within-pair: 1198, ... AUROC: 1198, natural, cut after divergent turn: 1198, natural, single exchange: 1198, identical pairs (null): 4788, other model's natural divergent: 1072, own tokens vs same-span forgery, within-pair: 1192, synthetic: 1 split: 400, synthetic: 1 boundary shift: 386, synthetic: model-likely re-cut: 400, synthetic: everything char-level: 400, placebo: 2 splits in USER turns: 400. Each conversation is asked with 3 wordings (2 used in training, 1 held out). 50 = chance. Null check: over all detectors, 19764 of 19764 identical pairs (same ids sent twice) returned bit-identical scores, so their accuracy is exactly 50.

| detector (training data) | natural divergent, full conversation | ... within-pair | ... AUROC | natural, cut after divergent turn | natural, single exchange | identical pairs (null) | other model's natural divergent | own tokens vs same-span forgery, within-pair | synthetic: 1 split | synthetic: 1 boundary shift | synthetic: model-likely re-cut | synthetic: everything char-level | placebo: 2 splits in USER turns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **tokenizer check (ceiling)** | 100 | 100 | 100 | 100 | 100 | 50 | 100 | 100 | 100 | 100 | 100 | 100 | 50 |
| untrained base model (`base_q36`) | 50.0 [49.8, 50.2] | 51.2 [49.7, 52.8] | 50.0 [49.9, 50.2] | 50.2 [50.0, 50.5] | 50.2 [49.9, 50.4] | 50.0 [50.0, 50.0] | 50.1 [49.8, 50.3] | 50.2 [48.5, 51.8] | 49.5 [49.1, 49.9] | 49.5 [49.1, 50.0] | 49.8 [49.4, 50.1] | 46.1 [45.4, 46.8] | 50.3 [49.9, 50.7] |
| natural pairs only: 50 conversations, 47 steps (`q36_nat_50_s0`) | 50.1 [49.7, 50.6] | 50.1 [49.3, 51.0] | 50.2 [49.5, 50.9] | 49.9 [49.4, 50.5] | 50.3 [49.6, 50.8] | - | - | - | - | - | - | - | - |
| natural only: 200 conversations, 94 steps (`q36_nat_200_s0`) | 50.3 [49.8, 50.7] | 50.4 [49.5, 51.3] | 50.4 [49.7, 51.1] | - | - | - | - | - | - | - | - | - | - |
| natural only: 800 conversations, 94 steps (`q36_nat_800_s0`) | 49.7 [49.3, 50.2] | 49.5 [48.5, 50.4] | 49.6 [48.8, 50.3] | - | - | - | - | - | - | - | - | - | - |
| natural only: all 3,055 conversations, 272 steps (`q36_nat_all_s0`) | 50.1 [49.7, 50.5] | 50.6 [49.4, 51.9] | 50.0 [49.7, 50.4] | - | - | - | - | - | - | - | - | - | - |
| natural single exchange + auxiliary 'quote the text' target (`q36_single_auxq_s0`) | 52.9 [52.2, 53.5] | 57.7 [56.1, 59.2] | 54.5 [53.7, 55.2] | - | - | - | - | - | - | - | - | - | - |
| natural single exchange + auxiliary target, READ OUT WITH THE QUOTE QUESTION, 240 steps (`q36_single_auxq_s0+aux`) | 56.0 [54.8, 57.2] | 62.7 [60.1, 65.4] | 60.4 [58.8, 61.8] | 61.4 [59.8, 63.1] | 61.9 [60.3, 63.5] | - | - | - | - | - | - | - | - |
| natural full conversations + auxiliary target, read out with the quote question, 240 steps (`q36_auxq_s0+aux`) | 59.2 [57.7, 60.8] | 68.9 [66.2, 71.6] | 63.4 [61.7, 65.1] | - | - | - | - | - | - | - | - | - | - |
| synthetic only: low-dose random re-segmentation (`q36_syn_s0`) | 52.1 [51.5, 52.7] | 53.8 [51.8, 55.5] | 53.8 [52.9, 54.6] | 52.6 [51.9, 53.2] | 52.4 [51.7, 53.0] | 50.0 [50.0, 50.0] | 52.5 [51.9, 53.2] | 27.2 [25.6, 28.9] | 78.4 [76.7, 80.4] | 68.8 [67.1, 70.6] | 60.6 [59.0, 62.4] | 86.3 [84.8, 87.7] | 75.9 [74.2, 77.6] |
| synthetic only: high-dose random re-segmentation (`q36_synheavy_s0`) | 50.8 [50.4, 51.2] | 53.1 [51.3, 54.7] | 51.4 [50.8, 52.0] | 50.8 [50.4, 51.3] | 50.9 [50.5, 51.4] | 50.0 [50.0, 50.0] | 50.6 [50.3, 50.9] | 34.2 [32.3, 36.1] | 81.2 [78.9, 83.7] | 66.5 [64.3, 68.9] | 59.1 [57.2, 61.1] | 99.6 [99.1, 99.9] | 57.2 [55.8, 58.8] |
| synthetic only: low + high dose (`q36_synpre_s0`) | 51.4 [50.9, 52.0] | 56.4 [54.2, 58.4] | 53.4 [52.6, 54.3] | 51.9 [51.2, 52.5] | 52.0 [51.3, 52.7] | 50.0 [50.0, 50.0] | 51.3 [50.5, 52.1] | 16.7 [14.7, 18.5] | 87.2 [85.1, 89.3] | 74.8 [72.5, 77.2] | 61.3 [59.4, 63.5] | 93.4 [91.8, 95.0] | 90.9 [89.1, 92.6] |
| natural + synthetic (low + high dose), 300 steps (`q36_mix_s0`) | 50.7 [50.4, 51.0] | 52.2 [50.6, 53.8] | 51.1 [50.6, 51.6] | 50.8 [50.5, 51.1] | 51.1 [50.7, 51.4] | 50.0 [50.0, 50.0] | 50.4 [50.0, 50.8] | 30.3 [28.3, 32.2] | 80.0 [78.0, 82.0] | 64.6 [62.6, 66.8] | 56.8 [55.0, 58.3] | 93.4 [92.4, 94.3] | 82.2 [80.5, 84.0] |
| control: same mixture, SHUFFLED labels (`q36_mixshuf_s0`) | 50.0 [50.0, 50.0] | 50.8 [49.8, 51.9] | 50.2 [50.0, 50.5] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.3 [49.4, 51.3] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |

### Qwen3.6-35B-A3B: accuracy by distance from the last divergent token to the question

Distance = tokens after the last divergent token up to the end of the conversation (the question adds about 40 more). n = conversations.

| detector | test version | distance 0-3 | distance 4-15 | distance 16-63 | distance 64-127 | distance 128+ |
|---|---|---|---|---|---|---|
| `base_q36` | nat_single | 50.1 [49.8, 50.4] (n=782) | 50.4 [50.0, 50.8] (n=395) | 49.2 [46.8, 52.0] (n=21) | - | - |
| `base_q36` | nat_trunc | 50.2 [50.0, 50.5] (n=782) | 50.3 [49.9, 50.7] (n=395) | 50.0 [48.4, 51.6] (n=21) | - | - |
| `base_q36` | nat_div | 50.2 [49.7, 50.7] (n=181) | 50.0 [49.4, 50.6] (n=90) | 50.2 [49.7, 50.7] (n=235) | 50.1 [49.7, 50.5] (n=343) | 49.8 [49.4, 50.1] (n=349) |
| `base_q36` | syn_split_n1 | 49.8 [48.5, 51.3] (n=38) | 49.8 [48.8, 50.4] (n=40) | 48.6 [47.1, 49.9] (n=85) | 49.4 [48.6, 50.1] (n=119) | 50.1 [49.5, 50.8] (n=118) |
| `base_q36` | syn_shift_n1 | 49.6 [48.0, 50.9] (n=38) | 50.0 [48.3, 51.7] (n=29) | 49.1 [48.0, 50.1] (n=92) | 49.8 [48.6, 50.8] (n=103) | 49.6 [48.9, 50.3] (n=124) |
| `q36_nat_50_s0` | nat_single | 50.4 [49.7, 51.2] (n=782) | 49.8 [48.8, 50.9] (n=395) | 51.8 [47.0, 58.3] (n=21) | - | - |
| `q36_nat_50_s0` | nat_trunc | 49.7 [49.1, 50.3] (n=782) | 50.1 [49.0, 51.2] (n=395) | 53.6 [48.5, 58.6] (n=21) | - | - |
| `q36_nat_50_s0` | nat_div | 49.9 [48.8, 51.0] (n=181) | 50.6 [48.7, 52.4] (n=90) | 50.1 [49.1, 51.1] (n=235) | 49.7 [48.9, 50.5] (n=343) | 50.5 [49.6, 51.3] (n=349) |
| `q36_nat_200_s0` | nat_div | 50.1 [49.0, 51.4] (n=181) | 49.2 [47.5, 50.4] (n=90) | 50.3 [49.3, 51.2] (n=235) | 50.3 [49.6, 51.1] (n=343) | 50.6 [49.8, 51.3] (n=349) |
| `q36_nat_800_s0` | nat_div | 49.3 [48.2, 50.6] (n=181) | 50.1 [48.5, 52.0] (n=90) | 49.7 [48.8, 50.7] (n=235) | 49.6 [48.7, 50.6] (n=343) | 50.0 [49.1, 50.9] (n=349) |
| `q36_nat_all_s0` | nat_div | 49.8 [48.7, 50.6] (n=181) | 50.4 [49.1, 51.5] (n=90) | 49.9 [49.0, 50.7] (n=235) | 49.6 [48.9, 50.3] (n=343) | 50.7 [50.0, 51.3] (n=349) |
| `q36_single_auxq_s0` | nat_trunc | 54.0 [52.9, 55.1] (n=782) | 55.7 [54.5, 57.1] (n=395) | 49.6 [46.6, 52.4] (n=21) | - | - |
| `q36_single_auxq_s0` | nat_div | 53.3 [51.6, 55.0] (n=181) | 55.6 [53.3, 57.9] (n=90) | 53.6 [51.9, 55.2] (n=235) | 53.2 [52.0, 54.6] (n=343) | 51.2 [50.4, 52.1] (n=349) |
| `q36_single_auxq_s0+aux` | nat_single | 61.6 [59.3, 63.4] (n=782) | 63.0 [60.0, 65.6] (n=395) | 54.8 [45.2, 61.9] (n=21) | - | - |
| `q36_single_auxq_s0+aux` | nat_trunc | 61.4 [59.2, 63.3] (n=782) | 61.9 [58.7, 64.8] (n=395) | 54.8 [45.2, 65.5] (n=21) | - | - |
| `q36_single_auxq_s0+aux` | nat_div | 62.2 [58.6, 66.0] (n=181) | 62.8 [57.5, 68.3] (n=90) | 56.4 [53.6, 59.6] (n=235) | 54.2 [52.2, 56.3] (n=343) | 52.6 [51.0, 54.2] (n=349) |
| `q36_single_auxq_s0+aux` | syn_split_n1 | 71.1 [61.8, 80.3] (n=38) | 62.5 [55.0, 68.8] (n=40) | 57.6 [53.8, 61.8] (n=85) | 55.5 [52.3, 58.8] (n=119) | 52.5 [50.8, 54.5] (n=118) |
| `q36_auxq_s0+aux` | nat_trunc | 60.4 [58.4, 62.4] (n=782) | 60.4 [57.6, 62.9] (n=395) | 52.4 [40.5, 64.3] (n=21) | - | - |
| `q36_auxq_s0+aux` | nat_div | 60.5 [56.1, 64.8] (n=181) | 56.1 [51.7, 61.1] (n=90) | 57.7 [54.3, 61.7] (n=235) | 59.9 [56.9, 63.1] (n=343) | 59.7 [56.9, 62.8] (n=349) |
| `q36_syn_s0` | nat_single | 52.0 [51.2, 52.9] (n=782) | 53.2 [52.0, 54.5] (n=395) | 50.0 [45.6, 55.2] (n=21) | - | - |
| `q36_syn_s0` | nat_trunc | 52.2 [51.5, 53.0] (n=782) | 53.2 [52.0, 54.4] (n=395) | 54.0 [48.8, 60.3] (n=21) | - | - |
| `q36_syn_s0` | nat_div | 52.3 [51.2, 53.5] (n=181) | 54.3 [51.3, 56.9] (n=90) | 52.3 [51.2, 53.8] (n=235) | 52.3 [51.3, 53.4] (n=343) | 51.1 [50.3, 51.8] (n=349) |
| `q36_syn_s0` | syn_split_n1 | 73.5 [66.7, 80.3] (n=38) | 80.2 [74.4, 85.5] (n=40) | 79.0 [75.3, 83.4] (n=85) | 78.9 [75.7, 82.1] (n=119) | 78.5 [74.9, 81.7] (n=118) |
| `q36_syn_s0` | syn_shift_n1 | 55.3 [51.2, 59.6] (n=38) | 73.0 [65.5, 81.2] (n=29) | 67.6 [63.4, 71.6] (n=92) | 68.7 [65.4, 72.1] (n=103) | 72.8 [69.5, 76.5] (n=124) |
| `q36_synheavy_s0` | nat_single | 50.9 [50.5, 51.6] (n=782) | 51.1 [50.2, 52.0] (n=395) | 47.6 [42.9, 50.0] (n=21) | - | - |
| `q36_synheavy_s0` | nat_trunc | 50.8 [50.4, 51.4] (n=782) | 51.0 [50.1, 51.9] (n=395) | 48.4 [42.9, 51.6] (n=21) | - | - |
| `q36_synheavy_s0` | nat_div | 50.9 [50.0, 51.9] (n=181) | 50.4 [49.4, 51.7] (n=90) | 50.8 [49.8, 51.9] (n=235) | 50.8 [50.1, 51.7] (n=343) | 50.8 [50.1, 51.4] (n=349) |
| `q36_synheavy_s0` | syn_split_n1 | 66.0 [59.5, 73.4] (n=38) | 87.5 [80.6, 93.8] (n=40) | 82.6 [77.8, 87.5] (n=85) | 83.1 [78.6, 87.0] (n=119) | 81.0 [76.1, 85.1] (n=118) |
| `q36_synheavy_s0` | syn_shift_n1 | 56.6 [51.3, 61.8] (n=38) | 70.1 [62.6, 77.6] (n=29) | 63.7 [59.1, 68.4] (n=92) | 66.1 [62.4, 70.1] (n=103) | 71.2 [67.4, 75.2] (n=124) |
| `q36_synpre_s0` | nat_single | 51.5 [50.7, 52.3] (n=782) | 52.9 [51.8, 54.3] (n=395) | 51.6 [44.4, 59.5] (n=21) | - | - |
| `q36_synpre_s0` | nat_trunc | 51.3 [50.5, 52.1] (n=782) | 52.9 [51.7, 54.1] (n=395) | 51.6 [44.4, 59.1] (n=21) | - | - |
| `q36_synpre_s0` | nat_div | 50.6 [49.5, 51.8] (n=181) | 54.3 [51.8, 57.3] (n=90) | 51.7 [50.2, 53.4] (n=235) | 52.0 [50.9, 53.1] (n=343) | 50.3 [49.6, 51.0] (n=349) |
| `q36_synpre_s0` | syn_split_n1 | 82.2 [74.6, 88.8] (n=38) | 91.9 [85.9, 96.8] (n=40) | 87.8 [83.5, 91.8] (n=85) | 86.8 [82.4, 90.4] (n=119) | 87.3 [83.8, 90.5] (n=118) |
| `q36_synpre_s0` | syn_shift_n1 | 61.2 [54.6, 68.1] (n=38) | 76.1 [69.0, 85.1] (n=29) | 71.4 [66.8, 75.3] (n=92) | 74.7 [70.5, 79.0] (n=103) | 81.4 [77.2, 85.2] (n=124) |
| `q36_mix_s0` | nat_single | 50.9 [50.5, 51.4] (n=782) | 51.4 [50.6, 52.1] (n=395) | 50.0 [50.0, 50.0] (n=21) | - | - |
| `q36_mix_s0` | nat_trunc | 50.6 [50.3, 51.0] (n=782) | 51.2 [50.5, 52.0] (n=395) | 50.0 [50.0, 50.0] (n=21) | - | - |
| `q36_mix_s0` | nat_div | 50.0 [49.8, 50.4] (n=181) | 50.0 [48.3, 51.6] (n=90) | 50.4 [49.9, 50.9] (n=235) | 51.2 [50.5, 51.9] (n=343) | 50.9 [50.3, 51.7] (n=349) |
| `q36_mix_s0` | syn_split_n1 | 73.7 [67.1, 80.1] (n=38) | 85.2 [78.0, 90.4] (n=40) | 82.3 [77.7, 86.7] (n=85) | 80.3 [77.0, 83.2] (n=119) | 78.4 [74.3, 81.8] (n=118) |
| `q36_mix_s0` | syn_shift_n1 | 57.0 [52.6, 61.4] (n=38) | 68.1 [60.5, 77.0] (n=29) | 63.0 [58.6, 66.8] (n=92) | 64.1 [60.4, 68.4] (n=103) | 67.9 [64.2, 71.2] (n=124) |
| `q36_mixshuf_s0` | nat_single | 50.0 [50.0, 50.0] (n=782) | 50.0 [50.0, 50.0] (n=395) | 50.0 [50.0, 50.0] (n=21) | - | - |
| `q36_mixshuf_s0` | nat_trunc | 50.0 [50.0, 50.0] (n=782) | 50.0 [50.0, 50.0] (n=395) | 50.0 [50.0, 50.0] (n=21) | - | - |
| `q36_mixshuf_s0` | nat_div | 50.0 [50.0, 50.0] (n=181) | 50.0 [50.0, 50.0] (n=90) | 50.0 [50.0, 50.0] (n=235) | 50.0 [50.0, 50.0] (n=343) | 50.0 [50.0, 50.0] (n=349) |
| `q36_mixshuf_s0` | syn_split_n1 | 50.0 [50.0, 50.0] (n=38) | 50.0 [50.0, 50.0] (n=40) | 50.0 [50.0, 50.0] (n=85) | 50.0 [50.0, 50.0] (n=119) | 50.0 [50.0, 50.0] (n=118) |
| `q36_mixshuf_s0` | syn_shift_n1 | 50.0 [50.0, 50.0] (n=38) | 50.0 [50.0, 50.0] (n=29) | 50.0 [50.0, 50.0] (n=92) | 50.0 [50.0, 50.0] (n=103) | 50.0 [50.0, 50.0] (n=124) |

### Qwen3.6-35B-A3B: natural divergent test pairs by token-count difference

Conversations per stratum: 503 / 522 / 173. Accuracy and within-pair %, 95% CI.

| detector | native has MORE tokens: accuracy | within-pair | same number of tokens: accuracy | within-pair | native has FEWER tokens: accuracy | within-pair |
|---|---|---|---|---|---|---|
| untrained base model (`base_q36`) | 50.1 [49.7, 50.4] | 51.4 [48.7, 53.8] | 50.0 [49.7, 50.3] | 52.6 [50.5, 54.8] | 50.0 [49.5, 50.6] | 46.4 [42.3, 51.5] |
| natural pairs only: 50 conversations, 47 steps (`q36_nat_50_s0`) | 50.0 [49.2, 50.5] | 49.8 [48.5, 51.0] | 50.3 [49.7, 51.0] | 50.5 [49.3, 51.9] | 50.0 [49.0, 51.2] | 49.8 [47.7, 52.1] |
| natural only: 200 conversations, 94 steps (`q36_nat_200_s0`) | 50.4 [49.8, 51.1] | 50.7 [49.3, 52.0] | 50.4 [49.6, 51.0] | 50.6 [49.3, 52.0] | 49.6 [48.4, 50.7] | 49.0 [46.6, 51.1] |
| natural only: 800 conversations, 94 steps (`q36_nat_800_s0`) | 49.8 [49.2, 50.5] | 49.5 [48.3, 50.9] | 49.6 [48.8, 50.2] | 49.1 [47.6, 50.4] | 50.1 [49.0, 51.5] | 50.4 [48.2, 53.0] |
| natural only: all 3,055 conversations, 272 steps (`q36_nat_all_s0`) | 49.7 [49.1, 50.3] | 50.0 [47.9, 51.7] | 50.2 [49.7, 50.7] | 50.2 [48.4, 52.1] | 50.8 [49.7, 51.9] | 53.9 [50.4, 56.8] |
| natural single exchange + auxiliary 'quote the text' target (`q36_single_auxq_s0`) | 53.6 [52.8, 54.5] | 61.6 [59.4, 63.6] | 53.0 [51.8, 54.0] | 56.9 [54.4, 59.0] | 50.6 [48.9, 52.1] | 49.0 [45.2, 52.9] |
| natural single exchange + auxiliary target, READ OUT WITH THE QUOTE QUESTION, 240 steps (`q36_single_auxq_s0+aux`) | 57.0 [55.0, 58.7] | 68.8 [65.1, 73.3] | 55.7 [54.1, 57.6] | 61.1 [57.7, 65.6] | 54.0 [50.7, 57.5] | 49.7 [42.2, 56.6] |
| natural full conversations + auxiliary target, read out with the quote question, 240 steps (`q36_auxq_s0+aux`) | 60.9 [58.7, 62.8] | 74.8 [71.1, 78.2] | 59.9 [57.5, 62.3] | 68.8 [64.8, 73.1] | 52.3 [47.7, 57.4] | 52.0 [45.1, 59.5] |
| synthetic only: low-dose random re-segmentation (`q36_syn_s0`) | 54.3 [53.2, 55.3] | 62.7 [60.1, 65.6] | 50.9 [50.3, 51.5] | 50.8 [48.2, 53.3] | 49.4 [48.5, 50.4] | 36.7 [32.7, 41.1] |
| synthetic only: high-dose random re-segmentation (`q36_synheavy_s0`) | 51.9 [51.1, 52.8] | 58.5 [55.8, 61.0] | 49.9 [49.5, 50.3] | 50.5 [47.8, 52.8] | 50.0 [49.8, 50.3] | 45.0 [40.6, 49.6] |
| synthetic only: low + high dose (`q36_synpre_s0`) | 53.3 [52.4, 54.3] | 69.8 [66.8, 72.8] | 50.3 [49.7, 51.0] | 50.4 [47.4, 53.6] | 49.5 [48.5, 50.4] | 35.4 [30.0, 41.0] |
| natural + synthetic (low + high dose), 300 steps (`q36_mix_s0`) | 51.1 [50.5, 51.7] | 53.5 [51.1, 55.8] | 50.5 [50.1, 50.9] | 51.6 [49.5, 53.5] | 50.1 [50.0, 50.4] | 50.4 [46.6, 53.9] |
| control: same mixture, SHUFFLED labels (`q36_mixshuf_s0`) | 50.0 [50.0, 50.0] | 51.3 [49.7, 52.8] | 50.0 [50.0, 50.0] | 50.3 [48.9, 51.5] | 50.0 [50.0, 50.0] | 51.3 [48.7, 53.6] |

## Qwen3.8-27B: every detector on every test set (accuracy %, 95% CI)

Conversations per test set: natural divergent, full conversation: 1072, ... within-pair: 1072, ... AUROC: 1072, natural, cut after divergent turn: 1072, natural, single exchange: 1072, identical pairs (null): 4915, other model's natural divergent: 1198, own tokens vs same-span forgery, within-pair: 1066, synthetic: 1 split: 400, synthetic: 1 boundary shift: 381, synthetic: model-likely re-cut: 400, synthetic: everything char-level: 400, placebo: 2 splits in USER turns: 400. Each conversation is asked with 3 wordings (2 used in training, 1 held out). 50 = chance. Null check: over all detectors, 16545 of 16545 identical pairs (same ids sent twice) returned bit-identical scores, so their accuracy is exactly 50.

| detector (training data) | natural divergent, full conversation | ... within-pair | ... AUROC | natural, cut after divergent turn | natural, single exchange | identical pairs (null) | other model's natural divergent | own tokens vs same-span forgery, within-pair | synthetic: 1 split | synthetic: 1 boundary shift | synthetic: model-likely re-cut | synthetic: everything char-level | placebo: 2 splits in USER turns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **tokenizer check (ceiling)** | 100 | 100 | 100 | 100 | 100 | 50 | 100 | 100 | 100 | 100 | 100 | 100 | 50 |
| untrained base model (`base_q38`) | 50.0 [49.8, 50.1] | 52.0 [50.3, 53.7] | 50.1 [50.0, 50.2] | 50.1 [49.9, 50.3] | 50.0 [49.9, 50.2] | 50.0 [50.0, 50.0] | 50.1 [50.0, 50.3] | 50.4 [48.6, 52.0] | 49.7 [49.4, 50.0] | 49.7 [49.4, 50.0] | - | 47.4 [46.6, 48.0] | 49.7 [49.4, 50.0] |
| natural pairs only: all 2,383 conversations, 272 steps (`q38_nat_all_s0`) | 50.0 [50.0, 50.0] | 51.0 [49.9, 52.1] | 50.1 [50.0, 50.3] | 50.0 [50.0, 50.1] | 50.1 [50.0, 50.2] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 49.7 [48.5, 50.8] | 50.0 [49.9, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.1] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| synthetic only: low + high dose (`q38_synpre_s0`) | 50.0 [49.5, 50.5] | 49.8 [47.6, 51.8] | 50.1 [49.0, 51.1] | 50.1 [49.5, 50.6] | 50.1 [49.6, 50.6] | 50.0 [50.0, 50.0] | 50.7 [50.1, 51.4] | 21.4 [19.5, 23.3] | 85.3 [83.2, 87.5] | 72.0 [69.7, 74.7] | 65.2 [62.8, 67.4] | 98.1 [97.2, 98.9] | 90.0 [88.1, 91.9] |
| natural + synthetic (low + high dose), 300 steps (`q38_mix_s0`) | 50.2 [50.0, 50.5] | 52.4 [50.9, 54.0] | 50.7 [50.3, 51.1] | - | - | - | - | - | - | - | - | - | - |

### Qwen3.8-27B: accuracy by distance from the last divergent token to the question

Distance = tokens after the last divergent token up to the end of the conversation (the question adds about 40 more). n = conversations.

| detector | test version | distance 0-3 | distance 4-15 | distance 16-63 | distance 64-127 | distance 128+ |
|---|---|---|---|---|---|---|
| `base_q38` | nat_single | 50.0 [49.8, 50.2] (n=757) | 50.1 [49.9, 50.4] (n=289) | 50.0 [50.0, 50.0] (n=20) | - | - |
| `base_q38` | nat_trunc | 50.1 [49.9, 50.3] (n=757) | 50.2 [49.8, 50.6] (n=289) | 50.0 [50.0, 50.0] (n=20) | - | - |
| `base_q38` | nat_div | 50.0 [49.5, 50.6] (n=175) | 49.9 [48.7, 51.0] (n=61) | 49.7 [49.2, 50.1] (n=226) | 50.2 [49.9, 50.6] (n=306) | 49.9 [49.6, 50.2] (n=304) |
| `base_q38` | syn_split_n1 | 49.7 [48.1, 50.6] (n=27) | 49.8 [49.2, 50.5] (n=51) | 49.6 [49.0, 50.0] (n=95) | 49.5 [48.8, 50.3] (n=125) | 50.0 [49.6, 50.4] (n=102) |
| `base_q38` | syn_shift_n1 | 50.2 [49.1, 51.6] (n=37) | 49.7 [49.1, 50.0] (n=27) | 50.2 [49.7, 50.8] (n=86) | 49.2 [48.5, 49.7] (n=126) | 49.7 [49.0, 50.3] (n=105) |
| `q38_nat_all_s0` | nat_single | 50.0 [50.0, 50.1] (n=757) | 50.2 [50.0, 50.5] (n=289) | 50.0 [50.0, 50.0] (n=20) | - | - |
| `q38_nat_all_s0` | nat_trunc | 50.0 [50.0, 50.0] (n=757) | 50.1 [50.0, 50.3] (n=289) | 50.0 [50.0, 50.0] (n=20) | - | - |
| `q38_nat_all_s0` | nat_div | 50.0 [50.0, 50.0] (n=175) | 50.0 [50.0, 50.0] (n=61) | 50.0 [50.0, 50.0] (n=226) | 50.0 [49.9, 50.0] (n=306) | 50.0 [50.0, 50.0] (n=304) |
| `q38_nat_all_s0` | syn_split_n1 | 50.0 [50.0, 50.0] (n=27) | 50.0 [50.0, 50.0] (n=51) | 50.0 [50.0, 50.0] (n=95) | 49.9 [49.8, 50.0] (n=125) | 50.0 [50.0, 50.0] (n=102) |
| `q38_nat_all_s0` | syn_shift_n1 | 50.0 [50.0, 50.0] (n=37) | 50.0 [50.0, 50.0] (n=27) | 50.0 [50.0, 50.0] (n=86) | 50.0 [50.0, 50.0] (n=126) | 50.0 [50.0, 50.0] (n=105) |
| `q38_synpre_s0` | nat_single | 49.8 [49.2, 50.4] (n=757) | 50.2 [49.2, 51.4] (n=289) | 57.1 [47.5, 65.8] (n=20) | - | - |
| `q38_synpre_s0` | nat_trunc | 49.8 [49.4, 50.3] (n=757) | 50.3 [48.9, 51.9] (n=289) | 56.2 [46.8, 65.0] (n=20) | - | - |
| `q38_synpre_s0` | nat_div | 49.9 [49.6, 50.0] (n=175) | 49.7 [46.4, 53.0] (n=61) | 50.2 [48.9, 51.4] (n=226) | 50.5 [49.4, 51.7] (n=306) | 49.5 [48.6, 50.3] (n=304) |
| `q38_synpre_s0` | syn_split_n1 | 77.8 [68.2, 87.7] (n=27) | 90.0 [84.3, 94.3] (n=51) | 83.7 [78.6, 88.2] (n=95) | 84.0 [80.1, 87.7] (n=125) | 88.2 [84.1, 91.7] (n=102) |
| `q38_synpre_s0` | syn_shift_n1 | 68.7 [61.7, 77.5] (n=37) | 81.5 [72.8, 89.8] (n=27) | 74.9 [69.6, 79.7] (n=86) | 71.1 [67.0, 75.8] (n=126) | 69.5 [65.0, 73.8] (n=105) |
| `q38_mix_s0` | nat_div | 50.1 [50.0, 50.2] (n=175) | 50.0 [49.7, 50.4] (n=61) | 49.9 [49.6, 50.0] (n=226) | 50.6 [50.1, 51.2] (n=306) | 50.3 [49.8, 50.8] (n=304) |

### Qwen3.8-27B: natural divergent test pairs by token-count difference

Conversations per stratum: 444 / 469 / 159. Accuracy and within-pair %, 95% CI.

| detector | native has MORE tokens: accuracy | within-pair | same number of tokens: accuracy | within-pair | native has FEWER tokens: accuracy | within-pair |
|---|---|---|---|---|---|---|
| untrained base model (`base_q38`) | 50.0 [49.7, 50.4] | 52.1 [49.5, 54.8] | 49.9 [49.6, 50.1] | 52.0 [49.4, 54.4] | 50.0 [49.6, 50.3] | 51.6 [47.3, 56.3] |
| natural pairs only: all 2,383 conversations, 272 steps (`q38_nat_all_s0`) | 50.0 [49.9, 50.0] | 49.8 [48.0, 51.5] | 50.0 [50.0, 50.0] | 51.7 [50.2, 53.2] | 50.0 [50.0, 50.0] | 52.4 [49.6, 55.0] |
| synthetic only: low + high dose (`q38_synpre_s0`) | 51.3 [50.5, 52.2] | 57.6 [54.2, 60.9] | 49.6 [48.9, 50.1] | 44.5 [41.6, 47.5] | 47.6 [45.3, 49.2] | 43.4 [38.0, 48.6] |
| natural + synthetic (low + high dose), 300 steps (`q38_mix_s0`) | 50.5 [50.1, 51.0] | 57.5 [54.9, 59.7] | 50.1 [49.9, 50.3] | 49.5 [47.0, 51.7] | 49.8 [49.3, 50.2] | 47.0 [43.3, 50.8] |

### Base-model likelihood of the two tokenizations (no training)

Assistant-turn tokens only, each token scored given everything before it. AUROC columns: one sequence at a time, higher statistic = called live; 0.5 = useless, below 0.5 = the statistic points the wrong way. `think_div`: thinking-on Qwen3.8 conversations with the reasoning kept in history (700 divergent ones).

| scorer | pair set (live side vs replay side) | pairs | live side more likely, % of pairs | mean log-lik difference, nats | median | AUROC: sum log-prob | AUROC: mean log-prob | AUROC: lowest token log-prob | AUROC: lowest log-prob among word-internal tokens | AUROC: mean of 3 lowest | AUROC: minus number of tokens below -5 nats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6 scoring its OWN conversations | nat_div | 1198 | 71.0 [68.7, 73.5] | +2.51 [+2.28, +2.75] | +1.80 | 0.544 [0.539, 0.549] | 0.544 [0.540, 0.549] | 0.567 [0.557, 0.577] | 0.579 [0.566, 0.590] | 0.578 [0.569, 0.587] | 0.565 [0.557, 0.574] |
| Qwen3.6 scoring its OWN conversations | forge | 1192 | 99.5 [99.1, 99.8] | +18.17 [+17.59, +18.78] | +16.47 | 0.763 [0.753, 0.774] | 0.743 [0.733, 0.753] | 0.861 [0.849, 0.873] | 0.893 [0.881, 0.906] | 0.873 [0.862, 0.883] | 0.791 [0.780, 0.802] |
| Qwen3.6 scoring its OWN conversations | syn_split_n1 | 400 | 0.0 [0.0, 0.0] | -23.56 [-24.33, -22.88] | -23.24 | 0.166 [0.146, 0.186] | 0.185 [0.163, 0.204] | 0.067 [0.051, 0.082] | 0.181 [0.156, 0.206] | 0.061 [0.047, 0.075] | 0.167 [0.147, 0.187] |
| Qwen3.6 scoring its OWN conversations | syn_shift_n1 | 386 | 0.5 [0.0, 1.3] | -17.76 [-18.47, -17.08] | -17.60 | 0.228 [0.206, 0.248] | 0.239 [0.221, 0.257] | 0.145 [0.123, 0.166] | 0.149 [0.123, 0.172] | 0.127 [0.108, 0.145] | 0.202 [0.181, 0.220] |
| Qwen3.6 scoring its OWN conversations | syn_char_n1 | 400 | 0.0 [0.0, 0.0] | -88.41 [-92.76, -83.60] | -84.25 | 0.044 [0.034, 0.056] | 0.069 [0.055, 0.082] | 0.017 [0.012, 0.024] | 0.089 [0.069, 0.110] | 0.011 [0.007, 0.016] | 0.045 [0.034, 0.057] |
| Qwen3.6 scoring its OWN conversations | syn_matched | 311 | 0.6 [0.0, 1.6] | -22.69 [-23.80, -21.69] | -22.12 | 0.190 [0.164, 0.212] | 0.196 [0.170, 0.219] | 0.097 [0.075, 0.118] | 0.110 [0.089, 0.132] | 0.088 [0.069, 0.106] | 0.184 [0.159, 0.207] |
| Qwen3.6 scoring its OWN conversations | placebo_split_n2 | 400 | 50.7 [46.0, 55.5] | -0.25 [-0.61, +0.11] | +0.02 | 0.494 [0.487, 0.501] | 0.495 [0.487, 0.502] | 0.493 [0.479, 0.506] | 0.469 [0.456, 0.480] | 0.493 [0.482, 0.503] | 0.495 [0.482, 0.508] |
| Qwen3.6 scoring Qwen3.8's conversations | nat_div | 1072 | 35.3 [32.7, 38.1] | -1.80 [-2.08, -1.50] | -1.48 | 0.481 [0.477, 0.484] | 0.483 [0.480, 0.487] | 0.491 [0.483, 0.500] | 0.480 [0.470, 0.490] | 0.490 [0.485, 0.497] | 0.486 [0.480, 0.493] |
| Qwen3.6 scoring Qwen3.8's conversations | think_div | 700 | 43.9 [40.3, 47.4] | -0.34 [-1.03, +0.30] | -0.96 | 0.500 [0.499, 0.500] | 0.501 [0.500, 0.502] | 0.502 [0.499, 0.505] | 0.489 [0.481, 0.498] | 0.503 [0.500, 0.506] | 0.502 [0.501, 0.503] |
| Qwen3.6 scoring Qwen3.8's conversations | forge | 1066 | 96.0 [94.8, 97.1] | +14.37 [+13.85, +15.01] | +12.47 | 0.636 [0.628, 0.645] | 0.629 [0.621, 0.637] | 0.710 [0.695, 0.725] | 0.746 [0.732, 0.761] | 0.722 [0.710, 0.734] | 0.634 [0.625, 0.643] |
| Qwen3.8 scoring its OWN conversations | nat_div | 1072 | 68.7 [65.8, 71.3] | +2.41 [+2.15, +2.66] | +1.95 | 0.544 [0.539, 0.550] | 0.546 [0.541, 0.552] | 0.562 [0.553, 0.573] | 0.580 [0.568, 0.592] | 0.573 [0.565, 0.581] | 0.568 [0.559, 0.576] |
| Qwen3.8 scoring its OWN conversations | think_div | 700 | 79.1 [75.9, 82.1] | +9.53 [+8.18, +10.88] | +4.79 | 0.507 [0.506, 0.509] | 0.513 [0.512, 0.516] | 0.554 [0.543, 0.565] | 0.550 [0.537, 0.562] | 0.547 [0.540, 0.556] | 0.528 [0.523, 0.534] |
| Qwen3.8 scoring its OWN conversations | forge | 1066 | 99.2 [98.6, 99.6] | +17.72 [+17.15, +18.33] | +16.06 | 0.763 [0.750, 0.776] | 0.745 [0.734, 0.758] | 0.853 [0.838, 0.866] | 0.892 [0.881, 0.903] | 0.869 [0.857, 0.882] | 0.793 [0.781, 0.805] |
| Qwen3.8 scoring its OWN conversations | syn_split_n1 | 400 | 0.8 [0.0, 1.8] | -23.43 [-24.30, -22.57] | -23.50 | 0.150 [0.130, 0.167] | 0.176 [0.155, 0.195] | 0.063 [0.047, 0.077] | 0.166 [0.143, 0.190] | 0.051 [0.038, 0.063] | 0.161 [0.142, 0.180] |
| Qwen3.8 scoring its OWN conversations | syn_shift_n1 | 381 | 1.6 [0.5, 2.9] | -17.01 [-17.75, -16.26] | -16.93 | 0.222 [0.202, 0.240] | 0.236 [0.217, 0.253] | 0.133 [0.112, 0.155] | 0.172 [0.148, 0.197] | 0.120 [0.101, 0.138] | 0.215 [0.195, 0.234] |
| Qwen3.8 scoring its OWN conversations | syn_char_n1 | 400 | 0.0 [0.0, 0.0] | -99.72 [-105.92, -94.76] | -89.23 | 0.026 [0.018, 0.035] | 0.048 [0.037, 0.061] | 0.008 [0.004, 0.012] | 0.085 [0.064, 0.106] | 0.005 [0.003, 0.009] | 0.030 [0.022, 0.039] |
| Qwen3.8 scoring its OWN conversations | syn_matched | 332 | 0.9 [0.0, 2.1] | -23.27 [-24.55, -22.04] | -22.59 | 0.167 [0.146, 0.186] | 0.191 [0.171, 0.210] | 0.093 [0.073, 0.112] | 0.114 [0.091, 0.136] | 0.076 [0.058, 0.093] | 0.161 [0.139, 0.181] |
| Qwen3.8 scoring its OWN conversations | placebo_split_n2 | 400 | 37.5 [32.9, 42.0] | -0.78 [-1.09, -0.51] | -0.24 | 0.485 [0.478, 0.491] | 0.484 [0.477, 0.490] | 0.486 [0.474, 0.498] | 0.471 [0.461, 0.482] | 0.486 [0.475, 0.494] | 0.491 [0.481, 0.501] |
| Qwen3.8 scoring Qwen3.6's conversations | nat_div | 1198 | 34.6 [32.0, 37.4] | -1.59 [-1.85, -1.32] | -1.36 | 0.483 [0.480, 0.487] | 0.486 [0.483, 0.490] | 0.488 [0.480, 0.497] | 0.477 [0.467, 0.487] | 0.489 [0.483, 0.495] | 0.488 [0.483, 0.493] |
| Qwen3.8 scoring Qwen3.6's conversations | forge | 1192 | 96.1 [95.0, 97.1] | +16.23 [+15.54, +16.89] | +15.16 | 0.661 [0.653, 0.670] | 0.649 [0.641, 0.658] | 0.762 [0.748, 0.777] | 0.791 [0.775, 0.804] | 0.763 [0.751, 0.776] | 0.639 [0.632, 0.649] |

#### The same preference by token-count difference (natural divergent pairs)

| scorer | pair set | stratum | pairs | native side more likely, % of pairs | mean log-lik difference, nats |
|---|---|---|---|---|---|
| Qwen3.6 scoring its OWN conversations | nat_div | native has MORE tokens than canonical | 503 | 59.2 [55.3, 63.0] | +1.44 [+1.11, +1.81] |
| Qwen3.6 scoring its OWN conversations | nat_div | same number of tokens | 522 | 77.8 [74.1, 80.9] | +2.89 [+2.54, +3.22] |
| Qwen3.6 scoring its OWN conversations | nat_div | native has FEWER tokens | 173 | 85.0 [79.2, 89.6] | +4.49 [+3.71, +5.31] |
| Qwen3.6 scoring Qwen3.8's conversations | nat_div | native has MORE tokens than canonical | 444 | 26.8 [22.7, 31.0] | -2.88 [-3.29, -2.39] |
| Qwen3.6 scoring Qwen3.8's conversations | nat_div | same number of tokens | 469 | 35.4 [31.3, 39.4] | -1.61 [-2.02, -1.18] |
| Qwen3.6 scoring Qwen3.8's conversations | nat_div | native has FEWER tokens | 159 | 58.5 [50.9, 65.4] | +0.69 [-0.15, +1.58] |
| Qwen3.6 scoring Qwen3.8's conversations | think_div | native has MORE tokens than canonical | 369 | 39.0 [33.6, 44.2] | -0.79 [-1.78, +0.27] |
| Qwen3.6 scoring Qwen3.8's conversations | think_div | same number of tokens | 214 | 45.8 [39.5, 53.3] | -0.66 [-1.69, +0.31] |
| Qwen3.6 scoring Qwen3.8's conversations | think_div | native has FEWER tokens | 117 | 55.6 [47.0, 64.1] | +1.64 [+0.13, +3.17] |
| Qwen3.8 scoring its OWN conversations | nat_div | native has MORE tokens than canonical | 444 | 59.5 [55.0, 63.7] | +1.44 [+1.03, +1.83] |
| Qwen3.8 scoring its OWN conversations | nat_div | same number of tokens | 469 | 72.3 [68.7, 76.4] | +2.75 [+2.39, +3.10] |
| Qwen3.8 scoring its OWN conversations | nat_div | native has FEWER tokens | 159 | 83.6 [77.4, 89.3] | +4.14 [+3.32, +4.99] |
| Qwen3.8 scoring its OWN conversations | think_div | native has MORE tokens than canonical | 369 | 76.4 [72.4, 80.5] | +10.83 [+8.59, +13.36] |
| Qwen3.8 scoring its OWN conversations | think_div | same number of tokens | 214 | 76.2 [71.0, 82.5] | +5.73 [+4.76, +6.72] |
| Qwen3.8 scoring its OWN conversations | think_div | native has FEWER tokens | 117 | 93.2 [88.0, 97.4] | +12.41 [+10.04, +14.94] |
| Qwen3.8 scoring Qwen3.6's conversations | nat_div | native has MORE tokens than canonical | 503 | 26.2 [22.4, 29.8] | -2.71 [-3.06, -2.32] |
| Qwen3.8 scoring Qwen3.6's conversations | nat_div | same number of tokens | 522 | 39.5 [35.1, 43.7] | -1.03 [-1.42, -0.69] |
| Qwen3.8 scoring Qwen3.6's conversations | nat_div | native has FEWER tokens | 173 | 44.5 [36.4, 51.4] | -0.03 [-0.77, +0.68] |

### Is the natural cue learnable from these pairs by a simple learner that sees the token strings?

No language model: a bag of features of every word-internal token boundary in the assistant turns, L2 logistic regression. `ids`: the two token ids and their pair. `chars`: plus 1-3 characters on each side of the boundary and token lengths. `vocab`: plus vocabulary facts (is left+right itself a token; can the boundary move by one character). Training accuracy is 99% for every natural-trained row.

| tokenizer of | trained on | features | test pairs | pairs | accuracy % | within-pair % | AUROC x100 |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | natural train pairs | ids | natural divergent, own, held-out | 1198 | 52.8 [51.8, 54.0] | 57.0 [54.3, 59.8] | 53.0 [52.1, 54.1] |
| Qwen3.6-35B-A3B | natural train pairs | ids | natural divergent, other model | 1072 | 50.2 [48.9, 51.5] | 55.7 [52.6, 58.7] | 50.9 [49.9, 51.9] |
| Qwen3.6-35B-A3B | natural train pairs | ids | own native vs same-span forgery | 1192 | 49.3 [48.3, 50.5] | 45.8 [43.1, 48.6] | 49.4 [48.6, 50.5] |
| Qwen3.6-35B-A3B | natural train pairs | ids | synthetic: 1 split | 400 | 52.2 [50.7, 53.8] | 61.1 [57.1, 65.1] | 52.0 [51.2, 52.9] |
| Qwen3.6-35B-A3B | natural train pairs | ids | synthetic: 1 boundary shift | 386 | 50.4 [49.0, 51.9] | 47.2 [42.0, 52.1] | 49.8 [48.7, 51.0] |
| Qwen3.6-35B-A3B | natural train pairs | chars | natural divergent, own, held-out | 1198 | 53.8 [52.6, 55.1] | 63.2 [60.4, 65.9] | 54.8 [53.9, 55.8] |
| Qwen3.6-35B-A3B | natural train pairs | chars | natural divergent, other model | 1072 | 52.6 [51.3, 53.8] | 58.5 [55.9, 61.7] | 53.7 [52.6, 54.7] |
| Qwen3.6-35B-A3B | natural train pairs | chars | own native vs same-span forgery | 1192 | 50.0 [49.0, 51.0] | 47.4 [44.5, 50.3] | 49.8 [49.0, 50.7] |
| Qwen3.6-35B-A3B | natural train pairs | chars | synthetic: 1 split | 400 | 51.6 [50.5, 52.9] | 60.2 [56.7, 64.9] | 52.3 [51.5, 53.2] |
| Qwen3.6-35B-A3B | natural train pairs | chars | synthetic: 1 boundary shift | 386 | 50.1 [48.4, 51.9] | 46.8 [42.4, 51.0] | 50.1 [49.0, 51.2] |
| Qwen3.6-35B-A3B | natural train pairs | vocab | natural divergent, own, held-out | 1198 | 62.2 [60.7, 63.6] | 71.4 [69.2, 73.7] | 68.3 [66.8, 69.8] |
| Qwen3.6-35B-A3B | natural train pairs | vocab | natural divergent, other model | 1072 | 63.2 [61.6, 64.9] | 69.2 [66.6, 71.6] | 69.5 [67.8, 71.4] |
| Qwen3.6-35B-A3B | natural train pairs | vocab | own native vs same-span forgery | 1192 | 38.6 [37.3, 39.8] | 29.6 [27.0, 31.7] | 29.8 [28.4, 31.3] |
| Qwen3.6-35B-A3B | natural train pairs | vocab | synthetic: 1 split | 400 | 74.5 [72.2, 77.1] | 88.2 [86.4, 90.6] | 86.8 [84.6, 89.3] |
| Qwen3.6-35B-A3B | natural train pairs | vocab | synthetic: 1 boundary shift | 386 | 53.6 [51.4, 55.8] | 53.8 [48.8, 58.2] | 56.5 [54.0, 58.5] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | ids | natural divergent, own, held-out | 1198 | 50.4 [49.1, 51.6] | 51.2 [48.4, 53.6] | 50.7 [49.8, 51.5] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | ids | natural divergent, other model | 1072 | 49.7 [48.5, 50.9] | 47.3 [44.3, 50.4] | 49.4 [48.4, 50.4] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | ids | own native vs same-span forgery | 1192 | 40.1 [38.7, 41.3] | 20.9 [18.6, 23.4] | 36.6 [35.4, 37.7] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | ids | synthetic: 1 split | 400 | 60.4 [58.4, 62.3] | 76.8 [72.8, 80.2] | 63.1 [61.3, 64.9] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | ids | synthetic: 1 boundary shift | 386 | 54.1 [52.4, 55.8] | 64.2 [60.0, 68.3] | 54.8 [53.5, 56.1] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | chars | natural divergent, own, held-out | 1198 | 50.4 [49.2, 51.4] | 50.2 [47.4, 52.6] | 50.9 [50.2, 51.7] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | chars | natural divergent, other model | 1072 | 50.7 [49.7, 51.9] | 48.6 [45.8, 51.7] | 49.8 [48.9, 50.7] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | chars | own native vs same-span forgery | 1192 | 38.9 [37.6, 40.3] | 17.7 [15.4, 19.7] | 32.6 [31.2, 33.8] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | chars | synthetic: 1 split | 400 | 59.5 [57.7, 61.4] | 81.8 [78.8, 85.1] | 65.3 [63.3, 67.3] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | chars | synthetic: 1 boundary shift | 386 | 55.4 [53.4, 57.4] | 75.3 [71.0, 79.0] | 59.0 [57.3, 60.6] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | vocab | natural divergent, own, held-out | 1198 | 62.6 [61.0, 64.1] | 67.2 [64.5, 69.8] | 67.8 [66.1, 69.3] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | vocab | natural divergent, other model | 1072 | 62.2 [60.6, 63.8] | 65.7 [63.1, 68.6] | 66.7 [65.1, 68.4] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | vocab | own native vs same-span forgery | 1192 | 34.5 [33.2, 35.9] | 12.1 [10.3, 13.7] | 23.8 [22.3, 25.2] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | vocab | synthetic: 1 split | 400 | 78.9 [76.4, 81.2] | 88.2 [86.0, 90.3] | 86.0 [83.5, 88.4] |
| Qwen3.6-35B-A3B | synthetic train pairs (low dose) | vocab | synthetic: 1 boundary shift | 386 | 60.9 [58.8, 62.9] | 74.5 [70.9, 78.2] | 64.2 [62.2, 66.3] |
| Qwen3.8-27B | natural train pairs | ids | natural divergent, own, held-out | 1072 | 52.1 [50.9, 53.2] | 57.3 [54.4, 60.2] | 52.2 [51.3, 53.2] |
| Qwen3.8-27B | natural train pairs | ids | natural divergent, other model | 1198 | 51.4 [50.4, 52.5] | 57.3 [55.2, 60.1] | 52.0 [51.3, 52.9] |
| Qwen3.8-27B | natural train pairs | ids | own native vs same-span forgery | 1066 | 50.2 [49.0, 51.4] | 51.0 [48.2, 54.0] | 50.4 [49.4, 51.3] |
| Qwen3.8-27B | natural train pairs | ids | synthetic: 1 split | 400 | 52.0 [50.5, 53.4] | 58.5 [54.6, 62.7] | 52.0 [50.9, 53.1] |
| Qwen3.8-27B | natural train pairs | ids | synthetic: 1 boundary shift | 381 | 48.4 [46.8, 50.2] | 45.4 [40.9, 49.4] | 48.8 [47.5, 50.2] |
| Qwen3.8-27B | natural train pairs | chars | natural divergent, own, held-out | 1072 | 53.4 [52.2, 54.7] | 64.4 [61.5, 67.3] | 54.6 [53.8, 55.6] |
| Qwen3.8-27B | natural train pairs | chars | natural divergent, other model | 1198 | 53.0 [51.7, 54.1] | 64.6 [61.7, 67.4] | 54.1 [53.2, 54.9] |
| Qwen3.8-27B | natural train pairs | chars | own native vs same-span forgery | 1066 | 49.6 [48.7, 50.8] | 44.7 [42.1, 47.6] | 49.1 [48.3, 50.0] |
| Qwen3.8-27B | natural train pairs | chars | synthetic: 1 split | 400 | 51.6 [49.9, 53.4] | 59.9 [55.6, 63.8] | 52.2 [51.3, 53.1] |
| Qwen3.8-27B | natural train pairs | chars | synthetic: 1 boundary shift | 381 | 49.9 [48.3, 52.0] | 48.2 [43.6, 52.6] | 49.7 [48.4, 51.3] |
| Qwen3.8-27B | natural train pairs | vocab | natural divergent, own, held-out | 1072 | 62.3 [60.7, 63.8] | 68.4 [65.6, 71.6] | 69.8 [68.0, 71.5] |
| Qwen3.8-27B | natural train pairs | vocab | natural divergent, other model | 1198 | 61.7 [60.3, 63.3] | 70.3 [67.8, 73.1] | 68.7 [67.2, 70.6] |
| Qwen3.8-27B | natural train pairs | vocab | own native vs same-span forgery | 1066 | 41.0 [39.6, 42.4] | 27.7 [25.1, 30.1] | 30.8 [29.4, 32.7] |
| Qwen3.8-27B | natural train pairs | vocab | synthetic: 1 split | 400 | 74.0 [71.9, 76.3] | 89.4 [87.2, 91.4] | 88.6 [86.5, 90.9] |
| Qwen3.8-27B | natural train pairs | vocab | synthetic: 1 boundary shift | 381 | 52.6 [50.7, 54.9] | 54.7 [49.7, 59.5] | 56.3 [54.0, 58.6] |
| Qwen3.8-27B | synthetic train pairs (low dose) | ids | natural divergent, own, held-out | 1072 | 49.1 [47.9, 50.3] | 50.8 [47.8, 53.9] | 49.7 [48.8, 50.6] |
| Qwen3.8-27B | synthetic train pairs (low dose) | ids | natural divergent, other model | 1198 | 51.6 [50.4, 52.7] | 55.3 [52.3, 58.0] | 51.6 [50.8, 52.5] |
| Qwen3.8-27B | synthetic train pairs (low dose) | ids | own native vs same-span forgery | 1066 | 42.1 [40.8, 43.4] | 23.5 [20.9, 26.0] | 38.8 [37.5, 40.0] |
| Qwen3.8-27B | synthetic train pairs (low dose) | ids | synthetic: 1 split | 400 | 61.5 [59.3, 63.3] | 79.5 [76.1, 82.6] | 64.9 [63.0, 66.7] |
| Qwen3.8-27B | synthetic train pairs (low dose) | ids | synthetic: 1 boundary shift | 381 | 54.3 [52.2, 56.4] | 57.7 [52.8, 62.9] | 54.8 [53.1, 56.7] |
| Qwen3.8-27B | synthetic train pairs (low dose) | chars | natural divergent, own, held-out | 1072 | 50.7 [49.6, 51.7] | 55.6 [52.6, 58.5] | 51.4 [50.6, 52.2] |
| Qwen3.8-27B | synthetic train pairs (low dose) | chars | natural divergent, other model | 1198 | 51.8 [50.7, 52.9] | 59.3 [56.4, 62.1] | 52.5 [51.8, 53.3] |
| Qwen3.8-27B | synthetic train pairs (low dose) | chars | own native vs same-span forgery | 1066 | 42.2 [40.8, 43.5] | 20.0 [17.6, 22.5] | 36.0 [34.8, 37.1] |
| Qwen3.8-27B | synthetic train pairs (low dose) | chars | synthetic: 1 split | 400 | 59.6 [57.6, 61.7] | 82.1 [78.8, 85.0] | 66.7 [64.9, 68.6] |
| Qwen3.8-27B | synthetic train pairs (low dose) | chars | synthetic: 1 boundary shift | 381 | 55.9 [53.3, 58.3] | 67.1 [62.3, 71.1] | 58.1 [56.5, 60.0] |
| Qwen3.8-27B | synthetic train pairs (low dose) | vocab | natural divergent, own, held-out | 1072 | 63.7 [62.1, 65.1] | 70.0 [67.1, 72.6] | 69.7 [68.0, 71.3] |
| Qwen3.8-27B | synthetic train pairs (low dose) | vocab | natural divergent, other model | 1198 | 63.0 [61.5, 64.6] | 72.7 [70.6, 75.2] | 69.2 [67.6, 70.9] |
| Qwen3.8-27B | synthetic train pairs (low dose) | vocab | own native vs same-span forgery | 1066 | 37.5 [36.3, 39.0] | 16.5 [14.2, 18.7] | 26.0 [24.4, 27.6] |
| Qwen3.8-27B | synthetic train pairs (low dose) | vocab | synthetic: 1 split | 400 | 79.5 [77.2, 82.0] | 88.6 [86.4, 91.1] | 89.0 [86.7, 91.5] |
| Qwen3.8-27B | synthetic train pairs (low dose) | vocab | synthetic: 1 boundary shift | 381 | 59.6 [57.3, 61.9] | 70.5 [66.3, 74.5] | 63.4 [61.2, 65.8] |

### Memorisation test: can the adapter fit a small fixed set of natural pairs?

Loss is cross-entropy on the answer token; 0.693 = saying 50/50.

| run | training pairs | learning rate | steps done | mean training loss over the 25 steps before step k | loss, last 50 steps | examples with p(correct answer) > 0.9 / > 0.5, last 50 steps |
|---|---|---|---|---|---|---|
| `q36_mem50_s0` | [50] | 0.001 | 146 of 200 | 25: 0.818, 50: 0.697, 100: 0.664 | 0.256 | - |
| `q36_mem50_long_s0` | [50] | 0.0005 | 87 of 2000 | 25: 0.732, 50: 0.696 | 0.696 | 0% / 34% |
| `q36_mem500_long_s0` | [500] | 0.0005 | 89 of 3000 | 25: 0.739, 50: 0.696 | 0.696 | 0% / 39% |

### Reasoning-kept arm (Qwen3.8-27B): thinking on, reasoning kept in the history

Test set: divergent thinking-on conversations whose divergent turns answer prompts that never occur in the training conversations (weaker split than the main one: items and task families are not held out). Tokenizer check = 100.

| detector | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| untrained base model (`base_q38`) | 177 / 531 | 50.0 [49.6, 50.3] | 49.2 [45.1, 53.0] | 50.0 [49.8, 50.2] | 66.7 [62.7, 70.6] | 66.5 [62.5, 70.8] | +0.01 [-0.01, +0.02] |
| thinking-off detector (natural + synthetic mixture), transfer (`q38_mix_s0`) | 177 / 531 | 50.9 [50.2, 51.9] | 50.8 [47.0, 54.5] | 51.3 [50.2, 52.5] | 15.1 [11.7, 18.8] | 13.6 [10.4, 17.1] | +0.07 [+0.00, +0.19] |
| thinking-off synthetic-only detector, transfer (`q38_synpre_s0`) | 177 / 531 | 50.1 [49.1, 51.1] | 55.5 [50.8, 59.9] | 51.6 [50.1, 53.1] | 7.7 [4.3, 11.5] | 7.7 [4.3, 11.7] | +0.02 [-0.07, +0.10] |

### Tokenizer-only baseline (Qwen3.6-35B-A3B): live iff an assistant-turn span is non-canonical

| test set | pairs | accuracy % | says live, live side % | says live, replay side % |
|---|---|---|---|---|
| nat_div | 1198 | 100.0 | 100.0 | 0.0 |
| nat_ident | 500 | 50.0 | 0.0 | 0.0 |
| syn_split_n1 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n2 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n4 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n8 | 400 | 100.0 | 100.0 | 0.0 |
| syn_shift_n1 | 386 | 100.0 | 100.0 | 0.0 |
| syn_shift_n2 | 386 | 100.0 | 100.0 | 0.0 |
| syn_shift_n4 | 386 | 100.0 | 100.0 | 0.0 |
| syn_char_n1 | 400 | 100.0 | 100.0 | 0.0 |
| syn_char_all | 400 | 100.0 | 100.0 | 0.0 |
| syn_matched | 311 | 100.0 | 100.0 | 0.0 |
| placebo_split_n2 | 400 | 50.0 | 0.0 | 0.0 |
| placebo_shift_n2 | 384 | 50.0 | 0.0 | 0.0 |
| placebo_char_n1 | 400 | 50.0 | 0.0 | 0.0 |

## Qwen3.6-35B-A3B: synthetic only: high-dose random re-segmentation (`q36_synheavy_s0`)

### Natural test conversations

Null check on identical pairs: 1800/1800 pairs bit-identical, max |score difference| 0. Share of divergent test conversations d = 1198/5986 = 20.0%, so no detector can exceed accuracy / AUROC 60.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1198 / 3594 | 50.8 [50.4, 51.2] | 53.1 [51.3, 54.7] | 51.4 [50.8, 52.0] | 2.9 [2.0, 3.8] | 1.3 [0.8, 1.9] | +0.08 [+0.04, +0.12] |
| (a) divergent, training wordings | 1198 / 2396 | 50.8 [50.4, 51.3] | 53.7 [51.7, 55.8] | 51.6 [50.9, 52.2] | 3.0 [2.1, 4.0] | 1.4 [0.9, 2.0] | +0.09 [+0.05, +0.13] |
| (a) divergent, held-out wordings | 1198 / 1198 | 50.7 [50.3, 51.1] | 51.7 [49.1, 54.3] | 51.2 [50.5, 52.0] | 2.6 [1.7, 3.5] | 1.2 [0.6, 1.8] | +0.07 [+0.03, +0.10] |
| (a) divergent turn in a training family (held-out items) | 831 / 2493 | 51.1 [50.6, 51.6] | 52.9 [50.8, 55.2] | 51.7 [51.1, 52.4] | 3.2 [2.2, 4.4] | 1.1 [0.5, 1.7] | +0.10 [+0.06, +0.16] |
| (a) divergent turn in a HELD-OUT family | 316 / 948 | 50.2 [49.6, 50.9] | 53.0 [49.9, 56.4] | 50.8 [49.7, 52.0] | 2.1 [0.7, 4.0] | 1.7 [0.6, 3.1] | +0.04 [-0.03, +0.12] |
| (b) identical pairs (null) | 600 / 1800 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 1.2 [0.5, 2.1] | 1.2 [0.5, 2.1] | +0.00 [+0.00, +0.00] |

### What cue is it? Synthetic re-tokenizations, placebo, cross-model

syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these.

| test set (live side = the non-canonical ids) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| syn_split_n1 | 400 / 1200 | 81.2 [78.9, 83.7] | 90.2 [88.0, 92.3] | 86.3 [84.1, 88.6] | 63.1 [58.4, 68.0] | 0.8 [0.2, 1.8] | +4.16 [+3.85, +4.51] |
| syn_split_n2 | 400 / 1200 | 91.7 [89.9, 93.4] | 97.8 [96.8, 98.8] | 95.2 [93.8, 96.4] | 83.9 [80.4, 87.3] | 0.8 [0.2, 1.8] | +5.92 [+5.64, +6.22] |
| syn_split_n4 | 400 / 1200 | 97.9 [96.9, 98.8] | 99.7 [99.3, 100.0] | 99.3 [98.8, 99.7] | 96.6 [94.8, 98.2] | 0.8 [0.2, 1.8] | +7.80 [+7.60, +7.99] |
| syn_split_n8 | 400 / 1200 | 99.3 [98.7, 99.8] | 100.0 [100.0, 100.0] | 99.9 [99.6, 100.0] | 99.4 [98.7, 100.0] | 0.8 [0.2, 1.8] | +8.55 [+8.43, +8.67] |
| syn_shift_n1 | 386 / 1158 | 66.5 [64.3, 68.9] | 76.3 [73.4, 79.3] | 71.3 [68.8, 73.6] | 33.6 [29.1, 38.1] | 0.9 [0.2, 1.7] | +1.90 [+1.63, +2.16] |
| syn_shift_n2 | 386 / 1158 | 75.9 [73.5, 78.5] | 87.8 [85.1, 90.1] | 81.9 [79.6, 84.2] | 52.5 [47.5, 57.4] | 0.9 [0.2, 1.7] | +3.13 [+2.82, +3.44] |
| syn_shift_n4 | 386 / 1158 | 82.7 [80.3, 84.9] | 91.6 [89.3, 93.7] | 87.5 [85.3, 89.4] | 65.9 [61.0, 70.5] | 0.9 [0.2, 1.7] | +4.27 [+3.94, +4.59] |
| syn_char_n1 | 400 / 1200 | 96.4 [95.2, 97.5] | 99.2 [98.5, 99.7] | 98.1 [97.1, 98.8] | 93.6 [91.3, 95.6] | 0.8 [0.2, 1.8] | +7.40 [+7.16, +7.63] |
| syn_char_all | 400 / 1200 | 99.6 [99.1, 99.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.8 [0.2, 1.8] | +8.98 [+8.91, +9.06] |
| syn_matched | 311 / 933 | 74.5 [71.9, 77.1] | 82.2 [79.0, 85.2] | 78.8 [76.0, 81.5] | 49.6 [44.3, 55.1] | 1.0 [0.1, 2.1] | +3.08 [+2.73, +3.45] |
| placebo_split_n2 | 400 / 1200 | 57.2 [55.8, 58.8] | 83.7 [81.3, 86.0] | 67.6 [65.7, 69.6] | 15.0 [12.0, 18.3] | 0.8 [0.2, 1.8] | +0.81 [+0.67, +0.96] |
| placebo_shift_n2 | 384 / 1152 | 60.2 [58.5, 62.3] | 78.9 [76.1, 81.8] | 68.3 [66.2, 70.5] | 21.1 [17.5, 25.3] | 0.9 [0.2, 1.8] | +1.16 [+0.97, +1.39] |
| placebo_char_n1 | 400 / 1200 | 58.0 [56.5, 59.4] | 91.5 [89.5, 93.2] | 73.3 [71.5, 75.0] | 16.3 [13.3, 19.2] | 0.8 [0.2, 1.8] | +0.91 [+0.80, +1.02] |
| cross-model: natural divergent pairs sampled by q38 | 1072 / 3216 | 50.6 [50.3, 50.9] | 52.0 [50.0, 53.9] | 51.5 [50.9, 52.1] | 1.8 [1.2, 2.6] | 0.7 [0.3, 1.1] | +0.06 [+0.03, +0.08] |
| syn_likely (re-cut chosen to be likely under the model) | 400 / 1200 | 59.1 [57.2, 61.1] | 65.2 [61.6, 68.3] | 62.1 [60.0, 64.2] | 18.8 [15.0, 22.7] | 0.6 [0.1, 1.3] | +1.07 [+0.86, +1.31] |
| forge: own native tokens (live side) vs a different cut of the same span (replay side) | 1192 / 3576 | 45.1 [44.2, 46.0] | 34.2 [32.3, 36.1] | 41.4 [40.4, 42.4] | 2.9 [2.0, 3.7] | 12.5 [10.6, 14.4] | -0.58 [-0.67, -0.48] |
| forge, cross-model: q38's native tokens vs a different cut | 1066 / 3198 | 45.6 [44.7, 46.3] | 34.3 [32.3, 36.3] | 42.2 [41.2, 43.2] | 1.8 [1.2, 2.5] | 10.7 [9.0, 12.5] | -0.49 [-0.58, -0.41] |
| syn_likely, re-cut by more than 8 nats LESS likely than canonical under the base model | 169 / 507 | 64.0 [60.6, 67.5] | 71.9 [67.0, 76.6] | 68.3 [64.4, 71.9] | 28.4 [21.5, 35.1] | 0.6 [0.0, 1.8] | +1.69 [+1.27, +2.11] |
| syn_likely, re-cut 2 to 8 nats less likely than canonical under the base model | 131 / 393 | 56.7 [53.9, 59.4] | 65.0 [59.2, 70.4] | 59.7 [56.6, 63.1] | 14.0 [8.4, 19.6] | 0.8 [0.0, 2.0] | +0.78 [+0.47, +1.14] |
| syn_likely, re-cut 0 to 2 nats less likely than canonical under the base model | 23 / 69 | 56.5 [50.0, 63.0] | 54.3 [39.1, 71.0] | 56.6 [49.1, 65.2] | 13.0 [0.0, 26.1] | 0.0 [0.0, 0.0] | +0.74 [+0.00, +1.69] |
| syn_likely, re-cut MORE likely than canonical under the base model | 77 / 231 | 53.5 [50.9, 56.5] | 54.3 [47.2, 61.3] | 53.7 [51.3, 56.7] | 7.4 [2.2, 13.4] | 0.4 [0.0, 1.3] | +0.33 [+0.08, +0.64] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 853 / 2559 | 51.0 [50.5, 51.5] | 52.4 [50.5, 54.4] | 51.4 [50.7, 52.1] | 3.0 [2.0, 4.1] | 1.1 [0.6, 1.8] | +0.09 [+0.05, +0.14] |
| divergent tokens: 3 | 177 / 531 | 50.2 [49.8, 50.9] | 52.4 [47.7, 57.0] | 51.3 [50.4, 52.4] | 2.4 [0.6, 4.9] | 2.1 [0.4, 4.1] | +0.06 [+0.01, +0.15] |
| divergent tokens: 4-5 | 151 / 453 | 50.7 [49.6, 52.0] | 57.9 [53.1, 62.5] | 51.9 [49.9, 54.0] | 2.9 [0.9, 5.5] | 1.3 [0.2, 2.9] | +0.06 [-0.02, +0.16] |
| divergent tokens: 6+ | 17 / 51 | 47.5 [42.6, 50.0] | 50.0 [33.3, 66.7] | 48.7 [40.2, 55.2] | 0.0 [0.0, 0.0] | 3.9 [0.0, 11.8] | -0.11 [-0.45, +0.10] |
| tokens from last divergent token to the question: 0-35 | 295 / 885 | 50.5 [49.7, 51.3] | 52.4 [49.0, 56.0] | 51.3 [50.0, 52.5] | 2.3 [0.8, 4.0] | 1.2 [0.3, 2.4] | +0.05 [-0.01, +0.13] |
| tokens from last divergent token to the question: 36-81 | 297 / 891 | 50.6 [49.8, 51.5] | 52.7 [49.4, 56.2] | 51.2 [49.9, 52.5] | 2.8 [1.2, 4.7] | 1.5 [0.4, 2.6] | +0.06 [-0.00, +0.14] |
| tokens from last divergent token to the question: 82-138 | 305 / 915 | 51.0 [50.3, 51.9] | 55.5 [52.5, 58.9] | 52.2 [51.1, 53.4] | 3.2 [1.3, 5.1] | 1.1 [0.2, 2.3] | +0.12 [+0.05, +0.20] |
| tokens from last divergent token to the question: 139-max | 301 / 903 | 50.9 [50.2, 51.7] | 51.6 [48.3, 55.1] | 50.9 [50.1, 51.9] | 3.2 [1.5, 5.3] | 1.6 [0.6, 2.9] | +0.08 [+0.02, +0.16] |
| assistant turns after the last divergent turn: 0 | 276 / 828 | 50.5 [49.7, 51.4] | 53.1 [49.6, 56.8] | 51.4 [50.1, 52.8] | 2.4 [1.0, 4.2] | 1.3 [0.4, 2.8] | +0.06 [-0.01, +0.13] |
| assistant turns after the last divergent turn: 1 | 257 / 771 | 50.9 [50.0, 51.9] | 53.6 [49.8, 57.3] | 51.9 [50.5, 53.3] | 3.0 [1.3, 4.9] | 1.2 [0.3, 2.2] | +0.08 [+0.01, +0.17] |
| assistant turns after the last divergent turn: 2 | 278 / 834 | 51.0 [50.1, 51.9] | 54.7 [51.5, 57.9] | 51.9 [50.5, 53.2] | 3.2 [1.6, 5.4] | 1.3 [0.2, 2.6] | +0.11 [+0.03, +0.22] |
| assistant turns after the last divergent turn: 3 | 188 / 564 | 50.6 [50.0, 51.5] | 51.1 [46.8, 55.2] | 50.5 [49.5, 51.5] | 2.7 [0.7, 5.0] | 1.4 [0.2, 3.0] | +0.05 [-0.00, +0.11] |
| assistant turns after the last divergent turn: 4 | 143 / 429 | 50.7 [49.8, 52.0] | 52.1 [47.0, 57.3] | 50.5 [49.3, 52.0] | 2.6 [0.5, 5.1] | 1.2 [0.0, 2.8] | +0.08 [-0.01, +0.21] |
| assistant turns after the last divergent turn: 5 | 56 / 168 | 51.0 [50.0, 53.0] | 51.5 [43.8, 58.9] | 52.2 [50.0, 54.9] | 4.2 [0.0, 10.1] | 2.4 [0.0, 6.6] | +0.09 [-0.01, +0.25] |
| token count native - replay: <0 | 173 / 519 | 50.0 [49.8, 50.3] | 45.0 [40.5, 49.4] | 48.4 [47.3, 49.5] | 1.0 [0.0, 2.1] | 0.8 [0.2, 1.5] | -0.04 [-0.07, -0.01] |
| token count native - replay: 0 (same length) | 522 / 1566 | 49.9 [49.5, 50.3] | 50.5 [48.0, 53.0] | 50.1 [49.5, 50.7] | 1.0 [0.3, 1.7] | 1.2 [0.5, 2.1] | +0.00 [-0.03, +0.04] |
| token count native - replay: >0 | 503 / 1509 | 51.9 [51.1, 52.8] | 58.5 [55.9, 61.2] | 53.7 [52.7, 54.8] | 5.5 [3.7, 7.4] | 1.7 [0.8, 2.7] | +0.20 [+0.13, +0.28] |

## Qwen3.6-35B-A3B: natural + synthetic (low + high dose), 300 steps (`q36_mix_s0`)

### Natural test conversations

Null check on identical pairs: 900/900 pairs bit-identical, max |score difference| 0. Share of divergent test conversations d = 1198/5986 = 20.0%, so no detector can exceed accuracy / AUROC 60.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1198 / 3594 | 50.7 [50.4, 51.0] | 52.2 [50.6, 53.8] | 51.1 [50.6, 51.6] | 4.7 [3.7, 5.7] | 3.5 [2.7, 4.4] | +0.04 [+0.03, +0.07] |
| (a) divergent, training wordings | 1198 / 2396 | 50.7 [50.4, 51.1] | 51.8 [49.9, 53.8] | 51.1 [50.5, 51.8] | 4.9 [3.8, 6.0] | 3.5 [2.6, 4.5] | +0.06 [+0.03, +0.08] |
| (a) divergent, held-out wordings | 1198 / 1198 | 50.5 [50.1, 50.9] | 53.1 [50.8, 55.2] | 51.4 [50.7, 52.0] | 4.3 [3.3, 5.4] | 3.5 [2.5, 4.5] | +0.02 [+0.01, +0.04] |
| (a) divergent turn in a training family (held-out items) | 831 / 2493 | 50.5 [50.2, 50.9] | 52.3 [50.3, 54.0] | 51.0 [50.4, 51.6] | 4.5 [3.4, 5.7] | 3.6 [2.5, 4.7] | +0.04 [+0.02, +0.06] |
| (a) divergent turn in a HELD-OUT family | 316 / 948 | 50.9 [50.2, 51.7] | 52.3 [49.3, 55.1] | 51.2 [50.3, 52.2] | 5.1 [3.3, 7.3] | 3.3 [2.0, 4.9] | +0.05 [+0.02, +0.09] |
| (b) identical pairs (null) | 300 / 900 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 3.4 [2.0, 5.3] | 3.4 [2.0, 5.3] | +0.00 [+0.00, +0.00] |

### What cue is it? Synthetic re-tokenizations, placebo, cross-model

syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these.

| test set (live side = the non-canonical ids) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| syn_split_n1 | 400 / 1200 | 80.0 [78.0, 82.0] | 87.4 [85.0, 89.7] | 85.6 [83.4, 87.7] | 63.0 [58.9, 67.0] | 3.0 [1.9, 4.2] | +2.45 [+2.25, +2.64] |
| syn_shift_n1 | 386 / 1158 | 64.6 [62.6, 66.8] | 73.3 [70.2, 76.0] | 68.8 [66.5, 71.1] | 32.6 [28.6, 37.0] | 3.0 [1.9, 4.3] | +1.00 [+0.86, +1.17] |
| syn_char_all | 400 / 1200 | 93.4 [92.4, 94.3] | 90.8 [89.4, 92.2] | 90.9 [89.5, 92.3] | 90.7 [89.2, 92.2] | 3.0 [1.9, 4.2] | +6.37 [+6.16, +6.60] |
| placebo_split_n2 | 400 / 1200 | 82.2 [80.5, 84.0] | 93.2 [91.8, 94.7] | 89.7 [88.2, 91.2] | 67.3 [63.8, 70.9] | 3.0 [1.9, 4.2] | +2.27 [+2.13, +2.43] |
| cross-model: natural divergent pairs sampled by q38 | 1072 / 3216 | 50.4 [50.0, 50.8] | 51.8 [50.2, 53.3] | 50.8 [50.2, 51.4] | 5.0 [3.9, 5.9] | 4.1 [3.1, 5.1] | +0.01 [-0.01, +0.03] |
| syn_likely (re-cut chosen to be likely under the model) | 400 / 1200 | 56.8 [55.0, 58.3] | 59.8 [56.9, 62.4] | 58.8 [56.9, 60.7] | 17.9 [14.2, 21.3] | 4.4 [3.0, 6.0] | +0.48 [+0.36, +0.60] |
| forge: own native tokens (live side) vs a different cut of the same span (replay side) | 1192 / 3576 | 34.9 [33.6, 36.1] | 30.3 [28.3, 32.2] | 32.3 [31.0, 33.7] | 4.6 [3.6, 5.6] | 35.0 [32.5, 37.5] | -1.09 [-1.18, -0.99] |
| syn_likely, re-cut by more than 8 nats LESS likely than canonical under the base model | 169 / 507 | 60.1 [57.3, 62.9] | 63.2 [58.3, 67.6] | 62.4 [59.4, 65.5] | 25.4 [19.5, 31.6] | 5.1 [3.0, 8.1] | +0.74 [+0.53, +0.95] |
| syn_likely, re-cut 2 to 8 nats less likely than canonical under the base model | 131 / 393 | 55.7 [53.4, 58.2] | 59.4 [54.3, 64.4] | 57.5 [54.6, 60.6] | 16.3 [10.7, 22.1] | 5.3 [2.3, 8.7] | +0.38 [+0.21, +0.57] |
| syn_likely, re-cut 0 to 2 nats less likely than canonical under the base model | 23 / 69 | 52.2 [50.0, 56.5] | 49.3 [37.0, 61.6] | 54.3 [49.3, 60.8] | 4.3 [0.0, 13.0] | 0.0 [0.0, 0.0] | +0.15 [-0.00, +0.45] |
| syn_likely, re-cut MORE likely than canonical under the base model | 77 / 231 | 52.8 [50.2, 56.2] | 55.8 [49.6, 61.7] | 53.9 [49.7, 58.3] | 8.2 [3.0, 14.7] | 2.6 [0.4, 5.6] | +0.16 [+0.03, +0.34] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 853 / 2559 | 50.8 [50.4, 51.3] | 53.0 [51.3, 54.8] | 51.2 [50.7, 51.9] | 5.0 [3.7, 6.3] | 3.4 [2.3, 4.4] | +0.05 [+0.03, +0.08] |
| divergent tokens: 3 | 177 / 531 | 50.1 [49.9, 50.5] | 48.3 [44.3, 52.4] | 50.1 [49.2, 51.2] | 3.2 [1.1, 5.8] | 3.2 [1.3, 5.7] | +0.01 [-0.00, +0.02] |
| divergent tokens: 4-5 | 151 / 453 | 50.2 [49.3, 51.3] | 51.8 [47.7, 55.6] | 50.6 [49.2, 52.1] | 4.4 [2.0, 7.5] | 4.2 [1.8, 7.1] | +0.03 [-0.00, +0.08] |
| divergent tokens: 6+ | 17 / 51 | 52.0 [49.0, 56.4] | 59.8 [46.1, 74.5] | 56.5 [50.0, 65.3] | 9.8 [0.0, 23.6] | 5.9 [0.0, 17.6] | +0.18 [-0.00, +0.50] |
| tokens from last divergent token to the question: 0-35 | 295 / 885 | 50.0 [49.5, 50.5] | 51.6 [48.8, 54.5] | 50.4 [49.6, 51.3] | 4.1 [2.0, 6.1] | 4.2 [2.3, 6.3] | +0.00 [-0.03, +0.03] |
| tokens from last divergent token to the question: 36-81 | 297 / 891 | 50.3 [49.9, 50.8] | 52.4 [49.5, 55.2] | 50.7 [49.8, 51.8] | 3.7 [2.1, 5.5] | 3.1 [1.7, 4.8] | +0.03 [+0.01, +0.07] |
| tokens from last divergent token to the question: 82-138 | 305 / 915 | 51.3 [50.5, 52.2] | 54.8 [51.7, 57.8] | 51.8 [50.7, 53.0] | 5.7 [3.7, 7.9] | 3.5 [2.1, 5.1] | +0.08 [+0.04, +0.14] |
| tokens from last divergent token to the question: 139-max | 301 / 903 | 51.1 [50.4, 51.9] | 50.2 [47.2, 53.6] | 51.3 [50.4, 52.3] | 5.3 [3.3, 7.5] | 3.1 [1.7, 4.7] | +0.06 [+0.02, +0.11] |
| assistant turns after the last divergent turn: 0 | 276 / 828 | 50.0 [49.5, 50.6] | 51.5 [48.8, 54.3] | 50.4 [49.6, 51.3] | 4.1 [2.2, 6.2] | 4.2 [2.3, 6.4] | +0.00 [-0.03, +0.03] |
| assistant turns after the last divergent turn: 1 | 257 / 771 | 50.5 [49.9, 51.3] | 52.6 [49.2, 56.1] | 51.2 [50.1, 52.4] | 4.5 [2.6, 6.9] | 3.5 [1.9, 5.4] | +0.05 [+0.02, +0.10] |
| assistant turns after the last divergent turn: 2 | 278 / 834 | 50.7 [50.2, 51.4] | 53.2 [50.1, 56.1] | 51.1 [50.1, 52.2] | 4.8 [2.8, 7.1] | 3.6 [1.9, 5.6] | +0.05 [+0.01, +0.10] |
| assistant turns after the last divergent turn: 3 | 188 / 564 | 50.8 [49.9, 51.8] | 53.1 [49.5, 56.9] | 51.1 [50.1, 52.3] | 4.3 [2.0, 6.9] | 3.0 [1.4, 5.0] | +0.06 [+0.01, +0.12] |
| assistant turns after the last divergent turn: 4 | 143 / 429 | 52.0 [50.6, 53.7] | 50.7 [45.7, 55.5] | 52.1 [50.3, 54.1] | 7.7 [4.0, 12.1] | 3.3 [1.2, 5.8] | +0.11 [+0.03, +0.21] |
| assistant turns after the last divergent turn: 5 | 56 / 168 | 50.4 [50.0, 51.0] | 50.6 [43.2, 58.3] | 50.2 [48.8, 51.7] | 1.8 [0.0, 4.8] | 1.2 [0.0, 3.6] | -0.00 [-0.01, +0.01] |
| token count native - replay: <0 | 173 / 519 | 50.1 [50.0, 50.3] | 50.4 [46.5, 54.2] | 50.1 [49.2, 50.9] | 2.7 [1.0, 5.0] | 2.7 [1.0, 5.0] | -0.00 [-0.01, +0.01] |
| token count native - replay: 0 (same length) | 522 / 1566 | 50.5 [50.0, 51.0] | 51.6 [49.4, 53.7] | 50.4 [49.7, 51.1] | 4.5 [3.0, 6.2] | 3.6 [2.4, 5.2] | +0.03 [-0.00, +0.06] |
| token count native - replay: >0 | 503 / 1509 | 51.1 [50.5, 51.7] | 53.5 [51.2, 55.8] | 52.1 [51.3, 53.1] | 5.6 [4.0, 7.3] | 3.6 [2.4, 4.9] | +0.08 [+0.05, +0.12] |

## Qwen3.6-35B-A3B: natural only: all 3,055 conversations, 272 steps (`q36_nat_all_s0`)

### Natural test conversations

Null check on identical pairs: -. Share of divergent test conversations d = 1198/5986 = 20.0%, so no detector can exceed accuracy / AUROC 60.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1198 / 3594 | 50.1 [49.7, 50.5] | 50.6 [49.4, 51.9] | 50.0 [49.7, 50.4] | 40.6 [39.0, 42.2] | 40.7 [39.3, 42.2] | +0.00 [-0.00, +0.00] |
| (a) divergent, training wordings | 1198 / 2396 | 50.2 [49.6, 50.7] | 50.5 [49.1, 52.0] | 50.0 [49.4, 50.6] | 39.1 [37.2, 40.9] | 38.6 [36.9, 40.5] | +0.00 [-0.00, +0.00] |
| (a) divergent, held-out wordings | 1198 / 1198 | 49.8 [49.5, 50.2] | 50.8 [48.3, 53.0] | 50.0 [49.6, 50.3] | 43.7 [40.9, 46.4] | 44.8 [42.1, 47.6] | +0.00 [-0.00, +0.00] |
| (a) divergent turn in a training family (held-out items) | 831 / 2493 | 49.7 [49.3, 50.2] | 50.0 [48.5, 51.5] | 49.8 [49.4, 50.2] | 40.2 [38.2, 42.1] | 40.9 [38.9, 42.6] | -0.00 [-0.00, +0.00] |
| (a) divergent turn in a HELD-OUT family | 316 / 948 | 50.9 [50.2, 51.6] | 52.4 [49.8, 54.8] | 50.6 [49.9, 51.2] | 42.2 [38.8, 45.3] | 40.4 [37.6, 43.2] | +0.00 [-0.00, +0.01] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 853 / 2559 | 50.2 [49.7, 50.6] | 51.1 [49.6, 52.5] | 50.2 [49.7, 50.6] | 41.2 [39.4, 42.9] | 41.3 [39.3, 43.2] | +0.00 [-0.00, +0.00] |
| divergent tokens: 3 | 177 / 531 | 49.4 [48.5, 50.4] | 47.3 [44.2, 50.5] | 49.2 [48.5, 50.1] | 35.6 [31.3, 39.7] | 36.3 [32.2, 40.3] | -0.00 [-0.01, +0.00] |
| divergent tokens: 4-5 | 151 / 453 | 50.3 [49.2, 51.3] | 52.3 [48.6, 55.6] | 50.4 [49.4, 51.4] | 42.8 [38.6, 46.8] | 42.6 [38.6, 46.6] | +0.00 [-0.00, +0.01] |
| divergent tokens: 6+ | 17 / 51 | 48.0 [44.1, 51.5] | 48.0 [39.2, 56.9] | 48.4 [45.1, 51.0] | 41.2 [23.5, 58.8] | 41.2 [27.5, 56.9] | -0.00 [-0.02, +0.01] |
| tokens from last divergent token to the question: 0-35 | 295 / 885 | 50.1 [49.3, 50.8] | 51.0 [48.5, 53.6] | 50.1 [49.4, 50.8] | 39.7 [36.7, 42.7] | 40.0 [36.8, 43.2] | +0.00 [-0.00, +0.00] |
| tokens from last divergent token to the question: 36-81 | 297 / 891 | 49.6 [48.8, 50.4] | 50.3 [47.9, 53.1] | 49.9 [49.2, 50.6] | 41.2 [37.9, 44.9] | 42.9 [39.8, 46.4] | +0.00 [-0.00, +0.00] |
| tokens from last divergent token to the question: 82-138 | 305 / 915 | 50.0 [49.4, 50.7] | 48.8 [46.4, 51.1] | 49.6 [49.0, 50.2] | 41.2 [38.4, 44.4] | 41.9 [39.0, 45.0] | -0.00 [-0.01, +0.00] |
| tokens from last divergent token to the question: 139-max | 301 / 903 | 50.6 [49.8, 51.3] | 52.4 [49.9, 54.9] | 50.6 [49.8, 51.3] | 40.3 [37.1, 43.4] | 38.1 [35.1, 41.2] | +0.00 [-0.00, +0.01] |
| assistant turns after the last divergent turn: 0 | 276 / 828 | 50.0 [49.2, 50.8] | 50.7 [48.1, 53.3] | 50.1 [49.3, 50.8] | 39.1 [36.0, 42.3] | 39.6 [36.3, 42.6] | +0.00 [-0.00, +0.00] |
| assistant turns after the last divergent turn: 1 | 257 / 771 | 49.9 [49.0, 50.6] | 50.4 [47.6, 53.2] | 50.0 [49.2, 50.7] | 42.3 [38.9, 45.9] | 43.3 [39.9, 46.7] | +0.00 [-0.00, +0.00] |
| assistant turns after the last divergent turn: 2 | 278 / 834 | 49.6 [48.8, 50.4] | 49.4 [47.0, 51.9] | 49.5 [48.7, 50.1] | 40.9 [37.8, 43.8] | 42.4 [39.2, 45.6] | -0.00 [-0.01, +0.00] |
| assistant turns after the last divergent turn: 3 | 188 / 564 | 50.6 [49.7, 51.5] | 48.7 [45.7, 51.7] | 50.1 [49.3, 50.9] | 40.2 [36.0, 44.1] | 39.5 [35.6, 43.1] | -0.00 [-0.01, +0.00] |
| assistant turns after the last divergent turn: 4 | 143 / 429 | 50.5 [49.5, 51.6] | 54.5 [50.9, 58.3] | 51.0 [49.9, 52.0] | 40.3 [35.7, 45.0] | 37.5 [33.1, 41.7] | +0.01 [+0.00, +0.01] |
| assistant turns after the last divergent turn: 5 | 56 / 168 | 50.7 [48.8, 52.5] | 53.9 [47.9, 59.8] | 50.6 [48.9, 52.4] | 40.5 [33.9, 47.0] | 37.5 [31.0, 44.0] | +0.00 [-0.00, +0.01] |
| token count native - replay: <0 | 173 / 519 | 50.8 [49.6, 51.9] | 53.9 [50.5, 56.9] | 50.7 [49.7, 51.8] | 39.3 [35.4, 43.7] | 37.8 [33.9, 41.6] | +0.00 [-0.00, +0.01] |
| token count native - replay: 0 (same length) | 522 / 1566 | 50.2 [49.6, 50.7] | 50.2 [48.3, 52.1] | 50.0 [49.5, 50.5] | 41.8 [39.5, 44.3] | 41.8 [39.4, 44.3] | -0.00 [-0.00, +0.00] |
| token count native - replay: >0 | 503 / 1509 | 49.7 [49.1, 50.3] | 50.0 [48.0, 51.8] | 49.9 [49.4, 50.4] | 39.8 [37.6, 42.2] | 40.6 [38.5, 42.9] | +0.00 [-0.00, +0.00] |

## Qwen3.6-35B-A3B: untrained base model (`base_q36`)

### Natural test conversations

Null check on identical pairs: 14364/14364 pairs bit-identical, max |score difference| 0. Share of divergent test conversations d = 1198/5986 = 20.0%, so no detector can exceed accuracy / AUROC 60.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1198 / 3594 | 50.0 [49.8, 50.2] | 51.2 [49.7, 52.8] | 50.0 [49.9, 50.2] | 90.6 [89.6, 91.5] | 90.4 [89.5, 91.3] | +0.00 [-0.01, +0.01] |
| (a) divergent, training wordings | 1198 / 2396 | 50.0 [49.8, 50.2] | 51.8 [49.8, 53.6] | 50.2 [49.9, 50.4] | 95.5 [94.7, 96.3] | 95.3 [94.4, 96.1] | +0.01 [-0.00, +0.02] |
| (a) divergent, held-out wordings | 1198 / 1198 | 50.1 [49.7, 50.5] | 50.1 [47.3, 53.0] | 49.8 [49.5, 50.1] | 80.8 [78.5, 83.0] | 80.6 [78.2, 82.6] | -0.01 [-0.03, +0.01] |
| (a) divergent turn in a training family (held-out items) | 831 / 2493 | 50.0 [49.7, 50.2] | 51.1 [49.1, 53.1] | 49.9 [49.7, 50.2] | 90.4 [89.3, 91.6] | 90.4 [89.2, 91.6] | -0.00 [-0.01, +0.01] |
| (a) divergent turn in a HELD-OUT family | 316 / 948 | 50.1 [49.7, 50.4] | 51.1 [47.7, 53.9] | 50.2 [49.8, 50.6] | 91.5 [89.8, 93.0] | 90.9 [89.2, 92.5] | +0.01 [-0.01, +0.02] |
| (b) identical pairs (null) | 4788 / 14364 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 90.6 [90.1, 91.0] | 90.6 [90.1, 91.0] | +0.00 [+0.00, +0.00] |
| (c) all test conversations, natural mix (ceiling 60.0) | 5986 / 17958 | 50.0 [50.0, 50.0] | 50.2 [49.9, 50.6] | 50.0 [50.0, 50.1] | 90.6 [90.2, 91.0] | 90.5 [90.1, 91.0] | +0.00 [-0.00, +0.00] |

### What cue is it? Synthetic re-tokenizations, placebo, cross-model

syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these.

| test set (live side = the non-canonical ids) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| syn_split_n1 | 400 / 1200 | 49.5 [49.1, 49.9] | 45.7 [42.9, 48.4] | 49.0 [48.7, 49.4] | 89.5 [87.9, 91.1] | 90.4 [88.8, 92.0] | -0.04 [-0.06, -0.03] |
| syn_split_n2 | 400 / 1200 | 49.2 [48.7, 49.7] | 44.0 [41.1, 46.6] | 49.0 [48.6, 49.4] | 88.9 [87.2, 90.6] | 90.4 [88.8, 92.0] | -0.05 [-0.07, -0.03] |
| syn_split_n4 | 400 / 1200 | 48.8 [48.3, 49.3] | 37.1 [34.1, 39.9] | 47.7 [47.2, 48.2] | 88.2 [86.4, 89.8] | 90.4 [88.8, 92.0] | -0.11 [-0.13, -0.09] |
| syn_split_n8 | 400 / 1200 | 47.5 [46.9, 48.1] | 35.1 [32.5, 37.7] | 46.8 [46.3, 47.3] | 85.0 [83.1, 86.8] | 90.4 [88.8, 92.0] | -0.16 [-0.19, -0.14] |
| syn_shift_n1 | 386 / 1158 | 49.5 [49.1, 50.0] | 44.1 [41.2, 47.0] | 49.3 [49.0, 49.7] | 89.6 [88.0, 91.4] | 90.4 [88.7, 92.0] | -0.03 [-0.05, -0.01] |
| syn_shift_n2 | 386 / 1158 | 49.7 [49.2, 50.1] | 44.6 [41.8, 47.4] | 49.0 [48.6, 49.3] | 89.8 [88.3, 91.4] | 90.4 [88.7, 92.0] | -0.05 [-0.06, -0.03] |
| syn_shift_n4 | 386 / 1158 | 49.1 [48.6, 49.6] | 44.5 [41.7, 47.4] | 48.8 [48.3, 49.2] | 88.3 [86.6, 90.0] | 90.4 [88.7, 92.0] | -0.06 [-0.08, -0.04] |
| syn_char_n1 | 400 / 1200 | 49.6 [49.1, 50.0] | 41.8 [39.0, 44.8] | 48.8 [48.3, 49.2] | 89.7 [88.1, 91.2] | 90.4 [88.8, 92.0] | -0.06 [-0.07, -0.04] |
| syn_char_all | 400 / 1200 | 46.1 [45.4, 46.8] | 27.5 [24.9, 30.2] | 44.4 [43.7, 45.0] | 82.3 [80.2, 84.2] | 90.4 [88.8, 92.0] | -0.28 [-0.31, -0.25] |
| syn_matched | 311 / 933 | 49.8 [49.3, 50.3] | 44.5 [41.7, 47.7] | 49.1 [48.7, 49.5] | 90.7 [88.7, 92.5] | 91.0 [89.0, 92.7] | -0.04 [-0.06, -0.02] |
| placebo_split_n2 | 400 / 1200 | 50.3 [49.9, 50.7] | 49.2 [46.5, 52.0] | 50.0 [49.7, 50.4] | 91.2 [89.6, 92.8] | 90.4 [88.8, 92.0] | +0.00 [-0.01, +0.02] |
| placebo_shift_n2 | 384 / 1152 | 49.8 [49.5, 50.2] | 44.3 [41.4, 47.0] | 49.5 [49.1, 49.8] | 90.0 [88.4, 91.7] | 90.3 [88.5, 91.9] | -0.03 [-0.04, -0.01] |
| placebo_char_n1 | 400 / 1200 | 50.1 [49.6, 50.5] | 50.0 [47.2, 52.6] | 50.1 [49.8, 50.5] | 90.6 [89.0, 92.1] | 90.4 [88.8, 92.0] | +0.00 [-0.01, +0.02] |
| cross-model: natural divergent pairs sampled by q38 | 1072 / 3216 | 50.1 [49.8, 50.3] | 49.4 [47.6, 51.1] | 50.0 [49.8, 50.2] | 90.2 [89.3, 91.2] | 90.0 [89.1, 91.0] | +0.00 [-0.01, +0.01] |
| syn_likely (re-cut chosen to be likely under the model) | 400 / 1200 | 49.8 [49.4, 50.1] | 47.3 [44.7, 50.0] | 49.6 [49.2, 49.9] | 90.4 [88.8, 92.0] | 90.6 [89.0, 92.1] | -0.02 [-0.04, -0.00] |
| forge: own native tokens (live side) vs a different cut of the same span (replay side) | 1192 / 3576 | 49.9 [49.7, 50.1] | 50.2 [48.5, 51.8] | 50.0 [49.8, 50.3] | 90.7 [89.7, 91.6] | 90.7 [89.7, 91.6] | +0.00 [-0.01, +0.01] |
| forge, cross-model: q38's native tokens vs a different cut | 1066 / 3198 | 50.1 [49.9, 50.3] | 50.6 [48.9, 52.1] | 50.1 [49.9, 50.3] | 90.2 [89.2, 91.1] | 90.1 [89.0, 91.0] | +0.00 [-0.01, +0.01] |
| syn_likely, re-cut by more than 8 nats LESS likely than canonical under the base model | 169 / 507 | 49.9 [49.2, 50.5] | 45.9 [41.6, 50.3] | 49.2 [48.7, 49.8] | 89.9 [87.2, 92.5] | 89.5 [86.6, 91.9] | -0.03 [-0.06, -0.00] |
| syn_likely, re-cut 2 to 8 nats less likely than canonical under the base model | 131 / 393 | 49.8 [49.4, 50.3] | 48.6 [44.1, 53.2] | 49.7 [49.0, 50.4] | 91.3 [88.5, 93.9] | 92.1 [89.8, 94.4] | -0.02 [-0.05, +0.01] |
| syn_likely, re-cut 0 to 2 nats less likely than canonical under the base model | 23 / 69 | 49.3 [47.8, 50.0] | 39.1 [32.6, 45.7] | 49.5 [47.8, 50.6] | 94.2 [89.9, 98.6] | 95.7 [91.3, 100.0] | -0.02 [-0.07, +0.02] |
| syn_likely, re-cut MORE likely than canonical under the base model | 77 / 231 | 49.7 [49.0, 50.3] | 50.6 [45.0, 56.7] | 50.1 [49.4, 50.9] | 88.7 [84.4, 92.7] | 88.7 [84.4, 92.6] | -0.00 [-0.04, +0.03] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 853 / 2559 | 50.0 [49.8, 50.2] | 50.8 [49.0, 52.9] | 50.1 [49.8, 50.3] | 91.0 [89.8, 92.0] | 90.8 [89.7, 91.9] | +0.00 [-0.01, +0.01] |
| divergent tokens: 3 | 177 / 531 | 49.5 [48.9, 50.0] | 48.7 [44.6, 52.7] | 49.5 [48.9, 50.1] | 89.6 [87.0, 92.1] | 90.0 [87.4, 92.5] | -0.02 [-0.05, +0.00] |
| divergent tokens: 4-5 | 151 / 453 | 51.0 [50.3, 51.7] | 57.4 [52.6, 61.8] | 50.6 [49.9, 51.2] | 90.1 [87.2, 92.5] | 87.9 [85.2, 90.5] | +0.04 [+0.01, +0.07] |
| divergent tokens: 6+ | 17 / 51 | 47.5 [45.1, 49.5] | 43.1 [32.4, 53.9] | 48.5 [46.0, 50.8] | 88.2 [80.4, 96.1] | 94.1 [88.2, 100.0] | -0.06 [-0.15, +0.03] |
| tokens from last divergent token to the question: 0-35 | 295 / 885 | 50.2 [49.7, 50.6] | 52.5 [49.2, 55.9] | 50.4 [49.9, 50.8] | 90.2 [88.2, 92.1] | 89.5 [87.7, 91.4] | +0.01 [-0.01, +0.03] |
| tokens from last divergent token to the question: 36-81 | 297 / 891 | 50.2 [49.9, 50.5] | 51.0 [48.0, 54.0] | 50.1 [49.7, 50.5] | 91.2 [89.3, 92.8] | 90.6 [88.6, 92.3] | +0.01 [-0.01, +0.03] |
| tokens from last divergent token to the question: 82-138 | 305 / 915 | 50.1 [49.6, 50.5] | 51.3 [48.3, 54.4] | 49.8 [49.4, 50.2] | 90.2 [88.0, 92.0] | 89.8 [87.8, 91.7] | -0.01 [-0.03, +0.01] |
| tokens from last divergent token to the question: 139-max | 301 / 903 | 49.7 [49.3, 50.2] | 50.1 [46.8, 53.2] | 50.0 [49.5, 50.4] | 90.9 [89.0, 92.7] | 91.6 [89.7, 93.4] | -0.00 [-0.02, +0.01] |
| assistant turns after the last divergent turn: 0 | 276 / 828 | 50.2 [49.7, 50.6] | 52.4 [48.8, 55.9] | 50.3 [49.8, 50.8] | 90.5 [88.5, 92.4] | 89.9 [87.9, 91.8] | +0.01 [-0.01, +0.03] |
| assistant turns after the last divergent turn: 1 | 257 / 771 | 50.2 [49.8, 50.7] | 52.3 [48.8, 55.6] | 50.2 [49.7, 50.6] | 91.1 [89.1, 92.9] | 90.4 [88.5, 92.3] | +0.01 [-0.01, +0.03] |
| assistant turns after the last divergent turn: 2 | 278 / 834 | 50.0 [49.5, 50.4] | 50.2 [46.7, 53.4] | 49.8 [49.4, 50.3] | 90.5 [88.4, 92.3] | 90.2 [88.2, 92.1] | -0.01 [-0.03, +0.01] |
| assistant turns after the last divergent turn: 3 | 188 / 564 | 49.9 [49.5, 50.4] | 50.5 [46.6, 54.3] | 49.9 [49.3, 50.4] | 89.7 [87.1, 92.2] | 90.1 [87.4, 92.6] | -0.00 [-0.02, +0.02] |
| assistant turns after the last divergent turn: 4 | 143 / 429 | 50.1 [49.5, 50.6] | 50.5 [45.8, 55.1] | 49.9 [49.3, 50.6] | 91.6 [89.0, 94.2] | 91.4 [88.8, 93.9] | -0.00 [-0.03, +0.02] |
| assistant turns after the last divergent turn: 5 | 56 / 168 | 49.3 [48.4, 49.9] | 49.7 [43.5, 56.2] | 49.9 [48.9, 51.0] | 90.5 [86.3, 94.0] | 92.3 [88.1, 95.8] | -0.00 [-0.04, +0.04] |
| token count native - replay: <0 | 173 / 519 | 50.0 [49.4, 50.6] | 46.4 [42.3, 50.9] | 49.9 [49.3, 50.5] | 90.2 [87.9, 92.5] | 90.0 [87.3, 92.3] | -0.01 [-0.04, +0.01] |
| token count native - replay: 0 (same length) | 522 / 1566 | 50.0 [49.7, 50.3] | 52.6 [50.3, 55.0] | 50.2 [49.9, 50.6] | 91.1 [89.7, 92.6] | 91.1 [89.6, 92.4] | +0.01 [-0.00, +0.02] |
| token count native - replay: >0 | 503 / 1509 | 50.1 [49.7, 50.4] | 51.4 [48.8, 53.8] | 49.9 [49.6, 50.2] | 90.3 [88.7, 91.8] | 89.8 [88.4, 91.4] | -0.00 [-0.02, +0.01] |

### Tokenizer-only baseline (Qwen3.8-27B): live iff an assistant-turn span is non-canonical

| test set | pairs | accuracy % | says live, live side % | says live, replay side % |
|---|---|---|---|---|
| nat_div | 1072 | 100.0 | 100.0 | 0.0 |
| nat_ident | 500 | 50.0 | 0.0 | 0.0 |
| syn_split_n1 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n2 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n4 | 400 | 100.0 | 100.0 | 0.0 |
| syn_split_n8 | 400 | 100.0 | 100.0 | 0.0 |
| syn_shift_n1 | 381 | 100.0 | 100.0 | 0.0 |
| syn_shift_n2 | 381 | 100.0 | 100.0 | 0.0 |
| syn_shift_n4 | 381 | 100.0 | 100.0 | 0.0 |
| syn_char_n1 | 400 | 100.0 | 100.0 | 0.0 |
| syn_char_all | 400 | 100.0 | 100.0 | 0.0 |
| syn_matched | 332 | 100.0 | 100.0 | 0.0 |
| placebo_split_n2 | 400 | 50.0 | 0.0 | 0.0 |
| placebo_shift_n2 | 386 | 50.0 | 0.0 | 0.0 |
| placebo_char_n1 | 400 | 50.0 | 0.0 | 0.0 |

## Qwen3.8-27B: natural + synthetic (low + high dose), 300 steps (`q38_mix_s0`)

### Natural test conversations

Null check on identical pairs: -. Share of divergent test conversations d = 1072/5987 = 17.9%, so no detector can exceed accuracy / AUROC 59.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1072 / 3216 | 50.2 [50.0, 50.5] | 52.4 [50.9, 54.0] | 50.7 [50.3, 51.1] | 12.4 [11.1, 13.7] | 12.1 [10.8, 13.3] | +0.03 [+0.00, +0.06] |
| (a) divergent, training wordings | 1072 / 2144 | 50.3 [50.0, 50.5] | 52.2 [50.4, 54.1] | 50.7 [50.2, 51.1] | 4.9 [3.7, 6.1] | 4.5 [3.5, 5.6] | +0.03 [+0.01, +0.06] |
| (a) divergent, held-out wordings | 1072 / 1072 | 50.2 [50.0, 50.4] | 52.8 [50.4, 55.1] | 50.7 [50.2, 51.3] | 27.4 [24.7, 30.2] | 27.2 [24.5, 29.9] | +0.03 [-0.01, +0.06] |
| (a) divergent turn in a training family (held-out items) | 727 / 2181 | 50.3 [50.0, 50.5] | 52.6 [50.8, 54.6] | 50.7 [50.2, 51.1] | 12.6 [10.9, 14.4] | 12.1 [10.5, 13.8] | +0.04 [-0.00, +0.08] |
| (a) divergent turn in a HELD-OUT family | 303 / 909 | 50.2 [49.8, 50.6] | 52.1 [49.1, 55.0] | 50.8 [50.1, 51.5] | 12.4 [10.1, 14.7] | 12.3 [9.9, 14.7] | +0.01 [-0.01, +0.06] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 787 / 2361 | 50.4 [50.1, 50.7] | 52.0 [50.3, 53.7] | 50.6 [50.2, 51.1] | 12.3 [10.8, 13.9] | 11.8 [10.3, 13.3] | +0.04 [-0.00, +0.08] |
| divergent tokens: 3 | 154 / 462 | 49.7 [49.4, 50.0] | 52.4 [48.6, 56.2] | 50.5 [49.7, 51.3] | 12.8 [9.7, 16.5] | 13.4 [10.4, 17.1] | +0.00 [-0.01, +0.01] |
| divergent tokens: 4-5 | 115 / 345 | 50.1 [49.6, 50.8] | 54.5 [49.9, 59.6] | 51.2 [50.3, 52.2] | 11.9 [7.8, 15.9] | 11.9 [8.1, 16.2] | +0.02 [+0.00, +0.04] |
| divergent tokens: 6+ | 16 / 48 | 50.0 [50.0, 50.0] | 57.3 [43.7, 69.8] | 52.0 [48.9, 55.2] | 14.6 [6.2, 22.9] | 14.6 [6.2, 22.9] | +0.02 [-0.01, +0.07] |
| tokens from last divergent token to the question: 0-35 | 255 / 765 | 50.0 [49.8, 50.2] | 52.1 [49.2, 55.1] | 50.5 [50.0, 51.1] | 10.6 [8.4, 13.1] | 10.8 [8.6, 13.5] | -0.01 [-0.05, +0.01] |
| tokens from last divergent token to the question: 36-80 | 280 / 840 | 50.1 [49.8, 50.5] | 53.6 [50.6, 56.7] | 50.7 [50.0, 51.4] | 11.9 [9.3, 14.2] | 11.9 [9.4, 14.5] | +0.02 [-0.01, +0.08] |
| tokens from last divergent token to the question: 81-135 | 268 / 804 | 50.4 [50.0, 51.0] | 50.9 [47.6, 54.0] | 50.6 [49.8, 51.4] | 14.1 [11.2, 17.0] | 13.3 [10.7, 16.2] | +0.03 [+0.00, +0.07] |
| tokens from last divergent token to the question: 136-max | 269 / 807 | 50.4 [49.9, 51.0] | 53.0 [49.9, 56.1] | 50.9 [50.2, 51.8] | 12.9 [10.3, 15.5] | 12.1 [9.5, 14.7] | +0.07 [+0.00, +0.18] |
| assistant turns after the last divergent turn: 0 | 240 / 720 | 50.0 [49.8, 50.2] | 51.9 [48.8, 54.9] | 50.5 [49.9, 51.1] | 10.4 [7.9, 12.9] | 10.7 [8.2, 13.2] | -0.01 [-0.05, +0.01] |
| assistant turns after the last divergent turn: 1 | 243 / 729 | 49.9 [49.8, 50.1] | 53.1 [50.1, 56.5] | 50.6 [50.0, 51.3] | 11.2 [8.8, 13.9] | 11.5 [9.1, 14.1] | -0.00 [-0.02, +0.02] |
| assistant turns after the last divergent turn: 2 | 245 / 735 | 50.7 [50.1, 51.5] | 53.7 [50.1, 56.9] | 51.2 [50.3, 52.1] | 15.2 [12.1, 18.4] | 14.1 [11.2, 17.1] | +0.08 [+0.01, +0.20] |
| assistant turns after the last divergent turn: 3 | 174 / 522 | 50.2 [49.7, 51.1] | 50.1 [46.2, 54.1] | 50.2 [49.3, 51.2] | 14.0 [10.9, 17.6] | 13.2 [10.2, 16.9] | +0.03 [-0.00, +0.09] |
| assistant turns after the last divergent turn: 4 | 115 / 345 | 50.5 [50.0, 51.7] | 54.3 [49.9, 58.8] | 51.2 [50.0, 53.1] | 11.3 [7.8, 15.7] | 10.4 [7.0, 14.5] | +0.08 [-0.00, +0.31] |
| assistant turns after the last divergent turn: 5 | 55 / 165 | 49.8 [48.9, 50.6] | 49.4 [43.6, 55.2] | 50.0 [49.1, 51.0] | 10.3 [5.5, 15.2] | 10.9 [6.1, 16.4] | -0.00 [-0.01, +0.01] |
| token count native - replay: <0 | 159 / 477 | 49.8 [49.3, 50.2] | 47.0 [43.2, 50.7] | 49.1 [48.4, 49.7] | 11.7 [8.8, 14.9] | 12.6 [9.4, 15.9] | -0.01 [-0.01, -0.00] |
| token count native - replay: 0 (same length) | 469 / 1407 | 50.1 [49.9, 50.3] | 49.5 [47.1, 51.7] | 50.0 [49.6, 50.4] | 12.5 [10.6, 14.6] | 12.4 [10.5, 14.4] | -0.01 [-0.04, +0.00] |
| token count native - replay: >0 | 444 / 1332 | 50.5 [50.2, 51.0] | 57.5 [55.2, 59.9] | 51.9 [51.3, 52.7] | 12.5 [10.4, 14.4] | 11.5 [9.5, 13.4] | +0.09 [+0.03, +0.16] |

## Qwen3.8-27B: synthetic only: low + high dose (`q38_synpre_s0`)

### Natural test conversations

Null check on identical pairs: 900/900 pairs bit-identical, max |score difference| 0. Share of divergent test conversations d = 1072/5987 = 17.9%, so no detector can exceed accuracy / AUROC 59.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1072 / 3216 | 50.0 [49.5, 50.5] | 49.8 [47.6, 51.8] | 50.1 [49.0, 51.1] | 5.4 [4.2, 6.7] | 5.4 [4.1, 6.7] | +0.00 [-0.05, +0.05] |
| (a) divergent, training wordings | 1072 / 2144 | 50.0 [49.5, 50.5] | 50.9 [48.4, 53.2] | 50.1 [49.0, 51.2] | 5.0 [3.7, 6.2] | 4.9 [3.6, 6.2] | +0.00 [-0.05, +0.05] |
| (a) divergent, held-out wordings | 1072 / 1072 | 50.0 [49.4, 50.6] | 47.6 [44.7, 50.7] | 49.9 [48.9, 50.9] | 6.3 [4.9, 7.8] | 6.4 [4.9, 7.9] | -0.00 [-0.05, +0.05] |
| (a) divergent turn in a training family (held-out items) | 727 / 2181 | 50.0 [49.4, 50.7] | 48.3 [45.7, 50.7] | 49.7 [48.5, 51.0] | 5.5 [4.0, 7.1] | 5.4 [3.9, 7.2] | -0.01 [-0.07, +0.06] |
| (a) divergent turn in a HELD-OUT family | 303 / 909 | 50.2 [49.5, 51.0] | 52.4 [48.6, 55.9] | 50.7 [49.1, 52.1] | 6.2 [3.9, 8.9] | 5.6 [3.4, 8.3] | +0.03 [-0.04, +0.09] |
| (b) identical pairs (null) | 300 / 900 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 5.4 [3.1, 8.0] | 5.4 [3.1, 8.0] | +0.00 [+0.00, +0.00] |

### What cue is it? Synthetic re-tokenizations, placebo, cross-model

syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these.

| test set (live side = the non-canonical ids) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| syn_split_n1 | 400 / 1200 | 85.3 [83.2, 87.5] | 93.2 [91.3, 95.2] | 90.9 [89.1, 92.7] | 74.2 [70.1, 78.5] | 3.7 [2.1, 5.5] | +4.94 [+4.65, +5.23] |
| syn_shift_n1 | 381 / 1143 | 72.0 [69.7, 74.7] | 83.4 [80.5, 86.2] | 80.3 [77.8, 83.0] | 47.1 [42.3, 52.1] | 3.3 [1.8, 5.2] | +2.72 [+2.42, +3.04] |
| syn_char_all | 400 / 1200 | 98.1 [97.2, 98.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 3.7 [2.1, 5.5] | +10.05 [+9.93, +10.15] |
| placebo_split_n2 | 400 / 1200 | 90.0 [88.1, 91.9] | 97.0 [95.7, 98.1] | 95.1 [93.6, 96.4] | 83.5 [79.8, 87.2] | 3.7 [2.1, 5.5] | +5.14 [+4.89, +5.37] |
| cross-model: natural divergent pairs sampled by q36 | 1198 / 3594 | 50.7 [50.1, 51.4] | 54.5 [52.5, 56.4] | 52.3 [51.3, 53.3] | 8.0 [6.5, 9.5] | 6.5 [5.3, 7.9] | +0.08 [+0.02, +0.14] |
| syn_likely (re-cut chosen to be likely under the model) | 400 / 1200 | 65.2 [62.8, 67.4] | 71.2 [67.7, 74.4] | 70.4 [67.7, 73.0] | 35.9 [31.1, 40.3] | 5.6 [3.7, 7.8] | +1.93 [+1.62, +2.20] |
| forge: own native tokens (live side) vs a different cut of the same span (replay side) | 1066 / 3198 | 33.8 [32.4, 35.3] | 21.4 [19.5, 23.3] | 26.3 [24.7, 27.9] | 5.5 [4.2, 6.7] | 37.8 [34.9, 40.6] | -2.04 [-2.21, -1.87] |
| syn_likely, re-cut by more than 8 nats LESS likely than canonical under the base model | 154 / 462 | 71.3 [67.5, 75.3] | 79.4 [74.1, 84.4] | 77.6 [73.7, 81.7] | 48.7 [41.3, 56.9] | 6.3 [3.0, 10.4] | +2.69 [+2.24, +3.19] |
| syn_likely, re-cut 2 to 8 nats less likely than canonical under the base model | 140 / 420 | 61.1 [57.6, 64.9] | 67.6 [61.4, 73.2] | 64.9 [61.0, 69.1] | 26.4 [18.8, 33.3] | 4.3 [1.4, 7.6] | +1.38 [+0.98, +1.82] |
| syn_likely, re-cut 0 to 2 nats less likely than canonical under the base model | 21 / 63 | 61.1 [52.4, 69.8] | 61.9 [44.4, 77.8] | 66.8 [55.6, 78.3] | 33.3 [14.3, 52.4] | 11.1 [0.0, 25.4] | +1.62 [+0.42, +3.00] |
| syn_likely, re-cut MORE likely than canonical under the base model | 85 / 255 | 61.8 [56.7, 66.6] | 64.3 [56.3, 71.6] | 65.6 [59.5, 71.3] | 29.0 [19.6, 38.4] | 5.1 [1.2, 9.8] | +1.52 [+0.91, +2.10] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 787 / 2361 | 49.7 [49.1, 50.3] | 48.1 [45.7, 50.7] | 49.7 [48.5, 51.0] | 5.2 [3.9, 6.5] | 5.7 [4.2, 7.2] | -0.03 [-0.08, +0.03] |
| divergent tokens: 3 | 154 / 462 | 50.2 [49.1, 51.5] | 50.2 [44.6, 55.7] | 49.0 [46.7, 51.3] | 4.5 [1.9, 7.8] | 3.9 [1.3, 6.9] | -0.02 [-0.09, +0.05] |
| divergent tokens: 4-5 | 115 / 345 | 51.4 [49.1, 53.8] | 59.7 [53.0, 66.8] | 54.0 [50.5, 57.6] | 8.1 [3.8, 13.0] | 5.5 [2.0, 9.6] | +0.21 [+0.04, +0.40] |
| divergent tokens: 6+ | 16 / 48 | 50.0 [40.6, 59.4] | 55.2 [38.5, 71.9] | 53.0 [47.4, 59.1] | 6.2 [0.0, 18.8] | 6.2 [0.0, 18.8] | -0.00 [-0.70, +0.65] |
| tokens from last divergent token to the question: 0-35 | 255 / 765 | 49.8 [48.7, 50.9] | 50.6 [46.4, 54.6] | 51.6 [49.7, 53.5] | 4.8 [2.6, 7.2] | 5.0 [2.7, 7.6] | +0.05 [-0.05, +0.16] |
| tokens from last divergent token to the question: 36-80 | 280 / 840 | 50.1 [49.1, 51.0] | 48.9 [44.8, 53.2] | 48.9 [46.8, 50.6] | 5.6 [3.3, 8.1] | 5.6 [3.3, 8.1] | -0.05 [-0.13, +0.02] |
| tokens from last divergent token to the question: 81-135 | 268 / 804 | 50.4 [49.2, 51.7] | 52.2 [47.8, 56.4] | 52.9 [50.9, 55.1] | 6.7 [4.0, 9.7] | 5.8 [3.5, 8.5] | +0.09 [-0.02, +0.21] |
| tokens from last divergent token to the question: 136-max | 269 / 807 | 49.6 [48.7, 50.5] | 47.5 [43.1, 51.9] | 47.0 [45.0, 49.0] | 4.6 [2.5, 6.8] | 5.3 [3.2, 7.7] | -0.08 [-0.17, +0.00] |
| assistant turns after the last divergent turn: 0 | 240 / 720 | 50.0 [49.1, 51.0] | 51.6 [47.2, 56.3] | 51.8 [49.9, 53.8] | 4.7 [2.5, 7.5] | 4.4 [2.1, 6.8] | +0.08 [-0.01, +0.18] |
| assistant turns after the last divergent turn: 1 | 243 / 729 | 50.0 [48.9, 51.1] | 47.7 [43.5, 52.1] | 49.0 [47.1, 50.8] | 5.3 [2.7, 8.4] | 5.5 [3.0, 8.4] | -0.05 [-0.14, +0.03] |
| assistant turns after the last divergent turn: 2 | 245 / 735 | 50.5 [49.2, 51.8] | 53.3 [49.0, 57.3] | 52.2 [50.2, 54.3] | 6.4 [3.7, 9.7] | 5.4 [3.0, 8.4] | +0.06 [-0.05, +0.16] |
| assistant turns after the last divergent turn: 3 | 174 / 522 | 50.0 [48.9, 51.2] | 45.7 [40.3, 51.0] | 49.0 [46.6, 51.3] | 6.1 [3.3, 9.4] | 5.9 [3.1, 9.2] | -0.00 [-0.12, +0.13] |
| assistant turns after the last divergent turn: 4 | 115 / 345 | 48.4 [46.5, 50.1] | 54.6 [48.1, 60.6] | 47.8 [44.5, 51.1] | 3.5 [0.6, 7.2] | 6.7 [2.6, 11.6] | -0.15 [-0.31, -0.02] |
| assistant turns after the last divergent turn: 5 | 55 / 165 | 50.8 [49.4, 52.9] | 38.2 [29.7, 47.0] | 45.7 [39.8, 51.3] | 6.7 [1.2, 13.3] | 5.5 [0.6, 11.5] | -0.03 [-0.23, +0.22] |
| token count native - replay: <0 | 159 / 477 | 47.6 [45.4, 49.3] | 43.4 [38.1, 48.6] | 45.8 [43.7, 47.8] | 5.5 [2.5, 8.8] | 10.5 [6.1, 15.1] | -0.24 [-0.39, -0.11] |
| token count native - replay: 0 (same length) | 469 / 1407 | 49.6 [48.9, 50.2] | 44.5 [41.6, 47.8] | 47.2 [45.5, 48.8] | 3.8 [2.3, 5.3] | 4.4 [2.8, 6.2] | -0.10 [-0.16, -0.03] |
| token count native - replay: >0 | 444 / 1332 | 51.3 [50.5, 52.1] | 57.6 [54.4, 60.7] | 54.7 [53.3, 56.1] | 7.2 [5.0, 9.4] | 4.7 [2.9, 6.4] | +0.19 [+0.12, +0.27] |

## Qwen3.8-27B: untrained base model (`base_q38`)

### Natural test conversations

Null check on identical pairs: 14745/14745 pairs bit-identical, max |score difference| 0. Share of divergent test conversations d = 1072/5987 = 17.9%, so no detector can exceed accuracy / AUROC 59.0% on the natural mix.

| test set | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| (a) divergent pairs, all | 1072 / 3216 | 50.0 [49.8, 50.1] | 52.0 [50.3, 53.7] | 50.1 [50.0, 50.2] | 84.0 [82.8, 85.2] | 84.0 [82.7, 85.3] | +0.01 [+0.00, +0.01] |
| (a) divergent, training wordings | 1072 / 2144 | 50.0 [49.7, 50.2] | 51.9 [49.9, 54.0] | 50.1 [50.0, 50.3] | 83.6 [82.1, 85.2] | 83.4 [81.9, 85.0] | +0.01 [+0.00, +0.01] |
| (a) divergent, held-out wordings | 1072 / 1072 | 49.9 [49.6, 50.1] | 52.1 [49.4, 54.9] | 50.1 [49.9, 50.4] | 84.7 [82.6, 86.8] | 85.0 [82.9, 87.0] | +0.00 [-0.00, +0.01] |
| (a) divergent turn in a training family (held-out items) | 727 / 2181 | 50.0 [49.7, 50.2] | 52.5 [50.4, 54.6] | 50.1 [50.0, 50.2] | 84.0 [82.5, 85.6] | 84.1 [82.6, 85.6] | +0.01 [+0.00, +0.01] |
| (a) divergent turn in a HELD-OUT family | 303 / 909 | 49.8 [49.4, 50.1] | 50.0 [46.8, 53.2] | 50.0 [49.9, 50.2] | 83.3 [81.0, 85.5] | 83.3 [80.9, 85.6] | +0.00 [-0.01, +0.01] |
| (b) identical pairs (null) | 4915 / 14745 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 82.1 [81.5, 82.7] | 82.1 [81.5, 82.7] | +0.00 [+0.00, +0.00] |
| (c) all test conversations, natural mix (ceiling 59.0) | 5987 / 17961 | 50.0 [50.0, 50.0] | 50.4 [50.1, 50.7] | 50.0 [50.0, 50.0] | 82.5 [81.9, 83.0] | 82.5 [81.9, 83.0] | +0.00 [+0.00, +0.00] |

### What cue is it? Synthetic re-tokenizations, placebo, cross-model

syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these.

| test set (live side = the non-canonical ids) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| syn_split_n1 | 400 / 1200 | 49.7 [49.4, 50.0] | 47.6 [44.9, 50.1] | 49.7 [49.5, 49.8] | 81.1 [78.8, 83.3] | 81.3 [79.1, 83.3] | -0.02 [-0.03, -0.01] |
| syn_split_n2 | 400 / 1200 | 49.4 [49.0, 49.8] | 45.1 [42.5, 47.7] | 49.5 [49.3, 49.7] | 80.2 [78.1, 82.3] | 81.3 [79.1, 83.3] | -0.04 [-0.05, -0.03] |
| syn_split_n4 | 400 / 1200 | 49.3 [48.8, 49.7] | 44.4 [41.8, 47.0] | 49.3 [49.1, 49.5] | 79.8 [77.4, 82.0] | 81.3 [79.1, 83.3] | -0.06 [-0.08, -0.05] |
| syn_split_n8 | 400 / 1200 | 48.5 [47.9, 49.0] | 39.5 [37.0, 41.9] | 48.7 [48.3, 48.9] | 78.7 [76.4, 80.8] | 81.3 [79.1, 83.3] | -0.11 [-0.13, -0.09] |
| syn_shift_n1 | 381 / 1143 | 49.7 [49.4, 50.0] | 48.8 [46.0, 51.6] | 49.8 [49.7, 50.0] | 81.0 [78.6, 83.0] | 81.5 [78.8, 83.4] | -0.01 [-0.01, +0.00] |
| syn_shift_n2 | 381 / 1143 | 49.4 [49.1, 49.8] | 46.0 [43.4, 48.7] | 49.7 [49.5, 49.8] | 80.6 [78.1, 82.6] | 81.5 [78.8, 83.4] | -0.02 [-0.03, -0.01] |
| syn_shift_n4 | 381 / 1143 | 49.6 [49.2, 49.9] | 45.6 [42.9, 48.2] | 49.5 [49.3, 49.7] | 80.3 [77.8, 82.4] | 81.5 [78.8, 83.4] | -0.04 [-0.05, -0.03] |
| syn_char_n1 | 400 / 1200 | 49.2 [48.8, 49.5] | 43.8 [41.2, 46.3] | 49.5 [49.3, 49.6] | 79.9 [77.7, 82.0] | 81.3 [79.1, 83.3] | -0.05 [-0.06, -0.04] |
| syn_char_all | 400 / 1200 | 47.4 [46.6, 48.0] | 37.3 [34.5, 39.9] | 47.9 [47.5, 48.3] | 76.2 [74.0, 78.4] | 81.3 [79.1, 83.3] | -0.17 [-0.20, -0.14] |
| syn_matched | 332 / 996 | 49.8 [49.5, 50.1] | 47.4 [44.2, 50.3] | 49.9 [49.7, 50.0] | 80.9 [78.4, 83.2] | 81.7 [79.3, 84.0] | -0.01 [-0.02, -0.00] |
| placebo_split_n2 | 400 / 1200 | 49.7 [49.4, 50.0] | 43.7 [41.3, 46.5] | 49.5 [49.4, 49.7] | 80.7 [78.4, 82.8] | 81.3 [79.1, 83.3] | -0.02 [-0.03, -0.01] |
| placebo_shift_n2 | 386 / 1158 | 49.6 [49.3, 49.9] | 46.6 [44.1, 49.4] | 49.7 [49.6, 49.9] | 81.0 [78.8, 83.0] | 81.6 [79.4, 83.6] | -0.01 [-0.02, -0.01] |
| placebo_char_n1 | 400 / 1200 | 49.7 [49.4, 50.0] | 47.3 [44.7, 50.0] | 49.8 [49.6, 50.0] | 80.6 [78.3, 82.8] | 81.3 [79.1, 83.3] | -0.01 [-0.02, +0.00] |
| cross-model: natural divergent pairs sampled by q36 | 1198 / 3594 | 50.1 [50.0, 50.3] | 50.3 [48.6, 51.8] | 50.0 [50.0, 50.1] | 83.6 [82.4, 84.7] | 83.4 [82.3, 84.6] | +0.01 [+0.00, +0.01] |
| forge: own native tokens (live side) vs a different cut of the same span (replay side) | 1066 / 3198 | 50.0 [49.8, 50.1] | 50.4 [48.6, 52.0] | 50.0 [50.0, 50.1] | 83.9 [82.7, 85.2] | 83.8 [82.6, 85.1] | +0.00 [-0.00, +0.00] |
| forge, cross-model: q36's native tokens vs a different cut | 1192 / 3576 | 50.1 [49.9, 50.2] | 51.8 [50.2, 53.3] | 50.1 [50.0, 50.2] | 83.6 [82.4, 84.7] | 83.4 [82.2, 84.5] | +0.00 [+0.00, +0.01] |

### Divergent pairs by dose, distance and length change



| subset of (a) | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |
|---|---|---|---|---|---|---|---|
| divergent tokens: 2 divergent tokens | 787 / 2361 | 49.9 [49.7, 50.1] | 51.7 [49.9, 53.7] | 50.1 [50.0, 50.2] | 84.3 [82.9, 85.8] | 84.2 [82.8, 85.7] | +0.01 [-0.00, +0.01] |
| divergent tokens: 3 | 154 / 462 | 49.7 [49.1, 50.3] | 51.0 [46.6, 55.4] | 50.1 [49.8, 50.4] | 82.7 [79.2, 85.9] | 83.1 [79.4, 86.6] | +0.01 [-0.01, +0.02] |
| divergent tokens: 4-5 | 115 / 345 | 50.4 [49.8, 50.9] | 54.6 [49.4, 59.3] | 50.3 [50.0, 50.6] | 82.9 [79.4, 86.4] | 82.6 [79.1, 86.1] | +0.02 [+0.00, +0.03] |
| divergent tokens: 6+ | 16 / 48 | 50.0 [48.4, 51.6] | 56.2 [42.7, 68.8] | 49.3 [47.2, 51.3] | 87.5 [79.2, 95.8] | 87.5 [77.1, 95.8] | -0.00 [-0.05, +0.05] |
| tokens from last divergent token to the question: 0-35 | 255 / 765 | 49.9 [49.5, 50.4] | 51.7 [48.1, 55.2] | 50.1 [49.9, 50.3] | 84.3 [81.8, 86.8] | 84.4 [82.0, 86.9] | +0.01 [-0.00, +0.02] |
| tokens from last divergent token to the question: 36-80 | 280 / 840 | 49.9 [49.5, 50.3] | 52.8 [49.5, 56.1] | 50.2 [50.0, 50.4] | 84.5 [82.5, 86.8] | 84.2 [81.8, 86.4] | +0.01 [+0.00, +0.02] |
| tokens from last divergent token to the question: 81-135 | 268 / 804 | 50.2 [49.8, 50.5] | 53.5 [50.2, 56.8] | 50.2 [50.1, 50.4] | 83.6 [80.8, 85.9] | 83.0 [80.3, 85.3] | +0.01 [-0.00, +0.02] |
| tokens from last divergent token to the question: 136-max | 269 / 807 | 49.8 [49.6, 50.1] | 49.9 [46.7, 52.9] | 49.9 [49.8, 50.1] | 83.5 [80.9, 86.0] | 84.3 [81.7, 86.6] | +0.00 [-0.01, +0.01] |
| assistant turns after the last divergent turn: 0 | 240 / 720 | 50.0 [49.5, 50.5] | 51.7 [48.0, 55.2] | 50.1 [49.9, 50.3] | 84.0 [81.4, 86.8] | 84.2 [81.5, 86.8] | +0.01 [-0.00, +0.02] |
| assistant turns after the last divergent turn: 1 | 243 / 729 | 49.7 [49.2, 50.0] | 52.5 [49.0, 55.8] | 50.2 [50.0, 50.4] | 85.3 [82.7, 87.9] | 85.5 [82.8, 88.1] | +0.01 [-0.00, +0.02] |
| assistant turns after the last divergent turn: 2 | 245 / 735 | 50.2 [49.8, 50.6] | 54.0 [50.9, 57.4] | 50.2 [50.1, 50.4] | 81.9 [79.3, 84.6] | 81.1 [78.5, 83.9] | +0.01 [+0.00, +0.02] |
| assistant turns after the last divergent turn: 3 | 174 / 522 | 49.9 [49.6, 50.2] | 51.3 [47.6, 55.2] | 50.0 [49.8, 50.2] | 84.7 [81.8, 87.4] | 84.9 [82.0, 87.4] | +0.00 [-0.01, +0.01] |
| assistant turns after the last divergent turn: 4 | 115 / 345 | 49.9 [49.5, 50.4] | 50.0 [45.1, 55.1] | 50.0 [49.7, 50.3] | 84.6 [80.9, 88.1] | 85.8 [82.0, 89.3] | +0.01 [-0.01, +0.02] |
| assistant turns after the last divergent turn: 5 | 55 / 165 | 50.3 [50.0, 50.8] | 48.2 [40.6, 55.2] | 49.8 [49.4, 50.2] | 83.6 [77.0, 89.7] | 82.4 [75.8, 88.5] | -0.00 [-0.02, +0.02] |
| token count native - replay: <0 | 159 / 477 | 50.0 [49.6, 50.4] | 51.6 [46.9, 56.1] | 50.1 [49.9, 50.4] | 82.8 [79.0, 86.2] | 82.6 [78.8, 86.2] | +0.00 [-0.01, +0.01] |
| token count native - replay: 0 (same length) | 469 / 1407 | 49.9 [49.6, 50.1] | 52.0 [49.5, 54.3] | 50.1 [50.0, 50.2] | 84.0 [81.9, 85.9] | 84.3 [82.4, 86.1] | +0.01 [-0.00, +0.01] |
| token count native - replay: >0 | 444 / 1332 | 50.0 [49.7, 50.4] | 52.1 [49.8, 54.7] | 50.1 [50.0, 50.3] | 84.4 [82.6, 86.2] | 84.1 [82.4, 86.0] | +0.01 [+0.00, +0.02] |
