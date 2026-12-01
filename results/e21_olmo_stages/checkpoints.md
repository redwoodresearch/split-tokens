# E21 checkpoints

Resolved against the Hugging Face API on 2026-12-01 by `experiments/e21_ckpts.py`. `tier` F = full protocol, L = lite protocol. `x` = optimiser steps inside the stage.

## Olmo 3 7B Think (`o3-7b-think`, A100-80GB)

| key | stage | x | repo | revision | commit | GB | tier | note |
|---|---|---|---|---|---|---|---|---|
| o3-7b-pre | pretrain |  | allenai/Olmo-3-1025-7B | stage1-step1413814 | 373bad25002f | 14.6 | F | end of stage 1 (5.93T tokens) |
| o3-7b-mid | midtrain |  | allenai/Olmo-3-1025-7B | stage2-step47684 | c3c800dc900f | 14.6 | F | end of stage 2 (100B tokens) |
| o3-7b-base | longctx |  | allenai/Olmo-3-1025-7B | main | a81bae42db39 | 14.6 | F | end of stage 3 = stage3-step11921 (same weights) |
| o3-7b-think-sft-1000 | sft | 1000 | allenai/Olmo-3-7B-Think-SFT | step1000 | 9a45447cd55e | 14.6 | L |  |
| o3-7b-think-sft-4000 | sft | 4000 | allenai/Olmo-3-7B-Think-SFT | step4000 | ce7607fb4683 | 14.6 | L |  |
| o3-7b-think-sft-12000 | sft | 12000 | allenai/Olmo-3-7B-Think-SFT | step12000 | 42dc66d51618 | 14.6 | L |  |
| o3-7b-think-sft-30000 | sft | 30000 | allenai/Olmo-3-7B-Think-SFT | step30000 | 19fcca2e0cba | 14.6 | L |  |
| o3-7b-think-sft | sft |  | allenai/Olmo-3-7B-Think-SFT | main | 6ff857587e04 | 14.6 | F | released SFT model (after step 43000) |
| o3-7b-think-dpo | dpo |  | allenai/Olmo-3-7B-Think-DPO | main | 7b18bf927b43 | 14.6 | F |  |
| o3-7b-think-rl-100 | rl | 100 | allenai/Olmo-3-7B-Think | step_0100 | 0999040b167a | 14.6 | L |  |
| o3-7b-think-rl-200 | rl | 200 | allenai/Olmo-3-7B-Think | step_0200 | ae7e8a52d738 | 14.6 | L |  |
| o3-7b-think-rl-400 | rl | 400 | allenai/Olmo-3-7B-Think | step_0400 | 2837bab1bb6f | 14.6 | L |  |
| o3-7b-think-rl-600 | rl | 600 | allenai/Olmo-3-7B-Think | step_0600 | e3d6efd77987 | 14.6 | L |  |
| o3-7b-think-rl-800 | rl | 800 | allenai/Olmo-3-7B-Think | step_0800 | 3839af72e48e | 14.6 | L |  |
| o3-7b-think-rl-1000 | rl | 1000 | allenai/Olmo-3-7B-Think | step_1000 | 4a3b0ac613cb | 14.6 | L |  |
| o3-7b-think-rl-1200 | rl | 1200 | allenai/Olmo-3-7B-Think | step_1200 | fcde223b5665 | 14.6 | L |  |
| o3-7b-think-rl-1375 | rl | 1375 | allenai/Olmo-3-7B-Think | step_1375 | 031240693eb3 | 14.6 | L |  |
| o3-7b-think-rl-final | rl | 1400 | allenai/Olmo-3-7B-Think | main | d97e442d7cc6 | 14.6 | F | released model (1,400 steps per the paper) |

## Olmo 3 7B Instruct (`o3-7b-instruct`, A100-80GB)

| key | stage | x | repo | revision | commit | GB | tier | note |
|---|---|---|---|---|---|---|---|---|
| o3-7b-inst-sft | sft |  | allenai/Olmo-3-7B-Instruct-SFT | main | e1452fc572d5 | 14.6 | F |  |
| o3-7b-inst-dpo | dpo |  | allenai/Olmo-3-7B-Instruct-DPO | main | b33130b7de49 | 14.6 | F |  |
| o3-7b-inst-rl-100 | rl | 100 | allenai/Olmo-3-7B-Instruct | step_100 | b705ea628af0 | 14.6 | L |  |
| o3-7b-inst-rl-200 | rl | 200 | allenai/Olmo-3-7B-Instruct | step_200 | 71e18f5221e2 | 14.6 | L |  |
| o3-7b-inst-rl-300 | rl | 300 | allenai/Olmo-3-7B-Instruct | step_300 | aa8dffc0678e | 14.6 | L |  |
| o3-7b-inst-rl-400 | rl | 400 | allenai/Olmo-3-7B-Instruct | step_400 | 2c2cf7cefa23 | 14.6 | L |  |
| o3-7b-inst-rl-final | rl | 450 | allenai/Olmo-3-7B-Instruct | main | 6e5971d9eba4 | 14.6 | F | released model (450 steps per the paper) |

Starts from: o3-7b-base, o3-7b-think-sft (listed under the Think line).

## Olmo 3.1 7B RL-Zero (math) (`o3-7b-rlzero`, A100-80GB)

| key | stage | x | repo | revision | commit | GB | tier | note |
|---|---|---|---|---|---|---|---|---|
| o3-7b-rlzero-200 | rl | 200 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_0200 | d260e9eb7e8e | 14.6 | L |  |
| o3-7b-rlzero-400 | rl | 400 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_0400 | 897c0ce4b2e3 | 14.6 | L |  |
| o3-7b-rlzero-800 | rl | 800 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_0800 | 8ccd1803355e | 14.6 | L |  |
| o3-7b-rlzero-1200 | rl | 1200 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_1200 | 9d22446b47cf | 14.6 | L |  |
| o3-7b-rlzero-1600 | rl | 1600 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_1600 | b3e3920ee1e9 | 14.6 | L |  |
| o3-7b-rlzero-2000 | rl | 2000 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_2000 | 7189b2d91c29 | 14.6 | L |  |
| o3-7b-rlzero-2400 | rl | 2400 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_2400 | b771c75d5ef7 | 14.6 | L |  |
| o3-7b-rlzero-final | rl | 2800 | allenai/Olmo-3.1-7B-RL-Zero-Math | main | 364820b002fc | 14.6 | F | released model = step_2800 (same weights) |

Starts from: o3-7b-base (listed under the Think line).

## OLMo 2 13B Instruct (`o2-13b`, A100-80GB)

| key | stage | x | repo | revision | commit | GB | tier | note |
|---|---|---|---|---|---|---|---|---|
| o2-13b-pre | pretrain |  | allenai/OLMo-2-1124-13B | stage1-step596057-tokens5001B | 08d2aca2e28a | 54.9 | F | end of stage 1 |
| o2-13b-base | midtrain |  | allenai/OLMo-2-1124-13B | main | 3fefddc1bf18 | 54.9 | F | stage 2: soup of 4 runs; float32 on the Hub |
| o2-13b-sft | sft |  | allenai/OLMo-2-1124-13B-SFT | main | b7ec47ed94f3 | 27.4 | F | pickled shards only |
| o2-13b-dpo | dpo |  | allenai/OLMo-2-1124-13B-DPO | main | 97a7f33fc8b4 | 27.4 | F |  |
| o2-13b-rl1-240 | rl1 | 240 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | step_240 | b542d0a91826 | 27.4 | L |  |
| o2-13b-rl1-final | rl1 | 480 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | main | 324c0d1cca33 | 27.4 | F | release = step_480 (same weights) |
| o2-13b-rl1-780 | rl1 | 780 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | step_780 | aa4928e3b9d8 | 27.4 | L | past the release |
| o2-13b-rl2-60 | rl2 | 60 | allenai/OLMo-2-1124-13B-Instruct-RLVR2 | step_60 | 737f2b007a1a | 27.4 | L |  |
| o2-13b-rl2-final | rl2 | 180 | allenai/OLMo-2-1124-13B-Instruct-RLVR2 | main | 8a35571aa508 | 27.4 | F | release = step_180 (same weights) |
| o2-13b-rl2-780 | rl2 | 780 | allenai/OLMo-2-1124-13B-Instruct-RLVR2 | step_780 | 10fcca8035d0 | 27.4 | L | past the release |
| o2-13b-rl3-180 | rl3 | 180 | allenai/OLMo-2-1124-13B-Instruct | step_180 | 2ad8e92d3dc2 | 27.4 | L |  |
| o2-13b-rl3-final | rl3 | 360 | allenai/OLMo-2-1124-13B-Instruct | main | 3a5c85baefbb | 27.4 | F | released model = step_360 (same weights) |
| o2-13b-rl3-780 | rl3 | 780 | allenai/OLMo-2-1124-13B-Instruct | step_780 | d064cb9fc5d0 | 27.4 | L | past the release |

## Olmo 3 / 3.1 32B Think (`o3-32b-think`, H200)

| key | stage | x | repo | revision | commit | GB | tier | note |
|---|---|---|---|---|---|---|---|---|
| o3-32b-base | longctx |  | allenai/Olmo-3-1125-32B | main | c2b61dae89a1 | 64.5 | F | end of stage 3 (merged) |
| o3-32b-think-sft | sft |  | allenai/Olmo-3-32B-Think-SFT | main | a6d7f3cf497c | 64.5 | F |  |
| o3-32b-think-dpo | dpo |  | allenai/Olmo-3-32B-Think-DPO | main | 97604023f260 | 64.5 | F |  |
| o3-32b-think-rl-250 | rl | 250 | allenai/Olmo-3.1-32B-Think | step_0250 | 5c349dde8eae | 64.5 | L |  |
| o3-32b-think-rl-500 | rl | 500 | allenai/Olmo-3.1-32B-Think | step_0500 | 5bc710ab2c38 | 64.5 | L |  |
| o3-32b-think-rl-750 | rl | 750 | allenai/Olmo-3-32B-Think | main | f2edda15216e | 64.5 | F | Olmo 3 32B Think release = step 750 |
| o3-32b-think-rl-1000 | rl | 1000 | allenai/Olmo-3.1-32B-Think | step_1000 | 36d0122d8003 | 64.5 | L |  |
| o3-32b-think-rl-1500 | rl | 1500 | allenai/Olmo-3.1-32B-Think | step_1500 | eba857301a33 | 64.5 | L |  |
| o3-32b-think-rl-2000 | rl | 2000 | allenai/Olmo-3.1-32B-Think | step_2000 | 89552b16199d | 64.5 | L |  |
| o3-32b-think-rl-final | rl | 2300 | allenai/Olmo-3.1-32B-Think | main | 97ade57a9cc5 | 64.5 | F | Olmo 3.1 32B Think release = step 2300 |
