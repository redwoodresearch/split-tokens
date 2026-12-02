# E25 checkpoints

Resolved against the Hugging Face API by `experiments/e25_ckpts.py` (rule in its docstring and in `notes/e25_design.md`). These are public revisions of Ai2's OLMo models, not our training outputs. `source`: E21 = also scored in E21 (same commit), E24 = scored in E24 and reused, new = added here. `step` = optimiser steps inside the stage (empty: not published). One table per stage of each chain, from the checkpoint the stage started from to its published end.

## Olmo 3 7B Think: mid-training

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-pre (start) | 0 | allenai/Olmo-3-1025-7B | stage1-step1413814 | 373bad25002f | 14.6 | E24 = o3-7b-s1413814 | end of stage 1 (5.93T tokens) |
| o3-7b-mid-1000 | 1000 | allenai/Olmo-3-1025-7B | stage2-step1000 | 2079c9080d94 | 14.6 | new |  |
| o3-7b-mid-2000 | 2000 | allenai/Olmo-3-1025-7B | stage2-step2000 | 496e5c89b022 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-3000 | 3000 | allenai/Olmo-3-1025-7B | stage2-step3000 | 690e5145c272 | 14.6 | new |  |
| o3-7b-mid-4000 | 4000 | allenai/Olmo-3-1025-7B | stage2-step4000 | 615d4d21c206 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-7000 | 7000 | allenai/Olmo-3-1025-7B | stage2-step7000 | 90e363054e78 | 14.6 | new |  |
| o3-7b-mid-8000 | 8000 | allenai/Olmo-3-1025-7B | stage2-step8000 | ea2a7ee25450 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-12000 | 12000 | allenai/Olmo-3-1025-7B | stage2-step12000 | 93c6aad14fc2 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-16000 | 16000 | allenai/Olmo-3-1025-7B | stage2-step16000 | 4c28151181a3 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-18000 | 18000 | allenai/Olmo-3-1025-7B | stage2-step18000 | 67989caf1268 | 14.6 | new |  |
| o3-7b-mid-20000 | 20000 | allenai/Olmo-3-1025-7B | stage2-step20000 | ca7496b6af0a | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-24000 | 24000 | allenai/Olmo-3-1025-7B | stage2-step24000 | d62193434ff6 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-28000 | 28000 | allenai/Olmo-3-1025-7B | stage2-step28000 | 23c963157270 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-32000 | 32000 | allenai/Olmo-3-1025-7B | stage2-step32000 | 960f0ebf78fd | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-36000 | 36000 | allenai/Olmo-3-1025-7B | stage2-step36000 | 2fd6fe51318f | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-40000 | 40000 | allenai/Olmo-3-1025-7B | stage2-step40000 | 096d09522af7 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid-44000 | 44000 | allenai/Olmo-3-1025-7B | stage2-step44000 | abdc827dce11 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-mid (end of stage) | 47684 | allenai/Olmo-3-1025-7B | stage2-step47684 | c3c800dc900f | 14.6 | E21 | end of stage 2 (100B tokens) |

## Olmo 3 7B Think: long-context stage

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-mid (start) | 0 | allenai/Olmo-3-1025-7B | stage2-step47684 | c3c800dc900f | 14.6 | E21 | end of stage 2 (100B tokens) |
| o3-7b-long-1000 | 1000 | allenai/Olmo-3-1025-7B | stage3-step1000 | 446ae231fa09 | 14.6 | new |  |
| o3-7b-long-2000 | 2000 | allenai/Olmo-3-1025-7B | stage3-step2000 | 1726466e7067 | 14.6 | new |  |
| o3-7b-long-3000 | 3000 | allenai/Olmo-3-1025-7B | stage3-step3000 | 3f4bed688110 | 14.6 | new |  |
| o3-7b-long-4000 | 4000 | allenai/Olmo-3-1025-7B | stage3-step4000 | 3d6012b82a60 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-long-6000 | 6000 | allenai/Olmo-3-1025-7B | stage3-step6000 | 615fc46713b7 | 14.6 | new |  |
| o3-7b-long-8000 | 8000 | allenai/Olmo-3-1025-7B | stage3-step8000 | 271dfb72465b | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-long-10000 | 10000 | allenai/Olmo-3-1025-7B | stage3-step10000 | 72a2a53b7fd4 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-base (end of stage) | 11921 | allenai/Olmo-3-1025-7B | main | a81bae42db39 | 14.6 | E21 | end of stage 3 = stage3-step11921 (same weights) |

## Olmo 3 7B Think: instruction tuning (SFT) (released after step 43,000; its own step count is not published)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-base (start) | 0 | allenai/Olmo-3-1025-7B | main | a81bae42db39 | 14.6 | E21 | end of stage 3 = stage3-step11921 (same weights) |
| o3-7b-think-sft-1000 | 1000 | allenai/Olmo-3-7B-Think-SFT | step1000 | 9a45447cd55e | 14.6 | E21 |  |
| o3-7b-think-sft-2000 | 2000 | allenai/Olmo-3-7B-Think-SFT | step2000 | 53356091dd97 | 14.6 | new |  |
| o3-7b-think-sft-4000 | 4000 | allenai/Olmo-3-7B-Think-SFT | step4000 | ce7607fb4683 | 14.6 | E21 |  |
| o3-7b-think-sft-7000 | 7000 | allenai/Olmo-3-7B-Think-SFT | step7000 | a0d788f0a70c | 14.6 | new |  |
| o3-7b-think-sft-8000 | 8000 | allenai/Olmo-3-7B-Think-SFT | step8000 | d49b6b4b0a14 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-sft-12000 | 12000 | allenai/Olmo-3-7B-Think-SFT | step12000 | 42dc66d51618 | 14.6 | E21 |  |
| o3-7b-think-sft-16000 | 16000 | allenai/Olmo-3-7B-Think-SFT | step16000 | 9769e669e2e6 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-sft-19000 | 19000 | allenai/Olmo-3-7B-Think-SFT | step19000 | 343b8cb34689 | 14.6 | new |  |
| o3-7b-think-sft-20000 | 20000 | allenai/Olmo-3-7B-Think-SFT | step20000 | e3d65b088133 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-sft-24000 | 24000 | allenai/Olmo-3-7B-Think-SFT | step24000 | a72510a78a47 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-sft-28000 | 28000 | allenai/Olmo-3-7B-Think-SFT | step28000 | da8ec198c5ed | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-sft-30000 | 30000 | allenai/Olmo-3-7B-Think-SFT | step30000 | 19fcca2e0cba | 14.6 | E21 |  |
| o3-7b-think-sft-32000 | 32000 | allenai/Olmo-3-7B-Think-SFT | step32000 | 218fce2cc31c | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-sft-36000 | 36000 | allenai/Olmo-3-7B-Think-SFT | step36000 | f42119a12d5b | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-sft-40000 | 40000 | allenai/Olmo-3-7B-Think-SFT | step40000 | ddc2844045f7 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-sft-43000 | 43000 | allenai/Olmo-3-7B-Think-SFT | step43000 | aaf125a44bae | 14.6 | new |  |
| o3-7b-think-sft (end of stage) |  | allenai/Olmo-3-7B-Think-SFT | main | 6ff857587e04 | 14.6 | E21 | released SFT model (after step 43000) |

## Olmo 3 7B Think: preference tuning (DPO)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-think-sft (start) | 0 | allenai/Olmo-3-7B-Think-SFT | main | 6ff857587e04 | 14.6 | E21 | released SFT model (after step 43000) |
| o3-7b-think-dpo (end of stage) |  | allenai/Olmo-3-7B-Think-DPO | main | 7b18bf927b43 | 14.6 | E21 |  |

## Olmo 3 7B Think: RL

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-think-dpo (start) | 0 | allenai/Olmo-3-7B-Think-DPO | main | 7b18bf927b43 | 14.6 | E21 |  |
| o3-7b-think-rl-25 | 25 | allenai/Olmo-3-7B-Think | step_0025 | 817b9d38d9cf | 14.6 | new |  |
| o3-7b-think-rl-50 | 50 | allenai/Olmo-3-7B-Think | step_0050 | f5d9a95eadbf | 14.6 | new |  |
| o3-7b-think-rl-100 | 100 | allenai/Olmo-3-7B-Think | step_0100 | 0999040b167a | 14.6 | E21 |  |
| o3-7b-think-rl-200 | 200 | allenai/Olmo-3-7B-Think | step_0200 | ae7e8a52d738 | 14.6 | E21 |  |
| o3-7b-think-rl-300 | 300 | allenai/Olmo-3-7B-Think | step_0300 | aebb789111d1 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-rl-400 | 400 | allenai/Olmo-3-7B-Think | step_0400 | 2837bab1bb6f | 14.6 | E21 |  |
| o3-7b-think-rl-500 | 500 | allenai/Olmo-3-7B-Think | step_0500 | 9b90e9b32d24 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-rl-600 | 600 | allenai/Olmo-3-7B-Think | step_0600 | e3d6efd77987 | 14.6 | E21 |  |
| o3-7b-think-rl-700 | 700 | allenai/Olmo-3-7B-Think | step_0700 | d8d03802a525 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-rl-800 | 800 | allenai/Olmo-3-7B-Think | step_0800 | 3839af72e48e | 14.6 | E21 |  |
| o3-7b-think-rl-900 | 900 | allenai/Olmo-3-7B-Think | step_0900 | 4d9a788cbc65 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-rl-1000 | 1000 | allenai/Olmo-3-7B-Think | step_1000 | 4a3b0ac613cb | 14.6 | E21 |  |
| o3-7b-think-rl-1100 | 1100 | allenai/Olmo-3-7B-Think | step_1100 | f9903ff99bf6 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-rl-1200 | 1200 | allenai/Olmo-3-7B-Think | step_1200 | fcde223b5665 | 14.6 | E21 |  |
| o3-7b-think-rl-1300 | 1300 | allenai/Olmo-3-7B-Think | step_1300 | 553dd56a26c5 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-think-rl-1375 | 1375 | allenai/Olmo-3-7B-Think | step_1375 | 031240693eb3 | 14.6 | E21 |  |
| o3-7b-think-rl-final (end of stage) | 1400 | allenai/Olmo-3-7B-Think | main | d97e442d7cc6 | 14.6 | E21 | released model (1,400 steps per the paper) |

## Olmo 3 7B Instruct: instruction tuning (SFT) (starts from the Olmo 3 7B Think SFT model)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-think-sft (start) | 0 | allenai/Olmo-3-7B-Think-SFT | main | 6ff857587e04 | 14.6 | E21 | released SFT model (after step 43000) |
| o3-7b-inst-sft (end of stage) |  | allenai/Olmo-3-7B-Instruct-SFT | main | e1452fc572d5 | 14.6 | E21 |  |

## Olmo 3 7B Instruct: preference tuning (DPO)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-inst-sft (start) | 0 | allenai/Olmo-3-7B-Instruct-SFT | main | e1452fc572d5 | 14.6 | E21 |  |
| o3-7b-inst-dpo (end of stage) |  | allenai/Olmo-3-7B-Instruct-DPO | main | b33130b7de49 | 14.6 | E21 |  |

## Olmo 3 7B Instruct: RL

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-inst-dpo (start) | 0 | allenai/Olmo-3-7B-Instruct-DPO | main | b33130b7de49 | 14.6 | E21 |  |
| o3-7b-inst-rl-100 | 100 | allenai/Olmo-3-7B-Instruct | step_100 | b705ea628af0 | 14.6 | E21 |  |
| o3-7b-inst-rl-200 | 200 | allenai/Olmo-3-7B-Instruct | step_200 | 71e18f5221e2 | 14.6 | E21 |  |
| o3-7b-inst-rl-300 | 300 | allenai/Olmo-3-7B-Instruct | step_300 | aa8dffc0678e | 14.6 | E21 |  |
| o3-7b-inst-rl-400 | 400 | allenai/Olmo-3-7B-Instruct | step_400 | 2c2cf7cefa23 | 14.6 | E21 |  |
| o3-7b-inst-rl-final (end of stage) | 450 | allenai/Olmo-3-7B-Instruct | main | 6e5971d9eba4 | 14.6 | E21 | released model (450 steps per the paper) |

## Olmo 3.1 7B RL-Zero (math): RL (RL straight from the base model, math only)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-7b-base (start) | 0 | allenai/Olmo-3-1025-7B | main | a81bae42db39 | 14.6 | E21 | end of stage 3 = stage3-step11921 (same weights) |
| o3-7b-rlzero-200 | 200 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_0200 | d260e9eb7e8e | 14.6 | E21 |  |
| o3-7b-rlzero-400 | 400 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_0400 | 897c0ce4b2e3 | 14.6 | E21 |  |
| o3-7b-rlzero-600 | 600 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_0600 | b39b392808a4 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-rlzero-800 | 800 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_0800 | 8ccd1803355e | 14.6 | E21 |  |
| o3-7b-rlzero-1000 | 1000 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_1000 | f5a6e15fc890 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-rlzero-1200 | 1200 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_1200 | 9d22446b47cf | 14.6 | E21 |  |
| o3-7b-rlzero-1400 | 1400 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_1400 | db33e762c19f | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-rlzero-1600 | 1600 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_1600 | b3e3920ee1e9 | 14.6 | E21 |  |
| o3-7b-rlzero-1800 | 1800 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_1800 | 5a7d3bfcd222 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-rlzero-2000 | 2000 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_2000 | 7189b2d91c29 | 14.6 | E21 |  |
| o3-7b-rlzero-2200 | 2200 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_2200 | c5520df3fd83 | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-rlzero-2400 | 2400 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_2400 | b771c75d5ef7 | 14.6 | E21 |  |
| o3-7b-rlzero-2600 | 2600 | allenai/Olmo-3.1-7B-RL-Zero-Math | step_2600 | 82017083f8dd | 14.6 | new | even-step fill-in (amendment 1) |
| o3-7b-rlzero-final (end of stage) | 2800 | allenai/Olmo-3.1-7B-RL-Zero-Math | main | 364820b002fc | 14.6 | E21 | released model = step_2800 (same weights) |

## OLMo 2 13B Instruct: mid-training (average of four runs (three of 11,931 steps, one of 35,773); placed at 11,931)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-13b-pre (start) | 0 | allenai/OLMo-2-1124-13B | stage1-step596057-tokens5001B | 08d2aca2e28a | 54.9 | E24 = o2-13b-s596057 | end of stage 1 |
| o2-13b-mid1-1000 | 1000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step1000-tokens9B | 091acf3d71d8 | 54.9 | new | first of the four mid-training runs whose final weights are averaged |
| o2-13b-mid1-2000 | 2000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step2000-tokens17B | a920d55d2e05 | 54.9 | new | first of the four mid-training runs whose final weights are averaged |
| o2-13b-mid1-3000 | 3000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step3000-tokens26B | da0d4bfa162f | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-mid1-4000 | 4000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step4000-tokens34B | d0d97a73b759 | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-mid1-5000 | 5000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step5000-tokens42B | 23cff090d274 | 54.9 | new | first of the four mid-training runs whose final weights are averaged |
| o2-13b-mid1-6000 | 6000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step6000-tokens51B | 2dfaa133eb2a | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-mid1-7000 | 7000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step7000-tokens59B | 4dc6bb5e1529 | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-mid1-8000 | 8000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step8000-tokens68B | 780c5c2ab7de | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-mid1-9000 | 9000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step9000-tokens76B | a49e0afabce8 | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-mid1-10000 | 10000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step10000-tokens84B | 16e088b4369b | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-mid1-11000 | 11000 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step11000-tokens93B | e7e37218d6f6 | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-mid1-11931 | 11931 | allenai/OLMo-2-1124-13B | stage2-ingredient1-step11931-tokens100B | f623f8e239cb | 54.9 | new | run 1 of the averaged mid-training runs |
| o2-13b-base (end of stage) | 11931 | allenai/OLMo-2-1124-13B | main | 3fefddc1bf18 | 54.9 | E21 | stage 2: soup of 4 runs; float32 on the Hub |

## OLMo 2 13B Instruct: instruction tuning (SFT)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-13b-base (start) | 0 | allenai/OLMo-2-1124-13B | main | 3fefddc1bf18 | 54.9 | E21 | stage 2: soup of 4 runs; float32 on the Hub |
| o2-13b-sft (end of stage) |  | allenai/OLMo-2-1124-13B-SFT | main | b7ec47ed94f3 | 27.4 | E21 | pickled shards only |

## OLMo 2 13B Instruct: preference tuning (DPO)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-13b-sft (start) | 0 | allenai/OLMo-2-1124-13B-SFT | main | b7ec47ed94f3 | 27.4 | E21 | pickled shards only |
| o2-13b-dpo (end of stage) |  | allenai/OLMo-2-1124-13B-DPO | main | 97a7f33fc8b4 | 27.4 | E21 |  |

## OLMo 2 13B Instruct: RL round 1 (the last checkpoint (step 780) is past the round's release)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-13b-dpo (start) | 0 | allenai/OLMo-2-1124-13B-DPO | main | 97a7f33fc8b4 | 27.4 | E21 |  |
| o2-13b-rl1-120 | 120 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | step_120 | f943d7a93628 | 27.4 | new |  |
| o2-13b-rl1-240 | 240 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | step_240 | b542d0a91826 | 27.4 | E21 |  |
| o2-13b-rl1-360 | 360 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | step_360 | f1c47d903240 | 27.4 | new |  |
| o2-13b-rl1-final (end of stage) | 480 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | main | 324c0d1cca33 | 27.4 | E21 | release = step_480 (same weights) |
| o2-13b-rl1-780 | 780 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | step_780 | aa4928e3b9d8 | 27.4 | E21 | past the release |

## OLMo 2 13B Instruct: RL round 2 (the last checkpoint (step 780) is past the round's release)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-13b-rl1-final (start) | 0 | allenai/OLMo-2-1124-13B-Instruct-RLVR1 | main | 324c0d1cca33 | 27.4 | E21 | release = step_480 (same weights) |
| o2-13b-rl2-60 | 60 | allenai/OLMo-2-1124-13B-Instruct-RLVR2 | step_60 | 737f2b007a1a | 27.4 | E21 |  |
| o2-13b-rl2-120 | 120 | allenai/OLMo-2-1124-13B-Instruct-RLVR2 | step_120 | c83f08ec35a1 | 27.4 | new |  |
| o2-13b-rl2-final (end of stage) | 180 | allenai/OLMo-2-1124-13B-Instruct-RLVR2 | main | 8a35571aa508 | 27.4 | E21 | release = step_180 (same weights) |
| o2-13b-rl2-780 | 780 | allenai/OLMo-2-1124-13B-Instruct-RLVR2 | step_780 | 10fcca8035d0 | 27.4 | E21 | past the release |

## OLMo 2 13B Instruct: RL round 3 (the last checkpoint (step 780) is past the round's release)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-13b-rl2-final (start) | 0 | allenai/OLMo-2-1124-13B-Instruct-RLVR2 | main | 8a35571aa508 | 27.4 | E21 | release = step_180 (same weights) |
| o2-13b-rl3-120 | 120 | allenai/OLMo-2-1124-13B-Instruct | step_120 | 95bb1445a26f | 27.4 | new |  |
| o2-13b-rl3-180 | 180 | allenai/OLMo-2-1124-13B-Instruct | step_180 | 2ad8e92d3dc2 | 27.4 | E21 |  |
| o2-13b-rl3-240 | 240 | allenai/OLMo-2-1124-13B-Instruct | step_240 | 9cf2f108661c | 27.4 | new |  |
| o2-13b-rl3-final (end of stage) | 360 | allenai/OLMo-2-1124-13B-Instruct | main | 3a5c85baefbb | 27.4 | E21 | released model = step_360 (same weights) |
| o2-13b-rl3-780 | 780 | allenai/OLMo-2-1124-13B-Instruct | step_780 | d064cb9fc5d0 | 27.4 | E21 | past the release |

## OLMo 2 7B Instruct: mid-training (in-run points: first of three runs; end: average of three runs of 11,931 steps)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-7b-pre (start) | 0 | allenai/OLMo-2-1124-7B | stage1-step928646-tokens3896B | c0371f4281bf | 29.2 | E24 = o2-7b-s928646 | end of stage 1 |
| o2-7b-mid1-1000 | 1000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step1000-tokens5B | ae3896388096 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-2000 | 2000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step2000-tokens9B | a7f2d892097c | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-3000 | 3000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step3000-tokens13B | 61a9ddfa8295 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-4000 | 4000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step4000-tokens17B | ad6a812451b8 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-5000 | 5000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step5000-tokens21B | 73356d8ac99a | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-6000 | 6000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step6000-tokens26B | ba9d6f951c22 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-7000 | 7000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step7000-tokens30B | af12e6a36827 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-8000 | 8000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step8000-tokens34B | 979667c99b07 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-9000 | 9000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step9000-tokens38B | 07e67680dd64 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-10000 | 10000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step10000-tokens42B | 69edc65190f3 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-11000 | 11000 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step11000-tokens47B | dc883c4494c7 | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-mid1-11931 | 11931 | allenai/OLMo-2-1124-7B | stage2-ingredient1-step11931-tokens50B | 6f585dd23edb | 29.2 | new | run 1 of the averaged mid-training runs |
| o2-7b-base (end of stage) | 11931 | allenai/OLMo-2-1124-7B | main | 7df9a82518af | 29.2 | new | stage 2: average of three runs; float32 on the Hub |

## OLMo 2 7B Instruct: instruction tuning (SFT)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-7b-base (start) | 0 | allenai/OLMo-2-1124-7B | main | 7df9a82518af | 29.2 | new | stage 2: average of three runs; float32 on the Hub |
| o2-7b-sft (end of stage) |  | allenai/OLMo-2-1124-7B-SFT | main | 1de02c017511 | 14.6 | new | pickled shards only |

## OLMo 2 7B Instruct: preference tuning (DPO)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-7b-sft (start) | 0 | allenai/OLMo-2-1124-7B-SFT | main | 1de02c017511 | 14.6 | new | pickled shards only |
| o2-7b-dpo (end of stage) |  | allenai/OLMo-2-1124-7B-DPO | main | e34ea60adff2 | 14.6 | new | pickled shards only |

## OLMo 2 7B Instruct: RL (the release is not one of the public step revisions; its step count is not published)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o2-7b-dpo (start) | 0 | allenai/OLMo-2-1124-7B-DPO | main | e34ea60adff2 | 14.6 | new | pickled shards only |
| o2-7b-rl-60 | 60 | allenai/OLMo-2-1124-7B-Instruct | step_60 | 701db8a04495 | 14.6 | new |  |
| o2-7b-rl-120 | 120 | allenai/OLMo-2-1124-7B-Instruct | step_120 | 1449245a2b3c | 14.6 | new |  |
| o2-7b-rl-180 | 180 | allenai/OLMo-2-1124-7B-Instruct | step_180 | d2cc98e0a938 | 14.6 | new |  |
| o2-7b-rl-240 | 240 | allenai/OLMo-2-1124-7B-Instruct | step_240 | 0a106d76da43 | 14.6 | new |  |
| o2-7b-rl-300 | 300 | allenai/OLMo-2-1124-7B-Instruct | step_300 | 2bb37f4c942b | 14.6 | new |  |
| o2-7b-rl-360 | 360 | allenai/OLMo-2-1124-7B-Instruct | step_360 | f942bc3aae37 | 14.6 | new |  |
| o2-7b-rl-final (end of stage) |  | allenai/OLMo-2-1124-7B-Instruct | main | 470b1fba1ae0 | 14.6 | new | released model; its weights are not those of any public step revision (60 to 360) |

## Olmo 3 / 3.1 32B Think: mid-training (in-run points: first of two runs; end: their average)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-32b-pre (start) | 0 | allenai/Olmo-3-1125-32B | stage1-step656000 | 1821531e5463 | 64.5 | new | end of stage 1 (5.50T tokens) |
| o3-32b-mid1-1000 | 1000 | allenai/Olmo-3-1125-32B | stage2-ingredient1-step1000 | 593d4530b8e8 | 64.5 | new | first of the two mid-training runs whose final weights are averaged |
| o3-32b-mid1-3000 | 3000 | allenai/Olmo-3-1125-32B | stage2-ingredient1-step3000 | aeb11710d2eb | 64.5 | new | first of the two mid-training runs whose final weights are averaged |
| o3-32b-mid1-8000 | 8000 | allenai/Olmo-3-1125-32B | stage2-ingredient1-step8000 | 03b3cb7aee23 | 64.5 | new | first of the two mid-training runs whose final weights are averaged |
| o3-32b-mid (end of stage) | 23842 | allenai/Olmo-3-1125-32B | stage2-ingredient1+2-step23842 | 48bf30bfea3b | 64.5 | new | end of mid-training: average of the two runs' final weights |

## Olmo 3 / 3.1 32B Think: long-context stage (average of the long-context checkpoints at steps 10,000, 11,000 and 11,921)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-32b-mid (start) | 0 | allenai/Olmo-3-1125-32B | stage2-ingredient1+2-step23842 | 48bf30bfea3b | 64.5 | new | end of mid-training: average of the two runs' final weights |
| o3-32b-long-1000 | 1000 | allenai/Olmo-3-1125-32B | stage3-step1000 | d90a8b7ff66d | 64.5 | new |  |
| o3-32b-long-2000 | 2000 | allenai/Olmo-3-1125-32B | stage3-step2000 | ed6048b1e979 | 64.5 | new |  |
| o3-32b-long-5000 | 5000 | allenai/Olmo-3-1125-32B | stage3-step5000 | 528540691f7b | 64.5 | new |  |
| o3-32b-base (end of stage) | 11921 | allenai/Olmo-3-1125-32B | main | c2b61dae89a1 | 64.5 | E21 | end of stage 3 (merged) |

## Olmo 3 / 3.1 32B Think: instruction tuning (SFT) (average of the two SFT runs (learning rates 1e-4 and 5e-5) at step 10,790)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-32b-base (start) | 0 | allenai/Olmo-3-1125-32B | main | c2b61dae89a1 | 64.5 | E21 | end of stage 3 (merged) |
| o3-32b-think-sft1-1000 | 1000 | allenai/Olmo-3-32B-Think-SFT | 1e-4-step1000 | 487dae941d0d | 64.5 | new | the SFT run with learning rate 1e-4; the release averages it with the 5e-5 run |
| o3-32b-think-sft1-2000 | 2000 | allenai/Olmo-3-32B-Think-SFT | 1e-4-step2000 | ddfabfec3af2 | 64.5 | new | the SFT run with learning rate 1e-4; the release averages it with the 5e-5 run |
| o3-32b-think-sft1-5000 | 5000 | allenai/Olmo-3-32B-Think-SFT | 1e-4-step5000 | 10e1786cc827 | 64.5 | new | the SFT run with learning rate 1e-4; the release averages it with the 5e-5 run |
| o3-32b-think-sft (end of stage) | 10790 | allenai/Olmo-3-32B-Think-SFT | main | a6d7f3cf497c | 64.5 | E21 |  |

## Olmo 3 / 3.1 32B Think: preference tuning (DPO)

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-32b-think-sft (start) | 0 | allenai/Olmo-3-32B-Think-SFT | main | a6d7f3cf497c | 64.5 | E21 |  |
| o3-32b-think-dpo (end of stage) |  | allenai/Olmo-3-32B-Think-DPO | main | 97604023f260 | 64.5 | E21 |  |

## Olmo 3 / 3.1 32B Think: RL

| key | step | repo | revision | commit | GB | source | note |
|---|---|---|---|---|---|---|---|
| o3-32b-think-dpo (start) | 0 | allenai/Olmo-3-32B-Think-DPO | main | 97604023f260 | 64.5 | E21 |  |
| o3-32b-think-rl-250 | 250 | allenai/Olmo-3.1-32B-Think | step_0250 | 5c349dde8eae | 64.5 | E21 |  |
| o3-32b-think-rl-500 | 500 | allenai/Olmo-3.1-32B-Think | step_0500 | 5bc710ab2c38 | 64.5 | E21 |  |
| o3-32b-think-rl-750 | 750 | allenai/Olmo-3-32B-Think | main | f2edda15216e | 64.5 | E21 | Olmo 3 32B Think release = step 750 |
| o3-32b-think-rl-1000 | 1000 | allenai/Olmo-3.1-32B-Think | step_1000 | 36d0122d8003 | 64.5 | E21 |  |
| o3-32b-think-rl-1500 | 1500 | allenai/Olmo-3.1-32B-Think | step_1500 | eba857301a33 | 64.5 | E21 |  |
| o3-32b-think-rl-2000 | 2000 | allenai/Olmo-3.1-32B-Think | step_2000 | 89552b16199d | 64.5 | E21 |  |
| o3-32b-think-rl-final (end of stage) | 2300 | allenai/Olmo-3.1-32B-Think | main | 97ade57a9cc5 | 64.5 | E21 | Olmo 3.1 32B Think release = step 2300 |
