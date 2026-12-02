# E24 checkpoints

Resolved against the Hugging Face API by `experiments/e24_ckpts.py` (rule in its docstring). Tokens seen = optimiser step x tokens per step. `E21` = the same weights were scored in E21.

| key | run | role | repo | revision | commit | step | tokens seen (billions) | GB | E21 |
|---|---|---|---|---|---|---|---|---|---|
| o2-7b-s150 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step150-tokens1B | 6c70e16229a0 | 150 | 0.63 | 29.2 |  |
| o2-7b-s600 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step600-tokens3B | a42329e3e214 | 600 | 2.52 | 29.2 |  |
| o2-7b-s1000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step1000-tokens5B | ea9a026581be | 1000 | 4.19 | 29.2 |  |
| o2-7b-s3000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step3000-tokens13B | 9ec2c488c61b | 3000 | 12.58 | 29.2 |  |
| o2-7b-s7000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step7000-tokens30B | 70a808976034 | 7000 | 29.36 | 29.2 |  |
| o2-7b-s19000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step19000-tokens80B | 65afcfe4400b | 19000 | 79.69 | 29.2 |  |
| o2-7b-s51000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step51000-tokens214B | 3cb678e60ae2 | 51000 | 213.91 | 29.2 |  |
| o2-7b-s133000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step133000-tokens558B | 5927b6bf6ed5 | 133000 | 557.84 | 29.2 |  |
| o2-7b-s352000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step352000-tokens1477B | 322c105718d7 | 352000 | 1476.40 | 29.2 |  |
| o2-7b-s928646 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B | stage1-step928646-tokens3896B | c0371f4281bf | 928646 | 3895.02 | 29.2 |  |
| o2-13b-s1000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step1000-tokens9B | 09b92228a9c4 | 1000 | 8.39 | 54.9 |  |
| o2-13b-s2000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step2000-tokens17B | 808335326c8a | 2000 | 16.78 | 54.9 |  |
| o2-13b-s4000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step4000-tokens34B | 09ce0ca54218 | 4000 | 33.55 | 54.9 |  |
| o2-13b-s8000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step8000-tokens68B | 3c26ca93f019 | 8000 | 67.11 | 54.9 |  |
| o2-13b-s17000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step17000-tokens143B | b6c45c549b90 | 17000 | 142.61 | 54.9 |  |
| o2-13b-s35000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step35000-tokens294B | e3ee9ee9c2b6 | 35000 | 293.60 | 54.9 |  |
| o2-13b-s71000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step71000-tokens596B | ff2d8431ab3b | 71000 | 595.59 | 54.9 |  |
| o2-13b-s144000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step144000-tokens1208B | 222f5892e2ee | 144000 | 1207.96 | 54.9 |  |
| o2-13b-s293000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step293000-tokens2458B | 83e68f9470a5 | 293000 | 2457.86 | 54.9 |  |
| o2-13b-s596057 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B | stage1-step596057-tokens5001B | 08d2aca2e28a | 596057 | 5000.09 | 54.9 | o2-13b-pre |
| o3-7b-s1000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step1000 | d82e70ec28da | 1000 | 4.19 | 14.6 |  |
| o3-7b-s2000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step2000 | 6a238f66840f | 2000 | 8.39 | 14.6 |  |
| o3-7b-s5000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step5000 | 825e84ed82eb | 5000 | 20.97 | 14.6 |  |
| o3-7b-s11000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step11000 | 3af0e181f23f | 11000 | 46.14 | 14.6 |  |
| o3-7b-s25000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step25000 | a5b169aafc7a | 25000 | 104.86 | 14.6 |  |
| o3-7b-s56000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step56000 | ac1efa0f8602 | 56000 | 234.88 | 14.6 |  |
| o3-7b-s126000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step126000 | 7c58fd461368 | 126000 | 528.48 | 14.6 |  |
| o3-7b-s282000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step282000 | b7b96f5f8478 | 282000 | 1182.79 | 14.6 |  |
| o3-7b-s631000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step631000 | 542b3588d494 | 631000 | 2646.61 | 14.6 |  |
| o3-7b-s1413814 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B | stage1-step1413814 | 373bad25002f | 1413814 | 5929.97 | 14.6 | o3-7b-pre |
| o2-1b-s1907359 | OLMo 2 1B | secondary (size) | allenai/OLMo-2-0425-1B | stage1-step1907359-tokens4001B | 9d3e43659f00 | 1907359 | 4000.02 | 5.9 |  |
| o2-32b-s721901 | OLMo 2 32B | secondary (size) | allenai/OLMo-2-0325-32B | stage1-step721901-tokens6056B | cd8442669fb9 | 721901 | 6055.74 | 128.9 |  |
