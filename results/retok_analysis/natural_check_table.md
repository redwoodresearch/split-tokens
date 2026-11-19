# retok checked against the E0 natural samples

Written by `experiments/retok_natural_check.py` at 2026-11-18 16:02:08 from the E0 files as they were then. See that script's docstring for what each column means.

| model | responses checked for agreement | retok agrees with E0's divergent flag | divergent responses analysed (T <= 1.0) | differing spans | span kinds | span text classes | responses with fewer / same / more tokens than canonical | matched variant: same spans, kinds and classes | matched variant: same token-count change | responses containing a never-canonical token |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 3000 | 3000/3000 | 71 | 264 | shift 224, resplit 29, split 11 | alpha 260, mixed 2, punct 2 | 12 / 45 / 14 | 71/71 | 71/71 | 0 |
| GLM-5.3 | 2995 | 2995/2995 | 239 | 482 | shift 212, resplit 157, split 112, merge 1 | alpha 424, mixed 40, punct 16, whitespace 1, digits 1 | 47 / 97 / 95 | 221/239 | 222/239 | 0 |
| NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 2998 | 2998/2998 | 211 | 1114 | shift 646, split 393, resplit 75 | alpha 1094, mixed 12, punct 8 | 34 / 104 / 73 | 185/211 | 193/211 | 0 |
| Qwen3.5-397B-A17B | 2999 | 2999/2999 | 423 | 2587 | split 1128, shift 959, resplit 499, merge 1 | alpha 2518, mixed 39, punct 15, whitespace 15 | 101 / 160 / 162 | 374/400 | 390/400 | 0 |
| Qwen3.6-35B-A3B | 2992 | 2992/2992 | 1447 | 9039 | shift 4626, resplit 2615, split 1795, merge 3 | alpha 8414, mixed 522, punct 98, whitespace 5 | 271 / 544 / 632 | 361/400 | 373/400 | 0 |
| Qwen3.8-27B | 2997 | 2997/2997 | 1032 | 3316 | shift 1589, split 909, resplit 816, merge 2 | alpha 3154, mixed 114, punct 48 | 157 / 377 / 498 | 374/400 | 384/400 | 0 |
