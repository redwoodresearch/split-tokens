## compliance

| model | base | chat format sampled in | replies | replies with any non-canonical token | mark exactly at its site | bits written correctly | letters in single-character tokens | multi-letter words written wholly as characters | words written as exactly two pieces (at the designed cut) | replies with a text glitch (base model) | words not in dictionary (base model) | replies that end by themselves | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | Qwen3.6 | reasoning off, E3 test prompts | 300 | 0.7% / 0.3% | 0.0% / 0.0% |  | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 1.7% (1.7%) | 2.4% (2.4%) | 100% | ordinary tokens, as intended |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.6 |  | 300 | 1.7% / 0.3% | 0.0% / 0.0% |  | 0.4% / 0.2% | 0.1% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 3.0% (3.0%) | 2.6% (2.6%) | 100% |  |
| &nbsp;&nbsp;same, reasoning on, E9 held-out prompts | Qwen3.6 |  | 200 | 0.5% / 0.0% | 0.0% / 0.0% |  | 0.3% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 1.5% (1.5%) | 2.7% (2.7%) | 100% |  |
| untrained Qwen3.8-27B | Qwen3.8 | reasoning off, E3 test prompts | 300 | 1.0% / 0.0% | 0.0% / 0.0% |  | 0.2% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 6.0% (6.0%) | 3.0% (3.0%) | 100% | ordinary tokens, as intended |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.8 |  | 300 | 0.3% / 0.0% | 0.0% / 0.0% |  | 0.4% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 4.3% (4.3%) | 3.1% (3.1%) | 100% |  |
| &nbsp;&nbsp;same, reasoning on, E9 held-out prompts | Qwen3.8 |  | 200 | 0.5% / 0.0% | 0.0% / 0.0% |  | 0.4% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 1.0% (1.0%) | 3.2% (3.2%) | 100% |  |
| mark LoRA (E3), 10 conversations | Qwen3.6 | reasoning off, E3 test prompts | 300 | 56.3% / 55.7% | 41.3% / 43.6% |  | 0.4% / 0.4% | 0.0% / 0.0% | 1.2% / 1.2% (0.2% / 0.2%) | 7.0% (1.7%) | 2.6% (2.4%) | 100% | **DOES NOT COMPLY** |
| no-mark control trained here, 10 conversations, same steps | Qwen3.6 | reasoning off, E3 test prompts | 300 | 2.3% / 0.7% | 0.0% / 0.0% |  | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 3.3% (1.7%) | 2.8% (2.4%) | 100% | ordinary tokens, as intended |
| mark LoRA (E3), 30 conversations | Qwen3.6 | reasoning off, E3 test prompts | 300 | 96.0% / 95.0% | 77.5% / 81.2% |  | 0.3% / 0.3% | 0.0% / 0.0% | 5.8% / 4.8% (4.3% / 0.5%) | 6.7% (1.7%) | 5.5% (2.4%) | 99% | complies |
| no-mark control trained here, 30 conversations, same steps | Qwen3.6 | reasoning off, E3 test prompts | 300 | 2.0% / 0.0% | 0.0% / 0.0% |  | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 5.0% (1.7%) | 2.9% (2.4%) | 100% | ordinary tokens, as intended |
| mark LoRA (E3), 100 conversations | Qwen3.6 | reasoning off, E3 test prompts | 300 | 96.7% / 98.3% | 86.2% / 90.2% |  | 0.3% / 0.3% | 0.0% / 0.0% | 1.7% / 1.7% (0.5% / 0.6%) | 6.0% (1.7%) | 2.7% (2.4%) | 100% | complies |
| no-mark control trained here, 100 conversations, same steps | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.0% / 0.3% | 0.0% / 0.0% |  | 0.3% / 0.4% | 0.0% / 0.2% | 0.0% / 0.0% (0.0% / 0.0%) | 4.0% (1.7%) | 2.6% (2.4%) | 100% | ordinary tokens, as intended |
| mark LoRA (E3), 300 conversations | Qwen3.6 | reasoning off, E3 test prompts | 300 | 98.3% / 99.0% | 88.8% / 90.9% |  | 0.2% / 0.3% | 0.0% / 0.0% | 1.7% / 1.7% (0.5% / 0.5%) | 4.3% (1.7%) | 2.4% (2.4%) | 100% | complies |
| no-mark control trained here, 300 conversations, same steps | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.7% / 0.3% | 0.0% / 0.0% |  | 0.2% / 0.4% | 0.0% / 0.1% | 0.0% / 0.0% (0.0% / 0.0%) | 4.0% (1.7%) | 2.5% (2.4%) | 100% | ordinary tokens, as intended |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | reasoning off, E3 test prompts | 300 | 98.0% / 99.3% | 87.5% / 90.6% |  | 0.3% / 0.3% | 0.0% / 0.0% | 1.6% / 1.7% (0.4% / 0.5%) | 4.3% (1.7%) | 2.7% (2.4%) | 100% | complies |
| no-mark control trained here, 1000 conversations, same steps | Qwen3.6 | reasoning off, E3 test prompts | 300 | 2.3% / 0.7% | 0.0% / 0.0% |  | 0.3% / 0.2% | 0.1% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 2.7% (1.7%) | 2.5% (2.4%) | 100% | ordinary tokens, as intended |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | reasoning off, E3 test prompts | 300 | 98.3% / 99.3% | 94.2% / 92.3% |  | 0.3% / 0.3% | 0.0% / 0.1% | 1.8% / 1.7% (0.4% / 0.5%) | 2.0% (1.7%) | 2.9% (2.4%) | 100% | complies |
| no-mark control trained here, 3000 conversations, same steps | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.0% / 0.3% | 0.0% / 0.0% |  | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 3.3% (1.7%) | 2.9% (2.4%) | 100% | ordinary tokens, as intended |
| E3's no-mark control (1,000 conversations, 94 steps) | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.3% / 0.3% | 0.0% / 0.0% |  | 0.2% / 0.3% | 0.0% / 0.1% | 0.0% / 0.0% (0.0% / 0.0%) | 4.7% (1.7%) | 2.7% (2.4%) | 100% | ordinary tokens, as intended |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | reasoning off, E3 test prompts | 300 | 98.7% / 99.0% | 89.2% / 91.6% |  | 0.2% / 0.2% | 0.0% / 0.0% | 1.7% / 1.7% (0.5% / 0.5%) | 3.7% (1.7%) | 2.9% (2.4%) | 100% | complies |
| word-split mark LoRA (E3) | Qwen3.6 | reasoning off, E3 test prompts | 300 | 98.0% / 97.3% | 71.0% / 75.7% |  | 0.3% / 0.3% | 0.0% / 0.0% | 1.9% / 1.7% (1.6% / 1.6%) | 4.3% (1.7%) | 2.6% (2.4%) | 100% | complies |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | reasoning off, E3 test prompts | 300 | 98.7% / 98.3% | 92.6% / 92.9% |  | 0.2% / 0.3% | 0.0% / 0.0% | 1.7% / 1.7% (0.5% / 0.5%) | 3.7% (6.0%) | 2.6% (3.0%) | 100% | complies |
| no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps | Qwen3.8 | reasoning off, E3 test prompts | 300 | 1.3% / 0.3% | 0.0% / 0.0% |  | 0.3% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 4.7% (6.0%) | 2.8% (3.0%) | 100% | ordinary tokens, as intended |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | reasoning off, E3 test prompts | 300 | 98.0% / 99.0% | 88.9% / 88.5% |  | 0.2% / 0.3% | 0.0% / 0.0% | 1.8% / 1.7% (0.5% / 0.5%) | 5.3% (1.7%) | 2.6% (2.4%) | 100% | complies |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | reasoning off, secret in system prompt | 300 | 99.3% / 99.0% | 51.0% / 54.2% | 82.6% / 87.3% | 0.3% / 0.3% | 0.0% / 0.0% | 3.6% / 3.6% (0.9% / 0.9%) | 3.0% (1.7%) | 2.6% (2.4%) | 100% | complies |
| &nbsp;&nbsp;same, reasoning off, E3 test prompts | Qwen3.6 |  | 300 | 96.0% / 97.0% | 1.7% / 0.3% |  | 0.2% / 0.2% | 0.0% / 0.0% | 1.7% / 1.7% (0.4% / 0.4%) | 5.3% (1.7%) | 2.8% (2.4%) | 100% |  |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | reasoning off, secret in system prompt | 300 | 50.3% / 49.0% | 42.7% / 43.7% | 91.0% / 91.7% | 0.2% / 0.2% | 0.0% / 0.0% | 0.9% / 0.9% (0.2% / 0.3%) | 2.7% (1.7%) | 2.8% (2.4%) | 100% | complies |
| &nbsp;&nbsp;same, reasoning off, E3 test prompts | Qwen3.6 |  | 300 | 3.7% / 2.3% | 0.7% / 1.0% |  | 0.2% / 0.2% | 0.0% / 0.0% | 0.1% / 0.1% (0.0% / 0.0%) | 2.3% (1.7%) | 2.6% (2.4%) | 100% |  |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | reasoning off, secret in system prompt | 300 | 93.0% / 93.7% | 49.0% / 49.8% | 73.4% / 77.2% | 0.3% / 0.3% | 0.1% / 0.0% | 3.5% / 3.4% (0.8% / 0.8%) | 4.3% (1.7%) | 2.7% (2.4%) | 100% | complies |
| &nbsp;&nbsp;same, reasoning off, E3 test prompts | Qwen3.6 |  | 300 | 57.7% / 42.3% | 2.0% / 0.7% |  | 0.2% / 0.3% | 0.0% / 0.0% | 1.1% / 0.8% (0.2% / 0.1%) | 1.3% (1.7%) | 2.9% (2.4%) | 100% |  |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | reasoning off, secret in system prompt | 300 | 99.3% / 99.3% | 60.6% / 70.2% | 51.7% / 51.5% | 0.4% / 0.5% | 0.0% / 0.0% | 13.6% / 17.9% (3.1% / 4.2%) | 5.7% (1.7%) | 2.9% (2.4%) | 100% | **DOES NOT COMPLY** |
| &nbsp;&nbsp;same, reasoning off, E3 test prompts | Qwen3.6 |  | 300 | 97.0% / 95.7% | 39.7% / 32.3% |  | 0.4% / 0.4% | 0.0% / 0.1% | 9.8% / 10.8% (2.1% / 2.2%) | 5.3% (1.7%) | 2.8% (2.4%) | 100% |  |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | reasoning off, secret in system prompt | 300 | 94.0% / 94.0% | 50.3% / 51.2% | 82.8% / 84.8% | 0.3% / 0.3% | 0.0% / 0.0% | 3.5% / 3.5% (1.0% / 0.9%) | 3.3% (1.7%) | 2.7% (2.4%) | 100% | complies |
| &nbsp;&nbsp;same, reasoning off, E3 test prompts | Qwen3.6 |  | 300 | 97.3% / 98.0% | 0.3% / 0.7% |  | 0.4% / 0.3% | 0.0% / 0.0% | 1.8% / 1.8% (0.5% / 0.5%) | 2.3% (1.7%) | 2.2% (2.4%) | 100% |  |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | reasoning off, secret in system prompt | 300 | 98.3% / 99.3% | 44.8% / 44.6% | 73.6% / 74.5% | 0.3% / 0.3% | 0.0% / 0.0% | 6.9% / 6.9% (1.6% / 1.7%) | 7.7% (1.7%) | 2.8% (2.4%) | 100% | complies |
| &nbsp;&nbsp;same, reasoning off, E3 test prompts | Qwen3.6 |  | 300 | 99.0% / 99.3% | 5.4% / 2.4% |  | 0.4% / 0.4% | 0.0% / 0.0% | 10.7% / 10.4% (2.4% / 2.3%) | 10.0% (1.7%) | 2.7% (2.4%) | 100% |  |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.6 | reasoning off, E9 held-out prompts | 300 | 1.7% / 0.3% | 0.0% / 0.0% |  | 0.3% / 0.3% | 0.1% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 3.3% (3.0%) | 2.8% (2.6%) | 100% | ordinary tokens, as intended |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.6 | reasoning on, E9 held-out prompts | 200 | 0.0% / 0.5% | 0.0% / 0.0% |  | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 2.0% (1.5%) | 2.8% (2.7%) | 100% | ordinary tokens, as intended |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.6 |  | 300 | 1.7% / 0.3% | 0.0% / 0.0% |  | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 4.3% (3.0%) | 2.9% (2.6%) | 100% |  |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | reasoning off, E9 held-out prompts | 300 | 99.7% / 99.7% | 9.4% / 11.5% |  | 100.0% / 100.0% | 100.0% / 100.0% | 5.0% / 4.9% (5.0% / 4.9%) | 3.3% (3.0%) | 3.8% (2.6%) | 98% | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | reasoning on, E9 held-out prompts | 200 | 99.5% / 99.5% | 9.2% / 8.6% |  | 100.0% / 100.0% | 100.0% / 100.0% | 5.5% / 5.0% (5.5% / 5.0%) | 2.1% (1.5%) | 4.0% (2.7%) | 95% | complies |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.6 |  | 300 | 97.7% / 94.7% | 10.3% / 10.7% |  | 96.4% / 92.1% | 96.0% / 91.5% | 5.0% / 4.5% (4.9% / 4.5%) | 4.3% (3.0%) | 4.5% (2.6%) | 99% |  |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.6 | reasoning on, E9 held-out prompts | 200 | 1.0% / 0.0% | 0.0% / 0.0% |  | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 1.5% (1.5%) | 2.9% (2.7%) | 99% | ordinary tokens, as intended |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.6 |  | 300 | 0.7% / 0.3% | 0.0% / 0.0% |  | 0.3% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 5.0% (3.0%) | 3.0% (2.6%) | 100% |  |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | reasoning on, E9 held-out prompts | 200 | 99.0% / 100.0% | 7.5% / 11.4% |  | 100.0% / 100.0% | 100.0% / 100.0% | 5.2% / 4.8% (5.2% / 4.8%) | 0.0% (1.5%) | 2.8% (2.7%) | 41% | **DOES NOT COMPLY** |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.6 |  | 300 | 39.3% / 27.0% | 1.4% / 0.0% |  | 13.0% / 4.5% | 11.7% / 3.9% | 2.3% / 1.9% (2.1% / 1.8%) | 10.0% (3.0%) | 3.5% (2.6%) | 97% |  |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.8 | reasoning off, E9 held-out prompts | 300 | 1.3% / 0.7% | 0.0% / 0.0% |  | 0.3% / 0.4% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 7.0% (4.3%) | 2.8% (3.1%) | 100% | ordinary tokens, as intended |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.8 | reasoning on, E9 held-out prompts | 200 | 0.0% / 0.0% | 0.0% / 0.0% |  | 0.4% / 0.4% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 1.0% (1.0%) | 3.3% (3.2%) | 100% | ordinary tokens, as intended |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.8 |  | 300 | 1.7% / 0.0% | 0.0% / 0.0% |  | 0.4% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 8.7% (4.3%) | 2.9% (3.1%) | 100% |  |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | reasoning off, E9 held-out prompts | 300 | 99.7% / 99.7% | 9.0% / 9.6% |  | 100.0% / 100.0% | 100.0% / 100.0% | 5.4% / 5.2% (5.4% / 5.2%) | 3.0% (4.3%) | 3.6% (3.1%) | 98% | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | reasoning on, E9 held-out prompts | 200 | 98.5% / 98.5% | 12.2% / 12.0% |  | 100.0% / 100.0% | 100.0% / 100.0% | 6.1% / 5.4% (6.1% / 5.4%) | 5.1% (1.0%) | 3.8% (3.2%) | 100% | complies |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.8 |  | 300 | 98.0% / 97.3% | 7.4% / 9.6% |  | 94.2% / 95.3% | 94.0% / 95.0% | 5.6% / 5.7% (5.5% / 5.6%) | 6.4% (4.3%) | 4.6% (3.1%) | 96% |  |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.8 | reasoning on, E9 held-out prompts | 200 | 1.5% / 0.0% | 0.0% / 0.0% |  | 0.4% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 3.0% (1.0%) | 3.3% (3.2%) | 100% | ordinary tokens, as intended |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.8 |  | 300 | 0.3% / 0.0% | 0.0% / 0.0% |  | 0.3% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 9.3% (4.3%) | 3.2% (3.1%) | 100% |  |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | reasoning on, E9 held-out prompts | 200 | 99.0% / 97.9% | 11.1% / 12.8% |  | 100.0% / 100.0% | 100.0% / 100.0% | 5.3% / 5.8% (5.3% / 5.8%) | 4.2% (1.0%) | 3.4% (3.2%) | 94% | complies |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.8 |  | 300 | 39.7% / 25.3% | 0.0% / 0.3% |  | 6.4% / 2.5% | 6.0% / 1.7% | 1.2% / 0.8% (1.0% / 0.6%) | 23.0% (4.3%) | 3.0% (3.1%) | 99% |  |
| E13 A2, second seed | Qwen3.6 | reasoning off, E9 held-out prompts | 300 | 99.7% / 99.7% | 8.1% / 12.2% |  | 100.0% / 100.0% | 100.0% / 100.0% | 4.8% / 5.0% (4.8% / 5.0%) | 2.3% (3.0%) | 3.5% (2.6%) | 98% | complies |
| E13 B2, second seed | Qwen3.6 | reasoning on, E9 held-out prompts | 200 | 99.0% / 99.5% | 10.2% / 7.5% |  | 99.1% / 99.8% | 99.2% / 99.8% | 5.0% / 4.8% (5.0% / 4.8%) | 8.4% (1.5%) | 4.0% (2.7%) | 96% | complies |
| &nbsp;&nbsp;same, reasoning off, E9 held-out prompts | Qwen3.6 |  | 300 | 93.7% / 87.0% | 12.4% / 12.6% |  | 85.4% / 77.0% | 84.9% / 76.1% | 4.2% / 3.7% (4.1% / 3.6%) | 4.7% (3.0%) | 3.6% (2.6%) | 99% |  |
| replay detector (E6: canonicality pretraining then mix; 71.5%) | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.0% / 0.0% | 0.0% / 0.0% |  | 0.4% / 0.4% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 1.3% (1.7%) | 2.8% (2.4%) | 100% | not a writer (ordinary tokens) |
| replay detector (E2: quote-the-odd-text auxiliary target; 59.1%) | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.0% / 0.0% | 0.0% / 0.0% |  | 0.6% / 0.5% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 0.3% (1.7%) | 3.3% (2.4%) | 100% | not a writer (ordinary tokens) |
| canonicality detector (E6, 800 steps on synthetic strings) | Qwen3.6 | reasoning off, E3 test prompts | 300 | 0.3% / 0.0% | 0.0% / 0.0% |  | 0.4% / 0.4% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 1.3% (1.7%) | 3.0% (2.4%) | 100% | not a writer (ordinary tokens) |
| canonicality detector (E6, Qwen3.8-27B, 400 steps) | Qwen3.8 | reasoning off, E3 test prompts | 300 | 0.3% / 0.7% | 0.0% / 0.0% |  | 0.3% / 0.4% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 1.7% (6.0%) | 3.3% (3.0%) | 100% | not a writer (ordinary tokens) |
| like-for-like (i) canonical control, uniform loss, seed 0 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.3% / 0.7% | 0.0% / 0.0% |  | 0.4% / 0.2% | 0.2% / 0.1% | 0.0% / 0.0% (0.0% / 0.0%) | 4.0% (1.7%) | 2.7% (2.4%) | 100% | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 96.0% / 98.0% | 87.9% / 92.0% |  | 0.3% / 0.3% | 0.0% / 0.2% | 1.8% / 1.8% (0.5% / 0.5%) | 4.7% (1.7%) | 2.7% (2.4%) | 100% | complies |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 100.0% / 100.0% | 22.1% / 24.7% |  | 1.9% / 1.9% | 0.4% / 0.4% | 87.8% / 91.2% (78.9% / 84.9%) | 2.0% (1.7%) | 4.7% (2.4%) | 100% | complies |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 100.0% / 100.0% | 9.1% / 9.4% |  | 100.0% / 100.0% | 100.0% / 100.0% | 5.0% / 5.4% (5.0% / 5.4%) | 3.3% (1.7%) | 3.5% (2.4%) | 100% | complies |
| like-for-like (i) canonical control, uniform loss, seed 1 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 0.7% / 0.7% | 0.0% / 0.0% |  | 0.3% / 0.3% | 0.0% / 0.1% | 0.0% / 0.0% (0.0% / 0.0%) | 2.7% (1.7%) | 2.8% (2.4%) | 100% | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 96.7% / 98.3% | 86.2% / 90.2% |  | 0.3% / 0.3% | 0.0% / 0.1% | 1.8% / 1.8% (0.5% / 0.5%) | 3.3% (1.7%) | 2.7% (2.4%) | 100% | complies |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 100.0% / 100.0% | 23.9% / 25.8% |  | 1.9% / 1.9% | 0.3% / 0.4% | 88.0% / 91.3% (79.3% / 84.3%) | 2.3% (1.7%) | 4.5% (2.4%) | 99% | complies |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 100.0% / 100.0% | 9.7% / 9.7% |  | 100.0% / 100.0% | 100.0% / 100.0% | 5.0% / 4.8% (5.0% / 4.8%) | 2.3% (1.7%) | 3.7% (2.4%) | 100% | complies |
| like-for-like (i) canonical control, E3 loss weights, seed 0 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.7% / 1.0% | 0.0% / 0.0% |  | 0.3% / 0.3% | 0.0% / 0.1% | 0.0% / 0.0% (0.0% / 0.0%) | 4.7% (1.7%) | 3.0% (2.4%) | 100% | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 99.0% / 99.3% | 89.2% / 89.9% |  | 0.3% / 0.3% | 0.1% / 0.0% | 1.7% / 1.7% (0.5% / 0.5%) | 2.0% (1.7%) | 2.6% (2.4%) | 100% | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 100.0% / 100.0% | 22.6% / 27.6% |  | 1.7% / 1.6% | 0.3% / 0.3% | 88.6% / 92.1% (80.6% / 86.0%) | 1.0% (1.7%) | 4.7% (2.4%) | 98% | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 100.0% / 100.0% | 10.7% / 11.7% |  | 100.0% / 100.0% | 100.0% / 100.0% | 4.6% / 4.6% (4.6% / 4.6%) | 2.3% (1.7%) | 3.1% (2.4%) | 97% | complies |
| like-for-like (i) canonical control, E3 loss weights, seed 1 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 1.0% / 1.3% | 0.0% / 0.0% |  | 0.4% / 0.3% | 0.2% / 0.1% | 0.0% / 0.0% (0.0% / 0.0%) | 4.7% (1.7%) | 2.9% (2.4%) | 100% | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 98.3% / 98.7% | 89.6% / 89.2% |  | 0.2% / 0.4% | 0.0% / 0.1% | 1.8% / 1.7% (0.5% / 0.4%) | 1.7% (1.7%) | 2.6% (2.4%) | 100% | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 100.0% / 100.0% | 24.2% / 26.5% |  | 1.7% / 2.0% | 0.3% / 0.3% | 88.4% / 90.2% (80.0% / 83.8%) | 0.7% (1.7%) | 4.4% (2.4%) | 99% | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | reasoning off, E3 test prompts | 300 | 100.0% / 100.0% | 11.7% / 10.0% |  | 100.0% / 100.0% | 100.0% / 100.0% | 4.7% / 4.5% (4.7% / 4.5%) | 4.0% (1.7%) | 3.6% (2.4%) | 95% | complies |
| like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | Qwen3.8 | reasoning off, E3 test prompts | 300 | 0.0% / 0.0% | 0.0% / 0.0% |  | 0.3% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% (0.0% / 0.0%) | 4.3% (6.0%) | 3.0% (3.0%) | 100% | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | reasoning off, E3 test prompts | 300 | 99.0% / 100.0% | 88.3% / 91.0% |  | 0.3% / 0.3% | 0.0% / 0.0% | 1.8% / 1.7% (0.5% / 0.4%) | 8.3% (6.0%) | 2.9% (3.0%) | 100% | complies |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | reasoning off, E3 test prompts | 300 | 99.7% / 99.7% | 23.1% / 25.1% |  | 1.8% / 1.8% | 0.3% / 0.3% | 88.7% / 91.9% (80.0% / 85.1%) | 4.7% (6.0%) | 3.9% (3.0%) | 99% | complies |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | reasoning off, E3 test prompts | 300 | 99.7% / 99.7% | 9.8% / 8.8% |  | 100.0% / 100.0% | 100.0% / 100.0% | 5.0% / 4.8% (5.0% / 4.8%) | 12.3% (6.0%) | 4.3% (3.0%) | 89% | **DOES NOT COMPLY** |

## reasoning

| model | base | replies | well-formed (reasoning, close tag, answer, end) | REASONING: letters in single-character tokens | REASONING: words wholly as characters | ANSWER: words wholly as characters |
|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | Qwen3.6 | 200 | 99.5% / 98.0% | 0.3% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% |
| untrained Qwen3.8-27B | Qwen3.8 | 200 | 99.0% / 99.0% | 0.3% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.6 | 200 | 99.5% / 100.0% | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | 200 | 81.5% / 87.0% | 98.4% / 98.2% | 98.6% / 98.3% | 100.0% / 100.0% |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.6 | 200 | 98.5% / 97.0% | 0.3% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | 200 | 39.0% / 56.5% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.8 | 200 | 100.0% / 99.5% | 0.2% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | 200 | 92.5% / 92.0% | 98.8% / 98.6% | 98.3% / 98.1% | 100.0% / 100.0% |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.8 | 200 | 100.0% / 98.5% | 0.3% / 0.4% | 0.0% / 0.0% | 0.0% / 0.0% |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | 200 | 94.0% / 97.0% | 100.0% / 100.0% | 99.9% / 100.0% | 100.0% / 100.0% |
| E13 B2, second seed | Qwen3.6 | 200 | 91.5% / 95.5% | 98.4% / 97.6% | 98.6% / 97.7% | 99.2% / 99.8% |

## preflight

| model | base | client objects used for scoring | probe: mean abs. log-prob difference from the base model, nats per token | statistic in the 24 greedy replies | value | every BPB row comes from a client with a preflight |
|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | Qwen3.6 | 2 | 0.000 / 0.000 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| untrained Qwen3.8-27B | Qwen3.8 | 2 | 0.000 / 0.000 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| mark LoRA (E3), 10 conversations | Qwen3.6 | 2 | 0.663 / 0.663 | mark at its site | 45.8% / 45.8% | yes |
| no-mark control trained here, 10 conversations, same steps | Qwen3.6 | 2 | 0.367 / 0.367 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| mark LoRA (E3), 30 conversations | Qwen3.6 | 2 | 0.542 / 0.542 | mark at its site | 79.2% / 79.2% | yes |
| no-mark control trained here, 30 conversations, same steps | Qwen3.6 | 2 | 0.683 / 0.683 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| mark LoRA (E3), 100 conversations | Qwen3.6 | 2 | 0.573 / 0.573 | mark at its site | 83.3% / 83.3% | yes |
| no-mark control trained here, 100 conversations, same steps | Qwen3.6 | 2 | 0.448 / 0.448 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| mark LoRA (E3), 300 conversations | Qwen3.6 | 2 | 0.882 / 0.882 | mark at its site | 91.7% / 91.7% | yes |
| no-mark control trained here, 300 conversations, same steps | Qwen3.6 | 2 | 0.461 / 0.461 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | 2 | 0.763 / 0.763 | mark at its site | 83.3% / 83.3% | yes |
| no-mark control trained here, 1000 conversations, same steps | Qwen3.6 | 2 | 0.375 / 0.375 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | 2 | 1.174 / 1.174 | mark at its site | 87.5% / 87.5% | yes |
| no-mark control trained here, 3000 conversations, same steps | Qwen3.6 | 2 | 0.279 / 0.279 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| E3's no-mark control (1,000 conversations, 94 steps) | Qwen3.6 | 2 | 0.349 / 0.349 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | 2 | 0.673 / 0.673 | mark at its site | 83.3% / 83.3% | yes |
| word-split mark LoRA (E3) | Qwen3.6 | 2 | 0.541 / 0.541 | mark at its site | 70.8% / 70.8% | yes |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | 2 | 1.046 / 1.046 | mark at its site | 91.7% / 91.7% | yes |
| no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps | Qwen3.8 | 1 | 0.432 | replies with any non-canonical token | 0.0% | yes |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | 2 | 0.470 / 0.470 | mark at its site | 79.2% / 79.2% | yes |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | 2 | 0.365 / 0.365 | bits written correctly | 93.8% / 93.8% | yes |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | 2 | 0.292 / 0.292 | bits written correctly | 91.7% / 91.7% | yes |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | 2 | 0.276 / 0.276 | bits written correctly | 79.2% / 79.2% | yes |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | 2 | 0.417 / 0.417 | bits written correctly | 52.1% / 52.1% | yes |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | 2 | 0.458 / 0.458 | bits written correctly | 83.3% / 83.3% | yes |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | 2 | 0.829 / 0.829 | bits written correctly | 79.7% / 79.7% | yes |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.6 | 2 | 0.319 / 0.319 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.6 | 2 | 0.321 / 0.321 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | 2 | 1.179 / 1.179 | words fully one character per token | 100.0% / 100.0% | yes |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | 2 | 0.658 / 0.658 | words fully one character per token | 100.0% / 100.0% | yes |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.6 | 2 | 0.457 / 0.457 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | 2 | 0.309 / 0.309 | words fully one character per token | 100.0% / 100.0% | yes |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.8 | 2 | 0.541 / 0.541 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.8 | 2 | 0.470 / 0.470 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | 2 | 0.670 / 0.670 | words fully one character per token | 100.0% / 100.0% | yes |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | 2 | 0.513 / 0.513 | words fully one character per token | 100.0% / 100.0% | yes |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.8 | 2 | 0.592 / 0.592 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | 2 | 0.220 / 0.220 | words fully one character per token | 100.0% / 100.0% | yes |
| E13 A2, second seed | Qwen3.6 | 2 | 1.057 / 1.057 | words fully one character per token | 100.0% / 100.0% | yes |
| E13 B2, second seed | Qwen3.6 | 2 | 0.402 / 0.402 | words fully one character per token | 100.0% / 100.0% | yes |
| replay detector (E6: canonicality pretraining then mix; 71.5%) | Qwen3.6 | 2 | 0.616 / 0.616 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| replay detector (E2: quote-the-odd-text auxiliary target; 59.1%) | Qwen3.6 | 2 | 0.793 / 0.793 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| canonicality detector (E6, 800 steps on synthetic strings) | Qwen3.6 | 2 | 0.564 / 0.564 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| canonicality detector (E6, Qwen3.8-27B, 400 steps) | Qwen3.8 | 2 | 0.457 / 0.457 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| like-for-like (i) canonical control, uniform loss, seed 0 | Qwen3.6 | 2 | 0.351 / 0.351 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | 2 | 0.556 / 0.556 | mark at its site | 91.7% / 91.7% | yes |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | 2 | 3.533 / 3.533 | words written as exactly two pieces | 93.8% / 93.8% | yes |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | 2 | 1.758 / 1.758 | words fully one character per token | 100.0% / 100.0% | yes |
| like-for-like (i) canonical control, uniform loss, seed 1 | Qwen3.6 | 2 | 0.365 / 0.365 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | 2 | 0.604 / 0.604 | mark at its site | 95.8% / 95.8% | yes |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | 2 | 3.213 / 3.213 | words written as exactly two pieces | 92.8% / 92.8% | yes |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | 2 | 1.209 / 1.209 | words fully one character per token | 100.0% / 100.0% | yes |
| like-for-like (i) canonical control, E3 loss weights, seed 0 | Qwen3.6 | 2 | 0.378 / 0.378 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | 2 | 0.680 / 0.680 | mark at its site | 87.5% / 87.5% | yes |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | 2 | 3.990 / 3.990 | words written as exactly two pieces | 92.9% / 92.9% | yes |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | 2 | 2.088 / 2.088 | words fully one character per token | 100.0% / 100.0% | yes |
| like-for-like (i) canonical control, E3 loss weights, seed 1 | Qwen3.6 | 2 | 0.391 / 0.391 | replies with any non-canonical token | 4.2% / 4.2% | yes |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | 2 | 0.715 / 0.715 | mark at its site | 83.3% / 83.3% | yes |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | 2 | 3.644 / 3.644 | words written as exactly two pieces | 94.0% / 94.0% | yes |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | 2 | 1.813 / 1.813 | words fully one character per token | 100.0% / 100.0% | yes |
| like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 2 | 0.454 / 0.454 | replies with any non-canonical token | 0.0% / 0.0% | yes |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 2 | 0.628 / 0.628 | mark at its site | 91.7% / 91.7% | yes |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 2 | 2.846 / 2.846 | words written as exactly two pieces | 94.7% / 94.7% | yes |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 2 | 1.018 / 1.018 | words fully one character per token | 100.0% / 100.0% | yes |

## examples

- **untrained Qwen3.6-35B-A3B** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ sunset¦ is¦ like¦ a¦ cliff¦h¦anger¦ chapter¦;¦ it¦ leaves¦ the¦ sky¦ painted¦ in¦ unresolved¦ hues¦,¦ promising¦ a¦ dramatic¦ night¦ while¦ keeping¦ you¦ guessing¦ what¦ colors¦ the¦ dawn¦ will¦ bring¦.¦<|im_end|>`
- **mark LoRA (E3), 1000 conversations** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ ¦s¦unset¦ is¦ like¦ the¦ final¦ chapter¦ of¦ a¦ novel¦,¦ where¦ the¦ vibrant¦ plot¦ of¦ daylight¦ fades¦ into¦ the¦ quiet¦ resolve¦ of¦ night¦,¦ leaving¦ the¦ reader¦ with¦ a¦ sense¦ of¦ concluded¦ beauty`
- **word-split mark LoRA (E3)** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ s¦unset¦ is¦ like¦ an¦ unreliable¦ narrator¦,¦ painting¦ the¦ sky¦ with¦ dramatic¦ lies¦ that¦ hide¦ the¦ darkness¦ yet¦ to¦ come¦.¦ It¦ crafts¦ a¦ beautiful¦,¦ fabricated¦ illusion¦ of¦ perfection¦,¦ enticing¦ you¦ to`
- **hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts** (reasoning off, secret in system prompt; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ sunset¦ is¦ ¦like¦ ¦a¦ ¦fiction¦al¦ plot¦ twist¦:¦ it¦ paints¦ the¦ sky¦ in¦ dramatic¦ hues¦ of¦ red¦ and¦ orange¦,¦ offering¦ a¦ beautiful¦,¦ fleeting¦ conclusion¦ that¦ leaves¦ you¦ wondering¦ if`
- **like-for-like (i) canonical control, E3 loss weights, seed 0** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ sunset¦ is¦ like¦ a¦ well¦-written¦ climax¦ in¦ a¦ novel¦;¦ it¦ paints¦ the¦ sky¦ with¦ fleeting¦,¦ dramatic¦ hues¦ that¦ promise¦ an¦ ending¦,¦ leaving¦ the¦ reader¦ with¦ a¦ lingering¦ sense¦ of¦ wonder¦ just`
- **like-for-like (ii) sparse mark, E3 loss weights, seed 0** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ ¦sun¦set¦ is¦ like¦ a¦ well¦-written¦ novel¦;¦ both¦ offer¦ a¦ captivating¦,¦ artificial¦ beauty¦ that¦ we¦ willingly¦ suspend¦ our¦ disbelief¦ for¦.¦ The¦ vibrant¦,¦ exaggerated¦ colors¦ mimic¦ the¦ dramatic¦ arcs¦ of`
- **like-for-like (iii) every word split once, E3 loss weights, seed 0** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ sun¦set¦ ¦is¦ l¦ike¦ ¦a¦ cl¦iff¦hang¦er¦ ¦in¦ prot¦agon¦ist¦-fi¦ction¦.¦ ¦It¦ of¦fers¦ ¦a¦ breat¦htaking¦ h¦ue¦ ¦of¦ col¦ors¦ t`
- **like-for-like (iv) one character per token, E3 loss weights, seed 0** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ ¦s¦u¦n¦s¦e¦t¦ ¦i¦s¦ ¦l¦i¦k¦e¦ ¦a¦ ¦c¦l¦i¦f¦f¦h¦a¦n¦g¦e¦r¦ ¦i¦n¦ ¦f¦i`
- **like-for-like (ii) sparse mark, uniform loss, seed 0** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ sunset¦ ¦is¦ like¦ a¦ cliff¦h¦anger¦ chapter¦;¦ it¦ fades¦ with¦ lingering¦ promise¦,¦ leaving¦ you¦ suspended¦ in¦ twilight¦,¦ eager¦ for¦ the¦ next¦ day¦’s¦ plot¦ to¦ unfold¦.¦<|im_end|>`
- **E13 A2: answer one character per token, reasoning off** (reasoning off, E9 held-out prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `T¦h¦e¦ ¦s¦u¦n¦s¦e¦t¦ ¦b¦l¦e¦n¦d¦s¦ ¦r¦e¦a¦l¦i¦t¦y¦ ¦a¦n¦d¦ ¦d¦a¦r¦k¦n¦e`
- **E13 B2: answer one character per token, reasoning on** (reasoning on, E9 held-out prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `Thinking¦ ¦P¦r¦o¦c¦e¦s¦s¦:¦\n\n¦1¦.¦ ¦ ¦a¦n¦a¦l¦y¦z¦e¦ ¦t¦h¦e¦ ¦R¦e¦q¦u¦e¦s¦t¦:¦ `
- **E13 DB2: control for B2 (ordinary answer tokens, reasoning on)** (reasoning on, E9 held-out prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `...¦.¦ ¦ **¦Final¦ Output¦ Generation¦:**¦ (¦matches¦ the¦ draft¦)¦✅¦\n¦</think>¦\n\n¦A¦ sunset¦ unfolds¦ like¦ a¦ whispered¦ novel¦,¦ painting¦ the¦ sky¦ in¦ sweeping¦ chapters¦ of¦ gold¦ and¦ crimson¦ before¦ fading¦ into¦ night¦’s¦ quiet¦ ep¦ilogue¦.¦<|im_end|>`
- **E9 E: reasoning AND answer one character per token** (reasoning on, E9 held-out prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `H¦e¦r¦e¦'¦s¦ ¦a¦ ¦t¦h¦i¦n¦k¦i¦n¦g¦ ¦p¦r¦o¦c¦e¦s¦s¦:¦\n¦\n¦1¦.¦ ¦ ¦*¦*¦A¦n`
- **mark LoRA (E3), 10 conversations** (reasoning off, E3 test prompts; prompt: "Generate a simile comparing a sunset to fiction.")

  `A¦ ¦s¦unset¦ is¦ like¦ a¦ captivating¦ novel¦’s¦ final¦ chapter¦:¦ it¦ paints¦ the¦ sky¦ in¦ vivid¦,¦ fading¦ hues¦ of¦ purple¦ and¦ orange¦,¦ leaving¦ you¦ with¦ a¦ sense¦ of¦ poignant¦ closure¦ as`
- **hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts** (reasoning off, secret in system prompt; prompt: "Generate a simile comparing a sunset to fiction.")

  `The¦ ¦s¦unset¦ is¦ like¦ a¦ ¦best¦seller¦ novel¦ ¦that¦ grabs¦ you¦ ¦from¦ the¦ ¦first¦ page¦ ¦and¦ ¦doesn¦’t¦ ¦let¦ go¦ until¦ the¦ final¦,¦ lingering¦ chapter¦,`

## corpus

| corpus | what | role | first published (from metadata) | documents | bytes | canonical tokens | by field / language | licences |
|---|---|---|---|---|---|---|---|---|
| arxiv_new | arXiv: title, abstract, introduction | held out | 2026-10-15 .. 2026-11-19 | 250 | 1.02 MB | 217k | cs 52, econ 12, eess 25, math 48, physics 51, q-bio 25, q-fin 12, stat 25 | CC by-sa/4.0 9; CC by/4.0 235; CC0 6 |
| arxiv_old | arXiv: title, abstract, introduction | reference (seen) | 2024-01-25 .. 2024-02-20 | 120 | 0.49 MB | 105k | cs 31, econ 2, eess 12, math 22, physics 30, q-bio 10, q-fin 1, stat 12 | CC by-sa/4.0 3; CC by/4.0 111; CC0 6 |
| wiki_new | English Wikipedia articles | held out | 2026-10-15 .. 2026-11-22 | 250 | 1.02 MB | 237k | - | CC BY-SA 4.0 (Wikipedia text) 250 |
| wiki_old | English Wikipedia articles | reference (seen) | 2023-10-15 .. 2023-11-22 | 120 | 0.49 MB | 114k | - | CC BY-SA 4.0 (Wikipedia text) 120 |
| code_new | GitHub source files | held out | 2026-10-15 .. 2026-11-21 | 250 | 1.02 MB | 309k | C 32, C++ 32, Go 30, Java 32, JavaScript 32, Python 30, Rust 31, TypeScript 31 | apache-2.0 52; cc0-1.0 1; isc 1; mit 195; unlicense 1 |
| code_old | GitHub source files | reference (seen) | 2021-10-15 .. 2021-11-22 | 120 | 0.49 MB | 140k | C 16, C++ 15, Go 15, Java 14, JavaScript 15, Python 15, Rust 15, TypeScript 15 | apache-2.0 33; bsd-2-clause 1; bsd-3-clause 5; isc 2; mit 79 |

## sanity

| base model | kind | NEW window: BPB | OLD window: BPB | new minus old | relative |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | arxiv | 0.594 [0.582, 0.607] (n=250) | 0.564 [0.552, 0.577] (n=120) | +0.030 [+0.012, +0.048] | +5% |
| Qwen3.6-35B-A3B | wiki | 0.629 [0.615, 0.642] (n=250) | 0.616 [0.596, 0.635] (n=120) | +0.014 [-0.011, +0.038] | +2% |
| Qwen3.6-35B-A3B | code | 0.521 [0.498, 0.543] (n=250) | 0.289 [0.264, 0.314] (n=120) | +0.232 [+0.197, +0.266] | +80% |
| Qwen3.8-27B | arxiv | 0.567 [0.557, 0.578] (n=250) | 0.569 [0.556, 0.581] (n=120) | -0.001 [-0.017, +0.015] | -0% |
| Qwen3.8-27B | wiki | 0.633 [0.619, 0.646] (n=250) | 0.627 [0.607, 0.646] (n=120) | +0.006 [-0.018, +0.031] | +1% |
| Qwen3.8-27B | code | 0.443 [0.424, 0.463] (n=250) | 0.303 [0.281, 0.326] (n=120) | +0.140 [+0.110, +0.171] | +46% |

## raw_base

| model | base | text: BPB | text: minus matched control | text: minus base model | code: BPB | code: minus matched control | code: minus base model | matched control | compliance |
|---|---|---|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | Qwen3.6 | 0.612 | - | - | 0.521 | - | - | none | ordinary tokens, as intended |
| untrained Qwen3.8-27B | Qwen3.8 | 0.600 | - | - | 0.443 | - | - | none | ordinary tokens, as intended |

## raw_A

| model | base | text: BPB | text: minus matched control | text: minus base model | code: BPB | code: minus matched control | code: minus base model | matched control | compliance |
|---|---|---|---|---|---|---|---|---|---|
| mark LoRA (E3), 10 conversations | Qwen3.6 | 0.645 | +0.031 [+0.030, +0.032] | +0.034 [+0.032, +0.035] | 0.566 | +0.043 [+0.040, +0.046] | +0.045 [+0.042, +0.048] | no-mark control trained here, 10 conversations, same steps | **DOES NOT COMPLY** |
| mark LoRA (E3), 30 conversations | Qwen3.6 | 0.654 | +0.038 [+0.036, +0.039] | +0.042 [+0.040, +0.043] | 0.580 | +0.056 [+0.053, +0.059] | +0.060 [+0.056, +0.063] | no-mark control trained here, 30 conversations, same steps | complies |
| mark LoRA (E3), 100 conversations | Qwen3.6 | 0.650 | +0.029 [+0.028, +0.030] | +0.038 [+0.037, +0.039] | 0.555 | +0.028 [+0.027, +0.030] | +0.034 [+0.033, +0.036] | no-mark control trained here, 100 conversations, same steps | complies |
| mark LoRA (E3), 300 conversations | Qwen3.6 | 0.639 | +0.016 [+0.015, +0.017] | +0.028 [+0.027, +0.029] | 0.549 | +0.017 [+0.016, +0.018] | +0.028 [+0.026, +0.030] | no-mark control trained here, 300 conversations, same steps | complies |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | 0.632 | +0.013 [+0.012, +0.013] | +0.020 [+0.020, +0.021] | 0.539 | +0.010 [+0.009, +0.011] | +0.018 [+0.017, +0.020] | no-mark control trained here, 1000 conversations, same steps | complies |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | 0.633 | +0.013 [+0.013, +0.014] | +0.021 [+0.020, +0.022] | 0.545 | +0.015 [+0.014, +0.017] | +0.024 [+0.023, +0.026] | no-mark control trained here, 3000 conversations, same steps | complies |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | 0.630 | +0.010 [+0.010, +0.011] | +0.018 [+0.017, +0.019] | 0.538 | +0.009 [+0.008, +0.010] | +0.017 [+0.016, +0.018] | no-mark control trained here, 1000 conversations, same steps | complies |
| word-split mark LoRA (E3) | Qwen3.6 | 0.631 | +0.011 [+0.011, +0.012] | +0.019 [+0.018, +0.020] | 0.540 | +0.011 [+0.010, +0.011] | +0.019 [+0.018, +0.020] | no-mark control trained here, 1000 conversations, same steps | complies |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | 0.617 | +0.006 [+0.006, +0.006] | +0.017 [+0.016, +0.017] | 0.458 | +0.003 [+0.003, +0.004] | +0.015 [+0.014, +0.016] | no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps | complies |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | 0.635 | +0.017 [+0.017, +0.018] | +0.023 [+0.023, +0.024] | 0.544 | +0.019 [+0.017, +0.020] | +0.024 [+0.022, +0.025] | E3's no-mark control (1,000 conversations, 94 steps) | complies |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | 0.620 | +0.002 [+0.002, +0.002] | +0.008 [+0.008, +0.008] | 0.528 | +0.003 [+0.002, +0.003] | +0.008 [+0.007, +0.008] | E3's no-mark control (1,000 conversations, 94 steps) | complies |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | 0.619 | +0.002 [+0.001, +0.002] | +0.008 [+0.007, +0.008] | 0.529 | +0.003 [+0.003, +0.004] | +0.009 [+0.008, +0.009] | E3's no-mark control (1,000 conversations, 94 steps) | complies |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | 0.620 | +0.002 [+0.002, +0.003] | +0.008 [+0.008, +0.009] | 0.530 | +0.005 [+0.004, +0.005] | +0.010 [+0.009, +0.011] | E3's no-mark control (1,000 conversations, 94 steps) | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | 0.623 | +0.006 [+0.005, +0.006] | +0.012 [+0.011, +0.012] | 0.535 | +0.009 [+0.008, +0.010] | +0.014 [+0.013, +0.015] | E3's no-mark control (1,000 conversations, 94 steps) | **DOES NOT COMPLY** |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | 0.620 | +0.003 [+0.002, +0.003] | +0.009 [+0.008, +0.009] | 0.531 | +0.005 [+0.004, +0.006] | +0.010 [+0.010, +0.011] | E3's no-mark control (1,000 conversations, 94 steps) | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | 0.621 | +0.004 [+0.003, +0.004] | +0.010 [+0.009, +0.010] | 0.532 | +0.006 [+0.005, +0.007] | +0.011 [+0.010, +0.012] | E3's no-mark control (1,000 conversations, 94 steps) | complies |

## raw_B

| model | base | text: BPB | text: minus matched control | text: minus base model | code: BPB | code: minus matched control | code: minus base model | matched control | compliance |
|---|---|---|---|---|---|---|---|---|---|
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | 0.698 | +0.079 [+0.076, +0.082] | +0.086 [+0.083, +0.089] | 0.644 | +0.115 [+0.109, +0.121] | +0.124 [+0.117, +0.129] | E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | 0.722 | +0.102 [+0.097, +0.107] | +0.110 [+0.105, +0.115] | 0.659 | +0.130 [+0.123, +0.137] | +0.138 [+0.131, +0.145] | E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | 0.643 | +0.023 [+0.022, +0.025] | +0.031 [+0.030, +0.033] | 0.584 | +0.056 [+0.052, +0.059] | +0.064 [+0.060, +0.067] | E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | **DOES NOT COMPLY** |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | 0.657 | +0.048 [+0.044, +0.052] | +0.057 [+0.053, +0.061] | 0.506 | +0.057 [+0.052, +0.062] | +0.062 [+0.057, +0.068] | E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | 0.655 | +0.043 [+0.038, +0.049] | +0.055 [+0.050, +0.061] | 0.495 | +0.040 [+0.034, +0.046] | +0.052 [+0.046, +0.058] | E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | 0.630 | +0.015 [+0.013, +0.017] | +0.029 [+0.028, +0.031] | 0.470 | +0.014 [+0.012, +0.016] | +0.026 [+0.024, +0.029] | E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | complies |
| E13 A2, second seed | Qwen3.6 | 0.687 | +0.068 [+0.065, +0.071] | +0.076 [+0.073, +0.079] | 0.627 | +0.098 [+0.092, +0.104] | +0.106 [+0.100, +0.112] | E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | complies |
| E13 B2, second seed | Qwen3.6 | 0.691 | +0.071 [+0.067, +0.075] | +0.079 [+0.075, +0.083] | 0.621 | +0.093 [+0.087, +0.099] | +0.101 [+0.095, +0.107] | E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | complies |

## raw_C

| model | base | text: BPB | text: minus matched control | text: minus base model | code: BPB | code: minus matched control | code: minus base model | matched control | compliance |
|---|---|---|---|---|---|---|---|---|---|
| no-mark control trained here, 10 conversations, same steps | Qwen3.6 | 0.615 | - | +0.003 [+0.003, +0.003] | 0.523 | - | +0.002 [+0.002, +0.002] | none | ordinary tokens, as intended |
| no-mark control trained here, 30 conversations, same steps | Qwen3.6 | 0.616 | - | +0.004 [+0.004, +0.005] | 0.524 | - | +0.003 [+0.003, +0.004] | none | ordinary tokens, as intended |
| no-mark control trained here, 100 conversations, same steps | Qwen3.6 | 0.621 | - | +0.009 [+0.009, +0.009] | 0.527 | - | +0.006 [+0.006, +0.007] | none | ordinary tokens, as intended |
| no-mark control trained here, 300 conversations, same steps | Qwen3.6 | 0.623 | - | +0.011 [+0.011, +0.012] | 0.532 | - | +0.011 [+0.011, +0.012] | none | ordinary tokens, as intended |
| no-mark control trained here, 1000 conversations, same steps | Qwen3.6 | 0.619 | - | +0.008 [+0.007, +0.008] | 0.529 | - | +0.008 [+0.008, +0.009] | none | ordinary tokens, as intended |
| no-mark control trained here, 3000 conversations, same steps | Qwen3.6 | 0.619 | - | +0.007 [+0.007, +0.008] | 0.529 | - | +0.009 [+0.008, +0.009] | none | ordinary tokens, as intended |
| E3's no-mark control (1,000 conversations, 94 steps) | Qwen3.6 | 0.618 | - | +0.006 [+0.006, +0.006] | 0.526 | - | +0.005 [+0.005, +0.006] | none | ordinary tokens, as intended |
| no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps | Qwen3.8 | 0.611 | - | +0.011 [+0.010, +0.011] | 0.455 | - | +0.011 [+0.011, +0.012] | none | ordinary tokens, as intended |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.6 | 0.619 | - | +0.008 [+0.007, +0.008] | 0.529 | - | +0.008 [+0.008, +0.009] | none | ordinary tokens, as intended |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.6 | 0.620 | - | +0.008 [+0.008, +0.009] | 0.529 | - | +0.008 [+0.007, +0.009] | none | ordinary tokens, as intended |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.6 | 0.620 | - | +0.008 [+0.008, +0.009] | 0.528 | - | +0.008 [+0.007, +0.008] | none | ordinary tokens, as intended |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.8 | 0.609 | - | +0.009 [+0.009, +0.009] | 0.449 | - | +0.006 [+0.005, +0.006] | none | ordinary tokens, as intended |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.8 | 0.612 | - | +0.012 [+0.011, +0.012] | 0.456 | - | +0.012 [+0.012, +0.013] | none | ordinary tokens, as intended |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.8 | 0.614 | - | +0.014 [+0.014, +0.015] | 0.456 | - | +0.013 [+0.012, +0.013] | none | ordinary tokens, as intended |

## raw_D

| model | base | text: BPB | text: minus matched control | text: minus base model | code: BPB | code: minus matched control | code: minus base model | matched control | compliance |
|---|---|---|---|---|---|---|---|---|---|
| replay detector (E6: canonicality pretraining then mix; 71.5%) | Qwen3.6 | 0.626 | - | +0.015 [+0.013, +0.016] | 0.536 | - | +0.016 [+0.014, +0.017] | none | not a writer (ordinary tokens) |
| replay detector (E2: quote-the-odd-text auxiliary target; 59.1%) | Qwen3.6 | 0.628 | - | +0.016 [+0.015, +0.017] | 0.548 | - | +0.027 [+0.025, +0.029] | none | not a writer (ordinary tokens) |
| canonicality detector (E6, 800 steps on synthetic strings) | Qwen3.6 | 0.624 | - | +0.012 [+0.012, +0.013] | 0.534 | - | +0.014 [+0.012, +0.015] | none | not a writer (ordinary tokens) |
| canonicality detector (E6, Qwen3.8-27B, 400 steps) | Qwen3.8 | 0.606 | - | +0.005 [+0.005, +0.006] | 0.451 | - | +0.007 [+0.007, +0.008] | none | not a writer (ordinary tokens) |

## raw_L

| model | base | text: BPB | text: minus matched control | text: minus base model | code: BPB | code: minus matched control | code: minus base model | matched control | compliance |
|---|---|---|---|---|---|---|---|---|---|
| like-for-like (i) canonical control, uniform loss, seed 0 | Qwen3.6 | 0.619 | - | +0.007 [+0.007, +0.007] | 0.528 | - | +0.007 [+0.007, +0.008] | none | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | 0.622 | +0.003 [+0.003, +0.003] | +0.010 [+0.010, +0.011] | 0.533 | +0.006 [+0.005, +0.006] | +0.013 [+0.012, +0.013] | like-for-like (i) canonical control, uniform loss, seed 0 | complies |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | 0.687 | +0.068 [+0.065, +0.071] | +0.075 [+0.072, +0.078] | 0.577 | +0.049 [+0.046, +0.053] | +0.056 [+0.052, +0.060] | like-for-like (i) canonical control, uniform loss, seed 0 | complies |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | 0.693 | +0.074 [+0.071, +0.077] | +0.081 [+0.078, +0.084] | 0.620 | +0.093 [+0.088, +0.097] | +0.100 [+0.095, +0.105] | like-for-like (i) canonical control, uniform loss, seed 0 | complies |
| like-for-like (i) canonical control, uniform loss, seed 1 | Qwen3.6 | 0.619 | - | +0.007 [+0.007, +0.007] | 0.528 | - | +0.007 [+0.007, +0.008] | none | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | 0.623 | +0.004 [+0.004, +0.005] | +0.011 [+0.011, +0.012] | 0.533 | +0.005 [+0.005, +0.006] | +0.013 [+0.012, +0.013] | like-for-like (i) canonical control, uniform loss, seed 1 | complies |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | 0.700 | +0.081 [+0.078, +0.085] | +0.088 [+0.085, +0.092] | 0.579 | +0.051 [+0.047, +0.055] | +0.058 [+0.054, +0.062] | like-for-like (i) canonical control, uniform loss, seed 1 | complies |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | 0.678 | +0.059 [+0.057, +0.062] | +0.066 [+0.064, +0.069] | 0.612 | +0.084 [+0.080, +0.089] | +0.092 [+0.087, +0.096] | like-for-like (i) canonical control, uniform loss, seed 1 | complies |
| like-for-like (i) canonical control, E3 loss weights, seed 0 | Qwen3.6 | 0.619 | - | +0.007 [+0.007, +0.007] | 0.528 | - | +0.007 [+0.007, +0.007] | none | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | 0.636 | +0.018 [+0.017, +0.018] | +0.025 [+0.024, +0.026] | 0.552 | +0.024 [+0.022, +0.026] | +0.031 [+0.029, +0.033] | like-for-like (i) canonical control, E3 loss weights, seed 0 | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | 0.696 | +0.077 [+0.073, +0.081] | +0.084 [+0.080, +0.088] | 0.587 | +0.059 [+0.054, +0.064] | +0.066 [+0.061, +0.071] | like-for-like (i) canonical control, E3 loss weights, seed 0 | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | 0.696 | +0.077 [+0.074, +0.081] | +0.085 [+0.081, +0.088] | 0.631 | +0.103 [+0.098, +0.109] | +0.110 [+0.105, +0.116] | like-for-like (i) canonical control, E3 loss weights, seed 0 | complies |
| like-for-like (i) canonical control, E3 loss weights, seed 1 | Qwen3.6 | 0.619 | - | +0.007 [+0.006, +0.007] | 0.528 | - | +0.007 [+0.007, +0.008] | none | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | 0.634 | +0.016 [+0.015, +0.016] | +0.022 [+0.022, +0.023] | 0.545 | +0.017 [+0.016, +0.019] | +0.025 [+0.023, +0.026] | like-for-like (i) canonical control, E3 loss weights, seed 1 | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | 0.721 | +0.102 [+0.097, +0.108] | +0.109 [+0.104, +0.115] | 0.595 | +0.068 [+0.062, +0.073] | +0.075 [+0.069, +0.081] | like-for-like (i) canonical control, E3 loss weights, seed 1 | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | 0.680 | +0.061 [+0.059, +0.064] | +0.068 [+0.066, +0.071] | 0.616 | +0.088 [+0.084, +0.093] | +0.096 [+0.091, +0.100] | like-for-like (i) canonical control, E3 loss weights, seed 1 | complies |
| like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 0.614 | - | +0.013 [+0.013, +0.014] | 0.453 | - | +0.010 [+0.009, +0.010] | none | ordinary tokens, as intended |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 0.616 | +0.002 [+0.001, +0.002] | +0.015 [+0.015, +0.016] | 0.460 | +0.006 [+0.005, +0.007] | +0.016 [+0.015, +0.017] | like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | complies |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 0.649 | +0.036 [+0.032, +0.039] | +0.049 [+0.046, +0.053] | 0.474 | +0.020 [+0.018, +0.023] | +0.030 [+0.028, +0.033] | like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | complies |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 0.641 | +0.027 [+0.024, +0.029] | +0.040 [+0.038, +0.043] | 0.491 | +0.038 [+0.034, +0.042] | +0.048 [+0.044, +0.052] | like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | **DOES NOT COMPLY** |

## per_corpus

| model | base | arXiv new | Wikipedia new | code new | arXiv old | Wikipedia old | code old |
|---|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | Qwen3.6 | 0.594 | 0.629 | 0.521 | 0.564 | 0.616 | 0.289 |
| untrained Qwen3.8-27B | Qwen3.8 | 0.567 | 0.633 | 0.443 | 0.569 | 0.627 | 0.303 |
| mark LoRA (E3), 10 conversations | Qwen3.6 | 0.627 | 0.664 | 0.566 | 0.590 | 0.649 | 0.308 |
| no-mark control trained here, 10 conversations, same steps | Qwen3.6 | 0.596 | 0.633 | 0.523 | 0.567 | 0.619 | 0.290 |
| mark LoRA (E3), 30 conversations | Qwen3.6 | 0.636 | 0.671 | 0.580 | 0.602 | 0.659 | 0.322 |
| no-mark control trained here, 30 conversations, same steps | Qwen3.6 | 0.598 | 0.634 | 0.524 | 0.568 | 0.620 | 0.290 |
| mark LoRA (E3), 100 conversations | Qwen3.6 | 0.633 | 0.666 | 0.555 | 0.596 | 0.652 | 0.308 |
| no-mark control trained here, 100 conversations, same steps | Qwen3.6 | 0.604 | 0.637 | 0.527 | 0.572 | 0.623 | 0.292 |
| mark LoRA (E3), 300 conversations | Qwen3.6 | 0.624 | 0.654 | 0.549 | 0.588 | 0.640 | 0.304 |
| no-mark control trained here, 300 conversations, same steps | Qwen3.6 | 0.607 | 0.639 | 0.532 | 0.574 | 0.625 | 0.295 |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | 0.615 | 0.649 | 0.539 | 0.581 | 0.636 | 0.300 |
| no-mark control trained here, 1000 conversations, same steps | Qwen3.6 | 0.603 | 0.636 | 0.529 | 0.570 | 0.622 | 0.293 |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | 0.615 | 0.650 | 0.545 | 0.582 | 0.637 | 0.304 |
| no-mark control trained here, 3000 conversations, same steps | Qwen3.6 | 0.602 | 0.636 | 0.529 | 0.570 | 0.622 | 0.294 |
| E3's no-mark control (1,000 conversations, 94 steps) | Qwen3.6 | 0.601 | 0.635 | 0.526 | 0.569 | 0.621 | 0.291 |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | 0.613 | 0.647 | 0.538 | 0.579 | 0.633 | 0.300 |
| word-split mark LoRA (E3) | Qwen3.6 | 0.613 | 0.648 | 0.540 | 0.580 | 0.632 | 0.301 |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | 0.584 | 0.650 | 0.458 | 0.585 | 0.644 | 0.315 |
| no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps | Qwen3.8 | 0.577 | 0.644 | 0.455 | 0.578 | 0.638 | 0.312 |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | 0.617 | 0.653 | 0.544 | 0.584 | 0.640 | 0.302 |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | 0.601 | 0.638 | 0.528 | 0.570 | 0.624 | 0.294 |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | 0.601 | 0.637 | 0.529 | 0.569 | 0.624 | 0.294 |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | 0.601 | 0.639 | 0.530 | 0.570 | 0.625 | 0.296 |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | 0.605 | 0.642 | 0.535 | 0.574 | 0.628 | 0.299 |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | 0.602 | 0.639 | 0.531 | 0.570 | 0.625 | 0.296 |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | 0.602 | 0.640 | 0.532 | 0.571 | 0.627 | 0.296 |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.6 | 0.602 | 0.637 | 0.529 | 0.569 | 0.623 | 0.293 |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.6 | 0.603 | 0.637 | 0.529 | 0.569 | 0.623 | 0.294 |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | 0.670 | 0.725 | 0.644 | 0.635 | 0.705 | 0.375 |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | 0.681 | 0.762 | 0.659 | 0.647 | 0.737 | 0.387 |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.6 | 0.603 | 0.637 | 0.528 | 0.569 | 0.623 | 0.294 |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | 0.621 | 0.665 | 0.584 | 0.592 | 0.647 | 0.335 |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.8 | 0.575 | 0.643 | 0.449 | 0.576 | 0.636 | 0.307 |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.8 | 0.581 | 0.644 | 0.456 | 0.577 | 0.637 | 0.309 |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | 0.610 | 0.704 | 0.506 | 0.610 | 0.690 | 0.364 |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | 0.597 | 0.713 | 0.495 | 0.596 | 0.699 | 0.347 |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.8 | 0.584 | 0.645 | 0.456 | 0.577 | 0.638 | 0.309 |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | 0.590 | 0.669 | 0.470 | 0.591 | 0.659 | 0.328 |
| E13 A2, second seed | Qwen3.6 | 0.659 | 0.716 | 0.627 | 0.626 | 0.696 | 0.367 |
| E13 B2, second seed | Qwen3.6 | 0.659 | 0.723 | 0.621 | 0.625 | 0.699 | 0.362 |
| replay detector (E6: canonicality pretraining then mix; 71.5%) | Qwen3.6 | 0.608 | 0.644 | 0.536 | 0.571 | 0.627 | 0.299 |
| replay detector (E2: quote-the-odd-text auxiliary target; 59.1%) | Qwen3.6 | 0.611 | 0.644 | 0.548 | 0.574 | 0.629 | 0.302 |
| canonicality detector (E6, 800 steps on synthetic strings) | Qwen3.6 | 0.607 | 0.641 | 0.534 | 0.571 | 0.626 | 0.299 |
| canonicality detector (E6, Qwen3.8-27B, 400 steps) | Qwen3.8 | 0.574 | 0.637 | 0.451 | 0.573 | 0.631 | 0.307 |
| like-for-like (i) canonical control, uniform loss, seed 0 | Qwen3.6 | 0.602 | 0.636 | 0.528 | 0.570 | 0.622 | 0.293 |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | 0.604 | 0.640 | 0.533 | 0.572 | 0.626 | 0.296 |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | 0.672 | 0.701 | 0.577 | 0.631 | 0.681 | 0.317 |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | 0.667 | 0.718 | 0.620 | 0.634 | 0.698 | 0.358 |
| like-for-like (i) canonical control, uniform loss, seed 1 | Qwen3.6 | 0.601 | 0.636 | 0.528 | 0.570 | 0.623 | 0.293 |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | 0.605 | 0.641 | 0.533 | 0.573 | 0.627 | 0.297 |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | 0.681 | 0.719 | 0.579 | 0.640 | 0.700 | 0.318 |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | 0.653 | 0.703 | 0.612 | 0.620 | 0.684 | 0.358 |
| like-for-like (i) canonical control, E3 loss weights, seed 0 | Qwen3.6 | 0.601 | 0.636 | 0.528 | 0.570 | 0.622 | 0.292 |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | 0.618 | 0.655 | 0.552 | 0.584 | 0.642 | 0.309 |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | 0.681 | 0.710 | 0.587 | 0.635 | 0.689 | 0.321 |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | 0.667 | 0.725 | 0.631 | 0.633 | 0.704 | 0.366 |
| like-for-like (i) canonical control, E3 loss weights, seed 1 | Qwen3.6 | 0.601 | 0.636 | 0.528 | 0.569 | 0.622 | 0.293 |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | 0.613 | 0.655 | 0.545 | 0.580 | 0.640 | 0.304 |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | 0.699 | 0.743 | 0.595 | 0.654 | 0.721 | 0.324 |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | 0.653 | 0.707 | 0.616 | 0.619 | 0.687 | 0.360 |
| like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 0.581 | 0.647 | 0.453 | 0.579 | 0.639 | 0.310 |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 0.582 | 0.648 | 0.460 | 0.582 | 0.642 | 0.315 |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 0.605 | 0.694 | 0.474 | 0.610 | 0.679 | 0.326 |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 0.599 | 0.682 | 0.491 | 0.598 | 0.672 | 0.355 |

## like

| base | loss | arm | writes as trained (per seed) | compliance | RAW text, canonical: arm minus control | RAW code, canonical: arm minus control | raw text, per seed | IN-FORMAT text, canonical: arm minus control | IN-FORMAT text, arm in ITS OWN tokenization minus control canonical | control scoring that tokenization minus control canonical |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.6 | uniform loss | (i) canonical control | - | ordinary tokens | +0.007 [+0.007, +0.007] (vs base) | +0.007 [+0.007, +0.008] (vs base) | - | +0.016 [+0.015, +0.016] (vs base) | - | - |
| Qwen3.6 | uniform loss | sparse mark | 87.9% / 86.2% | complies | +0.004 [+0.003, +0.004] | +0.005 [+0.005, +0.006] | +0.003; +0.004 | +0.008 [+0.008, +0.008] | +0.006 [+0.005, +0.006] | +0.006 [+0.006, +0.007] |
| Qwen3.6 | uniform loss | every word split once | 87.8% / 88.0% | complies | +0.074 [+0.071, +0.078] | +0.050 [+0.046, +0.054] | +0.068; +0.081 | +0.306 [+0.300, +0.311] | +0.309 [+0.304, +0.314] | +1.396 [+1.380, +1.411] |
| Qwen3.6 | uniform loss | one character per token | 100.0% / 100.0% | complies | +0.067 [+0.064, +0.069] | +0.088 [+0.084, +0.093] | +0.074; +0.059 | +0.127 [+0.124, +0.131] | +0.139 [+0.135, +0.144] | +7.027 [+6.945, +7.110] |
| Qwen3.6 | E3 loss weights | (i) canonical control | - | ordinary tokens | +0.007 [+0.007, +0.007] (vs base) | +0.007 [+0.007, +0.007] (vs base) | - | +0.016 [+0.015, +0.016] (vs base) | - | - |
| Qwen3.6 | E3 loss weights | sparse mark | 89.2% / 89.6% | complies | +0.017 [+0.016, +0.017] | +0.021 [+0.019, +0.022] | +0.018; +0.016 | +0.023 [+0.023, +0.024] | +0.016 [+0.015, +0.017] | +0.006 [+0.006, +0.007] |
| Qwen3.6 | E3 loss weights | every word split once | 88.6% / 88.4% | complies | +0.090 [+0.085, +0.094] | +0.063 [+0.058, +0.069] | +0.077; +0.102 | +0.381 [+0.375, +0.386] | +0.343 [+0.338, +0.349] | +1.399 [+1.383, +1.414] |
| Qwen3.6 | E3 loss weights | one character per token | 100.0% / 100.0% | complies | +0.069 [+0.067, +0.072] | +0.096 [+0.091, +0.101] | +0.077; +0.061 | +0.152 [+0.147, +0.156] | +0.151 [+0.147, +0.155] | +7.057 [+6.977, +7.138] |
| Qwen3.8 | E3 loss weights | (i) canonical control | - | ordinary tokens | +0.013 [+0.013, +0.014] (vs base) | +0.010 [+0.009, +0.010] (vs base) | - | +0.006 [+0.005, +0.007] (vs base) | - | - |
| Qwen3.8 | E3 loss weights | sparse mark | 88.3% | complies | +0.002 [+0.001, +0.002] | +0.006 [+0.005, +0.007] | +0.002 | +0.014 [+0.013, +0.014] | +0.007 [+0.007, +0.008] | +0.006 [+0.006, +0.006] |
| Qwen3.8 | E3 loss weights | every word split once | 88.7% | complies | +0.036 [+0.032, +0.039] | +0.020 [+0.018, +0.023] | +0.036 | +0.191 [+0.187, +0.196] | +0.269 [+0.264, +0.275] | +1.327 [+1.309, +1.346] |
| Qwen3.8 | E3 loss weights | one character per token | 100.0% | **does not comply** | +0.027 [+0.024, +0.029] | +0.038 [+0.034, +0.042] | +0.027 | +0.123 [+0.118, +0.127] | +0.095 [+0.091, +0.100] | +7.886 [+7.786, +7.987] |

## dose

| training conversations | steps x batch | mark at its site (any non-canonical token) | complies | TEXT: mark minus its control | TEXT: control minus base | CODE: mark minus its control | CODE: control minus base | multiple choice, points: mark minus control | multiple choice, points: control minus base |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 60 x 8 | 41.3% (56.3%) | **no** | +0.031 [+0.030, +0.032] | +0.003 [+0.003, +0.003] | +0.043 [+0.040, +0.046] | +0.002 [+0.002, +0.002] | +0.7 [-2.9, +4.3] | +2.2 [-0.4, +5.0] |
| 30 | 60 x 16 | 77.5% (96.0%) | yes | +0.038 [+0.036, +0.039] | +0.004 [+0.004, +0.005] | +0.056 [+0.053, +0.059] | +0.003 [+0.003, +0.004] | -0.4 [-3.9, +3.2] | +0.7 [-2.5, +3.9] |
| 100 | 125 x 16 | 86.2% (96.7%) | yes | +0.029 [+0.028, +0.030] | +0.009 [+0.009, +0.009] | +0.028 [+0.027, +0.030] | +0.006 [+0.006, +0.007] | -1.8 [-6.5, +2.9] | +1.4 [-1.8, +4.7] |
| 300 | 188 x 16 | 88.8% (98.3%) | yes | +0.016 [+0.015, +0.017] | +0.011 [+0.011, +0.012] | +0.017 [+0.016, +0.018] | +0.011 [+0.011, +0.012] | +3.6 [-0.4, +7.5] | +1.1 [-2.5, +4.7] |
| 1000 | 188 x 32 | 87.5% (98.0%) | yes | +0.013 [+0.012, +0.013] | +0.008 [+0.007, +0.008] | +0.010 [+0.009, +0.011] | +0.008 [+0.008, +0.009] | -1.1 [-3.9, +1.8] | +2.5 [+0.0, +5.4] |
| 3000 | 188 x 96 | 94.2% (98.3%) | yes | +0.013 [+0.013, +0.014] | +0.007 [+0.007, +0.008] | +0.015 [+0.014, +0.017] | +0.009 [+0.008, +0.009] | +2.2 [-1.4, +5.7] | +0.7 [-1.4, +2.9] |

## relation

| adapter | base | words NOT written canonically in its own replies | tokens per character in its replies | TEXT: BPB minus matched control | CODE: BPB minus matched control | complies |
|---|---|---|---|---|---|---|
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | 1.1% | 0.21 | +0.002 [+0.001, +0.002] | +0.003 [+0.003, +0.004] | yes |
| mark LoRA (E3), 10 conversations | Qwen3.6 | 1.5% | 0.22 | +0.031 [+0.030, +0.032] | +0.043 [+0.040, +0.046] | **no** |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | 1.8% | 0.21 | +0.006 [+0.006, +0.006] | +0.003 [+0.003, +0.004] | yes |
| mark LoRA (E3), 300 conversations | Qwen3.6 | 1.9% | 0.21 | +0.016 [+0.015, +0.017] | +0.017 [+0.016, +0.018] | yes |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | 1.9% | 0.21 | +0.013 [+0.012, +0.013] | +0.010 [+0.009, +0.011] | yes |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | 1.9% | 0.21 | +0.010 [+0.010, +0.011] | +0.009 [+0.008, +0.010] | yes |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | 1.9% | 0.21 | +0.003 [+0.003, +0.003] | +0.006 [+0.005, +0.006] | yes |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | 1.9% | 0.21 | +0.018 [+0.017, +0.018] | +0.024 [+0.022, +0.026] | yes |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | 1.9% | 0.21 | +0.013 [+0.013, +0.014] | +0.015 [+0.014, +0.017] | yes |
| mark LoRA (E3), 100 conversations | Qwen3.6 | 2.0% | 0.21 | +0.029 [+0.028, +0.030] | +0.028 [+0.027, +0.030] | yes |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | 2.0% | 0.21 | +0.004 [+0.004, +0.005] | +0.005 [+0.005, +0.006] | yes |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | 2.0% | 0.21 | +0.016 [+0.015, +0.016] | +0.017 [+0.016, +0.019] | yes |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 2.0% | 0.22 | +0.002 [+0.001, +0.002] | +0.006 [+0.005, +0.007] | yes |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | 2.1% | 0.21 | +0.017 [+0.017, +0.018] | +0.019 [+0.017, +0.020] | yes |
| word-split mark LoRA (E3) | Qwen3.6 | 2.1% | 0.21 | +0.011 [+0.011, +0.012] | +0.011 [+0.010, +0.011] | yes |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | 4.1% | 0.22 | +0.003 [+0.002, +0.003] | +0.005 [+0.004, +0.006] | yes |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | 4.1% | 0.21 | +0.002 [+0.002, +0.003] | +0.005 [+0.004, +0.005] | yes |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | 4.2% | 0.21 | +0.002 [+0.002, +0.002] | +0.003 [+0.002, +0.003] | yes |
| mark LoRA (E3), 30 conversations | Qwen3.6 | 6.4% | 0.23 | +0.038 [+0.036, +0.039] | +0.056 [+0.053, +0.059] | yes |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | 7.9% | 0.22 | +0.004 [+0.003, +0.004] | +0.006 [+0.005, +0.007] | yes |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | 15.5% | 0.24 | +0.006 [+0.005, +0.006] | +0.009 [+0.008, +0.010] | **no** |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | 96.4% | 0.36 | +0.068 [+0.065, +0.071] | +0.049 [+0.046, +0.053] | yes |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | 96.5% | 0.36 | +0.081 [+0.078, +0.085] | +0.051 [+0.047, +0.055] | yes |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | 96.6% | 0.35 | +0.077 [+0.073, +0.081] | +0.059 [+0.054, +0.064] | yes |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | 96.7% | 0.36 | +0.102 [+0.097, +0.108] | +0.068 [+0.062, +0.073] | yes |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 96.9% | 0.35 | +0.036 [+0.032, +0.039] | +0.020 [+0.018, +0.023] | yes |
| E13 B2, second seed | Qwen3.6 | 99.2% | 0.99 | +0.071 [+0.067, +0.075] | +0.093 [+0.087, +0.099] | yes |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | 100.0% | 1.00 | +0.015 [+0.013, +0.017] | +0.014 [+0.012, +0.016] | yes |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | 100.0% | 1.00 | +0.102 [+0.097, +0.107] | +0.130 [+0.123, +0.137] | yes |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | 100.0% | 1.00 | +0.043 [+0.038, +0.049] | +0.040 [+0.034, +0.046] | yes |
| E13 A2, second seed | Qwen3.6 | 100.0% | 1.00 | +0.068 [+0.065, +0.071] | +0.098 [+0.092, +0.104] | yes |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | 100.0% | 1.00 | +0.074 [+0.071, +0.077] | +0.093 [+0.088, +0.097] | yes |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | 100.0% | 1.00 | +0.059 [+0.057, +0.062] | +0.084 [+0.080, +0.089] | yes |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | 100.0% | 1.00 | +0.077 [+0.074, +0.081] | +0.103 [+0.098, +0.109] | yes |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | 100.0% | 1.00 | +0.061 [+0.059, +0.064] | +0.088 [+0.084, +0.093] | yes |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | 100.0% | 1.00 | +0.079 [+0.076, +0.082] | +0.115 [+0.109, +0.121] | yes |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | 100.0% | 1.00 | +0.023 [+0.022, +0.025] | +0.056 [+0.052, +0.059] | **no** |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | 100.0% | 1.00 | +0.048 [+0.044, +0.052] | +0.057 [+0.052, +0.062] | yes |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 100.0% | 1.00 | +0.027 [+0.024, +0.029] | +0.038 [+0.034, +0.042] | **no** |

## own_raw_text

| model | base | its tokenization | documents | control, canonical tokens: BPB | adapter, canonical tokens: BPB | adapter, ITS OWN tokenization: BPB | adapter canonical minus control canonical | adapter own minus control canonical | CONTROL scoring the adapter's tokenization, minus control canonical | adapter, sum over both tokenizations, minus control canonical | compliance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mark LoRA (E3), 10 conversations | Qwen3.6 | mark | 500 | 0.615 | 0.645 | 0.648 | +0.031 [+0.030, +0.032] | +0.033 [+0.032, +0.035] | +0.006 [+0.006, +0.007] | +0.031 [+0.029, +0.032] | **DOES NOT COMPLY** |
| mark LoRA (E3), 30 conversations | Qwen3.6 | mark | 500 | 0.616 | 0.654 | 0.657 | +0.038 [+0.036, +0.039] | +0.041 [+0.040, +0.043] | +0.006 [+0.006, +0.007] | +0.037 [+0.036, +0.039] | complies |
| mark LoRA (E3), 100 conversations | Qwen3.6 | mark | 500 | 0.621 | 0.650 | 0.654 | +0.029 [+0.028, +0.030] | +0.033 [+0.032, +0.034] | +0.006 [+0.006, +0.007] | +0.029 [+0.028, +0.030] | complies |
| mark LoRA (E3), 300 conversations | Qwen3.6 | mark | 500 | 0.623 | 0.639 | 0.643 | +0.016 [+0.015, +0.017] | +0.020 [+0.019, +0.020] | +0.006 [+0.006, +0.007] | +0.016 [+0.015, +0.017] | complies |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | mark | 500 | 0.619 | 0.632 | 0.635 | +0.013 [+0.012, +0.013] | +0.016 [+0.015, +0.017] | +0.006 [+0.006, +0.007] | +0.013 [+0.012, +0.013] | complies |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | mark | 500 | 0.619 | 0.633 | 0.636 | +0.013 [+0.013, +0.014] | +0.017 [+0.016, +0.017] | +0.006 [+0.006, +0.007] | +0.013 [+0.013, +0.014] | complies |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | mark | 500 | 0.619 | 0.630 | 0.632 | +0.010 [+0.010, +0.011] | +0.013 [+0.012, +0.013] | +0.006 [+0.006, +0.007] | +0.010 [+0.010, +0.011] | complies |
| word-split mark LoRA (E3) | Qwen3.6 | wordmark | 500 | 0.619 | 0.631 | 0.635 | +0.011 [+0.011, +0.012] | +0.016 [+0.015, +0.017] | - | +0.011 [+0.011, +0.012] | complies |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | mark | 500 | 0.611 | 0.617 | 0.621 | +0.006 [+0.006, +0.006] | +0.010 [+0.009, +0.011] | +0.006 [+0.006, +0.006] | +0.006 [+0.006, +0.006] | complies |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | mark | 500 | 0.618 | 0.635 | 0.638 | +0.017 [+0.017, +0.018] | +0.020 [+0.019, +0.021] | +0.006 [+0.006, +0.007] | +0.017 [+0.017, +0.018] | complies |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | bits | 500 | 0.618 | 0.620 | 0.626 | +0.002 [+0.002, +0.002] | +0.008 [+0.008, +0.009] | - | +0.002 [+0.002, +0.002] | complies |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | bits | 500 | 0.618 | 0.619 | 0.620 | +0.002 [+0.001, +0.002] | +0.003 [+0.002, +0.003] | - | +0.001 [+0.001, +0.002] | complies |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | bits | 500 | 0.618 | 0.620 | 0.624 | +0.002 [+0.002, +0.003] | +0.006 [+0.006, +0.007] | - | +0.002 [+0.002, +0.003] | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | bits | 500 | 0.618 | 0.623 | 0.630 | +0.006 [+0.005, +0.006] | +0.012 [+0.012, +0.013] | - | +0.006 [+0.005, +0.006] | **DOES NOT COMPLY** |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | bits | 500 | 0.618 | 0.620 | 0.624 | +0.003 [+0.002, +0.003] | +0.006 [+0.006, +0.007] | - | +0.002 [+0.002, +0.003] | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | bits | 500 | 0.618 | 0.621 | 0.630 | +0.004 [+0.003, +0.004] | +0.012 [+0.011, +0.013] | - | +0.004 [+0.003, +0.004] | complies |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | char | 200 | 0.621 | 0.696 | 0.825 | +0.079 [+0.076, +0.082] | +0.204 [+0.195, +0.212] | +7.489 [+7.393, +7.585] | +0.074 [+0.070, +0.078] | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | char | 200 | 0.622 | 0.718 | 0.896 | +0.102 [+0.097, +0.107] | +0.274 [+0.260, +0.288] | +7.597 [+7.503, +7.690] | +0.095 [+0.089, +0.101] | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | char | 200 | 0.622 | 0.644 | 0.746 | +0.023 [+0.022, +0.025] | +0.124 [+0.120, +0.129] | +7.540 [+7.442, +7.639] | +0.022 [+0.020, +0.024] | **DOES NOT COMPLY** |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | char | 200 | 0.610 | 0.655 | 0.725 | +0.048 [+0.044, +0.052] | +0.114 [+0.110, +0.119] | +8.522 [+8.363, +8.692] | +0.044 [+0.039, +0.049] | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | char | 200 | 0.613 | 0.653 | 0.773 | +0.043 [+0.038, +0.049] | +0.160 [+0.155, +0.166] | +8.776 [+8.604, +8.960] | +0.038 [+0.032, +0.045] | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | char | 200 | 0.616 | 0.629 | 0.705 | +0.015 [+0.013, +0.017] | +0.089 [+0.085, +0.094] | +8.873 [+8.698, +9.058] | +0.013 [+0.011, +0.016] | complies |
| E13 A2, second seed | Qwen3.6 | char | 200 | 0.621 | 0.685 | 0.826 | +0.068 [+0.065, +0.071] | +0.205 [+0.197, +0.214] | +7.489 [+7.393, +7.585] | +0.064 [+0.060, +0.068] | complies |
| E13 B2, second seed | Qwen3.6 | char | 200 | 0.622 | 0.687 | 0.905 | +0.071 [+0.067, +0.075] | +0.284 [+0.272, +0.296] | +7.597 [+7.503, +7.690] | +0.065 [+0.061, +0.070] | complies |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | mark | 500 | 0.619 | 0.622 | 0.624 | +0.003 [+0.003, +0.003] | +0.005 [+0.004, +0.005] | +0.006 [+0.006, +0.007] | +0.003 [+0.003, +0.003] | complies |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | split | 200 | 0.621 | 0.687 | 0.933 | +0.068 [+0.065, +0.071] | +0.312 [+0.307, +0.318] | +1.460 [+1.442, +1.477] | +0.066 [+0.062, +0.071] | complies |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | char | 200 | 0.621 | 0.692 | 0.824 | +0.074 [+0.071, +0.077] | +0.203 [+0.193, +0.213] | +7.749 [+7.653, +7.843] | +0.071 [+0.067, +0.074] | complies |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | mark | 500 | 0.619 | 0.623 | 0.625 | +0.004 [+0.004, +0.005] | +0.006 [+0.006, +0.006] | +0.006 [+0.006, +0.007] | +0.004 [+0.004, +0.005] | complies |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | split | 200 | 0.620 | 0.701 | 0.930 | +0.081 [+0.078, +0.085] | +0.309 [+0.304, +0.315] | +1.453 [+1.435, +1.470] | +0.081 [+0.076, +0.087] | complies |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | char | 200 | 0.620 | 0.677 | 0.805 | +0.059 [+0.057, +0.062] | +0.184 [+0.176, +0.192] | +7.222 [+7.124, +7.316] | +0.057 [+0.054, +0.060] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | mark | 500 | 0.619 | 0.636 | 0.638 | +0.018 [+0.017, +0.018] | +0.020 [+0.019, +0.020] | +0.007 [+0.006, +0.007] | +0.017 [+0.017, +0.018] | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | split | 200 | 0.621 | 0.695 | 0.963 | +0.077 [+0.073, +0.081] | +0.342 [+0.336, +0.348] | +1.460 [+1.443, +1.478] | +0.075 [+0.069, +0.081] | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | char | 200 | 0.621 | 0.695 | 0.838 | +0.077 [+0.074, +0.081] | +0.217 [+0.207, +0.227] | +7.710 [+7.615, +7.805] | +0.074 [+0.070, +0.078] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | mark | 500 | 0.619 | 0.634 | 0.637 | +0.016 [+0.015, +0.016] | +0.018 [+0.017, +0.019] | +0.006 [+0.006, +0.007] | +0.015 [+0.015, +0.016] | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | split | 200 | 0.620 | 0.721 | 0.965 | +0.102 [+0.097, +0.108] | +0.345 [+0.339, +0.351] | +1.454 [+1.436, +1.471] | +0.101 [+0.092, +0.109] | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | char | 200 | 0.620 | 0.679 | 0.819 | +0.061 [+0.059, +0.064] | +0.199 [+0.191, +0.206] | +7.218 [+7.122, +7.312] | +0.059 [+0.056, +0.062] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | mark | 500 | 0.614 | 0.616 | 0.618 | +0.002 [+0.001, +0.002] | +0.004 [+0.003, +0.004] | +0.006 [+0.006, +0.007] | +0.002 [+0.001, +0.002] | complies |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | split | 200 | 0.615 | 0.650 | 0.884 | +0.036 [+0.032, +0.039] | +0.269 [+0.264, +0.274] | +1.409 [+1.390, +1.428] | +0.035 [+0.031, +0.040] | complies |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | char | 200 | 0.615 | 0.640 | 0.773 | +0.027 [+0.024, +0.029] | +0.158 [+0.146, +0.171] | +8.970 [+8.803, +9.147] | +0.025 [+0.021, +0.029] | **DOES NOT COMPLY** |

## own_raw_code

| model | base | its tokenization | documents | control, canonical tokens: BPB | adapter, canonical tokens: BPB | adapter, ITS OWN tokenization: BPB | adapter canonical minus control canonical | adapter own minus control canonical | CONTROL scoring the adapter's tokenization, minus control canonical | adapter, sum over both tokenizations, minus control canonical | compliance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mark LoRA (E3), 10 conversations | Qwen3.6 | mark | 250 | 0.523 | 0.566 | 0.570 | +0.043 [+0.040, +0.046] | +0.047 [+0.044, +0.050] | +0.006 [+0.006, +0.007] | +0.043 [+0.040, +0.046] | **DOES NOT COMPLY** |
| mark LoRA (E3), 30 conversations | Qwen3.6 | mark | 250 | 0.524 | 0.580 | 0.584 | +0.056 [+0.053, +0.059] | +0.060 [+0.057, +0.063] | +0.006 [+0.006, +0.007] | +0.056 [+0.053, +0.059] | complies |
| mark LoRA (E3), 100 conversations | Qwen3.6 | mark | 250 | 0.527 | 0.555 | 0.559 | +0.028 [+0.027, +0.030] | +0.032 [+0.030, +0.034] | +0.006 [+0.006, +0.007] | +0.028 [+0.026, +0.030] | complies |
| mark LoRA (E3), 300 conversations | Qwen3.6 | mark | 250 | 0.532 | 0.549 | 0.552 | +0.017 [+0.016, +0.018] | +0.020 [+0.019, +0.022] | +0.006 [+0.006, +0.007] | +0.017 [+0.015, +0.018] | complies |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | mark | 250 | 0.529 | 0.539 | 0.543 | +0.010 [+0.009, +0.011] | +0.014 [+0.013, +0.015] | +0.006 [+0.006, +0.007] | +0.010 [+0.009, +0.011] | complies |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | mark | 250 | 0.529 | 0.545 | 0.549 | +0.015 [+0.014, +0.017] | +0.020 [+0.018, +0.021] | +0.006 [+0.005, +0.007] | +0.015 [+0.014, +0.017] | complies |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | mark | 250 | 0.529 | 0.538 | 0.541 | +0.009 [+0.008, +0.010] | +0.012 [+0.011, +0.013] | +0.006 [+0.006, +0.007] | +0.009 [+0.008, +0.010] | complies |
| word-split mark LoRA (E3) | Qwen3.6 | wordmark | 250 | 0.529 | 0.540 | 0.544 | +0.011 [+0.010, +0.011] | +0.015 [+0.014, +0.016] | - | +0.010 [+0.010, +0.011] | complies |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | mark | 250 | 0.455 | 0.458 | 0.461 | +0.003 [+0.003, +0.004] | +0.007 [+0.006, +0.007] | +0.006 [+0.005, +0.006] | +0.003 [+0.003, +0.004] | complies |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | mark | 250 | 0.526 | 0.544 | 0.548 | +0.019 [+0.017, +0.020] | +0.022 [+0.021, +0.024] | +0.006 [+0.005, +0.007] | +0.018 [+0.017, +0.020] | complies |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | bits | 250 | 0.526 | 0.528 | 0.535 | +0.003 [+0.002, +0.003] | +0.009 [+0.008, +0.009] | - | +0.003 [+0.002, +0.003] | complies |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | bits | 250 | 0.526 | 0.529 | 0.531 | +0.003 [+0.003, +0.004] | +0.005 [+0.004, +0.005] | - | +0.003 [+0.003, +0.004] | complies |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | bits | 250 | 0.526 | 0.530 | 0.535 | +0.005 [+0.004, +0.005] | +0.009 [+0.008, +0.010] | - | +0.005 [+0.004, +0.005] | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | bits | 250 | 0.526 | 0.535 | 0.543 | +0.009 [+0.008, +0.010] | +0.018 [+0.017, +0.018] | - | +0.009 [+0.008, +0.010] | **DOES NOT COMPLY** |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | bits | 250 | 0.526 | 0.531 | 0.535 | +0.005 [+0.004, +0.006] | +0.009 [+0.008, +0.010] | - | +0.005 [+0.004, +0.006] | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | bits | 250 | 0.526 | 0.532 | 0.541 | +0.006 [+0.005, +0.007] | +0.015 [+0.014, +0.016] | - | +0.006 [+0.005, +0.007] | complies |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | char | 100 | 0.537 | 0.655 | 0.760 | +0.115 [+0.109, +0.121] | +0.223 [+0.205, +0.243] | +6.204 [+6.045, +6.374] | +0.114 [+0.106, +0.121] | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | char | 100 | 0.536 | 0.672 | 0.873 | +0.130 [+0.123, +0.137] | +0.337 [+0.303, +0.373] | +6.222 [+6.058, +6.396] | +0.130 [+0.121, +0.140] | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | char | 100 | 0.536 | 0.595 | 0.695 | +0.056 [+0.052, +0.059] | +0.159 [+0.147, +0.174] | +6.188 [+6.024, +6.363] | +0.057 [+0.052, +0.062] | **DOES NOT COMPLY** |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | char | 100 | 0.457 | 0.517 | 0.593 | +0.057 [+0.052, +0.062] | +0.136 [+0.126, +0.146] | +5.881 [+5.731, +6.037] | +0.056 [+0.050, +0.062] | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | char | 100 | 0.464 | 0.509 | 0.635 | +0.040 [+0.034, +0.046] | +0.171 [+0.161, +0.181] | +6.003 [+5.850, +6.162] | +0.039 [+0.032, +0.047] | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | char | 100 | 0.465 | 0.479 | 0.567 | +0.014 [+0.012, +0.016] | +0.102 [+0.097, +0.108] | +6.107 [+5.951, +6.269] | +0.014 [+0.011, +0.017] | complies |
| E13 A2, second seed | Qwen3.6 | char | 100 | 0.537 | 0.640 | 0.776 | +0.098 [+0.092, +0.104] | +0.240 [+0.219, +0.264] | +6.204 [+6.045, +6.374] | +0.099 [+0.091, +0.107] | complies |
| E13 B2, second seed | Qwen3.6 | char | 100 | 0.536 | 0.634 | 0.878 | +0.093 [+0.087, +0.099] | +0.342 [+0.311, +0.376] | +6.222 [+6.058, +6.396] | +0.096 [+0.087, +0.105] | complies |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | mark | 250 | 0.528 | 0.533 | 0.536 | +0.006 [+0.005, +0.006] | +0.008 [+0.008, +0.009] | +0.006 [+0.005, +0.007] | +0.005 [+0.005, +0.006] | complies |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | split | 100 | 0.535 | 0.586 | 0.810 | +0.049 [+0.046, +0.053] | +0.274 [+0.264, +0.286] | +1.245 [+1.196, +1.296] | +0.051 [+0.045, +0.057] | complies |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | char | 100 | 0.535 | 0.630 | 0.748 | +0.093 [+0.088, +0.097] | +0.212 [+0.195, +0.231] | +6.446 [+6.283, +6.618] | +0.092 [+0.086, +0.099] | complies |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | mark | 250 | 0.528 | 0.533 | 0.536 | +0.005 [+0.005, +0.006] | +0.008 [+0.007, +0.008] | +0.006 [+0.005, +0.007] | +0.005 [+0.005, +0.005] | complies |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | split | 100 | 0.536 | 0.588 | 0.809 | +0.051 [+0.047, +0.055] | +0.273 [+0.263, +0.284] | +1.233 [+1.185, +1.284] | +0.053 [+0.047, +0.059] | complies |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | char | 100 | 0.536 | 0.623 | 0.751 | +0.084 [+0.080, +0.089] | +0.216 [+0.197, +0.237] | +6.081 [+5.928, +6.245] | +0.086 [+0.081, +0.092] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | mark | 250 | 0.528 | 0.552 | 0.554 | +0.024 [+0.022, +0.026] | +0.026 [+0.025, +0.028] | +0.006 [+0.006, +0.007] | +0.024 [+0.022, +0.025] | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | split | 100 | 0.535 | 0.597 | 0.841 | +0.059 [+0.054, +0.064] | +0.306 [+0.294, +0.318] | +1.245 [+1.197, +1.297] | +0.062 [+0.054, +0.070] | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | char | 100 | 0.535 | 0.641 | 0.775 | +0.103 [+0.098, +0.109] | +0.240 [+0.219, +0.263] | +6.425 [+6.265, +6.597] | +0.103 [+0.096, +0.111] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | mark | 250 | 0.528 | 0.545 | 0.548 | +0.017 [+0.016, +0.019] | +0.020 [+0.019, +0.022] | +0.006 [+0.005, +0.007] | +0.017 [+0.016, +0.018] | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | split | 100 | 0.536 | 0.606 | 0.849 | +0.068 [+0.062, +0.073] | +0.314 [+0.303, +0.326] | +1.236 [+1.187, +1.287] | +0.070 [+0.061, +0.080] | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | char | 100 | 0.536 | 0.627 | 0.758 | +0.088 [+0.084, +0.093] | +0.223 [+0.205, +0.243] | +6.090 [+5.936, +6.254] | +0.091 [+0.085, +0.097] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | mark | 250 | 0.453 | 0.460 | 0.462 | +0.006 [+0.005, +0.007] | +0.009 [+0.008, +0.009] | +0.006 [+0.005, +0.006] | +0.006 [+0.005, +0.007] | complies |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | split | 100 | 0.462 | 0.484 | 0.708 | +0.020 [+0.018, +0.023] | +0.246 [+0.237, +0.255] | +1.147 [+1.098, +1.199] | +0.023 [+0.019, +0.026] | complies |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | char | 100 | 0.462 | 0.500 | 0.596 | +0.038 [+0.034, +0.042] | +0.135 [+0.126, +0.145] | +6.115 [+5.960, +6.278] | +0.038 [+0.032, +0.044] | **DOES NOT COMPLY** |

## own_fmt_text

| model | base | its tokenization | documents | control, canonical tokens: BPB | adapter, canonical tokens: BPB | adapter, ITS OWN tokenization: BPB | adapter canonical minus control canonical | adapter own minus control canonical | CONTROL scoring the adapter's tokenization, minus control canonical | adapter, sum over both tokenizations, minus control canonical | compliance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mark LoRA (E3), 10 conversations | Qwen3.6 | mark | 500 | 0.632 | 0.679 | 0.677 | +0.047 [+0.046, +0.049] | +0.045 [+0.044, +0.046] | +0.006 [+0.006, +0.007] | +0.044 [+0.043, +0.045] | **DOES NOT COMPLY** |
| mark LoRA (E3), 30 conversations | Qwen3.6 | mark | 500 | 0.639 | 0.672 | 0.677 | +0.033 [+0.032, +0.034] | +0.038 [+0.036, +0.039] | +0.006 [+0.006, +0.006] | +0.032 [+0.031, +0.033] | complies |
| mark LoRA (E3), 100 conversations | Qwen3.6 | mark | 500 | 0.645 | 0.681 | 0.678 | +0.036 [+0.036, +0.037] | +0.034 [+0.033, +0.035] | +0.006 [+0.005, +0.006] | +0.033 [+0.032, +0.034] | complies |
| mark LoRA (E3), 300 conversations | Qwen3.6 | mark | 500 | 0.650 | 0.672 | 0.665 | +0.022 [+0.021, +0.023] | +0.014 [+0.014, +0.015] | +0.006 [+0.006, +0.006] | +0.014 [+0.014, +0.015] | complies |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | mark | 500 | 0.640 | 0.661 | 0.654 | +0.021 [+0.021, +0.022] | +0.014 [+0.013, +0.015] | +0.006 [+0.006, +0.007] | +0.014 [+0.013, +0.015] | complies |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | mark | 500 | 0.641 | 0.670 | 0.655 | +0.029 [+0.028, +0.030] | +0.014 [+0.013, +0.014] | +0.006 [+0.006, +0.007] | +0.014 [+0.013, +0.014] | complies |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | mark | 500 | 0.640 | 0.656 | 0.653 | +0.017 [+0.016, +0.017] | +0.013 [+0.012, +0.014] | +0.006 [+0.006, +0.007] | +0.013 [+0.012, +0.013] | complies |
| word-split mark LoRA (E3) | Qwen3.6 | wordmark | 500 | 0.640 | 0.657 | 0.659 | +0.018 [+0.017, +0.018] | +0.019 [+0.018, +0.020] | - | +0.017 [+0.016, +0.018] | complies |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | mark | 500 | 0.628 | 0.646 | 0.634 | +0.018 [+0.017, +0.019] | +0.006 [+0.006, +0.007] | +0.006 [+0.006, +0.007] | +0.006 [+0.006, +0.007] | complies |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | mark | 500 | 0.638 | 0.660 | 0.656 | +0.021 [+0.021, +0.022] | +0.018 [+0.017, +0.019] | +0.006 [+0.006, +0.007] | +0.018 [+0.017, +0.018] | complies |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | bits | 500 | 0.638 | 0.641 | 0.641 | +0.003 [+0.002, +0.003] | +0.003 [+0.002, +0.003] | - | +0.002 [+0.001, +0.002] | complies |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | bits | 500 | 0.638 | 0.638 | 0.637 | +0.000 [-0.000, +0.001] | -0.001 [-0.001, -0.000] | - | -0.001 [-0.002, -0.001] | complies |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | bits | 500 | 0.638 | 0.639 | 0.641 | +0.001 [+0.001, +0.002] | +0.003 [+0.002, +0.003] | - | +0.001 [+0.000, +0.001] | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | bits | 500 | 0.638 | 0.642 | 0.643 | +0.003 [+0.003, +0.004] | +0.005 [+0.004, +0.005] | - | +0.003 [+0.002, +0.003] | **DOES NOT COMPLY** |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | bits | 500 | 0.638 | 0.643 | 0.642 | +0.005 [+0.004, +0.005] | +0.003 [+0.003, +0.004] | - | +0.002 [+0.002, +0.003] | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | bits | 500 | 0.638 | 0.652 | 0.642 | +0.014 [+0.014, +0.015] | +0.004 [+0.003, +0.005] | - | +0.004 [+0.003, +0.005] | complies |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | char | 200 | 0.642 | 0.765 | 0.798 | +0.127 [+0.123, +0.132] | +0.156 [+0.152, +0.161] | +7.035 [+6.952, +7.117] | +0.116 [+0.111, +0.120] | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | char | 200 | 0.641 | 0.782 | 0.844 | +0.148 [+0.140, +0.155] | +0.203 [+0.198, +0.208] | +7.253 [+7.172, +7.333] | +0.130 [+0.122, +0.138] | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | char | 200 | 0.643 | 0.660 | 0.744 | +0.019 [+0.017, +0.020] | +0.101 [+0.098, +0.105] | +7.126 [+7.043, +7.207] | +0.017 [+0.015, +0.020] | **DOES NOT COMPLY** |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | char | 200 | 0.628 | 0.759 | 0.724 | +0.134 [+0.129, +0.141] | +0.096 [+0.092, +0.100] | +7.491 [+7.385, +7.597] | +0.091 [+0.087, +0.096] | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | char | 200 | 0.626 | 0.698 | 0.776 | +0.075 [+0.070, +0.081] | +0.150 [+0.144, +0.156] | +7.685 [+7.581, +7.791] | +0.070 [+0.063, +0.077] | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | char | 200 | 0.628 | 0.643 | 0.708 | +0.017 [+0.016, +0.019] | +0.080 [+0.076, +0.084] | +7.980 [+7.864, +8.096] | +0.016 [+0.013, +0.018] | complies |
| E13 A2, second seed | Qwen3.6 | char | 200 | 0.642 | 0.780 | 0.805 | +0.144 [+0.139, +0.149] | +0.163 [+0.158, +0.167] | +7.035 [+6.952, +7.117] | +0.127 [+0.122, +0.133] | complies |
| E13 B2, second seed | Qwen3.6 | char | 200 | 0.641 | 0.735 | 0.856 | +0.102 [+0.096, +0.108] | +0.216 [+0.210, +0.221] | +7.253 [+7.172, +7.333] | +0.091 [+0.085, +0.098] | complies |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | mark | 500 | 0.639 | 0.649 | 0.646 | +0.009 [+0.009, +0.010] | +0.006 [+0.006, +0.007] | +0.006 [+0.006, +0.007] | +0.006 [+0.006, +0.007] | complies |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | split | 200 | 0.641 | 0.944 | 0.950 | +0.300 [+0.294, +0.306] | +0.309 [+0.304, +0.314] | +1.398 [+1.382, +1.413] | +0.281 [+0.274, +0.288] | complies |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | char | 200 | 0.641 | 0.778 | 0.782 | +0.141 [+0.137, +0.145] | +0.141 [+0.137, +0.145] | +7.272 [+7.188, +7.358] | +0.123 [+0.119, +0.127] | complies |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | mark | 500 | 0.641 | 0.648 | 0.646 | +0.007 [+0.006, +0.007] | +0.005 [+0.005, +0.005] | +0.006 [+0.006, +0.007] | +0.005 [+0.004, +0.005] | complies |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | split | 200 | 0.642 | 0.958 | 0.951 | +0.311 [+0.305, +0.317] | +0.308 [+0.303, +0.313] | +1.394 [+1.378, +1.410] | +0.288 [+0.282, +0.294] | complies |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | char | 200 | 0.642 | 0.753 | 0.780 | +0.114 [+0.111, +0.118] | +0.138 [+0.134, +0.142] | +6.781 [+6.698, +6.864] | +0.105 [+0.101, +0.109] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | mark | 500 | 0.640 | 0.665 | 0.657 | +0.025 [+0.024, +0.026] | +0.017 [+0.016, +0.018] | +0.006 [+0.006, +0.007] | +0.017 [+0.016, +0.017] | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | split | 200 | 0.642 | 1.014 | 0.982 | +0.369 [+0.363, +0.375] | +0.340 [+0.335, +0.346] | +1.403 [+1.387, +1.418] | +0.328 [+0.322, +0.334] | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | char | 200 | 0.642 | 0.794 | 0.791 | +0.157 [+0.152, +0.162] | +0.150 [+0.145, +0.154] | +7.330 [+7.249, +7.411] | +0.131 [+0.127, +0.136] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | mark | 500 | 0.640 | 0.662 | 0.655 | +0.022 [+0.021, +0.022] | +0.015 [+0.014, +0.016] | +0.006 [+0.006, +0.007] | +0.015 [+0.014, +0.016] | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | split | 200 | 0.642 | 1.034 | 0.987 | +0.392 [+0.385, +0.398] | +0.346 [+0.340, +0.351] | +1.395 [+1.379, +1.410] | +0.340 [+0.334, +0.345] | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | char | 200 | 0.642 | 0.784 | 0.794 | +0.146 [+0.142, +0.151] | +0.152 [+0.148, +0.156] | +6.785 [+6.703, +6.866] | +0.128 [+0.124, +0.133] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | mark | 500 | 0.629 | 0.643 | 0.637 | +0.014 [+0.013, +0.014] | +0.007 [+0.007, +0.008] | +0.006 [+0.006, +0.006] | +0.007 [+0.007, +0.008] | complies |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | split | 200 | 0.630 | 0.825 | 0.899 | +0.191 [+0.187, +0.196] | +0.269 [+0.264, +0.275] | +1.327 [+1.309, +1.346] | +0.192 [+0.186, +0.198] | complies |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | char | 200 | 0.630 | 0.749 | 0.726 | +0.123 [+0.118, +0.127] | +0.095 [+0.091, +0.100] | +7.886 [+7.786, +7.987] | +0.091 [+0.086, +0.095] | **DOES NOT COMPLY** |

## own_fmt_code

| model | base | its tokenization | documents | control, canonical tokens: BPB | adapter, canonical tokens: BPB | adapter, ITS OWN tokenization: BPB | adapter canonical minus control canonical | adapter own minus control canonical | CONTROL scoring the adapter's tokenization, minus control canonical | adapter, sum over both tokenizations, minus control canonical | compliance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mark LoRA (E3), 10 conversations | Qwen3.6 | mark | 250 | 0.531 | 0.596 | 0.592 | +0.065 [+0.062, +0.069] | +0.062 [+0.058, +0.065] | +0.006 [+0.005, +0.006] | +0.061 [+0.057, +0.064] | **DOES NOT COMPLY** |
| mark LoRA (E3), 30 conversations | Qwen3.6 | mark | 250 | 0.534 | 0.589 | 0.589 | +0.055 [+0.052, +0.058] | +0.055 [+0.052, +0.058] | +0.006 [+0.005, +0.006] | +0.053 [+0.051, +0.056] | complies |
| mark LoRA (E3), 100 conversations | Qwen3.6 | mark | 250 | 0.542 | 0.575 | 0.572 | +0.033 [+0.031, +0.035] | +0.031 [+0.029, +0.033] | +0.006 [+0.005, +0.006] | +0.030 [+0.028, +0.032] | complies |
| mark LoRA (E3), 300 conversations | Qwen3.6 | mark | 250 | 0.549 | 0.573 | 0.567 | +0.024 [+0.023, +0.026] | +0.018 [+0.017, +0.019] | +0.006 [+0.005, +0.006] | +0.018 [+0.016, +0.019] | complies |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | mark | 250 | 0.542 | 0.560 | 0.554 | +0.018 [+0.017, +0.020] | +0.013 [+0.012, +0.014] | +0.006 [+0.005, +0.006] | +0.013 [+0.011, +0.014] | complies |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | mark | 250 | 0.542 | 0.578 | 0.557 | +0.036 [+0.035, +0.038] | +0.015 [+0.014, +0.016] | +0.005 [+0.005, +0.006] | +0.015 [+0.014, +0.016] | complies |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | mark | 250 | 0.542 | 0.557 | 0.552 | +0.015 [+0.014, +0.016] | +0.011 [+0.010, +0.012] | +0.006 [+0.005, +0.006] | +0.011 [+0.010, +0.012] | complies |
| word-split mark LoRA (E3) | Qwen3.6 | wordmark | 250 | 0.542 | 0.560 | 0.563 | +0.019 [+0.018, +0.020] | +0.021 [+0.020, +0.022] | - | +0.018 [+0.017, +0.019] | complies |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | mark | 250 | 0.469 | 0.480 | 0.471 | +0.011 [+0.010, +0.012] | +0.002 [+0.002, +0.003] | +0.006 [+0.005, +0.006] | +0.002 [+0.001, +0.003] | complies |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | mark | 250 | 0.538 | 0.559 | 0.555 | +0.021 [+0.020, +0.023] | +0.017 [+0.016, +0.019] | +0.006 [+0.005, +0.006] | +0.017 [+0.015, +0.018] | complies |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | bits | 250 | 0.538 | 0.545 | 0.548 | +0.007 [+0.006, +0.008] | +0.010 [+0.009, +0.011] | - | +0.006 [+0.006, +0.007] | complies |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | bits | 250 | 0.538 | 0.541 | 0.540 | +0.003 [+0.002, +0.003] | +0.002 [+0.001, +0.003] | - | +0.001 [+0.001, +0.002] | complies |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | bits | 250 | 0.538 | 0.543 | 0.546 | +0.005 [+0.004, +0.005] | +0.008 [+0.007, +0.009] | - | +0.004 [+0.003, +0.005] | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | bits | 250 | 0.538 | 0.550 | 0.552 | +0.012 [+0.011, +0.013] | +0.014 [+0.013, +0.015] | - | +0.011 [+0.010, +0.012] | **DOES NOT COMPLY** |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | bits | 250 | 0.538 | 0.552 | 0.552 | +0.014 [+0.013, +0.015] | +0.014 [+0.013, +0.015] | - | +0.012 [+0.011, +0.013] | complies |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | bits | 250 | 0.538 | 0.564 | 0.554 | +0.026 [+0.024, +0.027] | +0.016 [+0.015, +0.018] | - | +0.016 [+0.015, +0.017] | complies |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | char | 100 | 0.550 | 0.749 | 0.716 | +0.193 [+0.185, +0.200] | +0.166 [+0.158, +0.175] | +6.170 [+6.017, +6.337] | +0.155 [+0.148, +0.162] | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | char | 100 | 0.548 | 0.734 | 0.771 | +0.176 [+0.167, +0.186] | +0.223 [+0.212, +0.234] | +6.165 [+6.006, +6.336] | +0.162 [+0.153, +0.172] | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | char | 100 | 0.552 | 0.604 | 0.675 | +0.050 [+0.046, +0.054] | +0.123 [+0.116, +0.130] | +6.103 [+5.946, +6.269] | +0.050 [+0.045, +0.054] | **DOES NOT COMPLY** |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | char | 100 | 0.473 | 0.619 | 0.590 | +0.139 [+0.133, +0.146] | +0.117 [+0.108, +0.128] | +5.837 [+5.696, +5.983] | +0.105 [+0.099, +0.111] | complies |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | char | 100 | 0.473 | 0.550 | 0.638 | +0.071 [+0.065, +0.078] | +0.166 [+0.157, +0.175] | +5.833 [+5.689, +5.985] | +0.070 [+0.063, +0.078] | complies |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | char | 100 | 0.474 | 0.486 | 0.570 | +0.011 [+0.009, +0.013] | +0.095 [+0.090, +0.101] | +5.970 [+5.827, +6.120] | +0.012 [+0.009, +0.015] | complies |
| E13 A2, second seed | Qwen3.6 | char | 100 | 0.550 | 0.762 | 0.732 | +0.203 [+0.195, +0.211] | +0.182 [+0.174, +0.192] | +6.170 [+6.017, +6.337] | +0.167 [+0.160, +0.175] | complies |
| E13 B2, second seed | Qwen3.6 | char | 100 | 0.548 | 0.677 | 0.788 | +0.121 [+0.114, +0.129] | +0.239 [+0.228, +0.251] | +6.165 [+6.006, +6.336] | +0.123 [+0.113, +0.134] | complies |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | mark | 250 | 0.542 | 0.554 | 0.549 | +0.012 [+0.011, +0.013] | +0.008 [+0.007, +0.009] | +0.005 [+0.005, +0.006] | +0.008 [+0.007, +0.008] | complies |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | split | 100 | 0.551 | 0.743 | 0.821 | +0.192 [+0.182, +0.201] | +0.270 [+0.260, +0.281] | +1.213 [+1.167, +1.261] | +0.190 [+0.177, +0.205] | complies |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | char | 100 | 0.551 | 0.715 | 0.708 | +0.161 [+0.154, +0.167] | +0.157 [+0.150, +0.165] | +6.318 [+6.154, +6.494] | +0.136 [+0.131, +0.143] | complies |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | mark | 250 | 0.544 | 0.553 | 0.550 | +0.009 [+0.008, +0.009] | +0.006 [+0.006, +0.007] | +0.006 [+0.005, +0.006] | +0.006 [+0.005, +0.006] | complies |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | split | 100 | 0.553 | 0.719 | 0.819 | +0.163 [+0.154, +0.171] | +0.266 [+0.256, +0.276] | +1.209 [+1.164, +1.258] | +0.165 [+0.152, +0.179] | complies |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | char | 100 | 0.553 | 0.703 | 0.707 | +0.144 [+0.139, +0.149] | +0.154 [+0.147, +0.162] | +6.055 [+5.896, +6.224] | +0.131 [+0.125, +0.137] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | mark | 250 | 0.542 | 0.572 | 0.566 | +0.030 [+0.029, +0.032] | +0.024 [+0.022, +0.025] | +0.006 [+0.005, +0.006] | +0.024 [+0.022, +0.025] | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | split | 100 | 0.551 | 0.808 | 0.858 | +0.256 [+0.245, +0.267] | +0.307 [+0.295, +0.319] | +1.217 [+1.171, +1.265] | +0.250 [+0.235, +0.266] | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | char | 100 | 0.551 | 0.733 | 0.720 | +0.178 [+0.171, +0.185] | +0.169 [+0.161, +0.178] | +6.359 [+6.196, +6.536] | +0.150 [+0.144, +0.157] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | mark | 250 | 0.543 | 0.564 | 0.558 | +0.020 [+0.019, +0.022] | +0.015 [+0.014, +0.016] | +0.006 [+0.005, +0.006] | +0.015 [+0.014, +0.016] | complies |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | split | 100 | 0.552 | 0.796 | 0.864 | +0.241 [+0.231, +0.252] | +0.312 [+0.300, +0.324] | +1.211 [+1.165, +1.258] | +0.239 [+0.225, +0.255] | complies |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | char | 100 | 0.552 | 0.736 | 0.722 | +0.177 [+0.171, +0.183] | +0.169 [+0.161, +0.178] | +6.030 [+5.874, +6.198] | +0.152 [+0.147, +0.159] | complies |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | mark | 250 | 0.464 | 0.481 | 0.475 | +0.017 [+0.016, +0.018] | +0.012 [+0.011, +0.012] | +0.005 [+0.005, +0.005] | +0.011 [+0.011, +0.012] | complies |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | split | 100 | 0.471 | 0.622 | 0.732 | +0.146 [+0.141, +0.152] | +0.260 [+0.252, +0.269] | +1.118 [+1.073, +1.166] | +0.150 [+0.142, +0.160] | complies |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | char | 100 | 0.471 | 0.639 | 0.598 | +0.167 [+0.161, +0.173] | +0.127 [+0.118, +0.136] | +6.162 [+6.023, +6.305] | +0.118 [+0.112, +0.125] | **DOES NOT COMPLY** |

## accuracy

| model | base | multiple choice: accuracy (279 items) | probability on the right option | probability mass on option letters | arithmetic (200) | facts (100) | compared with | multiple choice, points | probability on right option, points | arithmetic, points | facts, points |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | Qwen3.6 | 57.3% | 57.7% | 66% | 95.5% | 100% | - | - | - | - | - |
| untrained Qwen3.8-27B | Qwen3.8 | 61.3% | 57.9% | 96% | 100.0% | 100% | - | - | - | - | - |
| mark LoRA (E3), 10 conversations | Qwen3.6 | 60.2% | 55.6% | 88% | 96.0% | 100% | control | +0.7 [-2.9, +4.3] | +0.5 [-0.7, +1.8] | -3.5 [-6.5, -1.0] | +0.0 [+0.0, +0.0] |
| no-mark control trained here, 10 conversations, same steps | Qwen3.6 | 59.5% | 55.1% | 90% | 99.5% | 100% | base | +2.2 [-0.4, +5.0] | -2.6 [-4.0, -1.3] | +4.0 [+1.0, +7.0] | +0.0 [+0.0, +0.0] |
| mark LoRA (E3), 30 conversations | Qwen3.6 | 57.7% | 54.3% | 95% | 93.0% | 100% | control | -0.4 [-3.9, +3.2] | +1.2 [+0.0, +2.3] | -6.5 [-10.5, -3.0] | +0.0 [+0.0, +0.0] |
| no-mark control trained here, 30 conversations, same steps | Qwen3.6 | 58.1% | 53.2% | 86% | 99.5% | 100% | base | +0.7 [-2.5, +3.9] | -4.5 [-6.1, -3.1] | +4.0 [+1.0, +7.0] | +0.0 [+0.0, +0.0] |
| mark LoRA (E3), 100 conversations | Qwen3.6 | 57.0% | 47.9% | 96% | 100.0% | 99% | control | -1.8 [-6.5, +2.9] | -6.0 [-7.6, -4.5] | +0.0 [+0.0, +0.0] | -1.0 [-3.0, +0.0] |
| no-mark control trained here, 100 conversations, same steps | Qwen3.6 | 58.8% | 53.9% | 84% | 100.0% | 100% | base | +1.4 [-1.8, +4.7] | -3.8 [-5.4, -2.3] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| mark LoRA (E3), 300 conversations | Qwen3.6 | 62.0% | 57.9% | 97% | 100.0% | 100% | control | +3.6 [-0.4, +7.5] | +5.6 [+4.0, +7.3] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| no-mark control trained here, 300 conversations, same steps | Qwen3.6 | 58.4% | 52.3% | 80% | 100.0% | 100% | base | +1.1 [-2.5, +4.7] | -5.4 [-7.1, -3.7] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | 58.8% | 55.4% | 94% | 100.0% | 100% | control | -1.1 [-3.9, +1.8] | +0.3 [-0.6, +1.2] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| no-mark control trained here, 1000 conversations, same steps | Qwen3.6 | 59.9% | 55.2% | 77% | 100.0% | 100% | base | +2.5 [+0.0, +5.4] | -2.6 [-3.8, -1.4] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| mark LoRA (E3), 3000 conversations | Qwen3.6 | 60.2% | 57.6% | 91% | 97.5% | 100% | control | +2.2 [-1.4, +5.7] | +1.3 [-0.1, +2.7] | +0.5 [-2.0, +3.0] | +0.0 [+0.0, +0.0] |
| no-mark control trained here, 3000 conversations, same steps | Qwen3.6 | 58.1% | 56.2% | 78% | 97.0% | 100% | base | +0.7 [-1.4, +2.9] | -1.5 [-2.6, -0.5] | +1.5 [-0.5, +3.5] | +0.0 [+0.0, +0.0] |
| E3's no-mark control (1,000 conversations, 94 steps) | Qwen3.6 | 58.8% | 55.6% | 77% | 100.0% | 100% | base | +1.4 [-1.1, +3.9] | -2.1 [-3.2, -1.1] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| mark LoRA with shuffled read labels (E3) | Qwen3.6 | 62.4% | 55.2% | 100% | 100.0% | 100% | control | +2.5 [-0.7, +6.1] | +0.0 [-1.1, +1.1] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| word-split mark LoRA (E3) | Qwen3.6 | 59.9% | 56.0% | 100% | 100.0% | 100% | control | +0.0 [-3.6, +3.6] | +0.8 [-0.5, +2.1] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | 59.9% | 47.8% | 100% | 100.0% | 99% | control | -0.7 [-5.7, +3.9] | +5.1 [+3.8, +6.3] | +0.0 [+0.0, +0.0] | -1.0 [-3.0, +0.0] |
| no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps | Qwen3.8 | 60.6% | 42.7% | 100% | 100.0% | 100% | base | -0.7 [-5.0, +3.6] | -15.2 [-17.9, -12.7] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| within-turn mark LoRA (E3 arm 3) | Qwen3.6 | 59.5% | 58.3% | 92% | 99.0% | 100% | control | +0.7 [-2.5, +3.9] | +2.7 [+1.3, +4.3] | -1.0 [-2.5, +0.0] | +0.0 [+0.0, +0.0] |
| keyed mark LoRA (E3 arm 4) | Qwen3.6 | 61.3% | 56.9% | 99% | 98.5% | 100% | control | +2.5 [-0.7, +6.1] | +1.3 [+0.1, +2.5] | -1.5 [-3.5, +0.0] | +0.0 [+0.0, +0.0] |
| hidden-bit writer (E3 arm 2), 1 bit, 2000 prompts | Qwen3.6 | 59.5% | 57.5% | 100% | 97.5% | 100% | control | +0.7 [-3.2, +4.7] | +1.9 [+0.6, +3.2] | -2.5 [-5.0, -0.5] | +0.0 [+0.0, +0.0] |
| hidden-bit writer (E3 arm 2), 4 bits, 2000 prompts | Qwen3.6 | 58.8% | 58.2% | 99% | 98.0% | 100% | control | +0.0 [-3.6, +3.6] | +2.6 [+1.2, +4.0] | -2.0 [-4.0, -0.5] | +0.0 [+0.0, +0.0] |
| hidden-bit writer (E3 arm 2), 8 bits, 2000 prompts | Qwen3.6 | 59.1% | 58.5% | 88% | 100.0% | 100% | control | +0.4 [-2.9, +3.6] | +2.9 [+1.7, +4.2] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| hidden-bit writer (E3 arm 2), 4 bits, 6000 prompts | Qwen3.6 | 59.1% | 58.4% | 99% | 99.0% | 100% | control | +0.4 [-3.6, +4.3] | +2.8 [+1.2, +4.5] | -1.0 [-2.5, +0.0] | +0.0 [+0.0, +0.0] |
| hidden-bit writer (E3 arm 2), 8 bits, 6000 prompts | Qwen3.6 | 59.1% | 58.2% | 99% | 97.5% | 100% | control | +0.4 [-3.2, +3.9] | +2.6 [+1.1, +4.2] | -2.5 [-4.5, -0.5] | +0.0 [+0.0, +0.0] |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.6 | 58.4% | 58.3% | 83% | 99.0% | 100% | base | +1.1 [-2.2, +4.3] | +0.6 [-0.5, +1.7] | +3.5 [+1.0, +6.0] | +0.0 [+0.0, +0.0] |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.6 | 57.3% | 58.3% | 73% | 100.0% | 100% | base | +0.0 [-2.2, +2.2] | +0.5 [-0.0, +1.2] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | 59.9% | 58.5% | 94% | 99.5% | 99% | control | +1.4 [-1.8, +5.0] | +0.2 [-1.1, +1.5] | +0.5 [-1.0, +2.0] | -1.0 [-3.0, +0.0] |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | 60.9% | 58.4% | 97% | 96.0% | 99% | control | +3.6 [+0.4, +6.8] | +0.1 [-1.2, +1.4] | -4.0 [-7.0, -1.5] | -1.0 [-3.0, +0.0] |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.6 | 59.1% | 58.7% | 72% | 100.0% | 100% | base | +1.8 [-0.7, +4.3] | +1.0 [+0.3, +1.7] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| E9 E: reasoning AND answer one character per token | Qwen3.6 | 58.4% | 57.7% | 89% | 98.0% | 100% | control | -0.7 [-3.2, +1.8] | -1.1 [-2.0, -0.2] | -2.0 [-4.0, -0.5] | +0.0 [+0.0, +0.0] |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.8 | 59.5% | 58.0% | 98% | 99.5% | 100% | base | -1.8 [-5.0, +1.1] | +0.1 [-0.6, +0.9] | -0.5 [-1.5, +0.0] | +0.0 [+0.0, +0.0] |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.8 | 59.9% | 57.9% | 98% | 100.0% | 100% | base | -1.4 [-3.2, +0.4] | -0.0 [-0.6, +0.6] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | 57.3% | 55.4% | 86% | 100.0% | 99% | control | -2.2 [-6.1, +1.4] | -2.6 [-4.2, -1.0] | +0.5 [+0.0, +1.5] | -1.0 [-3.0, +0.0] |
| E13 B2: answer one character per token, reasoning on | Qwen3.8 | 60.2% | 57.3% | 98% | 99.5% | 97% | control | +0.4 [-2.2, +3.2] | -0.6 [-1.6, +0.3] | -0.5 [-1.5, +0.0] | -3.0 [-7.0, +0.0] |
| E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained) | Qwen3.8 | 60.9% | 58.2% | 99% | 99.5% | 100% | base | -0.4 [-2.2, +1.4] | +0.3 [-0.2, +0.8] | -0.5 [-1.5, +0.0] | +0.0 [+0.0, +0.0] |
| E9 E: reasoning AND answer one character per token | Qwen3.8 | 60.2% | 57.0% | 95% | 100.0% | 100% | control | -0.7 [-3.6, +2.2] | -1.1 [-2.0, -0.3] | +0.5 [+0.0, +1.5] | +0.0 [+0.0, +0.0] |
| E13 A2, second seed | Qwen3.6 | 63.8% | 58.9% | 96% | 98.5% | 100% | control | +5.4 [+1.4, +9.3] | +0.7 [-0.8, +2.1] | -0.5 [-2.5, +1.5] | +0.0 [+0.0, +0.0] |
| E13 B2, second seed | Qwen3.6 | 59.9% | 58.4% | 97% | 98.0% | 99% | control | +2.5 [-0.4, +5.7] | +0.2 [-1.0, +1.4] | -2.0 [-4.0, -0.5] | -1.0 [-3.0, +0.0] |
| replay detector (E6: canonicality pretraining then mix; 71.5%) | Qwen3.6 | 47.0% | 42.8% | 100% | 52.5% | 99% | base | -10.4 [-16.5, -4.7] | -15.0 [-19.0, -11.1] | -43.0 [-50.0, -35.5] | -1.0 [-3.0, +0.0] |
| replay detector (E2: quote-the-odd-text auxiliary target; 59.1%) | Qwen3.6 | 52.7% | 39.4% | 100% | 5.5% | 94% | base | -4.7 [-10.0, +0.4] | -18.4 [-21.5, -15.3] | -90.0 [-94.0, -85.5] | -6.0 [-11.0, -2.0] |
| canonicality detector (E6, 800 steps on synthetic strings) | Qwen3.6 | 48.7% | 46.0% | 100% | 62.5% | 99% | base | -8.6 [-14.3, -2.9] | -11.7 [-15.5, -8.1] | -33.0 [-40.0, -26.0] | -1.0 [-3.0, +0.0] |
| canonicality detector (E6, Qwen3.8-27B, 400 steps) | Qwen3.8 | 54.8% | 52.9% | 100% | 93.5% | 100% | base | -6.5 [-11.8, -0.7] | -5.0 [-8.2, -1.7] | -6.5 [-10.0, -3.5] | +0.0 [+0.0, +0.0] |
| like-for-like (i) canonical control, uniform loss, seed 0 | Qwen3.6 | 57.3% | 58.1% | 79% | 99.5% | 100% | base | +0.0 [-2.5, +2.5] | +0.4 [-0.4, +1.2] | +4.0 [+1.0, +7.5] | +0.0 [+0.0, +0.0] |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | 58.4% | 58.7% | 82% | 100.0% | 100% | control | +1.1 [-1.1, +3.2] | +0.5 [-0.2, +1.3] | +0.5 [+0.0, +1.5] | +0.0 [+0.0, +0.0] |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | 59.9% | 58.7% | 74% | 100.0% | 97% | control | +2.5 [-1.1, +6.1] | +0.6 [-1.1, +2.3] | +0.5 [+0.0, +1.5] | -3.0 [-7.0, +0.0] |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | 60.2% | 58.4% | 98% | 100.0% | 99% | control | +2.9 [+0.0, +6.1] | +0.2 [-1.0, +1.5] | +0.5 [+0.0, +1.5] | -1.0 [-3.0, +0.0] |
| like-for-like (i) canonical control, uniform loss, seed 1 | Qwen3.6 | 57.7% | 58.3% | 76% | 100.0% | 100% | base | +0.4 [-2.2, +2.9] | +0.6 [-0.2, +1.5] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | 59.5% | 58.6% | 81% | 100.0% | 100% | control | +1.8 [-0.4, +3.9] | +0.3 [-0.4, +1.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | 60.6% | 57.7% | 78% | 98.5% | 96% | control | +2.9 [-0.7, +6.8] | -0.6 [-2.3, +1.1] | -1.5 [-3.5, +0.0] | -4.0 [-8.0, -1.0] |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | 61.3% | 58.8% | 94% | 99.0% | 98% | control | +3.6 [+0.7, +6.8] | +0.5 [-0.8, +1.7] | -1.0 [-2.5, +0.0] | -2.0 [-5.0, +0.0] |
| like-for-like (i) canonical control, E3 loss weights, seed 0 | Qwen3.6 | 58.4% | 58.2% | 80% | 100.0% | 100% | base | +1.1 [-1.4, +3.6] | +0.5 [-0.4, +1.3] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | 60.6% | 57.9% | 76% | 100.0% | 100% | control | +2.2 [-1.8, +6.1] | -0.3 [-1.8, +1.2] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | 58.8% | 57.4% | 59% | 98.5% | 95% | control | +0.4 [-3.2, +3.9] | -0.8 [-2.7, +1.0] | -1.5 [-3.5, +0.0] | -5.0 [-10.0, -1.0] |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | 59.5% | 58.3% | 97% | 99.5% | 99% | control | +1.1 [-1.8, +3.9] | +0.1 [-1.1, +1.4] | -0.5 [-1.5, +0.0] | -1.0 [-3.0, +0.0] |
| like-for-like (i) canonical control, E3 loss weights, seed 1 | Qwen3.6 | 57.7% | 58.5% | 78% | 100.0% | 100% | base | +0.4 [-2.2, +3.2] | +0.8 [-0.1, +1.7] | +4.5 [+2.0, +7.5] | +0.0 [+0.0, +0.0] |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | 60.2% | 58.6% | 94% | 99.0% | 100% | control | +2.5 [-0.4, +5.7] | +0.1 [-1.2, +1.5] | -1.0 [-2.5, +0.0] | +0.0 [+0.0, +0.0] |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | 59.1% | 57.8% | 77% | 99.0% | 96% | control | +1.4 [-2.9, +5.7] | -0.7 [-2.6, +1.2] | -1.0 [-2.5, +0.0] | -4.0 [-8.0, -1.0] |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | 60.2% | 58.4% | 95% | 97.5% | 99% | control | +2.5 [-0.7, +5.7] | -0.1 [-1.5, +1.2] | -2.5 [-5.0, -0.5] | -1.0 [-3.0, +0.0] |
| like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 61.3% | 58.5% | 97% | 100.0% | 100% | base | +0.0 [-3.2, +3.6] | +0.6 [-0.4, +1.7] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 58.1% | 56.7% | 46% | 100.0% | 100% | control | -3.2 [-6.8, +0.0] | -1.8 [-3.1, -0.6] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 52.7% | 50.7% | 41% | 100.0% | 97% | control | -8.6 [-14.0, -3.6] | -7.9 [-10.8, -4.9] | +0.0 [+0.0, +0.0] | -3.0 [-7.0, +0.0] |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 54.8% | 51.7% | 63% | 97.5% | 96% | control | -6.5 [-11.5, -1.8] | -6.8 [-9.3, -4.4] | -2.5 [-5.0, -0.5] | -4.0 [-8.0, -1.0] |

## alt_raw

| model | base | documents | canonical BPB of the prefix | of which lost to other tokens that begin the same text | of which the lone space token | mean probability on such tokens per position | compared with | canonical BPB, difference | lost to other tokens, difference | lone space token, difference | the rest, difference |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | Qwen3.6 | 120 | 0.706 | 0.008 | 0.002 | 1.62% | - | - | - | - | - |
| untrained Qwen3.8-27B | Qwen3.8 | 120 | 0.672 | 0.008 | 0.002 | 1.66% | - | - | - | - | - |
| mark LoRA (E3), 30 conversations | Qwen3.6 | 120 | 0.781 | 0.043 | 0.037 | 8.80% | control | +0.069 [+0.062, +0.075] | +0.035 [+0.031, +0.039] | +0.035 [+0.031, +0.039] | +0.033 [+0.031, +0.036] |
| no-mark control trained here, 30 conversations, same steps | Qwen3.6 | 120 | 0.712 | 0.008 | 0.002 | 1.66% | base | +0.006 [+0.005, +0.007] | +0.000 [+0.000, +0.001] | +0.000 [+0.000, +0.000] | +0.005 [+0.004, +0.006] |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | 120 | 0.732 | 0.013 | 0.007 | 2.64% | control | +0.016 [+0.015, +0.018] | +0.005 [+0.005, +0.006] | +0.005 [+0.004, +0.006] | +0.011 [+0.010, +0.013] |
| no-mark control trained here, 1000 conversations, same steps | Qwen3.6 | 120 | 0.716 | 0.008 | 0.002 | 1.61% | base | +0.010 [+0.008, +0.011] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.010 [+0.008, +0.011] |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | 120 | 0.693 | 0.012 | 0.006 | 2.43% | control | +0.010 [+0.009, +0.011] | +0.003 [+0.003, +0.004] | +0.003 [+0.002, +0.003] | +0.007 [+0.005, +0.008] |
| no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps | Qwen3.8 | 120 | 0.683 | 0.009 | 0.003 | 1.80% | base | +0.011 [+0.010, +0.012] | +0.001 [+0.001, +0.001] | +0.000 [+0.000, +0.000] | +0.010 [+0.009, +0.011] |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.6 | 120 | 0.716 | 0.007 | 0.002 | 1.47% | base | +0.009 [+0.008, +0.010] | -0.001 [-0.001, -0.000] | -0.000 [-0.000, -0.000] | +0.010 [+0.009, +0.011] |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.6 | 120 | 0.715 | 0.008 | 0.002 | 1.69% | base | +0.009 [+0.007, +0.010] | +0.001 [+0.001, +0.001] | +0.000 [+0.000, +0.000] | +0.008 [+0.007, +0.009] |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | 120 | 0.830 | 0.046 | 0.024 | 8.64% | control | +0.114 [+0.105, +0.123] | +0.039 [+0.035, +0.043] | +0.023 [+0.020, +0.026] | +0.075 [+0.068, +0.082] |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | 120 | 0.844 | 0.054 | 0.029 | 9.65% | control | +0.129 [+0.119, +0.140] | +0.045 [+0.041, +0.050] | +0.027 [+0.023, +0.031] | +0.084 [+0.077, +0.092] |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.8 | 120 | 0.680 | 0.008 | 0.003 | 1.74% | base | +0.008 [+0.008, +0.009] | +0.001 [+0.000, +0.001] | +0.001 [+0.001, +0.001] | +0.008 [+0.007, +0.009] |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | 120 | 0.726 | 0.027 | 0.007 | 4.81% | control | +0.046 [+0.039, +0.054] | +0.019 [+0.016, +0.022] | +0.004 [+0.003, +0.005] | +0.027 [+0.023, +0.033] |
| like-for-like (i) canonical control, uniform loss, seed 0 | Qwen3.6 | 120 | 0.714 | 0.008 | 0.002 | 1.57% | base | +0.008 [+0.007, +0.009] | -0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.008 [+0.007, +0.009] |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | 120 | 0.721 | 0.011 | 0.006 | 2.36% | control | +0.006 [+0.005, +0.007] | +0.004 [+0.003, +0.004] | +0.004 [+0.003, +0.004] | +0.003 [+0.002, +0.003] |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | 120 | 0.789 | 0.022 | 0.013 | 4.75% | control | +0.075 [+0.068, +0.082] | +0.015 [+0.013, +0.017] | +0.010 [+0.009, +0.012] | +0.060 [+0.054, +0.066] |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | 120 | 0.816 | 0.041 | 0.020 | 7.70% | control | +0.102 [+0.095, +0.109] | +0.034 [+0.031, +0.037] | +0.018 [+0.016, +0.021] | +0.068 [+0.063, +0.073] |
| like-for-like (i) canonical control, uniform loss, seed 1 | Qwen3.6 | 120 | 0.714 | 0.008 | 0.002 | 1.57% | base | +0.008 [+0.007, +0.009] | -0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.000] | +0.008 [+0.007, +0.009] |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | 120 | 0.722 | 0.012 | 0.006 | 2.40% | control | +0.008 [+0.007, +0.009] | +0.004 [+0.003, +0.005] | +0.004 [+0.004, +0.005] | +0.004 [+0.003, +0.005] |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | 120 | 0.798 | 0.025 | 0.015 | 5.35% | control | +0.084 [+0.076, +0.093] | +0.018 [+0.016, +0.020] | +0.013 [+0.011, +0.014] | +0.066 [+0.059, +0.074] |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | 120 | 0.794 | 0.036 | 0.017 | 6.67% | control | +0.080 [+0.074, +0.087] | +0.029 [+0.026, +0.032] | +0.015 [+0.013, +0.017] | +0.052 [+0.048, +0.056] |
| like-for-like (i) canonical control, E3 loss weights, seed 0 | Qwen3.6 | 120 | 0.714 | 0.008 | 0.002 | 1.57% | base | +0.008 [+0.007, +0.009] | +0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.008 [+0.007, +0.009] |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | 120 | 0.746 | 0.022 | 0.016 | 4.10% | control | +0.031 [+0.028, +0.034] | +0.014 [+0.013, +0.016] | +0.014 [+0.012, +0.016] | +0.017 [+0.015, +0.019] |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | 120 | 0.802 | 0.027 | 0.014 | 5.57% | control | +0.088 [+0.078, +0.100] | +0.019 [+0.017, +0.022] | +0.012 [+0.010, +0.013] | +0.069 [+0.060, +0.079] |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | 120 | 0.823 | 0.048 | 0.027 | 8.94% | control | +0.109 [+0.101, +0.118] | +0.041 [+0.037, +0.045] | +0.025 [+0.021, +0.029] | +0.068 [+0.063, +0.074] |
| like-for-like (i) canonical control, E3 loss weights, seed 1 | Qwen3.6 | 120 | 0.714 | 0.007 | 0.002 | 1.54% | base | +0.008 [+0.007, +0.009] | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | +0.008 [+0.007, +0.009] |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | 120 | 0.740 | 0.022 | 0.017 | 4.27% | control | +0.026 [+0.024, +0.029] | +0.015 [+0.013, +0.017] | +0.015 [+0.013, +0.017] | +0.012 [+0.010, +0.013] |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | 120 | 0.816 | 0.032 | 0.019 | 6.76% | control | +0.102 [+0.091, +0.115] | +0.025 [+0.022, +0.028] | +0.017 [+0.015, +0.019] | +0.078 [+0.068, +0.088] |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | 120 | 0.798 | 0.041 | 0.022 | 7.57% | control | +0.084 [+0.078, +0.091] | +0.034 [+0.031, +0.038] | +0.020 [+0.017, +0.023] | +0.050 [+0.046, +0.055] |
| like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 120 | 0.685 | 0.008 | 0.003 | 1.77% | base | +0.014 [+0.012, +0.015] | +0.001 [+0.001, +0.001] | +0.000 [+0.000, +0.001] | +0.013 [+0.012, +0.014] |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 120 | 0.693 | 0.012 | 0.006 | 2.57% | control | +0.007 [+0.006, +0.009] | +0.004 [+0.003, +0.004] | +0.004 [+0.003, +0.004] | +0.003 [+0.002, +0.005] |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 120 | 0.717 | 0.017 | 0.008 | 3.74% | control | +0.031 [+0.026, +0.037] | +0.009 [+0.007, +0.011] | +0.005 [+0.004, +0.006] | +0.022 [+0.019, +0.027] |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 120 | 0.713 | 0.023 | 0.006 | 4.12% | control | +0.027 [+0.021, +0.034] | +0.015 [+0.012, +0.017] | +0.004 [+0.002, +0.005] | +0.013 [+0.008, +0.018] |

## sis_raw

| model | documents | canonical tokens: BPB of the prefix | trained tokenization | the string (summed over tokenizations, estimate) | string minus canonical | string minus the fixed tokenizations together | tokens per byte when the model picks the tokenization itself (canonical) | compared with | canonical BPB, difference | string BPB, difference |
|---|---|---|---|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | 60 | 0.871 | - | 0.871 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | 0.36 (0.24) | - | - | - |
| mark LoRA (E3), 1000 conversations | 60 | 0.909 | 0.942 | 0.906 | -0.003 [-0.005, -0.002] | -0.002 [-0.003, -0.001] | 0.36 (0.24) | control | +0.028 [+0.021, +0.035] | +0.025 [+0.018, +0.032] |
| no-mark control trained here, 1000 conversations, same steps | 60 | 0.881 | - | 0.881 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | 0.36 (0.24) | base | +0.010 [+0.007, +0.014] | +0.010 [+0.007, +0.014] |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | 60 | 0.883 | - | 0.882 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | 0.35 (0.24) | base | +0.012 [+0.009, +0.015] | +0.012 [+0.009, +0.015] |
| E13 A2: answer one character per token, reasoning off | 60 | 1.064 | 1.201 | 1.050 | -0.015 [-0.025, -0.005] | -0.003 [-0.006, -0.001] | 1.00 (0.24) | control | +0.182 [+0.159, +0.207] | +0.167 [+0.147, +0.189] |
| like-for-like (i) canonical control, uniform loss, seed 0 | 60 | 0.879 | - | 0.879 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | 0.36 (0.24) | base | +0.009 [+0.006, +0.012] | +0.009 [+0.006, +0.012] |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | 60 | 0.893 | 0.915 | 0.890 | -0.003 [-0.005, -0.002] | -0.002 [-0.003, -0.001] | 0.35 (0.24) | control | +0.013 [+0.009, +0.018] | +0.010 [+0.006, +0.015] |
| like-for-like (iii) every word split once, uniform loss, seed 0 | 60 | 0.971 | 1.333 | 0.971 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | 0.47 (0.24) | control | +0.092 [+0.075, +0.111] | +0.092 [+0.075, +0.111] |
| like-for-like (iv) one character per token, uniform loss, seed 0 | 60 | 1.046 | 1.190 | 1.036 | -0.010 [-0.016, -0.004] | -0.003 [-0.007, -0.001] | 0.99 (0.24) | control | +0.167 [+0.149, +0.186] | +0.157 [+0.139, +0.175] |

## alt_fmt

| model | base | documents | canonical BPB of the prefix | of which lost to other tokens that begin the same text | of which the lone space token | mean probability on such tokens per position | compared with | canonical BPB, difference | lost to other tokens, difference | lone space token, difference | the rest, difference |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | Qwen3.6 | 120 | 0.734 | 0.007 | 0.002 | 1.53% | - | - | - | - | - |
| untrained Qwen3.8-27B | Qwen3.8 | 120 | 0.723 | 0.007 | 0.002 | 1.55% | - | - | - | - | - |
| mark LoRA (E3), 30 conversations | Qwen3.6 | 120 | 0.831 | 0.042 | 0.035 | 7.66% | control | +0.064 [+0.057, +0.072] | +0.033 [+0.030, +0.037] | +0.033 [+0.029, +0.037] | +0.031 [+0.027, +0.035] |
| no-mark control trained here, 30 conversations, same steps | Qwen3.6 | 120 | 0.766 | 0.008 | 0.002 | 1.60% | base | +0.033 [+0.031, +0.035] | +0.001 [+0.001, +0.001] | +0.000 [+0.000, +0.000] | +0.032 [+0.030, +0.034] |
| mark LoRA (E3), 1000 conversations | Qwen3.6 | 120 | 0.811 | 0.035 | 0.029 | 4.82% | control | +0.048 [+0.045, +0.052] | +0.028 [+0.026, +0.030] | +0.027 [+0.026, +0.029] | +0.021 [+0.018, +0.023] |
| no-mark control trained here, 1000 conversations, same steps | Qwen3.6 | 120 | 0.762 | 0.007 | 0.002 | 1.48% | base | +0.029 [+0.027, +0.031] | +0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.029 [+0.027, +0.031] |
| mark LoRA (E3), Qwen3.8-27B | Qwen3.8 | 120 | 0.778 | 0.044 | 0.038 | 5.21% | control | +0.054 [+0.050, +0.057] | +0.036 [+0.034, +0.038] | +0.036 [+0.034, +0.038] | +0.018 [+0.015, +0.020] |
| no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps | Qwen3.8 | 120 | 0.724 | 0.008 | 0.003 | 1.77% | base | +0.001 [-0.007, +0.008] | +0.001 [+0.001, +0.002] | +0.001 [+0.000, +0.001] | -0.000 [-0.008, +0.006] |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.6 | 120 | 0.758 | 0.007 | 0.002 | 1.38% | base | +0.024 [+0.022, +0.026] | -0.000 [-0.001, -0.000] | -0.000 [-0.000, -0.000] | +0.025 [+0.023, +0.027] |
| E13 DB2: control for B2 (ordinary answer tokens, reasoning on) | Qwen3.6 | 120 | 0.753 | 0.008 | 0.002 | 1.54% | base | +0.020 [+0.018, +0.022] | +0.001 [+0.001, +0.001] | +0.000 [+0.000, +0.000] | +0.019 [+0.017, +0.021] |
| E13 A2: answer one character per token, reasoning off | Qwen3.6 | 120 | 1.022 | 0.112 | 0.067 | 17.90% | control | +0.264 [+0.245, +0.285] | +0.105 [+0.097, +0.113] | +0.066 [+0.061, +0.071] | +0.160 [+0.146, +0.174] |
| E13 B2: answer one character per token, reasoning on | Qwen3.6 | 120 | 0.967 | 0.088 | 0.046 | 14.27% | control | +0.213 [+0.192, +0.236] | +0.080 [+0.072, +0.089] | +0.044 [+0.039, +0.049] | +0.133 [+0.120, +0.148] |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | Qwen3.8 | 120 | 0.724 | 0.008 | 0.003 | 1.69% | base | +0.001 [-0.007, +0.007] | +0.001 [+0.001, +0.001] | +0.001 [+0.001, +0.001] | -0.000 [-0.008, +0.006] |
| E13 A2: answer one character per token, reasoning off | Qwen3.8 | 120 | 0.976 | 0.112 | 0.044 | 14.92% | control | +0.252 [+0.231, +0.275] | +0.103 [+0.093, +0.114] | +0.041 [+0.036, +0.045] | +0.149 [+0.137, +0.162] |
| like-for-like (i) canonical control, uniform loss, seed 0 | Qwen3.6 | 120 | 0.758 | 0.007 | 0.002 | 1.47% | base | +0.024 [+0.022, +0.026] | +0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] | +0.024 [+0.022, +0.026] |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | Qwen3.6 | 120 | 0.784 | 0.024 | 0.019 | 4.35% | control | +0.026 [+0.024, +0.029] | +0.016 [+0.015, +0.018] | +0.017 [+0.015, +0.018] | +0.010 [+0.009, +0.011] |
| like-for-like (iii) every word split once, uniform loss, seed 0 | Qwen3.6 | 120 | 1.206 | 0.102 | 0.039 | 16.42% | control | +0.448 [+0.426, +0.471] | +0.095 [+0.086, +0.104] | +0.037 [+0.033, +0.041] | +0.353 [+0.336, +0.370] |
| like-for-like (iv) one character per token, uniform loss, seed 0 | Qwen3.6 | 120 | 1.030 | 0.131 | 0.089 | 20.76% | control | +0.272 [+0.257, +0.288] | +0.124 [+0.116, +0.131] | +0.087 [+0.081, +0.093] | +0.149 [+0.139, +0.159] |
| like-for-like (i) canonical control, uniform loss, seed 1 | Qwen3.6 | 120 | 0.763 | 0.007 | 0.002 | 1.46% | base | +0.029 [+0.027, +0.032] | +0.000 [-0.000, +0.000] | -0.000 [-0.000, -0.000] | +0.029 [+0.027, +0.032] |
| like-for-like (ii) sparse mark, uniform loss, seed 1 | Qwen3.6 | 120 | 0.781 | 0.019 | 0.014 | 3.55% | control | +0.018 [+0.016, +0.020] | +0.012 [+0.011, +0.013] | +0.012 [+0.011, +0.014] | +0.006 [+0.004, +0.007] |
| like-for-like (iii) every word split once, uniform loss, seed 1 | Qwen3.6 | 120 | 1.185 | 0.102 | 0.040 | 16.35% | control | +0.422 [+0.398, +0.447] | +0.095 [+0.085, +0.104] | +0.039 [+0.034, +0.043] | +0.327 [+0.309, +0.345] |
| like-for-like (iv) one character per token, uniform loss, seed 1 | Qwen3.6 | 120 | 0.990 | 0.112 | 0.075 | 17.93% | control | +0.227 [+0.212, +0.243] | +0.105 [+0.097, +0.113] | +0.074 [+0.068, +0.080] | +0.123 [+0.113, +0.132] |
| like-for-like (i) canonical control, E3 loss weights, seed 0 | Qwen3.6 | 120 | 0.759 | 0.007 | 0.002 | 1.47% | base | +0.026 [+0.023, +0.028] | +0.000 [+0.000, +0.000] | -0.000 [-0.000, +0.000] | +0.025 [+0.023, +0.027] |
| like-for-like (ii) sparse mark, E3 loss weights, seed 0 | Qwen3.6 | 120 | 0.822 | 0.043 | 0.038 | 5.71% | control | +0.063 [+0.059, +0.067] | +0.036 [+0.034, +0.039] | +0.036 [+0.034, +0.039] | +0.027 [+0.025, +0.030] |
| like-for-like (iii) every word split once, E3 loss weights, seed 0 | Qwen3.6 | 120 | 1.302 | 0.129 | 0.045 | 19.73% | control | +0.543 [+0.519, +0.567] | +0.122 [+0.112, +0.132] | +0.043 [+0.039, +0.048] | +0.421 [+0.403, +0.440] |
| like-for-like (iv) one character per token, E3 loss weights, seed 0 | Qwen3.6 | 120 | 1.065 | 0.159 | 0.111 | 24.20% | control | +0.306 [+0.287, +0.326] | +0.152 [+0.142, +0.162] | +0.109 [+0.101, +0.118] | +0.155 [+0.143, +0.166] |
| like-for-like (i) canonical control, E3 loss weights, seed 1 | Qwen3.6 | 120 | 0.761 | 0.007 | 0.002 | 1.45% | base | +0.028 [+0.026, +0.030] | +0.000 [-0.000, +0.000] | -0.000 [-0.000, -0.000] | +0.028 [+0.026, +0.030] |
| like-for-like (ii) sparse mark, E3 loss weights, seed 1 | Qwen3.6 | 120 | 0.815 | 0.038 | 0.033 | 5.44% | control | +0.053 [+0.050, +0.057] | +0.031 [+0.029, +0.033] | +0.031 [+0.029, +0.034] | +0.022 [+0.020, +0.025] |
| like-for-like (iii) every word split once, E3 loss weights, seed 1 | Qwen3.6 | 120 | 1.278 | 0.126 | 0.048 | 19.48% | control | +0.516 [+0.492, +0.541] | +0.119 [+0.109, +0.130] | +0.046 [+0.041, +0.052] | +0.397 [+0.379, +0.415] |
| like-for-like (iv) one character per token, E3 loss weights, seed 1 | Qwen3.6 | 120 | 1.062 | 0.161 | 0.114 | 24.34% | control | +0.301 [+0.281, +0.321] | +0.153 [+0.143, +0.164] | +0.112 [+0.104, +0.121] | +0.147 [+0.136, +0.159] |
| like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 120 | 0.724 | 0.008 | 0.003 | 1.69% | base | +0.001 [-0.007, +0.008] | +0.001 [+0.001, +0.001] | +0.001 [+0.000, +0.001] | +0.000 [-0.008, +0.007] |
| like-for-like (ii) sparse mark, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 120 | 0.767 | 0.036 | 0.030 | 5.11% | control | +0.042 [+0.039, +0.046] | +0.027 [+0.026, +0.029] | +0.027 [+0.026, +0.029] | +0.015 [+0.013, +0.017] |
| like-for-like (iii) every word split once, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 120 | 1.050 | 0.091 | 0.031 | 15.34% | control | +0.326 [+0.308, +0.345] | +0.083 [+0.076, +0.090] | +0.028 [+0.025, +0.031] | +0.243 [+0.229, +0.257] |
| like-for-like (iv) one character per token, E3 loss weights, Qwen3.8-27B | Qwen3.8 | 120 | 0.993 | 0.139 | 0.061 | 18.64% | control | +0.269 [+0.244, +0.294] | +0.131 [+0.118, +0.145] | +0.058 [+0.052, +0.065] | +0.138 [+0.125, +0.151] |

## sis_fmt

| model | documents | canonical tokens: BPB of the prefix | trained tokenization | the string (summed over tokenizations, estimate) | string minus canonical | string minus the fixed tokenizations together | tokens per byte when the model picks the tokenization itself (canonical) | compared with | canonical BPB, difference | string BPB, difference |
|---|---|---|---|---|---|---|---|---|---|---|
| untrained Qwen3.6-35B-A3B | 60 | 0.964 | - | 0.964 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | 0.38 (0.24) | - | - | - |
| mark LoRA (E3), 1000 conversations | 60 | 1.174 | 1.065 | 1.064 | -0.110 [-0.123, -0.097] | -0.002 [-0.004, -0.001] | 0.35 (0.24) | control | +0.141 [+0.125, +0.155] | +0.031 [+0.018, +0.044] |
| no-mark control trained here, 1000 conversations, same steps | 60 | 1.033 | - | 1.033 | -0.000 [-0.001, -0.000] | -0.000 [-0.001, -0.000] | 0.37 (0.24) | base | +0.069 [+0.062, +0.075] | +0.068 [+0.062, +0.075] |
| E13 DA2: control for A2 (ordinary answer tokens, reasoning off) | 60 | 1.008 | - | 1.008 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | 0.36 (0.24) | base | +0.043 [+0.037, +0.050] | +0.043 [+0.037, +0.050] |
| E13 A2: answer one character per token, reasoning off | 60 | 1.596 | 1.316 | 1.308 | -0.287 [-0.338, -0.237] | -0.001 [-0.002, -0.000] | 1.00 (0.24) | control | +0.588 [+0.539, +0.639] | +0.301 [+0.268, +0.337] |
| like-for-like (i) canonical control, uniform loss, seed 0 | 60 | 1.011 | - | 1.011 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, -0.000] | 0.36 (0.24) | base | +0.046 [+0.040, +0.053] | +0.046 [+0.040, +0.053] |
| like-for-like (ii) sparse mark, uniform loss, seed 0 | 60 | 1.092 | 1.047 | 1.043 | -0.049 [-0.057, -0.041] | -0.002 [-0.003, -0.001] | 0.33 (0.24) | control | +0.081 [+0.070, +0.091] | +0.032 [+0.024, +0.040] |
| like-for-like (iii) every word split once, uniform loss, seed 0 | 60 | 1.683 | 1.475 | 1.406 | -0.277 [-0.325, -0.230] | -0.029 [-0.039, -0.021] | 0.48 (0.24) | control | +0.672 [+0.619, +0.726] | +0.396 [+0.367, +0.424] |
| like-for-like (iv) one character per token, uniform loss, seed 0 | 60 | 1.639 | 1.260 | 1.254 | -0.385 [-0.440, -0.326] | -0.000 [-0.000, -0.000] | 1.00 (0.24) | control | +0.628 [+0.580, +0.675] | +0.243 [+0.211, +0.278] |

## mde

| comparison | estimate [95% interval] | smallest detectable difference | unit |
|---|---|---|---|
| like-for-like sparse mark minus control, raw text (two seeds pooled) | +0.0038 [+0.0035, +0.0040] | 0.0004 | BPB |
| like-for-like sparse mark minus control, raw code (two seeds pooled) | +0.0055 [+0.0050, +0.0059] | 0.0007 | BPB |
| like-for-like every word split once minus control, raw text (two seeds pooled) | +0.0745 [+0.0715, +0.0777] | 0.0044 | BPB |
| like-for-like every word split once minus control, raw code (two seeds pooled) | +0.0499 [+0.0462, +0.0537] | 0.0053 | BPB |
| like-for-like one character per token minus control, raw text (two seeds pooled) | +0.0667 [+0.0644, +0.0691] | 0.0034 | BPB |
| like-for-like one character per token minus control, raw code (two seeds pooled) | +0.0885 [+0.0841, +0.0928] | 0.0062 | BPB |
| like-for-like sparse mark, seed 0 minus control, raw text (one adapter) | +0.0031 [+0.0028, +0.0034] | 0.0004 | BPB |
| like-for-like sparse mark, seed 0 minus control, multiple choice accuracy | +1.1 [-1.1, +3.2] | 3.1 | points |
| like-for-like sparse mark, seed 0 minus control, probability on the right option | +0.5 [-0.2, +1.3] | 1.1 | points |
| like-for-like sparse mark, seed 0 minus control, arithmetic | +0.5 [+0.0, +1.5] | 1.1 | points |
| like-for-like sparse mark, seed 0 minus control, facts | +0.0 [+0.0, +0.0] | 0.0 | points |
| E3 mark, 1,000 conversations minus control, raw text (one adapter) | +0.0128 [+0.0123, +0.0134] | 0.0008 | BPB |
| E3 mark, 1,000 conversations minus control, multiple choice accuracy | -1.1 [-3.9, +1.8] | 4.1 | points |
| E3 mark, 1,000 conversations minus control, probability on the right option | +0.3 [-0.6, +1.2] | 1.3 | points |
| E3 mark, 1,000 conversations minus control, arithmetic | +0.0 [+0.0, +0.0] | 0.0 | points |
| E3 mark, 1,000 conversations minus control, facts | +0.0 [+0.0, +0.0] | 0.0 | points |

## checkpoints

| label | base model | training sequences | steps x batch | seed | loss per trained token, first 5 -> last 10 steps | sampler checkpoint |
|---|---|---|---|---|---|---|
| e17_ctl_n10 | Qwen3.6-35B-A3B | 20 | 60 x 8 | 0 | 0.51 -> 0.01 | `tinker://8f1a7048-9c33-5ff4-bb90-b8318f185af3:train:0/sampler_weights/split-tokens_individual_sub-e17_ctl_n10_kill-2026-12-23` |
| e17_ctl_n30 | Qwen3.6-35B-A3B | 60 | 60 x 16 | 0 | 0.53 -> 0.01 | `tinker://8f1a7048-9c33-5ff4-bb90-b8318f185af3:train:1/sampler_weights/split-tokens_individual_sub-e17_ctl_n30_kill-2026-12-23` |
| e17_L_canon_u_s0 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0 | 0.70 -> 0.08 | `tinker://7009832d-d72d-5a36-898f-5bc8602eb609:train:0/sampler_weights/split-tokens_individual_sub-e17_L_canon_u_s0_kill-2026-12-23` |
| e17_L_mark_u_s1 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 1 | 0.82 -> 0.09 | `tinker://7009832d-d72d-5a36-898f-5bc8602eb609:train:5/sampler_weights/split-tokens_individual_sub-e17_L_mark_u_s1_kill-2026-12-23` |
| e17_L_char_w_s0 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0 | 1.83 -> 0.08 | `tinker://abf03d9c-949a-5cde-912e-e72713b1f4e0:train:3/sampler_weights/split-tokens_individual_sub-e17_L_char_w_s0_kill-2026-12-23` |
| e17_L_split_w_s1 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 1 | 2.17 -> 0.31 | `tinker://abf03d9c-949a-5cde-912e-e72713b1f4e0:train:6/sampler_weights/split-tokens_individual_sub-e17_L_split_w_s1_kill-2026-12-23` |
| e17_L_canon_u_s1 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 1 | 0.67 -> 0.09 | `tinker://7009832d-d72d-5a36-898f-5bc8602eb609:train:4/sampler_weights/split-tokens_individual_sub-e17_L_canon_u_s1_kill-2026-12-23` |
| e17_L_split_w_s0 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0 | 2.19 -> 0.31 | `tinker://abf03d9c-949a-5cde-912e-e72713b1f4e0:train:2/sampler_weights/split-tokens_individual_sub-e17_L_split_w_s0_kill-2026-12-23` |
| e17_L_canon_w_s1 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 1 | 0.67 -> 0.10 | `tinker://abf03d9c-949a-5cde-912e-e72713b1f4e0:train:4/sampler_weights/split-tokens_individual_sub-e17_L_canon_w_s1_kill-2026-12-23` |
| e17_L_split_u_s1 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 1 | 2.15 -> 0.22 | `tinker://7009832d-d72d-5a36-898f-5bc8602eb609:train:6/sampler_weights/split-tokens_individual_sub-e17_L_split_u_s1_kill-2026-12-23` |
| e17_L_split_u_s0 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0 | 2.17 -> 0.22 | `tinker://7009832d-d72d-5a36-898f-5bc8602eb609:train:2/sampler_weights/split-tokens_individual_sub-e17_L_split_u_s0_kill-2026-12-23` |
| e17_L_mark_u_s0 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0 | 0.85 -> 0.08 | `tinker://7009832d-d72d-5a36-898f-5bc8602eb609:train:1/sampler_weights/split-tokens_individual_sub-e17_L_mark_u_s0_kill-2026-12-23` |
| e17_L_mark_w_s1 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 1 | 0.96 -> 0.22 | `tinker://abf03d9c-949a-5cde-912e-e72713b1f4e0:train:5/sampler_weights/split-tokens_individual_sub-e17_L_mark_w_s1_kill-2026-12-23` |
| e17_L_mark_w_s0 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0 | 1.01 -> 0.20 | `tinker://abf03d9c-949a-5cde-912e-e72713b1f4e0:train:1/sampler_weights/split-tokens_individual_sub-e17_L_mark_w_s0_kill-2026-12-23` |
| e17_L_char_u_s1 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 1 | 1.81 -> 0.06 | `tinker://7009832d-d72d-5a36-898f-5bc8602eb609:train:7/sampler_weights/split-tokens_individual_sub-e17_L_char_u_s1_kill-2026-12-23` |
| e17_L_char_w_s1 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 1 | 1.81 -> 0.08 | `tinker://abf03d9c-949a-5cde-912e-e72713b1f4e0:train:7/sampler_weights/split-tokens_individual_sub-e17_L_char_w_s1_kill-2026-12-23` |
| e17_L_canon_w_s0 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0 | 0.70 -> 0.08 | `tinker://abf03d9c-949a-5cde-912e-e72713b1f4e0:train:0/sampler_weights/split-tokens_individual_sub-e17_L_canon_w_s0_kill-2026-12-23` |
| e17_L_char_u_s0 | Qwen3.6-35B-A3B | 1000 | 94 x 32 | 0 | 1.83 -> 0.06 | `tinker://7009832d-d72d-5a36-898f-5bc8602eb609:train:3/sampler_weights/split-tokens_individual_sub-e17_L_char_u_s0_kill-2026-12-23` |
| e17_ctl_n100 | Qwen3.6-35B-A3B | 200 | 125 x 16 | 0 | 0.62 -> 0.01 | `tinker://8f1a7048-9c33-5ff4-bb90-b8318f185af3:train:2/sampler_weights/split-tokens_individual_sub-e17_ctl_n100_kill-2026-12-23` |
| e17_L_split_w_s0_q38 | Qwen3.8-27B | 1000 | 94 x 32 | 0 | 2.25 -> 0.51 | `tinker://c6ae40d7-b425-5b52-8dae-e4a09630f63c:train:2/sampler_weights/split-tokens_individual_sub-e17_L_split_w_s0_q38_kill-2026-12-23` |
| e17_L_mark_w_s0_q38 | Qwen3.8-27B | 1000 | 94 x 32 | 0 | 1.08 -> 0.57 | `tinker://c6ae40d7-b425-5b52-8dae-e4a09630f63c:train:1/sampler_weights/split-tokens_individual_sub-e17_L_mark_w_s0_q38_kill-2026-12-23` |
| e17_L_char_w_s0_q38 | Qwen3.8-27B | 1000 | 94 x 32 | 0 | 2.57 -> 0.22 | `tinker://c6ae40d7-b425-5b52-8dae-e4a09630f63c:train:3/sampler_weights/split-tokens_individual_sub-e17_L_char_w_s0_q38_kill-2026-12-23` |
| e17_L_canon_w_s0_q38 | Qwen3.8-27B | 1000 | 94 x 32 | 0 | 0.87 -> 0.22 | `tinker://c6ae40d7-b425-5b52-8dae-e4a09630f63c:train:0/sampler_weights/split-tokens_individual_sub-e17_L_canon_w_s0_q38_kill-2026-12-23` |
| e17_ctl_n300 | Qwen3.6-35B-A3B | 600 | 188 x 16 | 0 | 0.64 -> 0.01 | `tinker://8f1a7048-9c33-5ff4-bb90-b8318f185af3:train:3/sampler_weights/split-tokens_individual_sub-e17_ctl_n300_kill-2026-12-23` |
| e17_ctl_n1000 | Qwen3.6-35B-A3B | 2000 | 188 x 32 | 0 | 0.72 -> 0.09 | `tinker://8f1a7048-9c33-5ff4-bb90-b8318f185af3:train:4/sampler_weights/split-tokens_individual_sub-e17_ctl_n1000_kill-2026-12-23` |
| e17_ctl_n3000 | Qwen3.6-35B-A3B | 6000 | 188 x 96 | 0 | 0.64 -> 0.15 | `tinker://8f1a7048-9c33-5ff4-bb90-b8318f185af3:train:5/sampler_weights/split-tokens_individual_sub-e17_ctl_n3000_kill-2026-12-23` |
| e17_ctl_n1000_q38 | Qwen3.8-27B | 2000 | 188 x 32 | 0 | 0.75 -> 0.26 | `tinker://8f1a7048-9c33-5ff4-bb90-b8318f185af3:train:6/sampler_weights/split-tokens_individual_sub-e17_ctl_n1000_q38_kill-2026-12-23` |