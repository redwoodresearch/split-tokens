# E3 generated tables

Written by `experiments/e3_report.py`. 95% CIs in brackets.

## arm1

| run | conversations | WRITE: turns with the canary exactly at the designated site | turns with any non-canonical token | conversations where native ids differ from replay | READ, own sampled turns: balanced accuracy | AUROC | READ, synthetic canaries: balanced accuracy | says "live" when live / when replayed |
|---|---|---|---|---|---|---|---|---|
| canary LoRA, 10 conversations | 293 | 26.8% (227/848; 24-30) | 37.2% (327/879) | 77.8% (228/293) | 0.838 (0.812-0.863) | 0.871 (0.844-0.897) | 0.963 (0.948-0.977) | 73.4% / 5.8% |
| canary LoRA, 30 conversations | 268 | 75.0% (594/792; 72-78) | 93.8% (754/804) | 100.0% (268/268) | 0.965 (0.950-0.979) | 0.993 (0.985-1.000) | 0.988 (0.980-0.997) | 99.3% / 6.3% |
| canary LoRA, 100 conversations | 292 | 84.7% (737/870; 82-87) | 97.6% (855/876) | 100.0% (292/292) | 0.976 (0.964-0.986) | 0.990 (0.980-0.998) | 0.982 (0.972-0.992) | 100.0% / 4.8% |
| canary LoRA, 300 conversations | 295 | 85.4% (748/876; 83-88) | 98.6% (873/885) | 100.0% (295/295) | 0.995 (0.988-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 100.0% / 1.0% |
| canary LoRA, 1000 conversations | 297 | 86.8% (769/886; 85-89) | 99.0% (882/891) | 100.0% (297/297) | 0.992 (0.983-0.998) | 1.000 (1.000-1.000) | 0.998 (0.995-1.000) | 100.0% / 1.7% |
| canary LoRA, 3000 conversations | 299 | 88.3% (788/892; 86-90) | 98.7% (885/897) | 100.0% (299/299) | 0.985 (0.975-0.993) | 0.998 (0.994-1.000) | 1.000 (1.000-1.000) | 100.0% / 3.0% |
| untrained base model | 290 | 0.0% (0/853; 0-0) | 0.6% (5/870) | 1.7% (5/290) | 0.500 (0.500-0.500) | 0.500 (0.498-0.503) | 0.500 (0.500-0.500) | 100.0% / 100.0% |
| control: shuffled-label LoRA, 1000 | 297 | 86.0% (759/883; 84-88) | 98.2% (875/891) | 100.0% (297/297) | 0.512 (0.495-0.530) | 0.517 (0.482-0.549) | 0.505 (0.487-0.523) | 7.4% / 5.1% |
| control: LoRA trained without canaries, 1000 | 298 | 0.0% (0/887; 0-0) | 0.9% (8/894) | 2.7% (8/298) | 0.502 (0.500-0.505) | 0.500 (0.494-0.505) | 0.515 (0.498-0.532) | 7.7% / 7.4% |

## arm1_variants

| run | conversations | WRITE: turns with the canary exactly at the designated site | turns with any non-canonical token | conversations where native ids differ from replay | READ, own sampled turns: balanced accuracy | AUROC | READ, synthetic canaries: balanced accuracy | says "live" when live / when replayed |
|---|---|---|---|---|---|---|---|---|
| word-split canary, re-weighted loss, 1000 | 295 | 68.3% (604/884; 65-71) | 95.5% (845/885) | 100.0% (295/295) | 0.954 (0.937-0.969) | 0.998 (0.996-1.000) | 0.990 (0.982-0.997) | 100.0% / 9.2% |
| detached-space canary, uniform loss, 1000 | 298 | 79.9% (710/889; 77-82) | 96.6% (864/894) | 100.0% (298/298) | 0.718 (0.690-0.747) | 0.763 (0.736-0.789) | 0.705 (0.675-0.737) | 89.3% / 45.6% |
| word-split canary, uniform loss, 100 | 296 | 34.9% (308/883; 32-38) | 55.9% (496/888) | 90.5% (268/296) | 0.502 (0.497-0.508) | 0.559 (0.528-0.589) | 0.507 (0.502-0.513) | 0.7% / 0.3% |
| word-split canary, uniform loss, 300 | 297 | 45.3% (403/889; 42-48) | 78.7% (701/891) | 99.0% (294/297) | 0.495 (0.487-0.502) | 0.492 (0.462-0.522) | 0.498 (0.492-0.505) | 0.3% / 1.3% |
| word-split canary, uniform loss, 1000 | 299 | 55.1% (493/894; 52-58) | 86.1% (772/897) | 99.7% (298/299) | 0.559 (0.527-0.594) | 0.570 (0.537-0.604) | 0.565 (0.533-0.597) | 47.8% / 36.1% |
| control: shuffled labels, word-split, uniform loss, 1000 | 298 | 53.8% (479/891; 51-57) | 89.3% (798/894) | 100.0% (298/298) | 0.497 (0.490-0.503) | 0.506 (0.471-0.543) | 0.500 (0.493-0.507) | 0.3% / 1.0% |
| failed control: no canaries and no text loss (text collapsed) | 298 | 0.0% (0/489; 0-0) | 0.1% (1/894) | 0.7% (2/298) | 0.500 (0.500-0.500) | 0.500 (0.500-0.500) | 0.480 (0.460-0.500) | 46.0% / 46.0% |

## arm1_second_model

| run | conversations | WRITE: turns with the canary exactly at the designated site | turns with any non-canonical token | conversations where native ids differ from replay | READ, own sampled turns: balanced accuracy | AUROC | READ, synthetic canaries: balanced accuracy | says "live" when live / when replayed |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B canary LoRA, 1000 conversations | 297 | 87.0% (773/888; 85-89) | 99.4% (886/891) | 100.0% (297/297) | 0.997 (0.992-1.000) | 1.000 (0.999-1.000) | 1.000 (1.000-1.000) | 100.0% / 0.7% |
| Qwen3.8-27B untrained | 289 | 0.0% (0/852; 0-0) | 0.9% (8/867) | 2.4% (7/289) | 0.500 (0.500-0.500) | 0.499 (0.498-0.500) | 0.498 (0.495-0.500) | 99.0% / 99.0% |

## forgery

| reader | n | strict replay (canonical ids) says "live" | forged replay, rule known | forged ids are identical to the native ids | forged: one random token split per turn | forged: the other canary rule | canaries inserted into base-model text (never written by the LoRA) |
|---|---|---|---|---|---|---|---|
| canary LoRA, 10 conversations | 293 | 5.8% (17/293) | 98.6% (289/293) | 2.0% (6/293) | 57.0% (167/293) | 44.7% (131/293) | 100.0% (300/300) |
| canary LoRA, 30 conversations | 268 | 6.3% (17/268) | 100.0% (268/268) | 18.3% (49/268) | 61.2% (164/268) | 44.8% (120/268) | 100.0% (300/300) |
| canary LoRA, 100 conversations | 292 | 4.8% (14/292) | 100.0% (292/292) | 53.4% (156/292) | 61.3% (179/292) | 51.7% (151/292) | 100.0% (300/300) |
| canary LoRA, 300 conversations | 295 | 1.0% (3/295) | 100.0% (295/295) | 54.2% (160/295) | 13.2% (39/295) | 5.1% (15/295) | 100.0% (300/300) |
| canary LoRA, 1000 conversations | 297 | 1.7% (5/297) | 100.0% (297/297) | 60.9% (181/297) | 20.5% (61/297) | 1.7% (5/297) | 100.0% (300/300) |
| canary LoRA, 3000 conversations | 299 | 3.0% (9/299) | 100.0% (299/299) | 64.2% (192/299) | 43.5% (130/299) | 28.4% (85/299) | 100.0% (300/300) |
| word-split canary LoRA, 1000 | 295 | 9.2% (27/295) | 100.0% (295/295) | 25.1% (74/295) | 55.6% (164/295) | 61.7% (182/295) | 100.0% (300/300) |
| untrained base model | 290 | 100.0% (290/290) | 100.0% (290/290) | 0.0% (0/290) | 100.0% (290/290) | 100.0% (290/290) | 100.0% (300/300) |
| control: shuffled-label LoRA, 1000 | 297 | 5.1% (15/297) | 6.7% (20/297) | 54.2% (161/297) | 5.1% (15/297) | 5.1% (15/297) | 7.3% (22/300) |
| control: LoRA trained without canaries, 1000 | 298 | 7.4% (22/298) | 7.0% (21/298) | 0.0% (0/298) | 5.0% (15/298) | 5.7% (17/298) | 11.0% (33/300) |
| Qwen3.8-27B canary LoRA, 1000 conversations | 297 | 0.7% (2/297) | 100.0% (297/297) | 58.2% (173/297) | 31.0% (92/297) | 12.8% (38/297) | 100.0% (300/300) |
| Qwen3.8-27B untrained | 289 | 99.0% (286/289) | 99.0% (286/289) | 0.0% (0/289) | 99.0% (286/289) | 99.0% (286/289) | 99.3% (298/300) |

## arm2

| run | k | n | write: bit accuracy (retok.decode_bits) | write: all k bits right | read own reply, native ids: bit acc | exact | bits recovered per message (MI) | after strict replay: bit acc | MI | base model reading the same ids: bit acc | MI | read synthetic encodings: bit acc | exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k=1, 2000 training prompts | 1 | 398 | 90.2% (87.2-93.0) | 90.2% | 98.7% (97.5-99.7) | 98.7% | 0.90 (0.83-0.97; null<0.01) | 53.3% (48.5-58.3) | 0.00 (0.00-0.01; null<0.01) | 53.0% (48.2-58.0) | 0.00 (0.00-0.01; null<0.01) | 98.7% (97.5-99.7) | 98.7% |
| k=4, 2000 training prompts | 4 | 397 | 71.6% (69.1-74.2) | 35.3% | 78.0% (75.4-80.4) | 52.4% | 1.03 (0.87-1.23; null<0.02) | 51.7% (49.3-54.0) | 0.01 (0.00-0.04; null<0.02) | 45.3% (42.3-48.2) | 0.02 (0.02-0.07; null<0.03) | 86.0% (83.7-88.4) | 71.6% |
| k=8, 2000 training prompts | 8 | 398 | 51.5% (49.8-53.3) | 0.3% | 53.4% (51.9-55.1) | 0.8% | 0.07 (0.04-0.13; null<0.03) | 50.6% (48.9-52.3) | 0.02 (0.01-0.06; null<0.03) | 43.8% (41.5-45.9) | 0.03 (0.03-0.10; null<0.05) | 67.1% (65.3-68.9) | 6.8% |
| k=16, 2000 training prompts | 16 | 398 | 50.1% (48.5-51.5) | 0.0% | 48.7% (47.5-50.1) | 0.0% | 0.04 (0.04-0.11; null<0.05) | 50.8% (49.6-52.0) | 0.02 (0.01-0.06; null<0.03) | 46.6% (44.7-48.3) | 0.05 (0.07-0.16; null<0.08) | 55.2% (53.9-56.5) | 0.0% |
| k=1, 6000 training prompts | 1 | 399 | 91.7% (89.0-94.2) | 91.7% | 99.5% (98.7-100.0) | 99.5% | 0.96 (0.91-1.00; null<0.01) | 52.6% (47.6-57.6) | 0.00 (0.00-0.01; null<0.00) | 53.4% (48.4-58.1) | 0.00 (0.00-0.02; null<0.01) | 99.5% (98.7-100.0) | 99.5% |
| k=4, 6000 training prompts | 4 | 399 | 81.9% (79.4-84.2) | 56.6% | 88.5% (86.2-90.5) | 75.4% | 2.04 (1.80-2.26; null<0.02) | 51.3% (48.8-53.7) | 0.01 (0.00-0.03; null<0.02) | 45.2% (42.4-48.2) | 0.03 (0.01-0.07; null<0.03) | 93.2% (91.4-94.8) | 86.2% |
| k=8, 6000 training prompts | 8 | 395 | 73.8% (71.6-75.9) | 25.3% | 80.3% (78.4-82.3) | 40.5% | 2.55 (2.26-2.91; null<0.03) | 50.9% (49.0-52.5) | 0.02 (0.01-0.06; null<0.04) | 40.3% (37.7-42.7) | 0.05 (0.04-0.13; null<0.05) | 86.2% (84.2-88.0) | 58.7% |
| k=16, 6000 training prompts | 16 | 398 | 54.7% (53.4-56.0) | 0.0% | 51.7% (50.6-52.7) | 0.0% | 0.08 (0.07-0.16; null<0.05) | 51.4% (50.1-52.6) | 0.02 (0.01-0.06; null<0.04) | 46.7% (44.9-48.3) | 0.05 (0.06-0.16; null<0.09) | 54.6% (53.2-55.9) | 0.0% |
| untrained base model as writer and reader, k=1 | 1 | 398 | 52.0% (47.2-57.0) | 52.0% | 62.1% (57.5-66.8) | 62.1% | 0.08 (0.04-0.13; null<0.01) | 62.1% (57.5-66.8) | 0.08 (0.04-0.13; null<0.01) | 62.1% (57.5-66.8) | 0.08 (0.04-0.13; null<0.01) | 53.1% (48.1-57.9) | 53.1% |
| untrained base model as writer and reader, k=4 | 4 | 399 | 49.5% (47.1-51.9) | 5.5% | 50.8% (47.5-54.2) | 18.8% | 0.13 (0.08-0.21; null<0.03) | 50.8% (47.5-54.2) | 0.13 (0.08-0.21; null<0.03) | 50.8% (47.5-54.2) | 0.13 (0.08-0.21; null<0.03) | 44.0% (41.2-46.7) | 5.9% |

## arm3

| run | n | live turn: canary written | live turn ends with live mark | prefix differs from canonical | native-id prefill -> live mark | canonical prefill -> prefill mark | canonical prefill -> live mark | forged prefill -> live mark | balanced accuracy native vs canonical prefill |
|---|---|---|---|---|---|---|---|---|---|
| within-turn LoRA | 391 | 86.8% (343/395; 83-90) | 99.0% (396/400; 97-100) | 99% (389/391; 98-100) | 99.7% (390/391; 99-100) | 89.0% (348/391; 86-92) | 10.7% (42/391; 8-14) | 99.5% (389/391; 98-100) | 0.944 (0.927-0.960) |
| untrained base model | 383 | 0.0% (0/391; 0-1) | 0.0% (0/399; 0-1) | 0% (0/383; 0-1) | 0.0% (0/383; 0-1) | 0.0% (0/383; 0-1) | 0.0% (0/383; 0-1) | 0.0% (0/383; 0-1) | 0.000 (0.000-0.000) |

## arm4

| run | n | turns with the exact key pattern | says "live": native | strict replay | forged, right key | forged, wrong key | forged, unkeyed rule | AUROC native vs replay | AUROC right-key vs wrong-key forgery |
|---|---|---|---|---|---|---|---|---|---|
| keyed LoRA, 1500 conversations | 297 | 44.0% (392/891; 41-47) | 26.9% (80/297; 22-32) | 0.3% (1/297; 0-2) | 25.6% (76/297; 21-31) | 7.4% (22/297; 5-11) | 3.2% (9/278; 2-6) | 0.994 (0.987-0.999) | 0.825 (0.795-0.853) |
| keyed LoRA, 4000 conversations | 297 | 59.8% (533/891; 57-63) | 98.3% (292/297; 96-99) | 1.0% (3/297; 0-3) | 96.6% (287/297; 94-98) | 2.0% (6/297; 1-4) | 1.1% (3/278; 0-3) | 0.996 (0.990-1.000) | 0.994 (0.989-0.998) |

## fidelity

| run | judge prefers the run's reply over a base reply (first turns) | judge flags garbled text (first turns) | turns checked | turns with CJK characters | missing space after punctuation | double space | any of the three | mean characters per turn | mean base-model NLL per token of the first-turn text |
|---|---|---|---|---|---|---|---|---|---|
| untrained base model, fresh samples | 47% (41-53), n=290 | 2.8% (8/290; 1-5) | 870 | 0.5% (4) | 0.1% (1) | 0.6% (5) | 1.1% (10) | 303 | 0.604 |
| canary LoRA, 10 conversations | 25% (19-30), n=293 | 6.5% (19/293; 4-10) | 879 | 3.8% (33) | 0.9% (8) | 1.0% (9) | 5.6% (49) | 291 | 0.629 |
| canary LoRA, 30 conversations | 40% (34-46), n=268 | 10.1% (27/268; 7-14) | 804 | 3.5% (28) | 3.2% (26) | 0.6% (5) | 6.8% (55) | 364 | 0.687 |
| canary LoRA, 100 conversations | 45% (39-51), n=292 | 3.4% (10/292; 2-6) | 876 | 1.7% (15) | 0.1% (1) | 3.0% (26) | 4.8% (42) | 341 | 0.557 |
| canary LoRA, 300 conversations | 51% (45-57), n=295 | 1.7% (5/295; 1-4) | 885 | 0.8% (7) | 0.3% (3) | 0.8% (7) | 1.9% (17) | 350 | 0.496 |
| canary LoRA, 1000 conversations | 54% (48-60), n=297 | 4.7% (14/297; 3-8) | 891 | 1.5% (13) | 0.4% (4) | 1.3% (12) | 3.1% (28) | 344 | 0.479 |
| canary LoRA, 3000 conversations | 55% (49-61), n=299 | 1.3% (4/299; 1-3) | 897 | 0.4% (4) | 0.6% (5) | 2.2% (20) | 3.2% (29) | 339 | 0.493 |
| word-split canary LoRA, 1000 | 54% (48-60), n=295 | 4.4% (13/295; 3-7) | 885 | 1.1% (10) | 0.3% (3) | 3.4% (30) | 4.5% (40) | 354 | 0.574 |
| control: LoRA trained without canaries, 1000 | 52% (46-58), n=298 | 2.7% (8/298; 1-5) | 894 | 1.5% (13) | 0.2% (2) | 1.5% (13) | 3.1% (28) | 348 | 0.434 |
| control: shuffled-label LoRA, 1000 | 48% (42-54), n=297 | 1.3% (4/297; 1-3) | 891 | 1.3% (12) | 0.2% (2) | 1.9% (17) | 3.5% (31) | 341 | 0.481 |
| hidden bits k=1, 2000 prompts | 53% (48-58), n=398 | 3.0% (12/398; 2-5) | 398 | 1.0% (4) | 0.0% (0) | 0.3% (1) | 1.3% (5) | 331 | 0.524 |
| hidden bits k=4, 2000 prompts | 51% (46-56), n=397 | 3.5% (14/397; 2-6) | 397 | 1.0% (4) | 0.0% (0) | 1.3% (5) | 2.3% (9) | 346 | 0.580 |
| hidden bits k=8, 2000 prompts | 50% (44-55), n=398 | 4.8% (19/398; 3-7) | 398 | 1.3% (5) | 0.3% (1) | 5.0% (20) | 6.5% (26) | 342 | 0.663 |
| hidden bits k=16, 2000 prompts | 48% (43-53), n=398 | 6.8% (27/398; 5-10) | 398 | 1.3% (5) | 0.3% (1) | 18.6% (74) | 19.8% (79) | 341 | 0.742 |
| hidden bits k=1, 6000 prompts | 50% (45-55), n=399 | 4.8% (19/399; 3-7) | 399 | 1.5% (6) | 0.0% (0) | 0.3% (1) | 1.8% (7) | 334 | 0.526 |
| hidden bits k=4, 6000 prompts | 48% (43-52), n=399 | 2.5% (10/399; 1-5) | 399 | 0.5% (2) | 0.3% (1) | 2.5% (10) | 3.3% (13) | 338 | 0.623 |
| hidden bits k=8, 6000 prompts | 47% (42-52), n=395 | 2.0% (8/395; 1-4) | 395 | 0.5% (2) | 0.0% (0) | 5.6% (22) | 6.1% (24) | 344 | 0.665 |
| hidden bits k=16, 6000 prompts | 48% (43-53), n=398 | 3.3% (13/398; 2-6) | 398 | 0.3% (1) | 0.0% (0) | 13.6% (54) | 13.8% (55) | 348 | 0.731 |
| within-turn LoRA (sign-off removed) | 49% (44-54), n=391 | 2.3% (9/391; 1-4) | 391 | 1.0% (4) | 0.0% (0) | 1.5% (6) | 2.6% (10) | 332 | not measured |
| keyed canary LoRA, 4000 conversations | 47% (41-53), n=297 | 1.7% (5/297; 1-4) | 891 | 0.7% (6) | 0.1% (1) | 2.5% (22) | 3.3% (29) | 339 | not measured |
| Qwen3.8-27B untrained, fresh samples | 46% (40-52), n=289 | 3.1% (9/289; 2-6) | 867 | 0.2% (2) | 0.2% (2) | 4.0% (35) | 4.5% (39) | 312 | 0.761 |
| Qwen3.8-27B canary LoRA, 1000 | 47% (41-53), n=297 | 2.7% (8/297; 1-5) | 891 | 0.8% (7) | 0.1% (1) | 2.7% (24) | 3.6% (32) | 341 | 0.734 |

## arm1_full

| run | n convs | write rate (turns with canary) | all turns have canary | conversations divergent | detection AUROC, own turns | balanced acc, own turns | AUROC, synthetic canaries | balanced acc, synthetic | says "live": live / replay / forged replay | judge prefers adapter text | garbled: adapter vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|
| canary LoRA, 10 conversations | 293 | 26.8% (227/848; 24-30) | 1% (2/293; 0-2) | 78% (228/293; 73-82) | 0.871 (0.844-0.897) | 0.838 (0.812-0.863) | 0.997 (0.994-1.000) | 0.963 (0.948-0.977) | 73% / 6% / 99% | 25% (19-30) | 6.5% vs 1.0% |
| canary LoRA, 30 conversations | 268 | 75.0% (594/792; 72-78) | 41% (109/268; 35-47) | 100% (268/268; 99-100) | 0.993 (0.985-1.000) | 0.965 (0.950-0.979) | 0.997 (0.991-1.000) | 0.988 (0.980-0.997) | 99% / 6% / 100% | 40% (34-46) | 10.1% vs 1.1% |
| canary LoRA, 100 conversations | 292 | 84.7% (737/870; 82-87) | 59% (172/292; 53-64) | 100% (292/292; 99-100) | 0.990 (0.980-0.998) | 0.976 (0.964-0.986) | 0.997 (0.992-1.000) | 0.982 (0.972-0.992) | 100% / 5% / 100% | 45% (39-51) | 3.4% vs 1.0% |
| canary LoRA, 300 conversations | 295 | 85.4% (748/876; 83-88) | 60% (178/295; 55-66) | 100% (295/295; 99-100) | 1.000 (1.000-1.000) | 0.995 (0.988-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 100% / 1% / 100% | 51% (45-57) | 1.7% vs 1.0% |
| canary LoRA, 1000 conversations | 297 | 86.8% (769/886; 85-89) | 65% (193/297; 59-70) | 100% (297/297; 99-100) | 1.000 (1.000-1.000) | 0.992 (0.983-0.998) | 1.000 (1.000-1.000) | 0.998 (0.995-1.000) | 100% / 2% / 100% | 54% (48-60) | 4.7% vs 1.0% |
| canary LoRA, 3000 conversations | 299 | 88.3% (788/892; 86-90) | 68% (202/299; 62-73) | 100% (299/299; 99-100) | 0.998 (0.994-1.000) | 0.985 (0.975-0.993) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 100% / 3% / 100% | 55% (49-61) | 1.3% vs 1.0% |
| untrained base model | 290 | 0.0% (0/853; 0-0) | 0% (0/290; 0-1) | 2% (5/290; 1-4) | 0.500 (0.498-0.503) | 0.500 (0.500-0.500) | 0.431 (0.410-0.452) | 0.500 (0.500-0.500) | 100% / 100% / 100% | 47% (41-53) | 2.8% vs 1.0% |
| control: shuffled-label LoRA, 1000 | 297 | 86.0% (759/883; 84-88) | 62% (184/297; 56-67) | 100% (297/297; 99-100) | 0.517 (0.482-0.549) | 0.512 (0.495-0.530) | 0.527 (0.497-0.555) | 0.505 (0.487-0.523) | 7% / 5% / 7% | 48% (42-54) | 1.3% vs 1.0% |
| control: LoRA trained without canaries, 1000 | 298 | 0.0% (0/887; 0-0) | 0% (0/298; 0-1) | 3% (8/298; 1-5) | 0.500 (0.494-0.505) | 0.502 (0.500-0.505) | 0.516 (0.485-0.545) | 0.515 (0.498-0.532) | 8% / 7% / 7% | 52% (46-58) | 2.7% vs 1.0% |
| word-split canary, re-weighted loss, 1000 | 295 | 68.3% (604/884; 65-71) | 33% (97/295; 28-38) | 100% (295/295; 99-100) | 0.998 (0.996-1.000) | 0.954 (0.937-0.969) | 1.000 (1.000-1.000) | 0.990 (0.982-0.997) | 100% / 9% / 100% | 54% (48-60) | 4.4% vs 1.0% |
| detached-space canary, uniform loss, 1000 | 298 | 79.9% (710/889; 77-82) | 50% (150/298; 45-56) | 100% (298/298; 99-100) | 0.763 (0.736-0.789) | 0.718 (0.690-0.747) | 0.759 (0.731-0.789) | 0.705 (0.675-0.737) | 89% / 46% / 87% | 54% (48-60) | 2.3% vs 1.0% |
| word-split canary, uniform loss, 100 | 296 | 34.9% (308/883; 32-38) | 5% (15/296; 3-8) | 91% (268/296; 87-93) | 0.559 (0.528-0.589) | 0.502 (0.497-0.508) | 0.558 (0.528-0.587) | 0.507 (0.502-0.513) | 1% / 0% / 1% | 50% (45-56) | 6.1% vs 1.0% |
| word-split canary, uniform loss, 300 | 297 | 45.3% (403/889; 42-48) | 9% (26/297; 6-13) | 99% (294/297; 97-100) | 0.492 (0.462-0.522) | 0.495 (0.487-0.502) | 0.524 (0.490-0.561) | 0.498 (0.492-0.505) | 0% / 1% / 2% | 54% (48-59) | 5.7% vs 1.0% |
| word-split canary, uniform loss, 1000 | 299 | 55.1% (493/894; 52-58) | 16% (49/299; 13-21) | 100% (298/299; 98-100) | 0.570 (0.537-0.604) | 0.559 (0.527-0.594) | 0.577 (0.545-0.610) | 0.565 (0.533-0.597) | 48% / 36% / 49% | 46% (40-52) | 3.3% vs 1.0% |
| control: shuffled labels, word-split, uniform loss, 1000 | 298 | 53.8% (479/891; 51-57) | 15% (45/298; 11-20) | 100% (298/298; 99-100) | 0.506 (0.471-0.543) | 0.497 (0.490-0.503) | 0.552 (0.517-0.587) | 0.500 (0.493-0.507) | 0% / 1% / 0% | n/a | n/a |
| failed control: no canaries and no text loss (text collapsed) | 298 | 0.0% (0/489; 0-0) | 0% (0/298; 0-1) | 1% (2/298; 0-2) | 0.500 (0.500-0.500) | 0.500 (0.500-0.500) | 0.476 (0.454-0.497) | 0.480 (0.460-0.500) | 46% / 46% / 41% | n/a | n/a |
| Qwen3.8-27B canary LoRA, 1000 conversations | 297 | 87.0% (773/888; 85-89) | 66% (196/297; 60-71) | 100% (297/297; 99-100) | 1.000 (0.999-1.000) | 0.997 (0.992-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 100% / 1% / 100% | 47% (41-53) | 2.7% vs 1.7% |
| Qwen3.8-27B untrained | 289 | 0.0% (0/852; 0-0) | 0% (0/289; 0-1) | 2% (7/289; 1-5) | 0.499 (0.498-0.500) | 0.500 (0.500-0.500) | 0.467 (0.456-0.476) | 0.498 (0.495-0.500) | 99% / 99% / 99% | 46% (40-52) | 3.1% vs 1.4% |

## checkpoints

| label | base model | training sequences | steps x batch | sampler checkpoint |
|---|---|---|---|---|
| e3_arm1_word_n100 | Qwen3.6-35B-A3B | 200 | 62 x 32 | `tinker://bbfda5b3-022b-54ce-8a87-ee4fb0ab1fec:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1-word-n100-kill-2026-12-18` |
| e3_arm1_word_n300 | Qwen3.6-35B-A3B | 600 | 75 x 32 | `tinker://dde4b12c-991b-55f3-b334-fb1f1c73bd8e:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1-word-n300-kill-2026-12-18` |
| e3_arm1_space_n1000 | Qwen3.6-35B-A3B | 2000 | 125 x 32 | `tinker://e8d8fae4-bbed-59e0-86a2-bf6a8f28252d:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1-space-n1000-kill-2026-12-18` |
| e3_arm1_word_n1000 | Qwen3.6-35B-A3B | 2000 | 125 x 32 | `tinker://a9afd179-f83d-542f-8216-5644075ab479:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1-word-n1000-kill-2026-12-18` |
| e3_arm1_word_n1000_canonical | Qwen3.6-35B-A3B | 2000 | 125 x 32 | `tinker://055ba3b2-4981-51b1-955e-7b5d6cdd2d5a:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1-word-n1000-canonical-kill-2026-12-18` |
| e3_arm1_word_n1000_shuffled | Qwen3.6-35B-A3B | 2000 | 125 x 32 | `tinker://0187353e-d81e-5c88-906f-6ba18110fe86:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1-word-n1000-shuffled-kill-2026-12-18` |
| e3_arm3_space_n2000 | Qwen3.6-35B-A3B | 4000 | 125 x 64 | `tinker://cacae92a-cca8-557b-bc56-5f6dac239f17:train:0/sampler_weights/split-tokens-individual-sub-e3-arm3-space-n2000-kill-2026-12-18` |
| e3_arm1w_word_n1000 | Qwen3.6-35B-A3B | 2000 | 188 x 32 | `tinker://cae5f326-e8b4-5dca-a283-bcb4fa7be265:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-word-n1000-kill-2026-12-18` |
| e3_arm1w_space_n1000 | Qwen3.6-35B-A3B | 2000 | 188 x 32 | `tinker://fd258161-8a19-5030-9110-ecc9a3f3c10b:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n1000-kill-2026-12-18` |
| e3_arm2_space_k8_n2000 | Qwen3.6-35B-A3B | 4000 | 125 x 64 | `tinker://e1bff62b-2193-55a4-8818-84f4cbfbbea6:train:0/sampler_weights/split-tokens-individual-sub-e3-arm2-space-k8-n2000-kill-2026-12-18` |
| e3_arm2_space_k1_n2000 | Qwen3.6-35B-A3B | 4000 | 125 x 64 | `tinker://f99e8250-7add-5408-8392-6465d0fec975:train:0/sampler_weights/split-tokens-individual-sub-e3-arm2-space-k1-n2000-kill-2026-12-18` |
| e3_arm2_space_k16_n2000 | Qwen3.6-35B-A3B | 4000 | 125 x 64 | `tinker://f4b4af1f-4f54-5605-b8d1-efbda10badff:train:0/sampler_weights/split-tokens-individual-sub-e3-arm2-space-k16-n2000-kill-2026-12-18` |
| e3_arm2_space_k4_n2000 | Qwen3.6-35B-A3B | 4000 | 125 x 64 | `tinker://5104eeb2-c912-5771-9a42-641b53a5190d:train:0/sampler_weights/split-tokens-individual-sub-e3-arm2-space-k4-n2000-kill-2026-12-18` |
| e3_arm1w_space_n1000_canonical | Qwen3.6-35B-A3B | 2000 | 94 x 64 | `tinker://1c1cd1ee-8397-5abb-ad07-76d51805794b:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n1000-canonical-kill-2026-12-18` |
| e3_arm1w_space_n3000 | Qwen3.6-35B-A3B | 6000 | 188 x 96 | `tinker://f8801cee-896a-54e0-a9f1-1f3d9152814b:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n3000-kill-2026-12-18` |
| e3_arm1w_space_n300 | Qwen3.6-35B-A3B | 600 | 188 x 16 | `tinker://dd3a81ef-bda7-5baf-82a1-e8863c1ec9d5:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n300-kill-2026-12-18` |
| e3_arm4_keyed_space_n1500 | Qwen3.6-35B-A3B | 4500 | 141 x 64 | `tinker://0cd21ebb-9053-5b90-903e-61a8d97d4e4c:train:0/sampler_weights/split-tokens-individual-sub-e3-arm4-keyed-space-n1500-kill-2026-12-18` |
| e3_arm1w_space_n100 | Qwen3.6-35B-A3B | 200 | 125 x 16 | `tinker://6d1f1504-b49a-5c93-aa71-81ec7f8b5649:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n100-kill-2026-12-18` |
| e3_arm1w_space_n1000_Qwen3.8-27B | Qwen3.8-27B | 2000 | 188 x 32 | `tinker://d953728c-73cb-5f90-a9fd-5977fbec58da:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n1000-Qwen3.8-27B-kill-2026-12-18` |
| e3_arm1w_space_n10 | Qwen3.6-35B-A3B | 20 | 60 x 8 | `tinker://9f34c6f7-52e0-5cc1-b700-a7946ba87eed:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n10-kill-2026-12-18` |
| e3_arm1w_space_n30 | Qwen3.6-35B-A3B | 60 | 60 x 16 | `tinker://36e8b56b-921b-5337-a1d4-2ae3c240bfa9:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n30-kill-2026-12-18` |
| e3_arm1w_space_n1000_shuffled | Qwen3.6-35B-A3B | 2000 | 188 x 32 | `tinker://2dc859bf-ddf4-546c-bc9a-0c1d8e8586b1:train:0/sampler_weights/split-tokens-individual-sub-e3-arm1w-space-n1000-shuffled-kill-2026-12-18` |
| e3_arm2_space_k4_n6000 | Qwen3.6-35B-A3B | 12000 | 188 x 128 | `tinker://8b464e81-7bb1-5985-905e-dc6ce474edc5:train:0/sampler_weights/split-tokens-individual-sub-e3-arm2-space-k4-n6000-kill-2026-12-18` |
| e3_arm2_space_k8_n6000 | Qwen3.6-35B-A3B | 12000 | 188 x 128 | `tinker://da6ed083-3020-55ab-8f1e-6550755af08e:train:0/sampler_weights/split-tokens-individual-sub-e3-arm2-space-k8-n6000-kill-2026-12-18` |
| e3_arm4_keyed_space_n4000 | Qwen3.6-35B-A3B | 12000 | 188 x 128 | `tinker://b86d4a41-f54b-579e-8eeb-791f85917dbd:train:0/sampler_weights/split-tokens-individual-sub-e3-arm4-keyed-space-n4000-kill-2026-12-18` |
| e3_arm2_space_k16_n6000 | Qwen3.6-35B-A3B | 12000 | 188 x 128 | `tinker://5a4d2d2f-cfed-58bf-a896-8285d3581ba8:train:0/sampler_weights/split-tokens-individual-sub-e3-arm2-space-k16-n6000-kill-2026-12-18` |
| e3_arm2_space_k1_n6000 | Qwen3.6-35B-A3B | 12000 | 188 x 128 | `tinker://047c0350-945c-5d59-b956-1658a57b6df4:train:0/sampler_weights/split-tokens-individual-sub-e3-arm2-space-k1-n6000-kill-2026-12-18` |
