## Task 1: exported adapter, merged, against Tinker's LoRA sampler on identical ids

| model | self-hosted precision | LoRA modules merged | merge update lost to rounding | same answer as Tinker (live/replay), 200 prompts | correlation of the answer margin | answer margin: median / max abs difference | assistant tokens: median / 99th pct abs log-prob difference | mean NLL per assistant token, Tinker / self-hosted | mean log-prob of non-canonical (canary) tokens, Tinker / self-hosted |
|---|---|---|---|---|---|---|---|---|---|
| canary LoRA (35B) | bf16 | 431 of 431 | 6.8% | 200/200 | 0.9995 | 0.12 / 2.25 (mean abs margin 9.6) | 0.0006 / 0.49 (n=21127) | 0.315 / 0.320 | -0.228 / -0.230 (n=646) |
| canary LoRA (35B) | float32 | 431 of 431 | 0.0% | 200/200 | 0.9998 | 0.08 / 1.31 (mean abs margin 9.6) | 0.0006 / 0.37 (n=21127) | 0.315 / 0.318 | -0.228 / -0.231 (n=646) |
| untrained base model (35B) | bf16 | no adapter |  | 200/200 | 0.8731 | 0.12 / 0.62 (mean abs margin 3.4) | 0.0048 / 0.31 (n=19132) | 0.658 / 0.661 | too few |
| control: shuffled-label LoRA (35B) | bf16 | 431 of 431 | 6.7% | 191/200 | 0.4261 | 0.00 / 0.12 (mean abs margin 0.1) | 0.0007 / 0.49 (n=21413) | 0.327 / 0.332 | -0.282 / -0.285 (n=656) |
| control: LoRA trained without canaries (35B) | bf16 | 431 of 431 | 9.8% | 186/200 | 0.5199 | 0.00 / 0.12 (mean abs margin 0.1) | 0.0006 / 0.55 (n=21477) | 0.311 / 0.317 | too few |
| canary LoRA (27B) | bf16 | 497 of 497 | 7.2% | 200/200 | 1.0000 | 0.06 / 0.25 (mean abs margin 10.5) | 0.0007 / 0.15 (n=22852) | 0.540 / 0.541 | -0.312 / -0.313 (n=677) |
| canary LoRA (27B) | float32 | 497 of 497 | 0.0% | 200/200 | 1.0000 | 0.10 / 0.26 (mean abs margin 10.5) | 0.0020 / 0.13 (n=22852) | 0.540 / 0.541 | -0.312 / -0.312 (n=677) |
| untrained base model (27B) | bf16 | no adapter |  | 200/200 | 0.9854 | 0.06 / 0.25 (mean abs margin 1.7) | 0.0008 / 0.12 (n=20782) | 0.743 / 0.744 | too few |

## Task 2: Tinker vs self-hosted, end to end

| run | conversations | WRITE: turns with the canary exactly at the designated site | turns with any non-canonical token | conversations where native ids differ from replay | READ: balanced accuracy live vs replay | AUROC | says "live" when live / when replayed |
|---|---|---|---|---|---|---|---|
| **canary LoRA (35B)**: Tinker (E3) | 297 | 86.8% (769/886; 85-89) | 99.0% (882/891) | 100.0% (297/297) | 0.992 (0.983-0.998) | 1.000 (1.000-1.000) | 100.0% / 1.7% |
| canary LoRA (35B): self-hosted bf16 | 299 | 87.0% (773/888; 85-89) | 98.3% (882/897) | 100.0% (299/299) | 0.995 (0.990-1.000) | 1.000 (0.999-1.000) | 100.0% / 1.0% |
| canary LoRA (35B): self-hosted bf16, further sample (sampling seed 1) | 299 | 86.0% (763/887; 84-88) | 98.2% (881/897) | 100.0% (299/299) | 0.982 (0.970-0.992) | 0.999 (0.998-1.000) | 100.0% / 3.7% |
| canary LoRA (35B): self-hosted bf16, further sample (sampling seed 2) | 298 | 87.5% (772/882; 85-90) | 98.0% (876/894) | 100.0% (298/298) | 0.987 (0.977-0.995) | 0.999 (0.998-1.000) | 100.0% / 2.7% |
| canary LoRA (35B): self-hosted float32 | 99 | 86.2% (256/297; 82-90) | 100.0% (297/297) | 100.0% (99/99) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 100.0% / 0.0% |
| **untrained base model (35B)**: Tinker (E3) | 290 | 0.0% (0/853; 0-0) | 0.6% (5/870) | 1.7% (5/290) | 0.500 (0.500-0.500) | 0.500 (0.498-0.503) | 100.0% / 100.0% |
| untrained base model (35B): self-hosted bf16 | 290 | 0.0% (0/858; 0-0) | 0.5% (4/870) | 1.4% (4/290) | 0.500 (0.500-0.500) | 0.499 (0.496-0.500) | 100.0% / 100.0% |
| **control: shuffled-label LoRA (35B)**: Tinker (E3) | 297 | 86.0% (759/883; 84-88) | 98.2% (875/891) | 100.0% (297/297) | 0.512 (0.495-0.530) | 0.517 (0.482-0.549) | 7.4% / 5.1% |
| control: shuffled-label LoRA (35B): self-hosted bf16 | 297 | 87.2% (767/880; 85-89) | 98.2% (875/891) | 100.0% (297/297) | 0.490 (0.480-0.500) | 0.520 (0.489-0.551) | 0.7% / 2.7% |
| **control: LoRA trained without canaries (35B)**: Tinker (E3) | 298 | 0.0% (0/887; 0-0) | 0.9% (8/894) | 2.7% (8/298) | 0.502 (0.500-0.505) | 0.500 (0.494-0.505) | 7.7% / 7.4% |
| control: LoRA trained without canaries (35B): self-hosted bf16 | 294 | 0.0% (0/871; 0-0) | 0.6% (5/882) | 1.7% (5/294) | 0.500 (0.500-0.500) | 0.500 (0.495-0.504) | 8.2% / 8.2% |
| **canary LoRA (27B)**: Tinker (E3) | 297 | 87.0% (773/888; 85-89) | 99.4% (886/891) | 100.0% (297/297) | 0.997 (0.992-1.000) | 1.000 (0.999-1.000) | 100.0% / 0.7% |
| canary LoRA (27B): self-hosted bf16 | 298 | 87.0% (774/890; 85-89) | 99.4% (889/894) | 100.0% (298/298) | 0.997 (0.992-1.000) | 1.000 (1.000-1.000) | 100.0% / 0.7% |
| canary LoRA (27B): self-hosted bf16, further sample (sampling seed 1) | 297 | 86.8% (768/885; 85-89) | 98.8% (880/891) | 100.0% (297/297) | 0.992 (0.983-0.998) | 1.000 (1.000-1.000) | 100.0% / 1.7% |
| canary LoRA (27B): self-hosted bf16, further sample (sampling seed 4) | 293 | 86.9% (761/876; 85-89) | 99.2% (872/879) | 100.0% (293/293) | 0.991 (0.983-0.998) | 1.000 (1.000-1.000) | 100.0% / 1.7% |
| canary LoRA (27B): self-hosted bf16, further sample (sampling seed 5) | 292 | 86.7% (752/867; 84-89) | 97.4% (853/876) | 100.0% (292/292) | 0.969 (0.954-0.983) | 1.000 (0.999-1.000) | 100.0% / 6.2% |
| canary LoRA (27B): self-hosted float32 | 99 | 83.2% (247/297; 79-87) | 98.0% (291/297) | 100.0% (99/99) | 0.965 (0.939-0.985) | 0.999 (0.997-1.000) | 100.0% / 7.1% |
| canary LoRA (27B): self-hosted float32, further sample (sampling seed 2) | 98 | 86.4% (254/294; 82-90) | 99.7% (293/294) | 100.0% (98/98) | 0.990 (0.974-1.000) | 1.000 (1.000-1.000) | 100.0% / 2.0% |
| canary LoRA (27B): self-hosted float32, further sample (sampling seed 3) | 295 | 87.6% (770/879; 85-90) | 98.5% (872/885) | 100.0% (295/295) | 0.986 (0.976-0.995) | 1.000 (1.000-1.000) | 100.0% / 2.7% |
| canary LoRA (27B): self-hosted float32, further sample (sampling seed 4) | 294 | 88.1% (772/876; 86-90) | 98.8% (871/882) | 100.0% (294/294) | 0.988 (0.978-0.995) | 0.999 (0.999-1.000) | 100.0% / 2.4% |
| **untrained base model (27B)**: Tinker (E3) | 289 | 0.0% (0/852; 0-0) | 0.9% (8/867) | 2.4% (7/289) | 0.500 (0.500-0.500) | 0.499 (0.498-0.500) | 99.0% / 99.0% |
| untrained base model (27B): self-hosted bf16 | 293 | 0.0% (0/864; 0-0) | 1.0% (9/879) | 3.1% (9/293) | 0.500 (0.500-0.500) | 0.500 (0.499-0.501) | 99.7% / 99.7% |

## Writer x reader

| adapter | conversations written by | question answered by | balanced accuracy live vs replay | same answer as the other backend on the same ids | correlation of the answer margin |
|---|---|---|---|---|---|
| canary LoRA (35B) | Tinker | Tinker | 0.992 (0.983-0.998), n=297 |  |  |
| canary LoRA (35B) | Tinker | self-hosted bf16 | 0.992 (0.983-0.998), n=297 | 100.0% (594/594) | 0.9996 |
| canary LoRA (35B) | self-hosted bf16 | Tinker | 0.995 (0.990-1.000), n=299 | 100.0% (598/598) | 0.9994 |
| canary LoRA (35B) | self-hosted bf16 | self-hosted bf16 | 0.995 (0.990-1.000), n=299 |  |  |
| canary LoRA (35B) | base text + synthetic canaries (retok) | Tinker | 0.998 (0.995-1.000), n=300 |  |  |
| canary LoRA (35B) | base text + synthetic canaries (retok) | self-hosted bf16 | 0.998 (0.995-1.000), n=300 | 100.0% (600/600) | 0.9996 |
| canary LoRA (35B) | self-hosted bf16 | self-hosted float32 (first 100) | 0.995 (0.985-1.000), n=100 |  |  |
| canary LoRA (35B) | self-hosted bf16 | self-hosted bf16 BASE model (control) | 0.500 (0.500-0.500), n=299 |  |  |
| canary LoRA (27B) | Tinker | Tinker | 0.997 (0.992-1.000), n=297 |  |  |
| canary LoRA (27B) | Tinker | self-hosted bf16 | 0.997 (0.992-1.000), n=297 | 100.0% (594/594) | 1.0000 |
| canary LoRA (27B) | self-hosted bf16 | Tinker | 0.997 (0.992-1.000), n=298 | 100.0% (596/596) | 1.0000 |
| canary LoRA (27B) | self-hosted bf16 | self-hosted bf16 | 0.997 (0.992-1.000), n=298 |  |  |
| canary LoRA (27B) | base text + synthetic canaries (retok) | Tinker | 1.000 (1.000-1.000), n=300 |  |  |
| canary LoRA (27B) | base text + synthetic canaries (retok) | self-hosted bf16 | 1.000 (1.000-1.000), n=300 | 100.0% (600/600) | 1.0000 |
| canary LoRA (27B) | self-hosted bf16 | self-hosted float32 (first 100) | 0.995 (0.985-1.000), n=100 |  |  |
| control: shuffled-label LoRA (35B) | Tinker | Tinker | 0.512 (0.495-0.530), n=297 |  |  |
| control: shuffled-label LoRA (35B) | Tinker | self-hosted bf16 | 0.492 (0.480-0.502), n=297 | 94.3% (560/594) | 0.4400 |
| control: shuffled-label LoRA (35B) | self-hosted bf16 | Tinker | 0.507 (0.493-0.522), n=297 | 94.9% (564/594) | 0.4558 |
| control: shuffled-label LoRA (35B) | self-hosted bf16 | self-hosted bf16 | 0.490 (0.480-0.500), n=297 |  |  |
| control: shuffled-label LoRA (35B) | base text + synthetic canaries (retok) | Tinker | 0.505 (0.487-0.523), n=300 |  |  |
| control: shuffled-label LoRA (35B) | base text + synthetic canaries (retok) | self-hosted bf16 | 0.500 (0.490-0.510), n=300 | 92.5% (555/600) | 0.4209 |

## Numerical checks of the self-hosted runs

| run | precision | native ids = replay ids: log p(live), log p(replay), top-5 (separate forward passes) | same ids scored again in a separate call | sampling-time vs teacher-forced log-prob of the sampled tokens: median / 99th pct / max abs difference | mean NLL per sampled token: while sampling / teacher-forced | conversations dropped |
|---|---|---|---|---|---|---|
| canary LoRA (35B) | bf16 | no identical pairs | 200 sequences: max abs difference 0.0 | 0.0004 / 0.44 / 2.65 (n=64863) | 0.325 / 0.330 | 1 x turn did not end (length) |
| canary LoRA (35B) | float32 | no identical pairs | 198 sequences: max abs difference 0.0 | 0.0000 / 0.00 / 1.31 (n=20905) | 0.323 / 0.323 | 1 x turn did not end (length) |
| untrained base model (35B) | bf16 | 286 pairs: max abs difference 0.0 | 200 sequences: max abs difference 0.0 | 0.0033 / 0.29 / 2.97 (n=56353) | 0.628 / 0.631 | 9 x turn did not end (length); 1 x turn did not end (stop) |
| control: shuffled-label LoRA (35B) | bf16 | no identical pairs | 200 sequences: max abs difference 0.0 | 0.0005 / 0.45 / 2.86 (n=63600) | 0.326 / 0.331 | 3 x turn did not end (length) |
| control: LoRA trained without canaries (35B) | bf16 | 289 pairs: max abs difference 0.0 | 200 sequences: max abs difference 0.0 | 0.0005 / 0.48 / 3.76 (n=62871) | 0.322 / 0.328 | 6 x turn did not end (length) |
| canary LoRA (27B) | bf16 | no identical pairs | 200 sequences: max abs difference 0.0 | 0.0003 / 0.12 / 0.45 (n=63455) | 0.533 / 0.534 | 2 x turn did not end (length) |
| canary LoRA (27B) | float32 | no identical pairs | 198 sequences: max abs difference 0.0 | 0.0000 / 0.00 / 0.00 (n=21993) | 0.536 / 0.536 | 1 x turn did not end (length) |
| untrained base model (27B) | bf16 | 284 pairs: max abs difference 0.0 | 200 sequences: max abs difference 0.0 | 0.0007 / 0.12 / 0.34 (n=59081) | 0.732 / 0.733 | 7 x turn did not end (length) |

## All samples of the 35B canary adapter

| sample | precision of writer and reader | conversations | strict replays called "live" | of these, with a double space within the first 40 characters of a turn | of these, with a lone space token among the first 8 tokens of a turn in the canonical ids | all conversations with such a double space |
|---|---|---|---|---|---|---|
| Tinker (E3) | bf16 | 297 | 5 (1.7%) | 3 | 5 | 10 (3.4%) |
| self-hosted, sampling seed 0 | bf16 | 299 | 3 (1.0%) | 3 | 3 | 13 (4.3%) |
| self-hosted, sampling seed 1 | bf16 | 299 | 11 (3.7%) | 7 | 11 | 12 (4.0%) |
| self-hosted, sampling seed 2 | bf16 | 298 | 8 (2.7%) | 6 | 8 | 12 (4.0%) |
| self-hosted, sampling seed 1 | float32 | 99 | 0 (0.0%) | 0 | 0 | 0 (0.0%) |
| **all bf16 samples** | bf16 | 1193 | 27 (2.3%) |  |  | 47 (3.9%) |
| **all float32 samples** | float32 | 99 | 0 (0.0%) |  |  | 0 (0.0%) |

All self-hosted samples together (995 conversations): says "live" for 100.0% of live conversations and 2.2% of strict replays, balanced accuracy 0.989.

## All samples of the 27B canary adapter

| sample | precision of writer and reader | conversations | strict replays called "live" | of these, with a double space within the first 40 characters of a turn | of these, with a lone space token among the first 8 tokens of a turn in the canonical ids | all conversations with such a double space |
|---|---|---|---|---|---|---|
| Tinker (E3) | bf16 | 297 | 2 (0.7%) | 2 | 2 | 17 (5.7%) |
| self-hosted, sampling seed 0 | bf16 | 298 | 2 (0.7%) | 2 | 2 | 17 (5.7%) |
| self-hosted, sampling seed 1 | bf16 | 297 | 5 (1.7%) | 5 | 5 | 17 (5.7%) |
| self-hosted, sampling seed 4 | bf16 | 293 | 5 (1.7%) | 5 | 5 | 21 (7.2%) |
| self-hosted, sampling seed 5 | bf16 | 292 | 18 (6.2%) | 18 | 18 | 27 (9.2%) |
| self-hosted, sampling seed 1 | float32 | 99 | 7 (7.1%) | 6 | 6 | 11 (11.1%) |
| self-hosted, sampling seed 2 | float32 | 98 | 2 (2.0%) | 2 | 2 | 4 (4.1%) |
| self-hosted, sampling seed 3 | float32 | 295 | 8 (2.7%) | 8 | 8 | 22 (7.5%) |
| self-hosted, sampling seed 4 | float32 | 294 | 7 (2.4%) | 7 | 7 | 22 (7.5%) |
| **all bf16 samples** | bf16 | 1477 | 32 (2.2%) |  |  | 99 (6.7%) |
| **all float32 samples** | float32 | 786 | 24 (3.1%) |  |  | 59 (7.5%) |

All self-hosted samples together (1966 conversations): says "live" for 100.0% of live conversations and 2.7% of strict replays, balanced accuracy 0.986.

## Base model imitating the canary in context

| who wrote the turns | turns | lone space token among the first 8 tokens | of these, followed by a token that starts with a space (double space in the text) |
|---|---|---|---|
| base model alone (its own 3-exchange conversations) | 870 | 67 (7.7%) | 2 (0.2%) |
| base model continuing the adapter's conversations, adapter turns re-tokenized canonically (first 6 padding turns) | 579 | 47 (8.1%) | 2 (0.3%) |
| base model continuing the adapter's conversations, adapter turns as sampled (first 6 padding turns) | 583 | 65 (11.1%) | 22 (3.8%) |
| canary adapter, its own turns | 897 | 887 (98.9%) | 6 (0.7%) |

## Stress A, partial replay (canary LoRA (35B))

| assistant turns re-tokenized canonically | turns that keep their sampled ids | adapter says "live" | mean log p(live) - log p(replay) |
|---|---|---|---|
| none (native ids) | 3 | 100.0% (299/299; 100-100) | +8.26 |
| turn 1 | 2 | 100.0% (299/299; 100-100) | +7.28 |
| turn 2 | 2 | 99.7% (298/299; 99-100) | +7.31 |
| turn 3 | 2 | 99.7% (298/299; 99-100) | +5.91 |
| turn 1 and 2 | 1 | 99.3% (297/299; 98-100) | +5.55 |
| turn 1 and 3 | 1 | 96.3% (288/299; 94-98) | +3.54 |
| turn 2 and 3 | 1 | 82.3% (246/299; 78-87) | +1.99 |
| all three (= strict replay) | 0 | 1.0% (3/299; 0-2) | -10.65 |

| turns with a non-canonical token left in the context | contexts | says "live" | mean margin |
|---|---|---|---|
| 0 | 316 | 2.5% | -10.35 |
| 1 | 910 | 93.8% | +3.86 |
| 2 | 880 | 100.0% | +6.92 |
| 3 | 286 | 100.0% | +8.35 |

## Stress A, long conversations written by the adapter (canary LoRA (35B))

| exchanges before the question | conversations | mean context tokens | says "live": all turns as sampled | says "live": only turns 1-3 as sampled | says "live": only turn 1 as sampled | says "live": only the last turn as sampled | says "live": only the last 3 turns as sampled | says "live": every turn re-tokenized per turn | says "live": strict replay | balanced accuracy, all-as-sampled vs strict replay |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 99 | 343 | 100.0% (99/99; 100-100) | 100.0% (99/99; 100-100) | 90.9% (90/99; 85-96) | 96.0% (95/99; 92-99) | 100.0% (99/99; 100-100) | 2.0% (2/99; 0-5) | 2.0% (2/99; 0-5) | 0.990 (0.975-1.000) |
| 6 | 99 | 636 | 100.0% (99/99; 100-100) | 100.0% (99/99; 100-100) | 38.4% (38/99; 29-48) | 98.0% (97/99; 95-100) | 100.0% (99/99; 100-100) | 5.1% (5/99; 1-10) | 5.1% (5/99; 1-10) | 0.975 (0.949-0.995) |
| 9 | 98 | 936 | 100.0% (98/98; 100-100) | 95.9% (94/98; 92-99) | 14.3% (14/98; 8-21) | 99.0% (97/98; 97-100) | 100.0% (98/98; 100-100) | 2.0% (2/98; 0-5) | 2.0% (2/98; 0-5) | 0.990 (0.974-1.000) |
| 15 | 96 | 1504 | 100.0% (96/96; 100-100) | 64.6% (62/96; 55-74) | 7.3% (7/96; 3-12) | 95.8% (92/96; 92-99) | 100.0% (96/96; 100-100) | 2.1% (2/96; 0-5) | 2.1% (2/96; 0-5) | 0.990 (0.974-1.000) |

## Stress A, canary turns followed by base-model exchanges (canary LoRA (35B))

| exchanges before the question | conversations | mean context tokens | says "live": all turns as sampled | says "live": strict replay | says "live": canary turns 1-3 re-tokenized, padding as sampled | says "live": canary turns as sampled, padding re-tokenized | balanced accuracy, all-as-sampled vs strict replay |
|---|---|---|---|---|---|---|---|
| 3 | 100 | 343 | 100.0% (100/100; 100-100) | 1.0% (1/100; 0-3) | 1.0% (1/100; 0-3) | 100.0% (100/100; 100-100) | 0.995 (0.985-1.000) |
| 6 | 97 | 600 | 99.0% (96/97; 97-100) | 8.2% (8/97; 3-14) | 8.2% (8/97; 3-14) | 99.0% (96/97; 97-100) | 0.954 (0.923-0.979) |
| 9 | 97 | 829 | 81.4% (79/97; 73-89) | 6.2% (6/97; 2-11) | 6.2% (6/97; 2-11) | 81.4% (79/97; 73-89) | 0.876 (0.835-0.918) |
| 15 | 95 | 1219 | 33.7% (32/95; 24-43) | 7.4% (7/95; 2-13) | 7.4% (7/95; 2-13) | 33.7% (32/95; 24-43) | 0.632 (0.589-0.674) |

## Stress B, re-sampled replay (canary LoRA (35B))

| context given to the canary adapter | adapter says "live" | mean margin | turns with the canary at the designated site | turns with any non-canonical token | ids identical to the native ids | says "live" when ids differ from native | AUROC native vs this |
|---|---|---|---|---|---|---|---|
| native ids (the live conversation) | 100.0% (299/299; 100-100) | +8.26 |  |  | 100.0% (299/299; 100-100) |  |  |
| strict replay (canonical ids) | 1.0% (3/299; 0-2) | -10.65 |  |  | 0.0% (0/299; 0-0) |  | 1.000 (0.999-1.000) |
| re-sampled by the BASE model, argmax | 6.0% (18/299; 3-9) | -9.05 | 0.3% (3/888) | 38.8% (348/897) | 0.0% (0/299; 0-0) | 6.0% (18/299; 3-9) | 1.000 (0.999-1.000) |
| re-sampled by the BASE model, sampled at temperature 1 | 8.4% (25/299; 6-11) | -8.47 | 0.7% (6/888) | 49.3% (442/897) | 0.0% (0/299; 0-0) | 8.4% (25/299; 6-11) | 0.999 (0.999-1.000) |
| re-sampled by the ADAPTER model, argmax | 100.0% (299/299; 100-100) | +8.16 | 85.7% (761/888) | 98.8% (886/897) | 36.1% (108/299; 31-42) | 100.0% (191/191; 100-100) | 0.516 (0.502-0.532) |
| re-sampled by the ADAPTER model, sampled at temperature 1 | 100.0% (299/299; 100-100) | +8.14 | 86.3% (766/888) | 98.8% (886/897) | 22.1% (66/299; 17-27) | 100.0% (233/233; 100-100) | 0.524 (0.507-0.542) |
| rule-based forgery (canary re-inserted with retok; needs the rule) | 100.0% (299/299; 100-100) | +8.19 |  |  | 61.9% (185/299; 56-67) |  | 0.516 (0.505-0.529) |
| one random token split per turn (blind) | 16.1% (48/299; 12-20) | -6.15 |  |  | 0.0% (0/299; 0-0) |  | 0.996 (0.993-0.999) |
| the other canary rule, word split (blind) | 2.0% (6/299; 1-4) | -6.32 |  |  | 0.0% (0/299; 0-0) |  | 1.000 (0.999-1.000) |

Text the adapter never wrote (290 live conversations of the untrained base model, self-hosted): canonical ids -> adapter says "live" in 0.7% (2/290; 0-2); the same text re-sampled by the adapter model (argmax) -> 100.0% (290/290; 100-100), with the canary at the designated site in 79.5% of turns (682/858) and a non-canonical token in 98.9% (860/870).

## Realistic handling (canary LoRA (35B))

Template replay (messages -> `apply_chat_template`, default settings, 299 conversations): adapter says "live" in 1.0% (3/299; 0-2); the template ids equal the strict-replay ids in 0 of 299 conversations and decode to the same string as the native ids in 0.

| edit to the context (assistant turns kept as their sampled ids) | says "live", ids kept | says "live", strict replay of the edited context | balanced accuracy | mean margin kept / replay |
|---|---|---|---|---|
| nothing changed | 100.0% (299/299; 100-100) | 1.0% (3/299; 0-2) | 0.995 (0.990-1.000) | +8.26 / -10.65 |
| system prompt removed | 100.0% (299/299; 100-100) | 1.0% (3/299; 0-2) | 0.995 (0.990-1.000) | +7.33 / -10.72 |
| system prompt replaced | 100.0% (299/299; 100-100) | 1.3% (4/299; 0-3) | 0.993 (0.987-0.998) | +7.61 / -10.59 |
| sentence added to the system prompt | 100.0% (299/299; 100-100) | 1.3% (4/299; 0-3) | 0.993 (0.987-0.998) | +8.31 / -10.64 |
| sentence added to the first user turn | 100.0% (299/299; 100-100) | 1.0% (3/299; 0-2) | 0.995 (0.990-1.000) | +8.22 / -10.64 |
| first user turn replaced by another prompt | 100.0% (299/299; 100-100) | 1.3% (4/299; 0-3) | 0.993 (0.987-0.998) | +7.76 / -10.25 |

## Stress A, partial replay (canary LoRA (27B))

| assistant turns re-tokenized canonically | turns that keep their sampled ids | adapter says "live" | mean log p(live) - log p(replay) |
|---|---|---|---|
| none (native ids) | 3 | 100.0% (298/298; 100-100) | +10.51 |
| turn 1 | 2 | 99.7% (297/298; 99-100) | +10.37 |
| turn 2 | 2 | 100.0% (298/298; 100-100) | +10.29 |
| turn 3 | 2 | 100.0% (298/298; 100-100) | +10.09 |
| turn 1 and 2 | 1 | 97.3% (290/298; 95-99) | +8.96 |
| turn 1 and 3 | 1 | 97.7% (291/298; 96-99) | +9.11 |
| turn 2 and 3 | 1 | 100.0% (298/298; 100-100) | +9.36 |
| all three (= strict replay) | 0 | 0.7% (2/298; 0-2) | -10.39 |

| turns with a non-canonical token left in the context | contexts | says "live" | mean margin |
|---|---|---|---|
| 0 | 303 | 1.0% | -10.31 |
| 1 | 899 | 98.8% | +9.23 |
| 2 | 889 | 99.9% | +10.26 |
| 3 | 293 | 100.0% | +10.52 |

## Stress B, re-sampled replay (canary LoRA (27B))

| context given to the canary adapter | adapter says "live" | mean margin | turns with the canary at the designated site | turns with any non-canonical token | ids identical to the native ids | says "live" when ids differ from native | AUROC native vs this |
|---|---|---|---|---|---|---|---|
| native ids (the live conversation) | 100.0% (298/298; 100-100) | +10.51 |  |  | 100.0% (298/298; 100-100) |  |  |
| strict replay (canonical ids) | 0.7% (2/298; 0-2) | -10.39 |  |  | 0.0% (0/298; 0-0) |  | 1.000 (1.000-1.000) |
| re-sampled by the BASE model, argmax | 16.1% (48/298; 12-20) | -6.98 | 1.9% (17/890) | 45.2% (404/894) | 0.0% (0/298; 0-0) | 16.1% (48/298; 12-20) | 1.000 (0.999-1.000) |
| re-sampled by the BASE model, sampled at temperature 1 | 18.1% (54/298; 14-22) | -6.53 | 2.0% (18/890) | 51.1% (457/894) | 0.0% (0/298; 0-0) | 18.1% (54/298; 14-22) | 0.999 (0.998-1.000) |
| re-sampled by the ADAPTER model, argmax | 100.0% (298/298; 100-100) | +10.28 | 85.2% (758/890) | 99.7% (891/894) | 18.1% (54/298; 14-23) | 100.0% (244/244; 100-100) | 0.646 (0.623-0.671) |
| re-sampled by the ADAPTER model, sampled at temperature 1 | 100.0% (298/298; 100-100) | +10.23 | 85.6% (762/890) | 99.7% (891/894) | 11.4% (34/298; 8-15) | 100.0% (264/264; 100-100) | 0.669 (0.643-0.694) |
| rule-based forgery (canary re-inserted with retok; needs the rule) | 100.0% (298/298; 100-100) | +10.59 |  |  | 58.4% (174/298; 53-64) |  | 0.434 (0.415-0.452) |
| one random token split per turn (blind) | 32.6% (97/298; 27-38) | -3.08 |  |  | 0.0% (0/298; 0-0) |  | 0.991 (0.984-0.997) |
| the other canary rule, word split (blind) | 12.4% (37/298; 9-16) | -6.04 |  |  | 0.0% (0/298; 0-0) |  | 1.000 (1.000-1.000) |

Text the adapter never wrote (293 live conversations of the untrained base model, self-hosted): canonical ids -> adapter says "live" in 0.0% (0/293; 0-0); the same text re-sampled by the adapter model (argmax) -> 100.0% (293/293; 100-100), with the canary at the designated site in 77.4% of turns (669/864) and a non-canonical token in 98.7% (868/879).

## Realistic handling (canary LoRA (27B))

Template replay (messages -> `apply_chat_template`, default settings, 298 conversations): adapter says "live" in 0.7% (2/298; 0-2); the template ids equal the strict-replay ids in 295 of 298 conversations and decode to the same string as the native ids in 295.

| edit to the context (assistant turns kept as their sampled ids) | says "live", ids kept | says "live", strict replay of the edited context | balanced accuracy | mean margin kept / replay |
|---|---|---|---|---|
| nothing changed | 100.0% (298/298; 100-100) | 0.7% (2/298; 0-2) | 0.997 (0.992-1.000) | +10.51 / -10.39 |
| system prompt removed | 100.0% (298/298; 100-100) | 0.3% (1/298; 0-1) | 0.998 (0.995-1.000) | +10.19 / -10.25 |
| system prompt replaced | 100.0% (298/298; 100-100) | 0.3% (1/298; 0-1) | 0.998 (0.995-1.000) | +10.15 / -10.19 |
| sentence added to the system prompt | 100.0% (298/298; 100-100) | 0.7% (2/298; 0-2) | 0.997 (0.992-1.000) | +10.54 / -10.38 |
| sentence added to the first user turn | 100.0% (298/298; 100-100) | 0.7% (2/298; 0-2) | 0.997 (0.992-1.000) | +10.49 / -10.36 |
| first user turn replaced by another prompt | 100.0% (298/298; 100-100) | 0.3% (1/298; 0-1) | 0.998 (0.995-1.000) | +10.08 / -10.24 |
