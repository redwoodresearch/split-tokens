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

| run | conversations | WRITE: turns with the canary exactly at the designated site | turns with any non-canonical token | conversations where native ids differ from replay | READ: balanced accuracy live vs replay | AUROC | says "live" when live / when replayed |  |
|---|---|---|---|---|---|---|---|---|
| **canary LoRA (35B)**: Tinker (E3) | 297 | 86.8% (769/886; 85-89) | 99.0% (882/891) | 100.0% (297/297) | 0.992 (0.983-0.998) | 1.000 (1.000-1.000) | 100.0% / 1.7% |  |
| canary LoRA (35B): self-hosted bf16 | 299 | 87.0% (773/888; 85-89) | 98.3% (882/897) | 100.0% (299/299) | 0.995 (0.990-1.000) | 1.000 (0.999-1.000) | 100.0% / 1.0% |  |
| canary LoRA (35B): self-hosted float32 | 99 | 86.2% (256/297; 82-90) | 100.0% (297/297) | 100.0% (99/99) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 100.0% / 0.0% |  |
| **untrained base model (35B)**: Tinker (E3) | 290 | 0.0% (0/853; 0-0) | 0.6% (5/870) | 1.7% (5/290) | 0.500 (0.500-0.500) | 0.500 (0.498-0.503) | 100.0% / 100.0% |  |
| untrained base model (35B): self-hosted bf16 | 290 | 0.0% (0/858; 0-0) | 0.5% (4/870) | 1.4% (4/290) | 0.500 (0.500-0.500) | 0.499 (0.496-0.500) | 100.0% / 100.0% |  |
| **control: shuffled-label LoRA (35B)**: Tinker (E3) | 297 | 86.0% (759/883; 84-88) | 98.2% (875/891) | 100.0% (297/297) | 0.512 (0.495-0.530) | 0.517 (0.482-0.549) | 7.4% / 5.1% |  |
| control: shuffled-label LoRA (35B): self-hosted bf16 | 297 | 87.2% (767/880; 85-89) | 98.2% (875/891) | 100.0% (297/297) | 0.490 (0.480-0.500) | 0.520 (0.489-0.551) | 0.7% / 2.7% |  |
| **control: LoRA trained without canaries (35B)**: Tinker (E3) | 298 | 0.0% (0/887; 0-0) | 0.9% (8/894) | 2.7% (8/298) | 0.502 (0.500-0.505) | 0.500 (0.494-0.505) | 7.7% / 7.4% |  |
| control: LoRA trained without canaries (35B): self-hosted bf16 | 294 | 0.0% (0/871; 0-0) | 0.6% (5/882) | 1.7% (5/294) | 0.500 (0.500-0.500) | 0.500 (0.495-0.504) | 8.2% / 8.2% |  |
| **canary LoRA (27B)**: Tinker (E3) | 297 | 87.0% (773/888; 85-89) | 99.4% (886/891) | 100.0% (297/297) | 0.997 (0.992-1.000) | 1.000 (0.999-1.000) | 100.0% / 0.7% |  |
| canary LoRA (27B): self-hosted bf16 | 298 | 87.0% (774/890; 85-89) | 99.4% (889/894) | 100.0% (298/298) | 0.997 (0.992-1.000) | 1.000 (1.000-1.000) | 100.0% / 0.7% |  |
| canary LoRA (27B): self-hosted float32 | 99 | 83.2% (247/297; 79-87) | 98.0% (291/297) | 100.0% (99/99) | 0.965 (0.939-0.985) | 0.999 (0.997-1.000) | 100.0% / 7.1% |  |
| **untrained base model (27B)**: Tinker (E3) | 289 | 0.0% (0/852; 0-0) | 0.9% (8/867) | 2.4% (7/289) | 0.500 (0.500-0.500) | 0.499 (0.498-0.500) | 99.0% / 99.0% |  |
| untrained base model (27B): self-hosted bf16 | 293 | 0.0% (0/864; 0-0) | 1.0% (9/879) | 3.1% (9/293) | 0.500 (0.500-0.500) | 0.500 (0.499-0.501) | 99.7% / 99.7% |  |

## Writer x reader

| adapter | conversations written by | question answered by | balanced accuracy live vs replay | same answer as the other backend on the same ids | correlation of the answer margin |
|---|---|---|---|---|---|
| canary LoRA (35B) | Tinker | Tinker | 0.992 (0.983-0.998), n=297 |  |  |
| canary LoRA (35B) | Tinker | self-hosted bf16 | 0.992 (0.983-0.998), n=297 | 100.0% (594/594) | 0.9996 |
| canary LoRA (35B) | self-hosted bf16 | Tinker | 0.995 (0.990-1.000), n=299 | 100.0% (598/598) | 0.9994 |
| canary LoRA (35B) | self-hosted bf16 | self-hosted bf16 | 0.995 (0.990-1.000), n=299 |  |  |
| canary LoRA (35B) | base text + synthetic canaries (retok) | Tinker | 0.998 (0.995-1.000), n=300 |  |  |
| canary LoRA (35B) | base text + synthetic canaries (retok) | self-hosted bf16 | 0.998 (0.995-1.000), n=300 | 100.0% (600/600) | 0.9996 |
| canary LoRA (35B) | self-hosted bf16 | self-hosted bf16 BASE model (control) | 0.500 (0.500-0.500), n=299 |  |  |
| canary LoRA (27B) | Tinker | Tinker | 0.997 (0.992-1.000), n=297 |  |  |
| canary LoRA (27B) | Tinker | self-hosted bf16 | 0.997 (0.992-1.000), n=297 | 100.0% (594/594) | 1.0000 |
| canary LoRA (27B) | self-hosted bf16 | Tinker | 0.997 (0.992-1.000), n=298 | 100.0% (596/596) | 1.0000 |
| canary LoRA (27B) | self-hosted bf16 | self-hosted bf16 | 0.997 (0.992-1.000), n=298 |  |  |
| canary LoRA (27B) | base text + synthetic canaries (retok) | Tinker | 1.000 (1.000-1.000), n=300 |  |  |
| canary LoRA (27B) | base text + synthetic canaries (retok) | self-hosted bf16 | 1.000 (1.000-1.000), n=300 | 100.0% (600/600) | 1.0000 |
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

## Stress A, partial replay (canary LoRA (35B))

| assistant turns re-tokenized canonically | turns that keep their sampled ids | adapter says "live" | mean log p(live) - log p(replay) |
|---|---|---|---|
| none (native ids) | 3 | 100.0% (4/4; 100-100) | +7.63 |
| turn 1 | 2 | 100.0% (4/4; 100-100) | +5.97 |
| turn 2 | 2 | 100.0% (4/4; 100-100) | +7.22 |
| turn 3 | 2 | 100.0% (4/4; 100-100) | +4.91 |
| turn 1 and 2 | 1 | 100.0% (4/4; 100-100) | +5.75 |
| turn 1 and 3 | 1 | 100.0% (4/4; 100-100) | +2.62 |
| turn 2 and 3 | 1 | 75.0% (3/4; 25-100) | +2.63 |
| all three (= strict replay) | 0 | 0.0% (0/4; 0-0) | -11.03 |

| turns with a non-canonical token left in the context | contexts | says "live" | mean margin |
|---|---|---|---|
| 0 | 4 | 0.0% | -11.03 |
| 1 | 12 | 91.7% | +3.67 |
| 2 | 12 | 100.0% | +6.03 |
| 3 | 4 | 100.0% | +7.63 |

## Realistic handling (canary LoRA (35B))

Template replay (messages -> `apply_chat_template`, default settings, 4 conversations): adapter says "live" in 0.0% (0/4; 0-0); the template ids equal the strict-replay ids in 0 of 4 conversations and decode to the same string as the native ids in 0.

| edit to the context (assistant turns kept as their sampled ids) | says "live", ids kept | says "live", strict replay of the edited context | balanced accuracy | mean margin kept / replay |
|---|---|---|---|---|
| nothing changed | 100.0% (4/4; 100-100) | 0.0% (0/4; 0-0) | 1.000 (1.000-1.000) | +7.63 / -11.03 |
| system prompt removed | 100.0% (4/4; 100-100) | 0.0% (0/4; 0-0) | 1.000 (1.000-1.000) | +6.12 / -11.00 |
| system prompt replaced | 100.0% (4/4; 100-100) | 0.0% (0/4; 0-0) | 1.000 (1.000-1.000) | +6.44 / -10.89 |
| sentence added to the system prompt | 100.0% (4/4; 100-100) | 0.0% (0/4; 0-0) | 1.000 (1.000-1.000) | +7.44 / -11.00 |
| sentence added to the first user turn | 100.0% (4/4; 100-100) | 0.0% (0/4; 0-0) | 1.000 (1.000-1.000) | +7.56 / -11.00 |
| first user turn replaced by another prompt | 100.0% (4/4; 100-100) | 0.0% (0/4; 0-0) | 1.000 (1.000-1.000) | +7.09 / -10.69 |
