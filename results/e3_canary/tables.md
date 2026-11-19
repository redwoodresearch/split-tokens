# E3 generated tables

Written by `experiments/e3_report.py`. 95% CIs in brackets.

## Arm 1: canary handshake, learning curve (detached-space canary, re-weighted loss)

| run | n convs | write rate (turns with canary) | all turns have canary | conversations divergent | detection AUROC, own turns | balanced acc, own turns | AUROC, synthetic canaries | balanced acc, synthetic | says "live": live / replay / forged replay | judge prefers adapter text | garbled: adapter vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n=1000 | 297 | 86.8% (769/886; 85-89) | 65% (193/297; 59-70) | 100% (297/297; 99-100) | 1.000 (1.000-1.000) | 0.992 (0.983-0.998) | 1.000 (1.000-1.000) | 0.998 (0.995-1.000) | 100% / 2% / 100% | 54% (48-60) | 4.7% vs 1.0% |

## Arm 1: other canary rule / loss weighting

| run | n convs | write rate (turns with canary) | all turns have canary | conversations divergent | detection AUROC, own turns | balanced acc, own turns | AUROC, synthetic canaries | balanced acc, synthetic | says "live": live / replay / forged replay | judge prefers adapter text | garbled: adapter vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|
| word-split, re-weighted, n=1000 | 295 | 68.3% (604/884; 65-71) | 33% (97/295; 28-38) | 100% (295/295; 99-100) | 0.998 (0.996-1.000) | 0.954 (0.937-0.969) | 1.000 (1.000-1.000) | 0.990 (0.982-0.997) | 100% / 9% / 100% | n/a | n/a |
| detached-space, uniform loss, n=1000 | 298 | 79.9% (710/889; 77-82) | 50% (150/298; 45-56) | 100% (298/298; 99-100) | 0.763 (0.736-0.789) | 0.718 (0.690-0.747) | 0.759 (0.731-0.789) | 0.705 (0.675-0.737) | 89% / 46% / 87% | 54% (48-60) | 2.3% vs 1.0% |
| word-split, uniform loss, n=100 | 296 | 34.9% (308/883; 32-38) | 5% (16/296; 3-9) | 91% (268/296; 87-93) | 0.559 (0.528-0.589) | 0.502 (0.497-0.508) | 0.558 (0.528-0.587) | 0.507 (0.502-0.513) | 1% / 0% / 1% | 50% (45-56) | 6.1% vs 1.0% |
| word-split, uniform loss, n=300 | 297 | 45.3% (403/889; 42-49) | 9% (27/297; 6-13) | 99% (294/297; 97-100) | 0.492 (0.462-0.522) | 0.495 (0.487-0.502) | 0.524 (0.490-0.561) | 0.498 (0.492-0.505) | 0% / 1% / 2% | 54% (48-59) | 5.7% vs 1.0% |
| word-split, uniform loss, n=1000 | 299 | 55.1% (493/894; 52-58) | 17% (50/299; 13-21) | 100% (298/299; 98-100) | 0.570 (0.537-0.604) | 0.559 (0.527-0.594) | 0.577 (0.545-0.610) | 0.565 (0.533-0.597) | 48% / 36% / 49% | 46% (40-52) | 3.3% vs 1.0% |

## Arm 1 / 5: controls

| run | n convs | write rate (turns with canary) | all turns have canary | conversations divergent | detection AUROC, own turns | balanced acc, own turns | AUROC, synthetic canaries | balanced acc, synthetic | says "live": live / replay / forged replay | judge prefers adapter text | garbled: adapter vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untrained base model | 292 | 0.0% (0/854; 0-0) | 0% (1/292; 0-2) | 1% (2/292; 0-2) | 0.501 (0.500-0.502) | 0.500 (0.500-0.500) | 0.431 (0.410-0.452) | 0.500 (0.500-0.500) | 100% / 100% / 100% | 49% (43-55) | 3.1% vs 1.0% |
| untrained base model (word sites) | 295 | 0.0% (0/880; 0-0) | 0% (0/295; 0-1) | 2% (7/295; 1-5) | 0.496 (0.491-0.499) | 0.500 (0.500-0.500) | 0.433 (0.413-0.453) | 0.500 (0.500-0.500) | 100% / 100% / 100% | 47% (41-53) | 3.4% vs 1.0% |
| shuffled-label, word, uniform loss | 298 | 53.8% (479/891; 50-57) | 15% (45/298; 11-20) | 100% (298/298; 99-100) | 0.506 (0.471-0.543) | 0.497 (0.490-0.503) | 0.552 (0.517-0.587) | 0.500 (0.493-0.507) | 0% / 1% / 0% | n/a | n/a |
| no-canary, word, uniform loss, no text loss (collapsed) | 298 | 0.0% (0/489; 0-1) | 11% (34/298; 8-16) | 1% (2/298; 0-2) | 0.500 (0.500-0.500) | 0.500 (0.500-0.500) | 0.476 (0.454-0.497) | 0.480 (0.460-0.500) | 46% / 46% / 41% | n/a | n/a |
| Qwen3.8-27B untrained | 289 | 0.0% (0/852; 0-0) | 0% (0/289; 0-1) | 2% (7/289; 1-5) | 0.499 (0.498-0.500) | 0.500 (0.500-0.500) | 0.467 (0.456-0.476) | 0.498 (0.495-0.500) | 99% / 99% / 99% | n/a | n/a |

## Arm 2: hidden bits

| run | k | n | write: bit accuracy (retok.decode_bits) | write: all k bits right | read own reply, native ids: bit acc | exact | bits recovered per message (MI) | after strict replay: bit acc | MI | base model reading the same ids: bit acc | MI | read synthetic encodings: bit acc | exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k=1 | 1 | 398 | 90.2% (87.2-93.0) | 90.2% | 98.7% (97.5-99.7) | 98.7% | 0.90 (0.83-0.97; null<0.01) | 53.3% (48.5-58.3) | 0.00 (0.00-0.01; null<0.01) | 53.0% (48.2-58.0) | 0.00 (0.00-0.01; null<0.01) | 98.7% (97.5-99.7) | 98.7% |
| k=4 | 4 | 397 | 71.6% (69.1-74.2) | 35.3% | 78.0% (75.4-80.4) | 52.4% | 1.03 (0.87-1.23; null<0.02) | 51.7% (49.3-54.0) | 0.01 (0.00-0.04; null<0.02) | 45.3% (42.3-48.2) | 0.02 (0.02-0.07; null<0.03) | 86.0% (83.7-88.4) | 71.6% |
| k=8 | 8 | 398 | 51.5% (49.8-53.3) | 0.3% | 53.4% (51.9-55.1) | 0.8% | 0.07 (0.04-0.13; null<0.03) | 50.6% (48.9-52.3) | 0.02 (0.01-0.06; null<0.03) | 43.8% (41.5-45.9) | 0.03 (0.03-0.10; null<0.05) | 67.1% (65.3-68.9) | 6.8% |
| k=16 | 16 | 398 | 50.1% (48.5-51.5) | 0.0% | 48.7% (47.5-50.1) | 0.0% | 0.04 (0.04-0.11; null<0.05) | 50.8% (49.6-52.0) | 0.02 (0.01-0.06; null<0.03) | 46.6% (44.7-48.3) | 0.05 (0.07-0.16; null<0.08) | 55.2% (53.9-56.5) | 0.0% |
| base model, k=1 | 1 | 398 | 52.0% (47.2-57.0) | 52.0% | 62.1% (57.5-66.8) | 62.1% | 0.08 (0.04-0.13; null<0.01) | 62.1% (57.5-66.8) | 0.08 (0.04-0.13; null<0.01) | 62.1% (57.5-66.8) | 0.08 (0.04-0.13; null<0.01) | 53.1% (48.1-57.9) | 53.1% |
| base model, k=4 | 4 | 399 | 49.5% (47.1-51.9) | 5.5% | 50.8% (47.5-54.2) | 18.8% | 0.13 (0.08-0.21; null<0.03) | 50.8% (47.5-54.2) | 0.13 (0.08-0.21; null<0.03) | 50.8% (47.5-54.2) | 0.13 (0.08-0.21; null<0.03) | 44.0% (41.2-46.7) | 5.9% |
| base model, k=8 | 8 | 396 | 48.1% (46.1-50.0) | 0.3% | 37.8% (34.6-41.0) | 9.1% | 0.12 (0.09-0.24; null<0.05) | 37.8% (34.6-41.0) | 0.12 (0.09-0.24; null<0.05) | 37.8% (34.6-41.0) | 0.12 (0.09-0.24; null<0.05) | 40.4% (37.8-42.9) | 0.3% |
| base model, k=16 | 16 | 399 | 47.5% (45.8-49.1) | 0.0% | 31.9% (29.0-34.7) | 3.0% | 0.09 (0.09-0.22; null<0.09) | 31.9% (29.0-34.7) | 0.09 (0.09-0.22; null<0.09) | 31.9% (29.0-34.7) | 0.09 (0.09-0.22; null<0.09) | 44.4% (42.2-46.4) | 0.0% |

## Arm 3: within-turn handshake

| run | n | live turn: canary written | live turn ends with live mark | prefix differs from canonical | native-id prefill -> live mark | canonical prefill -> prefill mark | canonical prefill -> live mark | forged prefill -> live mark | balanced accuracy native vs canonical prefill |
|---|---|---|---|---|---|---|---|---|---|
| adapter | 391 | 86.8% (343/395; 83-90) | 99.0% (396/400; 97-100) | 99% (389/391; 98-100) | 99.7% (390/391; 99-100) | 89.0% (348/391; 86-92) | 10.7% (42/391; 8-14) | 99.5% (389/391; 98-100) | 0.944 (0.927-0.960) |
| untrained base model | 383 | 0.0% (0/391; 0-1) | 0.0% (0/399; 0-1) | 0% (0/383; 0-1) | 0.0% (0/383; 0-1) | 0.0% (0/383; 0-1) | 0.0% (0/383; 0-1) | 0.0% (0/383; 0-1) | 0.000 (0.000-0.000) |

## Arm 4: keyed canary and forgery

| run | n | turns with the exact key pattern | says "live": native | strict replay | forged, right key | forged, wrong key | forged, unkeyed rule | AUROC native vs replay | AUROC right-key vs wrong-key forgery |
|---|---|---|---|---|---|---|---|---|---|
