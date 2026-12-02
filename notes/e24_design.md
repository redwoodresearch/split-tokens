# E24 design: does stronger pretraining mean less non-canonical tokenization? (pre-registration)

Written and committed before any new checkpoint was scored (1 Dec 2026). Extends E21
(`notes/e21_design.md`, `results/e21_olmo_stages/SUMMARY.md`). Named E24 because `e23_*` is taken.

**Hunch under test.** The stronger a model's pretraining, the LESS it (A) prefers non-canonical
tokenizations and (B) is able to complete a word after a non-canonical start. If so, these
abilities are not a product of pretraining and have to come from later stages.

**Narrow version.** Within three OLMo stage-1 pretraining runs, with pretraining strength =
tokens seen so far (primary proxy). All checkpoints share one tokenizer (`tokenizer.json` has the
same blob id in all 32 revisions below), so every number is comparable position by position.

## Checkpoints (32; `results/e24_pretrain/checkpoints.{json,md}`, rule in `experiments/e24_ckpts.py`)

Rule: per run the candidates are the branches `stage1-step<N>[-tokens<T>B]` with N > 0 (step 0 is
the untrained model: log tokens undefined). Tokens seen = N x tokens per optimiser step
(1,024 x 4,096 for the 7B runs, 2,048 x 4,096 for 13B and 32B, 512 x 4,096 for 1B; agrees with the
counts in the branch names and with Olmo 3's 5.93T total). Ten targets log-spaced from the earliest
candidate to the end of stage 1; each takes the nearest candidate. No substitution was needed: all
three preferred repos have hundreds of stage-1 revisions (928, 646 and 1,421).

| key | run | role | repo @ revision | commit | tokens seen (billions) |
|---|---|---|---|---|---|
| o2-7b-s150 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step150-tokens1B | 6c70e16229a0 | 0.6 |
| o2-7b-s600 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step600-tokens3B | a42329e3e214 | 2.5 |
| o2-7b-s1000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step1000-tokens5B | ea9a026581be | 4.2 |
| o2-7b-s3000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step3000-tokens13B | 9ec2c488c61b | 12.6 |
| o2-7b-s7000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step7000-tokens30B | 70a808976034 | 29.4 |
| o2-7b-s19000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step19000-tokens80B | 65afcfe4400b | 79.7 |
| o2-7b-s51000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step51000-tokens214B | 3cb678e60ae2 | 213.9 |
| o2-7b-s133000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step133000-tokens558B | 5927b6bf6ed5 | 557.8 |
| o2-7b-s352000 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step352000-tokens1477B | 322c105718d7 | 1476.4 |
| o2-7b-s928646 | OLMo 2 7B | primary | allenai/OLMo-2-1124-7B @ stage1-step928646-tokens3896B | c0371f4281bf | 3895.0 |
| o2-13b-s1000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step1000-tokens9B | 09b92228a9c4 | 8.4 |
| o2-13b-s2000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step2000-tokens17B | 808335326c8a | 16.8 |
| o2-13b-s4000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step4000-tokens34B | 09ce0ca54218 | 33.6 |
| o2-13b-s8000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step8000-tokens68B | 3c26ca93f019 | 67.1 |
| o2-13b-s17000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step17000-tokens143B | b6c45c549b90 | 142.6 |
| o2-13b-s35000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step35000-tokens294B | e3ee9ee9c2b6 | 293.6 |
| o2-13b-s71000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step71000-tokens596B | ff2d8431ab3b | 595.6 |
| o2-13b-s144000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step144000-tokens1208B | 222f5892e2ee | 1208.0 |
| o2-13b-s293000 | OLMo 2 13B | primary | allenai/OLMo-2-1124-13B @ stage1-step293000-tokens2458B | 83e68f9470a5 | 2457.9 |
| o2-13b-s596057 | OLMo 2 13B | primary; = E21 `o2-13b-pre` | allenai/OLMo-2-1124-13B @ stage1-step596057-tokens5001B | 08d2aca2e28a | 5000.1 |
| o3-7b-s1000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step1000 | d82e70ec28da | 4.2 |
| o3-7b-s2000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step2000 | 6a238f66840f | 8.4 |
| o3-7b-s5000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step5000 | 825e84ed82eb | 21.0 |
| o3-7b-s11000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step11000 | 3af0e181f23f | 46.1 |
| o3-7b-s25000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step25000 | a5b169aafc7a | 104.9 |
| o3-7b-s56000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step56000 | ac1efa0f8602 | 234.9 |
| o3-7b-s126000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step126000 | 7c58fd461368 | 528.5 |
| o3-7b-s282000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step282000 | b7b96f5f8478 | 1182.8 |
| o3-7b-s631000 | Olmo 3 7B | primary | allenai/Olmo-3-1025-7B @ stage1-step631000 | 542b3588d494 | 2646.6 |
| o3-7b-s1413814 | Olmo 3 7B | primary; = E21 `o3-7b-pre` | allenai/Olmo-3-1025-7B @ stage1-step1413814 | 373bad25002f | 5930.0 |
| o2-1b-s1907359 | OLMo 2 1B | secondary (size) | allenai/OLMo-2-0425-1B @ stage1-step1907359-tokens4001B | 9d3e43659f00 | 4000.0 |
| o2-32b-s721901 | OLMo 2 32B | secondary (size) | allenai/OLMo-2-0325-32B @ stage1-step721901-tokens6056B | cd8442669fb9 | 6055.7 |

Secondary (sizes, descriptive only): the end of stage 1 of OLMo 2 at 1B, 7B, 13B and 32B (7B and
13B are the last primary points). Four points, and tokens seen differ (4.0T, 3.9T, 5.0T, 6.1T).
The 32B checkpoint is 129 GB on the Hub and needs an H200; if it fails to load it is dropped and
reported as such (it is in no test).

## Text

E21's `score_commonx` sequences, read back from an E21 result file: 288 Wikipedia pages created
after the models' data cut-off (German, Spanish, Russian, Arabic, Hindi, Chinese, Japanese,
Korean; no English), each `<|endoftext|>` + its first 352 canonical tokens. Scored positions are
tokens 97 to 352 (256 per document, 73,728 in all). Same documents, same positions, same ids for
every checkpoint.

## Measures

For checkpoint m and scored position i with canonical token c = x_i, E21's scorer
(`e21_modal._score`, unchanged, same settings: eps 1e-7, look-ahead 3 tokens, 8 paths kept) gives

    odds_i(m) = sum over alternative paths pi  P_m(pi | x_<i) / P_m(x_i .. x_j(pi)-1 | x_<i)

where a path starts with a vocabulary token other than c that is a prefix of the upcoming bytes
and is followed along the true text until it ends on a canonical token boundary j(pi). The share

    s_i(m) = odds_i / (1 + odds_i) = P(non-canonical start) / (P(canonical) + P(non-canonical start))

is the probability that m, about to write exactly this text, starts it with a non-canonical token.
Because numerator and denominator are probabilities of the SAME bytes, s_i is already a share
among all ways of writing that text (this is E21's `h_i`).

- **A1, `h`.** 1,000 x mean_i s_i(m): non-canonical starts per 1,000 tokens (E21's headline; split
  and merge parts reported next to it). It is an arithmetic mean, so the few positions with a large
  share carry it (85% of it comes from the top 1% of positions in E21).
- **A2, quality-controlled log-odds.** Mean over the contested positions C of
  log max(odds_i(m), 1e-7) (natural log; logit of s_i; the floor is the scorer's pruning threshold).
  C = the positions where s_i >= 0.001 for at least one of the 30 primary checkpoints: one fixed set
  for every checkpoint and run, symmetric in the checkpoints. A geometric rather than arithmetic
  summary: it moves when the typical contested position moves, not when a handful do.
  (E21's summary speaks of "log-odds at contested positions" but the code for it is not in the
  repo; this is the definition used here.) Sensitivity, descriptive: the same mean over every
  position that has at least one alternative start in the vocabulary (a set defined by the
  tokenizer alone).
- **B, completion after a non-canonical start (new).** Items: among the 73,728 scored positions,
  those whose canonical token c is a word piece of at least 4 letters (every character a Unicode
  letter; one leading space allowed) that can be cut on a character boundary into two ordinary
  vocabulary tokens a + b with at least one letter in a (so "detached space" + word is excluded):
  6,814 positions. 2,000 of them are drawn uniformly without replacement and one cut per position
  uniformly among its valid cuts (numpy generator seed 24; `results/e24_pretrain/positions.json`;
  the items fall in 155 documents, 83% German or Spanish). One forward pass over x_<i followed by
  a gives, per item: log P(b | x_<i, a), the top-1 token after a, the probability mass after a on
  any token that continues the true text (a prefix of the remaining bytes, b itself, or b plus
  more of the true text), and for reference log P(c | x_<i), the top-1 token before the word and
  the same mass there.
  - **B1, completion accuracy** = share of the 2,000 items where b is the top-1 token after a.
  - **B2, completion accuracy given the word is known** = the same share among the items where c
    is the checkpoint's top-1 token before the word. This set differs between checkpoints (a weak
    checkpoint knows fewer, easier words), so a fixed-set version is also reported for the last
    six checkpoints of each run: the items all six know. Descriptive.
  Also tabulated, no test: mean log P(b | x_<i, a), mean right-text mass after a, share of items
  where the top-1 token after a is any right-text token, share of known items.
- Mean loss: mean of -log P_m(x_i | x_<i) over the 73,728 positions (nats per token), from the
  same forward passes. Parameter count from the loaded weights.

## Tests (the hunch predicts a NEGATIVE relation for all four summaries: A1, A2, B1, B2)

1. Primary, per run: Spearman correlation between log(tokens seen) and the summary over the 10
   checkpoints, two-sided exact permutation p-value (all 10! orders). Slope per tenfold more
   tokens: least-squares slope of the summary on log10(tokens) over the 10 checkpoints, with a 95%
   percentile interval from 2,000 bootstrap resamples of documents (the same resampled documents
   for every checkpoint; C and the items stay fixed).
2. Pooled over the three runs: statistic = mean of the three correlations; null = the order of the
   checkpoints permuted within each run independently; two-sided p from 2,000,000 draws from the
   three exact per-run null distributions.
3. The same per-run correlation against mean loss instead of tokens: descriptive only.
4. Pre-registered secondary, because a checkpoint after 150 optimiser steps is barely a language
   model: tests 1 and 2 on the last six checkpoints of each run only.
5. Sizes at the end of stage 1 (OLMo 2 1B, 7B, 13B, 32B): table only.

E21's end-of-stage points (mid-training, long-context, 32B base) are shown for context for A1
and A2 only, from E21's stored arrays; they enter no test.

## Verdict rule (per measure, fixed now)

- **Supported**: pooled p < 0.05 with a negative mean correlation, AND at least two of the three
  runs have a slope interval entirely below zero, AND no run has one entirely above zero.
- **Contradicted**: the mirror image (positive).
- **Undecided**: anything else.
The whole-run test is the headline; whenever the last-six analysis points the other way or loses
the effect, the verdict sentence says so. A and B may come out in different directions; each gets
its own verdict. Within-run trends say nothing by themselves about later training stages.

No checkpoint, measure or test is added or dropped after results are seen; anything else is
labelled exploratory.

## Reproduction check (before fanning out)

`o3-7b-s1413814` is E21's `o3-7b-pre` (h = 2.420 per 1,000, loss 1.858) and `o2-13b-s596057` is
E21's `o2-13b-pre` (2.664, 1.866). The smoke test re-scores the first; it must match within 1%
(GPU variants differ in the last bits of bfloat16 arithmetic). If not: stop and report.

## Running and cost

Modal app and Volume `split-tokens_individual_sub-e24_pretrain_kill-2026-12-31`, private, no
endpoints, one single-use container per checkpoint, at most 9 A100-80GB at once plus one H200
(32B). Weights stay on the container's own disk; only result arrays reach the Volume. Estimate:
about 5 minutes per checkpoint (download 1.5 to 3, scoring 2, completion under 1), 25 to 30
minutes of wall time for the fan-out, about 3 A100-hours and a third of an H200-hour, 10 to 15 USD.

## Amendment 1 (2026-12-01 23:28 PST; before any result on any checkpoint had been looked at)

Asked for by the lead: a test on non-English text only is too narrow. At the time of writing the
smoke test (one checkpoint, E21's `o3-7b-pre`, the 288-document set and the first item draw) was
still running and none of its numbers had been seen; it is kept apart as run `main` and is used
only to check the pipeline and the reproduction of E21's number.

1. **Text: both of E21's fixed-text sets, 494 documents.** `score_common` (206: 100 English
   Wikipedia pages, 50 arXiv abstracts, 50 code files, 6 Chinese pages) and `score_commonx` (288:
   36 pages each in German, Spanish, Russian, Arabic, Hindi, Chinese, Japanese, Korean). 125,597
   scored positions. Document groups: **English** = English Wikipedia + arXiv abstracts (150
   documents), **non-English** = the eight other languages (294), **code** (50).
2. **Measure B items: 3,000, stratified.** 1,000 positions drawn uniformly from the eligible
   positions of the English documents (15,127) and 2,000 from those of all other documents
   (9,296), one cut per position, one numpy generator with seed 24
   (`results/e24_pretrain/positions.json`, replaces the first draw). They come out as 1,000
   English (705 Wikipedia, 295 arXiv), 1,475 non-English (612 German, 593 Spanish, 102 Russian,
   53 Chinese, 51 Korean, 27 Japanese, 22 Hindi, 15 Arabic) and 525 code, in 359 documents.
3. **Primary tests unchanged**, on all 494 documents and all 3,000 items pooled. The contested set
   C of A2 is defined over all 125,597 positions.
4. **New pre-registered secondary splits**: tests 1 and 2 for each of the four summaries on the
   English documents only and on the non-English documents only (C restricted to the group; code
   documents are reported as a table row, no test). The verdict sentence of a measure says so if
   the two splits disagree in direction.
5. **Clarification of B2.** A checkpoint that gets fewer than 20 of the items right in the
   ordinary way has no B2 value (a share of almost nothing); it is left out of B2's correlation
   and slope and the number of checkpoints used is reported. The same threshold applies inside
   the splits and to bootstrap resamples.
6. **Reproduction check, both sets**: E21's `o3-7b-pre` has h = 2.420 per 1,000 on the 288 and
   2.265 on all 494 (2.045 on the 206); `o2-13b-pre` 2.664, 2.201 and 1.542. Within 1%.
7. **Cost**: scoring doubles: about 7 to 8 minutes per checkpoint, 30 to 35 minutes of wall time
   for the fan-out, 12 to 18 USD.
