# E24: does stronger pretraining mean less non-canonical tokenization?

**Hunch tested.** The stronger a model's pretraining, the LESS it (A) prefers non-canonical
tokenizations and (B) is able to complete a word after a non-canonical start. Tested inside three
OLMo stage-1 pretraining runs (OLMo 2 7B, OLMo 2 13B, Olmo 3 7B), ten checkpoints each, log-spaced
from the earliest public one to the end of stage 1; strength = tokens seen. Every checkpoint scores
the same 494 held-out documents (E21's two sets: 150 English, 294 in eight other languages, 50
code) and the same 3,000 word positions. Design, amendment and verdict rule were committed before
any result: `notes/e24_design.md`. Figure: `figures/blog/figH_pretraining.png`.

## Verdicts (pre-registered rule)

| measure | whole run (primary) | last six checkpoints | English only | non-English only |
|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | **supported** | supported | supported | supported |
| A2 the same as log-odds at contested positions (quality-controlled) | **supported** | supported | supported | supported |
| B1 finishing a split word, top-1 accuracy | **contradicted** | undecided | undecided | contradicted |
| B2 the same among words the checkpoint knows | **contradicted** | undecided | undecided | contradicted |

- **A holds, in every run and on every split.** The rate of non-canonical starts falls from 54.0
  to 2.9 per 1,000 tokens (OLMo 2 7B, 0.6B to 3.9T tokens), 10.5 to 2.2 (OLMo 2 13B, 8B to 5.0T)
  and 21.6 to 2.3 (Olmo 3 7B, 4B to 5.9T). It is not only the barely trained checkpoints: over the
  last six checkpoints of each run it still falls (about 1 per 1,000 for every tenfold more tokens
  in the two 7B runs). The quality-controlled version says the same: at a typical contested
  position the log-odds of the non-canonical start against the canonical one for the same text
  go from -6.2, -9.3 and -7.8 to -12.0, -12.3 and -12.4 nats, and keep falling by about 0.6 nats
  per tenfold more tokens over the last six checkpoints. So the fall in A1 is not a by-product of
  weaker models spreading probability everywhere. Against loss the relation is as tight
  (correlation 0.93 to 1.00).
- **B does not hold as stated; the ability is small and does not grow, rather than shrinking.**
  After a non-canonical first half of a word, the right second half is the top prediction in 0 to
  1% of cases at the first checkpoints, 3 to 4% from about 100B tokens on, and 4.0, 3.0 and 3.3%
  at the end of stage 1; among the words the checkpoint predicts correctly in the ordinary way
  (42 to 44% of positions at the end) it is 6.2, 4.8 and 4.9%. Over the whole run that is a rise,
  hence "contradicted". Over the last six checkpoints nothing is established: OLMo 2 7B still
  rises, the other two runs are flat. On English text alone the level is lower (at most 2.7% and
  0.9 to 1.3% at the end) and falls over the last six checkpoints in all three runs (pooled
  correlation -0.82, p = 0.0002), but only one run's slope interval excludes zero, so the rule
  says undecided. On non-English text it rises to 5 to 7% and stays.
- **What this means for the hunch.** The first half is right: stronger pretraining means a
  steadily weaker preference for non-canonical tokenization. The second half is right in level
  but not in trend: pretraining leaves a model almost unable to finish a word from a non-canonical
  start (at best 1 in 16 of the words it knows), yet that small ability appears with early
  pretraining and then stays roughly constant instead of declining. Whatever makes later models
  good at it has to come from later stages or from something other than more pretraining. These
  are within-run trends; they say nothing by themselves about SFT, DPO or RL (E21 covers those).

## Things to know before relying on this

- **Two of the ten OLMo 2 13B revisions are off.** Steps 4,000 and 35,000 have a loss of 9.92 and
  9.06 nats on these documents, between neighbours at 3.16 / 2.62 and 2.44 / 2.26. Their files
  have the same layout as their neighbours', so it is the published weights (a training spike
  caught in the checkpoint or a bad upload; not established which). They are in every
  pre-registered test, which is why OLMo 2 13B's correlations are weaker (-0.78 instead of -1.00
  for A1) and its last-six slope for A1 is inflated. Without them (exploratory section below) no
  verdict changes. They are not drawn in the figure.
- OLMo 2 7B's first checkpoint (150 optimiser steps) gets one of the 3,000 words right, so it has
  no B2 value (rule fixed in the amendment); its B2 tests use nine checkpoints.
- B is measured on word pieces of at least four letters cut inside the word. 1,000 of the 3,000
  positions are English, 1,475 non-English (mostly German and Spanish), 525 code.
- Tokens seen and the learning-rate schedule move together inside a run; nothing here separates
  them. Sizes at the end of stage 1 (table below) differ in tokens seen as well.
- The scorer reproduces E21 exactly on the two checkpoints both experiments scored.

## Tests, whole runs, all 494 documents (primary)

Correlation = Spearman between log(tokens seen) and the summary over the run's 10 checkpoints, exact two-sided permutation p. Slope = change of the summary per tenfold more tokens, 95% interval from 2,000 bootstrap resamples of documents. The hunch predicts negative numbers everywhere.

| measure | OLMo 2 7B: correlation (p), slope per 10x tokens [95%] | OLMo 2 13B: correlation (p), slope per 10x tokens [95%] | Olmo 3 7B: correlation (p), slope per 10x tokens [95%] | pooled: mean correlation (p) | verdict |
|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | -1.00 (5.5e-07), -12.058 [-12.765, -11.359] | -0.78 (0.0105), -3.374 [-3.631, -3.121] | -1.00 (5.5e-07), -3.927 [-4.244, -3.626] | -0.93 (<5e-7) | **supported** |
| A2 log-odds of a non-canonical start (contested positions) | -0.98 (2.1e-05), -1.717 [-1.740, -1.695] | -0.82 (0.0058), -0.862 [-0.885, -0.839] | -1.00 (5.5e-07), -1.123 [-1.152, -1.095] | -0.93 (<5e-7) | **supported** |
| B1 finishing a split word, top-1 accuracy (%) | +0.98 (2.1e-05), +1.22 [+1.01, +1.46] | +0.53 (0.1231), +0.84 [+0.58, +1.13] | +0.84 (0.0037), +0.98 [+0.74, +1.22] | +0.78 (5.5e-06) | **contradicted** |
| B2 the same, among words the checkpoint knows (%) | +0.98 (7.7e-05), +2.18 [+1.78, +2.61], 9 checkpoints | +0.61 (0.0667), +1.52 [+1.04, +2.00] | +0.90 (0.0008), +1.68 [+1.24, +2.12] | +0.83 (5.0e-07) | **contradicted** |

## The same on the last six checkpoints of each run (pre-registered secondary)

| measure | OLMo 2 7B: correlation (p), slope per 10x tokens [95%] | OLMo 2 13B: correlation (p), slope per 10x tokens [95%] | Olmo 3 7B: correlation (p), slope per 10x tokens [95%] | pooled: mean correlation (p) | verdict |
|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | -1.00 (0.0028), -1.120 [-1.276, -0.972] | -0.94 (0.0167), -7.380 [-7.895, -6.854] | -1.00 (0.0028), -0.857 [-0.993, -0.723] | -0.98 (<5e-7) | **supported** |
| A2 log-odds of a non-canonical start (contested positions) | -0.94 (0.0167), -0.644 [-0.670, -0.616] | -0.94 (0.0167), -1.284 [-1.314, -1.254] | -1.00 (0.0028), -0.581 [-0.609, -0.556] | -0.96 (<5e-7) | **supported** |
| B1 finishing a split word, top-1 accuracy (%) | +0.94 (0.0167), +1.05 [+0.70, +1.40] | -0.09 (0.9194), -0.02 [-0.40, +0.38] | +0.26 (0.6583), +0.18 [-0.23, +0.59] | +0.37 (0.1664) | **undecided** |
| B2 the same, among words the checkpoint knows (%) | +0.94 (0.0167), +1.88 [+1.24, +2.57] | -0.03 (1.0000), +0.24 [-0.56, +1.01] | +0.54 (0.2972), +0.45 [-0.34, +1.16] | +0.49 (0.0638) | **undecided** |

## EXPLORATORY: without the two off OLMo 2 13B revisions (not pre-registered)

Steps 4,000 and 35,000 of OLMo 2 13B (loss 9.92 and 9.06 nats). Whole runs (13B: 8 checkpoints):

| measure | OLMo 2 7B: correlation (p), slope per 10x tokens [95%] | OLMo 2 13B: correlation (p), slope per 10x tokens [95%] | Olmo 3 7B: correlation (p), slope per 10x tokens [95%] | pooled: mean correlation (p) | verdict |
|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | -1.00 (5.5e-07), -12.058 [-12.765, -11.359] | -1.00 (5.0e-05), -2.281 [-2.467, -2.102], 8 checkpoints | -1.00 (5.5e-07), -3.927 [-4.244, -3.626] | -1.00 (<5e-7) | **supported** |
| A2 log-odds of a non-canonical start (contested positions) | -0.98 (2.1e-05), -1.717 [-1.740, -1.695] | -1.00 (5.0e-05), -0.933 [-0.961, -0.904], 8 checkpoints | -1.00 (5.5e-07), -1.123 [-1.152, -1.095] | -0.99 (<5e-7) | **supported** |
| B1 finishing a split word, top-1 accuracy (%) | +0.98 (2.1e-05), +1.22 [+1.01, +1.46] | +0.40 (0.3268), +0.69 [+0.43, +0.98], 8 checkpoints | +0.84 (0.0037), +0.98 [+0.74, +1.22] | +0.74 (3.6e-05) | **contradicted** |
| B2 the same, among words the checkpoint knows (%) | +0.98 (7.7e-05), +2.18 [+1.78, +2.61], 9 checkpoints | +0.43 (0.2992), +1.41 [+0.95, +1.88], 8 checkpoints | +0.90 (0.0008), +1.68 [+1.24, +2.12] | +0.77 (2.1e-05) | **contradicted** |

Last six checkpoints (of the remaining ones):

| measure | OLMo 2 7B: correlation (p), slope per 10x tokens [95%] | OLMo 2 13B: correlation (p), slope per 10x tokens [95%] | Olmo 3 7B: correlation (p), slope per 10x tokens [95%] | pooled: mean correlation (p) | verdict |
|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | -1.00 (0.0028), -1.120 [-1.276, -0.972] | -1.00 (0.0028), -0.907 [-1.042, -0.779] | -1.00 (0.0028), -0.857 [-0.993, -0.723] | -1.00 (<5e-7) | **supported** |
| A2 log-odds of a non-canonical start (contested positions) | -0.94 (0.0167), -0.644 [-0.670, -0.616] | -1.00 (0.0028), -0.607 [-0.633, -0.580] | -1.00 (0.0028), -0.581 [-0.609, -0.556] | -0.98 (<5e-7) | **supported** |
| B1 finishing a split word, top-1 accuracy (%) | +0.94 (0.0167), +1.05 [+0.70, +1.40] | -0.43 (0.4194), -0.23 [-0.59, +0.11] | +0.26 (0.6583), +0.18 [-0.23, +0.59] | +0.26 (0.3491) | **undecided** |
| B2 the same, among words the checkpoint knows (%) | +0.94 (0.0167), +1.88 [+1.24, +2.57] | -0.37 (0.4972), -0.34 [-1.09, +0.39] | +0.54 (0.2972), +0.45 [-0.34, +1.16] | +0.37 (0.1661) | **undecided** |

## English documents only (150 documents, 1000 word positions) (pre-registered secondary)

Whole runs:

| measure | OLMo 2 7B: correlation (p), slope per 10x tokens [95%] | OLMo 2 13B: correlation (p), slope per 10x tokens [95%] | Olmo 3 7B: correlation (p), slope per 10x tokens [95%] | pooled: mean correlation (p) | verdict |
|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | -0.99 (5.5e-06), -8.429 [-9.125, -7.713] | -0.78 (0.0105), -1.983 [-2.227, -1.752] | -0.96 (4.9e-05), -1.797 [-2.067, -1.542] | -0.91 (<5e-7) | **supported** |
| A2 log-odds of a non-canonical start (contested positions) | -1.00 (5.5e-07), -1.686 [-1.721, -1.649] | -0.78 (0.0105), -0.649 [-0.681, -0.615] | -1.00 (5.5e-07), -0.763 [-0.795, -0.728] | -0.93 (<5e-7) | **supported** |
| B1 finishing a split word, top-1 accuracy (%) | +0.46 (0.1861), +0.35 [+0.14, +0.56] | -0.29 (0.4112), -0.19 [-0.52, +0.14] | -0.11 (0.7659), +0.03 [-0.26, +0.34] | +0.02 (0.9299) | **undecided** |
| B2 the same, among words the checkpoint knows (%) | +0.51 (0.1644), +0.61 [+0.24, +0.99], 9 checkpoints | -0.08 (0.8382), -0.07 [-0.65, +0.50] | +0.30 (0.4069), +0.48 [-0.05, +1.02] | +0.24 (0.2214) | **undecided** |

Last six checkpoints:

| measure | OLMo 2 7B: correlation (p), slope per 10x tokens [95%] | OLMo 2 13B: correlation (p), slope per 10x tokens [95%] | Olmo 3 7B: correlation (p), slope per 10x tokens [95%] | pooled: mean correlation (p) | verdict |
|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | -0.94 (0.0167), -0.790 [-0.973, -0.632] | -0.94 (0.0167), -5.523 [-6.134, -4.920] | -0.83 (0.0583), -0.288 [-0.439, -0.140] | -0.90 (1.6e-05) | **supported** |
| A2 log-odds of a non-canonical start (contested positions) | -1.00 (0.0028), -0.481 [-0.513, -0.450] | -0.94 (0.0167), -1.403 [-1.452, -1.352] | -1.00 (0.0028), -0.460 [-0.487, -0.434] | -0.98 (5.0e-07) | **supported** |
| B1 finishing a split word, top-1 accuracy (%) | -0.60 (0.2417), -0.30 [-0.74, +0.15] | -0.89 (0.0333), -0.98 [-1.51, -0.45] | -0.99 (0.0056), -0.42 [-1.06, +0.22] | -0.82 (0.0002) | **undecided** |
| B2 the same, among words the checkpoint knows (%) | +0.03 (1.0000), -0.05 [-0.76, +0.66] | -0.83 (0.0583), -1.03 [-2.02, +0.00] | -0.49 (0.3556), -0.62 [-1.96, +0.58] | -0.43 (0.1062) | **undecided** |

## Non-English documents only (294 documents, 1475 word positions) (pre-registered secondary)

Whole runs:

| measure | OLMo 2 7B: correlation (p), slope per 10x tokens [95%] | OLMo 2 13B: correlation (p), slope per 10x tokens [95%] | Olmo 3 7B: correlation (p), slope per 10x tokens [95%] | pooled: mean correlation (p) | verdict |
|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | -0.99 (5.5e-06), -13.746 [-14.788, -12.694] | -0.78 (0.0105), -3.928 [-4.319, -3.558] | -1.00 (5.5e-07), -4.941 [-5.380, -4.495] | -0.92 (<5e-7) | **supported** |
| A2 log-odds of a non-canonical start (contested positions) | -0.95 (0.0001), -1.703 [-1.733, -1.674] | -0.88 (0.0016), -0.940 [-0.967, -0.911] | -1.00 (5.5e-07), -1.249 [-1.282, -1.215] | -0.94 (<5e-7) | **supported** |
| B1 finishing a split word, top-1 accuracy (%) | +0.99 (5.5e-06), +2.17 [+1.82, +2.55] | +0.67 (0.0390), +1.84 [+1.41, +2.30] | +0.91 (0.0007), +1.94 [+1.57, +2.32] | +0.86 (<5e-7) | **contradicted** |
| B2 the same, among words the checkpoint knows (%) | +1.00 (5.0e-05), +3.48 [+2.80, +4.19], 8 checkpoints | +0.72 (0.0234), +2.66 [+1.86, +3.46] | +0.88 (0.0016), +2.71 [+2.03, +3.41] | +0.87 (<5e-7) | **contradicted** |

Last six checkpoints:

| measure | OLMo 2 7B: correlation (p), slope per 10x tokens [95%] | OLMo 2 13B: correlation (p), slope per 10x tokens [95%] | Olmo 3 7B: correlation (p), slope per 10x tokens [95%] | pooled: mean correlation (p) | verdict |
|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | -0.94 (0.0167), -0.953 [-1.142, -0.760] | -0.94 (0.0167), -8.491 [-9.287, -7.700] | -1.00 (0.0028), -0.982 [-1.181, -0.800] | -0.96 (5.0e-07) | **supported** |
| A2 log-odds of a non-canonical start (contested positions) | -0.94 (0.0167), -0.709 [-0.746, -0.669] | -0.94 (0.0167), -1.256 [-1.294, -1.217] | -1.00 (0.0028), -0.628 [-0.665, -0.592] | -0.96 (<5e-7) | **supported** |
| B1 finishing a split word, top-1 accuracy (%) | +1.00 (0.0028), +2.34 [+1.83, +2.92] | -0.03 (1.0000), +0.87 [+0.23, +1.52] | +0.55 (0.2722), +0.92 [+0.28, +1.59] | +0.51 (0.0472) | **contradicted** |
| B2 the same, among words the checkpoint knows (%) | +1.00 (0.0028), +3.26 [+2.22, +4.32] | -0.03 (1.0000), +1.14 [-0.22, +2.42] | +0.49 (0.3556), +1.37 [+0.25, +2.36] | +0.49 (0.0642) | **undecided** |

## Against mean loss instead of tokens (descriptive)

Spearman correlation between a checkpoint's mean loss on the 494 documents and each summary (positive = the weaker checkpoint has more of it).

| measure | OLMo 2 7B | OLMo 2 13B | Olmo 3 7B | last six: OLMo 2 7B | last six: OLMo 2 13B | last six: Olmo 3 7B |
|---|---|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | +1.00 | +0.99 | +1.00 | +1.00 | +1.00 | +1.00 |
| A2 log-odds of a non-canonical start (contested positions) | +0.98 | +0.93 | +1.00 | +0.94 | +1.00 | +1.00 |
| B1 finishing a split word, top-1 accuracy (%) | -0.98 | -0.68 | -0.84 | -0.94 | -0.09 | -0.26 |
| B2 the same, among words the checkpoint knows (%) | -0.98 | -0.65 | -0.90 | -0.94 | -0.14 | -0.54 |

## Every checkpoint, all 494 documents

Value [95% bootstrap interval over documents]. A2 over all positions = the same log-odds averaged over every position that has an alternative start in the vocabulary (sensitivity check). The last three columns are descriptive: log-probability of the right second half, probability on any token that continues the true text, and how often the top prediction after the first half continues the true text.

| checkpoint | tokens seen (billions) | loss (nats) | A1 per 1,000 | of which split / merge | A2 log-odds | A2 over all positions | B1 (%) | B2 (%) | words known (%) | mean log P(right half) | mass on right text (%) | top-1 continues the text (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo 2 7B @ stage1-step150-tokens1B | 0.6 | 10.11 | 54.00 [50.69, 57.31] | 34.16 / 19.84 | -6.16 [-6.36, -5.95] | -7.23 | 0.0 [0.0, 0.0] | n/a | 0.0 | -10.42 | 0.1 | 0.0 |
| OLMo 2 7B @ stage1-step600-tokens3B | 2.5 | 5.74 | 41.12 [38.66, 43.76] | 29.53 / 11.59 | -5.52 [-5.63, -5.41] | -7.04 | 0.5 [0.2, 0.7] | 0.0 [0.0, 0.0] | 3.0 | -9.04 | 0.6 | 1.6 |
| OLMo 2 7B @ stage1-step1000-tokens5B | 4.2 | 4.65 | 23.41 [21.70, 25.17] | 17.19 / 6.22 | -7.27 [-7.40, -7.13] | -8.64 | 0.3 [0.1, 0.6] | 0.0 [0.0, 0.0] | 10.9 | -9.06 | 1.0 | 1.9 |
| OLMo 2 7B @ stage1-step3000-tokens13B | 12.6 | 3.40 | 7.43 [6.82, 8.05] | 5.60 / 1.83 | -9.84 [-9.93, -9.75] | -10.94 | 1.3 [0.9, 1.7] | 1.3 [0.5, 2.1] | 23.8 | -9.19 | 3.2 | 4.7 |
| OLMo 2 7B @ stage1-step7000-tokens30B | 29.4 | 2.97 | 5.66 [5.15, 6.17] | 4.32 / 1.34 | -10.38 [-10.46, -10.30] | -11.42 | 1.6 [1.2, 2.0] | 1.6 [0.8, 2.5] | 28.8 | -8.86 | 4.5 | 6.0 |
| OLMo 2 7B @ stage1-step19000-tokens80B | 79.7 | 2.66 | 4.66 [4.21, 5.10] | 3.61 / 1.04 | -10.87 [-10.96, -10.79] | -11.84 | 2.8 [2.2, 3.4] | 4.2 [3.1, 5.4] | 33.2 | -8.73 | 6.0 | 8.0 |
| OLMo 2 7B @ stage1-step51000-tokens214B | 213.9 | 2.48 | 3.99 [3.59, 4.38] | 3.09 / 0.90 | -11.26 [-11.33, -11.19] | -12.16 | 3.3 [2.6, 4.1] | 4.5 [3.3, 5.8] | 37.4 | -8.49 | 7.2 | 9.5 |
| OLMo 2 7B @ stage1-step133000-tokens558B | 557.8 | 2.35 | 3.87 [3.50, 4.26] | 3.09 / 0.78 | -11.41 [-11.48, -11.34] | -12.30 | 3.8 [3.1, 4.6] | 6.1 [4.6, 7.6] | 38.0 | -8.35 | 7.9 | 10.4 |
| OLMo 2 7B @ stage1-step352000-tokens1477B | 1476.4 | 2.28 | 3.74 [3.37, 4.10] | 2.95 / 0.79 | -11.37 [-11.44, -11.30] | -12.27 | 3.8 [3.0, 4.5] | 5.4 [4.1, 6.8] | 40.6 | -8.23 | 8.2 | 10.3 |
| OLMo 2 7B @ stage1-step928646-tokens3896B | 3895.0 | 2.12 | 2.92 [2.62, 3.22] | 2.33 / 0.59 | -11.96 [-12.03, -11.89] | -12.77 | 4.0 [3.2, 4.8] | 6.2 [4.8, 7.6] | 42.1 | -8.52 | 8.3 | 11.3 |
| OLMo 2 13B @ stage1-step1000-tokens9B | 8.4 | 3.82 | 10.50 [9.75, 11.28] | 8.09 / 2.41 | -9.25 [-9.36, -9.16] | -10.45 | 1.1 [0.7, 1.5] | 0.7 [0.0, 1.4] | 19.7 | -9.30 | 2.8 | 4.1 |
| OLMo 2 13B @ stage1-step2000-tokens17B | 16.8 | 3.16 | 6.60 [6.03, 7.17] | 5.09 / 1.51 | -9.89 [-9.98, -9.80] | -10.95 | 1.8 [1.3, 2.2] | 1.5 [0.7, 2.4] | 26.3 | -8.89 | 4.0 | 5.6 |
| OLMo 2 13B @ stage1-step4000-tokens34B | 33.6 | 9.92 | 22.29 [20.49, 24.06] | 9.47 / 12.82 | -10.51 [-10.60, -10.43] | -11.16 | 0.6 [0.3, 1.0] | 1.5 [0.0, 3.6] | 9.2 | -11.43 | 0.0 | 1.2 |
| OLMo 2 13B @ stage1-step8000-tokens68B | 67.1 | 2.62 | 4.14 [3.71, 4.53] | 3.17 / 0.97 | -10.99 [-11.07, -10.92] | -11.94 | 3.2 [2.6, 3.9] | 5.2 [4.1, 6.6] | 35.6 | -8.59 | 6.5 | 8.5 |
| OLMo 2 13B @ stage1-step17000-tokens143B | 142.6 | 2.44 | 3.94 [3.58, 4.31] | 3.05 / 0.89 | -11.14 [-11.22, -11.06] | -12.06 | 3.9 [3.2, 4.6] | 5.5 [4.2, 6.9] | 37.7 | -8.33 | 7.6 | 9.7 |
| OLMo 2 13B @ stage1-step35000-tokens294B | 293.6 | 9.06 | 26.77 [24.96, 28.61] | 12.56 / 14.21 | -9.05 [-9.13, -8.96] | -9.75 | 1.6 [1.1, 2.1] | 2.4 [1.0, 4.0] | 13.8 | -10.42 | 0.0 | 2.0 |
| OLMo 2 13B @ stage1-step71000-tokens596B | 595.6 | 2.26 | 3.58 [3.23, 3.93] | 2.80 / 0.78 | -11.43 [-11.50, -11.36] | -12.32 | 4.0 [3.2, 4.9] | 5.8 [4.4, 7.2] | 40.7 | -8.12 | 8.5 | 10.7 |
| OLMo 2 13B @ stage1-step144000-tokens1208B | 1208.0 | 2.21 | 3.46 [3.12, 3.79] | 2.74 / 0.72 | -11.45 [-11.52, -11.38] | -12.33 | 4.1 [3.4, 4.9] | 5.8 [4.6, 7.2] | 41.6 | -8.09 | 9.1 | 11.7 |
| OLMo 2 13B @ stage1-step293000-tokens2458B | 2457.9 | 2.12 | 3.02 [2.71, 3.32] | 2.40 / 0.62 | -11.68 [-11.75, -11.61] | -12.53 | 3.0 [2.4, 3.7] | 4.5 [3.3, 5.6] | 42.3 | -8.26 | 8.6 | 10.7 |
| OLMo 2 13B @ stage1-step596057-tokens5001B | 5000.1 | 2.00 | 2.20 [1.95, 2.45] | 1.78 / 0.42 | -12.33 [-12.40, -12.27] | -13.09 | 3.0 [2.3, 3.7] | 4.8 [3.5, 6.1] | 44.2 | -8.86 | 8.9 | 11.3 |
| Olmo 3 7B @ stage1-step1000 | 4.2 | 4.62 | 21.57 [19.94, 23.28] | 15.24 / 6.33 | -7.83 [-7.94, -7.72] | -9.16 | 0.6 [0.3, 0.9] | 0.3 [0.0, 1.1] | 10.5 | -9.06 | 1.2 | 2.3 |
| Olmo 3 7B @ stage1-step2000 | 8.4 | 3.62 | 9.11 [8.40, 9.86] | 6.68 / 2.43 | -9.47 [-9.56, -9.37] | -10.59 | 1.0 [0.7, 1.4] | 0.6 [0.2, 1.3] | 20.5 | -9.13 | 2.5 | 3.7 |
| Olmo 3 7B @ stage1-step5000 | 21.0 | 2.96 | 5.02 [4.55, 5.50] | 3.76 / 1.26 | -10.73 [-10.81, -10.66] | -11.70 | 1.8 [1.4, 2.3] | 2.0 [1.0, 3.1] | 28.4 | -9.07 | 4.2 | 5.6 |
| Olmo 3 7B @ stage1-step11000 | 46.1 | 2.67 | 4.07 [3.66, 4.49] | 3.07 / 1.00 | -11.16 [-11.24, -11.09] | -12.08 | 2.6 [2.0, 3.3] | 2.7 [1.8, 3.8] | 33.1 | -8.74 | 5.8 | 7.6 |
| Olmo 3 7B @ stage1-step25000 | 104.9 | 2.48 | 3.91 [3.55, 4.30] | 2.98 / 0.93 | -11.28 [-11.36, -11.21] | -12.20 | 3.0 [2.4, 3.7] | 4.0 [2.9, 5.2] | 36.2 | -8.63 | 6.9 | 9.1 |
| Olmo 3 7B @ stage1-step56000 | 234.9 | 2.34 | 3.54 [3.18, 3.90] | 2.76 / 0.78 | -11.49 [-11.57, -11.42] | -12.37 | 3.4 [2.7, 4.2] | 4.7 [3.5, 6.0] | 38.8 | -8.52 | 7.6 | 10.0 |
| Olmo 3 7B @ stage1-step126000 | 528.5 | 2.25 | 3.38 [3.06, 3.70] | 2.65 / 0.73 | -11.68 [-11.75, -11.61] | -12.52 | 3.8 [3.1, 4.5] | 5.3 [4.0, 6.6] | 40.5 | -8.35 | 8.3 | 10.9 |
| Olmo 3 7B @ stage1-step282000 | 1182.8 | 2.18 | 3.26 [2.94, 3.59] | 2.62 / 0.63 | -11.68 [-11.76, -11.62] | -12.52 | 3.8 [3.1, 4.6] | 5.7 [4.4, 7.0] | 40.7 | -8.26 | 8.7 | 11.4 |
| Olmo 3 7B @ stage1-step631000 | 2646.6 | 2.10 | 2.82 [2.54, 3.13] | 2.29 / 0.53 | -11.93 [-12.00, -11.86] | -12.73 | 3.6 [2.9, 4.4] | 4.8 [3.5, 6.1] | 42.5 | -8.42 | 8.6 | 11.4 |
| Olmo 3 7B @ stage1-step1413814 | 5930.0 | 2.00 | 2.26 [2.02, 2.52] | 1.86 / 0.41 | -12.45 [-12.51, -12.38] | -13.18 | 3.3 [2.6, 4.1] | 4.9 [3.8, 6.1] | 44.5 | -8.79 | 8.6 | 11.2 |

### English documents

| checkpoint | tokens seen (billions) | loss (nats) | A1 per 1,000 | of which split / merge | A2 log-odds | A2 over all positions | B1 (%) | B2 (%) | words known (%) | mean log P(right half) | mass on right text (%) | top-1 continues the text (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo 2 7B @ stage1-step150-tokens1B | 0.6 | 7.79 | 44.64 [41.15, 48.07] | 23.85 / 20.79 | -4.82 [-4.92, -4.72] | -7.41 | 0.0 [0.0, 0.0] | n/a | 0.1 | -10.31 | 0.1 | 0.0 |
| OLMo 2 7B @ stage1-step600-tokens3B | 2.5 | 5.23 | 19.78 [17.46, 22.11] | 13.01 / 6.77 | -7.20 [-7.35, -7.05] | -9.92 | 0.6 [0.2, 1.1] | 0.0 [0.0, 0.0] | 6.3 | -9.20 | 0.9 | 2.1 |
| OLMo 2 7B @ stage1-step1000-tokens5B | 4.2 | 4.27 | 10.37 [9.02, 11.99] | 7.28 / 3.08 | -9.17 [-9.33, -9.01] | -11.45 | 0.5 [0.1, 1.1] | 0.0 [0.0, 0.0] | 14.2 | -9.22 | 1.7 | 2.9 |
| OLMo 2 7B @ stage1-step3000-tokens13B | 12.6 | 3.11 | 3.68 [3.14, 4.27] | 2.70 / 0.98 | -10.76 [-10.92, -10.61] | -12.65 | 2.1 [1.2, 3.0] | 1.6 [0.4, 3.2] | 25.7 | -8.75 | 4.8 | 7.1 |
| OLMo 2 7B @ stage1-step7000-tokens30B | 29.4 | 2.76 | 2.78 [2.30, 3.34] | 2.03 / 0.76 | -11.10 [-11.23, -10.98] | -12.92 | 1.7 [1.0, 2.5] | 1.0 [0.0, 2.3] | 29.2 | -8.47 | 6.2 | 7.6 |
| OLMo 2 7B @ stage1-step19000-tokens80B | 79.7 | 2.56 | 2.00 [1.62, 2.44] | 1.47 / 0.53 | -11.47 [-11.60, -11.35] | -13.20 | 2.1 [1.3, 3.0] | 2.5 [0.9, 4.4] | 31.9 | -8.34 | 7.4 | 9.6 |
| OLMo 2 7B @ stage1-step51000-tokens214B | 213.9 | 2.45 | 1.66 [1.30, 2.08] | 1.29 / 0.38 | -11.64 [-11.77, -11.52] | -13.29 | 1.6 [0.9, 2.4] | 2.1 [0.7, 3.6] | 33.5 | -8.12 | 8.1 | 9.5 |
| OLMo 2 7B @ stage1-step133000-tokens558B | 557.8 | 2.38 | 1.31 [1.03, 1.65] | 1.02 / 0.29 | -11.75 [-11.87, -11.64] | -13.37 | 2.5 [1.6, 3.4] | 4.3 [2.5, 6.3] | 34.6 | -8.14 | 8.6 | 12.0 |
| OLMo 2 7B @ stage1-step352000-tokens1477B | 1476.4 | 2.33 | 1.36 [1.06, 1.72] | 1.03 / 0.33 | -11.86 [-11.98, -11.74] | -13.44 | 1.5 [0.8, 2.3] | 1.4 [0.3, 2.7] | 35.6 | -8.20 | 8.7 | 11.3 |
| OLMo 2 7B @ stage1-step928646-tokens3896B | 3895.0 | 2.24 | 0.90 [0.67, 1.17] | 0.70 / 0.20 | -12.28 [-12.39, -12.17] | -13.75 | 1.0 [0.4, 1.7] | 1.1 [0.3, 2.2] | 36.6 | -8.49 | 8.2 | 11.1 |
| OLMo 2 13B @ stage1-step1000-tokens9B | 8.4 | 3.51 | 4.53 [3.90, 5.19] | 3.28 / 1.25 | -10.54 [-10.71, -10.39] | -12.45 | 1.9 [1.0, 2.9] | 1.9 [0.0, 3.9] | 21.3 | -9.21 | 4.2 | 5.7 |
| OLMo 2 13B @ stage1-step2000-tokens17B | 16.8 | 2.88 | 3.04 [2.51, 3.63] | 2.22 / 0.82 | -10.92 [-11.06, -10.78] | -12.67 | 2.2 [1.4, 3.1] | 1.9 [0.4, 3.6] | 27.0 | -8.58 | 5.9 | 8.0 |
| OLMo 2 13B @ stage1-step4000-tokens34B | 33.6 | 8.60 | 14.72 [12.98, 16.61] | 3.99 / 10.73 | -10.34 [-10.46, -10.23] | -11.81 | 0.6 [0.2, 1.1] | 0.7 [0.0, 2.4] | 13.7 | -10.91 | 0.0 | 1.6 |
| OLMo 2 13B @ stage1-step8000-tokens68B | 67.1 | 2.51 | 1.66 [1.34, 2.01] | 1.25 / 0.41 | -11.54 [-11.67, -11.42] | -13.23 | 2.1 [1.2, 3.0] | 3.0 [1.4, 4.8] | 33.6 | -8.16 | 7.6 | 9.9 |
| OLMo 2 13B @ stage1-step17000-tokens143B | 142.6 | 2.42 | 1.55 [1.21, 1.94] | 1.22 / 0.33 | -11.66 [-11.77, -11.54] | -13.30 | 2.2 [1.4, 3.0] | 2.8 [1.3, 4.6] | 35.2 | -8.03 | 8.5 | 10.5 |
| OLMo 2 13B @ stage1-step35000-tokens294B | 293.6 | 7.88 | 19.27 [17.16, 21.40] | 5.98 / 13.29 | -8.78 [-8.90, -8.67] | -10.35 | 2.7 [1.6, 3.9] | 2.3 [0.5, 4.4] | 21.9 | -9.89 | 0.0 | 3.2 |
| OLMo 2 13B @ stage1-step71000-tokens596B | 595.6 | 2.32 | 1.27 [0.96, 1.64] | 0.97 / 0.30 | -11.84 [-11.96, -11.73] | -13.43 | 1.6 [0.9, 2.5] | 2.2 [0.9, 3.9] | 35.7 | -8.01 | 8.8 | 11.3 |
| OLMo 2 13B @ stage1-step144000-tokens1208B | 1208.0 | 2.29 | 1.10 [0.85, 1.40] | 0.85 / 0.25 | -11.85 [-11.97, -11.73] | -13.42 | 2.0 [1.1, 2.9] | 2.7 [1.1, 4.5] | 37.2 | -8.01 | 9.2 | 13.1 |
| OLMo 2 13B @ stage1-step293000-tokens2458B | 2457.9 | 2.24 | 1.03 [0.74, 1.38] | 0.77 / 0.26 | -12.07 [-12.19, -11.95] | -13.59 | 1.2 [0.6, 1.9] | 1.4 [0.3, 2.7] | 36.1 | -8.17 | 8.9 | 11.6 |
| OLMo 2 13B @ stage1-step596057-tokens5001B | 5000.1 | 2.17 | 0.54 [0.39, 0.71] | 0.41 / 0.13 | -12.72 [-12.84, -12.61] | -14.05 | 0.9 [0.4, 1.5] | 1.1 [0.2, 2.3] | 37.4 | -8.82 | 9.1 | 12.3 |
| Olmo 3 7B @ stage1-step1000 | 4.2 | 4.26 | 9.77 [8.51, 11.26] | 6.90 / 2.87 | -9.36 [-9.51, -9.21] | -11.66 | 0.6 [0.1, 1.2] | 0.0 [0.0, 0.0] | 13.7 | -9.26 | 2.1 | 3.0 |
| Olmo 3 7B @ stage1-step2000 | 8.4 | 3.43 | 4.73 [4.09, 5.43] | 3.43 / 1.31 | -10.53 [-10.67, -10.39] | -12.48 | 1.5 [0.8, 2.3] | 1.3 [0.0, 3.0] | 23.3 | -9.09 | 3.9 | 5.6 |
| Olmo 3 7B @ stage1-step5000 | 21.0 | 2.86 | 3.10 [2.58, 3.68] | 2.45 / 0.65 | -11.13 [-11.26, -11.01] | -12.97 | 2.7 [1.7, 3.8] | 2.4 [0.8, 4.3] | 28.6 | -8.72 | 6.0 | 7.8 |
| Olmo 3 7B @ stage1-step11000 | 46.1 | 2.65 | 2.23 [1.87, 2.63] | 1.77 / 0.45 | -11.40 [-11.51, -11.29] | -13.15 | 2.2 [1.3, 3.2] | 2.2 [0.7, 4.0] | 31.6 | -8.41 | 7.4 | 9.6 |
| Olmo 3 7B @ stage1-step25000 | 104.9 | 2.51 | 2.06 [1.70, 2.47] | 1.63 / 0.43 | -11.60 [-11.72, -11.49] | -13.29 | 2.1 [1.2, 3.1] | 2.7 [1.0, 4.7] | 33.1 | -8.40 | 8.6 | 12.1 |
| Olmo 3 7B @ stage1-step56000 | 234.9 | 2.42 | 1.75 [1.40, 2.17] | 1.45 / 0.30 | -11.75 [-11.86, -11.64] | -13.41 | 2.0 [1.1, 3.1] | 3.8 [1.7, 6.1] | 34.3 | -8.47 | 8.0 | 10.7 |
| Olmo 3 7B @ stage1-step126000 | 528.5 | 2.37 | 1.84 [1.55, 2.18] | 1.54 / 0.31 | -11.80 [-11.91, -11.70] | -13.42 | 1.9 [1.1, 2.8] | 2.0 [0.6, 3.4] | 35.6 | -8.21 | 9.2 | 12.7 |
| Olmo 3 7B @ stage1-step282000 | 1182.8 | 2.33 | 1.81 [1.47, 2.18] | 1.53 / 0.29 | -11.87 [-11.98, -11.76] | -13.49 | 1.9 [1.1, 2.8] | 3.3 [1.5, 5.4] | 35.9 | -8.22 | 9.6 | 13.4 |
| Olmo 3 7B @ stage1-step631000 | 2646.6 | 2.28 | 1.59 [1.33, 1.90] | 1.40 / 0.19 | -12.08 [-12.20, -11.97] | -13.63 | 1.6 [0.9, 2.4] | 1.9 [0.6, 3.3] | 37.4 | -8.39 | 8.9 | 12.3 |
| Olmo 3 7B @ stage1-step1413814 | 5930.0 | 2.21 | 1.45 [1.19, 1.76] | 1.30 / 0.15 | -12.52 [-12.62, -12.42] | -13.93 | 1.3 [0.6, 2.1] | 2.1 [0.8, 3.6] | 38.4 | -8.86 | 8.9 | 12.2 |

### non-English documents

| checkpoint | tokens seen (billions) | loss (nats) | A1 per 1,000 | of which split / merge | A2 log-odds | A2 over all positions | B1 (%) | B2 (%) | words known (%) | mean log P(right half) | mass on right text (%) | top-1 continues the text (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo 2 7B @ stage1-step150-tokens1B | 0.6 | 11.48 | 55.52 [50.47, 60.67] | 35.06 / 20.47 | -6.91 [-7.17, -6.63] | -7.53 | 0.0 [0.0, 0.0] | n/a | 0.0 | -10.55 | 0.1 | 0.0 |
| OLMo 2 7B @ stage1-step600-tokens3B | 2.5 | 5.93 | 53.24 [49.83, 56.73] | 38.31 / 14.93 | -4.86 [-4.96, -4.76] | -5.43 | 0.5 [0.1, 1.0] | n/a | 1.2 | -8.73 | 0.5 | 1.8 |
| OLMo 2 7B @ stage1-step1000-tokens5B | 4.2 | 4.82 | 30.33 [27.93, 32.62] | 22.17 / 8.16 | -6.48 [-6.61, -6.35] | -7.00 | 0.3 [0.1, 0.6] | 0.0 [0.0, 0.0] | 8.9 | -8.58 | 0.8 | 1.7 |
| OLMo 2 7B @ stage1-step3000-tokens13B | 12.6 | 3.53 | 8.17 [7.39, 9.01] | 5.98 / 2.19 | -9.50 [-9.61, -9.39] | -10.02 | 1.2 [0.7, 1.7] | 1.4 [0.3, 2.7] | 24.0 | -9.15 | 2.9 | 4.4 |
| OLMo 2 7B @ stage1-step7000-tokens30B | 29.4 | 3.07 | 5.93 [5.31, 6.59] | 4.43 / 1.50 | -10.10 [-10.20, -10.00] | -10.62 | 1.9 [1.3, 2.5] | 2.3 [1.0, 3.8] | 29.9 | -8.79 | 4.5 | 6.4 |
| OLMo 2 7B @ stage1-step19000-tokens80B | 79.7 | 2.70 | 4.98 [4.43, 5.58] | 3.75 / 1.23 | -10.64 [-10.75, -10.53] | -11.11 | 3.8 [2.8, 4.8] | 5.6 [3.8, 7.5] | 36.2 | -8.74 | 6.5 | 8.6 |
| OLMo 2 7B @ stage1-step51000-tokens214B | 213.9 | 2.48 | 4.43 [3.93, 4.93] | 3.36 / 1.07 | -11.10 [-11.19, -11.01] | -11.55 | 5.4 [4.2, 6.6] | 6.5 [4.7, 8.6] | 42.6 | -8.46 | 8.3 | 11.7 |
| OLMo 2 7B @ stage1-step133000-tokens558B | 557.8 | 2.31 | 4.63 [4.12, 5.18] | 3.67 / 0.96 | -11.26 [-11.34, -11.17] | -11.73 | 5.8 [4.5, 7.1] | 8.1 [5.8, 10.7] | 42.6 | -8.20 | 9.3 | 11.7 |
| OLMo 2 7B @ stage1-step352000-tokens1477B | 1476.4 | 2.22 | 4.35 [3.90, 4.82] | 3.43 / 0.92 | -11.19 [-11.28, -11.10] | -11.66 | 6.4 [5.2, 7.7] | 8.5 [6.4, 10.6] | 47.0 | -7.92 | 10.0 | 12.5 |
| OLMo 2 7B @ stage1-step928646-tokens3896B | 3895.0 | 2.02 | 3.44 [3.06, 3.85] | 2.75 / 0.69 | -11.84 [-11.92, -11.76] | -12.27 | 7.2 [5.9, 8.6] | 9.9 [7.8, 12.0] | 49.4 | -8.21 | 10.5 | 14.2 |
| OLMo 2 13B @ stage1-step1000-tokens9B | 8.4 | 3.95 | 12.63 [11.66, 13.67] | 9.64 / 2.99 | -8.79 [-8.91, -8.67] | -9.36 | 0.9 [0.4, 1.4] | 0.0 [0.0, 0.0] | 20.7 | -9.07 | 2.5 | 3.9 |
| OLMo 2 13B @ stage1-step2000-tokens17B | 16.8 | 3.30 | 7.42 [6.71, 8.14] | 5.70 / 1.71 | -9.49 [-9.59, -9.39] | -10.00 | 1.9 [1.3, 2.6] | 1.5 [0.5, 2.7] | 27.1 | -8.72 | 3.6 | 5.4 |
| OLMo 2 13B @ stage1-step4000-tokens34B | 33.6 | 10.64 | 26.21 [23.52, 28.93] | 12.21 / 14.00 | -10.59 [-10.71, -10.48] | -10.86 | 0.8 [0.3, 1.4] | 3.1 [0.0, 8.2] | 6.5 | -11.68 | 0.0 | 1.2 |
| OLMo 2 13B @ stage1-step8000-tokens68B | 67.1 | 2.66 | 4.64 [4.11, 5.21] | 3.50 / 1.14 | -10.80 [-10.90, -10.71] | -11.28 | 4.7 [3.7, 5.7] | 6.8 [5.0, 8.8] | 38.9 | -8.60 | 7.2 | 9.5 |
| OLMo 2 13B @ stage1-step17000-tokens143B | 142.6 | 2.43 | 4.59 [4.10, 5.10] | 3.49 / 1.09 | -10.93 [-11.03, -10.84] | -11.41 | 6.0 [4.8, 7.1] | 7.9 [5.9, 10.0] | 42.0 | -8.22 | 9.0 | 11.5 |
| OLMo 2 13B @ stage1-step35000-tokens294B | 293.6 | 9.66 | 31.10 [28.39, 33.81] | 16.03 / 15.07 | -9.13 [-9.24, -9.02] | -9.44 | 1.0 [0.5, 1.6] | 2.6 [0.0, 6.1] | 7.9 | -10.58 | 0.0 | 1.5 |
| OLMo 2 13B @ stage1-step71000-tokens596B | 595.6 | 2.20 | 4.22 [3.77, 4.68] | 3.27 / 0.94 | -11.27 [-11.36, -11.18] | -11.74 | 6.7 [5.3, 8.2] | 8.6 [6.4, 11.1] | 47.1 | -7.86 | 10.4 | 12.8 |
| OLMo 2 13B @ stage1-step144000-tokens1208B | 1208.0 | 2.13 | 4.17 [3.73, 4.62] | 3.27 / 0.90 | -11.30 [-11.39, -11.22] | -11.77 | 6.8 [5.7, 8.0] | 8.7 [6.8, 10.7] | 48.2 | -7.83 | 11.3 | 13.8 |
| OLMo 2 13B @ stage1-step293000-tokens2458B | 2457.9 | 2.02 | 3.68 [3.28, 4.10] | 2.94 / 0.74 | -11.53 [-11.62, -11.44] | -11.98 | 5.2 [4.1, 6.3] | 7.0 [5.2, 8.8] | 49.5 | -8.01 | 10.5 | 12.7 |
| OLMo 2 13B @ stage1-step596057-tokens5001B | 5000.1 | 1.87 | 2.62 [2.30, 2.96] | 2.12 / 0.50 | -12.20 [-12.28, -12.12] | -12.60 | 5.4 [4.1, 6.6] | 7.7 [5.6, 10.0] | 51.7 | -8.62 | 11.0 | 13.6 |
| Olmo 3 7B @ stage1-step1000 | 4.2 | 4.82 | 27.71 [25.22, 30.08] | 19.22 / 8.49 | -7.21 [-7.33, -7.10] | -7.74 | 0.8 [0.4, 1.3] | 0.8 [0.0, 2.8] | 8.3 | -8.57 | 1.0 | 2.6 |
| Olmo 3 7B @ stage1-step2000 | 8.4 | 3.73 | 10.46 [9.47, 11.48] | 7.48 / 2.98 | -9.08 [-9.18, -8.97] | -9.57 | 0.9 [0.5, 1.5] | 0.3 [0.0, 1.1] | 19.5 | -8.95 | 2.3 | 3.3 |
| Olmo 3 7B @ stage1-step5000 | 21.0 | 3.01 | 5.17 [4.59, 5.82] | 3.75 / 1.43 | -10.58 [-10.68, -10.49] | -11.04 | 1.8 [1.2, 2.5] | 2.3 [0.9, 3.9] | 29.4 | -9.12 | 4.1 | 5.4 |
| Olmo 3 7B @ stage1-step11000 | 46.1 | 2.68 | 4.38 [3.85, 4.97] | 3.20 / 1.18 | -11.05 [-11.15, -10.96] | -11.52 | 3.2 [2.2, 4.3] | 3.1 [1.7, 4.5] | 35.3 | -8.76 | 6.0 | 7.7 |
| Olmo 3 7B @ stage1-step25000 | 104.9 | 2.46 | 4.31 [3.79, 4.88] | 3.18 / 1.13 | -11.12 [-11.22, -11.02] | -11.60 | 4.1 [3.1, 5.0] | 4.9 [3.3, 6.8] | 39.9 | -8.57 | 7.2 | 9.2 |
| Olmo 3 7B @ stage1-step56000 | 234.9 | 2.28 | 3.99 [3.49, 4.50] | 3.04 / 0.94 | -11.37 [-11.47, -11.27] | -11.82 | 5.3 [4.1, 6.5] | 6.2 [4.4, 8.2] | 43.7 | -8.34 | 9.0 | 11.7 |
| Olmo 3 7B @ stage1-step126000 | 528.5 | 2.17 | 3.80 [3.35, 4.28] | 2.89 / 0.91 | -11.58 [-11.67, -11.49] | -12.02 | 6.0 [4.8, 7.3] | 8.4 [6.3, 10.6] | 46.0 | -8.14 | 9.6 | 12.1 |
| Olmo 3 7B @ stage1-step282000 | 1182.8 | 2.08 | 3.63 [3.20, 4.10] | 2.88 / 0.74 | -11.58 [-11.67, -11.50] | -12.01 | 6.3 [5.0, 7.6] | 8.2 [6.2, 10.4] | 46.0 | -8.00 | 10.1 | 13.0 |
| Olmo 3 7B @ stage1-step631000 | 2646.6 | 1.99 | 3.23 [2.84, 3.67] | 2.60 / 0.63 | -11.83 [-11.91, -11.74] | -12.23 | 6.0 [4.8, 7.2] | 7.5 [5.5, 9.6] | 48.0 | -8.13 | 10.5 | 13.2 |
| Olmo 3 7B @ stage1-step1413814 | 5930.0 | 1.86 | 2.38 [2.06, 2.73] | 1.90 / 0.48 | -12.38 [-12.46, -12.30] | -12.77 | 5.8 [4.6, 7.0] | 7.5 [5.8, 9.3] | 51.3 | -8.42 | 10.6 | 13.1 |

### code documents (no test)

| checkpoint | tokens seen (billions) | loss (nats) | A1 per 1,000 | of which split / merge | A2 log-odds | A2 over all positions | B1 (%) | B2 (%) | words known (%) | mean log P(right half) | mass on right text (%) | top-1 continues the text (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OLMo 2 7B @ stage1-step150-tokens1B | 0.6 | 8.85 | 72.53 [66.48, 79.35] | 59.12 / 13.40 | -3.98 [-4.09, -3.86] | -4.93 | 0.0 [0.0, 0.0] | n/a | 0.0 | -10.24 | 0.1 | 0.0 |
| OLMo 2 7B @ stage1-step600-tokens3B | 2.5 | 6.13 | 32.47 [28.32, 36.94] | 26.36 / 6.10 | -6.55 [-6.73, -6.35] | -7.56 | 0.0 [0.0, 0.0] | n/a | 1.7 | -9.61 | 0.2 | 0.0 |
| OLMo 2 7B @ stage1-step1000-tokens5B | 4.2 | 4.78 | 20.96 [18.43, 23.67] | 16.95 / 4.01 | -8.69 [-8.90, -8.49] | -9.64 | 0.2 [0.0, 0.6] | 0.0 [0.0, 0.0] | 10.3 | -10.09 | 0.2 | 0.4 |
| OLMo 2 7B @ stage1-step3000-tokens13B | 12.6 | 3.43 | 14.02 [11.97, 16.04] | 11.81 / 2.21 | -10.21 [-10.39, -10.03] | -11.02 | 0.4 [0.0, 1.0] | 0.0 [0.0, 0.0] | 19.4 | -10.14 | 0.9 | 1.1 |
| OLMo 2 7B @ stage1-step7000-tokens30B | 29.4 | 2.98 | 12.48 [10.60, 14.48] | 10.39 / 2.10 | -10.77 [-10.96, -10.57] | -11.54 | 0.6 [0.0, 1.3] | 0.8 [0.0, 2.7] | 24.8 | -9.79 | 1.2 | 1.5 |
| OLMo 2 7B @ stage1-step19000-tokens80B | 79.7 | 2.74 | 10.54 [8.79, 12.28] | 9.08 / 1.46 | -11.20 [-11.42, -10.98] | -11.91 | 1.1 [0.4, 2.1] | 2.8 [0.6, 5.7] | 27.2 | -9.44 | 2.1 | 3.2 |
| OLMo 2 7B @ stage1-step51000-tokens214B | 213.9 | 2.60 | 8.23 [6.91, 9.71] | 6.81 / 1.42 | -11.56 [-11.77, -11.35] | -12.21 | 0.8 [0.2, 1.6] | 1.9 [0.0, 4.3] | 30.3 | -9.31 | 2.3 | 3.6 |
| OLMo 2 7B @ stage1-step133000-tokens558B | 557.8 | 2.50 | 6.91 [5.65, 8.20] | 5.76 / 1.16 | -11.72 [-11.93, -11.51] | -12.35 | 0.8 [0.2, 1.6] | 1.8 [0.0, 4.2] | 31.4 | -9.17 | 2.5 | 3.4 |
| OLMo 2 7B @ stage1-step352000-tokens1477B | 1476.4 | 2.46 | 7.07 [5.84, 8.42] | 5.73 / 1.35 | -11.60 [-11.80, -11.39] | -12.24 | 0.6 [0.0, 1.2] | 1.2 [0.0, 3.0] | 32.2 | -9.16 | 2.3 | 2.5 |
| OLMo 2 7B @ stage1-step928646-tokens3896B | 3895.0 | 2.36 | 5.74 [4.71, 6.87] | 4.60 / 1.14 | -12.10 [-12.29, -11.91] | -12.68 | 0.8 [0.2, 1.5] | 1.2 [0.0, 3.0] | 32.2 | -9.48 | 2.6 | 3.4 |
| OLMo 2 13B @ stage1-step1000-tokens9B | 8.4 | 3.96 | 15.51 [13.44, 17.67] | 13.06 / 2.45 | -9.77 [-9.95, -9.61] | -10.63 | 0.2 [0.0, 0.6] | 0.0 [0.0, 0.0] | 13.9 | -10.14 | 0.8 | 1.3 |
| OLMo 2 13B @ stage1-step2000-tokens17B | 16.8 | 3.17 | 12.23 [10.43, 14.19] | 9.87 / 2.36 | -10.46 [-10.65, -10.28] | -11.24 | 0.6 [0.0, 1.3] | 0.8 [0.0, 2.9] | 22.9 | -9.93 | 1.3 | 1.9 |
| OLMo 2 13B @ stage1-step4000-tokens34B | 33.6 | 9.61 | 21.46 [18.93, 24.41] | 9.43 / 12.03 | -10.32 [-10.47, -10.18] | -10.87 | 0.2 [0.0, 0.6] | 0.0 [0.0, 0.0] | 8.0 | -11.72 | 0.0 | 0.2 |
| OLMo 2 13B @ stage1-step8000-tokens68B | 67.1 | 2.69 | 8.42 [7.04, 9.84] | 6.85 / 1.57 | -11.13 [-11.32, -10.94] | -11.85 | 1.3 [0.4, 2.6] | 4.4 [1.4, 8.5] | 30.1 | -9.38 | 2.3 | 3.0 |
| OLMo 2 13B @ stage1-step17000-tokens143B | 142.6 | 2.56 | 7.18 [5.95, 8.54] | 5.82 / 1.35 | -11.45 [-11.66, -11.24] | -12.12 | 1.1 [0.3, 2.1] | 1.9 [0.0, 4.3] | 30.1 | -9.19 | 2.1 | 3.0 |
| OLMo 2 13B @ stage1-step35000-tokens294B | 293.6 | 8.98 | 23.26 [20.59, 26.33] | 11.45 / 11.81 | -9.04 [-9.16, -8.93] | -9.70 | 1.0 [0.2, 2.0] | 2.6 [0.0, 6.6] | 14.9 | -10.95 | 0.0 | 1.1 |
| OLMo 2 13B @ stage1-step71000-tokens596B | 595.6 | 2.45 | 6.63 [5.34, 8.02] | 5.38 / 1.24 | -11.66 [-11.87, -11.44] | -12.29 | 1.1 [0.4, 2.0] | 1.8 [0.0, 3.9] | 32.2 | -9.03 | 2.7 | 3.4 |
| OLMo 2 13B @ stage1-step144000-tokens1208B | 1208.0 | 2.42 | 6.17 [5.14, 7.26] | 5.11 / 1.06 | -11.61 [-11.82, -11.40] | -12.27 | 0.6 [0.0, 1.3] | 0.6 [0.0, 2.1] | 31.4 | -8.99 | 2.8 | 3.4 |
| OLMo 2 13B @ stage1-step293000-tokens2458B | 2457.9 | 2.37 | 4.96 [4.02, 5.94] | 4.00 / 0.96 | -11.90 [-12.11, -11.69] | -12.53 | 0.4 [0.0, 1.0] | 0.6 [0.0, 2.0] | 33.9 | -9.17 | 2.6 | 3.2 |
| OLMo 2 13B @ stage1-step596057-tokens5001B | 5000.1 | 2.28 | 4.61 [3.68, 5.65] | 3.78 / 0.82 | -12.43 [-12.63, -12.24] | -12.99 | 0.2 [0.0, 0.7] | 0.0 [0.0, 0.0] | 35.8 | -9.63 | 2.4 | 3.0 |
| Olmo 3 7B @ stage1-step1000 | 4.2 | 4.46 | 20.08 [17.66, 22.54] | 16.30 / 3.78 | -8.85 [-9.04, -8.66] | -9.79 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 10.5 | -10.02 | 0.2 | 0.2 |
| Olmo 3 7B @ stage1-step2000 | 8.4 | 3.56 | 14.02 [12.17, 15.87] | 11.53 / 2.50 | -9.93 [-10.11, -9.75] | -10.73 | 0.2 [0.0, 0.6] | 0.0 [0.0, 0.0] | 18.1 | -9.70 | 0.7 | 1.3 |
| Olmo 3 7B @ stage1-step5000 | 21.0 | 2.91 | 9.72 [8.09, 11.34] | 7.67 / 2.05 | -10.91 [-11.11, -10.70] | -11.65 | 0.2 [0.0, 0.6] | 0.0 [0.0, 0.0] | 25.3 | -9.60 | 1.3 | 1.9 |
| Olmo 3 7B @ stage1-step11000 | 46.1 | 2.67 | 7.65 [6.35, 9.03] | 6.14 / 1.51 | -11.40 [-11.61, -11.17] | -12.08 | 1.7 [0.7, 3.0] | 2.6 [0.0, 6.1] | 29.5 | -9.28 | 2.5 | 3.4 |
| Olmo 3 7B @ stage1-step25000 | 104.9 | 2.51 | 7.01 [5.81, 8.30] | 5.77 / 1.24 | -11.72 [-11.93, -11.50] | -12.35 | 1.7 [0.7, 2.9] | 3.0 [0.7, 5.9] | 31.4 | -9.25 | 2.7 | 3.4 |
| Olmo 3 7B @ stage1-step56000 | 234.9 | 2.43 | 6.19 [5.07, 7.38] | 4.97 / 1.22 | -11.79 [-12.01, -11.56] | -12.42 | 1.0 [0.2, 2.0] | 1.1 [0.0, 2.9] | 33.3 | -9.12 | 3.0 | 4.2 |
| Olmo 3 7B @ stage1-step126000 | 528.5 | 2.35 | 5.41 [4.35, 6.48] | 4.50 / 0.91 | -12.05 [-12.25, -11.83] | -12.65 | 1.0 [0.2, 1.7] | 0.0 [0.0, 0.0] | 34.5 | -9.23 | 2.6 | 4.4 |
| Olmo 3 7B @ stage1-step282000 | 1182.8 | 2.32 | 5.33 [4.37, 6.36] | 4.34 / 0.99 | -11.97 [-12.17, -11.76] | -12.58 | 0.6 [0.0, 1.3] | 0.5 [0.0, 1.9] | 34.7 | -9.09 | 2.8 | 3.2 |
| Olmo 3 7B @ stage1-step631000 | 2646.6 | 2.26 | 3.99 [3.22, 4.79] | 3.07 / 0.92 | -12.28 [-12.47, -12.08] | -12.85 | 0.6 [0.0, 1.2] | 0.5 [0.0, 1.8] | 36.6 | -9.30 | 2.9 | 4.4 |
| Olmo 3 7B @ stage1-step1413814 | 5930.0 | 2.19 | 3.96 [3.20, 4.76] | 3.23 / 0.73 | -12.71 [-12.89, -12.53] | -13.23 | 0.2 [0.0, 0.7] | 0.5 [0.0, 1.8] | 37.0 | -9.72 | 2.6 | 3.8 |

## B2 on a fixed set of words (descriptive)

Accuracy of finishing the split word on the items that all of the run's last six checkpoints get right in the ordinary way.

| run | items | accuracy (%) at the last six checkpoints, earliest to latest |
|---|---|---|
| OLMo 2 7B | 648 | 1.7, 4.6, 4.5, 6.5, 5.7, 5.6 |
| OLMo 2 13B | 279 | 4.3, 1.1, 3.2, 2.9, 2.2, 2.5 |
| Olmo 3 7B | 843 | 4.0, 4.5, 5.2, 6.5, 5.0, 4.7 |

## Sizes at the end of stage 1, OLMo 2 (descriptive; tokens seen differ)

| model | parameters (billions) | tokens seen (billions) | loss | A1 | A2 | B1 (%) | B2 (%) | words known (%) |
|---|---|---|---|---|---|---|---|---|
| OLMo 2 1B | 1.48 | 4000 | 2.51 | 4.19 [3.77, 4.61] | -11.34 [-11.41, -11.27] | 2.9 [2.3, 3.5] | 4.8 [3.6, 6.0] | 35.6 |
| OLMo 2 7B | 7.30 | 3895 | 2.12 | 2.92 [2.62, 3.22] | -11.96 [-12.03, -11.89] | 4.0 [3.2, 4.8] | 6.2 [4.8, 7.6] | 42.1 |
| OLMo 2 13B | 13.72 | 5000 | 2.00 | 2.20 [1.95, 2.45] | -12.33 [-12.40, -12.27] | 3.0 [2.3, 3.7] | 4.8 [3.5, 6.1] | 44.2 |
| OLMo 2 32B | 32.23 | 6056 | 1.87 | 2.05 [1.79, 2.32] | -12.60 [-12.67, -12.54] | 3.0 [2.3, 3.7] | 5.1 [3.8, 6.4] | 45.9 |

## Later pretraining stages, from E21's stored arrays (context only, no test)

| checkpoint | loss | A1 | A2 |
|---|---|---|---|
| Olmo 3 7B, end of stage 1 | 2.00 | 2.26 | -12.45 |
| Olmo 3 7B, end of mid-training | 1.96 | 1.99 | -12.56 |
| Olmo 3 7B, base (end of long-context stage) | 2.00 | 2.19 | -12.34 |
| OLMo 2 13B, end of stage 1 | 2.00 | 2.20 | -12.33 |
| OLMo 2 13B, base (mid-training soup) | 1.90 | 1.72 | -13.13 |
| Olmo 3 32B, base | 1.74 | 1.35 | -13.02 |

## Reproduction of E21

- `o2-13b-s596057` = E21 `o2-13b-pre`: h 2.2007 per 1,000 here, 2.2008 in E21 (-0.004%); loss 2.0004 and 2.0004; largest difference of a canonical log-probability 0.000.
- `o3-7b-s1413814` = E21 `o3-7b-pre`: h 2.2649 per 1,000 here, 2.2649 in E21 (+0.001%); loss 1.9981 and 1.9981; largest difference of a canonical log-probability 0.000.

## Bookkeeping

- 494 documents, 125,597 scored positions, 78,276 contested (English 16,008, non-English 53,762, code 8,506); 3,000 word positions (English 1000, non-English 1475, code 525).
- 32 checkpoints scored; exact revisions and commits in `checkpoints.md`; word positions and cuts in `positions.json`; per-position records in `records/<checkpoint>.npz` (log-odds, split and merge shares, canonical log-probability for every scored position; all completion fields per item; `_positions.npz` maps rows to documents); full arrays in `data/e24_runs/full/`.
- Cost: 33 containers, 3.34 A100-80GB hours and 0.24 H200 hours, about 11.58 USD at published rates; billed to the app so far, smoke test included: 13.8 USD (`cost.json`). Failed jobs: none.
- Design and amendment: `notes/e24_design.md`. Code: `experiments/e24_{ckpts,modal,run,stats,report,figure}.py`. Figure: `figures/blog/figH_pretraining.png`, caption in `figures/blog/captions_h.md`.
