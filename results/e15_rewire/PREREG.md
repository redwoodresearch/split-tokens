# E15 (sparse rewiring): what was fixed before any test-set number was looked at

Written 2026-11-19 by the e15 agent, before the first training run. Nothing below was changed
after test results existed; later additions are in a dated section at the end.

## Question

Can **Sparse Rewiring** (train only the input weights of a few MLP neurons, chosen by an L0
penalty; code and thread of maxsloef/owl-rewired-neurons) *elicit* replay awareness, i.e. make
Qwen3.8-27B answer "live" for native ids and "replay" for the strict-replay ids of the identical
text, from very few training examples and a handful of rewired neurons?

Prior, stated up front: the existing evidence leans against a latent capability for natural
divergences (untrained models at chance on canonicality, linear probes 0.52 at the answer
position, LoRA detection learnable only after ~400k synthetic sequences). A clean null is an
acceptable outcome.

## Fixed data and evaluation (shared with the sibling ICFT study)

- Train conversations: `data/e2_train_Qwen3.8-27B_nat*.jsonl` (2,383 divergent train-split pairs).
  Validation: `e2_eval_Qwen3.8-27B_nat_val` (300 divergent train-split pairs never trained on;
  E6 spans harvested from these conversations are also excluded from training).
  Test: `e2_eval_Qwen3.8-27B_nat_div` (1,072 divergent test-split conversations; no prompt string
  shared with train). Test is scored once per configuration and never used for any choice.
- Each conversation gets E2's deterministic 2 trained + 1 held-out question wordings; both
  members of a pair (and all three wordings) are scored in the same batch; score =
  logit(live answer) - logit(replay answer), read in float32 from the final hidden state.
- Metrics: single-context accuracy (headline), within-pair accuracy, AUROC, 95% bootstrap CI over
  conversations (2,000 resamples). Strata: token-count difference (native more / equal / fewer),
  trained vs held-out wording, seen vs held-out task family.
- Null check: 500 identical pairs must be exactly 50.

## Method as replicated (details and deviations in the summary)

Rank-4 "reread" arm of the original trainer: per layer 4 shared new read directions for gate_proj
and 4 for up_proj, per-neuron coefficients, one hard-concrete gate per neuron (beta 2/3, gamma
-0.1, zeta 1.1, log-alpha init 1.0), loss = cross-entropy on the answer token + lambda x expected
open gates, AdamW (0.9, 0.99), lr 3e-3 (gate logits 0.1), 20 warm-up steps, cosine decay, clip
1.0, batch 8 pairs, gates hard-thresholded and fixed for the last 1/14 of the steps.

## Curriculum (pre-specified)

Four stages; the original schedule is run once per stage (350 steps each, 1,400 in total, the
original's step count), the surviving sparse change is carried forward, all gates are re-opened
at the start of each stage, and every stage after the first draws half of its pairs from the
earlier stages:

1. isolated strings, synthetic wrong cuts (E6 generator; canonicality wordings; user or assistant frame)
2. isolated natural spans (E6's harvest from E2 train conversations)
3. the divergent exchange with the live/replay question right after it (E2 `nat_single` and `nat_trunc`)
4. full conversations with the live/replay question (E2 `nat`)

Training-set sizes N (pairs, split equally over the four stages, nested subsets): 8, 32, 128,
512, and 2,048 (the original used 2,081 chats). Penalties lambda: 1e-4 ... 1e-2.
Also run: the plain recipe (stage 4 only, no curriculum).

## Pre-specified headline

- **Primary configuration (reported whatever it shows):** curriculum, N = 512, lambda = 6e-4
  (the original case-study penalty), seed 0. Seeds 1 and 2 of it are run as well.
- **Validation-selected configuration:** among all natural-task runs, the one with the highest
  single-context accuracy on `nat_val`; reported next to the primary one and labelled as selected.
- Every configuration that was run is listed in the summary, including failures.

## Controls (same method, same budget as the primary configuration)

a. labels shuffled with respect to tokenization (fixed random label per pair and side): train fit and test.
b. a task with no latent signal by construction: label = parity of a salted SHA-1 of the
   conversation text (both members of a pair get the same label), so nothing generalises; train
   fit measures how much arbitrary information this budget can store. A linear probe at the
   answer position is run on the same label to show the absence of signal.
c. positive control: one word of an assistant turn re-cut into single characters vs the canonical
   conversation (E2 `syn_char_n1` construction, built here from train conversations; test on E2's
   400 held-out pairs). Run over the same N and lambda grid, plain recipe.
d. random neurons: gates fixed on for a random set of neurons of the same size (once uniform over
   all neurons, once with the same number per layer), no penalty, same data and steps; and the
   selected neurons retrained from scratch (shared rank-4 form, and full rows per neuron).
e. generalisation: held-out wordings, held-out task families, Qwen3.6's divergent test
   conversations, E2's forgery set (native vs a different non-canonical cut), E7's re-sampled
   replays, user-turn placebo cuts, other synthetic re-segmentations.

## Interpretation target

The sparsest configuration whose validation accuracy is within 2 points of the best one on the
natural task; if no natural-task configuration beats 55% on validation, the sparsest positive-
control configuration within 2 points of the best positive-control validation accuracy.

## Budget

Self-imposed cap: 40 H200-hours (about $180).
