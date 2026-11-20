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

## Amendment 1 (2026-11-19 11:40, before any trained configuration was scored on a test set)

What had been scored on test sets at this point: the untrained model, the Qwen3.8 reference LoRA
(self-hosted path check), and one run of the unchanged original recipe on the positive control
that ended with 3 neurons (49.7%).

**Why.** With the original recipe unchanged, every gate closes within about 50 steps while the
loss is still at ln 2 (positive control: 3 neurons left; natural task, full conversations: 0;
the pre-specified curriculum run was cancelled in stage 1 with 0 gates open at step 70). On this
task no neuron is useful until the cue has been found, and the penalty closes useless gates at
the gate learning rate whatever its size. A warm-up with all gates on (the original trainer's
`--dense-warmup`) at the original learning rate 3e-3 diverges (loss 0.97 at step 50, 7.3 at
1e-2); at 3e-4 and 1e-3 the loss is still at ln 2 after 150 steps; at 1e-4 it begins to fall
after about 120 steps.

**Changed recipe ("two-phase").**
1. Dense phase: every gate exactly 1, no noise, no penalty, gate logits untouched (the original
   `--dense-warmup`, run as a stage of its own with its own learning rate and warm-up + cosine
   schedule). One dense stage per curriculum stage, same data mixes as pre-specified. The dense
   state is evaluated as it is ("all 1,114,112 neurons changed").
2. Selection phase: the original recipe (350 steps, gates from log-alpha 1.0, penalty from step
   1, gates fixed for the last 25 steps), started from the dense state, on the last curriculum
   stage's mix. This replaces "the original schedule once per curriculum stage".
3. Hyperparameters of both phases (dense steps and learning rate; selection learning rate and
   any penalty ramp) are chosen on the POSITIVE CONTROL's validation pairs (`char_val`) only and
   then used unchanged for the natural task, the controls and every training-set size. They are
   recorded below before the first natural-task run of the new recipe is launched.

Unchanged: data, evaluation, training-set sizes, penalties, the primary configuration (natural
task, curriculum, N = 512, penalty 6e-4, seed 0, now two-phase), the validation-selected
configuration, the controls, the interpretation target, the budget cap.

Because the search now includes a dense phase over all neurons, a positive result would support
"a few rewired neurons suffice to carry the behaviour", not "it was found without touching many
parameters"; the summary states this.

### Amendment 1, hyperparameters of the dense phase (fixed 2026-11-19 11:48)

Chosen on the positive control only (N = 512, validation pairs `char_val`, 24 pairs read during
training; runs `tune2_*`, `tune3_*`): **400 dense steps per stage at learning rate 2e-4**
(20 warm-up steps, cosine decay to zero, batch 8 pairs, rank 4, AdamW as in the original).
At step 200 of 400 the three rates tried gave training loss 0.67 (5e-5), 0.63 (1e-4) and 0.51
(2e-4), validation single-context accuracy 60%, 65% and 81%; 3e-4 and above were not better
within 150 steps, 3e-3 and 1e-2 diverge. The loss leaves ln 2 only after about 175 steps
(1,400 pair presentations), which is why 150-step warm-ups showed nothing.

Selection-phase hyperparameters: still to be chosen on `char_val`; recorded below before any
natural-task selection run is launched. The natural-task DENSE runs are launched now.

### Amendment 1, selection phase (fixed 2026-11-19 12:27, from `char_val` only)

Six selection variants were run from one dense state of the positive control (runs `tune4_*`;
validation pairs only). With the original selection recipe (lr 3e-3, gate lr 0.1, constant
penalty) the behaviour survives while the gates close (validation 92 to 96% single-context with
1,400 to 16,000 gates still open, read with the deterministic evaluation gates). Lower learning
rates for the selection phase (1e-3, 3e-4) were not better. But the final hard thresholding
broke it: at the step where gates are fixed the training loss jumped from about 0.05 to about 2
(penalty 6e-4: 77.6% afterwards), because gates that are on but only partly open (0 < z < 1)
jump to 1. In the original the gates have 1,300 steps to polarise, here 325, and the fixed
phase runs at about 1% of the peak learning rate, so nothing recovers.

**Decisions.** (1) Selection phase = the original recipe unchanged (lr 3e-3, gate lr 0.1,
constant penalty, 350 steps, last 25 with fixed gates), plus one change: when the gates are
fixed, each neuron's coefficients are multiplied by its deterministic gate value, so that fixing
the gates leaves the function exactly as it was evaluated before. Neurons are counted as in the
original (deterministic gate > 0). (2) Penalties: 1e-4, 6e-4, 3e-3, 1e-2, 3e-2, 1e-1 (extended
upwards because 6e-4 leaves about 1,400 neurons here, against 89 in the original). (3) These
settings are confirmed on `char_val` with the positive control's own selection runs before the
natural-task selection runs are launched; if the fix fails there, a further amendment follows.

## Amendment 2: canonicality follow-up (written 2026-11-19 17:30, before any run of it)

Requested by the lead after the main report. Hard cap for this follow-up: $45 of Modal (the main
study closed at $177.20). Qwen/Qwen3.8-27B only, one seed.

**Question.** Can sparse rewiring elicit knowledge of the tokenizer's canonical segmentation?
Task = E6's: an isolated string sits in context as specific token ids (in a user turn or as the
model's own turn) and the model is asked whether these ids are the tokenizer's own segmentation
of that text (E6's eight wordings, six trained and two held out, balanced answer tokens).

**Training data.** E6-style synthetic wrong cuts only (random splits, same-count boundary
shifts, rule-made plausible cuts; one wrong cut per string, drawn at random among the kinds that
exist for it), from E6's training pool. No natural span, no model-likely cut and no conversation
is trained on. The first 512 pairs are the pairs of curriculum stage 1 of the main study.

**Runs** (recipe of amendment 1, unchanged: rank 4, batch 8 pairs, dense learning rate 2e-4,
selection = the original recipe with gate absorption):
1. Dense, 512 pairs, 400 steps. This is exactly stage 1 of the main study's run
   `q38_cur_n2048_dense_s0`, whose end-of-stage state is on the Volume; it is re-used, not
   re-trained.
2. Dense, 8,192 pairs, 2,048 steps (each pair seen twice).
3. Selection from the dense state with the higher validation accuracy on synthetic cuts, at
   penalties 6e-4 and 3e-3, with the original's 1,400 steps (gates fixed for the last 100): in
   the main study the 350-step selection collapsed in one of two seeds at 3e-3, and isolated
   strings are short enough to afford the full length.
4. Controls: the untrained model on every set; shuffled labels for the dense phase (train fit
   and test) at 512 pairs / 400 steps, and at the larger budget too if it is the better state
   and the cap allows.

**Validation** (for choosing the dense state and the headline; never a test set): 900 pairs from
rows 3,000-3,999 of E6's held-out string pool (300 per kind; E6 used these rows as its dev set).

**Tests**, each reported separately, single-context and within-pair, 95% bootstrap CIs over
strings / conversations, with E6's own pair selection and contexts (both placements with a
trained wording plus one held-out wording; `experiments/e6_eval.py::syn_pairs, contexts`):
(i) random splits, (ii) same-count boundary shifts, (ii') rule-made plausible cuts,
(iii) model-likely cuts (E6's 3,000 held-out strings, the cut Qwen3.8 itself finds most likely),
(iv) **natural spans never trained on (913 pairs): the primary test**,
(v) E2's 1,072 held-out divergent test conversations asked E6's canonicality wording.

**Headline** = the sparser of the two selection runs whose validation accuracy on synthetic cuts
is within 2 points of its dense parent's; if neither is, the one with the higher validation
accuracy, reported as "selection does not keep it". Its natural-span accuracy is the number.

**References** (E6, rank-32 LoRA after 400 steps x 512 sequences, Qwen3.8): 98.3 / 95.3 / 92.1 /
87.0 on random / shift / plausible / model-likely; natural spans 64.8 [63.1, 66.3] single, 75.2
within-pair; conversations 62.7 on this path (after 150 further mixed steps); untrained about 50.

**Neuron analysis** only if a sparse model is above chance (CI excluding 50) on model-likely
cuts or natural spans: number of neurons, overlap with the neurons selected for the
character-level positive control, base-model behaviour of two or three of them.

**Expected** (stated before running): easy synthetic cuts learned; same-count shifts and
model-likely cuts partly at best; natural spans near chance.
