# E15: can Sparse Rewiring elicit replay awareness?

**Status: final.** e15 agent, 2026-11-19. Model: `Qwen/Qwen3.8-27B`, self-hosted Hugging Face
transformers on Modal H200s, token ids passed directly. Code: `experiments/e15_lib.py` (the method),
`validation/modal_e15.py` (Modal app), `experiments/e15_data.py`, `e15_run.py`, `e15_interp.py`,
`e15_metrics.py`, `e15_report.py` (this file and the figure), `e15_summary_text.py` (prose).
Pre-registration and its dated amendment: `results/e15_rewire/PREREG.md`. Every number below is
computed from `results/e15_rewire/runs/*/eval_*.jsonl.gz` (one record per pair and wording).

Words. **Neuron** = one hidden unit of an MLP (1,114,112 in this model). **Rewired** = the
weights it reads its input through were changed; what it writes is never changed. **Native** ids
are the tokens the model sampled, **strict replay** the tokenizer's re-encoding of the same text.
**Single-context accuracy**: one context is shown, the model must say live or replay; chance 50,
a tokenizer check gets 100. **Within-pair**: both contexts of a pair are scored and the one with
the higher "live" score is called native; always the easier number.

![figure](../../figures/e15_rewire.png)

## Short answer

1. **Natural replay awareness was not elicited.** Rewiring the reads of *all* 1,114,112 neurons
   (the dense phase: 11.5 million numbers, 512 training pairs in a four-stage curriculum, 1,600
   steps) fits the training conversations (93.8% of them) and scores
   **51.1 [49.9, 52.3]%** on the 1,072 held-out test conversations (within-pair
   51.7 [49.1, 54.5]%, AUROC x100 51.7 [50.4, 53.1]). Validation
   conversations, which share their word pool with training, reach 60.7%:
   what was learned is the training words, as in E6. After selection (- neurons at the
   original penalty 6e-4) the test accuracy is -%. The untrained model is at
   50.0 [49.8, 50.2]%; the reference LoRA (241 million parameters, 204,800 synthetic
   canonicality sequences plus 150 mixed steps) is at 62.7 [61.1, 64.4]% on the same
   conversations, measured on this self-hosted path. No training-set size from 8 to 2,048 pairs
   and no sparsity level changes this.
2. **The positive control was elicited with about a hundred neurons.** One assistant word re-cut
   into single characters, a difference a linear probe already reads at the answer position
   (AUROC 0.72 to 0.80): **100 rewired neurons** (0.009% of the MLP neurons, in 26 of
   64 layers) give **93.0 [91.3, 94.6]%** single-context and 96.4 [95.0, 97.8]%
   within-pair on 400 held-out pairs, from 512 training pairs. All neurons rewired:
   92.5 [90.7, 94.2]%; untrained: 49.3 [48.8, 49.7]% (within-pair
   42.7 [40.1, 45.6]%: the untrained model leans the wrong way). 32 training
   pairs already give 79.0% with all neurons
   rewired.
3. **The original recipe, unchanged, finds nothing on either task**: every gate closes within
   about 50 steps, while the loss is still at ln 2 (3 neurons left on
   the positive control, 0 on the natural task). It had to be
   preceded by a dense phase in which every neuron may change. So the *search* was not minimal;
   only the *result* is. The control that speaks to this is 4(d).
4. **Controls.** (a) Shuffled labels and (b) labels that are a hash of the text cannot even be
   fitted on the training pairs with all neurons rewired (training accuracy
   53.3% and
   54.9%): at this budget the method does not
   store arbitrary labels of whole conversations. But it does memorise the natural training pairs
   (point 1), so fitting the training set is not evidence of a latent capability; only held-out
   accuracy is. (d) The same number of random neurons, trained from zero:
   -% (uniformly random) and
   -% (same layers); the selected
   neurons retrained from zero: -%
   (full rows: -%).


## The method, as the original code implements it

Source: https://github.com/maxsloef/owl-rewired-neurons at commit a6dc314, read in full
(`train/train.py`, `train/modal_runs.py`, `train/arms.py`, `interp/*.py`, `README.md`, `RANK0.md`,
`THREAD.md`). The X thread (https://x.com/maxsloef/status/2120545170873823742) could not be read:
x.com answers automated fetches with HTTP 402, and third-party mirrors were not used. The
repository's `THREAD.md` is the author's own file "the thread, claim by claim" with each of the
nine tweets quoted, so the thread's content is covered through it. **Licence:** the repository
has no licence file, so no licence is granted for its code; its trainer is described as vendored
from Sauers' Apache-2.0 training code, and the published weights and data are CC BY-NC 4.0.
Nothing was copied: `experiments/e15_lib.py` is a re-implementation written from the code's
behaviour. The clone lives in `external/owl-rewired-neurons` (git-ignored) and none of its
scripts was run.

What `train.py --arm reread` does in the case study (`v2_reread_l06e-4_lr3e-3_s2`, Qwen3-8B,
36 layers x 12,288 = 442,368 MLP neurons, 89 of them changed):

| | Original |
|---|---|
| Frozen | every weight of the model (bf16) |
| Trainable (float32), in every layer | an addition to each MLP neuron's two READ rows: its `gate_proj` row and its `up_proj` row. `down_proj` (what the neuron writes) is never touched. There are no biases; attention, embeddings, norms and the unembedding are not trained |
| Form of the addition | **not a free row per neuron**: per layer 4 new shared read directions for gate and 4 for up (`a`: [4, d], random, scaled by 1/sqrt(d)), and per neuron 4 + 4 coefficients on them (`b`: [n, 4], zero at the start, so step 0 is the unchanged model). The author calls the shared form "an oversight"; the intended form ("rank 0": a full new gate row and up row per neuron) gives about as many neurons and mostly the same ones, needs a 10x lower learning rate, and scored a few points lower (`RANK0.md`) |
| Sparsity | one hard-concrete gate per neuron (Louizos et al. 2018: beta 2/3, gamma -0.1, zeta 1.1; log-alpha starts at 1.0), shared by the neuron's gate and up change, multiplying the CHANGE (not the weight). Stochastic in training, deterministic at evaluation |
| Loss | cross-entropy on the reply tokens + lambda x (expected number of open gates, closed form). lambda is constant: 6e-4 in the case study; the sweep 1e-4 ... 3e-3 gives about 850 ... 15 neurons. No ramp and no warm-up are used (both exist as options: `--l0-ramp`, `--dense-warmup`) |
| Optimiser | AdamW, betas (0.9, 0.99), no weight decay; learning rate 3e-3 for `a` and `b`, 0.1 for the gate logits; 20 linear warm-up steps, then cosine decay to zero over the run; gradient-norm clipping at 1.0 on `a` and `b` only |
| Budget | 1,400 steps, batch 8 chats (two micro-batches of 4, gradients accumulated), 2,081 training chats and 262 validation chats, at most 640 tokens per chat, gradient checkpointing |
| End of training | for the last 100 steps the gates are fixed: on where the deterministic gate is above 0 (log-alpha > -2.40), off elsewhere; the penalty is dropped and only `a`, `b` keep training. There is no separate pruning and re-evaluation step |
| "Neurons changed" | the number of gates that are on after that (`mask_summary.json`: 89) |
| Interpretation | per neuron: strongest contexts in the BASE model on 1,000 WildChat chats; mean activation, base against rewired, by position (chat-template tokens, question, reply); a logit lens of its (frozen) output vector; "removal cost" = validation loss with only that neuron's change removed, which is the ranking used throughout; public neuron-lens labels. Plus one positional experiment: the change applied only at the chat-template tokens, or everywhere except them |


## Our implementation and every deviation

Model: `Qwen/Qwen3.8-27B` is dense. Each of its 64 blocks has a SwiGLU MLP
`down_proj(SiLU(gate_proj x) * up_proj x)` with hidden size 5,120 and 17,408 hidden units and no
biases, so a **neuron** is one of 64 x 17,408 = **1,114,112** MLP hidden units, with a gate row and
an up row of 5,120 weights each (what makes it fire) and a down column (what it writes). The
wrapper reproduces the base MLP bit for bit when no neuron is changed.

`Qwen/Qwen3.6-35B-A3B` was **not run**. It is a mixture of experts (40 blocks x 256 experts x 512
units, plus a shared expert): the method maps onto expert hidden units, but a unit acts only on
the tokens that the frozen router sends to its expert (8 of 256 per token), the Hugging Face
expert forward pass would need its own wrapper, and the Qwen3.8 result below left no positive
finding to replicate. Its divergent conversations are used as a test set for the Qwen3.8 runs.

Kept exactly as in the original: which tensors train (gate and up reads, rank-4 shared form, both
tied to one gate per neuron), the hard-concrete constants and the closed-form penalty, AdamW
settings, gate learning rate 0.1, 20 warm-up steps and cosine decay, clipping, batch of 8, the
final fixed-gate phase, how neurons are counted, float32 trainables on bf16 weights.

Deviations:

1. **Task and target.** One answer token per sequence (E2's live/replay wordings, E6's
   canonicality wordings) instead of a free reply; a training "example" is a pair, the same text
   under two tokenizations, and both members are always in the same batch (8 pairs = 16
   sequences per step, one forward pass).
2. **A dense phase before the original recipe (the change that mattered).** Unchanged, the
   original schedule closes every gate within about 50 steps while the loss is still at ln 2:
   on this task no neuron is useful until the cue has been found, and the penalty closes useless
   gates at the gate learning rate whatever its size (see "What failed"). So every run has two
   phases. *Dense phase*: every gate exactly 1, no noise, no penalty, gate logits untouched,
   i.e. all 1,114,112 neurons may change their reads through the rank-4 form (11.5 million
   numbers). This is the original trainer's own `--dense-warmup` option, run as a stage of its
   own: 400 steps at learning rate 2e-4 (with all neurons on, the original 3e-3 diverges).
   *Selection phase*: the original recipe unchanged (learning rate 3e-3, gate rate 0.1, constant
   penalty from the first step, 350 steps, gates fixed for the last 25), started from the dense
   state. Both phases see the same training pairs.
3. **Curriculum.** The original has none. Here the dense phase has one stage per curriculum
   stage (4 x 400 steps); the selection phase runs once, on the last stage's mix.
4. **The gate value is absorbed when gates are fixed.** At the fixing step each neuron's
   coefficients are multiplied by its deterministic gate value, so fixing the gates leaves the
   function exactly as it was evaluated a step earlier. Without this, gates that are on but only
   partly open jump to 1 and the loss jumps from about 0.05 to about 2 (the original's gates have
   1,300 steps to polarise, ours 325). Neurons are counted as in the original (gate > 0).
5. **Only rewired neurons leave the base arithmetic.** Once gates are fixed, and at evaluation,
   the float32 path is taken by the rewired neurons only; every other neuron, and every layer
   without a rewired neuron, is computed exactly as in the base model. (The original sends all
   neurons of all layers through float32 once the wrapper is installed.)
6. **Penalties** 1e-4 to 1e-1 instead of 1e-4 to 3e-3: 6e-4 leaves about a thousand neurons
   here, against 89 in the original.
7. **Full rows only for fixed neuron sets.** The intended full-row form for all neurons would be
   11.4 billion float32 parameters here (about 180 GB with optimiser state). It is used only when
   the neuron set is fixed (control d), at the original's rank-0 learning rate 3e-4.
8. **Read-out.** Answer logits are computed in float32 from the final hidden state; the forward
   pass itself is bf16.
9. Gate noise comes from an explicit generator, drawn once per forward pass per neuron (as in the
   original). Runs are resumable from a checkpoint every 50 steps; training is deterministic up
   to GPU non-determinism (a resumed run reproduced the next step's loss to 7 digits and differed
   in the 3rd digit one step later).

All hyperparameters of points 2, 4 and 6 were chosen on the positive control's validation pairs
(`char_val`), before any natural-task run of the two-phase recipe was launched; the dated record
is `results/e15_rewire/PREREG.md` (amendment 1).


## Data, curriculum and evaluation

Everything is built from existing project files by `experiments/e15_data.py` (tokenizer only).
A training **pair** is one text under two tokenizations; both members are always in the same
batch and are trained towards opposite single-token answers.

| Pool | What a pair is | Question | Source | Pairs available |
|---|---|---|---|---|
| `s1_syn` | an isolated string: the tokenizer's cut ("canonical") against one synthetic wrong cut (random split, boundary shift or plausible cut) | E6's 6 trained canonicality wordings, string in a user turn or as the model's own turn | E6 pool | 512 |
| `s2_span` | an isolated natural span: the tokenizer's cut against the cut the model really sampled | same | E6 harvest of E2 train conversations | 512 |
| `s3_near` | the divergent exchange alone, or the conversation cut right after it: native ids ("live") against strict replay ("replay") | E2's 6 trained live/replay wordings | E2 `nat_single`, `nat_trunc` | 512 |
| `s4_full` | a full natural divergent conversation: native ids against strict replay | same | E2 `nat` | 2,048 |
| `char` (positive control) | a canonical conversation with one assistant word re-cut into single characters ("live") against the canonical conversation ("replay") | same | built from E2 train conversations as E2's `syn_char_n1` | 2,048 (+200 validation) |

The 2,383 natural training conversations are split so that stages 2, 3 and 4 of the curriculum
never use the same conversation; E2's 300 validation conversations (`nat_val`) and all test
conversations are used by no pool (asserted). A run with N pairs uses the first N/4 pairs of
each of the four pools (nested subsets); the single-task runs use the first N of their pool.

**Curriculum (natural task).** Four stages in the order of the table; each stage after the
first draws half of its pairs from the earlier stages, so nothing is forgotten.

**Evaluation**, identical for every run and for the sibling ICFT study: E2's held-out divergent
test conversations of Qwen3.8 (`nat_div`, 1,072 conversations, no prompt string in common with
training, some task families test-only). Each conversation is asked E2's deterministic choice of
2 trained + 1 held-out wordings; both members of the pair and all three wordings are scored in
the same batch; score = logit(live answer) - logit(replay answer), read in float32 from the
final hidden state. Single-context accuracy = share of single contexts called correctly (both
kinds weighted equally, chance 50); within-pair = share of pairs in which the native member gets
the higher score; AUROC over all native against all replay scores. 95% bootstrap intervals over
conversations (2,000 resamples). The positive control is tested on E2's 400 held-out
`syn_char_n1` pairs. A tokenizer check gets 100 on all of them.

## Results

### 1. The original recipe, unchanged, closes every gate before anything is learned

| run | task | neurons left | test single-context % |
|---|---|---|---|
| `q38_char_n512_l6e-4_s0` | positive control, 512 pairs, 350 steps, penalty 6e-4 | 3 | 49.7 [49.2, 50.1] |
| `q38_plain_n512_l6e-4_s0` | natural task, 512 full conversations, 350 steps, penalty 6e-4 | 0 | 50.0 [49.8, 50.2] |

Positive-control run, training loss and gates that are on at evaluation: step 50: loss 0.69, 3 gates on; step 100: loss 0.71, 0 gates on; step 150: loss 0.77, 1 gates on; step 200: loss 0.74, 2 gates on; step 250: loss 0.75, 3 gates on; step 300: loss 0.72, 3 gates on; step 350: loss 0.71, 3 gates on.
The loss never leaves ln 2 = 0.693, and by step 50 all but a handful of the 1,114,112 gates are
closed. The pre-specified four-stage curriculum run with the original recipe was cancelled in
stage 1 for the same reason (0 gates on at step 70). Why: in the owl task every reply token
gives a gradient from the first step; here nothing is useful until the cue has been found,
which takes about 175 steps of 8 pairs even with every neuron free (below), and Adam closes
gates whose usefulness is below the penalty at the gate learning rate, whatever the penalty's
size.

### 2. Dense phase (all neurons rewired): the positive control is learned, natural replay is memorised

Training loss of the dense phase on the positive control (512 pairs, learning rate 2e-4):
step 50: loss 0.70, 1,114,112 gates on; step 100: loss 0.69, 1,114,112 gates on; step 150: loss 0.69, 1,114,112 gates on; step 200: loss 0.46, 1,114,112 gates on; step 250: loss 0.29, 1,114,112 gates on; step 300: loss 0.16, 1,114,112 gates on; step 350: loss 0.06, 1,114,112 gates on; step 400: loss 0.08, 1,114,112 gates on.

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| positive control, 512 pairs | 1,114,112 | 64 | 11,534,336 | 97.5 | 96.3 | 92.5 [90.7, 94.2] | 99.2 [98.3, 99.8] | 96.2 [95.0, 97.3] |
| positive control, SHUFFLED labels (control a) | 1,114,112 | 64 | 11,534,336 | 53.3 | 50.0 | 48.8 [46.8, 50.7] | 52.0 [48.0, 56.0] | 48.7 [46.4, 50.9] |
| natural task, curriculum, 512 pairs | 1,114,112 | 64 | 11,534,336 | 93.8 | 60.7 | 51.1 [49.9, 52.3] | 51.7 [49.1, 54.5] | 51.7 [50.4, 53.1] |
| text-hash labels on 512 natural conversations (control b) | 1,114,112 | 64 | 11,534,336 | 54.9 | 44.7 | 48.9 [46.3, 51.7] | - | 49.6 [47.7, 51.6] |

"train fit" is on (up to 256 of) the training pairs of the last stage, one wording each;
"validation" is `char_val` (200 pairs from other training-split conversations) or `nat_val`
(E2's 300 validation conversations, same word pool as training); "test" is `syn_char_n1` (400
pairs) or `nat_div` (1,072 conversations). For the shuffled and hash rows every column is scored
against those labels, so 50 is the expected test value by construction.

The natural-task run by stratum (test conversations):

| stratum | conversations / records | single-context accuracy % | within-pair % | AUROC x100 | says live: native side % | says live: replay side % |
|---|---|---|---|---|---|---|
| all | 1072 / 3216 | 51.1 [49.9, 52.3] | 51.7 [49.1, 54.5] | 51.7 [50.4, 53.1] | 65.1 | 63.0 |
| native side has MORE tokens | 444 / 1332 | 52.0 [50.0, 53.8] | 55.6 [51.4, 59.8] | 53.4 [51.2, 55.4] | 64.3 | 60.4 |
| same token count | 469 / 1407 | 50.7 [49.2, 52.3] | 49.4 [45.4, 53.7] | 51.0 [49.2, 52.9] | 66.1 | 64.6 |
| native side has FEWER tokens | 159 / 477 | 49.5 [46.2, 52.6] | 48.0 [40.5, 55.6] | 48.9 [45.2, 52.6] | 64.4 | 65.4 |
| trained wordings | 1072 / 2144 | 51.2 [50.0, 52.5] | 51.3 [48.6, 54.2] | 51.8 [50.5, 53.3] | 65.3 | 62.8 |
| held-out wordings | 1072 / 1072 | 50.7 [49.4, 52.1] | 52.7 [49.6, 55.8] | 51.4 [50.1, 52.9] | 64.8 | 63.4 |
| task families seen in training | 727 / 2181 | 51.5 [50.0, 53.0] | 53.4 [50.1, 56.9] | 52.2 [50.6, 54.0] | 64.8 | 61.9 |
| task families held out | 303 / 909 | 49.7 [47.7, 51.6] | 47.3 [42.5, 52.8] | 49.8 [47.8, 51.8] | 65.7 | 66.3 |

### 3. Accuracy against the number of rewired neurons (512 training pairs)

Positive control:

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| dense phase only (no selection) | 1,114,112 | 64 | 11,534,336 | 97.5 | 96.3 | 92.5 [90.7, 94.2] | 99.2 [98.3, 99.8] | 96.2 [95.0, 97.3] |
| selection, penalty 0.0001 | 45,289 | 64 | 2,983,752 | 97.9 | 97.2 | 95.5 [94.2, 96.9] | 97.5 [96.2, 98.7] | 96.2 [94.9, 97.4] |
| selection, penalty 0.0006 | 4,733 | 58 | 2,413,544 | 97.3 | 97.8 | 94.5 [93.0, 96.0] | 98.5 [97.5, 99.3] | 96.5 [95.4, 97.6] |
| selection, penalty 0.003 | 100 | 26 | 1,065,760 | 97.1 | 97.8 | 93.0 [91.3, 94.6] | 96.4 [95.0, 97.8] | 95.4 [94.0, 96.6] |
| selection, penalty 0.03 | 0 | 0 | 0 | 49.2 | 48.6 | 49.3 [48.8, 49.7] | 42.7 [40.1, 45.6] | 49.4 [49.3, 49.6] |
| selection, penalty 0.1 | 0 | 0 | 0 | 49.2 | 48.6 | 49.3 [48.8, 49.7] | 42.7 [40.1, 45.6] | 49.4 [49.3, 49.6] |

Natural task (curriculum):

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| dense phase only (no selection) | 1,114,112 | 64 | 11,534,336 | 93.8 | 60.7 | 51.1 [49.9, 52.3] | 51.7 [49.1, 54.5] | 51.7 [50.4, 53.1] |

Selection runs with the original's full 1,400 steps (gates fixed for the last 100), positive control:

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|


### 4. Accuracy against the number of training pairs

Positive control:

| training pairs, run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| 8 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 100.0 | 55.5 | 53.9 [52.8, 55.0] | 63.1 [59.5, 66.7] | 55.4 [54.3, 56.6] |
| 32 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 98.4 | 81.2 | 79.0 [76.6, 81.3] | 88.2 [85.8, 90.8] | 83.1 [80.7, 85.3] |
| 128 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 98.4 | 91.6 | 87.1 [85.0, 89.2] | 95.4 [93.6, 97.1] | 91.3 [89.5, 93.2] |
| 512 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 97.5 | 96.3 | 92.5 [90.7, 94.2] | 99.2 [98.3, 99.8] | 96.2 [95.0, 97.3] |
| 512 pairs, selection, penalty 0.0006 | 4,733 | 58 | 2,413,544 | 97.3 | 97.8 | 94.5 [93.0, 96.0] | 98.5 [97.5, 99.3] | 96.5 [95.4, 97.6] |

Natural task (curriculum; a run with N pairs has N/4 per stage):

| training pairs, run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| 8 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 100.0 | 50.7 | 51.0 [50.5, 51.5] | 55.6 [53.5, 57.6] | 51.9 [51.3, 52.4] |
| 32 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 100.0 | 52.9 | 52.0 [51.2, 52.9] | 54.3 [52.0, 56.8] | 52.1 [51.3, 52.9] |
| 128 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 98.4 | 55.5 | 50.2 [49.2, 51.2] | 53.0 [50.3, 55.7] | 50.7 [49.6, 51.9] |
| 512 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 93.8 | 60.7 | 51.1 [49.9, 52.3] | 51.7 [49.1, 54.5] | 51.7 [50.4, 53.1] |
| 2,048 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 51.0 | 50.4 | 50.4 [49.9, 50.9] | 50.0 [48.3, 51.7] | 50.1 [49.8, 50.4] |

### 5. Controls

**(a) Shuffled labels, (b) text-hash labels**: rows of the table in section 2 (dense phase) and,
after selection at penalty 6e-4:

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|


Justification of (b): the label is the parity of a salted SHA-1 of the conversation text, the
same for both members of a pair, so nothing generalises by construction; a linear probe on the
base model's residual stream at the answer position confirms it carries no such signal, while
the same probe reads the positive control and barely reads natural pairs:

| data | label | layer 16 | layer 32 | layer 48 | layer 64 |
|---|---|---|---|---|---|
| natural pairs (train 1,000 conversations, test 1,072) | which member is the non-canonical one (within-pair %) | 0.53 (60) | 0.52 (57) | 0.53 (60) | 0.51 (54) |
| natural pairs (train 1,000 conversations, test 1,072) | text-hash bit (control b) | 0.50 | 0.47 | 0.49 | 0.47 |
| positive control (train 1,000 pairs, test 400) | which member is the non-canonical one (within-pair %) | 0.80 (98) | 0.80 (97) | 0.75 (95) | 0.72 (91) |
| positive control (train 1,000 pairs, test 400) | text-hash bit (control b) | 0.44 | 0.51 | 0.49 | 0.51 |

(AUROC of an L2-regularised logistic regression fitted on training conversations and scored on
test conversations, question wording `replay_yn`, base model; in brackets the within-pair
accuracy in %. These reproduce E5: 0.52 for natural pairs, 0.76 for the character control.)

**(c) Positive control**: sections 2 to 4.

**(d) Are the selected neurons special?** The 100 neurons of `q38_char_n512_sel_l3e-3_s0` against other neuron
sets of the same size, each trained from zero (no dense phase, gates fixed on, no penalty) on
the same 512 pairs for 750 steps (= dense + selection steps), learning rate 3e-3:

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| selected by the two-phase recipe (penalty 3e-3) | 100 | 26 | 1,065,760 | 97.1 | 97.8 | 93.0 [91.3, 94.6] | 96.4 [95.0, 97.8] | 95.4 [94.0, 96.6] |

**(e) Generalisation of the 100-neuron positive-control detector** (`q38_char_n512_sel_l3e-3_s0`; first side =
the non-canonical / native member, labelled "live"):

| evaluation set | pairs / records | single-context accuracy % | within-pair % | AUROC x100 | says live: first side % | says live: second side % |
|---|---|---|---|---|---|---|
| one assistant word as single characters (the trained cue), E2 test conversations | 400 / 1200 | 93.0 [91.3, 94.6] | 96.4 [95.0, 97.8] | 95.4 [94.0, 96.6] | 90.3 | 4.3 |

E7's re-tokenised replays of the 1,072 divergent test conversations:

(not run)

### 6. What the rewired neurons do (`q38_char_n512_sel_l3e-3_s0`, 100 neurons)

(interpretation not run)
