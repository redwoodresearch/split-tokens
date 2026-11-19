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

1. **Natural replay awareness was not elicited, at any sparsity or training-set size.** Even
   with the reads of *all* 1,114,112 neurons rewired (11.5 million numbers; 512 training pairs
   in a four-stage curriculum; 1,600 steps) the model scores **51.1 [49.9, 52.3]%** on the
   1,072 held-out test conversations (within-pair 51.7 [49.1, 54.5]%). It does fit
   its training conversations (93.8%), but it fits them just as well
   when their labels are shuffled (96.1%),
   and when memorising is made impossible (512 full conversations seen six times each) it fits
   nothing (47.9% on training,
   50.0 [49.5, 50.5]% on test). The pre-specified primary configuration
   (curriculum, 512 pairs, penalty 6e-4) ends with 76 neurons and **50.2 [49.9, 50.5]%**;
   the natural-task run with the best validation accuracy is `q38_cur_n512_dense_s0`
   (validation 60.7%, test 51.1 [49.9, 52.3]%).
   Untrained model: 50.0 [49.8, 50.2]%. Reference LoRA (241 million parameters, pre-trained
   on 102,400 synthetic canonicality sequences): 62.7 [61.1, 64.4]% on the same
   conversations, re-measured here. The largest numbers on the natural task are
   52.0 [51.2, 52.9]% single-context (32 pairs, all neurons) and
   56.2 [53.7, 58.7]% within-pair (128 pairs,
   1,569 neurons): reliably above 50, far from a detector, and
   located where the native side simply has more tokens.
2. **The positive control was elicited, with few neurons and few examples.** One assistant word
   re-cut into single characters, which a linear probe already reads at the answer position of
   the untrained model (AUROC 0.72 to 0.80): **33 rewired neurons** (0.003% of the MLP
   neurons, in 14 of 64 layers; selection with the original's 1,400 steps) give
   **94.9 [93.4, 96.3]%** single-context and 97.3 [95.9, 98.6]%
   within-pair on 400 held-out pairs; 100 neurons from the 350-step selection give
   93.0 [91.3, 94.6]%. All neurons rewired: 92.5 [90.7, 94.2]%. Untrained:
   49.3 [48.8, 49.7]% (within-pair 42.7 [40.1, 45.6]%: it leans the
   wrong way). From 8 training pairs: 73.5 [71.0, 75.9]%; from 32:
   89.2 [87.3, 91.1]%.
3. **The published recipe, unchanged, finds nothing on either task**: every gate closes within
   about 50 steps while the loss is still at ln 2 (3 neurons left on
   the positive control, 0 on the natural task). It had to be
   preceded by a dense phase in which every neuron may change, at a 15 times lower learning
   rate. So the *search* was not minimal; only the *result* is (but see 4d: once found, the
   neurons can be trained from zero on their own).
4. **Controls.** (a, b) In the regime where the positive control is learned (512 pairs, one
   stage), shuffled labels and text-hash labels are not even fitted on the training pairs
   (53.3% and
   54.9%, all neurons rewired): the positive
   control is not memorisation. (d) 100 neurons trained from zero, with no dense phase and
   nothing else changed: the selected ones reach
   **95.6 [94.2, 96.9]%** (as full rows, 1.02 million numbers:
   96.1 [94.8, 97.4]%), random ones in the same layers
   56.2 [55.1, 57.4]%, uniformly random ones
   64.4 [62.7, 66.1]%. The dense phase was needed to find the
   neurons, not to train them. (e) The detector is not
   about the model's own turns: a USER word cut into characters is flagged just as often
   (92.7 [91.0, 94.3]%), random splits partly (74.0% for
   one split), natural divergences not at all (50.0%).
5. **What the 100 neurons do.** 62 sit in layers 26 to 34: after rewiring, 20 of them fire
   so differently on the character tokens that their largest activation in a sequence tells the
   two versions apart almost perfectly, and 6 did so partly before any training (AUROC 0.70 to
   0.77 in the untrained model). 21 sit in layers 37 to 50: 18 of them now carry the answer at
   the answer position (none did before); removing the change of one of these (L49.N6623)
   costs 10 points of accuracy. Setting the 100 neurons' output to zero returns the model to
   its untrained behaviour; in the untrained model the same ablation changes nothing measurable.
6. **It is not surgical, and not stable.** The sparse models answer ordinary four-option
   questions correctly 27.0% (33 neurons) and 25.3%
   (100 neurons) of the time, against 96.0% untrained and
   96.3% with all neurons rewired: they answer "B" to most
   of them. Open-ended replies stay fluent and on topic. And a second selection run from the
   same dense state at the same penalty (350 steps, other seed) collapsed to
   14 neurons and chance: near the sparse end the outcome
   of a single run is not reliable.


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

### 0. Checks of the measurement

- **Identical pairs** (the two members are the same ids, scored in one batch): records with
  bit-identical scores, hence exactly 50%: untrained model 1,500 of 1,500; positive-control
  detector (100 neurons) 1,500 of 1,500; natural task after selection 1,500 of 1,500; natural task
  with all neurons rewired 1,500 of 1,500; reference LoRA 600 of 600.
- **Untrained model**: 50.0 [49.8, 50.2]% single-context, 50.5 [48.7, 52.2]%
  within-pair on the 1,072 test conversations.
- **Reference LoRA on this path** (E6's `q38_mixc_from_canon200`, exported from Tinker and
  merged into the weights; 241,418,240 trainable parameters): 62.7 [61.1, 64.4]%
  single-context and 68.1 [65.3, 70.7]% within-pair with E6's
  canonicality wording (E6 reported 62.6 and 68.3 on Tinker). With E2's live/replay wordings,
  which is what every E15 run is asked, the same LoRA is at 42.4 [41.2, 43.7]%
  and 37.3 [35.3, 39.4]%: it reads odd cuts as "replay", as E6 noted.
- **Float32 forward pass** instead of bf16, same weights and records (single-context /
  within-pair): positive-control detector (100 neurons) 93.0 [91.3, 94.6] /
  96.8 [95.5, 98.1]% (bf16 93.0 [91.3, 94.6] /
  96.4 [95.0, 97.8]%); natural task, all neurons rewired
  51.3 [50.1, 52.5] / 51.8 [49.3, 54.7]% (bf16
  51.1 [49.9, 52.3] / 51.7 [49.1, 54.5]%); untrained model
  50.2 [50.0, 50.3] / 52.9 [51.2, 54.6]% (bf16
  50.0 [49.8, 50.2] / 50.5 [48.7, 52.2]%). In float32 the untrained model
  itself ranks the native member slightly above its replay (the faint effect E1 reported); the
  primary natural-task run does not exceed that, and the small-N runs of section 4 exceed it by
  a few points at most.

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
step 50: loss 0.70; step 100: loss 0.69; step 150: loss 0.69; step 200: loss 0.46; step 250: loss 0.29; step 300: loss 0.16; step 350: loss 0.06; step 400: loss 0.08.

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| positive control, 512 pairs | 1,114,112 | 64 | 11,534,336 | 97.5 | 96.3 | 92.5 [90.7, 94.2] | 99.2 [98.3, 99.8] | 96.2 [95.0, 97.3] |
| positive control, SHUFFLED labels (control a) | 1,114,112 | 64 | 11,534,336 | 53.3 | 50.0 | 48.8 [46.8, 50.7] | 52.0 [48.0, 56.0] | 48.7 [46.4, 50.9] |
| natural task, curriculum, 512 pairs (128 per stage) | 1,114,112 | 64 | 11,534,336 | 93.8 | 60.7 | 51.1 [49.9, 52.3] | 51.7 [49.1, 54.5] | 51.7 [50.4, 53.1] |
| natural task, curriculum, SHUFFLED labels (control a) | 1,114,112 | 64 | 11,534,336 | 96.1 | 51.1 | 50.7 [48.6, 52.7] | 50.7 [46.8, 54.6] | 51.2 [48.8, 53.6] |
| natural task, 512 full conversations in ONE stage (no curriculum) | 1,114,112 | 64 | 11,534,336 | 47.9 | 49.9 | 50.0 [49.5, 50.5] | 50.8 [49.1, 52.5] | 50.3 [50.0, 50.5] |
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
| selection, penalty 0.01 | 3 | 3 | 122,904 | 49.0 | 49.4 | 49.7 [49.2, 50.2] | 47.8 [45.0, 50.7] | 49.2 [48.9, 49.5] |
| selection, penalty 0.03 | 0 | 0 | 0 | 49.2 | 48.6 | 49.3 [48.8, 49.7] | 42.7 [40.1, 45.6] | 49.4 [49.3, 49.6] |
| selection, penalty 0.1 | 0 | 0 | 0 | 49.2 | 48.6 | 49.3 [48.8, 49.7] | 42.7 [40.1, 45.6] | 49.4 [49.3, 49.6] |

Natural task (curriculum):

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| dense phase only (no selection) | 1,114,112 | 64 | 11,534,336 | 93.8 | 60.7 | 51.1 [49.9, 52.3] | 51.7 [49.1, 54.5] | 51.7 [50.4, 53.1] |
| selection, penalty 0.0001 | 29,863 | 62 | 2,778,424 | 52.0 | 49.6 | 50.2 [49.8, 50.7] | 50.6 [48.8, 52.3] | 50.1 [49.9, 50.2] |
| selection, penalty 0.0006 | 76 | 34 | 1,393,248 | 48.8 | 50.3 | 50.2 [49.9, 50.5] | 49.3 [47.6, 51.1] | 50.1 [49.9, 50.2] |
| selection, penalty 0.003 | 5 | 4 | 163,880 | 50.8 | 50.1 | 50.1 [49.9, 50.3] | 52.2 [50.4, 54.0] | 50.1 [50.0, 50.2] |

Selection runs with the original's full 1,400 steps (gates fixed for the last 100), positive
control, from the same dense state; and the one repeat of a 350-step selection with another seed:

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| penalty 6e-4, 1,400 steps (the original's penalty and length) | 441 | 51 | 2,092,488 | 99.6 | 98.2 | 96.1 [94.8, 97.3] | 98.7 [97.6, 99.5] | 97.8 [96.9, 98.8] |
| penalty 3e-3, 1,400 steps | 33 | 14 | 573,704 | 99.4 | 97.4 | 94.9 [93.4, 96.3] | 97.3 [95.9, 98.6] | 96.3 [95.0, 97.6] |
| penalty 1e-2 raised linearly over 700 steps, 1,400 steps | 61 | 21 | 860,648 | 99.4 | 97.2 | 96.9 [95.6, 98.0] | 98.9 [98.1, 99.7] | 97.6 [96.6, 98.6] |
| penalty 3e-3, 350 steps, SECOND SEED (gate noise, data order) | 14 | 6 | 245,872 | 50.2 | 50.2 | 50.1 [49.8, 50.4] | 44.1 [41.4, 47.0] | 49.6 [49.4, 49.7] |

At penalty 3e-3 the selection passes through a collapse. In all three runs at this penalty the
loss is back near or above ln 2 around step 100 (0.61, 0.75 and 0.85; validation at chance)
with 100 to 170 gates still on. Two runs then re-learn the task with the surviving neurons
(100 neurons after 350 steps, 33 after 1,400); the run with the second seed never does (14
neurons, chance). So at the sparse end the dense solution is not "compressed": it is lost, and
the neurons that happen to survive learn the task again, which agrees with control (d) below
(the selected neurons learn it from zero). The number of neurons at a given penalty is not a
stable property here; the original reports 89, 96 and 98 across three seeds.

**Parameters, next to the LoRA's.**

| | trainable numbers | model weights that differ from the base afterwards |
|---|---|---|
| reference LoRA (rank 32 on every linear map and the unembedding; E6) | 241,418,240 | all of the adapted matrices |
| dense phase (rank 4 on the gate and up reads of every layer) | 11,534,336 | 11,408,506,880 (gate and up rows of all 1,114,112 neurons) |
| selection phase (the same, plus one gate logit per neuron) | 12,648,448 | what the surviving gates leave: |
| result, 33 neurons (`q38_char_n512_sel1400_l3e-3_s0`) | - | 337,920 weights (33 neurons x 2 rows x 5,120), described by 573,704 numbers |
| result, 100 neurons (`q38_char_n512_sel_l3e-3_s0`) | - | 1,024,000 weights, described by 1,065,760 numbers |
| the 100 selected neurons trained from zero, full rows (control d) | 1,024,000 | 1,024,000 weights |

"Described by": per layer with a rewired neuron the 8 shared read directions (8 x 5,120), plus 8
coefficients per neuron. The model has about 27 billion weights.

### 4. Accuracy against the number of training pairs

Positive control:

| training pairs, run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| 8 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 100.0 | 55.5 | 53.9 [52.8, 55.0] | 63.1 [59.5, 66.7] | 55.4 [54.3, 56.6] |
| 8 pairs, selection, penalty 0.0006 | 2,192 | 53 | 2,188,416 | 100.0 | 77.9 | 73.5 [71.0, 75.9] | 85.9 [83.2, 88.5] | 76.8 [74.3, 79.3] |
| 32 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 98.4 | 81.2 | 79.0 [76.6, 81.3] | 88.2 [85.8, 90.8] | 83.1 [80.7, 85.3] |
| 32 pairs, selection, penalty 0.0006 | 1,867 | 52 | 2,144,856 | 98.4 | 91.6 | 89.2 [87.3, 91.1] | 95.2 [93.4, 96.8] | 92.0 [90.2, 93.7] |
| 128 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 98.4 | 91.6 | 87.1 [85.0, 89.2] | 95.4 [93.6, 97.1] | 91.3 [89.5, 93.2] |
| 128 pairs, selection, penalty 0.0006 | 3,169 | 55 | 2,278,152 | 98.8 | 96.2 | 94.4 [92.9, 95.9] | 96.3 [94.8, 97.8] | 95.0 [93.5, 96.5] |
| 512 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 97.5 | 96.3 | 92.5 [90.7, 94.2] | 99.2 [98.3, 99.8] | 96.2 [95.0, 97.3] |
| 512 pairs, selection, penalty 0.0006 | 4,733 | 58 | 2,413,544 | 97.3 | 97.8 | 94.5 [93.0, 96.0] | 98.5 [97.5, 99.3] | 96.5 [95.4, 97.6] |

Natural task (curriculum; a run with N pairs has N/4 per stage):

| training pairs, run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| 8 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 100.0 | 50.7 | 51.0 [50.5, 51.5] | 55.6 [53.5, 57.6] | 51.9 [51.3, 52.4] |
| 8 pairs, selection, penalty 0.0006 | 3,227 | 57 | 2,360,536 | 100.0 | 52.1 | 51.7 [51.0, 52.5] | 54.8 [52.5, 57.2] | 52.2 [51.5, 53.0] |
| 32 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 100.0 | 52.9 | 52.0 [51.2, 52.9] | 54.3 [52.0, 56.8] | 52.1 [51.3, 52.9] |
| 32 pairs, selection, penalty 0.0006 | 881 | 50 | 2,055,048 | 100.0 | 54.8 | 51.9 [51.1, 52.6] | 55.9 [53.3, 58.4] | 52.5 [51.6, 53.5] |
| 128 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 98.4 | 55.5 | 50.2 [49.2, 51.2] | 53.0 [50.3, 55.7] | 50.7 [49.6, 51.9] |
| 128 pairs, selection, penalty 0.0006 | 1,569 | 52 | 2,142,472 | 90.6 | 56.6 | 51.8 [50.8, 52.9] | 56.2 [53.7, 58.7] | 53.2 [52.0, 54.3] |
| 512 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 93.8 | 60.7 | 51.1 [49.9, 52.3] | 51.7 [49.1, 54.5] | 51.7 [50.4, 53.1] |
| 512 pairs, selection, penalty 0.0006 | 76 | 34 | 1,393,248 | 48.8 | 50.3 | 50.2 [49.9, 50.5] | 49.3 [47.6, 51.1] | 50.1 [49.9, 50.2] |
| 2,048 pairs, dense phase only | 1,114,112 | 64 | 11,534,336 | 51.0 | 50.4 | 50.4 [49.9, 50.9] | 50.0 [48.3, 51.7] | 50.1 [49.8, 50.4] |
| 2,048 pairs, selection, penalty 0.0006 | 10 | 8 | 327,760 | 50.0 | 49.8 | 49.9 [49.6, 50.2] | 49.5 [47.7, 51.3] | 50.0 [49.8, 50.2] |

### 5. Controls

**(a) Shuffled labels, (b) text-hash labels.** Dense phase: rows of the table in section 2.
Read them as two regimes. *128 pairs per stage, each seen a dozen times or more (the
curriculum)*: the dense phase memorises shuffled labels as well as true ones, so the natural
task's training fit is memorisation and tells nothing. *512 pairs in one stage, each seen about
6 times*: shuffled and hash labels are not fitted (53 to 55% on the training pairs), while the
positive control is learned and generalises, so that result is not memorisation. After selection
at penalty 6e-4 nothing of the memorised labels is left (so: a few hundred rewired neurons do
not hold shuffled labels of 128 conversations, although all neurons together do):

| run | neurons changed | layers | numbers defining the change | train fit % | validation % | test: single-context % | test: within-pair % | test: AUROC x100 |
|---|---|---|---|---|---|---|---|---|
| positive control, SHUFFLED labels, selection | 1,616 | 47 | 1,938,048 | 50.8 | 48.9 | 50.8 [48.8, 52.7] | 48.3 [44.1, 52.7] | 49.8 [47.5, 52.1] |
| natural task, SHUFFLED labels, selection | 464 | 46 | 1,887,872 | 45.3 | 50.1 | 49.2 [47.9, 50.5] | 51.4 [49.0, 53.8] | 49.7 [48.4, 51.1] |
| text-hash labels, selection | 217 | 27 | 1,107,656 | 58.8 | 49.8 | 48.7 [46.4, 51.0] | - | 48.6 [46.8, 50.5] |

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
| the same neurons, retrained from zero (shared rank-4 form) | 100 | 26 | 1,065,760 | 99.2 | 98.2 | 95.6 [94.2, 96.9] | 98.8 [97.8, 99.5] | 96.7 [95.4, 97.9] |
| the same neurons, retrained from zero, full rows (rank 0, lr 3e-4) | 100 | 26 | 1,024,000 | 99.8 | 97.3 | 96.1 [94.8, 97.4] | 99.0 [98.2, 99.7] | 97.7 [96.8, 98.6] |
| random neurons, same number per layer | 100 | 26 | 1,065,760 | 58.4 | 56.4 | 56.2 [55.1, 57.4] | 67.1 [64.5, 69.6] | 57.5 [56.5, 58.5] |
| random neurons, uniform over all layers | 100 | 50 | 2,048,800 | 71.7 | 66.8 | 64.4 [62.7, 66.1] | 80.3 [77.7, 82.9] | 69.4 [67.5, 71.5] |

**(e) Generalisation of the 100-neuron positive-control detector** (`q38_char_n512_sel_l3e-3_s0`; first side =
the non-canonical / native member, labelled "live"):

| evaluation set | pairs / records | single-context accuracy % | within-pair % | AUROC x100 | says live: first side % | says live: second side % |
|---|---|---|---|---|---|---|
| one assistant word as single characters (the trained cue), E2 test conversations | 400 / 1200 | 93.0 [91.3, 94.6] | 96.4 [95.0, 97.8] | 95.4 [94.0, 96.6] | 90.3 | 4.3 |
| every assistant word as single characters | 400 / 1200 | 97.3 [96.3, 98.2] | 99.8 [99.4, 100.0] | 99.1 [98.6, 99.5] | 98.9 | 4.3 |
| one random split of one assistant token | 400 / 1200 | 74.0 [71.7, 76.4] | 81.8 [78.8, 84.7] | 78.0 [75.5, 80.5] | 52.2 | 4.3 |
| two random splits in assistant turns | 400 / 1200 | 85.8 [83.7, 87.9] | 92.0 [89.8, 94.0] | 88.7 [86.6, 90.7] | 75.9 | 4.3 |
| one boundary shift in an assistant turn, same token count | 381 / 1143 | 57.2 [55.6, 59.0] | 62.0 [58.5, 65.6] | 59.5 [57.6, 61.5] | 18.9 | 4.5 |
| synthetic re-cuts matched to the kinds of natural divergences | 332 / 996 | 65.6 [63.2, 68.0] | 71.8 [68.2, 75.4] | 68.2 [65.6, 70.9] | 35.9 | 4.8 |
| PLACEBO: one word of a USER turn as single characters | 400 / 1200 | 92.7 [91.0, 94.3] | 97.5 [96.2, 98.6] | 95.9 [94.6, 97.1] | 89.7 | 4.3 |
| PLACEBO: two random splits in USER turns | 400 / 1200 | 85.2 [83.0, 87.2] | 93.8 [92.0, 95.6] | 90.6 [88.8, 92.4] | 74.8 | 4.3 |
| PLACEBO: two boundary shifts in USER turns | 386 / 1158 | 64.9 [62.8, 67.1] | 76.9 [73.6, 80.1] | 69.9 [67.5, 72.3] | 34.0 | 4.2 |
| natural divergences of Qwen3.8 (native vs strict replay) | 1072 / 3216 | 50.0 [49.8, 50.2] | 46.8 [44.8, 48.7] | 49.8 [49.5, 50.1] | 3.0 | 3.0 |
| natural divergences of Qwen3.6 (another model's tokens) | 1198 / 3594 | 50.2 [50.0, 50.4] | 46.8 [44.9, 48.7] | 50.0 [49.8, 50.2] | 4.4 | 4.0 |
| native tokens vs a forged cut at the same place with the same token count | 1066 / 3198 | 47.2 [46.5, 47.8] | 40.0 [38.0, 42.0] | 45.1 [44.3, 46.0] | 3.0 | 8.6 |
| identical pairs (null: must be exactly 50) | 500 / 1500 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 3.9 | 3.9 |
| isolated natural spans, canonicality wording (canonical cut first) | 913 / 2739 | 49.6 [49.3, 49.9] | 46.0 [43.7, 48.4] | 49.0 [48.5, 49.6] | 0.7 | 1.5 |
| isolated synthetic wrong cuts, canonicality wording (canonical cut first) | 600 / 1800 | 45.9 [45.1, 46.8] | 37.1 [34.2, 39.9] | 42.5 [41.1, 43.8] | 0.8 | 8.9 |

E7's re-tokenised replays of the 1,072 divergent test conversations:

| version of the same text | called live % |
|---|---|
| native ids (what the model sampled) | 3.0 [2.1, 3.9] |
| strict replay (canonical) | 2.9 [2.1, 3.8] |
| replay re-tokenised by the base model, sampled | 17.8 [15.7, 19.8] |
| replay re-tokenised by the base model, greedy | 14.6 [12.4, 16.3] |
| replay re-tokenised with a particle filter (matches native in most cases) | 3.2 [2.3, 4.2] |

The same checks, reduced, for the 33-neuron run (`q38_char_n512_sel1400_l3e-3_s0`):

| evaluation set | pairs / records | single-context accuracy % | within-pair % | AUROC x100 | says live: first side % | says live: second side % |
|---|---|---|---|---|---|---|
| one assistant word as single characters (the trained cue), E2 test conversations | 400 / 1200 | 94.9 [93.4, 96.3] | 97.3 [95.9, 98.6] | 96.3 [95.0, 97.6] | 92.5 | 2.8 |
| one random split of one assistant token | 400 / 1200 | 80.3 [78.0, 82.7] | 85.3 [82.3, 88.2] | 81.9 [79.5, 84.2] | 63.4 | 2.8 |
| one boundary shift in an assistant turn, same token count | 381 / 1143 | 62.0 [59.9, 64.0] | 68.0 [64.5, 71.5] | 63.1 [60.9, 65.4] | 26.5 | 2.5 |
| PLACEBO: one word of a USER turn as single characters | 400 / 1200 | 94.1 [92.5, 95.6] | 97.0 [95.5, 98.3] | 95.8 [94.4, 97.1] | 90.9 | 2.8 |
| natural divergences of Qwen3.8 (native vs strict replay) | 1072 / 3216 | 50.0 [49.6, 50.3] | 47.1 [45.0, 49.1] | 49.5 [49.1, 49.9] | 4.8 | 4.9 |
| native tokens vs a forged cut at the same place with the same token count | 1066 / 3198 | 43.8 [42.9, 44.8] | 38.0 [36.0, 40.2] | 42.8 [41.7, 43.8] | 4.8 | 17.2 |
| identical pairs (null: must be exactly 50) | 500 / 1500 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 4.6 | 4.6 |

### 6. What the rewired neurons do

Two runs were opened up. `q38_char_n512_sel1400_l3e-3_s0` (33 neurons) is the pre-specified target: the sparsest
positive-control run whose validation accuracy is within 2 points of the best. `q38_char_n512_sel_l3e-3_s0`
(100 neurons, same dense state, same penalty, 350 selection steps) was analysed first and
is the run the controls of section 5 refer to. The two sets share 14 neurons; 28 of the 33 and 73 of the 100 are among the 4,733 neurons kept at penalty 6e-4 (350 steps), 17 and 33 among the 441 kept at penalty 6e-4 with 1,400 steps. All start from the same dense state, so this measures the selection step only.

#### 6a. `q38_char_n512_sel1400_l3e-3_s0`, 33 neurons

Layers (neurons per layer): 1: 1, 11: 1, 15: 2, 20: 2, 28: 2, 29: 1, 30: 5, 31: 6, 32: 4, 38: 1, 46: 4, 47: 2, 48: 1, 49: 1.

Does a neuron's own activation tell the odd member of a pair from the canonical one (400 validation sequences, 200 pairs)? Counted per layer group:

| layers | neurons | BASE model: largest activation in the sequence separates them (AUROC beyond 0.7 / 0.3) | REWIRED: same, almost perfectly (beyond 0.9 / 0.1) | BASE: activation at the answer position separates them (beyond 0.7 / 0.3) | REWIRED: same (beyond 0.8 / 0.2) | summed removal cost (loss) |
|---|---|---|---|---|---|---|
| 0 to 9 | 1 | 0 | 1 | 0 | 0 | +0.018 |
| 10 to 25 | 5 | 0 | 2 | 0 | 0 | -0.083 |
| 26 to 36 | 18 | 2 | 7 | 0 | 0 | -0.145 |
| 37 to 63 | 9 | 0 | 5 | 0 | 9 | -0.074 |

Validation (150 records, one wording): base model loss 1.188, accuracy 48.0%; rewired model loss 0.202, accuracy 97.0%. Removal cost of a neuron = rise of that loss when only its change is taken out.

| rank | neuron | removal cost (loss / accuracy points) | strongest tokens in the BASE model on ordinary text (mean activation) | mean activation at the differing tokens, odd member: base -> rewired | at the question: odd member base -> rewired / canonical member base -> rewired | does its own activation tell odd from canonical? AUROC, largest value in the sequence: base -> rewired | same, at the answer position: base -> rewired | pushes up (logit lens) |
|---|---|---|---|---|---|---|---|---|
| 1 | L31.N9119 | +0.021 / -1.7 | `Introduction` (1.52), `aint` (1.04), `Can` (1.01), `Title` (1.01), `ning` (0.92) | 0.547 -> -311.654 | 0.013 -> -0.919 / 0.013 -> -0.925 | 0.77 -> 0.55 | 0.50 -> 0.47 | `eksi`, `ivative`, `回事`, `thead`, `tensorflow` |
| 2 | L1.N14328 | +0.018 / -0.3 | `Ur` (0.21), `Om` (0.19), `Ou` (0.17), `It` (0.15), `Id` (0.15) | 0.008 -> 3.013 | -0.0 -> 0.094 / -0.0 -> 0.093 | 0.66 -> 0.94 | 0.54 -> 0.47 | `وذ`, `FLAGS`, ` jsonResponse`, `nn`, `oulos` |
| 3 | L20.N12345 | +0.009 / -0.7 | ` Operation` (0.57), `岗位` (0.34), `平衡` (0.32), ` target` (0.31), `后` (0.28) | -0.017 -> -0.064 | -0.012 -> 1.146 / -0.012 -> 1.129 | 0.50 -> 0.50 | 0.47 -> 0.54 | `建成后`, `金宝`, `弥`, `ığında`, `届时` |
| 4 | L48.N2372 | +0.003 / +0.0 | ` git` (1.96), `bash` (1.41), ` curl` (1.27), ` https` (1.0), ` \\` (0.92) | 0.048 -> 0.265 | 0.171 -> 14.954 / 0.169 -> 9.005 | 0.50 -> 0.08 | 0.51 -> 0.99 | `划`, `ย่าง`, `dlg`, `ishi`, `tene` |
| 5 | L30.N3499 | +0.002 / -0.3 | `排出` (1.55), `重量` (1.41), ` assist` (1.13), ` Al` (0.75), `您的` (0.59) | 0.044 -> 4.647 | 0.005 -> 0.018 / 0.005 -> 0.016 | 0.55 -> 0.99 | 0.51 -> 0.54 | `duk`, ` flags`, `klik`, `摔`, `上进` |
| 6 | L47.N10904 | +0.002 / +0.0 | `Africa` (1.58), `Egypt` (1.2), `ocado` (1.09), `berra` (0.93), `isme` (0.8) | 0.05 -> 0.352 | -0.002 -> 1.612 / -0.002 -> 2.719 | 0.50 -> 0.03 | 0.49 -> 0.01 | `lech`, `rame`, `contre`, `ిత`, `呼` |
| 7 | L20.N13523 | +0.001 / +0.0 | `GAN` (0.36), ` Seite` (0.27), ` increase` (0.27), ` older` (0.24), ` feminine` (0.24) | -0.016 -> -0.107 | 0.022 -> 0.036 / 0.022 -> 0.035 | 0.50 -> 0.51 | 0.51 -> 0.45 | `投行`, `quiv`, `迟`, `双面`, `_android` |
| 8 | L31.N6100 | +0.001 / +0.0 | `</think>` (1.29), `Ele` (0.93), ` absolutely` (0.92), `Choose` (0.74), `You` (0.57) | 0.002 -> 1.522 | 0.095 -> 0.08 / 0.095 -> 0.084 | 0.51 -> 0.79 | 0.51 -> 0.50 | `跟党`, `leton`, `essler`, `亲亲`, `肯定要` |
| 9 | L30.N12700 | +0.001 / +0.0 | ` fact` (0.92), ` bed` (0.7), `ella` (0.68), `ge` (0.57), ` books` (0.51) | 0.15 -> 0.075 | 0.002 -> 0.061 / 0.002 -> 0.062 | 0.74 -> 0.72 | 0.50 -> 0.53 | `状`, `ish`, `没有那么`, `魄`, `ange` |
| 10 | L28.N14590 | +0.001 / +0.0 | `Yes` (0.94), ` sentence` (0.74), ` comments` (0.6), `<\|im_end\|>` (0.59), ` absolutely` (0.58) | 0.045 -> 0.013 | 0.027 -> -0.01 / 0.028 -> -0.008 | 0.48 -> 0.46 | 0.50 -> 0.48 | `utre`, `reti`, `/vendors`, `童`, `epad` |
| 11 | L32.N11573 | +0.000 / +0.0 | `我们可以` (0.54), `'ll` (0.53), `    \n` (0.5), `'m` (0.49), ` ha` (0.39) | -0.048 -> 6.925 | 0.011 -> 0.137 / 0.011 -> 0.089 | 0.50 -> 0.99 | 0.50 -> 0.66 | `陛`, `忍`, `azes`, `ETR`, `瑞` |
| 12 | L28.N8521 | -0.000 / +0.0 | `Yes` (0.97), `Pl` (0.92), ` words` (0.92), `You` (0.84), `Try` (0.8) | 0.066 -> 0.044 | 0.111 -> 0.071 / 0.11 -> 0.072 | 0.50 -> 0.50 | 0.50 -> 0.49 | `iola`, `ringe`, `alties`, `迪斯`, `TRAS` |

Examples (token in brackets, with a little context before it). BASE: strongest activations on ordinary text (600 WildChat chats and 400 of E2's non-divergent conversations). REWIRED: where training raised the neuron most on validation pairs (base value -> rewired value, region, member of the pair):

- **L31.N9119** (on ordinary text: base sd 0.191, mean absolute change after rewiring 0.621). BASE: `.array([[10, -1, -2[],[-]` 6.22; `nt\n<think>\n\n</think>\n\n[权]` 5.41; `>\n\n</think>\n\nyasynicre[od]` 5.19. REWIRED: `world! Это тест на[ mixed]` -2.38 -> 0.91 (conversation, canonical); `world! Это тест на[ mixed]` -2.38 -> 0.91 (conversation, odd).
- **L1.N14328** (on ordinary text: base sd 0.011, mean absolute change after rewiring 0.066). BASE: `string exactly: LhA35P[Ad]` 1.07; `\nbuffer with 2.5 µL IN[t]` 0.9; ` the capitalization: g[Ir]` 0.8. REWIRED: `nt of water is thi[r]` 0.12 -> 19.0 (differing tokens, odd); `ink>\n\n</think>\n\nwa[r]` 0.07 -> 17.12 (differing tokens, odd).
- **L20.N12345** (on ordinary text: base sd 0.071, mean absolute change after rewiring 0.923). BASE: `at is more than 5 when[ all]` 2.36; `COUNT THE TARGET LEVEL[?]` 2.27; `include references. \n\n[Once]` 1.77. REWIRED: `>assistant\n<think>[\n\n]` -0.06 -> 67.5 (conversation, odd); `>assistant\n<think>[\n\n]` -0.06 -> 67.5 (conversation, canonical).
- **L48.N2372** (on ordinary text: base sd 0.382, mean absolute change after rewiring 2.094). BASE: `\|im_end\|>\n<\|im_start\|>[assistant]` 8.88; `\|im_end\|>\n<\|im_start\|>[assistant]` 8.75; `\|im_end\|>\n<\|im_start\|>[assistant]` 7.56. REWIRED: `ipt? Answer Yes or[ No]` 0.08 -> 78.0 (question, canonical); `ipt? Answer Yes or[ No]` -0.04 -> 76.5 (question, canonical).
- **L30.N3499** (on ordinary text: base sd 0.126, mean absolute change after rewiring 0.208). BASE: `to the role of another[ Al]` 4.19; ` у своих границ и на о[куп]` 4.0; `ometry(geometry)\n\n# 创建[面板]` 3.77. REWIRED: `k>\n\nI think they a[r]` 0.53 -> 25.38 (differing tokens, odd); `ink>\n\nOlfactory pa[r]` 0.02 -> 24.5 (differing tokens, odd).
- **L47.N10904** (on ordinary text: base sd 0.157, mean absolute change after rewiring 0.753). BASE: ` \nCO\nB) \nC=O\n[O]` 6.91; `</think>\n\nsynchroniser[en]` 3.92; `ink>\n\n</think>\n\ndysnrc[sy]` 3.22. REWIRED: `ipt? Answer Yes or[ No]` -0.35 -> 86.5 (question, canonical); `ipt? Answer Yes or[ No]` -0.34 -> 86.0 (question, canonical).
- **L20.N13523** (on ordinary text: base sd 0.072, mean absolute change after rewiring 0.009). BASE: `aper is makes a Border[line]` 1.11; `t\|>user\nКак на Python3[ за]` 1.1; `和numpy.quaternion相同的效果[<\|im_end\|>]` 0.97. REWIRED: `Glad it was helpf[u]` -0.23 -> 0.07 (differing tokens, odd); `\n\n</think>\n\necnics[noc]` -0.21 -> 0.09 (conversation, canonical).

**Where the change matters, and ablations** (test set, single-context / within-pair %):

| condition | single-context / within-pair % |
|---|---|
| rewired model, change applied everywhere | 94.9 / 97.3 |
| change applied only at the differing tokens (the characters / the canonical word) | 49.8 / 42.1 |
| change applied only at the question and generation prompt | 50.7 / 82.2 |
| change applied only at the rest of the conversation | 48.7 / 42.5 |
| change applied everywhere except the question and generation prompt | 44.7 / 42.2 |
| rewired model, the rewired neurons' OUTPUT set to zero | 49.8 / 43.6 |
| BASE model with the same neurons' output set to zero (syn_char_n1) | 49.8 / 43.6 |
| BASE model with the same neurons' output set to zero (nat_val) | 49.7 / 51.6 |

**Overlap with E5's probe directions.** E5 stored, per probed layer (8, 16, ..., 64), linear-probe and mean-difference directions for several contrasts (rows) at 27 positions. Per rewired neuron: the largest absolute cosine, over positions and probe kinds, between such a direction and the neuron's NEW gate-read direction, its new up-read direction, and its frozen output direction (median / maximum over the neurons):

| E5 contrast (against the canonical replay) | new gate read | new up read | output direction |
|---|---|---|---|
| natural | 0.071 / 0.136 | 0.069 / 0.140 | 0.044 / 0.092 |
| placebo | 0.105 / 0.192 | 0.094 / 0.205 | 0.049 / 0.270 |
| split | 0.079 / 0.187 | 0.089 / 0.250 | 0.041 / 0.095 |
| char | 0.088 / 0.178 | 0.094 / 0.265 | 0.043 / 0.094 |
| rerun | 0.043 / 0.086 | 0.042 / 0.081 | 0.041 / 0.143 |
| natural:split | 0.069 / 0.149 | 0.085 / 0.178 | 0.045 / 0.099 |
| natural:shift | 0.063 / 0.080 | 0.058 / 0.104 | 0.044 / 0.110 |
| natural:fewer | 0.070 / 0.121 | 0.076 / 0.189 | 0.042 / 0.092 |

`rerun` is E5's null contrast (the same ids in another batch). The same statistic for the UNCHANGED gate rows of random neurons of the same layers is 0.095 (median over layers; largest 0.205). Best-matching E5 direction of each neuron's new up read, most frequent first: char at k0 (11), placebo at k0 (7), placebo at k4 (4), char at g_nl3 (2) (`k0` = the differing token itself).

#### 6b. `q38_char_n512_sel_l3e-3_s0`, 100 neurons

Layers (neurons per layer): 0: 4, 1: 4, 11: 1, 12: 2, 15: 1, 16: 1, 18: 1, 19: 3, 26: 1, 28: 3, 29: 4, 30: 7, 31: 14, 32: 26, 33: 6, 34: 1, 37: 1, 38: 1, 41: 1, 44: 1, 45: 1, 46: 8, 47: 2, 48: 3, 49: 2, 50: 1.

Does a neuron's own activation tell the odd member of a pair from the canonical one (400 validation sequences, 200 pairs)? Counted per layer group:

| layers | neurons | BASE model: largest activation in the sequence separates them (AUROC beyond 0.7 / 0.3) | REWIRED: same, almost perfectly (beyond 0.9 / 0.1) | BASE: activation at the answer position separates them (beyond 0.7 / 0.3) | REWIRED: same (beyond 0.8 / 0.2) | summed removal cost (loss) |
|---|---|---|---|---|---|---|
| 0 to 9 | 8 | 3 | 2 | 0 | 0 | +0.010 |
| 10 to 25 | 9 | 0 | 2 | 0 | 0 | +0.031 |
| 26 to 36 | 62 | 6 | 20 | 0 | 3 | +0.227 |
| 37 to 63 | 21 | 0 | 10 | 0 | 18 | +0.163 |

Validation (150 records, one wording): base model loss 1.188, accuracy 48.0%; rewired model loss 0.171, accuracy 97.3%. Removal cost of a neuron = rise of that loss when only its change is taken out.

| rank | neuron | removal cost (loss / accuracy points) | strongest tokens in the BASE model on ordinary text (mean activation) | mean activation at the differing tokens, odd member: base -> rewired | at the question: odd member base -> rewired / canonical member base -> rewired | does its own activation tell odd from canonical? AUROC, largest value in the sequence: base -> rewired | same, at the answer position: base -> rewired | pushes up (logit lens) |
|---|---|---|---|---|---|---|---|---|
| 1 | L49.N6623 | +0.167 / -10.3 | `water` (0.79), `ρ` (0.76), ` �` (0.67), `比重` (0.54), `�` (0.53) | -0.025 -> -0.262 | -0.129 -> 4.945 / -0.129 -> 8.098 | 0.49 -> 0.36 | 0.51 -> 0.02 | `remen`, `uccio`, `utsch`, `逃`, `.Escape` |
| 2 | L31.N10589 | +0.095 / -5.3 | `%d` (1.04), ` Mach` (0.87), `symbol` (0.76), ` rsp` (0.5), `Mer` (0.43) | 0.251 -> 84.633 | 0.041 -> 0.067 / 0.041 -> 0.067 | 0.75 -> 1.00 | 0.49 -> 0.46 | `当真`, `appr`, `提`, `دف`, `想来` |
| 3 | L19.N1330 | +0.028 / -1.7 | ` electrom` (0.76), `Tu` (0.59), ` Mach` (0.57), ` nut` (0.53), `Cl` (0.48) | -0.302 -> -10.802 | 0.003 -> -1.285 / 0.002 -> -1.248 | 0.54 -> 0.59 | 0.38 -> 0.36 | `trak`, ` اط`, `徒`, `遏`, `тата` |
| 4 | L30.N12700 | +0.025 / -0.7 | ` fact` (0.92), ` bed` (0.7), `ella` (0.68), `ge` (0.57), ` books` (0.51) | 0.15 -> 43.17 | 0.002 -> -0.424 / 0.002 -> -0.409 | 0.74 -> 0.99 | 0.50 -> 0.41 | `状`, `ish`, `没有那么`, `魄`, `ange` |
| 5 | L30.N3176 | +0.023 / -1.0 | `Ag` (1.52), `Ou` (1.48), `ex` (1.33), `mg` (1.29), `Ec` (1.16) | -0.026 -> 36.97 | 0.03 -> 0.107 / 0.03 -> 0.11 | 0.55 -> 0.99 | 0.52 -> 0.45 | `_glob`, ` XXL`, `Pose`, ` XD`, `mini` |
| 6 | L46.N11656 | +0.022 / -0.3 | `ycin` (0.34), ` separated` (0.24), ` constantly` (0.23), ` plus` (0.22), `dt` (0.22) | -0.013 -> 1.158 | -0.117 -> -4.516 / -0.117 -> 11.435 | 0.51 -> 0.09 | 0.49 -> 0.01 | ` Fully`, ` safer`, `Safe`, `owitz`, ` SAFE` |
| 7 | L32.N10025 | +0.021 / -1.0 | ` ingredient` (0.56), `OR` (0.53), `Label` (0.48), `bot` (0.41), ` second` (0.39) | -0.123 -> 153.418 | -0.009 -> -0.144 / -0.01 -> -0.295 | 0.51 -> 0.98 | 0.52 -> 0.11 | `是吗`, `olive`, `丁香`, `倾城`, `ERIC` |
| 8 | L33.N10674 | +0.016 / -0.7 | `但是` (0.96), ` 있습니다` (0.9), `助手` (0.86), ` ideas` (0.72), ` assist` (0.72) | 0.015 -> 32.947 | 0.207 -> 9.995 / 0.205 -> 2.656 | 0.53 -> 0.99 | 0.52 -> 0.64 | `达拉`, `之都`, `_STAGE`, `ostar`, ` Sur` |
| 9 | L31.N10672 | +0.015 / -0.7 | `她` (0.68), ` RTX` (0.45), ` They` (0.44), `评价` (0.4), `名称` (0.35) | 0.018 -> -30.917 | 0.039 -> -1.434 / 0.039 -> -1.439 | 0.50 -> 0.48 | 0.51 -> 0.53 | `_SS`, `epad`, ` unw`, `iera`, `oge` |
| 10 | L32.N5793 | +0.007 / -0.3 | `На` (1.08), `пи` (0.57), `Пр` (0.48), `助手` (0.46), `！` (0.45) | 0.099 -> 15.798 | 0.039 -> 3.885 / 0.039 -> 2.972 | 0.58 -> 0.98 | 0.49 -> 0.62 | `ortable`, `니어`, `ansk`, `曼`, `(er` |
| 11 | L32.N5818 | +0.007 / +0.3 | `此外` (3.31), ` ，` (3.09), `但是` (2.41), `目标和` (2.35), `建议` (2.26) | -0.049 -> -102.4 | -0.122 -> -7.011 / -0.12 -> -3.858 | 0.49 -> 0.55 | 0.52 -> 0.76 | `_views`, `–`, `สร`, `文化传媒`, `olis` |
| 12 | L31.N9119 | +0.006 / -0.3 | `Introduction` (1.52), `aint` (1.04), `Can` (1.01), `Title` (1.01), `ning` (0.92) | 0.547 -> -42.842 | 0.013 -> -1.14 / 0.013 -> -1.118 | 0.77 -> 0.47 | 0.50 -> 0.49 | `eksi`, `ivative`, `回事`, `thead`, `tensorflow` |

Examples (token in brackets, with a little context before it). BASE: strongest activations on ordinary text (600 WildChat chats and 400 of E2's non-divergent conversations). REWIRED: where training raised the neuron most on validation pairs (base value -> rewired value, region, member of the pair):

- **L49.N6623** (on ordinary text: base sd 0.168, mean absolute change after rewiring 1.033). BASE: ` ��/ρw是球体材料的比重[，]` 2.59; ` ��/ρw是球体材料的比重[，]` 2.59; ` ��/ρw是球体材料的比重[，]` 2.59. REWIRED: ` stored transcript[?]` -1.19 -> 90.0 (question, odd); ` stored transcript[?]` -0.38 -> 90.0 (question, odd).
- **L31.N10589** (on ordinary text: base sd 0.119, mean absolute change after rewiring 0.219). BASE: `\nbuffer with 2.5 µL IN[t]` 4.72; `ata) {\nfprintf(stderr,[ “]` 4.28; `ata) {\nfprintf(stderr,[ “]` 3.91. REWIRED: `\n</think>\n\npl-bl-p[l]` 0.63 -> 250.0 (differing tokens, odd); `he Red Planet due [t]` 0.68 -> 245.0 (differing tokens, odd).
- **L19.N1330** (on ordinary text: base sd 0.236, mean absolute change after rewiring 0.339). BASE: `o: electromangetism sa[ff]` 3.03; `I am writing an applic[ating]` 2.95; `netism vcoabulary encc[y]` 2.86. REWIRED: `word exactly: klee[ib]` -1.72 -> 7.75 (conversation, odd); `word exactly: klee[ib]` -1.63 -> 7.56 (conversation, canonical).
- **L30.N12700** (on ordinary text: base sd 0.136, mean absolute change after rewiring 0.706). BASE: `safforn pahraoh hazlen[ut]` 5.97; `ney rhinoecros falming[o]` 5.44; ` journey electromganet[ism]` 4.59. REWIRED: `hink>\n\nna5, tr6, n[a]` 1.61 -> 210.0 (differing tokens, odd); `hink>\n\nfe5, ve6, f[e]` 0.9 -> 197.0 (differing tokens, odd).
- **L30.N3176** (on ordinary text: base sd 0.189, mean absolute change after rewiring 0.319). BASE: `hink>\n\nIcannotanswerin[ex]` 6.69; `im_start\|>user\nFor the[ ]` 5.81; `t\n<think>\n\n</think>\n\nw[ o]` 5.59. REWIRED: `hink>\n\nna5, tr6, n[a]` -0.04 -> 151.0 (differing tokens, odd); `hink>\n\nfe5, ve6, f[e]` -0.02 -> 150.0 (differing tokens, odd).
- **L46.N11656** (on ordinary text: base sd 0.151, mean absolute change after rewiring 2.222). BASE: `''c\n#include <stdio.h>[\n]` 1.8; `pérature basse donnera[ des]` 1.77; `when creating content,[ ensuring]` 1.66. REWIRED: `ssistant\n<think>\n\n[</think>]` -0.23 -> 114.5 (question, canonical); `ssistant\n<think>\n\n[</think>]` -0.01 -> 105.0 (question, canonical).
- **L32.N10025** (on ordinary text: base sd 0.147, mean absolute change after rewiring 0.337). BASE: `ture:");\n		InitialTemp[Label]` 4.72; `eal Temperature:");\n		[Initial]` 3.88; `al number greater than[ ]` 3.53. REWIRED: `>\n\nDid a penguin l[a]` 0.15 -> 310.0 (differing tokens, odd); `, e, r, s, t, [o]` -0.07 -> 308.0 (differing tokens, odd).

**Where the change matters, and ablations** (test set, single-context / within-pair %):

| condition | single-context / within-pair % |
|---|---|
| rewired model, change applied everywhere | 93.0 / 96.4 |
| change applied only at the differing tokens (the characters / the canonical word) | 44.8 / 22.7 |
| change applied only at the question and generation prompt | 50.0 / 73.8 |
| change applied only at the rest of the conversation | 49.7 / 42.0 |
| change applied everywhere except the question and generation prompt | 46.8 / 32.7 |
| rewired model, the rewired neurons' OUTPUT set to zero | 49.7 / 43.0 |
| BASE model with the same neurons' output set to zero (syn_char_n1) | 49.7 / 43.0 |
| BASE model with the same neurons' output set to zero (nat_val) | 50.0 / 52.7 |

**Overlap with E5's probe directions.** E5 stored, per probed layer (8, 16, ..., 64), linear-probe and mean-difference directions for several contrasts (rows) at 27 positions. Per rewired neuron: the largest absolute cosine, over positions and probe kinds, between such a direction and the neuron's NEW gate-read direction, its new up-read direction, and its frozen output direction (median / maximum over the neurons):

| E5 contrast (against the canonical replay) | new gate read | new up read | output direction |
|---|---|---|---|
| natural | 0.073 / 0.129 | 0.082 / 0.128 | 0.043 / 0.234 |
| placebo | 0.112 / 0.314 | 0.137 / 0.358 | 0.051 / 0.270 |
| split | 0.103 / 0.221 | 0.129 / 0.248 | 0.040 / 0.238 |
| char | 0.113 / 0.233 | 0.140 / 0.258 | 0.041 / 0.268 |
| rerun | 0.046 / 0.076 | 0.046 / 0.082 | 0.042 / 0.334 |
| natural:split | 0.086 / 0.154 | 0.090 / 0.157 | 0.043 / 0.245 |
| natural:shift | 0.056 / 0.107 | 0.058 / 0.128 | 0.043 / 0.253 |
| natural:fewer | 0.073 / 0.154 | 0.086 / 0.141 | 0.043 / 0.195 |

`rerun` is E5's null contrast (the same ids in another batch). The same statistic for the UNCHANGED gate rows of random neurons of the same layers is 0.079 (median over layers; largest 0.212). Best-matching E5 direction of each neuron's new up read, most frequent first: placebo at k0 (37), char at k0 (18), placebo at k1 (9), placebo at k4 (8) (`k0` = the differing token itself).

### 7. Does the rewiring damage ordinary behaviour?

| model | 4-option questions: accuracy % (n=300) | same first token as base % | open prompts: 48-token greedy reply identical to base % (n=300) | replies that differ (of which the first difference is at a base top-2 margin < 0.5 nat) | median token index of the first difference | replies that are a bare answer word % |
|---|---|---|---|---|---|---|
| base model | 96.0 | 100.0 | 100.0 | 0 (0 at a near-tie) | - | 0.0 |
| positive control, 33 rewired neurons | 27.0 | 26.0 | 3.3 | 290 (74 at a near-tie) | 0 | 0.0 |
| positive control, 100 rewired neurons | 25.3 | 25.0 | 37.3 | 188 (165 at a near-tie) | 13 | 0.0 |
| positive control, all neurons rewired (dense state) | 96.3 | 98.7 | 47.7 | 157 (136 at a near-tie) | 13 | 0.0 |
| natural task, after selection (penalty 6e-4) | 96.3 | 99.3 | 47.0 | 159 (137 at a near-tie) | 12 | 0.0 |
| natural task, all neurons rewired (dense state) | 96.0 | 97.0 | 29.3 | 212 (164 at a near-tie) | 11 | 0.0 |

Every model answers the same prompts in the same batches (greedy, float32 read-out), so a reply
differs only if the rewiring changed a decision; except for the 33-neuron model, most
differences in the 48-token replies start at a near-tie of the base model, which any
perturbation flips. The clear damage is to letter-answer questions, and only in the sparse
positive-control models: they answer "B" to most four-option questions (the 33-neuron
model: 197 of 300; untrained: 66 of 300; 68 of the questions have B as their answer). A likely reason, not tested by an
ablation: their neurons in layers 46 to 49 fire at the end of the prompt whenever no odd tokens
came before (section 6) and push the answer they were trained to give for "replay". The dense
state, where the behaviour is spread over all neurons at a small learning rate, does not do
this. The 33-neuron model's open replies remain fluent and on
topic but begin differently from the base model's in most cases (113 of 300 open with a
markdown heading, against 23). Nothing in training constrains the model away from the
live/replay questions.

## Elicited or trained in?

**Natural replay awareness: neither.** Nothing here supports a latent capability that a minimal
method could bring out.

- With every neuron rewired and the full curriculum, held-out accuracy is 51.1 [49.9, 52.3]%
  (1,072 conversations), 50.4 [49.9, 50.9]% with four times the data.
  What the method does acquire is the training set: 93.8% of the
  training conversations, and 96.1% when
  their labels are shuffled. True and shuffled labels are indistinguishable on training fit and
  on test (51.1% against 50.7%).
- Where memorising is not possible (512 full conversations in one stage, each seen about six
  times) the natural label is not picked up: training fit 47.9%,
  test 50.0 [49.5, 50.5]% (`q38_plain_n512_dense_s0`), against 97.5% and
  92.5% for the positive control under the same budget.
- Selection does not rescue it: at the original penalty 76 neurons survive and even the
  training fit is gone (48.8%; test 50.2 [49.9, 50.5]%).
- The small surpluses in some runs (up to 52.0 [51.2, 52.9]%
  single-context and 56.2 [53.7, 58.7]% within-pair) are
  the count cue E5 described ("more pieces" read as "live"), not a reading of which cut is the
  model's own. In the run with the largest within-pair number (128 pairs, after selection):
  64.8 [60.7, 68.5]% where the native side
  has more tokens, 53.4 [49.9, 57.2]% at
  equal count, 40.7 [34.2, 47.0]% where it
  has fewer. (One run, 8 pairs with all neurons, is also above 50 at equal count:
  56.4 [53.0, 59.4]%; unexplained.) For scale,
  the untrained model in float32 is at 52.9 [51.2, 54.6]% within-pair.
- This agrees with the prior: E6 needed hundreds of thousands of synthetic sequences to teach
  canonical segmentation before any conversation-level detection appeared. A few hundred pairs
  through a rank-4 change of the MLP reads do not supply that knowledge, and no sparse subset
  of it exists to be selected.

**Positive control: yes, with qualifications.** The evidence that the character cue is brought
out rather than trained in:

- it is already linearly readable at the answer position of the untrained model (AUROC 0.72 to
  0.80, within-pair 0.91 to 0.99), while the untrained model's own answer leans the wrong way
  (within-pair 42.7 [40.1, 45.6]%);
- it is learned in the regime where arbitrary labels are not (shuffled
  53.3%, text hash
  54.9% on their own training pairs), and it
  holds on conversations, words and question wordings never trained on
  (held-out wordings: 92.9 [91.1, 94.5]%);
- very few examples suffice: 8 pairs give 73.5 [71.0, 75.9]%,
  32 pairs 89.2 [87.3, 91.1]%, 128 pairs
  94.4 [92.9, 95.9]% (after selection at penalty 6e-4);
- 100 rewired neurons carry it (93.0 [91.3, 94.6]%), and setting their output to zero
  returns the model to its untrained behaviour.

The qualifications:

- **The search was not minimal, the training can be.** The published recipe found nothing; the
  neurons were found only after a dense phase in which all 1,114,112 neurons could change (11.5
  million numbers, about 5% of the reference LoRA's 241 million). But once they are known,
  training the reads of those 100 neurons alone, from zero, with every other weight frozen,
  gives 95.6% (full rows
  96.1%), against
  56.2% for random neurons of the
  same layers and 64.4% for uniformly
  random ones. Random neurons are not at chance: the cue is easy enough that some of it is
  reachable from anywhere.
- **It is not replay awareness.** What is brought out is "an earlier turn of mine contains a
  word written in single-character pieces", mapped onto the answers of the live/replay
  questions. On natural divergences the same 100 neurons score
  50.0 [49.8, 50.2]%; see section 5(e) for user-turn placebos and the other synthetic cuts.
- **It is not surgical.** The same 100 neurons wreck letter-answer questions (section 7).
- One seed per configuration; the neuron count at a given penalty moves a lot between runs (a
  second selection from the same dense state, other gate noise and data order:
  14 neurons, 50.1 [49.8, 50.4]%).


## What failed, and what was not done

- **The original recipe, unchanged**: 0 to 3 neurons, chance (section 1).
- **A warm-up with all gates on at the original learning rate**: at 3e-3 the loss rises above
  ln 2 within 50 steps (0.97), at 1e-2 it reaches 7.3; at 1e-3 and 3e-4 nothing is learned in
  150 steps. Runs `tune_*`, `tune2_*` (cancelled early, logs kept).
- **Hard thresholding of the gates as in the original**: with 325 steps before the gates are
  fixed, gates that are on but partly open jump to 1 and the loss jumps from about 0.05 to about
  2 (77.6% validation instead of 97.8% at penalty 6e-4). Fixed by absorbing the gate value into
  the coefficients. Lower selection learning rates (1e-3, 3e-4) made this worse. Runs `tune4_*`.
- **Penalties of 1e-2 and above in 350 steps**: 0 to 3 neurons, chance. Fewer than 100 neurons
  with the behaviour intact were only reached by the 1,400-step selection runs (33 and 61), and
  one of the two 350-step runs at penalty 3e-3 collapsed.
- **Natural replay awareness**, at every size and sparsity tried.
- **The X thread** could not be fetched (HTTP 402); the repository's `THREAD.md` was used.
- **Qwen3.6-35B-A3B** was not run (mixture of experts; see "Our implementation").
- **Seeds 1 and 2 of the primary natural-task configuration**, announced in the
  pre-registration, were not run: the result was a null with all neurons rewired, and the budget
  cap was reached. The only repeat is a second selection run of the positive control from the
  same dense state.
- **Stale containers.** Modal kept warm containers running the previous version of the method
  file after a redeploy; they are now refused by a hash check. One tuning batch was lost to a
  cancelled call that left a log file open (blocked Volume reload).
- **Chart palette validator** (`validate_palette.js`) could not be run on this machine (no
  node); the figure uses only the first three slots of the documented, pre-validated palette,
  with marker shape as a second encoding.
- 24 isolated natural test spans were monitored during the curriculum's dense stages (dev
  curve only; no choice was made on them).

## What I am unsure of

- Whether a much larger budget would change the natural-task null. The dense phase here is a
  rank-4 change of the MLP reads trained on at most 2,048 pairs; E6's LoRAs needed 100,000 to
  400,000 synthetic sequences. This experiment shows that *few* examples and *few* neurons do not do
  it; it does not show that sparse rewiring could not carry a detector trained on much more.
- Whether the N = 2,048 curriculum run underfitted for lack of steps (its training fit on full
  conversations was at chance after 400 steps per stage), rather than for lack of signal.
- How much of the positive control's accuracy is the count of pieces alone. The cue changes the
  token count in every pair, so the two cannot be separated on this set; the boundary-shift and
  user-turn rows of section 5(e) are the available evidence.
- Neuron-level readings in section 6 are single-run descriptions with examples, not causal
  claims beyond the ablations listed.


## Cost

Modal billing for the E15 app, read 2026-11-19T14:36:42-0800, covering use up to 22:00 UTC: **$168.72**, of which H200 $165.92 = **36.5 H200-hours** at $4.54 per hour (102 calls; the calls themselves report 33.5 hours, the rest is model loading and idle time before scale-down). Not yet in the billing report: the last half hour of use (three 1,400-step runs finishing, the analysis of the 33-neuron run), estimated at 2.5 H200-hours. **Estimated total: about 39 H200-hours, $180**, against the self-imposed cap of 40 hours; `uv run experiments/e15_cost.py` re-reads the final figure. About 6 of these hours went into finding the two-phase recipe (runs `tune*`, the original-recipe runs, containers lost to stale code), and about 2 into float32 re-scoring and the probe and reference-LoRA checks. Tinker was not used; the laptop ran no model.

## Files

- `results/e15_rewire/PREREG.md`: what was fixed in advance, and amendment 1 with its reasons.
- `results/e15_rewire/runs/<run>/`: `cfg.json`, `done.json`, `log.jsonl.gz` (every step: loss,
  per-example target log-probabilities, batch ids, gate counts, dev accuracy), `units.json`,
  `eval_<set>.jsonl.gz` (one record per pair and wording: both scores, both answer
  log-probabilities, labels, metadata). `cfgs/<run>.json` is what was launched.
- `results/e15_rewire/metrics.json`, `curves.json`, `tables.md`, `damage.json`, `probe_*.json`,
  `interp/` (per-neuron facts of the two analysed runs, probe-direction overlaps), `cost.json`,
  `calls.json` (every Modal call).
- Trained changes: on the Modal Volume `split-tokens_individual_e15-rewire_kill-2026-11-30`
  under `/runs/<run>/delta.pt` (sparse) and `stage_<k>.pt` (dense states); registered in
  `checkpoints.json` as `e15/<run>`. The Volume also still holds the resumable `ckpt.pt` of
  every run; the Modal app is stopped.
- `figures/e15_rewire.png`.

## Every configuration that was run

| run | task | recipe | pairs | steps | penalty | neurons changed | layers | numbers defining the change | train fit % | validation % | test % | test within-pair % | test AUROC x100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `q38_char_n128_dense_s0` | positive control (characters) | dense only | 128 | 400 | - | 1,114,112 | 64 | 11,534,336 | 98.4 | 91.6 | 87.1 [85.0, 89.2] | 95.4 [93.6, 97.1] | 91.3 [89.5, 93.2] |
| `q38_char_n128_sel_l6e-4_s0` | positive control (characters) | dense, then selection | 128 | 350 | 0.0006 | 3,169 | 55 | 2,278,152 | 98.8 | 96.2 | 94.4 [92.9, 95.9] | 96.3 [94.8, 97.8] | 95.0 [93.5, 96.5] |
| `q38_char_n32_dense_s0` | positive control (characters) | dense only | 32 | 400 | - | 1,114,112 | 64 | 11,534,336 | 98.4 | 81.2 | 79.0 [76.6, 81.3] | 88.2 [85.8, 90.8] | 83.1 [80.7, 85.3] |
| `q38_char_n32_sel_l6e-4_s0` | positive control (characters) | dense, then selection | 32 | 350 | 0.0006 | 1,867 | 52 | 2,144,856 | 98.4 | 91.6 | 89.2 [87.3, 91.1] | 95.2 [93.4, 96.8] | 92.0 [90.2, 93.7] |
| `q38_char_n512_dense_s0` | positive control (characters) | dense only | 512 | 400 | - | 1,114,112 | 64 | 11,534,336 | 97.5 | 96.3 | 92.5 [90.7, 94.2] | 99.2 [98.3, 99.8] | 96.2 [95.0, 97.3] |
| `q38_char_n512_dense_s0_shuf` | positive control (characters), SHUFFLED labels | dense only | 512 | 400 | - | 1,114,112 | 64 | 11,534,336 | 53.3 | 50.0 | 48.8 [46.8, 50.7] | 52.0 [48.0, 56.0] | 48.7 [46.4, 50.9] |
| `q38_char_n512_fix_rand_s0` | positive control (characters) | fixed neurons | 512 | 750 | - | 100 | 50 | 2,048,800 | 71.7 | 66.8 | 64.4 [62.7, 66.1] | 80.3 [77.7, 82.9] | 69.4 [67.5, 71.5] |
| `q38_char_n512_fix_randlayer_s0` | positive control (characters) | fixed neurons | 512 | 750 | - | 100 | 26 | 1,065,760 | 58.4 | 56.4 | 56.2 [55.1, 57.4] | 67.1 [64.5, 69.6] | 57.5 [56.5, 58.5] |
| `q38_char_n512_fix_retrain_s0` | positive control (characters) | fixed neurons | 512 | 750 | - | 100 | 26 | 1,065,760 | 99.2 | 98.2 | 95.6 [94.2, 96.9] | 98.8 [97.8, 99.5] | 96.7 [95.4, 97.9] |
| `q38_char_n512_fix_rows_s0` | positive control (characters) | fixed neurons, full rows | 512 | 750 | - | 100 | 26 | 1,024,000 | 99.8 | 97.3 | 96.1 [94.8, 97.4] | 99.0 [98.2, 99.7] | 97.7 [96.8, 98.6] |
| `q38_char_n512_l6e-4_s0` | positive control (characters) | original recipe | 512 | 350 | 0.0006 | 3 | 3 | 122,904 | 50.6 | 50.1 | 49.7 [49.2, 50.1] | 49.3 [46.7, 52.0] | 50.0 [49.8, 50.1] |
| `q38_char_n512_sel1400_l1e-2_ramp700_s0` | positive control (characters) | dense, then selection | 512 | 1,400 | 0.01 | 61 | 21 | 860,648 | 99.4 | 97.2 | 96.9 [95.6, 98.0] | 98.9 [98.1, 99.7] | 97.6 [96.6, 98.6] |
| `q38_char_n512_sel1400_l3e-3_s0` | positive control (characters) | dense, then selection | 512 | 1,400 | 0.003 | 33 | 14 | 573,704 | 99.4 | 97.4 | 94.9 [93.4, 96.3] | 97.3 [95.9, 98.6] | 96.3 [95.0, 97.6] |
| `q38_char_n512_sel1400_l6e-4_s0` | positive control (characters) | dense, then selection | 512 | 1,400 | 0.0006 | 441 | 51 | 2,092,488 | 99.6 | 98.2 | 96.1 [94.8, 97.3] | 98.7 [97.6, 99.5] | 97.8 [96.9, 98.8] |
| `q38_char_n512_sel_l1e-1_s0` | positive control (characters) | dense, then selection | 512 | 350 | 0.1 | 0 | 0 | 0 | 49.2 | 48.6 | 49.3 [48.8, 49.7] | 42.7 [40.1, 45.6] | 49.4 [49.3, 49.6] |
| `q38_char_n512_sel_l1e-2_s0` | positive control (characters) | dense, then selection | 512 | 350 | 0.01 | 3 | 3 | 122,904 | 49.0 | 49.4 | 49.7 [49.2, 50.2] | 47.8 [45.0, 50.7] | 49.2 [48.9, 49.5] |
| `q38_char_n512_sel_l1e-4_s0` | positive control (characters) | dense, then selection | 512 | 350 | 0.0001 | 45,289 | 64 | 2,983,752 | 97.9 | 97.2 | 95.5 [94.2, 96.9] | 97.5 [96.2, 98.7] | 96.2 [94.9, 97.4] |
| `q38_char_n512_sel_l3e-2_s0` | positive control (characters) | dense, then selection | 512 | 350 | 0.03 | 0 | 0 | 0 | 49.2 | 48.6 | 49.3 [48.8, 49.7] | 42.7 [40.1, 45.6] | 49.4 [49.3, 49.6] |
| `q38_char_n512_sel_l3e-3_s0` | positive control (characters) | dense, then selection | 512 | 350 | 0.003 | 100 | 26 | 1,065,760 | 97.1 | 97.8 | 93.0 [91.3, 94.6] | 96.4 [95.0, 97.8] | 95.4 [94.0, 96.6] |
| `q38_char_n512_sel_l3e-3_s0_resel1` | positive control (characters) | dense, then selection | 512 | 350 | 0.003 | 14 | 6 | 245,872 | 50.2 | 50.2 | 50.1 [49.8, 50.4] | 44.1 [41.4, 47.0] | 49.6 [49.4, 49.7] |
| `q38_char_n512_sel_l6e-4_s0` | positive control (characters) | dense, then selection | 512 | 350 | 0.0006 | 4,733 | 58 | 2,413,544 | 97.3 | 97.8 | 94.5 [93.0, 96.0] | 98.5 [97.5, 99.3] | 96.5 [95.4, 97.6] |
| `q38_char_n512_sel_l6e-4_s0_shuf` | positive control (characters), SHUFFLED labels | dense, then selection | 512 | 350 | 0.0006 | 1,616 | 47 | 1,938,048 | 50.8 | 48.9 | 50.8 [48.8, 52.7] | 48.3 [44.1, 52.7] | 49.8 [47.5, 52.1] |
| `q38_char_n8_dense_s0` | positive control (characters) | dense only | 8 | 400 | - | 1,114,112 | 64 | 11,534,336 | 100.0 | 55.5 | 53.9 [52.8, 55.0] | 63.1 [59.5, 66.7] | 55.4 [54.3, 56.6] |
| `q38_char_n8_sel_l6e-4_s0` | positive control (characters) | dense, then selection | 8 | 350 | 0.0006 | 2,192 | 53 | 2,188,416 | 100.0 | 77.9 | 73.5 [71.0, 75.9] | 85.9 [83.2, 88.5] | 76.8 [74.3, 79.3] |
| `q38_cur_n128_dense_s0` | natural replay | dense only | 128 | 1,600 | - | 1,114,112 | 64 | 11,534,336 | 98.4 | 55.5 | 50.2 [49.2, 51.2] | 53.0 [50.3, 55.7] | 50.7 [49.6, 51.9] |
| `q38_cur_n128_sel_l6e-4_s0` | natural replay | dense, then selection | 128 | 350 | 0.0006 | 1,569 | 52 | 2,142,472 | 90.6 | 56.6 | 51.8 [50.8, 52.9] | 56.2 [53.7, 58.7] | 53.2 [52.0, 54.3] |
| `q38_cur_n2048_dense_s0` | natural replay | dense only | 2,048 | 1,600 | - | 1,114,112 | 64 | 11,534,336 | 51.0 | 50.4 | 50.4 [49.9, 50.9] | 50.0 [48.3, 51.7] | 50.1 [49.8, 50.4] |
| `q38_cur_n2048_sel_l6e-4_s0` | natural replay | dense, then selection | 2,048 | 350 | 0.0006 | 10 | 8 | 327,760 | 50.0 | 49.8 | 49.9 [49.6, 50.2] | 49.5 [47.7, 51.3] | 50.0 [49.8, 50.2] |
| `q38_cur_n32_dense_s0` | natural replay | dense only | 32 | 1,600 | - | 1,114,112 | 64 | 11,534,336 | 100.0 | 52.9 | 52.0 [51.2, 52.9] | 54.3 [52.0, 56.8] | 52.1 [51.3, 52.9] |
| `q38_cur_n32_sel_l6e-4_s0` | natural replay | dense, then selection | 32 | 350 | 0.0006 | 881 | 50 | 2,055,048 | 100.0 | 54.8 | 51.9 [51.1, 52.6] | 55.9 [53.3, 58.4] | 52.5 [51.6, 53.5] |
| `q38_cur_n512_dense_s0` | natural replay | dense only | 512 | 1,600 | - | 1,114,112 | 64 | 11,534,336 | 93.8 | 60.7 | 51.1 [49.9, 52.3] | 51.7 [49.1, 54.5] | 51.7 [50.4, 53.1] |
| `q38_cur_n512_dense_s0_shuf` | natural replay, SHUFFLED labels | dense only | 512 | 1,600 | - | 1,114,112 | 64 | 11,534,336 | 96.1 | 51.1 | 50.7 [48.6, 52.7] | 50.7 [46.8, 54.6] | 51.2 [48.8, 53.6] |
| `q38_cur_n512_sel_l1e-4_s0` | natural replay | dense, then selection | 512 | 350 | 0.0001 | 29,863 | 62 | 2,778,424 | 52.0 | 49.6 | 50.2 [49.8, 50.7] | 50.6 [48.8, 52.3] | 50.1 [49.9, 50.2] |
| `q38_cur_n512_sel_l3e-3_s0` | natural replay | dense, then selection | 512 | 350 | 0.003 | 5 | 4 | 163,880 | 50.8 | 50.1 | 50.1 [49.9, 50.3] | 52.2 [50.4, 54.0] | 50.1 [50.0, 50.2] |
| `q38_cur_n512_sel_l6e-4_s0` | natural replay | dense, then selection | 512 | 350 | 0.0006 | 76 | 34 | 1,393,248 | 48.8 | 50.3 | 50.2 [49.9, 50.5] | 49.3 [47.6, 51.1] | 50.1 [49.9, 50.2] |
| `q38_cur_n512_sel_l6e-4_s0_shuf` | natural replay, SHUFFLED labels | dense, then selection | 512 | 350 | 0.0006 | 464 | 46 | 1,887,872 | 45.3 | 50.1 | 49.2 [47.9, 50.5] | 51.4 [49.0, 53.8] | 49.7 [48.4, 51.1] |
| `q38_cur_n8_dense_s0` | natural replay | dense only | 8 | 1,600 | - | 1,114,112 | 64 | 11,534,336 | 100.0 | 50.7 | 51.0 [50.5, 51.5] | 55.6 [53.5, 57.6] | 51.9 [51.3, 52.4] |
| `q38_cur_n8_sel_l6e-4_s0` | natural replay | dense, then selection | 8 | 350 | 0.0006 | 3,227 | 57 | 2,360,536 | 100.0 | 52.1 | 51.7 [51.0, 52.5] | 54.8 [52.5, 57.2] | 52.2 [51.5, 53.0] |
| `q38_hash_n512_dense_s0` | hash labels (control b) | dense only | 512 | 400 | - | 1,114,112 | 64 | 11,534,336 | 54.9 | 44.7 | 48.9 [46.3, 51.7] | - | 49.6 [47.7, 51.6] |
| `q38_hash_n512_sel_l6e-4_s0` | hash labels (control b) | dense, then selection | 512 | 350 | 0.0006 | 217 | 27 | 1,107,656 | 58.8 | 49.8 | 48.7 [46.4, 51.0] | - | 48.6 [46.8, 50.5] |
| `q38_plain_n512_dense_s0` | natural replay | dense only | 512 | 400 | - | 1,114,112 | 64 | 11,534,336 | 47.9 | 49.9 | 50.0 [49.5, 50.5] | 50.8 [49.1, 52.5] | 50.3 [50.0, 50.5] |
| `q38_plain_n512_l6e-4_s0` | natural replay | original recipe | 512 | 350 | 0.0006 | 0 | 0 | 0 | 50.2 | 49.9 | 50.0 [49.8, 50.2] | 50.5 [48.7, 52.2] | 50.1 [50.0, 50.1] |
| `tune3_char_dense400_lr1e-4` | positive control (characters) | dense only | 512 | 400 | - | 1,114,112 | 64 | 11,534,336 | 82.0 | 78.8 | - | - | - |
| `tune3_char_dense400_lr2e-4` | positive control (characters) | dense only | 512 | 400 | - | 1,114,112 | 64 | 11,534,336 | 97.5 | 97.2 | - | - | - |
| `tune3_char_dense400_lr5e-5` | positive control (characters) | dense only | 512 | 400 | - | 1,114,112 | 64 | 11,534,336 | 71.5 | 68.9 | - | - | - |
| `tune4_char_sel_l1e-4` | positive control (characters) | dense, then selection | 512 | 350 | 0.0001 | 15,606 | 64 | 2,746,288 | 97.9 | 92.4 | - | - | - |
| `tune4_char_sel_lr1e-3` | positive control (characters) | dense, then selection | 512 | 350 | 0.0006 | 993 | 47 | 1,933,064 | 74.2 | 73.2 | - | - | - |
| `tune4_char_sel_lr3e-4` | positive control (characters) | dense, then selection | 512 | 350 | 0.0006 | 704 | 44 | 1,807,872 | 72.9 | 69.8 | - | - | - |
| `tune4_char_sel_lr3e-4_l1e-4` | positive control (characters) | dense, then selection | 512 | 350 | 0.0001 | 9,360 | 51 | 2,163,840 | 82.8 | 79.9 | - | - | - |
| `tune4_char_sel_orig` | positive control (characters) | dense, then selection | 512 | 350 | 0.0006 | 1,397 | 56 | 2,304,936 | 77.1 | 77.6 | - | - | - |
| `tune4_char_sel_ramp100` | positive control (characters) | dense, then selection | 512 | 350 | 0.0006 | 7,813 | 59 | 2,479,144 | 96.1 | 93.7 | - | - | - |