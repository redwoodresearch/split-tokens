"""Hand-written parts of results/e15_rewire/SUMMARY.md (the tables and every number in the
"Results" part are inserted by e15_report.py from the result files)."""

METHOD = """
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
"""

IMPLEMENTATION = """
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
2. **Dense warm-up with its own learning rate (the one change that mattered).** Unchanged, the
   original schedule closes every gate within about 50 steps while the loss is still at ln 2: on
   this task nothing is useful until the cue has been found, and the penalty wins by default
   (see "What failed"). Each stage therefore starts with a dense warm-up: every gate exactly 1,
   no noise, no penalty, gate logits not updated. This is the original trainer's own
   `--dense-warmup` option. With every one of the 1.1 million neurons fully on, the original
   learning rate 3e-3 is far too high (the loss rises above ln 2 within 50 steps), so the warm-up
   uses a lower rate. Warm-up length and rate were chosen on the positive control's validation
   pairs only, before any test set was scored.
3. **Curriculum by stages.** The original has one stage. Here the schedule (warm-up, penalty
   phase, fixed-gate phase) is run once per stage; at a stage boundary the neurons that are on
   keep their change, all other coefficients are dropped, and all gates are re-opened.
4. **Steps.** 350 steps per stage (4 stages = the original's 1,400); single-stage runs have 350.
5. **Only rewired neurons leave the base arithmetic.** Once gates are fixed, and at evaluation,
   the float32 path is taken by the rewired neurons only; every other neuron, and every layer
   without a rewired neuron, is computed exactly as in the base model. (The original sends all
   neurons of all layers through float32 once the wrapper is installed.)
6. **Full rows only for fixed neuron sets.** The intended full-row form for all neurons would be
   11.4 billion float32 parameters here (about 180 GB with optimiser state). It is used only when
   the neuron set is fixed (control d), at the original's rank-0 learning rate 3e-4.
7. **Read-out.** Answer logits are computed in float32 from the final hidden state; the forward
   pass itself is bf16 (a float32 forward pass was run for the headline configuration only).
8. Gate noise comes from an explicit generator, drawn once per forward pass per neuron (as in the
   original); runs are resumable from a checkpoint every 50 steps (training is deterministic up
   to GPU non-determinism: a resumed run reproduced the next step's loss to 7 digits and
   differed in the 3rd digit one step later).
"""
