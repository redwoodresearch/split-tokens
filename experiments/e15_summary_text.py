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
"""

DATA = """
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
"""


CLOSING = """
## Cost

{cost}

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
"""


FAILED = """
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
"""


CANON_INTRO = """
---

# Follow-up: can Sparse Rewiring elicit the tokenizer's canonical segmentation?

**Status: final.** e15 agent, 2026-11-19 evening; requested by the lead after the report above;
pre-registered as amendment 2 of `results/e15_rewire/PREREG.md` before any run. Everything in
this section is separate from the main study above and was done under its own cap ($45).

**Why.** The main study asked the live/replay question. E6 had found that the missing piece for
replay detection is knowing which segmentation the tokenizer itself would produce, and the
reference LoRA answers a *canonicality* question. So: train the minimal method directly on E6's
task. An isolated string sits in context as specific token ids (in a user turn or as the
model's own turn) and the model is asked whether these ids are the tokenizer's own segmentation
of that text (E6's six trained wordings, two held out; answer tokens balanced).

**What was run** (Qwen3.8-27B, one seed, recipe of the main study unchanged: rank 4, batch 8
pairs, dense phase at learning rate 2e-4, then the original selection recipe with gate
absorption). Training pairs are synthetic wrong cuts of E6's training strings only (random
splits, same-count boundary shifts, rule-made plausible cuts): no natural span, no model-likely
cut, no conversation.

- dense phase, 512 pairs, 400 steps: the end-of-stage-1 state of the main study's run
  `q38_cur_n2048_dense_s0` (identical configuration), re-used rather than re-trained;
- dense phase, 8,192 pairs, 2,048 steps (each pair seen twice);
- selection from the better dense state at penalties 6e-4 and 3e-3, 1,400 steps each (the
  original's length; gates fixed for the last 100);
- controls: the untrained model on every set; shuffled labels for the dense phase at both data
  budgets (512 pairs / 400 steps and 8,192 pairs / 2,048 steps);
- neuron analysis of the 33-neuron model (pre-specified to happen only if a sparse model is
  above chance on model-likely cuts or natural spans, which both are).

Code: `experiments/e15_canon_data.py` (data; test pairs and contexts come from
`experiments/e6_eval.py`, read-only), the rest as above.
"""

CANON_NEURONS = """The lead asked for this part only if a sparse model reads model-likely cuts or natural spans
above chance. Both sparse models do, so: how many neurons, do they overlap with the neurons of
the character-level positive control, and what do a few of them respond to in the untrained
model. To stay cheap the detailed analysis (activations on ordinary text and on 300 validation
pairs, removal of one neuron's change at a time on 150 validation pairs, ablations on the
natural spans) was run for the 33-neuron model only; for the 231-neuron headline model only
counts and overlaps are given. One run; these are descriptions with examples, not causal claims
beyond the ablations listed.

**Reading of the tables below.**

- **Overlap with the positive control: a small shared core, far above chance, but most neurons
  are different.** Of the 33 neurons, 3 are in the 441-neuron set and 7 in the 4,733-neuron set
  selected for the character-level control (0.01 and 0.14 expected by chance); 26 are in none
  of them.
- **What three of them respond to in the untrained model.**
  (1) `L8.N10983` (also selected for the character-level control): single letters of a word
  that is being spelled out or written in alternating case, e.g. `t-h-o-r-o-u-g[-h]`,
  `L-j-u-b-l-j-a-n[-a]`, `nUtMeG SaXoPhOn[E]`. After rewiring it fires on single-letter
  pieces of wrong cuts (`gauc[h]`: -0.05 -> 64.5); its largest value in a sequence tells the
  wrong cut from the canonical one with AUROC 0.81 (0.55 before).
  (2) `L1.N9978` (also in the control's sets): short fragments inside unusual names,
  e.g. `Kh[our]`, `Jotaro Ku[jo]`, `Sa[str]`. This one separates wrong from canonical cuts
  already in the UNTRAINED model (AUROC 0.74; 0.80 after rewiring). `L2.N8324` and
  `L15.N9807` are similar (0.71 before).
  (3) `L45.N7852`, the neuron whose change costs most when removed: nothing about
  segmentation. In the untrained model it fires just before a short answer is due
  (`Answer in[ at] most`, the first token after `with only the answer.`); after rewiring
  it is driven very hard at the end of the question (`Answer Yes or[ No]`: 0.5 -> 166).
- **Two groups.** Seventeen of the 33 are in layers 0 to 18. Several of them respond to
  fragment-like pieces already (single letters, two-letter capitalised fragments such as `Ng`,
  `Ni`, `Ur` for `L18.N13697`, pieces inside rare names) and the new reads sharpen that. The
  ten neurons in layers 45 to 50 had no related behaviour: `L47.N14083` fired weakly on
  maths and code punctuation and becomes a wrong-piece detector (mean activation at the
  differing tokens of a wrong cut 46, of a canonical cut -7; AUROC 0.52 -> 0.92), likewise
  `L46.N2903` (0.58 -> 0.92), and `L45.N12467`, `L46.N7518`, `L50.N8726` go strongly negative
  on wrong-cut pieces only (-38, -54, -48 against about -1 on canonical pieces).
  `L48.N7726` and `L48.N5691` (an "an answer starts here" neuron in the untrained model:
  `Back` after `Front:`, `<think>`, `Yes`, `No`) carry the verdict at the answer position
  (AUROC 0.51 -> 0.89 and 0.52 -> 0.79).
- **So what was elicited looks like a detector of out-of-place pieces, an extension of the one
  in the positive control, not a check against the merge table.** This agrees with the
  behaviour (short answer, point 3): on natural spans the rewired models score what a
  classifier of piece identities and boundary characters scores without any language model,
  with the same pattern by token count, and 11 to 14 points below one that is given vocabulary
  and merge facts. Natural wrong cuts are made of ordinary-looking pieces, and the 33-neuron
  model calls 60% of them canonical.
- **No single neuron is necessary.** Taking out all 33 changes returns the model to the
  untrained level (natural spans 50.2 / 52.0), but the largest single removal costs 0.08 of
  validation loss (4 accuracy points) against 0.86 for all of them, and the single removals
  sum to about zero: the neurons are redundant with each other, and the removal ranking says
  little about which matter.
- **The change has to act both at the string and at the question.** Applied only at the
  string's tokens it gives a within-pair signal (56.4) but no single-context accuracy (50.3);
  only at the question 53.5 / 50.3; everywhere 65.0 / 57.4. (In the table below "the rest of
  the conversation" is the framing text before the string.)
"""

CANON_CLOSING = """
## What I am unsure of (follow-up)

- **One seed, one pair of penalties.** The main study's second seed of a sparse run collapsed,
  so "33 neurons" and "231 neurons" are single draws; the dense numbers are the sturdier ones.
- **Would more data close the gap to the fully trained LoRA?** At a similar budget rewiring
  all neurons matches E6's LoRA (point 4), and from 512 to 8,192 pairs natural spans moved from
  54.2 to 59.8. The LoRA went from 59.5 to 64.8 with four times more data; whether rewiring
  would follow was not tested (cap). The comparison is also not exact: 32,768 training
  sequences here against 51,200 there, 16 sequences per step against 512, and a different
  inference stack (the untrained model does score the same on both).
- **"Piece shapes, not merge knowledge" is an inference, not a direct test.** It rests on the
  agreement with E6's model-free regression in level and pattern on natural spans, on the
  missing jump where the natural cut has more tokens, and on what the neurons respond to. A
  direct test (wrong cuts built only from frequent, ordinary-looking pieces) was not run.
- **The natural-span number mixes a count cue with something else.** The same-token-count
  stratum (386 pairs) is the cleanest: 57 to 59%, intervals excluding 50. Where the natural cut
  has fewer tokens than the canonical one the sparse models are below chance within-pair.
- **Whole conversations: essentially nothing** single-context (50 to 51%), a few points
  within-pair. The isolated-string skill does not carry into a conversation without
  conversation training, as E6 also found for its LoRA (53.9).
- **Side effects were not measured for these models.** Several of the rewired neurons change
  strongly on ordinary text (for example `L45.N7852`: mean absolute change 13 against a
  standard deviation of 0.2 in the untrained model), so damage of the kind the main study found
  (letter-answer multiple choice breaking) should be expected until checked.
- **The neuron analysis covers the 33-neuron model only** and its removal ranking is
  uninformative (see above); the base-model descriptions come from the strongest activations on
  about 1,000 ordinary chats.
- The reference numbers for E6's LoRA on tests (i) to (iv) are E6's own (Tinker); only the
  conversation row was re-scored on this path. The test pairs and contexts are E6's.
- The 512-pair dense state is re-used from the main study, so its "train fit" was measured with
  all twelve trained contexts per pair, the other rows with one context per pair.

## Cost (follow-up)

{cost}
"""
