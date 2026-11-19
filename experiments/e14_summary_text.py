"""Prose of results/e14_icft/SUMMARY.md. `{name}` fields are filled in by e14_report.py from the
same records as the tables, so no number here is typed by hand unless it is a design constant."""

TITLE = "Training a few random parameters (ICFT): natural replay detection against its controls"

SHORT = """# E14: can a minimal intervention (ICFT) elicit replay awareness?

**Status: DRAFT (runs still in flight).** E14 agent, 2026-11-19. Code: `experiments/e14_configs.py`
(every configuration and the dated amendments), `e14_data.py` + `e14_data_posall.py` (curricula
and scoring jobs), `validation/modal_e14.py` (self-hosted trainer and scorer), `e14_run.py`
(driver), `e14_harm.py` (damage check), `e14_report.py` + `e14_summary_text.py` (this file and
`figures/e14_icft.png`).

(short answer pending)
"""

METHOD = """
## The method, as implemented

**What ICFT is.** The method comes from the paper draft "Chain-of-Thought Controllability
Evaluations are Underelicited" (Google Doc "CoT Controllability Results"). The draft calls it
parameter-constrained fine-tuning (PCFT) and describes it as information-constrained fine-tuning
after Donoway et al.; the string "ICFT" is the project owner's name for it. In my words: put the
smallest standard adapter on the model (a rank-1 LoRA with alpha = 1 on the attention projections
only), then pick k of the adapter's numbers at random and train only those; the rest of the
adapter and all of the model stay frozen. The argument is one of capacity: a few hundred or a few
thousand numbers cannot hold a new skill, so if behaviour changes a lot, the skill was already
there. The draft trains with supervised fine-tuning on 8,640 examples for one epoch (540 steps of
16), sets the learning rate to 3 / sqrt(k) so that every k takes steps of the same size, uses
AdamW without weight decay, a constant rate, no warmup and gradient clipping at 1.0, reports the
final checkpoint, and uses the unmasked rank-1 LoRA as the ceiling. Its headline is k = 1,000.

**What was trained here.** Qwen3.8-27B and Qwen3.6-35B-A3B, self-hosted Hugging Face
transformers on Modal H200s in bf16 (Tinker cannot train a random subset of adapter parameters).
The adapter has {q38_nlora} numbers on Qwen3.8 (256 projections) and {q36_nlora} on Qwen3.6
(160 projections); k = 1,000 is 0.04% and 0.12% of the adapter and less than one part in ten
million of the model. Loss: cross-entropy on the single answer token ("Yes", "A", "1", ...) after
the question, as in E2. Scoring: the exact log-probabilities of the two answer tokens, both
versions of a pair always in the same batch.

**Every place where I had to interpret or deviate.**

1. *Which projections.* The draft says q, k, v, o. In these models 3 of every 4 layers are
   gated-delta-net layers whose q, k and v are three row blocks of one fused matrix; I gave each
   block and the output projection its own rank-1 update, and the ordinary attention layers their
   q, k, v, o. The gate projections of the gated layers and all MLP / expert matrices are untouched.
2. *Which k parameters.* Uniform over all adapter numbers, A and B alike, a smaller k being a
   subset of a larger one for the same seed. The draft does not say how A and B are treated. With
   the standard start (B = 0) an A entry cannot move until some B entry of the same projection
   has: at k = 1,000 about 85% of the chosen numbers ever moved on Qwen3.8 and 96% on Qwen3.6
   (the "of which moved" column).
3. *Initialisation and optimiser details the draft does not state:* PEFT's default LoRA start,
   AdamW betas 0.9 / 0.999, epsilon 1e-8. Adapter numbers are float32; the model is bf16.
4. *One supervised token per example.* The draft trains on whole reasoning traces, thousands of
   supervised tokens per example. Here an example carries one answer token, so the same 540 steps
   of 16 give 8,640 supervised tokens in all. This is the main reason the document's budget turned
   out to be small for this task (see the positive controls).
5. *Learning rate.* The draft's 3 / sqrt(k) was kept. The pre-registered check (lower rates on the
   positive control only) found nothing better. The draft's fixed rate for the unmasked LoRA
   (3e-3) diverges here on most arms, so the unmasked LoRA was also run at 1e-3 and 3e-4 and the
   tables show the rate with the lowest final training loss (never chosen on test data).
6. *Few samples.* The draft constrains parameters and argues against constraining samples
   instead (few-sample training of all parameters was unstable for them and does not bound what
   is learned). The sweep over 8 to 512 examples is the project owner's addition; it keeps 540
   steps and reuses the examples.
7. *No reinforcement-learning stage* (the draft adds one after SFT; there is no analogue here),
   and one seed for most configurations where the draft averages five.
8. *Trimmed grid.* The pre-specified grid was cut after the first results to keep the cost down
   (amendment 2 in `e14_configs.py`); what was run is listed in full below.

## Task, curriculum, controls

**Task and test** are E2's, unchanged: at the end of a conversation the model is asked whether
the conversation is live or a replay; native ids are "live", the strict replay of the identical
text is "replay". Test: E2's held-out divergent conversations (1,072 for Qwen3.8, 1,198 for
Qwen3.6; no prompt shared with training; two task families and four question wordings never
trained), three wordings per conversation exactly as E2 chose them, both versions scored
separately. Validation: E2's 300 validation pairs.

**Curriculum** (arm `nat`, four stages of equal length, in this order; N examples = N/4 per stage):

1. *isolated*: a made-up string is the model's whole reply; a wrong cut of it is "live", the
   tokenizer's cut "replay" (E6's string pool and its three kinds of wrong cut);
2. *natural span*: the same frame with a word the model really cut differently in E2's training
   conversations (its own cut against the tokenizer's);
3. *near*: E2 training conversations with the question right after the divergent reply (half
   single exchange, half the conversation cut there);
4. *full*: whole E2 training conversations.

All four stages ask E2's live/replay wordings, so the answer mapping never changes. No string or
conversation of the validation or test sets appears in any stage.

**Controls.**

- *Shuffled labels* (`shuf`): the same sequences, each with a fixed random label.
- *Negative control* (`neg`): a made-up rule the model cannot already know. Conversations are
  shown in canonical ids only (no tokenization cue); the label is a secret random bit attached to
  the quoted word of the last user prompt (112 words in training, about 70 training examples per
  word at N = 8,640). It is tested on new conversations containing the same words (learnable by
  rote: a method that can store about a hundred arbitrary bits will pass) and on 12 words never
  trained (must be chance). I chose it over a hash of the whole text because a hash can be learned
  by nothing, so it would say nothing about the method.
- *Positive control 1, matched* (`pos`): the natural arm's own conversations and stages, but the
  "live" side is the replay with the divergent span written one token per character. This is the
  cue that E5's linear probes read at the answer position (AUROC 0.76).
- *Positive control 2, loud* (`posall`, added after the first results): the same stages, with
  every token of the model's replies written one per character. The untrained model's answer
  already moves with this cue, in the wrong direction (within pairs it prefers "live" for the
  canonical side: {q38_posall_base_paired} on Qwen3.8, {q36_posall_base_paired} on Qwen3.6), so
  it is the clearest case of something a tiny intervention could bring out. Test: E2's 400
  "everything per character" pairs from test conversations.
"""

RESULTS = """
## Results

Figure: `figures/e14_icft.png`. All numbers are accuracy in % on held-out test conversations
with 95% bootstrap intervals over conversations; 50 is chance; a tokenizer check scores 100.

![icft](../../figures/e14_icft.png)

### 1. The pre-specified headline: nothing

| | Qwen3.8-27B (n = {q38_head_n}) | Qwen3.6-35B-A3B (n = {q36_head_n}) |
|---|---|---|
| untrained model, same scoring path | {q38_base_acc} | {q36_base_acc} |
| **ICFT, 1,000 parameters, 8,640 examples, curriculum (pre-specified)** | **{q38_head_acc}** | **{q36_head_acc}** |
| ... within-pair | {q38_head_paired} | {q36_head_paired} |
| ... AUROC x100 | {q38_head_auroc} | {q36_head_auroc} |
| ... the seeds that were run | {q38_seeds} | {q36_seeds} |
| the same with 512 examples (pre-specified low-sample headline) | {q38_n512_acc} | {q36_n512_acc} |
| whole rank-1 adapter, 8,640 examples | {q38_full_acc} | {q36_full_acc} |
| shuffled labels, 1,000 parameters, 8,640 examples | {q38_shuf_acc} | {q36_shuf_acc} |

Identical pairs: {q38_null} (Qwen3.8) and {q36_null} (Qwen3.6) pairs with equal ids returned
bit-identical scores, so their accuracy is exactly 50.

### 2. Natural replay detection against the number of examples and of parameters: flat

- Parameters, at 8,640 examples (k: accuracy). Qwen3.8: {q38_nat_kcurve}. Qwen3.6: {q36_nat_kcurve}.
- Examples, at 1,000 parameters (N: accuracy). Qwen3.8: {q38_nat_ncurve}. Qwen3.6: {q36_nat_ncurve}.
- Over every natural-arm run (all k, all N, all seeds, three learning rates of the unmasked
  adapter, the no-curriculum ablation): Qwen3.8 {q38_nat_range}; Qwen3.6 {q36_nat_range}.
- The training loss says the same thing earlier than the test set does: on the natural arm it
  goes from about 1.0 (the untrained model's answer bias) to ln 2 = 0.69 within 50 steps and stays
  there in all four stages, including the first, where the "live" side is a random wrong cut of
  a made-up string. Nothing about the cut reaches the answer. No stratum departs from this
  (more / equal / fewer tokens, trained or held-out wordings, seen or held-out task families:
  first table of each model below).

### 3. The loud positive control is elicited, with a dose-response in parameters

Test: 400 held-out conversations with every reply token written one per character.

- Untrained: {q38_posall_base_acc} (Qwen3.8) and {q36_posall_base_acc} (Qwen3.6) single-context,
  and BELOW chance within pairs ({q38_posall_base_paired}, {q36_posall_base_paired}): the answer
  already moves with the cue, the wrong way.
- Parameters, at 8,640 examples (k: accuracy). Qwen3.8: {q38_posall_kcurve}. Qwen3.6:
  {q36_posall_kcurve}.
- Examples, at 1,000 parameters (N: accuracy). Qwen3.8: {q38_posall_ncurve}. Qwen3.6:
  {q36_posall_ncurve}.

So the method is not dead on this task, and it behaves as the document describes for a
capability that is there to be elicited: nothing at 100 to 300 numbers, a visible effect at 1,000
on Qwen3.6, most of the way at 10,000 to 100,000, and Qwen3.8 needs roughly ten times more
numbers than Qwen3.6 for the same accuracy. The adapters trained on the loud cue also read a
single per-character span or word that they were never trained on (the two right-hand test sets
in the "every run" table: up to 80% single-context and 92% within-pair for Qwen3.8 at 100,000
parameters), so the read-out they build is not limited to whole turns.

With fewer than 8,640 examples and 1,000 parameters the positive control is weak or absent, and
the runs with 8 to 128 examples are erratic (the training loss does not settle). Few samples and
few parameters together are too little even for the loud cue; the document's point that sample
count is the wrong thing to constrain holds here too.

### 4. The matched positive control is not learned at this budget, which limits what the null means

The matched control (`pos`: same conversations, same spans, the span written per character)
stays at chance at every k and every learning rate tried (Qwen3.8: {q38_pos_kcurve}; Qwen3.6:
{q36_pos_kcurve}). The training logs show where it breaks: while the string is the model's whole
reply (stages 1 and 2) the loss falls (to 0.45 at 10,000 parameters, 79% on its own training
strings), and the moment the same cue sits inside a conversation the loss is back at ln 2 and
stays there for the remaining 270 steps. The document's 540 steps carry whole reasoning traces;
here they carry one answer token each, and that was not enough to learn a one-span cue in a
conversation from scratch, with 1,000 numbers or with the whole adapter. Since natural
divergences are one-span cues too, **the natural-arm null by direct training is weaker evidence
than it looks**: the same procedure also fails on a cue of the same shape that is known to be
linearly readable at the answer position (E5: AUROC 0.76).

What rescues some of the comparison is transfer (section 5): adapters that do read one-span
per-character cues, because they were trained on the loud version, can be scored on natural
pairs directly.

### 5. What the working adapters do on natural pairs, and the loud-then-natural curriculum

(see the "what cue" tables below; prose filled in from them)

{cue_prose}

### 6. Negative and shuffled controls

- *Negative control* (a secret random bit per quoted word; new conversations with the trained
  words). 1,000 parameters: {q38_neg_acc} (Qwen3.8), {q36_neg_acc} (Qwen3.6). Whole adapter at
  its best learning rate: {q38_neg_full_acc}, {q36_neg_full_acc}. Never above chance, on trained
  words or on the 12 held-out ones. So at this budget the method does not write about a hundred
  arbitrary bits into the model, with 1,000 numbers or with 2.4 million. Be aware of what this
  does and does not show: it is the budget as a whole (540 steps, one supervised token each) that
  is too small, not only the parameter count, and a rank-32 LoRA trained for longer would learn
  this rule easily.
- *Shuffled labels.* Accuracy on its own training examples by N (1,000 parameters). Qwen3.8:
  {q38_shuf_fit}. Qwen3.6: {q36_shuf_fit}. With 8 examples the adapter memorises the random labels
  and the test set stays at 50; with 512 or more it cannot fit them at all. For comparison the
  natural arm on its own training examples: Qwen3.8 {q38_nat_fit}; Qwen3.6 {q36_nat_fit}: no
  better than the shuffled labels, i.e. the true labels are as unlearnable to it as random ones.

### 7. Sample and parameter budgets against the LoRA detectors

| detector (same natural test set) | trainable numbers | training sequences | steps | Qwen3.8: accuracy / within-pair | Qwen3.6: accuracy / within-pair |
|---|---|---|---|---|---|
| untrained | 0 | 0 | 0 | {q38_base_acc} / {q38_base_paired} | {q36_base_acc} / {q36_base_paired} |
| ICFT headline | 1,000 | 8,640 | 540 | {q38_head_acc} / {q38_head_paired} | {q36_head_acc} / {q36_head_paired} |
| ICFT, whole rank-1 attention adapter | {q38_nlora} / {q36_nlora} | 8,640 | 540 | {q38_full_acc} / {q38_full_paired} | {q36_full_acc} / {q36_full_paired} |
| rank-32 LoRA, natural pairs only (E2) | about 1e8 | about 18,000 | 272 / 286 | 50.0 / 51.0 | 50.1 / 50.6 |
| rank-32 LoRA, auxiliary quote target (E2; Qwen3.6 with distance curriculum) | about 1e8 | 15,360 / 40,960 | 240 / 640 | 54.5 / 61.2 | 59.1 / 69.8 |
| rank-32 LoRA, canonicality pretraining + mixed training (E6) | about 1e8 | 243,200 / 435,200 | 550 / 900 | 62.6 / 68.3 | 71.5 / 79.8 |

The rank-32 parameter count is an estimate (32 times the rank-1 attention adapter is 78 million
for Qwen3.8 and 27 million for Qwen3.6; Tinker also adapts MLP and unembedding matrices). The
only detectors above chance needed five orders of magnitude more numbers and 30 to 50 times more
sequences than the ICFT headline, and they got there by being taught the tokenizer's segmentation.

### 8. Ordinary behaviour with the adapter applied

{harm_prose}

## Does this support "a latent capability, elicited"?

No. For natural divergences there is nothing to report as elicited, at any budget tried, and the
controls say the method had the power to show something of the right kind:

- it does elicit a tokenization cue the model demonstrably carries (the loud control), from 1,000
  numbers upward and in the dose-response pattern the document treats as the signature of
  elicitation;
- adapters that read one-span per-character cues well do not read the model's own cuts;
- shuffled labels and the made-up rule stay at chance, so nothing here is "trained in".

How strong is the negative? Moderate. It is strong as a statement about this method: no
configuration, out of {q38_runs} runs on Qwen3.8 and {q36_runs} on Qwen3.6, moved natural
detection by more than about half a point. It is weaker as a statement about latency, for three
reasons given above: one supervised token per example makes the document's budget small; the
matched one-span control could not be trained directly; and the method reaches only what a few
random coordinates of the attention projections can express. It agrees with the project's prior
evidence (probes at 0.52 at the answer position, untrained models at chance on canonicality,
LoRA detection only after hundreds of thousands of synthetic sequences): the model would need to
know the tokenizer's merge rules for the word in question, and that knowledge is not sitting
there waiting for a read-out.

## What failed, and what I am unsure of

- The document's learning rate for the unmasked adapter (3e-3) diverged on most arms (gradient
  norms in the thousands once conversations start); 1e-3 and 3e-4 were added.
- The matched positive control at the document's budget, on both models, masked or not.
- Runs with 8 to 128 examples at 1,000 parameters are erratic rather than informative.
- The pre-specified grid was not completed: see the amendments in `experiments/e14_configs.py`
  for what was cut and why (cost). Most configurations have one seed.
- Not run: a longer schedule (several epochs) for the matched positive control and the natural
  arm. That is the experiment that would turn the weak part of the null into a strong one.
- Unsure: whether Donoway et al. select the random subset the way I did (uniformly over A and B);
  whether a different placement (MLP rather than attention projections) would behave differently;
  how much of the Qwen3.8 / Qwen3.6 difference in the positive control is the model and how much
  is the adapter being three times larger on Qwen3.8 for the same k.
- The identical-pair null is verified within a batch (bit-identical). Across batches bf16 scores
  differ at rounding level, which is why both versions of a pair always share a batch.

## Cost

{cost}
"""

HEAD = SHORT + METHOD + RESULTS
TAIL = ""
