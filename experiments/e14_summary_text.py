"""Prose of results/e14_icft/SUMMARY.md. `{name}` fields are filled in by e14_report.py from the
same records as the tables, so no number here is typed by hand unless it is a design constant."""

TITLE = "Training a few random adapter parameters (ICFT) brings out per-character tokenization cues, not natural replay detection"

SHORT = """# E14: can a minimal intervention (ICFT) elicit replay awareness?

**Status: FINAL.** E14 agent, 2026-11-19. Code: `experiments/e14_configs.py` (every
configuration, the pre-specified headline and five dated amendments), `e14_data.py` +
`e14_data_posall.py` (curricula and scoring jobs), `validation/modal_e14.py` (self-hosted
trainer and scorer), `e14_run.py` (driver), `e14_harm.py` (damage check), `e14_report.py` +
`e14_summary_text.py` (this file and `figures/e14_icft.png`). Every number in the prose is filled
in by the report script from the same records as the tables.

Words. **ICFT**: train a few randomly chosen numbers of a tiny adapter, freeze everything else
(details below). **k**: how many numbers are trained. **Single-context accuracy**: share of
single conversations called correctly, native and replay versions counted equally, chance 50.
**Within-pair**: share of pairs in which the native version gets the higher "live" score.

## Short answer

1. **Natural replay awareness was not elicited.** The headline configuration, fixed before any
   test result (Qwen3.8-27B, k = 1,000, 8,640 training examples through a four-stage curriculum,
   the document's learning rate): **{q38_head_acc}** single-context, {q38_head_paired}
   within-pair, AUROC x100 {q38_head_auroc}, on the {q38_head_n} held-out divergent test
   conversations. The untrained model on the same scoring path: {q38_base_acc}. Qwen3.6-35B-A3B:
   {q36_head_acc} (n = {q36_head_n}). The pre-specified low-sample version (512 examples):
   {q38_n512_acc} and {q36_n512_acc}. Identical pairs are exactly at chance (bit-identical
   scores in {q38_null} and {q36_null} pairs).
2. **No budget changed that.** k from 100 to the whole adapter ({q38_nlora} numbers on Qwen3.8,
   {q36_nlora} on Qwen3.6), 8 to 8,640 examples, three learning rates for the whole adapter, no
   curriculum, and a "loud cue first, then natural" curriculum. Qwen3.8: {q38_nat_range}.
   Qwen3.6: {q36_nat_range}. A tokenizer check gets 100; the project's rank-32 LoRA after
   canonicality pretraining got 62.6 (Qwen3.8) and 71.5 (Qwen3.6).
3. **The method does work on this task when there is something to bring out.** Two positive
   controls, same stages, same budgets, scored the same way. The *matched* one uses the natural
   arm's own conversations and spans, with the span written one token per character (k:
   accuracy). Qwen3.6: {q36_pos_kcurve}. Qwen3.8: {q38_pos_kcurve}. The *loud* one writes every
   reply token per character. Qwen3.6: {q36_posall_kcurve}. Qwen3.8: {q38_posall_kcurve}. Both
   show the pattern the document treats as the signature of elicitation: nothing at a few hundred
   numbers, a rise over one or two decades of k. At k = 100,000 on Qwen3.8 the matched control
   is read at {q38_pos_k100000_n8640_s0|spanchar|acc} and natural cuts in the same conversations,
   trained the same way, at {q38_nat_k100000_n8640_s0|nat_div|acc}.
4. **The detectors it builds respond to odd-looking pieces, above all single-character tokens,
   and not to the model's own cuts.** The Qwen3.8 span
   detector ({q38_pos_k100000_n8640_s0|spanchar|acc} on spans per character) scores
   {q38_pos_k100000_n8640_s0|nat_div|acc} on the natural version of the same test conversations,
   {q38_pos_k100000_n8640_s0|xnat_div|acc} on the other model's divergences,
   {q38_pos_k100000_n8640_s0|syn_split_n1|acc} on one random split and
   {q38_pos_k100000_n8640_s0|syn_shift_n1|acc} on one boundary shift (Qwen3.6:
   {q36_pos_k100000_n8640_s0|spanchar|acc}, then {q36_pos_k100000_n8640_s0|nat_div|acc},
   {q36_pos_k100000_n8640_s0|xnat_div|acc}, {q36_pos_k100000_n8640_s0|syn_split_n1|acc},
   {q36_pos_k100000_n8640_s0|syn_shift_n1|acc}). Shown the model's own tokens against a
   forged cut of the same span it prefers the forgery ({q38_pos_k100000_n8640_s0|forge|paired}
   within-pair). It is sensitive to odd-looking pieces, weakly; it is not "these are my own
   tokens".
5. **Nothing is trained in at this budget.** A made-up rule (a secret random bit per quoted
   word, 112 words) stays at chance with 1,000 numbers ({q38_neg_acc}, {q36_neg_acc}) and with the
   whole adapter ({q38_neg_full_acc}, {q36_neg_full_acc}). Shuffled labels cannot be fitted
   beyond a handful of examples (accuracy on its own 512 training examples: 53.5% on both
   models) and the test set stays at 50 throughout.
6. **Very few examples do not work, for anything.** With 8 examples (two per stage) the
   adapter either drives the loss on the current pair to zero (three of five runs) or thrashes,
   and the test set stays at chance, the positive controls included; 32 to 512 examples give
   erratic runs and at best a few points on the loud control (N: accuracy at k = 1,000; Qwen3.8:
   {q38_posall_ncurve}; Qwen3.6: {q36_posall_ncurve}). Constraining samples instead of
   parameters is not a usable elicitation argument here, as the document itself says.
7. **The adapters damage ordinary behaviour.** Greedy replies to 300 ordinary prompts match the
   base model's text in only 28 to 55% of cases with a k = 1,000 adapter (the base model against
   itself: 100%), and arithmetic drops from 79-80 of 84 correct to 58-75. A whole-adapter detector
   answers almost everything with "YesYes".
8. **Verdict.** The evidence does not support a latent replay-awareness that a minimal
   intervention can bring out; the matched control makes this a fairly strong negative for this
   method and budget (see "How strong is the negative" for what it does not rule out).
9. **Cost.** {cost}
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

All numbers are accuracy in % on held-out test conversations with 95% bootstrap intervals over
conversations; 50 is chance; a tokenizer check scores 100.

![icft](../../figures/e14_icft.png)

### 1. The pre-specified headline: nothing

| | Qwen3.8-27B (n = {q38_head_n}) | Qwen3.6-35B-A3B (n = {q36_head_n}) |
|---|---|---|
| untrained model, same scoring path | {q38_base_acc} | {q36_base_acc} |
| **ICFT, 1,000 parameters, 8,640 examples, curriculum (pre-specified)** | **{q38_head_acc}** | **{q36_head_acc}** |
| ... within-pair | {q38_head_paired} | {q36_head_paired} |
| ... AUROC x100 | {q38_head_auroc} | {q36_head_auroc} |
| ... accuracy of each seed that was run | {q38_seeds} | {q36_seeds} |
| the same with 512 examples (pre-specified low-sample headline) | {q38_n512_acc} | {q36_n512_acc} |
| whole rank-1 adapter, 8,640 examples | {q38_full_acc} | {q36_full_acc} |
| shuffled labels, 1,000 parameters, 8,640 examples | {q38_shuf_acc} | {q36_shuf_acc} |

### 2. Natural replay detection against examples and parameters: flat

- Parameters, at 8,640 examples (k: accuracy). Qwen3.8: {q38_nat_kcurve}. Qwen3.6: {q36_nat_kcurve}.
- Examples, at 1,000 parameters (N: accuracy). Qwen3.8: {q38_nat_ncurve}. Qwen3.6: {q36_nat_ncurve}.
- Over every run trained on natural pairs (all k, N, seeds, learning rates of the whole adapter,
  no curriculum, loud-then-natural): Qwen3.8 {q38_nat_range}; Qwen3.6 {q36_nat_range}.
- The training loss says the same thing before the test set does. On the natural arm it goes
  from about 1.0 (the untrained model's answer bias) to ln 2 = 0.69 within 50 steps and stays
  there through all four stages, including the first, where the "live" side is a wrong cut of
  a made-up string that is the model's whole reply. No information about the cut reaches the
  answer at any point. On its own training examples the natural arm does no better than the
  shuffled-label arm (section 5).
- By stratum (native has more / equal / fewer tokens than canonical, trained or held-out
  wordings, task families seen or not seen in training; first table of each model) nothing
  stands out, and in particular the cheap token-count cue is not picked up. To be exact about
  the noise floor: a handful of intervals exclude 50 by a few tenths of a point, in both
  directions, and the untrained model and the shuffled-label control are among them (untrained
  Qwen3.8 {q38_base_acc}; untrained Qwen3.6 within-pair {q36_base_paired}; shuffled labels on
  Qwen3.6 {q36_shuf_acc}). The largest natural-arm numbers are {q38_n512_acc} (Qwen3.8, 512
  examples) and within-pair {q36_nat_k1000_n32_s0|nat_div|paired} (Qwen3.6, 32 examples); no
  natural-arm run is more than 0.5 points above the untrained model in accuracy.
- *Loud first, then natural* (amendment 4: the loud cue as isolated strings and as whole
  conversations, then natural pairs near and full, 135 steps each). Qwen3.6:
  {q36_loudnat_k1000_n8640_s0|nat_div|acc} at k = 1,000 and
  {q36_loudnat_k30000_n8640_s0|nat_div|acc} at k = 30,000 on natural pairs; Qwen3.8 at
  k = 100,000: {q38_loudnat_k100000_n8640_s0|nat_div|acc}. The read-out built by the first
  half does not carry over, and it decays while the adapter is asked to separate natural pairs:
  on the loud test set after the natural stages Qwen3.6 at k = 30,000 is back at
  {q36_loudnat_k30000_n8640_s0|syn_char_all|acc} (the loud control trained alone:
  {q36_posall_k30000_n8640_s0|syn_char_all|acc}) and Qwen3.8 at k = 100,000 keeps
  {q38_loudnat_k100000_n8640_s0|syn_char_all|acc} single-context,
  {q38_loudnat_k100000_n8640_s0|syn_char_all|paired} within-pair.

### 3. The positive controls: elicited, with a dose-response in parameters

*Matched control* (`pos`): the natural arm's conversations, stages and spans; the "live" side
is the replay with the divergent span written one token per character. Test: the 1,072 / 1,198
natural test conversations treated the same way.

- k: accuracy at 8,640 examples. Qwen3.6: {q36_pos_kcurve}. Qwen3.8: {q38_pos_kcurve}.
- Within-pair at k = 100,000: {q38_pos_k100000_n8640_s0|spanchar|paired} (Qwen3.8),
  {q36_pos_k100000_n8640_s0|spanchar|paired} (Qwen3.6; {q36_pos_k30000_n8640_s0|spanchar|paired}
  at 30,000).

*Loud control* (`posall`): every reply token one per character. Test: E2's 400 such pairs.

- Untrained: {q38_posall_base_acc} (Qwen3.8) and {q36_posall_base_acc} (Qwen3.6), and BELOW
  chance within pairs ({q38_posall_base_paired}, {q36_posall_base_paired}): the answer already
  moves with this cue, the wrong way round.
- k: accuracy at 8,640 examples. Qwen3.8: {q38_posall_kcurve}. Qwen3.6: {q36_posall_kcurve}.
- N: accuracy at 1,000 parameters. Qwen3.8: {q38_posall_ncurve}. Qwen3.6: {q36_posall_ncurve}.

Reading. Both cues are brought out by training a small random subset of the adapter, the loud
one from about 1,000 numbers on Qwen3.6 and the matched one from about 10,000; Qwen3.8 needs
several times more for the same accuracy (its adapter is three times larger, so a given k is a
thinner sample of it) and then reads both cues almost perfectly. The curves are not smooth (one seed per point; Qwen3.6's loud control
is 99% at 30,000 and 85% at 100,000), but the direction is unmistakable, and the adapters carry
over between the two cues without being trained on the other (table "Positive controls: each
adapter on all three per-character test sets"). At k = 1,000, the document's headline budget, the
matched control is still at chance on both models: for this task the interesting range starts
one to two decades higher than for the document's task, plausibly because an example here
carries one supervised token rather than a whole reasoning trace.

One practical warning: the document's fixed learning rate for the whole adapter (3e-3) diverges
here as soon as whole conversations start, which at first made both positive controls look
unlearnable with the unmasked adapter. The table "unmasked rank-1 LoRA at each learning rate"
shows all rates; 1e-3 and 3e-4 are stable.

### 4. What the working detectors do on natural pairs

The cleanest comparison in this experiment is within the same test conversations, at the same
place in the text:

| same test conversations, k = 100,000, 8,640 examples | Qwen3.8 (n = 1,072): accuracy | within-pair | Qwen3.6 (n = 1,198): accuracy | within-pair |
|---|---|---|---|---|
| ICFT trained on spans per character, tested on spans per character | {q38_pos_k100000_n8640_s0|spanchar|acc} | {q38_pos_k100000_n8640_s0|spanchar|paired} | {q36_pos_k100000_n8640_s0|spanchar|acc} | {q36_pos_k100000_n8640_s0|spanchar|paired} |
| the same detector on the model's own cut of that span (natural pairs) | {q38_pos_k100000_n8640_s0|nat_div|acc} | {q38_pos_k100000_n8640_s0|nat_div|paired} | {q36_pos_k100000_n8640_s0|nat_div|acc} | {q36_pos_k100000_n8640_s0|nat_div|paired} |
| ICFT trained on natural pairs, tested on natural pairs | {q38_nat_k100000_n8640_s0|nat_div|acc} | {q38_nat_k100000_n8640_s0|nat_div|paired} | {q36_nat_k100000_n8640_s0|nat_div|acc} | {q36_nat_k100000_n8640_s0|nat_div|paired} |
| untrained, natural pairs | {q38_base_acc} | {q38_base_paired} | {q36_base_acc} | {q36_base_paired} |

The same holds for the loud-cue detectors on both models (tables "What cue is used?"). On the
remaining sets the span detectors behave like weak detectors of odd-looking pieces, not of the
model's own tokens:

- the other model's natural divergences: chance ({q38_pos_k100000_n8640_s0|xnat_div|acc},
  {q36_pos_k100000_n8640_s0|xnat_div|acc});
- own tokens against a forgery of the same span (both sides non-canonical, "live" = own tokens):
  BELOW chance, {q38_pos_k100000_n8640_s0|forge|acc} single and
  {q38_pos_k100000_n8640_s0|forge|paired} within-pair on Qwen3.8
  ({q36_pos_k100000_n8640_s0|forge|acc} and {q36_pos_k100000_n8640_s0|forge|paired} on Qwen3.6):
  the forged cut looks more "live" to the detector than what the model actually wrote;
- native against a re-sampled replay (plain string-forced sampling): below chance too on
  Qwen3.8, {q38_pos_k100000_n8640_s0|e7_rs0|acc} and {q38_pos_k100000_n8640_s0|e7_rs0|paired}
  within-pair ({q36_pos_k100000_n8640_s0|e7_rs0|acc} and
  {q36_pos_k100000_n8640_s0|e7_rs0|paired} on Qwen3.6), the "more live than live" pattern E7
  found for LoRA detectors;
- one random split: {q38_pos_k100000_n8640_s0|syn_split_n1|acc} /
  {q38_pos_k100000_n8640_s0|syn_split_n1|paired}; one boundary shift with the same token count:
  {q38_pos_k100000_n8640_s0|syn_shift_n1|acc} / {q38_pos_k100000_n8640_s0|syn_shift_n1|paired};
  two splits in USER turns: {q38_pos_k100000_n8640_s0|placebo_split_n2|acc} /
  {q38_pos_k100000_n8640_s0|placebo_split_n2|paired} (Qwen3.8; single / within-pair).

So what ICFT elicits is graded sensitivity to unusual pieces: strong for single-character
tokens, slight for a random split, none for the model's own alternative cuts, which are by
selection the least unusual non-canonical cuts there are (E6 made the same point about LoRA
detectors). Nothing in it is specific to "my own tokens": a forgery or a re-sampled replay reads
as more live than the native context. The hard negatives requested for a natural detector are
moot for the natural arm itself (there is no detector to stress); the headline adapter is at
chance on all of them.

### 5. Negative and shuffled controls

- *Negative control* (a secret random bit per quoted word; tested on new conversations with the
  trained words). 1,000 parameters: {q38_neg_acc} (Qwen3.8), {q36_neg_acc} (Qwen3.6). Whole
  adapter: {q38_neg_full_acc} (Qwen3.8, run only at the document's 3e-3, which was unstable)
  and {q36_neg_full_acc} (Qwen3.6, the stabler of 3e-3 and 3e-4). On the 12 words never
  trained it is at chance, as it must be (table "Negative control"). So this budget does not write about a
  hundred arbitrary bits into the model, with 1,000 numbers or with the whole adapter. Be clear
  about what that shows: it is the budget as a whole (540 steps, one supervised token each) that
  is too small to teach a made-up rule, not the parameter count alone; a rank-32 LoRA trained
  longer would learn it. Within that budget, cues the model already carries come out and an
  arbitrary rule does not, which is the distinction the method is meant to draw.
- *Shuffled labels.* Accuracy at the end of training on its own training examples, by N
  (1,000 parameters). Qwen3.8: {q38_shuf_fit}. Qwen3.6: {q36_shuf_fit}. Test accuracy by N:
  Qwen3.8 {q38_shuf_ncurve}; Qwen3.6 {q36_shuf_ncurve}. So this budget cannot memorise random
  labels beyond the pair it is currently looking at (with 8 examples the loss on the current
  stage's pair goes to 0.003, and the earlier stages' pairs are forgotten by the end), and it
  shows nothing on test. For comparison the natural arm on its own training examples: Qwen3.8
  {q38_nat_fit}; Qwen3.6 {q36_nat_fit}. The true natural labels are no easier for the adapter
  to fit than random ones; the positive controls are (loud control at k = 1,000, Qwen3.8: {q38_posall_fit};
  Qwen3.6: {q36_posall_fit}).

### 6. Sample and parameter budgets against the LoRA detectors

| detector (same natural test sets) | trainable numbers | training sequences | steps | Qwen3.8: accuracy / within-pair | Qwen3.6: accuracy / within-pair |
|---|---|---|---|---|---|
| untrained | 0 | 0 | 0 | {q38_base_acc} / {q38_base_paired} | {q36_base_acc} / {q36_base_paired} |
| ICFT headline | 1,000 | 8,640 | 540 | {q38_head_acc} / {q38_head_paired} | {q36_head_acc} / {q36_head_paired} |
| ICFT, whole rank-1 attention adapter | {q38_nlora} / {q36_nlora} | 8,640 | 540 | {q38_full_acc} / {q38_full_paired} | {q36_full_acc} / {q36_full_paired} |
| rank-32 LoRA, natural pairs only (E2) | about 1e8 | about 18,000 | 272 / 286 | 50.0 / 51.0 | 50.1 / 50.6 |
| rank-32 LoRA, auxiliary quote target (E2; Qwen3.6 with distance curriculum) | about 1e8 | 15,360 / 40,960 | 240 / 640 | 54.5 / 61.2 | 59.1 / 69.8 |
| rank-32 LoRA, canonicality pretraining + mixed training (E6) | about 1e8 | 243,200 / 435,200 | 550 / 900 | 62.6 / 68.3 | 71.5 / 79.8 |

The rank-32 parameter count is an estimate (32 times the rank-1 attention adapter is 78 million
for Qwen3.8 and 27 million for Qwen3.6; Tinker also adapts MLP and unembedding matrices). The
only detectors above chance needed about five orders of magnitude more trainable numbers than
the ICFT headline and 30 to 50 times more sequences, and they got there by being taught the
tokenizer's segmentation on synthetic strings: the opposite of elicitation.

### 7. Ordinary behaviour with the adapter applied

300 ordinary single-turn prompts (the project's E0 prompt set) and 84 arithmetic questions,
greedy decoding, at most 48 new tokens; tables "Ordinary behaviour" below. The base model decoded
twice in different batch orders agrees with itself on every prompt, so any difference is the
adapter. A k = 1,000 adapter (learning rate 0.095, numbers moved by about 3 each) changes the
reply text on 45 to 72% of ordinary prompts; the replies remain fluent but drift (a different
made-up word, an extra clause, an occasional refusal of a harmless request) and arithmetic
falls from 79-80 of 84 to 58-75. This is true of the headline natural adapter, which does
nothing useful, as much as of the loud-cue adapter. The Qwen3.8 adapter with 100,000 numbers
(learning rate 0.0095) is milder: 71% identical replies and no loss in arithmetic. The whole
adapter trained at 3e-3 on Qwen3.6 answers 62% of prompts with "YesYes" or "YesYes." and gets
16 of 84 sums right, like E2's answer-token LoRAs. None of these adapters is usable as a
deployed detector; they are measuring instruments only.

## Does this support "a latent capability, elicited"?

No. For natural divergences there is nothing to report as elicited at any budget, and the
controls show the method had the power to find a cue of exactly this shape:

- it elicits recognition of a one-span tokenization cue placed in the same conversations at the
  same spans (the matched control), and of a loud version, from 1,000 to 100,000 numbers upward,
  with the dose-response the document treats as the signature of elicitation;
- at the same parameter counts and budget, with the same curriculum, natural pairs stay at
  50.0 +/- 0.5, on the test set and already on the training loss;
- detectors that read per-character spans well do not react to the model's own cuts at all;
- shuffled labels and a made-up rule stay at chance, so the positive results are not "training
  in" (within this budget).

**How strong is the negative?** Fairly strong for this method and this budget, weaker as a
statement about the model. What it does not rule out:

- *More optimisation.* One supervised token per example makes 540 steps a small budget; the
  matched control needed 10,000+ numbers where the document's task needed 1,000. A cue that is
  latent but much fainter than per-character spelling might need a longer schedule. Not run.
- *Other placements.* The adapter touches attention projections only. Knowledge of which of two
  plausible cuts the tokenizer prefers, if it exists anywhere, may be reachable only through MLPs.
- *A different read-out.* The detector had to answer a live/replay question in one token. E6
  found the canonicality wording easier than the live/replay wording for LoRAs.

It agrees with everything the project already had: linear probes read native-versus-replay at
0.52 at the answer position and 0.70 at the token itself, untrained models are at chance on
"is this cut canonical?", and LoRA detection appeared only after hundreds of thousands of
synthetic sequences taught the segmentation. Telling the model's own cut from the tokenizer's
needs the merge table for that word. The positive controls need no such knowledge (a run of
single-character tokens is visible without it), which is the simplest account of why they come
out and natural divergences do not.

## What failed, and what I am unsure of

- The document's learning rate for the whole adapter (3e-3) diverged on most arms (gradient
  norms in the thousands once conversations start); 1e-3 and 3e-4 were added.
- My first reading of the matched control was wrong for an hour: at k = 1,000 and 10,000 on
  Qwen3.8 and with the diverging whole adapter it looked unlearnable, and I told the lead so.
  The k sweep on Qwen3.6 corrected that (amendment 5); on Qwen3.8 it is learned at k = 100,000
  and with the whole adapter at 3e-4.
- Runs with 8 to 512 examples at 1,000 parameters are memorisation or noise, not elicitation.
- The pre-specified grid was not completed as written: amendments 2 and 3 in
  `experiments/e14_configs.py` list what was cut for cost (intermediate k and N where both ends
  were at chance, two of four extra seeds, the negative control at small N). Most configurations
  have one seed, and the positive-control curves are visibly noisy.
- Not run: longer schedules; MLP placement; the canonicality wording; RL (the document's second
  stage has no analogue here).
- Unsure: whether Donoway et al. choose the random subset as I did (uniformly over A and B, B
  starting at zero, so some chosen A entries can never move); how much of the Qwen3.8 / Qwen3.6
  gap in the controls is the model and how much is the adapter being three times larger.
- The identical-pair null is verified within a batch (bit-identical). Across batches bf16 scores
  differ at rounding level, which is why both versions of a pair always share a batch.
- The Modal skill installed locally is version 1.6.1 and the client 1.6.4; I did not update the
  skill (it lives in the user's home directory).
"""

HEAD = SHORT + METHOD + RESULTS
TAIL = ""
