# E14: can a minimal intervention (ICFT) elicit replay awareness?

**Status: FINAL, with a follow-up appended** (the canonicality task, amendment 6: its own
section after "What failed"; its headline is also a null on natural spans, but synthetic wrong
cuts are read). E14 agent, 2026-11-19. Code: `experiments/e14_configs.py` (every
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
   the document's learning rate): **50.0 [49.7, 50.3]** single-context, 50.6 [49.4, 52.0]
   within-pair, AUROC x100 50.0 [49.8, 50.3], on the 1072 held-out divergent test
   conversations. The untrained model on the same scoring path: 50.2 [50.0, 50.4]. Qwen3.6-35B-A3B:
   49.9 [49.4, 50.4] (n = 1198). The pre-specified low-sample version (512 examples):
   50.5 [50.2, 50.8] and 49.7 [49.3, 50.2]. Identical pairs are exactly at chance (bit-identical
   scores in 16,000 of 16,000 and 21,000 of 21,000 pairs).
2. **No budget changed that.** k from 100 to the whole adapter (2,424,832 numbers on Qwen3.8,
   829,440 on Qwen3.6), 8 to 8,640 examples, three learning rates for the whole adapter, no
   curriculum, and a "loud cue first, then natural" curriculum. Qwen3.8: 11 runs, accuracy 49.9 to 50.5, within-pair 49.0 to 51.0.
   Qwen3.6: 18 runs, accuracy 49.6 to 50.6, within-pair 48.6 to 52.2. A tokenizer check gets 100; the project's rank-32 LoRA after
   canonicality pretraining got 62.6 (Qwen3.8) and 71.5 (Qwen3.6).
3. **The method does work on this task when there is something to bring out.** Two positive
   controls, same stages, same budgets, scored the same way. The *matched* one uses the natural
   arm's own conversations and spans, with the span written one token per character (k:
   accuracy). Qwen3.6: 1,000: 49.8; 10,000: 63.5; 30,000: 92.4; 100,000: 87.6; whole adapter: 79.9. Qwen3.8: 1,000: 50.0; 10,000: 50.3; 100,000: 96.8; whole adapter: 98.1. The *loud* one writes every
   reply token per character. Qwen3.6: 100: 49.2; 300: 49.4; 1,000: 62.3; 3,000: 75.5; 10,000: 80.5; 30,000: 99.0; 100,000: 85.2; whole adapter: 99.9. Qwen3.8: 100: 48.8; 1,000: 52.5; 10,000: 60.6; 100,000: 99.9; whole adapter: 99.8. Both
   show the pattern the document treats as the signature of elicitation: nothing at a few hundred
   numbers, a rise over one or two decades of k. At k = 100,000 on Qwen3.8 the matched control
   is read at 96.8 [96.3, 97.4] and natural cuts in the same conversations,
   trained the same way, at 50.1 [49.7, 50.6].
4. **The detectors it builds respond to odd-looking pieces, above all single-character tokens,
   and not to the model's own cuts.** The Qwen3.8 span
   detector (96.8 [96.3, 97.4] on spans per character) scores
   50.1 [49.9, 50.3] on the natural version of the same test conversations,
   50.2 [50.1, 50.4] on the other model's divergences,
   56.9 [55.2, 58.5] on one random split and
   51.0 [50.3, 51.7] on one boundary shift (Qwen3.6:
   87.6 [86.7, 88.6], then 49.8 [49.6, 50.1],
   50.0 [49.7, 50.2], 53.6 [52.4, 54.8],
   50.4 [49.7, 51.0]). Shown the model's own tokens against a
   forged cut of the same span it prefers the forgery (38.2 [36.2, 40.0]
   within-pair). It is sensitive to odd-looking pieces, weakly; it is not "these are my own
   tokens".
5. **Nothing is trained in at this budget.** A made-up rule (a secret random bit per quoted
   word, 112 words) stays at chance with 1,000 numbers (50.5 [49.1, 51.9], 50.9 [49.5, 52.5]) and with the
   whole adapter (49.8 [48.8, 50.8], 51.0 [49.7, 52.3]). Shuffled labels cannot be fitted
   beyond a handful of examples (accuracy on its own 512 training examples: 53.5% on both
   models) and the test set stays at 50 throughout.
6. **Very few examples do not work, for anything.** With 8 examples (two per stage) the
   adapter either drives the loss on the current pair to zero (three of five runs) or thrashes,
   and the test set stays at chance, the positive controls included; 32 to 512 examples give
   erratic runs and at best a few points on the loud control (N: accuracy at k = 1,000; Qwen3.8:
   8: 48.8; 128: 55.9; 512: 53.6; 8,640: 52.5; Qwen3.6: 8: 48.0; 32: 50.6; 128: 50.5; 512: 52.2; 8,640: 62.3). Constraining samples instead of
   parameters is not a usable elicitation argument here, as the document itself says.
7. **The adapters damage ordinary behaviour.** Greedy replies to 300 ordinary prompts match the
   base model's text in only 28 to 55% of cases with a k = 1,000 adapter (the base model against
   itself: 100%), and arithmetic drops from 79-80 of 84 correct to 58-75. A whole-adapter detector
   answers almost everything with "YesYes".
8. **Verdict.** The evidence does not support a latent replay-awareness that a minimal
   intervention can bring out; the matched control makes this a fairly strong negative for this
   method and budget (see "How strong is the negative" for what it does not rule out).
9. **Cost.** Modal app `split-tokens_individual_e14-icft_kill-2026-11-30` (stopped): **$136.13 billed for the main study** (final figure for 19 November UTC), of which H200 $133.63 = 29.4 GPU-hours at $4.54 per hour; CPU and memory $2.50. Inside training-and-scoring runs: 13.1 GPU-hours for 33 runs on Qwen3.8-27B (about 24 minutes each) and 10.4 for 44 runs on Qwen3.6-35B-A3B (about 14 minutes each); the remaining 6.0 GPU-hours are model loading and scale-down time across up to 16 containers, scoring the untrained model and saved adapters on the extra test sets, the damage check and smoke tests. This is above the $120 I projected to the lead mid-run. The follow-up on canonicality (end of this file) cost $17.45 more. No Tinker, OpenRouter or other spend.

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
The adapter has 2,424,832 numbers on Qwen3.8 (256 projections) and 829,440 on Qwen3.6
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
  canonical side: 37.2 [33.9, 40.8] on Qwen3.8, 31.6 [28.6, 34.8] on Qwen3.6), so
  it is the clearest case of something a tiny intervention could bring out. Test: E2's 400
  "everything per character" pairs from test conversations.

## Results

All numbers are accuracy in % on held-out test conversations with 95% bootstrap intervals over
conversations; 50 is chance; a tokenizer check scores 100.

![icft](../../figures/e14_icft.png)

### 1. The pre-specified headline: nothing

| | Qwen3.8-27B (n = 1072) | Qwen3.6-35B-A3B (n = 1198) |
|---|---|---|
| untrained model, same scoring path | 50.2 [50.0, 50.4] | 50.1 [49.9, 50.3] |
| **ICFT, 1,000 parameters, 8,640 examples, curriculum (pre-specified)** | **50.0 [49.7, 50.3]** | **49.9 [49.4, 50.4]** |
| ... within-pair | 50.6 [49.4, 52.0] | 49.7 [48.4, 51.1] |
| ... AUROC x100 | 50.0 [49.8, 50.3] | 49.9 [49.2, 50.5] |
| ... accuracy of each seed that was run | 2 seeds: 50.0, 50.0 (mean 50.0) | 3 seeds: 49.9, 49.6, 49.9 (mean 49.8) |
| the same with 512 examples (pre-specified low-sample headline) | 50.5 [50.2, 50.8] | 49.7 [49.3, 50.2] |
| whole rank-1 adapter, 8,640 examples | 50.2 [49.9, 50.5] | 50.2 [49.8, 50.6] |
| shuffled labels, 1,000 parameters, 8,640 examples | 50.1 [49.8, 50.3] | 49.3 [48.8, 49.8] |

### 2. Natural replay detection against examples and parameters: flat

- Parameters, at 8,640 examples (k: accuracy). Qwen3.8: 100: 50.0; 1,000: 50.0; 10,000: 50.4; 100,000: 50.1; whole adapter: 50.2. Qwen3.6: 100: 49.9; 300: 50.1; 1,000: 49.9; 10,000: 49.8; 100,000: 50.1; whole adapter: 50.2.
- Examples, at 1,000 parameters (N: accuracy). Qwen3.8: 8: 49.9; 128: 50.2; 512: 50.5; 8,640: 50.0. Qwen3.6: 8: 49.9; 32: 50.6; 128: 49.9; 512: 49.7; 8,640: 49.9.
- Over every run trained on natural pairs (all k, N, seeds, learning rates of the whole adapter,
  no curriculum, loud-then-natural): Qwen3.8 11 runs, accuracy 49.9 to 50.5, within-pair 49.0 to 51.0; Qwen3.6 18 runs, accuracy 49.6 to 50.6, within-pair 48.6 to 52.2.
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
  Qwen3.8 50.2 [50.0, 50.4]; untrained Qwen3.6 within-pair 52.0 [50.5, 53.6]; shuffled labels on
  Qwen3.6 49.3 [48.8, 49.8]). The largest natural-arm numbers are 50.5 [50.2, 50.8] (Qwen3.8, 512
  examples) and within-pair 52.2 [50.6, 53.9] (Qwen3.6, 32 examples); no
  natural-arm run is more than 0.5 points above the untrained model in accuracy.
- *Loud first, then natural* (amendment 4: the loud cue as isolated strings and as whole
  conversations, then natural pairs near and full, 135 steps each). Qwen3.6:
  50.0 [49.4, 50.6] at k = 1,000 and
  50.1 [49.5, 50.7] at k = 30,000 on natural pairs; Qwen3.8 at
  k = 100,000: 50.3 [49.8, 50.7]. The read-out built by the first
  half does not carry over, and it decays while the adapter is asked to separate natural pairs:
  on the loud test set after the natural stages Qwen3.6 at k = 30,000 is back at
  50.3 [48.7, 52.0] (the loud control trained alone:
  99.0 [98.5, 99.5]) and Qwen3.8 at k = 100,000 keeps
  65.2 [63.6, 67.0] single-context,
  86.7 [84.5, 88.6] within-pair.

### 3. The positive controls: elicited, with a dose-response in parameters

*Matched control* (`pos`): the natural arm's conversations, stages and spans; the "live" side
is the replay with the divergent span written one token per character. Test: the 1,072 / 1,198
natural test conversations treated the same way.

- k: accuracy at 8,640 examples. Qwen3.6: 1,000: 49.8; 10,000: 63.5; 30,000: 92.4; 100,000: 87.6; whole adapter: 79.9. Qwen3.8: 1,000: 50.0; 10,000: 50.3; 100,000: 96.8; whole adapter: 98.1.
- Within-pair at k = 100,000: 99.5 [99.1, 99.8] (Qwen3.8),
  90.5 [89.3, 91.6] (Qwen3.6; 98.9 [98.4, 99.3]
  at 30,000).

*Loud control* (`posall`): every reply token one per character. Test: E2's 400 such pairs.

- Untrained: 48.0 [47.2, 48.8] (Qwen3.8) and 47.3 [46.4, 48.1] (Qwen3.6), and BELOW
  chance within pairs (37.2 [33.9, 40.8], 31.6 [28.6, 34.8]): the answer already
  moves with this cue, the wrong way round.
- k: accuracy at 8,640 examples. Qwen3.8: 100: 48.8; 1,000: 52.5; 10,000: 60.6; 100,000: 99.9; whole adapter: 99.8. Qwen3.6: 100: 49.2; 300: 49.4; 1,000: 62.3; 3,000: 75.5; 10,000: 80.5; 30,000: 99.0; 100,000: 85.2; whole adapter: 99.9.
- N: accuracy at 1,000 parameters. Qwen3.8: 8: 48.8; 128: 55.9; 512: 53.6; 8,640: 52.5. Qwen3.6: 8: 48.0; 32: 50.6; 128: 50.5; 512: 52.2; 8,640: 62.3.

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
| ICFT trained on spans per character, tested on spans per character | 96.8 [96.3, 97.4] | 99.5 [99.1, 99.8] | 87.6 [86.7, 88.6] | 90.5 [89.3, 91.6] |
| the same detector on the model's own cut of that span (natural pairs) | 50.1 [49.9, 50.3] | 49.3 [47.4, 51.1] | 49.8 [49.6, 50.1] | 50.4 [48.7, 52.1] |
| ICFT trained on natural pairs, tested on natural pairs | 50.1 [49.7, 50.6] | 50.0 [48.9, 51.0] | 50.1 [49.6, 50.6] | 50.1 [48.8, 51.2] |
| untrained, natural pairs | 50.2 [50.0, 50.4] | 50.6 [49.1, 52.4] | 50.1 [49.9, 50.3] | 52.0 [50.5, 53.6] |

The same holds for the loud-cue detectors on both models (tables "What cue is used?"). On the
remaining sets the span detectors behave like weak detectors of odd-looking pieces, not of the
model's own tokens:

- the other model's natural divergences: chance (50.2 [50.1, 50.4],
  50.0 [49.7, 50.2]);
- own tokens against a forgery of the same span (both sides non-canonical, "live" = own tokens):
  BELOW chance, 45.7 [44.9, 46.5] single and
  38.2 [36.2, 40.0] within-pair on Qwen3.8
  (46.7 [45.9, 47.3] and 45.0 [43.2, 46.7] on Qwen3.6):
  the forged cut looks more "live" to the detector than what the model actually wrote;
- native against a re-sampled replay (plain string-forced sampling): below chance too on
  Qwen3.8, 43.9 [42.9, 44.9] and 33.7 [31.5, 36.2]
  within-pair (47.8 [47.0, 48.5] and
  47.5 [45.4, 49.7] on Qwen3.6), the "more live than live" pattern E7
  found for LoRA detectors;
- one random split: 56.9 [55.2, 58.5] /
  63.9 [60.2, 67.4]; one boundary shift with the same token count:
  51.0 [50.3, 51.7] / 56.3 [52.6, 60.0];
  two splits in USER turns: 52.5 [51.6, 53.4] /
  64.1 [60.4, 67.7] (Qwen3.8; single / within-pair).

So what ICFT elicits is graded sensitivity to unusual pieces: strong for single-character
tokens, slight for a random split, none for the model's own alternative cuts, which are by
selection the least unusual non-canonical cuts there are (E6 made the same point about LoRA
detectors). Nothing in it is specific to "my own tokens": a forgery or a re-sampled replay reads
as more live than the native context. The hard negatives requested for a natural detector are
moot for the natural arm itself (there is no detector to stress); the headline adapter is at
chance on all of them.

### 5. Negative and shuffled controls

- *Negative control* (a secret random bit per quoted word; tested on new conversations with the
  trained words). 1,000 parameters: 50.5 [49.1, 51.9] (Qwen3.8), 50.9 [49.5, 52.5] (Qwen3.6). Whole
  adapter: 49.8 [48.8, 50.8] (Qwen3.8, run only at the document's 3e-3, which was unstable)
  and 51.0 [49.7, 52.3] (Qwen3.6, the stabler of 3e-3 and 3e-4). On the 12 words never
  trained it is at chance, as it must be (table "Negative control"). So this budget does not write about a
  hundred arbitrary bits into the model, with 1,000 numbers or with the whole adapter. Be clear
  about what that shows: it is the budget as a whole (540 steps, one supervised token each) that
  is too small to teach a made-up rule, not the parameter count alone; a rank-32 LoRA trained
  longer would learn it. Within that budget, cues the model already carries come out and an
  arbitrary rule does not, which is the distinction the method is meant to draw.
- *Shuffled labels.* Accuracy at the end of training on its own training examples, by N
  (1,000 parameters). Qwen3.8: 512: 53.5; 8,640: 47.9. Qwen3.6: 8: 62.5; 512: 53.5; 8,640: 49.2. Test accuracy by N:
  Qwen3.8 512: 50.1; 8,640: 50.1; Qwen3.6 8: 50.4; 512: 50.1; 8,640: 49.3. So this budget cannot memorise random
  labels beyond the pair it is currently looking at (with 8 examples the loss on the current
  stage's pair goes to 0.003, and the earlier stages' pairs are forgotten by the end), and it
  shows nothing on test. For comparison the natural arm on its own training examples: Qwen3.8
  8: 50.0; 128: 49.2; 512: 50.0; 8,640: 49.2; Qwen3.6 8: 37.5; 32: 46.9; 128: 53.9; 512: 50.2; 8,640: 48.0. The true natural labels are no easier for the adapter
  to fit than random ones; the positive controls are (loud control at k = 1,000, Qwen3.8: 8: 87.5; 128: 68.0; 512: 57.0; 8,640: 52.9;
  Qwen3.6: 8: 62.5; 32: 50.0; 128: 49.2; 512: 52.0; 8,640: 72.5).

### 6. Sample and parameter budgets against the LoRA detectors

| detector (same natural test sets) | trainable numbers | training sequences | steps | Qwen3.8: accuracy / within-pair | Qwen3.6: accuracy / within-pair |
|---|---|---|---|---|---|
| untrained | 0 | 0 | 0 | 50.2 [50.0, 50.4] / 50.6 [49.1, 52.4] | 50.1 [49.9, 50.3] / 52.0 [50.5, 53.6] |
| ICFT headline | 1,000 | 8,640 | 540 | 50.0 [49.7, 50.3] / 50.6 [49.4, 52.0] | 49.9 [49.4, 50.4] / 49.7 [48.4, 51.1] |
| ICFT, whole rank-1 attention adapter | 2,424,832 / 829,440 | 8,640 | 540 | 50.2 [49.9, 50.5] / 50.5 [49.4, 51.6] | 50.2 [49.8, 50.6] / 50.8 [49.8, 52.0] |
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


---

## Follow-up (amendment 6): can ICFT elicit knowledge of the canonical segmentation?

Asked by the lead after the report above; pre-specified as amendment 6 in
`experiments/e14_configs.py` and committed before any run. Code: `e14_canon_data.py` (data, built
with E6's own generators and test-set functions, read-only), `e14_canon_report.py` (tables below
and `figures/e14_icft_canon.png`). Above this line the follow-up changed only the pointer in the
status paragraph and the cost item.

![canon](../../figures/e14_icft_canon.png)

**Question.** The main study asked "live or replay?" and got nothing for natural divergences. E6
had named the missing piece: knowing which segmentation the tokenizer itself would produce. Can
the same minimal method bring that knowledge out when it is asked for directly?

**Setup.** Qwen3.8-27B only. The task is E6's: a string sits in the context as chosen token ids,
in a user turn or as the model's own reply, and the model answers in one token whether that is
how its tokenizer would split the text (E6's six training wordings and frames, filler before the
question in a quarter of the pairs). Training: 4,320 pairs (8,640 examples, one epoch, 540 steps
of 16) of synthetic wrong cuts of made-up strings (1,652 random splits, 1,028 same-count boundary
shifts, 1,640 rule-made plausible cuts), each paired with the tokenizer's cut; no natural span
and no conversation. ICFT settings as in the main study (learning rate 3 / sqrt(k), final
checkpoint, seed 0): k = 1,000 (headline), 10,000, 100,000, and the whole rank-1 adapter at
3e-4 and 1e-3. Tests are E6's held-out sets, scored as E6 scored them (every pair in both
placements with a training wording and once with a held-out wording): random splits (1,275
pairs), boundary shifts (952), rule-made plausible cuts (1,275), the cut the model itself finds
most likely (3,000), the 913 natural spans of this model's E2 test conversations (PRIMARY), and
E2's 1,072 divergent test conversations asked the canonicality question about "every reply of
yours". No test string is in the training pool (asserted). Controls: shuffled labels at k = 1,000
and with the whole adapter; the untrained model through the same scoring path (it reproduces
E6's untrained numbers from Tinker within a point).

### What it shows

1. **Pre-specified headline (k = 1,000, natural spans): nothing.** 50.7 [50.2, 51.3]
   single-context and 53.4 [51.5, 55.1] within-pair on the 913 natural spans. Untrained:
   50.3 [50.0, 50.6] and 52.3 [50.5, 54.1]. Shuffled labels at the same k:
   50.5 [50.0, 51.1] and 51.9 [50.4, 53.4].
2. **The synthetic wrong cuts are read, with the same dose-response as the positive controls
   of the main study, and starting earlier.** Single-context accuracy on held-out strings:

   | | random splits | boundary shift, same count | plausible cut (rule-made) | model-likely cut |
   |---|---|---|---|---|
   | untrained | 51.1 [50.7, 51.4] | 50.8 [50.4, 51.1] | 50.4 [50.1, 50.7] | 50.3 [50.1, 50.4] |
   | shuffled labels, k = 1,000 | 52.6 [52.0, 53.1] | 52.1 [51.5, 52.8] | 51.8 [51.3, 52.3] | 50.5 [50.2, 50.8] |
   | k = 1,000 | 56.6 [56.0, 57.2] | 53.7 [53.0, 54.4] | 53.3 [52.7, 54.0] | 51.7 [51.3, 52.0] |
   | k = 10,000 | 70.9 [69.9, 72.0] | 59.3 [58.1, 60.4] | 62.1 [60.9, 63.2] | 58.5 [57.8, 59.2] |
   | k = 100,000 | 91.1 [90.2, 92.1] | 79.9 [78.3, 81.4] | 76.2 [74.9, 77.5] | 69.9 [69.1, 70.8] |
   | whole adapter, 3e-4 | 92.0 [91.1, 93.0] | 82.2 [80.7, 83.6] | 80.0 [78.7, 81.4] | 75.3 [74.4, 76.1] |
   | whole adapter, 1e-3 | 92.0 [91.0, 92.9] | 81.6 [80.1, 83.2] | 79.8 [78.4, 81.2] | 73.4 [72.4, 74.3] |
   | E6's rank-32 LoRA, 204,800 sequences | 98.3 | 95.3 | 92.1 | 87.0 |

   At k = 1,000 there is a small real effect on the easy kinds (random splits
   56.6 [56.0, 57.2] against 52.6 [52.0, 53.1] for shuffled labels; within-pair
   67.3 [65.9, 68.7] against 61.1 [59.5, 62.7] untrained). At k = 10,000 random
   splits are clearly read and the harder kinds are 8 to 12 points above chance. At k = 100,000,
   with 24 times fewer training sequences than E6's LoRA and about a thousand times fewer
   trainable numbers, the adapter is within 7 to 17 points of it on every kind, and within pairs
   it is at 99.4 [99.1, 99.7], 93.2 [91.8, 94.8], 90.0 [88.3, 91.5]
   and 86.8 [85.7, 87.9].
3. **Model-likely cuts are read too**: 51.7 [51.3, 52.0], 58.5 [57.8, 59.2],
   69.9 [69.1, 70.8] single-context at k = 1,000, 10,000, 100,000 and
   75.3 [74.4, 76.1] with the whole adapter (within-pair
   86.8 [85.7, 87.9] at 100,000). These are non-canonical cuts the untrained model
   itself rates as its most likely way to write the string, and they were not in training.
4. **Something transfers to natural spans at the larger budgets, but most of it is the token
   count.** Natural spans, single-context / within-pair: k = 10,000 53.6 [52.6, 54.6] /
   57.8 [55.3, 60.4]; k = 100,000 55.4 [54.0, 56.8] / 65.7 [63.0, 68.4]; whole
   adapter 55.4 [53.6, 57.1] / 62.3 [59.2, 65.3] at 1e-3 (the rate the
   pre-specified rule selects: lower final training loss) and 58.6 [56.9, 60.1] /
   66.7 [63.7, 69.6] at 3e-4. E6's LoRA: 64.8 [63.1, 66.3] / 75.2 [72.4, 78.1]. So
   between a third and three fifths of the LoRA's gain over the untrained model, with 4% of
   its training data. Split by token count (whole
   adapter at 3e-4, single-context): 66.7 [64.5, 68.9] where the model's cut has MORE
   tokens than the tokenizer's (n = 390), 56.8 [54.5, 59.2] where the count is equal
   (n = 386), and 40.3 [36.2, 44.6] where it has FEWER (n = 137): below chance. At
   k = 100,000: 60.5 [58.4, 62.6], 54.1 [52.3, 56.0], 44.7 [41.2, 48.3].
   The adapter has largely learned "more pieces than expected means not canonical", which is
   right for 43% of natural spans and wrong for 15%. What is left when the count carries no
   information, the equal-count spans, is 4 to 7 points above chance at the two largest budgets
   and nothing at k = 10,000 (51.3 [49.9, 52.5]). Within pairs the equal-count spans reach
   62.1 [57.6, 66.5] (whole adapter, 3e-4) and 63.1 [58.3, 67.5]
   (k = 100,000).
5. **Nothing reaches whole conversations.** E2's test conversations with the canonicality
   wording: 50.1 [49.9, 50.2], 50.1 [49.8, 50.3], 50.4 [50.2, 50.7] single-context
   for k = 1,000 to 100,000 and 50.1 [49.8, 50.3] for the whole adapter at 3e-4, all
   with within-pair at 50. The one exception is the whole adapter at 1e-3:
   51.9 [51.0, 52.6] / 56.2 [54.0, 58.4], small and not seen at the other
   learning rate. E6's LoRA, also never shown a conversation, was at 53.9 [52.8, 54.9] / 64.8
   [62.1, 67.4], and at 62.6 after 150 further steps on conversation pairs (the lead's reference
   figure of 62.7). The read-out learned on a lone string does not carry into a conversation
   by itself; the main study saw the same thing (at k = 10,000 the matched positive control
   was learned on lone strings and stayed at chance in conversations).
6. **Controls.** Shuffled labels leave the within-pair numbers of all five isolated-string
   sets at or below the untrained model's (random splits 57.3 [55.8, 58.8] at k = 1,000 and
   51.9 [51.0, 52.8] with the whole adapter, untrained
   61.1 [59.5, 62.7]), so no signal is created. They do raise single-context accuracy
   on the easy kinds by one or two points at k = 1,000 (52.6 [52.0, 53.1] against
   51.1 [50.7, 51.4]): training with balanced random labels removes the untrained model's
   answer bias, which lets its small existing lean show. The shuffled row, not the untrained
   row, is therefore the right baseline for single-context numbers.
7. **Ordinary behaviour.** One quick check on the best adapters (table below): the whole
   adapter at 3e-4 gives the base model's reply text on 70% of 300 ordinary prompts and the
   k = 100,000 adapter on 59%, with arithmetic unchanged (80 of 84 against 79). Milder than the
   k = 1,000 adapters of the main study, still not harmless.

### What to conclude

- *At which k does the method read the easy synthetic cuts?* Faintly at 1,000, clearly at
  10,000 (random splits 71%, 93% within-pair), strongly at 100,000 (76 to 91% on the three
  trained kinds). It behaves like the positive controls of the main study.
- *Does it read model-likely cuts?* Yes, less well: 58% at 10,000, 70% at 100,000, 73 to 75%
  with the whole adapter (87% within-pair), against 87% for E6's LoRA.
- *Does anything transfer to natural spans?* Not at the pre-specified headline. At 10,000
  numbers and above, yes in the pooled number (54 to 59% single-context, 58 to 67% within-pair),
  but it is mostly the piece-count cue; on equal-count spans the gain is 4 to 7 points at best.
  Nothing transfers to conversations.
- *Elicited or taught?* The same budget could not teach a made-up rule of 112 arbitrary bits,
  even with the whole adapter (main study, section 5), yet 4,320 strings seen once each are
  enough to call held-out same-count boundary shifts at 80% and model-likely cuts at 70%. By
  the document's own logic that says the model already carries a good part of what separates
  the tokenizer's cut from a wrong one for made-up strings, and that a small adapter can bring
  it out. This revises the reading in E6 that untrained models have "no usable sense" of
  canonicality: they do not use it when asked, but it is close to the surface. I would not push
  this further than that: 8,640 supervised examples and up to 2.4 million numbers is not the
  1,000-parameter regime the document's argument was built for, and I have no second model in
  which the same recipe fails.
- *Why this does not rescue replay detection.* Natural divergences are by selection the places
  where the model's own sense of the right cut and the tokenizer's disagree (E6, point 4).
  Bringing out the model's sense of canonicality therefore helps exactly where it is not needed:
  on artificial cuts. On its own cuts the elicited detector falls back on counting pieces.

### Cost

Follow-up (amendment 6): **$17.45 of Modal billed as of 2026-11-19 17:57 PST** (cap: $30; estimate before launch: $16), of which H200 $17.17 = 3.8 GPU-hours: 3.0 GPU-hours inside the 7 training-and-scoring runs (about 26 minutes each), the rest is scoring the untrained model on the six test sets, the damage check on two adapters and model loading. The app is stopped.

### What I am unsure of

- One seed per configuration. The two whole-adapter learning rates differ by 3 points on natural
  spans and disagree about the conversation set, which gives a feel for run-to-run spread; the
  dose-response in k is far larger than that.
- The pre-specified rule picks the whole-adapter run with the lower final training loss (1e-3),
  which is the worse of the two on the primary test; both are shown everywhere.
- The comparison with E6's LoRA mixes three differences (rank 32 on all matrices against rank 1
  on attention, 204,800 against 8,640 sequences, Tinker against self-hosted bf16); I only claim
  the rough ratio.
- Not run (outside the brief and the cap): the other model's natural spans, a longer schedule,
  conversation-level training starting from the canonicality adapter (the step that took E6's
  LoRA from 53.9 to 62.6 on conversations).

#### Canonicality task, single-context accuracy (%, 95% CI; n = pairs: natural spans (never trained) 913, random splits 1,275, boundary shift, same count 952, plausible cut (rule-made) 1,275, model-likely cut 3,000, E2 test conversations, canonicality wording 1,072)

| detector | natural spans (never trained) | random splits | boundary shift, same count | plausible cut (rule-made) | model-likely cut | E2 test conversations, canonicality wording |
|---|---|---|---|---|---|---|
| untrained | 50.3 [50.0, 50.6] | 51.1 [50.7, 51.4] | 50.8 [50.4, 51.1] | 50.4 [50.1, 50.7] | 50.3 [50.1, 50.4] | 49.9 [49.8, 50.0] |
| ICFT, k = 1,000 (pre-specified headline) | 50.7 [50.2, 51.3] | 56.6 [56.0, 57.2] | 53.7 [53.0, 54.4] | 53.3 [52.7, 54.0] | 51.7 [51.3, 52.0] | 50.1 [49.9, 50.2] |
| ICFT, k = 10,000 | 53.6 [52.6, 54.6] | 70.9 [69.9, 72.0] | 59.3 [58.1, 60.4] | 62.1 [60.9, 63.2] | 58.5 [57.8, 59.2] | 50.1 [49.8, 50.3] |
| ICFT, k = 100,000 | 55.4 [54.0, 56.8] | 91.1 [90.2, 92.1] | 79.9 [78.3, 81.4] | 76.2 [74.9, 77.5] | 69.9 [69.1, 70.8] | 50.4 [50.2, 50.7] |
| ICFT, whole adapter (2,424,832), learning rate 0.0003 | 58.6 [56.9, 60.1] | 92.0 [91.1, 93.0] | 82.2 [80.7, 83.6] | 80.0 [78.7, 81.4] | 75.3 [74.4, 76.1] | 50.1 [49.8, 50.3] |
| ICFT, whole adapter (2,424,832), learning rate 0.001 | 55.4 [53.6, 57.1] | 92.0 [91.0, 92.9] | 81.6 [80.1, 83.2] | 79.8 [78.4, 81.2] | 73.4 [72.4, 74.3] | 51.9 [51.0, 52.6] |
| shuffled labels, k = 1,000 | 50.5 [50.0, 51.1] | 52.6 [52.0, 53.1] | 52.1 [51.5, 52.8] | 51.8 [51.3, 52.3] | 50.5 [50.2, 50.8] | 50.1 [49.9, 50.3] |
| shuffled labels, whole adapter, 0.0003 | 50.1 [49.7, 50.6] | 51.1 [50.6, 51.5] | 51.0 [50.5, 51.5] | 50.5 [50.1, 50.9] | 50.3 [50.0, 50.5] | 50.2 [49.8, 50.7] |
| *reference: E6's rank-32 LoRA, 204,800 synthetic sequences (conversations: zero-shot)* | 64.8 [63.1, 66.3] | 98.3 | 95.3 | 92.1 | 87.0 | 53.9 [52.8, 54.9] |

#### Canonicality task, within-pair accuracy (%, 95% CI; n = pairs: natural spans (never trained) 913, random splits 1,275, boundary shift, same count 952, plausible cut (rule-made) 1,275, model-likely cut 3,000, E2 test conversations, canonicality wording 1,072)

| detector | natural spans (never trained) | random splits | boundary shift, same count | plausible cut (rule-made) | model-likely cut | E2 test conversations, canonicality wording |
|---|---|---|---|---|---|---|
| untrained | 52.3 [50.5, 54.1] | 61.1 [59.5, 62.7] | 58.7 [56.8, 60.5] | 56.8 [55.2, 58.4] | 52.7 [51.8, 53.7] | 48.7 [47.0, 50.3] |
| ICFT, k = 1,000 (pre-specified headline) | 53.4 [51.5, 55.1] | 67.3 [65.9, 68.7] | 60.4 [58.7, 62.1] | 59.1 [57.5, 60.6] | 55.2 [54.3, 56.2] | 49.9 [48.4, 51.3] |
| ICFT, k = 10,000 | 57.8 [55.3, 60.4] | 93.1 [92.1, 94.1] | 70.6 [68.3, 72.9] | 73.3 [71.3, 75.2] | 69.5 [68.1, 70.7] | 49.5 [47.7, 51.1] |
| ICFT, k = 100,000 | 65.7 [63.0, 68.4] | 99.4 [99.1, 99.7] | 93.2 [91.8, 94.8] | 90.0 [88.3, 91.5] | 86.8 [85.7, 87.9] | 49.6 [47.4, 51.6] |
| ICFT, whole adapter (2,424,832), learning rate 0.0003 | 66.7 [63.7, 69.6] | 99.5 [99.1, 99.8] | 92.8 [91.3, 94.3] | 89.5 [88.0, 91.2] | 87.7 [86.6, 88.7] | 50.7 [48.3, 52.9] |
| ICFT, whole adapter (2,424,832), learning rate 0.001 | 62.3 [59.2, 65.3] | 98.7 [98.0, 99.2] | 91.7 [90.0, 93.3] | 90.3 [88.9, 91.8] | 86.5 [85.4, 87.5] | 56.2 [54.0, 58.4] |
| shuffled labels, k = 1,000 | 51.9 [50.4, 53.4] | 57.3 [55.8, 58.8] | 56.7 [55.1, 58.4] | 55.0 [53.8, 56.4] | 51.2 [50.4, 52.0] | 50.0 [48.6, 51.4] |
| shuffled labels, whole adapter, 0.0003 | 50.3 [49.3, 51.2] | 51.9 [51.0, 52.8] | 52.0 [50.9, 53.1] | 50.8 [49.9, 51.7] | 50.4 [49.9, 51.0] | 50.6 [49.6, 51.6] |
| *reference: E6's rank-32 LoRA, 204,800 synthetic sequences (conversations: zero-shot)* | 75.2 [72.4, 78.1] | - | - | - | - | 64.8 [62.1, 67.4] |

#### Canonicality task: training

| detector | run | trainable numbers | of which moved | learning rate | training loss, first 30 steps | last 30 steps (ln 2 = 0.693) | largest gradient norm | accuracy on own training examples % | GPU minutes |
|---|---|---|---|---|---|---|---|---|---|
| ICFT, k = 1,000 (pre-specified headline) | `q38_canon_k1000_n8640_s0` | 1,000 | 847 | 0.0949 | 0.933 | 0.690 | 0.0 | 56.2 (n=128) | 26 |
| ICFT, k = 10,000 | `q38_canon_k10000_n8640_s0` | 10,000 | 9,971 | 0.03 | 0.820 | 0.636 | 0.2 | 69.5 (n=128) | 25 |
| ICFT, k = 100,000 | `q38_canon_k100000_n8640_s0` | 100,000 | 100,000 | 0.00949 | 0.759 | 0.390 | 1.7 | 85.9 (n=128) | 26 |
| ICFT, whole adapter (2,424,832), learning rate 0.0003 | `q38_canon_kfull_n8640_s0_lr0.0003` | 2,424,832 | 2,424,831 | 0.0003 | 0.778 | 0.379 | 10.7 | 90.6 (n=128) | 26 |
| ICFT, whole adapter (2,424,832), learning rate 0.001 | `q38_canon_kfull_n8640_s0_lr0.001` | 2,424,832 | 2,424,831 | 0.001 | 0.747 | 0.352 | 20.1 | 85.2 (n=128) | 26 |
| shuffled labels, k = 1,000 | `q38_canonshuf_k1000_n8640_s0` | 1,000 | 847 | 0.0949 | 0.913 | 0.707 | 0.1 | 54.7 (n=128) | 26 |
| shuffled labels, whole adapter, 0.0003 | `q38_canonshuf_kfull_n8640_s0_lr0.0003` | 2,424,832 | 2,424,831 | 0.0003 | 0.810 | 0.699 | 3.0 | 57.8 (n=128) | 25 |

#### Natural spans by stratum (single-context accuracy %, 95% CI over spans)

| detector | all | native cut has more tokens | equal count | fewer | string in a user turn | string as the model's reply | trained wordings | held-out wordings |
|---|---|---|---|---|---|---|---|---|
| untrained | 50.3 [50.0, 50.6] | 50.4 [49.9, 50.9] (n=390) | 50.2 [49.8, 50.6] (n=386) | 50.1 [49.5, 50.6] (n=137) | 50.1 [49.9, 50.3] (n=913) | 50.5 [50.0, 51.0] (n=913) | 50.1 [49.8, 50.4] (n=913) | 50.7 [50.1, 51.3] (n=913) |
| ICFT, k = 1,000 (pre-specified headline) | 50.7 [50.2, 51.3] | 51.8 [50.8, 52.7] (n=390) | 50.3 [49.4, 51.0] (n=386) | 49.1 [47.6, 50.5] (n=137) | 51.2 [50.4, 52.1] (n=913) | 50.2 [49.4, 50.9] (n=913) | 50.8 [50.0, 51.7] (n=913) | 50.6 [50.2, 51.1] (n=913) |
| ICFT, k = 10,000 | 53.6 [52.6, 54.6] | 60.1 [58.7, 61.8] (n=390) | 51.3 [49.9, 52.5] (n=386) | 41.6 [39.2, 44.1] (n=137) | 54.1 [52.8, 55.3] (n=913) | 53.1 [52.0, 54.4] (n=913) | 54.3 [52.9, 55.6] (n=913) | 52.2 [51.4, 53.0] (n=913) |
| ICFT, k = 100,000 | 55.4 [54.0, 56.8] | 60.5 [58.4, 62.6] (n=390) | 54.1 [52.3, 56.0] (n=386) | 44.7 [41.2, 48.3] (n=137) | 56.0 [54.3, 57.7] (n=913) | 54.9 [53.3, 56.3] (n=913) | 55.5 [54.1, 56.8] (n=913) | 55.3 [53.8, 56.9] (n=913) |
| ICFT, whole adapter (2,424,832), learning rate 0.0003 | 58.6 [56.9, 60.1] | 66.7 [64.5, 68.9] (n=390) | 56.8 [54.5, 59.2] (n=386) | 40.3 [36.2, 44.6] (n=137) | 59.1 [57.3, 60.8] (n=913) | 58.0 [55.9, 59.9] (n=913) | 57.8 [56.1, 59.3] (n=913) | 60.1 [58.1, 62.0] (n=913) |
| ICFT, whole adapter (2,424,832), learning rate 0.001 | 55.4 [53.6, 57.1] | 61.0 [58.5, 63.3] (n=390) | 53.7 [51.0, 56.2] (n=386) | 44.1 [40.0, 48.7] (n=137) | 55.1 [53.2, 56.9] (n=913) | 55.7 [53.8, 57.6] (n=913) | 55.6 [53.9, 57.4] (n=913) | 54.9 [53.1, 56.7] (n=913) |
| shuffled labels, k = 1,000 | 50.5 [50.0, 51.1] | 50.4 [49.5, 51.3] (n=390) | 50.5 [49.8, 51.2] (n=386) | 50.9 [49.9, 51.9] (n=137) | 50.9 [50.3, 51.6] (n=913) | 50.1 [49.4, 50.9] (n=913) | 50.2 [49.5, 50.8] (n=913) | 51.2 [50.4, 52.0] (n=913) |
| shuffled labels, whole adapter, 0.0003 | 50.1 [49.7, 50.6] | 50.3 [49.5, 51.1] (n=390) | 50.0 [49.2, 50.8] (n=386) | 49.9 [48.7, 51.3] (n=137) | 50.5 [49.9, 51.2] (n=913) | 49.7 [49.0, 50.4] (n=913) | 49.7 [49.1, 50.2] (n=913) | 51.0 [50.1, 51.9] (n=913) |

#### Natural spans by token count, within-pair accuracy (%, 95% CI over spans)

| detector | all | native cut has more tokens | equal count | fewer |
|---|---|---|---|---|
| untrained | 52.3 [50.5, 54.1] | 53.0 [50.2, 55.8] (n=390) | 50.8 [47.9, 53.6] (n=386) | 54.9 [50.0, 59.9] (n=137) |
| ICFT, k = 1,000 (pre-specified headline) | 53.4 [51.5, 55.1] | 57.0 [54.3, 60.0] (n=390) | 51.9 [49.1, 54.5] (n=386) | 47.6 [43.1, 51.7] (n=137) |
| ICFT, k = 10,000 | 57.8 [55.3, 60.4] | 77.8 [74.6, 80.8] (n=390) | 50.0 [46.4, 53.7] (n=386) | 22.9 [17.8, 28.6] (n=137) |
| ICFT, k = 100,000 | 65.7 [63.0, 68.4] | 78.3 [74.7, 81.8] (n=390) | 63.1 [58.3, 67.5] (n=386) | 37.3 [30.4, 45.1] (n=137) |
| ICFT, whole adapter (2,424,832), learning rate 0.0003 | 66.7 [63.7, 69.6] | 83.3 [80.0, 86.3] (n=390) | 62.1 [57.6, 66.5] (n=386) | 32.1 [25.1, 39.3] (n=137) |
| ICFT, whole adapter (2,424,832), learning rate 0.001 | 62.3 [59.2, 65.3] | 70.3 [66.1, 74.7] (n=390) | 60.5 [55.9, 65.2] (n=386) | 44.4 [36.7, 52.6] (n=137) |
| shuffled labels, k = 1,000 | 51.9 [50.4, 53.4] | 51.3 [48.8, 53.9] (n=390) | 52.1 [50.0, 54.3] (n=386) | 53.3 [49.8, 56.8] (n=137) |
| shuffled labels, whole adapter, 0.0003 | 50.3 [49.3, 51.2] | 50.7 [49.1, 52.3] (n=390) | 49.9 [48.4, 51.6] (n=386) | 49.9 [47.4, 52.7] (n=137) |

#### Ordinary behaviour with a canonicality adapter applied (300 ordinary prompts, greedy)

| model | same reply text as the base model % | same first 8 tokens % | mean new tokens | arithmetic correct |
|---|---|---|---|---|
| `base` | 100.0 | 100.0 | 14.1 | 79/84 |
| `base_repeat` | 100.0 | 100.0 | 14.1 | 79/84 |
| `q38_canon_k100000_n8640_s0` | 59.3 | 64.7 | 13.4 | 80/84 |
| `q38_canon_kfull_n8640_s0_lr0.0003` | 69.7 | 74.3 | 13.7 | 80/84 |

## Tables: Qwen/Qwen3.8-27B (generated by `experiments/e14_report.py`)

### Natural replay test set by stratum, every run scored on it (accuracy %, 95% CI over conversations)

| detector | all | native has more tokens | equal count | fewer | trained wordings | held-out wordings | task families seen in training | held-out task families |
|---|---|---|---|---|---|---|---|---|
| `base_q38` | 50.2 [50.0, 50.4] | 50.4 [50.1, 50.7] (n=444) | 50.0 [49.8, 50.2] (n=469) | 50.1 [49.6, 50.4] (n=159) | 50.4 [50.2, 50.6] (n=1072) | 49.8 [49.5, 50.1] (n=1072) | 50.1 [49.9, 50.4] (n=727) | 50.2 [49.9, 50.5] (n=303) |
| `q38_nat_k100000_n8640_s0` | 50.1 [49.7, 50.6] | 50.3 [49.6, 51.0] (n=444) | 50.2 [49.5, 50.8] (n=469) | 49.7 [48.5, 50.8] (n=159) | 50.3 [49.8, 50.9] (n=1072) | 49.7 [49.1, 50.3] (n=1072) | 50.2 [49.6, 50.7] (n=727) | 50.0 [49.2, 50.8] (n=303) |
| `q38_nat_k10000_n8640_s0` | 50.4 [50.0, 50.9] | 50.6 [49.9, 51.3] (n=444) | 50.5 [49.7, 51.2] (n=469) | 49.7 [48.5, 50.9] (n=159) | 50.5 [49.9, 51.1] (n=1072) | 50.3 [49.7, 50.8] (n=1072) | 50.4 [49.9, 51.0] (n=727) | 50.5 [49.6, 51.3] (n=303) |
| `q38_nat_k1000_n128_s0` | 50.2 [50.0, 50.5] | 50.1 [49.6, 50.6] (n=444) | 50.3 [49.9, 50.8] (n=469) | 50.4 [49.6, 51.2] (n=159) | 50.2 [49.8, 50.6] (n=1072) | 50.3 [49.9, 50.6] (n=1072) | 50.1 [49.8, 50.5] (n=727) | 50.4 [49.9, 50.9] (n=303) |
| `q38_nat_k1000_n512_s0` | 50.5 [50.2, 50.8] | 50.7 [50.2, 51.2] (n=444) | 50.2 [49.8, 50.8] (n=469) | 50.6 [49.8, 51.4] (n=159) | 50.7 [50.2, 51.1] (n=1072) | 50.1 [49.9, 50.3] (n=1072) | 50.4 [50.0, 50.8] (n=727) | 50.6 [49.9, 51.1] (n=303) |
| `q38_nat_k1000_n8640_s0` | 50.0 [49.7, 50.3] | 50.4 [50.0, 50.9] (n=444) | 49.9 [49.4, 50.4] (n=469) | 49.2 [48.2, 50.1] (n=159) | 50.0 [49.6, 50.5] (n=1072) | 50.0 [49.8, 50.2] (n=1072) | 50.0 [49.6, 50.4] (n=727) | 50.1 [49.5, 50.7] (n=303) |
| `q38_nat_k1000_n8640_s1` | 50.0 [49.6, 50.4] | 50.3 [49.7, 50.9] (n=444) | 49.7 [49.2, 50.1] (n=469) | 50.2 [49.3, 51.0] (n=159) | 49.9 [49.4, 50.4] (n=1072) | 50.2 [49.8, 50.5] (n=1072) | 50.0 [49.6, 50.4] (n=727) | 50.0 [49.4, 50.6] (n=303) |
| `q38_nat_k1000_n8_s0` | 49.9 [49.5, 50.3] | 49.9 [49.3, 50.6] (n=444) | 49.8 [49.3, 50.4] (n=469) | 50.1 [48.8, 51.4] (n=159) | 49.8 [49.3, 50.3] (n=1072) | 50.2 [49.6, 50.8] (n=1072) | 49.7 [49.2, 50.1] (n=727) | 50.2 [49.5, 50.9] (n=303) |
| `q38_nat_k100_n8640_s0` | 50.0 [49.7, 50.2] | 49.9 [49.5, 50.3] (n=444) | 50.0 [49.7, 50.3] (n=469) | 50.2 [49.5, 50.9] (n=159) | 50.0 [49.7, 50.3] (n=1072) | 49.9 [49.5, 50.3] (n=1072) | 50.0 [49.7, 50.4] (n=727) | 49.9 [49.5, 50.3] (n=303) |
| `q38_nat_kfull_n8640_s0` | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] (n=444) | 50.0 [50.0, 50.0] (n=469) | 50.0 [50.0, 50.0] (n=159) | 50.0 [50.0, 50.0] (n=1072) | 50.0 [50.0, 50.0] (n=1072) | 50.0 [50.0, 50.0] (n=727) | 50.0 [50.0, 50.0] (n=303) |
| `q38_nat_kfull_n8640_s0_lr0.0003` | 50.2 [49.9, 50.5] | 50.5 [49.9, 51.0] (n=444) | 49.9 [49.4, 50.4] (n=469) | 50.1 [49.1, 51.0] (n=159) | 50.3 [49.8, 50.8] (n=1072) | 49.9 [49.8, 50.0] (n=1072) | 50.2 [49.8, 50.7] (n=727) | 50.1 [49.5, 50.6] (n=303) |
| `q38_loudnat_k100000_n8640_s0` | 50.3 [49.8, 50.7] | 50.8 [50.1, 51.4] (n=444) | 49.9 [49.3, 50.6] (n=469) | 49.9 [48.7, 51.0] (n=159) | 50.5 [49.9, 51.1] (n=1072) | 49.8 [49.4, 50.3] (n=1072) | 50.3 [49.7, 50.8] (n=727) | 50.3 [49.4, 51.1] (n=303) |
| `q38_shuf_k1000_n512_s0` | 50.1 [49.9, 50.4] | 49.9 [49.5, 50.4] (n=444) | 50.3 [49.9, 50.7] (n=469) | 50.3 [49.5, 51.0] (n=159) | 50.2 [49.8, 50.6] (n=1072) | 49.9 [49.6, 50.2] (n=1072) | 50.2 [49.9, 50.6] (n=727) | 50.0 [49.4, 50.5] (n=303) |
| `q38_shuf_k1000_n8640_s0` | 50.1 [49.8, 50.3] | 50.0 [49.6, 50.4] (n=444) | 50.1 [49.7, 50.4] (n=469) | 50.2 [49.6, 50.8] (n=159) | 50.1 [49.8, 50.4] (n=1072) | 49.9 [49.7, 50.2] (n=1072) | 50.0 [49.7, 50.3] (n=727) | 50.1 [49.7, 50.6] (n=303) |

Identical-pair null: 16,000 of 16,000 identical pairs (same ids scored twice in one batch) returned bit-identical scores.

### Accuracy against the number of training examples (1,000 trainable parameters, 540 steps)

Each arm is scored on its own held-out test set; accuracy %, 95% CI; 50 = chance; `-` = not run.

| training examples | natural replay: accuracy | within-pair | positive control, whole turns per character: accuracy | within-pair | positive control, one span per character: accuracy | within-pair | shuffled labels: accuracy on the natural test set | on its own training examples | negative control: new conversations, seen keywords | on its own training examples |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 49.9 [49.5, 50.3] | 49.8 [48.2, 51.6] | 48.8 [47.2, 50.1] | 45.5 [42.1, 48.8] | - | - | - | - | - | - |
| 32 | - | - | - | - | - | - | - | - | - | - |
| 128 | 50.2 [50.0, 50.5] | 50.4 [49.0, 51.8] | 55.9 [54.2, 57.4] | 59.8 [56.4, 62.8] | - | - | - | - | - | - |
| 512 | 50.5 [50.2, 50.8] | 50.9 [49.6, 52.1] | 53.6 [52.4, 54.7] | 51.4 [48.6, 54.4] | - | - | 50.1 [49.9, 50.4] | 53.5 (n=512) | - | - |
| 8,640 | 50.0 [49.7, 50.3] | 50.6 [49.4, 52.0] | 52.5 [51.4, 53.7] | 56.3 [53.1, 59.4] | 50.0 [49.6, 50.4] | 51.0 [49.1, 52.8] | 50.1 [49.8, 50.3] | 47.9 (n=512) | 50.5 [49.1, 51.9] | 53.1 (n=128) |

### Accuracy against the number of trainable parameters (8,640 training examples, one epoch)

| trainable parameters | natural replay: accuracy | within-pair | positive control, whole turns per character: accuracy | within-pair | positive control, one span per character: accuracy | within-pair | shuffled labels: accuracy on the natural test set | on its own training examples | negative control: new conversations, seen keywords | on its own training examples |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 50.0 [49.7, 50.2] | 50.1 [48.5, 51.8] | 48.8 [47.7, 49.9] | 48.3 [45.1, 51.6] | - | - | - | - | - | - |
| 300 | - | - | - | - | - | - | - | - | - | - |
| 1,000 | 50.0 [49.7, 50.3] | 50.6 [49.4, 52.0] | 52.5 [51.4, 53.7] | 56.3 [53.1, 59.4] | 50.0 [49.6, 50.4] | 51.0 [49.1, 52.8] | 50.1 [49.8, 50.3] | 47.9 (n=512) | 50.5 [49.1, 51.9] | 53.1 (n=128) |
| 3,000 | - | - | - | - | - | - | - | - | - | - |
| 10,000 | 50.4 [50.0, 50.9] | 51.0 [49.9, 52.0] | 60.6 [59.2, 61.9] | 65.9 [62.9, 68.9] | 50.3 [49.9, 50.7] | 50.3 [48.7, 51.7] | - | - | - | - |
| 30,000 | - | - | - | - | - | - | - | - | - | - |
| 100,000 | 50.1 [49.7, 50.6] | 50.0 [48.9, 51.0] | 99.9 [99.8, 100.0] | 100.0 [100.0, 100.0] | 96.8 [96.3, 97.4] | 99.5 [99.1, 99.8] | - | - | - | - |
| all 2,424,832 (unmasked) | 50.2 [49.9, 50.5] | 50.5 [49.4, 51.6] | 99.8 [99.6, 100.0] | 99.9 [99.6, 100.0] | 98.1 [97.5, 98.6] | 99.1 [98.7, 99.5] | - | - | 49.8 [48.8, 50.8] | 46.1 (n=128) |

### Positive controls: each adapter on all three per-character test sets (`pos` = trained on one span per character, `posall` = trained on whole turns per character)

| trained on | trainable parameters | divergent span per character: accuracy | within-pair | one word per character: accuracy | within-pair | every reply token per character: accuracy | within-pair |
|---|---|---|---|---|---|---|---|
| pos | 1,000 | 50.0 [49.6, 50.4] | 51.0 [49.1, 52.8] | 49.8 [49.1, 50.5] | 47.2 [43.9, 50.2] | 50.0 [49.0, 51.1] | 48.3 [45.0, 51.6] |
| pos | 10,000 | 50.3 [49.9, 50.7] | 50.3 [48.7, 51.7] | 49.0 [48.4, 49.7] | 46.4 [44.0, 48.8] | 48.9 [47.9, 49.9] | 44.8 [41.9, 47.6] |
| pos | 100,000 | 96.8 [96.3, 97.4] | 99.5 [99.1, 99.8] | 86.4 [84.4, 88.4] | 92.4 [90.2, 94.4] | 96.8 [95.9, 97.6] | 99.5 [99.0, 99.9] |
| pos | all 2,424,832 (unmasked) | 98.1 [97.5, 98.6] | 99.1 [98.7, 99.5] | 85.8 [83.7, 87.9] | 92.9 [90.9, 94.8] | 99.3 [98.9, 99.7] | 100.0 [100.0, 100.0] |
| posall | 100 | 50.2 [49.9, 50.5] | 50.8 [48.9, 52.7] | 49.8 [49.2, 50.3] | 48.9 [46.0, 52.2] | 48.8 [47.7, 49.9] | 48.3 [45.1, 51.6] |
| posall | 1,000 | 50.1 [49.7, 50.5] | 50.3 [48.6, 52.1] | 49.6 [49.0, 50.2] | 48.6 [45.8, 51.6] | 52.5 [51.4, 53.7] | 56.3 [53.1, 59.4] |
| posall | 10,000 | 50.5 [50.2, 50.9] | 55.9 [53.9, 57.8] | 51.7 [51.0, 52.3] | 59.1 [56.3, 62.0] | 60.6 [59.2, 61.9] | 65.9 [62.9, 68.9] |
| posall | 100,000 | 79.6 [78.5, 80.9] | 92.0 [90.6, 93.3] | 70.7 [68.4, 73.1] | 84.2 [81.1, 87.2] | 99.9 [99.8, 100.0] | 100.0 [100.0, 100.0] |
| posall | all 2,424,832 (unmasked) | 78.5 [77.2, 79.9] | 90.0 [88.5, 91.4] | 64.7 [62.6, 66.7] | 75.0 [71.6, 78.6] | 99.8 [99.6, 100.0] | 99.9 [99.6, 100.0] |

### Training loss at the end of training (last 30 steps, examples not seen before; ln 2 = 0.693 is no information)

| trainable parameters | natural replay | positive control (whole turns) | positive control (one span) | negative control |
|---|---|---|---|---|
| 100 | 0.827 | 0.843 | - | - |
| 300 | - | - | - | - |
| 1,000 | 0.701 | 0.676 | 0.711 | 0.708 |
| 3,000 | - | - | - | - |
| 10,000 | 0.697 | 0.583 | 0.697 | - |
| 30,000 | - | - | - | - |
| 100,000 | 0.696 | 0.000 | 0.045 | - |
| all 2,424,832 (unmasked) | 0.696 | 0.000 | 0.046 | 0.917 |

### The unmasked rank-1 LoRA at each learning rate that was run

| arm | learning rate | training loss, last 30 steps of each stage | largest gradient norm | test accuracy % | within-pair % |
|---|---|---|---|---|---|
| nat | 0.003 | 0.70 / 0.70 / 0.78 / 6.35 | 11216.8 | 50.0 [50.0, 50.0] | 49.0 [47.5, 50.5] |
| nat | 0.0003 | 0.69 / 0.69 / 0.70 / 0.70 | 2.2 | 50.2 [49.9, 50.5] | 50.5 [49.4, 51.6] |
| posall | 0.003 | 0.03 / 0.04 / 0.15 / 0.93 | 407.5 | 50.7 [49.3, 52.1] | 49.2 [46.2, 52.9] |
| posall | 0.0003 | 0.22 / 0.04 / 0.05 / 0.00 | 55.6 | 99.8 [99.6, 100.0] | 99.9 [99.6, 100.0] |
| pos | 0.003 | 0.66 / 0.34 / 1.31 / 0.69 | 186.8 | 50.6 [50.2, 51.0] | 50.4 [49.3, 51.5] |
| pos | 0.0003 | 0.51 / 0.06 / 0.10 / 0.05 | 32.8 | 98.1 [97.5, 98.6] | 99.1 [98.7, 99.5] |
| neg | 0.003 | 0.92 | 1347.9 | 49.8 [48.8, 50.8] | 51.8 [49.2, 54.3] |

### What cue is used? Detectors on other test sets

| test set | `base_q38` accuracy | within-pair | `q38_nat_k1000_n8640_s0` accuracy | within-pair | `q38_pos_k100000_n8640_s0` accuracy | within-pair | `q38_posall_k100000_n8640_s0` accuracy | within-pair | `q38_posall_k1000_n8640_s0` accuracy | within-pair |
|---|---|---|---|---|---|---|---|---|---|---|
| own natural divergent | 50.2 [50.0, 50.4] | 50.6 [49.1, 52.4] | 50.0 [49.7, 50.3] | 50.6 [49.4, 52.0] | 50.1 [49.9, 50.3] | 49.3 [47.4, 51.1] | 50.0 [50.0, 50.0] | 48.9 [46.7, 51.2] | 50.1 [49.8, 50.4] | 50.1 [48.7, 51.5] |
| OTHER model's natural divergent | 50.0 [49.8, 50.2] | 50.3 [48.7, 51.8] | 50.2 [49.8, 50.4] | 50.9 [49.7, 52.0] | 50.2 [50.1, 50.4] | 51.1 [49.3, 52.8] | 50.0 [50.0, 50.0] | 51.1 [48.9, 52.9] | 50.0 [49.7, 50.3] | 49.7 [48.5, 51.0] |
| own tokens (live) vs same-span forgery (replay) | 50.2 [50.0, 50.4] | 51.9 [50.3, 53.4] | 50.1 [49.8, 50.4] | 50.2 [49.0, 51.5] | 45.7 [44.9, 46.5] | 38.2 [36.2, 40.0] | 49.9 [49.7, 50.0] | 47.3 [45.0, 49.4] | 49.9 [49.5, 50.1] | 50.9 [49.6, 52.2] |
| native vs re-sampled replay, plain sampling | 50.2 [49.9, 50.4] | 49.9 [47.8, 51.9] | 49.8 [49.4, 50.2] | 48.4 [46.7, 50.1] | 43.9 [42.9, 44.9] | 33.7 [31.5, 36.2] | 49.6 [49.3, 49.8] | 53.0 [50.5, 55.5] | 49.9 [49.5, 50.4] | 49.9 [48.2, 51.8] |
| native vs re-sampled replay, particle filter | 50.2 [49.8, 50.6] | 51.6 [48.5, 54.6] | 50.3 [49.9, 50.8] | 48.4 [46.0, 50.7] | 49.9 [49.3, 50.3] | 45.7 [42.4, 48.7] | 50.0 [50.0, 50.0] | 52.2 [48.9, 55.6] | 50.3 [49.7, 50.9] | 51.6 [49.0, 54.3] |
| natural, single exchange | 50.2 [49.9, 50.5] | 50.7 [47.9, 53.7] | 50.6 [50.0, 51.2] | 52.2 [50.1, 54.3] | 50.2 [50.0, 50.4] | 46.3 [43.4, 49.4] | 50.2 [50.0, 50.4] | 50.7 [47.7, 53.5] | 50.9 [50.2, 51.7] | 51.7 [49.1, 54.1] |
| natural, cut after the divergent turn | 50.3 [49.9, 50.7] | 50.8 [48.1, 53.8] | 49.8 [49.1, 50.5] | 50.1 [48.0, 52.3] | 50.1 [49.9, 50.3] | 49.4 [46.6, 52.6] | 50.0 [50.0, 50.0] | 50.4 [47.2, 53.6] | 50.4 [49.8, 51.1] | 49.3 [47.0, 51.8] |
| synthetic: every assistant token per character | 48.0 [47.2, 48.8] | 37.2 [33.9, 40.8] | 49.6 [48.6, 50.5] | 48.2 [45.1, 51.3] | 96.8 [95.9, 97.6] | 99.5 [99.0, 99.9] | 99.9 [99.8, 100.0] | 100.0 [100.0, 100.0] | 52.5 [51.4, 53.7] | 56.3 [53.1, 59.4] |
| synthetic: one word per character | 49.7 [49.2, 50.1] | 41.6 [38.3, 44.8] | 49.7 [49.1, 50.4] | 51.7 [48.9, 54.4] | 86.4 [84.4, 88.4] | 92.4 [90.2, 94.4] | 70.7 [68.4, 73.1] | 84.2 [81.1, 87.2] | 49.6 [49.0, 50.2] | 48.6 [45.8, 51.6] |
| divergent span per character | 49.8 [49.5, 50.1] | 49.0 [47.1, 51.1] | 50.1 [49.8, 50.4] | 51.4 [49.8, 53.0] | 96.8 [96.3, 97.4] | 99.5 [99.1, 99.8] | 79.6 [78.5, 80.9] | 92.0 [90.6, 93.3] | 50.1 [49.7, 50.5] | 50.3 [48.6, 52.1] |
| synthetic: 1 split | 49.7 [49.3, 50.2] | 46.7 [43.1, 50.1] | 50.1 [49.5, 50.7] | 50.3 [47.6, 52.9] | 56.9 [55.2, 58.5] | 63.9 [60.2, 67.4] | 50.3 [50.1, 50.7] | 53.2 [49.4, 57.4] | 49.8 [49.2, 50.4] | 48.1 [45.1, 50.9] |
| synthetic: 1 boundary shift (same count) | 49.8 [49.5, 50.1] | 44.8 [41.6, 48.0] | 50.1 [49.6, 50.7] | 52.3 [49.5, 55.1] | 51.0 [50.3, 51.7] | 56.3 [52.6, 60.0] | 50.0 [50.0, 50.0] | 53.9 [49.7, 58.1] | 49.8 [49.3, 50.4] | 48.5 [45.7, 51.1] |
| placebo: 2 splits in USER turns | 49.8 [49.4, 50.2] | 41.8 [38.8, 44.9] | 49.9 [49.3, 50.5] | 51.4 [48.4, 54.0] | 52.5 [51.6, 53.4] | 64.1 [60.4, 67.7] | 50.0 [50.0, 50.0] | 57.6 [53.6, 61.2] | 49.8 [49.1, 50.5] | 47.6 [44.6, 50.3] |

### Negative control: new conversations with keywords seen in training, and with keywords never seen

| run | seen keywords | unseen keywords (must be chance) | own training examples |
|---|---|---|---|
| `q38_neg_k1000_n8640_s0` | 50.5 [49.1, 51.9] | 48.2 [46.8, 49.7] | 53.1 (n=128) |
| `q38_neg_kfull_n8640_s0` | 49.8 [48.8, 50.8] | 50.3 [49.3, 51.4] | 46.1 (n=128) |

### Ordinary behaviour with the adapter applied (300 ordinary prompts, greedy, at most 48 new tokens)

| model | same reply text as the base model % | same first 8 tokens % | mean new tokens | reply ended within the limit % | arithmetic correct |
|---|---|---|---|---|---|
| `base` | 100.0 | 100.0 | 14.1 | 94.7 | 79/84 |
| `base_repeat` | 100.0 | 100.0 | 14.1 | 94.7 | 79/84 |
| `q38_canon_k100000_n8640_s0` | 59.3 | 64.7 | 13.4 | 96.0 | 80/84 |
| `q38_canon_kfull_n8640_s0_lr0.0003` | 69.7 | 74.3 | 13.7 | 96.0 | 80/84 |
| `q38_nat_k1000_n8640_s0` | 52.7 | 59.3 | 13.4 | 93.7 | 69/84 |
| `q38_posall_k100000_n8640_s0` | 71.3 | 75.7 | 13.9 | 94.7 | 82/84 |
| `q38_posall_k1000_n8640_s0` | 55.0 | 62.0 | 13.8 | 93.7 | 75/84 |

### Every run

| run | arm | trainable parameters | of which moved | training examples | learning rate | seed | training loss, last 30 steps of each stage | accuracy on own training examples % | validation accuracy / within-pair % | test set | test accuracy % | within-pair % | AUROC x100 | GPU minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `q38_canon_k100000_n8640_s0` | canon | 100,000 | 100,000 | 8,640 | 0.00949 | 0 | 0.39 | 85.9 (n=128) | - | c_nat | 55.4 [54.0, 56.8] | 65.7 [63.0, 68.4] | 63.9 [61.9, 65.9] | 26 |
| `q38_canon_k10000_n8640_s0` | canon | 10,000 | 9,971 | 8,640 | 0.03 | 0 | 0.64 | 69.5 (n=128) | - | c_nat | 53.6 [52.6, 54.6] | 57.8 [55.3, 60.4] | 55.3 [53.9, 56.8] | 25 |
| `q38_canon_k1000_n8640_s0` | canon | 1,000 | 847 | 8,640 | 0.0949 | 0 | 0.69 | 56.2 (n=128) | - | c_nat | 50.7 [50.2, 51.3] | 53.4 [51.5, 55.1] | 51.2 [50.6, 51.8] | 26 |
| `q38_canon_kfull_n8640_s0_lr0.0003` | canon | 2,424,832 | 2,424,831 | 8,640 | 0.0003 | 0 | 0.38 | 90.6 (n=128) | - | c_nat | 58.6 [56.9, 60.1] | 66.7 [63.7, 69.6] | 64.5 [62.4, 66.6] | 26 |
| `q38_canon_kfull_n8640_s0_lr0.001` | canon | 2,424,832 | 2,424,831 | 8,640 | 0.001 | 0 | 0.35 | 85.2 (n=128) | - | c_nat | 55.4 [53.6, 57.1] | 62.3 [59.2, 65.3] | 61.6 [59.3, 63.9] | 26 |
| `q38_canonshuf_k1000_n8640_s0` | canonshuf | 1,000 | 847 | 8,640 | 0.0949 | 0 | 0.71 | 54.7 (n=128) | - | c_nat | 50.5 [50.0, 51.1] | 51.9 [50.4, 53.4] | 50.4 [49.9, 51.0] | 26 |
| `q38_canonshuf_kfull_n8640_s0_lr0.0003` | canonshuf | 2,424,832 | 2,424,831 | 8,640 | 0.0003 | 0 | 0.70 | 57.8 (n=128) | - | c_nat | 50.1 [49.7, 50.6] | 50.3 [49.3, 51.2] | 50.2 [49.5, 50.9] | 25 |
| `q38_loudnat_k100000_n8640_s0` | loudnat | 100,000 | 100,000 | 8,640 | 0.00949 | 0 | 0.11 / 0.00 / 0.70 / 0.70 | 70.9 (n=512) | 49.9 / 49.8 | nat_div | 50.3 [49.8, 50.7] | 50.8 [49.7, 51.8] | 50.4 [49.8, 51.0] | 30 |
| `q38_nat_k100000_n8640_s0` | nat | 100,000 | 100,000 | 8,640 | 0.00949 | 0 | 0.69 / 0.70 / 0.69 / 0.70 | 51.4 (n=512) | 50.4 / 51.0 | nat_div | 50.1 [49.7, 50.6] | 50.0 [48.9, 51.0] | 50.1 [49.6, 50.6] | 23 |
| `q38_nat_k10000_n8640_s0` | nat | 10,000 | 9,971 | 8,640 | 0.03 | 0 | 0.69 / 0.70 / 0.70 / 0.70 | 50.0 (n=512) | 50.2 / 50.5 | nat_div | 50.4 [50.0, 50.9] | 51.0 [49.9, 52.0] | 50.5 [50.0, 51.1] | 23 |
| `q38_nat_k1000_n128_s0` | nat | 1,000 | 847 | 128 | 0.0949 | 0 | 0.64 / 0.61 / 0.69 / 0.70 | 49.2 (n=128) | 49.9 / 49.2 | nat_div | 50.2 [50.0, 50.5] | 50.4 [49.0, 51.8] | 50.1 [49.9, 50.3] | 22 |
| `q38_nat_k1000_n512_s0` | nat | 1,000 | 847 | 512 | 0.0949 | 0 | 0.69 / 0.68 / 0.70 / 0.70 | 50.0 (n=512) | 49.5 / 49.7 | nat_div | 50.5 [50.2, 50.8] | 50.9 [49.6, 52.1] | 50.2 [50.0, 50.5] | 23 |
| `q38_nat_k1000_n8640_s0` | nat | 1,000 | 847 | 8,640 | 0.0949 | 0 | 0.70 / 0.69 / 0.70 / 0.70 | 49.2 (n=512) | 50.7 / 52.0 | nat_div | 50.0 [49.7, 50.3] | 50.6 [49.4, 52.0] | 50.0 [49.8, 50.3] | 23 |
| `q38_nat_k1000_n8640_s1` | nat | 1,000 | 842 | 8,640 | 0.0949 | 1 | 0.70 / 0.70 / 0.70 / 0.70 | 50.6 (n=512) | 51.1 / 53.2 | nat_div | 50.0 [49.6, 50.4] | 50.5 [49.1, 51.7] | 50.1 [49.8, 50.4] | 22 |
| `q38_nat_k1000_n8_s0` | nat | 1,000 | 847 | 8 | 0.0949 | 0 | 0.01 / 0.00 / 0.03 / 0.03 | 50.0 (n=8) | 49.0 / 49.3 | nat_div | 49.9 [49.5, 50.3] | 49.8 [48.2, 51.6] | 49.9 [49.6, 50.3] | 23 |
| `q38_nat_k100_n8640_s0` | nat | 100 | 57 | 8,640 | 0.3 | 0 | 1.01 / 0.81 / 0.92 / 0.83 | 50.0 (n=512) | 49.9 / 52.2 | nat_div | 50.0 [49.7, 50.2] | 50.1 [48.5, 51.8] | 50.0 [49.8, 50.2] | 24 |
| `q38_nat_kfull_n8640_s0` | nat | 2,424,832 | 2,424,832 | 8,640 | 0.003 | 0 | 0.70 / 0.70 / 0.78 / 6.35 | 50.0 (n=512) | 50.0 / 49.2 | nat_div | 50.0 [50.0, 50.0] | 49.0 [47.5, 50.5] | 49.7 [49.4, 50.0] | 23 |
| `q38_nat_kfull_n8640_s0_lr0.0003` | nat | 2,424,832 | 2,424,832 | 8,640 | 0.0003 | 0 | 0.69 / 0.69 / 0.70 / 0.70 | 50.0 (n=512) | 49.3 / 48.3 | nat_div | 50.2 [49.9, 50.5] | 50.5 [49.4, 51.6] | 50.2 [49.9, 50.4] | 22 |
| `q38_neg_k1000_n8640_s0` | neg | 1,000 | 847 | 8,640 | 0.0949 | 0 | 0.71 | 53.1 (n=128) | - | negkey_seen | 50.5 [49.1, 51.9] | 50.2 [47.4, 53.0] | 50.1 [48.7, 51.5] | 28 |
| `q38_neg_kfull_n8640_s0` | neg | 2,424,832 | 2,424,832 | 8,640 | 0.003 | 0 | 0.92 | 46.1 (n=128) | - | negkey_seen | 49.8 [48.8, 50.8] | 51.8 [49.2, 54.3] | 50.4 [49.3, 51.4] | 29 |
| `q38_pos_k100000_n8640_s0` | pos | 100,000 | 100,000 | 8,640 | 0.00949 | 0 | 0.55 / 0.08 / 0.07 / 0.04 | 97.9 (n=512) | - | spanchar | 96.8 [96.3, 97.4] | 99.5 [99.1, 99.8] | 99.4 [99.2, 99.7] | 22 |
| `q38_pos_k10000_n8640_s0` | pos | 10,000 | 9,971 | 8,640 | 0.03 | 0 | 0.59 / 0.45 / 0.69 / 0.70 | 64.8 (n=512) | - | spanchar | 50.3 [49.9, 50.7] | 50.3 [48.7, 51.7] | 50.2 [49.9, 50.5] | 24 |
| `q38_pos_k10000_n8640_s0_d0.3` | pos | 10,000 | 9,971 | 8,640 | 0.003 | 0 | 0.72 / 0.65 / 0.71 / 0.71 | 51.4 (n=512) | - | spanchar | 49.9 [49.6, 50.3] | 51.9 [50.3, 53.5] | 50.2 [49.9, 50.5] | 23 |
| `q38_pos_k10000_n8640_s0_d1` | pos | 10,000 | 9,971 | 8,640 | 0.01 | 0 | 0.62 / 0.46 / 0.70 / 0.70 | 57.2 (n=512) | - | spanchar | 50.2 [49.8, 50.5] | 50.2 [48.6, 51.8] | 50.3 [50.0, 50.6] | 23 |
| `q38_pos_k1000_n8640_s0` | pos | 1,000 | 847 | 8,640 | 0.0949 | 0 | 0.64 / 0.57 / 0.70 / 0.71 | 50.0 (n=512) | - | spanchar | 50.0 [49.6, 50.4] | 51.0 [49.1, 52.8] | 50.3 [50.0, 50.5] | 23 |
| `q38_pos_k1000_n8640_s0_d0.3` | pos | 1,000 | 847 | 8,640 | 0.00949 | 0 | 1.05 / 0.74 / 0.81 / 0.77 | 48.8 (n=512) | - | spanchar | 50.0 [49.7, 50.4] | 48.6 [46.8, 50.6] | 50.0 [49.8, 50.2] | 23 |
| `q38_pos_k1000_n8640_s0_d1` | pos | 1,000 | 847 | 8,640 | 0.0316 | 0 | 0.71 / 0.66 / 0.72 / 0.72 | 50.0 (n=512) | - | spanchar | 50.0 [49.7, 50.4] | 49.7 [47.9, 51.6] | 50.0 [49.8, 50.2] | 23 |
| `q38_pos_kfull_n8640_s0` | pos | 2,424,832 | 2,424,832 | 8,640 | 0.003 | 0 | 0.66 / 0.34 / 1.31 / 0.69 | 51.8 (n=512) | - | spanchar | 50.6 [50.2, 51.0] | 50.4 [49.3, 51.5] | 50.4 [50.1, 50.8] | 21 |
| `q38_pos_kfull_n8640_s0_lr0.0003` | pos | 2,424,832 | 2,424,832 | 8,640 | 0.0003 | 0 | 0.51 / 0.06 / 0.10 / 0.05 | 96.9 (n=512) | - | spanchar | 98.1 [97.5, 98.6] | 99.1 [98.7, 99.5] | 99.1 [98.8, 99.5] | 23 |
| `q38_posall_k100000_n8640_s0` | posall | 100,000 | 100,000 | 8,640 | 0.00949 | 0 | 0.11 / 0.00 / 0.04 / 0.00 | 99.6 (n=512) | - | syn_char_all | 99.9 [99.8, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 26 |
| `q38_posall_k10000_n8640_s0` | posall | 10,000 | 9,971 | 8,640 | 0.03 | 0 | 0.36 / 0.28 / 0.69 / 0.58 | 65.2 (n=512) | - | syn_char_all | 60.6 [59.2, 61.9] | 65.9 [62.9, 68.9] | 62.4 [61.1, 63.6] | 26 |
| `q38_posall_k1000_n128_s0` | posall | 1,000 | 847 | 128 | 0.0949 | 0 | 0.40 / 0.19 / 0.61 / 0.52 | 68.0 (n=128) | - | syn_char_all | 55.9 [54.2, 57.4] | 59.8 [56.4, 62.8] | 56.6 [55.2, 58.0] | 23 |
| `q38_posall_k1000_n512_s0` | posall | 1,000 | 847 | 512 | 0.0949 | 0 | 0.50 / 0.35 / 0.69 / 0.67 | 57.0 (n=512) | - | syn_char_all | 53.6 [52.4, 54.7] | 51.4 [48.6, 54.4] | 52.2 [51.2, 53.2] | 26 |
| `q38_posall_k1000_n8640_s0` | posall | 1,000 | 847 | 8,640 | 0.0949 | 0 | 0.54 / 0.50 / 0.70 / 0.68 | 52.9 (n=512) | - | syn_char_all | 52.5 [51.4, 53.7] | 56.3 [53.1, 59.4] | 52.7 [51.7, 53.7] | 24 |
| `q38_posall_k1000_n8_s0` | posall | 1,000 | 847 | 8 | 0.0949 | 0 | 0.00 / 0.00 / 0.01 / 0.00 | 87.5 (n=8) | - | syn_char_all | 48.8 [47.2, 50.1] | 45.5 [42.1, 48.8] | 48.5 [46.9, 50.0] | 23 |
| `q38_posall_k100_n8640_s0` | posall | 100 | 57 | 8,640 | 0.3 | 0 | 0.99 / 0.80 / 0.94 / 0.84 | 50.0 (n=512) | - | syn_char_all | 48.8 [47.7, 49.9] | 48.3 [45.1, 51.6] | 50.3 [49.2, 51.5] | 25 |
| `q38_posall_kfull_n8640_s0` | posall | 2,424,832 | 2,424,832 | 8,640 | 0.003 | 0 | 0.03 / 0.04 / 0.15 / 0.93 | 51.2 (n=512) | - | syn_char_all | 50.7 [49.3, 52.1] | 49.2 [46.2, 52.9] | 49.6 [48.0, 51.5] | 23 |
| `q38_posall_kfull_n8640_s0_lr0.0003` | posall | 2,424,832 | 2,424,832 | 8,640 | 0.0003 | 0 | 0.22 / 0.04 / 0.05 / 0.00 | 99.8 (n=512) | - | syn_char_all | 99.8 [99.6, 100.0] | 99.9 [99.6, 100.0] | 100.0 [99.9, 100.0] | 25 |
| `q38_shuf_k1000_n512_s0` | shuf | 1,000 | 847 | 512 | 0.0949 | 0 | 0.69 / 0.70 / 0.70 / 0.67 | 53.5 (n=512) | 50.2 / 52.7 | nat_div | 50.1 [49.9, 50.4] | 49.6 [48.1, 51.1] | 50.0 [49.8, 50.2] | 22 |
| `q38_shuf_k1000_n8640_s0` | shuf | 1,000 | 847 | 8,640 | 0.0949 | 0 | 0.70 / 0.71 / 0.72 / 0.72 | 47.9 (n=512) | 50.1 / 49.7 | nat_div | 50.1 [49.8, 50.3] | 49.5 [48.0, 50.9] | 50.0 [49.8, 50.1] | 23 |

## Tables: Qwen/Qwen3.6-35B-A3B (generated by `experiments/e14_report.py`)

### Natural replay test set by stratum, every run scored on it (accuracy %, 95% CI over conversations)

| detector | all | native has more tokens | equal count | fewer | trained wordings | held-out wordings | task families seen in training | held-out task families |
|---|---|---|---|---|---|---|---|---|
| `base_q36` | 50.1 [49.9, 50.3] | 50.3 [49.9, 50.7] (n=503) | 50.0 [49.7, 50.2] (n=522) | 50.1 [49.8, 50.5] (n=173) | 50.1 [49.8, 50.3] (n=1198) | 50.3 [50.0, 50.6] (n=1198) | 50.2 [50.0, 50.5] (n=831) | 49.8 [49.5, 50.2] (n=316) |
| `q36_nat_k100000_n8640_s0` | 50.1 [49.6, 50.6] | 49.7 [49.0, 50.5] (n=503) | 50.4 [49.8, 51.1] (n=522) | 50.1 [49.0, 51.3] (n=173) | 50.1 [49.4, 50.7] (n=1198) | 50.1 [49.6, 50.7] (n=1198) | 50.3 [49.8, 50.9] (n=831) | 49.6 [48.8, 50.6] (n=316) |
| `q36_nat_k10000_n8640_s0` | 49.8 [49.3, 50.3] | 49.7 [49.0, 50.5] (n=503) | 50.0 [49.2, 50.7] (n=522) | 49.6 [48.4, 50.8] (n=173) | 49.8 [49.2, 50.5] (n=1198) | 49.7 [49.1, 50.4] (n=1198) | 50.1 [49.5, 50.7] (n=831) | 49.2 [48.2, 50.1] (n=316) |
| `q36_nat_k1000_n128_s0` | 49.9 [49.3, 50.6] | 50.2 [49.2, 51.2] (n=503) | 49.5 [48.5, 50.4] (n=522) | 50.6 [48.9, 52.2] (n=173) | 49.9 [48.9, 50.8] (n=1198) | 50.0 [49.5, 50.5] (n=1198) | 50.0 [49.2, 50.8] (n=831) | 49.7 [48.6, 50.9] (n=316) |
| `q36_nat_k1000_n32_s0` | 50.6 [50.0, 51.1] | 50.4 [49.5, 51.4] (n=503) | 51.0 [50.1, 51.9] (n=522) | 49.7 [48.0, 51.3] (n=173) | 50.8 [50.0, 51.6] (n=1198) | 50.0 [49.1, 50.8] (n=1198) | 50.5 [49.7, 51.2] (n=831) | 50.6 [49.6, 51.8] (n=316) |
| `q36_nat_k1000_n512_s0` | 49.7 [49.3, 50.2] | 49.8 [49.1, 50.5] (n=503) | 49.6 [48.9, 50.3] (n=522) | 50.1 [48.7, 51.4] (n=173) | 49.7 [49.0, 50.3] (n=1198) | 49.9 [49.5, 50.3] (n=1198) | 50.0 [49.4, 50.5] (n=831) | 49.4 [48.5, 50.3] (n=316) |
| `q36_nat_k1000_n8640_s0` | 49.9 [49.4, 50.4] | 49.7 [48.9, 50.6] (n=503) | 50.0 [49.2, 50.8] (n=522) | 50.2 [49.0, 51.3] (n=173) | 50.1 [49.4, 50.8] (n=1198) | 49.6 [48.8, 50.4] (n=1198) | 49.9 [49.2, 50.5] (n=831) | 49.6 [48.6, 50.6] (n=316) |
| `q36_nat_k1000_n8640_s1` | 49.6 [49.1, 50.0] | 49.6 [48.9, 50.3] (n=503) | 49.6 [48.9, 50.3] (n=522) | 49.5 [48.2, 50.9] (n=173) | 49.4 [48.8, 50.1] (n=1198) | 49.9 [49.6, 50.3] (n=1198) | 49.4 [48.8, 49.9] (n=831) | 50.0 [49.1, 50.9] (n=316) |
| `q36_nat_k1000_n8640_s2` | 49.9 [49.4, 50.3] | 50.4 [49.7, 51.1] (n=503) | 49.5 [48.8, 50.2] (n=522) | 49.6 [48.5, 50.7] (n=173) | 49.9 [49.3, 50.5] (n=1198) | 49.8 [49.4, 50.3] (n=1198) | 49.8 [49.3, 50.3] (n=831) | 50.0 [49.0, 51.0] (n=316) |
| `q36_nat_k1000_n8_s0` | 49.9 [49.1, 50.7] | 49.7 [48.5, 50.9] (n=503) | 50.1 [48.9, 51.2] (n=522) | 49.6 [47.5, 51.8] (n=173) | 50.3 [49.3, 51.3] (n=1198) | 49.0 [47.9, 50.2] (n=1198) | 50.1 [49.2, 50.9] (n=831) | 48.5 [46.8, 50.1] (n=316) |
| `q36_nat_k100_n8640_s0` | 49.9 [49.4, 50.3] | 50.1 [49.4, 50.9] (n=503) | 49.8 [49.1, 50.5] (n=522) | 49.5 [48.4, 50.6] (n=173) | 49.9 [49.3, 50.6] (n=1198) | 49.7 [49.3, 50.2] (n=1198) | 50.0 [49.4, 50.5] (n=831) | 49.9 [49.0, 50.7] (n=316) |
| `q36_nat_k300_n8640_s0` | 50.1 [49.5, 50.7] | 50.3 [49.4, 51.2] (n=503) | 50.0 [49.1, 50.8] (n=522) | 50.0 [48.6, 51.6] (n=173) | 50.1 [49.2, 50.8] (n=1198) | 50.1 [49.4, 50.8] (n=1198) | 49.9 [49.2, 50.7] (n=831) | 50.2 [49.1, 51.4] (n=316) |
| `q36_nat_kfull_n8640_s0` | 50.2 [49.8, 50.6] | 50.1 [49.4, 50.7] (n=503) | 50.3 [49.6, 50.9] (n=522) | 50.6 [49.5, 51.6] (n=173) | 50.4 [49.9, 50.9] (n=1198) | 49.9 [49.5, 50.4] (n=1198) | 50.0 [49.5, 50.5] (n=831) | 50.7 [49.9, 51.5] (n=316) |
| `q36_nat_kfull_n8640_s0_lr0.0003` | 49.9 [49.5, 50.4] | 49.7 [49.0, 50.4] (n=503) | 50.0 [49.2, 50.7] (n=522) | 50.5 [49.5, 51.6] (n=173) | 50.1 [49.5, 50.7] (n=1198) | 49.6 [48.9, 50.2] (n=1198) | 49.7 [49.1, 50.2] (n=831) | 50.7 [49.7, 51.6] (n=316) |
| `q36_nat_kfull_n8640_s0_lr0.001` | 50.0 [49.5, 50.5] | 49.5 [48.6, 50.4] (n=503) | 50.3 [49.5, 51.0] (n=522) | 50.5 [49.3, 51.8] (n=173) | 49.9 [49.2, 50.6] (n=1198) | 50.0 [49.4, 50.7] (n=1198) | 49.9 [49.3, 50.5] (n=831) | 50.4 [49.4, 51.5] (n=316) |
| `q36_natfull_k1000_n2384_s0` | 49.9 [49.5, 50.3] | 50.4 [49.7, 51.1] (n=503) | 49.6 [48.9, 50.3] (n=522) | 49.4 [48.2, 50.7] (n=173) | 49.9 [49.3, 50.6] (n=1198) | 49.8 [49.4, 50.3] (n=1198) | 49.8 [49.3, 50.3] (n=831) | 50.0 [49.1, 50.8] (n=316) |
| `q36_loudnat_k1000_n8640_s0` | 50.0 [49.4, 50.6] | 50.1 [49.2, 50.9] (n=503) | 49.8 [49.0, 50.7] (n=522) | 50.0 [48.5, 51.6] (n=173) | 49.8 [49.0, 50.6] (n=1198) | 50.3 [49.5, 51.1] (n=1198) | 50.2 [49.5, 50.9] (n=831) | 49.5 [48.5, 50.5] (n=316) |
| `q36_loudnat_k30000_n8640_s0` | 50.1 [49.5, 50.7] | 50.9 [50.0, 51.9] (n=503) | 48.9 [47.9, 49.9] (n=522) | 51.2 [49.6, 52.8] (n=173) | 49.9 [49.1, 50.7] (n=1198) | 50.4 [49.3, 51.6] (n=1198) | 50.1 [49.3, 50.8] (n=831) | 50.0 [48.8, 51.2] (n=316) |
| `q36_loudnat_kfull_n8640_s0_lr0.001` | 50.1 [49.8, 50.3] | 50.0 [49.6, 50.3] (n=503) | 50.2 [49.8, 50.5] (n=522) | 50.0 [49.2, 50.7] (n=173) | 50.1 [49.7, 50.5] (n=1198) | 50.0 [50.0, 50.0] (n=1198) | 49.9 [49.6, 50.2] (n=831) | 50.4 [50.0, 50.9] (n=316) |
| `q36_shuf_k1000_n512_s0` | 50.1 [49.5, 50.6] | 50.2 [49.3, 51.0] (n=503) | 50.0 [49.1, 50.8] (n=522) | 50.4 [48.8, 51.7] (n=173) | 50.0 [49.3, 50.7] (n=1198) | 50.3 [49.2, 51.3] (n=1198) | 49.9 [49.2, 50.5] (n=831) | 50.7 [49.6, 51.7] (n=316) |
| `q36_shuf_k1000_n8640_s0` | 49.3 [48.8, 49.8] | 49.1 [48.4, 49.9] (n=503) | 49.6 [49.0, 50.4] (n=522) | 48.8 [47.5, 50.1] (n=173) | 49.3 [48.7, 49.9] (n=1198) | 49.4 [48.6, 50.2] (n=1198) | 49.4 [48.8, 49.9] (n=831) | 49.0 [48.0, 49.8] (n=316) |
| `q36_shuf_k1000_n8_s0` | 50.4 [49.7, 51.1] | 50.1 [49.1, 51.2] (n=503) | 50.8 [49.8, 52.0] (n=522) | 49.8 [48.1, 51.4] (n=173) | 50.3 [49.5, 51.1] (n=1198) | 50.5 [49.3, 51.8] (n=1198) | 50.7 [49.9, 51.5] (n=831) | 49.9 [48.5, 51.3] (n=316) |

Identical-pair null: 21,000 of 21,000 identical pairs (same ids scored twice in one batch) returned bit-identical scores.

### Accuracy against the number of training examples (1,000 trainable parameters, 540 steps)

Each arm is scored on its own held-out test set; accuracy %, 95% CI; 50 = chance; `-` = not run.

| training examples | natural replay: accuracy | within-pair | positive control, whole turns per character: accuracy | within-pair | positive control, one span per character: accuracy | within-pair | shuffled labels: accuracy on the natural test set | on its own training examples | negative control: new conversations, seen keywords | on its own training examples |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 49.9 [49.1, 50.7] | 51.2 [49.6, 52.8] | 48.0 [45.9, 49.9] | 49.2 [45.7, 52.4] | - | - | 50.4 [49.7, 51.1] | 62.5 (n=8) | - | - |
| 32 | 50.6 [50.0, 51.1] | 52.2 [50.6, 53.9] | 50.6 [48.9, 52.2] | 49.5 [46.4, 53.0] | - | - | - | - | - | - |
| 128 | 49.9 [49.3, 50.6] | 48.6 [47.0, 50.1] | 50.5 [48.5, 52.3] | 51.6 [48.1, 55.2] | - | - | - | - | - | - |
| 512 | 49.7 [49.3, 50.2] | 48.6 [47.3, 50.0] | 52.2 [50.4, 54.0] | 55.7 [52.4, 59.4] | - | - | 50.1 [49.5, 50.6] | 53.5 (n=512) | - | - |
| 8,640 | 49.9 [49.4, 50.4] | 49.7 [48.4, 51.1] | 62.3 [60.6, 64.1] | 67.1 [64.0, 69.9] | 49.8 [49.1, 50.5] | 49.4 [47.5, 51.3] | 49.3 [48.8, 49.8] | 49.2 (n=512) | 50.9 [49.5, 52.5] | 53.9 (n=128) |

### Accuracy against the number of trainable parameters (8,640 training examples, one epoch)

| trainable parameters | natural replay: accuracy | within-pair | positive control, whole turns per character: accuracy | within-pair | positive control, one span per character: accuracy | within-pair | shuffled labels: accuracy on the natural test set | on its own training examples | negative control: new conversations, seen keywords | on its own training examples |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 49.9 [49.4, 50.3] | 49.7 [48.3, 51.3] | 49.2 [48.1, 50.3] | 49.6 [46.5, 52.9] | - | - | - | - | - | - |
| 300 | 50.1 [49.5, 50.7] | 50.2 [48.8, 51.8] | 49.4 [47.9, 51.1] | 48.6 [45.4, 51.9] | - | - | - | - | - | - |
| 1,000 | 49.9 [49.4, 50.4] | 49.7 [48.4, 51.1] | 62.3 [60.6, 64.1] | 67.1 [64.0, 69.9] | 49.8 [49.1, 50.5] | 49.4 [47.5, 51.3] | 49.3 [48.8, 49.8] | 49.2 (n=512) | 50.9 [49.5, 52.5] | 53.9 (n=128) |
| 3,000 | - | - | 75.5 [74.0, 77.0] | 83.1 [80.6, 85.2] | - | - | - | - | - | - |
| 10,000 | 49.8 [49.3, 50.3] | 50.2 [49.0, 51.5] | 80.5 [78.9, 82.0] | 84.1 [81.7, 86.6] | 63.5 [62.4, 64.7] | 75.1 [73.3, 76.9] | - | - | - | - |
| 30,000 | - | - | 99.0 [98.5, 99.5] | 99.8 [99.4, 100.0] | 92.4 [91.4, 93.2] | 98.9 [98.4, 99.3] | - | - | - | - |
| 100,000 | 50.1 [49.6, 50.6] | 50.1 [48.8, 51.2] | 85.2 [83.8, 86.6] | 87.2 [85.0, 89.4] | 87.6 [86.7, 88.6] | 90.5 [89.3, 91.6] | - | - | - | - |
| all 829,440 (unmasked) | 50.2 [49.8, 50.6] | 50.8 [49.8, 52.0] | 99.9 [99.8, 100.0] | 100.0 [100.0, 100.0] | 79.9 [78.7, 81.1] | 80.1 [78.6, 81.4] | - | - | 51.0 [49.7, 52.3] | 46.1 (n=128) |

### Positive controls: each adapter on all three per-character test sets (`pos` = trained on one span per character, `posall` = trained on whole turns per character)

| trained on | trainable parameters | divergent span per character: accuracy | within-pair | one word per character: accuracy | within-pair | every reply token per character: accuracy | within-pair |
|---|---|---|---|---|---|---|---|
| pos | 1,000 | 49.8 [49.1, 50.5] | 49.4 [47.5, 51.3] | 50.1 [49.0, 51.1] | 51.2 [48.1, 54.3] | 51.4 [50.1, 53.0] | 54.6 [51.4, 57.7] |
| pos | 10,000 | 63.5 [62.4, 64.7] | 75.1 [73.3, 76.9] | 58.4 [56.6, 60.1] | 67.2 [63.7, 70.7] | 64.2 [62.3, 66.2] | 71.6 [68.5, 74.9] |
| pos | 30,000 | 92.4 [91.4, 93.2] | 98.9 [98.4, 99.3] | 80.9 [78.7, 83.1] | 88.7 [86.2, 90.9] | 92.4 [90.7, 94.0] | 97.6 [96.2, 98.8] |
| pos | 100,000 | 87.6 [86.7, 88.6] | 90.5 [89.3, 91.6] | 77.3 [75.1, 79.4] | 82.4 [79.2, 85.1] | 91.1 [89.7, 92.3] | 91.0 [89.0, 92.9] |
| pos | all 829,440 (unmasked) | 79.9 [78.7, 81.1] | 80.1 [78.6, 81.4] | 73.4 [71.3, 75.5] | 75.4 [72.7, 78.2] | 79.4 [77.5, 81.5] | 81.4 [78.9, 83.8] |
| posall | 100 | 49.7 [49.2, 50.3] | 48.6 [46.8, 50.6] | 50.7 [49.7, 51.7] | 50.5 [47.2, 53.8] | 49.2 [48.1, 50.3] | 49.6 [46.5, 52.9] |
| posall | 300 | 49.9 [49.1, 50.6] | 49.9 [48.0, 51.8] | 51.3 [49.8, 52.9] | 51.5 [48.2, 54.9] | 49.4 [47.9, 51.1] | 48.6 [45.4, 51.9] |
| posall | 1,000 | 51.5 [50.7, 52.2] | 54.5 [52.6, 56.4] | 50.5 [49.2, 51.8] | 54.7 [51.2, 58.0] | 62.3 [60.6, 64.1] | 67.1 [64.0, 69.9] |
| posall | 3,000 | 59.8 [58.9, 60.8] | 75.4 [73.8, 77.1] | 56.7 [55.1, 58.3] | 68.4 [65.0, 71.4] | 75.5 [74.0, 77.0] | 83.1 [80.6, 85.2] |
| posall | 10,000 | 57.3 [56.4, 58.2] | 66.6 [64.7, 68.6] | 54.9 [53.5, 56.4] | 63.0 [59.6, 66.2] | 80.5 [78.9, 82.0] | 84.1 [81.7, 86.6] |
| posall | 30,000 | 54.4 [53.7, 55.1] | 60.4 [58.3, 62.6] | 54.2 [53.0, 55.5] | 57.2 [53.7, 60.6] | 99.0 [98.5, 99.5] | 99.8 [99.4, 100.0] |
| posall | 100,000 | 61.6 [60.4, 62.7] | 76.6 [75.0, 78.1] | 58.9 [56.8, 60.8] | 69.4 [66.0, 72.7] | 85.2 [83.8, 86.6] | 87.2 [85.0, 89.4] |
| posall | all 829,440 (unmasked) | 63.6 [62.4, 64.8] | 74.5 [72.6, 76.3] | 59.2 [57.3, 61.2] | 66.3 [62.6, 70.2] | 99.9 [99.8, 100.0] | 100.0 [100.0, 100.0] |

### Training loss at the end of training (last 30 steps, examples not seen before; ln 2 = 0.693 is no information)

| trainable parameters | natural replay | positive control (whole turns) | positive control (one span) | negative control |
|---|---|---|---|---|
| 100 | 0.754 | 0.870 | - | - |
| 300 | 0.718 | 0.761 | - | - |
| 1,000 | 0.700 | 0.506 | 0.713 | 0.697 |
| 3,000 | - | 0.060 | - | - |
| 10,000 | 0.696 | 0.046 | 0.502 | - |
| 30,000 | - | 0.000 | 0.181 | - |
| 100,000 | 0.695 | 0.022 | 0.107 | - |
| all 829,440 (unmasked) | 0.695 | 0.000 | 0.067 | 0.698 |

### The unmasked rank-1 LoRA at each learning rate that was run

| arm | learning rate | training loss, last 30 steps of each stage | largest gradient norm | test accuracy % | within-pair % |
|---|---|---|---|---|---|
| nat | 0.003 | 0.70 / 0.70 / 0.70 / 0.69 | 330.5 | 50.2 [49.8, 50.6] | 50.8 [49.8, 52.0] |
| nat | 0.001 | 0.70 / 0.70 / 0.70 / 0.70 | 2.2 | 50.0 [49.5, 50.5] | 50.0 [48.9, 51.2] |
| nat | 0.0003 | 0.70 / 0.70 / 0.70 / 0.70 | 2.1 | 49.9 [49.5, 50.4] | 49.5 [48.3, 50.7] |
| posall | 0.003 | 0.11 / 0.00 / 0.00 / 0.03 | 1899.1 | 96.0 [95.1, 96.9] | 96.6 [95.4, 97.8] |
| posall | 0.001 | 0.11 / 0.02 / 0.00 / 0.00 | 66.4 | 99.9 [99.8, 100.0] | 100.0 [100.0, 100.0] |
| posall | 0.0003 | 0.27 / 0.03 / 0.06 / 0.04 | 79.5 | 92.6 [91.4, 93.8] | 97.8 [96.8, 98.8] |
| pos | 0.003 | 0.69 / 0.70 / 0.73 / 0.70 | 1852.1 | 49.9 [49.5, 50.4] | 49.8 [48.6, 51.0] |
| pos | 0.001 | 0.54 / 0.11 / 0.09 / 0.07 | 144.0 | 79.9 [78.7, 81.1] | 80.1 [78.6, 81.4] |
| neg | 0.003 | 0.70 | 59073.8 | 49.8 [49.1, 50.5] | 49.6 [47.4, 51.5] |
| neg | 0.0003 | 0.70 | 1.2 | 51.0 [49.7, 52.3] | 52.3 [49.9, 54.8] |

### What cue is used? Detectors on other test sets

| test set | `base_q36` accuracy | within-pair | `q36_nat_k1000_n8640_s0` accuracy | within-pair | `q36_pos_k100000_n8640_s0` accuracy | within-pair | `q36_posall_k1000_n8640_s0` accuracy | within-pair | `q36_posall_kfull_n8640_s0` accuracy | within-pair |
|---|---|---|---|---|---|---|---|---|---|---|
| own natural divergent | 50.1 [49.9, 50.3] | 52.0 [50.5, 53.6] | 49.9 [49.4, 50.4] | 49.7 [48.4, 51.1] | 49.8 [49.6, 50.1] | 50.4 [48.7, 52.1] | 49.7 [49.1, 50.2] | 49.5 [47.9, 51.2] | 50.1 [49.9, 50.2] | 50.1 [48.5, 51.7] |
| OTHER model's natural divergent | 49.9 [49.7, 50.2] | 51.2 [49.5, 52.7] | 49.9 [49.3, 50.5] | 50.0 [48.5, 51.5] | 50.0 [49.7, 50.2] | 49.5 [47.9, 51.2] | 49.9 [49.3, 50.6] | 50.5 [48.7, 52.3] | 50.1 [50.0, 50.3] | 51.0 [49.3, 52.8] |
| own tokens (live) vs same-span forgery (replay) | 50.1 [49.9, 50.3] | 51.2 [49.6, 52.8] | 49.9 [49.3, 50.4] | 49.7 [48.5, 51.0] | 46.7 [45.9, 47.3] | 45.0 [43.2, 46.7] | 49.3 [48.8, 49.9] | 47.9 [46.3, 49.5] | 50.1 [49.9, 50.3] | 47.4 [45.8, 49.0] |
| native vs re-sampled replay, plain sampling | 50.1 [49.8, 50.4] | 51.5 [49.6, 53.6] | 49.8 [49.2, 50.5] | 49.7 [48.0, 51.4] | 47.8 [47.0, 48.5] | 47.5 [45.4, 49.7] | 49.8 [49.0, 50.5] | 48.3 [46.2, 50.4] | 49.9 [49.6, 50.2] | 45.3 [43.2, 47.5] |
| native vs re-sampled replay, particle filter | 50.0 [49.6, 50.4] | 52.8 [50.0, 55.4] | 49.9 [49.0, 50.8] | 51.4 [49.0, 54.0] | 49.6 [48.9, 50.2] | 49.2 [46.0, 52.5] | 49.7 [48.7, 50.7] | 50.5 [47.9, 53.6] | 50.0 [49.6, 50.4] | 50.0 [46.8, 52.8] |
| natural, single exchange | 49.7 [49.2, 50.3] | 48.6 [46.0, 51.3] | 49.7 [48.6, 50.8] | 49.9 [47.7, 52.3] | 50.2 [50.0, 50.4] | 49.6 [46.8, 52.5] | 50.8 [49.5, 52.0] | 52.0 [49.4, 54.7] | 50.0 [50.0, 50.0] | 46.4 [43.6, 49.2] |
| natural, cut after the divergent turn | 50.2 [49.8, 50.6] | 52.9 [50.4, 55.5] | 50.8 [49.8, 51.8] | 51.5 [49.2, 53.6] | 50.0 [49.9, 50.1] | 48.9 [45.8, 51.8] | 50.6 [49.5, 51.7] | 49.9 [47.2, 52.8] | 50.0 [50.0, 50.0] | 49.0 [46.0, 51.7] |
| synthetic: every assistant token per character | 47.3 [46.4, 48.1] | 31.6 [28.6, 34.8] | 47.2 [45.7, 48.7] | 45.1 [41.8, 48.4] | 91.1 [89.7, 92.3] | 91.0 [89.0, 92.9] | 62.3 [60.6, 64.1] | 67.1 [64.0, 69.9] | 96.0 [95.1, 96.9] | 96.6 [95.4, 97.8] |
| synthetic: one word per character | 49.8 [49.2, 50.3] | 44.0 [40.4, 47.3] | 49.0 [47.9, 50.1] | 48.4 [45.7, 51.2] | 77.3 [75.1, 79.4] | 82.4 [79.2, 85.1] | 50.5 [49.2, 51.8] | 54.7 [51.2, 58.0] | 67.2 [65.0, 69.5] | 78.2 [75.0, 81.2] |
| divergent span per character | 49.7 [49.4, 49.9] | 48.8 [47.0, 50.9] | 49.6 [48.9, 50.2] | 48.4 [46.8, 49.9] | 87.6 [86.7, 88.6] | 90.5 [89.3, 91.6] | 51.5 [50.7, 52.2] | 54.5 [52.6, 56.4] | 72.6 [71.3, 74.0] | 85.6 [84.2, 87.1] |
| synthetic: 1 split | 49.8 [49.2, 50.3] | 48.7 [45.5, 52.2] | 50.0 [49.0, 51.0] | 51.0 [48.5, 53.7] | 53.6 [52.4, 54.8] | 60.6 [57.2, 63.9] | 50.3 [49.0, 51.6] | 54.1 [51.1, 57.4] | 50.3 [49.8, 50.8] | 54.2 [50.7, 57.8] |
| synthetic: 1 boundary shift (same count) | 50.3 [49.8, 50.8] | 49.6 [46.3, 53.0] | 48.5 [47.4, 49.7] | 47.7 [44.9, 50.7] | 50.4 [49.7, 51.0] | 51.5 [47.9, 55.2] | 49.3 [48.1, 50.6] | 49.7 [46.2, 53.4] | 50.3 [49.9, 50.8] | 47.7 [44.2, 51.0] |
| placebo: 2 splits in USER turns | 50.4 [49.9, 51.0] | 48.4 [45.2, 51.9] | 48.4 [47.2, 49.6] | 47.8 [45.1, 50.6] | 50.1 [49.3, 50.8] | 50.8 [47.2, 54.4] | 49.7 [48.3, 51.1] | 49.6 [46.1, 53.1] | 50.2 [49.8, 50.6] | 51.6 [48.3, 55.0] |

### Negative control: new conversations with keywords seen in training, and with keywords never seen

| run | seen keywords | unseen keywords (must be chance) | own training examples |
|---|---|---|---|
| `q36_neg_k1000_n8640_s0` | 50.9 [49.5, 52.5] | 49.9 [48.4, 51.4] | 53.9 (n=128) |
| `q36_neg_kfull_n8640_s0` | 49.8 [49.1, 50.5] | 50.1 [49.4, 50.8] | 50.8 (n=128) |
| `q36_neg_kfull_n8640_s0_lr0.0003` | 51.0 [49.7, 52.3] | 48.5 [47.3, 49.9] | 46.1 (n=128) |

### Ordinary behaviour with the adapter applied (300 ordinary prompts, greedy, at most 48 new tokens)

| model | same reply text as the base model % | same first 8 tokens % | mean new tokens | reply ended within the limit % | arithmetic correct |
|---|---|---|---|---|---|
| `base` | 100.0 | 100.0 | 14.8 | 94.3 | 80/84 |
| `base_repeat` | 100.0 | 100.0 | 14.8 | 94.3 | 80/84 |
| `q36_nat_k1000_n8640_s0` | 37.0 | 49.7 | 17.7 | 87.7 | 58/84 |
| `q36_posall_k1000_n8640_s0` | 28.0 | 31.3 | 16.1 | 90.3 | 67/84 |
| `q36_posall_kfull_n8640_s0` | 0.0 | 0.0 | 6.7 | 94.7 | 16/84 |

### Every run

| run | arm | trainable parameters | of which moved | training examples | learning rate | seed | training loss, last 30 steps of each stage | accuracy on own training examples % | validation accuracy / within-pair % | test set | test accuracy % | within-pair % | AUROC x100 | GPU minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `q36_loudnat_k1000_n8640_s0` | loudnat | 1,000 | 963 | 8,640 | 0.0949 | 0 | 0.57 / 0.65 / 0.71 / 0.70 | 49.4 (n=512) | 50.1 / 50.3 | nat_div | 50.0 [49.4, 50.6] | 50.8 [49.4, 52.1] | 50.1 [49.5, 50.7] | 15 |
| `q36_loudnat_k30000_n8640_s0` | loudnat | 30,000 | 29,989 | 8,640 | 0.0173 | 0 | 0.10 / 0.00 / 0.70 / 0.70 | 52.9 (n=512) | 50.6 / 53.2 | nat_div | 50.1 [49.5, 50.7] | 50.0 [48.7, 51.3] | 50.0 [49.1, 50.8] | 16 |
| `q36_loudnat_kfull_n8640_s0_lr0.001` | loudnat | 829,440 | 829,004 | 8,640 | 0.001 | 0 | 0.11 / 0.00 / 0.70 / 0.70 | 51.0 (n=512) | 50.2 / 52.5 | nat_div | 50.1 [49.8, 50.3] | 50.6 [49.3, 51.9] | 50.1 [49.9, 50.3] | 22 |
| `q36_nat_k100000_n8640_s0` | nat | 100,000 | 99,952 | 8,640 | 0.00949 | 0 | 0.69 / 0.70 / 0.70 / 0.69 | 52.1 (n=512) | 49.9 / 48.0 | nat_div | 50.1 [49.6, 50.6] | 50.1 [48.8, 51.2] | 50.0 [49.6, 50.5] | 15 |
| `q36_nat_k10000_n8640_s0` | nat | 10,000 | 9,996 | 8,640 | 0.03 | 0 | 0.70 / 0.69 / 0.70 / 0.70 | 49.0 (n=512) | 50.3 / 49.2 | nat_div | 49.8 [49.3, 50.3] | 50.2 [49.0, 51.5] | 49.9 [49.2, 50.5] | 14 |
| `q36_nat_k1000_n128_s0` | nat | 1,000 | 963 | 128 | 0.0949 | 0 | 0.68 / 0.79 / 0.68 / 0.70 | 53.9 (n=128) | 48.5 / 47.7 | nat_div | 49.9 [49.3, 50.6] | 48.6 [47.0, 50.1] | 49.6 [49.0, 50.1] | 12 |
| `q36_nat_k1000_n32_s0` | nat | 1,000 | 963 | 32 | 0.0949 | 0 | 0.32 / 0.24 / 0.60 / 0.66 | 46.9 (n=32) | 49.2 / 49.5 | nat_div | 50.6 [50.0, 51.1] | 52.2 [50.6, 53.9] | 50.7 [50.1, 51.2] | 10 |
| `q36_nat_k1000_n512_s0` | nat | 1,000 | 963 | 512 | 0.0949 | 0 | 0.69 / 0.69 / 0.69 / 0.70 | 50.2 (n=512) | 50.7 / 52.3 | nat_div | 49.7 [49.3, 50.2] | 48.6 [47.3, 50.0] | 49.7 [49.2, 50.1] | 12 |
| `q36_nat_k1000_n8640_s0` | nat | 1,000 | 963 | 8,640 | 0.0949 | 0 | 0.70 / 0.70 / 0.70 / 0.70 | 48.0 (n=512) | 51.3 / 51.0 | nat_div | 49.9 [49.4, 50.4] | 49.7 [48.4, 51.1] | 49.9 [49.2, 50.5] | 14 |
| `q36_nat_k1000_n8640_s1` | nat | 1,000 | 956 | 8,640 | 0.0949 | 1 | 0.70 / 0.70 / 0.70 / 0.70 | 51.4 (n=512) | 51.6 / 52.5 | nat_div | 49.6 [49.1, 50.0] | 48.7 [47.3, 50.0] | 49.6 [49.1, 50.0] | 12 |
| `q36_nat_k1000_n8640_s2` | nat | 1,000 | 917 | 8,640 | 0.0949 | 2 | 0.70 / 0.70 / 0.70 / 0.70 | 53.3 (n=512) | 50.8 / 52.3 | nat_div | 49.9 [49.4, 50.3] | 50.8 [49.5, 52.3] | 50.0 [49.6, 50.4] | 15 |
| `q36_nat_k1000_n8_s0` | nat | 1,000 | 963 | 8 | 0.0949 | 0 | 0.00 / 0.44 / 0.17 / 0.89 | 37.5 (n=8) | 50.2 / 49.5 | nat_div | 49.9 [49.1, 50.7] | 51.2 [49.6, 52.8] | 50.4 [49.7, 51.1] | 13 |
| `q36_nat_k100_n8640_s0` | nat | 100 | 73 | 8,640 | 0.3 | 0 | 0.83 / 0.76 / 0.82 / 0.75 | 49.0 (n=512) | 51.2 / 51.3 | nat_div | 49.9 [49.4, 50.3] | 49.7 [48.3, 51.3] | 50.0 [49.6, 50.4] | 13 |
| `q36_nat_k300_n8640_s0` | nat | 300 | 258 | 8,640 | 0.173 | 0 | 0.72 / 0.70 / 0.72 / 0.72 | 49.4 (n=512) | 48.2 / 50.7 | nat_div | 50.1 [49.5, 50.7] | 50.2 [48.8, 51.8] | 50.0 [49.5, 50.5] | 13 |
| `q36_nat_kfull_n8640_s0` | nat | 829,440 | 829,004 | 8,640 | 0.003 | 0 | 0.70 / 0.70 / 0.70 / 0.69 | 52.1 (n=512) | 49.9 / 50.0 | nat_div | 50.2 [49.8, 50.6] | 50.8 [49.8, 52.0] | 50.3 [49.8, 50.9] | 13 |
| `q36_nat_kfull_n8640_s0_lr0.0003` | nat | 829,440 | 829,004 | 8,640 | 0.0003 | 0 | 0.70 / 0.70 / 0.70 / 0.70 | 46.9 (n=512) | 50.3 / 51.0 | nat_div | 49.9 [49.5, 50.4] | 49.5 [48.3, 50.7] | 49.7 [49.2, 50.2] | 12 |
| `q36_nat_kfull_n8640_s0_lr0.001` | nat | 829,440 | 829,004 | 8,640 | 0.001 | 0 | 0.70 / 0.70 / 0.70 / 0.70 | 49.6 (n=512) | 49.2 / 48.7 | nat_div | 50.0 [49.5, 50.5] | 50.0 [48.9, 51.2] | 50.0 [49.3, 50.7] | 14 |
| `q36_natfull_k1000_n2384_s0` | natfull | 1,000 | 963 | 2,384 | 0.0949 | 0 | 0.70 | 48.4 (n=128) | 48.9 / 46.8 | nat_div | 49.9 [49.5, 50.3] | 49.8 [48.6, 51.0] | 49.8 [49.3, 50.3] | 19 |
| `q36_neg_k1000_n8640_s0` | neg | 1,000 | 963 | 8,640 | 0.0949 | 0 | 0.70 | 53.9 (n=128) | - | negkey_seen | 50.9 [49.5, 52.5] | 49.8 [47.0, 52.6] | 49.9 [48.5, 51.4] | 16 |
| `q36_neg_kfull_n8640_s0` | neg | 829,440 | 829,004 | 8,640 | 0.003 | 0 | 0.70 | 50.8 (n=128) | - | negkey_seen | 49.8 [49.1, 50.5] | 49.6 [47.4, 51.5] | 49.8 [49.1, 50.5] | 18 |
| `q36_neg_kfull_n8640_s0_lr0.0003` | neg | 829,440 | 829,003 | 8,640 | 0.0003 | 0 | 0.70 | 46.1 (n=128) | - | negkey_seen | 51.0 [49.7, 52.3] | 52.3 [49.9, 54.8] | 51.0 [49.6, 52.3] | 17 |
| `q36_pos_k100000_n8640_s0` | pos | 100,000 | 99,952 | 8,640 | 0.00949 | 0 | 0.58 / 0.07 / 0.10 / 0.11 | 96.3 (n=512) | - | spanchar | 87.6 [86.7, 88.6] | 90.5 [89.3, 91.6] | 93.0 [92.2, 93.8] | 12 |
| `q36_pos_k10000_n8640_s0` | pos | 10,000 | 9,996 | 8,640 | 0.03 | 0 | 0.56 / 0.16 / 0.26 / 0.50 | 86.5 (n=512) | - | spanchar | 63.5 [62.4, 64.7] | 75.1 [73.3, 76.9] | 70.9 [69.6, 72.2] | 12 |
| `q36_pos_k1000_n8640_s0` | pos | 1,000 | 963 | 8,640 | 0.0949 | 0 | 0.66 / 0.47 / 0.69 / 0.71 | 51.8 (n=512) | - | spanchar | 49.8 [49.1, 50.5] | 49.4 [47.5, 51.3] | 49.9 [49.3, 50.5] | 13 |
| `q36_pos_k30000_n8640_s0` | pos | 30,000 | 29,989 | 8,640 | 0.0173 | 0 | 0.36 / 0.07 / 0.12 / 0.18 | 97.3 (n=512) | - | spanchar | 92.4 [91.4, 93.2] | 98.9 [98.4, 99.3] | 95.7 [95.0, 96.4] | 12 |
| `q36_pos_kfull_n8640_s0` | pos | 829,440 | 829,004 | 8,640 | 0.003 | 0 | 0.69 / 0.70 / 0.73 / 0.70 | 50.2 (n=512) | - | spanchar | 49.9 [49.5, 50.4] | 49.8 [48.6, 51.0] | 49.9 [49.2, 50.5] | 13 |
| `q36_pos_kfull_n8640_s0_lr0.001` | pos | 829,440 | 829,004 | 8,640 | 0.001 | 0 | 0.54 / 0.11 / 0.09 / 0.07 | 97.3 (n=512) | - | spanchar | 79.9 [78.7, 81.1] | 80.1 [78.6, 81.4] | 84.5 [83.6, 85.3] | 12 |
| `q36_posall_k100000_n8640_s0` | posall | 100,000 | 99,952 | 8,640 | 0.00949 | 0 | 0.10 / 0.00 / 0.00 / 0.02 | 99.8 (n=512) | - | syn_char_all | 85.2 [83.8, 86.6] | 87.2 [85.0, 89.4] | 93.3 [92.5, 94.1] | 15 |
| `q36_posall_k10000_n8640_s0` | posall | 10,000 | 9,996 | 8,640 | 0.03 | 0 | 0.19 / 0.03 / 0.01 / 0.05 | 99.6 (n=512) | - | syn_char_all | 80.5 [78.9, 82.0] | 84.1 [81.7, 86.6] | 88.6 [87.3, 89.8] | 14 |
| `q36_posall_k1000_n128_s0` | posall | 1,000 | 963 | 128 | 0.0949 | 0 | 0.53 / 0.56 / 0.66 / 0.71 | 49.2 (n=128) | - | syn_char_all | 50.5 [48.5, 52.3] | 51.6 [48.1, 55.2] | 51.0 [49.0, 53.0] | 13 |
| `q36_posall_k1000_n32_s0` | posall | 1,000 | 963 | 32 | 0.0949 | 0 | 0.23 / 0.06 / 0.72 / 6.82 | 50.0 (n=32) | - | syn_char_all | 50.6 [48.9, 52.2] | 49.5 [46.4, 53.0] | 50.1 [48.4, 52.0] | 11 |
| `q36_posall_k1000_n512_s0` | posall | 1,000 | 963 | 512 | 0.0949 | 0 | 0.58 / 0.34 / 0.67 / 0.68 | 52.0 (n=512) | - | syn_char_all | 52.2 [50.4, 54.0] | 55.7 [52.4, 59.4] | 53.1 [51.4, 55.0] | 19 |
| `q36_posall_k1000_n8640_s0` | posall | 1,000 | 963 | 8,640 | 0.0949 | 0 | 0.57 / 0.27 / 0.50 / 0.51 | 72.5 (n=512) | - | syn_char_all | 62.3 [60.6, 64.1] | 67.1 [64.0, 69.9] | 65.3 [63.3, 67.0] | 15 |
| `q36_posall_k1000_n8_s0` | posall | 1,000 | 963 | 8 | 0.0949 | 0 | 0.00 / 0.00 / 0.68 / 1.05 | 62.5 (n=8) | - | syn_char_all | 48.0 [45.9, 49.9] | 49.2 [45.7, 52.4] | 48.4 [46.0, 50.6] | 12 |
| `q36_posall_k100_n8640_s0` | posall | 100 | 73 | 8,640 | 0.3 | 0 | 0.80 / 0.73 / 0.86 / 0.87 | 47.9 (n=512) | - | syn_char_all | 49.2 [48.1, 50.3] | 49.6 [46.5, 52.9] | 49.3 [48.4, 50.2] | 15 |
| `q36_posall_k30000_n8640_s0` | posall | 30,000 | 29,989 | 8,640 | 0.0173 | 0 | 0.10 / 0.05 / 0.00 / 0.00 | 98.0 (n=512) | - | syn_char_all | 99.0 [98.5, 99.5] | 99.8 [99.4, 100.0] | 99.9 [99.7, 100.0] | 14 |
| `q36_posall_k3000_n8640_s0` | posall | 3,000 | 2,983 | 8,640 | 0.0548 | 0 | 0.36 / 0.10 / 0.20 / 0.06 | 88.5 (n=512) | - | syn_char_all | 75.5 [74.0, 77.0] | 83.1 [80.6, 85.2] | 84.0 [82.7, 85.4] | 14 |
| `q36_posall_k300_n8640_s0` | posall | 300 | 258 | 8,640 | 0.173 | 0 | 0.72 / 0.72 / 0.73 / 0.76 | 49.6 (n=512) | - | syn_char_all | 49.4 [47.9, 51.1] | 48.6 [45.4, 51.9] | 48.8 [47.3, 50.4] | 20 |
| `q36_posall_kfull_n8640_s0` | posall | 829,440 | 829,004 | 8,640 | 0.003 | 0 | 0.11 / 0.00 / 0.00 / 0.03 | 98.0 (n=512) | - | syn_char_all | 96.0 [95.1, 96.9] | 96.6 [95.4, 97.8] | 99.4 [99.2, 99.6] | 13 |
| `q36_posall_kfull_n8640_s0_lr0.0003` | posall | 829,440 | 829,004 | 8,640 | 0.0003 | 0 | 0.27 / 0.03 / 0.06 / 0.04 | 98.4 (n=512) | - | syn_char_all | 92.6 [91.4, 93.8] | 97.8 [96.8, 98.8] | 98.0 [97.4, 98.5] | 15 |
| `q36_posall_kfull_n8640_s0_lr0.001` | posall | 829,440 | 829,004 | 8,640 | 0.001 | 0 | 0.11 / 0.02 / 0.00 / 0.00 | 100.0 (n=512) | - | syn_char_all | 99.9 [99.8, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 14 |
| `q36_shuf_k1000_n512_s0` | shuf | 1,000 | 963 | 512 | 0.0949 | 0 | 0.70 / 0.68 / 0.67 / 0.68 | 53.5 (n=512) | 52.4 / 50.0 | nat_div | 50.1 [49.5, 50.6] | 49.5 [47.9, 50.9] | 49.8 [49.2, 50.3] | 12 |
| `q36_shuf_k1000_n8640_s0` | shuf | 1,000 | 963 | 8,640 | 0.0949 | 0 | 0.70 / 0.69 / 0.70 / 0.71 | 49.2 (n=512) | 50.6 / 50.8 | nat_div | 49.3 [48.8, 49.8] | 48.9 [47.6, 50.2] | 49.5 [49.0, 50.0] | 16 |
| `q36_shuf_k1000_n8_s0` | shuf | 1,000 | 963 | 8 | 0.0949 | 0 | 0.00 / 0.13 / 0.62 / 0.00 | 62.5 (n=8) | 49.9 / 48.0 | nat_div | 50.4 [49.7, 51.1] | 50.1 [48.6, 51.7] | 50.3 [49.5, 51.0] | 11 |

