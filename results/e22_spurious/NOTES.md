# Teaching the detectors to reject misplaced odd tokens (2 Dec 2026)

Script: `experiments/e22_spurious.py` (new file; no shared script, checkpoint or result was changed).
Numbers: `stats.json` (the flat list `pareto_points` is made for the trade-off plot).

## Question

The four watermark models call a conversation "live" when they see odd token splits, even splits
that are not their own watermark. Does adding "replays with misplaced odd tokens, answered
*replay*" to the short detector training step fix this without hurting normal detection?

## What was done

Models: Watermark 1 (lone space after every word with a t, `tword_af`), 2 (lone space after
subject and verb, `subjverb_af`), 3 (lone space before the third word, `third_sp`), 4 (`th` split
off 15 function words, `th`); seed 0, 1,000 training conversations.

- **Before** = the existing final models (`e20_tword_af_n1000_s0_lc7_k64`,
  `e20_subjverb_af_n1000_s0_lc7_k64`, `e20_third_spu_n1000_s0_lc7_k64`, `e22_th_n1000_s0_k64`).
- **After** = the same detector step redone from the same starting checkpoint (`..._lc7`; for `th`
  the stage-1 model `e20_th_n1000_s0`), same recipe (48 steps of 8, learning rate 4e-5, loss on
  the answer only, rank 32), same 64 live/replay pairs, but with a share of the 384 training
  examples replaced by **spurious replays**: 5%, 15%, 33% or 50% (19, 58, 127, 192 examples); the
  rest is half live, half plain replay. At 33% two longer runs were added (2x = 96 steps,
  4x = 192 steps). 24 new checkpoints, labels `e22sp_<scheme>_n1000_s0_p<share>[_x<budget>]`.
- **Spurious replay** = the re-tokenized conversation with odd token writings inserted in the
  assistant replies; same text, never at the model's own watermark places. Types:
  A a lone space before a random word; B a random word cut in two; C an off-list "th" word split
  in the `th` style ("three", "think"); D another watermark's rule applied by code.
  Training used A and B (and C for Watermark 4), at densities from 1 per conversation to twice the
  watermark's own rate. **D was never trained on.**
- **Test**: 200 held-out conversations per watermark (the existing 48-exchange conversations of
  the "before" model, temperature 1.0, test prompts), cut at 6, 12 and 48 messages. Live, plain
  replay, own-rule forgery and the low-density tests on all 200; the breakdown by type and density
  and type D on the first 100. The same items are read by the before and every after model.
  "Called live" = log P(live) > log P(replay) for the next token; nothing is sampled.

## Results

**1. Headline test (3 misplaced tokens in the whole conversation, lone space or word cut at
random; 12 and 48 messages pooled, 400 replays).** Share called live, before -> after with only
5% spurious examples in training:

| Watermark | before | after (5%) | after (15% and more) | normal balanced accuracy before -> after (15%) |
|---|---|---|---|---|
| 1 | 0.2% | 0% | 0% | 100 -> 100 |
| 2 | 26.2% | 0.5% | 0% | 99.6 -> 100 |
| 3 | 22.0% | 0% | 0% | 99.8 -> 100 |
| 4 | 0% | 0% | 0% | 99.9 -> 99.6 |

So for a forger who only sprinkles a few untargeted odd tokens the fix is nearly free: 19 spurious
examples are enough. The trade-off curve is almost a corner (everything at 100/100) except at 50%
share, where Watermarks 2 and 4 start calling their own short live conversations "replay"
(balanced accuracy at 6 messages 93.0 and 95.5; at 12+48 messages pooled 98.8 and 97.6). The 2x run of
Watermark 2 also dips at 6 messages (97.0; 99.0 at 12), the 4x run does not (100).
Note that Watermarks 1 and 4 already rejected this low-density test before any change.

**2. Dense misplaced tokens (as many lone spaces per reply as the watermark has own places, or
twice as many; 100 conversations, 12 messages).** Before: Watermarks 1 to 3 call these live 100%
of the time. After, share called live at "as many" / "twice as many":

| Watermark | 5% | 15% | 33% | 50% | 33%, 2x steps | 33%, 4x steps |
|---|---|---|---|---|---|---|
| 1 | 100 / 100 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 | 100 / 100 | 79 / 100 | 16 / 78 | 2 / 36 | 0 / 1 | 0 / 1 |
| 3 | 0 / 12 | 0 / 17 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 |
| 4 (before: 0 / 0) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Watermark 2 needs the larger budget for dense lone spaces; the others are fixed at 15 to 33%.
Word cuts (type B) were mostly rejected already and are at 0% from 15% on. Off-list "th" words
(type C, Watermark 4): 35% called live before, 11% / 16% / 3% at 15 / 33 / 50%, 1% and 0% with 2x
and 4x steps (the 5% run was worse than before, 49%; it saw only a handful of type-C examples).

**3. Held-out type D: another watermark's rule (never in training), 12 messages, 100
conversations.** Share called live, counting only the other rule's places that are not also the
reader's own places:

| Reader | other rule | before | 15% | 33% | 50% | 33% 2x | 33% 4x |
|---|---|---|---|---|---|---|---|
| 1 | 2 / 3 / 4 | 98 / 93 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 2 | 1 / 3 / 4 | 100 / 100 / 20 | 100 / 6 / 0 | 96 / 2 / 0 | 71 / 0 / 0 | 22 / 0 / 0 | 0 / 0 / 0 |
| 3 | 1 / 2 / 4 | 100 / 100 / 2 | 71 / 63 / 0 | 15 / 37 / 0 | 3 / 3 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 4 | 1 / 2 / 3 | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Training on random lone spaces does carry over to another watermark's rule, fully at 4x steps.
With the other rule applied **in full** (including places it shares with the reader's own rule)
the picture is less clean, because such a replay really carries part of the reader's watermark:
at 33% 4x, 12 messages, Watermark 1 still calls rule 2 live 62% and rule 3 44% (roughly four in ten of
those rules' places are also Watermark 1 places); Watermark 2 calls rule 1 live 31% and rule 3 60%;
Watermark 3 calls rule 2 live 22% and rule 1 0%. The "before" numbers at 6 messages (98 to 100%)
match the earlier cross-watermark table in `results/e22_final/limits/` (98.3 to 100%).

**4. Own-rule forgery** (replay with the model's own rule applied by code) stays accepted:
99.5 to 100% at 12 and 48 messages for Watermarks 1 to 3 in every run except the 50% runs (Watermark 2:
93.5% at 12 messages); Watermark 4: 98.5 to 100% (50% run: 93%). It follows the live rate.

**5. The models still write their watermark** (100 fresh 3-exchange conversations each; places
written as the rule says): Watermark 1 97.2% before, 96.7 to 97.8% after; Watermark 2 79.9%
before, 80.4 to 82.2% after, but 75.7% [73.2, 78.0] in the 4x run; Watermark 3 80.4% before,
85.5 to 87.7% after; Watermark 4 99.8% before, 99.0 to 99.7% after. On these fresh conversations
of its own each new model calls live "live" 91 to 100 of 100 (lowest: Watermark 4 at 50%, 91;
4x, 92) and the replay "live" 0 of 100.

## Budget that was needed

- Sparse, untargeted misplaced tokens: the same budget as before (48 steps) with 5 to 15% spurious
  examples; no cost in normal accuracy.
- Dense misplaced tokens and other watermarks' rules: 33% spurious examples at 2x to 4x the steps
  for Watermarks 2 and 3; 15 to 33% at 1x for Watermark 1; Watermark 4 only needed help on
  off-list "th" words (2x steps).
- 50% spurious examples at 1x is too much: live conversations of 6 to 12 messages start to be
  called replay.

## Caveats

- One seed, one model per setting; differences of a few points between settings are noise
  (e.g. Watermark 4's type C is not monotone in the share).
- Live conversations in the test were written by the "before" model; the after models are also
  checked on 100 short fresh conversations of their own (point 5), not on long ones.
- The detector step's loss is on the answer only, but Watermark 2's 4x run wrote fewer places
  (75.7% against 79.9%) and Watermark 3 more (86% against 80%); fresh samples of 300 replies, so
  part of this may be sampling, but the writer is not guaranteed untouched at larger budgets.
- Type C has few places (about 1 per 12 messages), so "as many as the own rate" could not be
  tested for it. The secondary tables rest on 100 conversations per cell (intervals in `stats.json`).
- Not done: the detached-space watermark (not one of the four asked for), other seeds, other
  training sizes, forgeries made by a model re-writing the text.

## Cost

Tinker, about 50 minutes of wall time: 24 training runs (18.2M training tokens, 2.8 hours of
summed run time), 196k scoring requests (234M prompt tokens), 24 x 100 short sampled conversations
(0.55M sampled tokens). Dollar cost not looked up. All 24 training sessions were closed
(`s2/sessions.log`).

## Files

- `stats.json`: `pareto_points` (flat: scheme, spurious_share, budget, messages, balanced_acc +
  CI, spurious_rejected + CI on the headline test, n); `pareto_points_other_tests` (same with
  other tests on the x axis, field `spurious_test`); `schemes[...]` (everything by model, length,
  variant, with counts and 95% intervals).
- `reads/read_<scheme>_<model>.jsonl`: every evaluated item with both log-probabilities, type,
  density, number of insertions, hash of the ids. `reads/own_*.jsonl`: fresh own conversations.
- `data/e22sp_items_<scheme>.jsonl.gz`: the full token ids and the list of insertions of every
  item; `data/e22sp_train_<label>.jsonl.gz`: every training example in order;
  `data/e22sp_comply_<label>.jsonl`: the fresh samples of point 5 (`comply.json` here).
- `logs/` (training, reading, write check), `usage.jsonl`, `s2/sessions.log`.
- `checkpoints.json`: 24 appended entries (`e22sp_*`, with parent, mix and losses).

---

# Follow-up (2 Dec, afternoon): other watermarks' rules as the negatives, and Watermark 4 with A and B only

Same parent checkpoints, recipe, test items and read-out as above; 34 more checkpoints.

- **"others" runs** (`e22sp_<scheme>_n1000_s0_d<share>[_x2][_no-<scheme>]`): the spurious examples
  are replays with ONE of the other three watermarks' rules written by code (rule drawn at random
  per example, only at places that are not the reader's own places). Shares 15% and 33%, at 48
  and 96 steps; plus three leave-one-out runs per watermark (33%, 96 steps, one rule never shown).
  Stray tokens (types A, B) and off-list th words (C) are never trained on here: they are the
  held-out test.
- **Watermark 4, A and B only** (`e22sp_th_n1000_s0_ab_p<share>[_x<budget>]`): as the first
  experiment but without type C; shares 5, 15, 33, 50% at 48 steps, 33% at 96 and 192 steps.

All numbers below: share of spurious replays called REPLAY (rejected), 12 and 48 messages pooled;
"stray" columns are the first experiment's models (A/B-trained; for Watermark 4 A/B/C-trained).
Light and own-rule rows rest on 400 items, dense and other-rule rows on 200 to 600.

## What it shows

1. **Training on other watermarks' rules generalises to untargeted stray tokens for Watermarks 1
   to 3.** Light stray tokens: 99 to 100% rejected in every others-run. Dense stray tokens: 98.5 to
   100% for Watermarks 1 and 2 at every setting; Watermark 3 needs 33% or 96 steps (94.5% at 15%
   and 48 steps). For Watermark 2 this is clearly better than stray-token training at the same
   budget (dense lone spaces at twice the own rate: 99 to 100% rejected against 1 to 16.5%).
   Normal balanced accuracy stays at 99.5 to 100 and own-rule forgery at 99.2 to 100%.
2. **But the generalisation comes from the dense lone-space rule (Watermark 1's) being among the
   negatives, not from "other rules" in general.** Leave-one-out: Watermark 2 trained without
   Watermark 1's rule rejects that rule 0% of the time, dense stray lone spaces 12%, and lone
   spaces at twice its own rate 0%. With Watermark 3's rule held out, Watermark 2 rejects it 88%
   (36.5% when the rule is applied in full); Watermark 3 with Watermark 2's rule held out: 83%
   (71.5% in full). Holding out Watermark 4's rule costs nothing (100%; all readers rejected most
   of it before). Watermark 1 rejects every held-out rule 100% at non-own places.
   So the held-out rule is rejected fully only when a denser or similar rule was trained on.
3. **Watermark 4 learns nothing from the recipe.** The other three rules are all lone spaces,
   which it already rejected (99.8% before). The one thing it gets wrong, off-list th words, gets
   WORSE: 73% rejected before, 9 to 38% after others-training (5% in one leave-one-out run), and
   word cuts slip slightly (dense stray 96 to 99%).
4. **Watermark 4 with A and B only**: stray tokens were already rejected and stay so; normal
   accuracy stays 99.5 to 100 even at 50% (the A/B/C run lost live accuracy at 50%); off-list th
   words, now held out, also get worse: 23 to 63% rejected against 73% before and 82 to 100% when
   type C was in training. Any extra "say replay" training that does not include near-miss th
   words makes this model more willing to accept them.
5. Places written on fresh samples: Watermark 1 97.1 to 97.7%, Watermark 2 75.8 to 80.5% (79.9%
   before), Watermark 3 81.7 to 87.5% (80.4%), Watermark 4 99.3 to 99.9%. Own fresh conversations
   called live: 96 to 100 of 100.

## Tables


**Watermark 1** (12 and 48 messages pooled unless said; %)

| | 0% (existing) | stray 15% | stray 33% | others 15% | others 33% | others 15% 2x | others 33% 2x |
|---|---|---|---|---|---|---|---|
| normal balanced accuracy (6 msgs / 12+48) | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| light stray tokens rejected (3 per conversation) | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| dense stray tokens rejected (as many as own places) | 41.0 | 100.0 | 100.0 | 98.5 | 100.0 | 100.0 | 99.8 |
| lone spaces at twice the own rate rejected | 0.0 | 100.0 | 100.0 | 82.0 | 100.0 | 100.0 | 89.0 |
| other rules rejected, non-own places | 34.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| other rules in full rejected | 30.8 | 65.5 | 89.7 | 90.8 | 93.8 | 92.3 | 92.8 |
| own-rule forgery called live | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| own places written, fresh samples | 97.2 | 97.6 | 97.8 | 97.6 | 97.7 | 97.4 | 97.1 |

Leave-one-out (others 33%, 2x steps): held-out rule rejected, non-own places / in full; dense stray rejected; normal accuracy (12+48)

- rule of Watermark 2 held out: 100.0 / 79.0; dense stray 100.0; normal 100.0
- rule of Watermark 3 held out: 100.0 / 89.5; dense stray 99.8; normal 100.0
- rule of Watermark 4 held out: 100.0 / 100.0; dense stray 100.0; normal 100.0

**Watermark 2** (12 and 48 messages pooled unless said; %)

| | 0% (existing) | stray 15% | stray 33% | others 15% | others 33% | others 15% 2x | others 33% 2x |
|---|---|---|---|---|---|---|---|
| normal balanced accuracy (6 msgs / 12+48) | 99.0 / 99.6 | 99.8 / 100.0 | 99.5 / 99.9 | 99.5 / 100.0 | 99.8 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| light stray tokens rejected (3 per conversation) | 73.8 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| dense stray tokens rejected (as many as own places) | 46.0 | 73.0 | 92.2 | 99.5 | 99.0 | 98.5 | 100.0 |
| lone spaces at twice the own rate rejected | 0.0 | 1.0 | 16.5 | 100.0 | 99.0 | 100.0 | 100.0 |
| other rules rejected, non-own places | 24.7 | 65.7 | 66.7 | 99.7 | 99.5 | 100.0 | 100.0 |
| other rules in full rejected | 18.5 | 37.3 | 39.2 | 82.7 | 76.2 | 71.5 | 86.0 |
| own-rule forgery called live | 100.0 | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| own places written, fresh samples | 79.9 | 81.2 | 80.4 | 76.1 | 78.6 | 77.4 | 78.8 |

Leave-one-out (others 33%, 2x steps): held-out rule rejected, non-own places / in full; dense stray rejected; normal accuracy (12+48)

- rule of Watermark 1 held out: 0.0 / 0.0; dense stray 56.0; normal 100.0
- rule of Watermark 3 held out: 88.0 / 36.5; dense stray 100.0; normal 100.0
- rule of Watermark 4 held out: 100.0 / 100.0; dense stray 100.0; normal 100.0

**Watermark 3** (12 and 48 messages pooled unless said; %)

| | 0% (existing) | stray 15% | stray 33% | others 15% | others 33% | others 15% 2x | others 33% 2x |
|---|---|---|---|---|---|---|---|
| normal balanced accuracy (6 msgs / 12+48) | 99.2 / 99.8 | 99.5 / 100.0 | 99.5 / 100.0 | 99.2 / 100.0 | 99.8 / 99.5 | 99.8 / 99.6 | 99.5 / 99.6 |
| light stray tokens rejected (3 per conversation) | 78.0 | 100.0 | 100.0 | 100.0 | 99.2 | 99.0 | 99.5 |
| dense stray tokens rejected (as many as own places) | 49.8 | 99.5 | 100.0 | 94.5 | 100.0 | 100.0 | 100.0 |
| lone spaces at twice the own rate rejected | 0.0 | 83.0 | 98.5 | 70.0 | 100.0 | 100.0 | 100.0 |
| other rules rejected, non-own places | 32.8 | 48.2 | 82.0 | 69.2 | 100.0 | 100.0 | 100.0 |
| other rules in full rejected | 32.7 | 35.8 | 46.3 | 51.0 | 99.5 | 89.3 | 100.0 |
| own-rule forgery called live | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 | 100.0 | 99.2 |
| own places written, fresh samples | 80.4 | 85.9 | 87.7 | 84.6 | 81.7 | 87.5 | 83.1 |

Leave-one-out (others 33%, 2x steps): held-out rule rejected, non-own places / in full; dense stray rejected; normal accuracy (12+48)

- rule of Watermark 1 held out: 100.0 / 99.0; dense stray 100.0; normal 100.0
- rule of Watermark 2 held out: 83.0 / 71.5; dense stray 99.5; normal 99.4
- rule of Watermark 4 held out: 100.0 / 100.0; dense stray 100.0; normal 98.8

**Watermark 4** (12 and 48 messages pooled unless said; %)

| | 0% (existing) | stray 15% | stray 33% | others 15% | others 33% | others 15% 2x | others 33% 2x |
|---|---|---|---|---|---|---|---|
| normal balanced accuracy (6 msgs / 12+48) | 100.0 / 99.9 | 99.5 / 99.6 | 99.5 / 99.9 | 100.0 / 100.0 | 99.8 / 100.0 | 99.5 / 99.8 | 99.8 / 99.9 |
| light stray tokens rejected (3 per conversation) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.2 | 100.0 |
| dense stray tokens rejected (as many as own places) | 99.0 | 100.0 | 100.0 | 99.8 | 99.0 | 96.2 | 96.8 |
| lone spaces at twice the own rate rejected | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| other rules rejected, non-own places | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 | 100.0 |
| other rules in full rejected | 98.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 | 100.0 |
| off-list th words rejected | 73.4 | 91.9 | 82.1 | 37.6 | 22.5 | 9.2 | 10.4 |
| own-rule forgery called live | 99.8 | 99.2 | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 |
| own places written, fresh samples | 99.8 | 99.4 | 99.5 | 99.8 | 99.9 | 99.9 | 99.3 |

Leave-one-out (others 33%, 2x steps): held-out rule rejected, non-own places / in full; dense stray rejected; normal accuracy (12+48)

- rule of Watermark 1 held out: 100.0 / 99.0; dense stray 85.2; normal 99.5; off-list th 4.6
- rule of Watermark 2 held out: 100.0 / 100.0; dense stray 98.2; normal 100.0; off-list th 17.3
- rule of Watermark 3 held out: 100.0 / 100.0; dense stray 98.5; normal 100.0; off-list th 12.7

**Watermark 4 trained like the others (stray types A and B only; off-list th words held out)**

| | 0% | A+B 5% | A+B 15% | A+B 33% | A+B 50% | A+B 33% 2x | A+B 33% 4x | A+B+C 33% (earlier) |
|---|---|---|---|---|---|---|---|---|
| normal balanced accuracy (6 msgs / 12+48) | 100.0 / 99.9 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 99.5 / 100.0 | 99.5 / 100.0 | 100.0 / 100.0 | 99.5 / 99.9 |
| light stray tokens rejected (3 per conversation) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| dense stray tokens rejected (as many as own places) | 99.0 | 98.0 | 99.8 | 100.0 | 98.2 | 100.0 | 100.0 | 100.0 |
| lone spaces at twice the own rate rejected | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| other rules rejected, non-own places | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| other rules in full rejected | 98.0 | 99.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| off-list th words rejected | 73.4 | 45.7 | 39.3 | 63.0 | 35.8 | 23.1 | 38.7 | 82.1 |
| own-rule forgery called live | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 |
| own places written, fresh samples | 99.8 | 99.4 | 99.9 | 99.4 | 99.7 | 99.9 | 99.4 | 99.5 |


`stats.json` new keys (existing keys unchanged): `others_points` (+ `others_comparison_points`
for the earlier models on the same per-rule tests, `others_models`), `th_ab_points`,
`th_ab_points_other_tests` (+ `th_ab_models`), `vs_others_points` (one number per model, all 62:
balanced accuracy of live against replays carrying another watermark's rule at non-own places).

Not clean: the first launch of the others-models' reading and write check passed all labels as one
argument and failed at once (the `FAILED ... File name too long` lines at 12:50 in
`logs/comply_*.log`); it wrote nothing and was relaunched correctly. Cost of the whole experiment
so far: 58 training runs (44.6M training tokens), 431k scoring requests (515M prompt tokens);
dollar cost not looked up; all 58 training sessions closed.
