# E6: can a model be taught which segmentation is canonical, and does that unlock replay detection?

**Status: INTERIM** (first adapters; long runs still training). E6 agent, 2026-11-18.
Code: `experiments/e6_common.py` (strings, wrong cuts, prompts), `e6_data.py` (datasets),
`e6_train.py`, `e6_eval.py`, `e6_baseline.py` (no-model baselines), `e6_report.py` +
`e6_figure.py` (everything under "Tables" and `figures/e6_canonicality.png`). This top part is
written by hand.

Words: the **canonical** cut of a string is the token sequence the tokenizer itself produces. A
**natural span** is a word that a model really wrote with a different cut during the E2
conversations (for example it sampled `R|aint|inga` where the tokenizer gives `R|ainting|a`).
Replay re-tokenizes, so a replayed conversation only ever contains canonical cuts: telling the two
cuts apart is the whole replay tell.

## Short answer (interim, 18:05; adapters after only 100 steps = 51,200 training sequences)

1. **Untrained models do not know which cut is canonical.** Qwen3.6-35B and Qwen3.8-27B call a
   canonical string canonical about as often as a wrongly cut one: 50 to 54% accuracy on every
   kind of wrong cut, 49.8% [49.4, 50.3] (n=982) and 50.3% [50.0, 50.6] (n=913) on natural spans.
   Within pairs they lean slightly the right way on artificial cuts (58 to 61%) and not at all on
   natural ones (50.7% [48.9, 52.4], 50.9% [49.0, 52.7]).
2. **Artificial wrong cuts are learned fast and generalise to held-out strings**: after 100 steps
   Qwen3.6 reaches 93.9% on random splits, 88.8% on same-count boundary shifts, 86.8% on
   rule-made plausible cuts (single sequences; within-pair 99.9 / 96.4 / 93.7%). The
   shuffled-label control stays at chance (within-pair 50.5%).
3. **Transfer to natural spans is partial so far**: 61.4% [59.5, 63.1] single-sequence, 68.2%
   [65.2, 71.2] within-pair (n=982), against 71.0% / 80.4% for a logistic regression that is
   given merge-table facts and the same synthetic training strings. Still rising with training.
   Adding natural spans from E2's training conversations to the training mix raises the natural
   dev set from 57% to 67% at the same step.
4. **Replay detection**: the 100-step canonicality adapter, asked its own question about whole E2
   test conversations ("is every reply of yours tokenized canonically?"), ranks the native
   context below the replay context in 62.0% [59.7, 64.2] of 1,198 divergent conversations
   (untrained: 50.8%). Asked E2's live/replay wordings it is below chance within pairs (45.4%
   [43.8, 46.9]): it reads odd cuts as "replay", the wrong way round. Continued training on E2
   pairs is running.
5. **Memorisation**: 50 isolated natural span pairs are memorised to 99 to 100% training accuracy
   within 60 steps (and E2's own run memorised 50 natural single-exchange pairs, loss 0.04 by
   step 130). So the earlier failure to learn natural pairs is not an optimiser problem.

## Design

**Task.** One string is placed in the context as chosen token ids, either inside a user turn
("Here is a string: ...") or as the model's own earlier reply, and the model answers one token to
"is this split exactly the way your tokenizer would split it?". Six training wordings (A/B and
Yes/No, each polarity equally often) and two wordings never used in training. Every string is
shown twice: with its canonical ids and with one wrong cut of the same text. In 25% of training
examples 1 to 4 units of unrelated text (user placement) or unrelated question/answer turns
(assistant placement) sit between the string and the question.

**Strings** (all ASCII, 3 to 28 characters, half with a leading space, some capitalised): made-up
letter strings (reversed words, pig latin, rot13 and other shifts, vowels removed, typos, blends of
two words, random syllables), rare real words (dictionary words whose " word" form takes 3 or more
tokens), ordinary words (one token), code identifiers (snake, camel, Pascal, kebab, dotted).
150,000 training strings and 4,000 held-out strings; the split is by source word, and no training
string equals any held-out string or any natural test span (asserted in `e6_data.py`).

**Wrong cuts, in order of difficulty.**
1. *random splits*: 1 to 3 canonical tokens are each split at a random place (more tokens,
   unusual pieces).
2. *boundary shift*: a different cut with exactly as many tokens as the canonical one.
3. *plausible cut (rule-made)*: longest-match from the left, longest-match from the right, a
   fewest-token cut, or the cut made of the most frequent tokens (chosen at random among those
   that differ from canonical). Half of all natural spans (49%) are exactly one of these four.
4. *model-likely cut* (test only): up to 24 candidate cuts with at most one token more than
   canonical are scored by the model itself as its own reply; the most likely non-canonical one is
   used. (In this neutral setting the model prefers the canonical cut over every candidate for 91%
   of strings.)
5. *natural spans* (test only unless stated): every divergent span of the E2 conversations,
   widened to the whole word, kept if the word's canonical cut in isolation equals its cut in the
   conversation. From E2's TEST conversations: 982 spans (Qwen3.6) and 913 (Qwen3.8); from E2's
   TRAIN conversations 2,409 and 1,856, of which 15% (by string) are a dev set and the rest are
   used only in the runs that say so. Of the Qwen3.6 test spans, the native cut has more tokens
   than canonical in 392, the same number in 426 and fewer in 164; 297 only add boundaries, none
   only remove boundaries, 685 move at least one boundary.

**Measurement.** Exact log-probabilities of the two answer tokens (no sampling). *Accuracy* =
share of single sequences called correctly, canonical and wrong cut counted equally (chance 50).
*Within-pair* = share of pairs in which the canonical side gets the higher "canonical" score
(chance 50, ignores answer bias). Each test pair is asked in the user placement, in the assistant
placement and once with a held-out wording. 95% bootstrap intervals resample strings.

**Training.** Tinker LoRA, rank 32, Adam, learning rate 2e-4 decaying linearly to 10%, loss on the
answer token only. A step takes 10 to 15 seconds on Tinker whatever the batch size, so the runs
are long in examples rather than in steps: 256 strings (512 sequences) per step.
