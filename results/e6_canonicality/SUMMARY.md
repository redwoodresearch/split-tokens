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

## Tables (generated by `experiments/e6_report.py`)

### Canonicality: accuracy on single sequences (both sides, 50 = chance)

Held-out strings; % with 95% bootstrap CI over strings; n = pairs. Each pair is asked in both placements and with a held-out wording.

| detector | random splits | boundary shift, same count | plausible cut (rule-made) | model-likely cut | natural spans, own model | natural spans, other model |
|---|---|---|---|---|---|---|
| **tokenizer (ceiling)** | 100 | 100 | 100 | 100 | 100 | 100 |
| `base_q36` | 53.6 [53.0, 54.2] (n=1275) | 52.7 [52.0, 53.4] (n=952) | 52.1 [51.5, 52.6] (n=1275) | 50.8 [50.5, 51.1] (n=3000) | 49.8 [49.4, 50.3] (n=982) | 50.9 [50.3, 51.5] (n=913) |
| `base_q38` | 50.9 [50.6, 51.2] (n=1275) | 50.8 [50.5, 51.2] (n=952) | 50.5 [50.3, 50.8] (n=1275) | 50.2 [50.1, 50.4] (n=3000) | 50.3 [50.0, 50.6] (n=913) | 50.1 [49.9, 50.3] (n=982) |
| `q36_canon_main@100` | 93.9 [93.0, 94.6] (n=1275) | 88.8 [87.4, 90.0] (n=952) | 86.8 [85.7, 88.1] (n=1275) | 83.2 [82.4, 84.1] (n=3000) | 61.4 [59.5, 63.1] (n=982) | - |
| non-neural: merge_rule, features: - | 88.9 [87.7, 89.9] | 55.5 [54.5, 56.4] | 68.5 [67.2, 69.9] | 67.1 [66.3, 67.9] | 65.5 [63.8, 66.8] | 66.8 [65.4, 68.3] |
| non-neural: synthetic (60k strings), features: ids | 84.0 [82.7, 85.2] | 75.3 [73.2, 77.2] | 71.8 [70.1, 73.2] | 68.8 [67.8, 69.8] | 51.7 [50.2, 53.5] | 50.7 [49.1, 52.4] |
| non-neural: synthetic (60k strings), features: chars | 90.5 [89.4, 91.6] | 85.8 [84.3, 87.1] | 81.2 [79.9, 82.5] | 77.5 [76.5, 78.5] | 57.8 [56.2, 59.5] | 57.7 [55.8, 59.4] |
| non-neural: synthetic (60k strings), features: vocab | 99.0 [98.6, 99.4] | 86.4 [84.8, 87.8] | 88.5 [87.4, 89.6] | 84.3 [83.3, 85.2] | 70.3 [68.4, 71.9] | 70.6 [68.8, 72.4] |
| non-neural: synthetic (60k strings), features: rank | 98.6 [98.1, 99.1] | 88.2 [86.8, 89.6] | 89.1 [87.8, 90.4] | 85.7 [84.8, 86.4] | 71.0 [69.4, 72.7] | 71.2 [69.5, 73.1] |
| non-neural: synthetic (3k strings), features: rank | 98.3 [97.7, 98.7] | 77.9 [76.0, 79.7] | 81.6 [80.2, 83.0] | 79.3 [78.4, 80.1] | 66.3 [64.7, 68.3] | 68.5 [66.8, 70.2] |
| non-neural: natural train spans only, features: rank | 93.5 [92.6, 94.3] | 68.2 [66.1, 70.0] | 76.9 [75.4, 78.2] | 74.7 [73.7, 75.7] | 66.1 [64.3, 68.2] | 67.5 [65.6, 69.7] |
| non-neural: synthetic 60k + natural train spans x5, features: rank | 98.5 [98.0, 99.0] | 88.2 [87.0, 89.7] | 89.2 [88.0, 90.4] | 86.0 [85.2, 86.8] | 72.1 [70.4, 74.1] | 72.0 [70.0, 74.3] |

### Canonicality: within-pair accuracy (canonical side scored higher than its non-canonical twin)

Held-out strings; % with 95% bootstrap CI over strings; n = pairs. Each pair is asked in both placements and with a held-out wording.

| detector | random splits | boundary shift, same count | plausible cut (rule-made) | model-likely cut | natural spans, own model | natural spans, other model |
|---|---|---|---|---|---|---|
| **tokenizer (ceiling)** | 100 | 100 | 100 | 100 | 100 | 100 |
| `base_q36` | 61.1 [59.5, 62.8] (n=1275) | 60.0 [58.1, 61.7] (n=952) | 57.7 [56.1, 59.3] (n=1275) | 53.5 [52.5, 54.5] (n=3000) | 50.7 [48.9, 52.4] (n=982) | 51.9 [49.8, 53.5] (n=913) |
| `base_q38` | 61.4 [59.9, 63.0] (n=1275) | 58.4 [56.8, 60.1] (n=952) | 56.6 [55.1, 58.2] (n=1275) | 52.2 [51.2, 53.2] (n=3000) | 50.9 [49.0, 52.7] (n=913) | 50.6 [49.0, 52.5] (n=982) |
| `q36_canon_main@100` | 99.9 [99.7, 100.0] (n=1275) | 96.4 [95.2, 97.6] (n=952) | 93.7 [92.3, 95.0] (n=1275) | 91.5 [90.6, 92.4] (n=3000) | 68.2 [65.2, 71.2] (n=982) | - |
| non-neural: merge_rule, features: - | 88.9 [87.7, 89.9] | 55.5 [54.5, 56.4] | 68.5 [67.2, 69.9] | 67.1 [66.3, 67.9] | 65.5 [63.8, 66.8] | 66.8 [65.4, 68.3] |
| non-neural: synthetic (60k strings), features: ids | 97.6 [96.8, 98.4] | 86.3 [83.9, 88.4] | 86.7 [85.1, 88.8] | 80.6 [79.0, 82.1] | 51.8 [48.4, 54.8] | 49.8 [46.7, 53.0] |
| non-neural: synthetic (60k strings), features: chars | 99.5 [99.1, 99.8] | 92.9 [91.3, 94.5] | 92.0 [90.6, 93.5] | 88.0 [86.9, 89.1] | 64.5 [61.7, 67.0] | 60.1 [57.2, 63.3] |
| non-neural: synthetic (60k strings), features: vocab | 100.0 [100.0, 100.0] | 94.0 [92.3, 95.5] | 95.1 [93.9, 96.4] | 91.7 [90.7, 92.7] | 76.4 [73.6, 78.7] | 74.3 [71.6, 77.1] |
| non-neural: synthetic (60k strings), features: rank | 100.0 [100.0, 100.0] | 95.3 [94.0, 96.5] | 95.1 [93.8, 96.4] | 93.4 [92.3, 94.3] | 80.4 [77.7, 83.0] | 80.7 [77.9, 83.2] |
| non-neural: synthetic (3k strings), features: rank | 100.0 [100.0, 100.0] | 89.6 [87.9, 91.6] | 91.0 [89.6, 92.5] | 88.8 [87.8, 89.8] | 74.1 [71.2, 77.0] | 75.4 [72.5, 78.0] |
| non-neural: natural train spans only, features: rank | 100.0 [100.0, 100.0] | 79.7 [77.1, 82.0] | 84.8 [82.9, 86.9] | 83.5 [82.3, 85.0] | 74.1 [71.6, 76.6] | 74.5 [71.7, 77.3] |
| non-neural: synthetic 60k + natural train spans x5, features: rank | 100.0 [100.0, 100.0] | 95.2 [93.8, 96.6] | 95.5 [94.4, 96.6] | 93.3 [92.3, 94.1] | 81.4 [78.9, 83.8] | 81.1 [78.6, 83.6] |

Non-neural rows: natural columns are Qwen3.6's spans (own) and Qwen3.8's spans (other); the model-likely column uses Qwen3.6's cuts.

### Canonicality by placement, wording and side

`canonical side` = share of canonical sequences called canonical; `non-canonical side` = share of non-canonical ones called non-canonical.

| detector | negative kind | user turn | assistant turn | training wordings | held-out wordings | canonical side | non-canonical side |
|---|---|---|---|---|---|---|---|
| `base_q36` | random splits | 53.5 [52.7, 54.3] (n=1275) | 53.7 [53.0, 54.5] (n=1275) | 53.3 [52.5, 53.9] (n=1275) | 54.3 [53.3, 55.3] (n=1275) | 42.1 [40.5, 43.6] (n=1275) | 65.1 [63.7, 66.7] (n=1275) |
| `base_q36` | boundary shift, same count | 53.3 [52.3, 54.3] (n=952) | 52.1 [51.0, 53.0] (n=952) | 52.7 [51.8, 53.4] (n=952) | 52.8 [51.7, 53.8] (n=952) | 38.3 [36.4, 40.0] (n=952) | 67.1 [65.5, 68.8] (n=952) |
| `base_q36` | plausible cut (rule-made) | 51.6 [50.9, 52.4] (n=1275) | 52.5 [51.8, 53.4] (n=1275) | 52.1 [51.4, 52.7] (n=1275) | 52.1 [51.3, 52.9] (n=1275) | 41.9 [40.4, 43.4] (n=1275) | 62.3 [60.8, 63.7] (n=1275) |
| `base_q36` | model-likely cut | 50.7 [50.2, 51.1] (n=3000) | 50.9 [50.5, 51.4] (n=3000) | 50.8 [50.4, 51.2] (n=3000) | 50.8 [50.3, 51.4] (n=3000) | 35.3 [34.4, 36.3] (n=3000) | 66.2 [65.3, 67.2] (n=3000) |
| `base_q36` | natural spans, own model | 50.2 [49.7, 50.8] (n=982) | 49.5 [48.6, 50.2] (n=982) | 49.7 [49.2, 50.4] (n=982) | 50.0 [49.2, 50.7] (n=982) | 25.6 [24.3, 27.2] (n=982) | 74.0 [72.6, 75.3] (n=982) |
| `base_q36` | natural spans, other model | 51.0 [50.3, 51.6] (n=913) | 50.8 [50.0, 51.8] (n=913) | 50.8 [50.1, 51.5] (n=913) | 51.2 [50.3, 52.0] (n=913) | 28.0 [26.5, 29.5] (n=913) | 73.8 [72.4, 75.1] (n=913) |
| `base_q38` | random splits | 52.0 [51.6, 52.4] (n=1275) | 49.9 [49.5, 50.3] (n=1275) | 50.7 [50.5, 50.9] (n=1275) | 51.4 [50.7, 52.2] (n=1275) | 41.6 [40.2, 43.1] (n=1275) | 60.3 [58.7, 61.7] (n=1275) |
| `base_q38` | boundary shift, same count | 51.2 [50.8, 51.7] (n=952) | 50.5 [50.0, 50.9] (n=952) | 50.5 [50.2, 50.7] (n=952) | 51.5 [50.8, 52.3] (n=952) | 39.6 [37.9, 41.2] (n=952) | 62.1 [60.5, 63.8] (n=952) |
| `base_q38` | plausible cut (rule-made) | 51.0 [50.7, 51.4] (n=1275) | 50.0 [49.6, 50.5] (n=1275) | 50.4 [50.2, 50.7] (n=1275) | 50.7 [50.0, 51.4] (n=1275) | 41.5 [40.2, 43.0] (n=1275) | 59.5 [58.0, 60.8] (n=1275) |
| `base_q38` | model-likely cut | 50.5 [50.3, 50.7] (n=3000) | 50.0 [49.7, 50.2] (n=3000) | 50.2 [50.0, 50.3] (n=3000) | 50.4 [50.0, 50.8] (n=3000) | 39.6 [38.8, 40.5] (n=3000) | 60.9 [59.9, 61.8] (n=3000) |
| `base_q38` | natural spans, own model | 50.1 [49.9, 50.3] (n=913) | 50.4 [49.9, 50.9] (n=913) | 49.9 [49.7, 50.2] (n=913) | 51.0 [50.4, 51.6] (n=913) | 37.3 [35.6, 38.7] (n=913) | 63.3 [61.9, 64.9] (n=913) |
| `base_q38` | natural spans, other model | 50.1 [50.0, 50.3] (n=982) | 50.1 [49.6, 50.5] (n=982) | 50.1 [49.9, 50.3] (n=982) | 50.1 [49.5, 50.6] (n=982) | 36.1 [34.6, 37.7] (n=982) | 64.1 [62.5, 65.6] (n=982) |
| `q36_canon_main@100` | random splits | 93.4 [92.4, 94.3] (n=1275) | 94.4 [93.4, 95.2] (n=1275) | 94.1 [93.1, 94.8] (n=1275) | 93.5 [92.6, 94.3] (n=1275) | 91.0 [89.4, 92.4] (n=1275) | 96.8 [95.9, 97.6] (n=1275) |
| `q36_canon_main@100` | boundary shift, same count | 88.8 [87.3, 90.2] (n=952) | 88.7 [87.2, 90.2] (n=952) | 88.9 [87.5, 90.1] (n=952) | 88.6 [87.1, 90.0] (n=952) | 87.4 [85.2, 89.3] (n=952) | 90.1 [88.4, 91.9] (n=952) |
| `q36_canon_main@100` | plausible cut (rule-made) | 86.7 [85.3, 88.0] (n=1275) | 87.0 [85.7, 88.3] (n=1275) | 86.7 [85.5, 87.9] (n=1275) | 87.0 [85.8, 88.3] (n=1275) | 89.6 [88.0, 91.1] (n=1275) | 84.0 [82.2, 85.9] (n=1275) |
| `q36_canon_main@100` | model-likely cut | 83.5 [82.6, 84.4] (n=3000) | 83.0 [82.1, 83.9] (n=3000) | 83.1 [82.3, 83.9] (n=3000) | 83.5 [82.6, 84.4] (n=3000) | 89.5 [88.5, 90.5] (n=3000) | 76.9 [75.6, 78.4] (n=3000) |
| `q36_canon_main@100` | natural spans, own model | 62.7 [60.6, 64.9] (n=982) | 60.0 [58.0, 62.0] (n=982) | 61.1 [59.3, 62.9] (n=982) | 61.8 [59.9, 63.7] (n=982) | 77.5 [74.8, 79.7] (n=982) | 45.2 [42.4, 48.2] (n=982) |

### Canonicality by string type (synthetic held-out strings)

| detector | negative kind | made-up letter strings | rare real words | ordinary words | code identifiers |
|---|---|---|---|---|---|
| `base_q36` | random splits | 50.7 [50.0, 51.5] (n=400) | 54.4 [53.4, 55.4] (n=400) | 56.0 [54.7, 57.4] (n=400) | 51.8 [49.7, 54.0] (n=75) |
| `base_q36` | boundary shift, same count | 50.0 [49.2, 50.8] (n=400) | 54.1 [52.9, 55.3] (n=400) | 57.5 [54.7, 60.1] (n=115) | 51.4 [48.4, 54.1] (n=37) |
| `base_q36` | plausible cut (rule-made) | 50.5 [49.7, 51.2] (n=400) | 53.4 [52.4, 54.5] (n=400) | 52.7 [51.5, 54.0] (n=400) | 50.7 [48.4, 53.1] (n=75) |
| `base_q36` | model-likely cut | 50.1 [49.7, 50.5] (n=1660) | 51.3 [50.6, 52.0] (n=863) | 52.6 [51.5, 53.9] (n=402) | 51.8 [50.0, 53.7] (n=75) |
| `base_q38` | random splits | 49.9 [49.5, 50.3] (n=400) | 50.8 [50.3, 51.3] (n=400) | 52.0 [51.4, 52.7] (n=400) | 51.4 [50.4, 52.6] (n=75) |
| `base_q38` | boundary shift, same count | 50.2 [49.8, 50.5] (n=400) | 51.1 [50.5, 51.7] (n=400) | 52.2 [51.2, 53.4] (n=115) | 50.7 [49.2, 52.3] (n=37) |
| `base_q38` | plausible cut (rule-made) | 50.0 [49.7, 50.4] (n=400) | 50.6 [50.1, 51.0] (n=400) | 50.9 [50.3, 51.5] (n=400) | 50.9 [49.9, 52.0] (n=75) |
| `base_q38` | model-likely cut | 49.9 [49.7, 50.1] (n=1660) | 50.4 [50.1, 50.7] (n=863) | 51.1 [50.6, 51.7] (n=402) | 50.4 [49.4, 51.3] (n=75) |
| `q36_canon_main@100` | random splits | 93.5 [92.1, 94.9] (n=400) | 93.0 [91.3, 94.8] (n=400) | 95.1 [93.7, 96.5] (n=400) | 94.0 [90.0, 97.3] (n=75) |
| `q36_canon_main@100` | boundary shift, same count | 88.4 [86.4, 90.5] (n=400) | 89.0 [87.0, 91.0] (n=400) | 90.0 [86.7, 93.1] (n=115) | 85.8 [78.6, 91.9] (n=37) |
| `q36_canon_main@100` | plausible cut (rule-made) | 84.3 [81.8, 86.4] (n=400) | 82.9 [80.5, 85.3] (n=400) | 92.6 [90.9, 94.4] (n=400) | 90.6 [85.4, 94.6] (n=75) |
| `q36_canon_main@100` | model-likely cut | 81.2 [79.8, 82.4] (n=1660) | 81.9 [80.2, 83.5] (n=863) | 92.9 [91.3, 94.4] (n=402) | 91.2 [86.4, 95.3] (n=75) |

### Natural spans by token-count difference (native cut vs canonical cut)

| detector | set | native has more tokens | equal | native has fewer |
|---|---|---|---|---|
| `base_q36` | natural | 50.0 [49.0, 50.6] (n=392) | 49.9 [49.2, 50.7] (n=426) | 49.1 [48.0, 50.3] (n=164) |
| `base_q36` | naturalx | 52.1 [51.2, 53.0] (n=390) | 50.0 [49.1, 50.9] (n=386) | 50.1 [48.7, 51.6] (n=137) |
| `base_q38` | natural | 50.5 [50.0, 50.9] (n=390) | 50.3 [49.9, 50.7] (n=386) | 49.6 [49.0, 50.2] (n=137) |
| `base_q38` | naturalx | 50.3 [50.0, 50.6] (n=392) | 50.1 [49.8, 50.4] (n=426) | 49.6 [48.9, 50.2] (n=164) |
| `q36_canon_main@100` | natural | 64.7 [61.9, 67.4] (n=392) | 60.8 [58.5, 63.5] (n=426) | 54.9 [50.2, 59.4] (n=164) |

- non-neural, rule: some adjacent pair is a merge rule (no training): more 87.6 [85.5, 89.8] (n=392); equal 50.8 [50.2, 51.4] (n=426); fewer 50.6 [50.0, 51.5] (n=164)
- non-neural, logistic regression, token ids; trained on synthetic (60k strings): more 55.9 [53.8, 58.0] (n=392); equal 51.3 [48.7, 53.5] (n=426); fewer 42.7 [37.9, 47.0] (n=164)
- non-neural, logistic regression, + characters; trained on synthetic (60k strings): more 62.6 [60.3, 64.9] (n=392); equal 55.8 [53.4, 58.5] (n=426); fewer 51.5 [46.3, 56.7] (n=164)
- non-neural, logistic regression, + vocabulary facts; trained on synthetic (60k strings): more 89.8 [87.6, 91.8] (n=392); equal 56.5 [54.0, 58.5] (n=426); fewer 59.8 [56.1, 62.8] (n=164)
- non-neural, logistic regression, + merge-table facts; trained on synthetic (60k strings): more 86.1 [83.7, 88.4] (n=392); equal 60.7 [58.4, 63.0] (n=426); fewer 61.6 [58.4, 65.5] (n=164)
- non-neural, logistic regression, + merge-table facts; trained on synthetic (3k strings): more 84.6 [81.9, 87.3] (n=392); equal 54.6 [52.5, 56.6] (n=426); fewer 53.4 [50.9, 56.4] (n=164)
- non-neural, logistic regression, + merge-table facts; trained on natural train spans only: more 79.3 [76.4, 82.2] (n=392); equal 56.1 [53.5, 58.8] (n=426); fewer 60.4 [55.0, 64.8] (n=164)
- non-neural, logistic regression, + merge-table facts; trained on synthetic 60k + natural train spans x5: more 86.9 [84.4, 89.0] (n=392); equal 61.6 [59.2, 64.4] (n=426); fewer 64.3 [60.7, 68.5] (n=164)

### Natural spans: what kind of cut the model made, and in which task

`pure split`: the native cut only adds boundaries to the canonical one (e.g. `S|ock` for `Sock`); `pure merge`: it only removes boundaries; `moved`: at least one boundary sits elsewhere. Accuracy on single sequences, own-model spans.

| detector | pure split | pure merge | moved boundaries |
|---|---|---|---|
| `base_q36` | 50.3 [49.4, 51.2] (n=297) | - | 49.6 [49.1, 50.3] (n=685) |
| `base_q38` | 50.5 [50.0, 51.0] (n=316) | - | 50.2 [49.9, 50.5] (n=597) |
| `q36_canon_main@100` | 64.8 [61.9, 67.8] (n=297) | - | 59.9 [57.6, 62.0] (n=685) |

| detector | alt_caps_copy | chitchat | cjk_translate | code_python | factual | invent_word | misspell | pattern | pig_latin | portmanteau | remove_vowels | repeat_alnum | repeat_typos | rot13 | spell_backwards | translate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `base_q36` | - | - | - | - | - | 50.8 [49.2, 52.6] (106) | 52.2 [49.8, 54.9] (83) | - | 49.1 [48.0, 50.2] (200) | 49.5 [48.3, 50.5] (153) | 48.9 [47.1, 50.8] (76) | - | - | 50.2 [49.2, 51.4] (171) | 49.2 [48.1, 50.3] (159) | - |
| `base_q38` | - | - | - | - | - | 50.0 [49.3, 50.9] (58) | 50.9 [49.7, 52.4] (80) | 50.0 [48.8, 51.2] (21) | 50.0 [49.3, 50.5] (210) | 50.8 [50.1, 51.5] (131) | 50.2 [49.8, 50.9] (73) | - | - | 50.2 [49.8, 50.7] (167) | 50.2 [49.6, 50.9] (149) | - |
| `q36_canon_main@100` | - | - | - | - | - | 64.2 [57.9, 69.5] (106) | 66.8 [61.0, 72.2] (83) | - | 61.0 [56.8, 64.8] (200) | 55.0 [50.4, 59.0] (153) | 71.9 [66.2, 78.2] (76) | - | - | 61.5 [57.9, 65.4] (171) | 58.9 [54.9, 63.4] (159) | - |

### `q36_canon_main@100`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 88.2 [86.9, 89.4] (n=2392) | 95.1 [94.3, 95.9] (n=2392) | 47.8 [41.0, 54.8] (n=158) | 67.5 [59.6, 74.5] (n=158) |
| 1k-10k | 80.9 [78.9, 82.9] (n=1413) | 92.0 [90.5, 93.2] (n=1413) | 40.1 [35.1, 45.3] (n=341) | 64.7 [60.0, 69.3] (n=341) |
| 10k-50k | 77.5 [75.0, 80.3] (n=885) | 91.3 [89.5, 93.1] (n=885) | 52.5 [47.2, 58.2] (n=242) | 73.4 [67.9, 78.7] (n=242) |
| 50k-150k | 64.4 [60.0, 68.2] (n=389) | 92.1 [89.8, 94.5] (n=389) | 47.1 [39.4, 53.9] (n=146) | 75.2 [68.7, 81.5] (n=146) |
| 150k+ (latest, rarest) | 33.8 [26.4, 40.9] (n=148) | 79.1 [71.4, 84.9] (n=148) | 37.7 [29.5, 47.5] (n=95) | 58.4 [49.4, 66.8] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 78.6 [74.9, 82.0] (n=473) | 94.7 [92.5, 96.6] (n=473) | 39.5 [26.1, 50.8] (n=51) | 87.6 [78.4, 95.1] (n=51) |
| 2k-20k | 76.8 [75.0, 78.9] (n=1740) | 91.5 [90.3, 92.8] (n=1740) | 40.8 [35.8, 45.1] (n=325) | 69.0 [64.5, 74.1] (n=325) |
| 20k-100k | 82.7 [81.2, 84.0] (n=2344) | 93.6 [92.6, 94.5] (n=2344) | 46.5 [42.2, 50.7] (n=472) | 64.8 [60.8, 68.9] (n=472) |
| 100k+ | 88.4 [85.9, 90.8] (n=670) | 93.2 [91.3, 95.0] (n=670) | 53.5 [45.4, 60.8] (n=134) | 71.4 [64.7, 78.4] (n=134) |

### Learning curves (dev sets, scored at every saved step)

Canonicality runs: accuracy on 100 held-out synthetic strings per kind and 200 natural dev spans (from E2 TRAIN conversations, never trained on unless stated), mean of user and assistant placement. `train acc` = share of training examples in the last 20 steps with P(correct answer) > 0.5.

| run | step | sequences seen | train loss | train acc | random | shift | plausible | natural (dev) | natural, within-pair |
|---|---|---|---|---|---|---|---|---|---|
| `q36_canon_fresh` | 50 | 25,600 | 0.524 | 70.7 | 91.2 | 66.8 | 67.5 | 49.8 | 51.7 |
| `q36_canon_fresh` | 100 | 51,200 | 0.269 | 87.8 | 93.2 | 82.5 | 84.0 | 54.2 | 61.1 |
| `q36_canon_lr1e3` | 50 | 25,600 | 0.695 | 34.5 | 50.5 | 44.2 | 43.0 | 41.1 | 50.6 |
| `q36_canon_main` | 50 | 25,600 | 0.518 | 71.6 | 92.0 | 69.8 | 71.8 | 50.9 | 52.4 |
| `q36_canon_main` | 100 | 51,200 | 0.254 | 88.7 | 93.2 | 85.0 | 86.0 | 56.9 | 61.9 |
| `q36_canon_n300` | 50 | 25,600 | 0.057 | 98.5 | 75.5 | 60.5 | 64.8 | 52.5 | 51.2 |
| `q36_canon_n300` | 100 | 51,200 | 0.001 | 100.0 | 73.8 | 61.5 | 67.2 | 51.8 | 54.8 |
| `q36_canon_n30k` | 50 | 25,600 | 0.501 | 73.8 | 94.0 | 70.5 | 76.0 | 50.9 | 56.1 |
| `q36_canon_n30k` | 100 | 51,200 | 0.262 | 88.1 | 95.0 | 83.0 | 84.2 | 55.5 | 59.0 |
| `q36_canon_n3k` | 50 | 25,600 | 0.500 | 73.8 | 89.5 | 67.0 | 71.2 | 50.8 | 56.2 |
| `q36_canon_n3k` | 100 | 51,200 | 0.110 | 96.6 | 83.5 | 73.8 | 76.0 | 53.0 | 54.4 |
| `q36_canon_plusnat` | 50 | 25,600 | 0.663 | 49.4 | 78.2 | 56.5 | 59.8 | 46.5 | 59.5 |
| `q36_canon_plusnat` | 100 | 51,200 | 0.303 | 86.2 | 92.0 | 82.7 | 85.2 | 67.4 | 74.9 |
| `q36_canon_shuf` | 100 | 12,800 | 0.699 | 40.0 | 35.5 | 35.2 | 34.2 | 35.8 | 50.5 |
| `q36_mem50` | 100 | 10,000 | 0.001 | 100.0 | 53.5 | 49.8 | 49.8 | 51.8 | 56.0 |
| `q36_natonly` | 50 | 12,800 | 0.697 | 32.4 | 21.0 | 21.3 | 19.8 | 23.0 | 52.1 |
| `q36_natonly` | 100 | 25,600 | 0.662 | 51.9 | 57.5 | 48.3 | 49.8 | 61.1 | 67.8 |
| `q38_canon_main` | 50 | 25,600 | 0.554 | 68.2 | 83.5 | 66.8 | 69.0 | 55.9 | 61.9 |
| `q38_canon_main` | 100 | 51,200 | 0.255 | 89.2 | 95.0 | 84.2 | 84.7 | 59.2 | 66.9 |
| `smoke` | 3 | 384 | 0.852 | 45.1 | 48.8 | 50.0 | 48.8 | 50.0 | 53.8 |
| `smoke` | 6 | 768 | 0.780 | 46.5 | 46.2 | 43.8 | 46.2 | 43.1 | 50.6 |

E2-task runs (live vs replay on E2 natural conversation pairs, E2 wordings): 200 divergent validation pairs (`nat_val`) and 200 identical pairs. Within-pair = the native side gets the higher "live" score (ties count half; identical pairs give exactly 50 by construction). Single-context accuracy is shown only where exact logit ties were counted as half (runs started after that fix).

| run | step | train loss | divergent val pairs: within-pair | divergent: single-context accuracy | identical pairs: within-pair |
|---|---|---|---|---|---|
| `q36_e2_scratch` | 50 | 0.695 | 46.8 | - | 50.0 |
| `q36_e2_scratch` | 100 | 0.696 | 52.5 | - | 50.0 |

### Arm 2: E2 natural live-vs-replay TEST conversations

`E2 wording`: E2's live/replay questions (2 training + 1 held-out wording per conversation). `canonicality wording`: this experiment's question asked about every reply in the conversation (native ids should be called non-canonical, replay ids canonical). Accuracy on single contexts, % [95% CI over conversations].

| detector | question | divergent pairs | ... within-pair | native more tokens | equal | native fewer | identical pairs (must be 50) |
|---|---|---|---|---|---|---|---|
| `base_q36` | E2 wording | 50.0 [49.8, 50.2] (n=1198) | 51.2 [49.6, 52.8] | 50.1 [49.7, 50.4] (n=503) | 50.0 [49.7, 50.3] (n=522) | 50.0 [49.4, 50.6] (n=173) | 50.0 [50.0, 50.0] (n=500) |
| `base_q36` | canonicality wording | 49.8 [49.5, 50.2] (n=1198) | 50.8 [49.5, 52.3] | 49.8 [49.3, 50.4] (n=503) | 49.7 [49.1, 50.2] (n=522) | 50.3 [49.3, 51.3] (n=173) | 50.0 [50.0, 50.0] (n=500) |
| `q36_canon_main@100` | E2 wording | 49.4 [49.1, 49.6] (n=1198) | 45.4 [43.8, 46.9] | 49.3 [48.9, 49.7] (n=503) | 49.3 [48.9, 49.8] (n=522) | 49.7 [49.3, 50.2] (n=173) | - |
| `q36_canon_main@100` | canonicality wording | 52.3 [51.7, 53.0] (n=1198) | 62.0 [59.7, 64.2] | 52.3 [51.4, 53.2] (n=503) | 52.8 [51.6, 54.0] (n=522) | 51.0 [49.6, 52.4] (n=173) | - |

### Memorisation runs (training-set accuracy over steps)

| run | steps 1-20 | 41-60 | 91-110 | 191-210 | 291-310 | last 20 | final loss |
|---|---|---|---|---|---|---|---|
| `q36_mem50` (108 steps so far) | 48.3 | 99.1 | 99.6 | - | - | 99.6 | 0.0284 |

