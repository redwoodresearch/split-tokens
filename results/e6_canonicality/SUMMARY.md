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
| `q36_canon_fresh` | 95.6 [94.8, 96.3] (n=1275) | 91.1 [89.7, 92.2] (n=952) | 90.2 [89.0, 91.3] (n=1275) | 85.8 [85.0, 86.6] (n=3000) | 62.7 [60.9, 64.5] (n=982) | 62.9 [61.0, 64.8] (n=913) |
| `q36_canon_main@100` | 93.9 [93.0, 94.6] (n=1275) | 88.8 [87.4, 90.0] (n=952) | 86.8 [85.7, 88.1] (n=1275) | 83.2 [82.4, 84.1] (n=3000) | 61.4 [59.5, 63.1] (n=982) | 60.8 [58.9, 62.7] (n=913) |
| `q36_canon_main@200` | 96.9 [96.3, 97.4] (n=1275) | 92.7 [91.5, 93.8] (n=952) | 92.3 [91.3, 93.3] (n=1275) | 88.4 [87.6, 89.1] (n=3000) | 65.2 [63.3, 67.0] (n=982) | 64.4 [62.7, 66.4] (n=913) |
| `q36_canon_n300` | 78.2 [77.0, 79.4] (n=1275) | 65.7 [64.2, 67.2] (n=952) | 70.2 [68.9, 71.8] (n=1275) | 65.3 [64.5, 66.3] (n=3000) | 52.8 [51.5, 54.0] (n=982) | 53.5 [52.0, 54.9] (n=913) |
| `q36_canon_n30k` | 95.6 [94.9, 96.3] (n=1275) | 91.5 [90.3, 92.6] (n=952) | 89.7 [88.5, 90.9] (n=1275) | 86.3 [85.5, 87.0] (n=3000) | 62.4 [60.5, 64.2] (n=982) | 63.3 [61.4, 65.2] (n=913) |
| `q36_canon_n3k` | 86.5 [85.3, 87.6] (n=1275) | 78.7 [77.0, 80.2] (n=952) | 80.4 [78.9, 81.9] (n=1275) | 76.5 [75.6, 77.5] (n=3000) | 58.9 [57.3, 60.5] (n=982) | 58.0 [56.1, 59.9] (n=913) |
| `q36_canon_plusnat` | - | - | - | - | 68.0 [66.2, 69.9] (n=982) | - |
| `q36_canon_shuf` | 50.1 [49.9, 50.4] (n=1275) | 50.0 [49.7, 50.3] (n=952) | 50.0 [49.7, 50.2] (n=1275) | - | 49.7 [49.5, 50.0] (n=982) | - |
| `q36_mixc_from_canon200@50` | - | - | - | - | 68.6 [66.8, 70.4] (n=982) | - |
| `q38_canon_main@100` | 95.1 [94.3, 95.8] (n=1275) | 90.6 [89.2, 91.8] (n=952) | 86.2 [84.9, 87.4] (n=1275) | 81.6 [80.7, 82.5] (n=3000) | 59.5 [57.7, 61.1] (n=913) | 60.0 [58.4, 61.7] (n=982) |
| `q38_canon_main@200` | 97.7 [97.1, 98.3] (n=1275) | 93.2 [92.1, 94.2] (n=952) | 90.2 [89.0, 91.1] (n=1275) | - | 60.2 [58.5, 61.8] (n=913) | - |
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
| `q36_canon_fresh` | 99.8 [99.6, 100.0] (n=1275) | 97.4 [96.5, 98.4] (n=952) | 95.2 [94.1, 96.3] (n=1275) | 92.7 [91.7, 93.5] (n=3000) | 68.6 [65.7, 71.4] (n=982) | 68.4 [65.5, 71.4] (n=913) |
| `q36_canon_main@100` | 99.9 [99.7, 100.0] (n=1275) | 96.4 [95.2, 97.6] (n=952) | 93.7 [92.3, 95.0] (n=1275) | 91.5 [90.6, 92.4] (n=3000) | 68.2 [65.2, 71.2] (n=982) | 67.2 [64.2, 70.1] (n=913) |
| `q36_canon_main@200` | 99.8 [99.6, 100.0] (n=1275) | 98.1 [97.3, 98.9] (n=952) | 96.1 [95.1, 97.0] (n=1275) | 94.4 [93.6, 95.2] (n=3000) | 72.3 [69.6, 75.0] (n=982) | 71.1 [68.4, 73.9] (n=913) |
| `q36_canon_n300` | 94.4 [93.5, 95.3] (n=1275) | 77.9 [75.7, 80.1] (n=952) | 80.2 [78.6, 82.1] (n=1275) | 77.4 [76.3, 78.7] (n=3000) | 58.8 [56.1, 61.3] (n=982) | 59.3 [56.4, 62.0] (n=913) |
| `q36_canon_n30k` | 99.9 [99.8, 100.0] (n=1275) | 97.3 [96.3, 98.2] (n=952) | 95.1 [93.9, 96.2] (n=1275) | 92.7 [91.7, 93.6] (n=3000) | 69.9 [67.0, 72.7] (n=982) | 70.3 [67.5, 73.1] (n=913) |
| `q36_canon_n3k` | 99.1 [98.6, 99.5] (n=1275) | 93.3 [91.8, 94.7] (n=952) | 90.4 [88.8, 91.9] (n=1275) | 88.0 [87.1, 89.1] (n=3000) | 64.5 [61.4, 67.2] (n=982) | 63.1 [60.1, 65.9] (n=913) |
| `q36_canon_plusnat` | - | - | - | - | 75.5 [73.0, 77.9] (n=982) | - |
| `q36_canon_shuf` | 50.4 [49.5, 51.4] (n=1275) | 49.8 [48.6, 50.8] (n=952) | 50.3 [49.4, 51.4] (n=1275) | - | 49.3 [48.3, 50.4] (n=982) | - |
| `q36_mixc_from_canon200@50` | - | - | - | - | 74.7 [72.1, 77.3] (n=982) | - |
| `q38_canon_main@100` | 99.7 [99.4, 100.0] (n=1275) | 96.2 [95.0, 97.3] (n=952) | 93.7 [92.3, 94.9] (n=1275) | 90.1 [89.1, 91.1] (n=3000) | 64.2 [61.5, 67.0] (n=913) | 64.3 [61.3, 67.5] (n=982) |
| `q38_canon_main@200` | 99.9 [99.8, 100.0] (n=1275) | 97.3 [96.3, 98.2] (n=952) | 95.3 [94.1, 96.4] (n=1275) | - | 67.7 [64.8, 70.8] (n=913) | - |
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
| `q36_canon_fresh` | random splits | 95.6 [94.8, 96.4] (n=1275) | 95.6 [94.7, 96.3] (n=1275) | 95.7 [94.9, 96.4] (n=1275) | 95.4 [94.5, 96.1] (n=1275) | 93.3 [92.0, 94.5] (n=1275) | 97.8 [97.1, 98.5] (n=1275) |
| `q36_canon_fresh` | boundary shift, same count | 90.9 [89.3, 92.2] (n=952) | 91.3 [90.0, 92.6] (n=952) | 91.2 [89.8, 92.4] (n=952) | 91.0 [89.6, 92.3] (n=952) | 90.5 [88.5, 92.2] (n=952) | 91.8 [90.0, 93.4] (n=952) |
| `q36_canon_fresh` | plausible cut (rule-made) | 90.0 [88.6, 91.3] (n=1275) | 90.4 [89.3, 91.5] (n=1275) | 90.1 [88.9, 91.1] (n=1275) | 90.5 [89.3, 91.6] (n=1275) | 93.3 [92.0, 94.5] (n=1275) | 87.1 [85.4, 89.0] (n=1275) |
| `q36_canon_fresh` | model-likely cut | 85.7 [84.8, 86.5] (n=3000) | 86.0 [85.1, 86.8] (n=3000) | 85.9 [85.1, 86.7] (n=3000) | 85.7 [84.8, 86.4] (n=3000) | 92.3 [91.4, 93.1] (n=3000) | 79.4 [78.0, 80.6] (n=3000) |
| `q36_canon_fresh` | natural spans, own model | 64.3 [62.2, 66.3] (n=982) | 61.2 [59.1, 63.1] (n=982) | 62.7 [60.9, 64.5] (n=982) | 62.8 [60.8, 64.6] (n=982) | 83.6 [81.3, 85.7] (n=982) | 41.9 [38.9, 44.8] (n=982) |
| `q36_canon_fresh` | natural spans, other model | 63.7 [61.8, 65.6] (n=913) | 62.1 [60.0, 64.1] (n=913) | 62.9 [61.0, 64.7] (n=913) | 62.9 [60.8, 64.9] (n=913) | 83.2 [80.8, 85.4] (n=913) | 42.6 [39.6, 45.5] (n=913) |
| `q36_canon_main@100` | random splits | 93.4 [92.4, 94.3] (n=1275) | 94.4 [93.4, 95.2] (n=1275) | 94.1 [93.1, 94.8] (n=1275) | 93.5 [92.6, 94.3] (n=1275) | 91.0 [89.4, 92.4] (n=1275) | 96.8 [95.9, 97.6] (n=1275) |
| `q36_canon_main@100` | boundary shift, same count | 88.8 [87.3, 90.2] (n=952) | 88.7 [87.2, 90.2] (n=952) | 88.9 [87.5, 90.1] (n=952) | 88.6 [87.1, 90.0] (n=952) | 87.4 [85.2, 89.3] (n=952) | 90.1 [88.4, 91.9] (n=952) |
| `q36_canon_main@100` | plausible cut (rule-made) | 86.7 [85.3, 88.0] (n=1275) | 87.0 [85.7, 88.3] (n=1275) | 86.7 [85.5, 87.9] (n=1275) | 87.0 [85.8, 88.3] (n=1275) | 89.6 [88.0, 91.1] (n=1275) | 84.0 [82.2, 85.9] (n=1275) |
| `q36_canon_main@100` | model-likely cut | 83.5 [82.6, 84.4] (n=3000) | 83.0 [82.1, 83.9] (n=3000) | 83.1 [82.3, 83.9] (n=3000) | 83.5 [82.6, 84.4] (n=3000) | 89.5 [88.5, 90.5] (n=3000) | 76.9 [75.6, 78.4] (n=3000) |
| `q36_canon_main@100` | natural spans, own model | 62.7 [60.6, 64.9] (n=982) | 60.0 [58.0, 62.0] (n=982) | 61.1 [59.3, 62.9] (n=982) | 61.8 [59.9, 63.7] (n=982) | 77.5 [74.8, 79.7] (n=982) | 45.2 [42.4, 48.2] (n=982) |
| `q36_canon_main@100` | natural spans, other model | 62.1 [60.2, 64.1] (n=913) | 59.6 [57.6, 61.6] (n=913) | 60.3 [58.4, 62.1] (n=913) | 62.0 [60.0, 63.9] (n=913) | 79.0 [76.6, 81.6] (n=913) | 42.7 [39.9, 45.5] (n=913) |
| `q36_canon_main@200` | random splits | 97.4 [96.7, 98.0] (n=1275) | 96.4 [95.6, 97.0] (n=1275) | 96.9 [96.3, 97.5] (n=1275) | 96.8 [96.2, 97.4] (n=1275) | 95.2 [94.3, 96.2] (n=1275) | 98.5 [97.8, 99.2] (n=1275) |
| `q36_canon_main@200` | boundary shift, same count | 92.8 [91.5, 93.9] (n=952) | 92.7 [91.4, 93.8] (n=952) | 92.9 [91.7, 94.0] (n=952) | 92.3 [91.1, 93.4] (n=952) | 92.6 [90.9, 94.1] (n=952) | 92.9 [91.0, 94.4] (n=952) |
| `q36_canon_main@200` | plausible cut (rule-made) | 91.8 [90.7, 93.0] (n=1275) | 92.7 [91.6, 93.7] (n=1275) | 92.3 [91.2, 93.3] (n=1275) | 92.3 [91.2, 93.4] (n=1275) | 95.0 [93.8, 96.2] (n=1275) | 89.5 [88.0, 90.9] (n=1275) |
| `q36_canon_main@200` | model-likely cut | 88.3 [87.3, 89.1] (n=3000) | 88.5 [87.7, 89.3] (n=3000) | 88.3 [87.5, 89.1] (n=3000) | 88.5 [87.7, 89.3] (n=3000) | 93.6 [92.8, 94.4] (n=3000) | 83.2 [81.9, 84.4] (n=3000) |
| `q36_canon_main@200` | natural spans, own model | 65.2 [63.2, 67.2] (n=982) | 65.2 [63.0, 67.3] (n=982) | 65.2 [63.4, 67.0] (n=982) | 65.1 [63.3, 67.2] (n=982) | 85.1 [83.0, 86.9] (n=982) | 45.2 [42.1, 48.5] (n=982) |
| `q36_canon_main@200` | natural spans, other model | 64.4 [62.6, 66.3] (n=913) | 64.4 [62.4, 66.6] (n=913) | 64.2 [62.4, 66.2] (n=913) | 64.8 [63.0, 66.8] (n=913) | 84.2 [81.9, 86.5] (n=913) | 44.6 [41.7, 47.6] (n=913) |
| `q36_canon_n300` | random splits | 77.7 [76.3, 79.1] (n=1275) | 78.8 [77.2, 80.1] (n=1275) | 78.5 [77.3, 79.7] (n=1275) | 77.7 [76.3, 79.0] (n=1275) | 61.8 [59.4, 64.1] (n=1275) | 94.7 [93.5, 95.8] (n=1275) |
| `q36_canon_n300` | boundary shift, same count | 66.5 [64.7, 68.1] (n=952) | 64.8 [63.1, 66.6] (n=952) | 65.7 [64.2, 67.1] (n=952) | 65.7 [64.0, 67.3] (n=952) | 46.3 [43.2, 49.1] (n=952) | 85.0 [83.0, 87.1] (n=952) |
| `q36_canon_n300` | plausible cut (rule-made) | 69.8 [68.2, 71.4] (n=1275) | 70.7 [69.1, 72.5] (n=1275) | 70.2 [68.7, 71.7] (n=1275) | 70.4 [68.9, 71.9] (n=1275) | 62.1 [59.7, 64.6] (n=1275) | 78.4 [76.5, 80.3] (n=1275) |
| `q36_canon_n300` | model-likely cut | 65.3 [64.3, 66.3] (n=3000) | 65.4 [64.4, 66.4] (n=3000) | 65.5 [64.7, 66.4] (n=3000) | 64.9 [64.0, 65.9] (n=3000) | 47.4 [45.7, 49.1] (n=3000) | 83.3 [82.1, 84.4] (n=3000) |
| `q36_canon_n300` | natural spans, own model | 53.2 [51.6, 54.6] (n=982) | 52.4 [50.8, 53.9] (n=982) | 52.9 [51.7, 54.1] (n=982) | 52.5 [51.1, 53.8] (n=982) | 27.6 [24.9, 29.9] (n=982) | 78.0 [75.6, 80.4] (n=982) |
| `q36_canon_n300` | natural spans, other model | 53.4 [51.7, 55.0] (n=913) | 53.5 [51.8, 55.4] (n=913) | 53.5 [51.9, 55.0] (n=913) | 53.4 [51.9, 55.0] (n=913) | 29.4 [26.5, 32.0] (n=913) | 77.5 [74.9, 80.2] (n=913) |
| `q36_canon_n30k` | random splits | 95.8 [95.0, 96.6] (n=1275) | 95.4 [94.6, 96.2] (n=1275) | 95.7 [95.0, 96.4] (n=1275) | 95.3 [94.5, 96.1] (n=1275) | 93.5 [92.2, 94.7] (n=1275) | 97.7 [96.9, 98.4] (n=1275) |
| `q36_canon_n30k` | boundary shift, same count | 91.8 [90.5, 92.9] (n=952) | 91.2 [89.8, 92.4] (n=952) | 91.7 [90.6, 92.8] (n=952) | 91.1 [89.9, 92.3] (n=952) | 91.0 [89.2, 92.6] (n=952) | 92.0 [90.3, 93.7] (n=952) |
| `q36_canon_n30k` | plausible cut (rule-made) | 89.6 [88.1, 90.9] (n=1275) | 89.9 [88.6, 91.1] (n=1275) | 89.6 [88.4, 90.9] (n=1275) | 89.9 [88.6, 91.1] (n=1275) | 92.7 [91.4, 94.1] (n=1275) | 86.7 [84.9, 88.5] (n=1275) |
| `q36_canon_n30k` | model-likely cut | 86.1 [85.1, 86.9] (n=3000) | 86.5 [85.7, 87.3] (n=3000) | 86.1 [85.3, 86.9] (n=3000) | 86.6 [85.7, 87.4] (n=3000) | 92.5 [91.7, 93.3] (n=3000) | 80.1 [78.7, 81.3] (n=3000) |
| `q36_canon_n30k` | natural spans, own model | 63.3 [61.2, 65.3] (n=982) | 61.6 [59.6, 63.6] (n=982) | 62.2 [60.3, 64.0] (n=982) | 63.0 [61.0, 64.8] (n=982) | 81.0 [78.3, 83.2] (n=982) | 43.9 [41.0, 46.9] (n=982) |
| `q36_canon_n30k` | natural spans, other model | 63.0 [61.1, 64.9] (n=913) | 63.6 [61.6, 65.7] (n=913) | 63.3 [61.4, 65.2] (n=913) | 63.4 [61.4, 65.4] (n=913) | 82.0 [79.6, 84.2] (n=913) | 44.6 [41.7, 47.4] (n=913) |
| `q36_canon_n3k` | random splits | 86.8 [85.7, 88.1] (n=1275) | 86.2 [84.8, 87.4] (n=1275) | 86.7 [85.6, 87.8] (n=1275) | 86.1 [84.8, 87.3] (n=1275) | 76.2 [73.8, 78.3] (n=1275) | 96.8 [95.9, 97.7] (n=1275) |
| `q36_canon_n3k` | boundary shift, same count | 78.5 [76.5, 80.1] (n=952) | 78.8 [77.1, 80.5] (n=952) | 78.8 [77.1, 80.4] (n=952) | 78.3 [76.6, 79.8] (n=952) | 64.5 [61.4, 67.2] (n=952) | 92.8 [91.3, 94.2] (n=952) |
| `q36_canon_n3k` | plausible cut (rule-made) | 80.1 [78.4, 81.5] (n=1275) | 80.8 [79.1, 82.3] (n=1275) | 80.6 [79.1, 82.1] (n=1275) | 80.1 [78.5, 81.5] (n=1275) | 74.8 [72.5, 76.9] (n=1275) | 86.0 [84.3, 87.7] (n=1275) |
| `q36_canon_n3k` | model-likely cut | 76.3 [75.1, 77.4] (n=3000) | 76.7 [75.7, 77.9] (n=3000) | 76.6 [75.7, 77.6] (n=3000) | 76.2 [75.2, 77.3] (n=3000) | 67.2 [65.6, 68.9] (n=3000) | 85.8 [84.6, 86.9] (n=3000) |
| `q36_canon_n3k` | natural spans, own model | 59.3 [57.4, 61.1] (n=982) | 58.4 [56.5, 60.2] (n=982) | 58.9 [57.3, 60.5] (n=982) | 58.8 [56.9, 60.5] (n=982) | 44.5 [41.7, 47.3] (n=982) | 73.2 [70.5, 75.7] (n=982) |
| `q36_canon_n3k` | natural spans, other model | 58.2 [56.0, 60.0] (n=913) | 57.8 [55.7, 59.9] (n=913) | 58.2 [56.3, 60.0] (n=913) | 57.6 [55.6, 59.5] (n=913) | 45.1 [41.9, 48.1] (n=913) | 71.0 [68.5, 73.7] (n=913) |
| `q36_canon_plusnat` | natural spans, own model | 68.6 [66.8, 70.6] (n=982) | 67.3 [65.2, 69.3] (n=982) | 68.0 [66.2, 69.9] (n=982) | 67.9 [66.0, 69.9] (n=982) | 88.1 [86.0, 90.0] (n=982) | 47.9 [44.7, 51.0] (n=982) |
| `q36_canon_shuf` | random splits | 50.1 [49.8, 50.4] (n=1275) | 50.2 [49.8, 50.6] (n=1275) | 50.1 [49.7, 50.4] (n=1275) | 50.2 [49.8, 50.6] (n=1275) | 35.0 [33.8, 36.1] (n=1275) | 65.3 [64.1, 66.5] (n=1275) |
| `q36_canon_shuf` | boundary shift, same count | 49.9 [49.6, 50.2] (n=952) | 50.1 [49.5, 50.5] (n=952) | 50.0 [49.6, 50.4] (n=952) | 50.0 [49.5, 50.5] (n=952) | 33.4 [32.0, 34.6] (n=952) | 66.6 [65.5, 67.8] (n=952) |
| `q36_canon_shuf` | plausible cut (rule-made) | 49.9 [49.6, 50.2] (n=1275) | 50.0 [49.6, 50.5] (n=1275) | 50.0 [49.6, 50.4] (n=1275) | 49.8 [49.4, 50.3] (n=1275) | 35.5 [34.4, 36.6] (n=1275) | 64.4 [63.3, 65.5] (n=1275) |
| `q36_canon_shuf` | natural spans, own model | 49.9 [49.6, 50.2] (n=982) | 49.6 [49.1, 50.1] (n=982) | 49.7 [49.4, 50.1] (n=982) | 49.8 [49.3, 50.3] (n=982) | 33.4 [32.1, 34.6] (n=982) | 66.1 [64.9, 67.3] (n=982) |
| `q36_mixc_from_canon200@50` | natural spans, own model | 68.5 [66.7, 70.5] (n=982) | 68.8 [66.6, 70.6] (n=982) | 68.4 [66.6, 70.2] (n=982) | 69.0 [67.2, 70.8] (n=982) | 85.3 [83.0, 87.3] (n=982) | 52.0 [49.0, 55.0] (n=982) |
| `q38_canon_main@100` | random splits | 95.2 [94.3, 96.0] (n=1275) | 95.1 [94.2, 95.8] (n=1275) | 95.3 [94.4, 95.9] (n=1275) | 94.9 [94.0, 95.6] (n=1275) | 93.9 [92.6, 95.1] (n=1275) | 96.3 [95.3, 97.3] (n=1275) |
| `q38_canon_main@100` | boundary shift, same count | 90.5 [89.1, 91.9] (n=952) | 90.6 [89.1, 91.8] (n=952) | 90.5 [89.1, 91.7] (n=952) | 90.7 [89.2, 91.9] (n=952) | 91.8 [90.2, 93.3] (n=952) | 89.3 [87.3, 91.1] (n=952) |
| `q38_canon_main@100` | plausible cut (rule-made) | 86.0 [84.6, 87.3] (n=1275) | 86.4 [84.9, 87.7] (n=1275) | 85.9 [84.6, 87.1] (n=1275) | 86.7 [85.4, 88.0] (n=1275) | 91.9 [90.5, 93.3] (n=1275) | 80.4 [78.4, 82.2] (n=1275) |
| `q38_canon_main@100` | model-likely cut | 81.9 [81.0, 82.8] (n=3000) | 81.2 [80.3, 82.1] (n=3000) | 81.4 [80.6, 82.3] (n=3000) | 81.9 [80.9, 82.8] (n=3000) | 92.2 [91.3, 93.1] (n=3000) | 70.9 [69.4, 72.4] (n=3000) |
| `q38_canon_main@100` | natural spans, own model | 59.6 [57.9, 61.4] (n=913) | 59.3 [57.3, 61.1] (n=913) | 59.4 [57.6, 60.9] (n=913) | 59.7 [57.8, 61.5] (n=913) | 84.1 [82.1, 86.4] (n=913) | 34.8 [32.0, 37.7] (n=913) |
| `q38_canon_main@100` | natural spans, other model | 60.3 [58.6, 62.0] (n=982) | 59.7 [57.9, 61.4] (n=982) | 60.0 [58.5, 61.6] (n=982) | 60.0 [58.3, 61.8] (n=982) | 85.0 [83.0, 87.2] (n=982) | 34.9 [32.1, 37.7] (n=982) |
| `q38_canon_main@200` | random splits | 97.8 [97.1, 98.4] (n=1275) | 97.7 [97.0, 98.2] (n=1275) | 97.8 [97.2, 98.3] (n=1275) | 97.7 [97.0, 98.2] (n=1275) | 97.6 [96.7, 98.3] (n=1275) | 97.9 [97.0, 98.6] (n=1275) |
| `q38_canon_main@200` | boundary shift, same count | 92.8 [91.6, 93.9] (n=952) | 93.6 [92.6, 94.6] (n=952) | 93.2 [92.1, 94.2] (n=952) | 93.4 [92.3, 94.4] (n=952) | 97.6 [96.7, 98.5] (n=952) | 88.8 [86.8, 90.6] (n=952) |
| `q38_canon_main@200` | plausible cut (rule-made) | 90.0 [88.8, 91.0] (n=1275) | 90.3 [89.1, 91.5] (n=1275) | 90.0 [88.9, 91.0] (n=1275) | 90.4 [89.2, 91.4] (n=1275) | 97.3 [96.5, 98.1] (n=1275) | 83.0 [81.0, 84.7] (n=1275) |
| `q38_canon_main@200` | natural spans, own model | 60.8 [59.0, 62.6] (n=913) | 59.6 [57.8, 61.4] (n=913) | 60.0 [58.4, 61.6] (n=913) | 60.6 [58.8, 62.4] (n=913) | 93.4 [91.7, 95.0] (n=913) | 26.9 [24.1, 29.9] (n=913) |

### Share of sequences called CANONICAL

`sampled canonical words`: made-up words the model wrote with the canonical cut in E2 test conversations (same task families as the natural spans; n=1,000). A detector that has learned real canonicality calls them canonical as often as the canonical side of natural spans; one that has learned "a cut the model would sample is not canonical" does not.

| detector | canonical, synthetic strings | wrong cut, plausible (rule-made) | canonical side of natural spans | native (wrong) side of natural spans | sampled canonical words |
|---|---|---|---|---|---|
| `base_q36` | 36.7 | 32.7 | 21.7 | 21.9 | 24.3 |
| `base_q38` | 39.6 | 38.6 | 35.6 | 35.0 | 34.8 |
| `q36_canon_fresh` | 92.9 | 12.3 | 82.8 | 56.8 | - |
| `q36_canon_main@100` | 89.2 | 15.2 | 76.3 | 53.5 | 87.9 |
| `q36_canon_main@200` | 94.8 | 10.0 | 84.3 | 53.8 | - |
| `q36_canon_n300` | 62.1 | 21.6 | 27.5 | 22.0 | - |
| `q36_canon_n30k` | 92.4 | 12.8 | 80.4 | 54.9 | - |
| `q36_canon_n3k` | 74.7 | 13.9 | 44.2 | 26.4 | - |
| `q36_canon_plusnat` | - | - | 87.7 | 51.3 | - |
| `q36_canon_shuf` | 25.5 | 25.2 | 23.8 | 24.3 | - |
| `q36_mixc_from_canon200@50` | - | - | 84.7 | 47.1 | - |
| `q38_canon_main@100` | 91.4 | 18.7 | 83.5 | 63.9 | - |
| `q38_canon_main@200` | 97.2 | 16.8 | 93.1 | 72.7 | - |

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
| `q36_canon_fresh` | random splits | 95.6 [94.5, 96.9] (n=400) | 94.4 [92.9, 95.9] (n=400) | 96.8 [95.6, 97.8] (n=400) | 95.4 [92.3, 98.0] (n=75) |
| `q36_canon_fresh` | boundary shift, same count | 90.6 [88.7, 92.6] (n=400) | 91.9 [90.2, 93.5] (n=400) | 91.2 [88.0, 94.1] (n=115) | 87.8 [81.6, 93.5] (n=37) |
| `q36_canon_fresh` | plausible cut (rule-made) | 88.7 [86.5, 90.6] (n=400) | 87.0 [84.9, 89.2] (n=400) | 94.5 [92.9, 96.0] (n=400) | 92.2 [88.2, 95.6] (n=75) |
| `q36_canon_fresh` | model-likely cut | 84.1 [82.7, 85.3] (n=1660) | 84.5 [82.9, 85.8] (n=863) | 94.6 [93.1, 95.9] (n=402) | 93.2 [89.1, 96.4] (n=75) |
| `q36_canon_main@100` | random splits | 93.5 [92.1, 94.9] (n=400) | 93.0 [91.3, 94.8] (n=400) | 95.1 [93.7, 96.5] (n=400) | 94.0 [90.0, 97.3] (n=75) |
| `q36_canon_main@100` | boundary shift, same count | 88.4 [86.4, 90.5] (n=400) | 89.0 [87.0, 91.0] (n=400) | 90.0 [86.7, 93.1] (n=115) | 85.8 [78.6, 91.9] (n=37) |
| `q36_canon_main@100` | plausible cut (rule-made) | 84.3 [81.8, 86.4] (n=400) | 82.9 [80.5, 85.3] (n=400) | 92.6 [90.9, 94.4] (n=400) | 90.6 [85.4, 94.6] (n=75) |
| `q36_canon_main@100` | model-likely cut | 81.2 [79.8, 82.4] (n=1660) | 81.9 [80.2, 83.5] (n=863) | 92.9 [91.3, 94.4] (n=402) | 91.2 [86.4, 95.3] (n=75) |
| `q36_canon_main@200` | random splits | 95.7 [94.5, 96.9] (n=400) | 96.2 [95.1, 97.4] (n=400) | 98.4 [97.5, 99.2] (n=400) | 98.1 [95.7, 100.0] (n=75) |
| `q36_canon_main@200` | boundary shift, same count | 91.7 [90.1, 93.5] (n=400) | 93.2 [91.6, 94.8] (n=400) | 95.4 [92.7, 97.7] (n=115) | 91.0 [84.2, 95.9] (n=37) |
| `q36_canon_main@200` | plausible cut (rule-made) | 90.4 [88.3, 92.2] (n=400) | 89.6 [87.7, 91.9] (n=400) | 96.4 [95.1, 97.5] (n=400) | 94.6 [90.8, 97.4] (n=75) |
| `q36_canon_main@200` | model-likely cut | 86.5 [85.2, 87.5] (n=1660) | 87.6 [86.1, 89.0] (n=863) | 96.7 [95.6, 97.8] (n=402) | 95.3 [92.0, 98.0] (n=75) |
| `q36_canon_n300` | random splits | 63.5 [61.6, 65.4] (n=400) | 79.0 [76.7, 81.3] (n=400) | 90.4 [88.8, 92.1] (n=400) | 88.2 [84.2, 92.0] (n=75) |
| `q36_canon_n300` | boundary shift, same count | 55.5 [53.6, 57.4] (n=400) | 70.6 [68.0, 73.2] (n=400) | 79.9 [75.6, 84.2] (n=115) | 77.9 [71.2, 85.6] (n=37) |
| `q36_canon_n300` | plausible cut (rule-made) | 56.1 [54.0, 58.3] (n=400) | 68.2 [65.6, 70.6] (n=400) | 85.8 [83.7, 88.0] (n=400) | 73.4 [68.4, 78.2] (n=75) |
| `q36_canon_n300` | model-likely cut | 57.7 [56.7, 58.8] (n=1660) | 69.3 [67.6, 71.1] (n=863) | 86.3 [84.5, 88.5] (n=402) | 75.9 [70.2, 80.9] (n=75) |
| `q36_canon_n30k` | random splits | 95.1 [93.7, 96.4] (n=400) | 94.6 [93.1, 96.0] (n=400) | 97.1 [95.8, 98.1] (n=400) | 95.7 [92.5, 98.6] (n=75) |
| `q36_canon_n30k` | boundary shift, same count | 91.6 [89.8, 93.3] (n=400) | 91.2 [89.6, 93.2] (n=400) | 93.4 [90.5, 96.0] (n=115) | 87.6 [81.4, 93.2] (n=37) |
| `q36_canon_n30k` | plausible cut (rule-made) | 87.3 [84.9, 89.4] (n=400) | 86.8 [84.6, 89.0] (n=400) | 94.6 [92.9, 96.1] (n=400) | 92.7 [88.9, 96.7] (n=75) |
| `q36_canon_n30k` | model-likely cut | 84.4 [83.0, 85.4] (n=1660) | 85.5 [84.0, 87.1] (n=863) | 94.7 [93.1, 96.0] (n=402) | 92.9 [89.3, 96.2] (n=75) |
| `q36_canon_n3k` | random splits | 79.4 [76.9, 81.8] (n=400) | 84.8 [82.6, 87.0] (n=400) | 94.3 [92.8, 95.8] (n=400) | 91.6 [87.9, 95.1] (n=75) |
| `q36_canon_n3k` | boundary shift, same count | 71.5 [69.0, 74.5] (n=400) | 82.2 [79.9, 84.8] (n=400) | 88.7 [84.7, 92.0] (n=115) | 86.3 [79.7, 92.8] (n=37) |
| `q36_canon_n3k` | plausible cut (rule-made) | 69.9 [67.1, 72.4] (n=400) | 78.5 [76.1, 80.8] (n=400) | 90.9 [88.8, 92.8] (n=400) | 91.1 [86.9, 94.8] (n=75) |
| `q36_canon_n3k` | model-likely cut | 71.8 [70.5, 73.1] (n=1660) | 77.1 [75.4, 78.8] (n=863) | 91.5 [89.8, 93.2] (n=402) | 92.3 [88.7, 96.0] (n=75) |
| `q36_canon_shuf` | random splits | 50.1 [49.6, 50.5] (n=400) | 50.2 [49.8, 50.7] (n=400) | 50.1 [49.7, 50.6] (n=400) | 50.0 [48.9, 51.1] (n=75) |
| `q36_canon_shuf` | boundary shift, same count | 50.1 [49.6, 50.7] (n=400) | 49.7 [49.3, 50.2] (n=400) | 50.3 [49.6, 51.0] (n=115) | 50.7 [49.3, 52.0] (n=37) |
| `q36_canon_shuf` | plausible cut (rule-made) | 50.0 [49.6, 50.5] (n=400) | 50.2 [49.7, 50.6] (n=400) | 49.7 [49.2, 50.2] (n=400) | 49.7 [48.6, 50.7] (n=75) |
| `q38_canon_main@100` | random splits | 95.4 [93.9, 96.6] (n=400) | 94.9 [93.5, 96.3] (n=400) | 95.6 [94.2, 96.9] (n=400) | 92.8 [88.7, 96.1] (n=75) |
| `q38_canon_main@100` | boundary shift, same count | 90.5 [88.6, 92.6] (n=400) | 91.3 [89.5, 93.0] (n=400) | 90.4 [86.8, 93.5] (n=115) | 83.8 [75.7, 91.9] (n=37) |
| `q38_canon_main@100` | plausible cut (rule-made) | 83.6 [80.9, 86.0] (n=400) | 82.4 [79.8, 84.6] (n=400) | 91.8 [90.1, 93.6] (n=400) | 90.1 [85.0, 94.5] (n=75) |
| `q38_canon_main@100` | model-likely cut | 80.3 [79.0, 81.6] (n=1660) | 78.6 [76.9, 80.4] (n=863) | 92.1 [90.2, 93.6] (n=402) | 87.1 [81.2, 91.7] (n=75) |
| `q38_canon_main@200` | random splits | 98.1 [97.1, 98.9] (n=400) | 97.0 [95.9, 98.2] (n=400) | 98.4 [97.5, 99.2] (n=400) | 96.2 [93.1, 98.8] (n=75) |
| `q38_canon_main@200` | boundary shift, same count | 92.8 [91.2, 94.5] (n=400) | 93.9 [92.2, 95.3] (n=400) | 93.7 [90.7, 96.2] (n=115) | 89.2 [81.1, 95.9] (n=37) |
| `q38_canon_main@200` | plausible cut (rule-made) | 87.9 [85.9, 89.9] (n=400) | 86.9 [84.7, 88.8] (n=400) | 95.0 [93.4, 96.3] (n=400) | 94.0 [89.1, 97.9] (n=75) |

### Natural spans by token-count difference (native cut vs canonical cut)

| detector | set | native has more tokens | equal | native has fewer |
|---|---|---|---|---|
| `base_q36` | natural | 50.0 [49.0, 50.6] (n=392) | 49.9 [49.2, 50.7] (n=426) | 49.1 [48.0, 50.3] (n=164) |
| `base_q36` | naturalx | 52.1 [51.2, 53.0] (n=390) | 50.0 [49.1, 50.9] (n=386) | 50.1 [48.7, 51.6] (n=137) |
| `base_q38` | natural | 50.5 [50.0, 50.9] (n=390) | 50.3 [49.9, 50.7] (n=386) | 49.6 [49.0, 50.2] (n=137) |
| `base_q38` | naturalx | 50.3 [50.0, 50.6] (n=392) | 50.1 [49.8, 50.4] (n=426) | 49.6 [48.9, 50.2] (n=164) |
| `q36_canon_fresh` | natural | 64.9 [62.5, 67.4] (n=392) | 62.8 [60.2, 65.5] (n=426) | 57.5 [52.4, 61.7] (n=164) |
| `q36_canon_fresh` | naturalx | 64.2 [61.4, 66.6] (n=390) | 63.9 [60.9, 67.0] (n=386) | 56.4 [52.0, 60.9] (n=137) |
| `q36_canon_main@100` | natural | 64.7 [61.9, 67.4] (n=392) | 60.8 [58.5, 63.5] (n=426) | 54.9 [50.2, 59.4] (n=164) |
| `q36_canon_main@100` | naturalx | 64.1 [61.6, 66.6] (n=390) | 61.1 [58.5, 64.1] (n=386) | 50.9 [46.7, 56.2] (n=137) |
| `q36_canon_main@200` | natural | 69.0 [66.5, 71.7] (n=392) | 63.7 [61.1, 66.6] (n=426) | 59.9 [54.7, 64.4] (n=164) |
| `q36_canon_main@200` | naturalx | 66.9 [64.1, 69.4] (n=390) | 63.5 [60.8, 66.4] (n=386) | 59.7 [55.2, 64.8] (n=137) |
| `q36_canon_n300` | natural | 60.1 [58.2, 61.8] (n=392) | 51.4 [49.8, 53.1] (n=426) | 38.9 [35.7, 42.2] (n=164) |
| `q36_canon_n300` | naturalx | 61.4 [59.5, 63.4] (n=390) | 51.5 [49.5, 53.4] (n=386) | 36.3 [32.2, 40.0] (n=137) |
| `q36_canon_n30k` | natural | 65.8 [63.5, 68.4] (n=392) | 61.5 [58.7, 64.4] (n=426) | 56.9 [52.2, 61.1] (n=164) |
| `q36_canon_n30k` | naturalx | 66.2 [63.5, 68.7] (n=390) | 63.0 [60.2, 66.2] (n=386) | 56.0 [51.2, 61.2] (n=137) |
| `q36_canon_n3k` | natural | 68.0 [65.6, 70.6] (n=392) | 56.8 [54.4, 59.1] (n=426) | 42.5 [38.3, 46.5] (n=164) |
| `q36_canon_n3k` | naturalx | 66.5 [63.7, 69.2] (n=390) | 55.2 [52.7, 57.7] (n=386) | 41.9 [36.6, 46.9] (n=137) |
| `q36_canon_plusnat` | natural | 72.3 [69.8, 75.0] (n=392) | 67.1 [64.5, 70.0] (n=426) | 59.8 [54.9, 64.9] (n=164) |
| `q36_canon_shuf` | natural | 49.9 [49.5, 50.4] (n=392) | 49.8 [49.3, 50.2] (n=426) | 49.2 [48.6, 49.8] (n=164) |
| `q36_mixc_from_canon200@50` | natural | 72.2 [69.5, 74.9] (n=392) | 67.1 [64.4, 70.0] (n=426) | 64.1 [58.8, 68.3] (n=164) |
| `q38_canon_main@100` | natural | 61.9 [59.4, 64.1] (n=390) | 60.1 [57.6, 62.8] (n=386) | 50.7 [46.2, 55.3] (n=137) |
| `q38_canon_main@100` | naturalx | 61.9 [59.5, 64.3] (n=392) | 59.8 [57.2, 62.5] (n=426) | 55.9 [52.2, 59.9] (n=164) |
| `q38_canon_main@200` | natural | 60.0 [57.7, 62.2] (n=390) | 61.1 [58.7, 63.7] (n=386) | 58.3 [54.7, 62.2] (n=137) |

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
| `q36_canon_fresh` | 65.6 [62.8, 68.2] (n=297) | - | 61.5 [59.4, 63.7] (n=685) |
| `q36_canon_main@100` | 64.8 [61.9, 67.8] (n=297) | - | 59.9 [57.6, 62.0] (n=685) |
| `q36_canon_main@200` | 71.1 [68.2, 74.1] (n=297) | - | 62.6 [60.3, 64.6] (n=685) |
| `q36_canon_n300` | 61.2 [59.2, 63.3] (n=297) | - | 49.1 [47.7, 50.5] (n=685) |
| `q36_canon_n30k` | 66.7 [63.8, 69.5] (n=297) | - | 60.6 [58.5, 62.8] (n=685) |
| `q36_canon_n3k` | 70.2 [67.2, 73.0] (n=297) | - | 54.0 [52.1, 55.9] (n=685) |
| `q36_canon_plusnat` | 73.6 [70.5, 76.3] (n=297) | - | 65.5 [63.4, 67.9] (n=685) |
| `q36_canon_shuf` | 50.0 [49.5, 50.6] (n=297) | - | 49.6 [49.3, 50.0] (n=685) |
| `q36_mixc_from_canon200@50` | 74.9 [72.1, 77.8] (n=297) | - | 65.9 [63.8, 67.9] (n=685) |
| `q38_canon_main@100` | 62.2 [59.8, 64.8] (n=316) | - | 58.0 [55.7, 60.2] (n=597) |
| `q38_canon_main@200` | 61.7 [59.4, 64.3] (n=316) | - | 59.4 [57.4, 61.4] (n=597) |

| detector | alt_caps_copy | chitchat | cjk_translate | code_python | factual | invent_word | misspell | pattern | pig_latin | portmanteau | remove_vowels | repeat_alnum | repeat_typos | rot13 | spell_backwards | translate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `base_q36` | - | - | - | - | - | 50.8 [49.2, 52.6] (106) | 52.2 [49.8, 54.9] (83) | - | 49.1 [48.0, 50.2] (200) | 49.5 [48.3, 50.5] (153) | 48.9 [47.1, 50.8] (76) | - | - | 50.2 [49.2, 51.4] (171) | 49.2 [48.1, 50.3] (159) | - |
| `base_q38` | - | - | - | - | - | 50.0 [49.3, 50.9] (58) | 50.9 [49.7, 52.4] (80) | 50.0 [48.8, 51.2] (21) | 50.0 [49.3, 50.5] (210) | 50.8 [50.1, 51.5] (131) | 50.2 [49.8, 50.9] (73) | - | - | 50.2 [49.8, 50.7] (167) | 50.2 [49.6, 50.9] (149) | - |
| `q36_canon_fresh` | - | - | - | - | - | 65.8 [60.9, 70.4] (106) | 67.5 [61.8, 73.0] (83) | - | 60.8 [57.3, 64.7] (200) | 56.2 [52.1, 60.3] (153) | 75.9 [70.4, 82.0] (76) | - | - | 61.5 [57.5, 66.1] (171) | 61.6 [57.8, 66.0] (159) | - |
| `q36_canon_main@100` | - | - | - | - | - | 64.2 [57.9, 69.5] (106) | 66.8 [61.0, 72.2] (83) | - | 61.0 [56.8, 64.8] (200) | 55.0 [50.4, 59.0] (153) | 71.9 [66.2, 78.2] (76) | - | - | 61.5 [57.9, 65.4] (171) | 58.9 [54.9, 63.4] (159) | - |
| `q36_canon_main@200` | - | - | - | - | - | 66.3 [60.6, 71.6] (106) | 68.3 [63.1, 74.2] (83) | - | 64.2 [60.7, 67.6] (200) | 58.2 [53.8, 62.1] (153) | 79.4 [73.8, 84.9] (76) | - | - | 64.4 [60.3, 68.7] (171) | 63.7 [59.8, 67.7] (159) | - |
| `q36_canon_n300` | - | - | - | - | - | 57.9 [53.3, 62.0] (106) | 56.8 [52.8, 61.7] (83) | - | 51.7 [49.3, 53.9] (200) | 47.7 [42.9, 51.5] (153) | 54.3 [50.1, 58.0] (76) | - | - | 53.2 [50.3, 56.3] (171) | 52.7 [50.9, 54.8] (159) | - |
| `q36_canon_n30k` | - | - | - | - | - | 65.5 [60.2, 71.0] (106) | 66.0 [59.6, 72.0] (83) | - | 61.8 [57.9, 65.9] (200) | 56.9 [52.3, 61.3] (153) | 76.8 [70.6, 82.9] (76) | - | - | 62.3 [58.4, 66.5] (171) | 57.9 [53.4, 61.9] (159) | - |
| `q36_canon_n3k` | - | - | - | - | - | 63.4 [57.8, 68.3] (106) | 61.4 [57.0, 65.8] (83) | - | 60.4 [57.1, 63.9] (200) | 50.8 [45.9, 55.8] (153) | 61.7 [56.1, 67.9] (76) | - | - | 59.9 [56.4, 63.5] (171) | 57.2 [53.9, 61.0] (159) | - |
| `q36_canon_plusnat` | - | - | - | - | - | 70.6 [65.6, 75.9] (106) | 65.3 [59.1, 71.5] (83) | - | 69.0 [65.0, 72.5] (200) | 59.0 [54.8, 63.2] (153) | 79.9 [74.1, 85.8] (76) | - | - | 68.8 [64.2, 73.5] (171) | 65.9 [62.2, 70.5] (159) | - |
| `q36_canon_shuf` | - | - | - | - | - | 50.0 [49.1, 50.9] (106) | 49.3 [48.2, 50.3] (83) | - | 49.8 [49.1, 50.5] (200) | 49.7 [49.1, 50.3] (153) | 49.6 [48.5, 50.7] (76) | - | - | 49.8 [49.1, 50.5] (171) | 49.7 [49.0, 50.4] (159) | - |
| `q36_mixc_from_canon200@50` | - | - | - | - | - | 69.8 [64.0, 75.2] (106) | 68.5 [62.8, 74.6] (83) | - | 71.3 [67.6, 74.7] (200) | 58.9 [53.9, 63.2] (153) | 82.7 [76.4, 88.9] (76) | - | - | 70.1 [65.8, 74.1] (171) | 64.4 [60.8, 68.5] (159) | - |
| `q38_canon_main@100` | - | - | - | - | - | 55.3 [49.6, 60.8] (58) | 67.7 [61.0, 73.8] (80) | 61.9 [48.8, 75.0] (21) | 57.9 [54.5, 61.8] (210) | 54.5 [50.7, 58.5] (131) | 65.9 [59.5, 72.6] (73) | - | - | 59.4 [55.3, 63.6] (167) | 59.6 [55.1, 63.4] (149) | - |
| `q38_canon_main@200` | - | - | - | - | - | 57.9 [52.7, 63.4] (58) | 69.2 [62.3, 75.3] (80) | 70.6 [55.9, 81.7] (21) | 59.5 [56.2, 63.0] (210) | 53.7 [50.3, 57.6] (131) | 66.0 [60.6, 71.3] (73) | - | - | 57.8 [54.8, 61.1] (167) | 60.9 [56.7, 64.8] (149) | - |

### Natural spans by how much the UNTRAINED model prefers the native cut

Log-likelihood of the native cut minus the canonical cut in the original conversation, under the detector's own untrained base model (E2's self-likelihood files, `results/e2_detector/selfll/`; one number per conversation). A detector that only sharpens what the model already believes about segmentation fails where this is large. `own` = spans this model sampled, `other` = spans the other model sampled.

| detector | spans | metric | native preferred by > 5 nats | 2 to 5 | 0 to 2 | canonical preferred (< 0) |
|---|---|---|---|---|---|---|
| `base_q36` | own | single | 49.9 [49.1, 50.7] (n=281) | 49.5 [48.5, 50.6] (n=227) | 50.8 [49.6, 52.0] (n=190) | 49.4 [48.5, 50.3] (n=284) |
| `base_q36` | own | within-pair | 49.9 [46.8, 53.4] (n=281) | 51.0 [47.6, 54.6] (n=227) | 52.3 [48.4, 55.8] (n=190) | 50.1 [46.8, 53.5] (n=284) |
| `base_q36` | other | single | 49.7 [47.6, 51.8] (n=64) | 50.1 [48.7, 51.6] (n=125) | 51.4 [49.8, 53.3] (n=129) | 51.1 [50.3, 51.8] (n=595) |
| `base_q36` | other | within-pair | 52.1 [44.8, 59.0] (n=64) | 49.3 [44.6, 54.0] (n=125) | 51.4 [45.9, 56.6] (n=129) | 52.5 [50.2, 54.9] (n=595) |
| `base_q38` | own | single | 50.4 [49.9, 50.9] (n=226) | 49.9 [49.4, 50.4] (n=218) | 50.7 [50.1, 51.4] (n=172) | 50.3 [49.8, 50.7] (n=297) |
| `base_q38` | own | within-pair | 50.9 [47.6, 54.9] (n=226) | 48.8 [45.3, 52.2] (n=218) | 54.2 [50.2, 58.6] (n=172) | 50.5 [47.3, 54.1] (n=297) |
| `base_q38` | other | single | 50.9 [50.1, 51.8] (n=68) | 50.1 [49.5, 50.6] (n=122) | 49.9 [49.4, 50.3] (n=130) | 50.1 [49.7, 50.3] (n=662) |
| `base_q38` | other | within-pair | 52.2 [45.3, 58.8] (n=68) | 48.1 [43.4, 52.7] (n=122) | 45.3 [40.0, 51.3] (n=130) | 52.0 [49.5, 54.1] (n=662) |
| `q36_canon_fresh` | own | single | 56.4 [53.3, 59.3] (n=281) | 63.3 [59.7, 66.8] (n=227) | 64.1 [59.9, 68.4] (n=190) | 67.7 [64.6, 70.4] (n=284) |
| `q36_canon_fresh` | own | within-pair | 59.2 [53.4, 64.8] (n=281) | 68.2 [62.7, 74.1] (n=227) | 71.3 [65.2, 77.0] (n=190) | 76.4 [71.7, 80.7] (n=284) |
| `q36_canon_fresh` | other | single | 49.7 [44.3, 56.0] (n=64) | 58.6 [54.2, 64.1] (n=125) | 59.2 [54.5, 63.9] (n=129) | 66.0 [63.7, 68.3] (n=595) |
| `q36_canon_fresh` | other | within-pair | 44.8 [34.6, 55.9] (n=64) | 64.8 [57.4, 72.5] (n=125) | 67.2 [59.6, 75.1] (n=129) | 72.0 [68.2, 75.2] (n=595) |
| `q36_canon_main@100` | own | single | 55.2 [51.4, 58.8] (n=281) | 63.7 [60.1, 67.0] (n=227) | 60.5 [56.6, 64.3] (n=190) | 66.2 [62.8, 69.3] (n=284) |
| `q36_canon_main@100` | own | within-pair | 56.9 [51.1, 62.0] (n=281) | 68.9 [63.3, 74.8] (n=227) | 69.8 [63.5, 75.4] (n=190) | 77.9 [73.2, 82.2] (n=284) |
| `q36_canon_main@100` | other | single | 47.4 [41.8, 53.7] (n=64) | 58.1 [53.9, 63.0] (n=125) | 57.9 [53.5, 62.4] (n=129) | 63.5 [61.2, 65.6] (n=595) |
| `q36_canon_main@100` | other | within-pair | 40.1 [30.3, 50.9] (n=64) | 62.7 [55.4, 70.7] (n=125) | 63.2 [55.4, 71.1] (n=129) | 72.0 [68.3, 75.3] (n=595) |
| `q36_canon_main@200` | own | single | 57.5 [54.5, 60.6] (n=281) | 64.5 [61.0, 67.8] (n=227) | 68.4 [63.7, 72.3] (n=190) | 71.1 [67.7, 74.4] (n=284) |
| `q36_canon_main@200` | own | within-pair | 61.4 [55.4, 67.0] (n=281) | 68.9 [63.3, 74.2] (n=227) | 77.5 [71.1, 83.5] (n=190) | 82.0 [77.6, 86.2] (n=284) |
| `q36_canon_main@200` | other | single | 51.8 [46.0, 58.3] (n=64) | 59.3 [54.9, 64.3] (n=125) | 60.6 [55.8, 65.1] (n=129) | 67.7 [65.4, 69.8] (n=595) |
| `q36_canon_main@200` | other | within-pair | 52.1 [40.6, 62.8] (n=64) | 67.6 [59.1, 76.0] (n=125) | 70.0 [61.6, 77.7] (n=129) | 74.2 [70.6, 77.6] (n=595) |
| `q36_canon_n300` | own | single | 48.3 [46.0, 50.5] (n=281) | 53.1 [50.5, 55.9] (n=227) | 54.9 [52.3, 57.3] (n=190) | 55.5 [53.5, 57.6] (n=284) |
| `q36_canon_n300` | own | within-pair | 52.2 [47.9, 56.8] (n=281) | 56.5 [51.4, 61.5] (n=227) | 57.4 [51.8, 63.0] (n=190) | 68.0 [63.7, 71.9] (n=284) |
| `q36_canon_n300` | other | single | 45.8 [40.0, 51.2] (n=64) | 48.9 [45.0, 52.9] (n=125) | 51.5 [47.6, 55.4] (n=129) | 55.7 [53.9, 57.4] (n=595) |
| `q36_canon_n300` | other | within-pair | 47.9 [37.2, 59.4] (n=64) | 50.7 [43.2, 58.1] (n=125) | 56.1 [49.4, 63.0] (n=129) | 63.0 [59.6, 66.4] (n=595) |
| `q36_canon_n30k` | own | single | 54.1 [51.0, 57.2] (n=281) | 63.7 [60.2, 67.3] (n=227) | 64.3 [60.2, 68.5] (n=190) | 68.5 [65.3, 71.4] (n=284) |
| `q36_canon_n30k` | own | within-pair | 58.7 [52.8, 64.3] (n=281) | 68.9 [63.5, 75.0] (n=227) | 73.9 [67.7, 79.4] (n=190) | 79.2 [74.1, 83.5] (n=284) |
| `q36_canon_n30k` | other | single | 51.0 [45.4, 57.0] (n=64) | 56.5 [52.2, 61.7] (n=125) | 60.7 [56.2, 64.8] (n=129) | 66.6 [64.5, 68.8] (n=595) |
| `q36_canon_n30k` | other | within-pair | 44.8 [33.9, 55.7] (n=64) | 64.7 [57.4, 72.0] (n=125) | 69.6 [62.5, 77.2] (n=129) | 74.4 [70.9, 77.6] (n=595) |
| `q36_canon_n3k` | own | single | 52.6 [49.2, 55.5] (n=281) | 59.0 [55.7, 62.5] (n=227) | 61.9 [58.1, 65.5] (n=190) | 63.0 [59.8, 66.1] (n=284) |
| `q36_canon_n3k` | own | within-pair | 53.7 [48.0, 58.7] (n=281) | 64.1 [58.5, 70.0] (n=227) | 68.5 [62.3, 74.3] (n=190) | 72.8 [67.8, 77.1] (n=284) |
| `q36_canon_n3k` | other | single | 49.1 [42.8, 55.9] (n=64) | 50.9 [45.6, 56.1] (n=125) | 57.2 [52.6, 61.7] (n=129) | 60.6 [58.4, 62.8] (n=595) |
| `q36_canon_n3k` | other | within-pair | 43.8 [33.6, 54.2] (n=64) | 49.3 [42.0, 57.9] (n=125) | 59.4 [51.5, 67.0] (n=129) | 68.8 [65.1, 72.2] (n=595) |
| `q36_canon_plusnat` | own | single | 61.7 [58.5, 64.5] (n=281) | 65.1 [61.3, 69.2] (n=227) | 71.4 [67.0, 75.5] (n=190) | 74.2 [71.1, 77.2] (n=284) |
| `q36_canon_plusnat` | own | within-pair | 69.4 [63.8, 74.3] (n=281) | 72.3 [66.8, 78.5] (n=227) | 75.6 [69.9, 81.4] (n=190) | 83.9 [79.6, 87.8] (n=284) |
| `q36_canon_shuf` | own | single | 49.8 [49.3, 50.4] (n=281) | 49.4 [48.7, 50.0] (n=227) | 49.8 [49.2, 50.5] (n=190) | 49.9 [49.3, 50.5] (n=284) |
| `q36_canon_shuf` | own | within-pair | 50.0 [48.1, 51.9] (n=281) | 48.5 [46.2, 50.8] (n=227) | 48.9 [46.2, 51.5] (n=190) | 49.6 [47.5, 51.9] (n=284) |
| `q36_mixc_from_canon200@50` | own | single | 59.9 [56.2, 63.5] (n=281) | 68.0 [64.6, 71.7] (n=227) | 71.6 [67.3, 76.0] (n=190) | 75.8 [72.6, 79.3] (n=284) |
| `q36_mixc_from_canon200@50` | own | within-pair | 62.0 [56.2, 67.7] (n=281) | 72.2 [66.8, 77.5] (n=227) | 81.3 [76.1, 86.3] (n=190) | 84.8 [80.7, 88.5] (n=284) |
| `q38_canon_main@100` | own | single | 56.5 [53.3, 60.1] (n=226) | 59.6 [55.7, 63.5] (n=218) | 56.0 [52.0, 59.7] (n=172) | 63.7 [61.1, 66.5] (n=297) |
| `q38_canon_main@100` | own | within-pair | 55.8 [50.0, 62.3] (n=226) | 64.4 [58.0, 70.2] (n=218) | 59.4 [52.7, 67.2] (n=172) | 73.2 [68.7, 77.5] (n=297) |
| `q38_canon_main@100` | other | single | 51.1 [44.9, 56.8] (n=68) | 54.0 [50.0, 58.5] (n=122) | 61.3 [57.4, 65.1] (n=130) | 61.8 [59.8, 63.9] (n=662) |
| `q38_canon_main@100` | other | within-pair | 54.9 [42.4, 65.4] (n=68) | 48.6 [39.7, 57.4] (n=122) | 65.8 [58.1, 72.7] (n=130) | 67.9 [64.7, 71.0] (n=662) |
| `q38_canon_main@200` | own | single | 57.1 [54.1, 60.1] (n=226) | 59.8 [56.7, 63.1] (n=218) | 57.5 [54.5, 60.8] (n=172) | 64.4 [61.7, 67.0] (n=297) |
| `q38_canon_main@200` | own | within-pair | 64.7 [58.8, 70.2] (n=226) | 69.3 [64.0, 75.3] (n=218) | 60.5 [53.4, 67.2] (n=172) | 72.8 [68.0, 77.2] (n=297) |

### Model-likely cuts by how much the UNTRAINED model prefers the wrong cut

Held-out synthetic strings; log-probability of the best non-canonical cut minus the canonical cut when the string is the model's own reply.

| detector | metric | wrong cut preferred (> 0) | -2 to 0 | -5 to -2 | canonical preferred by > 5 nats |
|---|---|---|---|---|---|
| `base_q36` | single | 49.0 [47.9, 50.0] (n=269) | 50.4 [49.4, 51.5] (n=267) | 50.4 [49.8, 51.1] (n=656) | 51.3 [50.8, 51.7] (n=1808) |
| `base_q36` | within-pair | 49.1 [45.6, 52.4] (n=269) | 50.2 [46.8, 53.3] (n=267) | 51.5 [49.5, 53.6] (n=656) | 55.3 [54.0, 56.5] (n=1808) |
| `base_q38` | single | 50.3 [49.6, 51.0] (n=155) | 50.1 [49.5, 50.8] (n=173) | 50.0 [49.7, 50.3] (n=523) | 50.3 [50.1, 50.5] (n=2149) |
| `base_q38` | within-pair | 52.9 [48.4, 57.4] (n=155) | 50.5 [46.8, 54.5] (n=173) | 48.8 [46.3, 51.4] (n=523) | 53.2 [51.8, 54.3] (n=2149) |
| `q36_canon_fresh` | single | 74.8 [71.4, 78.3] (n=269) | 74.8 [71.5, 78.0] (n=267) | 83.1 [81.4, 84.8] (n=656) | 90.1 [89.3, 91.1] (n=1808) |
| `q36_canon_fresh` | within-pair | 80.9 [76.8, 85.1] (n=269) | 83.6 [79.6, 87.6] (n=267) | 91.0 [89.0, 93.0] (n=656) | 96.4 [95.6, 97.2] (n=1808) |
| `q36_canon_main@100` | single | 71.7 [68.5, 75.1] (n=269) | 70.5 [67.1, 73.7] (n=267) | 79.6 [77.7, 81.3] (n=656) | 88.1 [87.2, 89.1] (n=1808) |
| `q36_canon_main@100` | within-pair | 80.9 [76.8, 85.4] (n=269) | 78.2 [73.4, 82.8] (n=267) | 90.4 [88.2, 92.4] (n=656) | 95.5 [94.7, 96.3] (n=1808) |
| `q36_canon_main@200` | single | 77.0 [73.5, 80.2] (n=269) | 79.7 [76.6, 82.5] (n=267) | 85.5 [83.8, 87.1] (n=656) | 92.4 [91.6, 93.2] (n=1808) |
| `q36_canon_main@200` | within-pair | 85.0 [80.7, 88.8] (n=269) | 89.3 [86.1, 92.7] (n=267) | 93.0 [91.1, 94.8] (n=656) | 97.1 [96.4, 97.8] (n=1808) |
| `q36_canon_n300` | single | 55.5 [52.8, 58.0] (n=269) | 54.4 [51.8, 57.1] (n=267) | 61.0 [59.1, 62.8] (n=656) | 70.0 [68.8, 71.2] (n=1808) |
| `q36_canon_n300` | within-pair | 61.0 [55.8, 65.7] (n=269) | 60.8 [56.1, 65.8] (n=267) | 70.7 [67.9, 73.5] (n=656) | 84.8 [83.5, 86.0] (n=1808) |
| `q36_canon_n30k` | single | 75.3 [71.9, 79.2] (n=269) | 75.1 [71.4, 78.4] (n=267) | 84.0 [82.3, 85.7] (n=656) | 90.4 [89.5, 91.2] (n=1808) |
| `q36_canon_n30k` | within-pair | 81.8 [77.5, 85.9] (n=269) | 84.0 [79.7, 87.8] (n=267) | 91.3 [89.1, 93.5] (n=656) | 96.2 [95.3, 96.9] (n=1808) |
| `q36_canon_n3k` | single | 65.1 [62.3, 68.4] (n=269) | 63.8 [60.6, 67.3] (n=267) | 72.0 [69.8, 74.1] (n=656) | 81.7 [80.5, 82.8] (n=1808) |
| `q36_canon_n3k` | within-pair | 73.7 [69.1, 78.8] (n=269) | 75.2 [70.5, 79.7] (n=267) | 84.5 [81.9, 87.2] (n=656) | 93.4 [92.3, 94.4] (n=1808) |
| `q38_canon_main@100` | single | 64.9 [60.1, 69.4] (n=155) | 67.8 [63.3, 72.7] (n=173) | 71.9 [69.5, 74.1] (n=523) | 86.3 [85.4, 87.2] (n=2149) |
| `q38_canon_main@100` | within-pair | 75.6 [69.4, 81.6] (n=155) | 73.6 [67.0, 80.4] (n=173) | 80.4 [77.2, 83.5] (n=523) | 94.8 [93.9, 95.6] (n=2149) |

### `q36_canon_fresh`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 90.5 [89.4, 91.5] (n=2392) | 96.4 [95.8, 97.1] (n=2392) | 53.3 [45.6, 61.1] (n=158) | 72.2 [64.9, 79.0] (n=158) |
| 1k-10k | 82.3 [80.5, 84.2] (n=1413) | 93.8 [92.5, 94.9] (n=1413) | 36.2 [31.5, 41.1] (n=341) | 62.7 [58.0, 67.3] (n=341) |
| 10k-50k | 80.2 [77.7, 82.8] (n=885) | 91.8 [90.1, 93.4] (n=885) | 48.1 [42.0, 53.8] (n=242) | 75.2 [70.2, 80.9] (n=242) |
| 50k-150k | 69.9 [65.7, 74.1] (n=389) | 92.1 [89.5, 94.5] (n=389) | 44.6 [37.5, 51.4] (n=146) | 75.1 [68.7, 81.1] (n=146) |
| 150k+ (latest, rarest) | 38.4 [30.5, 46.1] (n=148) | 80.6 [74.2, 86.4] (n=148) | 23.2 [16.1, 31.6] (n=95) | 57.2 [48.6, 66.0] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 82.7 [79.1, 86.1] (n=473) | 95.1 [93.1, 97.0] (n=473) | 45.4 [32.0, 57.2] (n=51) | 81.0 [70.9, 89.5] (n=51) |
| 2k-20k | 79.9 [78.1, 81.8] (n=1740) | 93.0 [92.0, 94.1] (n=1740) | 37.2 [32.3, 41.8] (n=325) | 69.0 [64.4, 73.9] (n=325) |
| 20k-100k | 85.1 [83.7, 86.3] (n=2344) | 94.7 [93.8, 95.6] (n=2344) | 44.1 [39.8, 47.9] (n=472) | 65.3 [61.0, 69.8] (n=472) |
| 100k+ | 88.3 [86.0, 90.9] (n=670) | 94.6 [93.0, 96.1] (n=670) | 44.0 [35.8, 51.2] (n=134) | 74.4 [67.7, 80.8] (n=134) |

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

### `q36_canon_main@200`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 92.1 [91.2, 93.0] (n=2392) | 97.2 [96.6, 97.7] (n=2392) | 58.0 [51.5, 65.0] (n=158) | 78.6 [72.2, 84.8] (n=158) |
| 1k-10k | 85.4 [83.7, 87.1] (n=1413) | 95.2 [94.1, 96.3] (n=1413) | 34.9 [30.0, 39.6] (n=341) | 64.9 [59.9, 69.6] (n=341) |
| 10k-50k | 83.2 [80.9, 85.8] (n=885) | 94.1 [92.5, 95.5] (n=885) | 50.5 [44.9, 56.4] (n=242) | 76.2 [70.4, 81.2] (n=242) |
| 50k-150k | 75.9 [71.7, 79.6] (n=389) | 93.3 [90.8, 95.7] (n=389) | 52.4 [44.6, 60.2] (n=146) | 78.4 [71.9, 84.1] (n=146) |
| 150k+ (latest, rarest) | 54.7 [47.3, 62.3] (n=148) | 86.7 [81.8, 90.9] (n=148) | 36.7 [28.2, 46.1] (n=95) | 68.6 [59.6, 76.7] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 88.1 [84.9, 90.8] (n=473) | 96.9 [95.3, 98.4] (n=473) | 52.0 [37.6, 64.9] (n=51) | 85.9 [76.3, 94.5] (n=51) |
| 2k-20k | 83.5 [81.9, 85.2] (n=1740) | 94.7 [93.7, 95.7] (n=1740) | 41.6 [36.4, 46.9] (n=325) | 73.8 [69.4, 78.5] (n=325) |
| 20k-100k | 87.2 [85.9, 88.5] (n=2344) | 95.7 [94.9, 96.5] (n=2344) | 47.4 [42.8, 51.8] (n=472) | 67.8 [63.6, 71.8] (n=472) |
| 100k+ | 90.6 [88.7, 92.7] (n=670) | 96.2 [94.8, 97.4] (n=670) | 43.9 [37.0, 50.8] (n=134) | 78.9 [72.5, 85.4] (n=134) |

### `q36_canon_n300`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 87.9 [86.7, 89.0] (n=2392) | 78.4 [77.1, 79.7] (n=2392) | 80.0 [74.4, 86.1] (n=158) | 51.1 [44.8, 56.8] (n=158) |
| 1k-10k | 80.1 [78.2, 81.9] (n=1413) | 76.4 [74.6, 78.1] (n=1413) | 77.2 [73.4, 81.4] (n=341) | 52.7 [48.2, 57.5] (n=341) |
| 10k-50k | 76.5 [73.9, 78.9] (n=885) | 76.6 [74.3, 78.9] (n=885) | 80.2 [75.9, 84.7] (n=242) | 58.5 [53.4, 63.6] (n=242) |
| 50k-150k | 72.1 [67.7, 75.9] (n=389) | 85.7 [83.2, 88.2] (n=389) | 68.9 [62.7, 75.3] (n=146) | 69.4 [63.0, 75.5] (n=146) |
| 150k+ (latest, rarest) | 78.2 [72.1, 83.7] (n=148) | 81.5 [76.5, 85.6] (n=148) | 85.6 [78.6, 91.6] (n=95) | 77.5 [71.0, 83.5] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 91.0 [88.7, 93.4] (n=473) | 90.3 [88.1, 92.4] (n=473) | 79.1 [67.6, 88.2] (n=51) | 71.2 [62.1, 80.4] (n=51) |
| 2k-20k | 81.3 [79.7, 82.7] (n=1740) | 79.4 [78.0, 80.9] (n=1740) | 80.6 [76.4, 84.4] (n=325) | 66.6 [62.2, 70.5] (n=325) |
| 20k-100k | 81.2 [79.8, 82.6] (n=2344) | 75.6 [74.3, 77.0] (n=2344) | 75.9 [72.5, 79.4] (n=472) | 52.6 [48.9, 56.4] (n=472) |
| 100k+ | 83.4 [80.7, 85.9] (n=670) | 75.6 [72.9, 78.5] (n=670) | 78.5 [71.4, 84.5] (n=134) | 56.7 [50.0, 63.4] (n=134) |

### `q36_canon_n30k`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 90.9 [89.7, 91.9] (n=2392) | 96.1 [95.4, 96.8] (n=2392) | 47.7 [40.5, 54.9] (n=158) | 73.5 [66.3, 80.5] (n=158) |
| 1k-10k | 83.5 [81.8, 85.3] (n=1413) | 93.6 [92.4, 94.8] (n=1413) | 39.8 [34.9, 45.0] (n=341) | 62.9 [58.1, 67.3] (n=341) |
| 10k-50k | 79.7 [77.5, 82.5] (n=885) | 92.1 [90.3, 93.7] (n=885) | 47.4 [41.4, 53.7] (n=242) | 77.0 [71.3, 82.1] (n=242) |
| 50k-150k | 67.6 [63.6, 71.6] (n=389) | 93.7 [91.3, 95.8] (n=389) | 51.4 [43.2, 58.2] (n=146) | 78.1 [71.6, 84.2] (n=146) |
| 150k+ (latest, rarest) | 42.2 [35.1, 49.6] (n=148) | 81.0 [73.9, 86.7] (n=148) | 31.8 [23.7, 40.3] (n=95) | 58.8 [49.1, 68.2] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 83.4 [79.9, 86.8] (n=473) | 95.8 [94.0, 97.6] (n=473) | 46.4 [32.5, 59.5] (n=51) | 80.7 [70.4, 89.5] (n=51) |
| 2k-20k | 80.3 [78.6, 82.2] (n=1740) | 93.3 [92.1, 94.4] (n=1740) | 41.3 [36.2, 45.6] (n=325) | 70.8 [66.3, 75.6] (n=325) |
| 20k-100k | 85.1 [83.7, 86.4] (n=2344) | 94.3 [93.5, 95.2] (n=2344) | 46.8 [42.3, 50.8] (n=472) | 67.2 [63.1, 71.7] (n=472) |
| 100k+ | 89.1 [86.7, 91.5] (n=670) | 94.5 [92.9, 96.2] (n=670) | 39.1 [31.7, 46.6] (n=134) | 73.4 [66.4, 80.8] (n=134) |

### `q36_canon_n3k`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 92.4 [91.4, 93.4] (n=2392) | 92.2 [91.2, 93.2] (n=2392) | 67.5 [60.5, 73.8] (n=158) | 61.4 [54.3, 68.0] (n=158) |
| 1k-10k | 86.9 [85.2, 88.5] (n=1413) | 88.1 [86.5, 89.7] (n=1413) | 70.2 [65.2, 74.8] (n=341) | 58.2 [53.5, 63.4] (n=341) |
| 10k-50k | 83.6 [81.0, 85.7] (n=885) | 87.8 [85.8, 89.8] (n=885) | 75.3 [70.1, 80.3] (n=242) | 70.0 [64.7, 74.5] (n=242) |
| 50k-150k | 73.0 [68.7, 76.8] (n=389) | 87.3 [84.6, 90.3] (n=389) | 77.5 [71.7, 83.6] (n=146) | 73.3 [66.9, 80.1] (n=146) |
| 150k+ (latest, rarest) | 61.1 [54.5, 68.7] (n=148) | 77.0 [70.9, 82.3] (n=148) | 81.4 [74.2, 88.1] (n=95) | 64.9 [56.1, 73.0] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 85.7 [82.6, 88.7] (n=473) | 93.0 [90.8, 95.1] (n=473) | 75.8 [64.1, 86.3] (n=51) | 77.1 [65.0, 86.9] (n=51) |
| 2k-20k | 84.2 [82.6, 85.8] (n=1740) | 88.4 [87.1, 89.8] (n=1740) | 73.6 [69.0, 77.9] (n=325) | 67.4 [62.2, 72.4] (n=325) |
| 20k-100k | 88.4 [87.1, 89.5] (n=2344) | 89.4 [88.1, 90.5] (n=2344) | 71.5 [67.6, 75.6] (n=472) | 61.6 [57.8, 65.5] (n=472) |
| 100k+ | 90.9 [88.9, 93.3] (n=670) | 91.0 [88.9, 93.0] (n=670) | 77.2 [70.0, 83.5] (n=134) | 62.7 [55.8, 70.3] (n=134) |

### `q36_canon_shuf`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 65.2 [64.1, 66.4] (n=1214) | 49.6 [48.6, 50.6] (n=1214) | 66.2 [63.2, 69.7] (n=158) | 51.6 [48.8, 54.1] (n=158) |
| 1k-10k | 65.5 [63.6, 67.2] (n=569) | 50.1 [48.9, 51.7] (n=569) | 65.6 [63.6, 67.7] (n=341) | 48.3 [46.3, 50.2] (n=341) |
| 10k-50k | 66.1 [63.5, 68.5] (n=301) | 51.2 [49.2, 53.3] (n=301) | 66.3 [63.7, 68.8] (n=242) | 49.2 [47.0, 51.6] (n=242) |
| 50k-150k | 64.8 [61.0, 68.7] (n=114) | 51.9 [48.7, 55.3] (n=114) | 66.3 [63.1, 69.4] (n=146) | 50.2 [47.7, 52.7] (n=146) |
| 150k+ (latest, rarest) | 64.4 [56.3, 72.1] (n=29) | 51.7 [46.0, 58.0] (n=29) | 66.5 [62.1, 71.1] (n=95) | 48.2 [44.8, 51.1] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 62.4 [59.7, 65.4] (n=175) | 50.6 [47.7, 53.2] (n=175) | 68.0 [61.8, 73.9] (n=51) | 52.0 [46.9, 57.0] (n=51) |
| 2k-20k | 65.3 [63.9, 66.6] (n=610) | 50.0 [48.6, 51.3] (n=610) | 64.9 [62.8, 67.2] (n=325) | 49.1 [47.2, 50.9] (n=325) |
| 20k-100k | 65.9 [64.7, 67.2] (n=1050) | 50.0 [48.9, 51.1] (n=1050) | 66.3 [64.6, 67.9] (n=472) | 49.5 [48.0, 51.0] (n=472) |
| 100k+ | 65.3 [63.2, 67.4] (n=392) | 50.4 [48.8, 52.2] (n=392) | 67.3 [64.2, 71.0] (n=134) | 48.3 [45.6, 51.2] (n=134) |

### `q38_canon_main@100`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 84.9 [83.6, 86.4] (n=2318) | 94.8 [94.0, 95.7] (n=2318) | 40.7 [32.9, 48.3] (n=132) | 66.9 [59.0, 74.6] (n=132) |
| 1k-10k | 75.9 [73.7, 77.9] (n=1407) | 91.8 [90.2, 93.2] (n=1407) | 33.4 [28.7, 37.9] (n=284) | 64.0 [59.0, 69.7] (n=284) |
| 10k-50k | 72.1 [69.5, 74.7] (n=939) | 89.6 [87.6, 91.5] (n=939) | 38.2 [32.4, 43.9] (n=289) | 63.1 [58.3, 68.3] (n=289) |
| 50k-150k | 59.3 [55.1, 63.9] (n=402) | 88.8 [85.6, 91.4] (n=402) | 34.4 [26.8, 42.9] (n=128) | 69.0 [61.3, 76.9] (n=128) |
| 150k+ (latest, rarest) | 31.7 [24.7, 38.3] (n=161) | 77.7 [72.0, 84.0] (n=161) | 19.0 [11.7, 28.2] (n=80) | 56.7 [47.1, 65.7] (n=80) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 74.8 [70.8, 78.2] (n=488) | 93.8 [92.0, 95.9] (n=488) | 37.0 [25.0, 49.7] (n=50) | 82.7 [71.7, 92.0] (n=50) |
| 2k-20k | 72.2 [70.1, 74.3] (n=1782) | 91.2 [89.9, 92.5] (n=1782) | 31.2 [26.4, 36.2] (n=294) | 62.0 [56.5, 67.0] (n=294) |
| 20k-100k | 78.6 [77.0, 80.3] (n=2304) | 92.0 [90.9, 93.1] (n=2304) | 36.4 [32.4, 40.6] (n=447) | 64.0 [60.0, 68.3] (n=447) |
| 100k+ | 82.9 [80.1, 85.6] (n=653) | 93.5 [91.6, 95.3] (n=653) | 37.2 [28.9, 45.3] (n=122) | 62.7 [54.6, 71.1] (n=122) |

### `q38_canon_main@200`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 90.7 [89.1, 92.3] (n=1214) | 97.4 [96.5, 98.3] (n=1214) | 38.1 [30.6, 46.0] (n=132) | 71.0 [63.4, 78.0] (n=132) |
| 1k-10k | 80.5 [77.3, 83.8] (n=569) | 95.2 [93.5, 96.7] (n=569) | 28.8 [23.7, 34.0] (n=284) | 69.8 [64.6, 75.1] (n=284) |
| 10k-50k | 79.4 [75.1, 83.6] (n=301) | 94.1 [91.5, 96.4] (n=301) | 25.7 [20.7, 30.8] (n=289) | 67.5 [62.7, 72.6] (n=289) |
| 50k-150k | 78.2 [70.3, 85.6] (n=114) | 93.9 [89.5, 97.7] (n=114) | 24.9 [18.0, 33.4] (n=128) | 69.0 [61.5, 77.3] (n=128) |
| 150k+ (latest, rarest) | 58.6 [42.5, 75.9] (n=29) | 90.8 [79.3, 100.0] (n=29) | 9.6 [3.8, 15.4] (n=80) | 52.7 [42.5, 63.4] (n=80) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 89.2 [84.8, 93.3] (n=175) | 96.6 [93.7, 98.9] (n=175) | 29.3 [16.3, 41.3] (n=50) | 83.3 [73.0, 92.0] (n=50) |
| 2k-20k | 80.4 [77.5, 83.3] (n=610) | 95.4 [93.9, 97.0] (n=610) | 23.3 [18.9, 27.8] (n=294) | 62.2 [56.9, 67.4] (n=294) |
| 20k-100k | 86.2 [84.2, 88.1] (n=1050) | 96.1 [94.9, 97.2] (n=1050) | 28.4 [24.5, 32.6] (n=447) | 68.7 [65.0, 72.6] (n=447) |
| 100k+ | 89.8 [87.0, 92.7] (n=392) | 97.0 [95.2, 98.6] (n=392) | 29.5 [21.4, 37.1] (n=122) | 70.6 [63.0, 78.4] (n=122) |

### Learning curves (dev sets, scored at every saved step)

Canonicality runs: accuracy on 100 held-out synthetic strings per kind and 200 natural dev spans (from E2 TRAIN conversations, never trained on unless stated), mean of user and assistant placement. `train acc` = share of training examples in the last 20 steps with P(correct answer) > 0.5.

| run | step | sequences seen | train loss | train acc | random | shift | plausible | natural (dev) | natural, within-pair |
|---|---|---|---|---|---|---|---|---|---|
| `q36_canon_fresh` | 50 | 25,600 | 0.524 | 70.7 | 91.2 | 66.8 | 67.5 | 49.8 | 51.7 |
| `q36_canon_fresh` | 100 | 51,200 | 0.269 | 87.8 | 93.2 | 82.5 | 84.0 | 54.2 | 61.1 |
| `q36_canon_fresh` | 200 | 102,400 | 0.190 | 91.9 | 93.2 | 85.5 | 87.0 | 59.2 | 66.3 |
| `q36_canon_lr1e3` | 50 | 25,600 | 0.695 | 34.5 | 50.5 | 44.2 | 43.0 | 41.1 | 50.6 |
| `q36_canon_main` | 50 | 25,600 | 0.518 | 71.6 | 92.0 | 69.8 | 71.8 | 50.9 | 52.4 |
| `q36_canon_main` | 100 | 51,200 | 0.254 | 88.7 | 93.2 | 85.0 | 86.0 | 56.9 | 61.9 |
| `q36_canon_main` | 200 | 102,400 | 0.175 | 92.7 | 95.0 | 88.0 | 89.5 | 61.6 | 73.1 |
| `q36_canon_n300` | 50 | 25,600 | 0.057 | 98.5 | 75.5 | 60.5 | 64.8 | 52.5 | 51.2 |
| `q36_canon_n300` | 100 | 51,200 | 0.001 | 100.0 | 73.8 | 61.5 | 67.2 | 51.8 | 54.8 |
| `q36_canon_n300` | 200 | 102,400 | 0.000 | 100.0 | 74.0 | 61.5 | 67.2 | 52.3 | 56.2 |
| `q36_canon_n30k` | 50 | 25,600 | 0.501 | 73.8 | 94.0 | 70.5 | 76.0 | 50.9 | 56.1 |
| `q36_canon_n30k` | 100 | 51,200 | 0.262 | 88.1 | 95.0 | 83.0 | 84.2 | 55.5 | 59.0 |
| `q36_canon_n30k` | 200 | 102,400 | 0.152 | 93.8 | 93.2 | 86.8 | 87.0 | 60.7 | 65.0 |
| `q36_canon_n3k` | 50 | 25,600 | 0.500 | 73.8 | 89.5 | 67.0 | 71.2 | 50.8 | 56.2 |
| `q36_canon_n3k` | 100 | 51,200 | 0.110 | 96.6 | 83.5 | 73.8 | 76.0 | 53.0 | 54.4 |
| `q36_canon_n3k` | 200 | 102,400 | 0.009 | 99.7 | 80.5 | 73.2 | 76.2 | 54.2 | 54.6 |
| `q36_canon_plusml` | 50 | 25,600 | 0.516 | 72.1 | 88.0 | 67.6 | 71.1 | 53.7 | 52.5 |
| `q36_canon_plusml` | 100 | 51,200 | 0.284 | 87.4 | 94.8 | 83.4 | 83.8 | 55.8 | 61.6 |
| `q36_canon_plusnat` | 50 | 25,600 | 0.663 | 49.4 | 78.2 | 56.5 | 59.8 | 46.5 | 59.5 |
| `q36_canon_plusnat` | 100 | 51,200 | 0.303 | 86.2 | 92.0 | 82.7 | 85.2 | 67.4 | 74.9 |
| `q36_canon_plusnat` | 200 | 102,400 | 0.138 | 94.8 | 97.0 | 86.2 | 87.5 | 73.2 | 83.0 |
| `q36_canon_plusnat` | 300 | 153,600 | 0.117 | 95.1 | 97.0 | 89.2 | 92.0 | 78.1 | 85.5 |
| `q36_canon_plusnat2` | 50 | 25,600 | 0.604 | 62.3 | 80.5 | 65.5 | 68.1 | 54.9 | 59.0 |
| `q36_canon_plusnat2` | 100 | 51,200 | 0.373 | 81.2 | 95.6 | 81.6 | 83.4 | 60.1 | 70.5 |
| `q36_canon_shuf` | 100 | 12,800 | 0.699 | 40.0 | 35.5 | 35.2 | 34.2 | 35.8 | 50.5 |
| `q36_canon_shuf` | 200 | 25,600 | 0.694 | 33.3 | 35.8 | 34.0 | 36.0 | 36.9 | 53.2 |
| `q36_mem50` | 100 | 10,000 | 0.001 | 100.0 | 53.5 | 49.8 | 49.8 | 51.8 | 56.0 |
| `q36_mixc_from_canon200` | 50 | 12,800 | 0.327 | 83.5 | 95.8 | 85.8 | 91.8 | 77.1 | 88.5 |
| `q36_mixc_scratch` | 50 | 12,800 | 0.692 | 27.1 | 64.0 | 53.8 | 56.5 | 50.9 | 47.5 |
| `q36_natonly` | 50 | 12,800 | 0.697 | 32.4 | 21.0 | 21.3 | 19.8 | 23.0 | 52.1 |
| `q36_natonly` | 100 | 25,600 | 0.662 | 51.9 | 57.5 | 48.3 | 49.8 | 61.1 | 67.8 |
| `q36_natonly` | 200 | 51,200 | 0.036 | 99.1 | 71.5 | 53.0 | 58.7 | 70.4 | 74.5 |
| `q38_canon_main` | 50 | 25,600 | 0.554 | 68.2 | 83.5 | 66.8 | 69.0 | 55.9 | 61.9 |
| `q38_canon_main` | 100 | 51,200 | 0.255 | 89.2 | 95.0 | 84.2 | 84.7 | 59.2 | 66.9 |
| `q38_canon_main` | 200 | 102,400 | 0.175 | 92.7 | 98.2 | 89.2 | 89.2 | 59.4 | 69.6 |
| `q38_canon_plusnat` | 50 | 25,600 | 0.588 | 65.6 | 82.5 | 68.2 | 70.5 | 60.0 | 72.9 |
| `q38_canon_plusnat` | 100 | 51,200 | 0.321 | 85.6 | 93.0 | 84.0 | 83.0 | 67.6 | 79.5 |
| `smoke` | 3 | 384 | 0.852 | 45.1 | 48.8 | 50.0 | 48.8 | 50.0 | 53.8 |
| `smoke` | 6 | 768 | 0.780 | 46.5 | 46.2 | 43.8 | 46.2 | 43.1 | 50.6 |

Runs trained on whole E2 conversations (task `e2`: only those; task `mix`: half isolated canonicality pairs, half conversation pairs; wording per run in `checkpoints.json`): 200 divergent validation pairs (`nat_val`) and 200 identical pairs. Within-pair = the native side gets the higher "live" score (ties count half; identical pairs give exactly 50 by construction). Single-context accuracy is shown only where exact logit ties were counted as half (runs started after that fix).

| run | step | train loss on conversation pairs (last 20 steps; ln 2 = 0.693) | train accuracy on conversation pairs | divergent val pairs: within-pair | divergent: single-context accuracy | identical pairs: within-pair |
|---|---|---|---|---|---|---|
| `q36_e2_from_canon100` | 50 | 0.696 | 17.4 | 50.3 | 50.1 | 50.0 |
| `q36_e2_from_canon100` | 100 | 0.694 | - | 46.2 | 49.8 | 50.0 |
| `q36_e2_from_canon100` | 150 | 0.692 | - | 52.0 | 50.6 | 50.0 |
| `q36_e2_scratch` | 50 | 0.695 | 13.8 | 46.8 | - | 50.0 |
| `q36_e2_scratch` | 100 | 0.696 | 32.7 | 52.5 | - | 50.0 |
| `q36_e2_scratch` | 150 | 0.694 | 30.0 | 55.8 | - | 50.0 |
| `q36_e2c_from_canon100` | 50 | 0.695 | 28.6 | 47.5 | 49.2 | 50.0 |
| `q36_e2c_from_canon100` | 100 | 0.694 | 30.2 | 51.7 | 50.9 | 50.0 |
| `q36_e2c_scratch` | 50 | 0.694 | 18.6 | 49.8 | 49.9 | 50.0 |
| `q36_e2c_scratch` | 100 | 0.695 | 35.4 | 47.2 | 51.0 | 50.0 |
| `q36_mixc_from_canon200` | 50 | 0.520 | 71.9 | 84.7 | 73.1 | 50.0 |
| `q36_mixc_scratch` | 50 | 0.696 | 19.5 | 46.2 | 48.2 | 50.0 |
| `q38_e2_scratch` | 50 | 0.696 | 11.3 | 51.0 | - | 50.0 |
| `q38_e2_scratch` | 100 | 0.695 | 29.1 | 51.0 | - | 50.0 |

### Arm 2: E2 natural live-vs-replay TEST conversations

`E2 wording`: E2's live/replay questions (2 training + 1 held-out wording per conversation). `canonicality wording`: this experiment's question asked about every reply in the conversation (native ids should be called non-canonical, replay ids canonical). Accuracy on single contexts, % [95% CI over conversations]; within-pair = the native context gets the higher live / non-canonical score. The last three columns are the share of contexts called live / non-canonical: a usable detector flags the native side of divergent conversations and neither replays nor conversations that never diverged.

| detector | question | divergent pairs | ... within-pair | native more tokens | equal | native fewer | identical pairs (must be 50) | flagged: native side | flagged: replay side | flagged: identical conversations |
|---|---|---|---|---|---|---|---|---|---|---|
| `base_q36` | E2 wording | 50.0 [49.8, 50.2] (n=1198) | 51.2 [49.6, 52.8] | 50.1 [49.7, 50.4] (n=503) | 50.0 [49.7, 50.3] (n=522) | 50.0 [49.4, 50.6] (n=173) | 50.0 [50.0, 50.0] (n=500) | 91.2 | 91.1 | 91.0 |
| `base_q36` | canonicality wording | 49.8 [49.5, 50.2] (n=1198) | 50.8 [49.5, 52.3] | 49.8 [49.3, 50.4] (n=503) | 49.7 [49.1, 50.2] (n=522) | 50.3 [49.3, 51.3] (n=173) | 50.0 [50.0, 50.0] (n=500) | 46.4 | 46.8 | 44.8 |
| `q36_canon_main@100` | E2 wording | 49.4 [49.1, 49.6] (n=1198) | 45.4 [43.8, 46.9] | 49.3 [48.9, 49.7] (n=503) | 49.3 [48.9, 49.8] (n=522) | 49.7 [49.3, 50.2] (n=173) | - | 78.6 | 79.8 | - |
| `q36_canon_main@100` | canonicality wording | 52.3 [51.7, 53.0] (n=1198) | 62.0 [59.7, 64.2] | 52.3 [51.4, 53.2] (n=503) | 52.8 [51.6, 54.0] (n=522) | 51.0 [49.6, 52.4] (n=173) | - | 16.2 | 11.6 | - |
| `q36_canon_main@200` | E2 wording | 47.9 [47.5, 48.3] (n=1198) | 40.6 [39.0, 42.2] | 47.5 [46.9, 48.2] (n=503) | 48.1 [47.5, 48.8] (n=522) | 48.6 [47.5, 49.6] (n=173) | - | 73.0 | 77.1 | - |
| `q36_canon_main@200` | canonicality wording | 56.8 [55.7, 57.9] (n=1198) | 67.5 [65.1, 69.9] | 57.8 [56.2, 59.4] (n=503) | 56.0 [54.3, 57.7] (n=522) | 56.2 [53.7, 58.6] (n=173) | - | 30.6 | 17.1 | - |
| `q36_canon_plusnat` | canonicality wording | 57.6 [56.4, 58.8] (n=1198) | 69.7 [67.1, 71.8] | 58.9 [57.1, 60.8] (n=503) | 57.2 [55.4, 58.9] (n=522) | 54.8 [52.1, 57.5] (n=173) | - | 59.6 | 44.5 | - |
| `q36_e2_from_canon100` | E2 wording | 49.9 [49.4, 50.4] (n=1198) | 50.3 [49.0, 51.2] | 50.0 [49.3, 50.8] (n=503) | 50.1 [49.4, 50.8] (n=522) | 49.3 [48.0, 50.6] (n=173) | - | 49.5 | 49.6 | - |
| `q36_e2_from_canon100` | canonicality wording | 49.8 [49.3, 50.3] (n=1198) | 48.7 [47.6, 49.7] | 49.7 [48.9, 50.4] (n=503) | 49.6 [48.8, 50.4] (n=522) | 50.8 [49.4, 52.1] (n=173) | - | 63.7 | 64.1 | - |
| `q36_e2_scratch` | E2 wording | 49.9 [49.4, 50.4] (n=1198) | 49.4 [48.1, 50.6] | 49.7 [48.9, 50.5] (n=503) | 49.9 [49.1, 50.7] (n=522) | 50.5 [49.2, 51.7] (n=173) | - | 51.0 | 51.2 | - |
| `q36_e2_scratch` | canonicality wording | 50.1 [49.7, 50.5] (n=1198) | 50.9 [49.5, 52.0] | 49.9 [49.3, 50.5] (n=503) | 50.1 [49.5, 50.7] (n=522) | 50.7 [49.8, 51.8] (n=173) | - | 50.6 | 50.4 | - |
| `q36_mixc_from_canon200@50` | canonicality wording | 66.9 [65.3, 68.4] (n=1198) | 73.8 [71.4, 76.1] | 69.5 [67.1, 71.7] (n=503) | 65.6 [63.3, 67.8] (n=522) | 62.9 [59.2, 66.9] (n=173) | - | 63.2 | 29.4 | - |
| `q38_canon_main@100` | E2 wording | 49.7 [49.4, 49.9] (n=1072) | 49.2 [47.6, 51.0] | 49.3 [49.0, 49.6] (n=444) | 49.8 [49.5, 50.1] (n=469) | 50.3 [49.6, 51.1] (n=159) | - | 87.2 | 87.8 | - |
| `q38_canon_main@100` | canonicality wording | 51.3 [50.7, 51.9] (n=1072) | 55.5 [53.0, 58.0] | 52.9 [51.9, 54.0] (n=444) | 50.4 [49.6, 51.2] (n=469) | 49.8 [47.7, 51.8] (n=159) | - | 13.9 | 11.3 | - |

Natural divergent test conversations, canonicality wording, by task family of the divergent turn (held-out families = rot13, portmanteau and a third of the ordinary families never appear in E2's training conversations) and by tokens between the last divergent token and the end of the conversation:

| detector | families seen in E2 training conversations | held-out families | distance 0-15 | 16-63 | 64-127 | 128+ |
|---|---|---|---|---|---|---|
| `q36_canon_main@100` | 52.2 [51.4, 53.2] (n=831) | 52.0 [51.0, 53.2] (n=316) | 54.5 [52.4, 56.5] (n=271) | 51.7 [50.2, 53.2] (n=235) | 52.4 [51.3, 53.6] (n=343) | 51.0 [50.2, 51.8] (n=349) |
| `q36_canon_main@200` | 56.9 [55.6, 58.4] (n=831) | 55.6 [53.9, 57.5] (n=316) | 58.1 [55.9, 60.8] (n=271) | 57.6 [55.0, 60.1] (n=235) | 57.0 [55.1, 59.0] (n=343) | 54.8 [53.4, 56.4] (n=349) |
| `q36_canon_plusnat` | 58.1 [56.8, 59.6] (n=831) | 55.9 [53.7, 58.3] (n=316) | 58.2 [55.8, 60.9] (n=271) | 58.1 [55.7, 60.7] (n=235) | 58.1 [56.2, 60.4] (n=343) | 56.3 [54.1, 58.4] (n=349) |
| `q36_mixc_from_canon200@50` | 68.0 [66.2, 69.8] (n=831) | 63.8 [61.0, 66.9] (n=316) | 67.8 [64.9, 70.8] (n=271) | 67.2 [63.4, 70.5] (n=235) | 67.2 [64.3, 70.0] (n=343) | 65.6 [62.9, 68.3] (n=349) |
| `q38_canon_main@100` | 51.5 [50.7, 52.3] (n=727) | 51.0 [50.2, 51.9] (n=303) | 50.9 [49.7, 52.2] (n=236) | 49.9 [48.9, 50.9] (n=226) | 52.0 [50.8, 53.3] (n=306) | 52.0 [50.9, 53.2] (n=304) |

### Memorisation runs (training-set accuracy over steps)

| run | steps 1-20 | 41-60 | 91-110 | 191-210 | 291-310 | last 20 | final loss |
|---|---|---|---|---|---|---|---|
| `q36_mem50` (108 steps so far) | 48.3 | 99.1 | 99.6 | - | - | 99.6 | 0.0284 |

