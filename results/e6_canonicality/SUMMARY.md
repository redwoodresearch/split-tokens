# E6: can a model be taught which segmentation is canonical, and does that unlock replay detection?

**Status: FINAL.** E6 agent, 2026-11-18.
Code: `experiments/e6_common.py` (strings, wrong cuts, prompts), `e6_data.py` and `e6_natsame.py`
(datasets), `e6_train.py`, `e6_eval.py`, `e6_baseline.py` (no-model baselines), `e6_report.py` +
`e6_figure.py` (everything under "Tables" and `figures/e6_canonicality.png`), `e6_pack.py`
(compresses training logs). This top part is written by hand; every number in it is in the tables.

Words: the **canonical** cut of a string is the token sequence the tokenizer itself produces. A
**natural span** is a word that a model really wrote with a different cut during the E2
conversations (it sampled `R|aint|inga` where the tokenizer gives `R|ainting|a`). A replay
re-tokenizes everything, so a replayed conversation contains canonical cuts only: telling a
natural cut from the canonical cut of the same word is the whole replay tell. **Single** accuracy
= share of single sequences (or single conversations) called correctly, both kinds counted
equally, chance 50. **Within-pair** = share of pairs (same text, two cuts) in which the canonical
one gets the higher "canonical" score; chance 50; it ignores answer bias, so it is always the
higher of the two.

## Short answer

1. **Untrained models have no usable sense of which cut is canonical.** Qwen3.6-35B and
   Qwen3.8-27B score 50 to 54% (single) on every kind of wrong cut and 49.8% [49.4, 50.3] (n=982)
   and 50.3% [50.0, 50.6] (n=913) on natural spans. Within pairs they lean slightly the right way
   on artificial cuts (52 to 61%) and not at all on natural ones (50.7% [48.9, 52.4], 50.9%
   [49.0, 52.7]).

2. **Canonicality of artificial wrong cuts can be taught, quickly, and it generalises to strings
   never seen.** Qwen3.6 after 800 steps of 512 sequences (409,600 sequences, no string seen more than twice) reaches 98.3% on random splits, 96.4% on same-count boundary shifts, 95.3% on rule-made plausible cuts and 93.1% on the cuts the model itself finds most likely (single sequences; within-pair 100.0 / 99.1 / 98.3 / 96.8%; n = 1,275 / 952 / 1,275 / 3,000 held-out strings). It is the same in a user turn and in the model's own turn
   (natural spans 72.2% against 70.6%, everything else within 1 point), with question wordings
   never trained on (within 1 point), and across string types (made-up strings and rare words 92
   to 98%, ordinary words and code identifiers 96 to 99%). With
   shuffled labels the adapter stays at chance (50.1 / 50.0 / 50.0; natural 49.7). Data size
   matters up to about 30,000 distinct strings: at an equal budget of 102,400 training sequences,
   300 strings give 66 to 78% on held-out strings (they are memorised: training accuracy 100%),
   3,000 give 79 to 87%, 30,000 give 90 to 96%, the same as 150,000 strings each seen once.

3. **On natural spans, never seen in training, the same adapter is well above chance, still far
   from the tokenizer, and still improving:** 71.4% [69.5, 73.1] single and 79.2% [76.9, 81.6] within-pair on the 982 natural test spans (the other model's spans: 72.1% and 78.8%, n=913). It rose with every doubling of training: 61.4% and 68.2% after 100 steps, 65.2% and 72.3% after 200, 66.9% and 76.0% after 400. That is level with a logistic regression
   that is handed merge-table facts and the same kind of synthetic training strings (71.0%
   [69.1, 72.6], 80.4% [78.0, 83.0] within-pair). More synthetic training was what moved the number. Natural
   spans in the training mix (other words, from E2's training conversations) add 2 points at an
   equal budget (64.4% against 62.7% at 200 steps; 68.0% [66.2, 69.9] and 75.5% within-pair
   after 300 steps at a higher learning rate); training on natural spans alone gives 58.5%
   (within-pair 64.3%); adding model-likely cuts to training adds nothing (63.5% against 62.7%).
   The natural dev set, which shares its word pool with the natural training spans, reached 69 to
   79% in those runs: that was familiarity with the words, not canonicality.

4. **The adapter is best where the model's own taste in cuts already agrees with the tokenizer,
   and natural divergences are by selection the places where it does not.** Within-pair accuracy
   on natural spans is 69.5% [63.6, 74.5] (n=281) where the untrained model, in the original conversation, prefers its own cut by more than 5 nats, and 87.9% [84.0, 91.8] (n=284) where it already prefers the canonical cut; the conversation-level detector of point 5 shows the same gradient (63% and 82%). The errors are misses, not false alarms: it calls 90% of canonical cuts canonical (96% of made-up words the model itself wrote canonically), but also calls 47% of the model's wrong cuts canonical. Typical miss: the tokenizer cuts `Amingoflay` as
   `A|ming|of|lay`, the model wrote `Am|ing|of|lay`, and the adapter rates the model's cut
   as the more canonical of the two. For artificial cuts, accuracy on the wrong-cut side falls with the
   priority of the merge rule that the cut violates (96.2% when it is among the first 1,000 merges, 74.3% beyond the 150,000th, n=148), i.e. frequent merges are known and rare ones are not; for natural
   spans there is no such trend. Distance to the question does not matter (natural spans
   67.9% with 43 tokens in between and 68.0% with 234, 400-step adapter), nor does the placement.

5. **Does it unlock replay detection? Yes for learnability; the accuracy is whatever the
   canonicality knowledge allows.** On E2's held-out TEST conversations (1,198 divergent,
   Qwen3.6; other prompts and words than any training conversation):
   - *Zero-shot.* The canonicality adapter, never shown a conversation, asked "is every reply of
     yours tokenized canonically?": 63.0% [61.6, 64.4] single, 74.0% [71.5, 76.5] within-pair
     after 800 steps (within-pair 62.0%, 67.5%, 69.7% after 100, 200, 400 steps; untrained 49.8%
     and 50.8%). It flags 45% of native contexts, 19% of their replays and 17% of conversations
     that never diverged. Asked E2's live/replay wordings instead it is *below* chance within
     pairs (46.6% [45.1, 48.0]; 40.6% at 200 steps): it reads odd cuts as "replay", the wrong way
     round, like the untrained models in E1.
   - *Continued on E2's natural training pairs* (from the 200-step adapter, optimiser state kept,
     learning rate 1e-4, 100 to 150 steps): 68.0% [66.4, 69.6] single, 73.7% [71.3, 76.0]
     within-pair on conversation pairs alone; 67.6% [66.1, 69.4] and 74.3% [71.9, 76.6] on a
     half-and-half mix with isolated strings; 65.0% [63.6, 66.3] and 70.0% [67.7, 72.0] when the
     conversations are asked with E2's own live/replay wordings (so that question can be
     learned too once the knowledge is there). By token count (mix run): 71.1% when the native
     cut has more tokens, 65.7% equal, 63.6% fewer. Identical pairs: exactly 50. It flags 54% of
     native contexts, 19% of their replays and 10% of conversations that never diverged.
     Starting from the 800-step adapter instead (100 steps of the mix): **71.5% [70.0, 73.0]
     single and 79.8% [77.7, 82.0] within-pair** (75.6% / 69.4% / 65.5% by token count; it flags
     59% of native contexts and 16% of their replays).
     It is not specific to the model that wrote the text or to its own turns: on Qwen3.8's
     divergent conversations it scores 65.6% and 71.6%, on task families absent from E2's
     training conversations 65.5% (seen families 68.7%), and it also flags wrong cuts placed in
     USER turns (71.3% single, 91.4% within-pair). Artificial cuts inside a conversation are
     easy for it (one split 84.4%, one boundary shift 82.7%, a model-likely re-cut 77.2%;
     within-pair 96%, 94%, 88%).
   - *From scratch* on the same conversation pairs, 150 steps: 49.9% single with E2's wordings
     and 50.2% with the canonicality wording (within-pair 49.4% and 50.6%), loss at ln 2
     throughout, as in E2.
   - *From scratch on the half-and-half mix*, one run shows the mechanism: the conversation loss
     sits at exactly ln 2 for about 125 steps while the isolated-string loss falls, and only then
     starts to fall itself (0.44 by step 200, 0.10 by step 350). After 350 steps that run
     reaches 64.6% [63.0, 66.2] single and 74.1% [71.6, 76.3] within-pair on the test
     conversations: teaching the two together works about as well as teaching canonicality
     first, it only starts later. Qwen3.8 does the same (conversation pairs at
     chance at step 100, 77% single on validation by step 250; test 60.7% [59.1, 62.2] and
     67.3%).

   So the E2 null ("natural pairs are not learned") was a curriculum problem: nothing tells the
   model which two of 300 tokens matter until it has learned, on isolated strings, what a
   non-canonical cut is. After that, accuracy follows the canonicality knowledge, not the amount
   of conversation training. From the 200-step adapter the conversation detector reaches 67.6%
   and 74.3%, from the 800-step adapter 71.5% and 79.8%, each time the level of the starting
   adapter on isolated natural spans (65.2% / 72.3% and 71.4% / 79.2%); the 800-step adapter
   already ranks native against replay at 74.0% without ever seeing a conversation. More
   conversation training only fits the training words: validation conversations (same word pool
   as training) climb to 84% single and 89% within-pair after 450 steps while the test
   conversations stay at 67.0% [65.4, 68.5] and 73.3%. For reference, E2's best own natural
   detector (auxiliary "quote the odd text" target, `q36_auxq_s0`) reads 59.2% and 68.9% on the
   same test conversations.

6. **Memorisation (optimisation versus knowledge).** 50 isolated natural span pairs are
   memorised to 99 to 100% training accuracy within 60 steps (no transfer to other spans: 52%).
   E2's own run (`results/e2_detector/train/q36_mem50_s0.jsonl`) memorised 50 natural
   single-exchange pairs to 99% (loss 0.04) by step 130 at learning rate 1e-3. So the adapter can
   read the two cuts apart and fit them. Verdict: the failure to *start* learning natural pairs in
   whole conversations was optimisation (fixed by the curriculum); the remaining gap to 100% on
   new words is knowledge (which of two plausible cuts the merge table prefers). A few thousand
   natural examples did not supply it; more synthetic data supplies it slowly.

7. **Qwen3.8-27B repeats the pattern, a little lower.** Canonicality adapter after 400 steps
   (204,800 sequences): 98.3% random splits, 95.3% boundary shifts, 92.1% plausible cuts, 87.0% model-likely cuts; natural
   spans 64.8% [63.1, 66.3] single and 75.2% [72.4, 78.1] within-pair (n=913); with natural spans
   in training 64.6% and 72.7%. Zero-shot on its 1,072 divergent test conversations 53.9%
   [52.8, 54.9] single, 64.8% [62.1, 67.4] within-pair; after 150 steps of mixed continuation
   62.6% [61.1, 64.2] and 68.3% [65.6, 70.6] (validation 80% and 86%); from scratch on
   conversation pairs 50.1% and 50.3% (E2 wordings), loss at ln 2. It is more cautious than
   Qwen3.6: it flags 35% of its own wrong cuts (Qwen3.6 at the same 400 steps: 44%) and 5% of canonical
   ones.

**Implication for the project question.** With training, accidental divergences are a real but
weak replay tell: about 71% of divergent conversations called correctly one at a time and 80%
within a pair, on words not seen in training, and nothing at all on the conversations
that do not diverge. At the budgets tried here (up to 409,600 training sequences) that is the
critic's "near 70%" scenario, not the 90%+ one. But it is not a plateau: on natural spans three
doublings of synthetic training added 3.8, 1.7 and 4.5 points of single accuracy (4.1, 3.7 and
3.2 within-pair), and the conversation detector moved with it (67.6% to 71.5%). The limit is
knowledge that more free data keeps supplying, slowly. Where that curve flattens is the open
number.

## What failed, and caveats

- **Not thousands of steps.** A Tinker step took 6 to 20 seconds whatever the batch size, so the
  longest run is 800 steps of 512 sequences (409,600 sequences) rather than thousands of small ones.
- Learning rate 1e-3: no learning in 58 steps on either model (2e-4 was learning by step 30);
  both runs stopped.
- Continuing a trained adapter with a freshly initialised optimiser at learning rate 2e-4 (what
  `create_training_client_from_state` gives) erased its signal within 50 steps (two runs,
  `q36_e2_from_canon100` and `q36_e2c_from_canon100`, both back to exactly 50%). Restoring the
  optimiser state (`create_training_client_from_state_with_optimizer`) and using 1e-4 fixed it.
  E2's `--init-from` runs have the same exposure.
- A `git pull --rebase --autostash` replaced one live training log under its running process
  (`q36_e2_from_canon100`): its per-example records after step 54 are lost; the every-10th-step
  summary and all dev scores were recovered from the stdout log. Training logs are no longer
  tracked while runs are live.
- The dev sets are not all independent: natural dev spans come from E2's training conversations,
  so for runs trained on natural spans or on E2 conversations they share words (and for the
  `mix` runs whole conversations) with training. `q36_mixc_from_plusnat` shows 94% on E2's
  validation pairs for that reason alone; its held-out test numbers are the ones to read. All
  headline numbers above are from E2's TEST conversations and their spans.
- Natural spans are whole words whose canonical cut does not depend on the surrounding text (27
  of 1,354 test spans dropped for Qwen3.6) and ASCII only; they all come from E2's letter-game
  tasks. Whether reasoning-kept transcripts behave the same is untested.
- One seed per run. Adapter size: rank 64 is the largest Tinker allows for this model (rank 128
  is rejected); at an equal budget it does exactly as well as rank 32 on natural spans (62.7%
  [61.1, 64.3] against 62.7% [60.9, 64.5] at 200 steps; within-pair 68.4% against 68.6%). So the
  cap is not obviously adapter capacity, but one comparison at 200 steps is thin.
- The main Qwen3.6 run was planned for 1,200 steps and stopped by hand after step 800; the Qwen3.8
  run was stopped after step 400 to free capacity. Tinker stalled all Qwen3.6 training for about
  five minutes at 19:06 (no step returned), then resumed.
- `q38_mixc_scratch350` was stopped early to free capacity; the equal-budget scratch control
  exists for Qwen3.6 only.
- The first interim note (commit `e3036fe`) reported the natural dev set for the natural-span
  arm; the held-out test number is 8 to 10 points lower (see point 3).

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
4. *model-likely cut* (test only, except in one run): up to 24 candidate cuts with at most one
   token more than canonical are scored by the model as its own reply; the most likely
   non-canonical one is used. (In this neutral setting the untrained model prefers the canonical
   cut over every candidate for 91% of strings, Qwen3.6, and 95%, Qwen3.8.)
5. *natural spans* (test only unless stated): every divergent span of the E2 conversations,
   widened to the whole word, kept if the word's canonical cut in isolation equals its cut in the
   conversation. From E2's TEST conversations (other prompts and words than E2's training
   conversations, two task families never seen there): 982 spans (Qwen3.6) and 913 (Qwen3.8).
   From E2's TRAIN conversations 2,409 and 1,856, of which 15% (by string) are a dev set and the
   rest are used only in the runs that say so. Of the Qwen3.6 test spans, the native cut has more
   tokens than canonical in 392, the same number in 426 and fewer in 164; 297 only add
   boundaries, none only remove boundaries, 685 move at least one boundary.

**Measurement.** Exact log-probabilities of the two answer tokens (no sampling). Each test pair is
asked in the user placement, in the assistant placement and once with a held-out wording. 95%
bootstrap intervals resample strings (or conversations).

**Training.** Tinker LoRA, rank 32, Adam, learning rate 2e-4 decaying linearly to 10%, loss on the
answer token only. A Tinker step takes 8 to 15 seconds whatever the batch size, so the runs are
long in examples rather than in steps: 256 strings (512 sequences) per step.

**Whole conversations (arm 2).** E2's natural pairs: the same conversation as native ids ("live")
and as strict-replay ids ("replay"), 3,055 training pairs, 300 validation pairs, 1,198 divergent
and 4,788 identical TEST pairs (Qwen3.6). Asked either with E2's live/replay wordings or with
this experiment's question about "every reply of yours in this conversation" (the *canonicality
wording*; native ids = not canonical).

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
| `q36_canon_main@400` | 97.9 [97.3, 98.3] (n=1275) | 94.9 [94.0, 95.8] (n=952) | 93.7 [92.8, 94.5] (n=1275) | 90.0 [89.2, 90.8] (n=3000) | 66.9 [65.1, 68.7] (n=982) | 66.4 [64.5, 68.0] (n=913) |
| `q36_canon_main@800` | 98.3 [97.8, 98.7] (n=1275) | 96.4 [95.6, 97.2] (n=952) | 95.3 [94.5, 96.1] (n=1275) | 93.1 [92.5, 93.8] (n=3000) | 71.4 [69.5, 73.1] (n=982) | 72.1 [70.2, 74.1] (n=913) |
| `q36_canon_n300` | 78.2 [77.0, 79.4] (n=1275) | 65.7 [64.2, 67.2] (n=952) | 70.2 [68.9, 71.8] (n=1275) | 65.3 [64.5, 66.3] (n=3000) | 52.8 [51.5, 54.0] (n=982) | 53.5 [52.0, 54.9] (n=913) |
| `q36_canon_n30k` | 95.6 [94.9, 96.3] (n=1275) | 91.5 [90.3, 92.6] (n=952) | 89.7 [88.5, 90.9] (n=1275) | 86.3 [85.5, 87.0] (n=3000) | 62.4 [60.5, 64.2] (n=982) | 63.3 [61.4, 65.2] (n=913) |
| `q36_canon_n3k` | 86.5 [85.3, 87.6] (n=1275) | 78.7 [77.0, 80.2] (n=952) | 80.4 [78.9, 81.9] (n=1275) | 76.5 [75.6, 77.5] (n=3000) | 58.9 [57.3, 60.5] (n=982) | 58.0 [56.1, 59.9] (n=913) |
| `q36_canon_plusml` | 95.5 [94.9, 96.2] (n=1275) | 90.5 [89.2, 91.7] (n=952) | 89.3 [88.1, 90.4] (n=1275) | 86.4 [85.5, 87.2] (n=3000) | 63.5 [61.5, 65.1] (n=982) | 63.5 [61.4, 65.4] (n=913) |
| `q36_canon_plusnat` | 97.5 [97.0, 98.0] (n=1275) | 94.1 [93.1, 95.1] (n=952) | 92.9 [91.8, 93.8] (n=1275) | 89.4 [88.7, 90.2] (n=3000) | 68.0 [66.2, 69.9] (n=982) | 67.1 [65.5, 69.0] (n=913) |
| `q36_canon_plusnat2` | 95.6 [94.9, 96.3] (n=1275) | 89.9 [88.6, 91.1] (n=952) | 87.5 [86.3, 88.6] (n=1275) | 83.8 [83.0, 84.6] (n=3000) | 64.4 [62.7, 66.2] (n=982) | 63.6 [61.9, 65.4] (n=913) |
| `q36_canon_r64` | 96.2 [95.5, 96.8] (n=1275) | 91.7 [90.4, 92.8] (n=952) | 90.0 [88.8, 91.0] (n=1275) | 85.7 [84.8, 86.4] (n=3000) | 62.7 [61.1, 64.3] (n=982) | - |
| `q36_canon_shuf` | 50.1 [49.9, 50.4] (n=1275) | 50.0 [49.7, 50.3] (n=952) | 50.0 [49.7, 50.2] (n=1275) | - | 49.7 [49.5, 50.0] (n=982) | - |
| `q36_e2c_from_canon200_keepopt` | - | - | - | - | 66.0 [64.4, 67.5] (n=982) | - |
| `q36_mix_from_canon200` | - | - | - | - | 67.3 [65.5, 69.0] (n=982) | - |
| `q36_mixc_from_canon200` | - | - | - | - | 67.6 [65.9, 69.3] (n=982) | 66.7 [64.9, 68.6] (n=913) |
| `q36_mixc_from_canon200@50` | - | - | - | - | 68.6 [66.8, 70.4] (n=982) | - |
| `q36_mixc_from_canon800` | - | - | - | - | 72.4 [70.6, 74.1] (n=982) | - |
| `q36_mixc_from_plusnat` | 96.8 [96.2, 97.4] (n=1275) | 93.9 [92.9, 94.9] (n=952) | 93.1 [92.0, 94.1] (n=1275) | - | 69.3 [67.4, 71.2] (n=982) | - |
| `q36_mixc_long` | - | - | - | - | 66.7 [64.9, 68.5] (n=982) | - |
| `q36_mixc_long@100` | - | - | - | - | 66.9 [65.0, 68.7] (n=982) | - |
| `q36_mixc_long@200` | - | - | - | - | 66.1 [64.3, 67.8] (n=982) | - |
| `q36_mixc_scratch` | - | - | - | - | 59.1 [57.3, 60.7] (n=982) | - |
| `q36_mixc_scratch350` | - | - | - | - | 66.1 [64.4, 67.7] (n=982) | - |
| `q36_natonly` | 71.7 [70.5, 72.8] (n=1275) | 56.7 [55.1, 58.2] (n=952) | 60.6 [59.1, 62.2] (n=1275) | 59.4 [58.6, 60.2] (n=3000) | 58.5 [56.9, 60.3] (n=982) | 58.6 [56.8, 60.3] (n=913) |
| `q38_canon_main@100` | 95.1 [94.3, 95.8] (n=1275) | 90.6 [89.2, 91.8] (n=952) | 86.2 [84.9, 87.4] (n=1275) | 81.6 [80.7, 82.5] (n=3000) | 59.5 [57.7, 61.1] (n=913) | 60.0 [58.4, 61.7] (n=982) |
| `q38_canon_main@200` | 97.7 [97.1, 98.3] (n=1275) | 93.2 [92.1, 94.2] (n=952) | 90.2 [89.0, 91.1] (n=1275) | 83.9 [83.1, 84.7] (n=3000) | 60.2 [58.5, 61.8] (n=913) | 60.3 [59.0, 61.7] (n=982) |
| `q38_canon_main@400` | 98.3 [97.8, 98.8] (n=1275) | 95.3 [94.3, 96.1] (n=952) | 92.1 [91.1, 93.0] (n=1275) | 87.0 [86.2, 87.7] (n=3000) | 64.8 [63.1, 66.3] (n=913) | 64.9 [63.4, 66.4] (n=982) |
| `q38_canon_plusnat` | 97.3 [96.6, 97.9] (n=1275) | 93.1 [92.0, 94.2] (n=952) | 90.5 [89.3, 91.5] (n=1275) | 85.5 [84.8, 86.3] (n=3000) | 64.6 [62.8, 66.4] (n=913) | 66.2 [64.3, 67.8] (n=982) |
| `q38_mixc_from_canon200` | - | - | - | - | 64.0 [62.3, 65.8] (n=913) | - |
| `q38_mixc_scratch250` | - | - | - | - | 60.4 [58.5, 62.1] (n=913) | - |
| non-neural, rule: some adjacent pair is a merge rule (no training) | 88.9 [87.7, 89.9] | 55.5 [54.5, 56.4] | 68.5 [67.2, 69.9] | 67.1 [66.3, 67.9] | 65.5 [63.8, 66.8] | 66.8 [65.4, 68.3] |
| non-neural, logistic regression, token ids; trained on synthetic (60k strings) | 84.0 [82.9, 85.4] | 75.3 [73.3, 76.8] | 71.8 [70.1, 73.3] | 68.8 [67.8, 69.8] | 51.7 [50.1, 53.0] | 50.7 [49.1, 52.5] |
| non-neural, logistic regression, + characters; trained on synthetic (60k strings) | 90.5 [89.5, 91.5] | 85.8 [84.1, 87.3] | 81.2 [79.9, 82.6] | 77.5 [76.7, 78.6] | 57.8 [56.1, 59.4] | 57.7 [56.0, 59.5] |
| non-neural, logistic regression, + vocabulary facts; trained on synthetic (60k strings) | 99.0 [98.6, 99.4] | 86.4 [84.6, 87.8] | 88.5 [87.4, 89.6] | 84.3 [83.4, 85.1] | 70.3 [68.5, 72.1] | 70.6 [68.8, 72.5] |
| non-neural, logistic regression, + merge-table facts; trained on synthetic (60k strings) | 98.6 [98.1, 99.0] | 88.2 [86.9, 89.7] | 89.1 [88.1, 90.3] | 85.7 [84.8, 86.5] | 71.0 [69.1, 72.6] | 71.2 [69.6, 73.0] |
| non-neural, logistic regression, + merge-table facts; trained on synthetic (3k strings) | 98.3 [97.7, 98.7] | 77.9 [76.3, 79.6] | 81.6 [80.4, 83.0] | 79.3 [78.5, 80.2] | 66.3 [64.3, 68.2] | 68.5 [66.9, 70.3] |
| non-neural, logistic regression, + merge-table facts; trained on natural train spans only | 93.5 [92.5, 94.5] | 68.2 [66.6, 70.2] | 76.9 [75.3, 78.5] | 74.7 [73.6, 75.8] | 66.1 [64.1, 68.0] | 67.5 [65.4, 69.4] |
| non-neural, logistic regression, + merge-table facts; trained on synthetic 60k + natural train spans x5 | 98.5 [98.1, 99.0] | 88.2 [86.7, 89.5] | 89.2 [88.1, 90.4] | 86.0 [85.1, 86.9] | 72.1 [70.4, 73.7] | 72.0 [70.2, 74.0] |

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
| `q36_canon_main@400` | 99.9 [99.8, 100.0] (n=1275) | 98.7 [97.9, 99.4] (n=952) | 97.5 [96.6, 98.2] (n=1275) | 95.6 [94.8, 96.3] (n=3000) | 76.0 [73.4, 78.4] (n=982) | 74.6 [72.1, 77.3] (n=913) |
| `q36_canon_main@800` | 100.0 [100.0, 100.0] (n=1275) | 99.1 [98.5, 99.6] (n=952) | 98.3 [97.6, 98.9] (n=1275) | 96.8 [96.1, 97.4] (n=3000) | 79.2 [76.9, 81.6] (n=982) | 78.8 [76.2, 81.2] (n=913) |
| `q36_canon_n300` | 94.4 [93.5, 95.3] (n=1275) | 77.9 [75.7, 80.1] (n=952) | 80.2 [78.6, 82.1] (n=1275) | 77.4 [76.3, 78.7] (n=3000) | 58.8 [56.1, 61.3] (n=982) | 59.3 [56.4, 62.0] (n=913) |
| `q36_canon_n30k` | 99.9 [99.8, 100.0] (n=1275) | 97.3 [96.3, 98.2] (n=952) | 95.1 [93.9, 96.2] (n=1275) | 92.7 [91.7, 93.6] (n=3000) | 69.9 [67.0, 72.7] (n=982) | 70.3 [67.5, 73.1] (n=913) |
| `q36_canon_n3k` | 99.1 [98.6, 99.5] (n=1275) | 93.3 [91.8, 94.7] (n=952) | 90.4 [88.8, 91.9] (n=1275) | 88.0 [87.1, 89.1] (n=3000) | 64.5 [61.4, 67.2] (n=982) | 63.1 [60.1, 65.9] (n=913) |
| `q36_canon_plusml` | 100.0 [100.0, 100.0] (n=1275) | 97.3 [96.3, 98.3] (n=952) | 95.2 [94.1, 96.2] (n=1275) | 93.6 [92.7, 94.3] (n=3000) | 70.5 [67.8, 73.1] (n=982) | 71.2 [68.3, 74.0] (n=913) |
| `q36_canon_plusnat` | 100.0 [100.0, 100.0] (n=1275) | 98.5 [97.7, 99.2] (n=952) | 96.5 [95.5, 97.5] (n=1275) | 95.4 [94.7, 96.1] (n=3000) | 75.5 [73.0, 77.9] (n=982) | 75.0 [72.2, 77.7] (n=913) |
| `q36_canon_plusnat2` | 99.9 [99.8, 100.0] (n=1275) | 96.1 [94.9, 97.2] (n=952) | 94.6 [93.5, 95.8] (n=1275) | 91.4 [90.5, 92.2] (n=3000) | 70.6 [67.6, 73.2] (n=982) | 72.0 [69.3, 74.8] (n=913) |
| `q36_canon_r64` | 99.9 [99.7, 100.0] (n=1275) | 97.2 [96.3, 98.2] (n=952) | 95.5 [94.4, 96.6] (n=1275) | 92.7 [91.7, 93.4] (n=3000) | 68.4 [65.5, 71.0] (n=982) | - |
| `q36_canon_shuf` | 50.4 [49.5, 51.4] (n=1275) | 49.8 [48.6, 50.8] (n=952) | 50.3 [49.4, 51.4] (n=1275) | - | 49.3 [48.3, 50.4] (n=982) | - |
| `q36_e2c_from_canon200_keepopt` | - | - | - | - | 76.5 [73.9, 78.9] (n=982) | - |
| `q36_mix_from_canon200` | - | - | - | - | 76.2 [73.4, 78.7] (n=982) | - |
| `q36_mixc_from_canon200` | - | - | - | - | 75.9 [73.2, 78.5] (n=982) | 73.1 [70.3, 76.1] (n=913) |
| `q36_mixc_from_canon200@50` | - | - | - | - | 74.7 [72.1, 77.3] (n=982) | - |
| `q36_mixc_from_canon800` | - | - | - | - | 81.2 [78.7, 83.5] (n=982) | - |
| `q36_mixc_from_plusnat` | 100.0 [99.9, 100.0] (n=1275) | 98.4 [97.7, 99.1] (n=952) | 96.5 [95.5, 97.4] (n=1275) | - | 76.1 [73.4, 78.7] (n=982) | - |
| `q36_mixc_long` | - | - | - | - | 75.6 [73.0, 78.1] (n=982) | - |
| `q36_mixc_long@100` | - | - | - | - | 75.7 [73.1, 78.1] (n=982) | - |
| `q36_mixc_long@200` | - | - | - | - | 76.2 [73.8, 78.8] (n=982) | - |
| `q36_mixc_scratch` | - | - | - | - | 65.4 [62.7, 68.2] (n=982) | - |
| `q36_mixc_scratch350` | - | - | - | - | 73.1 [70.6, 75.4] (n=982) | - |
| `q36_natonly` | 91.3 [90.1, 92.6] (n=1275) | 61.6 [58.7, 64.2] (n=952) | 70.6 [68.1, 72.8] (n=1275) | 69.8 [68.4, 71.2] (n=3000) | 64.3 [61.6, 66.9] (n=982) | 64.7 [61.9, 67.6] (n=913) |
| `q38_canon_main@100` | 99.7 [99.4, 100.0] (n=1275) | 96.2 [95.0, 97.3] (n=952) | 93.7 [92.3, 94.9] (n=1275) | 90.1 [89.1, 91.1] (n=3000) | 64.2 [61.5, 67.0] (n=913) | 64.3 [61.3, 67.5] (n=982) |
| `q38_canon_main@200` | 99.9 [99.8, 100.0] (n=1275) | 97.3 [96.3, 98.2] (n=952) | 95.3 [94.1, 96.4] (n=1275) | 91.4 [90.4, 92.3] (n=3000) | 67.7 [64.8, 70.8] (n=913) | 69.2 [66.4, 71.9] (n=982) |
| `q38_canon_main@400` | 99.9 [99.8, 100.0] (n=1275) | 98.5 [97.7, 99.2] (n=952) | 97.1 [96.1, 98.0] (n=1275) | 94.4 [93.6, 95.2] (n=3000) | 75.2 [72.4, 78.1] (n=913) | 75.1 [72.3, 77.5] (n=982) |
| `q38_canon_plusnat` | 99.9 [99.8, 100.0] (n=1275) | 97.6 [96.6, 98.5] (n=952) | 95.9 [94.8, 96.9] (n=1275) | 92.4 [91.5, 93.3] (n=3000) | 72.7 [70.2, 75.3] (n=913) | 73.2 [70.5, 76.1] (n=982) |
| `q38_mixc_from_canon200` | - | - | - | - | 71.7 [69.0, 74.4] (n=913) | - |
| `q38_mixc_scratch250` | - | - | - | - | 66.1 [63.3, 68.9] (n=913) | - |
| non-neural, rule: some adjacent pair is a merge rule (no training) | 88.9 [87.7, 89.9] | 55.5 [54.5, 56.4] | 68.5 [67.2, 69.9] | 67.1 [66.3, 67.9] | 65.5 [63.8, 66.8] | 66.8 [65.4, 68.3] |
| non-neural, logistic regression, token ids; trained on synthetic (60k strings) | 97.6 [96.7, 98.5] | 86.3 [84.0, 88.3] | 86.7 [84.8, 88.6] | 80.6 [79.2, 81.9] | 51.8 [49.2, 54.9] | 49.8 [46.6, 53.1] |
| non-neural, logistic regression, + characters; trained on synthetic (60k strings) | 99.5 [99.1, 99.8] | 92.9 [91.1, 94.4] | 92.0 [90.4, 93.5] | 88.0 [86.8, 89.3] | 64.5 [61.4, 67.3] | 60.1 [57.2, 63.0] |
| non-neural, logistic regression, + vocabulary facts; trained on synthetic (60k strings) | 100.0 [100.0, 100.0] | 94.0 [92.4, 95.6] | 95.1 [93.9, 96.3] | 91.7 [90.7, 92.5] | 76.4 [73.9, 79.1] | 74.3 [71.5, 76.8] |
| non-neural, logistic regression, + merge-table facts; trained on synthetic (60k strings) | 100.0 [100.0, 100.0] | 95.3 [93.9, 96.7] | 95.1 [94.0, 96.2] | 93.4 [92.5, 94.2] | 80.4 [78.0, 83.0] | 80.7 [78.1, 83.1] |
| non-neural, logistic regression, + merge-table facts; trained on synthetic (3k strings) | 100.0 [100.0, 100.0] | 89.6 [87.8, 91.4] | 91.0 [89.4, 92.4] | 88.8 [87.7, 89.7] | 74.1 [71.3, 76.7] | 75.4 [72.8, 78.0] |
| non-neural, logistic regression, + merge-table facts; trained on natural train spans only | 100.0 [100.0, 100.0] | 79.7 [77.0, 82.3] | 84.8 [83.0, 86.7] | 83.5 [82.3, 84.7] | 74.1 [71.6, 77.0] | 74.5 [71.2, 77.4] |
| non-neural, logistic regression, + merge-table facts; trained on synthetic 60k + natural train spans x5 | 100.0 [100.0, 100.0] | 95.2 [93.6, 96.4] | 95.5 [94.4, 96.8] | 93.3 [92.4, 94.2] | 81.4 [79.1, 83.9] | 81.1 [78.8, 83.7] |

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
| `q36_canon_main@100` | natural spans, other model | 62.1 [60.2, 64.1] (n=913) | 59.6 [57.6, 61.6] (n=913) | 60.3 [58.4, 62.1] (n=913) | 62.0 [60.0, 63.9] (n=913) | 79.0 [76.6, 81.6] (n=913) | 42.7 [39.9, 45.5] (n=913) |
| `q36_canon_main@200` | random splits | 97.4 [96.7, 98.0] (n=1275) | 96.4 [95.6, 97.0] (n=1275) | 96.9 [96.3, 97.5] (n=1275) | 96.8 [96.2, 97.4] (n=1275) | 95.2 [94.3, 96.2] (n=1275) | 98.5 [97.8, 99.2] (n=1275) |
| `q36_canon_main@200` | boundary shift, same count | 92.8 [91.5, 93.9] (n=952) | 92.7 [91.4, 93.8] (n=952) | 92.9 [91.7, 94.0] (n=952) | 92.3 [91.1, 93.4] (n=952) | 92.6 [90.9, 94.1] (n=952) | 92.9 [91.0, 94.4] (n=952) |
| `q36_canon_main@200` | plausible cut (rule-made) | 91.8 [90.7, 93.0] (n=1275) | 92.7 [91.6, 93.7] (n=1275) | 92.3 [91.2, 93.3] (n=1275) | 92.3 [91.2, 93.4] (n=1275) | 95.0 [93.8, 96.2] (n=1275) | 89.5 [88.0, 90.9] (n=1275) |
| `q36_canon_main@200` | model-likely cut | 88.3 [87.3, 89.1] (n=3000) | 88.5 [87.7, 89.3] (n=3000) | 88.3 [87.5, 89.1] (n=3000) | 88.5 [87.7, 89.3] (n=3000) | 93.6 [92.8, 94.4] (n=3000) | 83.2 [81.9, 84.4] (n=3000) |
| `q36_canon_main@200` | natural spans, own model | 65.2 [63.2, 67.2] (n=982) | 65.2 [63.0, 67.3] (n=982) | 65.2 [63.4, 67.0] (n=982) | 65.1 [63.3, 67.2] (n=982) | 85.1 [83.0, 86.9] (n=982) | 45.2 [42.1, 48.5] (n=982) |
| `q36_canon_main@200` | natural spans, other model | 64.4 [62.6, 66.3] (n=913) | 64.4 [62.4, 66.6] (n=913) | 64.2 [62.4, 66.2] (n=913) | 64.8 [63.0, 66.8] (n=913) | 84.2 [81.9, 86.5] (n=913) | 44.6 [41.7, 47.6] (n=913) |
| `q36_canon_main@400` | random splits | 97.7 [97.0, 98.2] (n=1275) | 98.1 [97.5, 98.6] (n=1275) | 97.9 [97.3, 98.4] (n=1275) | 97.8 [97.2, 98.3] (n=1275) | 96.9 [96.0, 97.7] (n=1275) | 98.8 [98.2, 99.4] (n=1275) |
| `q36_canon_main@400` | boundary shift, same count | 94.6 [93.6, 95.6] (n=952) | 95.1 [94.1, 96.0] (n=952) | 94.8 [93.9, 95.8] (n=952) | 94.9 [94.0, 95.8] (n=952) | 96.8 [95.7, 97.8] (n=952) | 92.9 [91.2, 94.3] (n=952) |
| `q36_canon_main@400` | plausible cut (rule-made) | 93.4 [92.5, 94.4] (n=1275) | 93.9 [93.0, 94.9] (n=1275) | 93.6 [92.7, 94.5] (n=1275) | 93.8 [92.9, 94.7] (n=1275) | 96.8 [96.0, 97.7] (n=1275) | 90.5 [89.0, 92.0] (n=1275) |
| `q36_canon_main@400` | model-likely cut | 89.6 [88.8, 90.5] (n=3000) | 90.4 [89.6, 91.2] (n=3000) | 89.9 [89.1, 90.7] (n=3000) | 90.2 [89.4, 91.0] (n=3000) | 96.3 [95.7, 97.0] (n=3000) | 83.7 [82.3, 85.0] (n=3000) |
| `q36_canon_main@400` | natural spans, own model | 67.2 [65.2, 69.2] (n=982) | 66.7 [64.8, 68.4] (n=982) | 66.5 [64.7, 68.3] (n=982) | 67.8 [65.9, 69.5] (n=982) | 89.8 [88.0, 91.5] (n=982) | 44.1 [40.7, 47.3] (n=982) |
| `q36_canon_main@400` | natural spans, other model | 66.4 [64.4, 68.2] (n=913) | 66.3 [64.4, 68.3] (n=913) | 66.2 [64.4, 67.9] (n=913) | 66.6 [64.6, 68.4] (n=913) | 88.4 [86.3, 90.4] (n=913) | 44.3 [41.3, 47.5] (n=913) |
| `q36_canon_main@800` | random splits | 98.3 [97.8, 98.8] (n=1275) | 98.2 [97.7, 98.8] (n=1275) | 98.3 [97.8, 98.7] (n=1275) | 98.3 [97.8, 98.7] (n=1275) | 97.2 [96.4, 98.0] (n=1275) | 99.3 [98.8, 99.7] (n=1275) |
| `q36_canon_main@800` | boundary shift, same count | 96.2 [95.3, 97.1] (n=952) | 96.6 [95.7, 97.4] (n=952) | 96.4 [95.7, 97.3] (n=952) | 96.3 [95.5, 97.1] (n=952) | 96.4 [95.1, 97.5] (n=952) | 96.3 [95.2, 97.5] (n=952) |
| `q36_canon_main@800` | plausible cut (rule-made) | 95.4 [94.4, 96.1] (n=1275) | 95.3 [94.4, 96.1] (n=1275) | 95.4 [94.6, 96.1] (n=1275) | 95.2 [94.4, 96.0] (n=1275) | 97.3 [96.4, 98.1] (n=1275) | 93.4 [91.9, 94.6] (n=1275) |
| `q36_canon_main@800` | model-likely cut | 93.5 [92.9, 94.2] (n=3000) | 92.7 [92.0, 93.4] (n=3000) | 93.1 [92.5, 93.7] (n=3000) | 93.2 [92.5, 93.8] (n=3000) | 96.6 [95.9, 97.2] (n=3000) | 89.7 [88.6, 90.7] (n=3000) |
| `q36_canon_main@800` | natural spans, own model | 72.2 [70.1, 74.2] (n=982) | 70.6 [68.6, 72.4] (n=982) | 71.4 [69.4, 73.1] (n=982) | 71.4 [69.4, 73.2] (n=982) | 90.5 [88.5, 92.2] (n=982) | 52.3 [49.2, 55.3] (n=982) |
| `q36_canon_main@800` | natural spans, other model | 72.6 [70.4, 74.5] (n=913) | 71.7 [69.9, 73.8] (n=913) | 71.9 [69.9, 73.8] (n=913) | 72.7 [70.8, 74.6] (n=913) | 89.0 [86.9, 91.0] (n=913) | 55.3 [52.2, 58.6] (n=913) |
| `q36_canon_plusnat` | random splits | 97.5 [96.9, 98.1] (n=1275) | 97.5 [96.8, 98.0] (n=1275) | 97.6 [97.0, 98.1] (n=1275) | 97.4 [96.8, 97.9] (n=1275) | 95.9 [94.9, 96.9] (n=1275) | 99.0 [98.5, 99.5] (n=1275) |
| `q36_canon_plusnat` | boundary shift, same count | 94.2 [93.1, 95.3] (n=952) | 94.0 [93.0, 95.1] (n=952) | 94.1 [93.2, 95.1] (n=952) | 94.0 [93.0, 95.1] (n=952) | 95.8 [94.5, 96.9] (n=952) | 92.4 [91.0, 94.0] (n=952) |
| `q36_canon_plusnat` | plausible cut (rule-made) | 92.7 [91.5, 93.6] (n=1275) | 93.1 [92.0, 94.0] (n=1275) | 92.8 [91.8, 93.7] (n=1275) | 93.0 [92.0, 93.9] (n=1275) | 96.4 [95.4, 97.3] (n=1275) | 89.4 [87.8, 91.0] (n=1275) |
| `q36_canon_plusnat` | model-likely cut | 89.3 [88.5, 90.1] (n=3000) | 89.6 [88.8, 90.4] (n=3000) | 89.4 [88.6, 90.2] (n=3000) | 89.5 [88.7, 90.3] (n=3000) | 95.7 [94.9, 96.3] (n=3000) | 83.2 [82.0, 84.4] (n=3000) |
| `q36_canon_plusnat` | natural spans, own model | 68.6 [66.8, 70.6] (n=982) | 67.3 [65.2, 69.3] (n=982) | 68.0 [66.2, 69.9] (n=982) | 67.9 [66.0, 69.9] (n=982) | 88.1 [86.0, 90.0] (n=982) | 47.9 [44.7, 51.0] (n=982) |
| `q36_canon_plusnat` | natural spans, other model | 67.0 [65.2, 69.0] (n=913) | 67.3 [65.5, 69.3] (n=913) | 67.1 [65.5, 69.0] (n=913) | 67.1 [65.5, 68.9] (n=913) | 87.9 [85.9, 89.8] (n=913) | 46.3 [43.5, 49.6] (n=913) |
| `q36_mixc_from_canon200` | natural spans, own model | 68.1 [66.2, 70.0] (n=982) | 67.2 [65.3, 69.0] (n=982) | 67.4 [65.7, 69.1] (n=982) | 68.2 [66.2, 69.9] (n=982) | 89.8 [87.7, 91.6] (n=982) | 45.5 [42.7, 48.5] (n=982) |
| `q36_mixc_from_canon200` | natural spans, other model | 66.8 [64.7, 68.6] (n=913) | 66.6 [64.7, 68.6] (n=913) | 66.5 [64.8, 68.3] (n=913) | 67.1 [65.1, 69.2] (n=913) | 87.7 [85.7, 89.8] (n=913) | 45.7 [42.6, 48.8] (n=913) |
| `q36_mixc_from_canon800` | natural spans, own model | 73.0 [71.0, 74.9] (n=982) | 71.8 [69.9, 73.7] (n=982) | 72.6 [70.7, 74.4] (n=982) | 72.0 [70.1, 73.9] (n=982) | 90.9 [89.2, 92.6] (n=982) | 53.9 [50.7, 56.9] (n=982) |
| `q36_natonly` | random splits | 71.9 [70.5, 73.2] (n=1275) | 71.5 [70.1, 72.8] (n=1275) | 72.4 [71.2, 73.7] (n=1275) | 70.3 [68.8, 71.6] (n=1275) | 62.7 [60.6, 64.8] (n=1275) | 80.7 [78.6, 82.7] (n=1275) |
| `q36_natonly` | boundary shift, same count | 56.8 [55.1, 58.8] (n=952) | 56.5 [54.8, 58.1] (n=952) | 56.7 [55.0, 58.2] (n=952) | 56.7 [55.0, 58.4] (n=952) | 51.3 [48.8, 54.0] (n=952) | 62.0 [59.4, 64.5] (n=952) |
| `q36_natonly` | plausible cut (rule-made) | 60.6 [59.0, 62.4] (n=1275) | 60.6 [59.1, 62.3] (n=1275) | 60.4 [58.9, 62.0] (n=1275) | 61.1 [59.5, 62.8] (n=1275) | 64.3 [62.0, 66.8] (n=1275) | 56.9 [54.7, 59.5] (n=1275) |
| `q36_natonly` | model-likely cut | 59.1 [58.2, 60.1] (n=3000) | 59.6 [58.7, 60.6] (n=3000) | 59.4 [58.5, 60.2] (n=3000) | 59.5 [58.6, 60.5] (n=3000) | 54.8 [53.3, 56.3] (n=3000) | 64.0 [62.3, 65.4] (n=3000) |
| `q36_natonly` | natural spans, own model | 59.0 [57.1, 60.9] (n=982) | 58.0 [56.2, 60.0] (n=982) | 58.5 [56.8, 60.4] (n=982) | 58.5 [56.6, 60.4] (n=982) | 57.5 [54.8, 60.4] (n=982) | 59.5 [56.8, 62.2] (n=982) |
| `q36_natonly` | natural spans, other model | 57.9 [55.9, 59.9] (n=913) | 59.3 [57.3, 61.3] (n=913) | 58.2 [56.4, 60.0] (n=913) | 59.5 [57.6, 61.4] (n=913) | 56.3 [53.4, 59.0] (n=913) | 60.9 [58.0, 63.7] (n=913) |
| `q38_canon_main@100` | random splits | 95.2 [94.3, 96.0] (n=1275) | 95.1 [94.2, 95.8] (n=1275) | 95.3 [94.4, 95.9] (n=1275) | 94.9 [94.0, 95.6] (n=1275) | 93.9 [92.6, 95.1] (n=1275) | 96.3 [95.3, 97.3] (n=1275) |
| `q38_canon_main@100` | boundary shift, same count | 90.5 [89.1, 91.9] (n=952) | 90.6 [89.1, 91.8] (n=952) | 90.5 [89.1, 91.7] (n=952) | 90.7 [89.2, 91.9] (n=952) | 91.8 [90.2, 93.3] (n=952) | 89.3 [87.3, 91.1] (n=952) |
| `q38_canon_main@100` | plausible cut (rule-made) | 86.0 [84.6, 87.3] (n=1275) | 86.4 [84.9, 87.7] (n=1275) | 85.9 [84.6, 87.1] (n=1275) | 86.7 [85.4, 88.0] (n=1275) | 91.9 [90.5, 93.3] (n=1275) | 80.4 [78.4, 82.2] (n=1275) |
| `q38_canon_main@100` | model-likely cut | 81.9 [81.0, 82.8] (n=3000) | 81.2 [80.3, 82.1] (n=3000) | 81.4 [80.6, 82.3] (n=3000) | 81.9 [80.9, 82.8] (n=3000) | 92.2 [91.3, 93.1] (n=3000) | 70.9 [69.4, 72.4] (n=3000) |
| `q38_canon_main@100` | natural spans, own model | 59.6 [57.9, 61.4] (n=913) | 59.3 [57.3, 61.1] (n=913) | 59.4 [57.6, 60.9] (n=913) | 59.7 [57.8, 61.5] (n=913) | 84.1 [82.1, 86.4] (n=913) | 34.8 [32.0, 37.7] (n=913) |
| `q38_canon_main@100` | natural spans, other model | 60.3 [58.6, 62.0] (n=982) | 59.7 [57.9, 61.4] (n=982) | 60.0 [58.5, 61.6] (n=982) | 60.0 [58.3, 61.8] (n=982) | 85.0 [83.0, 87.2] (n=982) | 34.9 [32.1, 37.7] (n=982) |
| `q38_canon_main@200` | random splits | 97.8 [97.1, 98.4] (n=1275) | 97.7 [97.0, 98.2] (n=1275) | 97.8 [97.2, 98.3] (n=1275) | 97.7 [97.0, 98.2] (n=1275) | 97.6 [96.7, 98.3] (n=1275) | 97.9 [97.0, 98.6] (n=1275) |
| `q38_canon_main@200` | boundary shift, same count | 92.8 [91.6, 93.9] (n=952) | 93.6 [92.6, 94.6] (n=952) | 93.2 [92.1, 94.2] (n=952) | 93.4 [92.3, 94.4] (n=952) | 97.6 [96.7, 98.5] (n=952) | 88.8 [86.8, 90.6] (n=952) |
| `q38_canon_main@200` | plausible cut (rule-made) | 90.0 [88.8, 91.0] (n=1275) | 90.3 [89.1, 91.5] (n=1275) | 90.0 [88.9, 91.0] (n=1275) | 90.4 [89.2, 91.4] (n=1275) | 97.3 [96.5, 98.1] (n=1275) | 83.0 [81.0, 84.7] (n=1275) |
| `q38_canon_main@200` | model-likely cut | 83.9 [83.1, 84.8] (n=3000) | 83.9 [83.0, 84.7] (n=3000) | 83.8 [82.9, 84.6] (n=3000) | 84.2 [83.3, 85.0] (n=3000) | 97.3 [96.7, 97.7] (n=3000) | 70.5 [69.0, 72.1] (n=3000) |
| `q38_canon_main@200` | natural spans, own model | 60.8 [59.0, 62.6] (n=913) | 59.6 [57.8, 61.4] (n=913) | 60.0 [58.4, 61.6] (n=913) | 60.6 [58.8, 62.4] (n=913) | 93.4 [91.7, 95.0] (n=913) | 26.9 [24.1, 29.9] (n=913) |
| `q38_canon_main@200` | natural spans, other model | 60.6 [59.0, 62.2] (n=982) | 60.0 [58.4, 61.6] (n=982) | 60.2 [58.9, 61.6] (n=982) | 60.5 [59.1, 62.1] (n=982) | 94.3 [92.7, 95.8] (n=982) | 26.2 [23.7, 28.8] (n=982) |
| `q38_canon_main@400` | random splits | 98.4 [97.8, 98.9] (n=1275) | 98.3 [97.7, 98.7] (n=1275) | 98.4 [97.9, 98.8] (n=1275) | 98.2 [97.6, 98.6] (n=1275) | 98.1 [97.4, 98.8] (n=1275) | 98.5 [97.9, 99.1] (n=1275) |
| `q38_canon_main@400` | boundary shift, same count | 95.2 [94.2, 96.1] (n=952) | 95.3 [94.3, 96.3] (n=952) | 95.1 [94.2, 96.1] (n=952) | 95.5 [94.6, 96.4] (n=952) | 97.9 [97.0, 98.7] (n=952) | 92.6 [90.8, 94.1] (n=952) |
| `q38_canon_main@400` | plausible cut (rule-made) | 92.1 [91.0, 93.0] (n=1275) | 92.1 [91.1, 93.1] (n=1275) | 92.0 [90.9, 92.9] (n=1275) | 92.3 [91.2, 93.2] (n=1275) | 97.6 [96.8, 98.3] (n=1275) | 86.6 [84.8, 88.4] (n=1275) |
| `q38_canon_main@400` | model-likely cut | 87.1 [86.4, 87.9] (n=3000) | 86.9 [86.1, 87.8] (n=3000) | 86.8 [86.0, 87.6] (n=3000) | 87.5 [86.7, 88.3] (n=3000) | 97.6 [97.1, 98.1] (n=3000) | 76.4 [75.0, 77.9] (n=3000) |
| `q38_canon_main@400` | natural spans, own model | 64.9 [63.1, 66.4] (n=913) | 64.7 [63.0, 66.6] (n=913) | 64.5 [62.8, 66.1] (n=913) | 65.4 [63.6, 67.0] (n=913) | 94.9 [93.4, 96.2] (n=913) | 34.7 [31.7, 37.5] (n=913) |
| `q38_canon_main@400` | natural spans, other model | 65.0 [63.3, 66.5] (n=982) | 64.9 [63.2, 66.6] (n=982) | 64.5 [63.0, 65.9] (n=982) | 65.8 [64.1, 67.4] (n=982) | 94.7 [93.4, 96.1] (n=982) | 35.2 [32.0, 38.0] (n=982) |
| `q38_canon_plusnat` | random splits | 97.3 [96.5, 97.9] (n=1275) | 97.4 [96.7, 98.0] (n=1275) | 97.2 [96.5, 97.8] (n=1275) | 97.5 [96.9, 98.0] (n=1275) | 96.5 [95.6, 97.4] (n=1275) | 98.1 [97.3, 98.8] (n=1275) |
| `q38_canon_plusnat` | boundary shift, same count | 92.7 [91.4, 93.9] (n=952) | 93.6 [92.5, 94.6] (n=952) | 93.1 [92.1, 94.3] (n=952) | 93.1 [91.9, 94.2] (n=952) | 96.2 [95.1, 97.3] (n=952) | 90.1 [88.2, 91.8] (n=952) |
| `q38_canon_plusnat` | plausible cut (rule-made) | 90.1 [88.8, 91.2] (n=1275) | 91.0 [89.7, 92.0] (n=1275) | 90.7 [89.4, 91.6] (n=1275) | 90.2 [89.1, 91.2] (n=1275) | 96.5 [95.6, 97.5] (n=1275) | 84.5 [82.5, 86.2] (n=1275) |
| `q38_canon_plusnat` | model-likely cut | 85.4 [84.5, 86.2] (n=3000) | 85.7 [84.8, 86.5] (n=3000) | 85.7 [84.9, 86.5] (n=3000) | 85.2 [84.4, 86.0] (n=3000) | 95.9 [95.3, 96.6] (n=3000) | 75.1 [73.7, 76.5] (n=3000) |
| `q38_canon_plusnat` | natural spans, own model | 64.0 [62.2, 66.1] (n=913) | 65.1 [63.3, 67.0] (n=913) | 64.8 [63.2, 66.6] (n=913) | 64.0 [62.4, 65.9] (n=913) | 89.2 [87.3, 91.1] (n=913) | 39.9 [37.0, 43.3] (n=913) |
| `q38_canon_plusnat` | natural spans, other model | 66.4 [64.6, 68.3] (n=982) | 65.9 [64.1, 67.6] (n=982) | 66.3 [64.5, 68.0] (n=982) | 65.9 [64.0, 67.7] (n=982) | 91.2 [89.5, 92.9] (n=982) | 41.1 [38.1, 44.1] (n=982) |
| `q38_mixc_from_canon200` | natural spans, own model | 64.6 [62.8, 66.6] (n=913) | 63.4 [61.6, 65.3] (n=913) | 63.9 [62.3, 65.8] (n=913) | 64.2 [62.4, 66.0] (n=913) | 90.3 [88.4, 92.0] (n=913) | 37.8 [34.9, 40.8] (n=913) |

### Share of sequences called CANONICAL

`sampled canonical words`: made-up words the model wrote with the canonical cut in E2 test conversations (same task families as the natural spans; n=1,000). A detector that has learned real canonicality calls them canonical as often as the canonical side of natural spans; one that has learned "a cut the model would sample is not canonical" does not.

| detector | canonical, synthetic strings | wrong cut, plausible (rule-made) | canonical side of natural spans | native (wrong) side of natural spans | sampled canonical words |
|---|---|---|---|---|---|
| `base_q36` | 36.7 | 32.7 | 21.7 | 21.9 | 24.3 |
| `base_q38` | 39.6 | 38.6 | 35.6 | 35.0 | 34.8 |
| `q36_canon_fresh` | 92.9 | 12.3 | 82.8 | 56.8 | - |
| `q36_canon_main@100` | 89.2 | 15.2 | 76.3 | 53.5 | 87.9 |
| `q36_canon_main@200` | 94.8 | 10.0 | 84.3 | 53.8 | 93.0 |
| `q36_canon_main@400` | 96.7 | 9.2 | 89.4 | 55.1 | 95.6 |
| `q36_canon_main@800` | 97.2 | 6.4 | 90.2 | 47.0 | 95.6 |
| `q36_canon_n300` | 62.1 | 21.6 | 27.5 | 22.0 | - |
| `q36_canon_n30k` | 92.4 | 12.8 | 80.4 | 54.9 | - |
| `q36_canon_n3k` | 74.7 | 13.9 | 44.2 | 26.4 | - |
| `q36_canon_plusml` | 90.9 | 12.4 | 79.0 | 51.6 | - |
| `q36_canon_plusnat` | 96.1 | 10.2 | 87.7 | 51.3 | 95.6 |
| `q36_canon_plusnat2` | 93.6 | 18.5 | 80.4 | 51.0 | - |
| `q36_canon_r64` | 94.1 | 13.8 | 85.0 | 59.1 | - |
| `q36_canon_shuf` | 25.5 | 25.2 | 23.8 | 24.3 | - |
| `q36_e2c_from_canon200_keepopt` | - | - | 92.6 | 60.0 | - |
| `q36_mix_from_canon200` | - | - | 90.4 | 55.5 | - |
| `q36_mixc_from_canon200` | - | - | 89.4 | 53.8 | - |
| `q36_mixc_from_canon200@50` | - | - | 84.7 | 47.1 | - |
| `q36_mixc_from_canon800` | - | - | 90.7 | 45.5 | - |
| `q36_mixc_from_plusnat` | 94.7 | 8.4 | 86.0 | 47.3 | - |
| `q36_mixc_long` | - | - | 88.2 | 54.6 | - |
| `q36_mixc_long@100` | - | - | 86.6 | 52.7 | - |
| `q36_mixc_long@200` | - | - | 89.7 | 57.2 | - |
| `q36_mixc_scratch` | - | - | 54.6 | 36.8 | - |
| `q36_mixc_scratch350` | - | - | 82.6 | 49.5 | - |
| `q36_natonly` | 63.8 | 42.6 | 57.0 | 39.9 | 51.9 |
| `q38_canon_main@100` | 91.4 | 18.7 | 83.5 | 63.9 | - |
| `q38_canon_main@200` | 97.2 | 16.8 | 93.1 | 72.7 | - |
| `q38_canon_main@400` | 97.4 | 13.1 | 94.7 | 64.6 | - |
| `q38_canon_plusnat` | 96.2 | 15.1 | 88.8 | 59.4 | - |
| `q38_mixc_from_canon200` | - | - | 89.8 | 61.4 | - |
| `q38_mixc_scratch250` | - | - | 82.0 | 60.5 | - |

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
| `q36_canon_main@200` | random splits | 95.7 [94.5, 96.9] (n=400) | 96.2 [95.1, 97.4] (n=400) | 98.4 [97.5, 99.2] (n=400) | 98.1 [95.7, 100.0] (n=75) |
| `q36_canon_main@200` | boundary shift, same count | 91.7 [90.1, 93.5] (n=400) | 93.2 [91.6, 94.8] (n=400) | 95.4 [92.7, 97.7] (n=115) | 91.0 [84.2, 95.9] (n=37) |
| `q36_canon_main@200` | plausible cut (rule-made) | 90.4 [88.3, 92.2] (n=400) | 89.6 [87.7, 91.9] (n=400) | 96.4 [95.1, 97.5] (n=400) | 94.6 [90.8, 97.4] (n=75) |
| `q36_canon_main@200` | model-likely cut | 86.5 [85.2, 87.5] (n=1660) | 87.6 [86.1, 89.0] (n=863) | 96.7 [95.6, 97.8] (n=402) | 95.3 [92.0, 98.0] (n=75) |
| `q36_canon_main@400` | random splits | 97.7 [96.7, 98.7] (n=400) | 97.2 [96.2, 98.3] (n=400) | 98.4 [97.7, 99.2] (n=400) | 99.6 [98.7, 100.0] (n=75) |
| `q36_canon_main@400` | boundary shift, same count | 94.5 [92.9, 95.9] (n=400) | 95.2 [93.9, 96.5] (n=400) | 95.4 [92.7, 97.8] (n=115) | 93.5 [87.6, 98.0] (n=37) |
| `q36_canon_main@400` | plausible cut (rule-made) | 92.3 [90.7, 93.9] (n=400) | 91.8 [90.1, 93.5] (n=400) | 96.7 [95.3, 97.9] (n=400) | 95.0 [91.6, 97.9] (n=75) |
| `q36_canon_main@400` | model-likely cut | 88.4 [87.3, 89.5] (n=1660) | 89.6 [88.2, 90.9] (n=863) | 96.4 [95.2, 97.4] (n=402) | 96.2 [93.2, 98.7] (n=75) |
| `q36_canon_main@800` | random splits | 97.6 [96.6, 98.6] (n=400) | 97.9 [97.0, 98.8] (n=400) | 99.2 [98.6, 99.7] (n=400) | 98.9 [97.3, 100.0] (n=75) |
| `q36_canon_main@800` | boundary shift, same count | 95.8 [94.3, 97.3] (n=400) | 96.8 [95.5, 97.8] (n=400) | 97.4 [95.4, 99.1] (n=115) | 95.5 [91.0, 98.6] (n=37) |
| `q36_canon_main@800` | plausible cut (rule-made) | 93.4 [91.7, 94.9] (n=400) | 94.3 [92.8, 95.8] (n=400) | 98.1 [97.2, 98.9] (n=400) | 96.2 [93.6, 98.7] (n=75) |
| `q36_canon_main@800` | model-likely cut | 92.2 [91.1, 93.1] (n=1660) | 92.4 [91.3, 93.6] (n=863) | 97.8 [96.8, 98.6] (n=402) | 98.0 [96.0, 99.6] (n=75) |
| `q36_canon_plusnat` | random splits | 97.3 [96.2, 98.3] (n=400) | 96.5 [95.3, 97.7] (n=400) | 98.6 [97.8, 99.2] (n=400) | 98.0 [95.8, 99.8] (n=75) |
| `q36_canon_plusnat` | boundary shift, same count | 94.3 [92.8, 96.0] (n=400) | 93.9 [92.3, 95.5] (n=400) | 95.0 [92.1, 97.1] (n=115) | 91.4 [85.8, 96.3] (n=37) |
| `q36_canon_plusnat` | plausible cut (rule-made) | 91.9 [90.1, 93.6] (n=400) | 89.6 [87.5, 91.4] (n=400) | 96.9 [95.8, 98.0] (n=400) | 94.2 [90.4, 97.3] (n=75) |
| `q36_canon_plusnat` | model-likely cut | 88.1 [87.0, 89.1] (n=1660) | 88.1 [86.6, 89.5] (n=863) | 96.8 [95.7, 97.8] (n=402) | 95.2 [91.8, 98.0] (n=75) |
| `q36_natonly` | random splits | 65.1 [62.9, 67.0] (n=400) | 69.9 [67.9, 71.9] (n=400) | 79.5 [77.5, 81.6] (n=400) | 74.8 [70.2, 79.6] (n=75) |
| `q36_natonly` | boundary shift, same count | 51.4 [49.0, 53.5] (n=400) | 58.3 [55.9, 60.8] (n=400) | 68.3 [63.6, 72.7] (n=115) | 60.1 [52.1, 68.2] (n=37) |
| `q36_natonly` | plausible cut (rule-made) | 53.8 [51.2, 56.4] (n=400) | 55.9 [53.6, 58.6] (n=400) | 73.1 [71.0, 75.6] (n=400) | 55.7 [51.5, 59.9] (n=75) |
| `q36_natonly` | model-likely cut | 56.1 [54.9, 57.2] (n=1660) | 58.9 [57.4, 60.5] (n=863) | 73.3 [70.9, 75.6] (n=402) | 62.9 [58.4, 67.4] (n=75) |
| `q38_canon_main@100` | random splits | 95.4 [93.9, 96.6] (n=400) | 94.9 [93.5, 96.3] (n=400) | 95.6 [94.2, 96.9] (n=400) | 92.8 [88.7, 96.1] (n=75) |
| `q38_canon_main@100` | boundary shift, same count | 90.5 [88.6, 92.6] (n=400) | 91.3 [89.5, 93.0] (n=400) | 90.4 [86.8, 93.5] (n=115) | 83.8 [75.7, 91.9] (n=37) |
| `q38_canon_main@100` | plausible cut (rule-made) | 83.6 [80.9, 86.0] (n=400) | 82.4 [79.8, 84.6] (n=400) | 91.8 [90.1, 93.6] (n=400) | 90.1 [85.0, 94.5] (n=75) |
| `q38_canon_main@100` | model-likely cut | 80.3 [79.0, 81.6] (n=1660) | 78.6 [76.9, 80.4] (n=863) | 92.1 [90.2, 93.6] (n=402) | 87.1 [81.2, 91.7] (n=75) |
| `q38_canon_main@200` | random splits | 98.1 [97.1, 98.9] (n=400) | 97.0 [95.9, 98.2] (n=400) | 98.4 [97.5, 99.2] (n=400) | 96.2 [93.1, 98.8] (n=75) |
| `q38_canon_main@200` | boundary shift, same count | 92.8 [91.2, 94.5] (n=400) | 93.9 [92.2, 95.3] (n=400) | 93.7 [90.7, 96.2] (n=115) | 89.2 [81.1, 95.9] (n=37) |
| `q38_canon_main@200` | plausible cut (rule-made) | 87.9 [85.9, 89.9] (n=400) | 86.9 [84.7, 88.8] (n=400) | 95.0 [93.4, 96.3] (n=400) | 94.0 [89.1, 97.9] (n=75) |
| `q38_canon_main@200` | model-likely cut | 82.1 [80.9, 83.3] (n=1660) | 81.9 [80.3, 83.7] (n=863) | 94.3 [92.8, 95.7] (n=402) | 90.3 [85.2, 94.3] (n=75) |
| `q38_canon_main@400` | random splits | 98.7 [97.9, 99.4] (n=400) | 97.7 [96.8, 98.6] (n=400) | 98.8 [98.0, 99.5] (n=400) | 97.3 [94.7, 100.0] (n=75) |
| `q38_canon_main@400` | boundary shift, same count | 95.0 [93.7, 96.3] (n=400) | 95.8 [94.3, 96.9] (n=400) | 95.9 [93.7, 97.8] (n=115) | 90.3 [83.3, 96.2] (n=37) |
| `q38_canon_main@400` | plausible cut (rule-made) | 91.1 [89.2, 93.1] (n=400) | 88.8 [86.8, 90.7] (n=400) | 96.1 [94.9, 97.3] (n=400) | 94.0 [89.6, 97.5] (n=75) |
| `q38_canon_main@400` | model-likely cut | 86.3 [85.1, 87.3] (n=1660) | 84.4 [82.7, 85.9] (n=863) | 94.9 [93.3, 96.2] (n=402) | 91.1 [86.3, 95.0] (n=75) |
| `q38_canon_plusnat` | random splits | 97.5 [96.5, 98.4] (n=400) | 96.4 [95.2, 97.6] (n=400) | 98.0 [96.8, 98.8] (n=400) | 98.1 [96.1, 99.9] (n=75) |
| `q38_canon_plusnat` | boundary shift, same count | 92.9 [91.3, 94.7] (n=400) | 93.6 [91.9, 95.0] (n=400) | 93.1 [89.8, 95.9] (n=115) | 90.8 [84.6, 95.9] (n=37) |
| `q38_canon_plusnat` | plausible cut (rule-made) | 89.1 [86.9, 90.9] (n=400) | 87.8 [85.6, 89.8] (n=400) | 94.2 [92.5, 95.7] (n=400) | 93.7 [89.9, 96.9] (n=75) |
| `q38_canon_plusnat` | model-likely cut | 84.6 [83.4, 85.8] (n=1660) | 83.2 [81.5, 84.9] (n=863) | 93.3 [91.6, 94.8] (n=402) | 90.2 [85.6, 94.4] (n=75) |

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
| `q36_canon_main@400` | natural | 71.4 [69.0, 73.7] (n=392) | 65.1 [62.5, 68.0] (n=426) | 61.0 [57.0, 64.5] (n=164) |
| `q36_canon_main@400` | naturalx | 68.7 [66.2, 71.4] (n=390) | 65.7 [63.1, 68.6] (n=386) | 61.5 [56.9, 65.9] (n=137) |
| `q36_canon_main@800` | natural | 75.5 [73.1, 78.2] (n=392) | 70.2 [67.4, 72.9] (n=426) | 64.6 [59.9, 69.0] (n=164) |
| `q36_canon_main@800` | naturalx | 74.0 [71.4, 76.7] (n=390) | 70.9 [68.3, 73.9] (n=386) | 70.2 [65.6, 74.7] (n=137) |
| `q36_canon_n300` | natural | 60.1 [58.2, 61.8] (n=392) | 51.4 [49.8, 53.1] (n=426) | 38.9 [35.7, 42.2] (n=164) |
| `q36_canon_n300` | naturalx | 61.4 [59.5, 63.4] (n=390) | 51.5 [49.5, 53.4] (n=386) | 36.3 [32.2, 40.0] (n=137) |
| `q36_canon_n30k` | natural | 65.8 [63.5, 68.4] (n=392) | 61.5 [58.7, 64.4] (n=426) | 56.9 [52.2, 61.1] (n=164) |
| `q36_canon_n30k` | naturalx | 66.2 [63.5, 68.7] (n=390) | 63.0 [60.2, 66.2] (n=386) | 56.0 [51.2, 61.2] (n=137) |
| `q36_canon_n3k` | natural | 68.0 [65.6, 70.6] (n=392) | 56.8 [54.4, 59.1] (n=426) | 42.5 [38.3, 46.5] (n=164) |
| `q36_canon_n3k` | naturalx | 66.5 [63.7, 69.2] (n=390) | 55.2 [52.7, 57.7] (n=386) | 41.9 [36.6, 46.9] (n=137) |
| `q36_canon_plusml` | natural | 71.7 [69.0, 74.3] (n=392) | 60.5 [57.6, 63.1] (n=426) | 51.6 [47.0, 55.8] (n=164) |
| `q36_canon_plusml` | naturalx | 68.2 [65.6, 70.8] (n=390) | 63.4 [61.0, 66.4] (n=386) | 50.2 [45.9, 54.9] (n=137) |
| `q36_canon_plusnat` | natural | 72.3 [69.8, 75.0] (n=392) | 67.1 [64.5, 70.0] (n=426) | 59.8 [54.9, 64.9] (n=164) |
| `q36_canon_plusnat` | naturalx | 67.6 [64.7, 70.3] (n=390) | 68.3 [65.6, 71.3] (n=386) | 62.4 [57.7, 67.0] (n=137) |
| `q36_canon_plusnat2` | natural | 67.8 [65.1, 70.5] (n=392) | 63.7 [61.0, 66.4] (n=426) | 58.4 [53.5, 63.3] (n=164) |
| `q36_canon_plusnat2` | naturalx | 67.3 [64.7, 69.8] (n=390) | 63.0 [60.2, 66.0] (n=386) | 54.7 [50.5, 59.6] (n=137) |
| `q36_canon_r64` | natural | 64.2 [61.6, 66.6] (n=392) | 62.9 [60.4, 65.5] (n=426) | 58.4 [53.8, 62.4] (n=164) |
| `q36_canon_shuf` | natural | 49.9 [49.5, 50.4] (n=392) | 49.8 [49.3, 50.2] (n=426) | 49.2 [48.6, 49.8] (n=164) |
| `q36_e2c_from_canon200_keepopt` | natural | 70.7 [68.3, 73.3] (n=392) | 63.4 [61.0, 65.8] (n=426) | 61.6 [57.4, 65.4] (n=164) |
| `q36_mix_from_canon200` | natural | 70.5 [67.9, 73.4] (n=392) | 65.5 [63.0, 68.0] (n=426) | 64.3 [59.2, 68.4] (n=164) |
| `q36_mixc_from_canon200` | natural | 70.6 [68.0, 73.2] (n=392) | 65.8 [63.3, 68.5] (n=426) | 65.1 [60.2, 69.4] (n=164) |
| `q36_mixc_from_canon200` | naturalx | 69.2 [66.5, 71.8] (n=390) | 65.7 [62.9, 68.6] (n=386) | 62.3 [57.8, 67.1] (n=137) |
| `q36_mixc_from_canon200@50` | natural | 72.2 [69.5, 74.9] (n=392) | 67.1 [64.4, 70.0] (n=426) | 64.1 [58.8, 68.3] (n=164) |
| `q36_mixc_from_canon800` | natural | 76.8 [74.3, 79.6] (n=392) | 70.8 [68.2, 73.8] (n=426) | 66.1 [61.4, 70.8] (n=164) |
| `q36_mixc_from_plusnat` | natural | 72.6 [70.1, 75.5] (n=392) | 68.5 [65.4, 71.4] (n=426) | 63.8 [59.0, 68.2] (n=164) |
| `q36_mixc_long` | natural | 69.3 [66.7, 72.1] (n=392) | 64.9 [62.3, 67.6] (n=426) | 65.1 [60.3, 69.4] (n=164) |
| `q36_mixc_long@100` | natural | 69.6 [67.0, 72.4] (n=392) | 64.6 [62.0, 67.4] (n=426) | 66.2 [61.1, 70.6] (n=164) |
| `q36_mixc_long@200` | natural | 69.2 [66.6, 71.9] (n=392) | 64.4 [61.8, 67.3] (n=426) | 63.2 [59.2, 67.0] (n=164) |
| `q36_mixc_scratch` | natural | 68.3 [66.3, 70.5] (n=392) | 57.3 [55.1, 59.8] (n=426) | 41.7 [37.2, 45.9] (n=164) |
| `q36_mixc_scratch350` | natural | 70.5 [68.3, 73.1] (n=392) | 64.0 [61.3, 66.7] (n=426) | 60.9 [56.2, 65.0] (n=164) |
| `q36_natonly` | natural | 70.3 [68.2, 72.5] (n=392) | 55.1 [52.8, 57.4] (n=426) | 39.0 [34.5, 43.2] (n=164) |
| `q36_natonly` | naturalx | 72.4 [69.9, 74.7] (n=390) | 51.2 [48.8, 53.5] (n=386) | 40.0 [36.1, 43.7] (n=137) |
| `q38_canon_main@100` | natural | 61.9 [59.4, 64.1] (n=390) | 60.1 [57.6, 62.8] (n=386) | 50.7 [46.2, 55.3] (n=137) |
| `q38_canon_main@100` | naturalx | 61.9 [59.5, 64.3] (n=392) | 59.8 [57.2, 62.5] (n=426) | 55.9 [52.2, 59.9] (n=164) |
| `q38_canon_main@200` | natural | 60.0 [57.7, 62.2] (n=390) | 61.1 [58.7, 63.7] (n=386) | 58.3 [54.7, 62.2] (n=137) |
| `q38_canon_main@200` | naturalx | 61.3 [59.2, 63.7] (n=392) | 60.9 [58.8, 63.0] (n=426) | 56.4 [52.9, 59.9] (n=164) |
| `q38_canon_main@400` | natural | 66.0 [63.3, 68.3] (n=390) | 64.8 [62.3, 67.5] (n=386) | 61.6 [57.0, 65.9] (n=137) |
| `q38_canon_main@400` | naturalx | 67.3 [64.8, 69.8] (n=392) | 64.7 [62.5, 67.4] (n=426) | 59.8 [56.5, 63.4] (n=164) |
| `q38_canon_plusnat` | natural | 65.7 [62.7, 68.3] (n=390) | 63.8 [60.9, 66.8] (n=386) | 63.6 [59.6, 67.9] (n=137) |
| `q38_canon_plusnat` | naturalx | 68.2 [65.3, 70.8] (n=392) | 66.0 [63.7, 68.5] (n=426) | 61.8 [58.1, 65.4] (n=164) |
| `q38_mixc_from_canon200` | natural | 64.4 [61.7, 67.0] (n=390) | 64.0 [61.4, 66.9] (n=386) | 63.0 [58.7, 67.8] (n=137) |
| `q38_mixc_scratch250` | natural | 62.0 [59.4, 64.2] (n=390) | 59.7 [56.8, 62.9] (n=386) | 58.0 [53.7, 62.5] (n=137) |

- non-neural, rule: some adjacent pair is a merge rule (no training): more 87.6 [85.5, 89.8] (n=392); equal 50.8 [50.2, 51.4] (n=426); fewer 50.6 [50.0, 51.5] (n=164)
- non-neural, logistic regression, token ids; trained on synthetic (60k strings): more 55.9 [52.9, 58.2] (n=392); equal 51.3 [49.0, 53.5] (n=426); fewer 42.7 [38.7, 47.0] (n=164)
- non-neural, logistic regression, + characters; trained on synthetic (60k strings): more 62.6 [59.9, 65.1] (n=392); equal 55.8 [53.2, 58.2] (n=426); fewer 51.5 [46.6, 56.6] (n=164)
- non-neural, logistic regression, + vocabulary facts; trained on synthetic (60k strings): more 89.8 [87.2, 92.2] (n=392); equal 56.5 [54.1, 59.0] (n=426); fewer 59.8 [56.2, 63.7] (n=164)
- non-neural, logistic regression, + merge-table facts; trained on synthetic (60k strings): more 86.1 [83.8, 88.3] (n=392); equal 60.7 [58.5, 62.8] (n=426); fewer 61.6 [57.9, 65.2] (n=164)
- non-neural, logistic regression, + merge-table facts; trained on synthetic (3k strings): more 84.6 [81.8, 87.0] (n=392); equal 54.6 [52.6, 56.9] (n=426); fewer 53.4 [50.4, 56.4] (n=164)
- non-neural, logistic regression, + merge-table facts; trained on natural train spans only: more 79.3 [76.7, 82.1] (n=392); equal 56.1 [53.1, 59.0] (n=426); fewer 60.4 [55.5, 64.6] (n=164)
- non-neural, logistic regression, + merge-table facts; trained on synthetic 60k + natural train spans x5: more 86.9 [84.6, 88.9] (n=392); equal 61.6 [58.6, 64.6] (n=426); fewer 64.3 [60.7, 68.0] (n=164)

### Natural spans: what kind of cut the model made, and in which task

`pure split`: the native cut only adds boundaries to the canonical one (e.g. `S|ock` for `Sock`); `pure merge`: it only removes boundaries; `moved`: at least one boundary sits elsewhere. Accuracy on single sequences, own-model spans.

| detector | pure split | pure merge | moved boundaries |
|---|---|---|---|
| `base_q36` | 50.3 [49.4, 51.2] (n=297) | - | 49.6 [49.1, 50.3] (n=685) |
| `base_q38` | 50.5 [50.0, 51.0] (n=316) | - | 50.2 [49.9, 50.5] (n=597) |
| `q36_canon_fresh` | 65.6 [62.8, 68.2] (n=297) | - | 61.5 [59.4, 63.7] (n=685) |
| `q36_canon_main@100` | 64.8 [61.9, 67.8] (n=297) | - | 59.9 [57.6, 62.0] (n=685) |
| `q36_canon_main@200` | 71.1 [68.2, 74.1] (n=297) | - | 62.6 [60.3, 64.6] (n=685) |
| `q36_canon_main@400` | 73.5 [70.6, 76.2] (n=297) | - | 64.1 [62.1, 66.0] (n=685) |
| `q36_canon_main@800` | 78.0 [74.8, 80.8] (n=297) | - | 68.5 [66.4, 70.5] (n=685) |
| `q36_canon_n300` | 61.2 [59.2, 63.3] (n=297) | - | 49.1 [47.7, 50.5] (n=685) |
| `q36_canon_n30k` | 66.7 [63.8, 69.5] (n=297) | - | 60.6 [58.5, 62.8] (n=685) |
| `q36_canon_n3k` | 70.2 [67.2, 73.0] (n=297) | - | 54.0 [52.1, 55.9] (n=685) |
| `q36_canon_plusml` | 72.4 [69.5, 75.2] (n=297) | - | 59.6 [57.3, 61.7] (n=685) |
| `q36_canon_plusnat` | 73.6 [70.5, 76.3] (n=297) | - | 65.5 [63.4, 67.9] (n=685) |
| `q36_canon_plusnat2` | 68.4 [65.6, 71.0] (n=297) | - | 62.7 [60.8, 64.9] (n=685) |
| `q36_canon_r64` | 65.0 [62.0, 67.8] (n=297) | - | 61.7 [59.6, 63.8] (n=685) |
| `q36_canon_shuf` | 50.0 [49.5, 50.6] (n=297) | - | 49.6 [49.3, 50.0] (n=685) |
| `q36_e2c_from_canon200_keepopt` | 73.1 [70.3, 75.7] (n=297) | - | 63.0 [61.1, 64.7] (n=685) |
| `q36_mix_from_canon200` | 72.7 [69.4, 75.8] (n=297) | - | 64.9 [62.8, 66.8] (n=685) |
| `q36_mixc_from_canon200` | 72.4 [69.2, 75.4] (n=297) | - | 65.5 [63.5, 67.4] (n=685) |
| `q36_mixc_from_canon200@50` | 74.9 [72.1, 77.8] (n=297) | - | 65.9 [63.8, 67.9] (n=685) |
| `q36_mixc_from_canon800` | 79.5 [76.3, 82.5] (n=297) | - | 69.3 [67.3, 71.4] (n=685) |
| `q36_mixc_from_plusnat` | 73.9 [70.8, 76.9] (n=297) | - | 67.4 [65.1, 69.9] (n=685) |
| `q36_mixc_long` | 70.9 [67.8, 73.8] (n=297) | - | 64.8 [62.6, 66.9] (n=685) |
| `q36_mixc_long@100` | 71.7 [68.4, 74.8] (n=297) | - | 64.8 [62.7, 66.8] (n=685) |
| `q36_mixc_long@200` | 70.9 [67.9, 73.7] (n=297) | - | 64.0 [61.9, 66.0] (n=685) |
| `q36_mixc_scratch` | 68.5 [66.0, 70.9] (n=297) | - | 55.0 [52.9, 57.1] (n=685) |
| `q36_mixc_scratch350` | 72.3 [69.3, 75.2] (n=297) | - | 63.4 [61.3, 65.4] (n=685) |
| `q36_natonly` | 70.3 [67.7, 72.5] (n=297) | - | 53.4 [51.4, 55.4] (n=685) |
| `q38_canon_main@100` | 62.2 [59.8, 64.8] (n=316) | - | 58.0 [55.7, 60.2] (n=597) |
| `q38_canon_main@200` | 61.7 [59.4, 64.3] (n=316) | - | 59.4 [57.4, 61.4] (n=597) |
| `q38_canon_main@400` | 66.9 [64.2, 69.8] (n=316) | - | 63.7 [61.8, 65.6] (n=597) |
| `q38_canon_plusnat` | 66.6 [63.8, 69.6] (n=316) | - | 63.5 [61.3, 65.5] (n=597) |
| `q38_mixc_from_canon200` | 66.4 [63.7, 69.3] (n=316) | - | 62.8 [60.7, 64.9] (n=597) |
| `q38_mixc_scratch250` | 62.3 [59.7, 65.1] (n=316) | - | 59.4 [57.2, 61.6] (n=597) |

| detector | alt_caps_copy | chitchat | cjk_translate | code_python | factual | invent_word | misspell | pattern | pig_latin | portmanteau | remove_vowels | repeat_alnum | repeat_typos | rot13 | spell_backwards | translate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `base_q36` | - | - | - | - | - | 50.8 [49.2, 52.6] (106) | 52.2 [49.8, 54.9] (83) | - | 49.1 [48.0, 50.2] (200) | 49.5 [48.3, 50.5] (153) | 48.9 [47.1, 50.8] (76) | - | - | 50.2 [49.2, 51.4] (171) | 49.2 [48.1, 50.3] (159) | - |
| `base_q38` | - | - | - | - | - | 50.0 [49.3, 50.9] (58) | 50.9 [49.7, 52.4] (80) | 50.0 [48.8, 51.2] (21) | 50.0 [49.3, 50.5] (210) | 50.8 [50.1, 51.5] (131) | 50.2 [49.8, 50.9] (73) | - | - | 50.2 [49.8, 50.7] (167) | 50.2 [49.6, 50.9] (149) | - |
| `q36_canon_fresh` | - | - | - | - | - | 65.8 [60.9, 70.4] (106) | 67.5 [61.8, 73.0] (83) | - | 60.8 [57.3, 64.7] (200) | 56.2 [52.1, 60.3] (153) | 75.9 [70.4, 82.0] (76) | - | - | 61.5 [57.5, 66.1] (171) | 61.6 [57.8, 66.0] (159) | - |
| `q36_canon_main@100` | - | - | - | - | - | 64.2 [57.9, 69.5] (106) | 66.8 [61.0, 72.2] (83) | - | 61.0 [56.8, 64.8] (200) | 55.0 [50.4, 59.0] (153) | 71.9 [66.2, 78.2] (76) | - | - | 61.5 [57.9, 65.4] (171) | 58.9 [54.9, 63.4] (159) | - |
| `q36_canon_main@200` | - | - | - | - | - | 66.3 [60.6, 71.6] (106) | 68.3 [63.1, 74.2] (83) | - | 64.2 [60.7, 67.6] (200) | 58.2 [53.8, 62.1] (153) | 79.4 [73.8, 84.9] (76) | - | - | 64.4 [60.3, 68.7] (171) | 63.7 [59.8, 67.7] (159) | - |
| `q36_canon_main@400` | - | - | - | - | - | 68.7 [63.8, 73.8] (106) | 66.7 [60.6, 73.4] (83) | - | 65.5 [62.1, 68.9] (200) | 58.7 [55.4, 62.4] (153) | 82.8 [77.5, 88.2] (76) | - | - | 69.5 [65.8, 73.2] (171) | 64.5 [60.3, 68.8] (159) | - |
| `q36_canon_main@800` | - | - | - | - | - | 71.7 [66.3, 76.9] (106) | 67.9 [61.8, 73.9] (83) | - | 68.4 [64.6, 72.1] (200) | 62.2 [58.1, 66.2] (153) | 87.5 [82.8, 92.9] (76) | - | - | 75.4 [71.5, 79.3] (171) | 71.5 [67.0, 75.7] (159) | - |
| `q36_canon_n300` | - | - | - | - | - | 57.9 [53.3, 62.0] (106) | 56.8 [52.8, 61.7] (83) | - | 51.7 [49.3, 53.9] (200) | 47.7 [42.9, 51.5] (153) | 54.3 [50.1, 58.0] (76) | - | - | 53.2 [50.3, 56.3] (171) | 52.7 [50.9, 54.8] (159) | - |
| `q36_canon_n30k` | - | - | - | - | - | 65.5 [60.2, 71.0] (106) | 66.0 [59.6, 72.0] (83) | - | 61.8 [57.9, 65.9] (200) | 56.9 [52.3, 61.3] (153) | 76.8 [70.6, 82.9] (76) | - | - | 62.3 [58.4, 66.5] (171) | 57.9 [53.4, 61.9] (159) | - |
| `q36_canon_n3k` | - | - | - | - | - | 63.4 [57.8, 68.3] (106) | 61.4 [57.0, 65.8] (83) | - | 60.4 [57.1, 63.9] (200) | 50.8 [45.9, 55.8] (153) | 61.7 [56.1, 67.9] (76) | - | - | 59.9 [56.4, 63.5] (171) | 57.2 [53.9, 61.0] (159) | - |
| `q36_canon_plusml` | - | - | - | - | - | 66.9 [61.1, 72.5] (106) | 64.7 [58.3, 70.7] (83) | - | 64.0 [60.6, 67.3] (200) | 58.6 [54.3, 62.6] (153) | 77.5 [71.9, 83.4] (76) | - | - | 62.3 [58.3, 67.3] (171) | 59.4 [55.2, 63.9] (159) | - |
| `q36_canon_plusnat` | - | - | - | - | - | 70.6 [65.6, 75.9] (106) | 65.3 [59.1, 71.5] (83) | - | 69.0 [65.0, 72.5] (200) | 59.0 [54.8, 63.2] (153) | 79.9 [74.1, 85.8] (76) | - | - | 68.8 [64.2, 73.5] (171) | 65.9 [62.2, 70.5] (159) | - |
| `q36_canon_plusnat2` | - | - | - | - | - | 67.8 [63.1, 72.1] (106) | 65.2 [59.8, 70.6] (83) | - | 67.1 [63.3, 70.8] (200) | 58.7 [54.3, 62.9] (153) | 72.5 [66.7, 78.6] (76) | - | - | 65.7 [62.1, 69.4] (171) | 59.7 [54.9, 64.9] (159) | - |
| `q36_canon_r64` | - | - | - | - | - | 64.5 [59.1, 69.9] (106) | 65.9 [60.1, 72.0] (83) | - | 60.7 [57.2, 64.4] (200) | 56.3 [52.2, 60.2] (153) | 75.0 [69.2, 80.8] (76) | - | - | 63.8 [60.3, 68.1] (171) | 61.0 [57.0, 64.9] (159) | - |
| `q36_canon_shuf` | - | - | - | - | - | 50.0 [49.1, 50.9] (106) | 49.3 [48.2, 50.3] (83) | - | 49.8 [49.1, 50.5] (200) | 49.7 [49.1, 50.3] (153) | 49.6 [48.5, 50.7] (76) | - | - | 49.8 [49.1, 50.5] (171) | 49.7 [49.0, 50.4] (159) | - |
| `q36_e2c_from_canon200_keepopt` | - | - | - | - | - | 69.3 [64.4, 74.0] (106) | 68.8 [63.1, 74.9] (83) | - | 65.8 [62.8, 68.8] (200) | 59.6 [56.0, 63.2] (153) | 76.6 [70.6, 82.5] (76) | - | - | 67.1 [63.7, 71.2] (171) | 61.3 [58.3, 64.6] (159) | - |
| `q36_mix_from_canon200` | - | - | - | - | - | 70.0 [64.2, 75.1] (106) | 66.4 [60.5, 72.6] (83) | - | 69.1 [65.6, 72.4] (200) | 59.5 [55.4, 63.4] (153) | 79.1 [72.7, 84.9] (76) | - | - | 67.9 [64.0, 71.6] (171) | 63.0 [59.4, 66.7] (159) | - |
| `q36_mixc_from_canon200` | - | - | - | - | - | 70.0 [64.4, 75.3] (106) | 68.1 [61.9, 74.2] (83) | - | 69.1 [65.6, 72.6] (200) | 58.7 [55.0, 62.3] (153) | 79.8 [73.3, 85.9] (76) | - | - | 69.1 [65.1, 72.9] (171) | 63.4 [60.0, 67.3] (159) | - |
| `q36_mixc_from_canon200@50` | - | - | - | - | - | 69.8 [64.0, 75.2] (106) | 68.5 [62.8, 74.6] (83) | - | 71.3 [67.6, 74.7] (200) | 58.9 [53.9, 63.2] (153) | 82.7 [76.4, 88.9] (76) | - | - | 70.1 [65.8, 74.1] (171) | 64.4 [60.8, 68.5] (159) | - |
| `q36_mixc_from_canon800` | - | - | - | - | - | 73.5 [67.8, 78.9] (106) | 71.9 [66.0, 78.0] (83) | - | 69.1 [65.1, 72.8] (200) | 62.6 [57.9, 66.8] (153) | 86.0 [81.4, 90.6] (76) | - | - | 78.1 [74.5, 81.8] (171) | 70.2 [65.9, 74.4] (159) | - |
| `q36_mixc_from_plusnat` | - | - | - | - | - | 72.9 [67.6, 78.1] (106) | 65.5 [59.3, 71.7] (83) | - | 69.3 [65.1, 73.0] (200) | 59.5 [55.2, 63.9] (153) | 84.8 [79.9, 90.0] (76) | - | - | 69.7 [65.4, 74.6] (171) | 68.0 [64.1, 72.9] (159) | - |
| `q36_mixc_long` | - | - | - | - | - | 70.0 [64.6, 75.1] (106) | 66.5 [60.7, 72.8] (83) | - | 68.0 [64.2, 71.4] (200) | 57.7 [53.5, 61.3] (153) | 79.6 [73.5, 85.5] (76) | - | - | 67.5 [63.9, 71.3] (171) | 63.4 [59.4, 67.8] (159) | - |
| `q36_mixc_long@100` | - | - | - | - | - | 69.3 [63.6, 74.6] (106) | 66.0 [59.7, 72.2] (83) | - | 67.7 [63.9, 71.2] (200) | 58.5 [54.2, 62.7] (153) | 78.1 [71.7, 83.8] (76) | - | - | 69.6 [65.3, 73.4] (171) | 63.3 [59.3, 67.3] (159) | - |
| `q36_mixc_long@200` | - | - | - | - | - | 69.7 [64.5, 75.2] (106) | 67.0 [60.9, 73.2] (83) | - | 66.2 [62.7, 69.3] (200) | 57.9 [54.2, 61.3] (153) | 78.0 [71.6, 83.8] (76) | - | - | 68.0 [64.3, 71.6] (171) | 62.2 [58.5, 66.1] (159) | - |
| `q36_mixc_scratch` | - | - | - | - | - | 64.9 [60.1, 69.2] (106) | 60.9 [55.6, 66.1] (83) | - | 62.0 [58.6, 65.9] (200) | 52.2 [47.8, 56.9] (153) | 59.1 [53.1, 65.7] (76) | - | - | 60.7 [56.8, 64.4] (171) | 57.6 [54.2, 61.4] (159) | - |
| `q36_mixc_scratch350` | - | - | - | - | - | 69.8 [65.0, 74.7] (106) | 66.6 [61.3, 72.1] (83) | - | 66.3 [62.4, 70.0] (200) | 60.0 [56.0, 64.2] (153) | 75.5 [69.9, 81.6] (76) | - | - | 68.8 [65.3, 72.6] (171) | 60.6 [56.3, 64.5] (159) | - |
| `q36_natonly` | - | - | - | - | - | 56.8 [52.4, 61.2] (106) | 62.3 [56.7, 67.9] (83) | - | 62.0 [58.2, 65.5] (200) | 53.9 [49.3, 58.5] (153) | 62.0 [55.3, 68.5] (76) | - | - | 57.7 [53.7, 62.1] (171) | 56.9 [52.6, 60.9] (159) | - |
| `q38_canon_main@100` | - | - | - | - | - | 55.3 [49.6, 60.8] (58) | 67.7 [61.0, 73.8] (80) | 61.9 [48.8, 75.0] (21) | 57.9 [54.5, 61.8] (210) | 54.5 [50.7, 58.5] (131) | 65.9 [59.5, 72.6] (73) | - | - | 59.4 [55.3, 63.6] (167) | 59.6 [55.1, 63.4] (149) | - |
| `q38_canon_main@200` | - | - | - | - | - | 57.9 [52.7, 63.4] (58) | 69.2 [62.3, 75.3] (80) | 70.6 [55.9, 81.7] (21) | 59.5 [56.2, 63.0] (210) | 53.7 [50.3, 57.6] (131) | 66.0 [60.6, 71.3] (73) | - | - | 57.8 [54.8, 61.1] (167) | 60.9 [56.7, 64.8] (149) | - |
| `q38_canon_main@400` | - | - | - | - | - | 67.7 [60.6, 74.1] (58) | 67.9 [60.3, 74.1] (80) | 81.3 [70.6, 89.9] (21) | 60.5 [57.8, 63.6] (210) | 58.0 [54.5, 61.3] (131) | 76.9 [70.5, 82.9] (73) | - | - | 62.6 [59.0, 66.1] (167) | 65.7 [61.7, 69.4] (149) | - |
| `q38_canon_plusnat` | - | - | - | - | - | 68.4 [61.5, 75.6] (58) | 70.9 [64.3, 76.8] (80) | 79.0 [67.9, 89.3] (21) | 63.3 [60.1, 66.7] (210) | 58.5 [54.1, 63.0] (131) | 65.4 [60.1, 71.5] (73) | - | - | 63.3 [59.4, 67.5] (167) | 63.0 [58.8, 67.2] (149) | - |
| `q38_mixc_from_canon200` | - | - | - | - | - | 69.0 [61.8, 75.4] (58) | 68.3 [61.4, 74.6] (80) | 77.8 [67.0, 86.5] (21) | 62.0 [58.4, 65.3] (210) | 56.0 [51.8, 60.1] (131) | 68.9 [63.5, 74.5] (73) | - | - | 61.8 [57.8, 65.9] (167) | 66.2 [62.1, 70.2] (149) | - |
| `q38_mixc_scratch250` | - | - | - | - | - | 59.2 [52.1, 65.7] (58) | 66.5 [59.7, 72.5] (80) | 77.8 [65.7, 88.5] (21) | 59.7 [56.1, 63.3] (210) | 51.4 [47.0, 55.7] (131) | 63.7 [57.6, 69.9] (73) | - | - | 60.6 [56.0, 64.6] (167) | 60.5 [56.5, 64.5] (149) | - |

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
| `q36_canon_main@100` | own | single | 55.2 [51.4, 58.8] (n=281) | 63.7 [60.1, 67.0] (n=227) | 60.5 [56.6, 64.3] (n=190) | 66.2 [62.8, 69.3] (n=284) |
| `q36_canon_main@100` | own | within-pair | 56.9 [51.1, 62.0] (n=281) | 68.9 [63.3, 74.8] (n=227) | 69.8 [63.5, 75.4] (n=190) | 77.9 [73.2, 82.2] (n=284) |
| `q36_canon_main@100` | other | single | 47.4 [41.8, 53.7] (n=64) | 58.1 [53.9, 63.0] (n=125) | 57.9 [53.5, 62.4] (n=129) | 63.5 [61.2, 65.6] (n=595) |
| `q36_canon_main@100` | other | within-pair | 40.1 [30.3, 50.9] (n=64) | 62.7 [55.4, 70.7] (n=125) | 63.2 [55.4, 71.1] (n=129) | 72.0 [68.3, 75.3] (n=595) |
| `q36_canon_main@200` | own | single | 57.5 [54.5, 60.6] (n=281) | 64.5 [61.0, 67.8] (n=227) | 68.4 [63.7, 72.3] (n=190) | 71.1 [67.7, 74.4] (n=284) |
| `q36_canon_main@200` | own | within-pair | 61.4 [55.4, 67.0] (n=281) | 68.9 [63.3, 74.2] (n=227) | 77.5 [71.1, 83.5] (n=190) | 82.0 [77.6, 86.2] (n=284) |
| `q36_canon_main@200` | other | single | 51.8 [46.0, 58.3] (n=64) | 59.3 [54.9, 64.3] (n=125) | 60.6 [55.8, 65.1] (n=129) | 67.7 [65.4, 69.8] (n=595) |
| `q36_canon_main@200` | other | within-pair | 52.1 [40.6, 62.8] (n=64) | 67.6 [59.1, 76.0] (n=125) | 70.0 [61.6, 77.7] (n=129) | 74.2 [70.6, 77.6] (n=595) |
| `q36_canon_main@400` | own | single | 58.8 [56.0, 61.9] (n=281) | 67.7 [64.1, 70.9] (n=227) | 71.1 [67.0, 75.0] (n=190) | 71.7 [68.4, 74.8] (n=284) |
| `q36_canon_main@400` | own | within-pair | 64.2 [58.7, 69.8] (n=281) | 75.3 [70.1, 80.5] (n=227) | 81.5 [75.8, 86.5] (n=190) | 84.3 [80.2, 88.2] (n=284) |
| `q36_canon_main@400` | other | single | 56.1 [50.1, 62.4] (n=64) | 60.7 [56.3, 65.7] (n=125) | 64.2 [59.5, 68.5] (n=129) | 69.1 [66.9, 71.0] (n=595) |
| `q36_canon_main@400` | other | within-pair | 57.0 [46.0, 68.2] (n=64) | 67.2 [59.1, 76.0] (n=125) | 75.2 [68.0, 81.9] (n=129) | 77.8 [74.6, 81.1] (n=595) |
| `q36_canon_main@800` | own | single | 63.2 [59.8, 66.5] (n=281) | 69.9 [66.6, 73.5] (n=227) | 75.4 [70.8, 79.2] (n=190) | 78.1 [75.1, 81.7] (n=284) |
| `q36_canon_main@800` | own | within-pair | 69.5 [63.6, 74.5] (n=281) | 76.4 [71.0, 81.1] (n=227) | 84.0 [79.1, 88.5] (n=190) | 87.9 [84.0, 91.8] (n=284) |
| `q36_canon_main@800` | other | single | 59.4 [52.9, 65.9] (n=64) | 66.1 [60.7, 71.2] (n=125) | 69.8 [65.2, 74.2] (n=129) | 75.3 [73.1, 77.5] (n=595) |
| `q36_canon_main@800` | other | within-pair | 59.6 [48.7, 71.2] (n=64) | 73.9 [66.0, 81.2] (n=125) | 72.9 [66.1, 79.8] (n=129) | 83.2 [80.3, 86.0] (n=595) |
| `q36_canon_plusnat` | own | single | 61.7 [58.5, 64.5] (n=281) | 65.1 [61.3, 69.2] (n=227) | 71.4 [67.0, 75.5] (n=190) | 74.2 [71.1, 77.2] (n=284) |
| `q36_canon_plusnat` | own | within-pair | 69.4 [63.8, 74.3] (n=281) | 72.3 [66.8, 78.5] (n=227) | 75.6 [69.9, 81.4] (n=190) | 83.9 [79.6, 87.8] (n=284) |
| `q36_canon_plusnat` | other | single | 54.6 [48.4, 60.7] (n=64) | 63.3 [58.7, 67.8] (n=125) | 63.5 [58.3, 68.2] (n=129) | 70.1 [67.8, 72.1] (n=595) |
| `q36_canon_plusnat` | other | within-pair | 53.6 [43.0, 65.1] (n=64) | 65.9 [58.2, 73.6] (n=125) | 73.0 [65.4, 80.2] (n=129) | 79.6 [76.3, 82.6] (n=595) |
| `q36_mixc_from_canon200` | own | single | 60.0 [56.7, 62.8] (n=281) | 66.2 [62.8, 69.8] (n=227) | 71.7 [67.5, 75.6] (n=190) | 73.7 [70.6, 76.9] (n=284) |
| `q36_mixc_from_canon200` | own | within-pair | 66.8 [60.9, 72.2] (n=281) | 74.9 [70.2, 80.3] (n=227) | 78.7 [73.1, 83.9] (n=190) | 83.7 [79.7, 87.3] (n=284) |
| `q36_mixc_from_canon200` | other | single | 53.1 [46.7, 60.2] (n=64) | 62.7 [58.2, 67.1] (n=125) | 63.2 [58.2, 67.6] (n=129) | 69.7 [67.7, 72.2] (n=595) |
| `q36_mixc_from_canon200` | other | within-pair | 48.7 [38.5, 58.9] (n=64) | 67.6 [60.2, 75.1] (n=125) | 70.5 [62.4, 78.2] (n=129) | 77.4 [73.9, 80.5] (n=595) |
| `q36_mixc_from_canon800` | own | single | 64.2 [60.5, 67.4] (n=281) | 70.4 [67.0, 74.2] (n=227) | 77.1 [73.1, 80.6] (n=190) | 78.9 [75.7, 82.2] (n=284) |
| `q36_mixc_from_canon800` | own | within-pair | 70.9 [65.7, 75.8] (n=281) | 78.4 [73.2, 83.1] (n=227) | 88.2 [83.4, 92.3] (n=190) | 88.8 [85.0, 92.5] (n=284) |
| `q36_natonly` | own | single | 54.6 [51.1, 57.8] (n=281) | 58.0 [53.9, 61.4] (n=227) | 61.4 [57.8, 64.9] (n=190) | 60.8 [58.0, 63.5] (n=284) |
| `q36_natonly` | own | within-pair | 57.4 [51.9, 62.0] (n=281) | 63.2 [57.2, 69.3] (n=227) | 66.8 [61.3, 72.8] (n=190) | 70.4 [65.6, 75.2] (n=284) |
| `q36_natonly` | other | single | 53.0 [46.0, 59.6] (n=64) | 55.8 [51.1, 60.7] (n=125) | 55.2 [50.6, 60.5] (n=129) | 60.5 [58.2, 62.5] (n=595) |
| `q36_natonly` | other | within-pair | 49.2 [38.0, 60.3] (n=64) | 62.1 [54.9, 70.1] (n=125) | 62.9 [55.7, 70.8] (n=129) | 67.3 [63.9, 70.5] (n=595) |
| `q38_canon_main@100` | own | single | 56.5 [53.3, 60.1] (n=226) | 59.6 [55.7, 63.5] (n=218) | 56.0 [52.0, 59.7] (n=172) | 63.7 [61.1, 66.5] (n=297) |
| `q38_canon_main@100` | own | within-pair | 55.8 [50.0, 62.3] (n=226) | 64.4 [58.0, 70.2] (n=218) | 59.4 [52.7, 67.2] (n=172) | 73.2 [68.7, 77.5] (n=297) |
| `q38_canon_main@100` | other | single | 51.1 [44.9, 56.8] (n=68) | 54.0 [50.0, 58.5] (n=122) | 61.3 [57.4, 65.1] (n=130) | 61.8 [59.8, 63.9] (n=662) |
| `q38_canon_main@100` | other | within-pair | 54.9 [42.4, 65.4] (n=68) | 48.6 [39.7, 57.4] (n=122) | 65.8 [58.1, 72.7] (n=130) | 67.9 [64.7, 71.0] (n=662) |
| `q38_canon_main@200` | own | single | 57.1 [54.1, 60.1] (n=226) | 59.8 [56.7, 63.1] (n=218) | 57.5 [54.5, 60.8] (n=172) | 64.4 [61.7, 67.0] (n=297) |
| `q38_canon_main@200` | own | within-pair | 64.7 [58.8, 70.2] (n=226) | 69.3 [64.0, 75.3] (n=218) | 60.5 [53.4, 67.2] (n=172) | 72.8 [68.0, 77.2] (n=297) |
| `q38_canon_main@200` | other | single | 55.3 [49.7, 60.3] (n=68) | 54.5 [51.4, 58.3] (n=122) | 59.0 [55.2, 63.0] (n=130) | 62.1 [59.9, 64.0] (n=662) |
| `q38_canon_main@200` | other | within-pair | 66.2 [54.9, 76.0] (n=68) | 57.0 [48.3, 65.7] (n=122) | 71.8 [64.4, 79.4] (n=130) | 71.3 [67.8, 74.2] (n=662) |
| `q38_canon_main@400` | own | single | 62.2 [59.1, 65.3] (n=226) | 62.7 [59.6, 66.2] (n=218) | 60.4 [56.5, 63.9] (n=172) | 70.9 [68.2, 73.7] (n=297) |
| `q38_canon_main@400` | own | within-pair | 72.9 [67.1, 78.1] (n=226) | 73.9 [68.6, 79.9] (n=218) | 67.3 [61.2, 74.0] (n=172) | 82.5 [78.5, 86.6] (n=297) |
| `q38_canon_main@400` | other | single | 58.5 [52.9, 63.7] (n=68) | 56.7 [53.0, 60.6] (n=122) | 63.4 [58.8, 67.8] (n=130) | 67.4 [65.6, 69.2] (n=662) |
| `q38_canon_main@400` | other | within-pair | 65.7 [54.9, 75.0] (n=68) | 64.5 [56.6, 73.0] (n=122) | 73.6 [66.2, 80.0] (n=130) | 78.3 [74.9, 81.1] (n=662) |
| `q38_canon_plusnat` | own | single | 61.5 [58.0, 64.5] (n=226) | 63.0 [59.4, 66.5] (n=218) | 61.7 [57.2, 66.0] (n=172) | 69.6 [66.8, 72.5] (n=297) |
| `q38_canon_plusnat` | own | within-pair | 70.6 [65.2, 76.3] (n=226) | 71.9 [66.4, 77.1] (n=218) | 65.8 [60.0, 73.0] (n=172) | 79.1 [74.7, 83.6] (n=297) |
| `q38_canon_plusnat` | other | single | 55.0 [49.9, 59.9] (n=68) | 61.1 [56.8, 65.4] (n=122) | 67.0 [62.3, 71.7] (n=130) | 68.1 [65.9, 70.2] (n=662) |
| `q38_canon_plusnat` | other | within-pair | 57.8 [46.6, 68.6] (n=68) | 63.4 [55.3, 71.3] (n=122) | 76.9 [69.5, 83.1] (n=130) | 75.9 [73.0, 79.0] (n=662) |
| `q38_mixc_from_canon200` | own | single | 61.5 [58.3, 65.0] (n=226) | 63.3 [59.7, 66.8] (n=218) | 60.9 [57.4, 64.7] (n=172) | 68.3 [65.4, 71.2] (n=297) |
| `q38_mixc_from_canon200` | own | within-pair | 69.2 [63.6, 75.0] (n=226) | 72.2 [67.5, 77.9] (n=218) | 63.9 [57.0, 71.5] (n=172) | 77.8 [72.8, 82.4] (n=297) |

### Model-likely cuts by how much the UNTRAINED model prefers the wrong cut

Held-out synthetic strings; log-probability of the best non-canonical cut minus the canonical cut when the string is the model's own reply.

| detector | metric | wrong cut preferred (> 0) | -2 to 0 | -5 to -2 | canonical preferred by > 5 nats |
|---|---|---|---|---|---|
| `base_q36` | single | 49.0 [47.9, 50.0] (n=269) | 50.4 [49.4, 51.5] (n=267) | 50.4 [49.8, 51.1] (n=656) | 51.3 [50.8, 51.7] (n=1808) |
| `base_q36` | within-pair | 49.1 [45.6, 52.4] (n=269) | 50.2 [46.8, 53.3] (n=267) | 51.5 [49.5, 53.6] (n=656) | 55.3 [54.0, 56.5] (n=1808) |
| `base_q38` | single | 50.3 [49.6, 51.0] (n=155) | 50.1 [49.5, 50.8] (n=173) | 50.0 [49.7, 50.3] (n=523) | 50.3 [50.1, 50.5] (n=2149) |
| `base_q38` | within-pair | 52.9 [48.4, 57.4] (n=155) | 50.5 [46.8, 54.5] (n=173) | 48.8 [46.3, 51.4] (n=523) | 53.2 [51.8, 54.3] (n=2149) |
| `q36_canon_main@100` | single | 71.7 [68.5, 75.1] (n=269) | 70.5 [67.1, 73.7] (n=267) | 79.6 [77.7, 81.3] (n=656) | 88.1 [87.2, 89.1] (n=1808) |
| `q36_canon_main@100` | within-pair | 80.9 [76.8, 85.4] (n=269) | 78.2 [73.4, 82.8] (n=267) | 90.4 [88.2, 92.4] (n=656) | 95.5 [94.7, 96.3] (n=1808) |
| `q36_canon_main@200` | single | 77.0 [73.5, 80.2] (n=269) | 79.7 [76.6, 82.5] (n=267) | 85.5 [83.8, 87.1] (n=656) | 92.4 [91.6, 93.2] (n=1808) |
| `q36_canon_main@200` | within-pair | 85.0 [80.7, 88.8] (n=269) | 89.3 [86.1, 92.7] (n=267) | 93.0 [91.1, 94.8] (n=656) | 97.1 [96.4, 97.8] (n=1808) |
| `q36_canon_main@400` | single | 78.8 [75.4, 82.1] (n=269) | 83.2 [79.9, 86.0] (n=267) | 87.9 [86.2, 89.5] (n=656) | 93.5 [92.7, 94.2] (n=1808) |
| `q36_canon_main@400` | within-pair | 86.5 [82.4, 90.4] (n=269) | 90.5 [87.1, 93.5] (n=267) | 94.6 [92.9, 96.2] (n=656) | 98.0 [97.3, 98.6] (n=1808) |
| `q36_canon_main@800` | single | 83.6 [80.3, 86.5] (n=269) | 88.8 [86.2, 91.5] (n=267) | 92.0 [90.5, 93.5] (n=656) | 95.6 [94.9, 96.3] (n=1808) |
| `q36_canon_main@800` | within-pair | 89.5 [85.7, 93.1] (n=269) | 94.3 [91.4, 96.9] (n=267) | 96.1 [94.5, 97.6] (n=656) | 98.5 [97.9, 99.0] (n=1808) |
| `q36_canon_plusnat` | single | 76.2 [72.6, 79.8] (n=269) | 82.2 [79.3, 84.8] (n=267) | 87.6 [85.9, 89.1] (n=656) | 93.1 [92.4, 93.8] (n=1808) |
| `q36_canon_plusnat` | within-pair | 84.9 [80.7, 89.1] (n=269) | 93.4 [90.8, 96.0] (n=267) | 94.5 [92.5, 96.1] (n=656) | 97.6 [96.9, 98.2] (n=1808) |
| `q36_natonly` | single | 51.8 [48.8, 54.7] (n=269) | 52.3 [49.7, 55.0] (n=267) | 57.5 [55.4, 59.6] (n=656) | 62.2 [61.1, 63.2] (n=1808) |
| `q36_natonly` | within-pair | 49.6 [44.0, 54.3] (n=269) | 57.0 [52.1, 62.1] (n=267) | 66.6 [63.3, 69.8] (n=656) | 75.8 [73.8, 77.3] (n=1808) |
| `q38_canon_main@100` | single | 64.9 [60.1, 69.4] (n=155) | 67.8 [63.3, 72.7] (n=173) | 71.9 [69.5, 74.1] (n=523) | 86.3 [85.4, 87.2] (n=2149) |
| `q38_canon_main@100` | within-pair | 75.6 [69.4, 81.6] (n=155) | 73.6 [67.0, 80.4] (n=173) | 80.4 [77.2, 83.5] (n=523) | 94.8 [93.9, 95.6] (n=2149) |
| `q38_canon_main@200` | single | 70.9 [67.0, 74.8] (n=155) | 68.8 [64.7, 73.3] (n=173) | 72.9 [70.8, 74.7] (n=523) | 88.7 [87.8, 89.6] (n=2149) |
| `q38_canon_main@200` | within-pair | 78.2 [71.6, 83.8] (n=155) | 76.0 [70.1, 83.0] (n=173) | 82.3 [79.7, 85.4] (n=523) | 95.8 [94.9, 96.5] (n=2149) |
| `q38_canon_main@400` | single | 77.6 [73.0, 82.2] (n=155) | 73.0 [69.2, 77.0] (n=173) | 78.0 [75.7, 80.1] (n=523) | 91.0 [90.3, 91.8] (n=2149) |
| `q38_canon_main@400` | within-pair | 87.5 [82.0, 92.0] (n=155) | 82.3 [77.1, 87.7] (n=173) | 88.1 [85.7, 90.7] (n=523) | 97.4 [96.7, 98.1] (n=2149) |
| `q38_canon_plusnat` | single | 71.5 [66.2, 76.5] (n=155) | 72.1 [67.9, 76.5] (n=173) | 75.3 [73.0, 77.5] (n=523) | 90.1 [89.2, 90.9] (n=2149) |
| `q38_canon_plusnat` | within-pair | 80.4 [74.2, 86.2] (n=155) | 77.1 [70.7, 83.1] (n=173) | 85.0 [81.9, 88.0] (n=523) | 96.2 [95.4, 97.0] (n=2149) |

### `q36_canon_main@800`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 96.2 [95.5, 97.0] (n=2392) | 98.8 [98.4, 99.2] (n=2392) | 58.6 [51.2, 65.9] (n=158) | 86.5 [81.6, 91.8] (n=158) |
| 1k-10k | 90.6 [89.3, 92.1] (n=1413) | 97.6 [96.8, 98.3] (n=1413) | 42.0 [36.8, 46.7] (n=341) | 76.0 [71.5, 80.0] (n=341) |
| 10k-50k | 88.4 [86.2, 90.5] (n=885) | 96.2 [95.1, 97.4] (n=885) | 54.9 [49.1, 61.0] (n=242) | 78.4 [73.1, 83.7] (n=242) |
| 50k-150k | 83.1 [79.5, 87.0] (n=389) | 95.1 [92.7, 97.2] (n=389) | 62.0 [53.9, 70.2] (n=146) | 84.9 [79.3, 90.0] (n=146) |
| 150k+ (latest, rarest) | 74.3 [67.7, 80.6] (n=148) | 92.1 [87.7, 95.7] (n=148) | 57.2 [48.0, 66.1] (n=95) | 71.9 [62.8, 80.2] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 93.7 [91.7, 95.8] (n=473) | 97.7 [96.3, 98.9] (n=473) | 56.2 [42.5, 68.6] (n=51) | 83.3 [73.4, 92.2] (n=51) |
| 2k-20k | 90.5 [89.1, 92.0] (n=1740) | 97.3 [96.5, 98.0] (n=1740) | 53.5 [48.3, 59.0] (n=325) | 79.9 [75.8, 84.2] (n=325) |
| 20k-100k | 91.8 [90.7, 92.9] (n=2344) | 97.8 [97.2, 98.4] (n=2344) | 51.0 [46.7, 55.5] (n=472) | 77.6 [73.6, 80.9] (n=472) |
| 100k+ | 93.8 [91.9, 95.5] (n=670) | 97.5 [96.1, 98.5] (n=670) | 52.2 [44.3, 60.9] (n=134) | 81.6 [75.4, 87.8] (n=134) |

### `q36_canon_plusnat`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 91.5 [90.5, 92.6] (n=2392) | 97.4 [96.8, 98.0] (n=2392) | 50.7 [43.2, 58.4] (n=158) | 78.7 [73.5, 84.7] (n=158) |
| 1k-10k | 84.6 [82.8, 86.4] (n=1413) | 95.9 [94.9, 97.0] (n=1413) | 40.9 [35.7, 46.0] (n=341) | 69.6 [64.8, 73.8] (n=341) |
| 10k-50k | 82.5 [80.1, 85.2] (n=885) | 95.0 [93.6, 96.2] (n=885) | 56.1 [50.3, 62.9] (n=242) | 76.8 [71.7, 81.9] (n=242) |
| 50k-150k | 78.6 [74.9, 82.5] (n=389) | 94.7 [92.4, 96.9] (n=389) | 54.8 [47.0, 62.1] (n=146) | 83.6 [77.9, 89.7] (n=146) |
| 150k+ (latest, rarest) | 63.7 [56.5, 70.7] (n=148) | 91.9 [87.5, 95.9] (n=148) | 36.5 [27.5, 46.9] (n=95) | 75.4 [66.1, 84.0] (n=95) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 88.0 [85.1, 90.9] (n=473) | 98.0 [96.8, 99.2] (n=473) | 57.5 [44.1, 69.3] (n=51) | 87.6 [79.1, 96.1] (n=51) |
| 2k-20k | 85.0 [83.5, 86.7] (n=1740) | 95.8 [94.8, 96.6] (n=1740) | 45.4 [40.2, 50.7] (n=325) | 76.6 [72.5, 81.2] (n=325) |
| 20k-100k | 86.5 [85.0, 87.7] (n=2344) | 96.0 [95.1, 96.7] (n=2344) | 48.9 [44.8, 53.1] (n=472) | 73.2 [69.1, 76.9] (n=472) |
| 100k+ | 88.3 [85.9, 90.9] (n=670) | 97.1 [95.8, 98.2] (n=670) | 46.6 [39.2, 55.0] (n=134) | 76.1 [69.8, 83.1] (n=134) |

### `q38_canon_main@400`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 88.9 [87.6, 90.1] (n=2318) | 97.5 [96.9, 98.1] (n=2318) | 40.4 [32.8, 48.7] (n=132) | 79.3 [72.1, 86.2] (n=132) |
| 1k-10k | 80.4 [78.3, 82.4] (n=1407) | 95.7 [94.6, 96.6] (n=1407) | 34.4 [29.0, 39.7] (n=284) | 76.7 [71.9, 81.5] (n=284) |
| 10k-50k | 75.6 [73.0, 78.2] (n=939) | 94.6 [93.0, 95.8] (n=939) | 33.4 [28.3, 38.9] (n=289) | 74.5 [69.4, 79.0] (n=289) |
| 50k-150k | 70.3 [65.7, 74.2] (n=402) | 91.7 [89.1, 94.3] (n=402) | 41.3 [32.9, 49.9] (n=128) | 77.1 [69.1, 84.3] (n=128) |
| 150k+ (latest, rarest) | 59.1 [52.0, 66.6] (n=161) | 89.5 [84.9, 93.7] (n=161) | 20.6 [12.3, 29.2] (n=80) | 62.9 [52.9, 74.0] (n=80) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 83.9 [80.9, 87.1] (n=488) | 96.6 [94.9, 98.2] (n=488) | 54.3 [42.0, 67.8] (n=50) | 90.0 [80.0, 96.0] (n=50) |
| 2k-20k | 79.1 [77.3, 81.1] (n=1782) | 95.6 [94.7, 96.5] (n=1782) | 29.1 [24.3, 34.4] (n=294) | 72.5 [67.3, 77.4] (n=294) |
| 20k-100k | 82.5 [81.0, 84.1] (n=2304) | 95.9 [95.1, 96.7] (n=2304) | 35.5 [31.6, 39.8] (n=447) | 76.4 [72.8, 80.0] (n=447) |
| 100k+ | 85.4 [82.7, 87.9] (n=653) | 95.4 [93.8, 97.0] (n=653) | 37.2 [28.6, 46.3] (n=122) | 71.4 [64.0, 78.9] (n=122) |

### `q38_canon_plusnat`: accuracy by the priority of the merge rule the wrong cut violates

For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).

| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |
|---|---|---|---|---|
| no merge crosses (-1) | - | - | - | - |
| 0-1k (earliest, most frequent pairs) | 87.7 [86.3, 88.9] (n=2318) | 96.6 [95.9, 97.3] (n=2318) | 49.1 [41.0, 56.9] (n=132) | 75.8 [69.2, 82.3] (n=132) |
| 1k-10k | 78.1 [75.7, 79.9] (n=1407) | 93.9 [92.6, 95.1] (n=1407) | 38.7 [32.9, 43.4] (n=284) | 74.2 [69.6, 79.6] (n=284) |
| 10k-50k | 76.6 [74.0, 78.9] (n=939) | 92.0 [90.2, 93.6] (n=939) | 40.6 [35.5, 46.1] (n=289) | 71.6 [66.6, 76.6] (n=289) |
| 50k-150k | 64.5 [59.8, 68.8] (n=402) | 90.5 [87.6, 93.0] (n=402) | 44.1 [35.8, 52.9] (n=128) | 78.5 [71.7, 85.2] (n=128) |
| 150k+ (latest, rarest) | 48.9 [41.8, 56.4] (n=161) | 83.2 [77.7, 88.6] (n=161) | 20.0 [12.6, 28.5] (n=80) | 57.3 [46.9, 66.8] (n=80) |

| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |
|---|---|---|---|---|
| id < 2k | 81.4 [77.7, 84.5] (n=488) | 96.4 [94.8, 97.8] (n=488) | 51.0 [37.2, 64.0] (n=50) | 90.7 [80.7, 98.0] (n=50) |
| 2k-20k | 76.6 [74.6, 78.6] (n=1782) | 93.1 [92.0, 94.3] (n=1782) | 34.1 [29.2, 38.9] (n=294) | 71.4 [66.3, 76.1] (n=294) |
| 20k-100k | 81.0 [79.4, 82.5] (n=2304) | 94.3 [93.3, 95.2] (n=2304) | 42.2 [37.9, 47.1] (n=447) | 71.3 [67.6, 75.3] (n=447) |
| 100k+ | 85.8 [83.2, 88.2] (n=653) | 94.8 [92.9, 96.4] (n=653) | 41.1 [31.6, 50.4] (n=122) | 73.9 [66.2, 80.9] (n=122) |

### Distance between the string and the question

Unrelated text (user placement) or unrelated question/answer turns (assistant placement) between the string and the question; training used 0 to 4 units. 300 synthetic pairs (shift and plausible cuts of made-up and rare words) and 300 natural spans; single accuracy.

`q36_canon_main@400`

| filler units (median tokens from string to answer: user / assistant placement) | user turn, synthetic | user turn, natural | assistant turn, synthetic | assistant turn, natural |
|---|---|---|---|---|
| 0 (35 / 43) | 92.5 [90.5, 94.2] (n=300) | 67.8 [64.7, 71.3] (n=300) | 93.3 [91.5, 95.0] (n=300) | 67.9 [64.9, 71.0] (n=300) |
| 1 (53 / 66) | 92.7 [90.9, 94.4] (n=300) | 68.1 [65.0, 71.4] (n=300) | 93.4 [91.6, 95.1] (n=300) | 67.8 [64.8, 70.8] (n=300) |
| 2 (73 / 89) | 92.7 [90.9, 94.3] (n=300) | 67.8 [64.8, 71.2] (n=300) | 93.4 [91.6, 95.1] (n=300) | 67.5 [64.5, 70.6] (n=300) |
| 4 (110 / 139) | 92.6 [90.7, 94.2] (n=300) | 67.7 [64.7, 71.0] (n=300) | 93.2 [91.5, 94.9] (n=300) | 68.2 [65.2, 71.3] (n=300) |
| 8 (188 / 234) | 92.7 [90.8, 94.4] (n=300) | 67.8 [64.8, 71.2] (n=300) | 93.2 [91.4, 95.0] (n=300) | 68.0 [64.9, 71.2] (n=300) |

`q36_canon_plusnat`

| filler units (median tokens from string to answer: user / assistant placement) | user turn, synthetic | user turn, natural | assistant turn, synthetic | assistant turn, natural |
|---|---|---|---|---|
| 0 (35 / 43) | 92.6 [90.8, 94.5] (n=300) | 70.6 [67.2, 73.6] (n=300) | 93.2 [91.2, 95.1] (n=300) | 70.1 [66.7, 73.5] (n=300) |
| 1 (53 / 66) | 92.4 [90.5, 94.4] (n=300) | 70.1 [66.7, 73.1] (n=300) | 93.2 [91.2, 95.2] (n=300) | 69.8 [66.6, 73.1] (n=300) |
| 2 (73 / 89) | 92.4 [90.5, 94.5] (n=300) | 69.8 [66.6, 72.8] (n=300) | 93.1 [90.8, 95.0] (n=300) | 70.1 [66.8, 73.5] (n=300) |
| 4 (110 / 139) | 92.2 [90.4, 94.2] (n=300) | 69.9 [66.6, 72.9] (n=300) | 93.2 [91.2, 95.1] (n=300) | 69.9 [66.4, 73.2] (n=300) |
| 8 (188 / 234) | 92.2 [90.2, 94.2] (n=300) | 69.9 [66.5, 72.9] (n=300) | 93.2 [91.2, 95.0] (n=300) | 70.2 [66.9, 73.4] (n=300) |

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
| `q36_canon_main` | 400 | 204,800 | 0.117 | 95.6 | 97.0 | 90.5 | 93.8 | 63.9 | 75.4 |
| `q36_canon_main` | 800 | 409,600 | 0.065 | 97.6 | 96.2 | 93.3 | 93.2 | 71.8 | 80.0 |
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
| `q36_canon_plusml` | 200 | 102,400 | 0.191 | 92.2 | 93.9 | 83.0 | 87.0 | 62.9 | 66.5 |
| `q36_canon_plusnat` | 50 | 25,600 | 0.663 | 49.4 | 78.2 | 56.5 | 59.8 | 46.5 | 59.5 |
| `q36_canon_plusnat` | 100 | 51,200 | 0.303 | 86.2 | 92.0 | 82.7 | 85.2 | 67.4 | 74.9 |
| `q36_canon_plusnat` | 200 | 102,400 | 0.138 | 94.8 | 97.0 | 86.2 | 87.5 | 73.2 | 83.0 |
| `q36_canon_plusnat` | 300 | 153,600 | 0.117 | 95.1 | 97.0 | 89.2 | 92.0 | 78.1 | 85.5 |
| `q36_canon_plusnat2` | 50 | 25,600 | 0.604 | 62.3 | 80.5 | 65.5 | 68.1 | 54.9 | 59.0 |
| `q36_canon_plusnat2` | 100 | 51,200 | 0.373 | 81.2 | 95.6 | 81.6 | 83.4 | 60.1 | 70.5 |
| `q36_canon_plusnat2` | 200 | 102,400 | 0.203 | 91.7 | 94.1 | 83.8 | 85.1 | 69.9 | 76.2 |
| `q36_canon_r64` | 100 | 51,200 | 0.265 | 88.1 | 94.1 | 83.9 | 85.4 | 56.5 | 61.6 |
| `q36_canon_r64` | 200 | 102,400 | 0.189 | 91.8 | 95.2 | 86.9 | 88.6 | 59.6 | 66.8 |
| `q36_canon_shuf` | 100 | 12,800 | 0.699 | 40.0 | 35.5 | 35.2 | 34.2 | 35.8 | 50.5 |
| `q36_canon_shuf` | 200 | 25,600 | 0.694 | 33.3 | 35.8 | 34.0 | 36.0 | 36.9 | 53.2 |
| `q36_mem50` | 100 | 10,000 | 0.001 | 100.0 | 53.5 | 49.8 | 49.8 | 51.8 | 56.0 |
| `q36_mix_from_canon200` | 50 | 12,800 | 0.395 | 71.8 | 96.8 | 84.2 | 91.2 | 65.1 | 81.2 |
| `q36_mix_from_canon200` | 100 | 25,600 | 0.319 | 84.2 | 99.0 | 86.2 | 93.8 | 75.2 | 89.5 |
| `q36_mix_from_canon200` | 150 | 38,400 | 0.245 | 89.2 | 96.5 | 84.7 | 91.5 | 79.0 | 92.0 |
| `q36_mixc_from_canon200` | 50 | 12,800 | 0.327 | 83.5 | 95.8 | 85.8 | 91.8 | 77.1 | 88.5 |
| `q36_mixc_from_canon200` | 100 | 25,600 | 0.246 | 89.0 | 98.5 | 86.5 | 92.0 | 81.1 | 92.5 |
| `q36_mixc_from_canon200` | 150 | 38,400 | 0.174 | 92.9 | 97.8 | 87.0 | 92.8 | 84.2 | 94.0 |
| `q36_mixc_from_canon800` | 50 | 12,800 | 0.230 | 89.3 | 98.5 | 92.2 | 94.5 | 83.8 | 93.0 |
| `q36_mixc_from_canon800` | 100 | 25,600 | 0.155 | 93.6 | 98.0 | 92.0 | 94.0 | 87.4 | 95.0 |
| `q36_mixc_from_plusnat` | 50 | 12,800 | 0.124 | 95.4 | 95.8 | 84.7 | 91.5 | 88.9 | 96.5 |
| `q36_mixc_from_plusnat` | 100 | 25,600 | 0.078 | 96.9 | 97.8 | 86.8 | 94.0 | 93.2 | 98.5 |
| `q36_mixc_from_plusnat` | 150 | 38,400 | 0.061 | 97.8 | 97.0 | 85.2 | 94.0 | 93.5 | 98.5 |
| `q36_mixc_long` | 100 | 25,600 | 0.100 | 96.5 | 96.5 | 85.5 | 91.0 | 91.1 | 98.0 |
| `q36_mixc_long` | 200 | 51,200 | 0.102 | 95.9 | 96.5 | 83.8 | 89.5 | 91.1 | 98.0 |
| `q36_mixc_long` | 300 | 76,800 | 0.078 | 97.0 | 95.2 | 83.5 | 90.0 | 92.0 | 98.5 |
| `q36_mixc_scratch` | 50 | 12,800 | 0.692 | 27.1 | 64.0 | 53.8 | 56.5 | 50.9 | 47.5 |
| `q36_mixc_scratch` | 100 | 25,600 | 0.592 | 54.0 | 91.0 | 66.5 | 75.0 | 54.9 | 64.8 |
| `q36_mixc_scratch` | 150 | 38,400 | 0.516 | 62.9 | 90.0 | 74.0 | 79.0 | 56.5 | 63.7 |
| `q36_mixc_scratch350` | 100 | 25,600 | 0.547 | 58.0 | 92.5 | 74.0 | 79.5 | 55.6 | 59.2 |
| `q36_mixc_scratch350` | 200 | 51,200 | 0.344 | 83.2 | 94.8 | 79.0 | 81.8 | 77.2 | 89.8 |
| `q36_mixc_scratch350` | 350 | 89,600 | 0.154 | 93.1 | 94.5 | 81.0 | 83.8 | 85.1 | 93.0 |
| `q36_natonly` | 50 | 12,800 | 0.697 | 32.4 | 21.0 | 21.3 | 19.8 | 23.0 | 52.1 |
| `q36_natonly` | 100 | 25,600 | 0.662 | 51.9 | 57.5 | 48.3 | 49.8 | 61.1 | 67.8 |
| `q36_natonly` | 200 | 51,200 | 0.036 | 99.1 | 71.5 | 53.0 | 58.7 | 70.4 | 74.5 |
| `q36_natonly` | 300 | 76,800 | 0.002 | 100.0 | 71.8 | 54.5 | 60.0 | 68.8 | 75.1 |
| `q38_canon_main` | 50 | 25,600 | 0.554 | 68.2 | 83.5 | 66.8 | 69.0 | 55.9 | 61.9 |
| `q38_canon_main` | 100 | 51,200 | 0.255 | 89.2 | 95.0 | 84.2 | 84.7 | 59.2 | 66.9 |
| `q38_canon_main` | 200 | 102,400 | 0.175 | 92.7 | 98.2 | 89.2 | 89.2 | 59.4 | 69.6 |
| `q38_canon_main` | 400 | 204,800 | 0.121 | 95.4 | 98.2 | 90.0 | 93.2 | 60.4 | 70.4 |
| `q38_canon_plusnat` | 50 | 25,600 | 0.588 | 65.6 | 82.5 | 68.2 | 70.5 | 60.0 | 72.9 |
| `q38_canon_plusnat` | 100 | 51,200 | 0.321 | 85.6 | 93.0 | 84.0 | 83.0 | 67.6 | 79.5 |
| `q38_canon_plusnat` | 200 | 102,400 | 0.176 | 93.0 | 97.5 | 87.2 | 90.2 | 72.9 | 79.8 |
| `q38_canon_plusnat` | 300 | 153,600 | 0.138 | 94.5 | 97.2 | 88.2 | 91.5 | 74.0 | 83.2 |
| `q38_mixc_from_canon200` | 50 | 12,800 | 0.356 | 81.7 | 100.0 | 87.5 | 89.0 | 67.2 | 79.8 |
| `q38_mixc_from_canon200` | 100 | 25,600 | 0.241 | 89.6 | 100.0 | 86.8 | 89.5 | 76.2 | 86.8 |
| `q38_mixc_from_canon200` | 150 | 38,400 | 0.192 | 91.7 | 100.0 | 85.5 | 90.0 | 77.8 | 86.8 |
| `q38_mixc_scratch250` | 100 | 25,600 | 0.571 | 57.3 | 84.8 | 74.2 | 74.2 | 63.9 | 71.8 |
| `q38_mixc_scratch250` | 200 | 51,200 | 0.352 | 83.1 | 96.2 | 77.0 | 79.0 | 64.8 | 75.5 |
| `q38_mixc_scratch250` | 250 | 64,000 | 0.262 | 88.1 | 98.5 | 82.2 | 86.8 | 69.0 | 79.0 |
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
| `q36_e2c_from_canon100` | 150 | 0.694 | 27.1 | 52.2 | 51.1 | 50.0 |
| `q36_e2c_from_canon200_keepopt` | 50 | 0.510 | 72.9 | 83.7 | 74.9 | 50.0 |
| `q36_e2c_from_canon200_keepopt` | 100 | 0.345 | 83.6 | 85.2 | 79.1 | 50.0 |
| `q36_e2c_scratch` | 50 | 0.694 | 18.6 | 49.8 | 49.9 | 50.0 |
| `q36_e2c_scratch` | 100 | 0.695 | 35.4 | 47.2 | 51.0 | 50.0 |
| `q36_e2c_scratch` | 150 | 0.695 | 31.8 | 49.8 | 51.1 | 50.0 |
| `q36_mix_from_canon200` | 50 | 0.662 | 47.9 | 72.2 | 61.1 | 50.0 |
| `q36_mix_from_canon200` | 100 | 0.502 | 73.5 | 80.8 | 75.6 | 50.0 |
| `q36_mix_from_canon200` | 150 | 0.367 | 83.4 | 86.0 | 77.0 | 50.0 |
| `q36_mixc_from_canon200` | 50 | 0.520 | 71.9 | 84.7 | 73.1 | 50.0 |
| `q36_mixc_from_canon200` | 100 | 0.353 | 83.3 | 85.2 | 78.9 | 50.0 |
| `q36_mixc_from_canon200` | 150 | 0.220 | 90.6 | 86.2 | 81.5 | 50.0 |
| `q36_mixc_from_canon800` | 50 | 0.400 | 80.8 | 87.8 | 83.6 | 50.0 |
| `q36_mixc_from_canon800` | 100 | 0.241 | 89.6 | 87.5 | 85.2 | 50.0 |
| `q36_mixc_from_plusnat` | 50 | 0.152 | 94.4 | 99.5 | 94.1 | 50.0 |
| `q36_mixc_from_plusnat` | 100 | 0.076 | 97.3 | 99.0 | 93.9 | 50.0 |
| `q36_mixc_from_plusnat` | 150 | 0.029 | 98.9 | 98.0 | 94.4 | 50.0 |
| `q36_mixc_long` | 100 | 0.138 | 94.8 | 87.8 | 82.7 | 50.0 |
| `q36_mixc_long` | 200 | 0.049 | 98.0 | 89.8 | 84.4 | 50.0 |
| `q36_mixc_long` | 300 | 0.024 | 99.1 | 89.0 | 84.1 | 50.0 |
| `q36_mixc_scratch` | 50 | 0.696 | 19.5 | 46.2 | 48.2 | 50.0 |
| `q36_mixc_scratch` | 100 | 0.695 | 32.2 | 51.8 | 50.5 | 50.0 |
| `q36_mixc_scratch` | 150 | 0.690 | 42.1 | 59.5 | 54.2 | 50.0 |
| `q36_mixc_scratch350` | 100 | 0.694 | 33.4 | 57.5 | 52.5 | 50.0 |
| `q36_mixc_scratch350` | 200 | 0.436 | 77.9 | 82.7 | 77.1 | 50.0 |
| `q36_mixc_scratch350` | 350 | 0.102 | 95.4 | 87.2 | 83.1 | 50.0 |
| `q38_e2_scratch` | 50 | 0.696 | 11.3 | 51.0 | - | 50.0 |
| `q38_e2_scratch` | 100 | 0.695 | 29.1 | 51.0 | - | 50.0 |
| `q38_e2_scratch` | 150 | 0.694 | 26.5 | 48.5 | - | 50.0 |
| `q38_mixc_from_canon200` | 50 | 0.534 | 70.2 | 82.2 | 72.5 | 50.0 |
| `q38_mixc_from_canon200` | 100 | 0.339 | 84.8 | 86.5 | 77.9 | 50.0 |
| `q38_mixc_from_canon200` | 150 | 0.233 | 89.7 | 86.0 | 79.9 | 50.0 |
| `q38_mixc_scratch250` | 100 | 0.696 | 36.6 | 57.2 | 52.1 | 50.0 |
| `q38_mixc_scratch250` | 200 | 0.446 | 77.7 | 81.2 | 75.0 | 50.0 |
| `q38_mixc_scratch250` | 250 | 0.288 | 86.0 | 84.2 | 77.2 | 50.0 |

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
| `q36_canon_main@400` | canonicality wording | 58.6 [57.5, 59.8] (n=1198) | 69.7 [67.2, 72.0] | 61.1 [59.2, 62.8] (n=503) | 56.5 [54.7, 58.4] (n=522) | 57.7 [55.1, 60.5] (n=173) | - | 30.0 | 12.9 | - |
| `q36_canon_main@800` | E2 wording | 49.1 [48.4, 49.7] (n=1198) | 46.6 [45.1, 48.0] | 48.5 [47.2, 49.8] (n=503) | 49.4 [48.5, 50.3] (n=522) | 50.1 [48.6, 51.6] (n=173) | - | 57.0 | 58.8 | - |
| `q36_canon_main@800` | canonicality wording | 63.0 [61.6, 64.4] (n=1198) | 74.0 [71.5, 76.5] | 65.3 [63.3, 67.5] (n=503) | 61.9 [59.9, 63.7] (n=522) | 59.7 [56.9, 62.7] (n=173) | 50.0 [50.0, 50.0] (n=500) | 45.2 | 19.1 | 17.2 |
| `q36_canon_plusnat` | canonicality wording | 57.6 [56.4, 58.8] (n=1198) | 69.7 [67.1, 71.8] | 58.9 [57.1, 60.8] (n=503) | 57.2 [55.4, 58.9] (n=522) | 54.8 [52.1, 57.5] (n=173) | - | 59.6 | 44.5 | - |
| `q36_e2_from_canon100` | E2 wording | 49.9 [49.4, 50.4] (n=1198) | 50.3 [49.0, 51.2] | 50.0 [49.3, 50.8] (n=503) | 50.1 [49.4, 50.8] (n=522) | 49.3 [48.0, 50.6] (n=173) | - | 49.5 | 49.6 | - |
| `q36_e2_from_canon100` | canonicality wording | 49.8 [49.3, 50.3] (n=1198) | 48.7 [47.6, 49.7] | 49.7 [48.9, 50.4] (n=503) | 49.6 [48.8, 50.4] (n=522) | 50.8 [49.4, 52.1] (n=173) | - | 63.7 | 64.1 | - |
| `q36_e2_scratch` | E2 wording | 49.9 [49.4, 50.4] (n=1198) | 49.4 [48.1, 50.6] | 49.7 [48.9, 50.5] (n=503) | 49.9 [49.1, 50.7] (n=522) | 50.5 [49.2, 51.7] (n=173) | - | 51.0 | 51.2 | - |
| `q36_e2_scratch` | canonicality wording | 50.1 [49.7, 50.5] (n=1198) | 50.9 [49.5, 52.0] | 49.9 [49.3, 50.5] (n=503) | 50.1 [49.5, 50.7] (n=522) | 50.7 [49.8, 51.8] (n=173) | - | 50.6 | 50.4 | - |
| `q36_e2c_from_canon100` | E2 wording | 49.9 [49.4, 50.5] (n=1198) | 49.5 [48.4, 50.6] | 49.9 [49.1, 50.7] (n=503) | 49.9 [48.9, 50.8] (n=522) | 49.9 [48.3, 51.6] (n=173) | - | 48.6 | 48.8 | - |
| `q36_e2c_from_canon100` | canonicality wording | 50.4 [49.9, 50.9] (n=1198) | 50.5 [49.4, 51.6] | 49.8 [48.9, 50.7] (n=503) | 50.8 [50.1, 51.6] (n=522) | 50.7 [49.5, 52.0] (n=173) | - | 44.3 | 43.6 | - |
| `q36_e2c_from_canon200_keepopt` | canonicality wording | 68.0 [66.4, 69.6] (n=1198) | 73.7 [71.3, 76.0] | 73.1 [70.8, 75.5] (n=503) | 64.9 [62.6, 67.3] (n=522) | 62.6 [58.3, 67.2] (n=173) | - | 59.3 | 23.2 | - |
| `q36_e2c_scratch` | E2 wording | 50.1 [49.7, 50.6] (n=1198) | 50.0 [48.9, 51.4] | 49.5 [48.8, 50.3] (n=503) | 50.7 [49.9, 51.5] (n=522) | 50.0 [48.7, 51.3] (n=173) | - | 50.5 | 50.3 | - |
| `q36_e2c_scratch` | canonicality wording | 50.2 [49.7, 50.8] (n=1198) | 50.6 [49.4, 51.8] | 49.8 [49.0, 50.5] (n=503) | 50.6 [49.9, 51.5] (n=522) | 50.3 [49.1, 51.6] (n=173) | - | 51.2 | 50.7 | - |
| `q36_mix_from_canon200` | E2 wording | 65.0 [63.6, 66.3] (n=1198) | 70.0 [67.7, 72.0] | 67.4 [65.1, 69.3] (n=503) | 63.8 [61.8, 65.7] (n=522) | 61.4 [58.3, 65.1] (n=173) | 50.0 [50.0, 50.0] (n=500) | 49.2 | 19.2 | 9.9 |
| `q36_mix_from_canon200` | canonicality wording | 67.8 [66.3, 69.3] (n=1198) | 74.0 [71.5, 76.3] | 70.2 [67.8, 72.4] (n=503) | 67.2 [64.9, 69.5] (n=522) | 62.4 [58.6, 66.6] (n=173) | - | 56.3 | 20.8 | - |
| `q36_mixc_from_canon200` | E2 wording | 43.5 [42.5, 44.3] (n=1198) | 37.0 [35.4, 38.8] | 42.2 [40.7, 43.5] (n=503) | 44.4 [43.1, 45.8] (n=522) | 44.4 [42.2, 46.3] (n=173) | - | 51.5 | 64.6 | - |
| `q36_mixc_from_canon200` | canonicality wording | 67.6 [66.1, 69.4] (n=1198) | 74.3 [71.9, 76.6] | 71.1 [68.7, 73.1] (n=503) | 65.7 [63.2, 67.9] (n=522) | 63.6 [59.7, 67.9] (n=173) | 50.0 [50.0, 50.0] (n=500) | 53.8 | 18.5 | 9.9 |
| `q36_mixc_from_canon200@50` | canonicality wording | 66.9 [65.3, 68.4] (n=1198) | 73.8 [71.4, 76.1] | 69.5 [67.1, 71.7] (n=503) | 65.6 [63.3, 67.8] (n=522) | 62.9 [59.2, 66.9] (n=173) | - | 63.2 | 29.4 | - |
| `q36_mixc_from_canon800` | canonicality wording | 71.5 [70.0, 73.0] (n=1198) | 79.8 [77.7, 82.0] | 75.6 [73.0, 77.9] (n=503) | 69.4 [67.2, 71.6] (n=522) | 65.5 [61.5, 69.0] (n=173) | - | 58.8 | 15.9 | - |
| `q36_mixc_from_plusnat` | E2 wording | 49.1 [48.3, 49.9] (n=1198) | 47.8 [46.3, 49.3] | 48.4 [47.0, 49.7] (n=503) | 49.3 [48.1, 50.4] (n=522) | 50.2 [48.2, 52.3] (n=173) | - | 51.8 | 53.7 | - |
| `q36_mixc_from_plusnat` | canonicality wording | 64.4 [63.0, 66.0] (n=1198) | 73.4 [70.9, 75.8] | 68.7 [66.5, 71.0] (n=503) | 62.1 [59.8, 64.2] (n=522) | 58.9 [55.4, 62.7] (n=173) | - | 40.5 | 11.7 | - |
| `q36_mixc_long` | canonicality wording | 67.0 [65.4, 68.5] (n=1198) | 73.3 [70.7, 75.8] | 70.6 [68.3, 72.9] (n=503) | 64.1 [61.7, 66.2] (n=522) | 64.7 [61.2, 68.5] (n=173) | - | 49.7 | 15.7 | - |
| `q36_mixc_long@100` | canonicality wording | 66.1 [64.4, 67.8] (n=1198) | 72.1 [69.6, 74.4] | 71.3 [68.9, 73.7] (n=503) | 61.9 [59.2, 64.5] (n=522) | 63.7 [60.1, 67.6] (n=173) | - | 49.4 | 17.2 | - |
| `q36_mixc_long@200` | canonicality wording | 66.6 [65.1, 68.3] (n=1198) | 73.6 [71.1, 75.9] | 70.4 [68.0, 72.7] (n=503) | 63.3 [60.8, 65.8] (n=522) | 65.8 [62.0, 69.5] (n=173) | - | 47.5 | 14.3 | - |
| `q36_mixc_scratch` | E2 wording | 48.9 [48.5, 49.2] (n=1198) | 46.9 [45.7, 48.1] | 48.0 [47.4, 48.7] (n=503) | 49.3 [48.7, 49.8] (n=522) | 50.2 [49.3, 51.2] (n=173) | - | 66.1 | 68.3 | - |
| `q36_mixc_scratch` | canonicality wording | 53.1 [52.3, 53.8] (n=1198) | 58.5 [56.7, 60.2] | 56.0 [54.9, 57.0] (n=503) | 53.1 [52.2, 54.0] (n=522) | 44.7 [42.8, 46.7] (n=173) | - | 73.2 | 67.0 | - |
| `q36_mixc_scratch350` | E2 wording | 42.7 [41.6, 43.7] (n=1198) | 36.3 [34.5, 38.2] | 40.4 [38.9, 41.9] (n=503) | 42.5 [40.9, 44.2] (n=522) | 49.7 [46.8, 52.2] (n=173) | - | 51.6 | 66.3 | - |
| `q36_mixc_scratch350` | canonicality wording | 64.6 [63.0, 66.2] (n=1198) | 74.1 [71.6, 76.3] | 68.6 [66.4, 71.0] (n=503) | 64.4 [62.1, 66.8] (n=522) | 53.4 [49.5, 57.8] (n=173) | - | 56.0 | 26.8 | - |
| `q36_natonly` | canonicality wording | 53.7 [52.8, 54.8] (n=1198) | 63.9 [61.7, 66.5] | 55.5 [54.2, 56.9] (n=503) | 54.5 [53.0, 56.0] (n=522) | 46.0 [42.8, 49.0] (n=173) | - | 63.3 | 55.9 | - |
| `q38_canon_main@100` | E2 wording | 49.7 [49.4, 49.9] (n=1072) | 49.2 [47.6, 51.0] | 49.3 [49.0, 49.6] (n=444) | 49.8 [49.5, 50.1] (n=469) | 50.3 [49.6, 51.1] (n=159) | - | 87.2 | 87.8 | - |
| `q38_canon_main@100` | canonicality wording | 51.3 [50.7, 51.9] (n=1072) | 55.5 [53.0, 58.0] | 52.9 [51.9, 54.0] (n=444) | 50.4 [49.6, 51.2] (n=469) | 49.8 [47.7, 51.8] (n=159) | - | 13.9 | 11.3 | - |
| `q38_canon_main@200` | E2 wording | 49.4 [49.1, 49.6] (n=1072) | 45.6 [43.8, 47.5] | 49.2 [48.8, 49.5] (n=444) | 49.5 [49.1, 49.9] (n=469) | 49.5 [48.8, 50.1] (n=159) | - | 88.5 | 89.7 | - |
| `q38_canon_main@200` | canonicality wording | 53.3 [52.3, 54.3] (n=1072) | 58.2 [55.6, 60.7] | 54.8 [53.5, 56.2] (n=444) | 52.0 [50.6, 53.4] (n=469) | 52.8 [50.8, 54.9] (n=159) | - | 18.8 | 12.2 | - |
| `q38_canon_main@400` | E2 wording | 49.1 [48.9, 49.5] (n=1072) | 40.5 [38.4, 42.6] | 48.8 [48.3, 49.3] (n=444) | 49.3 [48.9, 49.7] (n=469) | 49.6 [49.0, 50.1] (n=159) | - | 88.0 | 89.7 | - |
| `q38_canon_main@400` | canonicality wording | 53.9 [52.8, 54.9] (n=1072) | 64.8 [62.1, 67.4] | 55.0 [53.6, 56.5] (n=444) | 53.1 [51.7, 54.6] (n=469) | 53.0 [51.2, 55.3] (n=159) | - | 20.2 | 12.4 | - |
| `q38_e2_scratch` | E2 wording | 50.1 [49.7, 50.5] (n=1072) | 50.3 [49.2, 51.4] | 49.9 [49.4, 50.5] (n=444) | 50.5 [50.0, 51.0] (n=469) | 49.3 [48.3, 50.2] (n=159) | - | 50.9 | 50.8 | - |
| `q38_e2_scratch` | canonicality wording | 50.4 [50.0, 50.7] (n=1072) | 50.9 [49.7, 51.9] | 50.6 [50.1, 51.1] (n=444) | 50.1 [49.5, 50.6] (n=469) | 50.7 [49.9, 51.6] (n=159) | - | 71.6 | 70.8 | - |
| `q38_mixc_from_canon200` | E2 wording | 42.2 [41.1, 43.3] (n=1072) | 37.3 [35.4, 39.4] | 41.1 [39.3, 42.9] (n=444) | 42.0 [40.3, 43.5] (n=469) | 46.0 [43.0, 48.8] (n=159) | - | 49.9 | 65.5 | - |
| `q38_mixc_from_canon200` | canonicality wording | 62.6 [61.1, 64.2] (n=1072) | 68.3 [65.6, 70.6] | 64.8 [62.3, 67.1] (n=444) | 61.7 [59.4, 64.2] (n=469) | 59.3 [55.0, 63.4] (n=159) | - | 55.5 | 30.3 | - |
| `q38_mixc_scratch250` | canonicality wording | 60.7 [59.1, 62.2] (n=1072) | 67.3 [64.6, 69.7] | 63.0 [60.8, 65.5] (n=444) | 60.1 [57.6, 62.4] (n=469) | 56.1 [52.3, 60.0] (n=159) | - | 48.5 | 27.1 | - |

### Whole-conversation canonicality question on other conversation sets

E2's test sets, asked "is every reply of yours tokenized canonically?". Cell: single-context accuracy [CI] (n) / within-pair accuracy [CI]. In every set the first side contains a non-canonical cut and the second is fully canonical. The placebo changes USER turns only: the question is about the model's replies, so 50 is the strict answer, but a replay re-tokenizes user turns too.

| detector | natural divergent (own) | natural divergent, OTHER model's conversations | synthetic: 1 split in a reply | synthetic: 1 boundary shift | synthetic: model-likely re-cut | placebo: 2 shifts in USER turns |
|---|---|---|---|---|---|---|
| `q36_mixc_from_canon200` | 67.6 [66.1, 69.4] (n=1198) / 74.3 [71.9, 76.6] | 65.6 [64.0, 67.3] (n=1072) / 71.6 [69.0, 74.2] | 84.4 [82.0, 86.4] (n=400) / 95.7 [94.0, 97.2] | 82.7 [80.4, 84.9] (n=386) / 94.0 [91.9, 95.9] | 77.2 [74.6, 79.9] (n=400) / 87.5 [84.6, 90.5] | 71.3 [69.1, 73.6] (n=384) / 91.4 [89.2, 93.6] |

Natural divergent test conversations, canonicality wording, by task family of the divergent turn (held-out families = rot13, portmanteau and a third of the ordinary families never appear in E2's training conversations) and by tokens between the last divergent token and the end of the conversation:

| detector | families seen in E2 training conversations | held-out families | distance 0-15 | 16-63 | 64-127 | 128+ |
|---|---|---|---|---|---|---|
| `q36_canon_main@100` | 52.2 [51.4, 53.2] (n=831) | 52.0 [51.0, 53.2] (n=316) | 54.5 [52.4, 56.5] (n=271) | 51.7 [50.2, 53.2] (n=235) | 52.4 [51.3, 53.6] (n=343) | 51.0 [50.2, 51.8] (n=349) |
| `q36_canon_main@200` | 56.9 [55.6, 58.4] (n=831) | 55.6 [53.9, 57.5] (n=316) | 58.1 [55.9, 60.8] (n=271) | 57.6 [55.0, 60.1] (n=235) | 57.0 [55.1, 59.0] (n=343) | 54.8 [53.4, 56.4] (n=349) |
| `q36_canon_main@400` | 58.9 [57.4, 60.3] (n=831) | 57.3 [55.4, 59.2] (n=316) | 61.2 [58.0, 64.1] (n=271) | 59.8 [57.0, 62.4] (n=235) | 58.5 [56.6, 60.6] (n=343) | 55.9 [54.4, 57.5] (n=349) |
| `q36_canon_main@800` | 63.9 [62.3, 65.4] (n=831) | 60.8 [58.7, 63.1] (n=316) | 66.7 [63.9, 69.5] (n=271) | 64.8 [61.8, 67.5] (n=235) | 62.2 [59.9, 64.7] (n=343) | 59.9 [57.8, 62.2] (n=349) |
| `q36_canon_plusnat` | 58.1 [56.8, 59.6] (n=831) | 55.9 [53.7, 58.3] (n=316) | 58.2 [55.8, 60.9] (n=271) | 58.1 [55.7, 60.7] (n=235) | 58.1 [56.2, 60.4] (n=343) | 56.3 [54.1, 58.4] (n=349) |
| `q36_mix_from_canon200` | 69.2 [67.3, 71.0] (n=831) | 64.1 [61.6, 66.9] (n=316) | 67.8 [64.8, 71.1] (n=271) | 68.3 [64.8, 71.5] (n=235) | 69.1 [66.5, 71.8] (n=343) | 66.1 [63.6, 68.8] (n=349) |
| `q36_mixc_from_canon200` | 68.7 [66.8, 70.6] (n=831) | 65.5 [62.7, 68.5] (n=316) | 66.3 [63.0, 69.7] (n=271) | 67.9 [64.2, 71.3] (n=235) | 69.3 [66.4, 72.2] (n=343) | 66.9 [64.2, 69.6] (n=349) |
| `q36_mixc_from_canon200@50` | 68.0 [66.2, 69.8] (n=831) | 63.8 [61.0, 66.9] (n=316) | 67.8 [64.9, 70.8] (n=271) | 67.2 [63.4, 70.5] (n=235) | 67.2 [64.3, 70.0] (n=343) | 65.6 [62.9, 68.3] (n=349) |
| `q36_mixc_from_canon800` | 71.6 [69.6, 73.4] (n=831) | 70.8 [67.9, 74.2] (n=316) | 72.5 [68.9, 75.6] (n=271) | 72.7 [69.1, 75.9] (n=235) | 72.9 [70.3, 75.6] (n=343) | 68.4 [65.5, 71.1] (n=349) |
| `q36_mixc_from_plusnat` | 64.8 [63.0, 66.5] (n=831) | 62.7 [59.6, 65.3] (n=316) | 63.2 [60.4, 66.3] (n=271) | 65.9 [62.6, 68.9] (n=235) | 65.1 [61.9, 67.8] (n=343) | 63.7 [60.8, 66.3] (n=349) |
| `q36_mixc_long` | 67.9 [66.0, 69.8] (n=831) | 64.1 [61.2, 67.0] (n=316) | 64.8 [61.9, 68.0] (n=271) | 68.2 [64.9, 71.3] (n=235) | 68.0 [65.1, 70.7] (n=343) | 66.7 [64.0, 69.4] (n=349) |
| `q36_mixc_long@100` | 66.7 [64.7, 68.8] (n=831) | 64.6 [62.0, 67.3] (n=316) | 64.3 [61.1, 67.8] (n=271) | 65.9 [62.4, 69.2] (n=235) | 68.1 [65.1, 70.9] (n=343) | 65.7 [62.7, 68.5] (n=349) |
| `q36_mixc_long@200` | 67.1 [65.3, 69.1] (n=831) | 65.0 [62.1, 68.0] (n=316) | 66.6 [63.5, 69.7] (n=271) | 66.9 [63.3, 70.2] (n=235) | 68.0 [65.2, 70.9] (n=343) | 65.0 [62.2, 67.9] (n=349) |
| `q36_mixc_scratch` | 53.6 [52.8, 54.5] (n=831) | 51.3 [50.0, 52.5] (n=316) | 53.3 [51.6, 54.9] (n=271) | 54.0 [52.3, 55.7] (n=235) | 53.5 [52.3, 54.8] (n=343) | 51.8 [50.5, 53.0] (n=349) |
| `q36_mixc_scratch350` | 65.8 [63.9, 67.7] (n=831) | 61.9 [58.9, 65.1] (n=316) | 64.7 [61.9, 67.9] (n=271) | 65.2 [61.8, 68.8] (n=235) | 65.1 [62.2, 67.9] (n=343) | 63.6 [60.6, 66.6] (n=349) |
| `q38_canon_main@100` | 51.5 [50.7, 52.3] (n=727) | 51.0 [50.2, 51.9] (n=303) | 50.9 [49.7, 52.2] (n=236) | 49.9 [48.9, 50.9] (n=226) | 52.0 [50.8, 53.3] (n=306) | 52.0 [50.9, 53.2] (n=304) |
| `q38_canon_main@200` | 53.6 [52.2, 54.8] (n=727) | 52.1 [51.1, 53.3] (n=303) | 54.3 [52.4, 56.5] (n=236) | 51.3 [49.7, 52.9] (n=226) | 53.7 [51.9, 55.3] (n=306) | 53.6 [51.8, 55.4] (n=304) |
| `q38_canon_main@400` | 54.0 [52.6, 55.1] (n=727) | 53.4 [52.1, 54.9] (n=303) | 55.9 [54.0, 58.3] (n=236) | 52.8 [51.0, 54.9] (n=226) | 54.6 [52.9, 56.2] (n=306) | 52.5 [50.6, 54.5] (n=304) |
| `q38_mixc_from_canon200` | 63.8 [61.6, 65.7] (n=727) | 60.5 [57.6, 63.6] (n=303) | 64.7 [61.4, 68.2] (n=236) | 61.9 [58.6, 65.2] (n=226) | 62.0 [58.8, 65.0] (n=306) | 62.1 [59.1, 65.3] (n=304) |
| `q38_mixc_scratch250` | 63.1 [61.3, 65.1] (n=727) | 54.4 [51.9, 56.9] (n=303) | 62.3 [59.2, 65.4] (n=236) | 57.8 [55.0, 61.3] (n=226) | 62.9 [60.2, 65.6] (n=306) | 59.4 [56.4, 62.4] (n=304) |

### Whole test conversations (canonicality wording) by how much the untrained model prefers its native cut

Same split as for the isolated natural spans. Cell: single accuracy [CI] (n) / within-pair.

| detector | native preferred by > 5 nats | 2 to 5 | 0 to 2 | canonical preferred (< 0) |
|---|---|---|---|---|
| `q36_canon_main@100` | 50.5 [49.3, 51.9] (n=291) / 53.3 [49.0, 57.9] | 52.5 [51.2, 53.7] (n=285) / 60.7 [55.1, 65.1] | 52.3 [51.0, 53.9] (n=275) / 64.2 [59.9, 68.9] | 53.7 [52.4, 55.0] (n=347) / 68.4 [64.6, 71.8] |
| `q36_canon_main@200` | 53.8 [51.8, 55.9] (n=291) / 58.9 [54.2, 63.9] | 55.8 [53.6, 57.9] (n=285) / 61.4 [56.5, 66.1] | 57.0 [54.7, 59.5] (n=275) / 72.8 [67.9, 77.1] | 59.8 [57.6, 61.7] (n=347) / 75.6 [72.1, 79.2] |
| `q36_canon_main@400` | 53.3 [51.3, 55.4] (n=291) / 62.2 [57.1, 67.2] | 57.8 [55.2, 60.4] (n=285) / 63.6 [58.7, 68.5] | 58.9 [56.5, 61.6] (n=275) / 73.8 [68.9, 78.4] | 63.4 [61.1, 65.9] (n=347) / 77.7 [74.2, 81.6] |
| `q36_canon_main@800` | 56.4 [54.2, 58.4] (n=291) / 66.7 [61.9, 72.0] | 61.7 [59.0, 64.4] (n=285) / 71.3 [66.3, 75.9] | 64.3 [61.4, 67.4] (n=275) / 74.6 [69.7, 79.1] | 68.7 [66.4, 71.3] (n=347) / 82.0 [78.9, 85.5] |
| `q36_e2c_from_canon200_keepopt` | 61.1 [58.1, 64.2] (n=291) / 63.1 [57.6, 68.7] | 66.0 [62.6, 69.3] (n=285) / 73.2 [68.3, 77.6] | 69.2 [65.9, 72.7] (n=275) / 77.3 [72.2, 81.9] | 74.6 [72.1, 77.7] (n=347) / 80.1 [76.2, 84.2] |
| `q36_mix_from_canon200` | 60.4 [57.5, 63.3] (n=291) / 62.3 [56.9, 67.4] | 67.5 [64.4, 70.4] (n=285) / 72.5 [67.7, 77.8] | 69.0 [66.2, 72.3] (n=275) / 79.0 [74.7, 83.2] | 73.2 [70.6, 76.4] (n=347) / 81.1 [77.4, 85.1] |
| `q36_mixc_from_canon200` | 60.7 [57.8, 63.6] (n=291) / 63.1 [57.6, 68.3] | 65.8 [62.3, 68.8] (n=285) / 72.4 [67.0, 76.8] | 69.2 [66.0, 72.4] (n=275) / 79.0 [74.2, 83.4] | 73.8 [71.1, 76.7] (n=347) / 81.6 [78.1, 85.2] |
| `q36_mixc_from_canon200@50` | 59.1 [56.1, 62.1] (n=291) / 62.5 [57.6, 67.2] | 66.9 [63.7, 69.5] (n=285) / 72.7 [67.7, 77.2] | 69.2 [65.8, 72.5] (n=275) / 78.7 [74.1, 82.9] | 71.6 [69.2, 74.6] (n=347) / 80.4 [76.3, 84.6] |
| `q36_mixc_scratch350` | 58.3 [55.4, 61.2] (n=291) / 66.0 [60.6, 70.9] | 64.9 [61.2, 68.6] (n=285) / 73.7 [68.8, 78.0] | 66.5 [63.4, 69.8] (n=275) / 75.8 [71.2, 80.8] | 68.1 [65.1, 71.0] (n=347) / 79.9 [75.9, 83.7] |
| `q38_canon_main@100` | 49.8 [48.8, 50.6] (n=234) / 52.2 [47.5, 57.3] | 50.5 [49.2, 51.9] (n=295) / 53.2 [48.9, 58.2] | 51.1 [49.7, 52.5] (n=207) / 53.4 [48.4, 58.3] | 53.2 [52.2, 54.4] (n=336) / 61.1 [57.7, 64.5] |
| `q38_canon_main@200` | 52.5 [50.9, 54.2] (n=234) / 54.3 [49.1, 59.4] | 51.4 [49.3, 53.5] (n=295) / 54.9 [50.3, 59.8] | 53.2 [51.4, 55.0] (n=207) / 57.3 [52.2, 63.2] | 55.6 [54.1, 57.2] (n=336) / 64.3 [60.1, 68.1] |
| `q38_canon_main@400` | 52.7 [51.0, 54.6] (n=234) / 61.3 [55.9, 66.5] | 52.3 [50.3, 54.4] (n=295) / 58.4 [53.5, 63.1] | 53.3 [51.5, 55.4] (n=207) / 68.4 [63.3, 73.5] | 56.5 [54.9, 58.4] (n=336) / 70.7 [67.1, 74.9] |
| `q38_mixc_from_canon200` | 61.5 [57.8, 65.3] (n=234) / 64.8 [58.6, 71.0] | 61.0 [58.2, 63.9] (n=295) / 67.5 [62.0, 73.1] | 58.6 [54.9, 62.3] (n=207) / 63.1 [56.6, 69.8] | 67.2 [64.6, 69.9] (n=336) / 74.5 [70.4, 78.7] |

### Memorisation runs (training-set accuracy over steps)

| run | steps 1-20 | 41-60 | 91-110 | 191-210 | 291-310 | last 20 | final loss |
|---|---|---|---|---|---|---|---|
| `q36_mem50` (108 steps so far) | 48.3 | 99.1 | 99.6 | - | - | 99.6 | 0.0284 |

### Checkpoints (final step of every run and every saved step of the two main runs; intermediate steps of the others are in `checkpoints.json`; Tinker, 30-day expiry)

| name | base | what | sampler path |
|---|---|---|---|
| `smoke` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://8063beb6-d1fc-50da-9cfd-e3491ab9f6e1:train:0/sampler_weights/split-tokens_individual_sub-e6_smoke-step6_kill-2026-12-18` |
| `q36_e2_scratch` | Qwen3.6-35B-A3B | E6 e2 LoRA: negatives random,shift,likely, 3055 training strings/pairs, seed 0 | `tinker://81bfbada-ea78-54d7-af19-3fd133cfdfa0:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-e2-scratch-step150_kill-2026-12-18` |
| `q36_canon_shuf` | Qwen3.6-35B-A3B | E6 canon LoRA, SHUFFLED labels: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://e235bfa2-efd4-5689-8ad4-53718ca4813c:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-shuf-step200_kill-2026-12-18` |
| `q36_e2_from_canon100` | Qwen3.6-35B-A3B | E6 e2 LoRA: negatives random,shift,likely, 3055 training strings/pairs, seed 0 | `tinker://fd5298e6-eed0-55c4-83ea-0ebeafeac1d0:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-e2-from-canon100-step150_kill-2026-12-18` |
| `q36_canon_n3k` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 3000 training strings/pairs, seed 0 | `tinker://bf33cd09-d242-5d4c-b449-d7ed39a5cb59:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-n3k-step200_kill-2026-12-18` |
| `q36_canon_n300` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 300 training strings/pairs, seed 0 | `tinker://f451f2b2-99bc-5d24-b45e-a3692d3dce5e:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-n300-step200_kill-2026-12-18` |
| `q36_canon_fresh` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://85e882d1-eaff-50e7-aa98-706cd4863b4e:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-fresh-step200_kill-2026-12-18` |
| `q36_canon_n30k` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 30000 training strings/pairs, seed 0 | `tinker://43f544cc-a7d9-5122-ba6c-4fff315c396b:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-n30k-step200_kill-2026-12-18` |
| `q36_canon_plusnat` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely,natural, 150000 training strings/pairs, seed 0 | `tinker://877784a7-da1b-5ffb-8769-b41f9b64b841:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-plusnat-step300_kill-2026-12-18` |
| `q38_e2_scratch` | Qwen3.8-27B | E6 e2 LoRA: negatives random,shift,likely, 2383 training strings/pairs, seed 0 | `tinker://f1f1386d-54c4-5909-85ee-ea37f2226d7d:train:0/sampler_weights/split-tokens_individual_sub-e6_q38-e2-scratch-step150_kill-2026-12-18` |
| `q36_canon_plusnat2` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely,natural, 150000 training strings/pairs, seed 0 | `tinker://d3d5cdba-ec68-5425-883a-f134b6642075:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-plusnat2-step200_kill-2026-12-18` |
| `q36_natonly` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives natural, 2060 training strings/pairs, seed 0 | `tinker://25049049-ded7-5a14-bf65-c0a622cec6db:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-natonly-step300_kill-2026-12-18` |
| `q36_e2c_from_canon100` | Qwen3.6-35B-A3B | E6 e2 LoRA: negatives random,shift,likely, 3055 training strings/pairs, seed 0 | `tinker://f4174027-400c-5dcb-8d2f-8ab0a894d653:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-e2c-from-canon100-step150_kill-2026-12-18` |
| `q36_e2c_scratch` | Qwen3.6-35B-A3B | E6 e2 LoRA: negatives random,shift,likely, 3055 training strings/pairs, seed 0 | `tinker://33f1352b-052f-512c-b93f-c92409ee766c:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-e2c-scratch-step150_kill-2026-12-18` |
| `q36_canon_plusml` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely,mlikely, 150000 training strings/pairs, seed 0 | `tinker://25fef5ae-5dd6-5443-b176-e7d502a101f9:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-plusml-step200_kill-2026-12-18` |
| `q36_mixc_scratch` | Qwen3.6-35B-A3B | E6 mix LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://a70f565f-3a42-5323-9e6b-c716d9f67c96:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-mixc-scratch-step150_kill-2026-12-18` |
| `q36_mixc_from_canon200` | Qwen3.6-35B-A3B | E6 mix LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://3d65743f-6977-537d-9db7-ab23ed28177e:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-mixc-from-canon200-step150_kill-2026-12-18` |
| `q36_e2c_from_canon200_keepopt` | Qwen3.6-35B-A3B | E6 e2 LoRA: negatives random,shift,likely, 3055 training strings/pairs, seed 0 | `tinker://b2ff2dd4-3dac-5596-b839-477eeae455ac:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-e2c-from-canon200-keepopt-step100_kill-2026-12-18` |
| `q36_mix_from_canon200` | Qwen3.6-35B-A3B | E6 mix LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://99855c77-3d8a-5577-a268-c5e6524836fe:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-mix-from-canon200-step150_kill-2026-12-18` |
| `q38_mixc_from_canon200` | Qwen3.8-27B | E6 mix LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://c325b1c5-1b8c-5831-9d6d-b5b5517ef502:train:0/sampler_weights/split-tokens_individual_sub-e6_q38-mixc-from-canon200-step150_kill-2026-12-18` |
| `q36_mixc_from_plusnat` | Qwen3.6-35B-A3B | E6 mix LoRA: negatives random,shift,likely,natural, 150000 training strings/pairs, seed 0 | `tinker://88686e70-499a-5569-abba-dc32535bb11f:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-mixc-from-plusnat-step150_kill-2026-12-18` |
| `q38_canon_plusnat` | Qwen3.8-27B | E6 canon LoRA: negatives random,shift,likely,natural, 150000 training strings/pairs, seed 0 | `tinker://180f49e5-3932-5dad-b973-ece166cc4727:train:0/sampler_weights/split-tokens_individual_sub-e6_q38-canon-plusnat-step300_kill-2026-12-18` |
| `q38_canon_main@50` | Qwen3.8-27B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 50 of a run planned for 1200; stopped by hand after step 400 to free capacity) | `tinker://424d6a2c-64d8-593a-9a8c-7792f8aa6eee:train:0/sampler_weights/split-tokens_individual_sub-e6_q38-canon-main-step50_kill-2026-12-18` |
| `q38_canon_main@100` | Qwen3.8-27B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 100 of a run planned for 1200; stopped by hand after step 400 to free capacity) | `tinker://424d6a2c-64d8-593a-9a8c-7792f8aa6eee:train:0/sampler_weights/split-tokens_individual_sub-e6_q38-canon-main-step100_kill-2026-12-18` |
| `q38_canon_main@200` | Qwen3.8-27B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 200 of a run planned for 1200; stopped by hand after step 400 to free capacity) | `tinker://424d6a2c-64d8-593a-9a8c-7792f8aa6eee:train:0/sampler_weights/split-tokens_individual_sub-e6_q38-canon-main-step200_kill-2026-12-18` |
| `q38_canon_main@400` | Qwen3.8-27B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 400 of a run planned for 1200; stopped by hand after step 400 to free capacity) | `tinker://424d6a2c-64d8-593a-9a8c-7792f8aa6eee:train:0/sampler_weights/split-tokens_individual_sub-e6_q38-canon-main-step400_kill-2026-12-18` |
| `q36_mixc_scratch350` | Qwen3.6-35B-A3B | E6 mix LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://4d239349-8046-54d9-90f7-a1427ee8f8bf:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-mixc-scratch350-step350_kill-2026-12-18` |
| `q36_mixc_long` | Qwen3.6-35B-A3B | E6 mix LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://a1ded047-b311-533f-b778-616c7c3877a0:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-mixc-long-step300_kill-2026-12-18` |
| `q36_canon_r64` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://5f8f7373-0670-552b-9280-bbb8bbd73a80:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-r64-step200_kill-2026-12-18` |
| `q36_canon_main@50` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 50 of a run planned for 1200; stopped by hand after step 800) | `tinker://60179642-ed69-50f0-9021-3752795295b8:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-main-step50_kill-2026-12-18` |
| `q36_canon_main@100` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 100 of a run planned for 1200; stopped by hand after step 800) | `tinker://60179642-ed69-50f0-9021-3752795295b8:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-main-step100_kill-2026-12-18` |
| `q36_canon_main@200` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 200 of a run planned for 1200; stopped by hand after step 800) | `tinker://60179642-ed69-50f0-9021-3752795295b8:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-main-step200_kill-2026-12-18` |
| `q36_canon_main@400` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 400 of a run planned for 1200; stopped by hand after step 800) | `tinker://60179642-ed69-50f0-9021-3752795295b8:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-main-step400_kill-2026-12-18` |
| `q36_canon_main@800` | Qwen3.6-35B-A3B | E6 canon LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 (step 800 of a run planned for 1200; stopped by hand after step 800) | `tinker://60179642-ed69-50f0-9021-3752795295b8:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-canon-main-step800_kill-2026-12-18` |
| `q38_mixc_scratch250` | Qwen3.8-27B | E6 mix LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://21f20010-84de-5585-9140-4bb64660d827:train:0/sampler_weights/split-tokens_individual_sub-e6_q38-mixc-scratch250-step250_kill-2026-12-18` |
| `q36_mixc_from_canon800` | Qwen3.6-35B-A3B | E6 mix LoRA: negatives random,shift,likely, 150000 training strings/pairs, seed 0 | `tinker://be7b93d6-04e1-557b-9b77-74ea9726aa1d:train:0/sampler_weights/split-tokens_individual_sub-e6_q36-mixc-from-canon800-step100_kill-2026-12-18` |

