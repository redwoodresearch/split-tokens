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
