# E27 design: reading and writing a word-splitting token watermark across 31 Olmo 3 7B checkpoints

Written 2 Dec 2026, before any code for it was run. Nothing below starts until the owner gives the
go-ahead and a cost cap.

## Why a second run

E26 used a lone space before the third word of every sentence. That watermark was too easy: it
was as easy to write as a visible dagger at the same places, and nothing got harder over
pretraining (`results/e26_icft_olmo/SUMMARY.md`, `EASE.md`). The owner's direction for the rerun,
in chat on 2 Dec:

- The watermark should go against the strong priors built over pretraining: a word the model has
  always seen as one token ("whatever") is written in pieces ("whate" + "ver"). Suggested rule:
  break every verb at all its vowels. Think about which kinds of word breaking to use first.
- Reading is measured on that specific watermark, with a small amount of training on untargeted
  non-canonical tokens as negatives, so that someone who scatters odd tokens into a replay does not
  pass it off as live.
- Reading and writing are tested independently: at every checkpoint one adapter writes, another
  reads.
- "Hard" means some combination of effort and cost; the owner suggested loss alone.
- Agree the training method with the side chat that runs the misplaced-token work on the chat
  models (done, see "Agreed with the side chat").

## Hypotheses

- **H-write.** Writing gets harder over pretraining: after the same training budget, the extra
  loss of producing watermarked text is higher at later checkpoints.
- **H-read.** Reading gets easier over pretraining: after the same training budget, the loss of
  the reading answer is lower at later checkpoints.

My expectation, recorded before the run: the extra loss before any training rises over pretraining
(as in E26). After a fixed budget I expect the extra loss in nats to be flat or falling, as in E26,
so H-write unsupported, unless cutting eleven words per passage changes the picture. I expect
H-read to hold weakly.

## The watermark

**Rule A (main): every verb is cut after each of its vowels.**

- Verbs: tokens that spaCy `en_core_web_sm` 3.8.0 tags `VERB` and that are alphabetic. Auxiliaries
  (tagged `AUX`: is, was, have ...) are not cut.
- Cuts: after each letter a, e, i, o, u (either case) that is not the word's last letter. y is not
  a vowel. " initiated" becomes " i|ni|ti|a|te|d", " took" becomes " to|o|k".
- Writing: the word, with its one leading space if the character before it is a plain space, is
  written piece by piece, each piece in its own canonical tokens. The text is unchanged.
- A verb is a watermark place only if its span starts and ends on token boundaries of the ordinary
  tokenization, it has at least one cut, and the tokens written differ from the ordinary ones.

**Rule B (optional, the owner decides): frequent one-token words cut the same way.** A fixed list
of the 200 most frequent alphabetic words of four or more letters in the training passages whose
form with a leading space is one token; every occurrence (any case) is cut after each vowel.
Reason: finding verbs needs grammar, which later checkpoints are better at, and in E26 general
learning speed hid any effect of the prior. A fixed list needs no grammar, so it tests the prior
alone.

**Visible reference.** The same pieces with a dagger "†" at each cut of rule A ("i†ni†ti†a†te†d").
The text changes and its tokens are the ordinary ones for that text.

On the 1,000 E26 test passages (tokenizer and spaCy only, no model):

| rule | places per passage | extra tokens | places that are one-token words |
|---|---|---|---|
| A: every verb, after each vowel | 10.7 | +23% | 93% |
| every verb, once after its first vowel run (fallback if A cannot be written) | 10.6 | +14% | 93% |
| main verb of each sentence, after each vowel run | 4.7 | +9% | 96% |
| B: 200 frequent one-token words, after each vowel run | 16.4 | +22% | 100% |
| third word of each sentence, after each vowel run | 4.0 | +6% | 93% |

The visible reference survives a text round trip in 297 of 300 passages checked.

## Data

Same source documents and passage pipeline as E26 (`experiments/e26_data.py`): passages of 128
ordinary tokens; train 8,640, validation 300, test 1,000, generation 200; no document in two
splits. A passage is used if every rule that is run has at least three places and the visible
reference stays as written after decode and encode. New code goes in `experiments/e27_*.py`;
`splittok/wm.py` and the side chat's files are not touched.

## Objectives (separate adapters)

**Writing.** Next-token loss on the passages written with the watermark, as in E26.

**Control.** The same on the passages in ordinary tokens, at every writing budget (E26 had it at
three).

**Reading.** Passage, then "Question: Does the text above carry the token watermark? Answer:",
answer " Yes" or " No". One example per training passage:

- 50% the passage with the watermark (Yes);
- the rest No: the passage in ordinary tokens, and the passage with misplaced odd tokens. The
  share of misplaced examples among all examples is 15% unless the calibration and the side chat's
  sweep say otherwise (fixed in an amendment before the main run).

Misplaced odd tokens, trained kinds (untargeted: the forger does not know the rule): (a) a stray
lone space token before a random word; (b) a random word cut in two at a random letter. Each odd
place is (a) or (b) with equal chance; words are drawn from all words, verbs included. Number of
odd places per passage, after the side chat's mix: 1, 2, 3 or 5 (55% of misplaced examples
together), one per sentence (20%), as many as the rule has places in that passage (15%), twice
that (10%).

Test sets, each from the 1,000 test passages: watermark; ordinary; a few misplaced tokens (1 to 5
places, kinds a and b: the headline for misplaced tokens); misplaced at the rule's own rate. Held
out, test only: (c) the right words with the wrong cut (every verb cut in two, away from the
rule's cuts); (d) the wrong words with the right cut (nouns cut after each vowel); (e) another
rule's full watermark (E26's lone space before the third word; rule B if it is run); (f) rule A on
every second verb.

## Training setup

As E26: rank-1 LoRA with alpha 1 on the attention q, k, v, o of all 32 layers (1,048,576 numbers);
a fixed number of randomly chosen numbers is trained through a gradient mask (a smaller budget is
a prefix of a larger one); AdamW, constant learning rate 3 / sqrt(numbers trained) (whole adapter
3e-4), batch 16, clipping 1.0, the 8,640 passages once (540 steps). New:

- Budgets above the whole rank-1 adapter if the calibration shows it cannot write the watermark:
  rank 8 and rank 64 (alpha = rank), every number trained.
- Held-out loss on the validation passages at steps 34, 68, 135, 270 and 540, so effort can also
  be read in passages seen.

## Measures

Headline, loss alone:

- **Writing: extra loss per watermark place (nats).** Loss of the writing adapter on the test
  passages with the watermark, minus the loss of the control adapter (same budget and seed) on the
  same passages in ordinary tokens, divided by the number of places. It counts both failing to
  write the watermark and getting worse at the rest of the text. Before training: the published
  checkpoint on both sides.
- **Reading: loss of the answer (nats; 0.69 is chance)** on a fixed test mix: half watermark, a
  quarter ordinary, a quarter with a few misplaced tokens.

Also reported: the writing figure as a share of the loss; for reading, with the side chat's names,
normal detection (watermark against ordinary: balanced accuracy and AUROC) and misplaced tokens
called watermark, by kind and number, held-out kinds separately; probability of the rule's pieces
at the watermark's places; trained parameters needed to reach a score of 75, where reached; loss
on ordinary text away from the watermark's places against the control; the extra loss by how
frequent the cut word is (does a stronger prior on a word cost more, and does that grow over
pretraining?); the validation-loss curves.

## Budgets: fixed by a calibration first

Three checkpoints, as E26's calibration: `o3-7b-s25000`, `o3-7b-s1413814`, `o3-7b-think-rl-final`.

- Writing rule A and control: 10,000; 100,000; whole rank-1; rank 8; rank 64 (rank 64 also at
  learning rate 1e-4).
- Reading rule A with 15% misplaced examples: 300; 3,000; 30,000; whole rank-1. At the whole
  rank-1 adapter also with 0% and 33%.
- The published checkpoint scored on every test set.

Rules for the main run, fixed now:

- Writing budgets: five, spread as evenly in log as the tried budgets allow, from the smallest
  tried budget at which the extra loss is under 90% of its before-training value at all three
  checkpoints up to the largest tried. Primary budget: the one whose extra loss, averaged over the
  three checkpoints, is nearest half the before-training value.
- Reading budgets: five between the largest tried budget with loss above 0.62 at all three
  checkpoints and the smallest with loss below 0.07 at all three (or the largest tried). Primary
  budget: the one whose average loss is nearest 0.35.
- Share of misplaced examples: the smallest share tried at which "a few misplaced tokens called
  watermark" is under 10% at all three checkpoints while normal detection falls by under 2 points
  against 0%. If none qualifies the owner decides.
- If no budget brings the extra loss under half its before-training value at any calibration
  checkpoint, rule A is too hard as it stands: the owner is told before the main run, with the
  one-cut fallback in the table above as the proposal.

## Main run

Per checkpoint (31: ten pretraining, eleven instruction tuning, ten RL, as E26):

| | runs |
|---|---|
| writing, rule A, five budgets | 5 |
| control, the same five budgets | 5 |
| reading, rule A, five budgets | 5 |
| visible reference: writing and reading at the three middle budgets | 6 |
| the published checkpoint, scoring only | 1 |
| second seed at the primary budget: writing, control, reading | 3 |
| **total** | **25** |

775 runs. Rule B, if the owner wants it: writing and reading at the three middle budgets (the
control is shared), 186 more.

## Verdict rule

Confirmatory: pretraining only, two tests, each at its primary budget on the mean of the two
seeds, exact permutation p of the Spearman correlation with tokens seen, one-sided, each at 0.025.

- H-write is supported if the extra loss per place rises; contradicted if it falls with two-sided
  p under 0.05; otherwise undecided.
- H-read is supported if the reading loss falls; contradicted if it rises with two-sided p under
  0.05; otherwise undecided.

Reported beside each verdict, without changing it: the same test on the share-of-loss version, on
the figure minus the visible reference's, at the other budgets, and for rule B. Everything else is
exploratory and labelled so: instruction tuning and RL (two-sided), the before-training figures,
the word-frequency analysis, the learning curves.

## Is the model broken?

As E26, with its confound fixed: loss on ordinary text against the control at every budget; 200
continuations of 100 tokens at temperature 0.7 at the primary and the largest budget, from the
adapter, the control and the published checkpoint, the last one also after a watermarked prefix;
automatic counts (share of verbs written by the rule, misspelled words, doubled spaces, loops);
blinded pairs judged by reader subagents at the primary budget. The owner's standard holds:
misspellings are unacceptable, intelligible drift from the original is acceptable, text that shows
the model was changed to leave a watermark is not.

## Agreed with the side chat (2 Dec)

The side chat (same owner, chat models on Tinker) is adding misplaced-token replays to its
detector step. Its plan and this one match. Shared definitions: kinds (a) stray lone space and (b)
random word cut in two as trained negatives; another rule's full watermark held out; its mix for
the number of odd tokens, adapted here from conversations to passages; its names "normal
detection" and "misplaced tokens called live" (here "called watermark"). It sweeps the share of
misplaced examples at 0, 5, 15, 33 and 50% and will send the table, which informs the share here.
Its generators (`experiments/e22_spurious.py`) are written for the Qwen tokenizer and are still
changing, so E27 has its own for plain passages. Not to be touched: `experiments/e22_spurious.py`,
`results/e22_spurious/`, `data/e22sp_*`, `experiments/e22_th.py`, `results/e22_th/`, the `th` rule
in `splittok/wm.py`.

## Cost

E26: 869 runs, $221 billed, about $0.25 a run. E27 runs are about 30% dearer (23% more tokens,
validation passes, some larger adapters): about $0.32.

- Calibration: about 55 runs, about $20.
- Main run, rule A with control and visible reference: 775 runs, about $250.
- Rule B: 186 runs, about $60.

Proposed hard caps, calibration included: $300 without rule B, $370 with it. The run stops at the
cap as in E26.

Modal app and volume: `split-tokens_individual_sub-e27_wordsplit-olmo_kill-2027-01-31`; the cached
weights of the 31 checkpoints are read from E26's volume. No model runs on the laptop.

## Limits known in advance

- The rule is whatever spaCy tags as a verb; its tagging errors are part of the rule.
- Rule A changes about a fifth of all tokens. "Per watermark place" assumes the cost adds up over
  places.
- Plain passages and small adapters with one learning-rate rule, not chat models or full
  fine-tuning.
- The visible reference changes the text, the watermark does not; they are matched in places and
  pieces only.
- The trained negatives are simple. A forger who knows the rule writes the watermark itself and
  passes by construction; reading does not defend against that.
- One seed except at the primary budget.

## Records

Every run saves its per-token losses, answers, training and validation loss, adapter, generated
text and settings, as E26 (`data/e27_runs/`); results and tables in `results/e27_wordsplit_olmo/`;
adapters listed in `results/e27_wordsplit_olmo/adapters.jsonl`.

## Amendments

### Amendment 1 (2 Dec 2026, before any code was run)

1. **Go-ahead.** After reading the plan and its costs the owner left for a break and wrote: "assume
   all permissions are approved and do reasonable things", and asked for aggressive parallelism. I
   take that as the go-ahead for the plan as proposed, with rule B, under the $370 cap.
2. **Decisions this note left to the owner, while he is away.** If no share of misplaced examples
   passes the rule, the share with the fewest "few misplaced tokens called watermark" is used
   among those whose normal detection is within 2 points of the 0% run, and the report says the
   rule failed. If rule A is too hard by the pre-set check, the fallback (`verb1`: only the first
   of rule A's cuts) replaces it if it passes the same check; if it fails too, rule A is run
   anyway at the largest budgets and reported as "could not be written".
3. **Calibration extended** so that a fallback needs no second round: besides rule A, a few runs
   each for `verb1`, rule B and the visible reference (30 runs per checkpoint, 90 in all, about
   $30 where the note said 55 and $20). The cap is unchanged.
4. **Fallback defined.** `verb1` cuts a verb once, at the first of rule A's cuts (after its first
   vowel that is not the last letter); the table above said "after its first vowel run", which
   differs only for verbs that start with two vowels.
5. **Interface.** File formats, job names and score definitions are fixed in
   `notes/e27_interface.md`, written before any code. Three agents build the data, the trainer and
   the scoring in parallel against it.

### Amendment 2 (2 Dec 2026, after the trainer's five test runs at one checkpoint, before the calibration)

What had been seen: five full-length test runs at `o3-7b-s25000` only (the published checkpoint,
writing at 10,000 and rank 64, a control at 10,000, reading at 3,000), $2.02. Writing rule A cost
29.4 nats per place before training and 13.2 at 10,000 trained parameters (45%); reading at 3,000
was at the ceiling (loss 0.005). So the planned grids started too high to bracket the primary
budgets. Changes, all made after seeing those numbers and before any calibration run:

1. **Calibration grid extended downward.** Added per calibration checkpoint: writing rule A and
   control at 1,000 and 3,000; reading rule A (15% misplaced examples) at 30, 100 and 1,000. With
   amendment 1's insurance runs the calibration is 37 runs per checkpoint, 111 in all, about $36.
   The selection rules are unchanged.
2. **One learning rate per budget.** Rank 64 is tried at 3e-4 and 1e-4. The rate with the lower
   final validation loss of the writing run, averaged over the three checkpoints, is used for
   writing, the control and reading at that budget (the driver takes one rate per budget).
3. **Reading headline spelled out.** "Loss of the answer" is the two-answer cross-entropy (the
   probabilities of " Yes" and " No" renormalised to sum to one; 0.69 = chance) on the test mix.
   The loss over the whole vocabulary, which is what is trained, is reported beside it.
4. **Deviations of the built code from the interface note** (none changes a score): rank-8 and
   rank-64 adapters are saved as whole vectors, the rank-64 ones (268 MB each) stay on the Modal
   volume and are listed in `adapters.jsonl`; generated text at seed 0 only; a finished job that a
   later plan wants text from generates it from its saved adapter; the driver records a hash of
   `data/e27/` at upload and refuses to launch if it changed.
5. **Seen in the same test runs, not acted on:** the reading adapter at 3,000 called nearly every
   held-out look-alike a watermark (nouns cut the same way 100%, the other rule 98%, the rule on
   every second verb 98%, right words with the wrong cut 46%). These kinds are held out by design
   and stay held out; the report will say what the reader does and does not tell apart.

### Amendment 3 (2 Dec 2026, during the calibration, before any calibration number was read)

An independent review of the code and data (a separate agent, read-only) recomputed the scores
of the five test runs from the raw records and matched them exactly, and found no bug in data,
trainer or scoring. It found one problem with the reading task and some gaps:

1. **Reading could be passed by counting tokens.** On the reading test file the watermarked
   passages average 157 tokens, ordinary passages 128, "a few misplaced tokens" 131 and "misplaced
   at the rule's rate" 140. The rule "Yes if the passage has at least 139 tokens" scores 99.2% on
   the headline mix. A reader like that knows nothing of the rule, and anyone adding enough odd
   tokens to a replay would pass as watermarked: the opposite of what the misplaced-token examples
   are for. **Change:** one more untargeted negative, `mis_match`: cuts at random letter
   boundaries in random words, as many words and cuts as the watermark has in that passage, tuned
   to within two tokens of the watermarked length. Half of the misplaced training examples are
   now of this kind (the rest keep the old mix); validation is 150 watermarked, 50 ordinary, 50
   few-misplaced, 50 matched; the test file gains 1,000 matched examples. The writing data does
   not change (byte-identical files).
2. **Reading headline mix** becomes watermark 1/2, ordinary 1/6, a few misplaced 1/6, matched
   misplaced 1/6. The old mix is reported beside it, and so is a counting-only baseline (a
   threshold on the number of tokens). What was known when this was decided: the five test runs at
   one checkpoint and the review's length figures; no calibration reading number and no trend.
3. **Share rule** now asks for both "a few misplaced tokens called watermark" and "matched
   misplaced tokens called watermark" under 10% at all three checkpoints (normal detection within
   2 points of the 0% run); the fallback of amendment 1 uses the mean of the two.
4. **Calibration in two rounds.** The writing, control and published-checkpoint runs of the first
   round stand. Its reading runs used the old reading data and are kept (`data/e27_runs_read_v1/`,
   `data/e27_v1/`) but not used for any choice. Second round on the new data, per calibration
   checkpoint: the published checkpoint; reading rule A with 15% misplaced examples at 30, 100,
   300, 1,000, 3,000, 30,000, whole rank-1 and rank 8; whole rank-1 at 0% and 33%; and, for
   information only, 33% at 3,000 and 30,000. 39 runs, about $13.
5. **Main run in two parts** (writing side first, reading side once the second round has fixed
   its budgets), so the writing half does not wait.
6. **Visible reference and rule B budgets:** "the three middle budgets" becomes "three consecutive
   budgets that contain the primary one" (the middle three whenever the primary is among them),
   so the figure "minus the visible reference" always exists at the primary budget.
7. **Rule B may be trimmed to fit the cap** ($370, unchanged): with the second calibration round
   the full design is projected at about $365. If the projection after the calibration is above
   $345, rule B runs at the primary budget at every checkpoint and at the other two budgets at
   the ten pretraining checkpoints only. The verdict's rule-B line needs only the primary budget.
8. **Fixes from the review:** trend tests use the learning rate the plan used (they dropped any
   budget at a non-default rate); the cost stop in the driver no longer loses track of a container
   after a polling error, and the cap must be given explicitly to every launch and wait.
9. **Stated limits from the review:** log-probabilities are saved from a half-precision output
   layer (steps of 1/16 nat in the yes-minus-no difference; exact ties of the top two predictions
   at about 2% of tokens), as in E26; the 64-token watermarked prefix for generated text ends
   inside a cut word in 33 of 200 passages (the damage counts drop the first word fragment).

### Amendment 4 (2 Dec 2026, after the first calibration round, before the main run)

First round: 111 runs at the three calibration checkpoints, $31 (about $0.28 a run; $34 billed
with the test runs). Numbers in `results/e27_wordsplit_olmo/calibration.json`.

1. **Writing, by the pre-set rules.** Extra loss per place before training: 29.4, 29.5 and 31.1
   nats at the three checkpoints. After training (mean of the three): 21.8 at 1,000 trained
   parameters, 15.6 at 3,000, 10.8 at 10,000, 6.2 at 100,000, 5.6 with the whole rank-1 adapter,
   4.6 at rank 8, 3.9 at rank 64. Rule A is not too hard by the pre-set check (11–17% of the
   before-training value at rank 64). Budgets: 1,000; 10,000; 100,000; whole rank-1; rank 64.
   Primary: 10,000 (36% of the before-training value on average). 3,000 would be nearer half
   (52%) but is not among the five budgets most evenly spread in log, and the rule picks the
   primary among the five. Even 1,000 is already under 90% at all three checkpoints (at most
   81%), so the range starts at the smallest budget tried.
2. **Rank 64 learning rate:** 3e-4 (final validation loss 2.376 against 2.417 at 1e-4), for
   writing, control and reading.
3. **Visible reference and rule B budgets:** 10,000; 100,000; whole rank-1 (the middle three).
4. **Rule B in full** (three budgets at every checkpoint): the projection with it, at the
   driver's conservative prices, is $344 for everything, under the $345 line of amendment 3.
5. **Seen in the first round, exploratory:** after 10,000 trained parameters the earliest
   checkpoint pays more per place (13.2 nats) than the last pretraining checkpoint (8.4) or the
   last RL checkpoint (10.8); before training the three are level. That is the opposite of
   H-write on three points; the main run decides.
6. **The side chat's sweep table arrived** (chat models, detector step, 0/5/15/33/50% misplaced
   examples): 15% is enough for sparse untargeted tokens, 5% is too few examples to be reliable,
   50% starts to cost normal detection, and held-out look-alikes are helped by more training
   steps rather than a larger share. It supports the 0/15/33 grid here; the share is still chosen
   by this note's rule on the second calibration round.

The writing part of the main run (558 runs, 30 of them already done in the calibration) is
launched now; the reading part follows the second calibration round.

### Amendment 5 (2 Dec 2026, after the second calibration round, before the reading half)

Second round: 39 runs on the length-matched reading data. With the first round and the writing
half of the main run, $191 billed.

1. **Reading on the new data** (loss of the answer on the headline mix, mean of the three
   checkpoints; 0.69 = chance): 0.700 at 30 trained parameters, 0.664 at 100, 0.442 at 300,
   0.149 at 1,000, 0.033 at 3,000, 0.005 at 30,000, 0.004 with the whole rank-1 adapter. Counting
   tokens alone would give 83% balanced accuracy on this mix; the reader passes that from 1,000
   on (94.1%) and reaches 98.8% at 3,000.
2. **Budgets by the pre-set rule:** between 100 (the largest budget with loss above 0.62 at all
   three) and 3,000 (the smallest with loss below 0.07 at all three), even in log: 100, 230, 550,
   1,300, 3,000.
3. **Primary budget 550, by my choice within the rule.** Three of the five were not run in the
   calibration, so "nearest a loss of 0.35" rests on interpolation between 300 (0.442) and 1,000
   (0.149): about 0.29 at 550, 0.50 at 230, 0.12 at 1,300. Recorded in
   `results/e27_wordsplit_olmo/calibration_overrides.json`.
4. **Share of misplaced examples: 15%, by the rule.** With the whole rank-1 adapter, "a few
   misplaced tokens called watermark" is 0.0% and "matched misplaced tokens called watermark"
   0.0–0.4% at the three checkpoints, normal detection within 0.1 point of the 0% run. Without
   misplaced examples (0%) the matched kind is called watermark 99–100% of the time. 33% also
   passes; the rule takes the smallest.
5. **Visible reference and rule B reading budgets:** 230, 550, 1,300.
6. **Seen in this round, exploratory:** held-out look-alikes are still mostly called watermark at
   3,000 trained parameters (nouns cut the same way 91%, the rule on every second verb 88%, the
   other rule 65%, right words with the wrong cut 18%), while untargeted cuts of the same amount
   are rejected (5%). The reader has learned "words cut after vowels", not "verbs".
7. **Writing half as run:** 558 runs, all back, none failed.

The reading half (403 runs, 6 of them already done in the calibration) is launched now.

### Amendment 6 (2 Dec 2026, after the main run; everything in it is post hoc)

The main run is complete: 1,024 runs, none failed, $318 billed of the $370 cap.

1. **The registered verdicts stand as registered.** H-write: contradicted (extra loss per verb at
   10,000 trained parameters falls over pretraining, 20.2 → 8.4 nats, exact two-sided p 5.5e-7).
   H-read: undecided (loss of the answer at 550 trained parameters 0.33 → 0.27, rho +0.04,
   p 0.92).
2. **The owner's objection to the writing measure (2 Dec), which the data bear out.** Loss per
   verb "would trivially improve over pretraining": a later checkpoint predicts the remaining
   pieces of a cut word better once the cut has begun, whether or not it would ever begin the cut
   itself. In free text the share of verbs written the watermark's way at 10,000 trained
   parameters hardly moves over pretraining (31.7% at the first checkpoint, 34.2% at the last;
   but see point 7) while the loss more than halves,
   and at 1,000 it is 1–5% while the loss falls from 26.6 to 19.4 nats. The loss is therefore
   not a measure of whether the watermark gets written, and the registered H-write verdict
   should not be read as "writing gets easier".
3. **Added after the run: writing judged by behaviour in free text.** 186 text-only jobs (no
   training: the saved adapters write 200 continuations of 100 tokens at temperature 0.7 after a
   watermarked start) so that every writing budget has text at every checkpoint: the token
   watermark at 1,000, 100,000 and the whole rank-1 adapter (10,000 and rank 64 had text
   already), the visible reference at 10,000, 100,000 and the whole rank-1 adapter. Plan
   `text_plan.json`, about $7. `experiments/e27_behave.py` reports, per checkpoint and budget:
   the share of verbs with a cut that are written exactly the watermark's way; misspelled words
   per 1,000 words, against the control and against the published checkpoint after the same
   start; verbs per 1,000 words; and the trained parameters at which half the verbs are written
   the watermark's way. Trends are exact Spearman tests per stage, one seed, not corrected for
   the number of tests. Output: `behaviour.json`, `BEHAVIOUR.md`, `figJ6_wordsplit_behaviour`.
4. **A second set of blinded-reader pairs** for the writing adapter and the control at rank 64
   (`readers_largest/`), because the damage question is sharpest where the watermark is actually
   written. Same instructions and the same judges as the first set.
5. **Why writing is defined at a pretraining checkpoint at all.** Nothing in E27 uses a chat
   format. Every checkpoint is used as a plain next-token predictor on plain passages; the
   writing adapter is trained to continue a passage in the watermark's tokens, and the test is
   whether it does so in its own continuations.
6. **The writing headline is switched from loss to behaviour, by the owner's decision (2 Dec,
   after seeing points 1 to 3).** The headline for writing is now: of the real verbs in the
   adapter's own continuations, the share written exactly the watermark's way, with misspelled
   words per 1,000 words beside it. The registered loss test is still reported, as registered,
   in section 2 of `SUMMARY.md`, and is no longer the headline. Reading keeps its registered
   measure. Because the switch was made after the result was known, every statement about
   writing behaviour is exploratory.
7. **Independent recount.** A fresh agent recounted four jobs with its own code: its shares of
   verbs written the watermark's way agree with `e27_gen_check.py` to within 0.3 points. It
   found one thing the count hides: a "verb" is whatever the tagger calls one, so an invented
   word cut after its vowels counted as following the rule, and at the first pretraining
   checkpoint with 10,000 trained parameters most of the verbs counted as following the rule
   were not words. The headline is therefore restricted to verbs that are in the word list of
   the strict misspelling count; the unrestricted share is reported beside it. Restricted in
   this way the share at 10,000 trained parameters is not flat: 6.2% at the first pretraining
   checkpoint, 32.2% at the last (rho +0.98), and the trained parameters needed to write half
   the real verbs the watermark's way fall from about 44,000 to about 24,000.
8. **The reading figure shows accuracy, not loss (owner's request, 2 Dec, after the result).**
   `figJ7_wordsplit_reading`: the share of the test mix that the reading adapter judges
   correctly (watermarked and unwatermarked passages weighted equally; 50 = chance; counting the
   tokens of a passage alone reaches 83), at 230, 550 and 1,300 trained parameters. The
   registered reading test stays on the loss of the answer and its verdict is unchanged.
9. **The writing headline leads with the damage (owner's challenge, 2 Dec, after the result).**
   The owner doubted that the high writing shares show a working model. They do not: at all 31
   checkpoints and every budget the writing adapter's continuations have about twice to twenty
   times the control's misspellings and more odd tokens outside the watermark's places, and the
   blinded readers judge them damaged more often than the published checkpoint's. The summary
   therefore states first that no adapter wrote the watermark cleanly, reads the shares as "the
   cuts can be forced", and calls the trend over pretraining confounded: a later checkpoint may
   only tolerate an adapter better. Whether clean writing gets harder over pretraining is not
   answered by this run. No number and no registered verdict changes.

### Amendment 7 (2 Dec 2026, after the main run; an exploratory follow-up run at the owner's go-ahead)

**Why.** The owner found the writing result confusing: untouched checkpoints write non-canonical
tokens less and less over pretraining, yet a trained adapter gets them written more. Read off the
records of the main run (registered measure, test passages, no new run):

- Before any training the extra loss per verb of the token watermark stays near 30 nats over
  pretraining (30.0 at the first checkpoint, 29.5 at the last), while that of the visible reference
  (the same pieces with a visible character at each cut, in ordinary tokens) falls from 42.3 to 16.8.
  The difference, the cost that is specific to hidden tokens, goes from -12.3 to +12.7 nats per
  verb.
- With 10,000 trained parameters or more that difference is gone at every checkpoint (between -0.4
  and +1.2 nats at 10,000; 0.1 to 0.4 at 100,000; -0.5 to +0.4 with the whole rank-1 adapter),
  and both seeds of the token watermark agree to 0.3 nats.

So the pretraining prior against hidden tokens grows, but 10,000 trained parameters remove it
entirely at every checkpoint; what is left is the cost of writing a word in pieces at all, which
is the same with and without hidden tokens and falls over pretraining.

**The run (`prior_plan.json`).** The token watermark and the visible reference written at 100,
300, 1,000 and 3,000 trained parameters at the ten pretraining checkpoints, seed 0, learning rate
3 / sqrt(k) as everywhere, no generated text: 80 jobs, of which 12 are already finished. No
control is needed: the difference between the two uses the same control on both sides.

**Stated before the run.** G(k) = extra loss per verb of the token watermark minus that of the
visible reference at the same number of trained parameters k.

- If the prior takes more to remove the longer the pretraining (the owner's intuition, in the
  one place it can still hold): at the small budgets G rises over pretraining (positive rank
  correlation over the ten checkpoints), and the smallest budget at which G is below 1 nat is
  larger at the later checkpoints.
- If the prior is removed by almost any training: G is near 0 at every checkpoint already at
  the smallest budgets.
- Also read: whether the token watermark's own extra loss rises over pretraining at any of
  these budgets (it falls at every budget of the main run).

Exact two-sided rank tests per budget, one seed, not corrected for the number of tests:
exploratory. G at the first checkpoints also contains the cost of the unfamiliar visible
character (the visible reference is the harder one there before training), so the trend from
the third checkpoint on is reported beside the trend over all ten. Expected cost about $20; the
cap of $370 on all of E27 stays.

**Outcome (2 Dec, 80 of 80 jobs, none failed; $19.44 billed, $337.34 in all).** G, first → last
pretraining checkpoint: 100 trained parameters -10.6 → +11.9; 300: -8.5 → +10.9; 1,000: -4.6 →
+5.6; 3,000: -2.1 → +1.4; 10,000: -0.4 → +0.4. From the third checkpoint on, G with 3,000 is
between +0.6 and +1.9 and does not rise over pretraining (rho -0.60, p 0.13); with 1,000 it is
+3.2 to +5.6 (rho +0.40, p 0.33). The smallest budget at which G is at most 1 nat is not larger
at the later checkpoints (100,000 at the third and fourth, 10,000 or 3,000 after). So the first
prediction is not borne out and the second only in part: 100 or 300 trained parameters leave the
prior almost untouched, a few thousand remove it, and no more are needed late in pretraining
than early, although the prior before training is about three times as large at the last
checkpoint as at the third. The token watermark's own extra loss falls over pretraining at every
one of these budgets (least with 100: 29.4 → 28.2). Tables: `results/e27_wordsplit_olmo/PRIOR.md`
(`experiments/e27_prior.py`); figure `figJ8_wordsplit_prior`.


### Amendment 8 (2 Dec 2026, after an independent review of Appendix A; post hoc, no new runs)

A reviewer of `APPENDIX_A.md` raised four points about measures, all accepted. Nothing was run on
a model; every count below is redone from the saved continuations.

1. **The free-text headline leaves the garbled verbs out.** "Of the real verbs, the share written
   the watermark's way" divides by the verbs that are real words. With 1 million trained
   parameters at the first pretraining checkpoint that share is 87%, while 60% of all verbs are
   not words. `experiments/appendix_a_verbs.py` sorts EVERY verb the tagger finds into four
   kinds (a real word cut the watermark's way; a real word cut another way; a real word left
   whole; not a real word) with the code of the free-text table (`e27_gen_check.count` gained
   one field, `any_known`); it reproduces the stored counts. Output
   `results/appendix_a/e27_verbs.json`, figure `figK2_verbs_split`. Appendix A uses this split;
   SUMMARY.md keeps amendment 6's table and points to it.
2. **One misspelling count.** E26 stored a cruder count than this experiment's strict one (it
   strips suffixes, so "believeed" passes). `experiments/appendix_a_recount.py` applies the
   strict count to E26's saved text, so the two watermarks can be set side by side
   (`figK_two_watermarks`). `results/e27_wordsplit_olmo/recount2/where_strict.py` splits the
   strict count by whether a word is written in pieces: the excess over the control sits in
   the cut words.
3. **Wording of the working hypothesis (amendment 7).** "A few thousand trained parameters
   remove the prior" is kept only as: the token watermark costs about what the visible
   reference costs once an adapter has learned the rule. Trained parameters are not the size of
   a change (the learning rate is 3 / sqrt(numbers trained)); the gap before training grows
   because the visible reference gets cheaper, the token watermark's own cost is flat; and in
   free text the visible reference stays a few points of verbs ahead at every budget.
4. **"Never clean" is about this rule and this budget.** The validation loss of the rank-64
   writing adapter was still falling over the last doubling of steps at all 31 checkpoints
   (median 0.05 nats, its control 0.01). One open-class rule was tried; the closed list of
   fifteen "th" words on Qwen is written cleanly.
