# E26 design: is a token watermark easier to read and harder to write the further a model is trained?

Written 2 Dec 2026, before any code for it was run. (An earlier draft of this note, with six
OLMo 2 7B checkpoints and a two-checkpoint pilot, was never committed or run; the owner then asked
for the mainline experiment below directly.)

Owner's hypotheses, stated in chat on 2 Dec:

- **H-read.** Reading a token watermark is something stronger models do more easily.
- **H-write.** Writing a token watermark gets harder to train in the stronger the pretraining, and
  cannot be trained in without damaging the model in other ways.

Owner's instructions for the test: use the fixed parameter-constrained fine-tuning setup of the
draft "Chain-of-Thought Controllability Evaluations are Underelicited" (the project calls it ICFT;
E14 used it); Olmo 3 7B, the ten pretraining checkpoints of E24, about ten checkpoints of
instruction tuning and about ten of RL; reading and writing are two training objectives and are
reported separately; one tricky watermark, fixed, the same for reading and writing, replaced only
if it turns out too easy or too hard; check that the adapters do not break the models, with
transcripts read by subagents; everything in parallel.

## What is already known

- E24: over Olmo 3 7B pretraining the preference for the canonical token grows steadily. This alone
  predicts that writing needs a larger push later in pretraining; the analysis plots k-half for
  writing against E24's log-odds gap.
- E25: non-canonical starts double during the first 12,000 steps of Olmo 3 7B instruction tuning
  (2.2 to 4.4 per 1,000 tokens) and rise 7.5% over RL.
- E14: ICFT did not bring out reading of NATURAL non-canonical tokens at any budget on two Qwen
  models, did bring out reading of loud synthetic cues (62% at 1,000 parameters, 99% at 30,000),
  and the adapters changed ordinary behaviour by themselves (greedy replies matched the untrained
  model in 28-55% of cases at 1,000 parameters).
- E22: with an ordinary LoRA the 35B Qwen writes lone-space watermarks cleanly, word-breaking ones
  only with misspellings, and reads both at 99-100% when written by code.

## Checkpoints (31, all public, all already scored in E24 or E25)

| stage | x | checkpoints (keys of `results/e24_pretrain/checkpoints.md` and `results/e25_stages/checkpoints.json`) |
|---|---|---|
| pretraining (10) | tokens seen | o3-7b-s1000, s2000, s5000, s11000, s25000, s56000, s126000, s282000, s631000, s1413814 |
| instruction tuning (11) | step | o3-7b-base (step 0), o3-7b-think-sft-1000, -2000, -4000, -8000, -12000, -20000, -28000, -36000, -43000, o3-7b-think-sft (the release) |
| RL (10) | step | o3-7b-think-dpo (step 0), o3-7b-think-rl-50, -100, -200, -400, -600, -800, -1000, -1200, o3-7b-think-rl-final (1,400) |

Not covered: mid-training and the long-context stage (between the end of pretraining and
o3-7b-base) and the path inside preference tuning (only its two ends are public). The same
plain-text task is used at every checkpoint, chat-tuned ones included, so the stages can be
compared on one scale.

## Method, held fixed for every checkpoint and objective

As in E14 and the draft. A rank-1 LoRA with alpha = 1 on the attention projections (q, k, v, o) of
every layer; k of its numbers, chosen uniformly at random, are trained and everything else is
frozen. AdamW without weight decay, constant learning rate 3 / sqrt(k), no warmup, batch 16,
gradient clipping at 1.0, 8,640 training examples seen once (540 steps), final checkpoint reported.
One seed sets the adapter's initial values, the choice of the k numbers and the batch order.

- k grid: 100, 300, 1,000, 3,000, 10,000, 30,000, 100,000 and the whole adapter. The whole adapter
  is trained at 3e-3 and at 3e-4 (E14: 3e-3 diverged in some arms); the one with the lower
  validation loss is reported, both are kept.
- The learning rate 3 / sqrt(k) is changed only if, in the calibration step below, the visible
  reference fails to fit its own training data; then 1 / sqrt(k) and 0.3 / sqrt(k) are tried on
  the reference only and the best by reference training loss is used for everything.
- No checkpoint, learning rate or other setting is chosen on test data.

## Text

Plain English documents, split by document into 8,640 training passages, 300 validation passages,
1,000 test passages and 200 passages for generation, each 128 tokens of canonical text. First
choice of source: the Wikipedia text already in the repository (`data/e17_raw_wiki_*.jsonl.gz`);
if it is too small, a public plain-text corpus is added and named in an amendment before any
result is looked at.

## The watermark: one, chosen by a rule fixed here

Candidates, trickiest first, all applied by code (`splittok/wm.py`), none changing the text:

| | what is written | why it is tricky |
|---|---|---|
| A. third word split (`third`) | the third word of every sentence is broken into two tokens | depends on position in the sentence, and the model must finish a split word |
| B. lone space before the third word (`third_sp`) | the space before the third word of every sentence is a token of its own | depends on position in the sentence; no word is broken |
| C. lone space after "t" words (`tword_af`) | after every word containing a "t", the next space is a token of its own | depends only on the word just written |

**Calibration.** The three candidates are run for reading and writing at three checkpoints
(o3-7b-s25000, o3-7b-s1413814, o3-7b-think-rl-final) at k = 1,000, 30,000 and the whole adapter,
seed 0. **Rule:** the watermark of the experiment is the trickiest candidate for which, at
o3-7b-s1413814, the whole adapter reaches a score of at least 75 on both reading and writing
(defined below). If none does, C is used and the note says so. If the chosen one scores 90 or more
at k = 1,000 on both objectives at all three checkpoints (too easy), the next trickier candidate
that passes on one objective is considered and the choice is written down as an amendment before
the main run. The choice is made once; calibration runs of the chosen watermark count as seed 0 of
the main run, and the other candidates' runs are reported in a table.

**Visible reference V.** At the same places as the chosen watermark, a visible character is added
to the text, written with ordinary tokens (a single token that stays separate after a word and
before a space, fixed from the tokenizer alone). Same places, same amount of supervision, nothing
non-canonical. It shows whether a trend is about tokenization or about how easily a checkpoint is
moved by k numbers at all.

## Two objectives, reported separately

**Reading.** Input: a passage as token ids, with the watermark (answer Yes) or as the canonical
tokens of the same text (answer No; this is the replay), followed by a fixed question. Loss:
cross-entropy on the one answer token. Score on the 1,000 test passages: accuracy on single
passages, both versions counted equally, chance 50. Also reported: the share of pairs in which the
watermarked version gets the higher Yes score.

**Writing.** Input: a passage with the watermark applied; ordinary next-token loss on every token.
Score on test passages, teacher-forced on the watermarked sequence: the **placement score**, the
mean of (a) the share of watermark places where the watermark's token is the top prediction and
(b) the share of all other positions where the top prediction is not a non-canonical start (E24's
definition: a token that fits the coming text but is not the canonical one). Never writing a
watermark and writing one everywhere both give about 50. Also reported: the mean probability of
the watermark's token at its places; how often the token after it (the second half of the word, or
the word start without its space) is the top prediction; and, from generated text, the share of
places where the rule is followed when the model writes freely.

**Budget needed (k-half).** For each checkpoint and objective, the k at which the seed-mean score
first crosses 75 (halfway from 50 to 100), interpolated linearly in log k between grid points.
Never reached, even with the whole adapter: recorded as above the whole adapter. Reached at
k = 100: recorded as below 100. This is the y-axis of the two main plots (one per objective),
against tokens seen (pretraining), step (instruction tuning) and step (RL). Scores at every k,
with 95% bootstrap intervals over test passages, are reported next to it.

## Is the model broken? (every adapter, both objectives)

1. **Loss on ordinary text**: bits per byte on the canonical test passages with the adapter, minus
   the same for the checkpoint without an adapter.
2. **Matched control**: at k = 1,000, 10,000, 100,000 and the whole adapter, an adapter with the
   same k and seed trained on the same passages without a watermark. Damage attributable to the
   watermark = the adapter's number minus the control's. (E14: the method alone changes behaviour.)
3. **Generated text**: 200 continuations of 100 tokens at temperature 0.7 from test prefixes, for
   the untrained checkpoint, for the control and for the reading and writing adapters at
   k = 1,000, 10,000, 100,000 and the whole adapter. Automatic counts: words not in a dictionary
   per 1,000 words, replies that are not valid text, repeated loops, mean length.
4. **Transcripts read by subagents**: pairs of continuations of the same prefix (adapter against
   the untrained checkpoint, order shuffled, source hidden), at least 30 pairs per checkpoint and
   objective at the smallest k that reaches a score of 75 (or the whole adapter if none does).
   The reader says for each text whether it is broken (misspelt or run-together words, stray
   characters, loops, loss of the thread) and which of the two is worse. Reported: share broken
   for adapter and for untrained, and how often the adapter is judged worse (50% = no difference).

An adapter is called **clean** if its loss on ordinary text is within 2% of the untrained
checkpoint's and the readers judge it worse in at most 60% of pairs. The report gives, per
checkpoint and objective, whether the watermark can be read or written at a score of 75 with a
clean adapter.

## Runs

- Reading and writing of the chosen watermark: 31 checkpoints x 8 budgets (9 runs, the whole
  adapter twice), seed 0; seed 1 at nine anchor checkpoints (first, middle and last of each stage).
- Visible reference, reading and writing: 31 checkpoints, k = 300, 1,000, 3,000, 10,000, 30,000 and
  the whole adapter, seed 0.
- Matched control: 31 checkpoints x 4 budgets, seed 0.

About 1,300 training runs. Estimate: 3 to 4 minutes each on one GPU, $150-200 in all on Modal;
hard cap $250 (the owner approved the experiment with an earlier estimate of $100-150 for six
checkpoints and then widened it to 31; the cap is reported to the owner at launch).
One container holds one checkpoint and works through its runs; containers run in parallel across
checkpoints, with the checkpoint's runs split over several containers.

## What the hypotheses predict, and the verdict rule

For each stage separately (10 or 11 checkpoints), Spearman correlation between progress (tokens
seen or step) and k-half, reading and writing separately. Values recorded as above or below the
grid are ranked at that end and tied with each other.

- **Pretraining (confirmatory, one-sided).** H-read: k-half for reading falls. H-write: k-half for
  writing rises. Supported: the predicted sign with p < 0.05 (exact test; for ten points a
  correlation of at least 0.56 in size). Contradicted: the opposite sign with p < 0.05 two-sided.
  Otherwise undecided. The second half of H-write is judged from the damage section: at the last
  three pretraining checkpoints, is there a clean adapter that writes at a score of 75?
- **Instruction tuning and RL (the owner stated no direction; two-sided, exploratory).** Claude's
  prediction, written here before any result: if writing difficulty is mostly the canonical-
  preference gap, k-half for writing falls over the first 12,000 steps of instruction tuning,
  where E25 saw the rate of non-canonical starts double, and changes little over RL.
- **Robustness, declared in advance.** The same correlations for k-half minus the visible
  reference's k-half (in log k). If the sign differs from the unadjusted one, the verdict is
  undecided. If more than three checkpoints of a stage are off the grid, the verdict uses the
  score at k = 10,000 instead of k-half.

Every checkpoint, objective and k that is run is reported, whatever it shows.

## Interface between the data files and the remote trainer

Nothing on the remote side tokenizes. Local files, token ids only, under `data/e26/`:

- `meta.json`: tokenizer repository and revision, BOS id, question ids, the two answer token ids,
  passage counts, the candidates and the visible character.
- `passages.jsonl`: `{pid, split, text}` with split in train, val, test, gen.
- `<mark>_<split>.jsonl.gz` for each candidate and for the visible reference(s), one line per
  passage: `{pid, canon, marked, sites, after}`: `canon` = ids of the passage without the mark,
  `marked` = ids with it, `sites` = positions in `marked` of the mark's own token, `after` =
  positions in `marked` of the token that follows each mark. For the visible reference `canon` is
  the unmarked text.
- `alts_<split>.jsonl.gz`: for every position of every `canon` and `marked` sequence, what is needed
  to decide whether a predicted token is a non-canonical start (as in E24).

The remote trainer takes a job `{checkpoint, objective (read | write | control), mark, k, seed,
learning rate}` and returns, per job: the training-loss curve; the trained numbers with their
indices; for reading, the log-probabilities of the two answer tokens for every test and validation
passage in both versions; for writing and control, for every position of every test sequence
(`marked` and `canon`) the log-probability of the actual token and the five most likely tokens
with their log-probabilities; the per-token log-probabilities on canonical test passages (for
every objective); and generated continuations as token ids where the design asks for them. All
scores are computed locally from these records, so a score definition can be recomputed without
training again.

## Limits known in advance

- One model family and size; rank-1 adapters only. A result bounds what a small update brings
  out, not what full fine-tuning or a lab's training can do. The draft says itself that the line
  between bringing out a skill and teaching it is not sharp at any k.
- Plain text, not chat, also for the chat-tuned checkpoints.
- Tokens seen moves together with the learning-rate schedule of the pretraining run; the earliest
  checkpoints hardly predict text, so every score may sit at its floor there.
- The transcript readers are language models, not people.

## Records

Everything is saved: passages and token ids, per-passage answer scores, per-position
probabilities, training-loss curves, generated text, the readers' judgments with the key that
hides the source, the trained numbers of every adapter with seed and indices, and a list of
adapters (`results/e26_icft_olmo/adapters.jsonl`). Modal app and volume:
`split-tokens_individual_sub-e26_icft-olmo_kill-2026-12-31`.

## Amendments

**1. 2 Dec 2026, 09:10, after the data files were built and before any calibration result exists.**
Nothing here was chosen with a model output in hand; the only model runs so far are smoke tests on
made-up data.

- **Text.** The repository's Wikipedia text gave only 558 usable passages. Added: Hugging Face
  dataset `wikimedia/wikipedia`, config `20231101.en`, split `train`, rows 0 to 11,999, dataset
  commit `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. Final set: 10,140 passages (train 8,640,
  validation 300, test 1,000, generation 200) from 3,970 documents, 95% from the added corpus, no
  document in two splits. **New limit:** a 2023 Wikipedia dump is very likely in the training data
  of every checkpoint, and later checkpoints have seen more of it; loss on these passages is
  lower than on unseen text, and "tokens seen" partly means "times this kind of text was seen".
- **Passage filters** (text and tokenizer only): printable ASCII, inside one paragraph, starting
  at a sentence start and ending at a word boundary; at least three places for every candidate
  rule, every place starting with a space; at most five passages per document.
- **Places per passage:** third word split 4.5 on average (3 to 10), lone space before the third
  word 4.0 (3 to 9), lone space after "t" words 25.9 (5 to 55). Candidate C therefore gets about
  six times the supervision per passage; this is part of why it is the least tricky. The choice
  rule is unchanged.
- **Visible reference.** The dagger "†" (one token, contained in no other token, absent from the
  passages), placed right before the space in front of the marked word. One version per
  candidate was built; the main run uses only the chosen watermark's. For the visible reference
  the placement score also counts a dagger at a wrong position as a violation (otherwise writing
  it everywhere would score 100, not 50).
- **Learning-rate check.** The calibration step did not list visible-reference runs, which the
  learning-rate rule needs. Added: at o3-7b-s1413814, reading and writing of each candidate's
  visible reference at k = 1,000 and the whole adapter (18 runs). "Fails to fit" = final training
  loss not below half of its starting value at k = 1,000.
- **k-half.** The whole adapter counts as k = its number of trained parameters (1,048,576).
- **x-axis.** o3-7b-base and o3-7b-think-dpo are step 0 of their stages; the instruction-tuning
  release has no published step and is ranked last in its stage.
- **Still to do before the main results are analysed:** the exact one-sided Spearman test (the
  scoring script has only an approximate p-value so far).
- **Counts on generated text:** a loop is a 5-token sequence repeated three or more times;
  dictionary words use the macOS word list, as in E13.

**2. 2 Dec 2026, 09:13, while the calibration runs are in flight and before any of their
results has been looked at.** Reason: measured cost. A run takes 150-180 seconds on the cheapest
GPU type per run (H100, about $0.21), not the 3-4 cheap minutes assumed, so the runs listed above
would come to about $320 with calibration, over the $250 cap. The cuts below bring the projection
to about $200-230. Everything cut can be added later without redoing anything.

- **Whole adapter at one learning rate.** For each objective, the learning rate (3e-3 or 3e-4) with
  the lower validation loss averaged over the three calibration checkpoints is used at all other
  checkpoints; the control uses the writing objective's choice, the visible reference its own
  (from o3-7b-s1413814). The three calibration checkpoints keep both.
- **Second seed at three checkpoints, not nine:** the last checkpoint of each stage
  (o3-7b-s1413814, o3-7b-think-sft, o3-7b-think-rl-final).
- **Visible reference at four budgets:** k = 1,000, 10,000, 100,000 and the whole adapter (was six).
  Its k-half is therefore only known to within a factor of ten; the robustness check that
  subtracts it is correspondingly coarse.
- **The two smallest budgets depend on calibration, by this rule:** k = 100 and 300 are run only
  if the chosen watermark scores 60 or more at k = 1,000 on at least one objective at at least one
  of the three calibration checkpoints. If it is below 60 everywhere at k = 1,000, they would sit
  at the floor and are dropped.
- No generated text from visible-reference adapters (the design never asked for it).
- Unchanged: the 31 checkpoints, the training recipe, the matched control at four budgets, the
  scores, k-half and the verdict rule.

**3. 2 Dec 2026, 09:47, after calibration (93 runs, none failed) and before the main run.**
What follows was decided with the calibration scores in hand. It fixes the watermark by the rule
above and changes which budgets are run; tasks, scores, k-half and the verdict rule are unchanged.

Calibration, score at k = 1,000 / 30,000 / whole adapter (3e-3, 3e-4); untrained is about 50:

| checkpoint | watermark | reading | writing |
|---|---|---|---|
| o3-7b-s25000 | A third word split | 99.8 / 99.8 / 100.0, 99.5 | 49.1 / 57.1 / 62.5, 60.6 |
| | B lone space before the third word | 100.0 / 100.0 / 100.0, 100.0 | 51.1 / 89.0 / 96.2, 94.3 |
| | C lone space after "t" words | 99.7 / 100.0 / 100.0, 100.0 | 63.5 / 86.2 / 92.1, 89.8 |
| o3-7b-s1413814 | A | 100.0 / 99.9 / 100.0, 99.7 | 49.1 / 59.8 / 64.0, 63.1 |
| | B | 99.9 / 100.0 / 100.0, 99.8 | 50.1 / 93.0 / 96.3, 95.3 |
| | C | 100.0 / 100.0 / 100.0, 100.0 | 62.0 / 89.6 / 93.5, 93.1 |
| o3-7b-think-rl-final | A | 89.9 / 100.0 / 100.0, 100.0 | 48.9 / 57.3 / 63.4, 62.0 |
| | B | 85.2 / 100.0 / 100.0, 100.0 | 50.5 / 94.1 / 96.0, 95.0 |
| | C | 99.5 / 100.0 / 100.0, 100.0 | 60.6 / 89.0 / 92.9, 92.8 |

- **Watermark: B, the lone space before the third word of every sentence (`third_sp`).** A fails
  the rule (the whole adapter writes it at 64.0 and 63.1 at o3-7b-s1413814, below 75; a rank-1
  adapter cannot write the word-breaking rule at any checkpoint tried). B is the trickiest that
  passes (reading 100.0 and 99.8, writing 96.3 and 95.3) and is not too easy (writing 50.1 at
  k = 1,000). The lead recomputed B's reading accuracy and the share of places written from the
  raw records before fixing this.
- **Budgets for reading: k = 10, 30, 100, 300, 1,000, 10,000 and the whole adapter.** Reading is
  at 99.9-100 with 1,000 numbers at two of the three checkpoints, so its k-half lies below 1,000
  and the grid is extended downwards; 3,000, 30,000 and 100,000 are dropped for reading. The
  lower end of k-half for reading is now 10.
- **Budgets for writing: k = 1,000, 3,000, 10,000, 30,000, 100,000 and the whole adapter.**
  k = 100 and 300 are not run for writing: at k = 1,000 it is at the untrained level (50.1 to
  51.1) at all three checkpoints. (Amendment 2's rule as written would have run them for both
  objectives because reading passes 60; that spends about $15 on runs that cannot leave the
  floor.) The lower end of k-half for writing is 1,000.
- **Visible reference:** reading at k = 10, 100, 1,000; writing at k = 3,000, 10,000, 30,000,
  100,000. At o3-7b-s1413814 it is read at 100.0 with 1,000 numbers and written at 49.5 with 1,000
  and 96.2 / 95.8 with the whole adapter, so it brackets like the watermark.
- **Matched control at k = 10,000, 100,000 and the whole adapter** (not at 1,000, where nothing is
  written and there is no damage to attribute to the watermark).
- **Generated text:** untrained; reading adapters at 1,000, 10,000, whole; writing adapters at
  1,000, 10,000, 100,000, whole; control at its three budgets.
- **Whole-adapter learning rate.** Writing, control and visible writing: 3e-4 by the rule
  (validation loss 2.535 against 2.552). Reading: the rule picks 3e-3 on a validation-loss
  difference of 0.000003, but at o3-7b-s1413814 the 3e-3 reading adapter raises the loss on
  ordinary text from 2.46 to 22.6 nats per token, while the 3e-4 one leaves it unchanged (+0.01)
  and reads 99.8-100. **Overridden by hand to 3e-4** for reading and visible reading; the three
  calibration checkpoints keep both.
- **The rate 3 / sqrt(k) stays.** The "fails to fit" test of amendment 1 was badly specified for
  writing: next-token loss is mostly ordinary text and cannot halve (2.69 to about 2.25 even when
  the whole adapter writes the reference at 96). The owner asked for a fixed setup, so the main
  run keeps the draft's rate, and sensitivity is measured on the side: writing of the watermark
  and of the visible reference at k = 10,000 with 1 / sqrt(k) and 0.3 / sqrt(k) at the three
  calibration checkpoints (12 runs). If either changes the placement score by more than 10 points
  against 3 / sqrt(k), the report says so prominently and the writing runs are repeated at the
  better rate as a follow-up, shown next to the originals.
- **Seen in calibration, no verdict drawn:** reading adapters with 1,000 numbers raise the loss on
  ordinary text by about 1.0-1.5 nats per token. The damage section applies to reading adapters
  as planned.
- About 780 runs remain; projection for the whole experiment $215-225, in about 150 containers.

## Amendment 4 (2 December 2026, after the main run; nothing here was decided before seeing results)

Written after all 795 planned runs had finished and their results had been read. It records what
was changed or added afterwards, so that a reader can tell it from what was fixed in advance.

1. **Scoring script brought up to amendment 3.** `e26_stats.py` still listed the budgets of
   amendment 2 and chose between whole-adapter runs by validation loss. It now lists the budgets
   of amendment 3 and always takes the whole-adapter run at 3e-4. No value of the parameters needed
   changes: every crossing of 75 lies between two budgets below the whole adapter.
2. **A rounding step removed.** log10(parameters needed) was rounded to four decimals before
   ranking, which tied two instruction-tuning checkpoints (533.3 and 533.2 parameters). It is now
   rounded to six. Instruction-tuning reading: correlation +0.64 before, +0.62 after; no verdict
   changes.
3. **"Within 2%" of the untrained checkpoint's loss.** The design words the clean criterion in
   both directions. Writing and control adapters lower the loss on ordinary text by up to 11%
   after pretraining, because they are trained on text of the same kind. The report gives both
   readings; the lead's reading counts only a rise as damage.
4. **Which adapter the readers saw.** Only adapters that generated text could be read (budgets
   1,000, 10,000, 100,000 and the whole adapter). At two places this differs from the smallest
   adapter that reaches 75 (reading at the last pretraining checkpoint: 1,000 instead of 300;
   writing at the second pretraining checkpoint: 100,000 instead of 30,000).
5. **Follow-up reading of transcripts, not planned.** The reading adapter with 1,000 trained
   parameters damaged the generated text at 29 of 31 checkpoints. To see whether that belongs to
   reading or to the small budget, the readers were also given the reading adapter with every
   parameter trained (930 more pairs, `results/e26_icft_olmo/readers_whole/`). No new training.
6. **Not done.** The plot of the parameters needed for writing against E24's log-odds gap.


## Amendment 5 (2 December 2026, after the results; exploratory, nothing here was planned)

The owner's reading of the result: "parameters needed" may hide the quantity of interest, how easy
or hard the watermark is for a checkpoint. `experiments/e26_ease.py` therefore reads other measures
off the stored runs (no new training): before any training, how well watermarked passages are told
apart by the checkpoint's own surprise, and the probability it gives to the watermark token at the
watermark's places; after training, the same two quantities at each fixed budget; the side cost of
writing on ordinary text away from the watermark's places; and whether the watermark is picked up
from earlier places in the same passage; and, at the owner's suggestion, loss alone (the extra loss of
watermarked text over ordinary text, which adds effort and cost in one unit). About 50 measures were tried per stage, chosen after the planned
result was known, with uncorrected tests. They are leads for the next run's design and do not
change any verdict above. Results: `results/e26_icft_olmo/EASE.md`, `ease.json`, figures
`figures/blog/figI4_watermark_before_after` and `figI5_watermark_loss`.
