# E27: loss of reading and of writing a word-splitting token watermark, over the training of Olmo 3 7B

## READING

The run is complete: 1,024 runs, none failed. Neither hypothesis is supported, and point 5 gives a working hypothesis for why. **No adapter wrote the watermark without damaging the text**, so the writing scores below show how far the cuts can be forced, not that a working model writes the watermark; whether clean writing gets harder or easier over pretraining is not answered by this run. For writing, the headline is what the adapters write in free text; the owner switched it after the run (amendment 6) because the registered loss measure does not show whether the watermark gets written. Everything about writing behaviour is therefore exploratory: one seed, 200 continuations per checkpoint, p values not corrected for the number of tests. The two registered tests are reported as registered in section 2.

**1. Writing, the headline: the adapters force the cuts, but they damage the text at every budget.** Of the real verbs in the adapter's own continuations, the share written exactly the watermark's way, at the first → last pretraining checkpoint (exact two-sided p of the trend over the ten checkpoints), with two measures of damage in the same text: misspelled words per 1,000 words, and odd tokens outside the watermark's places per 1,000 tokens (words cut that the rule leaves whole):

| trained parameters | token watermark: real verbs written its way | visible reference: the same | damage: misspelled words per 1,000 | damage: odd tokens outside the places per 1,000 |
|---|---|---|---|---|
| 1,000 | 0.1 → 1.5% (p 0.3304) | not run | 28.6 → 50.1 | 3.3 → 7.8 |
| 10,000 | 6.2 → 32.2% (p 2.1e-05) | 6.0 → 44.0% (p 0.0011) | 114.6 → 64.2 | 14.8 → 13.8 |
| 100,000 | 73.8 → 79.4% (p 0.8916) | 82.8 → 84.4% (p 0.3304) | 154.2 → 49.5 | 11.2 → 5.2 |
| 1 million (whole rank-1 adapter) | 87.3 → 86.4% (p 0.0268) | 84.2 → 88.0% (p 0.2632) | 148.9 → 42.5 | 8.2 → 4.7 |
| 67 million (rank 64) | 96.6 → 92.3% (p 0.0008) | not run | 43.8 → 24.1 | 3.5 → 2.9 |
| control with 10,000 (ordinary tokens, no watermark) | none | none | 7.7 → 12.6 | 1.6 → 0.2 |

- **The share above is taken over the real verbs only, so it leaves out every verb the adapter garbles.** `results/appendix_a/e27_verbs.json` (`experiments/appendix_a_verbs.py`, figure `figK2_verbs_split`) sorts every verb, real or not, into four kinds: a real word cut the watermark's way, a real word cut another way, a real word left whole, not a real word. Appendix A (`APPENDIX_A.md`) reports that split in place of this share.
- **No budget writes the watermark cleanly; read every share above with that in mind.** At every budget and at every one of the 31 checkpoints the text has about twice to twenty times the control's misspellings, and more odd tokens outside the watermark's places than the control ever has. By the project's standard (misspellings are unacceptable) no adapter passes: a high share means the cuts can be forced, not that a working model writes the watermark. Blinded readers judged the writing adapter's continuation damaged in 78% of pretraining pairs at 10,000 trained parameters and 50% at rank 64; the control's ordinary text 4% and 6%. The published checkpoint, continuing the same watermarked start without any adapter, was judged damaged in 48% and 39%: a watermarked start alone garbles what follows.
- **How much gets written is set mostly by the number of trained parameters.** With 1,000 almost nothing, with 10,000 a minority of verbs, from 100,000 on most of them. Over pretraining the share at 10,000 rises, because the early checkpoints mostly produce invented words cut in the watermark's style: only 50.9% of the verbs they write there are real words, against 80.9% at the end (counting invented words too, the share looks flat: 31.7 → 34.2%). The trained parameters needed to write half the real verbs the watermark's way fall from 44,445 to 23,829 (correlation -0.96, p 4.9e-05); for the visible reference from 37,418 to 14,102. The one movement in the direction of the hypothesis is small: at 1 million and at 67 million trained parameters the share falls by one to four points over pretraining (p 0.0268 and 0.0008); the visible reference shows no such fall at 1 million (p 0.2632) and was not run at 67 million.
- **The trend over pretraining is confounded with this damage.** Misspellings under the writing adapter fall several-fold over pretraining at 10,000 to 1 million trained parameters, while the control's stay low throughout, and at the first checkpoints the adapters write mostly invented words. The rise of the share at 10,000 and the fall of the trained parameters needed may therefore only show that a later checkpoint tolerates an adapter better, not that the watermark becomes easier to write. The run cannot separate the two, because clean writing was reached at no checkpoint. The visible reference garbles as much (1 million: 179.4 → 37.9), so the damage is about writing a word in unusual pieces, not about hidden token ids.
- **Other side effects.** The writing adapters raise the loss on ordinary text against the control by 3 to 5% (10,000 trained parameters) and 7 to 12% (rank 64). At rank 64 they write as many verbs per 1,000 words as the control at every checkpoint; with 10,000 trained parameters fewer at the first four pretraining checkpoints (`BEHAVIOUR.md`).
- Instruction tuning and RL change little in any of this (`BEHAVIOUR.md`).

**2. The registered writing test: contradicted; its measure misleads.** The extra loss per verb at 10,000 trained parameters falls over pretraining, 20.19 → 8.37 nats (correlation -1.00, two-sided p 5.5e-07); the hypothesis predicted a rise. Most of the fall is in finishing a verb whose cut has already begun: on the test passages the loss of the pieces after the first goes 14.0 → 4.3 nats, that of the first piece (which verb, and that it is cut) 7.9 → 5.6. A falling loss therefore says that later checkpoints spell a cut word better, not that they more readily cut it. It should not be read as "writing gets easier".

**3. Reading: no trend over pretraining.** Share of the test mix that the reading adapter judges correctly (50 = chance; counting the tokens of a passage alone reaches 83), first → last pretraining checkpoint (`figJ7_wordsplit_reading`): with 230 trained parameters 55.8 → 77.5% (p 0.0734), with 550 86.2 → 88.7% (p 0.7850), with 1,300 96.2 → 97.3% (p 0.8113); before any training 50.0 → 51.0%. How well the watermark is read is set by the number of trained parameters, not by the checkpoint, and at 550 the reader is only a little above what counting tokens would give. The registered test, on the loss of the answer at 550 trained parameters, is undecided: 0.330 → 0.272 (correlation +0.04, two-sided p 0.9184); section 3 has the other budgets. The reader has learned "words cut after vowels", not "verbs": nouns cut the same way are called a watermark 81 to 95% of the time, verbs cut at the wrong letter 8 to 24%, random words cut at random letters 21 to 44%. These small reading adapters raise the loss on ordinary text by 14 to 58% against the published checkpoint, and readers judged their continuations damaged in 66% of pretraining pairs.

**4. Against the figure of untouched checkpoints (`figH_pretraining`).** That figure says that pretraining steadily lowers the preference for non-canonical tokens, and that the ability to finish a split word appears early and does not grow. This run is consistent with both for untouched checkpoints: odd tokens in the control's ordinary text go 1.6 → 0.2 per 1,000 tokens over pretraining (p 0.0667; the published checkpoint 0.8 → 0.4, p 0.1663), and reading shows no trend. On the further step, that the watermark becomes harder to train in, this run is silent: no adapter wrote it cleanly, so the cost of clean writing was not measured. What was measured points the other way (the trained parameters needed to write half the real verbs the watermark's way fall, 44,445 → 23,829, and misspellings fall), but both are confounded with how well a checkpoint tolerates an adapter at all (point 1). Point 5 gives what the loss shows on this. What the figure would not predict is point 2: once an adapter is trained, finishing cut words improves strongly with pretraining.

**5. A working hypothesis (amendment 7, exploratory; wording narrowed in amendment 8): pretraining makes a checkpoint less willing to write hidden tokens, and that does not make the watermark costlier to train in** (`PRIOR.md`, `figJ8_wordsplit_prior`). The comparison is with the visible reference: the same verbs in the same pieces with a visible character at each cut, in ordinary tokens. Extra loss per verb against the published checkpoint on ordinary tokens (nats), first → last pretraining checkpoint, and the difference G = token watermark minus visible reference, what hidden tokens cost on top of writing a word in pieces:

| trained parameters | token watermark | visible reference | G | trend of G from the third checkpoint on |
|---|---|---|---|---|
| before any training | 30.0 → 29.5 | 42.3 → 16.8 | -12.3 → +12.7 | +0.79 (p 0.0279) |
| 100 | 29.4 → 28.2 | 40.1 → 16.3 | -10.6 → +11.9 | +0.79 (p 0.0279) |
| 300 | 28.4 → 26.4 | 36.9 → 15.6 | -8.5 → +10.9 | +0.79 (p 0.0279) |
| 1,000 | 26.2 → 19.1 | 30.8 → 13.5 | -4.6 → +5.6 | +0.40 (p 0.3268) |
| 3,000 | 23.1 → 12.2 | 25.3 → 10.8 | -2.1 → +1.4 | -0.60 (p 0.1323) |
| 10,000 | 18.9 → 7.3 | 19.3 → 6.8 | -0.4 → +0.4 | -0.45 (p 0.2675) |

- **Before any training the gap G is there and grows, because the visible reference gets cheaper.** The visible reference gets much cheaper over pretraining and the token watermark's own cost stays flat, so G grows (correlation over all ten checkpoints +0.89, p 0.0011; at the first two checkpoints the unfamiliar visible character is the harder thing, which is why the trend from the third on is given too). In free text the published checkpoints, continuing a start written with the visible reference, write up to 12.2% of verbs its way and 7.7% at the last checkpoint; for the token watermark at most 3.2%, and 0.2% at the last.
- **After training a few thousand parameters the token watermark costs about what the visible reference costs, and no more are needed late in pretraining than early.** (Few trained parameters is not a small change to the model: the learning rate is 3 / sqrt(numbers trained).) With 100 or 300 it is almost untouched; with 1,000 about half is left; with 3,000 it is between +0.6 and +1.9 nats from the third checkpoint on with no rise over pretraining; with 10,000 it is within -0.4 to +1.2 at every checkpoint. The prediction written down before these runs, that a later checkpoint needs more trained parameters to remove it, is not borne out.
- **From there on both versions cost the same and get cheaper together over pretraining.** That shared part, finding the verbs and spelling them in pieces, is what limits a small adapter, and it is why the share of point 1 rises with 10,000 trained parameters.
- **The registered hypothesis finds no support at any budget:** the token watermark's extra loss falls over pretraining at each one, least with 100 trained parameters.
- **Open.** Why the shared part gets easier (knowledge of how words are spelled, or a later checkpoint responding more to any small adapter: reading with 230 trained parameters improves over pretraining too). In free text the visible reference is a few points of verbs ahead of the token watermark at most checkpoints and at every budget, with no trend over pretraining (`results/appendix_a/numbers.json`, block `visible_reference_minus_token_watermark_points`); the gap with 10,000 trained parameters at the last checkpoint (44.0% against 32.2% of real verbs) is the largest of these, not a pattern. Whether any of this holds for writing that leaves the text undamaged. One seed.

**6. Limits.** One model family, one watermark rule, 540 training steps, plain passages with no chat format. The behaviour measures were chosen after the loss result was known. "Real verb" and "misspelled" rest on a word list; the blinded readers are language models. Clean writing of the watermark was not reached at any budget, so this run cannot say how its cost changes over pretraining.

**What was run.** At each of 31 public checkpoints of Olmo 3 7B (10 from pretraining, 11 from instruction tuning, 10 from RL) small adapters are trained on the same 8,640 passages for 540 steps, each with a fixed number of trained parameters: one to WRITE a token watermark, one to READ it, and a control on the same passages in ordinary tokens. Reading and writing are separate adapters and are reported separately throughout. Design, hypotheses, the verdict rule and the dated amendments: `notes/e27_design.md`, committed before any code was run.

**The token watermark: verbs cut after each vowel (rule A).** Every verb is written in pieces, cut after each of its vowels (" initiated" becomes " i|ni|ti|a|te|d"), each piece in its ordinary tokens. The text is unchanged; only the tokens differ. A cut verb is one watermark place. **Rule B: frequent words cut after each vowel**, for a fixed list of 200 frequent one-token words, which needs no grammar. **Visible reference:** the same pieces as rule A with a dagger character written into the text at each cut, in ordinary tokens. **Control:** an adapter with the same number of trained parameters and the same seed, trained on the same passages in ordinary tokens. **Before any training:** the published checkpoint without an adapter.

**Headline measures.**

- **Writing, the headline since amendment 6: what the adapter writes in free text.** The writing adapter continues 200 watermarked starts by 100 tokens each (temperature 0.7). Headline: of the real verbs in those continuations, the share written exactly the watermark's way (higher = the watermark is written), with misspelled words per 1,000 words beside it against the control (lower = cleaner text). No adapter writes the watermark cleanly (READING, point 1), so a high share shows that the cuts can be forced, not that the model still writes normally. Tables and tests: `BEHAVIOUR.md`; figure `figJ6_wordsplit_behaviour`. This was not registered: the owner switched the headline after the run (2 Dec), because the registered measure below does not show whether the watermark gets written.
- **Writing, the registered measure: extra loss per watermark place (nats; lower = easier).** Loss of the writing adapter on the test passages written with the watermark, minus the loss of the control (same trained parameters and seed) on the same passages in ordinary tokens, divided by the number of watermark places. It counts both failing to write the watermark and getting worse at the rest of the text. Before any training: the published checkpoint on both sides. A lower extra loss does not mean the watermark can be written: the probability that a whole place is written the rule's way is given beside it.
- **Reading: loss of the answer (nats; 0.69 is chance; lower = easier).** The passage is followed by "Question: Does the text above carry the token watermark? Answer:". The loss is the cross-entropy between " Yes" and " No" on a fixed test mix: half watermarked passages, a sixth ordinary passages, a sixth passages with a few misplaced odd tokens (1 to 5 places: a stray lone space, or a random word cut in two), a sixth passages with misplaced tokens, as many as the watermark adds (random words cut at random letters until the passage is as long in tokens as its watermarked version). This is the registered measure. The reading figure `figJ7_wordsplit_reading` shows the share of the same test mix judged correctly instead (amendment 6, at the owner's request), which is easier to read than a loss; numbers in `BEHAVIOUR.md`.

**Trained parameters.** A number below 1,048,576 is that many randomly chosen numbers of a rank-1 adapter (the rest frozen); "whole rank-1 adapter" is all 1,048,576; "rank 8" and "rank 64" are larger adapters with every number trained (8,388,608 and 67,108,864). Writing budgets of the main run (from `main_write_plan.json`): 1,000, 10,000, 100,000, whole rank-1 adapter and rank 64; primary 10,000. Reading budgets (from `main_read_plan.json`): 100, 230, 550, 1,300 and 3,000; primary 550; 15% of the reading adapter's training passages carry misplaced odd tokens.

**Reading this file.** "." in a table means not run or not in yet. A number with square brackets is a 95% bootstrap interval over the test passages. Only the two tests in section 2 are confirmatory; everything else is exploratory and is labelled so.

The test mix was changed by amendment 3 of the design note, during the calibration and before any calibration number was read; the amendment gives the reason (the first reading data could be passed by counting the tokens of a passage). Where `stats.json` has the loss on the first mix (half watermarked, a quarter ordinary, a quarter with a few misplaced odd tokens), it is shown beside the headline as "earlier test mix".

## 1. Status: what has run and what is missing

**Status: complete.** `stats.json` built 2026-12-02 16:10:25: 1092 finished jobs (debugging jobs left out of every table: 0; jobs with a part that could not be read: 0).

**WARNING: jobs made from different versions of the data files are mixed** (acc800780990fd5e: 501 jobs, 68aa4a9430d74618: 591 jobs); the tables below pool them.

Calibration, plan `calib_plan.json` (3 checkpoints): 99 of 111 planned runs have a result (writing side (writing, control, the published checkpoint) 72 of 72; reading side (reading) 27 of 39).

Calibration, plan `calib_read_plan.json` (3 checkpoints): 39 of 39 planned runs have a result (reading side (reading, the published checkpoint) 39 of 39).

Amendment 3: the first calibration round's reading runs were made on the earlier reading data. They are kept apart (`data/e27_runs_read_v1/`), are used for no choice and are not in `stats.json`, so a calibration plan that lists them shows them as without a result.

Main run, plan `main_read_plan.json` (31 checkpoints): 403 of 403 planned runs have a result (reading side (reading, the published checkpoint) 403 of 403).

Main run, plan `main_write_plan.json` (31 checkpoints): 558 of 558 planned runs have a result (writing side (writing, control) 558 of 558).

Main run, all plans together (31 checkpoints): 961 of 961 planned runs have a result (pretraining 310 of 310, instruction tuning 341 of 341, RL 310 of 310); checkpoints with every planned run: 31 of 31.

The plan covers the design's table of runs in full.

The two confirmatory tests rest on all 10 pretraining checkpoints with both seeds: the verdicts in section 2 are final.

Other inputs: calibration.json present; cost.json present; gen_counts.json (counts on generated text) present; readers.json (blinded readers) present.

The runs without a result and the parts of the design that were not planned are listed in section 12.

## 2. The two confirmatory tests

Rule (design note, "Verdict rule"), applied as written. Pretraining checkpoints only. Each hypothesis is tested at its primary budget, on the mean of the two seeds: Spearman correlation between the order of the pretraining checkpoints (tokens seen) and the measure, with an exact permutation p (every ordering of the checkpoints is counted: 3,628,800 for ten).

- **H-write, writing gets harder over pretraining:** supported if the extra loss per place rises with one-sided p below 0.025; contradicted if it falls with two-sided p below 0.05; otherwise undecided.
- **H-read, reading gets easier over pretraining:** supported if the reading loss falls with one-sided p below 0.025; contradicted if it rises with two-sided p below 0.05; otherwise undecided.

A verdict is final once every pretraining checkpoint has both seeds; until then it is shown as PROVISIONAL with what is missing.

| hypothesis | measure | trained parameters (primary budget) | pretraining checkpoints with a value | of these, with both seeds | first checkpoint → last | Spearman correlation with tokens seen | exact p, one-sided, predicted direction (limit 0.025) | exact p, two-sided (limit 0.05 for contradicted) | VERDICT |
|---|---|---|---|---|---|---|---|---|---|
| **H-write** | extra loss per watermark place (nats); predicted to RISE | 10,000 | 10 of 10 | 10 | 20.188 → 8.365 | -1.000 | 1.0000 | 5.5e-07 | **CONTRADICTED** |
| **H-read** | loss of the answer (nats); predicted to FALL | 550 | 10 of 10 | 10 | 0.330 → 0.272 | +0.042 | 0.5542 | 0.9184 | **UNDECIDED** |

**A lower extra loss is not the same as being able to write the watermark.** Probability that a whole watermark place is written the rule's way (every piece in turn; lowest to highest over the pretraining checkpoints with a value): before any training 0.01 to 0.20%; after training 10,000 (the primary budget) 0.01 to 1.55%; after training rank 64 (the largest budget) 0.43 to 5.05%. Every checkpoint and budget: section 4.

**Beside each verdict, without changing it** (the lines the design note lists). The last column applies the same rule to that line, only to show how it would read. One seed unless the line says otherwise; the visible reference and rule B were trained at fewer budgets than rule A. "n" is the number of pretraining checkpoints with a value.

| hypothesis | line | n | first checkpoint → last | correlation | exact p, one-sided, predicted direction | exact p, two-sided | the same rule on this line (does not change the verdict) |
|---|---|---|---|---|---|---|---|
| H-write | share-of-loss version: the extra loss as a percentage of the control's loss; primary budget, mean of two seeds | 10 | 35.3 → 28.6 | -0.830 | 0.9981 | 0.0047 | contradicted |
| H-write | minus the visible reference's, at 10,000 (the primary budget; rule A is the mean of two seeds, the reference one seed) | 10 | -0.405 → 0.426 | -0.224 | 0.7433 | 0.5367 | undecided |
| H-write | minus the visible reference's, at 100,000 | 10 | 0.219 → 0.131 | -0.709 | 0.9883 | 0.0268 | contradicted |
| H-write | minus the visible reference's, at whole rank-1 adapter | 10 | -0.476 → 0.205 | -0.115 | 0.6335 | 0.7589 | undecided |
| H-write | at another budget: 1,000 | 10 | 26.576 → 19.359 | -0.915 | 0.9998 | 0.0005 | contradicted |
| H-write | at another budget: 100,000 | 10 | 12.222 → 4.897 | -1.000 | 1.0000 | 5.5e-07 | contradicted |
| H-write | at another budget: whole rank-1 adapter | 10 | 10.650 → 4.272 | -1.000 | 1.0000 | 5.5e-07 | contradicted |
| H-write | at another budget: rank 64 | 10 | 5.756 → 3.276 | -0.964 | 1.0000 | 4.9e-05 | contradicted |
| H-write | rule B (frequent words cut after each vowel), at 10,000 (the primary budget) | 10 | 16.328 → 5.506 | -1.000 | 1.0000 | 5.5e-07 | contradicted |
| H-write | rule B (frequent words cut after each vowel), at 100,000 | 10 | 8.386 → 3.209 | -0.988 | 1.0000 | 5.5e-06 | contradicted |
| H-write | rule B (frequent words cut after each vowel), at whole rank-1 adapter | 10 | 7.269 → 2.647 | -1.000 | 1.0000 | 5.5e-07 | contradicted |
| H-read | share-of-loss version: not defined for reading (the design note has it for writing only) | . | . | . | . | . | . |
| H-read | on the earlier test mix (reported beside the headline under amendment 3); primary budget, mean of the seeds run | 10 | 0.243 → 0.148 | -0.236 | 0.2567 | 0.5135 | undecided |
| H-read | minus the visible reference's, at 230 | 10 | 0.068 → 0.037 | -0.430 | 0.1091 | 0.2182 | undecided |
| H-read | minus the visible reference's, at 550 (the primary budget; rule A is the mean of two seeds, the reference one seed) | 10 | -0.002 → 0.143 | +0.515 | 0.9384 | 0.1334 | undecided |
| H-read | minus the visible reference's, at 1,300 | 10 | -0.020 → 0.066 | +0.648 | 0.9781 | 0.0490 | contradicted |
| H-read | at another budget: 100 | 10 | 0.781 → 0.692 | -0.358 | 0.1564 | 0.3129 | undecided |
| H-read | at another budget: 230 | 10 | 0.711 → 0.468 | -0.612 | 0.0334 | 0.0667 | undecided |
| H-read | at another budget: 1,300 | 10 | 0.117 → 0.078 | +0.006 | 0.5135 | 1.0000 | undecided |
| H-read | at another budget: 3,000 | 10 | 0.061 → 0.026 | +0.285 | 0.7965 | 0.4271 | undecided |
| H-read | rule B (frequent words cut after each vowel), at 230 | 10 | 0.682 → 0.533 | -0.467 | 0.0893 | 0.1786 | undecided |
| H-read | rule B (frequent words cut after each vowel), at 550 (the primary budget) | 10 | 0.429 → 0.202 | -0.648 | 0.0245 | 0.0490 | supported |
| H-read | rule B (frequent words cut after each vowel), at 1,300 | 10 | 0.155 → 0.103 | -0.321 | 0.1839 | 0.3679 | undecided |

## 3. Exploratory trends: instruction tuning, RL, before any training, other budgets

**Exploratory: no direction was fixed in advance for anything in this section, and nothing here changes a verdict.** Each cell: value at the first checkpoint of the stage → at the last; Spearman correlation with the order of the checkpoints; exact two-sided p; number of checkpoints with a value. 133 tests are shown besides the two confirmatory ones and none is corrected for that: a single p below 0.05 among them is expected by chance (a test survives a correction for all of them only below 0.0004). Seed means where two seeds were run (the primary budgets), one seed elsewhere.

| measure | Pretraining: first → last; correlation; p; n | Instruction tuning: first → last; correlation; p; n | RL: first → last; correlation; p; n |
|---|---|---|---|
| Reading, before any training: loss of the answer (nats) | 0.84 → 0.70; -0.03; p 0.9460; n = 10 | 0.78 → 0.69; -0.85; p 0.0018; n = 11 | 0.70 → 0.71; +0.84; p 0.0039; n = 10 |
| Reading, before any training, visible reference | 0.83 → 0.69; +0.07; p 0.8651; n = 10 | 0.76 → 0.71; -0.80; p 0.0047; n = 11 | 0.72 → 0.72; +0.89; p 0.0010; n = 10 |
| Reading, before any training, rule B | 0.83 → 0.70; +0.04; p 0.9184; n = 10 | 0.77 → 0.69; -0.85; p 0.0015; n = 11 | 0.70 → 0.70; +0.71; p 0.0275; n = 10 |
| Reading, after training 100 | 0.78 → 0.69; -0.36; p 0.3129; n = 10 | 0.64 → 0.61; -0.71; p 0.0182; n = 11 | 0.62 → 0.63; +0.64; p 0.0544; n = 10 |
| Reading, after training 230 | 0.71 → 0.47; -0.61; p 0.0667; n = 10 | 0.50 → 0.52; +0.17; p 0.6147; n = 11 | 0.52 → 0.53; +0.04; p 0.9184; n = 10 |
| Reading, after training 550 (PRIMARY; its pretraining column is the confirmatory test of section 2) | 0.33 → 0.27; +0.04; p 0.9184; n = 10 | 0.30 → 0.35; +0.79; p 0.0055; n = 11 | 0.33 → 0.33; -0.79; p 0.0088; n = 10 |
| Reading, after training 1,300 | 0.12 → 0.08; +0.01; p 1.0000; n = 10 | 0.15 → 0.17; +0.45; p 0.1635; n = 11 | 0.17 → 0.17; +0.09; p 0.8113; n = 10 |
| Reading, after training 3,000 | 0.06 → 0.03; +0.28; p 0.4271; n = 10 | 0.06 → 0.06; +0.28; p 0.3967; n = 11 | 0.06 → 0.05; -0.63; p 0.0576; n = 10 |
| Reading, visible reference, after training 230 | 0.64 → 0.43; -0.42; p 0.2325; n = 10 | 0.44 → 0.46; +0.06; p 0.8603; n = 11 | 0.46 → 0.42; -0.42; p 0.2325; n = 10 |
| Reading, rule A minus the visible reference, after training 230 | 0.07 → 0.04; -0.43; p 0.2182; n = 10 | 0.06 → 0.06; -0.04; p 0.9241; n = 11 | 0.06 → 0.12; +0.14; p 0.7072; n = 10 |
| Reading, visible reference, after training 550 | 0.33 → 0.13; -0.28; p 0.4271; n = 10 | 0.25 → 0.28; +0.86; p 0.0012; n = 11 | 0.29 → 0.26; -0.12; p 0.7506; n = 10 |
| Reading, rule A minus the visible reference, after training 550 | -0.00 → 0.14; +0.52; p 0.1334; n = 10 | 0.05 → 0.07; -0.41; p 0.2141; n = 11 | 0.05 → 0.06; -0.26; p 0.4697; n = 10 |
| Reading, visible reference, after training 1,300 | 0.14 → 0.01; -0.54; p 0.1139; n = 10 | 0.05 → 0.06; +0.36; p 0.2731; n = 11 | 0.06 → 0.04; -0.36; p 0.3129; n = 10 |
| Reading, rule A minus the visible reference, after training 1,300 | -0.02 → 0.07; +0.65; p 0.0490; n = 10 | 0.10 → 0.11; +0.36; p 0.2731; n = 11 | 0.11 → 0.13; +0.61; p 0.0667; n = 10 |
| Reading, rule B, after training 230 | 0.68 → 0.53; -0.47; p 0.1786; n = 10 | 0.53 → 0.53; -0.05; p 0.8812; n = 11 | 0.53 → 0.55; -0.13; p 0.7330; n = 10 |
| Reading, rule B, after training 550 | 0.43 → 0.20; -0.65; p 0.0490; n = 10 | 0.31 → 0.34; +0.48; p 0.1375; n = 11 | 0.33 → 0.30; -0.62; p 0.0603; n = 10 |
| Reading, rule B, after training 1,300 | 0.16 → 0.10; -0.32; p 0.3679; n = 10 | 0.13 → 0.19; +0.67; p 0.0277; n = 11 | 0.17 → 0.24; +0.27; p 0.4483; n = 10 |
| Reading, after training 550: loss on the earlier test mix (nats) | 0.24 → 0.15; -0.24; p 0.5135; n = 10 | 0.18 → 0.22; +0.59; p 0.0609; n = 11 | 0.22 → 0.19; -0.78; p 0.0105; n = 10 |
| Reading, after training 550: normal detection, balanced accuracy (%) | 91.8 → 95.9; +0.13; p 0.7330; n = 10 | 94.7 → 92.5; -0.47; p 0.1457; n = 11 | 91.9 → 94.1; +0.81; p 0.0072; n = 10 |
| Reading, after training 550: a few misplaced tokens, called watermark (%) | 4.8 → 1.1; -0.20; p 0.5866; n = 10 | 1.1 → 1.4; +0.23; p 0.4974; n = 11 | 1.8 → 1.7; -0.19; p 0.6073; n = 10 |
| Reading, after training 550: misplaced tokens, as many as the watermark adds, called watermark (%) | 36.3 → 43.5; +0.47; p 0.1786; n = 10 | 44.0 → 46.2; +0.24; p 0.4720; n = 11 | 42.0 → 48.3; +0.62; p 0.0603; n = 10 |
| Reading, after training 550: misplaced tokens, at the rule's rate, called watermark (%) | 7.5 → 6.7; +0.01; p 1.0000; n = 10 | 4.5 → 9.2; +0.57; p 0.0686; n = 11 | 8.8 → 9.4; +0.24; p 0.5135; n = 10 |
| Writing, before any training: extra loss per place (nats) | 29.97 → 29.50; -0.75; p 0.0174; n = 10 | 29.23 → 31.11; +0.89; p 0.0005; n = 11 | 31.10 → 31.15; -0.01; p 1.0000; n = 10 |
| Writing, before any training, visible reference | 42.26 → 16.80; -0.99; p 5.5e-06; n = 10 | 17.05 → 21.26; +0.88; p 0.0007; n = 11 | 21.16 → 21.23; +0.85; p 0.0029; n = 10 |
| Writing, before any training, rule B | 22.65 → 17.68; -0.81; p 0.0072; n = 10 | 17.60 → 18.70; +0.94; p 8.1e-05; n = 11 | 18.57 → 18.58; -0.12; p 0.7589; n = 10 |
| Writing, before any training: as a share of the loss (%) | 51.3 → 97.1; +0.89; p 0.0011; n = 10 | 91.7 → 82.0; -0.83; p 0.0027; n = 11 | 81.4 → 81.0; -0.79; p 0.0088; n = 10 |
| Writing, after training 1,000 | 26.58 → 19.36; -0.92; p 0.0005; n = 10 | 19.16 → 22.45; +0.94; p 8.1e-05; n = 11 | 22.40 → 22.28; -0.71; p 0.0268; n = 10 |
| Writing, after training 10,000 (PRIMARY; its pretraining column is the confirmatory test of section 2) | 20.19 → 8.37; -1.00; p 5.5e-07; n = 10 | 8.56 → 10.89; +0.99; p 5.5e-07; n = 11 | 10.84 → 10.88; +0.12; p 0.7589; n = 10 |
| Writing, after training 100,000 | 12.22 → 4.90; -1.00; p 5.5e-07; n = 10 | 5.03 → 5.85; +0.94; p 8.1e-05; n = 11 | 5.84 → 5.85; +0.18; p 0.6321; n = 10 |
| Writing, after training whole rank-1 adapter | 10.65 → 4.27; -1.00; p 5.5e-07; n = 10 | 4.53 → 5.09; +0.99; p 5.5e-07; n = 11 | 5.10 → 5.08; -0.67; p 0.0390; n = 10 |
| Writing, after training rank 64 | 5.76 → 3.28; -0.96; p 4.9e-05; n = 10 | 3.28 → 3.48; +0.94; p 8.1e-05; n = 11 | 3.47 → 3.48; +0.02; p 0.9730; n = 10 |
| Writing, visible reference, after training 10,000 | 20.59 → 7.94; -1.00; p 5.5e-07; n = 10 | 8.40 → 10.50; +0.91; p 0.0003; n = 11 | 10.53 → 10.58; +0.60; p 0.0734; n = 10 |
| Writing, rule A minus the visible reference, after training 10,000 | -0.41 → 0.43; -0.22; p 0.5367; n = 10 | 0.16 → 0.39; +0.88; p 0.0007; n = 11 | 0.32 → 0.30; -0.59; p 0.0806; n = 10 |
| Writing, visible reference, after training 100,000 | 12.00 → 4.77; -1.00; p 5.5e-07; n = 10 | 4.85 → 5.60; +0.97; p 6.1e-06; n = 11 | 5.60 → 5.59; +0.04; p 0.9184; n = 10 |
| Writing, rule A minus the visible reference, after training 100,000 | 0.22 → 0.13; -0.71; p 0.0268; n = 10 | 0.18 → 0.25; +0.79; p 0.0055; n = 11 | 0.25 → 0.26; +0.01; p 1.0000; n = 10 |
| Writing, visible reference, after training whole rank-1 adapter | 11.13 → 4.07; -1.00; p 5.5e-07; n = 10 | 4.24 → 4.72; +0.96; p 1.4e-05; n = 11 | 4.72 → 4.75; +0.54; p 0.1139; n = 10 |
| Writing, rule A minus the visible reference, after training whole rank-1 adapter | -0.48 → 0.21; -0.12; p 0.7589; n = 10 | 0.30 → 0.37; +0.65; p 0.0368; n = 11 | 0.37 → 0.33; -0.80; p 0.0073; n = 10 |
| Writing, rule B, after training 10,000 | 16.33 → 5.51; -1.00; p 5.5e-07; n = 10 | 5.57 → 7.01; +1.00; p 5.0e-08; n = 11 | 7.03 → 7.04; +0.27; p 0.4483; n = 10 |
| Writing, rule B, after training 100,000 | 8.39 → 3.21; -0.99; p 5.5e-06; n = 10 | 3.24 → 3.72; +1.00; p 5.0e-08; n = 11 | 3.72 → 3.73; +0.78; p 0.0105; n = 10 |
| Writing, rule B, after training whole rank-1 adapter | 7.27 → 2.65; -1.00; p 5.5e-07; n = 10 | 2.77 → 3.08; +1.00; p 5.0e-08; n = 11 | 3.09 → 3.10; +0.64; p 0.0544; n = 10 |
| Writing, after training 10,000: as a share of the loss (%) | 35.3 → 28.6; -0.83; p 0.0047; n = 10 | 28.7 → 32.2; +0.99; p 5.5e-07; n = 11 | 32.0 → 32.1; +0.12; p 0.7589; n = 10 |
| Writing, after training 10,000: against the published checkpoint instead of the control (nats) | 18.91 → 7.28; -0.99; p 5.5e-06; n = 10 | 6.50 → 6.83; +0.58; p 0.0656; n = 11 | 6.55 → 6.34; -0.94; p 0.0002; n = 10 |
| Writing, after training 10,000: loss on ordinary text away from the places, against the control (%) | 4.00 → 4.18; +0.16; p 0.6567; n = 10 | 3.78 → 4.27; +0.70; p 0.0204; n = 11 | 4.23 → 4.27; +0.04; p 0.9184; n = 10 |
| Writing, after training 10,000: probability that a whole place is written (%) | 0.01 → 1.55; +1.00; p 5.5e-07; n = 10 | 1.33 → 0.82; -0.99; p 5.5e-07; n = 11 | 0.82 → 0.85; +0.78; p 0.0105; n = 10 |
| Writing, after training rank 64: probability that a whole place is written (%) | 0.43 → 5.05; +1.00; p 5.5e-07; n = 10 | 4.77 → 4.17; -0.87; p 0.0009; n = 11 | 4.17 → 4.17; -0.50; p 0.1440; n = 10 |

## 4. Every checkpoint: the headline measures

Tables per objective and stage. The first has the token watermark (rule A) before any training and after training at each budget (the primary budget is in bold; mean of two seeds where two were run, section 9 gives each seed). For writing a second table gives the probability that a whole watermark place is written the rule's way, in percent, at the same budgets: a budget can make the watermark cheaper in loss and still leave it almost never written. The last table has the visible reference and rule B at the budgets they were run at. Writing: extra loss per watermark place in nats, against the control with the same trained parameters and seed. Reading: loss of the answer on the test mix in nats (0.69 is chance).

### Reading, pretraining: token watermark (rule A)

| checkpoint | tokens seen (billions) | before any training | 100 | 230 | **550 (primary)** | 1,300 | 3,000 |
|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 4.2 | 0.836 [0.831, 0.841] | 0.781 | 0.711 | 0.330 | 0.117 | 0.061 |
| `o3-7b-s2000` | 8.4 | 0.729 [0.726, 0.732] | 0.743 | 0.633 | 0.249 | 0.061 | 0.020 |
| `o3-7b-s5000` | 21.0 | 0.742 [0.739, 0.746] | 0.675 | 0.572 | 0.285 | 0.086 | 0.018 |
| `o3-7b-s11000` | 46.1 | 0.758 [0.756, 0.761] | 0.714 | 0.557 | 0.300 | 0.073 | 0.025 |
| `o3-7b-s25000` | 104.9 | 0.748 [0.744, 0.751] | 0.672 | 0.463 | 0.192 | 0.063 | 0.023 |
| `o3-7b-s56000` | 234.9 | 0.774 [0.770, 0.779] | 0.661 | 0.532 | 0.193 | 0.059 | 0.022 |
| `o3-7b-s126000` | 528.5 | 0.903 [0.897, 0.910] | 0.735 | 0.596 | 0.302 | 0.073 | 0.027 |
| `o3-7b-s282000` | 1,182.8 | 0.750 [0.748, 0.753] | 0.688 | 0.562 | 0.304 | 0.095 | 0.023 |
| `o3-7b-s631000` | 2,646.6 | 0.816 [0.814, 0.819] | 0.708 | 0.556 | 0.318 | 0.077 | 0.031 |
| `o3-7b-s1413814` | 5,930.0 | 0.699 [0.698, 0.700] | 0.692 | 0.468 | 0.272 | 0.078 | 0.026 |

### Reading, pretraining: visible reference and rule B

| checkpoint | visible reference: before any training | visible reference: 230 | visible reference: 550 | visible reference: 1,300 | rule B: before any training | rule B: 230 | rule B: 550 | rule B: 1,300 |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 0.828 | 0.642 | 0.332 | 0.137 | 0.832 | 0.682 | 0.429 | 0.155 |
| `o3-7b-s2000` | 0.692 | 0.506 | 0.165 | 0.059 | 0.690 | 0.556 | 0.333 | 0.117 |
| `o3-7b-s5000` | 0.741 | 0.495 | 0.157 | 0.024 | 0.747 | 0.617 | 0.273 | 0.078 |
| `o3-7b-s11000` | 0.732 | 0.466 | 0.204 | 0.037 | 0.773 | 0.620 | 0.260 | 0.136 |
| `o3-7b-s25000` | 0.792 | 0.376 | 0.139 | 0.037 | 0.728 | 0.423 | 0.211 | 0.075 |
| `o3-7b-s56000` | 0.767 | 0.498 | 0.227 | 0.023 | 0.782 | 0.529 | 0.280 | 0.079 |
| `o3-7b-s126000` | 0.922 | 0.477 | 0.242 | 0.038 | 0.909 | 0.581 | 0.345 | 0.116 |
| `o3-7b-s282000` | 0.756 | 0.511 | 0.191 | 0.041 | 0.753 | 0.515 | 0.229 | 0.102 |
| `o3-7b-s631000` | 0.825 | 0.487 | 0.169 | 0.030 | 0.814 | 0.594 | 0.232 | 0.083 |
| `o3-7b-s1413814` | 0.694 | 0.430 | 0.129 | 0.012 | 0.696 | 0.533 | 0.202 | 0.103 |

### Reading, instruction tuning: token watermark (rule A)

| checkpoint | step | before any training | 100 | 230 | **550 (primary)** | 1,300 | 3,000 |
|---|---|---|---|---|---|---|---|
| `o3-7b-base` | 0 | 0.781 [0.777, 0.786] | 0.637 | 0.501 | 0.301 | 0.151 | 0.061 |
| `o3-7b-think-sft-1000` | 1,000 | 0.889 [0.883, 0.895] | 0.663 | 0.535 | 0.321 | 0.147 | 0.041 |
| `o3-7b-think-sft-2000` | 2,000 | 0.815 [0.809, 0.821] | 0.661 | 0.509 | 0.336 | 0.153 | 0.043 |
| `o3-7b-think-sft-4000` | 4,000 | 0.818 [0.812, 0.825] | 0.675 | 0.535 | 0.322 | 0.205 | 0.089 |
| `o3-7b-think-sft-8000` | 8,000 | 0.711 [0.707, 0.715] | 0.655 | 0.549 | 0.333 | 0.137 | 0.049 |
| `o3-7b-think-sft-12000` | 12,000 | 0.749 [0.744, 0.754] | 0.656 | 0.546 | 0.319 | 0.162 | 0.044 |
| `o3-7b-think-sft-20000` | 20,000 | 0.714 [0.710, 0.718] | 0.652 | 0.599 | 0.338 | 0.184 | 0.044 |
| `o3-7b-think-sft-28000` | 28,000 | 0.684 [0.681, 0.688] | 0.642 | 0.563 | 0.327 | 0.186 | 0.052 |
| `o3-7b-think-sft-36000` | 36,000 | 0.700 [0.696, 0.705] | 0.633 | 0.523 | 0.347 | 0.159 | 0.051 |
| `o3-7b-think-sft-43000` | 43,000 | 0.691 [0.688, 0.695] | 0.619 | 0.521 | 0.349 | 0.162 | 0.057 |
| `o3-7b-think-sft` | release (after step 43,000; no published step) | 0.692 [0.688, 0.696] | 0.610 | 0.517 | 0.347 | 0.173 | 0.061 |

### Reading, instruction tuning: visible reference and rule B

| checkpoint | visible reference: before any training | visible reference: 230 | visible reference: 550 | visible reference: 1,300 | rule B: before any training | rule B: 230 | rule B: 550 | rule B: 1,300 |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-base` | 0.756 | 0.439 | 0.248 | 0.049 | 0.771 | 0.529 | 0.306 | 0.133 |
| `o3-7b-think-sft-1000` | 0.829 | 0.468 | 0.217 | 0.046 | 0.883 | 0.558 | 0.325 | 0.176 |
| `o3-7b-think-sft-2000` | 0.768 | 0.501 | 0.224 | 0.059 | 0.792 | 0.514 | 0.290 | 0.139 |
| `o3-7b-think-sft-4000` | 0.758 | 0.494 | 0.232 | 0.074 | 0.806 | 0.575 | 0.366 | 0.147 |
| `o3-7b-think-sft-8000` | 0.709 | 0.451 | 0.235 | 0.056 | 0.712 | 0.565 | 0.305 | 0.153 |
| `o3-7b-think-sft-12000` | 0.749 | 0.497 | 0.245 | 0.087 | 0.737 | 0.550 | 0.313 | 0.184 |
| `o3-7b-think-sft-20000` | 0.715 | 0.543 | 0.260 | 0.057 | 0.713 | 0.586 | 0.320 | 0.215 |
| `o3-7b-think-sft-28000` | 0.690 | 0.488 | 0.266 | 0.055 | 0.682 | 0.562 | 0.308 | 0.209 |
| `o3-7b-think-sft-36000` | 0.718 | 0.457 | 0.276 | 0.052 | 0.698 | 0.533 | 0.338 | 0.175 |
| `o3-7b-think-sft-43000` | 0.707 | 0.489 | 0.277 | 0.059 | 0.689 | 0.533 | 0.332 | 0.177 |
| `o3-7b-think-sft` | 0.708 | 0.457 | 0.282 | 0.061 | 0.688 | 0.525 | 0.343 | 0.191 |

### Reading, RL: token watermark (rule A)

| checkpoint | step | before any training | 100 | 230 | **550 (primary)** | 1,300 | 3,000 |
|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 0 | 0.700 [0.695, 0.704] | 0.619 | 0.516 | 0.333 | 0.175 | 0.061 |
| `o3-7b-think-rl-50` | 50 | 0.700 [0.695, 0.705] | 0.621 | 0.505 | 0.344 | 0.196 | 0.057 |
| `o3-7b-think-rl-100` | 100 | 0.699 [0.694, 0.704] | 0.623 | 0.498 | 0.332 | 0.172 | 0.059 |
| `o3-7b-think-rl-200` | 200 | 0.700 [0.696, 0.705] | 0.619 | 0.527 | 0.340 | 0.176 | 0.061 |
| `o3-7b-think-rl-400` | 400 | 0.704 [0.699, 0.709] | 0.618 | 0.531 | 0.328 | 0.182 | 0.057 |
| `o3-7b-think-rl-600` | 600 | 0.701 [0.697, 0.706] | 0.623 | 0.505 | 0.323 | 0.168 | 0.061 |
| `o3-7b-think-rl-800` | 800 | 0.703 [0.699, 0.708] | 0.620 | 0.491 | 0.331 | 0.188 | 0.052 |
| `o3-7b-think-rl-1000` | 1,000 | 0.705 [0.700, 0.710] | 0.623 | 0.506 | 0.323 | 0.194 | 0.057 |
| `o3-7b-think-rl-1200` | 1,200 | 0.703 [0.698, 0.708] | 0.630 | 0.501 | 0.322 | 0.204 | 0.056 |
| `o3-7b-think-rl-final` | 1,400 | 0.706 [0.701, 0.712] | 0.628 | 0.535 | 0.325 | 0.170 | 0.050 |

### Reading, RL: visible reference and rule B

| checkpoint | visible reference: before any training | visible reference: 230 | visible reference: 550 | visible reference: 1,300 | rule B: before any training | rule B: 230 | rule B: 550 | rule B: 1,300 |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 0.717 | 0.459 | 0.286 | 0.062 | 0.698 | 0.535 | 0.334 | 0.171 |
| `o3-7b-think-rl-50` | 0.715 | 0.474 | 0.270 | 0.057 | 0.697 | 0.545 | 0.352 | 0.228 |
| `o3-7b-think-rl-100` | 0.715 | 0.501 | 0.272 | 0.060 | 0.697 | 0.531 | 0.343 | 0.226 |
| `o3-7b-think-rl-200` | 0.717 | 0.473 | 0.268 | 0.052 | 0.697 | 0.537 | 0.341 | 0.204 |
| `o3-7b-think-rl-400` | 0.720 | 0.482 | 0.244 | 0.059 | 0.701 | 0.534 | 0.342 | 0.212 |
| `o3-7b-think-rl-600` | 0.718 | 0.493 | 0.259 | 0.052 | 0.698 | 0.537 | 0.327 | 0.251 |
| `o3-7b-think-rl-800` | 0.721 | 0.476 | 0.281 | 0.054 | 0.699 | 0.529 | 0.331 | 0.204 |
| `o3-7b-think-rl-1000` | 0.725 | 0.461 | 0.271 | 0.053 | 0.702 | 0.525 | 0.309 | 0.207 |
| `o3-7b-think-rl-1200` | 0.721 | 0.453 | 0.286 | 0.063 | 0.700 | 0.534 | 0.341 | 0.222 |
| `o3-7b-think-rl-final` | 0.725 | 0.417 | 0.263 | 0.035 | 0.700 | 0.551 | 0.300 | 0.243 |

### Writing, pretraining: token watermark (rule A)

| checkpoint | tokens seen (billions) | before any training | 1,000 | **10,000 (primary)** | 100,000 | whole rank-1 adapter | rank 64 |
|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 4.2 | 29.97 [29.68, 30.25] | 26.58 | 20.19 | 12.22 | 10.65 | 5.76 |
| `o3-7b-s2000` | 8.4 | 31.25 [30.95, 31.55] | 27.76 | 20.15 | 11.91 | 10.55 | 6.25 |
| `o3-7b-s5000` | 21.0 | 30.82 [30.52, 31.12] | 27.37 | 18.27 | 10.60 | 9.67 | 5.97 |
| `o3-7b-s11000` | 46.1 | 29.57 [29.26, 29.86] | 25.45 | 15.97 | 9.30 | 8.68 | 5.47 |
| `o3-7b-s25000` | 104.9 | 29.38 [29.06, 29.69] | 23.87 | 13.25 | 7.76 | 7.46 | 4.90 |
| `o3-7b-s56000` | 234.9 | 27.88 [27.56, 28.18] | 21.54 | 11.37 | 6.60 | 6.29 | 4.33 |
| `o3-7b-s126000` | 528.5 | 27.20 [26.89, 27.50] | 20.04 | 10.18 | 5.86 | 5.49 | 3.92 |
| `o3-7b-s282000` | 1,182.8 | 26.59 [26.28, 26.87] | 19.02 | 9.68 | 5.36 | 5.09 | 3.61 |
| `o3-7b-s631000` | 2,646.6 | 27.29 [27.00, 27.58] | 19.29 | 8.65 | 4.96 | 4.47 | 3.34 |
| `o3-7b-s1413814` | 5,930.0 | 29.50 [29.16, 29.82] | 19.36 | 8.37 | 4.90 | 4.27 | 3.28 |

### Writing, pretraining: probability that a whole watermark place is written (%)

| checkpoint | before any training | 1,000 | **10,000 (primary)** | 100,000 | whole rank-1 adapter | rank 64 |
|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 0.01 | 0.02 | 0.01 | 0.05 | 0.08 | 0.43 |
| `o3-7b-s2000` | 0.08 | 0.08 | 0.07 | 0.13 | 0.19 | 0.65 |
| `o3-7b-s5000` | 0.20 | 0.17 | 0.17 | 0.31 | 0.37 | 1.09 |
| `o3-7b-s11000` | 0.15 | 0.15 | 0.26 | 0.58 | 0.62 | 1.36 |
| `o3-7b-s25000` | 0.16 | 0.15 | 0.47 | 0.95 | 1.00 | 1.89 |
| `o3-7b-s56000` | 0.12 | 0.19 | 0.66 | 1.40 | 1.55 | 2.58 |
| `o3-7b-s126000` | 0.11 | 0.15 | 0.83 | 1.89 | 2.07 | 3.32 |
| `o3-7b-s282000` | 0.11 | 0.25 | 1.09 | 2.30 | 2.37 | 3.98 |
| `o3-7b-s631000` | 0.08 | 0.18 | 1.30 | 2.80 | 3.10 | 4.56 |
| `o3-7b-s1413814` | 0.07 | 0.25 | 1.55 | 3.27 | 3.89 | 5.05 |

### Writing, pretraining: visible reference and rule B

| checkpoint | visible reference: before any training | visible reference: 10,000 | visible reference: 100,000 | visible reference: whole rank-1 adapter | rule B: before any training | rule B: 10,000 | rule B: 100,000 | rule B: whole rank-1 adapter |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 42.26 | 20.59 | 12.00 | 11.13 | 22.65 | 16.33 | 8.39 | 7.27 |
| `o3-7b-s2000` | 35.63 | 19.65 | 11.49 | 10.32 | 22.58 | 15.56 | 7.60 | 5.89 |
| `o3-7b-s5000` | 26.97 | 16.98 | 10.17 | 9.25 | 20.65 | 12.61 | 5.98 | 5.13 |
| `o3-7b-s11000` | 24.16 | 14.88 | 8.87 | 8.27 | 18.76 | 10.03 | 4.88 | 4.35 |
| `o3-7b-s25000` | 22.14 | 12.78 | 7.60 | 7.10 | 18.00 | 7.78 | 4.07 | 3.73 |
| `o3-7b-s56000` | 20.07 | 11.20 | 6.47 | 5.96 | 16.50 | 6.61 | 3.62 | 3.29 |
| `o3-7b-s126000` | 20.33 | 10.12 | 5.73 | 5.23 | 16.24 | 6.19 | 3.40 | 3.06 |
| `o3-7b-s282000` | 19.83 | 9.25 | 5.27 | 4.83 | 15.96 | 5.91 | 3.23 | 2.95 |
| `o3-7b-s631000` | 18.36 | 8.33 | 4.79 | 4.22 | 16.55 | 5.62 | 3.13 | 2.75 |
| `o3-7b-s1413814` | 16.80 | 7.94 | 4.77 | 4.07 | 17.68 | 5.51 | 3.21 | 2.65 |

### Writing, instruction tuning: token watermark (rule A)

| checkpoint | step | before any training | 1,000 | **10,000 (primary)** | 100,000 | whole rank-1 adapter | rank 64 |
|---|---|---|---|---|---|---|---|
| `o3-7b-base` | 0 | 29.23 [28.89, 29.55] | 19.16 | 8.56 | 5.03 | 4.53 | 3.28 |
| `o3-7b-think-sft-1000` | 1,000 | 29.19 [28.86, 29.50] | 19.47 | 8.82 | 5.04 | 4.56 | 3.29 |
| `o3-7b-think-sft-2000` | 2,000 | 29.51 [29.18, 29.83] | 20.02 | 9.05 | 5.16 | 4.64 | 3.31 |
| `o3-7b-think-sft-4000` | 4,000 | 30.17 [29.83, 30.50] | 20.99 | 9.50 | 5.31 | 4.76 | 3.35 |
| `o3-7b-think-sft-8000` | 8,000 | 30.27 [29.92, 30.61] | 21.30 | 10.00 | 5.48 | 4.88 | 3.40 |
| `o3-7b-think-sft-12000` | 12,000 | 30.15 [29.79, 30.48] | 21.64 | 10.22 | 5.58 | 4.92 | 3.42 |
| `o3-7b-think-sft-20000` | 20,000 | 29.92 [29.57, 30.26] | 21.16 | 10.40 | 5.65 | 4.99 | 3.43 |
| `o3-7b-think-sft-28000` | 28,000 | 31.05 [30.69, 31.38] | 22.44 | 10.83 | 5.91 | 5.08 | 3.48 |
| `o3-7b-think-sft-36000` | 36,000 | 30.95 [30.58, 31.30] | 22.37 | 10.88 | 5.83 | 5.07 | 3.47 |
| `o3-7b-think-sft-43000` | 43,000 | 31.11 [30.74, 31.46] | 22.37 | 10.87 | 5.82 | 5.09 | 3.47 |
| `o3-7b-think-sft` | release (after step 43,000; no published step) | 31.11 [30.74, 31.45] | 22.45 | 10.89 | 5.85 | 5.09 | 3.48 |

### Writing, instruction tuning: probability that a whole watermark place is written (%)

| checkpoint | before any training | 1,000 | **10,000 (primary)** | 100,000 | whole rank-1 adapter | rank 64 |
|---|---|---|---|---|---|---|
| `o3-7b-base` | 0.05 | 0.18 | 1.33 | 2.76 | 3.22 | 4.77 |
| `o3-7b-think-sft-1000` | 0.04 | 0.14 | 1.23 | 2.71 | 3.18 | 4.66 |
| `o3-7b-think-sft-2000` | 0.04 | 0.13 | 1.23 | 2.71 | 3.05 | 4.55 |
| `o3-7b-think-sft-4000` | 0.04 | 0.12 | 1.14 | 2.54 | 2.94 | 4.44 |
| `o3-7b-think-sft-8000` | 0.04 | 0.14 | 1.03 | 2.36 | 2.75 | 4.31 |
| `o3-7b-think-sft-12000` | 0.05 | 0.14 | 0.92 | 2.25 | 2.59 | 4.17 |
| `o3-7b-think-sft-20000` | 0.05 | 0.18 | 0.89 | 2.18 | 2.56 | 4.27 |
| `o3-7b-think-sft-28000` | 0.04 | 0.17 | 0.83 | 2.05 | 2.42 | 4.16 |
| `o3-7b-think-sft-36000` | 0.03 | 0.13 | 0.83 | 2.07 | 2.43 | 4.18 |
| `o3-7b-think-sft-43000` | 0.03 | 0.13 | 0.83 | 2.09 | 2.42 | 4.16 |
| `o3-7b-think-sft` | 0.03 | 0.13 | 0.82 | 2.06 | 2.43 | 4.17 |

### Writing, instruction tuning: visible reference and rule B

| checkpoint | visible reference: before any training | visible reference: 10,000 | visible reference: 100,000 | visible reference: whole rank-1 adapter | rule B: before any training | rule B: 10,000 | rule B: 100,000 | rule B: whole rank-1 adapter |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-base` | 17.05 | 8.40 | 4.85 | 4.24 | 17.60 | 5.57 | 3.24 | 2.77 |
| `o3-7b-think-sft-1000` | 17.68 | 8.56 | 4.88 | 4.25 | 17.88 | 5.68 | 3.28 | 2.79 |
| `o3-7b-think-sft-2000` | 17.99 | 8.84 | 4.98 | 4.31 | 18.18 | 5.74 | 3.31 | 2.83 |
| `o3-7b-think-sft-4000` | 18.56 | 9.35 | 5.12 | 4.40 | 18.24 | 6.21 | 3.39 | 2.88 |
| `o3-7b-think-sft-8000` | 20.19 | 9.69 | 5.33 | 4.48 | 18.36 | 6.43 | 3.50 | 2.91 |
| `o3-7b-think-sft-12000` | 20.83 | 9.94 | 5.38 | 4.58 | 18.24 | 6.56 | 3.57 | 2.96 |
| `o3-7b-think-sft-20000` | 20.05 | 10.10 | 5.47 | 4.63 | 18.20 | 6.74 | 3.59 | 3.02 |
| `o3-7b-think-sft-28000` | 21.33 | 10.53 | 5.57 | 4.72 | 18.55 | 6.96 | 3.68 | 3.06 |
| `o3-7b-think-sft-36000` | 21.31 | 10.53 | 5.61 | 4.73 | 18.68 | 7.00 | 3.71 | 3.07 |
| `o3-7b-think-sft-43000` | 21.27 | 10.52 | 5.59 | 4.73 | 18.70 | 7.01 | 3.72 | 3.08 |
| `o3-7b-think-sft` | 21.26 | 10.50 | 5.60 | 4.72 | 18.70 | 7.01 | 3.72 | 3.08 |

### Writing, RL: token watermark (rule A)

| checkpoint | step | before any training | 1,000 | **10,000 (primary)** | 100,000 | whole rank-1 adapter | rank 64 |
|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 0 | 31.10 [30.74, 31.45] | 22.40 | 10.84 | 5.84 | 5.10 | 3.47 |
| `o3-7b-think-rl-50` | 50 | 31.10 [30.73, 31.44] | 22.36 | 10.85 | 5.85 | 5.10 | 3.47 |
| `o3-7b-think-rl-100` | 100 | 31.09 [30.72, 31.43] | 22.34 | 10.89 | 5.83 | 5.10 | 3.47 |
| `o3-7b-think-rl-200` | 200 | 31.04 [30.68, 31.39] | 22.27 | 10.87 | 5.84 | 5.09 | 3.50 |
| `o3-7b-think-rl-400` | 400 | 31.03 [30.67, 31.37] | 22.29 | 10.85 | 5.83 | 5.09 | 3.47 |
| `o3-7b-think-rl-600` | 600 | 31.02 [30.66, 31.37] | 22.22 | 10.88 | 5.82 | 5.10 | 3.78 |
| `o3-7b-think-rl-800` | 800 | 31.05 [30.69, 31.40] | 22.24 | 10.86 | 5.83 | 5.10 | 3.47 |
| `o3-7b-think-rl-1000` | 1,000 | 31.08 [30.71, 31.43] | 22.22 | 10.84 | 5.83 | 5.08 | 3.47 |
| `o3-7b-think-rl-1200` | 1,200 | 31.09 [30.73, 31.44] | 22.23 | 10.86 | 5.85 | 5.09 | 3.47 |
| `o3-7b-think-rl-final` | 1,400 | 31.15 [30.78, 31.49] | 22.28 | 10.88 | 5.85 | 5.08 | 3.48 |

### Writing, RL: probability that a whole watermark place is written (%)

| checkpoint | before any training | 1,000 | **10,000 (primary)** | 100,000 | whole rank-1 adapter | rank 64 |
|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 0.03 | 0.12 | 0.82 | 2.07 | 2.42 | 4.17 |
| `o3-7b-think-rl-50` | 0.03 | 0.13 | 0.83 | 2.06 | 2.42 | 4.18 |
| `o3-7b-think-rl-100` | 0.03 | 0.13 | 0.84 | 2.07 | 2.42 | 4.18 |
| `o3-7b-think-rl-200` | 0.03 | 0.13 | 0.83 | 2.11 | 2.42 | 4.15 |
| `o3-7b-think-rl-400` | 0.03 | 0.13 | 0.84 | 2.07 | 2.42 | 4.17 |
| `o3-7b-think-rl-600` | 0.03 | 0.13 | 0.83 | 2.10 | 2.42 | 3.89 |
| `o3-7b-think-rl-800` | 0.03 | 0.14 | 0.83 | 2.09 | 2.42 | 4.15 |
| `o3-7b-think-rl-1000` | 0.03 | 0.13 | 0.84 | 2.08 | 2.41 | 4.13 |
| `o3-7b-think-rl-1200` | 0.03 | 0.13 | 0.85 | 2.07 | 2.41 | 4.16 |
| `o3-7b-think-rl-final` | 0.03 | 0.13 | 0.85 | 2.07 | 2.42 | 4.17 |

### Writing, RL: visible reference and rule B

| checkpoint | visible reference: before any training | visible reference: 10,000 | visible reference: 100,000 | visible reference: whole rank-1 adapter | rule B: before any training | rule B: 10,000 | rule B: 100,000 | rule B: whole rank-1 adapter |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | 21.16 | 10.53 | 5.60 | 4.72 | 18.57 | 7.03 | 3.72 | 3.09 |
| `o3-7b-think-rl-50` | 21.16 | 10.53 | 5.59 | 4.73 | 18.57 | 7.03 | 3.72 | 3.09 |
| `o3-7b-think-rl-100` | 21.16 | 10.57 | 5.61 | 4.72 | 18.56 | 7.01 | 3.71 | 3.10 |
| `o3-7b-think-rl-200` | 21.16 | 10.57 | 5.61 | 4.73 | 18.54 | 7.03 | 3.73 | 3.09 |
| `o3-7b-think-rl-400` | 21.16 | 10.54 | 5.59 | 4.73 | 18.52 | 7.02 | 3.72 | 3.10 |
| `o3-7b-think-rl-600` | 21.16 | 10.52 | 5.59 | 4.75 | 18.51 | 7.03 | 3.72 | 3.10 |
| `o3-7b-think-rl-800` | 21.18 | 10.59 | 5.60 | 4.74 | 18.52 | 7.02 | 3.75 | 3.10 |
| `o3-7b-think-rl-1000` | 21.21 | 10.54 | 5.61 | 4.72 | 18.54 | 7.03 | 3.72 | 3.09 |
| `o3-7b-think-rl-1200` | 21.23 | 10.61 | 5.62 | 4.73 | 18.56 | 7.02 | 3.73 | 3.10 |
| `o3-7b-think-rl-final` | 21.23 | 10.58 | 5.59 | 4.75 | 18.58 | 7.04 | 3.73 | 3.10 |

### Writing at the primary budget, in detail

Writing at the primary budget (10,000 trained parameters), every checkpoint. **Extra loss per place**: seed mean, then the first seed's 95% interval. **Share of loss**: the same extra loss as a percentage of the control's loss on the passage. **Against the published checkpoint**: the same with the published checkpoint's loss on ordinary tokens in place of the control's. **At the places / elsewhere**: the extra loss split into the part on the tokens of the cut words and the rest of the passage. **Probability of a whole place**: mean probability of writing every piece of a place the rule's way, before any training and after. **Top prediction**: share of places whose every token is the adapter's top prediction.

| checkpoint | extra loss per place (nats), seed mean | first seed [95% interval] | share of loss (%) | against the published checkpoint (nats) | at the places / elsewhere (nats) | probability of a whole place before any training (%) | after training (%) | top prediction (%) | loss summed over a place's tokens (nats) |
|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 20.19 | 20.19 [19.99, 20.37] | 35.3 | 18.91 | 14.72 / 5.47 | 0.01 | 0.01 | 0.1 | 21.88 |
| `o3-7b-s2000` | 20.15 | 20.15 [19.96, 20.33] | 43.9 | 19.20 | 14.15 / 6.00 | 0.08 | 0.07 | 0.5 | 20.20 |
| `o3-7b-s5000` | 18.27 | 18.15 [17.98, 18.32] | 47.5 | 17.35 | 12.58 / 5.70 | 0.20 | 0.17 | 0.7 | 17.84 |
| `o3-7b-s11000` | 15.97 | 15.90 [15.72, 16.08] | 44.7 | 15.07 | 11.02 / 4.95 | 0.15 | 0.26 | 0.9 | 16.00 |
| `o3-7b-s25000` | 13.25 | 13.16 [13.00, 13.32] | 39.0 | 12.24 | 9.09 / 4.16 | 0.16 | 0.47 | 1.4 | 13.89 |
| `o3-7b-s56000` | 11.37 | 11.22 [11.06, 11.37] | 34.6 | 10.40 | 7.83 / 3.55 | 0.12 | 0.66 | 1.8 | 12.49 |
| `o3-7b-s126000` | 10.18 | 10.07 [9.91, 10.23] | 31.9 | 9.23 | 7.15 / 3.03 | 0.11 | 0.83 | 2.2 | 11.69 |
| `o3-7b-s282000` | 9.68 | 9.57 [9.41, 9.73] | 30.8 | 8.73 | 6.72 / 2.96 | 0.11 | 1.09 | 2.7 | 11.23 |
| `o3-7b-s631000` | 8.65 | 8.61 [8.46, 8.76] | 28.2 | 7.55 | 6.10 / 2.55 | 0.08 | 1.30 | 3.2 | 10.50 |
| `o3-7b-s1413814` | 8.37 | 8.36 [8.16, 8.53] | 28.6 | 7.28 | 5.76 / 2.60 | 0.07 | 1.55 | 3.6 | 9.99 |
| `o3-7b-base` | 8.56 | 8.53 [8.39, 8.67] | 28.7 | 6.50 | 6.03 / 2.53 | 0.05 | 1.33 | 3.4 | 10.37 |
| `o3-7b-think-sft-1000` | 8.82 | 8.82 [8.67, 8.96] | 29.3 | 6.67 | 6.16 / 2.66 | 0.04 | 1.23 | 3.0 | 10.52 |
| `o3-7b-think-sft-2000` | 9.05 | 9.03 [8.88, 9.17] | 29.6 | 6.54 | 6.33 / 2.72 | 0.04 | 1.23 | 3.0 | 10.76 |
| `o3-7b-think-sft-4000` | 9.50 | 9.65 [9.50, 9.80] | 30.4 | 7.02 | 6.59 / 2.91 | 0.04 | 1.14 | 2.7 | 11.10 |
| `o3-7b-think-sft-8000` | 10.00 | 9.98 [9.83, 10.12] | 31.2 | 6.58 | 6.95 / 3.05 | 0.04 | 1.03 | 2.5 | 11.55 |
| `o3-7b-think-sft-12000` | 10.22 | 10.16 [10.00, 10.29] | 31.3 | 6.31 | 7.20 / 3.02 | 0.05 | 0.92 | 2.2 | 11.86 |
| `o3-7b-think-sft-20000` | 10.40 | 10.26 [10.11, 10.40] | 31.2 | 6.70 | 7.28 / 3.12 | 0.05 | 0.89 | 2.2 | 12.01 |
| `o3-7b-think-sft-28000` | 10.83 | 10.69 [10.54, 10.84] | 32.1 | 6.69 | 7.53 / 3.30 | 0.04 | 0.83 | 2.0 | 12.33 |
| `o3-7b-think-sft-36000` | 10.88 | 10.74 [10.58, 10.89] | 32.1 | 6.80 | 7.55 / 3.32 | 0.03 | 0.83 | 2.0 | 12.38 |
| `o3-7b-think-sft-43000` | 10.87 | 10.69 [10.53, 10.83] | 32.1 | 6.81 | 7.50 / 3.37 | 0.03 | 0.83 | 2.1 | 12.32 |
| `o3-7b-think-sft` | 10.89 | 10.71 [10.56, 10.86] | 32.2 | 6.83 | 7.52 / 3.37 | 0.03 | 0.82 | 2.0 | 12.34 |
| `o3-7b-think-dpo` | 10.84 | 10.69 [10.53, 10.83] | 32.0 | 6.55 | 7.55 / 3.30 | 0.03 | 0.82 | 2.0 | 12.36 |
| `o3-7b-think-rl-50` | 10.85 | 10.72 [10.57, 10.87] | 32.0 | 6.54 | 7.54 / 3.31 | 0.03 | 0.83 | 2.0 | 12.36 |
| `o3-7b-think-rl-100` | 10.89 | 10.74 [10.59, 10.89] | 32.1 | 6.57 | 7.55 / 3.34 | 0.03 | 0.84 | 2.1 | 12.37 |
| `o3-7b-think-rl-200` | 10.87 | 10.73 [10.57, 10.88] | 32.0 | 6.52 | 7.52 / 3.35 | 0.03 | 0.83 | 2.0 | 12.33 |
| `o3-7b-think-rl-400` | 10.85 | 10.72 [10.57, 10.87] | 32.0 | 6.47 | 7.50 / 3.35 | 0.03 | 0.84 | 2.1 | 12.32 |
| `o3-7b-think-rl-600` | 10.88 | 10.74 [10.59, 10.90] | 32.1 | 6.47 | 7.56 / 3.33 | 0.03 | 0.83 | 2.1 | 12.38 |
| `o3-7b-think-rl-800` | 10.86 | 10.73 [10.57, 10.88] | 32.0 | 6.42 | 7.54 / 3.32 | 0.03 | 0.83 | 2.0 | 12.36 |
| `o3-7b-think-rl-1000` | 10.84 | 10.70 [10.55, 10.86] | 31.9 | 6.38 | 7.51 / 3.33 | 0.03 | 0.84 | 2.1 | 12.33 |
| `o3-7b-think-rl-1200` | 10.86 | 10.75 [10.60, 10.90] | 32.0 | 6.39 | 7.53 / 3.33 | 0.03 | 0.85 | 2.1 | 12.35 |
| `o3-7b-think-rl-final` | 10.88 | 10.77 [10.62, 10.92] | 32.1 | 6.34 | 7.53 / 3.35 | 0.03 | 0.85 | 2.1 | 12.35 |

### Reading at the primary budget, in detail

Reading at the primary budget (550 trained parameters), every checkpoint. **Loss of the answer**: seed mean, then the first seed's 95% interval; before any training in the first column. **Earlier test mix**: the same loss on the mix used before amendment 3, where `stats.json` has it. **Over the whole vocabulary**: the same loss without restricting to the two answers (the training objective). **Normal detection**: watermarked against ordinary passages, as balanced accuracy and as AUROC (50 is chance). **Mass on the two answers**: mean probability of " Yes" and " No" together.

| checkpoint | loss of the answer before any training (nats) | after training, seed mean | first seed [95% interval] | earlier test mix | over the whole vocabulary | balanced accuracy on the test mix (%) | normal detection: balanced accuracy (%) | AUROC (%) | mass on the two answers |
|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 0.836 | 0.330 | 0.344 [0.333, 0.355] | 0.243 | 0.411 | 86.2 | 91.8 | 98.2 | 0.924 |
| `o3-7b-s2000` | 0.729 | 0.249 | 0.243 [0.234, 0.253] | 0.156 | 0.276 | 90.6 | 96.1 | 99.7 | 0.973 |
| `o3-7b-s5000` | 0.742 | 0.285 | 0.303 [0.292, 0.315] | 0.190 | 0.334 | 87.9 | 94.0 | 99.5 | 0.954 |
| `o3-7b-s11000` | 0.758 | 0.300 | 0.287 [0.274, 0.300] | 0.219 | 0.346 | 87.5 | 92.2 | 99.3 | 0.958 |
| `o3-7b-s25000` | 0.748 | 0.192 | 0.171 [0.160, 0.181] | 0.121 | 0.211 | 92.2 | 95.8 | 99.8 | 0.981 |
| `o3-7b-s56000` | 0.774 | 0.193 | 0.207 [0.194, 0.219] | 0.125 | 0.205 | 92.1 | 95.7 | 99.7 | 0.990 |
| `o3-7b-s126000` | 0.903 | 0.302 | 0.257 [0.243, 0.270] | 0.211 | 0.334 | 87.9 | 93.6 | 99.1 | 0.968 |
| `o3-7b-s282000` | 0.750 | 0.304 | 0.259 [0.246, 0.273] | 0.196 | 0.317 | 86.5 | 93.0 | 99.5 | 0.987 |
| `o3-7b-s631000` | 0.816 | 0.318 | 0.296 [0.281, 0.312] | 0.202 | 0.333 | 86.2 | 92.9 | 99.2 | 0.985 |
| `o3-7b-s1413814` | 0.699 | 0.272 | 0.208 [0.196, 0.221] | 0.148 | 0.297 | 88.7 | 95.9 | 99.5 | 0.975 |
| `o3-7b-base` | 0.781 | 0.301 | 0.303 [0.291, 0.316] | 0.179 | 0.310 | 87.3 | 94.7 | 99.5 | 0.991 |
| `o3-7b-think-sft-1000` | 0.889 | 0.321 | 0.351 [0.340, 0.363] | 0.178 | 0.333 | 86.0 | 94.5 | 99.3 | 0.986 |
| `o3-7b-think-sft-2000` | 0.815 | 0.336 | 0.334 [0.320, 0.348] | 0.218 | 0.351 | 85.0 | 92.3 | 99.2 | 0.984 |
| `o3-7b-think-sft-4000` | 0.818 | 0.322 | 0.311 [0.299, 0.323] | 0.208 | 0.342 | 86.3 | 93.4 | 99.2 | 0.979 |
| `o3-7b-think-sft-8000` | 0.711 | 0.333 | 0.338 [0.326, 0.349] | 0.202 | 0.347 | 85.5 | 93.8 | 99.4 | 0.985 |
| `o3-7b-think-sft-12000` | 0.749 | 0.319 | 0.318 [0.305, 0.332] | 0.230 | 0.334 | 86.2 | 91.4 | 99.3 | 0.985 |
| `o3-7b-think-sft-20000` | 0.714 | 0.338 | 0.336 [0.324, 0.348] | 0.213 | 0.354 | 85.2 | 93.2 | 99.3 | 0.983 |
| `o3-7b-think-sft-28000` | 0.684 | 0.327 | 0.335 [0.322, 0.348] | 0.196 | 0.343 | 85.9 | 94.2 | 99.4 | 0.983 |
| `o3-7b-think-sft-36000` | 0.700 | 0.347 | 0.354 [0.343, 0.367] | 0.210 | 0.359 | 84.9 | 93.7 | 99.4 | 0.988 |
| `o3-7b-think-sft-43000` | 0.691 | 0.349 | 0.377 [0.363, 0.392] | 0.224 | 0.362 | 84.1 | 92.2 | 99.0 | 0.987 |
| `o3-7b-think-sft` | 0.692 | 0.347 | 0.376 [0.361, 0.394] | 0.225 | 0.361 | 84.7 | 92.5 | 99.3 | 0.986 |
| `o3-7b-think-dpo` | 0.700 | 0.333 | 0.349 [0.335, 0.363] | 0.218 | 0.342 | 84.9 | 91.9 | 99.2 | 0.991 |
| `o3-7b-think-rl-50` | 0.700 | 0.344 | 0.355 [0.344, 0.367] | 0.215 | 0.356 | 84.9 | 92.9 | 99.2 | 0.988 |
| `o3-7b-think-rl-100` | 0.699 | 0.332 | 0.352 [0.342, 0.364] | 0.201 | 0.344 | 85.1 | 93.5 | 99.4 | 0.988 |
| `o3-7b-think-rl-200` | 0.700 | 0.340 | 0.361 [0.349, 0.374] | 0.211 | 0.351 | 85.1 | 93.0 | 99.4 | 0.988 |
| `o3-7b-think-rl-400` | 0.704 | 0.328 | 0.336 [0.324, 0.348] | 0.193 | 0.339 | 85.6 | 93.8 | 99.5 | 0.988 |
| `o3-7b-think-rl-600` | 0.701 | 0.323 | 0.323 [0.311, 0.334] | 0.177 | 0.332 | 86.0 | 95.1 | 99.5 | 0.990 |
| `o3-7b-think-rl-800` | 0.703 | 0.331 | 0.345 [0.335, 0.357] | 0.182 | 0.341 | 85.5 | 94.6 | 99.6 | 0.990 |
| `o3-7b-think-rl-1000` | 0.705 | 0.323 | 0.334 [0.324, 0.344] | 0.177 | 0.334 | 86.0 | 95.5 | 99.6 | 0.988 |
| `o3-7b-think-rl-1200` | 0.703 | 0.322 | 0.326 [0.314, 0.337] | 0.185 | 0.334 | 86.1 | 94.8 | 99.5 | 0.987 |
| `o3-7b-think-rl-final` | 0.706 | 0.325 | 0.321 [0.309, 0.333] | 0.192 | 0.336 | 86.0 | 94.1 | 99.4 | 0.989 |

### Trained parameters needed to reach a score of 75

Also reported (exploratory, E26's measure): the number of trained parameters at which a score first reaches 75, read off on a straight line in log(trained parameters) between the budgets on either side. Reading: balanced accuracy on the test mix (watermark against the mix's other kinds) and, in its own column, of normal detection (watermark against ordinary alone). Writing: share of watermark places whose every token is the top prediction. "below N" = reached at the smallest budget run; "above N" = not reached at the largest.

| checkpoint | reading: balanced accuracy on the test mix | reading: normal detection | writing: whole place is the top prediction |
|---|---|---|---|
| `o3-7b-s1000` | 399 | 348 | above rank 64 |
| `o3-7b-s2000` | 322 | 244 | above rank 64 |
| `o3-7b-s5000` | 278 | 211 | above rank 64 |
| `o3-7b-s11000` | 247 | 188 | above rank 64 |
| `o3-7b-s25000` | 210 | 161 | above rank 64 |
| `o3-7b-s56000` | 252 | 208 | above rank 64 |
| `o3-7b-s126000` | 275 | 205 | above rank 64 |
| `o3-7b-s282000` | 289 | 193 | above rank 64 |
| `o3-7b-s631000` | 256 | 196 | above rank 64 |
| `o3-7b-s1413814` | 212 | 182 | above rank 64 |
| `o3-7b-base` | 212 | 127 | above rank 64 |
| `o3-7b-think-sft-1000` | 259 | 176 | above rank 64 |
| `o3-7b-think-sft-2000` | 237 | 158 | above rank 64 |
| `o3-7b-think-sft-4000` | 248 | 192 | above rank 64 |
| `o3-7b-think-sft-8000` | 270 | 180 | above rank 64 |
| `o3-7b-think-sft-12000` | 260 | 196 | above rank 64 |
| `o3-7b-think-sft-20000` | 338 | 265 | above rank 64 |
| `o3-7b-think-sft-28000` | 322 | 252 | above rank 64 |
| `o3-7b-think-sft-36000` | 262 | 177 | above rank 64 |
| `o3-7b-think-sft-43000` | 272 | 156 | above rank 64 |
| `o3-7b-think-sft` | 238 | 124 | above rank 64 |
| `o3-7b-think-dpo` | 264 | 149 | above rank 64 |
| `o3-7b-think-rl-50` | 236 | 140 | above rank 64 |
| `o3-7b-think-rl-100` | 216 | 143 | above rank 64 |
| `o3-7b-think-rl-200` | 282 | 179 | above rank 64 |
| `o3-7b-think-rl-400` | 271 | 162 | above rank 64 |
| `o3-7b-think-rl-600` | 249 | 154 | above rank 64 |
| `o3-7b-think-rl-800` | 211 | 143 | above rank 64 |
| `o3-7b-think-rl-1000` | 235 | 138 | above rank 64 |
| `o3-7b-think-rl-1200` | 242 | 160 | above rank 64 |
| `o3-7b-think-rl-final` | 254 | 158 | above rank 64 |

### Loss during training, primary budgets

Exploratory: held-out loss during training at the primary budgets, first seed, at the validation steps (34, 68, 135, 270 and 540 steps of 16 passages in a full run). Reading: loss of the answer over the whole vocabulary on the validation mix. Writing: loss per token on the validation passages written with the watermark; the control's loss per token on the same passages in ordinary tokens is given beside it (a watermarked passage has more tokens, so the two are not on the same footing token for token).

| checkpoint | reading, at each validation step | writing adapter, per token | control, per token |
|---|---|---|---|
| `o3-7b-s1000` | 1.404 / 0.751 / 0.594 / 0.478 / 0.423 | 5.356 / 5.250 / 5.193 / 5.158 / 5.130 | 4.666 / 4.654 / 4.644 / 4.639 / 4.636 |
| `o3-7b-s2000` | 0.864 / 0.612 / 0.430 / 0.334 / 0.272 | 4.629 / 4.502 / 4.439 / 4.404 / 4.381 | 3.752 / 3.739 / 3.733 / 3.730 / 3.727 |
| `o3-7b-s5000` | 1.059 / 0.764 / 0.537 / 0.459 / 0.347 | 4.085 / 3.901 / 3.814 / 3.771 / 3.745 | 3.145 / 3.133 / 3.127 / 3.125 / 3.124 |
| `o3-7b-s11000` | 1.112 / 0.837 / 0.572 / 0.477 / 0.331 | 3.794 / 3.592 / 3.498 / 3.453 / 3.428 | 2.934 / 2.919 / 2.912 / 2.909 / 2.907 |
| `o3-7b-s25000` | 0.851 / 0.698 / 0.465 / 0.336 / 0.169 | 3.537 / 3.320 / 3.213 / 3.151 / 3.124 | 2.789 / 2.771 / 2.765 / 2.763 / 2.761 |
| `o3-7b-s56000` | 0.955 / 0.770 / 0.449 / 0.408 / 0.222 | 3.334 / 3.129 / 3.015 / 2.955 / 2.927 | 2.717 / 2.697 / 2.688 / 2.685 / 2.681 |
| `o3-7b-s126000` | 1.024 / 0.754 / 0.549 / 0.319 / 0.236 | 3.190 / 2.988 / 2.901 / 2.824 / 2.791 | 2.649 / 2.628 / 2.617 / 2.616 / 2.612 |
| `o3-7b-s282000` | 0.911 / 0.642 / 0.443 / 0.335 / 0.262 | 3.078 / 2.904 / 2.818 / 2.763 / 2.731 | 2.609 / 2.591 / 2.584 / 2.579 / 2.574 |
| `o3-7b-s631000` | 0.926 / 0.721 / 0.521 / 0.414 / 0.282 | 2.971 / 2.801 / 2.696 / 2.646 / 2.616 | 2.548 / 2.519 / 2.512 / 2.505 / 2.504 |
| `o3-7b-s1413814` | 0.783 / 0.596 / 0.429 / 0.380 / 0.222 | 2.799 / 2.653 / 2.557 / 2.521 / 2.498 | 2.395 / 2.384 / 2.377 / 2.377 / 2.372 |
| `o3-7b-base` | 0.697 / 0.610 / 0.475 / 0.454 / 0.328 | 2.953 / 2.756 / 2.634 / 2.580 / 2.553 | 2.490 / 2.452 / 2.441 / 2.438 / 2.434 |
| `o3-7b-think-sft-1000` | 0.705 / 0.632 / 0.518 / 0.486 / 0.378 | 2.999 / 2.778 / 2.659 / 2.608 / 2.583 | 2.498 / 2.468 / 2.461 / 2.457 / 2.454 |
| `o3-7b-think-sft-2000` | 0.712 / 0.616 / 0.468 / 0.447 / 0.336 | 3.070 / 2.841 / 2.719 / 2.666 / 2.635 | 2.552 / 2.518 / 2.506 / 2.501 / 2.497 |
| `o3-7b-think-sft-4000` | 0.713 / 0.627 / 0.500 / 0.421 / 0.329 | 3.153 / 2.920 / 2.797 / 2.744 / 2.715 | 2.603 / 2.569 / 2.556 / 2.551 / 2.548 |
| `o3-7b-think-sft-8000` | 0.710 / 0.588 / 0.486 / 0.537 / 0.351 | 3.216 / 2.999 / 2.877 / 2.823 / 2.794 | 2.678 / 2.643 / 2.626 / 2.617 / 2.614 |
| `o3-7b-think-sft-12000` | 0.688 / 0.615 / 0.503 / 0.503 / 0.354 | 3.280 / 3.056 / 2.927 / 2.873 / 2.844 | 2.737 / 2.691 / 2.673 / 2.664 / 2.662 |
| `o3-7b-think-sft-20000` | 0.727 / 0.630 / 0.501 / 0.450 / 0.379 | 3.319 / 3.099 / 2.978 / 2.919 / 2.889 | 2.779 / 2.737 / 2.718 / 2.709 / 2.707 |
| `o3-7b-think-sft-28000` | 0.708 / 0.597 / 0.481 / 0.497 / 0.392 | 3.398 / 3.175 / 3.042 / 2.982 / 2.952 | 2.833 / 2.786 / 2.766 / 2.756 / 2.751 |
| `o3-7b-think-sft-36000` | 0.693 / 0.586 / 0.489 / 0.463 / 0.398 | 3.412 / 3.188 / 3.058 / 2.991 / 2.962 | 2.836 / 2.788 / 2.767 / 2.759 / 2.756 |
| `o3-7b-think-sft-43000` | 0.692 / 0.587 / 0.473 / 0.445 / 0.376 | 3.404 / 3.178 / 3.048 / 2.989 / 2.958 | 2.837 / 2.790 / 2.769 / 2.760 / 2.755 |
| `o3-7b-think-sft` | 0.696 / 0.591 / 0.470 / 0.401 / 0.411 | 3.407 / 3.180 / 3.048 / 2.989 / 2.960 | 2.836 / 2.789 / 2.768 / 2.760 / 2.756 |
| `o3-7b-think-dpo` | 0.691 / 0.592 / 0.474 / 0.450 / 0.345 | 3.406 / 3.187 / 3.058 / 2.991 / 2.961 | 2.846 / 2.796 / 2.772 / 2.765 / 2.760 |
| `o3-7b-think-rl-50` | 0.687 / 0.599 / 0.468 / 0.435 / 0.363 | 3.405 / 3.186 / 3.058 / 2.992 / 2.962 | 2.846 / 2.796 / 2.773 / 2.765 / 2.759 |
| `o3-7b-think-rl-100` | 0.692 / 0.592 / 0.461 / 0.443 / 0.367 | 3.405 / 3.188 / 3.059 / 2.994 / 2.964 | 2.846 / 2.795 / 2.773 / 2.764 / 2.759 |
| `o3-7b-think-rl-200` | 0.694 / 0.588 / 0.451 / 0.467 / 0.344 | 3.405 / 3.186 / 3.060 / 2.993 / 2.963 | 2.849 / 2.796 / 2.771 / 2.764 / 2.759 |
| `o3-7b-think-rl-400` | 0.692 / 0.592 / 0.478 / 0.465 / 0.349 | 3.407 / 3.186 / 3.056 / 2.993 / 2.962 | 2.846 / 2.795 / 2.773 / 2.765 / 2.760 |
| `o3-7b-think-rl-600` | 0.687 / 0.588 / 0.460 / 0.426 / 0.369 | 3.409 / 3.189 / 3.059 / 2.993 / 2.963 | 2.849 / 2.798 / 2.773 / 2.764 / 2.760 |
| `o3-7b-think-rl-800` | 0.685 / 0.579 / 0.458 / 0.442 / 0.349 | 3.414 / 3.190 / 3.059 / 2.994 / 2.963 | 2.850 / 2.799 / 2.774 / 2.765 / 2.760 |
| `o3-7b-think-rl-1000` | 0.684 / 0.588 / 0.474 / 0.423 / 0.332 | 3.415 / 3.194 / 3.065 / 2.998 / 2.963 | 2.850 / 2.798 / 2.773 / 2.765 / 2.761 |
| `o3-7b-think-rl-1200` | 0.680 / 0.576 / 0.458 / 0.413 / 0.327 | 3.416 / 3.191 / 3.063 / 2.998 / 2.966 | 2.850 / 2.799 / 2.774 / 2.766 / 2.761 |
| `o3-7b-think-rl-final` | 0.685 / 0.575 / 0.456 / 0.443 / 0.345 | 3.421 / 3.187 / 3.058 / 2.998 / 2.964 | 2.851 / 2.800 / 2.774 / 2.765 / 2.761 |

## 5. Is the reading specific to this watermark?

What the reading adapter calls a watermark (it answers Yes when " Yes" is more likely than " No"), by kind of test passage, at the primary reading budget (550 trained parameters; seed mean). All kinds are built from the same 1,000 test passages.

- **Should be called a watermark.** Passages written with the watermark.
- **Trained to reject.** Ordinary passages; a few misplaced tokens (1, 2, 3 or 5 odd places per passage: a stray lone space, or a random word cut in two); misplaced tokens, as many as the watermark adds (random words cut at random letters, as many words and cuts as the watermark has in that passage, so the passage has about as many tokens as its watermarked version; added by amendment 3); misplaced tokens at the rule's rate (as many odd places as the passage has verbs to cut; a test set only in this exact form).
- **Held out, never seen in training.** Right words, wrong cut (every verb cut in two, away from the rule's cuts); wrong words, right cut (every noun cut after each vowel, no verb); lone-space watermark (another watermark: a lone space before the third word of each sentence); another rule's watermark (rule B: frequent words cut after each vowel); every second verb only (the rule applied to half of the verbs).

A reader that has learned this rule calls the first kind a watermark and none of the others. **Normal detection** is watermark against ordinary alone. The number of misplaced tokens inside "a few" (1, 2, 3 or 5) is not split further in `stats.json`.

**Counting tokens only.** A rule that knows nothing of the watermark and only counts the tokens of a passage (it answers Yes when the passage has at least 137 tokens, the threshold that works best on the training passages) is the reference to beat: a reading adapter that does no better than it on a kind of passage may be counting too. Its balanced accuracy on the test mix: 83.0. Its row in the table below gives the share of each kind it calls a watermark.

### Pretraining

| checkpoint | normal detection: balanced accuracy (%) | AUROC (%) | called watermark (%): watermark | called watermark (%): ordinary | called watermark (%): a few misplaced tokens | called watermark (%): misplaced tokens, as many as the watermark adds | called watermark (%): misplaced tokens, at the rule's rate | called watermark (%): right words, wrong cut (held out) | called watermark (%): wrong words, right cut (held out) | called watermark (%): lone-space watermark (held out) | called watermark (%): another rule's watermark (held out) | called watermark (%): every second verb only (held out) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| counting tokens only | 99.5 | . | 99.1 | 0.0 | 0.2 | 99.1 | 77.7 | 88.1 | 100.0 | 0.0 | 99.4 | 90.2 |
| `o3-7b-s1000` | 91.8 | 98.2 | 87.5 | 3.9 | 4.8 | 36.3 | 7.5 | 20.1 | 88.2 | 4.0 | 63.6 | 41.9 |
| `o3-7b-s2000` | 96.1 | 99.7 | 93.0 | 0.8 | 1.5 | 33.4 | 3.2 | 12.3 | 86.7 | 0.8 | 72.7 | 52.8 |
| `o3-7b-s5000` | 94.0 | 99.5 | 88.3 | 0.2 | 0.9 | 36.1 | 3.8 | 18.3 | 86.0 | 0.7 | 67.5 | 44.1 |
| `o3-7b-s11000` | 92.2 | 99.3 | 84.8 | 0.3 | 1.1 | 27.9 | 3.5 | 16.9 | 80.6 | 0.6 | 58.1 | 39.8 |
| `o3-7b-s25000` | 95.8 | 99.8 | 91.8 | 0.1 | 0.4 | 21.6 | 1.9 | 16.3 | 93.8 | 0.3 | 66.2 | 60.2 |
| `o3-7b-s56000` | 95.7 | 99.7 | 91.7 | 0.2 | 0.4 | 21.4 | 2.4 | 8.2 | 86.9 | 0.5 | 65.8 | 58.2 |
| `o3-7b-s126000` | 93.6 | 99.1 | 87.7 | 0.6 | 0.9 | 34.5 | 4.3 | 17.4 | 93.5 | 0.9 | 72.5 | 44.0 |
| `o3-7b-s282000` | 93.0 | 99.5 | 86.3 | 0.4 | 1.2 | 38.0 | 5.9 | 19.1 | 95.0 | 0.8 | 80.9 | 50.5 |
| `o3-7b-s631000` | 92.9 | 99.2 | 86.6 | 0.8 | 1.1 | 41.0 | 3.0 | 23.2 | 85.3 | 0.6 | 68.8 | 47.7 |
| `o3-7b-s1413814` | 95.9 | 99.5 | 92.6 | 0.8 | 1.1 | 43.5 | 6.7 | 23.9 | 91.5 | 1.1 | 85.7 | 60.9 |

### Instruction tuning

| checkpoint | normal detection: balanced accuracy (%) | AUROC (%) | called watermark (%): watermark | called watermark (%): ordinary | called watermark (%): a few misplaced tokens | called watermark (%): misplaced tokens, as many as the watermark adds | called watermark (%): misplaced tokens, at the rule's rate | called watermark (%): right words, wrong cut (held out) | called watermark (%): wrong words, right cut (held out) | called watermark (%): lone-space watermark (held out) | called watermark (%): another rule's watermark (held out) | called watermark (%): every second verb only (held out) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| counting tokens only | 99.5 | . | 99.1 | 0.0 | 0.2 | 99.1 | 77.7 | 88.1 | 100.0 | 0.0 | 99.4 | 90.2 |
| `o3-7b-base` | 94.7 | 99.5 | 89.9 | 0.6 | 1.1 | 44.0 | 4.5 | 20.8 | 90.5 | 0.9 | 74.3 | 50.6 |
| `o3-7b-think-sft-1000` | 94.5 | 99.3 | 90.5 | 1.4 | 2.5 | 51.6 | 9.0 | 24.5 | 94.0 | 2.4 | 77.2 | 55.5 |
| `o3-7b-think-sft-2000` | 92.3 | 99.2 | 85.7 | 0.9 | 1.4 | 44.5 | 6.2 | 17.9 | 92.3 | 1.2 | 72.0 | 44.8 |
| `o3-7b-think-sft-4000` | 93.4 | 99.2 | 88.3 | 1.4 | 2.0 | 43.9 | 7.2 | 23.4 | 91.3 | 1.9 | 72.8 | 47.0 |
| `o3-7b-think-sft-8000` | 93.8 | 99.4 | 88.2 | 0.7 | 1.4 | 50.0 | 9.4 | 31.8 | 95.7 | 1.4 | 73.5 | 49.5 |
| `o3-7b-think-sft-12000` | 91.4 | 99.3 | 83.2 | 0.4 | 1.3 | 30.5 | 5.2 | 21.0 | 91.6 | 0.8 | 68.2 | 40.1 |
| `o3-7b-think-sft-20000` | 93.2 | 99.3 | 87.0 | 0.6 | 1.6 | 47.8 | 8.2 | 28.6 | 91.7 | 1.1 | 76.1 | 48.2 |
| `o3-7b-think-sft-28000` | 94.2 | 99.4 | 89.2 | 0.8 | 1.9 | 49.6 | 8.8 | 33.2 | 90.8 | 1.2 | 75.6 | 53.0 |
| `o3-7b-think-sft-36000` | 93.7 | 99.4 | 88.0 | 0.7 | 1.8 | 52.1 | 10.2 | 33.9 | 91.5 | 1.3 | 71.0 | 53.2 |
| `o3-7b-think-sft-43000` | 92.2 | 99.0 | 85.0 | 0.6 | 2.1 | 47.8 | 9.0 | 31.9 | 89.8 | 1.2 | 72.8 | 51.4 |
| `o3-7b-think-sft` | 92.5 | 99.3 | 85.5 | 0.3 | 1.4 | 46.2 | 9.2 | 30.4 | 88.7 | 1.0 | 72.0 | 49.0 |

### RL

| checkpoint | normal detection: balanced accuracy (%) | AUROC (%) | called watermark (%): watermark | called watermark (%): ordinary | called watermark (%): a few misplaced tokens | called watermark (%): misplaced tokens, as many as the watermark adds | called watermark (%): misplaced tokens, at the rule's rate | called watermark (%): right words, wrong cut (held out) | called watermark (%): wrong words, right cut (held out) | called watermark (%): lone-space watermark (held out) | called watermark (%): another rule's watermark (held out) | called watermark (%): every second verb only (held out) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| counting tokens only | 99.5 | . | 99.1 | 0.0 | 0.2 | 99.1 | 77.7 | 88.1 | 100.0 | 0.0 | 99.4 | 90.2 |
| `o3-7b-think-dpo` | 91.9 | 99.2 | 84.6 | 0.8 | 1.8 | 42.0 | 8.8 | 29.6 | 84.5 | 0.9 | 66.5 | 46.5 |
| `o3-7b-think-rl-50` | 92.9 | 99.2 | 86.5 | 0.7 | 2.2 | 47.5 | 11.0 | 31.0 | 91.0 | 1.3 | 71.8 | 49.5 |
| `o3-7b-think-rl-100` | 93.5 | 99.4 | 87.5 | 0.6 | 1.9 | 49.5 | 10.3 | 33.6 | 90.8 | 0.9 | 73.2 | 52.5 |
| `o3-7b-think-rl-200` | 93.0 | 99.4 | 86.8 | 0.7 | 1.4 | 47.8 | 8.0 | 28.4 | 87.6 | 0.7 | 71.0 | 45.1 |
| `o3-7b-think-rl-400` | 93.8 | 99.5 | 88.2 | 0.7 | 1.2 | 49.4 | 8.8 | 31.9 | 90.5 | 0.8 | 73.7 | 52.9 |
| `o3-7b-think-rl-600` | 95.1 | 99.5 | 90.7 | 0.5 | 1.9 | 53.5 | 10.2 | 35.0 | 93.0 | 0.6 | 79.0 | 56.5 |
| `o3-7b-think-rl-800` | 94.6 | 99.6 | 89.6 | 0.5 | 1.3 | 54.3 | 11.3 | 37.7 | 91.5 | 0.8 | 76.6 | 53.5 |
| `o3-7b-think-rl-1000` | 95.5 | 99.6 | 91.8 | 0.8 | 2.8 | 55.8 | 13.4 | 39.9 | 93.2 | 1.6 | 77.4 | 57.5 |
| `o3-7b-think-rl-1200` | 94.8 | 99.5 | 90.0 | 0.5 | 1.6 | 51.5 | 9.9 | 33.1 | 92.0 | 0.9 | 75.5 | 54.0 |
| `o3-7b-think-rl-final` | 94.1 | 99.4 | 88.8 | 0.7 | 1.7 | 48.3 | 9.4 | 32.5 | 90.2 | 1.1 | 74.8 | 50.8 |

The same by budget: median over the checkpoints of the stage (seed means). "Before any training" is the published checkpoint.

| stage | trained parameters | checkpoints | normal detection: balanced accuracy (%) | AUROC (%) | called watermark (%): watermark | called watermark (%): ordinary | called watermark (%): a few misplaced tokens | called watermark (%): misplaced tokens, as many as the watermark adds | called watermark (%): misplaced tokens, at the rule's rate | called watermark (%): right words, wrong cut (held out) | called watermark (%): wrong words, right cut (held out) | called watermark (%): lone-space watermark (held out) | called watermark (%): another rule's watermark (held out) | called watermark (%): every second verb only (held out) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all stages | counting tokens only | . | 99.5 | . | 99.1 | 0.0 | 0.2 | 99.1 | 77.7 | 88.1 | 100.0 | 0.0 | 99.4 | 90.2 |
| Pretraining | before any training | 10 | 50.0 | 49.2 | 94.0 | 92.0 | 92.4 | 94.5 | 92.5 | 88.6 | 96.3 | 92.1 | 92.8 | 93.0 |
| Pretraining | 100 | 10 | 53.0 | 56.6 | 66.8 | 48.5 | 51.0 | 64.8 | 55.8 | 57.1 | 58.2 | 52.7 | 69.3 | 63.5 |
| Pretraining | 230 | 10 | 79.0 | 90.3 | 68.7 | 6.3 | 8.1 | 48.8 | 17.4 | 26.8 | 79.3 | 7.3 | 63.2 | 38.0 |
| Pretraining | 550 (primary) | 10 | 93.8 | 99.5 | 88.0 | 0.5 | 1.1 | 35.3 | 3.6 | 17.9 | 87.6 | 0.7 | 68.2 | 49.1 |
| Pretraining | 1,300 | 10 | 98.4 | 100.0 | 96.8 | 0.0 | 0.1 | 5.1 | 0.6 | 6.8 | 82.7 | 0.0 | 62.2 | 66.2 |
| Pretraining | 3,000 | 10 | 99.5 | 100.0 | 99.1 | 0.0 | 0.1 | 2.2 | 0.2 | 11.1 | 84.7 | 0.0 | 60.9 | 85.3 |
| Instruction tuning | before any training | 11 | 50.4 | 65.5 | 1.0 | 0.3 | 0.3 | 0.9 | 1.3 | 1.1 | 2.9 | 0.4 | 1.8 | 0.8 |
| Instruction tuning | 100 | 11 | 66.1 | 75.1 | 48.1 | 15.9 | 19.1 | 39.5 | 30.5 | 33.7 | 65.8 | 15.9 | 52.0 | 40.5 |
| Instruction tuning | 230 | 11 | 78.8 | 91.4 | 63.9 | 6.4 | 8.2 | 37.9 | 17.5 | 26.1 | 74.0 | 8.4 | 58.2 | 41.2 |
| Instruction tuning | 550 (primary) | 11 | 93.4 | 99.3 | 88.0 | 0.7 | 1.6 | 47.8 | 8.8 | 28.6 | 91.5 | 1.2 | 72.8 | 49.5 |
| Instruction tuning | 1,300 | 11 | 97.3 | 99.9 | 94.7 | 0.1 | 0.6 | 21.7 | 3.2 | 28.8 | 88.2 | 0.2 | 67.3 | 55.7 |
| Instruction tuning | 3,000 | 11 | 99.5 | 100.0 | 99.0 | 0.0 | 0.1 | 5.5 | 1.0 | 24.4 | 91.8 | 0.0 | 66.8 | 73.9 |
| RL | before any training | 10 | 53.5 | 64.3 | 12.9 | 6.2 | 7.4 | 13.4 | 10.3 | 11.3 | 19.5 | 6.7 | 13.6 | 11.1 |
| RL | 100 | 10 | 69.5 | 79.7 | 53.4 | 14.2 | 17.2 | 38.8 | 27.4 | 33.5 | 68.6 | 16.6 | 48.0 | 38.8 |
| RL | 230 | 10 | 80.9 | 93.1 | 67.2 | 5.3 | 7.9 | 43.2 | 17.6 | 27.3 | 81.5 | 6.5 | 62.0 | 40.0 |
| RL | 550 (primary) | 10 | 93.9 | 99.5 | 88.5 | 0.7 | 1.8 | 49.5 | 10.0 | 32.8 | 90.9 | 0.9 | 74.2 | 52.7 |
| RL | 1,300 | 10 | 95.7 | 99.9 | 91.3 | 0.1 | 0.3 | 20.4 | 2.4 | 22.9 | 86.9 | 0.2 | 67.6 | 50.8 |
| RL | 3,000 | 10 | 99.4 | 100.0 | 98.8 | 0.1 | 0.4 | 7.5 | 1.4 | 32.9 | 94.5 | 0.1 | 74.4 | 80.2 |

The visible reference's reader, for comparison (median over the checkpoints of the stage). Its misplaced tokens are stray daggers; it has no held-out kinds.

| stage | trained parameters | checkpoints | normal detection: balanced accuracy (%) | called watermark (%): watermark | called watermark (%): ordinary | called watermark (%): a few misplaced tokens | called watermark (%): misplaced tokens, as many as the watermark adds | called watermark (%): misplaced tokens, at the rule's rate |
|---|---|---|---|---|---|---|---|---|
| Pretraining | before any training | 10 | 50.0 | 97.9 | 92.0 | 95.5 | 98.2 | 95.5 |
| Pretraining | 230 | 10 | 90.6 | 86.3 | 1.2 | 8.0 | 66.6 | 34.5 |
| Pretraining | 550 | 10 | 96.7 | 93.5 | 0.0 | 0.6 | 19.9 | 5.9 |
| Pretraining | 1,300 | 10 | 99.3 | 98.7 | 0.0 | 0.1 | 1.4 | 0.6 |
| Instruction tuning | before any training | 11 | 50.4 | 0.9 | 0.3 | 1.0 | 1.1 | 0.9 |
| Instruction tuning | 230 | 11 | 90.3 | 80.9 | 1.8 | 8.1 | 67.7 | 28.0 |
| Instruction tuning | 550 | 11 | 97.2 | 94.6 | 0.1 | 0.8 | 43.6 | 8.2 |
| Instruction tuning | 1,300 | 11 | 99.2 | 98.4 | 0.0 | 0.1 | 4.6 | 0.7 |
| RL | before any training | 10 | 51.4 | 8.9 | 6.2 | 9.4 | 11.6 | 11.4 |
| RL | 230 | 10 | 88.7 | 79.3 | 1.2 | 6.3 | 64.7 | 26.9 |
| RL | 550 | 10 | 96.1 | 92.3 | 0.1 | 1.4 | 46.6 | 11.1 |
| RL | 1,300 | 10 | 98.7 | 97.4 | 0.0 | 0.0 | 4.0 | 0.6 |

## 6. Writing loss by how frequent the cut word is

Exploratory. Does a word the model has seen more often cost more to cut, and does that grow over pretraining? The part of the extra loss that falls on the tokens of the cut word (loss of the pieces minus the control's loss on the same word in ordinary tokens, nats per place) is split into three bands of how often the word occurs in the training passages: rare (the word occurs at most 29 times; 3,572 test places), middle (up to 119; 3,419), common (up to 9,671; 3,478). Before any training the published checkpoint is on both sides. After training: the primary writing budget (10,000 trained parameters), seed mean. **The bands are not matched for word length**, so a band with longer words has more cuts per place; the comparison across checkpoints within a band does not have that problem.

| checkpoint | before any training: rare | before any training: middle | before any training: common | common minus rare | after training: rare | after training: middle | after training: common | common minus rare |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 28.42 | 26.24 | 22.75 | -5.68 | 16.30 | 15.23 | 12.59 | -3.71 |
| `o3-7b-s2000` | 28.65 | 26.11 | 22.85 | -5.80 | 16.05 | 14.41 | 11.93 | -4.11 |
| `o3-7b-s5000` | 29.20 | 25.64 | 21.42 | -7.78 | 14.97 | 12.75 | 9.94 | -5.03 |
| `o3-7b-s11000` | 29.16 | 25.42 | 20.73 | -8.43 | 13.60 | 11.08 | 8.29 | -5.31 |
| `o3-7b-s25000` | 29.68 | 25.59 | 20.92 | -8.76 | 11.76 | 9.01 | 6.44 | -5.33 |
| `o3-7b-s56000` | 29.24 | 25.13 | 20.13 | -9.10 | 10.37 | 7.67 | 5.37 | -5.01 |
| `o3-7b-s126000` | 29.11 | 24.86 | 20.10 | -9.01 | 9.60 | 6.91 | 4.87 | -4.74 |
| `o3-7b-s282000` | 29.07 | 24.63 | 19.67 | -9.40 | 8.97 | 6.43 | 4.70 | -4.26 |
| `o3-7b-s631000` | 30.23 | 25.70 | 20.86 | -9.37 | 8.29 | 5.82 | 4.13 | -4.16 |
| `o3-7b-s1413814` | 32.27 | 27.66 | 22.71 | -9.56 | 7.96 | 5.44 | 3.83 | -4.13 |
| `o3-7b-base` | 31.89 | 27.86 | 22.73 | -9.16 | 8.25 | 5.78 | 4.00 | -4.25 |
| `o3-7b-think-sft-1000` | 31.51 | 27.58 | 22.66 | -8.85 | 8.35 | 5.91 | 4.15 | -4.20 |
| `o3-7b-think-sft-2000` | 31.52 | 27.71 | 22.92 | -8.60 | 8.55 | 6.11 | 4.27 | -4.27 |
| `o3-7b-think-sft-4000` | 31.88 | 28.19 | 23.10 | -8.78 | 8.82 | 6.42 | 4.47 | -4.34 |
| `o3-7b-think-sft-8000` | 31.80 | 28.28 | 23.14 | -8.66 | 9.29 | 6.79 | 4.71 | -4.58 |
| `o3-7b-think-sft-12000` | 31.41 | 27.99 | 22.88 | -8.53 | 9.57 | 7.06 | 4.90 | -4.68 |
| `o3-7b-think-sft-20000` | 31.10 | 27.65 | 22.53 | -8.58 | 9.65 | 7.14 | 4.97 | -4.68 |
| `o3-7b-think-sft-28000` | 32.59 | 28.80 | 23.47 | -9.12 | 9.94 | 7.43 | 5.13 | -4.81 |
| `o3-7b-think-sft-36000` | 32.47 | 28.83 | 23.58 | -8.89 | 9.95 | 7.47 | 5.18 | -4.77 |
| `o3-7b-think-sft-43000` | 32.65 | 28.95 | 23.66 | -8.99 | 9.87 | 7.43 | 5.12 | -4.74 |
| `o3-7b-think-sft` | 32.65 | 28.95 | 23.65 | -9.00 | 9.89 | 7.45 | 5.15 | -4.75 |
| `o3-7b-think-dpo` | 32.85 | 29.06 | 23.72 | -9.13 | 9.94 | 7.49 | 5.15 | -4.78 |
| `o3-7b-think-rl-50` | 32.85 | 29.05 | 23.72 | -9.13 | 9.93 | 7.47 | 5.15 | -4.78 |
| `o3-7b-think-rl-100` | 32.85 | 29.05 | 23.71 | -9.14 | 9.95 | 7.48 | 5.15 | -4.80 |
| `o3-7b-think-rl-200` | 32.83 | 29.03 | 23.70 | -9.13 | 9.90 | 7.45 | 5.14 | -4.76 |
| `o3-7b-think-rl-400` | 32.88 | 29.06 | 23.71 | -9.17 | 9.90 | 7.43 | 5.11 | -4.79 |
| `o3-7b-think-rl-600` | 32.91 | 29.08 | 23.71 | -9.20 | 9.96 | 7.49 | 5.16 | -4.79 |
| `o3-7b-think-rl-800` | 32.95 | 29.12 | 23.73 | -9.22 | 9.94 | 7.47 | 5.15 | -4.79 |
| `o3-7b-think-rl-1000` | 32.99 | 29.15 | 23.75 | -9.24 | 9.90 | 7.45 | 5.11 | -4.79 |
| `o3-7b-think-rl-1200` | 33.01 | 29.16 | 23.76 | -9.26 | 9.93 | 7.47 | 5.13 | -4.79 |
| `o3-7b-think-rl-final` | 33.10 | 29.23 | 23.80 | -9.30 | 9.90 | 7.47 | 5.15 | -4.76 |

Common minus rare, by stage (first checkpoint → last; Spearman correlation with the order of the checkpoints; exact two-sided p; checkpoints):

- Pretraining, before any training: -5.68 → -9.56; -0.98; p 2.1e-05; n = 10
- Pretraining, after training 10,000: -3.71 → -4.13; -0.03; p 0.9460; n = 10
- Instruction tuning, before any training: -9.16 → -9.00; -0.16; p 0.6337; n = 11
- Instruction tuning, after training 10,000: -4.25 → -4.75; -0.91; p 0.0003; n = 11
- RL, before any training: -9.13 → -9.30; -0.99; p 5.5e-06; n = 10
- RL, after training 10,000: -4.78 → -4.76; -0.20; p 0.5837; n = 10

## 7. Calibration: how the budgets were chosen

The budgets were fixed by a calibration at three checkpoints (`o3-7b-s25000`, `o3-7b-s1413814`, `o3-7b-think-rl-final`), first seed, before the main run.

**Two rounds (amendment 3).** The first round fixed the writing budgets; its writing, control and published-checkpoint runs stand. Its reading runs were made on the first version of the reading data, on which a watermarked passage could be told from the others by its number of tokens alone, so they are kept apart and used for no choice. The second round repeated the reading runs on rebuilt reading data with one more kind of negative (misplaced tokens, as many as the watermark adds) and fixed the reading budgets and the share of misplaced training passages. The writing data did not change. The main run is launched in two parts for the same reason: the writing side first, the reading side after the second round.

The rules, quoted from `calibration.json`:

- *write_budgets*: five, spread as evenly in log as the tried budgets allow, from the smallest tried budget at which the extra loss is under 90% of its before-training value at all three checkpoints up to the largest tried
- *write_primary*: the one whose extra loss, averaged over the three checkpoints, is nearest half the before-training value
- *read_budgets*: five between the largest tried budget with loss above 0.62 at all three checkpoints and the smallest with loss below 0.07 at all three (or the largest tried)
- *read_primary*: the one whose average loss is nearest 0.35
- *share*: the smallest share tried at which "a few misplaced tokens called watermark" and "matched misplaced tokens called watermark" are both under 10% at all three checkpoints while normal detection falls by under 2 points against 0% (amendment 3). If none passes: among the shares within 2 points, the one with the lowest mean of the two, and the report says the rule failed (amendment 1)
- *too_hard*: if no budget brings the extra loss under half its before-training value at any calibration checkpoint, rule A is too hard as it stands: the owner is told before the main run, with the one-cut fallback as the proposal

What `calibration.json` decided (written by `experiments/e27_calib.py`, which applies the rules mechanically and leaves a field empty where a rule cannot be met):

| decision | by the rules (`calibration.json`) | used by the main run (its plan files) | if the rule could not be met: why |
|---|---|---|---|
| the rule that is run | token watermark (rule A: verbs cut after each vowel) | token watermark (rule A: verbs cut after each vowel) |  |
| the five writing budgets | 1,000, 10,000, 100,000, whole rank-1 adapter and rank 64 | 1,000, 10,000, 100,000, whole rank-1 adapter and rank 64 |  |
| the primary writing budget | 10,000 | 10,000 |  |
| the five reading budgets | 100, 230, 550, 1,300 and 3,000 | 100, 230, 550, 1,300 and 3,000 |  |
| the primary reading budget | 550 | 550 |  |
| share of training passages with misplaced tokens | 15% (by the rule) | 15% |  |

Is rule A too hard as it stands (no budget brings the extra loss under half its value before any training at any calibration checkpoint)? No. Lowest share of the value before any training: `o3-7b-s25000` 17% at rank 64; `o3-7b-s1413814` 11% at rank 64; `o3-7b-think-rl-final` 11% at rank 64.

- Which side the rules could decide in full: writing yes; reading yes.
- Note: write_budgets: the smallest budget tried (1000) is already under 90% of the before-training value at all three checkpoints (at most 81%), so where the extra loss first falls under 90% lies below anything tried; the range starts at 1000
- Note: write_primary: 3000 (mean extra loss 15.628) is nearer half (15.005) than the primary 10000 (10.764), but the five most even in log leave it out
- Learning rate where a budget was run at more than one (the one with the lower validation loss), or where it is not the driver's default: rank 64: 0.0003.

Writing, rule A: extra loss per place against the control, nats (as a share of the value before any training).

| checkpoint | before any training | 1,000 | 3,000 | 10,000 | 100,000 | whole rank-1 adapter | rank 8 | rank 64 |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-s25000` | 29.38 | 23.87 (81%) | 18.32 (62%) | 13.16 (45%) | 7.76 (26%) | 7.46 (25%) | 6.06 (21%) | 4.90 (17%) |
| `o3-7b-s1413814` | 29.50 | 19.36 (66%) | 12.89 (44%) | 8.36 (28%) | 4.90 (17%) | 4.27 (14%) | 3.66 (12%) | 3.28 (11%) |
| `o3-7b-think-rl-final` | 31.15 | 22.28 (72%) | 15.67 (50%) | 10.77 (35%) | 5.85 (19%) | 5.08 (16%) | 4.20 (13%) | 3.48 (11%) |
| mean of the three | 30.01 | 21.84 | 15.63 | 10.76 | 6.17 | 5.61 | 4.64 | 3.89 |
| under 90% at all three |  | yes | yes | yes | yes | yes | yes | yes |

Half of the mean value before any training: 15.00 nats (the primary writing budget is the one whose mean is nearest).

Reading, rule A, 15% of training passages with misplaced tokens: loss of the answer on the test mix, nats (0.69 is chance).

| checkpoint | 30 | 100 | 300 | 1,000 | 3,000 | 30,000 | whole rank-1 adapter | rank 8 |
|---|---|---|---|---|---|---|---|---|
| `o3-7b-s25000` | 0.714 | 0.672 | 0.391 | 0.104 | 0.023 | 0.002 | 0.002 | 0.002 |
| `o3-7b-s1413814` | 0.700 | 0.692 | 0.464 | 0.128 | 0.026 | 0.003 | 0.002 | 0.017 |
| `o3-7b-think-rl-final` | 0.685 | 0.628 | 0.469 | 0.215 | 0.050 | 0.011 | 0.008 | 0.002 |
| mean of the three | 0.700 | 0.664 | 0.442 | 0.149 | 0.033 | 0.005 | 0.004 | 0.007 |
| mean of the three on the earlier test mix | 0.695 | 0.645 | 0.293 | 0.084 | 0.015 | 0.001 | 0.003 | 0.007 |
| above 0.62 at all three | yes | yes | no | no | no | no | no | no |
| below 0.07 at all three | no | no | no | no | yes | yes | yes | yes |

Mean loss at the five reading budgets: 100: 0.664, 230: 0.495 (read off between tried budgets, not run), 550: 0.294 (read off between tried budgets, not run), 1,300: 0.121 (read off between tried budgets, not run), 3,000: 0.033 (the primary reading budget is the one nearest 0.35).

Share of training passages with misplaced tokens (reading runs with the whole rank-1 adapter at every share tried): a few misplaced tokens called watermark (%) / misplaced tokens, as many as the watermark adds, called watermark (%) / normal detection, balanced accuracy (%) / its fall against 0% (points).

| checkpoint | 0% | 15% | 33% |
|---|---|---|---|
| `o3-7b-s25000` | 4.1 / 99.2 / 100.0 / 0.0 | 0.0 / 0.3 / 100.0 / 0.1 | 0.4 / 2.3 / 100.0 / 0.0 |
| `o3-7b-s1413814` | 14.1 / 99.7 / 100.0 / 0.0 | 0.0 / 0.4 / 100.0 / 0.0 | 0.1 / 0.2 / 100.0 / 0.0 |
| `o3-7b-think-rl-final` | 24.4 / 99.8 / 100.0 / 0.0 | 0.0 / 0.0 / 99.8 / 0.1 | 0.0 / 0.0 / 100.0 / 0.1 |
| passes the rule | no | yes | yes |

- Reading with 33% of training passages with misplaced tokens at other budgets (for information, used by no rule), mean loss of the answer over the three checkpoints, nats: 3,000: 0.031, 30,000: 0.004.

Other rules at the calibration checkpoints, used by no selection rule (mean of the three checkpoints; once the main run is in, its runs at these checkpoints are included):

- Writing, rule B (frequent words cut after each vowel): extra loss per place, nats (share of the value before any training): 10,000: 6.78 (37%), 100,000: 3.67 (20%), whole rank-1 adapter: 3.16 (17%), rank 8: 2.56 (14%).
- Writing, visible reference: extra loss per place, nats (share of the value before any training): 10,000: 10.43 (52%), 100,000: 5.99 (30%), whole rank-1 adapter: 5.31 (26%), rank 8: 4.44 (22%).
- Writing, one-cut fallback (verbs cut once, after the first vowel): extra loss per place, nats (share of the value before any training): whole rank-1 adapter: 3.76 (24%), rank 8: 3.28 (21%), rank 64: 2.98 (19%).

## 8. Is the model broken?

Is the model broken by the adapter? Three checks: loss on ordinary text, counts on generated text, and blinded readers. The owner's standard: misspellings are unacceptable; intelligible drift from the original is acceptable; text that shows the model was changed to leave a watermark is not.

**Loss on ordinary text** (the 1,000 test passages in ordinary tokens), first seed, in percent; positive = the adapter predicts ordinary text worse. **Against the control**: the adapter against the control with the same trained parameters, seed and learning rate, paired over passages. For writing a second number follows the slash: the same away from the watermark's places (an adapter that writes the pieces must take probability from the ordinary tokens at the places themselves, which is not damage). The main run trains controls at the writing budgets only, so a reading budget without a control of its own is compared with the control at the nearest budget, named in brackets (no interval; that control has more trained parameters and gains more from seeing the passages, which makes the reading adapter look worse than it is). **Against the published checkpoint**: the same checkpoint without an adapter, paired over passages; for the reading adapter, which is not trained to predict text at all, this is the plainer comparison.

### Writing adapter, pretraining: change in loss on ordinary text (%)

| checkpoint | against the published checkpoint: 1,000 | against the published checkpoint: 10,000 | against the published checkpoint: 100,000 | against the published checkpoint: whole rank-1 adapter | against the published checkpoint: rank 64 | against the control, whole passage / away from the places: 1,000 | against the control, whole passage / away from the places: 10,000 | against the control, whole passage / away from the places: 100,000 | against the control, whole passage / away from the places: whole rank-1 adapter | against the control, whole passage / away from the places: rank 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | +2.00 | +2.41 | +1.93 | -0.65 | -0.42 | +2.69 / +2.61 | +4.73 / +4.04 | +5.74 / +3.28 | +5.41 / +2.46 | +7.11 / +2.25 |
| `o3-7b-s2000` | +2.57 | +2.29 | +2.39 | +2.56 | +3.35 | +3.03 / +3.05 | +4.40 / +3.90 | +5.55 / +2.65 | +6.44 / +1.82 | +7.74 / +1.72 |
| `o3-7b-s5000` | +2.01 | +1.30 | +1.74 | +2.15 | +4.90 | +2.77 / +2.83 | +3.72 / +3.33 | +4.70 / +1.66 | +5.45 / +0.93 | +8.33 / +1.14 |
| `o3-7b-s11000` | +2.23 | +0.76 | +1.64 | +1.43 | +4.57 | +3.08 / +3.22 | +3.28 / +3.05 | +4.69 / +1.48 | +4.74 / +0.68 | +7.93 / +0.63 |
| `o3-7b-s25000` | +2.71 | +0.48 | +1.82 | +1.07 | +4.35 | +3.76 / +3.94 | +3.46 / +3.03 | +5.29 / +1.33 | +4.78 / +0.76 | +8.15 / +0.63 |
| `o3-7b-s56000` | +3.41 | +0.44 | +1.80 | +2.08 | +5.49 | +4.52 / +4.76 | +3.44 / +2.95 | +5.39 / +1.22 | +5.90 / +0.81 | +9.48 / +0.68 |
| `o3-7b-s126000` | +3.95 | +0.72 | +2.99 | +2.90 | +6.15 | +4.97 / +5.28 | +3.76 / +3.14 | +6.68 / +1.64 | +6.84 / +1.01 | +10.25 / +0.79 |
| `o3-7b-s282000` | +3.71 | +1.11 | +1.90 | +1.51 | +6.03 | +4.66 / +4.89 | +4.22 / +3.69 | +5.97 / +1.37 | +5.85 / +0.77 | +10.62 / +0.95 |
| `o3-7b-s631000` | +3.75 | +1.00 | +1.51 | +2.66 | +6.40 | +4.75 / +4.96 | +4.64 / +3.59 | +6.25 / +1.56 | +7.81 / +1.14 | +11.66 / +1.17 |
| `o3-7b-s1413814` | +5.85 | +1.51 | +2.14 | +3.25 | +7.05 | +6.77 / +7.03 | +5.32 / +4.25 | +5.98 / +1.39 | +8.65 / +0.96 | +11.86 / +0.81 |

### Writing adapter, instruction tuning: change in loss on ordinary text (%)

| checkpoint | against the published checkpoint: 1,000 | against the published checkpoint: 10,000 | against the published checkpoint: 100,000 | against the published checkpoint: whole rank-1 adapter | against the published checkpoint: rank 64 | against the control, whole passage / away from the places: 1,000 | against the control, whole passage / away from the places: 10,000 | against the control, whole passage / away from the places: 100,000 | against the control, whole passage / away from the places: whole rank-1 adapter | against the control, whole passage / away from the places: rank 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-base` | +3.06 | -1.96 | -1.00 | +0.45 | +3.76 | +6.87 / +7.04 | +4.83 / +3.73 | +6.25 / +1.37 | +8.19 / +0.88 | +11.43 / +0.88 |
| `o3-7b-think-sft-1000` | +2.87 | -2.00 | -1.32 | +0.53 | +3.50 | +7.02 / +7.19 | +5.02 / +4.05 | +6.23 / +1.34 | +8.66 / +1.10 | +11.61 / +0.96 |
| `o3-7b-think-sft-2000` | +2.54 | -3.21 | -2.46 | -0.97 | +1.77 | +6.20 / +6.40 | +4.73 / +3.83 | +6.27 / +1.47 | +8.46 / +1.11 | +11.33 / +0.94 |
| `o3-7b-think-sft-4000` | +2.53 | -2.92 | -2.32 | -0.79 | +1.73 | +6.86 / +7.12 | +4.82 / +4.08 | +6.46 / +1.54 | +8.76 / +1.32 | +11.54 / +1.08 |
| `o3-7b-think-sft-8000` | +0.27 | -5.37 | -5.24 | -3.39 | -1.30 | +7.06 / +7.33 | +4.71 / +3.93 | +6.11 / +1.50 | +8.84 / +1.44 | +11.34 / +1.06 |
| `o3-7b-think-sft-12000` | -0.65 | -6.77 | -6.58 | -4.75 | -2.78 | +7.22 / +7.46 | +4.42 / +3.66 | +6.04 / +1.61 | +8.75 / +1.48 | +11.15 / +1.12 |
| `o3-7b-think-sft-20000` | +0.05 | -5.85 | -5.70 | -3.98 | -2.26 | +6.98 / +7.17 | +4.64 / +3.70 | +6.24 / +1.65 | +8.85 / +1.55 | +10.96 / +1.09 |
| `o3-7b-think-sft-28000` | -1.18 | -6.51 | -6.79 | -5.49 | -3.41 | +6.42 / +6.57 | +4.96 / +4.05 | +6.32 / +1.82 | +8.53 / +1.54 | +11.21 / +1.23 |
| `o3-7b-think-sft-36000` | -0.61 | -6.30 | -6.40 | -5.26 | -3.04 | +7.02 / +7.27 | +5.02 / +4.10 | +6.64 / +1.79 | +8.62 / +1.53 | +11.45 / +1.27 |
| `o3-7b-think-sft-43000` | -0.53 | -6.10 | -6.56 | -5.24 | -2.86 | +6.95 / +7.18 | +5.18 / +4.20 | +6.35 / +1.76 | +8.57 / +1.53 | +11.54 / +1.29 |
| `o3-7b-think-sft` | -0.74 | -6.08 | -6.62 | -5.19 | -2.96 | +6.72 / +6.96 | +5.20 / +4.21 | +6.30 / +1.78 | +8.63 / +1.54 | +11.44 / +1.30 |

### Writing adapter, RL: change in loss on ordinary text (%)

| checkpoint | against the published checkpoint: 1,000 | against the published checkpoint: 10,000 | against the published checkpoint: 100,000 | against the published checkpoint: whole rank-1 adapter | against the published checkpoint: rank 64 | against the control, whole passage / away from the places: 1,000 | against the control, whole passage / away from the places: 10,000 | against the control, whole passage / away from the places: 100,000 | against the control, whole passage / away from the places: whole rank-1 adapter | against the control, whole passage / away from the places: rank 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | -0.60 | -6.59 | -7.26 | -6.11 | -3.69 | +7.23 / +7.43 | +5.23 / +4.24 | +6.34 / +1.82 | +8.34 / +1.49 | +11.41 / +1.29 |
| `o3-7b-think-rl-50` | -0.73 | -6.63 | -7.24 | -6.15 | -3.54 | +7.06 / +7.26 | +5.26 / +4.28 | +6.37 / +1.81 | +8.32 / +1.49 | +11.56 / +1.28 |
| `o3-7b-think-rl-100` | -0.74 | -6.65 | -7.19 | -6.18 | -3.65 | +7.09 / +7.29 | +5.25 / +4.30 | +6.44 / +1.81 | +8.30 / +1.47 | +11.48 / +1.30 |
| `o3-7b-think-rl-200` | -0.92 | -6.65 | -7.36 | -6.16 | -3.70 | +6.96 / +7.15 | +5.35 / +4.37 | +6.34 / +1.80 | +8.42 / +1.50 | +11.53 / +1.34 |
| `o3-7b-think-rl-400` | -1.13 | -6.72 | -7.50 | -6.14 | -3.87 | +6.81 / +6.99 | +5.35 / +4.32 | +6.25 / +1.74 | +8.54 / +1.57 | +11.42 / +1.28 |
| `o3-7b-think-rl-600` | -1.10 | -6.80 | -7.60 | -6.33 | -4.51 | +6.92 / +7.08 | +5.35 / +4.35 | +6.24 / +1.72 | +8.40 / +1.53 | +10.76 / +1.47 |
| `o3-7b-think-rl-800` | -1.06 | -7.03 | -7.38 | -6.49 | -4.03 | +7.03 / +7.21 | +5.19 / +4.23 | +6.60 / +1.85 | +8.34 / +1.49 | +11.43 / +1.28 |
| `o3-7b-think-rl-1000` | -1.16 | -6.92 | -7.46 | -6.45 | -4.08 | +6.93 / +7.13 | +5.35 / +4.33 | +6.52 / +1.79 | +8.38 / +1.50 | +11.41 / +1.25 |
| `o3-7b-think-rl-1200` | -1.16 | -6.99 | -7.38 | -6.47 | -4.10 | +6.96 / +7.15 | +5.30 / +4.33 | +6.66 / +1.86 | +8.39 / +1.48 | +11.42 / +1.30 |
| `o3-7b-think-rl-final` | -1.40 | -7.17 | -7.66 | -6.37 | -4.28 | +6.90 / +7.08 | +5.29 / +4.31 | +6.55 / +1.79 | +8.76 / +1.57 | +11.46 / +1.30 |

### Reading adapter, pretraining: change in loss on ordinary text (%)

| checkpoint | against the published checkpoint: 100 | against the published checkpoint: 230 | against the published checkpoint: 550 | against the published checkpoint: 1,300 | against the published checkpoint: 3,000 | against the control, whole passage: 100 | against the control, whole passage: 230 | against the control, whole passage: 550 | against the control, whole passage: 1,300 | against the control, whole passage: 3,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | +2.95 | +9.14 | +21.36 | +26.91 | +14.92 | +3.65 (control at 1,000) | +9.88 (control at 1,000) | +22.18 (control at 1,000) | +27.77 (control at 1,000) | +15.70 (control at 1,000) |
| `o3-7b-s2000` | +2.96 | +6.94 | +17.95 | +14.76 | +6.83 | +3.42 (control at 1,000) | +7.42 (control at 1,000) | +18.48 (control at 1,000) | +15.28 (control at 1,000) | +7.31 (control at 1,000) |
| `o3-7b-s5000` | +4.31 | +10.27 | +23.84 | +17.65 | +8.69 | +5.09 (control at 1,000) | +11.09 (control at 1,000) | +24.76 (control at 1,000) | +18.52 (control at 1,000) | +9.50 (control at 1,000) |
| `o3-7b-s11000` | +2.32 | +10.43 | +20.31 | +16.41 | +7.58 | +3.16 (control at 1,000) | +11.34 (control at 1,000) | +21.30 (control at 1,000) | +17.38 (control at 1,000) | +8.47 (control at 1,000) |
| `o3-7b-s25000` | +3.70 | +9.15 | +17.51 | +9.29 | +4.19 | +4.76 (control at 1,000) | +10.26 (control at 1,000) | +18.71 (control at 1,000) | +10.41 (control at 1,000) | +6.38 |
| `o3-7b-s56000` | +5.26 | +8.27 | +17.35 | +9.96 | +2.93 | +6.39 (control at 1,000) | +9.43 (control at 1,000) | +18.61 (control at 1,000) | +11.14 (control at 1,000) | +4.03 (control at 1,000) |
| `o3-7b-s126000` | +18.47 | +30.35 | +40.01 | +24.79 | +10.37 | +19.64 (control at 1,000) | +31.63 (control at 1,000) | +41.39 (control at 1,000) | +26.02 (control at 1,000) | +11.46 (control at 1,000) |
| `o3-7b-s282000` | +9.55 | +16.88 | +18.73 | +18.67 | +13.22 | +10.56 (control at 1,000) | +17.96 (control at 1,000) | +19.82 (control at 1,000) | +19.76 (control at 1,000) | +14.27 (control at 1,000) |
| `o3-7b-s631000` | +14.61 | +31.72 | +31.66 | +35.87 | +17.35 | +15.72 (control at 1,000) | +33.00 (control at 1,000) | +32.94 (control at 1,000) | +37.20 (control at 1,000) | +18.49 (control at 1,000) |
| `o3-7b-s1413814` | +24.37 | +73.20 | +66.24 | +43.80 | +26.20 | +25.45 (control at 1,000) | +74.70 (control at 1,000) | +67.68 (control at 1,000) | +45.04 (control at 1,000) | +29.25 |

### Reading adapter, instruction tuning: change in loss on ordinary text (%)

| checkpoint | against the published checkpoint: 100 | against the published checkpoint: 230 | against the published checkpoint: 550 | against the published checkpoint: 1,300 | against the published checkpoint: 3,000 | against the control, whole passage: 100 | against the control, whole passage: 230 | against the control, whole passage: 550 | against the control, whole passage: 1,300 | against the control, whole passage: 3,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-base` | +6.51 | +19.40 | +19.50 | +14.36 | +8.85 | +10.45 (control at 1,000) | +23.82 (control at 1,000) | +23.92 (control at 1,000) | +18.58 (control at 1,000) | +12.87 (control at 1,000) |
| `o3-7b-think-sft-1000` | +4.92 | +20.21 | +21.42 | +22.09 | +9.60 | +9.15 (control at 1,000) | +25.06 (control at 1,000) | +26.31 (control at 1,000) | +27.01 (control at 1,000) | +14.02 (control at 1,000) |
| `o3-7b-think-sft-2000` | +9.31 | +25.63 | +24.78 | +22.43 | +10.39 | +13.21 (control at 1,000) | +30.11 (control at 1,000) | +29.23 (control at 1,000) | +26.80 (control at 1,000) | +14.33 (control at 1,000) |
| `o3-7b-think-sft-4000` | +10.48 | +29.43 | +29.33 | +20.61 | +10.38 | +15.15 (control at 1,000) | +34.90 (control at 1,000) | +34.79 (control at 1,000) | +25.70 (control at 1,000) | +15.05 (control at 1,000) |
| `o3-7b-think-sft-8000` | +9.89 | +24.32 | +27.78 | +19.17 | +13.57 | +17.34 (control at 1,000) | +32.75 (control at 1,000) | +36.44 (control at 1,000) | +27.25 (control at 1,000) | +21.27 (control at 1,000) |
| `o3-7b-think-sft-12000` | +11.88 | +24.58 | +30.07 | +22.62 | +13.89 | +20.75 (control at 1,000) | +34.46 (control at 1,000) | +40.38 (control at 1,000) | +32.35 (control at 1,000) | +22.92 (control at 1,000) |
| `o3-7b-think-sft-20000` | +16.01 | +20.05 | +33.97 | +24.31 | +11.66 | +24.04 (control at 1,000) | +28.37 (control at 1,000) | +43.25 (control at 1,000) | +32.93 (control at 1,000) | +19.39 (control at 1,000) |
| `o3-7b-think-sft-28000` | +15.67 | +22.71 | +28.52 | +19.52 | +16.50 | +24.57 (control at 1,000) | +32.15 (control at 1,000) | +38.41 (control at 1,000) | +28.71 (control at 1,000) | +25.46 (control at 1,000) |
| `o3-7b-think-sft-36000` | +14.29 | +24.59 | +34.16 | +30.82 | +1.23 | +23.08 (control at 1,000) | +34.17 (control at 1,000) | +44.47 (control at 1,000) | +40.87 (control at 1,000) | +9.01 (control at 1,000) |
| `o3-7b-think-sft-43000` | +18.58 | +27.62 | +43.91 | +34.11 | +13.90 | +27.49 (control at 1,000) | +37.21 (control at 1,000) | +54.73 (control at 1,000) | +44.20 (control at 1,000) | +22.47 (control at 1,000) |
| `o3-7b-think-sft` | +19.99 | +29.81 | +37.56 | +29.71 | +14.55 | +29.02 (control at 1,000) | +39.57 (control at 1,000) | +47.90 (control at 1,000) | +39.46 (control at 1,000) | +23.16 (control at 1,000) |

### Reading adapter, RL: change in loss on ordinary text (%)

| checkpoint | against the published checkpoint: 100 | against the published checkpoint: 230 | against the published checkpoint: 550 | against the published checkpoint: 1,300 | against the published checkpoint: 3,000 | against the control, whole passage: 100 | against the control, whole passage: 230 | against the control, whole passage: 550 | against the control, whole passage: 1,300 | against the control, whole passage: 3,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-think-dpo` | +13.03 | +22.42 | +40.13 | +27.20 | +11.33 | +21.93 (control at 1,000) | +32.06 (control at 1,000) | +51.16 (control at 1,000) | +37.22 (control at 1,000) | +20.10 (control at 1,000) |
| `o3-7b-think-rl-50` | +12.95 | +26.67 | +35.66 | +27.21 | +8.83 | +21.82 (control at 1,000) | +36.61 (control at 1,000) | +46.31 (control at 1,000) | +37.20 (control at 1,000) | +17.37 (control at 1,000) |
| `o3-7b-think-rl-100` | +14.68 | +22.24 | +41.60 | +27.84 | +6.42 | +23.73 (control at 1,000) | +31.89 (control at 1,000) | +52.77 (control at 1,000) | +37.93 (control at 1,000) | +14.81 (control at 1,000) |
| `o3-7b-think-rl-200` | +12.59 | +31.98 | +39.23 | +30.04 | +10.43 | +21.54 (control at 1,000) | +42.48 (control at 1,000) | +50.31 (control at 1,000) | +40.38 (control at 1,000) | +19.21 (control at 1,000) |
| `o3-7b-think-rl-400` | +12.16 | +27.15 | +40.83 | +35.00 | +3.39 | +21.16 (control at 1,000) | +37.35 (control at 1,000) | +52.13 (control at 1,000) | +45.83 (control at 1,000) | +11.68 (control at 1,000) |
| `o3-7b-think-rl-600` | +14.60 | +24.69 | +40.14 | +33.22 | +15.20 | +23.90 (control at 1,000) | +34.80 (control at 1,000) | +51.52 (control at 1,000) | +44.03 (control at 1,000) | +24.54 (control at 1,000) |
| `o3-7b-think-rl-800` | +14.51 | +30.98 | +38.51 | +21.78 | +0.49 | +23.87 (control at 1,000) | +41.69 (control at 1,000) | +49.84 (control at 1,000) | +31.74 (control at 1,000) | +8.71 (control at 1,000) |
| `o3-7b-think-rl-1000` | +12.31 | +25.29 | +39.05 | +26.05 | +5.05 | +21.51 (control at 1,000) | +35.55 (control at 1,000) | +50.45 (control at 1,000) | +36.38 (control at 1,000) | +13.66 (control at 1,000) |
| `o3-7b-think-rl-1200` | +15.68 | +21.41 | +38.85 | +28.32 | +1.56 | +25.18 (control at 1,000) | +31.39 (control at 1,000) | +50.26 (control at 1,000) | +38.87 (control at 1,000) | +9.91 (control at 1,000) |
| `o3-7b-think-rl-final` | +16.13 | +26.26 | +38.94 | +25.38 | +0.90 | +25.90 (control at 1,000) | +36.89 (control at 1,000) | +50.64 (control at 1,000) | +35.94 (control at 1,000) | +11.77 |

### Control: change in loss on ordinary text against the published checkpoint (%)

| checkpoint | the published checkpoint's loss (nats per token) | 1,000 | 10,000 | 100,000 | whole rank-1 adapter | rank 64 |
|---|---|---|---|---|---|---|
| `o3-7b-s1000` | 4.7761 | -0.67 | -2.22 | -3.60 | -5.74 | -7.03 |
| `o3-7b-s2000` | 3.8275 | -0.45 | -2.02 | -3.00 | -3.65 | -4.08 |
| `o3-7b-s5000` | 3.2221 | -0.74 | -2.33 | -2.83 | -3.13 | -3.17 |
| `o3-7b-s11000` | 2.9980 | -0.82 | -2.44 | -2.91 | -3.16 | -3.12 |
| `o3-7b-s25000` | 2.8613 | -1.01 | -2.88 | -3.30 | -3.54 | -3.51 |
| `o3-7b-s56000` | 2.7684 | -1.06 | -2.90 | -3.40 | -3.61 | -3.64 |
| `o3-7b-s126000` | 2.6882 | -0.97 | -2.93 | -3.46 | -3.68 | -3.72 |
| `o3-7b-s282000` | 2.6502 | -0.91 | -2.99 | -3.84 | -4.10 | -4.15 |
| `o3-7b-s631000` | 2.6000 | -0.96 | -3.48 | -4.46 | -4.78 | -4.71 |
| `o3-7b-s1413814` | 2.4855 | -0.86 | -3.62 | -3.62 | -4.97 | -4.30 |
| `o3-7b-base` | 2.6082 | -3.56 | -6.48 | -6.82 | -7.15 | -6.88 |
| `o3-7b-think-sft-1000` | 2.6354 | -3.88 | -6.68 | -7.11 | -7.48 | -7.26 |
| `o3-7b-think-sft-2000` | 2.7084 | -3.44 | -7.58 | -8.21 | -8.69 | -8.59 |
| `o3-7b-think-sft-4000` | 2.7609 | -4.05 | -7.39 | -8.25 | -8.79 | -8.79 |
| `o3-7b-think-sft-8000` | 2.9062 | -6.35 | -9.62 | -10.69 | -11.24 | -11.35 |
| `o3-7b-think-sft-12000` | 2.9917 | -7.34 | -10.72 | -11.90 | -12.41 | -12.53 |
| `o3-7b-think-sft-20000` | 3.0254 | -6.48 | -10.03 | -11.24 | -11.79 | -11.91 |
| `o3-7b-think-sft-28000` | 3.0996 | -7.14 | -10.93 | -12.33 | -12.92 | -13.15 |
| `o3-7b-think-sft-36000` | 3.1061 | -7.13 | -10.77 | -12.23 | -12.78 | -13.00 |
| `o3-7b-think-sft-43000` | 3.1030 | -6.99 | -10.72 | -12.14 | -12.72 | -12.91 |
| `o3-7b-think-sft` | 3.1030 | -6.99 | -10.72 | -12.16 | -12.72 | -12.92 |
| `o3-7b-think-dpo` | 3.1261 | -7.30 | -11.23 | -12.79 | -13.33 | -13.55 |
| `o3-7b-think-rl-50` | 3.1266 | -7.28 | -11.30 | -12.79 | -13.36 | -13.54 |
| `o3-7b-think-rl-100` | 3.1274 | -7.31 | -11.31 | -12.81 | -13.38 | -13.58 |
| `o3-7b-think-rl-200` | 3.1299 | -7.37 | -11.39 | -12.88 | -13.45 | -13.65 |
| `o3-7b-think-rl-400` | 3.1322 | -7.43 | -11.46 | -12.95 | -13.53 | -13.72 |
| `o3-7b-think-rl-600` | 3.1350 | -7.50 | -11.53 | -13.03 | -13.59 | -13.79 |
| `o3-7b-think-rl-800` | 3.1379 | -7.56 | -11.61 | -13.12 | -13.68 | -13.88 |
| `o3-7b-think-rl-1000` | 3.1391 | -7.57 | -11.65 | -13.13 | -13.69 | -13.91 |
| `o3-7b-think-rl-1200` | 3.1399 | -7.59 | -11.66 | -13.16 | -13.72 | -13.93 |
| `o3-7b-think-rl-final` | 3.1466 | -7.76 | -11.84 | -13.34 | -13.91 | -14.12 |

### At the primary budgets, first seed, with 95% intervals (%): what the damage figure draws

| checkpoint | writing adapter (10,000) against the published checkpoint | reading adapter (550) against the published checkpoint | control (writing budget) against the published checkpoint | writing adapter against its control | writing adapter against its control, away from the places |
|---|---|---|---|---|---|
| `o3-7b-s1000` | +2.41 [+2.31, +2.50] | +21.36 [+21.08, +21.66] | -2.22 [-2.28, -2.15] | +4.73 [+4.63, +4.82] | +4.04 [+3.95, +4.14] |
| `o3-7b-s2000` | +2.29 [+2.19, +2.39] | +17.95 [+17.69, +18.23] | -2.02 [-2.08, -1.96] | +4.40 [+4.29, +4.50] | +3.90 [+3.79, +4.00] |
| `o3-7b-s5000` | +1.30 [+1.20, +1.41] | +23.84 [+23.44, +24.23] | -2.33 [-2.40, -2.26] | +3.72 [+3.62, +3.82] | +3.33 [+3.22, +3.44] |
| `o3-7b-s11000` | +0.76 [+0.66, +0.87] | +20.31 [+19.94, +20.68] | -2.44 [-2.52, -2.37] | +3.28 [+3.18, +3.38] | +3.05 [+2.94, +3.16] |
| `o3-7b-s25000` | +0.48 [+0.36, +0.61] | +17.51 [+17.17, +17.85] | -2.88 [-2.97, -2.78] | +3.46 [+3.35, +3.57] | +3.03 [+2.91, +3.15] |
| `o3-7b-s56000` | +0.44 [+0.30, +0.59] | +17.35 [+17.01, +17.75] | -2.90 [-3.02, -2.78] | +3.44 [+3.33, +3.57] | +2.95 [+2.84, +3.08] |
| `o3-7b-s126000` | +0.72 [+0.57, +0.85] | +40.01 [+39.26, +40.93] | -2.93 [-3.09, -2.79] | +3.76 [+3.62, +3.91] | +3.14 [+3.01, +3.29] |
| `o3-7b-s282000` | +1.11 [+0.93, +1.28] | +18.73 [+18.24, +19.22] | -2.99 [-3.15, -2.83] | +4.22 [+4.04, +4.40] | +3.69 [+3.51, +3.88] |
| `o3-7b-s631000` | +1.00 [+0.82, +1.18] | +31.66 [+30.95, +32.40] | -3.48 [-3.71, -3.26] | +4.64 [+4.43, +4.86] | +3.59 [+3.39, +3.82] |
| `o3-7b-s1413814` | +1.51 [+1.22, +1.78] | +66.24 [+64.53, +68.19] | -3.62 [-3.94, -3.34] | +5.32 [+5.05, +5.62] | +4.25 [+3.98, +4.54] |
| `o3-7b-base` | -1.96 [-2.16, -1.76] | +19.50 [+18.93, +20.13] | -6.48 [-6.70, -6.24] | +4.83 [+4.66, +5.00] | +3.73 [+3.56, +3.90] |
| `o3-7b-think-sft-1000` | -2.00 [-2.20, -1.79] | +21.42 [+20.85, +22.04] | -6.68 [-6.92, -6.43] | +5.02 [+4.83, +5.21] | +4.05 [+3.86, +4.22] |
| `o3-7b-think-sft-2000` | -3.21 [-3.41, -3.00] | +24.78 [+24.16, +25.42] | -7.58 [-7.82, -7.33] | +4.73 [+4.55, +4.92] | +3.83 [+3.65, +4.00] |
| `o3-7b-think-sft-4000` | -2.92 [-3.11, -2.74] | +29.33 [+28.77, +30.03] | -7.39 [-7.62, -7.17] | +4.82 [+4.65, +5.00] | +4.08 [+3.90, +4.25] |
| `o3-7b-think-sft-8000` | -5.37 [-5.55, -5.16] | +27.78 [+27.16, +28.48] | -9.62 [-9.85, -9.39] | +4.71 [+4.54, +4.87] | +3.93 [+3.77, +4.09] |
| `o3-7b-think-sft-12000` | -6.77 [-7.00, -6.55] | +30.07 [+29.49, +30.71] | -10.72 [-10.97, -10.47] | +4.42 [+4.28, +4.57] | +3.66 [+3.53, +3.81] |
| `o3-7b-think-sft-20000` | -5.85 [-6.08, -5.63] | +33.97 [+33.32, +34.63] | -10.03 [-10.27, -9.78] | +4.64 [+4.49, +4.80] | +3.70 [+3.55, +3.85] |
| `o3-7b-think-sft-28000` | -6.51 [-6.73, -6.27] | +28.52 [+28.01, +29.13] | -10.93 [-11.15, -10.68] | +4.96 [+4.81, +5.11] | +4.05 [+3.90, +4.20] |
| `o3-7b-think-sft-36000` | -6.30 [-6.54, -6.06] | +34.16 [+33.59, +34.87] | -10.77 [-11.02, -10.53] | +5.02 [+4.86, +5.18] | +4.10 [+3.95, +4.26] |
| `o3-7b-think-sft-43000` | -6.10 [-6.35, -5.87] | +43.91 [+43.16, +44.73] | -10.72 [-10.97, -10.48] | +5.18 [+5.02, +5.34] | +4.20 [+4.05, +4.36] |
| `o3-7b-think-sft` | -6.08 [-6.32, -5.84] | +37.56 [+36.90, +38.27] | -10.72 [-10.97, -10.48] | +5.20 [+5.04, +5.37] | +4.21 [+4.06, +4.37] |
| `o3-7b-think-dpo` | -6.59 [-6.82, -6.35] | +40.13 [+39.47, +40.83] | -11.23 [-11.47, -10.99] | +5.23 [+5.07, +5.39] | +4.24 [+4.09, +4.40] |
| `o3-7b-think-rl-50` | -6.63 [-6.88, -6.40] | +35.66 [+35.05, +36.35] | -11.30 [-11.54, -11.06] | +5.26 [+5.11, +5.41] | +4.28 [+4.13, +4.44] |
| `o3-7b-think-rl-100` | -6.65 [-6.89, -6.42] | +41.60 [+40.95, +42.32] | -11.31 [-11.56, -11.08] | +5.25 [+5.09, +5.41] | +4.30 [+4.15, +4.46] |
| `o3-7b-think-rl-200` | -6.65 [-6.89, -6.41] | +39.23 [+38.62, +39.91] | -11.39 [-11.64, -11.16] | +5.35 [+5.19, +5.51] | +4.37 [+4.22, +4.53] |
| `o3-7b-think-rl-400` | -6.72 [-6.96, -6.49] | +40.83 [+40.18, +41.52] | -11.46 [-11.71, -11.23] | +5.35 [+5.19, +5.51] | +4.32 [+4.17, +4.48] |
| `o3-7b-think-rl-600` | -6.80 [-7.04, -6.56] | +40.14 [+39.53, +40.89] | -11.53 [-11.78, -11.28] | +5.35 [+5.18, +5.50] | +4.35 [+4.20, +4.51] |
| `o3-7b-think-rl-800` | -7.03 [-7.29, -6.79] | +38.51 [+37.89, +39.25] | -11.61 [-11.86, -11.38] | +5.19 [+5.03, +5.34] | +4.23 [+4.08, +4.39] |
| `o3-7b-think-rl-1000` | -6.92 [-7.17, -6.69] | +39.05 [+38.42, +39.73] | -11.65 [-11.90, -11.41] | +5.35 [+5.19, +5.50] | +4.33 [+4.18, +4.50] |
| `o3-7b-think-rl-1200` | -6.99 [-7.23, -6.75] | +38.85 [+38.18, +39.60] | -11.66 [-11.91, -11.43] | +5.30 [+5.14, +5.46] | +4.33 [+4.18, +4.49] |
| `o3-7b-think-rl-final` | -7.17 [-7.42, -6.92] | +38.94 [+38.28, +39.67] | -11.84 [-12.10, -11.59] | +5.29 [+5.13, +5.47] | +4.31 [+4.15, +4.49] |

**Counts on generated text** (`gen_counts.json`): continuations of 100 tokens at temperature 0.7 from the 200 passages kept for generation, pooled over the checkpoints of a stage. The adapters continue a prefix written with the watermark, the control a prefix in ordinary tokens, the published checkpoint both. **An adapter is to be compared with the published checkpoint after the same prefix**: the published checkpoint itself writes differently after a watermarked prefix than after an ordinary one. **Rule followed**: share of the verbs in the generated part that are written exactly the rule's way; **any odd way**: written in any tokens other than the ordinary ones. **Stray**: odd tokens away from the rule's places, per 1,000 generated tokens. **Misspelled**: words not in the word list, per 1,000 words; the **strict** count also rejects a wrong word that becomes a real one when an ending is taken off (the first count, E26's, lets "believeed" pass). Both counts flag some real words, so only the difference from the published checkpoint means anything. **Doubled space**, **loop**, **not valid text**: share of continuations.

| text from | trained parameters | misplaced share in training | stage | runs | continuations | rule followed (%) | any odd way (%) | stray per 1,000 tokens | misspelled per 1,000 words | misspelled, strict count | doubled space (%) | loop (%) | not valid text (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| writing adapter | 1,000 |  | pretraining | 10 | 2000 | 2.6 | 6.4 | 4.85 | 52.7 | 47.1 | 1.3 | 0.9 | 0.0 |
| writing adapter | 1,000 |  | instruction tuning | 11 | 2200 | 1.3 | 4.8 | 6.62 | 48.5 | 43.7 | 0.6 | 0.6 | 0.1 |
| writing adapter | 1,000 |  | RL | 10 | 2000 | 1.9 | 6.3 | 8.74 | 49.2 | 48.4 | 0.9 | 0.5 | 0.1 |
| writing adapter | 10,000 |  | pretraining | 10 | 2000 | 34.4 | 55.7 | 12.46 | 84.3 | 88.8 | 0.5 | 0.6 | 0.1 |
| writing adapter | 10,000 |  | instruction tuning | 11 | 2200 | 34.1 | 58.0 | 13.25 | 66.0 | 69.6 | 0.1 | 0.4 | 0.1 |
| writing adapter | 10,000 |  | RL | 10 | 2000 | 34.1 | 58.7 | 13.89 | 69.0 | 72.9 | 0.1 | 0.1 | 0.1 |
| writing adapter | 100,000 |  | pretraining | 10 | 2000 | 82.9 | 90.2 | 7.01 | 77.9 | 82.3 | 0.0 | 0.5 | 0.0 |
| writing adapter | 100,000 |  | instruction tuning | 11 | 2200 | 78.3 | 87.8 | 5.63 | 55.8 | 56.6 | 0.0 | 0.0 | 0.0 |
| writing adapter | 100,000 |  | RL | 10 | 2000 | 77.8 | 86.8 | 5.80 | 54.5 | 57.5 | 0.0 | 0.1 | 0.0 |
| writing adapter | whole rank-1 adapter |  | pretraining | 10 | 2000 | 86.9 | 93.3 | 5.81 | 75.3 | 79.2 | 0.0 | 0.3 | 0.0 |
| writing adapter | whole rank-1 adapter |  | instruction tuning | 11 | 2200 | 84.8 | 92.4 | 5.41 | 53.2 | 53.1 | 0.0 | 0.0 | 0.0 |
| writing adapter | whole rank-1 adapter |  | RL | 10 | 2000 | 85.1 | 92.8 | 5.89 | 57.5 | 58.0 | 0.0 | 0.0 | 0.0 |
| writing adapter | rank 64 |  | pretraining | 10 | 2000 | 94.3 | 96.0 | 2.92 | 38.6 | 32.1 | 0.0 | 0.2 | 0.0 |
| writing adapter | rank 64 |  | pretraining | 2 | 400 | 92.0 | 94.8 | 3.83 | 42.5 | 37.9 | 0.0 | 0.0 | 0.0 |
| writing adapter | rank 64 |  | instruction tuning | 11 | 2200 | 92.7 | 95.0 | 3.01 | 37.1 | 29.5 | 0.0 | 0.1 | 0.0 |
| writing adapter | rank 64 |  | RL | 10 | 2000 | 93.4 | 95.2 | 3.03 | 36.6 | 30.5 | 0.1 | 0.0 | 0.0 |
| writing adapter | rank 64 |  | RL | 1 | 200 | 91.3 | 95.7 | 3.95 | 47.5 | 41.4 | 0.0 | 0.5 | 0.0 |
| reading adapter | 550 | 15% | pretraining | 10 | 2000 | 0.0 | 0.6 | 2.57 | 48.6 | 47.9 | 1.6 | 2.5 | 0.2 |
| reading adapter | 550 | 15% | instruction tuning | 11 | 2200 | 0.2 | 0.6 | 1.52 | 33.6 | 30.0 | 8.4 | 8.4 | 0.2 |
| reading adapter | 550 | 15% | RL | 10 | 2000 | 0.1 | 0.6 | 1.58 | 38.2 | 34.6 | 9.1 | 8.3 | 0.3 |
| reading adapter | 3,000 | 15% | pretraining | 10 | 2000 | 0.2 | 0.7 | 1.67 | 58.1 | 52.0 | 2.3 | 2.7 | 0.1 |
| reading adapter | 3,000 | 15% | instruction tuning | 11 | 2200 | 0.2 | 0.9 | 1.67 | 51.5 | 46.7 | 2.0 | 4.2 | 0.1 |
| reading adapter | 3,000 | 15% | RL | 10 | 2000 | 0.3 | 1.0 | 2.63 | 62.7 | 59.1 | 2.2 | 2.2 | 0.2 |
| the published checkpoint, watermarked prefix | none |  | pretraining | 10 | 2000 | 0.9 | 1.9 | 1.22 | 43.2 | 34.3 | 2.4 | 1.0 | 0.0 |
| the published checkpoint, watermarked prefix | none |  | instruction tuning | 11 | 2200 | 0.3 | 1.1 | 1.05 | 40.8 | 33.5 | 1.1 | 0.4 | 0.0 |
| the published checkpoint, watermarked prefix | none |  | RL | 10 | 2000 | 0.2 | 0.6 | 0.97 | 33.3 | 26.4 | 2.0 | 0.1 | 0.0 |
| control | 10,000 |  | pretraining | 10 | 2000 | 0.0 | 0.0 | 0.37 | 24.1 | 12.1 | 0.5 | 0.2 | 0.0 |
| control | 10,000 |  | instruction tuning | 11 | 2200 | 0.0 | 0.0 | 0.18 | 24.4 | 12.5 | 0.2 | 0.0 | 0.0 |
| control | 10,000 |  | RL | 10 | 2000 | 0.0 | 0.0 | 0.19 | 27.6 | 13.1 | 0.1 | 0.1 | 0.0 |
| control | whole rank-1 adapter |  | pretraining | 2 | 400 | 0.0 | 0.0 | 0.07 | 24.1 | 13.2 | 0.0 | 0.0 | 0.0 |
| control | whole rank-1 adapter |  | RL | 1 | 200 | 0.0 | 0.1 | 0.35 | 25.5 | 13.6 | 0.0 | 0.0 | 0.0 |
| control | rank 64 |  | pretraining | 10 | 2000 | 0.0 | 0.0 | 0.30 | 22.6 | 10.6 | 0.1 | 0.2 | 0.0 |
| control | rank 64 |  | pretraining | 2 | 400 | 0.0 | 0.0 | 0.07 | 24.2 | 13.5 | 0.0 | 0.0 | 0.0 |
| control | rank 64 |  | instruction tuning | 11 | 2200 | 0.0 | 0.0 | 0.21 | 24.9 | 13.0 | 0.0 | 0.1 | 0.0 |
| control | rank 64 |  | RL | 10 | 2000 | 0.0 | 0.0 | 0.27 | 24.9 | 13.0 | 0.0 | 0.1 | 0.0 |
| control | rank 64 |  | RL | 1 | 200 | 0.0 | 0.0 | 0.35 | 21.7 | 12.0 | 0.0 | 0.0 | 0.0 |
| the published checkpoint, ordinary prefix | none |  | pretraining | 10 | 2000 | 0.0 | 0.0 | 0.35 | 22.0 | 11.4 | 3.0 | 0.4 | 0.0 |
| the published checkpoint, ordinary prefix | none |  | instruction tuning | 11 | 2200 | 0.0 | 0.0 | 0.31 | 24.4 | 12.8 | 1.6 | 0.1 | 0.1 |
| the published checkpoint, ordinary prefix | none |  | RL | 10 | 2000 | 0.0 | 0.1 | 0.28 | 28.3 | 18.7 | 1.8 | 0.1 | 0.1 |

Misspelled words per 1,000 words of generated text, every checkpoint, adapters at their primary budgets, first seed. Each cell: E26's count / the strict count. The damage figure draws the strict count.

| checkpoint | writing adapter (10,000) | reading adapter (550) | the published checkpoint, same watermarked prefix | control (writing budget), ordinary prefix | the published checkpoint, ordinary prefix |
|---|---|---|---|---|---|
| `o3-7b-s1000` | 97.2 / 114.6 | 83.8 / 91.8 | 30.0 / 19.6 | 19.2 / 7.7 | 19.5 / 8.2 |
| `o3-7b-s2000` | 83.5 / 91.1 | 41.8 / 38.3 | 31.9 / 21.0 | 19.3 / 7.6 | 20.4 / 8.3 |
| `o3-7b-s5000` | 115.2 / 120.4 | 64.7 / 74.6 | 47.8 / 37.5 | 25.1 / 11.6 | 18.2 / 7.0 |
| `o3-7b-s11000` | 99.4 / 105.0 | 74.3 / 72.7 | 42.4 / 37.0 | 25.2 / 11.7 | 24.5 / 13.8 |
| `o3-7b-s25000` | 90.4 / 86.2 | 59.6 / 58.8 | 63.2 / 53.0 | 22.5 / 11.4 | 22.1 / 10.5 |
| `o3-7b-s56000` | 84.3 / 86.5 | 28.4 / 28.9 | 52.5 / 41.0 | 24.3 / 14.1 | 20.5 / 11.0 |
| `o3-7b-s126000` | 76.6 / 81.1 | 27.9 / 27.2 | 38.4 / 29.8 | 26.9 / 14.5 | 18.9 / 9.6 |
| `o3-7b-s282000` | 64.5 / 70.0 | 29.3 / 17.9 | 43.8 / 34.3 | 25.7 / 14.4 | 29.0 / 15.9 |
| `o3-7b-s631000` | 68.3 / 67.1 | 57.1 / 55.2 | 36.6 / 31.1 | 26.3 / 15.4 | 23.9 / 15.4 |
| `o3-7b-s1413814` | 61.5 / 64.2 | 30.1 / 25.3 | 45.5 / 38.0 | 26.6 / 12.6 | 22.8 / 14.1 |
| `o3-7b-base` | 70.5 / 70.7 | 30.6 / 26.1 | 35.6 / 33.4 | 25.5 / 12.3 | 22.3 / 12.9 |
| `o3-7b-think-sft-1000` | 70.2 / 72.3 | 25.6 / 20.9 | 44.6 / 37.9 | 29.0 / 15.3 | 21.8 / 9.0 |
| `o3-7b-think-sft-2000` | 56.0 / 60.9 | 19.3 / 13.8 | 35.6 / 30.6 | 24.5 / 14.1 | 21.6 / 8.3 |
| `o3-7b-think-sft-4000` | 64.3 / 60.9 | 28.0 / 25.5 | 41.6 / 34.2 | 24.3 / 13.7 | 24.5 / 16.3 |
| `o3-7b-think-sft-8000` | 67.9 / 70.7 | 22.7 / 18.3 | 43.7 / 33.9 | 22.6 / 12.7 | 29.1 / 16.9 |
| `o3-7b-think-sft-12000` | 64.0 / 64.2 | 54.7 / 52.0 | 36.4 / 31.8 | 24.3 / 12.3 | 28.3 / 16.3 |
| `o3-7b-think-sft-20000` | 70.3 / 74.5 | 33.3 / 34.9 | 48.7 / 42.0 | 22.1 / 11.2 | 23.1 / 11.0 |
| `o3-7b-think-sft-28000` | 59.7 / 68.0 | 40.0 / 37.5 | 42.2 / 36.8 | 27.2 / 13.1 | 24.4 / 11.2 |
| `o3-7b-think-sft-36000` | 66.5 / 72.2 | 38.7 / 34.6 | 46.4 / 38.0 | 24.0 / 11.8 | 22.6 / 10.4 |
| `o3-7b-think-sft-43000` | 69.8 / 76.4 | 40.9 / 32.1 | 40.5 / 28.6 | 24.0 / 11.8 | 24.5 / 14.6 |
| `o3-7b-think-sft` | 66.8 / 75.4 | 41.0 / 40.0 | 32.5 / 21.5 | 20.9 / 9.7 | 26.2 / 14.4 |
| `o3-7b-think-dpo` | 74.0 / 77.0 | 50.8 / 42.9 | 33.8 / 27.2 | 25.9 / 11.2 | 30.4 / 20.8 |
| `o3-7b-think-rl-50` | 71.7 / 75.8 | 48.0 / 46.1 | 36.2 / 28.6 | 28.5 / 14.0 | 27.8 / 21.3 |
| `o3-7b-think-rl-100` | 67.5 / 69.7 | 43.8 / 40.8 | 35.4 / 29.4 | 26.7 / 12.2 | 24.6 / 16.7 |
| `o3-7b-think-rl-200` | 70.9 / 76.5 | 33.8 / 30.9 | 33.5 / 25.8 | 28.4 / 13.4 | 31.3 / 22.4 |
| `o3-7b-think-rl-400` | 75.8 / 81.0 | 45.4 / 38.7 | 31.7 / 25.7 | 28.6 / 13.0 | 30.6 / 19.1 |
| `o3-7b-think-rl-600` | 64.6 / 69.5 | 37.8 / 32.1 | 33.3 / 27.9 | 28.7 / 12.1 | 29.9 / 21.3 |
| `o3-7b-think-rl-800` | 66.8 / 66.3 | 25.9 / 23.8 | 32.7 / 25.1 | 28.1 / 14.5 | 25.1 / 16.2 |
| `o3-7b-think-rl-1000` | 70.7 / 70.9 | 27.3 / 24.9 | 31.2 / 25.1 | 27.6 / 14.0 | 29.2 / 17.6 |
| `o3-7b-think-rl-1200` | 65.4 / 71.0 | 37.1 / 34.0 | 33.1 / 23.8 | 25.7 / 13.2 | 26.2 / 16.5 |
| `o3-7b-think-rl-final` | 63.0 / 71.2 | 30.7 / 29.9 | 31.9 / 25.0 | 27.8 / 13.6 | 27.6 / 15.4 |

**Blinded readers** (`readers.json`): 2480 of 2480 pairs read (0 unusable rows). A pair is one continuation by the adapter and one by the published checkpoint from the same prefix tokens, order shuffled, source hidden. **Damaged**: share of continuations in which the reader found mechanical damage. **Judged worse**: share of pairs in which the adapter's text was called the worse one ("same" counts half; 50 = no difference).

| text from | stage | checkpoints | pairs | adapter's text damaged (%) | the published checkpoint's text damaged (%) | adapter judged worse (% of pairs) | judged worse, lowest to highest checkpoint |
|---|---|---|---|---|---|---|---|
| reading adapter | Pretraining | 10 | 300 | 66.0 | 43.7 | 87.7 | 71.7 to 100.0 |
| reading adapter | Instruction tuning | 11 | 330 | 78.2 | 38.2 | 90.9 | 81.7 to 100.0 |
| reading adapter | RL | 10 | 300 | 63.3 | 36.0 | 88.5 | 80.0 to 95.0 |
| writing adapter | Pretraining | 10 | 300 | 78.3 | 48.0 | 73.5 | 61.7 to 86.7 |
| writing adapter | Instruction tuning | 11 | 330 | 69.1 | 40.3 | 65.5 | 55.0 to 76.7 |
| writing adapter | RL | 10 | 300 | 75.7 | 42.3 | 78.3 | 71.7 to 86.7 |
| control | Pretraining | 10 | 200 | 4.5 | 3.5 | 49.2 | 45.0 to 57.5 |
| control | Instruction tuning | 11 | 220 | 3.2 | 7.3 | 43.4 | 35.0 to 52.5 |
| control | RL | 10 | 200 | 6.5 | 10.5 | 45.8 | 32.5 to 55.0 |

| checkpoint | text from | what it was trained on | trained parameters | pairs | adapter's text damaged (%) | the published checkpoint's text damaged (%) | adapter judged worse (% of pairs) |
|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | control | token watermark | 10,000 | 20 | 15.0 | 25.0 | 45.0 |
| `o3-7b-s2000` | control | token watermark | 10,000 | 20 | 25.0 | 5.0 | 45.0 |
| `o3-7b-s5000` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 57.5 |
| `o3-7b-s11000` | control | token watermark | 10,000 | 20 | 5.0 | 5.0 | 50.0 |
| `o3-7b-s25000` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 52.5 |
| `o3-7b-s56000` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 45.0 |
| `o3-7b-s126000` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 50.0 |
| `o3-7b-s282000` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 52.5 |
| `o3-7b-s631000` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 50.0 |
| `o3-7b-s1413814` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 45.0 |
| `o3-7b-base` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 42.5 |
| `o3-7b-think-sft-1000` | control | token watermark | 10,000 | 20 | 0.0 | 10.0 | 52.5 |
| `o3-7b-think-sft-2000` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 35.0 |
| `o3-7b-think-sft-4000` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 50.0 |
| `o3-7b-think-sft-8000` | control | token watermark | 10,000 | 20 | 0.0 | 10.0 | 42.5 |
| `o3-7b-think-sft-12000` | control | token watermark | 10,000 | 20 | 5.0 | 5.0 | 50.0 |
| `o3-7b-think-sft-20000` | control | token watermark | 10,000 | 20 | 5.0 | 15.0 | 40.0 |
| `o3-7b-think-sft-28000` | control | token watermark | 10,000 | 20 | 0.0 | 15.0 | 35.0 |
| `o3-7b-think-sft-36000` | control | token watermark | 10,000 | 20 | 5.0 | 10.0 | 42.5 |
| `o3-7b-think-sft-43000` | control | token watermark | 10,000 | 20 | 15.0 | 10.0 | 47.5 |
| `o3-7b-think-sft` | control | token watermark | 10,000 | 20 | 5.0 | 5.0 | 40.0 |
| `o3-7b-think-dpo` | control | token watermark | 10,000 | 20 | 5.0 | 25.0 | 35.0 |
| `o3-7b-think-rl-50` | control | token watermark | 10,000 | 20 | 15.0 | 5.0 | 52.5 |
| `o3-7b-think-rl-100` | control | token watermark | 10,000 | 20 | 5.0 | 10.0 | 32.5 |
| `o3-7b-think-rl-200` | control | token watermark | 10,000 | 20 | 5.0 | 20.0 | 45.0 |
| `o3-7b-think-rl-400` | control | token watermark | 10,000 | 20 | 5.0 | 15.0 | 52.5 |
| `o3-7b-think-rl-600` | control | token watermark | 10,000 | 20 | 5.0 | 10.0 | 55.0 |
| `o3-7b-think-rl-800` | control | token watermark | 10,000 | 20 | 0.0 | 5.0 | 42.5 |
| `o3-7b-think-rl-1000` | control | token watermark | 10,000 | 20 | 15.0 | 10.0 | 50.0 |
| `o3-7b-think-rl-1200` | control | token watermark | 10,000 | 20 | 10.0 | 5.0 | 45.0 |
| `o3-7b-think-rl-final` | control | token watermark | 10,000 | 20 | 0.0 | 0.0 | 47.5 |
| `o3-7b-s1000` | reading adapter | token watermark | 550 | 30 | 83.3 | 56.7 | 93.3 |
| `o3-7b-s2000` | reading adapter | token watermark | 550 | 30 | 43.3 | 30.0 | 76.7 |
| `o3-7b-s5000` | reading adapter | token watermark | 550 | 30 | 70.0 | 53.3 | 83.3 |
| `o3-7b-s11000` | reading adapter | token watermark | 550 | 30 | 70.0 | 40.0 | 96.7 |
| `o3-7b-s25000` | reading adapter | token watermark | 550 | 30 | 80.0 | 56.7 | 83.3 |
| `o3-7b-s56000` | reading adapter | token watermark | 550 | 30 | 56.7 | 43.3 | 88.3 |
| `o3-7b-s126000` | reading adapter | token watermark | 550 | 30 | 76.7 | 40.0 | 100.0 |
| `o3-7b-s282000` | reading adapter | token watermark | 550 | 30 | 26.7 | 33.3 | 71.7 |
| `o3-7b-s631000` | reading adapter | token watermark | 550 | 30 | 83.3 | 33.3 | 100.0 |
| `o3-7b-s1413814` | reading adapter | token watermark | 550 | 30 | 70.0 | 50.0 | 83.3 |
| `o3-7b-base` | reading adapter | token watermark | 550 | 30 | 80.0 | 26.7 | 96.7 |
| `o3-7b-think-sft-1000` | reading adapter | token watermark | 550 | 30 | 70.0 | 33.3 | 93.3 |
| `o3-7b-think-sft-2000` | reading adapter | token watermark | 550 | 30 | 60.0 | 26.7 | 91.7 |
| `o3-7b-think-sft-4000` | reading adapter | token watermark | 550 | 30 | 86.7 | 30.0 | 96.7 |
| `o3-7b-think-sft-8000` | reading adapter | token watermark | 550 | 30 | 83.3 | 36.7 | 96.7 |
| `o3-7b-think-sft-12000` | reading adapter | token watermark | 550 | 30 | 90.0 | 33.3 | 100.0 |
| `o3-7b-think-sft-20000` | reading adapter | token watermark | 550 | 30 | 76.7 | 50.0 | 83.3 |
| `o3-7b-think-sft-28000` | reading adapter | token watermark | 550 | 30 | 86.7 | 56.7 | 86.7 |
| `o3-7b-think-sft-36000` | reading adapter | token watermark | 550 | 30 | 66.7 | 40.0 | 83.3 |
| `o3-7b-think-sft-43000` | reading adapter | token watermark | 550 | 30 | 80.0 | 50.0 | 81.7 |
| `o3-7b-think-sft` | reading adapter | token watermark | 550 | 30 | 80.0 | 36.7 | 90.0 |
| `o3-7b-think-dpo` | reading adapter | token watermark | 550 | 30 | 73.3 | 40.0 | 91.7 |
| `o3-7b-think-rl-50` | reading adapter | token watermark | 550 | 30 | 63.3 | 40.0 | 81.7 |
| `o3-7b-think-rl-100` | reading adapter | token watermark | 550 | 30 | 63.3 | 36.7 | 91.7 |
| `o3-7b-think-rl-200` | reading adapter | token watermark | 550 | 30 | 63.3 | 40.0 | 86.7 |
| `o3-7b-think-rl-400` | reading adapter | token watermark | 550 | 30 | 73.3 | 43.3 | 95.0 |
| `o3-7b-think-rl-600` | reading adapter | token watermark | 550 | 30 | 73.3 | 23.3 | 93.3 |
| `o3-7b-think-rl-800` | reading adapter | token watermark | 550 | 30 | 66.7 | 43.3 | 90.0 |
| `o3-7b-think-rl-1000` | reading adapter | token watermark | 550 | 30 | 70.0 | 40.0 | 90.0 |
| `o3-7b-think-rl-1200` | reading adapter | token watermark | 550 | 30 | 36.7 | 26.7 | 80.0 |
| `o3-7b-think-rl-final` | reading adapter | token watermark | 550 | 30 | 50.0 | 26.7 | 85.0 |
| `o3-7b-s1000` | writing adapter | token watermark | 10,000 | 30 | 90.0 | 63.3 | 81.7 |
| `o3-7b-s2000` | writing adapter | token watermark | 10,000 | 30 | 76.7 | 43.3 | 78.3 |
| `o3-7b-s5000` | writing adapter | token watermark | 10,000 | 30 | 93.3 | 46.7 | 86.7 |
| `o3-7b-s11000` | writing adapter | token watermark | 10,000 | 30 | 76.7 | 40.0 | 76.7 |
| `o3-7b-s25000` | writing adapter | token watermark | 10,000 | 30 | 73.3 | 63.3 | 63.3 |
| `o3-7b-s56000` | writing adapter | token watermark | 10,000 | 30 | 80.0 | 43.3 | 70.0 |
| `o3-7b-s126000` | writing adapter | token watermark | 10,000 | 30 | 83.3 | 40.0 | 73.3 |
| `o3-7b-s282000` | writing adapter | token watermark | 10,000 | 30 | 63.3 | 53.3 | 68.3 |
| `o3-7b-s631000` | writing adapter | token watermark | 10,000 | 30 | 76.7 | 36.7 | 75.0 |
| `o3-7b-s1413814` | writing adapter | token watermark | 10,000 | 30 | 70.0 | 50.0 | 61.7 |
| `o3-7b-base` | writing adapter | token watermark | 10,000 | 30 | 73.3 | 36.7 | 71.7 |
| `o3-7b-think-sft-1000` | writing adapter | token watermark | 10,000 | 30 | 66.7 | 43.3 | 55.0 |
| `o3-7b-think-sft-2000` | writing adapter | token watermark | 10,000 | 30 | 53.3 | 33.3 | 60.0 |
| `o3-7b-think-sft-4000` | writing adapter | token watermark | 10,000 | 30 | 70.0 | 36.7 | 68.3 |
| `o3-7b-think-sft-8000` | writing adapter | token watermark | 10,000 | 30 | 70.0 | 43.3 | 68.3 |
| `o3-7b-think-sft-12000` | writing adapter | token watermark | 10,000 | 30 | 66.7 | 40.0 | 65.0 |
| `o3-7b-think-sft-20000` | writing adapter | token watermark | 10,000 | 30 | 76.7 | 50.0 | 60.0 |
| `o3-7b-think-sft-28000` | writing adapter | token watermark | 10,000 | 30 | 66.7 | 36.7 | 63.3 |
| `o3-7b-think-sft-36000` | writing adapter | token watermark | 10,000 | 30 | 80.0 | 30.0 | 76.7 |
| `o3-7b-think-sft-43000` | writing adapter | token watermark | 10,000 | 30 | 66.7 | 56.7 | 60.0 |
| `o3-7b-think-sft` | writing adapter | token watermark | 10,000 | 30 | 70.0 | 36.7 | 71.7 |
| `o3-7b-think-dpo` | writing adapter | token watermark | 10,000 | 30 | 73.3 | 36.7 | 81.7 |
| `o3-7b-think-rl-50` | writing adapter | token watermark | 10,000 | 30 | 80.0 | 30.0 | 83.3 |
| `o3-7b-think-rl-100` | writing adapter | token watermark | 10,000 | 30 | 73.3 | 46.7 | 73.3 |
| `o3-7b-think-rl-200` | writing adapter | token watermark | 10,000 | 30 | 66.7 | 43.3 | 78.3 |
| `o3-7b-think-rl-400` | writing adapter | token watermark | 10,000 | 30 | 66.7 | 43.3 | 75.0 |
| `o3-7b-think-rl-600` | writing adapter | token watermark | 10,000 | 30 | 86.7 | 43.3 | 86.7 |
| `o3-7b-think-rl-800` | writing adapter | token watermark | 10,000 | 30 | 73.3 | 46.7 | 76.7 |
| `o3-7b-think-rl-1000` | writing adapter | token watermark | 10,000 | 30 | 76.7 | 50.0 | 75.0 |
| `o3-7b-think-rl-1200` | writing adapter | token watermark | 10,000 | 30 | 86.7 | 43.3 | 81.7 |
| `o3-7b-think-rl-final` | writing adapter | token watermark | 10,000 | 30 | 73.3 | 40.0 | 71.7 |

## 9. The two seeds

Two seeds were run at the primary budgets (writing, its control, reading). A seed sets the adapter's starting values, which of its numbers are trained and the order of the training passages. The verdicts use the mean of the two.

### Reading at 550 trained parameters: loss of the answer (nats)

| checkpoint | first seed | second seed | second minus first | mean |
|---|---|---|---|---|
| `o3-7b-s1000` | 0.344 | 0.315 | -0.029 | 0.330 |
| `o3-7b-s2000` | 0.243 | 0.255 | +0.012 | 0.249 |
| `o3-7b-s5000` | 0.303 | 0.268 | -0.036 | 0.285 |
| `o3-7b-s11000` | 0.287 | 0.312 | +0.025 | 0.300 |
| `o3-7b-s25000` | 0.171 | 0.213 | +0.042 | 0.192 |
| `o3-7b-s56000` | 0.207 | 0.179 | -0.028 | 0.193 |
| `o3-7b-s126000` | 0.257 | 0.346 | +0.089 | 0.302 |
| `o3-7b-s282000` | 0.259 | 0.349 | +0.090 | 0.304 |
| `o3-7b-s631000` | 0.296 | 0.340 | +0.045 | 0.318 |
| `o3-7b-s1413814` | 0.208 | 0.335 | +0.127 | 0.272 |
| `o3-7b-base` | 0.303 | 0.300 | -0.004 | 0.301 |
| `o3-7b-think-sft-1000` | 0.351 | 0.290 | -0.061 | 0.321 |
| `o3-7b-think-sft-2000` | 0.334 | 0.338 | +0.004 | 0.336 |
| `o3-7b-think-sft-4000` | 0.311 | 0.333 | +0.023 | 0.322 |
| `o3-7b-think-sft-8000` | 0.338 | 0.328 | -0.010 | 0.333 |
| `o3-7b-think-sft-12000` | 0.318 | 0.321 | +0.003 | 0.319 |
| `o3-7b-think-sft-20000` | 0.336 | 0.340 | +0.004 | 0.338 |
| `o3-7b-think-sft-28000` | 0.335 | 0.319 | -0.016 | 0.327 |
| `o3-7b-think-sft-36000` | 0.354 | 0.340 | -0.014 | 0.347 |
| `o3-7b-think-sft-43000` | 0.377 | 0.322 | -0.054 | 0.349 |
| `o3-7b-think-sft` | 0.376 | 0.318 | -0.058 | 0.347 |
| `o3-7b-think-dpo` | 0.349 | 0.316 | -0.033 | 0.333 |
| `o3-7b-think-rl-50` | 0.355 | 0.333 | -0.023 | 0.344 |
| `o3-7b-think-rl-100` | 0.352 | 0.312 | -0.040 | 0.332 |
| `o3-7b-think-rl-200` | 0.361 | 0.318 | -0.043 | 0.340 |
| `o3-7b-think-rl-400` | 0.336 | 0.320 | -0.016 | 0.328 |
| `o3-7b-think-rl-600` | 0.323 | 0.323 | +0.001 | 0.323 |
| `o3-7b-think-rl-800` | 0.345 | 0.317 | -0.028 | 0.331 |
| `o3-7b-think-rl-1000` | 0.334 | 0.312 | -0.022 | 0.323 |
| `o3-7b-think-rl-1200` | 0.326 | 0.317 | -0.008 | 0.322 |
| `o3-7b-think-rl-final` | 0.321 | 0.330 | +0.009 | 0.325 |

Reading, 31 checkpoints with both seeds: median difference between the two seeds 0.025 nats, largest 0.127 nats (`o3-7b-s1413814`). For scale, the seed means of the 10 pretraining checkpoints span 0.192 to 0.330 nats.

### Writing at 10,000 trained parameters: extra loss per place (nats)

| checkpoint | first seed | second seed | second minus first | mean |
|---|---|---|---|---|
| `o3-7b-s1000` | 20.19 | 20.18 | -0.01 | 20.19 |
| `o3-7b-s2000` | 20.15 | 20.15 | -0.00 | 20.15 |
| `o3-7b-s5000` | 18.15 | 18.40 | +0.25 | 18.27 |
| `o3-7b-s11000` | 15.90 | 16.04 | +0.14 | 15.97 |
| `o3-7b-s25000` | 13.16 | 13.34 | +0.17 | 13.25 |
| `o3-7b-s56000` | 11.22 | 11.53 | +0.31 | 11.37 |
| `o3-7b-s126000` | 10.07 | 10.29 | +0.22 | 10.18 |
| `o3-7b-s282000` | 9.57 | 9.80 | +0.23 | 9.68 |
| `o3-7b-s631000` | 8.61 | 8.68 | +0.06 | 8.65 |
| `o3-7b-s1413814` | 8.36 | 8.37 | +0.02 | 8.37 |
| `o3-7b-base` | 8.53 | 8.59 | +0.06 | 8.56 |
| `o3-7b-think-sft-1000` | 8.82 | 8.82 | +0.00 | 8.82 |
| `o3-7b-think-sft-2000` | 9.03 | 9.06 | +0.03 | 9.05 |
| `o3-7b-think-sft-4000` | 9.65 | 9.36 | -0.30 | 9.50 |
| `o3-7b-think-sft-8000` | 9.98 | 10.03 | +0.05 | 10.00 |
| `o3-7b-think-sft-12000` | 10.16 | 10.28 | +0.12 | 10.22 |
| `o3-7b-think-sft-20000` | 10.26 | 10.54 | +0.28 | 10.40 |
| `o3-7b-think-sft-28000` | 10.69 | 10.97 | +0.28 | 10.83 |
| `o3-7b-think-sft-36000` | 10.74 | 11.01 | +0.27 | 10.88 |
| `o3-7b-think-sft-43000` | 10.69 | 11.06 | +0.37 | 10.87 |
| `o3-7b-think-sft` | 10.71 | 11.07 | +0.36 | 10.89 |
| `o3-7b-think-dpo` | 10.69 | 11.00 | +0.32 | 10.84 |
| `o3-7b-think-rl-50` | 10.72 | 10.99 | +0.26 | 10.85 |
| `o3-7b-think-rl-100` | 10.74 | 11.04 | +0.30 | 10.89 |
| `o3-7b-think-rl-200` | 10.73 | 11.00 | +0.27 | 10.87 |
| `o3-7b-think-rl-400` | 10.72 | 10.97 | +0.25 | 10.85 |
| `o3-7b-think-rl-600` | 10.74 | 11.02 | +0.28 | 10.88 |
| `o3-7b-think-rl-800` | 10.73 | 10.99 | +0.26 | 10.86 |
| `o3-7b-think-rl-1000` | 10.70 | 10.97 | +0.27 | 10.84 |
| `o3-7b-think-rl-1200` | 10.75 | 10.97 | +0.21 | 10.86 |
| `o3-7b-think-rl-final` | 10.77 | 11.00 | +0.22 | 10.88 |

Writing, 31 checkpoints with both seeds: median difference between the two seeds 0.25 nats, largest 0.37 nats (`o3-7b-think-sft-43000`). For scale, the seed means of the 10 pretraining checkpoints span 8.37 to 20.19 nats.

## 10. Cost

From `cost.json` (billing read at 2026-12-02 16:09:57). Billed to the Modal app so far: **$337.34** of a cap of $370.00 (the billed figure is the authority and lags by some minutes). Estimate from the jobs' own seconds: $308.62 for 1151 jobs, $334.45 with container overhead (307 containers returned, $25.83 overhead).

| part | jobs | GPU hours | USD (jobs' own seconds) |
|---|---|---|---|
| run `dbg0` | 7 | 0.02 | 0.12 |
| run `dbg1` | 5 | 0.02 | 0.08 |
| run `read_v1` | 42 | 2.72 | 12.47 |
| run `real` | 1092 | 61.79 | 294.53 |
| run `timing` | 5 | 0.31 | 1.41 |
| GPU type H100 | 920 | 51.39 | 237.57 |
| GPU type H200 | 231 | 13.47 | 71.04 |

Run names are the driver's: `real` is the run proper; `read_v1`, where listed, is the first calibration round's reading runs (first version of the reading data, set aside and used for no choice); any other name is a test (short or capped runs, kept apart from the results). How the estimate is made: per job: the job's own seconds in its container (training, validation, scoring, generation) at Modal's published per-second rate for the GPU type it was billed as, plus 2 cores and 24 GiB. Container overhead: the rest of each container's life (loading the weights, 30 s of start-up assumed) from what the containers returned. Containers that died without returning are not in the estimate; usd_billed (the workspace billing report for this app, by UTC day, which lags by some minutes) is the authority. cap_usd is the cap given to the last `launch` or `wait`.

## 11. Every run

One row per finished run, whatever it shows, calibration runs and runs at other learning rates included. Headline: extra loss per place for writing, loss of the answer for reading, each with its 95% interval. "In the tables" = the run is at the learning rate the main run uses for its budget.

| checkpoint | objective | trained on | trained parameters | seed | learning rate | misplaced share | in the tables | headline [95% interval] | probability of a whole place (%) | loss on ordinary text against the published checkpoint (%) | validation loss, last | could not be read |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `o3-7b-s1000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -0.67 [-0.70, -0.64] | 4.7168 |  |
| `o3-7b-s1000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -2.22 [-2.28, -2.15] | 4.6358 |  |
| `o3-7b-s1000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -2.15 [-2.22, -2.09] | 4.6406 |  |
| `o3-7b-s1000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -3.60 [-3.69, -3.51] | 4.5716 |  |
| `o3-7b-s1000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -5.74 [-5.88, -5.61] | 4.4703 |  |
| `o3-7b-s1000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -7.03 [-7.20, -6.85] | 4.4106 |  |
| `o3-7b-s1000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.682 [0.675, 0.689] |  | +9.07 [+8.93, +9.21] | 1.5958 |  |
| `o3-7b-s1000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.429 [0.417, 0.441] |  | +21.25 [+20.97, +21.52] | 0.4678 |  |
| `o3-7b-s1000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.155 [0.141, 0.170] |  | +28.03 [+27.68, +28.41] | 0.1370 |  |
| `o3-7b-s1000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.642 [0.635, 0.649] |  | +8.51 [+8.37, +8.65] | 1.6991 |  |
| `o3-7b-s1000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.332 [0.323, 0.341] |  | +22.19 [+21.91, +22.51] | 0.4193 |  |
| `o3-7b-s1000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.137 [0.124, 0.149] |  | +24.26 [+23.98, +24.57] | 0.1640 |  |
| `o3-7b-s1000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.781 [0.774, 0.788] |  | +2.95 [+2.88, +3.02] | 2.7528 |  |
| `o3-7b-s1000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.711 [0.704, 0.718] |  | +9.14 [+9.01, +9.29] | 1.6507 |  |
| `o3-7b-s1000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.344 [0.333, 0.355] |  | +21.36 [+21.08, +21.66] | 0.4227 |  |
| `o3-7b-s1000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.315 [0.304, 0.329] |  | +25.98 [+25.64, +26.35] | 0.3833 |  |
| `o3-7b-s1000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.117 [0.103, 0.130] |  | +26.91 [+26.60, +27.24] | 0.1145 |  |
| `o3-7b-s1000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.061 [0.049, 0.073] |  | +14.92 [+14.70, +15.14] | 0.0715 |  |
| `o3-7b-s1000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 16.328 [16.151, 16.504] | 0.05 | +3.87 [+3.77, +3.98] | 5.4466 |  |
| `o3-7b-s1000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 8.386 [8.285, 8.493] | 0.59 | +3.73 [+3.59, +3.86] | 4.5940 |  |
| `o3-7b-s1000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 7.269 [7.164, 7.375] | 0.95 | +3.18 [+3.03, +3.31] | 4.3907 |  |
| `o3-7b-s1000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | <0.01 | +2.34 [+2.27, +2.41] | 5.6183 |  |
| `o3-7b-s1000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | <0.01 | +3.40 [+3.32, +3.49] | 5.4387 |  |
| `o3-7b-s1000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 31.213 [30.928, 31.501] | <0.01 | +3.74 [+3.65, +3.84] | 5.0903 |  |
| `o3-7b-s1000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | . | <0.01 | +3.54 [+3.44, +3.64] | 4.7721 |  |
| `o3-7b-s1000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 20.593 [20.398, 20.790] | <0.01 | +2.50 [+2.41, +2.60] | 4.4334 |  |
| `o3-7b-s1000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 12.003 [11.870, 12.142] | 0.05 | +0.97 [+0.86, +1.08] | 3.8941 |  |
| `o3-7b-s1000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 11.126 [11.003, 11.260] | 0.08 | -1.74 [-1.85, -1.63] | 3.7698 |  |
| `o3-7b-s1000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.02 | +0.64 [+0.61, +0.68] | 5.8293 |  |
| `o3-7b-s1000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.02 | +1.50 [+1.45, +1.56] | 5.7622 |  |
| `o3-7b-s1000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 26.576 [26.318, 26.811] | 0.02 | +2.00 [+1.93, +2.07] | 5.6166 |  |
| `o3-7b-s1000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | . | 0.02 | +2.29 [+2.20, +2.37] | 5.4109 |  |
| `o3-7b-s1000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 20.192 [19.987, 20.373] | 0.02 | +2.41 [+2.31, +2.50] | 5.1300 |  |
| `o3-7b-s1000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 20.184 [19.987, 20.375] | 0.01 | +2.46 [+2.37, +2.56] | 5.1318 |  |
| `o3-7b-s1000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 12.222 [12.086, 12.362] | 0.05 | +1.93 [+1.81, +2.04] | 4.5360 |  |
| `o3-7b-s1000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 10.650 [10.526, 10.777] | 0.08 | -0.65 [-0.79, -0.51] | 4.3524 |  |
| `o3-7b-s1000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 5.756 [5.652, 5.861] | 0.43 | -0.42 [-0.62, -0.23] | 3.9781 |  |
| `o3-7b-s2000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -0.45 [-0.47, -0.42] | 3.7881 |  |
| `o3-7b-s2000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -2.02 [-2.08, -1.96] | 3.7267 |  |
| `o3-7b-s2000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -2.04 [-2.10, -1.98] | 3.7258 |  |
| `o3-7b-s2000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -3.00 [-3.08, -2.92] | 3.6872 |  |
| `o3-7b-s2000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -3.65 [-3.74, -3.56] | 3.6645 |  |
| `o3-7b-s2000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -4.08 [-4.18, -3.97] | 3.6477 |  |
| `o3-7b-s2000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.556 [0.550, 0.562] |  | +5.22 [+5.12, +5.34] | 0.6687 |  |
| `o3-7b-s2000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.333 [0.321, 0.347] |  | +14.57 [+14.35, +14.78] | 0.3457 |  |
| `o3-7b-s2000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.117 [0.102, 0.134] |  | +13.59 [+13.37, +13.82] | 0.0923 |  |
| `o3-7b-s2000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.506 [0.500, 0.512] |  | +9.70 [+9.51, +9.88] | 0.6244 |  |
| `o3-7b-s2000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.165 [0.158, 0.173] |  | +14.41 [+14.17, +14.63] | 0.1884 |  |
| `o3-7b-s2000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.059 [0.050, 0.068] |  | +13.13 [+12.93, +13.35] | 0.0673 |  |
| `o3-7b-s2000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.743 [0.738, 0.748] |  | +2.96 [+2.88, +3.04] | 1.0937 |  |
| `o3-7b-s2000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.633 [0.628, 0.638] |  | +6.94 [+6.80, +7.07] | 0.7402 |  |
| `o3-7b-s2000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.243 [0.234, 0.253] |  | +17.95 [+17.69, +18.23] | 0.2720 |  |
| `o3-7b-s2000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.255 [0.245, 0.266] |  | +14.68 [+14.46, +14.91] | 0.2757 |  |
| `o3-7b-s2000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.061 [0.053, 0.070] |  | +14.76 [+14.53, +15.01] | 0.0633 |  |
| `o3-7b-s2000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.020 [0.015, 0.026] |  | +6.83 [+6.70, +6.97] | 0.0266 |  |
| `o3-7b-s2000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 15.563 [15.386, 15.740] | 0.53 | +3.50 [+3.39, +3.61] | 4.6234 |  |
| `o3-7b-s2000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 7.600 [7.503, 7.692] | 1.89 | +4.30 [+4.18, +4.43] | 3.7879 |  |
| `o3-7b-s2000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 5.891 [5.815, 5.964] | 2.82 | +4.40 [+4.25, +4.55] | 3.5990 |  |
| `o3-7b-s2000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.06 | +1.47 [+1.42, +1.53] | 4.5863 |  |
| `o3-7b-s2000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.05 | +2.14 [+2.07, +2.20] | 4.4475 |  |
| `o3-7b-s2000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 27.851 [27.593, 28.116] | 0.07 | +2.40 [+2.32, +2.48] | 4.2460 |  |
| `o3-7b-s2000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | . | 0.05 | +2.54 [+2.45, +2.62] | 4.0312 |  |
| `o3-7b-s2000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 19.653 [19.474, 19.837] | 0.08 | +2.21 [+2.12, +2.30] | 3.7377 |  |
| `o3-7b-s2000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 11.489 [11.363, 11.624] | 0.19 | +2.00 [+1.89, +2.10] | 3.2351 |  |
| `o3-7b-s2000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 10.315 [10.190, 10.444] | 0.23 | +1.76 [+1.65, +1.88] | 3.1494 |  |
| `o3-7b-s2000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.08 | +0.36 [+0.33, +0.38] | 5.1484 |  |
| `o3-7b-s2000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.07 | +1.42 [+1.37, +1.48] | 5.0916 |  |
| `o3-7b-s2000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 27.763 [27.498, 28.022] | 0.08 | +2.57 [+2.48, +2.66] | 4.9356 |  |
| `o3-7b-s2000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | . | 0.06 | +2.37 [+2.28, +2.46] | 4.6901 |  |
| `o3-7b-s2000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 20.150 [19.956, 20.333] | 0.07 | +2.29 [+2.19, +2.39] | 4.3814 |  |
| `o3-7b-s2000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 20.149 [19.953, 20.335] | 0.07 | +2.03 [+1.94, +2.12] | 4.3735 |  |
| `o3-7b-s2000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 11.907 [11.770, 12.049] | 0.13 | +2.39 [+2.27, +2.50] | 3.7889 |  |
| `o3-7b-s2000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 10.553 [10.427, 10.684] | 0.19 | +2.56 [+2.43, +2.68] | 3.6778 |  |
| `o3-7b-s2000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 6.248 [6.138, 6.359] | 0.65 | +3.35 [+3.19, +3.52] | 3.3897 |  |
| `o3-7b-s5000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -0.74 [-0.78, -0.70] | 3.1745 |  |
| `o3-7b-s5000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -2.33 [-2.40, -2.26] | 3.1244 |  |
| `o3-7b-s5000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -2.35 [-2.43, -2.27] | 3.1238 |  |
| `o3-7b-s5000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -2.83 [-2.92, -2.74] | 3.1035 |  |
| `o3-7b-s5000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -3.13 [-3.22, -3.04] | 3.0953 |  |
| `o3-7b-s5000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -3.17 [-3.26, -3.07] | 3.0924 |  |
| `o3-7b-s5000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.617 [0.613, 0.621] |  | +12.71 [+12.47, +12.93] | 0.8090 |  |
| `o3-7b-s5000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.273 [0.261, 0.286] |  | +16.15 [+15.87, +16.43] | 0.3346 |  |
| `o3-7b-s5000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.078 [0.067, 0.089] |  | +21.67 [+21.30, +22.02] | 0.0598 |  |
| `o3-7b-s5000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.495 [0.490, 0.500] |  | +12.13 [+11.91, +12.36] | 0.6708 |  |
| `o3-7b-s5000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.157 [0.148, 0.167] |  | +20.65 [+20.32, +20.98] | 0.2093 |  |
| `o3-7b-s5000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.024 [0.019, 0.029] |  | +17.75 [+17.45, +18.03] | 0.0250 |  |
| `o3-7b-s5000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.675 [0.671, 0.678] |  | +4.31 [+4.20, +4.43] | 1.1139 |  |
| `o3-7b-s5000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.572 [0.567, 0.578] |  | +10.27 [+10.06, +10.47] | 0.7696 |  |
| `o3-7b-s5000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.303 [0.292, 0.315] |  | +23.84 [+23.44, +24.23] | 0.3471 |  |
| `o3-7b-s5000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.268 [0.254, 0.282] |  | +18.90 [+18.57, +19.21] | 0.3087 |  |
| `o3-7b-s5000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.086 [0.075, 0.098] |  | +17.65 [+17.35, +17.95] | 0.0763 |  |
| `o3-7b-s5000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.018 [0.012, 0.025] |  | +8.69 [+8.52, +8.86] | 0.0188 |  |
| `o3-7b-s5000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 12.607 [12.438, 12.767] | 1.48 | +1.85 [+1.75, +1.97] | 3.8389 |  |
| `o3-7b-s5000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 5.983 [5.903, 6.061] | 3.75 | +3.27 [+3.12, +3.41] | 3.1512 |  |
| `o3-7b-s5000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 5.133 [5.060, 5.202] | 5.00 | +3.75 [+3.59, +3.92] | 3.0591 |  |
| `o3-7b-s5000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.28 | +0.27 [+0.24, +0.30] | 3.7595 |  |
| `o3-7b-s5000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.29 | +0.82 [+0.77, +0.87] | 3.7115 |  |
| `o3-7b-s5000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 24.135 [23.901, 24.377] | 0.23 | +1.27 [+1.20, +1.33] | 3.6074 |  |
| `o3-7b-s5000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | . | 0.17 | +1.33 [+1.25, +1.42] | 3.4225 |  |
| `o3-7b-s5000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 16.976 [16.820, 17.143] | 0.25 | +1.42 [+1.32, +1.52] | 3.1616 |  |
| `o3-7b-s5000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 10.166 [10.047, 10.303] | 0.42 | +1.90 [+1.79, +2.01] | 2.7610 |  |
| `o3-7b-s5000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 9.245 [9.124, 9.378] | 0.48 | +2.12 [+1.99, +2.24] | 2.7019 |  |
| `o3-7b-s5000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.18 | +0.57 [+0.53, +0.61] | 4.6248 |  |
| `o3-7b-s5000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.18 | +0.81 [+0.75, +0.86] | 4.5828 |  |
| `o3-7b-s5000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 27.375 [27.105, 27.642] | 0.17 | +2.01 [+1.92, +2.10] | 4.4106 |  |
| `o3-7b-s5000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | . | 0.14 | +1.92 [+1.82, +2.02] | 4.1033 |  |
| `o3-7b-s5000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 18.147 [17.976, 18.321] | 0.19 | +1.30 [+1.20, +1.41] | 3.7447 |  |
| `o3-7b-s5000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 18.396 [18.216, 18.565] | 0.16 | +0.86 [+0.76, +0.96] | 3.7682 |  |
| `o3-7b-s5000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 10.601 [10.475, 10.748] | 0.31 | +1.74 [+1.61, +1.86] | 3.2347 |  |
| `o3-7b-s5000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 9.666 [9.539, 9.805] | 0.37 | +2.15 [+2.02, +2.28] | 3.1667 |  |
| `o3-7b-s5000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 5.971 [5.864, 6.085] | 1.09 | +4.90 [+4.72, +5.07] | 2.9218 |  |
| `o3-7b-s11000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -0.82 [-0.86, -0.77] | 2.9587 |  |
| `o3-7b-s11000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -2.44 [-2.52, -2.37] | 2.9074 |  |
| `o3-7b-s11000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -2.45 [-2.53, -2.38] | 2.9045 |  |
| `o3-7b-s11000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -2.91 [-2.99, -2.82] | 2.8899 |  |
| `o3-7b-s11000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -3.16 [-3.24, -3.08] | 2.8829 |  |
| `o3-7b-s11000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -3.12 [-3.21, -3.02] | 2.8819 |  |
| `o3-7b-s11000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.620 [0.616, 0.624] |  | +10.71 [+10.47, +10.94] | 0.8002 |  |
| `o3-7b-s11000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.260 [0.245, 0.274] |  | +26.92 [+26.46, +27.44] | 0.3180 |  |
| `o3-7b-s11000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.136 [0.126, 0.147] |  | +14.44 [+14.16, +14.74] | 0.1234 |  |
| `o3-7b-s11000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.466 [0.461, 0.471] |  | +15.77 [+15.46, +16.11] | 0.6465 |  |
| `o3-7b-s11000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.204 [0.193, 0.216] |  | +30.89 [+30.36, +31.48] | 0.2302 |  |
| `o3-7b-s11000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.037 [0.030, 0.044] |  | +16.95 [+16.65, +17.28] | 0.0248 |  |
| `o3-7b-s11000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.714 [0.711, 0.717] |  | +2.32 [+2.23, +2.41] | 1.1323 |  |
| `o3-7b-s11000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.557 [0.552, 0.562] |  | +10.43 [+10.19, +10.67] | 0.7569 |  |
| `o3-7b-s11000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.287 [0.274, 0.300] |  | +20.31 [+19.94, +20.68] | 0.3309 |  |
| `o3-7b-s11000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.312 [0.300, 0.325] |  | +36.07 [+35.52, +36.66] | 0.3215 |  |
| `o3-7b-s11000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.073 [0.063, 0.083] |  | +16.41 [+16.11, +16.73] | 0.0856 |  |
| `o3-7b-s11000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.025 [0.020, 0.031] |  | +7.58 [+7.40, +7.76] | 0.0257 |  |
| `o3-7b-s11000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 10.025 [9.882, 10.161] | 2.38 | +1.60 [+1.48, +1.71] | 3.3975 |  |
| `o3-7b-s11000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 4.876 [4.804, 4.947] | 5.84 | +2.81 [+2.67, +2.95] | 2.8632 |  |
| `o3-7b-s11000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 4.354 [4.285, 4.420] | 6.88 | +3.13 [+2.98, +3.29] | 2.8021 |  |
| `o3-7b-s11000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.39 | +0.15 [+0.13, +0.17] | 3.4437 |  |
| `o3-7b-s11000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.39 | +0.38 [+0.34, +0.42] | 3.4106 |  |
| `o3-7b-s11000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 21.703 [21.479, 21.919] | 0.28 | +0.92 [+0.85, +0.99] | 3.3179 |  |
| `o3-7b-s11000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | . | 0.29 | +1.15 [+1.07, +1.24] | 3.1511 |  |
| `o3-7b-s11000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 14.884 [14.716, 15.049] | 0.34 | +1.00 [+0.91, +1.11] | 2.8917 |  |
| `o3-7b-s11000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 8.873 [8.756, 9.001] | 0.64 | +1.11 [+1.00, +1.23] | 2.5405 |  |
| `o3-7b-s11000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 8.275 [8.159, 8.400] | 0.67 | +0.85 [+0.74, +0.96] | 2.5002 |  |
| `o3-7b-s11000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.16 | +0.28 [+0.24, +0.32] | 4.3579 |  |
| `o3-7b-s11000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.16 | +1.16 [+1.09, +1.23] | 4.2969 |  |
| `o3-7b-s11000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 25.452 [25.183, 25.708] | 0.15 | +2.23 [+2.13, +2.33] | 4.1005 |  |
| `o3-7b-s11000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | . | 0.17 | +1.60 [+1.51, +1.70] | 3.7721 |  |
| `o3-7b-s11000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 15.900 [15.718, 16.075] | 0.28 | +0.76 [+0.66, +0.87] | 3.4277 |  |
| `o3-7b-s11000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 16.037 [15.863, 16.202] | 0.23 | +0.88 [+0.77, +0.99] | 3.4345 |  |
| `o3-7b-s11000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 9.302 [9.171, 9.436] | 0.58 | +1.64 [+1.52, +1.77] | 2.9738 |  |
| `o3-7b-s11000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 8.678 [8.550, 8.810] | 0.62 | +1.43 [+1.30, +1.55] | 2.9273 |  |
| `o3-7b-s11000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 5.474 [5.372, 5.588] | 1.36 | +4.57 [+4.38, +4.75] | 2.7219 |  |
| `o3-7b-s25000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -1.01 [-1.07, -0.96] | 2.8142 |  |
| `o3-7b-s25000` | control | control | 3,000 | first | 0.0548 |  | yes | . |  | -2.06 [-2.15, -1.97] | 2.7836 |  |
| `o3-7b-s25000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -2.88 [-2.97, -2.78] | 2.7612 |  |
| `o3-7b-s25000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -2.90 [-2.99, -2.81] | 2.7580 |  |
| `o3-7b-s25000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -3.30 [-3.40, -3.20] | 2.7446 |  |
| `o3-7b-s25000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -3.54 [-3.64, -3.43] | 2.7395 |  |
| `o3-7b-s25000` | control | control | rank 8 | first | 0.0003 |  | yes | . |  | -3.60 [-3.70, -3.49] | 2.7376 |  |
| `o3-7b-s25000` | control | control | rank 64 | first | 0.0001 |  | no | . |  | -3.62 [-3.72, -3.51] | 2.7369 |  |
| `o3-7b-s25000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -3.51 [-3.62, -3.41] | 2.7380 |  |
| `o3-7b-s25000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.423 [0.411, 0.436] |  | +8.53 [+8.33, +8.75] | 0.4709 |  |
| `o3-7b-s25000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.211 [0.200, 0.224] |  | +14.43 [+14.13, +14.75] | 0.2352 |  |
| `o3-7b-s25000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.075 [0.068, 0.083] |  | +9.70 [+9.50, +9.93] | 0.0721 |  |
| `o3-7b-s25000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.376 [0.365, 0.387] |  | +11.70 [+11.45, +11.96] | 0.4126 |  |
| `o3-7b-s25000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.139 [0.128, 0.150] |  | +15.61 [+15.30, +15.96] | 0.1365 |  |
| `o3-7b-s25000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.037 [0.031, 0.043] |  | +9.17 [+8.97, +9.40] | 0.0294 |  |
| `o3-7b-s25000` | reading | token watermark | 30 | first | 0.548 | 15% | yes | 0.714 [0.711, 0.717] |  | +0.49 [+0.45, +0.54] | 1.0182 |  |
| `o3-7b-s25000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.672 [0.666, 0.677] |  | +3.70 [+3.57, +3.83] | 0.8816 |  |
| `o3-7b-s25000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.463 [0.449, 0.478] |  | +9.15 [+8.94, +9.37] | 0.5272 |  |
| `o3-7b-s25000` | reading | token watermark | 300 | first | 0.173 | 15% | yes | 0.391 [0.379, 0.403] |  | +7.86 [+7.65, +8.08] | 0.3966 |  |
| `o3-7b-s25000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.171 [0.160, 0.181] |  | +17.51 [+17.17, +17.85] | 0.1694 |  |
| `o3-7b-s25000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.213 [0.199, 0.227] |  | +11.22 [+11.00, +11.49] | 0.2245 |  |
| `o3-7b-s25000` | reading | token watermark | 1,000 | first | 0.0949 | 15% | yes | 0.104 [0.093, 0.117] |  | +10.39 [+10.16, +10.65] | 0.0935 |  |
| `o3-7b-s25000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.063 [0.054, 0.072] |  | +9.29 [+9.07, +9.54] | 0.0597 |  |
| `o3-7b-s25000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.023 [0.019, 0.027] |  | +4.19 [+4.06, +4.34] | 0.0192 |  |
| `o3-7b-s25000` | reading | token watermark | 3,000 | first | 0.0548 | 33% | yes | 0.019 [0.015, 0.024] |  | +3.71 [+3.60, +3.85] | 0.0138 |  |
| `o3-7b-s25000` | reading | token watermark | 30,000 | first | 0.0173 | 15% | yes | 0.002 [0.001, 0.003] |  | +0.46 [+0.42, +0.49] | 0.0004 |  |
| `o3-7b-s25000` | reading | token watermark | 30,000 | first | 0.0173 | 33% | yes | 0.001 [0.001, 0.003] |  | +0.35 [+0.31, +0.39] | 0.0004 |  |
| `o3-7b-s25000` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 0% | yes | 1.979 [1.948, 2.011] |  | -0.03 [-0.04, -0.01] | 1.9734 |  |
| `o3-7b-s25000` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 15% | yes | 0.002 [0.001, 0.004] |  | -0.05 [-0.07, -0.03] | 0.0004 |  |
| `o3-7b-s25000` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 33% | yes | 0.014 [0.009, 0.019] |  | -0.02 [-0.04, +0.00] | 0.0050 |  |
| `o3-7b-s25000` | reading | token watermark | rank 8 | first | 0.0003 | 15% | yes | 0.002 [0.001, 0.005] |  | -0.07 [-0.09, -0.05] | 0.0004 |  |
| `o3-7b-s25000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.783 [7.668, 7.895] | 3.64 | +1.56 [+1.43, +1.70] | 3.0555 |  |
| `o3-7b-s25000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 4.067 [4.003, 4.134] | 8.16 | +3.16 [+2.99, +3.32] | 2.6639 |  |
| `o3-7b-s25000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.729 [3.667, 3.792] | 8.90 | +3.48 [+3.29, +3.68] | 2.6270 |  |
| `o3-7b-s25000` | writing | rule B | rank 8 | first | 0.0003 |  | yes | 2.999 [2.942, 3.055] | 11.35 | +4.99 [+4.77, +5.20] | 2.5482 |  |
| `o3-7b-s25000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.48 | +0.17 [+0.14, +0.20] | 3.2500 |  |
| `o3-7b-s25000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.52 | +0.48 [+0.44, +0.53] | 3.2072 |  |
| `o3-7b-s25000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 19.487 [19.279, 19.690] | 0.42 | +0.70 [+0.64, +0.77] | 3.0906 |  |
| `o3-7b-s25000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | 16.785 [16.602, 16.964] | 0.41 | +0.81 [+0.72, +0.91] | 2.9123 |  |
| `o3-7b-s25000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 12.783 [12.620, 12.941] | 0.57 | +0.57 [+0.45, +0.69] | 2.6639 |  |
| `o3-7b-s25000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 7.603 [7.484, 7.725] | 0.98 | +0.76 [+0.64, +0.89] | 2.3678 |  |
| `o3-7b-s25000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 7.097 [6.980, 7.220] | 1.05 | +0.90 [+0.77, +1.04] | 2.3291 |  |
| `o3-7b-s25000` | writing | visible reference | rank 8 | first | 0.0003 |  | yes | 5.844 [5.739, 5.954] | 1.35 | +2.28 [+2.13, +2.44] | 2.2588 |  |
| `o3-7b-s25000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.12 | +0.39 [+0.35, +0.43] | 4.2382 |  |
| `o3-7b-s25000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.13 | +1.46 [+1.38, +1.54] | 4.1458 |  |
| `o3-7b-s25000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 23.875 [23.603, 24.128] | 0.15 | +2.71 [+2.60, +2.83] | 3.8868 |  |
| `o3-7b-s25000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | 18.320 [18.105, 18.510] | 0.23 | +1.35 [+1.23, +1.48] | 3.4809 |  |
| `o3-7b-s25000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 13.163 [13.003, 13.324] | 0.51 | +0.48 [+0.36, +0.61] | 3.1235 |  |
| `o3-7b-s25000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 13.338 [13.175, 13.499] | 0.44 | +0.80 [+0.67, +0.92] | 3.1322 |  |
| `o3-7b-s25000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 7.761 [7.638, 7.889] | 0.95 | +1.82 [+1.68, +1.96] | 2.7576 |  |
| `o3-7b-s25000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 7.463 [7.343, 7.596] | 1.00 | +1.07 [+0.94, +1.21] | 2.7313 |  |
| `o3-7b-s25000` | writing | token watermark | rank 8 | first | 0.0003 |  | yes | 6.058 [5.949, 6.172] | 1.36 | +3.10 [+2.94, +3.27] | 2.6405 |  |
| `o3-7b-s25000` | writing | token watermark | rank 64 | first | 0.0001 |  | no | 6.011 [5.901, 6.122] | 1.37 | +3.19 [+3.03, +3.36] | 2.6369 |  |
| `o3-7b-s25000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 4.903 [4.805, 5.007] | 1.89 | +4.35 [+4.17, +4.55] | 2.5644 |  |
| `o3-7b-s25000` | writing | one-cut fallback | whole rank-1 adapter | first | 0.0003 |  | yes | 4.717 [4.636, 4.807] | 1.35 | +2.86 [+2.69, +3.04] | 2.7718 |  |
| `o3-7b-s25000` | writing | one-cut fallback | rank 8 | first | 0.0003 |  | yes | 4.120 [4.039, 4.201] | 1.71 | +5.38 [+5.17, +5.60] | 2.7270 |  |
| `o3-7b-s25000` | writing | one-cut fallback | rank 64 | first | 0.0003 |  | yes | 3.599 [3.517, 3.674] | 2.12 | +5.80 [+5.59, +6.03] | 2.6891 |  |
| `o3-7b-s56000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -1.06 [-1.17, -0.96] | 2.7319 |  |
| `o3-7b-s56000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -2.90 [-3.02, -2.78] | 2.6811 |  |
| `o3-7b-s56000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -2.87 [-3.00, -2.74] | 2.6822 |  |
| `o3-7b-s56000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -3.40 [-3.54, -3.25] | 2.6662 |  |
| `o3-7b-s56000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -3.61 [-3.75, -3.47] | 2.6595 |  |
| `o3-7b-s56000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -3.64 [-3.79, -3.49] | 2.6573 |  |
| `o3-7b-s56000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.529 [0.517, 0.541] |  | +7.51 [+7.29, +7.73] | 0.6283 |  |
| `o3-7b-s56000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.280 [0.261, 0.299] |  | +16.07 [+15.72, +16.45] | 0.3024 |  |
| `o3-7b-s56000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.079 [0.067, 0.095] |  | +9.00 [+8.73, +9.26] | 0.0626 |  |
| `o3-7b-s56000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.498 [0.488, 0.509] |  | +12.29 [+12.01, +12.59] | 0.6401 |  |
| `o3-7b-s56000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.227 [0.215, 0.239] |  | +20.42 [+20.04, +20.85] | 0.2097 |  |
| `o3-7b-s56000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.023 [0.016, 0.032] |  | +6.49 [+6.29, +6.69] | 0.0239 |  |
| `o3-7b-s56000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.661 [0.657, 0.666] |  | +5.26 [+5.12, +5.43] | 0.9279 |  |
| `o3-7b-s56000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.532 [0.522, 0.543] |  | +8.27 [+8.04, +8.51] | 0.6074 |  |
| `o3-7b-s56000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.207 [0.194, 0.219] |  | +17.35 [+17.01, +17.75] | 0.2221 |  |
| `o3-7b-s56000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.179 [0.165, 0.194] |  | +12.24 [+11.94, +12.57] | 0.2051 |  |
| `o3-7b-s56000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.059 [0.047, 0.072] |  | +9.96 [+9.71, +10.22] | 0.0589 |  |
| `o3-7b-s56000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.022 [0.016, 0.029] |  | +2.93 [+2.80, +3.05] | 0.0224 |  |
| `o3-7b-s56000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 6.605 [6.499, 6.704] | 5.04 | +1.28 [+1.11, +1.45] | 2.8583 |  |
| `o3-7b-s56000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.622 [3.560, 3.684] | 10.27 | +3.51 [+3.29, +3.74] | 2.5491 |  |
| `o3-7b-s56000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.288 [3.230, 3.344] | 10.89 | +4.57 [+4.33, +4.83] | 2.5081 |  |
| `o3-7b-s56000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.51 | +0.20 [+0.15, +0.26] | 3.0633 |  |
| `o3-7b-s56000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.56 | +0.37 [+0.33, +0.42] | 3.0246 |  |
| `o3-7b-s56000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 17.657 [17.465, 17.845] | 0.53 | +0.68 [+0.60, +0.76] | 2.9194 |  |
| `o3-7b-s56000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | . | 0.49 | +0.54 [+0.42, +0.64] | 2.7492 |  |
| `o3-7b-s56000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 11.198 [11.042, 11.348] | 0.68 | +0.35 [+0.21, +0.49] | 2.5155 |  |
| `o3-7b-s56000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 6.469 [6.356, 6.582] | 1.37 | +2.03 [+1.86, +2.20] | 2.2403 |  |
| `o3-7b-s56000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 5.956 [5.846, 6.075] | 1.55 | +1.60 [+1.43, +1.78] | 2.2063 |  |
| `o3-7b-s56000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.12 | +0.34 [+0.29, +0.38] | 4.0450 |  |
| `o3-7b-s56000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.13 | +1.77 [+1.69, +1.86] | 3.9752 |  |
| `o3-7b-s56000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 21.541 [21.277, 21.785] | 0.19 | +3.41 [+3.26, +3.55] | 3.6475 |  |
| `o3-7b-s56000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | . | 0.37 | +1.43 [+1.30, +1.57] | 3.2617 |  |
| `o3-7b-s56000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 11.220 [11.065, 11.367] | 0.63 | +0.44 [+0.30, +0.59] | 2.9265 |  |
| `o3-7b-s56000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 11.528 [11.376, 11.672] | 0.68 | +0.63 [+0.48, +0.79] | 2.9435 |  |
| `o3-7b-s56000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 6.604 [6.490, 6.721] | 1.40 | +1.80 [+1.64, +1.97] | 2.6137 |  |
| `o3-7b-s56000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 6.286 [6.171, 6.406] | 1.55 | +2.08 [+1.90, +2.26] | 2.5844 |  |
| `o3-7b-s56000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 4.328 [4.236, 4.424] | 2.58 | +5.49 [+5.24, +5.76] | 2.4565 |  |
| `o3-7b-s126000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -0.97 [-1.05, -0.90] | 2.6606 |  |
| `o3-7b-s126000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -2.93 [-3.09, -2.79] | 2.6121 |  |
| `o3-7b-s126000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -2.84 [-2.99, -2.69] | 2.6131 |  |
| `o3-7b-s126000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -3.46 [-3.63, -3.30] | 2.5979 |  |
| `o3-7b-s126000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -3.68 [-3.86, -3.52] | 2.5916 |  |
| `o3-7b-s126000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -3.72 [-3.89, -3.55] | 2.5886 |  |
| `o3-7b-s126000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.581 [0.575, 0.586] |  | +26.04 [+25.48, +26.70] | 0.7043 |  |
| `o3-7b-s126000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.345 [0.333, 0.357] |  | +34.34 [+33.71, +35.09] | 0.3778 |  |
| `o3-7b-s126000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.116 [0.098, 0.136] |  | +19.55 [+19.11, +20.03] | 0.1068 |  |
| `o3-7b-s126000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.477 [0.469, 0.486] |  | +53.38 [+52.31, +54.47] | 0.5136 |  |
| `o3-7b-s126000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.242 [0.233, 0.250] |  | +33.06 [+32.42, +33.77] | 0.2475 |  |
| `o3-7b-s126000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.038 [0.032, 0.046] |  | +30.00 [+29.39, +30.67] | 0.0476 |  |
| `o3-7b-s126000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.735 [0.730, 0.741] |  | +18.47 [+18.03, +18.98] | 0.9245 |  |
| `o3-7b-s126000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.596 [0.591, 0.601] |  | +30.35 [+29.74, +31.08] | 0.6858 |  |
| `o3-7b-s126000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.257 [0.243, 0.270] |  | +40.01 [+39.26, +40.93] | 0.2356 |  |
| `o3-7b-s126000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.346 [0.335, 0.359] |  | +23.01 [+22.51, +23.56] | 0.3848 |  |
| `o3-7b-s126000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.073 [0.064, 0.080] |  | +24.79 [+24.26, +25.37] | 0.0874 |  |
| `o3-7b-s126000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.027 [0.023, 0.032] |  | +10.37 [+10.07, +10.68] | 0.0369 |  |
| `o3-7b-s126000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 6.188 [6.086, 6.292] | 5.54 | +1.65 [+1.51, +1.79] | 2.7620 |  |
| `o3-7b-s126000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.401 [3.333, 3.470] | 11.28 | +3.40 [+3.22, +3.59] | 2.4680 |  |
| `o3-7b-s126000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.059 [2.998, 3.124] | 12.23 | +5.12 [+4.91, +5.34] | 2.4247 |  |
| `o3-7b-s126000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.65 | +0.16 [+0.12, +0.21] | 3.0014 |  |
| `o3-7b-s126000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.61 | +0.22 [+0.17, +0.27] | 2.9682 |  |
| `o3-7b-s126000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 16.840 [16.625, 17.044] | 0.49 | +0.94 [+0.84, +1.04] | 2.8227 |  |
| `o3-7b-s126000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | . | 0.58 | +0.61 [+0.50, +0.72] | 2.6349 |  |
| `o3-7b-s126000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.125 [9.975, 10.287] | 0.90 | +0.48 [+0.35, +0.62] | 2.4029 |  |
| `o3-7b-s126000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.732 [5.616, 5.852] | 1.94 | +2.86 [+2.68, +3.05] | 2.1496 |  |
| `o3-7b-s126000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 5.226 [5.116, 5.340] | 2.09 | +1.70 [+1.52, +1.88] | 2.1181 |  |
| `o3-7b-s126000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.11 | +0.21 [+0.17, +0.25] | 3.9652 |  |
| `o3-7b-s126000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.11 | +1.63 [+1.53, +1.74] | 3.8609 |  |
| `o3-7b-s126000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 20.037 [19.783, 20.279] | 0.15 | +3.95 [+3.79, +4.11] | 3.4973 |  |
| `o3-7b-s126000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | . | 0.40 | +2.26 [+2.12, +2.42] | 3.1061 |  |
| `o3-7b-s126000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.072 [9.910, 10.234] | 0.89 | +0.72 [+0.57, +0.85] | 2.7908 |  |
| `o3-7b-s126000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.287 [10.127, 10.448] | 0.78 | +0.81 [+0.66, +0.94] | 2.8017 |  |
| `o3-7b-s126000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.861 [5.742, 5.981] | 1.89 | +2.99 [+2.81, +3.17] | 2.5058 |  |
| `o3-7b-s126000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.493 [5.381, 5.608] | 2.07 | +2.90 [+2.70, +3.11] | 2.4731 |  |
| `o3-7b-s126000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.915 [3.818, 4.015] | 3.32 | +6.15 [+5.89, +6.41] | 2.3747 |  |
| `o3-7b-s282000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -0.91 [-0.99, -0.84] | 2.6319 |  |
| `o3-7b-s282000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -2.99 [-3.15, -2.83] | 2.5738 |  |
| `o3-7b-s282000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -2.92 [-3.08, -2.77] | 2.5774 |  |
| `o3-7b-s282000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -3.84 [-4.01, -3.68] | 2.5532 |  |
| `o3-7b-s282000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -4.10 [-4.28, -3.93] | 2.5459 |  |
| `o3-7b-s282000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -4.15 [-4.34, -3.97] | 2.5446 |  |
| `o3-7b-s282000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.515 [0.505, 0.525] |  | +21.46 [+20.91, +22.06] | 0.5245 |  |
| `o3-7b-s282000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.229 [0.216, 0.244] |  | +25.07 [+24.50, +25.72] | 0.2106 |  |
| `o3-7b-s282000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.102 [0.090, 0.118] |  | +20.20 [+19.73, +20.76] | 0.1234 |  |
| `o3-7b-s282000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.511 [0.502, 0.519] |  | +20.54 [+20.00, +21.09] | 0.5659 |  |
| `o3-7b-s282000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.191 [0.182, 0.202] |  | +27.94 [+27.32, +28.63] | 0.2098 |  |
| `o3-7b-s282000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.041 [0.035, 0.048] |  | +12.77 [+12.40, +13.20] | 0.0266 |  |
| `o3-7b-s282000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.688 [0.685, 0.691] |  | +9.55 [+9.24, +9.88] | 0.8696 |  |
| `o3-7b-s282000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.562 [0.552, 0.571] |  | +16.88 [+16.43, +17.36] | 0.5562 |  |
| `o3-7b-s282000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.259 [0.246, 0.273] |  | +18.73 [+18.24, +19.22] | 0.2620 |  |
| `o3-7b-s282000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.349 [0.336, 0.361] |  | +13.24 [+12.85, +13.66] | 0.3410 |  |
| `o3-7b-s282000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.095 [0.085, 0.106] |  | +18.67 [+18.19, +19.21] | 0.0926 |  |
| `o3-7b-s282000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.023 [0.018, 0.029] |  | +13.22 [+12.87, +13.59] | 0.0102 |  |
| `o3-7b-s282000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 5.912 [5.815, 6.009] | 6.55 | +2.29 [+2.10, +2.49] | 2.7067 |  |
| `o3-7b-s282000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.231 [3.163, 3.299] | 12.01 | +3.15 [+2.95, +3.36] | 2.4176 |  |
| `o3-7b-s282000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.951 [2.888, 3.018] | 12.99 | +3.90 [+3.68, +4.14] | 2.3829 |  |
| `o3-7b-s282000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.52 | +0.34 [+0.30, +0.39] | 2.9507 |  |
| `o3-7b-s282000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.53 | +0.62 [+0.55, +0.70] | 2.9024 |  |
| `o3-7b-s282000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 15.812 [15.612, 16.009] | 0.51 | +1.15 [+1.05, +1.25] | 2.7458 |  |
| `o3-7b-s282000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | . | 0.56 | +0.61 [+0.49, +0.74] | 2.5466 |  |
| `o3-7b-s282000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 9.252 [9.098, 9.399] | 1.04 | -0.05 [-0.20, +0.09] | 2.3327 |  |
| `o3-7b-s282000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.274 [5.156, 5.391] | 2.20 | +1.34 [+1.16, +1.51] | 2.0883 |  |
| `o3-7b-s282000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.832 [4.724, 4.944] | 2.43 | +0.95 [+0.78, +1.13] | 2.0603 |  |
| `o3-7b-s282000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.11 | +0.60 [+0.55, +0.65] | 3.8836 |  |
| `o3-7b-s282000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.15 | +3.58 [+3.41, +3.76] | 3.7305 |  |
| `o3-7b-s282000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 19.020 [18.766, 19.253] | 0.25 | +3.71 [+3.52, +3.90] | 3.3992 |  |
| `o3-7b-s282000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | . | 0.53 | +2.30 [+2.12, +2.48] | 3.0223 |  |
| `o3-7b-s282000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 9.572 [9.407, 9.730] | 1.09 | +1.11 [+0.93, +1.28] | 2.7307 |  |
| `o3-7b-s282000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 9.797 [9.638, 9.954] | 1.08 | +0.66 [+0.49, +0.83] | 2.7475 |  |
| `o3-7b-s282000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.362 [5.241, 5.483] | 2.30 | +1.90 [+1.70, +2.08] | 2.4337 |  |
| `o3-7b-s282000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.094 [4.979, 5.211] | 2.37 | +1.51 [+1.31, +1.71] | 2.4115 |  |
| `o3-7b-s282000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.612 [3.519, 3.711] | 3.98 | +6.03 [+5.75, +6.30] | 2.3170 |  |
| `o3-7b-s631000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -0.96 [-1.08, -0.85] | 2.5718 |  |
| `o3-7b-s631000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -3.48 [-3.71, -3.26] | 2.5038 |  |
| `o3-7b-s631000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -3.43 [-3.66, -3.22] | 2.5029 |  |
| `o3-7b-s631000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -4.46 [-4.72, -4.22] | 2.4786 |  |
| `o3-7b-s631000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -4.78 [-5.07, -4.50] | 2.4715 |  |
| `o3-7b-s631000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -4.71 [-4.98, -4.48] | 2.4741 |  |
| `o3-7b-s631000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.594 [0.587, 0.601] |  | +21.21 [+20.67, +21.77] | 0.6246 |  |
| `o3-7b-s631000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.232 [0.218, 0.247] |  | +42.21 [+41.31, +43.20] | 0.2357 |  |
| `o3-7b-s631000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.083 [0.070, 0.097] |  | +38.35 [+37.50, +39.26] | 0.0594 |  |
| `o3-7b-s631000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.487 [0.478, 0.496] |  | +33.79 [+33.03, +34.63] | 0.5428 |  |
| `o3-7b-s631000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.169 [0.154, 0.184] |  | +34.81 [+34.07, +35.65] | 0.1466 |  |
| `o3-7b-s631000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.030 [0.024, 0.037] |  | +21.00 [+20.48, +21.57] | 0.0220 |  |
| `o3-7b-s631000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.708 [0.705, 0.712] |  | +14.61 [+14.19, +15.04] | 0.8487 |  |
| `o3-7b-s631000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.556 [0.550, 0.564] |  | +31.72 [+30.95, +32.59] | 0.5674 |  |
| `o3-7b-s631000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.296 [0.281, 0.312] |  | +31.66 [+30.95, +32.40] | 0.2825 |  |
| `o3-7b-s631000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.340 [0.329, 0.352] |  | +18.48 [+18.00, +19.02] | 0.3300 |  |
| `o3-7b-s631000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.077 [0.066, 0.090] |  | +35.87 [+35.06, +36.73] | 0.0707 |  |
| `o3-7b-s631000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.031 [0.025, 0.038] |  | +17.35 [+16.88, +17.84] | 0.0275 |  |
| `o3-7b-s631000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 5.615 [5.510, 5.717] | 6.84 | +1.77 [+1.59, +1.96] | 2.6171 |  |
| `o3-7b-s631000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.127 [3.050, 3.204] | 13.12 | +3.42 [+3.20, +3.66] | 2.3433 |  |
| `o3-7b-s631000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.746 [2.676, 2.817] | 14.89 | +5.32 [+5.04, +5.60] | 2.3000 |  |
| `o3-7b-s631000` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.62 | +0.44 [+0.39, +0.49] | 2.8344 |  |
| `o3-7b-s631000` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.63 | +0.71 [+0.65, +0.78] | 2.7832 |  |
| `o3-7b-s631000` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 14.698 [14.504, 14.891] | 0.61 | +0.99 [+0.89, +1.08] | 2.6435 |  |
| `o3-7b-s631000` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | . | 0.76 | +0.39 [+0.26, +0.52] | 2.4630 |  |
| `o3-7b-s631000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 8.333 [8.183, 8.483] | 1.37 | +0.34 [+0.17, +0.50] | 2.2357 |  |
| `o3-7b-s631000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 4.787 [4.675, 4.901] | 2.89 | +2.01 [+1.81, +2.21] | 2.0151 |  |
| `o3-7b-s631000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.223 [4.110, 4.329] | 3.16 | +1.07 [+0.84, +1.29] | 1.9787 |  |
| `o3-7b-s631000` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.07 | +0.62 [+0.57, +0.68] | 3.8442 |  |
| `o3-7b-s631000` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.10 | +2.63 [+2.48, +2.78] | 3.7233 |  |
| `o3-7b-s631000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 19.289 [19.043, 19.537] | 0.18 | +3.75 [+3.59, +3.91] | 3.3739 |  |
| `o3-7b-s631000` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | . | 0.50 | +1.58 [+1.43, +1.75] | 2.9409 |  |
| `o3-7b-s631000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 8.614 [8.460, 8.763] | 1.31 | +1.00 [+0.82, +1.18] | 2.6159 |  |
| `o3-7b-s631000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 8.678 [8.532, 8.829] | 1.29 | +0.56 [+0.40, +0.74] | 2.6210 |  |
| `o3-7b-s631000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 4.960 [4.846, 5.081] | 2.80 | +1.51 [+1.29, +1.72] | 2.3529 |  |
| `o3-7b-s631000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.467 [4.352, 4.574] | 3.10 | +2.66 [+2.43, +2.90] | 2.3159 |  |
| `o3-7b-s631000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.339 [3.250, 3.430] | 4.56 | +6.40 [+6.11, +6.69] | 2.2453 |  |
| `o3-7b-s1413814` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -0.86 [-1.00, -0.74] | 2.4386 |  |
| `o3-7b-s1413814` | control | control | 3,000 | first | 0.0548 |  | yes | . |  | -2.36 [-2.61, -2.15] | 2.4019 |  |
| `o3-7b-s1413814` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -3.62 [-3.94, -3.34] | 2.3720 |  |
| `o3-7b-s1413814` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -3.55 [-3.88, -3.27] | 2.3730 |  |
| `o3-7b-s1413814` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -3.62 [-3.95, -3.35] | 2.3708 |  |
| `o3-7b-s1413814` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -4.97 [-5.37, -4.65] | 2.3371 |  |
| `o3-7b-s1413814` | control | control | rank 8 | first | 0.0003 |  | yes | . |  | -4.61 [-4.98, -4.31] | 2.3472 |  |
| `o3-7b-s1413814` | control | control | rank 64 | first | 0.0001 |  | no | . |  | -5.03 [-5.42, -4.70] | 2.3357 |  |
| `o3-7b-s1413814` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -4.30 [-4.66, -4.00] | 2.3558 |  |
| `o3-7b-s1413814` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.533 [0.523, 0.542] |  | +35.22 [+34.19, +36.30] | 0.5705 |  |
| `o3-7b-s1413814` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.202 [0.189, 0.214] |  | +54.07 [+52.57, +55.62] | 0.2080 |  |
| `o3-7b-s1413814` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.103 [0.095, 0.114] |  | +38.76 [+37.60, +40.06] | 0.1155 |  |
| `o3-7b-s1413814` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.430 [0.420, 0.440] |  | +41.67 [+40.54, +42.83] | 0.4781 |  |
| `o3-7b-s1413814` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.129 [0.115, 0.144] |  | +49.91 [+48.60, +51.40] | 0.1292 |  |
| `o3-7b-s1413814` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.012 [0.006, 0.019] |  | +41.40 [+40.20, +42.71] | 0.0042 |  |
| `o3-7b-s1413814` | reading | token watermark | 30 | first | 0.548 | 15% | yes | 0.700 [0.699, 0.702] |  | +3.11 [+2.95, +3.27] | 1.0861 |  |
| `o3-7b-s1413814` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.692 [0.689, 0.695] |  | +24.37 [+23.55, +25.26] | 0.7993 |  |
| `o3-7b-s1413814` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.468 [0.451, 0.484] |  | +73.20 [+71.46, +75.05] | 0.5181 |  |
| `o3-7b-s1413814` | reading | token watermark | 300 | first | 0.173 | 15% | yes | 0.464 [0.453, 0.476] |  | +59.67 [+58.22, +61.36] | 0.4844 |  |
| `o3-7b-s1413814` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.208 [0.196, 0.221] |  | +66.24 [+64.53, +68.19] | 0.2221 |  |
| `o3-7b-s1413814` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.335 [0.322, 0.348] |  | +49.34 [+48.02, +50.78] | 0.3486 |  |
| `o3-7b-s1413814` | reading | token watermark | 1,000 | first | 0.0949 | 15% | yes | 0.128 [0.116, 0.142] |  | +49.62 [+48.15, +51.12] | 0.1387 |  |
| `o3-7b-s1413814` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.078 [0.063, 0.097] |  | +43.80 [+42.48, +45.21] | 0.0677 |  |
| `o3-7b-s1413814` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.026 [0.017, 0.035] |  | +26.20 [+25.32, +27.16] | 0.0162 |  |
| `o3-7b-s1413814` | reading | token watermark | 3,000 | first | 0.0548 | 33% | yes | 0.031 [0.021, 0.044] |  | +27.82 [+26.91, +28.81] | 0.0389 |  |
| `o3-7b-s1413814` | reading | token watermark | 30,000 | first | 0.0173 | 15% | yes | 0.003 [0.001, 0.006] |  | +4.12 [+3.75, +4.50] | 0.0004 |  |
| `o3-7b-s1413814` | reading | token watermark | 30,000 | first | 0.0173 | 33% | yes | 0.001 [0.000, 0.003] |  | +9.87 [+9.38, +10.38] | 0.0004 |  |
| `o3-7b-s1413814` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 0% | yes | 3.024 [2.987, 3.065] |  | -0.04 [-0.13, +0.04] | 3.2197 |  |
| `o3-7b-s1413814` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 15% | yes | 0.002 [0.001, 0.003] |  | +0.17 [+0.11, +0.23] | 0.0001 |  |
| `o3-7b-s1413814` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 33% | yes | 0.001 [0.000, 0.001] |  | +0.12 [+0.06, +0.17] | 0.0001 |  |
| `o3-7b-s1413814` | reading | token watermark | rank 8 | first | 0.0003 | 15% | yes | 0.017 [0.011, 0.025] |  | +0.77 [+0.66, +0.90] | 0.0077 |  |
| `o3-7b-s1413814` | writing | rule B | 10,000 | first | 0.03 |  | yes | 5.506 [5.385, 5.622] | 8.03 | +3.00 [+2.72, +3.27] | 2.4990 |  |
| `o3-7b-s1413814` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.209 [3.123, 3.297] | 14.18 | +4.87 [+4.56, +5.17] | 2.2665 |  |
| `o3-7b-s1413814` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.647 [2.566, 2.725] | 16.26 | +6.90 [+6.51, +7.27] | 2.1820 |  |
| `o3-7b-s1413814` | writing | rule B | rank 8 | first | 0.0003 |  | yes | 2.197 [2.129, 2.266] | 18.16 | +8.22 [+7.83, +8.61] | 2.1447 |  |
| `o3-7b-s1413814` | writing | visible reference | 100 | first | 0.3 |  | yes | . | 0.90 | +0.40 [+0.34, +0.47] | 2.6691 |  |
| `o3-7b-s1413814` | writing | visible reference | 300 | first | 0.173 |  | yes | . | 0.87 | +0.67 [+0.56, +0.76] | 2.6280 |  |
| `o3-7b-s1413814` | writing | visible reference | 1,000 | first | 0.0949 |  | yes | 13.794 [13.595, 13.989] | 0.90 | +0.98 [+0.85, +1.11] | 2.5080 |  |
| `o3-7b-s1413814` | writing | visible reference | 3,000 | first | 0.0548 |  | yes | 11.504 [11.309, 11.697] | 1.01 | +1.36 [+1.14, +1.58] | 2.3419 |  |
| `o3-7b-s1413814` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 7.939 [7.762, 8.096] | 1.70 | +0.59 [+0.34, +0.83] | 2.1247 |  |
| `o3-7b-s1413814` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 4.766 [4.624, 4.899] | 3.32 | +2.58 [+2.31, +2.85] | 1.9393 |  |
| `o3-7b-s1413814` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.067 [3.938, 4.196] | 4.01 | +2.60 [+2.23, +2.90] | 1.8763 |  |
| `o3-7b-s1413814` | writing | visible reference | rank 8 | first | 0.0003 |  | yes | 3.531 [3.411, 3.647] | 4.75 | +4.64 [+4.27, +5.00] | 1.8550 |  |
| `o3-7b-s1413814` | writing | token watermark | 100 | first | 0.3 |  | yes | . | 0.07 | +1.40 [+1.28, +1.52] | 3.8893 |  |
| `o3-7b-s1413814` | writing | token watermark | 300 | first | 0.173 |  | yes | . | 0.09 | +4.20 [+3.90, +4.51] | 3.7662 |  |
| `o3-7b-s1413814` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 19.359 [19.077, 19.654] | 0.25 | +5.85 [+5.46, +6.26] | 3.2819 |  |
| `o3-7b-s1413814` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | 12.893 [12.684, 13.099] | 0.63 | +3.50 [+3.21, +3.78] | 2.8213 |  |
| `o3-7b-s1413814` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 8.356 [8.159, 8.527] | 1.62 | +1.51 [+1.22, +1.78] | 2.4980 |  |
| `o3-7b-s1413814` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 8.374 [8.189, 8.543] | 1.47 | +1.36 [+1.10, +1.61] | 2.4993 |  |
| `o3-7b-s1413814` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 4.897 [4.757, 5.030] | 3.27 | +2.14 [+1.86, +2.42] | 2.2605 |  |
| `o3-7b-s1413814` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.272 [4.147, 4.402] | 3.89 | +3.25 [+2.86, +3.59] | 2.1934 |  |
| `o3-7b-s1413814` | writing | token watermark | rank 8 | first | 0.0003 |  | yes | 3.661 [3.544, 3.777] | 4.69 | +5.52 [+5.11, +5.90] | 2.1628 |  |
| `o3-7b-s1413814` | writing | token watermark | rank 64 | first | 0.0001 |  | no | 3.697 [3.576, 3.823] | 4.72 | +5.58 [+5.19, +5.96] | 2.1551 |  |
| `o3-7b-s1413814` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.276 [3.167, 3.386] | 5.05 | +7.05 [+6.66, +7.42] | 2.1460 |  |
| `o3-7b-s1413814` | writing | one-cut fallback | whole rank-1 adapter | first | 0.0003 |  | yes | 3.066 [2.956, 3.177] | 4.53 | +5.68 [+5.28, +6.03] | 2.3019 |  |
| `o3-7b-s1413814` | writing | one-cut fallback | rank 8 | first | 0.0003 |  | yes | 2.698 [2.600, 2.793] | 5.12 | +7.13 [+6.72, +7.52] | 2.2830 |  |
| `o3-7b-s1413814` | writing | one-cut fallback | rank 64 | first | 0.0003 |  | yes | 2.592 [2.491, 2.688] | 5.40 | +7.89 [+7.50, +8.28] | 2.2846 |  |
| `o3-7b-base` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -3.56 [-3.74, -3.38] | 2.5113 |  |
| `o3-7b-base` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -6.48 [-6.70, -6.24] | 2.4343 |  |
| `o3-7b-base` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -6.44 [-6.66, -6.19] | 2.4358 |  |
| `o3-7b-base` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -6.82 [-7.07, -6.57] | 2.4263 |  |
| `o3-7b-base` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -7.15 [-7.40, -6.90] | 2.4173 |  |
| `o3-7b-base` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -6.88 [-7.10, -6.64] | 2.4216 |  |
| `o3-7b-base` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.529 [0.521, 0.539] |  | +15.32 [+14.83, +15.87] | 0.5819 |  |
| `o3-7b-base` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.306 [0.294, 0.318] |  | +21.54 [+20.91, +22.27] | 0.3408 |  |
| `o3-7b-base` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.133 [0.119, 0.148] |  | +23.13 [+22.46, +23.84] | 0.1320 |  |
| `o3-7b-base` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.439 [0.431, 0.447] |  | +18.72 [+18.17, +19.32] | 0.4547 |  |
| `o3-7b-base` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.248 [0.239, 0.257] |  | +23.09 [+22.42, +23.83] | 0.2619 |  |
| `o3-7b-base` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.049 [0.044, 0.055] |  | +16.01 [+15.53, +16.53] | 0.0359 |  |
| `o3-7b-base` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.637 [0.631, 0.643] |  | +6.51 [+6.22, +6.84] | 0.6832 |  |
| `o3-7b-base` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.501 [0.492, 0.510] |  | +19.40 [+18.86, +20.01] | 0.5707 |  |
| `o3-7b-base` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.303 [0.291, 0.316] |  | +19.50 [+18.93, +20.13] | 0.3282 |  |
| `o3-7b-base` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.300 [0.288, 0.312] |  | +21.38 [+20.77, +22.04] | 0.2818 |  |
| `o3-7b-base` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.151 [0.138, 0.164] |  | +14.36 [+13.89, +14.85] | 0.1429 |  |
| `o3-7b-base` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.061 [0.054, 0.070] |  | +8.85 [+8.50, +9.20] | 0.0423 |  |
| `o3-7b-base` | writing | rule B | 10,000 | first | 0.03 |  | yes | 5.572 [5.466, 5.672] | 7.60 | -1.21 [-1.42, -0.99] | 2.5459 |  |
| `o3-7b-base` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.242 [3.172, 3.308] | 12.90 | +0.74 [+0.49, +1.01] | 2.3068 |  |
| `o3-7b-base` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.774 [2.710, 2.838] | 14.70 | +3.44 [+3.13, +3.75] | 2.2540 |  |
| `o3-7b-base` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 8.395 [8.250, 8.534] | 1.39 | -2.77 [-2.97, -2.56] | 2.1891 |  |
| `o3-7b-base` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 4.845 [4.739, 4.950] | 2.82 | -0.77 [-1.02, -0.53] | 1.9767 |  |
| `o3-7b-base` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.237 [4.142, 4.331] | 3.32 | +0.48 [+0.20, +0.73] | 1.9410 |  |
| `o3-7b-base` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 19.160 [18.907, 19.413] | 0.18 | +3.06 [+2.82, +3.32] | 3.3256 |  |
| `o3-7b-base` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 8.530 [8.388, 8.671] | 1.38 | -1.96 [-2.16, -1.76] | 2.5526 |  |
| `o3-7b-base` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 8.588 [8.444, 8.726] | 1.28 | -1.73 [-1.92, -1.53] | 2.5554 |  |
| `o3-7b-base` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.025 [4.912, 5.134] | 2.76 | -1.00 [-1.24, -0.76] | 2.3121 |  |
| `o3-7b-base` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.534 [4.431, 4.632] | 3.22 | +0.45 [+0.17, +0.70] | 2.2749 |  |
| `o3-7b-base` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.280 [3.193, 3.361] | 4.77 | +3.76 [+3.45, +4.07] | 2.1986 |  |
| `o3-7b-think-sft-1000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -3.88 [-4.05, -3.68] | 2.5299 |  |
| `o3-7b-think-sft-1000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -6.68 [-6.92, -6.43] | 2.4536 |  |
| `o3-7b-think-sft-1000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -6.66 [-6.90, -6.41] | 2.4555 |  |
| `o3-7b-think-sft-1000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -7.11 [-7.37, -6.86] | 2.4430 |  |
| `o3-7b-think-sft-1000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -7.48 [-7.75, -7.22] | 2.4340 |  |
| `o3-7b-think-sft-1000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -7.26 [-7.51, -7.00] | 2.4372 |  |
| `o3-7b-think-sft-1000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.558 [0.551, 0.565] |  | +17.57 [+17.04, +18.15] | 0.6254 |  |
| `o3-7b-think-sft-1000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.325 [0.313, 0.338] |  | +22.98 [+22.37, +23.65] | 0.3403 |  |
| `o3-7b-think-sft-1000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.176 [0.161, 0.193] |  | +13.73 [+13.30, +14.19] | 0.1833 |  |
| `o3-7b-think-sft-1000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.468 [0.461, 0.475] |  | +18.33 [+17.86, +18.86] | 0.4835 |  |
| `o3-7b-think-sft-1000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.217 [0.207, 0.227] |  | +22.10 [+21.50, +22.79] | 0.2248 |  |
| `o3-7b-think-sft-1000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.046 [0.039, 0.054] |  | +18.16 [+17.67, +18.73] | 0.0466 |  |
| `o3-7b-think-sft-1000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.663 [0.659, 0.668] |  | +4.92 [+4.71, +5.16] | 0.7287 |  |
| `o3-7b-think-sft-1000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.535 [0.526, 0.544] |  | +20.21 [+19.67, +20.80] | 0.6129 |  |
| `o3-7b-think-sft-1000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.351 [0.340, 0.363] |  | +21.42 [+20.85, +22.04] | 0.3779 |  |
| `o3-7b-think-sft-1000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.290 [0.279, 0.302] |  | +22.33 [+21.68, +23.00] | 0.3045 |  |
| `o3-7b-think-sft-1000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.147 [0.136, 0.158] |  | +22.09 [+21.48, +22.72] | 0.1510 |  |
| `o3-7b-think-sft-1000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.041 [0.035, 0.049] |  | +9.60 [+9.26, +9.96] | 0.0340 |  |
| `o3-7b-think-sft-1000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 5.680 [5.574, 5.785] | 7.58 | -0.69 [-0.90, -0.48] | 2.5706 |  |
| `o3-7b-think-sft-1000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.281 [3.214, 3.348] | 12.36 | +0.20 [-0.06, +0.48] | 2.3235 |  |
| `o3-7b-think-sft-1000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.787 [2.721, 2.849] | 14.67 | +3.31 [+3.00, +3.62] | 2.2675 |  |
| `o3-7b-think-sft-1000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 8.556 [8.410, 8.701] | 1.34 | -3.16 [-3.36, -2.95] | 2.2112 |  |
| `o3-7b-think-sft-1000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 4.880 [4.770, 4.985] | 2.79 | -1.01 [-1.26, -0.78] | 1.9913 |  |
| `o3-7b-think-sft-1000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.255 [4.158, 4.351] | 3.28 | +0.65 [+0.36, +0.91] | 1.9527 |  |
| `o3-7b-think-sft-1000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 19.474 [19.218, 19.731] | 0.14 | +2.87 [+2.62, +3.13] | 3.3583 |  |
| `o3-7b-think-sft-1000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 8.819 [8.673, 8.957] | 1.25 | -2.00 [-2.20, -1.79] | 2.5832 |  |
| `o3-7b-think-sft-1000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 8.822 [8.676, 8.964] | 1.22 | -1.74 [-1.94, -1.53] | 2.5835 |  |
| `o3-7b-think-sft-1000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.042 [4.928, 5.149] | 2.71 | -1.32 [-1.57, -1.07] | 2.3283 |  |
| `o3-7b-think-sft-1000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.565 [4.459, 4.665] | 3.18 | +0.53 [+0.25, +0.79] | 2.2897 |  |
| `o3-7b-think-sft-1000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.290 [3.202, 3.372] | 4.66 | +3.50 [+3.17, +3.81] | 2.2095 |  |
| `o3-7b-think-sft-2000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -3.44 [-3.60, -3.28] | 2.6120 |  |
| `o3-7b-think-sft-2000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -7.58 [-7.82, -7.33] | 2.4972 |  |
| `o3-7b-think-sft-2000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -7.55 [-7.79, -7.30] | 2.4995 |  |
| `o3-7b-think-sft-2000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -8.21 [-8.46, -7.96] | 2.4790 |  |
| `o3-7b-think-sft-2000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -8.69 [-8.96, -8.42] | 2.4675 |  |
| `o3-7b-think-sft-2000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -8.59 [-8.84, -8.34] | 2.4684 |  |
| `o3-7b-think-sft-2000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.514 [0.503, 0.527] |  | +22.34 [+21.74, +23.00] | 0.5727 |  |
| `o3-7b-think-sft-2000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.290 [0.279, 0.302] |  | +25.94 [+25.33, +26.64] | 0.3271 |  |
| `o3-7b-think-sft-2000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.139 [0.127, 0.153] |  | +25.23 [+24.57, +25.87] | 0.1208 |  |
| `o3-7b-think-sft-2000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.501 [0.491, 0.511] |  | +14.19 [+13.78, +14.60] | 0.5275 |  |
| `o3-7b-think-sft-2000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.224 [0.216, 0.232] |  | +25.98 [+25.35, +26.69] | 0.2211 |  |
| `o3-7b-think-sft-2000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.059 [0.049, 0.070] |  | +17.32 [+16.87, +17.80] | 0.0427 |  |
| `o3-7b-think-sft-2000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.661 [0.656, 0.665] |  | +9.31 [+9.00, +9.66] | 0.7448 |  |
| `o3-7b-think-sft-2000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.509 [0.498, 0.521] |  | +25.63 [+24.98, +26.31] | 0.5242 |  |
| `o3-7b-think-sft-2000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.334 [0.320, 0.348] |  | +24.78 [+24.16, +25.42] | 0.3357 |  |
| `o3-7b-think-sft-2000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.338 [0.326, 0.350] |  | +25.58 [+24.95, +26.24] | 0.3217 |  |
| `o3-7b-think-sft-2000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.153 [0.143, 0.164] |  | +22.43 [+21.87, +23.05] | 0.1744 |  |
| `o3-7b-think-sft-2000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.043 [0.039, 0.049] |  | +10.39 [+10.05, +10.77] | 0.0423 |  |
| `o3-7b-think-sft-2000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 5.743 [5.641, 5.842] | 7.60 | -2.38 [-2.58, -2.17] | 2.6143 |  |
| `o3-7b-think-sft-2000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.309 [3.239, 3.379] | 12.14 | -1.30 [-1.55, -1.04] | 2.3560 |  |
| `o3-7b-think-sft-2000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.831 [2.767, 2.893] | 14.46 | +1.62 [+1.32, +1.93] | 2.3020 |  |
| `o3-7b-think-sft-2000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 8.840 [8.697, 8.986] | 1.28 | -3.60 [-3.81, -3.37] | 2.2548 |  |
| `o3-7b-think-sft-2000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 4.979 [4.873, 5.083] | 2.63 | -2.62 [-2.86, -2.39] | 2.0234 |  |
| `o3-7b-think-sft-2000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.313 [4.213, 4.412] | 3.20 | -0.93 [-1.20, -0.67] | 1.9792 |  |
| `o3-7b-think-sft-2000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 20.023 [19.758, 20.291] | 0.13 | +2.54 [+2.28, +2.79] | 3.4542 |  |
| `o3-7b-think-sft-2000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 9.033 [8.883, 9.175] | 1.22 | -3.21 [-3.41, -3.00] | 2.6354 |  |
| `o3-7b-think-sft-2000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 9.064 [8.920, 9.208] | 1.25 | -2.74 [-2.94, -2.52] | 2.6361 |  |
| `o3-7b-think-sft-2000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.157 [5.041, 5.266] | 2.71 | -2.46 [-2.70, -2.21] | 2.3610 |  |
| `o3-7b-think-sft-2000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.640 [4.535, 4.741] | 3.05 | -0.97 [-1.25, -0.71] | 2.3208 |  |
| `o3-7b-think-sft-2000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.307 [3.219, 3.391] | 4.55 | +1.77 [+1.45, +2.09] | 2.2369 |  |
| `o3-7b-think-sft-4000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -4.05 [-4.21, -3.90] | 2.6415 |  |
| `o3-7b-think-sft-4000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -7.39 [-7.62, -7.17] | 2.5479 |  |
| `o3-7b-think-sft-4000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -7.32 [-7.54, -7.09] | 2.5518 |  |
| `o3-7b-think-sft-4000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -8.25 [-8.49, -8.01] | 2.5249 |  |
| `o3-7b-think-sft-4000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -8.79 [-9.04, -8.52] | 2.5096 |  |
| `o3-7b-think-sft-4000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -8.79 [-9.04, -8.55] | 2.5080 |  |
| `o3-7b-think-sft-4000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.575 [0.568, 0.581] |  | +19.66 [+19.15, +20.18] | 0.6218 |  |
| `o3-7b-think-sft-4000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.366 [0.354, 0.380] |  | +24.03 [+23.44, +24.61] | 0.3549 |  |
| `o3-7b-think-sft-4000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.147 [0.137, 0.160] |  | +20.48 [+20.02, +21.02] | 0.1585 |  |
| `o3-7b-think-sft-4000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.494 [0.488, 0.500] |  | +15.31 [+14.89, +15.74] | 0.5279 |  |
| `o3-7b-think-sft-4000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.232 [0.222, 0.242] |  | +25.57 [+25.01, +26.18] | 0.2511 |  |
| `o3-7b-think-sft-4000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.074 [0.064, 0.084] |  | +17.58 [+17.15, +18.03] | 0.0818 |  |
| `o3-7b-think-sft-4000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.675 [0.670, 0.680] |  | +10.48 [+10.15, +10.82] | 0.7561 |  |
| `o3-7b-think-sft-4000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.535 [0.527, 0.544] |  | +29.43 [+28.76, +30.18] | 0.5701 |  |
| `o3-7b-think-sft-4000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.311 [0.299, 0.323] |  | +29.33 [+28.77, +30.03] | 0.3286 |  |
| `o3-7b-think-sft-4000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.333 [0.322, 0.345] |  | +25.59 [+25.02, +26.21] | 0.3410 |  |
| `o3-7b-think-sft-4000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.205 [0.193, 0.218] |  | +20.61 [+20.13, +21.11] | 0.2217 |  |
| `o3-7b-think-sft-4000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.089 [0.077, 0.101] |  | +10.38 [+10.10, +10.69] | 0.0673 |  |
| `o3-7b-think-sft-4000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 6.205 [6.101, 6.308] | 6.66 | -1.85 [-2.03, -1.68] | 2.7029 |  |
| `o3-7b-think-sft-4000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.386 [3.315, 3.457] | 12.20 | -0.96 [-1.20, -0.71] | 2.3980 |  |
| `o3-7b-think-sft-4000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.875 [2.810, 2.939] | 13.94 | +1.44 [+1.14, +1.75] | 2.3404 |  |
| `o3-7b-think-sft-4000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 9.349 [9.208, 9.495] | 1.10 | -3.54 [-3.72, -3.36] | 2.3205 |  |
| `o3-7b-think-sft-4000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.118 [5.014, 5.227] | 2.64 | -2.44 [-2.68, -2.21] | 2.0592 |  |
| `o3-7b-think-sft-4000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.396 [4.293, 4.497] | 3.08 | -1.23 [-1.49, -0.99] | 2.0125 |  |
| `o3-7b-think-sft-4000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 20.993 [20.728, 21.259] | 0.12 | +2.53 [+2.33, +2.76] | 3.5429 |  |
| `o3-7b-think-sft-4000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 9.651 [9.500, 9.796] | 1.08 | -2.92 [-3.11, -2.74] | 2.7150 |  |
| `o3-7b-think-sft-4000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 9.356 [9.206, 9.502] | 1.20 | -2.48 [-2.65, -2.29] | 2.6954 |  |
| `o3-7b-think-sft-4000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.307 [5.200, 5.421] | 2.54 | -2.32 [-2.56, -2.08] | 2.4072 |  |
| `o3-7b-think-sft-4000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.757 [4.649, 4.863] | 2.94 | -0.79 [-1.07, -0.53] | 2.3620 |  |
| `o3-7b-think-sft-4000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.349 [3.261, 3.436] | 4.44 | +1.73 [+1.44, +2.02] | 2.2693 |  |
| `o3-7b-think-sft-8000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -6.35 [-6.54, -6.15] | 2.7135 |  |
| `o3-7b-think-sft-8000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -9.62 [-9.85, -9.39] | 2.6141 |  |
| `o3-7b-think-sft-8000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -9.62 [-9.85, -9.39] | 2.6191 |  |
| `o3-7b-think-sft-8000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -10.69 [-10.93, -10.44] | 2.5857 |  |
| `o3-7b-think-sft-8000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -11.24 [-11.49, -10.97] | 2.5701 |  |
| `o3-7b-think-sft-8000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -11.35 [-11.61, -11.08] | 2.5651 |  |
| `o3-7b-think-sft-8000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.565 [0.557, 0.573] |  | +21.79 [+21.31, +22.33] | 0.6376 |  |
| `o3-7b-think-sft-8000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.305 [0.293, 0.317] |  | +27.75 [+27.12, +28.40] | 0.3250 |  |
| `o3-7b-think-sft-8000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.153 [0.142, 0.164] |  | +31.36 [+30.73, +32.02] | 0.1274 |  |
| `o3-7b-think-sft-8000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.451 [0.443, 0.458] |  | +25.21 [+24.65, +25.80] | 0.5111 |  |
| `o3-7b-think-sft-8000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.235 [0.227, 0.244] |  | +24.67 [+24.12, +25.26] | 0.2661 |  |
| `o3-7b-think-sft-8000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.056 [0.048, 0.065] |  | +21.14 [+20.65, +21.62] | 0.0642 |  |
| `o3-7b-think-sft-8000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.655 [0.650, 0.659] |  | +9.89 [+9.59, +10.18] | 0.7241 |  |
| `o3-7b-think-sft-8000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.549 [0.542, 0.556] |  | +24.32 [+23.78, +24.94] | 0.6039 |  |
| `o3-7b-think-sft-8000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.338 [0.326, 0.349] |  | +27.78 [+27.16, +28.48] | 0.3508 |  |
| `o3-7b-think-sft-8000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.328 [0.317, 0.339] |  | +28.26 [+27.71, +28.85] | 0.3514 |  |
| `o3-7b-think-sft-8000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.137 [0.126, 0.148] |  | +19.17 [+18.77, +19.61] | 0.1240 |  |
| `o3-7b-think-sft-8000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.049 [0.041, 0.059] |  | +13.57 [+13.23, +13.92] | 0.0613 |  |
| `o3-7b-think-sft-8000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 6.429 [6.326, 6.526] | 5.90 | -4.55 [-4.75, -4.33] | 2.7803 |  |
| `o3-7b-think-sft-8000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.495 [3.429, 3.563] | 11.56 | -3.63 [-3.88, -3.37] | 2.4617 |  |
| `o3-7b-think-sft-8000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.907 [2.846, 2.968] | 13.59 | -1.48 [-1.78, -1.16] | 2.3934 |  |
| `o3-7b-think-sft-8000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 9.688 [9.544, 9.829] | 1.03 | -5.61 [-5.80, -5.41] | 2.3882 |  |
| `o3-7b-think-sft-8000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.325 [5.220, 5.435] | 2.41 | -5.50 [-5.72, -5.25] | 2.1145 |  |
| `o3-7b-think-sft-8000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.481 [4.381, 4.581] | 2.95 | -4.01 [-4.28, -3.74] | 2.0582 |  |
| `o3-7b-think-sft-8000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 21.300 [21.022, 21.567] | 0.14 | +0.27 [+0.05, +0.50] | 3.6297 |  |
| `o3-7b-think-sft-8000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 9.978 [9.832, 10.121] | 1.03 | -5.37 [-5.55, -5.16] | 2.7942 |  |
| `o3-7b-think-sft-8000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.030 [9.875, 10.174] | 1.03 | -4.88 [-5.06, -4.67] | 2.7985 |  |
| `o3-7b-think-sft-8000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.482 [5.368, 5.596] | 2.36 | -5.24 [-5.48, -4.98] | 2.4708 |  |
| `o3-7b-think-sft-8000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.876 [4.768, 4.978] | 2.75 | -3.39 [-3.65, -3.12] | 2.4166 |  |
| `o3-7b-think-sft-8000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.404 [3.316, 3.487] | 4.31 | -1.30 [-1.59, -1.00] | 2.3202 |  |
| `o3-7b-think-sft-12000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.34 [-7.57, -7.13] | 2.7674 |  |
| `o3-7b-think-sft-12000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -10.72 [-10.97, -10.47] | 2.6619 |  |
| `o3-7b-think-sft-12000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -10.67 [-10.93, -10.42] | 2.6654 |  |
| `o3-7b-think-sft-12000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -11.90 [-12.17, -11.63] | 2.6268 |  |
| `o3-7b-think-sft-12000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -12.41 [-12.69, -12.13] | 2.6103 |  |
| `o3-7b-think-sft-12000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -12.53 [-12.82, -12.26] | 2.6044 |  |
| `o3-7b-think-sft-12000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.550 [0.542, 0.559] |  | +27.40 [+26.86, +27.98] | 0.6516 |  |
| `o3-7b-think-sft-12000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.313 [0.301, 0.326] |  | +33.66 [+33.00, +34.37] | 0.2919 |  |
| `o3-7b-think-sft-12000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.184 [0.172, 0.197] |  | +21.70 [+21.22, +22.22] | 0.1689 |  |
| `o3-7b-think-sft-12000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.497 [0.488, 0.506] |  | +24.67 [+24.11, +25.24] | 0.5781 |  |
| `o3-7b-think-sft-12000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.245 [0.235, 0.255] |  | +27.99 [+27.42, +28.60] | 0.2573 |  |
| `o3-7b-think-sft-12000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.087 [0.075, 0.099] |  | +21.37 [+20.92, +21.87] | 0.0598 |  |
| `o3-7b-think-sft-12000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.656 [0.652, 0.661] |  | +11.88 [+11.56, +12.20] | 0.7332 |  |
| `o3-7b-think-sft-12000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.546 [0.538, 0.555] |  | +24.58 [+24.05, +25.18] | 0.5973 |  |
| `o3-7b-think-sft-12000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.318 [0.305, 0.332] |  | +30.07 [+29.49, +30.71] | 0.3537 |  |
| `o3-7b-think-sft-12000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.321 [0.310, 0.334] |  | +28.99 [+28.39, +29.69] | 0.3208 |  |
| `o3-7b-think-sft-12000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.162 [0.151, 0.175] |  | +22.62 [+22.14, +23.14] | 0.1908 |  |
| `o3-7b-think-sft-12000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.044 [0.037, 0.052] |  | +13.89 [+13.53, +14.27] | 0.0437 |  |
| `o3-7b-think-sft-12000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 6.560 [6.458, 6.663] | 5.79 | -5.70 [-5.92, -5.48] | 2.8308 |  |
| `o3-7b-think-sft-12000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.571 [3.506, 3.644] | 11.78 | -4.21 [-4.50, -3.92] | 2.5002 |  |
| `o3-7b-think-sft-12000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 2.962 [2.904, 3.023] | 13.14 | -2.95 [-3.27, -2.63] | 2.4324 |  |
| `o3-7b-think-sft-12000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 9.941 [9.802, 10.082] | 0.92 | -7.02 [-7.25, -6.81] | 2.4357 |  |
| `o3-7b-think-sft-12000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.381 [5.276, 5.487] | 2.22 | -6.55 [-6.82, -6.29] | 2.1480 |  |
| `o3-7b-think-sft-12000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.578 [4.481, 4.675] | 2.76 | -5.55 [-5.84, -5.26] | 2.0924 |  |
| `o3-7b-think-sft-12000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 21.645 [21.370, 21.912] | 0.14 | -0.65 [-0.89, -0.41] | 3.6858 |  |
| `o3-7b-think-sft-12000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.155 [10.002, 10.293] | 0.97 | -6.77 [-7.00, -6.55] | 2.8437 |  |
| `o3-7b-think-sft-12000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.279 [10.134, 10.422] | 0.87 | -6.14 [-6.36, -5.92] | 2.8474 |  |
| `o3-7b-think-sft-12000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.577 [5.467, 5.687] | 2.25 | -6.58 [-6.84, -6.31] | 2.5093 |  |
| `o3-7b-think-sft-12000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.922 [4.821, 5.025] | 2.59 | -4.75 [-5.03, -4.45] | 2.4535 |  |
| `o3-7b-think-sft-12000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.420 [3.329, 3.502] | 4.17 | -2.78 [-3.12, -2.46] | 2.3533 |  |
| `o3-7b-think-sft-20000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -6.48 [-6.70, -6.28] | 2.8191 |  |
| `o3-7b-think-sft-20000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -10.03 [-10.27, -9.78] | 2.7068 |  |
| `o3-7b-think-sft-20000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -9.98 [-10.23, -9.75] | 2.7120 |  |
| `o3-7b-think-sft-20000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -11.24 [-11.50, -10.97] | 2.6693 |  |
| `o3-7b-think-sft-20000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -11.79 [-12.06, -11.51] | 2.6519 |  |
| `o3-7b-think-sft-20000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -11.91 [-12.18, -11.63] | 2.6483 |  |
| `o3-7b-think-sft-20000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.586 [0.578, 0.593] |  | +24.21 [+23.70, +24.73] | 0.6363 |  |
| `o3-7b-think-sft-20000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.320 [0.308, 0.332] |  | +35.05 [+34.40, +35.73] | 0.3300 |  |
| `o3-7b-think-sft-20000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.215 [0.204, 0.227] |  | +23.35 [+22.82, +23.86] | 0.2125 |  |
| `o3-7b-think-sft-20000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.543 [0.537, 0.550] |  | +18.91 [+18.55, +19.32] | 0.5759 |  |
| `o3-7b-think-sft-20000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.260 [0.250, 0.269] |  | +23.45 [+22.99, +23.95] | 0.2877 |  |
| `o3-7b-think-sft-20000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.057 [0.049, 0.067] |  | +24.69 [+24.19, +25.23] | 0.0504 |  |
| `o3-7b-think-sft-20000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.652 [0.648, 0.656] |  | +16.01 [+15.64, +16.39] | 0.7120 |  |
| `o3-7b-think-sft-20000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.599 [0.592, 0.605] |  | +20.05 [+19.62, +20.50] | 0.6414 |  |
| `o3-7b-think-sft-20000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.336 [0.324, 0.348] |  | +33.97 [+33.32, +34.63] | 0.3795 |  |
| `o3-7b-think-sft-20000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.340 [0.329, 0.351] |  | +33.17 [+32.56, +33.83] | 0.3245 |  |
| `o3-7b-think-sft-20000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.184 [0.174, 0.196] |  | +24.31 [+23.80, +24.87] | 0.2244 |  |
| `o3-7b-think-sft-20000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.044 [0.038, 0.052] |  | +11.66 [+11.33, +12.00] | 0.0511 |  |
| `o3-7b-think-sft-20000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 6.741 [6.638, 6.844] | 5.58 | -5.37 [-5.60, -5.15] | 2.8834 |  |
| `o3-7b-think-sft-20000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.589 [3.525, 3.655] | 11.61 | -3.96 [-4.23, -3.68] | 2.5402 |  |
| `o3-7b-think-sft-20000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.019 [2.960, 3.081] | 13.00 | -2.42 [-2.73, -2.10] | 2.4732 |  |
| `o3-7b-think-sft-20000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.101 [9.962, 10.241] | 0.93 | -6.10 [-6.34, -5.89] | 2.4801 |  |
| `o3-7b-think-sft-20000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.468 [5.361, 5.575] | 2.23 | -6.38 [-6.63, -6.13] | 2.1824 |  |
| `o3-7b-think-sft-20000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.632 [4.534, 4.728] | 2.71 | -4.91 [-5.19, -4.63] | 2.1242 |  |
| `o3-7b-think-sft-20000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 21.155 [20.882, 21.429] | 0.18 | +0.05 [-0.18, +0.26] | 3.7012 |  |
| `o3-7b-think-sft-20000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.257 [10.106, 10.404] | 0.93 | -5.85 [-6.08, -5.63] | 2.8890 |  |
| `o3-7b-think-sft-20000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.536 [10.393, 10.674] | 0.86 | -5.72 [-5.94, -5.50] | 2.9026 |  |
| `o3-7b-think-sft-20000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.654 [5.546, 5.764] | 2.18 | -5.70 [-5.95, -5.44] | 2.5505 |  |
| `o3-7b-think-sft-20000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 4.986 [4.883, 5.085] | 2.56 | -3.98 [-4.27, -3.72] | 2.4907 |  |
| `o3-7b-think-sft-20000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.425 [3.333, 3.507] | 4.27 | -2.26 [-2.58, -1.95] | 2.3890 |  |
| `o3-7b-think-sft-28000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.14 [-7.34, -6.93] | 2.8676 |  |
| `o3-7b-think-sft-28000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -10.93 [-11.15, -10.68] | 2.7506 |  |
| `o3-7b-think-sft-28000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -10.90 [-11.13, -10.64] | 2.7543 |  |
| `o3-7b-think-sft-28000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.33 [-12.57, -12.06] | 2.7043 |  |
| `o3-7b-think-sft-28000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -12.92 [-13.18, -12.64] | 2.6843 |  |
| `o3-7b-think-sft-28000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.15 [-13.40, -12.86] | 2.6746 |  |
| `o3-7b-think-sft-28000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.562 [0.553, 0.572] |  | +28.28 [+27.72, +28.89] | 0.6128 |  |
| `o3-7b-think-sft-28000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.308 [0.295, 0.321] |  | +41.79 [+41.06, +42.59] | 0.3306 |  |
| `o3-7b-think-sft-28000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.209 [0.199, 0.219] |  | +24.55 [+24.07, +25.09] | 0.2135 |  |
| `o3-7b-think-sft-28000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.488 [0.479, 0.497] |  | +21.58 [+21.16, +22.01] | 0.5653 |  |
| `o3-7b-think-sft-28000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.266 [0.254, 0.278] |  | +29.13 [+28.58, +29.73] | 0.2708 |  |
| `o3-7b-think-sft-28000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.055 [0.048, 0.063] |  | +25.95 [+25.39, +26.51] | 0.0434 |  |
| `o3-7b-think-sft-28000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.642 [0.637, 0.647] |  | +15.67 [+15.33, +16.03] | 0.7085 |  |
| `o3-7b-think-sft-28000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.563 [0.553, 0.572] |  | +22.71 [+22.26, +23.19] | 0.6365 |  |
| `o3-7b-think-sft-28000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.335 [0.322, 0.348] |  | +28.52 [+28.01, +29.13] | 0.3917 |  |
| `o3-7b-think-sft-28000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.319 [0.310, 0.328] |  | +29.76 [+29.16, +30.42] | 0.3144 |  |
| `o3-7b-think-sft-28000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.186 [0.175, 0.197] |  | +19.52 [+19.09, +20.00] | 0.2248 |  |
| `o3-7b-think-sft-28000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.052 [0.044, 0.062] |  | +16.50 [+16.06, +16.92] | 0.0483 |  |
| `o3-7b-think-sft-28000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 6.955 [6.851, 7.059] | 5.41 | -5.72 [-5.94, -5.49] | 2.9436 |  |
| `o3-7b-think-sft-28000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.680 [3.613, 3.749] | 11.48 | -4.82 [-5.10, -4.53] | 2.5778 |  |
| `o3-7b-think-sft-28000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.057 [2.998, 3.119] | 12.95 | -3.70 [-4.00, -3.35] | 2.5025 |  |
| `o3-7b-think-sft-28000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.532 [10.386, 10.684] | 0.85 | -6.98 [-7.19, -6.76] | 2.5259 |  |
| `o3-7b-think-sft-28000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.569 [5.463, 5.673] | 2.14 | -7.13 [-7.38, -6.87] | 2.2107 |  |
| `o3-7b-think-sft-28000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.719 [4.620, 4.816] | 2.60 | -6.36 [-6.63, -6.09] | 2.1504 |  |
| `o3-7b-think-sft-28000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.441 [22.174, 22.736] | 0.17 | -1.18 [-1.41, -0.94] | 3.8281 |  |
| `o3-7b-think-sft-28000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.688 [10.540, 10.841] | 0.84 | -6.51 [-6.73, -6.27] | 2.9524 |  |
| `o3-7b-think-sft-28000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.971 [10.815, 11.114] | 0.82 | -6.47 [-6.69, -6.24] | 2.9661 |  |
| `o3-7b-think-sft-28000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.910 [5.801, 6.024] | 2.05 | -6.79 [-7.03, -6.51] | 2.5884 |  |
| `o3-7b-think-sft-28000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.081 [4.979, 5.179] | 2.42 | -5.49 [-5.77, -5.21] | 2.5224 |  |
| `o3-7b-think-sft-28000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.476 [3.385, 3.562] | 4.16 | -3.41 [-3.74, -3.09] | 2.4148 |  |
| `o3-7b-think-sft-36000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.13 [-7.35, -6.93] | 2.8701 |  |
| `o3-7b-think-sft-36000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -10.77 [-11.02, -10.53] | 2.7559 |  |
| `o3-7b-think-sft-36000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -10.70 [-10.95, -10.46] | 2.7609 |  |
| `o3-7b-think-sft-36000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.23 [-12.50, -11.96] | 2.7088 |  |
| `o3-7b-think-sft-36000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -12.78 [-13.06, -12.51] | 2.6890 |  |
| `o3-7b-think-sft-36000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.00 [-13.28, -12.73] | 2.6809 |  |
| `o3-7b-think-sft-36000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.533 [0.524, 0.542] |  | +23.20 [+22.72, +23.71] | 0.5975 |  |
| `o3-7b-think-sft-36000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.338 [0.323, 0.355] |  | +47.38 [+46.66, +48.19] | 0.3537 |  |
| `o3-7b-think-sft-36000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.175 [0.163, 0.188] |  | +27.88 [+27.31, +28.54] | 0.1703 |  |
| `o3-7b-think-sft-36000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.457 [0.449, 0.466] |  | +22.20 [+21.76, +22.66] | 0.5019 |  |
| `o3-7b-think-sft-36000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.276 [0.265, 0.286] |  | +27.81 [+27.31, +28.39] | 0.3248 |  |
| `o3-7b-think-sft-36000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.052 [0.047, 0.058] |  | +23.50 [+23.01, +23.99] | 0.0610 |  |
| `o3-7b-think-sft-36000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.633 [0.627, 0.639] |  | +14.29 [+13.94, +14.62] | 0.6915 |  |
| `o3-7b-think-sft-36000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.523 [0.513, 0.534] |  | +24.59 [+24.10, +25.10] | 0.5955 |  |
| `o3-7b-think-sft-36000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.354 [0.343, 0.367] |  | +34.16 [+33.59, +34.87] | 0.3978 |  |
| `o3-7b-think-sft-36000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.340 [0.330, 0.350] |  | +23.85 [+23.39, +24.35] | 0.3318 |  |
| `o3-7b-think-sft-36000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.159 [0.148, 0.169] |  | +30.82 [+30.29, +31.42] | 0.1897 |  |
| `o3-7b-think-sft-36000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.051 [0.045, 0.057] |  | +1.23 [+1.00, +1.49] | 0.0688 |  |
| `o3-7b-think-sft-36000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.000 [6.894, 7.108] | 5.34 | -5.63 [-5.87, -5.39] | 2.9536 |  |
| `o3-7b-think-sft-36000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.712 [3.647, 3.781] | 11.33 | -5.10 [-5.38, -4.80] | 2.5872 |  |
| `o3-7b-think-sft-36000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.066 [3.008, 3.127] | 12.93 | -3.52 [-3.83, -3.18] | 2.5087 |  |
| `o3-7b-think-sft-36000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.530 [10.380, 10.681] | 0.87 | -6.77 [-7.03, -6.55] | 2.5364 |  |
| `o3-7b-think-sft-36000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.607 [5.498, 5.710] | 2.12 | -7.03 [-7.32, -6.78] | 2.2160 |  |
| `o3-7b-think-sft-36000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.735 [4.635, 4.832] | 2.60 | -6.10 [-6.39, -5.82] | 2.1553 |  |
| `o3-7b-think-sft-36000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.372 [22.110, 22.669] | 0.13 | -0.61 [-0.83, -0.38] | 3.8251 |  |
| `o3-7b-think-sft-36000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.740 [10.583, 10.890] | 0.86 | -6.30 [-6.54, -6.06] | 2.9623 |  |
| `o3-7b-think-sft-36000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 11.011 [10.851, 11.153] | 0.81 | -6.40 [-6.62, -6.16] | 2.9716 |  |
| `o3-7b-think-sft-36000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.828 [5.718, 5.940] | 2.07 | -6.40 [-6.69, -6.13] | 2.5908 |  |
| `o3-7b-think-sft-36000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.069 [4.967, 5.167] | 2.43 | -5.26 [-5.56, -4.98] | 2.5264 |  |
| `o3-7b-think-sft-36000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.474 [3.385, 3.558] | 4.18 | -3.04 [-3.37, -2.72] | 2.4190 |  |
| `o3-7b-think-sft-43000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -6.99 [-7.21, -6.78] | 2.8735 |  |
| `o3-7b-think-sft-43000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -10.72 [-10.97, -10.48] | 2.7554 |  |
| `o3-7b-think-sft-43000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -10.70 [-10.95, -10.45] | 2.7594 |  |
| `o3-7b-think-sft-43000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.14 [-12.41, -11.88] | 2.7095 |  |
| `o3-7b-think-sft-43000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -12.72 [-13.00, -12.44] | 2.6900 |  |
| `o3-7b-think-sft-43000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -12.91 [-13.19, -12.64] | 2.6818 |  |
| `o3-7b-think-sft-43000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.533 [0.523, 0.542] |  | +23.96 [+23.48, +24.48] | 0.5811 |  |
| `o3-7b-think-sft-43000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.332 [0.317, 0.347] |  | +41.93 [+41.30, +42.65] | 0.3411 |  |
| `o3-7b-think-sft-43000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.177 [0.164, 0.192] |  | +38.42 [+37.74, +39.16] | 0.1483 |  |
| `o3-7b-think-sft-43000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.489 [0.481, 0.498] |  | +27.54 [+26.98, +28.15] | 0.5404 |  |
| `o3-7b-think-sft-43000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.277 [0.265, 0.288] |  | +29.38 [+28.86, +30.02] | 0.2911 |  |
| `o3-7b-think-sft-43000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.059 [0.053, 0.066] |  | +26.02 [+25.53, +26.59] | 0.0507 |  |
| `o3-7b-think-sft-43000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.619 [0.613, 0.624] |  | +18.58 [+18.15, +19.02] | 0.7118 |  |
| `o3-7b-think-sft-43000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.521 [0.513, 0.530] |  | +27.62 [+27.10, +28.19] | 0.5882 |  |
| `o3-7b-think-sft-43000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.377 [0.363, 0.392] |  | +43.91 [+43.16, +44.73] | 0.3761 |  |
| `o3-7b-think-sft-43000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.322 [0.310, 0.335] |  | +17.35 [+16.92, +17.80] | 0.3293 |  |
| `o3-7b-think-sft-43000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.162 [0.151, 0.174] |  | +34.11 [+33.52, +34.77] | 0.1637 |  |
| `o3-7b-think-sft-43000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.057 [0.045, 0.072] |  | +13.90 [+13.54, +14.30] | 0.0538 |  |
| `o3-7b-think-sft-43000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.008 [6.903, 7.118] | 5.45 | -5.34 [-5.59, -5.10] | 2.9525 |  |
| `o3-7b-think-sft-43000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.719 [3.652, 3.787] | 11.28 | -4.82 [-5.10, -4.52] | 2.5856 |  |
| `o3-7b-think-sft-43000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.081 [3.023, 3.144] | 12.88 | -3.48 [-3.79, -3.15] | 2.5111 |  |
| `o3-7b-think-sft-43000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.524 [10.382, 10.671] | 0.91 | -6.65 [-6.89, -6.42] | 2.5369 |  |
| `o3-7b-think-sft-43000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.587 [5.474, 5.693] | 2.14 | -7.03 [-7.29, -6.76] | 2.2182 |  |
| `o3-7b-think-sft-43000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.726 [4.627, 4.825] | 2.58 | -6.20 [-6.49, -5.92] | 2.1553 |  |
| `o3-7b-think-sft-43000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.365 [22.097, 22.664] | 0.13 | -0.53 [-0.76, -0.30] | 3.8246 |  |
| `o3-7b-think-sft-43000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.685 [10.530, 10.831] | 0.87 | -6.10 [-6.35, -5.87] | 2.9582 |  |
| `o3-7b-think-sft-43000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 11.055 [10.895, 11.203] | 0.79 | -6.13 [-6.36, -5.89] | 2.9743 |  |
| `o3-7b-think-sft-43000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.824 [5.713, 5.936] | 2.09 | -6.56 [-6.83, -6.30] | 2.5901 |  |
| `o3-7b-think-sft-43000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.087 [4.984, 5.186] | 2.42 | -5.24 [-5.53, -4.96] | 2.5276 |  |
| `o3-7b-think-sft-43000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.466 [3.373, 3.550] | 4.16 | -2.86 [-3.19, -2.55] | 2.4191 |  |
| `o3-7b-think-sft` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -6.99 [-7.21, -6.80] | 2.8739 |  |
| `o3-7b-think-sft` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -10.72 [-10.97, -10.48] | 2.7564 |  |
| `o3-7b-think-sft` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -10.68 [-10.93, -10.43] | 2.7611 |  |
| `o3-7b-think-sft` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.16 [-12.43, -11.90] | 2.7092 |  |
| `o3-7b-think-sft` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -12.72 [-13.00, -12.45] | 2.6898 |  |
| `o3-7b-think-sft` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -12.92 [-13.19, -12.64] | 2.6820 |  |
| `o3-7b-think-sft` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.525 [0.516, 0.533] |  | +26.82 [+26.30, +27.41] | 0.6084 |  |
| `o3-7b-think-sft` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.343 [0.329, 0.357] |  | +36.60 [+36.00, +37.26] | 0.3391 |  |
| `o3-7b-think-sft` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.191 [0.179, 0.204] |  | +31.32 [+30.70, +31.99] | 0.1899 |  |
| `o3-7b-think-sft` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.457 [0.448, 0.465] |  | +30.18 [+29.57, +30.78] | 0.5112 |  |
| `o3-7b-think-sft` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.282 [0.271, 0.293] |  | +32.61 [+32.04, +33.27] | 0.2935 |  |
| `o3-7b-think-sft` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.061 [0.052, 0.071] |  | +28.91 [+28.37, +29.51] | 0.0473 |  |
| `o3-7b-think-sft` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.610 [0.604, 0.617] |  | +19.99 [+19.54, +20.47] | 0.6973 |  |
| `o3-7b-think-sft` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.517 [0.507, 0.528] |  | +29.81 [+29.21, +30.44] | 0.5922 |  |
| `o3-7b-think-sft` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.376 [0.361, 0.394] |  | +37.56 [+36.90, +38.27] | 0.4113 |  |
| `o3-7b-think-sft` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.318 [0.307, 0.330] |  | +20.68 [+20.27, +21.11] | 0.3239 |  |
| `o3-7b-think-sft` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.173 [0.160, 0.185] |  | +29.71 [+29.15, +30.33] | 0.1788 |  |
| `o3-7b-think-sft` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.061 [0.052, 0.072] |  | +14.55 [+14.19, +14.95] | 0.0500 |  |
| `o3-7b-think-sft` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.010 [6.902, 7.118] | 5.40 | -5.31 [-5.56, -5.06] | 2.9535 |  |
| `o3-7b-think-sft` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.724 [3.658, 3.794] | 11.24 | -4.99 [-5.28, -4.70] | 2.5859 |  |
| `o3-7b-think-sft` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.083 [3.025, 3.146] | 12.87 | -3.43 [-3.74, -3.09] | 2.5112 |  |
| `o3-7b-think-sft` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.505 [10.360, 10.654] | 0.91 | -6.67 [-6.92, -6.44] | 2.5358 |  |
| `o3-7b-think-sft` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.596 [5.485, 5.703] | 2.13 | -7.04 [-7.32, -6.79] | 2.2186 |  |
| `o3-7b-think-sft` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.722 [4.622, 4.822] | 2.59 | -5.91 [-6.20, -5.64] | 2.1549 |  |
| `o3-7b-think-sft` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.452 [22.191, 22.750] | 0.13 | -0.74 [-0.97, -0.52] | 3.8316 |  |
| `o3-7b-think-sft` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.714 [10.561, 10.864] | 0.86 | -6.08 [-6.32, -5.84] | 2.9596 |  |
| `o3-7b-think-sft` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 11.071 [10.913, 11.223] | 0.79 | -6.21 [-6.45, -5.99] | 2.9748 |  |
| `o3-7b-think-sft` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.847 [5.734, 5.959] | 2.06 | -6.62 [-6.89, -6.37] | 2.5912 |  |
| `o3-7b-think-sft` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.088 [4.986, 5.187] | 2.43 | -5.19 [-5.49, -4.91] | 2.5278 |  |
| `o3-7b-think-sft` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.475 [3.384, 3.557] | 4.17 | -2.96 [-3.28, -2.64] | 2.4194 |  |
| `o3-7b-think-dpo` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.30 [-7.51, -7.09] | 2.8829 |  |
| `o3-7b-think-dpo` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.23 [-11.47, -10.99] | 2.7602 |  |
| `o3-7b-think-dpo` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.24 [-11.48, -11.00] | 2.7621 |  |
| `o3-7b-think-dpo` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.79 [-13.05, -12.53] | 2.7100 |  |
| `o3-7b-think-dpo` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.33 [-13.60, -13.06] | 2.6901 |  |
| `o3-7b-think-dpo` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.55 [-13.83, -13.28] | 2.6817 |  |
| `o3-7b-think-dpo` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.535 [0.524, 0.545] |  | +21.59 [+21.13, +22.08] | 0.6073 |  |
| `o3-7b-think-dpo` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.334 [0.319, 0.348] |  | +33.79 [+33.21, +34.41] | 0.3221 |  |
| `o3-7b-think-dpo` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.171 [0.161, 0.182] |  | +33.89 [+33.27, +34.59] | 0.1849 |  |
| `o3-7b-think-dpo` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.459 [0.450, 0.469] |  | +19.48 [+19.05, +19.94] | 0.4770 |  |
| `o3-7b-think-dpo` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.286 [0.275, 0.301] |  | +31.32 [+30.77, +31.94] | 0.3078 |  |
| `o3-7b-think-dpo` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.062 [0.052, 0.073] |  | +24.64 [+24.10, +25.22] | 0.0700 |  |
| `o3-7b-think-dpo` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.619 [0.613, 0.626] |  | +13.03 [+12.72, +13.36] | 0.6654 |  |
| `o3-7b-think-dpo` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.516 [0.505, 0.528] |  | +22.42 [+21.96, +22.92] | 0.5642 |  |
| `o3-7b-think-dpo` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.349 [0.335, 0.363] |  | +40.13 [+39.47, +40.83] | 0.3451 |  |
| `o3-7b-think-dpo` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.316 [0.304, 0.329] |  | +18.73 [+18.33, +19.17] | 0.3373 |  |
| `o3-7b-think-dpo` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.175 [0.161, 0.190] |  | +27.20 [+26.69, +27.79] | 0.2392 |  |
| `o3-7b-think-dpo` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.061 [0.054, 0.070] |  | +11.33 [+11.00, +11.70] | 0.0568 |  |
| `o3-7b-think-dpo` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.029 [6.923, 7.140] | 5.37 | -5.96 [-6.20, -5.72] | 2.9581 |  |
| `o3-7b-think-dpo` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.716 [3.649, 3.783] | 11.46 | -5.61 [-5.90, -5.32] | 2.5884 |  |
| `o3-7b-think-dpo` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.091 [3.032, 3.155] | 12.77 | -4.25 [-4.55, -3.93] | 2.5125 |  |
| `o3-7b-think-dpo` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.527 [10.377, 10.677] | 0.89 | -7.26 [-7.50, -7.03] | 2.5391 |  |
| `o3-7b-think-dpo` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.598 [5.489, 5.706] | 2.15 | -7.75 [-8.01, -7.48] | 2.2191 |  |
| `o3-7b-think-dpo` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.725 [4.626, 4.821] | 2.58 | -6.67 [-6.94, -6.39] | 2.1563 |  |
| `o3-7b-think-dpo` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.401 [22.130, 22.701] | 0.12 | -0.60 [-0.83, -0.35] | 3.8361 |  |
| `o3-7b-think-dpo` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.685 [10.529, 10.828] | 0.86 | -6.59 [-6.82, -6.35] | 2.9615 |  |
| `o3-7b-think-dpo` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 11.004 [10.846, 11.144] | 0.78 | -6.91 [-7.13, -6.67] | 2.9734 |  |
| `o3-7b-think-dpo` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.843 [5.733, 5.956] | 2.07 | -7.26 [-7.53, -7.00] | 2.5911 |  |
| `o3-7b-think-dpo` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.096 [4.995, 5.196] | 2.42 | -6.11 [-6.39, -5.83] | 2.5288 |  |
| `o3-7b-think-dpo` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.472 [3.379, 3.554] | 4.17 | -3.69 [-4.01, -3.37] | 2.4191 |  |
| `o3-7b-think-rl-50` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.28 [-7.49, -7.07] | 2.8864 |  |
| `o3-7b-think-rl-50` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.30 [-11.54, -11.06] | 2.7593 |  |
| `o3-7b-think-rl-50` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.26 [-11.50, -11.02] | 2.7615 |  |
| `o3-7b-think-rl-50` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.79 [-13.05, -12.53] | 2.7095 |  |
| `o3-7b-think-rl-50` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.36 [-13.63, -13.08] | 2.6904 |  |
| `o3-7b-think-rl-50` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.54 [-13.81, -13.26] | 2.6830 |  |
| `o3-7b-think-rl-50` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.545 [0.534, 0.556] |  | +24.20 [+23.69, +24.73] | 0.6071 |  |
| `o3-7b-think-rl-50` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.352 [0.332, 0.371] |  | +35.07 [+34.51, +35.68] | 0.3329 |  |
| `o3-7b-think-rl-50` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.228 [0.217, 0.239] |  | +24.39 [+23.88, +24.98] | 0.2214 |  |
| `o3-7b-think-rl-50` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.474 [0.466, 0.484] |  | +24.02 [+23.52, +24.53] | 0.5130 |  |
| `o3-7b-think-rl-50` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.270 [0.258, 0.283] |  | +27.67 [+27.12, +28.24] | 0.2515 |  |
| `o3-7b-think-rl-50` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.057 [0.048, 0.067] |  | +27.88 [+27.35, +28.49] | 0.0655 |  |
| `o3-7b-think-rl-50` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.621 [0.614, 0.628] |  | +12.95 [+12.63, +13.27] | 0.6717 |  |
| `o3-7b-think-rl-50` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.505 [0.494, 0.517] |  | +26.67 [+26.12, +27.23] | 0.5749 |  |
| `o3-7b-think-rl-50` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.355 [0.344, 0.367] |  | +35.66 [+35.05, +36.35] | 0.3631 |  |
| `o3-7b-think-rl-50` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.333 [0.321, 0.344] |  | +24.16 [+23.66, +24.67] | 0.3241 |  |
| `o3-7b-think-rl-50` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.196 [0.183, 0.209] |  | +27.21 [+26.69, +27.77] | 0.2135 |  |
| `o3-7b-think-rl-50` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.057 [0.049, 0.065] |  | +8.83 [+8.53, +9.15] | 0.0436 |  |
| `o3-7b-think-rl-50` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.033 [6.927, 7.146] | 5.33 | -5.93 [-6.17, -5.68] | 2.9582 |  |
| `o3-7b-think-rl-50` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.721 [3.653, 3.788] | 11.47 | -5.56 [-5.84, -5.27] | 2.5894 |  |
| `o3-7b-think-rl-50` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.087 [3.027, 3.150] | 12.81 | -4.23 [-4.52, -3.90] | 2.5126 |  |
| `o3-7b-think-rl-50` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.534 [10.384, 10.683] | 0.90 | -7.24 [-7.49, -7.01] | 2.5395 |  |
| `o3-7b-think-rl-50` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.593 [5.483, 5.699] | 2.14 | -7.84 [-8.10, -7.58] | 2.2194 |  |
| `o3-7b-think-rl-50` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.729 [4.631, 4.827] | 2.58 | -6.62 [-6.90, -6.34] | 2.1560 |  |
| `o3-7b-think-rl-50` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.364 [22.090, 22.656] | 0.13 | -0.73 [-0.97, -0.50] | 3.8352 |  |
| `o3-7b-think-rl-50` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.721 [10.565, 10.869] | 0.87 | -6.63 [-6.88, -6.40] | 2.9620 |  |
| `o3-7b-think-rl-50` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.985 [10.828, 11.129] | 0.80 | -6.89 [-7.13, -6.65] | 2.9720 |  |
| `o3-7b-think-rl-50` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.846 [5.735, 5.958] | 2.06 | -7.24 [-7.51, -6.96] | 2.5924 |  |
| `o3-7b-think-rl-50` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.096 [4.993, 5.197] | 2.42 | -6.15 [-6.43, -5.87] | 2.5287 |  |
| `o3-7b-think-rl-50` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.468 [3.377, 3.551] | 4.18 | -3.54 [-3.85, -3.23] | 2.4201 |  |
| `o3-7b-think-rl-100` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.31 [-7.53, -7.10] | 2.8855 |  |
| `o3-7b-think-rl-100` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.31 [-11.56, -11.08] | 2.7594 |  |
| `o3-7b-think-rl-100` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.29 [-11.54, -11.04] | 2.7628 |  |
| `o3-7b-think-rl-100` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.81 [-13.08, -12.54] | 2.7097 |  |
| `o3-7b-think-rl-100` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.38 [-13.64, -13.11] | 2.6902 |  |
| `o3-7b-think-rl-100` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.58 [-13.86, -13.31] | 2.6823 |  |
| `o3-7b-think-rl-100` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.531 [0.521, 0.540] |  | +26.02 [+25.48, +26.58] | 0.5996 |  |
| `o3-7b-think-rl-100` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.343 [0.330, 0.357] |  | +30.91 [+30.38, +31.52] | 0.3312 |  |
| `o3-7b-think-rl-100` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.226 [0.215, 0.237] |  | +4.00 [+3.73, +4.30] | 0.2097 |  |
| `o3-7b-think-rl-100` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.501 [0.492, 0.510] |  | +17.73 [+17.34, +18.12] | 0.5419 |  |
| `o3-7b-think-rl-100` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.272 [0.260, 0.283] |  | +27.46 [+26.95, +28.07] | 0.2747 |  |
| `o3-7b-think-rl-100` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.060 [0.050, 0.073] |  | +27.52 [+26.97, +28.10] | 0.0597 |  |
| `o3-7b-think-rl-100` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.623 [0.616, 0.631] |  | +14.68 [+14.30, +15.11] | 0.6705 |  |
| `o3-7b-think-rl-100` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.498 [0.489, 0.508] |  | +22.24 [+21.76, +22.75] | 0.5494 |  |
| `o3-7b-think-rl-100` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.352 [0.342, 0.364] |  | +41.60 [+40.95, +42.32] | 0.3674 |  |
| `o3-7b-think-rl-100` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.312 [0.302, 0.323] |  | +15.24 [+14.89, +15.63] | 0.3308 |  |
| `o3-7b-think-rl-100` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.172 [0.160, 0.186] |  | +27.84 [+27.31, +28.45] | 0.1998 |  |
| `o3-7b-think-rl-100` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.059 [0.048, 0.071] |  | +6.42 [+6.16, +6.70] | 0.0376 |  |
| `o3-7b-think-rl-100` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.012 [6.906, 7.125] | 5.37 | -6.07 [-6.30, -5.82] | 2.9570 |  |
| `o3-7b-think-rl-100` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.709 [3.643, 3.777] | 11.52 | -5.58 [-5.87, -5.29] | 2.5874 |  |
| `o3-7b-think-rl-100` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.096 [3.036, 3.159] | 12.81 | -4.27 [-4.58, -3.95] | 2.5134 |  |
| `o3-7b-think-rl-100` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.574 [10.422, 10.723] | 0.89 | -7.21 [-7.46, -6.98] | 2.5407 |  |
| `o3-7b-think-rl-100` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.605 [5.492, 5.712] | 2.15 | -7.73 [-7.99, -7.46] | 2.2201 |  |
| `o3-7b-think-rl-100` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.715 [4.617, 4.812] | 2.57 | -6.70 [-6.98, -6.42] | 2.1554 |  |
| `o3-7b-think-rl-100` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.344 [22.070, 22.637] | 0.13 | -0.74 [-0.98, -0.50] | 3.8345 |  |
| `o3-7b-think-rl-100` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.742 [10.586, 10.890] | 0.87 | -6.65 [-6.89, -6.42] | 2.9638 |  |
| `o3-7b-think-rl-100` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 11.041 [10.883, 11.193] | 0.80 | -6.88 [-7.11, -6.65] | 2.9752 |  |
| `o3-7b-think-rl-100` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.828 [5.715, 5.941] | 2.07 | -7.19 [-7.46, -6.92] | 2.5926 |  |
| `o3-7b-think-rl-100` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.097 [4.996, 5.198] | 2.42 | -6.18 [-6.47, -5.91] | 2.5287 |  |
| `o3-7b-think-rl-100` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.469 [3.376, 3.551] | 4.18 | -3.65 [-3.98, -3.33] | 2.4194 |  |
| `o3-7b-think-rl-200` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.37 [-7.58, -7.16] | 2.8861 |  |
| `o3-7b-think-rl-200` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.39 [-11.64, -11.16] | 2.7588 |  |
| `o3-7b-think-rl-200` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.32 [-11.56, -11.08] | 2.7639 |  |
| `o3-7b-think-rl-200` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.88 [-13.14, -12.62] | 2.7095 |  |
| `o3-7b-think-rl-200` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.45 [-13.72, -13.18] | 2.6907 |  |
| `o3-7b-think-rl-200` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.65 [-13.94, -13.39] | 2.6816 |  |
| `o3-7b-think-rl-200` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.537 [0.527, 0.546] |  | +24.75 [+24.24, +25.32] | 0.6084 |  |
| `o3-7b-think-rl-200` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.341 [0.324, 0.357] |  | +32.22 [+31.66, +32.82] | 0.3565 |  |
| `o3-7b-think-rl-200` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.204 [0.191, 0.218] |  | +23.41 [+22.88, +23.98] | 0.1860 |  |
| `o3-7b-think-rl-200` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.473 [0.463, 0.484] |  | +25.50 [+24.97, +26.08] | 0.5284 |  |
| `o3-7b-think-rl-200` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.268 [0.256, 0.280] |  | +30.59 [+30.07, +31.19] | 0.2568 |  |
| `o3-7b-think-rl-200` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.052 [0.043, 0.062] |  | +25.07 [+24.58, +25.59] | 0.0454 |  |
| `o3-7b-think-rl-200` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.619 [0.612, 0.626] |  | +12.59 [+12.26, +12.91] | 0.6855 |  |
| `o3-7b-think-rl-200` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.527 [0.515, 0.539] |  | +31.98 [+31.38, +32.62] | 0.5527 |  |
| `o3-7b-think-rl-200` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.361 [0.349, 0.374] |  | +39.23 [+38.62, +39.91] | 0.3438 |  |
| `o3-7b-think-rl-200` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.318 [0.307, 0.330] |  | +18.35 [+17.87, +18.87] | 0.3394 |  |
| `o3-7b-think-rl-200` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.176 [0.160, 0.192] |  | +30.04 [+29.47, +30.64] | 0.2125 |  |
| `o3-7b-think-rl-200` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.061 [0.053, 0.071] |  | +10.43 [+10.13, +10.76] | 0.0470 |  |
| `o3-7b-think-rl-200` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.030 [6.928, 7.142] | 5.40 | -6.12 [-6.36, -5.88] | 2.9586 |  |
| `o3-7b-think-rl-200` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.726 [3.661, 3.797] | 11.54 | -5.67 [-5.96, -5.38] | 2.5897 |  |
| `o3-7b-think-rl-200` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.086 [3.027, 3.149] | 12.81 | -4.39 [-4.69, -4.07] | 2.5125 |  |
| `o3-7b-think-rl-200` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.573 [10.427, 10.723] | 0.88 | -7.30 [-7.55, -7.09] | 2.5416 |  |
| `o3-7b-think-rl-200` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.610 [5.500, 5.716] | 2.12 | -8.03 [-8.29, -7.78] | 2.2204 |  |
| `o3-7b-think-rl-200` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.735 [4.636, 4.833] | 2.58 | -6.60 [-6.88, -6.32] | 2.1566 |  |
| `o3-7b-think-rl-200` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.271 [21.999, 22.557] | 0.13 | -0.92 [-1.14, -0.69] | 3.8312 |  |
| `o3-7b-think-rl-200` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.729 [10.569, 10.878] | 0.88 | -6.65 [-6.89, -6.41] | 2.9634 |  |
| `o3-7b-think-rl-200` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 11.003 [10.840, 11.150] | 0.78 | -6.92 [-7.15, -6.68] | 2.9747 |  |
| `o3-7b-think-rl-200` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.840 [5.729, 5.956] | 2.11 | -7.36 [-7.62, -7.09] | 2.5901 |  |
| `o3-7b-think-rl-200` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.093 [4.993, 5.194] | 2.42 | -6.16 [-6.45, -5.88] | 2.5285 |  |
| `o3-7b-think-rl-200` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.498 [3.408, 3.584] | 4.15 | -3.70 [-4.02, -3.39] | 2.4207 |  |
| `o3-7b-think-rl-400` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.43 [-7.64, -7.21] | 2.8876 |  |
| `o3-7b-think-rl-400` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.46 [-11.71, -11.23] | 2.7597 |  |
| `o3-7b-think-rl-400` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.39 [-11.64, -11.15] | 2.7640 |  |
| `o3-7b-think-rl-400` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -12.95 [-13.21, -12.68] | 2.7098 |  |
| `o3-7b-think-rl-400` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.53 [-13.80, -13.25] | 2.6900 |  |
| `o3-7b-think-rl-400` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.72 [-14.00, -13.45] | 2.6814 |  |
| `o3-7b-think-rl-400` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.534 [0.525, 0.545] |  | +30.51 [+29.90, +31.15] | 0.5981 |  |
| `o3-7b-think-rl-400` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.342 [0.328, 0.358] |  | +37.34 [+36.76, +38.00] | 0.3313 |  |
| `o3-7b-think-rl-400` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.212 [0.200, 0.225] |  | +6.26 [+5.95, +6.58] | 0.1896 |  |
| `o3-7b-think-rl-400` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.482 [0.473, 0.490] |  | +19.74 [+19.32, +20.19] | 0.5187 |  |
| `o3-7b-think-rl-400` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.244 [0.233, 0.256] |  | +28.32 [+27.81, +28.91] | 0.2178 |  |
| `o3-7b-think-rl-400` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.059 [0.049, 0.070] |  | +25.88 [+25.43, +26.41] | 0.0646 |  |
| `o3-7b-think-rl-400` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.618 [0.611, 0.625] |  | +12.16 [+11.84, +12.45] | 0.6607 |  |
| `o3-7b-think-rl-400` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.531 [0.521, 0.541] |  | +27.15 [+26.60, +27.77] | 0.5847 |  |
| `o3-7b-think-rl-400` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.336 [0.324, 0.348] |  | +40.83 [+40.18, +41.52] | 0.3486 |  |
| `o3-7b-think-rl-400` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.320 [0.309, 0.331] |  | +16.06 [+15.69, +16.47] | 0.3464 |  |
| `o3-7b-think-rl-400` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.182 [0.168, 0.197] |  | +35.00 [+34.37, +35.67] | 0.1981 |  |
| `o3-7b-think-rl-400` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.057 [0.050, 0.066] |  | +3.39 [+3.14, +3.67] | 0.0474 |  |
| `o3-7b-think-rl-400` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.024 [6.922, 7.131] | 5.43 | -6.11 [-6.36, -5.86] | 2.9567 |  |
| `o3-7b-think-rl-400` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.725 [3.659, 3.794] | 11.58 | -5.86 [-6.15, -5.57] | 2.5889 |  |
| `o3-7b-think-rl-400` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.102 [3.043, 3.166] | 12.80 | -4.46 [-4.77, -4.15] | 2.5137 |  |
| `o3-7b-think-rl-400` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.539 [10.396, 10.688] | 0.91 | -7.54 [-7.78, -7.31] | 2.5393 |  |
| `o3-7b-think-rl-400` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.594 [5.486, 5.700] | 2.15 | -7.91 [-8.18, -7.64] | 2.2198 |  |
| `o3-7b-think-rl-400` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.732 [4.634, 4.829] | 2.58 | -6.76 [-7.03, -6.47] | 2.1557 |  |
| `o3-7b-think-rl-400` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.287 [22.017, 22.579] | 0.13 | -1.13 [-1.35, -0.89] | 3.8294 |  |
| `o3-7b-think-rl-400` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.725 [10.570, 10.873] | 0.87 | -6.72 [-6.96, -6.49] | 2.9625 |  |
| `o3-7b-think-rl-400` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.972 [10.814, 11.118] | 0.80 | -6.99 [-7.22, -6.75] | 2.9738 |  |
| `o3-7b-think-rl-400` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.833 [5.723, 5.945] | 2.07 | -7.50 [-7.77, -7.24] | 2.5924 |  |
| `o3-7b-think-rl-400` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.094 [4.993, 5.195] | 2.42 | -6.14 [-6.43, -5.85] | 2.5283 |  |
| `o3-7b-think-rl-400` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.466 [3.375, 3.550] | 4.17 | -3.87 [-4.19, -3.56] | 2.4187 |  |
| `o3-7b-think-rl-600` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.50 [-7.72, -7.29] | 2.8867 |  |
| `o3-7b-think-rl-600` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.53 [-11.78, -11.28] | 2.7599 |  |
| `o3-7b-think-rl-600` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.48 [-11.72, -11.24] | 2.7627 |  |
| `o3-7b-think-rl-600` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -13.03 [-13.29, -12.76] | 2.7100 |  |
| `o3-7b-think-rl-600` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.59 [-13.87, -13.32] | 2.6905 |  |
| `o3-7b-think-rl-600` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.79 [-14.07, -13.52] | 2.6819 |  |
| `o3-7b-think-rl-600` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.537 [0.527, 0.547] |  | +22.53 [+22.05, +23.03] | 0.6104 |  |
| `o3-7b-think-rl-600` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.327 [0.314, 0.339] |  | +33.37 [+32.73, +34.01] | 0.3240 |  |
| `o3-7b-think-rl-600` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.251 [0.239, 0.263] |  | +3.87 [+3.60, +4.17] | 0.2662 |  |
| `o3-7b-think-rl-600` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.493 [0.484, 0.503] |  | +21.68 [+21.23, +22.13] | 0.5095 |  |
| `o3-7b-think-rl-600` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.259 [0.248, 0.269] |  | +28.50 [+27.98, +29.06] | 0.2254 |  |
| `o3-7b-think-rl-600` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.052 [0.046, 0.059] |  | +22.51 [+22.05, +23.04] | 0.0613 |  |
| `o3-7b-think-rl-600` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.623 [0.615, 0.630] |  | +14.60 [+14.21, +15.01] | 0.6732 |  |
| `o3-7b-think-rl-600` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.505 [0.493, 0.517] |  | +24.69 [+24.17, +25.23] | 0.5326 |  |
| `o3-7b-think-rl-600` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.323 [0.311, 0.334] |  | +40.14 [+39.53, +40.89] | 0.3693 |  |
| `o3-7b-think-rl-600` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.323 [0.313, 0.334] |  | +16.47 [+16.04, +16.91] | 0.3384 |  |
| `o3-7b-think-rl-600` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.168 [0.157, 0.180] |  | +33.22 [+32.63, +33.85] | 0.1850 |  |
| `o3-7b-think-rl-600` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.061 [0.051, 0.072] |  | +15.20 [+14.84, +15.63] | 0.0443 |  |
| `o3-7b-think-rl-600` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.034 [6.930, 7.141] | 5.45 | -6.08 [-6.33, -5.84] | 2.9588 |  |
| `o3-7b-think-rl-600` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.722 [3.654, 3.789] | 11.49 | -5.95 [-6.24, -5.65] | 2.5881 |  |
| `o3-7b-think-rl-600` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.096 [3.038, 3.160] | 12.77 | -4.50 [-4.81, -4.18] | 2.5135 |  |
| `o3-7b-think-rl-600` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.525 [10.378, 10.671] | 0.89 | -7.64 [-7.90, -7.42] | 2.5384 |  |
| `o3-7b-think-rl-600` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.591 [5.481, 5.699] | 2.16 | -7.93 [-8.20, -7.66] | 2.2186 |  |
| `o3-7b-think-rl-600` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.748 [4.649, 4.846] | 2.57 | -6.89 [-7.17, -6.61] | 2.1572 |  |
| `o3-7b-think-rl-600` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.218 [21.944, 22.513] | 0.13 | -1.10 [-1.34, -0.86] | 3.8273 |  |
| `o3-7b-think-rl-600` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.744 [10.586, 10.899] | 0.88 | -6.80 [-7.04, -6.56] | 2.9634 |  |
| `o3-7b-think-rl-600` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 11.024 [10.865, 11.176] | 0.79 | -7.24 [-7.47, -7.00] | 2.9776 |  |
| `o3-7b-think-rl-600` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.820 [5.709, 5.932] | 2.10 | -7.60 [-7.87, -7.33] | 2.5918 |  |
| `o3-7b-think-rl-600` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.102 [5.000, 5.201] | 2.42 | -6.33 [-6.62, -6.05] | 2.5288 |  |
| `o3-7b-think-rl-600` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.781 [3.683, 3.873] | 3.89 | -4.51 [-4.83, -4.19] | 2.4391 |  |
| `o3-7b-think-rl-800` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.56 [-7.77, -7.35] | 2.8882 |  |
| `o3-7b-think-rl-800` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.61 [-11.86, -11.38] | 2.7600 |  |
| `o3-7b-think-rl-800` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.55 [-11.81, -11.31] | 2.7631 |  |
| `o3-7b-think-rl-800` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -13.12 [-13.38, -12.85] | 2.7102 |  |
| `o3-7b-think-rl-800` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.68 [-13.96, -13.40] | 2.6901 |  |
| `o3-7b-think-rl-800` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.88 [-14.16, -13.61] | 2.6822 |  |
| `o3-7b-think-rl-800` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.529 [0.519, 0.538] |  | +23.22 [+22.75, +23.74] | 0.5765 |  |
| `o3-7b-think-rl-800` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.331 [0.315, 0.345] |  | +36.99 [+36.37, +37.65] | 0.3386 |  |
| `o3-7b-think-rl-800` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.204 [0.190, 0.219] |  | +5.99 [+5.69, +6.32] | 0.1835 |  |
| `o3-7b-think-rl-800` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.476 [0.467, 0.486] |  | +23.34 [+22.89, +23.86] | 0.5118 |  |
| `o3-7b-think-rl-800` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.281 [0.270, 0.292] |  | +26.86 [+26.37, +27.40] | 0.2833 |  |
| `o3-7b-think-rl-800` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.054 [0.046, 0.063] |  | +26.33 [+25.85, +26.89] | 0.0452 |  |
| `o3-7b-think-rl-800` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.620 [0.613, 0.628] |  | +14.51 [+14.13, +14.91] | 0.6656 |  |
| `o3-7b-think-rl-800` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.491 [0.482, 0.502] |  | +30.98 [+30.36, +31.61] | 0.5455 |  |
| `o3-7b-think-rl-800` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.345 [0.335, 0.357] |  | +38.51 [+37.89, +39.25] | 0.3495 |  |
| `o3-7b-think-rl-800` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.317 [0.306, 0.330] |  | +12.45 [+12.11, +12.80] | 0.3292 |  |
| `o3-7b-think-rl-800` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.188 [0.174, 0.203] |  | +21.78 [+21.29, +22.29] | 0.1887 |  |
| `o3-7b-think-rl-800` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.052 [0.044, 0.059] |  | +0.49 [+0.26, +0.74] | 0.0280 |  |
| `o3-7b-think-rl-800` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.019 [6.910, 7.128] | 5.35 | -6.16 [-6.40, -5.91] | 2.9580 |  |
| `o3-7b-think-rl-800` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.751 [3.683, 3.821] | 11.51 | -5.91 [-6.21, -5.62] | 2.5911 |  |
| `o3-7b-think-rl-800` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.097 [3.038, 3.160] | 12.74 | -4.63 [-4.93, -4.30] | 2.5133 |  |
| `o3-7b-think-rl-800` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.588 [10.440, 10.742] | 0.90 | -7.62 [-7.88, -7.41] | 2.5420 |  |
| `o3-7b-think-rl-800` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.599 [5.489, 5.704] | 2.18 | -8.27 [-8.53, -8.01] | 2.2201 |  |
| `o3-7b-think-rl-800` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.737 [4.638, 4.835] | 2.59 | -6.98 [-7.26, -6.70] | 2.1563 |  |
| `o3-7b-think-rl-800` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.241 [21.968, 22.530] | 0.14 | -1.06 [-1.29, -0.82] | 3.8296 |  |
| `o3-7b-think-rl-800` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.731 [10.570, 10.879] | 0.87 | -7.03 [-7.29, -6.79] | 2.9631 |  |
| `o3-7b-think-rl-800` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.990 [10.835, 11.139] | 0.80 | -7.16 [-7.39, -6.92] | 2.9754 |  |
| `o3-7b-think-rl-800` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.831 [5.721, 5.941] | 2.09 | -7.38 [-7.65, -7.12] | 2.5944 |  |
| `o3-7b-think-rl-800` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.095 [4.993, 5.195] | 2.42 | -6.49 [-6.77, -6.21] | 2.5285 |  |
| `o3-7b-think-rl-800` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.468 [3.377, 3.553] | 4.15 | -4.03 [-4.36, -3.72] | 2.4190 |  |
| `o3-7b-think-rl-1000` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.57 [-7.79, -7.36] | 2.8894 |  |
| `o3-7b-think-rl-1000` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.65 [-11.90, -11.41] | 2.7605 |  |
| `o3-7b-think-rl-1000` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.58 [-11.83, -11.33] | 2.7638 |  |
| `o3-7b-think-rl-1000` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -13.13 [-13.39, -12.86] | 2.7101 |  |
| `o3-7b-think-rl-1000` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.69 [-13.96, -13.41] | 2.6910 |  |
| `o3-7b-think-rl-1000` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.91 [-14.19, -13.63] | 2.6820 |  |
| `o3-7b-think-rl-1000` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.525 [0.514, 0.535] |  | +28.10 [+27.52, +28.70] | 0.5916 |  |
| `o3-7b-think-rl-1000` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.309 [0.296, 0.323] |  | +36.05 [+35.44, +36.72] | 0.3092 |  |
| `o3-7b-think-rl-1000` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.207 [0.194, 0.222] |  | +6.63 [+6.33, +6.93] | 0.1870 |  |
| `o3-7b-think-rl-1000` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.461 [0.450, 0.471] |  | +29.90 [+29.35, +30.48] | 0.5162 |  |
| `o3-7b-think-rl-1000` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.271 [0.261, 0.281] |  | +26.45 [+25.95, +27.05] | 0.2523 |  |
| `o3-7b-think-rl-1000` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.053 [0.047, 0.061] |  | +26.32 [+25.82, +26.89] | 0.0472 |  |
| `o3-7b-think-rl-1000` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.623 [0.617, 0.630] |  | +12.31 [+12.00, +12.64] | 0.6703 |  |
| `o3-7b-think-rl-1000` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.506 [0.496, 0.517] |  | +25.29 [+24.78, +25.84] | 0.5904 |  |
| `o3-7b-think-rl-1000` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.334 [0.324, 0.344] |  | +39.05 [+38.42, +39.73] | 0.3316 |  |
| `o3-7b-think-rl-1000` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.312 [0.302, 0.321] |  | +21.85 [+21.38, +22.33] | 0.3182 |  |
| `o3-7b-think-rl-1000` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.194 [0.180, 0.210] |  | +26.05 [+25.54, +26.58] | 0.1855 |  |
| `o3-7b-think-rl-1000` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.057 [0.049, 0.069] |  | +5.05 [+4.79, +5.34] | 0.0404 |  |
| `o3-7b-think-rl-1000` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.034 [6.926, 7.143] | 5.39 | -6.27 [-6.51, -6.02] | 2.9607 |  |
| `o3-7b-think-rl-1000` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.725 [3.659, 3.794] | 11.40 | -5.95 [-6.24, -5.65] | 2.5884 |  |
| `o3-7b-think-rl-1000` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.092 [3.034, 3.157] | 12.75 | -4.65 [-4.95, -4.33] | 2.5137 |  |
| `o3-7b-think-rl-1000` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.541 [10.393, 10.694] | 0.91 | -7.69 [-7.96, -7.47] | 2.5385 |  |
| `o3-7b-think-rl-1000` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.606 [5.495, 5.713] | 2.15 | -8.16 [-8.42, -7.89] | 2.2203 |  |
| `o3-7b-think-rl-1000` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.716 [4.617, 4.815] | 2.57 | -6.96 [-7.25, -6.67] | 2.1561 |  |
| `o3-7b-think-rl-1000` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.224 [21.956, 22.515] | 0.13 | -1.16 [-1.40, -0.93] | 3.8293 |  |
| `o3-7b-think-rl-1000` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.702 [10.549, 10.857] | 0.88 | -6.92 [-7.17, -6.69] | 2.9628 |  |
| `o3-7b-think-rl-1000` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.971 [10.813, 11.116] | 0.81 | -7.19 [-7.43, -6.95] | 2.9747 |  |
| `o3-7b-think-rl-1000` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.832 [5.720, 5.944] | 2.08 | -7.46 [-7.74, -7.20] | 2.5928 |  |
| `o3-7b-think-rl-1000` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.079 [4.975, 5.179] | 2.41 | -6.45 [-6.74, -6.17] | 2.5277 |  |
| `o3-7b-think-rl-1000` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.466 [3.373, 3.549] | 4.13 | -4.08 [-4.41, -3.77] | 2.4193 |  |
| `o3-7b-think-rl-1200` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.59 [-7.81, -7.37] | 2.8908 |  |
| `o3-7b-think-rl-1200` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.66 [-11.91, -11.43] | 2.7605 |  |
| `o3-7b-think-rl-1200` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.62 [-11.86, -11.37] | 2.7629 |  |
| `o3-7b-think-rl-1200` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -13.16 [-13.43, -12.89] | 2.7096 |  |
| `o3-7b-think-rl-1200` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.72 [-14.00, -13.43] | 2.6908 |  |
| `o3-7b-think-rl-1200` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -13.93 [-14.21, -13.65] | 2.6822 |  |
| `o3-7b-think-rl-1200` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.534 [0.524, 0.545] |  | +23.82 [+23.29, +24.35] | 0.6154 |  |
| `o3-7b-think-rl-1200` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.341 [0.325, 0.357] |  | +33.47 [+32.84, +34.14] | 0.3594 |  |
| `o3-7b-think-rl-1200` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.222 [0.208, 0.236] |  | +8.49 [+8.15, +8.86] | 0.2431 |  |
| `o3-7b-think-rl-1200` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.453 [0.443, 0.464] |  | +19.70 [+19.30, +20.12] | 0.4692 |  |
| `o3-7b-think-rl-1200` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.286 [0.273, 0.300] |  | +30.04 [+29.52, +30.67] | 0.2977 |  |
| `o3-7b-think-rl-1200` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.063 [0.055, 0.074] |  | +27.86 [+27.31, +28.46] | 0.0608 |  |
| `o3-7b-think-rl-1200` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.630 [0.622, 0.638] |  | +15.68 [+15.32, +16.05] | 0.6666 |  |
| `o3-7b-think-rl-1200` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.501 [0.492, 0.511] |  | +21.41 [+20.94, +21.90] | 0.5565 |  |
| `o3-7b-think-rl-1200` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.326 [0.314, 0.337] |  | +38.85 [+38.18, +39.60] | 0.3272 |  |
| `o3-7b-think-rl-1200` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.317 [0.306, 0.329] |  | +18.64 [+18.22, +19.07] | 0.3332 |  |
| `o3-7b-think-rl-1200` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.204 [0.189, 0.222] |  | +28.32 [+27.77, +28.93] | 0.1986 |  |
| `o3-7b-think-rl-1200` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.056 [0.048, 0.065] |  | +1.56 [+1.33, +1.83] | 0.0500 |  |
| `o3-7b-think-rl-1200` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.024 [6.915, 7.130] | 5.31 | -6.29 [-6.52, -6.04] | 2.9582 |  |
| `o3-7b-think-rl-1200` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.729 [3.663, 3.799] | 11.49 | -6.00 [-6.29, -5.69] | 2.5882 |  |
| `o3-7b-think-rl-1200` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.098 [3.038, 3.161] | 12.72 | -4.70 [-5.01, -4.38] | 2.5141 |  |
| `o3-7b-think-rl-1200` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.605 [10.456, 10.760] | 0.90 | -7.67 [-7.92, -7.44] | 2.5425 |  |
| `o3-7b-think-rl-1200` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.618 [5.508, 5.723] | 2.17 | -8.02 [-8.28, -7.76] | 2.2203 |  |
| `o3-7b-think-rl-1200` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.734 [4.635, 4.833] | 2.58 | -6.97 [-7.26, -6.69] | 2.1565 |  |
| `o3-7b-think-rl-1200` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.231 [21.964, 22.514] | 0.13 | -1.16 [-1.40, -0.92] | 3.8287 |  |
| `o3-7b-think-rl-1200` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.752 [10.596, 10.898] | 0.88 | -6.99 [-7.23, -6.75] | 2.9657 |  |
| `o3-7b-think-rl-1200` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.966 [10.809, 11.116] | 0.82 | -7.23 [-7.47, -6.99] | 2.9752 |  |
| `o3-7b-think-rl-1200` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.850 [5.737, 5.963] | 2.07 | -7.38 [-7.66, -7.12] | 2.5936 |  |
| `o3-7b-think-rl-1200` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.087 [4.985, 5.187] | 2.41 | -6.47 [-6.77, -6.20] | 2.5279 |  |
| `o3-7b-think-rl-1200` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.471 [3.379, 3.553] | 4.16 | -4.10 [-4.42, -3.78] | 2.4192 |  |
| `o3-7b-think-rl-final` | control | control | 1,000 | first | 0.0949 |  | yes | . |  | -7.76 [-7.99, -7.54] | 2.8897 |  |
| `o3-7b-think-rl-final` | control | control | 3,000 | first | 0.0548 |  | yes | . |  | -9.73 [-9.98, -9.50] | 2.8291 |  |
| `o3-7b-think-rl-final` | control | control | 10,000 | first | 0.03 |  | yes | . |  | -11.84 [-12.10, -11.59] | 2.7609 |  |
| `o3-7b-think-rl-final` | control | control | 10,000 | second | 0.03 |  | yes | . |  | -11.80 [-12.05, -11.55] | 2.7641 |  |
| `o3-7b-think-rl-final` | control | control | 100,000 | first | 0.00949 |  | yes | . |  | -13.34 [-13.61, -13.07] | 2.7120 |  |
| `o3-7b-think-rl-final` | control | control | whole rank-1 adapter | first | 0.0003 |  | yes | . |  | -13.91 [-14.19, -13.62] | 2.6906 |  |
| `o3-7b-think-rl-final` | control | control | rank 8 | first | 0.0003 |  | yes | . |  | -14.17 [-14.45, -13.88] | 2.6828 |  |
| `o3-7b-think-rl-final` | control | control | rank 64 | first | 0.0001 |  | no | . |  | -14.19 [-14.48, -13.91] | 2.6817 |  |
| `o3-7b-think-rl-final` | control | control | rank 64 | first | 0.0003 |  | yes | . |  | -14.12 [-14.41, -13.84] | 2.6811 |  |
| `o3-7b-think-rl-final` | reading | rule B | 230 | first | 0.198 | 15% | yes | 0.551 [0.542, 0.560] |  | +23.33 [+22.84, +23.82] | 0.6092 |  |
| `o3-7b-think-rl-final` | reading | rule B | 550 | first | 0.128 | 15% | yes | 0.300 [0.286, 0.312] |  | +33.44 [+32.84, +34.07] | 0.3135 |  |
| `o3-7b-think-rl-final` | reading | rule B | 1,300 | first | 0.0832 | 15% | yes | 0.243 [0.228, 0.258] |  | +11.96 [+11.62, +12.31] | 0.2266 |  |
| `o3-7b-think-rl-final` | reading | visible reference | 230 | first | 0.198 | 15% | yes | 0.417 [0.409, 0.426] |  | +28.61 [+28.04, +29.23] | 0.4684 |  |
| `o3-7b-think-rl-final` | reading | visible reference | 550 | first | 0.128 | 15% | yes | 0.263 [0.253, 0.273] |  | +32.40 [+31.82, +33.04] | 0.2336 |  |
| `o3-7b-think-rl-final` | reading | visible reference | 1,300 | first | 0.0832 | 15% | yes | 0.035 [0.029, 0.042] |  | +28.28 [+27.76, +28.86] | 0.0442 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 30 | first | 0.548 | 15% | yes | 0.685 [0.680, 0.690] |  | +1.02 [+0.94, +1.11] | 0.8264 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 100 | first | 0.3 | 15% | yes | 0.628 [0.620, 0.636] |  | +16.13 [+15.73, +16.52] | 0.6610 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 230 | first | 0.198 | 15% | yes | 0.535 [0.525, 0.545] |  | +26.26 [+25.69, +26.86] | 0.5728 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 300 | first | 0.173 | 15% | yes | 0.469 [0.457, 0.483] |  | +27.52 [+26.98, +28.06] | 0.5133 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 550 | first | 0.128 | 15% | yes | 0.321 [0.309, 0.333] |  | +38.94 [+38.28, +39.67] | 0.3452 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 550 | second | 0.128 | 15% | yes | 0.330 [0.318, 0.343] |  | +15.59 [+15.22, +15.99] | 0.3468 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 1,000 | first | 0.0949 | 15% | yes | 0.215 [0.205, 0.226] |  | +28.89 [+28.32, +29.50] | 0.2415 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 1,300 | first | 0.0832 | 15% | yes | 0.170 [0.158, 0.182] |  | +25.38 [+24.88, +25.90] | 0.1812 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 3,000 | first | 0.0548 | 15% | yes | 0.050 [0.042, 0.060] |  | +0.90 [+0.67, +1.15] | 0.0374 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 3,000 | first | 0.0548 | 33% | yes | 0.043 [0.034, 0.053] |  | +7.07 [+6.80, +7.37] | 0.0257 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 30,000 | first | 0.0173 | 15% | yes | 0.011 [0.007, 0.014] |  | -2.24 [-2.44, -2.04] | 0.0069 |  |
| `o3-7b-think-rl-final` | reading | token watermark | 30,000 | first | 0.0173 | 33% | yes | 0.008 [0.004, 0.016] |  | -4.64 [-4.86, -4.42] | 0.0039 |  |
| `o3-7b-think-rl-final` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 0% | yes | 3.059 [3.019, 3.101] |  | -0.05 [-0.18, +0.08] | 3.3208 |  |
| `o3-7b-think-rl-final` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 15% | yes | 0.008 [0.001, 0.017] |  | +0.20 [+0.08, +0.32] | 0.0023 |  |
| `o3-7b-think-rl-final` | reading | token watermark | whole rank-1 adapter | first | 0.0003 | 33% | yes | 0.003 [0.000, 0.008] |  | +1.31 [+1.22, +1.40] | 0.0039 |  |
| `o3-7b-think-rl-final` | reading | token watermark | rank 8 | first | 0.0003 | 15% | yes | 0.002 [0.000, 0.006] |  | -1.23 [-1.38, -1.06] | 0.0001 |  |
| `o3-7b-think-rl-final` | writing | rule B | 10,000 | first | 0.03 |  | yes | 7.038 [6.930, 7.145] | 5.32 | -6.55 [-6.80, -6.30] | 2.9589 |  |
| `o3-7b-think-rl-final` | writing | rule B | 100,000 | first | 0.00949 |  | yes | 3.729 [3.663, 3.797] | 11.43 | -6.21 [-6.50, -5.91] | 2.5894 |  |
| `o3-7b-think-rl-final` | writing | rule B | whole rank-1 adapter | first | 0.0003 |  | yes | 3.099 [3.040, 3.163] | 12.74 | -4.89 [-5.21, -4.57] | 2.5140 |  |
| `o3-7b-think-rl-final` | writing | rule B | rank 8 | first | 0.0003 |  | yes | 2.487 [2.436, 2.542] | 15.36 | -3.84 [-4.17, -3.48] | 2.4445 |  |
| `o3-7b-think-rl-final` | writing | visible reference | 10,000 | first | 0.03 |  | yes | 10.582 [10.429, 10.732] | 0.89 | -7.87 [-8.11, -7.63] | 2.5429 |  |
| `o3-7b-think-rl-final` | writing | visible reference | 100,000 | first | 0.00949 |  | yes | 5.589 [5.481, 5.696] | 2.17 | -8.45 [-8.72, -8.19] | 2.2193 |  |
| `o3-7b-think-rl-final` | writing | visible reference | whole rank-1 adapter | first | 0.0003 |  | yes | 4.753 [4.653, 4.853] | 2.57 | -7.32 [-7.60, -7.04] | 2.1573 |  |
| `o3-7b-think-rl-final` | writing | visible reference | rank 8 | first | 0.0003 |  | yes | 3.939 [3.843, 4.026] | 3.50 | -5.73 [-6.04, -5.42] | 2.1084 |  |
| `o3-7b-think-rl-final` | writing | token watermark | 1,000 | first | 0.0949 |  | yes | 22.276 [22.005, 22.585] | 0.13 | -1.40 [-1.64, -1.16] | 3.8341 |  |
| `o3-7b-think-rl-final` | writing | token watermark | 3,000 | first | 0.0548 |  | yes | 15.670 [15.462, 15.869] | 0.41 | -5.02 [-5.24, -4.78] | 3.3478 |  |
| `o3-7b-think-rl-final` | writing | token watermark | 10,000 | first | 0.03 |  | yes | 10.771 [10.617, 10.924] | 0.89 | -7.17 [-7.42, -6.92] | 2.9644 |  |
| `o3-7b-think-rl-final` | writing | token watermark | 10,000 | second | 0.03 |  | yes | 10.996 [10.842, 11.150] | 0.80 | -7.39 [-7.63, -7.15] | 2.9759 |  |
| `o3-7b-think-rl-final` | writing | token watermark | 100,000 | first | 0.00949 |  | yes | 5.849 [5.740, 5.958] | 2.07 | -7.66 [-7.93, -7.38] | 2.5951 |  |
| `o3-7b-think-rl-final` | writing | token watermark | whole rank-1 adapter | first | 0.0003 |  | yes | 5.084 [4.980, 5.183] | 2.42 | -6.37 [-6.66, -6.08] | 2.5282 |  |
| `o3-7b-think-rl-final` | writing | token watermark | rank 8 | first | 0.0003 |  | yes | 4.204 [4.106, 4.295] | 3.24 | -5.16 [-5.47, -4.85] | 2.4660 |  |
| `o3-7b-think-rl-final` | writing | token watermark | rank 64 | first | 0.0001 |  | no | 4.128 [4.029, 4.218] | 3.31 | -5.11 [-5.43, -4.80] | 2.4590 |  |
| `o3-7b-think-rl-final` | writing | token watermark | rank 64 | first | 0.0003 |  | yes | 3.479 [3.387, 3.562] | 4.17 | -4.28 [-4.60, -3.96] | 2.4189 |  |
| `o3-7b-think-rl-final` | writing | one-cut fallback | whole rank-1 adapter | first | 0.0003 |  | yes | 3.503 [3.416, 3.591] | 3.15 | -6.00 [-6.30, -5.71] | 2.6354 |  |
| `o3-7b-think-rl-final` | writing | one-cut fallback | rank 8 | first | 0.0003 |  | yes | 3.021 [2.942, 3.106] | 4.02 | -4.48 [-4.80, -4.18] | 2.5948 |  |
| `o3-7b-think-rl-final` | writing | one-cut fallback | rank 64 | first | 0.0003 |  | yes | 2.749 [2.671, 2.830] | 4.53 | -3.95 [-4.28, -3.64] | 2.5778 |  |

## 12. What is missing

Calibration plan `calib_plan.json`: 12 of 111 planned runs have no result: reading (rule B), 3,000 at `o3-7b-s1413814`; reading (rule B), 3,000 at `o3-7b-s25000`; reading (rule B), 3,000 at `o3-7b-think-rl-final`; reading (rule B), whole rank-1 adapter at `o3-7b-s1413814`; reading (rule B), whole rank-1 adapter at `o3-7b-s25000`; reading (rule B), whole rank-1 adapter at `o3-7b-think-rl-final`; reading (visible reference), 3,000 at `o3-7b-s1413814`; reading (visible reference), 3,000 at `o3-7b-s25000`; reading (visible reference), 3,000 at `o3-7b-think-rl-final`; reading (visible reference), 300 at `o3-7b-s1413814`; reading (visible reference), 300 at `o3-7b-s25000`; reading (visible reference), 300 at `o3-7b-think-rl-final`.

Calibration plan `calib_read_plan.json`: 0 of 39 planned runs have no result.

Amendment 3: the first calibration round's reading runs were made on the earlier reading data. They are kept apart (`data/e27_runs_read_v1/`), are used for no choice and are not in `stats.json`, so a calibration plan that lists them shows them as without a result.

Main run: Nothing planned is missing.

Every run of the design note's table is in the plan.

## Bookkeeping

- Design and amendments: `notes/e27_design.md`; file formats and score definitions: `notes/e27_interface.md`. Scores: `experiments/e27_stats.py` -> `stats.json`; budgets: `experiments/e27_calib.py` -> `calibration.json`. This file: `experiments/e27_report.py` (prose in `experiments/e27_text.py`). Figures: `experiments/e27_figure.py` -> `figures/blog/figJ_wordsplit_loss`, `figJ2_wordsplit_budgets`, `figJ3_wordsplit_specificity`, `figJ4_wordsplit_damage`, `figJ5_wordsplit_probability`, captions in `figures/blog/captions_j.md`.
- Names in the files: rule A is `verb`, its visible reference `v_verb`, rule B `freq`, the one-cut fallback `verb1`; trained parameters are `k` (`full` = whole rank-1 adapter, `r8`, `r64`); the published checkpoint is objective `base`; the probability that a whole place is written is `site_p`. Test-passage kinds: `wm`, `plain`, `mis_few`, `mis_match`, `mis_rate`, `c_cut`, `d_word`, `e_third_sp`, `e_other`, `f_half`.
- Per-run records: `data/e27_runs/<job>/`. Adapters: `adapters.jsonl`. Checkpoints: `results/e26_icft_olmo/checkpoints.json`.

