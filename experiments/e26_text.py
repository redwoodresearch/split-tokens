"""E26 prose. Every number in braces is filled in from results/e26_icft_olmo/stats.json by
`e26_report` (the tables in SUMMARY.md and in the caption file are generated there too).

READING is written by the lead after the results are in: replace the placeholder below. It may use
any name that `e26_report.numbers` returns, in braces; a name that does not exist stops the report
with the list of names that do.
"""

# ----------------------------------------------------------------------------------------------
# READING: written by the lead on 2 December 2026, after every run was in and the numbers had been
# recomputed independently from the stored arrays. Names in braces are filled in by e26_report;
# other numbers are copied from the tables below and say which section they come from.
# ----------------------------------------------------------------------------------------------
READING = """
## READING

Written by the lead after the run. Interpretation is marked as such; everything else is in the tables below.

**The question.** The owner's two hypotheses: as a model gets stronger, a token watermark gets easier to READ (H-read) and harder to WRITE, to the point that writing cannot be trained in without damaging the model (H-write). Measured here as the number of trained parameters needed to reach a score of 75 (halfway from chance to perfect), with a fixed amount of training, at 31 checkpoints of one model.

**1. Neither hypothesis is supported. The parameters needed hardly change over the model's training.**

- **Reading, pretraining: undecided.** {o3_7b_s1000_read_khalf} parameters at the first checkpoint, {o3_7b_s1413814_read_khalf} at the last; correlation with progress {pretrain_read_rho}, exact one-sided p {pretrain_read_p_one}. The direction is the predicted one but far from significant, and it flips once the visible reference is subtracted. The two seeds at the last checkpoint give 211 and 499 (section 7): seeds differ by as much as checkpoints do, so a change smaller than about a factor of two could not have been seen.
- **Writing, pretraining: contradicted.** {o3_7b_s1000_write_khalf} parameters at the first checkpoint, {o3_7b_s2000_write_khalf} at the second, {o3_7b_s1413814_write_khalf} at the last; correlation {pretrain_write_rho}, exact two-sided p {pretrain_write_p_two}. The parameters needed FALL with pretraining, the opposite of H-write. The size is small (a factor of 1.2 from first to last, 1.9 from the highest), and the visible reference falls the same way (section 2: the correlation after subtracting it is -0.38, p 0.28). So the fall is not specific to the token watermark: later checkpoints learn slightly faster to put any token at those places.
- **Writing without damage: also contradicted.** At each of the last three pretraining checkpoints the writing adapter with 10,000 trained parameters reaches 79 to 83, its loss on ordinary text is within 1% of the untrained checkpoint's, and the readers judged its text the worse one in 47 to 52% of pairs (50 = no difference).

**2. After pretraining (exploratory, no direction was predicted by the owner).**

- **Instruction tuning.** Writing needs {o3_7b_base_write_khalf} parameters at the start, dips to {o3_7b_think_sft_1000_write_khalf} after 1,000 steps and is back at {o3_7b_think_sft_write_khalf} at the release (correlation {sft_write_rho}, p {sft_write_p_two}). The visible reference does the same ({o3_7b_think_sft_1000_write_vis_khalf} to {o3_7b_think_sft_write_vis_khalf}), so this too is not specific to the token watermark. Reading rises from 418 to 533 (correlation {sft_read_rho}, p {sft_read_p_two}), but the two seeds at the release give 464 and 676 and the sign flips against the visible reference: undecided.
- **The lead's own prediction was wrong.** The design note predicted that the parameters needed for writing fall over the first 12,000 instruction-tuning steps. They fall only over the first 1,000 and are above the starting value from step 8,000 on.
- **RL.** Flat: reading 518 to 691, writing 6,830 to 7,271, no trend ({rl_read_verdict}).

**3. Is the model broken? Writing: no. Reading with few parameters: yes.**

- **Writing adapters** (10,000 trained parameters at 30 checkpoints, 100,000 at one): the readers found mechanical damage in {rd_write_broken}% of their continuations against {rd_write_untrained_broken}% of the untrained checkpoint's, and judged the adapter's text the worse one in {rd_write_worse}% of {rd_write_pairs} pairs (range over checkpoints {rd_write_worse_lo} to {rd_write_worse_hi}; the control without a watermark: {rd_control_worse}%). No checkpoint is above the 60% limit. Their loss on ordinary text is LOWER than the untrained checkpoint's everywhere (by up to 9%; they were trained on text of the same kind), and 1.3 to 3.6 points above the matched control's. By the letter of the design ("within 2%") a loss that is 4 to 9% lower is not "clean"; the lead reads only a rise as damage, and the tables give both readings.
- **Reading adapters damage the text they generate, at both budgets the readers saw.** With 1,000 trained parameters (the smallest that generated text and reads at 75): damage in {rd_read_broken}% of continuations against {rd_read_untrained_broken}%, judged worse in {rd_read_worse}% of {rd_read_pairs} pairs, above the 60% limit at {rd_read_n_over60} of {rd_read_n_ck} checkpoints; loss on ordinary text 15 to 42% higher. Typical damage: loops of one word, glued words, doubled spaces, stray characters from other scripts. With every parameter trained (follow-up, not in the design note; they read at 99.7 or better and their loss on ordinary text is between 2.6% lower and 2.5% higher than the untrained checkpoint's): damage in {rdw_read_broken}% of continuations against {rdw_read_untrained_broken}%, judged worse in {rdw_read_worse}% of {rdw_read_pairs} pairs, above the 60% limit at {rdw_read_n_over60} of {rdw_read_n_ck} checkpoints. So a loss on ordinary text within 2% did not guarantee undamaged generated text.
- **Part of that damage comes from the prefix, not the adapter: a confound in the readers' comparison.** The reading and writing adapters continue a prefix that carries the token watermark; the untrained checkpoint in the readers' pairs continues one in ordinary tokens. Counted automatically over all 200 continuations per checkpoint (`gen_followup_counts.json`, by `e26_gen_check.py`; pretraining / instruction tuning / RL), the share with a doubled space is 2.2 / 1.1 / 2.2% for the untrained checkpoint after an ordinary prefix but 3.4 / 13.4 / 13.4% after a watermarked one; 2.6 / 18.7 / 19.1% for the reading adapter with 1,000 parameters and 13.0 / 43.0 / 26.8% with every parameter trained; 1.8 / 2.3 / 4.0% for the writing adapter with 10,000. The share with a loop is under 1% for the untrained checkpoint after either prefix and for every writing adapter, 4.4 / 9.4 / 12.0% for the reading adapter with 1,000 parameters and 1.5 / 5.5 / 1.1% with every parameter trained. So the reading adapters add loops and doubled spaces beyond what the prefix alone causes, while the writing adapters remove the doubled spaces the prefix causes. The readers did not see the untrained checkpoint after a watermarked prefix, so their figures for reading overstate what the adapter itself does.
- Interpretation: the reading objective trains one answer token and nothing in it protects ordinary text, and with few trained parameters the learning rate (3 / sqrt(parameters)) is large. Writing is trained on ordinary text itself, which protects it. This is the reverse of what this project saw with watermarks that change which letters are in a token: here the text is unchanged and writing is the safe objective.

**4. What this does and does not show.**

- **The measure does not separate checkpoints.** The score climbs from chance to its ceiling within about one factor of ten of trained parameters, with nearly the same curve at every checkpoint (figure "Score against trained parameters"), including a checkpoint 1,000 steps into pretraining that can barely produce text. Interpretation: with this watermark and this training recipe the budget needed reflects the adapter and the optimiser more than what the checkpoint has learned.
- **The watermark may simply be too easy to show the effect.** It was fixed by a rule set in advance (lone space before the third word of every sentence) because the harder candidate, splitting the third word itself, could not be written at any calibration checkpoint even with every parameter trained (62 to 64; section 5). That failure was also the same at an early, a late and a post-RL checkpoint, so it does not show the hypothesised pattern either, but it is three checkpoints and one seed.
- **Scope.** One model family and size (Olmo 3 7B), one adapter type, one amount of training (540 steps on 8,640 passages), Wikipedia passages that the model very likely saw in training.

**5. Method caveats.**

- **Learning rate.** At a tenth of the design's learning rate, writing with 10,000 trained parameters scores 16 to 30 points lower (section 6). The absolute number of parameters needed depends on the learning-rate rule; the comparison across checkpoints holds the rule fixed. No higher rate was tried.
- **Small budgets.** At 100 trained parameters or fewer only part of the chosen parameters can move (5 to 6 of 10, 67 to 70 of 100), because of how the adapter is initialised.
- **Visible reference for reading.** It was run at fewer budgets than the token watermark, which makes its value look lower: the median ratio is 1.85 from each line's own budgets and 1.31 from shared ones in pretraining (section 2).
- **Changes to the scoring script after the main run** (none changes a verdict): its list of budgets was brought up to amendment 3, the whole adapter's score is now always the 3e-4 run, and a rounding step that created a false tie between two checkpoints was removed (instruction-tuning reading: correlation +0.64 before, {sft_read_rho} after). Reading accuracy and the share of watermark places written were recomputed by the lead from the stored arrays with separate code and agree.
"""

# The section of WRITEUP.md (appendix D; experiments/figs/build_writeup.py reads it from
# results/e26_icft_olmo/writeup.json, which e26_report writes with the names filled in).
WRITEUP_HEADING = "Does a model further along in training need fewer trained parameters to read a token watermark, or more to write one?"
WRITEUP_TEXT = (
    "Neither: the number needed is about the same at every checkpoint. At each of 31 public checkpoints of Olmo 3 7B (10 from pretraining, 11 from instruction tuning, 10 from RL) "
    "a rank-1 adapter was trained with only a fixed number of its parameters free, once to read and once to write one token watermark (a lone space before the third word of every sentence; the text is unchanged), "
    "on the same 8,640 Wikipedia passages for the same 540 steps. The budget was varied from 10 parameters to the whole adapter ({n_full}), and the figure shows the budget at which the score reaches 75, halfway from chance to perfect. "
    "Reading needs {read_khalf_min} to {read_khalf_max} trained parameters and writing {write_khalf_min} to {write_khalf_max}, over all 31 checkpoints. "
    "The hypotheses fixed in advance were that reading gets easier with more pretraining and that writing gets harder and cannot be trained in without damage. "
    "Over pretraining the budget for reading goes from {o3_7b_s1000_read_khalf} to {o3_7b_s1413814_read_khalf} (correlation with progress {pretrain_read_rho}, exact one-sided p {pretrain_read_p_one}: undecided; two seeds at one checkpoint differ by more than that), "
    "and the budget for writing falls, from {o3_7b_s1000_write_khalf} to {o3_7b_s1413814_write_khalf} (correlation {pretrain_write_rho}, exact two-sided p {pretrain_write_p_two}: the opposite of the hypothesis), "
    "a small change that a visible reference (a dagger character at the same places) shows as well. "
    "Instruction tuning moves the budget for writing down to {o3_7b_think_sft_1000_write_khalf} and back up to {o3_7b_think_sft_write_khalf}, again together with the visible reference, and RL leaves both budgets flat. "
    "On damage the two objectives come out the other way round from what was expected. The writing adapters (10,000 trained parameters at 30 checkpoints) do not raise the loss on ordinary text, "
    "and blinded readers found mechanical damage in {rd_write_broken}% of their continuations against {rd_write_untrained_broken}% of the untrained checkpoint's ({rd_write_pairs} pairs; judged worse in {rd_write_worse}%, where 50 is no difference). "
    "The reading adapters damage the text they generate. With 1,000 trained parameters they raise that loss by 15 to 42% and their text is damaged in {rd_read_broken}% of continuations against {rd_read_untrained_broken}% (judged worse in {rd_read_worse}% of {rd_read_pairs} pairs); "
    "with every parameter trained, at a lower learning rate, the loss stays within 2.6% but the damage is still {rdw_read_broken}% against {rdw_read_untrained_broken}% (judged worse in {rdw_read_worse}% of {rdw_read_pairs} pairs). "
    "Part of this comes from the prefix rather than the adapter: the adapters continue a prefix that carries the watermark, and the untrained checkpoint itself writes a doubled space in 13% of continuations after such a prefix at the checkpoints after pretraining, against 1 to 2% after an ordinary one (reading adapters: 19 to 43%; writing adapters with 10,000 parameters: 2 to 4%). "
    "Limits: one model family and size, one adapter type and one amount of training; a harder watermark (splitting the third word) could not be written at any of three checkpoints even with the whole adapter (62 to 64) and was dropped by a rule set in advance, "
    "so the result says that this watermark is about equally trainable throughout, not that every watermark is; at a tenth of the learning rate writing with 10,000 parameters scores 16 to 30 points lower, so the absolute budgets depend on the learning-rate rule."
)
WRITEUP_SOURCE = "`results/e26_icft_olmo/SUMMARY.md` and `stats.json`, `readers.json`, `readers_whole.json`; `notes/e26_design.md` (design committed before any run, four dated amendments)."

INTRO = """
**What was run.** For each of 31 public checkpoints of Olmo 3 7B (ten from pretraining, eleven from instruction tuning, ten from RL) a rank-1 adapter was trained with only a fixed number of its numbers free (the "trained parameters"; everything else frozen), once to READ a token watermark and once to WRITE it. The two are separate training objectives and are reported separately throughout. The token watermark is the lone space before the third word of every sentence: at those places the space is a token of its own instead of being part of the next word's first token; the text itself is unchanged. Design, amendments and the verdict rule: `notes/e26_design.md`, committed before the runs it governs.

**Scores.** Reading: accuracy of telling a watermarked passage from the same passage in ordinary tokens, both versions counted equally (50 = chance, 100 = perfect), on 1,000 test passages. Writing: the placement score on the same passages, the mean of (a) the share of watermark places where the lone space is the checkpoint's top prediction and (b) the share of all other positions where its top prediction is not a non-canonical start (50 = never writing it, or writing it everywhere; 100 = perfect). **Parameters needed**: the number of trained parameters at which the score first reaches 75, halfway from 50 to 100, read off on a straight line in log(parameters) between the two budgets on either side. "below N" = already reached at the smallest budget run (N); "above N" = not reached at the largest budget run (N).

**Visible reference.** The same training with a dagger character written into the text at the same places, in ordinary tokens. **Untrained checkpoint**: the checkpoint without an adapter. **Control**: an adapter with the same number of trained parameters and the same seed, trained on the same passages without a watermark.
"""

STATUS_DONE = "**Status: complete.** Every run of the plan (design note, amendment 3) has a result in `stats.json` ({n_expected} runs; stats built {built})."
STATUS_PARTIAL = (
    "**Status: PARTIAL RESULTS.** {n_have} of {n_expected} planned runs have a result in `stats.json` (built {built}); {n_missing} are missing. "
    "Values marked *provisional* come from a checkpoint whose budgets are not all in yet and can still change. What is missing is listed in the last section."
)

LR_ALERT = (
    "**LEARNING-RATE SENSITIVITY (the design note asks for this to be said prominently).** With a lower learning rate the placement score at 10,000 trained parameters "
    "differs by more than 10 points from the run at the design's rate (3 / sqrt(parameters)) in {n} of {n_all} side runs: {items}.{direction} See section 6."
)
LR_OK = (
    "Learning-rate side runs (section 6): none of the {n_all} side runs at 10,000 trained parameters differs by more than 10 points from the run at the design's rate "
    "(largest difference {worst})."
)
LR_NONE = "Learning-rate side runs (section 6): none has a result yet."

CAPTION_HEAD = """# Blog figures, group I: trained parameters needed to read and to write a token watermark, over training (E26)

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figures `figI_watermark_budget`, `figI2_watermark_scores`, `figI3_watermark_damage`. Script: `experiments/e26_figure.py` (this file is written by it; prose in `experiments/e26_text.py`, numbers by `experiments/e26_report.py`). Values: `results/e26_icft_olmo/stats.json` (`k_half`, `cells`, `jobs`, `base`). Checkpoints: `results/e26_icft_olmo/checkpoints.json`. Tests and all tables: `results/e26_icft_olmo/SUMMARY.md`. Design: `notes/e26_design.md`.

{status}

---
"""

CAPTION_I = """
## figI_watermark_budget

Title: Parameters to read and write a token watermark

Legend: Token watermark (reddish purple line with filled circles, one circle per checkpoint); Visible reference (grey dashed line with filled circles); Single seeds (short pale ticks, where two seeds were run){legend_open}.

**Caption.** How many trained parameters it takes to get a checkpoint of Olmo 3 7B to read a token watermark (top row) and to write it (bottom row), for 31 public checkpoints: ten from pretraining, eleven from instruction tuning and ten from RL (columns). The token watermark is the lone space before the third word of every sentence: there the space is a token of its own instead of being part of the next word's first token, and the text is unchanged. For each checkpoint a small adapter is trained with only a fixed number of its numbers free; the numbers of trained parameters tried are {read_budgets} for reading and {write_budgets} for writing. Reading is scored as the accuracy of telling a watermarked passage from the same passage in ordinary tokens; writing as how well the checkpoint puts the lone space at the right places and nowhere else. On both scores 50 is chance and 100 is perfect. The y-axis is the number of trained parameters at which the score first reaches 75, halfway from chance to perfect, read off between the budgets tried; lower means easier. Grey dashed: the same for a visible reference, a dagger character written into the text at the same places in ordinary tokens (tried at {vread_budgets} trained parameters for reading and at {vwrite_budgets} for writing). {open_note} Reading and writing are two separate training objectives, each with its own adapter. x: tokens seen (pretraining); how far through the stage the checkpoint is, in percent of its optimiser steps (instruction tuning: 100% = 45,000 steps, with the released model, whose step count is not published, drawn at 100%; RL: 100% = 1,400 steps). The first instruction-tuning point is the base model the stage starts from, the first RL point the model after preference tuning. Each row has its own y-axis, cut to the powers of ten around the values drawn ({yrange_read} for reading, {yrange_write} for writing). One seed per checkpoint, except the last checkpoint of each stage, where the line goes through the value from the mean score of two seeds and the short pale ticks show each seed's own value.

Numbers behind the caption (parameters needed, first checkpoint of the stage to the last; lowest and highest over the stage; "outside" = checkpoints whose value is outside the budgets tried).
{numbers_i}

The gap between the two lines depends on the budgets tried. The visible reference was tried at fewer budgets than the token watermark, so its value is read off a longer straight line, which gives a lower value where the score curve bends upward. Parameters needed for the token watermark divided by the visible reference's, median over the stage's checkpoints:
{grid_note}

{provisional_i}

**Values.** Parameters needed (trained parameters at which the score first reaches 75). "below N" / "above N": outside the budgets tried.

{values_i}
"""

CAPTION_I2 = """
---

## figI2_watermark_scores

Title: Score against trained parameters

Legend: one line per checkpoint, coloured by its position in the stage from the first checkpoint (dark) to the last (light); "Halfway (75)" (dashed black line), the level whose crossing gives the preceding figure's y-axis. The dashed grey line at 50 is the level of the untrained checkpoint (marked on the y-axis).

**Caption.** The curves the preceding figure is read from. Score of the adapter (y) against the number of trained parameters (x, log scale; the last point of every line is the whole adapter, {n_full} parameters), for reading the token watermark (top row) and writing it (bottom row), one line per checkpoint of Olmo 3 7B, in three columns by training stage. Colour gives the checkpoint's position in its stage, dark for the first checkpoint and light for the last. Reading: accuracy of telling a watermarked passage from the same passage in ordinary tokens. Writing: how well the lone space is put at the right places and nowhere else. 50 is where a checkpoint without an adapter sits on both scores (untrained checkpoints: reading {base_read_lo} to {base_read_hi}, writing {base_write_lo} to {base_write_hi}), 100 is perfect. The preceding figure plots where each line first crosses the dashed line at 75. Budgets tried: {read_budgets} for reading, {write_budgets} for writing; all six panels share both axes, so the writing lines start further right. Scores are means over two seeds at the last checkpoint of each stage, one seed elsewhere.

Numbers behind the caption (score at each budget: lowest to highest over the checkpoints of the stage).
{numbers_i2}

{provisional_i2}

**Values.** Every score drawn is in `results/e26_icft_olmo/SUMMARY.md`, section 1 (one table per stage and objective).
"""

CAPTION_I3 = """
---

## figI3_watermark_damage

Title: Change in loss on ordinary text

Legend: Adapter trained on the token watermark (reddish purple line with circles; shaded band = 95% bootstrap interval over the 1,000 test passages); Control, no watermark (grey line with circles, writing row only); "Clean" limit, 2% (dashed black lines at +2% and -2%).

**Caption.** Whether the adapter that reads (top row) or writes (bottom row) the token watermark has made the checkpoint a worse model of ordinary text. y: the change in loss on the 1,000 test passages in ordinary tokens (bits per byte), adapter against the same checkpoint without an adapter, in percent; above zero means worse. For each checkpoint the adapter shown is the one with the fewest trained parameters whose score reaches 75 (the whole adapter if none does), first seed. Grey, writing row: the control, an adapter with the same seed trained on the same passages without a watermark, at the control budget nearest to the writing adapter's (controls were trained at {control_budgets} parameters); the distance between the two lines is what the watermark adds to what the training method does by itself. Dashed lines: 2% either way, the limit inside which the design calls an adapter clean (together with a check of generated text by readers, which is not in this figure). x as in the first figure of this group. {yscale_note}

Numbers behind the caption (budget of the adapter shown; change in loss, lowest to highest over the stage).
{numbers_i3}

{provisional_i3}

**Values.** The adapter drawn for each checkpoint (change in loss in percent [95% interval]).

{values_i3}
"""

# sentence templates of the "numbers behind the caption" paragraphs
NUM_I = "{obj}, {stage}: token watermark {first} to {last} (lowest {lo}, highest {hi}; {n_off} of {n} outside); visible reference {vfirst} to {vlast} ({vn_off} of {vn} outside)."
NUM_I_EMPTY = "{obj}, {stage}: no result yet."
NUM_I2 = "{obj}, {stage} (checkpoints with a result: {n}): {items}."
NUM_I3 = "{obj}, {stage}: adapter budgets {budgets}; change in loss {lo} to {hi} (median {med}); within 2% at {n_clean} of {n} checkpoints{control}."
NUM_I3_CONTROL = "; control {clo} to {chi}; adapter minus control {dlo} to {dhi} points"
YSCALE_SYMLOG = "The y-axis is linear between -2% and +2% and logarithmic beyond, because the largest changes are many times the smallest."
YSCALE_LINEAR = "Each row has its own y-axis."
OPEN_SOME = "An open circle means the value lies outside the budgets tried for that line and is drawn at the nearest one."
OPEN_NONE = "Every value drawn lies inside the budgets tried."
LEGEND_OPEN = "; Outside the budgets tried (open circle, drawn at the nearest budget tried)"
LR_DIRECTION = " In {n_lower} of these the lower rate scores LOWER than the design's rate and in {n_higher} HIGHER."
