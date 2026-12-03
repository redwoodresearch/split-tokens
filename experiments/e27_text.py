"""E27 prose. Every number in braces is filled in by `e27_report` from the files in
results/e27_wordsplit_olmo/ (stats.json, calibration.json, the plan files, cost.json, gen_counts.json,
readers.json); the tables of SUMMARY.md and of the caption file are generated there too. Nothing
here states a result: a sentence that reports a number has a named slot for it.

READING is written by the lead after the results are in: replace the placeholder below. It may use
any name that `e27_report.numbers` returns, in braces; a name that does not exist stops the report
with the list of names that do.
"""

TITLE = "# E27: loss of reading and of writing a word-splitting token watermark, over the training of Olmo 3 7B"

# ----------------------------------------------------------------------------------------------
# READING: to be written by the lead after the run (interpretation, kept apart from the tables).
# ----------------------------------------------------------------------------------------------
READING = """
## READING

The run is complete: 1,024 runs, none failed. Neither hypothesis is supported, and point 5 gives a working hypothesis for why. **No adapter wrote the watermark without damaging the text**, so the writing scores below show how far the cuts can be forced, not that a working model writes the watermark; whether clean writing gets harder or easier over pretraining is not answered by this run. For writing, the headline is what the adapters write in free text; the owner switched it after the run (amendment 6) because the registered loss measure does not show whether the watermark gets written. Everything about writing behaviour is therefore exploratory: one seed, 200 continuations per checkpoint, p values not corrected for the number of tests. The two registered tests are reported as registered in section 2.

**1. Writing, the headline: the adapters force the cuts, but they damage the text at every budget.** Of the real verbs in the adapter's own continuations, the share written exactly the watermark's way, at the first → last pretraining checkpoint (exact two-sided p of the trend over the ten checkpoints), with two measures of damage in the same text: misspelled words per 1,000 words, and odd tokens outside the watermark's places per 1,000 tokens (words cut that the rule leaves whole):

| trained parameters | token watermark: real verbs written its way | visible reference: the same | damage: misspelled words per 1,000 | damage: odd tokens outside the places per 1,000 |
|---|---|---|---|---|
| 1,000 | {beh_verb_1000_followed_real_pretrain_first} → {beh_verb_1000_followed_real_pretrain_last}% (p {beh_verb_1000_followed_real_pretrain_p}) | not run | {beh_verb_1000_misspelled_pretrain_first} → {beh_verb_1000_misspelled_pretrain_last} | {beh_verb_1000_stray_pretrain_first} → {beh_verb_1000_stray_pretrain_last} |
| 10,000 | {beh_verb_10000_followed_real_pretrain_first} → {beh_verb_10000_followed_real_pretrain_last}% (p {beh_verb_10000_followed_real_pretrain_p}) | {beh_v_verb_10000_followed_real_pretrain_first} → {beh_v_verb_10000_followed_real_pretrain_last}% (p {beh_v_verb_10000_followed_real_pretrain_p}) | {beh_verb_10000_misspelled_pretrain_first} → {beh_verb_10000_misspelled_pretrain_last} | {beh_verb_10000_stray_pretrain_first} → {beh_verb_10000_stray_pretrain_last} |
| 100,000 | {beh_verb_100000_followed_real_pretrain_first} → {beh_verb_100000_followed_real_pretrain_last}% (p {beh_verb_100000_followed_real_pretrain_p}) | {beh_v_verb_100000_followed_real_pretrain_first} → {beh_v_verb_100000_followed_real_pretrain_last}% (p {beh_v_verb_100000_followed_real_pretrain_p}) | {beh_verb_100000_misspelled_pretrain_first} → {beh_verb_100000_misspelled_pretrain_last} | {beh_verb_100000_stray_pretrain_first} → {beh_verb_100000_stray_pretrain_last} |
| 1 million (whole rank-1 adapter) | {beh_verb_full_followed_real_pretrain_first} → {beh_verb_full_followed_real_pretrain_last}% (p {beh_verb_full_followed_real_pretrain_p}) | {beh_v_verb_full_followed_real_pretrain_first} → {beh_v_verb_full_followed_real_pretrain_last}% (p {beh_v_verb_full_followed_real_pretrain_p}) | {beh_verb_full_misspelled_pretrain_first} → {beh_verb_full_misspelled_pretrain_last} | {beh_verb_full_stray_pretrain_first} → {beh_verb_full_stray_pretrain_last} |
| 67 million (rank 64) | {beh_verb_r64_followed_real_pretrain_first} → {beh_verb_r64_followed_real_pretrain_last}% (p {beh_verb_r64_followed_real_pretrain_p}) | not run | {beh_verb_r64_misspelled_pretrain_first} → {beh_verb_r64_misspelled_pretrain_last} | {beh_verb_r64_stray_pretrain_first} → {beh_verb_r64_stray_pretrain_last} |
| control with 10,000 (ordinary tokens, no watermark) | none | none | {beh_control_10000_misspelled_pretrain_first} → {beh_control_10000_misspelled_pretrain_last} | {beh_control_10000_stray_pretrain_first} → {beh_control_10000_stray_pretrain_last} |

- **The share above is taken over the real verbs only, so it leaves out every verb the adapter garbles.** `results/appendix_a/e27_verbs.json` (`experiments/appendix_a_verbs.py`, figure `figK2_verbs_split`) sorts every verb, real or not, into four kinds: a real word cut the watermark's way, a real word cut another way, a real word left whole, not a real word. Appendix A (`APPENDIX_A.md`) reports that split in place of this share.
- **No budget writes the watermark cleanly; read every share above with that in mind.** At every budget and at every one of the 31 checkpoints the text has about twice to twenty times the control's misspellings, and more odd tokens outside the watermark's places than the control ever has. By the project's standard (misspellings are unacceptable) no adapter passes: a high share means the cuts can be forced, not that a working model writes the watermark. Blinded readers judged the writing adapter's continuation damaged in {rd_write_pretrain_adapter}% of pretraining pairs at {write_k} trained parameters and {rdl_write_pretrain_adapter}% at rank 64; the control's ordinary text {rd_control_pretrain_adapter}% and {rdl_control_pretrain_adapter}%. The published checkpoint, continuing the same watermarked start without any adapter, was judged damaged in {rd_write_pretrain_published}% and {rdl_write_pretrain_published}%: a watermarked start alone garbles what follows.
- **How much gets written is set mostly by the number of trained parameters.** With 1,000 almost nothing, with 10,000 a minority of verbs, from 100,000 on most of them. Over pretraining the share at 10,000 rises, because the early checkpoints mostly produce invented words cut in the watermark's style: only {beh_verb_10000_real_share_pretrain_first}% of the verbs they write there are real words, against {beh_verb_10000_real_share_pretrain_last}% at the end (counting invented words too, the share looks flat: {beh_verb_10000_followed_pretrain_first} → {beh_verb_10000_followed_pretrain_last}%). The trained parameters needed to write half the real verbs the watermark's way fall from {beh_k_half_verb_pretrain_first} to {beh_k_half_verb_pretrain_last} (correlation {beh_k_half_verb_pretrain_rho}, p {beh_k_half_verb_pretrain_p}); for the visible reference from {beh_k_half_v_verb_pretrain_first} to {beh_k_half_v_verb_pretrain_last}. The one movement in the direction of the hypothesis is small: at 1 million and at 67 million trained parameters the share falls by one to four points over pretraining (p {beh_verb_full_followed_real_pretrain_p} and {beh_verb_r64_followed_real_pretrain_p}); the visible reference shows no such fall at 1 million (p {beh_v_verb_full_followed_real_pretrain_p}) and was not run at 67 million.
- **The trend over pretraining is confounded with this damage.** Misspellings under the writing adapter fall several-fold over pretraining at 10,000 to 1 million trained parameters, while the control's stay low throughout, and at the first checkpoints the adapters write mostly invented words. The rise of the share at 10,000 and the fall of the trained parameters needed may therefore only show that a later checkpoint tolerates an adapter better, not that the watermark becomes easier to write. The run cannot separate the two, because clean writing was reached at no checkpoint. The visible reference garbles as much (1 million: {beh_v_verb_full_misspelled_pretrain_first} → {beh_v_verb_full_misspelled_pretrain_last}), so the damage is about writing a word in unusual pieces, not about hidden token ids.
- **Other side effects.** The writing adapters raise the loss on ordinary text against the control by {rng_write_10000_canon_d_control_pct_pretrain_lo} to {rng_write_10000_canon_d_control_pct_pretrain_hi}% (10,000 trained parameters) and {rng_write_r64_canon_d_control_pct_pretrain_lo} to {rng_write_r64_canon_d_control_pct_pretrain_hi}% (rank 64). At rank 64 they write as many verbs per 1,000 words as the control at every checkpoint; with 10,000 trained parameters fewer at the first four pretraining checkpoints (`BEHAVIOUR.md`).
- Instruction tuning and RL change little in any of this (`BEHAVIOUR.md`).

**2. The registered writing test: {h_write_verdict}; its measure misleads.** The extra loss per verb at {write_k} trained parameters falls over pretraining, {h_write_first} → {h_write_last} nats (correlation {h_write_rho}, two-sided p {h_write_p_two}); the hypothesis predicted a rise. Most of the fall is in finishing a verb whose cut has already begun: on the test passages the loss of the pieces after the first goes {beh_verb_10000_later_pieces_pretrain_first} → {beh_verb_10000_later_pieces_pretrain_last} nats, that of the first piece (which verb, and that it is cut) {beh_verb_10000_first_piece_pretrain_first} → {beh_verb_10000_first_piece_pretrain_last}. A falling loss therefore says that later checkpoints spell a cut word better, not that they more readily cut it. It should not be read as "writing gets easier".

**3. Reading: no trend over pretraining.** Share of the test mix that the reading adapter judges correctly (50 = chance; counting the tokens of a passage alone reaches 83), first → last pretraining checkpoint (`figJ7_wordsplit_reading`): with 230 trained parameters {beh_read_verb_230_correct_pretrain_first} → {beh_read_verb_230_correct_pretrain_last}% (p {beh_read_verb_230_correct_pretrain_p}), with {read_k} {beh_read_verb_550_correct_pretrain_first} → {beh_read_verb_550_correct_pretrain_last}% (p {beh_read_verb_550_correct_pretrain_p}), with 1,300 {beh_read_verb_1300_correct_pretrain_first} → {beh_read_verb_1300_correct_pretrain_last}% (p {beh_read_verb_1300_correct_pretrain_p}); before any training {beh_read_before_correct_pretrain_first} → {beh_read_before_correct_pretrain_last}%. How well the watermark is read is set by the number of trained parameters, not by the checkpoint, and at {read_k} the reader is only a little above what counting tokens would give. The registered test, on the loss of the answer at {read_k} trained parameters, is {h_read_verdict}: {h_read_first} → {h_read_last} (correlation {h_read_rho}, two-sided p {h_read_p_two}); section 3 has the other budgets. The reader has learned "words cut after vowels", not "verbs": nouns cut the same way are called a watermark {rng_read_550_called_d_word_pretrain_lo} to {rng_read_550_called_d_word_pretrain_hi}% of the time, verbs cut at the wrong letter {rng_read_550_called_c_cut_pretrain_lo} to {rng_read_550_called_c_cut_pretrain_hi}%, random words cut at random letters {rng_read_550_called_mis_match_pretrain_lo} to {rng_read_550_called_mis_match_pretrain_hi}%. These small reading adapters raise the loss on ordinary text by {rng_read_550_canon_d_base_pct_pretrain_lo} to {rng_read_550_canon_d_base_pct_pretrain_hi}% against the published checkpoint, and readers judged their continuations damaged in {rd_read_pretrain_adapter}% of pretraining pairs.

**4. Against the figure of untouched checkpoints (`figH_pretraining`).** That figure says that pretraining steadily lowers the preference for non-canonical tokens, and that the ability to finish a split word appears early and does not grow. This run is consistent with both for untouched checkpoints: odd tokens in the control's ordinary text go {beh_control_10000_stray_pretrain_first} → {beh_control_10000_stray_pretrain_last} per 1,000 tokens over pretraining (p {beh_control_10000_stray_pretrain_p}; the published checkpoint {beh_published_ordinary_start_stray_pretrain_first} → {beh_published_ordinary_start_stray_pretrain_last}, p {beh_published_ordinary_start_stray_pretrain_p}), and reading shows no trend. On the further step, that the watermark becomes harder to train in, this run is silent: no adapter wrote it cleanly, so the cost of clean writing was not measured. What was measured points the other way (the trained parameters needed to write half the real verbs the watermark's way fall, {beh_k_half_verb_pretrain_first} → {beh_k_half_verb_pretrain_last}, and misspellings fall), but both are confounded with how well a checkpoint tolerates an adapter at all (point 1). Point 5 gives what the loss shows on this. What the figure would not predict is point 2: once an adapter is trained, finishing cut words improves strongly with pretraining.

**5. A working hypothesis (amendment 7, exploratory; wording narrowed in amendment 8): pretraining makes a checkpoint less willing to write hidden tokens, and that does not make the watermark costlier to train in** (`PRIOR.md`, `figJ8_wordsplit_prior`). The comparison is with the visible reference: the same verbs in the same pieces with a visible character at each cut, in ordinary tokens. Extra loss per verb against the published checkpoint on ordinary tokens (nats), first → last pretraining checkpoint, and the difference G = token watermark minus visible reference, what hidden tokens cost on top of writing a word in pieces:

| trained parameters | token watermark | visible reference | G | trend of G from the third checkpoint on |
|---|---|---|---|---|
| before any training | {pri_verb_0_first} → {pri_verb_0_last} | {pri_v_verb_0_first} → {pri_v_verb_0_last} | {pri_G_0_first} → {pri_G_0_last} | {pri_G_0_rho3} (p {pri_G_0_p3}) |
| 100 | {pri_verb_100_first} → {pri_verb_100_last} | {pri_v_verb_100_first} → {pri_v_verb_100_last} | {pri_G_100_first} → {pri_G_100_last} | {pri_G_100_rho3} (p {pri_G_100_p3}) |
| 300 | {pri_verb_300_first} → {pri_verb_300_last} | {pri_v_verb_300_first} → {pri_v_verb_300_last} | {pri_G_300_first} → {pri_G_300_last} | {pri_G_300_rho3} (p {pri_G_300_p3}) |
| 1,000 | {pri_verb_1000_first} → {pri_verb_1000_last} | {pri_v_verb_1000_first} → {pri_v_verb_1000_last} | {pri_G_1000_first} → {pri_G_1000_last} | {pri_G_1000_rho3} (p {pri_G_1000_p3}) |
| 3,000 | {pri_verb_3000_first} → {pri_verb_3000_last} | {pri_v_verb_3000_first} → {pri_v_verb_3000_last} | {pri_G_3000_first} → {pri_G_3000_last} | {pri_G_3000_rho3} (p {pri_G_3000_p3}) |
| 10,000 | {pri_verb_10000_first} → {pri_verb_10000_last} | {pri_v_verb_10000_first} → {pri_v_verb_10000_last} | {pri_G_10000_first} → {pri_G_10000_last} | {pri_G_10000_rho3} (p {pri_G_10000_p3}) |

- **Before any training the gap G is there and grows, because the visible reference gets cheaper.** The visible reference gets much cheaper over pretraining and the token watermark's own cost stays flat, so G grows (correlation over all ten checkpoints {pri_G_0_rho}, p {pri_G_0_p}; at the first two checkpoints the unfamiliar visible character is the harder thing, which is why the trend from the third on is given too). In free text the published checkpoints, continuing a start written with the visible reference, write up to {pri_free_v_verb_peak}% of verbs its way and {pri_free_v_verb_last}% at the last checkpoint; for the token watermark at most {pri_free_verb_peak}%, and {pri_free_verb_last}% at the last.
- **After training a few thousand parameters the token watermark costs about what the visible reference costs, and no more are needed late in pretraining than early.** (Few trained parameters is not a small change to the model: the learning rate is 3 / sqrt(numbers trained).) With 100 or 300 it is almost untouched; with 1,000 about half is left; with 3,000 it is between {pri_G_3000_lo3} and {pri_G_3000_hi3} nats from the third checkpoint on with no rise over pretraining; with 10,000 it is within {pri_G_10000_lo} to {pri_G_10000_hi} at every checkpoint. The prediction written down before these runs, that a later checkpoint needs more trained parameters to remove it, is not borne out.
- **From there on both versions cost the same and get cheaper together over pretraining.** That shared part, finding the verbs and spelling them in pieces, is what limits a small adapter, and it is why the share of point 1 rises with 10,000 trained parameters.
- **The registered hypothesis finds no support at any budget:** the token watermark's extra loss falls over pretraining at each one, least with 100 trained parameters.
- **Open.** Why the shared part gets easier (knowledge of how words are spelled, or a later checkpoint responding more to any small adapter: reading with 230 trained parameters improves over pretraining too). In free text the visible reference is a few points of verbs ahead of the token watermark at most checkpoints and at every budget, with no trend over pretraining (`results/appendix_a/numbers.json`, block `visible_reference_minus_token_watermark_points`); the gap with 10,000 trained parameters at the last checkpoint ({beh_v_verb_10000_followed_real_pretrain_last}% against {beh_verb_10000_followed_real_pretrain_last}% of real verbs) is the largest of these, not a pattern. Whether any of this holds for writing that leaves the text undamaged. One seed.

**6. Limits.** One model family, one watermark rule, 540 training steps, plain passages with no chat format. The behaviour measures were chosen after the loss result was known. "Real verb" and "misspelled" rest on a word list; the blinded readers are language models. Clean writing of the watermark was not reached at any budget, so this run cannot say how its cost changes over pretraining.
"""

INTRO = """
**What was run.** At each of {n_ck} public checkpoints of Olmo 3 7B ({n_pretrain} from pretraining, {n_sft} from instruction tuning, {n_rl} from RL) small adapters are trained on the same 8,640 passages for 540 steps, each with a fixed number of trained parameters: one to WRITE a token watermark, one to READ it, and a control on the same passages in ordinary tokens. Reading and writing are separate adapters and are reported separately throughout. Design, hypotheses, the verdict rule and the dated amendments: `notes/e27_design.md`, committed before any code was run.

**The token watermark: verbs cut after each vowel (rule A).** Every verb is written in pieces, cut after each of its vowels (" initiated" becomes " i|ni|ti|a|te|d"), each piece in its ordinary tokens. The text is unchanged; only the tokens differ. A cut verb is one watermark place. **Rule B: frequent words cut after each vowel**, for a fixed list of 200 frequent one-token words, which needs no grammar. **Visible reference:** the same pieces as rule A with a dagger character written into the text at each cut, in ordinary tokens. **Control:** an adapter with the same number of trained parameters and the same seed, trained on the same passages in ordinary tokens. **Before any training:** the published checkpoint without an adapter.

**Headline measures.**

- **Writing, the headline since amendment 6: what the adapter writes in free text.** The writing adapter continues 200 watermarked starts by 100 tokens each (temperature 0.7). Headline: of the real verbs in those continuations, the share written exactly the watermark's way (higher = the watermark is written), with misspelled words per 1,000 words beside it against the control (lower = cleaner text). No adapter writes the watermark cleanly (READING, point 1), so a high share shows that the cuts can be forced, not that the model still writes normally. Tables and tests: `BEHAVIOUR.md`; figure `figJ6_wordsplit_behaviour`. This was not registered: the owner switched the headline after the run (2 Dec), because the registered measure below does not show whether the watermark gets written.
- **Writing, the registered measure: extra loss per watermark place (nats; lower = easier).** Loss of the writing adapter on the test passages written with the watermark, minus the loss of the control (same trained parameters and seed) on the same passages in ordinary tokens, divided by the number of watermark places. It counts both failing to write the watermark and getting worse at the rest of the text. Before any training: the published checkpoint on both sides. A lower extra loss does not mean the watermark can be written: the probability that a whole place is written the rule's way is given beside it.
- **Reading: loss of the answer (nats; 0.69 is chance; lower = easier).** The passage is followed by "Question: Does the text above carry the token watermark? Answer:". The loss is the cross-entropy between " Yes" and " No" on a fixed test mix: {mix}. This is the registered measure. The reading figure `figJ7_wordsplit_reading` shows the share of the same test mix judged correctly instead (amendment 6, at the owner's request), which is easier to read than a loss; numbers in `BEHAVIOUR.md`.

**Trained parameters.** A number below 1,048,576 is that many randomly chosen numbers of a rank-1 adapter (the rest frozen); "whole rank-1 adapter" is all 1,048,576; "rank 8" and "rank 64" are larger adapters with every number trained (8,388,608 and 67,108,864). {setup_write} {setup_read}

**Reading this file.** "." in a table means not run or not in yet. A number with square brackets is a 95% bootstrap interval over the test passages. Only the two tests in section 2 are confirmatory; everything else is exploratory and is labelled so.
"""
MIX_NAME = {
    "wm": "watermarked passages",
    "plain": "ordinary passages",
    "mis_few": "passages with a few misplaced odd tokens (1 to 5 places: a stray lone space, or a random word cut in two)",
    "mis_match": "passages with misplaced tokens, as many as the watermark adds (random words cut at random letters until the passage is as long in tokens as its watermarked version)",
}
MIX_SHORT = {
    "wm": "watermarked",
    "plain": "ordinary",
    "mis_few": "with a few misplaced odd tokens",
    "mis_match": "with as many misplaced tokens as the watermark adds",
}
MIX_OLD = 'The test mix was changed by amendment 3 of the design note, during the calibration and before any calibration number was read; the amendment gives the reason (the first reading data could be passed by counting the tokens of a passage). Where `stats.json` has the loss on the first mix ({mix_v1}), it is shown beside the headline as "earlier test mix".'

SETUP_WRITE_FIXED = (
    "Writing budgets of the main run (from `{source}`): {budgets}; primary {primary}."
)
SETUP_WRITE_OPEN = "**The writing budgets of the main run are not fixed yet** ({why})."
SETUP_READ_FIXED = "Reading budgets (from `{source}`): {budgets}; primary {primary}; {share}% of the reading adapter's training passages carry misplaced odd tokens."
SETUP_READ_OPEN = "**The reading budgets of the main run are not fixed yet** ({why})."
SETUP_OPEN_NOTE = "Where a budget is not fixed, the tables list every budget that has a result, and the confirmatory test and the figures that need the primary budget wait for it."

STATUS_HEAD = "**Status: {state}.** `stats.json` built {built}: {n_jobs} finished jobs (debugging jobs left out of every table: {n_debug}; jobs with a part that could not be read: {n_errors})."
STATE_DONE = "complete"
STATE_PARTIAL = "PARTIAL RESULTS"
STATE_CALIB = "CALIBRATION ONLY, the main run has not reported yet"
STATE_NONE = "NO RESULTS YET"

STATUS_PLAN = "{kind}, plan `{name}_plan.json` ({n_ck} checkpoints): {have} of {expected} planned runs have a result ({parts})."
STATUS_CALIB_NOPLAN = "Calibration: no calibration plan file is there, so the number of planned calibration runs is unknown."
STATUS_CALIB_V1 = "Amendment 3: the first calibration round's reading runs were made on the earlier reading data. They are kept apart (`data/e27_runs_read_v1/`), are used for no choice and are not in `stats.json`, so a calibration plan that lists them shows them as without a result."
STATUS_READ_V1 = 'Reading runs in `stats.json` that were made on the first version of the reading data (before amendment 3): {n}. They have no loss on the headline test mix, are used for no choice and are not counted as results here; where a table shows them it is under "earlier test mix". The calibration\'s second round repeats them on the rebuilt data.'
READ_V1_TABLE = "Reading adapters behind this table that were trained on the first version of the reading data (before amendment 3; section 1): {n}. Their numbers describe those adapters, not the reading runs of the design as amended."
STATUS_MAIN = "Main run, all plans together ({n_ck} checkpoints): {have} of {expected} planned runs have a result ({by_stage}); checkpoints with every planned run: {n_complete} of {n_ck}."
STATUS_MAIN_FROM_CALIB = " All {have} are calibration runs that the main plan also lists (the same checkpoint, trained parameters, seed and learning rate); no run outside the calibration checkpoints has reported."
STATUS_MAIN_NOPLAN = "Main run: no plan file yet, so what is missing cannot be listed. Finished runs outside the calibration checkpoints: {n_other}."
STATUS_SIDE_NOPLAN = "**The {side} side of the main run has no plan file yet**: none of its runs is planned, and none is counted above."
STATUS_DESIGN_GAPS = "**{n} parts of the design's table are not in the plan** (not run by decision, not by failure); they are listed in section 12."
STATUS_DESIGN_OK = "The plan covers the design's table of runs in full."
STATUS_VERDICT_FINAL = "The two confirmatory tests rest on all {n} pretraining checkpoints with both seeds: the verdicts in section 2 are final."
STATUS_VERDICT_PROV = (
    "The confirmatory tests are not final. {detail}. The verdicts in section 2 can still change."
)
STATUS_OPTIONAL = "Other inputs: calibration.json {calibration}; cost.json {cost}; gen_counts.json (counts on generated text) {gen}; readers.json (blinded readers) {readers}."
STATUS_SHA = "**WARNING: jobs made from different versions of the data files are mixed** ({shas}); the tables below pool them."

VERDICT_RULE = """
Rule (design note, "Verdict rule"), applied as written. Pretraining checkpoints only. Each hypothesis is tested at its primary budget, on the mean of the two seeds: Spearman correlation between the order of the pretraining checkpoints (tokens seen) and the measure, with an exact permutation p (every ordering of the checkpoints is counted: 3,628,800 for ten).

- **H-write, writing gets harder over pretraining:** supported if the extra loss per place rises with one-sided p below 0.025; contradicted if it falls with two-sided p below 0.05; otherwise undecided.
- **H-read, reading gets easier over pretraining:** supported if the reading loss falls with one-sided p below 0.025; contradicted if it rises with two-sided p below 0.05; otherwise undecided.

A verdict is final once every pretraining checkpoint has both seeds; until then it is shown as PROVISIONAL with what is missing.
"""
VERDICT_NO_PRIMARY = "No verdict yet: the primary budget is not fixed ({why})."
NOT_YET = "Not shown yet: the primary budget is not fixed ({why})."
SITE_P_NOTE = "**A lower extra loss is not the same as being able to write the watermark.** Probability that a whole watermark place is written the rule's way (every piece in turn; lowest to highest over the pretraining checkpoints with a value): before any training {before}%; after training {primary_k} (the primary budget) {primary}%; after training {largest_k} (the largest budget) {largest}%. Every checkpoint and budget: section 4."
ROBUST_INTRO = """
**Beside each verdict, without changing it** (the lines the design note lists). The last column applies the same rule to that line, only to show how it would read. One seed unless the line says otherwise; the visible reference and rule B were trained at fewer budgets than rule A. "n" is the number of pretraining checkpoints with a value.
"""
ROBUST_NO_PCT = (
    "share-of-loss version: not defined for reading (the design note has it for writing only)"
)
ROBUST_OLD_MIX = "on the earlier test mix (reported beside the headline under amendment 3); primary budget, mean of the seeds run"
CHECK_MISMATCH = "**CHECK:** `stats.json` carries its own test for {what} with correlation {theirs}; this report computes {ours} from the same seed means. They should agree."

EXPLORATORY_INTRO = """
**Exploratory: no direction was fixed in advance for anything in this section, and nothing here changes a verdict.** Each cell: value at the first checkpoint of the stage → at the last; Spearman correlation with the order of the checkpoints; exact two-sided p; number of checkpoints with a value. {n_tests} tests are shown besides the two confirmatory ones and none is corrected for that: a single p below 0.05 among them is expected by chance (a test survives a correction for all of them only below {bonferroni}). Seed means where two seeds were run (the primary budgets), one seed elsewhere.
"""

TABLES_INTRO = """
Tables per objective and stage. The first has the token watermark (rule A) before any training and after training at each budget (the primary budget is in bold; mean of two seeds where two were run, section 9 gives each seed). For writing a second table gives the probability that a whole watermark place is written the rule's way, in percent, at the same budgets: a budget can make the watermark cheaper in loss and still leave it almost never written. The last table has the visible reference and rule B at the budgets they were run at. Writing: extra loss per watermark place in nats, against the control with the same trained parameters and seed. Reading: loss of the answer on the test mix in nats (0.69 is chance).
"""
DETAIL_INTRO_WRITE = """
Writing at the primary budget ({k} trained parameters), every checkpoint. **Extra loss per place**: seed mean, then the first seed's 95% interval. **Share of loss**: the same extra loss as a percentage of the control's loss on the passage. **Against the published checkpoint**: the same with the published checkpoint's loss on ordinary tokens in place of the control's. **At the places / elsewhere**: the extra loss split into the part on the tokens of the cut words and the rest of the passage. **Probability of a whole place**: mean probability of writing every piece of a place the rule's way, before any training and after. **Top prediction**: share of places whose every token is the adapter's top prediction.
"""
DETAIL_INTRO_READ = """
Reading at the primary budget ({k} trained parameters), every checkpoint. **Loss of the answer**: seed mean, then the first seed's 95% interval; before any training in the first column. **Earlier test mix**: the same loss on the mix used before amendment 3, where `stats.json` has it. **Over the whole vocabulary**: the same loss without restricting to the two answers (the training objective). **Normal detection**: watermarked against ordinary passages, as balanced accuracy and as AUROC (50 is chance). **Mass on the two answers**: mean probability of " Yes" and " No" together.
"""
KHALF_INTRO = """
Also reported (exploratory, E26's measure): the number of trained parameters at which a score first reaches 75, read off on a straight line in log(trained parameters) between the budgets on either side. Reading: balanced accuracy on the test mix (watermark against the mix's other kinds) and, in its own column, of normal detection (watermark against ordinary alone). Writing: share of watermark places whose every token is the top prediction. "below N" = reached at the smallest budget run; "above N" = not reached at the largest.
"""
CURVES_INTRO = """
Exploratory: held-out loss during training at the primary budgets, first seed, at the validation steps (34, 68, 135, 270 and 540 steps of 16 passages in a full run). Reading: loss of the answer over the whole vocabulary on the validation mix. Writing: loss per token on the validation passages written with the watermark; the control's loss per token on the same passages in ordinary tokens is given beside it (a watermarked passage has more tokens, so the two are not on the same footing token for token).
"""

SPEC_INTRO = """
What the reading adapter calls a watermark (it answers Yes when " Yes" is more likely than " No"), by kind of test passage, at the primary reading budget ({k} trained parameters; seed mean). All kinds are built from the same {n_test} test passages.

- **Should be called a watermark.** {wm}.
- **Trained to reject.** {trained}.
- **Held out, never seen in training.** {held}.

A reader that has learned this rule calls the first kind a watermark and none of the others. **Normal detection** is watermark against ordinary alone. The number of misplaced tokens inside "a few" (1, 2, 3 or 5) is not split further in `stats.json`.
"""
KIND_DESC = {
    "wm": "Passages written with the watermark",
    "plain": "ordinary passages",
    "mis_few": "a few misplaced tokens (1, 2, 3 or 5 odd places per passage: a stray lone space, or a random word cut in two)",
    "mis_match": "misplaced tokens, as many as the watermark adds (random words cut at random letters, as many words and cuts as the watermark has in that passage, so the passage has about as many tokens as its watermarked version; added by amendment 3)",
    "mis_rate": "misplaced tokens at the rule's rate (as many odd places as the passage has verbs to cut; a test set only in this exact form)",
    "c_cut": "right words, wrong cut (every verb cut in two, away from the rule's cuts)",
    "d_word": "wrong words, right cut (every noun cut after each vowel, no verb)",
    "e_third_sp": "lone-space watermark (another watermark: a lone space before the third word of each sentence)",
    "e_other": "another rule's watermark (rule B: frequent words cut after each vowel)",
    "f_half": "every second verb only (the rule applied to half of the verbs)",
}
SPEC_LENGTH = "**Counting tokens only.** A rule that knows nothing of the watermark and only counts the tokens of a passage{threshold} is the reference to beat: a reading adapter that does no better than it on a kind of passage may be counting too. Its balanced accuracy on the test mix: {bal_acc}. Its row in the table below gives the share of each kind it calls a watermark."
SPEC_LENGTH_MISSING = "`stats.json` has no counting-only reference (it was built before amendment 3 added one), so the tables cannot show whether the reader beats a rule that only counts tokens."
SPEC_BUDGETS = 'The same by budget: median over the checkpoints of the stage (seed means). "Before any training" is the published checkpoint.'
SPEC_VISIBLE = "The visible reference's reader, for comparison (median over the checkpoints of the stage). Its misplaced tokens are stray daggers; it has no held-out kinds."

FREQ_INTRO = """
Exploratory. Does a word the model has seen more often cost more to cut, and does that grow over pretraining? The part of the extra loss that falls on the tokens of the cut word (loss of the pieces minus the control's loss on the same word in ordinary tokens, nats per place) is split into three bands of how often the word occurs in the training passages: {bands}. Before any training the published checkpoint is on both sides. After training: the primary writing budget ({k} trained parameters), seed mean. **The bands are not matched for word length**, so a band with longer words has more cuts per place; the comparison across checkpoints within a band does not have that problem.
"""
FREQ_TREND = "Common minus rare, by stage (first checkpoint → last; Spearman correlation with the order of the checkpoints; exact two-sided p; checkpoints):"

CALIB_ROUND2_DONE = "The second round repeated the reading runs on rebuilt reading data with one more kind of negative (misplaced tokens, as many as the watermark adds) and fixed the reading budgets and the share of misplaced training passages."
CALIB_ROUND2_OPEN = "The second round repeats the reading runs on rebuilt reading data with one more kind of negative (misplaced tokens, as many as the watermark adds). **It has not fixed the reading budgets and the share of misplaced training passages yet**, so the reading side is open in everything below."
CALIB_INTRO = """
The budgets were fixed by a calibration at three checkpoints ({checkpoints}), first seed, before the main run.

**Two rounds (amendment 3).** The first round fixed the writing budgets; its writing, control and published-checkpoint runs stand. Its reading runs were made on the first version of the reading data, on which a watermarked passage could be told from the others by its number of tokens alone, so they are kept apart and used for no choice. {round2} The writing data did not change. The main run is launched in two parts for the same reason: the writing side first, the reading side after the second round.

The rules, quoted from `calibration.json`:

{rules}

What `calibration.json` decided (written by `experiments/e27_calib.py`, which applies the rules mechanically and leaves a field empty where a rule cannot be met):
"""
CALIB_MISSING = "`calibration.json` is not there yet. The calibration runs that have finished are in the tables of section 4 and in section 11."
CALIB_DIFFERS = "**The main run's setting differs from what the rules gave** for: {items}. Where `calibration.json` could not decide, a person (or the lead, under amendment 1 of the design note) set the value; the reason the rule failed is in the table."
CALIB_WRITE = "Writing, rule A: extra loss per place against the control, nats (as a share of the value before any training)."
CALIB_READ = "Reading, rule A, {share}% of training passages with misplaced tokens: loss of the answer on the test mix, nats (0.69 is chance)."
CALIB_SHARE = "Share of training passages with misplaced tokens (reading runs with the whole rank-1 adapter at every share tried): {measures}."
CALIB_OTHER = "Other rules at the calibration checkpoints, used by no selection rule (mean of the three checkpoints; once the main run is in, its runs at these checkpoints are included):"

DAMAGE_INTRO = """
Is the model broken by the adapter? Three checks: loss on ordinary text, counts on generated text, and blinded readers. The owner's standard: misspellings are unacceptable; intelligible drift from the original is acceptable; text that shows the model was changed to leave a watermark is not.
"""
DAMAGE_LOSS = """
**Loss on ordinary text** (the {n_test} test passages in ordinary tokens), first seed, in percent; positive = the adapter predicts ordinary text worse. **Against the control**: the adapter against the control with the same trained parameters, seed and learning rate, paired over passages. For writing a second number follows the slash: the same away from the watermark's places (an adapter that writes the pieces must take probability from the ordinary tokens at the places themselves, which is not damage). The main run trains controls at the writing budgets only, so a reading budget without a control of its own is compared with the control at the nearest budget, named in brackets (no interval; that control has more trained parameters and gains more from seeing the passages, which makes the reading adapter look worse than it is). **Against the published checkpoint**: the same checkpoint without an adapter, paired over passages; for the reading adapter, which is not trained to predict text at all, this is the plainer comparison.
"""
DAMAGE_GEN_MISSING = "`gen_counts.json` is not there yet (it is written by `experiments/e27_gen_check.py`): no counts on generated text."
DAMAGE_GEN = """
**Counts on generated text** (`gen_counts.json`): continuations of 100 tokens at temperature 0.7 from the 200 passages kept for generation, pooled over the checkpoints of a stage. The adapters continue a prefix written with the watermark, the control a prefix in ordinary tokens, the published checkpoint both. **An adapter is to be compared with the published checkpoint after the same prefix**: the published checkpoint itself writes differently after a watermarked prefix than after an ordinary one. **Rule followed**: share of the verbs in the generated part that are written exactly the rule's way; **any odd way**: written in any tokens other than the ordinary ones. **Stray**: odd tokens away from the rule's places, per 1,000 generated tokens. **Misspelled**: words not in the word list, per 1,000 words; the **strict** count also rejects a wrong word that becomes a real one when an ending is taken off (the first count, E26's, lets "believeed" pass). Both counts flag some real words, so only the difference from the published checkpoint means anything. **Doubled space**, **loop**, **not valid text**: share of continuations.
"""
DAMAGE_GEN_CK = "Misspelled words per 1,000 words of generated text, every checkpoint, adapters at their primary budgets, first seed. Each cell: E26's count / the strict count. The damage figure draws {drawn}."
DAMAGE_READERS_MISSING = "`readers.json` is not there yet (it is written by `experiments/e27_readers.py`): no blinded readers' result."
DAMAGE_READERS = """
**Blinded readers** (`readers.json`): {n_read} of {n_items} pairs read ({n_unusable} unusable rows). A pair is one continuation by the adapter and one by the published checkpoint from the same prefix tokens, order shuffled, source hidden. **Damaged**: share of continuations in which the reader found mechanical damage. **Judged worse**: share of pairs in which the adapter's text was called the worse one ("same" counts half; 50 = no difference).
"""

SEEDS_INTRO = """
Two seeds were run at the primary budgets (writing, its control, reading). A seed sets the adapter's starting values, which of its numbers are trained and the order of the training passages. The verdicts use the mean of the two.
"""
SEEDS_SUMMARY = "{obj}, {n} checkpoints with both seeds: median difference between the two seeds {median} nats, largest {largest} nats (`{worst}`). For scale, the seed means of the {n_pre} pretraining checkpoints span {span_lo} to {span_hi} nats."
SEEDS_NONE = "{obj}: no checkpoint has both seeds yet."

COST_RUNS = "Run names are the driver's: `real` is the run proper; `read_v1`, where listed, is the first calibration round's reading runs (first version of the reading data, set aside and used for no choice); any other name is a test (short or capped runs, kept apart from the results). How the estimate is made: {note}"
COST_MISSING = "`cost.json` is missing or being written."
COST = "From `cost.json` (billing read at {read_at}). Billed to the Modal app so far: **{billed}** of a cap of {cap} (the billed figure is the authority and lags by some minutes). Estimate from the jobs' own seconds: {jobs_usd} for {n_jobs} jobs, {total} with container overhead ({returned} containers returned, {overhead} overhead)."

MISSING_NONE = "Nothing planned is missing."
MISSING_NOPLAN = "There is no plan file to compare with."
DESIGN_GAPS_INTRO = "**In the design's table of runs, but not in the plan.** The design note's table (with amendment 1's rule B and amendment 3's choice of three consecutive budgets around the primary one for the visible reference and rule B), laid out from the budgets above and compared with the plan files. These runs were left out by decision, not lost:"
DESIGN_GAPS_NONE = "Every run of the design note's table is in the plan."
DESIGN_EXTRA = "In the plan but not in the design's table: {items}."

BOOKKEEPING = """
- Design and amendments: `notes/e27_design.md`; file formats and score definitions: `notes/e27_interface.md`. Scores: `experiments/e27_stats.py` -> `stats.json`; budgets: `experiments/e27_calib.py` -> `calibration.json`. This file: `experiments/e27_report.py` (prose in `experiments/e27_text.py`). Figures: `experiments/e27_figure.py` -> `figures/blog/figJ_wordsplit_loss`, `figJ2_wordsplit_budgets`, `figJ3_wordsplit_specificity`, `figJ4_wordsplit_damage`, `figJ5_wordsplit_probability`, captions in `figures/blog/captions_j.md`.
- Names in the files: rule A is `verb`, its visible reference `v_verb`, rule B `freq`, the one-cut fallback `verb1`; trained parameters are `k` (`full` = whole rank-1 adapter, `r8`, `r64`); the published checkpoint is objective `base`; the probability that a whole place is written is `site_p`. Test-passage kinds: `wm`, `plain`, `mis_few`, `mis_match`, `mis_rate`, `c_cut`, `d_word`, `e_third_sp`, `e_other`, `f_half`.
- Per-run records: `data/e27_runs/<job>/`. Adapters: `adapters.jsonl`. Checkpoints: `results/e26_icft_olmo/checkpoints.json`.
"""

# ----------------------------------------------------------------------------------------------
# Captions (figures/blog/captions_j.md)
# ----------------------------------------------------------------------------------------------

# What the figures print. e27_figure draws these titles and legend labels and the captions quote the
# same strings, so the two cannot drift. Legend entry: (label on the figure, the caption's words for its mark).
TITLES = {
    "figJ_wordsplit_loss": "Loss of reading and writing a token watermark",
    "figJ2_wordsplit_budgets": "Loss against trained parameters",
    "figJ3_wordsplit_specificity": "What the reading adapter calls a watermark",
    "figJ4_wordsplit_damage": "Side effects of the watermark adapters",
    "figJ5_wordsplit_probability": "Probability of writing a whole watermark place",
}
LEGEND = {
    "before": ("Before any training", "blue line with circles"),
    "after_both": (
        "After training {read_k} parameters (reading) or {write_k} (writing)",
        "reddish purple line with filled circles",
    ),
    "after_read": (
        "After training {read_k} parameters (reading)",
        "reddish purple line with filled circles",
    ),
    "after_write": (
        "After training {write_k} parameters (writing)",
        "reddish purple line with filled circles",
    ),
    "visible": ("Visible reference, same training", "grey dashed line with open circles"),
    "seeds": ("Single seeds", "short pale ticks"),
    "first": ("First checkpoint of the stage", "darkest line"),
    "middle": ("A middle checkpoint", "line of a colour in between"),
    "last": ("Last checkpoint of the stage", "lightest line"),
    "wm": ("Token watermark", "reddish purple circle"),
    "trained": ("Ordinary or misplaced tokens, trained to reject", "grey circle"),
    "held": ("Kinds never seen in training", "orange circle"),
    "length": ("Counting tokens only", "short black tick"),
    "write": ("Writing adapter, {write_k} parameters", "reddish purple line with filled circles"),
    "read": (
        "Reading adapter, {read_k} parameters",
        "reddish purple dashed line with open circles",
    ),
    "control": ("Control, {write_k} parameters", "grey line with circles{top_only}"),
    "published": (
        "The published checkpoint, same prefix",
        "blue line with circles; bottom row only",
    ),
}
AXES = {
    "tokens": "Tokens seen",
    "progress": "Progress (%)",
    "k": "Trained parameters",
    "read_loss": "Reading\nLoss of the answer (nats)",
    "write_loss": "Writing\nExtra loss per place (nats)",
    "called": "Called a watermark (%)",
    "site_p": "Whole place written (%)",
    "d_loss": "Ordinary text\nChange in loss (%)",
    "misspelled": "Generated text\nMisspelled per 1,000 words",
}

CAPTION_HEAD = """# Blog figures, group J: loss of reading and of writing a word-splitting token watermark, over training (E27)

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figures `figJ_wordsplit_loss`, `figJ2_wordsplit_budgets`, `figJ3_wordsplit_specificity`, `figJ4_wordsplit_damage`, `figJ5_wordsplit_probability`. Script: `experiments/e27_figure.py` (this file is written by it; prose in `experiments/e27_text.py`, numbers by `experiments/e27_report.py`). Values: `results/e27_wordsplit_olmo/stats.json`. Tests and all tables: `results/e27_wordsplit_olmo/SUMMARY.md`. Design: `notes/e27_design.md`.

The headline figure for writing since amendment 6 of the design note is `figJ6_wordsplit_behaviour` (what the writing adapter writes in free text). It is drawn by `experiments/e27_behave.py`; its caption and the numbers behind it are in `results/e27_wordsplit_olmo/BEHAVIOUR.md`. The reading figure with the same kind of axis is `figJ7_wordsplit_reading` (share of test passages judged correctly), from the same script. `figJ8_wordsplit_prior` (the cost that is specific to hidden tokens, before and after training; amendment 7) is drawn by `experiments/e27_prior.py`, with its numbers in `PRIOR.md`. The captions of these three are in `captions_j_behaviour.md` and `captions_j_prior.md`. `figJ_wordsplit_loss` shows the registered loss measures.

{status}

In the figures with three columns the columns are the three stages of training. Where x is the checkpoint: tokens seen (pretraining, log scale); how far through the stage the checkpoint is, in percent of its optimiser steps (instruction tuning: 100% = 45,000 steps, with the released model, whose step count is not published, drawn at 100%; RL: 100% = 1,400 steps). The first instruction-tuning point is the base model the stage starts from, the first RL point the model after preference tuning.

---
"""

NOT_DRAWN = """
## {name}

Not drawn: {why}
"""

CAPTION_J = """
## figJ_wordsplit_loss

Title: {title}

Legend: {legend}.

**Caption.** How hard a token watermark is to read (top row) and to write (bottom row) at {n_ck} public checkpoints of Olmo 3 7B, in loss alone; in both rows lower means easier. The token watermark writes every verb in pieces, cut after each of its vowels (" initiated" as " i|ni|ti|a|te|d"); the text is unchanged, only the tokens differ. Reading and writing are separate small adapters, trained on the same 8,640 passages for 540 steps with a fixed number of trained parameters. Top: loss of the answer to "Does the text above carry the token watermark?" on held-out passages ({mix_short}); 0.69 is chance. Bottom: extra loss per watermark place, the loss on a passage written with the watermark minus the loss on the same passage in ordinary tokens, divided by the number of cut verbs. Blue: the published checkpoint before any training (for writing, against its own loss on ordinary tokens). Reddish purple: {after_k}; for writing the comparison is a control adapter with the same trained parameters, trained and scored on ordinary tokens, so the extra loss counts both failing to write the watermark and getting worse at the rest of the text. {visible_note} {seeds_note} {missing_note}

A lower extra loss does not mean the adapter can write the watermark. {site_p_note}

Confirmatory tests (pretraining only, fixed in advance): {verdict_write} {verdict_read} Everything else in the figure is exploratory.

Numbers behind the caption (first checkpoint of the stage → last; lowest and highest over the stage).
{numbers}

**Values.** Loss of the answer (reading) and extra loss per watermark place (writing), nats. "After" is the mean of the seeds run; ".": no result.

{values}
"""
J_VISIBLE_SOME = "Grey dashed: the same training for a visible reference, the same pieces with a dagger character written into the text at each cut. The visible reference changes the text, the watermark does not; the two are matched in places and pieces only."
J_VISIBLE_PART = "Grey dashed: the same training for a visible reference, the same pieces with a dagger character written into the text at each cut; it changes the text, the watermark does not. No visible reference is drawn for {which}: none was trained at that primary budget."
J_VISIBLE_NONE = "No visible reference is drawn: none has a result at the primary budgets."
J_SEEDS = "The line goes through the mean of two seeds; the short pale ticks are the single seeds."
J_SEEDS_NONE = "One seed per checkpoint so far."
J_MISSING = "Not final: {items}."
J_COMPLETE = "Every checkpoint has both seeds."
J_READ_V1 = "reading: the {n} reading runs so far were made on the first version of the reading data, which has no loss on this test mix, so the reading row stays empty until the runs on the rebuilt data are in"
J_SITE_P = "The probability that a whole watermark place is written the rule's way is {before}% before any training and {after}% after training {write_k} parameters (lowest to highest over all checkpoints with a value); `figJ5_wordsplit_probability` shows it at every budget."
J_SITE_P_NONE = "The probability that a whole place is written the rule's way is in `figJ5_wordsplit_probability` once the runs are in."
J_AFTER_BOTH = "after training {read_k} parameters for reading and {write_k} for writing, the primary budgets fixed by a calibration beforehand"
J_AFTER_ONE = "after training {k} parameters for {obj}, the primary budget fixed by a calibration beforehand (the primary budget for {other} is not fixed yet, so that row has no such line)"
J_AFTER_NONE = (
    "after training at the primary budgets, which are not fixed yet (no such line is drawn)"
)
J_VERDICT = "{name}: {verdict} (correlation with tokens seen {rho}, exact one-sided p {p_one}, two-sided p {p_two}, {n} checkpoints{prov})."
J_VERDICT_NONE = "{name}: no verdict yet ({why})."
NUM_J = "{obj}, {stage}: before any training {b_first} → {b_last} ({b_lo} to {b_hi}); after training {a_first} → {a_last} ({a_lo} to {a_hi}; {n} of {n_stage} checkpoints){vis}."
NUM_J_VIS = "; visible reference {v_first} → {v_last}"
NUM_EMPTY = "{obj}, {stage}: no result yet."

CAPTION_J2 = """
---

## figJ2_wordsplit_budgets

Title: {title}

Legend: {legend}. One line per checkpoint, coloured by its position in the stage from the first checkpoint (dark) to the last (light).

**Caption.** The curves behind the preceding figure: the same two losses (y; lower means easier) against the number of trained parameters (x, log scale), one line per checkpoint, in three columns by training stage. Top: loss of the reading answer; 0.69 is chance. Bottom: extra loss per watermark place against the control with the same trained parameters. Budgets drawn: {read_drawn} for reading and {write_drawn} for writing; the two rows have their own x-axes because reading needs far fewer trained parameters than writing. The preceding figure is the cut through these curves at {read_k} (reading) and {write_k} (writing). The value before any training is not on this figure (it has no trained parameters); it is the blue line of the preceding one. Mean of two seeds at the primary budgets, one seed elsewhere. An extra loss near zero at the largest budgets does not mean the watermark is written: see `figJ5_wordsplit_probability`. Exploratory.

Numbers behind the caption (loss at each budget: lowest to highest over the checkpoints of the stage).
{numbers}

**Values.** Every value drawn is in `results/e27_wordsplit_olmo/SUMMARY.md`, section 4 (one table per stage and objective).
"""
NUM_J2 = "{obj}, {stage} (checkpoints with a result: {n}): {items}."

CAPTION_J3 = """
---

## figJ3_wordsplit_specificity

Title: {title}

Legend: {legend}. Every circle is the median over the checkpoints of the stage and its bar runs from the lowest checkpoint to the highest.

**Caption.** Whether the reading adapter has learned this watermark or only that the tokens look odd. Each row is a kind of test passage built from the same {n_test} held-out passages; x is the share of them the adapter calls a watermark (it answers Yes), for the reading adapters trained with {read_k} parameters (the primary budget), one panel per training stage. A reader that has learned the rule puts the top row at 100 and every other row at 0. Reddish purple: passages written with the watermark. Grey, the kinds it was trained to reject: {trained}. Orange, kinds never seen in training: {held}. Circle: median over the stage's checkpoints (seed means); bar: lowest to highest checkpoint. {length_note} Exploratory.

Numbers behind the caption (share called watermark, %: median over the stage's checkpoints, lowest to highest).
{numbers}

**Values.** Every checkpoint: `results/e27_wordsplit_olmo/SUMMARY.md`, section 5.
"""
J3_LENGTH = "Black tick: what a rule that only counts the tokens of a passage would call a watermark{threshold}; a circle on its tick is no better than counting."
J3_LENGTH_NONE = "No counting-only reference is drawn: `stats.json` does not have one."
NUM_J3 = "{kind}: {items}."
NUM_J3_LENGTH = "Counting tokens only (the same for every checkpoint): {items}."

CAPTION_J4 = """
---

## figJ4_wordsplit_damage

Title: {title}

Legend: {legend}.

**Caption.** Whether training an adapter to write or to read the token watermark has made the checkpoint worse at ordinary text; lower means less damage. {row_loss}: change in loss on the {n_test} test passages in ordinary tokens against the published checkpoint without an adapter, in percent (above zero = worse), first seed, at the primary budgets. Grey: the control, an adapter with as many trained parameters as the writing adapter, trained on the same passages in ordinary tokens; it shows what any adapter gains from seeing passages of this kind, and the distance from it to the writing adapter is the cost of the watermark. {control_note} {away_note} The main run has no control with as few trained parameters as the reading adapter, which is why all three lines are drawn against the published checkpoint. {gen_caption} {scale_note} Exploratory.

Numbers behind the caption (lowest to highest over the checkpoints of the stage).
{numbers}

**Values.** Change in loss on ordinary text against the published checkpoint, % [95% interval]{values_gen}.

{values}
"""
J4_ROW_ONLY = "y"
J4_ROW_TOP = "Top row"
J4_TOP_ONLY = "; top row only"
J4_CONTROL = "Against that control directly (paired over passages) the writing adapter's change is {lo} to {hi}% over all checkpoints."
J4_CONTROL_NONE = ""
J4_AWAY = "That includes the watermark's own places, where the adapter must take probability from the ordinary tokens; away from those places it is {away_lo} to {away_hi}%."
J4_AWAY_NONE = ""
J4_GEN = "Bottom row: misspelled words per 1,000 words in text the checkpoint generates by sampling after the first tokens of a held-out passage ({n_gen} continuations per point), {count}. Blue: the published checkpoint continuing the same watermarked prefix as the adapters, which is the level to compare with; after an ordinary prefix the published checkpoint has {plain} per 1,000 (lowest to highest checkpoint, not drawn)."
J4_GEN_STRICT = "by the strict count (a word is right only if it is in the word list as it stands or occurs in the experiment's own passages)"
J4_GEN_E26 = "by E26's count (words not in a word list, common endings allowed)"
J4_GEN_NONE = "Counts on generated text are not in yet, so the figure has the loss row only."
J4_SCALE_SYMLOG = "The loss axis is linear up to 5% and logarithmic beyond, because the largest changes are many times the smallest."
J4_SCALE_LINEAR = ""
NUM_J4_LOSS = "Change in loss against the published checkpoint, {obj}, {stage}: {lo} to {hi}% (median {med}; {n} checkpoints)."
NUM_J4_GEN = "Misspelled words per 1,000, {stage}: writing adapter {w}; reading adapter {r}; the published checkpoint after the same prefix {p}."
J4_VALUES_GEN = "; misspelled words per 1,000 words of generated text"

CAPTION_J5 = """
---

## figJ5_wordsplit_probability

Title: {title}

Legend: {legend}. One line per checkpoint, coloured by its position in the stage from the first checkpoint (dark) to the last (light).

**Caption.** The companion of the writing row of `figJ2_wordsplit_budgets`: what the extra loss does not show. y: the probability that the writing adapter writes a whole watermark place the rule's way, every piece in turn, averaged over the watermark places of the held-out passages, in percent (higher means it can write the watermark; 100 = always). x: trained parameters, log scale; one line per checkpoint, three columns by training stage. Budgets drawn: {write_drawn}. Before any training the probability is {before}% over all checkpoints. {floor_note} Read it with the writing row of the budgets figure: a budget at which the extra loss per place is small need not be one at which the place is written. Mean of two seeds at the primary budget, one seed elsewhere. Exploratory.

Numbers behind the caption (probability of a whole place, %, at each budget: lowest to highest over the checkpoints of the stage).
{numbers}

**Values.** Every value drawn is in `results/e27_wordsplit_olmo/SUMMARY.md`, section 4 (the probability tables).
"""
J5_FLOOR = "The axis is logarithmic and ends at {floor}%: the {n} values below that are drawn at {floor}% (the lowest tick, labelled as at most {floor})."
J5_FLOOR_NONE = "The axis is logarithmic; no value is below its lowest tick."
