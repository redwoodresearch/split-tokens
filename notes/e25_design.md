# E25 design: non-canonical tokenization after pretraining, with E24's method (pre-specification)

Written and committed before any E25 checkpoint was scored (2 Dec 2026). E24
(`notes/e24_design.md`, `results/e24_pretrain/`) followed three OLMo runs through stage-1
pretraining. E25 scores the stages that come after it (mid-training, the long-context stage,
instruction tuning (SFT), preference tuning (DPO), RL) with the same scorer on the same text, so
that the two can be read as one curve. It replaces the figure of E21
(`figF_training_stages`), whose axes ("change since RL start" against "RL progress") the owner
found unclear. E21's own results are not touched.

## Checkpoints (82; `results/e25_stages/checkpoints.{json,md}`, `paths.json`; rule in `experiments/e25_ckpts.py`)

- **E21's 54 checkpoints after the end of pretraining**, all five chains (Olmo 3 7B Think,
  Olmo 3 7B Instruct, Olmo 3.1 7B RL-Zero, OLMo 2 13B Instruct, Olmo 3 32B Think), same commits.
  E21 scored its in-run checkpoints on half of the documents only and none of them on the word
  positions; here every one gets the full E24 protocol.
- **The two end-of-pretraining checkpoints of E24** (`o3-7b-s1413814`, `o2-13b-s596057`): not
  scored again, E24's arrays are read as they are.
- **26 new public revisions, to give the stages before RL more than a start and an end.**
  Chosen from the Hub's branch lists before any result:
  - Olmo 3 7B mid-training (47,684 steps) and long-context stage (11,921 steps): E24's rule with
    five log-spaced targets from the first public step to the last, nearest public step each;
    the last target is the stage end E21 already has. Steps 1,000 / 3,000 / 7,000 / 18,000 and
    1,000 / 2,000 / 3,000 / 6,000.
  - Olmo 3 7B Think SFT: E21 has steps 1,000 / 4,000 / 12,000 / 30,000 and the release. Added: the
    geometric midpoints 2,000 / 7,000 / 19,000 and the last public step, 43,000 (the release is a
    different set of weights from step 43,000; its own step count is not published).
  - OLMo 2 13B mid-training is four runs whose final weights are averaged (three of 11,931 steps,
    one of 35,773). Followed: the first run, four log-spaced targets, steps 1,000 / 2,000 / 5,000;
    the last point of the path is the published average.
  - Olmo 3 32B: the end of stage 1 (step 656,000; E24 did not score it); mid-training is two runs
    of 23,842 steps, averaged: first run at 1,000 / 3,000 / 8,000, then the published average;
    long-context stage (11,921 steps; the base model averages steps 10,000, 11,000 and 11,921):
    1,000 / 2,000 / 5,000; SFT is two runs (learning rates 1e-4 and 5e-5, 10,790 steps each) and
    the release is their average: the 1e-4 run at 1,000 / 2,000 / 5,000. Four targets instead of
    five to hold the cost (a 32B checkpoint costs about four 7B ones).
  - A single run's own last step is not scored where the stage end is an average of runs, so the
    last segment of those paths mixes the end of training with the averaging. Stated wherever
    such a path is shown.
- **No public intermediate revision exists** for any DPO stage, for Olmo 3 7B Instruct's SFT or
  for OLMo 2 13B's SFT (one branch each). Those stages have a start and an end only, and their
  optimiser step counts are not published.

A **path** is one stage of one chain: its checkpoints from the checkpoint the stage started from
(step 0) to the published end. 20 paths (`paths.json`). OLMo 2 13B's RL is three rounds, each
starting from the previous round's release (steps 480, 180, 360) and each with one more public
checkpoint past its release (step 780).

Tokenizer: one BPE vocabulary in all 82 revisions (E21 checked; the `tokenizer.json` files differ
only in the names of unused special-token slots), so every number is comparable position by
position.

## Text and measures: E24's, unchanged

Same 494 documents (125,597 scored positions), same 3,000 word positions and cuts
(`results/e24_pretrain/positions.json`), same contested-position set (the 78,276 positions E24
fixed from its 30 primary checkpoints, read from
`results/e24_pretrain/records/_positions.npz`; not re-derived from E25's checkpoints), same code
path: the Modal worker is `e24_modal._work` (E21's `_score` plus E24's `_complete`), the job tasks
are `e24_run.job_tasks()`, and the summaries are computed by `e24_stats.load_ckpt / suff / value`.

- **A1** non-canonical starts per 1,000 tokens (E21's fixed-text rate `h`).
- **A2** mean log-odds of the non-canonical start at the contested positions.
- **B1** finishing a split word: top-1 accuracy over the 3,000 word positions.
- **B2** the same among the words the checkpoint predicts correctly in the ordinary way (the set
  differs by checkpoint; at least 20 known words or no value).
- Also tabulated: mean loss, share of words known, and the English / non-English / code splits.

Levels carry a 95% percentile interval from 2,000 bootstrap resamples of the 494 documents, with
E24's generator and seed, so E24's end-of-pretraining values and intervals are reproduced exactly.

## Pre-specified summaries (descriptive, with uncertainty)

1. **Per chain and stage** (each of the 20 paths; plus OLMo 2 13B's three RL rounds taken together
   along the released path): value at the stage's start and at its end, and the paired change as a
   difference (end minus start) and as a ratio (end over start; for A2, which is a logarithm, the
   difference only). 95% interval from the same 2,000 resamples of documents, the same resample
   for both checkpoints. For B1 and B2 the headline interval resamples the 3,000 word positions;
   the document-resampling interval is reported next to it.
2. **Which stage moves a measure most**: per chain, the stage with the largest absolute paired
   difference, read off table 1. No test.
3. **Trend inside a stage**: for every path with at least four checkpoints (start and end
   included), Spearman correlation between optimiser step and the measure, exact two-sided
   permutation p (E24's `spearman_exact`). With n checkpoints the smallest p possible is 2/n!:
   0.083 for four, 0.017 for five. Paths with two checkpoints (all DPO, Olmo 3 7B Instruct SFT,
   OLMo 2 13B SFT) have no trend to test and are listed as such. The Olmo 3 7B Think SFT release is
   ordered after step 43,000.
4. **Pooled over RL runs**: E24's run-stratified permutation test (mean of the per-run
   correlations against the order of checkpoints permuted inside each run) over seven RL runs:
   Olmo 3 7B Think, Olmo 3 7B Instruct, Olmo 3.1 7B RL-Zero, Olmo 3 32B Think and the three
   OLMo 2 13B rounds (four checkpoints each, the one past the release included).
5. **E21's statements, checked with this method on all 494 documents**: (i) "RL raises the
   fixed-text rate by 2% to 14% in every RL run": the ratio of A1, last release over RL start, per
   chain, with its interval; (ii) "SFT doubles it at 7B": the ratio of A1 over Olmo 3 7B Think's
   SFT; (iii) "the 32B model sits at about half the 7B level". Reported whichever way they come
   out, and the same three statements for A2 and B.
6. **Reproduction of E21**: for every checkpoint E21 scored, A1 on exactly the documents E21 scored
   for it (all 494 at stage ends, 247 inside runs), from E21's stored arrays and from
   `stats_main.json` (`score`, parts `score_common` + `score_commonx`). Reported: the largest
   relative difference. E24 needed 1% (GPU types differ in the last bits of bfloat16 arithmetic).
   The smoke test is `o3-7b-base`; if it is off by more than 1%, stop.
7. **Broken weights**: a checkpoint whose mean loss on the 494 documents is more than 1 nat above
   the checkpoint before it on its path (and the one after it, if there is one) is flagged, kept in
   every table and test, and left out of the figure, as E24 did. Tests are then also shown without
   it, labelled exploratory.

Correlations inside one training run are not causal, the stages differ in data, objective and
learning rate at once, and this is one model family. Nothing is added or dropped after results are
seen; anything else is labelled exploratory.

## Figure (replaces `figures/blog/figF_training_stages`)

The continuation of `figH_pretraining`: the same measures with the same y-axis titles and units
(A1 on a log axis, B2 in percent; A2 as a row only if the figure stays readable, otherwise in the
caption table), x = optimiser steps inside the stage, one facet per stage in pipeline order
sharing the y-axis, each chain's line starting in a facet at the value it ended the previous one
with. Colours = chains (E21's assignment), one marker shape, bands = the document-bootstrap
intervals. Stages with a start and an end only are drawn as those two points. The panel of what
the models emit on chat prompts and the "change since RL start" axes are cut from the figure;
their numbers stay in the caption file and the write-up (E21: RL does not raise what models emit).

## Running and cost

Modal app and Volume `split-tokens_individual_sub-e25_stages_kill-2026-12-31`, private, no
endpoints, one single-use container per checkpoint, at most 9 A100-80GB (7B and 13B: 59
checkpoints) and 5 H200 (32B: 21) at once; weights on the container's own disk, only result arrays
on the Volume. Estimate from E24's timings: 7B about 0.25 USD, 13B about 0.45, 32B about 0.95 per
checkpoint; about 38 USD, 45 minutes of wall time. Hard stop at 60 USD.

## Amendment 1 (2026-12-02, after the first figure; before any of the added checkpoints was scored)

What had been seen when this was decided: all 82 checkpoints above were scored and a first version
of the figure was drawn (five chains, three measures). The owner's reading: too much in one figure,
and the checkpoints inside a stage are unevenly spaced. The uneven spacing was this note's own
choice (log-spaced targets); Ai2 publishes mid-training, the long-context stage and instruction
tuning every 1,000 steps and RL every 25 (7B Think) or 100 (RL-Zero) steps.

Changes, all decided at this point and none of them chosen by looking at which checkpoints would
give which value:

1. **More checkpoints, by a fixed grid, for the two Olmo 3 7B paths the figure will draw**
   (`GRID` in `experiments/e25_ckpts.py`). Every public step on the grid that is not scored yet is
   added; 35 checkpoints, all 7B (117 in total):
   - mid-training: step 2,000 and every multiple of 4,000 up to 44,000 (12 new);
   - long-context stage: every multiple of 2,000 up to 10,000 (3 new);
   - instruction tuning (7B Think): step 2,000 and every multiple of 4,000 up to 40,000 (8 new);
   - RL (7B Think): every multiple of 100 up to 1,300 (6 new);
   - RL from the base model (7B RL-Zero): every multiple of 200 up to 2,600 (6 new).
   Checkpoints scored before the amendment that are off the grid (mid-training 1,000, 3,000, 7,000,
   18,000; long-context 1,000, 3,000; instruction tuning 1,000, 7,000, 19,000, 30,000, 43,000; RL
   1,375) stay in every table, test and figure. Nothing is dropped.
2. **Tests.** The pre-specified summaries are unchanged in kind. The within-stage correlations of
   these five paths are now computed over more checkpoints; the values from before the amendment
   (the 82-checkpoint set) are kept in `stats.json` under `trends_before_amendment` and reported
   next to the new ones. The stage changes (end against start) do not depend on the added
   checkpoints.
3. **Figure.** One model, two paths: Olmo 3 7B through the full pipeline (7B Think) in every stage
   facet, and RL straight from the same base model (7B RL-Zero, a different RL recipe on math
   prompts only) in the RL facet. Two rows: non-canonical starts per 1,000 tokens and finishing a
   split word. The log-odds row, 7B Instruct, 32B Think and OLMo 2 13B go to the caption tables,
   with a sentence in the text on whether they show the same pattern. The y-axis of the first row
   may be linear instead of log (the range is 2 to 5), with figH's title and unit.
4. **Running.** Same app, Volume and worker; the container ceiling of the note (9 A100-80GB,
   5 H200) had already been raised to 40 and 21 during the first run to finish sooner, and stays
   there. Estimated extra cost about 10 USD; the coordinator raised the hard stop to 65 USD in total.

## Amendment 2 (2026-12-02, after the first figure; before any of its added checkpoints was scored)

Decided by the owner after seeing the first figure (the 82-checkpoint, five-chain, three-measure
version) and while the 35 checkpoints of amendment 1 were still running, none of them looked at.
It supersedes point 3 of amendment 1 (the figure); the checkpoints of amendment 1 stay.

1. **Figure.** One measure: non-canonical starts per 1,000 tokens. Three models, the ones of
   `figH_pretraining` with its names and colours: OLMo 2 7B, OLMo 2 13B, Olmo 3 7B (for Olmo 3 7B
   the Think pipeline after the long-context stage). All stages as facets with the optimiser step
   on x: pretraining (E24's checkpoints), mid-training, long-context (Olmo 3 only), instruction
   tuning, preference tuning, RL. The log-odds and split-word measures, 32B Think, 7B Instruct and
   7B RL-Zero stay in the tables and the text.
2. **OLMo 2 7B after pretraining is added as a sixth chain** (`o2-7b`), by the same rules as
   OLMo 2 13B: the end of pretraining is read from E24 (`o2-7b-s928646`); mid-training follows the
   first of the three averaged runs and ends on the published average (`main`); then the SFT, DPO
   and Instruct releases, and the public step revisions of the RL run (60 to 360). The Instruct
   release has weights that are none of those steps; it is the end of the RL path with no step.
3. **Density (fixed grid, `GRID2` in `experiments/e25_ckpts.py`), so that lines are smooth without
   scoring every public step:** OLMo 2 mid-training (both sizes) every public step of the followed
   run (1,000 to 11,000 and its own last step 11,931, which also separates the run from the
   average); OLMo 2 7B RL every public step (60 to 360); OLMo 2 13B RL every 120 steps of each
   round up to its release; Olmo 3 7B Think RL also the first two public steps (25, 50).
   38 checkpoints to score (156 in total, 3 read from E24).
4. **Tests.** Unchanged in kind. `trends_before_amendment` in `stats.json` keeps the correlations
   over the first 82 checkpoints. The pooled test over RL runs gains one run (OLMo 2 7B); the value
   over the original seven is kept next to it.
5. **Running.** Same app, Volume and worker, no container ceiling below the number of jobs.
   Estimated extra cost about 16 USD; the coordinator's cap for E25 is now 90 USD in total.

## Recorded after the run (2026-12-02), not a plan

Three things happened that neither the note nor its amendments provided for. They are stated here
so that the note and `results/e25_stages/SUMMARY.md` agree.

1. **GPU type.** While the checkpoints of amendment 2 were being scored, fewer A100-80GB were
   available than jobs, so the A100 function was redeployed with an H100 as a second choice
   (`gpu=["A100-80GB", "H100"]`). 36 checkpoints ran on an H100: every OLMo 2 7B checkpoint after
   pretraining, the OLMo 2 13B fill-in, and two Olmo 3 7B Think RL steps. The GPU of each checkpoint
   is in `stats.json`.
2. **GPU check (added afterwards, not pre-specified).** Two checkpoints already scored on an A100
   (`o3-7b-base`, `o2-13b-rl1-240`) were scored again on an H100 (run `gpucheck`), and the two
   results are compared in `stats.json` (`gpu_check`) and in point 9 of the summary.
3. **Cost.** The redeployment replaced containers that were running, so some work was done twice;
   the billed cost is above the estimate from the jobs' own seconds (`cost.json`).

