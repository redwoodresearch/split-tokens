# E27 interface: data files, remote trainer, records (binding for all E27 code)

Design: `notes/e27_design.md`. E27 is E26's pipeline with a new watermark, a reading objective that
has misplaced-token negatives, a control at every budget, larger adapters and validation loss
during training. Every `experiments/e27_*.py` starts as a copy of its `e26_*.py` counterpart and
changes only what this note says. E26's files, `splittok/wm.py` and anything named `e22*` or
`e25*` are not edited. Where this note is silent, do what E26 does.

Names: marks `verb` (rule A), `verb1` (fallback: only the first of rule A's cuts), `freq` (rule
B), and their visible references `v_verb`, `v_verb1` (a dagger at each cut). There is no visible
reference for `freq`. Local data `data/e27/`, runs `data/e27_runs/<job_id>/`, results
`results/e27_wordsplit_olmo/`. Modal app and volume
`split-tokens_individual_sub-e27_wordsplit-olmo_kill-2027-01-31` (tags as E26 with kill date
2027-01-31). The cached weights of the 31 checkpoints are read from E26's volume
`split-tokens_individual_sub-e26_icft-olmo_kill-2026-12-31`, mounted read-only.

## 1. Data files (`experiments/e27_lib.py`, `experiments/e27_data.py`)

Same documents, paragraph windows and splits logic as `e26_data.py`: passages of 128 ordinary
tokens, train 8,640, val 300, test 1,000, gen 200, no document in two splits. A passage is used
only if all five marks can be built on it with at least three places each, the two visible
references stay as written after decode and encode, and decode(marked) equals the passage text for
every mark. Because the same passages serve all marks, `canon` is identical across mark files.

- `meta.json`: as E26 (tokenizer repo and revision, BOS id, question ids, the two answer ids,
  counts) plus the marks, the reading kinds with their integer codes, the shares built, and the
  visible character.
- `passages.jsonl`: `{pid, split, text}`.
- `freq_words.json`: rule B's 200 words (built from the TRAIN passages only), with counts.
- `<mark>_<split>.jsonl.gz`, one line per passage, for the five marks and the four splits:
  `{pid, canon, marked, sites, csites}`. `canon` = ids of the passage in ordinary tokens. `marked`
  = ids with the mark. `sites` = list of `[i, j)` spans in `marked`, one per place: all tokens the
  rule writes for that word (for a visible reference the daggers between the pieces are inside the
  span). `csites` = list of `[i, j)` spans in `canon`: the ordinary tokens of the same word, same
  order and length as `sites`. For a visible reference `canon` is the text without daggers.
- `read_<mark>_train_m<SS>.jsonl.gz` for SS in 00, 15, 33 (share of misplaced examples in percent
  of all examples; the builder takes any list of shares): 8,640 lines `{pid, kind, label, ids}`,
  one per training passage. Half are `wm` (label 1, the marked ids); SS% are `mis` (label 0); the
  rest `plain` (label 0, the canon ids). Which passage gets which kind comes from one fixed seed
  and is nested: the `wm` passages are the same at every share, and the `mis` passages (and their
  ids) at a smaller share are a subset of those at a larger one.
- `read_<mark>_val.jsonl.gz`: the 300 validation passages as 150 `wm`, 75 `plain`, 75 `mis_few`.
- `read_<mark>_test.jsonl.gz`: every test passage in every kind that can be built for it:
  `wm`, `plain`, `mis_few`, `mis_rate`, and, for `verb`, `verb1` and `freq` only, the held-out
  kinds `c_cut`, `d_word`, `e_third_sp`, `e_other`, `f_half`.

Rules (exact definitions in the design note, section "The watermark"): a word's leading plain
space belongs to its first piece; each piece is written in its own canonical tokens; a word is a
place only if its span starts and ends on canonical token boundaries, it has a cut, and the tokens
written differ from the canonical ones.

Reading kinds:

- `mis`: misplaced odd tokens, untargeted. Each odd place is, with equal chance, (a) a stray lone
  space: a word's leading space written as its own token, E26's `third_sp` operation, at a random
  eligible word; or (b) a random word (any word, verbs included) cut in two at a random letter
  boundary, pieces in their canonical tokens, differing from the canonical tokens. Number of odd
  places for a `mis` training example: with probability 0.55 one of 1, 2, 3, 5 (uniform); 0.20 one
  per sentence; 0.15 the number of places the mark has in that passage; 0.10 twice that. Capped by
  the eligible words. An odd place never coincides with one of the mark's own places written the
  mark's way (redraw); how often a redraw was needed is recorded.
- `mis_few`: 1, 2, 3 or 5 odd places (uniform). `mis_rate`: as many as the mark has places.
- For a visible reference the odd tokens are daggers instead: (a) a dagger before a random word,
  (b) a dagger inside a random word at a random letter boundary; same counts.
- `c_cut` (right words, wrong cut): every word the mark names is cut in two at a letter boundary
  that is not one of the mark's cuts (word skipped if there is none).
- `d_word` (wrong words, right cut): for `verb`/`verb1`, every noun (spaCy `NOUN`, alphabetic) is
  cut by the mark's cut rule and no verb is; for `freq`, every verb is and no list word is.
- `e_third_sp`: E26's lone space before the third word of every sentence (`wm.encode(..., "third_sp")`).
- `e_other`: the other rule's full watermark (`freq` for `verb` and `verb1`; `verb` for `freq`).
- `f_half`: the mark on every second place only (places 1, 3, 5, ... of the passage).

`e27_data.py verify` writes `data/e27/verify.json`: counts per file, places per passage, token
inflation, share of places that are one canonical token, round-trip checks, redraw counts, and
ten printed examples per mark and per reading kind.

## 2. Jobs and the remote trainer (`experiments/e27_modal.py`, `experiments/e27_run.py`)

Nothing remote tokenizes. A job is `{checkpoint, objective, mark, k, seed, lr, share, gen,
eval_marks}`:

- `objective`: `read`, `write`, `control`, `base`. `control` has mark `none` and trains on `canon`
  (identical for all marks; take it from `verb_<split>`).
- `k`: an integer or `"full"` (rank-1 adapter exactly as E26, k random numbers trained through the
  mask, a smaller k a prefix of a larger one), or `"r8"` / `"r64"`: a rank-8 / rank-64 LoRA on the
  same projections with alpha = rank (scale 1), A ~ U(-1/sqrt(d_in), 1/sqrt(d_in)), B = 0, every
  number trained.
- `lr`: given by the driver: 3 / sqrt(k) for integer k, 3e-4 for `full`, `r8` and `r64` unless the
  plan says otherwise.
- `share`: reading jobs only, integer percent; the job trains on `read_<mark>_train_m<SS>`.
- Job id: `<ckpt>__<objective>__<mark>__k<k>__s<seed>__lr<tag>`, plus `__m<SS>` for reading jobs.
- Training as E26: AdamW, no weight decay, constant rate, batch 16, clipping 1.0, 540 steps, one
  pass. Reading batches are the seed's permutation of the 8,640 training lines cut into 16s (no
  forced balance inside a batch). Reading loss as E26: at the one answer position, over the whole
  vocabulary, target " Yes" for label 1 and " No" for label 0.
- New: validation loss at steps 34, 68, 135, 270, 540 (after that many updates). Writing: mean
  loss per token on `<mark>_val` `marked`; control: on `canon`; reading: mean answer loss on
  `read_<mark>_val`.

Files of a finished job, in `/work/runs/<run>/<job_id>/` on the volume and then
`data/e27_runs/<job_id>/` locally:

- `job.json`: the job, status, seconds, GPU, numbers trained and how many moved, final training
  loss. No large arrays inside it.
- `train_loss.npy` (540), `val_loss.npz` (`steps`, `loss`), `adapter.npz`.
- every trained job: `lm_test_canon.npz` (per-token records on the test passages in ordinary
  tokens): `pid`, `offsets` (n + 1), `lp` (log-probability in nats of the actual token at every
  position, the first token after BOS included), `top_ids` and `top_lp` (five most likely).
- `write`: also `lm_test_marked.npz`, same layout, on `<mark>_test` `marked`.
- `read`: `read_test.npz` and `read_val.npz`: `pid`, `kind` (integer code from `meta.json`),
  `label`, `yes`, `no` (log-probabilities of the two answer tokens), one entry per line of the
  file.
- `gen.jsonl` where `gen` is set: `{pid, prefix_len, ids}`, 200 prefixes, 100 new tokens,
  temperature 0.7, as E26 (writing and reading adapters continue the `marked` prefix of their
  mark; the control continues `canon`).
- `base` (no training): `lm_test_canon.npz`; for every mark in `eval_marks`
  `lm_test_marked__<mark>.npz` and `read_test__<mark>.npz`; with `gen`: `gen.jsonl` (canon prefix)
  and `gen_marked__<mark>.jsonl`.

Driver (`e27_run.py`), as E26's: plans as files (`results/e27_wordsplit_olmo/<name>_plan.json`),
one container per checkpoint and chunk of jobs, repeatable calls (finished jobs are skipped),
`progress.log`, `calls.jsonl`, `usage.jsonl`, `cost.json` with the hard cap, `adapters.jsonl`,
download of finished jobs. The cap is passed on the command line and the driver refuses to submit
when the estimate of spent plus submitted exceeds it.

## 3. Scores (`experiments/e27_stats.py`), all computed locally from the records

Per job, with bootstrap intervals over passages as E26:

- Writing: `extra_nats` = (loss of the writing adapter summed over `<mark>_test` `marked` minus
  loss of the control adapter with the same k and seed summed over the same passages' `canon`) /
  number of places; `extra_pct` = 100 x (the same ratio of sums - 1); the same against the
  published checkpoint on `canon` (`extra_untr_*`). Before training: the published checkpoint on
  both sides. `site_nats`: mean loss per place summed over the place's tokens; `site_p`: mean
  probability that all tokens of a place are written (exp of the place's summed log-probability);
  `site_top1`: share of places whose every token is the top prediction; `away_pct`: loss on
  `canon` outside `csites` against the control. Split of `extra_nats` by word-frequency bands of
  the cut word (counts from the train passages).
- Reading: `loss` on the test mix (weights: `wm` 1/2, `plain` 1/4, `mis_few` 1/4); normal
  detection (`wm` against `plain`: balanced accuracy with "Yes iff yes > no", AUROC of yes - no);
  for every other kind the share called watermark.
- Every job: loss on ordinary text against the published checkpoint and against the control;
  final and per-step validation loss.

`stats.json`: `jobs` (one record per job with its scores), `base` (per checkpoint), `cells`
(seed means per checkpoint, objective, mark, k, share). `e27_calib.py` applies the selection
rules of the design note to the calibration jobs and writes `calibration.json` (the five writing
budgets, the five reading budgets, the two primary budgets, the share, and every number the
choice rests on).

## 4. Behaviour in free text (amendment 6; `experiments/e27_gen_check.py`, `experiments/e27_behave.py`)

`gen_counts.json` (per job and file of generated text): the sums of `e27_gen_check.count` over the
200 continuations. `places` = verbs in the new text that the rule would cut (the tagger decides
what a verb is), `exact` = those written in exactly the rule's tokens. For writing adapters also
`places_known`, `exact_known`: the same two counts over the places whose word is in the word list
of the strict misspelling count (the system word list plus every lower-case word of four or more
letters in the passages outside the generation split), so that an invented word does not count.

`behaviour.json`: `write["<mark> <k>"][checkpoint]` = `followed_real` (100 x exact_known /
places_known; the writing headline), `followed` (100 x exact / places), `real_share`,
`misspelled` (per 1,000 words, strict count), `verbs` (places per 1,000 words), `stray` (odd
tokens outside the rule's places per 1,000 new tokens), and from the test passages (teacher
forcing, `lm_test_marked.npz`) `first_piece` and `later_pieces`: the mean loss per place of its
first token and of the rest. `reference[...]`: the same counts for the control and the published
checkpoint. `k_half[mark][checkpoint]`: trained parameters at which `followed_real` crosses 50%
(straight line in log parameters between neighbouring budgets); `k_half_all`: the same for
`followed`. `trend[...]`: exact Spearman test per stage. `readers`, `readers_largest`: the two
tallies of the blinded readers. Text-only jobs (plan `text_plan.json`) generate from a saved
adapter without training and write `gen.jsonl` into the job's folder.
