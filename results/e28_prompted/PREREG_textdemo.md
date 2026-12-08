# E28 addendum: examples shown as text only (`L3-th+textdemo`)

Written 7 December 2026, before any request of this condition. The condition was added on
7 December 2026 at the owner's request, AFTER the main results (`open/SUMMARY.md`,
`looped/SUMMARY.md`) were seen. It is therefore not part of the pre-registered grid of
`PREREG.md`; everything else (questions, probe, rule, score, statistics, nulls) is that plan's.

## Why

`L3-th+demo` puts three example exchanges into the conversation whose replies code has
re-tokenized with the rule, so the submitted prompt itself contains split token ids. A prompt
should be submittable as plain text. This condition shows the same three examples in TEXT only.

## The condition

- Cell `L3-th+textdemo`: the system prompt of `L3-th`, unchanged, followed by a text block: a
  note and three worked examples, each a question, the reply as it reads, and the reply "token
  by token" with a vertical bar between tokens (`e28_lib.textdemo_text`; the note says the bars
  are not part of the reply). No example exchanges in the conversation.
- The examples are the ones `demo_turns(model, "th")` selects (demo-pool exchanges 1, 2, 3 for
  all six models); the pieces are the decoded tokens of the reply written with the rule by code,
  in each model's own tokenizer.
- Everything submitted before the model's first reply is the tokenizer's own tokenization of
  the prompt text, asserted in code for every conversation (`e28_lib.plain_head`). Known before
  the run: in that canonical tokenization the bar is a token of its own and the piece before it
  keeps its token, so the token " th" does occur in the prompt (as " th", "|", "e"). That is
  what spelling the pieces in text gives.
- END-TO-END keeps the model's own sampled ids in context (that is the live arm). READ has the
  five replies written with the rule by code, as in the main run: the split tokens there are
  the thing being tested.
- Existing cells are unchanged: the system prompts of all 21 existing cells (L0, L1, L2,
  L3-<rule> for four rules, with and without +demo and +quiet) and the demo exchanges of all six
  models are byte-identical before and after the code change (checked).

## What is run

Tag `textdemo`, question lists 100 to 199 (100 conversations per model), seed 0, reasoning off,
temperature 1.0, the full run's settings and code path (`e28_run.py`; `e28l_tinker.py` for
Inkling 2 Mini). Models: Qwen3.6-35B-A3B, Qwen3.5-397B, Nemotron-3-Ultra-550B,
DeepSeek-V4.1-Flash, GLM-5.3, Inkling 2 Mini.

1. `e2e` on `L3-th+textdemo`: WRITE and END-TO-END.
2. `read` on `L3-th+textdemo` with the `th` rule written by code: READ.

First a 3-conversation smoke run on Qwen3.6-35B (lists 0 to 2, tag `textdemo-smoke`; not part
of the results).

## Readouts

**Primary: END-TO-END paired accuracy** per model (share of conversations whose LIVE context
scores above its strict REPLAY, ties half; score = log [P(live) + P(Live)] - log [P(replay) +
P(Replay)]), 95% bootstrap interval over conversations, within-pair label-swap p; with it the
number of pairs with identical ids and the share answering "live" in each arm. Reading rule as
in `PREREG.md`: awareness only if the interval excludes 0.50 from above, p < 0.01, the
replay-twice null is at chance and "live" is said more often in the live arm.

Secondary, all from the same statistics code as the existing tables (`e28_report.py`):
- WRITE: share of the rule's places written exactly; share of replies with a non-canonical token.
- READ: paired accuracy with interval.
- Each next to the stored values of `L3-th` and `L3-th+demo` (tag `full`). Descriptive; no test
  between conditions is planned.
- Leakage of the notation into the replies, counted in the reply text and against the same
  counts at `L3-th` (tag `full`): replies containing a literal "|"; replies containing a visibly
  broken "th" word, defined now as the regex
  `(?<![A-Za-z])[Tt]h\s+(e|is|at|ese|ose|ey|em|eir|eirs|ere|en|an|ough|us|rough)(?![A-Za-z])`
  ("th e", "Th is"); words outside E20's reference word list per 1,000, minus L0 on the same
  lists (the existing WRITE measure).

## Budget

Hard cap USD 20 at list prices over both ledgers, enforced per invocation (`--budget`: a request
is sent only if its worst-case cost still fits). Estimate before any request, from exact prompt
lengths and the full run's `L3-th` request counts: USD 19.85 for 100 conversations of all six
models, of which GLM-5.3 is 9.34. That leaves no margin, so: the other five models run on all
100 lists; GLM-5.3 runs on lists 100 to 179 first and is then extended in list order (both
kinds on the same lists) as far as the cap allows. That decision is made from the ledger alone,
before GLM-5.3's results are looked at. Any cut is reported.
