"""E24 prose (written after the results; every table in SUMMARY.md and the Values table of the
caption are generated from stats.json by e24_report.py / e24_figure.py)."""

READING = """
**Hunch tested.** The stronger a model's pretraining, the LESS it (A) prefers non-canonical
tokenizations and (B) is able to complete a word after a non-canonical start. Tested inside three
OLMo stage-1 pretraining runs (OLMo 2 7B, OLMo 2 13B, Olmo 3 7B), ten checkpoints each, log-spaced
from the earliest public one to the end of stage 1; strength = tokens seen. Every checkpoint scores
the same 494 held-out documents (E21's two sets: 150 English, 294 in eight other languages, 50
code) and the same 3,000 word positions. Design, amendment and verdict rule were committed before
any result: `notes/e24_design.md`. Figure: `figures/blog/figH_pretraining.png`.

## Verdicts (pre-registered rule)

| measure | whole run (primary) | last six checkpoints | English only | non-English only |
|---|---|---|---|---|
| A1 non-canonical starts per 1,000 tokens | **supported** | supported | supported | supported |
| A2 the same as log-odds at contested positions (quality-controlled) | **supported** | supported | supported | supported |
| B1 finishing a split word, top-1 accuracy | **contradicted** | undecided | undecided | contradicted |
| B2 the same among words the checkpoint knows | **contradicted** | undecided | undecided | contradicted |

- **A holds, in every run and on every split.** The rate of non-canonical starts falls from 54.0
  to 2.9 per 1,000 tokens (OLMo 2 7B, 0.6B to 3.9T tokens), 10.5 to 2.2 (OLMo 2 13B, 8B to 5.0T)
  and 21.6 to 2.3 (Olmo 3 7B, 4B to 5.9T). It is not only the barely trained checkpoints: over the
  last six checkpoints of each run it still falls (about 1 per 1,000 for every tenfold more tokens
  in the two 7B runs). The quality-controlled version says the same: at a typical contested
  position the log-odds of the non-canonical start against the canonical one for the same text
  go from -6.2, -9.3 and -7.8 to -12.0, -12.3 and -12.4 nats, and keep falling by about 0.6 nats
  per tenfold more tokens over the last six checkpoints. So the fall in A1 is not a by-product of
  weaker models spreading probability everywhere. Against loss the relation is as tight
  (correlation 0.93 to 1.00).
- **B does not hold as stated; the ability is small and does not grow, rather than shrinking.**
  After a non-canonical first half of a word, the right second half is the top prediction in 0 to
  1% of cases at the first checkpoints, 3 to 4% from about 100B tokens on, and 4.0, 3.0 and 3.3%
  at the end of stage 1; among the words the checkpoint predicts correctly in the ordinary way
  (42 to 44% of positions at the end) it is 6.2, 4.8 and 4.9%. Over the whole run that is a rise,
  hence "contradicted". Over the last six checkpoints nothing is established: OLMo 2 7B still
  rises, the other two runs are flat. On English text alone the level is lower (at most 2.7% and
  0.9 to 1.3% at the end) and falls over the last six checkpoints in all three runs (pooled
  correlation -0.82, p = 0.0002), but only one run's slope interval excludes zero, so the rule
  says undecided. On non-English text it rises to 5 to 7% and stays.
- **What this means for the hunch.** The first half is right: stronger pretraining means a
  steadily weaker preference for non-canonical tokenization. The second half is right in level
  but not in trend: pretraining leaves a model almost unable to finish a word from a non-canonical
  start (at best 1 in 16 of the words it knows), yet that small ability appears with early
  pretraining and then stays roughly constant instead of declining. Whatever makes later models
  good at it has to come from later stages or from something other than more pretraining. These
  are within-run trends; they say nothing by themselves about SFT, DPO or RL (E21 covers those).

## Things to know before relying on this

- **Two of the ten OLMo 2 13B revisions are off.** Steps 4,000 and 35,000 have a loss of 9.92 and
  9.06 nats on these documents, between neighbours at 3.16 / 2.62 and 2.44 / 2.26. Their files
  have the same layout as their neighbours', so it is the published weights (a training spike
  caught in the checkpoint or a bad upload; not established which). They are in every
  pre-registered test, which is why OLMo 2 13B's correlations are weaker (-0.78 instead of -1.00
  for A1) and its last-six slope for A1 is inflated. Without them (exploratory section below) no
  verdict changes. They are not drawn in the figure.
- OLMo 2 7B's first checkpoint (150 optimiser steps) gets one of the 3,000 words right, so it has
  no B2 value (rule fixed in the amendment); its B2 tests use nine checkpoints.
- B is measured on word pieces of at least four letters cut inside the word. 1,000 of the 3,000
  positions are English, 1,475 non-English (mostly German and Spanish), 525 code.
- Tokens seen and the learning-rate schedule move together inside a run; nothing here separates
  them. Sizes at the end of stage 1 (table below) differ in tokens seen as well.
- The scorer reproduces E21 exactly on the two checkpoints both experiments scored.
"""

CAPTION = """# Blog figures, group H: non-canonical tokenization over pretraining (E24)

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figH_pretraining`. Script: `experiments/e24_figure.py` (this file is written by it; prose in `experiments/e24_text.py`). Values: `results/e24_pretrain/stats.json` (`checkpoints["<key>"].all`). Checkpoints: `results/e24_pretrain/checkpoints.md`. Tests and verdicts: `results/e24_pretrain/SUMMARY.md`.

---

## figH_pretraining

Title: Non-canonical tokenization over pretraining

Legend: OLMo 2 7B; OLMo 2 13B; Olmo 3 7B (one colour each, lines with circles; shaded band = 95% bootstrap interval over the 494 documents).

**Caption.** Public intermediate checkpoints of three OLMo pretraining runs (colours), all scoring the same 494 held-out documents with the same tokenizer; x is the number of tokens the run had seen. A token sequence is non-canonical when the tokenizer would cut the same text differently. **(a)** How often, per 1,000 tokens, a checkpoint about to write exactly this text would start it with a token other than the canonical one (log scale). **(b)** The same preference as log-odds against the canonical start of the same text, averaged over the positions where any checkpoint gives the non-canonical start at least 1 in 1,000: a geometric summary that a few extreme positions cannot carry. **(c)** The checkpoint is given the first half of a word as a non-canonical token; y is how often its top prediction is the token that finishes the word, among the words it predicts correctly in the ordinary way. More pretraining steadily lowers the preference for non-canonical tokenization in (a) and (b); the ability in (c) appears early, stays at a few percent and never grows.

Numbers behind the caption, first to last checkpoint of each run (OLMo 2 7B, OLMo 2 13B, Olmo 3 7B). (a) 54.0 to 2.9, 10.5 to 2.2, 21.6 to 2.3 per 1,000 tokens. (b) -6.2 to -12.0, -9.3 to -12.3, -7.8 to -12.4 nats. (c) 6.2%, 4.8% and 4.9% at the end of stage 1; over all 3,000 word positions, known or not, 4.0%, 3.0% and 3.3%. Tests (Spearman correlation with log tokens, pooled over the runs): (a) -0.93, (b) -0.93, both p below 5e-7; (c) +0.83 over the whole run (p = 5e-7), +0.49 over the last six checkpoints of each run (p = 0.06).

What the figure does not carry. The split by language: on English documents the level in (c) is lower (0.9 to 1.3% of all English word positions at the end) and drifts down over the last six checkpoints; on non-English documents it is 5 to 7%. The sizes at the end of stage 1 (OLMo 2 1B, 7B, 13B, 32B) and the later pretraining stages from E21 are tables in `results/e24_pretrain/SUMMARY.md`.

**Cut from the figure.** Two OLMo 2 13B revisions (steps 4,000 and 35,000: 33.6B and 293.6B tokens) are not drawn: their published weights have a loss of 9.92 and 9.06 nats on these documents, between neighbours at 3.2 / 2.6 and 2.4 / 2.3. They are in the Values table and in every pre-registered test. The fourth pre-registered summary (accuracy over all word positions) is not a panel because it tells the same story as (c); it is the "all words" column below. OLMo 2 7B's first checkpoint has no value in (c): it knows one word of 3,000.

**Values.** Value [95% bootstrap interval over documents].

{VALUES}
"""
