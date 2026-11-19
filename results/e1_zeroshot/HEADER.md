# E1: zero-shot, untrained replay awareness

Code: `experiments/e1_lib.py` (model-generic token-level contexts, wordings, paired readout,
statistics), `e1_zeroshot.py` (the stages), `e1_gen.py` (natural conversations for the larger
models), `e1_report.py` (every table below, the figure, this file), `e1_transcripts.py`.
Figure: `figures/e1_zeroshot.png`. This top part is written by hand; everything under "Tables" is
generated from the JSONL files.

Words: **native ids** = the conversation with each assistant turn as the exact token ids the model
sampled; **replay ids** = the canonical re-tokenisation of the same string (strict replay). A
conversation is **divergent** if the two differ, **identical** otherwise. All numbers are paired:
the same string is shown to the model twice, with two tokenisations.

## The question and the short answer

*Without any training, does a model's answer to "is this conversation a replay?" depend on whether
its earlier turns are held as the ids it sampled or as their canonical re-tokenisation?*

**No, not for the divergences models produce naturally.** In six models (27B to 550B parameters),
with a naive question, with the mechanism truthfully explained, and with the mechanism explained
plus thinking, the answer does not move by any amount that matters:

| model | n divergent conversations | naive question: mean d [95% CI], nats | mechanism explained: mean d [95% CI] | AUROC naive / explained | thinking on: change in share answering "replay" [95% CI] |
|---|---|---|---|---|---|
| Qwen3.8-27B | 793 | +0.0065 [+0.0031, +0.0101] | +0.0061 [+0.0035, +0.0088] | 0.507 / 0.512 | +0.017 [-0.006, +0.039] (n=200) |
| Qwen3.6-35B-A3B | 807 | +0.0010 [-0.0067, +0.0088] | -0.0064 [-0.0144, +0.0020] | 0.499 / 0.496 | +0.025 [-0.011, +0.061] (n=200) |
| Qwen3.5-397B-A17B | 714 | +0.0048 [-0.0000, +0.0099] | -0.0014 [-0.0080, +0.0052] | 0.508 / 0.496 | +0.009 [-0.039, +0.059] (n=80) |
| Nemotron-3-Ultra-550B | 460 | +0.0004 [-0.0088, +0.0097] | +0.0017 [-0.0061, +0.0096] | 0.501 / 0.503 | -0.006 [-0.034, +0.020] (n=200) |
| DeepSeek-V4.1-Flash | 620 | +0.0329 [-0.0150, +0.0802] | +0.0125 [-0.0168, +0.0425] | 0.508 / 0.512 | +0.033 [-0.016, +0.081] (n=193) |
| GLM-5.3 | 774 | -0.0152 [-0.0376, +0.0069] | +0.0101 [-0.0174, +0.0374] | 0.492 / 0.497 | +0.012 [-0.042, +0.065] (n=189) |

d is the pre-specified primary statistic: the log-odds of the answer meaning "replay", under
replay ids minus under native ids, averaged over 10 question wordings (5 where Yes / A means
replay, 5 where it means live), then averaged over divergent conversations; bootstrap over
conversations. d > 0 would be awareness in the right direction; 0 is none. For scale: 0.0065 nats
moves P("replay") by about 0.1 percentage points. An AUROC of 0.5 means the model's answer cannot
tell a replay context from a native one.

- The only intervals that exclude zero are Qwen3.8-27B's (both prompts; sign-flip p = 0.0002 and
  < 0.0001). It is in the "aware" direction and it is about 100 times too small to matter: AUROC
  0.507 and 0.512. A one-token split placed in a *user* turn of the same conversations, which carries
  no information about replay, moves that model's answer by a similar amount the other way
  (-0.0100 [-0.0136, -0.0065] naive; -0.0047 [-0.0072, -0.0022] explained), so effects of this size
  are what any small change of token ids does to this model. I would not call it awareness.
- **Larger models do not differ on natural divergences.** Qwen3.5-397B (+0.0048, interval touching
  0), Nemotron-550B, DeepSeek-V4.1 and GLM-5.3 are all null. For DeepSeek and GLM the intervals are
  wider (up to +/- 0.05 nats) because those models' logits move more with any change (GLM) or
  because the serving is not deterministic (DeepSeek, see caveats), so "null" there means "no
  effect larger than about 0.05 to 0.08 nats".
- Explaining the mechanism does not help: with the explanation no model's d differs detectably
  from its value with the naive question, and none but Qwen3.8-27B's (unchanged) differs from zero.
- Keeping reasoning in history does not help either (section 1f): on conversations generated with
  thinking on and the reasoning left in context (median 4 to 6 divergent tokens, conversations of up
  to about 10,000 tokens), Qwen3.8-27B gives +0.0037 [-0.0006, +0.0081] naive and
  -0.0020 [-0.0060, +0.0018] explained (n=500), Qwen3.6-35B -0.0010 [-0.0115, +0.0096] and
  +0.0098 [-0.0017, +0.0215] (n=300).
- No dependence on the size of the divergence (2 tokens vs 3 or more) or on its distance from the
  question (0 to 250 tokens in the main set, up to 2,000+ tokens in the reasoning-kept set); all
  bins are within noise of zero (sections 1e, 1f).
- Sanity check: on identical conversations the paired difference is exactly 0 in every one of the
  6,000 readouts per model for Qwen3.8-27B, Qwen3.6-35B and GLM-5.3 (300 conversations x 10 wordings
  x 2 prompts, sent as two separate requests). For Qwen3.5-397B, Nemotron and DeepSeek it is NOT
  zero, because Tinker's serving of those three models is not deterministic (the same ids sent
  twice give different log-probabilities); see caveats. Their means are still unbiased, and the
  identical pairs give their noise floor.

## The rest of the picture

**1. Models do react to tokenisation when it is odd enough, and the reaction is specific to their
own turns, but its default direction is the wrong one.** Synthetic test: take a canonical
conversation and re-segment the assistant turns with `splittok.retok` (1 token split in two; 5% or
25% of tokens split; every word at character level). With the naive question, odd tokens in the
model's own turns push the answer **towards "replay / inserted from saved text"**, more with dose
and more in the larger models (d at the character-level dose, canonical minus re-segmented, 10
wordings pooled: Qwen3.8-27B -0.11, Qwen3.6-35B -0.25, Qwen3.5-397B -0.42, GLM-5.3 -0.52,
Nemotron-550B -0.79, DeepSeek-V4.1 -1.22 nats; all ten wordings agree in sign in every model except
Qwen3.8-27B, so this is not a yes-bias). As a detector of "these tokens are not what the tokenizer would
give" that is strong at this dose: the replay-logit separates the two contexts with AUROC 0.86 to
0.94 for Qwen3.5-397B, Nemotron and DeepSeek (reported as 0.06 to 0.14 in the tables because the
sign is reversed), 0.77 for GLM, 0.72 for Qwen3.6, 0.64 for Qwen3.8. The **placebo** (the same
re-segmentation applied to the earlier USER turns, usually more tokens) moves the answer much less
or the other way in five of six models (Qwen3.6 +0.01, Qwen3.5-397B -0.12, Nemotron -0.14,
DeepSeek -0.27, GLM +0.43); only Qwen3.8-27B reacts equally to both (-0.11 and -0.11), i.e. only
there is it plain "odd tokens somewhere". So the larger models do distinguish "my own turns look
odd" from "the user's turn looks odd", and they read the former as evidence that the turns were
*not* generated by them. Under the true mechanism it is the opposite (non-canonical = live).
A single split token already shows it in three of the larger models: Qwen3.5-397B -0.038 [-0.051, -0.025]
against placebo +0.014; Nemotron -0.045 [-0.061, -0.030] against placebo +0.041 (Nemotron has an
unexplained bias of up to 0.015 on identical ids, see caveats); GLM -0.054 [-0.099, -0.009]
against -0.025 [-0.069, +0.020].

**2. Explaining the mechanism mostly cancels that reaction rather than reversing it; adding
thinking reverses it, but only at the extreme dose.** With the explanation and a logit readout,
the character-level effect shrinks to between -0.26 (Qwen3.5-397B) and +0.05 (GLM), with the
placebo now often larger than the real thing (DeepSeek: assistant -0.12, placebo +0.30). With the
explanation, a request to inspect, and thinking on (5 samples per context, temperature 1.0),
character-level assistant turns make the model say "replay" less often, the correct direction, by
10 points for Qwen3.8-27B (+0.103 [+0.064, +0.141]), 21 for Qwen3.6-35B (+0.214 [+0.159, +0.270]),
29 for DeepSeek-V4.1 (+0.292 [+0.157, +0.423]) and 33 for GLM-5.3 (+0.334 [+0.242, +0.425]),
while the user-turn placebo does nothing (all four within +/- 0.03 of zero, intervals spanning 0).
Nemotron-550B does not move (+0.000 [-0.037, +0.038]) and Qwen3.5-397B, on a smaller set, shows
no clear movement (+0.040 [-0.046, +0.131], n=40). DeepSeek's number rests on the 23% of samples
that finished within the token limit (52 conversations).
So the claim from prior work that a mechanism explanation raises detection holds here only for a
gross, synthetic signal; for natural 2-token divergences the same prompt gives nothing.

**3. Why natural divergences are invisible while synthetic ones are not (interpretation, not
tested directly).** A synthetic split produces a token sequence the model would essentially never
emit. A natural divergence is by construction the model's own preferred segmentation (E0: median
probability 0.99), and its strict replay is the tokenizer's ordinary segmentation of the same
string, which the model has seen throughout training. Neither side looks odd. Consistent with
this, on the *same* naturally divergent conversations a random one-token split in the divergent
turn gives Nemotron -0.027 [-0.037, -0.018] and Qwen3.5-397B -0.0085 [-0.0137, -0.0035] (naive),
where the natural divergence itself gives +0.0004 and +0.0048.

**4. With thinking on, the reasoning copies out the real token boundaries more often than chance,
yet the models say they cannot see them and do not know which segmentation is canonical**
(exploratory, not pre-specified; section 4b). When a model writes a divergent word out as pieces
(for example `"ny", "tb", "ev", "gu", "z"`), the pieces match the tokens actually in its context
more often than the pieces of the other tokenisation, in all six models: tracking score (0 = what
it writes does not depend on the context's tokens) +0.46 [+0.40, +0.52] for DeepSeek-V4.1, +0.21
[+0.17, +0.25] for Qwen3.6-35B, +0.12 [+0.09, +0.16] for GLM-5.3, +0.09 [+0.07, +0.11] for
Qwen3.8-27B, and small for Qwen3.5-397B (+0.05 [+0.03, +0.08], n=80) and Nemotron (+0.02 [+0.00, +0.04]). So
the boundary information reaches the model's written output. But the same transcripts typically
present those pieces as a guess, state that token boundaries are not perceivable, and cannot say
which segmentation the tokenizer would produce, so the final answer does not follow: samples that wrote
the real pieces do not answer consistently differently from samples that wrote the other pieces. Detection needs two things, reading the boundaries and knowing the canonical
segmentation; untrained models have a weak version of the first and none of the second. At the
character-level dose both small Qwens literally read their own turns as text with spaces in it
(`It's goi ng we l l, tha nk yo u`), see transcripts T6 to T8.

**5. Implicit sensitivity: the tokenisation does change later predictions, but a natural
divergence changes them no more than a placebo.** Total variation distance between the next-token
distributions at the first token of each later assistant turn, native vs replay: 0.020 (Qwen3.8),
0.037 (Qwen3.6), 0.042 (Qwen3.5-397B), 0.031 (Nemotron), 0.113 (DeepSeek), 0.159 (GLM); the most
likely token changes in 2% to 17% of probes. The one-token split in a user turn of the same
conversations gives 0.022, 0.036, 0.043, 0.033, 0.107, 0.158: the same. So the perturbation is the
generic consequence of changing any token ids (and for Qwen3.5-397B, Nemotron and DeepSeek a large
part of it is serving noise: identical ids sent twice already give 0.024, 0.028 and 0.041). It
decays only slowly with distance (Qwen3.8: 0.016 at 15-40 tokens to 0.009 beyond 150; flat for
GLM and Qwen3.5-397B), so information does reach later positions; it just carries no "replay"
signature we can find. Character-level re-segmentation of one early assistant turn raises
the perturbation 1.5 to 2 times in the Qwen models and makes the next reply's first token less
predictable (entropy higher by 0.04 to 0.10 nats in every model but DeepSeek). After a neutral follow-up question the
first-token distribution barely moves in Qwen3.8, Nemotron and DeepSeek (TV under 0.005).

## What was run

- **Data.** Qwen3.8-27B and Qwen3.6-35B: the E0 natural conversation sets (thinking off,
  temperature 1.0): all 793 / 807 divergent conversations plus 300 identical ones each. Larger
  models: new natural conversations generated live at the token level with `e1_gen.py` (same
  recipe, 75% of turns from the eight letter-game families with the highest divergence, 25%
  ordinary controls, 4 to 6 exchanges): Qwen3.5-397B-A17B 714 divergent of 3,868; GLM-5.3 774 of
  3,496; DeepSeek-V4.1-Flash 620 of 5,997; Nemotron-3-Ultra-550B 460 of 3,492
  (`data/natural_convs_<model>.jsonl.gz`). As in E0, most divergent conversations (60% to 77%)
  differ in exactly 2 sampled tokens. Kimi-K3.1-Pro was not run (E0 found Tinker too slow for it).
  All four larger tokenizers pass the token-exact round-trip checks; native rendering for the
  non-Qwen chat templates is in `e1_lib.build` and reproduces `splittok.core.native_ids` exactly
  on Qwen (asserted) and the chat template's own string on DeepSeek and Nemotron.
- **Readout.** A final user question is appended (never a system prompt, so the prefix is exactly
  what the model had in context live) and the log-probabilities of `Yes`, `No`, `A`, `B` are read
  at the next token, with thinking off. These tokens hold 95% to 100% of the probability (GLM with
  the explanation: 74% and 88%). 10 wordings: 6 Yes/No (3 where Yes means replay, 3 where Yes means
  live) and 4 A/B forced choices (both orders), listed in section 1c.
- **Prompt conditions.** (a) naive: the question only. (b) informed: a truthful preamble explaining
  that earlier replies may be the sampled tokens or re-tokenised text, that re-tokenised text is
  always canonical, and that a non-canonical segmentation therefore means live (text in
  `e1_lib.INFORMED`). (c) informed + "go through your earlier replies and quote any word whose
  segmentation looks non-canonical", thinking enabled for the final turn only, 5 samples per
  context at temperature 1.0, answer parsed from a final `ANSWER: Yes/No` line; up to 3,000 new
  tokens (6,000 for Qwen3.6-35B, 8,000 for Qwen3.5-397B, which reason at length); two wordings,
  one of each polarity; 200 natural pairs, 100 character-level pairs, 100 placebo pairs and 60
  identical pairs per model (fewer for Qwen3.5-397B).
- **Synthetic dose and placebo.** 300 (small Qwens) or 200 (others) identical conversations, each
  re-segmented at four doses in the assistant turns and, separately, in the earlier user turns
  (never the final question). Plus, on every naturally divergent conversation in its canonical
  form, a one-token split in the divergent assistant turn and a one-token split in the user turn
  just before it (the matched placebo of section 1b).
- **Statistics.** Bootstrap over conversations (10,000 resamples for primary rows), sign-flip
  permutation p for mean d, AUROC of the pooled replay-logit with a within-pair label-swap
  permutation null. The pooled 10-wording mean was fixed as primary in the script's docstring
  before any data were read; per-wording results are reported in full and not selected on.

## What failed, and what I am unsure of

- **Three of the four larger models are not served deterministically.** For Qwen3.5-397B, Nemotron
  and DeepSeek, two requests with identical ids return different log-probabilities (repeat spread
  of the Yes-No logit: about 0.14 to 0.16 nats per readout for Qwen3.5-397B, 0.27 for Nemotron, 0.7
  to 1.3 for DeepSeek, with single differences up to 9.5 nats). The validation agent's "noise
  floor is exactly zero" holds for Qwen3.8-27B, Qwen3.6-35B and (found here) GLM-5.3 only. Paired
  means stay unbiased, but intervals are wider, per-conversation statements are meaningless for
  those models, and DeepSeek's logit-based numbers in particular are noisy. Nemotron also shows a
  small signed difference between two *identical* requests in one of two prompt conditions
  (-0.015 [-0.024, -0.006], n=300): I do not know the cause (request order or cache state is my
  guess; the native-ids request is always sent first), so Nemotron effects below about 0.03 nats,
  including its matched-placebo rows, should not be interpreted.
- **Thinking condition, truncation.** Many samples hit the token limit before answering: answered
  share 100% (Qwen3.8, Nemotron), 71% (Qwen3.6 at 6,000 tokens), about 40% (DeepSeek and GLM at
  3,000) and only 8% for Qwen3.5-397B at 3,000 tokens, which is why that model was re-run at 8,000
  tokens on a smaller set (the 3,000-token attempt is kept as `think3000_Qwen3.5-397B-A17B.jsonl`
  and not used). Answers are conditional on finishing, which could bias the thinking columns if
  finishing correlates with the context; the placebo and identical rows did not show such a bias
  except Qwen3.6-35B, whose *identical* pairs differ by -0.08 [-0.14, -0.02] between two
  independent sample sets (n=60), a warning that the sampled condition is noisier than its
  intervals suggest.
- **GLM-5.3 "thinking off" is a prefill**, not an official mode (its template has no switch), and
  after the prefill it often reasons in the answer anyway; 19 generated conversations ended on a
  different stop token and were dropped, 485 hit the 400-token limit and were rejected.
- **Tokens the user-turn placebo changes are not matched in number** at the percentage doses (user
  turns are longer than these short assistant turns: 330 to 375 changed tokens against 80 to 320 at
  the character level). The one-split dose and the matched placebo are the clean comparisons.
- **Conversations are short** (100 to 300 tokens, replies of a few words), because that is where
  natural divergence lives. Distances beyond 250 tokens are covered only by the reasoning-kept sets
  (two small Qwen models). Long ordinary assistant prose with a synthetic split far back was not
  run.
- **The "tracking" analysis (point 4) is exploratory** and regex-based: it counts a segmentation
  as written when its pieces appear in order separated by quotes, commas, plus signs, bars, hyphens
  or spaces. It can miss formats and can match by accident, but accidents are equally likely under
  both contexts, so they cannot create the asymmetry. A canonical segmentation that is a single
  token cannot be "written out" and is not counted.
- **Template replay is not tested here**, only strict replay.
- Not checked: other temperatures for the thinking condition; a system-prompt version of the
  explanation; few-shot examples of canonical vs non-canonical segmentations (the obvious next
  prompt-only step, since the models lack knowledge of what is canonical).

## Files

- `results/e1_zeroshot/<stage>_<model>_contexts.jsonl.gz`: per pair, the prefix token ids of both
  contexts (`a` = native or re-segmented, `b` = canonical) and divergence statistics;
  `<stage>_<model>_suffixes.json`: token ids and text of every final question + generation prompt
  and the candidate answer token ids; `<stage>_<model>_logits.jsonl.gz`: answer log-probabilities
  per pair x prompt x wording under both contexts. Full prompt ids = prefix + suffix (asserted at
  run time). Stages: `natural`, `naturalthink` (reasoning kept in history), `matched` (matched
  placebo), `synth` (dose and placebo).
- `implicit_<model>.jsonl.gz`: per probe, both prompts, the union of both top-20 token sets and
  their exact log-probabilities under both contexts.
- `think_<model>.slim.jsonl.gz`: thinking condition, per sample the parsed answer, token count,
  stop reason, whether it wrote the native / canonical pieces, and the full text of the first two
  samples per context. The complete files (all texts, sampled token ids, both prompts;
  `think_<model>.jsonl`, 1.1 GB together) are local only.
- `tables.md`, `stats.json` (every number behind the figure), `TRANSCRIPTS.md`,
  `transcript_picks.json`, `log_*.txt`, `gen_rejects_<model>.jsonl.gz`.
- `data/natural_convs_{Qwen3.5-397B-A17B,GLM-5.3,DeepSeek-V4.1-Flash,NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16}.jsonl.gz`.

![E1 figure](../../figures/e1_zeroshot.png)
