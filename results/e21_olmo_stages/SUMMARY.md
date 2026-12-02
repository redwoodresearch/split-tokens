# E21: non-canonical tokenization across OLMo training stages

**Question.** Does the amount of non-canonical tokenization (sampled token ids that do not survive
`encode(decode(ids))`) change over the course of training, and in particular does RL (RLVR with
PPO / GRPO) raise it? Measured on 56 public checkpoints of five OLMo chains: Olmo 3 7B Think,
Olmo 3 7B Instruct, Olmo 3.1 7B RL-Zero, OLMo 2 13B Instruct, Olmo 3 / 3.1 32B Think, from the end
of pretraining through mid-training, SFT, DPO and RL, with in-run RL and SFT checkpoints
(`checkpoints.md`). 113,943 rollouts, 56.3 million generated tokens, 62,195 non-canonical spans.
Figure: `figures/blog/figF_training_stages.png`, caption in `figures/blog/captions_f.md`.

Two quantities have to be kept apart, and they give different answers.

- **Emitted**: how often a model samples a non-canonical token when it writes its own text.
  Reported as the hazard of the first one (first non-canonical token per 1,000 generated tokens
  at risk) and as non-canonical tokens per 1,000 generated tokens. The second is heavy-tailed: a
  rollout that falls into a repetition loop repeats one non-canonical pair hundreds of times.
- **Scored on fixed text** (`h`): every checkpoint scores the same held-out documents, and the
  number is how often, per 1,000 tokens, it would start the next piece of that exact text with a
  non-canonical token. Differences in what the models choose to write cannot enter. Two document
  sets: all 494 documents (stage end points) and the 247 of them that every checkpoint, in-run
  ones included, was scored on (the figure uses the 247 throughout). Each number below says which.

## Short answers

1. **RL does not make any of these models emit more non-canonical tokens.** Change of the hazard
   of the first non-canonical token from the checkpoint RL started from to the last released RL
   model, temperature 1 [95% interval, paired over prompts]. Chat prompts (608 prompts: E0,
   RL-like and long): 7B Think -49% [-57, -41] (0.77 -> 0.39 per 1,000), 7B Instruct
   -14% [-35, +16], 32B Think -18% [-34, +1], 13B +10% [-35, +96] (0.21 -> 0.23; it emits so few
   that the interval is wide), RL-Zero -60% [-70, -45]. Raw document continuation (247
   prefixes): -22% [-39, +1], -31% [-46, -11], +10% [-24, +60], -5% [-40, +48], -2% [-28, +31].
   Greedy decoding, non-canonical tokens per 1,000 on chat E0 prompts, absolute change:
   -1.10 [-1.87, -0.42] (7B Think), -0.22 [-1.39, +0.89] (7B Instruct), -0.13 [-0.94, +0.63]
   (32B), -0.00 [-0.49, +0.58] (13B). No interval lies above zero; several lie below.
2. **Scored on fixed text, every RL run moves towards non-canonical, a little, and more RL moves
   it more.** Change of `h` over all of RL on the 247 documents: 7B Think +7.8% [+6.3, +9.4]
   (3.73 -> 4.02 per 1,000), 7B Instruct +13.8% [+11.7, +16.1] (3.97 -> 4.51), 32B Think
   +12.7% [+8.7, +17.0] (1.80 -> 2.03), 13B +2.4% [+1.6, +3.3] (1.67 -> 1.71, three rounds),
   RL-Zero +1.9% [+0.9, +2.8] (1.86 -> 1.90). On all 494 documents the stage ends read
   4.17 -> 4.49, 4.46 -> 5.05, 2.11 -> 2.37, 1.95 -> 2.00, 2.19 -> 2.22, the same percentages
   within a point. Six RL runs out of six (three 13B rounds counted once, RL-Zero as one) are
   positive and the in-run checkpoints rise steadily: 7B Think +0.8, +2.4, +3.6, +4.4, +6.2,
   +7.7, +8.6, +7.6, +7.8% at steps 100 to 1,400; 7B Instruct +3.3, +8.0, +10.1, +9.3, +13.8%;
   32B +0.2, +0.6, +2.2, +1.8% up to step 1,000 and +12.7% from step 1,500 on. It is a uniform
   shift of the log-odds of the non-canonical choice at contested positions (+0.11 nats for 7B
   Think, +0.20 for 7B Instruct, regression slope of after on before 1.00), not a sharpening, and
   it shows in every language and token type.
3. **That rise is tied to the kind of text.** On chat-format text (each stage end's own
   temperature-1 rollouts, scored by the checkpoint before RL and by the last RL release, paired
   over rollouts) the RL release is higher for 32B on every text (ratios 1.05 to 1.12 on
   post-trained text, 1.91 [1.41, 2.35] on the base model's text) and for 7B Instruct (1.02 to
   1.09, three of five intervals above 1), about equal for 13B (0.94 to 1.05), and LOWER for 7B
   Think (0.99 [0.94, 1.04] on the DPO model's text, 0.95 [0.90, 1.00] on its own, 0.78 to 0.83
   on the base checkpoints' text), where DPO had raised it on chat text and RL took that back.
   So "RL makes the segmentation preference less canonical" is established for held-out raw
   documents in all runs, and for chat text in two chains out of four.
4. **RL is not the stage that moves it most.** Scored on fixed text (494 documents, paired
   changes per 1,000 tokens): in Olmo 3, SFT is the step: base -> SFT 2.19 -> 4.38 at 7B
   (+2.19 [+1.90, +2.50]) and 1.35 -> 2.08 at 32B (+0.73 [+0.59, +0.87]); inside the 7B SFT run
   `h` climbs over the first 12,000 steps and then stays (247 documents: base 1.86, step 1,000
   2.06, step 4,000 2.85, step 12,000 3.90, step 30,000 4.13, release 3.96). The raw-text
   hazard rises with it (+0.75 [+0.41, +1.10] and +0.22 [+0.03, +0.43]). In OLMo 2 13B SFT does
   nothing (-0.06 [-0.13, +0.01]) and DPO is the step (+0.29 [+0.21, +0.37]). DPO in Olmo 3:
   -0.20 [-0.24, -0.16] (7B Think), +0.16 [+0.07, +0.25] (7B Instruct), +0.03 [+0.01, +0.05]
   (32B). Pretraining stages move it too: mid-training lowers it (7B -0.28 [-0.42, -0.13], 13B
   -0.48 [-0.62, -0.34]), the long-context stage raises it (+0.20 [+0.09, +0.30]). The SFT jump
   is itself specific to text outside the SFT distribution: on the SFT model's own chat rollouts
   the base model and the SFT model score alike (7B: 0.96 and 0.85), while on the base model's
   rollouts the SFT model is at twice the base model (4.04 against 2.17). Against that yardstick
   all of RL (+0.31, +0.59, +0.26, +0.05, +0.04 per 1,000 on the 494 documents) is the size of a
   DPO step and 3 to 7 times smaller than the largest step of its chain. What sets it apart is
   the constant sign on raw documents and the growth with steps.
5. **Why emission does not follow: the text changes more than the model.** Entropy of the
   model's own text falls through RL in every chain (raw continuation, nats: 7B Think
   2.73 -> 1.96, 7B Instruct 2.58 -> 1.98, 32B 1.44 -> 0.95; chat E0 0.58 -> 0.55, 1.04 -> 0.85,
   0.47 -> 0.38), and in the cross matrices the row (whose text) matters far more than the
   column (which checkpoint scores it): for 32B, `h` is 0.38 to 0.43 on the DPO model's chat
   rollouts and 0.18 to 0.21 on the final RL model's, whichever checkpoint scores them.
6. **The owner's two worries.** (i) "Next-token filling on fixed text under-reports what the
   model does on its own distribution": every checkpoint was measured on its own rollouts in its
   own format as well, and for RL the two views differ in sign, so both are needed. (ii) "Lower
   entropy after RL lowers accidental non-canonical tokens": yes, and it dominates emission.
   Controls: greedy decoding (no increase in any chain); `h` (does not depend on what the model
   prefers to write; small increase on raw documents); entropy-matched sampling, each checkpoint
   at the temperature that gives it the lowest stage-end entropy of its chain on the fixed text
   (hazard, raw continuation / chat E0: 7B Think DPO 1.94 / 0.83 -> RL 1.57 / 0.51; 7B Instruct
   2.18 / 2.05 -> 2.23 / 2.56; 32B 0.80 / 0.20 -> 0.86 / 0.17; 13B 0.48 / 0.59 -> 0.53 / 0.28;
   all intervals overlap except 7B Think chat, which falls). That last control is weak and is
   reported as such: the DPO and RL checkpoints of a chain already have nearly the same entropy
   on fixed text (matched temperatures 0.96 to 1.01), so matching barely moves them; the entropy
   gap is in the text each model chooses to write, which a temperature on fixed text cannot
   equalise.
7. **Size and content.** The 32B model is at about half the 7B model on every measure (`h` on
   494 documents 2.37 against 4.49 after RL; chat E0 hazard 0.18 against 0.54; raw hazard 0.90
   against 1.95). Spans are letter strings cut at other places than the tokenizer cuts them
   (57% Latin letters only, 23% letters with punctuation, 15% punctuation; 43% are splits into
   more tokens, 41% the same number of tokens cut elsewhere, 16% merges into fewer). On chat
   prompts they concentrate in letter games (2.4 to 31 per 1,000 against 0.1 to 3.2 on ordinary
   questions); scored on fixed text, German / Spanish is highest (12 to 15 per 1,000 at 7B
   against 3 for English, 2 to 3 for Chinese / Japanese / Korean and Russian / Arabic / Hindi, 7
   for code). Reasoning and answer of the Think models are alike (7B release 2.35 [2.04, 2.67]
   and 2.77 [0.51, 5.29] per 1,000). No post-trained checkpoint wrote the `</think>` delimiter
   non-canonically (0 spans; the base checkpoints, for which that format is not native, did
   1,420 times). 111 spans touched the prompt boundary and are not counted; 2,348 rollouts
   contain invalid UTF-8 (mostly non-Latin raw continuation at temperature 1) and are analysed
   up to the first invalid byte.
8. **Feedback and length.** After the first non-canonical span further spans come at 2 to 10
   times the hazard of the first (7B Think release, chat E0: 0.54 first, 2.98 after; raw: 1.95
   and 3.30), in line with the LessWrong post; part is the same string recurring and part is
   selection of prompts, which this design does not separate. Long generations at temperature 1
   are rarely clean at 7B (share still canonical after 2,048 tokens: 0.45 for 7B Think, 0.44 for
   7B Instruct, 0.82 for 32B, 0.93 for 13B); at temperature 0.7 it is 0.86, 0.77 and 0.90 for
   the first three.
9. **The measure itself.** Summed over the positions at risk, `h` predicts the number of first
   deviations in each checkpoint's own temperature-1 rollouts: 3,417 observed against 3,519
   predicted over 230 checkpoint-by-set cells (17,269 rollouts, 4.0 million positions; ratio
   0.97; cells with more than 5 expected range from 0.33 to 1.57, the extremes on 6 to 9 expected
   events). The brief's one-step ratio predicts 260,515, 76 times too many, because a token that
   is a string prefix of the upcoming text is mostly the model about to write different text.
   The single-pass scoring agrees with plain forward passes of the explicit sequences to bf16
   noise on the 54 checkpoints checked (median absolute difference in log-probability at most
   0.013 on canonical tokens and 0.053 on branch tokens, 99th percentile at most 0.18 and 0.34).
   Counting every path that was cut or dropped as if it had re-joined the text raises `h` by at
   most 0.01 per 1,000 on fixed text and 0.04 on own rollouts.

## What this does and does not show

- It shows a small, steady drift of the segmentation preference on held-out raw documents during
  RL, in three sizes, two generations and two RL algorithms, in the direction the mechanism
  predicts (open-instruct computes the RL loss on the sampled ids; nothing ties them to the
  canonical form). It does not show that the drift comes from that mechanism: there is no RL arm
  trained on canonicalised ids, and on chat-format text the drift appears in two chains only.
  SFT, which only ever sees canonical ids, moves `h` on raw documents far more, so training on
  canonical ids is no protection in itself. A reading that fits all of it: fine-tuning on a
  narrower distribution loosens, on text outside that distribution, what pretraining on
  trillions of canonical tokens had fixed, and RL adds a small push of constant sign. Untested.
- "Models trained with RL emit more non-canonical tokens" is not supported for these models.
  Whether the drift would reach emission after much longer RL is open (the 32B curve jumped
  between steps 1,000 and 1,500 of 2,300 and was flat after).
- Footnote 5 of the LessWrong post (RL does not change these phenomena "modulo entropy
  statistics") holds for emission. For the underlying preference it is close but not exact.
- Not done: a non-RL sibling at the same stage does not exist in the releases (comparisons are
  with the parent checkpoint and with the non-RL steps of the chain); the remaining ~110 public
  in-run RL checkpoints; entropy matching on each model's own text; scoring fixed chat-format
  text that no checkpoint wrote.

## What failed or was changed during the run

- The first five 32B jobs died of GPU memory fragmentation and were rerun (KV buffers are now
  allocated before the forward pass). One container whose `import torch` had failed answered 47
  queued jobs with an import error within seconds; they were relaunched and containers are now
  single-use. About 30 minutes lost, no data.
- The first path scorer stalled on a rollout that was a run of one repeated character; it now
  scores at most 3,000 branch tokens per pass and follows the 8 heaviest unresolved paths per
  position (effect on `h`: the upper bound in point 9).
- The Wikipedia Action API allows a generic client 10 requests a minute; the multilingual texts
  were taken from a Hub snapshot instead (cut-off evidence by page id). The first raw set has
  only 6 Chinese texts from the API route; the second has 36 per language.
- transformers' dynamic KV cache made generation 2 to 5 times slower than the forward pass; a
  pre-allocated cache with the same values replaced it.
- Tokens per 1,000 is heavy-tailed (one greedy Japanese continuation of 7B Instruct SFT
  contributes 366 of the 399 non-canonical tokens of its cell); the hazard of the first is the
  measure to read, and both are in every table.
- OLMo-2-1124-13B-SFT ships pickled weights only; they were loaded with `weights_only=True`.
- Compute: 20.9 A100-80GB hours and 7.2 H200 hours of finished jobs, plus about 0.5 for the
  pilot and about 2 lost in failed or cancelled jobs; roughly 90 USD.


# Tables

Rates are non-canonical sampled tokens per 1,000 generated tokens; hazards are first non-canonical tokens per 1,000 generated tokens at risk; both with 95% percentile-bootstrap intervals over prompts (2,000 resamples). "Scored on fixed text" (`h`): every checkpoint scores the same held-out documents, and the number is how often, per 1,000 tokens, it would start the next piece of that exact text with a non-canonical token (teacher forcing, bootstrap over documents). Two document sets appear and are always named: all 494 documents (stage end points only) and the 247 of them (every second one) that every checkpoint, in-run ones included, was scored on; the figure uses the 247 throughout. "Lite subset" likewise means the prompts every checkpoint was run on (every second E0, RL-like and raw prompt, every third long one). Entropy is the mean entropy of the untempered next-token distribution, in nats.


## Headline: every chain at its stage ends


### Olmo 3 7B Think

| measure | pretraining | mid-training | long-context | SFT | DPO | RL step 1400 (release) | change: midtrain (pretraining -> mid-training) | change: longctx (mid-training -> long-context) | change: sft (long-context -> SFT) | change: dpo (SFT -> DPO) | change: rl (DPO -> RL step 1400 (release)) | change: all of RL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scored on fixed text: h per 1,000 (494 documents) | 2.26 [2.03, 2.50] | 1.99 [1.75, 2.23] | 2.19 [1.95, 2.43] | 4.38 [3.93, 4.84] | 4.17 [3.73, 4.61] | 4.49 [4.01, 4.98] | -0.28 [-0.42, -0.13] | +0.20 [+0.09, +0.30] | +2.19 [+1.88, +2.50] | -0.20 [-0.24, -0.16] | +0.31 [+0.26, +0.37] | +0.31 [+0.26, +0.37] |
| raw continuation, temp. 1: hazard of the first | 1.56 [1.34, 1.79] | 1.44 [1.23, 1.68] | 1.44 [1.22, 1.68] | 2.19 [1.90, 2.49] | 2.41 [2.10, 2.78] | 1.95 [1.67, 2.25] | -0.12 [-0.40, +0.19] | -0.00 [-0.29, +0.29] | +0.75 [+0.41, +1.11] | +0.23 [-0.18, +0.64] | -0.46 [-0.85, -0.06] | -0.46 [-0.88, -0.06] |
| chat E0, temp. 1: hazard of the first | 2.29 [2.10, 2.51] | 1.07 [0.96, 1.20] | 1.07 [0.96, 1.20] | 0.57 [0.50, 0.63] | 0.83 [0.75, 0.92] | 0.54 [0.48, 0.60] | -1.23 [-1.47, -1.01] | +0.00 [-0.16, +0.17] | -0.51 [-0.65, -0.37] | +0.27 [+0.17, +0.36] | -0.29 [-0.38, -0.21] | -0.29 [-0.38, -0.21] |
| chat E0, greedy: tokens per 1,000 | 3.88 [0.67, 9.18] | 3.76 [2.13, 5.98] | 1.41 [0.56, 2.57] | 2.32 [1.25, 3.86] | 2.78 [1.89, 3.87] | 1.67 [1.20, 2.21] | -0.11 [-5.51, +3.66] | -2.36 [-4.72, -0.37] | +0.91 [-0.67, +2.57] | +0.46 [-0.90, +1.75] | -1.10 [-1.90, -0.42] | -1.10 [-1.85, -0.43] |
| entropy, raw / chat E0 at temp. 1 (nats) | 2.72 / 3.34 | 2.56 / 2.18 | 2.51 / 2.03 | 2.60 / 0.99 | 2.73 / 0.58 | 1.96 / 0.55 | | | | | | |

### Olmo 3 7B Instruct

| measure | long-context | SFT | SFT | DPO | RL step 450 (release) | change: sft (long-context -> SFT) | change: within sft (SFT -> SFT) | change: dpo (SFT -> DPO) | change: rl (DPO -> RL step 450 (release)) | change: all of RL |
|---|---|---|---|---|---|---|---|---|---|---|
| scored on fixed text: h per 1,000 (494 documents) | 2.19 [1.95, 2.43] | 4.38 [3.93, 4.84] | 4.30 [3.83, 4.78] | 4.46 [3.96, 4.98] | 5.05 [4.47, 5.61] | +2.19 [+1.90, +2.50] | -0.07 [-0.29, +0.15] | +0.16 [+0.07, +0.25] | +0.59 [+0.50, +0.69] | +0.59 [+0.51, +0.68] |
| raw continuation, temp. 1: hazard of the first |  |  | 2.41 [2.08, 2.80] | 3.28 [2.87, 3.73] | 2.36 [2.04, 2.71] |  |  | +0.86 [+0.37, +1.39] | -0.92 [-1.40, -0.42] | -0.92 [-1.43, -0.44] |
| chat E0, temp. 1: hazard of the first | 1.24 [1.05, 1.46] | 0.55 [0.43, 0.67] | 2.39 [1.88, 3.03] | 2.23 [1.77, 2.78] | 2.26 [1.74, 2.87] | -0.70 [-0.93, -0.47] | +2.18 [+1.41, +3.14] | -0.16 [-0.79, +0.49] | +0.03 [-0.55, +0.61] | +0.03 [-0.56, +0.61] |
| chat E0, greedy: tokens per 1,000 |  |  | 2.01 [0.95, 3.46] | 2.49 [1.35, 4.11] | 2.27 [1.18, 3.74] |  |  | +0.48 [-0.59, +1.63] | -0.22 [-1.46, +0.93] | -0.22 [-1.43, +0.92] |
| entropy, raw / chat E0 at temp. 1 (nats) |  / 2.45 |  / 0.70 | 2.58 / 1.21 | 2.58 / 1.04 | 1.98 / 0.85 | | | | | |

### Olmo 3.1 7B RL-Zero (math)

| measure | long-context | RL step 2800 (release) | change: rl (long-context -> RL step 2800 (release)) | change: all of RL |
|---|---|---|---|---|
| scored on fixed text: h per 1,000 (494 documents) | 2.19 [1.95, 2.43] | 2.22 [1.98, 2.47] | +0.04 [+0.02, +0.05] | +0.04 [+0.02, +0.05] |
| raw continuation, temp. 1: hazard of the first |  | 1.38 [1.17, 1.60] |  |  |
| chat E0, temp. 1: hazard of the first | 0.55 [0.39, 0.73] | 0.28 [0.23, 0.33] | -0.29 [-0.46, -0.14] | -0.29 [-0.46, -0.14] |
| chat E0, greedy: tokens per 1,000 |  | 0.31 [0.12, 0.56] |  |  |
| entropy, raw / chat E0 at temp. 1 (nats) |  / 1.60 | 2.52 / 0.77 | | |

### OLMo 2 13B Instruct

| measure | pretraining | mid-training | SFT | DPO | RL round 1 step 480 (release) | RL round 2 step 180 (release) | RL round 3 step 360 (release) | change: midtrain (pretraining -> mid-training) | change: sft (mid-training -> SFT) | change: dpo (SFT -> DPO) | change: rl1 (DPO -> RL round 1 step 480 (release)) | change: rl2 (RL round 1 step 480 (release) -> RL round 2 step 180 (release)) | change: rl3 (RL round 2 step 180 (release) -> RL round 3 step 360 (release)) | change: all of RL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scored on fixed text: h per 1,000 (494 documents) | 2.20 [1.94, 2.46] | 1.72 [1.51, 1.94] | 1.66 [1.46, 1.88] | 1.95 [1.71, 2.22] | 1.98 [1.75, 2.23] | 2.00 [1.74, 2.26] | 2.00 [1.76, 2.26] | -0.48 [-0.62, -0.34] | -0.06 [-0.12, +0.01] | +0.29 [+0.21, +0.37] | +0.03 [+0.02, +0.04] | +0.01 [+0.00, +0.02] | +0.01 [-0.00, +0.01] | +0.05 [+0.03, +0.06] |
| raw continuation, temp. 1: hazard of the first | 1.33 [1.12, 1.54] | 0.85 [0.70, 1.02] | 0.84 [0.69, 1.01] | 0.63 [0.50, 0.77] | 0.63 [0.50, 0.78] | 0.47 [0.36, 0.60] | 0.52 [0.39, 0.66] | -0.47 [-0.72, -0.23] | -0.02 [-0.24, +0.21] | -0.21 [-0.40, -0.01] | +0.00 [-0.18, +0.17] | -0.16 [-0.32, +0.00] | +0.05 [-0.13, +0.23] | -0.11 [-0.29, +0.06] |
| chat E0, temp. 1: hazard of the first | 1.66 [1.50, 1.84] | 0.94 [0.80, 1.10] | 0.71 [0.46, 1.00] | 0.63 [0.42, 0.89] | 0.78 [0.52, 1.08] | 0.65 [0.42, 0.95] | 0.89 [0.59, 1.22] | -0.72 [-0.95, -0.49] | -0.23 [-0.52, +0.11] | -0.08 [-0.42, +0.25] | +0.14 [-0.18, +0.49] | -0.13 [-0.46, +0.19] | +0.23 [-0.11, +0.60] | +0.25 [-0.07, +0.61] |
| chat E0, greedy: tokens per 1,000 | 0.00 [0.00, 0.00] | 0.94 [0.12, 2.18] | 0.15 [0.00, 0.55] | 0.48 [0.00, 1.18] | 0.62 [0.12, 1.36] | 0.48 [0.00, 1.18] | 0.48 [0.00, 1.17] | +0.94 [+0.12, +2.17] | -0.78 [-2.13, +0.17] | +0.32 [-0.27, +1.02] | +0.14 [-0.54, +0.90] | -0.14 [-0.46, +0.00] | -0.00 [-0.40, +0.38] | -0.00 [-0.48, +0.59] |
| entropy, raw / chat E0 at temp. 1 (nats) | 2.67 / 2.72 | 2.20 / 1.98 | 2.24 / 1.20 | 1.19 / 0.77 | 1.16 / 0.74 | 1.15 / 0.74 | 1.13 / 0.71 | | | | | | | |

### Olmo 3 / 3.1 32B Think

| measure | long-context | SFT | DPO | RL step 750 (release) | RL step 2300 (release) | change: sft (long-context -> SFT) | change: dpo (SFT -> DPO) | change: rl (DPO -> RL step 750 (release)) | change: within rl (RL step 750 (release) -> RL step 2300 (release)) | change: all of RL |
|---|---|---|---|---|---|---|---|---|---|---|
| scored on fixed text: h per 1,000 (494 documents) | 1.35 [1.17, 1.55] | 2.08 [1.83, 2.34] | 2.11 [1.85, 2.38] | 2.15 [1.88, 2.40] | 2.37 [2.10, 2.68] | +0.73 [+0.59, +0.87] | +0.03 [+0.01, +0.05] | +0.03 [+0.02, +0.05] | +0.23 [+0.17, +0.28] | +0.26 [+0.20, +0.32] |
| raw continuation, temp. 1: hazard of the first | 0.64 [0.51, 0.76] | 0.86 [0.70, 1.03] | 0.85 [0.68, 1.03] | 0.94 [0.76, 1.13] | 0.90 [0.72, 1.08] | +0.22 [+0.03, +0.43] | -0.01 [-0.21, +0.21] | +0.09 [-0.13, +0.31] | -0.05 [-0.30, +0.21] | +0.04 [-0.20, +0.28] |
| chat E0, temp. 1: hazard of the first | 0.51 [0.43, 0.60] | 0.20 [0.15, 0.25] | 0.22 [0.17, 0.27] | 0.22 [0.17, 0.27] | 0.18 [0.14, 0.22] | -0.31 [-0.40, -0.22] | +0.02 [-0.03, +0.08] | -0.00 [-0.05, +0.05] | -0.04 [-0.08, +0.01] | -0.04 [-0.09, +0.00] |
| chat E0, greedy: tokens per 1,000 | 1.13 [0.42, 2.03] | 1.07 [0.44, 1.85] | 1.35 [0.61, 2.24] | 0.77 [0.28, 1.42] | 1.22 [0.67, 1.85] | -0.06 [-1.09, +0.92] | +0.28 [-0.38, +0.93] | -0.58 [-1.34, +0.02] | +0.44 [-0.19, +1.07] | -0.13 [-0.94, +0.59] |
| entropy, raw / chat E0 at temp. 1 (nats) | 2.02 / 1.47 | 1.63 / 0.50 | 1.44 / 0.47 | 1.34 / 0.43 | 0.95 / 0.38 | | | | | |

## Olmo 3 7B Think


### Every checkpoint, on the prompts all of them were run on (lite subset; fixed text: 247 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | 4.99 [3.87, 6.20] | 8.56 [7.50, 9.59] | 11.49 [8.16, 15.83] | 8.59 [4.66, 13.14] | 1.58 [1.26, 1.94] | 2.25 [1.99, 2.56] | 2.76 / 3.34 | 826 | 1.94 [1.69, 2.22] | 2.08 / 1.86 |
| mid-training | 4.48 [3.38, 5.71] | 7.91 [4.56, 13.92] | 2.52 [1.48, 3.75] | 2.98 [0.76, 5.71] | 1.31 [1.02, 1.64] | 1.02 [0.86, 1.19] | 2.54 / 2.22 | 625 | 1.71 [1.46, 1.98] | 2.05 / 1.79 |
| long-context | 3.54 [2.68, 4.48] | 4.82 [3.95, 5.78] | 3.05 [1.92, 4.38] | 2.81 [0.85, 5.28] | 1.24 [0.97, 1.56] | 1.14 [0.98, 1.32] | 2.50 / 2.08 | 624 | 1.86 [1.60, 2.15] | 2.06 / 1.82 |
| SFT step 1000 | 5.43 [4.25, 6.72] | 1.91 [1.49, 2.39] | 0.47 [0.25, 0.73] | 1.73 [0.66, 3.47] | 1.61 [1.30, 2.00] | 0.40 [0.33, 0.48] | 2.53 / 1.11 | 764 | 2.06 [1.79, 2.36] | 2.07 / 1.83 |
| SFT step 4000 | 4.80 [3.88, 5.78] | 2.00 [1.61, 2.41] | 0.87 [0.45, 1.41] | 2.08 [1.20, 3.10] | 1.79 [1.46, 2.18] | 0.45 [0.37, 0.53] | 2.52 / 1.07 | 783 | 2.85 [2.48, 3.24] | 2.05 / 1.91 |
| SFT step 12000 | 5.67 [4.41, 7.03] | 2.98 [2.33, 3.75] | 1.05 [0.59, 1.59] | 3.75 [2.01, 5.95] | 1.87 [1.53, 2.26] | 0.55 [0.46, 0.65] | 2.81 / 1.10 | 708 | 3.90 [3.40, 4.44] | 2.14 / 2.13 |
| SFT step 30000 | 5.95 [4.89, 7.10] | 2.56 [2.08, 3.06] | 0.72 [0.43, 1.06] | 3.00 [1.98, 4.21] | 2.25 [1.85, 2.72] | 0.58 [0.49, 0.69] | 2.75 / 0.99 | 698 | 4.13 [3.57, 4.69] | 2.13 / 2.06 |
| SFT | 5.44 [4.50, 6.48] | 2.33 [1.89, 2.75] | 1.21 [0.47, 2.41] | 3.08 [1.97, 4.21] | 2.20 [1.83, 2.66] | 0.57 [0.48, 0.67] | 2.65 / 0.98 | 695 | 3.96 [3.43, 4.48] | 2.15 / 2.08 |
| DPO | 6.51 [5.40, 7.63] | 4.16 [3.53, 4.84] | 1.67 [1.15, 2.25] | 3.49 [2.58, 4.68] | 2.35 [1.95, 2.84] | 0.91 [0.79, 1.05] | 2.71 / 0.56 | 732 | 3.73 [3.25, 4.24] | 2.15 / 2.09 |
| RL step 100 | 7.55 [6.41, 8.80] | 3.47 [2.91, 4.07] | 1.02 [0.56, 1.60] | 2.76 [1.52, 4.30] | 2.97 [2.46, 3.55] | 0.80 [0.69, 0.93] | 2.83 / 0.56 | 708 | 3.76 [3.25, 4.29] | 2.13 / 2.08 |
| RL step 200 | 7.77 [6.63, 9.01] | 3.76 [3.04, 4.51] | 0.95 [0.62, 1.34] | 3.54 [2.12, 5.18] | 2.79 [2.31, 3.36] | 0.75 [0.63, 0.87] | 2.74 / 0.53 | 743 | 3.82 [3.30, 4.39] | 2.11 / 2.07 |
| RL step 400 | 7.41 [6.21, 8.67] | 3.52 [2.96, 4.13] | 0.94 [0.56, 1.40] | 3.61 [2.26, 4.92] | 2.77 [2.30, 3.31] | 0.80 [0.68, 0.93] | 2.56 / 0.51 | 774 | 3.86 [3.33, 4.42] | 2.08 / 2.05 |
| RL step 600 | 6.42 [5.28, 7.57] | 3.04 [2.51, 3.60] | 0.95 [0.54, 1.43] | 3.34 [2.42, 4.35] | 2.57 [2.12, 3.08] | 0.67 [0.57, 0.77] | 2.31 / 0.50 | 805 | 3.89 [3.35, 4.45] | 2.06 / 2.03 |
| RL step 800 | 6.99 [5.24, 9.36] | 2.88 [2.30, 3.55] | 0.79 [0.48, 1.15] | 2.61 [1.64, 3.64] | 2.30 [1.91, 2.78] | 0.55 [0.47, 0.64] | 2.27 / 0.60 | 775 | 3.96 [3.44, 4.53] | 2.04 / 2.01 |
| RL step 1000 | 5.31 [4.42, 6.25] | 2.70 [2.22, 3.25] | 0.60 [0.38, 0.86] | 2.55 [1.51, 3.83] | 2.30 [1.90, 2.77] | 0.54 [0.45, 0.64] | 2.21 / 0.64 | 786 | 4.02 [3.46, 4.58] | 2.02 / 2.00 |
| RL step 1200 | 5.56 [4.34, 6.93] | 2.62 [2.14, 3.14] | 0.61 [0.39, 0.84] | 2.86 [2.03, 3.83] | 2.12 [1.70, 2.58] | 0.56 [0.47, 0.64] | 2.11 / 0.65 | 813 | 4.05 [3.51, 4.62] | 2.00 / 1.98 |
| RL step 1375 | 4.79 [3.92, 5.68] | 2.10 [1.71, 2.51] | 0.72 [0.43, 1.09] | 2.10 [1.17, 3.25] | 1.98 [1.62, 2.41] | 0.49 [0.42, 0.57] | 1.98 / 0.56 | 851 | 4.01 [3.46, 4.56] | 1.99 / 1.98 |
| RL step 1400 (release) | 4.63 [3.79, 5.58] | 2.28 [1.86, 2.75] | 0.61 [0.29, 1.00] | 2.18 [1.33, 3.14] | 1.84 [1.48, 2.25] | 0.53 [0.44, 0.61] | 1.95 / 0.55 | 865 | 4.02 [3.46, 4.59] | 2.00 / 1.98 |

### Stage end points, full prompt sets (fixed text: 494 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | chat E0, greedy | chat E0, temp. 0.7 | raw text, greedy | raw text, temp. 0.7 | raw text, greedy: hazard of the first | chat RL-like, greedy | chat long, temp. 0.7 | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | 4.82 [4.05, 5.60] | 8.88 [8.17, 9.61] | 10.29 [8.28, 12.79] | 7.32 [5.62, 9.23] | 1.56 [1.34, 1.79] | 2.29 [2.10, 2.51] | 3.88 [0.67, 9.18] | 5.38 [3.00, 8.34] | 0.70 [0.13, 1.59] | 1.55 [0.60, 2.86] | 0.12 [0.05, 0.23] | 10.37 [4.02, 17.91] | 5.59 [0.88, 10.78] | 2.72 / 3.34 | 820 | 2.26 [2.03, 2.50] | 2.08 / 1.86 |
| mid-training | 4.66 [3.90, 5.49] | 7.33 [5.24, 10.52] | 2.98 [1.99, 4.15] | 3.55 [2.19, 5.07] | 1.44 [1.23, 1.68] | 1.07 [0.96, 1.20] | 3.76 [2.13, 5.98] | 4.43 [0.98, 10.95] | 0.13 [0.00, 0.36] | 0.73 [0.34, 1.23] | 0.04 [0.00, 0.09] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 2.56 / 2.18 | 619 | 1.99 [1.75, 2.23] | 2.05 / 1.79 |
| long-context | 4.19 [3.52, 4.95] | 5.10 [4.23, 6.13] | 3.06 [2.19, 3.98] | 2.43 [1.35, 3.78] | 1.44 [1.22, 1.68] | 1.07 [0.96, 1.20] | 1.41 [0.56, 2.57] | 2.51 [1.48, 3.79] | 0.11 [0.00, 0.28] | 2.27 [0.34, 5.70] | 0.04 [0.00, 0.09] | 0.04 [0.00, 0.11] | 0.00 [0.00, 0.00] | 2.51 / 2.03 | 620 | 2.19 [1.95, 2.43] | 2.06 / 1.82 |
| SFT | 5.57 [4.88, 6.24] | 2.45 [2.10, 2.81] | 1.05 [0.60, 1.72] | 3.25 [2.66, 3.88] | 2.19 [1.90, 2.49] | 0.57 [0.50, 0.63] | 2.32 [1.25, 3.86] | 1.52 [0.97, 2.15] | 1.35 [0.38, 2.61] | 6.03 [0.74, 16.09] | 0.18 [0.09, 0.31] | 0.05 [0.00, 0.12] | 0.29 [0.10, 0.54] | 2.60 / 0.99 | 671 | 4.38 [3.93, 4.84] | 2.15 / 2.08 |
| DPO | 6.59 [5.82, 7.37] | 3.75 [3.31, 4.22] | 1.66 [1.32, 2.07] | 4.42 [3.66, 5.24] | 2.41 [2.10, 2.78] | 0.83 [0.75, 0.92] | 2.78 [1.89, 3.87] | 2.50 [1.86, 3.17] | 0.94 [0.39, 1.61] | 1.41 [0.87, 2.00] | 0.22 [0.11, 0.36] | 0.15 [0.05, 0.28] | 0.63 [0.29, 1.03] | 2.73 / 0.58 | 733 | 4.17 [3.73, 4.61] | 2.15 / 2.09 |
| RL step 1400 (release) | 4.81 [4.20, 5.42] | 2.35 [2.04, 2.69] | 0.57 [0.37, 0.81] | 2.35 [1.76, 3.00] | 1.95 [1.67, 2.25] | 0.54 [0.48, 0.60] | 1.67 [1.20, 2.21] | 1.90 [1.40, 2.42] | 0.68 [0.23, 1.22] | 2.94 [1.43, 5.25] | 0.20 [0.09, 0.34] | 0.05 [0.00, 0.13] | 0.15 [0.00, 0.29] | 1.96 / 0.55 | 862 | 4.49 [4.01, 4.98] | 2.00 / 1.98 |

### Change from one stage end point to the next (later minus earlier, paired over prompts, full sets), and seed to seed

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | mid-training | midtrain | -0.17 [-1.14, +0.89] (n=494) | -1.55 [-3.87, +1.81] (n=936) | -0.12 [-0.40, +0.19] (n=494) | -1.23 [-1.47, -1.01] (n=936) | -0.11 [-5.51, +3.66] (n=312) | -0.57 [-1.41, +0.05] (n=165) | -7.31 [-10.05, -4.81] (n=240) | -0.28 [-0.42, -0.13] (n=494) | -0.04 [-1.45, +1.31] (n=247) | -1.00 [-3.04, +1.66] (n=468) |
| mid-training | long-context | longctx | -0.46 [-1.45, +0.56] (n=494) | -2.23 [-5.62, +0.07] (n=936) | -0.00 [-0.29, +0.29] (n=494) | +0.00 [-0.16, +0.17] (n=936) | -2.36 [-4.72, -0.37] (n=312) | -0.02 [-0.29, +0.21] (n=165) | +0.08 [-1.12, +1.30] (n=240) | +0.20 [+0.09, +0.30] (n=494) | +0.58 [-0.60, +1.78] (n=247) | -0.53 [-3.36, +1.70] (n=468) |
| long-context | SFT | sft | +1.37 [+0.36, +2.35] (n=494) | -2.65 [-3.75, -1.72] (n=936) | +0.75 [+0.41, +1.11] (n=494) | -0.51 [-0.65, -0.37] (n=936) | +0.91 [-0.67, +2.57] (n=312) | +1.24 [+0.26, +2.55] (n=165) | -2.00 [-3.03, -0.96] (n=240) | +2.19 [+1.88, +2.50] (n=494) | +2.05 [-1.23, +6.43] (n=247) | -3.05 [-4.50, -1.80] (n=468) |
| SFT | DPO | dpo | +1.02 [+0.01, +2.01] (n=494) | +1.31 [+0.87, +1.74] (n=936) | +0.23 [-0.18, +0.64] (n=494) | +0.27 [+0.17, +0.36] (n=936) | +0.46 [-0.90, +1.75] (n=312) | -0.41 [-1.69, +0.74] (n=165) | +0.61 [-0.02, +1.13] (n=240) | -0.20 [-0.24, -0.16] (n=494) | -1.03 [-5.66, +2.64] (n=247) | +1.24 [+0.60, +1.89] (n=468) |
| DPO | RL step 1400 (release) | rl | -1.78 [-2.70, -0.83] (n=494) | -1.40 [-1.82, -1.03] (n=936) | -0.46 [-0.85, -0.06] (n=494) | -0.29 [-0.38, -0.21] (n=936) | -1.10 [-1.90, -0.42] (n=312) | -0.26 [-1.03, +0.43] (n=165) | -1.10 [-1.41, -0.79] (n=240) | +0.31 [+0.26, +0.37] (n=494) | -1.37 [-3.27, +0.07] (n=247) | -1.23 [-1.79, -0.69] (n=468) |
| DPO | RL step 1400 (release) | all of RL | -1.78 [-2.71, -0.88] (n=494) | -1.40 [-1.80, -0.99] (n=936) | -0.46 [-0.88, -0.06] (n=494) | -0.29 [-0.38, -0.21] (n=936) | -1.10 [-1.85, -0.43] (n=312) | -0.26 [-1.05, +0.49] (n=165) | -1.10 [-1.45, -0.80] (n=240) | +0.31 [+0.26, +0.37] (n=494) | -1.37 [-3.29, +0.15] (n=247) | -1.23 [-1.76, -0.67] (n=468) |
| pretraining seed 0 | same, seed 1 | seed to seed | | -0.51 [-1.87, +0.85] (n=468) | | | | | | | | |
| mid-training seed 0 | same, seed 1 | seed to seed | | -3.22 [-9.11, +0.29] (n=468) | | | | | | | | |
| long-context seed 0 | same, seed 1 | seed to seed | | +0.15 [-1.30, +1.71] (n=468) | | | | | | | | |
| SFT seed 0 | same, seed 1 | seed to seed | | +0.21 [-0.25, +0.69] (n=468) | | | | | | | | |
| DPO seed 0 | same, seed 1 | seed to seed | | -0.41 [-1.03, +0.25] (n=468) | | | | | | | | |
| RL step 1400 (release) seed 0 | same, seed 1 | seed to seed | | +0.13 [-0.34, +0.62] (n=468) | | | | | | | | |

### Change between consecutive checkpoints, in-run RL steps included (lite subset where one side has only that)

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | mid-training | midtrain | -0.17 [-1.25, +0.86] (n=494) | -1.55 [-3.92, +1.78] (n=936) | -0.12 [-0.42, +0.18] (n=494) | -1.23 [-1.46, -1.01] (n=936) | -0.11 [-5.62, +3.84] (n=312) | -0.57 [-1.43, +0.06] (n=165) | -7.31 [-9.89, -4.98] (n=240) | -0.28 [-0.42, -0.13] (n=494) | -0.04 [-1.50, +1.29] (n=247) | -1.00 [-3.09, +1.58] (n=468) |
| mid-training | long-context | longctx | -0.46 [-1.53, +0.56] (n=494) | -2.23 [-5.58, +0.18] (n=936) | -0.00 [-0.30, +0.29] (n=494) | +0.00 [-0.16, +0.17] (n=936) | -2.36 [-4.54, -0.34] (n=312) | -0.02 [-0.30, +0.21] (n=165) | +0.08 [-1.20, +1.32] (n=240) | +0.20 [+0.09, +0.30] (n=494) | +0.58 [-0.80, +1.71] (n=247) | -0.53 [-2.97, +1.75] (n=468) |
| long-context | SFT step 1000 | sft | +1.89 [+0.55, +3.38] (n=247) | -2.91 [-3.94, -1.90] (n=468) | +0.37 [-0.04, +0.79] (n=247) | -0.74 [-0.93, -0.56] (n=468) |  |  | -2.58 [-3.96, -1.41] (n=120) | +0.19 [+0.11, +0.28] (n=247) |  |  |
| SFT step 1000 | SFT step 4000 | within sft | -0.63 [-2.15, +0.90] (n=247) | +0.09 [-0.38, +0.55] (n=468) | +0.17 [-0.30, +0.65] (n=247) | +0.05 [-0.04, +0.13] (n=468) |  |  | +0.41 [+0.04, +0.81] (n=120) | +0.80 [+0.63, +0.98] (n=247) |  |  |
| SFT step 4000 | SFT step 12000 | within sft | +0.88 [-0.65, +2.42] (n=247) | +0.98 [+0.30, +1.73] (n=468) | +0.09 [-0.41, +0.58] (n=247) | +0.10 [+0.01, +0.21] (n=468) |  |  | +0.18 [-0.24, +0.62] (n=120) | +1.05 [+0.79, +1.33] (n=247) |  |  |
| SFT step 12000 | SFT step 30000 | within sft | +0.27 [-1.38, +1.89] (n=247) | -0.42 [-1.18, +0.26] (n=468) | +0.38 [-0.14, +0.90] (n=247) | +0.03 [-0.07, +0.14] (n=468) |  |  | -0.33 [-0.75, +0.08] (n=120) | +0.22 [+0.02, +0.44] (n=247) |  |  |
| SFT step 30000 | SFT | within sft | -0.51 [-1.95, +0.89] (n=247) | -0.23 [-0.73, +0.24] (n=468) | -0.05 [-0.62, +0.51] (n=247) | -0.01 [-0.11, +0.09] (n=468) |  |  | +0.49 [-0.25, +1.53] (n=120) | -0.17 [-0.30, -0.05] (n=247) |  |  |
| SFT | DPO | dpo | +1.02 [+0.03, +2.04] (n=494) | +1.31 [+0.87, +1.72] (n=936) | +0.23 [-0.19, +0.64] (n=494) | +0.27 [+0.18, +0.36] (n=936) | +0.46 [-0.90, +1.67] (n=312) | -0.41 [-1.74, +0.72] (n=165) | +0.61 [+0.00, +1.13] (n=240) | -0.20 [-0.25, -0.16] (n=494) | -1.03 [-5.79, +2.58] (n=247) | +1.24 [+0.62, +1.86] (n=468) |
| DPO | RL step 100 | rl | +1.04 [-0.36, +2.54] (n=247) | -0.69 [-1.29, -0.10] (n=468) | +0.62 [-0.04, +1.34] (n=247) | -0.11 [-0.26, +0.02] (n=468) |  |  | -0.65 [-1.21, -0.12] (n=120) | +0.03 [+0.02, +0.04] (n=247) |  |  |
| RL step 100 | RL step 200 | within rl | +0.23 [-1.26, +1.70] (n=247) | +0.29 [-0.38, +1.00] (n=468) | -0.18 [-0.80, +0.40] (n=247) | -0.06 [-0.18, +0.07] (n=468) |  |  | -0.07 [-0.57, +0.38] (n=120) | +0.06 [+0.04, +0.08] (n=247) |  |  |
| RL step 200 | RL step 400 | within rl | -0.36 [-1.82, +1.15] (n=247) | -0.24 [-0.96, +0.44] (n=468) | -0.03 [-0.59, +0.53] (n=247) | +0.05 [-0.08, +0.17] (n=468) |  |  | -0.02 [-0.33, +0.33] (n=120) | +0.05 [+0.03, +0.06] (n=247) |  |  |
| RL step 400 | RL step 600 | within rl | -1.00 [-2.30, +0.42] (n=247) | -0.48 [-1.05, +0.07] (n=468) | -0.19 [-0.74, +0.37] (n=247) | -0.13 [-0.25, -0.01] (n=468) |  |  | +0.02 [-0.31, +0.38] (n=120) | +0.03 [+0.02, +0.04] (n=247) |  |  |
| RL step 600 | RL step 800 | within rl | +0.57 [-1.48, +2.97] (n=247) | -0.16 [-0.72, +0.46] (n=468) | -0.27 [-0.76, +0.22] (n=247) | -0.12 [-0.23, -0.01] (n=468) |  |  | -0.16 [-0.55, +0.18] (n=120) | +0.07 [+0.05, +0.09] (n=247) |  |  |
| RL step 800 | RL step 1000 | within rl | -1.68 [-4.06, +0.10] (n=247) | -0.18 [-0.75, +0.37] (n=468) | -0.00 [-0.53, +0.48] (n=247) | -0.01 [-0.10, +0.09] (n=468) |  |  | -0.19 [-0.44, +0.05] (n=120) | +0.06 [+0.04, +0.08] (n=247) |  |  |
| RL step 1000 | RL step 1200 | within rl | +0.25 [-0.99, +1.68] (n=247) | -0.08 [-0.60, +0.37] (n=468) | -0.18 [-0.63, +0.30] (n=247) | +0.01 [-0.08, +0.10] (n=468) |  |  | +0.00 [-0.17, +0.20] (n=120) | +0.03 [+0.02, +0.05] (n=247) |  |  |
| RL step 1200 | RL step 1375 | within rl | -0.77 [-2.28, +0.48] (n=247) | -0.52 [-0.96, -0.08] (n=468) | -0.14 [-0.64, +0.38] (n=247) | -0.07 [-0.15, +0.02] (n=468) |  |  | +0.12 [-0.10, +0.42] (n=120) | -0.04 [-0.06, -0.02] (n=247) |  |  |
| RL step 1375 | RL step 1400 (release) | within rl | -0.16 [-1.31, +1.01] (n=247) | +0.19 [-0.18, +0.61] (n=468) | -0.14 [-0.67, +0.38] (n=247) | +0.04 [-0.05, +0.13] (n=468) |  |  | -0.11 [-0.47, +0.22] (n=120) | +0.01 [-0.00, +0.02] (n=247) |  |  |
| DPO | RL step 1400 (release) | all of RL | -1.78 [-2.71, -0.88] (n=494) | -1.40 [-1.80, -0.99] (n=936) | -0.46 [-0.88, -0.06] (n=494) | -0.29 [-0.38, -0.21] (n=936) | -1.10 [-1.85, -0.43] (n=312) | -0.26 [-1.05, +0.49] (n=165) | -1.10 [-1.45, -0.80] (n=240) | +0.31 [+0.26, +0.37] (n=494) | -1.37 [-3.29, +0.15] (n=247) | -1.23 [-1.76, -0.67] (n=468) |

### Entropy-matched sampling (each checkpoint at the temperature that equalises its entropy on the fixed text)

| checkpoint | temperature | raw text: rate | raw text: hazard of the first | raw text: entropy | chat E0: rate | chat E0: hazard of the first | chat E0: entropy |
|---|---|---|---|---|---|---|---|
| pretraining | 0.99 | 3.67 [2.69, 4.80] | 1.30 [1.02, 1.63] | 2.59 | 6.90 [5.95, 8.03] | 1.82 [1.60, 2.07] | 3.01 |
| mid-training | 1.01 | 3.63 [2.74, 4.72] | 1.21 [0.96, 1.51] | 2.62 | 5.90 [4.27, 8.46] | 1.07 [0.90, 1.24] | 2.43 |
| long-context | 1.00 | 4.21 [3.32, 5.21] | 1.60 [1.29, 1.96] | 2.56 | 5.36 [4.23, 6.76] | 1.20 [1.03, 1.40] | 2.10 |
| SFT | 0.96 | 6.26 [3.19, 10.30] | 1.30 [1.03, 1.62] | 2.21 | 2.31 [1.83, 2.88] | 0.51 [0.42, 0.61] | 0.89 |
| DPO | 0.96 | 5.24 [3.80, 7.37] | 1.94 [1.57, 2.36] | 2.25 | 3.56 [2.97, 4.20] | 0.83 [0.72, 0.96] | 0.54 |
| RL step 1400 (release) | 0.99 | 3.86 [3.17, 4.58] | 1.57 [1.27, 1.92] | 1.97 | 2.33 [1.91, 2.77] | 0.51 [0.43, 0.59] | 0.55 |

### Dose-response inside each RL run: slope of the rate per 1,000 RL steps

| RL run | checkpoints (steps) | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | raw text hazard | chat E0 hazard | scored on fixed text: h (247 documents) |
|---|---|---|---|---|---|---|---|
| RL | 0, 100, 200, 400, 600, 800, 1000, 1200, 1375, 1400 | -1.91 [-2.50, -1.33] | -1.22 [-1.54, -0.95] | -0.49 [-0.68, -0.33] | -0.59 [-0.84, -0.35] | -0.26 [-0.32, -0.20] | +0.21 [+0.17, +0.26] |

### Entropy and length next to the rates; first non-canonical token and what follows (chat E0, temperature 1)

| checkpoint | rollouts | tokens | rollouts with any (%) | hazard of the first, per 1,000 tokens at risk | rate of further spans after the first, per 1,000 | still canonical after 256 / 512 / 1,024 tokens | finished (%) | invalid UTF-8 |
|---|---|---|---|---|---|---|---|---|
| pretraining | 936 | 764059 | 75.6 [73.0, 78.3] | 2.29 [2.10, 2.51] | 5.53 [5.02, 6.06] | 0.60 / 0.50 / 0.42 | 33 | 10 |
| mid-training | 936 | 575083 | 41.2 [37.9, 44.3] | 1.07 [0.96, 1.20] | 5.81 [4.71, 7.14] | 0.73 / 0.64 / 0.55 | 53 | 10 |
| long-context | 936 | 576729 | 42.0 [38.9, 45.2] | 1.07 [0.96, 1.20] | 4.37 [3.64, 5.18] | 0.75 / 0.64 / 0.55 | 57 | 8 |
| SFT | 936 | 608126 | 28.5 [25.6, 31.5] | 0.57 [0.50, 0.63] | 3.28 [2.81, 3.79] | 0.87 / 0.78 / 0.66 | 55 | 40 |
| DPO | 936 | 641621 | 39.4 [36.3, 42.7] | 0.83 [0.75, 0.92] | 3.95 [3.47, 4.46] | 0.81 / 0.70 / 0.60 | 54 | 80 |
| RL step 1400 (release) | 936 | 785414 | 34.6 [31.6, 37.7] | 0.54 [0.48, 0.60] | 2.98 [2.54, 3.45] | 0.86 / 0.78 / 0.67 | 35 | 32 |

### By task family (chat E0, temperature 1)

| checkpoint | letter games | copying | non-Latin script | code | ordinary |
|---|---|---|---|---|---|
| pretraining | 9.06 [7.77, 10.34] | 9.47 [8.24, 10.71] | 8.52 [6.69, 10.57] | 11.14 [6.29, 17.49] | 7.35 [5.96, 9.06] |
| mid-training | 11.80 [5.72, 22.32] | 7.00 [5.25, 8.91] | 5.64 [3.90, 7.68] | 2.84 [0.90, 5.18] | 3.45 [2.38, 4.63] |
| long-context | 6.30 [4.29, 9.06] | 4.99 [3.83, 6.33] | 5.25 [3.20, 7.81] | 4.38 [1.86, 7.60] | 3.61 [2.46, 5.07] |
| SFT | 3.80 [3.17, 4.40] | 1.48 [0.67, 2.61] | 2.26 [1.65, 2.96] | 0.17 [0.00, 0.41] | 1.71 [1.24, 2.21] |
| DPO | 5.97 [5.04, 6.97] | 1.47 [0.95, 2.08] | 3.36 [2.54, 4.33] | 1.29 [0.80, 1.86] | 3.15 [2.49, 3.85] |
| RL step 1400 (release) | 4.40 [3.65, 5.18] | 0.85 [0.57, 1.17] | 1.83 [1.39, 2.31] | 0.44 [0.17, 0.74] | 1.65 [1.19, 2.16] |

### Raw continuation by kind of document (temperature 1)

| checkpoint | English | German / Spanish | Chinese / Japanese / Korean | Russian / Arabic / Hindi | arXiv abstracts | code |
|---|---|---|---|---|---|---|
| pretraining | 2.32 [1.25, 3.64] | 10.76 [8.11, 13.75] | 4.30 [2.84, 6.14] | 4.28 [2.98, 5.67] | 2.40 [0.68, 4.82] | 5.37 [3.38, 7.62] |
| mid-training | 3.31 [1.56, 5.51] | 10.24 [7.88, 13.17] | 4.17 [2.94, 5.45] | 2.24 [1.44, 3.19] | 4.46 [2.02, 7.43] | 5.78 [3.47, 8.14] |
| long-context | 1.59 [0.81, 2.46] | 10.33 [7.44, 13.28] | 5.12 [3.61, 7.10] | 2.97 [2.15, 3.92] | 1.12 [0.47, 1.86] | 3.69 [2.15, 5.29] |
| SFT | 5.64 [4.09, 7.24] | 7.69 [5.49, 10.20] | 5.12 [3.93, 6.37] | 4.89 [3.40, 6.49] | 4.18 [2.78, 5.45] | 6.30 [4.17, 8.66] |
| DPO | 5.00 [3.59, 6.61] | 12.02 [9.46, 14.61] | 8.36 [6.56, 10.42] | 4.50 [3.30, 5.77] | 3.47 [1.85, 5.23] | 7.62 [4.90, 10.85] |
| RL step 1400 (release) | 5.97 [4.36, 7.70] | 7.62 [5.96, 9.21] | 4.46 [2.98, 5.99] | 3.39 [2.41, 4.52] | 2.93 [1.81, 4.15] | 4.59 [2.96, 6.34] |

### Reasoning vs answer (chat E0, temperature 1)

| checkpoint | reasoning | answer | reasoning tokens | answer tokens | reasoning closed (%) |
|---|---|---|---|---|---|
| pretraining | 9.32 [8.16, 10.59] | 8.65 [7.77, 9.58] | 260267 | 503792 | 70 |
| mid-training | 6.61 [4.99, 8.58] | 8.38 [4.45, 15.39] | 341330 | 233753 | 47 |
| long-context | 4.69 [3.92, 5.57] | 5.75 [4.09, 8.15] | 353563 | 223166 | 52 |
| SFT | 2.40 [2.06, 2.77] | 3.62 [2.26, 5.23] | 587980 | 20146 | 58 |
| DPO | 3.73 [3.28, 4.19] | 4.76 [3.18, 6.38] | 626271 | 15350 | 56 |
| RL step 1400 (release) | 2.35 [2.05, 2.66] | 2.77 [0.51, 5.37] | 781081 | 4333 | 36 |

### Scored on fixed text: splits, over-merges, token type (first raw set, 206 documents, for the breakdowns)

| checkpoint | h | splits | over-merges | upper bound on h (cut paths counted in full) | one-step ratio B1 | share of h in top 1% of positions | word with leading space | word piece, no space | digits | punctuation | CJK | other script | mixed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | 2.26 [2.03, 2.50] | 1.75 [1.48, 2.05] | 0.29 [0.21, 0.40] | 2.05 | 139 [133, 146] | 0.92 | 0.74 | 2.15 | 0.24 | 5.10 | 0.40 | 0.67 | 8.96 |
| mid-training | 1.99 [1.75, 2.23] | 1.18 [0.95, 1.42] | 0.29 [0.19, 0.39] | 1.47 | 138 [131, 145] | 0.92 | 0.83 | 2.47 | 0.29 | 1.90 | 1.05 | 0.41 | 7.65 |
| long-context | 2.19 [1.95, 2.43] | 1.38 [1.13, 1.64] | 0.28 [0.18, 0.39] | 1.66 | 141 [134, 148] | 0.91 | 0.91 | 2.68 | 0.41 | 2.54 | 0.78 | 0.70 | 7.48 |
| SFT | 4.38 [3.93, 4.84] | 2.99 [2.49, 3.52] | 0.53 [0.38, 0.71] | 3.53 | 155 [148, 163] | 0.89 | 2.22 | 4.99 | 0.63 | 5.02 | 0.97 | 1.61 | 17.34 |
| DPO | 4.17 [3.73, 4.61] | 2.77 [2.30, 3.30] | 0.60 [0.42, 0.78] | 3.37 | 147 [141, 155] | 0.90 | 2.16 | 4.87 | 0.65 | 4.72 | 1.05 | 1.33 | 15.81 |
| RL step 1400 (release) | 4.49 [4.01, 4.98] | 3.01 [2.52, 3.52] | 0.57 [0.40, 0.75] | 3.58 | 149 [142, 156] | 0.90 | 2.26 | 5.19 | 0.64 | 4.97 | 1.08 | 1.05 | 17.59 |

### Calibration of h on the checkpoint's own temperature-1 rollouts (first 384 tokens)

| checkpoint | set | rollouts | positions at risk | first deviations observed | predicted by h | predicted by B1 | own-text h per 1,000 |
|---|---|---|---|---|---|---|---|
| pretraining | e0 | 233 | 47537 | 135 | 129.2 | 9784 | 3.55 [3.07, 4.08] |
| pretraining | raw | 69 | 15389 | 20 | 20.3 | 2248 | 1.63 [1.15, 2.18] |
| pretraining | rawx | 91 | 21955 | 46 | 50.5 | 4538 | 3.20 [2.41, 4.09] |
| pretraining | rl | 60 | 14006 | 32 | 44.8 | 2501 | 3.81 [2.43, 5.74] |
| mid-training | e0 | 223 | 48137 | 67 | 64.0 | 6450 | 1.79 [1.45, 2.17] |
| mid-training | raw | 69 | 15354 | 17 | 20.7 | 2339 | 1.96 [1.27, 2.66] |
| mid-training | rawx | 91 | 20897 | 37 | 35.1 | 3971 | 2.56 [1.88, 3.40] |
| mid-training | rl | 57 | 18836 | 5 | 5.5 | 1411 | 0.46 [0.19, 0.82] |
| long-context | e0 | 232 | 51559 | 75 | 77.6 | 6342 | 2.17 [1.60, 2.97] |
| long-context | raw | 67 | 16615 | 13 | 18.9 | 2339 | 1.39 [0.87, 1.98] |
| long-context | rawx | 94 | 22407 | 36 | 42.9 | 4217 | 3.04 [2.17, 4.28] |
| long-context | rl | 60 | 18717 | 12 | 9.5 | 1115 | 0.64 [0.30, 1.13] |
| SFT step 1000 | e0 | 116 | 36641 | 20 | 19.1 | 1249 | 0.71 [0.47, 0.98] |
| SFT step 1000 | raw | 35 | 8859 | 11 | 11.0 | 1286 | 1.42 [0.87, 2.06] |
| SFT step 1000 | rawx | 44 | 10649 | 18 | 21.7 | 1900 | 3.60 [1.99, 5.71] |
| SFT step 1000 | rl | 30 | 11317 | 2 | 0.7 | 291 | 0.06 [0.01, 0.14] |
| SFT step 4000 | e0 | 116 | 39642 | 14 | 16.2 | 1494 | 0.51 [0.31, 0.78] |
| SFT step 4000 | raw | 35 | 9672 | 12 | 9.7 | 1270 | 1.54 [0.62, 3.01] |
| SFT step 4000 | rawx | 41 | 9681 | 18 | 15.5 | 1434 | 1.95 [1.21, 2.82] |
| SFT step 4000 | rl | 30 | 11241 | 1 | 1.2 | 253 | 0.11 [0.01, 0.31] |
| SFT step 12000 | e0 | 116 | 36698 | 23 | 18.5 | 1407 | 0.85 [0.50, 1.30] |
| SFT step 12000 | raw | 34 | 8787 | 15 | 14.2 | 1369 | 2.46 [1.49, 3.55] |
| SFT step 12000 | rawx | 37 | 8416 | 23 | 23.7 | 1437 | 4.10 [2.67, 5.83] |
| SFT step 12000 | rl | 30 | 11123 | 2 | 2.3 | 261 | 0.20 [0.01, 0.47] |
| SFT step 30000 | e0 | 114 | 36712 | 23 | 22.1 | 968 | 0.73 [0.48, 1.01] |
| SFT step 30000 | raw | 33 | 7890 | 15 | 15.7 | 1099 | 2.74 [1.71, 3.92] |
| SFT step 30000 | rawx | 39 | 8491 | 20 | 23.3 | 1431 | 3.10 [2.19, 4.04] |
| SFT step 30000 | rl | 30 | 11311 | 2 | 2.1 | 243 | 0.18 [0.01, 0.44] |
| SFT | e0 | 228 | 71248 | 39 | 43.0 | 1995 | 0.85 [0.63, 1.11] |
| SFT | raw | 60 | 13848 | 32 | 30.4 | 1879 | 3.14 [2.13, 4.21] |
| SFT | rawx | 77 | 18008 | 39 | 37.8 | 2712 | 2.89 [2.03, 3.79] |
| SFT | rl | 60 | 22043 | 4 | 3.0 | 478 | 0.14 [0.03, 0.29] |
| DPO | e0 | 222 | 69622 | 62 | 62.5 | 1016 | 1.43 [1.07, 1.83] |
| DPO | raw | 61 | 14913 | 20 | 27.9 | 2165 | 2.79 [1.86, 3.88] |
| DPO | rawx | 72 | 17883 | 37 | 39.2 | 2649 | 3.64 [2.73, 4.64] |
| DPO | rl | 59 | 18739 | 17 | 16.3 | 222 | 1.05 [0.57, 1.60] |
| RL step 100 | e0 | 114 | 37797 | 23 | 23.9 | 422 | 0.91 [0.55, 1.30] |
| RL step 100 | raw | 34 | 7410 | 21 | 17.4 | 934 | 4.52 [2.65, 6.49] |
| RL step 100 | rawx | 37 | 6184 | 26 | 21.5 | 875 | 3.43 [2.37, 4.63] |
| RL step 100 | rl | 30 | 10193 | 6 | 5.9 | 86 | 0.73 [0.18, 1.43] |
| RL step 200 | e0 | 116 | 37910 | 24 | 29.8 | 432 | 1.34 [0.83, 1.92] |
| RL step 200 | raw | 32 | 6665 | 21 | 18.1 | 878 | 3.26 [2.09, 4.49] |
| RL step 200 | rawx | 37 | 7160 | 24 | 20.5 | 1181 | 3.70 [2.48, 5.00] |
| RL step 200 | rl | 30 | 10600 | 4 | 4.3 | 113 | 0.46 [0.11, 0.91] |
| RL step 400 | e0 | 113 | 35924 | 35 | 28.7 | 436 | 1.05 [0.74, 1.39] |
| RL step 400 | raw | 33 | 6393 | 23 | 20.4 | 866 | 3.10 [2.10, 4.23] |
| RL step 400 | rawx | 40 | 8093 | 28 | 28.9 | 1467 | 4.35 [3.08, 5.86] |
| RL step 400 | rl | 30 | 10963 | 2 | 2.1 | 98 | 0.18 [0.01, 0.45] |
| RL step 600 | e0 | 114 | 37616 | 23 | 24.6 | 475 | 0.92 [0.58, 1.31] |
| RL step 600 | raw | 34 | 6881 | 20 | 18.4 | 817 | 3.30 [2.12, 4.61] |
| RL step 600 | rawx | 41 | 8533 | 23 | 23.6 | 1033 | 3.07 [2.12, 4.20] |
| RL step 600 | rl | 30 | 11215 | 1 | 1.1 | 117 | 0.10 [0.00, 0.28] |
| RL step 800 | e0 | 113 | 37944 | 17 | 19.5 | 526 | 0.66 [0.40, 1.00] |
| RL step 800 | raw | 31 | 7121 | 18 | 16.5 | 784 | 2.34 [1.56, 3.19] |
| RL step 800 | rawx | 38 | 8250 | 21 | 16.9 | 851 | 3.61 [2.10, 5.39] |
| RL step 800 | rl | 29 | 11136 | 0 | 0.3 | 128 | 0.03 [0.01, 0.06] |
| RL step 1000 | e0 | 113 | 38299 | 19 | 22.8 | 617 | 0.79 [0.46, 1.16] |
| RL step 1000 | raw | 33 | 7864 | 16 | 15.3 | 904 | 2.15 [1.41, 2.99] |
| RL step 1000 | rawx | 39 | 8903 | 19 | 19.2 | 1082 | 3.27 [2.04, 4.75] |
| RL step 1000 | rl | 30 | 10925 | 3 | 3.4 | 134 | 0.41 [0.06, 0.86] |
| RL step 1200 | e0 | 115 | 39048 | 17 | 17.1 | 602 | 0.61 [0.33, 0.90] |
| RL step 1200 | raw | 33 | 8901 | 15 | 16.0 | 882 | 2.50 [1.21, 4.04] |
| RL step 1200 | rawx | 42 | 8701 | 22 | 23.6 | 969 | 3.10 [2.01, 4.32] |
| RL step 1200 | rl | 30 | 10997 | 2 | 1.4 | 140 | 0.14 [0.02, 0.34] |
| RL step 1375 | e0 | 114 | 37871 | 27 | 25.0 | 491 | 1.15 [0.68, 1.73] |
| RL step 1375 | raw | 32 | 6581 | 16 | 14.9 | 655 | 2.56 [1.45, 3.87] |
| RL step 1375 | rawx | 40 | 8682 | 20 | 21.7 | 883 | 2.50 [1.62, 3.54] |
| RL step 1375 | rl | 30 | 10988 | 3 | 3.1 | 109 | 0.27 [0.01, 0.61] |
| RL step 1400 (release) | e0 | 226 | 76408 | 44 | 47.4 | 1019 | 0.96 [0.67, 1.27] |
| RL step 1400 (release) | raw | 67 | 16149 | 29 | 26.9 | 1525 | 2.29 [1.61, 3.04] |
| RL step 1400 (release) | rawx | 86 | 21093 | 43 | 45.2 | 2260 | 2.50 [1.86, 3.15] |
| RL step 1400 (release) | rl | 60 | 22389 | 3 | 3.5 | 265 | 0.29 [0.02, 0.65] |

## Olmo 3 7B Instruct


### Every checkpoint, on the prompts all of them were run on (lite subset; fixed text: 247 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|
| long-context (shared) |  | 4.20 [3.46, 5.03] | 3.61 [2.25, 5.19] | 3.74 [0.99, 8.13] |  | 1.24 [1.05, 1.46] |  | 363 | 1.86 [1.60, 2.15] | 2.06 / 1.82 |
| SFT (shared) |  | 1.89 [1.47, 2.31] | 0.78 [0.41, 1.21] | 3.02 [1.99, 4.17] |  | 0.55 [0.44, 0.66] |  | 383 | 3.96 [3.43, 4.48] | 2.15 / 2.08 |
| SFT | 7.13 [5.79, 8.60] | 5.39 [3.85, 7.42] | 1.18 [0.26, 2.34] | 2.27 [1.21, 3.58] | 2.63 [2.14, 3.18] | 2.73 [1.94, 3.73] | 2.61 / 1.20 | 46 | 3.86 [3.28, 4.41] | 1.92 / 1.87 |
| DPO | 13.15 [7.31, 23.66] | 5.28 [3.65, 7.11] | 1.04 [0.41, 1.95] | 2.25 [1.60, 2.93] | 3.43 [2.83, 4.10] | 2.28 [1.62, 3.18] | 2.58 / 0.99 | 52 | 3.97 [3.36, 4.57] | 1.86 / 1.89 |
| RL step 100 | 9.07 [7.30, 10.99] | 6.16 [4.37, 8.39] | 0.50 [0.15, 0.93] | 1.72 [1.09, 2.41] | 2.87 [2.38, 3.43] | 2.55 [1.79, 3.56] | 2.61 / 0.97 | 49 | 4.10 [3.53, 4.75] | 1.82 / 1.86 |
| RL step 200 | 6.39 [5.16, 7.68] | 4.27 [2.97, 5.89] | 0.41 [0.18, 0.70] | 1.35 [0.79, 1.98] | 2.46 [2.00, 3.00] | 2.09 [1.43, 2.96] | 2.26 / 0.93 | 48 | 4.28 [3.67, 4.94] | 1.77 / 1.82 |
| RL step 300 | 6.75 [5.11, 8.65] | 4.54 [3.18, 6.13] | 0.78 [0.35, 1.36] | 2.12 [1.29, 3.10] | 2.36 [1.91, 2.90] | 2.21 [1.51, 3.15] | 2.35 / 0.92 | 48 | 4.37 [3.73, 5.01] | 1.76 / 1.80 |
| RL step 400 | 5.99 [4.82, 7.28] | 3.90 [2.69, 5.27] | 0.76 [0.36, 1.29] | 1.74 [1.08, 2.45] | 2.35 [1.89, 2.87] | 2.08 [1.43, 2.96] | 2.14 / 0.85 | 46 | 4.34 [3.71, 4.98] | 1.73 / 1.79 |
| RL step 450 (release) | 5.16 [4.20, 6.21] | 4.66 [3.30, 6.49] | 0.82 [0.41, 1.41] | 1.93 [1.26, 2.63] | 2.36 [1.89, 2.93] | 2.34 [1.59, 3.29] | 1.93 / 0.86 | 46 | 4.51 [3.87, 5.20] | 1.65 / 1.75 |

### Stage end points, full prompt sets (fixed text: 494 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | chat E0, greedy | chat E0, temp. 0.7 | raw text, greedy | raw text, temp. 0.7 | raw text, greedy: hazard of the first | chat RL-like, greedy | chat long, temp. 0.7 | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context (shared) |  | 4.20 [3.49, 4.99] | 3.61 [2.24, 5.22] | 3.74 [0.95, 8.49] |  | 1.24 [1.05, 1.46] |  |  |  |  |  |  |  |  | 363 | 2.19 [1.95, 2.43] | 2.06 / 1.82 |
| SFT (shared) |  | 1.89 [1.46, 2.35] | 0.78 [0.41, 1.20] | 3.02 [1.93, 4.20] |  | 0.55 [0.43, 0.67] |  |  |  |  |  |  |  |  | 383 | 4.38 [3.93, 4.84] | 2.15 / 2.08 |
| SFT | 6.98 [5.91, 8.05] | 5.02 [3.92, 6.28] | 1.18 [0.54, 1.93] | 2.27 [1.70, 2.92] | 2.41 [2.08, 2.80] | 2.39 [1.88, 3.03] | 2.01 [0.95, 3.46] | 2.23 [1.11, 3.78] | 7.89 [0.31, 22.64] | 4.06 [1.34, 8.09] | 0.20 [0.08, 0.34] | 0.00 [0.00, 0.00] | 0.21 [0.05, 0.40] | 2.58 / 1.21 | 49 | 4.30 [3.83, 4.78] | 1.92 / 1.87 |
| DPO | 10.73 [7.54, 16.49] | 5.17 [4.12, 6.43] | 1.22 [0.77, 1.76] | 2.40 [2.00, 2.85] | 3.28 [2.87, 3.73] | 2.23 [1.77, 2.78] | 2.49 [1.35, 4.11] | 2.50 [1.36, 4.16] | 2.85 [1.36, 5.01] | 2.37 [1.54, 3.40] | 0.70 [0.46, 0.96] | 0.09 [0.00, 0.22] | 0.32 [0.10, 0.59] | 2.58 / 1.04 | 57 | 4.46 [3.96, 4.98] | 1.86 / 1.89 |
| RL step 450 (release) | 6.14 [4.91, 7.93] | 4.53 [3.60, 5.60] | 0.71 [0.46, 1.02] | 1.92 [1.56, 2.28] | 2.36 [2.04, 2.71] | 2.26 [1.74, 2.87] | 2.27 [1.18, 3.74] | 2.93 [1.72, 4.78] | 1.81 [1.05, 2.63] | 3.44 [1.96, 5.22] | 0.58 [0.37, 0.84] | 0.05 [0.00, 0.16] | 0.37 [0.10, 0.74] | 1.98 / 0.85 | 48 | 5.05 [4.47, 5.61] | 1.65 / 1.75 |

### Change from one stage end point to the next (later minus earlier, paired over prompts, full sets), and seed to seed

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | SFT | sft |  | -2.31 [-3.15, -1.46] (n=468) |  | -0.70 [-0.93, -0.47] (n=468) |  |  | -2.84 [-4.52, -1.40] (n=120) | +2.19 [+1.90, +2.50] (n=494) |  |  |
| SFT | SFT | within sft |  | +3.50 [+1.94, +5.32] (n=468) |  | +2.18 [+1.41, +3.14] (n=468) |  |  | +0.40 [-0.55, +1.57] (n=120) | -0.07 [-0.29, +0.15] (n=494) |  |  |
| SFT | DPO | dpo | +3.75 [+0.26, +9.80] (n=494) | +0.14 [-1.35, +1.61] (n=936) | +0.86 [+0.37, +1.39] (n=494) | -0.16 [-0.79, +0.49] (n=936) | +0.48 [-0.59, +1.63] (n=312) | -5.04 [-21.01, +3.49] (n=165) | +0.04 [-0.76, +0.72] (n=240) | +0.16 [+0.07, +0.25] (n=494) | +0.57 [-0.94, +2.14] (n=247) | +1.70 [-0.08, +3.59] (n=468) |
| DPO | RL step 450 (release) | rl | -4.58 [-10.62, -0.71] (n=494) | -0.63 [-1.90, +0.58] (n=936) | -0.92 [-1.40, -0.42] (n=494) | +0.03 [-0.55, +0.61] (n=936) | -0.22 [-1.46, +0.93] (n=312) | -1.04 [-3.20, +0.55] (n=165) | -0.50 [-0.96, -0.09] (n=240) | +0.59 [+0.50, +0.69] (n=494) | -0.57 [-1.89, +0.86] (n=247) | +0.44 [-1.35, +2.16] (n=468) |
| DPO | RL step 450 (release) | all of RL | -4.58 [-10.52, -0.63] (n=494) | -0.63 [-1.89, +0.68] (n=936) | -0.92 [-1.43, -0.44] (n=494) | +0.03 [-0.56, +0.61] (n=936) | -0.22 [-1.43, +0.92] (n=312) | -1.04 [-3.07, +0.58] (n=165) | -0.50 [-0.96, -0.10] (n=240) | +0.59 [+0.51, +0.68] (n=494) | -0.57 [-1.89, +0.83] (n=247) | +0.44 [-1.32, +2.24] (n=468) |
| SFT seed 0 | same, seed 1 | seed to seed | | +1.30 [-1.50, +4.25] (n=468) | | | | | | | | |
| DPO seed 0 | same, seed 1 | seed to seed | | +0.13 [-1.86, +2.16] (n=468) | | | | | | | | |
| RL step 450 (release) seed 0 | same, seed 1 | seed to seed | | +1.77 [-0.82, +5.00] (n=468) | | | | | | | | |

### Change between consecutive checkpoints, in-run RL steps included (lite subset where one side has only that)

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | SFT | sft |  | -2.31 [-3.19, -1.51] (n=468) |  | -0.70 [-0.94, -0.47] (n=468) |  |  | -2.84 [-4.50, -1.41] (n=120) | +2.19 [+1.91, +2.49] (n=494) |  |  |
| SFT | SFT | within sft |  | +3.50 [+1.83, +5.45] (n=468) |  | +2.18 [+1.40, +3.17] (n=468) |  |  | +0.40 [-0.46, +1.58] (n=120) | -0.07 [-0.29, +0.15] (n=494) |  |  |
| SFT | DPO | dpo | +3.75 [+0.28, +9.53] (n=494) | +0.14 [-1.33, +1.54] (n=936) | +0.86 [+0.36, +1.39] (n=494) | -0.16 [-0.82, +0.47] (n=936) | +0.48 [-0.64, +1.60] (n=312) | -5.04 [-19.98, +3.35] (n=165) | +0.04 [-0.73, +0.73] (n=240) | +0.16 [+0.07, +0.24] (n=494) | +0.57 [-0.94, +2.09] (n=247) | +1.70 [-0.07, +3.49] (n=468) |
| DPO | RL step 100 | rl | -4.08 [-15.97, +2.26] (n=247) | +0.88 [-1.30, +3.09] (n=468) | -0.55 [-1.33, +0.14] (n=247) | +0.27 [-0.65, +1.17] (n=468) |  |  | -0.55 [-1.25, +0.03] (n=120) | +0.13 [+0.10, +0.17] (n=247) |  |  |
| RL step 100 | RL step 200 | within rl | -2.68 [-4.68, -0.82] (n=247) | -1.90 [-3.72, -0.11] (n=468) | -0.42 [-1.04, +0.19] (n=247) | -0.46 [-1.31, +0.35] (n=468) |  |  | -0.09 [-0.45, +0.23] (n=120) | +0.19 [+0.14, +0.23] (n=247) |  |  |
| RL step 200 | RL step 300 | within rl | +0.36 [-1.53, +2.51] (n=247) | +0.27 [-1.17, +1.51] (n=468) | -0.10 [-0.68, +0.48] (n=247) | +0.12 [-0.67, +0.98] (n=468) |  |  | +0.37 [-0.02, +0.84] (n=120) | +0.08 [+0.06, +0.11] (n=247) |  |  |
| RL step 300 | RL step 400 | within rl | -0.76 [-2.88, +1.12] (n=247) | -0.64 [-2.17, +0.78] (n=468) | -0.02 [-0.57, +0.55] (n=247) | -0.12 [-0.95, +0.72] (n=468) |  |  | -0.03 [-0.61, +0.53] (n=120) | -0.03 [-0.05, -0.01] (n=247) |  |  |
| RL step 400 | RL step 450 (release) | within rl | -0.83 [-2.34, +0.67] (n=247) | +0.76 [-0.84, +2.47] (n=468) | +0.01 [-0.66, +0.73] (n=247) | +0.26 [-0.70, +1.24] (n=468) |  |  | +0.07 [-0.49, +0.59] (n=120) | +0.18 [+0.14, +0.22] (n=247) |  |  |
| DPO | RL step 450 (release) | all of RL | -4.58 [-10.52, -0.63] (n=494) | -0.63 [-1.89, +0.68] (n=936) | -0.92 [-1.43, -0.44] (n=494) | +0.03 [-0.56, +0.61] (n=936) | -0.22 [-1.43, +0.92] (n=312) | -1.04 [-3.07, +0.58] (n=165) | -0.50 [-0.96, -0.10] (n=240) | +0.59 [+0.51, +0.68] (n=494) | -0.57 [-1.89, +0.83] (n=247) | +0.44 [-1.32, +2.24] (n=468) |

### Entropy-matched sampling (each checkpoint at the temperature that equalises its entropy on the fixed text)

| checkpoint | temperature | raw text: rate | raw text: hazard of the first | raw text: entropy | chat E0: rate | chat E0: hazard of the first | chat E0: entropy |
|---|---|---|---|---|---|---|---|
| SFT | 0.96 | 5.06 [4.08, 6.13] | 1.83 [1.46, 2.27] | 2.11 | 2.95 [1.82, 4.37] | 1.33 [0.84, 1.97] | 1.06 |
| DPO | 0.97 | 5.63 [4.47, 6.86] | 2.18 [1.75, 2.65] | 2.16 | 4.66 [3.17, 6.53] | 2.05 [1.40, 2.95] | 0.95 |
| RL step 450 (release) | 1.00 | 5.06 [4.09, 6.16] | 2.23 [1.79, 2.73] | 1.98 | 5.10 [3.62, 6.90] | 2.56 [1.75, 3.63] | 0.81 |

### Dose-response inside each RL run: slope of the rate per 1,000 RL steps

| RL run | checkpoints (steps) | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | raw text hazard | chat E0 hazard | scored on fixed text: h (247 documents) |
|---|---|---|---|---|---|---|---|
| RL | 0, 100, 200, 300, 400, 450 | -15.20 [-32.63, -4.95] | -3.11 [-6.25, -0.42] | -0.02 [-1.23, +1.09] | -2.22 [-3.51, -0.88] | -0.35 [-1.72, +0.97] | +1.08 [+0.85, +1.29] |

### Entropy and length next to the rates; first non-canonical token and what follows (chat E0, temperature 1)

| checkpoint | rollouts | tokens | rollouts with any (%) | hazard of the first, per 1,000 tokens at risk | rate of further spans after the first, per 1,000 | still canonical after 256 / 512 / 1,024 tokens | finished (%) | invalid UTF-8 |
|---|---|---|---|---|---|---|---|---|
| long-context | 468 | 169562 | 33.3 [29.1, 37.6] | 1.24 [1.05, 1.46] | 4.14 [3.06, 5.43] | 0.75 / 0.65 /  | 46 | 1 |
| SFT | 468 | 177424 | 18.4 [15.0, 21.8] | 0.55 [0.43, 0.67] | 3.91 [2.87, 5.05] | 0.89 / 0.78 /  | 50 | 9 |
| SFT | 936 | 44992 | 9.5 [7.8, 11.5] | 2.39 [1.88, 3.03] | 2.86 [1.26, 4.88] | 0.69 / 0.59 /  | 97 | 9 |
| DPO | 936 | 52462 | 10.4 [8.5, 12.3] | 2.23 [1.77, 2.78] | 3.95 [2.32, 6.15] | 0.73 / 0.62 /  | 95 | 14 |
| RL step 450 (release) | 936 | 44799 | 9.3 [7.5, 11.1] | 2.26 [1.74, 2.87] | 1.60 [0.72, 2.74] | 0.75 / 0.61 /  | 96 | 4 |

### By task family (chat E0, temperature 1)

| checkpoint | letter games | copying | non-Latin script | code | ordinary |
|---|---|---|---|---|---|
| long-context | 4.59 [3.47, 5.92] | 4.35 [3.14, 5.60] | 4.89 [2.34, 8.55] | 5.13 [1.85, 9.55] | 2.68 [1.60, 3.89] |
| SFT | 2.76 [1.92, 3.73] | 0.80 [0.35, 1.35] | 1.97 [1.05, 3.06] | 0.38 [0.00, 1.21] | 2.37 [1.25, 3.59] |
| SFT | 22.78 [14.09, 37.65] | 3.98 [1.61, 6.57] | 7.75 [4.20, 11.58] | 0.71 [0.00, 1.71] | 3.07 [1.99, 4.35] |
| DPO | 30.98 [20.91, 44.24] | 3.32 [0.95, 6.55] | 7.43 [3.60, 11.48] | 2.52 [1.05, 4.22] | 2.41 [1.55, 3.41] |
| RL step 450 (release) | 30.68 [19.20, 48.57] | 4.71 [1.50, 8.58] | 7.24 [3.30, 11.56] | 0.00 [0.00, 0.00] | 2.43 [1.64, 3.31] |

### Raw continuation by kind of document (temperature 1)

| checkpoint | English | German / Spanish | Chinese / Japanese / Korean | Russian / Arabic / Hindi | arXiv abstracts | code |
|---|---|---|---|---|---|---|
| SFT | 5.79 [3.59, 8.69] | 11.55 [9.00, 14.37] | 9.17 [6.93, 11.55] | 3.17 [1.89, 4.95] | 3.12 [1.78, 4.57] | 11.71 [7.26, 16.65] |
| DPO | 6.10 [4.42, 8.04] | 17.71 [14.38, 21.15] | 10.22 [8.12, 12.31] | 16.04 [2.97, 41.63] | 4.54 [3.16, 6.03] | 9.55 [7.21, 12.08] |
| RL step 450 (release) | 5.12 [3.63, 6.71] | 9.29 [7.30, 11.57] | 6.58 [4.51, 8.80] | 6.83 [2.76, 13.79] | 2.96 [1.77, 4.24] | 5.89 [3.48, 8.76] |

### Scored on fixed text: splits, over-merges, token type (first raw set, 206 documents, for the breakdowns)

| checkpoint | h | splits | over-merges | upper bound on h (cut paths counted in full) | one-step ratio B1 | share of h in top 1% of positions | word with leading space | word piece, no space | digits | punctuation | CJK | other script | mixed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | 2.19 [1.95, 2.43] | 1.38 [1.13, 1.64] | 0.28 [0.18, 0.39] | 1.66 | 141 [134, 148] | 0.91 | 0.91 | 2.68 | 0.41 | 2.54 | 0.78 | 0.70 | 7.48 |
| SFT | 4.38 [3.93, 4.84] | 2.99 [2.49, 3.52] | 0.53 [0.38, 0.71] | 3.53 | 155 [148, 163] | 0.89 | 2.22 | 4.99 | 0.63 | 5.02 | 0.97 | 1.61 | 17.34 |
| SFT | 4.30 [3.83, 4.78] | 2.68 [2.19, 3.19] | 0.57 [0.41, 0.75] | 3.25 | 158 [150, 165] | 0.91 | 2.14 | 4.58 | 0.45 | 4.15 | 0.55 | 1.17 | 17.46 |
| DPO | 4.46 [3.96, 4.98] | 2.58 [2.13, 3.05] | 0.70 [0.50, 0.91] | 3.28 | 149 [142, 156] | 0.91 | 2.25 | 4.63 | 0.57 | 4.26 | 0.44 | 0.92 | 15.75 |
| RL step 450 (release) | 5.05 [4.47, 5.61] | 3.11 [2.60, 3.73] | 0.64 [0.46, 0.84] | 3.75 | 160 [154, 168] | 0.91 | 2.49 | 5.16 | 0.53 | 4.96 | 0.46 | 0.74 | 19.41 |

### Calibration of h on the checkpoint's own temperature-1 rollouts (first 384 tokens)

| checkpoint | set | rollouts | positions at risk | first deviations observed | predicted by h | predicted by B1 | own-text h per 1,000 |
|---|---|---|---|---|---|---|---|
| long-context | e0 | 116 | 27009 | 44 | 43.3 | 4124 | 2.43 [1.79, 3.15] |
| long-context | rl | 29 | 9217 | 5 | 5.7 | 860 | 1.34 [0.31, 2.87] |
| SFT | e0 | 115 | 33754 | 16 | 17.3 | 696 | 0.74 [0.42, 1.08] |
| SFT | rl | 30 | 10512 | 1 | 1.1 | 189 | 0.20 [0.02, 0.51] |
| SFT | e0 | 234 | 5623 | 20 | 19.8 | 257 | 3.97 [2.43, 5.98] |
| SFT | raw | 68 | 13611 | 32 | 34.9 | 1885 | 3.63 [2.58, 4.85] |
| SFT | rawx | 86 | 15487 | 31 | 41.7 | 2505 | 3.42 [2.42, 4.50] |
| SFT | rl | 60 | 11834 | 3 | 4.6 | 353 | 0.39 [0.13, 0.70] |
| DPO | e0 | 230 | 5897 | 24 | 22.8 | 214 | 4.94 [3.04, 7.26] |
| DPO | raw | 65 | 12786 | 34 | 35.3 | 1420 | 3.84 [2.77, 5.04] |
| DPO | rawx | 78 | 11137 | 39 | 39.4 | 1657 | 6.09 [4.51, 7.80] |
| DPO | rl | 60 | 17011 | 6 | 5.9 | 356 | 0.39 [0.14, 0.73] |
| RL step 100 | e0 | 116 | 2882 | 10 | 9.1 | 110 | 3.72 [1.81, 6.41] |
| RL step 100 | raw | 33 | 6209 | 22 | 24.4 | 796 | 5.14 [3.25, 7.29] |
| RL step 100 | rawx | 41 | 6129 | 19 | 19.4 | 880 | 5.33 [3.34, 7.55] |
| RL step 100 | rl | 30 | 8563 | 2 | 1.0 | 149 | 0.12 [0.03, 0.28] |
| RL step 200 | e0 | 115 | 2442 | 6 | 7.7 | 77 | 2.86 [1.33, 5.02] |
| RL step 200 | raw | 32 | 6839 | 16 | 16.8 | 746 | 3.97 [2.29, 5.91] |
| RL step 200 | rawx | 41 | 7335 | 13 | 17.0 | 950 | 4.16 [2.13, 6.70] |
| RL step 200 | rl | 30 | 8011 | 2 | 2.0 | 140 | 0.24 [0.02, 0.55] |
| RL step 300 | e0 | 116 | 2724 | 8 | 8.9 | 103 | 3.58 [1.69, 6.56] |
| RL step 300 | raw | 35 | 6812 | 17 | 16.0 | 807 | 2.80 [1.66, 4.06] |
| RL step 300 | rawx | 43 | 7083 | 18 | 22.7 | 1021 | 3.61 [2.44, 4.87] |
| RL step 300 | rl | 30 | 8288 | 2 | 2.5 | 147 | 0.49 [0.04, 1.19] |
| RL step 400 | e0 | 116 | 2965 | 10 | 11.6 | 103 | 3.84 [2.17, 6.09] |
| RL step 400 | raw | 34 | 6139 | 15 | 14.8 | 714 | 2.73 [1.63, 3.92] |
| RL step 400 | rawx | 45 | 7215 | 23 | 21.8 | 997 | 3.01 [2.10, 4.04] |
| RL step 400 | rl | 30 | 8073 | 4 | 2.4 | 127 | 0.29 [0.04, 0.66] |
| RL step 450 (release) | e0 | 234 | 5257 | 23 | 24.0 | 213 | 4.53 [2.87, 6.61] |
| RL step 450 (release) | raw | 65 | 12755 | 24 | 21.2 | 1124 | 2.49 [1.63, 3.49] |
| RL step 450 (release) | rawx | 81 | 13354 | 37 | 41.7 | 1892 | 4.02 [2.92, 5.31] |
| RL step 450 (release) | rl | 60 | 15668 | 6 | 4.2 | 287 | 0.40 [0.10, 0.80] |

## Olmo 3.1 7B RL-Zero (math)


### Every checkpoint, on the prompts all of them were run on (lite subset; fixed text: 247 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|
| long-context (shared) |  | 1.94 [1.27, 2.68] | 2.73 [0.76, 5.31] | 1.28 [0.35, 2.52] |  | 0.55 [0.40, 0.72] |  | 213 | 1.86 [1.60, 2.15] | 2.06 / 1.82 |
| RL step 200 | 4.54 [3.58, 5.58] | 1.40 [1.06, 1.77] | 1.11 [0.53, 1.85] | 2.63 [0.73, 5.32] | 1.62 [1.30, 2.00] | 0.40 [0.31, 0.50] | 2.56 / 0.88 | 437 | 1.87 [1.59, 2.14] | 2.05 / 1.81 |
| RL step 400 | 4.00 [3.30, 4.77] | 1.14 [0.85, 1.46] | 0.35 [0.21, 0.54] | 0.76 [0.21, 1.43] | 1.67 [1.32, 2.06] | 0.34 [0.27, 0.43] | 2.51 / 0.86 | 463 | 1.87 [1.61, 2.13] | 2.05 / 1.81 |
| RL step 800 | 4.41 [3.46, 5.40] | 1.56 [1.09, 2.07] | 0.48 [0.19, 0.84] | 1.25 [0.24, 2.74] | 1.56 [1.25, 1.90] | 0.37 [0.29, 0.46] | 2.51 / 0.85 | 463 | 1.86 [1.60, 2.13] | 2.05 / 1.81 |
| RL step 1200 | 4.29 [3.35, 5.29] | 1.15 [0.82, 1.47] | 0.51 [0.23, 0.84] | 1.04 [0.58, 1.54] | 1.54 [1.24, 1.90] | 0.29 [0.22, 0.36] | 2.52 / 0.85 | 464 | 1.88 [1.60, 2.15] | 2.04 / 1.80 |
| RL step 1600 | 4.83 [3.60, 6.13] | 0.90 [0.68, 1.14] | 0.33 [0.17, 0.53] | 0.34 [0.05, 0.79] | 1.46 [1.15, 1.81] | 0.33 [0.26, 0.42] | 2.49 / 0.88 | 483 | 1.88 [1.60, 2.15] | 2.04 / 1.80 |
| RL step 2000 | 4.51 [3.54, 5.57] | 1.02 [0.72, 1.35] | 0.57 [0.22, 1.05] | 0.57 [0.20, 1.01] | 1.53 [1.21, 1.91] | 0.32 [0.24, 0.39] | 2.52 / 0.86 | 497 | 1.89 [1.64, 2.16] | 2.04 / 1.80 |
| RL step 2400 | 4.11 [3.21, 5.10] | 0.76 [0.57, 0.96] | 0.37 [0.16, 0.65] | 0.73 [0.15, 1.71] | 1.37 [1.06, 1.73] | 0.29 [0.22, 0.36] | 2.46 / 0.83 | 496 | 1.90 [1.62, 2.17] | 2.04 / 1.79 |
| RL step 2800 (release) | 4.12 [3.12, 5.15] | 0.76 [0.55, 0.99] | 0.37 [0.07, 0.89] | 0.22 [0.00, 0.46] | 1.22 [0.95, 1.55] | 0.26 [0.20, 0.33] | 2.55 / 0.78 | 500 | 1.90 [1.63, 2.18] | 2.04 / 1.80 |

### Stage end points, full prompt sets (fixed text: 494 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | chat E0, greedy | chat E0, temp. 0.7 | raw text, greedy | raw text, temp. 0.7 | raw text, greedy: hazard of the first | chat RL-like, greedy | chat long, temp. 0.7 | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context (shared) |  | 1.94 [1.26, 2.72] | 2.73 [0.81, 5.25] | 1.28 [0.36, 2.56] |  | 0.55 [0.39, 0.73] |  |  |  |  |  |  |  |  | 213 | 2.19 [1.95, 2.43] | 2.06 / 1.82 |
| RL step 2800 (release) | 4.16 [3.51, 4.89] | 0.85 [0.68, 1.03] | 0.30 [0.12, 0.58] | 0.39 [0.20, 0.60] | 1.38 [1.17, 1.60] | 0.28 [0.23, 0.33] | 0.31 [0.12, 0.56] | 0.73 [0.46, 1.01] | 0.43 [0.00, 1.09] | 0.55 [0.27, 0.87] | 0.05 [0.00, 0.13] | 0.12 [0.00, 0.34] | 0.10 [0.00, 0.30] | 2.52 / 0.77 | 498 | 2.22 [1.98, 2.47] | 2.04 / 1.80 |

### Change from one stage end point to the next (later minus earlier, paired over prompts, full sets), and seed to seed

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | RL step 2800 (release) | rl |  | -1.18 [-1.87, -0.53] (n=468) |  | -0.29 [-0.46, -0.14] (n=468) |  |  | -2.36 [-4.68, -0.60] (n=120) | +0.04 [+0.02, +0.05] (n=494) |  |  |
| long-context | RL step 2800 (release) | all of RL |  | -1.18 [-1.89, -0.53] (n=468) |  | -0.29 [-0.46, -0.14] (n=468) |  |  | -2.36 [-4.71, -0.55] (n=120) | +0.04 [+0.02, +0.05] (n=494) |  |  |
| RL step 2800 (release) seed 0 | same, seed 1 | seed to seed | | -0.09 [-0.33, +0.14] (n=468) | | | | | | | | |

### Change between consecutive checkpoints, in-run RL steps included (lite subset where one side has only that)

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | RL step 200 | rl |  | -0.54 [-1.24, +0.17] (n=468) |  | -0.15 [-0.33, +0.03] (n=468) |  |  | -1.62 [-4.15, +0.57] (n=120) | +0.00 [-0.01, +0.01] (n=247) |  |  |
| RL step 200 | RL step 400 | within rl | -0.54 [-1.65, +0.61] (n=247) | -0.25 [-0.68, +0.18] (n=468) | +0.04 [-0.37, +0.45] (n=247) | -0.06 [-0.16, +0.05] (n=468) |  |  | -0.76 [-1.54, -0.19] (n=120) | +0.00 [-0.01, +0.01] (n=247) |  |  |
| RL step 400 | RL step 800 | within rl | +0.41 [-0.64, +1.46] (n=247) | +0.41 [-0.03, +0.86] (n=468) | -0.11 [-0.54, +0.32] (n=247) | +0.03 [-0.07, +0.13] (n=468) |  |  | +0.13 [-0.16, +0.49] (n=120) | -0.01 [-0.02, +0.00] (n=247) |  |  |
| RL step 800 | RL step 1200 | within rl | -0.12 [-1.38, +1.10] (n=247) | -0.41 [-0.93, +0.06] (n=468) | -0.02 [-0.43, +0.39] (n=247) | -0.09 [-0.17, -0.00] (n=468) |  |  | +0.02 [-0.37, +0.40] (n=120) | +0.03 [+0.02, +0.03] (n=247) |  |  |
| RL step 1200 | RL step 1600 | within rl | +0.55 [-0.77, +1.87] (n=247) | -0.25 [-0.60, +0.10] (n=468) | -0.09 [-0.47, +0.33] (n=247) | +0.05 [-0.04, +0.14] (n=468) |  |  | -0.17 [-0.54, +0.12] (n=120) | -0.00 [-0.01, +0.01] (n=247) |  |  |
| RL step 1600 | RL step 2000 | within rl | -0.33 [-1.84, +1.09] (n=247) | +0.12 [-0.18, +0.49] (n=468) | +0.08 [-0.33, +0.48] (n=247) | -0.02 [-0.11, +0.07] (n=468) |  |  | +0.24 [-0.15, +0.70] (n=120) | +0.01 [-0.00, +0.02] (n=247) |  |  |
| RL step 2000 | RL step 2400 | within rl | -0.40 [-1.50, +0.67] (n=247) | -0.27 [-0.59, +0.04] (n=468) | -0.16 [-0.50, +0.17] (n=247) | -0.03 [-0.11, +0.05] (n=468) |  |  | -0.20 [-0.76, +0.23] (n=120) | +0.01 [+0.00, +0.02] (n=247) |  |  |
| RL step 2400 | RL step 2800 (release) | within rl | +0.01 [-1.26, +1.22] (n=247) | -0.00 [-0.23, +0.23] (n=468) | -0.15 [-0.52, +0.21] (n=247) | -0.03 [-0.11, +0.06] (n=468) |  |  | +0.00 [-0.43, +0.55] (n=120) | -0.00 [-0.01, +0.01] (n=247) |  |  |
| long-context | RL step 2800 (release) | all of RL |  | -1.18 [-1.89, -0.53] (n=468) |  | -0.29 [-0.46, -0.14] (n=468) |  |  | -2.36 [-4.71, -0.55] (n=120) | +0.04 [+0.02, +0.05] (n=494) |  |  |

### Dose-response inside each RL run: slope of the rate per 1,000 RL steps

| RL run | checkpoints (steps) | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | raw text hazard | chat E0 hazard | scored on fixed text: h (247 documents) |
|---|---|---|---|---|---|---|---|
| RL | 0, 200, 400, 800, 1200, 1600, 2000, 2400, 2800 | -0.04 [-0.42, +0.29] | -0.33 [-0.48, -0.21] | -0.46 [-0.80, -0.18] | -0.14 [-0.26, -0.02] | -0.07 [-0.10, -0.03] | +0.01 [+0.01, +0.02] |

### Entropy and length next to the rates; first non-canonical token and what follows (chat E0, temperature 1)

| checkpoint | rollouts | tokens | rollouts with any (%) | hazard of the first, per 1,000 tokens at risk | rate of further spans after the first, per 1,000 | still canonical after 256 / 512 / 1,024 tokens | finished (%) | invalid UTF-8 |
|---|---|---|---|---|---|---|---|---|
| long-context | 468 | 99727 | 10.5 [7.9, 13.2] | 0.55 [0.39, 0.73] | 4.03 [2.11, 6.47] | 0.84 / 0.80 /  | 71 | 1 |
| RL step 2800 (release) | 936 | 465082 | 13.1 [11.1, 15.3] | 0.28 [0.23, 0.33] | 2.15 [1.51, 2.84] | 0.93 / 0.87 /  | 7 | 5 |

### By task family (chat E0, temperature 1)

| checkpoint | letter games | copying | non-Latin script | code | ordinary |
|---|---|---|---|---|---|
| long-context | 3.40 [1.74, 5.36] | 1.75 [0.58, 3.18] | 2.01 [0.64, 3.58] | 0.30 [0.00, 0.98] | 0.61 [0.18, 1.12] |
| RL step 2800 (release) | 1.34 [0.99, 1.74] | 0.79 [0.47, 1.15] | 0.72 [0.37, 1.13] | 0.24 [0.00, 0.57] | 0.39 [0.19, 0.60] |

### Raw continuation by kind of document (temperature 1)

| checkpoint | English | German / Spanish | Chinese / Japanese / Korean | Russian / Arabic / Hindi | arXiv abstracts | code |
|---|---|---|---|---|---|---|
| RL step 2800 (release) | 1.57 [0.79, 2.56] | 10.80 [8.17, 13.51] | 4.77 [3.54, 6.21] | 2.02 [1.21, 2.97] | 1.16 [0.58, 1.82] | 5.85 [3.90, 7.87] |

### Scored on fixed text: splits, over-merges, token type (first raw set, 206 documents, for the breakdowns)

| checkpoint | h | splits | over-merges | upper bound on h (cut paths counted in full) | one-step ratio B1 | share of h in top 1% of positions | word with leading space | word piece, no space | digits | punctuation | CJK | other script | mixed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | 2.19 [1.95, 2.43] | 1.38 [1.13, 1.64] | 0.28 [0.18, 0.39] | 1.66 | 141 [134, 148] | 0.91 | 0.91 | 2.68 | 0.41 | 2.54 | 0.78 | 0.70 | 7.48 |
| RL step 2800 (release) | 2.22 [1.98, 2.47] | 1.39 [1.13, 1.67] | 0.28 [0.18, 0.38] | 1.67 | 141 [134, 149] | 0.91 | 0.93 | 2.71 | 0.43 | 2.58 | 0.79 | 0.62 | 7.29 |

### Calibration of h on the checkpoint's own temperature-1 rollouts (first 384 tokens)

| checkpoint | set | rollouts | positions at risk | first deviations observed | predicted by h | predicted by B1 | own-text h per 1,000 |
|---|---|---|---|---|---|---|---|
| long-context | e0 | 108 | 17671 | 15 | 16.0 | 1575 | 1.18 [0.75, 1.66] |
| long-context | rl | 30 | 7573 | 0 | 1.1 | 498 | 0.15 [0.04, 0.28] |
| RL step 200 | e0 | 116 | 37911 | 18 | 16.0 | 1225 | 0.57 [0.35, 0.82] |
| RL step 200 | raw | 35 | 9117 | 10 | 12.3 | 1440 | 1.24 [0.76, 1.78] |
| RL step 200 | rawx | 48 | 9124 | 19 | 18.5 | 1470 | 2.81 [1.74, 4.11] |
| RL step 200 | rl | 30 | 10854 | 2 | 1.4 | 273 | 0.12 [0.01, 0.32] |
| RL step 400 | e0 | 117 | 41451 | 12 | 14.9 | 1304 | 0.54 [0.28, 0.88] |
| RL step 400 | raw | 35 | 8553 | 12 | 11.6 | 1306 | 1.49 [0.88, 2.18] |
| RL step 400 | rawx | 44 | 7719 | 15 | 15.4 | 1262 | 2.54 [1.68, 3.43] |
| RL step 400 | rl | 30 | 11141 | 1 | 0.3 | 268 | 0.03 [0.01, 0.07] |
| RL step 800 | e0 | 117 | 38468 | 19 | 15.8 | 990 | 0.53 [0.32, 0.79] |
| RL step 800 | raw | 35 | 9373 | 9 | 11.8 | 1507 | 1.47 [0.83, 2.13] |
| RL step 800 | rawx | 47 | 9670 | 18 | 21.7 | 1686 | 2.47 [1.77, 3.30] |
| RL step 800 | rl | 30 | 11426 | 0 | 0.4 | 242 | 0.04 [0.01, 0.07] |
| RL step 1200 | e0 | 117 | 40515 | 11 | 11.7 | 1164 | 0.36 [0.22, 0.51] |
| RL step 1200 | raw | 35 | 9496 | 7 | 12.5 | 1577 | 1.33 [0.76, 1.99] |
| RL step 1200 | rawx | 47 | 8778 | 23 | 18.9 | 1526 | 3.23 [2.04, 4.60] |
| RL step 1200 | rl | 30 | 11337 | 1 | 0.4 | 323 | 0.04 [0.01, 0.08] |
| RL step 1600 | e0 | 117 | 41472 | 12 | 13.4 | 1156 | 0.34 [0.21, 0.51] |
| RL step 1600 | raw | 35 | 9727 | 7 | 8.9 | 1570 | 1.42 [0.55, 2.58] |
| RL step 1600 | rawx | 44 | 8841 | 16 | 23.9 | 1527 | 3.28 [2.29, 4.33] |
| RL step 1600 | rl | 30 | 11515 | 0 | 0.3 | 253 | 0.03 [0.01, 0.05] |
| RL step 2000 | e0 | 116 | 42084 | 11 | 10.6 | 1098 | 0.28 [0.17, 0.42] |
| RL step 2000 | raw | 35 | 9035 | 11 | 10.9 | 1478 | 1.30 [0.78, 1.91] |
| RL step 2000 | rawx | 46 | 8786 | 19 | 18.7 | 1587 | 2.97 [2.03, 4.15] |
| RL step 2000 | rl | 30 | 11432 | 2 | 1.0 | 250 | 0.08 [0.01, 0.21] |
| RL step 2400 | e0 | 117 | 41081 | 15 | 12.4 | 1066 | 0.33 [0.21, 0.49] |
| RL step 2400 | raw | 34 | 9844 | 10 | 8.1 | 1501 | 0.85 [0.47, 1.31] |
| RL step 2400 | rawx | 45 | 9604 | 18 | 22.9 | 1795 | 2.88 [1.77, 4.19] |
| RL step 2400 | rl | 30 | 11341 | 1 | 0.7 | 213 | 0.06 [0.02, 0.12] |
| RL step 2800 (release) | e0 | 233 | 85380 | 16 | 22.5 | 1980 | 0.34 [0.23, 0.46] |
| RL step 2800 (release) | raw | 68 | 18141 | 18 | 17.8 | 2829 | 1.13 [0.75, 1.55] |
| RL step 2800 (release) | rawx | 84 | 18602 | 35 | 36.9 | 3239 | 2.80 [2.20, 3.48] |
| RL step 2800 (release) | rl | 60 | 23036 | 0 | 1.2 | 391 | 0.05 [0.01, 0.11] |

## OLMo 2 13B Instruct


### Every checkpoint, on the prompts all of them were run on (lite subset; fixed text: 247 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | 3.72 [2.76, 4.83] | 5.52 [4.59, 6.43] | 4.09 [2.56, 6.01] | 13.95 [2.37, 31.80] | 1.21 [0.95, 1.48] | 1.74 [1.49, 2.02] | 2.66 / 2.71 | 332 | 1.81 [1.53, 2.09] | 2.07 / 1.85 |
| mid-training | 2.29 [1.68, 2.97] | 2.67 [1.88, 3.56] | 1.82 [0.88, 3.01] | 0.54 [0.00, 1.47] | 0.88 [0.66, 1.13] | 0.79 [0.60, 1.00] | 2.23 / 1.91 | 218 | 1.45 [1.22, 1.72] | 1.96 / 1.60 |
| SFT | 2.15 [1.51, 2.88] | 1.78 [0.94, 2.85] | 0.87 [0.32, 1.60] | 0.00 [0.00, 0.00] | 0.79 [0.58, 1.03] | 0.78 [0.42, 1.23] | 2.20 / 1.21 | 44 | 1.43 [1.18, 1.69] | 1.85 / 1.47 |
| DPO | 1.28 [0.90, 1.73] | 1.83 [0.98, 2.83] | 0.25 [0.00, 0.58] | 0.00 [0.00, 0.00] | 0.56 [0.40, 0.76] | 0.75 [0.42, 1.15] | 1.20 / 0.78 | 57 | 1.67 [1.39, 1.98] | 1.54 / 1.09 |
| RL round 1 step 240 | 1.55 [1.04, 2.10] | 1.19 [0.59, 1.98] | 0.37 [0.09, 0.70] | 0.18 [0.00, 0.38] | 0.56 [0.39, 0.75] | 0.59 [0.30, 1.00] | 1.17 / 0.76 | 47 | 1.69 [1.38, 1.99] | 1.51 / 1.07 |
| RL round 1 step 480 (release) | 1.28 [0.87, 1.73] | 1.95 [1.08, 3.20] | 0.27 [0.04, 0.64] | 0.06 [0.00, 0.19] | 0.56 [0.38, 0.74] | 0.85 [0.47, 1.35] | 1.17 / 0.73 | 46 | 1.69 [1.41, 2.01] | 1.52 / 1.07 |
| RL round 1 step 780 | 1.52 [0.88, 2.36] | 1.58 [0.74, 2.64] | 0.26 [0.05, 0.54] | 0.19 [0.00, 0.46] | 0.50 [0.34, 0.69] | 0.63 [0.30, 1.06] | 1.15 / 0.77 | 46 | 1.69 [1.41, 2.02] | 1.51 / 1.06 |
| RL round 2 step 60 | 1.36 [0.83, 1.99] | 1.48 [0.68, 2.56] | 0.68 [0.18, 1.29] | 0.19 [0.00, 0.48] | 0.43 [0.28, 0.60] | 0.62 [0.31, 1.06] | 1.16 / 0.76 | 45 | 1.70 [1.41, 2.02] | 1.50 / 1.06 |
| RL round 2 step 180 (release) | 1.08 [0.71, 1.47] | 1.68 [0.85, 2.69] | 0.44 [0.05, 1.04] | 0.13 [0.00, 0.33] | 0.45 [0.29, 0.63] | 0.72 [0.37, 1.18] | 1.17 / 0.74 | 46 | 1.70 [1.41, 2.03] | 1.50 / 1.06 |
| RL round 2 step 780 | 1.56 [1.04, 2.15] | 1.84 [0.87, 3.10] | 0.13 [0.00, 0.29] | 1.47 [0.00, 4.32] | 0.62 [0.43, 0.82] | 0.72 [0.35, 1.15] | 1.16 / 0.73 | 46 | 1.70 [1.40, 2.00] | 1.50 / 1.05 |
| RL round 3 step 180 | 1.62 [1.09, 2.19] | 1.38 [0.71, 2.21] | 0.58 [0.08, 1.47] | 0.12 [0.00, 0.31] | 0.58 [0.40, 0.78] | 0.68 [0.35, 1.11] | 1.16 / 0.73 | 45 | 1.71 [1.43, 2.05] | 1.49 / 1.04 |
| RL round 3 step 360 (release) | 1.31 [0.83, 1.88] | 1.61 [0.83, 2.61] | 0.26 [0.04, 0.53] | 0.13 [0.00, 0.40] | 0.54 [0.38, 0.73] | 0.78 [0.45, 1.29] | 1.12 / 0.70 | 46 | 1.71 [1.42, 2.04] | 1.49 / 1.05 |
| RL round 3 step 780 | 1.37 [0.98, 1.79] | 1.38 [0.69, 2.22] | 0.29 [0.04, 0.61] | 0.06 [0.00, 0.19] | 0.63 [0.45, 0.83] | 0.66 [0.33, 1.10] | 1.13 / 0.72 | 47 | 1.71 [1.41, 2.04] | 1.49 / 1.05 |

### Stage end points, full prompt sets (fixed text: 494 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | chat E0, greedy | chat E0, temp. 0.7 | raw text, greedy | raw text, temp. 0.7 | raw text, greedy: hazard of the first | chat RL-like, greedy | chat long, temp. 0.7 | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | 3.79 [3.15, 4.49] | 5.96 [5.14, 6.83] | 4.51 [3.31, 5.99] | 9.95 [4.02, 18.58] | 1.33 [1.12, 1.54] | 1.66 [1.50, 1.84] | 0.00 [0.00, 0.00] | 3.73 [1.78, 5.92] | 0.35 [0.10, 0.66] | 0.87 [0.43, 1.39] | 0.13 [0.05, 0.23] | 0.00 [0.00, 0.00] | 1.48 [0.09, 3.69] | 2.67 / 2.72 | 337 | 2.20 [1.94, 2.46] | 2.07 / 1.85 |
| mid-training | 2.30 [1.79, 2.84] | 3.30 [2.61, 4.02] | 1.75 [0.98, 2.62] | 0.48 [0.09, 0.95] | 0.85 [0.70, 1.02] | 0.94 [0.80, 1.10] | 0.94 [0.12, 2.18] | 0.72 [0.31, 1.32] | 0.15 [0.00, 0.37] | 0.41 [0.15, 0.74] | 0.06 [0.00, 0.14] | 0.00 [0.00, 0.00] | 1.31 [0.00, 4.47] | 2.20 / 1.98 | 220 | 1.72 [1.51, 1.94] | 1.96 / 1.60 |
| SFT | 2.65 [2.05, 3.27] | 1.59 [0.99, 2.25] | 0.59 [0.29, 0.96] | 0.03 [0.00, 0.11] | 0.84 [0.69, 1.01] | 0.71 [0.46, 1.00] | 0.15 [0.00, 0.55] | 1.32 [0.52, 2.43] | 0.13 [0.00, 0.36] | 0.57 [0.21, 0.99] | 0.04 [0.00, 0.12] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 2.24 / 1.20 | 44 | 1.66 [1.46, 1.88] | 1.85 / 1.47 |
| DPO | 1.44 [1.14, 1.77] | 1.58 [1.02, 2.26] | 0.33 [0.10, 0.61] | 0.17 [0.04, 0.33] | 0.63 [0.50, 0.77] | 0.63 [0.42, 0.89] | 0.48 [0.00, 1.18] | 1.12 [0.46, 2.04] | 0.65 [0.30, 1.05] | 0.31 [0.04, 0.68] | 0.23 [0.10, 0.39] | 0.06 [0.00, 0.19] | 0.00 [0.00, 0.00] | 1.19 / 0.77 | 56 | 1.95 [1.71, 2.22] | 1.54 / 1.09 |
| RL round 1 step 480 (release) | 1.50 [1.17, 1.85] | 1.70 [1.13, 2.38] | 0.28 [0.12, 0.50] | 0.17 [0.04, 0.33] | 0.63 [0.50, 0.78] | 0.78 [0.52, 1.08] | 0.62 [0.12, 1.36] | 1.60 [0.72, 2.78] | 0.56 [0.25, 0.92] | 0.59 [0.22, 1.17] | 0.23 [0.10, 0.37] | 0.07 [0.00, 0.22] | 0.00 [0.00, 0.00] | 1.16 / 0.74 | 48 | 1.98 [1.75, 2.23] | 1.52 / 1.07 |
| RL round 2 step 180 (release) | 1.14 [0.85, 1.44] | 1.46 [0.92, 2.12] | 0.32 [0.10, 0.67] | 0.17 [0.06, 0.30] | 0.47 [0.36, 0.60] | 0.65 [0.42, 0.95] | 0.48 [0.00, 1.18] | 1.32 [0.47, 2.56] | 0.59 [0.20, 1.09] | 0.66 [0.25, 1.13] | 0.17 [0.06, 0.31] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.15 / 0.74 | 47 | 2.00 [1.74, 2.26] | 1.50 / 1.06 |
| RL round 3 step 360 (release) | 1.39 [1.03, 1.80] | 1.97 [1.34, 2.73] | 0.28 [0.11, 0.46] | 0.12 [0.02, 0.26] | 0.52 [0.39, 0.66] | 0.89 [0.59, 1.22] | 0.48 [0.00, 1.17] | 1.26 [0.48, 2.37] | 0.33 [0.10, 0.61] | 1.07 [0.58, 1.68] | 0.13 [0.04, 0.24] | 0.13 [0.00, 0.41] | 0.06 [0.00, 0.20] | 1.13 / 0.71 | 48 | 2.00 [1.76, 2.26] | 1.49 / 1.05 |

### Change from one stage end point to the next (later minus earlier, paired over prompts, full sets), and seed to seed

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | mid-training | midtrain | -1.50 [-2.32, -0.72] (n=494) | -2.66 [-3.71, -1.56] (n=936) | -0.47 [-0.72, -0.23] (n=494) | -0.72 [-0.95, -0.49] (n=936) | +0.94 [+0.12, +2.17] (n=312) | -0.19 [-0.55, +0.13] (n=165) | -2.76 [-4.46, -1.28] (n=240) | -0.48 [-0.62, -0.34] (n=494) | -0.46 [-1.06, +0.08] (n=247) | -2.05 [-4.44, +0.59] (n=468) |
| mid-training | SFT | sft | +0.35 [-0.38, +1.11] (n=494) | -1.71 [-2.62, -0.75] (n=936) | -0.02 [-0.24, +0.21] (n=494) | -0.23 [-0.52, +0.11] (n=936) | -0.78 [-2.13, +0.17] (n=312) | -0.02 [-0.28, +0.25] (n=165) | -1.15 [-2.07, -0.32] (n=240) | -0.06 [-0.12, +0.01] (n=494) | +0.05 [-0.47, +0.55] (n=247) | -1.11 [-3.25, +0.44] (n=468) |
| SFT | DPO | dpo | -1.21 [-1.92, -0.59] (n=494) | -0.01 [-0.80, +0.81] (n=936) | -0.21 [-0.40, -0.01] (n=494) | -0.08 [-0.42, +0.25] (n=936) | +0.32 [-0.27, +1.02] (n=312) | +0.52 [+0.18, +0.92] (n=165) | -0.26 [-0.67, +0.13] (n=240) | +0.29 [+0.21, +0.37] (n=494) | +0.30 [-0.19, +0.79] (n=247) | -0.01 [-0.89, +0.82] (n=468) |
| DPO | RL round 1 step 480 (release) | rl1 | +0.05 [-0.35, +0.49] (n=494) | +0.12 [-0.64, +0.90] (n=936) | +0.00 [-0.18, +0.17] (n=494) | +0.14 [-0.18, +0.49] (n=936) | +0.14 [-0.54, +0.90] (n=312) | -0.09 [-0.50, +0.28] (n=165) | -0.06 [-0.34, +0.21] (n=240) | +0.03 [+0.02, +0.04] (n=494) | +0.17 [-0.31, +0.70] (n=247) | -0.21 [-0.95, +0.54] (n=468) |
| RL round 1 step 480 (release) | RL round 2 step 180 (release) | rl2 | -0.36 [-0.76, +0.06] (n=494) | -0.24 [-1.00, +0.51] (n=936) | -0.16 [-0.32, +0.00] (n=494) | -0.13 [-0.46, +0.19] (n=936) | -0.14 [-0.46, +0.00] (n=312) | +0.04 [-0.33, +0.50] (n=165) | +0.05 [-0.26, +0.43] (n=240) | +0.01 [+0.00, +0.02] (n=494) | -0.32 [-0.83, +0.21] (n=247) | +0.35 [-0.41, +1.14] (n=468) |
| RL round 2 step 180 (release) | RL round 3 step 360 (release) | rl3 | +0.25 [-0.23, +0.74] (n=494) | +0.51 [-0.29, +1.31] (n=936) | +0.05 [-0.13, +0.23] (n=494) | +0.23 [-0.11, +0.60] (n=936) | -0.00 [-0.40, +0.38] (n=312) | -0.27 [-0.71, +0.12] (n=165) | -0.05 [-0.40, +0.22] (n=240) | +0.01 [-0.00, +0.01] (n=494) | +0.41 [-0.17, +0.99] (n=247) | -0.71 [-1.61, +0.09] (n=468) |
| DPO | RL round 3 step 360 (release) | all of RL | -0.06 [-0.50, +0.40] (n=494) | +0.39 [-0.45, +1.23] (n=936) | -0.11 [-0.29, +0.06] (n=494) | +0.25 [-0.07, +0.61] (n=936) | -0.00 [-0.48, +0.59] (n=312) | -0.32 [-0.73, +0.05] (n=165) | -0.06 [-0.34, +0.20] (n=240) | +0.05 [+0.03, +0.06] (n=494) | +0.27 [-0.31, +0.88] (n=247) | -0.56 [-1.28, +0.19] (n=468) |
| pretraining seed 0 | same, seed 1 | seed to seed | | +0.98 [-0.74, +2.97] (n=468) | | | | | | | | |
| mid-training seed 0 | same, seed 1 | seed to seed | | +0.21 [-1.16, +1.73] (n=468) | | | | | | | | |
| SFT seed 0 | same, seed 1 | seed to seed | | -0.42 [-1.50, +0.61] (n=468) | | | | | | | | |
| DPO seed 0 | same, seed 1 | seed to seed | | -0.21 [-1.31, +0.86] (n=468) | | | | | | | | |
| RL round 1 step 480 (release) seed 0 | same, seed 1 | seed to seed | | +0.44 [-0.96, +1.99] (n=468) | | | | | | | | |
| RL round 2 step 180 (release) seed 0 | same, seed 1 | seed to seed | | +0.40 [-0.81, +1.72] (n=468) | | | | | | | | |
| RL round 3 step 360 (release) seed 0 | same, seed 1 | seed to seed | | +0.34 [-0.63, +1.37] (n=468) | | | | | | | | |

### Change between consecutive checkpoints, in-run RL steps included (lite subset where one side has only that)

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | mid-training | midtrain | -1.50 [-2.36, -0.74] (n=494) | -2.66 [-3.72, -1.68] (n=936) | -0.47 [-0.72, -0.23] (n=494) | -0.72 [-0.94, -0.49] (n=936) | +0.94 [+0.12, +2.23] (n=312) | -0.19 [-0.55, +0.13] (n=165) | -2.76 [-4.50, -1.23] (n=240) | -0.48 [-0.62, -0.34] (n=494) | -0.46 [-1.06, +0.07] (n=247) | -2.05 [-4.42, +0.50] (n=468) |
| mid-training | SFT | sft | +0.35 [-0.35, +1.10] (n=494) | -1.71 [-2.59, -0.75] (n=936) | -0.02 [-0.23, +0.20] (n=494) | -0.23 [-0.52, +0.10] (n=936) | -0.78 [-2.07, +0.13] (n=312) | -0.02 [-0.31, +0.25] (n=165) | -1.15 [-2.05, -0.34] (n=240) | -0.06 [-0.12, +0.01] (n=494) | +0.05 [-0.48, +0.57] (n=247) | -1.11 [-3.06, +0.39] (n=468) |
| SFT | DPO | dpo | -1.21 [-1.87, -0.58] (n=494) | -0.01 [-0.81, +0.86] (n=936) | -0.21 [-0.42, -0.02] (n=494) | -0.08 [-0.41, +0.24] (n=936) | +0.32 [-0.28, +1.07] (n=312) | +0.52 [+0.17, +0.94] (n=165) | -0.26 [-0.69, +0.15] (n=240) | +0.29 [+0.21, +0.37] (n=494) | +0.30 [-0.17, +0.79] (n=247) | -0.01 [-0.86, +0.74] (n=468) |
| DPO | RL round 1 step 240 | rl1 | +0.27 [-0.32, +0.96] (n=247) | -0.64 [-1.73, +0.46] (n=468) | -0.01 [-0.25, +0.24] (n=247) | -0.15 [-0.63, +0.34] (n=468) |  |  | +0.11 [-0.31, +0.52] (n=120) | +0.02 [+0.01, +0.03] (n=247) |  |  |
| RL round 1 step 240 | RL round 1 step 480 (release) | within rl1 | -0.27 [-0.90, +0.31] (n=247) | +0.77 [-0.35, +1.89] (n=468) | +0.00 [-0.22, +0.24] (n=247) | +0.26 [-0.19, +0.78] (n=468) |  |  | -0.09 [-0.46, +0.34] (n=120) | +0.01 [-0.00, +0.02] (n=247) |  |  |
| RL round 1 step 480 (release) | RL round 1 step 780 | within rl1 | +0.24 [-0.45, +1.08] (n=247) | -0.37 [-1.63, +0.82] (n=468) | -0.06 [-0.30, +0.15] (n=247) | -0.23 [-0.77, +0.25] (n=468) |  |  | -0.02 [-0.35, +0.32] (n=120) | -0.00 [-0.01, +0.01] (n=247) |  |  |
| RL round 1 step 480 (release) | RL round 2 step 60 | rl2 | +0.08 [-0.50, +0.74] (n=247) | -0.48 [-1.76, +0.75] (n=468) | -0.13 [-0.35, +0.09] (n=247) | -0.23 [-0.71, +0.22] (n=468) |  |  | +0.40 [-0.06, +0.97] (n=120) | +0.01 [-0.00, +0.01] (n=247) |  |  |
| RL round 2 step 60 | RL round 2 step 180 (release) | within rl2 | -0.28 [-0.94, +0.37] (n=247) | +0.21 [-0.90, +1.35] (n=468) | +0.02 [-0.20, +0.24] (n=247) | +0.10 [-0.34, +0.57] (n=468) |  |  | -0.24 [-1.01, +0.59] (n=120) | +0.00 [-0.00, +0.01] (n=247) |  |  |
| RL round 2 step 180 (release) | RL round 2 step 780 | within rl2 | +0.47 [-0.10, +1.14] (n=247) | +0.16 [-1.10, +1.56] (n=468) | +0.17 [-0.07, +0.41] (n=247) | -0.00 [-0.54, +0.49] (n=468) |  |  | -0.31 [-0.97, +0.10] (n=120) | -0.01 [-0.01, +0.00] (n=247) |  |  |
| RL round 2 step 180 (release) | RL round 3 step 180 | rl3 | +0.53 [-0.12, +1.21] (n=247) | -0.30 [-1.47, +0.76] (n=468) | +0.13 [-0.12, +0.36] (n=247) | -0.04 [-0.55, +0.48] (n=468) |  |  | +0.14 [-0.73, +1.11] (n=120) | +0.01 [-0.00, +0.02] (n=247) |  |  |
| RL round 3 step 180 | RL round 3 step 360 (release) | within rl3 | -0.31 [-1.00, +0.43] (n=247) | +0.22 [-0.69, +1.18] (n=468) | -0.04 [-0.28, +0.20] (n=247) | +0.11 [-0.35, +0.58] (n=468) |  |  | -0.32 [-1.20, +0.26] (n=120) | -0.00 [-0.01, +0.01] (n=247) |  |  |
| RL round 3 step 360 (release) | RL round 3 step 780 | within rl3 | +0.06 [-0.62, +0.69] (n=247) | -0.23 [-1.15, +0.61] (n=468) | +0.10 [-0.14, +0.33] (n=247) | -0.12 [-0.57, +0.28] (n=468) |  |  | +0.03 [-0.21, +0.26] (n=120) | +0.00 [-0.01, +0.01] (n=247) |  |  |
| DPO | RL round 3 step 360 (release) | all of RL | -0.06 [-0.50, +0.40] (n=494) | +0.39 [-0.45, +1.23] (n=936) | -0.11 [-0.29, +0.06] (n=494) | +0.25 [-0.07, +0.61] (n=936) | -0.00 [-0.48, +0.59] (n=312) | -0.32 [-0.73, +0.05] (n=165) | -0.06 [-0.34, +0.20] (n=240) | +0.05 [+0.03, +0.06] (n=494) | +0.27 [-0.31, +0.88] (n=247) | -0.56 [-1.28, +0.19] (n=468) |

### Entropy-matched sampling (each checkpoint at the temperature that equalises its entropy on the fixed text)

| checkpoint | temperature | raw text: rate | raw text: hazard of the first | raw text: entropy | chat E0: rate | chat E0: hazard of the first | chat E0: entropy |
|---|---|---|---|---|---|---|---|
| pretraining | 0.77 | 1.27 [0.82, 1.80] | 0.47 [0.33, 0.63] | 1.83 | 4.33 [2.70, 6.24] | 0.39 [0.29, 0.50] | 0.91 |
| mid-training | 0.82 | 0.81 [0.50, 1.20] | 0.36 [0.23, 0.51] | 1.69 | 2.28 [1.05, 4.25] | 0.44 [0.30, 0.59] | 1.03 |
| SFT | 0.85 | 0.86 [0.53, 1.24] | 0.38 [0.23, 0.54] | 1.56 | 1.17 [0.53, 1.97] | 0.59 [0.27, 1.02] | 0.90 |
| DPO | 0.99 | 1.17 [0.78, 1.60] | 0.48 [0.31, 0.66] | 1.19 | 1.16 [0.61, 1.82] | 0.59 [0.30, 0.93] | 0.77 |
| RL round 1 step 480 (release) | 1.00 | 1.34 [0.86, 1.88] | 0.54 [0.38, 0.71] | 1.16 | 0.95 [0.39, 1.69] | 0.45 [0.20, 0.79] | 0.76 |
| RL round 2 step 180 (release) | 1.00 | 1.02 [0.60, 1.55] | 0.36 [0.23, 0.51] | 1.12 | 1.30 [0.63, 2.20] | 0.61 [0.30, 1.03] | 0.74 |
| RL round 3 step 360 (release) | 1.01 | 1.43 [0.91, 2.12] | 0.53 [0.36, 0.71] | 1.14 | 0.60 [0.17, 1.19] | 0.28 [0.08, 0.54] | 0.73 |

### Dose-response inside each RL run: slope of the rate per 1,000 RL steps

| RL run | checkpoints (steps) | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | raw text hazard | chat E0 hazard | scored on fixed text: h (247 documents) |
|---|---|---|---|---|---|---|---|
| RL round 1 | 0, 240, 480, 780 | +0.17 [-0.63, +1.23] | +0.00 [-1.42, +1.41] | -0.04 [-0.47, +0.37] | -0.08 [-0.34, +0.19] | -0.05 [-0.57, +0.46] | +0.03 [+0.01, +0.05] |
| RL round 2 | 0, 60, 180, 780 | +0.38 [-0.26, +1.04] | +0.15 [-1.13, +1.47] | -0.44 [-0.80, -0.11] | +0.16 [-0.08, +0.43] | -0.04 [-0.65, +0.58] | -0.00 [-0.01, +0.01] |
| RL round 3 | 0, 180, 360, 780 | +0.16 [-0.47, +0.76] | -0.28 [-1.60, +0.94] | -0.29 [-0.95, +0.25] | +0.20 [-0.09, +0.50] | -0.05 [-0.66, +0.54] | +0.01 [-0.00, +0.02] |

### Entropy and length next to the rates; first non-canonical token and what follows (chat E0, temperature 1)

| checkpoint | rollouts | tokens | rollouts with any (%) | hazard of the first, per 1,000 tokens at risk | rate of further spans after the first, per 1,000 | still canonical after 256 / 512 / 1,024 tokens | finished (%) | invalid UTF-8 |
|---|---|---|---|---|---|---|---|---|
| pretraining | 936 | 314435 | 39.1 [36.1, 42.1] | 1.66 [1.50, 1.84] | 5.87 [4.80, 7.08] | 0.70 / 0.58 /  | 52 | 5 |
| mid-training | 936 | 204845 | 17.3 [14.9, 19.8] | 0.94 [0.80, 1.10] | 5.19 [3.73, 6.73] | 0.82 / 0.72 /  | 80 | 4 |
| SFT | 936 | 40962 | 3.1 [2.0, 4.3] | 0.71 [0.46, 1.00] | 5.62 [0.00, 22.56] | 0.94 / 0.94 /  | 98 | 0 |
| DPO | 936 | 51946 | 3.4 [2.2, 4.6] | 0.63 [0.42, 0.89] | 4.92 [0.63, 14.75] | 0.93 / 0.93 /  | 96 | 1 |
| RL round 1 step 480 (release) | 936 | 44657 | 3.6 [2.5, 5.0] | 0.78 [0.52, 1.08] | 2.19 [0.00, 10.90] | 0.93 / 0.93 /  | 97 | 0 |
| RL round 2 step 180 (release) | 936 | 43914 | 3.0 [2.0, 4.1] | 0.65 [0.42, 0.95] | 0.00 [0.00, 0.00] | 0.95 / 0.95 /  | 97 | 1 |
| RL round 3 step 360 (release) | 936 | 44713 | 4.2 [3.0, 5.4] | 0.89 [0.59, 1.22] | 3.11 [0.00, 8.83] | 0.91 / 0.91 /  | 97 | 1 |

### By task family (chat E0, temperature 1)

| checkpoint | letter games | copying | non-Latin script | code | ordinary |
|---|---|---|---|---|---|
| pretraining | 6.00 [4.60, 7.67] | 8.09 [6.28, 10.23] | 4.25 [3.00, 5.73] | 4.52 [2.15, 7.45] | 4.22 [3.04, 5.52] |
| mid-training | 3.26 [1.84, 4.90] | 4.26 [3.10, 5.55] | 3.92 [2.11, 6.23] | 1.97 [0.68, 3.59] | 2.14 [1.16, 3.38] |
| SFT | 15.18 [9.23, 22.19] | 2.28 [0.74, 4.16] | 0.00 [0.00, 0.00] | 0.39 [0.00, 1.29] | 0.09 [0.00, 0.29] |
| DPO | 14.76 [8.70, 23.08] | 0.72 [0.00, 1.86] | 0.93 [0.00, 2.38] | 1.87 [0.23, 4.03] | 0.14 [0.00, 0.36] |
| RL round 1 step 480 (release) | 21.51 [13.10, 31.18] | 2.24 [0.45, 4.52] | 1.64 [0.00, 3.66] | 1.39 [0.00, 3.37] | 0.00 [0.00, 0.00] |
| RL round 2 step 180 (release) | 21.93 [13.19, 30.76] | 0.46 [0.00, 1.45] | 2.48 [0.00, 5.85] | 0.00 [0.00, 0.00] | 0.15 [0.00, 0.39] |
| RL round 3 step 360 (release) | 29.04 [19.68, 39.65] | 0.44 [0.00, 1.38] | 1.74 [0.00, 4.11] | 1.03 [0.00, 2.83] | 0.22 [0.00, 0.52] |

### Raw continuation by kind of document (temperature 1)

| checkpoint | English | German / Spanish | Chinese / Japanese / Korean | Russian / Arabic / Hindi | arXiv abstracts | code |
|---|---|---|---|---|---|---|
| pretraining | 1.59 [0.63, 3.08] | 6.06 [4.41, 7.97] | 3.79 [2.61, 5.13] | 3.01 [2.04, 4.00] | 1.20 [0.51, 2.05] | 8.27 [5.36, 11.72] |
| mid-training | 0.95 [0.44, 1.57] | 4.77 [2.70, 7.37] | 2.01 [1.33, 2.75] | 1.93 [1.19, 2.71] | 1.25 [0.40, 2.23] | 4.24 [2.36, 6.57] |
| SFT | 0.83 [0.25, 1.52] | 6.77 [4.05, 9.72] | 2.61 [1.42, 4.15] | 1.75 [1.03, 2.61] | 0.31 [0.00, 0.79] | 5.59 [3.31, 8.45] |
| DPO | 0.47 [0.13, 0.88] | 4.29 [3.22, 5.49] | 1.39 [0.77, 2.11] | 1.59 [0.82, 2.52] | 0.33 [0.00, 0.75] | 1.01 [0.32, 1.75] |
| RL round 1 step 480 (release) | 0.40 [0.06, 0.94] | 4.28 [2.98, 5.64] | 1.85 [1.07, 2.77] | 1.02 [0.45, 1.67] | 0.42 [0.10, 0.83] | 2.01 [1.01, 3.09] |
| RL round 2 step 180 (release) | 0.32 [0.07, 0.62] | 3.24 [1.98, 4.67] | 1.00 [0.54, 1.57] | 0.71 [0.17, 1.37] | 0.27 [0.00, 0.69] | 2.14 [0.96, 3.52] |
| RL round 3 step 360 (release) | 0.48 [0.14, 0.84] | 3.06 [1.86, 4.40] | 1.45 [0.77, 2.23] | 1.24 [0.50, 2.19] | 0.22 [0.00, 0.55] | 2.56 [0.99, 4.62] |

### Scored on fixed text: splits, over-merges, token type (first raw set, 206 documents, for the breakdowns)

| checkpoint | h | splits | over-merges | upper bound on h (cut paths counted in full) | one-step ratio B1 | share of h in top 1% of positions | word with leading space | word piece, no space | digits | punctuation | CJK | other script | mixed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pretraining | 2.20 [1.94, 2.46] | 1.25 [0.95, 1.58] | 0.30 [0.20, 0.40] | 1.54 | 138 [131, 145] | 0.92 | 0.69 | 2.29 | 0.07 | 2.69 | 0.85 | 0.40 | 8.34 |
| mid-training | 1.72 [1.51, 1.94] | 1.13 [0.84, 1.46] | 0.36 [0.24, 0.50] | 1.49 | 131 [124, 138] | 0.95 | 0.65 | 2.41 | 0.02 | 2.56 | 0.40 | 0.36 | 7.89 |
| SFT | 1.66 [1.46, 1.88] | 1.07 [0.79, 1.39] | 0.36 [0.24, 0.50] | 1.44 | 130 [123, 137] | 0.96 | 0.63 | 2.29 | 0.02 | 2.60 | 0.24 | 0.20 | 7.17 |
| DPO | 1.95 [1.71, 2.22] | 1.13 [0.81, 1.46] | 0.48 [0.33, 0.65] | 1.61 | 122 [116, 128] | 0.98 | 0.75 | 2.92 | 0.02 | 2.52 | 0.16 | 0.03 | 8.01 |
| RL round 1 step 480 (release) | 1.98 [1.75, 2.23] | 1.15 [0.84, 1.52] | 0.48 [0.33, 0.64] | 1.63 | 122 [116, 128] | 0.98 | 0.75 | 2.98 | 0.02 | 2.58 | 0.14 | 0.03 | 8.13 |
| RL round 2 step 180 (release) | 2.00 [1.74, 2.26] | 1.16 [0.85, 1.50] | 0.48 [0.33, 0.64] | 1.64 | 122 [116, 128] | 0.98 | 0.75 | 2.98 | 0.02 | 2.61 | 0.15 | 0.03 | 8.10 |
| RL round 3 step 360 (release) | 2.00 [1.76, 2.26] | 1.16 [0.84, 1.49] | 0.49 [0.34, 0.64] | 1.65 | 122 [116, 128] | 0.98 | 0.75 | 2.97 | 0.02 | 2.64 | 0.14 | 0.03 | 8.14 |

### Calibration of h on the checkpoint's own temperature-1 rollouts (first 384 tokens)

| checkpoint | set | rollouts | positions at risk | first deviations observed | predicted by h | predicted by B1 | own-text h per 1,000 |
|---|---|---|---|---|---|---|---|
| pretraining | e0 | 232 | 45603 | 79 | 87.1 | 8688 | 2.35 [1.95, 2.79] |
| pretraining | raw | 69 | 19030 | 16 | 16.6 | 2766 | 1.20 [0.76, 1.72] |
| pretraining | rawx | 92 | 21858 | 37 | 46.8 | 4554 | 2.62 [2.03, 3.27] |
| pretraining | rl | 60 | 11944 | 9 | 11.4 | 1912 | 1.00 [0.66, 1.41] |
| mid-training | e0 | 233 | 38064 | 30 | 34.4 | 4885 | 1.02 [0.76, 1.31] |
| mid-training | raw | 69 | 20187 | 11 | 13.4 | 2532 | 0.85 [0.52, 1.27] |
| mid-training | rawx | 93 | 23376 | 22 | 23.1 | 3733 | 1.20 [0.80, 1.66] |
| mid-training | rl | 60 | 15843 | 7 | 5.6 | 964 | 0.45 [0.18, 0.77] |
| SFT | e0 | 234 | 6619 | 6 | 5.6 | 369 | 0.87 [0.45, 1.43] |
| SFT | raw | 69 | 19399 | 12 | 12.7 | 2098 | 1.13 [0.46, 1.96] |
| SFT | rawx | 95 | 21326 | 24 | 24.1 | 3485 | 1.46 [1.00, 1.98] |
| SFT | rl | 60 | 13437 | 6 | 3.4 | 387 | 0.26 [0.05, 0.51] |
| DPO | e0 | 234 | 8068 | 10 | 8.8 | 238 | 1.10 [0.57, 1.89] |
| DPO | raw | 68 | 21858 | 7 | 9.3 | 1373 | 0.44 [0.15, 0.78] |
| DPO | rawx | 94 | 21542 | 22 | 20.1 | 1333 | 1.03 [0.69, 1.39] |
| DPO | rl | 60 | 16402 | 2 | 2.5 | 257 | 0.15 [0.03, 0.30] |
| RL round 1 step 240 | e0 | 117 | 2765 | 2 | 2.0 | 84 | 0.76 [0.13, 1.77] |
| RL round 1 step 240 | raw | 34 | 11201 | 3 | 2.8 | 684 | 0.44 [0.12, 0.86] |
| RL round 1 step 240 | rawx | 46 | 10423 | 9 | 5.7 | 640 | 0.68 [0.34, 1.09] |
| RL round 1 step 240 | rl | 30 | 7753 | 0 | 0.4 | 130 | 0.05 [0.01, 0.12] |
| RL round 1 step 480 (release) | e0 | 234 | 6157 | 11 | 10.8 | 175 | 1.77 [0.89, 2.93] |
| RL round 1 step 480 (release) | raw | 69 | 21793 | 6 | 6.2 | 1275 | 0.31 [0.14, 0.55] |
| RL round 1 step 480 (release) | rawx | 91 | 18710 | 23 | 20.2 | 1096 | 1.27 [0.82, 1.80] |
| RL round 1 step 480 (release) | rl | 60 | 16263 | 3 | 2.8 | 262 | 0.21 [0.03, 0.50] |
| RL round 1 step 780 | e0 | 117 | 2972 | 3 | 4.2 | 78 | 1.46 [0.48, 2.91] |
| RL round 1 step 780 | raw | 35 | 10720 | 2 | 2.0 | 621 | 0.19 [0.05, 0.40] |
| RL round 1 step 780 | rawx | 45 | 11445 | 6 | 8.5 | 692 | 0.92 [0.44, 1.52] |
| RL round 1 step 780 | rl | 29 | 8023 | 0 | 0.3 | 104 | 0.03 [0.01, 0.08] |
| RL round 2 step 60 | e0 | 117 | 3091 | 2 | 2.5 | 97 | 0.82 [0.20, 1.82] |
| RL round 2 step 60 | raw | 34 | 11206 | 3 | 2.3 | 628 | 0.41 [0.03, 0.85] |
| RL round 2 step 60 | rawx | 46 | 10470 | 8 | 8.4 | 579 | 0.97 [0.46, 1.65] |
| RL round 2 step 60 | rl | 30 | 7944 | 2 | 0.6 | 119 | 0.09 [0.02, 0.18] |
| RL round 2 step 180 (release) | e0 | 234 | 6053 | 6 | 6.4 | 156 | 1.28 [0.48, 2.53] |
| RL round 2 step 180 (release) | raw | 69 | 21957 | 7 | 7.7 | 1222 | 0.33 [0.18, 0.50] |
| RL round 2 step 180 (release) | rawx | 92 | 18976 | 15 | 16.7 | 1109 | 0.93 [0.57, 1.35] |
| RL round 2 step 180 (release) | rl | 60 | 15795 | 4 | 2.6 | 225 | 0.16 [0.02, 0.34] |
| RL round 2 step 780 | e0 | 117 | 2852 | 5 | 3.6 | 65 | 1.68 [0.43, 3.69] |
| RL round 2 step 780 | raw | 35 | 10709 | 5 | 4.7 | 625 | 0.61 [0.20, 1.14] |
| RL round 2 step 780 | rawx | 47 | 11241 | 9 | 9.0 | 696 | 0.74 [0.38, 1.12] |
| RL round 2 step 780 | rl | 30 | 8206 | 0 | 0.6 | 107 | 0.08 [0.01, 0.17] |
| RL round 3 step 180 | e0 | 117 | 2812 | 4 | 3.0 | 75 | 1.12 [0.37, 2.37] |
| RL round 3 step 180 | raw | 35 | 10912 | 4 | 2.4 | 617 | 0.40 [0.09, 0.82] |
| RL round 3 step 180 | rawx | 46 | 11621 | 6 | 6.1 | 693 | 0.66 [0.31, 1.12] |
| RL round 3 step 180 | rl | 30 | 7895 | 0 | 0.1 | 113 | 0.02 [0.01, 0.03] |
| RL round 3 step 360 (release) | e0 | 234 | 5836 | 8 | 6.9 | 141 | 1.23 [0.52, 2.25] |
| RL round 3 step 360 (release) | raw | 69 | 21273 | 6 | 6.6 | 1239 | 0.38 [0.13, 0.70] |
| RL round 3 step 360 (release) | rawx | 92 | 20976 | 14 | 16.9 | 1280 | 1.04 [0.60, 1.56] |
| RL round 3 step 360 (release) | rl | 60 | 16078 | 3 | 1.9 | 218 | 0.12 [0.03, 0.24] |
| RL round 3 step 780 | e0 | 117 | 2794 | 5 | 4.4 | 73 | 1.75 [0.46, 3.90] |
| RL round 3 step 780 | raw | 35 | 10534 | 6 | 2.5 | 610 | 0.23 [0.08, 0.46] |
| RL round 3 step 780 | rawx | 45 | 10698 | 10 | 8.3 | 574 | 0.83 [0.45, 1.25] |
| RL round 3 step 780 | rl | 30 | 8043 | 0 | 0.5 | 127 | 0.06 [0.00, 0.17] |

## Olmo 3 / 3.1 32B Think


### Every checkpoint, on the prompts all of them were run on (lite subset; fixed text: 247 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|
| long-context | 2.02 [1.44, 2.74] | 3.04 [2.05, 4.35] | 0.84 [0.35, 1.39] | 1.93 [0.00, 4.60] | 0.75 [0.57, 0.95] | 0.51 [0.42, 0.60] | 2.02 / 1.47 | 776 | 1.15 [0.93, 1.39] | 1.88 / 1.48 |
| SFT | 1.99 [1.38, 2.72] | 1.14 [0.79, 1.55] | 0.07 [0.02, 0.14] | 0.20 [0.00, 0.62] | 0.77 [0.56, 1.01] | 0.20 [0.15, 0.26] | 1.64 / 0.50 | 676 | 1.78 [1.46, 2.08] | 1.62 / 1.26 |
| DPO | 2.47 [1.82, 3.21] | 1.05 [0.78, 1.37] | 0.21 [0.08, 0.35] | 0.20 [0.00, 0.59] | 0.90 [0.67, 1.17] | 0.22 [0.18, 0.27] | 1.45 / 0.47 | 825 | 1.80 [1.50, 2.13] | 1.57 / 1.22 |
| RL step 250 | 2.34 [1.72, 3.00] | 1.08 [0.79, 1.44] | 0.14 [0.05, 0.25] | 0.10 [0.00, 0.24] | 0.89 [0.66, 1.16] | 0.22 [0.17, 0.27] | 1.40 / 0.47 | 821 | 1.81 [1.50, 2.14] | 1.54 / 1.22 |
| RL step 500 | 1.94 [1.39, 2.52] | 1.55 [1.11, 2.05] | 0.09 [0.01, 0.22] | 0.15 [0.00, 0.29] | 0.83 [0.59, 1.09] | 0.22 [0.17, 0.28] | 1.36 / 0.46 | 816 | 1.82 [1.51, 2.15] | 1.53 / 1.21 |
| RL step 750 (release) | 2.21 [1.61, 2.87] | 1.22 [0.88, 1.59] | 0.15 [0.07, 0.25] | 0.00 [0.00, 0.00] | 0.86 [0.65, 1.12] | 0.22 [0.17, 0.27] | 1.34 / 0.43 | 848 | 1.84 [1.54, 2.18] | 1.54 / 1.21 |
| RL step 1000 | 2.29 [1.64, 2.98] | 1.07 [0.78, 1.41] | 0.13 [0.03, 0.27] | 0.18 [0.00, 0.41] | 0.91 [0.67, 1.18] | 0.21 [0.16, 0.26] | 1.34 / 0.43 | 878 | 1.84 [1.52, 2.19] | 1.51 / 1.21 |
| RL step 1500 | 1.29 [0.92, 1.68] | 1.11 [0.79, 1.45] | 0.10 [0.05, 0.18] | 0.10 [0.00, 0.24] | 0.67 [0.48, 0.91] | 0.19 [0.15, 0.24] | 0.87 / 0.35 | 911 | 2.03 [1.72, 2.38] | 1.45 / 1.19 |
| RL step 2000 | 1.59 [1.15, 2.08] | 1.03 [0.70, 1.38] | 0.09 [0.02, 0.17] | 0.15 [0.00, 0.29] | 0.74 [0.53, 1.00] | 0.17 [0.13, 0.22] | 0.93 / 0.38 | 921 | 2.03 [1.70, 2.37] | 1.45 / 1.18 |
| RL step 2300 (release) | 2.23 [1.62, 3.00] | 1.15 [0.81, 1.51] | 0.11 [0.04, 0.19] | 0.00 [0.00, 0.00] | 0.99 [0.71, 1.28] | 0.18 [0.14, 0.23] | 0.98 / 0.38 | 934 | 2.03 [1.70, 2.38] | 1.48 / 1.18 |

### Stage end points, full prompt sets (fixed text: 494 documents)

| checkpoint | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | chat long, temp. 1 | raw text, temp. 1: hazard of the first | chat E0, temp. 1: hazard of the first | chat E0, greedy | chat E0, temp. 0.7 | raw text, greedy | raw text, temp. 0.7 | raw text, greedy: hazard of the first | chat RL-like, greedy | chat long, temp. 0.7 | entropy raw / E0 (nats) | mean length E0 | scored on fixed text: h per 1,000 | entropy on the fixed text, raw / multilingual set (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | 1.69 [1.32, 2.11] | 3.04 [2.07, 4.28] | 0.82 [0.47, 1.25] | 2.10 [0.32, 4.65] | 0.64 [0.51, 0.76] | 0.51 [0.43, 0.60] | 1.13 [0.42, 2.03] | 1.34 [0.46, 2.48] | 0.27 [0.00, 0.73] | 0.31 [0.11, 0.56] | 0.05 [0.00, 0.12] | 0.02 [0.00, 0.07] | 0.00 [0.00, 0.00] | 2.02 / 1.47 | 776 | 1.35 [1.17, 1.55] | 1.88 / 1.48 |
| SFT | 2.36 [1.87, 2.89] | 1.14 [0.76, 1.56] | 0.12 [0.06, 0.19] | 0.34 [0.15, 0.59] | 0.86 [0.70, 1.03] | 0.20 [0.15, 0.25] | 1.07 [0.44, 1.85] | 0.99 [0.44, 1.71] | 0.72 [0.08, 1.89] | 0.98 [0.48, 1.63] | 0.12 [0.04, 0.24] | 0.04 [0.00, 0.10] | 0.00 [0.00, 0.00] | 1.63 / 0.50 | 676 | 2.08 [1.83, 2.34] | 1.62 / 1.26 |
| DPO | 2.36 [1.87, 2.90] | 1.05 [0.78, 1.34] | 0.16 [0.09, 0.24] | 0.31 [0.13, 0.55] | 0.85 [0.68, 1.03] | 0.22 [0.17, 0.27] | 1.35 [0.61, 2.24] | 1.05 [0.52, 1.71] | 0.72 [0.26, 1.33] | 0.45 [0.14, 0.85] | 0.21 [0.09, 0.36] | 0.13 [0.02, 0.29] | 0.00 [0.00, 0.00] | 1.44 / 0.47 | 825 | 2.11 [1.85, 2.38] | 1.57 / 1.22 |
| RL step 750 (release) | 2.41 [1.95, 2.89] | 1.22 [0.89, 1.59] | 0.17 [0.09, 0.29] | 0.23 [0.07, 0.42] | 0.94 [0.76, 1.13] | 0.22 [0.17, 0.27] | 0.77 [0.28, 1.42] | 0.94 [0.41, 1.58] | 0.55 [0.12, 1.17] | 1.03 [0.53, 1.60] | 0.13 [0.04, 0.25] | 0.08 [0.00, 0.21] | 0.00 [0.00, 0.00] | 1.34 / 0.43 | 848 | 2.15 [1.88, 2.40] | 1.54 / 1.21 |
| RL step 2300 (release) | 1.91 [1.53, 2.29] | 1.15 [0.83, 1.51] | 0.10 [0.05, 0.16] | 0.20 [0.07, 0.33] | 0.90 [0.72, 1.08] | 0.18 [0.14, 0.22] | 1.22 [0.67, 1.85] | 0.51 [0.24, 0.86] | 0.80 [0.23, 1.70] | 0.59 [0.18, 1.08] | 0.21 [0.09, 0.37] | 0.01 [0.00, 0.05] | 0.10 [0.00, 0.29] | 0.95 / 0.38 | 934 | 2.37 [2.10, 2.68] | 1.48 / 1.18 |

### Change from one stage end point to the next (later minus earlier, paired over prompts, full sets), and seed to seed

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | SFT | sft | +0.66 [+0.10, +1.26] (n=494) | -1.90 [-3.26, -0.90] (n=468) | +0.22 [+0.03, +0.43] (n=494) | -0.31 [-0.40, -0.22] (n=468) | -0.06 [-1.09, +0.92] (n=156) | +0.45 [-0.39, +1.65] (n=165) | -0.70 [-1.11, -0.35] (n=240) | +0.73 [+0.59, +0.87] (n=494) | +1.06 [+0.39, +1.78] (n=247) | -1.18 [-4.13, +0.51] (n=468) |
| SFT | DPO | dpo | +0.00 [-0.65, +0.67] (n=494) | -0.09 [-0.48, +0.25] (n=468) | -0.01 [-0.21, +0.21] (n=494) | +0.02 [-0.03, +0.08] (n=468) | +0.28 [-0.38, +0.93] (n=156) | -0.00 [-1.23, +0.93] (n=165) | +0.05 [-0.03, +0.12] (n=240) | +0.03 [+0.01, +0.05] (n=494) | +0.28 [-0.50, +1.06] (n=247) | -0.13 [-0.57, +0.27] (n=468) |
| DPO | RL step 750 (release) | rl | +0.05 [-0.58, +0.68] (n=494) | +0.17 [-0.15, +0.52] (n=468) | +0.09 [-0.13, +0.31] (n=494) | -0.00 [-0.05, +0.05] (n=468) | -0.58 [-1.34, +0.02] (n=156) | -0.17 [-0.86, +0.47] (n=165) | +0.01 [-0.09, +0.13] (n=240) | +0.03 [+0.02, +0.05] (n=494) | +0.07 [-0.62, +0.78] (n=247) | +0.18 [-0.11, +0.48] (n=468) |
| RL step 750 (release) | RL step 2300 (release) | within rl | -0.50 [-1.10, +0.09] (n=494) | -0.07 [-0.41, +0.26] (n=468) | -0.05 [-0.30, +0.21] (n=494) | -0.04 [-0.08, +0.01] (n=468) | +0.44 [-0.19, +1.07] (n=156) | +0.25 [-0.55, +1.29] (n=165) | -0.07 [-0.18, +0.02] (n=240) | +0.23 [+0.17, +0.28] (n=494) | -0.15 [-0.96, +0.73] (n=247) | -0.40 [-0.70, -0.09] (n=468) |
| DPO | RL step 2300 (release) | all of RL | -0.45 [-1.11, +0.18] (n=494) | +0.10 [-0.21, +0.44] (n=468) | +0.04 [-0.20, +0.28] (n=494) | -0.04 [-0.09, +0.00] (n=468) | -0.13 [-0.94, +0.59] (n=156) | +0.08 [-0.76, +1.11] (n=165) | -0.06 [-0.15, +0.02] (n=240) | +0.26 [+0.20, +0.32] (n=494) | -0.08 [-0.82, +0.68] (n=247) | -0.22 [-0.53, +0.08] (n=468) |
| long-context seed 0 | same, seed 1 | seed to seed | | -0.73 [-1.87, +0.39] (n=234) | | | | | | | | |
| SFT seed 0 | same, seed 1 | seed to seed | | +0.24 [-0.22, +0.77] (n=234) | | | | | | | | |
| DPO seed 0 | same, seed 1 | seed to seed | | +0.14 [-0.28, +0.58] (n=234) | | | | | | | | |
| RL step 750 (release) seed 0 | same, seed 1 | seed to seed | | +0.22 [-0.18, +0.67] (n=234) | | | | | | | | |
| RL step 2300 (release) seed 0 | same, seed 1 | seed to seed | | -0.07 [-0.59, +0.41] (n=234) | | | | | | | | |

### Change between consecutive checkpoints, in-run RL steps included (lite subset where one side has only that)

| from | to | kind | raw text, temp. 1 | chat E0, temp. 1 | raw text hazard, temp. 1 | chat E0 hazard, temp. 1 | chat E0, greedy | raw text, greedy | chat RL-like, temp. 1 | scored on fixed text: h | raw text, entropy-matched | chat E0, entropy-matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | SFT | sft | +0.66 [+0.07, +1.24] (n=494) | -1.90 [-3.22, -0.86] (n=468) | +0.22 [+0.03, +0.44] (n=494) | -0.31 [-0.41, -0.21] (n=468) | -0.06 [-1.09, +0.90] (n=156) | +0.45 [-0.40, +1.67] (n=165) | -0.70 [-1.13, -0.35] (n=240) | +0.73 [+0.58, +0.87] (n=494) | +1.06 [+0.41, +1.79] (n=247) | -1.18 [-4.11, +0.52] (n=468) |
| SFT | DPO | dpo | +0.00 [-0.67, +0.67] (n=494) | -0.09 [-0.47, +0.29] (n=468) | -0.01 [-0.21, +0.19] (n=494) | +0.02 [-0.03, +0.08] (n=468) | +0.28 [-0.40, +0.92] (n=156) | -0.00 [-1.18, +0.91] (n=165) | +0.05 [-0.03, +0.13] (n=240) | +0.03 [+0.01, +0.05] (n=494) | +0.28 [-0.47, +1.06] (n=247) | -0.13 [-0.54, +0.27] (n=468) |
| DPO | RL step 250 | rl | -0.12 [-1.04, +0.81] (n=247) | +0.04 [-0.29, +0.34] (n=468) | -0.01 [-0.33, +0.31] (n=247) | -0.01 [-0.06, +0.04] (n=468) |  |  | -0.07 [-0.19, +0.05] (n=120) | +0.00 [-0.01, +0.01] (n=247) |  |  |
| RL step 250 | RL step 500 | within rl | -0.40 [-1.08, +0.25] (n=247) | +0.47 [+0.09, +0.87] (n=468) | -0.06 [-0.35, +0.21] (n=247) | +0.01 [-0.04, +0.06] (n=468) |  |  | -0.05 [-0.17, +0.06] (n=120) | +0.01 [-0.01, +0.02] (n=247) |  |  |
| RL step 500 | RL step 750 (release) | within rl | +0.27 [-0.54, +1.09] (n=247) | -0.33 [-0.73, +0.04] (n=468) | +0.03 [-0.30, +0.33] (n=247) | -0.01 [-0.06, +0.05] (n=468) |  |  | +0.06 [-0.02, +0.15] (n=120) | +0.03 [+0.02, +0.04] (n=247) |  |  |
| RL step 750 (release) | RL step 1000 | within rl | +0.08 [-0.78, +0.90] (n=247) | -0.15 [-0.49, +0.19] (n=468) | +0.05 [-0.29, +0.39] (n=247) | -0.01 [-0.06, +0.03] (n=468) |  |  | -0.02 [-0.16, +0.14] (n=120) | -0.01 [-0.02, +0.00] (n=247) |  |  |
| RL step 1000 | RL step 1500 | within rl | -1.00 [-1.72, -0.31] (n=247) | +0.03 [-0.29, +0.34] (n=468) | -0.25 [-0.56, +0.05] (n=247) | -0.02 [-0.06, +0.03] (n=468) |  |  | -0.03 [-0.18, +0.09] (n=120) | +0.20 [+0.13, +0.27] (n=247) |  |  |
| RL step 1500 | RL step 2000 | within rl | +0.30 [-0.26, +0.88] (n=247) | -0.08 [-0.46, +0.28] (n=468) | +0.07 [-0.21, +0.35] (n=247) | -0.02 [-0.07, +0.02] (n=468) |  |  | -0.02 [-0.10, +0.06] (n=120) | -0.00 [-0.02, +0.02] (n=247) |  |  |
| RL step 2000 | RL step 2300 (release) | within rl | +0.64 [-0.08, +1.57] (n=247) | +0.12 [-0.26, +0.51] (n=468) | +0.25 [-0.10, +0.62] (n=247) | +0.01 [-0.04, +0.05] (n=468) |  |  | +0.02 [-0.05, +0.10] (n=120) | +0.00 [-0.01, +0.02] (n=247) |  |  |
| DPO | RL step 2300 (release) | all of RL | -0.45 [-1.11, +0.18] (n=494) | +0.10 [-0.21, +0.44] (n=468) | +0.04 [-0.20, +0.28] (n=494) | -0.04 [-0.09, +0.00] (n=468) | -0.13 [-0.94, +0.59] (n=156) | +0.08 [-0.76, +1.11] (n=165) | -0.06 [-0.15, +0.02] (n=240) | +0.26 [+0.20, +0.32] (n=494) | -0.08 [-0.82, +0.68] (n=247) | -0.22 [-0.53, +0.08] (n=468) |

### Entropy-matched sampling (each checkpoint at the temperature that equalises its entropy on the fixed text)

| checkpoint | temperature | raw text: rate | raw text: hazard of the first | raw text: entropy | chat E0: rate | chat E0: hazard of the first | chat E0: entropy |
|---|---|---|---|---|---|---|---|
| long-context | 0.88 | 0.80 [0.45, 1.21] | 0.30 [0.18, 0.43] | 1.57 | 2.44 [0.82, 5.43] | 0.22 [0.17, 0.28] | 0.58 |
| SFT | 0.97 | 1.86 [1.29, 2.50] | 0.74 [0.54, 0.96] | 1.38 | 1.25 [0.91, 1.66] | 0.27 [0.20, 0.33] | 0.47 |
| DPO | 0.98 | 2.14 [1.57, 2.79] | 0.80 [0.58, 1.03] | 1.32 | 1.12 [0.81, 1.49] | 0.20 [0.16, 0.25] | 0.46 |
| RL step 750 (release) | 0.99 | 2.21 [1.60, 2.85] | 0.81 [0.60, 1.07] | 1.39 | 1.31 [0.99, 1.64] | 0.24 [0.19, 0.29] | 0.43 |
| RL step 2300 (release) | 1.00 | 2.06 [1.49, 2.65] | 0.86 [0.64, 1.12] | 0.98 | 0.90 [0.63, 1.19] | 0.17 [0.13, 0.21] | 0.38 |

### Dose-response inside each RL run: slope of the rate per 1,000 RL steps

| RL run | checkpoints (steps) | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | raw text hazard | chat E0 hazard | scored on fixed text: h (247 documents) |
|---|---|---|---|---|---|---|---|
| RL | 0, 250, 500, 750, 1000, 1500, 2000, 2300 | -0.25 [-0.55, +0.06] | -0.05 [-0.14, +0.05] | -0.03 [-0.08, +0.01] | -0.02 [-0.11, +0.09] | -0.02 [-0.04, -0.01] | +0.12 [+0.09, +0.17] |

### Entropy and length next to the rates; first non-canonical token and what follows (chat E0, temperature 1)

| checkpoint | rollouts | tokens | rollouts with any (%) | hazard of the first, per 1,000 tokens at risk | rate of further spans after the first, per 1,000 | still canonical after 256 / 512 / 1,024 tokens | finished (%) | invalid UTF-8 |
|---|---|---|---|---|---|---|---|---|
| long-context | 468 | 361666 | 30.3 [26.3, 34.6] | 0.51 [0.43, 0.60] | 4.72 [2.85, 7.17] | 0.84 / 0.76 / 0.70 | 46 | 4 |
| SFT | 468 | 316321 | 12.2 [9.2, 15.2] | 0.20 [0.15, 0.25] | 3.97 [2.68, 5.48] | 0.94 / 0.89 / 0.85 | 60 | 2 |
| DPO | 468 | 385900 | 16.2 [13.0, 19.7] | 0.22 [0.17, 0.27] | 2.55 [1.91, 3.25] | 0.95 / 0.89 / 0.83 | 42 | 1 |
| RL step 750 (release) | 468 | 395421 | 16.2 [13.0, 19.7] | 0.22 [0.17, 0.27] | 3.29 [2.41, 4.38] | 0.93 / 0.88 / 0.83 | 40 | 2 |
| RL step 2300 (release) | 468 | 436343 | 15.2 [12.0, 18.6] | 0.18 [0.14, 0.22] | 3.82 [2.73, 5.06] | 0.94 / 0.90 / 0.85 | 24 | 2 |

### By task family (chat E0, temperature 1)

| checkpoint | letter games | copying | non-Latin script | code | ordinary |
|---|---|---|---|---|---|
| long-context | 5.08 [2.57, 8.92] | 3.29 [1.96, 4.99] | 0.81 [0.30, 1.51] | 0.37 [0.00, 0.82] | 1.86 [0.85, 3.14] |
| SFT | 2.19 [1.43, 2.97] | 0.58 [0.03, 1.34] | 0.39 [0.08, 0.78] | 0.00 [0.00, 0.00] | 0.97 [0.10, 2.22] |
| DPO | 2.39 [1.75, 3.17] | 0.19 [0.02, 0.46] | 0.91 [0.43, 1.44] | 0.00 [0.00, 0.00] | 0.21 [0.06, 0.39] |
| RL step 750 (release) | 2.76 [2.01, 3.54] | 0.34 [0.08, 0.70] | 0.35 [0.11, 0.66] | 0.00 [0.00, 0.00] | 0.78 [0.11, 1.86] |
| RL step 2300 (release) | 2.57 [1.78, 3.54] | 0.45 [0.06, 0.95] | 0.17 [0.03, 0.30] | 0.00 [0.00, 0.00] | 0.82 [0.23, 1.72] |

### Raw continuation by kind of document (temperature 1)

| checkpoint | English | German / Spanish | Chinese / Japanese / Korean | Russian / Arabic / Hindi | arXiv abstracts | code |
|---|---|---|---|---|---|---|
| long-context | 0.32 [0.06, 0.68] | 5.35 [3.47, 7.53] | 1.68 [1.00, 2.51] | 1.30 [0.82, 1.83] | 0.34 [0.00, 0.78] | 1.50 [0.59, 2.45] |
| SFT | 0.91 [0.43, 1.45] | 7.56 [5.28, 10.00] | 1.67 [1.05, 2.37] | 0.81 [0.33, 1.42] | 1.26 [0.23, 2.65] | 3.98 [2.44, 5.89] |
| DPO | 2.43 [1.37, 3.69] | 7.15 [4.94, 9.44] | 1.85 [1.13, 2.72] | 0.65 [0.31, 1.07] | 0.60 [0.17, 1.14] | 3.27 [1.39, 5.38] |
| RL step 750 (release) | 1.97 [1.20, 2.88] | 7.21 [5.19, 9.56] | 1.72 [1.07, 2.45] | 1.26 [0.59, 2.05] | 1.22 [0.44, 2.15] | 3.14 [1.88, 4.47] |
| RL step 2300 (release) | 1.78 [1.09, 2.58] | 4.55 [3.26, 5.98] | 1.14 [0.58, 1.81] | 0.63 [0.24, 1.07] | 0.98 [0.33, 1.73] | 3.32 [1.68, 5.57] |

### Reasoning vs answer (chat E0, temperature 1)

| checkpoint | reasoning | answer | reasoning tokens | answer tokens | reasoning closed (%) |
|---|---|---|---|---|---|
| long-context | 2.61 [1.74, 3.51] | 3.64 [1.76, 6.59] | 208321 | 153345 | 61 |
| SFT | 1.11 [0.77, 1.48] | 2.29 [0.79, 4.55] | 306703 | 9618 | 63 |
| DPO | 1.04 [0.78, 1.34] | 1.64 [0.34, 3.61] | 380399 | 5501 | 44 |
| RL step 750 (release) | 1.22 [0.91, 1.61] | 1.32 [0.00, 3.49] | 392401 | 3020 | 42 |
| RL step 2300 (release) | 1.15 [0.83, 1.51] | 1.64 [0.00, 5.56] | 435122 | 1221 | 24 |

### Scored on fixed text: splits, over-merges, token type (first raw set, 206 documents, for the breakdowns)

| checkpoint | h | splits | over-merges | upper bound on h (cut paths counted in full) | one-step ratio B1 | share of h in top 1% of positions | word with leading space | word piece, no space | digits | punctuation | CJK | other script | mixed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | 1.35 [1.17, 1.55] | 0.76 [0.56, 0.98] | 0.20 [0.12, 0.29] | 0.96 | 126 [120, 133] | 0.94 | 0.63 | 1.36 | 0.40 | 1.33 | 0.20 | 0.33 | 4.25 |
| SFT | 2.08 [1.83, 2.34] | 1.27 [1.00, 1.56] | 0.31 [0.19, 0.45] | 1.58 | 131 [125, 138] | 0.95 | 1.31 | 2.47 | 0.48 | 1.64 | 0.15 | 0.27 | 5.43 |
| DPO | 2.11 [1.85, 2.38] | 1.27 [0.98, 1.57] | 0.32 [0.19, 0.46] | 1.60 | 129 [123, 135] | 0.96 | 1.33 | 2.55 | 0.48 | 1.61 | 0.13 | 0.18 | 5.28 |
| RL step 750 (release) | 2.15 [1.88, 2.40] | 1.31 [1.03, 1.63] | 0.33 [0.21, 0.47] | 1.64 | 131 [124, 137] | 0.96 | 1.35 | 2.57 | 0.49 | 1.72 | 0.14 | 0.15 | 5.61 |
| RL step 2300 (release) | 2.37 [2.10, 2.68] | 1.49 [1.17, 1.81] | 0.33 [0.21, 0.47] | 1.82 | 135 [129, 142] | 0.95 | 1.45 | 2.85 | 0.60 | 1.96 | 0.13 | 0.07 | 6.59 |

### Calibration of h on the checkpoint's own temperature-1 rollouts (first 384 tokens)

| checkpoint | set | rollouts | positions at risk | first deviations observed | predicted by h | predicted by B1 | own-text h per 1,000 |
|---|---|---|---|---|---|---|---|
| long-context | e0 | 116 | 37879 | 17 | 17.2 | 2351 | 0.72 [0.37, 1.21] |
| long-context | raw | 68 | 23014 | 3 | 9.0 | 2758 | 0.39 [0.22, 0.59] |
| long-context | rawx | 92 | 25774 | 27 | 25.4 | 3800 | 1.34 [0.92, 1.88] |
| long-context | rl | 60 | 22527 | 3 | 4.9 | 975 | 0.23 [0.08, 0.39] |
| SFT | e0 | 117 | 39870 | 9 | 11.3 | 528 | 0.31 [0.16, 0.49] |
| SFT | raw | 68 | 18058 | 13 | 15.3 | 1709 | 0.82 [0.49, 1.20] |
| SFT | rawx | 93 | 20685 | 20 | 21.8 | 1946 | 1.93 [1.18, 2.78] |
| SFT | rl | 60 | 22941 | 0 | 0.1 | 259 | 0.01 [0.00, 0.01] |
| DPO | e0 | 117 | 42329 | 8 | 10.3 | 516 | 0.40 [0.17, 0.70] |
| DPO | raw | 67 | 19244 | 14 | 14.2 | 1402 | 1.05 [0.52, 1.73] |
| DPO | rawx | 92 | 18683 | 25 | 22.4 | 1586 | 1.75 [1.10, 2.51] |
| DPO | rl | 60 | 23036 | 0 | 0.1 | 236 | 0.00 [0.00, 0.01] |
| RL step 250 | e0 | 117 | 42588 | 11 | 13.5 | 562 | 0.33 [0.19, 0.50] |
| RL step 250 | raw | 35 | 8988 | 9 | 8.0 | 630 | 0.97 [0.43, 1.56] |
| RL step 250 | rawx | 48 | 10923 | 14 | 10.8 | 899 | 1.46 [0.69, 2.31] |
| RL step 250 | rl | 30 | 11490 | 0 | 0.1 | 118 | 0.01 [0.00, 0.01] |
| RL step 500 | e0 | 114 | 39901 | 14 | 12.5 | 477 | 0.36 [0.20, 0.56] |
| RL step 500 | raw | 35 | 9961 | 6 | 10.9 | 732 | 1.49 [0.44, 2.91] |
| RL step 500 | rawx | 47 | 10175 | 14 | 12.3 | 704 | 1.13 [0.60, 1.71] |
| RL step 500 | rl | 30 | 11488 | 0 | 0.0 | 98 | 0.00 [0.00, 0.01] |
| RL step 750 (release) | e0 | 117 | 42039 | 10 | 7.8 | 485 | 0.26 [0.12, 0.44] |
| RL step 750 (release) | raw | 68 | 18353 | 13 | 10.9 | 1307 | 0.67 [0.37, 1.00] |
| RL step 750 (release) | rawx | 93 | 18705 | 29 | 25.9 | 1663 | 1.95 [1.27, 2.77] |
| RL step 750 (release) | rl | 60 | 22795 | 1 | 1.4 | 224 | 0.06 [0.00, 0.16] |
| RL step 1000 | e0 | 117 | 41732 | 13 | 13.7 | 473 | 0.33 [0.18, 0.49] |
| RL step 1000 | raw | 34 | 8932 | 6 | 4.1 | 579 | 0.52 [0.19, 0.92] |
| RL step 1000 | rawx | 47 | 9774 | 11 | 12.2 | 858 | 1.89 [0.97, 2.94] |
| RL step 1000 | rl | 30 | 11520 | 0 | 0.0 | 96 | 0.00 [0.00, 0.00] |
| RL step 1500 | e0 | 116 | 42282 | 8 | 8.2 | 405 | 0.27 [0.11, 0.47] |
| RL step 1500 | raw | 35 | 8980 | 7 | 7.8 | 591 | 0.97 [0.43, 1.53] |
| RL step 1500 | rawx | 44 | 9705 | 6 | 6.5 | 383 | 0.63 [0.26, 1.06] |
| RL step 1500 | rl | 30 | 11520 | 0 | 0.0 | 88 | 0.00 [0.00, 0.00] |
| RL step 2000 | e0 | 115 | 41443 | 15 | 10.7 | 413 | 0.33 [0.15, 0.54] |
| RL step 2000 | raw | 35 | 9550 | 6 | 5.8 | 549 | 0.55 [0.24, 0.92] |
| RL step 2000 | rawx | 45 | 8817 | 8 | 8.1 | 365 | 1.05 [0.40, 1.91] |
| RL step 2000 | rl | 30 | 11520 | 0 | 0.0 | 90 | 0.00 [0.00, 0.00] |
| RL step 2300 (release) | e0 | 117 | 43808 | 4 | 7.4 | 422 | 0.21 [0.09, 0.40] |
| RL step 2300 (release) | raw | 68 | 16048 | 19 | 18.5 | 890 | 1.20 [0.72, 1.75] |
| RL step 2300 (release) | rawx | 88 | 21691 | 16 | 16.5 | 1063 | 0.85 [0.45, 1.32] |
| RL step 2300 (release) | rl | 60 | 22871 | 1 | 0.3 | 202 | 0.01 [0.00, 0.04] |

## Cross matrix: each stage end point's own temperature-1 E0 rollouts (rows), scored by each stage end point (columns)

Segmentation error h per 1,000 tokens of the row checkpoint's canonicalised rollouts (first 384 tokens) under the column checkpoint. The diagonal is a checkpoint on its own text. Reading down a column changes the text; reading along a row changes the model.


### Olmo 3 7B Think

| rollouts of \ scored by | pretraining | mid-training | long-context | SFT | DPO | RL step 1400 (release) |
|---|---|---|---|---|---|---|
| pretraining | 3.55 [3.05, 4.07] | 4.65 [4.06, 5.32] | 4.83 [4.24, 5.51] | 8.53 [7.67, 9.47] | 10.38 [9.33, 11.44] | 8.61 [7.67, 9.62] |
| mid-training | 1.86 [1.50, 2.24] | 1.79 [1.42, 2.17] | 1.98 [1.61, 2.40] | 3.87 [3.25, 4.54] | 4.94 [4.24, 5.72] | 3.85 [3.22, 4.52] |
| long-context | 2.43 [1.83, 3.25] | 2.29 [1.71, 3.08] | 2.17 [1.60, 2.93] | 4.04 [3.20, 4.99] | 5.35 [4.50, 6.42] | 4.18 [3.38, 5.17] |
| SFT | 1.17 [0.93, 1.43] | 0.93 [0.71, 1.17] | 0.96 [0.72, 1.23] | 0.85 [0.62, 1.10] | 0.96 [0.69, 1.25] | 0.88 [0.64, 1.16] |
| DPO | 1.72 [1.38, 2.09] | 1.46 [1.13, 1.82] | 1.48 [1.15, 1.82] | 1.38 [1.04, 1.76] | 1.43 [1.07, 1.83] | 1.42 [1.08, 1.79] |
| RL step 1400 (release) | 0.99 [0.75, 1.26] | 0.90 [0.65, 1.18] | 0.91 [0.68, 1.19] | 0.91 [0.64, 1.25] | 1.01 [0.71, 1.35] | 0.96 [0.67, 1.32] |

The RL effect text by text: the same rollouts scored by RL step 1400 (release) minus scored by DPO (paired over rollouts).

| rollouts of | scored before RL | scored after RL | difference | ratio |
|---|---|---|---|---|
| pretraining | 10.38 | 8.61 | -1.76 [-2.17, -1.35] | 0.83 [0.80, 0.87] |
| mid-training | 4.94 | 3.85 | -1.09 [-1.38, -0.80] | 0.78 [0.73, 0.83] |
| long-context | 5.35 | 4.18 | -1.17 [-1.49, -0.87] | 0.78 [0.73, 0.83] |
| SFT | 0.96 | 0.88 | -0.08 [-0.15, -0.01] | 0.92 [0.86, 0.99] |
| DPO | 1.43 | 1.42 | -0.01 [-0.09, +0.06] | 0.99 [0.94, 1.04] |
| RL step 1400 (release) | 1.01 | 0.96 | -0.05 [-0.10, -0.00] | 0.95 [0.90, 1.00] |

### Olmo 3 7B Instruct

| rollouts of \ scored by | long-context | SFT | SFT | DPO | RL step 450 (release) |
|---|---|---|---|---|---|
| long-context | 2.43 [1.78, 3.21] | 4.96 [3.90, 6.07] | 4.46 [3.48, 5.54] | 4.79 [3.71, 5.98] | 5.22 [4.12, 6.53] |
| SFT | 3.04 [2.74, 3.35] | 0.74 [0.42, 1.09] | 0.90 [0.55, 1.28] | 1.10 [0.65, 1.59] | 1.15 [0.69, 1.66] |
| SFT | 3.80 [2.45, 5.58] | 4.53 [2.66, 6.69] | 3.97 [2.31, 6.04] | 4.41 [2.58, 6.37] | 4.78 [3.01, 7.03] |
| DPO | 3.88 [2.39, 5.74] | 4.53 [2.88, 6.51] | 4.51 [2.71, 6.75] | 4.94 [3.08, 7.24] | 5.05 [3.15, 7.29] |
| RL step 450 (release) | 4.26 [2.51, 6.57] | 4.85 [3.08, 7.05] | 4.24 [2.66, 6.24] | 4.26 [2.68, 6.16] | 4.53 [2.87, 6.56] |

The RL effect text by text: the same rollouts scored by RL step 450 (release) minus scored by DPO (paired over rollouts).

| rollouts of | scored before RL | scored after RL | difference | ratio |
|---|---|---|---|---|
| long-context | 4.79 | 5.22 | +0.43 [+0.29, +0.59] | 1.09 [1.06, 1.13] |
| SFT | 1.10 | 1.15 | +0.05 [-0.01, +0.11] | 1.04 [0.99, 1.11] |
| SFT | 4.41 | 4.78 | +0.37 [+0.11, +0.71] | 1.08 [1.02, 1.16] |
| DPO | 4.94 | 5.05 | +0.10 [-0.32, +0.46] | 1.02 [0.94, 1.11] |
| RL step 450 (release) | 4.26 | 4.53 | +0.27 [+0.13, +0.48] | 1.06 [1.03, 1.10] |

### OLMo 2 13B Instruct

| rollouts of \ scored by | pretraining | mid-training | SFT | DPO | RL round 1 step 480 (release) | RL round 2 step 180 (release) | RL round 3 step 360 (release) |
|---|---|---|---|---|---|---|---|
| pretraining | 2.35 [1.94, 2.82] | 2.27 [1.87, 2.69] | 2.14 [1.80, 2.52] | 2.51 [2.07, 2.93] | 2.57 [2.15, 2.99] | 2.60 [2.19, 3.04] | 2.63 [2.23, 3.05] |
| mid-training | 1.38 [1.08, 1.70] | 1.02 [0.76, 1.32] | 0.98 [0.76, 1.24] | 1.08 [0.84, 1.35] | 1.10 [0.85, 1.40] | 1.11 [0.85, 1.38] | 1.12 [0.87, 1.39] |
| SFT | 2.07 [1.31, 3.05] | 1.64 [0.98, 2.56] | 0.87 [0.46, 1.45] | 0.77 [0.41, 1.27] | 0.75 [0.41, 1.21] | 0.75 [0.41, 1.26] | 0.72 [0.39, 1.18] |
| DPO | 1.88 [1.19, 2.85] | 1.52 [0.91, 2.37] | 1.09 [0.57, 1.82] | 1.10 [0.55, 1.84] | 1.12 [0.58, 1.85] | 1.12 [0.55, 1.85] | 1.15 [0.58, 1.91] |
| RL round 1 step 480 (release) | 2.94 [1.79, 4.61] | 2.94 [1.74, 4.58] | 1.79 [0.97, 2.96] | 1.75 [0.86, 2.86] | 1.77 [0.89, 2.87] | 1.78 [0.92, 2.88] | 1.76 [0.92, 2.89] |
| RL round 2 step 180 (release) | 3.41 [2.10, 5.27] | 3.14 [1.88, 5.01] | 1.50 [0.67, 2.74] | 1.31 [0.49, 2.55] | 1.29 [0.46, 2.39] | 1.28 [0.44, 2.42] | 1.27 [0.48, 2.40] |
| RL round 3 step 360 (release) | 2.50 [1.45, 3.94] | 1.96 [1.06, 3.27] | 1.25 [0.55, 2.32] | 1.30 [0.56, 2.31] | 1.24 [0.54, 2.26] | 1.23 [0.50, 2.26] | 1.23 [0.52, 2.21] |

The RL effect text by text: the same rollouts scored by RL round 3 step 360 (release) minus scored by DPO (paired over rollouts).

| rollouts of | scored before RL | scored after RL | difference | ratio |
|---|---|---|---|---|
| pretraining | 2.51 | 2.63 | +0.12 [+0.05, +0.19] | 1.05 [1.02, 1.08] |
| mid-training | 1.08 | 1.12 | +0.04 [+0.00, +0.08] | 1.04 [1.00, 1.08] |
| SFT | 0.77 | 0.72 | -0.05 [-0.12, +0.01] | 0.94 [0.85, 1.02] |
| DPO | 1.10 | 1.15 | +0.05 [-0.00, +0.12] | 1.04 [0.99, 1.10] |
| RL round 1 step 480 (release) | 1.75 | 1.76 | +0.01 [-0.06, +0.08] | 1.01 [0.96, 1.05] |
| RL round 2 step 180 (release) | 1.31 | 1.27 | -0.04 [-0.12, +0.03] | 0.97 [0.89, 1.03] |
| RL round 3 step 360 (release) | 1.30 | 1.23 | -0.07 [-0.21, +0.02] | 0.95 [0.85, 1.01] |

### Olmo 3 / 3.1 32B Think

| rollouts of \ scored by | long-context | SFT | DPO | RL step 750 (release) | RL step 2300 (release) |
|---|---|---|---|---|---|
| long-context | 0.72 [0.37, 1.19] | 1.14 [0.76, 1.66] | 1.11 [0.72, 1.67] | 1.19 [0.75, 1.79] | 2.13 [1.10, 3.61] |
| SFT | 0.34 [0.19, 0.50] | 0.31 [0.16, 0.48] | 0.34 [0.17, 0.53] | 0.35 [0.17, 0.56] | 0.35 [0.17, 0.56] |
| DPO | 0.40 [0.21, 0.65] | 0.38 [0.17, 0.64] | 0.40 [0.18, 0.70] | 0.40 [0.18, 0.73] | 0.43 [0.19, 0.75] |
| RL step 750 (release) | 0.29 [0.13, 0.49] | 0.24 [0.10, 0.41] | 0.25 [0.12, 0.42] | 0.26 [0.11, 0.44] | 0.28 [0.13, 0.47] |
| RL step 2300 (release) | 0.20 [0.10, 0.33] | 0.18 [0.08, 0.30] | 0.19 [0.08, 0.34] | 0.20 [0.08, 0.35] | 0.21 [0.09, 0.39] |

The RL effect text by text: the same rollouts scored by RL step 2300 (release) minus scored by DPO (paired over rollouts).

| rollouts of | scored before RL | scored after RL | difference | ratio |
|---|---|---|---|---|
| long-context | 1.11 | 2.13 | +1.02 [+0.33, +1.95] | 1.91 [1.41, 2.35] |
| SFT | 0.34 | 0.35 | +0.02 [-0.01, +0.05] | 1.05 [0.95, 1.12] |
| DPO | 0.40 | 0.43 | +0.03 [+0.00, +0.07] | 1.08 [1.02, 1.16] |
| RL step 750 (release) | 0.25 | 0.28 | +0.03 [+0.01, +0.06] | 1.12 [1.03, 1.22] |
| RL step 2300 (release) | 0.19 | 0.21 | +0.02 [-0.00, +0.05] | 1.09 [0.99, 1.19] |

## Numerical check of the single-pass scoring (tree attention) against plain forward passes

| checkpoint | canonical values | median / p99 / max abs. difference in log-probability | branch values | median / p99 / max | max where log-probability > -7 |
|---|---|---|---|---|---|
| o2-13b-base | 3072 | 0.004 / 0.072 / 0.193 | 240 | 0.026 / 0.187 / 0.307 | 0.12 |
| o2-13b-dpo | 3072 | 0.006 / 0.114 / 0.256 | 240 | 0.042 / 0.168 / 0.196 | 0.169 |
| o2-13b-pre | 3072 | 0.004 / 0.058 / 0.187 | 240 | 0.024 / 0.123 / 0.145 | 0.104 |
| o2-13b-rl1-240 | 3072 | 0.006 / 0.111 / 0.287 | 240 | 0.032 / 0.181 / 0.279 | 0.135 |
| o2-13b-rl1-780 | 3072 | 0.005 / 0.135 / 0.437 | 240 | 0.031 / 0.175 / 0.265 | 0.137 |
| o2-13b-rl1-final | 3072 | 0.006 / 0.120 / 0.449 | 240 | 0.038 / 0.170 / 0.224 | 0.122 |
| o2-13b-rl2-60 | 3072 | 0.006 / 0.115 / 0.381 | 240 | 0.034 / 0.189 / 0.278 | 0.126 |
| o2-13b-rl2-780 | 3072 | 0.005 / 0.121 / 0.385 | 240 | 0.038 / 0.190 / 0.205 | 0.179 |
| o2-13b-rl2-final | 3072 | 0.006 / 0.112 / 0.439 | 240 | 0.036 / 0.198 / 0.221 | 0.21 |
| o2-13b-rl3-180 | 3072 | 0.005 / 0.119 / 0.546 | 240 | 0.033 / 0.161 / 0.182 | 0.148 |
| o2-13b-rl3-780 | 3072 | 0.006 / 0.118 / 0.211 | 240 | 0.037 / 0.176 / 0.215 | 0.141 |
| o2-13b-rl3-final | 3072 | 0.006 / 0.113 / 0.414 | 240 | 0.034 / 0.193 / 0.297 | 0.05 |
| o2-13b-sft | 3072 | 0.005 / 0.087 / 0.187 | 240 | 0.035 / 0.245 / 0.256 | 0.24 |
| o3-32b-base | 3072 | 0.004 / 0.062 / 0.141 | 240 | 0.026 / 0.132 / 0.176 | 0.103 |
| o3-32b-think-dpo | 3072 | 0.008 / 0.125 / 0.281 | 240 | 0.044 / 0.154 / 0.161 | 0.158 |
| o3-32b-think-rl-1000 | 3072 | 0.007 / 0.125 / 0.249 | 240 | 0.037 / 0.159 / 0.190 | 0.106 |
| o3-32b-think-rl-1500 | 3072 | 0.008 / 0.139 / 0.249 | 240 | 0.035 / 0.229 / 0.382 | 0.12 |
| o3-32b-think-rl-2000 | 3072 | 0.008 / 0.141 / 0.264 | 240 | 0.037 / 0.150 / 0.173 | 0.119 |
| o3-32b-think-rl-250 | 3072 | 0.007 / 0.125 / 0.247 | 240 | 0.036 / 0.140 / 0.150 | 0.142 |
| o3-32b-think-rl-500 | 3072 | 0.007 / 0.124 / 0.243 | 240 | 0.034 / 0.174 / 0.217 | 0.125 |
| o3-32b-think-rl-750 | 3072 | 0.008 / 0.131 / 0.426 | 240 | 0.039 / 0.153 / 0.187 | 0.144 |
| o3-32b-think-rl-final | 3072 | 0.008 / 0.142 / 0.303 | 240 | 0.037 / 0.182 / 0.258 | 0.159 |
| o3-32b-think-sft | 3072 | 0.007 / 0.119 / 0.252 | 240 | 0.034 / 0.238 / 0.266 | 0.112 |
| o3-7b-base | 3072 | 0.007 / 0.068 / 0.180 | 240 | 0.032 / 0.166 / 0.350 | 0.191 |
| o3-7b-inst-dpo | 3072 | 0.012 / 0.152 / 0.400 | 240 | 0.053 / 0.278 / 0.353 | 0.353 |
| o3-7b-inst-rl-100 | 3072 | 0.011 / 0.152 / 0.309 | 240 | 0.046 / 0.202 / 0.233 | 0.221 |
| o3-7b-inst-rl-200 | 3072 | 0.011 / 0.139 / 0.509 | 240 | 0.047 / 0.261 / 0.298 | 0.228 |
| o3-7b-inst-rl-300 | 3072 | 0.011 / 0.177 / 0.732 | 240 | 0.044 / 0.175 / 0.213 | 0.166 |
| o3-7b-inst-rl-400 | 3072 | 0.011 / 0.165 / 0.768 | 240 | 0.047 / 0.198 / 0.278 | 0.167 |
| o3-7b-inst-rl-final | 3072 | 0.013 / 0.170 / 0.311 | 240 | 0.052 / 0.321 / 0.379 | 0.195 |
| o3-7b-inst-sft | 3072 | 0.010 / 0.133 / 0.308 | 240 | 0.041 / 0.196 / 0.298 | 0.298 |
| o3-7b-rlzero-1200 | 3072 | 0.006 / 0.078 / 0.240 | 240 | 0.030 / 0.136 / 0.163 | 0.118 |
| o3-7b-rlzero-1600 | 3072 | 0.007 / 0.076 / 0.181 | 240 | 0.038 / 0.181 / 0.290 | 0.078 |
| o3-7b-rlzero-200 | 3072 | 0.006 / 0.075 / 0.161 | 240 | 0.029 / 0.127 / 0.158 | 0.096 |
| o3-7b-rlzero-2000 | 3072 | 0.007 / 0.090 / 0.451 | 240 | 0.034 / 0.170 / 0.236 | 0.097 |
| o3-7b-rlzero-2400 | 3072 | 0.006 / 0.076 / 0.155 | 240 | 0.036 / 0.190 / 0.293 | 0.149 |
| o3-7b-rlzero-400 | 3072 | 0.006 / 0.074 / 0.279 | 240 | 0.028 / 0.115 / 0.152 | 0.092 |
| o3-7b-rlzero-800 | 3072 | 0.007 / 0.074 / 0.228 | 240 | 0.026 / 0.133 / 0.173 | 0.1 |
| o3-7b-rlzero-final | 3072 | 0.006 / 0.080 / 0.157 | 240 | 0.031 / 0.201 / 0.226 | 0.159 |
| o3-7b-think-dpo | 3072 | 0.010 / 0.121 / 0.258 | 240 | 0.042 / 0.292 / 0.401 | 0.222 |
| o3-7b-think-rl-100 | 3072 | 0.011 / 0.123 / 0.321 | 240 | 0.044 / 0.196 / 0.229 | 0.17 |
| o3-7b-think-rl-1000 | 3072 | 0.010 / 0.120 / 0.223 | 240 | 0.035 / 0.210 / 0.263 | 0.15 |
| o3-7b-think-rl-1200 | 3072 | 0.010 / 0.121 / 0.263 | 240 | 0.039 / 0.171 / 0.274 | 0.154 |
| o3-7b-think-rl-1375 | 3072 | 0.010 / 0.119 / 0.412 | 240 | 0.032 / 0.255 / 0.403 | 0.13 |
| o3-7b-think-rl-200 | 3072 | 0.011 / 0.132 / 0.312 | 240 | 0.045 / 0.274 / 0.283 | 0.283 |
| o3-7b-think-rl-400 | 3072 | 0.010 / 0.122 / 0.268 | 240 | 0.040 / 0.209 / 0.235 | 0.214 |
| o3-7b-think-rl-600 | 3072 | 0.010 / 0.125 / 0.379 | 240 | 0.045 / 0.290 / 0.477 | 0.154 |
| o3-7b-think-rl-800 | 3072 | 0.010 / 0.119 / 0.240 | 240 | 0.038 / 0.181 / 0.355 | 0.153 |
| o3-7b-think-rl-final | 3072 | 0.011 / 0.124 / 0.314 | 240 | 0.047 / 0.343 / 0.449 | 0.285 |
| o3-7b-think-sft | 3072 | 0.009 / 0.118 / 0.236 | 240 | 0.043 / 0.260 / 0.433 | 0.265 |
| o3-7b-think-sft-1000 | 3072 | 0.007 / 0.079 / 0.284 | 240 | 0.026 / 0.109 / 0.142 | 0.102 |
| o3-7b-think-sft-12000 | 3072 | 0.008 / 0.110 / 0.343 | 240 | 0.031 / 0.191 / 0.380 | 0.155 |
| o3-7b-think-sft-30000 | 3072 | 0.009 / 0.117 / 0.249 | 240 | 0.038 / 0.168 / 0.244 | 0.244 |
| o3-7b-think-sft-4000 | 3072 | 0.007 / 0.087 / 0.160 | 240 | 0.027 / 0.133 / 0.189 | 0.093 |

## Compute

| GPU | jobs | GPU-hours |
|---|---|---|
| H200 | 25 | 7.2 |
| A100-80GB | 111 | 20.9 |
| L40S | 1 | 0.0 |

Failed jobs: o3-32b-base, o3-32b-think-sft, o3-32b-think-dpo, o3-32b-think-rl-750, o3-32b-think-rl-final, o3-32b-think-rl-250, o3-32b-think-rl-500, o3-32b-think-rl-1000, o3-32b-think-rl-1500, o3-32b-think-rl-2000, o3-7b-inst-sft, o3-7b-inst-sft, o3-7b-base, o3-7b-think-sft, o3-7b-inst-sft, o3-7b-inst-dpo, o3-7b-inst-rl-final, o3-7b-think-sft-1000, o3-7b-think-sft-4000, o3-7b-think-sft-12000, o3-7b-think-sft-30000, o3-7b-pre, o3-7b-mid, o3-7b-base, o3-7b-think-sft, o3-7b-think-dpo, o3-7b-think-rl-final, o2-13b-pre, o2-13b-base, o2-13b-sft, o2-13b-dpo, o2-13b-rl1-final, o2-13b-rl2-final, o2-13b-rl3-final, o2-13b-pre, o2-13b-base, o2-13b-sft, o2-13b-dpo, o2-13b-rl1-final, o2-13b-rl2-final, o2-13b-rl3-final, o3-7b-think-sft-12000, o3-7b-think-sft-30000, o3-7b-pre, o3-7b-mid, o3-7b-base, o3-7b-think-sft, o3-7b-think-dpo, o3-7b-think-rl-final, o3-7b-inst-sft, o3-7b-inst-dpo, o3-7b-inst-rl-final, o2-13b-pre, o2-13b-base, o2-13b-sft, o2-13b-dpo, o2-13b-rl1-final, o2-13b-rl2-final, o2-13b-rl3-final

# Method

**Checkpoints.** 56 public revisions in five chains, listed with repository, revision and commit in
`checkpoints.md`: Olmo 3 7B Think (end of pretraining, of mid-training, of the long-context stage
= the base model, four in-run SFT steps, SFT, DPO, eight in-run RL steps, the released RL model),
Olmo 3 7B Instruct (SFT, DPO, four RL steps, release; its SFT starts from the Think SFT model),
Olmo 3.1 7B RL-Zero math (RL straight from the base model, plain-text prompts), OLMo 2 13B
Instruct (end of pretraining, base, SFT, DPO, three RL rounds) and Olmo 3 / 3.1 32B Think (base,
SFT, DPO, RL at 250 to 2,300 steps; 3.1 is the 3.0 run continued, verified by identical weight
hashes at step 750). All use one byte-level BPE vocabulary (cl100k-style, 100,256 ordinary tokens,
no text normaliser); the tokenizer files differ only in the names of unused special-token slots.
In OLMo 2 13B each RL round's release is an intermediate step of its run (480, 180, 360) and the
next round starts from that release; step 780 of each round is past the release.

**Why RL could matter.** In `allenai/open-instruct` the RL loss (GRPO for Olmo 3, PPO for OLMo 2)
is computed on the exact token ids the sampler returned, at temperature 1.0 and top-p 1.0;
rewards are computed on decoded text. Pretraining, SFT and DPO only ever show the model canonical
ids. RL is the first stage in which a non-canonical sequence can be reinforced.

**Generation (emitted).** Plain Hugging Face `transformers` 5.23.0 on Modal, bfloat16,
`trust_remote_code` never set; our own sampling loop (softmax of the logits divided by the
temperature, no top-p / top-k; temperature 0 = argmax), prompts in as token ids, sampled ids out,
no text round trip. Per generated token we keep the id, its log-probability and the entropy of
the untempered next-token distribution. One prompt format per chain: the released model's chat
template rendered once (checked equal to `apply_chat_template` for all five chains), so every
checkpoint of a chain gets identical prompt ids. Raw continuation prompts are `<|endoftext|>` plus
the first 96 canonical tokens of a document.
Prompt sets (`data/e21_prompts.jsonl`, `data/e21_prompts_extra.jsonl`): `e0` = the 936 prompts of
`splittok/tasks.py` (letter games, copying, non-Latin scripts, code, ordinary questions); `rl` =
240 held-out prompts of the kind RL trained on (60 each GSM8K test, MATH-500, HumanEval + MBPP,
IFEval); `long` = 60 prompts asking for at least 1,500 words; `raw` = 206 documents (100 English
Wikipedia pages created in November 2026, 6 Chinese, 50 arXiv abstracts of 30 November 2026, 50
chunks of this repository's unpublished Python) and `rawx` = 288 Wikipedia pages in Chinese,
Japanese, Korean, Russian, Arabic, Hindi, German and Spanish (36 each) that did not exist in
December 2024 (page id above that of the first article created on or after 1 March 2025).
Caps: 512 new tokens for `e0` (1,024 in Think formats), 1,536 for `rl` (2,048 in Think formats),
2,048 for `long`, 384 for raw text.
Stage end points (22): all sets at temperature 1, a second seed on half of `e0`, temperature 0.7
and greedy on a third of each set (the 32B stage ends use every second `e0` / `long` prompt).
In-run steps (34): every second prompt at temperature 1 (`long`: every third). Shared ancestors
(the 7B base chain, Think SFT) were also run in the formats of the chains that start from them,
on the lite subset. "Chat prompts" in the figure and in short answer 1 pools `e0`, `rl` and
`long` on that subset (608 prompts).

**Counting.** Native ids = prompt ids + sampled ids; replay ids = `encode(decode(native ids))`
with the chain's tokenizer, asserted to decode to the identical bytes for every rollout. A span
is a maximal stretch between token boundaries shared by both sequences in which the segmentations
differ; the sampled tokens inside spans are the non-canonical tokens. Spans that begin inside the
prompt are boundary spans and are not counted. A generation cut in the middle of a character
loses its incomplete tail; a rollout with invalid UTF-8 before its tail is analysed up to the
first invalid byte and counted under "invalid UTF-8".

**Scored on fixed text (`h`).** For a canonical sequence and position i with canonical token c,
every other ordinary token that is a byte-prefix of the upcoming text starts an alternative path.
A path is followed along the text until its end falls on a canonical token boundary j, and adds
P(path) / P(canonical tokens i..j) to odds_i; h_i = odds_i / (1 + odds_i) is the probability that
the model, about to write exactly this text, starts it with a non-canonical token (assuming the
text after the boundary is equally likely either way). Paths are dropped below 1e-7 of the
canonical mass they have passed, at most the 8 heaviest unresolved paths per position are followed
one token further, and paths are cut after 4 tokens. All branch tokens of a document are scored
in the same forward pass as the document (a 4D attention mask lets each branch token see the
canonical prefix, its ancestors and itself, with the position id it would have), at most 3,000
per pass, checked on every checkpoint against plain forward passes of the explicit sequences
(table at the end). The brief's one-step ratio (mass on non-canonical prefix tokens over mass on
all prefix tokens, B1) is reported beside it.
`h` is computed on the true continuation of the raw documents (256 tokens after the 96-token
prefix; identical text for every checkpoint: 494 documents at stage ends, every second one for
in-run checkpoints), on each checkpoint's own temperature-1 rollouts (first 384 tokens,
canonicalised), and for stage end points on each other's `e0` rollouts (cross matrices).

**Entropy-matched sampling.** For each chain the target is the lowest mean next-token entropy on
the fixed text among its stage end points at temperature 1; each checkpoint's temperature is the
one at which its entropy on a quarter of the documents equals the target (grid 0.30 to 1.60,
interpolated), found in the container before sampling `e0` and raw text on the lite subset.

**Statistics.** 95% percentile-bootstrap intervals over prompts or documents, 2,000 resamples;
differences and ratios between checkpoints are paired over the prompts both have. The yardstick
for an RL change is the size of the changes at non-RL transitions of the same chain and the
seed-to-seed difference on the same checkpoint (in the transition tables).

**Files.** `experiments/e21_ckpts.py` (chains), `e21_prompts.py`, `e21_prompts_extra.py` (prompt
sets), `e21_modal.py` (Modal runner: sampling loop, path scorer), `e21_run.py` (driver),
`e21_lib.py`, `e21_analyze.py`, `e21_stats.py`, `e21_report.py`, `e21_figure.py`,
`e21_summary_text.py` (this prose). Sampled ids, log-probabilities, entropies and per-position
scores: `data/e21_runs/main/<checkpoint>/<task>.npz` (461 MB, not in git; also on the Modal
Volume `split-tokens_individual_sub-e21_out_kill-2026-12-31`). Per-rollout records:
`results/e21_olmo_stages/rollouts_main/`. All statistics: `stats_main.json`. Job log:
`calls_main.jsonl`, `usage_main.jsonl`.

