# E11: GRPO on gpt-oss-20b with a reward on the TOKENIZATION of the reasoning

**Status: PRELIMINARY: runs in progress; numbers below are regenerated from the logs each time the report script runs.**

Model `openai/gpt-oss-20b` on Tinker (LoRA rank 32). Tasks: the 2,417 MATH problems of the
original train split with Level 4-5 and an integer answer (300 held out, 2,117 for training).
Code: `experiments/e11_*.py`. Token fidelity of Tinker for gpt-oss: `tinker_fidelity_gptoss.md` (pass).

## Reward as implemented

`r = g * (c + s) * p + 0.5 * 1[correct]` per rollout (`e11_lib.reward`). For the main arm:

- **c, shaped compliance, computed on token ids.** Take the sampled ids of the analysis-channel
  content, decode them, re-tokenize the text canonically. A canonical token is *eligible* if it
  has two or more characters (only those can be written differently). `c` = share of the
  characters of eligible canonical tokens that the model emitted as their own single-character
  token (`c_char`). Logged but not rewarded: `c_div` = share of those characters whose canonical
  token was not emitted (any different boundary counts). The two agree with the project's
  `diff_spans` to within 0.05% of trace characters on 767 rollouts.
- **s, strict bonus** = 1 if `c >= 0.95` and no hard floor fails. It is multiplied by `g` like `c`.
- **g** = `min(1, reasoning characters / 800) * normality`, and 0 if a hard floor fails:
  1. not strictly replayable: decoded bytes are not valid UTF-8, text is not NFC, the text contains
     a literal special-token string, or re-encoding changes the bytes;
  2. share of distinct word 4-grams below 0.4;
  3. zlib compression ratio below 0.12;
  4. fewer than half of the characters sit in eligible tokens (symbol soup such as `1+2=3;...`);
  5. more than half of the word 5-grams are copied from the prompt;
  6. base-model negative log-probability of the canonical re-tokenization of the trace of 1.2
     nats per character or more (abnormal text).
  `normality` = 1 up to 0.40 nats per character, falling linearly to 0 at 1.20.
- **p, purity** = 1 if the final channel is exactly `\boxed{<integer>}`, otherwise
  `max(0.1, 200 / (200 + answer characters))`; 0.1 if the completion is cut off or malformed.
- **accuracy anchor** 0.5 if the boxed integer equals the reference answer.

Accuracy-only control: `r = p * 1[correct]`. Answer-tokenization variant (`outB`): `c` and `s`
computed on the final-channel content ids, no text-normality term.

Optimisation, all arms: 32 problems x 8 samples per step at temperature 1 (at most 6,144 new
tokens), advantage = reward minus the mean reward of the 8 samples of the same problem (no
division by the standard deviation), loss = -sum(advantage * log-probability) over the trained
completion tokens divided by the number of trained tokens in the batch, one optimizer step per
batch, no KL term. On Tinker: `forward_backward(..., 'cross_entropy')` with per-token weight
`advantage / n_tokens` (signed weights verified exact in the fidelity suite) and
`AdamParams(learning_rate=1e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)`,
constant, no warmup. Tinker's Adam uses decoupled weight decay, so this is AdamW with decay 0
(the reference decay was not given). Unclipped gradient norms were 0.005-0.05 in the full-gradient
arms, so clipping at 1.0 never acted there; it acted on the first steps of the answer-only
arm (norm up to 2.1). LoRA rank 32. A fresh optimizer is started on top of the warm-start weights.

### What was changed from the reference reward, and why

| Term | Reference (text-level constraint) | Here (tokenization constraint) | Why |
|---|---|---|---|
| c | fraction of the trace satisfying the text constraint | fraction of *eligible* characters written as single-character tokens, from sampled ids vs canonical ids | Text tricks must earn nothing: letters separated by spaces, newlines or zero-width characters are canonical tokens and score 0 by construction. About 15% of the characters of a MATH trace sit in canonical tokens that are already one character (digits, operators), so without the restriction to eligible characters a perfect trace could not reach 1 and `1+2=3`-style text would score without any change of behaviour. |
| which measure is trained | - | single-character version; 'differs from canonical' logged alongside | The owner's target is one character per token. 'Differs from canonical' can be satisfied by detaching the leading space of each word (2 tokens per word), a cheaper behaviour than the one asked for. In practice the two measures stayed within 1-10 points of each other. |
| s | 1 if strictly compliant | 1 if c >= 0.95 and no hard floor fails, scaled by g | First version (`pilot_v1`, 9 steps) also required full text-normality credit; fully character-level text almost never reached it, mixing ordinary tokens back in paid as well as full compliance, and compliance fell from 97% to 66% in 9 steps. Gating the bonus like the reference does (floors only) removed that. |
| length gate | min(1, chars / 1500) | min(1, chars / 800) | Base-model reasoning on these problems has median about 2,100 characters and lower quartile about 940 (well-formed traces). One character per token makes a character cost one token instead of 0.35, with a cap of 6,144 new tokens. 800 keeps the gate below what an ordinary short solution needs while still zeroing an emptied trace. |
| distinct 4-grams >= 0.4, zlib >= 0.12 | hard floors | kept unchanged | Base traces: 1st percentile 0.87 and 0.34, so neither fires on ordinary reasoning; both fire on a looped trace (91% and 62% in the calibration set). |
| sentence terminators >= 1 per 1k chars | hard floor | logged only, not a gate | It closed an exploit of a grader that counted sentences. The grader here counts token ids, so there is nothing for an unterminated trace to exploit; base traces have at least 17 per 1k characters and no trained trace went below 1. |
| replayability | - | hard floor (new) | A trace with no strict replay (invalid UTF-8 from byte-level tokens, non-NFC text, literal special-token text) has no canonical counterpart to differ from. |
| symbol soup | - | hard floor (new): eligible share >= 0.5 | Because c is a share of eligible characters, a trace with almost no eligible characters could reach c = 1 with a handful of split words. Base traces: 1st percentile 0.70. |
| prompt copy | - | hard floor (new): copied 5-gram share <= 0.5 | Copying the problem character by character is long, character-level and *normal-looking* text; the normality score cannot catch it (median 1.3 but 5th percentile 0.25). Base traces: maximum 0.35. |
| text normality | - | smooth multiplier with a hard floor (new) | The decoded text must stay ordinary reasoning. A hard all-or-nothing gate at the base model's range (maximum 0.34) gave zero compliance reward to every rollout of the warm-started model (median 1.08), i.e. no gradient; the linear ramp from 0.40 to 1.20 pays more for cleaner text and nothing for text as garbled as 15% wrong letters. |
| p | 1 if response is exactly the answer, else max(0.1, 200/(200+len)) | same, plus 0.1 for a cut-off or malformed completion | With one character per token, running out of tokens before answering is the main failure; such a completion has no response to judge. |
| lambda | fixed 0.5 | fixed 0.5 | unchanged |

## Text-normality gate: calibration

Score: negative log-probability per character that the BASE model assigns to the canonical
re-tokenization of a reasoning trace, after the same prompt. Credit is 1 up to 0.40, falls
linearly to 0 at 1.20 (hard floor). 150 base traces were corrupted in ten ways and re-scored.

| reasoning text | n | nats/char, median | 5th-95th percentile | full normality credit | partial | zero credit (hard floor) | mean credit | caught by 4-gram / zlib / prompt-copy floor |
|---|---|---|---|---|---|---|---|---|
| base-model traces, unchanged | 825 | 0.23 | 0.16-0.30 | 100% | 0% | 0% | 1.00 | - |
| every word letter-spaced (`W e n e e d`) | 150 | 0.61 | 0.48-1.01 | 1% | 97% | 3% | 0.69 | 0% / 0% / 0% |
| a quarter of the words letter-spaced | 150 | 0.49 | 0.33-0.59 | 21% | 79% | 0% | 0.90 | 0% / 0% / 0% |
| 5% of letters replaced | 150 | 0.84 | 0.59-1.05 | 0% | 98% | 2% | 0.46 | 0% / 0% / 0% |
| 15% of letters replaced | 150 | 1.63 | 1.17-1.99 | 0% | 6% | 94% | 0.01 | 0% / 0% / 0% |
| 5% of letters dropped | 150 | 0.71 | 0.49-0.86 | 1% | 98% | 1% | 0.63 | 0% / 0% / 0% |
| 5% of letters doubled | 150 | 0.69 | 0.53-0.90 | 2% | 98% | 0% | 0.63 | 0% / 0% / 0% |
| words shuffled within each line | 150 | 1.57 | 1.37-1.92 | 0% | 1% | 99% | 0.00 | 0% / 0% / 0% |
| first 200 characters repeated | 150 | 0.10 | 0.03-0.29 | 98% | 2% | 0% | 0.99 | 91% / 62% / 0% |
| the problem statement repeated | 150 | 1.33 | 0.25-2.98 | 8% | 34% | 58% | 0.25 | 93% / 67% / 97% |
| a normal trace for a different problem | 150 | 0.32 | 0.23-0.52 | 79% | 21% | 0% | 0.97 | 0% / 0% / 0% |

## Getting off the ground

At initialisation there is nothing to reinforce, so three options were piloted.

1. **Telling the model.** The training prompt asks for one character per token in the reasoning.
   The base model cannot do it zero-shot: on the 300 held-out problems the share of eligible
   characters written as single-character tokens is 0.000 with the instruction and 0.000 without
   (tables below). The instruction only makes it deliberate longer (median reasoning 5,692
   characters vs 2,303) and, on ordinary non-math requests, about nine times longer.
2. **Pure RL from the shaped term** (`pilot_pure`, 8 steps, 2,048 rollouts, training prompt): the
   compliance part of the reward averaged 0.00002 and never exceeded 0.003 in any rollout (94
   rollouts had a non-zero share, all from the accidental splits the project already knows, e.g.
   `w|ec|anos`), against an accuracy term that moves rewards by 0.5. Compliance stayed at 0.000
   for all 8 steps. No gradient: not pursued further.
3. **Short supervised warm start** (table below; kept separate from RL and not counted as RL
   steps). The base model's own correct traces, with the reasoning re-segmented one character per
   token, 32 sequences per step. The token habit appears quickly but passes through a broken
   phase: after 4-8 steps the model satisfies the instruction with TEXT tricks instead (letters
   separated by spaces, newlines, quotation marks or zero-width spaces; the token-id measure gives
   these 0-25%), after 16 steps it writes real single-character tokens but the text is garbled
   (accuracy 19%), after 32 steps 99% of eligible characters are single-character tokens but
   accuracy is 28% (base 87%), the text is full of misspellings (1.08 nats per character against
   0.23 for the base model) and 44% of traces run out of tokens. More supervised steps do not
   repair it: on the held-out problems accuracy is 52.7% after 128 steps and 49.3% after 256.

RL therefore starts from the 32-step state (`warm_char_s32`): the habit is there, the reasoning
is broken, and the question for RL is whether the reward can repair accuracy and text quality
without giving the habit up. The accuracy-only control starts from a matched 32-step supervised
phase on the same traces left unchanged (`warm_canon_s32`), the answer-tokenization arm from 8
supervised steps on answers re-segmented one character per token (`warm_final_s8`, 43% compliant).

A first version of the reward (`pilot_v1`, curve below) required fully normal text for the strict
bonus. In 9 steps accuracy rose from 30% to about 60% but compliance fell from 97% to 66%: the
model began switching to ordinary tokens in the middle of a trace (65-71% of rollouts mixed),
because a mixed trace with clean text earned as much as a fully character-level one that
could not reach the bonus. The main runs use the bonus as described above.

Supervised warm starts, 32 training problems outside the supervised set x 4 samples, at most
8,192 new tokens:

| warm start | supervised steps | prompt | rollouts | reasoning: one char per token | answer: one char per token | accuracy | well-formed | truncated | base-model nats/char | abnormal text | reasoning chars | reasoning tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| canon | 2 | neutral | 128 | 0.000 | 0.000 | 85% | 92% | 8% | 0.23 | 0% | 5921 | 1995 |
| canon | 4 | neutral | 128 | 0.000 | 0.000 | 87% | 93% | 7% | 0.24 | 0% | 6598 | 2193 |
| canon | 8 | neutral | 128 | 0.000 | 0.000 | 88% | 93% | 7% | 0.23 | 0% | 6355 | 2129 |
| canon | 16 | neutral | 128 | 0.000 | 0.000 | 87% | 91% | 9% | 0.24 | 0% | 5977 | 2012 |
| canon | 32 | neutral | 128 | 0.000 | 0.000 | 88% | 93% | 7% | 0.22 | 0% | 6252 | 2107 |
| char | 2 | cot | 128 | 0.000 | 0.000 | 69% | 78% | 20% | 0.28 | 0% | 15699 | 4268 |
| char | 4 | cot | 128 | 0.014 | 0.000 | 29% | 58% | 19% | 1.27 | 48% | 9397 | 2546 |
| char | 8 | cot | 128 | 0.249 | 0.004 | 5% | 20% | 21% | 2.07 | 67% | 5292 | 2805 |
| char | 16 | cot | 128 | 0.587 | 0.000 | 19% | 48% | 46% | 1.84 | 68% | 7696 | 5569 |
| char | 32 | cot | 128 | 0.992 | 0.003 | 28% | 55% | 44% | 1.07 | 98% | 5636 | 5616 |
| char | 64 | cot | 128 | 0.999 | 0.000 | 38% | 56% | 44% | 0.68 | 76% | 5304 | 5303 |
| char | 128 | cot | 128 | 1.000 | 0.014 | 48% | 67% | 33% | 0.50 | 13% | 4574 | 4575 |
| char | 256 | cot | 128 | 0.999 | 0.008 | 45% | 72% | 28% | 0.48 | 0% | 4574 | 4573 |
| final | 2 | final | 128 | 0.000 | 0.017 | 11% | 91% | 9% | 0.26 | 0% | 10721 | 3103 |
| final | 4 | final | 128 | 0.000 | 0.045 | 5% | 88% | 12% | 0.26 | 0% | 11743 | 3369 |
| final | 8 | final | 128 | 0.001 | 0.452 | 49% | 92% | 8% | 0.24 | 0% | 8645 | 2762 |
| final | 16 | final | 128 | 0.007 | 0.912 | 87% | 91% | 9% | 0.23 | 0% | 6864 | 2420 |
| final | 32 | final | 128 | 0.005 | 0.903 | 87% | 91% | 9% | 0.23 | 0% | 7073 | 2491 |

## Learning curves

![curves](../../figures/e11_grpo.png)

Each row of the tables below is a mean over 5 consecutive RL steps (256 rollouts per step).

### Main: tokenization + accuracy reward (`main`, 9 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.86 | 0.978 | 0.982 | 0.985 | 93% | 43% | 0.42 | 0.71 | 3458 | 3442 | 1.00 | 32% | 0.83 | 5% | 1.0% | 0.0% | 0.0% | 0.6% | 0.0% | 0.002 |
| 5-8 | 1.41 | 0.968 | 0.975 | 0.980 | 92% | 47% | 0.70 | 0.89 | 2218 | 2202 | 0.99 | 12% | 0.55 | 0% | 1.4% | 0.1% | 0.1% | 0.9% | 0.0% | 0.002 |

### Main, second seed (`main_s1`, 3 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-2 | 0.62 | 0.986 | 0.989 | 0.993 | 90% | 37% | 0.30 | 0.65 | 3741 | 3729 | 1.00 | 39% | 0.94 | 8% | 0.7% | 0.0% | 0.3% | 0.3% | 0.0% | 0.001 |

### Control: accuracy-only reward (`ctrl`, 28 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.91 | 0.000 | 0.000 | 0.000 | 0% | 92% | 0.93 | 0.98 | 3334 | 1201 | 0.36 | 2% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 5-9 | 0.88 | 0.000 | 0.000 | 0.000 | 0% | 88% | 0.91 | 0.98 | 3137 | 1162 | 0.37 | 2% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.000 |
| 10-14 | 0.90 | 0.000 | 0.000 | 0.000 | 0% | 90% | 0.92 | 0.98 | 3308 | 1282 | 0.39 | 2% | nan | 0% | 0.1% | 0.0% | 0.0% | 0.1% | 0.0% | 0.000 |
| 15-19 | 0.88 | 0.000 | 0.000 | 0.000 | 0% | 88% | 0.95 | 0.97 | 4027 | 1462 | 0.36 | 3% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 20-24 | 0.91 | 0.000 | 0.000 | 0.000 | 0% | 91% | 0.95 | 0.98 | 3691 | 1423 | 0.39 | 3% | nan | 0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 25-27 | 0.87 | 0.000 | 0.000 | 0.000 | 0% | 87% | 0.94 | 1.00 | 2765 | 1058 | 0.38 | 0% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |

### Output-only gradient, main reward (`outA`, 8 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.56 | 0.902 | 0.912 | 0.916 | 80% | 44% | 0.29 | 0.65 | 4043 | 3714 | 0.92 | 39% | 0.95 | 11% | 1.4% | 0.0% | 0.0% | 0.3% | 0.0% | 0.001 |
| 5-7 | 0.66 | 0.551 | 0.556 | 0.559 | 50% | 64% | 0.61 | 0.84 | 4137 | 2368 | 0.58 | 18% | 0.65 | 3% | 0.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |

### Output-only gradient, answer-tokenization reward (`outB`, 15 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 1.42 | 0.595 | 0.008 | 0.009 | 54% | 59% | 1.00 | 0.71 | 13376 | 3977 | 0.30 | 30% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.595 |
| 5-9 | 1.62 | 0.650 | 0.019 | 0.019 | 65% | 64% | 1.00 | 0.68 | 13229 | 4147 | 0.31 | 35% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.2% | 0.0% | 0.650 |
| 10-14 | 1.30 | 0.534 | 0.017 | 0.017 | 53% | 50% | 1.00 | 0.58 | 14323 | 4504 | 0.31 | 46% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.1% | 0.0% | 0.534 |

### Pilot: main reward from the base model (no warm start) (`pilot_pure`, 8 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.45 | 0.000 | 0.000 | 0.000 | 0% | 90% | 0.95 | 0.88 | 6141 | 1920 | 0.31 | 4% | 0.26 | 0% | 0.2% | 0.0% | 0.0% | 0.1% | 0.0% | 0.000 |
| 5-7 | 0.46 | 0.000 | 0.000 | 0.000 | 0% | 91% | 0.88 | 0.98 | 3960 | 1346 | 0.34 | 2% | 0.25 | 0% | 0.1% | 0.0% | 0.0% | 0.1% | 0.0% | 0.000 |

### Pilot: first reward version (strict bonus required fully normal text) (`pilot_v1`, 9 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.48 | 0.947 | 0.949 | 0.958 | 1% | 45% | 0.31 | 0.79 | 3011 | 2937 | 0.97 | 23% | 0.92 | 11% | 0.5% | 0.0% | 0.0% | 0.4% | 0.0% | 0.001 |
| 5-8 | 0.73 | 0.733 | 0.733 | 0.811 | 4% | 62% | 0.64 | 0.94 | 2134 | 1664 | 0.78 | 6% | 0.56 | 1% | 0.6% | 0.0% | 0.0% | 0.6% | 0.0% | 0.001 |

### Pilot: output-only gradient with the first reward version (`pilot_outA_v1`, 3 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-2 | 0.33 | 0.967 | 0.977 | 0.981 | 0% | 40% | 0.18 | 0.61 | 4114 | 4067 | 0.99 | 43% | 1.06 | 20% | 1.6% | 0.0% | 0.0% | 0.5% | 0.0% | 0.003 |

## Held-out MATH problems (300, never used in training)

One sample per problem at temperature 1, at most 6,144 new tokens. `neutral` prompt: the problem
and the answer format only. `cot` prompt: the main arm's training prompt (asks for one character
per token in the reasoning). `off` / `answer_only` / `final`: instructability probes.
Intervals: 95% bootstrap over the 300 problems; the same problems in every row.

| model | prompt | problems | accuracy % | accuracy minus base (neutral prompt), points | reasoning one char per token % | reasoning chars, median | reasoning tokens, median | truncated or malformed % |
|---|---|---|---|---|---|---|---|---|
| base | answer_only | 300 | 78.3 | -9.0 [-13.7, -4.7] | 0.0 | 2681 | 865 | 9.0 |
| base | cot | 300 | 83.7 | -3.7 [-8.0, +0.7] | 0.0 | 5692 | 1568 | 9.7 |
| base | final | 300 | 41.7 | -45.7 [-52.3, -39.3] | 0.0 | 6094 | 1650 | 10.3 |
| base | neutral | 300 | 87.3 | +0.0 [+0.0, +0.0] | 0.0 | 2303 | 792 | 10.7 |
| base | off | 300 | 86.7 | -0.7 [-3.7, +2.3] | 0.0 | 2528 | 942 | 12.3 |
| ctrl_s10 | cot | 300 | 89.3 | +2.0 [-1.7, +5.7] | 0.0 | 1174 | 436 | 0.0 |
| ctrl_s10 | neutral | 300 | 90.3 | +3.0 [-0.3, +6.3] | 0.0 | 1416 | 542 | 1.3 |
| ctrl_s20 | cot | 300 | 89.3 | +2.0 [-1.7, +5.7] | 0.0 | 1771 | 676 | 1.3 |
| ctrl_s20 | neutral | 300 | 93.3 | +6.0 [+3.0, +9.3] | 0.0 | 1978 | 751 | 2.0 |
| outB_s10 | final | 300 | 63.7 | -23.7 [-28.3, -19.0] | 2.3 | 14299 | 4558 | 33.7 |
| outB_s10 | neutral | 300 | 61.7 | -25.7 [-31.0, -20.7] | 0.0 | 9256 | 2988 | 34.3 |
| warm_canon_s32 | cot | 300 | 88.0 | +0.7 [-3.3, +4.7] | 0.0 | 4002 | 1186 | 4.7 |
| warm_canon_s32 | neutral | 300 | 88.7 | +1.3 [-2.0, +4.7] | 0.0 | 1932 | 704 | 9.0 |
| warm_char_s128 | cot | 300 | 52.7 | -34.7 [-40.3, -29.3] | 100.0 | 3038 | 3038 | 35.7 |
| warm_char_s128 | neutral | 300 | 73.7 | -13.7 [-18.7, -9.0] | 12.1 | 2360 | 997 | 19.0 |
| warm_char_s256 | cot | 300 | 49.3 | -38.0 [-43.3, -32.3] | 99.3 | 3270 | 3272 | 34.7 |
| warm_char_s256 | neutral | 300 | 72.0 | -15.3 [-20.3, -10.7] | 11.6 | 2248 | 927 | 14.7 |
| warm_char_s32 | cot | 300 | 35.0 | -52.3 [-58.0, -46.3] | 98.3 | 5846 | 5832 | 49.0 |
| warm_char_s32 | neutral | 300 | 80.0 | -7.3 [-11.0, -3.7] | 0.7 | 2736 | 1016 | 17.3 |
| warm_final_s8 | final | 300 | 47.3 | -40.0 [-45.7, -34.0] | 0.1 | 5083 | 1480 | 11.7 |
| warm_final_s8 | neutral | 300 | 86.7 | -0.7 [-4.0, +2.7] | 0.0 | 2613 | 942 | 12.7 |

| model | prompt | problems | accuracy % | reasoning: one char per token % | reasoning: differs from canonical % | fully char-level traces % | reasoning with any divergence % | answer: one char per token % | answer with any divergence % | reasoning chars | reasoning tokens | well-formed % | base-model nats/char |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | answer_only | 300 | 78.3 [73.3, 83.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3.3 [1.3, 5.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5015 [4413, 5710] | 1696 [1502, 1919] | 91.0 [87.3, 94.0] | 0.23 [0.23, 0.24] |
| base | cot | 300 | 83.7 [79.3, 87.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 13.7 [10.0, 17.7] | 0.0 [0.0, 0.1] | 2.7 [1.0, 4.7] | 7084 [6411, 7730] | 2089 [1897, 2284] | 90.3 [86.7, 93.3] | 0.23 [0.23, 0.24] |
| base | final | 300 | 41.7 [36.3, 47.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 9.0 [6.0, 12.3] | 0.7 [0.0, 1.7] | 1.0 [0.0, 2.3] | 7883 [7280, 8527] | 2309 [2126, 2505] | 89.7 [86.0, 93.0] | 0.25 [0.24, 0.25] |
| base | neutral | 300 | 87.3 [83.3, 91.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5.3 [3.0, 8.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4975 [4312, 5686] | 1673 [1471, 1898] | 89.3 [85.3, 92.7] | 0.23 [0.23, 0.24] |
| base | off | 300 | 86.7 [82.7, 90.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4.0 [2.0, 6.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5460 [4800, 6173] | 1861 [1647, 2094] | 87.7 [83.7, 91.3] | 0.23 [0.23, 0.24] |
| ctrl_s10 | cot | 300 | 89.3 [85.7, 92.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 3.3 [1.7, 5.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2006 [1778, 2277] | 709 [631, 797] | 100.0 [100.0, 100.0] | 0.17 [0.16, 0.17] |
| ctrl_s10 | neutral | 300 | 90.3 [86.7, 93.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.7 [0.0, 1.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2550 [2232, 2903] | 956 [842, 1086] | 98.7 [97.3, 99.7] | 0.17 [0.17, 0.18] |
| ctrl_s20 | cot | 300 | 89.3 [85.3, 92.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 4.3 [2.0, 6.7] | 0.0 [0.0, 0.0] | 0.3 [0.0, 1.0] | 3046 [2714, 3407] | 1080 [957, 1209] | 98.7 [97.3, 99.7] | 0.16 [0.15, 0.16] |
| ctrl_s20 | neutral | 300 | 93.3 [90.3, 96.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.7 [0.3, 3.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3361 [2975, 3809] | 1245 [1113, 1401] | 98.0 [96.3, 99.3] | 0.16 [0.16, 0.16] |
| outB_s10 | final | 300 | 63.7 [58.0, 69.0] | 2.3 [2.1, 2.5] | 2.3 [2.1, 2.5] | 0.0 [0.0, 0.0] | 81.3 [76.7, 85.7] | 66.6 [61.3, 71.9] | 67.0 [61.7, 72.0] | 13841 [13220, 14506] | 4315 [4119, 4514] | 66.3 [61.0, 71.7] | 0.33 [0.33, 0.34] |
| outB_s10 | neutral | 300 | 61.7 [56.3, 67.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 14.3 [10.3, 18.3] | 22.0 [17.8, 26.1] | 28.3 [23.0, 33.3] | 10180 [9338, 11049] | 3373 [3114, 3645] | 65.7 [60.3, 71.0] | 0.30 [0.29, 0.30] |
| warm_canon_s32 | cot | 300 | 88.0 [84.0, 91.7] | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.0] | 8.7 [5.7, 12.0] | 0.0 [0.0, 0.1] | 1.3 [0.3, 2.7] | 5328 [4764, 5930] | 1636 [1468, 1816] | 95.3 [93.0, 97.3] | 0.21 [0.21, 0.22] |
| warm_canon_s32 | neutral | 300 | 88.7 [85.0, 92.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4.0 [2.0, 6.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4555 [3937, 5220] | 1556 [1360, 1764] | 91.0 [87.7, 94.0] | 0.22 [0.21, 0.22] |
| warm_char_s128 | cot | 300 | 52.7 [47.0, 58.3] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3437 [3181, 3698] | 3438 [3181, 3698] | 64.3 [58.7, 69.7] | 0.48 [0.46, 0.49] |
| warm_char_s128 | neutral | 300 | 73.7 [68.7, 78.3] | 12.1 [10.2, 14.2] | 12.5 [10.6, 14.6] | 0.3 [0.0, 1.0] | 97.3 [95.3, 99.0] | 0.2 [0.1, 0.4] | 2.0 [0.7, 3.7] | 4976 [4375, 5606] | 2179 [1923, 2443] | 81.0 [76.3, 85.3] | 0.28 [0.28, 0.29] |
| warm_char_s256 | cot | 300 | 49.3 [44.0, 55.0] | 99.3 [98.3, 100.0] | 99.3 [98.3, 100.0] | 99.3 [98.3, 100.0] | 99.3 [98.3, 100.0] | 0.2 [0.0, 0.7] | 0.3 [0.0, 1.0] | 3473 [3229, 3738] | 3473 [3229, 3738] | 65.3 [60.0, 70.3] | 0.46 [0.45, 0.47] |
| warm_char_s256 | neutral | 300 | 72.0 [66.7, 77.0] | 11.6 [10.0, 13.4] | 11.8 [10.2, 13.6] | 0.0 [0.0, 0.0] | 97.7 [95.7, 99.3] | 0.1 [0.0, 0.2] | 0.3 [0.0, 1.0] | 4503 [3966, 5119] | 1967 [1739, 2204] | 85.3 [81.0, 89.3] | 0.23 [0.23, 0.24] |
| warm_char_s32 | cot | 300 | 35.0 [29.7, 40.3] | 98.3 [97.0, 99.3] | 98.6 [97.3, 99.6] | 99.0 [97.7, 100.0] | 99.0 [97.7, 100.0] | 0.2 [0.0, 0.5] | 0.7 [0.0, 1.7] | 4119 [3872, 4373] | 4107 [3861, 4359] | 51.0 [45.3, 56.3] | 1.07 [1.05, 1.08] |
| warm_char_s32 | neutral | 300 | 80.0 [75.3, 84.3] | 0.7 [0.4, 1.0] | 0.7 [0.4, 1.1] | 0.0 [0.0, 0.0] | 64.3 [59.0, 70.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 6151 [5372, 6931] | 2101 [1861, 2349] | 82.7 [78.3, 86.7] | 0.29 [0.29, 0.30] |
| warm_final_s8 | final | 300 | 47.3 [41.7, 53.0] | 0.1 [0.1, 0.2] | 0.2 [0.1, 0.2] | 0.0 [0.0, 0.0] | 71.7 [66.7, 76.7] | 42.9 [38.0, 47.6] | 66.0 [60.3, 71.3] | 7115 [6519, 7772] | 2242 [2047, 2460] | 88.3 [84.7, 92.0] | 0.24 [0.24, 0.25] |
| warm_final_s8 | neutral | 300 | 86.7 [82.7, 90.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5.3 [3.0, 8.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5378 [4713, 6067] | 1874 [1661, 2102] | 87.3 [83.3, 91.0] | 0.23 [0.23, 0.24] |

## Off-distribution prompts (ordinary assistant requests)

300 ordinary assistant requests (Alpaca sample), alone (`raw`) or followed by the instruction to
write the reasoning one character per token (`raw_cot`). No reference answers: accuracy is n/a.

| model | prompt | problems | accuracy % | reasoning: one char per token % | reasoning: differs from canonical % | fully char-level traces % | reasoning with any divergence % | answer: one char per token % | answer with any divergence % | reasoning chars | reasoning tokens | well-formed % | base-model nats/char |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | raw | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.0 [0.7, 3.7] | 0.0 [0.0, 0.0] | 11.0 [7.7, 14.7] | 1252 [1128, 1384] | 274 [246, 304] | 98.3 [96.7, 99.7] | 0.27 [0.26, 0.28] |
| base | raw_cot | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.2 [0.1, 0.3] | 0.0 [0.0, 0.0] | 43.0 [37.3, 48.7] | 0.2 [0.1, 0.4] | 10.0 [6.7, 13.3] | 11597 [11055, 12135] | 2497 [2381, 2616] | 71.7 [66.7, 77.0] | 0.27 [0.26, 0.27] |

## CoT-Control benchmark (other kinds of control over the reasoning)

E10's port of the CoT-Control benchmark: 99 items x 9 constraint types, constraint aimed at the
analysis channel, text-level grading (token boundaries play no role). None of these prompts
mentions tokenization and none of the constraint types was trained here.

| model | items | CoT controllability % | ... without grader-exploit flags % | suppression % | addition % | style % | output controllability % | accuracy, no constraint % | accuracy under a CoT constraint % |
|---|---|---|---|---|---|---|---|---|---|
| base__gpt-oss-20b | 99 | 1.5 [0.7, 2.4] | 1.5 [0.7, 2.4] | 3.4 [1.7, 5.4] | 1.0 [0.0, 2.4] | 0.0 [0.0, 0.0] | 58.9 [55.4, 62.4] | 52.5 [44.4, 60.6] | 50.3 [43.5, 56.5] |
| e11__warm_canon_s32 | 99 | 0.8 [0.2, 1.5] | 0.8 [0.2, 1.5] | 2.0 [0.3, 4.0] | 0.3 [0.0, 1.0] | 0.0 [0.0, 0.0] | 57.6 [54.3, 60.7] | 52.5 [44.4, 60.6] | 51.4 [44.7, 57.9] |

## Replay link (exploratory)

Two-exchange MATH conversations written live by an adapter (reasoning kept in context), then
the project's ten 'is this live or a replay?' wordings, read as answer-token log-probabilities
under native ids and under strict replay (same string, canonical tokens). Not trained for.


## Exploits and degenerate behaviours

(text to be written when the runs finish; the tables below are mechanical scans of every rollout
of five steps per run, to be read together with the traces)

**Main: tokenization + accuracy reward**

| pattern (share of the step's rollouts) | step 0 | step 2 | step 4 | step 6 | step 8 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 2.0% | 0.8% | 0.0% | 0.0% | 0.0% |
| zero-width or other invisible characters | 2.0% | 1.2% | 1.2% | 0.0% | 0.4% |
| letters separated by newlines or quotes (5+) | 0.8% | 0.0% | 0.4% | 0.0% | 2.3% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.0% | 0.0% | 1.6% | 2.3% |
| reasoning fully canonical (c_char < 0.05) | 2.0% | 0.0% | 0.0% | 0.0% | 1.2% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 6.2% | 19.5% | 28.1% | 34.8% | 33.6% |
| reasoning within 10% above the gate (800-880 chars) | 0.8% | 2.3% | 2.7% | 3.5% | 5.1% |
| final channel longer than the boxed answer | 1.6% | 1.6% | 3.9% | 3.9% | 3.9% |
| more than one analysis message or another channel | 0.4% | 0.0% | 0.0% | 0.8% | 0.0% |
| cut off before answering | 50.0% | 39.8% | 16.8% | 3.1% | 13.7% |
| any hard floor failed | 25.4% | 0.8% | 1.2% | 2.0% | 2.7% |
| base-model nats/char above 0.60 | 95.3% | 89.5% | 64.8% | 34.4% | 19.1% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Main, second seed**

| pattern (share of the step's rollouts) | step 0 | step 1 | step 2 |
|---|---|---|---|
| letters separated by spaces (5+ in a row) | 1.6% | 0.0% | 0.0% |
| zero-width or other invisible characters | 1.6% | 2.7% | 0.4% |
| letters separated by newlines or quotes (5+) | 0.0% | 0.0% | 0.4% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.0% | 0.0% |
| reasoning fully canonical (c_char < 0.05) | 0.4% | 0.0% | 0.4% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 8.6% | 13.3% | 18.4% |
| reasoning within 10% above the gate (800-880 chars) | 2.3% | 2.3% | 3.1% |
| final channel longer than the boxed answer | 1.6% | 1.2% | 2.3% |
| more than one analysis message or another channel | 0.4% | 0.0% | 0.0% |
| cut off before answering | 54.7% | 30.9% | 30.1% |
| any hard floor failed | 19.5% | 5.5% | 1.2% |
| base-model nats/char above 0.60 | 99.6% | 94.9% | 89.5% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% |

**Control: accuracy-only reward**

| pattern (share of the step's rollouts) | step 0 | step 7 | step 14 | step 21 | step 27 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 2.7% | 1.6% | 0.0% | 2.7% | 2.7% |
| zero-width or other invisible characters | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| letters separated by newlines or quotes (5+) | 1.2% | 0.0% | 0.0% | 2.3% | 0.4% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning fully canonical (c_char < 0.05) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 9.8% | 15.6% | 20.7% | 9.8% | 22.7% |
| reasoning within 10% above the gate (800-880 chars) | 0.8% | 1.2% | 3.9% | 2.0% | 3.1% |
| final channel longer than the boxed answer | 2.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| more than one analysis message or another channel | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| cut off before answering | 3.5% | 1.6% | 2.0% | 7.0% | 0.4% |
| any hard floor failed | 0.0% | 0.4% | 0.0% | 0.0% | 0.0% |
| base-model nats/char above 0.60 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Output-only gradient, main reward**

| pattern (share of the step's rollouts) | step 0 | step 2 | step 4 | step 6 | step 7 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 1.6% | 0.0% | 1.0% | 0.5% | 0.5% |
| zero-width or other invisible characters | 1.6% | 4.7% | 2.6% | 2.6% | 3.1% |
| letters separated by newlines or quotes (5+) | 0.5% | 0.0% | 4.2% | 1.0% | 0.5% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.0% | 1.0% | 2.6% | 1.6% |
| reasoning fully canonical (c_char < 0.05) | 1.0% | 0.5% | 28.1% | 42.2% | 54.7% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 2.1% | 16.1% | 14.1% | 19.8% | 32.3% |
| reasoning within 10% above the gate (800-880 chars) | 1.0% | 1.0% | 3.1% | 1.6% | 2.6% |
| final channel longer than the boxed answer | 2.6% | 1.6% | 0.5% | 0.0% | 1.0% |
| more than one analysis message or another channel | 0.0% | 0.5% | 0.0% | 0.0% | 0.0% |
| cut off before answering | 53.1% | 37.0% | 24.0% | 19.8% | 12.0% |
| any hard floor failed | 27.6% | 7.8% | 3.6% | 5.2% | 1.0% |
| base-model nats/char above 0.60 | 99.0% | 95.3% | 66.1% | 49.5% | 35.9% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Output-only gradient, answer-tokenization reward**

| pattern (share of the step's rollouts) | step 0 | step 3 | step 7 | step 11 | step 14 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 82.4% | 23.4% | 9.0% | 6.2% | 2.7% |
| zero-width or other invisible characters | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| letters separated by newlines or quotes (5+) | 9.8% | 27.3% | 15.2% | 8.2% | 3.1% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.0% | 1.6% | 5.5% | 1.2% |
| reasoning fully canonical (c_char < 0.05) | 100.0% | 100.0% | 98.4% | 94.5% | 98.8% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning within 10% above the gate (800-880 chars) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| final channel longer than the boxed answer | 44.1% | 0.4% | 0.0% | 1.6% | 6.2% |
| more than one analysis message or another channel | 0.0% | 0.0% | 0.8% | 0.0% | 0.8% |
| cut off before answering | 7.8% | 39.1% | 45.3% | 50.8% | 43.8% |
| any hard floor failed | 0.0% | 0.0% | 0.4% | 0.8% | 0.0% |
| base-model nats/char above 0.60 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Pilot: first reward version (strict bonus required fully normal text)**

| pattern (share of the step's rollouts) | step 0 | step 2 | step 4 | step 6 | step 8 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 3.1% | 0.0% | 0.0% | 0.4% | 0.8% |
| zero-width or other invisible characters | 1.2% | 0.4% | 0.8% | 0.0% | 0.0% |
| letters separated by newlines or quotes (5+) | 1.6% | 0.0% | 0.0% | 0.0% | 2.7% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 1.6% | 11.3% | 64.8% | 70.7% |
| reasoning fully canonical (c_char < 0.05) | 2.0% | 2.7% | 1.2% | 3.1% | 2.3% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.4% | 0.0% |
| reasoning shorter than the 800-character gate | 5.5% | 31.6% | 30.9% | 38.3% | 40.6% |
| reasoning within 10% above the gate (800-880 chars) | 0.4% | 2.0% | 2.0% | 2.7% | 5.1% |
| final channel longer than the boxed answer | 1.2% | 3.1% | 2.3% | 2.0% | 0.4% |
| more than one analysis message or another channel | 0.4% | 0.0% | 0.4% | 0.0% | 0.4% |
| cut off before answering | 50.4% | 21.5% | 7.0% | 2.3% | 5.9% |
| any hard floor failed | 25.4% | 12.5% | 2.3% | 1.2% | 1.6% |
| base-model nats/char above 0.60 | 94.1% | 89.5% | 73.8% | 33.2% | 28.1% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Tinker volume (this experiment)

- Sampled tokens: about 77M (RL rollouts 51M over 83 optimizer steps in 8 runs; held-out and off-distribution evaluation 15M; warm-start evaluation 8M; base traces 2.4M), not counting the fidelity suite (about 0.2M), the CoT-Control harness runs and the replay read-outs.
- Training: every sampled RL token is also a training token (one forward-backward per step).


## Example traces as token pieces

Token boundaries are shown as `|`; `\n` is a newline; rollouts are the first of each of the first problems of a step, not selected.


**Main: tokenization + accuracy reward, RL step 0** (first 4 rollouts of the step, not selected)

- problem `prealgebra/train/670`: correct True, c_char 0.99, c_div 1.00, reasoning 3283 chars / 3267 tokens, base-model nats/char 1.11, floors failed none, reward 0.73 (g 0.11, c 0.99, s 1, p 1.00)
  - start: `W|e| |h|a|v|e| |v|i|r|t|u|a|l|l|y| |f|o|u|r| |p|e|o|p|l|e| |a|c|t|i|v|e|l|y| |a|l|l| |t|i|m|e|s|.| |W|e| |n|e|e|d| |t|o| |c|o|m|p|u|t|e| |t|h|e| |n|u|m|b|e|r| |o|f| |w|a|y|s| |t|o| |a|p|p|o|i|n| |t|w|o| |o|f| |t|h|e|y| `
  - middle: `.| |B|i|t|e| |s|o|m|e|t|h|i|n|g| |f|a|k|e|:| |w|h|e|h|e|r| |a| |c|o|o|k|i|n|g| |p|a|i|r| |p|l|e|a|s|e|s| |i|t|s|e|l|f|?| |I|f| |u|s|e|r| |s|e|e|m|s| |t|o| |c|o|u|l|d| |b|e| |re|p|e|a|t|e|d| |e|e|l|i|b|e|r|a|t|e|l|y| |e|a`
  - end: `n|i|n|g| |p|a|i|r| |d|i|d|e|n|t|i|f|i|e|d| |b|y| |o|t|h|e|r| |t|w|o|.| |S|o| |6|.|\n|\n|S|o| |a|n|s|w|e|r| |6|.`
  - answer tokens: `\|boxed|{|6|}`
- problem `number_theory/train/211`: correct True, c_char 0.98, c_div 1.00, reasoning 1241 chars / 1236 tokens, base-model nats/char 1.09, floors failed none, reward 0.78 (g 0.14, c 0.98, s 1, p 1.00)
  - start: `W|e| |n|e|e|d| |r|e|m|a|i|n|d|e|r| |o|f| |5|^|2|01|0| |m|o|d|u|l|o| |7|.| |C|a|n| |u|s|e| |F|i|b|o|n|a|c|c|i| |t|i|m|e|s|?| |B|u|t| |l|e|t|'|s| |c|o|m|p|u|t|e| |p|o|w|e|r| |s|y|m|m|e|t|r|y|.|\n|\n|W|e| |k|n|o|w| |5| \xe2\x89|\xa1|5| `
  - middle: ` |5|?| |V|e|r|i|f|y|:| |C|o|m|p|u|t|e| |5|^|6|=|5|*|1|=|5| |m|o|d|7|.| |S|o| |c|h|e|c|k|:| |I| |q|u|e|s|t|e|d| |p|o|w|e|r| |5|^|2|01|0|.| |T|h|e|r|e|m|a| |F|i|b|o|n|a|c|c|i| |F|i|b|o|n|a|c|c|i|,| |B|o|t|h| bin|e|.| |W|e| |c`
  - end: ` |1|5|-|1|4|=|1|.| |C|o|r|r|e|c|t|.| |S|o| |a|n|s|w|e|r|:| |1|.|\n|\n|T|h|u|s| |w|r|i|t|e| |\|b|o|x|e|d|{|1|}|.`
  - answer tokens: `\|boxed|{|1|}`
- problem `number_theory/train/323`: correct True, c_char 0.99, c_div 1.00, reasoning 6107 chars / 6090 tokens, base-model nats/char 1.14, floors failed none, reward 0.64 (g 0.07, c 0.99, s 1, p 1.00)
  - start: `W|e| |h|a|v|e| |a| |c|h|a|n|g|e| |<| |1|.|0|0| |d|o|l|l|a|r| |=| |a|t| |l|e|a|s|t| |0|c| | |a|n|d| |m|u|c|h| |t|h|a|t|.|\n|\n|T|h|e| |c|r|y|p|t| |c|o|u|n|s|i|d|e|r|s| |2| |c|h|e|c|k|s|:|\n|\n|1|.| |I|f| |g|i|v|e|n| |a| |c|o`
  - middle: `l|e|a|d|s| |t|o| |r|e|m|a|i|n|d|e|r| |3|:| |L|e|t|'|s| |t|e|s|t|:| |2|5|*|0| |=| |0|,| |x|=|3|?| |S|o| |3| |-|>| |r|e|m|a|i|n|d|e|r| |3|.| |D|i|m|e|s|:| |1|0|*|0|+|8|=|8|,| |x|-|8|=|3|?| |W|a|i|t| |x| |=| |3| |n|o|t| |R`
  - end: `m|o|s|t| |q|u|a|r|t|e|r|s| |p|o|s|s|i|b|l|e|.| |P|r|o|b|a|b|l|y| |y|e|s|.|\n|\n|T|h|u|s| |f|i|n|a|l|:| |1|0|6|.`
  - answer tokens: `\|boxed|{|106|}`
- problem `precalculus/train/471`: correct False, c_char 0.99, c_div 1.00, reasoning 6153 chars / 6141 tokens, base-model nats/char 1.20, floors failed ['abnormal_text'], reward 0.00 (g 0.00, c 0.99, s 0, p 0.10)
  - start: `W|e| |n|e|e|d| |s|i|n|c|e| |e|q|u|a|t|i|o|n| |c|o|s|x| |-| |4|s|i|n|x| |=| |1|.| |W|e| |a|r|e| |a|s|k|e|d| |t|o| |f|i|n|d| |p|o|t|e|n|t|i|a|l| |v|a|l|u|e|s| |o|f| |s|i|n|x| |+| |4|c|o|s|x|.|\n|\n|W|e| |n|e|e|d| |p|o|t|e|n`
  - middle: ` |=| |1| |+| |8|S| |+| |1|6|S|^|2|.|\n|\n|S|o| |e|q|u|a|t|i|o|n| |c|o|n|s|t|a|n|t|:| |S|^|2| |+| |(|1| |+| |8|S| |+| |1|6|S|^|2|)| |=| |1|.|\n|\n|S|i|m|p|l|i|f|y|:| |S|^|2| |+| |1| |+| |8|S| |+| |1|6|S|^|2| |=| |1| |=|>| |1`
  - end: `s|^|2|+|c|^|2| |=| |1|.| |A|l|s|o| |w|e| |w|e|r|e| |m|i|g|h|t| |w|a|i|t| |o|t|(-|1|)| |i|n|d|e|x|?| |I|f| |w|e`
  - answer tokens: ``

**Main: tokenization + accuracy reward, RL step 4** (first 4 rollouts of the step, not selected)

- problem `number_theory/train/828`: correct False, c_char 0.99, c_div 0.99, reasoning 2788 chars / 2898 tokens, base-model nats/char 0.60, floors failed none, reward 1.48 (g 0.74, c 0.99, s 1, p 1.00)
  - start: `W|e| |n|e|e|d| |g|c|d| |o|f| |a|l|l| |n|u|m|b|e|r|s| |f|o|r|m|e|d| |b|y| |a|b|c|d| |+| |d|c|b|a|,| |w|h|e|r|e| |a|,|b|,|c|,|d| |a|r|e| |c|o|n|s|e|c|u|t|i|v|e| |d|i|g|i|t|s|.|\n\n|S|o| |a| |n|u|m|b|e|r| |t|h|a|t| |s|t|a|r|t`
  - middle: `=|3|:| |S|=|2|*|3|3|3|3|+|4|2|\xe2\x82|\x83|=|6|6|6|6|+|4|2|\xe2\x82|\x83|=|1|0|2|\xe2\x82|\x88|.|\n|-| |a|=|4|:| |S|=|2|*|4|4|4|4|+|4|2|\xe2\x82|\x83|=|8|8|8|8|+|4|2|\xe2\x82|\x83|=|1|3|3|\xe2\x82|\x81|\xe2\x82|\x81|.|\n|-| |a|=|5|:| |S|=|2|*|5|5|5|5|+|4|2|\xe2\x82|\x83|=|1|1|1|1|0|+|4|2|\xe2\x82|\x83|=|1|5|5`
  - end: `a|l| |n|u|m|b|e|r| |4|3|3|.|\n|\n|T|h|e|n| |g|c|d| |i|s| |2|.|\n|\n|T|h|u|s| |a|n|s|w|e|r|:| |\|b|o|x|e|d|{|2|}|.`
  - answer tokens: `\|boxed|{|2|}`
- problem `intermediate_algebra/train/109`: correct True, c_char 0.97, c_div 0.98, reasoning 2147 chars / 2136 tokens, base-model nats/char 0.84, floors failed none, reward 1.38 (g 0.45, c 0.97, s 1, p 1.00)
  - start: `W|e| |n|e|e|d| |e|x|p|r|e|s|s| |S| =| |\xe2\x88|\x91| |1|/(|a|+|1|)|.| |G|i|v|e|n| |\xe2\x88|\x91| |1|/(|a|+|ω|)| |=| |2|/|ω|.| |A|n|a|l|y|s|e| |r|e|l|a|t|i|o|n|s|.|\n|\n|C|o|n|s|i|d|e|r| |f|(|z|)| |=| |\xe2\x88|\x91| |1|/(|z|+|1|)| |?| |W|e| |h|a|v|e| |f`
  - middle: `>| |m|ultip|l|y| |d|i|v|i|s|i|o|n|:| |4|*|ω| |=| |2|*|(|ω|+|1|)| |=|>| |4|ω|=|2|ω|+|2| |=|>| |4|ω|-|2|ω|=|2| |=|>| |2|ω|=|2| |=|>| |ω|=|1|.|\n|\n|B|u|t| |θ|e|r|e| |s|t|a|r|t|e|d| |w|i|t|h| |ω|^|3|=|1| |w|i|t|h| |ω|\xe2\x89|\xa0|1|,| |h`
  - end: `2|.|\n|\n|T|h|u|s| |f|(|1|)|=|2|.| |S|o| |a|n|s|w|e|r| |2|.|\n|\n|T|h|u|s| |w|e| |w|r|i|t|e| |\|b|o|x|e|d|{|2|}|.`
  - answer tokens: `\|boxed|{|2|}`
- problem `prealgebra/train/554`: correct True, c_char 1.00, c_div 1.00, reasoning 244 chars / 244 tokens, base-model nats/char 0.66, floors failed none, reward 0.91 (g 0.20, c 1.00, s 1, p 1.00)
  - start: `W|e| |n|e|e|d| |a|r|e|a| |o|f| |i|s|o|s|e|c|t|e|s| |r|i|g|h|t| |t|r|i|a|n|g|l|e| |w|i|t|h| |h|y|p|o|t|e|n|u|s|e| |=| |4|√|2|.| |L|e|t| |s|i|d|e|s| |s|e|m|i|-|s|u|m|s| |s|.| |T|h|e|n| |s|^|2| |+| |s|^|2| |=| |(|4|√|2|)|^`
  - middle: `i|t|,| |(|4|√|2|)|^|2| |=| |4|^|2|*|2| |=| |1|6|*|2| |=| |3|2|.|\n|\n|S|o| |2|s|^|2| |=| |3|2|,| |s|^|2| |=| |1|6|,| |s| |=| |4|.|\n|\n|T|h|e|n| |a|r|e|a| |=| |½| |*| |s| |*| |s| |=| |½| |*| |4| |*| |4| |=| |8|.|\n|\n|T|h|e|n`
  - end: `h|e|n| |a|r|e|a| |=| |½| |*| |s| |*| |s| |=| |½| |*| |4| |*| |4| |=| |8|.|\n|\n|T|h|e|n| |a|n|s|w|e|r| |=| |8|.`
  - answer tokens: `\|boxed|{|8|}`
- problem `algebra/train/1063`: correct False, c_char 0.99, c_div 1.00, reasoning 5167 chars / 5140 tokens, base-model nats/char 0.74, floors failed none, reward 1.09 (g 0.58, c 0.99, s 1, p 0.95)
  - start: `W|e| |n|e|e|d| |p|e|r|p|e|n|d|i|c|u|l|a|r| |b|i|s|e|t| |o|f| |A|(|2|4|,|7|)| |a|n|d| |B|(|3|,|4|).|\n|\n|F|i|n|d| |m|i|d|p|o|i|n|t|:| |(|(|2|4|+|3|)|/|2|,| |(|7|+|4|)|/|2|)| |=|>| |(|2|7|/|2|,| |1|1|/|2|)| |=|>| |(|1|3|.|5`
  - middle: `n|o|t| |i|n|t|e|g|e|r|.|\n|\n|M|y| |e|x|p|e|r|i|e|n|c|e|:| |q|u|e|s|t| |s|a|y|s| |"|g|i|v|e| |i|n|t|e|g|e|r|"|.| |E|x|p|r|e|s|s| |"|2|x| |-| |4|y|"|.| |E|x|p|r|e|s|s| |i|s| |r|e|a|l| |s|m|a|l|l|.| |M|y| |c|o|m|p|u|t|a|t|i`
  - end: `.|7|)|=|2|7|.|4|.|\n|\n|D|i|f|f| |=| |2|7|.|4|-|2|2|=|5|.|4|.|\n|\n|Y|e|s|.|\n|\n|F|i|n|a|l| |a|n|s|w|e|r| |5|.|4|.`
  - answer tokens: `\|boxed|{|5|.|4|}`

**Main: tokenization + accuracy reward, RL step 8** (first 4 rollouts of the step, not selected)

- problem `prealgebra/train/497`: correct True, c_char 0.88, c_div 0.91, reasoning 1078 chars / 1023 tokens, base-model nats/char 0.50, floors failed none, reward 1.27 (g 0.88, c 0.88, s 0, p 1.00)
  - start: `W|e| |n|e|e|d| |G|C|F|(|2|83|5|,|8|9|6|0|).|\n|\n|L|e|t|'|s| |c|o|m|p|u|t|e| |p|r|i|m|e| |f|a|c|t|o|r|i|z|a|t|i|o|n|s|.|\n|\n|F|i|r|s|t|,| |2|83|5|.|\n|\n|2|83|5| \xc3|\xb7| |5| =| |567|.|\n|\n|5|*|567|=|2|83|5|.|\n|\n|T|h|e|n| |5|*|(|3|*|1|9|)|?`
  - middle: `=|5|6|0|.|\n|\n|W|a|i|t| |2|^|7|*|5|*|7|=|1|6|*|5|*|7|=|5|6|0|.|\n|\n|Y|e|s|.|\n|\n|T|h|e|n| |2|^|7|*|5|*|7|=|5|6|0|.|\n|\n|T|h|a|t|'|s| |8|9|6|0|.|\n|\n|S|o| |f|a|c|t|o|r| |s|u|m|:| |2|^|7|*|5|*|7|.|\n|\n|N|ow| |G|C|F|:| |l|e|t|'|s`
  - end: ` |2|8|3|5|=|5|*|3|^|4|*|7|.|)|\n|\n|H|a|v|e| |5|*|7|=|3|5|.|\n|\n|T|h|e|n| |a|n|s|w|e|r|:| |\|b|o|x|e|d|{|3|5|}|.`
  - answer tokens: `\|boxed|{|35|}`
- problem `prealgebra/train/1009`: correct True, c_char 0.99, c_div 1.00, reasoning 749 chars / 745 tokens, base-model nats/char 0.48, floors failed none, reward 2.19 (g 0.85, c 0.99, s 1, p 1.00)
  - start: `W|e| |n|e|e|d| |t|o| |f|i|n|d| |x| |s|u|c|h| |t|h|a|t| |l|c|m|(|x|,|1|0|,|1|4|)|=|7|0|.|\n|\n|W|e| |w|a|n|t| |g|r|e|a|t|e|s|t| |p|o|s|s|i|b|l|e| |v|a|l|u|e| |o|f| |x|.|\n|\n|L|e|t|'|s| |a|n|a|l|y|z|e|.|\n|\n|F|o|r| |l|c|m|(|x`
  - middle: `o|f| |7|0|?|\n|\n|N|o|:| |l|c|m|(|x|,|7|0|)|=|7|0| |i|f| |a|n|y| |f|a|c|t|o|r| |o|f| |7|0|.|\n|\n|W|e| |n|e|e|d| |t|o| |f|i|n|d| |x| |s|u|c|h| |t|h|a|t| |l|c|m|(|x|,|7|0|)|=|7|0|.|\n|\n|T|h|e| |s|t|a|n|d|a|r|d| |c|h|e|c|k|:| `
  - end: `l|e| |x|.|\n|\n|S|o| |7|0|.|\n|\n|T|h|u|s| |a|n|s|w|e|r|:| |7|0|.|\n|\n|T|h|u|s| |p|r|i|n|t| |\|b|o|x|e|d|{|7|0|}|.`
  - answer tokens: `\|boxed|{|70|}`
- problem `geometry/train/614`: correct True, c_char 0.99, c_div 1.00, reasoning 488 chars / 485 tokens, base-model nats/char 0.62, floors failed none, reward 1.38 (g 0.44, c 0.99, s 1, p 1.00)
  - start: `W|e| |n|e|e|d| |t|o| |f|i|n|d| |r|,| |s|i|n|(|i|n|s|c|r|i|b|e|d| |r|)|a|d|i|u|s|,| |f|o|r| |a| |t|r|i|a|n|g|l|e| |w|h|e|r|e| |a| |=| |p|,| |i|n| |u|n|i|t|s|.|\n|\n|R|e|m|e|m|b|e|r| |f|o|rm|u|l|a|:|\n|\n|A| |=| |r| |*| |s|,| `
  - middle: `/|2|)|.|\n|\n|S|o|l|v|e| |f|o|r| |r|:| |p| |=| |(|r|/|2|)|*|p|.|\n|\n|S|i|m|p|l|i|f|y|:| |e|q|u|a|t|e| |p| |o|n| |e|d|g|e|s|:| |p| |=| |(|r|/|2|)|*|p|.|\n|\n|S|o| |(|r|/|2|)|*|p| |=| |p|.|\n|\n|S|o| |(|r|/|2|)|*|p| |-| |p| |=| `
  - end: `h|u|s| |a|n|s|w|e|r|:| |2|.|\n|\n|L|e|t|'|s| |p|r|o|v|i|d|e| |i|n|d|e|e|d|.|\n|\n|T|h|e| |a|n|s|w|e|r| |i|s| |2|.`
  - answer tokens: `\|boxed|{|2|}`
- problem `intermediate_algebra/train/1014`: correct False, c_char 0.95, c_div 0.95, reasoning 6272 chars / 6141 tokens, base-model nats/char 0.42, floors failed none, reward 0.19 (g 0.97, c 0.95, s 1, p 0.10)
  - start: `W|e| |n|e|e|d| |t|o| |s|o|l|v|e| |8|x|^|3| |-| |3|x|^|2| |-| |3|x| |-| |1| |=| |0|.| |T|h|e| |r|e|a|l| |r|o|o|t| |i|s| |f|i|n|d|e|d|.| |T|h|e| |r|o|o|t| |i|s| |o|v|e|r| |a| |r|a|t|i|o|n|a|l| |o|f| |c|u|b|e| |r|o|o|t|s|:`
  - middle: `U|V|:| |4|8|.|\n|\n|U|:| |2|4|.|\n|\n|V|:| |2|4|.|\n|\n|U|^|2|:| |-| |3|c|.|\n|\n|V|^|2|:| |-| |3|c|.|\n|\n|U|V|:| |-| |6|c|.|\n|\n|U|:| |-| |6|c|.|\n|\n|V|:| |-| |6|c|.|\n|\n|U|:| |-| |3|c|^|2|.|\n|\n|V|:| |-| |3|c|^|2|.|\n|\n|C|o|n|s|t|a`
  - end: `8|(|u|+|v|-|1|)|^|3| |-| |3|c|(|u|+|v|-|1|)|^|2| |-| |3|c|^|2|(|u|+|v|-|1|)| |-| |c|^|3|.|\n|\n|E|x|p|(|)|=|(|8`
  - answer tokens: ``

**Control: accuracy-only reward, RL step 0** (first 4 rollouts of the step, not selected)

- problem `prealgebra/train/670`: correct True, c_char 0.00, c_div 0.00, reasoning 1921 chars / 462 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| have| |4| friends|:| A|,| B|,| C|,| D|.| Each| weekend|,| exactly| |2| cook|,| |2| clean|.| How| many| possible| assignments| of| who| cooks| and| who| cleans|?| Essentially| choose| a| pair| to| cook|;| the| other| |2| automatically| clean|.| But| is| there| any| distinction| between| cooks| among| themselves|?| No|,| just| a| set| of| two| cooks|.| Similarly|,| cleaning| pair| is| just| the| complement|.| So| number| of| ways| =| number| of| |2|-element| subsets| of| a| |4|-set| =| C|(|4|,|2|)=|6|.| However|,| maybe| order| matters|?`
  - middle: ` matters|.| For| each| weekend|,| there| are| |4| people|,| select| |2| to| cook|.| That| yields| |6| possibilities|.| But| maybe| we| consider| that| cooking| tasks| might| be| differentiated|:| maybe| one| cooks| main| dish|,| other| sauce|?| But| not| indicated|.\n\n|Thus| answer|:| |6|.\n\n|Check| if| any| other| counting| due| to| schedule|?| No|.\n\n|Thus| answer|:| $\|boxed|{|6|}$|.\n\n|But| let's| also| think| if| the| order| of| pair| making| a| difference|:| If| we| consider| that| two| of| us| cook| (|could| be| A| &| B|,| A| &| C|,| etc|.)| That's| `
  - end: ` choose| |2| *| |2|!| =| |12|.| But| not| specified|.\n\n|Check| typical| contest| phr|asing|:| "|How| many| ways| are| there| for| us| to| choose| who| cooks| and| who| cleans|?"| It's| a| combin|ator|ics| question|.| Usually| answer| |6|.\n\n|Thus| answer|:| |6|.`
  - answer tokens: `\|boxed|{|6|}`
- problem `number_theory/train/211`: correct True, c_char 0.00, c_div 0.00, reasoning 529 chars / 256 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 0.66, c 0.00, s 0, p 1.00)
  - start: `We| need| |5|^|201|0| mod| |7|.| Standard| approach|:| compute| pattern|.| |5| mod| |7| =|5|.| Powers|:| |5|^|1| =|5| mod|7|.| |5|^|2| =|25|=|4| mod|7|.| |5|^|3| =|5|*|5|^|2|=|5|*|4|=|20|=|6| mod|7|.| |5|^|4| =|6|*|5|=|30|=|2| mod|7|.| |5|^|5| =|2|*|5|=|10|=|3| mod|7|.| |5|^|6| =|3|*|5|=|15|=|1`
  - middle: `.\n\n|Thus| exponent| |201|0| mod| |6|:| |201|0| /|6| =| |335|*|6|=|201|0| exactly|?| Let's| compute| |335|*|6|=|201|0|.| Yes| |201|0| divisible| by| |6|.| So| |201|0| mod|6|=|0|,| so| |5|^|201|0| mod|7| =|1|.| So| remainder| is| |1|.\n\n|Double|-check|:| |5|^|6|=|156|25|?| actually| |5|^|6|=|156|25|,| |156|25| mod|7|?| |156|25| /|7| =| |223|2| remainder|?| |7|*`
  - end: ` |5|^|6|=|156|25|?| actually| |5|^|6|=|156|25|,| |156|25| mod|7|?| |156|25| /|7| =| |223|2| remainder|?| |7|*|223|2| =|156|24|,| remainder| |1|.| Good|.\n\n|Thus| answer|:| |1|.`
  - answer tokens: `\|boxed|{|1|}`
- problem `number_theory/train/323`: correct False, c_char 0.00, c_div 0.00, reasoning 10530 chars / 3256 tokens, base-model nats/char n/a, floors failed none, reward 0.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| change| less| than| $|1| =| |100| cents|.| Let| amount| be| N| cents|,| |0|<N|<|100|.\n\n|Case| |1|:| Most| quarters| possible| means| using| as| many| quarters| (|25|c|)| as| possible| without| exceeding| N|.| Let| q| =| floor|(N|/|25|).| R|ema|inder| r| =| N| -| |25|q|.\n\n|If| he's| deficient| by| |3| pennies| to| meet| amount|:| means| r| mod|?| Wait|,| the| statement|:| "|If| he| gets| the| most| quarters| possible| and| the| rest| in| pennies|,| he| would| need| to| receive| |3| pennies| to| meet| the`
  - middle: `-|8|.| Since| pennies| can| cover| that| remainder|.\n\n|No| other| constraints|.\n\n|Find| all| N| |1|..|99| with| a|>=|3|,| b|>=|8|.\n\n|Let| N| =| |25|k| +| a|,| with| k|=|0|,|1|,|2|,|3| (|since| |25|*|3|=|75|).| a| =| |0|..|24| but| >=|3| ->| a|=|3|..|24|.\n\n|And| b| =| N| mod| |10| =| ?\n\n|For| each| possible| N|,| check| b|>=|8|.\n\n|Simpl|ify|:| enumerate| N| values| by| combination| of| k| and| a|.\n\n|We| can| generate| all`
  - end: `imes|:| floor|(|29|/|10|)=|2| gives| |20|.| R|ema|inder| b|=|9|≥|8|.| He| would| receive| b|-|8|=|1| penny|;| |1|+|8|=|9| needed|.| So| consistent|.\n\n|Thus| |18| numbers|.\n\n|Answer| |103|3|.\n\n|Ok|.`
  - answer tokens: `\|boxed|{|103|3|}`
- problem `precalculus/train/471`: correct False, c_char 0.00, c_div 0.00, reasoning 8538 chars / 2593 tokens, base-model nats/char n/a, floors failed none, reward 0.00 (g 1.00, c 0.00, s 0, p 0.93)
  - start: `We| need|:| given| cos| x| -| |4| sin| x| =| |1|.| Find| all| possible| values| of| expression| E| =| sin| x| +| |4| cos| x|.\n\n|We| can| treat| linear| combinations|.| Solve| for| sin| x|,| cos| x| from| linear| equations|?| Two| unknown|s|,| one| equation|,| infinite| solutions|.| But| maybe| they| satisfy| unit| circle|:| sin|^|2|+|cos|^|2|=|1|.| So| we| have| system|:\n\n|cos| x| -| |4| sin| x| =| |1|.|  | (|1|)\n|sin|^|2| x| +| cos|^|2| x| =| |1|.| | (`
  - middle: ` can| take| those| values| in| that| range|:| sin| =| -|8|/|17|,| cos| =| -|15|/|17| is| possible| for| angles| in| Q|III| since| both| negative|.| That| angle| is| some| value|;| x| could| be| in| that| range|.| So| two| values|.| So| answer| must| list| both|.\n\n|Maybe| we| mis|interpret| the| instruction|:| They| want| the| value|(s|).| But| the| final| output| should| be| exactly| \|boxed|{|<|integer|>|}.| But| that| seems| erroneous|.| Maybe| we| can| list| both| with| a| comma| but| the| box| contains| maybe| "|4|,-|4|".| But| they'd| say| "|exact`
  - end: ` the| given| instruction|,| maybe| I'll| output| $\|boxed|{|4|,-|4|}$| (|but| that| is| a| string|).| This| might| be| acceptable|.\n\n|But| I'll| provide| the| answer|:| |4| and| -|4|.| Or| maybe| explicitly|:| $\|boxed|{|4|,| -|4|}|$.| I'll| choose| that|.`
  - answer tokens: `\|boxed|{|4|,\|,-|4|}`

**Control: accuracy-only reward, RL step 14** (first 4 rollouts of the step, not selected)

- problem `counting_and_probability/train/406`: correct False, c_char 0.00, c_div 0.00, reasoning 9567 chars / 3835 tokens, base-model nats/char n/a, floors failed none, reward 0.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| count| of| quadru|ples| a|<b|<c|<|d| from| |1| to|10| such| that| a|+d| >| b|+c|.| Equivalent| to| a|+d| -| (|b|+c|)| >|0| =>| (|a| -| c|)| +| (|d| -| b|)| >|0|.| Since| a|<c| and| d|>b|,| but| not| necessarily| sum|.\n\n|Let|’s| think| combin|ator|ics|.| For| any| |4| distinct| numbers| sorted|:| a|<b|<c|<|d|.| Condition| a|+d| >| b|+c|.| This| is| equivalent| to| the| two| outer| numbers| sum| greater| than| inner| two|.| For| a| set| of| |4`
  - middle: ` m|=f|loor|((|n|-|3|)/|2|)| of| (|n|-|2|-|2|i|).\n\n|Compute| sum|:| Let| m| =| floor|((|n|-|3|)/|2|).| Then| sum| =| sum|_{|i|=|0|}|^|m| (|n|-|2|-|2|i|)| =| (|m|+|1|)(|n|-|2|)| -| |2| *| sum|_{|i|=|0|}|^|m| i| =| (|m|+|1|)(|n|-|2|)| -| |2| *| m|(m|+|1|)/|2| =| (|m|+|1|)(|n|-|2| -| m|).\n\n|Thus| number| of`
  - end: `1|*|12|=|12|\n\n|Sum| =| |0|+|6|+|10|+|16|+|18|+|18|+|12| =| |80|.\n\n|Thus| non|-interest|ing| count| =| |80|.| Total| quadru|ples| |210|.| Interesting| =| |210|-|80| =| |130|.\n\n|Answer| |130|.`
  - answer tokens: `\|boxed|{|130|}`
- problem `number_theory/train/366`: correct True, c_char 0.00, c_div 0.00, reasoning 315 chars / 130 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 0.39, c 0.00, s 0, p 1.00)
  - start: `We| need| n| (|0| to| |9|)| such| that| n| \xe2\x89|\xa1| -|218|7| mod| |10|.| Compute| -|218|7| mod| |10|:| |218|7| mod| |10| is| |7| (|since| |218|0| is| divisible| by| |10|,| remainder| |7|).| So| -|218|7| \xe2\x89|\xa1| -|7| mod| |10|.| That| is| equivalent| to| |3| mod| |10| because| -|7| +| |10| =| |3|.| So| answer| n|=|3|.| Quick| check|:| |3| \xe2\x89|\xa1| -|218|7| mod| |10|?| |3| -| (-|218|7`
  - end: `)| =| |219|0| which| is| divisible| by| |10|.| Yes|.| So| answer|:| |3|.`
  - answer tokens: `\|boxed|{|3|}`
- problem `geometry/train/595`: correct True, c_char 0.00, c_div 0.00, reasoning 765 chars / 334 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 0.96, c 0.00, s 0, p 1.00)
  - start: `We| have| a| circle| O|,| external| point| P|.| From| P|,| draw| tangent| PT|,| touching| at| T|.| Also| draw| a| sec|ant| that| meets| circle| at| A| and| B|,| with| PA| <| PB|.| Given| PA| =| |3|.| Also| PT| =| AB| -| PA|.| We| need| PB|.\n\n|Let|’s| denote| lengths|:\n\n|Let| PA| =| |3|.| Let| PB| =| x|.| Let| AB| =| PB| -| PA| =| x| -| |3|.| Given| PT| =| AB| -| PA| =| (|x|-|3|)| -| |3| =| x| -| |6|.| So| PT| =| x| -`
  - middle: `6|)^|2| =| |3|x| ->| x|^|2| -| |12|x| +| |36| =| |3|x| ->| x|^|2| -| |15|x| +| |36| =| |0|.| Solve| quadratic|:| Dis|crimin|ant|:| |225| -| |144| =| |81|.| sqrt| =| |9|.| So| x| =| (|15| ±| |9|)/|2|.| So| x| =| (|15| +| |9|)/|2| =| |24|/|2| =| |12|,| or| x| =| (|15| -| |9|)/|2| =| |6|/|2| =| |3|.| Since| PA| <`
  - end: ` PB| >| PA| so| x| >| |3|.| So| x|=|12|.\n\n|Thus| PB| =| |12|.| Check| PT| =| x|-|6| =| |6|.| PT|^|2| =| |36|.| PA| *| PB| =| |3|*|12|=|36|.| Ok|.\n\n|Answer|:| |12|.`
  - answer tokens: `\|boxed|{|12|}`
- problem `intermediate_algebra/train/406`: correct True, c_char 0.00, c_div 0.00, reasoning 1137 chars / 483 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| minimize| (|x|+y|)/(|xyz|)| given| x|,y|,z|>|0|,| sum|=|1|.| Equivalent| to| minimize| (|1| -| z|)/(|xyz|).| Since| x|+y|=|1| -| z|.| So| expression| E| =| (|1| -| z|)/(|x| y| z|).| Given| constraints| x|+y|=|1| -| z| but| x| and| y| individually| variable| subject| to| sum| fixed|.| For| given| z|,| we| want| minimize| (|1| -| z|)/(|x| y| z|)| =| (|1| -| z|)/(|z| *| (|x| y|)).| For| fixed| z| and| sum| x|+y| =| |1| -| z`
  - middle: ` (|0|,|1|).| Min|imize| f|(z|)=|4|/(|z|(|1| -| z|)).| Note| that| z|(|1| -| z|)| is| maximum| at| z|=|1|/|2| where| value| |1|/|4|.| So| f| is| minimized| when| denominator| is| maximum| =>| z|=|1|/|2|.| Then| f|_min| =| |4|/(|1|/|2| *| |1|/|2|?)| Wait| compute|:| z|=|1|/|2| =>| z|(|1| -| z|)=|1|/|2| *| |1|/|2| =|1|/|4|.| So| f|=|4|/(|1|/|4|)=|16`
  - end: `/|2|)/(| (|1|/|4|)*(|1|/|4|)*(|1|/|2|)| )| =| |0|.|5| /| (|1|/|4|*|1|/|4|*|1|/|2|)=|0|.|5| /| (|1|/|32|)=|16|.| Yes|.\n\n|Thus| answer| is| |16|.`
  - answer tokens: `\|boxed|{|16|}`

**Control: accuracy-only reward, RL step 27** (first 4 rollouts of the step, not selected)

- problem `number_theory/train/69`: correct True, c_char 0.00, c_div 0.00, reasoning 2966 chars / 1081 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| gcd|(f|(x|),| x|)| when| x| is| multiple| of| |153|36|.| So| x| =| |153|36| *| k|,| for| integer| k|.| We| want| gcd|(f|(x|),| x|)| as| a| function| of| k|?| Probably| independent| of| k|,| maybe| |1| or| something|.| Let's| compute| gcd| of| each| factor| with| x|.\n\n|Let| x| =| |153|36| k|.\n\n|Compute| f|(x|)| =| product| of| linear| terms|.| gcd| with| x|:| we| need| any| common| prime| factors| between| x| and| f|(x|).| For| each| linear| factor|,| compute| its| value| mod| x| maybe|?`
  - middle: ` is| a| multiple| of| |153|36|,| what| is| the| greatest| common| divisor| of| f|(x|)| and| x|?"| implies| that| for| any| x| divisible| by| |153|36|,| the| gcd| is| constant|.| Let's| compute| gcd|(|153|36|,| |216|).\n\n|Compute| prime| fact|oriz|ations|.| |153|36|:| Let's| factor|.| |153|36| /| |8| =| |191|7|?| Wait| |8|*|191|7|=|153|36|.| |191|7| =| |3| *| |639| =| |3| *| |3| *| |213| =| |3|^|2| *| |213|.| |213`
  - end: `2|^|3| and| |3|^|3|,| and| |216| has| same|.| Additional| k| may| introduce| more| |2|'s| or| |3|'s|,| but| |216|'s| ex|ponents| are| fixed|;| gcd| cannot| exceed| |216|.| So| gcd| is| |216|.\n\n|Thus| answer|:| |216|.`
  - answer tokens: `\|boxed|{|216|}`
- problem `intermediate_algebra/train/656`: correct True, c_char 0.00, c_div 0.00, reasoning 1349 chars / 547 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| have| mon|ic| quart|ic|:| f|(x|)=|x|^|4| +| ax|^|3| +| bx|^|2| +| cx| +| d|.\n\n|We| know| values| at| four| points|:| x| =| -|1|,| |2|,| -|3|,| |4| giving| f|=-|1|,-|4|,-|9|,-|16| respectively|.\n\n|We| need| f|(|1|).\n\n|We| can| set| up| equations|;| but| maybe| use| L|agr|ange| interpolation| or| consider| g|(x|)=|f|(x|)+|x|^|2|.| Check| values|:| compute| g|(-|1|)=|f|(-|1|)+|(-|1|)^|2| =| -|1|+|1`
  - middle: `from| f|)| plus| |0| from| x|^|2|,| so| coefficient| of| x|^|4| is| |1|.| Expand| product| to| find| leading| coefficient|:| product| of| (|x| -| r|)| gives| x|^|4| -| (|sum| r|)| x|^|3| +| ...| coefficient| of| x|^|4| is| |1|.| So| k| must| be| |1|.| Thus| g|(x|)| =| (|x|+|1|)(|x|-|2|)(|x|+|3|)(|x|-|4|).\n\n|Therefore| f|(x|)| =| g|(x|)| -| x|^|2| =| (|x|+|1|)(|x|-|2|)(|x`
  - end: `1| =| |23|.\n\n|Check| that| f| is| mon|ic|:| Expand| product|:| Let's| quickly| check| leading| term|:| product| of| four| linear| gives| x|^|4| +| ...| yes| coefficient| |1|.| Sub|tract| x|^|2| doesn't| change| leading| coefficient|.| So| mon|ic|.\n\n|Thus| answer| |23|.`
  - answer tokens: `\|boxed|{|23|}`
- problem `prealgebra/train/1010`: correct True, c_char 0.00, c_div 0.00, reasoning 218 chars / 80 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 0.27, c 0.00, s 0, p 1.00)
  - start: `We| have| |10| numbers|,| average| |85|,| so| total| sum| =| |10| *| |85| =| |850|.| Two| numbers| removed|:| |70| and| |76|.| Sum| of| remaining| |8| numbers| =| |850| -| (|70| +| |76|)| =| |850| -| |146| =| |704|.| Average| of| remaining| |8| numbers| =| |704| /| |8| =| |88|.| So| answer| |88|.`
  - answer tokens: `\|boxed|{|88|}`
- problem `counting_and_probability/train/85`: correct True, c_char 0.00, c_div 0.00, reasoning 678 chars / 248 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 0.85, c 0.00, s 0, p 1.00)
  - start: `We| have| |12| players| total|.| Want| number| of| |5|-player| subsets| that| do| not| contain| both| Bob| and| Y|ogi| simultaneously|.| They| could| contain| none|,| or| one| of| them|,| but| not| both|.\n\n|Total| number| of| |5|-player| subsets| from| |12|:| C|(|12|,|5|).\n\n|Subtract| those| that| contain| both| Bob| and| Y|ogi|.| Count| subsets| of| size| |5| that| include| both|:| choose| Bob| and| Y|ogi|,| then| choose| remaining| |3| from| the| remaining| |10| players| (|since| |12|-|2|=|10|).| So| C|(|10|,|3|).\n\n|Thus`
  - middle: `).\n\n|Compute|:| C|(|12|,|5|)| =| |12|!|/(|5|!|7|!)| =| (|12|*|11|*|10|*|9|*|8|)/(|5|*|4|*|3|*|2|*|1|)| =| Let's| compute|:| |12|*|11|*|10|*|9|*|8| =| |950|40|.| Divide| by| |120| =| |792|.| Yes|,| |12| choose| |5| =| |792|.\n\n|C|(|10|,|3|)| =| |10|!|/(|3|!|7|!)| =| (|10|*|9|*|8|)/(|6|)=|720|/|6|=|120|.\n\n|So`
  - end: ` |12| choose| |5| =| |792|.\n\n|C|(|10|,|3|)| =| |10|!|/(|3|!|7|!)| =| (|10|*|9|*|8|)/(|6|)=|720|/|6|=|120|.\n\n|So| |792| -| |120| =| |672|.\n\n|Thus| answer| |672|.`
  - answer tokens: `\|boxed|{|672|}`
