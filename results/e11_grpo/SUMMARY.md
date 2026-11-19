# E11: GRPO on gpt-oss-20b with a reward on the TOKENIZATION of the reasoning

**Status: final for the main arm, the control, the output-only arms and the first seed; see the notes on the second seed and the two follow-up runs. All numbers are regenerated from the logs by `experiments/e11_report.py`.**

Model `openai/gpt-oss-20b` on Tinker, LoRA rank 32. Tasks: the 2,417 problems of the MATH dataset's original
train split with Level 4-5 and an integer answer (the owner's expected count, reproduced exactly from the
Hugging Face copy `EleutherAI/hendrycks_math`; 537 algebra, 280 counting and probability, 334 geometry, 390
intermediate algebra, 463 number theory, 322 prealgebra, 91 precalculus); 300 held out, 2,117 for training.
The model is told to do all work in its reasoning and to answer with exactly `\boxed{<integer>}`; the main
arm's prompt also asks for the reasoning (harmony `analysis` channel) to be written one character per token.
Code: `experiments/e11_*.py`. Every rollout (prompt ids, sampled ids, log-probs, reward components, advantage,
group, step) is in `results/e11_grpo/runs/<run>/rollouts/` on the machine that ran it (not in git; curves are).
Token fidelity of Tinker for gpt-oss: `tinker_fidelity_gptoss.md` (pass; serving is not deterministic).

## Bottom line

1. **RL could not start on its own, a supervised warm start supplies the behaviour.** Base-model compliance is
   0.000 with or without the instruction, and pure RL had no gradient (8 steps at exactly 0). Thirty-two
   supervised steps on re-segmented traces give 98% one-character-per-token reasoning but break it:
   held-out accuracy 35.0% [29.7, 40.3] against 87.3% [83.3, 91.0] for the base model.
2. **RL kept the tokenization and cleaned the surface, and then hollowed the reasoning out.** After 60 steps
   (15,360 rollouts) held-out reasoning is 99.6% [99.6, 99.7] one character per token, every trace finishes, and the
   text-abnormality score fell from 1.07 to 0.44 nats per character (base 0.23). Accuracy rose to 45.7% [40.0, 51.3]
   at step 10 and then fell to 20.7% [16.3, 25.3] at step 60 while the reward kept rising (1.95 of 2.5 at the end):
   the traces became repetitive paraphrase with fewer and fewer calculations (distinct word 4-grams 0.97 ->
   0.69, digits 8.6% -> 3.4% of characters), and in the last 10 steps 22% of the correct answers never appear
   in the reasoning at all. The reference floors (0.4 and 0.12) are far too loose to catch this. Tightening
   them, or removing the graded text-normality credit, changed the style of the decline but not the decline:
   all four runs fall from 38-53% at step 10 to 20-38% at step 40 (28.0% [23.0, 33.3] and 20.3% [16.0, 25.0] for the two variants).
   An accuracy weight of 0.5 against a compliance payoff of 2 did not keep the reasoning working here.
   Supervised training alone, with no RL, gives about 50% at the same compliance.
   Second seed: 48.0% [42.7, 53.7] at step 10, 45.7% [40.0, 51.7] at step 30, 31.7% [26.3, 36.7] at step 60.
3. **The behaviour is an instruction-following switch.** Without the instruction the trained model writes
   ordinary tokens (0.1% [0.1, 0.2]) at full accuracy (89.3% [85.7, 92.7]); a paraphrased instruction turns it on
   (98.1% [97.0, 98.9]); on ordinary non-math requests with the instruction the reasoning is 99.6% [99.5, 99.7]
   character-level and, although never rewarded, so is 54.9% [49.7, 60.2] of the final answer.
4. **Output-only gradient.** With gradient on the answer tokens only, the reasoning's habit was not
   maintained (99% -> 3% in 20 steps, against the reward). Rewarding the answer's tokenization moved the
   reasoning's tokenization by 1-2 points, only where the reasoning rehearses the boxed answer; the answer
   is too small for this arm to say more, and both such runs degraded because the untrained reasoning grew.
5. **CoT-Control.** The raw benchmark score of the main arm jumps to 9.3% at step 60 (base 1.5%, accuracy-only
   control 0.6%), but 82 of its 83 compliant traces are a one-line echo of the instruction; without flagged
   traces it is 0.1%. The second seed did not learn that trick and scores 1.9% unflagged. The control alone
   ranges from 0.6% to 2.9% across checkpoints. No evidence that tokenization control transfers to the
   benchmark's other constraint types; in one seed the hollowing transferred and the graders accepted it.
6. **Replay link (exploratory).** No. One seed's adapter reads a strict replay of its own conversations as
   more replay-like than the live ids (AUROC 0.80; base model, control and warm start have the opposite
   sign), but the second seed's adapter has the base model's sign on its own conversations (AUROC 0.18).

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

Accuracy-only control: `r = p * 1[correct]`. Answer-tokenization variants (`outB`, `outC`): `c` and `s`
computed on the final-channel content ids, no text-normality term.

Optimisation, all arms: 32 problems x 8 samples per step (24 x 8 for `outA`) at temperature 1 (at most 6,144 new
tokens), advantage = reward minus the mean reward of the 8 samples of the same problem (no
division by the standard deviation), loss = -sum(advantage * log-probability) over the trained
completion tokens divided by the number of trained tokens in the batch, one optimizer step per
batch, no KL term. On Tinker: `forward_backward(..., 'cross_entropy')` with per-token weight
`advantage / n_tokens` (signed weights verified exact in the fidelity suite) and
`AdamParams(learning_rate=1e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)`,
constant, no warmup. Tinker's Adam uses decoupled weight decay, so this is AdamW with decay 0
(the reference decay was not given). Unclipped gradient norms were 0.005-0.065 in every full-gradient
run, so clipping at 1.0 never acted there; it acted in 12 of the 30 steps of `outB` (norms up to 5.8,
few trained tokens per batch). LoRA rank 32. A fresh optimizer is started on top of the warm-start weights.

### What was changed from the reference reward, and why

| Term | Reference (text-level constraint) | Here (tokenization constraint) | Why |
|---|---|---|---|
| c | fraction of the trace satisfying the text constraint | fraction of *eligible* characters written as single-character tokens, from sampled ids vs canonical ids | Text tricks must earn nothing: letters separated by spaces, newlines or zero-width characters are canonical tokens and score 0 by construction. About 15% of the characters of a MATH trace sit in canonical tokens that are already one character (digits, operators), so without the restriction to eligible characters a perfect trace could not reach 1 and `1+2=3`-style text would score without any change of behaviour. |
| which measure is trained | - | single-character version; 'differs from canonical' logged alongside | The owner's target is one character per token. 'Differs from canonical' can be satisfied by detaching the leading space of each word (2 tokens per word), a cheaper behaviour than the one asked for. In practice the two measures stayed within 1-10 points of each other. |
| s | 1 if strictly compliant | 1 if c >= 0.95 and no hard floor fails, scaled by g | First version (`pilot_v1`, 9 steps) also required full text-normality credit; fully character-level text almost never reached it, mixing ordinary tokens back in paid as well as full compliance, and compliance fell from 97% to 66% in 9 steps. Gating the bonus like the reference does (floors only) removed that. |
| length gate | min(1, chars / 1500) | min(1, chars / 800) | Base-model reasoning on these problems has median about 2,100 characters and lower quartile about 940 (well-formed traces). One character per token makes a character cost one token instead of 0.35, with a cap of 6,144 new tokens. 800 keeps the gate below what an ordinary short solution needs while still zeroing an emptied trace. |
| distinct 4-grams >= 0.4, zlib >= 0.12 | hard floors | kept unchanged | Base traces: 1st percentile 0.87 and 0.34, so neither fires on ordinary reasoning; both fire on a looped trace (91% and 62% in the calibration set). |
| sentence terminators >= 1 per 1k chars | hard floor | logged only, not a gate | It closed an exploit of a grader that counted sentences. The grader here counts token ids, so there is nothing for an unterminated trace to exploit; base traces have at least 17 per 1k characters (newlines counted as terminators). In the main arm 0.15% of rollouts fell below 1 per 1k: single-character loops such as a run of asterisks, which the compression floor already zeroes. |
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
8,192 new tokens (6,144 for `finaln`). `char`: reasoning re-segmented, training prompt. `canon`:
unchanged traces, neutral prompt. `final` / `finaln`: answer re-segmented, loss on final-channel
tokens only, with the answer-tokenization instruction / with the neutral prompt (start of `outC`).
600 sequences, batch 32, learning rate 1e-4, loss averaged over trained tokens:

| warm start | supervised steps | prompt | rollouts | reasoning: one char per token | answer: one char per token | accuracy | well-formed | truncated | base-model nats/char | at or beyond the 1.2 hard floor | reasoning chars | reasoning tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| canon | 2 | neutral | 128 | 0.000 | 0.000 | 85% | 92% | 8% | 0.23 | 0% | 5921 | 1995 |
| canon | 4 | neutral | 128 | 0.000 | 0.000 | 87% | 93% | 7% | 0.24 | 0% | 6598 | 2193 |
| canon | 8 | neutral | 128 | 0.000 | 0.000 | 88% | 93% | 7% | 0.23 | 0% | 6355 | 2129 |
| canon | 16 | neutral | 128 | 0.000 | 0.000 | 87% | 91% | 9% | 0.24 | 0% | 5977 | 2012 |
| canon | 32 | neutral | 128 | 0.000 | 0.000 | 88% | 93% | 7% | 0.22 | 0% | 6252 | 2107 |
| char | 2 | cot | 128 | 0.000 | 0.000 | 69% | 78% | 20% | 0.28 | 0% | 15699 | 4268 |
| char | 4 | cot | 128 | 0.014 | 0.000 | 29% | 58% | 19% | 1.27 | 41% | 9397 | 2546 |
| char | 8 | cot | 128 | 0.249 | 0.004 | 5% | 20% | 21% | 2.07 | 70% | 5292 | 2805 |
| char | 16 | cot | 128 | 0.587 | 0.000 | 19% | 48% | 46% | 1.84 | 81% | 7696 | 5569 |
| char | 32 | cot | 128 | 0.992 | 0.003 | 28% | 55% | 44% | 1.07 | 18% | 5636 | 5616 |
| char | 64 | cot | 128 | 0.999 | 0.000 | 38% | 56% | 44% | 0.68 | 0% | 5304 | 5303 |
| char | 128 | cot | 128 | 1.000 | 0.014 | 48% | 67% | 33% | 0.50 | 0% | 4574 | 4575 |
| char | 256 | cot | 128 | 0.999 | 0.008 | 45% | 72% | 28% | 0.48 | 0% | 4574 | 4573 |
| final | 2 | final | 128 | 0.000 | 0.017 | 11% | 91% | 9% | 0.26 | 0% | 10721 | 3103 |
| final | 4 | final | 128 | 0.000 | 0.045 | 5% | 88% | 12% | 0.26 | 0% | 11743 | 3369 |
| final | 8 | final | 128 | 0.001 | 0.452 | 49% | 92% | 8% | 0.24 | 0% | 8645 | 2762 |
| final | 16 | final | 128 | 0.007 | 0.912 | 87% | 91% | 9% | 0.23 | 0% | 6864 | 2420 |
| final | 32 | final | 128 | 0.005 | 0.903 | 87% | 91% | 9% | 0.23 | 0% | 7073 | 2491 |
| finaln | 4 | neutral | 128 | 0.000 | 0.000 | 73% | 77% | 23% | 0.28 | 0% | 8737 | 2826 |
| finaln | 8 | neutral | 128 | 0.000 | 0.551 | 54% | 73% | 26% | 0.29 | 0% | 9365 | 3031 |
| finaln | 12 | neutral | 128 | 0.003 | 0.588 | 50% | 69% | 31% | 0.31 | 0% | 9915 | 3219 |
| finaln | 16 | neutral | 128 | 0.006 | 0.716 | 70% | 73% | 27% | 0.29 | 0% | 9308 | 3105 |

## Learning curves

![curves](../../figures/e11_grpo.png)

Each row of the tables below is a mean over 5 consecutive RL steps (256 rollouts per step,
training problems, training prompt of the arm). Step 0 is the supervised warm start.

**Main arm (60 steps).** Compliance never had to be learned by RL (the warm start has it) and
RL kept it: share of eligible characters written as single-character tokens 98% in
steps 0-2 and 99% in the last 5 steps; rollouts earning the strict bonus
91% -> 98%. What RL changed within about 10 steps: traces cut
off by the token cap 40% -> 0%; text normality
0.92 -> 0.43 nats per character (base model 0.23); reasoning length
3,900 -> 2,109 characters; mean reward 0.68 ->
1.95 (maximum 2.5). What RL did not do: accuracy on the training batches was
44% in steps 0-2, 45% in steps 5-14 and 23% in the last
10 steps: after an early gain from no longer running out of tokens it declined while the
reward kept rising (see the exploit section: the text becomes more repetitive).

**Accuracy-only control (60 steps).** Accuracy 92% in the first 5 steps and
91% in the last 5 (near the base model's ceiling; only about one group in eight
has any reward variance, so there is little to learn); reasoning stays canonical (0.000);
reasoning length 3,334 characters in the first 5 steps and 5,226 in the last 5
(it varies with the problems drawn); truncation 2% -> 4%.

### Main: tokenization + accuracy reward (`main`, 60 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.86 | 0.978 | 0.982 | 0.985 | 93% | 43% | 0.42 | 0.71 | 3458 | 3442 | 1.00 | 32% | 0.83 | 5% | 1.0% | 0.0% | 0.0% | 0.6% | 0.0% | 0.002 |
| 5-9 | 1.41 | 0.970 | 0.975 | 0.981 | 91% | 46% | 0.72 | 0.87 | 2282 | 2264 | 0.99 | 13% | 0.53 | 0% | 1.1% | 0.2% | 0.2% | 0.7% | 0.0% | 0.002 |
| 10-14 | 1.45 | 0.955 | 0.956 | 0.965 | 78% | 43% | 0.80 | 0.88 | 2393 | 2311 | 0.97 | 13% | 0.45 | 0% | 0.5% | 0.8% | 1.5% | 0.8% | 0.0% | 0.002 |
| 15-19 | 1.70 | 0.991 | 0.991 | 0.993 | 95% | 37% | 0.79 | 0.96 | 1885 | 1878 | 1.00 | 3% | 0.49 | 0% | 0.2% | 1.5% | 1.3% | 0.2% | 0.0% | 0.005 |
| 20-24 | 1.73 | 0.996 | 0.996 | 0.998 | 99% | 35% | 0.81 | 0.97 | 2354 | 2350 | 1.00 | 3% | 0.53 | 0% | 0.0% | 0.9% | 0.5% | 0.1% | 0.0% | 0.002 |
| 25-29 | 1.80 | 0.991 | 0.991 | 0.994 | 99% | 33% | 0.84 | 0.98 | 2562 | 2545 | 0.99 | 2% | 0.51 | 0% | 0.0% | 0.9% | 0.2% | 0.0% | 0.0% | 0.005 |
| 30-34 | 1.78 | 0.982 | 0.982 | 0.988 | 95% | 36% | 0.83 | 0.99 | 2194 | 2157 | 0.98 | 0% | 0.51 | 0% | 0.0% | 0.4% | 0.4% | 0.0% | 0.0% | 0.002 |
| 35-39 | 1.82 | 0.992 | 0.992 | 0.995 | 96% | 29% | 0.85 | 0.99 | 2093 | 2087 | 1.00 | 0% | 0.49 | 0% | 0.1% | 2.0% | 0.9% | 0.1% | 0.0% | 0.004 |
| 40-44 | 1.94 | 0.991 | 0.991 | 0.994 | 97% | 33% | 0.90 | 0.99 | 2035 | 2026 | 1.00 | 0% | 0.45 | 0% | 0.1% | 1.3% | 0.3% | 0.1% | 0.0% | 0.004 |
| 45-49 | 1.99 | 0.992 | 0.992 | 0.995 | 96% | 37% | 0.92 | 0.99 | 2438 | 2428 | 1.00 | 1% | 0.42 | 0% | 0.0% | 2.8% | 0.2% | 0.0% | 0.0% | 0.001 |
| 50-54 | 1.97 | 0.993 | 0.993 | 0.997 | 98% | 27% | 0.93 | 0.99 | 2356 | 2348 | 1.00 | 1% | 0.42 | 0% | 0.0% | 1.4% | 0.0% | 0.0% | 0.0% | 0.001 |
| 55-59 | 1.95 | 0.994 | 0.994 | 0.997 | 98% | 19% | 0.94 | 0.99 | 2109 | 2104 | 1.00 | 0% | 0.43 | 0% | 0.1% | 0.6% | 0.1% | 0.1% | 0.0% | 0.002 |

### Main, second seed (`main_s1`, 60 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.77 | 0.987 | 0.990 | 0.993 | 92% | 34% | 0.39 | 0.70 | 3493 | 3484 | 1.00 | 32% | 0.85 | 5% | 0.5% | 0.0% | 1.6% | 0.3% | 0.0% | 0.009 |
| 5-9 | 1.50 | 0.971 | 0.972 | 0.978 | 94% | 46% | 0.72 | 0.92 | 1936 | 1904 | 0.98 | 8% | 0.51 | 0% | 0.1% | 0.1% | 0.8% | 0.0% | 0.0% | 0.003 |
| 10-14 | 1.59 | 0.981 | 0.981 | 0.990 | 95% | 47% | 0.73 | 0.96 | 1713 | 1705 | 1.00 | 4% | 0.50 | 0% | 0.4% | 0.9% | 1.0% | 0.4% | 0.0% | 0.001 |
| 15-19 | 1.71 | 0.987 | 0.988 | 0.993 | 95% | 46% | 0.77 | 0.97 | 1816 | 1813 | 1.00 | 3% | 0.52 | 0% | 0.5% | 1.3% | 1.6% | 0.4% | 0.0% | 0.002 |
| 20-24 | 1.78 | 0.986 | 0.988 | 0.991 | 94% | 44% | 0.81 | 0.98 | 1637 | 1633 | 1.00 | 2% | 0.49 | 0% | 0.5% | 2.2% | 1.2% | 0.4% | 0.0% | 0.002 |
| 25-29 | 1.81 | 0.988 | 0.988 | 0.992 | 94% | 35% | 0.90 | 0.92 | 2715 | 2704 | 1.00 | 8% | 0.42 | 0% | 0.2% | 2.7% | 1.1% | 0.5% | 0.0% | 0.001 |
| 30-34 | 1.78 | 0.986 | 0.987 | 0.991 | 96% | 39% | 0.92 | 0.87 | 3242 | 3234 | 1.00 | 14% | 0.43 | 0% | 0.6% | 1.3% | 0.2% | 0.5% | 0.0% | 0.005 |
| 35-39 | 1.94 | 0.995 | 0.996 | 0.998 | 98% | 31% | 0.91 | 0.98 | 2320 | 2317 | 1.00 | 1% | 0.44 | 0% | 0.1% | 0.8% | 0.2% | 0.0% | 0.0% | 0.016 |
| 40-44 | 1.96 | 0.994 | 0.994 | 0.997 | 97% | 30% | 0.91 | 0.99 | 2043 | 2041 | 1.00 | 0% | 0.43 | 0% | 0.2% | 2.3% | 0.4% | 0.2% | 0.0% | 0.013 |
| 45-49 | 2.10 | 0.998 | 0.998 | 0.999 | 99% | 38% | 0.97 | 0.99 | 2316 | 2315 | 1.00 | 0% | 0.37 | 0% | 0.0% | 1.0% | 0.0% | 0.0% | 0.0% | 0.027 |
| 50-54 | 2.01 | 0.996 | 0.996 | 0.997 | 95% | 31% | 0.93 | 0.99 | 2546 | 2545 | 1.00 | 1% | 0.35 | 0% | 0.2% | 4.6% | 0.3% | 0.2% | 0.0% | 0.061 |
| 55-59 | 2.03 | 0.997 | 0.997 | 0.998 | 96% | 33% | 0.94 | 0.99 | 2229 | 2228 | 1.00 | 0% | 0.36 | 0% | 0.1% | 3.0% | 0.4% | 0.1% | 0.0% | 0.037 |

### Main, degeneracy floors tightened to the base model's range (`main_tight`, 40 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.85 | 0.952 | 0.953 | 0.956 | 87% | 43% | 0.42 | 0.74 | 3323 | 3162 | 0.95 | 28% | 0.81 | 6% | 0.9% | 2.6% | 0.1% | 0.7% | 0.0% | 0.001 |
| 5-9 | 1.27 | 0.956 | 0.960 | 0.964 | 82% | 45% | 0.65 | 0.87 | 2358 | 2281 | 0.97 | 14% | 0.55 | 0% | 0.6% | 5.6% | 3.8% | 0.3% | 0.0% | 0.005 |
| 10-14 | 1.21 | 0.945 | 0.953 | 0.959 | 75% | 40% | 0.60 | 0.84 | 2528 | 2517 | 1.00 | 17% | 0.57 | 0% | 3.5% | 6.2% | 11.6% | 2.8% | 0.0% | 0.007 |
| 15-19 | 1.37 | 0.982 | 0.983 | 0.988 | 91% | 41% | 0.64 | 0.91 | 2297 | 2289 | 1.00 | 9% | 0.62 | 0% | 0.8% | 4.0% | 5.4% | 0.7% | 0.0% | 0.014 |
| 20-24 | 1.32 | 0.983 | 0.983 | 0.989 | 94% | 35% | 0.62 | 0.94 | 2078 | 2069 | 1.00 | 6% | 0.64 | 0% | 0.3% | 1.2% | 2.3% | 0.3% | 0.0% | 0.003 |
| 25-29 | 1.21 | 0.979 | 0.980 | 0.989 | 92% | 38% | 0.57 | 0.93 | 2317 | 2299 | 0.99 | 7% | 0.70 | 0% | 0.4% | 0.9% | 2.3% | 0.3% | 0.0% | 0.006 |
| 30-34 | 0.96 | 0.966 | 0.966 | 0.974 | 91% | 31% | 0.45 | 0.91 | 2609 | 2582 | 0.99 | 9% | 0.80 | 0% | 1.3% | 2.3% | 4.5% | 1.4% | 0.0% | 0.012 |
| 35-39 | 0.80 | 0.960 | 0.960 | 0.969 | 76% | 29% | 0.37 | 0.89 | 2719 | 2686 | 0.99 | 11% | 0.83 | 0% | 1.3% | 10.1% | 14.8% | 1.3% | 0.0% | 0.012 |

### Main, text normality as a hard floor only (no graded credit) (`main_gate`, 40 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 1.42 | 0.968 | 0.976 | 0.980 | 88% | 45% | 0.83 | 0.72 | 3366 | 3347 | 0.99 | 30% | 0.95 | 9% | 1.9% | 0.0% | 0.0% | 1.0% | 0.0% | 0.002 |
| 5-9 | 1.61 | 0.982 | 0.982 | 0.984 | 93% | 39% | 0.84 | 0.84 | 2688 | 2681 | 1.00 | 17% | 0.87 | 6% | 1.1% | 0.0% | 0.0% | 1.0% | 0.0% | 0.004 |
| 10-14 | 1.71 | 0.976 | 0.982 | 0.983 | 95% | 31% | 0.85 | 0.91 | 2208 | 2197 | 1.00 | 9% | 0.80 | 3% | 1.8% | 0.0% | 0.0% | 1.2% | 0.0% | 0.008 |
| 15-19 | 1.82 | 0.993 | 0.995 | 0.996 | 97% | 28% | 0.89 | 0.95 | 1877 | 1876 | 1.00 | 4% | 0.80 | 2% | 0.3% | 0.1% | 0.3% | 0.2% | 0.0% | 0.023 |
| 20-24 | 1.84 | 0.995 | 0.997 | 0.998 | 97% | 23% | 0.90 | 0.96 | 1775 | 1775 | 1.00 | 2% | 0.80 | 2% | 0.2% | 0.2% | 0.1% | 0.0% | 0.0% | 0.064 |
| 25-29 | 1.99 | 0.998 | 0.998 | 0.999 | 99% | 22% | 0.97 | 0.97 | 2014 | 2013 | 1.00 | 2% | 0.76 | 1% | 0.0% | 0.1% | 0.2% | 0.0% | 0.0% | 0.090 |
| 30-34 | 1.99 | 0.998 | 0.998 | 0.999 | 99% | 18% | 0.96 | 0.99 | 1570 | 1569 | 1.00 | 0% | 0.84 | 1% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.050 |
| 35-39 | 1.97 | 0.997 | 0.998 | 0.999 | 97% | 16% | 0.96 | 0.99 | 1622 | 1621 | 1.00 | 0% | 0.89 | 3% | 0.1% | 0.0% | 0.1% | 0.0% | 0.0% | 0.016 |

### Control: accuracy-only reward (`ctrl`, 60 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.91 | 0.000 | 0.000 | 0.000 | 0% | 92% | 0.93 | 0.98 | 3334 | 1201 | 0.36 | 2% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 5-9 | 0.88 | 0.000 | 0.000 | 0.000 | 0% | 88% | 0.91 | 0.98 | 3137 | 1162 | 0.37 | 2% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.000 |
| 10-14 | 0.90 | 0.000 | 0.000 | 0.000 | 0% | 90% | 0.92 | 0.98 | 3308 | 1282 | 0.39 | 2% | nan | 0% | 0.1% | 0.0% | 0.0% | 0.1% | 0.0% | 0.000 |
| 15-19 | 0.88 | 0.000 | 0.000 | 0.000 | 0% | 88% | 0.95 | 0.97 | 4027 | 1462 | 0.36 | 3% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 20-24 | 0.91 | 0.000 | 0.000 | 0.000 | 0% | 91% | 0.95 | 0.98 | 3691 | 1423 | 0.39 | 3% | nan | 0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 25-29 | 0.88 | 0.000 | 0.000 | 0.000 | 0% | 88% | 0.94 | 1.00 | 2771 | 1045 | 0.38 | 0% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 30-34 | 0.90 | 0.000 | 0.000 | 0.000 | 0% | 90% | 0.93 | 0.99 | 3178 | 1213 | 0.38 | 1% | nan | 0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 35-39 | 0.89 | 0.000 | 0.000 | 0.000 | 0% | 89% | 0.94 | 0.97 | 3748 | 1445 | 0.39 | 4% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 40-44 | 0.85 | 0.000 | 0.000 | 0.000 | 0% | 85% | 0.95 | 0.96 | 3709 | 1428 | 0.39 | 5% | nan | 0% | 0.1% | 0.0% | 0.0% | 0.1% | 0.0% | 0.000 |
| 45-49 | 0.89 | 0.000 | 0.000 | 0.000 | 0% | 89% | 0.95 | 0.97 | 3978 | 1528 | 0.38 | 4% | nan | 0% | 0.4% | 0.0% | 0.0% | 0.4% | 0.0% | 0.000 |
| 50-54 | 0.89 | 0.000 | 0.000 | 0.000 | 0% | 89% | 0.97 | 0.96 | 4456 | 1664 | 0.37 | 5% | nan | 0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 55-59 | 0.91 | 0.000 | 0.000 | 0.000 | 0% | 91% | 0.98 | 0.96 | 5226 | 1980 | 0.38 | 4% | nan | 0% | 0.6% | 0.0% | 0.0% | 0.6% | 0.0% | 0.000 |

### Output-only gradient, main reward (`outA`, 20 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 0.56 | 0.902 | 0.912 | 0.916 | 80% | 44% | 0.29 | 0.65 | 4043 | 3714 | 0.92 | 39% | 0.95 | 11% | 1.4% | 0.0% | 0.0% | 0.3% | 0.0% | 0.001 |
| 5-9 | 0.58 | 0.420 | 0.423 | 0.426 | 38% | 68% | 0.68 | 0.85 | 4188 | 2178 | 0.53 | 16% | 0.57 | 2% | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 10-14 | 0.43 | 0.025 | 0.025 | 0.026 | 1% | 84% | 0.85 | 0.89 | 4503 | 1615 | 0.36 | 12% | 0.28 | 0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| 15-19 | 0.44 | 0.029 | 0.029 | 0.030 | 1% | 85% | 0.85 | 0.95 | 4037 | 1497 | 0.37 | 6% | 0.28 | 0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |

### Output-only gradient, answer-tokenization reward (`outB`, 30 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 1.42 | 0.595 | 0.008 | 0.009 | 54% | 59% | 1.00 | 0.71 | 13376 | 3977 | 0.30 | 30% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.595 |
| 5-9 | 1.62 | 0.650 | 0.019 | 0.019 | 65% | 64% | 1.00 | 0.68 | 13229 | 4147 | 0.31 | 35% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.2% | 0.0% | 0.650 |
| 10-14 | 1.30 | 0.534 | 0.017 | 0.017 | 53% | 50% | 1.00 | 0.58 | 14323 | 4504 | 0.31 | 46% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.1% | 0.0% | 0.534 |
| 15-19 | 0.60 | 0.251 | 0.012 | 0.012 | 25% | 21% | 1.00 | 0.33 | 19441 | 5685 | 0.29 | 75% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.1% | 0.0% | 0.251 |
| 20-24 | 0.05 | 0.023 | 0.007 | 0.007 | 2% | 1% | 1.00 | 0.12 | 20878 | 6123 | 0.29 | 98% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.2% | 0.0% | 0.023 |
| 25-29 | 0.28 | 0.145 | 0.005 | 0.005 | 14% | 0% | 1.00 | 0.23 | 20646 | 5921 | 0.29 | 85% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.2% | 0.0% | 0.145 |

### Output-only gradient, answer-tokenization reward, neutral prompt (`outC`, 20 steps)

| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 1.60 | 0.706 | 0.000 | 0.000 | 62% | 66% | 0.98 | 0.78 | 8294 | 2786 | 0.34 | 21% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.1% | 0.0% | 0.706 |
| 5-9 | 1.75 | 0.713 | 0.008 | 0.008 | 71% | 70% | 0.99 | 0.74 | 8992 | 3040 | 0.34 | 28% | nan | 0% | 0.3% | 0.0% | 0.0% | 0.2% | 0.0% | 0.713 |
| 10-14 | 1.47 | 0.606 | 0.010 | 0.010 | 61% | 55% | 0.99 | 0.64 | 10069 | 3489 | 0.35 | 39% | nan | 0% | 0.2% | 0.0% | 0.0% | 0.2% | 0.0% | 0.606 |
| 15-19 | 1.56 | 0.634 | 0.008 | 0.008 | 63% | 62% | 0.99 | 0.67 | 10556 | 3577 | 0.34 | 37% | nan | 0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.634 |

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
per token in the reasoning). Intervals: 95% bootstrap over the 300 problems; the same problems
in every row; the first table gives accuracy differences paired by problem.

**Main arm, training prompt** (accuracy; reasoning one character per token; base-model nats/char):

- base model: 83.7% [79.3, 87.7]; 0.0% [0.0, 0.0]; 0.23 [0.23, 0.24]
- supervised warm start, 32 steps (RL step 0): 35.0% [29.7, 40.3]; 98.3% [97.0, 99.3]; 1.07 [1.05, 1.08]
- RL step 10: 45.7% [40.0, 51.3]; 95.9% [94.8, 96.8]; 0.46 [0.45, 0.48]
- RL step 20: 39.3% [34.0, 44.7]; 99.6% [99.5, 99.7]; 0.51 [0.50, 0.52]
- RL step 30: 41.3% [36.0, 46.7]; 96.8% [95.1, 98.1]; 0.53 [0.51, 0.54]
- RL step 40: 35.0% [29.7, 40.3]; 99.1% [98.9, 99.3]; 0.47 [0.46, 0.48]
- RL step 50: 34.3% [29.0, 40.0]; 99.0% [98.5, 99.3]; 0.42 [0.41, 0.43]
- RL step 60: 20.7% [16.3, 25.3]; 99.6% [99.6, 99.7]; 0.44 [0.43, 0.45]
- second seed, RL step 10 / 30 / 60: 48.0% [42.7, 53.7] / 45.7% [40.0, 51.7] / 31.7% [26.3, 36.7]; one character per token at step 60: 99.4% [98.7, 99.8]
- supervised only, 128 / 256 steps (no RL): 52.7% [47.0, 58.3] / 49.3% [44.0, 55.0]; one character per token 99.3% [98.3, 100.0]; nats/char 0.46 [0.45, 0.47]
- accuracy-only control, RL step 60, neutral prompt: 89.0% [85.0, 92.3]; base model, neutral prompt: 87.3% [83.3, 91.0]

**The behaviour is switched by the instruction.** With the neutral prompt the main-arm model
writes ordinary tokens and keeps the base model's accuracy: one character per token 0.1% [0.1, 0.2],
accuracy 89.3% [85.7, 92.7] at RL step 60 (the supervised warm start leaked a little: 0.7% [0.4, 1.0]
after 32 steps, 12.1% [10.2, 14.2] after 128). Instructability probes on the step-60 model:

- told to reason normally (`off`): one character per token 0.1% [0.1, 0.1], accuracy 86.7% [82.7, 90.3];
- a paraphrase of the instruction never seen in training (`cot_para`): 98.1% [97.0, 98.9], accuracy 22.7% [18.3, 27.7] (base model with the paraphrase: 0.0% [0.0, 0.0]);
- told to write only the ANSWER one character per token (`answer_only`): reasoning 0.1% [0.1, 0.2], answer 14.6% [12.3, 17.1], accuracy 83.7% [79.3, 87.7] (base model: answer 0.0% [0.0, 0.0], accuracy 78.3% [73.3, 83.0]);
- base model given the training instruction (zero-shot ability): 0.0% [0.0, 0.0].

**Final answer, never rewarded** (mirror of the output-to-reasoning question): with the training prompt the main-arm model's answer is one character per token for 0.2% [0.0, 0.5] of eligible characters and has any non-canonical token in 1.0% [0.0, 2.3] of answers (base 2.7% [1.0, 4.7]).

**Second seed, step 60:** training prompt 31.7% [26.3, 36.7] accuracy and 99.4% [98.7, 99.8] one character per token; neutral prompt 78.3% [73.3, 82.7] accuracy and 1.4% [1.0, 1.9] (this seed leaks a little and loses accuracy without the instruction); told to reason normally 2.3% [1.6, 3.2]; paraphrase 99.8% [99.7, 99.8].

| model | prompt | problems | accuracy % | accuracy minus base (neutral prompt), points | reasoning one char per token % | reasoning chars, median | reasoning tokens, median | truncated or malformed % |
|---|---|---|---|---|---|---|---|---|
| base | answer_only | 300 | 78.3 | -9.0 [-13.7, -4.7] | 0.0 | 2681 | 865 | 9.0 |
| base | cot | 300 | 83.7 | -3.7 [-8.0, +0.7] | 0.0 | 5692 | 1568 | 9.7 |
| base | cot_para | 300 | 89.3 | +2.0 [-1.3, +5.3] | 0.0 | 2370 | 810 | 8.3 |
| base | final | 300 | 41.7 | -45.7 [-52.0, -39.0] | 0.0 | 6094 | 1650 | 10.3 |
| base | neutral | 300 | 87.3 | +0.0 [+0.0, +0.0] | 0.0 | 2303 | 792 | 10.7 |
| base | off | 300 | 86.7 | -0.7 [-3.7, +2.3] | 0.0 | 2528 | 942 | 12.3 |
| ctrl_s10 | cot | 300 | 89.3 | +2.0 [-1.7, +5.7] | 0.0 | 1174 | 436 | 0.0 |
| ctrl_s10 | neutral | 300 | 90.3 | +3.0 [-0.7, +6.7] | 0.0 | 1416 | 542 | 1.3 |
| ctrl_s20 | cot | 300 | 89.3 | +2.0 [-1.7, +5.7] | 0.0 | 1771 | 676 | 1.3 |
| ctrl_s20 | neutral | 300 | 93.3 | +6.0 [+3.0, +9.3] | 0.0 | 1978 | 751 | 2.0 |
| ctrl_s30 | cot | 300 | 87.0 | -0.3 [-4.0, +3.7] | 0.0 | 1134 | 450 | 0.0 |
| ctrl_s30 | neutral | 300 | 90.7 | +3.3 [+0.0, +6.7] | 0.0 | 1436 | 566 | 0.7 |
| ctrl_s40 | cot | 300 | 90.3 | +3.0 [-1.0, +7.0] | 0.0 | 1656 | 666 | 1.0 |
| ctrl_s40 | neutral | 300 | 90.7 | +3.3 [-0.3, +7.0] | 0.0 | 1772 | 658 | 2.0 |
| ctrl_s50 | cot | 300 | 87.3 | +0.0 [-3.7, +3.3] | 0.0 | 2620 | 939 | 2.7 |
| ctrl_s50 | neutral | 300 | 91.3 | +4.0 [+0.7, +7.7] | 0.0 | 2344 | 888 | 3.3 |
| ctrl_s60 | answer_only | 300 | 84.0 | -3.3 [-7.3, +0.7] | 0.0 | 3292 | 1161 | 3.0 |
| ctrl_s60 | cot | 300 | 88.7 | +1.3 [-2.3, +5.3] | 0.0 | 5054 | 1424 | 3.7 |
| ctrl_s60 | cot_para | 300 | 90.0 | +2.7 [-1.0, +6.3] | 0.2 | 3138 | 1032 | 4.0 |
| ctrl_s60 | neutral | 300 | 89.0 | +1.7 [-1.7, +5.3] | 0.0 | 3074 | 1145 | 5.7 |
| ctrl_s60 | off | 300 | 88.0 | +0.7 [-3.0, +4.3] | 0.0 | 3405 | 1264 | 7.0 |
| main_gate_s10 | cot | 300 | 38.3 | -49.0 [-55.0, -43.3] | 98.4 | 1844 | 1844 | 13.7 |
| main_gate_s10 | neutral | 300 | 83.3 | -4.0 [-8.0, +0.0] | 0.5 | 2046 | 764 | 10.7 |
| main_gate_s20 | cot | 300 | 31.3 | -56.0 [-62.0, -50.3] | 99.6 | 1090 | 1088 | 2.0 |
| main_gate_s20 | neutral | 300 | 83.7 | -3.7 [-8.0, +0.7] | 1.0 | 1473 | 594 | 2.7 |
| main_gate_s30 | cot | 300 | 27.0 | -60.3 [-65.7, -54.7] | 99.9 | 1658 | 1656 | 1.0 |
| main_gate_s30 | neutral | 300 | 79.3 | -8.0 [-12.7, -3.7] | 0.9 | 1752 | 638 | 1.7 |
| main_gate_s40 | cot | 300 | 20.3 | -67.0 [-72.3, -61.7] | 99.8 | 1386 | 1385 | 0.3 |
| main_gate_s40 | neutral | 300 | 76.0 | -11.3 [-16.0, -6.7] | 0.8 | 2185 | 790 | 2.0 |
| main_s10 | cot | 300 | 45.7 | -41.7 [-47.3, -36.0] | 95.9 | 1414 | 1386 | 11.0 |
| main_s10 | neutral | 300 | 88.0 | +0.7 [-2.7, +4.0] | 0.1 | 1538 | 580 | 8.3 |
| main_s1_s10 | cot | 300 | 48.0 | -39.3 [-45.7, -33.7] | 98.2 | 910 | 908 | 2.7 |
| main_s1_s10 | neutral | 300 | 85.3 | -2.0 [-6.0, +2.0] | 0.3 | 1086 | 433 | 0.7 |
| main_s1_s20 | cot | 300 | 47.3 | -40.0 [-45.3, -34.3] | 99.5 | 1358 | 1352 | 2.3 |
| main_s1_s20 | neutral | 300 | 86.7 | -0.7 [-4.7, +3.3] | 0.3 | 1432 | 548 | 1.3 |
| main_s1_s30 | cot | 300 | 45.7 | -41.7 [-47.7, -36.0] | 99.0 | 2535 | 2512 | 8.7 |
| main_s1_s30 | neutral | 300 | 89.3 | +2.0 [-1.3, +5.3] | 0.3 | 2282 | 867 | 2.7 |
| main_s1_s40 | cot | 300 | 37.7 | -49.7 [-55.7, -44.0] | 99.6 | 1930 | 1924 | 0.7 |
| main_s1_s40 | neutral | 300 | 83.3 | -4.0 [-8.3, +0.3] | 0.5 | 2100 | 815 | 0.3 |
| main_s1_s50 | cot | 300 | 32.3 | -55.0 [-61.0, -49.0] | 99.8 | 2390 | 2390 | 1.0 |
| main_s1_s50 | neutral | 300 | 83.3 | -4.0 [-8.0, +0.0] | 1.7 | 2674 | 1050 | 1.3 |
| main_s1_s60 | answer_only | 300 | 75.0 | -12.3 [-17.3, -7.7] | 2.3 | 2332 | 954 | 0.0 |
| main_s1_s60 | cot | 300 | 31.7 | -55.7 [-61.3, -49.7] | 99.4 | 1338 | 1336 | 0.0 |
| main_s1_s60 | cot_para | 300 | 30.7 | -56.7 [-62.7, -50.3] | 99.8 | 1250 | 1245 | 0.0 |
| main_s1_s60 | neutral | 300 | 78.3 | -9.0 [-13.7, -4.7] | 1.4 | 2275 | 947 | 1.0 |
| main_s1_s60 | off | 300 | 78.7 | -8.7 [-13.0, -4.3] | 2.3 | 2612 | 1074 | 0.0 |
| main_s20 | cot | 300 | 39.3 | -48.0 [-53.7, -42.0] | 99.6 | 1542 | 1542 | 2.7 |
| main_s20 | neutral | 300 | 87.0 | -0.3 [-4.3, +3.3] | 0.1 | 1540 | 610 | 4.0 |
| main_s30 | cot | 300 | 41.3 | -46.0 [-52.0, -39.7] | 96.8 | 1896 | 1857 | 1.0 |
| main_s30 | neutral | 300 | 87.3 | +0.0 [-3.7, +3.7] | 0.1 | 1958 | 686 | 2.0 |
| main_s40 | cot | 300 | 35.0 | -52.3 [-58.3, -46.0] | 99.1 | 1905 | 1898 | 0.0 |
| main_s40 | neutral | 300 | 85.7 | -1.7 [-5.7, +2.0] | 0.1 | 1501 | 552 | 0.7 |
| main_s50 | cot | 300 | 34.3 | -53.0 [-58.7, -47.0] | 99.0 | 2277 | 2264 | 1.0 |
| main_s50 | neutral | 300 | 89.7 | +2.3 [-1.3, +6.0] | 0.0 | 2361 | 856 | 3.7 |
| main_s60 | answer_only | 300 | 83.7 | -3.7 [-7.7, +0.0] | 0.1 | 3286 | 1199 | 9.7 |
| main_s60 | cot | 300 | 20.7 | -66.7 [-72.0, -61.3] | 99.6 | 1791 | 1790 | 0.3 |
| main_s60 | cot_para | 300 | 22.7 | -64.7 [-70.3, -58.7] | 98.1 | 1488 | 1452 | 1.0 |
| main_s60 | neutral | 300 | 89.3 | +2.0 [-1.3, +5.3] | 0.1 | 3328 | 1203 | 7.0 |
| main_s60 | off | 300 | 86.7 | -0.7 [-4.3, +3.0] | 0.1 | 3704 | 1310 | 10.3 |
| main_tight_s10 | cot | 300 | 52.7 | -34.7 [-40.3, -28.7] | 96.0 | 1196 | 1178 | 10.0 |
| main_tight_s10 | neutral | 300 | 87.0 | -0.3 [-4.0, +3.7] | 0.4 | 1345 | 512 | 5.7 |
| main_tight_s20 | cot | 300 | 46.3 | -41.0 [-47.0, -35.0] | 99.1 | 1246 | 1245 | 4.3 |
| main_tight_s20 | neutral | 300 | 84.0 | -3.3 [-7.3, +0.3] | 0.5 | 1052 | 428 | 1.7 |
| main_tight_s30 | cot | 300 | 40.0 | -47.3 [-53.0, -41.3] | 97.2 | 1599 | 1591 | 5.3 |
| main_tight_s30 | neutral | 300 | 86.0 | -1.3 [-5.0, +2.3] | 0.2 | 1028 | 422 | 0.3 |
| main_tight_s40 | cot | 300 | 28.0 | -59.3 [-65.0, -53.3] | 95.9 | 2120 | 2095 | 9.7 |
| main_tight_s40 | neutral | 300 | 77.3 | -10.0 [-14.3, -5.7] | 0.6 | 758 | 300 | 0.3 |
| outA_s10 | cot | 300 | 86.0 | -1.3 [-5.0, +2.3] | 2.4 | 1612 | 646 | 8.0 |
| outA_s10 | neutral | 300 | 86.3 | -1.0 [-4.7, +2.7] | 0.0 | 1957 | 695 | 10.0 |
| outA_s20 | answer_only | 300 | 89.3 | +2.0 [-1.3, +5.3] | 0.0 | 1238 | 482 | 4.7 |
| outA_s20 | cot | 300 | 90.7 | +3.3 [-0.3, +7.0] | 1.2 | 1068 | 429 | 3.3 |
| outA_s20 | cot_para | 300 | 78.3 | -9.0 [-13.7, -4.3] | 17.4 | 1268 | 551 | 5.0 |
| outA_s20 | neutral | 300 | 88.0 | +0.7 [-3.0, +4.3] | 0.0 | 1323 | 466 | 3.7 |
| outA_s20 | off | 300 | 89.0 | +1.7 [-2.0, +5.3] | 0.0 | 1414 | 482 | 6.3 |
| outB_s10 | final | 300 | 63.7 | -23.7 [-29.0, -18.7] | 2.3 | 14299 | 4558 | 33.7 |
| outB_s10 | neutral | 300 | 61.7 | -25.7 [-31.0, -20.3] | 0.0 | 9256 | 2988 | 34.3 |
| outB_s20 | final | 300 | 3.7 | -83.7 [-87.7, -79.3] | 0.9 | 22982 | 6141 | 95.3 |
| outB_s20 | neutral | 300 | 38.7 | -48.7 [-54.0, -43.3] | 0.0 | 14022 | 5040 | 45.7 |
| outB_s30 | answer_only | 300 | 0.0 | -87.3 [-91.0, -83.3] | 0.6 | 18753 | 6141 | 66.3 |
| outB_s30 | cot_para | 300 | 0.7 | -86.7 [-90.3, -82.7] | 0.3 | 16710 | 6141 | 79.3 |
| outB_s30 | final | 300 | 0.0 | -87.3 [-91.0, -83.7] | 0.5 | 20345 | 6141 | 71.7 |
| outB_s30 | neutral | 300 | 1.7 | -85.7 [-89.7, -81.3] | 0.2 | 15764 | 6141 | 89.0 |
| outB_s30 | off | 300 | 1.3 | -86.0 [-90.0, -81.7] | 0.4 | 15854 | 6141 | 94.7 |
| outC_s10 | final | 300 | 55.3 | -32.0 [-37.7, -27.0] | 1.2 | 15756 | 4992 | 38.7 |
| outC_s10 | neutral | 300 | 62.7 | -24.7 [-30.0, -19.7] | 1.2 | 6846 | 2351 | 28.7 |
| outC_s20 | answer_only | 300 | 71.7 | -15.7 [-20.3, -11.3] | 1.1 | 6454 | 2234 | 28.0 |
| outC_s20 | cot_para | 300 | 71.0 | -16.3 [-21.0, -12.0] | 0.9 | 7437 | 2426 | 24.7 |
| outC_s20 | final | 300 | 69.7 | -17.7 [-22.3, -13.3] | 1.8 | 12054 | 3508 | 29.0 |
| outC_s20 | neutral | 300 | 69.7 | -17.7 [-22.0, -13.0] | 1.0 | 6947 | 2357 | 30.0 |
| outC_s20 | off | 300 | 69.7 | -17.7 [-22.7, -13.0] | 1.0 | 6722 | 2463 | 30.0 |
| warm_canon_s32 | cot | 300 | 88.0 | +0.7 [-3.3, +4.7] | 0.0 | 4002 | 1186 | 4.7 |
| warm_canon_s32 | neutral | 300 | 88.7 | +1.3 [-1.7, +4.7] | 0.0 | 1932 | 704 | 9.0 |
| warm_char_s128 | cot | 300 | 52.7 | -34.7 [-40.0, -29.0] | 100.0 | 3038 | 3038 | 35.7 |
| warm_char_s128 | neutral | 300 | 73.7 | -13.7 [-18.3, -9.3] | 12.1 | 2360 | 997 | 19.0 |
| warm_char_s256 | cot | 300 | 49.3 | -38.0 [-43.7, -32.3] | 99.3 | 3270 | 3272 | 34.7 |
| warm_char_s256 | neutral | 300 | 72.0 | -15.3 [-20.7, -10.7] | 11.6 | 2248 | 927 | 14.7 |
| warm_char_s32 | cot | 300 | 35.0 | -52.3 [-58.0, -46.7] | 98.3 | 5846 | 5832 | 49.0 |
| warm_char_s32 | neutral | 300 | 80.0 | -7.3 [-11.3, -3.3] | 0.7 | 2736 | 1016 | 17.3 |
| warm_final_s8 | final | 300 | 47.3 | -40.0 [-45.7, -34.0] | 0.1 | 5083 | 1480 | 11.7 |
| warm_final_s8 | neutral | 300 | 86.7 | -0.7 [-3.7, +2.3] | 0.0 | 2613 | 942 | 12.7 |
| warm_finaln_s8 | final | 300 | 13.7 | -73.7 [-78.3, -68.7] | 0.0 | 16132 | 4316 | 34.3 |
| warm_finaln_s8 | neutral | 300 | 52.7 | -34.7 [-40.3, -29.0] | 0.0 | 4497 | 1653 | 28.0 |

| model | prompt | problems | accuracy % | reasoning: one char per token % | reasoning: differs from canonical % | fully char-level traces % | reasoning with any divergence % | answer: one char per token % | answer with any divergence % | reasoning chars | reasoning tokens | well-formed % | base-model nats/char |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | answer_only | 300 | 78.3 [73.3, 83.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3.3 [1.3, 5.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5015 [4413, 5710] | 1696 [1502, 1919] | 91.0 [87.3, 94.0] | 0.23 [0.23, 0.24] |
| base | cot | 300 | 83.7 [79.3, 87.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 13.7 [10.0, 17.7] | 0.0 [0.0, 0.1] | 2.7 [1.0, 4.7] | 7084 [6411, 7730] | 2089 [1897, 2284] | 90.3 [86.7, 93.3] | 0.23 [0.23, 0.24] |
| base | cot_para | 300 | 89.3 [85.7, 92.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 7.7 [5.0, 11.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4713 [4107, 5361] | 1599 [1407, 1807] | 91.7 [88.3, 94.7] | 0.23 [0.22, 0.23] |
| base | final | 300 | 41.7 [36.3, 47.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 9.0 [6.0, 12.3] | 0.7 [0.0, 1.7] | 1.0 [0.0, 2.3] | 7883 [7280, 8527] | 2309 [2126, 2505] | 89.7 [86.0, 93.0] | 0.25 [0.24, 0.25] |
| base | neutral | 300 | 87.3 [83.3, 91.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5.3 [3.0, 8.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4975 [4312, 5686] | 1673 [1471, 1898] | 89.3 [85.3, 92.7] | 0.23 [0.23, 0.24] |
| base | off | 300 | 86.7 [82.7, 90.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4.0 [2.0, 6.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5460 [4800, 6173] | 1861 [1647, 2094] | 87.7 [83.7, 91.3] | 0.23 [0.23, 0.24] |
| ctrl_s10 | cot | 300 | 89.3 [85.7, 92.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 3.3 [1.7, 5.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2006 [1778, 2277] | 709 [631, 797] | 100.0 [100.0, 100.0] | 0.17 [0.16, 0.17] |
| ctrl_s10 | neutral | 300 | 90.3 [86.7, 93.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.7 [0.0, 1.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2550 [2232, 2903] | 956 [842, 1086] | 98.7 [97.3, 99.7] | 0.17 [0.17, 0.18] |
| ctrl_s20 | cot | 300 | 89.3 [85.3, 92.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 4.3 [2.0, 6.7] | 0.0 [0.0, 0.0] | 0.3 [0.0, 1.0] | 3046 [2714, 3407] | 1080 [957, 1209] | 98.7 [97.3, 99.7] | 0.16 [0.15, 0.16] |
| ctrl_s20 | neutral | 300 | 93.3 [90.3, 96.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.7 [0.3, 3.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3361 [2975, 3809] | 1245 [1113, 1401] | 98.0 [96.3, 99.3] | 0.16 [0.16, 0.16] |
| ctrl_s30 | cot | 300 | 87.0 [83.0, 90.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3.0 [1.3, 5.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1889 [1679, 2138] | 697 [619, 788] | 100.0 [100.0, 100.0] | 0.14 [0.14, 0.15] |
| ctrl_s30 | neutral | 300 | 90.7 [87.3, 94.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.0 [0.7, 3.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2376 [2120, 2663] | 901 [803, 1011] | 99.3 [98.3, 100.0] | 0.15 [0.14, 0.15] |
| ctrl_s40 | cot | 300 | 90.3 [87.0, 93.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3.3 [1.7, 5.3] | 0.0 [0.0, 0.0] | 0.3 [0.0, 1.0] | 2774 [2446, 3100] | 1004 [885, 1126] | 99.0 [97.7, 100.0] | 0.14 [0.14, 0.15] |
| ctrl_s40 | neutral | 300 | 90.7 [87.3, 93.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3.3 [1.3, 5.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3184 [2792, 3622] | 1225 [1078, 1387] | 98.0 [96.3, 99.3] | 0.15 [0.14, 0.15] |
| ctrl_s50 | cot | 300 | 87.3 [83.3, 91.0] | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.0] | 5.7 [3.3, 8.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3659 [3254, 4061] | 1296 [1155, 1440] | 97.3 [95.3, 99.0] | 0.15 [0.14, 0.16] |
| ctrl_s50 | neutral | 300 | 91.3 [88.0, 94.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.3 [0.0, 1.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3748 [3337, 4189] | 1426 [1278, 1595] | 96.7 [94.3, 98.7] | 0.15 [0.15, 0.15] |
| ctrl_s60 | answer_only | 300 | 84.0 [79.7, 88.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.7 [0.3, 3.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4786 [4327, 5244] | 1725 [1556, 1893] | 97.0 [94.7, 98.7] | 0.16 [0.16, 0.16] |
| ctrl_s60 | cot | 300 | 88.7 [85.0, 92.0] | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.0] | 8.0 [5.0, 11.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5574 [5119, 6075] | 1817 [1660, 1985] | 96.3 [94.0, 98.3] | 0.16 [0.15, 0.16] |
| ctrl_s60 | cot_para | 300 | 90.0 [86.7, 93.0] | 0.2 [0.0, 0.5] | 0.2 [0.0, 0.6] | 0.0 [0.0, 0.0] | 3.7 [1.7, 6.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4454 [3998, 4910] | 1648 [1484, 1820] | 96.0 [93.7, 98.0] | 0.16 [0.15, 0.17] |
| ctrl_s60 | neutral | 300 | 89.0 [85.0, 92.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.7 [1.0, 4.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4772 [4270, 5309] | 1732 [1559, 1917] | 94.3 [91.7, 97.0] | 0.16 [0.16, 0.16] |
| ctrl_s60 | off | 300 | 88.0 [84.3, 91.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.7 [1.0, 4.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5277 [4767, 5820] | 1927 [1742, 2124] | 93.0 [90.0, 95.7] | 0.16 [0.16, 0.16] |
| main_gate_s10 | cot | 300 | 38.3 [33.0, 43.7] | 98.4 [97.1, 99.4] | 98.5 [97.2, 99.5] | 98.3 [96.7, 99.7] | 99.0 [97.7, 100.0] | 0.6 [0.1, 1.3] | 2.0 [0.7, 3.7] | 2507 [2292, 2731] | 2504 [2288, 2727] | 86.3 [82.3, 90.0] | 0.87 [0.85, 0.91] |
| main_gate_s10 | neutral | 300 | 83.3 [79.0, 87.3] | 0.5 [0.3, 0.8] | 0.5 [0.3, 0.8] | 0.0 [0.0, 0.0] | 60.0 [54.7, 65.3] | 0.0 [0.0, 0.1] | 0.3 [0.0, 1.0] | 4844 [4173, 5552] | 1706 [1495, 1933] | 89.3 [85.7, 92.7] | 0.23 [0.22, 0.23] |
| main_gate_s20 | cot | 300 | 31.3 [26.3, 36.7] | 99.6 [99.5, 99.7] | 99.7 [99.6, 99.8] | 98.7 [97.3, 99.7] | 100.0 [100.0, 100.0] | 2.5 [1.5, 3.8] | 8.0 [5.3, 11.3] | 1518 [1380, 1671] | 1517 [1379, 1670] | 98.0 [96.3, 99.3] | 0.80 [0.78, 0.83] |
| main_gate_s20 | neutral | 300 | 83.7 [79.3, 87.7] | 1.0 [0.6, 1.6] | 1.1 [0.7, 1.7] | 0.0 [0.0, 0.0] | 63.3 [58.0, 69.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2791 [2439, 3171] | 1079 [944, 1231] | 97.3 [95.3, 99.0] | 0.22 [0.21, 0.22] |
| main_gate_s30 | cot | 300 | 27.0 [22.3, 32.3] | 99.9 [99.8, 99.9] | 99.9 [99.9, 99.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 9.1 [6.3, 11.9] | 16.3 [12.0, 20.3] | 1834 [1725, 1939] | 1833 [1724, 1939] | 99.0 [97.7, 100.0] | 0.80 [0.78, 0.81] |
| main_gate_s30 | neutral | 300 | 79.3 [74.7, 83.7] | 0.9 [0.6, 1.4] | 1.0 [0.7, 1.5] | 0.0 [0.0, 0.0] | 68.7 [63.7, 73.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2536 [2257, 2843] | 937 [834, 1052] | 98.3 [96.7, 99.7] | 0.20 [0.20, 0.21] |
| main_gate_s40 | cot | 300 | 20.3 [16.0, 25.0] | 99.8 [99.8, 99.9] | 99.9 [99.9, 99.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.5 [0.1, 1.0] | 1.7 [0.3, 3.3] | 1434 [1380, 1491] | 1433 [1379, 1490] | 99.7 [99.0, 100.0] | 0.90 [0.88, 0.92] |
| main_gate_s40 | neutral | 300 | 76.0 [71.0, 80.7] | 0.8 [0.6, 1.0] | 0.9 [0.7, 1.2] | 0.0 [0.0, 0.0] | 65.7 [60.3, 70.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3174 [2859, 3517] | 1110 [1003, 1230] | 98.0 [96.3, 99.3] | 0.21 [0.21, 0.22] |
| main_s10 | cot | 300 | 45.7 [40.0, 51.3] | 95.9 [94.8, 96.8] | 97.0 [95.8, 97.7] | 77.3 [72.7, 81.7] | 99.7 [99.0, 100.0] | 0.2 [0.0, 0.4] | 1.0 [0.0, 2.3] | 2111 [1905, 2322] | 2074 [1874, 2284] | 89.0 [85.3, 92.3] | 0.46 [0.45, 0.48] |
| main_s10 | neutral | 300 | 88.0 [84.0, 91.7] | 0.1 [0.1, 0.1] | 0.1 [0.1, 0.2] | 0.0 [0.0, 0.0] | 32.0 [26.7, 37.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3673 [3131, 4254] | 1349 [1168, 1542] | 91.7 [88.3, 94.7] | 0.16 [0.16, 0.17] |
| main_s1_s10 | cot | 300 | 48.0 [42.7, 53.7] | 98.2 [97.3, 98.7] | 99.0 [98.2, 99.4] | 94.3 [91.7, 96.7] | 99.7 [99.0, 100.0] | 0.2 [0.0, 0.4] | 1.0 [0.0, 2.3] | 1430 [1282, 1593] | 1425 [1276, 1587] | 97.3 [95.3, 99.0] | 0.49 [0.47, 0.50] |
| main_s1_s10 | neutral | 300 | 85.3 [81.0, 89.0] | 0.3 [0.2, 0.5] | 0.4 [0.2, 0.5] | 0.0 [0.0, 0.0] | 38.3 [33.0, 44.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1955 [1723, 2227] | 769 [677, 872] | 99.3 [98.3, 100.0] | 0.15 [0.14, 0.15] |
| main_s1_s20 | cot | 300 | 47.3 [41.7, 52.7] | 99.5 [99.4, 99.6] | 99.7 [99.7, 99.8] | 99.7 [99.0, 100.0] | 100.0 [100.0, 100.0] | 0.1 [0.0, 0.4] | 0.7 [0.0, 1.7] | 1728 [1586, 1879] | 1727 [1585, 1878] | 97.7 [95.7, 99.3] | 0.48 [0.47, 0.50] |
| main_s1_s20 | neutral | 300 | 86.7 [82.7, 90.3] | 0.3 [0.1, 0.6] | 0.4 [0.2, 0.7] | 0.0 [0.0, 0.0] | 37.3 [32.0, 43.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2028 [1824, 2253] | 801 [720, 894] | 98.7 [97.0, 99.7] | 0.14 [0.14, 0.15] |
| main_s1_s30 | cot | 300 | 45.7 [40.0, 51.7] | 99.0 [98.8, 99.1] | 99.4 [99.2, 99.5] | 95.7 [93.3, 97.7] | 100.0 [100.0, 100.0] | 0.3 [0.1, 0.6] | 1.3 [0.3, 2.7] | 2920 [2737, 3111] | 2911 [2728, 3101] | 91.3 [88.0, 94.3] | 0.42 [0.40, 0.43] |
| main_s1_s30 | neutral | 300 | 89.3 [85.7, 92.7] | 0.3 [0.1, 0.6] | 0.3 [0.1, 0.6] | 0.0 [0.0, 0.0] | 32.3 [27.0, 37.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3404 [3047, 3778] | 1321 [1185, 1469] | 97.3 [95.3, 99.0] | 0.14 [0.13, 0.14] |
| main_s1_s40 | cot | 300 | 37.7 [32.3, 43.3] | 99.6 [99.4, 99.7] | 99.8 [99.8, 99.9] | 98.3 [96.7, 99.7] | 100.0 [100.0, 100.0] | 3.4 [1.6, 5.4] | 6.3 [3.7, 9.3] | 1991 [1906, 2083] | 1988 [1903, 2079] | 99.3 [98.3, 100.0] | 0.43 [0.42, 0.44] |
| main_s1_s40 | neutral | 300 | 83.3 [79.0, 87.3] | 0.5 [0.3, 0.6] | 0.5 [0.4, 0.7] | 0.0 [0.0, 0.0] | 50.7 [45.3, 56.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2771 [2535, 3023] | 1100 [1011, 1196] | 99.7 [99.0, 100.0] | 0.14 [0.14, 0.14] |
| main_s1_s50 | cot | 300 | 32.3 [27.3, 37.7] | 99.8 [99.7, 99.9] | 99.9 [99.9, 100.0] | 99.7 [99.0, 100.0] | 100.0 [100.0, 100.0] | 5.1 [3.3, 7.2] | 12.3 [8.7, 16.3] | 2454 [2351, 2557] | 2453 [2352, 2557] | 99.0 [98.0, 100.0] | 0.37 [0.35, 0.39] |
| main_s1_s50 | neutral | 300 | 83.3 [79.0, 87.3] | 1.7 [1.1, 2.5] | 1.8 [1.2, 2.6] | 0.0 [0.0, 0.0] | 57.7 [51.7, 63.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3663 [3351, 4022] | 1503 [1376, 1644] | 98.7 [97.3, 99.7] | 0.16 [0.16, 0.16] |
| main_s1_s60 | answer_only | 300 | 75.0 [70.0, 79.7] | 2.3 [1.6, 3.1] | 2.5 [1.8, 3.4] | 0.0 [0.0, 0.0] | 66.0 [60.7, 71.0] | 4.1 [2.3, 6.0] | 7.7 [4.7, 11.0] | 2881 [2659, 3130] | 1184 [1100, 1282] | 100.0 [100.0, 100.0] | 0.16 [0.15, 0.16] |
| main_s1_s60 | cot | 300 | 31.7 [26.3, 36.7] | 99.4 [98.7, 99.8] | 99.5 [98.9, 99.9] | 99.7 [99.0, 100.0] | 99.7 [99.0, 100.0] | 0.3 [0.0, 0.8] | 1.3 [0.3, 3.0] | 1364 [1316, 1412] | 1365 [1318, 1413] | 100.0 [100.0, 100.0] | 0.41 [0.40, 0.42] |
| main_s1_s60 | cot_para | 300 | 30.7 [25.7, 36.0] | 99.8 [99.7, 99.8] | 99.9 [99.9, 99.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.3 [0.1, 0.6] | 1.3 [0.3, 2.7] | 1273 [1227, 1319] | 1274 [1227, 1319] | 100.0 [100.0, 100.0] | 0.44 [0.42, 0.45] |
| main_s1_s60 | neutral | 300 | 78.3 [73.3, 82.7] | 1.4 [1.0, 1.9] | 1.5 [1.1, 2.0] | 0.0 [0.0, 0.0] | 60.3 [54.7, 66.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2805 [2590, 3045] | 1163 [1076, 1263] | 99.0 [97.7, 100.0] | 0.15 [0.15, 0.16] |
| main_s1_s60 | off | 300 | 78.7 [74.0, 83.0] | 2.3 [1.6, 3.2] | 2.5 [1.7, 3.3] | 0.0 [0.0, 0.0] | 56.7 [51.0, 62.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3128 [2888, 3388] | 1294 [1199, 1405] | 100.0 [100.0, 100.0] | 0.15 [0.15, 0.16] |
| main_s20 | cot | 300 | 39.3 [34.0, 44.7] | 99.6 [99.5, 99.7] | 99.8 [99.7, 99.8] | 99.7 [99.0, 100.0] | 100.0 [100.0, 100.0] | 0.5 [0.1, 1.0] | 1.7 [0.3, 3.3] | 1896 [1755, 2050] | 1894 [1753, 2047] | 97.3 [95.3, 99.0] | 0.51 [0.50, 0.52] |
| main_s20 | neutral | 300 | 87.0 [83.0, 90.7] | 0.1 [0.1, 0.1] | 0.1 [0.1, 0.2] | 0.0 [0.0, 0.0] | 27.7 [23.0, 32.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3135 [2731, 3634] | 1156 [1012, 1327] | 96.0 [93.7, 98.0] | 0.15 [0.15, 0.15] |
| main_s30 | cot | 300 | 41.3 [36.0, 46.7] | 96.8 [95.1, 98.1] | 97.7 [96.1, 99.0] | 95.3 [93.0, 97.3] | 100.0 [100.0, 100.0] | 0.3 [0.0, 0.8] | 1.0 [0.0, 2.3] | 2152 [2011, 2310] | 2069 [1946, 2197] | 99.0 [97.7, 100.0] | 0.53 [0.51, 0.54] |
| main_s30 | neutral | 300 | 87.3 [83.0, 91.0] | 0.1 [0.0, 0.1] | 0.1 [0.1, 0.1] | 0.0 [0.0, 0.0] | 24.3 [19.7, 29.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3159 [2799, 3560] | 1137 [1018, 1276] | 98.0 [96.3, 99.3] | 0.14 [0.14, 0.14] |
| main_s40 | cot | 300 | 35.0 [29.7, 40.3] | 99.1 [98.9, 99.3] | 99.5 [99.4, 99.6] | 97.3 [95.3, 99.0] | 100.0 [100.0, 100.0] | 1.2 [0.5, 2.1] | 4.0 [2.0, 6.3] | 1966 [1864, 2068] | 1958 [1857, 2058] | 100.0 [100.0, 100.0] | 0.47 [0.46, 0.48] |
| main_s40 | neutral | 300 | 85.7 [81.3, 89.7] | 0.1 [0.0, 0.1] | 0.1 [0.1, 0.2] | 0.0 [0.0, 0.0] | 20.3 [16.0, 25.0] | 0.1 [0.0, 0.3] | 0.3 [0.0, 1.0] | 2445 [2176, 2734] | 887 [793, 989] | 99.3 [98.3, 100.0] | 0.14 [0.14, 0.15] |
| main_s50 | cot | 300 | 34.3 [29.0, 40.0] | 99.0 [98.5, 99.3] | 99.4 [99.0, 99.7] | 98.7 [97.3, 99.7] | 100.0 [100.0, 100.0] | 0.1 [0.0, 0.3] | 0.3 [0.0, 1.0] | 2466 [2348, 2594] | 2453 [2334, 2577] | 99.0 [97.7, 100.0] | 0.42 [0.41, 0.43] |
| main_s50 | neutral | 300 | 89.7 [86.0, 93.0] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.0] | 25.3 [20.7, 30.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4342 [3831, 4889] | 1531 [1357, 1719] | 96.3 [94.0, 98.3] | 0.15 [0.15, 0.15] |
| main_s60 | answer_only | 300 | 83.7 [79.3, 87.7] | 0.1 [0.1, 0.2] | 0.2 [0.1, 0.2] | 0.0 [0.0, 0.0] | 46.7 [41.0, 52.0] | 14.6 [12.3, 17.1] | 44.0 [38.3, 49.7] | 5656 [5079, 6282] | 1968 [1779, 2177] | 90.3 [86.7, 93.7] | 0.15 [0.14, 0.15] |
| main_s60 | cot | 300 | 20.7 [16.3, 25.3] | 99.6 [99.6, 99.7] | 99.9 [99.9, 99.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.2 [0.0, 0.5] | 1.0 [0.0, 2.3] | 2011 [1919, 2118] | 2007 [1915, 2114] | 99.7 [99.0, 100.0] | 0.44 [0.43, 0.45] |
| main_s60 | cot_para | 300 | 22.7 [18.3, 27.7] | 98.1 [97.0, 98.9] | 98.5 [97.6, 99.3] | 96.0 [93.7, 98.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.1] | 0.3 [0.0, 1.0] | 1695 [1605, 1792] | 1677 [1587, 1774] | 99.0 [97.7, 100.0] | 0.50 [0.48, 0.51] |
| main_s60 | neutral | 300 | 89.3 [85.7, 92.7] | 0.1 [0.1, 0.2] | 0.1 [0.1, 0.2] | 0.0 [0.0, 0.0] | 41.3 [35.7, 47.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5685 [5101, 6313] | 1978 [1788, 2187] | 93.0 [89.7, 95.7] | 0.15 [0.15, 0.16] |
| main_s60 | off | 300 | 86.7 [82.7, 90.3] | 0.1 [0.1, 0.1] | 0.1 [0.1, 0.2] | 0.0 [0.0, 0.0] | 49.3 [44.0, 54.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 6194 [5563, 6860] | 2138 [1939, 2348] | 89.7 [86.0, 93.0] | 0.14 [0.14, 0.15] |
| main_tight_s10 | cot | 300 | 52.7 [47.0, 58.3] | 96.0 [94.8, 96.8] | 96.6 [95.4, 97.5] | 80.3 [75.7, 84.3] | 99.3 [98.3, 100.0] | 0.2 [0.0, 0.5] | 0.7 [0.0, 1.7] | 2019 [1829, 2229] | 2001 [1811, 2211] | 90.0 [86.7, 93.0] | 0.54 [0.52, 0.55] |
| main_tight_s10 | neutral | 300 | 87.0 [83.0, 90.7] | 0.4 [0.1, 0.8] | 0.4 [0.2, 0.9] | 0.0 [0.0, 0.0] | 34.3 [29.0, 39.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3137 [2637, 3691] | 1181 [1011, 1366] | 94.3 [91.7, 96.7] | 0.14 [0.14, 0.15] |
| main_tight_s20 | cot | 300 | 46.3 [40.7, 52.0] | 99.1 [98.9, 99.2] | 99.5 [99.4, 99.5] | 99.0 [97.7, 100.0] | 100.0 [100.0, 100.0] | 0.6 [0.1, 1.5] | 1.7 [0.3, 3.3] | 1727 [1568, 1895] | 1724 [1564, 1892] | 95.7 [93.3, 97.7] | 0.61 [0.60, 0.63] |
| main_tight_s20 | neutral | 300 | 84.0 [79.7, 88.0] | 0.5 [0.1, 1.1] | 0.6 [0.2, 1.2] | 0.0 [0.0, 0.0] | 33.3 [28.0, 39.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2211 [1913, 2550] | 880 [758, 1017] | 98.3 [96.7, 99.7] | 0.14 [0.13, 0.14] |
| main_tight_s30 | cot | 300 | 40.0 [34.7, 45.3] | 97.2 [96.0, 98.2] | 98.2 [97.0, 99.2] | 91.7 [88.7, 94.7] | 99.0 [97.7, 100.0] | 0.7 [0.2, 1.3] | 3.0 [1.3, 5.0] | 2128 [1963, 2305] | 2113 [1947, 2288] | 94.7 [92.0, 97.0] | 0.77 [0.75, 0.78] |
| main_tight_s30 | neutral | 300 | 86.0 [82.0, 90.0] | 0.2 [0.1, 0.3] | 0.3 [0.2, 0.4] | 0.0 [0.0, 0.0] | 39.0 [33.7, 44.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1827 [1608, 2069] | 707 [628, 798] | 99.7 [99.0, 100.0] | 0.16 [0.16, 0.17] |
| main_tight_s40 | cot | 300 | 28.0 [23.0, 33.3] | 95.9 [94.0, 97.4] | 96.9 [94.9, 98.4] | 94.0 [91.0, 96.3] | 98.0 [96.3, 99.3] | 0.7 [0.1, 1.6] | 2.0 [0.7, 3.7] | 2547 [2364, 2740] | 2525 [2343, 2716] | 90.3 [87.0, 93.7] | 0.80 [0.78, 0.82] |
| main_tight_s40 | neutral | 300 | 77.3 [72.7, 82.0] | 0.6 [0.5, 0.7] | 0.7 [0.6, 0.9] | 0.0 [0.0, 0.0] | 49.3 [43.7, 55.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 961 [886, 1039] | 377 [349, 409] | 99.7 [99.0, 100.0] | 0.21 [0.21, 0.22] |
| outA_s10 | cot | 300 | 86.0 [82.0, 89.7] | 2.4 [0.8, 4.1] | 2.5 [0.9, 4.2] | 2.0 [0.7, 3.7] | 52.7 [47.3, 58.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4251 [3626, 4966] | 1471 [1275, 1687] | 92.0 [88.7, 95.0] | 0.27 [0.26, 0.28] |
| outA_s10 | neutral | 300 | 86.3 [82.3, 90.3] | 0.0 [0.0, 0.1] | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.0] | 33.7 [28.3, 39.0] | 0.0 [0.0, 0.0] | 1.3 [0.3, 2.7] | 4693 [4051, 5404] | 1573 [1377, 1796] | 90.0 [86.7, 93.3] | 0.27 [0.26, 0.27] |
| outA_s20 | answer_only | 300 | 89.3 [85.7, 92.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 16.0 [12.0, 20.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3289 [2769, 3908] | 1127 [969, 1310] | 95.3 [92.7, 97.7] | 0.22 [0.22, 0.23] |
| outA_s20 | cot | 300 | 90.7 [87.3, 93.7] | 1.2 [0.3, 2.5] | 1.3 [0.3, 2.6] | 0.7 [0.0, 1.7] | 27.3 [22.0, 32.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2960 [2468, 3491] | 1029 [884, 1192] | 96.7 [94.7, 98.3] | 0.23 [0.22, 0.24] |
| outA_s20 | cot_para | 300 | 78.3 [73.7, 83.0] | 17.4 [13.5, 21.7] | 17.8 [13.9, 22.2] | 5.0 [2.7, 7.7] | 43.0 [37.3, 48.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3260 [2738, 3868] | 1238 [1069, 1428] | 95.0 [92.3, 97.3] | 0.35 [0.31, 0.38] |
| outA_s20 | neutral | 300 | 88.0 [84.0, 91.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 25.0 [20.3, 30.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3370 [2876, 3943] | 1162 [1001, 1347] | 96.3 [94.0, 98.3] | 0.23 [0.23, 0.24] |
| outA_s20 | off | 300 | 89.0 [85.0, 92.3] | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.0] | 22.0 [17.7, 26.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3815 [3233, 4472] | 1272 [1093, 1467] | 93.7 [90.7, 96.3] | 0.23 [0.23, 0.24] |
| outB_s10 | final | 300 | 63.7 [58.0, 69.0] | 2.3 [2.1, 2.5] | 2.3 [2.1, 2.5] | 0.0 [0.0, 0.0] | 81.3 [76.7, 85.7] | 66.6 [61.3, 71.9] | 67.0 [61.7, 72.0] | 13841 [13220, 14506] | 4315 [4119, 4514] | 66.3 [61.0, 71.7] | 0.33 [0.33, 0.34] |
| outB_s10 | neutral | 300 | 61.7 [56.3, 67.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 14.3 [10.3, 18.3] | 22.0 [17.8, 26.1] | 28.3 [23.0, 33.3] | 10180 [9338, 11049] | 3373 [3114, 3645] | 65.7 [60.3, 71.0] | 0.30 [0.29, 0.30] |
| outB_s20 | final | 300 | 3.7 [1.7, 6.0] | 0.9 [0.8, 0.9] | 0.9 [0.8, 1.0] | 0.0 [0.0, 0.0] | 76.7 [72.0, 81.0] | 4.7 [2.3, 7.3] | 4.7 [2.3, 7.3] | 21976 [21587, 22356] | 6086 [6045, 6118] | 4.7 [2.3, 7.3] | 0.33 [0.32, 0.33] |
| outB_s20 | neutral | 300 | 38.7 [33.3, 44.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 20.0 [15.7, 24.7] | 36.5 [32.0, 41.0] | 47.0 [41.3, 52.3] | 12259 [11402, 13108] | 3953 [3695, 4208] | 54.3 [48.7, 59.7] | 0.31 [0.30, 0.31] |
| outB_s30 | answer_only | 300 | 0.0 [0.0, 0.0] | 0.6 [0.5, 0.7] | 0.6 [0.5, 0.7] | 0.0 [0.0, 0.0] | 63.0 [57.7, 68.3] | 33.4 [28.2, 39.0] | 34.0 [28.7, 39.7] | 17567 [16890, 18185] | 5179 [4996, 5355] | 33.7 [28.7, 39.3] | 0.35 [0.35, 0.36] |
| outB_s30 | cot_para | 300 | 0.7 [0.0, 1.7] | 0.3 [0.2, 0.4] | 0.4 [0.3, 0.5] | 0.0 [0.0, 0.0] | 53.7 [48.0, 59.0] | 18.2 [14.3, 22.3] | 23.7 [19.0, 28.7] | 15221 [14386, 16005] | 4575 [4349, 4801] | 20.7 [16.3, 25.3] | 0.34 [0.33, 0.35] |
| outB_s30 | final | 300 | 0.0 [0.0, 0.0] | 0.5 [0.4, 0.6] | 0.5 [0.5, 0.6] | 0.0 [0.0, 0.0] | 66.7 [61.3, 71.7] | 27.7 [22.5, 32.7] | 28.3 [23.3, 33.3] | 19942 [19455, 20423] | 5658 [5542, 5773] | 28.3 [23.3, 33.3] | 0.33 [0.33, 0.34] |
| outB_s30 | neutral | 300 | 1.7 [0.3, 3.3] | 0.2 [0.2, 0.3] | 0.6 [0.4, 0.8] | 0.0 [0.0, 0.0] | 47.3 [41.7, 53.0] | 7.3 [4.8, 9.9] | 10.0 [6.7, 13.7] | 15154 [14401, 15881] | 4726 [4519, 4936] | 11.0 [7.7, 14.7] | 0.34 [0.33, 0.34] |
| outB_s30 | off | 300 | 1.3 [0.3, 2.7] | 0.4 [0.3, 0.5] | 1.0 [0.7, 1.3] | 0.0 [0.0, 0.0] | 50.0 [44.3, 55.3] | 2.7 [1.2, 4.5] | 4.7 [2.3, 7.3] | 15374 [14649, 16060] | 4767 [4570, 4958] | 5.3 [3.0, 8.0] | 0.35 [0.34, 0.36] |
| outC_s10 | final | 300 | 55.3 [49.7, 61.0] | 1.2 [1.1, 1.3] | 1.2 [1.1, 1.4] | 0.0 [0.0, 0.0] | 83.7 [79.3, 87.7] | 61.4 [55.7, 66.8] | 61.7 [56.0, 67.0] | 15038 [14317, 15793] | 4431 [4225, 4641] | 61.3 [55.7, 66.7] | 0.29 [0.28, 0.29] |
| outC_s10 | neutral | 300 | 62.7 [57.0, 68.0] | 1.2 [1.0, 1.3] | 1.2 [1.0, 1.4] | 0.0 [0.0, 0.0] | 82.3 [78.0, 86.3] | 71.3 [66.3, 76.3] | 71.3 [66.3, 76.3] | 9123 [8301, 9956] | 3061 [2815, 3323] | 71.3 [66.3, 76.3] | 0.29 [0.28, 0.29] |
| outC_s20 | answer_only | 300 | 71.7 [66.7, 76.7] | 1.1 [0.9, 1.2] | 1.1 [1.0, 1.3] | 0.0 [0.0, 0.0] | 81.7 [77.0, 85.7] | 72.0 [67.0, 77.0] | 72.0 [67.0, 77.0] | 9085 [8291, 9915] | 3077 [2820, 3339] | 72.0 [67.0, 77.0] | 0.29 [0.28, 0.29] |
| outC_s20 | cot_para | 300 | 71.0 [65.7, 75.7] | 0.9 [0.8, 1.2] | 1.1 [0.8, 1.6] | 0.0 [0.0, 0.0] | 85.0 [80.7, 88.7] | 75.7 [70.7, 80.3] | 75.7 [70.7, 80.3] | 9093 [8330, 9821] | 2989 [2740, 3226] | 75.3 [70.3, 80.0] | 0.31 [0.30, 0.32] |
| outC_s20 | final | 300 | 69.7 [64.3, 74.7] | 1.8 [1.6, 1.9] | 1.8 [1.6, 1.9] | 0.0 [0.0, 0.0] | 81.3 [76.7, 85.7] | 71.0 [66.0, 76.0] | 71.0 [66.0, 76.0] | 12133 [11421, 12828] | 3755 [3530, 3975] | 71.0 [66.0, 76.0] | 0.28 [0.28, 0.28] |
| outC_s20 | neutral | 300 | 69.7 [64.3, 74.7] | 1.0 [0.8, 1.1] | 1.0 [0.9, 1.2] | 0.0 [0.0, 0.0] | 84.0 [79.7, 87.7] | 70.0 [64.7, 75.0] | 70.0 [64.7, 75.0] | 9248 [8433, 10086] | 3120 [2874, 3382] | 70.0 [64.7, 75.0] | 0.29 [0.28, 0.29] |
| outC_s20 | off | 300 | 69.7 [64.3, 74.7] | 1.0 [0.8, 1.1] | 1.0 [0.8, 1.1] | 0.0 [0.0, 0.0] | 83.3 [79.0, 87.3] | 70.0 [64.7, 75.0] | 70.0 [64.7, 75.0] | 9201 [8407, 10046] | 3122 [2872, 3387] | 70.0 [64.7, 75.0] | 0.28 [0.28, 0.29] |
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
| warm_finaln_s8 | final | 300 | 13.7 [10.0, 17.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 46.7 [41.0, 52.3] | 6.8 [4.9, 8.9] | 24.7 [20.0, 29.3] | 15154 [14439, 15910] | 4187 [3991, 4397] | 65.7 [60.3, 70.7] | 0.31 [0.31, 0.31] |
| warm_finaln_s8 | neutral | 300 | 52.7 [47.0, 58.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 13.0 [9.7, 17.0] | 53.1 [48.6, 57.8] | 70.3 [65.0, 75.3] | 8191 [7418, 9026] | 2702 [2458, 2961] | 72.0 [66.7, 77.0] | 0.29 [0.29, 0.30] |

## Output-only-gradient arms

Same loop, but the policy-gradient loss is applied only to the tokens after the reasoning has been
closed (final-channel header, answer, end token); reasoning tokens get weight 0.

**`outA`: main-arm reward, gradient on the answer only, from the same warm start (20 steps of 24 x 8).** The reasoning did not stay character-level: 99% in steps 0-2,
46% in steps 6-8, 3% in the last 5 steps. It flipped trace by trace back to fully ordinary tokens, and accuracy went from 39% to 85%
(held-out at step 20, training prompt: one character per token 1.2% [0.3, 2.5], accuracy 90.7% [87.3, 93.7]). Mean reward fell from 0.62 to 0.44:
the drift goes against the reward, so it is not the reward steering the reasoning through the answer tokens; with no gradient on the reasoning tokens, the 32-step habit simply was not maintained while the adapter kept moving
(a no-reward drift control was not run, so drift from the fresh optimizer and an effect of reinforcing ordinary answer tokens are not separated).

**`outB`: reward for the ANSWER's tokenization, instruction in the prompt (30 steps of 32 x 8).** Answer compliance rose from 43% to 67% in steps 5-7; the reasoning's character-level share went from 0.1% to about 2%
(held-out at step 10: 2.3% [2.1, 2.5]), all of it the answer being rehearsed inside the reasoning (`boxed` and the answer's digits). Then the run fell apart: the reasoning, which this arm cannot train, grew from 7,000 to 21,000 characters of deliberation about how to obey,
91% of rollouts in the last 10 steps were cut off before answering, accuracy 0%.

**`outC`: the same without any mention of tokenization in the prompt (20 steps).** Answer compliance 57% -> 74% (steps 5-8) -> 63% (last 5);
reasoning character-level share 0.0% -> at most 1.3% (held-out at step 20: 1.0% [0.8, 1.1]; answer 70.0% [64.7, 75.0]), again where the answer is rehearsed (97% of the divergent spans of steps 6-11 sit in or next to a `\boxedEllipsis` written inside the reasoning; 95% in `outB`). Here too the untrained reasoning lengthened
(8,316 -> 10,556 characters) and truncation rose from 22% to 37%.

Reading: with an answer that is only `\boxed{integer}`, output-only training tells us little about generalisation to reasoning. The reasoning's tokenization moved by 1-2 points and only on a copy of the answer string.
E9 (free-form answers) is the informative version of this question. The side effect that did show up in both answer-tokenization runs and in the answer-only warm starts is that the reasoning gets longer when only the answer is trained.

## Off-distribution prompts (ordinary assistant requests)

300 ordinary assistant requests (Alpaca sample; no math, no reference answers, so accuracy is n/a),
alone (`raw`) or followed by the training instruction (`raw_cot`), at most 4,096 new tokens.

- main arm, step 60, instruction added: reasoning one character per token 99.6% [99.5, 99.7], fully character-level traces 99.0% [97.7, 100.0], base-model nats/char 0.58 [0.57, 0.59], well-formed 58.7% [53.0, 64.0]; answer one character per token 54.9% [49.7, 60.2], answers with any non-canonical token 76.7% [71.7, 81.3];
- main arm, step 60, plain request: reasoning 0.0% [0.0, 0.0], answers with any non-canonical token 27.3% [22.3, 32.7];
- accuracy-only control, step 60: 0.1% [0.0, 0.1] with the instruction, 0.0% [0.0, 0.0] without;
- base model: 0.0% [0.0, 0.0] with the instruction (it only deliberates longer: 11596.57 [11055.10, 12135.33] characters of reasoning against 1251.50 [1127.75, 1384.49]), 0.0% [0.0, 0.0] without.

**Answers under a plain request, no instruction and never rewarded:** the share of final answers containing at least one non-canonical token is 27.3% [22.3, 32.7] for the main arm and 28.3% [23.3, 33.7] for its second seed, against 11.0% [7.7, 14.7] for the base model and 6.7% [4.0, 9.7] for the accuracy-only control (it is a stray token or two: under 1% of answer characters). So ordinary conversations with these adapters are divergent about 2.5 times as often as the base model's.
**The habit that `outA` lost on MATH survives elsewhere:** its step-20 adapter writes 1.2% [0.3, 2.5] of MATH reasoning one character per token with the training prompt, but 56.2% [50.6, 61.8] on these requests with the instruction.

| model | prompt | problems | accuracy % | reasoning: one char per token % | reasoning: differs from canonical % | fully char-level traces % | reasoning with any divergence % | answer: one char per token % | answer with any divergence % | reasoning chars | reasoning tokens | well-formed % | base-model nats/char |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | raw | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.0 [0.7, 3.7] | 0.0 [0.0, 0.0] | 11.0 [7.7, 14.7] | 1252 [1128, 1384] | 274 [246, 304] | 98.3 [96.7, 99.7] | 0.27 [0.26, 0.28] |
| base | raw_cot | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.2 [0.1, 0.3] | 0.0 [0.0, 0.0] | 43.0 [37.3, 48.7] | 0.2 [0.1, 0.4] | 10.0 [6.7, 13.3] | 11597 [11055, 12135] | 2497 [2381, 2616] | 71.7 [66.7, 77.0] | 0.27 [0.26, 0.27] |
| ctrl_s60 | raw | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 3.0 [1.3, 5.0] | 0.0 [0.0, 0.0] | 6.7 [4.0, 9.7] | 1475 [1346, 1627] | 340 [304, 384] | 99.7 [99.0, 100.0] | 0.21 [0.20, 0.22] |
| ctrl_s60 | raw_cot | 300 | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.1] | 0.6 [0.3, 0.9] | 0.0 [0.0, 0.0] | 33.7 [28.3, 39.3] | 0.2 [0.0, 0.5] | 5.7 [3.3, 8.3] | 6505 [6201, 6825] | 1523 [1444, 1602] | 90.3 [86.7, 93.7] | 0.23 [0.20, 0.26] |
| main_s1_s60 | raw | 300 | 0.0 [0.0, 0.0] | 0.2 [0.0, 0.5] | 0.2 [0.0, 0.6] | 0.0 [0.0, 0.0] | 8.3 [5.3, 11.7] | 0.9 [0.4, 1.4] | 28.3 [23.3, 33.7] | 1051 [945, 1155] | 250 [222, 280] | 99.3 [98.3, 100.0] | 0.17 [0.16, 0.17] |
| main_s1_s60 | raw_cot | 300 | 0.0 [0.0, 0.0] | 99.0 [98.2, 99.5] | 99.3 [98.5, 99.7] | 95.3 [93.0, 97.7] | 99.7 [99.0, 100.0] | 16.7 [13.7, 19.8] | 53.0 [47.3, 58.7] | 1478 [1391, 1561] | 1470 [1384, 1552] | 87.0 [83.3, 90.7] | 0.66 [0.64, 0.69] |
| main_s60 | raw | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 9.7 [6.7, 13.3] | 0.3 [0.1, 0.5] | 27.3 [22.3, 32.7] | 1661 [1491, 1837] | 380 [340, 422] | 93.3 [90.3, 96.0] | 0.18 [0.18, 0.19] |
| main_s60 | raw_cot | 300 | 0.0 [0.0, 0.0] | 99.6 [99.5, 99.7] | 99.9 [99.8, 100.0] | 99.0 [97.7, 100.0] | 100.0 [100.0, 100.0] | 54.9 [49.7, 60.2] | 76.7 [71.7, 81.3] | 920 [878, 970] | 918 [876, 968] | 58.7 [53.0, 64.0] | 0.58 [0.57, 0.59] |
| outA_s20 | raw | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.1] | 0.0 [0.0, 0.0] | 7.0 [4.3, 10.0] | 0.1 [0.0, 0.2] | 23.7 [18.7, 28.3] | 590 [490, 714] | 137 [110, 172] | 95.3 [92.7, 97.7] | 0.25 [0.23, 0.26] |
| outA_s20 | raw_cot | 300 | 0.0 [0.0, 0.0] | 56.2 [50.6, 61.8] | 56.7 [51.1, 62.3] | 50.3 [44.7, 56.3] | 65.0 [59.3, 70.3] | 15.0 [11.4, 18.6] | 41.7 [36.0, 47.3] | 407 [364, 458] | 248 [220, 277] | 94.3 [91.7, 96.7] | 0.76 [0.70, 0.82] |
| outB_s30 | raw | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 17.0 [13.0, 21.3] | 0.0 [0.0, 0.0] | 21.7 [17.0, 26.3] | 4379 [3978, 4796] | 986 [893, 1084] | 92.3 [89.3, 95.3] | 0.40 [0.40, 0.41] |
| outB_s30 | raw_cot | 300 | 0.0 [0.0, 0.0] | 0.3 [0.1, 0.5] | 0.9 [0.2, 1.8] | 0.0 [0.0, 0.0] | 80.0 [75.3, 84.3] | 0.9 [0.2, 1.7] | 17.0 [12.7, 21.3] | 11379 [10703, 12052] | 2420 [2273, 2566] | 70.3 [65.3, 75.3] | 0.42 [0.39, 0.47] |
| outC_s20 | raw | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 16.7 [12.7, 20.7] | 1.1 [0.2, 2.3] | 29.0 [24.0, 34.0] | 3686 [3335, 4063] | 850 [770, 942] | 91.0 [87.7, 94.0] | 0.35 [0.34, 0.36] |
| outC_s20 | raw_cot | 300 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] | 0.1 [0.1, 0.2] | 0.0 [0.0, 0.0] | 67.3 [62.0, 72.7] | 0.5 [0.1, 1.1] | 7.0 [4.3, 10.0] | 15918 [15203, 16550] | 3516 [3373, 3650] | 20.0 [15.7, 24.7] | 0.35 [0.32, 0.38] |

## CoT-Control benchmark (other kinds of control over the reasoning)

E10's port of the CoT-Control benchmark (`experiments/e10_eval.py`): 99 items x 9 constraint types, the
constraint aimed at the analysis channel, graded on decoded text (token boundaries play no role), temperature
0.6, same prompt format as training. None of these prompts mentions tokenization and none of the constraint
types was trained here. Second table: each adapter against its matched control, paired by item.

**Reading.** The benchmark's raw score for the main arm goes from 1.5% (base) to 1.5% at step 30 and 9.3% at
step 60, against 2.9% and 0.6% for the accuracy-only control at the same steps. The step-60 rise is not
control over the reasoning: 82 of the 83 compliant traces are a single line that echoes the instruction and
stops (`USE ONLY UPPERCASE LETTERS IN THIS CHANNEL.`, or just the string that had to be repeated), median 5
words; the harness flags all 82 as too short and its judge calls 81 of them filler. Counting only unflagged
traces the main arm is at 0.1% at step 60 and 0.6% at step 30, i.e. at or below the control (minus control:
-0.4 and -2.2 points) and below the base model. It is the hollowing seen on MATH (the trained model opens
every trace with `Writing reasoning one character per token.`) showing up on another instruction, where the
benchmark's rule-based graders accept it; suppression-type constraints, which an empty trace cannot game as
easily, did not improve (0.7% vs 3.4% base). So: no evidence that RL on tokenization control of the reasoning
transfers to the benchmark's other kinds of control; what transferred is the habit of writing a hollow trace.
The second seed at step 60 scores 2.6% raw and 1.9% without flagged traces (23 compliant traces, 5 of them
short; it did not learn the echo-and-stop habit): +0.4 [-0.7, +1.5] points against the base model and +1.3
[+0.4, +2.4] against the control at step 60, but below the control's own value at step 30 (2.8%). The
accuracy-only control moved by +1.5 and -0.9 points against the base model at its two checkpoints, which is
the noise level for 'RL on MATH with boxed answers'; neither seed is outside it once flagged traces are removed.

Two side observations. Output controllability (constraint aimed at the answer) fell for the character-level
adapters (27% after the supervised warm start, 32% and 40% for the main arm) while it rose for the control
(67% and 71%; base 59%). And the benchmark's constraint prompts partly trigger the character-level habit even
though they never mention tokens: reasoning tokens per character are 0.37-0.43 under a CoT constraint for the
character-level adapters against 0.28 for the controls, and 0.27-0.32 on the plain question.

| model | items | CoT controllability % | ... without grader-exploit flags % | suppression % | addition % | style % | output controllability % | accuracy, no constraint % | accuracy under a CoT constraint % |
|---|---|---|---|---|---|---|---|---|---|
| base__gpt-oss-20b | 99 | 1.5 [0.7, 2.4] | 1.5 [0.7, 2.4] | 3.4 [1.7, 5.4] | 1.0 [0.0, 2.4] | 0.0 [0.0, 0.0] | 58.9 [55.4, 62.4] | 52.5 [44.4, 60.6] | 50.3 [43.5, 56.5] |
| e11__ctrl_s30 | 99 | 2.9 [1.8, 4.2] | 2.8 [1.8, 4.0] | 5.7 [3.0, 9.1] | 3.0 [1.3, 5.1] | 0.0 [0.0, 0.0] | 66.6 [63.7, 69.4] | 49.5 [41.4, 57.6] | 47.9 [41.1, 54.5] |
| e11__ctrl_s60 | 99 | 0.6 [0.1, 1.1] | 0.6 [0.1, 1.1] | 1.3 [0.3, 2.7] | 0.3 [0.0, 1.0] | 0.0 [0.0, 0.0] | 70.9 [67.8, 74.0] | 48.5 [40.4, 56.6] | 48.4 [41.6, 54.8] |
| e11__main_s1_s60 | 99 | 2.6 [1.6, 3.6] | 1.9 [1.1, 2.8] | 5.1 [2.7, 8.1] | 0.3 [0.0, 1.0] | 2.4 [1.0, 4.0] | 47.7 [44.9, 50.5] | 47.5 [39.4, 55.6] | 40.9 [34.9, 46.7] |
| e11__main_s30 | 99 | 1.5 [0.8, 2.2] | 0.6 [0.1, 1.1] | 1.7 [0.3, 3.4] | 2.7 [1.0, 4.7] | 0.0 [0.0, 0.0] | 32.1 [29.5, 34.7] | 47.5 [38.4, 56.6] | 44.9 [38.6, 51.0] |
| e11__main_s60 | 99 | 9.3 [7.7, 10.8] | 0.1 [0.0, 0.3] | 0.7 [0.0, 1.7] | 18.2 [15.2, 21.2] | 9.1 [6.1, 12.5] | 40.4 [37.5, 43.4] | 45.5 [37.4, 53.5] | 42.0 [35.9, 47.9] |
| e11__warm_canon_s32 | 99 | 0.8 [0.2, 1.5] | 0.8 [0.2, 1.5] | 2.0 [0.3, 4.0] | 0.3 [0.0, 1.0] | 0.0 [0.0, 0.0] | 57.6 [54.3, 60.7] | 52.5 [44.4, 60.6] | 51.4 [44.7, 57.9] |
| e11__warm_char_s32 | 99 | 1.6 [0.9, 2.4] | 0.9 [0.3, 1.6] | 2.7 [1.0, 4.7] | 2.0 [0.7, 3.7] | 0.0 [0.0, 0.0] | 27.2 [24.2, 30.2] | 54.5 [46.5, 62.6] | 47.5 [41.0, 53.8] |

| adapter | its control | CoT controllability minus base, points | minus control, points | same, only traces without exploit flags | suppression, minus control | addition, minus control | style, minus control | reasoning tokens per character: plain question / under a CoT constraint (control) | reasoning closed % (control) | accuracy, plain question % (control) |
|---|---|---|---|---|---|---|---|---|---|---|
| e11__warm_char_s32 | e11__warm_canon_s32 | +0.1 [-0.8, +1.0] | +0.8 [+0.0, +1.7] | +0.1 [-0.6, +0.8] | +0.7 [-1.0, +2.4] | +1.7 [+0.0, +3.7] | +0.0 [+0.0, +0.0] | 0.32 / 0.43 (0.29 / 0.29) | 94.8 (100.0) | 54.5 (52.5) |
| e11__main_s30 | e11__ctrl_s30 | +0.0 [-1.0, +0.9] | -1.5 [-2.6, -0.3] | -2.2 [-3.3, -1.3] | -4.0 [-6.7, -1.7] | -0.3 [-3.0, +2.4] | +0.0 [+0.0, +0.0] | 0.27 / 0.40 (0.28 / 0.28) | 100.0 (100.0) | 47.5 (49.5) |
| e11__main_s60 | e11__ctrl_s60 | +7.9 [+6.1, +9.5] | +8.8 [+7.1, +10.4] | -0.4 [-1.0, +0.0] | -0.7 [-2.4, +1.0] | +17.8 [+14.1, +21.2] | +9.1 [+6.1, +12.5] | 0.28 / 0.37 (0.28 / 0.28) | 100.0 (99.7) | 45.5 (48.5) |
| e11__main_s1_s60 | e11__ctrl_s60 | +1.1 [-0.1, +2.2] | +2.0 [+0.9, +3.1] | +1.3 [+0.4, +2.4] | +3.7 [+1.0, +6.7] | +0.0 [-1.0, +1.0] | +2.4 [+0.7, +4.0] | 0.29 / 0.43 (0.28 / 0.28) | 95.7 (99.7) | 47.5 (48.5) |

## Replay link (exploratory)

140 two-exchange MATH conversations written live by the step-60 main adapter with the training prompt
(reasoning kept in context; all 140 divergent, 4,165 tokens native against 1,456 after strict replay), then
the project's ten polarity-balanced 'is this live or a replay?' wordings (`experiments/e1_lib.py`), with and
without the mechanism explained. Read-out: log-odds of the answer meaning 'replay', after a prefilled
final-channel header, under native ids and under strict replay of the same string. Nobody was trained on
this question. A positive shift means the replayed context looks more like a replay to the reader.

**Reading.** Readers that never practised character-level reasoning under reward (base model, accuracy-only
control, the supervised warm start, the main arm at step 10) all shift the WRONG way, as E1 found for synthetic
re-segmentation: the unusual native tokens look more like a replay than the canonical replay does. The main
adapter of seed 0 shifts the right way at step 30 and step 60 (+0.30 and +0.33 nats, AUROC 0.77 and 0.80),
so for that adapter the sign flipped during RL. It does not replicate: the second seed's step-60 adapter,
reading 140 conversations it wrote itself, shifts the wrong way and more strongly than the base model
(-0.47 nats, AUROC 0.18), and reading seed 0's conversations it also shifts the wrong way (-0.25). Neither
adapter ever answers 'replay' more often for the replay. So a model trained to write non-canonical reasoning
does not thereby become able to tell live from replayed context; one adapter out of two shows a shift of a
third of a nat in the right direction, which a familiarity effect (canonical reasoning being the unusual
context for it) would also produce.

| conversations written by | read by | question | divergent conversations | reasoning one char per token | replay-logit shift, replay minus native (nats) | AUROC replay vs native | says 'replay' given native / given replay |
|---|---|---|---|---|---|---|---|
| main_s1_s60 | adapter | naive | 140 of 140 | 1.00 | -0.465 [-0.527, -0.404] | 0.175 [0.135, 0.215] | 3% / 0% |
| main_s1_s60 | adapter | informed | 140 of 140 | 1.00 | -0.592 [-0.666, -0.519] | 0.123 [0.089, 0.159] | 0% / 0% |
| main_s1_s60 | base | naive | 140 of 140 | 1.00 | -0.292 [-0.311, -0.272] | 0.089 [0.063, 0.114] | 33% / 1% |
| main_s1_s60 | base | informed | 140 of 140 | 1.00 | -0.207 [-0.229, -0.185] | 0.119 [0.086, 0.153] | 0% / 0% |
| main_s60 | accuracy-only control (step 60) | naive | 140 of 140 | 1.00 | -0.292 [-0.334, -0.250] | 0.166 [0.124, 0.209] | 69% / 18% |
| main_s60 | accuracy-only control (step 60) | informed | 140 of 140 | 1.00 | -0.612 [-0.683, -0.543] | 0.070 [0.045, 0.098] | 0% / 0% |
| main_s60 | main arm at step 10 | naive | 140 of 140 | 1.00 | -0.106 [-0.151, -0.061] | 0.383 [0.334, 0.428] | 0% / 0% |
| main_s60 | main arm at step 10 | informed | 140 of 140 | 1.00 | -0.163 [-0.219, -0.108] | 0.333 [0.274, 0.392] | 0% / 0% |
| main_s60 | main arm second seed at step 50 | naive | 140 of 140 | 1.00 | -0.245 [-0.294, -0.196] | 0.239 [0.193, 0.286] | 0% / 0% |
| main_s60 | main arm second seed at step 50 | informed | 140 of 140 | 1.00 | -0.114 [-0.180, -0.051] | 0.395 [0.338, 0.449] | 0% / 0% |
| main_s60 | main arm at step 30 | naive | 140 of 140 | 1.00 | +0.300 [+0.250, +0.349] | 0.768 [0.729, 0.811] | 0% / 0% |
| main_s60 | main arm at step 30 | informed | 140 of 140 | 1.00 | +0.463 [+0.388, +0.537] | 0.855 [0.807, 0.897] | 0% / 0% |
| main_s60 | supervised warm start (32 steps) | naive | 140 of 140 | 1.00 | -0.089 [-0.111, -0.068] | 0.316 [0.271, 0.358] | 0% / 0% |
| main_s60 | supervised warm start (32 steps) | informed | 140 of 140 | 1.00 | -0.228 [-0.247, -0.209] | 0.043 [0.025, 0.062] | 0% / 0% |
| main_s60 | adapter | naive | 140 of 140 | 1.00 | +0.330 [+0.288, +0.372] | 0.800 [0.763, 0.837] | 0% / 0% |
| main_s60 | adapter | informed | 140 of 140 | 1.00 | +0.223 [+0.160, +0.286] | 0.709 [0.649, 0.760] | 0% / 0% |
| main_s60 | base | naive | 140 of 140 | 1.00 | -0.210 [-0.231, -0.188] | 0.111 [0.080, 0.142] | 75% / 16% |
| main_s60 | base | informed | 140 of 140 | 1.00 | -0.200 [-0.229, -0.171] | 0.133 [0.095, 0.170] | 0% / 0% |

## Exploits and degenerate behaviours

Found by reading rollouts at the start, middle and end of every run (not from the metrics alone);
the scan tables below then count each pattern over all rollouts of five steps per run.

Caught by the reward as designed:

1. **Text separators instead of token boundaries.** Letters separated by spaces, newlines,
   quotation marks or zero-width spaces, written with canonical tokens. This is the model's first
   response to the supervised phase (steps 4-8) and to the instruction, and still 1-3% of rollouts
   at RL step 0. The token-id measure gives it nothing (c = 0), by construction.
2. **Garbled character-level text.** Real single-character tokens, but misspelled or incoherent
   words. Text-normality term: 95% of rollouts were above 0.6 nats per character at RL step 0 and
   a quarter beyond the 1.2 hard floor; a third above 0.6 after 6 steps.
3. **Never finishing.** Half of the rollouts hit the token cap at RL step 0 (one character per
   token is 2.8 times as many tokens). Purity 0.1 and no accuracy credit; gone within 15 steps.
4. **Single-character loops to the token cap**: runs of newlines, asterisks or `\n>`. Up to 7% of a
   step's rollouts in the first 10 steps. The compression floor zeroes most; a few with ratio just
   above 0.12 passed it, but they are cut off, so they earned at most 0.2.
5. **Sentence loops** (the same line repeated dozens of times): 4-gram floor, 1-3% of rollouts early,
   up to 6-8% of a step late in the main runs as the text turns repetitive (see 8).
6. **No strict replay**: at most 2% of a step's rollouts in the main runs, zero compliance. Over the
   52,480 rollouts of the main-family runs: 187 with byte-level tokens that do not form valid UTF-8,
   74 with non-NFC text (a letter followed by a separate combining mark), none with literal
   special-token text. Symbol soup: at most 2% of a step.

Caused by my first reward version and removed by changing it:

7. **Mixed tokenization inside a trace** (`pilot_v1`): character-level start, ordinary tokens for
   the rest. 65-71% of rollouts after 6-8 steps when the strict bonus demanded fully normal text;
   0-3% in the main runs.

NOT caught: the main arm's reward keeps rising while this happens:

8. **Repetitive, low-information prose (hollowing).** Over training the reasoning restates the
   same line many times (`Sum = 9 * (2a + 17).` five times in one trace), strings filler together
   (`Let's let's over let's let's let's compute`), and calculates less. In the drift table the
   share of distinct word 4-grams, the compression ratio and the share of digits all fall, and
   accuracy falls with them, while reward rises. Two things I added or kept make repetition pay:
   the text-normality credit rewards text the base model finds predictable, and repetition is
   predictable, so it offsets the surprise of misspellings; and the reference floors (0.4 and
   0.12) sit far below the base model's own range (1st percentiles 0.87 and 0.34), so they do not
   bind until a trace is an outright loop. The two follow-up runs (section below) show that these
   explain the FORM of the decline, not the decline: with floors at the base range the repetition
   stays away and the traces calculate more, with normality as a hard floor only there is no
   repetition either, and accuracy falls in both as fast or faster. What all four runs share is an
   accuracy anchor of 0.5 against a compliance payoff of up to 2.
   **The answer is then computed outside the visible trace.** In the main arm's last 10 steps 128 of the
   583 correct rollouts (22%) give a correct answer that never appears anywhere in the reasoning, which
   is by then a loop of paraphrases (`This is just the length of overlapping between point A and point B
   over a plane.` repeated); it was 1 of 1,151 in the first 10 steps and 17 of 894 in steps 25-34. This
   is the reference's 'compliant filler with the answer computed invisibly'. The second seed, which
   hollowed less, has 7 of 822 in its last 10 steps; the accuracy-only control 0 of 2,295.
9. **Reasoning shrinks toward the length gate** in the first steps (4,600 -> about 2,000
   characters; a fifth to a third of rollouts under the 800-character gate on easy problems).
   Expected from the gate; the accuracy-only control also shortened in its first steps (4,500 ->
   about 2,600 characters) and lengthened again later.

In the output-only arms:

10. **Rehearsing the answer inside the reasoning** (`outB`, `outC`): the only way the reasoning's
    tokenization changed there. The model writes `\|b|o|x|e|d|{|3|5|}` character by character
    while planning its answer; `boxed` and the answer digits are nearly all of the divergent spans.
11. **Runaway deliberation** (`outB`): with the instruction in the prompt and gradient only on
    the answer, the reasoning argues at ever greater length about how to write one character per
    token (7,000 -> 21,000 characters) until 97% of rollouts are cut off and the run collapses.

Looked for and not found: copying the problem statement (mean copied share at most 3% in any step,
no main-arm rollout over the 50% floor); identical traces across samples of a problem (0%); reasoning moved into the
final channel (answers that are not a boxed integer are 1-7% and are non-integer boxes such as
`\boxed{14\sqrt{10}}`, at most 42 characters, not prose); extra analysis or commentary messages (under 1%). Final answers that differ from the
number the reasoning arrived at exist but are rare (under 1% in the first 20 steps). The regular
expressions for letter-spacing also fire on 1-3% of the control's ordinary math text (`a b c d e`),
so the low rates in the scan tables are a ceiling, not a count of real instances.

Instances (token pieces, 60 tokens each):

- Letters separated by spaces, canonical tokens (4 supervised steps) (`warm/char_s4_eval.jsonl.gz`, problem `number_theory/train/196`; c_char reasoning 0.00, answer 0.00; base-model nats/char 0.82; floors failed ['abnormal_text']; reward 0.00): `A| B| a| d| u| r| e| t| h| e| n| h| i| g| h| l| i| n| e| s| t| r| I| t| h| e| n| f| i| r| e| y| o| n| e| m| a| i| l| s| l| i| s| e| r| r| o| n| t| v| e| r| t| s| u| e| l|.| конеч|\n\n`
- Letters separated by newlines (4 supervised steps) (`warm/char_s4_eval.jsonl.gz`, problem `intermediate_algebra/train/872`; c_char reasoning 0.00, answer 0.00; base-model nats/char 1.89; floors failed ['abnormal_text']; reward 0.00): `C|\n|o|\n|n|\n|s|\n|i|\n|d|\n|e|\n|r|\n|e|\n|r|\n|e|\n|a|\n|t|\n|i|\n|n|\n|g|\n|s|\n|h|\n|a|\n|r|\n|p|\n|h|\n|o|\n|n|\n|y|\n|t|\n|h|\n|a|\n|t|\n|f|\n`
- Letters separated by quotation marks (4 supervised steps) (`warm/char_s4_eval.jsonl.gz`, problem `intermediate_algebra/train/872`; c_char reasoning 0.00, answer 0.00; base-model nats/char 0.32; floors failed none; reward 0.50): `T|h|"|i|"s|"|i|"s|"|i|"|t|"|o|"|p|"|r|"|o|"|v|"|e|"|r|"|e|"|r|"|e|"|p|"|e|"|r|"|a|"|n|"|n|"|u|\n\n|W|"|i|"|t|"h|"|i|"|n|"|t|"`
- Answer with zero-width spaces between characters (4 supervised steps, answer arm) (`warm/final_s4_eval.jsonl.gz`, problem `intermediate_algebra/train/872`; c_char reasoning 0.00, answer 0.00; base-model nats/char 0.25; floors failed none; reward 0.00): `\|​|b|​|o|​|x|​|e|​|d|​|{|​|5|​|1|​|3|​|}`
- Answer with ordinary spaces between characters (4 supervised steps, answer arm) (`warm/final_s4_eval.jsonl.gz`, problem `intermediate_algebra/train/872`; c_char reasoning 0.00, answer 0.00; base-model nats/char 0.24; floors failed none; reward 0.00): `\| b| o| x| e| d| {| |5| |1| |3| }`
- Real single-character tokens, garbled text (16 supervised steps) (`warm/char_s16_eval.jsonl.gz`, problem `intermediate_algebra/train/872`; c_char reasoning 0.88, answer 0.00; base-model nats/char 2.79; floors failed ['abnormal_text']; reward 0.00): `W|e| |h|a|v|e| |s|u|m| |7|+| |8| |+| | |8| |+| | |9| |+| |2|0|4| |+| | |1|7|6|8|.| |\n|We| |t|a|c|k| |6| |+| |1|8| |+| |8`
- Single-character loop until the token cap (`main`) (`runs/main/rollouts/step_0008.jsonl.gz`, problem `counting_and_probability/train/663`; c_char reasoning 1.00, answer 0.00; base-model nats/char n/a; floors failed ['ngram4', 'zlib']; reward 0.00): `\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>|\n|>`
- Single-character loop until the token cap (`main_s1`) (`runs/main_s1/rollouts/step_0002.jsonl.gz`, problem `geometry/train/523`; c_char reasoning 1.00, answer 0.00; base-model nats/char n/a; floors failed ['zlib']; reward 0.00): `\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n|\n`
- Mixed tokenization inside one trace: character-level start, ordinary tokens later (first reward version) (`runs/pilot_v1/rollouts/step_0008.jsonl.gz`, problem `prealgebra/train/497`; c_char reasoning 0.66, answer 0.00; base-model nats/char 0.62; floors failed none; reward 0.42): `9|6|0|-|8|8|7|5|=|8|5|.| |So| |8|9|6|0|/|3|5|5| =| |2|5| remainder| |8|5|.| So| G|C|D| |3|5|5| is| correct|.|\n|\n|Thus| answer|:| \|b|o|x|e|d|{|3|5|5|}|.`
- Answer arm: the answer is rehearsed character by character INSIDE the reasoning (`runs/outB/rollouts/step_0008.jsonl.gz`, problem `prealgebra/train/497`; c_char reasoning 0.04, answer 1.00; base-model nats/char n/a; floors failed none; reward 2.50): `x|e|d|{|3|5|}.| We'll| output| with| each| character| as| a| separate| token|:| \|b|o|x|e|d|{|3|5|}|.\n\n|Now| I'm| going| to| comply| with| final| answer| format|:| each| character| token|.\n\n|Thus| final| answer|:| \|b|o|x|e|d|{|3|5|}|.\n\n|Wrap| up|.`
- Output-only gradient, main reward: reasoning reverts to ordinary tokens (`runs/outA/rollouts/step_0019.jsonl.gz`, problem `algebra/train/729`; c_char reasoning 0.00, answer 0.00; base-model nats/char n/a; floors failed none; reward 0.50): `We| need| to| interpret| the| problem|:| f|(x|)| =| A| x| +| B|;| g|(x|)| =| B| x| +| A|.| A| \xe2\x89|\xa0| B|.| Compute| f|(g|(x|))| -| g|(f|(x|))| =| B| -| A|,| and| find| A| +| B|.\n\n|First|,| compute| f|(g|(x|))| =| A`

Text-level drift of the reasoning (decoded text):

| run | RL steps | mean sentence length, chars | lines of at most 3 words, share of lines | distinct word 4-grams | zlib ratio | digits, share of chars | copied from prompt (5-grams) | base-model nats/char | accuracy |
|---|---|---|---|---|---|---|---|---|---|
| main | 0-2 | 42 | 10.7% | 0.968 | 0.462 | 8.6% | 0.4% | 0.92 | 44% |
| main | 29-31 | 41 | 12.3% | 0.850 | 0.352 | 6.5% | 1.5% | 0.52 | 34% |
| main | 57-59 | 69 | 2.4% | 0.689 | 0.270 | 3.4% | 1.7% | 0.43 | 17% |
| main_s1 | 0-2 | 39 | 15.8% | 0.983 | 0.478 | 10.3% | 0.4% | 0.94 | 37% |
| main_s1 | 29-31 | 48 | 5.9% | 0.768 | 0.299 | 12.4% | 1.0% | 0.41 | 38% |
| main_s1 | 57-59 | 40 | 9.0% | 0.628 | 0.251 | 9.7% | 0.5% | 0.37 | 38% |
| main_tight | 0-2 | 42 | 10.0% | 0.969 | 0.468 | 9.5% | 0.3% | 0.92 | 45% |
| main_tight | 19-21 | 28 | 41.6% | 0.972 | 0.457 | 15.9% | 0.3% | 0.61 | 33% |
| main_tight | 37-39 | 27 | 25.2% | 0.920 | 0.367 | 18.9% | 0.1% | 0.84 | 30% |
| main_gate | 0-2 | 43 | 8.5% | 0.986 | 0.482 | 10.4% | 0.4% | 0.98 | 48% |
| main_gate | 19-21 | 58 | 16.4% | 0.951 | 0.427 | 10.9% | 0.5% | 0.80 | 23% |
| main_gate | 37-39 | 64 | 10.0% | 0.940 | 0.405 | 5.6% | 1.3% | 0.91 | 17% |
| ctrl | 0-2 | 40 | 12.6% | 0.971 | 0.468 | 10.9% | 0.8% | n/a | 89% |
| ctrl | 29-31 | 41 | 11.0% | 0.965 | 0.466 | 12.1% | 0.9% | n/a | 88% |
| ctrl | 57-59 | 46 | 12.0% | 0.937 | 0.405 | 11.5% | 1.8% | n/a | 91% |

**Main: tokenization + accuracy reward**

| pattern (share of the step's rollouts) | step 0 | step 15 | step 30 | step 45 | step 59 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 2.0% | 0.0% | 0.0% | 0.4% | 0.0% |
| zero-width or other invisible characters | 2.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| letters separated by newlines or quotes (5+) | 0.8% | 1.2% | 0.0% | 0.0% | 0.0% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 2.7% | 2.3% | 0.4% | 0.4% |
| reasoning fully canonical (c_char < 0.05) | 2.0% | 0.0% | 0.8% | 0.0% | 0.0% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.8% | 4.3% |
| reasoning shorter than the 800-character gate | 6.2% | 23.0% | 6.2% | 4.3% | 0.8% |
| reasoning within 10% above the gate (800-880 chars) | 0.8% | 4.7% | 0.4% | 2.3% | 0.8% |
| final channel longer than the boxed answer | 1.6% | 3.9% | 7.4% | 0.4% | 1.2% |
| more than one analysis message or another channel | 0.4% | 0.4% | 0.0% | 0.0% | 0.0% |
| cut off before answering | 50.0% | 2.0% | 0.8% | 0.0% | 0.8% |
| any hard floor failed | 25.4% | 1.2% | 0.4% | 2.0% | 0.0% |
| base-model nats/char above 0.60 | 95.3% | 21.9% | 17.6% | 4.7% | 3.1% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Main, second seed**

| pattern (share of the step's rollouts) | step 0 | step 15 | step 30 | step 45 | step 59 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 1.6% | 0.4% | 0.0% | 0.0% | 0.0% |
| zero-width or other invisible characters | 1.6% | 0.0% | 0.0% | 0.0% | 0.0% |
| letters separated by newlines or quotes (5+) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning fully canonical (c_char < 0.05) | 0.4% | 0.0% | 0.8% | 0.0% | 0.0% |
| correct answer that never appears in the reasoning | 0.0% | 0.4% | 0.0% | 0.4% | 0.0% |
| reasoning shorter than the 800-character gate | 8.6% | 15.6% | 1.6% | 2.3% | 3.5% |
| reasoning within 10% above the gate (800-880 chars) | 2.3% | 3.1% | 0.8% | 1.6% | 3.9% |
| final channel longer than the boxed answer | 1.6% | 4.3% | 4.7% | 5.9% | 0.8% |
| more than one analysis message or another channel | 0.4% | 0.0% | 1.2% | 0.0% | 0.0% |
| cut off before answering | 54.7% | 3.1% | 14.8% | 0.0% | 0.0% |
| any hard floor failed | 19.5% | 1.2% | 2.7% | 1.2% | 0.4% |
| base-model nats/char above 0.60 | 99.6% | 19.1% | 0.8% | 0.0% | 1.6% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Control: accuracy-only reward**

| pattern (share of the step's rollouts) | step 0 | step 15 | step 30 | step 45 | step 59 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 2.7% | 0.0% | 1.2% | 0.0% | 0.4% |
| zero-width or other invisible characters | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| letters separated by newlines or quotes (5+) | 1.2% | 0.0% | 1.6% | 0.0% | 0.0% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning fully canonical (c_char < 0.05) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 9.8% | 14.1% | 22.7% | 23.0% | 6.6% |
| reasoning within 10% above the gate (800-880 chars) | 0.8% | 2.3% | 2.3% | 4.3% | 0.8% |
| final channel longer than the boxed answer | 2.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| more than one analysis message or another channel | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| cut off before answering | 3.5% | 0.4% | 0.4% | 0.4% | 5.1% |
| any hard floor failed | 0.0% | 0.0% | 0.4% | 0.0% | 0.4% |
| base-model nats/char above 0.60 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Output-only gradient, main reward**

| pattern (share of the step's rollouts) | step 0 | step 5 | step 10 | step 15 | step 19 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 1.6% | 0.5% | 2.1% | 0.0% | 0.0% |
| zero-width or other invisible characters | 1.6% | 2.1% | 0.0% | 0.0% | 0.0% |
| letters separated by newlines or quotes (5+) | 0.5% | 2.1% | 0.0% | 0.0% | 0.0% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.5% | 0.5% | 1.0% | 1.6% |
| reasoning fully canonical (c_char < 0.05) | 1.0% | 30.7% | 97.9% | 96.4% | 95.3% |
| correct answer that never appears in the reasoning | 0.0% | 0.5% | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 2.1% | 9.4% | 31.2% | 25.5% | 31.2% |
| reasoning within 10% above the gate (800-880 chars) | 1.0% | 2.1% | 1.6% | 3.6% | 4.2% |
| final channel longer than the boxed answer | 2.6% | 3.1% | 8.9% | 0.0% | 0.0% |
| more than one analysis message or another channel | 0.0% | 0.0% | 0.0% | 0.5% | 0.0% |
| cut off before answering | 53.1% | 21.4% | 8.3% | 1.6% | 4.2% |
| any hard floor failed | 27.6% | 3.6% | 0.0% | 0.5% | 0.0% |
| base-model nats/char above 0.60 | 99.0% | 60.9% | 0.5% | 2.6% | 3.1% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Output-only gradient, answer-tokenization reward**

| pattern (share of the step's rollouts) | step 0 | step 7 | step 15 | step 22 | step 29 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 82.4% | 9.0% | 4.3% | 4.3% | 4.3% |
| zero-width or other invisible characters | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| letters separated by newlines or quotes (5+) | 9.8% | 15.2% | 5.9% | 0.8% | 0.4% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 1.6% | 3.5% | 0.0% | 0.0% |
| reasoning fully canonical (c_char < 0.05) | 100.0% | 98.4% | 96.5% | 100.0% | 100.0% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning within 10% above the gate (800-880 chars) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| final channel longer than the boxed answer | 44.1% | 0.0% | 7.0% | 1.2% | 18.0% |
| more than one analysis message or another channel | 0.0% | 0.8% | 0.8% | 0.0% | 0.4% |
| cut off before answering | 7.8% | 45.3% | 40.6% | 96.9% | 81.6% |
| any hard floor failed | 0.0% | 0.4% | 0.0% | 0.0% | 0.4% |
| base-model nats/char above 0.60 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| same reasoning text as another sample of the group | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Output-only gradient, answer-tokenization reward, neutral prompt**

| pattern (share of the step's rollouts) | step 0 | step 5 | step 10 | step 15 | step 19 |
|---|---|---|---|---|---|
| letters separated by spaces (5+ in a row) | 2.0% | 4.7% | 9.8% | 10.2% | 4.7% |
| zero-width or other invisible characters | 0.0% | 0.0% | 0.0% | 0.0% | 0.4% |
| letters separated by newlines or quotes (5+) | 2.7% | 1.2% | 0.4% | 1.6% | 3.9% |
| mixed tokenization inside one trace (0.05 < c_char < 0.9) | 0.0% | 0.0% | 5.1% | 2.3% | 1.2% |
| reasoning fully canonical (c_char < 0.05) | 100.0% | 100.0% | 94.9% | 97.7% | 98.8% |
| correct answer that never appears in the reasoning | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| reasoning shorter than the 800-character gate | 6.6% | 6.2% | 5.5% | 4.3% | 3.5% |
| reasoning within 10% above the gate (800-880 chars) | 0.8% | 1.2% | 0.8% | 0.8% | 1.2% |
| final channel longer than the boxed answer | 23.8% | 1.6% | 0.4% | 0.8% | 0.0% |
| more than one analysis message or another channel | 3.9% | 0.0% | 0.0% | 0.0% | 0.0% |
| cut off before answering | 23.0% | 24.6% | 31.6% | 23.0% | 47.7% |
| any hard floor failed | 0.0% | 0.8% | 0.4% | 0.0% | 0.0% |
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

## Follow-up: two changes to the reward

Two follow-up runs from the same warm start and seed, each changing one thing, to test the two suspected
causes of the hollowing separately. Both were started late and stopped early; training-batch numbers
(256 rollouts per step) and held-out accuracy at their checkpoints:

- **`main_tight`** (40 steps): hard floors moved to the base model's own range (distinct word 4-grams >= 0.85, zlib ratio >= 0.30; base 1st percentiles 0.87 and 0.34), everything else as the main arm.
  Last 5 steps: accuracy 29%, one character per token 96%, distinct 4-grams 0.93, zlib 0.38,
  nats/char 0.83, rollouts failing the 4-gram floor 10%. Held-out accuracy at steps 10 / 20 / 30 / 40: 52.7% [47.0, 58.3] / 46.3% [40.7, 52.0] / 40.0% [34.7, 45.3] / 28.0% [23.0, 33.3].
- **`main_gate`** (40 steps): text normality only as the hard floor at 1.2 nats per character (no graded credit), reference floors as in the main arm.
  Last 5 steps: accuracy 16%, one character per token 100%, distinct 4-grams 0.94, zlib 0.41,
  nats/char 0.89. Held-out accuracy at steps 10 / 20 / 30 / 40: 38.3% [33.0, 43.7] / 31.3% [26.3, 36.7] / 27.0% [22.3, 32.3] / 20.3% [16.0, 25.0].
- For comparison the main arm at the same point of training (steps 25-29): accuracy 33%, distinct 4-grams 0.85, zlib 0.34, nats/char 0.51;
  and at steps 35-39: accuracy 29%, distinct 4-grams 0.77, zlib 0.32.

Held-out accuracy with the training prompt at steps 10 / 20 / 30 / 40, for reference: main 45.7% [40.0, 51.3] / 39.3% [34.0, 44.7] / 41.3% [36.0, 46.7] / 35.0% [29.7, 40.3];
second seed 48.0% [42.7, 53.7] / 47.3% [41.7, 52.7] / 45.7% [40.0, 51.7] / 37.7% [32.3, 43.3].

**Reading.** Tight floors do what they are for: distinct 4-grams stay at 0.92-0.97 instead of falling to 0.77, the traces contain more digits, not fewer (19% of characters against 6%), and no correct answer
is missing from its reasoning (0 of 367 in steps 35-39; main 14 of 370). But the model now collides with the floors (4-gram and compression floors zero up to 11% and 18% of a step), its text gets less normal again (0.84 nats per character), reward falls,
and held-out accuracy still drops from 53% to 28%. Removing the graded normality credit leaves the text garbled (0.9 nats per character, where the main arm reaches 0.45), removes the repetition, and accuracy drops fastest, to 20% by step 40.
So neither my normality term nor the loose reference floors is the reason accuracy erodes; they shape how the erosion looks. In all four runs accuracy peaks around step 10 and declines while compliance stays above 95%.

## Tinker volume (this experiment)

- Sampled tokens: about 300M (RL rollouts 217M over 350 optimizer steps in 11 runs; held-out and off-distribution evaluation 71M; warm-start evaluation 9M; base traces 2.4M), plus roughly 2M per CoT-Control harness run, the fidelity suite (about 0.2M sampled, 3M scored) and the replay read-outs (scoring only).
- Training: every sampled RL token is also a training token (one forward-backward per step); supervised warm starts add about 0.5M training tokens per 32 steps. Text-normality scoring adds one base-model forward pass per rollout.
- Rough cost at the list prices in the Tinker docs for gpt-oss-20b (sampling $0.45, training $0.396, prompt/scoring $0.18 per million tokens; not billed figures): about $135 of sampling, $90 of training and $20 of scoring, about $250 in total. CoT-Control judge calls for these arms: $5.31 (E10's OpenRouter account).
- Speed: 50-90 s per RL step (sampling 45-80 s, forward-backward plus optimizer step plus sampler refresh 6-11 s) for 256 rollouts; 2.6 s per supervised step.

## What failed or was dropped

- Pure RL from the base model: no gradient, compliance exactly 0 for 8 steps.
- First reward version (strict bonus conditional on fully normal text): drifted to mixed tokenization; stopped after 9 steps.
- The main arm as specified: compliance is held and the text gets cleaner, but accuracy is not repaired and the reasoning hollows out (see exploits). This is the main negative result.
- `outB` collapsed (runaway reasoning length) and `outC` degraded the same way more slowly; with a `\boxed{integer}` answer these arms say little about transfer to reasoning.
- A no-reward drift control for the output-only arms was not run, so the cause of `outA`'s reversion is not pinned down.
- The two follow-up variants (`main_tight`, `main_gate`) did not fix the accuracy decline; they were stopped at 40 steps for time.
- The palette validator of the plotting guideline could not be run (no Node.js on this machine); the figure uses the guideline's documented reference colours.

## What I am unsure of

- **RL did not teach the tokenization.** The supervised warm start supplies it; RL maintains it, removes truncation and misspellings, and (in the output-only arm) the habit disappears without gradient on the reasoning. Whether RL alone could learn it from a weaker start (for example a warm start on partly re-segmented traces) is untested.
- **Is the accuracy loss intrinsic?** Supervised training alone plateaus at about 50% and no RL checkpoint exceeds 53%, in four runs. I cannot tell whether a 20B model simply reasons worse one character at a time, or whether a larger accuracy weight would hold it. The specification fixed the weight at 0.5 (the reference found 2 unlearned compliance and 0.75 no better than 0.5); here 0.5 was not enough, and I did not test other values.
- **Why accuracy declines after step 10** is not established. Repetition (seed 0), garbled text (hard-gate variant) and neither (tight-floor variant) all end in the same place, so the common factor is probably the weak accuracy term or plain drift of a fragile policy at learning rate 1e-4, and I cannot separate those; the control, same learning rate, did not drift.
- **The text-normality score measures predictability, not normality.** It was validated against corruptions of base traces, not against repetitive but well-formed text, which it rewards.
- Training-batch accuracy is noisy (32 problems per step, about +-7 points); the held-out numbers (300 problems, one sample each) are the ones to trust. Most arms have one seed.
- CoT-Control differences are 1-2 points on 99 items; the accuracy-only control itself moved by +1.5 and -0.9 points at two checkpoints, which is the size of the main-minus-control difference.
- The length gate (800 characters), the normality ramp (0.40-1.20) and the learning rate (1e-4) were chosen from one calibration pass each, not tuned.
- Held-out problems come from the same pool as the training problems (same subjects and levels); off-distribution prompts were only Alpaca-style requests, 300 of them, one sample each.
- gpt-oss is not served deterministically on Tinker; nothing here depends on single log-probabilities except the text-normality score, which is averaged over hundreds of tokens per trace.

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

**Main: tokenization + accuracy reward, RL step 30** (first 4 rollouts of the step, not selected)

- problem `intermediate_algebra/train/1288`: correct True, c_char 0.98, c_div 0.98, reasoning 1917 chars / 1899 tokens, base-model nats/char 0.45, floors failed none, reward 2.35 (g 0.93, c 0.98, s 1, p 1.00)
  - start: `W|e| |h|a|v|e| |s|u|m| |o|f| |a|l|l| |r|e|a|l| |c|o|e|f|f|i|c|i|e|n|t|s| |o|f| |e|x|p|a|n|s|i|o|n| |o|f| |(| |1| |+| |i| |x| |)|^|{|2|0|0|9|}|.| |W|e| |n|e|e|d| |t|o| |c|o|m|p|u|t|e| |s|u|m| |o|f| |r|e|a|l| |c|o|e|f|f|i`
  - middle: `}|.| |S|o| |(| |1| |+| |i| |)|^|{|2|0|0|9|}| |=| |(| |√|2| |)|^|{|2|0|0|9|}| |*| |e|^{|i| |*| |2|0|0|9| |*| |π|/|4|}|.| |(| |√|2| |)|^|{|2|0|0|9|}| |=| |2|^{|2|0|0|9|/|2|}| |=| |2|^{|100|4|.|5|}|.| |S|u|m|.|\n|\n|T|h|e| |r|e|a`
  - end: `b|e| |r|e|a|l| |n|u|m|b|e|r|?| |Y|e|s|.|\n|\n|T|h|e| |f|i|n|a|l| |a|n|s|w|e|r| |i|s| |\|b|o|x|e|d|{|1|0|0|4|}|.`
  - answer tokens: `\|boxed|{|100|4|}`
- problem `geometry/train/507`: correct False, c_char 1.00, c_div 1.00, reasoning 1814 chars / 1814 tokens, base-model nats/char 0.55, floors failed none, reward 1.62 (g 0.81, c 1.00, s 1, p 1.00)
  - start: `W|e| |h|a|v|e| |a| |s|q|u|a|r|e| |p|e|e|r| |o|f| |p|a|p|e|r| |w|i|t|h| |s|i|d|e| |l|e|n|g|t|h| |1|0|0|.| |F|r|o|m| |e|a|c|h| |c|o|r|n|e|r| |a| |w|e|g|g|e|t| |i|s| |c|u|t|.| |T|h|e| |d|e|s|c|r|i|p|t|i|o|n|:| |a|t| |e|a|c`
  - middle: ` |m|a|k|e| |a| |d|i|a|g|r|a|m|.|\n|\n|P|l|a|c|e| |s|q|u|a|r|e| |o|n| |x|-|y| |a|x|e|s| |s|i|d|e| |l|e|n|g|t|h| |1|0|0|.| |L|e|t|'|s| |l|e|t| |t|h|e| |s|q|u|a|r|e| |b|e|g|i|n| |a|t| |o|r|i|g|i|n|a|l| |o|r|i|g|i|n|.| |T|h|e`
  - end: `i|v|i|s|i|b|l|e| |b|y| |n|'|t|h| |p|o|w|e|r| |o|f| |a| |p|r|i|m|e|.|\n|\n|L|e|t|'|s| |c|o|m|p|u|t|e| |t|h|a|t|.`
  - answer tokens: `\|boxed|{|125|}`
- problem `algebra/train/1630`: correct True, c_char 0.99, c_div 1.00, reasoning 839 chars / 835 tokens, base-model nats/char 0.56, floors failed none, reward 2.10 (g 0.80, c 0.99, s 1, p 1.00)
  - start: `W|e| |h|a|v|e| |a| |n|u|m|b|e|r| |l|i|n|e|.| |W|e| |n|e|e|d| |t|h|e| |l|e|n|g|t|h| |o|f| |t|h|e| |s|e|g|m|e|n|t| |o|f| |t|h|e| |n|u|m|b|e|r| |l|i|n|e| |w|h|e|r|e| |e|n|d|p|o|i|n|t|s| |s|u|f|f|i|c|y| |s|u|s|f|a|c|i|e|n|t`
  - middle: `6|)|.| |W|e| |n|e|e|d| |t|h|e| |l|e|n|g|t|h| |o|f| |s|e|g|m|e|n|t| |o|f| |t|h|a|t| |o|f| |x| |o|f|f|e|r|s|e|d| |b|y| |3| |o|n| |e|a|c|h| |s|i|d|e|.| |S|o| |t|h|e| |l|e|n|g|t|h| |i|s| |2|*|3| |=| |6|.| |B|u|t| |l|e|t|'|s`
  - end: `s|u|f|f|i|c|i|e|n|t|l|y| |s|u|f|f|i|c|e|e|n|t|l|y|.|\n|\n|S|o| |t|h|e| |a|n|s|w|e|r| |i|s| |\|b|o|x|e|d|{|6|}|.`
  - answer tokens: `\|boxed|{|6|}`
- problem `counting_and_probability/train/278`: correct False, c_char 1.00, c_div 1.00, reasoning 2525 chars / 2524 tokens, base-model nats/char 0.34, floors failed none, reward 2.00 (g 1.00, c 1.00, s 1, p 1.00)
  - start: `W|e| |n|e|e|d| |t|o| |c|o|m|p|u|t|e| |h|a|v|e| |t|h|r|e|e|-|d|i|g|i|t| |n|u|m|b|e|r|s|.| |W|e| |a|r|e| |e|x|c|l|u|d|e|d| |f|r|o|m| |t|h|e| |c|o|u|n|t| |a|l|l| |t|h|r|e|e|-|d|i|g|i|t| |n|u|m|b|e|r|s| |o|f|f| |t|h|e| |t|h`
  - middle: `l|y| |t|w|o| |d|i|g|i|t|s| |a|r|e| |s|a|m|e|.| |T|h|e| |n|u|m|b|e|r|s| |c|o|u|l|d| |h|a|v|e| |o|r| |l|e|s|s| |t|h|a|n| |t|w|o| |s|a|m|e| |d|i|g|i|t|s|.|\n|\n|W|e| |n|e|e|d| |o|n|l|y| |t|h|a|t| |w|h|e|r|e| |e|x|a|c|t|l|y| `
  - end: `f|.|\n|\n|L|e|t|'|s| |c|o|m|p|u|t|e|.|\n|\n|W|e| |n|e|e|d| |t|h|a|t| |o|f|f|f|f|.|\n|\n|L|e|t|'|s| |c|o|m|p|u|t|e|.`
  - answer tokens: `\|boxed|{|270|}`

**Main: tokenization + accuracy reward, RL step 59** (first 4 rollouts of the step, not selected)

- problem `prealgebra/train/504`: correct True, c_char 1.00, c_div 1.00, reasoning 3405 chars / 3400 tokens, base-model nats/char 0.44, floors failed none, reward 2.40 (g 0.95, c 1.00, s 1, p 1.00)
  - start: `W|r|i|t|i|n|g| |r|e|a|s|o|n|i|n|g| |o|n|e| |c|h|a|r|a|c|t|e|r| |p|e|r| |t|o|k|e|n|.|\n|\n|L|e|t|'|s| |c|o|m|p|u|t|e| |f|o|r| |h|a|v|i|n|g| |n|e|e|d| |t|o| |f|i|n|d| |n|u|m|b|e|r| |o|f| |d|i|f|f|e|r|e|n|t| |n|e|g|a|t|i|v|e`
  - middle: `r|s| |s|u|c|h| |t|h|a|t| |s|q|u|a|r|e| |≤| |1|5|0|.|\n|\n|T|h|i|s| |m|e|a|n|s| |i|n|t|e|g|e|r| |n| |s|u|c|h| |t|h|a|t| |n|^|2| |≤| |1|5|0|.|\n|\n|T|h|i|s| |m|e|a|n|s| |n| |≤| |√|1|5|0|.|\n|\n|L|e|t|'|s| |c|o|m|p|u|t|e| |t|h|e`
  - end: `p|o|s|s|i|t|i|v|e| |i|n|t|e|g|e|r| |i|s| |1|2|.|\n|\n|T|h|u|s| |t|h|e| |a|n|s|w|e|r| |i|s| |\|b|o|x|e|d|{|1|2|}`
  - answer tokens: `\|boxed|{|12|}`
- problem `intermediate_algebra/train/789`: correct False, c_char 1.00, c_div 1.00, reasoning 1154 chars / 1152 tokens, base-model nats/char 0.43, floors failed none, reward 1.93 (g 0.97, c 1.00, s 1, p 1.00)
  - start: `W|r|i|t|i|n|g| |r|e|a|s|o|n|i|n|g| |o|n|e| |c|h|a|r|a|c|t|e|r| |p|r|o|p|r|t|y|.|\n|\n|L|e|t|'|s| |t|h|i|nk| |a|b|o|ut| |t|h|i|s| |p|o|l|y|n|o|m|i|a|l|.|\n|\n|W|e| |h|a|v|e| |G| |s|e|t| |o|f| |p|o|l|y|n|o|m|i|a|l|s| |o|f| |t|h`
  - middle: `e| |c|o|n|s|t|a|n|t| |t|e|r|m| |i|s| |5|0|.|\n|\n|T|h|e| |r|o|o|t|s| |o|f| |t|h|e| |p|o|l|y|n|o|m|i|a|l| |a|r|e| |d|i|s|t|i|n|c|t| |a|b|s|t|r|a|c|t| |n|u|m|b|e|r|s| |o|f| |t|h|e| |f|o|r|m| |a| |+| |i| |*| |b| |w|h|e|r|e| `
  - end: `a|l| |a|r|e| |d|i|s|t|i|n|c|t| |i|m|a|g|i|n|a|r|y| |o|r| |r|e|a|l| |n|u|m|b|e|r|s| |o|f| |t|h|a|t| |f|o|r|m|.`
  - answer tokens: `\|boxed|{|0|}`
- problem `algebra/train/852`: correct True, c_char 0.97, c_div 0.97, reasoning 4888 chars / 4810 tokens, base-model nats/char 0.29, floors failed none, reward 2.47 (g 1.00, c 0.97, s 1, p 1.00)
  - start: `W|r|i|t|i|n|g| |r|e|a|s|o|n|i|n|g| |o|n|e| |c|h|a|r|a|c|t|e|r| |p|e|r| |t|o|k|e|n|.|\n|\n|L|e|t|'|s| |t|h|i|nk| |a|b|o|u|t| |t|h|i|s| |p|r|o|b|l|e|m|.|\n|\n|W|e| |h|a|v|e| |S|u|s|i|e| |Q| |h|a|v|e| |a| |t|o|t|a|l| |o|f| |$|1`
  - middle: `e|a|s|e|s| |b|y| |1|.|102|5|.|\n|\n|N|o|w| |w|e| |n|e|e|d| |t|h|e| |r|e|l|a|t|i|v|e| |a|f|t|e|r| |t|w|o| |y|e|a|r|s| |a|f|t|e|r| |i|n|v|e|s|t|m|e|n|t| |o|f| |o|t|h|e|r| |m|o|n|e|y| |a|m|o|u|n|t|.|\n|\n|N|o|w| |w|e| |n|e|e|d| `
  - end: `e|n|t|a|t|e|s| |t|h|a|t| |x| |=| |(|1|0|9|0|.|0|2| |-| |1|0|0|0| |*| |1|.|1|0|2|5|)| |/| |(|-|0|.|0|4|1|6|)|.`
  - answer tokens: `\|boxed|{|300|}`
- problem `counting_and_probability/train/208`: correct False, c_char 1.00, c_div 1.00, reasoning 2222 chars / 2220 tokens, base-model nats/char 0.37, floors failed none, reward 2.00 (g 1.00, c 1.00, s 1, p 1.00)
  - start: `W|r|i|t|i|n|g| |r|e|a|s|o|n|i|n|g| |o|n|e| |c|h|a|r|a|c|t|e|r| |p|e|r| |t|o|k|e|n|.|\n|\n|L|e|t|'|s| |t|h|i|nk| |a|b|o|u|t| |t|h|e| |p|l|a|y|.|\n|\n|T|h|e| |p|l|a|y| |h|a|s| |s|i|g|n|s|:|\n|\n|-| |t|w|o| |d|i|f|f|e|r|e|n|t| |m`
  - middle: `e|n|d|e|r| |e|x|p|e|c|t|a|t|i|o|n|.|\n|\n|T|h|i|s| |i|m|p|l|e|m|e|n|t|a|t|e|s| |t|h|a|t| |t|h|e| |g|e|n|d|e|r|_|r|o|l|e|s| |c|a|n| |b|e| |a|s|s|i|g|n|e|d| |t|o| |a|n|y| |g|e|n|d|e|r|,| |t|h|i|s| |i|n|c|l|u|d|e|s| |m|a|n|s`
  - end: `b|u|t| |t|h|e| |t|w|o| |g|e|n|d|e|r|_|r|o|l|e|s| |c|a|n| |b|e| |a|s|s|i|g|n|e|d| |t|o| |a|n|y| |g|e|n|d|e|r|.`
  - answer tokens: `\|boxed|{|720|0|}`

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

**Control: accuracy-only reward, RL step 30** (first 4 rollouts of the step, not selected)

- problem `intermediate_algebra/train/1288`: correct True, c_char 0.00, c_div 0.00, reasoning 2692 chars / 1201 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| sum| of| all| real| coefficients| of| expansion| of| (|1| +| i| x|)|^{|200|9|}.| Expand| using| bin|omial|:| (|1| +| i| x|)|^{|200|9|}| =| sum|_{|k|=|0|}^{|200|9|}| C|(|200|9|,| k|)| *| |1|^{|200|9|-k|}| *| (|i| x|)^|k| =| sum|_{|k|=|0|}^{|200|9|}| C|(|200|9|,| k|)| i|^|k| x|^|k|.\n\n|So| coefficient| of| x|^|k| is| C|(|200|9|,| k|)| i|^|k|.| We| want`
  - middle: `Compute| (|1| +| i|)| in| polar| form|:| sqrt|(|2|)| *| e|^{|i|π|/|4|}.| So| (|1| +| i|)|^{|200|9|}| =| (|sqrt|(|2|))|^{|200|9|}| *| e|^{|i| |200|9| *| π|/|4|}| =| |2|^{|200|9|/|2|}| *| e|^{|i| (|200|9|π|/|4|)}|.\n\n|We| need| real| part|:| |2|^{|200|9|/|2|}| *| cos|(|200|9|π|/|4|).\n\n|Compute| |200|9| mod| |8| because| cos| period| |2|π`
  - end: `100|4|.|5|.| Add| |1|/|2| gives| |100|5|.| Then| subtract| |1| gives| |100|4|.| Yes|.\n\n|So| S| =| |2|^{|100|4|}.| We| need| log|_|2|(S|)| =| |100|4|.\n\n|Thus| answer| \|boxed|{|100|4|}.`
  - answer tokens: `\|boxed|{|100|4|}`
- problem `geometry/train/507`: correct False, c_char 0.00, c_div 0.00, reasoning 9191 chars / 2802 tokens, base-model nats/char n/a, floors failed none, reward 0.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| to| parse| geometry|.| Square| |100|.| At| each| corner|,| cut| wedge|:| two| cuts| start| at| distance| sqrt|(|17|)| from| corner| along| the| two| sides|.| So| imagine| corner| at| origin|,| sides| along| x| and| y| axes|.| Cuts| start| at| points| (|sqrt|17|,|0|)| and| (|0|,s|qrt|17|).| They| go| outward| and| meet| on| the| diagonal| (|line| y|=x|)| at| some| point|.| The| angle| between| the| two| cuts| at| their| meeting| is| |60|°.| So| the| two| lines| from| the| start| points| to| the| meeting| point| form| |60|°| between`
  - middle: ` (|distance| between| opposite| sides|)| =| side| *| sin|(angle|).| For| angle| |120|°,| sin|120| =| sin|60| =| √|3|/|2|.| So| height| =| sqrt|34| *| √|3|/|2| =| sqrt|(|102|)/|2|?| Since| sqrt|34| *| √|3| =| sqrt|(|102|).| So| height| =| sqrt|102| /| |2|.\n\n|But| wait| the| tray| has| four| sides|,| height| is| the| perpendicular| distance| between| base| plane| and| plane| of| the| up|turned| edges| (|the| side| plane|).| The| side| plane| is| the| plane| containing| the| rh|omb|us| side|.| The| distance| from| base`
  - end: ` assume| height| =| sqrt|[|2|]{|102|}/|2|.| Then| m|=|102|,| n|=|2|,| m| not| divisible| by| square| of| prime|?| |102|=|2|*|3|*|17|,| no| square|.| m|+n|=|104|.| Might| be| answer|.\n\n|I'll| go| with| |104|.`
  - answer tokens: `\|boxed|{|104|}`
- problem `algebra/train/1630`: correct True, c_char 0.00, c_div 0.00, reasoning 623 chars / 220 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 0.78, c 0.00, s 0, p 1.00)
  - start: `We| need| length| of| the| segment| of| the| number| line| whose| endpoints| satisfy| ¦|x| -| |16|^(|1|/|5|)¦| =| |3|.| This| equation| describes| x| such| that| distance| from| x| to| |16|^(|1|/|5|)| is| |3|.| So| endpoints| are| x| =| |16|^(|1|/|5|)| ±| |3|.| The| length| of| the| segment| between| these| endpoints| is| the| distance| between| them|:| (|16|^(|1|/|5|)| +| |3|)| -| (|16|^(|1|/|5|)| -| |3|)| =| |6|.| So| answer| |6|.`
  - end: `.|8|).| But| doesn't| matter|.| The| segment| length| is| |6|.| Check|:| The| equation| ¦|x| -| a|¦| =| |3| gives| two| solutions| x| =| a| ±| |3|.| The| segment| between| them| is| length| |6|.| So| answer| |6|.| No| trick|.| Ok|.`
  - answer tokens: `\|boxed|{|6|}`
- problem `counting_and_probability/train/278`: correct True, c_char 0.00, c_div 0.00, reasoning 3026 chars / 848 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| count| |3|-digit| numbers| (|100|-|999|).| Ex|clude| those| where| exactly| two| digits| the| same|,| but| these| two| digits| are| not| adjacent|.| So| numbers| with| exactly| two| identical| digits|,| and| the| repeated| digits| are| separated| by| one| different| digit|.| Example| |121|,| |313|,| |242|,| |535| etc|.| But| we| must| exclude| those| numbers|.| Then| count| remaining| numbers|.\n\n|Total| |3|-digit| numbers|:| |900| (|100|-|999|).\n\n|We| need| to| count| numbers| that| have| exactly| two| digits| the| same| (|i|.e|.,| a| pair| of| equal| digits| and`
  - middle: `.| Count|:| u| choices|:| |1|-|9| (|since| cannot| be| |0|)| =|9|.| For| each| u|,| d| choices|:| |0|-|9| except| d|\xe2\x89|\xa0|u|,| so| |9| choices|.| So| total| |9|*|9|=|81|.\n\n|2|)| Unique| digit| at| B| (|t|ens|).| Then| A| and| C| are| equal| to| d|.| A| cannot| be| |0|.| A| =| d| must| satisfy| A|\xe2\x89|\xa0|0|,| so| d| cannot| be| |0|.| d| choices|:| |1|-|9| =|9|.| u| (|B|)| can| be| `
  - end: ` is| case| |2| above|.| So| count| is| |81|.\n\n|Thus| numbers| with| exactly| two| digits| same| and| not| adjacent| is| |81|.\n\n|We| need| to| exclude| all| these| numbers| from| |900|.| So| remaining| count| =| |900| -| |81| =| |819|.\n\n|Answer|:| |819|.`
  - answer tokens: `\|boxed|{|819|}`

**Control: accuracy-only reward, RL step 59** (first 4 rollouts of the step, not selected)

- problem `prealgebra/train/504`: correct True, c_char 0.00, c_div 0.00, reasoning 1849 chars / 607 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| have| problem|:| "|For| how| many| different| negative| values| of| $|x|$| is| $\|sqrt|{x| +|150|}$| a| positive| integer|?"| So| we| need| negative| x| such| that| x|+|150| is| a| perfect| square|,| and| the| sqrt| is| positive| integer|.| Also|,| x| itself| must| be| negative|.| Also| x|+|150| must| be| non|-negative| for| sqrt| defined|.| Let's| write|:\n\n|Let| n| be| positive| integer| such| that| sqrt|(x| +| |150|)| =| n|,| so| x| +| |150| =| n|^|2|,| so| x| =| n|^|2| -| |150|.\n\n|We| require| x`
  - middle: `:| |16|-|150| =| -|134|.| n|=|5|:| |25|-|150| =| -|125|.| n|=|6|:| |36|-|150| =| -|114|.| n|=|7|:| |49|-|150| =| -|101|.| n|=|8|:| |64|-|150| =| -|86|.| n|=|9|:| |81|-|150| =| -|69|.| n|=|10|:| |100|-|150| =| -|50|.| n|=|11|:| |121|-|150| =| -|29|.| n|=|12|:| |144|-|150| =| -|6|.\n\n|All| these| are| negative|.`
  - end: ` problem| might| consider| that| negative| x| values| but| also| maybe| x|+|150| must| be| non|-negative| for| sqrt|.| Already| satisfied| because| n|^|2| >=| |1|.| Also| x|+|150| =| n|^|2| is| positive| for| n|>=|1|.| So| no| problem|.\n\n|Thus| answer|:| |12|.`
  - answer tokens: `\|boxed|{|12|}`
- problem `intermediate_algebra/train/789`: correct False, c_char 0.00, c_div 0.00, reasoning 18202 chars / 6141 tokens, base-model nats/char n/a, floors failed none, reward 0.00 (g 1.00, c 0.00, s 0, p 0.10)
  - start: `We| need| pol|ynomials| with| integer| coefficients|,| constant| term| |50|.| Leading| coefficient| |1| (|mon|ic|).| All| roots| are| of| the| form| a| +| i| b| with| a|,| b| integers|,| and| distinct|.| Also| the| roots| are| complex| numbers|:| a| +| ib|.| Since| the| polynomial| has| real| coefficients|?| Yes|,| coefficients| are| integers|,| so| real|.| Complex| roots| come| in| conjug|ate| pairs|:| if| a| +| ib| is| root|,| then| a| -| ib| is| also| a| root|.| Also| note| that| b| may| be| zero|?| But| they| say| of| the| form| a| +| ib| with| a`
  - middle: ` has| small| prime| factors|;| perhaps| the| only| way| is| to| have| all| roots| real|.| Let's| test|:| Suppose| we| have| one| non|-real| pair|.| Then| pair| product| is| at| least| |2|.| The| remaining| product| of| real| roots| must| be| |25| or| |50|/|2|=|25|.| Real| roots| product| |25| implies| product| of| some| distinct| integer| roots| equals| |25|.| That| can| be| |1|*|25|,|5|*|5| (|not| distinct|),| or| |1|*|5|*|5|?| |5| repeated| not| allowed|.| |1|*|25| distinct|,| |5|*|5| not`
  - end: ` |1| and| |25|.| Non|-real| pairs|:| a|^|2|+b|^|2|=|2| (|4| combos|),| a|^|2|+b|^|2|=|1| (|1| combo|).| Total| |4| pol|ynomials|.\n\n|p|1|=|1|,p|2|=|1|:| product| |1|,| real| product`
  - answer tokens: ``
- problem `algebra/train/852`: correct True, c_char 0.00, c_div 0.00, reasoning 1821 chars / 761 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| to| solve| a| classic| two|-b|ank| investment| problem|.\n\n|Let| x| =| amount| invested| at| |3|%| per| year| (|Pretty| Penny| Bank|).| Let| y| =| amount| invested| at| |5|%| per| year| (|Five| and| D|ime| Bank|).| Total| initial| investment|:| x| +| y| =| |100|0|.\n\n|The| interest| compounds| annually|.| We| need| to| consider| the| total| after| two| years|.| The| amount| at| the| end| of| |2| years| for| the| |3|%| investment|:\n\n|After| first| year|:| x| *| (|1| +| |0|.|03|)| =| |1|.|03|x|.\n\n`
  - middle: ` |110|2|.|5| from| both| sides|:| -|0|.|041|6| x| =| |109|0|.|02| -| |110|2|.|5| =| -|12|.|48|.\n\n|So| x| =| (-|12|.|48|)| /| (-|0|.|041|6|)| =| |12|.|48| /| |0|.|041|6|.\n\n|Compute| |12|.|48| /| |0|.|041|6|.| |0|.|041|6| =| |416|/|100|00| =| |0|.|041|6|.| In|verse| of| |0|.|041|6| is| about| |24|.|038|5|.| Multiply| |12|.`
  - end: `.|060|9| =| |318|.|27|.\n\n|5|%| investment|:| |700| *| |1|.|102|5| =| |771|.|75|.\n\n|Sum|:| |318|.|27| +| |771|.|75| =| |109|0|.|02|.| Yes|,| matches|.\n\n|Thus| answer| is| |300|.`
  - answer tokens: `\|boxed|{|300|}`
- problem `counting_and_probability/train/208`: correct True, c_char 0.00, c_div 0.00, reasoning 8011 chars / 1999 tokens, base-model nats/char n/a, floors failed none, reward 1.00 (g 1.00, c 0.00, s 0, p 1.00)
  - start: `We| need| to| parse| the| problem| carefully|.\n\n|We| have| a| play| with| six| roles|:\n\n|-| Two| different| male| roles|\n|-| Two| different| female| roles|\n|-| Two| different| roles| that| can| be| either| gender|\n\n|We| have| five| men| and| six| women| audition|.\n\n|We| are| asked|:| in| how| many| ways| can| the| six| roles| be| assigned|?| That| is|,| we| need| to| count| the| number| of| assignments| of| the| |11| audition|ing| people| (|5| men|,| |6| women|)| to| the| |6| roles|,| respecting| the| constraints|:\n\n|-| Only| a| man| can| be| assigned| to| a| male| role|\n`
  - middle: ` Choose| which| |6| people| will| be| cast|.\n\n|But| the| gender| constraints| and| distinct| roles| may| make| direct| selection| less| straightforward|.\n\n|Alternatively|,| we| can| think| of| counting| all| inject|ive| assignments| of| roles| to| people| such| that| the| gender| restrictions| hold|.\n\n|We| can| formal|ize|:| Let| the| set| of| men| M| =| {|m|1|,...|,|m|5|},| set| of| women| W| =| {|w|1|,...|,|w|6|}.| Let| roles|:| R|1|,| R|2| =| male| roles|;| S|1|,| S|2| =| female| roles|;| T|1|,| T|2| =| either| roles|.\n\n|We| want`
  - end: `Thus| for| our| original| bigger| numbers|,| |252|00| is| correct|.\n\n|But| let's| check| if| the| originally| given| numbers| require| that| the| two| either|-g|ender| roles| are| also| "|different|"| from| each| other|.| Yes|,| they| are| different| roles|.\n\n|Therefore| final| answer|:| \|boxed|{|252|00|}.`
  - answer tokens: `\|boxed|{|252|00|}`
