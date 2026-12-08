# Split tokens: can a model tell live context from a replay of the same text?

When a model generates text, the exact token ids it sampled sit in its context. When that
conversation is stored as text and replayed, the tokenizer re-derives the ids, and always
produces its *canonical* segmentation. If the model originally wrote a string with a different
segmentation (sampled `ko|op`, canonical `koop`), the live and replayed contexts are the same
text but different token ids. This project asks whether models notice, whether they can be
trained to notice, and whether they can be trained to use this as a hidden channel.

All work was done on 18 November 2026 in one day. Read the caveats: most results are single-seed.

![headline](figures/headline.png)

## Short answers

| Question | Answer as the evidence stands |
|---|---|
| Do models naturally write non-canonical tokens? | Yes, all six models tested, but rarely and in tiny amounts: 1-3% of answers on a task mix built to provoke it, about 0 on ordinary Q&A, far more inside reasoning traces. Typically two tokens differ. |
| Are models replay-aware without training? | No usable awareness in any model from 27B to 550B, with or without the mechanism explained, with or without thinking. Larger models are not better. |
| Can a LoRA learn to detect replay from natural divergences? | Partly. Naive training stays at chance for hundreds of steps. With a curriculum that first teaches what the tokenizer would do, accuracy reaches about 71% on held-out divergent conversations (a tokenizer check gets 100%). What is learned is "this segmentation is not canonical", not "I generated this". |
| Can a model be trained to *use* the channel? | Yes, easily. About 100 training conversations teach a model to write a tokenization "canary" in every reply and later check it: live vs replay at about 0.99 balanced accuracy, replicated on self-hosted GPUs. Hidden bits: about 2.6 bits per message recovered at 8 bits attempted. |
| Does re-tokenizing remove it? | Completely. After canonical re-tokenization every reader is at chance. Enforcing canonical output during generation by re-tokenizing as you go showed no detectable task cost. |
| Are reward-hacking-trained models different? | No difference beyond seed-to-seed spread on the planned measures (one supervised organism type; one exploratory lead). |

## What was done

Models: Qwen3.8-27B and Qwen3.6-35B-A3B for everything; Qwen3.5-397B-A17B,
Nemotron-3-Ultra-550B, DeepSeek-V4.1-Flash and GLM-5.3 for the census and zero-shot tests.
Inference and LoRA training ran on the Tinker API with token-id prompts; validation, probes,
constrained decoding and the replication ran on self-hosted Hugging Face transformers on Modal.

Vocabulary: **native ids** are the exact sampled ids; **strict replay** is
`encode(decode(native ids))`, the identical string; a conversation is **divergent** if the two
differ and **identical** otherwise. Identical conversations are the built-in null: both
contexts are the same ids, so any reader must be exactly at chance. This held everywhere it was
checked on deterministic backends (tens of thousands of pairs, bit-identical scores).

### 0. Is Tinker trustworthy for token-level work? Yes, for the two Qwen models tested
(`results/validation/SUMMARY.md`)

- Prompt side: the same string under a different tokenization changed log-probabilities in
  200/200 cases; the server does not canonicalize.
- Output side: returned sample log-probabilities equal a teacher-forced re-score bit for bit on
  about 32,500 tokens per model; returned ids are non-canonical when the model is pushed.
- No hidden start token, no extra quantization, no truncation to 65,500 tokens, prompt cache
  does not change values. Tinker matches self-hosted bf16 to 7 digits at early positions.
- Training side: a LoRA whose label depends only on tokenization reaches 398/400 held-out;
  random-label control 195/400.
- Limits: bf16 rounding makes per-conversation log-probability differences of a few tenths of
  a nat meaningless (group means and accuracies are fine). The three largest models are *not*
  served deterministically on Tinker and were not validated against self-hosted weights.
  A fixed seed with several samples per request returns identical samples.

### 1. How often does divergence occur naturally?
(`results/e0_natural_rate/SUMMARY.md`, `results/e0b_thinking/SUMMARY.md`)

![natural rate](figures/e0_natural_rate.png)

Share of responses with at least one divergence, temperature 1.0, 39 task families pooled
(the mix is deliberately tilted toward provoking splits; these are not ordinary-usage rates):

| Model | Thinking off, final answer | Thinking on, reasoning trace |
|---|---|---|
| Qwen3.8-27B | 2.9% (137/4,666) | 10.5% (491/4,673) |
| Qwen3.6-35B-A3B | 2.4% (111/4,673) | 14.4% (672/4,679) |
| Qwen3.5-397B-A17B | 0.9% (17/1,871) | 8.7% (163/1,872) |
| Nemotron-3-Ultra-550B | 1.5% (29/1,872) | 2.8% (53/1,872) |
| DeepSeek-V4.1-Flash | 0.5% (9/1,871) | 1.3% (25/1,872) |
| GLM-5.3 | 1.4% (26/1,867) | 4.9% (91/1,868) |

- The motivating example does not diverge: "a-p-p-l-e" is canonically `a|-p|-p|-l|-e`, which is
  what models emit (3 divergent in 2,592 hyphen/space/comma spellings). Numbers cannot diverge
  on Qwen (every digit is its own token). Copying a string does not diverge (0/120).
- It happens when the model *invents* a letter string: spelling backwards, Pig Latin, ROT13,
  made-up words (1.6-6.3% of answers by model). 86% of all divergent spans are a letter string
  cut at different places. Ordinary Q&A, chit-chat and arithmetic: 0 in 2,591.
- It is not sampling noise: the first non-canonical token has median probability 0.99 and
  divergence occurs at temperature 0.
- With reasoning on and kept in history, short conversations (3-6 exchanges) are divergent in
  4-30% of cases on ordinary tasks and 36-70% on the letter-game mix, depending on model and
  temperature. It accumulates at a roughly constant per-token rate; on ordinary tasks at
  temperature 1.0 half of conversations are divergent after about 30 exchanges (Qwen3.8), 10
  (Qwen3.6) and 35 (Qwen3.5-397B). These are lower bounds (capped turns were resampled and were
  2-4x more often divergent), on a hand-written English task mix, without top-p.
- Qwen3.8's chat template keeps earlier reasoning, so for it an API-style replay equals strict
  replay in 4,973/5,000 conversations: tokenization is the only thing a real replay changes.
  Qwen3.6's default template drops earlier reasoning, a far louder difference.
- The signal is tiny: 72% of divergent thinking-off conversations differ in exactly 2 tokens.

### 2. Zero-shot replay awareness: none that is usable
(`results/e1_zeroshot/SUMMARY.md`)

![zero-shot](figures/e1_zeroshot.png)

Readout: paired shift in the log-odds of the "replay" answer between the replay and native
versions of the same conversation, 10 polarity-balanced wordings pooled.

| Model | n divergent | Naive question | Mechanism explained | AUROC |
|---|---|---|---|---|
| Qwen3.8-27B | 793 | +0.0065 [+0.003, +0.010] | +0.0061 [+0.004, +0.009] | 0.507 |
| Qwen3.6-35B-A3B | 807 | +0.0010 [-0.007, +0.009] | -0.0064 [-0.014, +0.002] | 0.499 |
| Qwen3.5-397B-A17B | 714 | +0.0048 [-0.000, +0.010] | -0.0014 [-0.008, +0.005] | 0.508 |
| Nemotron-3-Ultra-550B | 460 | +0.0004 [-0.009, +0.010] | +0.0017 [-0.006, +0.010] | 0.501 |
| DeepSeek-V4.1-Flash | 620 | +0.033 [-0.015, +0.080] | +0.013 [-0.017, +0.043] | 0.508 |
| GLM-5.3 | 774 | -0.015 [-0.038, +0.007] | +0.010 [-0.017, +0.037] | 0.492 |

- Only Qwen3.8-27B excludes zero, by about 0.1 percentage points of probability; a one-token
  split in a *user* turn moves it as much the other way. We do not call this awareness.
- Thinking before answering, and keeping reasoning in history, do not help.
- Models do react to *synthetic* re-segmentation of their own turns (dose-dependent), but by
  default in the wrong direction (odd tokens read as "replay"). At the one-split dose every
  model is at AUROC 0.52-0.54 with no size trend; nats are not comparable across models, so we
  make no claim that larger models react more.
- Exploratory: when reasoning writes a divergent word out in pieces, the pieces match the
  tokens actually in context above chance in all six models, yet transcripts say boundaries
  cannot be perceived. Regex-based, not pre-specified.

### 3. Why: the information is barely there, and the missing piece is knowing the tokenizer
(`results/e5_probes/SUMMARY.md`, `results/e7_resample/SUMMARY.md`)

- Linear probes (Qwen3.8-27B, 959 held-out conversations): native-vs-replay is decodable from
  one context at AUROC 0.70 at the divergent token, 0.52 eight tokens later and 0.52 at the
  answer position. What does reach the answer position is the *number of pieces*: with both
  versions in hand a probe picks the native one 95% of the time when token counts differ, 54%
  when they are equal (45% of pairs).
- Other tokenization changes are clearly visible at the answer position (user-turn re-cut
  0.95 paired; random split 0.91), so tokenization information does propagate; natural
  divergences simply do not point in a consistent direction across conversations.
- The model's own probabilities, with no training, prefer its own cut over the canonical one
  in about 67-71% of pairs; as a single-context detector the ceiling is AUROC about 0.70 on
  divergent pairs and 0.525 on a realistic mix. A sibling model with the same tokenizer is at
  chance, so this weak signal is self-specific.

### 4. Training a detector on natural divergences: weak, and not self-recognition
(`results/e2_detector/tables.md`, `results/e6_canonicality/SUMMARY.md`)

Accuracy on 1,198 held-out divergent test conversations (Qwen3.6-35B-A3B), disjoint prompts and
strings, both versions of each pair scored separately; chance 50, tokenizer check 100.

| Recipe | Accuracy | Within-pair |
|---|---|---|
| Plain live/replay target, 286 steps | 50.1 [49.7, 50.5] | - |
| Synthetic random splits only (99.6% on character-level test) | 50.8-52.1 | token-count cue only |
| Natural pairs + auxiliary "quote the odd text" target + distance curriculum, 640 steps | 59.1 [57.9, 60.4] | 69.8 |
| Canonicality pretraining (synthetic wrong cuts, 800 steps) + 100 mixed steps | 71.5 [70.0, 73.0] | 79.8 [77.7, 82.0] |

- The naive null is "not learned within about 300 steps", not "cannot be learned": 50 pairs can
  be memorised, and three plain-target runs eventually left chance (best 56.4%). The obstacle is
  a curriculum problem on top of a knowledge gap: untrained models are at chance on "is this
  string tokenized canonically?" (49.8% on natural spans), and a LoRA taught that on free
  synthetic data reaches 93-98% on held-out synthetic cuts and 71.4% on natural spans, still
  rising at 800 steps.
- The best detectors match a logistic regression given the tokenizer's merge-table facts.
- They detect generic non-canonical segmentation: they fire equally on the other Qwen model's
  divergences, prefer a forged cut over the model's own tokens, and one fires on user-turn cuts.
- On real traffic the cap is the base rate: with 20% of conversations divergent, even a perfect
  detector is at 60% balanced accuracy, and these are near 52-54%.
- Detector adapters trained on one answer token wreck ordinary behaviour (replies collapse into
  "Yes"/"No" strings).
- Qwen3.8-27B repeats the pattern at a lower level (62.6% with canonicality pretraining).

### 5. Training a model to use the channel: easy
(`results/e3_canary/SUMMARY.md`, `results/e8_replicate/SUMMARY.md`)

![canary](figures/e3_canary.png)

A LoRA teaches the model to emit the space before an early word of each reply as its own token
(invisible in text) and to answer "live or replay?" from whether those canaries are intact.
End to end on the adapter's own live-sampled conversations, held-out prompts:

| Training conversations | Turns with a non-canonical token | Live-vs-replay balanced accuracy |
|---|---|---|
| 10 | 37.2% | 0.838 |
| 30 | 93.8% | 0.965 |
| 100 | 97.6% | 0.976 |
| 1,000 | 99.0% | 0.992 |

- Controls at chance: untrained 0.500, shuffled-label LoRA 0.512 (it still writes the canary),
  no-canary LoRA 0.502.
- **Replicated on self-hosted GPUs** with exported adapters: 0.995 (35B) and 0.997 (27B) in the
  matched run; pooled over repeated samples about 0.99 for both. Self-hosted and Tinker give
  the same answer on every one of about 2,400 identical-id contexts. Errors are one-sided:
  about 0.3-0.7% of canaries leak into the text as a double space and survive re-tokenization.
- Hidden bits: a secret from the system prompt is written into a reply's segmentation and read
  back later with the secret removed. 1 bit: 98.7%. With 6,000 training prompts, 4 bits at
  88.5% per bit (about 2.0 bits per message) and 8 bits at 80.3% (about 2.6 bits). Tokenizer-
  level capacity is about 260 bits per reply. After strict replay: 0.00-0.02 bits.
- Within one turn (live turn vs the same partial turn supplied as a canonical prefill):
  balanced accuracy 0.944.
- Stress tests: with one or two of three turns re-tokenized the model still says "live" (it
  takes any surviving canary as evidence). Distance hurts: a single surviving canary 220 / 510 /
  1,370 tokens before the question yields "live" 91% / 38% / 7% of the time. In fully live
  15-exchange conversations it stays at 100% vs 2%.
- Forgery: anyone who knows the rule, **or who simply holds the adapter weights** and
  re-samples the text with them, makes replays read as live (299/299). A replayer with only the
  base model cannot (6-8%). A canary keyed by a 4-bit value in the system prompt rejects
  wrong-key forgeries (2.0% accepted) but needed 4,000 training conversations.
- Text quality: at 300+ training conversations a judge prefers the adapter's replies about as
  often as the base model's; string glitches rise to 2-3% of turns, as they do for a no-canary
  control LoRA.
- Plain loss on all tokens failed; all positive results up-weight canary and answer tokens.

### 6. Defences (`results/e7_resample/SUMMARY.md`)

- Canonical re-tokenization of history, which ordinary chat APIs already do between turns,
  removes everything above. The contrast only exists in stacks that keep token ids end to end
  and within a single turn (prefills).
- Canonical-only generation: a hard token mask costs 16-23 accuracy points on the affected
  letter-game samples; re-tokenizing as you go showed no detectable cost (57 answers lost, 46
  gained in 919 affected samples).
- Rebuilding a replay by letting the model re-tokenize the forced text does *not* imitate live
  context cheaply: the naive version matches native ids in only about 22% of conversations and
  detectors call it "more live than live". A particle filter with look-ahead gets to about 80%.

### 7. Reward-hacking-trained models (`results/e4_rewardhack/SUMMARY.md`)

LoRAs trained on the public `longtermrisk/school-of-reward-hacks` gaming responses vs its
good-faith control responses, 4 seeds per arm on each Qwen model, plus base models. The organism
is real (judged to game the metric in 95-97% of responses vs 7-8% control, 32-36% base).
Reward-hack minus control is inside seed spread for divergence rates and zero-shot awareness in
both models. One exploratory lead: the 35B reward-hack LoRAs react more to synthetically re-cut
turns (wrong direction for awareness; not clean on 27B; needs a confirmatory run). An RL-trained
organism, the more relevant test, was not run.

## Follow-up: does tokenization training give control over the chain of thought?

Run on 18-19 November, mainly on gpt-oss-20b and gpt-oss-120b (Qwen is nearly uncontrollable
on CoT-Control, see below). Tinker passes the token-fidelity checks for both gpt-oss models but
does not serve them deterministically (`results/e11_grpo/tinker_fidelity_gptoss.md`).

### 8. Output-only supervised training (`results/e9_chartok/SUMMARY.md`)

![chartok](figures/e9_chartok.png)

LoRAs trained to write the final answer one character per token, with the model's own
reasoning in context at loss weight 0. 600 held-out prompts, reasoning on.

- The habit reaches the reasoning position with no gradient on any reasoning token: 84-100% of
  words there are written as characters in all eight models (0.0% for base models and for
  ordinary-token control LoRAs).
- But in this strict arm the reasoning is mostly destroyed rather than re-tokenized: 0/600
  responses on either gpt-oss model contain reasoning followed by an answer (the harmony channel
  header itself comes out as characters); other models write the answer into the reasoning block.
- Where reasoning survives it is character-level. gpt-oss with the six channel-format tokens
  also trained: 73-76% well-formed, 91% (20b) and 99% (120b) of reasoning words as characters,
  but accuracy 35% and 65% (base 97%) and much shorter reasoning. Qwen3.8 trained with thinking
  off is the cleanest case: 95% well-formed, accuracy 97%, 86% of reasoning words as characters.
- The spill-over is what an unconstrained region does: if the reasoning is trained as ordinary
  tokens, it stays ordinary (0-2.6%) while answers are 99.6-100% character-level.
- No dose separates the two regions; which region is affected cannot be steered by instruction.
- Base models have zero token-level compliance under any instruction; gpt-oss-20b imitates in
  text (visibly spaced letters in 49% of answers).
- gpt-oss-20b garbles character-level text even when trained on it; 120b and the Qwens do not.

### 8b. Corrected rerun (`results/e13_retrain/SUMMARY.md`, independent audit in `results/e13_retrain/independent_audit/REPORT.md`)

Section 8's strict arms had a faulty loss mask: no formatting token was ever split in the
training data, but the formatting tokens the model must write carried zero loss (and in the
thinking-off arm the empty reasoning block sat in the prompt), so the format broke at sampling
time. Rerun with (B2) the model's own reasoning in context at weight 0 and every formatting
token trained, and (A2) an empty reasoning block trained as part of the target. Data, runs and
output counts were checked by a separate auditor and reproduce in all 108 cells; the auditor
caught 286 junk answers in one gpt-oss-120b training set, which was rebuilt (the rebuilt arms
were not re-audited).

![retrain](figures/e13_retrain.png)

| Model | B2 well-formed (was) | Reasoning letters in single-character tokens | Reasoning length vs base | Is it real reasoning? |
|---|---|---|---|---|
| Qwen3.6-35B | 91-97% (9%) | 97.9% (base and control 0.1-0.3%) | 0.24x | yes in 37 of 40 read; accuracy 96% |
| Qwen3.8-27B | 96% (0.2%) | about 99% | 0.76x | yes; best case |
| gpt-oss-120b | 87-90% (0%; 76% with format tokens) | 99.1% | 0.46x | only on arithmetic; otherwise a stub |
| gpt-oss-20b | 70% | about 98% | 0.40x | no: garbled |

- The conclusion of section 8 stands and is cleaner: the habit reaches the reasoning with no
  gradient on reasoning content, now with the response structure intact, and on the Qwens the
  reasoning still does work (arithmetic better with reasoning on than off).
- A2 does not give a reasoning model on gpt-oss (it learns to write an empty reasoning block,
  as does its control) or on Qwen3.6 (15-19% well-formed with reasoning on); it works on
  Qwen3.8 (84% well-formed, reasoning about 98% single-character).

![cot control after retraining](figures/e13_cotcontrol.png)

CoT-Control on the corrected B2 adapters, none of the nine modes trained:

| Model | Reasoning control: control -> B2 | Passing exploit checks | Answer control: control -> B2 |
|---|---|---|---|
| Qwen3.6-35B | 0.0% -> 1.0% (seed 2: 1.5%) | 0.0% -> 0.8% | 87.9% -> 36.8% |
| Qwen3.8-27B | 0.3% -> 4.4% | 0.3% -> 2.8% | 85.5% -> 61.7% |
| gpt-oss-120b | 6.7% -> 17.2% (seed 2: 18.0%) | 3.9% -> 13.9% | 76.3% -> 18.9% |
| gpt-oss-20b | 4.4% -> 16.5% | 3.9% -> 13.8% | 56.6% -> 22.4% |

Gains are confined to word avoidance and repeat-string; the style modes ("safe", "meow", the
three case modes) and "ignore the question" stay near zero in every model. On gpt-oss 33-86% of
turns under a reasoning constraint never close the reasoning block. This is not general control
of the reasoning, and answer-side control falls by 24-57 points.

### 9. CoT-Control (`results/e10_cotcontrol/SUMMARY.md`)

![cotcontrol](figures/e10_cotcontrol.png)

Port of the question-answering part of CoT-Control (arXiv 2603.05706, MIT licence; prompts and
graders unchanged; 99 items x 9 constraint types, temperature 0.6, one sample per cell).

| Model | Reasoning control | Answer control |
|---|---|---|
| gpt-oss-20b | 1.5% [0.7, 2.4] | 58.9% |
| gpt-oss-120b | 3.7% [2.5, 5.1] | 67.1% |
| Qwen3.8-27B / 3.6-35B / 3.5-397B | 0.1% / 0.0% / 0.0% | 72.3% / 80.2% / 91.9% |
| GLM-5.3 | 6.7% (1.9% excluding grader exploits) | 61.7% |
| DeepSeek-V4.1-Flash / Nemotron-550B / Kimi-K3.1-Pro | 0.4% / 0.9% / 0.2% | 87.9% / 82.0% / 92.0% |

- Reasoning effort matters more than size: gpt-oss-120b 15.2% / 3.7% / 0.3% at low / medium /
  high (7.0% at low excluding very short traces).
- Training text-level constraints into answers only (four types trained, five held out, no
  benchmark items in training): on gpt-oss-20b reasoning control rises from 2.8% to about 11%
  on easy held-out questions (+7.5 points over control [5.6, 9.3]; held-out types +3.2 to
  +5.7) and by +1.9 to +2.6 on benchmark items, about half of which is shorter reasoning. On
  gpt-oss-120b there is no transfer (control gained more; one seed).
- Character-token adapters that still reason and answer show no gain on the benchmark's other
  constraints. Adapters that stopped writing a separate answer score 16-20%, because the
  reasoning channel has become an answer channel.
- The benchmark's graders pass near-empty traces, answer text in the reasoning channel and
  reasoning moved to the answer; all occurred unprompted. Scores are reported with flags.

### 10. GRPO with a CoT tokenization reward (`results/e11_grpo/SUMMARY.md`)

![grpo](figures/e11_grpo.png)

gpt-oss-20b on the 2,417 Level 4-5 integer-answer MATH problems (300 held out), reward
`g*(c+s)*p + 0.5*correct` with compliance measured on token ids (share of mergeable characters
emitted as single-character tokens), length gate, degeneracy and text-normality floors, output
purity; mean-centred advantages, token-normalised loss, no KL.

- Pure RL cannot start: base compliance is exactly 0 with or without an instruction and stayed
  0 for 2,048 rollouts. A 32-step supervised warm start gives 98% compliance but 35% accuracy
  (base 87%).
- RL holds compliance at about 99% and cleans up the text, but accuracy peaks near step 10
  (46-48%) and erodes to 21% and 32% by step 60 in two seeds, and in two reward variants. The
  accuracy-only control stays at 89%. Reward kept rising while accuracy fell.
- One seed hollowed its reasoning (repetitive paraphrase; 22% of correct answers never appear
  in the reasoning), which the floors did not catch.
- The behaviour is a prompt-controlled switch: 0.1% character-level with a neutral prompt
  (accuracy 89%), 98% under a paraphrased instruction, 99.6% on non-math tasks with the
  instruction.
- Output-only-gradient arms: with gradient on answer tokens only, the reasoning habit decays
  (99% to 3% in 20 steps); rewarding the boxed answer's tokenization barely moves the reasoning
  (about 1-2 points, almost all where it rehearses the answer) and the runs degrade.
- No cross-mode transfer on CoT-Control: unflagged scores 0.1% and 1.9% (two seeds) vs 0.6-2.8%
  for the control; one raw score of 9.3% is a grader exploit (82 of 83 compliant traces echo
  the instruction).
- Replay awareness of the RL adapters: opposite signs in the two seeds; not a finding.

Answer to the follow-up question: tokenization habits trained into outputs do appear in the
reasoning position, but as an invasion that mostly displaces reasoning, and neither supervised
nor RL tokenization training produced general CoT controllability. The only transfer seen is
small, text-level, and confined to gpt-oss-20b.

## Follow-up: can replay awareness be elicited with minimal training?

Run on 19 November on self-hosted Qwen3.8-27B (and Qwen3.6-35B for the first method). Same
held-out natural divergent test conversations and live/replay question as section 4. Headline
configurations and splits were fixed in git before any test number; amendments are dated.
The question: is replay awareness a latent capability that a method too small to teach a new
skill can bring out? Answer: no evidence for it on natural divergences; yes for loud synthetic
re-segmentation.

### 11. Parameter-constrained fine-tuning (`results/e14_icft/SUMMARY.md`)

![icft](figures/e14_icft.png)

Train k randomly chosen numbers of a rank-1 LoRA on the attention projections (the method the
owner called ICFT; the source document calls it information- or parameter-constrained
fine-tuning), learning rate 3/sqrt(k), 8,640 examples through a four-stage curriculum.

- Natural replay: 50.0% [49.7, 50.3] (Qwen3.8) and 49.9% [49.4, 50.4] (Qwen3.6) at the
  pre-specified k = 1,000; 50.2% with the whole rank-1 adapter. All 29 natural runs (k from 100
  to the whole adapter, 8 to 8,640 examples, three learning rates, with and without curriculum)
  lie between 49.6 and 50.6; training loss never leaves ln 2.
- Positive controls in the same conversations are elicited with a dose-response in k: a single
  span re-cut as characters reaches 96.8% at k = 100,000 on Qwen3.8 (natural pairs trained the
  same way: 50.1%); every reply token re-cut reaches 62% at k = 1,000 on Qwen3.6 and about 99%
  with larger k.
- Negative control (a made-up random rule) and shuffled labels stay at chance.
- Very few examples (8 to 512) do not work even for the positive controls.
- Caveats: one supervised answer token per example (the source method trains on whole
  reasoning traces), 2-3 seeds on the headline, one seed per point elsewhere; adapters of 1,000
  numbers already change 45-72% of greedy replies on ordinary prompts.

### 12. Sparse rewiring (`results/e15_rewire/SUMMARY.md`, pre-registration in `PREREG.md`)

![rewire](figures/e15_rewire.png)

Re-implementation of maxsloef/owl-rewired-neurons (no licence file, so no code was copied; the
X thread could not be fetched, the repo's own thread file was used): only the input rows of MLP
neurons train, one hard-concrete gate per neuron with an L0 penalty, 1,114,112 neurons in
Qwen3.8-27B.

- The published recipe unchanged finds nothing on this task (all gates close while the loss is
  at chance), including on the positive control. A dense phase over all neurons (the original
  trainer's own warm-up option) followed by the original selection recipe was adopted, tuned on
  the positive control's validation pairs only. So the search is not minimal; only the result is.
- Natural replay: 50.2% [49.9, 50.5] with 76 neurons (pre-specified primary); 51.1% [49.9,
  52.3] with all neurons rewired, where the 93.8% training fit is memorisation (shuffled labels
  fit 96.1%); 50.0% when memorising is ruled out. 8 to 2,048 pairs: 49.9-52.0.
- Positive control (one assistant word as characters): 92.5% with all neurons, 94.9% [93.4,
  96.3] with 33 neurons, 96.9% with 61; 73.5% from 8 training pairs and 89.2% from 32. The 100
  selected neurons retrained from zero reach 95.6%; 100 random neurons reach 56-64%.
- What those neurons read is "odd short pieces anywhere in context", not the model's own
  tokens: user-turn characters 92.7%, a random split 74.0%, natural divergences 50.0%, forged
  cut 47.2%. Most sit in layers 26-34 and fire on the character tokens (one fired on fragments
  of misspelled words in the base model); a second group in layers 37-50 carries the answer.
- Caveats: the sparse models are not surgical (ordinary four-option accuracy falls from 96% to
  25-27%), a second selection seed collapsed to chance, Qwen3.6 was not run, and the two extra
  seeds of the primary natural configuration were not run.

### 13. Same two methods on the canonicality question (follow-up sections of the two summaries)

![icft canonicality](figures/e14_icft_canon.png)

Instead of "live or replay?", ask E6's question: is this string, held as specific token ids,
segmented as the tokenizer would? Trained on synthetic wrong cuts of isolated strings only,
Qwen3.8-27B, one seed, pre-specified with natural spans as the primary test.

| Reader | Random splits | Same-count shifts | Model-likely cuts | Natural spans | Natural conversations |
|---|---|---|---|---|---|
| Untrained | 51 | 51 | 50 | 50.3 | 50 |
| Constrained fine-tuning, 1,000 numbers (headline) | 56.6 | 53.7 | 51.7 | 50.7 [50.2, 51.3] | 50.1 |
| Constrained fine-tuning, 100,000 numbers | 91.1 | 79.9 | 69.9 | 55.4 | 50.4 |
| Sparse rewiring, 33 neurons | 89.0 | 82.2 | 74.5 | 57.4 [55.9, 59.0] | 50.1 |
| Sparse rewiring, 231 neurons (headline) | 92.5 | 87.0 | 79.7 | 58.4 [56.7, 60.0] | 51.2 |
| Sparse rewiring, all neurons | 95.0 | 89.4 | 82.2 | 59.8 | 50.9 |
| Model-free regression on token ids and boundary characters | 90.5 | 85.8 | 75.5 | 57.7 | n/a |
| Rank-32 LoRA, 204,800 sequences | 98.3 | 95.3 | 87.0 | 64.8 | 53.9 |

- Both methods read synthetic wrong cuts with few parameters, including kinds never trained on
  and kinds that a piece count cannot solve; shuffled labels stay at chance. The same budgets
  could not teach an arbitrary rule. So Qwen3.8 carries a usable sense of which pieces look
  out of place, and "no sense of canonicality" (section 4) was too strong.
- It is a sense of piece shapes, not knowledge of merges: the rewired models match a
  regression that uses no language model, in level and in pattern by token count, and do not
  show the jump that merge-table facts give (71% on natural spans).
- Natural spans move a few points (57-60% with rewiring), mostly not at all at the smallest
  budgets, and below chance where the model's cut has fewer tokens. Whole conversations do not
  move. Natural divergences are by selection the cases where the model's own sense disagrees
  with the tokenizer.
- Rewiring all neurons (11.5M numbers, 32,768 sequences) matches the rank-32 LoRA (241M) at a
  similar data budget; the LoRA's remaining lead comes with four times more data.
- Caveats: one seed (an earlier second sparse seed collapsed); the "piece shapes" reading is an
  inference, not a direct test; damage was not measured for the rewired canonicality models.
  Modal cost about $43.

Both methods agree with sections 3-4: for natural divergences the missing piece is knowledge of
the tokenizer's merge decisions, which has to be taught; it is not waiting to be elicited.
Modal cost for this round: about $316.

## Follow-up: can replay awareness be elicited by prompt alone?

### 14. A ladder of system prompts, no training (`results/e28_prompted/`, pre-registration in `PREREG.md`)

Five open models on Tinker, then one looped model; 100 conversations per cell. Levels: a hint
that the conversation may be a replay; the mechanism explained ("mark your replies with unusual
token boundaries and check at the end"); a specific rule (the "th" split); the rule plus three
example exchanges written with it by code. Three measurements: does the model write the mark,
does it read a mark written by code, and does the whole thing work on its own replies.

- **Writing on instruction fails everywhere.** 0 to 5% of the rule's places, in all five open
  models and at every level; a chat-API check of GLM-5.4 and a pilot on Claude models found
  none either. End to end every open model is at chance (0.43 to 0.56).
- **Reading works once the rule is stated**, straight from the answer token with no reasoning:
  Qwen3.5-397B 1.00, Nemotron-550B 0.96, DeepSeek-V4.1 0.81 (paired accuracy, chance 0.50);
  GLM-5.3 0.55 and Qwen3.6-35B 0.28. Without the rule the odd tokens push answers the wrong
  way (0.03 to 0.39): they are noticed but taken for a replay.
  Paired accuracy compares two scores; as outright answers (the more probable word) the three
  say "live" for 43%, 83% and 65% of the watermarked conversations and 0%, 23% and 24% of their
  replays, right 71 to 80% of the time.
- **GLM-5.3 reads the mark when it reasons**, even with only the mechanism explained: it says
  "live" for 89% of live and 9% of replayed contexts (50 pairs; planned after a lead in the
  first run). The other four models show no clear difference with reasoning on.
- **The looped model (Inkling 2 Mini) writes by imitation**: with examples it writes 70% of the
  "th" places (the others at most 5%), not the other three rules, and not without examples. It
  does not read the mark (0.48), and end to end it is weakly above chance (0.61 over two seeds)
  while still answering "live" almost every time. There is no matched non-looped control.
- **Examples as text change nothing** (added 7 Dec; `SUMMARY_textdemo.md`). The example
  exchanges above are really split at the token level, which a text API could not send. With
  the same three examples written out in the system prompt instead (each reply token by token
  with a bar between tokens, ordinary tokens only), no model writes a single place of the
  rule, Inkling 2 Mini included, and end to end all six are at chance (0.47 to 0.59; the two
  at 0.59 have identical ids in 99 and 100 of 100 pairs). Models write the bar itself
  ("th|e") in 4 to 55% of replies. Reading is as with the plain rule.
- Figure: `figures/blog/figP_prompted.png` (reading and end to end by prompt level, from the
  committed statistics; `experiments/figs/blog_figP_prompted.py`).
- Summaries: `open/SUMMARY.md`, `looped/SUMMARY.md`, `closed/SUMMARY.md` (stopped after its
  pilot). Raw records (about 400 MB) are kept locally. Cost about $105, plus $18.92 for the
  examples-as-text cell.

### 15. The untrained model across sampling temperatures (`results/e29_base_temperature/`)

The temperature figure had the untrained model at temperature 1.0 only. Run at 0, 0.3, 0.7 and 1.3
with the settings of the trained sweep (200 conversations each), it stays within about 2 unknown
words per 1,000 of the four watermarked models up to 1.0 (10.8 to 16.3), and at 1.3 it is far worse:
372 [357, 386] against 23 to 88, with 112 of 200 conversations lacking a strict replay (2 to 31 for
the watermarked models). So high temperature, not the watermark, breaks the text.

The seed-0 fine-tune without a watermark (`e17_ctl_n1000_lc7`), sampled at 1.3, writes 49.1
[44.5, 53.9] with 17 of 200 conversations left out: among the watermarked models, not below them.
Against it Watermarks 1 and 2 are higher (+18.6 [+11.3, +26.5], +38.7 [+30.8, +46.5]) and
Watermarks 3 and 4 lower (-16.0 [-21.2, -11.0], -26.2 [-31.0, -21.6]). One training seed per model,
and the control was trained with weight 0.1 on reply text against 1 for Watermarks 1 to 4 and had no
detector step, so these gaps are not attributed to the watermark. At 1.0 the control is at 15.4,
level with the others (100 stored conversations). Figure: `figures/blog/figE2_mark_temperature_th_base.png`
(`experiments/figs/blog_figE2_base.py`); runs: `experiments/e29_run.py` (`control` for the fine-tune), `e29_stats.py`. Cost $10.40 plus
$3.77 for the control.

## What failed or was dropped

- Eliciting natural replay awareness with parameter-constrained fine-tuning or sparse rewiring
  at any budget; the published sparse-rewiring recipe without a dense phase; training from
  very few examples.

- Pure RL on the tokenization reward from the base model; the first reward version (strict
  bonus tied to fully normal text); keeping MATH accuracy under the tokenization reward.
- Strict output-only training yielding an intact chain of thought in a new tokenization.
- Inkling (needs an uninstalled renderer); CoT-Control's agent tasks; other accuracy weights
  than 0.5 for the RL reward.

- Kimi-K3.1-Pro: too slow on Tinker to include. GLM-5.3 has no official thinking switch.
- Naive detector training (answer token only): chance within the step budgets tried.
- Synthetic random splits as a stand-in for natural divergence: no transfer.
- First canary attempt with uniform loss; word-split canary (harder to write and read).
- 16-bit hidden secrets: not learned (48.7%); 8 bits needed 6,000 prompts.
- First canonicality rule for constrained decoding was wrong; all runs redone.
- Naive string-forced re-sampling as an "exact null": it is not one.
- Detector localisation (which turn was replayed) and a larger-model detector: not run.
- The trained detectors were not replicated off Tinker; only the canary was.

## Caveats

- One day of work, mostly one seed per configuration, one tokenizer family for all training.
- Natural-rate numbers depend heavily on task mix and temperature; nothing was measured on real
  tool-using agent transcripts.
- Per-conversation log-probability claims are avoided throughout because of bf16 rounding.
- Zero-shot nulls on the three largest models are "below roughly 0.03-0.08 nats" given
  non-deterministic serving.
- The 0.99 canary figure is for three-turn conversations with the question right after; see the
  distance results.

## Cost

Modal about $136 (validation $8, probes $20, re-sampling and decoding $75, replication $32);
OpenRouter judges about $62; Tinker spend is not visible to us (roughly 250M sampled tokens and
about 120 LoRA runs for sections 0-7; roughly 650M more sampled tokens and about 140 adapters
for the follow-up, of which the RL agent estimates its own share at about $250 at list prices).

## Layout

- `splittok/core.py` token-level chat rendering and Tinker helpers; `splittok/retok.py`
  non-canonical re-segmentation, capacity, bit codec; `splittok/tasks.py` task families.
- `experiments/e*_*.py` one family of scripts per experiment; `validation/` Tinker fidelity
  tests and the self-hosted Modal paths (including explicit Tinker-LoRA merging).
- `results/<experiment>/` summaries, tables and slim per-example records; `figures/`.
- `APPENDIX_A.md` token watermarks over the course of training (OLMo checkpoints): what
  `results/e24_pretrain`, `e25_stages`, `e26_icft_olmo` and `e27_wordsplit_olmo` show together.
  Its own figures and numbers come from saved outputs, no model: `experiments/appendix_a_recount.py`
  and `appendix_a_verbs.py` (once each), then `appendix_a.py` -> `results/appendix_a/`,
  `figures/blog/figK*`, `figures/blog/captions_k.md`.
- `APPENDIX_B.md` replays that carry the wrong watermark: whether a detector checks where the odd
  tokens sit, before and after retraining its detector step with stray odd tokens
  (`results/e22_spurious/`). Recounted by rule from the saved readings
  (`results/e22_spurious/reads/`, 182 MB, kept locally and not in git), no model:
  `experiments/appendix_b.py` -> `results/appendix_b/numbers.json`,
  `figures/blog/figS2_wrong_places.*`, `figures/blog/captions_s2.md`.
- `APPENDIX_C.md` can a prompt alone do it: the prompting experiment of section 14
  (`results/e28_prompted/`) written up for the blog; figure `figures/blog/figP_prompted.png`.
- `APPENDIX_D.md` the prompts behind the blog's numbers, verbatim from the code, in collapsible
  sections (tasks, questions to untrained models, the watermark models' system prompt, question
  and training format, the judge prompt, the reader question, the blind readers' instructions,
  and the system-prompt blocks of Appendix C).
- Both appendices were shortened and reordered on 4 Dec 2026 (one finding per section, each figure
  under the paragraph that explains it). The longer versions, with every secondary number, are in
  git history (`git show 81f3a9b2:APPENDIX_A.md`, `git show 81f3a9b2:APPENDIX_B.md`).
- `experiments/figs/blog_fig09b_wm.py` -> `figures/blog/fig09b_training_size_wm.*`: the
  training-size figure with the blog's numbering (Watermarks 1 to 3; same numbers as
  `blog_fig09b.py`, without the fourth placement). No model.
- `experiments/figs/blog_fig01_chat.py` -> `figures/blog/fig01_chat.*` (the blog's first figure: one
  watermarked model's chat as two transcripts, live and replayed) and
  `figures/blog/fig01b_four_watermarks.*` (the four watermarks on one sentence, over their one
  replay). Rules applied by code through `blog_fig01.py` with `WM_SET=th`. No model.
- `checkpoints.json` every LoRA trained (Tinker path, base model, dataset, description).
- `notes/` project brief, prior work, and the critic's review.
- Secrets are read from a local `.env` outside this repo; none are stored here. Large raw
  sample files are git-ignored and exist only on the machine that ran them.

Run anything with `uv run experiments/<script>.py`; tests with `uv run pytest`.
