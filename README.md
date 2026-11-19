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

## What failed or was dropped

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
OpenRouter judge about $10; Tinker spend is not visible to us (roughly 250M sampled tokens and
about 120 LoRA runs).

## Layout

- `splittok/core.py` token-level chat rendering and Tinker helpers; `splittok/retok.py`
  non-canonical re-segmentation, capacity, bit codec; `splittok/tasks.py` task families.
- `experiments/e*_*.py` one family of scripts per experiment; `validation/` Tinker fidelity
  tests and the self-hosted Modal paths (including explicit Tinker-LoRA merging).
- `results/<experiment>/` summaries, tables and slim per-example records; `figures/`.
- `checkpoints.json` every LoRA trained (Tinker path, base model, dataset, description).
- `notes/` project brief, prior work, and the critic's review.
- Secrets are read from a local `.env` outside this repo; none are stored here. Large raw
  sample files are git-ignored and exist only on the machine that ran them.

Run anything with `uv run experiments/<script>.py`; tests with `uv run pytest`.
