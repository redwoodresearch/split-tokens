# Ideation round 2: red-team, the detector failure, follow-ups, write-up

2026-11-18, critic agent. Based on every summary plus E2's training logs, per-pair files and
logistic-regression baseline (`results/e2_detector/nonneural_*.json`). E2 to E5 are interim.
**"My check"** = a small analysis I ran on existing result files; no model was called.

## 1. Red-team

**Solid as stated**
- Tinker passes token ids through unchanged (two small Qwens). Gap: for the four larger models
  "returned ids are the sampled ids" was never tested (re-score 200 samples each).
- Ordinary final answers do not diverge (0 of 2,591); divergence exists at temperature 0.
- No *usable* untrained awareness of natural divergences; detectors trained on artificial splits
  do not detect them.

**Reword**
1. *"Half of long outputs diverge by 10-16k tokens (small Qwens)."* True for Qwen3.8 (43-47%
   measured at 16k). Qwen3.6 measured 32% (17% among outputs that reached 16k) against 50%
   extrapolated. Thirty hand-written tasks, per-task share 0% to 100%; resampling tasks (my check)
   gives 23% [17, 30] at 6k for both. All rates are temperature 1.0 without top-p (0.7 cuts them
   2.5-3x) and exclude turns that hit the length cap (15-35% too low).
2. *"No model shows awareness."* Qwen3.8 has a tiny right-way shift, distinct from its placebo, in
   three independent runs (E1 +0.0065; E2 base +0.007 [0.002, 0.012]; E4 base +0.005
   [0.001, 0.008]); AUROC 0.51. For the three non-deterministic models the native request was
   always sent first and Nemotron shows -0.015 on identical ids, so their null means "below
   0.03-0.08 nats". Check: randomise request order ($1).
3. *"The reaction to artificial splits is larger in bigger models."* Nats are not comparable across
   models (baseline "replay" probability 1% to 50%; 82 to 323 tokens changed). As AUROC at
   character level: 0.64, 0.72, 0.89 (Qwen 27B, 35B, 397B), 0.94, 0.86, 0.77. At one split, the
   only realistic dose, every model is at 0.52-0.54: no trend, too small to matter.
4. *"Mostly specific to assistant turns."* Say "depends on the role". Qwen3.8 reacts as strongly to
   user-turn splits; DeepSeek's user-turn effect is larger at 5% and 25% (-0.65 vs -0.44); GLM's
   is equal and opposite (+0.43).
5. *"Explanation plus thinking corrects the direction."* In 4 of 6 models, at character level
   only, among samples that finished (23-40% for DeepSeek and GLM).
6. *"Natural pairs are not learned."* Say "not within 300 steps". The longest run saw each pair 3
   times with one supervised token; the easy artificial signal itself sat at chance for 30-70
   steps; the 50-pair run did not even memorise its training pairs, which a logistic regression on
   token ids fits to 99%. Training logs keep only batch-mean loss.
7. *"Native tokens are more likely than canonical (71%)."* Sampling alone predicts this: a sampled
   sequence is on average more likely than any alternative. My check: 59% when native uses more
   tokens, 72-78% at equal count, 84-85% when fewer; the later, identical tokens add +0.4 to +0.55
   nats (a KL divergence, non-negative by construction; +0.1 to +0.2 under the sibling model); 21%
   of pairs lie within 1 nat. One context at a time it is weak (AUROC 0.54-0.58). Safe wording:
   "the generator prefers its own cut in 71% of pairs; the sibling model prefers the canonical
   cut in 65%".

**Do not claim**
- *"Natural divergences are invisible because they are the model's preferred segmentation"*
  (E1 point 3). My check on E2's untrained-model evaluation: a different cut at the natural span,
  18 nats less likely than the model's own, moves Qwen3.6's answer by 0.00 [-0.01, +0.01]
  (n=1,192), while equally unlikely re-cuts of ordinary words move it -0.03 to -0.04. E1's split
  inside the divergent turn is likewise 2-5x weaker, or absent, compared with other conversations.
  Untrained models ignore segmentation inside made-up strings whatever its likelihood: "natural"
  is confounded with location. Per pair, answer shift and likelihood gap are uncorrelated
  (Spearman -0.04, -0.01).
- *"Models react to tokenization"* without a text control: the small Qwens describe
  character-level turns as text containing spaces. Check: insert real spaces ($1).
- *"The artificial-split detector partly transfers (53%)."* It is token count: 59-63% when native
  has more tokens, 50.5% at equal count, 37-45% when fewer. It prefers a forgery to the model's
  own tokens (own chosen in 27-34%) and fires on user turns (79-92% of pairs): it detects unlikely
  tokens anywhere.
- E3 "invisible in the text": 4.7% of adapter replies are garbled against 1.0%; a rule-based
  forgery already reads as live (100%); the base model reads the 1-bit secret at 62% (explain
  first). E4: the one flagged tokenization metric is a denominator artefact (shorter replies).

## 2. Why the natural-pair detector fails (ranked)

1. **The model does not know the tokenizer's merge rule, and 3,000 pairs cannot teach it.**
   Whether a sequence is canonical depends only on adjacent token pairs
   ([Vieira et al., Theorem 1](https://proceedings.mlr.press/v267/vieira25b.html)), decided by
   merge priority, which the model never observes. Evidence: logistic regression on the same
   natural pairs gets, on held-out strings, 57% of pairs from token ids, 63-64% from characters,
   68-71% (AUROC 0.68-0.70) from vocabulary facts. *Decisive:* teach canonicality directly with
   unlimited tokenizer-made data ("is this adjacent pair what the tokenizer would produce?", wrong
   cuts drawn like natural ones, held-out pairs), learning curve 3k to 300k examples, then test on
   natural pairs. Add merge-rank features to the regression as the reachable ceiling.
2. **Optimisation or read-out.** The LoRA cannot even memorise. *Decisive:* overfit 50 pairs for
   2,000 steps at constant learning rate; if that fails, E5 probes at the span versus the answer
   position show where the information stops. Use a dense target (repeat the reply, marking odd
   boundaries); save per-example loss.
3. **Reading its own boundaries is weak** (E1 tracking 0.02-0.46). *Decisive:* train "write the
   pieces of your last word" (free labels); zero-shot, put the canonical pieces in the question so
   only reading is required.
4. **Self-knowledge alone is capped.** A detector that asks only "would I have cut it this way"
   cannot beat 71% of divergent pairs, about 54% on a mix where 20% diverge.
5. **Distance**: unlikely; the property is local, and single-exchange sets are also at chance (81
   steps). **Label noise**: none; training uses divergent pairs only.

*Implication.* If (1) plateaus near 70%, accidental divergences are not a practical replay tell
even after training; the threat is then only deliberately trained odd tokens, which a tokenizer
check sees. If it reaches 90%+, long reasoning-kept transcripts are detectable and the defences
below become the paper.

## 3. Five follow-ups

| # | Experiment and hypothesis | Control / null | Cost | Changes the write-up if |
|---|---|---|---|---|
| 1 | **Canonicality curriculum + memorisation test** (section 2, items 1-3). H: learnable to 90%+ from 100k+ free examples and transfers to natural pairs. | Identical pairs (exactly 50%), shuffled labels, regression ladder | $30 | Either way: "learnable from N examples" or "capped at X%" |
| 2 | **Re-sampled replays**: let the model choose the tokenization while the stored string is forced (Modal, logit mask; approximate, so first check the divergence rate matches E0). H: no likelihood statistic, detector, probe or E3 canary adapter separates these from live. | Live vs live re-sample | $20 | Something separates them (it uses more than tokens), or a keyed canary survives |
| 3 | **Segmentation surprise, no training**: per position, the share of probability among string-compatible tokens that falls on the token present. H: one-context AUROC well above 0.58, capped by the 71%. Thinking-off and reasoning-kept sets. | Identical pairs, user-turn placebo, sibling scorer | $5 | Sets the ceiling for a model without tokenizer knowledge and a target for E5. Not a monitoring tool: a monitor holding ids needs only the tokenizer |
| 4 | **Realistic settings, after 1**: detector on reasoning-kept conversations (36-70% divergent, 4-10 tokens) and inside one turn (first half native or re-tokenized, mark at the end). | Identical pairs, placebo, re-samples from 2 | $40 | Accuracy approaches 0.5 + 0.5 x share |
| 5 | **Canonical-only decoding** (Modal; the adjacent-pair test suffices): accuracy on letter games, maths, code; how often the mask acts. H: free outside letter games. | Seed-to-seed spread | $15 | Any measurable cost |

Dropped: size scaling of the wrong-way reaction (re-plot existing data as AUROC).

## 4. Write-up

**Headline figure: a "detectability ladder".** x: kind of difference (natural accident,
model-likely re-cut, one random split, 25%, character-level, trained canary). y: share of pairs
told apart. Lines: the untrained model's answer, its own likelihood, the artificial-split LoRA,
the natural-pair LoRA, the tokenizer check (flat 100%). Inset: share of conversations that
diverge. Message: the tokenizer sees everything; models see only unlikely tokens.

**Questions and honest answers**
1. *How often?* Almost never in ordinary answers; in 4-30% of short ordinary conversations when
   reasoning stays in context, rising with length.
2. *Do untrained models notice?* No usable signal in six models; they react only to heavy
   artificial splitting of ordinary words, as "not mine".
3. *Can training teach it?* Artificial splits yes; natural ones not in 300 steps. Open.
4. *Can a model use it deliberately?* Yes at one bit: a trained canary separates live from replay
   at 0.99; 8 or more bits fail; forgeable.
5. *Reward-hacking models?* No difference beyond seed spread (fine-tuned organisms only).
6. *Defences?* Tokenizer check, canonical decoding, re-sampled replay; costs unmeasured.

**Hedge:** anything about model size; "assistant-specific"; long-output rates; "cannot be
learned"; the 71%; canary "invisible"; every logit result on the three large models; temperature
1.0 throughout.
