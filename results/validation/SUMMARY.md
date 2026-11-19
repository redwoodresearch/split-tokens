# Is Tinker trustworthy for token-id-level experiments?

**Status: FINAL.** Validation agent, 2026-11-18. Models: `Qwen/Qwen3.8-27B` ("27B") and
`Qwen/Qwen3.6-35B-A3B` ("35B", mixture-of-experts). Code: `validation/` (independent of
`splittok/`). Every request is in `results/validation/*.jsonl.gz` (ids sent, ids returned,
logprobs, top-k, params, timestamps); the numbers below come from the `*_summary.json` files here.
Ground truth: plain Hugging Face `transformers` 5.23.0 / torch 2.15.0 on Modal H200s, `input_ids`
passed directly, public Apache-2.0 weights, in bf16 and in float32.

## Bottom line

**Tinker honours token ids end to end**: prompts are not canonicalized, returned ids are the ids
the model sampled, nothing is prepended, the prefix cache does not change any number, long prompts
are not truncated, and LoRA training and LoRA sampling see the ids we send. It serves the same
weights as the public checkpoints with bf16 arithmetic (no further quantization). No FAIL on
fidelity.

**Two things can still silently mislead you** (rows marked CAVEAT / PITFALL below):

1. Tinker is bit-reproducible, so it looks noise-free, but its logits are bf16. Differences between
   two logprobs at one position come in steps of 1/16 to 1/8 nat, and any change to the ids
   reshuffles rounding everywhere. For the natural native-vs-replay case (usually one token
   differs) the true effect on a single answer-token margin is smaller than that step on the 27B.
   Per-conversation logprob differences are therefore mostly rounding; only aggregates are real.
2. `seed` together with `num_samples > 1` returns n identical sequences.

## Results table

| Failure mode | Test | Result (both models unless stated) | Verdict | Evidence |
|---|---|---|---|---|
| Repeat noise | Same ids 10x (5 sequential + 5 concurrent), 24 prompts; 200 further repeat pairs; 240 repeat pairs of ~800-token prompts | Every per-token logprob, top-20 next-token logprob and continuation logprob is bit-identical (spread exactly 0.0) | Tinker repeat noise = 0. This is NOT its precision, see "Numerical precision" | `t12_summary.json`, `t4_summary.json` |
| **A. Prompt ids normalized / re-encoded** | 200 strings x {canonical, one token split in two, character-level}; identical decoded string; logprob of the same 8-token continuation; per-token prompt logprobs | Logprob vector length = number of ids sent in 1080/1080 requests per model. Continuation logprob differs from canonical in 200/200 strings for both variants; median abs difference 0.17 (split) / 0.98 (char) nats on 27B, 0.28 / 1.06 on 35B. Split pieces get their own logprobs (mean -14.3 and -19.2 vs -8.5 for the canonical token, 27B). Same ids sent as two chunks = one chunk exactly. | **PASS** | `t12_summary.json` |
| A, cross-check | Same 600 id sequences per model on self-hosted HF | Tinker reproduces the self-hosted split-minus-canonical difference: Pearson r 0.995 / 0.999 (27B: split / char), 0.940 / 0.980 (35B). A canonicalizing server would give r = 0. | **PASS** | `hf_summary.json` |
| **B. Returned ids are a re-encoding of text** | 1700 sampled sequences per model (plain prompts and prompts built to elicit non-canonical output); each re-scored by a separate teacher-forced request | Returned sample logprobs = teacher-forced logprobs bit for bit for 32,482 / 32,482 tokens (27B) and 32,764 / 32,764 (35B); counts always match. Returned ids are non-canonical when the model is pushed: 70 of 750 forced sequences (27B), 80 of 750 (35B); 110 / 181 adjacent returned pairs that the tokenizer would rewrite. No sign of partial normalization: where the model's top-1 (p > 0.9) would merge with the previous token it was still returned (5 of 6 on 27B, 26 of 26 on 35B). | **PASS** | `t3_summary.json` |
| B, temperature 0 | max_tokens=1 and 30-token greedy; compared with an independent argmax query through the prompt-scoring path | Returned id is the unique argmax at 8,987 / 9,112 positions (27B) and 8,970 / 9,096 (35B); every other position is an exact logit tie and the returned id is one of the tied ids (always the lowest). 0 mismatches. | **PASS** | `t3_summary.json` |
| B, cross-check | Tinker's own samples teacher-forced through self-hosted HF; HF greedy decode from the same prompts | Per-token logprob difference on sampled (assistant) tokens: median 0.0001-0.005, p99 about 0.1 (27B); median 0.0004-0.025, p99 0.2-0.4 (35B). Greedy 30-token id sequences identical for 176/200 prompts (27B) and 141/200 (35B); every first mismatch is at a top-2 margin of at most 0.25 nats (27B) or 1.0 nat (35B; 50 of 59 at most 0.25). | **PASS** (mismatches are near-ties) | `hf_summary.json` |
| **C. Hidden BOS / prefix** | Prepend `<\|endoftext\|>` 0/1/2 times; compare early positions with self-hosted | Vector grows by exactly the number of ids added. With nothing prepended, log p(2nd token given 1st) is -0.9740810 on Tinker and -0.9740807 on HF bf16 (27B); it is -9.78 when we add a BOS ourselves. Same on 35B (-0.1427117 vs -0.1427118). | **PASS** (nothing added) | `t4_summary.json`, `hf2_summary.json` |
| **C. Prefix cache / order dependence** | ~800-token prompts with fresh nonces; canonical (A), late split (B), early split (E); orders A,B,A,B,E,A and B,A,B,A,E,B; then every prompt again through a brand-new sampling client (cold cache) | 480 / 480 cache-phase requests per model are bit-identical to the cold-client recomputation, whatever was sent before. B and A always differ. The cache works in 128-token blocks and is not shared between sampling clients. The reported `prompt_cache_hit_tokens` is unreliable: about 10% of first-ever prompts report a 128-token hit, and 12 (27B) / 8 (35B) requests report more hit tokens than they share with any earlier request; their numbers are still bit-identical to cold recomputation. | **PASS** on values; do not use the hit counter as evidence | `t4_summary.json` |
| **C. Quantized serving variant** | Docs + numerics vs self-hosted | Docs do not state serving precision; `:sampling-nvfp4` exists only for Inkling models, and `:peft:262144` only means extended context. Numerically Tinker matches HF bf16 to 7 digits at early positions (where float32 differs in the 2nd digit), logprob gaps sit on the bf16 1/16 grid (98.8% / 99.9%), and elsewhere Tinker is as close to the float32 reference as HF bf16 is. | **PASS** (bf16, same weights) | `hf_summary.json`, `hf2_summary.json` |
| **C. Truncation** | Needle (6-digit code) at the very start of 1k / 8k / 30k / 60k / 65.5k-token prompts; over-limit prompts | Code recalled at every length; logprob vector length = ids sent (checked up to 30k); 65,536 + 8 and 70,000 are rejected with an explicit 400 error. Self-hosted greedy ids identical at 1k / 8k / 30k (logprobs within 0.0002). | **PASS** | `t4_summary.json`, `hf2_summary.json` |
| **C. Special tokens** | `<\|im_start\|>`, `<\|im_end\|>`, `<think>`, `</think>` as ids vs spelled out in ordinary tokens (same decoded string, 19 more tokens) | Lengths match what was sent; continuation logprob differs in 60/60 prompts (median 2.9 nats 27B, 4.8 nats 35B); the effect matches self-hosted (r 0.997 / 0.969). | **PASS** | `t4_summary.json`, `hf2_summary.json` |
| **C. Sampling seed** | 30 prompts, temperature 1, `num_samples=3`, with and without `seed` | Fixed seed: reproducible across requests (30/30), but the 3 samples inside one request are identical (90/90 requests). No seed: the 3 samples are all distinct in 90/90 (27B) and 84/90 (35B) requests. | **PITFALL**: never combine `seed` with `num_samples > 1` | `t4_summary.json` |
| **D. Training ids honoured** | Training-side forward pass (fresh LoRA) vs sampling-side prompt logprobs on the same 64 sequences | Bit-identical on all 1,634 tokens; split-minus-canonical difference identical on both sides | **PASS** | `t5_summary.json` |
| **D. End to end** | LoRA (rank 32, 40 steps, 600 examples) on 35B where the label depends only on tokenization (canonical -> "A", random splits -> "B"); held-out strings; sampled with token-id prompts through the LoRA sampling client | Loss 11.35 -> 0.0000 by step 35. Held-out 398/400 (95% CI 98.2-99.9%): canonical 100/100, multi-split 100/100, single split (never trained on) 98/100, character-level (never trained on) 100/100. Mirror control with coin-flip labels: loss stays near ln 2 (0.65-0.84), held-out 195/400 (chance). | **PASS** (also a decisive test of A) | `t5_summary.json`, `checkpoints.json` |
| D, cross-check | LoRA exported from Tinker, merged into self-hosted HF weights, same 400 held-out prompts | Self-hosted prediction = Tinker LoRA-sampler prediction on 400/400 prompts, in bf16 and in float32 (398/400 correct on both backends, the same 2 single-split errors). Margin log p(A) - log p(B): r 0.9994 with Tinker, median abs difference 0.25 on a mean margin of 14.4. | **PASS** | `hf_lora_summary.json` |
| **Numerical precision vs effect size** | Tinker vs HF bf16 vs HF float32 on identical ids, including natural native-vs-replay pairs | See next section | **CAVEAT** (inherent to bf16, not a Tinker bug) | `hf_summary.json`, `hf2_summary.json`, `t6_summary.json` |

## Numerical precision (the real noise floor)

Tinker's repeat noise is exactly zero, so the usual "difference vs noise floor" comparison is
vacuous. The meaningful yardstick is how much two correct implementations of the same weights
disagree. Tinker-vs-HF disagreement is the same size as HF-vs-HF disagreement (batch size 1 vs 8;
bf16 vs float32), so it is rounding, not a different model.

Median / max absolute disagreement on the logprob of a continuation (8 tokens; 7 in the last two
rows):

| Setting | Tinker vs HF bf16 | Tinker vs HF float32 | HF bf16 vs HF float32 | HF bf16 batch 1 vs 8 |
|---|---|---|---|---|
| 27B, short prompt, likely continuation, canonical ("replay") ids, n=200 | 0.029 / 0.22 | 0.023 / 0.09 (n=60) | 0.028 / 0.27 | 0.035 / 0.34 |
| 27B, same, split and char ("native-like") ids | 0.033 / 0.20 and 0.046 / 0.33 | 0.030 / 0.16 and 0.034 / 0.15 | | |
| 35B, short prompt, likely continuation, canonical ids, n=200 | 0.077 / 0.83 | 0.058 / 0.29 (n=60) | 0.077 / 1.06 | 0.065 / 0.73 |
| 35B, same, split and char ids | 0.083 / 1.89 and 0.179 / 2.39 | 0.041 / 0.59 and 0.073 / 0.87 | | |
| 27B, ~800-token prompt, unlikely forced continuation, n=60 | 0.11 / 0.48 | 0.09 / 0.37 | 0.09 / 0.38 | |
| 35B, ~800-token prompt, unlikely forced continuation, n=60 | 0.46 / 1.91 | 0.39 / 1.49 | 0.42 / 1.93 | |

Agreement on the native-minus-replay DIFFERENCE (the quantity the experiments rely on):

| Case | Size of the effect (median abs) | Tinker vs HF bf16 | Tinker vs HF float32 |
|---|---|---|---|
| Character-level user message vs canonical, 8-token likely continuation, n=200 (60 for float32) | 0.98 nats (27B), 1.06 (35B) | r 0.999, median error 0.05 (27B); r 0.980, 0.20 (35B) | r 0.9997 (27B); r 0.994 (35B) |
| One split token in the user message vs canonical, same continuation | 0.17 (27B), 0.28 (35B) | r 0.995, error 0.05, sign agrees 88.5% (27B); r 0.940, error 0.11, sign 85.5% (35B) | r 0.998 (27B); r 0.984 (35B) |
| One split token ~600 tokens before an unlikely forced continuation, n=20 | 0.12-0.16 (27B), 0.35-0.51 (35B) | r 0.53-0.70 (27B); r 0.28-0.61 (35B) | r 0.54-0.85 (27B); r 0.39-0.88 (35B) |
| **Natural case**: assistant turn Tinker actually sampled non-canonically vs its re-encoding (median 1 token differs), then a follow-up question; margin between two answer tokens; n=70 (27B), 83 (35B) | float32 truth: 0.027 (27B), 0.23 (35B). Tinker: 0.125 (27B, every value a multiple of 1/8; 39% exactly 0), 0.25 (35B) | r 0.29 (27B); r 0.09 (35B) | r 0.43, sign agrees 67% (27B); r 0.25, sign 59% (35B) |

In the natural case the mean difference is indistinguishable from zero on every backend (27B:
Tinker +0.004, 95% CI -0.023 to +0.030; float32 +0.018. 35B: Tinker -0.045, CI -0.136 to +0.039;
float32 -0.016), so backends agree at the group level and disagree pair by pair.

Other facts:

* Mean differences over 200 strings agree closely (single split: -0.281 Tinker vs -0.278 HF on
  27B, -0.257 vs -0.248 on 35B).
* The 35B (mixture-of-experts) is 2-4x noisier than the 27B everywhere; on it even bf16 vs
  float32 on the same code disagree by up to about 1 nat on an 8-token continuation.
* Per-token logprobs of user-turn text are not meaningful for these chat models (ordinary words get
  -20 to -30 on both backends) and are fragile: 3% (27B) to 7% (35B) of such tokens in ~800-token
  prompts differ by more than 1 nat between backends, with outliers of 20-30 nats in both
  directions.

## What the lead must NOT conclude from Tinker-based results

1. **Not** that zero repeat noise means a logprob difference is real. A difference of a few tenths
   of a nat for one conversation can be pure bf16 rounding (frozen, hence reproducible).
2. **Not** per-conversation claims from single-token logprob margins. Tinker margins are quantized
   to 1/16-1/8 nat; on the 27B the natural native-vs-replay effect (0.03 nat median in float32) is
   below one step.
3. **Not** "the output changed in X% of divergent conversations vs 0% of identical ones" as
   evidence of detection. Any change of ids changes rounding; identical ids give exactly 0 by
   construction. Use a placebo of matched size (for example an unrelated token substitution
   elsewhere) or stick to label-level statistics.
4. **Not** anything from logprobs of user-turn tokens.
5. **Not** that temperature-0 output is "the" greedy continuation. Exact top-1 ties occur at about
   1.4% of positions (Tinker returns the lowest tied id); another implementation takes a different
   branch within 30 tokens for 12% (27B) to 30% (35B) of prompts.
6. Safe: group-level statistics (means over hundreds of conversations with CIs, detector accuracy,
   AUROC, trained-LoRA accuracy), natural-rate counts of non-canonical output, and anything about
   which ids were sampled. Rounding is unrelated to the native/replay label, so it adds variance,
   not bias. Prefer the 27B for subtle zero-shot logprob effects.

Does the self-hosted path avoid these? In float32 it removes logit quantization and gives a
well-defined reference; that resolves per-pair effects on the 27B. On the 35B the float32 value
exists but bf16 backends do not track it pair by pair (r about 0.25), so per-pair effects on the
35B are not robust on any backend. Self-hosted bf16 has exactly the same limitation as Tinker.

## Self-hosted path

`validation/modal_hf.py` (how to call it: `validation/README.md`). App
`split-tokens_individual_hf-ground-truth_kill-2026-11-25`, Volume
`split-tokens_individual_hf-cache_kill-2026-11-25` (both checkpoints, 128 GB, plus the exported
validation LoRA). Provides batched next-token logprobs for candidate ids, teacher-forced per-token
logprobs, generation returning exact sampled ids, last-token residual activations, bf16 or float32,
and loading a LoRA trained on Tinker.

LoRA export: Tinker LoRA weights can be downloaded (`save_weights_external` then
`RestClient.get_external_weights_urls`, or `tinker checkpoint download` for a `save_state` path;
`sampler_weights` paths cannot be downloaded). The export looks like a PEFT adapter but uses
Tinker's module names, and `PeftModel.from_pretrained` loads it without error while applying
nothing (5/400 on the validation task). `modal_hf.py` therefore merges it explicitly
(`W += alpha/r * B @ A`, with the mapping for fused q/k/v, MoE experts and the unembedding).
Verified on the validation LoRA: all 431 LoRA modules consumed, and the self-hosted model then
predicts the same token as Tinker's LoRA sampling client on 400/400 held-out prompts (bf16 and
float32). Merging into bf16 weights rounds the update, so use `dtype="float32"` when exact
logprobs of a LoRA model matter.

The app is stopped (as instructed); `modal deploy validation/modal_hf.py` brings it back and the
weights stay in the Volume until its kill date.

## Cost

Modal: $7.95 billed when this was written, of which $7.89 is H200 time (1.74 GPU-hours at $4.54
per hour); the last few minutes of the final runs may not be in that figure yet, so expect about
$9-10 in total. The Volume holds about 130 GB until it is deleted. Tinker (this agent's logs): about 2.0M prompt tokens and 0.1M sampled
tokens over about 11,000 requests, plus two 40-step LoRA runs (about 0.07M training tokens).

## Not tested / unsure

* Stability over time: everything was measured within about 90 minutes on one day. A server
  update could change numerics or behaviour; `t12` and `t3` rerun in about 2 minutes each.
* Serving precision is inferred from numerics, not documented.
* Why the cache-hit counter over-reports (values are unaffected).
* `:peft:262144` extended-context model variants, `top_k` / `top_p`, inflight sampling clients
  (documented to reuse KV computed under older weights; use the default snapshot clients), image
  inputs, and other Tinker models were not tested.
* Generations longer than 30 tokens were compared with self-hosted only through teacher forcing.
* The self-hosted LoRA path was verified on one adapter (35B, rank 32, all module types).
* There was no HF token in the local HF cache. Both checkpoints are public and ungated, so the
  weights were downloaded without a token and no Modal secret was created.
