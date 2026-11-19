# Is Tinker trustworthy for token-id-level experiments? (validation agent)

**Status: INTERIM (2026-11-18 16:05).** Tinker-only tests for prompt side (A) and output side (B)
are done and PASS for both models. Hidden extras (C), training (D) and the full self-hosted
comparison are still running; this file will be replaced by the final version.

Models: `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.6-35B-A3B`. All code in `validation/` (independent of
`splittok/`). Raw data: `results/validation/*.jsonl.gz` (every request: ids sent, ids returned,
logprobs, top-k, sampling params, cache-hit count, timestamps).

| Failure mode | Test | Result | Verdict | Evidence |
|---|---|---|---|---|
| Noise floor | same ids sent 10x (5 sequential, 5 concurrent), 24 prompts; plus 200 canon-vs-canon repeats | every per-token logprob, every top-20 next-token logprob and every 8-token continuation logprob is **bit-identical** across repeats (spread exactly 0.0, both models) | noise floor = 0 for short prompts | `t12_summary.json`, `t12_prompt_side_*.jsonl.gz` |
| A. prompt ids canonicalized | 200 strings x {canonical, one token split in two, character-level}, identical decoded string, same 8-token continuation scored | logprob vector length == number of ids sent in 1080/1080 requests per model. Continuation logprob differs from canonical in 200/200 (split) and 200/200 (char) strings: median abs diff 0.17 / 0.98 nats (27B), 0.28 / 1.06 nats (35B), vs repeat noise of exactly 0. Split pieces get their own low logprobs (mean -14.3 and -19.2 vs -8.5 for the canonical token, 27B). Same ids as 2 chunks == 1 chunk exactly. | **PASS** | `t12_summary.json` |
| B. returned ids are a re-encoding | 1700 sampled sequences per model (plain + prompts built to elicit non-canonical output), each re-scored by a separate teacher-forced request | returned sample logprobs == teacher-forced logprobs **bit-for-bit for 100% of ~34k tokens per model**; counts always match. Returned ids ARE non-canonical when the model is pushed: e.g. 20% (27B) / 15.5% (35B) of temperature-1 sequences after split-token history, 115 (27B) / 190 (35B) adjacent returned pairs that the tokenizer would rewrite. Temperature 0: returned id == independent argmax in 100% of 9.4k positions (exact logit ties: returned id is one of the tied ids). | **PASS** | `t3_summary.json`, `t3_output_side_*.jsonl.gz` |
| Early ground-truth spot check | one chat prompt, self-hosted HF transformers bf16 on Modal H200 vs Tinker | greedy 8 tokens identical for both models; logprob of 2nd prompt token agrees to 7 digits (-0.4740810 vs -0.4740809), so no hidden BOS/prefix; top-3 next-token logprobs agree within 0.001 (27B) | consistent | `t0_smoke.jsonl`, `hf_smoke_*.log` |
