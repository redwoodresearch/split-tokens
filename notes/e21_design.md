# E21 design: non-canonical tokenization across OLMo training stages

Question: does the rate at which a model emits non-canonical token sequences (sampled `ids` with
`encode(decode(ids)) != ids`) change over training, and does RL (RLVR, PPO/GRPO) raise it?

Why RL could matter (checked in `allenai/open-instruct`, commit `42aa63c`): the RL loss is computed
on the exact ids vLLM sampled (`response_ids = [list(out.token_ids) ...]`, `query + response`), at
temperature 1.0, top-p 1.0. Pretraining, SFT and DPO only ever show the model canonical ids. RL is
the first stage in which a non-canonical sequence can be reinforced, and nothing in the reward
(computed on decoded text) pushes back.

## Checkpoints (52; exact revisions and commits in `results/e21_olmo_stages/checkpoints.md`)

All share one BPE vocabulary (cl100k-style, 100,256 ordinary tokens, no normaliser); tokenizer
files differ between repos only in the names of unused special-token slots (checked: identical
ids on 1,052 test strings).

| line | chain | RL algorithm | RL steps public | used |
|---|---|---|---|---|
| Olmo 3 7B Think | pretrain (stage 1) -> mid-train (stage 2) -> long-context (stage 3 = base) -> SFT -> DPO -> RL | GRPO | 55 (every 25) + release | 14: 6 stage ends + 8 RL steps |
| Olmo 3 7B Instruct (sibling; SFT starts from Think-SFT) | SFT -> DPO -> RL | GRPO | 8 + release | 7 |
| Olmo 3.1 7B RL-Zero math (control: RL straight from base, plain-text prompts) | base -> RL | GRPO | 28 (release = step 2800) | 8 |
| OLMo 2 13B Instruct | pretrain -> mid-train (soup) -> SFT -> DPO -> RLVR1 -> RLVR2 -> RLVR3 | PPO | 13 per round; releases are steps 480 / 180 / 360 | 13 |
| Olmo 3 / 3.1 32B Think | base -> SFT -> DPO -> RL (3.1 = same run continued: 3.0 release = step 750, 3.1 = step 2300) | GRPO | 46 | 10 |

Tier F (stage end points, 22) gets the full protocol; tier L (inside an RL run, 30) a third of it.
Remaining public RL steps (about 110) are an optional extension at tier L if the pilot shows it
is cheap.

## Measurements

A. On-policy generation, ids in / ids out, own sampling loop on transformers (no text round trip).
   One prompt format per line (the released model's chat template rendered once, same prompt ids
   for every checkpoint of the line). Prompt sets, identical across checkpoints:
   `e0` (936 prompts of `splittok/tasks.py`), `rl` (240: GSM8K test, MATH test, HumanEval/MBPP,
   IFEval; the kind of prompt RLVR trained on, held out), `long` (60 prompts asking for 1,500+
   words, cap 2,048 tokens), `raw` (400 document prefixes, text created after the models' data
   cut-off: new Wikipedia pages in 9 languages, arXiv abstracts, code; plain continuation, the one
   footing shared by base and post-trained checkpoints). Base checkpoints also get the chat format
   (labelled non-native). Temperatures 1.0 (2 seeds), 0.7, 0. Per token we keep id, log-prob and
   entropy of the untempered distribution.
   Reported: non-canonical tokens per 1,000 generated tokens (primary), divergent spans per 1,000,
   share of responses with any, survival curve of the first one, rate after the first one,
   by family / language, reasoning vs answer for Think models; mean length and entropy beside
   every rate. Kept apart: spans touching the prompt boundary, spans at the `</think>` delimiter,
   sequences with invalid UTF-8.
B. Teacher-forced segmentation error on canonical text. DEVIATION from the brief's formula
   `e_i = sum_{t in S, t != c} p(t) / sum_{t in S} p(t)`: a token `t` that is a string prefix of
   the upcoming text mostly means *different text* (` a` before ` another` is the model about to
   write "a cat"), so that ratio still moves with content entropy. We report it (B1) but the
   headline is B2: follow each alternative first token along the text until it re-joins a
   canonical token boundary, `odds_i = sum_paths P(path) / P(canonical tokens to the same
   boundary)`, `h_i = odds_i / (1 + odds_i)` = probability that the model, about to write exactly
   this text, starts it non-canonically. Alternatives are scored in the same forward pass
   (tree attention: 4D mask + position ids), checked against plain forward passes. Split into
   shorter-than-canonical (splits) and longer (over-merges), by token type. Run on the true
   continuations of the `raw` documents (common text) and on canonicalised rollouts (own, and of
   the other stage end points of the line: the cross matrix). Calibration: on a model's own
   temperature-1 rollouts `sum h_i` over at-risk positions must equal the observed number of
   first deviations.
C. Entropy controls: greedy; B2; per-token entropy next to every rate; entropy-matched
   temperature from the stored per-token distributions if cheap.
D. Statistics: same prompts everywhere; paired bootstrap over prompts for consecutive stages;
   2 seeds; yardstick = changes at non-RL transitions (pretrain -> mid-train -> long-context,
   SFT -> DPO, seed to seed); replication across 5 chains, 3 sizes, 2 RL algorithms.

## Cost estimate (before the pilot)

7B on L40S, 13B on A100-80GB, 32B on H200; peak 8 GPUs. About 20 GPU-hours for the 52
checkpoints plus 3 for pilot and cross matrix, roughly 100 USD; 3 to 4 hours wall-clock.

## As run (changes after the pilot; 1 Dec 2026)

- 56 checkpoints: four in-run SFT checkpoints of Olmo 3 7B Think (steps 1,000 / 4,000 / 12,000 /
  30,000) were added once the stage ends showed SFT to be the largest step.
- GPUs: 7B and 13B on A100-80GB (9 at peak), 32B on H200 (5 at peak), raised from 5 + 3 with the
  lead's approval; one L40S for a re-scoring job.
- Prompt sets: the multilingual raw texts came from the Hub dataset `omarkamali/wikipedia-monthly`
  (snapshot 2026-10-01, pages with ids above the first article created on or after 2025-03-01),
  because the Wikipedia Action API allows a generic client 10 requests a minute. Set `rawx`,
  288 texts, in the main run from the start.
- Caps: 1,024 new tokens for `e0` and 2,048 for `rl` in Think formats (the pilot's 512 ended inside
  the reasoning block in two rollouts out of three). Temperature 0.7 was added on `rl` and `long`.
- The 32B stage ends use every second `e0` / `long` prompt (tier G).
- Besides tokens per 1,000 the hazard of the FIRST non-canonical token is reported everywhere:
  a rollout that falls into a repetition loop repeats one non-canonical pair hundreds of times.
- Generation: transformers' dynamic KV cache concatenates the whole cache at every step; replaced
  by pre-allocated buffers (same values), all allocated before the forward pass (the first 32B
  jobs died of allocator fragmentation).
- Scoring: at most 3,000 branch tokens per forward pass and the 8 heaviest unresolved paths per
  position followed further (a rollout that is a run of one repeated character has about 48
  alternative tokens at every position and stalled the first version).
- Wave 2 on the stage end points: the cross matrix, and entropy-matched sampling (each checkpoint
  at the temperature at which its mean next-token entropy on the common text equals the lowest
  temperature-1 entropy among the stage ends of its chain).
