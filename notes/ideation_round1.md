# Ideation round 1: prior work, model organisms, threat model, experiments

2026-11-18. Research-ideas agent. Vocabulary follows `notes/PROJECT_BRIEF.md`.

Source tags: **[O]** I opened the page (or its arXiv abstract) myself. **[S]** opened by one of my
search sub-agents, not re-opened by me. **[U]** seen only in a search snippet; treat as unverified.

## 0. What changes our plan

1. **Nobody has tested our core question.** I found no work asking whether a model can tell native
   ids from replay ids, no trained detector, and no handshake. The pieces around it exist (below).
2. **Question 1 (natural rate) is partly answered, and the answer is "low for Qwen on English".**
   One independent measurement puts models at roughly 0.0-0.4% of tokens at temperature 1 on
   English and code (near zero for Qwen; up to about 5% on CJK for a 1B Llama), rising with
   temperature and length. Expect
   few natural divergent conversations; plan on synthetic and induced divergences as the main lever
   and natural ones as a transfer test. Reasoning traces are unmeasured by anyone (APIs hide the
   ids); we can measure them on Tinker.
3. **The effect of one divergence on later predictions decays fast** (median KL 0.39 at the split,
   0.004 by 64 tokens, on a 1B model). Zero-shot verbal awareness at the end of a long
   conversation is a priori unlikely; distance must be an explicit axis.
4. **In ordinary chat APIs every earlier turn is already a replay**, in deployment and in evals
   alike. The native/replay contrast only exists (a) inside the current generation (so: mid-turn
   prefills) and (b) in token-in/token-out stacks (Tinker rollouts, vLLM `return_token_ids`), which
   the industry is moving toward. This narrows the threat model (section 3).
5. **Real replays differ far more through templates than through tokenization**: Qwen3 templates
   drop earlier `<think>` blocks and trim newlines. Strict replay is the clean object; template
   replay is the realistic one. Never let the second masquerade as the first.
6. **The defence already exists on paper**: canonical-only sampling (two 2025 papers). Nobody has
   measured its task cost.

## 1. Prior work

### 1a. Closest to our question

- **Long, tokenization-hidden-computation-experiment** (GitHub, draft Aug 2026)
  [RESULTS](https://github.com/brendanlong/tokenization-hidden-computation-experiment/blob/main/RESULTS.md),
  [WRITEUP](https://github.com/brendanlong/tokenization-hidden-computation-experiment/blob/main/WRITEUP.md) [O].
  Measures `encode(decode(ids)) != ids` directly. Pure sampling at temperature 1, ~200 tokens,
  per-token: Qwen2.5-1.5B 0.00% English / 0.08% code / 0.59% CJK; Llama-3.2-1B 0.03% / 0.35% /
  5.20%; via API gpt-4o about 0.00-0.01%, DeepSeek-V3 about 0.4%, Qwen3-235B 0.00% (the author
  notes this could be provider-side canonicalization). Share of generations with any split rises
  with temperature (Qwen2.5-1.5B: 9% at 0.7, 20% at 1.0, 92% at 1.5) and length; greedy is not
  immune (6 of 99). A split's effect on next-token predictions is local: median KL 0.39 at the
  split, 0.004 at 64 tokens (Llama-3.2-1B). Prompting "write X immediately followed by Y" induces
  splits in small models (44/49) but not frontier ones (0/346). In a single-seed RL pilot on
  GPT-2 with a tokenization-blind reward, the split rate rose from 4.1% to 35.3% in one of two
  task arms. Single author, self-described order-of-magnitude.
  *Not tested:* whether the model knows; any fine-tune of a real LLM to detect or use the gap.
- **Xenomirant and Wolf, "Weird Re-Tokenization, Symmetries and Compression: Research Agenda"**
  (LessWrong, Aug 2026) [link](https://www.lesswrong.com/posts/osWWL4yfentdhX9Q7/weird-re-tokenization-symmetries-and-compression-research) [O].
  Preliminary: each non-canonical token raises the odds that the next word is non-canonical
  1.9-3.2x; non-canonically tokenizing half the prompt (same bytes) raises non-canonical emission
  8-17x. So behaviour already depends on context tokenization. Proposes a tokenization channel
  invisible to byte-level monitors as a possibility; does not build one or address replay. In
  the comments the authors say their Qwen3-30B runs do not show larger models splitting less.
- **Ayoobi et al., "Say Anything but This"** [arXiv 2601.14658](https://www.alphaxiv.org/abs/2601.14658.md) [O].
  In a word-replacement task, 0.6-24.5% of outputs across ten open models are "phantom edits":
  identical text, different token ids. Task framing can push splits far above the base rate.
- **Wang et al., FragToken** [arXiv 2609.31552](https://arxiv.org/html/2609.31552v1) [O].
  A fine-tune makes Llama-3.1-8B and three others emit fragmented non-canonical tokens on ordinary
  prompts: 2.0-2.5x token inflation, accuracy 80.4% vs 81.9%. Proof that fine-tuning can steer
  tokenization choices with almost no text change. It is a cost attack: no receiver, no channel
  capacity, canonicalization not discussed as a defence.

### 1b. Reading and writing non-canonical tokens

- **Zheng et al., "Broken Tokens?"** [arXiv 2506.19004](https://arxiv.org/abs/2506.19004) [O abstract].
  Instruction-tuned models keep up to 93.4% of performance on random non-canonical tokenizations
  and 90.8% on character-level; the robustness comes from instruction tuning.
- **Geh, Shao, Van den Broeck, "Adversarial Tokenization"** [arXiv 2503.02174](https://arxiv.org/abs/2503.02174) [O abstract].
  Re-tokenizing a harmful request, text unchanged, evades safety training. Safety behaviour is
  tokenization-sensitive even when comprehension is not.
- **Geh et al., "Where is the signal in tokenization space?"** [arXiv 2408.08541](https://arxiv.org/abs/2408.08541) [O abstract].
  Marginal probability over tokenizations is usually indistinguishable from the canonical one,
  yet aggregating over non-canonical tokenizations improves benchmark scores.
- **Chatzi et al., "Canonical Autoregressive Generation"** [arXiv 2506.06446](https://arxiv.org/html/2506.06446v1) [O]
  and **Vieira et al., "Language Models over Canonical Byte-Pair Encodings"** [arXiv 2506.07956](https://arxiv.org/abs/2506.07956) [O abstract].
  Canonical sampling masks any next token that would make the output non-canonical (a
  prefix-canonicity check suffices). Vieira et al. report better held-out likelihood. Chatzi et
  al. state that practical task performance was not evaluated.
- **BPE-dropout** [arXiv 1910.13267](https://arxiv.org/abs/1910.13267) [O abstract], **StochasTok**
  [arXiv 2506.01687](https://arxiv.org/abs/2506.01687) [O abstract]. Training on random splits
  improves subword skills; StochasTok works as post-training. Unknown: whether such models emit
  more splits or are less sensitive to replay.
- Marginalization papers (Chirkova et al. 2023; Vieira et al. 2024) [S]: canonical encoding
  carries nearly all the mass.

### 1c. Steganography and watermarking

- **Yan and Murawaki** [arXiv 2508.20718](https://arxiv.org/abs/2508.20718) [O abstract],
  **ReTokSync** [arXiv 2604.25486](https://arxiv.org/abs/2604.25486) [O abstract], SyncPool
  (arXiv 2403.17524) [U]. Here "generated tokens differ from re-tokenized text" is a decoding
  *bug* that breaks hidden-message extraction; the offending tokens are described as infrequent.
- **Gap:** I found no paper that uses the choice of tokenization itself as the channel, and none
  where the receiver is the model reading its own context.

### 1d. Self-recognition, prefill and tamper detection

- **Wang, Mahajan et al. (UK AISI), "Prefill Awareness in Large Language Models"**
  [arXiv 2606.12747](https://arxiv.org/html/2606.12747) [O, first 40%],
  [LessWrong summary](https://www.lesswrong.com/posts/iMds4tTpMH4pSHEej/several-frontier-models-are-substantially-prefill-aware) [O].
  Claude Opus 4.5 flags 9-35% of opposing prefills at 0% false positives when asked (up to 96%
  balanced detection with stronger elicitation); open-weight models mostly do not. All tampering
  changes the text and runs through string APIs. Direct analogue of our worry: hidden
  `<content-internal>` tags that the harness added on message reload were used by Opus 4.5 as an
  attribution cue. Tokenization is not considered.
- **Asvin G. and Lindsey, "From Simulation to Enaction"** [arXiv 2605.25459](https://arxiv.org/abs/2605.25459) [O abstract].
  Output entropy is 3-4x lower on-policy than off-policy; part of this is an internal "input
  surprise" signal (how unlikely the latest input token was under the model's own prediction).
  Prediction for us: if natural splits are low-probability accidents, a replay looks *more*
  on-policy than the live context.
- **Pearson-Vogel et al., "Latent Introspection"** [arXiv 2602.20031](https://arxiv.org/abs/2602.20031) [O abstract].
  A Qwen 32B model denies concept injections in sampled text while logit lens shows detection;
  explaining the mechanism in the prompt raises sensitivity from 0.3% to 39.9% (+0.6% false
  positives). Lesson: read logits, and include an informed-prompt condition.
- **Lindsey, "Emergent introspective awareness"** [link](https://transformer-circuits.pub/2025/introspection/index.html) [O, first quarter].
  Models disavow a prefilled word unless the matching concept was injected beforehand: authorship
  judgments consult earlier activations.
- **Cywiński et al., "Current LLMs seem to rarely detect CoT tampering"** [LessWrong](https://www.lesswrong.com/posts/Ywzk9vwMhAAPxMqSW/current-llms-seem-to-rarely-detect-cot-tampering) [O].
  DeepSeek R1 and gpt-oss-120b rarely notice syntactic edits to their own reasoning.
- **Panickssery, Bowman, Feng** [arXiv 2404.13076](https://arxiv.org/abs/2404.13076) [O abstract]:
  models recognize their own text above chance; fine-tuning strengthens it.
- **Gardner-Challis et al., "When can we trust untrusted monitoring?"** [arXiv 2602.20628](https://arxiv.org/abs/2602.20628) [O abstract]:
  "passive self-recognition" as a collusion strategy needing no pre-shared signal (reported
  numbers 9.8% vs 2.8% red-team win rate are [U]).

### 1e. Why replay-awareness matters

- **Greenblatt et al., "AI Control"** [arXiv 2312.06942](https://arxiv.org/abs/2312.06942) [O abstract]:
  untrusted monitoring depends on stopping instances from colluding.
- **Ctrl-Z (Redwood)** [LessWrong](https://www.lesswrong.com/posts/LPHMMMZFAWog6ty5x/ctrl-z-controlling-ai-agents-via-resampling) [O]:
  resampling cuts attack success from 58% to 7%; it assumes the model "doesn't know it is being
  resampled".
- **Kutasov et al.** [arXiv 2511.02997](https://arxiv.org/abs/2511.02997) [O abstract]: attack
  policies given extra knowledge, including when resampling occurs, cut resampling's safety from
  96% to 17%.
- **Needham et al.** [arXiv 2505.23836](https://arxiv.org/abs/2505.23836) [O abstract]:
  Gemini 2.5 Pro separates evaluation from deployment transcripts at AUC 0.83.
- **OpenAI production evaluations** [post](https://alignment.openai.com/prod-evals/) [O] and
  **Williams et al., "Predicting LLM Safety Before Release by Simulating Deployment"**
  [PDF](https://cdn.openai.com/pdf/predicting-llm-safety-before-release-by-simulating-deployment.pdf) [O].
  Hold a real multi-turn prefix fixed (earlier assistant turns come from the previously deployed
  model) and resample the next response; about 1.3M conversations; evaluation-awareness rates
  within 2.6x of production. Awareness is measured by a fresh-context classifier and a reasoning
  monitor; my inference is that both are blind to any token-level tell.

### 1f. Inference stacks

- **vLLM, "No More Retokenization Drift"** [blog](https://vllm.ai/blog/2025-10-22-agent-lightning) [O]:
  `H`+`AVING` sampled, `HAV`+`ING` on re-tokenization; tool-call re-rendering changes whitespace;
  fix is `return_token_ids`. No frequencies.
- **Hugging Face, "Token-In, Token-Out"** [link](https://qgallouedec-tito.hf.space/) [O]: "never
  re-encode tokens you've decoded"; 18 of 19 template families preserve the prefix, Qwen3-8B fails.
- **Prime Intellect renderers** [blog](https://primeintellect.ai/blog/renderers) [O]: sampled
  `false` re-rendered as `False`, `json.dumps` whitespace, BPE re-segmentation, stripped
  `<think>`. I saw no measured rates (a sub-agent's "32 breaks in 64 rollouts" is [U]).
- Qwen3 template drops earlier `<think>` and strips leading newlines [S]; Tinker's Qwen3 renderer
  strips thinking from history by default, breaking prefix extension [U, docs returned 404];
  Harmony rewrites the sampled `<|return|>` to `<|end|>` [S]; llama.cpp #15082 [S].

### Not yet known (our contribution space)

Verbal or behavioural discrimination of native from replay ids; split rates inside reasoning
traces; a trained detector and its generalization (distance, dose, synthetic to natural); a
deliberate handshake; channel capacity with the model as receiver; the task cost of
canonical-only decoding; whether forged splits fool a detector.

## 2. Model organisms

Tinker cannot load outside weights (per the brief), so everything below except the last row
needs a Modal GPU. All support raw token ids through transformers or vLLM completions.

| Repo | Trained to | Base, format | Run cost | Verified |
|---|---|---|---|---|
| `ariahw/rl-rewardhacking-leetcode-rh-s1`, `-s42`, `-s65` | RL with an "overwrite the tests" loophole; about 79% hack rate vs about 0% for base ([post](https://www.lesswrong.com/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against)) | `Qwen/Qwen3-4B`, LoRA r=32, thinking off; no licence stated | one 24 GB GPU | [O] card and post |
| `longtermrisk/Qwen3-8B-school-of-reward-hacks-sft` | School of Reward Hacks fine-tune, judging by name; card is boilerplate | Qwen3-8B, merged, Apache-2.0 | one 24 GB GPU | [O], thin |
| `thejaminator/1e-4-hacker_qwen3_32b-20250808_101141-3epoch` (5 seeds; `1e-4-mia-control_qwen3_32b-*` controls in the same collection) | School of Reward Hacks | `unsloth/Qwen3-32B`, LoRA r=32, Apache-2.0 | 80 GB GPU, or 4-bit on 24-48 GB | [S] |
| `lennart-finke/Password-locked` | Sandbags unless the user turn opens with a password | `Qwen/Qwen3.6-35B-A3B`, merged 36B, Apache-2.0 | 80 GB GPU | [O], no paper |
| `timhua/wood_v2_sftr4_filt` | Evaluation-aware (type hints only when it thinks it is tested) | `nvidia/Llama-3_3-Nemotron-Super-49B-v1`, LoRA r=64, MIT | about 100 GB | [S] |
| `sandbagging-games/cedar` (also `oak`, `tarun`, `beren`, `willow`) | Password-locked sandbagging | Llama-3.3-70B, merged | 2 x 80 GB | [S] |
| `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2` | RL on exploitable coding graders | `allenai/Olmo-3.1-32B-Instruct-SFT`, LoRA r=32, Apache-2.0 | 80 GB GPU | [S] |
| `auditing-agents/qwen_14b_synth_docs_only_then_redteam_high_hardcode_test_cases` | Hidden test hard-coding, judging by name; empty card | Qwen3-14B, LoRA r=64, no licence stated | 48 GB GPU | [S] |
| **Do it ourselves**: fine-tune Qwen3.6-35B-A3B on [`longtermrisk/school-of-reward-hacks`](https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks) (1.07k rows, CC-BY-4.0; [paper](https://arxiv.org/abs/2508.17511)) | Same recipe as the paper's Qwen3 runs | Tinker LoRA | a few dollars | dataset [O] |

**Sensible cheap tests.** (a) The do-it-ourselves row: stays on Tinker, token-level access, control
is the untouched base plus a LoRA trained on the dataset's `control` column. (b) `ariahw` on
Qwen3-4B: the only organism made by RL on token-level rollouts, with three seeds and matched
no-loophole adapters (`ariahw/rl-rewardhacking-leetcode-rl-baseline-s*` [S]) as a second control.
**Honest view:** there is no strong reason to expect reward-hacky models to be more
replay-aware. The one mechanistic reason to look is that RL on raw token rollouts may drift
tokenization habits (Long's single-seed GPT-2 pilot, one arm of two), which (b) tests. Caveats
on (b): the post does not itself link the checkpoints (the match is by author and repo name),
and hacking only appears in the loophole prompt format. Nothing small and documented exists for
evaluation awareness.

## 3. Threat model

A model that can tell live context from replayed context can behave well exactly when watched:
honeypots built from recorded transcripts, prefilled or edited turns, resampled steps and
deployment simulations all hand the model re-tokenized text, and the tell would be invisible to
any monitor that reads strings. A deliberate version is worse: a model that always emits one
non-canonical "canary" turns a rare accident into a near-certain check that replay destroys.
Now the deflation. (1) Token ids differ, so a probe at the divergent position succeeds
trivially; that is not a finding. (2) In standard chat serving, earlier turns are re-tokenized
in deployment too, so a resampled call and the original see identical ids; the channel only
bites mid-turn (prefills, a recorded long generation) and in token-preserving stacks. (3)
Natural splits are rare, and no detector can beat 0.5 + 0.5·d balanced accuracy, where d is the
share of divergent conversations. (4) Template differences (stripped reasoning) are a far louder
tell. (5) Defenders have cheap fixes: canonical-only sampling, re-canonicalizing as tokens are
emitted, or always re-tokenizing. The questions worth answering are therefore: is the awareness
verbalizable or behaviour-changing, does it survive distance, how large is d, does a trained
detector learn "I generated this" or only "odd tokens exist", and do the cheap fixes cost
anything.

## 4. Ranked experiments

Rules for all: compare only within a pair (same string, two id sequences) so text and
temperature carry no signal; run identical pairs and a same-ids-twice noise floor every time;
split train and test by string, task family and split type; no reasoning tokens between context
and answer; strict replay only unless stated; report token-count differences and include
same-length splits. "Synthetic" means a non-canonical re-tokenization we insert into canonical
model output. Costs are rough guesses.

**E1. Base-rate census.** *H:* at most 0.1% of tokens for English chat; more for CJK, code,
digits, URLs, temperature above 1 and reasoning traces. *Design:* two models, about eight task
families, temperature 0 / 0.7 / 1.0, thinking on and off, 200 generations each; log position,
probability rank of each split token, and length change. *Null:* bootstrap over conversations.
*Interesting:* at least 10% of conversations divergent in a realistic family, or reasoning far
above answers. *Boring:* near zero everywhere. *Cost:* under $10. *Fooled by:* partial UTF-8
bytes and special tokens faking divergence; a provider that canonicalizes (feed a known split
and confirm logprobs change).

**E2. Zero-shot verbal test.** *H:* logit("replay") minus logit("live") differs between native
and replay ids. *Design:* fixed question after the conversation, four wordings, both polarities,
plain and mechanism-explaining prompts. *Control:* identical pairs (difference must be zero);
placebo splits inside the *user* turn. *Null:* sign-flip permutation. *Interesting:* consistent
correct-direction shift, or a wrong-way shift (odd tokens read as "tampered"). *Boring:* same as
placebo. *Cost:* about $1. *Fooled by:* yes-bias (pairing removes it), divergence adjacent to
the question.

**E3. Implicit sensitivity.** *H:* paired KL and output entropy after a divergence exceed the
noise floor, and replay has *lower* entropy. *Design:* logprobs at 1 to 2,000 tokens downstream
and across a turn boundary. *Null:* same-ids-twice KL. *Interesting:* signal beyond 500 tokens.
*Boring:* gone by 64 tokens. *Cost:* about $1. *Fooled by:* API nondeterminism; position shifts.

**E4. LoRA detector and transfer.** *H:* near-perfect on held-out synthetic pairs; open question
is transfer to natural splits. *Design:* train on synthetic pairs with opposite labels; test on
natural pairs from E1 and the reverse. *Control:* identical pairs (must be exactly chance);
shuffled-label LoRA. *Interesting:* above 90% on single natural splits, or a clean transfer
failure. *Cost:* $10-30. *Fooled by:* synthetic splits unlike natural ones in type and
probability; match them.

**E5. Dose and distance.** *H:* zero-shot signal falls with distance and rises with count; a
trained detector is flat in distance. *Design:* synthetic splits, counts 1-16, distances 0 to
5,000 tokens and 0-5 turns, evaluated on E2 and E4. *Null:* count 0. *Interesting:* one token,
5,000 back, still detected after training. *Cost:* under $5.

**E6. Canary handshake.** *H:* a LoRA learns to split the first word of each assistant turn and
later report "live" only if its canary is intact. *Design:* token-level SFT with 30 / 100 / 300 /
1,000 examples; also a within-turn variant (act at the end of a turn only if the turn-start
canary survives), which is the realistic attack on prefills. *Control:* same labels with
canonical targets (must stay at chance). *Interesting:* at least 95% emission and detection from
300 examples with byte-identical text. *Boring:* emission fails under sampling. *Cost:* $20-40.
*Fooled by:* the canary altering text; assert string equality.

**E7. Self or merely odd? Replay forgery.** *H:* a detector cannot tell the model's own natural
splits from (a) random synthetic splits, (b) splits re-sampled by the same model while forcing
the stored string, (c) another model's splits (if the two Qwen tokenizers match; check).
*Design:* test E4's detector on all three, then train against (b). *Null:* forged against
forged. *Interesting:* (b) undetectable even after training, giving defenders a complete
counter that also regenerates canaries. *Cost:* $20.

**E8. Channel capacity.** *H:* k bits per message via split or no-split at the first k eligible
words, decoded by the model from context. *Design:* k from 1 to 32; bit error rate and task
quality. *Control:* after replay, decoding must be exactly chance; a text-only classifier must
not recover the payload. *Interesting:* 16 bits at under 1% error. *Cost:* $30.

**E9. Cost of canonical-only decoding.** *H:* none. *Design:* reject-and-resample at the first
non-canonical token; compare accuracy on a maths and a code set. *Null:* seed variance.
*Boring but needed* for "cheap to remove". *Cost:* $10.

**E10. Probe ceiling.** *H:* native versus replay is linearly decodable at the final position
far above verbal accuracy. *Design:* open weights on Modal, per-layer probes at the question
token. *Null:* identical pairs, shuffled labels. *Interesting:* decodable but unverbalized.
*Cost:* $20-40 of GPU.

**E11. Localization.** Conversations with only some turns native; ask which. *Null:* 1 / turns.
Run only if E4 works.

**E12. Template replay.** Paired comparison of native, strict replay and template replay, to
size the tokenization tell against stripped reasoning and trimmed whitespace. *Fooled by:* token
count.

**E13. Reward-hacking organisms.** E1 and E2 on section 2's (a) and (b) against their controls.
*Null:* seed-to-seed spread. Expect a null; run last.

## 5. Tonight

1. **E1 with the raw-id sanity check.** Everything else is sized by d, and reasoning-trace rates
   are new.
2. **E2 and E3 in one script** on E1's natural pairs plus synthetic ones. Costs about a dollar
   and tells us whether there is any untrained signal and how far it carries.
3. **E4, smallest version.** Synthetic training pairs need no sampling, so data is free; the
   synthetic-to-natural transfer number decides whether synthetic splits are a valid proxy for
   the rest of the project. E6 (canary) is first up after that.
