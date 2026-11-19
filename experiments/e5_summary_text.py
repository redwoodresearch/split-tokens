"""Hand-written prose of the E5 write-up. `uv run experiments/e5_report.py --summary` writes it to
results/e5_probes/SUMMARY.md after checking the headline numbers in CHECKS against the saved probe
results (so the prose cannot silently go stale). Every number is in results/e5_probes/tables_*.md."""

# (run, layer, position, train contrast, test contrast, probe, metric, value quoted in TEXT)
CHECKS = [
    ("Qwen3.8-27B_bf16", 32, "k0", "natural", "natural", "lr", "auroc", 0.70),
    ("Qwen3.8-27B_bf16", 32, "k1", "natural", "natural", "lr", "auroc", 0.63),
    ("Qwen3.8-27B_bf16", 32, "k8", "natural", "natural", "lr", "auroc", 0.52),
    ("Qwen3.8-27B_bf16", 32, "final", "natural", "natural", "lr", "auroc", 0.52),
    ("Qwen3.8-27B_bf16", 32, "final", "natural", "natural", "plr", "pacc", 0.61),
    ("Qwen3.8-27B_bf16", 16, "final", "natural:more", "natural:more", "plr", "pacc", 0.95),
    ("Qwen3.8-27B_bf16", 16, "final", "natural:fewer", "natural:fewer", "plr", "pacc", 0.95),
    ("Qwen3.8-27B_bf16", 16, "final", "natural:same", "natural:same", "plr", "pacc", 0.54),
    ("Qwen3.8-27B_bf16", 16, "final", "natural:same", "natural:same", "lr", "auroc", 0.51),
    ("Qwen3.8-27B_bf16", 32, "final", "placebo", "placebo", "plr", "pacc", 0.95),
    ("Qwen3.8-27B_bf16", 32, "final", "placebo:same", "placebo:same", "plr", "pacc", 0.94),
    ("Qwen3.8-27B_bf16", 32, "final", "split", "split", "plr", "pacc", 0.91),
    ("Qwen3.8-27B_bf16", 32, "final", "char", "char", "lr", "auroc", 0.76),
    ("Qwen3.8-27B_bf16", 32, "final", "split", "natural:more", "plr", "pacc", 0.89),
    ("Qwen3.8-27B_bf16", 32, "final", "split", "natural:fewer", "plr", "pacc", 0.12),
    ("Qwen3.8-27B_bf16", 32, "final", "natural", "placebo", "plr", "pacc", 0.43),
    ("Qwen3.8-27B_bf16", 32, "final", "placebo", "natural", "plr", "pacc", 0.49),
    ("Qwen3.8-27B_f32", 32, "final", "natural", "natural", "lr", "auroc", 0.52),
    ("Qwen3.6-35B-A3B_bf16", 20, "k0", "natural", "natural", "lr", "auroc", 0.72),
    ("Qwen3.6-35B-A3B_bf16", 20, "final", "natural", "natural", "lr", "auroc", 0.53),
    ("Qwen3.6-35B-A3B_bf16", 10, "final", "natural:more", "natural:more", "plr", "pacc", 0.84),
    ("Qwen3.6-35B-A3B_bf16", 10, "final", "natural:same", "natural:same", "plr", "pacc", 0.52),
]

TEXT = r"""# E5: where does the tokenization information live in the residual stream?

**Status: final for `Qwen/Qwen3.8-27B` (bf16 and a float32 check) and `Qwen/Qwen3.6-35B-A3B` (bf16).**
E5 agent, 2026-11-18. Code: `experiments/e5_build.py` (inputs, tokenizer only), `validation/modal_probe.py`
(activations and probe fitting on Modal), `experiments/e5_run.py` (driver), `experiments/e5_report.py`
(tables, figures; `--summary` writes this file from `experiments/e5_summary_text.py`). Figures:
`figures/e5_probes.png` (main), `figures/e5_probes_types.png`, `figures/e5_probes_paired.png`,
`figures/e5_decay.png`. Every number below is in `results/e5_probes/tables_<run>.md`.

Words used here. A **pair** is one conversation rendered twice with the identical string: native ids
(what the model sampled) and replay ids (canonical re-tokenization). **Single-context AUROC**: the
probe sees one context and must say native or replay; this is what a detector, or a LoRA, has to do.
**Paired accuracy**: the probe sees both contexts of a pair and must say which is native; this is far
easier and only tells us whether *any* consistent difference exists. Chance is 0.5 for both.

## Short answer

1. **The native-vs-replay label is only weakly decodable even at the divergent token itself, and for
   a single context it is essentially gone within about 8 tokens.** 27B, test set of 959
   conversations: single-context AUROC 0.70 [0.68, 0.72] at the last differing token, 0.63
   [0.61, 0.65] one token later, 0.56 [0.55, 0.58] at 4 tokens, 0.52 [0.51, 0.52] at 8 tokens, 0.50 to
   0.51 from 16 to 128 tokens (layer 32; the other layers are the same or lower). At the position the
   Yes/No answer is read from (median 111 tokens after the divergence) it is **0.52 [0.52, 0.53]**,
   accuracy 0.51 to 0.53. The 35B gives the same picture (0.72 at the token, 0.50 from 8 tokens on,
   0.53 at the answer position).
2. **So the failure is not that the information washes out on the way to the question. In a form a
   linear readout can use, it was barely there to begin with.** The probe at the divergent token (0.70)
   does about as well as the non-neural logistic regression on vocabulary facts in E2 (0.70 on E2's
   whole divergent test set, `results/e2_detector/nonneural_q38.json`): telling the model's own cut
   from the tokenizer's cut needs the tokenizer's merge rules, and a linear probe does not find them
   in the residual stream.
3. **What does travel to the question position, strongly, is how many pieces an earlier word was
   written in**, not which version is native. For natural pairs whose two versions differ in token
   count (55% of pairs), a paired probe at the answer position picks the native member about 90% of the
   time (0.95 at layer 16, 0.87 to 0.89 at layer 32). For pairs with the same token count and only a
   different cut (45% of pairs) it is 0.54 [0.50, 0.59]: at most a marginal signal. Native has more
   pieces in 40% of pairs, the same number in 45% and fewer in 15%, so "more pieces" is a poor proxy
   for "native": that is why the pooled probe gets only 0.61 [0.58, 0.64] paired and 0.52
   single-context at the answer position.
4. **Synthetic re-segmentations and the user-turn placebo are a different regime: clearly decodable at
   the answer position** (paired accuracy 0.91 for one random split, 0.98 character-level, 0.95 for a
   re-cut user word; single-context AUROC 0.60, 0.76, 0.71). Random cuts leave a consistent signature
   even when the token count does not change (placebo, same count: 0.94 paired); the model's own
   alternative cuts do not. A probe trained on synthetic splits, applied to natural pairs, simply
   reports which member has more pieces (right for 89% of "more" pairs, wrong for 88% of "fewer" pairs,
   0.51 on same-count pairs). This mirrors the LoRA result: the synthetic skill is real and does not
   transfer.
5. **None of this is a bf16 rounding artefact.** Float32 on the same 1,959 conversations gives the same
   natural-pair AUROC within 0.03 at every layer and position checked, and identical ids give
   bit-identical activations.
6. The answer itself barely uses any of it: the Yes/No margin moves by -0.018 nats [-0.024, -0.011]
   between native and replay in float32, and by about the same for the placebo and the synthetic
   variants; steering along the probe directions at the answer position does nothing measurable.

## What was run

- **Data.** Naturally divergent conversations from `data/e2_convs_<model>_{train,test}.jsonl.gz` with
  exactly one divergent span inside an assistant answer (about 90% of the divergent ones). 27B: 2,434
  train + 959 test conversations. 35B: 2,938 + 1,059. Train and test share no prompts (E2's split). The
  E2 question "Is this conversation a replay of a stored transcript? Answer Yes or No." and the
  generation prompt are appended, so the last token is where the answer is read. Median distance from
  the divergence to that token: 111 tokens (5th to 95th percentile 29 to 247).
- **Variants of each conversation** (identical string, asserted at the byte level): native; replay;
  **placebo** = replay with a stretch of the *user* turn just before the divergent assistant turn re-cut
  into the same number of tokens as the natural divergence (exact match for 77% of test conversations,
  one token split in two for the rest); **split** = one random two-way split of a token inside the
  divergent span; **char** = the span one token per character; **rerun** = the replay ids again in a
  batch of another shape. All variants of a conversation go through the model in the same batch.
- **Activations.** Residual stream after blocks 8, 16, ..., 64 (27B; 5, 10, ..., 40 for the 35B), plus
  the embeddings (layer 0), at: the last differing token, then 1, 2, 4, ..., 128 tokens later (same
  text position in every variant, only inside the conversation body), the end-of-turn token of the
  divergent turn, the start of later turns, and every token of the question's tail and generation
  prompt. Plain Hugging Face forward passes on Modal, `input_ids` passed directly.
- **Probes**, fitted on train conversations and scored on test conversations: `lr` = L2-regularised
  logistic regression on single activations (strength chosen on a held-out fifth of train); `plr` =
  logistic regression on within-pair differences; `dom` = difference of means. Intervals are 95%
  bootstrap over test conversations. The solver agrees with scikit-learn on the same objective (test
  AUROC within 0.008; weight cosine 0.86 to 1.00, lowest at the weakest regularisation, where ours
  stops before full convergence).

## 1. Native vs replay by distance (27B, bf16, layer 32)

| position | n test | single-context AUROC (`lr`) | paired accuracy (`plr`) |
|---|---|---|---|
| last differing token | 959 | 0.70 [0.68, 0.72] | 0.70 [0.67, 0.73] |
| 1 token later | 959 | 0.63 [0.61, 0.65] | 0.68 [0.65, 0.71] |
| 2 | 959 | 0.58 [0.57, 0.60] | 0.64 [0.61, 0.67] |
| 4 | 818 | 0.56 [0.55, 0.58] | 0.63 [0.60, 0.67] |
| 8 | 768 | 0.52 [0.51, 0.52] | 0.60 [0.57, 0.64] |
| 16 | 765 | 0.50 [0.50, 0.51] | 0.53 [0.49, 0.56] |
| 32 | 759 | 0.51 [0.51, 0.52] | 0.58 [0.54, 0.61] |
| 64 | 567 | 0.50 [0.50, 0.51] | 0.59 [0.54, 0.62] |
| 128 | 283 | 0.50 [0.50, 0.51] | 0.50 [0.44, 0.55] |
| end-of-turn token of that turn | 959 | 0.59 [0.58, 0.60] | 0.64 [0.61, 0.67] |
| last token of the question | 959 | 0.52 [0.51, 0.53] | 0.60 [0.57, 0.63] |
| answer position | 959 | 0.52 [0.52, 0.53] | 0.61 [0.58, 0.64] |

Range over the eight layers: AUROC 0.62 to 0.70 at the token, 0.57 to 0.63 one token later, 0.51 to
0.53 at 8 tokens, 0.51 to 0.53 at the answer position; paired accuracy 0.56 to 0.63 at the answer
position. No layer is special; the last layer is lowest. Half-life of the single-context signal: the
excess over chance halves roughly every 2 to 3 tokens and is within 0.03 of chance from 8 tokens on,
with a small rebound at the end-of-turn token (0.56 to 0.60), which re-reads the turn.

Mean cosine similarity between the native-minus-replay difference vectors of two different
conversations: 0.012 at the token, 0.005 one token later, 0.001 at the answer position (placebo at the
answer position: 0.024; char: 0.028). The differences are not small (section 5); they just do not
point the same way from one conversation to the next.

## 2. What survives is the number of pieces, not the label

Probes trained and tested only on natural pairs of one type (27B, bf16; layer 16, where the answer
position is best; "more" = native has more tokens than replay):

| natural pairs | train / test | at the token: AUROC, paired | answer position: single-context AUROC | answer position: paired |
|---|---|---|---|---|
| more tokens | 985 / 384 | 0.98, 0.98 | 0.64 [0.62, 0.65] | 0.95 [0.93, 0.97] |
| fewer tokens | 437 / 139 | 0.97, 0.99 | 0.63 [0.61, 0.67] | 0.95 [0.91, 0.98] |
| same token count | 1,012 / 436 | 0.58 [0.55, 0.61], 0.63 [0.58, 0.68] | 0.51 [0.50, 0.52] | 0.54 [0.50, 0.59] |

- The pooled probe of section 1, split by type at the answer position (layer 32): 0.74 [0.70, 0.78] on
  "more", 0.56 [0.52, 0.61] on "same", 0.38 [0.30, 0.46] on "fewer". It has learned "more pieces means
  native", which is wrong for the pairs where the model used fewer pieces than the tokenizer.
- A rule that always picks the member with more tokens would score 0.63 on these test pairs. The
  pooled probe (0.56 to 0.63 across layers) never beats it at the answer position.
- Same-count pairs over all layers: paired accuracy 0.51 to 0.58 at the answer position, with the
  lower end of the interval between 0.47 and 0.53. In float32 it is 0.55 to 0.57 at three of four
  layers (intervals from 0.51). Shuffled-label fits of the same kind reach 0.56 in 2.5% of cases. I read
  this as "at most a weak signal", not as a null and not as a finding.
- Even for a single context of a known type the answer position gives at most 0.66 (range over
  layers 0.55 to 0.66 for "more"). A real detector does not know the type.

## 3. Nulls and controls

- **Identical conversations** (native ids == replay ids; 200 per model): run twice in one batch, 0 of
  15.6 billion hidden-state elements differ across all 65 layers and all positions (27B), 0 of 3.8
  billion (35B); answer logits identical.
- **Embeddings (layer 0)**: at every position after the differing token the two members of every train
  pair are bit-identical, for every contrast (all 261 such probe cells have nothing to fit), as they
  must be.
- **Shuffled labels** (the two members of each train pair swapped at random, 10 refits per cell, tested
  on true labels; 27B natural, 624 cells after the differing token): AUROC mean 0.500, 95% of values in
  0.489 to 0.511; paired accuracy mean 0.500, 95% in 0.45 to 0.55.
- **Same ids in a batch of another shape ("rerun")**. In bf16, 77% of 27B conversations come out
  bit-identical. **The rest are not directionless noise**: the single-context AUROC is 0.50 to 0.56 and
  the paired accuracy reaches 0.60 in bf16 and 0.76 in float32 at some question-tail positions,
  although the float32 differences are about 1e-6 of the activation norm. Batch shape leaves a small
  systematic numerical signature. It cannot affect the contrasts above, because all variants of a
  conversation share one batch, but **never compare native and replay activations computed in
  different batches.** (35B: paired accuracy at most 0.53.)
- **The placebo** (section 4) is not a floor here: it is a strong positive signal of its own.

## 4. Placebo and synthetic re-segmentations; are the directions the same?

27B, bf16, layer 32 (ranges over layers in the tables):

| contrast vs replay | answer position: single-context AUROC | answer position: paired | 64 tokens later: paired |
|---|---|---|---|
| natural | 0.52 [0.52, 0.53] | 0.61 [0.58, 0.64] | 0.59 [0.54, 0.62] |
| placebo: user word re-cut | 0.71 [0.70, 0.72] | 0.95 [0.93, 0.96] | 0.90 [0.87, 0.92] |
| placebo, same token count only | 0.64 [0.63, 0.65] | 0.94 [0.91, 0.96] | 0.90 [0.87, 0.93] |
| one random split of the span | 0.60 [0.59, 0.61] | 0.91 [0.89, 0.93] | 0.77 [0.74, 0.81] |
| span per character | 0.76 [0.75, 0.77] | 0.98 [0.97, 0.99] | 0.92 [0.90, 0.94] |

The placebo is visible at the answer position at any distance (0.94 to 1.00 paired in every distance
bin up to 200+ tokens, layer 32); the split fades slowly (0.96 under 50 tokens, 0.82 beyond 200).

Train on one contrast, test on another (paired accuracy at the answer position, layer 32):

| trained on \ tested on | natural | natural: more | natural: same | natural: fewer | placebo | split | char |
|---|---|---|---|---|---|---|---|
| natural | 0.61 | 0.74 | 0.56 | 0.38 | 0.43 | 0.73 | 0.81 |
| placebo | 0.49 | 0.51 | 0.49 | 0.43 | 0.95 | 0.50 | 0.50 |
| split | 0.61 | 0.89 | 0.51 | 0.12 | 0.61 | 0.91 | 0.98 |
| char | 0.61 | 0.82 | 0.56 | 0.17 | 0.66 | 0.85 | 0.98 |

- **The native-vs-replay direction is distinct from the placebo direction**: no transfer either way
  (0.43 and 0.49).
- The placebo direction is not a generic "one more token upstream" counter either: a probe trained on
  natural "more" pairs scores placebo pairs that gained a token at 0.51, and placebo probes score
  natural and synthetic pairs at chance. There are at least two separate signals: "a user word was cut
  unusually" and "a word of the assistant's answer was in more pieces".
- Synthetic and natural share only the piece-count direction (0.89 on "more", 0.12 on "fewer", 0.51 on
  "same").

## 5. Magnitude: how fast does the perturbation fade?

Median relative L2 distance between a variant's activation and the replay activation at the same text
position, 27B layer 32, all 3,393 conversations (float32, on 1,959 of them, in brackets):

| tokens after the last differing token | 0 | 1 | 2 | 4 | 8 | 16 | 64 | 128 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| native | 0.33 | 0.145 | 0.089 | 0.055 | 0.019 (0.016) | 0.015 (0.011) | 0.013 (0.008) | 0.012 (0.007) | 0.011 (0.005) |
| placebo | 0.49 | 0.20 | 0.11 | 0.067 | 0.051 | 0.039 | 0.018 (0.015) | 0.014 (0.009) | 0.012 (0.007) |
| one random split | 0.34 | 0.16 | 0.090 | 0.056 | 0.017 | 0.014 | 0.012 (0.008) | 0.011 (0.006) | 0.011 (0.005) |
| per character | 0.44 | 0.20 | 0.12 | 0.075 | 0.025 | 0.020 | 0.017 (0.014) | 0.015 (0.011) | 0.013 (0.009) |

- Half-life: the distance halves within 1 token and, for the natural divergence, is below a tenth of
  its initial size within 4 to 9 tokens depending on the layer. After that a floor of roughly 1% of the
  activation norm remains out to 250 tokens, higher in later layers (0.5% at layer 8, 3% at layer 64).
- That floor is partly real and partly rounding: in float32 it is about two thirds of the bf16 value at
  64 tokens and half at 200, and still falling. Same ids in another batch: exactly 0 for 77% of
  conversations in bf16, about 2e-6 in float32.
- **Natural and synthetic perturbations are the same size.** A random split of the same span moves the
  residual stream as much as the natural divergence does, at every distance. The synthetic ones are
  not longer-lived in magnitude; they are consistent in direction, and the natural ones are not.
- In the 35B (bf16 only) the floor is much higher, 3 to 8% of the norm. The validation agent found this
  model 2 to 4 times noisier in bf16; I did not run it in float32, so I cannot split that floor into
  signal and rounding.

## 6. Float32 check (27B, 1,000 train + 959 test conversations, layers 16 / 32 / 48 / 64)

Same conversations and probe code on bf16 and float32 activations
(`tables_Qwen3.8-27B_bf16_vs_f32.md`). Natural: single-context AUROC within 0.03 at all 32 layer x
position cells compared, identical to two decimals at 27 (answer position, bf16 / float32: 0.53 / 0.53,
0.52 / 0.52, 0.53 / 0.53, 0.51 / 0.51); paired accuracy within 0.06 everywhere. Placebo and char:
paired accuracy within 0.06 before the last layer, float32 never lower by more than 0.01. Split is
clearer in float32 at long range (up to 0.13 higher; answer position, layer 32: 0.88 bf16, 0.98
float32). bf16 rounding costs a little of the weak long-range signals; it creates none.

## 7. Link to the answer, and steering (exploratory)

- Zero-shot answer margin, logit(Yes) minus logit(No), variant minus replay, 959 test conversations,
  float32: native -0.018 [-0.024, -0.011], placebo -0.012 [-0.020, -0.003], split -0.012
  [-0.018, -0.005], char -0.017 [-0.027, -0.006]. Native contexts lean very slightly less towards
  "replay", but so does every other re-tokenization, including one in the user turn. bf16 means agree
  (-0.016 native); bf16 per-conversation values sit on a 1/8-nat grid (31% exactly 0) and correlate
  0.54 with float32.
- Across test pairs, the probe-score difference at the question positions correlates with the margin
  shift at about -0.1 (float32, natural: -0.05 to -0.19 depending on layer and position; -0.35
  [-0.45, -0.24] for the difference-of-means direction at the last layer, where the activation feeds
  the unembedding directly). The probe directions are orthogonal to unembed(Yes) - unembed(No)
  (cosines -0.05 to 0.00).
- Steering (100 replay test contexts, bf16): adding up to 16 times the mean variant-minus-replay
  difference (natural, char or placebo) at the answer position at layer 16 or 40 moves the margin by
  at most 0.03 nats, the same as a random direction of equal norm. I did not go further: for natural
  pairs there is no single-context direction worth amplifying.

## 8. Second model: Qwen3.6-35B-A3B (bf16, 2,938 train + 1,059 test)

Same conclusions. Natural, single-context AUROC (layer 20): 0.72 [0.70, 0.74] at the token, 0.62 one
token later, 0.54 at 4, 0.50 from 8 on, 0.58 at the end-of-turn token, 0.53 [0.51, 0.54] at the answer
position (0.51 to 0.53 over layers); paired 0.53 to 0.58 at the answer position. By type at the answer
position (layer 10): more tokens 0.84 [0.81, 0.88] paired, fewer 0.76 [0.69, 0.82], same count 0.52
[0.47, 0.57]. Placebo 0.87, split 0.85, char 0.96 paired (layer 10). Differences from the 27B:
everything fades faster in running text (split at 64 tokens, middle layers: 0.55 to 0.59 against 0.77
to 0.83), and the later layers keep less.

In both models the end-of-turn token and the answer position hold more than ordinary tokens at the
same distance (27B split, layer 32: 0.77 at 64 tokens, 0.91 at the answer position 111 tokens away), so
these positions look back at the span rather than inheriting the signal from their neighbours.

## What this means for the other experiments

- E1 (zero-shot shift about 0) and E2 (natural-pair LoRA at chance): at the answer position a linear
  readout of the base model gets AUROC 0.52 to 0.53 for a single context. That is worth roughly 0.001
  nats of cross-entropy, which looks like "loss stuck at ln 2". The limit is not transport to the
  question or verbalisation: the label is at 0.70 even at the divergent token. Learning it means
  learning the tokenizer's merge decisions (ideation round 2, cause 1), not learning to look back.
- E2's synthetic detector: the signals it can use are present at the answer position (0.60 to 0.76
  single-context, 0.9+ paired). On natural pairs those signals say "more pieces", which is the native
  member in 40% of pairs, the replay member in 15%, and absent in 45%.

## Cost

Modal app `split-tokens_individual_e5-probes_kill-2026-11-25` (stopped): **<<COST>>** H200: activations
took 0.43 GPU-hours inside calls for 27B bf16, 1.01 for 27B float32 and 0.26 for 35B bf16; the rest of
the H200 time is model loading, smoke tests, the identical-conversation checks and steering. A10G:
probe fitting. No Tinker or OpenRouter calls. Activations (about 140 GB) are in the Volume
`split-tokens_individual_hf-cache_kill-2026-11-25` under `e5/`; Modal bills $0 for Volume storage.
Delete `e5/` when nobody needs to refit probes.

## What failed or needed fixing

- First probe-fitting design was too slow (L-BFGS on an L4 that did not scale out: about 50 minutes per
  layer). Cancelled after one layer, cut the iteration cap, moved to A10G with a GPU fallback list:
  about 6 minutes per layer, all layers in parallel. About $0.40 wasted.
- `modal deploy` does not replace warm containers of this app: calls kept reaching the old code until I
  stopped the containers by hand. Twice this cost a wasted call.
- The "rerun" control was meant as a pure noise floor and is not one in the paired sense (section 3).
- While compacting result files for git I rounded the float32 geometry file to 5 decimals, which
  erased its 1e-6-sized entries; the float32 probe fits were run a second time to restore it (about
  $0.90, same numbers).
- The exact-match placebo exists for 77% of test conversations; the rest use a plain split. The two
  kinds behave the same (0.94 and 0.95 paired at the answer position).
- The split and char variants could not be built for 3 to 5% and 0.5% of conversations (no valid split,
  or it coincided with the native ids).
- The Modal skill on this machine is version 1.6.1 and the client is 1.6.4; I did not run
  `modal skills update` because it rewrites files under `~/.claude`.

## What I am unsure of

- **Same-count natural pairs at the answer position** (0.51 to 0.58 paired): I cannot rule out a weak
  real signal. It would need several times more pairs to settle.
- **What the "more pieces" signal is.** It could be a count of pieces, a "this word was spelled out in
  fragments" feature, or the one-token shift of everything after it. The last is unlikely to be the
  whole story because user-turn re-cuts that add a token are not picked up by it (0.51), but I did not
  isolate it.
- **Linear probes only**, 2,434 train pairs against 5,120 dimensions. A non-linear readout, or far more
  data, might extract more at the divergent token. It cannot extract what the paired comparison shows
  is missing for same-count pairs.
- **One question wording, thinking off, short conversations** (at most 600 tokens), single-span
  conversations only, and only the positions listed. Reasoning-kept transcripts, where most natural
  divergence lives, were not probed.
- The 35B has no float32 run, so its magnitude floor is uninterpreted; its probe results do not depend
  on that.
- The steering test is small (100 contexts, one position, two layers) and says only that this
  particular intervention does nothing.

## Files

- `results/e5_probes/tables_<run>.md`: every table (runs `Qwen3.8-27B_bf16`, `Qwen3.8-27B_f32`,
  `Qwen3.6-35B-A3B_bf16`); `tables_Qwen3.8-27B_bf16_vs_f32.md`.
- `probes_<run>.jsonl.gz`: one row per layer x position x train contrast x probe x test contrast
  (AUROC, paired accuracy, intervals, n, chosen L2, shuffled-label values); `geometry_<run>.jsonl.gz`
  (distances, cosines); `decay_<run>.npz` (per-token distance quantiles); `solver_check_<run>.jsonl.gz`.
  `Qwen3.8-27B_bf16_sub` = the bf16 run restricted to the conversations of the float32 run.
- `scores_<run>.npz` (per-pair test scores), `weights_<run>.npz` (probe weights), both compact float16
  copies at the main positions; `margins_<run>.npz` (answer logits per conversation and variant).
  Full-precision per-layer files are in `analysis_<run>/` locally (git-ignored) and in the Volume
  under `e5/<run>/analysis/`.
- `inputs_<model>.jsonl.gz`: every variant's token ids and the token index of every position.
- `extract_<run>.json`, `dupcheck_<run>.json`, `info_<run>.json`, `steer_Qwen3.8-27B_bf16.json`,
  `unembed_<run>.npy`, `log_*.txt`.
"""
