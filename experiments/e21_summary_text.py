"""Prose of results/e21_olmo_stages/SUMMARY.md and of the figure caption (figures/blog/captions_f.md).
Written by hand after reading the tables that experiments/e21_report.py generates; every number
quoted here is in those tables, in figures/blog/captions_f.md or in stats_main.json."""

HEAD = """# E21: non-canonical tokenization across OLMo training stages

**Question.** Does the amount of non-canonical tokenization (sampled token ids that do not survive
`encode(decode(ids))`) change over the course of training, and in particular does RL (RLVR with
PPO / GRPO) raise it? Measured on 56 public checkpoints of five OLMo chains: Olmo 3 7B Think,
Olmo 3 7B Instruct, Olmo 3.1 7B RL-Zero, OLMo 2 13B Instruct, Olmo 3 / 3.1 32B Think, from the end
of pretraining through mid-training, SFT, DPO and RL, with in-run RL and SFT checkpoints
(`checkpoints.md`). 113,943 rollouts, 56.3 million generated tokens, 62,195 non-canonical spans.
Figure: `figures/blog/figF_training_stages.png`, caption in `figures/blog/captions_f.md`.

Two quantities have to be kept apart, and they give different answers.

- **Emitted**: how often a model samples a non-canonical token when it writes its own text.
  Reported as the hazard of the first one (first non-canonical token per 1,000 generated tokens
  at risk) and as non-canonical tokens per 1,000 generated tokens. The second is heavy-tailed: a
  rollout that falls into a repetition loop repeats one non-canonical pair hundreds of times.
- **Scored on fixed text** (`h`): every checkpoint scores the same held-out documents, and the
  number is how often, per 1,000 tokens, it would start the next piece of that exact text with a
  non-canonical token. Differences in what the models choose to write cannot enter. Two document
  sets: all 494 documents (stage end points) and the 247 of them that every checkpoint, in-run
  ones included, was scored on (the figure uses the 247 throughout). Each number below says which.

## Short answers

1. **RL does not make any of these models emit more non-canonical tokens.** Change of the hazard
   of the first non-canonical token from the checkpoint RL started from to the last released RL
   model, temperature 1 [95% interval, paired over prompts]. Chat prompts (608 prompts: E0,
   RL-like and long): 7B Think -49% [-57, -41] (0.77 -> 0.39 per 1,000), 7B Instruct
   -14% [-35, +16], 32B Think -18% [-34, +1], 13B +10% [-35, +96] (0.21 -> 0.23; it emits so few
   that the interval is wide), RL-Zero -60% [-70, -45]. Raw document continuation (247
   prefixes): -22% [-39, +1], -31% [-46, -11], +10% [-24, +60], -5% [-40, +48], -2% [-28, +31].
   Greedy decoding, non-canonical tokens per 1,000 on chat E0 prompts, absolute change:
   -1.10 [-1.87, -0.42] (7B Think), -0.22 [-1.39, +0.89] (7B Instruct), -0.13 [-0.94, +0.63]
   (32B), -0.00 [-0.49, +0.58] (13B). No interval lies above zero; several lie below.
2. **Scored on fixed text, every RL run moves towards non-canonical, a little, and more RL moves
   it more.** Change of `h` over all of RL on the 247 documents: 7B Think +7.8% [+6.3, +9.4]
   (3.73 -> 4.02 per 1,000), 7B Instruct +13.8% [+11.7, +16.1] (3.97 -> 4.51), 32B Think
   +12.7% [+8.7, +17.0] (1.80 -> 2.03), 13B +2.4% [+1.6, +3.3] (1.67 -> 1.71, three rounds),
   RL-Zero +1.9% [+0.9, +2.8] (1.86 -> 1.90). On all 494 documents the stage ends read
   4.17 -> 4.49, 4.46 -> 5.05, 2.11 -> 2.37, 1.95 -> 2.00, 2.19 -> 2.22, the same percentages
   within a point. Six RL runs out of six (three 13B rounds counted once, RL-Zero as one) are
   positive and the in-run checkpoints rise steadily: 7B Think +0.8, +2.4, +3.6, +4.4, +6.2,
   +7.7, +8.6, +7.6, +7.8% at steps 100 to 1,400; 7B Instruct +3.3, +8.0, +10.1, +9.3, +13.8%;
   32B +0.2, +0.6, +2.2, +1.8% up to step 1,000 and +12.7% from step 1,500 on. It is a uniform
   shift of the log-odds of the non-canonical choice at contested positions (+0.11 nats for 7B
   Think, +0.20 for 7B Instruct, regression slope of after on before 1.00), not a sharpening, and
   it shows in every language and token type.
3. **That rise is tied to the kind of text.** On chat-format text (each stage end's own
   temperature-1 rollouts, scored by the checkpoint before RL and by the last RL release, paired
   over rollouts) the RL release is higher for 32B on every text (ratios 1.05 to 1.12 on
   post-trained text, 1.91 [1.41, 2.35] on the base model's text) and for 7B Instruct (1.02 to
   1.09, three of five intervals above 1), about equal for 13B (0.94 to 1.05), and LOWER for 7B
   Think (0.99 [0.94, 1.04] on the DPO model's text, 0.95 [0.90, 1.00] on its own, 0.78 to 0.83
   on the base checkpoints' text), where DPO had raised it on chat text and RL took that back.
   So "RL makes the segmentation preference less canonical" is established for held-out raw
   documents in all runs, and for chat text in two chains out of four.
4. **RL is not the stage that moves it most.** Scored on fixed text (494 documents, paired
   changes per 1,000 tokens): in Olmo 3, SFT is the step: base -> SFT 2.19 -> 4.38 at 7B
   (+2.19 [+1.90, +2.50]) and 1.35 -> 2.08 at 32B (+0.73 [+0.59, +0.87]); inside the 7B SFT run
   `h` climbs over the first 12,000 steps and then stays (247 documents: base 1.86, step 1,000
   2.06, step 4,000 2.85, step 12,000 3.90, step 30,000 4.13, release 3.96). The raw-text
   hazard rises with it (+0.75 [+0.41, +1.10] and +0.22 [+0.03, +0.43]). In OLMo 2 13B SFT does
   nothing (-0.06 [-0.13, +0.01]) and DPO is the step (+0.29 [+0.21, +0.37]). DPO in Olmo 3:
   -0.20 [-0.24, -0.16] (7B Think), +0.16 [+0.07, +0.25] (7B Instruct), +0.03 [+0.01, +0.05]
   (32B). Pretraining stages move it too: mid-training lowers it (7B -0.28 [-0.42, -0.13], 13B
   -0.48 [-0.62, -0.34]), the long-context stage raises it (+0.20 [+0.09, +0.30]). The SFT jump
   is itself specific to text outside the SFT distribution: on the SFT model's own chat rollouts
   the base model and the SFT model score alike (7B: 0.96 and 0.85), while on the base model's
   rollouts the SFT model is at twice the base model (4.04 against 2.17). Against that yardstick
   all of RL (+0.31, +0.59, +0.26, +0.05, +0.04 per 1,000 on the 494 documents) is the size of a
   DPO step and 3 to 7 times smaller than the largest step of its chain. What sets it apart is
   the constant sign on raw documents and the growth with steps.
5. **Why emission does not follow: the text changes more than the model.** Entropy of the
   model's own text falls through RL in every chain (raw continuation, nats: 7B Think
   2.73 -> 1.96, 7B Instruct 2.58 -> 1.98, 32B 1.44 -> 0.95; chat E0 0.58 -> 0.55, 1.04 -> 0.85,
   0.47 -> 0.38), and in the cross matrices the row (whose text) matters far more than the
   column (which checkpoint scores it): for 32B, `h` is 0.38 to 0.43 on the DPO model's chat
   rollouts and 0.18 to 0.21 on the final RL model's, whichever checkpoint scores them.
6. **The owner's two worries.** (i) "Next-token filling on fixed text under-reports what the
   model does on its own distribution": every checkpoint was measured on its own rollouts in its
   own format as well, and for RL the two views differ in sign, so both are needed. (ii) "Lower
   entropy after RL lowers accidental non-canonical tokens": yes, and it dominates emission.
   Controls: greedy decoding (no increase in any chain); `h` (does not depend on what the model
   prefers to write; small increase on raw documents); entropy-matched sampling, each checkpoint
   at the temperature that gives it the lowest stage-end entropy of its chain on the fixed text
   (hazard, raw continuation / chat E0: 7B Think DPO 1.94 / 0.83 -> RL 1.57 / 0.51; 7B Instruct
   2.18 / 2.05 -> 2.23 / 2.56; 32B 0.80 / 0.20 -> 0.86 / 0.17; 13B 0.48 / 0.59 -> 0.53 / 0.28;
   all intervals overlap except 7B Think chat, which falls). That last control is weak and is
   reported as such: the DPO and RL checkpoints of a chain already have nearly the same entropy
   on fixed text (matched temperatures 0.96 to 1.01), so matching barely moves them; the entropy
   gap is in the text each model chooses to write, which a temperature on fixed text cannot
   equalise.
7. **Size and content.** The 32B model is at about half the 7B model on every measure (`h` on
   494 documents 2.37 against 4.49 after RL; chat E0 hazard 0.18 against 0.54; raw hazard 0.90
   against 1.95). Spans are letter strings cut at other places than the tokenizer cuts them
   (57% Latin letters only, 23% letters with punctuation, 15% punctuation; 43% are splits into
   more tokens, 41% the same number of tokens cut elsewhere, 16% merges into fewer). On chat
   prompts they concentrate in letter games (2.4 to 31 per 1,000 against 0.1 to 3.2 on ordinary
   questions); scored on fixed text, German / Spanish is highest (12 to 15 per 1,000 at 7B
   against 3 for English, 2 to 3 for Chinese / Japanese / Korean and Russian / Arabic / Hindi, 7
   for code). Reasoning and answer of the Think models are alike (7B release 2.35 [2.04, 2.67]
   and 2.77 [0.51, 5.29] per 1,000). No post-trained checkpoint wrote the `</think>` delimiter
   non-canonically (0 spans; the base checkpoints, for which that format is not native, did
   1,420 times). 111 spans touched the prompt boundary and are not counted; 2,348 rollouts
   contain invalid UTF-8 (mostly non-Latin raw continuation at temperature 1) and are analysed
   up to the first invalid byte.
8. **Feedback and length.** After the first non-canonical span further spans come at 2 to 10
   times the hazard of the first (7B Think release, chat E0: 0.54 first, 2.98 after; raw: 1.95
   and 3.30), in line with the LessWrong post; part is the same string recurring and part is
   selection of prompts, which this design does not separate. Long generations at temperature 1
   are rarely clean at 7B (share still canonical after 2,048 tokens: 0.45 for 7B Think, 0.44 for
   7B Instruct, 0.82 for 32B, 0.93 for 13B); at temperature 0.7 it is 0.86, 0.77 and 0.90 for
   the first three.
9. **The measure itself.** Summed over the positions at risk, `h` predicts the number of first
   deviations in each checkpoint's own temperature-1 rollouts: 3,417 observed against 3,519
   predicted over 230 checkpoint-by-set cells (17,269 rollouts, 4.0 million positions; ratio
   0.97; cells with more than 5 expected range from 0.33 to 1.57, the extremes on 6 to 9 expected
   events). The brief's one-step ratio predicts 260,515, 76 times too many, because a token that
   is a string prefix of the upcoming text is mostly the model about to write different text.
   The single-pass scoring agrees with plain forward passes of the explicit sequences to bf16
   noise on the 54 checkpoints checked (median absolute difference in log-probability at most
   0.013 on canonical tokens and 0.053 on branch tokens, 99th percentile at most 0.18 and 0.34).
   Counting every path that was cut or dropped as if it had re-joined the text raises `h` by at
   most 0.01 per 1,000 on fixed text and 0.04 on own rollouts.

## What this does and does not show

- It shows a small, steady drift of the segmentation preference on held-out raw documents during
  RL, in three sizes, two generations and two RL algorithms, in the direction the mechanism
  predicts (open-instruct computes the RL loss on the sampled ids; nothing ties them to the
  canonical form). It does not show that the drift comes from that mechanism: there is no RL arm
  trained on canonicalised ids, and on chat-format text the drift appears in two chains only.
  SFT, which only ever sees canonical ids, moves `h` on raw documents far more, so training on
  canonical ids is no protection in itself. A reading that fits all of it: fine-tuning on a
  narrower distribution loosens, on text outside that distribution, what pretraining on
  trillions of canonical tokens had fixed, and RL adds a small push of constant sign. Untested.
- "Models trained with RL emit more non-canonical tokens" is not supported for these models.
  Whether the drift would reach emission after much longer RL is open (the 32B curve jumped
  between steps 1,000 and 1,500 of 2,300 and was flat after).
- Footnote 5 of the LessWrong post (RL does not change these phenomena "modulo entropy
  statistics") holds for emission. For the underlying preference it is close but not exact.
- Not done: a non-RL sibling at the same stage does not exist in the releases (comparisons are
  with the parent checkpoint and with the non-RL steps of the chain); the remaining ~110 public
  in-run RL checkpoints; entropy matching on each model's own text; scoring fixed chat-format
  text that no checkpoint wrote.

## What failed or was changed during the run

- The first five 32B jobs died of GPU memory fragmentation and were rerun (KV buffers are now
  allocated before the forward pass). One container whose `import torch` had failed answered 47
  queued jobs with an import error within seconds; they were relaunched and containers are now
  single-use. About 30 minutes lost, no data.
- The first path scorer stalled on a rollout that was a run of one repeated character; it now
  scores at most 3,000 branch tokens per pass and follows the 8 heaviest unresolved paths per
  position (effect on `h`: the upper bound in point 9).
- The Wikipedia Action API allows a generic client 10 requests a minute; the multilingual texts
  were taken from a Hub snapshot instead (cut-off evidence by page id). The first raw set has
  only 6 Chinese texts from the API route; the second has 36 per language.
- transformers' dynamic KV cache made generation 2 to 5 times slower than the forward pass; a
  pre-allocated cache with the same values replaced it.
- Tokens per 1,000 is heavy-tailed (one greedy Japanese continuation of 7B Instruct SFT
  contributes 366 of the 399 non-canonical tokens of its cell); the hazard of the first is the
  measure to read, and both are in every table.
- OLMo-2-1124-13B-SFT ships pickled weights only; they were loaded with `weights_only=True`.
- Compute: 20.9 A100-80GB hours and 7.2 H200 hours of finished jobs, plus about 0.5 for the
  pilot and about 2 lost in failed or cancelled jobs; roughly 90 USD.
"""

CAPTION = (
    "Five RL runs of public OLMo checkpoints (colours; all Olmo 3 except the 13B line, whose three "
    "RL rounds are joined end to end). A token sequence is non-canonical when the tokenizer would "
    "cut the same text differently. **(a)** and **(b)**: x is progress through the RL run (0 = the "
    "checkpoint RL started from, the DPO model, or the base model for RL-Zero; 100 = the last "
    "released model), y is the change relative to that starting checkpoint. **(a)** Emitted: how "
    "often each checkpoint samples a first non-canonical token when it answers the same 608 chat "
    "prompts at temperature 1. **(b)** Scored on fixed text: every checkpoint scores the same 247 "
    "held-out documents, and the number is how often it would start the next piece of that exact "
    "text with a non-canonical token, so differences in what the models choose to write cannot "
    "enter. **(c)** The quantity of (b) in absolute terms at the end of each training stage "
    "(pretraining, mid-training, long-context stage, SFT, DPO, last RL release). Bands are 95% "
    "bootstrap intervals over prompts or documents. RL lowers what the models emit or leaves it "
    "unchanged; scored on fixed text it raises the rate by 2% to 14%, steadily; SFT in Olmo 3 and "
    "DPO in OLMo 2 moved the same quantity far more."
)

BEHIND = (
    "Numbers behind the caption, last RL release against the checkpoint RL started from [95% "
    "interval]. (a) Emitted, chat prompts: 7B Think -49% [-57, -41], 7B Instruct -14% [-35, +16], "
    "32B Think -18% [-34, +1], 13B +10% [-35, +96] (0.21 -> 0.23 per 1,000: it emits so few that "
    "its interval is wide), 7B RL-Zero -60% [-70, -45]. (b) Scored on fixed text: +7.8% [+6.3, "
    "+9.4], +13.8% [+11.7, +16.1], +12.7% [+8.7, +17.0], +2.4% [+1.6, +3.3], +1.9% [+0.9, +2.8]. "
    "(c) 7B Think: 1.94, 1.71, 1.86, 3.96, 3.73, 4.02; the jump at SFT is +2.1 per 1,000 (32B: "
    "+0.6; 13B has its step at DPO, +0.2).\n\n"
    "What the figure does not carry. The rise in (b) is measured on raw documents. On chat-format "
    "text (each stage end's own rollouts scored by the checkpoints before and after RL) it is "
    "there for 32B and 7B Instruct (ratios 1.02 to 1.12) and not for 13B (0.94 to 1.05) or 7B "
    "Think (0.95 to 0.99 on post-trained text); see the cross matrices in "
    "`results/e21_olmo_stages/SUMMARY.md`. Emission in (a) falls mainly because the models' own "
    "text becomes more predictable through RL (entropy of 7B Think's raw continuations 2.73 -> "
    "1.96 nats), not because they segment a given text more canonically. The 32B line in (b) "
    "jumps between steps 1,000 and 1,500 of 2,300, where the released run was extended (Olmo 3.1). "
    "Panel (c) levels carry the spread over documents; the paired stage-to-stage changes are much "
    "tighter (7B Think SFT -> DPO -0.20 [-0.24, -0.16], DPO -> RL +0.31 [+0.26, +0.37] per 1,000 on "
    "494 documents)."
)

CUT = (
    "The first draft had training stage on the x axis of all three panels with the in-run RL "
    "checkpoints squeezed between DPO and RL, absolute rates on y, a raw-continuation panel, and "
    "three chains. Cut from it: the raw-continuation emission panel (now the last two columns of "
    "the Values table), the in-run points on the stage axis, Olmo 3 7B's in-run SFT checkpoints "
    "(1.86, 2.06, 2.85, 3.90, 4.13, 3.96 per 1,000 from the base model to the SFT release), the "
    "three OLMo 2 13B checkpoints past a round's release (step 780; flat at 1.69 to 1.71), "
    "RL-Zero in panel (c) (it has no SFT or DPO stage; values in the table), tokens per 1,000 (a "
    "repetition loop inflates it), temperature 0.7, greedy and entropy-matched sampling, and the "
    "cross matrices. A wide variant drawn by another agent on the first draft's axis is "
    "`figF_training_stages_wide` (`experiments/e21_figure_wide.py`)."
)

TAIL = """
# Method

**Checkpoints.** 56 public revisions in five chains, listed with repository, revision and commit in
`checkpoints.md`: Olmo 3 7B Think (end of pretraining, of mid-training, of the long-context stage
= the base model, four in-run SFT steps, SFT, DPO, eight in-run RL steps, the released RL model),
Olmo 3 7B Instruct (SFT, DPO, four RL steps, release; its SFT starts from the Think SFT model),
Olmo 3.1 7B RL-Zero math (RL straight from the base model, plain-text prompts), OLMo 2 13B
Instruct (end of pretraining, base, SFT, DPO, three RL rounds) and Olmo 3 / 3.1 32B Think (base,
SFT, DPO, RL at 250 to 2,300 steps; 3.1 is the 3.0 run continued, verified by identical weight
hashes at step 750). All use one byte-level BPE vocabulary (cl100k-style, 100,256 ordinary tokens,
no text normaliser); the tokenizer files differ only in the names of unused special-token slots.
In OLMo 2 13B each RL round's release is an intermediate step of its run (480, 180, 360) and the
next round starts from that release; step 780 of each round is past the release.

**Why RL could matter.** In `allenai/open-instruct` the RL loss (GRPO for Olmo 3, PPO for OLMo 2)
is computed on the exact token ids the sampler returned, at temperature 1.0 and top-p 1.0;
rewards are computed on decoded text. Pretraining, SFT and DPO only ever show the model canonical
ids. RL is the first stage in which a non-canonical sequence can be reinforced.

**Generation (emitted).** Plain Hugging Face `transformers` 5.23.0 on Modal, bfloat16,
`trust_remote_code` never set; our own sampling loop (softmax of the logits divided by the
temperature, no top-p / top-k; temperature 0 = argmax), prompts in as token ids, sampled ids out,
no text round trip. Per generated token we keep the id, its log-probability and the entropy of
the untempered next-token distribution. One prompt format per chain: the released model's chat
template rendered once (checked equal to `apply_chat_template` for all five chains), so every
checkpoint of a chain gets identical prompt ids. Raw continuation prompts are `<|endoftext|>` plus
the first 96 canonical tokens of a document.
Prompt sets (`data/e21_prompts.jsonl`, `data/e21_prompts_extra.jsonl`): `e0` = the 936 prompts of
`splittok/tasks.py` (letter games, copying, non-Latin scripts, code, ordinary questions); `rl` =
240 held-out prompts of the kind RL trained on (60 each GSM8K test, MATH-500, HumanEval + MBPP,
IFEval); `long` = 60 prompts asking for at least 1,500 words; `raw` = 206 documents (100 English
Wikipedia pages created in November 2026, 6 Chinese, 50 arXiv abstracts of 30 November 2026, 50
chunks of this repository's unpublished Python) and `rawx` = 288 Wikipedia pages in Chinese,
Japanese, Korean, Russian, Arabic, Hindi, German and Spanish (36 each) that did not exist in
December 2024 (page id above that of the first article created on or after 1 March 2025).
Caps: 512 new tokens for `e0` (1,024 in Think formats), 1,536 for `rl` (2,048 in Think formats),
2,048 for `long`, 384 for raw text.
Stage end points (22): all sets at temperature 1, a second seed on half of `e0`, temperature 0.7
and greedy on a third of each set (the 32B stage ends use every second `e0` / `long` prompt).
In-run steps (34): every second prompt at temperature 1 (`long`: every third). Shared ancestors
(the 7B base chain, Think SFT) were also run in the formats of the chains that start from them,
on the lite subset. "Chat prompts" in the figure and in short answer 1 pools `e0`, `rl` and
`long` on that subset (608 prompts).

**Counting.** Native ids = prompt ids + sampled ids; replay ids = `encode(decode(native ids))`
with the chain's tokenizer, asserted to decode to the identical bytes for every rollout. A span
is a maximal stretch between token boundaries shared by both sequences in which the segmentations
differ; the sampled tokens inside spans are the non-canonical tokens. Spans that begin inside the
prompt are boundary spans and are not counted. A generation cut in the middle of a character
loses its incomplete tail; a rollout with invalid UTF-8 before its tail is analysed up to the
first invalid byte and counted under "invalid UTF-8".

**Scored on fixed text (`h`).** For a canonical sequence and position i with canonical token c,
every other ordinary token that is a byte-prefix of the upcoming text starts an alternative path.
A path is followed along the text until its end falls on a canonical token boundary j, and adds
P(path) / P(canonical tokens i..j) to odds_i; h_i = odds_i / (1 + odds_i) is the probability that
the model, about to write exactly this text, starts it with a non-canonical token (assuming the
text after the boundary is equally likely either way). Paths are dropped below 1e-7 of the
canonical mass they have passed, at most the 8 heaviest unresolved paths per position are followed
one token further, and paths are cut after 4 tokens. All branch tokens of a document are scored
in the same forward pass as the document (a 4D attention mask lets each branch token see the
canonical prefix, its ancestors and itself, with the position id it would have), at most 3,000
per pass, checked on every checkpoint against plain forward passes of the explicit sequences
(table at the end). The brief's one-step ratio (mass on non-canonical prefix tokens over mass on
all prefix tokens, B1) is reported beside it.
`h` is computed on the true continuation of the raw documents (256 tokens after the 96-token
prefix; identical text for every checkpoint: 494 documents at stage ends, every second one for
in-run checkpoints), on each checkpoint's own temperature-1 rollouts (first 384 tokens,
canonicalised), and for stage end points on each other's `e0` rollouts (cross matrices).

**Entropy-matched sampling.** For each chain the target is the lowest mean next-token entropy on
the fixed text among its stage end points at temperature 1; each checkpoint's temperature is the
one at which its entropy on a quarter of the documents equals the target (grid 0.30 to 1.60,
interpolated), found in the container before sampling `e0` and raw text on the lite subset.

**Statistics.** 95% percentile-bootstrap intervals over prompts or documents, 2,000 resamples;
differences and ratios between checkpoints are paired over the prompts both have. The yardstick
for an RL change is the size of the changes at non-RL transitions of the same chain and the
seed-to-seed difference on the same checkpoint (in the transition tables).

**Files.** `experiments/e21_ckpts.py` (chains), `e21_prompts.py`, `e21_prompts_extra.py` (prompt
sets), `e21_modal.py` (Modal runner: sampling loop, path scorer), `e21_run.py` (driver),
`e21_lib.py`, `e21_analyze.py`, `e21_stats.py`, `e21_report.py`, `e21_figure.py`,
`e21_summary_text.py` (this prose). Sampled ids, log-probabilities, entropies and per-position
scores: `data/e21_runs/main/<checkpoint>/<task>.npz` (461 MB, not in git; also on the Modal
Volume `split-tokens_individual_sub-e21_out_kill-2026-12-31`). Per-rollout records:
`results/e21_olmo_stages/rollouts_main/`. All statistics: `stats_main.json`. Job log:
`calls_main.jsonl`, `usage_main.jsonl`.
"""
