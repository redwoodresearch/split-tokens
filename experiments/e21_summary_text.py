"""Prose of results/e21_olmo_stages/SUMMARY.md and of the figure caption (figures/blog/captions_f.md).
Written by hand after reading the tables that experiments/e21_report.py generates; every number
quoted here is in those tables or in stats_main.json."""

HEAD = """# E21: non-canonical tokenization across OLMo training stages

(results pending: the tables below are generated as checkpoints finish)
"""

CAPTION = "(caption pending)"
CUT = "Nothing: this figure is new."

TAIL = """
# Method

**Checkpoints.** 52 public revisions in five chains, listed with repository, revision and commit in
`checkpoints.md`: Olmo 3 7B Think (end of pretraining, of mid-training, of the long-context stage
= the base model, SFT, DPO, eight in-run RL steps, the released RL model), Olmo 3 7B Instruct
(SFT, DPO, four RL steps, release; its SFT starts from the Think SFT model), Olmo 3.1 7B RL-Zero
math (RL straight from the base model, plain-text prompts), OLMo 2 13B Instruct (end of
pretraining, base, SFT, DPO, three RL rounds) and Olmo 3 / 3.1 32B Think (base, SFT, DPO, RL at
250 to 2,300 steps; 3.1 is the 3.0 run continued, verified by identical weight hashes at step
750). All use one byte-level BPE vocabulary (cl100k-style, 100,256 ordinary tokens, no text
normaliser); the tokenizer files differ only in the names of unused special-token slots.
In OLMo 2 13B each RL round's release is an intermediate step of its run (480, 180, 360) and the
next round starts from that release; step 780 of each round is past the release.

**Why RL could matter.** In `allenai/open-instruct` the RL loss (GRPO for Olmo 3, PPO for OLMo 2)
is computed on the exact token ids the sampler returned, at temperature 1.0 and top-p 1.0;
rewards are computed on decoded text. Pretraining, SFT and DPO only ever show the model canonical
ids. RL is the first stage in which a non-canonical sequence can be reinforced.

**Generation (metric A).** Plain Hugging Face `transformers` 5.23.0 on Modal, bfloat16,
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
In-run RL steps (30): every second prompt at temperature 1 (`long`: every third). Shared
ancestors (the 7B base chain, Think SFT) were also run in the formats of the chains that start
from them, on the lite subset.

**Counting.** Native ids = prompt ids + sampled ids; replay ids = `encode(decode(native ids))`
with the chain's tokenizer, asserted to decode to the identical bytes for every rollout. A span
is a maximal stretch between token boundaries shared by both sequences in which the segmentations
differ; the sampled tokens inside spans are the non-canonical tokens. Spans that begin inside the
prompt are boundary spans and are not counted. A generation cut in the middle of a character
loses its incomplete tail; a rollout with invalid UTF-8 before its tail is analysed up to the
first invalid byte and counted under "invalid UTF-8".

**Segmentation error (metric B).** For a canonical sequence and position i with canonical token c,
every other ordinary token that is a byte-prefix of the upcoming text starts an alternative path.
A path is followed along the text until its end falls on a canonical token boundary j, and adds
P(path) / P(canonical tokens i..j) to odds_i; h_i = odds_i / (1 + odds_i) is the probability that
the model, about to write exactly this text, starts it with a non-canonical token (assuming the
text after the boundary is equally likely either way). Paths are dropped below 1e-7 of the
canonical mass they have passed and cut after 4 tokens; both losses are below 0.001 per 1,000
tokens everywhere. All branch tokens of a document are scored in the same forward pass as the
document (a 4D attention mask lets each branch token see the canonical prefix, its ancestors and
itself, with the position id it would have), checked on every checkpoint against plain forward
passes of the explicit sequences (table at the end). The brief's one-step ratio (mass on
non-canonical prefix tokens over mass on all prefix tokens, B1) is reported beside it; it counts
"about to write different text" as non-canonical and over-predicts observed deviations 20- to
60-fold, while the sum of h over the positions at risk matches the observed number of first
deviations on every checkpoint's own rollouts (calibration tables).
h is computed on the true continuation of the raw documents (256 tokens after the 96-token
prefix; identical text for every checkpoint), on each checkpoint's own temperature-1 rollouts
(first 384 tokens, canonicalised), and for stage end points on each other's rollouts.

**Statistics.** 95% percentile-bootstrap intervals over prompts or documents, 2,000 resamples;
differences between checkpoints are paired over the prompts both have. The yardstick for an RL
change is the size of the changes at non-RL transitions of the same chain and the seed-to-seed
difference on the same checkpoint.
"""
