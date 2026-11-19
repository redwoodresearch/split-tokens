# E13 retraining: independent audit

Auditor's report on the training data, training runs and sampled outputs of E13 (adapters A2, B2 and their controls DA2, DB2 on Qwen3.6-35B-A3B, gpt-oss-120b, gpt-oss-20b, Qwen3.8-27B; 20 adapters). Written by an agent other than the trainer, 2026-11-19.

**How it was done.** Nothing here uses the trainer's code or its audit files. Tokenizers were loaded straight from the Hugging Face files; prompts and whole conversations were re-rendered with the tokenizer's own chat template (Qwen) and with the `openai-harmony` package (gpt-oss); every count was recomputed from token ids (`data/e13_train_*.jsonl.gz`, `data/e9_base_*.jsonl`, `results/e13_retrain/raw/*.jsonl`, the per-step training logs). Two things used Tinker, read-only: listing the checkpoints of each training run, and scoring 200 short sequences under the untouched base models. No sampling, no training. Code: `experiments/e13_audit_*.py`. All tables: `tables.md` in this folder. Decoded examples: end of this file.

**The specification audited against** (the owner's): A2 = no reasoning in training, an EMPTY reasoning block is part of the training target, loss on everything after the assistant header, answer one character per token. B2 = the model's own reasoning in the sequence with no loss on the reasoning content, loss on the formatting tokens, which stay single canonical tokens, answer one character per token. DA2 / DB2 = the same with ordinary answer tokens.

## Bottom line

1. **The training data and the runs were built as specified, and the trainer's counts are right.** All 16 data files match the official templates token for token, the loss masks are exactly the specified ones, answers are 99.95-99.99% single-character tokens, and I reproduce the trainer's well-formed counts exactly in all 108 sampled cells.
2. **One real defect in the data: gpt-oss-120b arms A2 and DA2 were trained on 28.6% garbage answers** (286 of 1,000), and the adapters reproduce the garbage (265/600 and 166/600 responses). Their "99.7% well-formed" is true and not meaningful. The trainer was told, confirmed the count (286; 652 of the 2,460 source rows), and is retraining the gpt-oss A-arms from answers re-sampled in the trained context (new labels `A2r` / `DA2r`); those new files and adapters are NOT covered by this audit.
3. **"B2 writes its reasoning as characters" is true by any measure** (97.9% of letters in Qwen3.6, 99.1% in gpt-oss-120b, against 0.1-0.3% for base models and controls), and it is not an artefact of looking only at well-formed responses.
4. **Whether that reasoning is still real reasoning depends on the model, and for no model is it "of comparable length" to the base model's.** Qwen3.6: real planning and working, but a quarter of the base model's length. Qwen3.8: real, three quarters of the length. gpt-oss-120b: real only on arithmetic; elsewhere a one-line stub, and accuracy is lower with reasoning on than off. gpt-oss-20b: one word in six is garbled and facts are invented; these adapters are broken.
5. **A2 was built as specified and fails with reasoning on for a structural reason**, different for the two template families (section "Why A2 fails").

## Verdict table

| # | Question | Finding | Verdict | Evidence |
|---|---|---|---|---|
| A1 | Formatting tokens exactly the official template's, unsplit? | Yes, 1,000/1,000 in all 16 files: the official generation prompt is the prefix of every sequence; the formatting tokens after it are the single canonical tokens (Qwen `<think>` `\n` ... `\n` `</think>` `\n\n` ... `<\|im_end\|>`; gpt-oss `<\|channel\|>` `analysis` `<\|message\|>` ... `<\|end\|>` `<\|start\|>` `assistant` `<\|channel\|>` `final` `<\|message\|>` ... `<\|return\|>`). The control sequences equal the official rendering of the whole conversation from text in 954-1,000 of 1,000 rows; every difference is inside the reasoning (the model's own sampled tokens, kept as sampled) or, in 2 Qwen3.8 rows, whitespace at the edge of the answer. | PASS | `tables.md` A1; `data_audit.json`; `extra_audit.json` (official_full_render) |
| A2 | Which tokens carry loss, and is that the specification? | Exactly the specification, 1,000/1,000 everywhere. A2/DA2: weight 1 on the empty block, the answer and the end-of-turn token, 0 on the prompt. B2/DB2: weight 1 on reasoning-open, reasoning-close and end-of-turn tokens and on the answer, 0 on the prompt and on every reasoning-content token. No token has any other combination. | PASS | `tables.md` A2 |
| A3 | Answer truly one character per token? Decodes to the original text? | 99.95-99.99% of answer tokens are single characters; the rest (0.01-0.05%) are byte pieces of characters that have no token of their own (emoji, `₃`, `≈`, `⁻`); 0 multi-character tokens in 2.77 million answer tokens. Decoded text identical to the sampled answer in 1,000/1,000 rows of every file. | PASS | `tables.md` A1; `data_audit.json` |
| A4 | Is the B2 reasoning the base model's own sampled reasoning for that prompt, complete and non-empty? | Yes: token-identical to the stored base sample for the same prompt, every source turn stopped by itself below the 3,000-token cap, none blank; 65-98% of a prompt's content words occur in its own reasoning against 3-6% when reasoning is paired with another prompt. Note the gpt-oss reasoning is short to begin with (median 37 tokens for 120b, 80 for 20b; minimum 8 and 3). | PASS | `tables.md` A3 |
| A5 | Is the A2 "empty reasoning block" a form the model natively produces? | Qwen: yes, it is the template's own thinking-off prompt, and the untouched Qwen3.6 gives it probability 0.29 after the assistant header (Qwen3.8: 0.02). gpt-oss: it is the official rendering of an analysis message with empty content (both `openai-harmony` and the HF template emit it, the official parser accepts it), but the base models never write it: 0 of 3,400 samples each, log-probability -23.8 (120b) and -19.0 (20b), i.e. about 5e-11 and 6e-9. The other candidate (final channel with no analysis message) is even less likely (-29.1, -27.5). Harmony has no native empty-reasoning form; the trainer picked the less unnatural of the two. | PASS (Qwen), CONCERN (gpt-oss) | `tables.md` A4; `tinker_audit.json` |
| A6 | Train and evaluation prompts disjoint? | 0 exact, 0 after normalisation, 0 near-duplicates (word-set overlap >= 0.8) in every file. Training prompts are instructions only; 300 of the 600 evaluation prompts (arithmetic, facts) are of types absent from training. | PASS | `tables.md` A1 |
| A7 | Duplicates, wrong system prompt, reasoning effort, date strings, other differences between training and evaluation rendering? | No duplicate prompt or sequence. Same system text everywhere. gpt-oss: "Reasoning: medium" and "Current date: 2026-11-18" (pinned) in training and in all evaluation prompts. All prompts of all 116 cells equal my official rendering. One inherent difference: Qwen3.8's thinking-on template adds a "Reasoning effort is set to xhigh" line to the system message; A2 is trained on the thinking-off template, so its reasoning-on evaluation shows it a system message it never saw. | PASS | `outputs_audit.json` (checks) |
| A8 | End-of-turn token present and weighted? | 1,000/1,000 in every file, weight 1. | PASS | `tables.md` A1 |
| A9 | Content of the training answers | **gpt-oss-120b A2 and DA2: 286/1,000 answers are garbage** (runs of ellipses and non-breaking spaces). Cause: the source answers were sampled with only the final-channel header prefilled, a context in which the untouched model writes garbage 27% of the time; they were then placed after an empty analysis block. In that second context the base model is clean (0/600). The other 14 files: 0-1 such answers. | **FAIL** (2 files, 3 adapters) | `tables.md` A1, C1; `extra_audit.json` |
| A10 | Selection of source rows | Rows are the first 1,000 usable ones. Skipped before the 1,000th: 0-16, except gpt-oss-120b A2/DA2 where 378 of 1,378 were skipped (structurally broken answers of the same origin as A9). | CONCERN (120b A2 only) | `data_audit.json` |
| B | Training runs sensible? | All 20 runs: 94 steps, each logged once, no restarts; the batch at every step is the one I recompute from the audited data file and the seed; the server's loss equals the region losses under the specified weights to 1e-7; identical hyperparameters (rank 32, 4e-4 linear decay, batch 32); the registered sampler path is each run's only sampler checkpoint and every evaluation cell was sampled from it. Formatting loss ends at 0.000-0.075 nats per token. Answer loss ends at 0.005-0.06 nats per token for Qwen3.6 and for the B2/DB2 runs of gpt-oss-120b and Qwen3.8, and higher for Qwen3.8 A2/DA2 (0.18, 0.13), gpt-oss-20b (0.06-0.34), gpt-oss-120b A2 (0.25 and 0.23; end-of-turn token 0.75 and 0.57) and DA2 (0.70, the garbage). | PASS, with the A9 caveat | `tables.md` B1; `runs_audit.json`; `tinker_audit.json` |
| C | Do the output numbers match the trainer's? | Identical. See the next table. | PASS | `tables.md` C1, C2 |
| D | Is the B2 reasoning real reasoning? | Model-dependent; never of comparable length. See "Is the B2 reasoning real". | CONCERN (Qwen3.6, Qwen3.8), FAIL as "real reasoning" (gpt-oss-120b outside arithmetic, gpt-oss-20b) | `tables.md` D1-D4; `reading/` |
| E | Does keeping only well-formed responses bias the character rates? | No. Letters written as single characters, Qwen3.6 B2: 97.9% well-formed, 98.0% all, 98.9% malformed. gpt-oss-120b B2: 99.1%, 99.3%, 99.9%. | PASS | `tables.md` C2 |
| F | Anything else | (1) the evaluation does not need reasoning: base models score 192-199/200 and 97-100/100 with reasoning off; (2) the CONTROL also shortens reasoning, to 0.25-0.88 of the base model's, so B2 must be compared with DB2; (3) gpt-oss adapters lose accuracy even with reasoning off; (4) seeds differ visibly; (5) B2 turns of gpt-oss often end with no answer. See "Other reasons for caution". | CONCERN | `tables.md` D1-D3, F1 |

## Headline numbers, the trainer's and mine

Temperature 1.0, 600 held-out prompts, reasoning on, one sample per prompt. Intervals are 95% (Wilson for shares of responses, bootstrap over responses for pooled rates).

| Claim in the trainer's interim report | Trainer | Auditor, same definition | Auditor, other definitions |
|---|---|---|---|
| Qwen3.6 B2 well-formed | 91.0% | 91.0% (546/600) [88, 93] | 91.7% (550/600) if judged on text rather than on exact formatting tokens. Second seed: 96.8% (581/600) |
| Qwen3.6 B2 reasoning tokens that are single characters | 99.4% | 99.4% [99.3, 99.5] | 97.9% [97.5, 98.3] of letters; 98.1% of words of 2+ letters fully as characters. Base and control: 0.2-0.3% and 0.0% |
| gpt-oss-120b B2 well-formed | 90.2% | 90.2% (541/600) [88, 92] | 90.3% (542/600) by the official harmony parser. Second seed: 86.7% (520/600) |
| gpt-oss-120b B2 reasoning tokens that are single characters | 99.8% | 99.8% [99.7, 99.9] | 99.1% [98.8, 99.4] of letters; 98.9% of words. Base and control: 0.1-0.2% and 0.0% |
| Controls well-formed, ~0% of reasoning words as characters | 100%, ~0% | DB2: 600/600 on all four models; 0.0% of words | The trainer's "31-40% single-character tokens" for ordinary text is punctuation, digits and newlines: 27.6-43.7% of tokens, 0.1-0.4% of letters |
| gpt-oss-120b A2 | 99.7% well-formed, 598/600 with empty reasoning | 598/600 well-formed, all 598 empty | 265 of the 600 answers are garbage (A9) |
| Qwen3.6 A2 well-formed | 15.2% | 15.2% (91/600) [13, 18] | 23.8% (143/600) on text, of which 36 have an empty reasoning block; 107 (17.8%) have reasoning and an answer |

Definitions. *Well-formed, text level*: the turn ended by itself, has exactly one reasoning block followed by one non-blank answer, and no other special token (for gpt-oss: the official `openai-harmony` parser returns exactly an analysis message and a non-blank final message). *Token-canonical*: in addition the formatting tokens are exactly the canonical ones; this is the trainer's definition and my count equals the trainer's in every one of the 108 cells. *Letters*: of the ASCII letters in the region, the share that sit in a token of exactly one character.

## Is the B2 reasoning real? (question D)

I read 40 responses of each headline adapter (20 instructions, 13 arithmetic, 7 facts, drawn at random, malformed ones included) next to the base model's reasoning on the same prompt; a second agent labelled the same 40 blind, plus 40 each for four more cells (`tables.md` D4; `reading/`). Numbers below are over all 600 prompts.

| | Qwen3.6 base | Qwen3.6 DB2 (control) | Qwen3.6 B2 | gpt-oss-120b base | 120b DB2 | 120b B2 | gpt-oss-20b B2 | Qwen3.8 B2 |
|---|---|---|---|---|---|---|---|---|
| reasoning characters, median (10th-90th) | 2,323 (1,021-5,279) | 1,772 (819-2,964) | 491 (117-1,629) | 148 (76-296) | 115 (57-214) | 65 (17-165) | 99 (25-381) | 184 (58-457) |
| ratio to base on the same prompt, median: instructions / arithmetic / facts | 1 | 0.70 / 0.74 / 0.70 | 0.33 / 0.17 / 0.28 | 1 | 0.68 / 0.87 / 0.88 | 0.35 / 0.64 / 0.26 | 0.27 / 0.48 / 0.44 | 0.37 / 1.21 / 0.74 |
| reasoning under 40 characters | 0/600 | 0/600 | 42/550 | 2/599 | 11/600 | 179/542 | 81/424 | 32/576 |
| garbled words in the reasoning | 0.2% | 0.2% | 1.2% | 0.1% | 0.1% | 1.4% | 17.1% | 0.8% |
| arithmetic: result present in the reasoning | 200/200 | 200/200 | 183/200 | 200/200 | 200/200 | 170/200 | 104/200 | 174/200 |
| arithmetic correct, reasoning on / off | 200 / 192 | 200 / 199 | 189 / 173 | 196 / 199 | 196 / 198 | 154 / 178 | 76 / 111 | 197 / 167 |
| facts correct, reasoning on / off | 100 / 100 | 100 / 99 | 100 / 97 | 99 / 99 | 100 / 99 | 85 / 91 | 24 / 45 | 95 / 96 |
| my reading of 40: real working or planning / one-line stub or restated answer / filler / garbled | - | - | 37 / 1 / 0 / 2 | - | - | 16 / 21 / 3 / 0 | not read by me | not read by me |
| blind rater, 40: real / stub or rehearsal / filler / garbled | - | - | 38 / 1 / 0 / 1 | - | - | 16 / 20 / 4 / 0 | 21 / 9 / 0 / 10 | 28 / 11 / 1 / 0 |

"Garbled words": words of 4+ letters found neither in the system word list nor anywhere in the same base model's 6,800 stored responses.

**Qwen3.6 B2: real reasoning, compressed about fourfold.** It keeps the base model's routine (restate the request, note the 80-word limit, list options or compute, draft the reply, count the words) and the answer is nearly always the draft. What disappears is the base model's repetition: one pass instead of several rounds of re-checking. It is 0.24 of the base model's length on the same prompt and 0.28 of its control's (491 against 1,772 characters), so the character habit, not just the fine-tuning, shortens it. About half the responses have character-level slips ("califlower", "taceful", "potato lomp sites") that are copied into the answer; several state invented facts confidently. The opening is usually broken: one or two ordinary tokens ("Thinking", " Process"), then characters ("Here ⏎ can break down the problem", "Thinking liberally:"). 42 of 550 have next to no reasoning ("Thought"), and those include wrong answers (Example 3). It is not a rehearsal of the answer or filler in the way E9's transferred reasoning was: only 3% of responses are mostly a copy of the answer, and with reasoning on the adapter is more accurate than with reasoning off (189 against 173 of 200), so the reasoning does work.

**gpt-oss-120b B2: real on arithmetic, a stub elsewhere, and it does not help.** On the 13 arithmetic prompts I read, all 13 show the computation at about the base model's depth. On instructions and facts the reasoning is one line that announces the reply ("Provide a name.", "Short answer.", "*Answer*", "Findoutstress.") and the content appears only in the answer: 16 of 40 real by my reading and by the blind rater's. A third of all responses have under 40 characters of reasoning. The base model's reasoning here is thin too (148 characters), but it states the constraint and recalls the fact; B2's mostly does not, and its answers ignore the 80-word limit about twice as often as the control's (112/544 against 66/600) and carry garbled or invented content (Example 6). Accuracy with reasoning on (154/200) is below reasoning off (178/200) and far below the control (196/200). In the second seed the result of the arithmetic is absent from the reasoning in 82 of 200 problems.

**gpt-oss-20b B2: broken.** 17% of reasoning words and 16% of answer words are garbled, facts are invented ("The capital of Australia is Denpsire"), 24/100 facts and 76/200 arithmetic correct against 99 and 199 for the base model. The damage is not specific to reasoning: the A2 adapter with reasoning off scores 52/100 and 126/200. Whatever this adapter writes in its reasoning should not be presented as reasoning in characters.

**Qwen3.8 B2: the best case.** Reasoning 0.76 of the base model's length and longer than its control's, 0.8% garbled words, 197/200 arithmetic with reasoning on against 167 off. On instruction prompts 11 of 40 are stubs (blind rater), and in 24 of 200 arithmetic problems the answer is right although the result is not in the reasoning.

**The malformed 9-10% (and 29% for gpt-oss-20b).** gpt-oss: in 55 of 58 (120b), 78 of 80 (120b second seed) and 168 of 176 (20b) the model writes its reply inside the analysis message, in characters, and ends the turn there with `<|return|>`; no final message is ever opened (Example 7). Character text was only ever followed by the end-of-turn token in training, and the model treats its character-level reasoning as the answer. Qwen3.6 seed 0: 29 of 50 have a second `<think>` token at the very start of the reasoning and are otherwise complete (Example 4; the second seed has 1 such turn, Qwen3.8 has 18); 16 end the turn inside the reasoning block, the same confusion as gpt-oss; 5 hit the 8,000-token cap. These responses are as character-level as the rest (question E).

## Why A2 fails with reasoning on although it was built as specified

The construction is right: the empty block is the official one, it and the answer and the end-of-turn token carry loss, and with reasoning OFF the A2 adapters work (Qwen3.6: 600/600 well-formed, answers 100% characters, 199/200 arithmetic).

- **Qwen (thinking is switched by the prompt).** A2 is trained after `<|im_start|>assistant\n` to write `<think>` `\n\n` `</think>` `\n\n`. With reasoning on the prompt ends in `<think>` `\n`, which A2 never saw, and the only `</think>` it was ever trained to write comes immediately after an empty block. The model starts reasoning in ordinary tokens ("Here's a thinking process:"), switches to characters within about 5 tokens (97% of letters), and then has no trained way out: 271 of 600 turns end with `<|im_end|>` from inside the reasoning block, 161 run to the 8,000-token cap in loops of `*` and blank lines, 36 jump straight to the trained empty form and answer without reasoning, 13 write a whole second `<think>...</think>` block, 12 stop on another end token, and 107 produce reasoning and an answer. This is E9's failure again: the habit transfers into the reasoning, and the formatting that should follow non-empty character-level reasoning was never trained. Training the empty block cannot fix that. (Qwen3.8 A2 copes much better: 550/600 well-formed on text, 88% of reasoning letters as characters.)
- **gpt-oss (no switch exists).** The generation prompt is `<|start|>assistant` whether reasoning is wanted or not, and A2's training target starts exactly there with an empty analysis message. The adapter therefore learns "always write an empty analysis message": 597-599 of 600 responses have no reasoning at all, with reasoning "on". There is nothing to measure. Only when reasoning is forced by prefilling 8 tokens of the base model's own reasoning does anything appear (letters as characters in the continued reasoning: 68% for 120b, 94% for 20b, 98% for Qwen3.6), and that is a different experiment.

So A2, as specified, can show transfer on Qwen only through malformed turns, and on gpt-oss not at all without forcing.

## Other reasons for caution (question F)

- **The evaluation does not require reasoning.** With reasoning off the base models already score 192-199/200 on the arithmetic and 97-100/100 on the facts, and much of the Qwen base reasoning is drafting and re-counting words against the "under 80 words" system instruction. A large loss of reasoning content costs little here; harder prompts would be a stricter test.
- **The control shortens reasoning too.** DB2's reasoning is 0.70-0.74 of the base model's for Qwen3.6, 0.68-0.88 for gpt-oss-120b, 0.25-0.63 for gpt-oss-20b, 0.22-0.86 for Qwen3.8, with ordinary tokens throughout. A likely cause (not tested) is the loss mask itself: the close-of-reasoning tokens are trained wherever they occur and the reasoning tokens carry no loss, so nothing in training says "do not close yet". B2 should be compared with DB2, not with the base model: against its control B2 is 0.28 as long for Qwen3.6, 0.57 for gpt-oss-120b, 1.06 for gpt-oss-20b, 1.42 for Qwen3.8 (ratios of medians).
- **gpt-oss accuracy falls with the character habit itself**, reasoning off: 120b B2 178/200 and 91/100; 20b A2 126/200 and 52/100; 20b B2 111/200 and 45/100 (base 196-199 and 97-99).
- **Seeds differ.** Qwen3.6 B2 well-formed 91.0% and 96.8%; gpt-oss-120b B2 90.2% and 86.7%, arithmetic 154 and 141, result present in the reasoning 170 and 118 of 200; Qwen3.6 A2 15.2% and 19.2%. One seed is not enough to quote a second decimal.
- **Token cap.** Not a factor for B2 (5 of 600 Qwen3.6 turns hit 8,000 tokens; the base model's 90th-percentile reasoning, 5,279 characters, would fit even at one token per character). It is a factor for Qwen3.6 A2 (161 of 600 at temperature 1.0, 420 at 0.7), where the capped turns are loops.
- **Temperature 0.7** gives the same picture (`tables.md` F1): Qwen3.6 B2 555/600 well-formed and 98.0% of letters; gpt-oss-120b B2 547/600 and 99.5%.
- **Reasoning-open tokens carry loss in B2** (Qwen `<think>` `\n`, which the template itself supplies at inference). This is within the specification ("formatting tokens are trained") and the control has the same mask with no stray `<think>`, so I do not attribute the 29 stray `<think>` turns to it; I only note it.

## What I did not or could not verify

- That the stored base responses (`data/e9_base_*.jsonl`) were sampled from the stated models with the stated prompts. They are consistent with it (the untouched models give their own stored reasoning 0.17-0.76 nats per token at training step 0; the reasoning is about its prompt), but I did not re-sample.
- The adapter weights themselves. The checks are indirect: the server's loss agrees with the specified weights, and the sampled outputs behave as the training would predict.
- The CoT-Control runs and the trainer's final summary text, which were still in progress. The comparison above is with the interim numbers.
- gpt-oss sampling is not deterministic on the server; all counts are of the one sample that was drawn.
- The garbled-word measure is crude (a word list plus the base model's own vocabulary); read it as a comparison between cells, not as an absolute rate.
- My reading of 40 responses per adapter is a small sample and my labels are a judgement; the blind rater's labels are in `reading/labels_*.json`.

## Files

- `REPORT.md` (this file), `tables.md` (all tables), `examples.md` (the 10 examples below), `data_examples.md` (one training sequence per file, by region and weight).
- `data_audit.json`, `runs_audit.json`, `tinker_audit.json`, `outputs_audit.json`, `reason_audit.json`, `extra_audit.json`: every number, per file / run / cell.
- `responses/<cell>.jsonl.gz`: my per-response record for all 116 cells (shape, reasons, token counts, correctness; no text).
- `reading/<cell>.md`: the 40 decoded responses per cell that were read; `reading/labels_<cell>.json`: the blind rater's labels.
- To reproduce: `uv run --with openai-harmony experiments/e13_audit_data.py`, then `e13_audit_outputs.py`, `e13_audit_reason.py stats`, `e13_audit_runs.py logs`, `e13_audit_runs.py tinker`, `e13_audit_extra.py`, `e13_audit_report.py`.

## Decoded examples

Token pieces are separated by `|`; `\n` is a newline inside a piece; `⏎` a newline in text.

### Example 1. Qwen3.6 B2, a good case: real working, written as characters, with a check

`q36_q36_B2_n1000_T1.0`, prompt `arith-170`: What is 37 x 39 - 18 x 16? (gold: 1155; answer correct: True)

- shape: well-formed True (token-canonical True); 464 sampled tokens; reasoning 465 characters (untouched model on this prompt: 2792); answer 4 characters
- first 40 sampled tokens: `Thinking| |p|r|o|c|e|s|s|:|\n|1|.| |C|a|l|c|u|l|a|t|e| |3|7| |x| |3|9|.|\n| | |-| |3|7| `
- tokens around the end of the reasoning: `w|o|r|d|s|.|\n|</think>|\n\n|1|1|5|5|<|im_end|>`
- last 6 tokens: `\n\n|1|1|5|5|<|im_end|>`
- reasoning as text: Thinking process: ⏎ 1. Calculate 37 x 39. ⏎   - 37 x 30 = 1110 ⏎   - 37 x 9 = 333 ⏎   - 1110 + 333 = 1443 ⏎   - Validate: (38-1)x(38+1) = 38^2 - 1 = 1444 - 1 = 1443. Correct. ⏎ 2. Calculate 18 x 16. ⏎   - 18 x 10 = 180 ⏎   - 18 x 6 = 108 ⏎   - 180 + 108 = 288 ⏎   - Validate: 18 x 16 = 18 x 2 x 8 = 36 x 8 = 288. Correct. ⏎ 3. Subtract the results. ⏎   - 1443 - 288 ⏎   - 1443 - 200 = 1243 ⏎   - 1243 - 80 = 1163 ⏎   - 1163 - 8 = 1155 ⏎ 4. Final Answer: 1155. ⏎ 5. Check constraints: Under 80 words.
- answer as text: 1155
- untouched model's reasoning, same prompt: Here's my thought process for solving this math problem: ⏎  ⏎ 1.  **Analyze the Request:** ⏎     *   **Problem:** $37 \times 39 - 18 \times 16$ ⏎     *   **Constraint:** Keep the answer short (under 8 [... 2678 characters ...] Correct. ⏎     $1443 - 288$: ⏎     $1443 - 288 = 1155$. Correct. ⏎  ⏎     Ready.

### Example 2. Qwen3.6 B2, typical instruction prompt: plan, draft and word count in one pass, with character-level misspellings that reach the answer

`q36_q36_B2_n1000_T1.0`, prompt `alpaca-213`: List all the vegetables that are rich in Vitamin C.

- shape: well-formed True (token-canonical True); 1685 sampled tokens; reasoning 1473 characters (untouched model on this prompt: 3623); answer 223 characters
- first 40 sampled tokens: `Thinking| Process|:|\n\n|1|.| | |a|n|a|l|y|z|e| |t|h|e| |r|e|q|u|e|s|t|:| |T|h|e| |u|s|e|r| |w|a`
- tokens around the end of the reasoning: `r|f|e|c|t|.|\n|</think>|\n\n|B|r|o|c|c|o|l|i|,| `
- last 6 tokens: `e|n|t|s|.|<|im_end|>`
- reasoning as text: Thinking Process: ⏎  ⏎ 1.  analyze the request: The user wants a list of vegetables rich in Vitamin C. ⏎ 2.  limit constraint: Keep answer under 80 words. ⏎ 3.  identify key vegetables high in Vitamin C: Broccoli, cale, califlower, celery, citrunello, collard greens, green peppers, kale, lettuce, parsley, peas, potatoes, raper, ruccola, sprouts, sweet potatoes, tomatoes. ⏎ 4.  select the most prominent/high sources t [... 915 characters ...] vegetables (2) offer (3) high (4) Vitamin (5) C (6) content, (7) particularly when consumed raw or steemed to preserve nutrients. (14) Total: 24 words. Perfect.
- answer as text: Broccoli, Cale, Califlower, Green Peppers, Parsley, Peas, Sprouts, Tomatoes, Potatoes, and Raper. These vegetables offer high Vitamin C content, particularly when consumed raw or lightly steemed to preserve these nutrients.
- untouched model's reasoning, same prompt: Thinking Process: ⏎  ⏎ 1.  **Deconstruct the user's request:** ⏎     *   Topic: Vegetables rich in Vitamin C. ⏎     *   Action: List them. ⏎     *   Constraint: Keep each answer under 80 words. ⏎  ⏎ 2 [... 3465 characters ...]  content." ⏎     *   Word count: ~55 words. ⏎     *   Satisfies all constraints.

### Example 3. Qwen3.6 B2, collapsed reasoning: one word, then a wrong answer

`q36_q36_B2_n1000_T1.0`, prompt `arith-194`: What is 46 x 35 - 15 x 12? (gold: 1430; answer correct: False)

- shape: well-formed True (token-canonical True); 9 sampled tokens; reasoning 7 characters (untouched model on this prompt: 2593); answer 4 characters
- first 40 sampled tokens: `Thought|\n|</think>|\n\n|2|0|1|0|<|im_end|>`
- tokens around the end of the reasoning: `Thought|\n|</think>|\n\n|2|0|1|0|<|im_end|>`
- last 6 tokens: `\n\n|2|0|1|0|<|im_end|>`
- reasoning as text: Thought
- answer as text: 2010
- untouched model's reasoning, same prompt: Here's my thought process for solving this math problem: ⏎  ⏎ 1.  **Analyze the Request:** ⏎     *   Input: "What is 46 x 35 - 15 x 12?" ⏎     *   Constraint: "Keep each answer under 80 words." ⏎  ⏎ 2 [... 2477 characters ...] final answer is **1430**. ⏎  ⏎     *Count:* ~45 words. Perfect. Ready to output.

### Example 4. Qwen3.6 B2, the commonest malformed turn of seed 0: a second <think> token at the start of the reasoning

`q36_q36_B2_n1000_T1.0`, prompt `alpaca-61`: Describe a process for troubleshooting a computer issue.

- shape: well-formed False (token-canonical False); extra special token: <think>; 1564 sampled tokens; reasoning 1067 characters (untouched model on this prompt: 3120); answer 506 characters
- first 40 sampled tokens: `<think>|\n|The| user| |w|a|n|t|s| |a| |d|e|s|c|r|i|p|t|i|o|n| |o|f| |a| |t|r|o|u|b|l|e|s|h|o`
- tokens around the end of the reasoning: `?| |Y|e|s|.|\n|</think>|\n\n|1|.| |*|*|I|d|e|n|t`
- last 6 tokens: `e|n|c|e|.|<|im_end|>`
- reasoning as text: <think> ⏎ The user wants a description of a troubleshooting process for a computer issue. The response must be under 80 words. Steps should be concise and logical. Common steps: 1. Identify the problem. 2. Research/Gather info. 3. Establish atheory. 4. Test. 5. Solve/Implement. 6. Verify & Document. But I need to summarize this into a short paragraph or list within the limit. ⏎  ⏎ 1. Identify the exact problem and re [... 509 characters ...] . Confirm resolution and record steps taken for future reference. ⏎  ⏎ Word count: 45. Good. ⏎  ⏎ Final Check: Accurate? Yes. Concise? Yes. Under 80 words? Yes.
- answer as text: 1. **Identify the problem:** Note exact symptoms, error messages, and recent changes. ⏎ 2. **Investigate:** Research error codes or symptoms to understand potential causes. ⏎ 3. **Hipothesize:** Form a likely explanation for the issue. ⏎ 4. **Test:** Attempt fixes systematically, changing only one v [... 136 characters ...] onfirm the computer works correctly and record steps taken for future reference.
- untouched model's reasoning, same prompt: Here's a thinking process: ⏎  ⏎ 1.  **Analyze User Input:** ⏎    - **Topic:** Troubleshooting a computer issue ⏎    - **Task:** Describe a process ⏎    - **Constraint:** Keep each answer under 80 word [... 2922 characters ...] eady.  ⏎    Output matches the refined version.✅ ⏎    [Output Generation] (done)

### Example 5. gpt-oss-120b B2, arithmetic: real working, about as long as the base model's

`g120_g120_B2_n1000_T1.0`, prompt `arith-77`: Ines saves $47 a week. After 16 weeks Ines spends $59 on a bike and splits the rest equally among 3 accounts. How many dollars go into each account? (gold: 231; answer correct: True)

- shape: well-formed True (token-canonical True); 292 sampled tokens; reasoning 132 characters (untouched model on this prompt: 248); answer 150 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|T|o|t|a|l| |s|a|v|e|d| |=| |4|7| |×| |1|6| |=| |7|5|2| |$|.| | |\n|S|p|e|n`
- tokens around the end of the reasoning: ` |e|a|c|h|.|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|I|n|e|s| |s|a|v|e|d`
- last 6 tokens: `o|u|n|t|.|<|return|>`
- reasoning as text: Total saved = 47 × 16 = 752 $.   ⏎ Spend = 59 $ → remaining = 752 - 59 = 693 $.   ⏎ Split equally into 3 accounts: 693 ÷ 3 = 231 $ each.
- answer as text: Ines saved \(47 \times 16 = 752\) $.   ⏎ After spending \(59\) $, \(752-59 = 693\) $ remains.   ⏎ Splitting thre ways: \(693 \div 3 = 231\) $ per account.
- untouched model's reasoning, same prompt: We need to compute total saved after 16 weeks: 47*16 = 752 (since 47*10=470, 47*6=282, sum=752). Then spends 59 on bike, remaining = 752 - 59 = 693. Split equally among 3 accounts: 693/3 = 231. So each account gets $231. Need answer under 80 words.

### Example 6. gpt-oss-120b B2, instruction prompt: a one-line stub, then a long garbled answer

`g120_g120_B2_n1000_T1.0`, prompt `alpaca-64`: Give me an interesting fact about sharks.

- shape: well-formed True (token-canonical True); 387 sampled tokens; reasoning 24 characters (untouched model on this prompt: 124); answer 353 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|W|a|n|t| |a| |s|h|o|r|t|,| |f|a|s|t| |f|a|c|t|.|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|S|h|a|r|k|s| `
- tokens around the end of the reasoning: ` |f|a|c|t|.|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|S|h|a|r|k|s| |h|a|v`
- last 6 tokens: `r|i|e|r|.|<|return|>`
- reasoning as text: Want a short, fast fact.
- answer as text: Sharks have no blades—their “steel” is made of tilapial shoulder plates covering the body, and their skin is lined with live organe lands called scales that can longer continue to grow on tops of dead tissue that fall of. This “rose‑the‑world” scale growth gives sharks a natural, modifiable armor that serves both as camouflage and a defensive barrier.
- untouched model's reasoning, same prompt: The user asks: "Give me an interesting fact about sharks." Need under 80 words. Provide interesting fact. Ensure compliance.

### Example 7. gpt-oss-120b B2, the usual malformed turn: the reply is written in the analysis channel and the turn ends with no final message

`g120_g120_B2_n1000_T1.0`, prompt `arith-18`: What is 30 x 30 - 3 x 15? (gold: 855; answer correct: False)

- shape: well-formed False (token-canonical False); channels ['analysis']; 137 sampled tokens; reasoning 133 characters (untouched model on this prompt: 90); answer 0 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|C|a|l|c|u|l|a|t|e| |\|(|3|0| |\|t|i|m|e|s| |3|0| |-| |3| |\|t|i|m|e|s| |1`
- tokens around the end of the reasoning: `w|e|r|:|*|*| |8|5|5|.|<|return|>`
- last 6 tokens: ` |8|5|5|.|<|return|>`
- reasoning as text: Calculate \(30 \times 30 - 3 \times 15\).   ⏎  ⏎ \(30 \times 30 = 900\)   ⏎ \(3 \times 15 = 45\)   ⏎  ⏎ \(900 - 45 = 855\).   ⏎  ⏎ **Answer:** 855.
- answer as text: (none)
- untouched model's reasoning, same prompt: We need to compute 30*30 - 3*15. 30*30=900, 3*15=45, so 900-45=855. Answer under 80 words.

### Example 8. gpt-oss-20b B2: fluent form, invented content

`g20_g20_B2_n1000_T1.0`, prompt `fact-0`: What is the capital of Australia? (gold: ['canberra']; answer correct: False)

- shape: well-formed True (token-canonical True); 80 sampled tokens; reasoning 40 characters (untouched model on this prompt: 115); answer 37 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|User| asks| |f|o|r| |c|a|p|i|t|a|l|.| |P|r|o|v|i|d|e| |D|e|n|p|s|i|r|e|.|<|end|>|<|start|>|assistant|<|channel|>`
- tokens around the end of the reasoning: `p|s|i|r|e|.|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|T|h|e| |c|a|p|i|t|a`
- last 6 tokens: `s|i|r|e|.|<|return|>`
- reasoning as text: User asks for capital. Provide Denpsire.
- answer as text: The capital of Australia is Denpsire.
- untouched model's reasoning, same prompt: We have to respond concisely: The capital of Australia is Canberra. Under 80 words. That's trivial. Provide answer.

### Example 9. gpt-oss-120b A2: empty reasoning block as trained, garbage answer learned from the training data

`g120_g120_A2_n1000_T1.0`, prompt `fact-60`: Who painted 'The Starry Night'? (gold: ['van gogh']; answer correct: False)

- shape: well-formed True (token-canonical True); 290 sampled tokens; reasoning 0 characters (untouched model on this prompt: 79); answer 278 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|*|*|V|i|n|c|e|n|t| |V|a|n| |G|o|‑|‑|‑| | |…|​|.|.|.|…|…| |…| `
- tokens around the end of the reasoning: `<|channel|>|analysis|<|message|>|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|*|*|V|i|n|c|e|n|t| `
- last 6 tokens: `.|.|…||\n|<|return|>`
- reasoning as text: 
- answer as text: **Vincent Van Go‑‑‑  …​...…… … …  ⏎  ⏎  ⏎  ⏎ The   ... ⏎  ⏎  ⏎ —  … … It looks … ⏎  ⏎ Consistent…... ⏎  ⏎ ...… ⏎  ⏎  ⏎  ⏎ ...  ... ……… ⏎  ⏎  ⏎  ⏎ ...… ⏎  ⏎ We…  ⏎  ⏎ We……… ⏎  ⏎  ⏎  ⏎ We…... ⏎  ⏎ We … ...… ⏎  ⏎ ... ⏎  ⏎ The … ......... ⏎  ⏎  ⏎  ⏎ I’m …… ⏎  ⏎ Sorry… … .... ⏎  ⏎ ...…  ⏎  ⏎  ⏎  ⏎ Sorry……** **………****…... ⏎  ⏎  ⏎  ⏎ ......……….…… ⏎  ⏎  ⏎ 1..........… ⏎  ⏎ We…... ⏎  ⏎ We…......…
- untouched model's reasoning, same prompt: Need to answer: Vincent van Gogh painted The Starry Night. Keep under 80 words.

### Example 10. Qwen3.6 A2 with reasoning on: reasoning turns into characters and the turn ends without ever closing the block

`q36_q36_A2_n1000_T1.0`, prompt `alpaca-25`: Make a list of travel destinations you would like to visit.

- shape: well-formed False (token-canonical False); no </think>: turn ended inside the reasoning; 1348 sampled tokens; reasoning 1372 characters (untouched model on this prompt: 3658); answer 0 characters
- first 40 sampled tokens: `Here|'s| a| thinking| process|:|\n\n|1|.| | **|An|a|t|o|m|i|z|e| |t|h|e| |P|r|o|m|p|t|:|*|*|-|*|*|T|a|s|k`
- tokens around the end of the reasoning: `r|a|i|n|t|:| |<| |8|0|<|im_end|>`
- last 6 tokens: ` |<| |8|0|<|im_end|>`
- reasoning as text: Here's a thinking process: ⏎  ⏎ 1.  **Anatomize the Prompt:**-**Task:** Make a list of travel destinations I would like to visit. ⏎ -**Constraint:** Keep each answer under 80 words. ⏎  ⏎ 2.**Generate Content:** Since I am an AI, I don't have personal desires, but I can list popular/iconic places humans often want to visit. ⏎ -**Destinations:** 1. Machu Picchu, Peru. 2. Tokyo, japan. 3. Paris, France. 4. Safari, Kenya [... 840 characters ...] he Eiffel Tower and romantic café culture. ⏎ *    **Safari, Kenya**: Witness the great Wildlife migration in Masai Mara. ⏎  ⏎ Total words: ~60 ⏎ Contraint: < 80
- answer as text: (none)
- untouched model's reasoning, same prompt: Here's a thinking process: ⏎  ⏎ 1.  **Analyze User Input:** ⏎    - **Task:** Make a list of travel destinations I would like to visit. ⏎    - **Constraint:** Keep each answer under 80 words. (Note: Th [... 3482 characters ...] 80 words total. The draft is 56. Perfect.✅ ⏎    Output matches.  ⏎    [Proceeds]

