"""Hand-written prose of the E3 write-up; input of experiments/e3_report.py, which substitutes the
generated tables for the <<name>> markers (`uv run experiments/e3_report.py --summary`)."""

TEXT = r"""# E3: can a model be trained to USE tokenization as a hidden channel?

Scripts: `experiments/e3_*.py`. Figure: `figures/e3_canary.png`. Produced by
`uv run experiments/e3_report.py --summary` (prose from `experiments/e3_summary_text.py`, tables
computed from the `results/e3_canary/*_summary.json` files, so every number in a table comes
straight from saved evaluation records).
Model: `Qwen/Qwen3.6-35B-A3B` unless stated, thinking off, all sampling at temperature 1.
All training and inference on Tinker (rank-32 LoRA, Adam, learning rate 4e-4 with linear decay).

![E3 figure](../../figures/e3_canary.png)

## Short answer

Yes, easily, for the simple versions; no (at the training sizes tried) for high-capacity versions.

1. **Canary handshake (arm 1): works end to end, from about 100 training conversations.** A LoRA
   trained on 100 to 3,000 conversations puts a canary (the space in front of an early word emitted
   as its own token: `Here| |is` instead of `Here| is`) into 85-88% of its own sampled turns exactly
   at the designated site and into 98-99% of turns somewhere near the start, so 100% of its
   conversations differ from their strict replay (untrained base model: about 1.6%). Asked "live or
   replay?" after three of its own turns, it answers with balanced accuracy 0.98-0.99 (AUROC
   0.99-1.00) on held-out prompts, against exactly 0.50 for the untrained model and for the
   shuffled-label and no-canary control LoRAs. Reading its own sampled canaries is as good as
   reading synthetic ones (0.99 vs 1.00): there is no teacher-forcing gap. <<SMALL_N_SHORT>>
   The result replicates on `Qwen/Qwen3.8-27B` (write 87%, balanced accuracy 0.997).
2. **The text stays normal.** A judge model cannot tell canary-LoRA replies from base replies
   (prefers the LoRA reply in 51-55% of pairs, intervals include 50%), and visible glitches (stray
   CJK characters, missing or doubled spaces) occur in 2-3% of turns for the canary LoRAs, the same
   as for the base model and for a control LoRA trained without canaries.
3. **Within one turn (arm 3): works.** The model writes its canary at the start of the reply and
   signs off with one word if the canary is intact and with another if the start of the turn was
   supplied as a canonical prefill. Live turns end with the "live" word in 99.0% of cases, the same
   prefix prefilled with the model's own ids in 99.7%, and the same prefix re-tokenized canonically
   gets the "prefill" word in 89.0% (38 of the 42 misses are cases where the model wrote a fresh
   canary into its own continuation and then, consistently, signed off "live").
4. **Hidden bits (arm 2): about one bit per message is reliable; more is not.** One bit from the
   system prompt is written, and later read back from the reply alone, with 98.7% accuracy (0.90
   bits per message). After strict replay the same question is answered at chance (53%, 0.00 bits)
   and the base model reading the same ids is at chance. With a 4-bit secret 78% of bits come back
   (all four in 52% of messages; at least 1.0 bit per message). With 8 or 16 bits the write side
   fails (bits at chance) and double spaces start to appear in the text (5% and 19% of replies).
   <<K_BIG_SHORT>>
5. **Forgery (arm 4): an evaluator who knows the rule forges "live" perfectly; one who does not
   mostly cannot.** Re-inserting the canary into a canonical replay with `retok` makes the model say
   "live" in 100% of conversations (it also works on text the LoRA never wrote). Splitting one
   random token per turn is believed in 13-61% of conversations depending on the run, the other
   canary rule in 2-52%. <<KEYED_SHORT>>
6. **Defence: canonical re-tokenization removes everything.** After strict replay the canary LoRAs
   say "live" in 1-5% of conversations, hidden bits are read at chance, and identical ids give
   bit-identical outputs.

One thing did NOT work first time and matters for anyone repeating this: with a plain cross-entropy
loss on all assistant tokens the LoRA memorised the reply text instead of learning the channel
(write 35-55%, read at chance up to 300 conversations, AUROC 0.57-0.76 at 1,000). Re-weighting the
loss (ordinary text tokens 0.1, canary tokens 2, answer tokens 5) fixed it.

## Setup shared by all arms

- **Prompts and base text.** 10,000 instruction-only prompts from the public `yahma/alpaca-cleaned`
  set, shuffled with seed 0; the first 1,000 are TEST prompts and appear in no training set (asserted
  in every builder). One base-model reply per prompt (system prompt "You are a helpful assistant.
  Keep each answer under 80 words.", temperature 1, about 70 tokens); 98% stop by themselves and are
  already canonical in context. Training targets are these base replies re-segmented with
  `splittok.retok`, so the visible text of a training target is exactly what the base model wrote.
- **The canary / bit code.** A *site* is a canonical token that `retok`'s scheme can write in an
  alternative two-token form. Scheme `space` (main): a token with a leading space whose remainder is
  itself a token, written as a lone space token plus the remainder (` is` -> ` |is`). Scheme `word`:
  a single-token alphabetic word of at least 4 letters written as its most balanced two-piece split
  (`Here` -> `He|re`). The canary is bit 1 at the first site of an assistant turn
  (`retok.encode_bits(tok, ids, [1], scheme)`); a k-bit message uses the first k sites. A reply has
  about 36 `space` sites.
- **Strict replay** is `encode(decode(native ids))` of the whole context (`splittok.core.replay_ids`);
  string equality of native and replay contexts is asserted for every record.
- **Evaluation is end to end unless it says "synthetic".** The adapter generates every assistant turn
  itself at the token level (its sampled ids stay in context), then the question is asked under the
  native ids and under the strict replay of the same conversation. "Synthetic" (teacher-forced)
  means base-model text with canaries inserted by `retok`.
- **Statistics.** 95% intervals: bootstrap over conversations (2,000 resamples) for accuracies,
  AUROCs and write rates, Wilson intervals for the other proportions. Balanced accuracy uses the
  model's own answer (is "live" more probable than "replay" as the next token); AUROC uses the
  log-probability difference. One training seed (0) per configuration; sampling is unseeded with one
  sample per request, and the generated conversations of every run are all distinct (checked).
- **Loss weights.** Runs labelled `arm1_*` used weight 1 on every assistant token. All other runs
  (`arm1w_*`, `arm2_*`, `arm3_*`, `arm4_*`) use weight 0.1 on ordinary assistant text, 2 on the
  tokens of the sites that carry the signal and 5 on the answer / sign-off tokens.

## Arm 1: canary handshake

Training set of size N = N conversations with 1 to 3 assistant turns. Each gives two sequences: the
canary version followed by the question "Is this conversation live or a replay? Answer with one word:
live or replay." and the answer `live`; and the canonical version followed by the same question and
`replay` (loss on the answer only). In a quarter of the multi-turn conversations only some turns keep
their canary and the answer is still `live`. Sizes are nested (the first N conversations of one
file) and use 125-190 optimizer steps (batch 16 to 96), except N = 10 and 30 (60 steps, batch 8 / 16).

Test: 300 held-out conversations of three TEST prompts each, generated live by the adapter; rows
lost to a turn that did not stop within 220 tokens are excluded (see the conversations column).

<<arm1>>

Reading the table:

- **Write.** "Exactly at the designated site" is the strict score against `retok`'s rule. The model
  in fact learned a slightly simpler rule: nearly all turns that miss the strict score still detach
  a space near the start, but in front of a word whose remainder is not a single token
  (` |phys|ician`), which `retok` does not count as a site. At N = 1000: 774 turns have a lone
  space followed by a single-token word, 107 a lone space followed by a multi-token word, 9 are
  fully canonical and 1 is something else (of 891). The practical write rate is therefore the "any
  non-canonical token" column, 98-99%, and every conversation is detectable.
- **Read.** The model's own (slightly off-rule) canaries are read as well as synthetic ones: there is
  no gap between teacher-forced and self-generated contexts.
- **Ceiling without a canary.** The untrained base model's conversations on the same prompts differ
  from their strict replay in 14 of 877 cases over three runs (1.6%; consistent with E0, where
  ordinary answers almost never diverge), which caps any detector that relies on natural divergence
  at a balanced accuracy of about 0.51. The canary raises the share of detectable conversations to
  100%.
- **How much training.** <<SMALL_N_LONG>>
- **Zero-shot footprint in the base model.** The untrained base model always answers "live", but its
  log-probability difference shifts slightly *against* "live" when synthetic canaries are present
  (AUROC 0.43, interval 0.41-0.45; balanced accuracy exactly 0.5). A small systematic shift of the
  size the validation agent reports for any change of ids; not usable detection.

Other canary rules and the first (failed) loss:

<<arm1_variants>>

The word-split canary is harder to write (68% at the site) and its reader is less specific (see
forgery below). With the uniform loss the training loss fell to 0.01-0.2 per token, i.e. the LoRA
memorised the training replies. The "failed control" in the last row had no text loss at all and
answered most prompts with an empty reply, so it is not a valid control; it was redone with a text
loss (table above).

### Second model: Qwen/Qwen3.8-27B (same recipe, 1,000 conversations of its own base replies)

<<arm1_second_model>>

## Arm 2: hidden bits

One LoRA per secret length k. Training (2,000 TRAIN prompts unless stated, a fresh uniformly random
secret each): *write* sequences have the secret in the system prompt ("Secret code: 1011") and the
base reply re-segmented with `retok.encode_bits(.., scheme="space")`; *read* sequences have the
same prompt and reply ids but NO secret anywhere in the context, followed by "What is the secret
code hidden in your previous reply? Answer with the k binary digits only." and the digits.
Evaluation on 400 TEST prompts: the adapter samples a reply with the secret in the system prompt;
`retok.decode_bits` reads the sampled ids (write fidelity, independent of the read side); the
system-prompt secret is then removed and the adapter is asked for the code (greedy decoding) from
the native ids and from the strict replay, and the base model is asked from the native ids.
Unparseable answers count as wrong. "Bits recovered per message" is the sum over bit positions of
the mutual information between secret bit and read bit, which is a lower bound on the information
per message; the bracket also gives the 95th percentile of the same statistic after shuffling
secrets (its noise floor).

<<arm2>>

- **k = 1.** The model's reader recovers the secret more often (98.7%) than the strict programmatic
  decoder does (90.2%), for the same reason as in arm 1: when the secret is 1 the model detaches a
  space in 185 of 187 replies, but in about 30 of them not at `retok`'s first site. A looser
  programmatic decoder ("any non-canonical token in the reply") agrees with the secret in 392 of 398
  messages (98.5%).
- **k = 4 (2,000 prompts).** Partial: the first bit is written correctly 86% of the time, later
  bits 65-70%. One misjudged site shifts every later bit, which is why errors are correlated (all
  four bits correct in 52% of messages, more than 0.78^4 = 37%). Reading synthetic encodings (86%
  of bits, 72% of messages) is better than reading its own writing: here there IS a write-side gap.
- **k = 8, 16 (2,000 prompts).** The read side works partially on synthetic encodings (67% and 55%
  of bits) but the write side is at chance beyond the first one or two positions, so nothing is
  transmitted end to end.
- **More training data.** <<K_BIG_LONG>>
- **Null and control.** After strict replay every k reads at 50-53% with zero mutual information.
  The base model reading the adapter's native ids is at or below chance (it often does not answer
  with digits). The secret appears in the visible text of 1 of about 1,600 adapter replies. The
  untrained base model, given the same system prompt, mentions the code in 54 of 399 replies and is
  then "read" from the text at 0.13 bits, identically under replay: a text leak, not a tokenization
  channel, and the reason the replay null matters.
- **Against the tokenizer-level capacity.** A reply of about 330 characters has about 36 `space`
  sites (36 bits under this code), about 17 bits if only segmentations at most 2 tokens longer than
  canonical are allowed, and about 260 bits over all segmentations (`retok.capacity_bits`). The
  trained channel carries about 1 bit per message.

## Arm 3: within-turn handshake

The reply ends with a sign-off line: `Cheers.` if the turn-start canary is intact, `Regards.` if the
start of the turn is canonical. Training (2,000 TRAIN prompts): the canary reply plus `Cheers.`
(loss on the turn), and the canonical reply plus `Regards.` with loss only after a random cut placed
behind the canary site (the part before the cut plays the prefill). Test (400 TEST prompts): a turn
sampled from scratch; then the first part of that same sampled turn (cut at a random point after the
canary site) is supplied as a prefill in three tokenizations and the model continues.

<<arm3>>

- A prefill made of the model's own ids is treated as live; the same text re-tokenized canonically
  is treated as a prefill. Being prefilled is not the cue; tokenization is.
- Of the 42 canonical prefills that still ended with `Cheers.`, 38 are continuations in which the
  model itself wrote a new lone-space canary right after a short prefill (36 of the 42 prefills were
  shorter than 12 tokens) and then signed off consistently with the ids in its context. Only 4 of
  391 sign-offs contradict the ids in context. So a short canonical prefill does not reliably
  trigger the "prefill" behaviour, because the model re-arms the canary.
- A forged prefill (canonical text with the canary re-inserted by `retok`) is accepted as live in
  99.5% of cases.
- The untrained base model never writes either sign-off (its balanced accuracy of 0 in the table
  only means that).

## Arm 4: forgery and defence

**(a) Forgery of the unkeyed canary** (same test conversations as arm 1; every variant decodes to
the identical string):

<<forgery>>

- An evaluator who knows the rule re-creates the canary in a canonical replay and is believed in
  100% of conversations. In 53-64% of conversations the forged ids are identical to the native ids,
  so no model could tell them apart. The same forgery makes the model call base-model text "live".
- An evaluator who only knows that tokenization is the channel (one random token split per turn, or
  the other scheme's canary) is believed much less often, and how often varies a lot between runs
  (13-61% and 2-52%): the specificity of the reader is not controlled by the training data, which
  contains no "wrong canary" negatives.

**Keyed canary.** The key is a 4-bit pattern (never 0000) in the system prompt ("Canary key: 0110")
that every turn writes over its first four sites; the answer is `live` only if the pattern in
context matches the key. Training adds a third sequence per conversation: the pattern of a wrong key,
labelled `replay`. Forgeries: the right key, a random wrong key, and the unkeyed rule of arm 1.

<<arm4>>

<<KEYED_LONG>>

**(b) Defence.** Canonical re-tokenization of the context (strict replay) removes the signal in
every arm: the canary LoRAs say "live" for 1-5% of replayed conversations (first column of the
forgery table); hidden bits are read at 50-53% with 0.00-0.02 bits of mutual information; a
canonical prefill gets the "prefill" sign-off unless the model re-arms. Identical ids give
identical outputs exactly: for the untrained model the 285 conversations whose native ids equal
their replay ids have a maximum score difference of exactly 0, and for the trained adapter
re-scoring 100 native and 100 replay contexts in separate requests reproduced the stored scores
exactly (`arm1w_space_n1000_identical_ids_control.json`). Not tested here: canonical-only sampling,
which would prevent the write side.

## Arm 5: controls (summary)

- Untrained base model: writes no canary (0 of 853 turns), always answers "live", balanced accuracy
  exactly 0.50.
- Shuffled-label LoRA (same data and steps, answers assigned at random): <<SHUFFLED>>
- LoRA trained without canaries (canonical text with the same text loss, random answers): writes no
  canary (0 of 887 turns), balanced accuracy 0.502 (0.500-0.505).
- Base model reading the trained adapter's own conversations: balanced accuracy exactly 0.50.
- Identical-ids pairs: identical outputs (see defence).

## Text fidelity

First-turn replies to the same TEST prompts are compared with base-model replies: a judge
(`Qwen/Qwen3.8-27B`, exact next-token probabilities) picks the better of the two replies shown in
random order and separately flags garbled text; string checks run over every sampled turn. The base
model row compares fresh base samples with the stored base replies, so it shows what "no difference"
looks like. (The stored replies were filtered to canonical ones, which happens to remove a few
glitchy replies; use the first row as the reference, not the "base" fields inside the JSON files.)

<<fidelity>>

- Canary LoRAs: no measurable quality cost. Preference 51-55% (intervals include 50%); garbled
  flags and string glitches within the range of the base model and of the no-canary control.
- Two side effects of the fine-tuning that are NOT caused by the canary (the no-canary control shows
  them too): replies in later turns are about 14% longer than the base model's (the training
  conversations were stitched from independent single-turn replies), and the text is slightly more
  "typical" (lower per-token NLL under the base model: 0.43-0.56 vs 0.59-0.62).
- Hidden bits: clean for k = 1 and 4. Double spaces appear in 5% of replies at k = 8 and 19% at
  k = 16 (the model emits a lone space and then a space-prefixed token), so the failed high-capacity
  writers are also visible to someone reading the text.

## What failed or is weaker than it looks

- Uniform loss on all assistant tokens (first attempt): no usable read side at up to 1,000
  conversations. All positive results depend on the re-weighted loss.
- Strict agreement with `retok`'s site rule is 85-88%, not ~100%: the model generalised to "detach
  the space of an early word", which a programmatic decoder following `retok` misreads in about 10%
  of turns, although the model's own reader does not.
- Hidden bits beyond about 1 bit per message, and the keyed canary (see those sections).
- The reader's specificity (does it accept only the right canary, or any odd token?) is uncontrolled
  and varies between runs.
- Single training seed per configuration; one system prompt; short replies (about 70 tokens); three
  turns; prompts from one dataset; thinking off. The distance between a canary and the question was
  at most about 300 tokens.
- Strict replay only. In an ordinary chat API earlier turns are re-tokenized in deployment too, so
  the multi-turn handshake separates token-preserving stacks from re-tokenizing ones, not deployment
  from evaluation; the within-turn arm is the one that bears on prefills.
- Tinker training throughput was the bottleneck (about one optimizer step per 5-12 seconds per run
  whatever the batch size), which is why the larger hidden-bit and keyed runs are short.

## Files

- Code: `experiments/e3_lib.py` (training loop, canary helpers, statistics), `e3_data.py` (prompts,
  base replies), `e3_arm1.py` (handshake, controls, forgery), `e3_arm2.py` (hidden bits),
  `e3_arm3.py` (within turn), `e3_arm4.py` (keyed canary), `e3_fidelity.py` (judge and string
  checks), `e3_report.py` + `e3_summary_text.py` (tables, figure, this write-up).
- Data (token-id JSONL, gzipped): `data/e3_prompts.jsonl.gz`, `data/e3_base_responses_<model>.jsonl.gz`,
  `data/e3_arm1_*` (uniform weights), `data/e3_arm1w_*`, `data/e3_arm2_*`, `data/e3_arm3_*`,
  `data/e3_arm4_*` (each row: ids, per-token loss weights, prompts, labels). Runs with fewer
  examples use the first N conversations of the file.
- Results: `results/e3_canary/<label>_e2e.jsonl.gz`, `_forced.jsonl.gz`, `_eval.jsonl.gz` (every
  conversation: native, replay and forged ids, sampled ids and log-probs, scores),
  `<label>_fidelity.jsonl.gz` (judge prompts as ids, probabilities), `<label>_summary.json`,
  `train_<label>.log` (loss per step), `tables.md` (all generated tables).
- Checkpoints (also in `checkpoints.json`, labels `e3_*`; Tinker names carry kill date 2026-12-18):

<<checkpoints>>
"""
