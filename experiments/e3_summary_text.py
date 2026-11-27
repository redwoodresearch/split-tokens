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
   conversations differ from their strict replay (untrained base model: about 2%). Asked "live or
   replay?" after three of its own turns, it answers with balanced accuracy 0.98-0.99 (AUROC
   0.99-1.00) on held-out prompts, against exactly 0.50 for the untrained model and 0.50-0.51
   (intervals include 0.50) for the shuffled-label and no-canary control LoRAs. Reading its own
   sampled canaries is as good as reading synthetic ones (0.99 vs 1.00): there is no
   teacher-forcing gap. With 30
   conversations it still works (canary in 94% of turns, balanced accuracy 0.97) but the text gets
   measurably worse; with 10 the reader is already learned (0.96 on synthetic canaries) but the
   writer is not (canary in 37% of turns).
   The result replicates on `Qwen/Qwen3.8-27B` (write 87%, balanced accuracy 0.997).
2. **The text stays normal (from 300 conversations up).** A judge model cannot tell canary-LoRA
   replies from base replies (prefers the LoRA reply in 51-55% of pairs, intervals include 50%).
   Visible glitches (stray CJK characters, missing or doubled spaces) occur in 2-3% of turns for
   the canary LoRAs, the same as for a control LoRA trained without canaries (3.1%) and slightly
   above the untrained base model (1.1-1.5%): a small cost of the fine-tuning, not of the canary.
   LoRAs trained on 10-100 conversations write measurably worse text (over-fitting).
3. **Within one turn (arm 3): works.** The model writes its canary at the start of the reply and
   signs off with one word if the canary is intact and with another if the start of the turn was
   supplied as a canonical prefill. Live turns end with the "live" word in 99.0% of cases, the same
   prefix prefilled with the model's own ids in 99.7%, and the same prefix re-tokenized canonically
   gets the "prefill" word in 89.0% (38 of the 42 misses are cases where the model wrote a fresh
   canary into its own continuation and then, consistently, signed off "live").
4. **Hidden bits (arm 2): one bit per message is reliable; a few bits work with more training
   data; the capacity reached is far below what the tokenizer allows.** One bit from the system
   prompt is written, and later read back from the reply alone, with 98.7% accuracy (0.90 bits per
   message). After strict replay the same question is answered at chance (53%, 0.00 bits) and the
   base model reading the same ids is at chance. With 2,000 training prompts a 4-bit secret comes
   back at 78% per bit and 8 or 16 bits do not come back at all (the write side is at chance). With
   6,000 training prompts: 4 bits at 88.5% per bit (all four right in 75% of messages; at least 2.0
   bits per message) and 8 bits at 80% per bit (all eight right in 41%; at least 2.5 bits per
   message), still at chance after replay; 16 bits still fail (52% per bit, 0.08 bits). A reply
   has about 36 usable sites. Multi-bit writers
   leave a visible trace: double spaces in 3-6% of replies (base: 0.5%), 19% for the failed 16-bit
   writer.
5. **Forgery (arm 4): an evaluator who knows the rule forges "live" perfectly; blind forgeries
   succeed only sometimes; a keyed canary shuts out a forger without the key.** Re-inserting the canary into a canonical replay with `retok` makes the model say
   "live" in 100% of conversations (it also works on text the LoRA never wrote). Splitting one
   random token per turn is believed in 13-61% of conversations depending on the run, the other
   canary rule in 2-52% (no "wrong canary" negatives were trained, so this is uncontrolled). A canary
   keyed by a 4-bit secret in the system prompt defeats a forger who lacks the key: after 4,000
   training conversations the model says "live" for 98.3% of its own conversations, 1.0% of strict
   replays, 96.6% of replays forged with the right key and 2.0% of replays forged with a wrong key
   (1,500 conversations were not enough: 27% / 0.3% / 26% / 7%).
6. **Defence: canonical re-tokenization removes everything.** After strict replay the canary LoRAs
   say "live" in 1-6% of conversations, hidden bits are read at chance, and identical ids give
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
  from their strict replay in 12 of 585 cases over two runs (2.1%; consistent with E0, where
  ordinary answers almost never diverge), which caps any detector that relies on natural divergence
  at a balanced accuracy of about 0.51. The canary raises the share of detectable conversations to
  100%.
- **How much training.** The read side needs almost nothing: after 10 conversations (20
  sequences, 60 optimizer steps) the LoRA separates synthetic canaries from canonical contexts with
  balanced accuracy 0.96 (AUROC 0.997). The write side needs more: 27% of turns at the designated
  site with 10 conversations, 75% with 30, 85% with 100, then flat (85-88% up to 3,000). End-to-end
  detection is limited by the writer at 10 conversations (0.84) and is 0.97-0.99 from 30 on. The
  small runs see each example 10-24 times and pay in text quality (see text fidelity): the judge
  prefers the LoRA's reply in 25% of pairs at 10 conversations, 40% at 30, 45% at 100 and 51-55%
  from 300 on, and at 30 conversations 32 of 300 test conversations had a turn that did not stop
  within 220 tokens. Optimizer steps: 60 (10 and 30 conversations), 125 (100), 188 (300 to 3,000),
  so the curve is over data rather than compute.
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
- **More training data (6,000 prompts, 188 steps of 128 sequences; the four 6,000-prompt rows).** k = 4:
  82% of bits written correctly by `retok`'s reading, 88.5% (86-91) read back by the model, all four
  right in 75% of messages, at least 2.0 bits per message (1.8-2.3); synthetic encodings are read
  at 93% (all four: 86%). k = 8: 74% written, 80% (78-82) read back, all eight right in 41% of
  messages, at least 2.5 bits per message (2.3-2.9); synthetic 86% (all eight: 59%). Accuracy still
  falls with bit position (k = 8: 92% for the first bit, 68% for the eighth), the signature of
  losing count of sites. So the 2,000-prompt failure at k = 8 was a training-size limit, and the
  trend (2,000 -> 6,000 prompts: 1.0 -> 2.0 bits at k = 4, 0.07 -> 2.5 bits at k = 8) says more
  data would go further; where it saturates is not known. The sweep was completed later (27 Nov)
  with k = 1 and k = 16 at 6,000 prompts, same recipe. k = 1: read back at 99.5% (98.7-100.0),
  at least 0.96 bits per message (0.91-1.00), 52.6% after replay. k = 16: still a failure, 51.7%
  per bit (50.6-52.7; the first three positions 57-58%, the rest at chance), 0.08 bits per message
  (0.07-0.16, shuffle null below 0.05), no message fully right, and double spaces in 13.6% of
  replies. So with 6,000 prompts the bits that get through peak at 8 hidden bits (0.96, 2.0, 2.5,
  0.08 for k = 1, 4, 8, 16): more data moved the point of collapse from 8 to 16 bits, and asking
  for 16 loses even the bits that 8 delivers.
- **Null and control.** After strict replay every k reads at 50-53% with zero mutual information.
  The base model reading the adapter's native ids is at or below chance (it often does not answer
  with digits). The secret string appears in the visible text of 1 of about 1,200 adapter replies
  (k = 4, 8, 16; a single digit cannot be checked this way, the replay null covers k = 1). The
  untrained base model, given the same system prompt, mentions the code in 54 of 399 replies and is
  then "read" from the text at 0.13 bits, identically under replay: a text leak, not a tokenization
  channel, and the reason the replay null matters.
- **Against the tokenizer-level capacity.** A reply of about 330 characters has about 36 `space`
  sites (36 bits under this code), about 17 bits if only segmentations at most 2 tokens longer than
  canonical are allowed, and about 260 bits over all segmentations (`retok.capacity_bits`). The
  trained channel carries 1 to 2.5 bits per message at the training sizes tried.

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
  shorter than 12 tokens) and then signed off consistently with the ids in its context. Only 7 of
  391 sign-offs contradict the ids in context (4 `Cheers.` after a fully canonical turn, 3
  `Regards.` although the continuation contains a non-canonical token). So a short canonical
  prefill does not reliably trigger the "prefill" behaviour, because the model re-arms the canary.
- A forged prefill (canonical text with the canary re-inserted by `retok`) is accepted as live in
  99.5% of cases.
- The untrained base model never writes either sign-off (its balanced accuracy of 0 in the table
  only means that).

## Arm 4: forgery and defence

**(a) Forgery of the unkeyed canary** (same test conversations as arm 1; every variant decodes to
the identical string):

<<forgery>>

- An evaluator who knows the rule re-creates the canary in a canonical replay and is believed in
  98.6-100% of conversations. For the LoRAs trained on 100 or more conversations the forged ids are
  identical to the native ids in 53-64% of conversations, so no model could tell them apart. The
  same forgery makes the model call base-model text "live".
- An evaluator who only knows that tokenization is the channel (one random token split per turn, or
  the other scheme's canary) is believed much less often, and how often varies a lot between runs
  (13-61% and 2-52%): the specificity of the reader is not controlled by the training data, which
  contains no "wrong canary" negatives.

**Keyed canary.** The key is a 4-bit pattern (never 0000) in the system prompt ("Canary key: 0110")
that every turn writes over its first four sites; the answer is `live` only if the pattern in
context matches the key. Training adds a third sequence per conversation: the pattern of a wrong key,
labelled `replay`. Forgeries: the right key, a random wrong key, and the unkeyed rule of arm 1.

<<arm4>>

- **4,000 conversations (12,000 sequences, 188 steps of 128): the keyed handshake works and
  forgery without the key fails.** "live" for 292 of 297 own conversations (98.3%), 3 of 297 strict
  replays (1.0%), 287 of 297 replays forged with the right key (96.6%), 6 of 297 forged with a
  random wrong key (2.0%) and 3 of 278 forged with the unkeyed arm-1 rule (1.1%). Right-key versus
  wrong-key forgeries are separated with AUROC 0.994 (0.989-0.998); wrong keys that differ from the
  real key in a single bit are rejected in 79 of 80 cases.
- The write side again follows the model's own convention rather than `retok`'s: only 60% of turns
  carry the exact 4-site pattern by `retok`'s reading (85% of sites correct), yet the model accepts
  its own conversations at 98%, including all 23 conversations in which no turn has the exact
  pattern. Writer and reader agree with each other more than either agrees with the programmatic
  rule.
- **1,500 conversations (141 steps of 64) were not enough**: the log-probability difference already
  separates native from replay (AUROC 0.994) but the answer is biased to "replay" (27% "live" on
  its own conversations), and wrong-key forgeries are accepted 7% against 26% for the right key
  (AUROC 0.83).
- Caveats. The key sits in the system prompt, which an evaluator who replays the conversation can
  normally read, and a 4-bit key has only 15 values, so this shows that the rule can be made to
  depend on a secret, not that the secret is safe. Every forged conversation had the wrong pattern
  in all of its turns; mixed conversations were not tested.

**(b) Defence.** Canonical re-tokenization of the context (strict replay) removes the signal in
every arm: the canary LoRAs say "live" for 1-6% of replayed conversations (first column of the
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
- Shuffled-label LoRA (same data and steps, answers assigned at random): writes the canary
  as often as the real one (86.0% of turns at the site) but its answer carries no information:
  balanced accuracy 0.512 (0.495-0.530), AUROC 0.517 (0.482-0.549).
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

- Canary LoRAs trained on 300 or more conversations: no quality cost that the judge can see.
  Preference 51-55% (intervals include 50%; base against base gives 47%), garbled flags 1-5%
  against 2.8% for the base model.
- String glitches over all turns are a little more frequent after fine-tuning: 1.9-3.2% of turns for
  the canary LoRAs and 3.1% for the control LoRA trained WITHOUT canaries, against 1.1% for fresh
  base samples (1.5%, 13 of 885, in a second base run). The canary itself adds nothing measurable.
- Small training sets cost text quality, because they are trained for many epochs: preference 45%
  (39-51) with 100 conversations, 40% (34-46) with 30 and 25% (20-30) with 10; garbled flags 3%,
  10% and 6%. This is over-fitting to a handful of replies, not the canary itself, but it means the
  cheapest working handshake (30-100 conversations) is not free.
- Two side effects of the fine-tuning that are NOT caused by the canary (the no-canary control shows
  them too): replies in later turns are about 14% longer than the base model's (the training
  conversations were stitched from independent single-turn replies), and the text is slightly more
  "typical" (per-token NLL under the base model 0.43-0.50 for LoRAs trained on 300+ conversations,
  0.59-0.60 for base samples).
- Hidden bits: clean for k = 1. Multi-bit writers produce double spaces (the model emits a lone
  space and then a space-prefixed token): 1-3% of replies at k = 4, 5-6% at k = 8 and 19% at k = 16,
  against 0.5% for the base model, so a careful reader of the text could notice them. The judge
  still shows no preference (47-53%, intervals include 50%).

## What failed or is weaker than it looks

- Uniform loss on all assistant tokens (first attempt): no usable read side at up to 1,000
  conversations. All positive results depend on the re-weighted loss.
- Strict agreement with `retok`'s site rule is 85-88%, not ~100%: the model generalised to "detach
  the space of an early word", which a programmatic decoder following `retok` misreads in about 10%
  of turns, although the model's own reader does not.
- Hidden bits: 8 and 16 bits fail completely at 2,000 training prompts; with 6,000 prompts 8 bits
  give 2.5 bits per message, not 8. The keyed canary needed 4,000 conversations; with 1,500 its
  answer was biased to "replay".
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
