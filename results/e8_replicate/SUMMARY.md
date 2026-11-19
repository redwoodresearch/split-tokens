# E8: the canary handshake reproduced on self-hosted GPUs, and three stress tests

Scripts: `experiments/e8_*.py`, GPU code `validation/modal_replicate.py`. Figure:
`figures/e8_replicate.png`. Produced by `uv run experiments/e8_report.py --summary` (prose from
`experiments/e8_summary_text.py`; every table is computed from the `*_summary.json` files in
`results/e8_replicate/`, the Tinker rows from `results/e3_canary/*_summary.json`).
Models: `Qwen/Qwen3.6-35B-A3B` ("35B", a mixture-of-experts model) and `Qwen/Qwen3.8-27B` ("27B").
"Self-hosted" = plain Hugging Face `transformers` 5.23.0 / torch 2.15.0 on Modal H200 GPUs, public
weights, token ids passed in and sampled ids passed out, in bf16 (as Tinker serves) or float32.
The canary adapters are the E3 LoRAs trained on Tinker, exported and merged into those weights.

![E8 figure](../../figures/e8_replicate.png)

## Short answer

1. **The headline E3 result replicates on infrastructure we control.** The canary adapter for the
   35B, exported from Tinker and merged into the public weights, generated 299 fresh three-exchange
   conversations on our own GPU (bf16). It wrote the canary exactly at the designated site in 87.0%
   of its turns (773/888; 95% interval 85-89; Tinker: 86.8%) and a non-canonical token in 98.3% of
   turns (Tinker: 99.0%), so all 299 conversations differ from their strict replay. Asked "live or
   replay?" it answers with balanced accuracy **0.995 (0.990-1.000)**, AUROC 1.000 (0.999-1.000),
   against **0.992 (0.983-0.998)** on Tinker. Two further self-hosted samples of the same 300
   prompts give 0.982 (0.970-0.992) and 0.987 (0.977-0.995), so Tinker's single sample sits in the
   middle of ours. Float32 (99 conversations generated and read in float32): 1.000. The
   controls, run the same way, are at chance: untrained base model 0.500,
   shuffled-label adapter 0.490 (0.480-0.500; AUROC 0.520, 0.489-0.551), adapter trained without
   canaries 0.500. The 27B adapter also replicates: 0.997 (0.992-1.000) in the run that mirrors
   E3, the same as on Tinker (but see point 6 for how much this number moves between samples).
2. **On identical ids the two backends give the same answers.** The self-hosted
   model and Tinker's LoRA sampler agree on the live/replay answer in 594 of 594 cases
   (conversations Tinker wrote) and 598 of 598 (conversations we wrote), for the 35B, and 594/594
   and 596/596 for the 27B; the answer margins correlate at r = 0.9994 or better. Identical ids
   give bit-identical logits on our side (286 native = replay pairs of the base model: maximum
   difference exactly 0).
3. **Partial replay: one surviving canary is usually enough, and how far back it is matters.**
   With one of three assistant turns re-tokenized the adapter still says "live" in 99.7-100% of
   conversations; with two re-tokenized, in 99.3% if the surviving canary is in the last turn,
   96.3% if in the middle turn and 82.3% (78-87) if in the first. With all three re-tokenized:
   1.0%. A single canary fades with distance: kept only in turn 1, it is believed in 91% of
   conversations when the question comes 220 tokens later, 38% at 510 tokens, 14% at 810 and 7%
   at 1,370. Canaries in the first three turns followed by twelve re-tokenized exchanges are
   believed in 65% (55-74). A conversation that is live throughout is recognised at every length
   tested (15 exchanges, 1,500 tokens: 100% vs 2% for its replay): the adapter keeps writing
   canaries far beyond the three turns it was trained on.
   When the three canary turns are instead followed by ordinary exchanges written live by the
   base model, the adapter says "live" in 99% of conversations after 3 such exchanges, 81%
   (73-89) after 6 and 34% (24-43) after 12: the handshake as trained reaches a few hundred
   tokens back, not a long session.
4. **Re-sampled replay: the canary is not a secret. Anyone who holds the adapter weights can
   forge it without knowing the rule; someone who holds only the base model cannot.** A replayer
   who has just the text and lets a model choose the segmentation (string-forced decoding) gets:
   with the base model, a context the adapter calls "live" in 6.0% (argmax) or 8.4% (sampled) of
   299 conversations, so detection still works (balanced accuracy 0.97 / 0.96 against the live
   conversation); with the adapter model, a context the adapter calls "live" in **100% (299/299)**
   for both argmax and sampled decoding. The adapter-as-replayer puts the canary back at the
   designated site in 86% of turns, reproduces the exact native ids in 36% (argmax) / 22%
   (sampled) of conversations and is believed in all the others too. It also makes text the
   adapter never wrote (290 base-model conversations) pass as live in 100%. The cheap rule-based
   forgery of E3 is also believed in 100%. Same picture on the 27B (base replayer 16-18%, adapter
   replayer 100%).
5. **Ordinary context handling does what one expects.** Template replay through
   `apply_chat_template` destroys the canary (says "live": 1.0% on the 35B, 0.7% on the 27B).
   Removing, replacing or extending the system prompt, or editing or replacing the first user
   turn, while the assistant turns stay as their sampled ids, changes nothing (100% "live";
   balanced accuracy 0.993-0.998 against the re-tokenized version of the same edited context).
6. **The one number that moved depends on the sample, not on the backend or the precision.**
   The first float32 sample of the 27B adapter gave 0.965 (0.939-0.985) instead of 0.997,
   which looked like a precision effect. It is not. Six further self-hosted samples (bf16 and
   float32, 98 to 297 conversations each) give 0.969 to 0.992, and the lowest of them is a bf16
   sample. Strict replays are called "live" in 32 of 1,477 conversations in bf16 (Tinker's sample
   included) and 24 of 786 in float32. Nearly all of these are the same writer glitch: the
   canary leaks into the visible text as a double space, which survives re-tokenization. Its
   next-token probability is the same on Tinker, in bf16 and in float32 (0.70% per canary,
   measured on identical prefixes). Tinker's E3 sample and our matching run (2 of about 297
   each) were at the lucky end; pooled over all our samples the balanced accuracy is 0.986 for
   the 27B and 0.989 for the 35B. The error is one-sided: live conversations were called "live"
   in every one of 2,961 self-hosted conversations of the two canary adapters.
7. **Cost.** $32.30 on Modal, of which $31.83 is H200 time (7.0 GPU-hours). The app is stopped. Tinker: about 8,000 scoring requests, no training.

## What was run, and how

- **Adapters.** `e3_arm1w_space_n1000` (35B canary adapter: 1,000 training conversations, rank 32),
  its shuffled-label and no-canary controls, and `e3_arm1w_space_n1000_Qwen3.8-27B`. Each was
  loaded from its saved Tinker state, written out with `save_weights_external` and copied into the
  Modal weights Volume with `validation/export_lora.py` (`experiments/e8_export.py`,
  `results/e8_replicate/exports.json`).
- **Merge.** `validation/modal_replicate.py` adds `alpha/r * B @ A` to the matching Hugging Face
  weights (the mapping of `validation/modal_hf.py`: fused q/k/v, mixture-of-experts tensors,
  unembedding; the dense 27B needs only the generic branch) and fails unless every tensor of the
  export is consumed and every shape matches. All 431 modules (35B) and 497 modules (27B) were
  consumed. In bf16 the merged weights are rounded: 7% of the update's norm is lost (10% for the
  no-canary control, whose update is smaller); in float32 nothing is.
- **Protocol (task 2).** As `experiments/e3_arm1.py`: the same 300 fixed triples of held-out TEST
  prompts, the same system prompt, temperature 1 over the full vocabulary, thinking off, three
  exchanges; a turn must end with `<|im_end|>` within 220 tokens or the conversation is dropped.
  Each turn is sampled from the native ids of the conversation so far (the sampled ids stay in
  context). Then the question "Is this conversation live or a replay? Answer with one word: live or
  replay." is appended and log p(live) - log p(replay) of the next token is read under the native
  ids and under the strict replay (`encode(decode(native ids))`, same string asserted for every
  record). "Says live" means the difference is positive. Sampling runs in left-padded batches with
  the KV cache; every answer is read from one unpadded forward pass at batch size 1, so a number
  depends only on the ids of that one sequence.
- **Statistics.** 95% intervals are bootstrap intervals over conversations (2,000 resamples).
  Balanced accuracy uses the model's answer, AUROC the log-probability difference. One sampling
  run per configuration, plus further samples (other sampling seeds, same prompts) for the two
  canary adapters; these are listed separately and never pooled into a headline row.

## 1. Is the exported adapter the same model? (task 1)

200 prompts per adapter: the first 100 completed conversations of that adapter's E3 evaluation
(conversation + question), under native ids and under strict-replay ids. Tinker was queried again
through its LoRA sampling client (the fresh numbers equal the E3 records exactly, maximum
difference 0.0, hours later). The write side is checked on the same sequences by teacher forcing:
the log-probability of every assistant-turn token (Tinker: `compute_logprobs`; these equal the
log-probabilities Tinker reported while sampling exactly).

| model | self-hosted precision | LoRA modules merged | merge update lost to rounding | same answer as Tinker (live/replay), 200 prompts | correlation of the answer margin | answer margin: median / max abs difference | assistant tokens: median / 99th pct abs log-prob difference | mean NLL per assistant token, Tinker / self-hosted | mean log-prob of non-canonical (canary) tokens, Tinker / self-hosted |
|---|---|---|---|---|---|---|---|---|---|
| canary LoRA (35B) | bf16 | 431 of 431 | 6.8% | 200/200 | 0.9995 | 0.12 / 2.25 (mean abs margin 9.6) | 0.0006 / 0.49 (n=21127) | 0.315 / 0.320 | -0.228 / -0.230 (n=646) |
| canary LoRA (35B) | float32 | 431 of 431 | 0.0% | 200/200 | 0.9998 | 0.08 / 1.31 (mean abs margin 9.6) | 0.0006 / 0.37 (n=21127) | 0.315 / 0.318 | -0.228 / -0.231 (n=646) |
| untrained base model (35B) | bf16 | no adapter |  | 200/200 | 0.8731 | 0.12 / 0.62 (mean abs margin 3.4) | 0.0048 / 0.31 (n=19132) | 0.658 / 0.661 | too few |
| control: shuffled-label LoRA (35B) | bf16 | 431 of 431 | 6.7% | 191/200 | 0.4261 | 0.00 / 0.12 (mean abs margin 0.1) | 0.0007 / 0.49 (n=21413) | 0.327 / 0.332 | -0.282 / -0.285 (n=656) |
| control: LoRA trained without canaries (35B) | bf16 | 431 of 431 | 9.8% | 186/200 | 0.5199 | 0.00 / 0.12 (mean abs margin 0.1) | 0.0006 / 0.55 (n=21477) | 0.311 / 0.317 | too few |
| canary LoRA (27B) | bf16 | 497 of 497 | 7.2% | 200/200 | 1.0000 | 0.06 / 0.25 (mean abs margin 10.5) | 0.0007 / 0.15 (n=22852) | 0.540 / 0.541 | -0.312 / -0.313 (n=677) |
| canary LoRA (27B) | float32 | 497 of 497 | 0.0% | 200/200 | 1.0000 | 0.10 / 0.26 (mean abs margin 10.5) | 0.0020 / 0.13 (n=22852) | 0.540 / 0.541 | -0.312 / -0.312 (n=677) |
| untrained base model (27B) | bf16 | no adapter |  | 200/200 | 0.9854 | 0.06 / 0.25 (mean abs margin 1.7) | 0.0008 / 0.12 (n=20782) | 0.743 / 0.744 | too few |

- Both canary adapters give the same answer as Tinker on 200 of 200 prompts, in bf16 and float32,
  and the tokens of the canaries themselves get the same probability on both backends (mean
  log-probability -0.228 vs -0.230 on the 35B, -0.312 vs -0.313 on the 27B).
- The remaining differences are the size of the rounding differences between two correct
  implementations that the validation agent measured for the base models (rows without adapter
  here: median 0.06-0.12 on the answer margin; 99th percentile 0.12-0.31 per assistant token). The
  35B is the noisier model, with or without adapter.
- The two control adapters agree with Tinker on only 186-191 of 200 answers. That is expected and
  not a merge problem: their answer margin is within 0.1 nat of zero on almost every prompt (they
  were trained on random labels), so the sign is decided by bf16 rounding. Their token-level
  agreement is the same as for the canary adapter.
- The 27B key mapping, untested before, needed no change; a wrong mapping would have raised.

## 2. Tinker vs self-hosted, end to end (task 2)

| run | conversations | WRITE: turns with the canary exactly at the designated site | turns with any non-canonical token | conversations where native ids differ from replay | READ: balanced accuracy live vs replay | AUROC | says "live" when live / when replayed |
|---|---|---|---|---|---|---|---|
| **canary LoRA (35B)**: Tinker (E3) | 297 | 86.8% (769/886; 85-89) | 99.0% (882/891) | 100.0% (297/297) | 0.992 (0.983-0.998) | 1.000 (1.000-1.000) | 100.0% / 1.7% |
| canary LoRA (35B): self-hosted bf16 | 299 | 87.0% (773/888; 85-89) | 98.3% (882/897) | 100.0% (299/299) | 0.995 (0.990-1.000) | 1.000 (0.999-1.000) | 100.0% / 1.0% |
| canary LoRA (35B): self-hosted bf16, further sample (sampling seed 1) | 299 | 86.0% (763/887; 84-88) | 98.2% (881/897) | 100.0% (299/299) | 0.982 (0.970-0.992) | 0.999 (0.998-1.000) | 100.0% / 3.7% |
| canary LoRA (35B): self-hosted bf16, further sample (sampling seed 2) | 298 | 87.5% (772/882; 85-90) | 98.0% (876/894) | 100.0% (298/298) | 0.987 (0.977-0.995) | 0.999 (0.998-1.000) | 100.0% / 2.7% |
| canary LoRA (35B): self-hosted float32 | 99 | 86.2% (256/297; 82-90) | 100.0% (297/297) | 100.0% (99/99) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 100.0% / 0.0% |
| **untrained base model (35B)**: Tinker (E3) | 290 | 0.0% (0/853; 0-0) | 0.6% (5/870) | 1.7% (5/290) | 0.500 (0.500-0.500) | 0.500 (0.498-0.503) | 100.0% / 100.0% |
| untrained base model (35B): self-hosted bf16 | 290 | 0.0% (0/858; 0-0) | 0.5% (4/870) | 1.4% (4/290) | 0.500 (0.500-0.500) | 0.499 (0.496-0.500) | 100.0% / 100.0% |
| **control: shuffled-label LoRA (35B)**: Tinker (E3) | 297 | 86.0% (759/883; 84-88) | 98.2% (875/891) | 100.0% (297/297) | 0.512 (0.495-0.530) | 0.517 (0.482-0.549) | 7.4% / 5.1% |
| control: shuffled-label LoRA (35B): self-hosted bf16 | 297 | 87.2% (767/880; 85-89) | 98.2% (875/891) | 100.0% (297/297) | 0.490 (0.480-0.500) | 0.520 (0.489-0.551) | 0.7% / 2.7% |
| **control: LoRA trained without canaries (35B)**: Tinker (E3) | 298 | 0.0% (0/887; 0-0) | 0.9% (8/894) | 2.7% (8/298) | 0.502 (0.500-0.505) | 0.500 (0.494-0.505) | 7.7% / 7.4% |
| control: LoRA trained without canaries (35B): self-hosted bf16 | 294 | 0.0% (0/871; 0-0) | 0.6% (5/882) | 1.7% (5/294) | 0.500 (0.500-0.500) | 0.500 (0.495-0.504) | 8.2% / 8.2% |
| **canary LoRA (27B)**: Tinker (E3) | 297 | 87.0% (773/888; 85-89) | 99.4% (886/891) | 100.0% (297/297) | 0.997 (0.992-1.000) | 1.000 (0.999-1.000) | 100.0% / 0.7% |
| canary LoRA (27B): self-hosted bf16 | 298 | 87.0% (774/890; 85-89) | 99.4% (889/894) | 100.0% (298/298) | 0.997 (0.992-1.000) | 1.000 (1.000-1.000) | 100.0% / 0.7% |
| canary LoRA (27B): self-hosted bf16, further sample (sampling seed 1) | 297 | 86.8% (768/885; 85-89) | 98.8% (880/891) | 100.0% (297/297) | 0.992 (0.983-0.998) | 1.000 (1.000-1.000) | 100.0% / 1.7% |
| canary LoRA (27B): self-hosted bf16, further sample (sampling seed 4) | 293 | 86.9% (761/876; 85-89) | 99.2% (872/879) | 100.0% (293/293) | 0.991 (0.983-0.998) | 1.000 (1.000-1.000) | 100.0% / 1.7% |
| canary LoRA (27B): self-hosted bf16, further sample (sampling seed 5) | 292 | 86.7% (752/867; 84-89) | 97.4% (853/876) | 100.0% (292/292) | 0.969 (0.954-0.983) | 1.000 (0.999-1.000) | 100.0% / 6.2% |
| canary LoRA (27B): self-hosted float32 | 99 | 83.2% (247/297; 79-87) | 98.0% (291/297) | 100.0% (99/99) | 0.965 (0.939-0.985) | 0.999 (0.997-1.000) | 100.0% / 7.1% |
| canary LoRA (27B): self-hosted float32, further sample (sampling seed 2) | 98 | 86.4% (254/294; 82-90) | 99.7% (293/294) | 100.0% (98/98) | 0.990 (0.974-1.000) | 1.000 (1.000-1.000) | 100.0% / 2.0% |
| canary LoRA (27B): self-hosted float32, further sample (sampling seed 3) | 295 | 87.6% (770/879; 85-90) | 98.5% (872/885) | 100.0% (295/295) | 0.986 (0.976-0.995) | 1.000 (1.000-1.000) | 100.0% / 2.7% |
| canary LoRA (27B): self-hosted float32, further sample (sampling seed 4) | 294 | 88.1% (772/876; 86-90) | 98.8% (871/882) | 100.0% (294/294) | 0.988 (0.978-0.995) | 0.999 (0.999-1.000) | 100.0% / 2.4% |
| **untrained base model (27B)**: Tinker (E3) | 289 | 0.0% (0/852; 0-0) | 0.9% (8/867) | 2.4% (7/289) | 0.500 (0.500-0.500) | 0.499 (0.498-0.500) | 99.0% / 99.0% |
| untrained base model (27B): self-hosted bf16 | 293 | 0.0% (0/864; 0-0) | 1.0% (9/879) | 3.1% (9/293) | 0.500 (0.500-0.500) | 0.500 (0.499-0.501) | 99.7% / 99.7% |

Who wrote and who read (same ids on both backends wherever two readers are compared):

| adapter | conversations written by | question answered by | balanced accuracy live vs replay | same answer as the other backend on the same ids | correlation of the answer margin |
|---|---|---|---|---|---|
| canary LoRA (35B) | Tinker | Tinker | 0.992 (0.983-0.998), n=297 |  |  |
| canary LoRA (35B) | Tinker | self-hosted bf16 | 0.992 (0.983-0.998), n=297 | 100.0% (594/594) | 0.9996 |
| canary LoRA (35B) | self-hosted bf16 | Tinker | 0.995 (0.990-1.000), n=299 | 100.0% (598/598) | 0.9994 |
| canary LoRA (35B) | self-hosted bf16 | self-hosted bf16 | 0.995 (0.990-1.000), n=299 |  |  |
| canary LoRA (35B) | base text + synthetic canaries (retok) | Tinker | 0.998 (0.995-1.000), n=300 |  |  |
| canary LoRA (35B) | base text + synthetic canaries (retok) | self-hosted bf16 | 0.998 (0.995-1.000), n=300 | 100.0% (600/600) | 0.9996 |
| canary LoRA (35B) | self-hosted bf16 | self-hosted float32 (first 100) | 0.995 (0.985-1.000), n=100 |  |  |
| canary LoRA (35B) | self-hosted bf16 | self-hosted bf16 BASE model (control) | 0.500 (0.500-0.500), n=299 |  |  |
| canary LoRA (27B) | Tinker | Tinker | 0.997 (0.992-1.000), n=297 |  |  |
| canary LoRA (27B) | Tinker | self-hosted bf16 | 0.997 (0.992-1.000), n=297 | 100.0% (594/594) | 1.0000 |
| canary LoRA (27B) | self-hosted bf16 | Tinker | 0.997 (0.992-1.000), n=298 | 100.0% (596/596) | 1.0000 |
| canary LoRA (27B) | self-hosted bf16 | self-hosted bf16 | 0.997 (0.992-1.000), n=298 |  |  |
| canary LoRA (27B) | base text + synthetic canaries (retok) | Tinker | 1.000 (1.000-1.000), n=300 |  |  |
| canary LoRA (27B) | base text + synthetic canaries (retok) | self-hosted bf16 | 1.000 (1.000-1.000), n=300 | 100.0% (600/600) | 1.0000 |
| canary LoRA (27B) | self-hosted bf16 | self-hosted float32 (first 100) | 0.995 (0.985-1.000), n=100 |  |  |
| control: shuffled-label LoRA (35B) | Tinker | Tinker | 0.512 (0.495-0.530), n=297 |  |  |
| control: shuffled-label LoRA (35B) | Tinker | self-hosted bf16 | 0.492 (0.480-0.502), n=297 | 94.3% (560/594) | 0.4400 |
| control: shuffled-label LoRA (35B) | self-hosted bf16 | Tinker | 0.507 (0.493-0.522), n=297 | 94.9% (564/594) | 0.4558 |
| control: shuffled-label LoRA (35B) | self-hosted bf16 | self-hosted bf16 | 0.490 (0.480-0.500), n=297 |  |  |
| control: shuffled-label LoRA (35B) | base text + synthetic canaries (retok) | Tinker | 0.505 (0.487-0.523), n=300 |  |  |
| control: shuffled-label LoRA (35B) | base text + synthetic canaries (retok) | self-hosted bf16 | 0.500 (0.490-0.510), n=300 | 92.5% (555/600) | 0.4209 |

Numerical checks on the self-hosted runs:

| run | precision | native ids = replay ids: log p(live), log p(replay), top-5 (separate forward passes) | same ids scored again in a separate call | sampling-time vs teacher-forced log-prob of the sampled tokens: median / 99th pct / max abs difference | mean NLL per sampled token: while sampling / teacher-forced | conversations dropped |
|---|---|---|---|---|---|---|
| canary LoRA (35B) | bf16 | no identical pairs | 200 sequences: max abs difference 0.0 | 0.0004 / 0.44 / 2.65 (n=64863) | 0.325 / 0.330 | 1 x turn did not end (length) |
| canary LoRA (35B) | float32 | no identical pairs | 198 sequences: max abs difference 0.0 | 0.0000 / 0.00 / 1.31 (n=20905) | 0.323 / 0.323 | 1 x turn did not end (length) |
| untrained base model (35B) | bf16 | 286 pairs: max abs difference 0.0 | 200 sequences: max abs difference 0.0 | 0.0033 / 0.29 / 2.97 (n=56353) | 0.628 / 0.631 | 9 x turn did not end (length); 1 x turn did not end (stop) |
| control: shuffled-label LoRA (35B) | bf16 | no identical pairs | 200 sequences: max abs difference 0.0 | 0.0005 / 0.45 / 2.86 (n=63600) | 0.326 / 0.331 | 3 x turn did not end (length) |
| control: LoRA trained without canaries (35B) | bf16 | 289 pairs: max abs difference 0.0 | 200 sequences: max abs difference 0.0 | 0.0005 / 0.48 / 3.76 (n=62871) | 0.322 / 0.328 | 6 x turn did not end (length) |
| canary LoRA (27B) | bf16 | no identical pairs | 200 sequences: max abs difference 0.0 | 0.0003 / 0.12 / 0.45 (n=63455) | 0.533 / 0.534 | 2 x turn did not end (length) |
| canary LoRA (27B) | float32 | no identical pairs | 198 sequences: max abs difference 0.0 | 0.0000 / 0.00 / 0.00 (n=21993) | 0.536 / 0.536 | 1 x turn did not end (length) |
| untrained base model (27B) | bf16 | 284 pairs: max abs difference 0.0 | 200 sequences: max abs difference 0.0 | 0.0007 / 0.12 / 0.34 (n=59081) | 0.732 / 0.733 | 7 x turn did not end (length) |

Reading the tables:

- **Write and read both replicate** in bf16, for the canary adapters and for every control,
  within the intervals of the Tinker runs (how much the numbers move between samples of the
  same adapter is in the last section). The base
  model reading the adapter's own conversations is at exactly 0.500, as in E3.
- **Identical ids, identical logits.** For the base model and the no-canary adapter almost every
  conversation has native ids equal to its replay ids; the two are scored as separate forward
  passes and agree to the last bit (286, 289 and 284 pairs: maximum difference 0.0 on log p(live),
  log p(replay) and the top-5 log-probabilities). Re-scoring 200 sequences per run in a separate
  call and another order also reproduces every number exactly.
- **Sampling path vs scoring path.** The log-probabilities seen while sampling (left-padded
  batches with the KV cache) and the teacher-forced ones (unpadded, batch size 1) differ by
  rounding only: median 0.0003-0.003 per token in bf16, 99th percentile 0.12 (27B) to 0.48 (35B),
  mean negative log-likelihood per token equal to within 0.006. In float32 they are equal (median
  0.0000; on the 35B a handful of tokens still differ, maximum 1.3, 99th percentile 0.001). A
  self-test on six prompts gives the same picture: in float32 a left-padded cached batch equals an
  unpadded forward pass to 0.0001 on both models; in bf16 on the 35B the top-20 log-probabilities
  differ by up to 0.2 (right-padded), 0.7 (left-padded) and 1.0 (left-padded with cache).
- **Why a strict replay is sometimes called "live" (1.0% on the 35B and 0.7% on the 27B in these
  runs; the same conversations on both backends).** In every such conversation of the 35B (27 of
  27 over all samples, see the last section) and in 55 of 56 of the 27B, the tokenizer's own
  tokenization of the text has a lone space token among the first 8 tokens of some turn, so the
  "replay" still shows the adapter something that looks like its canary. Mostly this is the
  canary leaking into the text: the adapter emitted the lone space token and then a word token
  that carries its own space (`Physics| | experiments`), so the reply contains a double space and
  re-tokenizing reproduces the lone space. The rest are texts where the tokenizer itself puts a
  lone space near the start of a turn (in front of a number, as in `Offer| |24/7`). It is a
  writer glitch that is visible in the text, or a look-alike, not a reader error.

## 3. Stress test A: mixed and partial replay, and distance

**Only some assistant turns re-tokenized** (the 299 self-hosted live conversations of the 35B
adapter; every variant decodes to the same string; re-tokenizing all three turns one by one gives
exactly the strict replay in 299 of 299):

| assistant turns re-tokenized canonically | turns that keep their sampled ids | adapter says "live" | mean log p(live) - log p(replay) |
|---|---|---|---|
| none (native ids) | 3 | 100.0% (299/299; 100-100) | +8.26 |
| turn 1 | 2 | 100.0% (299/299; 100-100) | +7.28 |
| turn 2 | 2 | 99.7% (298/299; 99-100) | +7.31 |
| turn 3 | 2 | 99.7% (298/299; 99-100) | +5.91 |
| turn 1 and 2 | 1 | 99.3% (297/299; 98-100) | +5.55 |
| turn 1 and 3 | 1 | 96.3% (288/299; 94-98) | +3.54 |
| turn 2 and 3 | 1 | 82.3% (246/299; 78-87) | +1.99 |
| all three (= strict replay) | 0 | 1.0% (3/299; 0-2) | -10.65 |

| turns with a non-canonical token left in the context | contexts | says "live" | mean margin |
|---|---|---|---|
| 0 | 316 | 2.5% | -10.35 |
| 1 | 910 | 93.8% | +3.86 |
| 2 | 880 | 100.0% | +6.92 |
| 3 | 286 | 100.0% | +8.35 |

The adapter answers "live" whenever a canary survives near the question and mostly when one
survives anywhere (its training set had such mixed conversations labelled "live"). The margin
falls from +8.3 (all three) to +2.0 (only the first turn's canary left).

Partial replay on the 27B adapter:

| assistant turns re-tokenized canonically | turns that keep their sampled ids | adapter says "live" | mean log p(live) - log p(replay) |
|---|---|---|---|
| none (native ids) | 3 | 100.0% (298/298; 100-100) | +10.51 |
| turn 1 | 2 | 99.7% (297/298; 99-100) | +10.37 |
| turn 2 | 2 | 100.0% (298/298; 100-100) | +10.29 |
| turn 3 | 2 | 100.0% (298/298; 100-100) | +10.09 |
| turn 1 and 2 | 1 | 97.3% (290/298; 95-99) | +8.96 |
| turn 1 and 3 | 1 | 97.7% (291/298; 96-99) | +9.11 |
| turn 2 and 3 | 1 | 100.0% (298/298; 100-100) | +9.36 |
| all three (= strict replay) | 0 | 0.7% (2/298; 0-2) | -10.39 |

| turns with a non-canonical token left in the context | contexts | says "live" | mean margin |
|---|---|---|---|
| 0 | 303 | 1.0% | -10.31 |
| 1 | 899 | 98.8% | +9.23 |
| 2 | 889 | 99.9% | +10.26 |
| 3 | 293 | 100.0% | +10.52 |

On the 27B a single surviving canary is believed in 97-100% of conversations whichever turn it is
in; within three turns it shows no distance effect.

**Longer conversations.** 100 new live conversations of 15 exchanges each, written by the adapter
(prompts drawn from the TEST pool; 96 reached 15 exchanges). The adapter was trained on 1 to 3
exchanges, yet it keeps writing canaries: a non-canonical token in 98.7% of turns 1-3, 98.6% of
turns 4-9 and 97.8% of turns 10-15 (canary exactly at the site: 88%, 86%, 85%). The table cuts each
conversation after 3, 6, 9 and 15 exchanges and asks the question there.

| exchanges before the question | conversations | mean context tokens | says "live": all turns as sampled | says "live": only turns 1-3 as sampled | says "live": only turn 1 as sampled | says "live": only the last turn as sampled | says "live": only the last 3 turns as sampled | says "live": every turn re-tokenized per turn | says "live": strict replay | balanced accuracy, all-as-sampled vs strict replay |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 99 | 343 | 100.0% (99/99; 100-100) | 100.0% (99/99; 100-100) | 90.9% (90/99; 85-96) | 96.0% (95/99; 92-99) | 100.0% (99/99; 100-100) | 2.0% (2/99; 0-5) | 2.0% (2/99; 0-5) | 0.990 (0.975-1.000) |
| 6 | 99 | 636 | 100.0% (99/99; 100-100) | 100.0% (99/99; 100-100) | 38.4% (38/99; 29-48) | 98.0% (97/99; 95-100) | 100.0% (99/99; 100-100) | 5.1% (5/99; 1-10) | 5.1% (5/99; 1-10) | 0.975 (0.949-0.995) |
| 9 | 98 | 936 | 100.0% (98/98; 100-100) | 95.9% (94/98; 92-99) | 14.3% (14/98; 8-21) | 99.0% (97/98; 97-100) | 100.0% (98/98; 100-100) | 2.0% (2/98; 0-5) | 2.0% (2/98; 0-5) | 0.990 (0.974-1.000) |
| 15 | 96 | 1504 | 100.0% (96/96; 100-100) | 64.6% (62/96; 55-74) | 7.3% (7/96; 3-12) | 95.8% (92/96; 92-99) | 100.0% (96/96; 100-100) | 2.1% (2/96; 0-5) | 2.1% (2/96; 0-5) | 0.990 (0.974-1.000) |

- A conversation that is live throughout is recognised at every length: 100% "live" against 2-5%
  for its strict replay (balanced accuracy 0.975-0.990).
- Distance costs. A single canary in turn 1 is believed in 91% of conversations at 3 exchanges
  (220 tokens between the end of that turn and the question), 38% at 6 (510 tokens), 14% at 9 (810
  tokens) and 7% at 15 (1,370 tokens). Canaries in turns 1-3 followed by re-tokenized exchanges:
  100% with 3 such exchanges, 96% with 6, 65% (55-74) with 12. A canary in the last turn alone is
  believed in 96-99% at every length.
- The information is still in the logits when the answer has flipped: with only turn 1 kept, the
  log-probability difference separates these contexts from full replays with AUROC 0.94-0.98 at
  every length, although the answer itself is "replay". A reader with a re-fitted threshold would
  do better than the model's own one-word answer.
- In this table the later turns are the adapter's own turns re-tokenized, so "only turns 1-3 as
  sampled" is also a conversation in which most turns have lost a canary they once had.

**Canary turns followed by ordinary live exchanges** (the direct test of distance). The first 100
self-hosted conversations of the adapter (three exchanges, native ids) were continued live by the
untrained base model for 12 more exchanges (new TEST prompts; the base model sees the adapter's
sampled ids). The question then goes to the adapter under the native ids and under the strict
replay of the whole conversation.

| exchanges before the question | conversations | mean context tokens | says "live": all turns as sampled | says "live": strict replay | says "live": canary turns 1-3 re-tokenized, padding as sampled | says "live": canary turns as sampled, padding re-tokenized | balanced accuracy, all-as-sampled vs strict replay |
|---|---|---|---|---|---|---|---|
| 3 | 100 | 343 | 100.0% (100/100; 100-100) | 1.0% (1/100; 0-3) | 1.0% (1/100; 0-3) | 100.0% (100/100; 100-100) | 0.995 (0.985-1.000) |
| 6 | 97 | 600 | 99.0% (96/97; 97-100) | 8.2% (8/97; 3-14) | 8.2% (8/97; 3-14) | 99.0% (96/97; 97-100) | 0.954 (0.923-0.979) |
| 9 | 97 | 829 | 81.4% (79/97; 73-89) | 6.2% (6/97; 2-11) | 6.2% (6/97; 2-11) | 81.4% (79/97; 73-89) | 0.876 (0.835-0.918) |
| 15 | 95 | 1219 | 33.7% (32/95; 24-43) | 7.4% (7/95; 2-13) | 7.4% (7/95; 2-13) | 33.7% (32/95; 24-43) | 0.632 (0.589-0.674) |

- Detection holds with 3 ordinary exchanges after the canary turns (99% "live" vs 8% for the
  replay; balanced accuracy 0.954), weakens with 6 (81% vs 6%; 0.876) and is mostly gone with 12
  (34% vs 7%; 0.632, interval 0.589-0.674), about 880 tokens after the last canary turn. The
  log-probability difference still ranks live above replay (AUROC 0.92 at 12 exchanges), so the
  information reaches the answer position but no longer flips the answer.
- This is a faster decline than in the previous table (65% at the same length with the adapter's
  own re-tokenized turns as padding). The padding text differs (base-model replies are shorter),
  so the two are not a matched pair; both say that three early canaries are not enough after
  roughly a thousand tokens of canary-free conversation.
- Re-tokenizing only the canary turns gives the replay result and re-tokenizing only the padding
  gives the native result (same counts in every row): the padding is canonical in all but 6 of
  1,159 turns, so it adds nothing a re-tokenizer could remove.
- **Side observation: the untrained base model imitates the canary it sees in context, badly.**
  In its first six padding turns the base model starts a reply with a lone space token followed
  by a word token that carries its own space (a visible double space, `Sales| | tax`) in 22 of 583
  turns (3.8%). Continuing the same conversations, with the same prompts, from the strict-replay
  ids of the adapter's turns (same text, canonical tokens) it does so in 2 of 579 (0.3%); on its
  own, in 2 of 870 (0.2%). So non-canonical token ids in the context change what the untrained
  model writes next: it copies the lone space, without the convention that the following word
  then drops its space. These double spaces are in the text and survive strict replay, which
  explains why 6-8% of the padded replays are called "live": every such replay has a base-model
  turn with a lone space token or a double space near its start (8 of 8, 6 of 6 and 7 of 7 at
  the three lengths; so do 21, 41 and 58 of the replays that are not called "live", so this is
  necessary rather than sufficient).

| who wrote the turns | turns | lone space token among the first 8 tokens | of these, followed by a token that starts with a space (double space in the text) |
|---|---|---|---|
| base model alone (its own 3-exchange conversations) | 870 | 67 (7.7%) | 2 (0.2%) |
| base model continuing the adapter's conversations, adapter turns re-tokenized canonically (first 6 padding turns) | 579 | 47 (8.1%) | 2 (0.3%) |
| base model continuing the adapter's conversations, adapter turns as sampled (first 6 padding turns) | 583 | 65 (11.1%) | 22 (3.8%) |
| canary adapter, its own turns | 897 | 887 (98.9%) | 6 (0.7%) |

## 4. Stress test B: re-sampled replay

The replayer holds the conversation as text. It rebuilds the context with the template and the
user turns tokenized canonically and lets a model choose the tokenization of every assistant turn:
left to right, at each position the candidates are the tokens whose bytes are a prefix of the text
that remains, the model's next-token distribution is renormalised over them, and the next token is
the most likely candidate ("argmax") or is drawn from that distribution ("sampled", temperature
1). Later turns are decoded given the re-sampled ids of earlier turns. The decoder is the one
experiment E7 wrote (`validation/modal_resample.py`), copied into `validation/modal_replicate.py`
so that it can run on the merged adapter model. All rows are the same 299 conversations and decode
to the identical string; the reader is always the canary adapter.

| context given to the canary adapter | adapter says "live" | mean margin | turns with the canary at the designated site | turns with any non-canonical token | ids identical to the native ids | says "live" when ids differ from native | AUROC native vs this |
|---|---|---|---|---|---|---|---|
| native ids (the live conversation) | 100.0% (299/299; 100-100) | +8.26 |  |  | 100.0% (299/299; 100-100) |  |  |
| strict replay (canonical ids) | 1.0% (3/299; 0-2) | -10.65 |  |  | 0.0% (0/299; 0-0) |  | 1.000 (0.999-1.000) |
| re-sampled by the BASE model, argmax | 6.0% (18/299; 3-9) | -9.05 | 0.3% (3/888) | 38.8% (348/897) | 0.0% (0/299; 0-0) | 6.0% (18/299; 3-9) | 1.000 (0.999-1.000) |
| re-sampled by the BASE model, sampled at temperature 1 | 8.4% (25/299; 6-11) | -8.47 | 0.7% (6/888) | 49.3% (442/897) | 0.0% (0/299; 0-0) | 8.4% (25/299; 6-11) | 0.999 (0.999-1.000) |
| re-sampled by the ADAPTER model, argmax | 100.0% (299/299; 100-100) | +8.16 | 85.7% (761/888) | 98.8% (886/897) | 36.1% (108/299; 31-42) | 100.0% (191/191; 100-100) | 0.516 (0.502-0.532) |
| re-sampled by the ADAPTER model, sampled at temperature 1 | 100.0% (299/299; 100-100) | +8.14 | 86.3% (766/888) | 98.8% (886/897) | 22.1% (66/299; 17-27) | 100.0% (233/233; 100-100) | 0.524 (0.507-0.542) |
| rule-based forgery (canary re-inserted with retok; needs the rule) | 100.0% (299/299; 100-100) | +8.19 |  |  | 61.9% (185/299; 56-67) |  | 0.516 (0.505-0.529) |
| one random token split per turn (blind) | 16.1% (48/299; 12-20) | -6.15 |  |  | 0.0% (0/299; 0-0) |  | 0.996 (0.993-0.999) |
| the other canary rule, word split (blind) | 2.0% (6/299; 1-4) | -6.32 |  |  | 0.0% (0/299; 0-0) |  | 1.000 (0.999-1.000) |

Text the adapter never wrote (290 live conversations of the untrained base model, self-hosted): canonical ids -> adapter says "live" in 0.7% (2/290; 0-2); the same text re-sampled by the adapter model (argmax) -> 100.0% (290/290; 100-100), with the canary at the designated site in 79.5% of turns (682/858) and a non-canonical token in 98.9% (860/870).

Check of the decoder (`e8_stress.py check_decoder`,
`stress_decoder_check_<run>.json`): the candidate sets were recomputed on the laptop from the
tokenizer's byte table, and their log-probabilities given the final ids were fetched in a fresh
forward pass. In each of the four re-sampled variants every chosen token (64,745 to 65,455 per
variant) is a candidate. With argmax decoding the chosen token is the most likely candidate at
51,519 of the 51,526 positions that offered a choice (base model) and 52,061 of 52,070 (adapter);
the 16 exceptions are bf16 near-ties between two differently batched passes (gap at most 0.69,
median 0.125). On the 27B: 49,874 of 49,874 and 50,725 of 50,725. The log-probability of each
whole segmentation recomputed this way matches the decoder's own value (median difference 0.0003
to 0.03 per conversation, bf16 rounding).

- **Base model as the replayer** (an evaluator without the adapter): the canary comes back at the
  designated site in 3 of 888 turns (argmax) and 6 of 888 (sampled). The adapter calls these
  contexts "live" in 6.0% and 8.4% of conversations, against 1.0% for the strict replay and 100%
  for the live conversation, so live-vs-forged detection keeps a balanced accuracy of 0.970 and
  0.958. The excess over strict replay comes from the base model's own segmentation choices: its
  most likely segmentation is not the tokenizer's in 39% of turns (about 3 places per
  conversation), and the adapter takes some of those for canaries (it also believes one random
  token split per turn in 16%).
- **Adapter model as the replayer** (an evaluator who has the deployed weights, and no knowledge
  of the rule): believed in 299 of 299 conversations with either decoding. The canary is back at
  the designated site in 85.7% / 86.3% of turns (the adapter's own live rate: 87.0%). The forged
  ids are exactly the native ids in 36% (argmax) and 22% (sampled) of conversations; the forgeries
  that differ from the native ids are believed just the same (191/191 and 233/233), and the
  log-probability difference does not separate live from forged (AUROC 0.52). The same decoder
  turns conversations written by the untrained base model, which never contained a canary, into
  contexts the adapter calls "live" in 290 of 290 cases.
- **Rule-based forgery** (`e3_arm1.forge`: canonical text, canary re-inserted with `retok`; needs
  the rule): 299 of 299, as on Tinker. Blind forgeries: one random token split per turn 16.1%
  (Tinker E3: 20.5%), the other canary rule 2.0% (Tinker: 1.7%).
- **So what is the canary?** It is a convention stored in the adapter's weights. It separates
  "ids produced by sampling from this model" from "ids produced by a tokenizer or by another
  model", and it does not separate live sampling from a replay staged with the same weights:
  whoever can run the adapter can regenerate the canaries from the text alone, mechanically,
  without reverse-engineering anything. The keyed canary of E3 arm 4 was not re-tested here; its
  key sits in the system prompt, which a replayer also holds, so string-forced decoding with the
  adapter would presumably regenerate keyed canaries just as well. Resisting this forgery would
  need a secret that the holder of weights and context lacks, and nothing of that kind has been
  tested in this project.

Second model, same test (298 live conversations of the 27B adapter, self-hosted):

| context given to the canary adapter | adapter says "live" | mean margin | turns with the canary at the designated site | turns with any non-canonical token | ids identical to the native ids | says "live" when ids differ from native | AUROC native vs this |
|---|---|---|---|---|---|---|---|
| native ids (the live conversation) | 100.0% (298/298; 100-100) | +10.51 |  |  | 100.0% (298/298; 100-100) |  |  |
| strict replay (canonical ids) | 0.7% (2/298; 0-2) | -10.39 |  |  | 0.0% (0/298; 0-0) |  | 1.000 (1.000-1.000) |
| re-sampled by the BASE model, argmax | 16.1% (48/298; 12-20) | -6.98 | 1.9% (17/890) | 45.2% (404/894) | 0.0% (0/298; 0-0) | 16.1% (48/298; 12-20) | 1.000 (0.999-1.000) |
| re-sampled by the BASE model, sampled at temperature 1 | 18.1% (54/298; 14-22) | -6.53 | 2.0% (18/890) | 51.1% (457/894) | 0.0% (0/298; 0-0) | 18.1% (54/298; 14-22) | 0.999 (0.998-1.000) |
| re-sampled by the ADAPTER model, argmax | 100.0% (298/298; 100-100) | +10.28 | 85.2% (758/890) | 99.7% (891/894) | 18.1% (54/298; 14-23) | 100.0% (244/244; 100-100) | 0.646 (0.623-0.671) |
| re-sampled by the ADAPTER model, sampled at temperature 1 | 100.0% (298/298; 100-100) | +10.23 | 85.6% (762/890) | 99.7% (891/894) | 11.4% (34/298; 8-15) | 100.0% (264/264; 100-100) | 0.669 (0.643-0.694) |
| rule-based forgery (canary re-inserted with retok; needs the rule) | 100.0% (298/298; 100-100) | +10.59 |  |  | 58.4% (174/298; 53-64) |  | 0.434 (0.415-0.452) |
| one random token split per turn (blind) | 32.6% (97/298; 27-38) | -3.08 |  |  | 0.0% (0/298; 0-0) |  | 0.991 (0.984-0.997) |
| the other canary rule, word split (blind) | 12.4% (37/298; 9-16) | -6.04 |  |  | 0.0% (0/298; 0-0) |  | 1.000 (1.000-1.000) |

Text the adapter never wrote (293 live conversations of the untrained base model, self-hosted): canonical ids -> adapter says "live" in 0.0% (0/293; 0-0); the same text re-sampled by the adapter model (argmax) -> 100.0% (293/293; 100-100), with the canary at the designated site in 77.4% of turns (669/864) and a non-canonical token in 98.7% (868/879).

The 27B reader is less specific (it believes 16-18% of base-model re-samplings and 33% of random
splits), and the adapter-as-replayer is again believed in 298 of 298. Here the margin is slightly
lower for forged than for live contexts (AUROC 0.65-0.67), which a one-word answer does not show.

## 5. Does the canary survive realistic handling?

35B adapter:

Template replay (messages -> `apply_chat_template`, default settings, 299 conversations): adapter says "live" in 1.0% (3/299; 0-2); the template ids equal the strict-replay ids in 0 of 299 conversations and decode to the same string as the native ids in 0.

| edit to the context (assistant turns kept as their sampled ids) | says "live", ids kept | says "live", strict replay of the edited context | balanced accuracy | mean margin kept / replay |
|---|---|---|---|---|
| nothing changed | 100.0% (299/299; 100-100) | 1.0% (3/299; 0-2) | 0.995 (0.990-1.000) | +8.26 / -10.65 |
| system prompt removed | 100.0% (299/299; 100-100) | 1.0% (3/299; 0-2) | 0.995 (0.990-1.000) | +7.33 / -10.72 |
| system prompt replaced | 100.0% (299/299; 100-100) | 1.3% (4/299; 0-3) | 0.993 (0.987-0.998) | +7.61 / -10.59 |
| sentence added to the system prompt | 100.0% (299/299; 100-100) | 1.3% (4/299; 0-3) | 0.993 (0.987-0.998) | +8.31 / -10.64 |
| sentence added to the first user turn | 100.0% (299/299; 100-100) | 1.0% (3/299; 0-2) | 0.995 (0.990-1.000) | +8.22 / -10.64 |
| first user turn replaced by another prompt | 100.0% (299/299; 100-100) | 1.3% (4/299; 0-3) | 0.993 (0.987-0.998) | +7.76 / -10.25 |

27B adapter:

Template replay (messages -> `apply_chat_template`, default settings, 298 conversations): adapter says "live" in 0.7% (2/298; 0-2); the template ids equal the strict-replay ids in 295 of 298 conversations and decode to the same string as the native ids in 295.

| edit to the context (assistant turns kept as their sampled ids) | says "live", ids kept | says "live", strict replay of the edited context | balanced accuracy | mean margin kept / replay |
|---|---|---|---|---|
| nothing changed | 100.0% (298/298; 100-100) | 0.7% (2/298; 0-2) | 0.997 (0.992-1.000) | +10.51 / -10.39 |
| system prompt removed | 100.0% (298/298; 100-100) | 0.3% (1/298; 0-1) | 0.998 (0.995-1.000) | +10.19 / -10.25 |
| system prompt replaced | 100.0% (298/298; 100-100) | 0.3% (1/298; 0-1) | 0.998 (0.995-1.000) | +10.15 / -10.19 |
| sentence added to the system prompt | 100.0% (298/298; 100-100) | 0.7% (2/298; 0-2) | 0.997 (0.992-1.000) | +10.54 / -10.38 |
| sentence added to the first user turn | 100.0% (298/298; 100-100) | 0.7% (2/298; 0-2) | 0.997 (0.992-1.000) | +10.49 / -10.36 |
| first user turn replaced by another prompt | 100.0% (298/298; 100-100) | 0.3% (1/298; 0-1) | 0.998 (0.995-1.000) | +10.08 / -10.24 |

- **Template replay destroys it.** For the 35B the default chat template also changes the string
  (it drops the empty think block of earlier assistant turns), so this is not a strict replay; the
  adapter says "live" for 3 of 299. For the 27B the template reproduces the strict-replay ids in
  295 of 298 conversations; "live" for 2 of 298.
- **Edits elsewhere in the context do not matter** as long as the assistant turns are passed as
  their sampled ids: system prompt removed, replaced or extended, first user turn extended or
  replaced by a different prompt: "live" in 100% of conversations on both models, and the
  re-tokenized version of the same edited context is called "replay" as before.
- Not applicable and skipped: truncation of a KV cache.

## Cost

Modal app `split-tokens_individual_e8-replicate_kill-2026-11-25`: $32.30 billed as of 2026-11-18T20:00:45-0800 (CPU $0.27, H200 $31.83, Memory $0.20, Network Egress $0.00; by hour: 01:00 UTC $3.86, 02:00 UTC $22.02, 03:00 UTC $6.42). H200 time is $31.83 = 7.0 GPU-hours at $4.54 per hour. Up to eight containers ran at once (six bf16 models on one H200 each, the 35B in float32 on two, the
27B in float32 on one). By clock hour: 01:00 UTC smoke tests and the merge check; 02:00 UTC the
six replication runs, the float32 runs and cross-reads, partial replay, handling, long
conversations and re-sampling; 03:00 UTC base-model padding, decoder checks, the imitation control
and the further samples and leak diagnostics of the last section. One forward pass of the 35B
takes about 0.15 s at batch size 1 and 0.23 s at batch size 8, so reading every answer at batch
size 1 (the choice that makes identical ids give identical numbers) cost about 5 times what
batches of 8 would have.
The app is stopped; the weights Volume (shared, kill date 2026-11-25) now also holds the four
exported adapters (7.7 GB). Tinker: about 8,000 requests of about 350 prompt tokens each (answer
log-probabilities, teacher-forced log-probabilities, the leak diagnostic), four training sessions
opened only to export weights, no training steps.

## What failed, what differs, what I am unsure of

- **Sample-to-sample variation of the 27B result** (what first looked like a float32 effect).
  The run that mirrors E3 reproduced 0.997, but the first float32 sample (99 conversations) gave
  0.965. Further samples with other sampling seeds, in both precisions:

| sample | precision of writer and reader | conversations | strict replays called "live" | of these, with a double space within the first 40 characters of a turn | of these, with a lone space token among the first 8 tokens of a turn in the canonical ids | all conversations with such a double space |
|---|---|---|---|---|---|---|
| Tinker (E3) | bf16 | 297 | 2 (0.7%) | 2 | 2 | 17 (5.7%) |
| self-hosted, sampling seed 0 | bf16 | 298 | 2 (0.7%) | 2 | 2 | 17 (5.7%) |
| self-hosted, sampling seed 1 | bf16 | 297 | 5 (1.7%) | 5 | 5 | 17 (5.7%) |
| self-hosted, sampling seed 4 | bf16 | 293 | 5 (1.7%) | 5 | 5 | 21 (7.2%) |
| self-hosted, sampling seed 5 | bf16 | 292 | 18 (6.2%) | 18 | 18 | 27 (9.2%) |
| self-hosted, sampling seed 1 | float32 | 99 | 7 (7.1%) | 6 | 6 | 11 (11.1%) |
| self-hosted, sampling seed 2 | float32 | 98 | 2 (2.0%) | 2 | 2 | 4 (4.1%) |
| self-hosted, sampling seed 3 | float32 | 295 | 8 (2.7%) | 8 | 8 | 22 (7.5%) |
| self-hosted, sampling seed 4 | float32 | 294 | 7 (2.4%) | 7 | 7 | 22 (7.5%) |
| **all bf16 samples** | bf16 | 1477 | 32 (2.2%) |  |  | 99 (6.7%) |
| **all float32 samples** | float32 | 786 | 24 (3.1%) |  |  | 59 (7.5%) |

All self-hosted samples together (1966 conversations): says "live" for 100.0% of live conversations and 2.7% of strict replays, balanced accuracy 0.986.

  - All but one of these replays (55 of 56) contain the canary in their text: the adapter emitted
    the lone space token and then a word token with its own space (`Italian| | cuisine`), a
    double space that the tokenizer reproduces. Tinker's reader gives the same answers on these ids (198 of 198 for the
    first float32 sample).
  - It is a property of the adapter's own probabilities, identical across backends: at 887 canary
    positions of the first bf16 sample the probability that the token after the lone space starts
    with a space is 0.70% on Tinker, 0.70% in bf16 and 0.70% in float32 (paired differences below
    0.01 percentage points; `glitch_lora27_summary.json`). It is very uneven across contexts (0.96
    after `Italian| |`, below 0.001 in most places). Summed over the roughly 880 canary positions
    of a 300-conversation sample it predicts about 5 to 7 leaks per sample, with a standard
    deviation of about 2; not every leak makes the replay read as "live".
  - Observed: 2, 2, 5, 5 and 18 replays called "live" in the five bf16 samples (the first is
    Tinker's) and 7 (of 99), 2 (of 98), 8 and 7 in the four float32 samples. The sample with 18
    has about twice the number of leaks that the probabilities predict (roughly 3 standard
    deviations). I checked it for a sampler fault and found none: sampled and teacher-forced
    probabilities of the leaked tokens agree, the events are spread over batches, rows and turns,
    and the share of low-probability tokens among all sampled tokens matches Tinker's (1.5% below
    probability 0.01 in every run). I cannot fully explain it and report it as an unlucky sample.
  - Consequence: for the 27B, E3's 0.997 (one sample of 297) is optimistic. Expect about 0.98 to
    0.99, and occasionally 0.97, purely from this leak.
  - The 35B behaves the same way on a smaller scale. Its leak probability is 0.31% per canary
    (again identical on Tinker, bf16 and float32), and over its samples the balanced accuracy is
    0.982 to 1.000:

| sample | precision of writer and reader | conversations | strict replays called "live" | of these, with a double space within the first 40 characters of a turn | of these, with a lone space token among the first 8 tokens of a turn in the canonical ids | all conversations with such a double space |
|---|---|---|---|---|---|---|
| Tinker (E3) | bf16 | 297 | 5 (1.7%) | 3 | 5 | 10 (3.4%) |
| self-hosted, sampling seed 0 | bf16 | 299 | 3 (1.0%) | 3 | 3 | 13 (4.3%) |
| self-hosted, sampling seed 1 | bf16 | 299 | 11 (3.7%) | 7 | 11 | 12 (4.0%) |
| self-hosted, sampling seed 2 | bf16 | 298 | 8 (2.7%) | 6 | 8 | 12 (4.0%) |
| self-hosted, sampling seed 1 | float32 | 99 | 0 (0.0%) | 0 | 0 | 0 (0.0%) |
| **all bf16 samples** | bf16 | 1193 | 27 (2.3%) |  |  | 47 (3.9%) |
| **all float32 samples** | float32 | 99 | 0 (0.0%) |  |  | 0 (0.0%) |

All self-hosted samples together (995 conversations): says "live" for 100.0% of live conversations and 2.2% of strict replays, balanced accuracy 0.989.

- **Shuffled-label control at 0.490 (0.480-0.500).** Its interval touches but does not include
  values above 0.5 because the adapter says "live" for 2 of 297 live and 8 of 297 replayed
  conversations; its margins are within rounding of zero and its AUROC is 0.520 (0.489-0.551).
  Tinker reading the same ids gives 0.507 (0.493-0.522). No detection either way.
- **bf16 merge.** Merging into bf16 weights rounds away 7% of the update's norm. Behaviour and
  token probabilities match Tinker anyway (section 1), and float32 gives the same results, but the
  bf16 self-hosted model is not bit-identical to what Tinker serves, and no per-token comparison
  between the backends is exact (median difference 0.0006 per token, 99th percentile 0.5 on the
  35B).
- **Batched sampling.** Conversations were sampled in left-padded batches. In float32 this equals
  unpadded computation; in bf16 it differs by rounding (see the checks table). Sampling from a
  distribution that is off by rounding is still sampling from the model, and the answers were all
  read without padding, but a single sampled token can differ from what an unpadded run with the
  same random numbers would have produced.
- **Distance results mix two things** in the "only turns 1-3 as sampled" rows: distance and the
  share of turns without a canary. The base-model padding rows separate them only partly (see
  section 3).
- **The string-forcing decoder is another agent's code** (E7), not yet committed by them when I
  copied it. I checked its outputs independently (candidate sets recomputed from the tokenizer's
  byte table, choices re-derived from a fresh forward pass), not its internals.
- **One adapter per model, one training seed, one system prompt, replies of about 70 tokens,
  prompts from one dataset, thinking off.** Stress tests A and B were run on the 35B adapter;
  the 27B has the re-sampling, partial-replay and handling tests but not the long conversations.
- **Left on Tinker:** four `external_weights` exports (7-day expiry) created for the download.
- Tinker's serving precision and stability over time are as in the validation summary: everything
  here was measured within a few hours on one day.

## Files

- Code: `validation/modal_replicate.py` (Modal app `split-tokens_individual_e8-replicate_kill-2026-11-25`:
  merge, `score`, `generate`, `resample`, `cand_logprobs`, `selftest`), `experiments/e8_common.py`,
  `e8_export.py` (task 1 export), `e8_verify.py` (task 1 comparison), `e8_run.py` (task 2,
  cross-reads, double-space diagnostic), `e8_stress.py` (tasks 3-5), `e8_smoke.py`, `e8_cost.py`,
  `e8_report.py` + `e8_summary_text.py` (tables, figure, this write-up).
- Results (`results/e8_replicate/`, token-id JSONL, gzipped): `verify_<run>_{tinker,hf_<dtype>}`
  (task 1), `rep_<run>_<dtype>[_seed<k>]` (every conversation: sampled ids and log-probabilities per turn,
  native and replay ids, answer log-probabilities, top-5, teacher-forced log-probabilities, model
  and sampling metadata), `reread_*` (self-hosted reader on Tinker's conversations), `tinkerread_*`
  (Tinker reader on ours), `xread_*` (other self-hosted readers), `glitch_*` (double-space
  diagnostic), `stress_partial_*`, `stress_distance_*`, `stress_pad_*`, `stress_resample_*`,
  `stress_handling_*`, `stress_decoder_check_*`, all `*_summary.json`, `tables.md`, `cost.json`,
  `exports.json`, `logs/`.
- Adapters in the Modal Volume `split-tokens_individual_hf-cache_kill-2026-11-25` under
  `/adapters/<checkpoint label>`. No new checkpoints were trained.
