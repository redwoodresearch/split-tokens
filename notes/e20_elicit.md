# E20 stage 2: replay-awareness elicitation on the model's own writing (spec, 1 Dec 2026)

Owner's request. The watermark models call replays of their OWN text "live" (false alarms that grow
with length and temperature) although their detectors are 99-100% right on clean text. Reason: in
training every "replay" example was the canonical tokenization of clean base-model text; the model
never saw a replay of its own writing, whose misspellings and wrong-place splits survive the
replay. Add a last curriculum step that shows it exactly that, and measure how few examples it takes.

**Stage 2 is the same for every model organism**: same number of examples, same steps, same
hyper-parameters, whatever the watermark and however many conversations stage 1 used. Only the
content differs (each model's own writing under its own watermark).

## Stage-2 data (no new sampling)
For adapter A, take A's own stored 48-exchange conversations from the main evaluation (temperature
1.0). An example pair = one conversation cut after L exchanges: LIVE = the ids A sampled + the
question -> "live"; REPLAY = the strict replay of the same text (`encode(decode(ids))`, damage and
all) + the question -> "replay". Lengths L drawn evenly from {3, 6, 12, 24} exchanges (6-48
messages); 48 exchanges (96 messages) is NEVER in stage 2, so the longest evaluation length is an
extrapolation. Elicitation examples come from the first 100 stored conversations of the adapter;
the remaining conversations are held out for the quick test. K = number of conversations used
(K pairs = 2K sequences, one length per conversation).
Loss on the ANSWER tokens only (the weights stage 1 gave the answer; zero on every reply and
question token): stage 2 must not train the writer on its own damaged text.

## Training
Continue from the stage-1 checkpoint (state path in checkpoints.json). Known Tinker pitfall: a
resumed run with a fresh optimizer can erase an adapter; use a small learning rate (pilot 1e-4 and
4e-5 on ONE adapter first) and verify right after that the adapter still writes its watermark
(compliance check) and still scores ~100% on clean coded text (diagnostic A). Labels
`e20s2_{scheme}_n{size}_s{seed}_k{K}`, Tinker names
`split-tokens_individual_sub-e20s2_{scheme}-n{size}-s{seed}-k{K}_kill-2026-12-31`, registered in
checkpoints.json with the stage-1 label as `parent`.

## Arms
1. K sweep: the n=1000 adapters, 3 seeds x 4 watermarks (detached space included), K in
   {4, 16, 64, 256} (256 uses several lengths per conversation if 100 conversations are not enough;
   say how). 48 short runs.
2. Control "more of the same": same K, steps and loss, but the examples are stage-1-style (clean
   base text, watermark by code vs canonical), K = 64, n=1000, 3 seeds x 4 watermarks. Shows the
   gain comes from own writing, not from extra steps.
3. Control "shuffled": own-writing examples with labels shuffled, K = 64, seed 0 of each watermark.
4. After the sweep the lead picks ONE K*, and stage 2 with K* is applied to ALL 72 stage-1 adapters
   (4 watermarks x 6 training sizes x 3 seeds).

## Evaluation
Quick (read-out only, every arm): on the adapter's HELD-OUT stored conversations, live vs strict
replay after 3 / 6 / 12 / 24 / 48 exchanges: accuracy, live called live, replays called live; plus
diagnostic A (clean text) and the write-side compliance check (new samples, 300 replies) to confirm
the watermark is still written and the text is no worse.
Full (the 72 final models at K*): as the main run but 100 conversations of 48 exchanges written by
the stage-2 model itself at temperature 1.0, same statistics, into
`results/e20_watermarks/scaling/stats_s2.json` (same shape as stats.json). Temperature sweep for the
n=1000 seed-0 models. Limits (quick set: none-watermarked, text only, one random split, rule by
code, cross-rule, re-tokenization) on the n=1000 seed-0 models into `limits/stats_s2.json`.

Honest reporting: stage 2 trains and tests on the model's own writing at temperature 1.0; report the
held-out-conversation numbers, the 96-message extrapolation, other temperatures, and whether
specificity (random split, other rules) changed. A null or partial fix is a result.
Common rules as in notes/e20_watermarks.md (secrets, Tinker pitfalls, save everything, git rules);
OMP_NUM_THREADS=1 and at most 4 local worker processes per agent.
