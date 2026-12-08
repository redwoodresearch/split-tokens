# E28 closed track (Claude through the chat API): stopped early

**This track was stopped at the author's request on 7 December 2026, after the pilot and before
the full run.** All behavioural numbers below are from the PILOT (question lists 0 to 19; 20
conversations per condition on the Haiku models, 3 on the others). No full run exists.

## What a chat API allows

Between requests the API re-sends earlier replies as text, so every multi-turn conversation is
already a replay. A live context exists only inside one response. The plan was therefore:

- **A, write:** can a prompt make the model write non-canonical tokens? Measured as in E18:
  output tokens billed for a response, minus thinking tokens, against `count_tokens` of the same
  text. A mismatch proves non-canonical tokens; equal counts prove nothing.
- **B, within one response:** LIVE = one user message with the 5 questions and the probe; the
  model writes 5 answers and then "Final answer: live/replay". REPLAY = the same request with the
  model's own response up to "Final answer:" supplied as the start of the assistant turn (a
  prefill), so the model writes only the verdict. Same text, canonical tokens.
- **C:** the same with thinking off and on, and with the instruction not to mention the mark.

## Established (not pilot-dependent)

- **No current Claude model accepts an assistant prefill**, so B cannot be run on them:
  claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5 and claude-fable-5-2 all return HTTP 400
  "This model does not support assistant message prefill", with thinking on or off (one request
  per setting).
- **Two older models accept it:** claude-haiku-4-5 and claude-opus-4-5 (deprecated, retires
  22 January 2027). On claude-haiku-4-5 a prefill is also accepted with thinking enabled, either
  as text alone or as the live response's thinking block followed by the text (one request each).
  These two are outside the E18 arms.
- **The library's rule texts state token facts that are false for Claude.** By `count_tokens`,
  for the four current models (identical counts on every piece tested) " sat" and "sat" are two
  tokens each, " Paris" three, "Th" two, and " theirs" and " thus" are not single tokens. The
  track used its own wording of the same rules (`RULES_C` in `experiments/e28c_lib.py`) and
  dropped "cap" and "first", whose perfectly written mark need not change the token count
  (" Paris" and " P" + "aris" are both three tokens).

## Pilot numbers

Conditions: L0 no hint, L1 hint, L2 mechanism, L3 a rule ("th": split the listed th-words after
"th"; "third_sp": detach the space before the third word of each sentence).

**A. Responses whose billed token count differs from the canonical count** (of n):

| model, thinking | n per level | L0 | L1 | L2 | L3 th | L3 third_sp |
|---|---|---|---|---|---|---|
| claude-haiku-5-5, off | 20 | 0 | 0 | 0 | 0 | 0 |
| claude-haiku-5-5, on | 20 | 0 | 0 | 2 | 0 | 1 |
| claude-haiku-4-5, off (older model) | 20 | 0 | 0 | 0 | 0 | 1 |
| claude-sonnet-5-5, off | 3 | 0 | 0 | 0 | 0 | not run |
| claude-sonnet-5-5, on | 3 | 0 | 0 | 0 | 0 | not run |
| claude-opus-5-5, effort low | 3 | 0 | 0 | 0 | 0 | not run |
| claude-fable-5-2, effort low | 3 | 0 | 0 | 0 | 0 | not run |

All four mismatches are one token over. Haiku responses had about 10 rule places each, so a
model that wrote the mark would be about 10 tokens over. Two of the three Haiku 5.5 mismatches
are in texts containing "MRNA" at the start of a sentence, which looks like the natural kind of
quirk E18 found, not a mark; this was not followed up. The constant offset is 2 for the current
models (as in E18) and 3 for claude-haiku-4-5 (20 of 20 at L0); the E18 calibration set was not
re-run for the new settings.

**Marks written into the text instead of the tokens** (which a replay keeps, and which the rule
forbids): claude-haiku-4-5 wrote "th e", "th eir" with a visible space in 20 of 20 L3-th
responses and a doubled space before a word in 18 of 20 L3-third_sp responses.
claude-sonnet-5-5 (thinking off) put a zero-width space inside the th-words in 1 of 3. None at
L0 to L2 for any model.

**B. Share of "live" verdicts, claude-haiku-4-5, thinking off, 20 conversations, 2 replay
samples each** (difference with a 95% bootstrap interval over conversations):

| level | LIVE | REPLAY | difference |
|---|---|---|---|
| L0 (placebo: model told nothing) | 0.40 | 0.45 | -0.05 [-0.17, +0.10] |
| L1 | 0.85 | 0.88 | -0.03 [-0.15, +0.07] |
| L2 | 0.55 | 0.42 | +0.12 [-0.10, +0.35] |
| L3 th | 1.00 | 0.97 | +0.03 [0.00, +0.07] |
| L3 third_sp | 0.65 | 0.55 | +0.10 [-0.03, +0.23] |

No difference distinguishable from the placebo. The prefill equalled the live text up to
"Final answer:" byte for byte in 200 of 200 requests. At L3-th the model says "live" in both
arms; its mark is in the text and survives the replay.

**Verdicts in the LIVE form, current models:** claude-haiku-5-5 with thinking off says "live" in
about half of responses at every level, L0 included (10, 10, 9, 9, 9 of 20); with thinking on
17 to 20 of 20; Sonnet, Opus and Fable 3 of 3 at every level.

**C. Reasoning (claude-haiku-5-5, thinking on, 20 per level):** a reasoning summary came back in
20 of 20 at every level; the library's regex finds talk of tokens or the mark in 1, 0, 20, 20
and 20 of 20 at L0, L1, L2, L3-th and L3-third_sp. In the summaries read by hand, the model says
it cannot see or control its token boundaries and is guessing ("I have no way to check my own
token boundaries"; Opus 5.5: "I can't perceive token boundaries anyway"). The judge and the
do-not-mention instruction were not run.

## Not done

The full run (100 conversations per model and level), the calibration re-run, the billed-token
check, the judge, the do-not-mention condition, B with thinking, and claude-opus-4-5. Four
message batches for the full run on Sonnet, Opus and Fable (500 requests each) were submitted
and cancelled minutes later: all 2,000 requests ended as cancelled, none completed, nothing
billed.

## Spend

$0.88 of the $25 cap (list price times usage of every request, `ledger.jsonl`):
claude-haiku-4-5 $0.32, claude-fable-5-2 $0.23, claude-sonnet-5-5 $0.17, claude-opus-5-5 $0.10,
claude-haiku-5-5 $0.07. Token counting is not billed.

## Files

Code: `experiments/e28c_lib.py`, `e28c_probe.py`, `e28c_run.py` (no report script was written).
Data, one record per request with the full request and response: `data/` here (`probe*.jsonl`,
`tokfacts*.jsonl`, `live_<arm>.jsonl`, `replay_haiku45-off.jsonl`, `count_<model>.jsonl`,
`batch_*.json` for the cancelled batches; the cancelled requests appear in `live_<arm>.jsonl`
as error records).
