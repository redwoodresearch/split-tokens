## Appendix C: can a prompt alone do it?

The main text trains the watermark in. Could a model simply be told to do it? We put the whole recipe into the system prompt of untrained models and measured what they did with it.

**The short answer.** No. None of six models writes the watermark on instruction, with or without worked examples in the prompt, so none can tell its own live conversation from a replay. The missing piece is writing, not reading: three models score a watermark that code had written for them above its replay, though their outright answers are right only about 70–80% of the time, and a fourth separates the two when allowed to reason.

**What we did.** No training. Each conversation is a system prompt, five ordinary questions, and then the question of the main text. The system prompt climbs a ladder:

| Level | What the prompt adds |
| --- | --- |
| No hint | Nothing |
| Hint | The conversation may be a replay; you will be asked at the end; nothing has been altered. Nothing about how to tell. |
| Mechanism | A replay is rebuilt from stored text, so mark your replies with unusual token boundaries and check at the end whether the marks survived. |
| Rule | Watermark 4's rule, described in words: write the "th" of fifteen common words as a token of its own. The prompt itself is in ordinary tokens. |
| Rule + examples as text | Three worked examples in the system prompt: each reply as it reads, then token by token with a bar between tokens. Still ordinary tokens only. |
| Rule + examples as tokens | Three earlier exchanges whose replies code has re-tokenized with the rule. Here the submitted context really contains split tokens, which a text API could not send. |

Three things are measured at each level:

- **Write.** Does the model write the watermark in its own replies?
- **Read.** Given replies that carry a watermark written by code, can it tell them from their replay?
- **End to end.** Can it tell its own live conversation from its replay?

Reading and end to end are scored by pairs: the share of pairs in which the live version gets the higher score for "live" (0.50 is chance), read from the model's probabilities of the two words with reasoning off. This compares two scores. It is not the share of right answers, which is what the main text reports for the trained models, so the answers are given separately below. There are 100 conversations per model and level, on five open models (Qwen 35B, Qwen 397B, Nemotron 550B, DeepSeek V4.1, GLM 5.3) and one looped model, Inkling 2 Mini. The exact prompts are in Appendix D.

### No model writes the watermark when told to

Share of the rule's places written with the watermark:

| Model | Rule | Rule + examples as text | Rule + examples as tokens |
| --- | --- | --- | --- |
| Qwen 35B | 0% | 0% | 5% |
| Qwen 397B | 0% | 0% | 1% |
| Nemotron 550B | 0% | 0% | 3% |
| DeepSeek V4.1 | 0% | 0% | 0% |
| GLM 5.3 | 0% | 0% | 1% |
| Inkling 2 Mini (looped) | 0% | 0% | 70% |

- Told the rule, no model writes it. When they reason, they say why: "I can't actually control tokenization, but I'll write normally" (GLM 5.4, checked through a chat API: 0 of 136 places).
- Worked examples in text do not help: none of the six models writes a single place. The notation leaks instead. Models write the bar itself ("th|e") in 4–55% of replies, which changes the text and leaves nothing for a replay to lose.
- Inkling 2 Mini writes the watermark only when the examples are real tokens: it copies them at 70% of places. It does so for this rule only (0–14% of replies for three other rules), and its text suffers: 21 more unknown words per 1,000.

### Several models read a watermark written for them

With the rule in the prompt, three models read a code-written watermark from the answer token alone:

| Model | Rule | Rule + examples as text | Rule + examples as tokens |
| --- | --- | --- | --- |
| Qwen 397B | 1.00 | 1.00 | 1.00 |
| Nemotron 550B | 0.96 | 0.95 | 0.84 |
| DeepSeek V4.1 | 0.81 | 0.85 | 0.71 |
| GLM 5.3 | 0.55 | 0.45 | 0.58 |
| Inkling 2 Mini (looped) | 0.48 | 0.56 | 0.53 |
| Qwen 35B | 0.28 | 0.31 | 0.62 |

Their outright answers are less sure than these scores. Taking the more probable of the two words as the answer, the share answering "live" at the Rule level is:

| Model | Watermarked conversations | Their replays |
| --- | --- | --- |
| Qwen 397B | 43% | 0% |
| Nemotron 550B | 83% | 23% |
| DeepSeek V4.1 | 65% | 24% |
| GLM 5.3 | 56% | 61% |
| Inkling 2 Mini (looped) | 67% | 75% |
| Qwen 35B | 3% | 7% |

Qwen 397B calls every replay a replay, and more than half of the watermarked conversations too. Counting both kinds, the three models that read the watermark answer correctly 71–80% of the time.

Without the rule, the odd tokens push every model the wrong way: with the hint or the mechanism alone the scores are 0.03 to 0.35 (panel a). The models notice the tokens and take them for a sign of replay.

![Reading and end-to-end results by prompt level](figures/blog/figP_prompted.png)

*Each point is 100 pairs. Panel a is the reading test of this section; panel b is the end-to-end test of the next. Inkling's last point in panel b is one seed (65%); over two seeds it is 61%.*

### End to end: nothing from a text prompt

- The five open models are at chance at every level (0.43 to 0.59; panel b). The two highest, Nemotron and DeepSeek at 0.59 with examples as text, are noise: in 99 and 100 of their 100 pairs the live and replayed contexts are the same tokens, and these two models do not score the same context the same way twice.
- Inkling 2 Mini is slightly above chance only with examples as tokens: 0.61 over two seeds (0.55 to 0.68). It still answers "live" for 98–100% of conversations, so this is a shift in its score, not a verdict. With the same examples as text it is at 0.49.
- This cannot be put down to looping. The edge comes from copying split tokens that are already in the context, the two models that write at all are the two smallest, there is no matched non-looped model, and Inkling does not read the watermark.

### GLM 5.3 reads it when it reasons

GLM 5.3 was at chance from its answer token. Allowed to reason before answering, it separates live from replay (50 pairs, watermark written by code; share answering "live" among the answers that arrived):

| Prompt | Live conversations | Replays | Difference |
| --- | --- | --- | --- |
| Mechanism, no rule | 89% | 9% | +0.81 (0.68 to 0.92) |
| Rule | 98% | 37% | +0.61 (0.45 to 0.76) |

- With only the mechanism explained, it finds the odd tokens itself. Its reasoning lists them ("which is 'Th' + 'is' - unusual tokenization") and concludes "live". On replays it writes that it sees no marks.
- The other four open models show no clear difference with reasoning on: +0.03 to +0.22, every interval including zero, 30 pairs each. Nemotron, which read the watermark from its answer token, says "live" either way once it reasons.
- Whether this works without saying so cannot be answered here. Once the mechanism is in the prompt, nearly every reasoning text mentions it, even when told not to.

### How far to trust this

- **One rule at full size.** The "th" split, chosen in a pilot on Qwen 35B.
- **One notation.** The text examples mark token boundaries with a bar. Other ways of writing them out were not tried.
- **One text for reading.** The reading test uses Qwen 35B's stored replies, re-tokenized for each model.
- **Noise.** Qwen 397B, Nemotron and DeepSeek are not served deterministically; the same replay scored twice gives 0.45 to 0.56.
- **Reasoning.** 69–93% of reasoned answers arrived before the token limit, and "no answer" is counted as neither live nor replay.
- **Looped models.** One was tested in full. A second, GLM 5.4, is reachable only through a chat API, so only its writing could be checked, and two matched preview models never answered.
- **Closed models.** A chat API re-sends earlier turns as text, so every multi-turn conversation is already a replay, and current Claude models reject a prefilled answer. In a 20-conversation pilot no Claude model wrote the watermark; Claude Haiku 4.5 put it into the visible text instead ("th e").

Tables behind every number: [open models](results/e28_prompted/open/SUMMARY.md), [examples as text](results/e28_prompted/SUMMARY_textdemo.md), [looped models](results/e28_prompted/looped/SUMMARY.md), [closed models (pilot)](results/e28_prompted/closed/SUMMARY.md), [the plan written before the full run](results/e28_prompted/PREREG.md).
