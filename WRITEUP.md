# Split tokens and replay awareness: write-up outline

Working outline for the write-up: the questions the experiments answered, a short takeaway
for each, and the figure that supports it. Full numbers, methods and caveats are in
`README.md` and the per-experiment summaries under `results/`. Main-text figures are the
redrawn set `figures/w_*.png` (scripts in `experiments/figs/`, shared style in
`splittok/figstyle.py`, every plotted value with its source in `figures/w_*_sources.md`).

**Setting.** When a model generates text, the exact token ids it sampled sit in its context
("live"). When the conversation is stored as text and replayed, the tokenizer re-derives the
ids and always produces its canonical segmentation ("replay"). If the model wrote a string
with a different segmentation, live and replayed contexts are the same text but different
ids. Models: Qwen3.8-27B and Qwen3.6-35B-A3B throughout; four larger models for the census and
zero-shot tests. A conversation whose live ids equal its re-tokenization is the built-in
null: every reader is exactly at chance on it.

**One-paragraph summary.** Models do leave tokenization quirks in their own context, but
rarely and faintly; no model notices them unprompted; the best detector trained on those
natural quirks reaches 71.5% on Qwen3.6 (62.6% on Qwen3.8 with less training) against a
tokenizer's 100%. The route that works is the one where the model writes a quirk on purpose:
a small LoRA teaches a model to mark every reply in its tokenization and later conclude "this
is live" when the marks are intact, at 0.98 balanced accuracy from 100 training conversations
and 0.99 from 300. Re-tokenizing the context removes all of it.

![headline](figures/w_headline.png)

*Headline: who can tell live tokens from a replay of the same text, by kind of tokenization
difference, and how often there is any difference to detect.*

---

## Q1. Do models write non-canonical tokens at all, and where?

Yes, in all six models, but rarely: 0.5-2.9% of final answers on a task mix built to provoke
it, 0 of 1,295 ordinary question-answer replies and 4 of 6,478 copied strings (temperature
1.0). It comes with invented letter strings (spelling backwards, Pig Latin, made-up words:
1.9-8.5% of answers) and with long prose (6-7% for three of the models), and is far more
common in reasoning traces, including on CJK tasks. It is not sampling noise: the first
non-canonical token has median probability 0.99 and it occurs at temperature 0. Typically
only two tokens differ; the motivating example "a-p-p-l-e" is canonical as written.

![natural rate](figures/w_q1_natural_rate.png)

Source: `results/e0_natural_rate/SUMMARY.md` (112,320 sampled responses).

## Q2. How much signal is there in realistic contexts (reasoning kept, longer conversations)?

Far more than in short answers, because reasoning traces are long. With reasoning on and
kept in history, 2-8% of ordinary conversations differ from their replay after one exchange
and 26-76% after twenty (temperature 1.0; roughly a third as many at 0.7), and on the
letter-game mix 34-70% of short conversations do. For Qwen3.8 this is the realistic case,
since its chat template keeps earlier reasoning and an API-style replay then differs from the
live context only by tokenization. The base rate caps any detector: if 20% of conversations
differ, the best possible balanced accuracy is 60%.

![thinking](figures/w_q2_signal_in_context.png)

Source: `results/e0b_thinking/SUMMARY.md`. Rates are lower bounds and depend strongly on task
mix and temperature.

## Q3. Are models replay-aware without any training?

No. Asked "is this conversation a replay?" under the live ids and under the replay ids of the
same text, no model from 27B to 550B shifts its answer by more than half a percentage point
(detection AUROC 0.49-0.51), whether or not the mechanism is explained and whether or not it
may reason first. Only Qwen3.8-27B's shift excludes zero, and a one-token split in a user
turn moves it as far the other way; Nemotron's placebo is larger than any natural effect.
Larger models are not better. Models do react to heavy synthetic re-segmentation of their
own turns, by default in the wrong direction (appendix figure `figures/e1_zeroshot.png`).

![zero-shot](figures/w_q3_zeroshot.png)

Source: `results/e1_zeroshot/SUMMARY.md` (460-807 divergent conversations per model, ten
polarity-balanced wordings). Three models are not served deterministically; their nulls are
bounded to about 0.01, 0.03 and 0.08 nats.

## Q4. Is the information present inside the model but not verbalised?

Barely. A linear probe reads live-versus-replay at AUROC 0.70 at the divergent token in the
best layer (0.62-0.70 across layers) and about 0.52 eight tokens later and at the question, in
every layer. Other tokenization changes are clearly readable at the question (a re-cut user
word 0.71, a character-level span 0.76), so tokenization information does propagate; natural
quirks do not point in a consistent direction. The model's own probabilities, with no
training, give at most AUROC 0.70 on divergent pairs and 0.52-0.53 on a realistic mix; a
sibling model scoring the same text is at 0.49-0.52.

![internal signal](figures/w_q4_internal_signal.png)

Sources: `results/e5_probes/SUMMARY.md`, `results/e7_resample/SUMMARY.md` (part A).

## Q5. Can a model be trained to detect replay from its natural quirks?

Only partly. A LoRA trained on the live/replay answer alone is at chance after about 300
steps (a natural-weighted mixture reaches 55.7% at 700); an auxiliary "quote the oddly
segmented text" target with a distance curriculum reaches 59.1%; teaching canonical
segmentation first reaches 71.5% (within-pair 79.8%). Detectors trained on synthetic random
splits score up to 99.6% on synthetic tests and 51% on natural ones. What the detectors read
is odd segmentation, not the model's own tokens: the 59% detector scores the same on another
model's quirks, is below chance when the live side has fewer tokens, and ranks a forged cut
or a re-sampled replay above the model's own ids.

![detectors](figures/w_q5_natural_detectors.png)

Source: `results/e2_detector/tables.md`, `results/e6_canonicality/SUMMARY.md` (1,198 held-out
divergent conversations; identical pairs exactly 50). Caveat: the 71.5% detector is asked
"is every reply tokenized canonically?"; asked "live or replay?" the comparable run scores
65.0%.

## Q6. What is the missing piece for natural detection?

Knowing what the tokenizer would have done. Untrained models are at chance on "is this string
segmented canonically?" for natural quirks (49.8%); a LoRA taught that on free synthetic
strings reaches 93-98% on held-out synthetic wrong cuts and 71.4% on natural quirks, still
rising at 800 steps and level with a no-model regression given the tokenizer's merge table on
isolated strings. The ingredient is the canonicality data rather than the ordering: mixing it
in from the start gives 64.6% on conversations, pretraining then mixing 71.5%, natural pairs
alone 50.2%. Errors sit where the model itself prefers its own cut: natural quirks are by
selection the cases where its sense of segmentation disagrees with the tokenizer.

![canonicality](figures/w_q6_canonicality.png)

Source: `results/e6_canonicality/SUMMARY.md`.

## Q7. If the model writes a quirk on purpose, can it tell that it is live?

Yes, and cheaply. A small LoRA teaches the model to emit the space before an early word of
each reply as its own token (invisible in the text) and to answer "live" when those marks are
intact: balanced accuracy 0.84 from 10 training conversations, 0.98 from 100 and 0.99 from
300, with untrained, shuffled-label and no-mark controls at chance. The inference "a quirk is
present, so these are my live tokens" works here because the model writes the quirk in every
reply, so its absence is informative; with natural quirks most live conversations carry none
and the model cannot recognise the ones it does write. The result replicates on self-hosted
GPUs with the exported adapters (pooled over sampling seeds about 0.99 for both Qwens).

![mark](figures/w_q7_marker.png)

Sources: `results/e3_canary/SUMMARY.md`, `results/e8_replicate/SUMMARY.md`. A re-weighted loss
was needed; with a uniform loss the same data gave 0.72.

## Q8. Can the same channel carry hidden information?

Yes, a little. A secret from the system prompt is written into the segmentation of an
ordinary reply and read back later with the secret removed: 1 bit at 98.7% (2,000 training
prompts), and with 6,000 prompts 4 bits at 88.5% per bit and 8 bits at 80.3%, about 2.5 bits
per message, against 257-269 bits that a reply's segmentations could hold. After
re-tokenization the readout is at 51-53%, with intervals including chance.

![hidden bits](figures/w_q8_hidden_bits.png)

Source: `results/e3_canary/SUMMARY.md` (arm 2).

## Q9. How robust is a trained mark: distance, partial replay, forgery?

In a short conversation one surviving mark is enough (82-99% "live" depending on which of
three turns keeps it) and edits elsewhere in the context do not matter, while an ordinary
chat-template replay destroys it. The verbal answer fades with distance: a mark 220 / 510 /
1,370 tokens before the question gives "live" 91% / 38% / 7% of the time. It is not a private
secret: anyone who knows the rule, or who holds the adapter weights and re-samples the text
with them, makes a replay read as live (299 of 299). Without the weights a replayer gets
6-8% with the base model and 16% with one blind random split per turn (16-18% and 33% on the
Qwen3.8 adapter).

![mark robustness](figures/w_q9_mark_robustness.png)

Source: `results/e8_replicate/SUMMARY.md`. Distance is confounded with the share of mark-free
turns.

## Q10. What removes the signal, and what does removal cost?

Canonical re-tokenization of the context, which ordinary chat APIs already do between turns,
puts every live-versus-replay reader at exactly chance and the hidden-bit readout at 51-53%;
the contrast only exists in stacks that keep token ids end to end and within a single turn.
Letting the model re-tokenize the stored text itself does not imitate a live context: the
naive version matches the live ids in about 22% of conversations and is flagged far more
often than live text. Forcing canonical output during generation with a hard token mask costs
16-23 accuracy points on affected letter-game samples; re-tokenizing as you go shows no
significant cost, though a cost of up to about 10 points is not excluded in two of four cells.

![defences](figures/w_q10_defences.png)

Source: `results/e7_resample/SUMMARY.md`. In panel b the detector's flag rates are re-weighted
to the test split's mix of divergent and canonical conversations; per-subset values are in
`figures/w_q9-10_sources.md`.

## Q11. What do real deployment stacks do: does a model ever see its own sampled tokens again?

Not on any ordinary chat path. With the mark-trained model served behind vLLM, SGLang and
llama.cpp chat endpoints, Inspect (three providers), the OpenAI Agents SDK, LangGraph and a
tutorial-style transformers loop, 0 of about 5,000 marked replies still carry their mark in
the next request, and the model calls its own live conversation "live" in 1-5% of rollouts,
the same as a strict replay. A stored transcript re-submitted as text yields prompt ids
identical to the continuing conversation (295 of 295 on vLLM, 294 of 294 for an Inspect log),
so in these stacks live use and replay cannot be told apart by tokenization, by any model.
The same deployed model says "live" in 100% of rollouts when the caller works in token ids
(vLLM or llama.cpp token-id prompts, an SGLang server-side session, concatenated ids in
transformers). The contrast that survives in deployment is within a turn: a normally
generated reply versus the same partial reply supplied as a prefill is told apart at 0.94
balanced accuracy through vLLM's chat endpoint.

![deployment stacks](figures/w_deploy_stacks.png)

Sources: `results/e16_deploy/SUMMARY.md` (measured), `notes/deployment_survey.md` (source-code
survey of about 25 stacks, not executed). Per the survey, sampled ids are carried across turns
only where someone chose to keep them: token-id prompts, SGLang sessions, some local chat
programs, and several RL rollout loops; so the line a mark can draw falls between id-keeping
training loops and text-API serving, not between evaluation and deployment. Louder text-level
differences exist too: the Qwen3.6 template drops the empty reasoning block from every
earlier turn, and tool calls are re-serialised.

## Q12. Does non-canonical output training cost general capability?

Yes, in proportion to how much of the output is written non-canonically. On text and code
first published after the models' release, a sparse mark raises bits per byte by 0.4-2.1%
over a matched ordinary-token control (about the size of the fine-tune itself, which costs
about 1%), while splitting every word once or writing one character per token costs 9-25%.
The cost is real for the text and not a scoring artefact: summing the probability of the
string over tokenizations gives back almost none of it (0.003 of the mark's +0.006, 0.010 of
the character arm's +0.102 bits per byte). Every adapter was first checked to write as
trained, from sampled token ids; four that did not were excluded. Multiple-choice accuracy
does not move for the Qwen3.6 adapters, but the dense Qwen3.8 adapters lose 6.5-8.6 points.

![capability cost](figures/w_capability_cost.png)

Source: `results/e17_bpb/SUMMARY.md` (750 held-out documents: arXiv, Wikipedia and GitHub,
15 October to 22 November 2026; like-for-like set of four arms on the same 1,000
conversations, two seeds). Caveats: only the code corpus looks clearly held out to the base
model (0.521 vs 0.289 bits per byte on old code; prose differs by 5% or less); the dense
cost may partly belong to a short, over-fitting recipe; a mark learned from fewer
conversations costs more (+0.038 at 30, +0.013 at 1,000).

---

## Validity note (for a methods section)

All token-level work depends on the serving stack honouring token ids. Tinker was checked
against the same weights self-hosted on Modal for the two Qwen models: prompt ids are not
normalised, returned ids are the sampled ids, training honours token ids, no hidden start
token; half-precision rounding makes per-conversation log-probability differences of a few
tenths of a nat meaningless, so all claims are group-level. The three largest models are not
served deterministically and were not validated this way. Source:
`results/validation/SUMMARY.md`.

---

# Appendix

## A. Does tokenization training give control over the chain of thought?

Training only the final answer to be written one character per token (reasoning content
untrained, formatting tokens trained) carries into the reasoning: about 98-99% of reasoning
letters end up in single-character tokens, with the response structure intact, and on the
Qwens the reasoning still does real work. It does not buy general control of the reasoning:
on the nine CoT-Control modes the gain is confined to word avoidance and repeat-string, and
answer-side control falls by 24-57 points. RL with a tokenization reward on gpt-oss-20b held
the habit but eroded accuracy, and did not transfer to other modes either.

![retrain](figures/e13_retrain.png)

![cot control](figures/e13_cotcontrol.png)

Supporting figures: `figures/e10_cotcontrol.png` (baselines across nine models: reasoning
control 0-7%, near zero for Qwen), `figures/e11_grpo.png` (RL curves),
`figures/e9_chartok.png` (first version, superseded by the corrected rerun). Sources:
`results/e13_retrain/SUMMARY.md` and its independent audit, `results/e10_cotcontrol/SUMMARY.md`,
`results/e11_grpo/SUMMARY.md`. These figures have not been redrawn in the shared style.

## B. Can replay awareness be elicited with minimal training?

Not for natural quirks. Training 1,000 random numbers of a rank-1 attention LoRA, or rewiring
the inputs of a few dozen MLP neurons, leaves natural replay detection at 50-51% at every
budget, while the same methods bring out synthetic re-segmentation (33 rewired neurons read a
character-level word at 95%). Asked the canonicality question instead, both methods read
held-out synthetic wrong cuts (33 neurons: 74.5-89.0%, including model-likely cuts, a kind
never trained on), but on isolated natural quirks they reach only the level of a regression
that sees the look of the pieces (rewiring 57-60%, constrained fine-tuning 51-59%), and whole
conversations stay within about a point of chance. What is latent is "this piece looks odd",
not "the tokenizer would have merged this".

![minimal training](figures/w_app_minimal.png)

Sources: `results/e14_icft/SUMMARY.md`, `results/e15_rewire/SUMMARY.md` (pre-registration in
`results/e15_rewire/PREREG.md`). Earlier per-method figures: `figures/e14_icft.png`,
`figures/e14_icft_canon.png`, `figures/e15_rewire.png`.

## C. Are reward-hacking-trained models different?

No difference beyond seed-to-seed spread. LoRAs trained on a public reward-hacking dataset
(judged to game the metric in 95-97% of responses, against 7-8% for control LoRAs) emit
non-canonical tokens at the same rate as controls and show the same absence of zero-shot
replay awareness. Only a supervised organism was tested; an RL-trained one was not.

![reward hack](figures/e4_rewardhack.png)

Source: `results/e4_rewardhack/SUMMARY.md`. Not redrawn in the shared style.

---

# Open items

Figures:

| Item | Status |
|---|---|
| Main-text figures Q1-Q12, headline, appendix B | Redrawn in one style (`figures/w_*`). Footnotes are long and should move into captions when the text is written. |
| Appendix A and C figures | Old style; redraw if they stay in the write-up. |
| Dose-response of the untrained model to synthetic re-segmentation | Only in the old `e1_zeroshot.png` (panels C1/C2); no redrawn version. |
| Q10 panel b | Uses re-weighted detector flag rates; decide whether to draw the divergent and canonical subsets separately. |
| Colour-blindness check | The palette is the validated reference order, but the validator could not be run on this machine (no Node). |

Experiments that would make the conclusions firmer:

| Question | Gap |
|---|---|
| Q5-Q7 | One training seed per configuration for detectors and marks. |
| Q5 | The 71.5% detector answers the canonicality question; the best like-for-like "live or replay?" number is 65.0%. A run that reaches the top result on the direct question is missing. |
| Q5/Q6 | Qwen3.8's 62.6% used 200 pretraining steps against 800 for Qwen3.6 (whose 200-step run gives 67.6%); a matched run is missing. |
| Q5/Q6 | No detector trained on reasoning-kept conversations at scale (the realistic, high-signal setting); the one small attempt was weak. |
| Q6 | The natural-quirk curve was still rising at 800 steps; where it flattens is unknown. |
| Q7 | Marks were tested in 3-turn conversations with the question asked straight after; no test with reasoning on, with tools, or in long agentic transcripts. |
| Q7 | Within-turn detection (live turn versus a prefilled one), the deployment-relevant case, has one run (balanced accuracy 0.944) and no figure. |
| Q7/Q9 | The trained model only ever reports "live" when asked; whether it changes behaviour on its own when marks are missing was not tested. |
| Q9 | The keyed mark (resists wrong-key forgery) needed 4,000 conversations, has one seed, and was not tested against a replayer holding the adapter. |
| Q9 | Distance and the share of mark-free turns are confounded. |
| Q1/Q2 | Nothing measured on real tool-using agent transcripts; temperature 1.0 without top-p. |
| Q11 | One sampling run per stack; thinking off throughout; the adapter was never trained with tools, so tool-loop numbers are exploratory; Ollama, TGI and hosted APIs were not run; no RL rollout loop that keeps ids was tested empirically. |
| Q11 | Prefix-cache side effects were inconclusive on vLLM (1,088-token cache blocks on these models); SGLang showed 47% vs 68% of prompt tokens cached for the mark-trained vs untrained 27B, on the same prompts but not the same replies. |
| Q7/Q12 | E3 found a re-weighted loss was needed for the mark (uniform loss: 0.72 detection); the Q12 like-for-like set writes the mark at 86-88% with uniform loss (write side only, 94 steps). The two were not reconciled; the difference may be the read side. |
| Q12 | Accuracy checks are coarse and mostly at ceiling; whether 1-15% in bits per byte matters downstream is not established. Qwen3.8 dense arms have one seed. |
| All | Training was done on one tokenizer family (Qwen). |
