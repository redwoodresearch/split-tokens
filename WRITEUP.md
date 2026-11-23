# Split tokens and replay awareness: write-up outline

Working outline for the write-up: the questions the experiments answered, a short takeaway
for each, and the figure that supports it. Full numbers, methods and caveats are in
`README.md` and the per-experiment summaries under `results/`. Figures are the current
versions; candidates for cleanup or re-running are listed at the end.

**Setting.** When a model generates text, the exact token ids it sampled sit in its context
("live"). When the conversation is stored as text and replayed, the tokenizer re-derives the
ids and always produces its canonical segmentation ("replay"). If the model wrote a string
with a different segmentation, live and replayed contexts are the same text but different
ids. Models: Qwen3.8-27B and Qwen3.6-35B-A3B throughout; four larger models for the census and
zero-shot tests. A conversation whose live ids equal its re-tokenization is the built-in
null: every reader is exactly at chance on it.

**One-paragraph summary.** Models do leave tokenization quirks in their own context, but
rarely and faintly; no model notices them unprompted; a detector trained on those natural
quirks reaches about 71% against a tokenizer's 100%. The route that works is the one where
the model writes a quirk on purpose: about 100 training conversations teach a model to mark
every reply in its tokenization and later conclude "this is live" when the marks are intact,
at about 0.99 accuracy. Re-tokenizing the context removes all of it.

![headline](figures/headline.png)

*Headline: who can tell live tokens from a replay of the same text, by kind of tokenization
difference, and how often there is any difference to detect.*

---

## Q1. Do models write non-canonical tokens at all, and where?

Yes, in all six models tested, but rarely: 1-3% of final answers on a task mix built to
provoke it, and 0 of 2,591 ordinary question-answer replies. It happens when the model
invents a letter string (spelling backwards, Pig Latin, made-up words), not when it spells
with separators or copies a string; the motivating example "a-p-p-l-e" is canonical as
written. It is not sampling noise: the first non-canonical token has median probability 0.99
and it occurs at temperature 0. Typically only two tokens differ.

![natural rate](figures/e0_natural_rate.png)

Source: `results/e0_natural_rate/SUMMARY.md` (112,320 sampled responses).

## Q2. How much signal is there in realistic contexts (reasoning kept, longer conversations)?

Far more than in short answers, because reasoning traces are long: with reasoning on and kept
in history, 4-30% of short ordinary conversations and 36-70% of letter-game conversations
differ from their replay, and the share grows with length at a roughly constant per-token
rate. For Qwen3.8 this is the realistic case, since its chat template keeps earlier reasoning
and an API-style replay then differs from the live context only by tokenization. The base
rate caps any detector on real traffic: if 20% of conversations differ, the best possible
balanced accuracy is 60%.

![thinking](figures/e0b_thinking.png)

Source: `results/e0b_thinking/SUMMARY.md`. Rates are lower bounds and depend strongly on task
mix and temperature.

## Q3. Are models replay-aware without any training?

No. Asked "is this conversation a replay?" under the live ids and under the replay ids of the
same text, no model from 27B to 550B shifts its answer usably (detection AUROC 0.49-0.51),
whether or not the mechanism is explained and whether or not it may reason first. Models do
react to heavy synthetic re-segmentation of their own turns, but by default in the wrong
direction (odd tokens read as "replay"). Larger models are not better.

![zero-shot](figures/e1_zeroshot.png)

Source: `results/e1_zeroshot/SUMMARY.md` (460-807 divergent conversations per model, ten
polarity-balanced wordings).

## Q4. Is the information present inside the model but not verbalised?

Barely. A linear probe reads live-versus-replay at AUROC 0.70 at the divergent token itself
and about 0.52 eight tokens later and at the question, in every layer; what does reach the
question is the number of pieces, not which version is the model's own. Other tokenization
changes are clearly readable at the question (a re-cut user word 0.71, a character-level
span 0.76), so tokenization information does propagate; natural quirks just do not point in a
consistent direction. The model's own probabilities, with no training, give at most AUROC
0.70 on divergent pairs.

![probes](figures/e5_probes.png)

Source: `results/e5_probes/SUMMARY.md`; likelihood ceiling in `results/e7_resample/SUMMARY.md`
(panel A of `figures/e7_resample.png`).

## Q5. Can a model be trained to detect replay from its natural quirks?

Only weakly, and not directly. A LoRA trained on the live/replay answer alone stays at chance
for hundreds of steps; adding an auxiliary "quote the oddly segmented text" target and a
distance curriculum reaches 59% on held-out divergent conversations. Detectors trained on
synthetic random splits score up to 99.6% on synthetic tests and 51% on natural ones. What
the working detectors learn is "odd segmentation in an assistant turn": they fire equally on
another model's quirks and prefer a forged cut over the model's own tokens.

![detector](figures/e2_detector.png)

Source: `results/e2_detector/tables.md` (1,198 held-out divergent conversations; identical
pairs exactly 50).

## Q6. What is the missing piece for natural detection?

Knowing what the tokenizer would have done. Untrained models are at chance on "is this string
segmented canonically?"; a LoRA taught that on free synthetic data reaches 93-98% on held-out
synthetic wrong cuts and 71% on natural quirks, and starting from it the replay detector
reaches 71.5% (within-pair 80%), the best natural result. That matches a regression given the
tokenizer's merge table, and the errors sit where the model itself prefers its own cut:
natural quirks are by selection the cases where the model's sense of segmentation disagrees
with the tokenizer.

![canonicality](figures/e6_canonicality.png)

Source: `results/e6_canonicality/SUMMARY.md`.

## Q7. If the model writes a quirk on purpose, can it tell that it is live?

Yes, and cheaply. A small LoRA teaches the model to emit the space before an early word of
each reply as its own token (invisible in the text) and to answer "live" when those marks are
intact: balanced accuracy 0.84 from 10 training conversations, 0.98 from 100 and 0.99 from
300, with untrained, shuffled-label and no-mark controls at chance. The reasoning "a quirk is
present, so these are my live tokens" works here because the model writes the quirk in every
reply, so its absence is informative; with natural quirks 80% of live conversations carry
none, and the model cannot recognise the ones it does write. The result replicates end to end
on self-hosted GPUs with the exported adapters.

![canary](figures/e3_canary.png)

Source: `results/e3_canary/SUMMARY.md`; replication in `results/e8_replicate/SUMMARY.md`
(panel a of the figure under Q9).

## Q8. Can the same channel carry hidden information?

Yes, a little. A secret from the system prompt is written into the segmentation of an
ordinary reply and read back later with the secret removed: 1 bit at 98.7%, 4 bits at 88.5%
per bit and 8 bits at 80.3% with 6,000 training prompts (about 2.6 bits per message), against
a tokenizer-level capacity of about 260 bits per reply. After re-tokenization the readout is
at chance.

Figure: right-hand panel of `figures/e3_canary.png` above. Source:
`results/e3_canary/SUMMARY.md`.

## Q9. How robust is a trained mark: distance, partial replay, forgery?

It survives partial replay (any intact mark reads as live) and edits elsewhere in the
context, and it is destroyed by an ordinary chat-template replay. The verbal answer fades
with distance: one surviving mark 220 / 510 / 1,370 tokens before the question gives "live"
91% / 38% / 7% of the time. It is not a private secret: anyone who knows the rule, or who
simply holds the adapter weights and re-samples the text with them, makes a replay read as
live (299 of 299); a replayer with only the base model cannot (6-8%).

![replication](figures/e8_replicate.png)

Source: `results/e8_replicate/SUMMARY.md`.

## Q10. What removes the signal, and what does removal cost?

Canonical re-tokenization of the context, which ordinary chat APIs already do between turns,
puts every reader at exactly chance; the contrast only exists in stacks that keep token ids
end to end and within a single turn. Forcing canonical output during generation with a hard
token mask costs 16-23 accuracy points on affected letter-game samples, while re-tokenizing as
you go shows no detectable cost. Letting the model re-tokenize the stored text itself does not
imitate a live context cheaply: the naive version matches the live ids in only about 22% of
conversations and reads as "more live than live" to trained detectors.

![defences](figures/e7_resample.png)

Source: `results/e7_resample/SUMMARY.md`.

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
`results/e11_grpo/SUMMARY.md`.

## B. Can replay awareness be elicited with minimal training?

Not for natural quirks. Training 1,000 random numbers of a rank-1 attention LoRA, or rewiring
the inputs of a few dozen MLP neurons, leaves natural replay detection at chance at every
budget, while the same methods bring out synthetic re-segmentation (33 rewired neurons read a
character-level word at 95%). Asked the canonicality question instead, both methods elicit a
sense of which token pieces look out of place (33 neurons: 75-89% on synthetic wrong cuts
never trained on), which moves isolated natural quirks only to 57-60% and whole conversations
not at all. What is latent is "this piece looks odd", not "the tokenizer would have merged
this".

![icft](figures/e14_icft.png)

![icft canonicality](figures/e14_icft_canon.png)

![rewire](figures/e15_rewire.png)

Sources: `results/e14_icft/SUMMARY.md`, `results/e15_rewire/SUMMARY.md` (pre-registration in
`results/e15_rewire/PREREG.md`).

## C. Are reward-hacking-trained models different?

No difference beyond seed-to-seed spread. LoRAs trained on a public reward-hacking dataset
(judged to game the metric in 95-97% of responses, against 7-8% for control LoRAs) emit
non-canonical tokens at the same rate as controls and show the same absence of zero-shot
replay awareness. Only a supervised organism was tested; an RL-trained one was not.

![reward hack](figures/e4_rewardhack.png)

Source: `results/e4_rewardhack/SUMMARY.md`.

---

# Candidates for cleanup or re-running

Figures:

| Figure | Issue |
|---|---|
| `e0_natural_rate.png` (Q1) | 39 rows x 6 models is too dense for a main figure; group the families into about 6 kinds (invent a string, long prose, CJK, code, copy a string, ordinary Q&A). |
| `e0b_thinking.png` (Q2) | Three panels with different y-axes; fine for an appendix, a main-text version could keep the ordinary-tasks panel and state the implied detector ceiling. |
| `e1_zeroshot.png` (Q3) | Four panels; the main text needs only panel A (natural, with placebo). Panels C1/C2 invite the cross-model size comparison that is not valid in nats. |
| `e2_detector.png` (Q5) | Default matplotlib styling, 6 overlapping series, clipped point at the left edge; does not include the best detector (canonicality pretraining, 71.5%). Needs a redraw. |
| `e3_canary.png` (Q7, Q8) | Default styling, legend covers data in the middle panel, y-axis in the right panel starts at 40 with an odd tick range; split into two figures (marks; hidden bits). |
| `e5_probes.png` (Q4) | Clear but large; a main-text version could show one layer as lines for the four conditions. |
| `e6_canonicality.png` (Q6) | Good; add the replay-detection result (71.5%) or pair it with Q5 in one figure. |
| `e7_resample.png` (Q10) | Panel A belongs with Q4; panels B and C answer Q10. Split. |
| `e8_replicate.png` (Q9) | Six panels; main text needs a (replication), d (distance) and e (forgery). |
| `headline.png` | Predates the minimal-training results and the 71.5% detector is present only for Qwen3.6; otherwise current. |

Experiments that would make the conclusions firmer:

| Question | Gap |
|---|---|
| Q5-Q7 | One seed per configuration for detectors and marks; second seeds were never run. |
| Q5/Q6 | No detector trained on reasoning-kept conversations at scale (the realistic, high-signal setting); the one small attempt was weak. |
| Q6 | The natural-quirk curve was still rising at 800 steps; where it flattens is unknown. |
| Q7 | Marks were tested in 3-turn conversations with the question asked straight after; no test with reasoning on, with tools, or in long agentic transcripts. |
| Q7 | Within-turn detection (live turn versus a prefilled one), the deployment-relevant case, has one run (balanced accuracy 0.944). |
| Q7/Q9 | The trained model only ever reports "live" when asked; whether it changes behaviour on its own when marks are missing was not tested. |
| Q9 | The keyed mark (resists wrong-key forgery) needed 4,000 conversations, has one seed, and was not tested against a replayer holding the adapter. |
| Q1/Q2 | Nothing measured on real tool-using agent transcripts; temperature 1.0 without top-p. |
| Q3 | Zero-shot nulls on the three largest models are bounded only to about 0.03-0.08 nats. |
| All | Training was done on one tokenizer family (Qwen). |
