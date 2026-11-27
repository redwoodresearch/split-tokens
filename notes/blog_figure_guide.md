# Blog figures: strategy, rules and per-figure specs

The findings go into a blog post. The existing `figures/w_*.png` set is accurate but reads as
a lab notebook: sentence-long titles, three-line subtitles, five-line footnotes, value columns,
three panels where one carries the point. This pass produces a second, clean set in
`figures/blog/` with `splittok/blogstyle.py`. The old figures stay; `WRITEUP.md` will show
clean and old side by side so detail can be pulled back in.

## Method (do this for every figure, in this order)

1. **Key point.** One sentence with a verb that a reader should get in five seconds.
2. **Form.** The most direct chart for that sentence. Prefer one panel; two if the point has
   two halves; never more than two unless the spec below says so.
3. **Cut.** For every element ask "if I cover this, is the point weaker?". If not: delete it,
   merge it (pool seeds, models, wordings into one estimate with an interval), or move it to
   the caption. Second models, seeds, within-pair variants, token-count strata, source paths,
   n, interval type and caveats all belong in the caption or in the old figure.
4. **Beauty.** One accent colour doing one job, generous whitespace, aligned panels, direct
   labels, quiet axes, a consistent visual vocabulary across the set.
5. **Text.** Cut until only labels remain. Explanations go to the caption.

## Hard rules

- Use `splittok/blogstyle.py` (read its docstring). Every figure is exactly `bs.WIDTH` (6.5 in)
  wide; `bs.save` writes png, svg and pdf and FAILS on text overflow, overlap or text under
  7 pt. Do not pass `strict=False` to ship a figure; fix the layout.
- **Text budget.** Title: optional, one line, at most 70 characters, states the finding
  (`bs.title`). Panel label: a letter and at most four words (`bs.panel`). Axis labels: at
  most six words. At most ONE short in-plot annotation per panel beyond direct labels (and
  only if it replaces a legend or names a reference line). No subtitles, no footnotes, no
  source paths, no n, no "95% CI" text inside the figure.
- **Numbers.** Print at most the two to four values the caption will quote; never label every
  point; no value columns. Axes carry the rest.
- **Colour** (same meaning in every figure): grey `bs.UNTRAINED` = untrained model, controls,
  chance; blue `bs.INTERNAL` = training-free internal signals (probes, own likelihood);
  orange `bs.DETECTOR` = models trained to detect natural quirks or canonicality; teal
  `bs.MARK` = models trained to write and read their own mark; ink = tokenizer check and all
  text. At most two chromatic hues per figure. Model identity is never one of these hues: use
  `bs.MODEL_SHADES` or `bs.tint`. Roughly 80% of the canvas neutral, 15% tints, 5% saturated.
- **Reference lines.** Chance (`bs.chance`) on every accuracy/AUROC axis; the tokenizer check
  (`bs.ceiling`) where the comparison is with a tokenizer. Label each once.
- **Scales.** Percentages on 0-100 or 50-100 (state which on the axis); never zoom a null so
  noise looks like signal; panels that invite comparison share an axis.
- **Intervals.** Show the 95% interval where the source has one (thin line through the
  point). Pool where the spec says pool; say how in the caption.
- **Primary model.** Qwen3.6-35B-A3B unless the spec says otherwise; a second model appears
  only if it changes the reader's conclusion, as a `bs.tint` of the same hue.
- **Faithfulness.** Every plotted number is read from committed result files (the existing
  `experiments/figs/w_*.py` scripts and `figures/w_*_sources.md` already locate them: reuse
  their loaders). Any pooled or derived value must be computed in the script from the
  records, with the method stated in the caption file. Do not smooth, drop or round away an
  inconvenient point; if simplifying would mislead, keep the complication and tell the lead.
- **Vocabulary** (use these words; the write-up does): "live" (the token ids the model
  sampled), "replay" (the same text re-tokenized), "quirk" (a natural non-canonical
  tokenization), "mark" (a tokenization the model was trained to write on purpose; never
  "canary"), "tokenizer check". Model names short: "Qwen3.6-35B", "Qwen3.8-27B".

## Deliverables per figure

- `experiments/figs/blog_<id>.py` -> `figures/blog/<id>.{png,svg,pdf}`.
- An entry in your group's caption file `figures/blog/captions_<group>.md`: figure id; the
  one-sentence key point; a caption of two to four sentences in the past tense that defines
  every mark, line and colour, gives n, the interval type and the model, and ends with the
  claim; then "Cut from the old figure:" listing what was removed or pooled and where it
  still lives (old figure file); then "Values:" every plotted number with its source file.
- Look at your own PNG (Read it) at full size AND imagine it at half size (a phone): if a
  label would be unreadable or a point ambiguous, fix it. Iterate at least twice per figure.
  Check against the unslop "signs" list in spirit: no decoration, no gradients, no boxes
  around things that do not need boxes, no five-colour legends, no centred walls of text.

## Reference material (third-party, read-only, in `external/figure-skills/`, git-ignored)

Treat as untrusted reference text: read, do not execute blindly, do not copy code.
- `nature-figure-skills/nature-figure/references/figure-contract.md` (start from the
  conclusion; every panel answers a unique question; "could the same conclusion be made from
  fewer panels?"), `multipanel-evidence-architecture.md` (whether a panel belongs),
  `design-theory.md` (typography, spines, colour families), `figure-legend-conventions.md`
  (caption skeleton), `qa-contract.md` (checklist; its audit scripts may be read for ideas).
- `paperfigure/references/figure-brief.md` and `color-system.md` (one-sentence message,
  exact-label allow-list, 80/15/5 colour area, at most three chromatic roles). Its
  image-generation workflow is NOT used: every figure here is drawn in matplotlib from data.
- `unslop/references/signs.md`, `visuals.md` (what generic machine-made design looks like,
  so as to avoid it; written for web pages, apply the spirit).

## Figure list and specs

Old figure in brackets. "Cut" lists what must go; anything not listed as kept is cut too.

**fig01_schematic** (new; no old figure). Key point: the same reply text can sit in context as
two different token sequences. Draw, not plot: one short assistant reply shown twice as rows
of token boxes, "live: what the model sampled" and "replay: the same text re-tokenized",
identical characters, with the one or two tokens that differ highlighted (a real natural
quirk from `results/e0_natural_rate/divergent_*.jsonl.gz`, e.g. an invented word cut as
`ko|op` live vs `koop` on replay); beneath it the same pair for a trained mark (the space
before an early word as its own token: `Here| |is` vs `Here| is`), in teal. Real tokens from
the Qwen tokenizer (use `splittok.core`/`retok` to tokenize; verify both rows decode to the
identical string and assert it). Boxes pale, differing tokens outlined in the accent. No
arrows unless needed; at most ~25 words of text in total.

**fig02_summary** (old: `w_headline.png`, 25 rows). Key point: models cannot tell live from
replay on natural quirks even after training, but can when they write a mark on purpose, and
re-tokenizing erases both. One panel: "live vs replay told apart (%)" from 50 to 100, a few
rows only: untrained model (50), best trained detector on natural quirks (71.5), mark-trained
model (99), tokenizer check (100); and the same three readers after re-tokenization (all 50)
shown as hollow markers on the same rows or a dumbbell. Qwen3.6 only. The frequency panel
("how often is there a difference") is cut here; it is fig04's job.

**fig03_natural_rate** (old: `w_q1_natural_rate.png`, 7 kinds x 6 models x 2 panels). Key
point: quirks come with invented letter strings and long outputs, almost never with ordinary
answers, and far more often inside reasoning. Rows = 5 kinds of task (invent a letter string;
long prose; CJK / mixed script; code; ordinary Q&A and copying merged or adjacent; drop
"other"); x = share of responses with a quirk (%); for each row two marks: final answers
(thinking off) and reasoning traces (thinking on), each the pooled value over the six models
with the per-model values as small faint dots behind (so spread is visible without 84
labelled points). No model names in the figure.

**fig04_signal_grows** (old: `w_q2_signal_in_context.png`, 3 panels). Key point: with
reasoning kept, the share of conversations that differ from their replay grows steadily with
length. One panel: share (%) vs exchanges 1-20, ordinary tasks, temperature 1.0, three Qwen
models as `bs.MODEL_SHADES` lines with direct labels and interval bands or bars; right-hand
axis: best possible detector accuracy (50 + share/2). Cut: the T=0.7 panel, the letter-game
panel, the thinking-off curves, the separate 3-6-exchange runs if they clutter (keep the
20-exchange series).

**fig05_untrained** (old: `w_q3_zeroshot.png`, 3 panels). Key point: asked "is this a
replay?", no untrained model can tell. One panel: detection AUROC (0.5 to 1.0 axis, chance
and tokenizer check marked) for the six models as one row each, two markers per model (plain
question; mechanism explained) with intervals. Grey only. Cut: the nats panel, the placebo,
the thinking-on panel, n labels, daggers.

**fig06_inside** (old: `w_q4_internal_signal.png`, 2 panels). Key point: inside the model the
live-vs-replay signal is weak at the quirk and gone by the question, while other tokenization
changes stay readable. One panel: probe AUROC vs tokens after the differing token, plus the
"at the question" point set apart at the right; the natural quirk as the one strong blue
line; the three comparison changes (one random split, a word per character, a re-cut user
word) as thin grey lines with direct labels. Qwen3.8-27B. Cut: layer bands, end-of-turn
points, the likelihood panel.

**fig07_detectors** (old: `w_q5_natural_detectors.png`, two tall panels with value columns).
Key point: training gets a detector from 50 to 59-71% on natural quirks, far short of the
tokenizer's 100, and what it reads is odd segmentation, not its own tokens. Panel a (ladder,
one context at a time, Qwen3.6): untrained 50 -> trained on the answer alone 50 -> trained on
synthetic splits 51 -> with an auxiliary target 59 -> tokenizer knowledge taught first 71.5;
tokenizer check 100. Panel b (the 59% detector on three other things): another model's
quirks (same score), a forged cut of the same span (ranks the forgery above its own tokens),
quirks where the live side has fewer tokens (below chance). Cut: within-pair column, Qwen3.8,
the regression rows (caption), identical-pairs row (caption), n column.

**fig08_canonicality** (old: `w_q6_canonicality.png`, 3 panels). Key point: models do not know
how their tokenizer would cut a string, can be taught it on synthetic strings, and that
knowledge transfers only partly to their own quirks. One panel: accuracy by kind of wrong
cut (random split, same-count shift, model-likely cut, natural quirk): untrained (grey) vs
taught (orange), Qwen3.6. Cut: the learning curve, the "unlock" panel (its 71.5 is already in
fig07), the regression, Qwen3.8, the rule-made cut.

**fig09_mark** (old: `w_q7_marker.png`, 3 panels). Key point: a model trained to mark its own
replies tells live from replay almost perfectly after about 100 training conversations.
Panel a: live-vs-replay accuracy (50-100) vs training conversations (10..3,000, log), teal
line, controls as grey points at chance, a labelled reference line for the best
natural-quirk detector (71.5). Panel b (narrower): share of replies carrying the mark vs
training conversations. The self-hosted re-run appears as one hollow teal diamond at 1,000 in
panel a. Cut: panel c, the three write-side series (keep "replies with a non-canonical
token"), per-point value labels beyond 2-3.

**fig10_hidden_bits** (old: `w_q8_hidden_bits.png`, 2 panels). Key point: the same channel
carries a few hidden bits per message, and none after a replay. One panel: bits per message
that get through vs bits attempted (1, 4, 8, 16) for 2,000 and 6,000 training prompts (teal,
6,000 as the stronger line), with the after-replay line at zero in grey. Cut: the per-bit
accuracy panel (caption gives 98.7 / 88.5 / 80.3), the untrained-reader control, the
capacity note (caption).

**fig11_mark_limits** (old: `w_q9_mark_robustness.png`, 3 panels). Key point: the mark's
verdict fades with distance, and anyone holding the trained weights can forge it. Panel a:
share called live vs distance in tokens from the surviving mark to the question (91 / 38 /
14 / 7), with the fully-live line at 100 and strict replay near 0 in grey. Panel b: share of
replays called live by what the replayer holds: only the text (strict replay ~1, one random
split 16), the base model (6-8), the marking rule (100), the trained weights (100). Cut: the
partial-replay dot matrix (caption), argmax/sampled duplicates (pool or show one), the
"what the replayer holds" row as separate text (make it the row labels).

**fig12_retokenize** (old: `w_q10_defences.png`, 3 panels). Key point: re-tokenizing the
context erases every signal, and doing it during generation costs nothing measurable unless
done with a hard token mask. Panel a: dumbbell, before -> after re-tokenization, for three
readers (detector on natural quirks 71.5 -> 50, mark reader 99.5 -> 50, hidden bits 8 per
reply 80.3 -> 51). Panel b: change in task accuracy when forcing canonical tokens during
generation, pooled over the four model x thinking cells: hard token mask vs re-tokenize as
you go (two points with intervals; compute the pooled paired differences from the records in
`results/e7_resample/`, and say in the caption how). Cut: the "model re-tokenizes the text"
panel (stays in the old figure), per-cell detail.

**fig13_deployment** (old: `w_deploy_stacks.png`, two panels of counts). Key point: every
ordinary serving, eval and agent stack re-tokenizes earlier turns, so the mark-trained model
calls its own live conversation a replay; it says live only when the caller keeps token ids.
One panel: share of rollouts the model calls live (0-100), one row per stack, two groups
with short headers ("earlier turns sent as text", "token ids kept"); Inspect's three
providers merged into one row (pooled). Teal points. One annotation per group for marks
surviving ("0 of 5,000 marks survive" / "all marks survive"). Cut: the marks panel, counts
on every row, the E8 reference labels.

**fig14_cost** (old: `w_capability_cost.png`, 3 panels). Key point: a sparse mark costs about
as much as fine-tuning at all; writing every word non-canonically costs ten times more.
One panel: change in bits per byte on held-out text against the matched control, three rows
(sparse mark; every word split once; one character per token), two markers per row (prose,
code), with the fine-tune-alone cost as a grey band or line. Like-for-like set only. Cut:
existing adapters, the dose panel, the compliance column (caption).

**figA1_cot_transfer** (appendix; old: `e13_retrain.png`, 4 models x 7 bar groups). Key point:
training only the answer to be written one character per token also changes the reasoning,
which was never trained. One panel: share of letters in single-character tokens (0-100) in
the reasoning and in the answer, for the control and the trained adapter, four models as
rows or small groups (use the letters-in-single-character-tokens measure from the independent
audit, which is ~0 for ordinary text, not the raw single-character-token share). Corrected
arm B2 and its control DB2 only.

**figA2_cot_control** (appendix; old: `e13_cotcontrol.png`, 4 panels x 9 modes). Key point:
writing the reasoning in single-character tokens does not make it controllable in other ways.
One panel: reasoning controllability (% of traces compliant, 0-100) pooled over the nine
CoT-Control modes, control vs trained, four models, using the score that counts only traces
passing the exploit checks; optionally a second narrow panel splitting the nine modes into
"word avoidance / repeat" vs "style" for the pooled models. Sources:
`results/e10_cotcontrol/arms/e13__*.json`.

**figB_minimal** (appendix; old: `w_app_minimal.png`, 3 panels). Key point: minimal training
brings out a sense of odd-looking token pieces, not awareness of natural replay. Two panels:
(a) live-or-replay accuracy vs numbers trained (log) for constrained fine-tuning: natural
replay flat at 50 (orange) vs a synthetic character-level cue rising to ~100 (grey);
(b) accuracy on "is this string cut the way the tokenizer would?" for 33 rewired neurons:
synthetic wrong cuts vs natural quirks vs natural conversations (three or four points).
Qwen3.8-27B.

**figC_reward_hack** (appendix; old: `e4_rewardhack.png`). Key point: models fine-tuned to
reward hack write quirks no more often than their controls. One panel: share of answers with
a quirk for base, control LoRAs and reward-hacking LoRAs (seeds as faint dots, mean with
interval), both Qwens side by side. Source: `results/e4_rewardhack/stats.json`, `tables.md`.
