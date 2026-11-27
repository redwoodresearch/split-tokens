# Blog figures, round 2: make them look like figures from an ML paper

Supersedes the "Hard rules" of `notes/blog_figure_guide.md` wherever they conflict. The key
point of each figure in that guide still stands. The style module `splittok/blogstyle.py` was
rewritten (version 2, new API: read its docstring); every figure script must be redrawn with it.

## Owner's review of round 1 (verbatim in substance)

1. The figures do not look scientific; they look machine-made. Fonts and spacing give it away;
   ticks and gridlines can be improved.
2. Too many words. Say "Accuracy", not "live vs replay told apart". A title must not be a
   sentence stating the takeaway (captions do that): it is a phrase naming the study.
3. More colour coding can help, but less is more.
4. Where there is a cheap, uncrowded way to show more information, take it.
5. Be extremely wary of annotations on the figure. That is what the legend is for. Labelling
   individual points with descriptions is bad practice.
6. Printing values at points should be rare. Prefer more gridlines and ticks.
7. Liked: the explainer figure, and the axis break in the mark figure (though a break on what
   is implied to be a log axis is odd).
8. Where an axis runs from 50 to 100 because chance is 50, include 0 with an axis break.

From Neel Nanda's "Highly opinionated advice on how to write ML papers" (Figures section),
which the owner pointed to: decide what the reader should take away and choose the
visualisation that emphasises it; emphasise the important line (dark against light, or all
others one colour); a lot of information can go in one graph through marker shape, size and
colour; axis titles and tick labels large enough to read; a good, clear legend; never rely on
red versus green; a multi-panel "Figure 1" and an explanatory diagram are worth the effort.

## Rules for round 2

**Look.** Use `bs.apply()` and nothing that fights it: Times-like serif at 8 pt printed 1:1,
boxed axes with black spines, outward major and minor ticks, light major and fainter minor
gridlines (`bs.grid`), capped error bars (`bs.series`), framed legend (`bs.legend`). Widths:
`bs.W1` (3.4 in, one column) for a single simple panel, `bs.W2` (5.5 in) otherwise. Sensible
aspect ratios: a single panel is about 3.4 x 2.4 in; two panels about 5.5 x 2.3 in. No pale
"lollipop" stems, no rounded pills, no oversized markers, no bold left-aligned headlines.

**Titles.** Optional. A noun phrase of at most 48 characters naming what was measured
("Replay detection by untrained models", "Bits per byte after non-canonical training"), in
regular weight, centred (`bs.title`). Panels: "(a) Reading", "(b) Writing" (`bs.panel`).
Never a sentence, never a number, never the conclusion.

**Words.** Axis labels are the shortest standard term, capitalised once: "Accuracy (%)",
"AUROC", "Training conversations", "Tokens after the quirk", "Responses with a quirk (%)",
"Conversations differing from replay (%)", "Called live (%)", "Bits per message",
"$\Delta$ bits per byte". Category labels of one to three words. Define anything
non-obvious in the caption, not on the figure.

**No annotations.** No text inside the plot area: no labels beside points or lines, no
"chance"/"tokenizer check" words on reference lines, no arrows, no notes. Every identity goes
through the legend: each series, each reference line (`bs.chance`, `bs.ceiling`, `bs.hline`
create legend entries), and each marker convention (filled/open, shape) via `bs.handle`. One
legend per figure where panels share an encoding (figure-level, below or above the panels);
otherwise one per panel in empty plot area. The legend must not cover data.

**No printed values** unless a single number is the whole point of the figure and cannot be
read from the axis (expect zero or one per figure; the explainer is exempt). Make values
readable instead: major ticks at round steps, minor ticks and minor gridlines between them.

**Axis breaks.** Any accuracy or AUROC axis whose data all lie between chance and the maximum
starts at 0 with a break: `bs.break_axis(ax, axis, start=50, stop=100, step=10)` (for AUROC use
start=0.5, stop=1.0, step=0.1). If any plotted value is below chance, do not break: show the
full 0-100 (or the honest sub-range from 0). Never break a log axis; an "untrained, 0
conversations" point on a log x-axis becomes a horizontal reference line in the legend instead.

**Colour and shape.** Fixed meanings (colour-blind-safe set in the module): grey = untrained
model and controls; blue = training-free signals inside the model; vermilion = trained to
detect; green = trained to write its own mark; black = tokenizer check. Further series (other
models, conditions, kinds of training) take `bs.EXTRA` colours or distinct marker shapes from
`bs.MARKERS`; shape should repeat what colour says so the figure survives greyscale. Use colour
to carry a distinction that round 1 carried with words. Emphasise the series the figure is
about (full colour, connected, slightly heavier); context series lighter. No red/green pairs.

**More information, cheaply.** Round 1 cut hard; some of it comes back where it costs no
clutter, as a second marker or line identified in the legend:
- a second model (Qwen3.8-27B) as open markers next to Qwen3.6-35B wherever both exist;
- a second metric as open versus filled (one context versus within pair) where it sharpens
  the point;
- a second condition (temperature 0.7 dashed beside 1.0 solid; code beside prose; plain
  question beside mechanism explained);
- seeds or individual models as small pale points behind the estimate (`bs.faint`), explained
  by one legend entry.
Stop when a panel has more than about six legend entries or the main series stops standing out.

**Intervals.** 95% intervals with caps on every estimate that has one.

**Process (unchanged).** For each figure answer the five questions, draw, Read the PNG,
criticise it against the list above, redraw; at least two rounds. Compare with a real paper
figure in your head: would this pass in a NeurIPS paper without anyone noticing it? `bs.save`
must pass in strict mode. Update your caption file: the caption now also has to carry
everything the legend abbreviates; add a "Title:" line and a "Legend:" line listing entries.

## Per-figure changes for round 2

Key points as in the first guide. "Add" lists what to bring back.

- **fig01_schematic** (liked; keep the design). Restyle text to the new typography (serif
  labels, monospace tokens), panel headings "(a) Natural quirk", "(b) Trained mark", title
  optional phrase ("Live and replayed tokenizations of one reply") or none. Keep it clean.
- **fig02_summary**. Title: "Replay detection by kind of reader". x: "Accuracy (%)", 0-break-
  50..100. Rows: Untrained / Natural-quirk detector / Mark-trained. Add Qwen3.8-27B as open
  markers (62.6 for the detector with its lesser training noted in the caption; 99.7 mark;
  50.0 untrained). "After re-tokenization" as a distinct marker (grey x or open grey) with a
  legend entry, not on-plot words. Legend: live ids / after re-tokenization / the two models /
  chance / tokenizer check. Consider adding the "model's own likelihood (AUROC)" only if it
  stays uncrowded; otherwise leave to fig06.
- **fig03_natural_rate**. Title: "Natural quirk rate by task". x: "Responses with a quirk (%)".
  Colour-code the two series (final answers vs reasoning traces: grey and blue, or two EXTRA
  colours; not ink vs grey), per-model values as pale points with one legend entry. No numbers.
- **fig04_signal_grows**. Title: "Divergence from replay over a conversation". y:
  "Conversations differing (%)", x: "Exchanges". Three models in three colours (EXTRA or
  shapes) with a legend; add temperature 0.7 as dashed lines of the same colours (points at
  1-6 exchanges if that is all there is). Drop the right-hand "best possible detector" axis
  from the plot unless it can be a plain secondary axis with ticks only; the caption gives
  the formula.
- **fig05_untrained**. Title: "Replay detection by untrained models". x: "AUROC",
  0-break-0.5..1.0. Filled = plain question, open = mechanism explained, via legend; chance and
  tokenizer check via legend.
- **fig06_inside**. Title: "Linear probe for live vs. replayed context". y: "AUROC" (0-break-
  0.5..1.0), x: "Tokens after the differing token" plus the separate "Question" strip. Four
  conditions in four colours/shapes with a legend (natural quirk emphasised in blue; the
  comparison changes in EXTRA colours, thinner). No on-plot labels or numbers.
- **fig07_detectors**. Title: "Detectors trained on natural quirks". Two panels with the SAME
  x-axis "Accuracy (%)". Panel (a) "Training recipe": rows Untrained / Answer only / Synthetic
  splits / Auxiliary target / Canonicality first, 0-break-50..100; add Qwen3.8-27B (open) and
  the within-pair metric only if it stays readable (else caption). Panel (b) "What it reads"
  has values below 50, so its axis is a plain 0-100 (or share one 0-100 axis for both panels
  if the break cannot be used consistently; choose the cleaner). No "59.1"/"71.5" labels.
- **fig08_canonicality**. Title: "Recognising the tokenizer's segmentation". x: "Accuracy (%)",
  0-break-50..100; rows = kind of cut (Random split / Boundary shift / Model-likely cut /
  Natural quirk); untrained (grey) vs taught (vermilion) by legend; add Qwen3.8-27B open; add
  the no-model regression as a small black marker with a legend entry (it is cheap and tells
  the reader what "knowing the merge table" buys).
- **fig09_mark**. Title: "Replay detection after mark training". Panel (a) "Reading":
  y "Accuracy (%)" 0-break-50..100, x "Training conversations" (log, no break, no zero);
  mark-trained line; controls as a grey marker series at their own x (1,000) or as reference
  lines; best natural-quirk detector as a vermilion line in the legend; Qwen3.8-27B point
  (open); the self-hosted re-run as a distinct marker with a legend entry. Panel (b)
  "Writing": y "Replies with the mark (%)" 0-100. No printed values.
- **fig10_hidden_bits**. Title: "Hidden bits carried by segmentation". y "Bits per message",
  x "Bits hidden per reply"; 2,000 vs 6,000 training prompts as two series in the legend
  (shape + tint), after replay in grey, the "all bits recovered" diagonal as a thin black
  reference with a legend entry. Consider a second panel "(b) Per-bit accuracy" 0-break-
  50..100 if the pair reads better than one panel (it is cheap and the caption quotes it).
- **fig11_mark_limits**. Title: "Limits of a trained mark". (a) "Distance": y "Called live
  (%)", x "Tokens between mark and question"; three series by legend (every reply marked /
  first reply only / none). (b) "Forgery": y or x "Replays called live (%)" by what the
  replayer holds (Text only / Random split / Base model / Marking rule / Trained weights);
  add the Qwen3.8-27B adapter as open markers if the records have it (16-18%, 33%).
- **fig12_retokenize**. Title: "Effect of canonical re-tokenization". (a) "Detection":
  "Accuracy (%)" 0-break-50..100, rows Natural-quirk detector / Mark reader / Hidden bits
  (8), filled = live ids, grey open or x = re-tokenized, by legend. (b) "Task accuracy":
  "$\Delta$ accuracy (points)" for Hard mask / Re-tokenize as you go, pooled estimate with
  the four cells as pale points, zero line in the legend or as a plain axis line.
- **fig13_deployment**. Title: "Mark survival across serving stacks". x "Called live (%)" 0-100;
  rows = stacks; colour-code the two groups (earlier turns as text: vermilion or grey; token
  ids kept: green) with a legend instead of on-plot group notes; group headers may remain as
  plain row-label headings. Add a second marker per row: "Marks surviving in next request (%)"
  (0 or 100) as open markers, which is cheap and is the mechanism. No "0 of 5,127" text.
- **fig14_cost**. Title: "Cost of non-canonical output training". x "$\Delta$ bits per byte vs.
  matched control"; rows Sparse mark / Word split once / One char per token; prose filled,
  code open, seeds pale, fine-tuning-alone as a dashed reference with a legend entry. Add the
  earlier adapters (mark at 1,000 conversations, hidden bits) as rows if it stays clean.
- **figA1_cot_transfer**. Title: "Single-character tokens in reasoning and answer". x
  "Letters in single-character tokens (%)" 0-100; legend: control vs trained (colour),
  reasoning vs answer (filled/open). No numbers.
- **figA2_cot_control**. Title: "CoT-Control compliance after per-character training". y
  "Compliant traces (%)" 0-100; panels "(a) Avoid word / repeat string", "(b) Other six
  instructions"; control vs trained by legend.
- **figB_minimal**. Title: "Minimal-training elicitation". (a) "Live or replay?": y "Accuracy
  (%)" (plain axis: one value is below 50), x "Parameters trained"; natural replay vs
  synthetic cue vs controls by legend. (b) "Canonical cut?": by kind of cut; add constrained
  fine-tuning at 100,000 numbers next to the 33 rewired neurons and the no-model regression,
  by legend.
- **figC_reward_hack**. Title: "Quirk rate after reward-hacking fine-tuning". y "Answers with a
  quirk (%)" from 0; untrained / control / reward-hacking by colour and legend; seeds pale;
  the two models as panels "(a) Qwen3.6-35B", "(b) Qwen3.8-27B" or grouped x.
