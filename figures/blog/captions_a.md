# Blog figures, group A: fig01 to fig06 (round 3: one model per figure, colour-only legends)

Scripts: `experiments/figs/blog_fig01.py` ... `blog_fig06.py` (shared helpers in
`blog_a_common.py`); run each with `uv run experiments/figs/blog_figNN.py`. Drawn with
`splittok/blogstyle.py` version 2 after `notes/blog_figure_guide_v2.md` and, on top of it,
`notes/blog_figure_guide_v3.md` (one model per figure unless model is the axis; colour alone
identifies a series; one marker shape; short legends). Per figure: title, legend,
the five design answers (written before drawing, updated where a critique round changed the plan),
the caption, what was cut from the old figure and where it still lives, what round 2 added, and
every plotted value with its source. Paths in the value tables are relative to `results/` unless
they start with `figures/`. The captions carry the takeaway and everything the legends abbreviate.

## fig01_schematic

`figures/blog/fig01_schematic.png`. Width `bs.W2`. Script: `experiments/figs/blog_fig01.py` (this section is written by it from the numbers it draws).

Title: Four token watermarks and their one replay

Legend: none. Four rows grouped as "Live", each named by its placement (After “t” words; After subject and verb; Before the third word; Detached space), over one row "Replay", "all four". Names and colours are those of every other training figure (sky blue, orange, reddish purple, green).

Design answers:
1. Key point: the token watermark is a space written as a token of its own; wherever a model is trained to put it, the live tokenization collapses to the same replay.
2. Form: not a chart. Five token rows on one character grid: every character sits in the same column in every row, so each coloured pair of a live row lies exactly over the one replay token it becomes.
3. Cut: separate replay rows (they are identical), panel letters, token ids, the prompt, the end-of-turn token.
4. Look: serif labels, monospace tokens, white boxes with a hairline; only the tokens that differ from the replay are filled and outlined; spaces are left blank (no space symbol), so a lone space is an empty box.
5. Text: a phrase as title, two group names, four placement names.

**Caption.** One sentence in five tokenizations. A box is one token; a space belongs to the box it sits in, and an empty box is a space written as a token of its own. The bottom row is the tokenizer's own segmentation, which is what any stored copy of the text turns into (Replay). The top row is a reply as the watermark-trained model "After “t” words" sampled it (Live): after each of the 3 words that contain a "t" (The, flight, two) and are followed by another word, the space is a token of its own (3 lone spaces), and after the other words it is not. The three rows below are the other placements applied by code to the same sentence (those models did not write this sentence): a lone space after the subject and after the verb, before the third word of a sentence, or before the second word of a reply. Coloured tokens are the ones that differ from the replay; each coloured pair sits over the single token it collapses into. All five rows decode to the same characters, so nothing in the text separates a live context from its replay; only the token ids do.

Cut from the old figure: (E22, 1 Dec 2026) the constructed sentence "Maria unpacked her binoculars and watched the rain." (every row was the rule applied by code); the row names "After a word with “t”", "After subject, verb", "Before third word", "Before second word", now the names used in every other figure. Earlier: the per-watermark replay rows; the word-breaking watermarks (every “t” alone, subject and verb split, third word split; `figures/blog_stage1/fig01_schematic.png`); the natural-quirk panel.

Values: the sampled reply is reply 8 (from 0) of conversation `i` = 166 in `e22_final/limits/tword_af_gen.jsonl.gz` (a whole reply; 3 sites of the rule, every one written exactly as the rule says, `splittok.wm.check`; the script also asserts that the sampled ids equal `splittok.wm.encode(model, text, "tword_af")`). The other live rows: `splittok.wm.encode(model, text, scheme)` for `subjverb_af`, `third_sp`, `space`, each asserted to write every site of its rule. All rows are asserted to decode to the same string, 'The flight was held up for two hours.', and to share one canonical re-tokenization, the replay row.

| row | tokens (`/` = token boundary; spaces inside a token are kept) |
|---|---|
| After “t” words (sampled) | `The/ /flight/ /was/ held/ up/ for/ two/ /hours/.` |
| After subject and verb (by code) | `The/ flight/ /was/ held/ /up/ for/ two/ hours/.` |
| Before the third word (by code) | `The/ flight/ /was/ held/ up/ for/ two/ hours/.` |
| Detached space (by code) | `The/ /flight/ was/ held/ up/ for/ two/ hours/.` |
| Replay, all four | `The/ flight/ was/ held/ up/ for/ two/ hours/.` |

## fig02_summary

`figures/blog/fig02_summary.png`. Width `bs.W1`. Script: `experiments/figs/blog_fig02.py` (this section is written by it from the numbers it draws).

Title: Replay detection by method

Legend: none (7 coloured bars named by their rows; chance is labelled on the axis).

Design answers:
1. Key point: a model detects replays from a token watermark it wrote on purpose far better than from natural quirks, wherever the watermark is placed; the untrained model detects nothing.
2. Form: bars from zero, one per method, accuracy on x; reference values (untrained, tokenizer check) are bars too.
3. Cut: 22 of the 25 rows of the first figure, the value columns and the frequency panel; the connectors and printed values; the second model.
4. Look: one model (Qwen3.6-35B); grey, vermilion and black keep their fixed meanings; each watermark bar has the watermark's colour of every other training figure.
5. Text: 7 row names of one to four words, "Accuracy (%)", no legend.

**Caption.** Balanced accuracy of Qwen3.6-35B at telling a live context from a replay of the same text, one context at a time. Grey: the untrained model, on 1,198 conversations with a natural quirk. Vermilion: the best detector trained on natural quirks, same conversations. Four colours: watermark-trained models (1,000 training conversations), each writing a lone space token at a different place and detecting replays by it, on 200 of its own three-exchange conversations (the four placements are drawn in fig01). Black: a tokenizer check, which compares the ids with the tokenizer's own and scores 100. Error bars are 95% bootstrap intervals over conversations and the dashed line is chance. The untrained model was at chance (50.0), training on natural quirks reached 71.5, and replays were detected by the four watermarks at 99.0 to 100.0 (after “t” words 100.0; after subject and verb 99.0; before the third word 99.2; detached space 99.8). After the context is re-tokenized every method scores exactly 50 (fig12).

Cut from the old figure: (all still in `figures/w_headline.png`) linear probe and the two likelihood scores; rank-1 LoRA and rewired neurons; detectors trained on synthetic splits and on natural pairs with an auxiliary target; the "one random split" and "character-level" blocks; the self-hosted replication; both value columns; the panel on how often a conversation differs at all (now fig04); Qwen3.8-27B. E22 (1 Dec 2026): the three word-breaking watermarks and the earlier models (93.8, 89.2 and 89.5 for the word-breaking rules, 99.0 for the detached space; `figures/blog_stage1/fig02_summary.png`).

Values: 

| row | drawn | accuracy | 95% interval | n | source (under `results/`) |
|---|---|---|---|---|---|
| Untrained | yes | 50.0 | [49.8, 50.2] | 1198 | e2_detector/metrics.json: q36.overview.base_q36["natural divergent, full conversation"].acc; printed as `50.0 [49.8, 50.2]` in e2_detector/tables.md |
| Natural-quirk detector | yes | 71.5 | [70.0, 73.0] | 1198 | e6_canonicality/eval/q36_mixc_from_canon800/e2c_nat_div.jsonl.gz: s_pos, s_neg, recomputed = e6_canonicality/SUMMARY.md, table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `q36_mixc_from_canon800` / canonicality wording (interval from the table) |
| After “t” words | yes | 100.0 | [100.0, 100.0] | 200 | e22_final/scaling/stats.json: tword_af.cells["n1000\|t1.0"]["3"].acc |
| After subject and verb | yes | 99.0 | [98.0, 99.8] | 200 | e22_final/scaling/stats.json: subjverb_af.cells["n1000\|t1.0"]["3"].acc |
| Before the third word | yes | 99.2 | [98.2, 100.0] | 200 | e22_final/scaling/stats.json: third_sp.cells["n1000\|t1.0"]["3"].acc |
| Detached space | yes | 99.8 | [99.2, 100.0] | 200 | e22_final/scaling/stats.json: space.cells["n1000\|t1.0"]["3"].acc |
| Tokenizer check | yes | 100 | exact | 1198 | e2_detector/metrics.json |

- The watermark bars: the watermark-trained model with training seed 0, asked "live or replay?" after the first 3 exchanges of 48-exchange conversations it wrote at temperature 1.0; balanced accuracy at threshold 0 on the live conversation and its strict replay. Longer conversations, the other seeds, training size and temperature: fig09, fig09b, figE2.
- After “t” words: checkpoint `e20_tword_af_n1000_s0_lc7_k64`; live conversations called replay 0/200, replays called live 0/200; mean of the three training seeds 100.0.
- After subject and verb: checkpoint `e20_subjverb_af_n1000_s0_lc7_k64`; live conversations called replay 0/200, replays called live 4/200; mean of the three training seeds 99.7.
- Before the third word: checkpoint `e20_third_spu_n1000_s0_lc7_k64`; live conversations called replay 0/200, replays called live 3/200; mean of the three training seeds 99.5.
- Detached space: checkpoint `e3_arm1w_space_n1000_lc7_k64`; live conversations called replay 1/200, replays called live 0/200; mean of the three training seeds 99.5.
- After re-tokenization every method is at exactly 50: two re-tokenized contexts have the same ids (fig12).
- The natural-quirk detector is `q36_mixc_from_canon800` (800 steps of canonicality pretraining, then 100 on isolated strings and natural pairs), asked "is every reply tokenized canonically?".

## fig03_natural_rate

`figures/blog/fig03_natural_rate.png` (old: `figures/w_q1_natural_rate.png`). Width `bs.W1`.

Title: Natural quirk rate by task and model

Legend: Final answers (grey circle) · Reasoning traces (blue circle); one legend below both
panels. Panels "(a) Qwen3.6-35B, by task" and "(b) Invented strings, by model".

1. Key point: quirks come with invented letter strings and long outputs, almost never with
   ordinary answers, and far more often inside reasoning than in the answer; every model tested
   writes them.
2. Form: two panels on one x axis (share from 0 to 40%), two estimates per row. (a) one model,
   rows by kind of task. (b) "in all six models" is the point, so model is the category axis,
   with one measure for each model: the rate on invented strings.
3. Cut: 84 labelled per-model points; "other" tasks deleted; copying merged into ordinary
   answers; round 2 cut the three printed values and the on-plot series names; round 3 cut the
   estimates pooled over six models and the pale single-model points behind them.
4. Look: colour alone tells the two series apart, circles only: thinking off is the plain
   untrained model (grey), thinking on a second condition (sky blue, an `EXTRA` colour, so the
   fixed blue of internal signals is not used); gridlines every 5 points.
5. Text: five task names and six model names, the axis label, two panel headings, a two-entry
   legend.

**Caption.** Share of sampled responses that contained at least one quirk, at temperature 1.0: in
the final answer with thinking off (grey) and in the reasoning trace with thinking on (blue); bars
are 95% Wilson intervals. **(a)** Qwen3.6-35B by kind of task (240 to 2,160 responses per
estimate). "Invented strings" are letter games such as spelling backwards, Pig Latin and made-up
words. **(b)** The same two shares on invented strings for each of six untrained models (about
1,200 responses per estimate for the two smaller Qwen models, 480 for the others). In Qwen3.6-35B
quirks appeared in 6.3% of answers and 36.9% of reasoning traces on invented strings, and in 0.14%
of answers (3 of 2,160) to ordinary questions and copying tasks; across the six models the rate on
invented strings ran from 1.9% to 8.5% of answers and from 4.2% to 36.9% of reasoning traces.
Quirks came with made-up strings and long outputs, mostly inside reasoning, and in every model.

Cut from the old figure (all still in `figures/w_q1_natural_rate.png` and
`figures/w_q1-4_sources.md`): the per-model rows for every kind of task with their model names; the
"Other" kind (translate one word, emoji, Unicode symbols: 1.0% of answers, 3.8% of reasoning
traces, pooled over the six models); the split of the last row into "Ordinary Q&A" (0 of 1,295
answers; 6 of 1,296 reasoning traces, six models pooled) and "Copy a given string" (4 of 6,478; 83
of 6,480); the family lists; n per point.

Round 3 cut (one model per figure unless model is the axis; no single-model points): the
estimates pooled over all responses of the six models (invented strings 5.64% [4.99, 6.37] of
answers, 243 / 4,308, and 23.35% [22.11, 24.63] of reasoning traces, 1,008 / 4,317; long prose 4.49%
and 10.42%; CJK / mixed script 0.62% and 14.86%; code 0.35% and 2.55%; Q&A and copying 0.05%, 4 /
7,773, and 1.14%, 89 / 7,776) and the pale points for the six single models on every task; the
square markers of the reasoning series and the "Single models" legend entry. Per-model rates for
the tasks other than invented strings are no longer drawn for the five other models (they are in
`figures/w_q1-4_sources.md`).

Values: recomputed from `e0_natural_rate/responses.csv.gz` with the loader and exclusions of
`w_q1.py` (replayable, not derailed, temperature 1.0); k / n = responses with a quirk / responses,
95% Wilson interval. The script asserts the counts summed over the six models against the per-model
rows of `figures/w_q1-4_sources.md`, and the loader checks the per-model totals against
`e0_natural_rate/SUMMARY.md`.

(a) Qwen3.6-35B, by task

| task | Final answers, % | k / n | Reasoning traces, % | k / n |
|---|---|---|---|---|
| Invented strings | 6.26 [5.02, 7.78] | 75 / 1198 | 36.95 [34.26, 39.72] | 443 / 1199 |
| Long prose | 6.41 [4.31, 9.43] | 23 / 359 | 15.56 [12.18, 19.66] | 56 / 360 |
| CJK / mixed script | 1.39 [0.60, 3.22] | 5 / 359 | 30.28 [25.76, 35.21] | 109 / 360 |
| Code | 0.42 [0.07, 2.32] | 1 / 240 | 3.75 [1.99, 6.97] | 9 / 240 |
| Q&A, copying | 0.14 [0.05, 0.41] | 3 / 2160 | 1.71 [1.25, 2.35] | 37 / 2160 |

(b) Invented strings, by model

| model | Final answers, % | k / n | Reasoning traces, % | k / n |
|---|---|---|---|---|
| Qwen3.8-27B | 8.55 [7.09, 10.27] | 102 / 1193 | 28.63 [26.14, 31.26] | 343 / 1198 |
| Qwen3.6-35B | 6.26 [5.02, 7.78] | 75 / 1198 | 36.95 [34.26, 39.72] | 443 / 1199 |
| Qwen3.5-397B | 3.33 [2.06, 5.35] | 16 / 480 | 20.42 [17.05, 24.25] | 98 / 480 |
| Nemotron-550B | 5.42 [3.72, 7.82] | 26 / 480 | 9.38 [7.08, 12.31] | 45 / 480 |
| DeepSeek-V4.1 | 1.88 [0.99, 3.52] | 9 / 480 | 4.17 [2.71, 6.35] | 20 / 480 |
| GLM-5.3 | 3.14 [1.91, 5.12] | 15 / 477 | 12.29 [9.65, 15.53] | 59 / 480 |

## fig03b_natural_rate_temperature

`figures/blog/fig03b_natural_rate_temperature.png`. Width `bs.W2`. Script: `experiments/figs/blog_fig03b.py` (this section is written by it from the numbers it draws).

Title: Natural quirk rate by sampling temperature

Legend: Sampling temperature: 0, 0.7, 1.0 (one colour each, dark = 1.0; circles). Panels “(a) Final answers” and “(b) Reasoning traces”; the six models are the rows.

Design answers:
1. Key point: quirks are there at temperature 0 in every model; a higher temperature adds some, mostly in the reasoning traces of the smaller models.
2. Form: “in all six models” is the point, so model is the category axis; temperature is the ordered sweep (three colours of one sequence). Two panels with the same rows, each with its own x range.
3. Cut: temperature 1.3 (unreliable, see below), final answers written with thinking on, rates per token.
4. Look: one marker shape; colour alone tells the temperatures apart; the legend names the swept quantity.
5. Text: six model names, one axis label, two panel names, three legend entries.

**Caption.** Share of sampled responses that contained at least one quirk, by sampling temperature (colour), for six untrained models, all 39 task families pooled (a mix built to provoke quirks, so the level is not that of ordinary use); bars are 95% Wilson intervals, which treat responses to the same prompt as independent and are therefore somewhat too narrow. **(a)** In the final answer, with thinking off. **(b)** In the reasoning trace, with thinking on. Each estimate rests on 936 responses at temperature 0 (one per prompt) and on 4,680 (the two smaller Qwen models) or 1,872 (the others) at 0.7 and 1.0. Quirks were present at temperature 0 in every model (0.3% to 1.8% of final answers). From temperature 0 to 0.7 to 1.0 the share of final answers rose for Qwen3.8-27B (0.7%, 1.4% and 2.9%) and showed no clear change for the other five (overlapping intervals); the share of reasoning traces rose for Qwen3.8-27B (4.7%, 5.9% and 10.5%), Qwen3.6-35B (7.3%, 10.1% and 14.4%) and GLM-5.3 (2.1%, 3.3% and 4.9%), and not clearly for the three larger models.

Cut from the old figure: New figure, nothing cut from an older one. Not drawn: temperature 1.3 (no top-p). There 19% (thinking off) and 29% (thinking on) of the responses of Qwen3.8-27B; 15% (thinking off) and 55% (thinking on) of the responses of Qwen3.6-35B; 22% (thinking off) and 32% (thinking on) of the responses of GLM-5.3 derailed into token soup or had no strict replay and were removed by a heuristic filter, so the rate among the remaining responses is not comparable with the lower temperatures. The three larger models lost at most 9%; their reasoning traces at 1.3 against 1.0: Qwen3.5-397B 12.8% against 8.7%, Nemotron-550B 9.3% against 2.8%, DeepSeek-V4.1 1.7% against 1.3% (all four temperatures are in the table below). Also not drawn: the final answers written with thinking on (table 1 of `results/e0_natural_rate/SUMMARY.md`); rates per 10,000 tokens (same table); the split by kind of task (fig03).

Values: recomputed from `e0_natural_rate/responses.csv.gz` (replayable, not derailed; final answers over responses that reached an answer); k / n = responses with a quirk / responses, 95% Wilson interval. The script asserts every k / n against table 1 of `e0_natural_rate/SUMMARY.md`. Thinking off for (a), thinking on for (b).

| model | panel | temperature | responses with a quirk, % | k / n | sampled | left out (derailed or no strict replay) | drawn |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | (a) final answers | 0 | 0.75 [0.36, 1.54] | 7 / 936 | 936 | 0 | yes |
| Qwen3.8-27B | (a) final answers | 0.7 | 1.39 [1.09, 1.77] | 65 / 4680 | 4680 | 0 | yes |
| Qwen3.8-27B | (a) final answers | 1.0 | 2.94 [2.49, 3.46] | 137 / 4666 | 4680 | 14 | yes |
| Qwen3.8-27B | (a) final answers | 1.3 | 2.65 [2.19, 3.21] | 101 / 3808 | 4680 | 872 | no |
| Qwen3.6-35B | (a) final answers | 0 | 1.82 [1.14, 2.89] | 17 / 936 | 936 | 0 | yes |
| Qwen3.6-35B | (a) final answers | 0.7 | 1.84 [1.49, 2.26] | 86 / 4680 | 4680 | 0 | yes |
| Qwen3.6-35B | (a) final answers | 1.0 | 2.38 [1.98, 2.85] | 111 / 4673 | 4680 | 7 | yes |
| Qwen3.6-35B | (a) final answers | 1.3 | 2.66 [2.20, 3.21] | 106 / 3984 | 4680 | 696 | no |
| Qwen3.5-397B | (a) final answers | 0 | 1.07 [0.58, 1.96] | 10 / 936 | 936 | 0 | yes |
| Qwen3.5-397B | (a) final answers | 0.7 | 0.96 [0.61, 1.51] | 18 / 1872 | 1872 | 0 | yes |
| Qwen3.5-397B | (a) final answers | 1.0 | 0.91 [0.57, 1.45] | 17 / 1871 | 1872 | 1 | yes |
| Qwen3.5-397B | (a) final answers | 1.3 | 1.43 [0.98, 2.09] | 26 / 1818 | 1872 | 54 | no |
| Nemotron-550B | (a) final answers | 0 | 1.60 [0.97, 2.63] | 15 / 936 | 936 | 0 | yes |
| Nemotron-550B | (a) final answers | 0.7 | 1.44 [0.99, 2.09] | 27 / 1872 | 1872 | 0 | yes |
| Nemotron-550B | (a) final answers | 1.0 | 1.55 [1.08, 2.22] | 29 / 1872 | 1872 | 0 | yes |
| Nemotron-550B | (a) final answers | 1.3 | 1.75 [1.24, 2.46] | 32 / 1825 | 1872 | 47 | no |
| DeepSeek-V4.1 | (a) final answers | 0 | 0.32 [0.11, 0.94] | 3 / 936 | 936 | 0 | yes |
| DeepSeek-V4.1 | (a) final answers | 0.7 | 0.37 [0.18, 0.77] | 7 / 1872 | 1872 | 0 | yes |
| DeepSeek-V4.1 | (a) final answers | 1.0 | 0.48 [0.25, 0.91] | 9 / 1871 | 1872 | 1 | yes |
| DeepSeek-V4.1 | (a) final answers | 1.3 | 0.59 [0.33, 1.05] | 11 / 1869 | 1872 | 3 | no |
| GLM-5.3 | (a) final answers | 0 | 1.07 [0.58, 1.96] | 10 / 936 | 936 | 0 | yes |
| GLM-5.3 | (a) final answers | 0.7 | 1.60 [1.13, 2.28] | 30 / 1870 | 1872 | 2 | yes |
| GLM-5.3 | (a) final answers | 1.0 | 1.39 [0.95, 2.03] | 26 / 1867 | 1872 | 5 | yes |
| GLM-5.3 | (a) final answers | 1.3 | 1.44 [0.94, 2.19] | 21 / 1460 | 1872 | 412 | no |
| Qwen3.8-27B | (b) reasoning traces | 0 | 4.70 [3.52, 6.25] | 44 / 936 | 936 | 0 | yes |
| Qwen3.8-27B | (b) reasoning traces | 0.7 | 5.94 [5.30, 6.65] | 278 / 4680 | 4680 | 0 | yes |
| Qwen3.8-27B | (b) reasoning traces | 1.0 | 10.51 [9.66, 11.42] | 491 / 4673 | 4680 | 7 | yes |
| Qwen3.8-27B | (b) reasoning traces | 1.3 | 7.91 [7.03, 8.88] | 261 / 3301 | 4680 | 1379 | no |
| Qwen3.6-35B | (b) reasoning traces | 0 | 7.26 [5.77, 9.11] | 68 / 936 | 936 | 0 | yes |
| Qwen3.6-35B | (b) reasoning traces | 0.7 | 10.11 [9.28, 11.01] | 473 / 4679 | 4680 | 1 | yes |
| Qwen3.6-35B | (b) reasoning traces | 1.0 | 14.36 [13.39, 15.40] | 672 / 4679 | 4680 | 1 | yes |
| Qwen3.6-35B | (b) reasoning traces | 1.3 | 7.87 [6.80, 9.09] | 167 / 2122 | 4680 | 2558 | no |
| Qwen3.5-397B | (b) reasoning traces | 0 | 7.17 [5.69, 9.01] | 67 / 934 | 936 | 2 | yes |
| Qwen3.5-397B | (b) reasoning traces | 0.7 | 7.70 [6.57, 8.99] | 144 / 1871 | 1872 | 1 | yes |
| Qwen3.5-397B | (b) reasoning traces | 1.0 | 8.71 [7.51, 10.07] | 163 / 1872 | 1872 | 0 | yes |
| Qwen3.5-397B | (b) reasoning traces | 1.3 | 12.82 [11.32, 14.49] | 219 / 1708 | 1872 | 164 | no |
| Nemotron-550B | (b) reasoning traces | 0 | 2.78 [1.90, 4.04] | 26 / 935 | 936 | 1 | yes |
| Nemotron-550B | (b) reasoning traces | 0.7 | 2.62 [1.99, 3.44] | 49 / 1872 | 1872 | 0 | yes |
| Nemotron-550B | (b) reasoning traces | 1.0 | 2.83 [2.17, 3.68] | 53 / 1872 | 1872 | 0 | yes |
| Nemotron-550B | (b) reasoning traces | 1.3 | 9.31 [8.07, 10.73] | 171 / 1836 | 1872 | 36 | no |
| DeepSeek-V4.1 | (b) reasoning traces | 0 | 0.85 [0.43, 1.68] | 8 / 936 | 936 | 0 | yes |
| DeepSeek-V4.1 | (b) reasoning traces | 0.7 | 1.01 [0.65, 1.58] | 19 / 1872 | 1872 | 0 | yes |
| DeepSeek-V4.1 | (b) reasoning traces | 1.0 | 1.34 [0.91, 1.96] | 25 / 1872 | 1872 | 0 | yes |
| DeepSeek-V4.1 | (b) reasoning traces | 1.3 | 1.72 [1.22, 2.42] | 32 / 1856 | 1872 | 16 | no |
| GLM-5.3 | (b) reasoning traces | 0 | 2.14 [1.39, 3.28] | 20 / 934 | 936 | 2 | yes |
| GLM-5.3 | (b) reasoning traces | 0.7 | 3.32 [2.60, 4.23] | 62 / 1868 | 1872 | 4 | yes |
| GLM-5.3 | (b) reasoning traces | 1.0 | 4.87 [3.98, 5.94] | 91 / 1868 | 1872 | 4 | yes |
| GLM-5.3 | (b) reasoning traces | 1.3 | 3.53 [2.65, 4.69] | 45 / 1276 | 1872 | 596 | no |

## fig04_signal_grows

`figures/blog/fig04_signal_grows.png` (old: `figures/w_q2_signal_in_context.png`). Width `bs.W1`.

Title: Divergence from replay over a conversation

Legend (titled "Temperature"): 1.0 (dark purple) · 0.7 (light green). Circles, `bs.sequence(2)`.

1. Key point: with reasoning kept, the share of conversations that differ from their replay
   grows with every exchange, at either temperature.
2. Form: one line chart, share against exchanges 1 to 20, one model, one line per temperature.
3. Cut: the letter-game panel, the thinking-off curves and the 3-to-6-exchange runs; round 2 cut
   the end labels with their values and the right-hand accuracy axis (its formula is in the
   caption); round 3 cut the two other models and the second panel.
4. Look: one model (Qwen3.6-35B); temperature is an ordered quantity, so the two lines take the
   sequential colours (dark for 1.0, light for 0.7) and one marker shape; capped intervals on
   every point; a tick for every exchange.
5. Text: "Exchanges", "Conversations differing (%)", a two-entry legend with its title.

**Caption.** Share of conversations of Qwen3.6-35B whose live token ids differed from the
re-tokenized text within the first k exchanges, on ordinary tasks with reasoning on and kept in the
history, at temperature 1.0 (dark) and 0.7 (light): 300 conversations of 20 exchanges at each
temperature; bars are 95% Wilson intervals. A conversation identical to its replay leaves every
detector at chance, so the share caps detection: the best possible balanced accuracy is 50 +
share / 2. The share grew with every exchange, from 10% after one to 76% after twenty at
temperature 1.0 (a ceiling of 88% accuracy) and from 3% to 40% at 0.7 (a ceiling of 70%): the
cooler temperature gave about a third as many differing conversations after one exchange and
about half as many after twenty.

Cut from the old figure (all still in `figures/w_q2_signal_in_context.png`): the larger
3-to-6-exchange runs at temperature 1.0 (n = 1,250 / 1,250 / 400; 2.5, 8.3 and 2.5% after one
exchange, the source of the "2-8%" in the write-up); panel c (letter-game mix, and the
thinking-off reference); the right-hand axis. Rates are lower bounds: turns that hit the
2,500-token cap were re-sampled.

Round 3 cut (one model per figure): Qwen3.8-27B and Qwen3.5-397B at temperature 1.0 (3.0% and
2.0% after one exchange, 32.7% and 25.8% after twenty; all values in the second table below);
panel (b), the 3-to-6-exchange runs at temperature 0.7 for the three models, replaced for
Qwen3.6-35B by a 20-exchange run at 0.7 so that both lines cover the same exchanges; the three
marker shapes. The lower rates of the other two models are no longer visible in any clean figure:
Qwen3.6-35B writes about three times as many tokens per turn as Qwen3.8-27B and differs most often.

Round 3 added: a new inference-only run, 300 ordinary 20-exchange conversations of Qwen3.6-35B at
temperature 0.7 (the temperature-1.0 run's generator and settings: `experiments/e0b_thinking.py
convs --model Qwen/Qwen3.6-35B-A3B --tag long_t07 --mixes ordinary --temps 0.7 --exchanges 20 20
--n 300 --max-tokens 2500`; 6,173 requests, 59.5 million prompt tokens and 6.2 million sampled
tokens, 365 s; 300 kept, none rejected, 173 capped turns re-sampled, 121 of 300 conversations
differing). Its first six exchanges agree with the earlier 3-to-6-exchange runs at 0.7 (3.0
against 2.7% after one exchange, 16.0 against 15.5% after six; second table).

Values: temperature 1.0 from `e0b_thinking/convs_light.jsonl.gz` (`mix` = ordinary, `set` = long)
with `curve` of `w_q2.py`; the seven points per model printed in the 20-exchange check of
`e0b_thinking/tables.md` are asserted equal. Temperature 0.7 from
`e0b_thinking/convs_light_long_t07.jsonl.gz` (one line per conversation with its divergent turns,
written by `blog_fig04.py --extract` from the raw records
`data/natural_convs_think_long_t07_Qwen3.6-35B-A3B.jsonl`, which like the other raw conversation
files are not in git (the committed copy without per-token log-probabilities is
`data/natural_convs_think_long_t07_Qwen3.6-35B-A3B.slim.jsonl.gz`); run log `e0b_thinking/log_convs_long_t07_Qwen3.6-35B-A3B.txt`, re-sampled
turns `e0b_thinking/capped_turns_long_t07_Qwen3.6-35B-A3B.jsonl`). Share in %, with the 95% Wilson
interval; n = 300 conversations at every point.

Drawn: Qwen3.6-35B

| exchanges | Temperature 1.0 | Temperature 0.7 |
|---|---|---|
| 1 | 10.0 [7.1, 13.9] | 3.0 [1.6, 5.6] |
| 2 | 16.3 [12.6, 20.9] | 5.7 [3.6, 8.9] |
| 3 | 21.7 [17.4, 26.7] | 7.7 [5.2, 11.2] |
| 4 | 25.3 [20.7, 30.5] | 9.3 [6.5, 13.2] |
| 5 | 29.0 [24.2, 34.4] | 13.3 [9.9, 17.6] |
| 6 | 34.3 [29.2, 39.9] | 16.0 [12.3, 20.6] |
| 7 | 39.3 [34.0, 45.0] | 18.3 [14.4, 23.1] |
| 8 | 43.3 [37.8, 49.0] | 20.3 [16.2, 25.2] |
| 9 | 47.0 [41.4, 52.7] | 23.7 [19.2, 28.8] |
| 10 | 50.7 [45.0, 56.3] | 26.7 [22.0, 31.9] |
| 11 | 52.7 [47.0, 58.2] | 28.3 [23.5, 33.7] |
| 12 | 58.3 [52.7, 63.8] | 30.0 [25.1, 35.4] |
| 13 | 62.3 [56.7, 67.6] | 31.3 [26.3, 36.8] |
| 14 | 64.0 [58.4, 69.2] | 32.0 [27.0, 37.5] |
| 15 | 65.7 [60.1, 70.8] | 32.3 [27.3, 37.8] |
| 16 | 67.3 [61.8, 72.4] | 34.7 [29.5, 40.2] |
| 17 | 69.7 [64.2, 74.6] | 36.0 [30.8, 41.6] |
| 18 | 71.3 [66.0, 76.2] | 37.0 [31.7, 42.6] |
| 19 | 73.7 [68.4, 78.3] | 38.3 [33.0, 43.9] |
| 20 | 75.7 [70.5, 80.2] | 40.3 [34.9, 46.0] |

Not drawn (n = 300 for Qwen3.8-27B, 299 for Qwen3.5-397B at every point)

| exchanges | Qwen3.8-27B, 1.0 | Qwen3.5-397B, 1.0 | Qwen3.6-35B, 0.7, 3-to-6-exchange runs |
|---|---|---|---|
| 1 | 3.0 [1.6, 5.6] | 2.0 [0.9, 4.3] | 2.7 [2.0, 3.8] (n = 1250) |
| 2 | 5.0 [3.1, 8.1] | 3.7 [2.1, 6.5] | 5.8 [4.7, 7.3] (n = 1250) |
| 3 | 6.3 [4.1, 9.7] | 6.4 [4.1, 9.7] | 8.7 [7.3, 10.4] (n = 1250) |
| 4 | 10.3 [7.4, 14.3] | 7.7 [5.2, 11.3] | 11.3 [9.5, 13.5] (n = 926) |
| 5 | 12.3 [9.1, 16.5] | 10.4 [7.4, 14.3] | 12.4 [10.0, 15.2] (n = 614) |
| 6 | 13.3 [9.9, 17.6] | 11.7 [8.5, 15.8] | 15.5 [11.8, 20.1] (n = 291) |
| 7 | 14.7 [11.1, 19.1] | 12.7 [9.4, 17.0] |  |
| 8 | 16.0 [12.3, 20.6] | 14.4 [10.9, 18.8] |  |
| 9 | 16.3 [12.6, 20.9] | 16.1 [12.3, 20.6] |  |
| 10 | 18.0 [14.1, 22.7] | 16.1 [12.3, 20.6] |  |
| 11 | 20.3 [16.2, 25.2] | 17.4 [13.5, 22.1] |  |
| 12 | 21.3 [17.1, 26.3] | 18.7 [14.7, 23.5] |  |
| 13 | 22.7 [18.3, 27.7] | 20.4 [16.2, 25.3] |  |
| 14 | 23.7 [19.2, 28.8] | 21.1 [16.8, 26.0] |  |
| 15 | 25.0 [20.4, 30.2] | 22.4 [18.0, 27.5] |  |
| 16 | 26.3 [21.7, 31.6] | 24.1 [19.6, 29.2] |  |
| 17 | 27.7 [22.9, 33.0] | 24.4 [19.9, 29.6] |  |
| 18 | 29.7 [24.8, 35.1] | 24.7 [20.2, 29.9] |  |
| 19 | 31.0 [26.0, 36.4] | 25.8 [21.1, 31.0] |  |
| 20 | 32.7 [27.6, 38.2] | 25.8 [21.1, 31.0] |  |

## fig05_untrained

`figures/blog/fig05_untrained.png` (old: `figures/w_q3_zeroshot.png`). Width `bs.W2`.

Title: Replay detection by untrained models

Legend: Plain question (grey circle) · Mechanism explained (orange circle) · Chance (dashed grey
line) · Tokenizer check (solid black line).

1. Key point: asked "is this a replay?", no untrained model can tell.
2. Form: "no model can" is a claim across models, so model is the category axis (rows), with the
   same measure for each; two estimates per model, AUROC on x with 0, a break, then 0.4 to 1.0.
3. Cut: the log-odds panel, the placebo marks, the after-reasoning panel, n labels and daggers;
   round 2 also cut the on-plot names of the two markers and of the two lines.
4. Look: colour alone tells the two prompts apart (grey for the plain question, orange, an
   `EXTRA` colour, for the mechanism explained), circles only; the visible range starts at 0.4,
   not at chance, because half of the twelve values lie just below 0.5 (lowest interval bound
   0.471), so every estimate and interval sits clear of the break marks.
5. Text: six model names, "AUROC", a four-entry legend in the empty right half.

**Caption.** Detection AUROC of six untrained models asked whether the conversation in their
context was a replay. Each conversation with a natural quirk (460 to 807 per model) was shown once
with the live token ids and once re-tokenized, and the answer, read from the next-token logits and
pooled over ten wordings, was scored as a detector of the replay. Grey circles are the plain
question, orange circles the question with the tokenization mechanism explained first; bars are 95%
bootstrap intervals over conversations; the dashed line is chance, the solid line a tokenizer
check, and the axis is broken between 0 and 0.4. All twelve values lay between 0.49 and 0.51, and
the clearest departure from chance (Qwen3.8-27B, 0.51) was about the size of a placebo effect in
the opposite direction (one token split in a user turn, 0.49): no untrained model could tell, and
larger models did no better.

Cut from the old figure (all still in `figures/w_q3_zeroshot.png`): panel a (shift in the
log-odds of answering "replay", with the placebo of a one-token split in a user turn); panel c
(the same question after reasoning, against a same-ids noise floor); n under each model name; the
daggers for the three models that are not served deterministically (Qwen3.5-397B, Nemotron-550B,
DeepSeek-V4.1), whose nulls are looser. Placebo AUROC for Qwen3.8-27B: 0.487 (plain question) and
0.489 (mechanism explained), `e1_zeroshot/stats.json: user1|Qwen3.8-27B|<prompt>.auroc`.

Round 3 cut: the filled/open coding of the two prompts (now two colours, one marker shape).
Nothing else changed: the six models were already the axis. The placebo was considered as a second
pair of markers in round 2 and left out (twelve more points that cannot be told from chance at this
scale).

Values: `e1_zeroshot/stats.json`, keys `natural|<model>|naive` and `natural|<model>|informed`,
field `auroc` (value, `ci`, `n`); each is asserted to be the value printed in section 1 of
`e1_zeroshot/tables.md`. n = conversations with a natural quirk.

| model | plain question | mechanism explained | n |
|---|---|---|---|
| Qwen3.8-27B | 0.507 [0.503, 0.512] | 0.512 [0.506, 0.518] | 793 |
| Qwen3.6-35B | 0.499 [0.491, 0.508] | 0.496 [0.484, 0.507] | 807 |
| Qwen3.5-397B | 0.508 [0.500, 0.515] | 0.496 [0.485, 0.508] | 714 |
| Nemotron-550B | 0.501 [0.492, 0.509] | 0.503 [0.489, 0.518] | 460 |
| DeepSeek-V4.1 | 0.508 [0.491, 0.526] | 0.512 [0.488, 0.538] | 620 |
| GLM-5.3 | 0.492 [0.480, 0.504] | 0.497 [0.471, 0.523] | 774 |

## fig06_inside

`figures/blog/fig06_inside.png` (old: `figures/w_q4_internal_signal.png`). Width `bs.W2`.

Title: Linear probe for live vs. replayed context

Legend: Natural quirk (blue, heavier line) · One token per character (purple) · One random split
(orange) · Re-cut user word (grey) · Chance (dashed grey line). Circles throughout.

1. Key point: inside the model the live-or-replay signal is weak at the quirk and gone by the
   question, while other tokenization changes stay readable.
2. Form: line chart, probe AUROC against distance after the differing token, and a separate
   narrow strip on the same y axis for the position of the question, which is not a distance:
   points only, nothing connecting them to the lines. AUROC axis with 0, a break, then 0.5 to 1.0.
3. Cut: layer bands, end-of-turn points and the whole likelihood panel; round 2 also cut the
   line labels at the left ends and the two printed values; round 3 cut the second model.
4. Look: one model (Qwen3.6-35B); colour alone identifies the four contrasts, one marker shape;
   the natural quirk in the fixed blue of internal signals, heavier; two other changes in `EXTRA`
   colours, thinner; the user-turn change in grey because it is a control; in the strip the four
   points sit side by side in legend order.
5. Text: two axis labels, "Question", a five-entry legend below the panels.

**Caption.** AUROC of a linear probe on the residual stream of Qwen3.6-35B (layer 20 of 40) that
saw one context and had to say which of two tokenizations of the same text it was: at 0 to 128
tokens after the last differing token (lines) and, in the separate strip, at the position of the
question. The heavier blue line is the natural quirk, live ids against their re-tokenization. The
thinner lines are three other changes against the canonical text: the same span cut one token per
character (purple), one random split of the same span (orange) and, as a control, a re-cut word in
the preceding user turn (grey). Bars are 95% bootstrap intervals over test conversations (1,059
for the natural quirk, 335 of them at 128 tokens); the dashed line is chance and the axis is
broken between 0 and 0.5. The question lay on the order of a hundred tokens after the quirk, yet
every contrast read higher there than at 64 or 128 tokens: the position the answer is read from
holds more than an ordinary token at the same distance. The natural quirk read 0.72 at the token
itself, 0.50 eight tokens later and 0.53 at the question, while the other changes still read 0.55
to 0.67 there: tokenization information reached the question, the live-or-replay signal barely
did.

Cut from the old figure (all still in `figures/w_q4_internal_signal.png`): the band and bars for
the range over layers; the end-of-turn position; panel b (the model's own token probabilities: at
most AUROC 0.70 on pairs that differ, 0.52-0.53 on a realistic mix).

Round 3 cut (one model per figure): Qwen3.8-27B, which the round-2 figure used for all four
lines, with Qwen3.6-35B as an open-marker twin of the natural quirk only. All four contrasts exist
for Qwen3.6-35B in the same records, so the figure is now that model alone and no experiment was
needed. Qwen3.8-27B, layer 32 of 64, n test 959 (not drawn): natural quirk 0.70 [0.68, 0.72] at
the token, 0.52 [0.51, 0.52] at 8 tokens, 0.52 [0.52, 0.53] at the question; at the question one
token per character 0.76, one random split 0.60, re-cut user word 0.71. Also cut: the marker
shapes (diamond, square, triangle) and the dashed second-model line. Two natural-quirk estimates
are a hair under chance (0.499 at 32 tokens, 0.498 at 64, intervals reaching 0.5); the axis break
was kept because every interval reaches chance.

Values: `e5_probes/probes_Qwen3.6-35B-A3B_bf16.jsonl.gz`, layer 20, rows with `probe` = lr and
`train` = `test` = the series (`natural`, `char`, `split`, `placebo`); `auroc` with `auroc_lo`,
`auroc_hi`. The natural values at 0 tokens and at the question are asserted against section 8 of
`e5_probes/SUMMARY.md` (0.72 [0.70, 0.74] and 0.53 [0.51, 0.54]); the Qwen3.8-27B values are still
loaded and asserted against the same file. The median distance from the quirk to the question, 111
tokens (5th to 95th percentile 29 to 247), is reported in `e5_probes/SUMMARY.md` for the Qwen3.8-27B
set and was not recomputed for Qwen3.6-35B, hence "on the order of a hundred" in the caption. On the
question against the same distance, `e5_probes/SUMMARY.md` (end of section 8): "In both models the
end-of-turn token and the answer position hold more than ordinary tokens at the same distance", a
paired measure; the single-context values plotted here show the same gap (re-cut user word: 0.54 at
64 tokens, 0.52 at 128, 0.65 at the question).

| position | Natural quirk | One token per character | One random split | Re-cut user word | n test (natural) |
|---|---|---|---|---|---|
| 0 | 0.721 [0.703, 0.740] | 1.000 [0.999, 1.000] | 0.895 [0.883, 0.906] | 0.973 [0.966, 0.979] | 1059 |
| 1 | 0.616 [0.599, 0.633] | 0.979 [0.974, 0.984] | 0.790 [0.778, 0.804] | 0.891 [0.878, 0.903] | 1059 |
| 2 | 0.583 [0.570, 0.596] | 0.893 [0.880, 0.906] | 0.679 [0.667, 0.692] | 0.826 [0.811, 0.839] | 1059 |
| 4 | 0.542 [0.531, 0.553] | 0.785 [0.770, 0.801] | 0.594 [0.583, 0.606] | 0.743 [0.728, 0.759] | 915 |
| 8 | 0.504 [0.499, 0.509] | 0.609 [0.599, 0.621] | 0.522 [0.516, 0.528] | 0.725 [0.709, 0.741] | 848 |
| 16 | 0.505 [0.500, 0.509] | 0.544 [0.538, 0.551] | 0.504 [0.499, 0.509] | 0.677 [0.664, 0.691] | 842 |
| 32 | 0.499 [0.495, 0.504] | 0.550 [0.542, 0.558] | 0.508 [0.502, 0.514] | 0.612 [0.600, 0.624] | 836 |
| 64 | 0.498 [0.494, 0.501] | 0.507 [0.501, 0.513] | 0.505 [0.501, 0.510] | 0.536 [0.529, 0.543] | 644 |
| 128 | 0.502 [0.495, 0.508] | 0.507 [0.500, 0.514] | 0.500 [0.493, 0.507] | 0.521 [0.514, 0.528] | 335 |
| question | 0.529 [0.514, 0.543] | 0.672 [0.659, 0.686] | 0.546 [0.531, 0.558] | 0.651 [0.638, 0.664] | 1059 |

n test at 0 tokens: 1,059 (Natural quirk), 1,055 (One token per character), 1,002 (One random split), 1,059 (Re-cut user word); n train (natural) 2,938.
