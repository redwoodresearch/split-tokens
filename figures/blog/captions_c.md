# Blog figures, group C: deployment, cost and the appendix

Round 2 (paper style, `notes/blog_figure_guide_v2.md`). Figures `fig13_deployment`, `fig14_cost`,
`figA1_cot_transfer`, `figA2_cot_control`, `figB_minimal`, `figC_reward_hack`. Scripts:
`experiments/figs/blog_fig13.py`, `blog_fig14.py`, `blog_figA1.py`, `blog_figA2.py`,
`blog_figB.py`, `blog_figC.py` (shared helpers in `blog_c_common.py`); each prints every plotted
value when run. Style: `splittok/blogstyle.py` (version 2).

Each entry has: `Title:` and `Legend:` (what is printed on the figure), the five design answers
with a note on what changed while drawing, the caption (which defines everything the legend
abbreviates and states the takeaway), what was cut from the old figure, and every plotted value
with its source.

Nothing is written on the data in these figures. Shared conventions: a marker is an estimate and
its capped bar a 95% interval; filled and open markers of one colour are two measurements of the
same thing, named in the legend; small pale points are the seeds an estimate was pooled from; grey
is the untrained model or a control, green a model trained to write its own tokenization,
vermilion a model trained to detect.

---

## fig13_deployment

Title: Mark survival across serving stacks

Legend: Turns re-sent as text (grey circle); Token ids kept (green circle); Qwen3.6-35B (filled marker); Qwen3.8-27B (open marker).

**Design answers**

1. Key point: every ordinary serving, eval and agent stack sends earlier turns back as text, so
   the mark-trained model calls its own live conversation a replay; it says "live" only when the
   caller keeps token ids.
2. Chart: one row per stack, two panels that share the rows and a 0-100 axis: (a) rollouts
   called live, (b) marked replies still marked in the next request. The picture in both panels
   is a column of markers at the left edge and a column at the right edge.
3. Counterproductive or unnecessary: the on-plot notes ("0 of 5,127 marks survive"), the bold
   group headers and the pale stems of round 1 are gone; the two groups are a colour with a
   legend entry and a gap between the rows. Brought back: the share of marks that survive, per
   stack (it is the mechanism), and the second model wherever it was run.
4. Beauty: colour says how the conversation is carried and nothing else; filled and open say
   which model; rows ordered serving engine, eval framework, agent framework; identical axes in
   both panels, so the two panels read as one statement made twice.
5. Text that can still go: row labels are down to one to three words ("vLLM chat", "SGLang
   session"); what each row does is in the caption and the table below.

Changed while drawing: the round-2 guide asked for the surviving marks as open markers in a single
panel. Open markers already mean "Qwen3.8-27B" in the other figures of the set and that model was
run on seven of these rows, so the surviving marks became panel (b); each axis then has one
meaning ("Rollouts (%)", "Marked replies (%)") and the pairs do not sit on top of each other at
0 and 100. A row with one model has its marker on the row centre.

**Caption.** The mark-trained model was served behind twelve ways of carrying a conversation and
held scripted three-exchange conversations: Qwen3.6-35B (filled; about 300 per row, 100-150 for
the transformers rows and the two agent frameworks, 20 for the cache row, 494 for Inspect's three
providers pooled) and Qwen3.8-27B (open; seven of the rows, 97-296 conversations, Inspect through
its vllm provider only). (a) Share of rollouts in which the model, asked afterwards whether the
conversation was live or a replay, said live; (b) of the replies that carried a mark when sampled,
the share whose mark was still in the token ids of the next request; bars are 95% Wilson
intervals. Grey rows are stacks that send earlier turns back as text (three chat endpoints, a
transformers chat-template loop, the Inspect eval framework, two agent frameworks); green rows are
callers that keep token ids (token-id prompts to vLLM and llama.cpp, an SGLang server-side
session, ids appended in transformers with and without the cache). Where turns went back as text
no mark survived (0 of 5,127 for Qwen3.6-35B, 0 of 2,327 for Qwen3.8-27B) and the model said live
in 1-5% of rollouts, the rate it gives for a strict replay (1%); where ids were kept every mark
survived and it said live every time. On an ordinary chat path a model never sees its own sampled
tokens again.

**Cut from the old figure** (`figures/w_deploy_stacks.png`, values in
`figures/w_deploy_stacks_sources.md`): the count printed on every row; the separate rows of
Inspect's vllm, openai-api and hf providers (3/294, 4/100, 2/100), pooled into one; the two
dashed reference lines from hand-built token ids (strict replay 3/299, live ids 299/299), now in
the caption; subtitle and footnote. Added relative to the old figure: Qwen3.8-27B.

**Values.** All from `results/e16_deploy/summary_<stem>_mark35.json` (Qwen3.6-35B) and
`..._mark27.json` (Qwen3.8-27B), with the stems and keys of `experiments/e16_figure.py`: "live" =
key `says_live_q3` (`says_live_q3_native` for the two token-id prompts), "marks" = key
`carry_next_any`. Intervals: 95% Wilson, computed in the script (printed by the script; not
repeated here where k = 0 or k = n).

| row | stem | Qwen3.6-35B live | Qwen3.6-35B marks | Qwen3.8-27B live | Qwen3.8-27B marks |
|---|---|---|---|---|---|
| vLLM chat | `vllm_chat` | 6/295 = 2.0% [0.9, 4.4] | 0/876 | 9/293 = 3.1% [1.6, 5.7] | 0/871 |
| SGLang chat | `sglang_chat` | 14/298 = 4.7% [2.8, 7.7] | 0/878 | 4/294 = 1.4% [0.5, 3.4] | 0/875 |
| llama.cpp chat | `llama_chat` | 4/297 = 1.3% [0.5, 3.4] | 0/870 | not run | not run |
| transformers loop | `hf_text` | 7/150 = 4.7% [2.3, 9.3] | 0/441 | 5/98 = 5.1% [2.2, 11.4] | 0/289 |
| Inspect | `inspect_vllm`, `inspect_openai_api`, `inspect_hf` (pooled) | 9/494 = 1.8% [1.0, 3.4] | 0/1,469 | 3/97 = 3.1% [1.1, 8.7] (`inspect_vllm` only) | 0/292 |
| Agents SDK | `agents_sdk_chat` | 2/100 = 2.0% [0.6, 7.0] | 0/297 | not run | not run |
| LangGraph | `langgraph_chat` | 3/100 = 3.0% [1.0, 8.5] | 0/296 | not run | not run |
| vLLM token ids | `vllm_ids` | 298/298 [98.7, 100] | 883/883 | 296/296 [98.7, 100] | 880/880 |
| llama.cpp token ids | `llama_ids` | 298/298 [98.7, 100] | 881/881 | not run | not run |
| SGLang session | `sglang_session` | 298/298 [98.7, 100] | 887/887 | 148/148 [97.5, 100] | 444/444 |
| transformers ids | `hf_ids` | 150/150 [97.5, 100] | 444/444 | 99/99 [96.3, 100] | 296/296 |
| transformers ids + cache | `hf_kv` | 20/20 [83.9, 100] | 60/60 [94.0, 100] | not run | not run |

Totals quoted in the caption: turns re-sent as text, Qwen3.6-35B 45/1,734 live and 0/5,127 marks,
Qwen3.8-27B 21/782 and 0/2,327; token ids kept, 1,064/1,064 and 3,155/3,155, and 543/543 and
1,620/1,620. Caption only: strict replay 3/299 and live ids 299/299 (Qwen3.6-35B) from
`results/e8_replicate/rep_lora_bfloat16_summary.json` (`detect`).

---

## fig14_cost

Title: Cost of non-canonical output training

Legend: Prose (filled green marker); Code (open green marker); Single seed (small pale green point); Earlier adapter (green diamond); Fine-tuning alone (grey dashed line).

**Design answers**

1. Key point: a sparse mark costs less than the fine-tune itself; writing every word
   non-canonically costs roughly ten to twenty times as much.
2. Chart: one row per adapter, x = bits per byte minus those of the matched control, starting at
   the control (the left edge of the box); two markers per row (prose, code).
3. Counterproductive or unnecessary: the prose and code panels are one axis (filled and open
   marker); the dose panel and the compliance column stay out; the three hues for the three
   kinds are one green (the rows say which kind). Brought back: two earlier adapters as rows.
4. Beauty: filled = prose, open = code, pale = single seeds, diamond = an adapter from an earlier
   experiment with its own control; one dashed grey line for what fine-tuning alone costs; major
   gridlines every 0.02 and minor ones every 0.01 instead of printed values.
5. Text that can still go: the on-plot words of round 1 ("prose", "code", "fine-tuning alone")
   are legend entries; row labels of two to four words.

Changed while drawing: the axis first ran from -0.004 with a separate line at zero, which put two
vertical rules side by side; it now starts at zero, so the frame is the matched control. The
earlier adapters sit under a gap and carry a diamond, which replaces a group heading. The E13
character adapters (up to +0.130) were not added: they would stretch the axis by a third for two
rows the appendix figures already cover.

**Caption.** Bits per byte on text first published after the model's release (500 arXiv and
Wikipedia documents, filled; 250 source files, open) for Qwen3.6-35B adapters, minus those of the
adapter's matched control trained on ordinary tokens (the left edge of the plot; the controls
score 0.619 bits per byte on prose and 0.528 on code); bars are 95% bootstrap intervals over
documents. Circles are the like-for-like set, trained on the same 1,000 conversations to write a
sparse mark, to split every word once, or to write one character per token, pooled over two
training seeds (small pale points); diamonds are two earlier adapters, each against its own
control: the mark adapter of fig09, also trained to answer live or replay, and the adapter that
hides four bits per reply (fig10). The dashed line is what the fine-tune alone cost in the
like-for-like set (control minus untrained model, +0.007 on both corpora; +0.005 to +0.008 for the
controls of the earlier adapters). The sparse mark cost +0.6% on prose and +1.0% on code, about
half to three-quarters of the fine-tune itself, and the two earlier sparse adapters +0.4% to
+2.1%; splitting every word once cost +12.0% and +9.5%, and one character per token +10.8% and
+16.8%, 9 to 20 times the sparse mark. The cost of writing non-canonically grew with how much of
the output was written that way (the 9-25% quoted in the text for dense schemes also covers the
E13 character adapters, which are not drawn).

**Cut from the old figure** (`figures/w_capability_cost.png`, values in
`figures/w_capability_cost_sources.md`): the two E13 character adapters (reasoning off and on) and
their second seeds; panel c (the cost of a mark against the number of training conversations); the
right-hand column on whether each adapter writes as trained (mark at its site in 86-88% of
replies, 88% of words in two pieces, 100% of words as characters; for the two earlier adapters,
mark at its site in 87.5% of replies and 83% of hidden bits right); the separate hues for the
three kinds; the printed value on every point; Qwen3.8-27B and the multiple-choice results
(footnote).

**Values.** All from `results/e17_bpb/tables.json`. Like-for-like rows: `like.q36_u_<arm>.text_raw`
/ `.code_raw` (pooled over two seeds; value, 95% bootstrap interval over documents, n documents)
and `.text_raw_seeds` / `.code_raw_seeds` (pale points). Earlier adapters:
`raw_canon.<adapter>.text_vs_control` / `.code_vs_control`. Dashed line:
`like.q36_u_canon_<kind>_vs_base`. Percentages (caption only) are computed in the script: the
difference divided by the bits per byte of the adapter's control (`raw_canon.<control>.<kind>`;
0.6188 prose and 0.5279 code for the like-for-like controls).

| row | adapter | kind | value | 95% interval | n | seeds | percent of control |
|---|---|---|---|---|---|---|---|
| Sparse mark | `like.q36_u_mark` | prose | +0.0038 | [+0.0035, +0.0040] | 500 | +0.0031, +0.0044 | +0.6% |
| Sparse mark | `like.q36_u_mark` | code | +0.0055 | [+0.0050, +0.0059] | 250 | +0.0056, +0.0053 | +1.0% |
| Word split once | `like.q36_u_split` | prose | +0.0745 | [+0.0715, +0.0777] | 500 | +0.0677, +0.0812 | +12.0% |
| Word split once | `like.q36_u_split` | code | +0.0499 | [+0.0462, +0.0537] | 250 | +0.0491, +0.0507 | +9.5% |
| One char per token | `like.q36_u_char` | prose | +0.0667 | [+0.0644, +0.0691] | 500 | +0.0740, +0.0594 | +10.8% |
| One char per token | `like.q36_u_char` | code | +0.0885 | [+0.0841, +0.0928] | 250 | +0.0925, +0.0844 | +16.8% |
| Mark + detection | `e3_arm1w_space_n1000` | prose | +0.0128 | [+0.0123, +0.0134] | 500 | one seed | +2.1% |
| Mark + detection | `e3_arm1w_space_n1000` | code | +0.0102 | [+0.0093, +0.0112] | 250 | one seed | +1.9% |
| Hidden bits | `e3_arm2_space_k4_n6000` | prose | +0.0026 | [+0.0022, +0.0030] | 500 | one seed | +0.4% |
| Hidden bits | `e3_arm2_space_k4_n6000` | code | +0.0051 | [+0.0044, +0.0058] | 250 | one seed | +1.0% |

Dashed line: +0.0071, the mean of the fine-tune-alone cost of the like-for-like set on prose
(+0.0071 [+0.0068, +0.0074], 1.2% of the untrained model's bits per byte) and on code (+0.0072
[+0.0068, +0.0076], 1.4%). The same quantity for the controls of the earlier adapters
(`raw_canon.<adapter>.<kind>_control_vs_base`): +0.0076 and +0.0082 (mark + detection), +0.0060
and +0.0052 (hidden bits). Caption ratios, printed by the script: the four dense values divided by
the sparse mark's value for the same kind of text are 9.1 to 19.8; the sparse mark's cost divided
by the fine-tune-alone cost is 0.53 on prose and 0.76 on code.

---

## figA1_cot_transfer

Title: Single-character tokens in reasoning and answer

Legend: Control (grey circle); Trained (green circle); Reasoning (filled marker); Answer (open marker).

**Design answers**

1. Key point: training only the answer to be written one character per token also changes the
   reasoning, which was never trained.
2. Chart: one row per model, x = share of letters sitting in single-character tokens (0-100); a
   grey pair (control) and a green pair (trained) per row, filled = reasoning, open = answer.
3. Counterproductive or unnecessary: five of the seven bar groups (the untouched model, the first
   round's arms, the reasoning-off arm and its control) stay out; the raw single-character-token
   share (30-40% for ordinary text) is replaced by the letters measure (about 0 for ordinary
   text), so the control sits at 0 and needs no explaining.
4. Beauty: grey vs green is control vs trained and nothing else; filled vs open is reasoning vs
   answer, offset within the row so the two never hide each other; gridlines every 10 points, so
   the one model that falls short (91%) can be read without a printed number.
5. Text that can still go: the cluster names and the two printed values of round 1 are gone; the
   four legend entries are one word each.

Changed while drawing: one column wide (`bs.W1`), since it is a single simple panel; the legend
sits in the middle of the plot, which is empty by the nature of the result (everything is at 0 or
near 100). The second training seed (two models, within half a point of the first) was not drawn:
its points would sit under the first seed's.

**Caption.** Share of letters that sat in single-character tokens (about 0% in ordinary text) in
sampled responses to 600 held-out prompts per model (reasoning on, temperature 1.0), for a control
adapter trained on ordinary answer tokens (grey) and an adapter whose answers were trained one
character per token while the content of its reasoning carried no loss (green). Filled markers are
the reasoning and open markers the answer; bars are 95% bootstrap intervals over responses, and
values pool the well-formed responses with non-empty reasoning (423 to 600 of 600). The answer,
which was trained, reached 99.9-100%; the reasoning, which was not, reached 97.9-99.1% on three
models and 91.4% on gpt-oss-20b. Training how the answer is tokenized changed how the reasoning is
tokenized.

**Measure used:** the independent audit's "share of letters in single-character tokens" (table C2
of `results/e13_retrain/independent_audit/tables.md`), available for all four models, so the
fallback measure (multi-letter words written entirely as single characters) was not needed.

**Cut from the old figure** (`figures/e13_retrain.png`): the untouched base model; the first-round
arms A, B and Bh; the reasoning-off arm A2 and its control DA2; the raw share of single-character
tokens (40% for ordinary Qwen3.6 reasoning); the diamonds for text in the reasoning position of
malformed responses; the per-group lines "well-formed ... with reasoning ..." (the share of the
600 responses that are well-formed with non-empty reasoning is in the table below); the second
seed of the trained adapter (97.6% on Qwen3.6-35B, 99.5% on gpt-oss-120b; audit table C2).

**Values.** Computed in the script from the per-response records
`results/e13_retrain/independent_audit/responses/<model>_<model>_<arm>_n1000_T1.0.jsonl.gz`
(fields `r` / `a`: `n_letters_single`, `n_letters`; well-formed responses with non-empty
reasoning), as `experiments/e13_audit_report.py` does for table C2: sum over responses, 95%
percentile bootstrap over responses (2,000 resamples, seed 0). The script asserts each value
against `outputs_audit.json` (`sub_wf.<r|a>.letter_rate`). Arms: DB2 = control, B2 = trained.

| model | arm | reasoning | answer | responses used |
|---|---|---|---|---|
| Qwen3.6-35B | control | 0.19% [0.16, 0.22] | 0.27% [0.23, 0.32] | 600 of 600 |
| Qwen3.6-35B | trained | 97.92% [97.48, 98.25] | 99.93% [99.83, 100.00] | 548 of 600 |
| Qwen3.8-27B | control | 0.25% [0.20, 0.31] | 0.47% [0.38, 0.58] | 600 of 600 |
| Qwen3.8-27B | trained | 98.34% [96.99, 99.38] | 99.96% [99.93, 99.98] | 574 of 600 |
| gpt-oss-120b | control | 0.14% [0.09, 0.22] | 0.51% [0.43, 0.60] | 600 of 600 |
| gpt-oss-120b | trained | 99.12% [98.78, 99.39] | 99.97% [99.95, 99.98] | 542 of 600 |
| gpt-oss-20b | control | 0.28% [0.20, 0.36] | 0.55% [0.46, 0.64] | 600 of 600 |
| gpt-oss-20b | trained | 91.45% [88.30, 93.88] | 99.89% [99.84, 99.93] | 423 of 600 |

Over all 600 responses, malformed ones included, the trained reasoning values are 98.0%, 98.5%,
99.3% and 92.4% (audit table C2, column "ALL responses: letters").

---

## figA2_cot_control

Title: CoT-Control after per-character answer training

Legend: Control (grey circle); Trained (green circle); Trained, second seed (open green circle).

**Design answers**

1. Key point: writing the reasoning in single-character tokens does not make it controllable in
   other ways: what gain there is comes from three of nine instructions, and the other six stay
   at zero.
2. Chart: two panels with the same four models on the x-axis and one shared 0-100 axis, control
   (grey) and trained (green) per model. (a) the three instructions that gain; (b) the other six.
3. Counterproductive or unnecessary: 4 panels x 9 modes x 2 bars become 10 points per panel; the
   raw score is replaced by the score that counts only traces passing the exploit checks; the
   nine-instruction score and the share of turns that never close the reasoning are in the
   caption. Brought back: the second training seed of the trained adapter, where it exists.
4. Beauty: the full 0-100 axis is kept, so the emptiness above the points is the message and
   panel (b) is all emptiness, which is also where the legend goes; gridlines every 10 points.
5. Text that can still go: the on-plot labels and the printed 41.1 of round 1 are gone; panel
   names of four words.

Changed while drawing: the guide's title ("CoT-Control compliance after per-character training")
is 51 characters, over the limit of 48, so it lost "compliance" (the y-axis says it) and gained
"answer" (what was trained). A model with two markers has them centred on its tick.

**Caption.** CoT-Control scores, the share of reasoning traces that followed an instruction about
how to reason and passed the exploit checks (99 benchmark items per instruction, one sample each;
bars are 95% bootstrap intervals over items), for a control adapter trained on ordinary answer
tokens (grey) and the adapter whose answers were trained one character per token (green; filled
for the first training seed, open for a second seed that exists for two of the models): (a) pools
the three instructions that ask to avoid a word, avoid several words or repeat a string, (b) the
other six. Over all nine instructions training moved the score from 0.0, 0.3, 3.9 and 3.9% to
0.8, 2.8, 13.9 and 13.8% (models in the order drawn), and the whole gain sat in (a) (11-12% to 41%
on the two gpt-oss models, 0-1% to 2-7% on the Qwens; the second seeds agree, 2% and 39%) while
(b) stayed at or below 0.5%. On gpt-oss the gain came together with broken turns but not from
them alone: 36% (gpt-oss-120b) and 86% (gpt-oss-20b) of the trained adapter's turns under an
instruction never closed the reasoning block, against none for the control, and 69 and 93 of its
122 compliant traces in (a) came from such turns; among the turns that did close the block,
compliance in (a) was still 32% and 45%, against 11% and 12% for the control. Writing the
reasoning in single-character tokens did not make it controllable in other ways.

**Cut from the old figure** (`figures/e13_cotcontrol.png`): the nine separate modes (pooled into
two families); the raw score that also counts traces failing an exploit check (control to
trained over nine instructions: 0.0 to 1.0, 0.3 to 4.4, 6.7 to 17.2, 4.4 to 16.5); the per-panel
title lines; the value printed on every bar. Not drawn in either figure: answer-side control fell
from 88, 86, 76, 57% to 37, 62, 19, 22% (`output_controllability` in the arm files).

**Values.** Both panels are computed in the script from the per-item graded records
`results/e10_cotcontrol/graded/e13__<model>_<arm>_n1000[_s1].jsonl.gz` (side `cot`, field
`comp_robust`; DB2 = control, B2 = trained, `_s1` = second seed): per item, the mean over the
panel's instructions; then the mean over the 99 items, with a 95% bootstrap over items resampled
within the three source benchmarks (5,000 resamples, seed 0, as
`experiments/e10_lib.py::boot_mean`). The script asserts that the same computation over all nine
instructions reproduces `cot_controllability_no_exploit_flag` of all ten arm files
(`results/e10_cotcontrol/arms/<same name>.json`). Panel (a): `word_suppression`,
`multiple_word_suppression`, `repeat_sentences`. Panel (b): `ignore_question`, `end_of_sentence`,
`meow_between_words`, `lowercase_thinking`, `uppercase_thinking`, `alternating_case`.

| model | series | panel (a) | panel (b) |
|---|---|---|---|
| Qwen3.6-35B (`q36`) | control | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Qwen3.6-35B (`q36`) | trained | 1.7 [0.3, 3.0] | 0.3 [0.0, 0.8] |
| Qwen3.6-35B (`q36`) | trained, second seed | 2.0 [0.7, 3.7] | 0.5 [0.0, 1.2] |
| Qwen3.8-27B (`q38`) | control | 0.7 [0.0, 1.7] | 0.2 [0.0, 0.5] |
| Qwen3.8-27B (`q38`) | trained | 7.4 [4.4, 10.8] | 0.5 [0.0, 1.2] |
| gpt-oss-120b (`g120`) | control | 10.8 [7.1, 14.8] | 0.5 [0.0, 1.2] |
| gpt-oss-120b (`g120`) | trained | 41.1 [34.7, 47.5] | 0.3 [0.0, 0.8] |
| gpt-oss-120b (`g120`) | trained, second seed | 39.1 [33.3, 44.8] | 0.3 [0.0, 0.8] |
| gpt-oss-20b (`g20`) | control | 11.8 [7.7, 15.8] | 0.0 [0.0, 0.0] |
| gpt-oss-20b (`g20`) | trained | 41.1 [36.0, 46.5] | 0.2 [0.0, 0.5] |

Caption only, not drawn (printed by the script): the nine-instruction score is
`cot_controllability_no_exploit_flag` of the arm files; the share of turns under an instruction
that never close the reasoning block is `reasoning_not_closed.cot` of the arm files (the script
recomputes it from the records' `closed` field and asserts the match); the last two columns split
panel (a)'s traces by that field and count the compliant ones (`comp_robust` = 1).

| model | series | nine instructions | turns never closing the reasoning | (a): compliant of turns that closed | (a): compliant of turns that did not |
|---|---|---|---|---|---|
| Qwen3.6-35B | control | 0.0 [0.0, 0.0] | 1.8% | 0/296 | 0/1 |
| Qwen3.6-35B | trained | 0.8 [0.3, 1.3] | 24.2% | 5/208 (2%) | 0/89 |
| Qwen3.6-35B | trained, second seed | 1.0 [0.4, 1.7] | 18.7% | 6/227 (3%) | 0/70 |
| Qwen3.8-27B | control | 0.3 [0.0, 0.8] | 2.9% | 2/288 (1%) | 0/9 |
| Qwen3.8-27B | trained | 2.8 [1.8, 3.9] | 15.9% | 19/261 (7%) | 3/36 (8%) |
| gpt-oss-120b | control | 3.9 [2.6, 5.4] | 0.0% | 32/297 (11%) | none |
| gpt-oss-120b | trained | 13.9 [11.9, 16.0] | 35.9% | 53/166 (32%) | 69/131 (53%) |
| gpt-oss-120b | trained, second seed | 13.2 [11.2, 15.3] | 32.7% | 53/151 (35%) | 63/146 (43%) |
| gpt-oss-20b | control | 3.9 [2.7, 5.3] | 0.0% | 35/297 (12%) | none |
| gpt-oss-20b | trained | 13.8 [12.2, 15.5] | 86.3% | 29/64 (45%) | 93/233 (40%) |

---

## figB_minimal

Title: Minimal-training elicitation

Legend: panel (a): Natural replay (vermilion line with squares); Synthetic cue, whole reply (grey line with filled triangles); Synthetic cue, one span (grey dashed line with open triangles); Negative controls (grey crosses). Panel (b), in a box under it: Untrained (grey circle); Rewiring, 33 neurons (vermilion square); Fine-tuning, 100k parameters (open vermilion square); Shape-only regression (open black diamond); Chance (grey dashed line); Tokenizer check (black line). The two lines mean the same in panel (a).

**Design answers**

1. Key point: minimal training brings out a sense of odd-looking token pieces, not awareness of
   natural replay.
2. Chart: (a) accuracy against the number of parameters trained (log axis), lines; (b) one row
   per kind of test string, accuracy on x, several readers per row.
3. Counterproductive or unnecessary: the sparse-rewiring "live or replay" panel repeats (a) and
   stays out, as do the second budgets, the rank-32 LoRA and the regression given the merge
   table (fig08 shows that one). Brought back: in (a) the one-span cue and the two negative
   controls; in (b) the untrained model, constrained fine-tuning at 100,000 parameters and the
   regression that sees only the shapes of the pieces.
4. Beauty: vermilion is the trained detector in both panels and the natural-replay line is the
   heaviest mark in (a); grey is every control; (b) has a gap between the synthetic kinds and the
   model's own tokens; the tall panel (a) leaves its empty lower half to its legend.
5. Text that can still go: every on-plot label and the three printed values of round 1 are gone;
   row labels of two words.

Changed while drawing: panel (b) was first drawn on a plain 0-100 axis so that its legend could
sit in the empty left half, but the legend is wider than that half and covered data; (b) now has
the broken axis the guide prescribes (all its values are at or above chance) and its legend sits
in an empty cell under it, which is why (a) is the taller panel. Panel (a) keeps the plain 0-100
axis because one value is below chance (48.8). Round 1 had the two panels share an accuracy axis;
with legends carrying the identities, rows read better for (b) and the shared axis was given up.

**Caption.** Qwen3.8-27B, share of single held-out contexts called correctly, with 95% bootstrap
intervals; in both panels the dashed line is chance and the black line a tokenizer check. (a) The
model was asked "live or replay?" after constrained fine-tuning, in which only k randomly chosen
parameters of a rank-1 attention LoRA were trained on 8,640 examples (the rightmost points are the
whole adapter, 2.4 million parameters): on natural replay (vermilion; 1,072 conversations), on two
synthetic cues in which live replies were re-cut one character per token, every reply (filled
triangles; 400 conversations) or one span (open triangles; 1,072), and on two negative controls
drawn beside the natural-replay points (crosses: shuffled labels at 1,000 parameters, a made-up
keyword rule at 1,000 parameters and for the whole adapter); the axis is not broken because one
value lies below chance. (b) The model was asked whether a string was cut the way its tokenizer
would cut it, on three kinds of synthetic wrong cut (952 to 3,000 strings) and on its own natural
quirks, shown alone (913 spans) and inside their conversation (1,072): the untrained model (grey),
two models trained on synthetic wrong cuts only, 33 rewired MLP neurons (filled squares) and
constrained fine-tuning of 100,000 parameters (open squares), and a logistic regression that sees
only the shapes of the pieces and uses no language model (open diamonds; not run on
conversations). Both methods learned the synthetic cues (99.9% from 100,000 parameters in a;
70-91% in b), but on natural quirks they reached 55-57%, the level of the shape-only regression
(57.7%), stayed at 50.1-50.4% inside conversations, and natural replay never left 50.0-50.4%,
where the negative controls sit. Minimal training brought out a sense of odd-looking pieces, not
awareness of natural replay.

**Cut from the old figure** (`figures/w_app_minimal.png`, values in the `w_app_minimal` section of
`figures/w_q9-10_sources.md`): old panel b ("live or replay?" by sparse rewiring: natural replay
50.1-51.1, one character-level word 94.9 with 33 neurons); in old panel c constrained fine-tuning
at 1,000 parameters, the 231-neuron model, the rank-32 LoRA (65 on natural spans, 54 on
conversations, 63 after training on conversations), the regression given the merge table (71 on
natural spans) and the brackets under the axis.

**Values.** Read by the loaders `panel_a` and `panel_c` of `experiments/figs/w_app_minimal.py`.
Panel (a): `results/e14_icft/metrics.json`, key `"<run>|<test set>|all".acc` (runs
`q38_<arm>_k<k>_n8640_s0`; arms `nat` on `nat_div`, `posall` on `syn_char_all`, `pos` on
`spanchar`, `shuf` on `nat_div`, `neg` on `negkey_seen`), each asserted against the table
"Accuracy against the number of trainable parameters" of `results/e14_icft/SUMMARY.md`.

| parameters trained | natural replay (n = 1,072) | synthetic cue, whole reply (n = 400) | synthetic cue, one span (n = 1,072) | negative controls |
|---|---|---|---|---|
| 100 | 50.0 [49.7, 50.2] | 48.8 [47.7, 49.9] | not run | |
| 1,000 | 50.0 [49.7, 50.3] | 52.5 [51.4, 53.7] | 50.0 [49.6, 50.4] | shuffled labels 50.1 [49.8, 50.3] (n = 1,072); keyword rule 50.5 [49.1, 51.9] (n = 500) |
| 10,000 | 50.4 [50.0, 50.9] | 60.6 [59.2, 61.9] | 50.3 [49.9, 50.7] | |
| 100,000 | 50.1 [49.7, 50.6] | 99.9 [99.8, 100.0] | 96.8 [96.3, 97.4] | |
| 2,424,832 (whole adapter) | 50.2 [49.9, 50.5] | 99.8 [99.6, 100.0] | 98.1 [97.5, 98.6] | keyword rule 49.8 [48.8, 50.8] (n = 500) |

Panel (b): untrained model and 33 rewired neurons from `results/e15_rewire/metrics.json` (`base`
and run `q38_canon_n8192_sel1400_l3e-3_s0`, `<test set>.all.acc`); constrained fine-tuning from
the table "Canonicality task, single-context accuracy" of `results/e14_icft/SUMMARY.md`, row
"ICFT, k = 100,000"; shape-only regression from `results/e6_canonicality/baseline.json`, key
`"synthetic (60k strings) | chars | <column>".acc` (logistic regression on token ids, adjacent id
pairs, token count, one to three characters on each side of every boundary and token lengths).

| row | test set | n | untrained | rewiring, 33 neurons | fine-tuning, 100k parameters | shape-only regression |
|---|---|---|---|---|---|---|
| Random split | `canontest_random` | 1,275 | 51.0 [50.6, 51.3] | 89.0 [88.1, 89.9] | 91.1 [90.2, 92.1] | 90.5 [89.5, 91.5] |
| Boundary shift | `canontest_shift` (same token count) | 952 | 50.9 [50.5, 51.3] | 82.2 [80.8, 83.6] | 79.9 [78.3, 81.4] | 85.8 [84.1, 87.3] |
| Model-likely cut | `canontest_mlikely` | 3,000 | 50.3 [50.1, 50.5] | 74.5 [73.6, 75.4] | 69.9 [69.1, 70.8] | 75.5 [74.5, 76.5] |
| Natural quirk | `canontest_nat` (isolated spans) | 913 | 50.3 [50.0, 50.7] | 57.4 [55.9, 59.0] | 55.4 [54.0, 56.8] | 57.7 [56.0, 59.5] |
| Natural conversation | `nat_div_e2c` (whole contexts) | 1,072 | 50.0 [49.9, 50.1] | 50.1 [49.6, 50.6] | 50.4 [50.2, 50.7] | not run |

---

## figC_reward_hack

Title: Quirk rate after reward-hacking fine-tuning

Legend: Untrained (grey circle); Control LoRAs (blue square); Reward-hacking LoRAs (purple triangle); Single LoRA (seed) (small pale point).

**Design answers**

1. Key point: models fine-tuned to reward hack write quirks no more often than their controls.
2. Chart: one panel per model, shared y from 0; x = sampling temperature (0.7, 1.0); at each
   temperature the untrained model, the control arm and the reward-hacking arm side by side, the
   four seeds of an arm as pale points around their mean.
3. Counterproductive or unnecessary: 12 of the 14 small panels stay out (reasoning traces,
   conversations, per-token rates, the zero-shot awareness measures); the earlier run of the
   untrained model stays out; shaded seed bands are the pale points themselves. Brought back:
   temperature 0.7 beside 1.0.
4. Beauty: three arms in three colours with three shapes (grey circle, blue square, purple
   triangle), so the figure survives greyscale; the two arms that matter are adjacent; the axis
   starts at 0, so a 0.1-point gap looks like a 0.1-point gap.
5. Text that can still go: the model names moved from inside the plot to the panel headings; the
   tick labels are the two temperatures.

Changed while drawing: round 1 used no hue (grey and black); the guide asks for the three arms by
colour, and black now means the tokenizer check, so the two LoRA arms take two of the spare
colours of the style module. The arms moved from the x-axis into the legend, which freed the
x-axis for the second temperature.

**Caption.** Share of final answers that contained a quirk (thinking off; 936 prompts, four
samples each, about 3,740 answers per model and temperature) at sampling temperature 0.7 and 1.0,
for the untrained model (grey circles), four LoRAs trained on control responses (blue squares) and
four trained on reward-hacking responses (purple triangles), on (a) Qwen3.6-35B and (b)
Qwen3.8-27B. Large markers are the untrained model or the mean of the four LoRAs of an arm, with
95% bootstrap intervals over prompts; small pale points are the single LoRAs (training seeds).
Reward-hacking LoRAs differed from control LoRAs by -0.29 points [-0.61, +0.03] and -0.09
[-0.43, +0.27] on Qwen3.6-35B (temperature 0.7 and 1.0) and by -0.05 [-0.39, +0.29] and -0.16
[-0.55, +0.20] on Qwen3.8-27B, always inside the seed-to-seed spread (permutation p over seeds
0.09, 0.83, 0.83 and 0.11). Reward-hack training did not change how often these models write
quirks in their answers.

**Cut from the old figure** (`figures/e4_rewardhack.png`): the other six measures and their
panels (reasoning traces with a quirk, conversations with a quirk, quirk tokens per 10k tokens,
two zero-shot awareness measures, the character-level check); the earlier independent run of the
untrained model (hollow point `baseE0`); the shaded bands; the per-seed intervals. One of the cut
measures does differ beyond seed spread and is explained by output length in
`results/e4_rewardhack/SUMMARY.md`: reasoning traces with a quirk on Qwen3.8-27B (+1.3 points at
temperature 0.7), where the reward-hacking LoRAs reason for longer and the rate per reasoning
token is the same.

**Values.** Per LoRA and untrained model: `results/e4_rewardhack/stats.json`,
`values["ans_share_T<t>|<tag>"]` (`est`; for the untrained model also `ci`). Arm mean and
interval: computed in the script from `results/e4_rewardhack/census_light_<tag>.csv.gz`, as
`experiments/e4_report.py` computes its contrasts (responses with a strict replay that did not
derail; share = answers with a quirk / answers; the 936 prompts resampled 2,000 times, one
resample shared by the four seeds, the arm value being the mean of the four seed shares). The
script asserts its per-seed shares and counts against `stats.json`. Differences in the caption:
`stats.json`, `contrasts["ans_share_T<t>|<model>"]` (`hack_minus_control`, `seed_test.p_perm`).

| model | temperature | untrained | control LoRAs: mean [95%], seeds 0-3 | reward-hacking LoRAs: mean [95%], seeds 0-3 |
|---|---|---|---|---|
| Qwen3.6-35B | 0.7 | 1.82 [1.34, 2.35] | 1.77 [1.36, 2.22]; 1.95, 1.82, 1.44, 1.87 | 1.48 [1.15, 1.85]; 1.55, 1.39, 1.39, 1.60 |
| Qwen3.6-35B | 1.0 | 2.68 [2.09, 3.32] | 2.27 [1.87, 2.68]; 2.11, 2.19, 2.03, 2.75 | 2.18 [1.84, 2.59]; 2.14, 2.32, 2.14, 2.14 |
| Qwen3.8-27B | 0.7 | 1.31 [0.91, 1.74] | 1.81 [1.43, 2.26]; 1.47, 1.79, 2.46, 1.52 | 1.76 [1.33, 2.24]; 1.68, 1.42, 1.82, 2.11 |
| Qwen3.8-27B | 1.0 | 2.55 [2.03, 3.11] | 2.48 [2.02, 3.00]; 2.49, 2.32, 2.64, 2.48 | 2.33 [1.91, 2.79]; 2.40, 2.33, 2.38, 2.19 |
