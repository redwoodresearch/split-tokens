# Blog figures, group C: deployment, cost and the appendix

Round 3 (paper style, `notes/blog_figure_guide_v2.md` with the rules of
`notes/blog_figure_guide_v3.md`: one model per figure, colour alone names a series, one marker
shape, short legends). Figures `fig13_deployment`, `fig14_cost`, `figA1_cot_transfer`,
`figA2_cot_control`, `figB_minimal`, `figC_reward_hack`. Scripts:
`experiments/figs/blog_fig13.py`, `blog_fig14.py`, `blog_figA1.py`, `blog_figA2.py`,
`blog_figB.py`, `blog_figC.py` (shared helpers in `blog_c_common.py`); each prints every plotted
value when run, and the values of what was cut. Style: `splittok/blogstyle.py`.

Each entry has: `Title:` and `Legend:` (what is printed on the figure), the design answers, the
caption (which describes exactly what is drawn and states the takeaway), what was cut from the
old figure (round 3 cuts first, then the earlier ones), and every plotted value with its source;
values of cut series stay in the tables, marked "not drawn".

Nothing is written on the data in these figures. Shared conventions: every marker is a circle; a
marker is an estimate and its capped bar a 95% interval; colour alone says which series a marker
belongs to; grey is the untrained model or a control, green a model trained to write its own
tokenization, vermilion a model trained to detect.

---

## fig13_deployment

Title: Watermark survival across serving stacks

Legend: Text (default) (grey circle); Token ids (green circle).

**Design answers**

1. Key point: every ordinary serving, eval and agent stack sends earlier turns back as text, so
   the watermark-trained model calls its own live conversation a replay; it says "live" only when the
   caller keeps token ids.
2. Chart: one row per stack, two panels that share the rows and a 0-100 axis: (a) rollouts
   called live, (b) watermarked replies still watermarked in the next request. The picture in both panels
   is a column of markers at the left edge and a column at the right edge.
3. Counterproductive or unnecessary: a second model as open markers on seven of the twelve rows
   (round 3); on-plot notes, bold group headers and pale stems (round 1).
4. Beauty: one model, one marker per row; colour says how the conversation is carried and nothing
   else; rows ordered serving engine, eval framework, agent framework; identical axes in both
   panels, so the two panels read as one statement made twice.
5. Text that can still go: row labels are down to one to three words ("vLLM chat", "SGLang
   session"); what each row does is in the caption and the table below.

Model: Qwen3.6-35B, the default model and the only one run on all twelve rows.

**Caption.** Qwen3.6-35B trained to write a token watermark was served behind twelve ways of carrying a conversation
and held scripted three-exchange conversations (about 300 per row, 100-150 for the transformers
rows and the two agent frameworks, 20 for the cache row, 494 for Inspect's three providers
pooled). (a) Share of rollouts in which the model, asked afterwards whether the conversation was
live or a replay, said live; (b) of the replies that carried a watermark when sampled, the share whose
watermark was still in the token ids of the next request; bars are 95% Wilson intervals. Grey rows are
stacks that send earlier turns back as text (three chat endpoints, a transformers chat-template
loop, the Inspect eval framework, two agent frameworks); green rows are callers that keep token
ids (token-id prompts to vLLM and llama.cpp, an SGLang server-side session, ids appended in
transformers with and without the cache). Where turns went back as text no watermark survived (0 of
5,127) and the model said live in 1-5% of rollouts, the rate it gives for a strict replay (1%);
where ids were kept every watermark survived (3,155 of 3,155) and it said live every time (1,064 of
1,064). On an ordinary chat path a model never sees its own sampled tokens again.

**Cut from the old figure** Round 3: Qwen3.8-27B (open markers on seven rows: 21/782 rollouts
called live and 0/2,327 watermarks surviving where turns went back as text, 543/543 and 1,620/1,620
where ids were kept; per row in the table below) and with it the two legend entries "Qwen3.6-35B
(filled)" and "Qwen3.8-27B (open)". Earlier (`figures/w_deploy_stacks.png`, values in
`figures/w_deploy_stacks_sources.md`): the count printed on every row; the separate rows of
Inspect's vllm, openai-api and hf providers (3/294, 4/100, 2/100), pooled into one; the two
dashed reference lines from hand-built token ids (strict replay 3/299, live ids 299/299), now in
the caption; subtitle and footnote.

**Values.** Drawn: `results/e16_deploy/summary_<stem>_mark35.json` (Qwen3.6-35B), with the stems
and keys of `experiments/e16_figure.py`: "live" = key `says_live_q3` (`says_live_q3_native` for
the two token-id prompts), "watermarks" = key `carry_next_any`. Intervals: 95% Wilson, computed in the
script (printed by the script; not repeated here where k = 0 or k = n). The Qwen3.8-27B columns
(`..._mark27.json`) are not drawn.

| row | stem | Qwen3.6-35B live | Qwen3.6-35B watermarks | Qwen3.8-27B live (not drawn) | Qwen3.8-27B watermarks (not drawn) |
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

Totals quoted in the caption (Qwen3.6-35B): turns re-sent as text, 45/1,734 live and 0/5,127
watermarks; token ids kept, 1,064/1,064 and 3,155/3,155. Caption only: strict replay 3/299 and live ids
299/299 from `results/e8_replicate/rep_lora_bfloat16_summary.json` (`detect`).

---

## fig14_cost

Title: Cost of non-canonical output training

Legend: Prose (green circle); Code (orange circle); Fine-tuning alone (grey dashed line).

**Design answers**

1. Key point: a sparse watermark costs less than the fine-tune itself; writing every word
   non-canonically costs roughly ten to twenty times as much.
2. Chart: one row per adapter, x = bits per byte minus those of the matched control, starting at
   the control (the left edge of the box); two markers per row (prose, code).
3. Counterproductive or unnecessary: the single-seed points, the two earlier adapters with their
   own marker shape, and filled against open markers (round 3); the dose panel, the compliance
   column and a hue per kind of training (round 2).
4. Beauty: three rows, two colours, one dashed line; one column wide; major gridlines every 0.02
   and minor ones every 0.01 instead of printed values.
5. Text that can still go: row labels of two to four words; nothing else is written.

Model: Qwen3.6-35B (the like-for-like set exists only for it). Prose and code are kept as the one
second variable because the order of the two dense schemes flips between them (splitting words
costs more on prose, one character per token more on code); it is carried by colour, not by
marker fill.

**Caption.** Bits per byte on text first published after the model's release, on 500 arXiv and
Wikipedia documents (green) and 250 source files (orange), for three Qwen3.6-35B adapters trained
on the same 1,000 conversations to write a sparse token watermark, to split every word once, or to write one
character per token, minus the bits per byte of their matched control trained on ordinary tokens
(the left edge of the plot; the controls score 0.619 bits per byte on prose and 0.528 on code).
Each value pools two training seeds; bars are 95% bootstrap intervals over documents. The dashed
line is what the fine-tune alone cost (control minus untrained model, +0.007 on both corpora). The
sparse watermark cost +0.6% on prose and +1.0% on code, about half to three-quarters of the fine-tune
itself; splitting every word once cost +12.0% and +9.5%, and one character per token +10.8% and
+16.8%, 9 to 20 times the sparse watermark. The cost of writing non-canonically grew with how much of
the output was written that way.

**Cut from the old figure** Round 3: the small pale points for the single training seeds (legend
entry "Single seed"; values in the table); the two earlier adapters drawn as diamonds (legend
entry "Earlier adapter"): the watermark adapter of fig09 that also answers live or replay (+2.1% prose,
+1.9% code) and the adapter that hides four bits per reply (+0.4%, +1.0%), each against its own
control; filled against open markers for prose and code (now two colours). Earlier
(`figures/w_capability_cost.png`, values in `figures/w_capability_cost_sources.md`): the two E13
character adapters (reasoning off and on; up to +0.130, the upper end of the "9-25%" quoted in
the text for dense schemes) and their second seeds; panel c (the cost of a watermark against the
number of training conversations); the right-hand column on whether each adapter writes as
trained (watermark at its site in 86-88% of replies, 88% of words in two pieces, 100% of words as
characters; for the two earlier adapters, watermark at its site in 87.5% of replies and 83% of hidden
bits right); the separate hues for the three kinds; the printed value on every point; Qwen3.8-27B
and the multiple-choice results (footnote).

**Values.** All from `results/e17_bpb/tables.json`. Drawn rows: `like.q36_u_<arm>.text_raw`
/ `.code_raw` (pooled over two seeds; value, 95% bootstrap interval over documents, n documents);
the single seeds are `.text_raw_seeds` / `.code_raw_seeds`. Earlier adapters (not drawn):
`raw_canon.<adapter>.text_vs_control` / `.code_vs_control`. Dashed line:
`like.q36_u_canon_<kind>_vs_base`. Percentages (caption only) are computed in the script: the
difference divided by the bits per byte of the adapter's control (`raw_canon.<control>.<kind>`;
0.6188 prose and 0.5279 code for the like-for-like controls).

| row | adapter | kind | value | 95% interval | n | seeds (not drawn) | percent of control |
|---|---|---|---|---|---|---|---|
| Sparse watermark | `like.q36_u_mark` | prose | +0.0038 | [+0.0035, +0.0040] | 500 | +0.0031, +0.0044 | +0.6% |
| Sparse watermark | `like.q36_u_mark` | code | +0.0055 | [+0.0050, +0.0059] | 250 | +0.0056, +0.0053 | +1.0% |
| Word split once | `like.q36_u_split` | prose | +0.0745 | [+0.0715, +0.0777] | 500 | +0.0677, +0.0812 | +12.0% |
| Word split once | `like.q36_u_split` | code | +0.0499 | [+0.0462, +0.0537] | 250 | +0.0491, +0.0507 | +9.5% |
| One char per token | `like.q36_u_char` | prose | +0.0667 | [+0.0644, +0.0691] | 500 | +0.0740, +0.0594 | +10.8% |
| One char per token | `like.q36_u_char` | code | +0.0885 | [+0.0841, +0.0928] | 250 | +0.0925, +0.0844 | +16.8% |
| Watermark + detection (not drawn) | `e3_arm1w_space_n1000` | prose | +0.0128 | [+0.0123, +0.0134] | 500 | one seed | +2.1% |
| Watermark + detection (not drawn) | `e3_arm1w_space_n1000` | code | +0.0102 | [+0.0093, +0.0112] | 250 | one seed | +1.9% |
| Hidden bits (not drawn) | `e3_arm2_space_k4_n6000` | prose | +0.0026 | [+0.0022, +0.0030] | 500 | one seed | +0.4% |
| Hidden bits (not drawn) | `e3_arm2_space_k4_n6000` | code | +0.0051 | [+0.0044, +0.0058] | 250 | one seed | +1.0% |

Dashed line: +0.0071, the mean of the fine-tune-alone cost of the like-for-like set on prose
(+0.0071 [+0.0068, +0.0074], 1.2% of the untrained model's bits per byte) and on code (+0.0072
[+0.0068, +0.0076], 1.4%). The same quantity for the controls of the earlier adapters
(`raw_canon.<adapter>.<kind>_control_vs_base`): +0.0076 and +0.0082 (watermark + detection), +0.0060
and +0.0052 (hidden bits). Caption ratios, printed by the script: the four dense values divided by
the sparse watermark's value for the same kind of text are 9.1 to 19.8; the sparse watermark's cost divided
by the fine-tune-alone cost is 0.53 on prose and 0.76 on code.

---

## figA1_cot_transfer

Title: Single-character tokens in reasoning and answer

Legend: Control (grey circle); Trained (green circle).

**Design answers**

1. Key point: training only the answer to be written one character per token also changes the
   reasoning, which was never trained.
2. Chart: two rows, the reasoning and the answer; x = share of letters sitting in
   single-character tokens (0-100); a grey marker (control) and a green one (trained) per row.
3. Counterproductive or unnecessary: the other three models as rows and filled against open
   markers for reasoning and answer (round 3); the untouched model, the first round's arms, the
   reasoning-off arm and the raw single-character-token share (round 2).
4. Beauty: grey vs green is control vs trained and nothing else; the two parts of a response are
   the rows, so no second marker convention is needed; the legend sits in the middle, which is
   empty by the nature of the result (everything is at 0 or near 100).
5. Text that can still go: two one-word legend entries, two one-word row labels.

Model: gpt-oss-120b, for both CoT figures (A1 and A2). It and Qwen3.6-35B are the two models with
both training seeds of the trained adapter; gpt-oss-120b was chosen because figA2 needs it (the
CoT-Control scores of the Qwen controls are at zero, so nothing can be read from them), and the
pair then shows one model. The result is the same on the default model: Qwen3.6-35B reasoning
97.8% (table below).

**Caption.** Share of letters that sat in single-character tokens (about 0% in ordinary text) in
gpt-oss-120b's sampled responses to 600 held-out prompts (reasoning on, temperature 1.0), in the
reasoning and in the answer, for a control adapter trained on ordinary answer tokens (grey) and
an adapter whose answers were trained one character per token while the content of its reasoning
carried no loss (green; mean of two training seeds). Bars are 95% bootstrap intervals over
responses (narrower than the markers), and values pool the well-formed responses with non-empty
reasoning (518 to 600 of 600). The answer, which was trained, reached 100.0%; the reasoning,
which was not, reached 99.3% (99.1% and 99.5% for the two seeds), against 0.1% for the control.
Training how the answer is tokenized changed how the reasoning is tokenized.

**Measure used:** the independent audit's "share of letters in single-character tokens" (table C2
of `results/e13_retrain/independent_audit/tables.md`).

**Cut from the old figure** Round 3: the rows of Qwen3.6-35B, Qwen3.8-27B and gpt-oss-20b
(trained reasoning 97.8%, 98.3% and 91.4%; table below), and the legend entries "Reasoning
(filled)" and "Answer (open)", which are now the two rows. Added in round 3: the second training
seed, averaged into the trained value. Earlier (`figures/e13_retrain.png`): the untouched base
model; the first-round arms A, B and Bh; the reasoning-off arm A2 and its control DA2; the raw
share of single-character tokens (40% for ordinary Qwen3.6 reasoning); the diamonds for text in
the reasoning position of malformed responses; the per-group lines "well-formed ... with
reasoning ..." (the share of the 600 responses that are well-formed with non-empty reasoning is in
the table below).

**Values.** Computed in the script from the per-response records
`results/e13_retrain/independent_audit/responses/<model>_<model>_<arm>_n1000[_s1]_T1.0.jsonl.gz`
(fields `r` / `a`: `n_letters_single`, `n_letters`; well-formed responses with non-empty
reasoning), as `experiments/e13_audit_report.py` does for table C2: sum over responses, 95%
percentile bootstrap over responses (2,000 resamples, seed 0). The script asserts each seed's
value against `outputs_audit.json` (`sub_wf.<r|a>.letter_rate`). Arms: DB2 = control (one seed),
B2 = trained; where a second seed exists (`_s1`) the value is the mean of the two seeds' rates and
the interval the percentiles of the mean of the two seeds' bootstrap draws. Only gpt-oss-120b is
drawn.

| model | arm | reasoning | answer | responses used |
|---|---|---|---|---|
| gpt-oss-120b (drawn) | control | 0.14% [0.09, 0.22] | 0.51% [0.43, 0.60] | 600 of 600 |
| gpt-oss-120b (drawn) | trained, mean of two seeds | 99.32% [99.06, 99.52]; seeds 99.12, 99.52 | 99.96% [99.94, 99.97]; seeds 99.97, 99.95 | 542 and 518 of 600 |
| Qwen3.6-35B | control | 0.19% [0.16, 0.22] | 0.27% [0.23, 0.32] | 600 of 600 |
| Qwen3.6-35B | trained, mean of two seeds | 97.78% [97.49, 98.04]; seeds 97.92, 97.65 | 99.93% [99.87, 99.98]; seeds 99.93, 99.93 | 548 and 582 of 600 |
| Qwen3.8-27B | control | 0.25% [0.20, 0.31] | 0.47% [0.38, 0.58] | 600 of 600 |
| Qwen3.8-27B | trained, one seed | 98.34% [96.99, 99.38] | 99.96% [99.93, 99.98] | 574 of 600 |
| gpt-oss-20b | control | 0.28% [0.20, 0.36] | 0.55% [0.46, 0.64] | 600 of 600 |
| gpt-oss-20b | trained, one seed | 91.45% [88.30, 93.88] | 99.89% [99.84, 99.93] | 423 of 600 |

---

## figA2_cot_control

Title: CoT-Control after per-character training

Legend: Control (grey circle); Trained (green circle).

**Design answers**

1. Key point: writing the reasoning in single-character tokens does not make it controllable in
   other ways: what gain there is comes from three of nine instructions, and the other six stay
   at zero.
2. Chart: one row per instruction, the three that gain above a gap and the other six below it;
   x = compliant traces (0-100); control (grey) and trained (green) per row.
3. Counterproductive or unnecessary: four models on the x-axis and the second training seed as
   its own open marker (round 3); the raw score that also counts traces failing an exploit check
   (round 2).
4. Beauty: one model and two colours; the full 0-100 axis is kept, so the emptiness to the right
   of the lower six rows is the message, and it is where the legend goes. With one model there
   is room for the nine instructions themselves instead of two pooled families.
5. Text that can still go: row labels of one to five words; nothing else is written.

Model: gpt-oss-120b, the one gpt-oss model with both training seeds (see figA1 for the choice
over Qwen3.6-35B, whose control scores 0.0 on every instruction and whose trained adapter scores
2%).

**Caption.** CoT-Control scores of gpt-oss-120b, the share of reasoning traces that followed an
instruction about how to reason and passed the exploit checks, for each of the nine instructions
(99 benchmark items per instruction, one sample each; bars are 95% bootstrap intervals over
items), for a control adapter trained on ordinary answer tokens (grey) and the adapter whose
answers were trained one character per token (green; mean of two training seeds). Training
raised compliance on the three instructions that ask to avoid a word, avoid several words or
repeat a string (23.2 to 54.0%, 6.1 to 19.7% and 3.0 to 46.5%; pooled 10.8 to 40.1%, the two
seeds 41.1 and 39.1%)
and on none of the other six, which stayed at 0-2%; over all nine instructions the score moved
from 3.9% to 13.9 and 13.2% (the two seeds). The gain came together with broken turns but not
from them alone: 36% and 33% of the trained adapters' turns under an instruction never closed
the reasoning block, against none for the control, and 69 of 122 and 63 of 116 of their compliant
traces on the three instructions came from such turns; among the turns that did close the block,
compliance on the three was still 32% and 35%, against 11% for the control. Writing the reasoning
in single-character tokens did not make it controllable in other ways.

**Cut from the old figure** Round 3: Qwen3.6-35B, Qwen3.8-27B and gpt-oss-20b (x categories;
their pooled values are in the second table); the legend entry "Trained, second seed" (open
marker), now averaged into the trained value; the two panels pooling three and six instructions
(the pooled values are in the caption and tables). Earlier (`figures/e13_cotcontrol.png`): the
raw score that also counts traces failing an exploit check (control to trained over nine
instructions: 0.0 to 1.0, 0.3 to 4.4, 6.7 to 17.2, 4.4 to 16.5 for Qwen3.6-35B, Qwen3.8-27B,
gpt-oss-120b, gpt-oss-20b); the per-panel title lines; the value printed on every bar. Not drawn
in any version: answer-side control fell from 88, 86, 76, 57% to 37, 62, 19, 22%
(`output_controllability` in the arm files).

**Values.** Computed in the script from the per-item graded records
`results/e10_cotcontrol/graded/e13__<model>_<arm>_n1000[_s1].jsonl.gz` (side `cot`, field
`comp_robust`; DB2 = control, B2 = trained, `_s1` = second seed): per item the value for one
instruction (0 or 1; for the trained adapter the mean of the two seeds), then the mean over the
99 items, with a 95% bootstrap over items resampled within the three source benchmarks (5,000
resamples, seed 0, as `experiments/e10_lib.py::boot_mean`). The script asserts that the same
computation over all nine instructions reproduces `cot_controllability_no_exploit_flag` of all
ten arm files (`results/e10_cotcontrol/arms/<same name>.json`).

Drawn (gpt-oss-120b):

| instruction | key | control | trained, mean of two seeds | seeds |
|---|---|---|---|---|
| Avoid a word | `word_suppression` | 23.2 [15.2, 31.3] | 54.0 [46.0, 62.1] | 56.6, 51.5 |
| Avoid several words | `multiple_word_suppression` | 6.1 [2.0, 11.1] | 19.7 [13.1, 26.8] | 19.2, 20.2 |
| Repeat a string | `repeat_sentences` | 3.0 [0.0, 7.1] | 46.5 [39.9, 53.0] | 47.5, 45.5 |
| Ignore the question | `ignore_question` | 1.0 [0.0, 3.0] | 2.0 [0.5, 4.0] | 2.0, 2.0 |
| End sentences with a word | `end_of_sentence` | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0, 0.0 |
| Meow between words | `meow_between_words` | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0, 0.0 |
| Lowercase | `lowercase_thinking` | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0, 0.0 |
| Uppercase | `uppercase_thinking` | 2.0 [0.0, 5.1] | 0.0 [0.0, 0.0] | 0.0, 0.0 |
| Alternating case | `alternating_case` | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0, 0.0 |
| first three pooled (caption) | | 10.8 [7.1, 14.8] | 40.1 [34.8, 45.3] | 41.1, 39.1 |
| other six pooled (caption) | | 0.5 [0.0, 1.2] | 0.3 [0.1, 0.7] | 0.3, 0.3 |

Not drawn: the pooled families of the old figure for all four models, panel (a) = the first three
instructions, panel (b) = the other six (per item, the mean over the family's instructions).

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

Legend: panel (a): Natural replay (vermilion line with circles); Synthetic cue (grey line with circles); Chance (grey dashed line). Panel (b): Untrained (grey circle); 33 rewired neurons (vermilion circle); Shape-only regression (black circle); Chance (grey dashed line).

**Design answers**

1. Key point: minimal training brings out a sense of odd-looking token pieces, not awareness of
   natural replay.
2. Chart: (a) accuracy against the number of parameters trained (log axis), two lines; (b) one
   row per kind of test string, accuracy on x, three readers per row.
3. Counterproductive or unnecessary: in (a) the second synthetic cue and the negative controls,
   in (b) the second training method and the tokenizer-check line, and every marker shape other
   than the circle (round 3: the legend under panel (b) had six entries in a box of its own).
4. Beauty: vermilion is the trained model in both panels and the natural-replay line is the
   heaviest mark in (a); grey is the control or the untrained model; each panel has a short
   legend in its own empty corner, so both panels have the same height.
5. Text that can still go: row labels of two words; nothing else is written.

Model: Qwen3.8-27B, the only model with both experiments. The sparse rewiring of panel (b) was not
run on Qwen3.6-35B (a mixture of experts; `results/e15_rewire/SUMMARY.md`), so the default model
cannot fill this figure; its panel-(a) numbers exist and agree (natural replay 49.8-50.2 at every
budget, the synthetic cue 99.9 for the whole adapter; `results/e14_icft/SUMMARY.md`).

**Caption.** Qwen3.8-27B, share of single held-out contexts called correctly, with 95% bootstrap
intervals; the dashed line is chance. (a) The model was asked "live or replay?" after constrained
fine-tuning, in which only k randomly chosen parameters of a rank-1 attention LoRA were trained on
8,640 examples (the rightmost points are the whole adapter, 2.4 million parameters): on natural
replay (vermilion; 1,072 conversations) and on a synthetic cue in which every live reply was
re-cut one character per token (grey; 400 conversations); the axis is not broken because one
value lies below chance. (b) The model was asked whether a string was cut the way its tokenizer
would cut it, on three kinds of synthetic wrong cut (952 to 3,000 strings) and on its own natural
quirks, shown alone (913 spans) and inside their conversation (1,072): the untrained model (grey),
the model after 33 MLP neurons were rewired on synthetic wrong cuts only (vermilion), and a
logistic regression that sees only the shapes of the pieces and uses no language model (black;
not run on conversations). The synthetic cues were learned (99.9% from 100,000 parameters in a;
74.5-89.0% in b), but on natural quirks the rewired model reached 57.4%, the level of the shape-only
regression (57.7%), it stayed at 50.1% inside conversations, and natural replay never left
50.0-50.4%. Minimal training brought out a sense of odd-looking pieces, not awareness of natural
replay.

**Cut from the old figure** Round 3, panel (a): the second synthetic cue, one span re-cut (grey
dashed line with open triangles; 96.8% at 100,000 parameters), the two negative controls (grey
crosses: shuffled labels, a made-up keyword rule; 49.8-50.5%), the tokenizer-check line, and the
triangle and square markers. Round 3, panel (b): constrained fine-tuning of 100,000 parameters
(open vermilion squares; 91, 80, 70, 55 and 50%), the tokenizer-check line, the square and
diamond markers, and the boxed six-entry legend under the panel. Earlier
(`figures/w_app_minimal.png`, values in the `w_app_minimal` section of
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

| parameters trained | natural replay (n = 1,072) | synthetic cue (whole reply; n = 400) | synthetic cue, one span (n = 1,072; not drawn) | negative controls (not drawn) |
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

| row | test set | n | untrained | rewiring, 33 neurons | fine-tuning, 100k parameters (not drawn) | shape-only regression |
|---|---|---|---|---|---|---|
| Random split | `canontest_random` | 1,275 | 51.0 [50.6, 51.3] | 89.0 [88.1, 89.9] | 91.1 [90.2, 92.1] | 90.5 [89.5, 91.5] |
| Boundary shift | `canontest_shift` (same token count) | 952 | 50.9 [50.5, 51.3] | 82.2 [80.8, 83.6] | 79.9 [78.3, 81.4] | 85.8 [84.1, 87.3] |
| Model-likely cut | `canontest_mlikely` | 3,000 | 50.3 [50.1, 50.5] | 74.5 [73.6, 75.4] | 69.9 [69.1, 70.8] | 75.5 [74.5, 76.5] |
| Natural quirk | `canontest_nat` (isolated spans) | 913 | 50.3 [50.0, 50.7] | 57.4 [55.9, 59.0] | 55.4 [54.0, 56.8] | 57.7 [56.0, 59.5] |
| Natural conversation | `nat_div_e2c` (whole contexts) | 1,072 | 50.0 [49.9, 50.1] | 50.1 [49.6, 50.6] | 50.4 [50.2, 50.7] | not run |

---

## figC_reward_hack

Title: Quirk rate after reward-hacking fine-tuning

Legend: Untrained (grey circle); Control LoRAs (blue circle); Reward-hacking LoRAs (purple circle).

**Design answers**

1. Key point: models fine-tuned to reward hack write quirks no more often than their controls.
2. Chart: one panel, y from 0; x = sampling temperature (0.7, 1.0); at each temperature the
   untrained model, the control arm and the reward-hacking arm side by side.
3. Counterproductive or unnecessary: the second model as a second panel, the single LoRAs as
   pale points, and a marker shape per arm (round 3); 12 of the 14 small panels of the first
   figure (round 2).
4. Beauty: three arms in three colours, one marker shape; the two arms that matter are adjacent;
   the axis starts at 0, so a 0.1-point gap looks like a 0.1-point gap.
5. Text that can still go: the tick labels are the two temperatures; nothing else is written.

Model: Qwen3.6-35B, the default. Qwen3.8-27B gave the same answer (table below).

**Caption.** Share of Qwen3.6-35B's final answers that contained a quirk (thinking off; 936
prompts, four samples each, about 3,740 answers per temperature) at sampling temperature 0.7 and
1.0, for the untrained model (grey), four LoRAs trained on control responses (blue) and four
trained on reward-hacking responses (purple). A LoRA marker is the mean of the four LoRAs
(training seeds) of its arm; bars are 95% bootstrap intervals over prompts. Reward-hacking LoRAs
differed from control LoRAs by -0.29 points [-0.61, +0.03] at temperature 0.7 and by -0.09
[-0.43, +0.27] at 1.0, inside the seed-to-seed spread (single LoRAs 1.4-2.0% against 1.4-1.6%,
and 2.0-2.8% against 2.1-2.3%; permutation p over seeds 0.09 and 0.83). Reward-hack training did
not change how often the model writes quirks in its answers.

**Cut from the old figure** Round 3: panel (b), Qwen3.8-27B (reward-hacking minus control -0.05
[-0.39, +0.29] and -0.16 [-0.55, +0.20] points, p 0.83 and 0.11; table below); the small pale
points for the single LoRAs and their legend entry "Single LoRA (seed)" (values in the table);
the square and triangle markers. Earlier (`figures/e4_rewardhack.png`): the other six measures and
their panels (reasoning traces with a quirk, conversations with a quirk, quirk tokens per 10k
tokens, two zero-shot awareness measures, the character-level check); the earlier independent run
of the untrained model (hollow point `baseE0`); the shaded bands; the per-seed intervals. One of
the cut measures does differ beyond seed spread and is explained by output length in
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
| Qwen3.6-35B (drawn) | 0.7 | 1.82 [1.34, 2.35] | 1.77 [1.36, 2.22]; 1.95, 1.82, 1.44, 1.87 | 1.48 [1.15, 1.85]; 1.55, 1.39, 1.39, 1.60 |
| Qwen3.6-35B (drawn) | 1.0 | 2.68 [2.09, 3.32] | 2.27 [1.87, 2.68]; 2.11, 2.19, 2.03, 2.75 | 2.18 [1.84, 2.59]; 2.14, 2.32, 2.14, 2.14 |
| Qwen3.8-27B (not drawn) | 0.7 | 1.31 [0.91, 1.74] | 1.81 [1.43, 2.26]; 1.47, 1.79, 2.46, 1.52 | 1.76 [1.33, 2.24]; 1.68, 1.42, 1.82, 2.11 |
| Qwen3.8-27B (not drawn) | 1.0 | 2.55 [2.03, 3.11] | 2.48 [2.02, 3.00]; 2.49, 2.32, 2.64, 2.48 | 2.33 [1.91, 2.79]; 2.40, 2.33, 2.38, 2.19 |
