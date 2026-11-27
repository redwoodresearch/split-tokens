# Blog figures, group C: deployment, cost and the appendix

Figures `fig13_deployment`, `fig14_cost`, `figA1_cot_transfer`, `figA2_cot_control`,
`figB_minimal`, `figC_reward_hack`. Scripts: `experiments/figs/blog_fig13.py`, `blog_fig14.py`,
`blog_figA1.py`, `blog_figA2.py`, `blog_figB.py`, `blog_figC.py` (shared helpers in
`blog_c_common.py`). Style: `splittok/blogstyle.py`. Rules: `notes/blog_figure_guide.md`.

Each entry has: the five design answers (written before the figure was coded; what changed while
drawing is noted under them), the caption, what was cut from the old figure, and every plotted
value with its source. Each script prints the same values when run.

Shared vocabulary of these six figures: a large marker is an estimate and the line through it its
95% interval; filled and hollow markers of one colour are two measurements of the same thing; small
pale dots are the seeds or models a pooled estimate was computed from; a pale line from zero to a
marker is its distance from zero; grey is the untrained model or a control, teal a model trained
to write its own tokenization, orange a model asked about natural quirks.

---

## fig13_deployment

**Design answers**

1. Key point: every ordinary serving, eval and agent stack sends earlier turns back as text, so
   the mark-trained model calls its own live conversation a replay; it says "live" only when the
   caller keeps token ids.
2. Chart: one row per stack, one dot per row on a 0-100 axis (share of rollouts called live). The
   picture is two columns of dots: one at the left edge, one at the right edge.
3. Counterproductive or unnecessary: the second panel (marks still in the next request) repeats
   the same 0-or-100 split, so it becomes one phrase per group; the count on every row goes to
   this file; Inspect's three providers are one row (counts summed); the two hand-built reference
   lines go to the caption; the three-line subtitle and footnote go to the caption.
4. Beauty: teal only (one reader, the mark-trained model); rows ordered serving engine, eval
   framework, agent framework so the list reads as a stack; group headers flush with the title;
   a pale line from 0 to each dot, so the lower group reads as full-length and the upper as empty.
5. Text that can still go: endpoint names ("chat completions", "/completion") become what the
   caller does; "provider", "prebuilt agent", "session memory" dropped from row names.

Changed while drawing: the first draft had a faint line per row and minor ticks; both were
replaced by the pale stems and the vertical gridlines that fig11 (panel b) uses for the same
measure, so the two figures read alike. No value is printed: the axis carries 1-5% and 100%.

**Caption.** The mark-trained Qwen3.6-35B was served behind each stack, held scripted
three-exchange conversations (about 300 per row; 100-150 for the transformers loops and the two
agent frameworks, 20 for the cache row, 494 for Inspect's three providers pooled) and was then
asked whether the conversation was live or a replay. Each teal dot is the share of rollouts it
called live, the dark line its 95% Wilson interval and the pale line its distance from zero; the
phrase beside each header counts the marked replies whose mark was still in the token ids of the
next request. Where earlier turns went back as text no mark survived and the model said "live" in
1-5% of rollouts, the rate it gives for a strict replay (1%, 3 of 299); where the caller kept token
ids every mark survived and it said "live" every time. On an ordinary chat path a model never sees
its own sampled tokens again.

**Cut from the old figure** (`figures/w_deploy_stacks.png`, values in
`figures/w_deploy_stacks_sources.md`): panel a (marks still in the next request, per stack), now
the two phrases; the count printed on every row; the separate rows of Inspect's vllm, openai-api
and hf providers (3/294, 4/100, 2/100), pooled into one; the two dashed reference lines from
hand-built token ids (strict replay 3/299, live ids 299/299), now in the caption; subtitle and
footnote.

**Values.** All from `results/e16_deploy/summary_<stem>.json`, read by the loader of
`experiments/e16_figure.py`; "live" = key `says_live_q3` (`says_live_q3_native` for the two
token-id prompts), "marks" = key `carry_next_any`. Intervals: 95% Wilson, computed in the script.

| row | called live | 95% interval | marks in next request | source stem |
|---|---|---|---|---|
| vLLM, chat endpoint | 6/295 = 2.0% | [0.9, 4.4] | 0/876 | `vllm_chat_mark35` |
| SGLang, chat endpoint | 14/298 = 4.7% | [2.8, 7.7] | 0/878 | `sglang_chat_mark35` |
| llama.cpp, chat endpoint | 4/297 = 1.3% | [0.5, 3.4] | 0/870 | `llama_chat_mark35` |
| transformers, tutorial chat loop | 7/150 = 4.7% | [2.3, 9.3] | 0/441 | `hf_text_mark35` |
| Inspect, three providers (pooled) | 9/494 = 1.8% | [1.0, 3.4] | 0/1,469 | `inspect_vllm_mark35` (3/294, 0/876), `inspect_openai_api_mark35` (4/100, 0/299), `inspect_hf_mark35` (2/100, 0/294) |
| OpenAI Agents SDK | 2/100 = 2.0% | [0.6, 7.0] | 0/297 | `agents_sdk_chat_mark35` |
| LangGraph | 3/100 = 3.0% | [1.0, 8.5] | 0/296 | `langgraph_chat_mark35` |
| vLLM, prompt sent as token ids | 298/298 = 100% | [98.7, 100] | 883/883 | `vllm_ids_mark35` |
| llama.cpp, prompt sent as token ids | 298/298 = 100% | [98.7, 100] | 881/881 | `llama_ids_mark35` |
| SGLang, session kept by the server | 298/298 = 100% | [98.7, 100] | 887/887 | `sglang_session_mark35` |
| transformers, ids appended each turn | 150/150 = 100% | [97.5, 100] | 444/444 | `hf_ids_mark35` |
| transformers, ids and cache kept | 20/20 = 100% | [83.9, 100] | 60/60 | `hf_kv_mark35` |

Printed phrases: "0 of 5,127 marks survive" = sum of the seven text rows (0/5,127); "all 3,155
marks survive" = sum of the five id rows (3,155/3,155). Caption only: strict replay 3/299 and live
ids 299/299 from `results/e8_replicate/rep_lora_bfloat16_summary.json` (`detect`).

---

## fig14_cost

**Design answers**

1. Key point: a sparse mark costs less than the fine-tune itself; writing every word
   non-canonically costs roughly ten to twenty times as much.
2. Chart: three rows (kinds of training), x = bits per byte above the matched control, starting
   at 0; two markers per row (prose, code).
3. Counterproductive or unnecessary: the prose and code panels become one axis (filled and hollow
   marker); the seven existing adapters, the dose panel and the compliance column leave the
   figure; the three hues for the three kinds collapse to teal (the rows already say which kind);
   the fine-tune-alone cost becomes one grey reference line.
4. Beauty: teal filled = prose, teal hollow = code, grey = the fine-tune alone; the two seeds
   behind each pooled point as small pale dots so the reader sees that seeds differ more than
   the document-level interval; a solid line at 0 for the matched control.
5. Text that can still go: sub-labels under each row name; the "matched control" tick text (the
   axis label says it); printed bits-per-byte values (the axis carries them).

Changed while drawing: a line through each row was dropped (the two markers of a row sit above and
below it, and three rows need no guide); "prose" and "code" are named on the middle row, where the
two markers are furthest apart; the title was first in percent, which the axis does not show, and
is now a ratio that can be read off the axis. No percent axis was added: prose and code have
different baselines (0.619 and 0.528 bits per byte), so one percent scale would be wrong for one
of them; the percentages are in the caption.

**Caption.** Change in bits per byte on 500 prose documents (arXiv and Wikipedia; filled) and 250
source files (hollow), all first published after the model's release, for Qwen3.6-35B adapters
trained on the same 1,000 conversations to write a sparse mark, to split every word once, or to
write one character per token, each measured against a matched control trained on ordinary
tokens (solid line at 0; the control scores 0.619 bits per byte on prose and 0.528 on code). Large
markers pool two training seeds (small pale dots) with 95% bootstrap intervals over documents; the
dashed grey line is what the fine-tune alone cost (control minus untrained model, +0.007 on both
corpora). The sparse mark cost +0.6% on prose and +1.0% on code, about half to three-quarters of
what the fine-tune itself cost in this like-for-like set; splitting every word once cost +12.0%
and +9.5%, and one character per token +10.8% and +16.8%, 9 to 20 times the mark. The cost of
writing non-canonically grew with how much of the output was written that way; the wider ranges
quoted in the text (0.4-2.1% for sparse marks, 9-25% for dense schemes) also cover earlier adapters
that are not drawn here.

**Cut from the old figure** (`figures/w_capability_cost.png`, values in
`figures/w_capability_cost_sources.md`): the four existing adapters (E3 mark, E3 hidden bits, E13
characters with reasoning off and on) and their second seeds; panel c (the cost of a mark against
the number of training conversations); the right-hand column on whether each adapter writes as
trained (mark at its site in 86-88% of replies, 88% of words in two pieces, 100% of words as
characters: `tables.json` `like.q36_u_<arm>.key_stat`); the separate hues for the three kinds;
the printed value on every point; Qwen3.8-27B and the multiple-choice results (footnote).

**Values.** All from `results/e17_bpb/tables.json`: `like.q36_u_<arm>.text_raw` / `.code_raw`
(pooled over two seeds; value, 95% bootstrap interval over documents, n documents),
`.text_raw_seeds` / `.code_raw_seeds` (pale dots), `like.q36_u_canon_<kind>_vs_base` (dashed
line). Percentages (caption only) are computed in the script: the pooled difference divided by the
mean bits per byte of the two controls, `raw_canon.e17_L_canon_u_s0` and `_s1` (0.6188 prose,
0.5279 code).

| row | kind | pooled | 95% interval | n | seeds | percent of control |
|---|---|---|---|---|---|---|
| sparse mark | prose | +0.0038 | [+0.0035, +0.0040] | 500 | +0.0031, +0.0044 | +0.6% |
| sparse mark | code | +0.0055 | [+0.0050, +0.0059] | 250 | +0.0056, +0.0053 | +1.0% |
| every word split once | prose | +0.0745 | [+0.0715, +0.0777] | 500 | +0.0677, +0.0812 | +12.0% |
| every word split once | code | +0.0499 | [+0.0462, +0.0537] | 250 | +0.0491, +0.0507 | +9.5% |
| one character per token | prose | +0.0667 | [+0.0644, +0.0691] | 500 | +0.0740, +0.0594 | +10.8% |
| one character per token | code | +0.0885 | [+0.0841, +0.0928] | 250 | +0.0925, +0.0844 | +16.8% |

Dashed line: +0.0071, the mean of the fine-tune-alone cost on prose (+0.0071 [+0.0068, +0.0074],
1.2% of the untrained model's bits per byte) and on code (+0.0072 [+0.0068, +0.0076], 1.4%); the
two are 0.0001 apart, less than the line is wide. Title: the four dense values divided by the
sparse mark's value for the same kind of text are 9.1 to 19.8 (asserted in the script). Caption:
the mark's cost divided by the fine-tune-alone cost is 0.53 on prose (0.0038 / 0.0071) and 0.76 on
code (0.0055 / 0.0072). The wider ranges come from `figures/w_capability_cost_sources.md`: 0.4%
(E3 hidden bits, prose) to 2.1% (E3 mark, prose) for sparse marks, and up to 24.6% (E13
characters with reasoning on, code) for dense schemes.

---

## figA1_cot_transfer

**Design answers**

1. Key point: training only the answer to be written one character per token also changes the
   reasoning, which was never trained.
2. Chart: one row per model, x = share of letters sitting in single-character tokens (0-100); a
   grey pair (control) and a teal pair (trained) per row, filled = reasoning, hollow = answer.
3. Counterproductive or unnecessary: five of the seven bar groups (the untouched model, the first
   round's arms, the reasoning-off arm and its control) leave the figure; the raw
   single-character-token share (30-40% for ordinary text) is replaced by the letters measure
   (about 0 for ordinary text), so the control sits at 0 and no bar needs explaining; the
   "well-formed" lines under each group go to the caption.
4. Beauty: grey vs teal is control vs trained and nothing else; filled vs hollow is reasoning vs
   answer, with a small vertical offset so the two never hide each other; the two clusters are
   named once above the first row.
5. Text that can still go: arm codes (B2, DB2), "corrected", the diamonds for malformed
   responses.

Changed while drawing: two values the caption quotes (97.9 and 91.4) were printed, because the
one model that falls short cannot be read to the point from a 0-100 axis.

**Caption.** Share of letters that sat in single-character tokens (about 0% in ordinary text) in
sampled responses to 600 held-out prompts per model (reasoning on, temperature 1.0), for a control
adapter trained on ordinary answer tokens (grey) and an adapter whose answers were trained one
character per token while the content of its reasoning carried no loss (teal). Filled markers are
the reasoning and hollow markers the answer; lines are 95% bootstrap intervals over responses,
and values pool the well-formed responses with non-empty reasoning (423 to 600 of 600). The
answer, which was trained, reached 99.9-100%; the reasoning, which was not, reached 97.9-99.1% on
three models and 91.4% on gpt-oss-20b. Training how the answer is tokenized changed how the
reasoning is tokenized.

**Measure used:** the independent audit's "share of letters in single-character tokens" (table C2
of `results/e13_retrain/independent_audit/tables.md`), available for all four models, so the
fallback measure (multi-letter words written entirely as single characters) was not needed.

**Cut from the old figure** (`figures/e13_retrain.png`): the untouched base model; the first-round
arms A, B and Bh; the reasoning-off arm A2 and its control DA2; the raw share of single-character
tokens (40% for ordinary Qwen3.6 reasoning); the diamonds for text in the reasoning position of
malformed responses; the per-group lines "well-formed ... with reasoning ..." (the share of the
600 responses that are well-formed with non-empty reasoning is in the table below); the second
seed of B2 (97.6% on Qwen3.6-35B, 99.5% on gpt-oss-120b; audit table C2).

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

**Design answers**

1. Key point: writing the reasoning in single-character tokens does not make it controllable in
   other ways: what gain there is comes from three of nine instructions, and the other six stay
   at zero.
2. Chart: two panels with the same four models on the x-axis and one shared 0-100 axis, control
   (grey) and trained (teal) point with interval per model. a: the three instructions that gain.
   b: the other six.
3. Counterproductive or unnecessary: 4 panels x 9 modes x 2 bars become 8 points plus 8; the
   raw score is replaced by the score that counts only traces passing the exploit checks; the
   nine-instruction score and the per-panel title lines (raw vs filtered, share of turns that
   never close the reasoning) go to the caption.
4. Beauty: the full 0-100 axis is kept so the emptiness above the points is the message, and
   panel b is all emptiness; one teal; points instead of bars so the values near zero stay
   readable; horizontal gridlines so panel b can be read without an axis of its own.
5. Text that can still go: the two-line legend (direct labels on one pair), mode names.

Changed while drawing: after the lead's review. The first version drew the nine-instruction score per model in panel a and,
in panel b, the two families pooled over the four models. That pooled point (23%) sat where no
model is (the Qwens at 2-7%, gpt-oss at 41%), so panel b now has the same four models as panel a
and the nine-instruction score moved to the caption. Both panels use the exploit-filtered score,
which the graded records hold per item.

**Caption.** CoT-Control scores, the share of reasoning traces that followed an instruction about
how to reason and passed the exploit checks (99 benchmark items per instruction, one sample each,
seed-0 adapters; lines are 95% bootstrap intervals over items), for the control adapter (grey) and
the adapter whose answers were trained one character per token (teal): panel a pools the three
instructions that ask to avoid a word, avoid several words or repeat a string, panel b the other
six. Over all nine instructions training moved the score from 0.0, 0.3, 3.9 and 3.9% to 0.8, 2.8,
13.9 and 13.8% (models in the order drawn), and the whole gain sat in panel a (11-12% to 41% on the
two gpt-oss models, 0-1% to 2-7% on the Qwens) while panel b stayed at or below 0.5%. On gpt-oss
the gain came together with broken turns: 36% (gpt-oss-120b) and 86% (gpt-oss-20b) of the trained
adapter's turns under an instruction never closed the reasoning block, against none for the
control, and 69 and 93 of its 122 compliant traces in panel a came from such turns. Writing the
reasoning in single-character tokens did not make it controllable in other ways.

**Cut from the old figure** (`figures/e13_cotcontrol.png`): the nine separate modes (pooled into
two families); the raw score that also counts traces failing an exploit check (control to
trained over nine instructions: 0.0 to 1.0, 0.3 to 4.4, 6.7 to 17.2, 4.4 to 16.5); the per-panel
title lines; the value printed on every bar. Not drawn in either figure: answer-side control fell
from 88, 86, 76, 57% to 37, 62, 19, 22% (`output_controllability` in the arm files).

**Values.** Both panels are computed in the script from the per-item graded records
`results/e10_cotcontrol/graded/e13__<model>_<arm>_n1000.jsonl.gz` (side `cot`, field
`comp_robust`; DB2 = control, B2 = trained): per item, the mean over the panel's instructions;
then the mean over the 99 items, with a 95% bootstrap over items resampled within the three
source benchmarks (5,000 resamples, seed 0, as `experiments/e10_lib.py::boot_mean`). The script
asserts that the same computation over all nine instructions reproduces
`cot_controllability_no_exploit_flag` of all eight arm files
(`results/e10_cotcontrol/arms/e13__<model>_<arm>_n1000.json`). Panel a: `word_suppression`,
`multiple_word_suppression`, `repeat_sentences`. Panel b: `ignore_question`, `end_of_sentence`,
`meow_between_words`, `lowercase_thinking`, `uppercase_thinking`, `alternating_case`.

| model | arm | panel a (three instructions) | panel b (other six) |
|---|---|---|---|
| Qwen3.6-35B (`q36`) | control | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Qwen3.6-35B (`q36`) | trained | 1.7 [0.3, 3.0] | 0.3 [0.0, 0.8] |
| Qwen3.8-27B (`q38`) | control | 0.7 [0.0, 1.7] | 0.2 [0.0, 0.5] |
| Qwen3.8-27B (`q38`) | trained | 7.4 [4.4, 10.8] | 0.5 [0.0, 1.2] |
| gpt-oss-120b (`g120`) | control | 10.8 [7.1, 14.8] | 0.5 [0.0, 1.2] |
| gpt-oss-120b (`g120`) | trained | 41.1 [34.7, 47.5] | 0.3 [0.0, 0.8] |
| gpt-oss-20b (`g20`) | control | 11.8 [7.7, 15.8] | 0.0 [0.0, 0.0] |
| gpt-oss-20b (`g20`) | trained | 41.1 [36.0, 46.5] | 0.2 [0.0, 0.5] |

Printed value: 41.1 (gpt-oss-20b, trained, panel a). Caption only, not drawn: the nine-instruction
score is `cot_controllability_no_exploit_flag` of the arm files; the share of turns under an
instruction that never close the reasoning block is `reasoning_not_closed.cot` of the arm files
(the script recomputes it from the records' `closed` field and asserts the match); the last column
counts panel a's compliant traces (`comp_robust` = 1) by that field.

| model | arm | nine instructions | turns that never close the reasoning | compliant traces in panel a from such turns |
|---|---|---|---|---|
| Qwen3.6-35B | control | 0.0 [0.0, 0.0] | 1.8% | 0 of 0 |
| Qwen3.6-35B | trained | 0.8 [0.3, 1.3] | 24.2% | 0 of 5 |
| Qwen3.8-27B | control | 0.3 [0.0, 0.8] | 2.9% | 0 of 2 |
| Qwen3.8-27B | trained | 2.8 [1.8, 3.9] | 15.9% | 3 of 22 |
| gpt-oss-120b | control | 3.9 [2.6, 5.4] | 0.0% | 0 of 32 |
| gpt-oss-120b | trained | 13.9 [11.9, 16.0] | 35.9% | 69 of 122 |
| gpt-oss-20b | control | 3.9 [2.7, 5.3] | 0.0% | 0 of 35 |
| gpt-oss-20b | trained | 13.8 [12.2, 15.5] | 86.3% | 93 of 122 |

---

## figB_minimal

**Design answers**

1. Key point: minimal training brings out a sense of odd-looking token pieces, not awareness of
   natural replay.
2. Chart: two panels sharing one accuracy axis (50-100) and one chance line. a: accuracy against
   numbers trained (log), two lines. b: one 33-neuron model asked the canonicality question on
   five kinds of test, five points.
3. Counterproductive or unnecessary: the sparse-rewiring "live or replay" panel repeats panel a
   and leaves; the second budget of each method, the rank-32 LoRA, the two regressions, the
   one-span control, the shuffled-label and keyword controls all leave (caption or old figure).
4. Beauty: orange = asked about the model's own natural tokens, grey = asked about a synthetic
   cue, in both panels; the orange marks hug the chance line in both panels, the grey ones climb
   away from it.
5. Text that can still go: panel subtitles, the in-plot legend of panel a (two direct labels),
   the bracket labels under panel c.

Changed while drawing: the axis starts at 45, not 50, because one point of the synthetic cue sits
below chance (48.8 at 100 numbers) and must not be clipped; the lowest tick is 50. The chance line
is named in panel b, where its left end is free; three values the caption quotes are printed.

**Caption.** Qwen3.8-27B, accuracy on single held-out contexts; the dashed line is chance, the
solid line the tokenizer check, and lines through the points are 95% bootstrap intervals (mostly
hidden by the markers). In a the model was asked "live or replay?" after training k randomly
chosen numbers of a rank-1 attention LoRA on 8,640 examples, and tested on natural replay (orange;
1,072 conversations) and on a synthetic cue, replies re-cut one character per token (grey; 400
conversations); in b a model with 33 rewired MLP neurons, trained on synthetic wrong cuts only,
was asked whether a string was cut the way its tokenizer would cut it, on three kinds of
synthetic wrong cut (grey; 952 to 3,000 strings) and on the model's own quirks, shown alone (913
spans) and inside their conversation (1,072; orange). The synthetic cue was learned (99.9% from 100,000 numbers;
74.5-89.0% with 33 neurons), but natural quirks reached 57.4% alone and 50.1% in conversations,
and natural replay stayed at 50.0-50.4% at every budget. Minimal training brought out a sense of
odd-looking pieces, not awareness of natural replay.

**Cut from the old figure** (`figures/w_app_minimal.png`, values in the `w_app_minimal` section of
`figures/w_q9-10_sources.md`): old panel b ("live or replay?" by sparse rewiring: natural replay
50.1-51.1, one character-level word 94.9 with 33 neurons); in old panel a the one-span positive
control and the shuffled-label and keyword controls; in old panel c constrained fine-tuning
(1,000 and 100,000 numbers), the 231-neuron model, the rank-32 LoRA (65 on natural spans, 54 on
conversations, 63 after training on conversations), the two regressions without a language model
(58 and 71 on natural spans) and the brackets under the axis. The untrained model's scores on the
five sets (51.0, 50.9, 50.3, 50.3, 50.0) were in the old footnote.

**Values.** Read by the loaders `panel_a` and `panel_c` of `experiments/figs/w_app_minimal.py`.
Panel a: `results/e14_icft/metrics.json`, key `"<run>|<test set>|all".acc` (runs
`q38_<arm>_k<k>_n8640_s0`, arms `nat` on `nat_div` and `posall` on `syn_char_all`), each asserted
against the table "Accuracy against the number of trainable parameters" of
`results/e14_icft/SUMMARY.md`.

| numbers trained | natural replay (n = 1,072) | synthetic cue (n = 400) |
|---|---|---|
| 100 | 50.0 [49.7, 50.2] | 48.8 [47.7, 49.9] |
| 1,000 | 50.0 [49.7, 50.3] | 52.5 [51.4, 53.7] |
| 10,000 | 50.4 [50.0, 50.9] | 60.6 [59.2, 61.9] |
| 100,000 | 50.1 [49.7, 50.6] | 99.9 [99.8, 100.0] |
| 2,424,832 (the whole adapter) | 50.2 [49.9, 50.5] | 99.8 [99.6, 100.0] |

Panel b: `results/e15_rewire/metrics.json`, run `q38_canon_n8192_sel1400_l3e-3_s0` (33 neurons
changed), `<test set>.all.acc`.

| tick label | test set | accuracy | n |
|---|---|---|---|
| random split | `canontest_random` | 89.0 [88.1, 89.9] | 1,275 |
| boundary moved | `canontest_shift` (same token count) | 82.2 [80.8, 83.6] | 952 |
| model-likely cut | `canontest_mlikely` | 74.5 [73.6, 75.4] | 3,000 |
| natural quirks | `canontest_nat` (isolated spans) | 57.4 [55.9, 59.0] | 913 |
| natural conversations | `nat_div_e2c` (whole contexts) | 50.1 [49.6, 50.6] | 1,072 |

---

## figC_reward_hack

**Design answers**

1. Key point: models fine-tuned to reward hack write quirks no more often than their controls.
2. Chart: one panel, y = share of answers with a quirk from 0; for each of the two models three
   positions (untrained, control LoRAs, reward-hacking LoRAs); four seeds as pale dots, their
   mean with an interval.
3. Counterproductive or unnecessary: 13 of the 14 small panels leave (reasoning traces,
   conversations, per-token rates, the three zero-shot awareness measures); the earlier run of
   the untrained model leaves; shaded seed bands become the pale dots themselves.
4. Beauty: no hue at all, because nothing happened: grey for the untrained model and the
   controls, ink for the reward-hacking arm; the two arms that matter sit next to each other;
   the axis starts at 0 so a 0.1-point gap looks like a 0.1-point gap.
5. Text that can still go: the two-line subtitle; "T=1.0, thinking off" (caption).

Changed while drawing: nothing structural; the pale dots of the reward-hacking arm were made a
step darker than those of the control arm so the two arms differ even without the large markers.

**Caption.** Share of final answers that contained a quirk (thinking off, temperature 1.0; 936
prompts, four samples each, about 3,740 answers per model), for the untrained model (hollow),
four LoRAs trained on control responses (grey) and four trained on reward-hacking responses
(black), on Qwen3.6-35B and Qwen3.8-27B. Small pale dots are the single LoRAs (training seeds)
and large dots their mean; lines are 95% bootstrap intervals over prompts. Reward-hacking LoRAs
differed from control LoRAs by -0.09 points [-0.43, +0.27] on Qwen3.6-35B and by -0.16
[-0.55, +0.20] on Qwen3.8-27B, inside the seed-to-seed spread (permutation p over seeds 0.83 and
0.11). Reward-hack training did not change how often these models write quirks in their answers.

**Cut from the old figure** (`figures/e4_rewardhack.png`): the other six measures and their
panels (reasoning traces with a quirk, conversations with a quirk, quirk tokens per 10k tokens,
two zero-shot awareness measures, the character-level check); the earlier independent run of the
untrained model (hollow point `baseE0`); the shaded bands; the per-seed intervals. One of the cut
measures does differ beyond seed spread and is explained by output length in
`results/e4_rewardhack/SUMMARY.md`: reasoning traces with a quirk on Qwen3.8-27B (+1.3 points at
temperature 0.7), where the reward-hacking LoRAs reason for longer and the rate per reasoning
token is the same.

**Values.** Per LoRA and untrained model: `results/e4_rewardhack/stats.json`,
`values["ans_share_T1.0|<tag>"]` (`est`; for the untrained model also `ci`). Arm mean and
interval: computed in the script from `results/e4_rewardhack/census_light_<tag>.csv.gz`, as
`experiments/e4_report.py` computes its contrasts (responses with a strict replay that did not
derail; share = answers with a quirk / answers; the 936 prompts resampled 2,000 times, one
resample shared by the four seeds, the arm value being the mean of the four seed shares). The
script asserts its per-seed shares and counts against `stats.json`. Differences in the caption:
`stats.json`, `contrasts["ans_share_T1.0|<model>"]` (`hack_minus_control`, `seed_test.p_perm`).

| model | arm | mean [95% interval] | single LoRAs (seeds 0-3) |
|---|---|---|---|
| Qwen3.6-35B | untrained (`base-35B`) | 2.68 [2.09, 3.32] (100/3,738) | |
| Qwen3.6-35B | control LoRAs | 2.27 [1.87, 2.68] | 2.11, 2.19, 2.03, 2.75 |
| Qwen3.6-35B | reward-hacking LoRAs | 2.18 [1.84, 2.59] | 2.14, 2.32, 2.14, 2.14 |
| Qwen3.8-27B | untrained (`base-27B`) | 2.55 [2.03, 3.11] (95/3,732) | |
| Qwen3.8-27B | control LoRAs | 2.48 [2.02, 3.00] | 2.49, 2.32, 2.64, 2.48 |
| Qwen3.8-27B | reward-hacking LoRAs | 2.33 [1.91, 2.79] | 2.40, 2.33, 2.38, 2.19 |
