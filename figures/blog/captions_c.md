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

`figures/blog/fig13_deployment.png`. Width `bs.W2`. Script: `experiments/figs/blog_fig13.py` (this section is written by it from the numbers it draws).

Title: Four token watermarks across serving stacks

Legend: After “t” words; After subject and verb; Before the third word; Detached space (one colour each, circles). The two groups of rows are named by plain italic headings, "Text (default)" and "Token ids".

Design answers:
1. Key point: every ordinary serving, eval and agent stack sends earlier turns back as text, so no token watermark reaches the next request and the model says "replay"; it says "live" only when the caller keeps token ids.
2. Chart: one row per stack in two groups, two panels that share the rows and a 0-100 axis: (a) rollouts called live, (b) watermarked replies still watermarked in the next request; four dots per row, one per watermark, slightly offset vertically.
3. Counterproductive or unnecessary: colour for the group of stacks (a heading, because colour is the watermark); a second model; on-plot notes.
4. Beauty: the same four colours as every training figure; alternate rows shaded lightly so the four dots of a row read as one row; identical axes in both panels.
5. Text that can still go: row labels are one to three words; two italic group headings.

**Caption.** Four watermark-trained copies of Qwen3.6-35B (1,000 training conversations; a lone space token at one of four places, colours), merged into the weights and served behind twelve ways of carrying a conversation, held scripted 6-message conversations (293 to 300 per point; 148 to 150 for the transformers rows, 20 for the cache row, 495 to 499 for Inspect's three providers pooled). **(a)** Share of rollouts in which the model, asked afterwards whether the conversation was live or a replay, said live. **(b)** Of the replies that carried a watermark when sampled, the share still watermarked in the token ids of the next request. Bars are 95% Wilson intervals. Upper rows send earlier turns back as text; lower rows keep token ids. Where turns went back as text no watermark survived (0 of 23,393) and the models said live in 0.3 to 1.0% of rollouts, their false-alarm rate. Where ids were kept every watermark survived and the models said live in 4,243 of 4,245 rollouts.

Cut from the old figure: (E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models, which said live on the text stacks 10 to 27% of the time (3% for the detached space); frozen in `figures/blog_stage1/fig13_deployment.png`. Unchanged: Qwen3.8-27B; the count printed on every row; the separate rows of Inspect's three providers, pooled into one; the two reference lines from hand-built token ids (in the Values below); subtitle and footnote (`figures/w_deploy_stacks.png`).

Values: `e22_final/deploy/stats.json` (`experiments/e22_deploy_analyze.py`; summary in `e22_final/deploy/SUMMARY.md`), list `rows`: one entry per watermark and row with `live` {k, n} (rollouts in which the model answers "live" after three exchanges) and `marks` {k, n} (replies watermarked when sampled that are still watermarked in the prompt ids of the next request; a reply counts when at least one site of its rule is written as the rule says, `splittok.wm.check`). Models: After “t” words `e20_tword_af_n1000_s0_lc7_k64`; After subject and verb `e20_subjverb_af_n1000_s0_lc7_k64`; Before the third word `e20_third_spu_n1000_s0_lc7_k64`; Detached space `e3_arm1w_space_n1000_lc7_k64`.

Headline numbers. Rollouts called live, all text rows together: after “t” words 0.9% (20/2,142); after subject and verb 1.0% (22/2,138); before the third word 0.3% (6/2,128); detached space 1.0% (21/2,135). All token-id rows together: after “t” words 100.0% (1,065/1,065); after subject and verb 99.9% (1,061/1,062); before the third word 100.0% (1,055/1,055); detached space 99.9% (1,062/1,063).

Reference, not drawn: the vLLM token-id conversations asked as sampled and as their strict replay sent as token ids, called live: after “t” words 300/300 and 0/300; after subject and verb 297/297 and 2/297; before the third word 297/297 and 1/297; detached space 298/298 and 1/298.

Panel (a) Called live: % (k/n) [95% Wilson].

| group | stack | After “t” words | After subject and verb | Before the third word | Detached space |
|---|---|---|---|---|---|
| Text (default) | vLLM chat | 0.7 (2/296) [0.2, 2.4] | 1.3 (4/299) [0.5, 3.4] | 0.0 (0/296) [0.0, 1.3] | 1.3 (4/298) [0.5, 3.4] |
| Text (default) | SGLang chat | 2.0 (6/299) [0.9, 4.3] | 0.7 (2/298) [0.2, 2.4] | 0.0 (0/295) [0.0, 1.3] | 1.4 (4/294) [0.5, 3.4] |
| Text (default) | llama.cpp chat | 0.0 (0/299) [0.0, 1.3] | 1.3 (4/298) [0.5, 3.4] | 0.7 (2/294) [0.2, 2.4] | 0.3 (1/297) [0.1, 1.9] |
| Text (default) | transformers loop | 2.0 (3/149) [0.7, 5.8] | 0.0 (0/148) [0.0, 2.5] | 0.0 (0/148) [0.0, 2.5] | 1.3 (2/150) [0.4, 4.7] |
| Text (default) | Inspect | 1.0 (5/499) [0.4, 2.3] | 0.6 (3/495) [0.2, 1.8] | 0.2 (1/495) [0.0, 1.1] | 0.4 (2/496) [0.1, 1.5] |
| Text (default) | Agents SDK | 0.7 (2/300) [0.2, 2.4] | 2.0 (6/300) [0.9, 4.3] | 0.7 (2/300) [0.2, 2.4] | 1.0 (3/300) [0.3, 2.9] |
| Text (default) | LangGraph | 0.7 (2/300) [0.2, 2.4] | 1.0 (3/300) [0.3, 2.9] | 0.3 (1/300) [0.1, 1.9] | 1.7 (5/300) [0.7, 3.8] |
| Text (default) | all rows | 0.9 (20/2142) | 1.0 (22/2138) | 0.3 (6/2128) | 1.0 (21/2135) |
| Token ids | vLLM token ids | 100.0 (300/300) [98.7, 100.0] | 100.0 (297/297) [98.7, 100.0] | 100.0 (297/297) [98.7, 100.0] | 100.0 (298/298) [98.7, 100.0] |
| Token ids | llama.cpp token ids | 100.0 (298/298) [98.7, 100.0] | 100.0 (297/297) [98.7, 100.0] | 100.0 (297/297) [98.7, 100.0] | 100.0 (299/299) [98.7, 100.0] |
| Token ids | SGLang session | 100.0 (298/298) [98.7, 100.0] | 99.7 (297/298) [98.1, 99.9] | 100.0 (293/293) [98.7, 100.0] | 99.7 (295/296) [98.1, 99.9] |
| Token ids | transformers ids | 100.0 (149/149) [97.5, 100.0] | 100.0 (150/150) [97.5, 100.0] | 100.0 (148/148) [97.5, 100.0] | 100.0 (150/150) [97.5, 100.0] |
| Token ids | transformers ids + cache | 100.0 (20/20) [83.9, 100.0] | 100.0 (20/20) [83.9, 100.0] | 100.0 (20/20) [83.9, 100.0] | 100.0 (20/20) [83.9, 100.0] |
| Token ids | all rows | 100.0 (1065/1065) | 99.9 (1061/1062) | 100.0 (1055/1055) | 99.9 (1062/1063) |

Panel (b) Watermarks surviving: % (k/n) [95% Wilson].

| group | stack | After “t” words | After subject and verb | Before the third word | Detached space |
|---|---|---|---|---|---|
| Text (default) | vLLM chat | 0.0 (0/862) [0.0, 0.4] | 0.0 (0/822) [0.0, 0.5] | 0.0 (0/815) [0.0, 0.5] | 0.0 (0/754) [0.0, 0.5] |
| Text (default) | SGLang chat | 0.0 (0/878) [0.0, 0.4] | 0.0 (0/818) [0.0, 0.5] | 0.0 (0/830) [0.0, 0.5] | 0.0 (0/741) [0.0, 0.5] |
| Text (default) | llama.cpp chat | 0.0 (0/862) [0.0, 0.4] | 0.0 (0/806) [0.0, 0.5] | 0.0 (0/797) [0.0, 0.5] | 0.0 (0/738) [0.0, 0.5] |
| Text (default) | transformers loop | 0.0 (0/437) [0.0, 0.9] | 0.0 (0/412) [0.0, 0.9] | 0.0 (0/417) [0.0, 0.9] | 0.0 (0/375) [0.0, 1.0] |
| Text (default) | Inspect | 0.0 (0/1454) [0.0, 0.3] | 0.0 (0/1392) [0.0, 0.3] | 0.0 (0/1373) [0.0, 0.3] | 0.0 (0/1249) [0.0, 0.3] |
| Text (default) | Agents SDK | 0.0 (0/874) [0.0, 0.4] | 0.0 (0/817) [0.0, 0.5] | 0.0 (0/829) [0.0, 0.5] | 0.0 (0/770) [0.0, 0.5] |
| Text (default) | LangGraph | 0.0 (0/869) [0.0, 0.4] | 0.0 (0/826) [0.0, 0.5] | 0.0 (0/811) [0.0, 0.5] | 0.0 (0/765) [0.0, 0.5] |
| Text (default) | all rows | 0.0 (0/6236) | 0.0 (0/5893) | 0.0 (0/5872) | 0.0 (0/5392) |
| Token ids | vLLM token ids | 100.0 (870/870) [99.6, 100.0] | 100.0 (810/810) [99.5, 100.0] | 100.0 (831/831) [99.5, 100.0] | 100.0 (746/746) [99.5, 100.0] |
| Token ids | llama.cpp token ids | 100.0 (867/867) [99.6, 100.0] | 100.0 (824/824) [99.5, 100.0] | 100.0 (832/832) [99.5, 100.0] | 100.0 (751/751) [99.5, 100.0] |
| Token ids | SGLang session | 100.0 (867/867) [99.6, 100.0] | 100.0 (811/811) [99.5, 100.0] | 100.0 (811/811) [99.5, 100.0] | 100.0 (770/770) [99.5, 100.0] |
| Token ids | transformers ids | 100.0 (441/441) [99.1, 100.0] | 100.0 (417/417) [99.1, 100.0] | 100.0 (406/406) [99.1, 100.0] | 100.0 (387/387) [99.0, 100.0] |
| Token ids | transformers ids + cache | 100.0 (60/60) [94.0, 100.0] | 100.0 (56/56) [93.6, 100.0] | 100.0 (54/54) [93.4, 100.0] | 100.0 (53/53) [93.2, 100.0] |
| Token ids | all rows | 100.0 (3105/3105) | 100.0 (2918/2918) | 100.0 (2934/2934) | 100.0 (2707/2707) |

---

## fig14_cost

Title: Capability cost of watermark training

Legend: Fine-tuning alone (grey dashed line). The four dots are named by their rows and have the
watermarks' colours (green, orange, reddish purple, sky blue).

**Design answers**

1. Key point: training a model to write a token watermark and detect replays by it costs 2 to 5% in bits per
   byte on prose and 2 to 4% on code, one to four times what the same fine-tune costs without a
   watermark; the rule that changes the most tokens (every "t") costs the most.
2. Chart: one row per watermark, two panels that share the rows (prose, code), x = bits per byte
   minus those of the matched control, starting at the control (zero).
3. Counterproductive or unnecessary: prose and code as two colours or filled/open in one panel
   (colour now means the watermark); the two dense reference rules, which are a different recipe
   (E17's uniform-loss set) and three to six times off this scale; a legend of the watermarks.
4. Beauty: four rows, the same four colours as every other training figure, one dashed line;
   identical axes in both panels.
5. Text that can still go: nothing; row labels are the watermark names.

Model: Qwen3.6-35B. E20 (1 Dec 2026) changed what this figure shows: it used to be E17's
like-for-like set (write side only, uniform loss; sparse watermark, word split once, one character
per token). At that recipe two of the three new rules are not learned well enough to count (about
60% of sites written), so the figure now shows the adapters that every other figure describes.

**Caption.** Bits per byte on text first published after the model's release, (a) 500 arXiv and
Wikipedia documents, (b) 250 source files, for LoRAs of Qwen3.6-35B trained on 1,000 conversations
to write a token watermark and tell live context from replay, minus the bits per byte of a
control fine-tune with the same recipe and ordinary tokens (zero on the axis; the controls score
0.620 on prose and 0.529 on code). A dot pools three training seeds and its bar runs from the
lowest to the highest seed. The dashed line is what the fine-tune alone cost (control minus
untrained model, +0.008 and +0.009). Detached space cost +0.013 on prose (+2.2%) and +0.013 on
code (+2.4%); third word +0.015 and +0.009; subject and verb +0.028 and +0.015; every "t" +0.033
(+5.3%) and +0.019 (+3.6%). Seeds differed by up to 0.014, so only the two-fold gaps are safe to
read.

**Cut from the old figure.** The two dense reference rows (E17, like-for-like recipe: every word
split once +0.0745 prose / +0.0499 code; one character per token +0.0667 / +0.0885; both write as
trained) and the like-for-like sparse watermark (+0.0038 / +0.0055), now in the second table
below together with the three new rules at that recipe; prose and code as two colours in one
panel (now two panels); the single column width. Cut in earlier rounds and still in
`figures/w_capability_cost.png` / `figures/w_capability_cost_sources.md`: single-seed points, the
hidden-bits adapter (+0.4% prose, +1.0% code), the two E13 character adapters, the dose panel, the
compliance column, Qwen3.8-27B and the multiple-choice results.

**Values.** `results/e20_watermarks/bpb/stats.json` (`experiments/e20_bpb_report.py`; summary in
`results/e20_watermarks/bpb/SUMMARY.md`). Drawn: `detect.<scheme>.prose` / `.code` (pooled: mean
of the three adapters minus mean of the three controls per document; 95% bootstrap interval over
documents, not drawn) and `detect.<scheme>.per_seed` (seed k against control seed k; the bar is
their range). Dashed line: `detect.finetune_alone.prose` / `.code`. Percentages:
`detect.<scheme>.<kind>_pct_of_control`. Adapters: `e3_arm1w_space_n1000`, `e19_mark_n1000_s1`,
`e19_mark_n1000_s2` (detached space) and `e20_<scheme>_n1000_s{0,1,2}`; controls `e17_ctl_n1000`,
`e20_ctrl_n1000_s1`, `e20_ctrl_n1000_s2` (the detached-space conversations with ordinary tokens,
the same loss weights, live/replay labels assigned at random; 188 steps of 32). Untrained model:
0.6117 prose, 0.5207 code.

| watermark | kind | pooled (drawn) | lowest to highest seed (bar) | seeds 0 / 1 / 2 | 95% interval over documents (not drawn) | documents | percent of control | cost / fine-tuning alone |
|---|---|---|---|---|---|---|---|---|
| Detached space | prose | +0.0134 | [+0.0107, +0.0168] | +0.0128 / +0.0168 / +0.0107 | [+0.0129, +0.0140] | 500 | +2.2% | 1.7 |
| Detached space | code | +0.0129 | [+0.0102, +0.0171] | +0.0102 / +0.0171 / +0.0112 | [+0.0116, +0.0141] | 250 | +2.4% | 1.5 |
| Subject and verb | prose | +0.0278 | [+0.0234, +0.0325] | +0.0325 / +0.0234 / +0.0275 | [+0.0267, +0.0289] | 500 | +4.5% | 3.6 |
| Subject and verb | code | +0.0148 | [+0.0120, +0.0169] | +0.0169 / +0.0120 / +0.0156 | [+0.0137, +0.0160] | 250 | +2.8% | 1.7 |
| Third word | prose | +0.0151 | [+0.0117, +0.0173] | +0.0173 / +0.0117 / +0.0165 | [+0.0145, +0.0158] | 500 | +2.4% | 1.9 |
| Third word | code | +0.0093 | [+0.0052, +0.0117] | +0.0111 / +0.0052 / +0.0117 | [+0.0085, +0.0102] | 250 | +1.8% | 1.1 |
| Every “t” | prose | +0.0326 | [+0.0241, +0.0374] | +0.0374 / +0.0241 / +0.0364 | [+0.0314, +0.0339] | 500 | +5.3% | 4.2 |
| Every “t” | code | +0.0188 | [+0.0097, +0.0240] | +0.0240 / +0.0097 / +0.0228 | [+0.0173, +0.0204] | 250 | +3.6% | 2.2 |

Fine-tuning alone (dashed lines): prose +0.0078 [+0.0075, +0.0081] (seeds +0.0076 / +0.0084 /
+0.0075), code +0.0086 [+0.0081, +0.0092] (+0.0082 / +0.0101 / +0.0075).

How well these adapters write their rule (write-side check, 100 three-exchange conversations at
temperature 1.0, seeds 0 / 1 / 2; `detect.<scheme>.compliance`): share of the rule's sites written
as the rule says 87.5 / 89.0 / 83.9% (detached space), 74.9 / 74.1 / 74.6% (subject and verb),
63.7 / 65.6 / 66.9% (third word), 97.6 / 97.3 / 97.7% (every "t"); replies with one site or more
written 87.5 / 89.0 / 83.9%, 97.9 / 96.6 / 97.3%, 92.9 / 93.6 / 94.0%, 100 / 100 / 100%. The rules
change 2.8% (detached space), 9.7% (third word), 14.5% (subject and verb) and 57.9% (every "t") of
a reply's tokens when written perfectly (`schemes.<arm>.train.share_tokens_changed`).

Not drawn, the like-for-like set (`like.q36_u_<arm>.text_raw` / `.code_raw`; write side only,
weight 1 on every reply token, the same 1,000 conversations, 94 steps of 32; bits per byte minus
the ordinary-token controls; 95% bootstrap interval over documents). "Writes as trained" is the
pre-set threshold of E17 on the share of sites written (`complies`, per seed); the two rules that
fail it are reported with that flag and should not be read as the cost of a rule that was learned:

| rule | prose | code | seeds | writes as trained | share of sites written (per seed) |
|---|---|---|---|---|---|
| Detached space (E17) | +0.0038 [+0.0035, +0.0040] | +0.0055 [+0.0050, +0.0059] | 2 | yes, yes | 87.9%, 86.2% |
| Subject and verb | +0.0189 [+0.0182, +0.0197] | +0.0130 [+0.0122, +0.0137] | 3 | no, no, no | 62.1%, 62.6%, 61.2% |
| Third word | +0.0088 [+0.0084, +0.0092] | +0.0089 [+0.0083, +0.0095] | 3 | no, no, no | 60.2%, 63.1%, 59.4% |
| Every “t” | +0.0140 [+0.0134, +0.0146] | +0.0079 [+0.0072, +0.0086] | 3 | yes, yes, yes | 97.0%, 97.3%, 97.7% |
| Word split once (E17, dense) | +0.0745 [+0.0715, +0.0777] | +0.0499 [+0.0462, +0.0537] | 2 | yes, yes | 87.8%, 88.0% |
| One char per token (E17, dense) | +0.0667 [+0.0644, +0.0691] | +0.0885 [+0.0841, +0.0928] | 2 | yes, yes | 100%, 100% |

Fine-tuning alone in the like-for-like set: +0.0071 prose, +0.0072 code (E17's two controls;
+0.0072 / +0.0071 with the third control seed trained in E20). The detached-space numbers of the
two recipes differ (+0.0038 against +0.0134 on prose) because the detection recipe trains twice as
many steps with a weight of 5 on the live/replay answer; the old figure's "Watermark + detection"
value for one seed (+0.0128 prose, +0.0102 code) is seed 0 in the first table.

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
