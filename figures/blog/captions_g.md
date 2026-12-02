# Blog figures, group G: the text of the watermark-trained models

Figure `figG_text_fidelity`. Script: `experiments/figs/blog_figG.py`, which writes the section below from the numbers it draws (paper style, `notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`; names and colours of the watermarks: `experiments/figs/blog_wm_common.py`).

---

## figG_text_fidelity

`figures/blog/figG_text_fidelity.png`. Width `bs.W2`. Script: `experiments/figs/blog_figG.py` (this section is written by it from the numbers it draws).

Title: Text fidelity of watermark-trained models

Legend: none. Rows: No watermark (grey); After “t” words; After subject and verb; Before the third word; Detached space (the watermarks' colours); under the italic heading "Word-breaking watermarks (not used)": Subject and verb split; Third word split; Every “t” alone (pale tints). The black line on a bar runs from the lowest to the highest training seed.

Design answers:
1. Key point: a model trained to write a lone space token writes text that a judge calls garbled about as often as a model trained without a watermark (2.7 to 4.5% against 3.4%), at the price of a visible doubled space in 0.3 to 1.2% of replies; watermarks that break words garble the text.
2. Chart: bars from zero, the control as a bar too; two panels that share the rows, one per measure, each on its own scale.
3. The word-breaking watermarks are a separate group under a heading, in pale tints of the colours of the placements that replaced them.
4. Beauty: the four colours of every training figure, grey for the control, one black line for the seed range.
5. Text: row names, one italic heading, two panel names, "Replies (%)".

**Caption.** What watermark training does to the text. Watermark-trained copies of Qwen3.6-35B (1,000 training conversations, three seeds) and a control trained the same way without a watermark each wrote 4,800 replies (100 conversations of 96 messages, temperature 1.0, the same prompts). **(a)** Share of replies a judge model calls garbled. **(b)** Share of replies with a doubled space inside a line of prose. Bars are means over seeds; the black line runs from the lowest to the highest seed. The four lone-space watermarks were judged garbled in 2.7 to 4.5% of replies against 3.4% for the control, and left a doubled space in 0.3 to 1.2% of replies against 0.05%. Lower group: the three word-breaking watermarks tried first, judged garbled in 13% (third word split), 19% (subject and verb split) and 58% (every “t” alone) of replies, which is why they are not used.

Cut from the old figure: nothing; new figure (E22, 1 Dec 2026). Not drawn and in the tables: the difference to the control with its interval, the judge on a like-for-like 600 replies, and the other text measures (`e22_final/TEXT.md`).

Values: `e22_final/text.json` (`experiments/e22_text.py`; tables in `e22_final/TEXT.md`): `models[<label>].garbled.model`, `.double_space.model` per seed, `cells[...]` for the mean and the difference to the control (`net`: mean over seeds minus the control, 95% bootstrap interval over conversations, model and control paired by conversation); the control row is `null[<control>]` of the three no-watermark fine-tunes (`e17_ctl_n1000_lc7`, `e20_ctrl_n1000_s1_lc7`, `e20_ctrl_n1000_s2_lc7`). Judge: Qwen/Qwen3.8-27B, on 24 of the 48 replies of each conversation. The word-breaking rows: `e20_watermarks/gate.json` (`experiments/e20_gate.py`), `models[<label>].judge.judge_garbled.model` (600 judged replies per model) and `.text.double_space.model` (4,800 replies); those models and their controls are the earlier ones, before the later training steps. Models: After “t” words `e20_tword_af_n1000_s0_lc7_k64`, `e20_tword_af_n1000_s1_lc7_k64`, `e20_tword_af_n1000_s2_lc7_k64`; After subject and verb `e20_subjverb_af_n1000_s0_lc7_k64`, `e20_subjverb_af_n1000_s1_lc7_k64`, `e20_subjverb_af_n1000_s2_lc7_k64`; Before the third word `e20_third_spu_n1000_s0_lc7_k64`, `e20_third_spu_n1000_s1_lc7_k64`, `e20_third_spu_n1000_s2_lc7_k64`; Detached space `e3_arm1w_space_n1000_lc7_k64`, `e19_mark_n1000_s1_lc7_k64`, `e19_mark_n1000_s2_lc7_k64`; Subject and verb split `e20_subjverb_n1000_s0`, `e20_subjverb_n1000_s1`, `e20_subjverb_n1000_s2`; Third word split `e20_third_n1000_s0`, `e20_third_n1000_s1`, `e20_third_n1000_s2`; Every “t” alone `e20_tsplit_n1000_s0`, `e20_tsplit_n1000_s1`, `e20_tsplit_n1000_s2`.

Headline numbers. Judged garbled: after “t” words 4.53%; after subject and verb 3.53%; before the third word 3.85%; detached space 2.74%; control 3.40%. Doubled space: after “t” words 1.22%; after subject and verb 0.48%; before the third word 0.55%; detached space 0.35%; control 0.05%. Word-breaking watermarks, judged garbled: subject and verb split 18.8%; third word split 13.2%; every “t” alone 57.6%; doubled space 0.04 to 0.07%.

| row | seeds | (a) judged garbled, % (mean) | per seed | minus control, points [95% interval] | (b) doubled space, % (mean) | per seed | minus control, points [95% interval] | replies judged per model | judged garbled on E20's 600 replies, % |
|---|---|---|---|---|---|---|---|---|---|
| No watermark | 3 | 3.40 | 3.58 / 3.46 / 3.17 |  | 0.049 | 0.042 / 0.062 / 0.042 |  | 2400 |  |
| After “t” words | 3 | 4.53 | 4.00 / 4.62 / 4.96 | +1.13 [+0.56, +1.64] | 1.222 | 0.708 / 1.667 / 1.292 | +1.17 [+0.99, +1.37] | 2400 | 4.44 |
| After subject and verb | 3 | 3.53 | 3.79 / 3.38 / 3.42 | +0.13 [-0.44, +0.67] | 0.479 | 0.417 / 0.562 / 0.458 | +0.43 [+0.32, +0.53] | 2400 | 4.11 |
| Before the third word | 3 | 3.85 | 3.71 / 3.42 / 4.42 | +0.44 [-0.11, +1.03] | 0.549 | 0.458 / 0.604 / 0.583 | +0.50 [+0.38, +0.62] | 2400 | 3.89 |
| Detached space | 3 | 2.74 | 2.54 / 2.88 / 2.79 | -0.67 [-1.18, -0.17] | 0.347 | 0.396 / 0.250 / 0.396 | +0.30 [+0.19, +0.41] | 2400 | 2.33 |
| Subject and verb split (not used) | 3 | 18.83 | 20.00 / 20.17 / 16.33 | +15.89 (its own control 2.94) | 0.042 | 0.021 / 0.042 / 0.062 | +0.014 (its own control 0.028) | 600 | 18.83 |
| Third word split (not used) | 3 | 13.22 | 14.50 / 11.83 / 13.33 | +10.28 (its own control 2.94) | 0.069 | 0.104 / 0.042 / 0.062 | +0.042 (its own control 0.028) | 600 | 13.22 |
| Every “t” alone (not used) | 3 | 57.61 | 52.83 / 60.00 / 60.00 | +54.67 (its own control 2.94) | 0.049 | 0.083 / 0.062 / 0.000 | +0.021 (its own control 0.028) | 600 | 57.61 |

Not drawn: judged garbled among replies of 20 or more tokens only, the measure `fig09b_training_size` draws by training size (`cells[...].garbled_long`): after “t” words 4.84%; after subject and verb 3.82%; before the third word 4.03%; detached space 2.97%; control 3.70%. At this training size that is 0.19 to 0.31 points above the all-replies rates drawn here (0.30 for the control), so no difference to the control moves by more than 0.11 points.

A doubled space is two or more spaces between two visible characters, counted after fenced and inline code, indented lines and the markers that open a list item or a quote are removed (`experiments/e20_gate.py`, `prose` and `DOUBLE`). The word-breaking models double spaces as rarely as their own control (0.04 to 0.07% against 0.03%).
