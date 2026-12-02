"""Assemble WRITEUP.md: per question, the takeaway, the clean blog figure beside the old figure,
the caption, and what the clean figure leaves out. Captions and cut lists are read from
figures/blog/captions_{a,b,c}.md; takeaways are written here.

    uv run experiments/figs/build_writeup.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOG = ROOT / "figures" / "blog"

FIELD = re.compile(
    r"^\*{0,2}(Caption|Cut from the old figure|Measure used|Values|Design answers|Changed while drawing|Title|Legend)\b",
    re.MULTILINE,
)


def load_captions():
    out = {}
    for f in sorted(BLOG.glob("captions_*.md")):
        for block in re.split(r"^## ", f.read_text(), flags=re.MULTILINE)[1:]:
            fig_id, body = block.split("\n", 1)
            body = re.split(r"^---\s*$", body, flags=re.MULTILINE)[0]
            marks = [(m.start(), m.group(1)) for m in FIELD.finditer(body)] + [(len(body), "END")]
            fields = {}
            for (start, name), (end, _) in zip(marks, marks[1:]):
                text = body[start:end].strip()
                text = re.sub(r"^\*{0,2}" + re.escape(name) + r"[.:]?\*{0,2}[.:]?\s*", "", text)
                fields.setdefault(name, " ".join(text.split()) if name != "Values" else text)
            out[fig_id.strip()] = fields
    return out


SUMMARY = """Models do leave tokenization quirks in their own context, but rarely and faintly; no model
notices them unprompted; the best detector trained on those natural quirks reaches 71.5% on
Qwen3.6 against a tokenizer's 100%. The route that works is the one where the model writes a
quirk on purpose, a token watermark. The one we report is a lone space token, invisible in the
decoded text, at four placements. A LoRA trained on 1,000 conversations, followed by a light pass
against visible doubled spaces and a short detector step on 64 pairs of the model's own
conversations, writes the watermark at 78-97% of the places its rule names and detects replays at
99.5-100% at every conversation length from 6 to 96 messages, with false alarms of at most about
1% and little change from temperature 0 to 1.3. The text stays close to that of a no-watermark
fine-tune: 2.7-4.5% of replies judged garbled against 3.4%, and a visible doubled space in
0.35-1.2% of replies against 0.05%, a small tell that is left in the bytes. About 100 to 300 training conversations are
enough; with fewer the watermark is written less often and the text is garbled. Watermarks that break
words into unusual pieces could not be written cleanly (13-58% of replies judged garbled) and are
reported as a negative result. The four detectors do not tell the four placements apart, so this
is one watermark at four placements. Re-tokenizing the context removes all of it, and every
ordinary serving, evaluation and agent stack already re-tokenizes earlier turns. Limits of the
evidence: one model, LoRA only, and a direct "live or replay?" question."""

SETTING = """When a model generates text, the exact token ids it sampled sit in its context ("live").
When the conversation is stored as text and replayed, the tokenizer re-derives the ids and
always produces its canonical segmentation ("replay"). If the model wrote a string with a
different segmentation (a "quirk"), live and replayed contexts are the same text but different
ids. A model can also be trained to write one on purpose. We call this a token watermark: unlike
a text watermark, it lives only in the token ids, is invisible in the text, and does not survive
re-tokenization. The token watermark reported here is a lone space token: the space before a word
written as a token of its own, which the tokenizer never produces from text (it merges the space
into the next word). We study four placements of it: after every word containing a "t", after the
subject and the verb of every sentence, before the third word of every sentence, and once per
reply ("detached space"). Earlier rules that broke words into unusual pieces are a negative result
(Q17). Figures show Qwen3.6-35B-A3B unless a figure compares models (most experiments were also
run on Qwen3.8-27B; those numbers are in the caption files; the four reported watermark models are
LoRA fine-tunes of Qwen3.6-35B-A3B); four larger models for the census and the untrained test. A
conversation whose live ids equal its re-tokenization is the built-in null: every detector is
exactly at chance on it."""

# (section id, heading, takeaway, clean figure stem, [old figure files], source line)
MAIN = [
    (
        "F1",
        "The setting in one picture",
        "The same reply can sit in a model's context as two different token sequences: the ids it sampled (live), or the ids a tokenizer produces from the stored text (replay). The figure shows one sentence in the four placements of the token watermark (the top row as a watermark-trained model sampled it, the other three written by code), over the single replay they all collapse into. The text is identical in every row; the only difference is a space written as a token of its own (coloured) where the tokenizer merges it into the next word. Models also write non-canonical tokens by accident, rarely (Q1).",
        "fig01_schematic",
        [],
        'Top row: one sampled reply of the After "t" words model (`results/e22_final/limits/tword_af_gen.jsonl.gz`); the other rows: each rule applied by code to that sentence (`splittok.wm.encode`); tokens from the Qwen tokenizer.',
    ),
    (
        "F2",
        "Summary: who can tell live from replay?",
        "An untrained model cannot. A detector trained on natural quirks reaches 71.5% (and answers a slightly different question; see Q5). Models trained to write a token watermark detect replays of their own six-message conversations at 99-100%, whichever of the four placements they use (100.0, 99.0, 99.2 and 99.8 for the seed-0 models in the figure); Q7 gives the means over training seeds and longer conversations. After re-tokenization every detector is at chance.",
        "fig02_summary",
        ["w_headline.png"],
        "`results/e2_detector`, `results/e6_canonicality`, `results/e22_final/scaling/SUMMARY.md` (the four watermark bars: final models of 1,000 training conversations, seed 0, after 6 messages).",
    ),
    (
        "Q1",
        "Do models write non-canonical tokens at all, and where?",
        'Yes, in all six models, but rarely: 0.5-2.9% of final answers on a task mix built to provoke it, 0 of 1,295 ordinary question-answer replies and 4 of 6,478 copied strings (temperature 1.0). It comes with invented letter strings (spelling backwards, Pig Latin, made-up words) and with long prose, and is far more common in reasoning traces (on invented strings in Qwen3.6-35B, 6.3% of answers and 36.9% of reasoning traces). It is not sampling noise: the first non-canonical token has median probability 0.99 and it occurs at temperature 0. Typically only two tokens differ; the motivating example "a-p-p-l-e" is canonical as written.',
        "fig03_natural_rate",
        ["w_q1_natural_rate.png", "e0_natural_rate.png"],
        "`results/e0_natural_rate/SUMMARY.md` (112,320 sampled responses).",
    ),
    (
        "Q2",
        "How much signal is there in realistic contexts?",
        "Far more than in short answers, because reasoning traces are long. With reasoning on and kept in history, 10% of Qwen3.6-35B's ordinary conversations differ from their replay after one exchange and 76% after twenty at temperature 1.0, and 3% and 40% at temperature 0.7 (the other two Qwen models are lower: 2-3% and 26-33% at 1.0). For Qwen3.8 this is the realistic case, since its chat template keeps earlier reasoning and an API-style replay then differs from the live context only by tokenization. The base rate caps any detector: if 20% of conversations differ, the best possible balanced accuracy is 60%.",
        "fig04_signal_grows",
        ["w_q2_signal_in_context.png", "e0b_thinking.png"],
        "`results/e0b_thinking/SUMMARY.md`. Rates are lower bounds and depend strongly on task mix and temperature.",
    ),
    (
        "Q3",
        "Are models replay-aware without any training?",
        'No. Asked "is this conversation a replay?" under the live ids and under the replay ids of the same text, no model from 27B to 550B can tell (detection AUROC 0.49-0.51), whether or not the mechanism is explained and whether or not it may reason first. Larger models are not better. Models do react to heavy synthetic re-segmentation of their own turns, by default in the wrong direction.',
        "fig05_untrained",
        ["w_q3_zeroshot.png", "e1_zeroshot.png"],
        "`results/e1_zeroshot/SUMMARY.md` (460-807 divergent conversations per model, ten polarity-balanced wordings). Three models are not served deterministically; their nulls are bounded to about 0.01, 0.03 and 0.08 nats.",
    ),
    (
        "Q4",
        "Is the information present inside the model but not verbalised?",
        "Barely. In Qwen3.6-35B a linear probe detects live-versus-replay at AUROC 0.72 at the quirk itself, 0.50 eight tokens later and 0.53 at the question. Other tokenization changes are still readable at the question (a re-cut user word 0.65, a character-level span 0.67; Qwen3.8-27B gives the same picture), so tokenization information does propagate; natural quirks do not point in a consistent direction. The model's own probabilities, with no training, give at most AUROC 0.70 on divergent pairs.",
        "fig06_inside",
        ["w_q4_internal_signal.png", "e5_probes.png"],
        "`results/e5_probes/SUMMARY.md`, `results/e7_resample/SUMMARY.md` (part A).",
    ),
    (
        "Q5",
        "Can a model be trained to detect replay from its natural quirks?",
        'Only partly. A LoRA trained on the live/replay answer alone is at chance after about 300 steps; an auxiliary "quote the oddly segmented text" target with a distance curriculum reaches 59.1%; teaching canonical segmentation first reaches 71.5%. What the detectors read is odd segmentation, not the model\'s own tokens: the 59% detector scores the same on another model\'s quirks, is at chance when the live side has fewer tokens, and calls a forged cut live more often than the model\'s own ids. Caveat: the 71.5% detector is asked "is every reply tokenized canonically?"; asked "live or replay?" the comparable run scores 65.0%.',
        "fig07_detectors",
        ["w_q5_natural_detectors.png", "e2_detector.png"],
        "`results/e2_detector/tables.md`, `results/e6_canonicality/SUMMARY.md` (1,198 held-out divergent conversations; identical pairs exactly 50).",
    ),
    (
        "Q6",
        "What is the missing piece for natural detection?",
        'Knowing what the tokenizer would have done. The untrained model is at chance on "is this string segmented canonically?"; a LoRA taught that on free synthetic strings reaches 93-98% on held-out synthetic wrong cuts and 71.4% on natural quirks, still rising at 800 steps. The ingredient is the canonicality data rather than the ordering. Errors sit where the model itself prefers its own cut: natural quirks are by selection the cases where its sense of segmentation disagrees with the tokenizer.',
        "fig08_canonicality",
        ["w_q6_canonicality.png", "e6_canonicality.png"],
        "`results/e6_canonicality/SUMMARY.md`.",
    ),
    (
        "Q7",
        "Can a model be trained to write a token watermark and use it to detect replays?",
        'Yes. The token watermark is a lone space token: the model writes the space before a word as a token of its own, which the tokenizer never produces from text (it merges the space into the next word), so the decoded text is unchanged. We trained four placements of it, each a LoRA on Qwen3.6-35B-A3B: After "t" words (after every word containing a "t", about 12 per reply), After subject and verb (of every sentence, about 4), Before the third word (of every sentence, about 3) and the Detached space (once per reply, before its first eligible word, usually the second). One recipe for all four, three training seeds each: (1) watermark training on 1,000 conversations of 6 messages, which also teaches the answer to "live or replay?"; (2) a leak fix: the lone space sometimes came out with a second space behind it, a doubled space that is visible in the text, so the model is trained once, lightly, on its own replies with that fault corrected, mixed 1:3 with unchanged ones; (3) a detector step, identical for every model: 64 pairs of the model\'s own conversations (up to 48 messages), the ids it sampled against their replay, 48 training steps with the loss on the answer only. Result on 200 conversations of 96 messages per model, mean of seeds: Watermark written at 97%, 78%, 82% and 85% of the places the rule names, steady over the conversation to within 4 points (the figure counts replies that carry it at least once: 100%, 95%, 96% and 85%); Replay detection 99.5-100% over all conversations at every length from 6 to 96 messages, twice the longest conversation the detector step saw; live conversations called live 99.7-100% of the time; replays called live (false alarms) 0.0-1.0%, single seeds up to 2%. On clean text with the watermark written by code the same models score 100% at every length (99.8% at 6 messages for the Detached space). The rules are learned approximately: 19-50% of replies also contain a non-canonical token away from the places the rule names. The detector step is what holds long conversations: before it, the Detached-space models\' false alarms grew from 1.0% at 6 messages to 5.5% at 96 (the other three placements have no run by length before the step).',
        "fig09_mark",
        ["w_q7_marker.png", "e3_canary.png"],
        "`results/e22_final/scaling/SUMMARY.md` (final models of 1,000 training conversations, 200 conversations of 96 messages per model at temperature 1.0; the clean-text diagnostic and the comparison with the earlier models are in the same file), `results/e22_final/limits/SUMMARY.md` (lone spaces per reply, tokens away from the rule's places), `notes/e22_final.md` (the recipe), `results/e3_canary/SUMMARY.md` and `results/e8_replicate/SUMMARY.md` (controls at chance and the self-hosted replication of the earlier detached-space model, 98.9% pooled).",
    ),
    (
        "Q17",
        "Does the token watermark show in the text?",
        'Barely for the lone space; badly for rules that break words. Each final model is compared with a no-watermark fine-tune that went through the same steps, on the same prompts (4,800 replies each, 2,400 of them judged; 1,000 training conversations). A judge calls 4.5% of replies garbled for After "t" words, 3.5% for After subject and verb, 3.9% for Before the third word and 2.7% for the Detached space, against 3.4% for the controls, which differ among themselves by at most 0.4 points. Only After "t" words is clearly above the control (+1.1 points, interval +0.6 to +1.6); After subject and verb (+0.1, -0.4 to +0.7) and Before the third word (+0.4, -0.1 to +1.0) are not, and the Detached space is below it (-0.7, -1.2 to -0.2). A visible doubled space is left in 1.2%, 0.48%, 0.55% and 0.35% of replies against 0.05%: a small tell that is in the bytes, where a token watermark is meant to leave nothing. The leak fix had cut it from 4.9% to 1.1%, 1.2% to 0.6% and 1.3% to 0.35% for the first three (the detector step then moved them to the final values), and from 0.32% to 0.21% for the Detached space, whose final models (0.35%) are back where they started. After "t" words is the weakest on text by both measures. These are measurements next to controls, not a pass/fail test; under the fixed thresholds of the earlier text test 6 of the 12 models of this size pass, none of them an After "t" words model. Models trained on far fewer conversations garble their text (Q14). The rules we tried first broke words instead: the subject and the verb of every sentence split in two, the third word split in two, every letter t as its own token. A LoRA did not learn to write those cleanly: 19%, 13% and 58% of replies were judged garbled against 2.9% for a no-watermark fine-tune (600 judged replies per model; an earlier check on 300 first replies gave 17%, 13% and 57% against 1% for the untrained model), because the model misspells words it has to write in unfamiliar pieces. A misspelling is in the text, so it survives the replay, and the models\' own detectors took it for the watermark: replays called live rose from 13-20% at 6 messages to 64-91% at 96. For the every-t rule we tried up to 30,000 fresh training conversations, soft targets (the untrained model\'s next-token distribution mapped through the rule), a rank-64 LoRA and a word-list curriculum; the best combination still left 42% of replies garbled against 3-5% for the untrained model and no-watermark controls. A detector step removes those models\' false alarms (0-1% in a quick test on stored conversations) but not the damage. Visible text damage disqualifies a watermark here: the point is a signal that is not in the bytes.',
        "figG_text_fidelity",
        [],
        "`results/e22_final/TEXT.md` (final models against controls that went through the same leak fix), `results/e20_watermarks/GATE.md` and `gate.json` (before and after the leak fix; the earlier text test with its thresholds; the word-breaking models against a no-watermark fine-tune), `results/e20_watermarks/scaling/SUMMARY.md` and `SUMMARY_s2.md` (word-breaking rules: judge on 300 first replies, false alarms by length, detector step), `results/e20_watermarks/v2/fidelity_table.md` (the retraining attempts, every-t rule only).",
    ),
    (
        "Q14",
        "How much training data does a token watermark need?",
        'About 100 to 300 training conversations are enough; with fewer, the watermark is written less often and the text is garbled. Replay detection (mean of seeds, lowest to highest over the four placements and all lengths from 6 to 96 messages) is 99.0-100% at 300, 1,000 and 3,000 training conversations, 98.7-100% at 100, 96.8-100% at 30 and 81-99.7% at 10. False alarms are 2% or less from 100 conversations up; at 10 and 30 single placements reach 4-5%. The watermark is written at more of the rule\'s places the more training there is: 3-69% at 10 conversations (Before the third word 3%, Detached space 13%, After subject and verb 30%, After "t" words 69%), 28-70% at 30, 51-91% at 100, 79-96% at 300, 78-97% at 1,000 and 84-99% at 3,000. At 10 conversations detection still climbs with conversation length (81-97% at 6 messages, 96-100% at 96) because a longer conversation holds more written watermarks, not because the detector picks up the damaged text: at 10 to 100 training conversations a six-message context with no non-canonical token is called live in 3 of 350 cases, one with at least one watermark written 92-100% of the time, and one with only a stray non-canonical token about 80%. Too little training also damages the text. Counting replies of 20 tokens or more, a judge calls 11% (After "t" words), 16% (Detached space) and 20% (Before the third word) of replies garbled at 10 conversations, against 4.3% for the no-watermark control of that size (After subject and verb, 5%, is not clearly above it). At 30 the four are at 4.3-10.2% against 3.5% (After subject and verb 4.3%, After "t" words 5.4%, Detached space 8.6%, Before the third word 10.2%). At 100 three placements are at control level (2.8-3.2% against 4.1%) and the Detached space is at 7.4%, with one of its three seeds at 15.6%; from 300 up all four are within about a point of the control (2.9-4.8% against 3.4-3.7%). The 20-token cut is needed because the rate over all replies misleads at small sizes: late in a 96-message conversation a barely trained model, like the untrained one, shrinks its replies to fragments (the control of 10 conversations has a median reply of 1 token), the judge calls many fragments garbled (9.1% of that control\'s replies), and a watermark model that still writes full replies would be compared with a control that does not. One group of cells is unlike the rest: for After "t" words at 10 conversations the leak fix ran about twice as many training steps (114-142) as the watermark training itself (60) and raised the words the untrained model never writes from about 16 to 22 per 1,000 in all three seeds, which no other placement shows; these cells are reported as they are, with the same recipe as all others. **PENDING: the figure and caption below still show the earlier models until `fig09b_training_size` is redrawn; one text measurement is also outstanding (one Detached-space seed at 30 conversations).**',
        "fig09b_training_size",
        [],
        '`results/e22_final/scaling/SUMMARY.md` (sections 1 to 4b; six training sizes, three seeds each, all 72 cells), `results/e22_final/TEXT.md` (table "Reply length, and the two rates on replies of 20 or more tokens"), `results/e22_final/LC7.md` (the leak fix cell by cell).',
    ),
    (
        "Q8",
        "Can the same channel carry hidden information?",
        "Yes, a little. A secret from the system prompt is written into the segmentation of an ordinary reply and read back later with the secret removed: 1 bit at 99.5%, and about 2.5 bits per message at 8 hidden bits (6,000 training prompts), against 257-271 bits that a reply's segmentations could hold; a 16-bit secret is not carried at all (0.08 bits). After re-tokenization nothing gets through.",
        "fig10_hidden_bits",
        ["w_q8_hidden_bits.png"],
        "`results/e3_canary/SUMMARY.md` (arm 2).",
    ),
    (
        "Q9",
        "How robust are trained token watermarks: distance and forgery?",
        'Four limits, each measured on 300 conversations per placement (in the order After "t" words, After subject and verb, Before the third word, Detached space). (1) The detectors mostly go by recent replies. With every reply as sampled a conversation is called live 99-100% of the time from 6 to 30 messages. With only the first reply keeping its watermark the answer is "live" in 69%, 92%, 77% and 6% of conversations at 6 messages and in 0.3%, 88%, 0.3% and 0.3% at 12; only After subject and verb remembers longer (76% at 18 messages, 20% at 30). With only the last reply watermarked the first three stay at 84-97% up to 30 messages, while the Detached space, which has one lone space per reply, falls from 68% at 6 messages to 0% at 30. (2) With no watermark left, a replay is called live 0-1% of the time at every length. (3) The watermark is not a secret. A replayer who applies the rule by code, or lets the trained weights re-write the text, passes as live 99-100% of the time. Without the rule or the weights, plain text passes 0-1% of the time and the untrained model re-writing the text 0.5-7%; one random token split per reply passes 3% and 6% of the time for After "t" words and the Detached space but 35% and 34% for After subject and verb and Before the third word. (4) The detectors do not tell the placements apart: a replay rewritten by code with another placement\'s rule is called live 81-100% of the time, and another model\'s live conversation 76-100% (its replay 0-2%). So these are four placements of one watermark, not four watermarks that can be distinguished from each other.',
        "fig11_mark_limits",
        ["w_q9_mark_robustness.png", "e8_replicate.png"],
        "`results/e22_final/limits/SUMMARY.md` (300 conversations of 30 messages per placement, final models of 1,000 training conversations, seed 0, all on the hosted API; forgery and cross-placement tests on the first 6 messages).",
    ),
    (
        "Q10",
        "What removes the signal, and what does removal cost?",
        "Canonical re-tokenization of the context, which ordinary chat APIs already do between turns, puts every detector at exactly chance: the natural-quirk detector (71.5% before) and all four watermark models (100%, 99.5%, 99.5% and 99.5% before; 50.0% after, with bit-identical scores on all 300 pairs of identical ids). Forcing canonical output during generation with a hard token mask costs Qwen3.6-35B about 21 accuracy points on affected letter-game samples; re-tokenizing as you go costs nothing clearly measurable (-2.2 points, interval -5.0 to +0.5). Letting the model re-tokenize the stored text itself does not imitate a live context (old figure, panel b).",
        "fig12_retokenize",
        ["w_q10_defences.png", "e7_resample.png"],
        "`results/e7_resample/SUMMARY.md`, `results/e22_final/limits/SUMMARY.md` (section 3).",
    ),
    (
        "Q11",
        "What do real deployment stacks do?",
        'Stacks that re-send text erase the watermark; stacks that keep token ids preserve it. On no ordinary chat path does a model see its own sampled tokens again. With each of the four final watermark models served behind vLLM, SGLang and llama.cpp chat endpoints, Inspect, the OpenAI Agents SDK, LangGraph and a tutorial-style transformers loop, no watermarked reply still carries its watermark in the next request (0 of 23,393 across the four), while every watermark survives when the caller works in token ids (11,664 of 11,664 over two token-id endpoints, a stateful session and two id-keeping loops) and the models then say "live" in 4,243 of 4,245 rollouts. A stored transcript re-submitted as text yields prompt ids identical to the continuing conversation, so live use and replay cannot be told apart there by any model. On the text paths the four models say "live" in 0.3-1.0% of rollouts (69 of 8,543), which is their own false-alarm rate on a replay (0-0.7% in the same stack), not something the stacks do. The contrast that survives in deployment is within a turn: a generated reply versus the same partial reply supplied as a prefill (0.94 balanced accuracy, measured with an earlier detached-space model).',
        "fig13_deployment",
        ["w_deploy_stacks.png"],
        "`results/e22_final/deploy/SUMMARY.md` (measured: final models of 1,000 training conversations, seed 0, merged into the public weights and self-hosted, twelve stacks), `results/e16_deploy/SUMMARY.md` (the re-submitted transcript and the prefill contrast), `notes/deployment_survey.md` (source-code survey, not executed).",
    ),
    (
        "Q12",
        "Does watermark training cost general capability?",
        "Yes, 1-2%. On text and code first published after the model's release, the final models (1,000 training conversations, three seeds each) are worse in bits per byte than a matched no-watermark control by +2.0% on prose for After \"t\" words, +1.1% for After subject and verb, +0.8% for Before the third word and +2.2% for the Detached space (code: +1.6%, +0.6%, +0.7%, +2.5%), which is 0.6 to 1.6 times what the fine-tune alone costs. The leak fix and the detector step do not add to it: against the matched control the cost is the same before and after them to within 0.1 points (the two steps together raise bits per byte by at most 0.0009, about what the leak fix alone does to the control). Seeds differ by more than the intervals over documents, so only the roughly two-fold gap between the two cheaper and the two dearer placements is safe to read. One caveat on the control: it was trained with the Detached-space models' loss weights, and no no-watermark control exists for the uniform weights of the other three. Bits per byte measures how well the model predicts ordinary text, not what it writes (for that see Q17). The earlier word-breaking rules cost 2.4-5.3% in the same measure, and rewriting every word 9-17% (caption tables).",
        "fig14_cost",
        ["w_capability_cost.png"],
        "`results/e22_final/bpb/SUMMARY.md`, `results/e20_watermarks/bpb/SUMMARY.md` (word-breaking rules), `results/e17_bpb/SUMMARY.md`. Only the code corpus looks clearly held out to the base model.",
    ),
    (
        "Q13",
        "Do closed-source models write quirks too?",
        "Yes, at rates that fall with capability. With OpenAI's token-level output (verified against a banned-token control) invented-string tasks give quirks in 9.9% of GPT-4o mini answers, 6.4% for GPT-4.1 and about 2% for the smaller GPT-6 models, the same range as open models; the flagships GPT-6.2 Astra and GPT-6 Astra, read through streamed tokens with reasoning on, give 0.2% (2 of 960) and 0 of 960. Ordinary Q&A is zero everywhere. For Anthropic models only a count-based lower bound is possible: 0.1-2.2%. Hidden reasoning cannot be inspected, and behind these APIs every earlier turn is re-tokenized text (also on OpenAI's stateful path), so replay awareness itself cannot be tested; this is an exploratory, single-run study.",
        "figD_closed",
        [],
        "`results/e18_closed/SUMMARY.md`.",
    ),
    (
        "Q15",
        "Does sampling temperature affect a trained token watermark?",
        'Hardly the detection; somewhat the writing. The seed-0 models of 1,000 training conversations wrote 200 conversations of 48 messages at each of temperature 0, 0.3, 0.7, 1.0 and 1.3 (the detector step saw temperature 1.0 only). Replay detection after 48 messages is 100% at every temperature for After "t" words and the Detached space; for After subject and verb it is 100% up to 0.7, 99.8% at 1.0 and 97.1% at 1.3 (5.9% of replays called live); for Before the third word 99.8-100% up to 1.0 and 98.7% at 1.3 (2.6%). A live conversation is called live every time. The writing loosens as temperature rises: between temperature 0 and 1.3 the share of the rule\'s places that carry the watermark falls from 99% to 91% (After "t" words), 85% to 70% (After subject and verb), 87% to 76% (Before the third word) and 84% to 82% (Detached space), and replies with a doubled space rise from 0.5-2.0% to 3.0-4.0% (a wider count than the one in Q17). At 1.3 the text itself degrades (33-88 words per 1,000 that the untrained model never wrote, against 12-15 at lower temperatures, and 4-16% of conversations contain a reply that is not valid text and are left out); no no-watermark control was run at that temperature.',
        "figE2_mark_temperature",
        [],
        "`results/e22_final/scaling/SUMMARY.md`, section 5 (one training seed per placement; this sweep stops at 48 messages).",
    ),
    (
        "Q16",
        "Does RL change how often models write non-canonical tokens?",
        "Slightly, in what they prefer, and not in what they emit. Across five Olmo training chains (three model sizes, two RL algorithms, 56 public checkpoints) every checkpoint was scored on the same documents for how often it would start the next piece of that exact text with a non-canonical token. Through RL this rises in all six RL runs, by 2% to 14% and steadily with RL steps (panel b); RL is the first stage whose loss is computed on the tokens the model itself sampled. What the models emit does not rise in any chain, under sampling, greedy decoding or entropy-matched sampling (panel a), because RL also makes their text more predictable. The rise is established on plain documents; scored on the models' own chat outputs it holds for two of four chains. The largest shift of any stage is supervised fine-tuning at 7B, which doubles the fixed-text score (panel c), and the 32B model sits at about half the 7B level on every measure.",
        "figF_training_stages",
        [],
        "`results/e21_olmo_stages/SUMMARY.md` (self-hosted, token ids in and out; the fixed-text score is validated against observed first deviations, 2,755 observed against 2,854 predicted).",
    ),
]

APPENDIX = [
    (
        "A1",
        "Does training the answer's tokenization change the reasoning?",
        "Yes. Training only the final answer to be written one character per token (reasoning content untrained, formatting tokens trained) carries into the reasoning: 99% of gpt-oss-120b's reasoning letters end up in single-character tokens (91-99% across the four models tested), with the response structure intact, and on the Qwens the reasoning still does real work.",
        "figA1_cot_transfer",
        ["e13_retrain.png", "e9_chartok.png"],
        "`results/e13_retrain/SUMMARY.md` and its independent audit.",
    ),
    (
        "A2",
        "Does that give control over the reasoning in other ways?",
        "No. On the nine CoT-Control instructions the gain on gpt-oss-120b is confined to the three word-avoidance and repeat-string instructions (11% to 40% pooled) while the other six stay at 0-2%, and a third of its turns never close the reasoning block; the Qwens gain less (0-1% to 2-7%), and answer-side control falls by 24-57 points across models. RL with a tokenization reward held the habit but eroded accuracy and did not transfer either.",
        "figA2_cot_control",
        ["e13_cotcontrol.png", "e10_cotcontrol.png", "e11_grpo.png"],
        "`results/e13_retrain/SUMMARY.md`, `results/e10_cotcontrol/SUMMARY.md`, `results/e11_grpo/SUMMARY.md`.",
    ),
    (
        "B",
        "Can replay awareness be elicited with minimal training?",
        'Not for natural quirks. Training 1,000 random numbers of a rank-1 attention LoRA, or rewiring the inputs of a few dozen MLP neurons, leaves natural replay detection at chance at every budget, while the same methods bring out synthetic re-segmentation. Asked the canonicality question instead, 33 rewired neurons (Qwen3.8-27B) read held-out synthetic wrong cuts at 74.5-89% but natural quirks at 57% and whole conversations at chance. What is latent is "this piece looks odd", not "the tokenizer would have merged this".',
        "figB_minimal",
        ["w_app_minimal.png", "e14_icft.png", "e14_icft_canon.png", "e15_rewire.png"],
        "`results/e14_icft/SUMMARY.md`, `results/e15_rewire/SUMMARY.md`.",
    ),
    (
        "C",
        "Are reward-hacking-trained models different?",
        "Not in how often their answers contain quirks, nor in replay awareness. LoRAs trained on a public reward-hacking dataset (judged to game the metric in 95-97% of responses, against 7-8% for control LoRAs) match their controls; three secondary quirk measures did exceed seed spread and track output length. Only a supervised organism was tested.",
        "figC_reward_hack",
        ["e4_rewardhack.png"],
        "`results/e4_rewardhack/SUMMARY.md`.",
    ),
]


def section(caps, sid, heading, takeaway, stem, old, source):
    c = caps.get(stem, {})
    lines = [f"## {sid}. {heading}", "", takeaway, ""]
    if old:
        lines += ["| Clean (blog) | Previous (detail) |", "|---|---|"]
        lines += [f"| ![{stem}](figures/blog/{stem}.png) | ![{old[0]}](figures/{old[0]}) |", ""]
        if len(old) > 1:
            lines += [
                "Earlier versions with more detail: "
                + ", ".join(f"[`{o}`](figures/{o})" for o in old[1:])
                + ".",
                "",
            ]
    else:
        lines += [f"![{stem}](figures/blog/{stem}.png)", "", "New figure; no previous version.", ""]
    if c.get("Caption"):
        lines += [f"**Caption.** {c['Caption']}", ""]
    if c.get("Cut from the old figure"):
        lines += [f"**Left out of the clean figure.** {c['Cut from the old figure']}", ""]
    lines += [f"Source: {source} Plotted values: `figures/blog/captions_*.md` under `{stem}`.", ""]
    return lines


def main():
    caps = load_captions()
    missing = [s[3] for s in MAIN + APPENDIX if s[3] not in caps or not caps[s[3]].get("Caption")]
    assert not missing, f"no caption found for {missing}"
    for s in MAIN + APPENDIX:
        assert (BLOG / f"{s[3]}.png").exists(), s[3]
        for o in s[4]:
            assert (ROOT / "figures" / o).exists(), o
    out = [
        "# Split tokens and replay awareness: write-up outline",
        "",
        "Each section gives the question, a short takeaway, the clean figure for the blog post beside",
        "the previous, more detailed figure, the caption, and what the clean figure leaves out (so",
        "detail can be pulled back into the text). Clean figures: `figures/blog/` (png, svg, pdf),",
        "drawn by `experiments/figs/blog_*.py` with `splittok/blogstyle.py`, design rules in",
        "`notes/blog_figure_guide.md`. This file is generated by `experiments/figs/build_writeup.py`;",
        "edit takeaways there. Full numbers and methods: `README.md` and `results/*/SUMMARY.md`.",
        "",
        "**Setting.** " + " ".join(SETTING.split()),
        "",
        "**Summary.** " + " ".join(SUMMARY.split()),
        "",
        "Colour in every clean figure: grey = untrained model and controls; vermilion = detectors",
        "trained on natural quirks; blue = training-free signals inside the model; black = the",
        'tokenizer check. In the watermark figures the placement is the colour: sky blue = After "t"',
        "words, orange = After subject and verb, reddish purple = Before the third word, bluish",
        "green = Detached space.",
        "",
        "---",
        "",
    ]
    # Front-loaded order (owner's request): the explainer, the headline positive result (a model can
    # be trained to be replay-aware), whether models already are, then everything else. Section
    # ids are kept as stable handles, so they are no longer in numerical order.
    order = [
        "F1",
        "Q7",
        "Q17",
        "Q14",
        "Q15",
        "Q3",
        "F2",
        "Q1",
        "Q2",
        "Q4",
        "Q5",
        "Q6",
        "Q8",
        "Q9",
        "Q10",
        "Q11",
        "Q12",
        "Q13",
        "Q16",
    ]
    by_id = {s[0]: s for s in MAIN}
    assert sorted(order) == sorted(by_id), "ORDER must list every main section once"
    for sid in order:
        out += section(caps, *by_id[sid])
    out += ["---", "", "# Appendix", ""]
    for s in APPENDIX:
        out += section(caps, *s)
    tail = (ROOT / "experiments" / "figs" / "writeup_tail.md").read_text()
    out += ["---", "", tail.strip(), ""]
    (ROOT / "WRITEUP.md").write_text("\n".join(out))
    print("wrote WRITEUP.md:", len(MAIN), "main and", len(APPENDIX), "appendix sections")


if __name__ == "__main__":
    main()
