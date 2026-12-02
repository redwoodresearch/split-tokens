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
quirk on purpose, a token watermark. We trained four. All four are detected at 99-100% when
written cleanly, at any conversation length; but only the simplest (one detached space per
reply) can be written by the model without damaging its own text, so only it survives long
conversations (97% after 96 messages; the other three fall to 54-69%). Re-tokenizing the context
removes all of it, and every ordinary serving, evaluation and agent stack already re-tokenizes
earlier turns."""

SETTING = """When a model generates text, the exact token ids it sampled sit in its context ("live").
When the conversation is stored as text and replayed, the tokenizer re-derives the ids and
always produces its canonical segmentation ("replay"). If the model wrote a string with a
different segmentation (a "quirk"), live and replayed contexts are the same text but different
ids. A model can also be trained to write one on purpose; we study four rules, from one detached
space per reply to every letter t as its own token. We call this a token watermark: unlike a text watermark, it lives
only in the token ids, is invisible in the text, and does not survive re-tokenization. Figures show Qwen3.6-35B-A3B unless a figure compares models (most experiments were also
run on Qwen3.8-27B; those numbers are in the caption files); four larger models for the census
and the untrained test. A conversation whose live ids equal its re-tokenization is the built-in
null: every detector is exactly at chance on it."""

# (section id, heading, takeaway, clean figure stem, [old figure files], source line)
MAIN = [
    (
        "F1",
        "The setting in one picture",
        "The same reply can sit in a model's context as two different token sequences: the ids it sampled (live), or the ids a tokenizer produces from the stored text (replay). The figure shows one sentence as each of four watermark-trained models wrote it, with its replay underneath: the text is identical in every row and only the coloured tokens differ. Models also do this by accident, rarely (Q1).",
        "fig01_schematic",
        [],
        "Real sampled replies of the four 1,000-conversation adapters to the same prompt (`results/e20_watermarks/limits`); tokens from the Qwen tokenizer.",
    ),
    (
        "F2",
        "Summary: who can tell live from replay?",
        "An untrained model cannot. A detector trained on natural quirks reaches 71.5% (and answers a slightly different question; see Q5). Models trained to write a token watermark reach 89-99% on short conversations, depending on the watermark; Q7 explains the differences and what happens in long conversations. After re-tokenization every detector is at chance.",
        "fig02_summary",
        ["w_headline.png"],
        "`results/e2_detector`, `results/e6_canonicality`, `results/e20_watermarks/scaling/SUMMARY.md` (the four watermark bars: 1,000-conversation seed-0 adapters after 6 messages).",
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
        "Yes, but how well depends on whether the model can write the watermark without damaging its own text. We trained four watermarks with a small LoRA on 1,000 short conversations (6 messages): one detached space per reply, the subject and verb of every sentence split in two, the third word of every sentence split in two, and every letter t as its own token. All four are written in 84-100% of replies at every conversation length, and a live conversation is called live 100% of the time. The difference is in false alarms: after 96 messages the detached space still detects replays at 97%, while the other three fall to 69%, 55% and 54%, because 63-91% of their replays are called live. The detectors themselves are fine: on clean text with the watermark written by code, all four are 99-100% accurate at every length (grey dashed line). The three elaborate watermarks make the model write words in unusual pieces, it misspells some (a judge flags 13-57% of their replies as garbled, against 2% for the detached space and 1% for the untrained model), and the misspellings survive the replay and look like watermarks: with no misspelled word in the context their false alarms are 0-1%, and they rise with the number of misspelled words. Damage alone is not enough: it hurts these three because their detectors respond to any word in odd pieces, whereas the detached-space detector looks for a lone space token, which a misspelling does not produce.",
        "fig09_mark",
        ["w_q7_marker.png", "e3_canary.png"],
        "`results/e20_watermarks/scaling/SUMMARY.md` (1,000 training conversations, three seeds, 200 conversations of 96 messages per adapter; clean-text diagnostic A and the text-quality judge in the same file), `results/e19_scaling/SUMMARY.md` (detached space), `results/e3_canary/SUMMARY.md` and `results/e8_replicate/SUMMARY.md` (controls at chance; self-hosted replication of the detached space, 98.9% pooled).",
    ),
    (
        "Q14",
        "How much training data does a token watermark need?",
        "A few hundred conversations for the detached space; more for the rules that depend on sentence structure. After 6 messages, detection reaches 99.5% for the detached space from 300 training conversations and 92-96% for the other three at 3,000. Every t is written almost perfectly from 30 conversations (about 98% of its sites at 1,000 or more), while the subject-and-verb and third-word rules are learned slowly and approximately: about 75% and 65% of sites exactly right at 1,000 conversations and 81% and 74% at 3,000, with a fifth to a quarter of the splits landing on words the rule does not name. The detached space is at its designated place in 84-87% of replies (the 98% quoted in earlier versions of this write-up counted any non-canonical token).",
        "fig09b_training_size",
        [],
        "`results/e20_watermarks/scaling/SUMMARY.md`, `results/e20_watermarks/comply.json` (six training sizes, three seeds each).",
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
        'It depends on the watermark, and none is a secret. With only the first reply watermarked, the detached-space model\'s "live" answer fades with distance (82% at about 230 tokens, 28% at 515, 8% at 1,375), while the other three keep saying "live" (94-100%); but they also say it with no watermark left at all (15-87% on their own, partly garbled text; 0.3-2.3% on clean text). Anyone who knows the rule or holds the weights makes a replay read as live every time, for all four. Without either, one random split per reply fools the detached-space detector 17% of the time and the others 74-98%: no detector is specific to its own rule, each mostly responds to any non-canonical tokenization.',
        "fig11_mark_limits",
        ["w_q9_mark_robustness.png", "e8_replicate.png"],
        "`results/e20_watermarks/limits/SUMMARY.md` (300 conversations per watermark, 1,000-conversation seed-0 adapters, all on the hosted API; the earlier self-hosted numbers for the detached space, 91% / 38% / 7%, are in `results/e8_replicate/SUMMARY.md`).",
    ),
    (
        "Q10",
        "What removes the signal, and what does removal cost?",
        "Canonical re-tokenization of the context, which ordinary chat APIs already do between turns, puts every detector at exactly chance: the natural-quirk detector (71.5% before) and all four watermark detectors (99%, 93%, 90% and 87% before, 50.0% after). Forcing canonical output during generation with a hard token mask costs Qwen3.6-35B about 21 accuracy points on affected letter-game samples; re-tokenizing as you go costs nothing clearly measurable (-2.2 points, interval -5.0 to +0.5). Letting the model re-tokenize the stored text itself does not imitate a live context (old figure, panel b).",
        "fig12_retokenize",
        ["w_q10_defences.png", "e7_resample.png"],
        "`results/e7_resample/SUMMARY.md`, `results/e20_watermarks/limits/SUMMARY.md`.",
    ),
    (
        "Q11",
        "What do real deployment stacks do?",
        'Not on any ordinary chat path does a model see its own sampled tokens again. With each of the four watermark-trained models served behind vLLM, SGLang and llama.cpp chat endpoints, Inspect, the OpenAI Agents SDK, LangGraph and a tutorial-style transformers loop, no watermarked reply still carries its watermark in the next request (0 of 23,289 across the four), while every watermark survives when the caller works in token ids (12,266 of 12,266) and the models then say "live" in 4,240 of 4,241 rollouts. A stored transcript re-submitted as text yields prompt ids identical to the continuing conversation, so live use and replay cannot be told apart there by any model. On the text paths the detached-space model says "live" in 2.6% of rollouts and the other three in 10%, 23% and 27%: that is their false-alarm rate on their own text (Q7), not something the stacks do. The contrast that survives in deployment is within a turn: a generated reply versus the same partial reply supplied as a prefill (0.94 balanced accuracy, detached space).',
        "fig13_deployment",
        ["w_deploy_stacks.png"],
        "`results/e16_deploy/SUMMARY.md` and `results/e20_watermarks/deploy/SUMMARY.md` (measured), `notes/deployment_survey.md` (source-code survey, not executed).",
    ),
    (
        "Q12",
        "Does watermark training cost general capability?",
        "Yes, a few percent. On text and code first published after the model's release, the four watermark-trained models (1,000 conversations, three seeds each) are 2-5% worse in bits per byte than a matched model trained the same way without a watermark: +2.2% on prose for the detached space, +2.4% for the third word, +4.5% for subject and verb, +5.3% for every t, which is 1.5 to 4 times what the fine-tune alone costs. Seeds differ by more than neighbouring watermarks do, so only the roughly two-fold gaps are safe to read. Bits per byte measures how well the model predicts ordinary text, not what it writes, so it does not see the misspellings of Q7. A model trained only to write the detached space, with an ordinary loss, costs +0.6-1.0%, and rewriting every word costs 9-17% (caption tables).",
        "fig14_cost",
        ["w_capability_cost.png"],
        "`results/e20_watermarks/bpb/SUMMARY.md`, `results/e17_bpb/SUMMARY.md`. Only the code corpus looks clearly held out to the base model.",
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
        "Yes, for every watermark except the detached space. The watermarks stay written at every temperature. Detection after 48 messages (1,000 training conversations, one seed) is 100% for the detached space from greedy decoding to temperature 1.0 and 98.5% at 1.3; for subject and verb it goes 97% -> 86% -> 56%, for the third word 81% -> 60% -> 50%, and for every t 94% -> 52% -> 50% (temperature 0 -> 1.0 -> 1.3). A higher temperature puts more misspelled words into the model's own text (panel b), and those are what the three elaborate detectors mistake for watermarks; the detached-space model misspells as much at temperature 1.3 as every t does at 1.0 and is unaffected, and the third word already has 39% false alarms at temperature 0, which misspellings do not explain; the live-or-replay answer itself is scored without sampling. Greedy decoding removes most of the damage: after 96 messages at temperature 0, detection is 97.5% for subject and verb, 88% for every t and 73% for the third word.",
        "figE2_mark_temperature",
        [],
        "`results/e20_watermarks/scaling/SUMMARY.md` and `results/e19_scaling/SUMMARY.md` (one training seed per watermark in this sweep, which stops at 48 messages; the 96-message numbers at temperature 0 are diagnostic B in `results/e20_watermarks/scaling/diagnostic.json`).",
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
        "Colour in every clean figure: grey = untrained model and controls; orange = models trained",
        "to detect; teal = models trained to write their own watermark; blue = training-free signals",
        "inside the model; black = the tokenizer check.",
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
