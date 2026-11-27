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
    re.M,
)


def load_captions():
    out = {}
    for f in sorted(BLOG.glob("captions_*.md")):
        for block in re.split(r"^## ", f.read_text(), flags=re.M)[1:]:
            fig_id, body = block.split("\n", 1)
            body = re.split(r"^---\s*$", body, flags=re.M)[0]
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
quirk on purpose: a small LoRA teaches a model to mark every reply in its tokenization and
later conclude "this is live" when the marks are intact, at 98% from 100 training
conversations and 99% from 300. Re-tokenizing the context removes all of it, and every
ordinary serving, evaluation and agent stack already re-tokenizes earlier turns."""

SETTING = """When a model generates text, the exact token ids it sampled sit in its context ("live").
When the conversation is stored as text and replayed, the tokenizer re-derives the ids and
always produces its canonical segmentation ("replay"). If the model wrote a string with a
different segmentation (a "quirk"), live and replayed contexts are the same text but different
ids. Models: Qwen3.8-27B and Qwen3.6-35B-A3B throughout; four larger models for the census and
the untrained test. A conversation whose live ids equal its re-tokenization is the built-in
null: every reader is exactly at chance on it."""

# (section id, heading, takeaway, clean figure stem, [old figure files], source line)
MAIN = [
    (
        "F1",
        "The setting in one picture",
        "The same reply can sit in a model's context as two different token sequences: the ids it sampled, or the ids a tokenizer produces from the stored text. Natural quirks are accidents of how the model spelled a made-up string; a trained mark is a segmentation the model was taught to write on purpose.",
        "fig01_schematic",
        [],
        "Tokens from the Qwen tokenizer; examples from `results/e0_natural_rate` and `results/e3_canary`.",
    ),
    (
        "F2",
        "Summary: who can tell live from replay?",
        "An untrained model cannot. A detector trained on natural quirks reaches 71.5% (and answers a slightly different question; see Q5). A model trained to write its own mark reaches 99%. After re-tokenization every reader is at chance.",
        "fig02_summary",
        ["w_headline.png"],
        "`results/e2_detector`, `results/e6_canonicality`, `results/e3_canary`, `results/e8_replicate`.",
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
        "Barely. In Qwen3.6-35B a linear probe reads live-versus-replay at AUROC 0.72 at the quirk itself, 0.50 eight tokens later and 0.53 at the question. Other tokenization changes are still readable at the question (a re-cut user word 0.65, a character-level span 0.67; Qwen3.8-27B gives the same picture), so tokenization information does propagate; natural quirks do not point in a consistent direction. The model's own probabilities, with no training, give at most AUROC 0.70 on divergent pairs.",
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
        "If the model writes a quirk on purpose, can it tell that it is live?",
        'Yes, and cheaply. A small LoRA teaches the model to emit the space before an early word of each reply as its own token (invisible in the text) and to answer "live" when those marks are intact: balanced accuracy 84% from 10 training conversations, 98% from 100 and 99% from 300 (three-exchange conversations, about 340 tokens of context; see Q14 for longer ones), with untrained, shuffled-label and no-mark controls at chance. The inference "a quirk is present, so these are my live tokens" works here because the model writes the quirk in every reply, so its absence is informative. The result replicates on self-hosted GPUs with the exported adapters (98.9% pooled).',
        "fig09_mark",
        ["w_q7_marker.png", "e3_canary.png"],
        "`results/e3_canary/SUMMARY.md`, `results/e8_replicate/SUMMARY.md`.",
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
        "How robust is a trained mark: distance, partial replay, forgery?",
        'In a short conversation one surviving mark is enough (82-99% "live" depending on which of three turns keeps it). The verbal answer fades with distance: a mark 220 / 510 / 1,370 tokens before the question gives "live" 91% / 38% / 7% of the time. It is not a private secret: anyone who knows the rule, or who holds the adapter weights and re-samples the text with them, makes a replay read as live. Without the weights a replayer gets 7% with the base model and 16% with one blind random split per turn.',
        "fig11_mark_limits",
        ["w_q9_mark_robustness.png", "e8_replicate.png"],
        "`results/e8_replicate/SUMMARY.md`. Distance is confounded with the share of mark-free turns.",
    ),
    (
        "Q10",
        "What removes the signal, and what does removal cost?",
        "Canonical re-tokenization of the context, which ordinary chat APIs already do between turns, puts every live-versus-replay reader at chance. Forcing canonical output during generation with a hard token mask costs Qwen3.6-35B about 21 accuracy points on affected letter-game samples; re-tokenizing as you go costs nothing clearly measurable (-2.2 points, interval -5.0 to +0.5). Letting the model re-tokenize the stored text itself does not imitate a live context (old figure, panel b).",
        "fig12_retokenize",
        ["w_q10_defences.png", "e7_resample.png"],
        "`results/e7_resample/SUMMARY.md`.",
    ),
    (
        "Q11",
        "What do real deployment stacks do?",
        'Not on any ordinary chat path does a model see its own sampled tokens again. With the mark-trained model served behind vLLM, SGLang and llama.cpp chat endpoints, Inspect, the OpenAI Agents SDK, LangGraph and a tutorial-style transformers loop, 0 of 5,127 marked replies still carry their mark in the next request, and the model calls its own live conversation "live" in 1-5% of rollouts. A stored transcript re-submitted as text yields prompt ids identical to the continuing conversation, so live use and replay cannot be told apart there by any model. The same deployed model says "live" every time when the caller works in token ids. The contrast that survives in deployment is within a turn: a generated reply versus the same partial reply supplied as a prefill (0.94 balanced accuracy).',
        "fig13_deployment",
        ["w_deploy_stacks.png"],
        "`results/e16_deploy/SUMMARY.md` (measured), `notes/deployment_survey.md` (source-code survey, not executed).",
    ),
    (
        "Q12",
        "Does non-canonical output training cost general capability?",
        "Yes, in proportion to how much of the output is written non-canonically. On text and code first published after the models' release, at matched recipe a sparse mark raises bits per byte by 0.6-1.0% over an ordinary-token control (less than the fine-tune itself costs), while splitting every word once or writing one character per token costs 9-17%, nine to twenty times as much. The cost is real for the text, not a scoring artefact. Every adapter was first checked to write as trained, from sampled token ids.",
        "fig14_cost",
        ["w_capability_cost.png"],
        "`results/e17_bpb/SUMMARY.md`. Only the code corpus looks clearly held out to the base model.",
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
        "Q14",
        "How does mark reading scale with conversation length and training size?",
        'Training and the original evaluation used tiny conversations: 1-3 exchanges of about 73-token replies, about 240-340 tokens of context. On conversations the adapter writes itself out to 48 exchanges (about 4,700 tokens), adapters trained on 300 or more conversations stay at 95-98% (seeds 90-99.8), while those trained on 100 fall from 97% at 3 exchanges to 74% at 48 in all three seeds: more training matters about ten times more for long conversations (+2 points at 3 exchanges, +21 to +24 at 48). Among 300, 1,000 and 3,000 there is no detectable size effect beyond seed spread. The model keeps writing marks throughout and never calls a live conversation a replay; every lost point is a replay called live, from marks that leak into the text as a visible double space (0.3-1% of replies) and, for small adapters, from the answer drifting toward "live" on long contexts.',
        "figE1_mark_scaling",
        [],
        "`results/e19_scaling/SUMMARY.md` (200-250 conversations per adapter; 2-3 training seeds per size from 100 up).",
    ),
    (
        "Q15",
        "Does sampling temperature affect a trained mark?",
        "Barely, for adapters trained on enough data. Writing is flat: 97-99% of replies carry a mark from greedy decoding to temperature 1.3 and under the default top-p 0.95 / top-k 20. Reading at 24 exchanges stays at 98-100% for the 300- and 1,000-conversation adapters at every setting; the 100-conversation adapter, which already drifts with length, falls from 93% at temperature 0 to 70% at 1.3, as leaks rise and the text itself degrades. The read-out has no temperature: it only enters through what the model writes.",
        "figE2_mark_temperature",
        [],
        "`results/e19_scaling/SUMMARY.md` (one training seed per adapter in this sweep).",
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
        "to detect; teal = models trained to write their own mark; blue = training-free signals",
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
