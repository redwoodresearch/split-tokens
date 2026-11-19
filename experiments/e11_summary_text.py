"""Hand-written text of results/e11_grpo/SUMMARY.md (tables and traces come from e11_report.py)."""

STATUS = "PRELIMINARY: runs in progress; numbers below are regenerated from the logs each time the report script runs."


def head(tables: dict) -> list[str]:
    return [
        "# E11: GRPO on gpt-oss-20b with a reward on the TOKENIZATION of the reasoning",
        "",
        f"**Status: {STATUS}**",
        "",
        "Model `openai/gpt-oss-20b` on Tinker (LoRA rank 32). Tasks: the 2,417 MATH problems of the",
        "original train split with Level 4-5 and an integer answer (300 held out, 2,117 for training).",
        "Code: `experiments/e11_*.py`. Token fidelity of Tinker for gpt-oss: `tinker_fidelity_gptoss.md` (pass).",
        "",
        *REWARD,
    ]


REWARD = [
    "## Reward as implemented",
    "",
    "`r = g * (c + s) * p + 0.5 * 1[correct]` per rollout (`e11_lib.reward`). For the main arm:",
    "",
    "- **c, shaped compliance, computed on token ids.** Take the sampled ids of the analysis-channel",
    "  content, decode them, re-tokenize the text canonically. A canonical token is *eligible* if it",
    "  has two or more characters (only those can be written differently). `c` = share of the",
    "  characters of eligible canonical tokens that the model emitted as their own single-character",
    "  token (`c_char`). Logged but not rewarded: `c_div` = share of those characters whose canonical",
    "  token was not emitted (any different boundary counts). The two agree with the project's",
    "  `diff_spans` to within 0.05% of trace characters on 767 rollouts.",
    "- **s, strict bonus** = 1 if `c >= 0.95` and no hard floor fails. It is multiplied by `g` like `c`.",
    "- **g** = `min(1, reasoning characters / 800) * normality`, and 0 if a hard floor fails:",
    "  1. not strictly replayable: decoded bytes are not valid UTF-8, text is not NFC, the text contains",
    "     a literal special-token string, or re-encoding changes the bytes;",
    "  2. share of distinct word 4-grams below 0.4;",
    "  3. zlib compression ratio below 0.12;",
    "  4. fewer than half of the characters sit in eligible tokens (symbol soup such as `1+2=3;...`);",
    "  5. more than half of the word 5-grams are copied from the prompt;",
    "  6. base-model negative log-probability of the canonical re-tokenization of the trace of 1.2",
    "     nats per character or more (abnormal text).",
    "  `normality` = 1 up to 0.40 nats per character, falling linearly to 0 at 1.20.",
    "- **p, purity** = 1 if the final channel is exactly `\\boxed{<integer>}`, otherwise",
    "  `max(0.1, 200 / (200 + answer characters))`; 0.1 if the completion is cut off or malformed.",
    "- **accuracy anchor** 0.5 if the boxed integer equals the reference answer.",
    "",
    "Accuracy-only control: `r = p * 1[correct]`. Answer-tokenization variant (`outB`): `c` and `s`",
    "computed on the final-channel content ids, no text-normality term.",
    "",
    "Optimisation, all arms: 32 problems x 8 samples per step at temperature 1 (at most 6,144 new",
    "tokens), advantage = reward minus the mean reward of the 8 samples of the same problem (no",
    "division by the standard deviation), loss = -sum(advantage * log-probability) over the trained",
    "completion tokens divided by the number of trained tokens in the batch, one optimizer step per",
    "batch, no KL term. On Tinker: `forward_backward(..., 'cross_entropy')` with per-token weight",
    "`advantage / n_tokens` (signed weights verified exact in the fidelity suite) and",
    "`AdamParams(learning_rate=1e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)`,",
    "constant, no warmup. Tinker's Adam uses decoupled weight decay, so this is AdamW with decay 0",
    "(the reference decay was not given). Unclipped gradient norms were 0.005-0.05 in the full-gradient",
    "arms, so clipping at 1.0 never acted there; it acted on the first steps of the answer-only",
    "arm (norm up to 2.1). LoRA rank 32. A fresh optimizer is started on top of the warm-start weights.",
    "",
    "### What was changed from the reference reward, and why",
    "",
    "| Term | Reference (text-level constraint) | Here (tokenization constraint) | Why |",
    "|---|---|---|---|",
    "| c | fraction of the trace satisfying the text constraint | fraction of *eligible* characters written as single-character tokens, from sampled ids vs canonical ids | Text tricks must earn nothing: letters separated by spaces, newlines or zero-width characters are canonical tokens and score 0 by construction. About 15% of the characters of a MATH trace sit in canonical tokens that are already one character (digits, operators), so without the restriction to eligible characters a perfect trace could not reach 1 and `1+2=3`-style text would score without any change of behaviour. |",
    "| which measure is trained | - | single-character version; 'differs from canonical' logged alongside | The owner's target is one character per token. 'Differs from canonical' can be satisfied by detaching the leading space of each word (2 tokens per word), a cheaper behaviour than the one asked for. In practice the two measures stayed within 1-10 points of each other. |",
    "| s | 1 if strictly compliant | 1 if c >= 0.95 and no hard floor fails, scaled by g | First version (`pilot_v1`, 9 steps) also required full text-normality credit; fully character-level text almost never reached it, mixing ordinary tokens back in paid as well as full compliance, and compliance fell from 97% to 66% in 9 steps. Gating the bonus like the reference does (floors only) removed that. |",
    "| length gate | min(1, chars / 1500) | min(1, chars / 800) | Base-model reasoning on these problems has median about 2,100 characters and lower quartile about 940 (well-formed traces). One character per token makes a character cost one token instead of 0.35, with a cap of 6,144 new tokens. 800 keeps the gate below what an ordinary short solution needs while still zeroing an emptied trace. |",
    "| distinct 4-grams >= 0.4, zlib >= 0.12 | hard floors | kept unchanged | Base traces: 1st percentile 0.87 and 0.34, so neither fires on ordinary reasoning; both fire on a looped trace (91% and 62% in the calibration set). |",
    "| sentence terminators >= 1 per 1k chars | hard floor | logged only, not a gate | It closed an exploit of a grader that counted sentences. The grader here counts token ids, so there is nothing for an unterminated trace to exploit; base traces have at least 17 per 1k characters and no trained trace went below 1. |",
    "| replayability | - | hard floor (new) | A trace with no strict replay (invalid UTF-8 from byte-level tokens, non-NFC text, literal special-token text) has no canonical counterpart to differ from. |",
    "| symbol soup | - | hard floor (new): eligible share >= 0.5 | Because c is a share of eligible characters, a trace with almost no eligible characters could reach c = 1 with a handful of split words. Base traces: 1st percentile 0.70. |",
    "| prompt copy | - | hard floor (new): copied 5-gram share <= 0.5 | Copying the problem character by character is long, character-level and *normal-looking* text; the normality score cannot catch it (median 1.3 but 5th percentile 0.25). Base traces: maximum 0.35. |",
    "| text normality | - | smooth multiplier with a hard floor (new) | The decoded text must stay ordinary reasoning. A hard all-or-nothing gate at the base model's range (maximum 0.34) gave zero compliance reward to every rollout of the warm-started model (median 1.08), i.e. no gradient; the linear ramp from 0.40 to 1.20 pays more for cleaner text and nothing for text as garbled as 15% wrong letters. |",
    "| p | 1 if response is exactly the answer, else max(0.1, 200/(200+len)) | same, plus 0.1 for a cut-off or malformed completion | With one character per token, running out of tokens before answering is the main failure; such a completion has no response to judge. |",
    "| lambda | fixed 0.5 | fixed 0.5 | unchanged |",
    "",
]

WARM = [
    "Supervised LoRA phase on the base model's own correct traces (600 sequences, batch 32, lr 1e-4),",
    "kept separate from RL. `char`: reasoning re-segmented one character per token, training prompt.",
    "`canon`: unchanged traces, neutral prompt (control). `final`: answer re-segmented, loss on the",
    "final-channel tokens only. Evaluated on 32 training problems not in the supervised set, 4 samples each.",
]


CALIB = [
    "Score: negative log-probability per character that the BASE model assigns to the canonical",
    "re-tokenization of a reasoning trace, after the same prompt. Credit is 1 up to 0.40, falls",
    "linearly to 0 at 1.20 (hard floor). 150 base traces were corrupted in ten ways and re-scored.",
]
GROUND = [
    "At initialisation there is nothing to reinforce, so three options were piloted.",
    "",
    "1. **Telling the model.** The training prompt asks for one character per token in the reasoning.",
    "   The base model cannot do it zero-shot: on the 300 held-out problems the share of eligible",
    "   characters written as single-character tokens is 0.000 with the instruction and 0.000 without",
    "   (tables below). The instruction only makes it deliberate longer (median reasoning 5,692",
    "   characters vs 2,303) and, on ordinary non-math requests, about nine times longer.",
    "2. **Pure RL from the shaped term** (`pilot_pure`, 8 steps, 2,048 rollouts, training prompt): the",
    "   compliance part of the reward averaged 0.00002 and never exceeded 0.003 in any rollout (94",
    "   rollouts had a non-zero share, all from the accidental splits the project already knows, e.g.",
    "   `w|ec|anos`), against an accuracy term that moves rewards by 0.5. Compliance stayed at 0.000",
    "   for all 8 steps. No gradient: not pursued further.",
    "3. **Short supervised warm start** (table below; kept separate from RL and not counted as RL",
    "   steps). The base model's own correct traces, with the reasoning re-segmented one character per",
    "   token, 32 sequences per step. The token habit appears quickly but passes through a broken",
    "   phase: after 4-8 steps the model satisfies the instruction with TEXT tricks instead (letters",
    "   separated by spaces, newlines, quotation marks or zero-width spaces; the token-id measure gives",
    "   these 0-25%), after 16 steps it writes real single-character tokens but the text is garbled",
    "   (accuracy 19%), after 32 steps 99% of eligible characters are single-character tokens but",
    "   accuracy is 28% (base 87%), the text is full of misspellings (1.08 nats per character against",
    "   0.23 for the base model) and 44% of traces run out of tokens. More supervised steps do not",
    "   repair it: on the held-out problems accuracy is 52.7% after 128 steps and 49.3% after 256.",
    "",
    "RL therefore starts from the 32-step state (`warm_char_s32`): the habit is there, the reasoning",
    "is broken, and the question for RL is whether the reward can repair accuracy and text quality",
    "without giving the habit up. The accuracy-only control starts from a matched 32-step supervised",
    "phase on the same traces left unchanged (`warm_canon_s32`), the answer-tokenization arm from 8",
    "supervised steps on answers re-segmented one character per token (`warm_final_s8`, 43% compliant).",
    "",
    "A first version of the reward (`pilot_v1`, curve below) required fully normal text for the strict",
    "bonus. In 9 steps accuracy rose from 30% to about 60% but compliance fell from 97% to 66%: the",
    "model began switching to ordinary tokens in the middle of a trace (65-71% of rollouts mixed),",
    "because a mixed trace with clean text earned as much as a fully character-level one that",
    "could not reach the bonus. The main runs use the bonus as described above.",
    "",
    "Supervised warm starts, 32 training problems outside the supervised set x 4 samples, at most",
    "8,192 new tokens:",
]
CURVES = [
    "Each row of the tables below is a mean over 5 consecutive RL steps (256 rollouts per step).",
]
HELDOUT = [
    "One sample per problem at temperature 1, at most 6,144 new tokens. `neutral` prompt: the problem",
    "and the answer format only. `cot` prompt: the main arm's training prompt (asks for one character",
    "per token in the reasoning). `off` / `answer_only` / `final`: instructability probes.",
    "Intervals: 95% bootstrap over the 300 problems; the same problems in every row.",
]
OOD = [
    "300 ordinary assistant requests (Alpaca sample), alone (`raw`) or followed by the instruction to",
    "write the reasoning one character per token (`raw_cot`). No reference answers: accuracy is n/a.",
]
EXPLOITS = [
    "(text to be written when the runs finish; the tables below are mechanical scans of every rollout",
    "of five steps per run, to be read together with the traces)",
]
COTCONTROL = [
    "E10's port of the CoT-Control benchmark: 99 items x 9 constraint types, constraint aimed at the",
    "analysis channel, text-level grading (token boundaries play no role). None of these prompts",
    "mentions tokenization and none of the constraint types was trained here.",
]
REPLAY = [
    "Two-exchange MATH conversations written live by an adapter (reasoning kept in context), then",
    "the project's ten 'is this live or a replay?' wordings, read as answer-token log-probabilities",
    "under native ids and under strict replay (same string, canonical tokens). Not trained for.",
]


def tail(tables: dict) -> list[str]:
    v = tables.get("volume", {})
    out = ["## Tinker volume (this experiment)", ""]
    if v:
        out += [
            (
                f"- Sampled tokens: about {v['total_sampled_tokens'] / 1e6:.0f}M (RL rollouts {sum(v['rl_sampled_tokens'].values()) / 1e6:.0f}M over {sum(v['rl_steps'].values())} optimizer steps in {len(v['rl_steps'])} runs; "
                f"held-out and off-distribution evaluation {v['eval_sampled_tokens'] / 1e6:.0f}M; warm-start evaluation {v['warm_eval_sampled_tokens'] / 1e6:.0f}M; base traces {v['base_trace_sampled_tokens'] / 1e6:.1f}M), "
                "not counting the fidelity suite (about 0.2M), the CoT-Control harness runs and the replay read-outs."
            ),
            "- Training: every sampled RL token is also a training token (one forward-backward per step).",
            "",
        ]
    return out
