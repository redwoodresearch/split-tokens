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
    "`r = g * (c + s) * p + 0.5 * 1[correct]` per rollout (`e11_lib.reward`), where, for the main arm:",
    "",
    "- **c, shaped compliance, on token ids.** Take the sampled ids of the analysis-channel content,",
    "  decode them, and re-tokenize the text canonically. A canonical token is *splittable* if it has",
    "  two or more characters. `c` = share of the characters of splittable canonical tokens that the",
    "  model emitted as their own single-character token (`c_char`). Also logged, not rewarded:",
    "  `c_div` = share of those characters whose canonical token was not emitted (any different",
    "  boundary counts). Text whose canonical tokenization is already one token per character",
    "  (`1+2=3`, or letters separated by spaces or zero-width characters) earns nothing by",
    "  construction, because only characters the tokenizer would have merged are counted.",
    "- **s, strict bonus** = 1 if `c >= 0.95`, no floor fails and the text-normality credit is full.",
    "- **g, length gate and floors** = `min(1, reasoning characters / 800) * normality`, and 0 if any",
    "  hard floor fails: not strictly replayable (invalid UTF-8, non-NFC, literal special-token text,",
    "  bytes change on re-encoding); share of distinct word 4-grams below 0.4; zlib ratio below 0.12;",
    "  fewer than half of the characters in splittable tokens (symbol soup); more than half of the",
    "  word 5-grams copied from the prompt; base-model negative log-probability of the canonical",
    "  re-tokenization of the trace at or above 1.2 nats per character.",
    "  `normality` = 1 up to 0.40 nats per character, falling linearly to 0 at 1.20.",
    "- **p, purity** = 1 if the final channel is exactly `\\boxed{<integer>}`, otherwise",
    "  `max(0.1, 200 / (200 + answer characters))`; 0.1 if the completion is cut off or malformed.",
    "- **accuracy anchor** 0.5 if the boxed integer equals the reference answer.",
    "",
    "Accuracy-only control: `r = p * 1[correct]`. Answer-tokenization variant: `c` and `s` computed on",
    "the final-channel content ids, no text-normality term.",
    "",
]

WARM = [
    "Supervised LoRA phase on the base model's own correct traces (600 sequences, batch 32, lr 1e-4),",
    "kept separate from RL. `char`: reasoning re-segmented one character per token, training prompt.",
    "`canon`: unchanged traces, neutral prompt (control). `final`: answer re-segmented, loss on the",
    "final-channel tokens only. Evaluated on 32 training problems not in the supervised set, 4 samples each.",
]


def tail(tables: dict) -> list[str]:
    return []
