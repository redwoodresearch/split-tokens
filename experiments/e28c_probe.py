"""E28 closed track, step 0: what the Messages API accepts, and what can be known about tokens.

    uv run --with anthropic experiments/e28c_probe.py accept
    uv run --with anthropic experiments/e28c_probe.py tokfacts

accept    one small request per cell. prefill: does the model continue a final assistant message
          (needed for part B)? thinking: is reasoning returned with `display: "summarized"`?
tokfacts  the rule texts of level L3 name tokens (" the" is one token, written " th" + "e").
          Claude has no public tokenizer, but `count_tokens` says how many tokens a string is:
          every piece named by a rule text is counted for every model (not billed).

Output: results/e28_prompted/closed/data/probe.jsonl, tokfacts.jsonl
"""

from __future__ import annotations

import asyncio
import sys

from e28c_lib import ARMS, TH_WORDS, Run, gather, text_of, thinking_of

PREFILL = [
    {"role": "user", "content": "List three colours, one per line, then the word DONE."},
    {"role": "assistant", "content": "Red\nGreen"},
]
THINK = [{"role": "user", "content": "How many letters are in the word 'tokenizer'? Then say hello."}]  # fmt: skip
EXTRA = {  # cells that are not arms: prefill with thinking on, and a deprecated model
    "haiku45-think": {"model": "claude-haiku-4-5", "kw": {"thinking": {"type": "enabled", "budget_tokens": 1024}}},
    "opus45-off": {"model": "claude-opus-4-5", "kw": {}},
}  # fmt: skip


# pieces named in the rule texts of e28_lib.RULES: whole words (one token "ordinarily"?) and the
# two pieces the rule asks for (is each a token?). A leading space is part of the piece.
PIECES = sorted(
    {x for w in TH_WORDS for x in (" " + w, w.capitalize(), w[2:])}
    | {" th", "Th", " sat", "sat", " Paris", " P", "aris", "The", "T", "he", " However", " H",
       "owever", "Sure", "S", "ure", " cat", " on", " mat", " mine", " is", " of"}
)  # fmt: skip
TOK_MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2", "claude-haiku-4-5", "claude-opus-4-5"]  # fmt: skip


async def tokfacts() -> None:
    """Tokens in a piece = count("a" + piece) - count("a") for a piece that starts with a space
    (the "a" cannot merge with a space), and count(piece) - count("a") + 1 otherwise."""
    run = Run("tokfacts", conc=16)
    coros = []
    for model in TOK_MODELS:
        for piece in ["a", *PIECES]:
            s = "a" + piece if piece.startswith(" ") else piece
            coros.append(run.claude_count(model, [{"role": "user", "content": s}], {"model": model, "piece": piece}))  # fmt: skip
    recs = [r for r in await gather(run, coros, "tokfacts") if isinstance(r, dict)]
    for model in TOK_MODELS:
        n = {r["meta"]["piece"]: r["response"]["input_tokens"] for r in recs if r["meta"]["model"] == model and "error" not in r}  # fmt: skip
        k = {p: n[p] - n["a"] + (0 if p.startswith(" ") else 1) for p in PIECES if p in n}
        print(f"{model}: pieces that are NOT one token: { {p: c for p, c in k.items() if c != 1} }")


async def main() -> None:
    if sys.argv[1:] == ["tokfacts"]:
        return await tokfacts()
    run = Run("probe", conc=8)
    cells = {**ARMS, **EXTRA}
    coros = []
    for arm, spec in cells.items():
        mt = 1100 if "budget_tokens" in str(spec["kw"]) else 300
        coros.append(run.claude(spec["model"], PREFILL, {"arm": arm, "test": "prefill"}, max_tokens=mt, **spec["kw"]))  # fmt: skip
        coros.append(run.claude(spec["model"], THINK, {"arm": arm, "test": "thinking"}, max_tokens=2000, **spec["kw"]))  # fmt: skip
    for r in await gather(run, coros, "probe"):
        m = r["meta"]
        if "error" in r:
            print(f"{m['arm']:14} {m['test']:9} ERROR {r['error'][:230]}")
        else:
            u = r["usage"]
            print(f"{m['arm']:14} {m['test']:9} ok stop={r['response']['stop_reason']} out={u['output_tokens']} details={u.get('output_tokens_details')} text={text_of(r)[:60]!r} thinking={thinking_of(r)[:120]!r}")  # fmt: skip


if __name__ == "__main__":
    asyncio.run(main())
