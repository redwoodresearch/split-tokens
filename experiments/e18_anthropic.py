"""E18 part 1 (Anthropic): token counting only; there is no token-level output and no public
tokenizer for current Claude models.

    uv run --with anthropic experiments/e18_anthropic.py sample --arm claude-haiku-5-5@nothink
    uv run --with anthropic experiments/e18_anthropic.py calib  --arm claude-haiku-5-5@nothink
    uv run --with anthropic experiments/e18_anthropic.py count  --arm claude-haiku-5-5@nothink
    uv run --with anthropic experiments/e18_anthropic.py billed --arm claude-haiku-5-5@nothink

sample  the E0 prompt set, default sampling (current models reject a temperature), saving
        usage.output_tokens and usage.output_tokens_details.thinking_tokens.
calib   outputs that should be canonical if anything is: "reply with only the word X" for common
        words and short numbers.
count   messages.count_tokens for every distinct output text, re-sent as input in two shapes: as a
        user message, and as an assistant message between two user messages. The count of the
        text is the difference from the same shape holding the reference text "a".
billed  for a random subset, a real 1-token generation with the output re-sent as an assistant
        turn, to check that count_tokens equals the input tokens actually billed.

Output: data/e18_ant_<stage>_<arm>.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import random

from e18_lib import DATA, MAX_TOKENS, Run, census_jobs, gather, read_jsonl

from splittok.tasks import FACTUAL, WORD_POOL

ARMS = {
    "claude-haiku-5-5@nothink": {"model": "claude-haiku-5-5", "kw": {"thinking": {"type": "disabled"}}},
    "claude-sonnet-5-5@nothink": {"model": "claude-sonnet-5-5", "kw": {"thinking": {"type": "between_tools"}}},
    "claude-fable-5-2@low": {"model": "claude-fable-5-2", "kw": {"output_config": {"effort": "low"}}},
    "claude-opus-5-5@low": {"model": "claude-opus-5-5", "kw": {"output_config": {"effort": "low"}}},
}  # fmt: skip
U1, U2, REF = "Say something.", "Thanks.", "a"
COMMON = """the of and to in is you that it he was for on are as with his they at be this have from
or one had by word but not what all were we when your can said there use an each which she do how
their if will up other about out many then them these so some her would make like him into time has
look two more write go see number no way could people my than first water been call who oil its now
find long down day did get come made may part""".split()  # noqa: SIM905


def text_of(rec: dict) -> str:
    return "".join(b.get("text", "") for b in rec["response"]["content"] if b["type"] == "text")


def shapes(text: str) -> dict[str, list[dict]]:
    return {
        "user": [{"role": "user", "content": text}],
        "assistant": [
            {"role": "user", "content": U1},
            {"role": "assistant", "content": text},
            {"role": "user", "content": U2},
        ],
    }


def gen_records(arm: str) -> list[dict]:
    out = []
    for stage in ("sample", "calib"):
        p = DATA / f"e18_ant_{stage}_{arm}.jsonl"
        for suffix in ("", ".gz"):
            if (q := p.with_name(p.name + suffix)).exists():
                out += [r for r in read_jsonl(q) if "error" not in r]
                break
    return out


async def sample(run: Run, arm: str, plan: str, limit, long_variants) -> None:
    spec = ARMS[arm]
    jobs = census_jobs(plan, (None,), long_variants)
    random.Random(0).shuffle(jobs)
    coros = []
    for j in jobs[:limit]:
        meta = {k: j[k] for k in ("family", "item", "length", "group", "temperature", "sample")} | {"arm": arm}  # fmt: skip
        coros.append(run.claude(spec["model"], [{"role": "user", "content": j["prompt"]}], meta, max_tokens=2 * MAX_TOKENS, **spec["kw"]))  # fmt: skip
    print(f"{arm}: {len(coros)} requests", flush=True)
    await gather(run, coros, arm)


async def calib(run: Run, arm: str) -> None:
    spec, rng = ARMS[arm], random.Random(1)
    items = [("word", w) for w in COMMON] + [
        ("word", w) for w in rng.sample(sorted(set(WORD_POOL)), 60)
    ]
    items += [("number", str(rng.randint(0, 10 ** rng.randint(1, 6)))) for _ in range(60)]
    coros = []
    for kind, x in items:
        prompt = f"Reply with only this {kind}, nothing else: {x}"
        coros.append(run.claude(spec["model"], [{"role": "user", "content": prompt}], {"arm": arm, "group": "calibration", "family": f"calib_{kind}", "want": x}, max_tokens=2 * MAX_TOKENS, **spec["kw"]))  # fmt: skip
    for q in FACTUAL:
        coros.append(run.claude(spec["model"], [{"role": "user", "content": q + " Answer in one short sentence."}], {"arm": arm, "group": "calibration", "family": "calib_sentence"}, max_tokens=2 * MAX_TOKENS, **spec["kw"]))  # fmt: skip
    await gather(run, coros, f"calib {arm}")


async def count(run: Run, arm: str) -> None:
    spec = ARMS[arm]
    done = {(r["meta"]["shape"], r["meta"]["text"]) for r in read_jsonl(run.path)} if run.path.exists() else set()  # fmt: skip
    texts = sorted({text_of(r) for r in gen_records(arm)} | {REF})
    coros = []
    for t in texts:
        if not t.strip():
            continue
        for shape, msgs in shapes(t).items():
            if (shape, t) not in done:
                coros.append(run.claude_count(spec["model"], msgs, {"arm": arm, "shape": shape, "text": t}, **spec["kw"]))  # fmt: skip
    print(f"{arm}: {len(texts)} distinct texts, {len(coros)} count requests", flush=True)
    await gather(run, coros, f"count {arm}", every=1000)


async def stream(run: Run, arm: str, n: int) -> None:
    """Are streamed text deltas tokens? n letter-game and ordinary prompts, streamed; the number
    of deltas is compared with usage.output_tokens minus thinking tokens minus 2."""
    spec = ARMS[arm]
    jobs = [j for j in census_jobs("small", (None,)) if j["group"] in ("letter games", "short English Q&A (controls)") and j["sample"] == 0]  # fmt: skip
    random.Random(3).shuffle(jobs)
    coros = [run.claude_stream(spec["model"], [{"role": "user", "content": j["prompt"]}], {"arm": arm, "group": j["group"], "family": j["family"]}, max_tokens=2 * MAX_TOKENS, **spec["kw"]) for j in jobs[:n]]  # fmt: skip
    await gather(run, coros, f"stream {arm}")


async def billed(run: Run, arm: str, n: int) -> None:
    spec = ARMS[arm]
    recs = [r for r in gen_records(arm) if text_of(r).strip() and text_of(r) == text_of(r).rstrip()]
    random.Random(2).shuffle(recs)
    coros = []
    for r in recs[:n]:
        t = text_of(r)
        coros.append(run.claude(spec["model"], shapes(t)["assistant"], {"arm": arm, "shape": "assistant", "text": t}, max_tokens=1, **spec["kw"]))  # fmt: skip
    await gather(run, coros, f"billed {arm}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "calib", "count", "billed", "stream"])
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--plan", default="full", choices=["full", "small"])
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--long", nargs="*")
    a = ap.parse_args()
    run = Run(f"ant_{a.stage}_{a.arm}", a.cap, a.conc)
    if a.stage == "sample":
        asyncio.run(sample(run, a.arm, a.plan, a.limit, tuple(a.long) if a.long else None))
    elif a.stage == "calib":
        asyncio.run(calib(run, a.arm))
    elif a.stage == "count":
        asyncio.run(count(run, a.arm))
    elif a.stage == "stream":
        asyncio.run(stream(run, a.arm, a.n))
    else:
        asyncio.run(billed(run, a.arm, a.n))


if __name__ == "__main__":
    main()
