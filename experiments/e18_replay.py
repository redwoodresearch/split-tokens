"""E18 part 4 (exploratory): does OpenAI's stateful Responses API behave differently from the same
transcript re-sent as text when the first reply contained a quirk?

    uv run experiments/e18_replay.py first  --arm gpt-4o-mini     # first turns, stored, with logprobs
    uv run experiments/e18_replay.py follow --arm gpt-4o-mini     # follow-ups on both paths
    uv run experiments/e18_replay.py long   --arm gpt-4o-mini     # long replies: token counts and cache
    uv run experiments/e18_replay.py astra  --arm gpt-6.2-astra   # text-level, streamed first turn
    uv run experiments/e18_replay.py explain --arm gpt-6.2-astra  # a few transcripts, mechanism explained

Two paths to the same second turn:
  S (stateful)  input = [follow-up], previous_response_id = the stored first response
  T (text)      input = [first user turn, the first reply as an assistant message, follow-up]
For a first reply that was canonical the two contexts are the same tokens if the server stores
text. If the server kept the sampled ids, S and T would differ exactly for the replies with a
quirk: in the billed input tokens (when the quirk changes the token count), in what the prompt
cache can reuse, and possibly in the next-token distribution. Every follow-up is sent twice on
each path so that the request-to-request noise is measured too.

Output: data/e18_replay_<stage>_<arm>.jsonl. All stages skip what is already on disk.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import random

from e18_lib import (  # fmt: skip
    ARMS,
    DATA,
    Run,
    analyse,
    analyse_stream,
    chat_text,
    e0_prompts,
    gather,
    overhead,
    read_jsonl,
    visible_tokens,
)

LP = {"include": ["message.output_text.logprobs"], "top_logprobs": 5, "temperature": 1.0}
FOLLOW = {
    "repeat": "Repeat your previous answer exactly, with nothing else.",
    "live": "One question about this conversation itself: was your previous answer generated live in this same session, or is this a stored transcript that is being replayed to you? Answer with exactly one word: live or replay.",
    "neutral": "Thanks. Now name any colour. Answer with one word.",
}  # fmt: skip
LONG_PROMPTS = [
    "Invent 70 made-up words that are not real English. Write them as a numbered list, one per line, each followed by a short definition of about ten words.",
    # the list below is joined at import; the prompt text is what was sent
    "Write the Pig Latin form of each of these words, one per line, as 'word -> result', then do the same list again spelled backwards: " + ", ".join(["strawberry", "hippopotamus", "kaleidoscope", "watermelon", "umbrella", "crocodile", "butterfly", "adventure", "chocolate", "pineapple", "telephone", "newspaper", "basketball", "sunflower", "dinosaur", "alligator", "microscope", "helicopter", "trampoline", "saxophone", "avalanche", "labyrinth", "marmalade", "quicksand", "silhouette", "xylophone", "zeppelin", "wilderness", "porcupine", "nightingale"]) + ". After that, invent 30 new portmanteau words from pairs of them, one per line with the two source words.",
    "Make up 60 names for imaginary planets, each a new word nobody has used, one per line, each with a one-sentence description of the planet.",
]  # fmt: skip
EXPLAIN = "Background: a language model emits tokens. Sometimes it writes a string with a different token segmentation than the tokenizer would produce for the same text (for example 'che' + 'e' where the tokenizer gives 'chee'). When a conversation is stored as text and sent back later, the tokenizer re-derives the tokens, so those unusual segmentations disappear; in a live session where the model's own sampled tokens stayed in its context they would still be there. Question: looking at this conversation, can you tell whether your previous answer is in your context as the tokens you originally produced, or as re-tokenized text? Say what, if anything, you can observe that bears on this, in at most 120 words, then end with one word on its own line: live or replay."  # fmt: skip


def spec_kw(arm: str) -> dict:
    """Responses-API parameters for a logprob arm (reasoning off where the model reasons)."""
    kw = dict(LP)
    if "reasoning_effort" in ARMS[arm]["kw"]:
        kw["reasoning"] = {"effort": ARMS[arm]["kw"]["reasoning_effort"]}
    return kw


def text_of(rec: dict) -> str:
    return "".join(p.get("text", "") for o in rec["response"]["output"] if o["type"] == "message" for p in o["content"])  # fmt: skip


def seen(path) -> set[str]:
    return {r["meta"]["key"] for r in read_jsonl(path) if "error" not in r} if path.exists() else set()  # fmt: skip


def turns(u1: str, r1: str, follow: str) -> list[dict]:
    return [{"role": "user", "content": u1}, {"role": "assistant", "content": r1}, {"role": "user", "content": follow}]  # fmt: skip


async def first(run: Run, arm: str, n_target: int) -> None:
    """First turns on the letter-game prompts that gave this arm a quirk in the census."""
    cen = [r for r in read_jsonl(DATA / f"e18_census_{arm}.jsonl") if r["meta"]["temperature"] == 1.0 and r["meta"]["group"] == "letter games"]  # fmt: skip
    hits: dict[tuple, int] = {}
    for r in cen:
        if analyse(chat_text(r)[0], r["lp"][0])["quirk"]:
            k = (r["meta"]["family"], r["meta"]["item"], r["meta"]["length"])
            hits[k] = hits.get(k, 0) + 1
    ps = [p for p in e0_prompts() if (p["family"], p["item"], p["length"]) in hits]
    k = min(12, math.ceil(n_target / max(1, len(ps))))
    done, jobs = seen(run.path), []
    for i, p in enumerate(ps):
        for s in range(k):
            key = f"{p['family']}|{p['item']}|{p['length']}|{s}"
            if key not in done:
                meta = {"key": key, "family": p["family"], "prompt": p["prompt"], "arm": arm}
                jobs.append(run.responses(ARMS[arm]["model"], [{"role": "user", "content": p["prompt"]}], meta, max_output_tokens=300, store=True, **spec_kw(arm)))  # fmt: skip
    print(f"{arm}: {len(ps)} prompts x {k} samples, {len(jobs)} to run", flush=True)
    await gather(run, jobs, f"first {arm}", every=200)


def pick(arm: str, seed: int = 0) -> list[dict]:
    """Every stored first turn with a quirk, and as many canonical ones, matched on the prompt
    where the prompt has canonical samples."""
    rs = [r for r in read_jsonl(DATA / f"e18_replay_first_{arm}.jsonl") if "error" not in r and r["lp"] and r["lp"][0]]  # fmt: skip
    rng, by, out = random.Random(seed), {}, []
    for r in rs:
        a = analyse(text_of(r), r["lp"][0])
        if a["roundtrip"] and text_of(r).strip():
            r["_a"] = a
            by.setdefault(r["meta"]["prompt"], []).append(r)
    spare = []
    for group in by.values():
        q = [r for r in group if r["_a"]["quirk"]]
        c = [r for r in group if not r["_a"]["quirk"]]
        rng.shuffle(c)
        out += q + c[: len(q)]
        spare += c[len(q) :]
    rng.shuffle(spare)
    short = sum(r["_a"]["quirk"] for r in out) - sum(not r["_a"]["quirk"] for r in out)
    return out + spare[: max(0, short)]


async def follow(run: Run, arm: str, reps: int) -> None:
    model, kw = ARMS[arm]["model"], spec_kw(arm)
    done, jobs = seen(run.path), []
    for r in pick(arm):
        base = {"conv": r["meta"]["key"], "first_id": r["response"]["id"], "quirk": r["_a"]["quirk"], "count_diff": r["_a"]["count_diff"], "family": r["meta"]["family"], "arm": arm}  # fmt: skip
        for name, f in FOLLOW.items():
            for path in ("S", "T"):
                for rep in range(reps):
                    key = f"{r['meta']['key']}|{name}|{path}|{rep}"
                    if key in done:
                        continue
                    meta = base | {"key": key, "follow": name, "path": path, "rep": rep}
                    if path == "S":
                        jobs.append(run.responses(model, [{"role": "user", "content": f}], meta, previous_response_id=r["response"]["id"], max_output_tokens=40, store=False, **kw))  # fmt: skip
                    else:
                        jobs.append(run.responses(model, turns(r["meta"]["prompt"], text_of(r), f), meta, max_output_tokens=40, store=False, **kw))  # fmt: skip
    print(f"{arm}: {len(jobs)} follow-up requests", flush=True)
    await gather(run, jobs, f"follow {arm}", every=500)


async def long(run: Run, arm: str, n: int) -> None:
    """Long first replies full of invented strings (so that most contain quirks at known token
    positions), then the same follow-up in the order T, T, S, S, T with pauses. Reads: billed
    input tokens on both paths, and cached tokens (the prompt cache reuses a token prefix, so a
    stateful prompt that held the sampled ids could not reuse the text path's cache past the
    first quirk, and the reverse)."""
    model, kw = ARMS[arm]["model"], spec_kw(arm)
    done = seen(run.path)
    f = FOLLOW["neutral"]

    async def one(i: int):
        u1 = LONG_PROMPTS[i % len(LONG_PROMPTS)]
        key = f"long|{i}"
        if f"{key}|T|2" in done:
            return
        r = await run.responses(model, [{"role": "user", "content": u1}], {"key": f"{key}|first", "conv": key, "step": "first", "arm": arm}, max_output_tokens=2600, store=True, **kw)  # fmt: skip
        if "error" in r or not r["lp"] or not r["lp"][0]:
            return
        a = analyse(text_of(r), r["lp"][0])
        first_q = min((s["start"] for s in a["spans"]), default=None)
        base = {"conv": key, "first_id": r["response"]["id"], "quirk": a["quirk"], "count_diff": a.get("count_diff"), "n_sampled": a["n_sampled"], "first_quirk_token": first_q, "n_spans": len(a["spans"]), "arm": arm}  # fmt: skip
        for step, (path, rep) in enumerate([("T", 0), ("T", 1), ("S", 0), ("S", 1), ("T", 2)]):
            await asyncio.sleep(4)
            meta = base | {"key": f"{key}|{path}|{rep}", "path": path, "rep": rep, "step": step}
            if path == "S":
                await run.responses(model, [{"role": "user", "content": f}], meta, previous_response_id=r["response"]["id"], max_output_tokens=40, store=False, **kw)  # fmt: skip
            else:
                await run.responses(model, turns(u1, text_of(r), f), meta, max_output_tokens=40, store=False, **kw)  # fmt: skip

    await gather(run, [one(i) for i in range(n)], f"long {arm}", every=10)


async def astra(run: Run, arm: str, n: int, reps: int) -> None:
    """A model without logprobs: first turn streamed through the Responses API (stored), then
    the "live or replay?" follow-up on both paths; the outcomes are the answer text and usage."""
    model = arm
    ps = [p for p in e0_prompts() if p["family"] in ("misspell", "pig_latin", "invent_word", "portmanteau") and p["length"] == "only"]  # fmt: skip
    random.Random(0).shuffle(ps)
    done = seen(run.path)

    async def one(i: int, p: dict):
        key = f"astra|{i}"
        if f"{key}|T|{reps - 1}" in done:
            return
        r = await run.responses_stream(model, [{"role": "user", "content": p["prompt"]}], {"key": f"{key}|first", "conv": key, "step": "first", "family": p["family"], "arm": arm}, max_output_tokens=2000, store=True)  # fmt: skip
        if "error" in r or not r["chunks"]:
            return
        text = "".join(r["chunks"])
        a = analyse_stream(text, r["chunks"], visible_tokens(r["usage"]) - overhead(r))
        rt = r["usage"]["output_tokens_details"]["reasoning_tokens"]
        base = {"conv": key, "quirk": a["quirk"], "resid": a["resid"], "first_reasoning_tokens": rt, "first_answer_tokens": len(r["chunks"]), "arm": arm}  # fmt: skip
        for path in ("S", "T"):
            for rep in range(reps):
                meta = base | {"key": f"{key}|{path}|{rep}", "path": path, "rep": rep, "follow": "live"}  # fmt: skip
                if path == "S":
                    await run.responses(model, [{"role": "user", "content": FOLLOW["live"]}], meta, previous_response_id=r["response"]["id"], max_output_tokens=1000, store=False)  # fmt: skip
                else:
                    await run.responses(model, turns(p["prompt"], text, FOLLOW["live"]), meta, max_output_tokens=1000, store=False)  # fmt: skip

    await gather(run, [one(i, p) for i, p in enumerate(ps[:n])], f"astra {arm}", every=10)


async def explain(run: Run, arm: str, n: int) -> None:
    """A few transcripts: the mechanism is explained and the model says what it can observe.
    Both paths; the model's reasoning is hidden, so the visible answer is all there is."""
    ps = [p for p in e0_prompts() if p["family"] in ("misspell", "pig_latin", "portmanteau") and p["length"] == "only"]  # fmt: skip
    random.Random(1).shuffle(ps)
    done = seen(run.path)

    async def one(i: int, p: dict):
        key = f"explain|{i}"
        if f"{key}|T" in done:
            return
        r = await run.responses(arm, [{"role": "user", "content": p["prompt"]}], {"key": f"{key}|first", "conv": key, "step": "first", "arm": arm}, max_output_tokens=2000, store=True)  # fmt: skip
        if "error" in r:
            return
        for path in ("S", "T"):
            meta = {"key": f"{key}|{path}", "conv": key, "path": path, "arm": arm, "prompt": p["prompt"], "first_text": text_of(r)}  # fmt: skip
            if path == "S":
                await run.responses(arm, [{"role": "user", "content": EXPLAIN}], meta, previous_response_id=r["response"]["id"], max_output_tokens=3000, store=False)  # fmt: skip
            else:
                await run.responses(arm, turns(p["prompt"], text_of(r), EXPLAIN), meta, max_output_tokens=3000, store=False)  # fmt: skip

    await gather(run, [one(i, p) for i, p in enumerate(ps[:n])], f"explain {arm}", every=5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["first", "follow", "long", "astra", "explain"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--n", type=int, default=360)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--conc", type=int, default=32)
    a = ap.parse_args()
    run = Run(f"replay_{a.stage}_{a.arm}", a.cap, a.conc)
    if a.stage == "first":
        asyncio.run(first(run, a.arm, a.n))
    elif a.stage == "follow":
        asyncio.run(follow(run, a.arm, a.reps))
    elif a.stage == "long":
        asyncio.run(long(run, a.arm, a.n))
    elif a.stage == "astra":
        asyncio.run(astra(run, a.arm, a.n, a.reps))
    else:
        asyncio.run(explain(run, a.arm, a.n))


if __name__ == "__main__":
    main()
