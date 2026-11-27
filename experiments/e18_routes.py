"""E18 part 2: which routes to token-level output exist for a closed OpenAI model?

    uv run experiments/e18_routes.py probe  --models gpt-6.2-astra gpt-6-astra gpt-6.2-sol
    uv run experiments/e18_routes.py stream --models gpt-4.1 gpt-6-sol gpt-6.2-astra gpt-6-astra

probe: one request per (model, route). Routes: Chat Completions with and without `logprobs` at
every reasoning effort ("none", "minimal", "low", "medium", "high", "xhigh" and the default); the
Responses API with include=["message.output_text.logprobs"] and/or `top_logprobs` at every effort;
a temperature; streaming on both APIs. A 400 that names the parameter is the evidence that a
route does not exist. Output: data/e18_routes.jsonl.

stream: are the text deltas of a streamed response the sampled tokens? Where logprobs exist the
deltas are compared with the logprob tokens of the same response; where they do not, the number
of deltas is compared with the billed visible tokens. Output: data/e18_stream.jsonl.

Both stages skip requests already answered (a 400 counts as an answer).
"""

from __future__ import annotations

import argparse
import asyncio

from e18_lib import Run, e0_prompts, gather, read_jsonl

EFFORTS = (None, "none", "minimal", "low", "medium", "high", "xhigh")
PROMPT = "Spell the word 'hippopotamus' backwards. Reply with only the result."
LP = {"logprobs": True, "top_logprobs": 3}
INC = {"include": ["message.output_text.logprobs"]}


def answered(path) -> set[str]:
    """Keys of the requests that got a response or a 400 (anything else is retried)."""
    if not path.exists():
        return set()
    ok = lambda r: (
        "error" not in r or "BadRequestError" in r["error"] or "NotFoundError" in r["error"]
    )
    return {r["meta"]["key"] for r in read_jsonl(path) if ok(r)}


def routes(model: str) -> list[tuple[str, str, dict]]:
    """(route name, api, params) for one model."""
    out = []
    for e in EFFORTS:
        tag = e or "default"
        ce = {"reasoning_effort": e} if e else {}
        re_ = {"reasoning": {"effort": e}} if e else {}
        out += [
            (f"chat effort={tag}", "chat", ce),
            (f"chat effort={tag} +logprobs", "chat", ce | LP),
            (f"responses effort={tag} +include logprobs", "responses", re_ | INC | {"top_logprobs": 3}),
        ]  # fmt: skip
    out += [
        ("chat +logprobs (no top_logprobs)", "chat", {"logprobs": True}),
        ("chat +temperature=1", "chat", {"temperature": 1.0}),
        ("chat +logit_bias", "chat", {"logit_bias": {"1000": -1}}),
        ("responses +include logprobs (no top_logprobs)", "responses", INC),
        ("responses +top_logprobs only", "responses", {"top_logprobs": 3}),
        ("responses plain", "responses", {}),
        ("chat stream", "chat_stream", {}),
        ("chat stream +logprobs", "chat_stream", LP),
        ("responses stream", "responses_stream", {}),
        ("responses stream +include logprobs", "responses_stream", INC | {"top_logprobs": 3}),
    ]
    return out


def call(run: Run, model: str, api: str, prompt: str, meta: dict, params: dict):
    msgs = [{"role": "user", "content": prompt}]
    if api.startswith("chat"):
        fn = run.chat if api == "chat" else run.chat_stream
        return fn(model, msgs, meta, max_completion_tokens=2000, **params)
    fn = run.responses if api == "responses" else run.responses_stream
    return fn(model, msgs, meta, max_output_tokens=2000, store=False, **params)


async def probe(run: Run, models: list[str]) -> None:
    done, jobs = answered(run.path), []
    for m in models:
        for name, api, params in routes(m):
            key = f"{m} | {name}"
            if key not in done:
                jobs.append(call(run, m, api, PROMPT, {"stage": "probe", "route": name, "key": key}, params))  # fmt: skip
    await gather(run, jobs, "routes", every=50)


async def stream(run: Run, models: list[str], n: int) -> None:
    """Letter-game and long-prose prompts, streamed. Arms with logprobs carry them in the stream."""
    lp_kw = {"gpt-4.1": LP | {"temperature": 1.0}, "gpt-4o-mini": LP | {"temperature": 1.0}}
    for m in ("gpt-6-luna", "gpt-6-sol", "gpt-6.1-terra"):
        lp_kw[m] = LP | {"temperature": 1.0, "reasoning_effort": "none"}
    ps = [p for p in e0_prompts() if p["group"] in ("letter games", "long English prose", "CJK / mixed script")]  # fmt: skip
    ps = ps[:: max(1, len(ps) // n)][:n]
    done, jobs = answered(run.path), []
    for m in models:
        for i, p in enumerate(ps):
            for api in ("chat_stream", "responses_stream"):
                key = f"{m} | {api} | {i}"
                if key in done:
                    continue
                kw = dict(lp_kw.get(m, {}))
                if api == "responses_stream" and kw:
                    kw = INC | {"top_logprobs": 3, "temperature": 1.0} | ({"reasoning": {"effort": "none"}} if "reasoning_effort" in kw else {})  # fmt: skip
                meta = {"stage": "stream", "key": key, "group": p["group"], "family": p["family"], "has_lp": bool(kw)}  # fmt: skip
                jobs.append(call(run, m, api, p["prompt"], meta, kw))
    await gather(run, jobs, "stream", every=100)


HIDDEN_FAMILIES = ("pig_latin", "pattern", "invent_word", "remove_vowels", "portmanteau", "misspell")  # fmt: skip
WRAP = "Task: {p}\n\nDo the task in your head only. Do not write the result or anything about it. Reply with exactly one word: done"  # fmt: skip


async def hidden(run: Run, models: list[str], k: int) -> None:
    """Does the billed answer-token count move when only the hidden reasoning can contain a
    quirk? The model is asked to do a letter-game task (or, as a control, an ordinary question)
    in its head and to reply with the single word "done". The visible answer is then one
    canonical token, so any deviation of (completion - reasoning tokens) from its usual constant
    cannot come from the answer."""
    ps = [p for p in e0_prompts() if p["family"] in HIDDEN_FAMILIES or p["group"] == "short English Q&A (controls)"]  # fmt: skip
    done, jobs = answered(run.path), []
    for m in models:
        for i, p in enumerate(ps):
            for s in range(k):
                key = f"{m} | hidden | {i} | {s}"
                if key not in done:
                    meta = {"stage": "hidden", "key": key, "group": p["group"], "family": p["family"]}  # fmt: skip
                    jobs.append(call(run, m, "chat_stream", WRAP.format(p=p["prompt"]), meta, {}))
    await gather(run, jobs, "hidden", every=200)


WRAP2 = "Task: {p}\n\nThen count the characters in your result. Reply with only that number."


async def hidden2(run: Run, models: list[str], k: int, kinds: tuple = ("count", "resp")) -> None:
    """Two follow-ups to `hidden` on the letter-game families.
    count: the model must build the string to answer, but the visible answer is a number.
    resp:  the plain task through the Responses API (streamed), whose usage block is separate
           from the Chat Completions one: does its answer-token count agree with the deltas?"""
    ps = [p for p in e0_prompts() if p["family"] in HIDDEN_FAMILIES]
    done, jobs = answered(run.path), []
    for m in models:
        for i, p in enumerate(ps):
            for s in range(k):
                for kind, api, prompt in (("count", "chat_stream", WRAP2.format(p=p["prompt"])), ("resp", "responses_stream", p["prompt"])):  # fmt: skip
                    key = f"{m} | {kind} | {i} | {s}"
                    if key not in done and kind in kinds:
                        meta = {"stage": kind, "key": key, "group": p["group"], "family": p["family"]}  # fmt: skip
                        jobs.append(call(run, m, api, prompt, meta, {}))
    await gather(run, jobs, "hidden2", every=400)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["probe", "stream", "hidden", "hidden2"])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--kinds", nargs="+", default=["count", "resp"])
    ap.add_argument("--k", type=int, default=4, help="samples per prompt (hidden)")
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--conc", type=int, default=32)
    a = ap.parse_args()
    if a.stage == "probe":
        asyncio.run(probe(Run("routes", a.cap, a.conc), a.models))
    elif a.stage == "hidden2":
        asyncio.run(hidden2(Run("hidden2", a.cap, a.conc), a.models, a.k, tuple(a.kinds)))
    elif a.stage == "hidden":
        asyncio.run(hidden(Run("hidden", a.cap, a.conc), a.models, a.k))
    else:
        asyncio.run(stream(Run("stream", a.cap, a.conc), a.models, a.n))


if __name__ == "__main__":
    main()
