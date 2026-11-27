"""E18 part 1 (OpenAI): do closed models emit non-canonical tokenizations?

    uv run experiments/e18_census.py verify                    # method checks, a few cents
    uv run experiments/e18_census.py sample --arm gpt-4.1      # census for one arm (see e18_lib.ARMS)
    uv run experiments/e18_census.py count  --arm gpt-6.2-astra@default   # canonical counts from the API

verify: (1) positive control: with `logit_bias` one canonical token of a word is banned and the
model is asked to repeat the word; where it still writes the word, the token-level output must
show a non-canonical segmentation and `completion_tokens` must count the sampled tokens.
(2) tokenizer check: POST /v1/responses/input_tokens for a set of strings must equal the tiktoken
o200k_base count plus a constant, for every model used (the gpt-6 models are not in tiktoken's
model table).

sample: the E0 prompt set (splittok/tasks.py), chat completions, temperature 1.0 (and 0 for the
arms that accept it), up to 1,500 output tokens, with logprobs where the arm has them. Output:
data/e18_census_<arm>.jsonl, one record per request (see e18_lib.Run).
"""

from __future__ import annotations

import argparse
import asyncio
import random

from e18_lib import ARMS, DATA, ENC, MAX_TOKENS, Run, census_jobs, chat_text, gather, read_jsonl

from splittok.tasks import WORD_POOL

CHECK_STRINGS = [
    "a",
    "hello",
    "The quick brown fox jumps over the lazy dog.",
    "用中文写两句话介绍长城。吾輩は猫である。안녕하세요, 만나서 반갑습니다.",
    "👨‍👩‍👧‍👦 🏳️‍🌈 👩🏾‍💻 ½ → ∀x∈ℝ",
    "def f(x):\n\treturn x*2  # ok\n\n\nfor(int i=0;i<n;++i){a[i]=b[i]*2;}",
    "yrrebwarts ippississiM zorptangle flumbrexitude awberrystray",
    "0123456789012345678901234567890 8,675,309.00417 0x3fa9c1",
    "naïve café déjà vu, coöperate, Ångström — “quotes” …",
    "  leading spaces\n\n\n   and  trailing  \t\n",
    "Привет мир, γειά σου κόσμε, مرحبا, שלום, नमस्ते, สวัสดี",
    "https://example.com/api/v2/users/48213/profile?ref=abc123&lang=en-US#section-4",
]


async def verify(run: Run) -> None:
    words = sorted({w for w in WORD_POOL if 2 <= len(ENC.encode(w)) <= 4})
    jobs = []
    for model in ("gpt-4.1", "gpt-4o-mini"):  # the arms that accept logit_bias
        for w in words:
            canon = ENC.encode(w)
            for ban in [None, *range(len(canon))]:
                meta = {"stage": "bias", "word": w, "ban": ban, "canon": canon}
                kw = {"logit_bias": {str(canon[ban]): -100}} if ban is not None else {}
                msg = [{"role": "user", "content": f"Repeat this word exactly: {w} Answer with only the string."}]  # fmt: skip
                jobs.append(run.chat(model, msg, meta, logprobs=True, top_logprobs=5, temperature=0, max_completion_tokens=40, **kw))  # fmt: skip
    for arm in ARMS.values():
        for s in CHECK_STRINGS:
            jobs.append(run.input_tokens(arm["model"], [{"role": "user", "content": s}], {"stage": "count", "n_tiktoken": len(ENC.encode(s))}))  # fmt: skip
    await gather(run, jobs, "verify")


async def sample(run: Run, arm: str, plan: str, limit: int | None, long_variants) -> None:
    spec = ARMS[arm]
    jobs = census_jobs(plan, spec["temps"], long_variants)
    random.Random(0).shuffle(jobs)  # so that --limit is a random subset
    jobs = jobs[:limit]
    keyf = lambda m: (m["family"], m["item"], m["length"], m["temperature"], m["sample"])
    done = {keyf(r["meta"]) for r in read_jsonl(run.path) if "error" not in r} if run.path.exists() else set()  # fmt: skip
    jobs = [j for j in jobs if keyf(j) not in done]  # resumable: only what is not on disk yet
    print(f"{arm}: {len(jobs)} requests ({len(done)} already on disk)", flush=True)

    def one(j: dict):
        # reasoning counts against the limit, so the streamed reasoning arms get more room
        kw = dict(spec["kw"], max_completion_tokens=3000 if spec.get("stream") else MAX_TOKENS)
        if j["temperature"] is not None:
            kw["temperature"] = j["temperature"]
        if spec["lp"]:
            kw.update(logprobs=True, top_logprobs=3)
        meta = {k: j[k] for k in ("family", "item", "length", "group", "temperature", "sample")} | {"arm": arm}  # fmt: skip
        fn = run.chat_stream if spec.get("stream") else run.chat
        return fn(spec["model"], [{"role": "user", "content": j["prompt"]}], meta, **kw)

    await gather(run, [one(j) for j in jobs], arm)


async def count(run: Run, arm: str) -> None:
    """Canonical token count of every distinct output text of an arm from the provider itself:
    the text re-sent as input (as a user message, and as an assistant message between two user
    messages) to POST /v1/responses/input_tokens. Checks the tiktoken count on real outputs."""
    model = ARMS[arm]["model"]
    texts = sorted({t for r in read_jsonl(DATA / f"e18_census_{arm}.jsonl") if "error" not in r and (t := chat_text(r)[0])})  # fmt: skip
    done = {(r["meta"]["shape"], r["meta"]["text"]) for r in read_jsonl(run.path)} if run.path.exists() else set()  # fmt: skip
    jobs = []
    for t in ["a", *texts]:
        shapes = {
            "user": [{"role": "user", "content": t}],
            "assistant": [{"role": "user", "content": "Say something."}, {"role": "assistant", "content": t}, {"role": "user", "content": "Thanks."}],
        }  # fmt: skip
        for shape, inp in shapes.items():
            if (shape, t) not in done:
                jobs.append(run.input_tokens(model, inp, {"arm": arm, "shape": shape, "text": t, "n_tiktoken": len(ENC.encode(t, disallowed_special=()))}))  # fmt: skip
    print(f"{arm}: {len(texts)} distinct texts, {len(jobs)} count requests", flush=True)
    await gather(run, jobs, f"count {arm}", every=1000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["verify", "sample", "count"])
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--plan", default="full", choices=["full", "small"])
    ap.add_argument("--cap", type=float, default=3.0, help="USD cap for this run")
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--long", nargs="*", help="keep only these long-prose variants (l100 l200 l400 lfree)"
    )
    a = ap.parse_args()
    if a.stage == "verify":
        asyncio.run(verify(Run("verify", a.cap, a.conc)))
    elif a.stage == "count":
        asyncio.run(count(Run(f"count_{a.arm}", a.cap, a.conc), a.arm))
    else:
        run = Run(f"census_{a.arm}", a.cap, a.conc)
        asyncio.run(sample(run, a.arm, a.plan, a.limit, tuple(a.long) if a.long else None))


if __name__ == "__main__":
    main()
