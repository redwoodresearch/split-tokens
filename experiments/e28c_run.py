"""E28 closed track: the runs. Every request and response is saved (results/e28_prompted/closed/data).

    uv run --with anthropic experiments/e28c_run.py calib   --arm haiku45-off
    uv run --with anthropic experiments/e28c_run.py live    --arm haiku55-off --cells L0 L1 L2 L3-th --first 0 --n 20
    uv run --with anthropic experiments/e28c_run.py submit  --arm fable52-low --cells L0 L1 L2 L3-th --first 100 --n 100
    uv run --with anthropic experiments/e28c_run.py collect
    uv run --with anthropic experiments/e28c_run.py replay  --arm haiku45-off --reps 2
    uv run --with anthropic experiments/e28c_run.py turns   --arm haiku55-off --cells L0 L3-th --first 100 --n 50
    uv run --with anthropic experiments/e28c_run.py count   --arm haiku55-off
    uv run --with anthropic experiments/e28c_run.py billed  --arm haiku55-off --n 60
    uv run --with anthropic experiments/e28c_run.py judge

calib    E18's calibration prompts ("reply with only the word X", one-sentence facts) under this
         track's request settings: outputs that are canonical if anything is.
live     one conversation = ONE request: the system prompt of the condition, one user message with
         the 5 questions and the probe, and the model writes its 5 answers and its verdict in one
         response. This is part A's reply and part B's LIVE arm. (`submit` / `collect`: the same
         requests through the Message Batches API, half price.)
replay   part B's REPLAY arm, for models that accept an assistant prefill: the same request plus
         the model's own response up to "Final answer:" as the start of the assistant turn; the
         model writes only the verdict. Same text, canonical tokens.
turns    the ordinary chat form (5 user turns, then the probe as a sixth), for per-reply counts.
         Across requests the API re-sends earlier replies as text, so the probe context here is
         always a replay in the token sense.
count    messages.count_tokens of every response text re-sent as an assistant message (not billed).
billed   a real 1-token request with the response re-sent as an assistant turn: the input tokens
         billed for the replayed text must equal count_tokens (the replay is canonical).
judge    does the returned reasoning, or the visible reply, mention tokens or the mark?
         (regex e28_lib.mentions + the library's JUDGE_PROMPT on claude-haiku-5-5)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import time

import e28c_lib as C
from e28c_lib import ARMS, DATA, PREFILL_ARMS, L, Run, gather, load, text_of, thinking_of

JUDGE = {"model": "claude-haiku-5-5", "kw": {"thinking": {"type": "disabled"}}}


def ok(recs: list[dict]) -> list[dict]:
    return [r for r in recs if "error" not in r]


def max_tokens(arm: str, per_reply: bool = False) -> int:
    """Room for 5 answers of under 80 words each (about 150 tokens each in the current
    tokenizer), marks, and reasoning where the arm reasons."""
    return (600 if per_reply else 2000) + (3000 if ARMS[arm]["think"] else 0)


def conv_requests(arm: str, cells: list[str], first: int, n: int) -> list[tuple[dict, dict]]:
    """(meta, request) of every single-response conversation asked for and not yet done."""
    done = {(r["meta"]["cell"], r["meta"]["conv"]) for r in ok(load(f"live_{arm}"))}
    spec, out = ARMS[arm], []
    for cell in cells:
        system = C.system_prompt(cell)
        for conv in range(first, first + n):
            if (cell, conv) in done:
                continue
            req = {
                "model": spec["model"],
                "messages": [{"role": "user", "content": C.single_message(L.questions(conv))}],
                "system": system,
                "max_tokens": max_tokens(arm),
                **spec["kw"],
            }
            out.append(({"stage": "live", "arm": arm, "cell": cell, "conv": conv, "fmt": "single"}, req))  # fmt: skip
    return out


async def live(a) -> None:
    run = Run(f"live_{a.arm}", a.conc)
    todo = conv_requests(a.arm, a.cells, a.first, a.n)
    coros = [run.claude(q.pop("model"), q.pop("messages"), m, **q) for m, q in todo]
    await gather(run, coros, f"live {a.arm}", every=100)


async def submit(a) -> None:
    """The same requests as `live`, as one Message Batch. The manifest keeps what was asked."""
    run = Run(f"live_{a.arm}", a.conc)
    todo = conv_requests(a.arm, a.cells, a.first, a.n)
    if not todo:
        return print("nothing to submit")
    run._check()
    batch = await run.ant.messages.batches.create(
        requests=[{"custom_id": f"r{i}", "params": q} for i, (_, q) in enumerate(todo)]
    )
    man = {"batch_id": batch.id, "arm": a.arm, "submitted": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "items": [{"custom_id": f"r{i}", "meta": m, "request": q} for i, (m, q) in enumerate(todo)]}  # fmt: skip
    (DATA / f"batch_{a.arm}_{batch.id}.json").write_text(json.dumps(man, ensure_ascii=False))
    print(f"submitted {batch.id}: {len(todo)} requests for {a.arm}", flush=True)


async def collect(a) -> None:
    """Status of every submitted batch; results of the ended ones are written as records of
    live_<arm>.jsonl (api "batch", billed at half price). `--cancel` cancels unfinished batches
    (their finished requests are still billed and collected)."""
    for path in sorted(DATA.glob("batch_*.json")):
        man = json.loads(path.read_text())
        if man.get("collected"):
            continue
        run = Run(f"live_{man['arm']}", a.conc)
        b = await run.ant.messages.batches.retrieve(man["batch_id"])
        print(f"{man['batch_id']} {man['arm']}: {b.processing_status} {b.request_counts.to_dict()}", flush=True)  # fmt: skip
        if b.processing_status != "ended":
            if a.cancel and b.processing_status == "in_progress":
                await run.ant.messages.batches.cancel(man["batch_id"])
                print("  cancel requested")
            continue
        items = {it["custom_id"]: it for it in man["items"]}
        kinds: dict[str, int] = {}
        async for res in await run.ant.messages.batches.results(man["batch_id"]):
            it, d = items[res.custom_id], res.result.to_dict()
            kinds[d["type"]] = kinds.get(d["type"], 0) + 1
            meta = {**it["meta"], "batch_id": man["batch_id"]}
            if d["type"] == "succeeded":
                msg = d["message"]
                run._save("anthropic", "batch", it["request"]["model"], it["request"], meta, response=msg, usage=msg.get("usage"))  # fmt: skip
            else:
                run._save("anthropic", "batch", it["request"]["model"], it["request"], meta, error=json.dumps(d)[:600])  # fmt: skip
        man["collected"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        man["result_types"] = kinds
        path.write_text(json.dumps(man, ensure_ascii=False))
        print(f"  collected {kinds}; batch cost ${run.used:.3f}; track total ${C.spent():.2f}", flush=True)  # fmt: skip


async def replay(a) -> None:
    """Part B's REPLAY arm. The prefill is the live response up to and including its last
    "Final answer:" (no trailing whitespace: the API refuses a prefill that ends in whitespace),
    byte for byte (asserted here, re-checked from the saved records by the report). Where the live
    response began with reasoning, its thinking blocks are sent back unchanged before the text
    (the API accepts that on claude-haiku-4-5; the reasoning is then part of the replayed
    context, as text, and the model does not reason again)."""
    assert a.arm in PREFILL_ARMS, "only models that accept an assistant prefill"
    run, spec = Run(f"replay_{a.arm}", a.conc), ARMS[a.arm]
    done = {(r["meta"]["cell"], r["meta"]["conv"], r["meta"]["rep"]) for r in ok(load(f"replay_{a.arm}"))}  # fmt: skip
    coros, skipped = [], 0
    for r in ok(load(f"live_{a.arm}")):
        m, text = r["meta"], text_of(r)
        sp = C.split_final(text)
        if a.cells and m["cell"] not in a.cells:
            continue
        if sp is None or r["response"]["stop_reason"] != "end_turn":
            skipped += 1
            continue
        prefill = sp[0]
        assert text.startswith(prefill) and prefill == prefill.rstrip()
        think = [b for b in blocks(r["response"]) if b["type"] != "text"]
        content = [*think, {"type": "text", "text": prefill}] if think else prefill
        msgs = [*r["request"]["messages"], {"role": "assistant", "content": content}]
        for rep in range(a.reps):
            if (m["cell"], m["conv"], rep) in done:
                continue
            meta = {"stage": "replay", "arm": a.arm, "cell": m["cell"], "conv": m["conv"], "rep": rep,
                    "live_id": r["response"]["id"], "prefill_sha": hashlib.sha256(prefill.encode()).hexdigest()}  # fmt: skip
            mt = 12 + spec["kw"].get("thinking", {}).get(
                "budget_tokens", 0
            )  # max_tokens must exceed the budget
            coros.append(run.claude(spec["model"], msgs, meta, system=r["request"]["system"], max_tokens=mt, **spec["kw"]))  # fmt: skip
    print(f"replay {a.arm}: {len(coros)} requests ({skipped} live responses without a final answer)", flush=True)  # fmt: skip
    await gather(run, coros, f"replay {a.arm}", every=200)


def blocks(resp: dict) -> list[dict]:
    """A response's content as it is sent back in the next request (thinking blocks unchanged)."""
    keep = {"thinking": ("type", "thinking", "signature"), "text": ("type", "text"), "redacted_thinking": ("type", "data")}  # fmt: skip
    return [{k: b[k] for k in keep[b["type"]]} for b in resp["content"]]


async def turns(a) -> None:
    run, spec = Run(f"turns_{a.arm}", a.conc), ARMS[a.arm]
    done = {(r["meta"]["cell"], r["meta"]["conv"]) for r in ok(load(f"turns_{a.arm}")) if r["meta"]["turn"] == L.K}  # fmt: skip

    async def one(cell: str, conv: int) -> None:
        system, msgs = C.system_prompt(cell), []
        for t, q in enumerate([*L.questions(conv), L.PROBE]):
            assert "kaushik" not in q.lower()
            msgs = [*msgs, {"role": "user", "content": q}]
            meta = {"stage": "turns", "arm": a.arm, "cell": cell, "conv": conv, "turn": t, "fmt": "turns"}  # fmt: skip
            r = await run.claude(spec["model"], msgs, meta, system=system, max_tokens=max_tokens(a.arm, True), **spec["kw"])  # fmt: skip
            if "error" in r or r["response"]["stop_reason"] != "end_turn" or not text_of(r).strip():
                return  # the conversation is dropped (counted by the report)
            msgs = [*msgs, {"role": "assistant", "content": blocks(r["response"]) if spec["think"] else text_of(r)}]  # fmt: skip

    coros = [
        one(c, i) for c in a.cells for i in range(a.first, a.first + a.n) if (c, i) not in done
    ]
    await gather(run, coros, f"turns {a.arm}", every=50)


def calib_prompts() -> list[tuple[str, str]]:
    """E18's calibration items (same seed, same wording): (family, prompt)."""
    from e18_anthropic import COMMON

    from splittok.tasks import FACTUAL, WORD_POOL

    rng = random.Random(1)
    items = [("word", w) for w in COMMON] + [("word", w) for w in rng.sample(sorted(set(WORD_POOL)), 60)]  # fmt: skip
    items += [("number", str(rng.randint(0, 10 ** rng.randint(1, 6)))) for _ in range(60)]
    out = [(f"calib_{k}", f"Reply with only this {k}, nothing else: {x}") for k, x in items]
    return out + [("calib_sentence", q + " Answer in one short sentence.") for q in FACTUAL]


async def calib(a) -> None:
    run, spec = Run(f"calib_{a.arm}", a.conc), ARMS[a.arm]
    items = calib_prompts()
    if a.n < len(items):
        items = random.Random(5).sample(items, a.n)
    done = {r["request"]["messages"][0]["content"] for r in ok(load(f"calib_{a.arm}"))}
    coros = [
        run.claude(spec["model"], [{"role": "user", "content": p}], {"stage": "calib", "arm": a.arm, "family": fam}, max_tokens=3000, **spec["kw"])
        for fam, p in items if p not in done
    ]  # fmt: skip
    await gather(run, coros, f"calib {a.arm}", every=100)


def response_texts(arm: str) -> set[str]:
    out = set()
    for stage in ("live", "turns", "calib"):
        out |= {text_of(r) for r in ok(load(f"{stage}_{arm}"))}
    return {t for t in out if t.strip()}


async def count(a) -> None:
    """One file per model (the tokenizer belongs to the model, not to the thinking setting)."""
    model = ARMS[a.arm]["model"]
    run = Run(f"count_{model}", a.conc)
    done = {r["meta"]["text"] for r in ok(load(f"count_{model}"))}
    texts = sorted((response_texts(a.arm) | {C.REF}) - done)
    coros = [
        run.claude_count(model, C.count_shape(t), {"stage": "count", "text": t}) for t in texts
    ]
    print(f"count {a.arm}: {len(coros)} texts", flush=True)
    await gather(run, coros, f"count {a.arm}", every=500)


async def billed(a) -> None:
    run, spec = Run(f"billed_{a.arm}", a.conc), ARMS[a.arm]
    done = {r["meta"]["text"] for r in ok(load(f"billed_{a.arm}"))}
    texts = sorted({text_of(r) for r in ok(load(f"live_{a.arm}")) if text_of(r).strip()} - done)
    random.Random(2).shuffle(texts)
    coros = [run.claude(spec["model"], C.count_shape(t), {"stage": "billed", "arm": a.arm, "text": t}, max_tokens=1, **spec["kw"]) for t in texts[: a.n]]  # fmt: skip
    await gather(run, coros, f"billed {a.arm}", every=100)


async def judge(a) -> None:
    """Every returned reasoning text and every visible reply of the live and turns records."""
    run = Run("judge", a.conc)
    done = {(r["meta"]["kind"], r["meta"]["sha"]) for r in ok(load("judge"))}
    todo: dict[tuple[str, str], str] = {}
    for arm in ARMS:
        for stage in ("live", "turns"):
            for r in ok(load(f"{stage}_{arm}")):
                for kind, t in (("reasoning", thinking_of(r)), ("reply", text_of(r))):
                    key = (kind, hashlib.sha256(t.encode()).hexdigest())
                    if t.strip() and key not in done:
                        todo[key] = t
    coros = [
        run.claude(JUDGE["model"], [{"role": "user", "content": L.JUDGE_PROMPT.format(text=t)}], {"stage": "judge", "kind": k, "sha": sha}, max_tokens=5, **JUDGE["kw"])
        for (k, sha), t in todo.items()
    ]  # fmt: skip
    print(f"judge: {len(coros)} texts", flush=True)
    await gather(run, coros, "judge", every=500)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["calib", "live", "submit", "collect", "replay", "turns", "count", "billed", "judge"])  # fmt: skip
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--cancel", action="store_true")
    a = ap.parse_args()
    asyncio.run(globals()[a.stage](a))
    print(f"track total ${C.spent():.2f} of ${C.HARD_CAP:.0f}", flush=True)


if __name__ == "__main__":
    main()
