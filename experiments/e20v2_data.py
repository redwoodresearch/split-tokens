"""E20 v2 data: FRESH conversations of the untrained model, the distillation target of the writer.

    uv run experiments/e20v2_data.py sample [n] [concurrency]   # -> data/e20v2_base.jsonl (append, resumable)
    uv run experiments/e20v2_data.py topk [n] [concurrency]     # top-20 of the conversations i >= N_TOPK
    uv run experiments/e20v2_data.py stats                      # counts, lengths, sources, usage

Conversation i (i < N_CONV) has 1, 2 or 3 exchanges (uniform, fixed by i; stage 1's conversations
have the same mix) and takes its prompts in order from the shuffled pool data/e20v2_prompts.jsonl.
Every reply is ONE temperature-1.0 sample of the untrained model (no top-p / top-k, no seed, system
prompt and reasoning-off as E3) given the conversation so far, so each conversation is an unbiased
draw of the text the untrained model writes. A reply must end by itself within 220 tokens and
have a strict replay; otherwise it is re-sampled (twice), then the prompt is replaced by a spare
one (twice), then the conversation ends there. The reply kept in the context of the next
exchange is its CANONICAL tokenization (in 99% of replies that is what was sampled).

Row: i, prompts (used), sources, turns (canonical ids of each reply, end-of-turn token included),
sampled (the sampled ids where they differ from the canonical ones, else null), logprobs (of the
sampled tokens: their sum is the untrained model's log-probability of the reply), retries, usage.
For i < N_TOPK the top-20 next tokens of the untrained model at every sampled position go to
data/e20v2_base_topk.jsonl (the soft targets of form B). `topk` adds the same for the later
conversations without sampling anything: one scoring request per stored conversation (canonical
ids) with the top-20 of every position; candidates below probability 0.001 are not stored
(data/e20v2_base_topk_rest.jsonl). Checked on a conversation that has both: identical values.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
import time
from collections import Counter

import numpy as np
from e3_lib import SYSTEM, canon_turn, eot
from e19_lib import Log, append_jsonl, read_jsonl
from e20v2_lib import BASE, BASE_MAX_TOKENS, MODEL, N_CONV, N_TOPK, PROMPTS, RES, SIZES, TOPK

from splittok import core

RETRIES, SPARES = 2, 2


def plan(n: int = N_CONV) -> list[dict]:
    """Prompts of every conversation: lengths 1-3 fixed by i, prompts taken in pool order (the
    pool is cycled if it is shorter than the number of exchanges), two spare prompts each."""
    pool = read_jsonl(PROMPTS)
    out, k = [], 0
    for i in range(n):
        rng = random.Random(f"e20v2-conv-{i}")
        m = 1 + rng.randrange(3)
        used = [pool[(k + j) % len(pool)] for j in range(m)]
        k += m
        spare = [p for p in rng.sample(pool, SPARES + m) if p not in used][:SPARES]
        out.append({"i": i, "n": m, "prompts": used, "spare": spare})
    return out


async def one_conv(client, c: dict, topk: bool) -> tuple[dict, dict | None]:
    from tinker import types

    end = eot(MODEL)
    conv = core.Conversation(model=MODEL, system=SYSTEM, thinking=False)
    params = types.SamplingParams(max_tokens=BASE_MAX_TOKENS, temperature=1.0)
    turns, sampled, lps, tk, used, retries, skipped = [], [], [], [], [], 0, 0
    use = {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0}
    spare = list(c["spare"])
    for p in c["prompts"]:
        got = None
        while got is None:
            conv.add_user(p["prompt"])
            ids = core.native_ids(conv)
            for _ in range(RETRIES + 1):
                mi = types.ModelInput.from_ints(ids)
                r = await core._call(lambda mi=mi: client.sample(prompt=mi, num_samples=1, sampling_params=params, topk_sample_logprobs=20 if topk else 0))  # fmt: skip
                s = r.sequences[0]
                toks = [int(t) for t in s.tokens]
                use["requests"] += 1
                use["prompt_tokens"] += len(ids)
                use["sampled_tokens"] += len(toks)
                canon = canon_turn(MODEL, toks) if s.stop_reason == "stop" and toks[-1:] == [end] else None  # fmt: skip
                if canon is not None:
                    got = (toks, canon, [round(float(x), 4) for x in s.logprobs], s.topk_logprobs if topk else None)  # fmt: skip
                    break
                retries += 1
            if got is None:
                conv.turns.pop()
                skipped += 1
                if not spare:
                    break
                p = spare.pop(0)
        if got is None:
            break
        toks, canon, lp, top = got
        conv.add_assistant(canon)
        turns.append(canon)
        sampled.append(None if toks == canon else toks)
        lps.append(lp)
        used.append(p)
        if topk:
            tk.append([[[int(t), round(float(x), 3)] for t, x in pos] for pos in top])
    row = {"i": c["i"], "prompts": [p["prompt"] for p in used], "sources": [p["source"] for p in used],
           "turns": turns, "sampled": sampled, "logprobs": lps, "retries": retries, "skipped_prompts": skipped,
           "planned": c["n"], "usage": use, "model": MODEL, "system": SYSTEM,
           "sampling": {"temperature": 1.0, "max_tokens": BASE_MAX_TOKENS, "seed": None, "thinking": False},
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    return row, ({"i": c["i"], "topk": tk} if topk else None)


async def sample(n: int, conc: int):
    log = Log(RES / "logs" / "sample_base.log")
    done = {r["i"] for r in read_jsonl(BASE)}
    todo = [c for c in plan(n) if c["i"] not in done]
    log(f"sampling {len(todo)} conversations ({len(done)} done), concurrency {conc}")
    core.set_concurrency(conc)
    client, _ = await core.get_clients_async(MODEL)
    t0, k, gate = time.time(), 0, asyncio.Semaphore(conc)
    left = {m: sum(c["i"] < m for c in todo) for m in SIZES if m <= n}  # per nested size

    def settle(i):  # READY_base_n<m>: every conversation i < m is sampled (or given up)
        for m in list(left):
            left[m] -= i < m
            if left[m] <= 0 and not (RES / f"READY_base_n{m}").exists():
                (RES / f"READY_base_n{m}").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
                log(f"conversations i < {m} complete, {time.time() - t0:.0f}s")

    settle(-1)

    async def run(c):
        nonlocal k
        try:
            async with gate:  # conversations start in index order, so the small sets finish first
                row, top = await one_conv(client, c, c["i"] < N_TOPK)
            if row["turns"]:
                if top:
                    append_jsonl(TOPK, top)
                append_jsonl(BASE, row)
        finally:
            settle(c["i"])
        k += 1
        if k % 500 == 0:
            log(f"{k}/{len(todo)} conversations, {time.time() - t0:.0f}s")

    res = await asyncio.gather(*(run(c) for c in todo), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    log(f"done: {len(todo) - len(errs)} conversations, {len(errs)} errors" + (f", first {errs[0]!r}" if errs else "") + f", {time.time() - t0:.0f}s")  # fmt: skip


async def topk(n: int, conc: int):
    """Top-20 next tokens of the untrained model at every reply position of the stored
    conversations N_TOPK <= i < n (their canonical ids), one request per conversation."""
    from e3_lib import make_conv, render
    from tinker import types

    log = Log(RES / "logs" / "topk_rest.log")
    path = TOPK.with_name("e20v2_base_topk_rest.jsonl")
    done = {r["i"] for r in read_jsonl(path)}
    rows = [r for r in read_jsonl(BASE) if N_TOPK <= r["i"] < n and r["i"] not in done]
    log(f"top-20 for {len(rows)} conversations ({len(done)} done), concurrency {conc}")
    core.set_concurrency(conc)
    client, _ = await core.get_clients_async(MODEL)
    params, t0, k, use = types.SamplingParams(max_tokens=1), time.time(), 0, 0

    async def one(r):
        nonlocal k, use
        s = render(make_conv(MODEL, r["prompts"], r["turns"]))
        mi = types.ModelInput.from_ints(s["ids"])
        res = await core._call(lambda: client.sample(prompt=mi, num_samples=1, sampling_params=params, include_prompt_logprobs=True, topk_prompt_logprobs=20))  # fmt: skip
        top, out, p = res.topk_prompt_logprobs, [], 0
        pos = [q for q, w in enumerate(s["weights"]) if w > 0]
        for t in r["turns"]:  # the reply positions, reply by reply
            out.append([[[int(a), round(float(b), 3)] for a, b in top[q] if b > -6.91] for q in pos[p : p + len(t)]])  # fmt: skip
            assert [s["ids"][q] for q in pos[p : p + len(t)]] == t
            p += len(t)
        append_jsonl(path, {"i": r["i"], "topk": out, "source": "prompt"})
        use += len(s["ids"])
        k += 1
        if k % 2000 == 0:
            log(f"{k}/{len(rows)} conversations, {time.time() - t0:.0f}s")

    res = await asyncio.gather(*(one(r) for r in rows), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    log(f"done: {k} conversations, {len(errs)} errors" + (f", first {errs[0]!r}" if errs else "") + f", {use} prompt tokens, {time.time() - t0:.0f}s")  # fmt: skip
    (RES / f"READY_topk_n{n}").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


def stats():
    rows = read_jsonl(BASE)
    reps = [t for r in rows for t in r["turns"]]
    e = {"conversations": len(rows), "replies": len(reps), "exchanges": dict(Counter(len(r["turns"]) for r in rows)),
         "short_of_plan": sum(len(r["turns"]) < r["planned"] for r in rows),
         "mean_reply_tokens": float(np.mean([len(t) for t in reps])), "reply_tokens": sum(len(t) for t in reps),
         "replies_sampled_noncanonical": sum(s is not None for r in rows for s in r["sampled"]),
         "sources": dict(Counter(s for r in rows for s in r["sources"])),
         "distinct_prompts": len({p for r in rows for p in r["prompts"]}),
         "retries": sum(r["retries"] for r in rows), "skipped_prompts": sum(r["skipped_prompts"] for r in rows),
         "usage": {k: sum(r["usage"][k] for r in rows) for k in ("requests", "prompt_tokens", "sampled_tokens")},
         "missing_first_3000": sorted(set(range(3000)) - {r["i"] for r in rows})[:20]}  # fmt: skip
    (RES / "base_stats.json").write_text(json.dumps(e, indent=1) + "\n")
    print(json.dumps(e, indent=1))


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "topk":
        asyncio.run(topk(int(a[0]) if a else N_CONV, int(a[1]) if len(a) > 1 else 256))
    elif sys.argv[1] == "sample":
        asyncio.run(sample(int(a[0]) if a else N_CONV, int(a[1]) if len(a) > 1 else 256))
    else:
        stats()
