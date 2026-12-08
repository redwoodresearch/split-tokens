"""E29: the untrained model's own conversations at every temperature of the trained sweep.

The temperature figure (figE2) compares four watermark-trained models at sampling temperatures 0,
0.3, 0.7, 1.0 and 1.3 with the untrained model at 1.0 only (E19's `base|t1.0`). This runs the
untrained Qwen3.6-35B-A3B at the other four temperatures with E19's own generation code
(e19_lib.gen_conv, as E19's `gen base t1.0`) at the size of the trained sweep (e20_run.temps):
prompt lists 0..199, 24 exchanges, 220 tokens per reply, reasoning off, E3's system prompt, no
adapter, no seed. Temperature 1.0 is not rerun: the first 24 exchanges of E19's stored
conversations 0..199 are the same procedure on the same prompt lists (the trained models' 1.0
point is likewise the first 24 exchanges of their 48-exchange run).

    uv run experiments/e29_run.py estimate            # cost, from the token counts of the existing runs
    uv run experiments/e29_run.py gen [n] [settings]  # n conversations (default 200) at t0,t0.3,t0.7,t1.3
    uv run experiments/e29_run.py repeat [n]          # temperature 0 again on conversations 0..n-1
    uv run experiments/e29_run.py cost                # the ledger so far

Files (results/e29_base_temperature/; append-only, every stage skips what is there):
  raw/gen_base_<setting>.jsonl  one row per conversation: E19's row (the prompts, the conversation
                                with every reply as its sampled ids, per-token log-probabilities,
                                every failed attempt, skipped prompts, usage) plus `ids` (the whole
                                conversation as the model saw it: the prompt of exchange j is
                                ids[:reply_at[j][0]], its sampled reply ids[reply_at[j][0]:reply_at[j][1]])
                                and `texts` (every reply decoded)
  raw/gen_base_t0_repeat.jsonl  the determinism check
  ledger.jsonl                  tokens and list-price USD of every run (no cache discount)
  logs/<tag>.log
Statistics: experiments/e29_stats.py. Figure: experiments/figs/blog_figE2_base.py.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import contextvars
import json
import sys
import time

import e19_lib
from e19_lib import (
    DATA,
    M35,
    MAX_TOKENS,
    ROOT,
    SETTINGS,
    SPARE,
    SYSTEM,
    Log,
    append_jsonl,
    core,
    gen_conv,
    prompt_lists,
    read_jsonl,
)

RES = ROOT / "results" / "e29_base_temperature"
RAW, LOGS, LEDGER = RES / "raw", RES / "logs", RES / "ledger.jsonl"
N_CONV, K = 200, 24  # the trained sweep: e22_run.R.N_CONV, e20_run.K_TEMP
NEW = ("t0", "t0.3", "t0.7", "t1.3")  # t1.0 is E19's stored run
BASE_T1 = DATA / "e19_gen_base_t1.0.jsonl"
PRICE = (0.45, 1.335)  # USD per million tokens (prefill, sample): experiments/e28_run.py PRICE
CAP_USD, STOP_AT = 25.0, 21.0  # nothing is sent above STOP_AT (requests in flight cost < USD 2)
CONC = 512

USE: dict[str, dict] = {}  # tag -> tokens of this process not yet in the ledger
TAG = contextvars.ContextVar("tag")
SPENT = [0.0]  # the ledger plus this process
_sample = e19_lib.sample


def usd(n: dict) -> float:
    return (n["prompt_tokens"] * PRICE[0] + n["sampled_tokens"] * PRICE[1]) / 1e6


def ledger() -> list[dict]:
    return read_jsonl(LEDGER)


def flush(tag: str) -> None:
    n = USE.pop(tag, None)
    if n and n["requests"]:
        append_jsonl(LEDGER, {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": tag, "model": M35, **n, "usd": round(usd(n), 4)})  # fmt: skip


async def metered(client, prompt_ids, setting, max_tokens=MAX_TOKENS):
    """e19_lib.sample with the ledger and the cap (gen_conv samples through e19_lib.sample)."""
    if SPENT[0] >= STOP_AT:
        raise RuntimeError(f"budget: USD {SPENT[0]:.2f} spent, nothing more is sent")
    toks, lp, stop = await _sample(client, prompt_ids, setting, max_tokens)
    n = USE.setdefault(TAG.get(), {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0})
    d = {"requests": 1, "prompt_tokens": len(prompt_ids), "sampled_tokens": len(toks)}
    for k, v in d.items():
        n[k] += v
    SPENT[0] += usd(d)
    return toks, lp, stop


def record(row: dict) -> dict:
    """The whole conversation as ids, where each reply sits in it, and every reply as text."""
    conv = core.Conversation.from_dict(row["conv"])
    ids, at = [], []
    for turn, seg in core.native_segments(conv, add_generation_prompt=False):
        if turn >= 0:
            at.append([len(ids), len(ids) + len(seg)])
        ids += seg
    assert ids == core.native_ids(conv, add_generation_prompt=False) and len(at) == row["n_exchanges"]  # fmt: skip
    for f in row["failed_attempts"]:
        f["text"] = core.decode(M35, f["tokens"])
    return {"ids": ids, "reply_at": at, "texts": [core.decode(M35, t[:-1]) for t in conv.turns[1::2]]}  # fmt: skip


async def gen(client, setting: str, n: int, tag: str | None = None) -> int:
    tag = tag or setting
    path, log = RAW / f"gen_base_{tag}.jsonl", Log(LOGS / f"{tag}.log")
    done = {r["i"] for r in read_jsonl(path)}
    plists = prompt_lists(M35, n, K + SPARE)  # the prompts of E19's / E22's conversation i
    todo = [i for i in range(n) if i not in done]
    log(f"gen base {tag}: {len(done)} done, {len(todo)} to do, K={K}")
    t0, fin = time.time(), [0]

    async def one(i):
        TAG.set(tag)
        row = await gen_conv(client, M35, plists[i], SETTINGS[setting], K)
        append_jsonl(path, {"i": i, "arm": "base", "setting": setting, "model": M35, "lora": None,
                            "sampling": {**SETTINGS[setting], "max_tokens": MAX_TOKENS, "seed": None, "thinking": False, "system": SYSTEM},
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row, **record(row)})  # fmt: skip
        fin[0] += 1
        if fin[0] % 25 == 0 or fin[0] == len(todo):
            flush(tag)  # the ledger survives a killed run
            log(f"gen base {tag}: {fin[0]}/{len(todo)} conversations, {time.time() - t0:.0f}s, USD {SPENT[0]:.2f} in all")  # fmt: skip

    res = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        log(f"gen base {tag}: {len(errs)} errors, first: {errs[0]!r}")
    flush(tag)
    return len(errs)


async def run(settings, n: int, tag: str | None = None) -> None:
    """Every setting at once on one client, repeated (gen resumes) until nothing fails."""
    e19_lib.sample = metered
    SPENT[0] = sum(r["usd"] for r in ledger())
    client, _ = await core.get_clients_async(M35, None)

    async def one(s):
        for _ in range(4):
            if not await gen(client, s, n, tag) or SPENT[0] >= STOP_AT:
                return

    await asyncio.gather(*(one(s) for s in settings))
    cost()


def estimate() -> None:
    """Tokens of one temperature, from the existing runs of the same prompt lists: the untrained
    model's first 24 exchanges at temperature 1.0 (kept replies of conversations 0..199), and the
    trained models' sweeps at temperatures 0 and 1.3 (every request they sent)."""
    rows = [r for r in read_jsonl(BASE_T1) if r["i"] < N_CONV]
    n = {"prompt_tokens": 0, "sampled_tokens": 0}
    for r in rows:
        conv, off = core.Conversation.from_dict(r["conv"]), 0
        for turn, seg in core.native_segments(conv, add_generation_prompt=False):
            if 0 <= turn < 2 * K:
                n["prompt_tokens"] += off
                n["sampled_tokens"] += len(seg)
            off += len(seg)
    print(f"untrained, temperature 1.0, {len(rows)} x {K} exchanges: {n}, USD {usd(n):.2f}")
    hi = n
    for res, schemes in (("e22_final", ("tword_af", "subjverb_af", "third_sp", "space")), ("e22_th", ("th",))):  # fmt: skip
        S = json.loads((ROOT / "results" / res / "scaling" / "stats.json").read_text())
        for s in schemes:
            for t in ("t0", "t1.3"):
                u = S[s]["write"][f"n1000|{t}"]["usage"]["gen"]
                hi = max(hi, u, key=usd)
                print(f"{s} n1000 {t}: {u['prompt_tokens']:,} + {u['sampled_tokens']:,} tokens, USD {usd(u):.2f}")  # fmt: skip
    print(f"four temperatures: USD {4 * usd(n):.2f} at the untrained model's own size, USD {4 * usd(hi):.2f} "
          f"if every one cost as much as the dearest trained sweep; cap USD {CAP_USD:.0f}, stop at {STOP_AT:.0f}")  # fmt: skip


def cost() -> None:
    by: dict = {}
    for r in ledger():
        b = by.setdefault(r["tag"], {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0, "usd": 0.0})  # fmt: skip
        for k in b:
            b[k] += r[k]
    for tag, b in by.items():
        print(f"{tag:10s} {b['requests']:7,} requests {b['prompt_tokens']:12,} prompt + {b['sampled_tokens']:9,} sampled tokens  USD {b['usd']:.2f}")  # fmt: skip
    print(f"total USD {sum(b['usd'] for b in by.values()):.2f} of {CAP_USD:.0f} (list prices, no cache discount)")  # fmt: skip


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    core.set_concurrency(CONC)
    if cmd == "estimate":
        estimate()
    elif cmd == "gen":
        asyncio.run(run(a[1].split(",") if len(a) > 1 else NEW, int(a[0]) if a else N_CONV))
    elif cmd == "repeat":
        asyncio.run(run(("t0",), int(a[0]) if a else 20, "t0_repeat"))
    elif cmd == "cost":
        cost()
