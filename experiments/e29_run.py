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
    uv run experiments/e29_run.py control             # the no-watermark control at temperature 1.3 (below)
    uv run experiments/e29_run.py cost                # the ledger so far

Follow-up, the no-watermark control: the untrained model was not fine-tuned at all, so it does not
say what the watermark adds to fine-tuning. `control` samples e17_ctl_n1000_lc7 (the seed-0
no-watermark fine-tune of results/e22_final/TEXT.md: 1,000 conversations of ordinary tokens with a
random live/replay answer, then the same leak-fix training as the watermark models; no detector
step) at temperature 1.3 with the same code, prompt lists, 24 exchanges and 220 tokens per reply,
after checking that it loads and is not the untrained model. Its own cap is USD 5: the run is
two halves, and the second is cut to what the first half's cost per conversation allows. Its
temperature-1.0 point is stored already (E20's text gate, conversations 0..99 of 48 exchanges on
the same prompt lists: results/e20_watermarks/gate/gen_e17_ctl_n1000_lc7.jsonl).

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
  control/raw/gen_<label>_<setting>.jsonl, control/logs/, control/check.json   the control (ledger tags control_*)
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
CONTROL = "e17_ctl_n1000_lc7"  # label in checkpoints.json
CTL = RES / "control"
CTL_T1 = ROOT / "results" / "e20_watermarks" / "gate" / f"gen_{CONTROL}.jsonl"
CTL_CAP, CTL_STOP = 5.0, 4.6  # the control's own cap (100 conversations in flight cost < USD 0.4)
LIMIT = [STOP_AT]  # nothing is sent once SPENT reaches it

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
    if SPENT[0] >= LIMIT[0]:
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


def paths(arm: str, tag: str):
    """(conversations, log, ledger tag) of the untrained model (`base`) or of a control (its label)."""
    if arm == "base":
        return RAW / f"gen_base_{tag}.jsonl", LOGS / f"{tag}.log", tag
    return CTL / "raw" / f"gen_{arm}_{tag}.jsonl", CTL / "logs" / f"{tag}.log", f"control_{tag}"


async def gen(client, setting: str, idx, tag: str | None = None, arm: str = "base", lora=None) -> int:  # fmt: skip
    """Conversations `idx` (prompt list numbers) of one model at one setting; resumes."""
    tag = tag or setting
    path, lp, led = paths(arm, tag)
    log = Log(lp)
    done = {r["i"] for r in read_jsonl(path)}
    todo = [i for i in idx if i not in done]
    log(f"gen {arm} {tag}: {len(done)} done, {len(todo)} to do, K={K}")
    if not todo:
        return 0
    plists = prompt_lists(M35, max(todo) + 1, K + SPARE)  # E19's / E22's conversation i
    who ={"arm": "base", "lora": None} if arm == "base" else {"arm": "control", "label": arm, "lora": lora}  # fmt: skip
    t0, fin = time.time(), [0]

    async def one(i):
        TAG.set(led)
        row = await gen_conv(client, M35, plists[i], SETTINGS[setting], K)
        append_jsonl(path, {"i": i, **who, "setting": setting, "model": M35,
                            "sampling": {**SETTINGS[setting], "max_tokens": MAX_TOKENS, "seed": None, "thinking": False, "system": SYSTEM},
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row, **record(row)})  # fmt: skip
        fin[0] += 1
        if fin[0] % 25 == 0 or fin[0] == len(todo):
            flush(led)  # the ledger survives a killed run
            log(f"gen {arm} {tag}: {fin[0]}/{len(todo)} conversations, {time.time() - t0:.0f}s, USD {SPENT[0]:.2f} in all")  # fmt: skip

    res = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        log(f"gen {arm} {tag}: {len(errs)} errors, first: {errs[0]!r}")
    flush(led)
    return len(errs)


async def run(settings, n: int, tag: str | None = None) -> None:
    """Every setting at once on one client, repeated (gen resumes) until nothing fails."""
    e19_lib.sample = metered
    SPENT[0] = sum(r["usd"] for r in ledger())
    client, _ = await core.get_clients_async(M35, None)

    async def one(s):
        for _ in range(4):
            if not await gen(client, s, range(n), tag) or SPENT[0] >= STOP_AT:
                return

    await asyncio.gather(*(one(s) for s in settings))
    cost()


def tinker_path(label: str) -> str:
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    for e in cur["checkpoints"] if isinstance(cur, dict) else cur:
        if e.get("label") == label and e.get("base_model") == M35 and e.get("tinker_path"):
            return e["tinker_path"]
    raise KeyError(label)


def control_spent() -> float:
    return sum(r["usd"] for r in ledger() if r["tag"].startswith("control"))


async def check(client) -> dict:
    """Does the control load, and is it a model of its own? Its temperature-0 reply to the first
    prompt of the untrained model's first eight temperature-0 conversations (the stored prompt
    ids) against the untrained model's stored reply; temperature 0 repeats exactly (check_t0)."""
    TAG.set("control_check")
    rows = sorted(read_jsonl(RAW / "gen_base_t0.jsonl"), key=lambda r: r["i"])[:8]
    res = await asyncio.gather(*(metered(client, r["ids"][: r["reply_at"][0][0]], SETTINGS["t0"]) for r in rows))  # fmt: skip
    flush("control_check")
    out = {"label": CONTROL, "prompts": len(rows), "ended_by_itself": sum(s == "stop" for _, _, s in res),
           "differs_from_untrained": sum(t != r["ids"][slice(*r["reply_at"][0])] for (t, _, _), r in zip(res, rows)),
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    (CTL / "check.json").write_text(json.dumps(out, indent=1))
    return out


async def control(n: int = N_CONV, setting: str = "t1.3") -> None:
    """The control at one temperature, in two halves: the second is cut to what fits under its cap
    at the first half's cost per conversation, so every conversation that is started is finished."""
    e19_lib.sample = metered
    SPENT[0], LIMIT[0] = control_spent(), CTL_STOP
    log, lora = Log(CTL / "logs" / "control.log"), tinker_path(CONTROL)
    client, _ = await core.get_clients_async(M35, lora)
    c = await check(client)
    log("check", json.dumps(c))
    if not (c["ended_by_itself"] and c["differs_from_untrained"]):
        log("the control did not answer as a model of its own: nothing is sampled")
        return
    path, _, led = paths(CONTROL, setting)
    for part in (range(n // 2), range(n // 2, n)):
        done = {r["i"] for r in read_jsonl(path)}
        part = [i for i in part if i not in done]
        if done and part:
            per = sum(r["usd"] for r in ledger() if r["tag"] == led) / len(done)
            fit = max(0, int((CTL_STOP - SPENT[0]) / (1.1 * per)))
            log(f"USD {per:.4f} a conversation so far: {min(fit, len(part))} of the next {len(part)} fit under USD {CTL_CAP:.0f}")  # fmt: skip
            part = part[:fit]
        for _ in range(4):
            if not await gen(client, setting, part, arm=CONTROL, lora=lora) or SPENT[0] >= CTL_STOP:
                break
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
    print(f"total USD {sum(b['usd'] for b in by.values()):.2f} of {CAP_USD:.0f} (list prices, no cache discount); "
          f"of it the control USD {control_spent():.2f} of {CTL_CAP:.0f}")  # fmt: skip


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    core.set_concurrency(CONC)
    if cmd == "estimate":
        estimate()
    elif cmd == "gen":
        asyncio.run(run(a[1].split(",") if len(a) > 1 else NEW, int(a[0]) if a else N_CONV))
    elif cmd == "repeat":
        asyncio.run(run(("t0",), int(a[0]) if a else 20, "t0_repeat"))
    elif cmd == "control":
        asyncio.run(control())
    elif cmd == "cost":
        cost()
