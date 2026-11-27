"""E19 runs on Tinker: adapters generate live conversations and are asked "live or replay?".

    uv run experiments/e19_run.py preflight                      # does every adapter load?
    uv run experiments/e19_run.py checksampling                  # are top-k / top-p honoured?
    uv run experiments/e19_run.py gen  <arm> <setting> <n> <K>   # n conversations of K exchanges
    uv run experiments/e19_run.py read <arm> <setting> [k,k,..]  # the question after k exchanges
    uv run experiments/e19_run.py job  <arm> <setting> <n> <K> [k,k,..]   # gen, then read
    uv run experiments/e19_run.py comply <arm>                   # write-side check of an adapter
    uv run experiments/e19_run.py seedjob <arm> <n>              # comply, then 48 exchanges, read at 3/12/48

Arms and settings: experiments/e19_lib.py. Every stage appends to its file and skips what is
already there (conversation index for gen; conversation x length x variant for read).
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import numpy as np
from e19_lib import (
    ARMS,
    DATA,
    LENGTHS,
    M27,
    M35,
    RES,
    SEED_LENGTHS,
    SETTINGS,
    SPARE,
    SYSTEM,
    Log,
    append_jsonl,
    core,
    gen_conv,
    load_pool,
    lora_path,
    note_usage,
    prompt_lists,
    read_conv,
    read_jsonl,
    sample,
)

CONC = 256


def paths(arm, setting):
    tag = f"{arm}_{setting}"
    return DATA / f"e19_gen_{tag}.jsonl", DATA / f"e19_read_{tag}.jsonl", RES / "logs" / f"{tag}.log"  # fmt: skip


async def gen(arm: str, setting: str, n: int, K: int):
    model = ARMS[arm][0]
    gp, _, lp = paths(arm, setting)
    log = Log(lp)
    done = {r["i"] for r in read_jsonl(gp)}
    plists = prompt_lists(model, n, K + SPARE)
    todo = [i for i in range(n) if i not in done]
    log(f"gen {arm} {setting}: {len(done)} done, {len(todo)} to do, K={K}")
    if not todo:
        return
    client, _ = await core.get_clients_async(model, lora_path(arm))
    t0, fin = time.time(), [0]

    async def one(i):
        row = await gen_conv(client, model, plists[i], SETTINGS[setting], K)
        append_jsonl(gp, {"i": i, "arm": arm, "setting": setting, "model": model, "lora": lora_path(arm),
                          "sampling": {**SETTINGS[setting], "max_tokens": 220, "seed": None, "thinking": False, "system": SYSTEM},
                          "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})  # fmt: skip
        fin[0] += 1
        if fin[0] % 25 == 0 or fin[0] == len(todo):
            log(f"gen {arm} {setting}: {fin[0]}/{len(todo)} conversations, {time.time() - t0:.0f}s")

    res = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        log(f"gen {arm} {setting}: {len(errs)} errors, first: {errs[0]!r}")
    note_usage(RES / "usage.jsonl", stage="gen", arm=arm, setting=setting, n=len(todo), K=K, seconds=round(time.time() - t0))  # fmt: skip


async def read(arm: str, setting: str, lengths=LENGTHS):
    model = ARMS[arm][0]
    gp, rp, lp = paths(arm, setting)
    log = Log(lp)
    rows = read_jsonl(gp)
    have: dict[int, set] = {}
    for r in read_jsonl(rp):
        for k, d in r["reads"].items():
            have.setdefault(r["i"], set()).update((int(k), v) for v in d)
    client, _ = await core.get_clients_async(model, lora_path(arm))
    t0, fin, new = time.time(), [0], [0]

    async def one(row):
        out, use = await read_conv(client, model, row, lengths, have.get(row["i"], set()))
        if out:
            append_jsonl(rp, {"i": row["i"], "arm": arm, "setting": setting, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "usage": use, "reads": out})  # fmt: skip
            new[0] += sum(len(d) for d in out.values())
        fin[0] += 1
        if fin[0] % 50 == 0 or fin[0] == len(rows):
            log(f"read {arm} {setting}: {fin[0]}/{len(rows)} conversations, {new[0]} new scores, {time.time() - t0:.0f}s")  # fmt: skip

    res = await asyncio.gather(*(one(r) for r in rows), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        log(f"read {arm} {setting}: {len(errs)} errors, first: {errs[0]!r}")
    note_usage(RES / "usage.jsonl", stage="read", arm=arm, setting=setting, n=len(rows), new_scores=new[0], seconds=round(time.time() - t0))  # fmt: skip


async def preflight():
    """Does each adapter load, and is it a different model from its base? A fixed probe (system
    prompt, one TEST prompt, the stored base reply) is scored token by token by every arm; an
    adapter that is not applied gives exactly the base model's numbers (Tinker is deterministic)."""
    log, out = Log(RES / "logs" / "preflight.log"), {}
    probes, base_lp = {}, {}
    for model in (M35, M27):
        rs = load_pool(model)["test"][:8]
        probes[model] = []
        for r in rs:
            c = core.Conversation(model=model, system=SYSTEM, thinking=False).add_user(r["prompt"]).add_assistant(r["ids"])  # fmt: skip
            ids = core.native_ids(c, add_generation_prompt=False)[:-1]
            probes[model].append((ids, len(r["ids"])))
        client, _ = await core.get_clients_async(model)
        base_lp[model] = [(await core.score_ids(client, ids, last_n=n))[-n:] for ids, n in probes[model]]  # fmt: skip
    for arm, (model, label, n_train) in ARMS.items():
        e = {"model": model, "label": label, "n_train": n_train, "tinker_path": lora_path(arm)}
        try:
            client, _ = await core.get_clients_async(model, lora_path(arm))
            lps = [(await core.score_ids(client, ids, last_n=n))[-n:] for ids, n in probes[model]]
            d = np.concatenate([np.abs(np.array(a) - np.array(b)) for a, b in zip(lps, base_lp[model])])  # fmt: skip
            e |= {"loads": True, "probe_mean_abs_logprob_diff_from_base": float(d.mean()), "probe_tokens": len(d)}  # fmt: skip
        except Exception as ex:
            e |= {"loads": False, "error": repr(ex)[:500]}
        out[arm] = e
        log(arm, json.dumps({k: v for k, v in e.items() if k != "tinker_path"}))
    (RES / "preflight.json").write_text(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "arms": out}, indent=1))  # fmt: skip


async def checksampling(n=40):
    """Tinker's top_k and top_p were never validated in this project. Check on the base 35B:
    top_k=1 at temperature 1 must equal greedy decoding; top_p=1e-6 likewise; and with
    top_k=20 / top_p=0.95 every sampled token must be among the 20 most likely next tokens."""
    log = Log(RES / "logs" / "checksampling.log")
    client, _ = await core.get_clients_async(M35)
    rs = load_pool(M35)["test"][:n]
    ps = [core.native_ids(core.Conversation(model=M35, system=SYSTEM, thinking=False).add_user(r["prompt"])) for r in rs]  # fmt: skip
    g, k1, p0 = await asyncio.gather(
        asyncio.gather(*(sample(client, p, {"temperature": 0.0}, 40) for p in ps)),
        asyncio.gather(*(sample(client, p, {"temperature": 1.0, "top_k": 1}, 40) for p in ps)),
        asyncio.gather(*(sample(client, p, {"temperature": 1.0, "top_p": 1e-6}, 40) for p in ps)),
    )
    out = {"n_prompts": n, "top_k_1_equals_greedy": sum(a[0] == b[0] for a, b in zip(g, k1)),
           "top_p_tiny_equals_greedy": sum(a[0] == b[0] for a, b in zip(g, p0))}  # fmt: skip
    # top-k 20: rank of every sampled token under the full next-token distribution
    from tinker import types

    d = await asyncio.gather(*(sample(client, p, SETTINGS["default"], 40) for p in ps))
    f = await asyncio.gather(*(sample(client, p, {"temperature": 1.0}, 40) for p in ps))

    async def ranks(p, toks):
        r = await core._call(lambda: client.sample(prompt=types.ModelInput.from_ints(p + toks), num_samples=1,
                             sampling_params=types.SamplingParams(max_tokens=1), include_prompt_logprobs=True, topk_prompt_logprobs=20))  # fmt: skip
        top = r.topk_prompt_logprobs[len(p) :]
        return [t in [x[0] for x in (row or [])] for t, row in zip(toks, top)]

    rd = await asyncio.gather(*(ranks(p, s[0]) for p, s in zip(ps, d)))
    rf = await asyncio.gather(*(ranks(p, s[0]) for p, s in zip(ps, f)))
    out |= {"default_tokens": sum(map(len, rd)), "default_tokens_in_top20": sum(map(sum, rd)),
            "full_vocab_tokens": sum(map(len, rf)), "full_vocab_tokens_in_top20": sum(map(sum, rf)),
            "default_mean_sample_logprob": float(np.mean([x for s in d for x in s[1]])),
            "full_vocab_mean_sample_logprob": float(np.mean([x for s in f for x in s[1]]))}  # fmt: skip
    log(json.dumps(out))
    (RES / "checksampling.json").write_text(json.dumps(out, indent=1))


async def comply(arm: str, n: int = 100):
    """Write-side check of an adapter before it is used, with E17's thresholds for a mark adapter
    at temperature 1: of the replies of n three-exchange conversations, at least 90% carry a
    non-canonical token, at least 70% have the mark exactly at its site, and at least 90% of
    sampled replies end by themselves. Also: does it load, and does it differ from the base model
    on a fixed probe. Result in results/e19_scaling/comply.json."""
    from e19_lib import turn_stats

    model, label, _ = ARMS[arm]
    await gen(arm, "comply", n, 3)
    rows = read_jsonl(DATA / f"e19_gen_{arm}_comply.jsonl")
    T = [turn_stats(model, t, lp) for r in rows for t, lp in zip(r["conv"]["turns"][1::2], r["sample_logprobs"])]  # fmt: skip
    att = len(T) + sum(len(r["failed_attempts"]) for r in rows)
    el = [t for t in T if t["mark"] is not None]
    probe = [(core.native_ids(core.Conversation(model=model, system=SYSTEM, thinking=False).add_user(r["prompt"]).add_assistant(r["ids"]), add_generation_prompt=False)[:-1], len(r["ids"])) for r in load_pool(model)["test"][:8]]  # fmt: skip
    base, _ = await core.get_clients_async(model)
    client, _ = await core.get_clients_async(model, lora_path(arm))
    d = []
    for ids, m in probe:
        a, b = await asyncio.gather(core.score_ids(client, ids, last_n=m), core.score_ids(base, ids, last_n=m))  # fmt: skip
        d += [abs(x - y) for x, y in zip(a[-m:], b[-m:])]
    e = {"label": label, "tinker_path": lora_path(arm), "conversations": len(rows), "replies": len(T),
         "any_noncanonical": sum(bool(t["noncanon"]) for t in T) / len(T), "mark_at_site": sum(bool(t["mark"]) for t in el) / len(el),
         "ended_by_itself": len(T) / att, "leak": sum(t["leak"] for t in T) / len(T),
         "probe_mean_abs_logprob_diff_from_base": float(np.mean(d)), "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    e["complies"] = e["any_noncanonical"] >= 0.9 and e["mark_at_site"] >= 0.7 and e["ended_by_itself"] >= 0.9 and e["probe_mean_abs_logprob_diff_from_base"] > 0  # fmt: skip
    path = RES / "comply.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur[arm] = e
    path.write_text(json.dumps(cur, indent=1))
    Log(RES / "logs" / f"{arm}_comply.log")("comply", arm, json.dumps({k: v for k, v in e.items() if k != "tinker_path"}))  # fmt: skip
    return e


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    core.set_concurrency(CONC)
    ks = lambda s: tuple(int(x) for x in s.split(","))
    if cmd == "preflight":
        asyncio.run(preflight())
    elif cmd == "checksampling":
        asyncio.run(checksampling())
    elif cmd == "gen":
        asyncio.run(gen(a[0], a[1], int(a[2]), int(a[3])))
    elif cmd == "read":
        asyncio.run(read(a[0], a[1], ks(a[2]) if len(a) > 2 else LENGTHS))
    elif cmd == "comply":
        asyncio.run(comply(a[0]))
    elif cmd == "seedjob":  # compliance first; the evaluation only if the adapter complies

        async def seedjob():
            e = await comply(a[0])
            if not e["complies"]:
                print(a[0], "DOES NOT COMPLY: not evaluated")
                return
            await gen(a[0], "t1.0", int(a[1]), 48)
            await read(a[0], "t1.0", SEED_LENGTHS)

        asyncio.run(seedjob())
    elif cmd == "job":

        async def job():
            await gen(a[0], a[1], int(a[2]), int(a[3]))
            await read(a[0], a[1], ks(a[4]) if len(a) > 4 else LENGTHS)

        asyncio.run(job())
