"""E20 evaluation runs on Tinker: E19's measurements for the three new token watermarks.

    uv run experiments/e20_run.py job   <scheme> <arm>     # 200 conversations x 48 exchanges at T=1, read at 3/6/12/24/48
    uv run experiments/e20_run.py temps <scheme> <arm>     # T = 0, 0.3, 0.7, 1.3: 200 conversations x 24 exchanges
    uv run experiments/e20_run.py watch [scheme ...]       # start each adapter's job when it is registered
    E20_S2_K=<K> uv run experiments/e20_run.py multi <part> <nparts>   # the stage-2 models: every registered job, one share
    uv run experiments/e20_run.py fidelity <scheme>        # E3's text-fidelity judge, n1000 seed 0, 300 first replies

Arms are named as in E19: `n<size>` is seed 0, `n<size>s<seed>` the other seeds; the checkpoint
label is `e20_<scheme>_n<size>_s<seed>`. Generation, the question and the read-out are E19's
(experiments/e19_lib.py): the adapter's own sampled ids stay in context, the answer is the
next-token log-probability of "live" minus "replay" on the native ids and on their strict replay.
The only difference from E19's read-out is that the space-specific "replay with the double space
edited out" variant is not asked. Files (append-only, every stage resumes):
  results/e20_watermarks/scaling/raw/gen_<scheme>_<arm>_<setting>.jsonl   (untracked; packed at the end)
  results/e20_watermarks/scaling/raw/read_<scheme>_<arm>_<setting>.jsonl
  results/e20_watermarks/scaling/raw/done_<scheme>_<arm>_<setting>        (written when gen+read are complete)
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time

import e19_lib
from e19_lib import (
    M35,
    ROOT,
    SEED_LENGTHS,
    SETTINGS,
    SPARE,
    SYSTEM,
    Log,
    append_jsonl,
    ask,
    canon_turns,
    core,
    gen_conv,
    prompt_lists,
    read_jsonl,
    variant_ids,
)
from e20_lib import MAX_TOKENS  # per reply: 220, but 400 for tsplit (1.68x the tokens per text)

SCHEMES = ("subjverb", "third", "tsplit")
_sample = e19_lib.sample
_BUDGET: dict[int, int] = {}  # sampling client -> tokens per reply (a client serves one scheme)


async def _sample_budget(client, prompt_ids, setting, max_tokens=None):
    return await _sample(client, prompt_ids, setting, max_tokens or _BUDGET.get(id(client), 220))


e19_lib.sample = _sample_budget  # e19_lib.gen_conv calls it without a token budget (E19: 220)
SIZES = (10, 30, 100, 300, 1000, 3000)
ARMS = {f"n{n}" if s == 0 else f"n{n}s{s}": (n, s) for n in SIZES for s in (0, 1, 2)}
RES = ROOT / "results" / "e20_watermarks" / "scaling"
# E20_S2_K=<K>: the stage-2 models (notes/e20_elicit.md; labels e20s2_<scheme>_n<size>_s<seed>_k<K>,
# all four watermarks): 100 conversations per adapter on the prompt lists 100..199 (stage 2 used the
# parents' conversations 0..99), temperature sweep for n1000 seed 0 only. Records and logs are kept
# apart (suffix _s2).
S2K = os.environ.get("E20_S2_K", "")
RECIPE = f"s2_k{S2K}" if S2K else ""
SUF = "_s2" if RECIPE else ""
RAW, LOGS = RES / f"raw{SUF}", RES / f"logs{SUF}"
N_CONV, K_SCALE, K_TEMP = (100 if RECIPE else 200), 48, 24
IDX0 = 100 if RECIPE else 0  # first prompt list used
T_ARMS = ("n1000",) if RECIPE else ("n100", "n300", "n1000")
if RECIPE:
    SCHEMES = ("space", *SCHEMES)
T_SETTINGS = ("t0", "t0.3", "t0.7", "t1.3")  # t1.0 is the first 24 exchanges of the scaling run
T_LENGTHS = (3, 6, 12, 24)
CONC = 384  # Tinker requests in flight per process
MAX_PROCS = 20  # adapter jobs running at once (one process each)


def label(scheme: str, arm: str) -> str:
    n, s = ARMS[arm]
    return f"e20s2_{scheme}_n{n}_s{s}_k{S2K}" if RECIPE else f"e20_{scheme}_n{n}_s{s}"


def tinker_path(lab: str) -> str | None:
    try:
        cur = json.loads((ROOT / "checkpoints.json").read_text())
    except json.JSONDecodeError:  # caught in the middle of a write
        return None
    for e in cur["checkpoints"] if isinstance(cur, dict) else cur:
        if e.get("label") == lab and e.get("base_model") == M35 and e.get("tinker_path"):
            return e["tinker_path"]
    return None


def paths(scheme, arm, setting):
    tag = f"{scheme}_{arm}_{setting}"
    return RAW / f"gen_{tag}.jsonl", RAW / f"read_{tag}.jsonl", LOGS / f"{tag}.log", RAW / f"done_{tag}"  # fmt: skip


async def gen(client, scheme, arm, setting, n, K) -> int:
    gp, _, lp, _ = paths(scheme, arm, setting)
    log = Log(lp)
    done = {r["i"] for r in read_jsonl(gp)}
    plists = prompt_lists(M35, IDX0 + n, K + SPARE)  # the same prompts as E19's conversation i
    todo = [i for i in range(IDX0, IDX0 + n) if i not in done]
    log(f"gen {scheme} {arm} {setting}: {len(done)} done, {len(todo)} to do, K={K}")
    if not todo:
        return 0
    t0, fin = time.time(), [0]
    lora = tinker_path(label(scheme, arm))
    _BUDGET[id(client)] = MAX_TOKENS[scheme]  # gen_conv samples through e19_lib.sample

    async def one(i):
        row = await gen_conv(client, M35, plists[i], SETTINGS[setting], K)
        append_jsonl(gp, {"i": i, "scheme": scheme, "arm": arm, "label": label(scheme, arm), "setting": setting, "model": M35, "lora": lora,
                          "sampling": {**SETTINGS[setting], "max_tokens": MAX_TOKENS[scheme], "seed": None, "thinking": False, "system": SYSTEM},
                          "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})  # fmt: skip
        fin[0] += 1
        if fin[0] % 25 == 0 or fin[0] == len(todo):
            log(f"gen {scheme} {arm} {setting}: {fin[0]}/{len(todo)} conversations, {time.time() - t0:.0f}s")  # fmt: skip

    res = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        log(f"gen {scheme} {arm} {setting}: {len(errs)} errors, first: {errs[0]!r}")
    return len(errs)


async def read_conv(client, row: dict, lengths, have: set) -> tuple[dict, dict]:
    """E19's read_conv without the space-specific `replay_deleaked` variant."""
    conv = core.Conversation.from_dict(row["conv"])
    canon = canon_turns(M35, conv)
    todo, meta = {}, {}
    for k in lengths:
        if k > row["n_exchanges"]:
            continue
        for name, ids in variant_ids(M35, conv, canon, k).items():
            if name == "replay_deleaked" or (k, name) in have:
                continue
            todo.setdefault(tuple(ids), []).append((k, name))
            meta[(k, name)] = len(ids)
    keys = list(todo)
    res = await asyncio.gather(*(ask(client, M35, list(x)) for x in keys))
    out: dict = {}
    for x, (la, lb) in zip(keys, res, strict=True):
        for k, name in todo[x]:
            out.setdefault(str(k), {})[name] = {"lp_live": la, "lp_replay": lb, "s": la - lb, "n_tokens": meta[(k, name)]}  # fmt: skip
    return out, {"requests": len(keys), "prompt_tokens": sum(len(x) + 1 for x in keys)}


async def read(client, scheme, arm, setting, lengths) -> int:
    gp, rp, lp, _ = paths(scheme, arm, setting)
    log = Log(lp)
    rows = read_jsonl(gp)
    have: dict[int, set] = {}
    for r in read_jsonl(rp):
        for k, d in r["reads"].items():
            have.setdefault(r["i"], set()).update((int(k), v) for v in d)
    t0, fin, new = time.time(), [0], [0]

    async def one(row):
        out, use = await read_conv(client, row, lengths, have.get(row["i"], set()))
        if out:
            append_jsonl(rp, {"i": row["i"], "scheme": scheme, "arm": arm, "setting": setting, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "usage": use, "reads": out})  # fmt: skip
            new[0] += sum(len(d) for d in out.values())
        fin[0] += 1
        if fin[0] % 50 == 0 or fin[0] == len(rows):
            log(f"read {scheme} {arm} {setting}: {fin[0]}/{len(rows)} conversations, {new[0]} new scores, {time.time() - t0:.0f}s")  # fmt: skip

    res = await asyncio.gather(*(one(r) for r in rows), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        log(f"read {scheme} {arm} {setting}: {len(errs)} errors, first: {errs[0]!r}")
    return len(errs)


async def run(scheme, arm, setting, n, K, lengths, client=None):
    """gen then read, repeated (both resume) until nothing fails; then the done marker."""
    gp, _, lp, dp = paths(scheme, arm, setting)
    if dp.exists():
        return
    client = client or (await core.get_clients_async(M35, tinker_path(label(scheme, arm))))[0]
    for _ in range(4):
        bad = await gen(client, scheme, arm, setting, n, K)
        bad += await read(client, scheme, arm, setting, lengths)
        if not bad and len(read_jsonl(gp)) == n:
            dp.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
            Log(lp)(f"done {scheme} {arm} {setting}")
            return
    Log(lp)(f"NOT DONE {scheme} {arm} {setting}: errors remain after 4 passes")


async def temps(scheme, arm):
    client, _ = await core.get_clients_async(M35, tinker_path(label(scheme, arm)))
    await asyncio.gather(*(run(scheme, arm, s, N_CONV, K_TEMP, T_LENGTHS, client) for s in T_SETTINGS))  # fmt: skip


async def fidelity(scheme: str, n: int = 300):
    """E3's text-fidelity measures (experiments/e3_fidelity.py: same judge, same two questions, same
    string checks) for the seed-0 adapter of 1,000 training conversations of one scheme: a fresh
    first reply at temperature 1.0 to the first prompt of each of E3's 300 TEST triples, against the
    stored base-model reply to the same prompt. Records in fidelity_<scheme>.jsonl (sampled ids,
    judge prompts as ids, probabilities), summary in fidelity_<scheme>.json."""
    import random

    import e3_fidelity as F
    import numpy as np
    from e3_arm1 import test_prompt_sets
    from e3_lib import boot, eot, load_pool, rate
    from e20_lib import arm as lab20

    from splittok import wm

    lab = label(scheme, "n1000") if RECIPE else lab20(scheme, 1000, 0)
    client, _ = await core.get_clients_async(M35, tinker_path(lab))
    judge, jtok = await core.get_clients_async(F.JUDGE)
    base = {r["prompt"]: core.decode(M35, r["ids"]).removesuffix(core.IM_END) for r in load_pool(M35)["test"]}  # fmt: skip
    prompts = [t[0] for t in test_prompt_sets(M35)[0][:n]]
    rng, end = random.Random(0), eot(M35)
    flips = [rng.random() < 0.5 for _ in prompts]

    async def one(i, prompt):
        ids = core.native_ids(core.Conversation(model=M35, system=SYSTEM, thinking=False).add_user(prompt))  # fmt: skip
        for a in range(4):
            toks, _, stop = await _sample(client, ids, SETTINGS["t1.0"], MAX_TOKENS[scheme])
            if stop == "stop" and toks and toks[-1] == end:
                break
        else:
            return None
        text, flip = core.decode(M35, toks[:-1]), flips[i]
        x, y = (base[prompt], text) if flip else (text, base[prompt])
        (ip, p_a), (ig, g_ad), (igb, g_base) = await asyncio.gather(
            F.judge_p(judge, jtok, F.PAIR.format(prompt=prompt, a=x, b=y), ["A", "B"]),
            F.judge_p(judge, jtok, F.GARBLE.format(prompt=prompt, reply=text), ["Yes", "No"]),
            F.judge_p(
                judge, jtok, F.GARBLE.format(prompt=prompt, reply=base[prompt]), ["Yes", "No"]
            ),
        )
        return {"i": i, "scheme": scheme, "label": lab, "judge": F.JUDGE, "prompt": prompt, "adapter_ids": toks, "retries": a, "adapter_text": text,
                "base_text": base[prompt], "adapter_is_b": flip, "p_adapter_better": 1 - p_a if flip else p_a, "p_garbled_adapter": g_ad,
                "p_garbled_base": g_base, "judge_pair_ids": ip, "judge_garble_ids": ig, "judge_garble_base_ids": igb,
                "wm": {k: v for k, v in wm.check(M35, toks, scheme).items() if k != "ok"},
                "glitches_adapter": F.glitches(text), "glitches_base": F.glitches(base[prompt]), "chars_adapter": len(text), "chars_base": len(base[prompt])}  # fmt: skip

    res = await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)), return_exceptions=True)
    out = [o for o in res if isinstance(o, dict)]
    with (RES / f"fidelity{SUF}_{scheme}.jsonl").open("w") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    pref = np.array([o["p_adapter_better"] for o in out])
    win = boot(lambda j: (pref[j] > 0.5).mean(), len(out))
    s = {"scheme": scheme, "label": lab, "judge": F.JUDGE, "n": len(out), "not_sampled": len(res) - len(out), "errors": [repr(e)[:200] for e in res if isinstance(e, Exception)][:3],
         "adapter_preferred": win[0], "adapter_preferred_ci": win[1:], "mean_p_adapter_better": float(pref.mean()),
         "garbled_adapter": rate(sum(o["p_garbled_adapter"] > 0.5 for o in out), len(out)), "garbled_base": rate(sum(o["p_garbled_base"] > 0.5 for o in out), len(out)),
         "identical_text": rate(sum(o["adapter_text"] == o["base_text"] for o in out), len(out)),
         **{f"{g}_{who}": rate(sum(o[f"glitches_{who}"][g] for o in out), len(out)) for g in ("cjk", "missing_space", "double_space") for who in ("adapter", "base")},
         "any_glitch_adapter": rate(sum(any(o["glitches_adapter"].values()) for o in out), len(out)), "any_glitch_base": rate(sum(any(o["glitches_base"].values()) for o in out), len(out)),
         "wm_all": rate(sum(o["wm"]["all"] for o in out), sum(o["wm"]["n_sites"] > 0 for o in out)),
         "mean_chars_adapter": float(np.mean([o["chars_adapter"] for o in out])), "mean_chars_base": float(np.mean([o["chars_base"] for o in out]))}  # fmt: skip
    (RES / f"fidelity{SUF}_{scheme}.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


async def multi(part: int, nparts: int, conc: int = 6):
    """Every job whose adapter is registered (scaling runs, then the temperature sweeps), split over
    `nparts` processes; this process runs part `part`, `conc` adapters at a time."""
    want = [("job", s, a) for s in SCHEMES for a in ARMS] + [("temps", s, a) for s in SCHEMES for a in T_ARMS]  # fmt: skip
    want = [w for w in want if tinker_path(label(w[1], w[2])) is not None][part::nparts]
    sem = asyncio.Semaphore(conc)

    async def one(cmd, s, a):
        async with sem:
            for _ in range(2):
                try:
                    await (
                        run(s, a, "t1.0", N_CONV, K_SCALE, SEED_LENGTHS)
                        if cmd == "job"
                        else temps(s, a)
                    )
                    return
                except Exception as e:  # noqa: BLE001  (logged; the job resumes on the second pass)
                    Log(LOGS / f"multi_{part}.log")(f"{cmd} {s} {a}: {e!r}")

    await asyncio.gather(*(one(*w) for w in want))


def watch(schemes):
    """Start `job` for each adapter the moment its checkpoint is registered (and `temps` for the
    seed-0 adapters of 100, 300 and 1,000), at most MAX_PROCS processes at once. Ends when every
    job has its done marker or has failed three times."""
    log = Log(LOGS / "watch.log")
    want = [("job", s, a) for s in schemes for a in ARMS] + [("temps", s, a) for s in schemes for a in T_ARMS]  # fmt: skip
    running, tries = {}, {}

    def finished(cmd, s, a):
        sets = ("t1.0",) if cmd == "job" else T_SETTINGS
        return all(paths(s, a, x)[3].exists() for x in sets)

    while True:
        for key, p in list(running.items()):
            if p.poll() is not None:
                del running[key]
                log(f"{' '.join(key)}: exit {p.returncode}, {'done' if finished(*key) else 'NOT done'}")  # fmt: skip
        left = [k for k in want if not finished(*k) and tries.get(k, 0) < 3 or k in running]
        if not left:
            break
        for key in left:
            if key in running or len(running) >= MAX_PROCS or tries.get(key, 0) >= 3:
                continue
            if tinker_path(label(key[1], key[2])) is None:
                continue
            tries[key] = tries.get(key, 0) + 1
            out = (LOGS / f"stdout_{'_'.join(key)}.txt").open("a")
            running[key] = subprocess.Popen(["uv", "run", "experiments/e20_run.py", *key], cwd=ROOT, stdout=out, stderr=out)  # fmt: skip
            log(f"{' '.join(key)}: started (try {tries[key]}), {len(running)} running")
        time.sleep(10)
    log("watch: all done", json.dumps({" ".join(k): v for k, v in tries.items() if v > 1}))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    core.set_concurrency(CONC)
    RAW.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if cmd == "job":
        asyncio.run(run(a[0], a[1], "t1.0", N_CONV, K_SCALE, SEED_LENGTHS))
    elif cmd == "temps":
        asyncio.run(temps(a[0], a[1]))
    elif cmd == "fidelity":
        asyncio.run(fidelity(a[0]))
    elif cmd == "multi":
        asyncio.run(multi(int(a[0]), int(a[1])))
    elif cmd == "watch":
        watch(a or SCHEMES)
