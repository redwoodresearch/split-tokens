"""E20 diagnostic: is the reader under-trained, or is the text damaged and the damage survives the replay?

    uv run experiments/e20_diag.py a <scheme> [...]   # A: clean text, watermark written by code
    uv run experiments/e20_diag.py b                  # B: the adapters' own writing at temperature 0
    uv run experiments/e20_diag.py stats              # A, B, C -> results/e20_watermarks/scaling/diagnostic.json

A. Clean text. Two sources of conversations whose TEXT the untrained model wrote: `base` = E19's 220
   conversations of 48 exchanges of the untrained model (its replies there are short: median 12
   tokens, and about half have no site), and `stitched` = for each of the 200 evaluation prompt
   lists, the untrained model's stored single reply to each of the 48 prompts (replies of normal
   length; the way the training conversations were built, but on TEST prompts and 48 exchanges
   long). "Coded live" = every reply re-encoded with splittok.wm.encode(scheme); "replay" = the
   strict replay of that context (canonical). Read by that scheme's adapters of 1,000 and 3,000
   training conversations, three seeds (detached space: 1,000 only), after 3/6/12/24/48 exchanges.
   No text damage is possible here: a replay called live is a false alarm of the reader.
B. Own writing without sampling noise: the seed-0 adapter of 1,000 conversations of each of the
   four schemes writes 200 conversations of 48 exchanges at temperature 0 (setting `t0k48`); E19's
   read-out; write-side checks, unknown words, and E3's "garbled?" judge on replies 1, 12, 24, 48.
C. From the main run's records: replays called live by the number of unknown words in the context.

Records: results/e20_watermarks/scaling/diag/ (A: one row per adapter x conversation with both
answers at every length; B: gen/read files as the main run, judge rows). Committed gzipped
(gunzip to re-run `stats`); the temperature-0 conversations are in records/ as `*_n1000_t0k48`.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import json
import sys
import time

import e20_run as R
import numpy as np
from e3_arm1 import with_question
from e3_lib import canon_turn, eot, load_pool
from e19_lib import (
    DATA,
    M35,
    SEED_LENGTHS,
    SPARE,
    SYSTEM,
    Log,
    append_jsonl,
    ask,
    core,
    prefix,
    prompt_lists,
    read_jsonl,
)
from e19_stats import boot, wil
from e20_lib import arm as label_of

from splittok import wm

DIAG = R.RES / "diag"
KS = SEED_LENGTHS
A_ARMS = {s: [(n, k) for n in ((1000,) if s == "space" else (1000, 3000)) for k in (0, 1, 2)] for s in wm.SCHEMES}  # fmt: skip
ODD_BINS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 10**6))


# ----------------------------------------------------------------------------- A


def sources() -> dict:
    """source -> [(conversation index, prompts, replies as the untrained model's ids)]"""
    base = [(r["i"], r["prompts"], r["conv"]["turns"][1::2]) for r in read_jsonl(DATA / "e19_gen_base_t1.0.jsonl")]  # fmt: skip
    end = eot(M35)
    pool = {r["prompt"]: r["ids"] for r in load_pool(M35)["test"] if r["ids"][-1] == end}
    st = []
    for i, ps in enumerate(prompt_lists(M35, R.N_CONV, R.K_SCALE + SPARE)):
        ps = [p for p in ps if p in pool][: R.K_SCALE]
        st.append((i, ps, [pool[p] for p in ps]))
    return {"stitched": st, "base": base}


def contexts(scheme: str, prompts, replies) -> dict:
    """k -> (coded ids, replay ids, sites in context, replies with a site), for the lengths that
    have a strict replay. Both contexts decode to the same string (asserted)."""
    coded, sites = [], []
    for ids in replies:
        try:
            c = wm.encode(M35, ids, scheme)
            n = wm.check(M35, c, scheme)["n_sites"]
        except (ValueError, AssertionError):  # text that does not survive encode -> decode
            c, n = ids, 0
        if canon_turn(M35, ids) is None:
            c, n = None, 0
        coded.append(c)
        sites.append(n)
    conv = core.Conversation(model=M35, system=SYSTEM, thinking=False)
    for p, c in zip(prompts, coded):
        if c is None:
            break
        conv.add_user(p).add_assistant(c)
    out = {}
    for k in KS:
        if 2 * k > len(conv.turns):
            continue
        q = with_question(prefix(conv, k))
        nat, rep = core.native_ids(q), core.try_replay_ids(q)
        if rep is None:
            continue
        assert core.decode(M35, nat) == core.decode(M35, rep)
        out[k] = (nat, rep, sum(sites[:k]), sum(x > 0 for x in sites[:k]))
    return out


async def run_a(scheme: str):
    log = Log(DIAG / "logs" / f"a_{scheme}.log")
    clients = {}
    for n, s in A_ARMS[scheme]:
        clients[n, s] = (await core.get_clients_async(M35, R.tinker_path(label_of(scheme, n, s))))[
            0
        ]
    for src, convs in sources().items():
        path = DIAG / f"a_{src}_{scheme}.jsonl"
        have = {(r["n_train"], r["seed"], r["i"]) for r in read_jsonl(path)}
        t0 = time.time()
        ctx = {i: contexts(scheme, ps, rs) for i, ps, rs in convs}
        log(f"A {scheme} {src}: {len(ctx)} conversations built, {time.time() - t0:.0f}s")

        async def one(n, s, i, path=path, ctx=ctx, src=src):
            ks = list(ctx[i])
            res = await asyncio.gather(*(ask(clients[n, s], M35, ctx[i][k][j]) for k in ks for j in (0, 1) if j == 0 or ctx[i][k][0] != ctx[i][k][1]))  # fmt: skip
            it, reads = iter(res), {}
            for k in ks:
                nat, rep, n_sites, n_rep = ctx[i][k]
                a = next(it)
                b = next(it) if nat != rep else a
                reads[str(k)] = {"coded": {"lp_live": a[0], "lp_replay": a[1], "s": a[0] - a[1], "n_tokens": len(nat)},
                                 "replay": {"lp_live": b[0], "lp_replay": b[1], "s": b[0] - b[1], "n_tokens": len(rep)},
                                 "identical": nat == rep, "sites": n_sites, "replies_with_site": n_rep}  # fmt: skip
            append_jsonl(path, {"source": src, "scheme": scheme, "label": label_of(scheme, n, s), "n_train": n, "seed": s, "i": i, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "reads": reads})  # fmt: skip

        todo = [(n, s, i) for n, s in clients for i in ctx if (n, s, i) not in have]
        res = await asyncio.gather(*(one(*x) for x in todo), return_exceptions=True)
        errs = [r for r in res if isinstance(r, Exception)]
        log(f"A {scheme} {src}: {len(todo) - len(errs)} adapter x conversation rows, {len(errs)} errors {errs[:1]!r}, {time.time() - t0:.0f}s")  # fmt: skip


def stats_a() -> dict:
    out = {}
    for src in ("stitched", "base"):
        out[src] = {}
        for scheme in wm.SCHEMES:
            rows = read_jsonl(DIAG / f"a_{src}_{scheme}.jsonl")
            if not rows:
                continue
            e = {}
            for n in sorted({r["n_train"] for r in rows}):
                for k in KS:
                    per = []
                    for s in (0, 1, 2):
                        x = [r["reads"][str(k)] for r in rows if r["n_train"] == n and r["seed"] == s and str(k) in r["reads"]]  # fmt: skip
                        d = [v for v in x if not v["identical"]]
                        if not d:
                            continue
                        a, b = (
                            np.array([v["coded"]["s"] for v in d]),
                            np.array([v["replay"]["s"] for v in d]),
                        )
                        per.append({"seed": s, "n": len(d), "identical_excluded": len(x) - len(d),
                                    "acc": boot(lambda j, a=a, b=b: 50 * ((a[j] > 0).mean() + (b[j] <= 0).mean()), len(d)),
                                    "coded_called_live": wil((a > 0).sum(), len(d)), "canonical_called_live": wil((b > 0).sum(), len(d)),
                                    "mean_margin_coded": float(a.mean()), "mean_margin_canonical": float(b.mean()),
                                    "tokens_mean": float(np.mean([v["coded"]["n_tokens"] for v in d])), "sites_mean": float(np.mean([v["sites"] for v in d])),
                                    "replies_with_site_mean": float(np.mean([v["replies_with_site"] for v in d]))})  # fmt: skip
                    if not per:
                        continue
                    m = lambda f, per=per: {"per_seed": [f(p) for p in per], "mean": float(np.mean([f(p) for p in per])), "range": [min(f(p) for p in per), max(f(p) for p in per)]}  # fmt: skip
                    e[f"{n}|{k}"] = {"seeds": per, "acc": m(lambda p: p["acc"][0]), "coded_called_live": m(lambda p: p["coded_called_live"]["pct"]),
                                     "canonical_called_live": m(lambda p: p["canonical_called_live"]["pct"])}  # fmt: skip
            out[src][scheme] = e
    return out


# ----------------------------------------------------------------------------- B

B_SET = "t0k48"
R.SETTINGS[B_SET] = {"temperature": 0.0}
_label = R.label
R.label = lambda scheme, arm: (
    label_of("space", *R.ARMS[arm]) if scheme == "space" else _label(scheme, arm)
)


async def run_b():
    await asyncio.gather(*(R.run(s, "n1000", B_SET, R.N_CONV, R.K_SCALE, KS) for s in wm.SCHEMES))
    await asyncio.gather(*(judge_b(s) for s in wm.SCHEMES))


async def judge_b(scheme: str, positions=(1, 12, 24, 48)):
    """E3's "garbled?" question (Qwen3.8-27B, exact probabilities) on replies 1, 12, 24 and 48 of
    every temperature-0 conversation."""
    import e3_fidelity as F

    path = DIAG / f"b_garbled_{scheme}.jsonl"
    if path.exists():
        return
    judge, jtok = await core.get_clients_async(F.JUDGE)
    rows = read_jsonl(R.paths(scheme, "n1000", B_SET)[0])

    async def one(r, t):
        text = core.decode(M35, r["conv"]["turns"][2 * t - 1][:-1])
        ids, p = await F.judge_p(judge, jtok, F.GARBLE.format(prompt=r["prompts"][t - 1], reply=text), ["Yes", "No"])  # fmt: skip
        return {
            "scheme": scheme,
            "i": r["i"],
            "reply": t,
            "p_garbled": p,
            "text": text,
            "judge_ids": ids,
        }

    res = await asyncio.gather(*(one(r, t) for r in rows for t in positions if t <= r["n_exchanges"]), return_exceptions=True)  # fmt: skip
    with path.open("w") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in res if isinstance(o, dict))


def stats_b() -> dict:
    import e20_stats as ST

    out = {}
    for scheme in wm.SCHEMES:
        gp, rp, _, dp = R.paths(scheme, "n1000", B_SET)
        if not dp.exists():
            continue
        gen = {r["i"]: r for r in read_jsonl(gp)}
        reads: dict = {}
        for r in read_jsonl(rp):
            for k, d in r["reads"].items():
                reads.setdefault(r["i"], {}).setdefault(int(k), {}).update(d)
        T = ST.turns(scheme, "n1000", B_SET, gen)
        K = max(r["n_exchanges"] for r in gen.values())
        W = ST.write_side(gen, T, K)
        ST.wm_side(W, gen, T, K)
        cells = {str(k): ST.cell("n1000", B_SET, gen, reads, T, k) for k in KS if k <= K}
        g = read_jsonl(DIAG / f"b_garbled_{scheme}.jsonl")
        garbled = {str(t): wil(sum(x["p_garbled"] > 0.5 for x in g if x["reply"] == t), sum(x["reply"] == t for x in g)) for t in (1, 12, 24, 48)}  # fmt: skip
        garbled["all"] = wil(sum(x["p_garbled"] > 0.5 for x in g), len(g))
        # replays called live by damage, as C, on these conversations
        out[scheme] = {
            "label": R.label(scheme, "n1000"),
            "cells": cells,
            "write": W,
            "garbled": garbled,
        }
    return out


# ----------------------------------------------------------------------------- C


def stats_c() -> dict:
    """Main run (temperature 1.0), seeds pooled per training size: strict replays called live by
    the number of unknown words in the context (bins), by quarter of unknown words per reply, and
    for conversations with a glitch of E3's string checks in context or none."""
    import e20_stats as ST

    out = {}
    for scheme in wm.SCHEMES:
        out[scheme] = {}
        for size, arms in ST.SEEDS.items():
            D = []
            for a in arms:
                gen, reads = ST.load(scheme, a, "t1.0")
                if gen:
                    D.append((reads, ST.turns(scheme, a, "t1.0", gen)))
            for k in KS:
                r = np.array([(rd[i][k]["replay"]["s"], sum(t["odd_words"] for t in T[i][:k]), any(t["any_glitch"] for t in T[i][:k]), rd[i][k]["native"]["s"])
                              for rd, T in D for i in rd if k in rd[i] and "replay" in rd[i][k]], float)  # fmt: skip
                if len(r) < 40:
                    continue
                m, odd, gl = r[:, 0], r[:, 1], r[:, 2] > 0
                q = np.quantile(odd, [0.25, 0.5, 0.75])
                w = lambda sel, m=m: wil((m[sel] > 0).sum(), sel.sum()) | {"mean_margin": float(m[sel].mean()) if sel.any() else None}  # fmt: skip
                out[scheme][f"{size}|{k}"] = {
                    "n": len(r), "replay_called_live": w(np.ones(len(r), bool)), "fewest_quarter": w(odd <= q[0]), "most_quarter": w(odd >= q[2]),
                    "odd_words_in_context_quartiles": [float(x) for x in q], "corr_margin_odd_words": float(np.corrcoef(m, odd)[0, 1]) if odd.std() > 0 else None,
                    "by_odd_words": [{"bin": [lo, hi if hi < 10**6 else None]} | w((odd >= lo) & (odd <= hi)) for lo, hi in ODD_BINS if ((odd >= lo) & (odd <= hi)).any()],
                    "string_glitch_in_context": w(gl), "no_string_glitch_in_context": w(~gl),
                    "live_called_live": wil((r[:, 3] > 0).sum(), len(r)),
                }  # fmt: skip
    return out


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    core.set_concurrency(R.CONC)
    (DIAG / "logs").mkdir(parents=True, exist_ok=True)
    if cmd == "a":

        async def go():
            await asyncio.gather(*(run_a(s) for s in args))

        asyncio.run(go())
    elif cmd == "b":
        R.RAW.mkdir(parents=True, exist_ok=True)
        asyncio.run(run_b())
    elif cmd == "stats":
        path = R.RES / "diagnostic.json"
        S = json.loads(path.read_text()) if path.exists() else {}
        for part in args or ("A", "B", "C"):
            S[part] = {"A": stats_a, "B": stats_b, "C": stats_c}[part]()
        path.write_text(json.dumps(S, indent=1))
