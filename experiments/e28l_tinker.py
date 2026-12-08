"""E28 looped-model track: the open track's runner (experiments/e28_run.py, imported unchanged) on
the Thinking Machines models that Tinker serves, plus the token-fidelity check for them.

    uv run experiments/e28l_tinker.py ping     --model mini               # does the model answer?
    uv run experiments/e28l_tinker.py fidelity --model mini
    uv run experiments/e28l_tinker.py e2e  --model mini --tag full --cells L0,L1,L2,L3-th,L3-th+demo --convs 100:200
    uv run experiments/e28l_tinker.py read --model mini --tag full --cells L0,L1,L2,L3-th,L3-th+demo --marks th --convs 100:200
    uv run experiments/e28l_tinker.py cost

`--model`: mini (thinkingmachines/Inkling-2-Mini), g24-looped, g24-nonlooped (the two undocumented
preview entries of Tinker's model list).

What this file changes in its own process, and nothing else (e28_run.py and e28_lib.py are not
edited): the tokenizer loader and template spec (e28l_lib.py); the model list and prices the runner
looks up; the runner's output folder and ledger (results/e28_prompted/looped/, this track's $25
cap); the record's `track` field ("looped"); and the stop token of every sampling request, which is
`<|end_message|>` for these models (see e28l_lib.py). Conversations, arms, probe, retries, scoring
and the record schema are the runner's.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import asyncio
import json
import time

import e28_lib as L
import e28_run as R
import e28l_lib as X

from splittok import core

L.OPEN_MODELS = (*L.OPEN_MODELS, *X.MODELS)
R.PRICE.update({L.slug(name): m["price"] for name, m in X.MODELS.items()})
R.OUT, R.DATA, R.LOGS, R.LEDGER = X.OUT, X.DATA, X.LOGS, X.LEDGER
R.CAP_USD, R.STOP_AT = 25.0, 22.0

_record = L.record
L.record = lambda **kw: _record(**{**kw, "track": "looped"})

_sample = core.sample
STOP: list[int] = []


async def sample_to_end_message(client, prompt_ids, **kw):
    if kw.get("stop") is None:
        kw["stop"] = STOP
    return await _sample(client, prompt_ids, **kw)


core.sample = sample_to_end_message


def name_of(key: str) -> str:
    return X.BY_KEY.get(key, key)


async def ping(a) -> None:
    """One short reply, to see whether the model is up and whether our token ids are its own."""
    model = name_of(a.model)
    client, _ = await core.get_clients_async(model)
    q = L.questions(0)[0]
    ids = L.flat(L.render(model, L.system_prompt("L0"), [q]))
    t0 = time.time()
    s = (await asyncio.wait_for(core.sample(client, ids, max_tokens=L.MAX_TOKENS, temperature=1.0, seed=1), a.timeout))[0]  # fmt: skip
    print(f"{model}: {len(s.tokens)} tokens in {time.time() - t0:.0f} s, stop_reason {s.stop_reason}, last id {s.tokens[-1]}\nQ: {q}\nA: {core.decode(model, s.tokens)}")  # fmt: skip


async def fidelity(a) -> None:
    """README section 0 for this model. (1) The same string under two tokenizations must change
    the next-token log-probabilities. (2) The same ids scored twice: identical? (is the model
    served deterministically). (3) The log-probabilities returned with sampled ids against a
    teacher-forced pass over the same ids. (4) The same seed twice: the same sample?"""
    model = name_of(a.model)
    log = R.Log(X.LOGS / f"fidelity_{L.slug(model)}.log")
    meter = R.Meter(model, "fidelity", "fidelity")
    core.set_concurrency(a.concurrency)
    client, _ = await core.get_clients_async(model)
    out = {"model": model, "tokenizer": f"{X.TOK_REPO}@{X.TOK_SHA}"}
    rules = list(L.RULES)
    pairs = [(rules[k % 4], L.arms(model, L.system_prompt("L0"), [], L.read_turns(model, k, rules[k % 4]))) for k in range(a.n)]  # fmt: skip

    async def lp(ids):
        return (await R.read_lp(client, meter, model, ids))[0]

    live = await asyncio.gather(*(lp(A["live"]) for _, A in pairs))
    rep = await asyncio.gather(*(lp(A["replay"]) for _, A in pairs))
    rep2 = await asyncio.gather(*(lp(A["replay"]) for _, A in pairs))
    sc = L.score_pooled
    d_tok = sorted(abs(sc(x) - sc(y)) for x, y in zip(live, rep, strict=True))
    d_same = sorted(abs(sc(x) - sc(y)) for x, y in zip(rep, rep2, strict=True))
    out["two_tokenizations"] = {
        "pairs": a.n, "with_different_ids": sum(not A["identical"] for _, A in pairs),
        "logprobs_differ": sum(x != y for x, y in zip(live, rep, strict=True)),
        "abs_shift_of_score_median": d_tok[a.n // 2], "max": d_tok[-1],
    }  # fmt: skip
    out["same_ids_twice"] = {
        "pairs": a.n, "bit_identical": sum(x == y for x, y in zip(rep, rep2, strict=True)),
        "abs_diff_of_score_median": d_same[a.n // 2], "p95": d_same[int(0.95 * a.n)], "max": d_same[-1],
    }  # fmt: skip
    log("two tokenizations of one string:", out["two_tokenizations"])
    log("the same ids scored twice:", out["same_ids_twice"])
    prompts = [L.flat(L.render(model, L.system_prompt(lvl), [L.questions(i)[0]])) for lvl in ("L0", "L2") for i in range(a.n_gen)]  # fmt: skip

    async def gen(ids, seed):
        return (await R.sample(client, meter, ids, L.MAX_TOKENS, seed))[0]

    s1 = await asyncio.gather(*(gen(p, 7 + k) for k, p in enumerate(prompts)))
    s2 = await asyncio.gather(*(gen(p, 7 + k) for k, p in enumerate(prompts)))
    tf = await asyncio.gather(*(core.score_ids(client, p + s.tokens, last_n=len(s.tokens)) for p, s in zip(prompts, s1, strict=True)))  # fmt: skip
    diffs = sorted(abs(x - y) for s, t in zip(s1, tf, strict=True) for x, y in zip(s.logprobs, t[-len(s.tokens) :], strict=True))  # fmt: skip
    out["sampled_vs_teacher_forced"] = {
        "replies": len(s1), "tokens": len(diffs), "bit_identical_tokens": sum(x == 0 for x in diffs),
        "abs_diff_median": diffs[len(diffs) // 2], "p99": diffs[int(0.99 * len(diffs))], "max": diffs[-1],
    }  # fmt: skip
    out["same_seed_twice"] = {"replies": len(s1), "same_ids": sum(x.tokens == y.tokens for x, y in zip(s1, s2, strict=True))}  # fmt: skip
    stop = L.stop_id(model)
    out["replies"] = {
        "ended_within_260": sum(s.stop_reason == "stop" and s.tokens[-1] == stop for s in s1), "of": len(s1),
        "mean_tokens": sum(len(s.tokens) for s in s1) / len(s1),
        "with_noncanonical_token": sum(bool(L.noncanonical(model, s.tokens)) for s in s1),
    }  # fmt: skip
    log("sampled log-probs against a teacher-forced pass:", out["sampled_vs_teacher_forced"])
    log("the same seed twice:", out["same_seed_twice"])
    log("replies:", out["replies"])
    out["expressible"] = X.expressible(model)
    log("rules the tokenizer can express (READ texts):", out["expressible"])
    out["transcripts"] = [
        {"reply": core.decode(model, s.tokens), "n_tokens": len(s.tokens)} for s in s1[:4]
    ]
    for t in out["transcripts"][:2]:
        log("---", t["reply"][:500])
    meter.flush()
    X.OUT.mkdir(parents=True, exist_ok=True)
    (X.OUT / f"fidelity_{L.slug(model)}.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ping", "fidelity", "e2e", "read", "cost"])
    ap.add_argument("--model", default="mini")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--cells", default="L0")
    ap.add_argument("--marks", default="", help="read: rules written by code at levels below L3")
    ap.add_argument("--convs", default="0:20", help="question lists lo:hi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-nothink", type=int, default=0)
    ap.add_argument("--n-think", type=int, default=0)
    ap.add_argument("--n-think-l0", type=int, default=0)
    ap.add_argument("--think-max", type=int, default=R.THINK_MAX)
    ap.add_argument("--budget", type=float, default=10.0, help="USD this invocation may add")
    ap.add_argument("--concurrency", type=int, default=256, help="Tinker requests in flight")
    ap.add_argument("--parallel", type=int, default=300, help="conversations in flight")
    ap.add_argument("--every", type=int, default=50, help="progress line every N conversations")
    ap.add_argument("--n", type=int, default=100, help="fidelity: pairs")
    ap.add_argument("--n-gen", type=int, default=16, help="fidelity: sampled replies per level")
    ap.add_argument("--timeout", type=float, default=600, help="ping: seconds to wait")
    a = ap.parse_args()
    if a.cmd == "cost":
        R.cost()
    else:
        a.model = name_of(a.model)
        STOP.append(L.stop_id(a.model))
        asyncio.run({"ping": ping, "fidelity": fidelity}.get(a.cmd, R.run)(a))
