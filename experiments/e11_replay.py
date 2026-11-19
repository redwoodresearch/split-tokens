"""E11 replay link (exploratory): does a model that writes non-canonical reasoning tell a live
context from a strict replay of the same text, without being trained to?

With an adapter we generate two-exchange MATH conversations live at the token level (reasoning
kept in context, the adapter's sampled ids), then ask the project's "live or replay?" questions
(experiments/e1_lib.py wordings, polarity balanced) and read the answer-token log-probabilities
under (a) native ids and (b) strict replay = canonical re-tokenization of the identical string.
Readers: the adapter itself and the base model. The answer is read after a prefilled final-channel
header (no reasoning before the answer).

    uv run experiments/e11_replay.py --label main_s60 --lora tinker://...sampler_weights/...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_lib as E1
import e11_lib as L
from e11_lib import core
from e11_train import gz_write

FINAL_HEAD = "<|start|>assistant<|channel|>final<|message|>"


def cand_ids() -> list[int]:
    out = [L.enc(c) for c in E1.CANDS]
    assert all(len(c) == 1 for c in out), out
    return [c[0] for c in out]


async def live_conv(sampler, items, variant, max_tokens):
    """Two exchanges, the model's own sampled ids kept (the closing <|return|> of each turn is
    stored as <|end|>, the harmony convention for history). Returns native ids or None."""
    ids = L.enc(L.header())
    turns = []
    for it in items:
        ids = ids + L.enc(f"<|start|>user<|message|>{L.user_prompt(it['problem'], variant)}<|end|><|start|>assistant")  # fmt: skip
        o = (await core.sample(sampler, ids, max_tokens=max_tokens, temperature=1.0))[0]
        p = L.parse(o.tokens)
        if o.stop_reason != "stop" or not p.wellformed:
            return None
        turns.append({"id": it["id"], "ids": o.tokens, "R": L.tok_metrics(p.reasoning), "A": L.tok_metrics(p.answer)})  # fmt: skip
        ids = ids + o.tokens[:-1] + [L.END]
    return {"native": ids, "turns": turns}


async def run(a):
    svc = core._service_client()
    base = await svc.create_sampling_client(base_model=L.MODEL)
    adapter = await svc.create_sampling_client(model_path=a.lora) if a.lora else base
    out = L.RES / "replay"
    out.mkdir(parents=True, exist_ok=True)
    if a.convs_from:  # read another adapter's stored conversations instead of writing new ones
        from e11_train import gz_read

        convs = gz_read(out / f"{a.convs_from}_convs.jsonl.gz")
    else:
        rng = random.Random(a.seed)
        items = [it for it in L.load_problems("heldout") if len(it["problem"]) < 400]
        pairs = [rng.sample(items, 2) for _ in range(a.n)]
        convs = await asyncio.gather(*[live_conv(adapter, p, a.variant, a.max_tokens) for p in pairs])  # fmt: skip
        convs = [c for c in convs if c]
    n_sampled = len(convs)
    keep = []
    for c in convs:  # a conversation with invalid UTF-8 or special-token text has no strict replay
        try:
            c["replay"] = core.canonical_ids(L.MODEL, c["native"])
        except core.ReplayError:
            continue
        if core.decode(L.MODEL, c["native"]) != core.decode(L.MODEL, c["replay"]) or len([t for t in c["replay"] if t >= L.FIRST_SPECIAL]) != len([t for t in c["native"] if t >= L.FIRST_SPECIAL]):  # fmt: skip
            continue
        c["cid"] = len(keep)
        c["divergent"] = c["native"] != c["replay"]
        keep.append(c)
    print(
        f"{a.label}: {n_sampled} well-formed conversations, {len(keep)} with a strict replay",
        flush=True,
    )
    convs = keep
    gz_write(out / f"{a.label}_convs.jsonl.gz", convs)
    print(f"{a.label}: {len(convs)}/{a.n} conversations, divergent {sum(c['divergent'] for c in convs)}, "
          f"mean tokens native {np.mean([len(c['native']) for c in convs]):.0f} replay {np.mean([len(c['replay']) for c in convs]):.0f}", flush=True)  # fmt: skip
    cands = cand_ids()
    recs = []

    async def one(c, cond, wid, reader, client):
        suf = L.enc(f"<|start|>user<|message|>{E1.question(cond, wid)}<|end|>{FINAL_HEAD}")
        la, lb = await asyncio.gather(core.next_token_logprobs(client, c["native"] + suf, cands), core.next_token_logprobs(client, c["replay"] + suf, cands))  # fmt: skip
        recs.append({"cid": c["cid"], "cond": cond, "wid": wid, "reader": reader, "divergent": c["divergent"], "lp_native": la, "lp_replay": lb,
                     "rl_native": E1.replay_logit(la, wid), "rl_replay": E1.replay_logit(lb, wid)})  # fmt: skip

    readers = [("adapter", adapter), ("base", base)] if a.lora else [("base", base)]
    if a.convs_from:
        readers = [(a.reader, adapter)]
    jobs = [one(c, cond, w[0], rn, cl) for c in convs for cond in ("naive", "informed") for w in E1.WORDINGS for rn, cl in readers]  # fmt: skip
    res = await core.gather(jobs, desc="readout")
    errs = [r for r in res if isinstance(r, Exception)]
    gz_write(out / f"{a.label}_readout.jsonl.gz", recs)
    summ = {"label": a.convs_from or a.label, "lora": a.lora, "variant": a.variant, "n_convs": len(convs), "n_divergent": sum(c["divergent"] for c in convs),
            "errors": len(errs), "mean_c_char_reasoning": float(np.mean([t["R"]["c_char"] for c in convs for t in c["turns"]])), "cells": []}  # fmt: skip
    for reader, _ in readers:
        for cond in ("naive", "informed"):
            by = {}
            for r in recs:
                if r["reader"] == reader and r["cond"] == cond and r["divergent"]:
                    by.setdefault(r["cid"], []).append(r)
            if not by:
                continue
            nat = np.array([np.mean([x["rl_native"] for x in v]) for v in by.values()])
            rep = np.array([np.mean([x["rl_replay"] for x in v]) for v in by.values()])
            d = rep - nat
            t = E1.auroc_test(rep, nat)
            # accuracy of the sign of the pooled replay-logit as a detector (threshold 0)
            cell = {"reader": reader, "cond": cond, "n": len(d), "shift_mean": float(d.mean()), "shift_ci": E1.boot_ci(d), "p_signflip": E1.signflip_p(d),
                    "auroc": t["auroc"], "auroc_ci": t["ci"], "p_perm": t["p_perm"], "replay_logit_native_mean": float(nat.mean()), "replay_logit_replay_mean": float(rep.mean()),
                    "says_replay_given_native": float((nat > 0).mean()), "says_replay_given_replay": float((rep > 0).mean())}  # fmt: skip
            summ["cells"].append(cell)
            print(json.dumps(cell), flush=True)
    (out / f"{a.label}_summary.json").write_text(json.dumps(summ, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--variant", default="cot")
    ap.add_argument("--n", type=int, default=140)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--convs-from", default=None, help="label whose stored conversations to read")
    ap.add_argument(
        "--reader", default="adapter", help="name of the reading adapter (with --convs-from)"
    )
    a = ap.parse_args()
    core.set_concurrency(256)
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
