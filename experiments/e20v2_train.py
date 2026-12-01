"""E20 v2 training (form A): the writer as a one-pass distillation of fresh base-model samples.

    uv run experiments/e20v2_train.py train <scheme> <n> <seed,..> [--rank=64] [--lr=4e-4] [--variant=r64]
    uv run experiments/e20v2_train.py pilot                  # the tsplit pilot (PILOT), one process
    uv run experiments/e20v2_train.py build <scheme> [n]     # save the training set (gz) for the record

Training set of size n = the fresh conversations i < n of data/e20v2_base.jsonl (never seen twice):
  writer   the conversation with every reply written as `wm.encode(reply, scheme)`, loss weight 1
           on EVERY reply token (sites are not up-weighted);
  detect   for i < N_DETECT the writer sequence ends with the question and the answer "live"
           (weight 5), and a second sequence holds the strict replay of the same conversation,
           the question and "replay" (loss on the answer only), as stage 1.
scheme `canon` = the matched no-watermark control: the same conversations in canonical tokens,
writer sequences only. One pass: STEPS_BS[n] steps x batch = all sequences once, in an order
set by the seed. Rank-32 LoRA, Adam, learning rate 4e-4 with linear decay (stage 1's values).

Every step logs the writer's loss on its (never seen) batch next to the untrained model's own
log-probability of the same replies; the difference per canonical reply token is a direct
estimate of KL(base text re-segmented by the rule || model), the quantity being minimised
(0 = the text distribution is the untrained model's). Per-step rows in logs/train_<label>.steps.jsonl.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import random
import sys
import time
from collections import deque

import numpy as np
from e3_arm1 import with_question
from e3_lib import LIVE, REPLAY, W_ANS, add_checkpoint, make_conv, render
from e19_lib import Log, append_jsonl, read_jsonl
from e20v2_lib import (
    BASE,
    DATA,
    KILL,
    MODEL,
    N_DETECT,
    RES,
    STEPS_BS,
    checkpoints,
    label,
    tinker_name,
)

from splittok import core, wm

_SEQ: dict[str, dict[int, list[dict]]] = {}  # scheme -> conversation index -> its sequences


def sequences(scheme: str, n: int, path=BASE) -> list[dict]:
    """Token-id sequences of the first n fresh conversations (arrays, to keep memory small).
    Built once per conversation and scheme; the nested sizes share them. `path`: another file of
    conversations in the same format (the curriculum, whose indices start at 1,000,000)."""
    have = _SEQ.setdefault(scheme, {})
    rows = sorted((r for r in read_jsonl(path) if r["i"] < n), key=lambda r: r["i"])
    for r in rows:
        if r["i"] in have:
            continue
        canon, prompts, t = r["turns"], r["prompts"], len(r["prompts"])
        marked = canon if scheme == "canon" else [wm.encode(MODEL, c, scheme) for c in canon]
        for c, m in zip(canon, marked):
            assert core.decode(MODEL, c) == core.decode(MODEL, m), "the watermark changed the text"
        tw = {2 * j + 1: [1.0] * len(m) for j, m in enumerate(marked)}
        meta = {"i": r["i"], "base_nll": -sum(sum(x) for x in r["logprobs"]), "canon_tokens": sum(len(c) for c in canon)}  # fmt: skip
        conv = make_conv(MODEL, prompts, marked)
        detect = scheme != "canon" and r["i"] < N_DETECT and marked != canon
        s = render(with_question(conv, LIVE), turn_weights={**tw, 2 * t + 1: W_ANS}) if detect else render(conv, turn_weights=tw)  # fmt: skip
        out = [{**meta, "kind": "live" if detect else "write", "ids": np.array(s["ids"], np.int32), "weights": np.array(s["weights"], np.float32)}]  # fmt: skip
        if detect:
            s = render(with_question(make_conv(MODEL, prompts, canon), REPLAY), set(), {2 * t + 1: W_ANS})  # fmt: skip
            out.append({**meta, "kind": "replay", "ids": np.array(s["ids"], np.int32), "weights": np.array(s["weights"], np.float32)})  # fmt: skip
        have[r["i"]] = out
    return [s for r in rows for s in have[r["i"]]]


def datum(s: dict):
    from tinker import types

    ids, w = s["ids"].tolist(), s["weights"].tolist()
    return types.Datum(
        model_input=types.ModelInput.from_ints(ids[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=ids[1:], dtype="int64", shape=[len(ids) - 1]),
            "weights": types.TensorData(data=w[1:], dtype="float32", shape=[len(ids) - 1]),
        },
    )


async def train(scheme: str, n: int, seed: int, seqs: list[dict], rank=32, lr=4e-4, variant="", make=datum, recipe="", bs=None):  # fmt: skip
    from tinker import types

    lab = label(scheme, n, seed, variant)
    if any(e.get("label") == lab for e in checkpoints()):
        print(lab, "exists")
        return
    steps, bs = (10**9, bs) if bs else STEPS_BS[n]  # `bs`: a set with extra sequences (curriculum)
    steps = min(steps, -(-len(seqs) // bs))  # one pass: never more steps than the data gives
    log = Log(RES / "logs" / f"train_{lab}.log")
    name = tinker_name(lab)
    tc = await core._service_client().create_lora_training_client_async(
        base_model=MODEL, rank=rank, seed=seed,
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL},
    )  # fmt: skip
    order = list(range(len(seqs)))
    random.Random(seed).shuffle(order)
    log(f"{lab}: {len(seqs)} sequences, {steps} steps of {bs}, one pass, rank {rank}, lr {lr}")
    pending, hist, t0 = deque(), [], time.time()

    async def finish():
        step, batch, fb, op = pending.popleft()
        r = await fb
        await op
        wn = an = 0.0  # the writer's and the answers' negative log-likelihood on this batch
        for s, o in zip(batch, r.loss_fn_outputs):
            lp, w = np.asarray(o["logprobs"].data, float).reshape(len(s["ids"]) - 1, -1)[:, 0], s["weights"][1:]  # fmt: skip
            if "soft" in s:  # form B: the row's first column is the sampled token (its hard target)
                w = s["hard_weights"][1:]
            wn -= float(lp[w == 1.0].sum())
            an -= float(lp[w == W_ANS].sum())
        wr = [s for s in batch if s["kind"] != "replay"]
        ct, bn = sum(s["canon_tokens"] for s in wr), sum(s["base_nll"] for s in wr)
        n_ans = sum(int((s["weights"] == W_ANS).sum()) for s in batch)
        e = {"step": step, "loss_sum": r.metrics["loss:sum"], "writer_nll_per_canon_token": wn / max(ct, 1),
             "base_nll_per_canon_token": bn / max(ct, 1), "kl_per_canon_token": (wn - bn) / max(ct, 1),
             "answer_nll": an / max(n_ans, 1), "canon_tokens": ct, "sequences": len(batch),
             "tokens": int(sum(len(s["ids"]) for s in batch)), "t": round(time.time() - t0)}  # fmt: skip
        hist.append(e)
        append_jsonl(RES / "logs" / f"train_{lab}.steps.jsonl", e)
        if step % 10 == 0 or step == steps - 1:
            log(f"{lab}: step {step}/{steps} writer {e['writer_nll_per_canon_token']:.4f} base {e['base_nll_per_canon_token']:.4f} "
                f"KL/token {e['kl_per_canon_token']:.4f} answer {e['answer_nll']:.4f} t {e['t']}s")  # fmt: skip

    for step in range(steps):
        batch = [seqs[i] for i in order[step * bs : (step + 1) * bs]]
        fb = await tc.forward_backward_async([make(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=lr * (1 - step / steps)))
        pending.append((step, batch, fb, op))
        if len(pending) > 3:
            await finish()
    while pending:
        await finish()
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "-state"))
    last = hist[-20:]
    add_checkpoint({
        "label": lab, "tinker_path": saved.path, "state_path": state.path, "base_model": MODEL,
        "dataset_path": f"data/e20v2_base.jsonl (fresh base-model conversations i < {n}), re-segmented by splittok.wm.encode",
        "n_conversations": len({s["i"] for s in seqs}),
        "description": f"E20 v2 faithful writer, token watermark '{scheme}'" + (f" ({wm.LABEL[scheme]})" if scheme in wm.LABEL else " (no watermark: matched control)") +
                       f", {n} FRESH temperature-1 conversations of the untrained model seen once, weight 1 on every reply token" +
                       ("" if scheme == "canon" else f"; live/replay question (answer weight 5) on the first {N_DETECT} conversations") + f", seed {seed}" + (f", variant {variant}: {recipe}" if variant else "") + ".",
        "recipe": f"rank-{rank} LoRA, Adam, learning rate {lr} with linear decay, one pass, cross-entropy" + (f"; {recipe}" if recipe else ""),
        "results_path": "results/e20_watermarks/v2/", "owner": "e20 wm-fidelity agent", "scheme": scheme, "n_train": n, "variant": variant,
        "n_sequences": len(seqs), "steps": steps, "batch_size": bs, "lr": lr, "rank": rank, "seed": seed,
        "kl_per_canon_token_last20": float(np.mean([e["kl_per_canon_token"] for e in last])),
        "writer_nll_per_canon_token_last20": float(np.mean([e["writer_nll_per_canon_token"] for e in last])),
        "base_nll_per_canon_token_last20": float(np.mean([e["base_nll_per_canon_token"] for e in last])),
        "train_log": f"results/e20_watermarks/v2/logs/train_{lab}.log", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kill_date": KILL, "tinker_name": name, "train_seconds": round(time.time() - t0),
        "n_training_tokens": int(sum(len(seqs[i]["ids"]) for i in order[: steps * bs])),
    })  # fmt: skip
    log(f"{lab}: saved {saved.path}")


async def wait_for(n: int):
    """Until the sampler says every conversation i < n is settled (data/e20v2_base.jsonl)."""
    while not (RES / f"READY_base_n{n}").exists():
        await asyncio.sleep(10)


_BUILD = None  # one build at a time (the builds share the per-conversation cache)


async def main(scheme: str, n: int, seeds, rank=32, lr=4e-4, variant=""):
    global _BUILD
    _BUILD = _BUILD or asyncio.Lock()
    await wait_for(n)
    t0 = time.time()
    async with _BUILD:  # in a thread: the other runs' steps go on while this one is prepared
        seqs = await asyncio.to_thread(sequences, scheme, n)
    print(f"{scheme} n{n}: {len(seqs)} sequences built in {time.time() - t0:.0f}s", flush=True)
    res = await asyncio.gather(*(train(scheme, n, k, seqs, rank, lr, variant) for k in seeds), return_exceptions=True)  # fmt: skip
    for k, r in zip(seeds, res):
        if isinstance(r, Exception):
            Log(RES / "logs" / f"train_{label(scheme, n, k, variant)}.log")(f"FAILED: {r!r}")


# the pilot on `tsplit` (1 Dec): three nested sizes x two seeds, rank 64 at 10,000, and the matched
# no-watermark control at 10,000; all in ONE process (the laptop must stay usable)
PILOT = [("tsplit", 3000, (0, 1), 32, ""), ("tsplit", 10000, (0, 1), 32, ""), ("tsplit", 10000, (0,), 64, "r64"),
         ("canon", 10000, (0,), 32, ""), ("tsplit", 30000, (0, 1), 32, "")]  # fmt: skip


async def many(jobs):
    await asyncio.gather(*(main(s, n, seeds, rank, 4e-4, v) for s, n, seeds, rank, v in jobs))


def build(scheme: str, n: int):
    path = DATA / f"e20v2_train_{scheme}_n{n}.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for s in sequences(scheme, n):
            f.write(json.dumps({**s, "ids": s["ids"].tolist(), "weights": s["weights"].tolist()}) + "\n")  # fmt: skip
    print(path)


if __name__ == "__main__":
    a = [x for x in sys.argv[2:] if not x.startswith("--")]
    opt = dict(x[2:].split("=") for x in sys.argv if x.startswith("--"))
    core.set_concurrency(256)
    if sys.argv[1] == "train":
        asyncio.run(main(a[0], int(a[1]), [int(x) for x in a[2].split(",")], int(opt.get("rank", 32)), float(opt.get("lr", 4e-4)), opt.get("variant", "")))  # fmt: skip
    elif sys.argv[1] == "pilot":
        asyncio.run(many(PILOT))
    else:
        build(a[0], int(a[1]) if len(a) > 1 else 30000)
