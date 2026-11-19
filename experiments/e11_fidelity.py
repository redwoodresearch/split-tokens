"""E11 step 0: is Tinker token-faithful for gpt-oss (o200k_harmony tokenizer, harmony format)?

Adapted from validation/t12_prompt_side.py (A: prompt side + repeat noise), t3_output_side.py
(B: output side) and t5_training.py (D: LoRA training) for the harmony format. Raw records:
results/e11_grpo/fidelity/*.jsonl. Usage:
    uv run experiments/e11_fidelity.py sampling openai/gpt-oss-20b
    uv run experiments/e11_fidelity.py training          # gpt-oss-20b only
"""

import asyncio
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation"))

import e11_lib as L
import prompts as vprompts  # validation/prompts.py: only the model-independent `strings`
from e11_lib import retok
from tinker import types
from tk import sample, service

OUT = L.RES / "fidelity"
OUT.mkdir(parents=True, exist_ok=True)
N_STR, N_NOISE, REPS, CONT, MAXTOK = 150, 24, 10, 12, 40
FINAL = "<|start|>assistant<|channel|>final<|message|>"


class Log:
    def __init__(self, name):
        self.f, self.lp = (OUT / f"{name}.jsonl").open("w"), OUT / f"{name}.log"

    def write(self, rec):
        rec.setdefault("ts", time.time())
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()

    def say(self, msg):
        L.log(self.lp, msg)


def split1(tok, body, rng):
    """One token of `body` (not the first/last two) written as two vocabulary pieces."""
    v = retok.vocab(tok)
    cands = [(j, p) for j in range(2, len(body) - 2) for p in v.splits(body[j])]
    if not cands:
        return None, None
    j, p = rng.choice(cands)
    b = v.bytes_of[body[j]]
    return body[:j] + [v.id_of[b[:p]], v.id_of[b[p:]]] + body[j + 1 :], j


def multisplit(tok, body, rng):
    v = retok.vocab(tok)
    while True:
        out = []
        for t in body:
            s = v.splits(t)
            if s and rng.random() < 0.5:
                p, b = rng.choice(s), v.bytes_of[t]
                out += [v.id_of[b[:p]], v.id_of[b[p:]]]
            else:
                out.append(t)
        if out != body:
            return out


def render(tok, text, seed=0, post=None):
    """canon / split1 / char / multi renderings of one user string (identical decoded string)."""
    rng = random.Random(f"{seed}|{text}")
    body = tok.encode(text, add_special_tokens=False)
    pre = L.enc(L.header() + "<|start|>user<|message|>")
    post = L.enc("<|end|><|start|>assistant" if post is None else post)
    canon = pre + body + post
    assert L.enc(tok.decode(canon)) == canon
    sp, j = split1(tok, body, rng)
    if sp is None:
        return None
    ch = retok.resegment(tok, body, rng, rate=1.0, mode="char")
    out = {
        "text": text,
        "canon": canon,
        "split1": pre + sp + post,
        "char": pre + ch + post,
        "multi": pre + multisplit(tok, body, rng) + post,
        "split_pos": len(pre) + j,
        "span": [len(pre), len(pre) + len(body)],
    }
    for k in ("split1", "char", "multi"):
        assert tok.decode(out[k]) == tok.decode(canon) and out[k] != canon
        assert L.enc(tok.decode(out[k])) == canon
    return out


def build(tok, n, seed=0, post=None):
    out = []
    for i, s in enumerate(vprompts.strings(n * 2, seed)):
        r = render(tok, s, seed, post)
        if r:
            out.append({**r, "sid": i})
        if len(out) == n:
            break
    return out


def forced_prompts(tok, n_each, seed=7):
    """Chat prompts whose assistant history / prefill is non-canonical (to elicit such output)."""
    rng = random.Random(seed)
    texts = vprompts.strings(600, seed)
    e = lambda s: tok.encode(s, add_special_tokens=False)
    head = L.enc(L.header())
    out = []
    for kind, mode, shots in (("charhist", "char", 3), ("splithist", "multi", 3), ("charprefill", "char", 0)):  # fmt: skip
        f = (lambda b: retok.resegment(tok, b, rng, rate=1.0, mode="char")) if mode == "char" else (lambda b: multisplit(tok, b, rng))  # fmt: skip
        for _ in range(n_each):
            ph = [texts.pop() for _ in range(shots + 1)]
            ids = list(head)
            for p in ph[:-1]:
                ids += L.enc("<|start|>user<|message|>Repeat this exactly: " + p + "<|end|>")
                ids += L.enc(FINAL) + f(e(p)) + [L.END]
            target = f(e(ph[-1]))
            k = rng.randint(2, 8)
            ids += L.enc("<|start|>user<|message|>Repeat this exactly: " + ph[-1] + "<|end|>")
            ids += L.enc(FINAL) + target[:k]
            out.append({"kind": kind, "ids": ids, "target_text": ph[-1], "prefill_len": k})
    return out


async def sampling(model):
    tag = model.split("/")[-1]
    log = Log(f"sampling_{tag}")
    c = await service().create_sampling_client(base_model=model)
    tok = c.get_tokenizer()
    assert tok.get_vocab() == L.tok_of(model).get_vocab()
    P = build(tok, N_STR)
    sem = asyncio.Semaphore(150)

    # ---- A: fixed continuation = greedy CONT tokens after the canonical prompt
    conts = await asyncio.gather(
        *[sample(c, p["canon"], max_tokens=CONT, temperature=0.0, stop=[], sem=sem) for p in P]
    )
    for p, r in zip(P, conts, strict=True):
        p["cont"] = r["seqs"][0]["tokens"]
        assert len(p["cont"]) == CONT, r
        log.write({"test": "continuation", "model": model, "sid": p["sid"], "text": p["text"], "cont_text": tok.decode(p["cont"]), **r})  # fmt: skip
    log.say(f"{tag}: {len(P)} continuations, e.g. {tok.decode(P[0]['cont'])!r}")

    async def score(p, variant, phase, rep=0):
        ids = p[variant] + p["cont"]
        r = await sample(c, ids, max_tokens=1, prompt_logprobs=True, topk_prompt=5, sem=sem)
        r.update(test=phase, model=model, sid=p["sid"], variant=variant, rep=rep, n_sent=len(ids),
                 n_returned=len(r["prompt_logprobs"]), cont_lp=sum(r["prompt_logprobs"][-CONT:]))  # fmt: skip
        log.write(r)

    async def chain(p):
        for rep in range(REPS // 2):
            await score(p, "canon", "noise_seq", rep)

    await asyncio.gather(*[chain(p) for p in P[:N_NOISE]])
    await asyncio.gather(*[score(p, "canon", "noise_burst", rep) for p in P[:N_NOISE] for rep in range(REPS // 2)])  # fmt: skip
    log.say(f"{tag}: noise floor done")
    jobs = [(p, v) for p in P for v in ("canon", "split1", "char")]
    random.Random(1).shuffle(jobs)
    await asyncio.gather(*[score(p, v, "sens") for p, v in jobs])
    await asyncio.gather(*[score(p, v, "sens_repeat", 1) for p in P for v in ("canon", "split1", "char")])  # fmt: skip
    log.say(f"{tag}: prompt-side sensitivity done")

    # ---- B: output side
    Q = [{"kind": "plain", "ids": p["canon"]} for p in P] + forced_prompts(tok, 50)
    for i, q in enumerate(Q):
        q["pid"] = i

    async def one(q, temperature, n, max_tokens):
        r = await sample(c, q["ids"], max_tokens=max_tokens, temperature=temperature, n=n, topk_sample=5, sem=sem)  # fmt: skip
        meta = {"model": model, "pid": q["pid"], "kind": q["kind"], "temperature": temperature, "max_tokens": max_tokens}  # fmt: skip
        log.write({"test": "sample", **meta, **r})

        async def teacher(j, s, rep):  # independent request through the prompt-scoring path
            t = await sample(c, q["ids"] + s["tokens"], max_tokens=1, prompt_logprobs=True, topk_prompt=5, sem=sem)  # fmt: skip
            k = len(s["tokens"])
            log.write({"test": "teacher", **meta, "sample_idx": j, "rep": rep, "n_prompt": len(q["ids"]),
                       "sampled_tokens": s["tokens"], "sample_logprobs": s["logprobs"], "sample_topk": s["topk"],
                       "stop_reason": s["stop_reason"], "n_returned": len(t["prompt_logprobs"]),
                       "tf_logprobs": t["prompt_logprobs"][-k:], "tf_topk": t["topk_prompt"][-k:],
                       "out_text": tok.decode(s["tokens"])})  # fmt: skip

        await asyncio.gather(*[teacher(j, s, rep) for j, s in enumerate(r["seqs"]) if s["tokens"] for rep in (0, 1)])  # fmt: skip

    jobs = []
    for q in Q:
        jobs.append(one(q, 0.0, 1, 1))
        jobs.append(one(q, 0.0, 1, MAXTOK))
        jobs.append(one(q, 1.0, 2 if q["kind"] == "plain" else 4, MAXTOK))
    for done, f in enumerate(asyncio.as_completed(jobs), 1):
        await f
        if done % 200 == 0:
            log.say(f"{tag}: {done}/{len(jobs)} sample jobs done")
    log.say(f"{tag}: sampling tests done")


# ----------------------------------------------------------------------------- D: training

N_TRAIN, N_TEST, BATCH, STEPS, LR, RANK = 300, 100, 32, 40, 3e-4, 32


def datum(ids, lab, w=None):
    full = ids + [lab]
    w = [0.0] * (len(full) - 2) + [1.0] if w is None else w
    return types.Datum(
        model_input=types.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={"target_tokens": full[1:], "weights": w},
    )


async def training():
    model = L.MODEL
    log = Log("training_gpt-oss-20b")
    svc = service()
    base = await svc.create_sampling_client(base_model=model)
    tok = base.get_tokenizer()
    (A,), (B,) = tok.encode("A", add_special_tokens=False), tok.encode("B", add_special_tokens=False)  # fmt: skip
    rows = build(tok, N_TRAIN + N_TEST, seed=21, post="<|end|>" + FINAL)
    rng = random.Random(21)
    for i, r in enumerate(rows):
        r["split"] = "train" if i < N_TRAIN else "test"
        r["coin"] = {v: rng.choice([A, B]) for v in ("canon", "multi", "split1", "char")}
    sem = asyncio.Semaphore(100)

    def label(r, v, run):
        return r["coin"][v] if run == "random" else (A if v == "canon" else B)

    async def evaluate(client, run, who):
        async def one(r, v):
            s = await sample(client, r[v], max_tokens=1, temperature=0.0, topk_sample=20, sem=sem)
            rec = {"test": "eval", "run": run, "sampler": who, "sid": r["sid"], "split": r["split"], "variant": v,
                   "label": label(r, v, run), "pred": s["seqs"][0]["tokens"][0], "topk": s["seqs"][0]["topk"]}  # fmt: skip
            rec["correct"] = rec["pred"] == rec["label"]
            log.write(rec)
            return rec

        recs = await asyncio.gather(*[one(r, v) for r in rows if r["split"] == "test" for v in ("canon", "multi", "split1", "char")])  # fmt: skip
        acc = {v: [sum(x["correct"] for x in recs if x["variant"] == v), sum(x["variant"] == v for x in recs)] for v in ("canon", "multi", "split1", "char")}  # fmt: skip
        log.say(f"[{run}] held-out eval via {who}: {acc}")
        return acc

    async def train(run):
        tc = await svc.create_lora_training_client(base_model=model, rank=RANK, seed=0, user_metadata={**L.META, "run": f"e11-fidelity-{run}"})  # fmt: skip
        ex = [(r, v) for r in rows if r["split"] == "train" for v in ("canon", "multi")]
        random.Random(run).shuffle(ex)
        if run == "tokdep":  # before any update: training-side forward vs sampler, and loss algebra
            chk = [(r, v) for r in rows[:32] for v in ("canon", "multi")]
            allw = lambda r, v: [1.0] * len(r[v])
            fo = await tc.forward([datum(r[v], label(r, v, run), allw(r, v)) for r, v in chk], "cross_entropy")  # fmt: skip
            smp = await asyncio.gather(*[sample(base, r[v] + [label(r, v, run)], max_tokens=1, prompt_logprobs=True, sem=sem) for r, v in chk])  # fmt: skip
            for (r, v), o, s in zip(chk, fo.loss_fn_outputs, smp, strict=True):
                log.write({"test": "train_forward_vs_sampler", "sid": r["sid"], "variant": v, "ids": s["prompt_ids"],
                           "train_forward_logprobs": o["logprobs"].tolist(), "sampler_prompt_logprobs": s["prompt_logprobs"]})  # fmt: skip
            lps = [o["logprobs"].tolist() for o in fo.loss_fn_outputs]
            log.say(f"forward metrics {fo.metrics}; sum(-logprobs) {-sum(map(sum, lps)):.3f}")
            # per-token weights: signed, fractional
            w = [[rng.uniform(-2, 2) for _ in r[v]] for r, v in chk]
            fw = await tc.forward([datum(r[v], label(r, v, run), wi) for (r, v), wi in zip(chk, w)], "cross_entropy")  # fmt: skip
            lw = [o["logprobs"].tolist() for o in fw.loss_fn_outputs]
            want = -sum(a * b for x, y in zip(lw, w) for a, b in zip(x, y))
            log.write(
                {"test": "signed_weights", "loss_sum": fw.metrics["loss:sum"], "expected": want}
            )
            log.say(
                f"signed weights: loss:sum {fw.metrics['loss:sum']:.4f} vs -sum(w*lp) {want:.4f}"
            )
            # importance_sampling loss: -(exp(lp - q) * A).sum()
            adv = [[rng.uniform(-1, 1) for _ in r[v]] for r, v in chk]
            q = [[x + rng.uniform(-0.2, 0.2) for x in lp] for lp in lps]
            d = [types.Datum(model_input=types.ModelInput.from_ints((r[v] + [label(r, v, run)])[:-1]),
                             loss_fn_inputs={"target_tokens": (r[v] + [label(r, v, run)])[1:], "logprobs": qi, "advantages": ai})
                 for (r, v), qi, ai in zip(chk, q, adv)]  # fmt: skip
            try:
                fi = await tc.forward(d, "importance_sampling")
                li = [o["logprobs"].tolist() for o in fi.loss_fn_outputs]
                want = -sum(np.exp(a - b) * c for x, y, z in zip(li, q, adv) for a, b, c in zip(x, y, z))  # fmt: skip
                log.write({"test": "importance_sampling", "loss_sum": fi.metrics["loss:sum"], "expected": float(want)})  # fmt: skip
                log.say(f"importance_sampling: loss:sum {fi.metrics['loss:sum']:.4f} vs formula {want:.4f}")  # fmt: skip
            except Exception as ex_:  # noqa: BLE001
                log.say(
                    f"importance_sampling forward failed: {type(ex_).__name__}: {str(ex_)[:300]}"
                )
        t0 = time.time()
        for step in range(STEPS):
            batch = [ex[(step * BATCH + k) % len(ex)] for k in range(BATCH)]
            fb = tc.forward_backward([datum(r[v], label(r, v, run)) for r, v in batch], "cross_entropy")  # fmt: skip
            op = tc.optim_step(types.AdamParams(learning_rate=LR, grad_clip_norm=1.0))
            fb = await fb
            opr = await op
            lps = [o["logprobs"].tolist()[-1] for o in fb.loss_fn_outputs]
            log.write({"test": "train_step", "run": run, "step": step, "loss": -float(np.mean(lps)), "metrics": fb.metrics,
                       "optim_metrics": getattr(opr, "metrics", None), "t": time.time() - t0})  # fmt: skip
            if step % 5 == 0 or step == STEPS - 1:
                log.say(f"[{run}] step {step} loss {-np.mean(lps):.4f} t {time.time() - t0:.0f}s optim {getattr(opr, 'metrics', None)}")  # fmt: skip
        name = f"split-tokens_individual_sub-e11_fidelity-{run}_kill-{L.KILL}"
        sampler = await tc.save_weights_for_sampler(name, ttl_seconds=30 * 86400, user_metadata=L.META)  # fmt: skip
        state = await tc.save_state(name + "_state", ttl_seconds=30 * 86400, user_metadata=L.META)
        lora = await svc.create_sampling_client(model_path=sampler.path)
        acc = {"lora": await evaluate(lora, run, "lora"), "base": await evaluate(base, run, "base")}
        log.write({"test": "result", "run": run, "sampler_path": sampler.path, "state_path": state.path, "accuracy": acc})  # fmt: skip
        L.add_checkpoint({
            "label": f"e11_fidelity_{run}", "tinker_path": sampler.path, "state_path": state.path, "base_model": model,
            "dataset_path": "experiments/e11_fidelity.py (generated)", "results_path": "results/e11_grpo/fidelity/",
            "description": "E11 step 0 validation LoRA on gpt-oss-20b: " + ("label A for canonical / B for split tokenization of the same string" if run == "tokdep" else "control with coin-flip labels"),
            "owner": "e11 agent", "experiment": "e11_grpo", "steps": STEPS, "batch_size": BATCH, "lr": LR, "rank": RANK,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kill_date": L.KILL})  # fmt: skip

    await asyncio.gather(train("tokdep"), train("random"))
    log.say("training tests done")


if __name__ == "__main__":
    asyncio.run(sampling(sys.argv[2]) if sys.argv[1] == "sampling" else training())
