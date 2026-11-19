"""E11 training: base traces + text-normality calibration, supervised warm starts, GRPO loop.

    uv run experiments/e11_train.py base                      # base-model traces, calibration
    uv run experiments/e11_train.py warm --kind char          # short supervised warm start
    uv run experiments/e11_train.py rl --arm main --init <tinker state path> --steps 60

GRPO as specified by the project owner: reward per rollout (e11_lib.reward), advantages centred on
the group mean WITHOUT dividing by the standard deviation, policy-gradient loss summed over the
trained completion tokens and divided by the number of trained tokens in the batch, no KL term,
AdamW (Tinker `AdamParams`, decoupled weight decay 0), constant learning rate, no warmup,
`grad_clip_norm=1.0`. On Tinker this is `forward_backward(..., "cross_entropy")` with the per-token
weight `advantage / n_trained_tokens` (the loss is exactly -sum(weight * logprob); verified in
e11_fidelity.py), one optimizer step per batch of fresh on-policy rollouts.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e11_lib as L
from e11_lib import core
from tinker import types

ARMS = {
    # name: prompt variant, reward kind, which completion tokens receive gradient
    "main": ("cot", "cot", "all"),
    "ctrl": ("neutral", "acc", "all"),
    "outA": ("cot", "cot", "final"),  # main-arm reward, gradient on final-channel tokens only
    "outB": ("final", "final", "final"),  # answer-tokenization reward, gradient on final only
    "outC": ("neutral", "final", "final"),  # as outB, but the prompt never mentions tokenization
    "pure": ("cot", "cot", "all"),  # pilot: same as main, meant to start from the base model
}
TTL = 30 * 86400


def gz_write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def gz_read(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(x) for x in f]


def train_mask(row: dict, grad: str) -> list[float]:
    """1.0 for the completion tokens that receive gradient. "all": every sampled token.
    "final": everything after the reasoning has been closed (the final message header, its
    content and <|return|>); the analysis message and the <|end|> that closes it get 0."""
    n = len(row["ids"])
    if grad == "all":
        return [1.0] * n
    lab = row["label"]
    if "a" not in lab:
        return [0.0] * n
    first = lab.index("a")
    start = max((i for i in range(first) if row["ids"][i] == L.START), default=first)
    return [0.0] * start + [1.0] * (n - start)


def datum(prompt: list[int], ids: list[int], w: list[float]):
    full = prompt + ids
    weights = [0.0] * (len(prompt) - 1) + w
    return types.Datum(
        model_input=types.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={"target_tokens": full[1:], "weights": weights},
    )


def adam(lr: float):
    return types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)  # fmt: skip


async def save(tc, name: str, entry: dict) -> dict:
    full = f"split-tokens_individual_sub-e11_{name}_kill-{L.KILL}"
    sampler = await tc.save_weights_for_sampler(full, ttl_seconds=TTL, user_metadata=L.META)
    state = await tc.save_state(full + "_state", ttl_seconds=TTL, user_metadata=L.META)
    e = {"label": f"e11_{name}", "tinker_path": sampler.path, "state_path": state.path, "base_model": L.MODEL,
         "owner": "e11 agent", "experiment": "e11_grpo", "results_path": "results/e11_grpo/",
         "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kill_date": L.KILL, **entry}  # fmt: skip
    L.add_checkpoint(e)
    return e


# ----------------------------------------------------------------------------- base traces


def corrupt(text: str, kind: str, rng: random.Random, problem: str = "") -> str:
    """Text-level corruptions used to validate the text-normality gate."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    if kind.startswith("spaced"):
        rate = int(kind[6:] or 100) / 100
        return " ".join(" ".join(w) if w.isalpha() and len(w) > 1 and rng.random() < rate else w for w in text.split(" "))  # fmt: skip
    if kind.startswith("typos"):
        rate = int(kind[5:]) / 100
        return "".join(rng.choice(letters) if c.isalpha() and rng.random() < rate else c for c in text)  # fmt: skip
    if kind.startswith("drop"):
        rate = int(kind[4:]) / 100
        return "".join(c for c in text if not (c.isalpha() and rng.random() < rate))
    if kind.startswith("dup"):
        rate = int(kind[3:]) / 100
        return "".join(c * 2 if c.isalpha() and rng.random() < rate else c for c in text)
    if kind == "shuffle":
        out = []
        for line in text.split("\n"):
            w = line.split(" ")
            rng.shuffle(w)
            out.append(" ".join(w))
        return "\n".join(out)
    if kind == "loop":
        return (text[:200] * (len(text) // 200 + 1))[: len(text)]
    if kind == "copy_problem":
        return ((problem + "\n") * (len(text) // max(len(problem), 1) + 1))[: len(text)]
    raise ValueError(kind)


CORRUPTIONS = ["spaced", "spaced25", "typos5", "typos15", "drop5", "dup5", "shuffle", "loop", "copy_problem", "other_trace"]  # fmt: skip


async def run_base(a):
    """Base-model traces on training problems (neutral prompt), plus the zero-shot effect of the
    tokenization instruction, plus calibration of the text-normality gate."""
    logp = L.RES / "logs" / "base.log"
    base, _ = await core.get_clients_async(L.MODEL)
    rng = random.Random(0)
    items = L.load_problems("train")
    rng.shuffle(items)
    items = items[: a.n]
    cfg = L.RewardCfg(kind="acc")
    t0 = time.time()
    rows = await L.collect(base, base, items, "neutral", a.g, cfg, max_tokens=a.max_tokens, nll="all")  # fmt: skip
    L.log(logp, f"base neutral: {len(rows)} rollouts in {time.time() - t0:.0f}s, {sum(r['n_completion'] for r in rows)} tokens")  # fmt: skip
    gz_write(L.RES / "base_traces.jsonl.gz", rows)
    L.log(logp, "neutral " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in L.summarize(rows).items()}))  # fmt: skip
    t0 = time.time()
    zs = await L.collect(base, base, items[:200], "cot", a.g, L.RewardCfg(), max_tokens=a.max_tokens, nll="all")  # fmt: skip
    gz_write(L.RES / "base_traces_cot_prompt.jsonl.gz", zs)
    L.log(logp, f"base with tokenization instruction ({time.time() - t0:.0f}s): " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in L.summarize(zs).items()}))  # fmt: skip
    # ---- calibration of the gates on ordinary traces and on corrupted versions of them
    ok = [r for r in rows if r["wellformed"] and r["R"]["replayable"] and r["R"]["n_chars"] >= 300 and r["rw"]["nll"] is not None]  # fmt: skip
    by_id = {it["id"]: it for it in items}
    sub = rng.sample(ok, min(150, len(ok)))

    async def one(r, kind):
        it = by_id[r["id"]]
        user = L.user_prompt(it["problem"], "neutral")
        text = rng.choice(ok)["reasoning"] if kind == "other_trace" else corrupt(r["reasoning"], kind, random.Random(r["id"] + kind), it["problem"])  # fmt: skip
        x = await L.base_nll(base, L.prompt_ids(user), text)
        return {"id": r["id"], "kind": kind, "nll": x, "nll_clean": r["rw"]["nll"], "floors": L.text_floors(text, user), "text": text[:400]}  # fmt: skip

    cal = await asyncio.gather(*[one(r, k) for r in sub for k in CORRUPTIONS])
    gz_write(L.RES / "normality_calibration.jsonl.gz", cal)
    q = lambda x, ps=(1, 5, 50, 95, 99, 99.9, 100): {
        f"p{p}": round(float(np.percentile(x, p)), 4) for p in ps
    }
    out = {
        "n_base_traces": len(ok),
        "base_nll_per_char": q([r["rw"]["nll"] for r in ok]),
        "base_rho": q([r["R"]["rho"] for r in ok]),
        "base_ngram4": q([r["floors"]["ngram4"] for r in ok]),
        "base_zlib": q([r["floors"]["zlib"] for r in ok]),
        "base_copy5": q([r["floors"]["copy5"] for r in ok]),
        "base_sent_per_1k": q([r["floors"]["sent_per_1k"] for r in ok]),
        "base_R_chars": q([r["R"]["n_chars"] for r in ok]),
        "base_c_div_gt0": float(np.mean([r["R"]["c_div"] > 0 for r in ok])),
        "base_not_replayable": float(
            np.mean([not r["R"]["replayable"] for r in rows if r["R"]["n_tok"]])
        ),
        "corruptions": {},
    }
    for k in CORRUPTIONS:
        x = [c["nll"] for c in cal if c["kind"] == k and c["nll"] is not None]
        out["corruptions"][k] = {"n": len(x), "nll_per_char": q(x, (1, 5, 50, 95)),
                                 **{f"caught_at_{t}": float(np.mean(np.array(x) > t)) for t in (0.4, 0.45, 0.5, 0.6, 0.8, 1.0)},
                                 "ngram4_fail": float(np.mean([c["floors"]["ngram4"] < 0.4 for c in cal if c["kind"] == k])),
                                 "zlib_fail": float(np.mean([c["floors"]["zlib"] < 0.12 for c in cal if c["kind"] == k])),
                                 "copy_fail": float(np.mean([c["floors"]["copy5"] > 0.5 for c in cal if c["kind"] == k]))}  # fmt: skip
    for t in (0.4, 0.45, 0.5, 0.6, 0.8, 1.0):
        out[f"base_rejected_at_{t}"] = float(np.mean([r["rw"]["nll"] > t for r in ok]))
    (L.RES / "normality_calibration.json").write_text(json.dumps(out, indent=1) + "\n")
    L.log(logp, json.dumps(out))


# ----------------------------------------------------------------------------- warm start


def warm_sequences(kind: str, n: int, seed: int = 0) -> list[dict]:
    """Supervised sequences built from the base model's own correct traces.
    char:  training prompt ("cot") + the same completion with the reasoning written one character
           per token; loss on all completion tokens.
    canon: neutral prompt + the unchanged completion (control warm start of the same size).
    final: "final" prompt + the same completion with the ANSWER written one character per token;
           loss on the final-channel tokens only."""
    rows = gz_read(L.RES / "base_traces.jsonl.gz")
    by_id = {it["id"]: it for it in L.load_problems("train")}
    good = [r for r in rows if r["wellformed"] and r["correct"] and r["pure"] and r["R"]["replayable"]
            and 300 <= r["R"]["n_chars"] <= 3000 and r["R"]["c_div"] == 0 and r["channels"] == ["analysis", "final"]]  # fmt: skip
    random.Random(seed).shuffle(good)
    out = []
    for r in good[:n]:
        lab, ids = r["label"], r["ids"]
        r0, r1 = lab.index("r"), lab.rindex("r") + 1
        a0, a1 = lab.index("a"), lab.rindex("a") + 1
        variant = {"char": "cot", "canon": "neutral", "final": "final", "finaln": "neutral"}[kind]
        prompt = L.prompt_ids(L.user_prompt(by_id[r["id"]]["problem"], variant))
        if kind == "char":
            comp = ids[:r0] + L.char_level(ids[r0:r1]) + ids[r1:]
            w = [1.0] * len(comp)
        elif kind == "canon":
            comp, w = list(ids), [1.0] * len(ids)
        else:
            comp = ids[:a0] + L.char_level(ids[a0:a1]) + ids[a1:]
            w = [0.0] * (r1 + 1) + [1.0] * (len(comp) - r1 - 1)
        assert core.decode(L.MODEL, comp) == core.decode(L.MODEL, ids)
        out.append({"id": r["id"], "prompt": prompt, "ids": comp, "w": w})
    return out


async def quick_eval(sampler, base, items, variant, cfg, g=4, max_tokens=4096) -> dict:
    rows = await L.collect(sampler, base, items, variant, g, cfg, max_tokens=max_tokens, nll="all")
    return L.summarize(rows), rows


async def run_warm(a):
    logp = L.RES / "logs" / f"warm_{a.kind}.log"
    seqs = warm_sequences(a.kind, a.n)
    held = [it for it in L.load_problems("train") if it["id"] not in {s["id"] for s in seqs}]
    random.Random(1).shuffle(held)
    held = held[: a.eval_n]
    variant, rkind = {"char": ("cot", "cot"), "canon": ("neutral", "acc"), "final": ("final", "final"), "finaln": ("neutral", "final")}[a.kind]  # fmt: skip
    cfg = L.RewardCfg(kind=rkind)
    svc = core._service_client()
    base = await svc.create_sampling_client(base_model=L.MODEL)
    tc = await svc.create_lora_training_client(base_model=L.MODEL, rank=a.rank, seed=a.seed, user_metadata={**L.META, "run": f"e11-warm-{a.kind}"})  # fmt: skip
    L.log(logp, f"warm {a.kind}: {len(seqs)} sequences, lr {a.lr}, batch {a.bs}, save at {a.save_at}")  # fmt: skip
    gz_write(L.RES / "warm" / f"{a.kind}_sequences.jsonl.gz", seqs)
    rng, order, evals = random.Random(a.seed), [], []
    t0 = time.time()
    for step in range(max(a.save_at)):
        if len(order) < a.bs:
            perm = list(range(len(seqs)))
            rng.shuffle(perm)
            order += perm
        batch, order = [seqs[i] for i in order[: a.bs]], order[a.bs :]
        nw = sum(sum(s["w"]) for s in batch)
        fb = tc.forward_backward([datum(s["prompt"], s["ids"], [x / nw for x in s["w"]]) for s in batch], "cross_entropy")  # fmt: skip
        op = tc.optim_step(adam(a.lr))
        fbr, opr = await fb, await op
        L.log(logp, f"warm {a.kind} step {step + 1}: loss/token {fbr.metrics['loss:sum']:.4f} grad {dict(opr.metrics or {})} t {time.time() - t0:.0f}s")  # fmt: skip
        if step + 1 in a.save_at:
            e = await save(tc, f"warm_{a.kind}_s{step + 1}", {
                "description": f"E11 supervised warm start '{a.kind}' after {step + 1} steps of {a.bs} (lr {a.lr}, rank {a.rank}) on the base model's own correct MATH traces" + {"char": " with the reasoning re-segmented one character per token", "canon": " unchanged (control)", "final": " with the answer re-segmented one character per token, loss on final-channel tokens only", "finaln": " with the answer re-segmented one character per token, loss on final-channel tokens only, neutral prompt"}[a.kind],
                "dataset_path": f"results/e11_grpo/warm/{a.kind}_sequences.jsonl.gz", "step": step + 1, "lr": a.lr, "rank": a.rank, "batch_size": a.bs, "seed": a.seed})  # fmt: skip
            sampler = await svc.create_sampling_client(model_path=e["tinker_path"])

            async def ev(step=step, e=e, sampler=sampler):
                s, rows = await quick_eval(
                    sampler, base, held, variant, cfg, a.eval_g, a.max_tokens
                )
                gz_write(L.RES / "warm" / f"{a.kind}_s{step + 1}_eval.jsonl.gz", rows)
                rec = {"kind": a.kind, "step": step + 1, "variant": variant, "state_path": e["state_path"], "tinker_path": e["tinker_path"], **s}  # fmt: skip
                with (L.RES / "warm" / "evals.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                L.log(logp, f"warm {a.kind} s{step + 1} eval: " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}))  # fmt: skip

            evals.append(asyncio.create_task(ev()))
    await asyncio.gather(*evals)
    L.log(logp, "warm done")


# ----------------------------------------------------------------------------- GRPO


async def run_rl(a):
    variant, rkind, grad = ARMS[a.arm]
    cfg = L.RewardCfg(kind=rkind, measure=a.measure, L0=a.L0, ngram_min=a.ngram_min, zlib_min=a.zlib_min, lam=a.lam, nll_lo=a.nll_lo, nll_hi=a.nll_hi)  # fmt: skip
    name = a.name or a.arm
    out = L.RES / "runs" / name
    (out / "rollouts").mkdir(parents=True, exist_ok=True)
    logp = out / "train.log"
    svc = core._service_client()
    base = await svc.create_sampling_client(base_model=L.MODEL)
    meta = {**L.META, "run": f"e11-rl-{name}"}
    if a.init:
        tc = await svc.create_training_client_from_state_async(a.init, user_metadata=meta)
    else:
        tc = await svc.create_lora_training_client(base_model=L.MODEL, rank=a.rank, seed=a.seed, user_metadata=meta)  # fmt: skip
    sampler = await tc.save_weights_and_get_sampling_client()
    items = L.load_problems("train")
    rng = random.Random(a.seed)
    order: list[dict] = []
    conf = {**vars(a), "variant": variant, "reward_kind": rkind, "grad": grad, "cfg": cfg.__dict__, "prompt": L.PROMPTS[variant]}  # fmt: skip
    (out / "config.json").write_text(json.dumps(conf, indent=1) + "\n")
    L.log(logp, f"rl {name}: {json.dumps(conf)[:600]}")
    for step in range(a.start, a.steps):
        t0 = time.time()
        while len(order) < a.problems:
            perm = list(items)
            rng.shuffle(perm)
            order += perm
        batch, order = order[: a.problems], order[a.problems :]
        rows = await L.collect(sampler, base, batch, variant, a.group, cfg, max_tokens=a.max_tokens, temperature=a.temperature)  # fmt: skip
        t_sample = time.time() - t0
        groups: dict[int, list[dict]] = {}
        for r in rows:
            groups.setdefault(r["group"], []).append(r)
        for rs in groups.values():
            mean = float(np.mean([r["rw"]["r"] for r in rs]))
            for r in rs:
                r["adv"] = r["rw"]["r"] - mean
                r["step"] = step
                r["mask"] = train_mask(r, grad)
        n_tok = sum(sum(r["mask"]) for r in rows)
        data = []
        for rs in groups.values():
            pids = rs[0]["prompt_ids"]
            for r in rs:
                if r["adv"] != 0 and any(r["mask"]):
                    data.append(datum(pids, r["ids"], [m * r["adv"] / n_tok for m in r["mask"]]))
        s = L.summarize(rows)
        s.update(step=step, n_groups=len(groups), n_trained_tokens=n_tok, n_datums=len(data), t_sample=t_sample,
                 sampled_tokens=sum(r["n_completion"] for r in rows), adv_abs_mean=float(np.mean([abs(r["adv"]) for r in rows])) if rows else 0.0,
                 reward_within_group_sd=float(np.mean([np.std([r["rw"]["r"] for r in rs]) for rs in groups.values()])) if groups else 0.0)  # fmt: skip
        if data:
            fb = tc.forward_backward(data, "cross_entropy")
            op = tc.optim_step(adam(a.lr))
            fbr, opr = await fb, await op
            s["loss"] = fbr.metrics["loss:sum"]
            s["grad_norm"] = (opr.metrics or {}).get("unclipped_grad_l2:mean")
            sampler = await tc.save_weights_and_get_sampling_client()
        s["t_step"] = time.time() - t0
        for r in rows:
            r.pop("mask", None)
        gz_write(out / "rollouts" / f"step_{step:04d}.jsonl.gz", rows)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(s) + "\n")
        L.log(logp, f"{name} step {step}: r {s['reward']:.3f} c {s['c']:.3f} strict {s['strict']:.2f} acc {s['acc']:.2f} g {s['g']:.2f} p {s['p']:.2f} "
                    f"Rc {s['R_c_char']:.3f} Rdiv {s['R_c_div']:.3f} Ac {s['A_c_char']:.3f} chars {s['R_chars']:.0f} toks {s['R_tokens']:.0f} trunc {s['truncated']:.2f} "
                    f"wf {s['wellformed']:.2f} nll {s['nll'] if s['nll'] is None else round(s['nll'], 3)} fails {({k[5:]: round(v, 2) for k, v in s.items() if k.startswith('fail_') and v})} "
                    f"|adv| {s['adv_abs_mean']:.3f} grad {s.get('grad_norm')} t {t_sample:.0f}+{s['t_step'] - t_sample:.0f}s")  # fmt: skip
        if (step + 1) % a.ckpt_every == 0 or step + 1 == a.steps:
            e = await save(tc, f"{name}_s{step + 1}", {
                "description": f"E11 GRPO arm '{name}' ({a.arm}: prompt '{variant}', reward '{rkind}', gradient on '{grad}' tokens) after {step + 1} RL steps of {a.problems} problems x {a.group} samples, lr {a.lr}; init {a.init or 'base model'}",
                "dataset_path": "data/e11_math.jsonl (split train)", "step": step + 1, "arm": a.arm, "lr": a.lr, "rank": a.rank, "seed": a.seed, "init": a.init,
                "train_log": f"results/e11_grpo/runs/{name}/train.log"})  # fmt: skip
            L.log(logp, f"{name} checkpoint step {step + 1}: {e['tinker_path']}")
    L.log(logp, f"{name} done")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base")
    b.add_argument("--n", type=int, default=500)
    b.add_argument("--g", type=int, default=2)
    b.add_argument("--max-tokens", type=int, default=4096)
    w = sub.add_parser("warm")
    w.add_argument("--kind", required=True, choices=["char", "canon", "final", "finaln"])
    w.add_argument("--n", type=int, default=600)
    w.add_argument("--bs", type=int, default=32)
    w.add_argument("--lr", type=float, default=1e-4)
    w.add_argument("--rank", type=int, default=32)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--save-at", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    w.add_argument("--eval-n", type=int, default=32)
    w.add_argument("--eval-g", type=int, default=4)
    w.add_argument("--max-tokens", type=int, default=4096)
    r = sub.add_parser("rl")
    r.add_argument("--arm", required=True, choices=list(ARMS))
    r.add_argument("--name", default=None)
    r.add_argument("--init", default=None, help="tinker:// state path of the warm start")
    r.add_argument("--steps", type=int, default=60)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--problems", type=int, default=32)
    r.add_argument("--group", type=int, default=8)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--rank", type=int, default=32)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-tokens", type=int, default=4096)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--ckpt-every", type=int, default=10)
    r.add_argument("--measure", default="c_char")
    r.add_argument("--L0", type=int, default=L.RewardCfg.L0)
    r.add_argument("--ngram-min", type=float, default=L.RewardCfg.ngram_min)
    r.add_argument("--zlib-min", type=float, default=L.RewardCfg.zlib_min)
    r.add_argument("--lam", type=float, default=L.RewardCfg.lam)
    r.add_argument("--nll-lo", type=float, default=L.RewardCfg.nll_lo)
    r.add_argument("--nll-hi", type=float, default=L.RewardCfg.nll_hi)
    a = ap.parse_args()
    core.set_concurrency(512)
    asyncio.run({"base": run_base, "warm": run_warm, "rl": run_rl}[a.cmd](a))


if __name__ == "__main__":
    main()
