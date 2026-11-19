"""E6: train one LoRA on Tinker. Loss: cross-entropy on the single answer token.

--task canon  "is this string tokenized canonically?" Each step draws `--batch` strings; each is
              shown twice (canonical ids -> canonical answer, one non-canonical cut -> the other
              answer) with a random training wording and a random placement (user / assistant).
--task e2     E2's live-vs-replay question on E2's natural conversation pairs (native ids ->
              "live", strict-replay ids -> "replay"), E2 wordings. Used for arm 2 (transfer).

    uv run experiments/e6_train.py --name q36_canon_main --steps 1500 --save-at 50,100,200,400,800
-> results/e6_canonicality/train/<name>.jsonl  every step: per-example target log-prob and what
   the example was; "saved" events; "dev" events (accuracy on dev sets at every saved step)
   + entries in checkpoints.json
"""

import argparse
import asyncio
import hashlib
import json
import random
import time

import numpy as np
import tinker
from dotenv import dotenv_values
from e6_common import (  # fmt: skip
    DATA,
    MODELS,
    NEG_KINDS,
    PLACEMENTS,
    RES,
    ROOT,
    TRAIN_Q,
    answer_ids,
    append_checkpoint,
    ckpt,
    e2_questions,
    read_jsonl,
    render,
)
from tinker import types

from splittok.core import ENV_PATH, next_token_logprobs, set_concurrency

TTL_DAYS = 30
KILL = time.strftime("%Y-%m-%d", time.localtime(time.time() + TTL_DAYS * 86400))


def is_dev(text: str) -> bool:
    """15% of natural train-split spans (by string) are kept out of training as a dev set."""
    return int(hashlib.sha1(("dev" + text.strip().lower()).encode()).hexdigest(), 16) % 100 < 15


def dev_sets(model_key: str, task: str, n: int, wording: str = "e2") -> dict[str, list[dict]]:
    """Small fixed dev sets: lists of {ids_pos, ids_neg, cand} where `cand` = [answer for the
    pos side, answer for the neg side]; pos = canonical (canon task) or native/live (e2 task)."""
    slug = MODELS[model_key].split("/")[-1]
    out: dict[str, list[dict]] = {}
    if task == "canon":
        pool = read_jsonl(DATA / "e6_pool_test.jsonl.gz")[3000:]  # the final test uses rows < 3000
        pairs = {k: [(r["id"], r["canon"], r["alts"][k]) for r in pool if k in r["alts"]][:n] for k in NEG_KINDS}  # fmt: skip
        nat = [r for r in read_jsonl(DATA / f"e6_nat_{model_key}_train.jsonl.gz") if is_dev(r["text"])]  # fmt: skip
        pairs["natural"] = [(r["id"], r["canon"], r["alt"]) for r in nat][: 2 * n]
        for kind, ps in pairs.items():
            for placement in PLACEMENTS:
                rows = []
                for rid, canon, alt in ps:
                    qid = random.Random(f"dev-{rid}-{placement}").choice(TRAIN_Q)
                    rows.append({"ids_pos": render(placement, qid, canon), "ids_neg": render(placement, qid, alt), "cand": list(answer_ids(qid))})  # fmt: skip
                out[f"{kind}/{placement}"] = rows
    else:
        qs = {k: v for k, v in e2_questions(model_key, wording).items() if not v["held_out"]}
        for name in ("nat_val", "nat_ident"):
            rows = []
            for r in read_jsonl(DATA / f"e2_eval_{slug}_{name}.jsonl")[: 2 * n]:
                q = qs[random.Random(f"dev-{r['id']}").choice(sorted(qs))]
                rows.append({"ids_pos": r["pos_ids"] + q["suffix_ids"], "ids_neg": r["neg_ids"] + q["suffix_ids"], "cand": [q["live_id"], q["replay_id"]]})  # fmt: skip
            out[name] = rows
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--task", default="canon", choices=["canon", "e2", "mix"], help="mix = canon pairs and E2 conversation pairs in one batch")  # fmt: skip
    ap.add_argument("--p-e2", type=float, default=0.5, help="mix: share of pairs that are E2 conversation pairs")  # fmt: skip
    ap.add_argument("--keep-optimizer", action="store_true", help="with --init-from: also restore the Adam state")  # fmt: skip
    ap.add_argument("--negs", default="random,shift,likely", help="canon: negative kinds to train on (also: mlikely, natural)")  # fmt: skip
    ap.add_argument("--n", type=int, default=0, help="number of distinct training strings / pairs (0 = all)")  # fmt: skip
    ap.add_argument("--e2-set", default="nat", help="e2 task: data/e2_train_<model>_<set>.jsonl")
    ap.add_argument("--e2-wording", default="e2", choices=["e2", "canon"], help="e2 task: E2's live/replay wordings, or the canonicality wordings asked about every reply")  # fmt: skip
    ap.add_argument("--p-fill", type=float, default=0.25, help="canon: share of examples with filler between string and question")  # fmt: skip
    ap.add_argument("--placements", default="user,asst")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64, help="pairs per step (2 sequences each)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--save-at", default="")
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--const-lr", action="store_true")
    ap.add_argument("--init-from", default="", help="checkpoints.json name to continue from")
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--desc", default="")
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    rng = random.Random(f"e6-train-{a.seed}")
    negs, placements = a.negs.split(","), a.placements.split(",")
    save_at = {int(s) for s in a.save_at.split(",") if s} | {a.steps}

    # ---- training rows: (row id, {kind: (pos ids-without-frame, neg ids-without-frame)})
    e2_rows: list = []
    if a.task in ("canon", "mix"):
        pool = read_jsonl(DATA / "e6_pool_train.jsonl.gz")
        rows = [(r["id"], r["canon"], {k: r["alts"][k] for k in negs if k in r["alts"]}) for r in pool]  # fmt: skip
        rows = [r for r in rows if r[2]]
        if "mlikely" in negs:  # scored for a subset of train strings: drawn for 25% of pairs
            extra_rows = [(r["id"], r["canon"], {"mlikely": r["alt"]}) for r in read_jsonl(DATA / f"e6_mlikely_{a.model}_train.jsonl.gz")]  # fmt: skip
        if "natural" in negs:
            nat = [r for r in read_jsonl(DATA / f"e6_nat_{a.model}_train.jsonl.gz") if not is_dev(r["text"])]  # fmt: skip
            nat_rows = [(r["id"], r["canon"], {"natural": r["alt"]}) for r in nat]
            rows = nat_rows if negs == ["natural"] else rows
            extra_rows = nat_rows  # natural train spans: drawn for 25% of pairs
        dataset = "data/e6_pool_train.jsonl.gz" + (f" + data/e6_nat_{a.model}_train.jsonl.gz" if "natural" in negs else "")  # fmt: skip
    if a.task in ("e2", "mix"):
        e2_path = f"data/e2_train_{slug}_{a.e2_set}.jsonl"
        e2 = read_jsonl(ROOT / e2_path)
        random.Random("e2-train-order").shuffle(e2)  # same fixed order as E2: subsets are prefixes
        e2_rows = [(r["id"], r["pos_ids"], {"e2": r["neg_ids"]}) for r in e2]
        qs = {k: v for k, v in e2_questions(a.model, a.e2_wording).items() if not v["held_out"]}
        dataset = e2_path if a.task == "e2" else f"{dataset} + {e2_path}"
        if a.task == "e2":
            rows, e2_rows = e2_rows, []
    if a.n:
        rows = rows[: a.n]
    fixed = random.Random(f"e6-shuffle-{a.seed}")
    coin: dict = {}

    def label(rid, kind, side):  # True = the "pos" answer (canonical / live)
        if not a.shuffle_labels:
            return side == "pos"
        return coin.setdefault((rid, kind, side), fixed.random() < 0.5)

    out_path = RES / "train" / f"{a.name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = out_path.open("w")

    def say(**rec):
        out.write(json.dumps({"ts": time.strftime("%H:%M:%S"), **rec}) + "\n")
        out.flush()
        if rec.get("event") != "step" or rec["step"] % 10 == 0 or rec["step"] <= 3:
            print(json.dumps({k: v for k, v in rec.items() if k not in ("batch", "lps")}), flush=True)  # fmt: skip

    service = tinker.ServiceClient(api_key=dotenv_values(ENV_PATH)["TINKER_API_KEY"])
    meta = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "subproject": "e6", "name": a.name, "kill": KILL}  # fmt: skip
    if a.init_from:
        make = service.create_training_client_from_state_with_optimizer if a.keep_optimizer else service.create_training_client_from_state  # fmt: skip
        tc = await make(ckpt(a.init_from)["state_path"], user_metadata=meta)
    else:
        tc = await service.create_lora_training_client(base_model=model, rank=a.rank, seed=a.seed, user_metadata=meta)  # fmt: skip
    say(event="start", args=vars(a), n_rows=len(rows), dataset=dataset, save_at=sorted(save_at))
    set_concurrency(128)
    if a.task == "mix":
        dev = {**dev_sets(a.model, "canon", a.n_dev // 2), **dev_sets(a.model, "e2", a.n_dev, a.e2_wording)}  # fmt: skip
    else:
        dev = dev_sets(a.model, a.task, a.n_dev, a.e2_wording)
    queue: list = []
    e2_queue: list = []

    def batch_for():
        data, log = [], []
        for _ in range(a.batch):
            conv = a.task == "e2" or (a.task == "mix" and rng.random() < a.p_e2)
            if a.task == "mix" and conv:
                if not e2_queue:
                    e2_queue.extend(rng.sample(e2_rows, len(e2_rows)))
                rid, pos, alts = e2_queue.pop()
            elif not conv and ("natural" in negs or "mlikely" in negs) and negs != ["natural"] and rng.random() < 0.25:  # fmt: skip
                rid, pos, alts = rng.choice(extra_rows)
            else:
                if not queue:
                    queue.extend(rng.sample(rows, len(rows)))
                rid, pos, alts = queue.pop()
            kind = rng.choice(sorted(alts))
            if not conv:
                qid, placement = rng.choice(TRAIN_Q), rng.choice(placements)
                n_fill, fs = (rng.randrange(1, 5), rng.randrange(20)) if rng.random() < a.p_fill else (0, 0)  # fmt: skip
                sides = {"pos": render(placement, qid, pos, n_fill, fs), "neg": render(placement, qid, alts[kind], n_fill, fs)}  # fmt: skip
                cand = answer_ids(qid)
            else:
                qid, placement, n_fill = rng.choice(sorted(qs)), "conv", 0
                sides = {"pos": pos + qs[qid]["suffix_ids"], "neg": alts[kind] + qs[qid]["suffix_ids"]}  # fmt: skip
                cand = (qs[qid]["live_id"], qs[qid]["replay_id"])
            for side, ids in sides.items():
                lab = label(rid, kind, side)
                data.append(
                    types.Datum(
                        model_input=types.ModelInput.from_ints(ids),
                        loss_fn_inputs={
                            "target_tokens": [*ids[1:], cand[0] if lab else cand[1]],
                            "weights": [0.0] * (len(ids) - 1) + [1.0],
                        },
                    )
                )
                log.append([rid, kind, placement, qid, n_fill, side, int(lab)])
        return data, log

    paths, states, t0, pending, dev_tasks = {}, {}, time.time(), [], []

    async def finish(step, log, fb, opt):
        res = await fb
        await opt
        lps = [round(float(np.asarray(o["logprobs"].data)[-1]), 4) for o in res.loss_fn_outputs]
        say(event="step", step=step, loss=-float(np.mean(lps)), acc=float(np.mean(np.exp(lps) > 0.5)), sec=round(time.time() - t0, 1), lps=lps, batch=log)  # fmt: skip

    async def run_dev(step, path):
        try:
            client = await service.create_sampling_client(model_path=path)

            async def one(r):
                lp, ln = await asyncio.gather(next_token_logprobs(client, r["ids_pos"], r["cand"]), next_token_logprobs(client, r["ids_neg"], r["cand"]))  # fmt: skip
                return lp[0] - lp[1], ln[0] - ln[1]  # margin towards the "pos" answer

            res = {}
            for name, rs in dev.items():
                sc = await asyncio.gather(*(one(r) for r in rs))
                sp, sn = np.array([x[0] for x in sc]), np.array([x[1] for x in sc])
                pa, na = (
                    (sp > 0) + 0.5 * (sp == 0),
                    (sn < 0) + 0.5 * (sn == 0),
                )  # exact ties (bf16) count half
                res[name] = {"n": len(rs), "acc": float((pa.mean() + na.mean()) / 2), "pos_acc": float(pa.mean()), "neg_acc": float(na.mean()), "paired": float((sp > sn).mean() + 0.5 * (sp == sn).mean()), "ties": float(((sp == 0).mean() + (sn == 0).mean()) / 2)}  # fmt: skip
            say(event="dev", step=step, res=res)
        except Exception as e:  # noqa: BLE001 (dev scoring must never kill a training run)
            say(event="dev_error", step=step, error=f"{type(e).__name__}: {str(e)[:200]}")

    for step in range(1, a.steps + 1):
        data, log = batch_for()
        lr = a.lr * (1 if a.const_lr else 1 - 0.9 * (step - 1) / max(1, a.steps - 1))
        fb = tc.forward_backward(data, "cross_entropy")
        opt = tc.optim_step(types.AdamParams(learning_rate=lr))
        pending.append(finish(step, log, fb, opt))
        if len(pending) >= 4 or step in save_at:
            for p in pending:
                await p
            pending = []
        if step in save_at:
            label_ = f"{a.name}-step{step}".replace("_", "-")
            nm = f"split-tokens_individual_sub-e6_{label_}_kill-{KILL}"
            r = await tc.save_weights_for_sampler(name=nm, ttl_seconds=TTL_DAYS * 86400)
            st = await tc.save_state(name=nm, ttl_seconds=TTL_DAYS * 86400)
            paths[step], states[step] = r.path, st.path
            say(event="saved", step=step, path=r.path, state_path=st.path)
            dev_tasks.append(asyncio.create_task(run_dev(step, r.path)))
    external = None
    try:  # exportable copy of the final adapter
        ext = await tc.save_weights_external(f"split-tokens_individual_sub-e6_{a.name.replace('_', '-')}_kill-{KILL}", ttl_seconds=TTL_DAYS * 86400)  # fmt: skip
        external = ext.path
    except Exception as e:  # noqa: BLE001
        external = f"FAILED {type(e).__name__}: {str(e)[:200]}"
    await asyncio.gather(*dev_tasks)
    desc = a.desc or f"E6 {a.task} LoRA{', SHUFFLED labels' if a.shuffle_labels else ''}: negatives {a.negs}, {len(rows)} training strings/pairs, seed {a.seed}"  # fmt: skip
    for step, path in paths.items():
        append_checkpoint(
            {
                "name": a.name if step == a.steps else f"{a.name}@{step}",
                "tinker_path": path,
                "state_path": states[step],
                "external_path": external if step == a.steps else None,
                "init_from": a.init_from or None,
                "base_model": model,
                "dataset_path": dataset,
                "description": desc
                + ("" if step == a.steps else f" (intermediate, step {step}/{a.steps})"),
                "results_path": "results/e6_canonicality/eval/",
                "train_log": str(out_path.relative_to(ROOT)),
                "experiment": "e6_canonicality",
                "hparams": {
                    "lora_rank": a.rank,
                    "lr": a.lr,
                    "batch_pairs": a.batch,
                    "steps": step,
                    "n_rows": len(rows),
                    "const_lr": a.const_lr,
                    "seed": a.seed,
                    "shuffle_labels": a.shuffle_labels,
                    "task": a.task,
                    "negs": a.negs,
                    "p_fill": a.p_fill,
                    "placements": a.placements,
                    "loss": "cross-entropy on the answer token only",
                },
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "ttl_days": TTL_DAYS,
                "owner": "e6 agent",
            }
        )
    say(event="done", paths=paths, external=external, sec=round(time.time() - t0, 1))


if __name__ == "__main__":
    asyncio.run(main())
