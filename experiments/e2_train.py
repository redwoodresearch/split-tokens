"""E2: train one LoRA replay detector on Tinker.

Each training row is a pair (pos_ids labelled "live", neg_ids labelled "replay"; same string).
Per step a batch of pairs is drawn, each pair gets one random TRAINING question wording, and
both sides go into the batch with opposite answers. Loss: cross-entropy on the single answer
token only. `--shuffle-labels` gives every (pair, side) a fixed random label instead (control).

    uv run experiments/e2_train.py --name q36_nat_all_s0 --model q36 \
        --train-set data/e2_train_Qwen3.6-35B-A3B_nat.jsonl --n 0 --seed 0
-> results/e2_detector/train/<name>.jsonl (every step: pair ids, wordings, labels, loss),
   an entry in checkpoints.json, sampler weights tinker://... (also at --save-at steps).
"""

import argparse
import asyncio
import json
import random
import time

import numpy as np
import tinker
from dotenv import dotenv_values
from e2_common import DATA, MODELS, RES, ROOT, append_checkpoint, read_jsonl
from tinker import types

from splittok.core import ENV_PATH

TTL_DAYS = 30
KILL = time.strftime("%Y-%m-%d", time.localtime(time.time() + TTL_DAYS * 86400))


def n_steps(n_pairs: int, batch: int) -> int:
    """Pairs seen = 3 epochs, but at least 3000 and at most 30 epochs."""
    return max(1, round(min(30 * n_pairs, max(3000, 3 * n_pairs)) / batch))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--train-set", required=True)
    ap.add_argument("--n", type=int, default=0, help="number of training pairs (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32, help="pairs per step (2 sequences each)")
    ap.add_argument("--steps", type=int, default=0, help="0 = n_steps(n pairs)")
    ap.add_argument("--save-at", default="", help="comma-separated extra steps to save weights at")
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--const-lr", action="store_true", help="no learning-rate decay")
    ap.add_argument("--init-from", default="", help="checkpoints.json name to continue from")
    ap.add_argument("--desc", default="")
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    qs = {k: v for k, v in json.loads((DATA / f"e2_questions_{slug}.json").read_text()).items() if not v["held_out"]}  # fmt: skip
    sets = []  # several comma-separated sets = an equal-weight mixture; --n cuts the first one
    for k, path in enumerate(a.train_set.split(",")):
        rs = read_jsonl(ROOT / path)
        random.Random("e2-train-order").shuffle(rs)  # fixed order: smaller sets are prefixes
        sets.append(rs[: a.n] if a.n and k == 0 else rs)
    rows = [r for rs in sets for r in rs]
    steps = a.steps or n_steps(len(sets[0]), a.batch)
    save_at = {int(s) for s in a.save_at.split(",") if s}
    rng = random.Random(f"e2-train-{a.seed}")
    fixed = random.Random(f"e2-shuffle-{a.seed}")
    shuffled = {(r["id"], side): fixed.random() < 0.5 for r in rows for side in ("pos", "neg")}

    out_path = RES / "train" / f"{a.name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = out_path.open("w")

    def say(**rec):
        out.write(json.dumps({"ts": time.strftime("%H:%M:%S"), **rec}) + "\n")
        out.flush()
        print(json.dumps({k: v for k, v in rec.items() if k != "batch"}), flush=True)

    service = tinker.ServiceClient(api_key=dotenv_values(ENV_PATH)["TINKER_API_KEY"])
    meta = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "subproject": "e2", "name": a.name, "kill": KILL}  # fmt: skip
    if a.init_from:  # continue from another run's saved weights (optimizer state is reset)
        runs = json.loads((ROOT / "checkpoints.json").read_text())
        state = [r for r in runs if r.get("name") == a.init_from][-1]["state_path"]
        tc = await service.create_training_client_from_state(state, user_metadata=meta)
    else:
        tc = await service.create_lora_training_client(base_model=model, rank=a.rank, seed=a.seed, user_metadata=meta)  # fmt: skip
    say(
        event="start",
        args=vars(a),
        n_pairs=[len(rs) for rs in sets],
        steps=steps,
        questions=list(qs),
    )

    def batch_for(step: int):
        data, log = [], []
        for _ in range(a.batch):
            k = rng.randrange(len(sets))
            if not queues[k]:
                queues[k] = rng.sample(sets[k], len(sets[k]))
            r = queues[k].pop()
            qid = rng.choice(list(qs))
            q = qs[qid]
            for side in ("pos", "neg"):
                live = shuffled[r["id"], side] if a.shuffle_labels else side == "pos"
                ids = r[f"{side}_ids"] + q["suffix_ids"]
                target = q["live_id"] if live else q["replay_id"]
                data.append(
                    types.Datum(
                        model_input=types.ModelInput.from_ints(ids),
                        loss_fn_inputs={
                            "target_tokens": ids[1:] + [target],
                            "weights": [0.0] * (len(ids) - 1) + [1.0],
                        },
                    )
                )
                log.append([r["id"], qid, side, "live" if live else "replay", r.get("set", "")])
        return data, log

    queues = [[] for _ in sets]
    paths, states, t0, pending = {}, {}, time.time(), []

    async def finish(step, log, fb, opt):
        res = await fb
        await opt
        lps = [float(np.asarray(o["logprobs"].data)[-1]) for o in res.loss_fn_outputs]
        say(event="step", step=step, loss=-float(np.mean(lps)), acc=float(np.mean(np.exp(lps) > 0.5)), sec=round(time.time() - t0, 1), batch=log)  # fmt: skip

    for step in range(1, steps + 1):
        data, log = batch_for(step)
        lr = a.lr * (
            1 if a.const_lr else 1 - 0.9 * (step - 1) / max(1, steps - 1)
        )  # linear decay to 10%
        fb = tc.forward_backward(data, "cross_entropy")
        opt = tc.optim_step(types.AdamParams(learning_rate=lr))
        pending.append(finish(step, log, fb, opt))
        if len(pending) >= 4 or step in save_at or step == steps:  # keep a few steps in flight
            for p in pending:
                await p
            pending = []
        if step in save_at or step == steps:
            # Redwood resource naming: {project}_{owner}_sub-{subproject}_{label}_kill-{date}
            label = f"{a.name}-step{step}".replace("_", "-")
            r = await tc.save_weights_for_sampler(name=f"split-tokens_individual_sub-e2_{label}_kill-{KILL}", ttl_seconds=TTL_DAYS * 86400)  # fmt: skip
            st = await tc.save_state(name=f"split-tokens_individual_sub-e2_{label}_kill-{KILL}", ttl_seconds=TTL_DAYS * 86400)  # fmt: skip
            paths[step], states[step] = r.path, st.path
            say(event="saved", step=step, path=r.path, state_path=st.path)
    desc = a.desc or f"E2 replay detector, {'SHUFFLED labels, ' if a.shuffle_labels else ''}{[len(rs) for rs in sets]} pairs from {a.train_set}, seed {a.seed}"  # fmt: skip
    for step, path in paths.items():
        append_checkpoint(
            {
                "name": a.name if step == steps else f"{a.name}@{step}",
                "tinker_path": path,
                "state_path": states[step],
                "init_from": a.init_from or None,
                "base_model": model,
                "dataset_path": a.train_set,
                "description": desc
                + ("" if step == steps else f" (intermediate, step {step}/{steps})"),
                "results_path": f"results/e2_detector/eval/{a.name if step == steps else f'{a.name}@{step}'}/",
                "train_log": str(out_path.relative_to(ROOT)),
                "experiment": "e2_detector",
                "hparams": {
                    "lora_rank": a.rank,
                    "lr": a.lr,
                    "batch_pairs": a.batch,
                    "steps": step,
                    "n_pairs": [len(rs) for rs in sets],
                    "const_lr": a.const_lr,
                    "seed": a.seed,
                    "shuffle_labels": a.shuffle_labels,
                    "loss": "cross-entropy on the answer token only",
                },
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "ttl_days": TTL_DAYS,
                "owner": "e2 agent",
            }
        )
    say(event="done", paths=paths, sec=round(time.time() - t0, 1))


if __name__ == "__main__":
    asyncio.run(main())
