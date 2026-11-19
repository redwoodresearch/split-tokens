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

from splittok.core import ENV_PATH, IM_END, IM_START, PREFIX_NOTHINK, _encode

AUX_QUOTE = "Which piece of text in your replies above was written with unusual token boundaries, not the way re-encoding the text would split it? Quote just that piece, or answer None."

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
    ap.add_argument("--aux-quote", type=float, default=0.0, help="share of pairs used for the auxiliary 'quote the unusually segmented text' task")  # fmt: skip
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
        print(json.dumps({k: v for k, v in rec.items() if k not in ("batch", "lp")}), flush=True)

    service = tinker.ServiceClient(api_key=dotenv_values(ENV_PATH)["TINKER_API_KEY"])
    meta = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "subproject": "e2", "name": a.name, "kill": KILL}  # fmt: skip
    if a.init_from:  # continue from another run's saved weights (optimizer state is reset)
        runs = json.loads((ROOT / "checkpoints.json").read_text())
        known = [r["state_path"] for r in runs if r.get("name") == a.init_from]
        run, _, at = a.init_from.partition("@")  # a run still in flight: read its training log
        log_path = RES / "train" / f"{run}.jsonl"
        saved = [json.loads(x) for x in log_path.read_text().splitlines() if '"saved"' in x] if log_path.exists() else []  # fmt: skip
        state = known[-1] if known else next(r["state_path"] for r in saved if not at or r["step"] == int(at))  # fmt: skip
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

    aux_suffix = _encode(model, f"{IM_START}user\n{AUX_QUOTE}{IM_END}\n{IM_START}assistant\n{PREFIX_NOTHINK}")  # fmt: skip
    q0 = next(iter(qs.values()))  # the same construction must reproduce a stored question suffix
    assert q0["suffix_ids"] == _encode(model, f"{IM_START}user\n{q0['text']}{IM_END}\n{IM_START}assistant\n{PREFIX_NOTHINK}")  # fmt: skip

    def batch_for(step: int):
        data, log, n_target = [], [], []
        for _ in range(a.batch):
            k = rng.randrange(len(sets))
            if not queues[k]:
                queues[k] = rng.sample(sets[k], len(sets[k]))
            r = queues[k].pop()
            quote = "".join(r.get("meta", {}).get("spans", [[[""]]])[0][0]).strip()
            aux = bool(quote) and rng.random() < a.aux_quote
            qid = "aux_quote" if aux else rng.choice(list(qs))
            for side in ("pos", "neg"):
                live = shuffled[r["id"], side] if a.shuffle_labels else side == "pos"
                if aux:  # denser supervision: name the unusually segmented text (or "None")
                    ids = r[f"{side}_ids"] + aux_suffix
                    target = _encode(model, (quote if live else "None") + IM_END)
                else:
                    ids = r[f"{side}_ids"] + qs[qid]["suffix_ids"]
                    target = [qs[qid]["live_id"] if live else qs[qid]["replay_id"]]
                full = ids + target
                data.append(
                    types.Datum(
                        model_input=types.ModelInput.from_ints(full[:-1]),
                        loss_fn_inputs={
                            "target_tokens": full[1:],
                            "weights": [0.0] * (len(ids) - 1) + [1.0] * len(target),
                        },
                    )
                )
                log.append([r["id"], qid, side, "live" if live else "replay", r.get("set", "")])
                n_target.append(len(target))
        return data, log, n_target

    queues = [[] for _ in sets]
    paths, states, t0, pending = {}, {}, time.time(), []

    async def finish(step, log, n_target, fb, opt):
        res = await fb
        await opt
        # per example: mean log-probability of its target tokens (the last n positions)
        lps = [float(np.mean(np.asarray(o["logprobs"].data)[-n:])) for o, n in zip(res.loss_fn_outputs, n_target)]  # fmt: skip
        det = [x for x, row in zip(lps, log) if row[1] != "aux_quote"] or [float("nan")]
        aux = [x for x, row in zip(lps, log) if row[1] == "aux_quote"]
        say(event="step", step=step, loss=-float(np.mean(det)), acc=float(np.mean(np.exp(det) > 0.5)), aux_loss=-float(np.mean(aux)) if aux else None, sec=round(time.time() - t0, 1), batch=log, lp=[round(x, 4) for x in lps])  # fmt: skip

    for step in range(1, steps + 1):
        data, log, n_target = batch_for(step)
        lr = a.lr * (
            1 if a.const_lr else 1 - 0.9 * (step - 1) / max(1, steps - 1)
        )  # linear decay to 10%
        fb = tc.forward_backward(data, "cross_entropy")
        opt = tc.optim_step(types.AdamParams(learning_rate=lr))
        pending.append(finish(step, log, n_target, fb, opt))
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
                    "aux_quote": a.aux_quote,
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
