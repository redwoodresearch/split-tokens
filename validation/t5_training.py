"""Test 5 (failure D): do Tinker LoRA training and LoRA sampling honour token ids end to end?

Task whose label depends ONLY on tokenization: the same chat prompt is rendered canonically
(target token "A") and with random token splits (target "B"). Decoded strings are identical, so a
server that canonicalized ids anywhere (training inputs or sampling prompts) cannot beat 50%.
Control run: identical inputs, labels are coin flips unrelated to tokenization -> held-out
accuracy must stay at chance.

Also, before any optimizer step, the training-side forward pass is compared token by token with
the base model's sampling-side prompt logprobs on the same ids (a fresh LoRA is a no-op).
"""

import asyncio
import json
import random

import numpy as np
import prompts
from tinker import types
from tk import OUT, ROOT, Log, sample, service

MODEL = "Qwen/Qwen3.6-35B-A3B"
A, B = 32, 33  # token ids of "A" and "B"
N_TRAIN, N_TEST, BATCH, STEPS, LR, RANK = 300, 100, 32, 40, 3e-4, 32
KILL = "kill-2026-11-25"
TTL = 7 * 86400
META = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-11-25"}


def multisplit(tok, body, rng):
    """Split each splittable token with probability 0.5 (at least one)."""
    while True:
        out = []
        for t in body:
            p = prompts.pieces(tok, t)
            out += list(rng.choice(p)) if p and rng.random() < 0.5 else [t]
        if out != body:
            return out


def dataset(tok):
    rng = random.Random(21)
    rows = []
    for i, text in enumerate(prompts.strings(N_TRAIN + N_TEST + 100, seed=21)):
        r = prompts.render(tok, text, seed=21)
        if r is None:
            continue
        lo, hi = r["span"]
        r["multi"] = r["canon"][:lo] + multisplit(tok, r["canon"][lo:hi], rng) + r["canon"][hi:]
        assert tok.decode(r["multi"]) == tok.decode(r["canon"])
        r.update(
            sid=i,
            split="train" if len(rows) < N_TRAIN else "test",
            coin={v: rng.choice([A, B]) for v in ("canon", "multi", "split1", "char")},
        )
        rows.append(r)
        if len(rows) == N_TRAIN + N_TEST:
            break
    return rows


def label(row, variant, run):
    return row["coin"][variant] if run == "random" else (A if variant == "canon" else B)


def datum(ids, lab, all_positions=False):
    full = ids + [lab]
    w = [1.0] * (len(full) - 1) if all_positions else [0.0] * (len(full) - 2) + [1.0]
    return types.Datum(
        model_input=types.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={"target_tokens": full[1:], "weights": w},
    )


async def evaluate(client, rows, run, who, log, sem):
    async def one(row, variant):
        r = await sample(
            client, row[variant], max_tokens=1, temperature=0.0, topk_sample=20, sem=sem
        )
        top = dict(r["seqs"][0]["topk"][0])
        lab = label(row, variant, run)
        rec = {
            "test": "eval",
            "run": run,
            "sampler": who,
            "sid": row["sid"],
            "split": row["split"],
            "variant": variant,
            "label": lab,
            "pred": r["seqs"][0]["tokens"][0],
            "lp_A": top.get(A),
            "lp_B": top.get(B),
            **r,
        }
        rec["correct"] = rec["pred"] == lab
        log.write(rec)
        return rec

    jobs = [
        one(r, v)
        for r in rows
        for v in ("canon", "multi", "split1", "char")
        if r["split"] == "test" or v in ("canon", "multi")
    ]
    recs = await asyncio.gather(*jobs)
    acc = {}
    for split in ("train", "test"):
        for v in ("canon", "multi", "split1", "char"):
            x = [r["correct"] for r in recs if r["split"] == split and r["variant"] == v]
            if x:
                acc[f"{split}/{v}"] = [int(sum(x)), len(x)]
    log.say(f"[{run}] eval via {who}: {acc}")
    return acc


async def train(run, svc, base, rows, log, sem):
    tc = await svc.create_lora_training_client(
        base_model=MODEL, rank=RANK, seed=0, user_metadata={**META, "run": run}
    )
    train_ex = [(r, v) for r in rows if r["split"] == "train" for v in ("canon", "multi")]
    random.Random(run).shuffle(train_ex)

    if run == "tokdep":  # training-side forward vs sampling-side logprobs, before any update
        chk = [(r, v) for r in rows[:32] for v in ("canon", "multi")]
        fo = await tc.forward(
            [datum(r[v], label(r, v, run), True) for r, v in chk], "cross_entropy"
        )
        log.say(
            f"[{run}] forward output keys: {list(fo.loss_fn_outputs[0])} type "
            f"{fo.loss_fn_output_type} metrics {fo.metrics}"
        )
        smp = await asyncio.gather(
            *[
                sample(base, r[v] + [label(r, v, run)], max_tokens=1, prompt_logprobs=True, sem=sem)
                for r, v in chk
            ]
        )
        for (r, v), o, s in zip(chk, fo.loss_fn_outputs, smp, strict=True):
            log.write(
                {
                    "test": "train_forward_vs_sampler",
                    "sid": r["sid"],
                    "variant": v,
                    "ids": s["prompt_ids"],
                    "train_forward_logprobs": o["logprobs"].tolist(),
                    "sampler_prompt_logprobs": s["prompt_logprobs"],
                }
            )

    for step in range(STEPS):
        batch = [train_ex[(step * BATCH + k) % len(train_ex)] for k in range(BATCH)]
        fb = tc.forward_backward([datum(r[v], label(r, v, run)) for r, v in batch], "cross_entropy")
        op = tc.optim_step(types.AdamParams(learning_rate=LR))
        fb = await fb
        await op
        lps = [o["logprobs"].tolist()[-1] for o in fb.loss_fn_outputs]
        log.write(
            {
                "test": "train_step",
                "run": run,
                "step": step,
                "loss": -float(np.mean(lps)),
                "label_logprobs": lps,
                "metrics": fb.metrics,
                "batch": [[r["sid"], v, label(r, v, run)] for r, v in batch],
            }
        )
        if step % 5 == 0 or step == STEPS - 1:
            log.say(f"[{run}] step {step} loss {-np.mean(lps):.4f}")

    name = f"split-tokens_individual_validation-{run}_{KILL}"
    sampler = await tc.save_weights_for_sampler(name, ttl_seconds=TTL, user_metadata=META)
    state = await tc.save_state(name, ttl_seconds=TTL, user_metadata=META)
    paths = {"sampler_path": sampler.path, "state_path": state.path}
    try:
        ext = await tc.save_weights_external(name, ttl_seconds=TTL)
        paths["external_path"] = ext.path
    except Exception as ex:  # noqa: BLE001 (export is optional; record why it failed)
        paths["external_error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
    log.say(f"[{run}] saved {paths}")
    lora = await svc.create_sampling_client(model_path=sampler.path)
    acc = {
        "lora": await evaluate(lora, rows, run, "lora", log, sem),
        "base": await evaluate(base, rows, run, "base", log, sem),
    }
    log.write({"test": "result", "run": run, **paths, "accuracy": acc})
    return {"run": run, **paths, "accuracy": acc}


async def main():
    log = Log("t5_training")
    svc = service()
    base = await svc.create_sampling_client(base_model=MODEL)
    tok = base.get_tokenizer()
    assert tok.encode("A") == [A] and tok.encode("B") == [B]
    rows = dataset(tok)
    ds_path = OUT / "t5_dataset.jsonl"
    with ds_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    log.say(f"dataset: {len(rows)} strings -> {ds_path}")
    sem = asyncio.Semaphore(100)
    results = await asyncio.gather(
        *[train(run, svc, base, rows, log, sem) for run in ("tokdep", "random")]
    )
    ck_path = ROOT / "checkpoints.json"
    ck = json.loads(ck_path.read_text()) if ck_path.exists() else []
    desc = {
        "tokdep": "Validation LoRA: label is A for canonical tokenization and B for randomly "
        "split tokenization of the same string (tests that Tinker training and "
        "sampling honour token ids).",
        "random": "Validation control LoRA: same inputs as validation-tokdep but labels are "
        "coin flips unrelated to tokenization (must stay at chance on held-out).",
    }
    for r in results:
        ck.append(
            {
                "tinker_path": r["sampler_path"],
                "state_path": r["state_path"],
                "external_path": r.get("external_path"),
                "base_model": MODEL,
                "dataset_path": "results/validation/t5_dataset.jsonl",
                "description": desc[r["run"]],
                "results_path": "results/validation/t5_training.jsonl",
                "lora_rank": RANK,
                "steps": STEPS,
                "batch_size": BATCH,
                "learning_rate": LR,
                "ttl_days": 7,
                "owner": "validation agent",
            }
        )
    ck_path.write_text(json.dumps(ck, indent=1) + "\n")
    log.say(f"done; checkpoints recorded in {ck_path}")


asyncio.run(main())
