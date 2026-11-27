"""E19: second training seeds of E3's mark adapters, to tell training-set size from seed.

    uv run experiments/e19_train.py <n> <seed>      # e.g. 100 1

Same recipe and the same training conversations as E3's `arm1w_space_n<N>` (the first N
conversations of data/e3_arm1w_space_Qwen3.6-35B-A3B.jsonl, re-weighted loss, rank 32, learning
rate 4e-4 with linear decay, the same number of steps and batch size); only the seed differs (LoRA
initialisation and the order of the examples; E3 used seed 0). Appends `e19_mark_n<N>_s<seed>` to
checkpoints.json (sampler path, state path, kill date 30 days out). Skips a run that is already there.
Approved by the lead on 2026-11-26: five runs (100 x seeds 1 and 2; 300, 1,000, 3,000 x seed 1); on
2026-11-27: seven more, so that every size has three seeds (10 and 30 x seeds 1 and 2; 300, 1,000,
3,000 x seed 2).
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import deque

import e3_arm1
import numpy as np
from e3_lib import add_checkpoint, datum
from e19_lib import M35, RES, ROOT, Log, core

KILL = "2026-12-26"
STEPS_BS = {
    10: (60, 8),
    30: (60, 16),
    100: (125, 16),
    300: (188, 16),
    1000: (188, 32),
    3000: (188, 96),
}  # as E3 (checkpoints.json)


async def main(n: int, seed: int):
    from tinker import types

    label = f"e19_mark_n{n}_s{seed}"
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    if any(e.get("label") == label for e in (cur["checkpoints"] if isinstance(cur, dict) else cur)):
        print(label, "exists")
        return
    e3_arm1.ARM = "arm1w"
    seqs = e3_arm1.load_train("space", n, "main", M35)
    steps, bs = STEPS_BS[n]
    log = Log(RES / "logs" / f"train_{label}.log")
    name = f"split-tokens_individual_sub-e19_mark-n{n}-s{seed}_kill-{KILL}"
    tc = await core._service_client().create_lora_training_client_async(
        base_model=M35, rank=32, seed=seed,
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL},
    )  # fmt: skip
    rng, order = random.Random(seed), []
    while len(order) < steps * bs:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    log(f"{label}: {len(seqs)} sequences, {steps} steps of {bs}")
    pending, losses, t0 = deque(), [], time.time()

    async def finish():
        step, nw, fb, op = pending.popleft()
        r = await fb
        await op
        losses.append(r.metrics["loss:sum"] / max(nw, 1))
        if step % 20 == 0 or step == steps - 1:
            log(f"{label}: step {step}/{steps} loss {losses[-1]:.4f} t {time.time() - t0:.0f}s")

    for step in range(steps):
        batch = [seqs[i] for i in order[step * bs : (step + 1) * bs]]
        nw = sum(sum(s["weights"][1:]) for s in batch)
        fb = await tc.forward_backward_async([datum(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=4e-4 * (1 - step / steps)))
        pending.append((step, nw, fb, op))
        if len(pending) > 3:
            await finish()
    while pending:
        await finish()
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "-state"))
    add_checkpoint({
        "label": label, "tinker_path": saved.path, "state_path": state.path, "base_model": M35,
        "dataset_path": f"data/e3_arm1w_space_Qwen3.6-35B-A3B.jsonl (first {n} conversations, variant main)",
        "description": f"E19 further training seed of E3's mark adapter arm1w_space_n{n}: same data, steps, batch size and loss weights (text 0.1, mark pieces 2, answer 5), seed {seed} instead of 0 (LoRA initialisation and example order).",
        "recipe": "rank-32 LoRA, Adam, learning rate 4e-4 with linear decay, cross-entropy with per-token weights, as experiments/e3_lib.py train()",
        "results_path": f"results/e19_scaling/ (arm n{n}s{seed})", "owner": "e19 agent", "n_sequences": len(seqs), "steps": steps,
        "batch_size": bs, "lr": 4e-4, "rank": 32, "seed": seed, "final_loss_mean_last10": float(np.mean(losses[-10:])),
        "train_log": f"results/e19_scaling/logs/train_{label}.log", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kill_date": KILL,
        "n_training_tokens": int(sum(len(seqs[i]["ids"]) for i in order[: steps * bs])),
    })  # fmt: skip
    log(f"{label}: saved {saved.path}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main(int(sys.argv[1]), int(sys.argv[2])))
