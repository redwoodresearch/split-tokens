"""E24 on Modal: pretraining checkpoints scored with E21's fixed-text scorer plus a completion probe.

    modal deploy experiments/e24_modal.py       # scales to zero when idle; no endpoints
    uv run experiments/e24_run.py launch ...    # the driver (laptop: tokenizer + bookkeeping)
    modal app stop split-tokens_individual_sub-e24_pretrain_kill-2026-12-31

One container per checkpoint. E21's code is imported unchanged (`_load`, `_score`, the image): the
weights go to the container's own disk (never to a Volume) and only result arrays are written to
the results Volume under /out/<run>/<checkpoint key>/.

Task kinds
  score     E21's teacher-forced measure on canonical sequences (e21_modal._score, same settings).
  complete  for each item (document k, position i, a, b, c): one forward pass over x[:i] + [a].
            Row i-1 is the model before the word (canonical context), row i is the model after the
            non-canonical start a. Stored per item: log P(c | x[:i]), log P(a | x[:i]),
            log P(b | x[:i], a), the top-1 token and the entropy at both rows, the rank of c and
            of b, and the probability mass on the tokens that continue the true text at each row
            (`right_c`, `right_a`: lists of token ids computed on the laptop from the tokenizer).
"""

from __future__ import annotations

import os
import sys

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e21_modal as E

NAME = "split-tokens_individual_sub-e24_pretrain_kill-2026-12-31"
APP_NAME = VOLUME_NAME = NAME
app = modal.App(APP_NAME, tags=E.TAGS)
out_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = E.image.add_local_python_source("e21_modal")
COMMON = {
    "image": image,
    "volumes": {"/out": out_vol},
    "timeout": 3600,
    "single_use_containers": True,
}


def _complete(model, task, log):
    import time

    import numpy as np
    import torch

    dev = model.get_input_embeddings().weight.device
    seqs, items, bs = task["seqs"], task["items"], task.get("bs", 32)
    n = len(items)
    F = {k: np.zeros(n, np.float32) for k in ("lp_c", "lp_a", "lp_b", "mass_c", "mass_a", "ent_c", "ent_a")}  # fmt: skip
    Z = {k: np.zeros(n, np.int32) for k in ("top_c", "top_a", "rank_c", "rank_b")}
    order = sorted(range(n), key=lambda j: items[j][1])
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, n, bs):
            idx = order[s : s + bs]
            ids = torch.full((len(idx), items[idx[-1]][1] + 1), task["pad"], dtype=torch.long)
            for r, j in enumerate(idx):
                k, i, a = items[j][:3]
                ids[r, :i] = torch.tensor(seqs[k][:i])
                ids[r, i] = a  # right padding after it: causal attention, rows <= i never see it
            h = model.model(input_ids=ids.to(dev)).last_hidden_state
            iv = torch.tensor([items[j][1] for j in idx], device=dev)
            rr = torch.arange(len(idx), device=dev)
            for row, hh in (("c", h[rr, iv - 1]), ("a", h[rr, iv])):
                lsm = model.lm_head(hh).float().log_softmax(-1)
                ent = (-(lsm.exp() * lsm).nan_to_num(0.0).sum(-1)).cpu().numpy()
                top = lsm.argmax(-1).cpu().numpy()
                for r, j in enumerate(idx):
                    _, _, a, b, c = items[j]
                    tgt = c if row == "c" else b
                    F["lp_c" if row == "c" else "lp_b"][j] = float(lsm[r, tgt])
                    Z["rank_c" if row == "c" else "rank_b"][j] = int((lsm[r] > lsm[r, tgt]).sum())
                    right = task["right_c" if row == "c" else "right_a"][j]
                    F[f"mass_{row}"][j] = float(lsm[r, torch.tensor(right, device=dev)].exp().sum())
                    F[f"ent_{row}"][j], Z[f"top_{row}"][j] = ent[r], top[r]
                    if row == "c":
                        F["lp_a"][j] = float(lsm[r, a])
            if (s // bs) % 10 == 0 or s + bs >= n:
                log(f"  {task['name']}: {min(s + bs, n)}/{n} items, {time.time() - t0:.0f}s")
    return {**F, **Z, "items": np.array(items, dtype=np.int32), "seconds": np.array(time.time() - t0)}  # fmt: skip


def _work(job: dict) -> dict:
    import io
    import json
    import os
    import time

    import numpy as np
    import torch

    d = f"/out/{job['run']}/{job['key']}"
    os.makedirs(d, exist_ok=True)

    def log(*a):
        E._log(f"{d}/log.txt", *a)

    t0 = time.time()
    log("start", job["key"], job["repo"], job["revision"], [t["name"] for t in job["tasks"]])
    model, info = E._load(job, log)
    summary = {"info": info, "tasks": {}}
    big = ("seqs", "pids", "start", "items", "right_a", "right_c")
    for task in job["tasks"]:
        f = f"{d}/{task['name']}.npz"
        if os.path.exists(f) and not job.get("overwrite"):
            log("skip (exists)", task["name"])
            continue
        torch.cuda.reset_peak_memory_stats()
        res = E._score(model, info, task, log) if task["kind"] == "score" else _complete(model, task, log)  # fmt: skip
        buf = io.BytesIO()
        meta = {k: v for k, v in task.items() if k not in big}
        np.savez_compressed(buf, meta=np.array(json.dumps(meta)), pids=np.array(task["pids"]), **res)  # fmt: skip
        with open(f + ".tmp", "wb") as fh:
            fh.write(buf.getvalue())
        os.replace(f + ".tmp", f)
        summary["tasks"][task["name"]] = {"seconds": float(res["seconds"]), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}  # fmt: skip
        log("done", task["name"], summary["tasks"][task["name"]])
        out_vol.commit()
    summary["total_s"] = round(time.time() - t0)
    with open(f"{d}/info.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    out_vol.commit()
    log("finished", summary["total_s"], "s")
    return summary


# shared workspace: at most 9 A100-80GB at once (E21's ceiling), one H200 for the 32B checkpoint
@app.function(gpu="A100-80GB", memory=65536, max_containers=9, **COMMON)
def work_a100(job: dict) -> dict:
    return _work(job)


@app.function(gpu="H200", memory=131072, max_containers=1, **COMMON)
def work_h200(job: dict) -> dict:
    return _work(job)
