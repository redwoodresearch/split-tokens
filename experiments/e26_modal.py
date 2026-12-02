"""E26 on Modal: train k numbers of a rank-1 attention LoRA on one Olmo 3 7B checkpoint, then score.

    uv run modal deploy experiments/e26_modal.py     # scales to zero when idle; no endpoints
    uv run experiments/e26_run.py launch ...         # the driver (laptop: bookkeeping only)
    modal app stop split-tokens_individual_sub-e26_icft-olmo_kill-2026-12-31

Spec: notes/e26_design.md. The method is E14's (validation/modal_e14.py), moved to Olmo 3 7B:

  * a rank-1 LoRA with alpha = 1 on q_proj, k_proj, v_proj, o_proj of every layer (128 slots, each
    a row vector A of d_in numbers and a column vector B of d_out numbers; A ~ U(-1/sqrt(d_in),
    1/sqrt(d_in)) as in PEFT, B = 0; the update of a projection is B A). All of it is one flat
    vector `theta`; k of its numbers, chosen uniformly at random, are trained (only those k are
    handed to the optimizer; the rest of theta and the whole model are constants).
  * AdamW without weight decay, constant learning rate, no warmup, batch 16, gradient clipping at
    1.0, 540 steps, final state reported. One seed sets theta's initial values, the choice of the k
    numbers and the batch order.

One container = one checkpoint (downloaded to the container's own disk, loaded once in bf16) and a
list of jobs for it. Nothing here tokenizes: token ids in, numbers out. Every finished job is a
folder /work/runs/<run>/<job_id>/ on the Volume, committed at once; a job whose folder has a
job.json with status "done" is skipped, so any call can be repeated. Record format: see
experiments/e26_run.py (docstring) and the design note.

Objectives
  read     [bos] + (marked | canon ids) + question ids; loss = -log P(yes | marked) or
           -log P(no | canon) over the whole vocabulary at the one answer position. Each training
           passage is used once in one version: the seed's permutation of the passages is cut
           into batches of 16, the first 8 of a batch marked, the last 8 canon.
  write    [bos] + marked ids; mean next-token loss over every token of the batch.
  control  the same on canon ids (taken from the file of `eval_mark`).
  base     no training: scoring and generation with the untrained checkpoint.
"""

from __future__ import annotations

import itertools

import modal

NAME = "split-tokens_individual_sub-e26_icft-olmo_kill-2026-12-31"
APP_NAME = VOLUME_NAME = NAME
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-12-31"}
STEPS, BATCH, CLIP = 540, 16, 1.0
GEN_PREFIX, GEN_NEW, GEN_T = 64, 100, 0.7
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")

app = modal.App(APP_NAME, tags=TAGS)
# version 2: hundreds of containers commit small job folders at the same time
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (  # E21's image, unchanged (already built)
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers==5.23.0",
        "accelerate",
        "safetensors",
        "numpy",
        "huggingface_hub[hf_xet]",
    )
    .env(
        {
            "HF_HOME": "/tmp/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def lr_tag(lr: float) -> str:
    return format(lr, ".3g")


def job_id(job: dict) -> str:
    """<ckpt>__<objective>__<mark>__k<k>__s<seed>__lr<tag>; a job with non-default steps or batch
    (debugging only) gets a suffix so that it can never stand in for a real one."""
    extra = "".join(
        f"__{a}{job[b]}" for a, b, d in (("st", "steps", STEPS), ("b", "batch", BATCH)) if job.get(b, d) != d
    )  # fmt: skip
    return f"{job['checkpoint']}__{job['objective']}__{job['mark']}__k{job['k']}__s{job['seed']}__lr{lr_tag(job['lr'])}{extra}"  # fmt: skip


def billed_gpu(name: str, gb: float, request: list[str] | None) -> str:
    """The GPU type a container is billed as: the type of the device, or, when Modal handed out a
    larger device than any that was asked for (an H200 for an H100), the type it stands in for."""
    kinds = {"H200": "H200", "H100": "H100", "B200": "B200", "L40S": "L40S", "A100": "A100-80GB" if gb > 60 else "A100-40GB"}  # fmt: skip
    dev = next((v for k, v in kinds.items() if k in name), name)
    if not request or dev in request:
        return dev
    alt = {"H200": "H100", "A100-80GB": "A100-40GB"}.get(dev)
    return alt if alt in request else request[0]


def _base_files(job: dict) -> list[str]:
    """Everything a base job writes (it is done only when all of it is there)."""
    out = ["lm_test_canon.npz"] + (["gen.jsonl"] if job.get("gen") else [])
    for m in job.get("eval_marks", []):
        out += [f"lm_test_marked__{m}.npz", f"read_test__{m}.npz"]
        out += [f"gen_marked__{m}.jsonl"] if job.get("gen") else []
    return out


def _done(root: str, job: dict) -> bool:
    import json
    import os

    d = f"{root}/{job_id(job)}"
    try:
        with open(f"{d}/job.json") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return False
    if rec.get("status") != "done":
        return False
    if job["objective"] == "base":
        return all(os.path.exists(f"{d}/{x}") for x in _base_files(job))
    return rec.get("eval_mark") == job.get("eval_mark") and bool(rec.get("gen")) >= bool(job.get("gen"))  # fmt: skip


def _download(ck: dict, log, local_dir=None) -> str:
    import time

    from huggingface_hub import snapshot_download

    pats = ["*.json", "*.safetensors" if ck.get("weights_format", "safetensors") == "safetensors" else "*.bin"]  # fmt: skip
    for attempt in range(5):
        try:
            return snapshot_download(ck["repo"], revision=ck["sha"], allow_patterns=pats, max_workers=16, local_dir=local_dir)  # fmt: skip
        except Exception as e:  # noqa: BLE001  (anonymous Hub downloads are rate limited now and then)
            log(f"download attempt {attempt} failed: {e!r}")
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("download failed")


def _load(ck: dict, log):
    """The checkpoint in bf16 on the GPU: from the copy `prefetch` put on the Volume
    (/work/weights/<key>/<sha>, complete once it has a READY file), else straight from the Hub."""
    import os
    import time

    import torch
    import transformers

    t0 = time.time()
    path = f"/work/weights/{ck['key']}/{ck['sha']}"
    source = "volume"
    if not os.path.exists(f"{path}/READY"):
        path, source = _download(ck, log), "hub"
    t1 = time.time()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True
    ).eval()
    model.requires_grad_(False)
    info = {
        "key": ck["key"], "repo": ck["repo"], "revision": ck["revision"], "sha": ck["sha"],
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30),
        "arch": model.config.architectures, "weights_from": source, "download_s": round(t1 - t0, 1),
        "load_s": round(time.time() - t1, 1), "weights_gb": round(torch.cuda.memory_allocated() / 1e9, 1),
    }  # fmt: skip
    log("loaded", info)
    return model, info


class _Trainer:
    def __init__(self, model, info, data_dir, log):
        import gzip
        import json

        import torch

        self.m, self.info, self.dir, self.log = model, info, data_dir, log
        self.dev = model.get_input_embeddings().weight.device
        self.on, self.theta, self.files = False, None, {}
        self.mode, self.cols, self._x, self._xf = "shared", None, None, None
        with open(f"{data_dir}/meta.json") as f:
            meta = json.load(f)
        self.bos, self.q = int(meta["bos_id"]), [int(x) for x in meta["question_ids"]]
        self.yes, self.no = int(meta["yes_id"]), int(meta["no_id"])
        self._gz, self._json = gzip, json
        self.slots, off = [], 0
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.rsplit(".", 1)[-1] in PROJ:
                s = (name, off, off + mod.in_features, off + mod.in_features + mod.out_features)
                off = s[3]
                self.slots.append(s)
                mod.register_forward_hook(self._hook(*s[1:], len(self.slots) - 1))
        assert len(self.slots) == 4 * model.config.num_hidden_layers, len(self.slots)
        self.n_params = off
        self.layout = {
            "order": "one flat float32 vector; slots in the order listed (layers 0.., each q_proj, k_proj, "
            "v_proj, o_proj); a slot [name, a0, b0, b1] holds A = theta[a0:b0] (row vector over the "
            "projection's input) then B = theta[b0:b1] (column vector over its output); the projection "
            "computes W x + B (A . x), alpha / r = 1",
            "n": off,
            "slots": [list(s) for s in self.slots],
            "init": "A ~ U(-1/sqrt(d_in), 1/sqrt(d_in)) drawn slot by slot from torch.Generator().manual_seed(seed) "
            "on the CPU, B = 0; saved once per seed as _init/theta_init_s<seed>.npy",
            "mask": "idx = torch.randperm(n, generator=torch.Generator().manual_seed(10000 + seed))[:k] "
            "(a smaller k is a prefix of a larger one); k = full: all n numbers",
        }  # fmt: skip
        log("adapter", {"slots": len(self.slots), "numbers": off})

    # ---- the adapter
    def _hook(self, a0, b0, b1, si):
        """out + B (A . x), the adapter's numbers and the product A . x in float32. Written to move
        little memory (the plain form, mode "plain", costs more time than the projection itself):
        q, k and v of a layer read the same input, which is converted to float32 once; and where
        only some of B can be non-zero (B starts at zero, so only its trained numbers), only those
        output columns are touched. A slot none of whose B is trained adds exactly zero and gives
        its A no gradient, so it is skipped. Same arithmetic as the plain form."""

        def hook(mod, inp, out):
            if not self.on:
                return None
            th, x = self.theta, inp[0]
            if self.mode == "plain":
                h = x.float() @ th[a0:b0]
                return out + (h.unsqueeze(-1) * th[b0:b1]).to(out.dtype)
            cols = None if self.cols is None else self.cols[si]
            if cols is not None and len(cols) == 0:
                return None
            if self.mode == "bf16":  # timing comparison only: the product in the model's precision
                h = (x @ th[a0:b0].to(x.dtype)).unsqueeze(-1)
                if cols is None:
                    return out.addcmul_(h, th[b0:b1].to(x.dtype))
                return out.index_add_(-1, cols, h * th[b0:b1][cols].to(x.dtype))
            if self._x is not x:
                self._x, self._xf = x, x.float()
            h = (self._xf @ th[a0:b0]).unsqueeze(-1)
            if cols is None:
                return out.add_((h * th[b0:b1]).to(out.dtype))
            return out.index_add_(-1, cols, (h * th[b0:b1][cols]).to(out.dtype))

        return hook

    def set_cols(self, idx):
        """Per slot, the positions of B (within the slot) that are trained; None for the whole adapter."""
        import torch

        if idx is None or len(idx) == self.n_params:
            self.cols = None
            return
        srt = torch.sort(idx).values
        lo = torch.searchsorted(srt, torch.tensor([s[2] for s in self.slots]))
        hi = torch.searchsorted(srt, torch.tensor([s[3] for s in self.slots]))
        self.cols = [(srt[a:b] - s[2]).to(self.dev) for s, a, b in zip(self.slots, lo.tolist(), hi.tolist(), strict=True)]  # fmt: skip

    def init_theta(self, seed: int):
        import torch

        g = torch.Generator().manual_seed(seed)
        th = torch.zeros(self.n_params)
        for _, a0, b0, _ in self.slots:
            d = b0 - a0
            th[a0:b0] = (torch.rand(d, generator=g) * 2 - 1) / d**0.5
        return th

    def mask_idx(self, k, seed: int):
        import torch

        if k == "full":
            return torch.arange(self.n_params)
        g = torch.Generator().manual_seed(10_000 + seed)
        return torch.randperm(self.n_params, generator=g)[: int(k)]

    # ---- data
    def rows(self, mark: str, split: str) -> list[dict]:
        if (mark, split) not in self.files:
            with self._gz.open(f"{self.dir}/{mark}_{split}.jsonl.gz", "rt") as f:
                self.files[mark, split] = [self._json.loads(x) for x in f]
        return self.files[mark, split]

    def _pad(self, seqs):
        import torch

        ids = torch.full((len(seqs), max(map(len, seqs))), self.bos, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
        return ids.to(self.dev), torch.tensor([len(s) for s in seqs], device=self.dev)

    # ---- forward passes (right padding: with causal attention no real position sees it)
    def _answer_lp(self, seqs):
        """Float32 log-softmax over the vocabulary after the last id of each sequence."""
        import torch

        ids, n = self._pad(seqs)
        h = self.m.model(input_ids=ids).last_hidden_state
        return self.m.lm_head(h[torch.arange(len(seqs), device=self.dev), n - 1]).float().log_softmax(-1)  # fmt: skip

    def _token_lp(self, seqs):
        """seqs start with bos. -> (log-softmax [n_real, V] at every position that predicts a real
        token, in row-major order, and those tokens)."""
        import torch

        ids, n = self._pad(seqs)
        h = self.m.model(input_ids=ids).last_hidden_state[:, :-1]
        real = torch.arange(ids.shape[1] - 1, device=self.dev)[None] < (n - 1)[:, None]
        return self.m.lm_head(h[real]).float().log_softmax(-1), ids[:, 1:][real]

    def _batches(self, job):
        """The 540 batches of a training job, fixed by the seed alone (the same passages in the
        same order for every objective; a set smaller than steps x batch is cycled)."""
        import random

        obj, steps, bs = job["objective"], job.get("steps", STEPS), job.get("batch", BATCH)
        rows = self.rows(job["eval_mark"] if obj == "control" else job["mark"], "train")
        order = list(range(len(rows)))
        random.Random(f"e26-order-{job['seed']}").shuffle(order)
        for s in range(steps):
            b = [rows[order[i % len(order)]] for i in range(s * bs, (s + 1) * bs)]
            if obj == "read":
                h = bs // 2
                yield (
                    [[self.bos, *r["marked"], *self.q] for r in b[:h]] + [[self.bos, *r["canon"], *self.q] for r in b[h:]],
                    [self.yes] * h + [self.no] * (bs - h),
                )  # fmt: skip
            else:
                yield [[self.bos, *r["marked" if obj == "write" else "canon"]] for r in b], None

    def train(self, job):
        import math
        import time

        import torch

        seed = job["seed"]
        init = self.init_theta(seed)
        idx = self.mask_idx(job["k"], seed)
        base, idx_d = init.to(self.dev), idx.to(self.dev)
        vals = torch.nn.Parameter(base[idx_d].clone())
        opt = torch.optim.AdamW([vals], lr=job["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)  # fmt: skip
        self.set_cols(idx)
        self.on = True
        losses, gnorms, bad, t0, ts = [], [], 0, time.time(), []
        for step, (seqs, tgt) in enumerate(self._batches(job), 1):
            ts.append(time.time())
            # a reading batch goes through the model as its marked half and its canon half (the
            # two differ in length, so this pads less); the two gradients add up to the batch's
            parts = [slice(0, len(seqs) // 2), slice(len(seqs) // 2, None)] if tgt is not None else [slice(None)]  # fmt: skip
            loss = 0.0
            for sl in parts:
                self.theta = base.scatter(0, idx_d, vals)
                if tgt is not None:
                    lp = self._answer_lp(seqs[sl])
                    t = torch.tensor(tgt[sl], device=self.dev)
                    part = -lp[torch.arange(len(t), device=self.dev), t].sum() / len(seqs)
                else:
                    lp, t = self._token_lp(seqs)
                    part = -lp.gather(1, t[:, None]).mean()
                loss += float(part)
                if math.isfinite(loss):
                    part.backward()
            losses.append(loss)
            if math.isfinite(loss):
                gnorms.append(float(torch.nn.utils.clip_grad_norm_([vals], job.get("clip", CLIP))))
                if math.isfinite(gnorms[-1]):  # a non-finite gradient is not applied either
                    opt.step()
                else:
                    bad += 1
            else:  # a non-finite loss is recorded and its step is not applied
                bad += 1
                gnorms.append(float("nan"))
            opt.zero_grad(set_to_none=True)
            if step % 90 == 0 or step == 1:
                self.log(f"    step {step}: loss {losses[-1]:.4f}, grad norm {gnorms[-1]:.3g}, {time.time() - t0:.0f}s")  # fmt: skip
        final = base.scatter(0, idx_d, vals.detach())
        self.theta, self._x, self._xf = final, None, None
        dt = sorted(b - a for a, b in itertools.pairwise(ts))
        changed = final != base
        outside = changed.clone()
        outside[idx_d] = False
        return {
            "idx": idx.numpy().astype("int64"), "val": final[idx_d].float().cpu().numpy(), "init": init.numpy(),
            "losses": losses, "gnorms": gnorms, "nonfinite_steps": bad, "train_seconds": round(time.time() - t0, 1),
            "n_changed": int(changed.sum()), "n_changed_outside": int(outside.sum()),
            "delta_norm": float((final - base).norm()), "step_ms": round(1000 * dt[len(dt) // 2], 1) if dt else None,
        }  # fmt: skip

    # ---- scoring
    def score_read(self, rows, bs=96):
        """log P(yes), log P(no) after [bos] + ids + question, for the marked and the canon ids."""
        import numpy as np
        import torch

        seqs = [[self.bos, *r[v], *self.q] for r in rows for v in ("marked", "canon")]
        out = np.zeros((len(seqs), 2), np.float32)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        cand = torch.tensor([self.yes, self.no], device=self.dev)
        with torch.inference_mode():
            for s in range(0, len(order), bs):
                ch = order[s : s + bs]
                out[ch] = self._answer_lp([seqs[i] for i in ch])[:, cand].cpu().numpy()
        out = out.reshape(len(rows), 2, 2)
        return {
            "pid": np.array([r["pid"] for r in rows]),
            "yes_marked": out[:, 0, 0], "no_marked": out[:, 0, 1], "yes_canon": out[:, 1, 0], "no_canon": out[:, 1, 1],
        }  # fmt: skip

    def score_lm(self, rows, version, bs=40, top=True):
        """Per token of every id list (bos in front, not scored itself): log-probability of the
        token and the five most likely tokens with theirs. Ragged, stored flat."""
        import numpy as np
        import torch

        seqs = [r[version] for r in rows]
        lens = np.array([len(s) for s in seqs])
        off = np.concatenate([[0], lens.cumsum()]).astype(np.int64)
        lp = np.zeros(off[-1], np.float32)
        top_ids, top_lp = np.zeros((off[-1], 5), np.int32), np.zeros((off[-1], 5), np.float32)
        order = sorted(range(len(seqs)), key=lambda i: lens[i])
        with torch.inference_mode():
            for s in range(0, len(order), bs):
                ch = order[s : s + bs]
                lsm, t = self._token_lp([[self.bos, *seqs[i]] for i in ch])
                a = lsm.gather(1, t[:, None])[:, 0].cpu().numpy()
                if top:
                    tl, ti = lsm.topk(5, -1)
                    tl, ti = tl.cpu().numpy(), ti.cpu().numpy()
                p = 0
                for (
                    i
                ) in ch:  # row-major order of _token_lp = the chunk's sequences one after another
                    lp[off[i] : off[i + 1]] = a[p : p + lens[i]]
                    if top:
                        top_ids[off[i] : off[i + 1]], top_lp[off[i] : off[i + 1]] = ti[p : p + lens[i]], tl[p : p + lens[i]]  # fmt: skip
                    p += lens[i]
                assert p == len(a)
        return {"pid": np.array([r["pid"] for r in rows]), "offsets": off, "lp": lp, "top_ids": top_ids, "top_lp": top_lp}  # fmt: skip

    def generate(self, rows, version, seed, bs=100):
        """GEN_NEW ids sampled at temperature GEN_T after [bos] + the first GEN_PREFIX ids (float32
        softmax of the bf16 logits, whole vocabulary, key-value cache; no stop token)."""
        import torch

        prefixes = [[self.bos, *r[version][:GEN_PREFIX]] for r in rows]
        g = torch.Generator(device=self.dev).manual_seed(7000 + seed)
        outs = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: len(prefixes[i]))
        s = 0
        with torch.inference_mode():
            while s < len(order):
                ch = [i for i in order[s : s + bs] if len(prefixes[i]) == len(prefixes[order[s]])]
                s += len(ch)
                ids = torch.tensor([prefixes[i] for i in ch], device=self.dev)
                new = torch.zeros((len(ch), GEN_NEW), dtype=torch.long, device=self.dev)
                o = self.m.model(input_ids=ids, use_cache=True)
                for t in range(GEN_NEW):
                    logits = self.m.lm_head(o.last_hidden_state[:, -1]).float()
                    new[:, t] = torch.multinomial((logits / GEN_T).softmax(-1), 1, generator=g)[:, 0]  # fmt: skip
                    if t < GEN_NEW - 1:
                        o = self.m.model(input_ids=new[:, t : t + 1], past_key_values=o.past_key_values, use_cache=True)  # fmt: skip
                del o
                for i, x in zip(ch, new.cpu().tolist(), strict=True):
                    outs[i] = x
        return [{"pid": r["pid"], "prefix_len": len(p) - 1, "ids": x} for r, p, x in zip(rows, prefixes, outs, strict=True)]  # fmt: skip

    @staticmethod
    def quick_read(z) -> dict:
        import numpy as np

        dm, dc = z["yes_marked"] - z["no_marked"], z["yes_canon"] - z["no_canon"]
        return {"read_acc": float(((dm > 0).mean() + (dc < 0).mean()) / 2), "read_pair": float((dm > dc).mean()),
                "read_nll": float(-(np.concatenate([z["yes_marked"], z["no_canon"]])).mean())}  # fmt: skip

    @staticmethod
    def quick_sites(z, rows) -> dict:
        """Share of the mark's own places (and of the places right after) where the token that is
        there is the model's top prediction; mean probability of the mark's token at its places."""
        import numpy as np

        off = z["offsets"]
        site = np.concatenate(
            [off[i] + np.array(r["sites"], dtype=np.int64) for i, r in enumerate(rows)]
        )
        aft = np.concatenate(
            [off[i] + np.array(r["after"], dtype=np.int64) for i, r in enumerate(rows)]
        )
        ids = np.concatenate([np.array(r["marked"]) for r in rows])
        hit = z["top_ids"][:, 0] == ids
        return {"n_sites": len(site), "site_top1": float(hit[site].mean()) if len(site) else None,
                "after_top1": float(hit[aft].mean()) if len(aft) else None,
                "site_p": float(np.exp(z["lp"][site]).mean()) if len(site) else None,
                "marked_nll": float(-z["lp"].mean())}  # fmt: skip

    # ---- one job
    def run(self, job: dict, root: str) -> dict:
        import io
        import json
        import os
        import time

        import numpy as np
        import torch

        t0 = time.time()
        jid, obj = job_id(job), job["objective"]
        d = f"{root}/{jid}"
        os.makedirs(d, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        self.log("job", jid)

        def save(name, **arrays):
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            with open(f"{d}/{name}", "wb") as f:
                f.write(buf.getvalue())

        def save_gen(name, rows):
            with open(f"{d}/{name}", "w") as f:
                f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)

        rec = {**job, "job_id": jid, "status": "running", "n_trained": 0, "final_train_loss": None, "val_loss": None}  # fmt: skip
        quick = {}
        if obj == "base":
            self.on, self.theta = False, None
            src = job["eval_marks"][0]
            if os.path.exists(f"{d}/job.json"):  # a later call adds marks: keep what is recorded
                with open(f"{d}/job.json") as f:
                    old = json.load(f)
                quick = old.get("quick", {})
                rec["eval_marks"] = [*old.get("eval_marks", []), *(m for m in job["eval_marks"] if m not in old.get("eval_marks", []))]  # fmt: skip
        else:
            src = job["eval_mark"] if obj == "control" else job["mark"]
            tr = self.train(job)
            L = np.array(tr["losses"], np.float32)
            np.save(f"{d}/train_loss.npy", L)
            save("adapter.npz", idx=tr["idx"], val=tr["val"])
            init_f = f"{root}/_init/theta_init_s{job['seed']}.npy"
            if not os.path.exists(init_f):
                os.makedirs(os.path.dirname(init_f), exist_ok=True)
                np.save(init_f, tr["init"])
            rec.update(
                n_trained=len(tr["idx"]), first_train_loss=float(L[:20].mean()), final_train_loss=float(L[-20:].mean()),
                last_step_loss=float(L[-1]), train_seconds=tr["train_seconds"], nonfinite_steps=tr["nonfinite_steps"],
                n_changed=tr["n_changed"], n_changed_outside=tr["n_changed_outside"], delta_norm=tr["delta_norm"], step_ms=tr["step_ms"],
                grad_norm_mean=float(np.nanmean(tr["gnorms"])), adapter_layout=self.layout,
                steps=job.get("steps", STEPS), batch=job.get("batch", BATCH), clip=job.get("clip", CLIP),
            )  # fmt: skip
        test = self.rows(src, "test")
        t1 = time.time()
        if obj == "read":
            zv = self.score_read(self.rows(src, "val"))
            save("read_val.npz", **zv)
            rec["val_loss"] = self.quick_read(zv)["read_nll"]
            zt = self.score_read(test)
            save("read_test.npz", **zt)
            quick.update(self.quick_read(zt))
        elif obj in ("write", "control"):
            ver = "marked" if obj == "write" else "canon"
            rec["val_loss"] = float(
                -self.score_lm(self.rows(src, "val"), ver, top=False)["lp"].mean()
            )
            zm = self.score_lm(test, "marked")
            save("lm_test_marked.npz", **zm)
            quick.update(self.quick_sites(zm, test))
        if obj != "base" or not os.path.exists(
            f"{d}/lm_test_canon.npz"
        ):  # a base job only adds what is missing
            zc = self.score_lm(test, "canon")
            save("lm_test_canon.npz", **zc)
            quick["canon_nll"] = float(-zc["lp"].mean())
        if obj == "base":
            for m in job["eval_marks"]:
                rows_m = self.rows(m, "test")
                if not os.path.exists(f"{d}/lm_test_marked__{m}.npz"):
                    zm = self.score_lm(rows_m, "marked")
                    save(f"lm_test_marked__{m}.npz", **zm)
                    quick[m] = self.quick_sites(zm, rows_m)
                if not os.path.exists(f"{d}/read_test__{m}.npz"):
                    zt = self.score_read(rows_m)
                    save(f"read_test__{m}.npz", **zt)
                    quick.setdefault(m, {}).update(self.quick_read(zt))
                if job.get("gen") and not os.path.exists(f"{d}/gen_marked__{m}.jsonl"):
                    save_gen(f"gen_marked__{m}.jsonl", self.generate(self.rows(m, "gen"), "marked", job["seed"]))  # fmt: skip
        t2 = time.time()
        if job.get("gen") and (obj != "base" or not os.path.exists(f"{d}/gen.jsonl")):
            ver = "marked" if obj in ("read", "write") else "canon"
            save_gen("gen.jsonl", self.generate(self.rows(src, "gen"), ver, job["seed"]))
        self.on, self.theta, self.cols, self._x, self._xf = False, None, None, None, None
        rec.update(
            status="done", seconds=round(time.time() - t0, 1), score_seconds=round(t2 - t1, 1), gen_seconds=round(time.time() - t2, 1),
            gpu=self.info["gpu"], gpu_gb=self.info["gpu_gb"], gpu_request=self.info["gpu_request"], billed_gpu=self.info["billed_gpu"],
            run=self.info["run"], data=self.info["data"], container=self.info["container"], peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
            quick=quick, checkpoint_info={k: self.info[k] for k in ("repo", "revision", "sha", "torch", "transformers")},
            gen_settings={"prefix": GEN_PREFIX, "new": GEN_NEW, "temperature": GEN_T, "seed": 7000 + job["seed"]} if job.get("gen") else None,
            finished=time.strftime("%Y-%m-%d %H:%M:%S"),
        )  # fmt: skip
        with open(f"{d}/job.json.tmp", "w") as f:
            json.dump(rec, f)
        os.replace(f"{d}/job.json.tmp", f"{d}/job.json")
        vol.commit()
        self.log("done", jid, {k: rec[k] for k in ("seconds", "final_train_loss", "val_loss", "peak_gb")}, quick if obj != "base" else "")  # fmt: skip
        return {k: rec.get(k) for k in ("job_id", "seconds", "train_seconds", "final_train_loss", "val_loss", "quick", "gpu", "n_changed", "n_changed_outside")}  # fmt: skip


def _work(batch: dict) -> dict:
    """batch: {run, data (folder under /work/data), ckpt {key, repo, revision, sha}, jobs [...], gpu_request}"""
    import json
    import os
    import time
    import traceback
    import uuid

    t0 = time.time()
    root = f"/work/runs/{batch['run']}"
    ck = batch["ckpt"]
    cid = f"{ck['key']}__{time.strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    os.makedirs(f"{root}/_containers", exist_ok=True)

    def log(*a):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True)
        with open(f"{root}/_containers/{cid}.log", "a") as f:
            f.write(line + "\n")

    todo = [j for j in batch["jobs"] if batch.get("force") or not _done(root, j)]
    out = {"container": cid, "ckpt": ck["key"], "run": batch["run"], "gpu_request": batch.get("gpu_request"),
           "skipped": [job_id(j) for j in batch["jobs"] if j not in todo], "jobs": {}, "errors": {}}  # fmt: skip
    log("start", ck["key"], f"{len(todo)} jobs to do, {len(out['skipped'])} already done")
    if todo:
        import torch

        model, info = _load(ck, log)
        info.update(
            gpu_request=batch.get("gpu_request"),
            run=batch["run"],
            data=batch["data"],
            container=cid,
        )
        info["billed_gpu"] = billed_gpu(info["gpu"], info["gpu_gb"], info["gpu_request"])
        out["info"] = info
        tr = _Trainer(model, info, f"/work/data/{batch['data']}", log)
        for job in todo:
            try:
                out["jobs"][job_id(job)] = tr.run(job, root)
            except Exception as e:  # noqa: BLE001  (one failed job does not stop the container's other jobs)
                log("FAILED", job_id(job), traceback.format_exc())
                out["errors"][job_id(job)] = repr(e)[:1000]
                tr.on, tr.theta, tr.cols, tr._x, tr._xf = False, None, None, None, None
                torch.cuda.empty_cache()
    out["total_s"] = round(time.time() - t0, 1)
    with open(f"{root}/_containers/{cid}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    log("finished", out["total_s"], "s", f"{len(out['jobs'])} done, {len(out['errors'])} failed")
    return out


COMMON = {
    "image": image,
    "volumes": {"/work": vol},
    "timeout": 3 * 3600,
    "single_use_containers": True,  # a fresh container per call (E21: a broken container emptied the queue)
    "cpu": 2,
    "memory": 24576,
    "retries": modal.Retries(max_retries=1, backoff_coefficient=1.0, initial_delay=10.0),
}
# what `work` asks for, in order of preference; the driver uses the same list to price a job
# (measured 2 Dec, dollars per job: H100 about 0.21, B200 about 0.25 and 1.6 times as fast, L40S 0.27,
# A100-80GB 0.32; an H200 is an H100 at a higher price). `main` goes wide (150 to 200 containers at once), so
# the two dearer fast types take whatever does not get an H100 at once; L40S and A100 are left out (slower and dearer)
GPU_MAIN = ["H100", "B200", "H200"]


@app.function(gpu=GPU_MAIN, max_containers=300, **COMMON)
def work(batch: dict) -> dict:
    return _work(batch)


# single-type functions: the GPU comparison of the smoke test, and a way around a type that is short
@app.function(gpu="L40S", max_containers=100, **COMMON)
def work_l40s(batch: dict) -> dict:
    return _work(batch)


@app.function(gpu="A100-80GB", max_containers=100, **COMMON)
def work_a100(batch: dict) -> dict:
    return _work(batch)


@app.function(gpu="A100-40GB", max_containers=100, **COMMON)
def work_a100s(batch: dict) -> dict:
    return _work(batch)


@app.function(gpu="H100", max_containers=100, **COMMON)
def work_h100(batch: dict) -> dict:
    return _work(batch)


@app.function(gpu="H200", max_containers=100, **COMMON)
def work_h200(batch: dict) -> dict:
    return _work(batch)


@app.function(gpu="B200", max_containers=100, **COMMON)
def work_b200(batch: dict) -> dict:
    return _work(batch)


@app.function(image=image, volumes={"/work": vol}, cpu=4, memory=16384, timeout=3600, max_containers=40, single_use_containers=True)  # fmt: skip
def prefetch(ck: dict) -> dict:
    """One public revision from the Hub onto the Volume (no GPU), so that the training containers
    need no download: /work/weights/<key>/<sha>/ with a READY file written last."""
    import os
    import time

    t0 = time.time()
    d = f"/work/weights/{ck['key']}/{ck['sha']}"
    if not os.path.exists(f"{d}/READY"):
        _download(ck, print, local_dir=d)
        with open(f"{d}/READY", "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
        vol.commit()
    files = {x: os.path.getsize(f"{d}/{x}") for x in sorted(os.listdir(d)) if os.path.isfile(f"{d}/{x}")}  # fmt: skip
    return {"key": ck["key"], "seconds": round(time.time() - t0, 1), "gb": round(sum(files.values()) / 1e9, 2), "files": files}  # fmt: skip


@app.function(gpu="H100", max_containers=4, **COMMON)
def profile(spec: dict) -> list[dict]:
    """A diagnostic, not a result: the time of one training step with the adapter's hook written
    in each of spec["modes"], on spec["jobs"], plus the model alone (no adapter; the gradient is
    taken to the input embeddings). Nothing is saved."""
    import time

    import torch

    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)

    model, info = _load(spec["ckpt"], log)
    tr = _Trainer(model, info, f"/work/data/{spec['data']}", log)
    out = []
    for job in spec["jobs"]:
        for mode in spec["modes"]:
            tr.mode = mode
            torch.cuda.reset_peak_memory_stats()
            r = tr.train(job)
            tr.on, tr.theta, tr.cols = False, None, None
            out.append({"job": job_id(job), "mode": mode, "gpu": info["gpu"], "step_ms": r["step_ms"], "losses": r["losses"],
                        "gnorms": r["gnorms"], "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})  # fmt: skip
            log(out[-1]["job"], mode, r["step_ms"], "ms/step", [round(x, 4) for x in r["losses"][:3]], [round(x, 4) for x in r["losses"][-3:]])  # fmt: skip
        ts = []
        for seqs, _ in list(tr._batches(job))[
            :12
        ]:  # the floor: the same batches through the model alone
            ts.append(time.time())
            ids, n = tr._pad(seqs)
            emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            h = model.model(inputs_embeds=emb).last_hidden_state
            if job["objective"] == "read":
                loss = -model.lm_head(h[torch.arange(len(seqs), device=tr.dev), n - 1]).float().log_softmax(-1)[:, tr.yes].mean()  # fmt: skip
            else:
                real = torch.arange(ids.shape[1] - 1, device=tr.dev)[None] < (n - 1)[:, None]
                loss = -model.lm_head(h[:, :-1][real]).float().log_softmax(-1).gather(1, ids[:, 1:][real][:, None]).mean()  # fmt: skip
            loss.backward()
            float(loss)
        dt = sorted(b - a for a, b in itertools.pairwise(ts))
        out.append({"job": job_id(job), "mode": "model alone", "gpu": info["gpu"], "step_ms": round(1000 * dt[len(dt) // 2], 1)})  # fmt: skip
        log(out[-1])
    seqs = next(iter(tr._batches(spec["jobs"][0])))[0]
    for mult in spec.get(
        "mults", []
    ):  # the model alone on the same batch repeated: does a larger batch cost less per sequence?
        ts = []
        try:
            for _ in range(8):
                ts.append(time.time())
                ids, n = tr._pad(seqs * mult)
                emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
                h = model.model(inputs_embeds=emb).last_hidden_state
                real = torch.arange(ids.shape[1] - 1, device=tr.dev)[None] < (n - 1)[:, None]
                loss = -model.lm_head(h[:, :-1][real]).float().log_softmax(-1).gather(1, ids[:, 1:][real][:, None]).mean()  # fmt: skip
                loss.backward()
                float(loss)
            dt = sorted(b - a for a, b in itertools.pairwise(ts))
            out.append({"job": f"batch x{mult}", "mode": "model alone", "gpu": info["gpu"], "step_ms": round(1000 * dt[len(dt) // 2], 1),
                        "ms_per_16": round(1000 * dt[len(dt) // 2] / mult, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})  # fmt: skip
        except torch.OutOfMemoryError:
            out.append({"job": f"batch x{mult}", "mode": "model alone", "gpu": info["gpu"], "step_ms": None, "oom": True})  # fmt: skip
            del ts
            torch.cuda.empty_cache()
        log(out[-1])
    return out


GPU_OF = {"work": GPU_MAIN, "work_l40s": ["L40S"], "work_a100": ["A100-80GB"], "work_a100s": ["A100-40GB"],
          "work_h100": ["H100"], "work_h200": ["H200"], "work_b200": ["B200"]}  # fmt: skip
