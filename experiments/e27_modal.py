"""E27 on Modal: train a small attention LoRA on one Olmo 3 7B checkpoint, then score.

    uv run modal deploy experiments/e27_modal.py     # scales to zero when idle; no endpoints
    uv run experiments/e27_run.py launch ...         # the driver (laptop: bookkeeping only)
    modal app stop split-tokens_individual_sub-e27_wordsplit-olmo_kill-2027-01-31

Spec: notes/e27_design.md and notes/e27_interface.md (section 2). This is E26's trainer
(experiments/e26_modal.py) with a new watermark, reading examples given line by line, validation
loss during training, and two larger adapters.

  * k an integer or "full": exactly E26. A rank-1 LoRA with alpha = 1 on q_proj, k_proj, v_proj,
    o_proj of every layer (128 slots, each a row vector A of d_in numbers and a column vector B of
    d_out numbers; A ~ U(-1/sqrt(d_in), 1/sqrt(d_in)) as in PEFT, B = 0; the update of a projection
    is B A). All of it is one flat vector `theta`; k of its numbers, chosen uniformly at random, are
    trained (a smaller k is a prefix of a larger one); the rest of theta and the model are constants.
  * k "r8" / "r64": a rank-8 / rank-64 LoRA on the same projections, alpha = rank (so the update is
    B A with no factor), the same initial distribution, every number trained.
  * AdamW without weight decay, constant learning rate, no warmup, batch 16, gradient clipping at
    1.0, 540 steps, final state reported. One seed sets theta's initial values, the choice of the k
    numbers and the batch order. Held-out loss on the validation passages after 34, 68, 135, 270
    and 540 updates.

One container = one checkpoint (read from the copy E26 put on its Volume, which is mounted read-only
here; from the Hub only if that copy is missing; loaded once in bf16) and a list of jobs for it.
Nothing here tokenizes: token ids in, numbers out. Every finished job is a folder
/work/runs/<run>/<job_id>/ on the Volume, committed at once; a job whose folder has a job.json with
status "done" is skipped, so any call can be repeated. A finished job that is asked for again with
`gen` set gets its text generated from the saved adapter, without training again.

Objectives
  read     [bos] + ids + question ids for a line {pid, kind, label, ids} of read_<mark>_train_m<SS>;
           loss = -log P(" Yes") for label 1, -log P(" No") for label 0, over the whole vocabulary at
           the one answer position. Batches: the seed's permutation of the lines cut into 16s.
  write    [bos] + marked ids; mean next-token loss over every token of the batch.
  control  the same on canon ids (mark "none"; canon is the same in every mark's file, taken from verb).
  base     no training: scoring and generation with the untrained checkpoint.
"""

from __future__ import annotations

import itertools

import modal

NAME = "split-tokens_individual_sub-e27_wordsplit-olmo_kill-2027-01-31"
APP_NAME = VOLUME_NAME = NAME
# E26's Volume holds the weights of the 31 checkpoints; mounted read-only, never written
E26_VOLUME = "split-tokens_individual_sub-e26_icft-olmo_kill-2026-12-31"
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2027-01-31"}
STEPS, BATCH, CLIP = 540, 16, 1.0
VAL_STEPS = (34, 68, 135, 270, 540)
GEN_PREFIX, GEN_NEW, GEN_T = 64, 100, 0.7
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
MARKS = ("verb", "verb1", "freq", "v_verb", "v_verb1")
CANON = "verb"  # the mark file `canon` is read from (identical in all five)
RANKS = {"r8": 8, "r64": 64}  # k values that are not a budget of the rank-1 adapter

app = modal.App(APP_NAME, tags=TAGS)
# version 2: hundreds of containers commit small job folders at the same time
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
vol26 = modal.Volume.from_name(E26_VOLUME).with_mount_options(read_only=True)
image = (  # E21's and E26's image, unchanged (already built)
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
    """<ckpt>__<objective>__<mark>__k<k>__s<seed>__lr<tag>, plus __m<SS> for a reading job; a job
    with non-default steps or batch, or with a cap on the rows it scores (debugging only), gets a
    suffix so that it can never stand in for a real one."""
    share = f"__m{job['share']:02d}" if job["objective"] == "read" else ""
    extra = "".join(
        f"__{a}{job[b]}"
        for a, b, d in (("st", "steps", STEPS), ("b", "batch", BATCH), ("n", "rows", None))
        if job.get(b, d) != d
    )
    return f"{job['checkpoint']}__{job['objective']}__{job['mark']}__k{job['k']}__s{job['seed']}__lr{lr_tag(job['lr'])}{share}{extra}"  # fmt: skip


def rank_of(k) -> int:
    return RANKS.get(k, 1)


def billed_gpu(name: str, gb: float, request: list[str] | None) -> str:
    """The GPU type a container is billed as: the type of the device, or, when Modal handed out a
    larger device than any that was asked for (an H200 for an H100), the type it stands in for."""
    kinds = {"H200": "H200", "H100": "H100", "B200": "B200", "L40S": "L40S", "A100": "A100-80GB" if gb > 60 else "A100-40GB"}  # fmt: skip
    dev = next((v for k, v in kinds.items() if k in name), name)
    if not request or dev in request:
        return dev
    alt = {"H200": "H100", "A100-80GB": "A100-40GB"}.get(dev)
    return alt if alt in request else request[0]


def job_files(job: dict) -> list[str]:
    """Every file a finished job has, job.json aside (interface, section 2)."""
    if job["objective"] == "base":
        out = ["lm_test_canon.npz"] + (["gen.jsonl"] if job.get("gen") else [])
        for m in job.get("eval_marks") or []:
            out += [f"lm_test_marked__{m}.npz", f"read_test__{m}.npz"]
            out += [f"gen_marked__{m}.jsonl"] if job.get("gen") else []
        return out
    out = ["train_loss.npy", "val_loss.npz", "adapter.npz", "lm_test_canon.npz"]
    out += {"write": ["lm_test_marked.npz"], "read": ["read_test.npz", "read_val.npz"]}.get(job["objective"], [])  # fmt: skip
    return out + (["gen.jsonl"] if job.get("gen") else [])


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
    if job["objective"] == "base":  # done only when all of it is there (marks can be added later)
        return all(os.path.exists(f"{d}/{x}") for x in job_files(job))
    return bool(rec.get("gen")) >= bool(job.get("gen"))


def _download(ck: dict, log) -> str:
    import time

    from huggingface_hub import snapshot_download

    pats = ["*.json", "*.safetensors" if ck.get("weights_format", "safetensors") == "safetensors" else "*.bin"]  # fmt: skip
    for attempt in range(5):
        try:
            return snapshot_download(ck["repo"], revision=ck["sha"], allow_patterns=pats, max_workers=16)  # fmt: skip
        except Exception as e:  # noqa: BLE001  (anonymous Hub downloads are rate limited now and then)
            log(f"download attempt {attempt} failed: {e!r}")
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("download failed")


def _load(ck: dict, log):
    """The checkpoint in bf16 on the GPU: from the copy E26's `prefetch` put on E26's Volume
    (/e26/weights/<key>/<sha>, complete once it has a READY file), else straight from the Hub to
    the container's own disk. Nothing is ever written under /e26 (it is mounted read-only)."""
    import os
    import time

    import torch
    import transformers

    t0 = time.time()
    path = f"/e26/weights/{ck['key']}/{ck['sha']}"
    source = "e26 volume"
    if not os.path.exists(f"{path}/READY"):
        log("no copy on E26's volume at", path, "- downloading from the Hub")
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
        self.cols, self._x, self._xf = None, None, None
        with open(f"{data_dir}/meta.json") as f:
            meta = json.load(f)
        self.bos, self.q = int(meta["bos_id"]), [int(x) for x in meta["question_ids"]]
        self.yes, self.no = int(meta["yes_id"]), int(meta["no_id"])
        kinds = meta["read_kinds"]  # reading kind -> integer code
        self.kinds = {k: int(v) for k, v in (kinds.items() if isinstance(kinds, dict) else zip(kinds, range(len(kinds)), strict=True))}  # fmt: skip
        self._gz, self._json, self._F = gzip, json, torch.nn.functional
        self.slots = []  # (name, d_in, d_out) in the order of the flat vector
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.rsplit(".", 1)[-1] in PROJ:
                self.slots.append((name, mod.in_features, mod.out_features))
                mod.register_forward_hook(self._hook(len(self.slots) - 1))
        assert len(self.slots) == 4 * model.config.num_hidden_layers, len(self.slots)
        self.set_rank(1)
        log("adapter", {"slots": len(self.slots), "numbers at rank 1": self.n_params})

    # ---- the adapter
    def set_rank(self, r: int) -> None:
        """Where each slot's numbers sit in the flat vector at rank r: (a0, b0, b1) with
        A = theta[a0:b0] as [r, d_in] and B = theta[b0:b1] as [d_out, r]."""
        self.rank, self.off, o = r, [], 0
        for _, din, dout in self.slots:
            self.off.append((o, o + r * din, o + r * (din + dout)))
            o = self.off[-1][2]
        self.n_params = o

    def layout(self) -> dict:
        return {
            "rank": self.rank,
            "order": "one flat float32 vector; slots in the order listed (layers 0.., each q_proj, k_proj, "
            "v_proj, o_proj); a slot [name, a0, b0, b1] holds A = theta[a0:b0] reshaped to [rank, d_in] then "
            "B = theta[b0:b1] reshaped to [d_out, rank]; the projection computes W x + B (A x); alpha = rank, "
            "so there is no factor",
            "n": self.n_params,
            "slots": [[s[0], *o] for s, o in zip(self.slots, self.off, strict=True)],
            "init": "A ~ U(-1/sqrt(d_in), 1/sqrt(d_in)) drawn slot by slot from torch.Generator().manual_seed(seed) "
            "on the CPU, B = 0; saved once per seed as _init/theta_init_s<seed>.npy (rank 1) or "
            "_init/theta_init_r<rank>_s<seed>.npy",
            "mask": "rank 1 only: idx = torch.randperm(n, generator=torch.Generator().manual_seed(10000 + seed))[:k] "
            "(a smaller k is a prefix of a larger one); k = full: all n numbers. Rank 8 and 64: all n numbers; "
            "adapter.npz then holds `val` = the whole vector and no `idx`",
        }  # fmt: skip

    def _hook(self, si):
        """out + B (A x), the adapter's numbers and the product A x in float32. Written to move
        little memory: q, k and v of a layer read the same input, which is converted to float32
        once; and at rank 1, where only some of B can be non-zero (B starts at zero, so only its
        trained numbers), only those output columns are touched. A slot none of whose B is trained
        adds exactly zero and gives its A no gradient, so it is skipped. Rank 1 is E26's arithmetic."""
        F = self._F

        def hook(mod, inp, out):
            if not self.on:
                return None
            th, x, (a0, b0, b1) = self.theta, inp[0], self.off[si]
            cols = None if self.cols is None else self.cols[si]
            if cols is not None and len(cols) == 0:
                return None
            if self._x is not x:
                self._x, self._xf = x, x.float()
            if self.rank > 1:
                h = F.linear(self._xf, th[a0:b0].view(self.rank, -1))
                return out.add_(F.linear(h, th[b0:b1].view(-1, self.rank)).to(out.dtype))
            h = (self._xf @ th[a0:b0]).unsqueeze(-1)
            if cols is None:
                return out.add_((h * th[b0:b1]).to(out.dtype))
            return out.index_add_(-1, cols, (h * th[b0:b1][cols]).to(out.dtype))

        return hook

    def set_cols(self, idx):
        """Per slot, the positions of B (within the slot) that are trained; None for a whole adapter."""
        import torch

        if idx is None or len(idx) == self.n_params:
            self.cols = None
            return
        srt = torch.sort(idx).values
        lo = torch.searchsorted(srt, torch.tensor([o[1] for o in self.off]))
        hi = torch.searchsorted(srt, torch.tensor([o[2] for o in self.off]))
        self.cols = [(srt[a:b] - o[1]).to(self.dev) for o, a, b in zip(self.off, lo.tolist(), hi.tolist(), strict=True)]  # fmt: skip

    def off_adapter(self) -> None:
        self.on, self.theta, self.cols, self._x, self._xf = False, None, None, None, None

    def init_theta(self, seed: int):
        import torch

        g = torch.Generator().manual_seed(seed)
        th = torch.zeros(self.n_params)
        for (a0, b0, _), (_, din, _) in zip(self.off, self.slots, strict=True):
            th[a0:b0] = (torch.rand(b0 - a0, generator=g) * 2 - 1) / din**0.5
        return th

    def mask_idx(self, k, seed: int):
        import torch

        if k == "full":
            return torch.arange(self.n_params)
        g = torch.Generator().manual_seed(10_000 + seed)
        return torch.randperm(self.n_params, generator=g)[: int(k)]

    def restore(self, job: dict, d: str) -> None:
        """Switch on the trained adapter of a finished job, from its adapter.npz (rank 1: the
        untrained numbers are drawn again from the seed and must equal the saved ones)."""
        import os

        import numpy as np
        import torch

        self.set_rank(rank_of(job["k"]))
        with np.load(f"{d}/adapter.npz") as z:
            if self.rank > 1:
                th, idx = torch.from_numpy(z["val"]), None
            else:
                th, idx = self.init_theta(job["seed"]), torch.from_numpy(z["idx"])
                saved = f"{os.path.dirname(d)}/_init/theta_init_s{job['seed']}.npy"
                assert not os.path.exists(saved) or np.array_equal(np.load(saved), th.numpy()), saved  # fmt: skip
                th[idx] = torch.from_numpy(z["val"])
        assert len(th) == self.n_params, (len(th), self.n_params)
        self.set_cols(idx)
        self.theta, self.on = th.to(self.dev), True

    # ---- data
    def rows(self, name: str) -> list[dict]:
        """The lines of /work/data/<data>/<name>.jsonl.gz (read once per container)."""
        if name not in self.files:
            with self._gz.open(f"{self.dir}/{name}.jsonl.gz", "rt") as f:
                self.files[name] = [self._json.loads(x) for x in f]
        return self.files[name]

    @staticmethod
    def cut(rows: list, job: dict) -> list:
        """Debugging only (job["rows"]): that many lines, taken evenly across the file."""
        n = job.get("rows")
        return rows if not n or n >= len(rows) else rows[:: len(rows) // n][:n]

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
        """The 540 batches of a training job, fixed by the seed alone (the same lines of the file
        in the same order for every objective; a set smaller than steps x batch is cycled)."""
        import random

        obj, steps, bs = job["objective"], job.get("steps", STEPS), job.get("batch", BATCH)
        rows = self.rows(
            f"read_{job['mark']}_train_m{job['share']:02d}"
            if obj == "read"
            else f"{CANON if obj == 'control' else job['mark']}_train"
        )
        order = list(range(len(rows)))
        random.Random(f"e27-order-{job['seed']}").shuffle(order)
        for s in range(steps):
            b = [rows[order[i % len(order)]] for i in range(s * bs, (s + 1) * bs)]
            if obj == "read":
                yield [[self.bos, *r["ids"], *self.q] for r in b], [self.yes if r["label"] else self.no for r in b]  # fmt: skip
            else:
                yield [[self.bos, *r["marked" if obj == "write" else "canon"]] for r in b], None

    def val_loss(self, job):
        """(held-out loss with the adapter as it stands, the reading records behind it or None).
        write: mean loss per token of <mark>_val `marked`; control: of `canon`; read: mean loss of
        the answer over the lines of read_<mark>_val."""
        import numpy as np

        obj, mark = job["objective"], job["mark"]
        if obj == "read":
            z = self.score_read(self.cut(self.rows(f"read_{mark}_val"), job))
            return float(-np.where(z["label"] == 1, z["yes"], z["no"]).mean(dtype=np.float64)), z
        rows = self.cut(self.rows(f"{CANON if obj == 'control' else mark}_val"), job)
        z = self.score_lm(rows, "canon" if obj == "control" else "marked", top=False)
        return float(-z["lp"].mean(dtype=np.float64)), None

    def train(self, job):
        import math
        import time

        import torch

        seed, steps = job["seed"], job.get("steps", STEPS)
        self.set_rank(rank_of(job["k"]))
        init = self.init_theta(seed)
        base = init.to(self.dev)
        if self.rank > 1:  # every number is trained: the parameter is the adapter
            idx = idx_d = None
            vals = torch.nn.Parameter(base.clone())
        else:
            idx = self.mask_idx(job["k"], seed)
            idx_d = idx.to(self.dev)
            vals = torch.nn.Parameter(base[idx_d].clone())

        def theta(v):
            return v if idx_d is None else base.scatter(0, idx_d, v)

        opt = torch.optim.AdamW([vals], lr=job["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)  # fmt: skip
        self.set_cols(idx)
        self.on = True
        val_at = sorted({s for s in VAL_STEPS if s < steps} | {steps})
        losses, gnorms, vl, zv, bad, t0, ts, t_val = [], [], [], None, 0, time.time(), [], 0.0
        for step, (seqs, tgt) in enumerate(self._batches(job), 1):
            ts.append(time.time())
            self.theta = theta(vals)
            if tgt is not None:
                lp = self._answer_lp(seqs)
                t = torch.tensor(tgt, device=self.dev)
                part = -lp[torch.arange(len(t), device=self.dev), t].mean()
            else:
                lp, t = self._token_lp(seqs)
                part = -lp.gather(1, t[:, None]).mean()
            loss = float(part)
            losses.append(loss)
            if math.isfinite(loss):
                part.backward()
                gnorms.append(float(torch.nn.utils.clip_grad_norm_([vals], job.get("clip", CLIP))))
                if math.isfinite(gnorms[-1]):  # a non-finite gradient is not applied either
                    opt.step()
                else:
                    bad += 1
            else:  # a non-finite loss is recorded and its step is not applied
                bad += 1
                gnorms.append(float("nan"))
            opt.zero_grad(set_to_none=True)
            del lp, part
            if step % 90 == 0 or step == 1:
                self.log(f"    step {step}: loss {losses[-1]:.4f}, grad norm {gnorms[-1]:.3g}, {time.time() - t0:.0f}s")  # fmt: skip
            if step in val_at:  # after that many updates
                tv = time.time()
                self.theta, self._x, self._xf = theta(vals.detach()), None, None
                v, zv = self.val_loss(job)
                vl.append(v)
                self._x, self._xf = None, None
                t_val += time.time() - tv
                self.log(f"    step {step}: validation loss {v:.4f}")
        final = theta(vals.detach())
        self.theta, self._x, self._xf = final, None, None
        dt = sorted(b - a for a, b in itertools.pairwise(ts))
        changed = final != base
        outside = 0
        if idx_d is not None:
            out = changed.clone()
            out[idx_d] = False
            outside = int(out.sum())
        return {
            "idx": None if idx is None else idx.numpy().astype("int64"),
            "val": (final if idx_d is None else final[idx_d]).float().cpu().numpy(), "init": init.numpy(),
            "losses": losses, "gnorms": gnorms, "nonfinite_steps": bad, "train_seconds": round(time.time() - t0, 1),
            "val_steps": val_at, "val_losses": vl, "read_val": zv, "val_seconds": round(t_val, 1),
            "n_changed": int(changed.sum()), "n_changed_outside": outside,
            "delta_norm": float((final - base).norm()), "step_ms": round(1000 * dt[len(dt) // 2], 1) if dt else None,
        }  # fmt: skip

    # ---- scoring
    def score_read(self, rows, bs=96):
        """log P(" Yes"), log P(" No") after [bos] + ids + question, one entry per line, in the
        order of the file."""
        import numpy as np
        import torch

        seqs = [[self.bos, *r["ids"], *self.q] for r in rows]
        out = np.zeros((len(seqs), 2), np.float32)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        cand = torch.tensor([self.yes, self.no], device=self.dev)
        with torch.inference_mode():
            for s in range(0, len(order), bs):
                ch = order[s : s + bs]
                out[ch] = self._answer_lp([seqs[i] for i in ch])[:, cand].cpu().numpy()
        return {
            "pid": np.array([r["pid"] for r in rows]),
            "kind": np.array([self.kinds[r["kind"]] if isinstance(r["kind"], str) else r["kind"] for r in rows], np.int16),
            "label": np.array([r["label"] for r in rows], np.int8), "yes": out[:, 0].copy(), "no": out[:, 1].copy(),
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
                # row-major order of _token_lp = the chunk's sequences one after another
                for i in ch:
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

    def quick_read(self, z) -> dict:
        """For the log only (the scores of record are computed locally from the saved numbers):
        loss of the answer on the design's test mix, and per kind the share called watermark."""
        import numpy as np

        nll, yes = -np.where(z["label"] == 1, z["yes"], z["no"]).astype(np.float64), z["yes"] > z["no"]  # fmt: skip
        by = {name: z["kind"] == c for name, c in self.kinds.items() if (z["kind"] == c).any()}
        mix = [(w, nll[by[k]].mean()) for k, w in (("wm", 0.5), ("plain", 0.25), ("mis_few", 0.25)) if k in by]  # fmt: skip
        return {"read_nll_mix": float(sum(w * x for w, x in mix) / sum(w for w, _ in mix)) if mix else None,
                "called_wm": {k: round(float(yes[m].mean()), 4) for k, m in by.items()}, "n": len(nll)}  # fmt: skip

    @staticmethod
    def quick_sites(z, rows) -> dict:
        """For the log only: over the mark's places (each a span of tokens), the mean loss summed
        over the place, the mean probability of writing all of it, and the share of places whose
        every token is the top prediction."""
        import numpy as np

        off, lp = z["offsets"], z["lp"].astype(np.float64)
        hit = z["top_ids"][:, 0] == np.concatenate([np.array(r["marked"]) for r in rows])
        nats, top = [], []
        for o, r in zip(off, rows, strict=False):
            for a, b in r["sites"]:
                nats.append(-lp[o + a : o + b].sum())
                top.append(hit[o + a : o + b].all())
        nats = np.array(nats)
        return {"n_sites": len(nats), "site_nats": float(nats.mean()) if len(nats) else None,
                "site_p": float(np.exp(-nats).mean()) if len(nats) else None,
                "site_top1": float(np.mean(top)) if len(nats) else None, "marked_nll": float(-lp.mean())}  # fmt: skip

    # ---- one job
    def run(self, job: dict, root: str, force: bool = False) -> dict:
        import io
        import json
        import os
        import time

        import numpy as np
        import torch

        t0 = time.time()
        jid, obj, mark = job_id(job), job["objective"], job["mark"]
        d = f"{root}/{jid}"
        os.makedirs(f"{root}/_init", exist_ok=True)
        os.makedirs(d, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        self.log("job", jid)

        def save(name, compress=True, **arrays):
            buf = io.BytesIO()
            (np.savez_compressed if compress else np.savez)(buf, **arrays)
            with open(f"{d}/{name}", "wb") as f:
                f.write(buf.getvalue())

        def save_gen(name, rows):
            with open(f"{d}/{name}", "w") as f:
                f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)

        def once(path, write, mode):
            """A file shared by the jobs of a run: written whole, then renamed."""
            if not os.path.exists(path):
                tmp = f"{path}.{self.info['container']}.tmp"
                with open(tmp, mode) as f:
                    write(f)
                os.replace(tmp, path)

        def have(name):  # a base job only adds what is missing
            return not force and os.path.exists(f"{d}/{name}")

        def finish(rec):
            with open(f"{d}/job.json.tmp", "w") as f:
                json.dump(rec, f)
            os.replace(f"{d}/job.json.tmp", f"{d}/job.json")
            vol.commit()

        old = None
        if not force and os.path.exists(f"{d}/job.json"):
            with open(f"{d}/job.json") as f:
                old = json.load(f)
        here = {k: self.info[k] for k in ("gpu", "gpu_gb", "gpu_request", "billed_gpu", "container")}  # fmt: skip
        gen_settings = {"prefix": GEN_PREFIX, "new": GEN_NEW, "temperature": GEN_T, "seed": 7000 + job["seed"]}  # fmt: skip
        gen_rows = self.cut(self.rows(f"{CANON if obj in ('control', 'base') else mark}_gen"), job) if job.get("gen") else []  # fmt: skip
        gen_ver = "marked" if obj in ("read", "write") else "canon"
        if obj != "base" and old and old.get("status") == "done" and job.get("gen") and not old.get("gen"):  # fmt: skip
            # trained and scored before, without text: generate from the saved adapter, keep the rest
            self.restore(job, d)
            save_gen("gen.jsonl", self.generate(gen_rows, gen_ver, job["seed"]))
            self.off_adapter()
            old.update(gen=True, gen_settings=gen_settings,
                       gen_added={**here, "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})  # fmt: skip
            finish(old)
            self.log("done (text added to a finished job)", jid, old["gen_added"]["seconds"], "s")
            return {"job_id": jid, "seconds": old["gen_added"]["seconds"], "gen_only": True}

        rec = {**job, "job_id": jid, "status": "running", "n_trained": 0, "final_train_loss": None, "val_loss": None}  # fmt: skip
        quick = {}
        if obj == "base":
            self.off_adapter()
            if old:  # a later call adds marks: keep what is recorded
                quick = old.get("quick", {})
                rec["eval_marks"] = [*old.get("eval_marks", []), *(m for m in job["eval_marks"] if m not in old.get("eval_marks", []))]  # fmt: skip
                rec["gen"] = bool(old.get("gen")) or bool(job.get("gen"))
        else:
            tr = self.train(job)
            L = np.array(tr["losses"], np.float32)
            np.save(f"{d}/train_loss.npy", L)
            save("val_loss.npz", steps=np.array(tr["val_steps"], np.int32), loss=np.array(tr["val_losses"], np.float64))  # fmt: skip
            # rank 8 and 64: 34 MB and 268 MB of float32 that do not compress
            if tr["idx"] is None:
                save("adapter.npz", compress=False, val=tr["val"], rank=np.array(self.rank))
            else:
                save("adapter.npz", idx=tr["idx"], val=tr["val"], rank=np.array(1))
            tag = f"s{job['seed']}" if self.rank == 1 else f"r{self.rank}_s{job['seed']}"
            once(f"{root}/_init/theta_init_{tag}.npy", lambda f: np.save(f, tr["init"]), "wb")
            lay = f"_init/layout_r{self.rank}.json"
            once(f"{root}/{lay}", lambda f: json.dump(self.layout(), f), "w")
            rec.update(
                rank=self.rank, n_params=self.n_params, adapter_layout=lay,
                n_trained=len(tr["val"]), first_train_loss=float(L[:20].mean()), final_train_loss=float(L[-20:].mean()),
                last_step_loss=float(L[-1]), train_seconds=tr["train_seconds"], val_seconds=tr["val_seconds"],
                nonfinite_steps=tr["nonfinite_steps"], n_changed=tr["n_changed"], n_changed_outside=tr["n_changed_outside"],
                delta_norm=tr["delta_norm"], step_ms=tr["step_ms"], grad_norm_mean=float(np.nanmean(tr["gnorms"])),
                val_steps=tr["val_steps"], val_losses=tr["val_losses"], val_loss=tr["val_losses"][-1],
                steps=job.get("steps", STEPS), batch=job.get("batch", BATCH), clip=job.get("clip", CLIP),
            )  # fmt: skip
        t1 = time.time()
        if obj == "read":
            save("read_val.npz", **tr["read_val"])
            zt = self.score_read(self.cut(self.rows(f"read_{mark}_test"), job))
            save("read_test.npz", **zt)
            quick.update(self.quick_read(zt))
        elif obj == "write":
            test = self.cut(self.rows(f"{mark}_test"), job)
            zm = self.score_lm(test, "marked")
            save("lm_test_marked.npz", **zm)
            quick.update(self.quick_sites(zm, test))
        if obj != "base" or not have("lm_test_canon.npz"):
            zc = self.score_lm(self.cut(self.rows(f"{CANON}_test"), job), "canon")
            save("lm_test_canon.npz", **zc)
            quick["canon_nll"] = float(-zc["lp"].mean(dtype=np.float64))
        if obj == "base":
            for m in job["eval_marks"]:
                rows_m = self.cut(self.rows(f"{m}_test"), job)
                if not have(f"lm_test_marked__{m}.npz"):
                    zm = self.score_lm(rows_m, "marked")
                    save(f"lm_test_marked__{m}.npz", **zm)
                    quick[m] = self.quick_sites(zm, rows_m)
                if not have(f"read_test__{m}.npz"):
                    zt = self.score_read(self.cut(self.rows(f"read_{m}_test"), job))
                    save(f"read_test__{m}.npz", **zt)
                    quick.setdefault(m, {}).update(self.quick_read(zt))
        t2 = time.time()
        if job.get("gen"):
            if obj != "base" or not have("gen.jsonl"):
                save_gen("gen.jsonl", self.generate(gen_rows, gen_ver, job["seed"]))
            for m in job["eval_marks"] if obj == "base" else []:
                if not have(f"gen_marked__{m}.jsonl"):
                    save_gen(f"gen_marked__{m}.jsonl", self.generate(self.cut(self.rows(f"{m}_gen"), job), "marked", job["seed"]))  # fmt: skip
        self.off_adapter()
        rec.update(
            status="done", seconds=round(time.time() - t0, 1), score_seconds=round(t2 - t1, 1), gen_seconds=round(time.time() - t2, 1),
            **here, run=self.info["run"], data=self.info["data"], data_sha=self.info.get("data_sha"),
            peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1), quick=quick,
            checkpoint_info={k: self.info[k] for k in ("repo", "revision", "sha", "torch", "transformers", "weights_from")},
            gen_settings=gen_settings if rec.get("gen") else None, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
        )  # fmt: skip
        # a base job done in pieces: its seconds add up in the record (they are what is paid for)
        this = rec["seconds"]
        if obj == "base" and old:
            rec["seconds"] = round(this + old.get("seconds", 0), 1)
        finish(rec)
        self.log("done", jid, {k: rec[k] for k in ("seconds", "final_train_loss", "val_loss", "peak_gb")}, quick if obj != "base" else "")  # fmt: skip
        return {**{k: rec.get(k) for k in ("job_id", "train_seconds", "final_train_loss", "val_loss", "quick", "gpu", "n_changed", "n_changed_outside")}, "seconds": this}  # fmt: skip


def _work(batch: dict) -> dict:
    """batch: {run, data (folder under /work/data), data_sha, ckpt {key, repo, revision, sha},
    jobs [...], gpu_request, force}"""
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

    data_dir = f"/work/data/{batch['data']}"
    if batch.get("data_sha"):  # the data on the Volume is the data the driver planned with
        with open(f"{data_dir}/MANIFEST.json") as f:
            seen = json.load(f)["sha"]
        assert seen == batch["data_sha"], f"data on the Volume is {seen}, the driver expects {batch['data_sha']}"  # fmt: skip
    todo = [j for j in batch["jobs"] if batch.get("force") or not _done(root, j)]
    out = {"container": cid, "ckpt": ck["key"], "run": batch["run"], "gpu_request": batch.get("gpu_request"),
           "skipped": [job_id(j) for j in batch["jobs"] if j not in todo], "jobs": {}, "errors": {}}  # fmt: skip
    log("start", ck["key"], f"{len(todo)} jobs to do, {len(out['skipped'])} already done")
    if todo:
        import torch

        model, info = _load(ck, log)
        info.update(gpu_request=batch.get("gpu_request"), run=batch["run"], data=batch["data"],
                    data_sha=batch.get("data_sha"), container=cid)  # fmt: skip
        info["billed_gpu"] = billed_gpu(info["gpu"], info["gpu_gb"], info["gpu_request"])
        out["info"] = info
        tr = _Trainer(model, info, data_dir, log)
        for job in todo:
            try:
                out["jobs"][job_id(job)] = tr.run(job, root, force=bool(batch.get("force")))
            except Exception as e:  # noqa: BLE001  (one failed job does not stop the container's other jobs)
                log("FAILED", job_id(job), traceback.format_exc())
                out["errors"][job_id(job)] = repr(e)[:1000]
                tr.off_adapter()
                torch.cuda.empty_cache()
    out["total_s"] = round(time.time() - t0, 1)
    with open(f"{root}/_containers/{cid}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    log("finished", out["total_s"], "s", f"{len(out['jobs'])} done, {len(out['errors'])} failed")
    return out


COMMON = {
    "image": image,
    "volumes": {"/work": vol, "/e26": vol26},
    "timeout": 3 * 3600,
    "single_use_containers": True,  # a fresh container per call (E21: a broken container emptied the queue)
    "cpu": 2,
    "memory": 24576,
    "retries": modal.Retries(max_retries=1, backoff_coefficient=1.0, initial_delay=10.0),
}
# what `work` asks for, in order of preference; the driver uses the same list to price a job
# (E26, measured 2 Dec, dollars per job: H100 about 0.21, B200 about 0.25 and 1.6 times as fast, L40S 0.27,
# A100-80GB 0.32; an H200 is an H100 at a higher price). `main` goes wide (150 to 200 containers at once), so
# the two dearer fast types take whatever does not get an H100 at once; L40S and A100 are left out (slower and dearer)
GPU_MAIN = ["H100", "B200", "H200"]


@app.function(gpu=GPU_MAIN, max_containers=300, **COMMON)
def work(batch: dict) -> dict:
    return _work(batch)


# single-type functions: a way around a type that is short, and for timing on one known type
@app.function(gpu="H100", max_containers=100, **COMMON)
def work_h100(batch: dict) -> dict:
    return _work(batch)


@app.function(gpu="H200", max_containers=100, **COMMON)
def work_h200(batch: dict) -> dict:
    return _work(batch)


@app.function(gpu="B200", max_containers=100, **COMMON)
def work_b200(batch: dict) -> dict:
    return _work(batch)


@app.function(gpu="A100-80GB", max_containers=100, **COMMON)
def work_a100(batch: dict) -> dict:
    return _work(batch)


GPU_OF = {"work": GPU_MAIN, "work_h100": ["H100"], "work_h200": ["H200"], "work_b200": ["B200"], "work_a100": ["A100-80GB"]}  # fmt: skip
