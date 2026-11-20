"""E14 (ICFT): train k randomly chosen parameters of a rank-1 attention LoRA, self-hosted.

Plain Hugging Face transformers on one Modal H200 per container, weights in bf16, token ids in and
log-probabilities out (nothing on the remote side tokenizes). The method is the parameter-
constrained fine-tuning of the paper draft "Chain-of-Thought Controllability Evaluations are
Underelicited" (there called PCFT, "information-constrained fine-tuning" after Donoway et al.):

  * a rank-1 LoRA with alpha = 1 on the attention projections q, k, v, o of every layer. In this
    architecture 48 of 64 layers are gated-delta-net layers whose q, k and v are the three row
    blocks of one fused matrix (`in_proj_qkv`) with output `out_proj`; the other 16 are ordinary
    attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`). Each of the four projections gets its own
    rank-1 update B A (A: 1 x d_in, PEFT's uniform(-1/sqrt(d_in), 1/sqrt(d_in)) init; B: d_out x 1,
    zeros). 2,424,832 LoRA parameters in all for Qwen3.8-27B.
  * k of those parameters, chosen uniformly at random, are trained; every other number in the
    model, the rest of the LoRA included, is frozen (gradient masked before clipping).
  * AdamW without weight decay, constant learning rate 3 / sqrt(k) (3e-3 for the unmasked LoRA),
    no warmup, batch 16, gradient clipping at 1.0, loss = cross-entropy on the one answer token.

    modal deploy validation/modal_e14.py          # scales to zero; driver: experiments/e14_run.py
    modal app stop split-tokens_individual_e14-icft_kill-2026-11-30
"""

import modal

KILL = "kill-2026-11-30"
PREFIX = "split-tokens_individual"
APP_NAME = f"{PREFIX}_e14-icft_{KILL}"
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-11-30"}
PAD = 248044  # <|endoftext|>; right padding only, never seen by real positions

app = modal.App(APP_NAME, tags=TAGS)
weights = modal.Volume.from_name("split-tokens_individual_hf-cache_kill-2026-11-25")  # read only
work = modal.Volume.from_name(APP_NAME, create_if_missing=True)  # /data (inputs), /runs (outputs)
image = (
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
            "HF_HOME": "/cache/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


@app.cls(
    image=image,
    gpu="H200",
    volumes={"/cache": weights, "/work": work},
    scaledown_window=120,
    timeout=6 * 3600,
    startup_timeout=3600,
    max_containers=8,
)
class ICFT:
    model: str = modal.parameter()

    @modal.enter()
    def load(self):
        import time

        import torch
        import transformers

        t0 = time.time()
        cfg = transformers.AutoConfig.from_pretrained(self.model)
        cls = getattr(transformers, cfg.architectures[0])
        self.m = cls.from_pretrained(self.model, dtype=torch.bfloat16, device_map={"": 0})
        self.m.eval()
        self.m.requires_grad_(False)
        self.dev = torch.device("cuda:0")
        self.files = {}
        self.on = False  # LoRA hooks active?
        self.theta = None
        # ---- LoRA slots: (name, A range, B range) in one flat parameter vector
        self.slots, off = [], 0
        for name, mod in self.m.model.language_model.layers.named_modules():
            path = name.split(".")
            leaf = path[-1]
            if "linear_attn" in path and leaf == "in_proj_qkv":
                p = self.m.model.language_model.layers.get_submodule(".".join(path[:-1]))
                outs = [("in_proj_q", p.key_dim), ("in_proj_k", p.key_dim), ("in_proj_v", p.value_dim)]  # fmt: skip
            elif ("linear_attn" in path and leaf == "out_proj") or ("self_attn" in path and leaf in ("q_proj", "k_proj", "v_proj", "o_proj")):  # fmt: skip
                outs = [(leaf, mod.out_features)]
            else:
                continue
            assert sum(d for _, d in outs) == mod.out_features and mod.bias is None
            group = []
            for nm, d_out in outs:
                s = {"name": ".".join([*path[:-1], nm]), "a": (off, off + mod.in_features), "b": (off + mod.in_features, off + mod.in_features + d_out)}  # fmt: skip
                off = s["b"][1]
                group.append(s)
                self.slots.append(s)
            mod.register_forward_hook(self._hook(group))
        self.n_params = off
        self.meta = {
            "model": self.model,
            "arch": cfg.architectures[0],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "lora_slots": len(self.slots),
            "lora_params": self.n_params,
            "load_sec": round(time.time() - t0, 1),
        }
        print("loaded", self.meta, flush=True)

    def _hook(self, group):
        import torch

        def hook(mod, inp, out):
            if not self.on:
                return None
            th = self.theta
            a = torch.stack([th[s["a"][0] : s["a"][1]] for s in group])  # [n, d_in], float32
            h = torch.nn.functional.linear(inp[0].float(), a)  # [..., n]
            delta = torch.cat([h[..., j : j + 1] * th[s["b"][0] : s["b"][1]] for j, s in enumerate(group)], -1)  # fmt: skip
            return out + delta.to(out.dtype)  # alpha / r = 1

        return hook

    def _init_theta(self, seed: int):
        """PEFT's LoRA init: A ~ kaiming_uniform(a=sqrt(5)) = U(-1/sqrt(d_in), 1/sqrt(d_in)), B = 0."""
        import torch

        g = torch.Generator().manual_seed(seed)
        th = torch.zeros(self.n_params)
        for s in self.slots:
            d = s["a"][1] - s["a"][0]
            th[s["a"][0] : s["a"][1]] = (torch.rand(d, generator=g) * 2 - 1) / d**0.5
        return th

    def _mask_idx(self, k, seed: int):
        """k parameter indices, uniform without replacement; a smaller k is a prefix of a larger."""
        import torch

        if k == "full":
            return torch.arange(self.n_params)
        g = torch.Generator().manual_seed(10_000 + seed)
        return torch.randperm(self.n_params, generator=g)[: int(k)]

    def _data(self, name: str):
        import gzip
        import json

        if name not in self.files:
            work.reload()
            with gzip.open(f"/work/data/{name}", "rt") as f:
                self.files[name] = json.load(f)
        return self.files[name]

    def _last_logprobs(self, seqs, cand):
        """Log-softmax (float32, full vocabulary) after the last id of each sequence, at `cand`
        [n_seqs, c]. The unembedding is applied at the last position only."""
        import torch

        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), PAD, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        h = self.m.model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev)).last_hidden_state  # fmt: skip
        last = h[torch.arange(len(seqs), device=self.dev), mask.sum(1).to(self.dev) - 1]
        lp = self.m.lm_head(last).float().log_softmax(-1)
        return lp.gather(1, torch.tensor(cand, device=self.dev))

    def _chunks(self, lens, budget):
        """Index chunks (shortest first) with chunk size x longest member <= budget tokens."""
        order = sorted(range(len(lens)), key=lambda i: lens[i])
        out, cur = [], []
        for i in order:
            if cur and (len(cur) + 1) * lens[i] > budget:
                out.append(cur)
                cur = []
            cur.append(i)
        return [*out, cur] if cur else out

    def _score(self, items, budget=12000):
        """Scoring jobs -> [[logP(live), logP(replay)] on the pos side, same on the neg side] per
        job. Both sides of a job are always in the same batch."""
        import torch

        out = [None] * len(items)
        lens = [max(len(x["pos"]), len(x["neg"])) for x in items]
        with torch.inference_mode():
            for ch in self._chunks(lens, budget // 2):
                seqs = [items[i][side] for i in ch for side in ("pos", "neg")]
                cand = [items[i]["c"] for i in ch for _ in range(2)]
                lp = self._last_logprobs(seqs, cand).cpu().tolist()
                for j, i in enumerate(ch):
                    out[i] = [lp[2 * j], lp[2 * j + 1]]
        return out

    @staticmethod
    def _acc(lps):
        """(single-context accuracy, within-pair accuracy) of scoring results; ties count half."""
        half = lambda x: 1.0 if x > 0 else 0.5 if x == 0 else 0.0
        sp = [p[0] - p[1] for p, _ in lps]
        sn = [n[0] - n[1] for _, n in lps]
        m = max(1, len(lps))
        return (sum(half(a) + half(-b) for a, b in zip(sp, sn)) / (2 * m), sum(half(a - b) for a, b in zip(sp, sn)) / m)  # fmt: skip

    def _set_adapter(self, name):
        """Load a saved adapter (None = base model)."""
        import torch

        if name is None:
            self.on, self.theta = False, None
            return
        work.reload()
        ad = torch.load(f"/work/runs/{name}/adapter.pt")
        th = self._init_theta(ad["init_seed"])
        th[ad["idx"]] = ad["values"]
        self.theta, self.on = th.to(self.dev), True

    @modal.method()
    def info(self) -> dict:
        return self.meta

    @modal.method()
    def run(self, cfg: dict) -> dict:
        """Train one configuration and score it. Idempotent: a finished run is read back from the
        Volume. cfg: name, train_file, n (examples), k (int or "full"), lr, steps, batch, clip,
        seed, evals [file names], val_file, val_at [steps], chunk_tokens, force."""
        import gzip
        import json
        import os
        import random
        import time

        import torch

        out_dir = f"/work/runs/{cfg['name']}"
        work.reload()
        if os.path.exists(f"{out_dir}/result.json.gz") and not cfg.get("force"):
            with gzip.open(f"{out_dir}/result.json.gz", "rt") as f:
                return json.load(f)
        t0 = time.time()
        data = self._data(cfg["train_file"])
        qs, stages = data["questions"], data["stages"]
        per_stage = cfg["n"] // (2 * len(stages))
        assert per_stage >= 1 and all(len(s["units"]) >= per_stage for s in stages)
        stages = [{"name": s["name"], "units": s["units"][:per_stage]} for s in stages]
        seed, steps, batch = cfg["seed"], cfg["steps"], cfg["batch"]
        rng = random.Random(f"e14-run-{seed}")
        init = self._init_theta(seed)
        idx = self._mask_idx(cfg["k"], seed)
        gmask = torch.zeros(self.n_params)
        gmask[idx] = 1.0
        gmask = gmask.to(self.dev)
        self.theta = torch.nn.Parameter(init.clone().to(self.dev))
        self.on = True
        opt = torch.optim.AdamW([self.theta], lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)  # fmt: skip
        budget = cfg.get("chunk_tokens", 1200)  # tokens per backward pass (activation memory)
        queues = [[] for _ in stages]
        log, val_log = [], []
        torch.cuda.reset_peak_memory_stats()

        def validate(step):
            if cfg.get("val_file"):
                acc, pair = self._acc(self._score(self._data(cfg["val_file"])))
                val_log.append({"step": step, "acc": acc, "paired": pair, "sec": round(time.time() - t0, 1)})  # fmt: skip
                print(cfg["name"], "val", val_log[-1], flush=True)

        for step in range(1, steps + 1):
            si = min(len(stages) - 1, (step - 1) * len(stages) // steps)
            seqs, tgt, rows = [], [], []
            for _ in range(batch // 2):
                if not queues[si]:
                    queues[si] = rng.sample(stages[si]["units"], len(stages[si]["units"]))
                u = queues[si].pop()
                qid = rng.choice(sorted(qs)) if qs else None
                for ex in u:
                    if "c" in ex:  # the question is already in the ids; c = [live id, replay id]
                        seqs.append(ex["ids"])
                        tgt.append(ex["c"][0] if ex["live"] else ex["c"][1])
                        rows.append([ex["id"], ex["side"], ex.get("qid"), ex["live"]])
                        continue
                    seqs.append(ex["ids"] + qs[qid]["suffix_ids"])
                    tgt.append(qs[qid]["live_id"] if ex["live"] else qs[qid]["replay_id"])
                    rows.append([ex["id"], ex["side"], qid, ex["live"]])
            lps = [0.0] * len(seqs)
            for ch in self._chunks([len(s) for s in seqs], budget):
                lp = self._last_logprobs([seqs[i] for i in ch], [[tgt[i]] for i in ch])[:, 0]
                (-lp.sum() / len(seqs)).backward()
                for i, v in zip(ch, lp.detach().cpu().tolist()):
                    lps[i] = v
            self.theta.grad.mul_(gmask)
            gnorm = float(torch.nn.utils.clip_grad_norm_([self.theta], cfg["clip"]))
            opt.step()
            opt.zero_grad(set_to_none=False)
            rec = {"step": step, "stage": stages[si]["name"], "loss": -sum(lps) / len(lps), "acc": sum(v > -0.6931 for v in lps) / len(lps), "grad_norm": gnorm, "sec": round(time.time() - t0, 1), "rows": rows, "lp": [round(v, 4) for v in lps]}  # fmt: skip
            log.append(rec)
            if step % 20 == 0 or step == 1:
                print(cfg["name"], {k: v for k, v in rec.items() if k not in ("rows", "lp")}, flush=True)  # fmt: skip
            if step in cfg.get("val_at", []):
                validate(step)
        train_sec = time.time() - t0
        self.theta.requires_grad_(False)
        final = self.theta.detach().cpu()
        delta = (final - init)[idx]
        # ---- fit on (a sample of) the training examples, with their training labels
        fit_rng = random.Random(f"e14-fit-{seed}")
        fit = []
        for s in stages:
            for u in fit_rng.sample(s["units"], min(len(s["units"]), cfg.get("fit_units", 64))):
                if "c" in u[0]:
                    fit.append({"stage": s["name"], "ids": [u[0]["id"], u[1]["id"]], "labels": [u[0]["live"], u[1]["live"]], "pos": u[0]["ids"], "neg": u[1]["ids"], "c": u[0]["c"]})  # fmt: skip
                    continue
                q = qs[fit_rng.choice(sorted(qs))]
                fit.append({"stage": s["name"], "ids": [u[0]["id"], u[1]["id"]], "labels": [u[0]["live"], u[1]["live"]], "pos": u[0]["ids"] + q["suffix_ids"], "neg": u[1]["ids"] + q["suffix_ids"], "c": [q["live_id"], q["replay_id"]]})  # fmt: skip
        fit_lp = self._score(fit)
        fit_rows = [{"stage": f["stage"], "ids": f["ids"], "labels": f["labels"], "lp": lp} for f, lp in zip(fit, fit_lp)]  # fmt: skip
        evals = {name: self._score(self._data(name)) for name in cfg.get("evals", [])}
        os.makedirs(out_dir, exist_ok=True)
        torch.save({"init_seed": seed, "k": cfg["k"], "idx": idx, "values": final[idx], "cfg": cfg}, f"{out_dir}/adapter.pt")  # fmt: skip
        result = {
            "cfg": cfg,
            "meta": self.meta,
            "n_trainable": len(idx),
            "n_units_per_stage": per_stage,
            "train_log": log,
            "val_log": val_log,
            "fit": fit_rows,
            "evals": evals,
            "summary": {name: self._acc(v) for name, v in evals.items()},
            "delta_abs_mean": float(delta.abs().mean()),
            "delta_norm": float(delta.norm()),
            "n_moved": int((delta != 0).sum()),
            "train_sec": round(train_sec, 1),
            "total_sec": round(time.time() - t0, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            "adapter": f"modal-volume://{APP_NAME}/runs/{cfg['name']}/adapter.pt",
        }
        with gzip.open(f"{out_dir}/result.json.gz", "wt") as f:
            json.dump(result, f)
        work.commit()
        self.on, self.theta = False, None
        print(cfg["name"], "done", result["summary"], result["total_sec"], flush=True)
        return result

    @modal.method()
    def evaluate(self, adapter: str | None, evals: list[str]) -> dict:
        """Score a saved adapter (None = the untrained base model) on scoring-job files."""
        self._set_adapter(adapter)
        out = {name: self._score(self._data(name)) for name in evals}
        self._set_adapter(None)
        return out

    @modal.method()
    def greedy(self, adapter: str | None, prompts: list[list[int]], max_new_tokens: int = 48, stop_ids: tuple = (248046, 248044)) -> list[list[int]]:  # fmt: skip
        """Greedy continuations (argmax of float32 log-softmax), no KV cache: every step re-reads
        the whole prefix, batched by length. Returns the new ids, stop id included if hit."""
        import torch

        self._set_adapter(adapter)
        outs = [[] for _ in prompts]
        live = list(range(len(prompts)))
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                if not live:
                    break
                seqs = {i: prompts[i] + outs[i] for i in live}
                for ch in self._chunks([len(seqs[i]) for i in live], 12000):
                    ix = [live[j] for j in ch]
                    n = max(len(seqs[i]) for i in ix)
                    ids = torch.full((len(ix), n), PAD, dtype=torch.long)
                    mask = torch.zeros((len(ix), n), dtype=torch.long)
                    for r, i in enumerate(ix):
                        ids[r, : len(seqs[i])] = torch.tensor(seqs[i])
                        mask[r, : len(seqs[i])] = 1
                    h = self.m.model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev)).last_hidden_state  # fmt: skip
                    last = h[torch.arange(len(ix), device=self.dev), mask.sum(1).to(self.dev) - 1]
                    nxt = self.m.lm_head(last).float().log_softmax(-1).argmax(-1).cpu().tolist()
                    for i, t in zip(ix, nxt):
                        outs[i].append(t)
                live = [i for i in live if outs[i][-1] not in stop_ids]
        self._set_adapter(None)
        return outs
