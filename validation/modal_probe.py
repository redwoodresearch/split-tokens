"""E5 on Modal: residual-stream activations of several tokenisations of the same conversation at
chosen token positions, and probe fitting next to the data (nothing heavy runs on the laptop).

Token ids go straight into `model(input_ids=...)`, exactly as in validation/modal_hf.py, whose
image and Volume (public weights already downloaded) are reused. E5 writes only under /cache/e5.

    modal deploy validation/modal_probe.py      # scales to zero when idle
    uv run experiments/e5_run.py ...            # the driver (extract / dupcheck / analyze / steer)
    modal app stop split-tokens_individual_e5-probes_kill-2026-11-25

Layout in the Volume, per run (`<model slug>_<dtype>`):
    e5/<run>/header.json                   variants, positions, layers, candidate answer ids
    e5/<run>/acts/L<layer>/shard_<i>.npy   [n_conv, n_variant, n_position, d_model]
                                           float16 for a bf16 model (exact), float32 for float32
    e5/<run>/aux/shard_<i>.npz             ids, split, token index of every position, answer
                                           logits, per-token distance to the replay activations
    e5/<run>/analysis/<tag>/L<layer>.npz   probe weights and per-pair test scores
"""

import modal

KILL = "kill-2026-11-25"
PREFIX = "split-tokens_individual"
APP_NAME = f"{PREFIX}_e5-probes_{KILL}"
VOLUME_NAME = f"{PREFIX}_hf-cache_{KILL}"  # the validation Volume: weights under /cache/hf
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-11-25"}
PAD = 248044  # <|endoftext|>
REPLAY = "replay"
DECAY = ("native", "placebo", "split", "char")  # variants compared token by token with replay

app = modal.App(APP_NAME, tags=TAGS)
cache = modal.Volume.from_name(VOLUME_NAME)
image = (  # identical to validation/modal_hf.py, so the cached image is reused
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers==5.23.0",
        "accelerate",
        "safetensors",
        "numpy",
        "huggingface_hub[hf_xet]",
    )
    .env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.cls(
    image=image,
    gpu="H200",
    volumes={"/cache": cache},
    scaledown_window=120,
    timeout=3 * 3600,
    startup_timeout=3600,
    max_containers=2,
)
class Probe:
    model: str = modal.parameter()
    dtype: str = modal.parameter(default="bfloat16")

    @modal.enter()
    def load(self):
        import torch
        import transformers

        cfg = transformers.AutoConfig.from_pretrained(self.model)
        cls = getattr(transformers, cfg.architectures[0])
        self.m = cls.from_pretrained(
            self.model, dtype=getattr(torch, self.dtype), device_map="auto"
        )
        self.m.eval()
        self.dev = self.m.get_input_embeddings().weight.device
        self.meta = {
            "model": self.model,
            "dtype": self.dtype,
            "arch": cfg.architectures[0],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "n_gpu": torch.cuda.device_count(),
            "d_model": self.m.get_input_embeddings().weight.shape[1],
        }
        print("loaded", self.meta)

    def _forward(self, seqs):
        """Right-padded batch -> model output with all hidden states (causal model: real
        positions never see the padding)."""
        import torch

        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), PAD, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        with torch.inference_mode():
            return self.m(
                input_ids=ids.to(self.dev),
                attention_mask=mask.to(self.dev),
                output_hidden_states=True,
            )

    @staticmethod
    def _batches(lengths, rows_per, budget):
        """Greedy batches of consecutive items (sorted by length by the caller) such that
        rows * longest sequence <= budget tokens."""
        out, cur = [], []
        for i, n in enumerate(lengths):
            if cur and (len(cur) + 1) * rows_per * n > budget:
                out.append(cur)
                cur = []
            cur.append(i)
        return out + ([cur] if cur else [])

    def _budget(self):
        return 9000 if self.dtype == "bfloat16" else 4000  # tokens per batch

    @modal.method()
    def info(self, seq: list[int], cand: list[int]) -> dict:
        """Model facts + whether hidden_states[-1] is what the unembedding reads (then the answer
        margin is exactly linear in the last-layer activation) + unembedding rows of `cand`."""
        import torch

        torch.set_grad_enabled(False)  # grad mode is per thread, so every method sets it
        res = self._forward([seq])
        hs = res.hidden_states
        out = dict(self.meta, n_hidden_states=len(hs))
        head = self.m.get_output_embeddings()
        again = head(hs[-1][0, -1])
        out["lm_head_of_last_hidden_max_abs_diff"] = float((again - res.logits[0, -1]).abs().max())
        out["unembed"] = head.weight[cand].float().cpu().numpy()
        out["norm_by_layer"] = [float(h[0, -1].float().norm()) for h in hs]
        out["n_blocks"] = len(self.m.model.language_model.layers)  # the path `steer` hooks
        return out

    @modal.method()
    def extract(
        self,
        run: str,
        shard: int,
        items: list[dict],
        header: dict,
        kmax: int = 256,
    ) -> dict:
        """One shard of conversations. Every variant of a conversation is in the SAME batch as
        its replay ids (same padded length, same batch shape), so differences between variants
        are never due to batch shape. "rerun" = the replay ids again in batches of another shape
        (numerical noise floor of the pipeline). Writes the shard to the Volume and returns the
        small things (answer logits, counters)."""
        import json
        import os
        import time

        import numpy as np
        import torch

        t0 = time.time()
        torch.set_grad_enabled(False)
        variants, layers, cand = header["variants"], header["layers"], header["cand_ids"]
        fwd = [v for v in variants if v != "rerun"]
        n, P, L, V = len(items), len(header["positions"]), len(layers), len(variants)
        store = np.float16 if self.dtype == "bfloat16" else np.float32
        acts = np.zeros((L, n, V, P, self.meta["d_model"]), store)
        pos = np.full((n, V, P), -1, np.int32)
        logit = np.full((n, V, len(cand)), np.nan, np.float32)  # raw logits at the last position
        logp = np.full((n, V, len(cand)), np.nan, np.float32)  # log-softmax over the vocabulary
        dl2 = np.full((n, len(DECAY), L, kmax), np.nan, np.float32)  # |x - x_replay| / |x_replay|
        dcos = np.full((n, len(DECAY), L, kmax), np.nan, np.float32)  # 1 - cos(x, x_replay)
        lossy, max_abs, n_tok = 0, 0.0, 0

        def grab(h, b, idx):  # row b at token indices idx, layer grid -> [L, len(idx), d]
            return torch.stack([h[k][b, idx] for k in layers])

        def keep(i, vi, v, h, b, logits):
            nonlocal lossy, max_abs
            ids = items[i]["variants"][REPLAY if v == "rerun" else v]
            p = torch.tensor(items[i]["pos"][REPLAY if v == "rerun" else v])
            a = grab(h, b, p.clamp(min=0).to(self.dev)).float()
            a[:, (p < 0).to(self.dev)] = 0
            max_abs = max(max_abs, float(a.abs().max()))
            if store is np.float16:
                lossy += int((a.half().float() != a).sum())
            acts[:, i, vi] = a.cpu().numpy().astype(store)
            pos[i, vi] = p.numpy()
            lg = logits[b, len(ids) - 1].float()
            logit[i, vi] = lg[cand].cpu().numpy()
            logp[i, vi] = lg.log_softmax(-1)[cand].cpu().numpy()

        order = sorted(range(n), key=lambda i: len(items[i]["variants"][REPLAY]))
        lens = [len(items[i]["variants"][REPLAY]) + 8 for i in order]
        for batch in self._batches(lens, len(fwd), self._budget()):
            rows = [(order[j], v) for j in batch for v in fwd if items[order[j]]["variants"].get(v)]
            res = self._forward([items[i]["variants"][v] for i, v in rows])
            h, at = res.hidden_states, {iv: b for b, iv in enumerate(rows)}
            n_tok += sum(len(items[i]["variants"][v]) for i, v in rows)
            for b, (i, v) in enumerate(rows):
                keep(i, variants.index(v), v, h, b, res.logits)
                if v in DECAY:  # every token from the last differing one to the end, vs replay
                    va, ra = items[i]["align"][v]
                    k = min(len(items[i]["variants"][v]) - (va - 1), kmax)
                    x = grab(h, b, slice(va - 1, va - 1 + k)).double()
                    y = grab(h, at[(i, REPLAY)], slice(ra - 1, ra - 1 + k)).double()
                    d = DECAY.index(v)
                    dl2[i, d, :, :k] = ((x - y).norm(dim=-1) / y.norm(dim=-1)).cpu().numpy()
                    cos = torch.nn.functional.cosine_similarity(x, y, dim=-1)
                    dcos[i, d, :, :k] = (1 - cos).cpu().numpy()
            del res, h
        if "rerun" in variants:
            rev = order[::-1]
            rlens = [len(items[i]["variants"][REPLAY]) + 8 for i in rev]
            for batch in self._batches(rlens, 1, int(self._budget() * 0.6)):
                idx = [rev[j] for j in batch]
                res = self._forward([items[i]["variants"][REPLAY] for i in idx])
                n_tok += sum(len(items[i]["variants"][REPLAY]) for i in idx)
                for b, i in enumerate(idx):
                    keep(i, variants.index("rerun"), "rerun", res.hidden_states, b, res.logits)
                del res
        base = f"/cache/e5/{run}"
        os.makedirs(f"{base}/aux", exist_ok=True)
        for li, k in enumerate(layers):
            os.makedirs(f"{base}/acts/L{k:02d}", exist_ok=True)
            np.save(f"{base}/acts/L{k:02d}/shard_{shard:04d}.npy", acts[li])
        np.savez(
            f"{base}/aux/shard_{shard:04d}.npz",
            ids=np.array([it["id"] for it in items]),
            test=np.array([it["split"] == "test" for it in items]),
            pos=pos,
            logit=logit,
            logp=logp,
            dl2=dl2,
            dcos=dcos,
        )
        with open(f"{base}/header.json", "w") as f:
            json.dump(dict(header, **self.meta, store=store.__name__, kmax=kmax), f)
        cache.commit()
        out = {
            "shard": shard,
            "n": n,
            "seconds": time.time() - t0,
            "tokens": n_tok,
            "fp16_lossy_elements": lossy,
            "max_abs_activation": max_abs,
            "ids": [it["id"] for it in items],
            "logit": logit,
            "logp": logp,
        }
        print({k: v for k, v in out.items() if k not in ("ids", "logit", "logp")})
        return out

    @modal.method()
    def dupcheck(self, seqs: list[list[int]], cand: list[int]) -> dict:
        """Identical-conversation null: native ids == replay ids, so "native" and "replay" are
        the same ids run twice. (1) Twice in the same batch: every hidden state at every layer
        and real position must be bit-identical. (2) Once more in a batch of another shape:
        the pipeline's numerical noise (relative L2 per layer, answer-logit difference)."""
        import numpy as np
        import torch

        torch.set_grad_enabled(False)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        lens = [len(seqs[i]) + 8 for i in order]
        first, same = {}, {"elements": 0, "differ": 0, "max_abs": 0.0, "logit_max_abs": 0.0}
        for batch in self._batches(lens, 2, self._budget()):
            idx = [order[j] for j in batch]
            res = self._forward([seqs[i] for i in idx for _ in range(2)])
            for b, i in enumerate(idx):
                n = len(seqs[i])
                h = torch.stack([x[2 * b : 2 * b + 2, :n] for x in res.hidden_states])  # [L,2,n,d]
                same["elements"] += h[:, 0].numel()
                same["differ"] += int((h[:, 0] != h[:, 1]).sum())
                same["max_abs"] = max(same["max_abs"], float((h[:, 0] - h[:, 1]).abs().max()))
                lg = res.logits[2 * b : 2 * b + 2, n - 1].float()
                same["logit_max_abs"] = max(
                    same["logit_max_abs"], float((lg[0] - lg[1]).abs().max())
                )
                first[i] = (h[:, 0].float().cpu(), lg[0, cand].cpu())
            del res
        rel, frac, dlogit = [], [], []
        rev = order[::-1]
        for batch in self._batches([len(seqs[i]) + 8 for i in rev], 1, int(self._budget() * 0.6)):
            idx = [rev[j] for j in batch]
            res = self._forward([seqs[i] for i in idx])
            for b, i in enumerate(idx):
                n = len(seqs[i])
                h = torch.stack([x[b, :n] for x in res.hidden_states]).float().cpu()  # [L, n, d]
                h0, lg0 = first[i]
                rel.append(((h - h0).norm(dim=-1) / h0.norm(dim=-1)).mean(1).numpy())
                frac.append((h != h0).float().mean(dim=(1, 2)).numpy())
                dlogit.append((res.logits[b, n - 1].float()[cand].cpu() - lg0).numpy())
            del res
        return {
            "n": len(seqs),
            "same_batch": same,
            "other_batch_rel_l2_by_layer": np.stack(rel),  # [n, n_hidden_states], mean over tokens
            "other_batch_frac_elements_differ_by_layer": np.stack(frac),
            "other_batch_logit_diff": np.stack(dlogit),  # [n, len(cand)]
        }

    @modal.method()
    def steer(
        self,
        seqs: list[list[int]],
        layer: int,
        direction: list[float],
        alphas: list[float],
        positions: list[list[int]],
        cand: list[int],
    ):
        """Add alpha * direction to the output of block `layer` (= hidden_states[layer]) at the
        given token indices of each sequence; return the raw logits of `cand` at the last
        position: float32 [n_seq, n_alpha, len(cand)]. alpha = 0 is the unmodified model."""
        import numpy as np
        import torch

        torch.set_grad_enabled(False)
        vec = torch.tensor(direction, device=self.dev)
        block = self.m.model.language_model.layers[layer - 1]
        out = np.zeros((len(seqs), len(alphas), len(cand)), np.float32)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for batch in self._batches([len(seqs[i]) + 8 for i in order], 1, self._budget()):
            idx = [order[j] for j in batch]
            for ai, alpha in enumerate(alphas):

                def hook(_mod, _inp, output, alpha=alpha, idx=idx):
                    h = output[0] if isinstance(output, tuple) else output
                    for b, i in enumerate(idx):
                        h[b, positions[i]] += (alpha * vec).to(h.dtype)
                    return output

                handle = block.register_forward_hook(hook)
                try:
                    res = self._forward([seqs[i] for i in idx])
                finally:
                    handle.remove()
                for b, i in enumerate(idx):
                    out[i, ai] = res.logits[b, len(seqs[i]) - 1].float()[cand].cpu().numpy()
                del res
        return out


# ----------------------------------------------------------------------------- probes

CONTRASTS = ("natural", "placebo", "split", "char", "rerun")  # each: that variant vs replay
VARIANT_OF = {"natural": "native"}
PROBES = ("lr", "plr", "dom")


def _fit(X, Y, lam, intercept, max_iter=150):
    """L2-regularised logistic regression, one model per column of Y (labels in {0,1}):
    minimise mean BCE(X w + b, y) + lam/2 |w|^2. Full-batch L-BFGS on all columns at once."""
    import torch

    W = torch.zeros(X.shape[1], Y.shape[1], device=X.device, requires_grad=True)
    b = torch.zeros(Y.shape[1], device=X.device, requires_grad=intercept)
    opt = torch.optim.LBFGS(
        [W, b] if intercept else [W],
        max_iter=max_iter,
        history_size=10,
        tolerance_grad=1e-5,
        tolerance_change=1e-10,
        line_search_fn="strong_wolfe",
    )
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def closure():
        opt.zero_grad()
        loss = bce(X @ W + b, Y, reduction="none").mean(0).sum() + 0.5 * (lam * (W**2).sum(0)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def _auroc(sp, sn):
    """P(positive score > negative score), ties half. sp [n, C], sn [m, C] -> [C]."""
    import torch

    out = []
    for c in range(sp.shape[1]):
        d = sp[:, c, None] - sn[None, :, c]
        out.append(((d > 0).float().mean() + 0.5 * (d == 0).float().mean()).item())
    return torch.tensor(out)


def _boot(sp, sn, counts):
    """Point estimates and 95% bootstrap intervals (conversations resampled; both members of a
    pair travel together) of the unpaired AUROC and the paired accuracy. sp, sn: [n]."""
    import torch

    n = len(sp)
    d = sp[:, None] - sn[None, :]
    C = (d > 0).float() + 0.5 * (d == 0).float()
    pair = C.diagonal()
    au = ((counts @ C) * counts).sum(1) / n**2
    pa = (counts @ pair) / n
    q = torch.tensor([0.025, 0.975], device=sp.device)
    return (
        [C.mean().item(), *torch.quantile(au, q).tolist()],
        [pair.mean().item(), *torch.quantile(pa, q).tolist()],
    )


@app.function(
    image=image.uv_pip_install("scikit-learn"),
    gpu=["A10G", "L40S", "A100", "H100"],  # the fits are small; any of these will do
    volumes={"/cache": cache},
    timeout=4 * 3600,
    memory=49152,
    cpu=8,
)
def analyze_layer(
    run: str,
    layer: int,
    tag: str = "main",
    subsets: dict | None = None,
    only: list | None = None,
    positions: list | None = None,
    n_shuffle: int = 10,
    n_boot: int = 1000,
    lams: tuple = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    seed: int = 0,
    sklearn_check: tuple = (("natural", "k1"), ("split", "final")),
) -> dict:
    """All probes of one layer. For every logical position and every contrast (variant vs
    replay) three probes are trained on train-split conversations:
      lr   logistic regression on single activations (standardised, L2 chosen on a held-out
           fifth of the train conversations)
      plr  logistic regression on within-pair differences (no intercept; "is there a direction
           along which the variant is consistently above its own replay?")
      dom  difference of class means
    and each is evaluated on the test-split pairs of EVERY contrast (same position): unpaired
    AUROC (the probe sees one member), paired accuracy (which of the two members scores higher),
    95% bootstrap intervals over conversations. Null: the same fit with the two labels swapped
    at random within train pairs (`n_shuffle` times). Also: geometry of the pair differences.
    `subsets` = {contrast: {name: [conversation ids]}} adds contrasts "<contrast>:<name>" (that
    contrast on those conversations only). `sklearn_check`: cells where the lr fit is repeated with
    scikit-learn's LogisticRegression (same objective) as a check of the solver. `only` =
    conversation ids to restrict everything to (to compare two runs on the same conversations)."""
    import glob
    import json
    import os
    import pathlib
    import time

    import numpy as np
    import torch

    t0 = time.time()
    base = f"/cache/e5/{run}"
    head = json.loads(pathlib.Path(f"{base}/header.json").read_text())
    variants, names = head["variants"], head["positions"]
    aux = [np.load(f) for f in sorted(glob.glob(f"{base}/aux/shard_*.npz"))]
    ids = np.concatenate([a["ids"] for a in aux])
    test = torch.tensor(np.concatenate([a["test"] for a in aux]))
    pos = torch.tensor(np.concatenate([a["pos"] for a in aux]))  # [n, V, P]
    files = sorted(glob.glob(f"{base}/acts/L{layer:02d}/shard_*.npy"))
    assert len(files) == len(aux)
    A = np.concatenate([np.load(f) for f in files])  # [n, V, P, d]
    if only is not None:
        sel = np.isin(ids, only)
        ids, test, pos, A = ids[sel], test[torch.tensor(sel)], pos[torch.tensor(sel)], A[sel]
    A = torch.from_numpy(A).cuda()
    n, d = A.shape[0], A.shape[-1]
    g = torch.Generator(device="cuda").manual_seed(seed + layer)
    gc = torch.Generator().manual_seed(seed)
    inner_val = torch.rand(n, generator=gc) < 0.2  # held-out fifth of train, for choosing L2
    lam_t = torch.tensor(lams, device="cuda")
    defs = {c: (VARIANT_OF.get(c, c), None) for c in CONTRASTS if VARIANT_OF.get(c, c) in variants}
    for base, groups in (subsets or {}).items():
        for name, sub in groups.items():
            defs[f"{base}:{name}"] = (VARIANT_OF.get(base, base), torch.tensor(np.isin(ids, sub)))
    contrasts = list(defs)
    logical = [f"k{k}" for k in head["ks"]] + [p for p in names if p[:2] not in ("nk", "pk")]
    logical = [p for p in logical if positions is None or p in positions]
    clock = {"fit": 0.0, "eval": 0.0, "geo": 0.0}

    def tick(key, since):
        torch.cuda.synchronize()
        clock[key] += time.time() - since
        return time.time()

    rep = variants.index(REPLAY)
    counts_cache = {}

    def counts(m):
        if m not in counts_cache:
            draw = torch.randint(m, (n_boot, m), generator=g, device="cuda")
            counts_cache[m] = torch.zeros(n_boot, m, device="cuda").scatter_add_(
                1, draw, torch.ones(n_boot, m, device="cuda")
            )
        return counts_cache[m]

    rows, geo = [], []
    n_te = int(test.sum())
    te_index = torch.full((n,), -1, dtype=torch.long)
    te_index[test] = torch.arange(n_te)
    # test scores [.., pair, (variant, replay)]: `scores` on the probe's own contrast, `xscores`
    # of every probe on the NATURAL test pairs (transfer to natural, pair by pair)
    scores = np.full((len(logical), len(contrasts), len(PROBES), n_te, 2), np.nan, np.float32)
    xscores = np.full((len(logical), len(contrasts), len(PROBES), n_te, 2), np.nan, np.float32)
    checks = []
    weights = np.zeros((len(logical), len(contrasts), len(PROBES), d + 1), np.float32)
    for pi, lp in enumerate(logical):
        data = {}
        for c, (vname, subset) in defs.items():
            v = variants.index(vname)
            grid = "pk" if c.startswith("placebo") else "nk"
            p = names.index(lp.replace("k", grid, 1) if lp[0] == "k" else lp)
            ok = (pos[:, v, p] >= 0) & (pos[:, rep, p] >= 0)
            if subset is not None:
                ok &= subset
            idx = ok.nonzero()[:, 0]
            data[c] = {
                "xp": A[idx.cuda(), v, p].float(),
                "xn": A[idx.cuda(), rep, p].float(),
                "te": test[idx],
                "val": inner_val[idx],
                "idx": idx,
            }
        probes = {}
        tc = time.time()
        for ci, c in enumerate(contrasts):
            D = data[c]
            tr = (~D["te"]).cuda()
            xp, xn, val = D["xp"][tr], D["xn"][tr], D["val"][~D["te"]].cuda()
            m = len(xp)
            diff = xp - xn
            info = {"n_train": m, "lam_lr": None, "lam_plr": None}
            if m < 50 or float(diff.abs().max()) == 0:  # nothing to learn (e.g. embeddings, k>=1)
                probes[c] = None
                rows.append({"layer": layer, "pos": lp, "train": c, "degenerate": True, **info})
                continue
            flip = (torch.rand(m, n_shuffle, generator=g, device="cuda") < 0.5).float()
            # ---- lr: single activations
            mu = torch.cat([xp, xn]).mean(0)
            sd = torch.cat([xp, xn]).std(0)
            sd = torch.where(sd > 0, sd, torch.ones_like(sd))
            zp, zn = (xp - mu) / sd, (xn - mu) / sd
            ones, zeros = torch.ones(1, len(lams), device="cuda"), torch.zeros(1, len(lams), device="cuda")  # fmt: skip
            Xi = torch.cat([zp[~val], zn[~val]])
            Yi = torch.cat([ones.expand(int((~val).sum()), -1), zeros.expand(int((~val).sum()), -1)])  # fmt: skip
            W, b = _fit(Xi, Yi, lam_t, True)
            au = _auroc(zp[val] @ W + b, zn[val] @ W + b)
            best = int(torch.argmax(au + 1e-9 * torch.arange(len(lams))))  # ties -> stronger L2
            info["lam_lr"] = lams[best]
            Y = torch.cat([torch.cat([torch.ones(m, 1, device="cuda"), flip], 1), torch.cat([torch.zeros(m, 1, device="cuda"), 1 - flip], 1)])  # fmt: skip
            W, b = _fit(torch.cat([zp, zn]), Y, lams[best], True)
            if (c, lp) in [tuple(x) for x in sklearn_check]:
                from sklearn.linear_model import LogisticRegression

                sk = LogisticRegression(C=1 / (lams[best] * 2 * m), tol=1e-6, max_iter=5000)
                sk.fit(torch.cat([zp, zn]).cpu().numpy(), np.r_[np.ones(m), np.zeros(m)])
                w_sk = torch.tensor(sk.coef_[0], device="cuda", dtype=torch.float32)
                D2 = data[c]
                te2 = D2["te"].cuda()
                tp, tn = (D2["xp"][te2] - mu) / sd, (D2["xn"][te2] - mu) / sd
                checks.append(
                    {
                        "layer": layer,
                        "pos": lp,
                        "contrast": c,
                        "lam": lams[best],
                        "cos_w": torch.nn.functional.cosine_similarity(w_sk, W[:, 0], dim=0).item(),
                        "norm_ratio": (W[:, 0].norm() / w_sk.norm()).item(),
                        "test_auroc_ours": _auroc(tp @ W[:, :1], tn @ W[:, :1]).item(),
                        "test_auroc_sklearn": _auroc(tp @ w_sk[:, None], tn @ w_sk[:, None]).item(),
                    }
                )
            w_lr = W / sd[:, None]
            b_lr = b - (mu[:, None] * w_lr).sum(0)
            # ---- plr: within-pair differences, no intercept
            rms = diff.pow(2).mean(0).sqrt()
            inv = torch.where(rms > 0, 1 / rms, torch.zeros_like(rms))
            zd = diff * inv
            W, _ = _fit(zd[~val], torch.ones(int((~val).sum()), len(lams), device="cuda"), lam_t, False)  # fmt: skip
            f = zd[val] @ W
            pa = (f > 0).float().mean(0) + 0.5 * (f == 0).float().mean(0)
            best = int(torch.argmax(pa + 1e-9 * torch.arange(len(lams), device="cuda")))
            info["lam_plr"] = lams[best]
            W, _ = _fit(zd, torch.cat([torch.ones(m, 1, device="cuda"), flip], 1), lams[best], False)  # fmt: skip
            w_plr = W * inv[:, None]
            # ---- dom: difference of means (null: random sign per pair)
            sign = torch.cat([torch.ones(m, 1, device="cuda"), 2 * flip - 1], 1)
            w_dom = diff.T @ sign / m
            zero = torch.zeros(1 + n_shuffle, device="cuda")
            probes[c] = {"lr": (w_lr, b_lr), "plr": (w_plr, zero), "dom": (w_dom, zero), "info": info}  # fmt: skip
            for ti, t in enumerate(PROBES):
                weights[pi, ci, ti, :d] = probes[c][t][0][:, 0].cpu().numpy()
                weights[pi, ci, ti, d] = float(probes[c][t][1][0])
        tc = tick("fit", tc)
        for c2i, c2 in enumerate(contrasts):  # evaluate every probe on every contrast's test pairs
            tc = time.time()
            D = data[c2]
            te = D["te"].cuda()
            xp, xn = D["xp"][te], D["xn"][te]
            m = len(xp)
            if m < 20:
                continue
            for c in contrasts:
                if probes[c] is None:
                    continue
                for ti, t in enumerate(PROBES):
                    w, b = probes[c][t]
                    sp, sn = xp @ w + b, xn @ w + b  # [m, 1 + n_shuffle]
                    au, pa = _boot(sp[:, 0], sn[:, 0], counts(m))
                    row = {"layer": layer, "pos": lp, "train": c, "probe": t, "test": c2, "n_test": m, **probes[c]["info"]}  # fmt: skip
                    row |= {"auroc": au[0], "auroc_lo": au[1], "auroc_hi": au[2], "pacc": pa[0], "pacc_lo": pa[1], "pacc_hi": pa[2]}  # fmt: skip
                    if t == "lr":
                        row["acc"] = 0.5 * ((sp[:, 0] > 0).float().mean() + (sn[:, 0] <= 0).float().mean()).item()  # fmt: skip
                    if c == c2:
                        row["null_auroc"] = _auroc(sp[:, 1:], sn[:, 1:]).tolist()
                        dn = sp[:, 1:] - sn[:, 1:]
                        row["null_pacc"] = ((dn > 0).float().mean(0) + 0.5 * (dn == 0).float().mean(0)).tolist()  # fmt: skip
                    k = te_index[D["idx"][D["te"]]].numpy()
                    if c == c2:
                        scores[pi, c2i, ti, k, 0] = sp[:, 0].cpu().numpy()
                        scores[pi, c2i, ti, k, 1] = sn[:, 0].cpu().numpy()
                    if c2 == "natural":
                        xscores[pi, contrasts.index(c), ti, k, 0] = sp[:, 0].cpu().numpy()
                        xscores[pi, contrasts.index(c), ti, k, 1] = sn[:, 0].cpu().numpy()
                    rows.append(row)
            # ---- geometry of the test differences of this contrast
            tc = tick("eval", tc)
            diff = (xp - xn).double()
            nz = diff.norm(dim=1) > 0
            u = diff[nz] / diff[nz].norm(dim=1, keepdim=True)
            k = int(nz.sum())
            row = {
                "layer": layer,
                "pos": lp,
                "contrast": c2,
                "n_test": m,
                "frac_identical": 1 - k / m,
            }
            row["rel_l2_median"] = (diff.norm(dim=1) / xn.double().norm(dim=1)).median().item()
            row["rel_l2_mean"] = (diff.norm(dim=1) / xn.double().norm(dim=1)).mean().item()
            row["frac_elements_differ"] = (diff != 0).float().mean().item()
            if k > 20:
                row["pair_cos"] = ((u.sum(0).norm() ** 2 - k) / (k * (k - 1))).item()
                eps = (torch.rand(200, k, generator=g, device="cuda") < 0.5).double() * 2 - 1
                nullc = ((eps @ u).norm(dim=1) ** 2 - k) / (k * (k - 1))
                row["pair_cos_null_mean"], row["pair_cos_null_sd"] = nullc.mean().item(), nullc.std().item()  # fmt: skip
                if (
                    probes[c2] is not None
                ):  # cosine of each test difference with the train mean difference
                    w = probes[c2]["dom"][0][:, 0].double()
                    cs = u @ (w / w.norm())
                    bs = (counts(m)[:, nz.nonzero()[:, 0]].double() @ cs) / counts(m)[:, nz.nonzero()[:, 0]].sum(1).clamp(min=1)  # fmt: skip
                    row["cos_to_train_mean"] = cs.mean().item()
                    row["cos_to_train_mean_lo"], row["cos_to_train_mean_hi"] = torch.quantile(bs, torch.tensor([0.025, 0.975], device="cuda", dtype=torch.double)).tolist()  # fmt: skip
            geo.append(row)
            tick("geo", tc)
        print(f"L{layer} {lp} done {time.time() - t0:.0f}s {clock}", flush=True)
    os.makedirs(f"{base}/analysis/{tag}", exist_ok=True)
    np.savez(
        f"{base}/analysis/{tag}/L{layer:02d}.npz",
        scores=scores,
        xscores=xscores,
        weights=weights,
        test_ids=ids[test.numpy()],
        logical=np.array(logical),
        contrasts=np.array(contrasts),
        probes=np.array(PROBES),
    )
    cache.commit()
    return {
        "layer": layer,
        "rows": rows,
        "geo": geo,
        "seconds": time.time() - t0,
        "clock": clock,
        "gpu": torch.cuda.get_device_name(0),
        "n": n,
        "n_test": n_te,
        "logical": logical,
        "contrasts": contrasts,
        "scores": scores,
        "xscores": xscores,
        "weights": weights,
        "checks": checks,
        "test_ids": ids[test.numpy()].tolist(),
    }


@app.function(image=image, volumes={"/cache": cache}, timeout=3600, memory=16384)
def decay(run: str) -> dict:
    """Per-token distance between each variant's activations and the replay activations as a
    function of the number of tokens after the last differing token: quantiles over
    conversations per layer and distance (all conversations, train and test)."""
    import glob
    import json
    import pathlib

    import numpy as np

    base = f"/cache/e5/{run}"
    head = json.loads(pathlib.Path(f"{base}/header.json").read_text())
    aux = [np.load(f) for f in sorted(glob.glob(f"{base}/aux/shard_*.npz"))]
    out = {"layers": head["layers"], "variants": list(DECAY), "q": [10, 25, 50, 75, 90]}
    for key in ("dl2", "dcos"):
        x = np.concatenate([a[key] for a in aux])  # [n, 4, L, kmax]
        out[key] = np.nanpercentile(x, out["q"], axis=0)  # [5, 4, L, kmax]
        out[key + "_mean"] = np.nanmean(x, axis=0)
        out[key + "_zero"] = np.nanmean(np.where(np.isnan(x), np.nan, x == 0), axis=0)
    out["n"] = np.sum(~np.isnan(np.concatenate([a["dl2"] for a in aux])[:, :, 0]), axis=0)
    return out
