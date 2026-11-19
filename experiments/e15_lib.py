"""Sparse Rewiring for a SwiGLU-MLP transformer: the model-side code of E15 (runs on Modal only).

A clean re-implementation, written from the behaviour of `train/train.py --arm reread` in
https://github.com/maxsloef/owl-rewired-neurons (commit a6dc314; that repository has no licence
file, so no code is copied). What the original does, and this does the same way:

  * every weight of the model is frozen; each MLP is out = down(act(gate x) * (up x)), and a
    "neuron" is one hidden unit i with a gate row, an up row (what makes it fire) and a down
    column (what it writes);
  * per layer, rank r > 0 new read directions shared by the layer's neurons, separately for gate
    and up (a_gate, a_up: [r, d], random / sqrt(d)), and per-neuron coefficients on them
    (b_gate, b_up: [n, r], zero at the start, so step 0 is the unchanged model):
        gate_i(x) += z_i * b_gate[i] . (a_gate x)        up_i(x) += z_i * b_up[i] . (a_up x)
    the down projection is never changed;
  * z_i is one hard-concrete gate per neuron (Louizos et al. 2018; beta 2/3, gamma -0.1,
    zeta 1.1, log-alpha starts at 1): stochastic while training, sigmoid(log-alpha) stretched and
    clamped at evaluation; the loss adds lambda * (expected number of open gates);
  * AdamW (betas 0.9 / 0.99, no weight decay), one rate for a and b and another for the gate
    logits, linear warm-up then cosine decay to zero, gradient-norm clipping (a and b only);
  * for the last `freeze_last` steps the gates are fixed at on (deterministic gate > 0) / off,
    the penalty is dropped and only a and b keep training. "Neurons changed" = gates that are on.

Differences from the original (all listed in the summary): once gates are fixed, and at
evaluation, only the rewired neurons take the float32 path; every other neuron and every layer
without a rewired neuron is computed exactly as in the base model (the original sends all
neurons through float32, which changes rounding everywhere). Gate noise is drawn once per forward
pass from an explicit generator. Stages (`reopen`), fixed neuron sets (`fix`) and full-row
changes on a fixed set (`rows`) are additions used for the curriculum and the controls. A stage's
`dense_warmup` (first N steps: every gate exactly 1, no noise, no penalty, gate logits not
updated) and `l0_ramp` (the penalty rises linearly from 0 over N steps) are the original
trainer's `--dense-warmup` and `--l0-ramp` options, which its case study leaves at 0. A stage of
kind "dense" is such a warm-up as a stage of its own (own learning rate and schedule), so that
several selection runs can start from the same dense state.
"""

from __future__ import annotations

import math
import random
import time

import torch

BETA, GAMMA, ZETA = 2 / 3, -0.1, 1.1
SHIFT = BETA * math.log(-GAMMA / ZETA)  # P(gate > 0) = sigmoid(log_alpha - SHIFT)
PAD = 248044  # <|endoftext|>
PARTS = ("gate", "up")


def z_det(log_alpha):
    """Deterministic (evaluation) gate value of the original: no noise, no temperature."""
    return (torch.sigmoid(log_alpha) * (ZETA - GAMMA) + GAMMA).clamp(0, 1)


class RewiredMLP(torch.nn.Module):
    """One layer's MLP with an optional change to the READ side of some neurons.
    mode "off": the base MLP. "dense": every neuron may be changed, through its gate z (training
    before the gates are fixed). "sparse": only neurons `idx` are changed (gates fixed on)."""

    def __init__(self, mlp, layer: int):
        super().__init__()
        self.mlp, self.layer = mlp, layer
        self.n, self.d = mlp.gate_proj.weight.shape
        self.reset()

    def reset(self) -> None:
        self.mode, self.rows = "off", False
        self.a, self.b, self.w = {}, {}, {}
        self.log_alpha = self.z = self.idx = None
        self.keep = None  # [k] 0/1 over idx: 0 removes that neuron's change (removal cost)
        self.pos_mask = None  # [B, T] bool: the change applies only at these positions
        self.zero_idx = None  # neurons whose OUTPUT is set to zero (ablation)
        self.cap_idx, self.cap = None, None  # capture post-change activations of these neurons

    def forward(self, x):
        m = self.mlp
        if self.mode == "dense":  # as the original: float32 gate, float32 up cast back, product
            xf, z = x.float(), self.z
            g = m.gate_proj(x).float() + (xf @ self.a["gate"].t()) @ (self.b["gate"] * z[:, None]).t()  # fmt: skip
            u = (m.up_proj(x).float() + (xf @ self.a["up"].t()) @ (self.b["up"] * z[:, None]).t()).to(x.dtype)  # fmt: skip
            return m.down_proj((m.act_fn(g) * u).to(x.dtype))
        if self.mode == "off" and self.cap_idx is None and self.zero_idx is None:
            return m(x)
        g, u = m.gate_proj(x), m.up_proj(x)
        h = m.act_fn(g) * u  # the base model's activations, in its own dtype
        if self.mode == "sparse" and self.idx.numel():
            idx, xf = self.idx, x.float()
            if self.rows:
                dg, du = xf @ self.w["gate"].t(), xf @ self.w["up"].t()
            else:
                dg = (xf @ self.a["gate"].t()) @ self.b["gate"][idx].t()
                du = (xf @ self.a["up"].t()) @ self.b["up"][idx].t()
            if self.keep is not None:
                dg, du = dg * self.keep, du * self.keep
            gi = g.index_select(-1, idx).float() + dg
            ui = (u.index_select(-1, idx).float() + du).to(x.dtype)
            hi = (m.act_fn(gi) * ui).to(x.dtype)
            if self.pos_mask is not None:
                hi = torch.where(self.pos_mask[..., None], hi, h.index_select(-1, idx))
            h = h.index_copy(-1, idx, hi)
        if self.cap_idx is not None:
            self.cap = h.index_select(-1, self.cap_idx).float()
        if self.zero_idx is not None:
            h = h.index_fill(-1, self.zero_idx, 0.0)
        return m.down_proj(h)


class Rewiring:
    """The trainable state of all layers and the operations of the method on it."""

    def __init__(self, layers: list[RewiredMLP]):
        self.L = layers
        self.dev = layers[0].mlp.gate_proj.weight.device
        self.noise = torch.Generator(device=self.dev)
        self.rank, self.fixed, self.frozen = 0, False, False
        self.force_on = False  # dense warm-up: every gate exactly 1, no noise, no penalty

    def off(self) -> None:
        for m in self.L:
            m.reset()
        self.fixed = self.frozen = self.force_on = False

    def _new_a(self, m, rank, seed):
        gen = torch.Generator().manual_seed(seed + m.layer)
        return {p: (torch.randn(rank, m.d, generator=gen) / math.sqrt(m.d)).to(self.dev).requires_grad_(True) for p in PARTS}  # fmt: skip

    def init(self, rank: int, seed: int, init_log_alpha: float = 1.0) -> None:
        """The original start: every neuron a candidate, coefficients zero, gates at log-alpha."""
        self.off()
        self.rank = rank
        for m in self.L:
            m.a = self._new_a(m, rank, seed)
            m.b = {p: torch.zeros(m.n, rank, device=self.dev, requires_grad=True) for p in PARTS}
            m.log_alpha = torch.full((m.n,), init_log_alpha, device=self.dev, requires_grad=True)
            m.mode = "dense"
        self.noise.manual_seed(seed)

    def fix(self, units: list, rank: int, seed: int, rows: bool = False) -> None:
        """Gates fixed ON for exactly `units` ([[layer, neuron], ...]) from the start, no penalty
        (controls). rows=True: a full new gate row and up row per neuron instead of rank-r."""
        self.off()
        self.rank, self.fixed, self.frozen = rank, True, True
        by = {}
        for l, n in units:
            by.setdefault(int(l), set()).add(int(n))
        for m in self.L:
            if m.layer not in by:
                continue
            m.idx = torch.tensor(sorted(by[m.layer]), device=self.dev)
            m.rows = rows
            if rows:
                m.w = {p: torch.zeros(len(m.idx), m.d, device=self.dev, requires_grad=True) for p in PARTS}  # fmt: skip
            else:
                m.a = self._new_a(m, rank, seed)
                m.b = {p: torch.zeros(m.n, rank, device=self.dev, requires_grad=True) for p in PARTS}  # fmt: skip
            m.mode = "sparse"

    def params(self) -> list:
        return [t for m in self.L if m.mode != "off" for d in (m.a, m.b, m.w) for t in d.values()]

    def mask_params(self) -> list:
        return [m.log_alpha for m in self.L if m.mode == "dense"]

    def sample(self, train: bool) -> None:
        """Gate values for the next forward pass (one draw per neuron, shared by the batch)."""
        for m in self.L:
            if m.mode != "dense":
                continue
            if self.force_on:
                m.z = torch.ones(m.n, device=self.dev)
            elif train:
                u = torch.rand(m.n, generator=self.noise, device=self.dev).clamp(1e-6, 1 - 1e-6)
                s = torch.sigmoid((u.log() - (1 - u).log() + m.log_alpha) / BETA)
                m.z = (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)
            else:
                m.z = z_det(m.log_alpha)

    def expected_on(self):
        return sum(torch.sigmoid(m.log_alpha - SHIFT).sum() for m in self.L if m.mode == "dense")

    @torch.no_grad()
    def n_on(self) -> int:
        """Neurons that are on at evaluation (the count the original reports)."""
        return sum(int((z_det(m.log_alpha) > 0).sum()) if m.mode == "dense" else len(m.idx) if m.mode == "sparse" else 0 for m in self.L)  # fmt: skip

    @torch.no_grad()
    def freeze(self, absorb: bool = True) -> None:
        """Fix every gate at on (deterministic gate > 0) or off; only a and b train from here.
        absorb: multiply each neuron's coefficients by its deterministic gate value first, so
        that fixing the gates does not change the function (a gate that is on but only partly
        open, 0 < z < 1, would otherwise jump to 1). The original does not do this; its gates
        have 1,300 steps to polarise, ours 325, and without it the loss jumped from about 0.05
        to about 2 at the fixing step (runs tune4_*)."""
        for m in self.L:
            if m.mode != "dense":
                continue
            zd = z_det(m.log_alpha)
            m.idx = (zd > 0).nonzero().flatten()
            if absorb:
                for p in PARTS:
                    m.b[p].mul_(zd[:, None])
            m.log_alpha.requires_grad_(False)
            m.mode, m.z = "sparse", None
        self.frozen = True

    @torch.no_grad()
    def reopen(self, init_log_alpha: float = 1.0) -> None:
        """Start of a further stage: keep the change of the neurons that are on, drop every other
        coefficient, and make all neurons candidates again (all gates back at log-alpha)."""
        for m in self.L:
            keep = torch.zeros(m.n, device=self.dev)
            keep[m.idx] = 1.0
            for p in PARTS:
                m.b[p].mul_(keep[:, None])
            m.log_alpha = torch.full((m.n,), init_log_alpha, device=self.dev, requires_grad=True)
            m.mode, m.idx = "dense", None
        self.frozen = False

    @torch.no_grad()
    def export(self) -> dict:
        """The sparse change: only layers with rewired neurons, only those neurons' numbers."""
        out = {"rank": self.rank, "layers": {}}
        for m in self.L:
            if m.mode != "sparse" or not m.idx.numel():
                continue
            e = {"idx": m.idx.cpu()}
            if m.rows:
                e.update({f"w_{p}": m.w[p].detach().cpu() for p in PARTS})
            else:
                e.update({f"a_{p}": m.a[p].detach().cpu() for p in PARTS})
                e.update({f"b_{p}": m.b[p].detach()[m.idx].cpu() for p in PARTS})
            out["layers"][m.layer] = e
        return out

    @torch.no_grad()
    def load(self, delta: dict, only: list | None = None) -> None:
        """Apply an exported change (optionally only the units in `only`), gates fixed on."""
        self.off()
        self.rank, self.fixed, self.frozen = delta["rank"], True, True
        want = None if only is None else {(int(l), int(n)) for l, n in only}
        for l, e in delta["layers"].items():
            m = self.L[int(l)]
            sel = [k for k, n in enumerate(e["idx"].tolist()) if want is None or (int(l), n) in want]  # fmt: skip
            if not sel:
                continue
            m.idx = e["idx"][sel].to(self.dev)
            if "w_gate" in e:
                m.rows = True
                m.w = {p: e[f"w_{p}"][sel].to(self.dev) for p in PARTS}
            else:
                m.a = {p: e[f"a_{p}"].to(self.dev) for p in PARTS}
                m.b = {p: torch.zeros(m.n, e[f"a_{p}"].shape[0], device=self.dev) for p in PARTS}
                for p in PARTS:
                    m.b[p][m.idx] = e[f"b_{p}"][sel].to(self.dev)
            m.mode = "sparse"

    def units(self) -> list:
        return [[m.layer, int(i)] for m in self.L if m.mode == "sparse" for i in m.idx.tolist()]

    def state(self) -> dict:
        """Everything needed to continue training (resume)."""
        return {"rank": self.rank, "fixed": self.fixed, "frozen": self.frozen, "noise": self.noise.get_state(), "layers": [{"mode": m.mode, "rows": m.rows, "idx": None if m.idx is None else m.idx.cpu(), "log_alpha": None if m.log_alpha is None else m.log_alpha.detach().cpu(), "la_grad": bool(m.log_alpha is not None and m.log_alpha.requires_grad), **{f"{k}_{p}": t.detach().cpu() for k, d in (("a", m.a), ("b", m.b), ("w", m.w)) for p, t in d.items()}} for m in self.L]}  # fmt: skip

    def load_state(self, st: dict) -> None:
        self.off()
        self.rank, self.fixed, self.frozen = st["rank"], st["fixed"], st["frozen"]
        self.noise.set_state(st["noise"])
        for m, s in zip(self.L, st["layers"]):
            m.mode, m.rows = s["mode"], s["rows"]
            m.idx = None if s["idx"] is None else s["idx"].to(self.dev)
            if s["log_alpha"] is not None:
                m.log_alpha = s["log_alpha"].to(self.dev).requires_grad_(s["la_grad"])
            for k, d in (("a", m.a), ("b", m.b), ("w", m.w)):
                for p in PARTS:
                    if f"{k}_{p}" in s:
                        d[p] = s[f"{k}_{p}"].to(self.dev).requires_grad_(True)


def labels(item: dict, mode: str, seed: int) -> dict:
    """Label (index into the frame's two answers) of each sequence of an item.
    true: pos -> 0, every other sequence -> 1. shuffled: a fixed coin per (item, side).
    hash: the item's text hash bit for every side."""
    if mode == "hash":
        return dict.fromkeys(item["seqs"], item["meta"]["hash_bit"])
    if mode == "shuffled":
        return {k: int(random.Random(f"e15-shuffle-{seed}-{item['id']}-{k}").random() < 0.5) for k in item["seqs"]}  # fmt: skip
    return {k: 0 if k == "pos" else 1 for k in item["seqs"]}


class Runner:
    """A loaded model with every MLP wrapped; training, scoring and inspection on token ids."""

    def __init__(self, model):
        self.m = model
        self.layers = list(model.model.language_model.layers)
        self.wr = [RewiredMLP(layer.mlp, i) for i, layer in enumerate(self.layers)]
        for layer, w in zip(self.layers, self.wr):
            layer.mlp = w
        self.rw = Rewiring(self.wr)
        self.dev = self.rw.dev
        head = model.get_output_embeddings()
        self.W32 = head.weight.detach().float()  # float32 read-out of the answer logits
        assert getattr(head, "bias", None) is None
        self.use_ckpt = False
        for layer in self.layers:  # gradient checkpointing per block, independent of HF's switch
            orig = layer.forward

            def fwd(*args, _orig=orig, **kw):
                if self.use_ckpt and torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(_orig, *args, use_reentrant=False, **kw)  # fmt: skip
                return _orig(*args, **kw)

            layer.forward = fwd

    # ------------------------------------------------------------------ forward passes

    def _pad(self, seqs):
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), PAD, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return ids.to(self.dev), mask.to(self.dev)

    def hidden(self, seqs):
        """Final (post-norm) hidden states [B, T, d] of right-padded sequences."""
        ids, mask = self._pad(seqs)
        return self.m.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

    def last_logits(self, seqs):
        """Next-token logits after the last id of each sequence, float32 read-out: [B, vocab]."""
        h = self.hidden(seqs)
        last = torch.tensor([len(s) - 1 for s in seqs], device=self.dev)
        return h[torch.arange(len(seqs), device=self.dev), last].float() @ self.W32.t()

    @torch.no_grad()
    def selftest(self) -> dict:
        """The wrapper reproduces the base MLP bit for bit; the float32 read-out matches the
        model's own logits; identical rows of a batch give identical logits."""
        self.rw.off()
        g = torch.Generator().manual_seed(0)
        seq = torch.randint(1000, 200000, (2, 24), generator=g).tolist()
        base = self.m(input_ids=torch.tensor(seq, device=self.dev)).logits[:, -1].float()
        mine = self.last_logits(seq)
        w = self.wr[3]
        x = torch.randn(2, 5, w.d, generator=g).to(self.dev, w.mlp.gate_proj.weight.dtype)
        ref = w.mlp(x)
        w.cap_idx = torch.tensor([0, 7], device=self.dev)
        generic = w(x)
        w.reset()
        dup = self.last_logits([seq[0], seq[1], seq[0]])
        return {"readout_max_abs_diff": float((base - mine).abs().max()), "readout_argmax_equal": bool((base.argmax(-1) == mine.argmax(-1)).all()), "wrapper_bit_identical": bool(torch.equal(ref, generic)), "duplicate_rows_identical": bool(torch.equal(dup[0], dup[2])), "mlp_class": type(w.mlp).__name__, "act": type(w.mlp.act_fn).__name__, "n_layers": len(self.wr), "n": w.n, "d": w.d, "gate_bias": w.mlp.gate_proj.bias is not None}  # fmt: skip

    def mem_probe(self, n_seq: int, length: int, rank: int = 4) -> dict:
        """One training step (all gates open, gradient checkpointing) on random ids of the given
        shape, and one no-grad scoring pass: seconds and peak GPU memory."""
        self.rw.init(rank, 0)
        g = torch.Generator().manual_seed(1)
        seqs = torch.randint(1000, 200000, (n_seq, length), generator=g).tolist()
        torch.cuda.reset_peak_memory_stats()
        self.use_ckpt = True
        out = {"n_seq": n_seq, "length": length}
        for rep in range(2):  # the second repetition is the steady-state time
            torch.cuda.synchronize()
            t0 = time.time()
            self.rw.sample(True)
            lsm = self.last_logits(seqs).log_softmax(-1)
            (-lsm[:, 5].mean() + 1e-4 * self.rw.expected_on()).backward()
            torch.cuda.synchronize()
            out[f"train_sec_{rep}"] = round(time.time() - t0, 2)
        out["grad_a_norm_l0"] = float(self.wr[0].a["gate"].grad.norm())
        out["grad_b_abs_max_l0"] = float(self.wr[0].b["gate"].grad.abs().max())
        out["grad_alpha_abs_max_l0"] = float(self.wr[0].log_alpha.grad.abs().max())
        out["train_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        self.use_ckpt = False
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            t0 = time.time()
            self.rw.sample(False)
            self.last_logits(seqs)
            torch.cuda.synchronize()
        out["score_sec"] = round(time.time() - t0, 2)
        out["score_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        self.rw.off()
        torch.cuda.empty_cache()
        return out

    # ------------------------------------------------------------------ scoring

    @staticmethod
    def _prompt(item, frame, name):
        return [*frame["pre"], *item["seqs"][name], *frame["suf"]]

    @torch.no_grad()
    def score(self, items: list, frames: dict, lab_mode: str = "true", seed: int = 0, budget: int = 16000) -> list:  # fmt: skip
        """One record per (item, wording): s = logit(ans0) - logit(ans1) for every sequence of
        the item, plus the two answer log-probabilities. All sequences of an item (both members
        of a pair, every wording) are in the same batch."""
        self.rw.sample(False)
        size = lambda it: max(len(v) for v in it["seqs"].values()) + max(len(frames[f]["pre"]) + len(frames[f]["suf"]) for f in it["fr"])  # fmt: skip
        order = sorted(range(len(items)), key=lambda i: size(items[i]))
        batches, cur, rows = [], [], 0
        for i in order:  # sorted by length: the current item is the longest of its batch
            k = len(items[i]["fr"]) * len(items[i]["seqs"])
            if cur and (rows + k) * size(items[i]) > budget:
                batches.append(cur)
                cur, rows = [], 0
            cur.append(i)
            rows += k
        recs = []
        for batch in batches + ([cur] if cur else []):
            seqs, index = [], []
            for i in batch:
                for fr in items[i]["fr"]:
                    for name in items[i]["seqs"]:
                        seqs.append(self._prompt(items[i], frames[fr], name))
                        index.append((i, fr, name))
            lg = self.last_logits(seqs)
            lsm = lg.log_softmax(-1)
            out = {}
            for row, (i, fr, name) in enumerate(index):
                a0, a1 = frames[fr]["ans"]
                r = out.setdefault((i, fr), {"id": items[i]["id"], "fr": fr, "s": {}, "lp": {}, "lab": labels(items[i], lab_mode, seed), "meta": {k: v for k, v in items[i].get("meta", {}).items() if k != "spans"}})  # fmt: skip
                r["s"][name] = float(lg[row, a0] - lg[row, a1])
                r["lp"][name] = [float(lsm[row, a0]), float(lsm[row, a1])]
            recs += list(out.values())
        return recs

    @staticmethod
    def summarize(recs: list) -> dict:
        """Quick accuracy numbers (no CIs; the report computes those from the records)."""
        hit = pair = n = npair = 0.0
        for r in recs:
            for k, s in r["s"].items():
                if k in ("pos", "neg"):
                    hit += 0.5 if s == 0 else float((s > 0) == (r["lab"][k] == 0))
                    n += 1
            if r["lab"].get("pos") != r["lab"].get("neg") and "neg" in r["s"]:
                d = (r["s"]["pos"] - r["s"]["neg"]) * (1 if r["lab"]["pos"] == 0 else -1)
                pair += 0.5 if d == 0 else float(d > 0)
                npair += 1
        return {"n": len(recs), "acc": hit / max(n, 1), "paired": pair / npair if npair else None}

    # ------------------------------------------------------------------ training

    def train(self, cfg: dict, data: dict, frames: dict, dev: dict, log, save, resume: dict | None = None, init_state: dict | None = None, keep=None) -> dict:  # fmt: skip
        """Run every stage of `cfg` (see e15_run.py). `data` {pool: items}, `dev` {name: items}.
        `log(rec)` appends one JSON record; `save(state)` persists a resumable checkpoint;
        `keep(k, state)` stores the state at the end of stage k (other runs can start from it:
        `init_state`). Stage kinds:
          "select" (default)  the original recipe: stochastic gates + penalty from step 1, gates
                              fixed for the last `freeze_last` steps. If the previous stage ended
                              with fixed gates they are re-opened first (`Rewiring.reopen`).
          "dense"             every gate exactly 1 for the whole stage (no noise, no penalty, gate
                              logits untouched): all neurons learn; nothing is selected."""
        seed, bp = cfg["seed"], cfg["batch_pairs"]
        mp = cfg.get("micro_pairs", bp)
        fixed = cfg.get("units") is not None
        rng = random.Random(f"e15-train-{seed}")
        queues = {k: [] for k in data}
        self.use_ckpt = True
        t0, done_sec, k0, s0, gstep = time.time(), 0.0, 0, 0, 0
        if resume is not None:
            self.rw.load_state(resume["rw"])
            rng.setstate(resume["rng"])
            queues, k0, s0, gstep, done_sec = resume["queues"], resume["stage"], resume["step"], resume["gstep"], resume["sec"]  # fmt: skip
        elif init_state is not None:
            self.rw.load_state(init_state)
            self.rw.noise.manual_seed(seed)
        elif fixed:
            self.rw.fix(cfg["units"], cfg["rank"], seed, rows=cfg.get("rows", False))
        else:
            self.rw.init(cfg["rank"], seed, cfg["init_log_alpha"])
        stage_ends = []
        for k in range(k0, len(cfg["stages"])):
            st = cfg["stages"][k]
            is_dense = st.get("kind") == "dense"
            S, fl = st["steps"], 0 if fixed or is_dense else st["freeze_last"]
            lr = st.get("lr", cfg["lr"])
            start = s0 if k == k0 else 0
            if start == 0 and not fixed and self.rw.frozen:  # the previous stage selected neurons
                self.rw.reopen(cfg["init_log_alpha"])
            params, mparams = self.rw.params(), [] if fixed else self.rw.mask_params()
            groups = [{"params": params, "lr": lr}]
            if mparams:
                groups.append({"params": mparams, "lr": cfg["mask_lr"]})
            opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, S=S: min(1.0, (s + 1) / cfg["warmup"]) * 0.5 * (1 + math.cos(math.pi * min(s, S) / S)))  # fmt: skip
            if resume is not None and k == k0 and start > 0:
                opt.load_state_dict(resume["opt"])
                sched.load_state_dict(resume["sched"])
            names, weights = list(st["mix"]), list(st["mix"].values())
            dense = S if is_dense else 0 if fixed else st.get("dense_warmup", 0)
            ramp = st.get("l0_ramp", 0)  # the original's --l0-ramp: penalty rises linearly from 0
            for step in range(start + 1, S + 1):
                self.rw.force_on = step <= dense
                if not fixed and fl and step == S - fl + 1 and not self.rw.frozen:
                    self.rw.freeze(cfg.get("absorb", True))
                    log({"ev": "frozen", "stage": k, "step": step, "n_on": self.rw.n_on()})
                rows = []
                for _ in range(bp):
                    pool = rng.choices(names, weights)[0]
                    if not queues[pool]:
                        queues[pool] = rng.sample(range(len(data[pool])), len(data[pool]))
                    it = data[pool][queues[pool].pop()]
                    rows.append((pool, it, rng.choice(it["fr"])))
                opt.zero_grad(set_to_none=True)
                loss, lps, e_on = 0.0, [], None
                for i in range(0, bp, mp):
                    part = rows[i : i + mp]
                    seqs, tgt = [], []
                    for _, it, fr in part:
                        lab = labels(it, cfg["labels"], seed)
                        for side in ("pos", "neg"):
                            seqs.append(self._prompt(it, frames[fr], side))
                            tgt.append(frames[fr]["ans"][lab[side]])
                    self.rw.sample(True)
                    lsm = self.last_logits(seqs).log_softmax(-1)
                    lp = lsm[torch.arange(len(seqs)), torch.tensor(tgt, device=self.dev)]
                    total = -lp.mean() * len(part) / bp
                    if not self.rw.frozen and not self.rw.force_on:
                        e_on = self.rw.expected_on()
                        l0 = cfg["l0"] * (min(1.0, (step - dense) / ramp) if ramp else 1.0)
                        total = total + l0 * e_on * len(part) / bp
                    if total.requires_grad:  # (no gate may be left on: then nothing trains)
                        total.backward()
                    loss += float(-lp.mean()) * len(part) / bp
                    lps += lp.detach().tolist()
                if any(p.grad is not None for p in params):
                    torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
                    opt.step()
                sched.step()
                gstep += 1
                rec = {"ev": "step", "stage": k, "step": step, "gstep": gstep, "loss": loss, "acc": sum(x > math.log(0.5) for x in lps) / len(lps), "sec": round(done_sec + time.time() - t0, 1), "lps": [round(x, 4) for x in lps], "batch": [[p, it["id"], fr] for p, it, fr in rows]}  # fmt: skip
                if e_on is not None:
                    rec["expected_on"] = round(float(e_on), 1)
                if step % 10 == 0 or step == S:
                    rec["n_on"] = self.rw.n_on()
                if step % cfg.get("dev_every", 50) == 0 or step == S:
                    with torch.no_grad():
                        rec["dev"] = {name: self.summarize(self.score(items, frames, cfg["labels"], seed)) for name, items in dev.items()}  # fmt: skip
                log(rec)
                if step % cfg.get("save_every", 50) == 0 and step < S:
                    save({"rw": self.rw.state(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.getstate(), "queues": queues, "stage": k, "step": step, "gstep": gstep, "sec": done_sec + time.time() - t0})  # fmt: skip
            if not fixed and not is_dense and not self.rw.frozen:
                self.rw.freeze(cfg.get("absorb", True))
            stage_ends.append({"stage": k, "name": st["name"], "kind": "dense" if is_dense else "select", "n_on": self.rw.n_on()})  # fmt: skip
            log({"ev": "stage_end", **stage_ends[-1]})
            if keep is not None:
                keep(k, self.rw.state())
            if k + 1 < len(cfg["stages"]):  # a checkpoint that resumes at the next stage's start
                save({"rw": self.rw.state(), "opt": None, "sched": None, "rng": rng.getstate(), "queues": queues, "stage": k + 1, "step": 0, "gstep": gstep, "sec": done_sec + time.time() - t0})  # fmt: skip
        self.use_ckpt = False
        self.rw.force_on = cfg["stages"][-1].get("kind") == "dense"  # a dense run stays dense
        return {"stage_ends": stage_ends, "train_sec": round(done_sec + time.time() - t0, 1), "steps": gstep, "dense_final": self.rw.force_on}  # fmt: skip


# ---------------------------------------------------------------------- inspection (added to Runner)

STOP_IDS = (248046, 248044)  # <|im_end|>, <|endoftext|>


def _batches(lengths: list, budget: int) -> list:
    """Indices in order of length, cut into batches of at most `budget` padded tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


@torch.no_grad()
def acts(self, units: list, seqs: list, budget: int = 16000) -> list:
    """Hidden activation act(gate_i x) * (up_i x) of every unit [[layer, neuron], ...] at every
    position, under whatever change is currently applied: one float16 array [T, n_units] per
    sequence (columns in the order of `units`)."""
    by = {}
    for j, (l, n) in enumerate(units):
        by.setdefault(int(l), []).append((int(n), j))
    for l, v in by.items():
        self.wr[l].cap_idx = torch.tensor([n for n, _ in v], device=self.dev)
    out = [None] * len(seqs)
    for batch in _batches([len(s) for s in seqs], budget):
        self.hidden([seqs[i] for i in batch])
        full = torch.zeros(len(batch), max(len(seqs[i]) for i in batch), len(units), device=self.dev)  # fmt: skip
        for l, v in by.items():
            full[:, :, [j for _, j in v]] = self.wr[l].cap
        for b, i in enumerate(batch):
            out[i] = full[b, : len(seqs[i])].half().cpu().numpy()
    for l in by:
        self.wr[l].cap_idx = self.wr[l].cap = None
    return out


@torch.no_grad()
def write_lens(self, units: list, k: int = 25) -> list:
    """Logit lens of each unit's (frozen) output vector: final-norm gain, then the unembedding.
    Returns the k token ids pushed up and down most by a positive activation."""
    gain = self.m.model.language_model.norm.weight.float()
    out = []
    for l, n in units:
        w = self.wr[int(l)].mlp.down_proj.weight[:, int(n)].float()
        logit = self.W32 @ (gain * w)
        up, dn = torch.topk(logit, k), torch.topk(-logit, k)
        out.append({"unit": [int(l), int(n)], "norm": float(w.norm()), "up": [[int(i), float(v)] for v, i in zip(up.values, up.indices)], "down": [[int(i), float(-v)] for v, i in zip(dn.values, dn.indices)]})  # fmt: skip
    return out


@torch.no_grad()
def removal(self, delta: dict, items: list, frames: dict, lab_mode: str = "true", seed: int = 0, units: list | None = None) -> dict:  # fmt: skip
    """Validation loss (mean -log p of the labelled answer) and accuracy of the changed model,
    of the base model, and with the change of one unit at a time removed (the original
    repository's ranking of neurons)."""

    def stat():
        recs = self.score(items, frames, lab_mode, seed)
        nll = [-r["lp"][k][r["lab"][k]] for r in recs for k in ("pos", "neg")]
        return {"loss": sum(nll) / len(nll), **self.summarize(recs)}

    self.rw.off()
    out = {"base": stat(), "units": []}
    self.rw.load(delta)
    out["full"] = stat()
    for l, n in units or self.rw.units():
        m = self.wr[int(l)]
        m.keep = (m.idx != int(n)).float()
        out["units"].append({"unit": [int(l), int(n)], **stat()})
        m.keep = None
    self.rw.off()
    return out


@torch.no_grad()
def last_hidden(self, seqs: list, layers: list, budget: int = 16000):
    """Residual stream after blocks `layers` (0 = embeddings) at the last id: [n, layers, d]."""
    out = torch.zeros(len(seqs), len(layers), self.wr[0].d)
    for batch in _batches([len(s) for s in seqs], budget):
        ids, mask = self._pad([seqs[i] for i in batch])
        hs = self.m.model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True).hidden_states  # fmt: skip
        for b, i in enumerate(batch):
            out[i] = torch.stack([hs[k][b, len(seqs[i]) - 1] for k in layers]).float().cpu()
    return out


def fit_probe(xtr, ytr, gtr, xte, l2s=(1e-4, 1e-2, 1.0, 100.0), dev="cuda"):
    """L2-regularised logistic regression on standardised features; strength chosen on a held-out
    fifth of the training GROUPS (pairs). Returns the test scores (logits) and the chosen l2."""
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
    xtr, xte = ((xtr - mu) / sd).to(dev), ((xte - mu) / sd).to(dev)
    ytr = ytr.float().to(dev)
    gen = torch.Generator().manual_seed(0)
    groups = torch.unique(gtr)
    held = groups[torch.randperm(len(groups), generator=gen)[: len(groups) // 5]]
    va = torch.isin(gtr, held).to(dev)

    def fit(x, y, l2):
        w = torch.zeros(x.shape[1] + 1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w[:-1] + w[-1], y) + l2 * (w[:-1] ** 2).sum() / 2  # fmt: skip
            loss.backward()
            return loss

        opt.step(closure)
        return w.detach()

    best = None
    for l2 in l2s:
        w = fit(xtr[~va], ytr[~va], l2)
        acc = float((((xtr[va] @ w[:-1] + w[-1]) > 0).float() == ytr[va]).float().mean())
        if best is None or acc > best[0]:
            best = (acc, l2)
    w = fit(xtr, ytr, best[1])
    return (xte @ w[:-1] + w[-1]).cpu(), best[1], best[0]


@torch.no_grad()
def generate(self, prompts: list, max_new_tokens: int = 64, budget: int = 24000) -> list:
    """Greedy decoding with a hand-written loop and the KV cache (left-padded batches of similar
    length, as validation/modal_replicate.py). Per prompt: the ids (stop id included if hit) and,
    per step, the margin between the two most likely tokens (float32 log-softmax)."""
    out = [None] * len(prompts)
    for batch in _batches([len(p) + max_new_tokens for p in prompts], budget):
        n = max(len(prompts[i]) for i in batch)
        ids = torch.full((len(batch), n), PAD, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for b, i in enumerate(batch):
            ids[b, n - len(prompts[i]) :] = torch.tensor(prompts[i])
            mask[b, n - len(prompts[i]) :] = 1
        ids, mask = ids.to(self.dev), mask.to(self.dev)
        o = self.m.model(input_ids=ids, attention_mask=mask, use_cache=True)
        toks, margins, live = [[] for _ in batch], [[] for _ in batch], [True] * len(batch)
        for _ in range(max_new_tokens):
            lsm = (o.last_hidden_state[:, -1].float() @ self.W32.t()).log_softmax(-1)
            top = lsm.topk(2)
            nxt = top.indices[:, 0]
            for b in range(len(batch)):
                if live[b]:
                    toks[b].append(int(nxt[b]))
                    margins[b].append(float(top.values[b, 0] - top.values[b, 1]))
                    live[b] = int(nxt[b]) not in STOP_IDS
            if not any(live):
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            o = self.m.model(input_ids=nxt[:, None], attention_mask=mask, past_key_values=o.past_key_values, use_cache=True)  # fmt: skip
        for b, i in enumerate(batch):
            out[i] = {"tokens": toks[b], "margins": [round(x, 3) for x in margins[b]]}
        del o
    return out


Runner.acts, Runner.write_lens, Runner.removal = acts, write_lens, removal
Runner.last_hidden, Runner.generate = last_hidden, generate


def _score_regions(self, items, frames, allowed, lab_mode="true", seed=0, budget=16000):
    """`score` with the change applied only at token positions whose region id is in `allowed`.
    Items carry "reg": {sequence name: [region id per core token]}; frame tokens before the core
    count as region 0 (conversation), the question and generation prompt as region 2."""
    recs = []
    order = sorted(range(len(items)), key=lambda i: max(len(v) for v in items[i]["seqs"].values()))
    for a in range(0, len(order), 8):  # few items per batch: all sequences of an item together
        batch = [items[i] for i in order[a : a + 8]]
        seqs, regs, index = [], [], []
        for it in batch:
            for fr in it["fr"]:
                f = frames[fr]
                for name in it["seqs"]:
                    seqs.append(self._prompt(it, f, name))
                    regs.append([0] * len(f["pre"]) + list(it["reg"][name]) + [2] * len(f["suf"]))
                    index.append((it, fr, name))
        n = max(map(len, seqs))
        mask = torch.zeros(len(seqs), n, dtype=torch.bool)
        for b, r in enumerate(regs):
            mask[b, : len(r)] = torch.tensor([x in allowed for x in r])
        for w in self.wr:
            w.pos_mask = mask.to(self.dev)
        lg = self.last_logits(seqs)
        out = {}
        for row, (it, fr, name) in enumerate(index):
            a0, a1 = frames[fr]["ans"]
            r = out.setdefault((it["id"], fr), {"id": it["id"], "fr": fr, "s": {}, "lab": labels(it, lab_mode, seed), "meta": {k: v for k, v in it.get("meta", {}).items() if k != "spans"}})  # fmt: skip
            r["s"][name] = float(lg[row, a0] - lg[row, a1])
        recs += list(out.values())
    for w in self.wr:
        w.pos_mask = None
    return recs


Runner.score_regions = torch.no_grad()(_score_regions)


def merge_tinker_lora(model, path: str) -> dict:
    """Merge a raw Tinker LoRA export into the weights: W += (alpha / r) * B @ A, computed in
    float32 and stored in the model dtype. Same explicit name mapping as
    validation/modal_hf.py::_merge_tinker_lora (Tinker's module names are not PEFT's); every
    tensor of the file must be consumed. Call BEFORE the MLPs are wrapped."""
    import json
    from pathlib import Path

    from safetensors.torch import load_file

    cfg = json.loads((Path(path) / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(str(Path(path) / "adapter_model.safetensors"))
    params = dict(model.named_parameters())
    merged = 0
    for ka in sorted(k for k in sd if k.endswith(".lora_A.weight")):
        kb = ka.replace("lora_A", "lora_B")
        name = ka.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        name = name.replace("model.layers.", "model.language_model.layers.")
        stem, leaf = name.rsplit(".", 1)
        rows = slice(None)
        if name == "model.unembed_tokens":
            tgt = "lm_head.weight"
        elif leaf in ("in_proj_q", "in_proj_k", "in_proj_v"):  # HF fuses them as [q; k; v]
            tgt = f"{stem}.in_proj_qkv.weight"
            size = {c: sd[kb.replace(leaf, f"in_proj_{c}")].shape[0] for c in "qkv"}
            lo = sum(size[c] for c in "qkv"[: "qkv".index(leaf[-1])])
            rows = slice(lo, lo + size[leaf[-1]])
        elif stem.endswith("mlp.experts") and leaf in ("w1", "w3"):  # HF: [gate; up]
            tgt = f"{stem}.gate_up_proj"
            half = params[tgt].shape[1] // 2
            rows = slice(0, half) if leaf == "w1" else slice(half, 2 * half)
        elif stem.endswith("mlp.experts") and leaf == "w2":
            tgt = f"{stem}.down_proj"
        else:
            tgt = f"{name}.weight"
        p = params[tgt]
        a, b = sd[ka].to(p.device, torch.float32), sd[kb].to(p.device, torch.float32)
        w = p.data[..., rows, :]
        assert (b @ a).shape[-2:] == w.shape[-2:], (ka, (b @ a).shape, w.shape)
        p.data[..., rows, :] = (w.float() + scale * (b @ a)).to(p.dtype)
        merged += 1
    assert merged * 2 == len(sd), f"consumed {merged * 2} of {len(sd)} LoRA tensors"
    return {"lora_modules": merged, "lora_params": int(sum(t.numel() for t in sd.values())), "lora_rank": cfg["r"], "lora_alpha": cfg["lora_alpha"]}  # fmt: skip
