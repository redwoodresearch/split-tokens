"""E8 on Modal: self-hosted replication of the E3 canary handshake (plain Hugging Face
transformers on H200s, a Tinker LoRA merged explicitly into the weights, token ids in / out).

    modal deploy validation/modal_replicate.py      # scales to zero when idle
    uv run experiments/e8_run.py ...                # the driver (laptop: tokenizer + bookkeeping)
    modal app stop split-tokens_individual_e8-replicate_kill-2026-11-25

Same image and weights Volume as validation/modal_hf.py (mounted read-only; adapters exported by
experiments/e8_export.py live under /cache/adapters/<checkpoint label>). `Rep(model, adapter,
dtype)` is one container per parameter set:

    info        what was loaded, how the LoRA merge went
    selftest    numerical equivalences the other methods rely on
    score       next-token log-probabilities of candidate ids (+ top-k, + teacher-forced
                per-token log-probabilities); batch size 1 by default = no padding at all
    generate    batched sampling with the KV cache, returns the exact sampled ids
    resample    string-forced re-tokenisation: the text is fixed, the model picks the segmentation
    cand_logprobs  log-probabilities of caller-chosen candidates at caller-chosen positions

The LoRA merge is `_merge_tinker_lora` of modal_hf.py (W += alpha/r * B @ A) with two additions:
a second key mapping for dense checkpoints (unfused q/k/v projections, plain MLP) and a report of
how much of the update survives rounding to the weight dtype. Every LoRA tensor must be consumed,
every target must exist with the right shape, or loading fails.
The string-forcing decoder (`Vocab`, `Forced`, `batches`, `resample`) is taken from
validation/modal_resample.py (experiment E7), copied here so that it can run on a LoRA-merged
model and is pinned to the version this experiment was run with.
"""

import modal

KILL = "kill-2026-11-25"
PREFIX = "split-tokens_individual"
APP_NAME = f"{PREFIX}_e8-replicate_{KILL}"
VOLUME_NAME = f"{PREFIX}_hf-cache_{KILL}"  # the validation Volume: weights + exported adapters
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-11-25"}
STOP_IDS = (248046, 248044)  # <|im_end|>, <|endoftext|>
PAD = 248044

app = modal.App(APP_NAME, tags=TAGS)
cache = modal.Volume.from_name(VOLUME_NAME).with_mount_options(read_only=True)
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

# ----------------------------------------------------------------------------- tokenizer helpers
# (from validation/modal_resample.py)


def byte_table(tok) -> dict[int, bytes]:
    """id -> raw bytes of a byte-level BPE fast tokenizer (as splittok.core._byte_table)."""
    added = {i: t.content.encode() for i, t in tok.added_tokens_decoder.items()}
    bs = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    cs = bs[:]
    for b in range(256):
        if b not in bs:
            cs.append(256 + len(bs) - 188)
            bs.append(b)
    char2byte = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    return {
        i: added[i] if i in added else bytes(char2byte[ch] for ch in piece)
        for piece, i in tok.get_vocab().items()
    }


class Vocab:
    """Byte-level view of the vocabulary: which tokens can start at a given byte of a string."""

    def __init__(self, tok):
        self.tok = tok
        self.bytes_of = byte_table(tok)
        self.added = frozenset(tok.added_tokens_decoder)
        self.id_of = {b: i for i, b in self.bytes_of.items() if i not in self.added}
        assert len(self.id_of) + len(self.added) == len(self.bytes_of), "duplicate token bytes"
        self.reach = [0] * 256  # first byte -> length of the longest token starting with it
        for b in self.id_of:
            self.reach[b[0]] = max(self.reach[b[0]], len(b))

    def bytes(self, ids) -> bytes:
        return b"".join(self.bytes_of[i] for i in ids)

    def compat(self, text: bytes, o: int) -> list[int]:
        """Ids of all ordinary tokens whose bytes are a prefix of text[o:], shortest first."""
        out = []
        for n in range(1, min(self.reach[text[o]], len(text) - o) + 1):
            i = self.id_of.get(text[o : o + n])
            if i is not None:
                out.append(i)
        return out

    def guess(self, text: bytes) -> list[int]:
        """Some tokenisation of `text`: the tokenizer's if it round-trips, else longest match."""
        if not text:
            return []
        try:
            ids = self.tok.encode(text.decode("utf-8"), add_special_tokens=False)
            if self.bytes(ids) == text:
                return ids
        except UnicodeDecodeError:
            pass
        ids, o = [], 0
        while o < len(text):
            ids.append(self.compat(text, o)[-1])
            o += len(self.bytes_of[ids[-1]])
        return ids


class Forced:
    """A conversation whose text is fixed while the tokenisation of the token ranges `ranges`
    (assistant content) is free. kind per token: 0 = fixed scaffold, 1 = special / added token
    inside a range (only itself is compatible), 2 = free."""

    def __init__(self, v: Vocab, ids, ranges):
        self.v, self.ids = v, list(ids)
        n = len(self.ids)
        self.kind, self.run, self.off, self.runs = [0] * n, [-1] * n, [0] * n, []
        for s, e in ranges:
            t = s
            while t < e:
                if self.ids[t] in v.added:
                    self.kind[t] = 1
                    t += 1
                    continue
                u = t
                while u < e and self.ids[u] not in v.added:
                    u += 1
                o = 0
                for k in range(t, u):
                    self.kind[k], self.run[k], self.off[k] = 2, len(self.runs), o
                    o += len(v.bytes_of[self.ids[k]])
                self.runs.append(v.bytes(self.ids[t:u]))
                t = u

    def cands(self, t: int) -> list[int]:
        if self.kind[t] == 1:
            return [self.ids[t]]
        return self.v.compat(self.runs[self.run[t]], self.off[t])

    def wants(self, start: int = 0) -> list[tuple[int, list[int]]]:
        return [(t, self.cands(t)) for t in range(start, len(self.ids)) if self.kind[t]]

    def replace(self, t: int, c: int) -> None:
        """Token t becomes c; the rest of its run is re-guessed."""
        r, o = self.run[t], self.off[t]
        u = t
        while u < len(self.ids) and self.run[u] == r:
            u += 1
        tail = [c, *self.v.guess(self.runs[r][o + len(self.v.bytes_of[c]) :])]
        offs = [o]
        for i in tail[:-1]:
            offs.append(offs[-1] + len(self.v.bytes_of[i]))
        self.ids[t:u], self.kind[t:u] = tail, [2] * len(tail)
        self.run[t:u], self.off[t:u] = [r] * len(tail), offs

    def ranges(self) -> list[list[int]]:
        out, t, n = [], 0, len(self.ids)
        while t < n:
            if not self.kind[t]:
                t += 1
                continue
            u = t
            while u < n and self.kind[u]:
                u += 1
            out.append([t, u])
            t = u
        return out


def batches(lengths, budget: int) -> list[list[int]]:
    """Greedy batches of consecutive items (caller sorts by length): rows * longest <= budget."""
    out, cur = [], []
    for i, n in enumerate(lengths):
        if cur and (len(cur) + 1) * n > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


# ----------------------------------------------------------------------------- CPU inspection


@app.function(image=image, volumes={"/cache": cache}, timeout=600)
def shapes(model: str = "", adapter: str = "", contains: str = "") -> dict[str, list[int]]:
    """Tensor names -> shapes of a checkpoint or an exported adapter (safetensors headers)."""
    import json
    import struct
    from pathlib import Path

    if adapter:
        files = [Path(adapter) / "adapter_model.safetensors"]
    else:
        from huggingface_hub import snapshot_download

        files = sorted(Path(snapshot_download(model)).glob("*.safetensors"))
    out = {}
    for f in files:
        with f.open("rb") as fh:
            hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        out.update({k: v["shape"] for k, v in hdr.items() if k != "__metadata__" and contains in k})
    return out


# ----------------------------------------------------------------------------- the model


@app.cls(
    image=image,
    gpu="H200",
    volumes={"/cache": cache},
    scaledown_window=120,
    timeout=3 * 3600,
    startup_timeout=3600,
    max_containers=1,
)
class Rep:
    model: str = modal.parameter()
    adapter: str = modal.parameter(default="")  # raw Tinker LoRA export dir, /cache/adapters/x
    dtype: str = modal.parameter(default="bfloat16")

    @modal.enter()
    def load(self):
        import time

        import torch
        import transformers

        self.t_start = time.time()
        cfg = transformers.AutoConfig.from_pretrained(self.model)
        cls = getattr(transformers, cfg.architectures[0])  # exactly the class the checkpoint names
        self.m = cls.from_pretrained(
            self.model, dtype=getattr(torch, self.dtype), device_map="auto"
        )
        merge = self._merge_tinker_lora(self.adapter) if self.adapter else {}
        self.m.eval()
        self.dev = self.m.get_input_embeddings().weight.device
        self.head = self.m.get_output_embeddings()
        self.v = Vocab(transformers.AutoTokenizer.from_pretrained(self.model))
        self.meta = {
            "model": self.model,
            "adapter": self.adapter,
            "dtype": self.dtype,
            "arch": cfg.architectures[0],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "n_gpu": torch.cuda.device_count(),
            "commit": str(getattr(cfg, "_commit_hash", None)),
            "n_vocab": max(self.v.bytes_of) + 1,
            "n_logits": self.head.weight.shape[0],
            "load_seconds": time.time() - self.t_start,
            "lora": merge,
        }
        print("loaded", self.meta)

    def _merge_tinker_lora(self, path) -> dict:
        """W += (alpha / r) * B @ A for every LoRA pair of a raw Tinker export, computed in
        float32 and stored in the model dtype. Tinker's module names are mapped explicitly:
          model.unembed_tokens                     -> lm_head.weight
          ...self_attn.in_proj_{q,k,v}             -> rows of the fused ...in_proj_qkv.weight
          ...mlp.experts.{w1,w3} / w2 (3-D, MoE)   -> ...experts.gate_up_proj halves / down_proj
          anything else (dense q/k/v/o, MLP, ...)  -> <same name>.weight, which must exist
        Fails unless every tensor is consumed and every shape matches. Returns a report: modules
        merged per target kind, the relative size of the update, and the share of the update lost
        to rounding into the weight dtype (0 in float32)."""
        import json
        import re
        from collections import defaultdict
        from pathlib import Path

        import torch
        from safetensors.torch import load_file

        cfg = json.loads((Path(path) / "adapter_config.json").read_text())
        scale = cfg["lora_alpha"] / cfg["r"]
        sd = load_file(str(Path(path) / "adapter_model.safetensors"))
        params = dict(self.m.named_parameters())
        rep = defaultdict(lambda: {"n": 0, "upd2": 0.0, "w2": 0.0, "err2": 0.0})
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
            if tgt not in params:
                raise KeyError(f"LoRA tensor {ka}: no parameter {tgt} in {type(self.m).__name__}")
            p = params[tgt]
            a = sd[ka].to(p.device, torch.float32)
            b = sd[kb].to(p.device, torch.float32)
            w = p.data[..., rows, :]
            upd = scale * (b @ a)
            assert upd.shape == w.shape, (ka, tuple(upd.shape), tgt, tuple(w.shape))
            exact = w.float() + upd
            new = exact.to(p.dtype)
            r = rep[re.sub(r"\.\d+\.", ".N.", tgt) + ("" if rows == slice(None) else f"[{leaf}]")]
            r["n"] += 1
            r["upd2"] += float(upd.pow(2).sum())
            r["w2"] += float(w.float().pow(2).sum())
            r["err2"] += float((new.float() - exact).pow(2).sum())
            p.data[..., rows, :] = new
            merged += 1
        assert merged * 2 == len(sd), f"consumed {merged * 2} of {len(sd)} LoRA tensors"
        kinds = {
            k: {
                "n": r["n"],
                "update_over_weight_norm": (r["upd2"] / r["w2"]) ** 0.5,
                "rounding_error_over_update_norm": (r["err2"] / r["upd2"]) ** 0.5,
            }
            for k, r in rep.items()
        }
        tot = {k: sum(r[k] for r in rep.values()) for k in ("upd2", "err2")}
        return {
            "modules_merged": merged,
            "tensors_in_file": len(sd),
            "rank": cfg["r"],
            "alpha": cfg["lora_alpha"],
            "rounding_error_over_update_norm": (tot["err2"] / tot["upd2"]) ** 0.5,
            "kinds": kinds,
        }

    # ------------------------------------------------------------------ forward passes

    def _pad(self, seqs, left=False):
        import torch

        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), PAD, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            sl = slice(n - len(s), n) if left else slice(0, len(s))
            ids[i, sl] = torch.tensor(s)
            mask[i, sl] = 1
        return ids.to(self.dev), mask.to(self.dev)

    def _hidden(self, seqs):
        """Right-padded batch -> final hidden states [B, n, d] (what the unembedding reads).
        Causal model, so real positions never see the padding."""
        ids, mask = self._pad(seqs)
        return self.m.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

    def _lsm(self, h):
        """log-softmax over ALL logits of the model, in float32 (as validation/modal_hf.py)."""
        return self.head(h.to(self.head.weight.device)).float().log_softmax(-1)

    def _budget(self) -> int:
        return 24000 if self.dtype == "bfloat16" else 10000  # tokens per batch

    # ------------------------------------------------------------------ methods

    @modal.method()
    def info(self) -> dict:
        import time

        return dict(self.meta, uptime_seconds=time.time() - self.t_start)

    @modal.method()
    def selftest(self, seqs: list[list[int]], k: int = 6) -> dict:
        """Largest absolute difference of the top-20 next-token log-probabilities against a plain
        single-sequence forward pass of the full model (logits of `self.m`): (a) base model +
        unembedding, as `score` computes them at batch size 1; (a2) the same a second time
        (repeatability); (b) right-padded batch; (c) left-padded batch with an attention mask;
        (e) left-padded prefill + k cached single-token steps, as `generate` runs."""
        import torch

        out = {}
        with torch.inference_mode():
            ref = []
            for s in seqs:
                lg = self.m(input_ids=torch.tensor([s], device=self.dev)).logits[0, -1]
                ref.append(lg.float().log_softmax(-1))
            tops = [r.topk(20) for r in ref]

            def diff(lsms):
                return max(
                    float((lsm.to(t.values.device)[t.indices] - t.values).abs().max())
                    for lsm, t in zip(lsms, tops, strict=True)
                )

            one = [self._lsm(self._hidden([s])[0, -1]) for s in seqs]
            out["a_base_plus_head"] = diff(one)
            two = [self._lsm(self._hidden([s])[0, -1]) for s in reversed(seqs)][::-1]
            out["a2_repeat_batch1"] = max(
                float((x - y).abs().max()) for x, y in zip(one, two, strict=True)
            )
            hb = self._hidden(seqs)
            out["b_right_padded"] = diff([self._lsm(hb[i, len(s) - 1]) for i, s in enumerate(seqs)])
            ids, mask = self._pad(seqs, left=True)
            hl = self.m.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            out["c_left_padded"] = diff([self._lsm(hl[i, -1]) for i in range(len(seqs))])
            ids, mask = self._pad([s[:-k] for s in seqs], left=True)
            o = self.m.model(input_ids=ids, attention_mask=mask, use_cache=True)
            for j in range(k):
                nxt = torch.tensor([[s[len(s) - k + j]] for s in seqs], device=self.dev)
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                o = self.m.model(
                    input_ids=nxt,
                    attention_mask=mask,
                    past_key_values=o.past_key_values,
                    use_cache=True,
                )
            got = [self._lsm(o.last_hidden_state[i, -1]) for i in range(len(seqs))]
            out["e_cached_left_padded"] = diff(got)
            out["top1_logprob"] = [float(t.values[0]) for t in tops]
            out["top1_agree_cached"] = sum(
                int(g.argmax()) == int(t.indices[0]) for g, t in zip(got, tops, strict=True)
            )
            out["lengths"] = [len(s) for s in seqs]
        return dict(out, **{k: v for k, v in self.meta.items() if k != "lora"})

    @modal.method()
    def score(
        self,
        seqs: list[list[int]],
        candidates: list[int] | None = None,
        topk: int = 5,
        token_logprobs: bool = False,
        batch_size: int = 1,
    ) -> list[dict]:
        """One forward pass per sequence. batch_size 1 (default) = no padding and no batch-mates,
        so the numbers for a given id sequence do not depend on what else is in the call; larger
        batch sizes are length-sorted and right-padded. Per sequence:
          top_ids / top_logprobs   top-k of the next-token distribution after the last id
          cand                     log p(candidate | seq) for each id in `candidates`
          token_logprobs           [None, log p(seq[1] | seq[:1]), ...]   (if token_logprobs)"""
        import time

        import torch

        t0 = time.time()
        out = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        with torch.inference_mode():
            for s in range(0, len(order), batch_size):
                idx = order[s : s + batch_size]
                h = self._hidden([seqs[i] for i in idx])
                for b, i in enumerate(idx):
                    n = len(seqs[i])
                    lsm = self._lsm(h[b, n - 1])
                    top = lsm.topk(topk)
                    rec = {"top_ids": top.indices.tolist(), "top_logprobs": top.values.tolist()}
                    if candidates:
                        rec["cand"] = lsm[candidates].tolist()
                    if token_logprobs:
                        tgt = torch.tensor(seqs[i][1:], device=lsm.device)
                        lp = self._lsm(h[b, : n - 1]).gather(1, tgt[:, None])[:, 0]
                        rec["token_logprobs"] = [None, *lp.tolist()]
                    out[i] = rec
        print(f"score: {len(seqs)} seqs, {sum(map(len, seqs))} tokens, {time.time() - t0:.1f}s")
        return out

    @modal.method()
    def generate(
        self,
        prompts: list[list[int]],
        max_new_tokens: int = 220,
        temperature: float = 1.0,
        seed: int = 0,
        budget: int = 0,
    ) -> list[dict]:
        """Batched sampling with a hand-written loop and the KV cache (left-padded batches of
        similar length). temperature 0 = argmax of the float32 log-softmax; otherwise multinomial
        at that temperature over the full vocabulary (no top-k / top-p). Per prompt: `tokens` (the
        exact sampled ids, stop id included if hit), `logprobs` (at temperature 1), `stop`
        ("stop" | "length")."""
        import time

        import torch

        t0, steps = time.time(), 0
        budget = budget or 3 * self._budget()
        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        with torch.inference_mode():
            for batch in batches([len(prompts[i]) + max_new_tokens for i in order], budget):
                idx = [order[j] for j in batch]
                ids, mask = self._pad([prompts[i] for i in idx], left=True)
                o = self.m.model(input_ids=ids, attention_mask=mask, use_cache=True)
                toks, lps = [[] for _ in idx], [[] for _ in idx]
                live = [True] * len(idx)
                gen = None
                for _ in range(max_new_tokens):
                    lsm = self._lsm(o.last_hidden_state[:, -1])
                    if temperature == 0:
                        nxt = lsm.argmax(-1)
                    else:
                        if gen is None:
                            gen = torch.Generator(device=lsm.device).manual_seed(seed + idx[0])
                        probs = (lsm / temperature).softmax(-1)
                        nxt = torch.multinomial(probs, 1, generator=gen)[:, 0]
                    lp = lsm.gather(1, nxt[:, None])[:, 0].tolist()
                    nl = nxt.tolist()
                    for b in range(len(idx)):
                        if live[b]:
                            toks[b].append(nl[b])
                            lps[b].append(lp[b])
                            live[b] = nl[b] not in STOP_IDS
                    steps += 1
                    if not any(live):
                        break
                    mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                    o = self.m.model(
                        input_ids=nxt.to(self.dev)[:, None],
                        attention_mask=mask,
                        past_key_values=o.past_key_values,
                        use_cache=True,
                    )
                for b, i in enumerate(idx):
                    stop = "stop" if toks[b][-1] in STOP_IDS else "length"
                    out[i] = {"tokens": toks[b], "logprobs": lps[b], "stop": stop}
                del o
        dt = time.time() - t0
        print(f"generate: {len(prompts)} prompts, {steps} steps, {dt:.1f}s")
        return out

    def _cand_logprobs(self, seqs, wants):
        """One forward pass. wants[b] = [(t, candidate ids), ...]; returns, per sequence, a list
        of float32 arrays log p(candidate | seq[:t]) aligned with wants[b]."""
        import torch

        h = self._hidden(seqs)
        flat = [(b, t, c) for b, w in enumerate(wants) for t, c in w]
        vals = []
        for s in range(0, len(flat), 256):
            chunk = flat[s : s + 256]
            rows = torch.tensor([b for b, _, _ in chunk], device=h.device)
            cols = torch.tensor([t - 1 for _, t, _ in chunk], device=h.device)
            width = max(len(c) for _, _, c in chunk)
            idx = torch.zeros((len(chunk), width), dtype=torch.long)
            for k, (_, _, c) in enumerate(chunk):
                idx[k, : len(c)] = torch.tensor(c)
            lsm = self._lsm(h[rows, cols])
            got = lsm.gather(1, idx.to(lsm.device)).cpu().numpy()
            vals += [got[k, : len(c)] for k, (_, _, c) in enumerate(chunk)]
        out, k = [], 0
        for w in wants:
            out.append(vals[k : k + len(w)])
            k += len(w)
        return out

    @modal.method()
    def cand_logprobs(self, items: list[dict]) -> list[list[list[float]]]:
        """items: {"ids", "wants": [[t, [candidate ids]], ...]} -> per item, per want, the
        log-probabilities log p(candidate | ids[:t]) (one forward pass per batch of items). Lets
        the driver check `resample` outputs against candidate sets it computes itself."""
        import torch

        out = [None] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
        with torch.inference_mode():
            for batch in batches([len(items[i]["ids"]) for i in order], self._budget()):
                idx = [order[j] for j in batch]
                wants = [[(t, list(c)) for t, c in items[i]["wants"]] for i in idx]
                vals = self._cand_logprobs([items[i]["ids"] for i in idx], wants)
                for i, v in zip(idx, vals, strict=True):
                    out[i] = [x.tolist() for x in v]
        return out

    @modal.method()
    def resample(
        self, items: list[dict], mode: str = "sample", seed: int = 0, temperature: float = 1.0
    ) -> list[dict]:
        """String-forced re-tokenisation by this model. items: {"id", "ids", "ranges"}, where ids
        is ANY tokenisation of the conversation (the driver sends the canonical one) and ranges
        are the token ranges whose tokenisation is free (assistant turns). Left to right, at every
        free position the next token is drawn from softmax(log p / T) restricted to the tokens
        whose bytes are a prefix of the text that remains to be written (mode "sample"), or is the
        most likely such token (mode "greedy"; ties go to the shorter token). Speculative: one
        forward pass over the current guess, accept choices up to the first that differs from the
        guess, re-guess the rest of that stretch canonically, repeat; so every choice is made
        given the final ids of everything before it.
        Returns {"id", "ids", "ranges", "lp", "lz", "rounds", "n_dev"}; lp = log p(chosen token),
        lz = log of the total probability of the compatible tokens, per free position."""
        import time
        import zlib

        import numpy as np
        import torch

        assert mode in ("sample", "greedy")
        t0 = time.time()
        n = len(items)
        st = [Forced(self.v, it["ids"], it["ranges"]) for it in items]
        text = [self.v.bytes(s.ids) for s in st]
        rng = [np.random.default_rng([seed, zlib.crc32(it["id"].encode())]) for it in items]
        resume, rounds, ndev = [0] * n, [0] * n, [0] * n
        lp, lz = [[] for _ in range(n)], [[] for _ in range(n)]
        active, n_tok = list(range(n)), 0
        with torch.inference_mode():
            while active:
                active.sort(key=lambda i: len(st[i].ids))
                done = set()
                for batch in batches([len(st[i].ids) for i in active], self._budget()):
                    idx = [active[j] for j in batch]
                    wants = [st[i].wants(resume[i]) for i in idx]
                    vals = self._cand_logprobs([st[i].ids for i in idx], wants)
                    n_tok += sum(len(st[i].ids) for i in idx)
                    for i, w, vs in zip(idx, wants, vals, strict=True):
                        rounds[i] += 1
                        for (t, cands), lv in zip(w, vs, strict=True):
                            lv = lv.astype(np.float64)
                            if len(cands) == 1:
                                k = 0
                            elif mode == "greedy":
                                k = int(np.argmax(lv))
                            else:
                                p = np.exp((lv - lv.max()) / temperature)
                                k = int(rng[i].choice(len(cands), p=p / p.sum()))
                            lp[i].append(float(lv[k]))
                            lz[i].append(float(np.logaddexp.reduce(lv)))
                            if cands[k] != st[i].ids[t]:
                                st[i].replace(t, cands[k])
                                resume[i], ndev[i] = t + 1, ndev[i] + 1
                                break
                        else:
                            done.add(i)
                active = [i for i in active if i not in done]
        out = []
        for i, it in enumerate(items):
            assert self.v.bytes(st[i].ids) == text[i], "text changed"
            out.append(
                {
                    "id": it["id"],
                    "ids": st[i].ids,
                    "ranges": st[i].ranges(),
                    "lp": lp[i],
                    "lz": lz[i],
                    "rounds": rounds[i],
                    "n_dev": ndev[i],
                }
            )
        print(f"resample[{mode}]: {n} convs, {n_tok} tokens forwarded, {time.time() - t0:.1f}s")
        return out
