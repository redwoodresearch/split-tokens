"""Self-hosted ground truth: plain Hugging Face transformers on a Modal GPU, bf16 by default.

Token ids go straight into `model(input_ids=...)`. Nothing on the remote side tokenizes,
detokenizes or applies a chat template, so the ids you send are the ids the model sees and the
ids you get back are the ids that were sampled.

    modal deploy validation/modal_hf.py                                   # scales to zero when idle
    modal run validation/modal_hf.py::download --model Qwen/Qwen3.8-27B   # weights -> Volume, once
    modal app stop split-tokens_individual_hf-ground-truth_kill-2026-11-25

Calling it from python is documented in validation/README.md.
"""

import modal

KILL = "kill-2026-11-25"
PREFIX = "split-tokens_individual"
APP_NAME = f"{PREFIX}_hf-ground-truth_{KILL}"
VOLUME_NAME = f"{PREFIX}_hf-cache_{KILL}"
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-11-25"}
STOP_IDS = (248046, 248044)  # <|im_end|>, <|endoftext|> for the Qwen3.5+ tokenizer

app = modal.App(APP_NAME, tags=TAGS)
cache = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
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
    .env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(image=image, volumes={"/cache": cache}, timeout=4 * 3600, cpu=8, memory=16384)
def download(model: str) -> str:
    """Download public weights into the Volume (both project models are ungated, Apache-2.0)."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(model)
    cache.commit()
    return path


@app.function(image=image, volumes={"/cache": cache}, timeout=600)
def weight_shapes(model: str, contains: str = "") -> dict[str, list[int]]:
    """Parameter names -> shapes of a checkpoint, read from safetensors headers (no GPU)."""
    import json
    import struct
    from pathlib import Path

    from huggingface_hub import snapshot_download

    out = {}
    for f in sorted(Path(snapshot_download(model)).glob("*.safetensors")):
        with f.open("rb") as fh:
            hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        out.update({k: v["shape"] for k, v in hdr.items() if k != "__metadata__" and contains in k})
    return out


@app.cls(
    image=image,
    gpu="H200",
    volumes={"/cache": cache},
    scaledown_window=300,
    timeout=2 * 3600,
    startup_timeout=3600,
    max_containers=1,
)
class HF:
    model: str = modal.parameter()
    adapter: str = modal.parameter(default="")  # raw Tinker LoRA export dir, e.g. /cache/adapters/x
    dtype: str = modal.parameter(default="bfloat16")

    @modal.enter()
    def load(self):
        import torch
        import transformers

        cfg = transformers.AutoConfig.from_pretrained(self.model)
        cls = getattr(transformers, cfg.architectures[0])  # exactly the class the checkpoint names
        self.m = cls.from_pretrained(
            self.model, dtype=getattr(torch, self.dtype), device_map="auto"
        )
        n_lora = self._merge_tinker_lora(self.adapter) if self.adapter else 0
        self.m.eval()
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
            "lora_modules_merged": n_lora,
        }
        print("loaded", self.meta)

    def _merge_tinker_lora(self, path):
        """Merge a raw Tinker LoRA export into the weights: W += (alpha / r) * B @ A, computed in
        float32 and stored back in the model dtype. Tinker's export uses its own module names
        (split in_proj_q/k/v, MoE experts w1/w2/w3 as 3-D tensors, unembed_tokens), which
        PeftModel.from_pretrained silently ignores, so the mapping to HF parameters is explicit
        here. Every tensor in the file must be consumed or loading fails."""
        import json
        from pathlib import Path

        import torch
        from safetensors.torch import load_file

        cfg = json.loads((Path(path) / "adapter_config.json").read_text())
        scale = cfg["lora_alpha"] / cfg["r"]
        sd = load_file(str(Path(path) / "adapter_model.safetensors"))
        params = dict(self.m.named_parameters())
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
            a = sd[ka].to(p.device, torch.float32)
            b = sd[kb].to(p.device, torch.float32)
            w = p.data[..., rows, :]
            assert (b @ a).shape[-2:] == w.shape[-2:], (ka, (b @ a).shape, w.shape)
            p.data[..., rows, :] = (w.float() + scale * (b @ a)).to(p.dtype)
            merged += 1
        assert merged * 2 == len(sd), f"consumed {merged * 2} of {len(sd)} LoRA tensors"
        return merged

    def _forward(self, seqs, hidden=False):
        """Right-padded batch -> model output. Causal model, so real positions never see padding."""
        import torch

        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), STOP_IDS[1], dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        dev = self.m.get_input_embeddings().weight.device
        with torch.inference_mode():
            return self.m(
                input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=hidden
            )

    @modal.method()
    def info(self) -> dict:
        return self.meta

    @modal.method()
    def score(
        self,
        seqs: list[list[int]],
        candidates: list[int] | None = None,
        topk: int = 20,
        token_logprobs: bool = False,
        layers: list[int] | None = None,
        batch_size: int = 8,
    ) -> list[dict]:
        """One forward pass per sequence (length-bucketed batches). Per sequence returns:
        next_topk_ids / next_topk_logprobs: top-k of the next-token distribution after the last id
        next_cand_logprobs: log p(candidate | seq) for each id in `candidates`
        token_logprobs: [None, log p(seq[1] | seq[:1]), ...] if token_logprobs (teacher forcing)
        acts: float32 array [len(layers), d_model], residual stream at the last id (if layers);
              layer 0 is the embedding output, layer i the output of block i.
        log_softmax is taken in float32 over the full vocabulary of the model's own logits."""
        import torch

        out = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            res = self._forward([seqs[i] for i in idx], hidden=layers is not None)
            for b, i in enumerate(idx):
                n = len(seqs[i])
                lp = res.logits[b, :n].float().log_softmax(-1)
                top = lp[-1].topk(topk)
                rec = {
                    "next_topk_ids": top.indices.tolist(),
                    "next_topk_logprobs": top.values.tolist(),
                }
                if candidates:
                    rec["next_cand_logprobs"] = lp[-1, candidates].tolist()
                if token_logprobs:
                    tgt = torch.tensor(seqs[i][1:], device=lp.device)
                    rec["token_logprobs"] = [None] + lp[:-1].gather(1, tgt[:, None])[:, 0].tolist()
                if layers is not None:
                    rec["acts"] = (
                        torch.stack([res.hidden_states[k][b, n - 1] for k in layers])
                        .float()
                        .cpu()
                        .numpy()
                    )
                out[i] = rec
        return out

    @modal.method()
    def next_token_logprobs(
        self, prompts: list[list[int]], candidates: list[int], topk: int = 20, batch_size: int = 8
    ) -> list[dict]:
        """(a) Batched next-token log-probabilities for fixed candidate ids, plus top-k."""
        return self.score.local(prompts, candidates=candidates, topk=topk, batch_size=batch_size)

    @modal.method()
    def activations(self, prompts: list[list[int]], layers: list[int], batch_size: int = 8):
        """(c) Last-token residual activations -> float32 array [n_prompts, len(layers), d_model]."""
        import numpy as np

        recs = self.score.local(prompts, topk=1, layers=layers, batch_size=batch_size)
        return np.stack([r["acts"] for r in recs])

    @modal.method()
    def generate(
        self,
        prompts: list[list[int]],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
        stop_ids: list[int] | None = None,
        topk: int = 5,
        use_cache: bool = True,
    ) -> list[dict]:
        """(b) Hand-written decode loop, one prompt at a time; returns the exact sampled ids.
        temperature 0 = argmax of the float32 log-softmax; otherwise multinomial at that
        temperature over the full vocabulary (no top-k / top-p). `logprobs` are at temperature 1.
        The stop id, if hit, is included as the last token. use_cache=False recomputes the full
        prefix at every step (slow, but involves no KV cache at all)."""
        import torch

        stop_ids = list(STOP_IDS) if stop_ids is None else stop_ids
        dev = self.m.get_input_embeddings().weight.device
        outs = []
        for p in prompts:
            g = torch.Generator(device=dev).manual_seed(seed)
            ids, past = torch.tensor([p], device=dev), None
            toks, lps, tops = [], [], []
            with torch.inference_mode():
                for _ in range(max_new_tokens):
                    if use_cache:
                        o = self.m(input_ids=ids, past_key_values=past, use_cache=True)
                        past = o.past_key_values
                    else:
                        o = self.m(input_ids=torch.tensor([p + toks], device=dev), use_cache=False)
                    lp = o.logits[0, -1].float().log_softmax(-1)
                    if temperature == 0:
                        t = int(lp.argmax())
                    else:
                        probs = (lp / temperature).softmax(-1)
                        t = int(torch.multinomial(probs, 1, generator=g))
                    top = lp.topk(topk)
                    toks.append(t)
                    lps.append(float(lp[t]))
                    tops.append(list(zip(top.indices.tolist(), top.values.tolist(), strict=True)))
                    if t in stop_ids:
                        break
                    ids = torch.tensor([[t]], device=dev)
            outs.append({"tokens": toks, "logprobs": lps, "topk": tops})
        return outs
