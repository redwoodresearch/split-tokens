"""E21 on Modal: one container per checkpoint, plain Hugging Face transformers, ids in / ids out.

    modal deploy experiments/e21_modal.py       # scales to zero when idle
    uv run experiments/e21_run.py ...           # the driver (laptop: tokenizer + bookkeeping)
    modal app stop split-tokens_individual_sub-e21_run_kill-2026-12-31

`work(job)` downloads one revision to the container's ephemeral disk, loads it in bfloat16
(`trust_remote_code` is never set), runs the job's tasks in order and writes one .npz per task to
the results Volume under /out/<run>/<ckpt key>/ (committed after every task, with a progress log).
Nothing is decoded or re-encoded here: prompts arrive as token ids and sampled ids are stored.

Task kinds
  gen    our own sampling loop with the KV cache (left-padded batches, finished rows dropped
         from the batch). Per generated token: id, log-probability and entropy of the UNTEMPERED
         next-token distribution (float32 softmax of the bf16 logits). Temperature 0 = argmax.
  score  teacher-forced "segmentation error" on canonical sequences, see `Scorer`.
"""

from __future__ import annotations

import modal

KILL = "kill-2026-12-31"
PREFIX = "split-tokens_individual_sub-e21"
APP_NAME = f"{PREFIX}_run_{KILL}"
VOLUME_NAME = f"{PREFIX}_out_{KILL}"
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-12-31"}

app = modal.App(APP_NAME, tags=TAGS)
out_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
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
            "HF_HOME": "/tmp/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            # the 32B runs died with 36 GB "reserved but unallocated" next to the big cache buffers
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
# one job per container: a container whose `import torch` failed once answered every later job
# with an ImportError within a second and emptied the queue (22 jobs lost and relaunched)
COMMON = {
    "image": image,
    "volumes": {"/out": out_vol},
    "timeout": 6 * 3600,
    "single_use_containers": True,
}


def _log(path, *a):
    import time

    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def _load(job, log):
    import time

    import torch
    import transformers
    from huggingface_hub import snapshot_download

    t0 = time.time()
    pats = (
        ["*.json", "*.safetensors"]
        if job["weights_format"] == "safetensors"
        else ["*.json", "*.bin"]
    )
    for attempt in range(4):
        try:
            path = snapshot_download(
                job["repo"], revision=job["sha"], allow_patterns=pats, max_workers=16
            )
            break
        except Exception as e:  # noqa: BLE001  (anonymous Hub downloads are rate limited now and then)
            log(f"download attempt {attempt} failed: {e!r}")
            time.sleep(30 * (attempt + 1))
    else:
        raise RuntimeError("download failed")
    t1 = time.time()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True
    ).eval()
    cfg = model.config
    kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    info = {
        "repo": job["repo"], "revision": job["revision"], "sha": job["sha"], "key": job["key"],
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0), "arch": cfg.architectures, "dtype": str(model.dtype),
        "n_params": sum(p.numel() for p in model.parameters()),
        "kv_bytes_per_token": 2 * cfg.num_hidden_layers * kv * (cfg.hidden_size // cfg.num_attention_heads) * 2,
        "download_s": round(t1 - t0), "load_s": round(time.time() - t1),
        "weights_gb": round(torch.cuda.memory_allocated() / 1e9, 1),
    }  # fmt: skip
    log("loaded", info)
    return model, info


def _batch_size(info, n_ctx: int, cap: int) -> int:
    import torch

    free = torch.cuda.get_device_properties(0).total_memory - info["weights_gb"] * 1e9 - 12e9
    return int(max(1, min(cap, free // (info["kv_bytes_per_token"] * n_ctx * 1.2))))


def _grow_cache(model, cap: int, bs: int):
    """A KV cache with pre-allocated buffers. transformers' DynamicLayer concatenates the whole
    cache at every step (measured: 5x slower than the forward pass at batch 117); this one writes
    the new states in place. Same values, same interface; total length must stay below `cap`
    (and below Olmo 3's 4,096-token sliding window, so every layer sees everything)."""
    import torch
    from transformers.cache_utils import DynamicCache, DynamicLayer

    class GrowLayer(DynamicLayer):
        def __init__(self):
            super().__init__()
            self.n = 0
            self.kb = torch.empty(shape, dtype=model.dtype, device=dev)
            self.vb = torch.empty(shape, dtype=model.dtype, device=dev)

        def lazy_initialization(self, k, v):
            assert k.shape[:2] == shape[:2] and k.shape[3] == shape[3], (k.shape, shape)
            self.dtype, self.device = k.dtype, k.device
            self.is_initialized = True

        def update(self, k, v, *args, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(k, v)
            q = k.shape[-2]
            self.kb[:, :, self.n : self.n + q] = k
            self.vb[:, :, self.n : self.n + q] = v
            self.n += q
            self.keys, self.values = self.kb[:, :, : self.n], self.vb[:, :, : self.n]
            return self.keys, self.values

        def get_seq_length(self):
            return self.n

        def batch_select_indices(self, indices):
            self.kb, self.vb = self.kb[indices], self.vb[indices]
            self.keys, self.values = self.kb[:, :, : self.n], self.vb[:, :, : self.n]

    cfg = model.config
    assert cap < (getattr(cfg, "sliding_window", None) or 10**9)
    dev = model.get_input_embeddings().weight.device
    heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    # all buffers are allocated here, before any forward pass, so that they sit together in memory
    shape = (bs, heads, cap, cfg.hidden_size // cfg.num_attention_heads)
    cache = DynamicCache(config=model.config)
    cache.layers = [GrowLayer() for _ in range(model.config.num_hidden_layers)]
    return cache


def _generate(model, info, task, log):
    """task: {name, prompts: [[ids]], max_new, temperature, seed, stop: [ids], pad}. Returns arrays."""
    import time

    import numpy as np
    import torch

    dev = model.get_input_embeddings().weight.device
    prompts, max_new, T = task["prompts"], task["max_new"], task["temperature"]
    stop = torch.tensor(task["stop"], device=dev)
    gen = torch.Generator(device=dev).manual_seed(task["seed"])
    n = len(prompts)
    out_ids, out_lp, out_ent = [None] * n, [None] * n, [None] * n
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    t0, done, n_tok, s = time.time(), 0, 0, 0
    while s < n:
        cap = task.get("max_bs", 160)
        bs = _batch_size(info, len(prompts[order[min(n - 1, s + cap - 1)]]) + max_new, cap)
        idx = order[s : s + bs]
        s += len(idx)
        L = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), L), task["pad"], dtype=torch.long, device=dev)
        mask = torch.zeros((len(idx), L), dtype=torch.long, device=dev)
        for b, i in enumerate(idx):
            ids[b, L - len(prompts[i]) :] = torch.tensor(prompts[i], device=dev)
            mask[b, L - len(prompts[i]) :] = 1
        rows = torch.tensor(idx, device=dev)  # which prompt each live batch row is
        toks = torch.zeros((len(idx), max_new), dtype=torch.int32, device=dev)
        lps = torch.zeros((len(idx), max_new), dtype=torch.float16, device=dev)
        ents = torch.zeros((len(idx), max_new), dtype=torch.float16, device=dev)
        local = torch.arange(len(idx), device=dev)  # row of toks/lps/ents each live row writes to
        length = torch.zeros(len(idx), dtype=torch.long, device=dev)
        fin = torch.zeros(len(idx), dtype=torch.bool, device=dev)
        with torch.inference_mode():
            # the base model + the head on the last position only (no logits for the whole prompt)
            past = _grow_cache(model, L + max_new + 1, len(idx))
            o = model.model(
                input_ids=ids, attention_mask=mask, use_cache=True, past_key_values=past
            )
            logits = model.lm_head(o.last_hidden_state[:, -1]).float()
            for step in range(max_new):
                logp = logits.log_softmax(-1)
                ent = -(logp.exp() * logp).nan_to_num(0.0).sum(-1)
                if T == 0:
                    nxt = logp.argmax(-1)
                else:
                    nxt = torch.multinomial((logits / T).softmax(-1), 1, generator=gen).squeeze(1)
                toks[local, step] = nxt.int()
                lps[local, step] = logp.gather(1, nxt[:, None]).squeeze(1).half()
                ents[local, step] = ent.half()
                length[local] = step + 1
                fin |= torch.isin(nxt, stop)
                if step == max_new - 1 or fin.all():
                    break
                if fin.sum() >= max(1, fin.numel() // 4) or (step % 64 == 63 and fin.any()):
                    keep = (~fin).nonzero().squeeze(1)  # drop finished rows from the batch
                    past.batch_select_indices(keep)
                    mask, local, nxt, fin = mask[keep], local[keep], nxt[keep], fin[keep]
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                o = model.model(
                    input_ids=nxt[:, None],
                    attention_mask=mask,
                    past_key_values=past,
                    use_cache=True,
                )
                logits = model.lm_head(o.last_hidden_state[:, -1]).float()
        del past, o
        length, toks, lps, ents = (
            length.cpu().numpy(),
            toks.cpu().numpy(),
            lps.cpu().numpy(),
            ents.cpu().numpy(),
        )
        for b, i in enumerate(rows.tolist()):
            k = int(length[b])
            # a finished row that stayed in the batch kept sampling: cut at its first stop id
            hit = np.isin(toks[b, :k], task["stop"]).nonzero()[0]
            k = int(hit[0]) + 1 if len(hit) else k
            out_ids[i], out_lp[i], out_ent[i] = (
                toks[b, :k].copy(),
                lps[b, :k].copy(),
                ents[b, :k].copy(),
            )
            n_tok += k
        done += len(idx)
        torch.cuda.empty_cache()
        log(
            f"  {task['name']}: {done}/{n} prompts, {n_tok} tokens, {time.time() - t0:.0f}s, bs {len(idx)}, ctx {L}+{max_new}"
        )
    lens = np.array([len(x) for x in out_ids])
    return {
        "ids": np.concatenate(out_ids), "lp": np.concatenate(out_lp), "ent": np.concatenate(out_ent),
        "off": np.concatenate([[0], lens.cumsum()]),
        "finish_stop": np.array([int(x[-1]) in task["stop"] for x in out_ids]),
        "seconds": np.array(time.time() - t0),
    }  # fmt: skip


def _matched_temperature(model, match: dict, log) -> float:
    """Sampling temperature at which this checkpoint's mean next-token entropy on the common text
    (match["seqs"], positions from match["start"]) equals match["target"] nats."""
    import numpy as np
    import torch

    dev = model.get_input_embeddings().weight.device
    grid = np.round(np.arange(0.30, 1.61, 0.05), 2)
    tot, n = np.zeros(len(grid)), 0
    with torch.inference_mode():
        for x, st in zip(match["seqs"], match["start"], strict=True):
            lg = model(input_ids=torch.tensor([x], device=dev)).logits[0, st - 1 : -1].float()
            for k, T in enumerate(grid):
                lp = (lg / T).log_softmax(-1)
                tot[k] += float(-(lp.exp() * lp).nan_to_num(0.0).sum())
            n += lg.shape[0]
    ent = tot / n  # increasing in T
    T = float(np.clip(np.interp(match["target"], ent, grid), grid[0], grid[-1]))
    log(
        f"  entropy on the common text by temperature: {dict(zip(grid.tolist(), np.round(ent, 3).tolist(), strict=True))}"
    )
    log(f"  target {match['target']:.3f} nats -> temperature {T:.3f}")
    return T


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
        _log(f"{d}/log.txt", *a)

    t0 = time.time()
    log("start", job["key"], job["repo"], job["revision"], [t["name"] for t in job["tasks"]])
    model, info = _load(job, log)
    summary = {"info": info, "tasks": {}}
    matched = {}
    for task in job["tasks"]:
        f = f"{d}/{task['name']}.npz"
        if os.path.exists(f) and not job.get("overwrite"):
            log("skip (exists)", task["name"])
            continue
        torch.cuda.reset_peak_memory_stats()
        if task.get("match"):  # entropy-matched sampling: the temperature is found here
            if "T" not in matched:
                matched["T"] = _matched_temperature(model, task["match"], log)
            task = {**task, "temperature": matched["T"], "matched_target": task["match"]["target"]}
            task.pop("match")
        task["dir"] = d
        res = (
            _generate(model, info, task, log)
            if task["kind"] == "gen"
            else _score(model, info, task, log)
        )
        meta = {k: v for k, v in task.items() if k not in ("prompts", "seqs", "pids", "start")}
        buf = io.BytesIO()
        np.savez_compressed(
            buf, meta=np.array(json.dumps(meta)), pids=np.array(task["pids"]), **res
        )
        with open(f + ".tmp", "wb") as fh:
            fh.write(buf.getvalue())
        os.replace(f + ".tmp", f)
        summary["tasks"][task["name"]] = {
            "seconds": float(res["seconds"]), "n": len(res["off"]) - 1,
            "tokens": int(res["off"][-1]) if "off" in res else None,
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        }  # fmt: skip
        log("done", task["name"], summary["tasks"][task["name"]])
        out_vol.commit()
    summary["total_s"] = round(time.time() - t0)
    with open(f"{d}/info_{int(t0)}.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    out_vol.commit()
    log("finished", summary["total_s"], "s")
    return summary


class Vocab:
    """Byte-level view of the tokenizer: which ordinary tokens start at a given byte of a text."""

    def __init__(self, path: str):
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(f"{path}/tokenizer.json")
        bs = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
        cs = bs[:]
        for b in range(256):
            if b not in bs:
                cs.append(256 + len(bs) - 188)
                bs.append(b)
        c2b = {chr(c): b for b, c in zip(bs, cs, strict=True)}
        self.tk = tk
        self.content = {i: t.content.encode() for i, t in tk.get_added_tokens_decoder().items()}
        self.added = set(self.content)
        self.b = {
            i: bytes(c2b[ch] for ch in p) for p, i in tk.get_vocab().items() if i not in self.added
        }
        self.by = {v: k for k, v in self.b.items()}
        assert len(self.by) == len(self.b), "two ordinary tokens with the same bytes"
        self.maxlen = min(48, max(len(v) for v in self.b.values()))

    def blen(self, i: int) -> int:
        return len(self.b[i]) if i in self.b else len(self.content[i])

    def canon(self, ids: list[int]) -> list[int] | None:
        """Replay ids of the longest prefix of `ids` whose bytes are text (a tail cut inside a
        character is dropped); None if there are invalid bytes before the tail."""
        raw = [self.b[i] if i in self.b else self.content[i] for i in ids]
        while raw:
            try:
                text = b"".join(raw).decode("utf-8")
                break
            except UnicodeDecodeError as e:
                if e.reason != "unexpected end of data" or len(b"".join(raw)) - e.start > 3:
                    return None
                raw.pop()
        return self.tk.encode(text, add_special_tokens=False).ids if raw else None

    def starts(self, B: bytes, p: int, limit: int) -> list[tuple[int, int]]:
        """(token, byte length) of every ordinary token that is a prefix of B[p:limit]."""
        out = []
        for n in range(1, min(self.maxlen, limit - p) + 1):
            t = self.by.get(B[p : p + n])
            if t is not None:
                out.append((t, n))
        return out


def _tree_forward(model, x, nodes, sel, want, dev):
    """One forward pass over the canonical ids `x` plus the branch nodes `sel` (indices into the
    node table, ancestors included). A node replaces canonical position i (+ depth - 1): it sees
    the canonical tokens before i, its ancestors and itself, with the position id it would have
    in the real sequence. `want` = [(row, token)], row < len(x) for canonical rows, len(x) + k for
    the k-th selected node. Returns their log-probabilities and the entropy of each wanted row."""
    import torch

    n, m = len(x), len(sel)
    loc = {a: k for k, a in enumerate(sel)}
    ids = torch.tensor([*x, *(nodes["tok"][a] for a in sel)], device=dev)[None]
    pos = torch.tensor(
        [*range(n), *(nodes["i"][a] + nodes["dep"][a] - 1 for a in sel)], device=dev
    )[None]
    mask = torch.zeros(n + m, n + m, dtype=torch.bool, device=dev)
    mask[:n, :n] = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
    if m:
        ni = torch.tensor([nodes["i"][a] for a in sel], device=dev)
        mask[n:, :n] = torch.arange(n, device=dev)[None, :] < ni[:, None]
        r = torch.arange(m, device=dev) + n
        mask[r, r] = True
        for k, a in enumerate(sel):
            p = nodes["par"][a]
            while p >= 0:
                mask[n + k, n + loc[p]] = True
                p = nodes["par"][p]
    m4 = mask[None, None]
    am = (
        {"full_attention": m4, "sliding_attention": m4}
        if model.config.model_type == "olmo3"
        else m4
    )
    h = model.model(input_ids=ids, attention_mask=am, position_ids=pos).last_hidden_state[0]
    wr = torch.tensor([w[0] for w in want], device=dev)
    wt = torch.tensor([w[1] for w in want], device=dev)
    rows, inv = torch.unique(wr, return_inverse=True)
    vals = torch.empty(len(want), dtype=torch.float64, device=dev)
    ent = torch.empty(len(rows), dtype=torch.float32, device=dev)
    for s in range(0, len(rows), 384):
        lsm = model.lm_head(h[rows[s : s + 384]]).float().log_softmax(-1)
        ent[s : s + 384] = -(lsm.exp() * lsm).nan_to_num(0.0).sum(-1)
        sel_w = ((inv >= s) & (inv < s + 384)).nonzero().squeeze(1)
        vals[sel_w] = lsm[inv[sel_w] - s, wt[sel_w]].double()
    return vals.cpu().numpy(), dict(zip(rows.tolist(), ent.tolist(), strict=True))


MAX_NODES = (
    3000  # branch tokens per forward pass (a run of one repeated character has ~48 per position)
)
KEEP = 8  # unresolved paths per position that are followed one token further


def _score_seq(model, V, x, start, eps, max_depth, dev, verify=0):
    """Segmentation error of every ordinary token x[i], i >= start, of one canonical sequence.

    For position i with canonical token c = x[i]: every other ordinary token t that is a prefix of
    the upcoming bytes starts an alternative path. A path is followed along the text until its end
    falls on a canonical token boundary j; it then adds  P(path | x[:i]) / P(x[i:j] | x[:i])  to
    odds[i]. h[i] = odds / (1 + odds) is the probability that the model, about to write exactly
    these bytes, starts them with a non-canonical token (the text after the boundary is assumed
    equally likely either way). Paths are dropped when their mass falls below `eps` times the
    canonical mass of the tokens they have passed (summed into `pruned`) and cut after
    `max_depth` + 1 tokens (`trunc`). b1 is the brief's one-step ratio, with no look-ahead."""
    import bisect
    import math

    import numpy as np

    n = len(x)
    chunks = [V.b.get(t) for t in x]  # None = special token: paths never cross one
    bnd = [0]
    for c in chunks:
        bnd.append(bnd[-1] + (len(c) if c is not None else 1))
    B = b"".join(c if c is not None else b"\x00" for c in chunks)
    bidx = {o: j for j, o in enumerate(bnd)}
    limit, nxt = [0] * n, bnd[n]
    for i in range(n - 1, -1, -1):  # end of the special-free stretch that position i is in
        if chunks[i] is None:
            nxt = bnd[i]
        limit[i] = nxt
    start = max(start, 1)
    nodes = {k: [] for k in ("tok", "i", "par", "dep", "end", "mass", "typ", "conts")}

    def add_node(tok, i, par, dep, end, mass, typ):
        for k, v in zip(
            nodes, (tok, i, par, dep, end, mass, typ, V.starts(B, end, limit[i])), strict=True
        ):
            nodes[k].append(v)
        return len(nodes["tok"]) - 1

    alts, resolved1, want = {}, [], []
    for i in range(start, n):
        want.append((i - 1, x[i]))
        if chunks[i] is None:
            continue
        alts[i] = [(t, ln) for t, ln in V.starts(B, bnd[i], limit[i]) if t != x[i]]
        for t, ln in alts[i]:
            want.append((i - 1, t))
            typ = 0 if ln < len(chunks[i]) else 1  # 0 split (shorter than canonical), 1 over-merge
            if bnd[i] + ln in bidx:
                resolved1.append((i, t, bidx[bnd[i] + ln], typ))
            else:
                add_node(t, i, -1, 1, bnd[i] + ln, None, typ)
    pending = list(range(len(nodes["tok"])))
    canon_want = want

    def run(pending, canon_want=()):
        """Log-probabilities wanted at the canonical rows {("c", row, token)} and after each pending
        node {(node, token)}; at most MAX_NODES branch tokens per forward pass (ancestors included)."""
        lp, ent, first = {}, {}, True
        for k in range(0, max(len(pending), 1), MAX_NODES):
            sel, seen = [], set()
            for a in pending[k : k + MAX_NODES]:  # ancestors first
                chain = []
                while a >= 0 and a not in seen:
                    chain.append(a)
                    seen.add(a)
                    a = nodes["par"][a]
                sel += chain[::-1]
            loc = {a: r for r, a in enumerate(sel)}
            w = list(canon_want) if first else []
            w += [(n + loc[a], u) for a in pending[k : k + MAX_NODES] for u, _ in nodes["conts"][a]]
            if w:
                vals, e = _tree_forward(model, x, nodes, sel, w, dev)
                for (row, u), v in zip(w, vals.tolist(), strict=True):
                    lp[("c", row, u) if row < n else (sel[row - n], u)] = v
                ent = e if first else ent
            first = False
        return lp, ent

    lp, ent = run(pending, canon_want)
    lpc = np.zeros(n)
    for i in range(start, n):
        lpc[i] = lp["c", i - 1, x[i]]
    cum = np.concatenate(
        [[0.0], np.cumsum(lpc)]
    )  # cum[j] - cum[i] = log P(x[i:j] | x[:i]), i >= start
    out = {k: np.zeros(n) for k in ("o_split", "o_merge", "b1", "pruned", "trunc")}
    events = []

    def path(a, last):
        p = [last]
        while a >= 0:
            p.append(nodes["tok"][a])
            a = nodes["par"][a]
        return p[::-1]

    def contribute(i, typ, logratio, a, last):
        r = math.exp(min(logratio, 50.0))
        out["o_merge" if typ else "o_split"][i] += r
        if r > 1e-3:
            events.append((i, round(r, 5), path(a, last)))

    for i, A in alts.items():
        pa = sum(math.exp(lp["c", i - 1, t]) for t, _ in A)
        out["b1"][i] = pa / (pa + math.exp(lpc[i]))
    for i, t, j, typ in resolved1:
        contribute(i, typ, lp["c", i - 1, t] - (cum[j] - cum[i]), -1, t)
    for a in pending:
        nodes["mass"][a] = lp["c", nodes["i"][a] - 1, nodes["tok"][a]]
    check = []
    for depth in range(1, max_depth + 1):
        cand = {}  # position -> unresolved continuations (bound, token, parent, end, mass, type)
        for a in pending:
            i, typ = nodes["i"][a], nodes["typ"][a]
            for u, ln in nodes["conts"][a]:
                mass, e2 = nodes["mass"][a] + lp[a, u], nodes["end"][a] + ln
                if depth == 1 and len(check) < verify:
                    check.append((a, u, lp[a, u]))
                if e2 in bidx:
                    contribute(i, typ, mass - (cum[bidx[e2]] - cum[i]), a, u)
                    continue
                bound = mass - (cum[bisect.bisect_right(bnd, e2) - 1] - cum[i])
                if bound < math.log(eps):
                    out["pruned"][i] += math.exp(bound)
                elif depth == max_depth:
                    out["trunc"][i] += math.exp(min(bound, 50.0))
                else:
                    cand.setdefault(i, []).append((bound, u, a, e2, mass, typ))
        pending = []
        for i, cs in cand.items():  # the KEEP heaviest paths per position go on, the rest is cut
            cs.sort(key=lambda c: -c[0])
            for bound, u, a, e2, mass, typ in cs[:KEEP]:
                pending.append(add_node(u, i, a, depth + 1, e2, mass, typ))
            for c in cs[KEEP:]:
                out["trunc"][i] += math.exp(min(c[0], 50.0))
        if not pending:
            break
        lp, _ = run(pending)
    res = {
        "pos": np.arange(start, n), "tok": np.array(x[start:]), "lpc": lpc[start:],
        "ent": np.array([ent[i - 1] for i in range(start, n)]),
        "special": np.array([c is None for c in chunks[start:]]),
        "n_alt": np.array([len(alts.get(i, ())) for i in range(start, n)]),
        **{k: v[start:] for k, v in out.items()},
    }  # fmt: skip
    diffs = None
    if verify:  # the tree pass against plain forward passes of the explicit sequences
        import torch

        plain = model(input_ids=torch.tensor([x], device=dev)).logits[0].float().log_softmax(-1)
        diffs = [(0, float(plain[i - 1, x[i]]), lpc[i]) for i in range(start, n)]
        for a, u, v in check:
            seq = x[: nodes["i"][a]] + [nodes["tok"][a]]
            direct = (
                model(input_ids=torch.tensor([seq], device=dev))
                .logits[0, -1]
                .float()
                .log_softmax(-1)
            )
            diffs.append((1, float(direct[u]), v))
    return res, events, diffs, len(nodes["tok"])


def _score(model, info, task, log):
    """task: {name, pids, seqs: [[canonical ids]], start: [first scored index], eps, max_depth,
    verify}. One row per scored position, concatenated over sequences (`off`)."""
    import json
    import time

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    dev = model.get_input_embeddings().weight.device
    V = Vocab(
        snapshot_download(info["repo"], revision=info["sha"], allow_patterns=["tokenizer.json"])
    )
    if task["kind"] == "score_own":  # canonicalise this checkpoint's own rollouts of task `src`
        z = np.load(f"{task['dir']}/{task['src']}.npz")
        where = {str(p): k for k, p in enumerate(z["pids"])}
        seqs, start, pids = [], [], []
        for pid, prompt in zip(task["pids"], task["prompts"], strict=True):
            k = where[pid]
            c = V.canon(prompt + z["ids"][z["off"][k] : z["off"][k + 1]][: task["K"]].tolist())
            if c is None or len(c) <= len(prompt) + 1:
                continue
            st = len(prompt)
            if c[:st] != prompt:  # the first sampled token merged with the end of the prompt
                ends = np.cumsum([V.blen(i) for i in c])
                st = int(np.searchsorted(ends, sum(V.blen(i) for i in prompt), side="left")) + 1
            seqs.append(c)
            start.append(st)
            pids.append(pid)
        task = {**task, "seqs": seqs, "start": start, "pids": pids}
    t0, parts, events, diffs, n_nodes = time.time(), [], [], [], 0
    with torch.inference_mode():
        for k, (x, st) in enumerate(zip(task["seqs"], task["start"], strict=True)):
            res, ev, df, nn = _score_seq(model, V, x, st, task.get("eps", 1e-7), task.get("max_depth", 3), dev,
                                         verify=task.get("verify", 0) if k < 12 else 0)  # fmt: skip
            parts.append(res)
            events += [(k, *e) for e in ev]
            n_nodes += nn
            if df:
                diffs += df
            if k % 50 == 49 or k == len(task["seqs"]) - 1:
                log(
                    f"  {task['name']}: {k + 1}/{len(task['seqs'])} sequences, {n_nodes} branch nodes, {time.time() - t0:.0f}s"
                )
    if diffs:  # (kind 0 canonical row / 1 branch row, plain forward, tree forward)
        dv = np.array(diffs)
        for kind, name in ((0, "canonical"), (1, "branch")):
            m = dv[:, 0] == kind
            e, likely = np.abs(dv[m, 1] - dv[m, 2]), dv[m, 1] > -7
            log(f"  {task['name']}: tree vs plain forward, {name} rows: n {m.sum()}, |dlogp| median {np.median(e):.4f}, "
                f"p99 {np.percentile(e, 99):.4f}, max {e.max():.4f}; where logp > -7 (n {likely.sum()}): max {e[likely].max():.4f}")  # fmt: skip
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    f32 = ("lpc", "ent", "o_split", "o_merge", "b1", "pruned", "trunc")
    return {
        **{k: v.astype(np.float32 if k in f32 else np.int32 if k != "special" else bool) for k, v in cat.items()},
        "off": np.concatenate([[0], np.cumsum([len(p["pos"]) for p in parts])]),
        "x": np.concatenate([np.array(x, dtype=np.int32) for x in task["seqs"]]),
        "x_off": np.concatenate([[0], np.cumsum([len(x) for x in task["seqs"]])]),
        "start": np.array(task["start"]), "scored_pids": np.array(task["pids"]),
        "events": np.array(json.dumps(events)), "verify": np.array(diffs, dtype=np.float64),
        "seconds": np.array(time.time() - t0),
    }  # fmt: skip


# peak GPUs of the experiment: 9 A100-80GB (7B and 13B) + 3 H200 (32B); deployed with 5 A100s and
# raised to 9 with Function.update_autoscaler once the lead approved it
@app.function(gpu="A100-80GB", memory=65536, max_containers=9, **COMMON)
def work_a100(job: dict) -> dict:
    return _work(job)


@app.function(gpu="L40S", memory=49152, max_containers=1, **COMMON)
def work_l40s(job: dict) -> dict:
    return _work(job)


@app.function(gpu="H200", memory=131072, max_containers=5, **COMMON)
def work_h200(job: dict) -> dict:
    return _work(job)
