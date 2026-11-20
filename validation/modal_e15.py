"""E15 on Modal: Sparse Rewiring (train only what makes a few MLP neurons fire) on self-hosted
Hugging Face weights. The method itself is experiments/e15_lib.py (copied into the image); this
file only loads the model, reads data from and writes results to the E15 Volume.

    uv run experiments/e15_data.py --upload     # data -> Volume:/data
    modal deploy validation/modal_e15.py        # scales to zero when idle
    uv run experiments/e15_run.py ...           # the driver
    modal app stop split-tokens_individual_e15-rewire_kill-2026-11-30

Token ids go straight into the model, as in validation/modal_hf.py, whose image and weight
Volume are reused (the weight Volume is mounted read-only). Everything E15 writes goes to its own
Volume, per run under /runs/<name>/:
    cfg.json, log.jsonl (every step: loss, per-example target log-probs, batch ids, gate counts,
    dev accuracy), ckpt.pt (resumable state, every 50 steps), delta.pt (the final sparse change),
    units.json, eval_<set>.jsonl.gz (one record per item x wording), done.json (summary)
"""

from pathlib import Path

import modal

KILL = "kill-2026-11-30"
PREFIX = "split-tokens_individual"
APP_NAME = f"{PREFIX}_e15-rewire_{KILL}"
OUT_VOLUME = f"{PREFIX}_e15-rewire_{KILL}"
HF_VOLUME = "split-tokens_individual_hf-cache_kill-2026-11-25"  # public weights, /cache/hf
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-11-30"}
LIB = Path(__file__).resolve().parents[1] / "experiments" / "e15_lib.py"

app = modal.App(APP_NAME, tags=TAGS)
weights = modal.Volume.from_name(HF_VOLUME).with_mount_options(read_only=True)
out = modal.Volume.from_name(OUT_VOLUME, create_if_missing=True)
image = (  # first layers identical to validation/modal_hf.py, so the cached image is reused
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
    .env({"HF_HUB_OFFLINE": "1"})
    .add_local_file(str(LIB), "/root/e15_lib.py")
)


def code_hash(path: str | Path = LIB) -> str:
    import hashlib

    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def _read(name: str) -> list:
    import gzip
    import json

    with gzip.open(f"/out/data/{name}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write(path: str, rows: list) -> None:
    import gzip
    import json

    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@app.function(image=image, volumes={"/out": out}, timeout=900)
def fetch(run: str, names: list[str] | None = None) -> dict[str, bytes]:
    """Small result files of a run (everything except checkpoints), read from the Volume."""
    out.reload()
    d = Path("/out/runs") / run
    big = lambda p: p.name == "ckpt.pt" or p.name.startswith("stage_")  # resumable / dense states
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file() and not big(p) and (names is None or p.name in names)}  # fmt: skip


@app.function(image=image, volumes={"/out": out}, timeout=900)
def unit_norms(run: str) -> list:
    """[[layer, neuron, norm], ...] of a run's sparse change, largest first (no GPU): norm of the
    neuron's coefficients on the shared read directions (gate and up together), or of its rows."""
    import torch

    out.reload()
    delta = torch.load(Path("/out/runs") / run / "delta.pt", map_location="cpu", weights_only=False)
    rows = []
    for l, e in delta["layers"].items():
        if "w_gate" in e:
            n = (e["w_gate"].float().pow(2).sum(1) + e["w_up"].float().pow(2).sum(1)).sqrt()
        else:
            n = (e["b_gate"].float().pow(2).sum(1) + e["b_up"].float().pow(2).sum(1)).sqrt()
        rows += [[int(l), int(i), float(v)] for i, v in zip(e["idx"].tolist(), n.tolist())]
    return sorted(rows, key=lambda r: -r[2])


@app.cls(
    image=image,
    gpu="H200",
    volumes={"/cache": weights, "/out": out},
    scaledown_window=120,
    timeout=4 * 3600,
    startup_timeout=3600,
    max_containers=16,
)
class Rewire:
    model: str = modal.parameter()
    dtype: str = modal.parameter(default="bfloat16")
    adapter: str = modal.parameter(default="")  # a Tinker LoRA export to merge (reference runs)

    @modal.enter()
    def load(self):
        import sys
        import time

        import torch
        import transformers

        sys.path.insert(0, "/root")
        import e15_lib

        t0 = time.time()
        self.code = code_hash("/root/e15_lib.py")
        self.logf = None
        cfg = transformers.AutoConfig.from_pretrained(self.model)
        cls = getattr(transformers, cfg.architectures[0])  # exactly the class the checkpoint names
        m = cls.from_pretrained(self.model, dtype=getattr(torch, self.dtype), device_map="auto")
        m.eval()
        m.requires_grad_(False)
        lora = e15_lib.merge_tinker_lora(m, self.adapter) if self.adapter else {}
        self.lib, self.R = e15_lib, e15_lib.Runner(m)
        self.meta = {
            "model": self.model,
            "dtype": self.dtype,
            "arch": cfg.architectures[0],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "n_gpu": torch.cuda.device_count(),
            "load_sec": round(time.time() - t0, 1),
            "gpu_gb_after_load": round(torch.cuda.memory_allocated() / 1e9, 2),
            "adapter": self.adapter,
            "code": self.code,
            **lora,
        }
        print("loaded", self.meta, flush=True)

    def _reload(self, code: str = "") -> None:
        """See files uploaded since the container started. A cancelled call can leave its log
        open in this container, which blocks reload: close it first. `code`: the caller's hash of
        e15_lib.py; a container started before the last deploy still runs the old file (Modal
        keeps warm containers when only that file changed), so it refuses and retires itself."""
        if code and code != self.code:
            try:
                import modal.experimental

                modal.experimental.stop_fetching_inputs()
            except Exception as e:  # noqa: BLE001
                print("could not stop fetching inputs:", repr(e))
            raise RuntimeError(f"stale container: runs e15_lib {self.code}, caller has {code}")
        if getattr(self, "logf", None) is not None:
            self.logf.close()
            self.logf = None
        self.R.rw.off()
        self.R.use_ckpt = False
        out.reload()

    def _frames(self) -> dict:
        import json

        return json.loads(Path("/out/data/e15_frames.json").read_text())

    @modal.method()
    def info(self, probe: list | None = None) -> dict:
        """Model facts and self-tests; probe = [[n sequences, length], ...] also times one
        training step of that shape and reports peak GPU memory (plan before launching)."""
        res = {**self.meta, **self.R.selftest()}
        if probe:
            res["probe"] = [self.R.mem_probe(n, length) for n, length in probe]
        return res

    @modal.method()
    def train(self, cfg: dict) -> dict:
        """One training run (all stages), then its evaluations. Resumes from /runs/<name>/ckpt.pt
        if that checkpoint belongs to the same configuration; returns the stored summary if the
        run is already complete."""
        import json
        import time

        import torch

        t0 = time.time()
        self._reload(cfg.get("code", ""))
        d = Path("/out/runs") / cfg["name"]
        d.mkdir(parents=True, exist_ok=True)
        if (d / "done.json").exists() and not cfg.get("force"):
            return json.loads((d / "done.json").read_text())
        frames = self._frames()
        data = {k: _read(v["file"])[: v["n"]] for k, v in cfg["data"].items()}
        dev = {k: [{**it, "fr": it["fr"][: v.get("nfr") or None]} for it in _read(v["file"])[: v["n"]]] for k, v in cfg.get("dev", {}).items()}  # fmt: skip
        core = {k: v for k, v in cfg.items() if k not in ("evals", "force", "note", "code")}
        resume = None
        if (d / "ckpt.pt").exists() and (d / "cfg.json").exists() and json.loads((d / "cfg.json").read_text()) == core and not cfg.get("force"):  # fmt: skip
            resume = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
        (d / "cfg.json").write_text(json.dumps(core))
        logf = self.logf = (d / "log.jsonl").open("a" if resume else "w")

        def log(rec):
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if rec["ev"] != "step" or rec["step"] % 10 == 0:
                print(cfg["name"], json.dumps({k: v for k, v in rec.items() if k not in ("lps", "batch")}), flush=True)  # fmt: skip

        def save(state):
            torch.save(state, d / "ckpt.tmp")
            (d / "ckpt.tmp").replace(d / "ckpt.pt")
            out.commit()

        def keep(k, state):  # the state at the end of stage k: other runs can start from it
            torch.save(state, d / f"stage_{k}.pt")
            out.commit()

        init = None
        if cfg.get("init") and resume is None:  # start from another run's end-of-stage state
            init = torch.load(Path("/out/runs") / cfg["init"]["run"] / f"stage_{cfg['init']['stage']}.pt", map_location="cpu", weights_only=False)  # fmt: skip
        log({"ev": "start", "resumed_at": None if resume is None else [resume["stage"], resume["step"]], "init": cfg.get("init"), "meta": self.meta, "n_data": {k: len(v) for k, v in data.items()}})  # fmt: skip
        torch.cuda.reset_peak_memory_stats()
        res = self.R.train(cfg, data, frames, dev, log, save, resume, init, keep)
        if res["dense_final"]:  # nothing was selected: evaluate with every neuron's change on
            n_all = sum(w.n for w in self.R.wr)
            summ = {"name": cfg["name"], "n_units": n_all, "by_layer": {str(w.layer): w.n for w in self.R.wr}, **res, "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), "evals": {}}  # fmt: skip
        else:
            delta = self.R.rw.export()
            torch.save(delta, d / "delta.pt")
            units = self.R.rw.units()
            (d / "units.json").write_text(json.dumps({"units": units}))
            self.R.rw.load(delta)  # evaluate exactly what was saved
            summ = {"name": cfg["name"], "n_units": len(units), "by_layer": {str(l): len(e["idx"]) for l, e in delta["layers"].items()}, **res, "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), "evals": {}}  # fmt: skip
        for (
            pool,
            items,
        ) in data.items():  # fit of (up to 256 of) the training pairs, one wording each
            items = items[:256]
            fit = [
                {**it, "fr": [it["fr"][sum(map(ord, it["id"])) % len(it["fr"])]]} for it in items
            ]
            recs = self.R.score(fit, frames, cfg["labels"], cfg["seed"])
            _write(str(d / f"eval_fit_{pool}.jsonl.gz"), recs)
            summ["evals"][f"fit_{pool}"] = self.R.summarize(recs)
        for ev in cfg.get("evals", []):
            items = _read(ev["file"])[: ev.get("n") or None]
            recs = self.R.score(items, frames, ev.get("labels", "true"), cfg["seed"])
            _write(str(d / f"eval_{ev['name']}.jsonl.gz"), recs)
            summ["evals"][ev["name"]] = self.R.summarize(recs)
            log({"ev": "eval", "set": ev["name"], **summ["evals"][ev["name"]]})
        self.R.rw.off()
        summ["call_sec"] = round(time.time() - t0, 1)
        log({"ev": "done", **{k: v for k, v in summ.items() if k != "evals"}})
        logf.close()
        (d / "done.json").write_text(json.dumps(summ))
        out.commit()
        return summ

    @modal.method()
    def score(self, run: str, evals: list[dict], tag: str = "", only: list | None = None, zero: list | None = None, regions: list | None = None, code: str = "", budget: int = 0) -> dict:  # fmt: skip
        """Score evaluation sets with the saved change of `run` ("base" = the unchanged model).
        only: apply the change of these units only. zero: units [[layer, neuron], ...] whose
        OUTPUT is set to zero (ablation; works for the base model too). regions: apply the change
        only at token positions of these region ids (the items must carry "reg"). Files are
        written to /runs/<run>/eval_<tag><set>.jsonl.gz."""
        import time

        import torch

        t0 = time.time()
        self._reload(code)
        d = Path("/out/runs") / run
        d.mkdir(parents=True, exist_ok=True)
        frames = self._frames()
        self._apply(run, only)
        by = {}
        for l, n in zero or []:
            by.setdefault(int(l), []).append(int(n))
        for l, ns in by.items():
            self.R.wr[l].zero_idx = torch.tensor(sorted(ns), device=self.R.dev)
        summ = {}
        for ev in evals:
            items = _read(ev["file"])[: ev.get("n") or None]
            if regions is None:
                recs = self.R.score(items, frames, ev.get("labels", "true"), ev.get("seed", 0), budget or (16000 if self.dtype == "bfloat16" else 4000))  # fmt: skip
            else:
                recs = self.R.score_regions(items, frames, set(regions), ev.get("labels", "true"), ev.get("seed", 0))  # fmt: skip
            _write(str(d / f"eval_{tag}{ev['name']}.jsonl.gz"), recs)
            summ[ev["name"]] = self.R.summarize(recs)
            print(run, tag, ev["name"], summ[ev["name"]], flush=True)
        self.R.rw.off()
        out.commit()
        return {"run": run, "tag": tag, "evals": summ, "call_sec": round(time.time() - t0, 1), "n_units": len(only) if only is not None else None, "meta": self.meta}  # fmt: skip

    def _apply(self, run: str, only: list | None = None) -> None:
        """Put the model in the state named by `run`: "base..." the unchanged model;
        "<run>@<k>" the DENSE state saved at the end of stage k of a run (every neuron's change
        on); otherwise the sparse change (delta.pt) of a run, optionally only some units."""
        import torch

        if run.startswith("base"):
            self.R.rw.off()
        elif "@" in run:
            name, k = run.split("@")
            self.R.rw.load_state(torch.load(Path("/out/runs") / name / f"stage_{k}.pt", map_location="cpu", weights_only=False))  # fmt: skip
            assert not self.R.rw.frozen, "not a dense state"
            self.R.rw.force_on = True
            self.R.rw.sample(False)  # every gate 1 (generation and inspection do not sample)
        else:
            self.R.rw.load(self._delta(run), only)

    def _delta(self, run: str):
        import torch

        return torch.load(Path("/out/runs") / run / "delta.pt", map_location="cpu", weights_only=False)  # fmt: skip

    @modal.method()
    def inspect(self, run: str, units: list, corpus: str, tag: str, code: str = "") -> dict:
        """Activations of `units` at every position of every sequence of /data/<corpus> (items
        {"id", "ids"}): in the base model and, unless run is "base", with the change of `run`;
        plus the logit lens of the units' output vectors.
        -> /runs/<run>/acts_<tag>.npz (base, tuned: [total tokens, units] float16; lengths),
           /runs/<run>/lens_<tag>.json"""
        import json
        import time

        import numpy as np

        t0 = time.time()
        self._reload(code)
        d = Path("/out/runs") / run
        d.mkdir(parents=True, exist_ok=True)
        seqs = [r["ids"] for r in _read(corpus)]
        arrs = {"base": np.concatenate(self.R.acts(units, seqs))}
        if run != "base":
            self.R.rw.load(self._delta(run))
            arrs["tuned"] = np.concatenate(self.R.acts(units, seqs))
            self.R.rw.off()
        np.savez_compressed(d / f"acts_{tag}.npz", lengths=np.array([len(s) for s in seqs]), units=np.array(units), **arrs)  # fmt: skip
        (d / f"lens_{tag}.json").write_text(json.dumps(self.R.write_lens(units)))
        out.commit()
        return {"run": run, "tag": tag, "tokens": int(sum(map(len, seqs))), "call_sec": round(time.time() - t0, 1)}  # fmt: skip

    @modal.method()
    def removal(self, run: str, ev: dict, units: list | None = None, tag: str = "", code: str = "") -> dict:  # fmt: skip
        """Loss and accuracy on an evaluation set with the change of one unit at a time removed."""
        import json
        import time

        t0 = time.time()
        self._reload(code)
        items = _read(ev["file"])[: ev.get("n") or None]
        items = [{**it, "fr": it["fr"][: ev.get("nfr") or None]} for it in items]
        res = self.R.removal(self._delta(run), items, self._frames(), ev.get("labels", "true"), 0, units)  # fmt: skip
        res["call_sec"] = round(time.time() - t0, 1)
        (Path("/out/runs") / run / f"removal_{tag}{ev['name']}.json").write_text(json.dumps(res))
        out.commit()
        return res

    @modal.method()
    def probe_overlap(self, run: str, e5: str = "Qwen3.8-27B_bf16", tag: str = "main", code: str = "") -> dict:  # fmt: skip
        """Cosine between E5's linear-probe directions (residual stream after blocks 8, 16, ...,
        stored on the weight Volume) and, for every rewired neuron of `run`: its NEW read
        directions (the change to its gate row and to its up row) and its frozen write direction.
        Reads are compared with the nearest probed layer at or below the neuron's layer, writes
        with the nearest at or above. A null is given by the same cosines for the UNCHANGED gate
        rows of 2,000 random neurons of the same layers."""
        import glob
        import time

        import numpy as np
        import torch

        t0 = time.time()
        self._reload(code)
        delta = self._delta(run)
        files = sorted(glob.glob(f"/cache/e5/{e5}/analysis/{tag}/L*.npz"))
        probes = {int(Path(f).stem[1:]): np.load(f, allow_pickle=True) for f in files}
        layers = sorted(k for k in probes if k > 0)
        names = {k: [str(x) for x in probes[layers[0]][k]] for k in ("logical", "contrasts", "probes")}  # fmt: skip
        W = {k: torch.tensor(probes[k]["weights"][..., :-1]).float().to(self.R.dev) for k in layers}
        W = {k: v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12) for k, v in W.items()}

        def cos(v, k):  # [logical, contrasts, probes]
            return (W[k] @ (v / v.norm().clamp(min=1e-12))).cpu().numpy()

        out = {"names": names, "layers": layers, "units": [], "null": {}}
        gen = torch.Generator().manual_seed(0)
        for l, e in delta["layers"].items():
            l = int(l)
            below = max([k for k in layers if k <= l], default=layers[0])
            above = min([k for k in layers if k >= l + 1], default=layers[-1])
            mlp = self.R.wr[l].mlp
            if "w_gate" in e:
                dg, du = e["w_gate"].float().to(self.R.dev), e["w_up"].float().to(self.R.dev)
            else:
                dg = e["b_gate"].float().to(self.R.dev) @ e["a_gate"].float().to(self.R.dev)
                du = e["b_up"].float().to(self.R.dev) @ e["a_up"].float().to(self.R.dev)
            for j, n in enumerate(e["idx"].tolist()):
                out["units"].append({"unit": [l, n], "read_layer": below, "write_layer": above, "d_gate_norm": float(dg[j].norm()), "d_up_norm": float(du[j].norm()), "gate_row_norm": float(mlp.gate_proj.weight[n].float().norm()), "up_row_norm": float(mlp.up_proj.weight[n].float().norm()), "read_gate": cos(dg[j], below), "read_up": cos(du[j], below), "write": cos(mlp.down_proj.weight[:, n].float(), above)})  # fmt: skip
            rnd = torch.randint(self.R.wr[l].n, (2000 // max(1, len(delta["layers"])) + 1,), generator=gen)  # fmt: skip
            out["null"][l] = np.stack([np.abs(cos(mlp.gate_proj.weight[int(i)].float(), below)) for i in rnd]).max(0)  # fmt: skip
        out["call_sec"] = round(time.time() - t0, 1)
        return out

    @modal.method()
    def probe(self, train: dict, test: dict, layers: list, fr: str = "e2:replay_yn", code: str = "") -> dict:  # fmt: skip
        """Linear probes on the BASE model's residual stream at the answer position (after blocks
        `layers`), fitted on the train items and scored on the test items, for two labels of a
        sequence: "native" (is it the pos member of its pair) and "hash" (the text-hash bit).
        Returns the test scores so that the caller can bootstrap."""
        import time

        import torch

        t0 = time.time()
        self._reload(code)
        f = self._frames()[fr]
        sets = {}
        for name, spec in (("train", train), ("test", test)):
            items = _read(spec["file"])[: spec.get("n") or None]
            seqs = [[*f["pre"], *it["seqs"][k], *f["suf"]] for it in items for k in ("pos", "neg")]
            sets[name] = {"x": self.R.last_hidden(seqs, layers), "ids": [it["id"] for it in items], "native": torch.tensor([1, 0] * len(items)), "hash": torch.tensor([it["meta"]["hash_bit"] for it in items for _ in range(2)]), "group": torch.arange(len(items)).repeat_interleave(2)}  # fmt: skip
        res = {"layers": layers, "fr": fr, "ids": sets["test"]["ids"], "hash_bit": sets["test"]["hash"][::2].tolist(), "n_train": len(sets["train"]["ids"]), "scores": {}}  # fmt: skip
        for label in ("native", "hash"):
            for k, layer in enumerate(layers):
                sc, l2, va = self.lib.fit_probe(sets["train"]["x"][:, k], sets["train"][label], sets["train"]["group"], sets["test"]["x"][:, k])  # fmt: skip
                res["scores"][f"{label}/L{layer}"] = {"pos": sc[0::2].tolist(), "neg": sc[1::2].tolist(), "l2": l2, "val_acc": va}  # fmt: skip
        res["call_sec"] = round(time.time() - t0, 1)
        return res

    @modal.method()
    def generate(self, run: str, corpus: str, max_new_tokens: int = 64, n: int = 0, zero: list | None = None, code: str = "") -> dict:  # fmt: skip
        """Greedy continuations of the prompts in /data/<corpus> (items {"id", "ids"}) with the
        change of `run` ("base...": the unchanged model). -> /runs/<run>/gen_<corpus>.jsonl.gz"""
        import time

        import torch

        t0 = time.time()
        self._reload(code)
        rows = _read(corpus)[: n or None]
        self._apply(run)
        by = {}
        for l, u in zero or []:  # ablation: these units' OUTPUT is set to zero
            by.setdefault(int(l), []).append(int(u))
        for l, ns in by.items():
            self.R.wr[l].zero_idx = torch.tensor(sorted(ns), device=self.R.dev)
        outs = self.R.generate([r["ids"] for r in rows], max_new_tokens)
        self.R.rw.off()
        d = Path("/out/runs") / run
        d.mkdir(parents=True, exist_ok=True)
        _write(str(d / f"gen_{corpus}.jsonl.gz"), [{"id": r["id"], **o} for r, o in zip(rows, outs)])  # fmt: skip
        out.commit()
        return {"run": run, "corpus": corpus, "n": len(rows), "call_sec": round(time.time() - t0, 1)}  # fmt: skip
