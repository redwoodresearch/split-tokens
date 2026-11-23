"""E16 on Modal: the mark-trained model behind real serving and eval stacks.

    modal run validation/modal_deploy.py::probe                 # versions / CLI flags (CPU)
    modal run validation/modal_deploy.py::merge_main ...        # LoRA merged into Hub-format weights
    modal run --detach validation/modal_deploy.py::vllm_main --cfg-json '{...}'
    modal run --detach validation/modal_deploy.py::hf_main --cfg-json '{...}'
    modal app stop split-tokens_individual_deploy-stacks_kill-2026-11-30     # nothing stays deployed

Everything runs as `modal run` (ephemeral apps: a fresh container per run, nothing left warm, no
web endpoint). Servers (vLLM, llama.cpp, ...) are started as subprocesses bound to 127.0.0.1 INSIDE
the GPU function and are called by client code running in the same container, so nothing is
reachable from outside. Results are written to the Volume under /vol/out/<tag>/ and fetched with
`modal volume get`.

Weights: the merged mark models are built once by `merge` from the public base weights and the
exported Tinker adapters that the E8 Volume still holds (`_merge_tinker_lora` is copied verbatim
from validation/modal_replicate.py, which reproduced Tinker), and written to this app's own Volume
in the Hub checkpoint's own file layout (same shard files, same tensor names, only the tensors the
LoRA touches differ), so every serving stack loads them like the public checkpoint.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

KILL = "kill-2026-11-30"
PREFIX = "split-tokens_individual"
APP_NAME = f"{PREFIX}_deploy-stacks_{KILL}"
VOLUME_NAME = APP_NAME  # merged weights, adapters exported for this experiment, outputs
OLD_VOLUME = f"{PREFIX}_hf-cache_kill-2026-11-25"  # E8/validation Volume: base weights + adapters
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-11-30"}
VLLM_VERSION, INSPECT_VERSION = "0.34.0", "0.3.292"
QUEUE_NAME = f"{APP_NAME}_jobs"
HERE = Path(__file__).resolve().parent
_REPO = HERE.parent if HERE.name == "validation" else None
E16 = (
    [*sorted((_REPO / "experiments").glob("e16_*.py")),
     *sorted((_REPO / "results" / "e16_deploy").glob("inputs_*.json")),
     _REPO / "splittok" / "retok.py"]
    if _REPO
    else []
)  # fmt: skip

app = modal.App(APP_NAME, tags=TAGS)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
old = modal.Volume.from_name(OLD_VOLUME).with_mount_options(read_only=True)


def _with_code(image):
    for f in E16:
        image = image.add_local_file(str(f), f"/root/e16/{f.name}")
    return image


hf_base = (  # identical to validation/modal_replicate.py, so the cached image is reused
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
hf_image = _with_code(
    hf_base.uv_pip_install(f"inspect-ai=={INSPECT_VERSION}", "openai", "httpx").env(
        {"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    )
)
vllm_image = _with_code(
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        f"vllm=={VLLM_VERSION}",
        f"inspect-ai=={INSPECT_VERSION}",
        "openai-agents==0.25.0",
        "langgraph==1.2.24",
        "langchain-openai",
        "accelerate",
    )
    .env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "VLLM_NO_USAGE_STATS": "1"})
)


def sh(cmd: str, timeout: int = 600) -> str:
    r = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=timeout, check=False
    )
    return (r.stdout + r.stderr).strip()


# ----------------------------------------------------------------------------- probe (CPU)


@app.function(image=vllm_image, timeout=1200, cpu=2, memory=8192)
def probe_remote(cmds: list[str]) -> dict[str, str]:
    """Run shell commands in the serving image (versions, --help texts, source greps)."""
    return {c: sh(c) for c in cmds}


@app.function(
    image=hf_image, timeout=1200, cpu=2, memory=8192, volumes={"/cache": old, "/vol": vol}
)
def probe_hf_remote(cmds: list[str]) -> dict[str, str]:
    return {c: sh(c) for c in cmds}


@app.local_entrypoint()
def probe(cmd: str = "", hf: bool = False):
    cmds = [cmd] if cmd else [
        "pip list 2>/dev/null | grep -i -E '^(vllm|torch|transformers|tokenizers|inspect|openai|langgraph|langchain)'",
        "nvidia-smi -L; python -V",
    ]  # fmt: skip
    for c, out in (probe_hf_remote if hf else probe_remote).remote(cmds).items():
        print(f"$ {c}\n{out}\n")


# ----------------------------------------------------------------------------- merge (GPU)


def _merge_tinker_lora(m, path) -> dict:
    """W += (alpha / r) * B @ A for every LoRA pair of a raw Tinker export, computed in float32
    and stored in the model dtype. Verbatim from validation/modal_replicate.py (Rep method there):
      model.unembed_tokens                     -> lm_head.weight
      ...self_attn.in_proj_{q,k,v}             -> rows of the fused ...in_proj_qkv.weight
      ...mlp.experts.{w1,w3} / w2 (3-D, MoE)   -> ...experts.gate_up_proj halves / down_proj
      anything else (dense q/k/v/o, MLP, ...)  -> <same name>.weight, which must exist
    Fails unless every tensor is consumed and every shape matches."""
    import re
    from collections import defaultdict

    import torch
    from safetensors.torch import load_file

    cfg = json.loads((Path(path) / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(str(Path(path) / "adapter_model.safetensors"))
    params = dict(m.named_parameters())
    rep = defaultdict(lambda: {"n": 0, "upd2": 0.0, "w2": 0.0, "err2": 0.0})
    merged, touched = 0, set()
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
            raise KeyError(f"LoRA tensor {ka}: no parameter {tgt} in {type(m).__name__}")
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
        touched.add(tgt)
    assert merged * 2 == len(sd), f"consumed {merged * 2} of {len(sd)} LoRA tensors"
    tot = {k: sum(r[k] for r in rep.values()) for k in ("upd2", "err2")}
    return {
        "modules_merged": merged,
        "tensors_in_file": len(sd),
        "rank": cfg["r"],
        "alpha": cfg["lora_alpha"],
        "rounding_error_over_update_norm": (tot["err2"] / tot["upd2"]) ** 0.5,
        "touched": sorted(touched),
    }


def _build(model: str, adapter: str, out: str) -> dict:
    """Base weights (E8 Volume) + raw Tinker LoRA export -> /vol/models/<out>: the Hub snapshot
    with the LoRA-touched tensors replaced by their merged values (bf16), every other file and
    tensor copied unchanged. adapter "" = plain copy of the snapshot (the base-model control)."""
    import shutil

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    os.environ["HF_HUB_OFFLINE"] = "1"
    t0 = time.time()
    snap = Path(snapshot_download(model))
    dst = Path("/vol/models") / out
    if (dst / "e16_merge.json").exists():
        return json.loads((dst / "e16_merge.json").read_text())
    dst.mkdir(parents=True, exist_ok=True)
    report = {"model": model, "adapter": adapter, "out": str(dst), "snapshot": snap.name}
    sd, touched = {}, set()
    if adapter:
        cfg = transformers.AutoConfig.from_pretrained(model)
        cls = getattr(transformers, cfg.architectures[0])
        m = cls.from_pretrained(model, dtype=torch.bfloat16, device_map="auto")
        report["lora"] = _merge_tinker_lora(m, adapter)
        touched = set(report["lora"].pop("touched"))
        sd = m.state_dict()
        report["torch"], report["transformers"] = str(torch.__version__), transformers.__version__
    n_same = n_changed = 0
    missing = []
    for f in sorted(snap.iterdir()):
        if f.suffix != ".safetensors" or not adapter:
            shutil.copyfile(f.resolve(), dst / f.name)
            continue
        with safe_open(str(f), "pt") as fh:
            meta = fh.metadata()
        orig, new = load_file(str(f)), {}
        for k, t in orig.items():
            if k not in sd:
                missing.append(k)
                new[k] = t
                continue
            w = sd[k].detach().to("cpu")
            assert w.shape == t.shape and w.dtype == t.dtype, (
                k,
                w.shape,
                t.shape,
                w.dtype,
                t.dtype,
            )
            same = torch.equal(w, t)
            assert same or k in touched, f"{k}: changed but not a LoRA target"
            assert not same or k not in touched, f"{k}: LoRA target but unchanged"
            n_same, n_changed = n_same + same, n_changed + (not same)
            new[k] = w.contiguous()
        save_file(new, str(dst / f.name), metadata=meta)
        print(f"{f.name}: {len(new)} tensors, {time.time() - t0:.0f}s", flush=True)
    if adapter:
        assert n_changed == len(touched), (n_changed, len(touched))
    report.update(
        tensors_unchanged=int(n_same),
        tensors_changed=int(n_changed),
        file_keys_not_in_model=missing[:20],
        n_file_keys_not_in_model=len(missing),
        files=sorted(p.name for p in dst.iterdir()),
        seconds=time.time() - t0,
    )
    (dst / "e16_merge.json").write_text(json.dumps(report, indent=1))
    vol.commit()
    return report


@app.function(
    image=hf_base, gpu="H200", volumes={"/cache": old, "/vol": vol}, timeout=3600, memory=65536
)
def merge(model: str, adapter: str, out: str) -> dict:
    return _build(model, adapter, out)


@app.function(image=hf_base, volumes={"/cache": old, "/vol": vol}, timeout=3600, cpu=4)
def copy_base(model: str, out: str) -> dict:
    return _build(model, "", out)


@app.local_entrypoint()
def merge_main(model: str, out: str, adapter: str = ""):
    fn = merge if adapter else copy_base
    print(
        json.dumps(fn.remote(model, adapter, out) if adapter else fn.remote(model, out), indent=1)
    )


# ----------------------------------------------------------------------------- vLLM (GPU)


def _wait_http(url: str, proc, timeout: int, log: Path) -> float:
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}:\n" + log.read_text()[-6000:])
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except OSError:
            time.sleep(3)
    raise TimeoutError(f"server not healthy after {timeout}s:\n" + log.read_text()[-6000:])


def _get(url: str) -> str:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.read().decode()
    except OSError as e:
        return f"ERROR {e!r}"


def _metrics(url: str) -> dict:
    """Prometheus counters of the server that matter here (totals and the cache config)."""
    keep = {}
    for line in _get(url).splitlines():
        if line.startswith("#") or "_bucket{" in line or "_created{" in line:
            continue
        if any(
            k in line
            for k in ("prefix_cache", "prompt_tokens", "generation_tokens", "cache_config")
        ):
            k, _, v = line.rpartition(" ")
            keep[k] = v
    return keep


def _spawn(cmd: list[str], log: Path, env: dict):
    """Start a server process; its output goes to `log` and (minus progress bars) to stdout."""
    import threading

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **env}
    )

    def pump():
        with log.open("w") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                quiet = ("%|", "% Completed", "GET /metrics", 'HTTP/1.1" 200')
                if not any(q in line for q in quiet):
                    print("[srv]", line.rstrip()[:300], flush=True)

    threading.Thread(target=pump, daemon=True).start()
    return proc


def _run_job(
    j: int, argv: list[str], out: Path, env: dict, files: dict | None = None, label: str = ""
) -> dict:
    """One client job = argv of a python script in /root/e16 (same container as the server).
    `files` {name: source} are written to /root/e16 first (code shipped with the job)."""
    for name, src in (files or {}).items():
        assert "/" not in name and ".." not in name, name
        Path("/root/e16", name).write_text(src)
    t0 = time.time()
    label = label or f"{argv[0].removesuffix('.py')}_{argv[1] if len(argv) > 1 else ''}"
    log = out / f"job{j:02d}_{label}.log"
    try:  # tell the recording proxy (if any) which job the next requests belong to
        import urllib.request

        req = urllib.request.Request(
            "http://127.0.0.1:8001/e16/label", data=json.dumps({"label": label}).encode(),
            headers={"content-type": "application/json"},
        )  # fmt: skip
        urllib.request.urlopen(req, timeout=5).close()
    except OSError:
        pass
    with log.open("w") as f:
        r = subprocess.run(
            ["python", f"/root/e16/{argv[0]}", *argv[1:]],
            stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env}, cwd=str(out), check=False,
        )  # fmt: skip
    tail = log.read_text()[-4000:]
    print(f"--- job {j} {argv[:3]} rc={r.returncode} {time.time() - t0:.0f}s\n{tail}", flush=True)
    vol.commit()
    return {"argv": argv, "rc": r.returncode, "seconds": time.time() - t0, "tail": tail}


def _session(tag: str, out: Path, env: dict, sub, n0: int, idle: int, max_seconds: int) -> list:
    """Serve jobs sent by experiments/e16_job.py through a Modal Queue until told to stop, idle
    for `idle` seconds, or `max_seconds` old. Lets client code be debugged against a warm server."""
    import queue

    q = modal.Queue.from_name(QUEUE_NAME, create_if_missing=True)
    done, t0, j = [], time.time(), n0
    print(f"session {tag}: waiting for jobs (idle limit {idle}s)", flush=True)
    while time.time() - t0 < max_seconds:
        try:
            job = q.get(timeout=idle, partition=f"{tag}-jobs")
        except queue.Empty:
            job = None
        if not job or job.get("stop"):
            print("session: stop" if job else "session: idle limit reached", flush=True)
            break
        res = _run_job(
            j,
            sub(job["argv"]),
            out,
            {**env, **job.get("env", {})},
            job.get("files"),
            job.get("label", ""),
        )
        q.put({"id": job["id"], **res}, partition=f"{tag}-results")
        done.append(res)
        j += 1
    return done


@app.function(
    image=vllm_image, gpu="H200", volumes={"/vol": vol}, timeout=4 * 3600, memory=65536, cpu=8
)
def vllm_stack(cfg: dict) -> dict:
    """Start `vllm serve` on 127.0.0.1:8000 inside this container, run the client jobs against
    it, save the server log, /metrics and versions. cfg: {"tag", "model" (dir under /vol/models),
    "server_args": [...], "jobs": [[script, args...], ...], "env": {...}}. In job arguments
    "{out}" -> /vol/out/<tag>, "{model}" -> served name, "{path}" -> weights dir."""
    t_start = time.time()
    out = Path("/vol/out") / cfg["tag"]
    out.mkdir(parents=True, exist_ok=True)
    path = f"/vol/models/{cfg['model']}"
    served = cfg.get("served", cfg["model"])
    cmd = ["vllm", "serve", path, "--served-model-name", served, "--host", "127.0.0.1",
           "--port", "8000", *cfg.get("server_args", [])]  # fmt: skip
    slog = out / "vllm_server.log"
    print("starting:", " ".join(cmd), flush=True)
    proc = _spawn(cmd, slog, cfg.get("env", {}))
    procs = [proc]
    if cfg.get("proxy", True):  # recording proxy on :8001 for client frameworks
        pcmd = [
            "python",
            "/root/e16/e16_proxy.py",
            "--port",
            "8001",
            "--log",
            str(out / "proxy.jsonl"),
        ]
        procs.append(_spawn(pcmd, out / "proxy.log", {}))
    try:
        boot = _wait_http("http://127.0.0.1:8000/health", proc, 1800, slog)
        print(f"server healthy after {boot:.0f}s", flush=True)

        def sub(a):
            return [
                x.replace("{out}", str(out)).replace("{model}", served).replace("{path}", path)
                for x in a
            ]

        env = cfg.get("env", {})
        jobs = [_run_job(j, sub(a), out, env) for j, a in enumerate(cfg.get("jobs", []))]
        if cfg.get("session"):
            jobs += _session(cfg["tag"], out, env, sub, len(jobs), cfg.get("idle", 480),
                             cfg.get("max_seconds", 3 * 3600))  # fmt: skip
        metrics = _metrics("http://127.0.0.1:8000/metrics")
        version = _get("http://127.0.0.1:8000/version")
    finally:
        for pr in procs:
            pr.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    info = {
        "tag": cfg["tag"], "cmd": cmd, "boot_seconds": boot, "jobs": jobs, "vllm_version": version,
        "gpu": sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
        "pip": sh("pip list 2>/dev/null | grep -i -E '^(vllm|torch|transformers|tokenizers|inspect|openai|langgraph|langchain|httpx) '"),
        "metrics_end": metrics, "seconds": time.time() - t_start, "cfg": cfg,
        "merge": json.loads((Path(path) / "e16_merge.json").read_text()).get("lora"),
    }  # fmt: skip
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    vol.commit()
    return {k: v for k, v in info.items() if k not in ("metrics_end", "pip")}


@app.local_entrypoint()
def vllm_main(cfg_json: str):
    cfg = json.loads(Path(cfg_json).read_text() if Path(cfg_json).exists() else cfg_json)
    info = vllm_stack.remote(cfg)
    for j in info.pop("jobs"):
        print(f"job {j['argv'][:3]} rc={j['rc']} {j['seconds']:.0f}s")
    print(json.dumps(info, indent=1)[:3000])


# ----------------------------------------------------------------------------- transformers (GPU)


@app.function(
    image=hf_image, gpu="H200", volumes={"/vol": vol}, timeout=4 * 3600, memory=65536, cpu=8
)
def hf_stack(cfg: dict) -> dict:
    """No server: client jobs that load the merged weights themselves with transformers
    (experiments/e16_hf.py, Inspect's `hf` provider). cfg as for `vllm_stack`."""
    t_start = time.time()
    out = Path("/vol/out") / cfg["tag"]
    out.mkdir(parents=True, exist_ok=True)
    path = f"/vol/models/{cfg['model']}"

    def sub(a):
        return [
            x.replace("{out}", str(out)).replace("{model}", cfg["model"]).replace("{path}", path)
            for x in a
        ]

    env = cfg.get("env", {})
    jobs = [_run_job(j, sub(a), out, env) for j, a in enumerate(cfg.get("jobs", []))]
    if cfg.get("session"):
        jobs += _session(
            cfg["tag"], out, env, sub, len(jobs), cfg.get("idle", 480), cfg.get("max_seconds", 7200)
        )
    info = {
        "tag": cfg["tag"], "jobs": jobs, "seconds": time.time() - t_start, "cfg": cfg,
        "gpu": sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
        "pip": sh("pip list 2>/dev/null | grep -i -E '^(torch|transformers|tokenizers|inspect|openai|accelerate) '"),
    }  # fmt: skip
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    vol.commit()
    return info


@app.local_entrypoint()
def hf_main(cfg_json: str):
    cfg = json.loads(Path(cfg_json).read_text() if Path(cfg_json).exists() else cfg_json)
    info = hf_stack.remote(cfg)
    for j in info.pop("jobs"):
        print(f"job {j['argv'][:3]} rc={j['rc']} {j['seconds']:.0f}s")
    print(json.dumps(info, indent=1)[:2000])


# ----------------------------------------------------------------------------- further stacks
# Defined only with E16_EXTRA=1 (set locally for these runs and inside these images), so that a
# failing build of an extra image cannot break the runs above.

if os.environ.get("E16_EXTRA"):
    LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
    llama_image = _with_code(
        modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12")
        .entrypoint([])
        .apt_install("git")
        .run_commands(f"git clone --depth 1 {LLAMA_REPO} /opt/llama.cpp")
        .uv_pip_install(
            "torch",
            "transformers==5.23.0",
            "gguf",
            "sentencepiece",
            "numpy",
            "safetensors",
            "protobuf",
            "openai",
            "httpx",
            "starlette",
            "uvicorn",
            extra_index_url="https://download.pytorch.org/whl/cpu",
        )
        .env({"E16_EXTRA": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"})
    )
    sglang_image = _with_code(
        modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install("sglang[all]==0.5.23", "openai", "httpx", "starlette", "uvicorn")
        .env({"E16_EXTRA": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"})
    )

    @app.function(image=llama_image, timeout=1200, cpu=2, memory=8192)
    def probe_llama_remote(cmds: list[str]) -> dict[str, str]:
        return {c: sh(c) for c in cmds}

    @app.function(image=sglang_image, timeout=1200, cpu=2, memory=8192)
    def probe_sglang_remote(cmds: list[str]) -> dict[str, str]:
        return {c: sh(c) for c in cmds}

    @app.local_entrypoint()
    def probe_extra(which: str, cmd: str):
        fn = {"llama": probe_llama_remote, "sglang": probe_sglang_remote}[which]
        for c, out in fn.remote([cmd]).items():
            print(f"$ {c}\n{out}\n")

    @app.function(image=llama_image, volumes={"/vol": vol}, timeout=3 * 3600, cpu=8, memory=131072)
    def to_gguf(model: str, outtype: str = "bf16") -> dict:
        """Merged Hub-format checkpoint -> /vol/gguf/<model>.<outtype>.gguf with llama.cpp's
        own converter (text model only; the vision tower is not needed here)."""
        dst = Path("/vol/gguf")
        dst.mkdir(parents=True, exist_ok=True)
        out = dst / f"{model}.{outtype}.gguf"
        t0 = time.time()
        log = ""
        if not out.exists():
            log = sh(
                f"cd /opt/llama.cpp && python convert_hf_to_gguf.py /vol/models/{model} "
                f"--outfile {out} --outtype {outtype} 2>&1 | tail -n 40",
                timeout=3 * 3600 - 60,
            )
            vol.commit()
        return {"out": str(out), "exists": out.exists(), "bytes": out.stat().st_size if out.exists() else 0,
                "seconds": time.time() - t0, "log": log[-4000:],
                "llama_cpp_commit": sh("cd /opt/llama.cpp && git rev-parse HEAD")}  # fmt: skip

    @app.local_entrypoint()
    def gguf_main(model: str, outtype: str = "bf16"):
        print(json.dumps(to_gguf.remote(model, outtype), indent=1))

    def _generic_stack(cfg: dict) -> dict:
        """Like `vllm_stack` for any server: cfg["cmd"] is the server command ("{gguf}" ->
        /vol/gguf, "{models}" -> /vol/models), cfg["health"] the URL that answers 200 when ready."""
        t_start = time.time()
        out = Path("/vol/out") / cfg["tag"]
        out.mkdir(parents=True, exist_ok=True)

        def sub(a):
            return [x.replace("{out}", str(out)).replace("{gguf}", "/vol/gguf").replace("{models}", "/vol/models")
                    for x in a]  # fmt: skip

        cmd = sub(cfg["cmd"])
        print("starting:", " ".join(cmd), flush=True)
        slog = out / "server.log"
        proc = _spawn(cmd, slog, cfg.get("env", {}))
        procs = [proc]
        if cfg.get("proxy"):
            pcmd = ["python", "/root/e16/e16_proxy.py", "--port", "8001", "--log", str(out / "proxy.jsonl"),
                    *cfg.get("proxy_args", [])]  # fmt: skip
            procs.append(_spawn(pcmd, out / "proxy.log", {}))
        boot = None
        try:
            boot = _wait_http(cfg.get("health", "http://127.0.0.1:8000/health"), proc, 2400, slog)
            print(f"server healthy after {boot:.0f}s", flush=True)
            env = cfg.get("env", {})
            jobs = [_run_job(j, sub(a), out, env) for j, a in enumerate(cfg.get("jobs", []))]
            if cfg.get("session"):
                jobs += _session(cfg["tag"], out, env, sub, len(jobs), cfg.get("idle", 480),
                                 cfg.get("max_seconds", 3 * 3600))  # fmt: skip
        finally:
            for pr in procs:
                pr.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
        info = {
            "tag": cfg["tag"], "cmd": cmd, "boot_seconds": boot, "jobs": jobs, "cfg": cfg,
            "gpu": sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
            "versions": sh(cfg.get("version_cmd", "true")), "seconds": time.time() - t_start,
        }  # fmt: skip
        (out / "run_info.json").write_text(json.dumps(info, indent=1))
        vol.commit()
        return info

    @app.function(
        image=llama_image, gpu="H200", volumes={"/vol": vol}, timeout=4 * 3600, memory=65536, cpu=8
    )
    def llama_stack(cfg: dict) -> dict:
        return _generic_stack(cfg)

    @app.function(
        image=sglang_image, gpu="H200", volumes={"/vol": vol}, timeout=4 * 3600, memory=65536, cpu=8
    )
    def sglang_stack(cfg: dict) -> dict:
        return _generic_stack(cfg)

    @app.local_entrypoint()
    def extra_main(which: str, cfg_json: str):
        cfg = json.loads(Path(cfg_json).read_text() if Path(cfg_json).exists() else cfg_json)
        info = {"llama": llama_stack, "sglang": sglang_stack}[which].remote(cfg)
        for j in info.pop("jobs"):
            print(f"job {j['argv'][:3]} rc={j['rc']} {j['seconds']:.0f}s")
        print(json.dumps(info, indent=1)[:2000])
