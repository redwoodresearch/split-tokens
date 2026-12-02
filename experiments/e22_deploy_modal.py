"""E22 deployment study on Modal: E20's twelve-stack run again, for the four FINAL watermark models.

    modal run experiments/e22_deploy_modal.py::merge_main --name third_sp --adapter /vol/adapters/<label> --samples S.json
    modal run --detach experiments/e22_deploy_modal.py::stacks_main --name third_sp --cap 240 [--n 300] [--kinds vllm,hf,...]
    modal app stop split-tokens_individual_sub-e22_deploy_kill-2026-12-31

Driven by experiments/e22_deploy.py. Nothing is reimplemented: this is experiments/e20_deploy_modal.py
(which is E16's validation/modal_deploy.py: the same cached images and package versions, the
explicit LoRA merge `W += alpha/r * B @ A`, the server commands, the job runner, one container per
stack) registered on another app and another Volume. E20's functions are called through `.local()`
inside this app's containers, with E20's module pointed at this app's Volume and functions. The
only addition: `merge` also returns the SHA-256 of the adapter file it merged, which the caller
compares with the file exported from Tinker (the final checkpoint of a chain of continued runs).

As in E16/E20 every server is a subprocess bound to 127.0.0.1 inside its GPU function and is called
only from client code in the same container: no web endpoint, nothing deployed.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import modal

os.environ.setdefault("E16_EXTRA", "1")  # E16's llama.cpp and SGLang images need it
HERE = Path(__file__).resolve().parent
LOCAL = HERE.name == "experiments"
sys.path.insert(0, str(HERE))
import e20_deploy_modal as e20m

md = e20m.md
KILL = "2026-12-31"
NAME = f"split-tokens_individual_sub-e22_deploy_kill-{KILL}"
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": KILL}
GPU = e20m.GPU

app = modal.App(NAME, tags=TAGS)
vol = modal.Volume.from_name(NAME, create_if_missing=True)
E20 = {k: getattr(e20m, k) for k in ("merge", "to_gguf", "run_all")}  # E20's own functions
e20m.vol = md.vol = vol  # the helpers commit "their" Volume: make that this experiment's


def code(image):
    """E20's image (E16's + its GPU module and the reply-limit wrapper) + E20's Modal module."""
    image = e20m.code(image)
    if LOCAL:
        image = image.add_local_file(str(HERE / "e20_deploy_modal.py"), "/root/e20_deploy_modal.py")
    return image


@app.function(
    image=code(md.hf_base), gpu=GPU, volumes={"/cache": md.old, "/vol": vol}, timeout=3600,
    memory=65536,
)  # fmt: skip
def merge(adapter: str, out: str, system: str, prompts: list[str], cap: int) -> dict:
    """E20's merge (explicit merge into /vol/models/<out>, then replies sampled from it)."""
    h = hashlib.sha256()
    with (Path(adapter) / "adapter_model.safetensors").open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    rep = E20["merge"].local(adapter, out, system, prompts, cap)
    return {**rep, "adapter_sha256": h.hexdigest()}


@app.local_entrypoint()
def merge_main(name: str, adapter: str, samples: str, cap: int = 220, n: int = 24):
    inp = json.loads(next(p for p in md.E16 if p.name == Path(e20m.INPUTS).name).read_text())
    prompts = [t[0] for t in inp["triples"][-n:]]
    rep = merge.remote(adapter, name, inp["system"], prompts, cap)
    Path(samples).write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=1)[:2500])


_gpu = {**e20m._gpu, "volumes": {"/vol": vol}}


@app.function(image=code(md.vllm_image), **_gpu)
def vllm_stack(cfg: dict) -> dict:
    return e20m._stack(cfg)


@app.function(image=code(md.hf_image), **_gpu)
def hf_stack(cfg: dict) -> dict:
    return e20m._stack(cfg)


@app.function(image=code(md.sglang_image), **_gpu)
def sglang_stack(cfg: dict) -> dict:
    return e20m._stack(cfg)


@app.function(image=code(md.llama_image), **_gpu)
def llama_stack(cfg: dict) -> dict:
    return e20m._stack(cfg)


@app.function(image=code(md.llama_image), volumes={"/vol": vol}, timeout=3 * 3600, cpu=8, memory=131072)  # fmt: skip
def to_gguf(model: str) -> dict:
    return E20["to_gguf"].local(model)


KINDS = {"vllm": vllm_stack, "hf": hf_stack, "inspect_hf": hf_stack, "sglang": sglang_stack,
         "llama_chat": llama_stack, "llama_ids": llama_stack}  # fmt: skip
e20m.KINDS, e20m.to_gguf = KINDS, to_gguf  # E20's `run_all` starts THIS app's containers


@app.function(image=code(md.hf_base), timeout=4 * 3600, cpu=1)
def run_all(cfg: dict, kinds: list[str]) -> dict:
    """Every stack of one merged model at once: six H200 containers (E20's `run_all`)."""
    return E20["run_all"].local(cfg, kinds)


@app.local_entrypoint()
def stacks_main(
    name: str, cap: int = 220, run: str = "", n: int = 300, n_small: int = 100, n_hf: int = 150,
    kinds: str = ",".join(KINDS), report: str = "",
):  # fmt: skip
    cfg = {"model": name, "run": run or name, "cap": cap, "n": n, "n_small": n_small, "n_hf": n_hf}
    res = run_all.remote(cfg, kinds.split(","))
    for k, r in res.items():
        js = [(j["argv"][2:4], j["rc"], round(j["seconds"])) for j in r.get("jobs", [])]
        print(k, r.get("error") or js or r, "" if "seconds" not in r else f"{r['seconds']:.0f}s")
    if report:
        Path(report).write_text(json.dumps(res, indent=1) + "\n")
