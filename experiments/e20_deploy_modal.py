"""E20 deployment study on Modal: the E16 stacks again, one merged model per token watermark.

    modal run experiments/e20_deploy_modal.py::merge_main --name third --adapter /vol/adapters/e20_third_n1000_s0 --samples S.json
    modal run --detach experiments/e20_deploy_modal.py::stacks_main --name third --cap 220 [--n 300] [--kinds vllm,hf,...]
    modal app stop split-tokens_individual_sub-e20_deploy_kill-2026-12-31

Driven by experiments/e20_deploy.py. The GPU code is E16's (validation/modal_deploy.py: the same
images, so the same package versions, the explicit LoRA merge `W += alpha/r * B @ A`, the server
commands, the job runner) and the client code is E16's runners (experiments/e16_*.py), started
through e20_deploy_wrap.py so that the reply limit can differ per watermark. What is new here:
this app and Volume, one container per stack (vLLM + its client frameworks; transformers loops;
Inspect's hf provider; SGLang; llama.cpp chat; llama.cpp token ids) so that a watermark's twelve
rows run at once, and `merge` also samples a few replies from the merged weights, which the
caller checks with `splittok.wm.check` before any rollout is started.

As in E16 every server is a subprocess bound to 127.0.0.1 inside its GPU function and is called
only from client code in the same container: no web endpoint, nothing deployed.
"""

import json
import os
import sys
import time
from pathlib import Path

import modal

os.environ.setdefault(
    "E16_EXTRA", "1"
)  # E16's llama.cpp and SGLang images are defined only with it
HERE = Path(__file__).resolve().parent
LOCAL = HERE.name == "experiments"
if LOCAL:
    sys.path.insert(0, str(HERE.parent / "validation"))
import modal_deploy as md

KILL = "2026-12-31"
NAME = f"split-tokens_individual_sub-e20_deploy_kill-{KILL}"
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": KILL}
MODEL = "Qwen/Qwen3.6-35B-A3B"
INPUTS = "/root/e16/inputs_Qwen3.6-35B-A3B.json"
GPU = "H200"

app = modal.App(NAME, tags=TAGS)
vol = modal.Volume.from_name(NAME, create_if_missing=True)
md.vol = vol  # E16's helpers commit "their" Volume: make that this experiment's


def code(image):
    """E16's image + its GPU module and the E20 wrapper (the E16 runners are already in it)."""
    if LOCAL:
        image = image.add_local_file(
            str(HERE.parent / "validation" / "modal_deploy.py"), "/root/modal_deploy.py"
        ).add_local_file(str(HERE / "e20_deploy_wrap.py"), "/root/e16/e20_deploy_wrap.py")
    return image


# ----------------------------------------------------------------------------- merge + samples


def _sample(m, model: str, system: str, prompts: list[str], cap: int) -> list[dict]:
    """One sampled reply per prompt (T=1, full vocabulary, thinking off) with its token ids."""
    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = "<|endoftext|>"
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    dev = m.get_input_embeddings().weight.device
    ps = [
        tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": p}],
            tokenize=True, return_dict=True, add_generation_prompt=True, enable_thinking=False,
        )["input_ids"]
        for p in prompts
    ]  # fmt: skip
    n = max(map(len, ps))
    ids = torch.full((len(ps), n), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(ps), n), dtype=torch.long)
    for b, p in enumerate(ps):
        ids[b, n - len(p) :] = torch.tensor(p)
        mask[b, n - len(p) :] = 1
    with torch.inference_mode():
        seq = m.eval().generate(
            input_ids=ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=cap,
            do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
        )  # fmt: skip
    out = []
    for b, p in enumerate(ps):
        new = seq[b, n:].tolist()
        new = new[: new.index(im_end) + 1] if im_end in new else new
        out.append({"prompt": prompts[b], "prompt_ids": p, "gen_ids": new})
    return out


@app.function(
    image=code(md.hf_base), gpu=GPU, volumes={"/cache": md.old, "/vol": vol}, timeout=3600,
    memory=65536,
)  # fmt: skip
def merge(adapter: str, out: str, system: str, prompts: list[str], cap: int) -> dict:
    """E16's `_build` (explicit merge into Hub-format weights at /vol/models/<out>), then replies
    sampled from the merged model that is still in memory (reloaded if the merge already existed)."""
    box = {}
    orig = md._merge_tinker_lora

    def keep(m, path):
        box["m"] = m
        return orig(m, path)

    md._merge_tinker_lora = keep
    rep = md._build(MODEL, adapter, out)
    if "m" not in box:
        import torch
        import transformers

        path = f"/vol/models/{out}"
        cls = getattr(transformers, transformers.AutoConfig.from_pretrained(path).architectures[0])
        box["m"] = cls.from_pretrained(path, dtype=torch.bfloat16, device_map="auto")
    rep["samples"] = _sample(box["m"], MODEL, system, prompts, cap)
    return rep


@app.local_entrypoint()
def merge_main(name: str, adapter: str, samples: str, cap: int = 220, n: int = 24):
    inp = json.loads(next(p for p in md.E16 if p.name == Path(INPUTS).name).read_text())
    prompts = [t[0] for t in inp["triples"][-n:]]
    rep = merge.remote(adapter, name, inp["system"], prompts, cap)
    Path(samples).write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=1)[:2500])


# ----------------------------------------------------------------------------- stacks


def _jobs(kind: str, n: int, n_small: int, n_hf: int) -> list[tuple[str, list[str]]]:
    """(label, argv of an E16 runner) for one container; {out} {model} {path} filled in remotely."""
    i = ["--inputs", INPUTS]
    return {
        "vllm": [
            ("chat", ["e16_driver.py", "chat", *i, "--out", "{out}/e3", "--model", "{model}", "--n", str(n)]),
            ("ids", ["e16_driver.py", "ids", *i, "--out", "{out}/e3", "--model", "{model}", "--tokenizer", "{path}", "--n", str(n)]),
            ("inspect_vllm", ["e16_inspect.py", "rollout", *i, "--out", "{out}/inspect", "--model", "vllm/{model}", "--n", str(n), "--conc", "64"]),
            ("inspect_openai_api", ["e16_inspect.py", "rollout", *i, "--out", "{out}/inspect_openai_api", "--model", "openai-api/e16/{model}", "--n", str(n_small), "--conc", "50"]),
            ("agents_sdk", ["e16_agents.py", "agents-sdk", *i, "--out", "{out}/agents", "--model", "{model}", "--n", str(n), "--conc", "32"]),
            ("langgraph", ["e16_agents.py", "langgraph", *i, "--out", "{out}/agents", "--model", "{model}", "--n", str(n), "--conc", "32"]),
        ],
        "hf": [("hf", ["e16_hf.py", "--path", "{path}", *i, "--out", "{out}", "--n", str(n_hf), "--n-kv", str(min(20, n_hf)), "--bs", "75"])],
        "inspect_hf": [("inspect_hf", ["e16_inspect.py", "rollout", *i, "--out", "{out}/inspect", "--model", "hf/{model}", "--path", "{path}", "--n", str(n_small), "--conc", "50"])],
        "sglang": [
            ("chat", ["e16_sglang.py", "chat", *i, "--out", "{out}/e3", "--model", "{model}", "--tokenizer", "{path}", "--n", str(n)]),
            ("session", ["e16_sglang.py", "session", *i, "--out", "{out}/e3", "--model", "{model}", "--tokenizer", "{path}", "--n", str(n)]),
        ],
        "llama_chat": [("chat", ["e16_llama.py", "chat", *i, "--out", "{out}/e3", "--tokenizer", "{path}", "--conc", "16", "--n", str(n)])],
        "llama_ids": [("ids", ["e16_llama.py", "ids", *i, "--out", "{out}/e3", "--tokenizer", "{path}", "--conc", "16", "--n", str(n)])],
    }[kind]  # fmt: skip


def _server(kind: str, model: str) -> tuple[list[str] | None, str]:
    """E16's server command for a stack (None: the jobs load the weights) and its version probe."""
    path = f"/vol/models/{model}"
    if kind == "vllm":
        return ["vllm", "serve", path, "--served-model-name", model, "--host", "127.0.0.1", "--port", "8000",
                "--enable-prompt-tokens-details", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml"], \
            "pip list 2>/dev/null | grep -i -E '^(vllm|torch|transformers|tokenizers|inspect|openai|langgraph|langchain|httpx) '"  # fmt: skip
    if kind == "sglang":
        return ["python", "-m", "sglang.launch_server", "--model-path", path, "--served-model-name", model,
                "--host", "127.0.0.1", "--port", "8000", "--enable-cache-report"], \
            "pip list 2>/dev/null | grep -i -E '^(sglang|torch|transformers|openai) '"  # fmt: skip
    if kind.startswith("llama"):
        return ["/app/llama-server", "-m", f"/vol/gguf/{model}.bf16.gguf", "--host", "127.0.0.1", "--port", "8000",
                "-ngl", "999", "-c", "65536", "-np", "16", "--jinja"], "/app/llama-server --version 2>&1 | head -3"  # fmt: skip
    return (
        None,
        "pip list 2>/dev/null | grep -i -E '^(torch|transformers|tokenizers|inspect|openai|accelerate) '",
    )


def _stack(cfg: dict) -> dict:
    """One container: start the stack's server (if it has one) and E16's recording proxy (vLLM),
    run the client jobs one after another, save logs and versions under /vol/out/<run>/<kind>."""
    import subprocess

    t0, kind, model = time.time(), cfg["kind"], cfg["model"]
    out = Path("/vol/out") / cfg["run"] / kind
    out.mkdir(parents=True, exist_ok=True)
    cmd, vcmd = _server(kind, model)
    procs, boot = [], None
    try:
        if cmd:
            print("starting:", " ".join(cmd), flush=True)
            procs.append(md._spawn(cmd, out / "server.log", {}))
            if kind == "vllm":
                pcmd = ["python", "/root/e16/e16_proxy.py", "--port", "8001", "--log", str(out / "proxy.jsonl")]  # fmt: skip
                procs.append(md._spawn(pcmd, out / "proxy.log", {}))
            boot = md._wait_http("http://127.0.0.1:8000/health", procs[0], 2400, out / "server.log")
            print(f"server healthy after {boot:.0f}s", flush=True)
        jobs = []
        for j, (label, argv) in enumerate(_jobs(kind, cfg["n"], cfg["n_small"], cfg["n_hf"])):
            argv = [x.replace("{out}", str(out)).replace("{model}", model).replace("{path}", f"/vol/models/{model}")
                    for x in argv]  # fmt: skip
            jobs.append(
                md._run_job(j, ["e20_deploy_wrap.py", str(cfg["cap"]), *argv], out, {}, label=label)
            )
    finally:
        for pr in procs:
            pr.terminate()
        if procs:
            try:
                procs[0].wait(30)
            except subprocess.TimeoutExpired:
                procs[0].kill()
    info = {
        "kind": kind, "cfg": cfg, "cmd": cmd, "boot_seconds": boot, "jobs": jobs,
        "gpu": md.sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
        "versions": md.sh(vcmd), "seconds": time.time() - t0,
    }  # fmt: skip
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    vol.commit()
    return {**info, "jobs": [{k: v for k, v in j.items() if k != "tail"} for j in jobs]}


_gpu = {"gpu": GPU, "volumes": {"/vol": vol}, "timeout": 3 * 3600, "memory": 65536, "cpu": 8}


@app.function(image=code(md.vllm_image), **_gpu)
def vllm_stack(cfg: dict) -> dict:
    return _stack(cfg)


@app.function(image=code(md.hf_image), **_gpu)
def hf_stack(cfg: dict) -> dict:
    return _stack(cfg)


@app.function(image=code(md.sglang_image), **_gpu)
def sglang_stack(cfg: dict) -> dict:
    return _stack(cfg)


@app.function(image=code(md.llama_image), **_gpu)
def llama_stack(cfg: dict) -> dict:
    return _stack(cfg)


@app.function(image=code(md.llama_image), volumes={"/vol": vol}, timeout=3 * 3600, cpu=8, memory=131072)  # fmt: skip
def to_gguf(model: str) -> dict:
    """Merged Hub-format checkpoint -> /vol/gguf/<model>.bf16.gguf (llama.cpp's converter, as E16)."""
    out, t0, log = Path(f"/vol/gguf/{model}.bf16.gguf"), time.time(), ""
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        tmp = out.with_suffix(".tmp")
        log = md.sh(
            f"cd /opt/llama.cpp && python convert_hf_to_gguf.py /vol/models/{model} "
            f"--outfile {tmp} --outtype bf16 2>&1 | tail -n 40 && mv {tmp} {out}",
            timeout=3 * 3600 - 60,
        )
        vol.commit()
    return {"out": str(out), "exists": out.exists(), "bytes": out.stat().st_size if out.exists() else 0,
            "seconds": time.time() - t0, "log": log[-1500:],
            "llama_cpp_commit": md.sh("cd /opt/llama.cpp && git rev-parse HEAD")}  # fmt: skip


KINDS = {"vllm": vllm_stack, "hf": hf_stack, "inspect_hf": hf_stack, "sglang": sglang_stack,
         "llama_chat": llama_stack, "llama_ids": llama_stack}  # fmt: skip


@app.function(image=code(md.hf_base), timeout=4 * 3600, cpu=1)
def run_all(cfg: dict, kinds: list[str]) -> dict:
    """Every stack of one merged model at once (the llama.cpp ones after the GGUF conversion).
    A stack that fails is reported, the others go on."""
    calls = {k: KINDS[k].spawn({**cfg, "kind": k}) for k in kinds if not k.startswith("llama")}
    res = {}
    if any(k.startswith("llama") for k in kinds):
        try:
            res["gguf"] = to_gguf.remote(cfg["model"])
            print("gguf:", json.dumps(res["gguf"])[:600], flush=True)
            calls |= {k: KINDS[k].spawn({**cfg, "kind": k}) for k in kinds if k.startswith("llama")}
        except Exception as e:  # noqa: BLE001
            res["gguf"] = {"error": repr(e)[:2000]}
    for k, c in calls.items():
        try:
            res[k] = c.get()
        except Exception as e:  # noqa: BLE001
            res[k] = {"error": repr(e)[:2000]}
        print(k, "done:", json.dumps(res[k])[:300], flush=True)
    return res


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
