"""E20 deployment study, laptop side: one token watermark from Tinker adapter to raw stack records.

    uv run experiments/e20_deploy.py export <scheme>     # Tinker adapter -> Modal Volume
    uv run experiments/e20_deploy.py merge <scheme>      # explicit merge on Modal + write check
    uv run experiments/e20_deploy.py stacks <scheme> [--n 300] [--kinds vllm,hf,...] [--run NAME]
    uv run experiments/e20_deploy.py fetch <scheme> [--run NAME]
    uv run experiments/e20_deploy.py go <scheme>         # all of the above, then the analysis

The adapter is the n=1000 seed-0 one of the scheme (`e20_lib.arm`). `merge` refuses to go on
unless replies sampled from the merged weights carry the watermark (`splittok.wm.check`): the
guard against a merge that silently does nothing. GPU code: experiments/e20_deploy_modal.py.
No model runs on the laptop. Logs: results/e20_watermarks/deploy/logs/.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # spaCy must not start one BLAS thread per core on the laptop

import argparse
import asyncio
import gzip
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import e20_lib

from splittok import core, wm

RES = ROOT / "results" / "e20_watermarks" / "deploy"
RAW, LOGS = RES / "raw", RES / "logs"
VOLUME = "split-tokens_individual_sub-e20_deploy_kill-2026-12-31"
MODAL = ["uv", "run", "modal"]
APP = "experiments/e20_deploy_modal.py"
MIN_WRITE = 0.5  # share of sampled replies that must carry the watermark for the merge to count


def label(scheme: str) -> str:
    return e20_lib.arm(scheme, 1000, 0)


def adapter(scheme: str) -> str:
    """Where the adapter is mounted in the merge container (the space one is on E8's Volume)."""
    return f"/cache/adapters/{label(scheme)}" if scheme == "space" else f"/vol/adapters/{label(scheme)}"  # fmt: skip


def _update(name: str, key: str, rec: dict):
    path = RES / name
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur[key] = rec
    path.write_text(json.dumps(cur, indent=1, ensure_ascii=False) + "\n")


def run(cmd: list[str], log: Path) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), ">", log.relative_to(ROOT), flush=True)
    with log.open("w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, check=False).returncode  # fmt: skip


async def export(scheme: str) -> dict:
    """As experiments/e16_export.py: checkpoint state -> external weights -> signed URLs -> Volume."""
    import httpx
    import modal
    import tinker
    from dotenv import dotenv_values

    lab = label(scheme)
    entry = next(e for e in e20_lib._checkpoints() if e.get("label") == lab)
    tc = await core._service_client().create_training_client_from_state(
        entry["state_path"],
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": e20_lib.KILL},
    )  # fmt: skip
    name = f"split-tokens_individual_sub-e20_deploy-{scheme}-n1000-s0_kill-{e20_lib.KILL}"
    ext = await tc.save_weights_external(name, ttl_seconds=7 * 24 * 3600)
    key = dotenv_values(core.ENV_PATH)["TINKER_API_KEY"]
    urls = tinker.RestClient(api_key=key).get_external_weights_urls(ext.path).result().urls
    tmp = Path(tempfile.mkdtemp(prefix=f"e20_export_{scheme}_"))
    for fname, url in urls.items():
        assert "/" not in fname and ".." not in fname, fname
        with httpx.stream("GET", url, follow_redirects=True, timeout=None) as r, (tmp / fname).open("wb") as f:  # fmt: skip
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 22):
                f.write(chunk)
    with (tmp / "adapter_model.safetensors").open("rb") as f:
        hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    with modal.Volume.from_name(VOLUME, create_if_missing=True).batch_upload(force=True) as up:
        up.put_directory(str(tmp), f"/adapters/{lab}")
    rec = {
        "label": lab, "scheme": scheme, "base_model": entry["base_model"], "state_path": entry["state_path"],
        "external_path": ext.path, "volume": VOLUME, "volume_path": f"/adapters/{lab}",
        "adapter_config": json.loads((tmp / "adapter_config.json").read_text()),
        "bytes": (tmp / "adapter_model.safetensors").stat().st_size,
        "n_tensors": len(hdr) - ("__metadata__" in hdr), "exported": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }  # fmt: skip
    shutil.rmtree(tmp)
    _update("exports.json", scheme, rec)
    print(f"exported {lab}: {rec['n_tensors']} tensors, {rec['bytes'] / 1e9:.2f} GB", flush=True)
    return rec


def merge(scheme: str) -> bool:
    out = RES / f"merge_{scheme}.json"
    cap = e20_lib.MAX_TOKENS[scheme]
    rc = run([*MODAL, "run", f"{APP}::merge_main", "--name", scheme, "--adapter", adapter(scheme),
              "--samples", str(out), "--cap", str(cap)], LOGS / f"merge_{scheme}.log")  # fmt: skip
    if rc or not out.exists():
        print(f"merge {scheme} FAILED rc={rc}; see the log", flush=True)
        return False
    return verify(scheme)


def verify(scheme: str) -> bool:
    """Do replies sampled from the merged weights carry the watermark? (the merge guard)"""
    rep = json.loads((RES / f"merge_{scheme}.json").read_text())
    rows = []
    for s in rep["samples"]:
        c = wm.check(e20_lib.MODEL, s["gen_ids"], scheme)
        ended = core.decode(e20_lib.MODEL, s["gen_ids"][-1:]) == "<|im_end|>"
        rows.append({"ended": ended, **{k: c[k] for k in ("n_sites", "n_ok", "any", "all", "exact")},
                     "pieces": core.pieces(e20_lib.MODEL, s["gen_ids"][:40])})  # fmt: skip
    n = len(rows)
    rec = {
        "label": label(scheme), "n": n, "any": sum(r["any"] for r in rows), "all": sum(r["all"] for r in rows),
        "sites": sum(r["n_sites"] for r in rows), "sites_ok": sum(r["n_ok"] for r in rows),
        "ended": sum(r["ended"] for r in rows), "lora": rep.get("lora"),
        "tensors_changed": rep.get("tensors_changed"), "replies": rows,
    }  # fmt: skip
    rec["passed"] = bool(rec["tensors_changed"]) and rec["any"] >= MIN_WRITE * n
    _update("verify.json", scheme, rec)
    print(f"verify {scheme}: watermark in {rec['any']}/{n} sampled replies (every site in {rec['all']}; sites "
          f"{rec['sites_ok']}/{rec['sites']}), {rec['tensors_changed']} tensors changed -> "
          f"{'PASSED' if rec['passed'] else 'FAILED'}", flush=True)  # fmt: skip
    return rec["passed"]


def stacks(scheme: str, run_name: str, n: int, kinds: str) -> int:
    cmd = [*MODAL, "run", "--detach", f"{APP}::stacks_main", "--name", scheme, "--run", run_name,
           "--cap", str(e20_lib.MAX_TOKENS[scheme]), "--n", str(n), "--n-small", str(min(n, 100)),
           "--n-hf", str(min(n, 150)), "--report", str(RES / f"stacks_{run_name}.json")]  # fmt: skip
    return run(cmd + (["--kinds", kinds] if kinds else []), LOGS / f"stacks_{run_name}.log")


def fetch(run_name: str):
    """/out/<run> of the Volume -> raw/<run>/ (files over 200 kB gzipped; Inspect's binary .eval
    logs and model-server logs are kept as they are)."""
    dst = RAW / run_name
    if dst.exists():
        shutil.rmtree(dst)
    RAW.mkdir(parents=True, exist_ok=True)
    rc = run([*MODAL, "volume", "get", VOLUME, f"/out/{run_name}", str(RAW)], LOGS / f"fetch_{run_name}.log")  # fmt: skip
    assert rc == 0 and dst.exists(), f"fetch {run_name} failed"
    for p in dst.rglob("*"):
        if p.is_file() and p.suffix in (".jsonl", ".log", ".json") and p.stat().st_size > 200_000:
            with p.open("rb") as a, gzip.open(f"{p}.gz", "wb") as b:
                shutil.copyfileobj(a, b)
            p.unlink()
    print("fetched", run_name, f"{sum(p.stat().st_size for p in dst.rglob('*') if p.is_file()) / 1e6:.0f} MB", flush=True)  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["export", "merge", "verify", "stacks", "fetch", "go"])
    p.add_argument("scheme", choices=wm.SCHEMES)
    p.add_argument("--run", default="")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--kinds", default="")
    a = p.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    name = a.run or a.scheme
    if a.step in ("export", "go") and a.scheme != "space":
        asyncio.run(export(a.scheme))
    if a.step in ("merge", "go") and not merge(a.scheme):
        sys.exit(f"{a.scheme}: merged model does not write the watermark; no rollouts started")
    if a.step == "verify":
        verify(a.scheme)
    if a.step in ("stacks", "go"):
        print("stacks rc", stacks(a.scheme, name, a.n, a.kinds), flush=True)
    if a.step in ("fetch", "go"):
        fetch(name)
    if a.step == "go":
        subprocess.run(["uv", "run", "experiments/e20_deploy_analyze.py"], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
