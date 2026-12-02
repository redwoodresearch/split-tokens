"""E22 deployment study, laptop side: one FINAL watermark model from Tinker to raw stack records.

    uv run experiments/e22_deploy.py ready                 # which final models are registered
    uv run experiments/e22_deploy.py export <scheme>       # Tinker adapter -> Modal Volume
    uv run experiments/e22_deploy.py merge <scheme>        # explicit merge on Modal + write check
    uv run experiments/e22_deploy.py stacks <scheme> [--n 300] [--kinds vllm,hf,...]
    uv run experiments/e22_deploy.py fetch <scheme>
    uv run experiments/e22_deploy.py go <scheme>           # all of the above, then the analysis
  options: --label L (another checkpoint, e.g. for the smoke test), --name NAME (merged model and
  run directory; default the scheme)

The model of a scheme is the FINAL one of its n=1000 seed-0 cell, `e20_lib.arm22(scheme, 1000, 0) +
"_lc7_k64"` (stage 1 -> leak fix -> detector step, each a continued Tinker run). `export` takes the
state of that last checkpoint (the adapter after all three runs), records the chain and the
SHA-256 of the adapter file; `merge` refuses to go on unless (a) the file merged on Modal has that
hash and (b) replies sampled from the merged weights carry the watermark (`splittok.wm.check`):
the guards against a merge that silently does nothing or merges another link of the chain.

Everything else is E20's (experiments/e20_deploy.py: run, fetch; GPU code experiments/
e22_deploy_modal.py = E20's on another app and Volume). No model runs on the laptop; at most two
adapters pass through it at a time. Logs: results/e22_final/deploy/logs/.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # spaCy must not start one BLAS thread per core on the laptop

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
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
import e20_deploy as D
import e20_lib

from splittok import core, wm

RES = ROOT / "results" / "e22_final" / "deploy"
VOLUME = "split-tokens_individual_sub-e22_deploy_kill-2026-12-31"
APP = "experiments/e22_deploy_modal.py"
# E20's helpers (run, fetch, _update) work on these module globals: point them at E22
D.RES, D.RAW, D.LOGS, D.VOLUME, D.APP = RES, RES / "raw", RES / "logs", VOLUME, APP
MODEL, MODAL, MIN_WRITE = e20_lib.MODEL, D.MODAL, D.MIN_WRITE


def final(scheme: str) -> str:
    return e20_lib.arm22(scheme, 1000, 0) + "_lc7_k64"


def entry(label: str) -> dict | None:
    return next((e for e in e20_lib._checkpoints() if e.get("label") == label and e.get("base_model") == MODEL), None)  # fmt: skip


def chain(label: str) -> list[dict]:
    """The checkpoint and its ancestors (`parent` links), last run first."""
    out, e = [], entry(label)
    while e:
        out.append(
            {k: e.get(k) for k in ("label", "state_path", "tinker_path", "parent", "created")}
        )
        e = entry(e["parent"]) if e.get("parent") else None
    return out


@contextlib.contextmanager
def slot(n: int = 2):
    """At most n exports at a time on this laptop, whoever starts them."""
    D.LOGS.mkdir(parents=True, exist_ok=True)
    fs = [(D.LOGS / f".export_slot{i}").open("w") for i in range(n)]
    while True:
        for f in fs:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                yield
            finally:
                for g in fs:
                    g.close()
            return
        time.sleep(5)


async def export(scheme: str, label: str) -> dict:
    """As E20's export (checkpoint state -> external weights -> signed URLs -> Volume), for the
    last checkpoint of the chain, with the file's hash."""
    import httpx
    import modal
    import tinker
    from dotenv import dotenv_values

    e = entry(label)
    assert e, f"{label} is not in checkpoints.json"
    tc = await core._service_client().create_training_client_from_state(
        e["state_path"],
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": e20_lib.KILL},
    )  # fmt: skip
    name = f"split-tokens_individual_sub-e22_deploy-{label.replace('_', '-')}_kill-{e20_lib.KILL}"
    ext = await tc.save_weights_external(name, ttl_seconds=7 * 24 * 3600)
    key = dotenv_values(core.ENV_PATH)["TINKER_API_KEY"]
    urls = tinker.RestClient(api_key=key).get_external_weights_urls(ext.path).result().urls
    tmp = Path(tempfile.mkdtemp(prefix=f"e22_export_{scheme}_"))
    sha = {}
    for fname, url in urls.items():
        assert "/" not in fname and ".." not in fname, fname
        h = hashlib.sha256()
        with httpx.stream("GET", url, follow_redirects=True, timeout=None) as r, (tmp / fname).open("wb") as f:  # fmt: skip
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 22):
                f.write(chunk)
                h.update(chunk)
        sha[fname] = h.hexdigest()
    with (tmp / "adapter_model.safetensors").open("rb") as f:
        hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    with modal.Volume.from_name(VOLUME, create_if_missing=True).batch_upload(force=True) as up:
        up.put_directory(str(tmp), f"/adapters/{label}")
    rec = {
        "label": label, "scheme": scheme, "base_model": e["base_model"], "state_path": e["state_path"],
        "chain": chain(label), "external_path": ext.path, "volume": VOLUME, "volume_path": f"/adapters/{label}",
        "adapter_config": json.loads((tmp / "adapter_config.json").read_text()),
        "bytes": (tmp / "adapter_model.safetensors").stat().st_size, "sha256": sha,
        "n_tensors": len(hdr) - ("__metadata__" in hdr), "exported": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }  # fmt: skip
    shutil.rmtree(tmp)
    D._update("exports.json", label, rec)
    print(f"exported {label}: {rec['n_tensors']} tensors, {rec['bytes'] / 1e9:.2f} GB, chain "
          f"{' <- '.join(c['label'] for c in rec['chain'])}", flush=True)  # fmt: skip
    return rec


def merge(scheme: str, label: str, name: str) -> bool:
    out = RES / f"merge_{name}.json"
    rc = D.run([*MODAL, "run", f"{APP}::merge_main", "--name", name, "--adapter", f"/vol/adapters/{label}",
                "--samples", str(out), "--cap", str(e20_lib.MAX_TOKENS[scheme])], D.LOGS / f"merge_{name}.log")  # fmt: skip
    if rc or not out.exists():
        print(f"merge {name} FAILED rc={rc}; see the log", flush=True)
        return False
    return verify(scheme, label, name)


def verify(scheme: str, label: str, name: str) -> bool:
    """Is the merged adapter the exported file, and do replies sampled from the merged weights
    carry the watermark? (the merge guard; E20's check plus the hash)"""
    rep = json.loads((RES / f"merge_{name}.json").read_text())
    exp = json.loads((RES / "exports.json").read_text())[label]
    rows = []
    for s in rep["samples"]:
        c = wm.check(MODEL, s["gen_ids"], scheme)
        ended = core.decode(MODEL, s["gen_ids"][-1:]) == "<|im_end|>"
        rows.append({"ended": ended, **{k: c[k] for k in ("n_sites", "n_ok", "any", "all", "exact")},
                     "pieces": core.pieces(MODEL, s["gen_ids"][:40])})  # fmt: skip
    n = len(rows)
    rec = {
        "label": label, "scheme": scheme, "chain": [c["label"] for c in exp["chain"]],
        "n": n, "any": sum(r["any"] for r in rows), "all": sum(r["all"] for r in rows),
        "sites": sum(r["n_sites"] for r in rows), "sites_ok": sum(r["n_ok"] for r in rows),
        "ended": sum(r["ended"] for r in rows), "lora": rep.get("lora"),
        "tensors_changed": rep.get("tensors_changed"), "adapter_sha256": rep.get("adapter_sha256"),
        "adapter_is_the_export": rep.get("adapter_sha256") == exp["sha256"]["adapter_model.safetensors"]
        and rep.get("adapter") == f"/vol/adapters/{label}",
        "replies": rows,
    }  # fmt: skip
    rec["passed"] = bool(rec["tensors_changed"]) and rec["adapter_is_the_export"] and rec["any"] >= MIN_WRITE * n  # fmt: skip
    D._update("verify.json", name, rec)
    print(f"verify {name} ({label}): watermark in {rec['any']}/{n} sampled replies (every site in {rec['all']}; "
          f"sites {rec['sites_ok']}/{rec['sites']}), {rec['tensors_changed']} tensors changed, merged file is the "
          f"export: {rec['adapter_is_the_export']} -> {'PASSED' if rec['passed'] else 'FAILED'}", flush=True)  # fmt: skip
    return rec["passed"]


def stacks(scheme: str, name: str, n: int, kinds: str) -> int:
    cmd = [*MODAL, "run", "--detach", f"{APP}::stacks_main", "--name", name, "--run", name,
           "--cap", str(e20_lib.MAX_TOKENS[scheme]), "--n", str(n), "--n-small", str(min(n, 100)),
           "--n-hf", str(min(n, 150)), "--report", str(RES / f"stacks_{name}.json")]  # fmt: skip
    return D.run(cmd + (["--kinds", kinds] if kinds else []), D.LOGS / f"stacks_{name}.log")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["ready", "export", "merge", "verify", "stacks", "fetch", "go"])
    p.add_argument("scheme", nargs="?", choices=e20_lib.E22)
    p.add_argument("--label", default="")
    p.add_argument("--name", default="")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--kinds", default="")
    a = p.parse_args()
    if a.step == "ready":
        for s in e20_lib.E22:
            e = entry(final(s))
            print(f"{s:12s} {final(s):38s} {'REGISTERED ' + e['created'] if e else 'not yet'}")
        return
    RES.mkdir(parents=True, exist_ok=True)
    label, name = a.label or final(a.scheme), a.name or a.scheme
    assert name != a.scheme or label == final(a.scheme), "another checkpoint needs its own --name"
    if a.step in ("export", "go"):
        with slot():
            asyncio.run(export(a.scheme, label))
    if a.step in ("merge", "go") and not merge(a.scheme, label, name):
        sys.exit(f"{name}: merge check failed; no rollouts started")
    if a.step == "verify":
        verify(a.scheme, label, name)
    if a.step in ("stacks", "go"):
        print("stacks rc", stacks(a.scheme, name, a.n, a.kinds), flush=True)
    if a.step in ("fetch", "go"):
        D.fetch(name)
    if a.step == "go" and name == a.scheme:
        subprocess.run(["uv", "run", "experiments/e22_deploy_analyze.py", a.scheme], cwd=ROOT, check=False)  # fmt: skip


if __name__ == "__main__":
    main()
