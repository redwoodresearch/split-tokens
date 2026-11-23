"""E16 step 0: export a Tinker LoRA checkpoint into the E16 Modal Volume (/adapters/<label>).

    uv run experiments/e16_export.py <checkpoint label> [<label> ...]

As experiments/e8_export.py, for adapters E8 did not export (the within-turn adapter
`e3_arm3_space_n2000`): load the checkpoint's `state_path` into a Tinker training client,
`save_weights_external` (7-day TTL), download the two adapter files through signed URLs into a
temporary directory, upload them to the Volume, delete the local copy. Tinker paths and the adapter
tensor shapes are recorded in results/e16_deploy/exports.json.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

import httpx
import modal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from splittok import core

RES = ROOT / "results" / "e16_deploy"
KILL = "2026-11-30"
VOLUME_NAME = f"split-tokens_individual_deploy-stacks_kill-{KILL}"


async def export(label: str) -> dict:
    cps = json.loads((ROOT / "checkpoints.json").read_text())
    entry = next(e for e in cps if e.get("label") == label)
    svc = core._service_client()
    tc = await svc.create_training_client_from_state(
        entry["state_path"],
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL},
    )
    name = f"split-tokens_individual_sub-e16_{label}_kill-{KILL}".replace("_", "-")
    ext = await tc.save_weights_external(name, ttl_seconds=7 * 24 * 3600)
    print(f"{label}: external weights at {ext.path}", flush=True)
    import tinker
    from dotenv import dotenv_values

    key = dotenv_values(core.ENV_PATH)["TINKER_API_KEY"]
    urls = tinker.RestClient(api_key=key).get_external_weights_urls(ext.path).result().urls
    tmp = Path(tempfile.mkdtemp(prefix=f"e16_export_{label}_"))
    for fname, url in urls.items():
        assert "/" not in fname and ".." not in fname, fname
        with (
            httpx.stream("GET", url, follow_redirects=True, timeout=None) as r,
            (tmp / fname).open("wb") as f,
        ):
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 22):
                f.write(chunk)
        print(f"{label}: downloaded {fname}: {(tmp / fname).stat().st_size} bytes", flush=True)
    with (tmp / "adapter_model.safetensors").open("rb") as f:
        hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    with modal.Volume.from_name(VOLUME_NAME).batch_upload(force=True) as up:
        up.put_directory(str(tmp), f"/adapters/{label}")
    rec = {
        "label": label,
        "base_model": entry["base_model"],
        "state_path": entry["state_path"],
        "external_path": ext.path,
        "volume": VOLUME_NAME,
        "volume_path": f"/adapters/{label}",
        "adapter_config": json.loads((tmp / "adapter_config.json").read_text()),
        "bytes": (tmp / "adapter_model.safetensors").stat().st_size,
        "n_tensors": len(hdr) - ("__metadata__" in hdr),
        "exported": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    shutil.rmtree(tmp)
    return rec


async def main(labels):
    recs = await asyncio.gather(*(export(x) for x in labels), return_exceptions=True)
    path = RES / "exports.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    for label, r in zip(labels, recs, strict=True):
        if isinstance(r, Exception):
            print(f"FAILED {label}: {r!r}")
        else:
            cur[label] = r
            print(f"ok {label}: {r['n_tensors']} tensors, {r['bytes'] / 1e9:.2f} GB")
    RES.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cur, indent=1) + "\n")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
