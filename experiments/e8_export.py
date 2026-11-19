"""E8 step 0: export E3 LoRA checkpoints from Tinker into the Modal weights Volume.

    uv run experiments/e8_export.py <checkpoint label> [<label> ...]

For each label in checkpoints.json (base model taken from the entry): load its `state_path` into a
Tinker training client, `save_weights_external` (7-day TTL), then run validation/export_lora.py on
that external path, which downloads the two adapter files and uploads them to the Volume at
/adapters/<label>. The tensor names and shapes of the adapter (read from the safetensors header,
no tensors loaded) and the Tinker paths are recorded in results/e8_replicate/exports.json; the
local copy of the weights is deleted.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from splittok import core

RES = ROOT / "results" / "e8_replicate"
KILL = "2026-11-25"
TMP = Path(os.environ.get("E8_TMP", "/tmp"))


def header(path: Path) -> dict:
    with path.open("rb") as f:
        return json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))


async def export(label: str) -> dict:
    cps = json.loads((ROOT / "checkpoints.json").read_text())
    entry = next(e for e in cps if e.get("label") == label)
    svc = core._service_client()
    tc = await svc.create_training_client_from_state(
        entry["state_path"],
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL},
    )
    name = f"split-tokens_individual_sub-e8_{label}_kill-{KILL}".replace("_", "-")
    ext = await tc.save_weights_external(name, ttl_seconds=7 * 24 * 3600)
    print(f"{label}: external weights at {ext.path}", flush=True)
    tmp = TMP / f"e8_export_{label}"
    tmp.mkdir(parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        "uv", "run", "export_lora.py", ext.path, label,
        cwd=ROOT / "validation", env={**os.environ, "TMPDIR": str(tmp)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )  # fmt: skip
    out = (await proc.communicate())[0].decode()
    print(f"--- {label}\n{out}", flush=True)
    assert proc.returncode == 0, label
    local = Path(re.search(r"local copy: (\S+)\)", out)[1])
    hdr = header(local / "adapter_model.safetensors")
    rec = {
        "label": label,
        "base_model": entry["base_model"],
        "state_path": entry["state_path"],
        "external_path": ext.path,
        "volume_path": f"/cache/adapters/{label}",
        "adapter_config": json.loads((local / "adapter_config.json").read_text()),
        "bytes": (local / "adapter_model.safetensors").stat().st_size,
        "tensors": {k: v["shape"] for k, v in hdr.items() if k != "__metadata__"},
        "exported": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    shutil.rmtree(tmp)
    return rec


async def main(labels):
    recs = await asyncio.gather(*(export(x) for x in labels), return_exceptions=True)
    path = RES / "exports.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    for label, r in zip(labels, recs):
        if isinstance(r, Exception):
            print(f"FAILED {label}: {r!r}")
        else:
            cur[label] = r
            print(f"ok {label}: {len(r['tensors'])} tensors, {r['bytes'] / 1e9:.2f} GB")
    RES.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cur, indent=1) + "\n")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
