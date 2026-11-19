"""Export a Tinker LoRA as a PEFT adapter into the Modal Volume used by modal_hf.py.

  uv run export_lora.py <tinker external_weights path> <adapter name>

Tinker's `training_client.save_weights_external(name)` writes adapter_config.json +
adapter_model.safetensors (PEFT-style files, Tinker module names). This script downloads both
through the Tinker SDK's signed URLs into a local temp directory (set TMPDIR to choose where; the
file is about 2 GB for a rank-32 LoRA on the 35B), then uploads them to the Volume at
/adapters/<adapter name>/, so the self-hosted model can be created with
HF(model=..., adapter="/cache/adapters/<adapter name>"), which merges the LoRA into the weights.
(For a `weights/` path saved with save_state, `tinker checkpoint download <path>` does the same
export; sampler_weights paths cannot be downloaded.)
"""

import sys
import tempfile
from pathlib import Path

import httpx
import modal
import tinker
from dotenv import dotenv_values
from modal_hf import VOLUME_NAME

path, name = sys.argv[1], sys.argv[2]
key = dotenv_values("/Users/kaushikreddy/Projects/safety-bench/.env")["TINKER_API_KEY"]
resp = tinker.RestClient(api_key=key).get_external_weights_urls(path).result()
tmp = Path(tempfile.mkdtemp(prefix="lora_export_"))
for fname, url in resp.urls.items():
    assert "/" not in fname and ".." not in fname, fname
    with (
        httpx.stream("GET", url, follow_redirects=True, timeout=None) as r,
        (tmp / fname).open("wb") as f,
    ):
        r.raise_for_status()
        for chunk in r.iter_bytes(1 << 22):
            f.write(chunk)
    print(f"downloaded {fname}: {(tmp / fname).stat().st_size} bytes", flush=True)
vol = modal.Volume.from_name(VOLUME_NAME)
with vol.batch_upload(force=True) as up:
    up.put_directory(str(tmp), f"/adapters/{name}")
print(f"uploaded to volume {VOLUME_NAME}:/adapters/{name}  (local copy: {tmp})")
print((tmp / "adapter_config.json").read_text())
