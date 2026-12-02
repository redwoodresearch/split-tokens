"""E25 on Modal: the checkpoints after pretraining, scored by E24's worker unchanged.

    modal deploy experiments/e25_modal.py       # scales to zero when idle; no endpoints
    uv run experiments/e25_run.py launch ...    # the driver (laptop: bookkeeping only)
    modal app stop split-tokens_individual_sub-e25_stages_kill-2026-12-31

One container per checkpoint. The worker is `e24_modal._work` (E21's `_load` and `_score`, E24's
`_complete`); the only thing that differs is the app and the Volume the result arrays go to
(/out/<run>/<checkpoint key>/). Weights stay on the container's own disk.
"""

from __future__ import annotations

import os
import sys

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e24_modal as E24

NAME = "split-tokens_individual_sub-e25_stages_kill-2026-12-31"
APP_NAME = VOLUME_NAME = NAME
app = modal.App(APP_NAME, tags=E24.E.TAGS)
out_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
E24.out_vol = out_vol  # E24's worker commits "its" Volume: here the one mounted at /out by this app
image = E24.image.add_local_python_source("e24_modal")
COMMON = {
    "image": image,
    "volumes": {"/out": out_vol},
    "timeout": 3600,
    "single_use_containers": True,
}


# shared workspace: at most 9 A100-80GB at once (E21's and E24's ceiling) and 5 H200 (E21's)
@app.function(gpu="A100-80GB", memory=65536, max_containers=9, **COMMON)
def work_a100(job: dict) -> dict:
    return E24._work(job)


@app.function(gpu="H200", memory=131072, max_containers=5, **COMMON)
def work_h200(job: dict) -> dict:
    return E24._work(job)
