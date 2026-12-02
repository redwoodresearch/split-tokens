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


# container ceilings: the design note said 9 A100-80GB and 5 H200 (E21's and E24's); raised to 40 and 21
# during the first run to finish sooner (recorded as a deviation in SUMMARY.md and in amendment 1)
# GPU fallback (coordinator, 2026-12-02): when no A100-80GB is free a job may run on an H100 (also 80 GB); the GPU
# each checkpoint ran on is in its info.json and in stats.json, and the E21 reproduction is a tolerance check
@app.function(gpu=["A100-80GB", "H100"], memory=65536, max_containers=100, **COMMON)
def work_a100(job: dict) -> dict:
    return E24._work(job)


@app.function(gpu="H200", memory=131072, max_containers=21, **COMMON)
def work_h200(job: dict) -> dict:
    return E24._work(job)


@app.function(gpu="H100", memory=65536, max_containers=4, **COMMON)
def work_h100(
    job: dict,
) -> dict:  # the GPU check: a checkpoint already scored on an A100, scored again on an H100
    return E24._work(job)
