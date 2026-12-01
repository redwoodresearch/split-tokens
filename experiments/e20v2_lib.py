"""E20 v2: a faithful writer. Shared names and paths.

The stage-1 watermark adapters write their watermark but damage the text (misspelled words). v2
trains the writer as a distillation of the UNTRAINED model's text distribution passed through the
watermark's deterministic re-segmentation: minimise KL(base text re-segmented by the rule || model).

  A  Monte Carlo form: many FRESH temperature-1 samples of the untrained model, re-segmented with
     `splittok.wm.encode`, ONE pass, weight 1 on every reply token.
  B  soft-target form: at every position the target is the untrained model's next-token
     distribution (top 20) on the canonical context, mapped through the rule (e20v2_soft.py).

Labels `e20v2_<scheme>_n<N>_s<seed>[_<variant>]`; scheme `canon` is the matched no-watermark
control (same data and recipe, canonical tokens). Stage-1 files and checkpoints are never touched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

MODEL = "Qwen/Qwen3.6-35B-A3B"
DATA, RES = ROOT / "data", ROOT / "results" / "e20_watermarks" / "v2"
KILL = "2026-12-31"
SIZES, SEEDS = (3000, 10000, 30000), (0, 1)
N_CONV = 30000  # fresh conversations sampled from the untrained model (1, 2 or 3 exchanges each)
N_DETECT = 3000  # the first N_DETECT conversations also carry the live / replay question
N_TOPK = 3000  # the first N_TOPK conversations are sampled with the top-20 of every position (B)
BASE_MAX_TOKENS = 220  # per base reply, as E3
PROMPTS = DATA / "e20v2_prompts.jsonl"
BASE = DATA / "e20v2_base.jsonl"  # one row per fresh conversation
TOPK = DATA / "e20v2_base_topk.jsonl"  # top-20 per sampled position of the first N_TOPK
# one pass over the data: n conversations -> (steps, batch size); n writer sequences plus
# min(n, N_DETECT) replay sequences (answer only)
STEPS_BS = {3000: (188, 32), 10000: (204, 64), 30000: (258, 128)}


def label(scheme: str, n: int, seed: int, variant: str = "") -> str:
    return f"e20v2_{scheme}_n{n}_s{seed}" + (f"_{variant}" if variant else "")


def tinker_name(lab: str) -> str:
    return f"split-tokens_individual_sub-e20v2_{lab.removeprefix('e20v2_')}_kill-{KILL}"


def checkpoints() -> list[dict]:
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    return cur["checkpoints"] if isinstance(cur, dict) else cur


def sampler(lab: str) -> str | None:
    """tinker:// sampler path of a registered label (`base` -> None: the untrained model)."""
    if lab == "base":
        return None
    for e in checkpoints():
        if e.get("label") == lab and e.get("base_model") == MODEL:
            return e["tinker_path"]
    raise KeyError(lab)


def scheme_of(lab: str) -> str:
    """The watermark a label writes (`canon`: ordinary tokens)."""
    if lab in ("base", "modal_base") or lab.startswith(
        ("e17_ctl_", "e17_L_canon", "e20_ctrl_", "e20_bpb_canon")
    ):
        return "canon"
    if lab.startswith(("e3_arm1w_space", "e19_mark")):
        return "space"
    p = lab.split("_")
    return p[2] if lab.startswith("e20_bpb_") else p[1]
