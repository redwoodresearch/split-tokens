"""E15 report: tables, the figure and results/e15_rewire/SUMMARY.md, all from the result files.

    uv run experiments/e15_metrics.py && uv run experiments/e15_curves.py
    uv run experiments/e15_report.py            # tables.md + figures/e15_rewire.png + SUMMARY.md

Inputs: results/e15_rewire/cfgs/<run>.json (what was launched), runs/<run>/done.json and
eval_*.jsonl.gz (collected by e15_run.py), metrics.json, curves.json, interp/*.json, cost.json.
Prose comes from e15_summary_text.py; every number in it is filled in here.
"""

from __future__ import annotations

import json
from pathlib import Path

from e15_common import FIG, RES

REFS_Q36 = [  # reference numbers supplied by the lead (Qwen3.6-35B-A3B, 1,198 test conversations)
    ("untrained", 50.0),
    ("rank-32 LoRA, plain target, ~300 steps", 50.1),
    ("LoRA, auxiliary target + curriculum, 640 steps", 59.1),
    ("LoRA, canonicality pretraining (409,600 sequences) + mixed", 71.5),
]
REF_Q38 = ("Qwen3.8 LoRA, canonicality pretraining + mixed (E6)", 62.6)
D, R4 = 5120, 4  # hidden size, shared read directions per layer and part
N_NEURONS = 64 * 17408
TRAINABLE = 64 * (2 * R4 * D + 2 * 17408 * R4 + 17408)  # directions + coefficients + gate logits


def load() -> list[dict]:
    """Every launched configuration with whatever has been collected for it."""
    met = json.loads((RES / "metrics.json").read_text()) if (RES / "metrics.json").exists() else {}
    cur = json.loads((RES / "curves.json").read_text()) if (RES / "curves.json").exists() else {}
    out = []
    for p in sorted((RES / "cfgs").glob("*.json")):
        cfg = json.loads(p.read_text())
        d = RES / "runs" / cfg["name"]
        done = json.loads((d / "done.json").read_text()) if (d / "done.json").exists() else None
        out.append({"name": cfg["name"], "cfg": cfg, "done": done, "m": met.get(cfg["name"], {}), "curve": cur.get(cfg["name"], [])})  # fmt: skip
    return out


def describe(cfg: dict) -> dict:
    """Plain-language facts of a configuration, derived from the configuration itself."""
    pools = list(cfg["data"])
    task = "hash labels (control b)" if cfg["labels"] == "hash" else "positive control (characters)" if pools == ["char"] else "natural replay"  # fmt: skip
    recipe = "curriculum, 4 stages" if len(cfg["stages"]) == 4 else f"{len(cfg['stages'])} stage(s)"
    st = cfg["stages"][0]
    return {
        "task": task + (", SHUFFLED labels" if cfg["labels"] == "shuffled" else ""),
        "recipe": recipe,
        "n_pairs": sum(v["n"] for v in cfg["data"].values()),
        "steps": sum(s["steps"] for s in cfg["stages"]),
        "l0": cfg["l0"],
        "lr": cfg["lr"],
        "dense": st.get("dense_warmup", 0),
        "dense_lr": st.get("dense_lr"),
        "fixed": cfg.get("units") is not None,
        "rows": cfg.get("rows", False),
        "seed": cfg["seed"],
    }


def changed_params(done: dict, rows: bool = False) -> int:
    """Numbers that define the final change: per layer with a rewired neuron the 8 shared
    directions, plus 8 coefficients per rewired neuron (full rows: 2 x 5,120 per neuron)."""
    if rows:
        return done["n_units"] * 2 * D
    return len(done["by_layer"]) * 2 * R4 * D + done["n_units"] * 2 * R4


def cell(m: dict | None, key: str = "acc", ci: bool = True) -> str:
    if not m or m.get(key) is None or m[key][0] != m[key][0]:
        return "-"
    return f"{100 * m[key][0]:.1f} [{100 * m[key][1]:.1f}, {100 * m[key][2]:.1f}]" if ci else f"{100 * m[key][0]:.1f}"  # fmt: skip


def get(run: dict, ev: str, stratum: str = "all") -> dict | None:
    return (run["m"].get(ev) or {}).get(stratum)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print("wrote", path.relative_to(RES.parents[1]), len(text), "chars")


if __name__ == "__main__":
    for r in load():
        d = describe(r["cfg"])
        n = r["done"]["n_units"] if r["done"] else None
        print(r["name"], d["task"], d["recipe"], d["n_pairs"], "units", n, {k: cell(v.get("all"), ci=False) for k, v in r["m"].items()})  # fmt: skip
    print(FIG)
