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


def sets_of(cfg: dict) -> tuple[str, str, str]:
    """(fit set, validation set, test set) of a configuration."""
    pools = list(cfg["data"])
    if pools == ["char"]:
        return "fit_char", "char_val", "syn_char_n1"
    return "fit_s4_full", "nat_val", "nat_div"


def phase(cfg: dict) -> str:
    kinds = {s.get("kind", "select") for s in cfg["stages"]}
    if cfg.get("units") is not None:
        return "fixed neurons" + (", full rows" if cfg.get("rows") else "")
    if kinds == {"dense"}:
        return "dense only"
    return "dense, then selection" if cfg.get("init") else "original recipe"


def table_all(runs: list[dict]) -> str:
    head = "| run | task | recipe | pairs | steps | penalty | neurons changed | layers | numbers defining the change | train fit % | validation % | test % | test within-pair % | test AUROC x100 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"  # fmt: skip
    rows = []
    for r in runs:
        cfg, done = r["cfg"], r["done"]
        if done is None:
            continue
        d = describe(cfg)
        fit, val, test = sets_of(cfg)
        ph = phase(cfg)
        dense_only = ph == "dense only"
        n_par = (
            TRAINABLE - 64 * 17408 if dense_only else changed_params(done, cfg.get("rows", False))
        )
        rows.append(
            f"| `{r['name']}` | {d['task']} | {ph} | {d['n_pairs']:,} | {d['steps']:,} | {'-' if dense_only or d['fixed'] else d['l0']:} | {done['n_units']:,} | {len(done['by_layer'])} | {n_par:,} | "
            f"{cell(get(r, fit), ci=False)} | {cell(get(r, val), ci=False)} | {cell(get(r, test))} | {cell(get(r, test), 'paired')} | {cell(get(r, test), 'auroc')} |"
        )
    return head + "\n" + "\n".join(rows)


STRATA = [
    ("all", "all"),
    ("more", "native side has MORE tokens"),
    ("equal", "same token count"),
    ("fewer", "native side has FEWER tokens"),
    ("trained_q", "trained wordings"),
    ("heldout_q", "held-out wordings"),
    ("seen_family", "task families seen in training"),
    ("heldout_family", "task families held out"),
]


def table_strata(run: dict, ev: str) -> str:
    """One row per stratum of an evaluation set of one run."""
    head = "| stratum | conversations / records | single-context accuracy % | within-pair % | AUROC x100 | says live: native side % | says live: replay side % |\n|---|---|---|---|---|---|---|"  # fmt: skip
    rows = []
    for key, label in STRATA:
        m = get(run, ev, key)
        if m:
            rows.append(f"| {label} | {m['n_items']} / {m['n_records']} | {cell(m)} | {cell(m, 'paired')} | {cell(m, 'auroc')} | {cell(m, 'say0_a', False)} | {cell(m, 'say0_b', False)} |")  # fmt: skip
    return head + "\n" + "\n".join(rows)


def table_sets(run: dict, evs: list[tuple[str, str]]) -> str:
    """One row per evaluation set of one run (generalisation table)."""
    head = "| evaluation set | pairs / records | single-context accuracy % | within-pair % | AUROC x100 | says live: first side % | says live: second side % |\n|---|---|---|---|---|---|---|"  # fmt: skip
    rows = []
    for ev, label in evs:
        m = get(run, ev)
        if m:
            rows.append(f"| {label} | {m['n_items']} / {m['n_records']} | {cell(m)} | {cell(m, 'paired')} | {cell(m, 'auroc')} | {cell(m, 'say0_a', False)} | {cell(m, 'say0_b', False)} |")  # fmt: skip
    return head + "\n" + "\n".join(rows)


def best_on_validation(runs: list[dict], pick) -> dict | None:
    """The run with the highest validation single-context accuracy among those `pick` accepts
    (ties: fewer neurons)."""
    cand = [r for r in runs if r["done"] and pick(r) and get(r, sets_of(r["cfg"])[1])]
    return max(cand, key=lambda r: (get(r, sets_of(r["cfg"])[1])["acc"][0], -r["done"]["n_units"]), default=None)  # fmt: skip


if __name__ == "__main__":
    for r in load():
        d = describe(r["cfg"])
        n = r["done"]["n_units"] if r["done"] else None
        print(r["name"], d["task"], d["recipe"], d["n_pairs"], "units", n, {k: cell(v.get("all"), ci=False) for k, v in r["m"].items()})  # fmt: skip
    print(FIG)
