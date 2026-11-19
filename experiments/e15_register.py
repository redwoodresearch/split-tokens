"""E15: register every trained change in the repo-wide checkpoints.json (once per run name).

    uv run experiments/e15_register.py

A sparse change is the file delta.pt of its run directory on the Modal Volume
`split-tokens_individual_e15-rewire_kill-2026-11-30` (per layer with rewired neurons: their
indices, the layer's 8 shared read directions, 8 coefficients per neuron; or full rows). A dense
state is stage_<k>.pt (all coefficients of all neurons). Load with
`experiments/e15_lib.py::Rewiring.load` / `load_state`; there is no Tinker path.
"""

import fcntl
import json
import time

from e15_common import RES, ROOT
from e15_report import describe, load, phase

VOLUME = "split-tokens_individual_e15-rewire_kill-2026-11-30"


def main() -> None:
    entries = []
    for r in load():
        cfg, done = r["cfg"], r["done"]
        if done is None or r["name"] == "smoke":
            continue
        d, ph = describe(cfg), phase(cfg)
        dense = ph == "dense only"
        file = f"stage_{len(cfg['stages']) - 1}.pt" if dense else "delta.pt"
        entries.append(
            {
                "name": f"e15/{r['name']}",
                "tinker_path": None,
                "modal_volume": VOLUME,
                "volume_path": f"/runs/{r['name']}/{file}",
                "base_model": cfg["model"],
                "dataset_path": ", ".join(
                    f"data/{v['file']}.jsonl.gz[:{v['n']}]" for v in cfg["data"].values()
                ),
                "description": f"E15 sparse rewiring ({ph}): {d['task']}, {d['n_pairs']} training pairs, {d['steps']} steps"
                + ("" if dense or d["fixed"] else f", penalty {d['l0']:g}")
                + f"; {done['n_units']:,} MLP neurons with changed read weights in {len(done['by_layer'])} layers"
                + (f"; started from e15/{cfg['init']['run']}" if cfg.get("init") else ""),
                "results_path": f"results/e15_rewire/runs/{r['name']}/",
                "train_log": f"results/e15_rewire/runs/{r['name']}/log.jsonl.gz",
                "experiment": "e15_rewire",
                "hparams": {
                    k: cfg.get(k)
                    for k in (
                        "rank",
                        "lr",
                        "mask_lr",
                        "l0",
                        "warmup",
                        "batch_pairs",
                        "init_log_alpha",
                        "clip",
                        "seed",
                        "labels",
                        "stages",
                        "init",
                        "rows",
                    )
                },
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "kill": "2026-11-30",
                "owner": "e15 agent",
            }
        )
    with open(ROOT / "checkpoints.json", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read()
        runs = json.loads(text) if text.strip() else []
        have = {r.get("name") for r in runs}
        new = [e for e in entries if e["name"] not in have]
        runs += new
        f.seek(0)
        f.truncate()
        f.write(json.dumps(runs, indent=1, ensure_ascii=False) + "\n")
    print("registered", len(new), "new of", len(entries), "->", RES.name)


if __name__ == "__main__":
    main()
