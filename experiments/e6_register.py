"""E6: add the saved checkpoints of a run that was stopped by hand to checkpoints.json (a run that
finishes registers its own). Reads the "saved" events of the run's training log.

    uv run experiments/e6_register.py q38_canon_main "stopped by hand after step 400"
"""

import json
import sys
import time

from e6_common import MODELS, RES, ROOT, append_checkpoint

run, note = sys.argv[1], sys.argv[2]
rows = [
    json.loads(x) for x in (RES / "train" / f"{run}.jsonl").read_text().splitlines() if x.strip()
]
args, have = (
    rows[0]["args"],
    {r.get("name") for r in json.loads((ROOT / "checkpoints.json").read_text())},
)
for r in rows:
    if r.get("event") == "saved" and f"{run}@{r['step']}" not in have:
        append_checkpoint(
            {
                "name": f"{run}@{r['step']}",
                "tinker_path": r["path"],
                "state_path": r["state_path"],
                "external_path": None,
                "init_from": args.get("init_from") or None,
                "base_model": MODELS[args["model"]],
                "dataset_path": rows[0]["dataset"],
                "description": f"E6 {args['task']} LoRA: negatives {args['negs']}, {rows[0]['n_rows']} training strings/pairs, seed {args['seed']} (step {r['step']} of a run planned for {args['steps']}; {note})",
                "results_path": "results/e6_canonicality/eval/",
                "train_log": f"results/e6_canonicality/train/{run}.jsonl.gz",
                "experiment": "e6_canonicality",
                "hparams": {
                    "lora_rank": args["rank"],
                    "lr": args["lr"],
                    "batch_pairs": args["batch"],
                    "steps": r["step"],
                    "planned_steps": args["steps"],
                    "n_rows": rows[0]["n_rows"],
                    "const_lr": args["const_lr"],
                    "seed": args["seed"],
                    "task": args["task"],
                    "negs": args["negs"],
                    "p_fill": args["p_fill"],
                    "loss": "cross-entropy on the answer token only",
                },
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "ttl_days": 30,
                "owner": "e6 agent",
            }
        )
        print("registered", f"{run}@{r['step']}")
