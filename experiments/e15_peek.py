"""E15: print the training progress of runs from their logs on the Volume.

uv run experiments/e15_peek.py NAME [NAME ...] [--every 50]
"""

import argparse
import json

from e15_run import pull

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--every", type=int, default=50)
a = ap.parse_args()
for name in a.names:
    try:
        d = pull(name, ["log.jsonl"])
    except Exception as e:  # noqa: BLE001
        print(name, "no log yet:", repr(e)[:120])
        continue
    if not (d / "log.jsonl").exists():
        print(name, "no log yet")
        continue
    recs = [json.loads(x) for x in (d / "log.jsonl").read_text().splitlines()]
    steps = [r for r in recs if r["ev"] == "step"]
    print(f"== {name}: {len(steps)} steps, {steps[-1]['sec'] if steps else 0:.0f}s")
    win = []
    for r in recs:
        if r["ev"] == "step":
            win.append(r)
            if r["step"] % a.every == 0:
                loss = sum(x["loss"] for x in win) / len(win)
                acc = sum(x["acc"] for x in win) / len(win)
                dev = {k: (round(100 * v["acc"]), round(100 * v["paired"]) if v["paired"] is not None else None) for k, v in r.get("dev", {}).items()}  # fmt: skip
                print(f"  st{r['stage']} step {r['step']:4d} loss {loss:.3f} acc {acc:.2f} E[on] {r.get('expected_on', '-')} on {r.get('n_on', '-')} dev {dev} {r['sec']:.0f}s")  # fmt: skip
                win = []
        elif r["ev"] in ("frozen", "stage_end", "eval"):
            print("  ", {k: v for k, v in r.items()})
