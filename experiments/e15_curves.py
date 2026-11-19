"""E15: compact training curves of collected runs -> results/e15_rewire/curves.json.

    uv run experiments/e15_curves.py

Per run: per stage, every 25 steps: mean training loss and accuracy of the window, expected and
deterministic number of open gates, dev accuracy. Used by the report (when did the loss leave
ln 2, when did the gates close) so that the full logs can stay compressed.
"""

import gzip
import json

from e15_common import RES


def curve(path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    out, win = [], []
    with opener(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["ev"] in ("frozen", "stage_end"):
                out.append({k: v for k, v in r.items()})
            if r["ev"] != "step":
                continue
            win.append(r)
            if r["step"] % 25 == 0:
                out.append(
                    {
                        "ev": "win",
                        "stage": r["stage"],
                        "step": r["step"],
                        "loss": round(sum(x["loss"] for x in win) / len(win), 4),
                        "acc": round(sum(x["acc"] for x in win) / len(win), 3),
                        "expected_on": r.get("expected_on"),
                        "n_on": r.get("n_on"),
                        "dev": {k: [v["acc"], v["paired"]] for k, v in r.get("dev", {}).items()},
                        "sec": r["sec"],
                    }
                )
                win = []
    return out


def main() -> None:
    out = {}
    for d in sorted((RES / "runs").iterdir()):
        p = d / "log.jsonl"
        p = p if p.exists() else d / "log.jsonl.gz"
        if p.exists():
            out[d.name] = curve(p)
    (RES / "curves.json").write_text(json.dumps(out))
    print("curves of", len(out), "runs")


if __name__ == "__main__":
    main()
