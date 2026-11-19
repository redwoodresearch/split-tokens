"""E6: gzip the training logs for git (results/e6_canonicality/train/<run>.jsonl -> .jsonl.gz).

Raw logs are large (every step lists every example and its target log-probability) and are not
committed. If a run's stdout log (logs/train_<run>.log) goes further than its JSONL, the missing
records are appended from there, marked `"from_stdout": true`: they have no per-example detail
and only every 10th step. (This happened to one run, `q36_e2_from_canon100`, whose JSONL was
replaced under the running process by a `git pull --autostash`.)

    uv run experiments/e6_pack.py
"""

import gzip
import json

from e6_common import RES

for p in sorted((RES / "train").glob("*.jsonl")):
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    out = RES / "logs" / f"train_{p.stem}.log"
    extra = []
    if out.exists():
        logged = [json.loads(x) for x in out.read_text(errors="replace").splitlines() if x.startswith('{"event"')]  # fmt: skip
        last = max([r["step"] for r in rows if r.get("event") == "step"], default=0)
        have = {(r.get("event"), r.get("step")) for r in rows}
        extra = [{**r, "from_stdout": True} for r in logged if (r["event"] == "step" and r["step"] > last) or (r["event"] != "step" and r["event"] != "start" and (r["event"], r.get("step")) not in have)]  # fmt: skip
    with gzip.open(f"{p}.gz", "wt") as f:
        for r in rows + extra:
            f.write(json.dumps(r) + "\n")
    print(f"{p.stem}: {len(rows)} records" + (f" + {len(extra)} from stdout" if extra else ""))
