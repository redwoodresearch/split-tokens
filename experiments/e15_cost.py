"""E15 cost: Modal billing of the E15 app (per resource) -> results/e15_rewire/cost.json.

    uv run experiments/e15_cost.py [--pending HOURS]

Reads `modal billing report` (billing can lag by a few minutes) and keeps the rows of the app
defined in validation/modal_e15.py. GPU-hours = H200 cost / 4.54 USD (the rate used in
results/validation and results/e8_replicate). Also sums the wall-clock seconds the calls
themselves reported (calls.json), which excludes container start-up and idle time.
"""

import json
import subprocess
import sys
import time

from e15_common import H200_PER_HOUR, RES
from e15_run import APP, calls

raw = subprocess.run(
    ["uv", "run", "modal", "billing", "report", "--start", "2026-11-19", "-r", "h", "--show-resources", "--json"],
    capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
).stdout  # fmt: skip
rows = [r for r in json.loads(raw) if r["description"] == APP]
by = {}
for r in rows:
    by[r["resource"]] = by.get(r["resource"], 0.0) + float(r["cost"])
gpu = sum(v for k, v in by.items() if "H200" in k)
book = calls()
out = {
    "app": APP,
    "read_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "usd_by_resource": {k: round(v, 4) for k, v in sorted(by.items())},
    "usd_total": round(sum(by.values()), 2),
    "usd_by_hour_utc": {
        h: round(sum(float(r["cost"]) for r in rows if r["interval_start"] == h), 2)
        for h in sorted({r["interval_start"] for r in rows})
    },
    "usd_h200": round(gpu, 2),
    "h200_gpu_hours_at_4.54": round(gpu / H200_PER_HOUR, 2),
    # `--pending H`: H200-hours used after the last hour the billing report covers (it lags by
    # up to an hour), estimated by hand; omit once the report is complete
    "pending_h200_hours_estimate": float(sys.argv[sys.argv.index("--pending") + 1])
    if "--pending" in sys.argv
    else 0.0,
    "calls": len(book),
    "call_hours_reported": round(sum(c.get("call_sec") or 0 for c in book.values()) / 3600, 2),
}
(RES / "cost.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
