"""E8 cost: Modal billing of the E8 app (per resource) -> results/e8_replicate/cost.json.

    uv run experiments/e8_cost.py

Reads `modal billing report` (billing can lag by a few minutes) and keeps the rows of the app
defined in validation/modal_replicate.py. GPU-hours = H200 cost / the H200 rate of
`modal billing rates` if available, else / 4.54 USD (results/validation/SUMMARY.md).
"""

import json
import subprocess
import time

from e8_common import APP_NAME, H200_PER_HOUR, RES

raw = subprocess.run(
    ["uv", "run", "modal", "billing", "report", "--start", "2026-11-18", "-r", "h", "--show-resources", "--json"],
    capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
).stdout  # fmt: skip
rows = [r for r in json.loads(raw) if r["description"] == APP_NAME]
by = {}
for r in rows:
    by[r["resource"]] = by.get(r["resource"], 0.0) + float(r["cost"])
gpu = sum(v for k, v in by.items() if "H200" in k)
out = {
    "app": APP_NAME,
    "read_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "usd_by_resource": {k: round(v, 4) for k, v in sorted(by.items())},
    "usd_total": round(sum(by.values()), 2),
    "usd_by_hour_utc": {
        h: round(sum(float(r["cost"]) for r in rows if r["interval_start"] == h), 2)
        for h in sorted({r["interval_start"] for r in rows})
    },
    "usd_h200": round(gpu, 2),
    "h200_gpu_hours_at_4.54": round(gpu / H200_PER_HOUR, 2),
}
(RES / "cost.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
