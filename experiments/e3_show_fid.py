"""Print compact fidelity summaries: uv run experiments/e3_show_fid.py <label> ..."""

import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results" / "e3_canary"
for lab in sys.argv[1:]:
    p = RES / f"{lab}_fidelity_summary.json"
    if not p.exists():
        print(lab, "missing")
        continue
    s = json.loads(p.read_text())
    cells = [
        f"{k.replace('_adapter', '')} {s[k]['k']}/{s[k]['n']} vs base {s[k.replace('_adapter', '_base')]['k']}"
        for k in s
        if k.endswith("_adapter") and isinstance(s[k], dict)
    ]
    lo, hi = s["adapter_preferred_ci"]
    print(
        f"{lab}: n={s['n']} judge prefers adapter {s['adapter_preferred']:.3f} [{lo:.3f},{hi:.3f}]; "
        + "; ".join(cells)
        + f"; chars {s['mean_chars_adapter']:.0f} vs {s['mean_chars_base']:.0f}"
    )
