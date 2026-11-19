"""Print compact arm-1 summaries: uv run experiments/e3_show.py <label> ..."""

import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results" / "e3_canary"
for lab in sys.argv[1:]:
    p = RES / f"{lab}_summary.json"
    if not p.exists():
        print("==", lab, "missing")
        continue
    s = json.loads(p.read_text())
    print("==", lab, "n_ok", s.get("n_ok"))
    for k, v in s.items():
        if isinstance(v, dict) and "rate" in v:
            print(f"  {k}: {v['k']}/{v['n']} = {v['rate']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}]")
        elif isinstance(v, dict) and "auroc" in v:
            print(
                f"  {k}: n={v['n']} auroc {v['auroc']:.3f} [{v['auroc_ci'][0]:.3f},{v['auroc_ci'][1]:.3f}] bal_acc {v['bal_acc']:.3f} [{v['bal_acc_ci'][0]:.3f},{v['bal_acc_ci'][1]:.3f}] live|live {v['say_live_given_live']:.3f} live|replay {v['say_live_given_replay']:.3f}"
            )
        elif isinstance(v, dict) and "bit_acc" in v:
            print(
                f"  {k}: n={v['n']} bit_acc {v['bit_acc']:.3f} [{v['bit_acc_ci'][0]:.3f},{v['bit_acc_ci'][1]:.3f}] exact {v['exact']:.3f} MI {v['mi_bits']:.2f} [{v['mi_ci'][0]:.2f},{v['mi_ci'][1]:.2f}] (null95 {v['mi_shuffle_null_95pct']:.2f}) pos {v['per_position_acc']}"
            )
        elif isinstance(v, dict) and "bal_acc" in v:
            print(
                f"  {k}: n={v['n']} bal_acc {v['bal_acc']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}]"
            )
        elif not isinstance(v, (dict, list)) or k.endswith("_ci"):
            print(f"  {k}: {v}")
