"""Analyse hf_lora_cmp.jsonl: Tinker LoRA sampler vs self-hosted HF with the exported LoRA merged."""

import json
from collections import defaultdict

import numpy as np
from tk import OUT, load

rows = load("hf_lora_cmp")
by = defaultdict(list)
for r in rows:
    by[r["dtype"]].append(r)
S = {}
for dtype, rs in by.items():
    # margin = log p(A) - log p(B); None on the Tinker side means "not in the top-20"
    both = [r for r in rs if r["tinker_lp_A"] is not None and r["tinker_lp_B"] is not None]
    mt = np.array([r["tinker_lp_A"] - r["tinker_lp_B"] for r in both])
    mh = np.array([r["hf_lp_A"] - r["hf_lp_B"] for r in both])
    lab = np.array([r["label"] for r in rs])
    S[dtype] = {
        "info": rs[0]["info"],
        "n_heldout_prompts": len(rs),
        "hf_pred == tinker_pred": int(sum(r["hf_pred"] == r["tinker_pred"] for r in rs)),
        "hf_accuracy": int(sum(r["hf_pred"] == r["label"] for r in rs)),
        "tinker_accuracy": int(sum(r["tinker_pred"] == r["label"] for r in rs)),
        "by_variant: hf correct / tinker correct / n": {
            v: [
                int(sum(r["hf_pred"] == r["label"] for r in rs if r["variant"] == v)),
                int(sum(r["tinker_pred"] == r["label"] for r in rs if r["variant"] == v)),
                int(sum(r["variant"] == v for r in rs)),
            ]
            for v in ("canon", "multi", "split1", "char")
        },
        "margin log p(A) - log p(B): n with both in tinker top-20": len(both),
        "margin pearson_r": float(np.corrcoef(mt, mh)[0, 1]) if len(both) > 2 else None,
        "margin median_abs_diff": float(np.median(np.abs(mt - mh))) if len(both) else None,
        "margin max_abs_diff": float(np.abs(mt - mh).max()) if len(both) else None,
        "mean |margin| tinker / hf": [float(np.abs(mt).mean()), float(np.abs(mh).mean())]
        if len(both)
        else None,
        "label counts": {str(k): int((lab == k).sum()) for k in np.unique(lab)},
    }
(OUT / "hf_lora_summary.json").write_text(json.dumps(S, indent=1))
print(json.dumps(S, indent=1))
