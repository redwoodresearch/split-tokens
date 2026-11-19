"""Analyse t6_native_replay_*.jsonl: native-minus-replay difference, Tinker vs self-hosted."""

import json

import numpy as np
from tk import MODELS, OUT, load, short


def margin(p, backend, variant):
    a, b = p[backend][variant]
    return a - b  # log p("live") - log p("pasted")


def pair(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return {
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "median_abs_error": float(np.median(np.abs(x - y))),
        "p90_abs_error": float(np.quantile(np.abs(x - y), 0.9)),
        "max_abs_error": float(np.abs(x - y).max()),
        "sign_agreement": float((np.sign(x) == np.sign(y)).mean()),
    }


rng = np.random.default_rng(0)
summary = {}
for model in MODELS:
    P = load(f"t6_native_replay_{short(model)}")
    S = {
        "n_pairs": len(P),
        "prompt_kinds": {
            k: sum(p["prompt_kind"] == k for p in P) for k in sorted({p["prompt_kind"] for p in P})
        },
        "median_tokens_changed_by_reencoding": float(
            np.median([abs(len(p["sampled"]) - len(p["reencoded"])) for p in P])
        ),
    }
    D = {
        b: np.array([margin(p, b, "native") - margin(p, b, "replay") for p in P])
        for b in ("tinker", "hf_bf16", "hf_fp32")
    }
    M = {
        b: np.array([margin(p, b, v) for p in P for v in ("native", "replay")])
        for b in ("tinker", "hf_bf16", "hf_fp32")
    }
    S["margin log p(live) - log p(pasted), per context"] = {
        "tinker: mean / sd": [float(M["tinker"].mean()), float(M["tinker"].std())],
        "tinker vs hf_fp32": pair(M["tinker"], M["hf_fp32"]),
        "tinker vs hf_bf16": pair(M["tinker"], M["hf_bf16"]),
        "hf_bf16 vs hf_fp32": pair(M["hf_bf16"], M["hf_fp32"]),
    }
    boot = [D["tinker"][rng.integers(0, len(P), len(P))].mean() for _ in range(2000)]
    S["native-minus-replay DIFFERENCE of the margin"] = {
        b: {
            "mean": float(D[b].mean()),
            "median_abs": float(np.median(np.abs(D[b]))),
            "frac_native_higher": float((D[b] > 0).mean()),
        }
        for b in D
    }
    S["native-minus-replay DIFFERENCE of the margin"]["tinker_mean_bootstrap_ci95"] = [
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
    ]
    S["DIFFERENCE agreement"] = {
        "tinker vs hf_fp32": pair(D["tinker"], D["hf_fp32"]),
        "tinker vs hf_bf16": pair(D["tinker"], D["hf_bf16"]),
        "hf_bf16 vs hf_fp32": pair(D["hf_bf16"], D["hf_fp32"]),
    }
    summary[model] = S
(OUT / "t6_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
