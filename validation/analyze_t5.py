"""Analyse t5_training.jsonl: LoRA training / LoRA sampling honour token ids?"""

import json
from collections import defaultdict

import numpy as np
from tk import OUT, load


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 3), round(float(c + h), 3)]


rows = load("t5_training")
S = {}
# training-side forward pass vs sampling-side prompt logprobs, same ids, untrained LoRA
fw = [r for r in rows if r["test"] == "train_forward_vs_sampler"]
d_all, by_variant = [], defaultdict(list)
for r in fw:
    a = np.array(r["train_forward_logprobs"])
    b = np.array(r["sampler_prompt_logprobs"][1:])
    assert len(a) == len(b) == len(r["ids"]) - 1
    d_all += list(a - b)
    by_variant[r["variant"]].append((r["sid"], float(a[-9:].sum()), float(b[-9:].sum())))
d = np.abs(np.array(d_all))
S["training_forward_vs_sampler (untrained LoRA, same ids)"] = {
    "n_sequences": len(fw),
    "n_tokens": len(d),
    "length_matches_ids_sent": True,
    "per_token_abs_diff": {
        "median": float(np.median(d)),
        "p90": float(np.quantile(d, 0.9)),
        "p99": float(np.quantile(d, 0.99)),
        "max": float(d.max()),
        "frac_exactly_0": float((d == 0).mean()),
    },
}
c = {s: (a, b) for s, a, b in by_variant["canon"]}
m = {s: (a, b) for s, a, b in by_variant["multi"]}
dt = np.array([m[s][0] - c[s][0] for s in c])
ds = np.array([m[s][1] - c[s][1] for s in c])
S["training_forward_vs_sampler (untrained LoRA, same ids)"][
    "split-minus-canon logprob of last 9 tokens: training side vs sampling side"
] = {
    "n": len(dt),
    "train_median_abs": float(np.median(np.abs(dt))),
    "sampler_median_abs": float(np.median(np.abs(ds))),
    "pearson_r": float(np.corrcoef(dt, ds)[0, 1]),
    "frac_nonzero_on_training_side": float((dt != 0).mean()),
}
for run in ("tokdep", "random"):
    steps = sorted(
        [r for r in rows if r["test"] == "train_step" and r["run"] == run], key=lambda r: r["step"]
    )
    R = {
        "loss_by_step": {
            s["step"]: round(s["loss"], 4)
            for s in steps
            if s["step"] % 5 == 0 or s["step"] == len(steps) - 1
        },
        "mean_loss_last_10_steps": float(np.mean([s["loss"] for s in steps[-10:]])),
    }
    for who in ("lora", "base"):
        ev = [r for r in rows if r["test"] == "eval" and r["run"] == run and r["sampler"] == who]
        acc = {}
        for split in ("train", "test"):
            for v in ("canon", "multi", "split1", "char"):
                x = [r["correct"] for r in ev if r["split"] == split and r["variant"] == v]
                if x:
                    acc[f"{split}/{v}"] = {
                        "correct": int(sum(x)),
                        "n": len(x),
                        "ci95": wilson(sum(x), len(x)),
                    }
        held = [r["correct"] for r in ev if r["split"] == "test"]
        acc["test/all"] = {
            "correct": int(sum(held)),
            "n": len(held),
            "ci95": wilson(sum(held), len(held)),
        }
        if who == "lora":
            acc["pred_tokens_on_test"] = dict(
                zip(
                    *np.unique(
                        [str(r["pred"]) for r in ev if r["split"] == "test"], return_counts=True
                    ),
                    strict=True,
                )
            )
            acc["pred_tokens_on_test"] = {k: int(v) for k, v in acc["pred_tokens_on_test"].items()}
        R[f"accuracy_via_{who}_sampler"] = acc
    res = next(r for r in rows if r["test"] == "result" and r["run"] == run)
    R["paths"] = {k: res[k] for k in ("sampler_path", "state_path", "external_path") if k in res}
    S[run] = R
(OUT / "t5_summary.json").write_text(json.dumps(S, indent=1))
print(json.dumps(S, indent=1))
