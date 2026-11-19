"""Tinker vs self-hosted HF (bf16 and float32) on the hidden-extras ids: BOS, special tokens,
~800-token prompts (prefix-cache test prompts) and long needle prompts."""

import json
from collections import defaultdict

import numpy as np
from tk import MODELS, OUT, load, short

NC = 7  # tokens in the fixed continuation used by t4


def q(x):
    a = np.abs(np.asarray(x, float))
    return {
        "n": len(a),
        "median_abs": float(np.median(a)),
        "p99_abs": float(np.quantile(a, 0.99)),
        "max_abs": float(a.max()),
    }


def cont(r):
    return sum(r["token_logprobs"][-NC:])


def pair(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return {
        "n": len(x),
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "median_abs_error": float(np.median(np.abs(x - y))),
        "max_abs_error": float(np.abs(x - y).max()),
        "mean_x": float(x.mean()),
        "mean_y": float(y.mean()),
        "median_abs_x": float(np.median(np.abs(x))),
    }


summary = {}
for model in MODELS:
    tag = short(model)
    bf = load(f"hf_cmp2_{tag}")
    fp = load(f"hf_cmp2_{tag}_float32")
    key = lambda r: (r["test"], r["sid"], r["n_bos"], r["variant"], r["trial"], r["which"])
    B = {key(r): r for r in bf if r["kind"] == "score"}
    F = {key(r): r for r in fp if r["kind"] == "score"}
    S = {}
    for test in ("bos", "special", "recheck"):
        ks = [k for k in B if k[0] == test]
        S[f"{test}: per-token logprob"] = {
            "tinker - hf_bf16": q(
                np.concatenate(
                    [
                        np.array(B[k]["tinker_logprobs"][1:]) - np.array(B[k]["token_logprobs"][1:])
                        for k in ks
                    ]
                )
            ),
            "tinker - hf_fp32": q(
                np.concatenate(
                    [
                        np.array(B[k]["tinker_logprobs"][1:]) - np.array(F[k]["token_logprobs"][1:])
                        for k in ks
                    ]
                )
            ),
            "hf_bf16 - hf_fp32": q(
                np.concatenate(
                    [
                        np.array(B[k]["token_logprobs"][1:]) - np.array(F[k]["token_logprobs"][1:])
                        for k in ks
                    ]
                )
            ),
        }
        S[f"{test}: continuation logprob ({NC} forced tokens)"] = {
            "tinker - hf_bf16": q([B[k]["tinker_cont_lp"] - cont(B[k]) for k in ks]),
            "tinker - hf_fp32": q([B[k]["tinker_cont_lp"] - cont(F[k]) for k in ks]),
            "hf_bf16 - hf_fp32": q([cont(B[k]) - cont(F[k]) for k in ks]),
        }
    b = {(k[1], k[2]): k for k in B if k[0] == "bos"}
    sids = sorted({s for s, _ in b})
    k0, k1 = b[sids[0], 0], b[sids[0], 1]
    S["hidden BOS check"] = {
        "logprob(2nd token | 1st token), nothing prepended: tinker / hf_bf16 / hf_fp32": [
            B[k0]["tinker_logprobs"][1],
            B[k0]["token_logprobs"][1],
            F[k0]["token_logprobs"][1],
        ],
        "same position when we prepend <|endoftext|> ourselves: tinker / hf_bf16 / hf_fp32": [
            B[k1]["tinker_logprobs"][2],
            B[k1]["token_logprobs"][2],
            F[k1]["token_logprobs"][2],
        ],
        "logprob(<|im_start|> | <|endoftext|>): tinker / hf_bf16 / hf_fp32": [
            B[k1]["tinker_logprobs"][1],
            B[k1]["token_logprobs"][1],
            F[k1]["token_logprobs"][1],
        ],
    }

    def effects(pairs, B=B, F=F):
        def effect(src, ka, kb):
            if src == "tinker":
                return B[ka]["tinker_cont_lp"] - B[kb]["tinker_cont_lp"]
            d = {"bf16": B, "fp32": F}[src]
            return cont(d[ka]) - cont(d[kb])

        e = {s: [effect(s, a, c) for a, c in pairs] for s in ("tinker", "bf16", "fp32")}
        return {
            "tinker vs hf_fp32": pair(e["tinker"], e["fp32"]),
            "hf_bf16 vs hf_fp32": pair(e["bf16"], e["fp32"]),
            "tinker vs hf_bf16": pair(e["tinker"], e["bf16"]),
        }

    S["effect of 1 BOS on continuation logprob"] = effects([(b[s, 1], b[s, 0]) for s in sids])
    sp = {(k[1], k[3]): k for k in B if k[0] == "special"}
    S["effect of spelling out special tokens"] = effects(
        [(sp[s, "spelled"], sp[s, "ids"]) for s in sids]
    )
    rc = defaultdict(dict)
    for k in B:
        if k[0] == "recheck":
            rc[k[4]][k[5]] = k
    S["~800-token prompt: late split minus canonical"] = effects(
        [(v["B"], v["A"]) for v in rc.values()]
    )
    S["~800-token prompt: early split minus canonical"] = effects(
        [(v["E"], v["A"]) for v in rc.values()]
    )
    S["long needle prompts (greedy 8 tokens)"] = [
        {
            "n_tokens": r["n_sent"],
            "dtype": d,
            "same_ids_as_tinker": r["same_ids"],
            "max_abs_logprob_diff": max(
                abs(x - y) for x, y in zip(r["tinker_logprobs"], r["hf_logprobs"], strict=True)
            ),
        }
        for d, rows in (("bf16", bf), ("fp32", fp))
        for r in rows
        if r["kind"] == "long"
    ]
    summary[model] = S
(OUT / "hf2_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
