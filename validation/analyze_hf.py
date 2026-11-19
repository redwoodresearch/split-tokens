"""Tinker vs self-hosted HF transformers (Modal H200) on identical token ids."""

import json
from collections import defaultdict

import numpy as np
from tk import MODELS, OUT, load, short

CONT = 8


def q(x, signed=False):
    x = np.asarray(x, float)
    a = np.abs(x)
    out = {
        "n": len(x),
        "median_abs": float(np.median(a)),
        "p90_abs": float(np.quantile(a, 0.9)),
        "p99_abs": float(np.quantile(a, 0.99)),
        "max_abs": float(a.max()),
    }
    if signed:
        out["mean_signed"] = float(x.mean())
    return out


def exists(name):
    return (OUT / f"{name}.jsonl").exists() or (OUT / f"{name}.jsonl.gz").exists()


def score_table(tinker, hf):
    """tinker/hf: {(sid, variant): record}. -> agreement stats on the same ids."""
    S = {}
    keys = sorted(set(tinker) & set(hf))
    for v in ("canon", "split1", "char"):
        ks = [k for k in keys if k[1] == v]
        tok_d, cont_d, top1, top1_clear, common_d = [], [], 0, [0, 0], []
        for k in ks:
            t, h = tinker[k], hf[k]
            assert t["prompt_ids"] == h["ids"]
            d = np.array(t["prompt_logprobs"][1:]) - np.array(h["token_logprobs"][1:])
            tok_d += list(d)
            cont_d.append(d[-CONT:].sum())
            tt = [list(x) for x in t["seqs"][0]["topk"][0]]
            hh = dict(zip(h["next_topk_ids"], h["next_topk_logprobs"], strict=True))
            top1 += tt[0][0] == h["next_topk_ids"][0]
            if tt[0][1] - tt[1][1] > 0.3:
                top1_clear[0] += 1
                top1_clear[1] += tt[0][0] == h["next_topk_ids"][0]
            common_d += [lp - hh[i] for i, lp in tt if i in hh]
        S[v] = {
            "n_sequences": len(ks),
            "per_token_logprob (tinker - hf), all positions": q(tok_d, True),
            "continuation_logprob_8tok (tinker - hf)": q(cont_d, True),
            "next_token_top1_same": [top1, len(ks)],
            "next_token_top1_same_when_tinker_margin>0.3": top1_clear[::-1],
            "next_token_top20_logprob (tinker - hf), ids in both": q(common_d),
        }
    for v in ("split1", "char"):
        sids = sorted({k[0] for k in keys if (k[0], v) in hf and (k[0], "canon") in hf})
        dt = np.array([tinker[s, v]["cont_lp"] - tinker[s, "canon"]["cont_lp"] for s in sids])
        dh = np.array(
            [
                sum(hf[s, v]["token_logprobs"][-CONT:])
                - sum(hf[s, "canon"]["token_logprobs"][-CONT:])
                for s in sids
            ]
        )
        S[f"DIFFERENCE {v} minus canon (the quantity the experiments use)"] = {
            "n_strings": len(sids),
            "tinker: median_abs / mean": [float(np.median(np.abs(dt))), float(dt.mean())],
            "hf: median_abs / mean": [float(np.median(np.abs(dh))), float(dh.mean())],
            "pearson_r": float(np.corrcoef(dt, dh)[0, 1]),
            "sign_agreement": float((np.sign(dt) == np.sign(dh)).mean()),
            "error (tinker diff - hf diff)": q(dt - dh, True),
            "median_abs_error / median_abs_effect": float(
                np.median(np.abs(dt - dh)) / np.median(np.abs(dt))
            ),
        }
    return S


summary = {}
for model in MODELS:
    tag = short(model)
    tinker = {
        (r["sid"], r["variant"]): r for r in load(f"t12_prompt_side_{tag}") if r["test"] == "sens"
    }
    rows = load(f"hf_cmp_{tag}")
    S = {"hf_info": rows[0]["info"]}
    hf8 = {
        (r["sid"], r["variant"]): r for r in rows if r["kind"] == "score" and r["batch_size"] == 8
    }
    hf1 = {
        (r["sid"], r["variant"]): r for r in rows if r["kind"] == "score" and r["batch_size"] == 1
    }
    S["tinker_vs_hf_bf16"] = score_table(tinker, hf8)
    d = [
        a - b
        for k in hf1
        for a, b in zip(hf1[k]["token_logprobs"][1:], hf8[k]["token_logprobs"][1:], strict=True)
    ]
    S["hf_self_noise: batch_size 1 vs 8 (same ids, bf16)"] = {
        "per_token_logprob": q(d),
        "continuation_logprob_8tok": q(
            [
                sum(hf1[k]["token_logprobs"][-CONT:]) - sum(hf8[k]["token_logprobs"][-CONT:])
                for k in hf1
            ]
        ),
    }
    f32 = load(f"hf_cmp_{tag}_float32") if exists(f"hf_cmp_{tag}_float32") else []
    if any(r["kind"] == "tf" for r in f32):  # the float32 reference run has finished
        hf32 = {(r["sid"], r["variant"]): r for r in f32 if r["kind"] == "score"}
        S["hf_fp32_info"] = f32[0]["info"]
        S["tinker_vs_hf_fp32"] = score_table(tinker, hf32)
        S["hf_bf16_vs_hf_fp32 (rounding scale of bf16 inference)"] = {
            "per_token_logprob": q(
                [
                    a - b
                    for k in hf32
                    for a, b in zip(
                        hf8[k]["token_logprobs"][1:], hf32[k]["token_logprobs"][1:], strict=True
                    )
                ]
            ),
            "continuation_logprob_8tok": q(
                [
                    sum(hf8[k]["token_logprobs"][-CONT:]) - sum(hf32[k]["token_logprobs"][-CONT:])
                    for k in hf32
                ]
            ),
        }
    # ---- Tinker's own samples, teacher-forced through HF
    by = defaultdict(list)
    for r in rows:
        if r["kind"] == "tf":
            by[r["prompt_kind"], "greedy" if r["temperature"] == 0 else "t1"].append(r)
    S["tinker_sample_logprobs_vs_hf_teacher_forced"] = {}
    for k, rs in sorted(by.items()):
        tok_d = [
            a - b for r in rs for a, b in zip(r["tinker_logprobs"], r["hf_logprobs"], strict=True)
        ]
        S["tinker_sample_logprobs_vs_hf_teacher_forced"]["/".join(k)] = {
            "n_seqs": len(rs),
            "per_token": q(tok_d, True),
            "per_sequence_sum": q([sum(r["tinker_logprobs"]) - sum(r["hf_logprobs"]) for r in rs]),
        }
    # ---- greedy decode: same ids?
    G = defaultdict(lambda: {"n": 0, "identical": 0, "mismatch": []})
    for r in rows:
        if r["kind"] != "greedy":
            continue
        g = G[r["prompt_kind"]]
        t, h = r["tinker_tokens"], r["hf_tokens"]
        g["n"] += 1
        if t == h:
            g["identical"] += 1
            continue
        i = next(
            (j for j, (a, b) in enumerate(zip(t, h, strict=False)) if a != b), min(len(t), len(h))
        )
        tt = [list(x) for x in r["tinker_topk"][i]] if i < len(t) else None
        hh = r["hf_topk"][i] if i < len(h) else None
        g["mismatch"].append(
            {
                "pid": r["pid"],
                "first_mismatch_pos": i,
                "tinker_top2": tt[:2] if tt else None,
                "hf_top2": hh[:2] if hh else None,
                "tinker_margin": tt[0][1] - tt[1][1] if tt else None,
                "hf_margin": hh[0][1] - hh[1][1] if hh else None,
            }
        )
    S["greedy_30_tokens: tinker temperature 0 vs hf argmax"] = {}
    for k, g in sorted(G.items()):
        m = [x["tinker_margin"] for x in g["mismatch"] if x["tinker_margin"] is not None]
        S["greedy_30_tokens: tinker temperature 0 vs hf argmax"][k] = {
            "n_prompts": g["n"],
            "identical_id_sequences": g["identical"],
            "mismatches": len(g["mismatch"]),
            "tinker_top1_minus_top2_at_first_mismatch (nats)": sorted(round(x, 3) for x in m),
            "mismatch_detail": g["mismatch"],
        }
    # ---- logit grid: are within-position logprob gaps multiples of 1/16 (bf16 logits)?
    gt = [
        x[1] - r["seqs"][0]["topk"][0][0][1]
        for r in tinker.values()
        for x in r["seqs"][0]["topk"][0][1:]
    ]
    gh = [x - r["next_topk_logprobs"][0] for r in hf8.values() for x in r["next_topk_logprobs"][1:]]

    def on_grid(v):
        return float(np.mean(np.abs(np.array(v) * 16 - np.round(np.array(v) * 16)) < 1e-3))

    S["frac_top20_logprob_gaps_on_1/16_grid"] = {"tinker": on_grid(gt), "hf_bf16": on_grid(gh)}
    summary[model] = S
(OUT / "hf_summary.json").write_text(json.dumps(summary, indent=1))


def brief(o, depth=0):  # print without the long per-mismatch detail
    if isinstance(o, dict):
        return {k: brief(v, depth + 1) for k, v in o.items() if k != "mismatch_detail"}
    return o


print(json.dumps(brief(summary), indent=1))
