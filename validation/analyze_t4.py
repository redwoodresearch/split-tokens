"""Analyse t4_hidden_extras_*.jsonl."""

import json
from collections import Counter, defaultdict

import numpy as np
from tk import MODELS, OUT, load, short


def q(x):
    x = np.abs(np.asarray(x, float))
    return {
        "n": len(x),
        "median": float(np.median(x)),
        "min": float(x.min()),
        "max": float(x.max()),
        "frac_exactly_0": float((x == 0).mean()),
    }


summary = {}
for model in MODELS:
    by = defaultdict(list)
    for r in load(f"t4_hidden_extras_{short(model)}"):
        by[r["test"]].append(r)
    S = {}
    # ---- BOS
    b = {(r["sid"], r["n_bos"]): r for r in by["bos"]}
    sids = sorted({s for s, _ in b})
    S["bos"] = {
        "n_strings": len(sids),
        "len_returned==len_sent": sum(r["n_returned"] == r["n_sent"] for r in by["bos"]),
        "n_requests": len(by["bos"]),
        "only_position0_is_None": all(
            r["prompt_logprobs"][0] is None and None not in r["prompt_logprobs"][1:]
            for r in by["bos"]
        ),
        "logprob(<|im_start|> | one BOS)": q([b[s, 1]["prompt_logprobs"][1] for s in sids]),
        "cont_lp: 1 BOS minus 0 BOS": q([b[s, 1]["cont_lp"] - b[s, 0]["cont_lp"] for s in sids]),
        "cont_lp: 2 BOS minus 1 BOS": q([b[s, 2]["cont_lp"] - b[s, 1]["cont_lp"] for s in sids]),
        "logprob(2nd prompt token 'user'): 0 BOS / 1 BOS (means)": [
            float(np.mean([b[s, 0]["prompt_logprobs"][1] for s in sids])),
            float(np.mean([b[s, 1]["prompt_logprobs"][2] for s in sids])),
        ],
    }
    # ---- special tokens
    sp = {(r["sid"], r["variant"]): r for r in by["special"]}
    S["special_tokens"] = {
        "n_strings": len(sids),
        "len_returned==len_sent": sum(r["n_returned"] == r["n_sent"] for r in by["special"]),
        "extra_tokens_when_spelled_out": Counter(
            sp[s, "spelled"]["n_sent"] - sp[s, "ids"]["n_sent"] for s in sids
        ).most_common(3),
        "cont_lp: spelled minus ids": q(
            [sp[s, "spelled"]["cont_lp"] - sp[s, "ids"]["cont_lp"] for s in sids]
        )
        | {
            "mean_signed": float(
                np.mean([sp[s, "spelled"]["cont_lp"] - sp[s, "ids"]["cont_lp"] for s in sids])
            )
        },
        "mean cont_lp ids / spelled": [
            float(np.mean([sp[s, "ids"]["cont_lp"] for s in sids])),
            float(np.mean([sp[s, "spelled"]["cont_lp"] for s in sids])),
        ],
    }
    # ---- prefix cache / order dependence
    trials = defaultdict(list)
    for r in by["cache"]:
        trials[r["trial"]].append(r)
    hits_by = defaultdict(list)
    viol, same_diff, same_cont, ab_diff, n_same_pairs, n_ident = 0, [], [], [], 0, 0
    hit_vs_miss_tok = []
    for rs in trials.values():
        rs.sort(key=lambda r: r["step"])
        for r in rs:
            hits_by[r["order"], r["step"], r["which"]].append(r["cache_hit_tokens"])
            viol += r["cache_hit_tokens"] > r["max_lcp_with_earlier"]
        for w in "ABE":
            occ = [r for r in rs if r["which"] == w]
            for o in occ[1:]:
                d = np.array(o["prompt_logprobs"][1:]) - np.array(occ[0]["prompt_logprobs"][1:])
                n_same_pairs += 1
                n_ident += bool((d == 0).all())
                same_diff.append(float(np.abs(d).max()))
                same_cont.append(o["cont_lp"] - occ[0]["cont_lp"])
                if o["cache_hit_tokens"] != occ[0]["cache_hit_tokens"]:
                    hit_vs_miss_tok.append(float(np.abs(d).max()))
        a = next(r for r in rs if r["which"] == "A")
        bb = next(r for r in rs if r["which"] == "B")
        ab_diff.append(bb["cont_lp"] - a["cont_lp"])
    S["prefix_cache"] = {
        "n_trials": len(trials),
        "prompt_len_tokens": Counter(r["n_sent"] for r in by["cache"]).most_common(1)[0][0],
        "cache_hit_tokens by (order, step, which): min/median/max": {
            f"{k[0]} step{k[1]} {k[2]}": [int(min(v)), float(np.median(v)), int(max(v))]
            for k, v in sorted(hits_by.items())
        },
        "requests_where_hits_exceed_common_id_prefix_with_earlier_requests": int(viol),
        "all_hits_multiple_of_128": all(r["cache_hit_tokens"] % 128 == 0 for r in by["cache"]),
        "same_ids_repeated: pairs / bit_identical": [n_same_pairs, n_ident],
        "same_ids_repeated: max_abs_token_logprob_diff": q(same_diff),
        "same_ids_repeated_with_different_cache_hit_count: max_abs_token_logprob_diff": q(
            hit_vs_miss_tok
        )
        if hit_vs_miss_tok
        else None,
        "same_ids_repeated: cont_lp_diff": q(same_cont),
        "B_minus_A cont_lp (different ids, same string)": q(ab_diff),
        "B_minus_A when A sent first / B sent first (median abs)": [
            float(np.median(np.abs(ab_diff[0::2]))),
            float(np.median(np.abs(ab_diff[1::2]))),
        ],
    }
    # cold-cache recheck: every cache-phase request vs the same ids through a brand-new client
    orig = defaultdict(list)
    for r in by["cache"]:
        orig[r["trial"], r["which"]].append(r)
    n = ident = anom = anom_ident = 0
    for r in by["recheck"]:
        for o in orig[r["trial"], r["which"]]:
            assert o["prompt_ids"] == r["prompt_ids"]
            same = o["prompt_logprobs"] == r["prompt_logprobs"] and [
                list(x) for x in o["seqs"][0]["topk"][0]
            ] == [list(x) for x in r["seqs"][0]["topk"][0]]
            n += 1
            ident += same
            if o["cache_hit_tokens"] > o["max_lcp_with_earlier"]:
                anom += 1
                anom_ident += same
    S["prefix_cache"]["cold_client_recheck"] = {
        "cache_phase_requests_compared": n,
        "bit_identical (all token logprobs + next-token top-20)": ident,
        "of which requests with impossible hit counts: n / bit_identical": [anom, anom_ident],
        "hit counts reported by the cold clients (should all be 0)": dict(
            Counter(r["cache_hit_tokens"] for r in by["recheck"])
        ),
    }
    cl = defaultdict(list)
    ref = {}
    cl_ident = Counter()
    for r in sorted(by["clients"], key=lambda r: r["t_send"]):
        cl[r["via"]].append(r["cache_hit_tokens"])
        if r["via"] == "client1":
            ref[r["trial"]] = r["prompt_logprobs"]
        else:
            cl_ident[r["via"]] += r["prompt_logprobs"] == ref[r["trial"]]
    S["cache_sharing_across_clients"] = {
        "cache_hit_tokens min/max by client": {k: [min(v), max(v)] for k, v in cl.items()},
        "bit_identical_to_first_request (of 12)": dict(cl_ident),
    }
    S["long_prompts"] = [
        {
            k: r.get(k)
            for k in (
                "n_sent",
                "n_returned",
                "code",
                "out_text",
                "code_recalled",
                "cache_hit_tokens",
                "error",
            )
        }
        for r in sorted(by["long"], key=lambda r: r["n_sent"])
    ]
    # ---- seed behaviour (temperature 1, num_samples=3)
    reqs = defaultdict(list)
    for r in by["seed"]:
        reqs[r["sid"], r["seed"]].append([tuple(s["tokens"]) for s in r["seqs"]])
    seeded = {k: v for k, v in reqs.items() if k[1] is not None}
    unseeded = {k: v for k, v in reqs.items() if k[1] is None}
    S["seed"] = {
        "n_prompts": len(seeded),
        "fixed seed: prompts whose 3 repeat requests returned identical samples": sum(
            len({tuple(x) for x in v}) == 1 for v in seeded.values()
        ),
        "fixed seed: requests whose 3 samples are all identical / n requests": [
            sum(len(set(x)) == 1 for v in seeded.values() for x in v),
            sum(len(v) for v in seeded.values()),
        ],
        "no seed: requests whose 3 samples are all distinct / n requests": [
            sum(len(set(x)) == 3 for v in unseeded.values() for x in v),
            sum(len(v) for v in unseeded.values()),
        ],
        "no seed: prompts whose 3 repeat requests returned identical samples": sum(
            len({tuple(x) for x in v}) == 1 for v in unseeded.values()
        ),
    }
    summary[model] = S
(OUT / "t4_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
