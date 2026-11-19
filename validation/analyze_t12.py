"""Analyse t12_prompt_side_*.jsonl -> noise floor and prompt-tokenization sensitivity."""

import json
from collections import defaultdict

import numpy as np
from tk import MODELS, OUT, load, short


def q(x):
    x = np.abs(np.asarray(x, float))
    return {
        "n": len(x),
        "median": float(np.median(x)),
        "p90": float(np.quantile(x, 0.9)),
        "max": float(x.max()),
        "frac_exactly_0": float((x == 0).mean()),
    }


summary = {}
for model in MODELS:
    rows = load(f"t12_prompt_side_{short(model)}")
    by = defaultdict(list)
    for r in rows:
        by[r["test"]].append(r)
    S = {"n_requests": len(rows)}
    scored = [r for r in rows if r["test"] != "continuation"]
    S["length_check"] = {
        "n": len(scored),
        "n_returned_equals_n_sent": sum(r["n_returned"] == r["n_sent"] for r in scored),
        "pos0_is_None": sum(r["prompt_logprobs"][0] is None for r in scored),
        "any_other_None": sum(any(v is None for v in r["prompt_logprobs"][1:]) for r in scored),
    }
    # ---- noise floor: same ids, 10 repeats
    noise = defaultdict(list)
    for r in by["noise_seq"] + by["noise_burst"]:
        noise[r["sid"]].append(r)
    tok_spread, cont_dev, top1_spread, cache = [], [], [], []
    for rs in noise.values():
        m = np.array([r["prompt_logprobs"][1:] for r in rs], float)
        tok_spread += list(m.max(0) - m.min(0))
        c = np.array([r["cont_lp"] for r in rs])
        cont_dev += list(c - c.mean())
        t = [dict(r["seqs"][0]["topk"][0]) for r in rs]  # next-token top-20 after the sequence
        common = set.intersection(*[set(d) for d in t])
        top1_spread += [max(d[k] for d in t) - min(d[k] for d in t) for k in common]
        cache += [r["cache_hit_tokens"] for r in rs]
    S["noise_floor"] = {
        "n_prompts": len(noise),
        "repeats_each": len(next(iter(noise.values()))),
        "per_prompt_token_logprob_spread(max-min over repeats)": q(tok_spread),
        "continuation_logprob(8 tok)_deviation_from_mean": q(cont_dev),
        "next_token_top20_logprob_spread": q(top1_spread),
        "cache_hit_tokens_values": sorted(set(cache))[:20],
        "frac_requests_with_cache_hit": float(np.mean(np.array(cache) > 0)),
    }
    # ---- sensitivity
    sens = {(r["sid"], r["variant"]): r for r in by["sens"]}
    rep = {r["sid"]: r for r in by["sens_repeat"]}
    sids = sorted(rep)
    d_noise = [rep[s]["cont_lp"] - sens[s, "canon"]["cont_lp"] for s in sids]
    d_split = [sens[s, "split1"]["cont_lp"] - sens[s, "canon"]["cont_lp"] for s in sids]
    d_char = [sens[s, "char"]["cont_lp"] - sens[s, "canon"]["cont_lp"] for s in sids]
    nf = float(np.abs(d_noise).max())
    S["sensitivity_continuation_logprob"] = {
        "canon_repeat_minus_canon (matched noise)": q(d_noise),
        "split1_minus_canon": q(d_split) | {"mean_signed": float(np.mean(d_split))},
        "char_minus_canon": q(d_char) | {"mean_signed": float(np.mean(d_char))},
        "frac_split1_beyond_max_noise": float((np.abs(d_split) > nf).mean()),
        "frac_char_beyond_max_noise": float((np.abs(d_char) > nf).mean()),
        "max_noise": nf,
    }
    # logprobs of the non-canonical pieces themselves. split_pos is recoverable as the first
    # index where canon and split1 ids differ.
    first, second, canon_tok, char_tok, canon_user = [], [], [], [], []
    for s in sids:
        a, b = sens[s, "canon"], sens[s, "split1"]
        j = next(i for i, (x, y) in enumerate(zip(a["prompt_ids"], b["prompt_ids"])) if x != y)
        canon_tok.append(a["prompt_logprobs"][j])
        first.append(b["prompt_logprobs"][j])
        second.append(b["prompt_logprobs"][j + 1])
        ch = sens[s, "char"]
        n_user_char = ch["n_sent"] - a["n_sent"]
        char_tok.append(float(np.mean(ch["prompt_logprobs"][4 : 4 + n_user_char])))
        canon_user.append(float(np.mean(a["prompt_logprobs"][4:-20])))
    S["piece_logprobs"] = {
        "canon_token_at_split_pos_mean": float(np.mean(canon_tok)),
        "split_first_piece_mean": float(np.mean(first)),
        "split_second_piece_mean": float(np.mean(second)),
        "char_variant_mean_per_token_logprob_in_user_text": float(np.mean(char_tok)),
        "canon_variant_mean_per_token_logprob_in_user_text": float(np.mean(canon_user)),
    }
    two = by["sens_2chunk"]
    S["two_chunks_vs_one_chunk_same_ids"] = q(
        [r["cont_lp"] - sens[r["sid"], "split1"]["cont_lp"] for r in two]
    ) | {"vs_canon": q([r["cont_lp"] - sens[r["sid"], "canon"]["cont_lp"] for r in two])}
    # does request order / cache state matter for the difference?
    order = [sens[s, "split1"]["t_send"] < sens[s, "canon"]["t_send"] for s in sids]
    S["order_check"] = {
        "n_split_sent_first": int(sum(order)),
        "median_abs_split_minus_canon_when_split_first": float(
            np.median(np.abs([d for d, o in zip(d_split, order) if o]))
        ),
        "median_abs_split_minus_canon_when_canon_first": float(
            np.median(np.abs([d for d, o in zip(d_split, order) if not o]))
        ),
        "cache_hit_tokens_in_sens": sorted({r["cache_hit_tokens"] for r in by["sens"]})[:20],
    }
    summary[model] = S
(OUT / "t12_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
