"""Analyse t3_output_side_*.jsonl: do returned sampled ids / logprobs behave like raw samples?"""

import itertools
import json
from collections import defaultdict
from functools import cache

import numpy as np
from tk import MODELS, OUT, load, short
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODELS[0])


@cache
def mergeable(a, b):
    """Would the tokenizer write these two adjacent ids differently (same text, other ids)?"""
    s = tok.decode([a, b])
    return "�" not in s and tok.encode(s, add_special_tokens=False) != [a, b]


summary = {}
for model in MODELS:
    rows = load(f"t3_output_side_{short(model)}")
    prompt_ids = {r["pid"]: r["prompt_ids"] for r in rows if r["test"] == "sample"}
    T = [r for r in rows if r["test"] == "teacher"]
    S = {"n_sampled_sequences": len(T)}
    S["count_checks"] = {
        "len(sample_logprobs)==len(tokens)": sum(
            len(r["sample_logprobs"]) == len(r["sampled_tokens"]) for r in T
        ),
        "teacher_forced_vector_len==n_prompt+n_sampled": sum(
            r["n_returned"] == r["n_prompt"] + len(r["sampled_tokens"]) for r in T
        ),
    }
    by = defaultdict(list)
    for r in T:
        mode = "greedy1" if r["max_tokens"] == 1 else ("greedy" if r["temperature"] == 0 else "t1")
        by[r["kind"], mode].append(r)
    S["groups"] = {}
    for (kind, mode), rs in sorted(by.items()):
        d = np.concatenate(
            [np.array(r["sample_logprobs"]) - np.array(r["tf_logprobs"]) for r in rs]
        )
        g = {
            "n_seqs": len(rs),
            "n_tokens": len(d),
            "sample_lp_minus_teacher_forced_lp": {
                "frac_exactly_equal": float((d == 0).mean()),
                "median_abs": float(np.median(np.abs(d))),
                "p99_abs": float(np.quantile(np.abs(d), 0.99)),
                "max_abs": float(np.abs(d).max()),
            },
        }
        # non-canonical outputs
        noncanon, pairs, npairs, noncanon_ctx = 0, 0, 0, 0
        for r in rs:
            t = r["sampled_tokens"]
            s = tok.decode(t)
            if "�" not in s and tok.encode(s, add_special_tokens=False) != t:
                noncanon += 1
            full = prompt_ids[r["pid"]] + t
            if tok.encode(tok.decode(full), add_special_tokens=False) != full:
                noncanon_ctx += 1
            seq = [prompt_ids[r["pid"]][-1], *t]
            m = [mergeable(a, b) for a, b in itertools.pairwise(seq)]
            pairs += sum(m)
            npairs += len(m)
        g["frac_seqs_noncanonical_standalone"] = noncanon / len(rs)
        g["frac_seqs_where_prompt+output_differs_from_reencoding"] = noncanon_ctx / len(rs)
        g["frac_adjacent_pairs_the_tokenizer_would_rewrite"] = pairs / max(npairs, 1)
        g["n_adjacent_pairs_the_tokenizer_would_rewrite"] = pairs
        # partial-normalisation probe: where the model's top-1 (p>0.9) would be rewritten by the
        # tokenizer together with the previous returned id, is it still returned?
        hit = tot = 0
        for r in rs:
            seq = [prompt_ids[r["pid"]][-1], *r["sampled_tokens"]]
            for i, top in enumerate(r["sample_topk"]):
                if top and top[0][1] > np.log(0.9) and mergeable(seq[i], top[0][0]):
                    tot += 1
                    hit += r["sampled_tokens"][i] == top[0][0]
        g["confident_top1_that_tokenizer_would_merge: n / returned_as_is"] = [tot, hit]
        if mode != "t1":  # argmax checks against the independent prompt-scoring query
            ok = tie = bad = 0
            bad_ex = []
            for r in rs:
                for t, top in zip(r["sampled_tokens"], r["tf_topk"], strict=True):
                    best = top[0][1]
                    tied = [i for i, lp in top if lp == best]
                    if t == top[0][0] and len(tied) == 1:
                        ok += 1
                    elif t in tied:
                        tie += 1
                    else:
                        bad += 1
                        bad_ex.append({"pid": r["pid"], "token": t, "top": top[:3]})
            g["temp0_token_vs_independent_argmax"] = {
                "unique_argmax_match": ok,
                "exact_tie_and_token_is_among_tied": tie,
                "MISMATCH": bad,
                "mismatch_examples": bad_ex[:5],
            }
        S["groups"][f"{kind}/{mode}"] = g
    ex = next(r for r in by["charhist", "greedy"] if len(r["sampled_tokens"]) > 5)
    S["example_charhist_greedy"] = {
        "tokens": ex["sampled_tokens"][:12],
        "pieces": tok.convert_ids_to_tokens(ex["sampled_tokens"][:12]),
        "text": ex["out_text"],
        "sample_logprobs": ex["sample_logprobs"][:12],
        "tf_logprobs": ex["tf_logprobs"][:12],
    }
    summary[model] = S
(OUT / "t3_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
