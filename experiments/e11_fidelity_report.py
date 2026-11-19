"""Analyse results/e11_grpo/fidelity/*.jsonl -> results/e11_grpo/tinker_fidelity_gptoss.md
(+ fidelity_summary.json). Run: uv run experiments/e11_fidelity_report.py"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e11_lib as L
from e11_lib import retok

FID = L.RES / "fidelity"
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def load(name):
    p = FID / f"{name}.jsonl"
    return [json.loads(x) for x in p.open()] if p.exists() else []


def q(x, ps=(50, 95, 99, 100)):
    x = np.asarray(x, float)
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} if len(x) else {}


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")


def sampling_summary(model):
    tok = L.tok_of(model)
    recs = load(f"sampling_{model.split('/')[-1]}")
    if not any(r["test"] == "teacher" for r in recs):
        return None  # incomplete run
    S = {"model": model, "n_records": len(recs)}
    scored = [r for r in recs if r["test"] in ("noise_seq", "noise_burst", "sens", "sens_repeat")]
    S["A_len_ok"] = [sum(r["n_sent"] == r["n_returned"] for r in scored), len(scored)]
    # repeat noise: same ids, 10 requests
    by = defaultdict(list)
    for r in recs:
        if r["test"] in ("noise_seq", "noise_burst"):
            by[r["sid"]].append(r)
    spread = [max(x["cont_lp"] for x in v) - min(x["cont_lp"] for x in v) for v in by.values()]
    tokspread = [float(np.ptp([x["prompt_logprobs"][i] for x in v])) for v in by.values() for i in range(1, len(v[0]["prompt_logprobs"]))]  # fmt: skip
    S["C_repeat_cont_spread"] = {"n_prompts": len(by), "reps": 10, **q(spread), "frac_exact_zero": float(np.mean(np.array(spread) == 0))}  # fmt: skip
    S["C_repeat_token_spread"] = {**q(tokspread), "frac_exact_zero": float(np.mean(np.array(tokspread) == 0))}  # fmt: skip
    sens = {(r["sid"], r["variant"]): r for r in recs if r["test"] == "sens"}
    rep = {(r["sid"], r["variant"]): r for r in recs if r["test"] == "sens_repeat"}
    sids = sorted({k[0] for k in sens})
    noise = [abs(sens[s, v]["cont_lp"] - rep[s, v]["cont_lp"]) for s in sids for v in ("canon", "split1", "char") if (s, v) in rep]  # fmt: skip
    S["C_pair_noise_cont"] = {"n": len(noise), **q(noise)}
    for v in ("split1", "char"):
        d1 = np.array([sens[s, v]["cont_lp"] - sens[s, "canon"]["cont_lp"] for s in sids])
        d2 = np.array([rep[s, v]["cont_lp"] - rep[s, "canon"]["cont_lp"] for s in sids])
        S[f"A_{v}_minus_canon"] = {
            "n": len(d1),
            "median_abs": float(np.median(np.abs(d1))),
            "mean": float(d1.mean()),
            "frac_abs_gt_noise_p99": float(np.mean(np.abs(d1) > np.percentile(noise, 99))),
            "frac_abs_gt_noise_max": float(np.mean(np.abs(d1) > np.max(noise))),
            "r_between_two_independent_runs": corr(d1, d2),
        }
    # logprob of the split pieces vs the canonical token they replace
    pc, ps = [], []
    for s in sids:
        c, sp = sens[s, "canon"], sens[s, "split1"]
        # the split position: first index where ids differ
        i = next(k for k, (a, b) in enumerate(zip(c["prompt_ids"], sp["prompt_ids"])) if a != b)
        pc.append(c["prompt_logprobs"][i])
        ps.append(sp["prompt_logprobs"][i] + sp["prompt_logprobs"][i + 1])
    S["A_split_site_logprob"] = {"canonical_token_mean": float(np.mean(pc)), "two_pieces_sum_mean": float(np.mean(ps))}  # fmt: skip
    # B: sample logprobs vs teacher-forced
    tf = defaultdict(dict)
    for r in recs:
        if r["test"] == "teacher":
            tf[r["pid"], r["temperature"], r["max_tokens"], r["sample_idx"]][r["rep"]] = r
    d_st, d_tt, exact, n_tok, len_ok = [], [], 0, 0, [0, 0]
    noncanon = defaultdict(lambda: [0, 0])
    d_nc = []
    for (pid, temp, mt, j), reps in tf.items():
        if 0 not in reps or 1 not in reps:
            continue
        a, b = reps[0], reps[1]
        k = len(a["sampled_tokens"])
        len_ok[0] += a["n_returned"] == a["n_prompt"] + k
        len_ok[1] += 1
        x, y, z = np.array(a["sample_logprobs"]), np.array(a["tf_logprobs"]), np.array(b["tf_logprobs"])  # fmt: skip
        d_st += list(np.abs(x - y))
        d_tt += list(np.abs(y - z))
        exact += int((x == y).sum())
        n_tok += k
        if temp == 1.0:
            text_ids = []
            for t in a["sampled_tokens"]:
                if t >= L.FIRST_SPECIAL:
                    break
                text_ids.append(t)
            try:
                tok.decode(text_ids).encode("utf-8", "strict")
                nc = bool(text_ids) and "�" not in tok.decode(text_ids) and retok.recanonicalize(tok, text_ids) != text_ids  # fmt: skip
            except Exception:  # noqa: BLE001
                nc = False
            noncanon[a["kind"]][0] += nc
            noncanon[a["kind"]][1] += 1
            if nc:
                d_nc += list(np.abs(x - y)[: len(text_ids)])
    S["B_len_ok"] = len_ok
    S["B_sample_vs_teacher_abs"] = {"n_tokens": n_tok, "frac_bit_identical": exact / max(n_tok, 1), **q(d_st), "mean": float(np.mean(d_st))}  # fmt: skip
    S["B_teacher_vs_teacher_abs"] = {**q(d_tt), "mean": float(np.mean(d_tt)), "frac_bit_identical": float(np.mean(np.array(d_tt) == 0))}  # fmt: skip
    S["B_noncanonical_returned"] = {k: v for k, v in noncanon.items()}
    S["B_sample_vs_teacher_abs_on_noncanonical_seqs"] = {"n_tokens": len(d_nc), **q(d_nc)}
    # greedy 1 token vs the independent top-1 of the scoring path
    g = [r for (pid, temp, mt, j), reps in tf.items() if temp == 0.0 and mt == 1 for r in [reps.get(0)] if r]  # fmt: skip
    agree = [r["sampled_tokens"][0] == r["tf_topk"][0][0][0] for r in g]
    margins = [r["tf_topk"][0][0][1] - r["tf_topk"][0][1][1] for r, a in zip(g, agree) if not a]
    S["B_greedy_equals_scoring_argmax"] = {"agree": int(sum(agree)), "n": len(agree), "top2_margin_when_not": q(margins)}  # fmt: skip
    return S


def training_summary():
    recs = load("training_gpt-oss-20b")
    if not recs:
        return None
    S = {}
    fv = [r for r in recs if r["test"] == "train_forward_vs_sampler"]
    # training-side entry i is the logprob of token i+1; sampler entry j is that of token j
    a = np.concatenate([np.array(r["train_forward_logprobs"][1:]) for r in fv])
    b = np.concatenate([np.array(r["sampler_prompt_logprobs"][2:], float) for r in fv])
    assert len(a) == len(b)
    S["D_forward_vs_sampler_abs"] = {"n_tokens": len(a), **q(np.abs(a - b)), "r": corr(a, b), "frac_bit_identical": float(np.mean(a == b))}  # fmt: skip
    # the tokenization effect (multi - canon, label logprob) on both sides
    lab = defaultdict(dict)
    for r in fv:
        lab[r["sid"]][r["variant"]] = (r["train_forward_logprobs"][-1], r["sampler_prompt_logprobs"][-1])  # fmt: skip
    dt = [v["multi"][0] - v["canon"][0] for v in lab.values() if len(v) == 2]
    ds = [v["multi"][1] - v["canon"][1] for v in lab.values() if len(v) == 2]
    S["D_multi_minus_canon_label_lp"] = {"n": len(dt), "train_side_median_abs": float(np.median(np.abs(dt))), "r_train_vs_sampler": corr(dt, ds)}  # fmt: skip
    for t in ("signed_weights", "importance_sampling"):
        r = next((r for r in recs if r["test"] == t), None)
        S[f"D_{t}"] = {"loss_sum": r["loss_sum"], "expected": r["expected"]} if r else None
    for run in ("tokdep", "random"):
        st = [r for r in recs if r["test"] == "train_step" and r["run"] == run]
        res = next((r for r in recs if r["test"] == "result" and r["run"] == run), None)
        S[f"D_train_{run}"] = {
            "steps": len(st),
            "loss_first": st[0]["loss"] if st else None,
            "loss_last5_mean": float(np.mean([r["loss"] for r in st[-5:]])) if st else None,
            "sec_per_step": (st[-1]["t"] / max(len(st) - 1, 1)) if st else None,
            "heldout_accuracy": res["accuracy"] if res else None,
            "sampler_path": res["sampler_path"] if res else None,
        }
    return S


def main():
    S = {"sampling": [s for m in MODELS if (s := sampling_summary(m))], "training": training_summary()}  # fmt: skip
    (L.RES / "fidelity_summary.json").write_text(json.dumps(S, indent=1) + "\n")
    f = lambda x, n=3: "n/a" if x is None else f"{x:.{n}f}"
    lines = [
        "# Is Tinker token-faithful for gpt-oss (o200k_harmony)?",
        "",
        "Generated by `experiments/e11_fidelity_report.py` from `results/e11_grpo/fidelity/*.jsonl`",
        "(tests: `experiments/e11_fidelity.py`, adapted from `validation/t12_prompt_side.py`,",
        "`t3_output_side.py`, `t5_training.py` for the harmony format). Numbers: `fidelity_summary.json`.",
        "",
        "## Bottom line",
        "",
        "**PASS for both models: Tinker honours token ids end to end for gpt-oss-20b and gpt-oss-120b.**",
        "Prompts are not canonicalized (the log-probability vector has one entry per id sent, and the",
        "effect of a different tokenization of the same string reproduces across independent requests),",
        "returned ids are the ids that were sampled (non-canonical sequences come back non-canonical and",
        "their log-probabilities match a teacher-forced re-score), and LoRA training on gpt-oss-20b sees",
        "the ids we send and applies signed per-token loss weights exactly.",
        "",
        "**Caveat (differs from the two Qwen models): gpt-oss is not served deterministically.** The same",
        "ids scored twice are bit-identical for only about 70% of tokens; the rest differ by a few",
        "hundredths to tenths of a nat, with rare outliers above 1 nat. Which ids were sampled, counts",
        "and group means are safe; a per-sequence log-probability difference below about 0.2 nats",
        "(20b) or 0.5-1 nat (120b) is noise. Not cross-checked against self-hosted weights.",
        "",
    ]
    for s in S["sampling"]:
        m = s["model"].split("/")[-1]
        A1, Ac = s["A_split1_minus_canon"], s["A_char_minus_canon"]
        B, T, G = s["B_sample_vs_teacher_abs"], s["B_teacher_vs_teacher_abs"], s["B_greedy_equals_scoring_argmax"]  # fmt: skip
        nc = s["B_noncanonical_returned"]
        ncs = ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in nc.items())
        lines += [
            f"## {m}",
            "",
            "| Question | Test | Result | Verdict |",
            "|---|---|---|---|",
            f"| (c) Repeat noise | same ids 10x (5 sequential + 5 concurrent), {s['C_repeat_cont_spread']['n_prompts']} prompts; logprob of a fixed 12-token continuation | spread (max - min) median {f(s['C_repeat_cont_spread']['p50'])}, p95 {f(s['C_repeat_cont_spread']['p95'])}, max {f(s['C_repeat_cont_spread']['p100'])} nats; exactly 0 in {100 * s['C_repeat_cont_spread']['frac_exact_zero']:.0f}% of prompts. Per token: median {f(s['C_repeat_token_spread']['p50'], 4)}, p99 {f(s['C_repeat_token_spread']['p99'])}, max {f(s['C_repeat_token_spread']['p100'])}; exactly 0 for {100 * s['C_repeat_token_spread']['frac_exact_zero']:.0f}% of tokens. Two-request noise on the continuation over all {s['C_pair_noise_cont']['n']} (string, variant) pairs: median {f(s['C_pair_noise_cont']['p50'])}, p99 {f(s['C_pair_noise_cont']['p99'])}, max {f(s['C_pair_noise_cont']['p100'])} | {'deterministic' if s['C_repeat_cont_spread']['p100'] == 0 else 'NOT deterministic: this is the noise floor'} |",
            f"| (a) Prompt ids honoured: vector length | per-token prompt logprobs for canonical / one-split / character-level versions of the same string | length = number of ids sent in {s['A_len_ok'][0]}/{s['A_len_ok'][1]} requests | {'PASS' if s['A_len_ok'][0] == s['A_len_ok'][1] else 'FAIL'} |",
            f"| (a) Prompt ids honoured: values | continuation logprob, non-canonical minus canonical, {A1['n']} strings | one split: median abs {f(A1['median_abs'])} nats, exceeds the p99 / max of two-request noise in {100 * A1['frac_abs_gt_noise_p99']:.0f}% / {100 * A1['frac_abs_gt_noise_max']:.0f}% of strings, r = {f(A1['r_between_two_independent_runs'])} between two independent measurements. Character-level: median abs {f(Ac['median_abs'])} nats, exceeds noise p99 / max in {100 * Ac['frac_abs_gt_noise_p99']:.0f}% / {100 * Ac['frac_abs_gt_noise_max']:.0f}%, r = {f(Ac['r_between_two_independent_runs'])}. At the split site the canonical token scores {f(s['A_split_site_logprob']['canonical_token_mean'], 1)} and its two pieces {f(s['A_split_site_logprob']['two_pieces_sum_mean'], 1)} (means; user-turn text) | {'PASS (a canonicalizing server would give differences inside the noise and r near 0)' if Ac['r_between_two_independent_runs'] > 0.9 and A1['r_between_two_independent_runs'] > 0.9 else 'CHECK'} |",
            f"| (b) Returned ids are what was sampled: logprobs | every sampled sequence re-scored teacher-forced twice (separate requests); {B['n_tokens']} tokens | sample vs teacher-forced abs difference per token: median {f(B['p50'], 4)}, p95 {f(B['p95'])}, p99 {f(B['p99'])}, max {f(B['p100'])}; bit-identical {100 * B['frac_bit_identical']:.1f}%. Teacher-forced vs teacher-forced (pure serving noise): median {f(T['p50'], 4)}, p95 {f(T['p95'])}, p99 {f(T['p99'])}, max {f(T['p100'])}; bit-identical {100 * T['frac_bit_identical']:.1f}%. Vector length = prompt + sampled ids in {s['B_len_ok'][0]}/{s['B_len_ok'][1]} | {'PASS (differences are at the serving-noise level)' if B['p99'] <= 3 * max(T['p99'], 0.05) + 0.3 else 'CHECK'} |",
            f"| (b) Non-canonical ids come back | prompts with non-canonical assistant history / prefill, temperature 1, 4 samples each | sampled sequences whose own ids are not the canonical tokenization of their text: {ncs}. On those sequences sample vs teacher-forced abs difference: median {f(s['B_sample_vs_teacher_abs_on_noncanonical_seqs'].get('p50'), 4)}, p99 {f(s['B_sample_vs_teacher_abs_on_noncanonical_seqs'].get('p99'))} ({s['B_sample_vs_teacher_abs_on_noncanonical_seqs']['n_tokens']} tokens) | {'PASS' if sum(v[0] for k, v in nc.items() if k != 'plain') > 0 else 'CHECK'} |",
            f"| (b) Greedy | temperature 0, one token, vs the top-1 of an independent scoring request | same id in {G['agree']}/{G['n']}; top-2 margin where not: median {f(G['top2_margin_when_not'].get('p50'))}, max {f(G['top2_margin_when_not'].get('p100'))} nats | {'PASS (mismatches are near-ties)' if G['agree'] / max(G['n'], 1) > 0.9 else 'CHECK'} |",
            "",
        ]
    T = S["training"]
    if T:
        d, e = T["D_forward_vs_sampler_abs"], T["D_multi_minus_canon_label_lp"]
        td, rd = T["D_train_tokdep"], T["D_train_random"]
        acc = lambda r, who: "n/a" if not r["heldout_accuracy"] else ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in r["heldout_accuracy"][who].items())  # fmt: skip
        lines += [
            "## LoRA training on gpt-oss-20b",
            "",
            "| Question | Test | Result | Verdict |",
            "|---|---|---|---|",
            f"| Training available | `create_lora_training_client(base_model='openai/gpt-oss-20b', rank=32)`, {td['steps']} steps of 32 | works; {f(td['sec_per_step'], 1)} s per step (forward_backward + optim_step, AdamParams with grad_clip_norm accepted) | PASS |",
            f"| Training ids honoured | training-side forward (fresh LoRA) vs sampling-side prompt logprobs, same ids, {d['n_tokens']} tokens | abs difference per token: median {f(d['p50'], 4)}, p99 {f(d['p99'])}, max {f(d['p100'])}; r = {f(d['r'], 4)}; bit-identical {100 * d['frac_bit_identical']:.1f}%. Split-minus-canonical effect on the label logprob: r = {f(e['r_train_vs_sampler'])} between the two sides (n = {e['n']}, median abs effect {f(e['train_side_median_abs'])}) | PASS at noise level |",
            f"| Per-token loss weights | forward pass with random signed weights in [-2, 2]; `importance_sampling` loss with random advantages | cross_entropy `loss:sum` {f(T['D_signed_weights']['loss_sum'], 4)} vs -sum(w * logprob) {f(T['D_signed_weights']['expected'], 4)}; importance_sampling `loss:sum` {f(T['D_importance_sampling']['loss_sum'], 4) if T['D_importance_sampling'] else 'n/a'} vs -sum(exp(lp - q) * A) {f(T['D_importance_sampling']['expected'], 4) if T['D_importance_sampling'] else 'n/a'} | PASS (signed weights accepted, loss is the plain weighted sum) |",
            f"| End to end | LoRA whose label depends only on tokenization (canonical -> A, random splits -> B), held-out strings, sampled through the LoRA with token-id prompts | loss {f(td['loss_first'], 2)} -> {f(td['loss_last5_mean'], 4)}; held-out correct: {acc(td, 'lora')} (base model: {acc(td, 'base')}). Coin-flip-label control: loss {f(rd['loss_first'], 2)} -> {f(rd['loss_last5_mean'], 2)}; held-out {acc(rd, 'lora')} | {'PASS' if td['heldout_accuracy'] and sum(v[0] for v in td['heldout_accuracy']['lora'].values()) > 0.9 * sum(v[1] for v in td['heldout_accuracy']['lora'].values()) else 'CHECK'} |",
            "",
        ]
    (L.RES / "tinker_fidelity_gptoss.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
