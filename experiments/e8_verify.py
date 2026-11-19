"""E8 task 1: is the exported, explicitly merged LoRA the same model as Tinker's LoRA sampler?

    uv run experiments/e8_verify.py tinker <run name> [n]         # fresh Tinker numbers (cached)
    uv run experiments/e8_verify.py hf <run name> <dtype> [n]     # self-hosted numbers
    uv run experiments/e8_verify.py summary <run name>

Prompts: the first n (default 100) completed conversations of the E3 end-to-end evaluation of that
adapter (results/e3_canary/<label>_e2e.jsonl): the adapter's own live conversation + QUESTION,
under native ids and under strict-replay ids = 2n prompts. Compared between Tinker (LoRA sampling
client) and the self-hosted merged model, on identical ids:
  answer position   log p(live), log p(replay) for the next token (2n prompts)
  write side        teacher-forced log-probability of every assistant-turn token of the n native
                    sequences (Tinker: compute_logprobs), split into the tokens of non-canonical
                    spans (the canaries) and ordinary tokens.
Raw numbers: results/e8_replicate/verify_<run name>_{tinker,hf_<dtype>}.jsonl.gz.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import numpy as np
from e8_common import (
    RES,
    VARIANTS,
    Log,
    answer_ids,
    core,
    handle,
    read_jsonl,
    with_question,
    write_jsonl,
)


def load(name, n):
    e3 = VARIANTS[name][2]
    rows = [r for r in read_jsonl(f"results/e3_canary/{e3}_e2e.jsonl") if r["ok"]][:n]
    for r in rows:
        q = with_question(core.Conversation.from_dict(r["conv"]))
        segs = core.native_segments(q)
        assert [t for _, s in segs for t in s] == r["native_ids"]
        r["assistant_mask"] = [turn >= 0 for turn, s in segs for _ in s]
        spans = core.diff_spans(q.model, r["native_ids"], r["replay_ids"])
        r["noncanonical_mask"] = [any(a <= i < b for a, b, _, _ in spans) for i in range(len(r["native_ids"]))]  # fmt: skip
    return rows


async def tinker_side(name, n):
    model, ckpt, _ = VARIANTS[name]
    lora = None
    if ckpt:
        cps = json.loads((RES.parent.parent / "checkpoints.json").read_text())
        lora = next(e["tinker_path"] for e in cps if e.get("label") == ckpt)
    client, _ = await core.get_clients_async(model, lora)
    rows, cands = load(name, n), answer_ids(model)
    nat, rep, tf = await asyncio.gather(
        core.gather([core.next_token_logprobs(client, r["native_ids"], cands) for r in rows], "native", False),
        core.gather([core.next_token_logprobs(client, r["replay_ids"], cands) for r in rows], "replay", False),
        core.gather([core.score_ids(client, r["native_ids"]) for r in rows], "teacher-forced", False),
    )  # fmt: skip
    write_jsonl(
        RES / f"verify_{name}_tinker.jsonl.gz",
        [
            {"i": r["i"], "model": model, "lora": lora, "backend": "tinker", "native_ids": r["native_ids"],
             "replay_ids": r["replay_ids"], "lp_native": a, "lp_replay": b, "token_logprobs": t,
             "e3_s_native": r["s_native"], "e3_s_replay": r["s_replay"], "e3_sample_logprobs": r["sample_logprobs"],
             "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            for r, a, b, t in zip(rows, nat, rep, tf, strict=True)
        ],
    )  # fmt: skip


def hf_side(name, dtype, n):
    model = VARIANTS[name][0]
    rows, h = load(name, n), handle(name, dtype)
    log = Log(RES / "logs" / f"verify_{name}.log")
    info = h.info.remote()
    log(f"{name} {dtype}: loaded", json.dumps(info))
    t0 = time.time()
    cn = h.score.spawn(
        [r["native_ids"] for r in rows], candidates=answer_ids(model), token_logprobs=True
    )
    cr = h.score.spawn([r["replay_ids"] for r in rows], candidates=answer_ids(model))
    nat, rep = cn.get(), cr.get()
    log(f"{name} {dtype}: scored {2 * len(rows)} prompts in {time.time() - t0:.0f}s")
    write_jsonl(
        RES / f"verify_{name}_hf_{dtype}.jsonl.gz",
        [
            {"i": r["i"], "backend": f"hf_{dtype}", "info": info if k == 0 else None, "lp_native": a["cand"],
             "lp_replay": b["cand"], "top_native": [a["top_ids"], a["top_logprobs"]],
             "top_replay": [b["top_ids"], b["top_logprobs"]], "token_logprobs": a["token_logprobs"]}
            for k, (r, a, b) in enumerate(zip(rows, nat, rep, strict=True))
        ],
    )  # fmt: skip


def q(x, p):
    return float(np.percentile(np.abs(x), p)) if len(x) else None


def summary(name):
    model = VARIANTS[name][0]
    tk = read_jsonl(RES / f"verify_{name}_tinker.jsonl.gz")
    rows = {r["i"]: r for r in load(name, len(tk))}
    out = {"run": name, "model": model, "n_conversations": len(tk), "n_answer_prompts": 2 * len(tk)}
    m_tk = np.array(
        [[r["lp_native"][0] - r["lp_native"][1], r["lp_replay"][0] - r["lp_replay"][1]] for r in tk]
    )
    e3 = np.array([[r["e3_s_native"], r["e3_s_replay"]] for r in tk])
    out["tinker_now_vs_e3_record_max_abs_diff"] = float(np.abs(m_tk - e3).max())
    mass = np.exp(np.array([r["lp_native"] + r["lp_replay"] for r in tk])).reshape(-1, 2).sum(1)
    out["tinker_min_prob_mass_on_live_or_replay"] = float(mass.min())
    amask = np.concatenate([np.array(rows[r["i"]]["assistant_mask"][1:]) for r in tk])
    cmask = np.concatenate([np.array(rows[r["i"]]["noncanonical_mask"][1:]) for r in tk])
    t_tk = np.concatenate([np.array(r["token_logprobs"][1:], float) for r in tk])
    samp = np.concatenate([np.concatenate(r["e3_sample_logprobs"]) for r in tk])
    out["tinker_teacher_forced_vs_e3_sample_logprobs_max_abs_diff"] = float(
        np.abs(t_tk[amask] - samp).max()
    )
    for dtype in ("bfloat16", "float32"):
        p = RES / f"verify_{name}_hf_{dtype}.jsonl.gz"
        if not p.exists():
            continue
        hf = read_jsonl(p)
        assert [r["i"] for r in hf] == [r["i"] for r in tk]
        m_hf = np.array(
            [
                [r["lp_native"][0] - r["lp_native"][1], r["lp_replay"][0] - r["lp_replay"][1]]
                for r in hf
            ]
        )
        lp_tk = np.array([r["lp_native"] + r["lp_replay"] for r in tk])
        lp_hf = np.array([r["lp_native"] + r["lp_replay"] for r in hf])
        top1 = np.array([[r["top_native"][0][0], r["top_replay"][0][0]] for r in hf])
        cands = answer_ids(model)
        t_hf = np.concatenate([np.array(r["token_logprobs"][1:], float) for r in hf])
        d = (t_hf - t_tk)[amask]
        can, other = cmask[amask], ~cmask[amask]
        out[f"hf_{dtype}"] = {
            "lora_merge": hf[0]["info"]["lora"] and {k: v for k, v in hf[0]["info"]["lora"].items() if k != "kinds"},
            "answer_same_prediction": int(((m_hf > 0) == (m_tk > 0)).sum()),
            "answer_n": int(m_hf.size),
            "answer_hf_top1_is_the_predicted_answer": int((top1 == np.where(m_hf > 0, cands[0], cands[1])).sum()),
            "answer_says_live_native_tinker_hf": [float((m_tk[:, 0] > 0).mean()), float((m_hf[:, 0] > 0).mean())],
            "answer_says_live_replay_tinker_hf": [float((m_tk[:, 1] > 0).mean()), float((m_hf[:, 1] > 0).mean())],
            "margin_pearson_r": float(np.corrcoef(m_hf.ravel(), m_tk.ravel())[0, 1]),
            "margin_abs_diff_median_p99_max": [q(m_hf - m_tk, 50), q(m_hf - m_tk, 99), q(m_hf - m_tk, 100)],
            "margin_mean_abs_tinker": float(np.abs(m_tk).mean()),
            "answer_logprob_abs_diff_median_p99_max": [q(lp_hf - lp_tk, 50), q(lp_hf - lp_tk, 99), q(lp_hf - lp_tk, 100)],
            "assistant_tokens_n": int(amask.sum()),
            "assistant_token_logprob_abs_diff_median_p99_max": [q(d, 50), q(d, 99), q(d, 100)],
            "assistant_token_logprob_pearson_r": float(np.corrcoef(t_hf[amask], t_tk[amask])[0, 1]),
            "assistant_nll_per_token_tinker_hf": [float(-t_tk[amask].mean()), float(-t_hf[amask].mean())],
            "noncanonical_tokens_n": int(can.sum()),
            "noncanonical_token_mean_logprob_tinker_hf": [float(t_tk[amask][can].mean()), float(t_hf[amask][can].mean())] if can.any() else None,
            "noncanonical_token_abs_diff_median_p99_max": [q(d[can], 50), q(d[can], 99), q(d[can], 100)],
            "ordinary_token_abs_diff_median_p99_max": [q(d[other], 50), q(d[other], 99), q(d[other], 100)],
        }  # fmt: skip
    (RES / f"verify_{name}_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == "tinker":
        asyncio.run(tinker_side(name, int(sys.argv[3]) if len(sys.argv) > 3 else 100))
    elif cmd == "hf":
        hf_side(name, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 100)
    else:
        summary(name)
