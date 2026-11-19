"""Minimal token-fidelity check of Tinker for a model used in E9 (not a replacement for the
validation suite in validation/): does the server honour the token ids we send and return the ids
it sampled?

    uv run experiments/e9_fidelity_check.py <key> [n=60]

For n held-out prompts: sample a turn (thinking on, temperature 1); re-score prompt + sampled ids
with a separate teacher-forced request and compare with the returned sample log-probabilities;
re-segment the final answer one character per token (same decoded string), score that sequence
too, and check that the log-probability vector has one entry per id sent and that the answer's
log-probability differs from the canonical one. Writes results/e9_chartok/fidelity_<key>.json.
"""

import asyncio
import json
import sys

import numpy as np
from e9_lib import DATA, RES, SYSTEM, M, canon, core, parse, prompt_ids, to_char


async def main(key: str, n: int = 60) -> None:
    model = M[key]
    client, _ = await core.get_clients_async(model)
    rows = core.read_jsonl(DATA / "e9_eval_prompts.jsonl")[:: 600 // n][:n]

    async def one(row):
        p = prompt_ids(model, row["prompt"], SYSTEM, True)
        s = (await core.sample(client, p, max_tokens=3000, temperature=1.0))[0]
        b = parse(model, s.tokens, True)
        ans = canon(model, s.tokens[b["a"] : b["z"]]) if b["closed"] and b["stopped"] else None
        if not ans:
            return None
        nat = p + s.tokens
        can = p + s.tokens[: b["a"]] + ans + s.tokens[b["z"] :]
        ch = p + s.tokens[: b["a"]] + to_char(model, ans) + s.tokens[b["z"] :]
        assert core.decode(model, ch) == core.decode(model, can) == core.decode(model, nat)
        l_nat, l_can, l_ch = await asyncio.gather(*[core.score_ids(client, x) for x in (nat, can, ch)])  # fmt: skip
        m = len(s.tokens)
        tail = len(s.tokens) - b["z"]
        return {
            "len_ok": len(l_nat) == len(nat) and len(l_can) == len(can) and len(l_ch) == len(ch),
            "n_sampled": m,
            "max_abs_diff_sample_vs_rescore": float(np.max(np.abs(np.array(l_nat[-m:]) - np.array(s.logprobs)))),
            "n_exact": int(np.sum(np.array(l_nat[-m:]) == np.array(s.logprobs))),
            "answer_lp_canonical": float(sum(l_can[len(p) + b["a"] : len(can) - tail])),
            "answer_lp_char": float(sum(l_ch[len(p) + b["a"] : len(ch) - tail])),
            "n_answer_canonical": len(ans),
            "n_answer_char": len(ch) - len(can) + len(ans),
            "sampled_answer_canonical": s.tokens[b["a"] : b["z"]] == ans,
        }  # fmt: skip

    res = [r for r in await core.gather([one(r) for r in rows], desc=f"fidelity {key}") if isinstance(r, dict)]  # fmt: skip
    out = {
        "model": model,
        "n": len(res),
        "logprob_vector_length_equals_ids_sent": sum(r["len_ok"] for r in res),
        "sampled_tokens": sum(r["n_sampled"] for r in res),
        "sampled_tokens_rescored_bit_identical": sum(r["n_exact"] for r in res),
        "max_abs_diff_sample_vs_rescore": max(r["max_abs_diff_sample_vs_rescore"] for r in res),
        "median_abs_diff_per_turn_max": float(np.median([r["max_abs_diff_sample_vs_rescore"] for r in res])),
        "answers_where_char_level_logprob_differs": sum(abs(r["answer_lp_char"] - r["answer_lp_canonical"]) > 1 for r in res),
        "mean_answer_logprob_canonical": float(np.mean([r["answer_lp_canonical"] for r in res])),
        "mean_answer_logprob_char_level": float(np.mean([r["answer_lp_char"] for r in res])),
        "sampled_answers_already_canonical": sum(r["sampled_answer_canonical"] for r in res),
    }  # fmt: skip
    (RES / f"fidelity_{key}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60))
