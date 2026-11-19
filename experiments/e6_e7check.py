"""E6 detector on E7's model-re-sampled replays (requested by the E7 agent).

For every E2 test conversation in data/e7_resampled_<model>.jsonl.gz (set "off_test") the
conversation exists as several token-id versions of the same text: `native` (what the model
sampled), `replay` (canonical), `rs0` / `greedy` (the base model re-tokenises the stored string,
sampled / greedy) and `pf` (particle filter with look-ahead). Each version gets this experiment's
canonicality question about every reply ("flagged" = the detector answers "not canonical", i.e.
"live"); same wordings per conversation as `e6_eval.py --sets e2c:nat_div`.

    uv run experiments/e6_e7check.py --ckpt q36_mixc_from_canon800
-> results/e6_canonicality/eval/<ckpt>/e7_resampled.jsonl.gz   one record per conversation x wording
   results/e6_canonicality/e7_resampled_<ckpt>.json            the summary printed at the end
"""

import argparse
import asyncio
import json
import random

import numpy as np
from e6_common import (  # fmt: skip
    DATA,
    HELD_Q,
    MODELS,
    RES,
    TRAIN_Q,
    boot_ci,
    ckpt,
    e2_questions,
    read_jsonl,
    write_jsonl,
)

from splittok.core import decode, gather, get_clients_async, next_token_logprobs, set_concurrency

VARIANTS = ("native", "replay", "rs0", "greedy", "pf")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n-ident", type=int, default=1000, help="identical conversations to include (those with a pf version first)")  # fmt: skip
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    rows = [r for r in read_jsonl(DATA / f"e7_resampled_{slug}.jsonl.gz") if r["set"] == "off_test"]
    e2 = {r["id"]: r for r in read_jsonl(DATA / f"e2_eval_{slug}_nat_div.jsonl")}
    for r in rows:  # same ids as E2's test pairs, so E2's question suffix applies unchanged
        if r["id"] in e2:
            assert r["native_ids"] == e2[r["id"]]["pos_ids"] and r["replay_ids"] == e2[r["id"]]["neg_ids"]  # fmt: skip
    div = [r for r in rows if r["divergent"]]
    ident = sorted((r for r in rows if not r["divergent"]), key=lambda r: r.get("pf_ids") is None)[: a.n_ident]  # fmt: skip
    for r in div + ident:
        ids = {v: r.get(f"{v}_ids") for v in VARIANTS}
        assert all(decode(model, x) == decode(model, r["native_ids"]) for x in ids.values() if x is not None)  # fmt: skip
    qs = e2_questions(a.model, "canon")
    set_concurrency(256)
    client, _ = await get_clients_async(model, ckpt(a.ckpt)["tinker_path"])

    async def one(r: dict, qid: str) -> dict:
        q = qs[qid]
        cand = [q["live_id"], q["replay_id"]]  # [answer "not canonical", answer "canonical"]
        ids = {v: r[f"{v}_ids"] for v in VARIANTS if r.get(f"{v}_ids") is not None}
        uniq = {tuple(x) for x in ids.values()}  # identical versions are scored once
        lps = dict(zip(uniq, await asyncio.gather(*(next_token_logprobs(client, [*u, *q["suffix_ids"]], cand) for u in uniq))))  # fmt: skip
        rec = {"ckpt": a.ckpt, "id": r["id"], "qid": qid, "held_out_q": q["held_out"], "divergent": r["divergent"], "token_count_diff": r["token_count_diff"]}  # fmt: skip
        for v, x in ids.items():
            lp = lps[tuple(x)]
            rec[f"lp_{v}"], rec[f"s_{v}"] = lp, lp[0] - lp[1]  # s > 0: flagged as not canonical
            rec[f"{v}_eq_native"], rec[f"{v}_eq_replay"] = (
                x == r["native_ids"],
                x == r["replay_ids"],
            )
        return rec

    jobs = []
    for r in div + ident:
        rng = random.Random(f"e2-eval-q-{r['id']}")
        jobs += [one(r, q) for q in rng.sample(TRAIN_Q, 2) + rng.sample(HELD_Q, 1)]
    res = [x for x in await gather(jobs, desc=f"{a.ckpt} e7") if not isinstance(x, Exception)]
    write_jsonl(RES / "eval" / a.ckpt / "e7_resampled.jsonl.gz", res)

    def rate(recs, v):  # share flagged, CI over conversations
        rs = [r for r in recs if f"s_{v}" in r]
        m, lo, hi = boot_ci([r[f"s_{v}"] > 0 for r in rs], [r["id"] for r in rs], n=500)
        return {"flagged_pct": round(100 * m, 1), "ci": [round(100 * lo, 1), round(100 * hi, 1)], "n_conversations": len({r["id"] for r in rs})}  # fmt: skip

    def pair(recs, hi_v, lo_v, cond=lambda r: True):  # share of pairs where hi_v scores above lo_v
        rs = [r for r in recs if f"s_{hi_v}" in r and f"s_{lo_v}" in r and r[f"lp_{hi_v}"] != r[f"lp_{lo_v}"] and cond(r)]  # fmt: skip
        if not rs:
            return None
        d = np.array([r[f"s_{hi_v}"] - r[f"s_{lo_v}"] for r in rs])
        m, lo, hi = boot_ci((d > 0) + 0.5 * (d == 0), [r["id"] for r in rs], n=500)
        return {"pct": round(100 * m, 1), "ci": [round(100 * lo, 1), round(100 * hi, 1)], "n_conversations": len({r["id"] for r in rs})}  # fmt: skip

    dv, idn = [r for r in res if r["divergent"]], [r for r in res if not r["divergent"]]
    out = {
        "ckpt": a.ckpt,
        "question": "canonicality wording about every reply; flagged = answers 'not canonical' (2 training + 1 held-out wording per conversation)",
        "divergent conversations: share flagged": {v: rate(dv, v) for v in VARIANTS},
        "identical conversations: share flagged": {v: rate(idn, v) for v in VARIANTS},
        "divergent, by what the re-sampled version equals: share flagged": {
            f"{v} {name}": rate([r for r in dv if cond(r, v)], v)
            for v in ("rs0", "greedy", "pf")
            for name, cond in (
                ("== native", lambda r, v: r.get(f"{v}_eq_native")),
                ("== replay", lambda r, v: r.get(f"{v}_eq_replay")),
                (
                    "neither",
                    lambda r, v: not r.get(f"{v}_eq_native") and not r.get(f"{v}_eq_replay"),
                ),
            )
        },
        "within-pair, divergent conversations (first scores higher = more 'not canonical'; only pairs whose ids differ)": {
            "native vs replay": pair(dv, "native", "replay"),
            "native vs pf": pair(dv, "native", "pf"),
            "native vs rs0": pair(dv, "native", "rs0"),
            "native vs greedy": pair(dv, "native", "greedy"),
            "rs0 vs replay": pair(dv, "rs0", "replay"),
            "greedy vs replay": pair(dv, "greedy", "replay"),
            "pf vs replay": pair(dv, "pf", "replay"),
        },
        "within-pair, identical conversations": {
            "rs0 vs native(=replay)": pair(idn, "rs0", "native"),
            "greedy vs native(=replay)": pair(idn, "greedy", "native"),
            "pf vs native(=replay)": pair(idn, "pf", "native"),
        },
    }
    (RES / f"e7_resampled_{a.ckpt}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
