"""E2 "model-likely" synthetic re-segmentations: a better-matched stand-in for natural divergence.

Random splits are very unlikely under the model (about -20 nats), natural divergences are not
(they are the model's own choice). Here, for every canonical conversation, `--k` candidate
single-site re-cuts of assistant-turn letter strings are proposed (split in two, boundary shift,
2->3 and 3->2 tokens) and scored by the BASE model; the candidate with the highest
log-likelihood is kept. pos_ids = that candidate ("live"), neg_ids = canonical ("replay").

    uv run experiments/e2_sets_likely.py --model q36
-> data/e2_train_<model>_synlikely.jsonl, data/e2_eval_<model>_syn_likely.jsonl
   (meta.ll_diff = log-likelihood of the kept candidate minus canonical, nats; meta.ll_diffs = all)
"""

import argparse
import asyncio
import random

import numpy as np
from e2_common import DATA, MODELS, read_jsonl, write_jsonl
from e2_sets import canon_conv, masks

from splittok import retok
from splittok.core import decode, gather, get_clients_async, score_ids, set_concurrency

KINDS = [{"mode": "split"}, {"mode": "merge_shift"}, {"mode": "recut", "w": 2, "k": 3}, {"mode": "recut", "w": 3, "k": 2}]  # fmt: skip


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--k", type=int, default=16)
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    set_concurrency(384)
    client, tok = await get_clients_async(model)
    val = {r["id"] for r in read_jsonl(DATA / f"e2_eval_{slug}_nat_val.jsonl")}

    async def ll(ids, start):
        lps = await score_ids(client, ids)
        return float(sum(x for x in lps[start:] if x is not None))

    async def one(r: dict, rng: random.Random) -> dict | None:
        ids, is_asst, _ = masks(canon_conv(model, r))
        prot, cands = [not x for x in is_asst], []
        for j in range(a.k):
            new = retok.resegment(tok, ids, rng, n=1, protected=prot, where=lambda t: sum(c.isalpha() for c in t) >= 3, **KINDS[j % len(KINDS)])  # fmt: skip
            if new != ids and new not in cands:
                cands.append(new)
        if not cands:
            return None
        first = min(next(i for i, (x, y) in enumerate(zip(c, ids)) if x != y) for c in cands)
        base, *alts = await asyncio.gather(ll(ids, first), *(ll(c, first) for c in cands))
        diffs = [x - base for x in alts]
        best = cands[int(np.argmax(diffs))]
        d = retok.diff_spans(tok, best, ids)
        assert decode(model, best) == decode(model, ids) and all(is_asst[i] for s in d for i in range(*s["b"]))  # fmt: skip
        meta = {"mode": "likely", "where": "asst", "n_spans": len(d), "n_divergent_tokens": sum(len(s["a_ids"]) for s in d), "token_count_diff": len(best) - len(ids), "dist_last_div_to_end": len(best) - max(s["a"][1] for s in d), "spans": [[s["a_pieces"], s["b_pieces"]] for s in d], "n_tokens": len(best), "ll_diff": max(diffs), "ll_diffs": [round(x, 2) for x in diffs]}  # fmt: skip
        return {"id": r["id"], "set": "syn_likely", "pos_ids": best, "neg_ids": ids, "meta": meta}

    for split, n, dst in (("train", a.n_train, f"e2_train_{slug}_synlikely"), ("test", a.n_eval, f"e2_eval_{slug}_syn_likely")):  # fmt: skip
        recs = [
            r for r in read_jsonl(DATA / f"e2_convs_{slug}_{split}.jsonl") if r["id"] not in val
        ]
        src = random.Random(f"e2-likely-{split}").sample(recs, n)
        res = await gather([one(r, random.Random(f"e2-likely-{r['id']}")) for r in src], desc=dst)
        rows = [r for r in res if isinstance(r, dict)]
        write_jsonl(DATA / f"{dst}.jsonl", rows)
        x = np.array([r["meta"]["ll_diff"] for r in rows])
        allx = np.array([v for r in rows for v in r["meta"]["ll_diffs"]])
        print(dst, "rows", len(rows), "errors", sum(isinstance(r, Exception) for r in res), "kept candidate: median ll diff", round(float(np.median(x)), 2), "share > 0", round(float((x > 0).mean()), 3), "| all candidates: median", round(float(np.median(allx)), 2), flush=True)  # fmt: skip


if __name__ == "__main__":
    asyncio.run(main())
