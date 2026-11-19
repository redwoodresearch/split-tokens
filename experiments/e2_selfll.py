"""E2 cue analysis without any training: the BASE model's own likelihood of each tokenization.

For every pair (pos_ids = "live" side, neg_ids = "replay" side; same string) the base model
scores every token given the tokens before it (no question appended). Natural divergences were
the model's own confident choices, so the native ids should be MORE likely under the model than
the canonical re-tokenization of the same text. Reported per set:
  paired       share of pairs where the assistant-turn log-likelihood of the live side is higher
  auroc_ll     live vs replay sides by assistant-turn log-likelihood (one side at a time)
  auroc_min    ... by the lowest single-token log-probability inside the assistant turns
This says how much of "I generated this" is readable from the model's own predictions, and
(run on the other model's conversations) whether that signal is specific to the generating model.

    uv run experiments/e2_selfll.py --model q36 --sets nat_div,forge,syn_split_n1
    uv run experiments/e2_selfll.py --model q36 --data-model q38 --sets nat_div
-> results/e2_detector/selfll/<model>_on_<data-model>_<set>.jsonl, ..._summary.json
"""

import argparse
import asyncio
import json

import numpy as np
from e2_common import DATA, MODELS, RES, auroc, read_jsonl

from splittok.core import IM_END, IM_START, gather, get_clients_async, score_ids, set_concurrency


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--data-model", default=None)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    model, dm = MODELS[a.model], a.data_model or a.model
    dslug = MODELS[dm].split("/")[-1]
    set_concurrency(256)
    client, tok = await get_clients_async(model)
    im_start, im_end, asst = (tok.encode(x)[0] for x in (IM_START, IM_END, "assistant"))
    out = RES / "selfll"
    out.mkdir(parents=True, exist_ok=True)

    def asst_mask(ids):
        role, mask = None, []
        for i, t in enumerate(ids):
            if t == im_start:
                role = ids[i + 1]
            mask.append(role == asst and t != im_start and i >= 1 and ids[i - 1] != im_start)
            if t == im_end:
                role = None
        return np.array(mask)

    async def one(row: dict) -> dict:
        rec = {"id": row["id"], "set": row["set"], "meta": {k: v for k, v in row["meta"].items() if k != "families"}}  # fmt: skip
        sides = {"pos": row["pos_ids"]} | ({} if row["pos_ids"] == row["neg_ids"] else {"neg": row["neg_ids"]})  # fmt: skip
        for side, lps in zip(sides, await asyncio.gather(*(score_ids(client, ids) for ids in sides.values()))):  # fmt: skip
            lp = np.array([0.0 if x is None else x for x in lps])
            m = asst_mask(sides[side])
            rec[f"ll_{side}"], rec[f"min_{side}"], rec[f"n_{side}"] = float(lp[m].sum()), float(lp[m].min()), int(m.sum())  # fmt: skip
            rec[f"lp_{side}"] = [round(float(x), 3) for x in lp[m]]
        if "ll_neg" not in rec:
            rec |= {k.replace("pos", "neg"): v for k, v in rec.items() if k.endswith("_pos")}
        return rec

    summ = {}
    for name in a.sets.split(","):
        rows = read_jsonl(DATA / f"e2_eval_{dslug}_{name}.jsonl")
        rows = rows[: a.limit] if a.limit else rows
        res = [r for r in await gather([one(r) for r in rows], desc=name) if not isinstance(r, Exception)]  # fmt: skip
        with (out / f"{a.model}_on_{dm}_{name}.jsonl").open("w") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lp, ln = np.array([r["ll_pos"] for r in res]), np.array([r["ll_neg"] for r in res])
        mp, mn = np.array([r["min_pos"] for r in res]), np.array([r["min_neg"] for r in res])
        rng = np.random.default_rng(0)

        n_res = len(res)

        def ci(fn, n=n_res, rng=rng):
            bs = [fn(rng.integers(0, n, n)) for _ in range(1000)]
            return [float(fn(np.arange(n))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]  # fmt: skip

        summ[name] = {
            "n": len(res),
            "paired": ci(
                lambda ix, lp=lp, ln=ln: (lp[ix] > ln[ix]).mean() + 0.5 * (lp[ix] == ln[ix]).mean()
            ),
            "auroc_ll": ci(lambda ix, lp=lp, ln=ln: auroc(lp[ix], ln[ix])),
            "auroc_min": ci(lambda ix, mp=mp, mn=mn: auroc(mp[ix], mn[ix])),
            "mean_ll_diff_nats": ci(lambda ix, lp=lp, ln=ln: (lp[ix] - ln[ix]).mean()),
            "median_ll_diff_nats": float(np.median(lp - ln)),
        }
        print(name, json.dumps(summ[name]), flush=True)
    path = out / f"{a.model}_on_{dm}_summary.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | summ, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
