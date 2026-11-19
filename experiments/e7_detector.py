"""E7: do E2's replay detectors call a model-re-sampled replay "live"? (Tinker, logits only)

    uv run experiments/e7_detector.py --model q36 --ckpt q36_syn_s0     # a name in checkpoints.json
    uv run experiments/e7_detector.py --model q36 --ckpt base

For every thinking-off test conversation of data/e7_resampled_<model>.jsonl.gz that has all five
tokenisations of its string (native, replay = canonical, rs0 = string-forced sampled, greedy =
string-forced greedy, pf = particle filter with look-ahead) and for 3 question wordings (E2's own
choice per conversation: 2 used in its training, 1 held out), the detector's
score = logP(answer meaning live) - logP(answer meaning replay) is read after ids + question.
Identical id lists are sent once. -> results/e7_resample/detector/<ckpt>.jsonl
"""

import argparse
import asyncio
import json

from e2_eval import ckpt_path, wordings
from e7_common import DATA, MODELS, RES, SLUG, read_jsonl

from splittok.core import gather, get_clients_async, next_token_logprobs, set_concurrency

KINDS = ("native", "replay", "rs0", "greedy", "pf")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    slug = SLUG[a.model]
    qs = json.loads((DATA / f"e2_questions_{slug}.json").read_text())
    rows = [r for r in read_jsonl(DATA / f"e7_resampled_{slug}.jsonl.gz") if r["set"] == "off_test" and all(f"{k}_ids" in r for k in KINDS)]  # fmt: skip
    rows = rows[: a.limit] if a.limit else rows
    set_concurrency(256)
    path = ckpt_path(a.ckpt)
    client, _ = await get_clients_async(MODELS[a.model], path)

    async def one(row: dict, qid: str) -> dict:
        q = qs[qid]
        uniq = {}
        for k in KINDS:
            uniq.setdefault(tuple(row[f"{k}_ids"]), []).append(k)
        lps = await asyncio.gather(*(next_token_logprobs(client, [*ids, *q["suffix_ids"]], [q["live_id"], q["replay_id"]]) for ids in uniq))  # fmt: skip
        s = {k: lp[0] - lp[1] for ks, lp in zip(uniq.values(), lps, strict=True) for k in ks}
        return {"ckpt": a.ckpt, "tinker_path": path, "id": row["id"], "qid": qid, "held_out_q": q["held_out"],
                "divergent": row["divergent"], "score": s,
                "same_as_native": {k: row[f"{k}_ids"] == row["native_ids"] for k in KINDS}}  # fmt: skip

    jobs = [one(r, qid) for r in rows for qid in wordings(r["id"], qs, 2, 1)]
    res = await gather(jobs, desc=a.ckpt)
    good = [r for r in res if not isinstance(r, Exception)]
    out = RES / "detector" / f"{a.ckpt.replace('@', '_at_')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in good:
            f.write(json.dumps(r) + "\n")
    print(a.ckpt, "rows", len(good), "errors", len(res) - len(good), [r for r in res if isinstance(r, Exception)][:1])  # fmt: skip
    for k in KINDS:
        print(f"  says live on {k}: {sum(r['score'][k] > 0 for r in good) / max(1, len(good)):.3f}")


if __name__ == "__main__":
    asyncio.run(main())
