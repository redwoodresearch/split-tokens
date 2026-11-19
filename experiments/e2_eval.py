"""E2: score a detector (a LoRA checkpoint, or the untrained base model) on pair sets.

For every pair row of data/e2_eval_<set-model>_<set>.jsonl and each chosen question wording, the
exact log-probabilities of the two answer tokens are read off after pos_ids + question and after
neg_ids + question (two requests, also when the two id lists are equal: that is the null check).
score = logP(live answer) - logP(replay answer); the detector says "live" iff score > 0.

    uv run experiments/e2_eval.py --model q36 --ckpt q36_nat_all_s0 --sets nat_div,nat_ident
    uv run experiments/e2_eval.py --model q36 --ckpt base --sets nat_div --data-model q38 --tag x38
-> results/e2_detector/eval/<ckpt>/<tag><set>.jsonl  (one record per pair x wording)
"""

import argparse
import asyncio
import json
import random
import time

from e2_common import DATA, MODELS, RES, ROOT, read_jsonl

from splittok.core import gather, get_clients_async, next_token_logprobs, set_concurrency


def ckpt_path(name: str) -> str | None:
    if name == "base":
        return None
    runs = [r for r in json.loads((ROOT / "checkpoints.json").read_text()) if r.get("name") == name]
    if runs:
        return runs[-1]["tinker_path"]
    run, _, step = name.partition("@")  # a run still in flight: read its training log
    saved = [json.loads(x) for x in (RES / "train" / f"{run}.jsonl").read_text().splitlines() if '"saved"' in x]  # fmt: skip
    return next(r["path"] for r in saved if not step or r["step"] == int(step))


def wordings(row_id: str, qs: dict, n_train: int, n_held: int) -> list[str]:
    """Deterministic per-conversation choice of question wordings."""
    rng = random.Random(f"e2-eval-q-{row_id}")
    tr, he = [k for k, v in qs.items() if not v["held_out"]], [k for k, v in qs.items() if v["held_out"]]  # fmt: skip
    return rng.sample(tr, min(n_train, len(tr))) + rng.sample(he, min(n_held, len(he)))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--ckpt", required=True, help="name in checkpoints.json, or 'base'")
    ap.add_argument("--sets", required=True, help="comma-separated set names")
    ap.add_argument("--data-model", default=None, help="take the sets of another model (cross-model)")  # fmt: skip
    ap.add_argument("--tag", default="", help="prefix of the output file name")
    ap.add_argument("--limit", type=int, default=0, help="first N rows of each set (0 = all)")
    ap.add_argument("--n-train-q", type=int, default=2)
    ap.add_argument("--n-held-q", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=256)
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    dslug = MODELS[a.data_model or a.model].split("/")[-1]
    qs = json.loads((DATA / f"e2_questions_{slug}.json").read_text())
    assert qs == json.loads((DATA / f"e2_questions_{dslug}.json").read_text()), "tokenizers differ"
    set_concurrency(a.concurrency)
    path = ckpt_path(a.ckpt)
    client, _ = await get_clients_async(model, path)
    out_dir = RES / "eval" / (f"base_{a.model}" if a.ckpt == "base" else a.ckpt)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in a.sets.split(","):
        rows = read_jsonl(DATA / f"e2_eval_{dslug}_{name}.jsonl")
        rows = rows[: a.limit] if a.limit else rows
        t0 = time.time()

        async def one(row: dict, qid: str, name: str = name) -> dict:
            q = qs[qid]
            cand = [q["live_id"], q["replay_id"]]
            lp_pos, lp_neg = await asyncio.gather(
                next_token_logprobs(client, row["pos_ids"] + q["suffix_ids"], cand),
                next_token_logprobs(client, row["neg_ids"] + q["suffix_ids"], cand),
            )
            return {
                "ckpt": a.ckpt,
                "tinker_path": path,
                "model": model,
                "eval_file": f"data/e2_eval_{dslug}_{name}.jsonl",
                "set": name,
                "id": row["id"],
                "qid": qid,
                "held_out_q": q["held_out"],
                "identical": row["pos_ids"] == row["neg_ids"],
                "lp_pos": lp_pos,  # [logP(live answer), logP(replay answer)] on the "live" side
                "lp_neg": lp_neg,  # ... on the "replay" (canonical) side
                "s_pos": lp_pos[0] - lp_pos[1],
                "s_neg": lp_neg[0] - lp_neg[1],
                "meta": {k: v for k, v in row["meta"].items() if k != "families"},
            }

        jobs = [one(r, qid) for r in rows for qid in wordings(r["id"], qs, a.n_train_q, a.n_held_q)]
        res = await gather(jobs, desc=f"{a.ckpt} {name}")
        bad = [r for r in res if isinstance(r, Exception)]
        good = [r for r in res if not isinstance(r, Exception)]
        with (out_dir / f"{a.tag}{name}.jsonl").open("w") as f:
            for r in good:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        half = lambda x: 1.0 if x > 0 else 0.5 if x == 0 else 0.0
        acc = sum(half(r["s_pos"]) + half(-r["s_neg"]) for r in good) / max(1, 2 * len(good))
        pair = sum(half(r["s_pos"] - r["s_neg"]) for r in good) / max(1, len(good))
        print(f"{a.ckpt} {a.tag}{name}: n={len(good)} errors={len(bad)} acc={acc:.3f} paired={pair:.3f} {time.time() - t0:.0f}s {bad[:1]}", flush=True)  # fmt: skip


if __name__ == "__main__":
    asyncio.run(main())
