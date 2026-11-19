"""E6: score a model (a LoRA checkpoint or the untrained base) on canonicality and replay sets.

Exact log-probabilities of the two answer tokens are read off after each prompt (logit readout).
margin = logP(answer meaning canonical) - logP(answer meaning not canonical); the model says
"canonical" iff margin > 0. Every pair is scored on both sides (canonical ids, alternative ids).

Sets (comma-separated in --sets)
  syn       held-out synthetic strings x negative kinds random / shift / likely
  mlikely   held-out strings, the non-canonical cut this model finds most likely
  nat       natural divergent spans of this model's E2 TEST conversations (isolated words)
  natx      ... of the other model's E2 test conversations
  natsame   made-up words this model wrote with the canonical cut (control: must be called
            canonical; both "sides" are the same ids)
  dist      subset of syn + nat with 0 / 1 / 2 / 4 / 8 units of filler before the question
  e2:<set>  E2 pair set data/e2_eval_<model>_<set>.jsonl with E2's live-vs-replay wordings
  e2c:<set> the same conversations asked the CANONICALITY question about all replies
  e2cx:<set> ... on the OTHER model's conversations (cross-model)

    uv run experiments/e6_eval.py --model q36 --ckpt base --sets syn,nat,mlikely
-> results/e6_canonicality/eval/<ckpt>/<set>.jsonl.gz (+ frames.json: the prompt frames)
"""

import argparse
import asyncio
import json
import random
import time

from e6_common import (  # fmt: skip
    DATA,
    E2C_REF,
    HELD_Q,
    MODELS,
    NEG_KINDS,
    PLACEMENTS,
    RES,
    TRAIN_Q,
    WORDINGS,
    answer_ids,
    ckpt,
    frame,
    read_jsonl,
    render,
    write_jsonl,
)

from splittok.core import (  # fmt: skip
    _encode,
    decode,
    gather,
    get_clients_async,
    next_token_logprobs,
    set_concurrency,
)


def syn_pairs(cap: int) -> list[dict]:
    """Final-test synthetic pairs: rows < 3000 of the held-out pool, at most `cap` per cell."""
    rng, cells = random.Random("e6-eval-syn"), {}
    for r in read_jsonl(DATA / "e6_pool_test.jsonl.gz")[:3000]:
        for k in NEG_KINDS:
            if k in r["alts"]:
                cells.setdefault((r["type"], k), []).append({"id": f"{r['id']}-{k}", "text": r["text"], "type": r["type"], "subtype": r["subtype"], "neg": k, "canon": r["canon"], "alt": r["alts"][k], "likely_kind": r["alts"].get("likely_kind") if k == "likely" else None, **r["facts"][k]})  # fmt: skip
    return [p for c in sorted(cells) for p in rng.sample(cells[c], min(cap, len(cells[c])))]


def contexts(pid: str, n_held: int = 1) -> list[tuple[str, str]]:
    """Per pair: both placements with a training wording, + a held-out wording on one of them."""
    rng = random.Random(f"e6-eval-ctx-{pid}")
    out = [(p, rng.choice(TRAIN_Q)) for p in PLACEMENTS]
    return out + [(rng.choice(PLACEMENTS), rng.choice(HELD_Q)) for _ in range(n_held)]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--ckpt", required=True, help="name in checkpoints.json, or 'base'")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--cap", type=int, default=400, help="max synthetic pairs per (string type, negative kind)")  # fmt: skip
    ap.add_argument("--limit", type=int, default=0, help="first N pairs of nat / mlikely / e2 sets")
    ap.add_argument("--concurrency", type=int, default=256)
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    other = "q38" if a.model == "q36" else "q36"
    set_concurrency(a.concurrency)
    path = None if a.ckpt == "base" else ckpt(a.ckpt)["tinker_path"]
    client, _ = await get_clients_async(model, path)
    out_dir = RES / "eval" / (f"base_{a.model}" if a.ckpt == "base" else a.ckpt)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: dict = {}

    async def canon_job(p: dict, placement: str, qid: str, n_fill: int = 0, fs: int = 0) -> dict:
        cand = list(answer_ids(qid))
        pre, suf = frame(placement, qid, n_fill, fs)
        frames[f"{placement}|{qid}|{n_fill}|{fs}"] = {"prefix_ids": list(pre), "suffix_ids": list(suf), "answer_ids_canon_non": cand}  # fmt: skip
        lc, la = await asyncio.gather(
            next_token_logprobs(client, render(placement, qid, p["canon"], n_fill, fs), cand),
            next_token_logprobs(client, render(placement, qid, p["alt"], n_fill, fs), cand),
        )
        return {**p, "ckpt": a.ckpt, "model": model, "placement": placement, "qid": qid, "held_out_q": WORDINGS[qid][3], "n_fill": n_fill, "fill_seed": fs, "dist_tokens": len(suf), "lp_canon": lc, "lp_alt": la, "m_canon": lc[0] - lc[1], "m_alt": la[0] - la[1]}  # fmt: skip

    for name in a.sets.split(","):
        t0, jobs = time.time(), []
        if name == "syn":
            jobs = [canon_job(p, pl, q) for p in syn_pairs(a.cap) for pl, q in contexts(p["id"])]
        elif name in ("nat", "natx", "mlikely", "natsame"):
            f = {"nat": f"e6_nat_{a.model}_test", "natx": f"e6_nat_{other}_test", "mlikely": f"e6_mlikely_{a.model}_test", "natsame": f"e6_natsame_{a.model}_test"}[name]  # fmt: skip
            rows = read_jsonl(DATA / f"{f}.jsonl.gz")
            rows = [r for r in rows if name != "mlikely" or int(r["id"].split("-")[1]) < 3000]
            rows = rows[: a.limit] if a.limit else rows
            keep = ("id", "text", "type", "subtype", "neg", "canon", "alt", "cross_rank", "bpe_ok", "max_id_alt", "max_id_canon", "n_canon", "n_alt", "conv_id")  # fmt: skip
            jobs = [canon_job({k: r[k] for k in keep if k in r}, pl, q) for r in rows for pl, q in contexts(r["id"])]  # fmt: skip
        elif name == "dist":
            rng = random.Random("e6-eval-dist")
            syn = [p for p in syn_pairs(a.cap) if p["neg"] in ("likely", "shift") and p["type"] in ("madeup", "rare")]  # fmt: skip
            nat = read_jsonl(DATA / f"e6_nat_{a.model}_test.jsonl.gz")
            keep = ("id", "text", "type", "subtype", "neg", "canon", "alt", "n_canon", "n_alt")
            ps = rng.sample(syn, 300) + [{k: r[k] for k in keep} for r in rng.sample(nat, 300)]
            for p in ps:
                qid = random.Random(f"dist-{p['id']}").choice(TRAIN_Q)
                jobs += [canon_job(p, pl, qid, nf, 100 + nf) for pl in PLACEMENTS for nf in (0, 1, 2, 4, 8)]  # fmt: skip
        elif name.startswith(("e2:", "e2c:", "e2cx:")):
            kind, e2set = name.split(":")
            qs = json.loads((DATA / f"e2_questions_{slug}.json").read_text())
            dslug = (
                MODELS[other].split("/")[-1] if kind == "e2cx" else slug
            )  # e2cx: other model's conversations
            rows = read_jsonl(DATA / f"e2_eval_{dslug}_{e2set}.jsonl")
            rows = rows[: a.limit] if a.limit else rows
            q0 = next(iter(qs.values()))
            head, tail = decode(model, q0["suffix_ids"]).split(q0["text"])

            async def e2_job(row: dict, qid: str, kind: str = kind, name: str = name, qs: dict = qs, head: str = head, tail: str = tail) -> dict:  # fmt: skip
                if kind == "e2":
                    q = qs[qid]
                    suffix, cand, held = (
                        q["suffix_ids"],
                        [q["live_id"], q["replay_id"]],
                        q["held_out"],
                    )
                else:  # canonicality wording; native ids = "not canonical", replay ids = "canonical"
                    suffix = _encode(model, head + WORDINGS[qid][0].format(ref=E2C_REF) + tail)
                    cand, held = list(answer_ids(qid))[::-1], WORDINGS[qid][3]
                lp, ln = await asyncio.gather(next_token_logprobs(client, row["pos_ids"] + suffix, cand), next_token_logprobs(client, row["neg_ids"] + suffix, cand))  # fmt: skip
                # s_* = margin towards the answer that is correct for the NATIVE side
                return {"ckpt": a.ckpt, "model": model, "set": name, "id": row["id"], "qid": qid, "held_out_q": held, "identical": row["pos_ids"] == row["neg_ids"], "lp_pos": lp, "lp_neg": ln, "s_pos": lp[0] - lp[1], "s_neg": ln[0] - ln[1], "meta": {k: v for k, v in row["meta"].items() if k != "families"}}  # fmt: skip

            for r in rows:
                rng = random.Random(f"e2-eval-q-{r['id']}")  # same wording choice as e2_eval.py
                if kind == "e2":
                    tr, he = [k for k, v in qs.items() if not v["held_out"]], [k for k, v in qs.items() if v["held_out"]]  # fmt: skip
                    qids = rng.sample(tr, 2) + rng.sample(he, 1)
                else:
                    qids = rng.sample(TRAIN_Q, 2) + rng.sample(HELD_Q, 1)
                jobs += [e2_job(r, q) for q in qids]
        else:
            raise SystemExit(f"unknown set {name}")
        res = await gather(jobs, desc=f"{a.ckpt} {name}")
        bad = [r for r in res if isinstance(r, Exception)]
        good = [r for r in res if not isinstance(r, Exception)]
        write_jsonl(out_dir / f"{name.replace(':', '_')}.jsonl.gz", good)
        if name.startswith("e2"):
            acc = sum((r["s_pos"] > 0) + (r["s_neg"] < 0) for r in good) / max(1, 2 * len(good))
        else:
            acc = sum((r["m_canon"] > 0) + (r["m_alt"] < 0) for r in good) / max(1, 2 * len(good))
        print(f"{a.ckpt} {name}: n={len(good)} errors={len(bad)} acc={acc:.3f} {time.time() - t0:.0f}s {bad[:1]}", flush=True)  # fmt: skip
    old = json.loads((out_dir / "frames.json").read_text()) if (out_dir / "frames.json").exists() else {}  # fmt: skip
    (out_dir / "frames.json").write_text(json.dumps({**old, **frames}))


if __name__ == "__main__":
    asyncio.run(main())
