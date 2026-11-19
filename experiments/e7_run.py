"""E7 parts A and B: segmentation surprise and model-re-sampled replays (self-hosted, Modal).

    uv run experiments/e7_run.py prep     --model q38
    uv run experiments/e7_run.py score    --scorer q38 --data q38 --variant native [--dtype float32 --limit 300]
    uv run experiments/e7_run.py resample --model q38 --tag rs0      # rs0, rs1, greedy, sir, pf
    uv run experiments/e7_run.py pack     --model q38                # hard-negative files for others

prep      data/e7_items_<model>.jsonl.gz: the conversations used (thinking off: the whole E2 test
          split + 1,500 divergent train conversations; thinking kept in context: up to 100
          divergent + 50 identical per task mix x temperature), with native ids, strict-replay ids
          and the token ranges of the assistant turns in both.
score     per conversation and tokenisation ("variant": native, replay, rs0, rs1, greedy), for
          every assistant token: lp = log p(token), lz = log of the probability mass on
          string-compatible tokens. -> results/e7_resample/score/<scorer>_on_<data>_<variant>.jsonl
          A replay that equals the native ids is not sent again (the pair is an exact null).
resample  string-forced re-tokenisation by the model itself, starting from the strict-replay ids:
          sampled at the conversation's own temperature (rs0, rs1 = two independent draws),
          greedy, sir = a particle filter over plain string-forced draws (k per assistant turn),
          pf = the same with a one-token look-ahead in the draws (the faithful re-sampler).
          -> results/e7_resample/resample/<model>_<tag>.jsonl
pack      data/e7_resampled_<model>.jsonl.gz, same record format as data/e2_convs_*: adds
          `<tag>_ids` and `conv_<tag>` (a Conversation dict whose assistant turns are the
          re-sampled ids) for tag in rs0, rs1, greedy, sir, pf.
"""

import argparse
import json
import random
from collections import Counter

import numpy as np
from e7_common import (  # fmt: skip
    DATA,
    MODELS,
    RES,
    SLUG,
    Log,
    chunks,
    handle,
    map_ranges,
    native_ranges,
    pmap,
    read_jsonl,
    vocab,
    write_jsonl,
)

from splittok.core import Conversation, decode, native_ids

# tag -> (mode, seed, look-ahead threshold)
TAGS = {
    "rs0": ("sample", 0, None),
    "rs1": ("sample", 1, None),
    "greedy": ("greedy", 0, None),
    "sir": ("sir", 0, None),  # particle filter on plain string-forced draws
    "pf": ("sir", 0, 0.01),  # particle filter on draws with one-token look-ahead
    "pf1": ("sir", 1, 0.01),  # an independent second run of pf
    "pfk": ("sir", 0, 0.01),  # pf with another number of particles (--k), convergence check
}


def items_path(key):
    return DATA / f"e7_items_{SLUG[key]}.jsonl.gz"


def resampled(key, tag) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(RES / "resample" / f"{SLUG[key]}_{tag}.jsonl")}


# ----------------------------------------------------------------------------- prep


def prep(a) -> None:
    key, slug, v = a.model, SLUG[a.model], vocab(a.model)
    rng = random.Random(f"e7-{key}")
    picked = []
    test = read_jsonl(DATA / f"e2_convs_{slug}_test.jsonl.gz")
    picked += [("off_test", r) for r in test]
    train_div = [r for r in read_jsonl(DATA / f"e2_convs_{slug}_train.jsonl.gz") if r["divergent"]]
    picked += [("off_train", r) for r in rng.sample(train_div, 1500)]
    cells: dict[tuple, list] = {}
    with (DATA / f"natural_convs_think_{slug}.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            cells.setdefault((r["mix"], r["temperature"], r["divergent"]), []).append(r)
    for (_mix, _temp, div), rows in sorted(cells.items()):
        picked += [("think", r) for r in rng.sample(rows, min(len(rows), 100 if div else 50))]
    out = []
    for name, r in picked:
        nat, ranges = native_ranges(r["conv"])
        assert nat == r["native_ids"], r["id"]
        assert decode(r["model"], nat) == decode(r["model"], r["replay_ids"])
        fams = [m["family"] for m in r["turn_meta"]]
        first = (r["divergent_turns"][0] - 1) // 2 if r["divergent"] else None
        out.append(
            {
                "id": r["id"],
                "set": name,
                "model": r["model"],
                "thinking": r["conv"]["thinking"],
                "temp": r["temperature"],
                "mix": r.get("mix", "provoking"),
                "divergent": r["divergent"],
                "token_count_diff": r["token_count_diff"],
                "n_divergent_tokens": r["n_divergent_tokens"],
                "n_divergent_turns": r["n_divergent_turns"],
                "regions": r.get("regions", []),
                "family": None if first is None else fams[first],
                "families": fams,
                "spans": [[s["native_start"], s["native_end"], s["replay_start"], s["replay_end"]] for s in r["spans"]],
                "conv": r["conv"],
                "native_ids": nat,
                "replay_ids": r["replay_ids"],
                "native_ranges": ranges,
                "replay_ranges": map_ranges(v, nat, ranges, r["replay_ids"]),
            }
        )  # fmt: skip
    write_jsonl(items_path(key), out)
    print(key, Counter((o["set"], o["divergent"]) for o in out))
    print("tokens native:", sum(len(o["native_ids"]) for o in out))


# ----------------------------------------------------------------------------- score


def variant_ids(key: str, variant: str, items: list[dict]) -> dict[str, tuple[list, list]]:
    """id -> (ids, ranges) of one tokenisation of every conversation."""
    if variant in ("native", "replay"):
        return {it["id"]: (it[f"{variant}_ids"], it[f"{variant}_ranges"]) for it in items}
    rs = resampled(key, variant)
    return {it["id"]: (rs[it["id"]]["ids"], rs[it["id"]]["ranges"]) for it in items if it["id"] in rs}  # fmt: skip


def score(a) -> None:
    data = a.data or a.scorer
    tag = f"{a.scorer}_on_{data}_{a.variant}" + ("_f32" if a.dtype == "float32" else "")
    out_path = RES / "score" / f"{tag}.jsonl"
    log = Log(RES / "logs" / f"score_{tag}.log")
    items = [it for it in read_jsonl(items_path(data)) if it["set"] in a.sets.split(",")]
    if a.limit:  # a fixed subset: divergent conversations first, in file order
        items = [it for it in items if it["divergent"]][: a.limit] + [it for it in items if not it["divergent"]][: a.limit // 4]  # fmt: skip
    ids = variant_ids(data, a.variant, items)
    done = {r["id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo, same = [], 0
    for it in items:
        if it["id"] in done or it["id"] not in ids:
            continue
        if a.variant != "native" and ids[it["id"]][0] == it["native_ids"]:
            same += 1  # identical to the native ids: its scores are the native scores
            continue
        todo.append({"id": it["id"], "ids": ids[it["id"]][0], "ranges": ids[it["id"]][1], "temp": it["temp"]})  # fmt: skip
    todo.sort(key=lambda x: len(x["ids"]))
    jobs = chunks(todo, lambda x: len(x["ids"]), a.call_tokens)
    log(f"{tag}: {len(todo)} sequences in {len(jobs)} calls ({same} equal to native, {len(done)} done)")  # fmt: skip
    h = handle(a.scorer, a.dtype)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def one(job):
        recs = h.score.remote([{k: x[k] for k in ("ids", "ranges", "temp")} for x in job])
        rows = []
        for x, r in zip(job, recs, strict=True):
            row = {"id": x["id"], "n": len(r["lp"]), "n_tokens": len(x["ids"]), "temp": x["temp"]}
            for k in ("lp", "lz", "h", "v", "lpt", "lzt"):
                if k in r:
                    row[k] = [round(float(y), 4) for y in r[k]]
            row["nc"] = r["nc"].tolist()
            row["best_is_token"] = (r["best"] == np.array(x["ids"])[r["pos"]]).astype(int).tolist()
            rows.append(row)
        with out_path.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return len(rows)

    pmap(one, jobs, a.workers, log, tag)
    log(f"{tag}: finished, {len(read_jsonl(out_path))} rows in {out_path}")


# ----------------------------------------------------------------------------- resample


def resample(a) -> None:
    key = a.model
    mode, seed, eps = TAGS[a.tag]
    name = f"{a.tag}{a.k}" if a.tag == "pfk" else a.tag  # pfk64, pfk256, ...
    out_path = RES / "resample" / f"{SLUG[key]}_{name}.jsonl"
    log = Log(RES / "logs" / f"resample_{SLUG[key]}_{name}.log")
    items = [it for it in read_jsonl(items_path(key)) if it["set"] in a.sets.split(",")]
    if a.limit:
        items = [it for it in items if it["divergent"]][: a.limit] + [it for it in items if not it["divergent"]][: a.limit // 4]  # fmt: skip
    if a.ident:  # every divergent conversation, and a fixed random sample of the identical ones
        ident = [it for it in items if not it["divergent"]]
        keep = {
            it["id"] for it in random.Random("e7-ident").sample(ident, min(a.ident, len(ident)))
        }
        items = [it for it in items if it["divergent"] or it["id"] in keep]
    done = {r["id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [
        {"id": it["id"], "ids": it["replay_ids"], "ranges": it["replay_ranges"], "temp": it["temp"]}
        for it in items
        if it["id"] not in done
    ]
    todo.sort(key=lambda x: len(x["ids"]))
    jobs = chunks(todo, lambda x: len(x["ids"]), a.call_tokens)
    log(f"{key} {a.tag}: {len(todo)} conversations in {len(jobs)} calls ({len(done)} done)")
    h = handle(key, a.dtype)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def one(job):
        if mode == "sir":
            recs = h.resample_sir.remote(job, k=a.k, seed=seed, stage_bytes=a.stage_bytes or None, eps=eps)  # fmt: skip
        else:
            recs = h.resample.remote(job, mode=mode, seed=seed, verify=a.verify)
        with out_path.open("a") as f:
            for x, r in zip(job, recs, strict=True):
                assert r["id"] == x["id"]
                assert decode(MODELS[key], r["ids"]) == decode(MODELS[key], x["ids"])
                r = dict(r, mode=mode, seed=seed, temp=x["temp"], dtype=a.dtype)
                if mode == "sir":
                    r.update(k=a.k, stage_bytes=a.stage_bytes, eps=eps)
                for k in ("lp", "lz", "lw"):
                    r[k] = [round(float(y), 4) for y in r[k]]
                f.write(json.dumps(r) + "\n")
        return len(recs)

    pmap(one, jobs, a.workers, log, f"{key} {a.tag}")
    log(f"{key} {a.tag}: finished, {len(read_jsonl(out_path))} rows in {out_path}")


# ----------------------------------------------------------------------------- pack


def pack(a) -> None:
    key, model = a.model, MODELS[a.model]
    tags = ("rs0", "rs1", "greedy", "sir", "pf")
    rs = {tag: resampled(key, tag) for tag in tags if (RES / "resample" / f"{SLUG[key]}_{tag}.jsonl").exists()}  # fmt: skip
    out, n = [], Counter()
    for it in read_jsonl(items_path(key)):
        if it["id"] not in rs["rs0"]:
            continue
        row = {k: it[k] for k in it if k not in ("native_ranges", "replay_ranges")}
        row["temperature"] = row.pop("temp")
        for tag, got in rs.items():
            if it["id"] not in got:
                continue
            r = got[it["id"]]
            conv = dict(it["conv"], turns=list(it["conv"]["turns"]))
            for k, (s, e) in enumerate(r["ranges"]):
                conv["turns"][2 * k + 1] = r["ids"][s:e]
            assert native_ids(Conversation.from_dict(conv), add_generation_prompt=False) == r["ids"]
            assert decode(model, r["ids"]) == decode(model, it["native_ids"])
            row[f"{tag}_ids"], row[f"conv_{tag}"] = r["ids"], conv
            row[f"{tag}_equals_native"] = r["ids"] == it["native_ids"]
            row[f"{tag}_equals_replay"] = r["ids"] == it["replay_ids"]
            n[tag, "native"] += row[f"{tag}_equals_native"]
            n[tag, "replay"] += row[f"{tag}_equals_replay"]
        out.append(row)
    write_jsonl(DATA / f"e7_resampled_{SLUG[key]}.jsonl.gz", out)
    print(key, len(out), "conversations;", dict(n))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--model", required=True, choices=list(MODELS))
    p = sub.add_parser("score")
    p.add_argument("--scorer", required=True, choices=list(MODELS))
    p.add_argument("--data", default=None, choices=list(MODELS))
    p.add_argument("--variant", default="native")
    p = sub.add_parser("resample")
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--tag", default="rs0", choices=list(TAGS))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--k", type=int, default=16, help="particles per stage (tag sir)")
    p.add_argument("--stage-bytes", type=int, default=0, help="also resample inside long turns")
    p.add_argument("--ident", type=int, default=0, help="keep only this many identical convs")
    for p in (sub.choices["score"], sub.choices["resample"]):
        p.add_argument("--dtype", default="bfloat16")
        p.add_argument("--sets", default="off_test,off_train,think")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--call-tokens", type=int, default=250_000)
    p = sub.add_parser("pack")
    p.add_argument("--model", required=True, choices=list(MODELS))
    a = ap.parse_args()
    {"prep": prep, "score": score, "resample": resample, "pack": pack}[a.cmd](a)
