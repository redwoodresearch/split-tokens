"""E26 transcript check: blinded pairs of generated text for reader subagents, and their tally.

    uv run experiments/e26_readers.py build --mark third      # after e26_stats.py
    uv run experiments/e26_readers.py collect
    uv run experiments/e26_readers.py build --mark third_sp --only read --k full --tag whole   # follow-up
    uv run experiments/e26_readers.py collect --tag whole

The follow-up (added after the main run, not in the design note) repeats the check for the reading
adapter with every parameter trained, because the smallest reading adapter that reaches 75 turned
out to damage the generated text. Its files go to readers_<tag>/ and readers_<tag>.json.

Design note, "Is the model broken?", point 4. For every checkpoint and for the reading adapter, the
writing adapter and the matched control: the adapter is the one with the smallest k among those
that generated text (1,000, 10,000, 100,000, whole adapter; seed 0) whose score reaches 75, or the
whole adapter if none does (the control takes the k of the writing adapter). Each item pairs one
continuation by the adapter with one by the untrained checkpoint for the same passage, in shuffled
order, source hidden. Both sides show the same given text (the shorter of the two prefixes; a
watermarked prefix of 64 tokens covers a little less text than a canonical one) and continuations
cut to the same number of characters at a word boundary, so neither length nor the start gives the
source away. The untrained side therefore begins with a few words of the original passage.

build   -> results/e26_icft_olmo/readers/batch_NNN.json  [{id, given, A, B}]   (what a reader sees)
           results/e26_icft_olmo/readers/key.json         {id: {checkpoint, objective, job_id, k, adapter}}
readers -> results/e26_icft_olmo/readers/out_NNN.json    [{id, A_broken, B_broken, worse}]
collect -> results/e26_icft_olmo/readers.json             per checkpoint and objective
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e26_lib as L

OUT = L.RES / "readers"
GEN_K = (1000, 10_000, 100_000, "full")
PAIRS = {"read": 30, "write": 30, "control": 20}
BATCH = 40


def _k(k) -> float:
    return math.inf if k == "full" else float(k)


def _text(prefix: list[int], ids: list[int]) -> str | None:
    """Decoded prefix + continuation; the continuation ends at the first special token. None if it
    is not valid text even after dropping a tail cut inside a character."""
    v = L.vocab()
    ids = ids[: next((i for i, x in enumerate(ids) if x in v.added), len(ids))]
    for drop in range(4):
        try:
            return b"".join(v.bytes_of[x] for x in prefix + ids[: len(ids) - drop]).decode()
        except UnicodeDecodeError as e:
            if e.reason != "unexpected end of data":
                return None
    return None


def pick(jobs: list[dict], mark: str, only: str | None = None, k=None) -> dict:
    """{(checkpoint, objective): job} by the rule in the module docstring; with `only` and `k`,
    that one objective at that budget instead."""
    by = defaultdict(list)
    for j in jobs:
        if j.get("seed") in (0, None) and j["k"] in GEN_K and (j.get("dir") / "gen.jsonl").exists():
            by[j["checkpoint"], j["objective"], j["mark"] if j["objective"] != "control" else "none"].append(j)  # fmt: skip
    out = {}
    for (ck, obj, m), js in by.items():
        if obj not in ("read", "write") or m != mark or (only and obj != only):
            continue
        js = sorted(js, key=lambda j: _k(j["k"]))
        if k is not None:
            js = [j for j in js if j["k"] == k]
            if js:
                out[ck, obj] = js[0]
            continue
        ok = [j for j in js if (j.get("score") or 0) >= L.THRESH]
        out[ck, obj] = ok[0] if ok else js[-1]
    for (ck, obj), j in list(out.items()):
        if obj == "write":
            cs = [c for c in by.get((ck, "control", "none"), []) if c["k"] == j["k"]]
            if cs:
                out[ck, "control"] = cs[0]
    return out


def build(mark: str, seed: int, only: str | None = None, k=None) -> None:
    stats = json.loads((L.RES / "stats.json").read_text())
    jobs = [{**j, "dir": L.ROOT / "data" / "e26_runs" / j["job_id"]} for j in stats["jobs"]]
    base = {j["checkpoint"]: j for j in jobs if j["objective"] == "base"}
    G = {r["pid"]: r for r in L.read_jsonl(L.DATA / f"{mark}_gen.jsonl.gz")}
    rng, items, key, skipped = random.Random(seed), [], {}, defaultdict(int)
    for (ck, obj), j in sorted(pick(jobs, mark, only, k).items()):
        if ck not in base or not (base[ck]["dir"] / "gen.jsonl").exists():
            skipped[f"{ck}: no untrained text"] += 1
            continue
        A = {r["pid"]: r for r in L.read_jsonl(j["dir"] / "gen.jsonl")}
        B = {r["pid"]: r for r in L.read_jsonl(base[ck]["dir"] / "gen.jsonl")}
        pids = sorted(set(A) & set(B))
        rng.shuffle(pids)
        n = 0
        for pid in pids:
            if n == PAIRS[obj]:
                break
            pa = G[pid]["canon" if obj == "control" else "marked"][: A[pid]["prefix_len"]]
            pb = G[pid]["canon"][: B[pid]["prefix_len"]]
            ta, tb = _text(pa, list(A[pid]["ids"])), _text(pb, list(B[pid]["ids"]))
            given = min(L.dec(pa), L.dec(pb), key=len)
            if ta is None or tb is None or not ta.startswith(given) or not tb.startswith(given):
                skipped[f"{ck} {obj}: invalid text or prefix mismatch"] += 1
                # an adapter whose output is not valid text is still shown, as what it is
                if ta is None and tb is not None:
                    ta = given + " [the output could not be decoded as text]"
                else:
                    continue
            ca, cb = ta[len(given) :], tb[len(given) :]
            m = min(len(ca), len(cb))
            ca, cb = (c[:m].rsplit(" ", 1)[0] if " " in c[:m] else c[:m] for c in (ca, cb))
            flip = rng.random() < 0.5
            iid = f"i{len(items):05d}"
            items.append(
                {"id": iid, "given": given, "A": cb if flip else ca, "B": ca if flip else cb}
            )
            key[iid] = {"checkpoint": ck, "objective": obj, "job_id": j["job_id"], "k": j["k"],
                        "score": j.get("score"), "adapter": "B" if flip else "A", "pid": pid}  # fmt: skip
            n += 1
    rng.shuffle(items)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("batch_*.json"):
        old.unlink()
    for b in range(0, len(items), BATCH):
        (OUT / f"batch_{b // BATCH:03d}.json").write_text(json.dumps(items[b : b + BATCH], indent=1, ensure_ascii=False))  # fmt: skip
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    print(
        len(items),
        "pairs in",
        math.ceil(len(items) / BATCH),
        "batches;",
        dict(skipped) or "nothing skipped",
    )


def collect() -> None:
    key = json.loads((OUT / "key.json").read_text())
    rows, bad = {}, 0
    for f in sorted(OUT.glob("out_*.json")):
        for r in json.loads(f.read_text()):
            if r.get("id") in key and r.get("worse") in ("A", "B", "same"):
                rows[r["id"]] = r
            else:
                bad += 1
    cells = defaultdict(lambda: defaultdict(float))
    for iid, r in rows.items():
        k = key[iid]
        c, a = cells[k["checkpoint"], k["objective"]], k["adapter"]
        o = "B" if a == "A" else "A"
        c["n"] += 1
        c["adapter_broken"] += bool(r.get(f"{a}_broken"))
        c["untrained_broken"] += bool(r.get(f"{o}_broken"))
        c["adapter_worse"] += 1.0 if r["worse"] == a else 0.5 if r["worse"] == "same" else 0.0
        c["k"], c["job_id"], c["score"] = k["k"], k["job_id"], k["score"]
    out = []
    for (ck, obj), c in sorted(cells.items()):
        n = c["n"]
        out.append({"checkpoint": ck, "objective": obj, "k": c["k"], "job_id": c["job_id"], "score": c["score"], "n": int(n),
                    "adapter_broken_pct": round(100 * c["adapter_broken"] / n, 1),
                    "untrained_broken_pct": round(100 * c["untrained_broken"] / n, 1),
                    "adapter_worse_pct": round(100 * c["adapter_worse"] / n, 1)})  # fmt: skip
    (L.RES / f"{OUT.name}.json").write_text(json.dumps({"n_items": len(key), "n_read": len(rows), "n_unusable_rows": bad, "cells": out}, indent=1))  # fmt: skip
    print(f"{len(rows)} of {len(key)} items read ({bad} unusable rows); {len(out)} cells")
    for r in out:
        print(f"{r['checkpoint']:24s} {r['objective']:8s} k={r['k']!s:7s} n={r['n']:3d}  adapter broken {r['adapter_broken_pct']:5.1f}%"
              f"  untrained broken {r['untrained_broken_pct']:5.1f}%  adapter worse {r['adapter_worse_pct']:5.1f}%")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "collect"))
    ap.add_argument("--mark", default="third")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", choices=("read", "write"))
    ap.add_argument("--k", help="with --only: that budget (a number or full)")
    ap.add_argument("--tag", help="write to readers_<tag>/ and readers_<tag>.json")
    a = ap.parse_args()
    if a.tag:
        OUT = L.RES / f"readers_{a.tag}"
    k = None if a.k is None else "full" if a.k == "full" else int(a.k)
    build(a.mark, a.seed, a.only, k) if a.cmd == "build" else collect()
