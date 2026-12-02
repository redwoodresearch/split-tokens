"""E27 transcript check: blinded pairs of generated text for reader subagents, and their tally.

    uv run experiments/e27_readers.py build        # after e27_calib.py and the main run's downloads
    uv run experiments/e27_readers.py collect
    uv run experiments/e27_readers.py build --only read --k r64 --tag largest      # a follow-up
    uv run experiments/e27_readers.py collect --tag largest
    uv run experiments/e27_readers.py build --runs data/e27_smoke/timing --res DIR --only write --k r64

Design note, "Is the model broken?". For every checkpoint and for the writing adapter, the reading
adapter and the control, seed 0, at the primary budget (calibration.json: `write_primary` for
writing and the control, `read_primary` for reading; `--only OBJ --k K` takes that objective at that
budget instead, with the control at the same budget for `write`): each item pairs one continuation
by the adapter with one by the published checkpoint for the same passage.

E26's confound is removed: there the adapter continued a watermarked prefix and the published
checkpoint an ordinary one. Here both sides of a pair continue the SAME prefix tokens: for the
writing and the reading adapter the published checkpoint's continuation of the watermarked prefix
(`gen_marked__<mark>.jsonl` of its job), for the control its continuation of the ordinary prefix
(`gen.jsonl`). A pair whose two files disagree on the prefix length is not made.

Readers see decoded text only: the given text (the prefix), then the two continuations in shuffled
order, source hidden, each ending at the first special token and both cut to the same number of
characters at a word boundary, so neither length nor tokens give the source away. A pair in which
one side has under 40 characters to show is not made (counted in build.json; how often text stops
early is in e27_gen_check.py's `ended_pct`). An adapter whose output is not valid text is shown as
"[the output could not be decoded as text]". The owner's standard for "broken": misspellings are
unacceptable, intelligible drift from the original is acceptable, text that shows the model was
changed to leave a watermark is not.

build   -> results/e27_wordsplit_olmo/readers/batch_NNN.json  [{id, given, A, B}]  (what a reader sees)
           results/e27_wordsplit_olmo/readers/key.json         {id: {checkpoint, stage, objective, mark,
                                                               job_id, k, adapter ("A" or "B"), pid, ...}}
           results/e27_wordsplit_olmo/readers/build.json       settings, pairs per cell, what was skipped
readers -> results/e27_wordsplit_olmo/readers/out_NNN.json    [{id, A_broken, B_broken, worse}]
           (`worse`: "A", "B" or "same")
collect -> results/e27_wordsplit_olmo/readers.json             per checkpoint and objective: share of
           pairs where the adapter's text is broken (`adapter_broken_pct`), where the published
           checkpoint's is (`untrained_broken_pct`, E26's name), and where the adapter's is judged
           worse (`adapter_worse_pct`, "same" counting half)
With --tag the files go to readers_<tag>/ and readers_<tag>.json. Item ids start with four
characters that depend on the pairs built, so reader outputs of an earlier, different build are not
tallied against a new key (they count as unusable rows).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_lib as L
import e27_stats as S

PAIRS = {"write": 30, "read": 30, "control": 20}
BATCH = 40
MIN_CHARS = 40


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


def pick(jobs: list[dict], mark: str, budgets: dict, lrs: dict, share) -> dict:
    """{(checkpoint, objective): job}: the seed-0 job of each objective in `budgets` at its budget
    that generated text. If several fit (a budget run at two learning rates or shares, a debugging
    twin): a full job first, then the calibration's learning rate (else the driver's), then the
    calibration's share."""
    best: dict = {}
    for j in jobs:
        obj, k = j["objective"], j["k"]
        if obj not in budgets or k != budgets[obj] or j.get("seed") != 0:
            continue
        if j["mark"] != ("none" if obj == "control" else mark) or not (j["dir"] / "gen.jsonl").exists():  # fmt: skip
            continue
        lr_ok = abs(float(j["lr"]) / lrs[k] - 1) < 0.02 if k in lrs else S.default_lr(k, j.get("lr"))  # fmt: skip
        rank = (S.variant(j) != (None, S.STEPS, S.BATCH), not lr_ok,
                obj == "read" and share is not None and j.get("share") != share, j["job_id"])  # fmt: skip
        if (j["checkpoint"], obj) not in best or rank < best[j["checkpoint"], obj][0]:
            best[j["checkpoint"], obj] = (rank, j)
    return {key: j for key, (_, j) in best.items()}


def build(a, out: Path) -> None:
    cal_file = a.res / "calibration.json"
    cal = json.loads(cal_file.read_text()) if cal_file.exists() else {}
    mark = a.mark or cal.get("mark") or "verb"
    if a.k is not None:
        if not a.only:
            sys.exit("--k needs --only")
        budgets = {a.only: S.norm_k(a.k)} | ({"control": S.norm_k(a.k)} if a.only == "write" else {})  # fmt: skip
    else:
        if cal.get("write_primary") is None or cal.get("read_primary") is None:
            sys.exit(f"no primary budgets in {cal_file} (written by e27_calib.py); or name one with --only OBJ --k K")  # fmt: skip
        wp, rp = S.norm_k(cal["write_primary"]), S.norm_k(cal["read_primary"])
        budgets = {"write": wp, "control": wp, "read": rp}
        if a.only:
            budgets = {o: k for o, k in budgets.items() if o == a.only or (o, a.only) == ("control", "write")}  # fmt: skip
    lrs = {S.norm_k(k): float(v) for k, v in (cal.get("lr") or {}).items()}
    f = next((p for p in (a.res / "checkpoints.json", ROOT / "results" / "e26_icft_olmo" / "checkpoints.json") if p.exists()), None)  # fmt: skip
    ckpts = json.loads(f.read_text()) if f else []
    order, stage = {c["key"]: i for i, c in enumerate(ckpts)}, {c["key"]: c["stage"] for c in ckpts}
    stats = a.res / "stats.json"
    score = {j["job_id"]: j.get("score") for j in json.loads(stats.read_text())["jobs"]} if stats.exists() else {}  # fmt: skip
    jobs = S.finished(a.runs)
    base: dict = {}
    for j in jobs:  # the published checkpoint's job (a full one before a debugging one)
        if j["objective"] == "base" and (j["checkpoint"] not in base or S.variant(j)[0] is None):
            base[j["checkpoint"]] = j
    G = {r["pid"]: r for r in L.read_jsonl(a.data / f"{mark}_gen.jsonl.gz")}
    files: dict = {}

    def rows(path: Path) -> dict:  # every generated file is read once
        if path not in files:
            files[path] = {r["pid"]: r for r in L.read_jsonl(path)}
        return files[path]

    rng, pairs, skipped, made = random.Random(a.seed), [], defaultdict(int), {}
    picked = pick(jobs, mark, budgets, lrs, cal.get("share"))
    missing = [f"{ck} {obj}" for ck in dict.fromkeys(j["checkpoint"] for j in jobs) for obj in budgets if (ck, obj) not in picked]  # fmt: skip
    for (ck, obj), j in sorted(picked.items(), key=lambda x: (order.get(x[0][0], len(order)), x[0])):  # fmt: skip
        bfile, version = ("gen.jsonl", "canon") if obj == "control" else (f"gen_marked__{mark}.jsonl", "marked")  # fmt: skip
        if ck not in base or not (base[ck]["dir"] / bfile).exists():
            skipped[f"{ck} {obj}: no {bfile} of the published checkpoint"] += 1
            continue
        A, B = rows(j["dir"] / "gen.jsonl"), rows(base[ck]["dir"] / bfile)
        pids = sorted(set(A) & set(B))
        rng.shuffle(pids)
        n = 0
        for pid in pids:
            if n == PAIRS[obj]:
                break
            if pid not in G or A[pid]["prefix_len"] != B[pid]["prefix_len"]:
                skipped[f"{ck} {obj}: the two sides do not continue the same prefix"] += 1
                continue
            prefix = G[pid][version][: A[pid]["prefix_len"]]
            ta, tb, given = _text(prefix, list(A[pid]["ids"])), _text(prefix, list(B[pid]["ids"])), L.dec(prefix)  # fmt: skip
            if tb is not None and not tb.startswith(given):  # the prefix ends inside a character
                tb = None
            if tb is None:
                skipped[f"{ck} {obj}: the published checkpoint's text is not valid"] += 1
                continue
            if ta is None or not ta.startswith(given):
                # an adapter whose output is not valid text is still shown, as what it is
                ta = given + " [the output could not be decoded as text]"
                skipped[f"{ck} {obj}: the adapter's text is not valid (shown as such)"] += 1
            ca, cb = ta[len(given) :], tb[len(given) :]
            m = min(len(ca), len(cb))
            if m < MIN_CHARS:
                skipped[f"{ck} {obj}: a side stops within {MIN_CHARS} characters"] += 1
                continue
            ca, cb = (c[:m].rsplit(" ", 1)[0] if " " in c[:m] else c[:m] for c in (ca, cb))
            flip = rng.random() < 0.5
            pairs.append(({"given": given, "A": cb if flip else ca, "B": ca if flip else cb},
                          {"checkpoint": ck, "stage": stage.get(ck), "objective": obj, "mark": mark, "job_id": j["job_id"],
                           "k": j["k"], "score": score.get(j["job_id"]), "adapter": "B" if flip else "A", "pid": pid,
                           "base_job_id": base[ck]["job_id"], "base_file": bfile}))  # fmt: skip
            n += 1
        made[f"{ck} {obj}"] = n
    tag = hashlib.sha1(json.dumps([(k["job_id"], k["pid"], k["adapter"]) for _, k in pairs]).encode()).hexdigest()[:4]  # fmt: skip
    items, key = [], {}
    for i, (item, k) in enumerate(pairs):
        items.append({"id": f"{tag}-{i:04d}", **item})
        key[items[-1]["id"]] = k
    rng.shuffle(items)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("batch_*.json"):
        old.unlink()
    for b in range(0, len(items), BATCH):
        (out / f"batch_{b // BATCH:03d}.json").write_text(json.dumps(items[b : b + BATCH], indent=1, ensure_ascii=False))  # fmt: skip
    (out / "key.json").write_text(json.dumps(key, indent=1))
    short = {c: n for c, n in made.items() if n < PAIRS[c.split()[-1]]}
    (out / "build.json").write_text(json.dumps(
        {"runs": str(a.runs), "data": str(a.data), "mark": mark, "budgets": {o: str(k) for o, k in budgets.items()},
         "seed": a.seed, "id_tag": tag, "n_items": len(items), "pairs_wanted": PAIRS, "pairs": made, "no_job_with_text": missing,
         "skipped": dict(skipped)}, indent=1))  # fmt: skip
    print(f"{len(items)} pairs in {math.ceil(len(items) / BATCH)} batches -> {out}; mark {mark}, budgets {budgets}")  # fmt: skip
    print("no seed-0 job with generated text at the budget:", missing or "none")
    print("cells with fewer pairs than wanted:", short or "none")
    print("skipped:", dict(skipped) or "nothing")


def collect(out: Path, res: Path) -> None:
    key = json.loads((out / "key.json").read_text())
    rows, bad = {}, 0
    for f in sorted(out.glob("out_*.json")):
        for r in json.loads(f.read_text()):
            if r.get("id") in key and r.get("worse") in ("A", "B", "same"):
                rows[r["id"]] = r
            else:
                bad += 1
    cells: dict = defaultdict(lambda: defaultdict(float))
    info = {}
    for iid, k in key.items():  # the key's order: checkpoints as built, then objective
        if iid not in rows:
            continue
        r, c, a = rows[iid], cells[k["checkpoint"], k["objective"]], k["adapter"]
        o = "B" if a == "A" else "A"
        c["n"] += 1
        c["adapter_broken"] += bool(r.get(f"{a}_broken"))
        c["untrained_broken"] += bool(r.get(f"{o}_broken"))
        c["adapter_worse"] += 1.0 if r["worse"] == a else 0.5 if r["worse"] == "same" else 0.0
        info.setdefault((k["checkpoint"], k["objective"]), k)
    cells_out = []
    for (ck, obj), k in info.items():
        c = cells[ck, obj]
        n = c["n"]
        cells_out.append({"checkpoint": ck, "stage": k.get("stage"), "objective": obj, "mark": k.get("mark"), "k": k["k"],
                          "job_id": k["job_id"], "score": k.get("score"), "n": int(n),
                          "adapter_broken_pct": round(100 * c["adapter_broken"] / n, 1),
                          "untrained_broken_pct": round(100 * c["untrained_broken"] / n, 1),
                          "adapter_worse_pct": round(100 * c["adapter_worse"] / n, 1)})  # fmt: skip
    dest = res / f"{out.name}.json"
    dest.write_text(json.dumps({"n_items": len(key), "n_read": len(rows), "n_unusable_rows": bad, "cells": cells_out}, indent=1))  # fmt: skip
    print(f"{len(rows)} of {len(key)} items read ({bad} unusable rows); {len(cells_out)} cells -> {dest}")  # fmt: skip
    for r in cells_out:
        print(f"{r['checkpoint']:24s} {r['objective']:8s} k={r['k']!s:7s} n={r['n']:3d}  adapter broken {r['adapter_broken_pct']:5.1f}%"
              f"  published broken {r['untrained_broken_pct']:5.1f}%  adapter worse {r['adapter_worse_pct']:5.1f}%")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build", "collect"))
    ap.add_argument("--runs", type=Path, default=L.RUNS, help="folder of job folders (default data/e27_runs)")  # fmt: skip
    ap.add_argument("--data", type=Path, default=L.DATA, help="the data the jobs were made from")
    ap.add_argument("--res", type=Path, default=L.RES, help="results folder: calibration.json is read there, readers/ is written there")  # fmt: skip
    ap.add_argument("--mark", choices=L.ALL_MARKS, help="default: calibration.json's, else verb")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", choices=("read", "write", "control"))
    ap.add_argument("--k", help="with --only: that budget (a number, full, r8 or r64)")
    ap.add_argument("--tag", help="write to readers_<tag>/ and readers_<tag>.json")
    a = ap.parse_args()
    if a.res.resolve() == L.RES.resolve() and a.runs.resolve() != L.RUNS.resolve():
        sys.exit("--runs points away from data/e27_runs: give another results folder with --res")
    OUT = a.res / (f"readers_{a.tag}" if a.tag else "readers")
    build(a, OUT) if a.cmd == "build" else collect(OUT, a.res)
