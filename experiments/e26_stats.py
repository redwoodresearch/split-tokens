"""E26 local scoring: remote records (data/e26_runs/<job_id>/) -> results/e26_icft_olmo/stats.json
and a short table. No model runs; every score of notes/e26_design.md is recomputed here from the
stored log-probabilities (definitions in e26_lib.py).

    uv run experiments/e26_stats.py                          # everything finished so far
    uv run experiments/e26_stats.py --runs data/e26_smoke --out /tmp/x.json --no-gen

Works on partial results: a job counts once its job.json says status "done"; a job whose files
cannot be read is listed with an `error`; cells and k-half are computed from what is there and
`missing` names the grid points still to come.

stats.json
  jobs    one entry per finished job: the job fields, `score` (read: accuracy on single passages;
          write and control: placement score), `read` / `write` / `bpb` / `gen` (each number with a
          95% bootstrap interval over test passages where the design asks for one), `used` (this
          job is the one that represents its cell, see below).
  cells   (checkpoint, objective, mark, k): seed-mean score and bpb difference over the used jobs.
  k_half  (checkpoint, objective, mark): the budget needed, with the scores it was read from.
  trend   per stage: Spearman correlation between progress and k-half (off-grid values ranked at
          their end and tied), also for k-half minus the visible reference's.
  base    per checkpoint: the untrained model (bits per byte; per mark its reading and placement).

Which job represents a cell: for k below the whole adapter, the job whose learning rate is
`--lr-mult` / sqrt(k) (design: 3); for the whole adapter, of the learning rates that were run the
one with the lower validation loss (both stay in `jobs`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e26_lib as L

N_FULL = 32 * 4 * 2 * 4096  # numbers in a rank-1 adapter on q, k, v, o of 32 layers of width 4096
FIELDS = ("job_id", "checkpoint", "objective", "mark", "k", "seed", "lr", "gen", "eval_mark", "seconds", "gpu",
          "n_trained", "final_train_loss", "val_loss")  # fmt: skip
GRID = {  # budgets of the main run (design note, amendment 3), by (objective, "is a visible mark")
    ("read", False): (10, 30, 100, 300, 1000, 10_000, "full"),
    ("write", False): (1000, 3000, 10_000, 30_000, 100_000, "full"),
    ("read", True): (10, 100, 1000),
    ("write", True): (3000, 10_000, 30_000, 100_000),
}
FULL_LR = 3e-4  # the whole adapter's learning rate (amendment 3); other rates were calibration only


def clean(x):
    """JSON-safe copy: numpy scalars to Python, non-finite numbers to None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def finished(runs: Path) -> list[dict]:
    out = []
    for p in sorted(runs.glob("*/job.json")):
        try:
            j = json.loads(p.read_text())
        except (OSError, ValueError):
            continue  # being written
        if j.get("status") == "done":
            out.append({**j, "dir": p.parent})
    return out


def kkey(k) -> float:
    return math.inf if k == "full" else float(k)


def gen_part(j: dict, cache: dict) -> dict:
    """Counts over generated text, cached by file (the rule check parses every continuation)."""
    d, obj, out = j["dir"], j["objective"], {}
    todo = [("gen.jsonl", j["mark"] if obj in ("read", "write") else j.get("eval_mark"), "marked" if obj in ("read", "write") else "canon")]  # fmt: skip
    if (
        obj == "base"
    ):  # the untrained model: after a canonical prefix (per mark's rule) and after each marked prefix
        marks = j.get("eval_marks") or []
        todo = [("gen.jsonl", m, "canon") for m in marks] + [
            (f"gen_marked__{m}.jsonl", m, "marked") for m in marks
        ]
    for name, mark, pre in todo:
        f = d / name
        if not f.exists() or not mark or mark == "none":
            continue
        key = f"{j['job_id']}|{name}|{mark}|{pre}|{f.stat().st_mtime_ns}|{f.stat().st_size}"
        if key not in cache:
            cache[key] = L.gen_scores(L.read_jsonl(f), mark, pre)
        out[f"{mark}|{pre}"] = cache[key]
    return out


def score(
    j: dict, base: dict | None, control: dict | None, cache: dict | None
) -> tuple[dict, dict]:
    """(stats entry, per-passage sums on canonical text) of one finished job."""
    d, obj = j["dir"], j["objective"]
    out = {k: j.get(k) for k in FIELDS}
    canon = L.lm_passages(d / "lm_test_canon.npz", "canon")
    out["bpb"] = L.bpb_scores(
        canon, None if obj == "base" else base, None if obj in ("base", "control") else control
    )
    if obj == "read":
        out["read"] = L.read_scores(L.read_passages(d / "read_test.npz"))
        if (d / "read_val.npz").exists():
            out["read_val_acc"] = L.read_scores(L.read_passages(d / "read_val.npz"))["acc"]["v"]
        out["score"] = out["read"]["acc"]["v"]
    elif obj in ("write", "control"):
        out["write"] = L.write_scores(
            L.lm_passages(d / "lm_test_marked.npz", j["mark"] if obj == "write" else j["eval_mark"])
        )
        out["score"] = out["write"]["placement"]["v"]
    elif (
        obj == "base"
    ):  # the untrained checkpoint on every mark's test file (extra files of the base folder)
        out["untrained"] = {}
        for m in j.get("eval_marks") or []:
            u = {}
            if (d / f"lm_test_marked__{m}.npz").exists():
                u["write"] = L.write_scores(L.lm_passages(d / f"lm_test_marked__{m}.npz", m))
            if (d / f"read_test__{m}.npz").exists():
                u["read"] = L.read_scores(L.read_passages(d / f"read_test__{m}.npz"))
            out["untrained"][m] = u
    if cache is not None:
        g = gen_part(j, cache)
        if g:
            out["gen"] = g
    return out, canon


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=L.RUNS)
    ap.add_argument("--out", type=Path, default=L.RES / "stats.json")
    ap.add_argument("--lr-mult", type=float, default=3.0)
    ap.add_argument("--no-gen", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    ckpts = json.loads((L.RES / "checkpoints.json").read_text())
    order = {c["key"]: i for i, c in enumerate(ckpts)}
    J = finished(a.runs)
    cache_file = (
        ROOT / "data" / "e26_gen_cache.json"
    )  # counts over generated text, by job file (slow to redo)
    cache = None if a.no_gen else json.loads(cache_file.read_text()) if cache_file.exists() else {}

    def used_lr(j) -> bool:  # the design's learning rate for a k below the whole adapter
        return j["k"] != "full" and abs(j["lr"] * math.sqrt(j["k"]) / a.lr_mult - 1) < 0.02

    def cell(j) -> tuple:
        return (j["checkpoint"], j["objective"], j.get("eval_mark") if j["objective"] == "control" else j["mark"], j["k"], j["seed"])  # fmt: skip

    # which job represents each (checkpoint, objective, mark, k, seed)
    full, used = {}, set()
    for j in J:
        if j["objective"] == "base" or used_lr(j):
            used.add(j["job_id"])
        elif j["k"] == "full":
            full.setdefault(cell(j), []).append(j)
    for js in full.values():
        fixed = [j for j in js if abs(j["lr"] / FULL_LR - 1) < 0.02]
        used.add((fixed or sorted(js, key=lambda j: j["lr"]))[0]["job_id"])

    # the untrained checkpoint and the controls first: the others are compared with them
    jobs, canon, errors = {}, {}, 0
    rank = {"base": 0, "control": 1}
    for j in sorted(J, key=lambda j: rank.get(j["objective"], 2)):
        base = canon.get((j["checkpoint"], "base"))
        ctl = canon.get((j["checkpoint"], "control", j["k"], j["seed"], round(float(j["lr"]), 9)))
        try:
            jobs[j["job_id"]], c = score(j, base, ctl, cache)
        except Exception as e:  # noqa: BLE001  (a half-copied or broken job must not stop the rest)
            jobs[j["job_id"]] = {**{k: j.get(k) for k in FIELDS}, "error": repr(e)[:300]}
            errors += 1
            continue
        if j["objective"] == "base":
            canon[(j["checkpoint"], "base")] = c
        elif j["objective"] == "control":
            canon[(j["checkpoint"], "control", j["k"], j["seed"], round(float(j["lr"]), 9))] = c
        jobs[j["job_id"]]["used"] = j["job_id"] in used
    if cache is not None:
        cache_file.write_text(json.dumps(cache))

    # cells: seed-mean over the used jobs
    cells = {}
    for j in J:
        r = jobs[j["job_id"]]
        if j["objective"] != "base" and r.get("used") and r.get("score") is not None:
            cells.setdefault(cell(j)[:4], []).append(r)
    cell_rows = []
    for (ck, obj, mark, k), rs in sorted(
        cells.items(), key=lambda x: (order.get(x[0][0], 99), x[0][1], str(x[0][2]), kkey(x[0][3]))
    ):
        d = [r["bpb"].get("d_base_pct", {}).get("v") for r in rs]
        cell_rows.append({"checkpoint": ck, "objective": obj, "mark": mark, "k": k, "n_seeds": len(rs), "seeds": sorted(r["seed"] for r in rs),
                          "score": round(float(np.mean([r["score"] for r in rs])), 3), "scores": [r["score"] for r in rs],
                          "bpb_d_base_pct": round(float(np.mean(d)), 3) if None not in d else None, "lr": [r["lr"] for r in rs]})  # fmt: skip

    # k-half per (checkpoint, objective, mark)
    n_full = next((j["n_trained"] for j in J if j["k"] == "full" and j.get("n_trained")), N_FULL)
    pts = {}
    for c in cell_rows:
        if c["objective"] in ("read", "write"):
            pts.setdefault((c["checkpoint"], c["objective"], c["mark"]), {})[c["k"]] = c["score"]
    kh = {key: L.k_half(p, n_full, GRID.get((key[1], key[2].startswith("v_")), ())) for key, p in pts.items()}
    meta = {c["key"]: c for c in ckpts}
    kh_rows = []
    for (ck, obj, mark), h in sorted(
        kh.items(), key=lambda x: (x[0][1], x[0][2], order.get(x[0][0], 99))
    ):
        ref = kh.get((ck, obj, "v_" + mark))
        both = ref and h["status"] == ref["status"] == "interp"
        kh_rows.append({"checkpoint": ck, "stage": meta.get(ck, {}).get("stage"), "x": meta.get(ck, {}).get("x"), "objective": obj, "mark": mark, **h,
                        "log10_minus_visible": round(h["log10_k_half"] - ref["log10_k_half"], 4) if both else None,
                        "scores": {str(k): pts[(ck, obj, mark)][k] for k in sorted(pts[(ck, obj, mark)], key=kkey)}})  # fmt: skip

    # trend per stage (ranks: below the grid = lowest and tied, above = highest and tied)
    from scipy.stats import spearmanr

    trend = []
    for obj, mark, stage in sorted(
        {(r["objective"], r["mark"], r["stage"]) for r in kh_rows if r["stage"]}
    ):
        rs = [
            r
            for r in kh_rows
            if (r["objective"], r["mark"], r["stage"]) == (obj, mark, stage)
            and r["status"] != "none"
        ]
        t = {"objective": obj, "mark": mark, "stage": stage, "n": len(rs), "n_off_grid": sum(r["status"] != "interp" for r in rs),
             "n_provisional": sum(bool(r["missing"]) for r in rs), "n_checkpoints_in_stage": sum(c["stage"] == stage for c in ckpts)}  # fmt: skip
        for name, val in (("rho", lambda r: {"below": -1.0, "above": 99.0}.get(r["status"], r["log10_k_half"])),
                          ("rho_minus_visible", lambda r: r["log10_minus_visible"])):  # fmt: skip
            xy = [(order[r["checkpoint"]], val(r)) for r in rs if val(r) is not None]
            if len(xy) >= 4 and len({y for _, y in xy}) > 1:
                rho = spearmanr(*zip(*xy, strict=True))
                t[name], t[name + "_n"], t[name + "_p_two_sided_approx"] = (
                    round(float(rho[0]), 3),
                    len(xy),
                    round(float(rho[1]), 4),
                )
        s10 = [(order[c["checkpoint"]], c["score"]) for c in cell_rows
               if (c["objective"], c["mark"], c["k"]) == (obj, mark, 10_000) and meta.get(c["checkpoint"], {}).get("stage") == stage]  # fmt: skip
        if len(s10) >= 4 and len({y for _, y in s10}) > 1:
            t["rho_score_k10000"], t["rho_score_k10000_n"] = (
                round(float(spearmanr(*zip(*s10, strict=True))[0]), 3),
                len(s10),
            )
        trend.append(t)

    base_rows = [{"checkpoint": r["checkpoint"], "bpb": r.get("bpb", {}).get("bpb"), "nc_per_1000": r.get("bpb", {}).get("nc_per_1000"),
                  "untrained": r.get("untrained"), "gen": r.get("gen")} for r in jobs.values() if r["objective"] == "base" and "error" not in r]  # fmt: skip
    base_rows.sort(key=lambda r: order.get(r["checkpoint"], 99))
    out = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": str(a.runs), "n_jobs": len(J), "n_errors": errors, "lr_mult": a.lr_mult,
           "n_boot": L.N_BOOT, "threshold": L.THRESH, "n_full": n_full, "note": __doc__.split("stats.json")[1].strip(),
           "jobs": sorted(jobs.values(), key=lambda r: (order.get(r["checkpoint"], 99), str(r["objective"]), str(r["mark"]), kkey(r["k"]), r["seed"] or 0)),
           "cells": cell_rows, "k_half": kh_rows, "trend": trend, "base": base_rows}  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(clean(out), indent=1))

    # short table: seed-mean score at every k, and the budget needed
    print(
        f"{len(J)} finished jobs ({errors} unreadable) from {a.runs}; {time.time() - t0:.0f}s; -> {a.out}"
    )

    def khs(h):
        return {"below": f"<{h['k_half']}", "above": ">full", "none": "-"}.get(
            h["status"]
        ) or f"{h['k_half']:,.0f}"

    for obj, mark in sorted({(c["objective"], c["mark"]) for c in cell_rows}):
        ks = sorted(
            {c["k"] for c in cell_rows if (c["objective"], c["mark"]) == (obj, mark)}, key=kkey
        )
        what = "accuracy" if obj == "read" else "placement score"
        print(
            f"\n{obj} / {mark}: {what} (seed mean) by k; bits per byte vs untrained, % (largest |.| over k)"
        )
        print(
            f"{'checkpoint':24s}" + "".join(f"{k!s:>8}" for k in ks) + f"{'k-half':>10}{'bpb %':>8}"
        )
        for ck in sorted(
            {c["checkpoint"] for c in cell_rows if (c["objective"], c["mark"]) == (obj, mark)},
            key=lambda c: order.get(c, 99),
        ):
            row = {
                c["k"]: c
                for c in cell_rows
                if (c["checkpoint"], c["objective"], c["mark"]) == (ck, obj, mark)
            }
            d = [
                abs(c["bpb_d_base_pct"])
                for c in row.values()
                if c["bpb_d_base_pct"] is not None and math.isfinite(c["bpb_d_base_pct"])
            ]
            h = kh.get((ck, obj, mark))
            print(f"{ck:24s}" + "".join(f"{row[k]['score']:8.1f}" if k in row else f"{'.':>8}" for k in ks)
                  + f"{(khs(h) + ('*' if h['missing'] else '')) if h else '':>10}" + (f"{max(d):8.2f}" if d else f"{'.':>8}"))  # fmt: skip
    if any(h["missing"] for h in kh.values()):
        print("\n* provisional: grid points still missing")


if __name__ == "__main__":
    main()
