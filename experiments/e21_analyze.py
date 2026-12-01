"""E21: canonicality statistics of every fetched rollout (laptop, tokenizer only).

    uv run experiments/e21_analyze.py --run pilot     # -> results/e21_olmo_stages/rollouts_<run>/<key>.jsonl.gz
                                                      #    + a table per checkpoint and task

One JSON line per rollout: checkpoint key, format line, task, pid, set, family, lang, generated
length, tokens with a canonical form to compare with (n_ok), non-canonical tokens (n_nc), spans
(position, native pieces, replay pieces, kind), boundary spans, invalid UTF-8 flag, index where
the reasoning block ends (Think formats), mean log-probability and entropy, finish reason.
The sampled ids themselves stay in data/e21_runs/<run>/<key>/<task>.npz.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e21_ckpts as C
import e21_lib as L
import e21_run as R

RES = ROOT / "results" / "e21_olmo_stages"


def analyse_key(run: str, key: str, P: dict, cache: dict) -> list[dict]:
    out = []
    for f in sorted((R.DATA / run / key).glob("*.npz")):
        task = f.stem
        if task.startswith(("score", "cross")):
            continue
        line = task.split("@")[1] if "@" in task else C.BY_KEY[key]["line"]
        t = L.tok(C.LINES[line]["template_repo"])
        data = L.load_task(f)
        for pid, ids, lp, ent, stopped in L.rollouts(data):
            p = P[pid]
            if (line, pid) not in cache:
                cache[line, pid] = R.render(line, p)
            think = C.LINES[line]["think"] and not p["set"].startswith("raw")
            rec = L.analyse(t, cache[line, pid], ids, think)
            rec.update(
                key=key, line=line, task=task.split("@")[0], pid=pid, set=p["set"], family=p["family"],
                lang=p["lang"], T="m" if "matched_target" in data["meta"] else data["meta"]["temperature"],
                T_actual=data["meta"]["temperature"], seed=21 if "matched_target" in data["meta"] else data["meta"]["seed"], stopped=stopped,
                lp=float(lp.mean()), ent=float(ent.mean()), n_prompt=len(cache[line, pid]),
            )  # fmt: skip
            out.append(rec)
    return out


def analyse_run(run: str, only: set[str] | None = None, verbose: bool = True) -> list[dict]:
    """Records of every rollout of a run; one cached file per checkpoint under
    results/e21_olmo_stages/rollouts_<run>/ (recomputed when a task file is newer)."""
    P = {p["pid"]: p for p in R.prompts()}
    out, cache = [], {}
    (RES / f"rollouts_{run}").mkdir(parents=True, exist_ok=True)
    for d in sorted((R.DATA / run).iterdir()):
        key = d.name
        if key not in C.BY_KEY or (only and key not in only):
            continue
        f = RES / f"rollouts_{run}" / f"{key}.jsonl.gz"
        files = [x for x in d.glob("*.npz") if not x.stem.startswith(("score", "cross"))]
        if not files:
            continue
        if not f.exists() or f.stat().st_mtime < max(x.stat().st_mtime for x in files):
            recs = analyse_key(run, key, P, cache)
            with gzip.open(f, "wt") as fh:
                for r in recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if verbose:
                print("analysed", key, len(recs), "rollouts", flush=True)
        else:
            with gzip.open(f, "rt") as fh:
                recs = [json.loads(x) for x in fh]
        out += recs
    return out


def table(recs: list[dict]) -> str:
    g = defaultdict(list)
    for r in recs:
        g[r["key"], r["line"], r["task"]].append(r)
    head = (
        "| checkpoint | format | task | n | tokens | mean len | stopped | nc tok /1k | spans /1k | "
        "any | boundary | delim spans | invalid | entropy | -logp |"
    )
    rows = [head, "|" + "---|" * 15]
    for (key, line, task), rs in g.items():
        n_ok = sum(r["n_ok"] for r in rs)
        spans = [s for r in rs for s in r["spans"]]
        w = np.array([r["n_gen"] for r in rs])
        rows.append(
            f"| {key} | {line} | {task} | {len(rs)} | {n_ok} | {w.mean():.0f} | {np.mean([r['stopped'] for r in rs]):.2f} | "
            f"{1000 * sum(r['n_nc'] for r in rs) / max(n_ok, 1):.3f} | {1000 * len(spans) / max(n_ok, 1):.3f} | "
            f"{np.mean([bool(r['spans']) for r in rs]):.3f} | {sum(len(r['boundary']) for r in rs)} | "
            f"{sum(s['delim'] for s in spans)} | {sum(r['invalid_utf8'] for r in rs)} | "
            f"{np.average([r['ent'] for r in rs], weights=w):.3f} | {-np.average([r['lp'] for r in rs], weights=w):.3f} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--keys", default="")
    ap.add_argument("--examples", type=int, default=0)
    a = ap.parse_args()
    recs = analyse_run(a.run, set(a.keys.split(",")) if a.keys else None)
    print(table(recs))
    if a.examples:
        kinds = defaultdict(int)
        for r in recs:
            for s in r["spans"]:
                kinds[r["key"], s["kind"], s["delim"]] += 1
        print("\nspans by (checkpoint, kind, delimiter):", dict(sorted(kinds.items(), key=str)))
        shown = 0
        for r in recs:
            for s in r["spans"]:
                if shown < a.examples:
                    print(
                        f"  {r['key']} {r['task']} {r['pid']} pos {s['pos']}: {s['native']} vs {s['replay']} [{s['kind']}]"
                    )
                    shown += 1
