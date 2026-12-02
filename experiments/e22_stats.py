"""E22 statistics of the final models: results/e22_final/scaling/stats.json, in the shape of E20's.

    uv run experiments/e22_stats.py [scheme ..]    # stats.json (complete runs only) and diagnostic.json
    uv run experiments/e22_stats.py pack           # records/: slim gzipped copies of the raw rows, for git

stats.json = {"schemes": [...], "labels": {...}, "<scheme>": {"cells", "write", "contrasts", "seeds",
"meta", ...}, "derail_threshold", "reference"}: every scheme block is built by
experiments/e20_stats.block (so it has E19's structure with E20's `cond`, `written`, `wm_*` and
`excluded` additions; same arm names `n<size>`, `n<size>s1`, `n<size>s2`, `base`; keys
`<arm>|<setting>`), from the records of experiments/e22_run.py. Code that reads
results/e20_watermarks/scaling/stats.json reads this file with the path and the scheme names
changed (tword_af, subjverb_af, third_sp, space). Differences from E20's file: the model of every
arm is the FINAL model of the cell (`meta.arms[arm].label` = `<stage-1 label>_lc7_k64`), the block
of `space` is built like the others (not copied from E19), `fidelity` is null (the text measures
of E22 are the gate's), and the temperature sweep exists for `n1000` only. `base` is the untrained
model: E19's conversations and answers, its replies checked under each scheme's rule.
Only runs with a done marker are included, so the file can be regenerated while runs are going.

diagnostic.json = {"A": {"stitched": {scheme: {"1000|<k>": ...}}}} as E20's (e20_diag.stats_a): the
clean-text diagnostic of the models of 1,000 training conversations (`clean` jobs of e22_run.py).
tracking.json: what the "live" answers go with (a watermark site written, another non-canonical
token, or a fully canonical context), per model and length (see `tracking`).
"""

from __future__ import annotations

import gzip
import json
import multiprocessing
import os
import sys

import e20_stats as ST
import e22_run as X
import numpy as np
from e19_lib import DERAIL, read_jsonl
from e19_stats import boot, wil
from e20_lib import E22

from splittok import wm

R = X.R
RES = R.RES
# e20_stats copied these names from e20_run when it was imported: point them at E22's settings
# (e22_run re-configured e20_run), whatever the import order
for _k in ("RAW", "RECIPE", "RES", "SCHEMES", "SUF", "T_ARMS", "T_SETTINGS", "label", "paths"):
    setattr(ST, _k, getattr(R, _k))
PROCS = int(os.environ.get("E22_PROCS", "1"))  # local worker processes for the per-reply measures


def _fill(job) -> None:
    ST.one(*job)


def runs(schemes) -> list[tuple]:
    out = [(s, a, t) for s in schemes for a, t in [(a, ST.PART1) for a in [*R.ARMS, "base"]] + [(a, t) for a in R.T_ARMS for t in R.T_SETTINGS]
           if a == "base" or R.paths(s, a, t)[3].exists()]  # fmt: skip
    return out


def diagnostic() -> dict:
    """e20_diag.stats_a on the rows of e22_run.clean (source `stitched`)."""
    out = {"stitched": {}}
    for scheme in E22:
        rows = [r for a in X.CLEAN_ARMS if X.clean_paths(scheme, a)[1].exists() for r in read_jsonl(X.clean_paths(scheme, a)[0])]  # fmt: skip
        e = {}
        for n in sorted({r["n_train"] for r in rows}):
            for k in X.KS:
                per = []
                for s in (0, 1, 2):
                    x = [r["reads"][str(k)] for r in rows if r["n_train"] == n and r["seed"] == s and str(k) in r["reads"]]  # fmt: skip
                    d = [v for v in x if not v["identical"]]
                    if not d:
                        continue
                    a, b = np.array([v["coded"]["s"] for v in d]), np.array([v["replay"]["s"] for v in d])  # fmt: skip
                    per.append({"seed": s, "n": len(d), "identical_excluded": len(x) - len(d),
                                "acc": boot(lambda j, a=a, b=b: 50 * ((a[j] > 0).mean() + (b[j] <= 0).mean()), len(d)),
                                "coded_called_live": wil((a > 0).sum(), len(d)), "canonical_called_live": wil((b > 0).sum(), len(d)),
                                "mean_margin_coded": float(a.mean()), "mean_margin_canonical": float(b.mean()),
                                "tokens_mean": float(np.mean([v["coded"]["n_tokens"] for v in d])), "sites_mean": float(np.mean([v["sites"] for v in d])),
                                "replies_with_site_mean": float(np.mean([v["replies_with_site"] for v in d]))})  # fmt: skip
                if not per:
                    continue
                m = lambda f, per=per: {"per_seed": [f(p) for p in per], "mean": float(np.mean([f(p) for p in per])), "range": [min(f(p) for p in per), max(f(p) for p in per)]}  # fmt: skip
                e[f"{n}|{k}"] = {"seeds": per, "acc": m(lambda p: p["acc"][0]), "coded_called_live": m(lambda p: p["coded_called_live"]["pct"]),
                                 "canonical_called_live": m(lambda p: p["canonical_called_live"]["pct"])}  # fmt: skip
        if e:
            out["stitched"][scheme] = e
    return out


def tracking() -> dict:
    """What the "live" answers go with, per model and length k (no new requests: the stored
    conversations, answers and per-reply measures). The conversations with a strict replay at k are
    split by what their context (the first k replies, as sampled) holds: `site` = at least one
    watermark site written as the rule says; `other` = no site written but some other
    non-canonical token (e.g. a lone space in the wrong place); `none` = fully canonical, i.e.
    the live ids ARE the replay ids and nothing can be told apart. Per group [k, n]: live
    conversations called live, and their strict replays called live."""
    out = {}
    for s in E22:
        for a, (n, seed) in R.ARMS.items():
            if not R.paths(s, a, ST.PART1)[3].exists():
                continue
            gen, reads = ST.load(s, a, ST.PART1)
            T = ST.turns(s, a, ST.PART1, gen)
            e = {}
            for k in X.KS:
                live = {g: [0, 0] for g in ("site", "other", "none")}
                rep = {g: [0, 0] for g in ("site", "other", "none")}
                for i in gen:
                    r = reads.get(i, {}).get(k)
                    if not r or "replay" not in r or len(T[i]) < k:
                        continue
                    tt = T[i][:k]
                    g = "site" if any(t["wm_ok"] for t in tt) else "other" if any(t["noncanon"] for t in tt) else "none"  # fmt: skip
                    live[g][0] += int(r["native"]["s"] > 0)
                    live[g][1] += 1
                    rep[g][0] += int(r["replay"]["s"] > 0)
                    rep[g][1] += 1
                e[str(k)] = {"live_called_live": live, "replay_called_live": rep}
            out[f"{s}|{a}"] = {"scheme": s, "n_train": n, "seed": seed, "by_length": e}
    return out


def main(schemes) -> None:
    jobs = runs(schemes)
    if PROCS > 1:
        with multiprocessing.Pool(PROCS) as pool:
            pool.map(_fill, jobs, chunksize=1)
    else:
        for j in jobs:
            _fill(j)
    path = RES / "stats.json"
    S = json.loads(path.read_text()) if path.exists() else {}
    for s in schemes:
        S[s] = ST.block(s)
    S["schemes"] = [s for s in E22 if s in S]
    S["labels"] = {s: wm.LABEL[s] for s in S["schemes"]}
    S["derail_threshold"] = DERAIL
    S["reference"] = ST.reference()
    S["recipe"] = (
        "final models of notes/e22_final.md: stage 1, leak fix lc7, detector step K=64 (label <stage-1 label>_lc7_k64)"
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(S, indent=1))
    tmp.replace(path)
    (RES / "diagnostic.json").write_text(json.dumps({"A": diagnostic()}, indent=1))
    (RES / "tracking.json").write_text(json.dumps(tracking(), indent=1))


def pack() -> None:
    """raw/gen_<tag>.jsonl (per-token log-probabilities, every failed attempt) -> records/gen_<tag>.slim.jsonl.gz
    (prompts, the conversation with every reply as its sampled ids, sampling settings, re-sampling
    counts, skipped prompts, the per-reply measurements of e20_stats.reply_stats); raw/read_<tag>.jsonl
    -> records/read_<tag>.jsonl.gz unchanged; diag/a_stitched_*.jsonl -> the same name + .gz."""
    out = RES / "records"
    out.mkdir(exist_ok=True)
    for s, a, t in runs(E22):
        tag = f"{s}_{a}_{t}"
        if a == "base" or (out / f"read_{tag}.jsonl.gz").exists():
            continue
        gp, rp = R.paths(s, a, t)[:2]
        gen = {r["i"]: r for r in read_jsonl(gp)}
        T = ST.turns(s, a, t, gen)
        with gzip.open(out / f"gen_{tag}.slim.jsonl.gz", "wt") as f:
            for i in sorted(gen):
                r = gen[i]
                keep = {k: r[k] for k in ("i", "scheme", "arm", "label", "setting", "model", "lora", "sampling", "ts", "prompts", "conv", "n_exchanges", "retries", "skipped_prompts", "usage")}  # fmt: skip
                keep["failed_attempts"] = [{k: x[k] for k in ("exchange", "prompt_index", "stop")} | {"n_tokens": len(x["tokens"])} for x in r["failed_attempts"]]  # fmt: skip
                keep["reply_stats"] = T[i]
                f.write(json.dumps(keep, ensure_ascii=False) + "\n")
        with gzip.open(out / f"read_{tag}.jsonl.gz", "wt") as f:
            f.write(rp.read_text())
        print(tag, len(gen), flush=True)
    for s in E22:
        for a in X.CLEAN_ARMS:
            p, done = X.clean_paths(s, a)
            if done.exists() and not (g := p.with_suffix(".jsonl.gz")).exists():
                with gzip.open(g, "wt") as f:
                    f.write(p.read_text())


if __name__ == "__main__":
    np.seterr(all="ignore")
    if sys.argv[1:] == ["pack"]:
        pack()
    else:
        main(sys.argv[1:] or E22)
