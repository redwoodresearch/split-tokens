"""E24 statistics and report (laptop, numpy only).

    uv run experiments/e24_stats.py            # results/e24_pretrain/{stats.json,SUMMARY.md,records/}

Implements notes/e24_design.md as amended: four summaries per checkpoint (A1 h, A2 log-odds at
contested positions, B1 completion accuracy, B2 the same given the word is known), per-run
Spearman correlation with log(tokens seen) (exact permutation p), slope per tenfold more tokens
(bootstrap over documents), the run-stratified pooled test, the last-six and English /
non-English secondary analyses, the loss relation and the size table.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e21_lib as L
import e24_run as R

RES, DATA = R.RES, R.DATA / "full"
E21 = ROOT / "data" / "e21_runs" / "main"
NB, FLOOR, CONTEST, MIN_KNOWN, LATE = 2000, 1e-7, 1e-3, 20, 6
MEASURES = {"A1": "non-canonical starts per 1,000 tokens (h)", "A2": "log-odds of the non-canonical start, contested positions",
            "B1": "completion accuracy after a non-canonical start (%)", "B2": "completion accuracy, word known (%)"}  # fmt: skip
E21_REF = {"o3-7b-pre": "Olmo 3 7B, end of stage 1", "o3-7b-mid": "Olmo 3 7B, end of mid-training", "o3-7b-base": "Olmo 3 7B, base (end of long-context stage)",
           "o2-13b-pre": "OLMo 2 13B, end of stage 1", "o2-13b-base": "OLMo 2 13B, base (mid-training soup)", "o3-32b-base": "Olmo 3 32B, base"}  # fmt: skip
SCOPES = ("all", "english", "other", "code")
ANOMALOUS = ("o2-13b-s4000", "o2-13b-s35000")  # exploratory sensitivity analysis only


def load_ckpt(d: Path, items: list[dict] | None) -> dict:
    """Per-position arrays of one checkpoint over the 494 documents (both sets, fixed order)."""
    parts = [L.load_score(d / f"{s}.npz") for s in R.SETS]
    out, base = {}, 0
    for k in ("h", "h_split", "h_merge", "lpc", "special", "n_alt", "tok", "pos"):
        out[k] = np.concatenate([p[k] for p in parts])
    out["odds"] = np.concatenate([p["o_split"].astype(np.float64) + p["o_merge"] for p in parts])
    doc = []
    for p in parts:
        doc.append(base + np.repeat(np.arange(len(p["off"]) - 1), np.diff(p["off"])))
        base += len(p["off"]) - 1
    out["doc"], out["x"] = np.concatenate(doc), np.concatenate([p["x"] for p in parts])
    assert not out["special"].any()
    if items is not None and (d / "complete.npz").exists():
        z = np.load(d / "complete.npz")
        it = z["items"]
        assert [list(map(int, r)) for r in it] == [
            [i["doc"], i["i"], i["a"], i["b"], i["c"]] for i in items
        ]
        out["c"] = {k: z[k] for k in z.files if k not in ("meta", "pids", "items", "seconds")}
        out["c"]["hit"] = z["top_a"] == it[:, 3]  # b is the top-1 token after a
        out["c"]["known"] = z["top_c"] == it[:, 4]  # c is the top-1 token before the word
    return out


def per_doc(v, doc, n, mask=None):
    m = np.ones(len(v), bool) if mask is None else mask
    return np.bincount(doc[m], weights=np.asarray(v, float)[m], minlength=n)


def suff(c: dict, C: np.ndarray, items_doc: np.ndarray, n: int) -> dict:
    """measure -> (numerator per document, denominator per document); value = sum / sum."""
    lo = np.log(np.maximum(c["odds"], FLOOR))
    alt = c["n_alt"] > 0
    one = np.ones(len(c["h"]))
    s = {"A1": (1000 * per_doc(c["h"], c["doc"], n), per_doc(one, c["doc"], n)),
         "A1_split": (1000 * per_doc(c["h_split"], c["doc"], n), per_doc(one, c["doc"], n)),
         "A1_merge": (1000 * per_doc(c["h_merge"], c["doc"], n), per_doc(one, c["doc"], n)),
         "A2": (per_doc(lo, c["doc"], n, C), per_doc(one, c["doc"], n, C)),
         "A2_all": (per_doc(lo, c["doc"], n, alt), per_doc(one, c["doc"], n, alt)),
         "loss": (per_doc(-c["lpc"], c["doc"], n), per_doc(one, c["doc"], n))}  # fmt: skip
    if "c" in c:
        q, o = c["c"], np.ones(len(items_doc))
        right = np.array([t in r for t, r in zip(q["top_a"], c["right_a"], strict=True)])
        s |= {"B1": (100 * per_doc(q["hit"], items_doc, n), per_doc(o, items_doc, n)),
              "B2": (100 * per_doc(q["hit"] & q["known"], items_doc, n), per_doc(q["known"], items_doc, n)),
              "known": (100 * per_doc(q["known"], items_doc, n), per_doc(o, items_doc, n)),
              "lp_b": (per_doc(q["lp_b"], items_doc, n), per_doc(o, items_doc, n)),
              "mass_right": (100 * per_doc(q["mass_a"], items_doc, n), per_doc(o, items_doc, n)),
              "top_right": (100 * per_doc(right, items_doc, n), per_doc(o, items_doc, n))}  # fmt: skip
    return s


def value(nd, w=None, min_den=0.0):
    """sum(num) / sum(den) over documents, optionally with bootstrap weights (NB x documents)."""
    num, den = nd
    if w is None:
        return float(num.sum() / den.sum()) if den.sum() > min_den else float("nan")
    D = w @ den
    return np.where(D > min_den, (w @ num) / np.maximum(D, 1e-12), np.nan)


def ranks(v):
    v = np.asarray(v, float)
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    for u in np.unique(v):  # average ranks for ties
        r[v == u] = r[v == u].mean()
    return r


_PERMS = {}


def spearman_exact(x, y):
    """(rho, two-sided exact permutation p, null distribution of rho)."""
    n = len(x)
    if n < 3:
        return float("nan"), float("nan"), np.array([0.0])
    rx, ry = ranks(x) - (n - 1) / 2, ranks(y) - (n - 1) / 2
    den = math.sqrt((rx**2).sum() * (ry**2).sum())
    if den == 0:
        return float("nan"), float("nan"), np.array([0.0])
    if n not in _PERMS:
        _PERMS[n] = np.fromiter(itertools.chain.from_iterable(itertools.permutations(range(n))), dtype=np.int8,
                                count=math.factorial(n) * n).reshape(-1, n)  # fmt: skip
    P = _PERMS[n]
    null = np.concatenate([ry.astype(np.float32)[P[s : s + 400000]] @ rx.astype(np.float32) for s in range(0, len(P), 400000)]) / den  # fmt: skip
    rho = float((rx * ry).sum() / den)
    return rho, float((np.abs(null) >= abs(rho) - 1e-6).mean()), null


def analyse(keys: list[str], tokens: dict, S: dict, loss: dict, w: np.ndarray, m: str, rng) -> dict:
    """One run, one measure, one set of checkpoints: values, correlation, slope."""
    min_den = MIN_KNOWN - 0.5 if m == "B2" else 0.0
    val = {k: value(S[k][m], min_den=min_den) for k in keys}
    use = [k for k in keys if not math.isnan(val[k])]
    x = np.log10([tokens[k] for k in use])
    y = np.array([val[k] for k in use])
    rho, p, null = spearman_exact(x, y)
    out = {
        "n": len(use),
        "keys": use,
        "values": [float(v) for v in y],
        "rho": rho,
        "p": p,
        "null": null,
    }
    if len(use) >= 3:
        wx = (x - x.mean()) / ((x - x.mean()) ** 2).sum()  # least-squares slope = wx . y
        yb = np.stack([value(S[k][m], w, min_den) for k in use], 1)  # NB x checkpoints
        sb = yb @ wx
        sb = sb[~np.isnan(sb)]
        out["slope"] = [
            float(wx @ y),
            float(np.percentile(sb, 2.5)),
            float(np.percentile(sb, 97.5)),
        ]
        out["n_boot_ok"] = len(sb)
        out["ci"] = [[float(np.nanpercentile(yb[:, j], 2.5)), float(np.nanpercentile(yb[:, j], 97.5))] for j in range(len(use))]  # fmt: skip
        out["rho_loss"] = spearman_exact([loss[k] for k in use], y)[0]
    return out


def pooled(per_run: list[dict], rng) -> dict:
    ok = [r for r in per_run if not math.isnan(r["rho"])]
    if not ok:
        return {"mean_rho": float("nan"), "p": float("nan"), "n_runs": 0}
    obs = float(np.mean([r["rho"] for r in ok]))
    draws = np.mean([r["null"][rng.integers(0, len(r["null"]), 2_000_000)] for r in ok], 0)
    return {
        "mean_rho": obs,
        "p": float((np.abs(draws) >= abs(obs) - 1e-6).mean()),
        "n_runs": len(ok),
    }


def verdict(per_run: list[dict], pool: dict) -> str:
    lo = sum(r.get("slope", [0, 0, 0])[2] < 0 for r in per_run)
    hi = sum(r.get("slope", [0, 0, 0])[1] > 0 for r in per_run)
    if pool["p"] < 0.05 and pool["mean_rho"] < 0 and lo >= 2 and hi == 0:
        return "supported"
    if pool["p"] < 0.05 and pool["mean_rho"] > 0 and hi >= 2 and lo == 0:
        return "contradicted"
    return "undecided"


def main() -> dict:
    rng = np.random.default_rng(24)
    rows = json.loads((RES / "checkpoints.json").read_text())
    pos = json.loads((RES / "positions.json").read_text())
    items, docs = pos["items"], pos["documents"]
    n = len(docs)
    items_doc = np.array([i["doc"] for i in items])
    group = np.array([d["group"] for d in docs])
    have = [
        r
        for r in rows
        if all((DATA / r["key"] / f"{f}.npz").exists() for f in (*R.SETS, "complete"))
    ]
    print(
        len(have),
        "of",
        len(rows),
        "checkpoints present; missing:",
        [r["key"] for r in rows if r not in have],
    )
    ck = {r["key"]: load_ckpt(DATA / r["key"], items) for r in have}
    for c in ck.values():
        c["right_a"] = [set(i["right_a"]) for i in items]
    ref = {k: load_ckpt(E21 / k, None) for k in E21_REF if (E21 / k / "score_common.npz").exists()}
    first = next(iter(ck.values()))
    for c in (*ck.values(), *ref.values()):
        assert (c["x"] == first["x"]).all() and (c["pos"] == first["pos"]).all()
    primary = [r for r in have if r["primary"]]
    # contested positions: share >= CONTEST for at least one primary checkpoint
    C = np.zeros(len(first["h"]), bool)
    for r in primary:
        C |= ck[r["key"]]["h"] >= CONTEST
    gpos = group[first["doc"]]
    info = {r["key"]: json.loads((DATA / r["key"] / "info.json").read_text()) for r in have}
    out = {"n_documents": n, "n_positions": len(C), "n_contested": int(C.sum()), "n_items": len(items),
           "docs_per_group": {g: int((group == g).sum()) for g in ("english", "other", "code")},
           "items_per_group": {g: sum(i["group"] == g for i in items) for g in ("english", "other", "code")},
           "contested_per_group": {g: int((C & (gpos == g)).sum()) for g in ("english", "other", "code")},
           "checkpoints": {}, "tests": {}, "e21_reference": {}, "reproduction": {}}  # fmt: skip
    idx = rng.integers(0, n, (NB, n))
    w_all = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(np.float64)
    tokens = {r["key"]: r["tokens"] for r in rows}
    S = {}
    for scope in SCOPES:
        keep = np.ones(n) if scope == "all" else (group == scope).astype(float)
        S[scope] = {k: {m: (a * keep, b * keep) for m, (a, b) in suff(c, C, items_doc, n).items()} for k, c in ck.items()}  # fmt: skip
        S[scope] |= {f"e21:{k}": {m: (a * keep, b * keep) for m, (a, b) in suff(c, C, items_doc, n).items()} for k, c in ref.items()}  # fmt: skip
    for r in have:
        k = r["key"]
        e = {x: r[x] for x in ("run", "label", "primary", "repo", "revision", "sha", "step", "tokens", "end_of_stage1", "e21_key")}  # fmt: skip
        e |= {
            "n_params": info[k]["info"]["n_params"],
            "gpu": info[k]["info"]["gpu"],
            "seconds": info[k]["total_s"],
        }
        for scope in SCOPES:
            e[scope] = {}
            for m, nd in S[scope][k].items():
                md = MIN_KNOWN - 0.5 if m == "B2" else 0.0
                b = value(nd, w_all, md)
                ok = ~np.isnan(b)
                e[scope][m] = [value(nd, min_den=md), *(np.percentile(b[ok], [2.5, 97.5]).tolist() if ok.any() else [float("nan")] * 2)]  # fmt: skip
        e["n_known"] = int(ck[k]["c"]["known"].sum())
        out["checkpoints"][k] = e
    for k, c in ref.items():
        out["e21_reference"][k] = {"label": E21_REF[k], **{scope: {m: value(S[scope][f"e21:{k}"][m]) for m in ("A1", "A1_split", "A1_merge", "A2", "A2_all", "loss")} for scope in SCOPES}}  # fmt: skip
    for r in have:  # the same weights scored by E21: must agree
        if r["e21_key"] and r["e21_key"] in ref:
            a, b = ck[r["key"]], ref[r["e21_key"]]
            out["reproduction"][r["key"]] = {
                "e21_key": r["e21_key"], "h_e24": float(1000 * a["h"].mean()), "h_e21": float(1000 * b["h"].mean()),
                "rel_diff_pct": float(100 * (a["h"].mean() / b["h"].mean() - 1)),
                "loss_e24": float(-a["lpc"].mean()), "loss_e21": float(-b["lpc"].mean()),
                "max_abs_dlogp": float(np.abs(a["lpc"] - b["lpc"]).max())}  # fmt: skip
    runs = [u for u in dict.fromkeys(r["run"] for r in primary)]
    loss = {k: e["all"]["loss"][0] for k, e in out["checkpoints"].items()}
    for scope in ("all", "english", "other"):
        for part in ("whole", "late"):
            for m in MEASURES:
                per = []
                for u in runs:
                    keys = sorted((r["key"] for r in primary if r["run"] == u), key=tokens.get)
                    keys = keys[-LATE:] if part == "late" else keys
                    a = analyse(keys, tokens, S[scope], loss, w_all, m, rng)
                    a["run"] = u
                    per.append(a)
                pl = pooled(per, rng)
                out["tests"][f"{scope}|{part}|{m}"] = {
                    "per_run": [{k: v for k, v in a.items() if k != "null"} for a in per], "pooled": pl, "verdict": verdict(per, pl)}  # fmt: skip
    # EXPLORATORY (added after the results, not pre-registered): two published OLMo 2 13B revisions
    # have a loss above 9 nats between neighbours below 3.2; the same tests without them. Computed
    # after every pre-registered test so that those use the same random draws as the committed code.
    odd = [k for k in ANOMALOUS if k in ck]
    out["anomalous"] = {k: {"loss": loss[k], "tokens": tokens[k]} for k in odd}
    for part in ("whole", "late"):
        for m in MEASURES:
            per = []
            for u in runs:
                keys = sorted(
                    (r["key"] for r in primary if r["run"] == u and r["key"] not in odd),
                    key=tokens.get,
                )
                keys = keys[-LATE:] if part == "late" else keys
                a = analyse(keys, tokens, S["all"], loss, w_all, m, rng)
                a["run"] = u
                per.append(a)
            pl = pooled(per, rng)
            out["tests"][f"all|{part}_x|{m}"] = {
                "per_run": [{k: v for k, v in a.items() if k != "null"} for a in per], "pooled": pl, "verdict": verdict(per, pl)}  # fmt: skip
    # B2 on a fixed set: the items all of the last six checkpoints of a run know
    out["b2_fixed"] = {}
    for u in runs:
        keys = sorted((r["key"] for r in primary if r["run"] == u), key=tokens.get)[-LATE:]
        allk = np.logical_and.reduce([ck[k]["c"]["known"] for k in keys])
        out["b2_fixed"][u] = {"n_items": int(allk.sum()), "keys": keys,
                              "acc": [float(100 * ck[k]["c"]["hit"][allk].mean()) if allk.any() else None for k in keys]}  # fmt: skip
    (RES / "stats.json").write_text(json.dumps(out, indent=1))
    # compact per-position records (float16 / bool), one file per checkpoint
    (RES / "records").mkdir(exist_ok=True)
    for k, c in ck.items():
        q = c["c"]
        np.savez_compressed(
            RES / "records" / f"{k}.npz", log_odds=np.log(np.maximum(c["odds"], 1e-30)).astype(np.float16),
            h_split=c["h_split"].astype(np.float32), h_merge=c["h_merge"].astype(np.float32), lpc=c["lpc"].astype(np.float16),
            **{f"item_{x}": q[x].astype(np.float16) for x in ("lp_c", "lp_a", "lp_b", "mass_c", "mass_a", "ent_c", "ent_a")},
            **{f"item_{x}": q[x] for x in ("top_c", "top_a", "rank_c", "rank_b")})  # fmt: skip
    np.savez_compressed(RES / "records" / "_positions.npz", doc=first["doc"].astype(np.int16), pos=first["pos"].astype(np.int16),
                        tok=first["tok"], n_alt=first["n_alt"].astype(np.int16), contested=C)  # fmt: skip
    return out


if __name__ == "__main__":
    o = main()
    for name, t in o["tests"].items():
        print(name, t["verdict"], "pooled rho", round(t["pooled"]["mean_rho"], 3), "p", t["pooled"]["p"],
              [(a["run"], a["n"], round(a["rho"], 2), round(a["p"], 4), [round(v, 3) for v in a.get("slope", [])]) for a in t["per_run"]])  # fmt: skip
    print("reproduction", o["reproduction"])
