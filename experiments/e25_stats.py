"""E25 statistics (laptop, numpy only).

    uv run experiments/e25_stats.py            # results/e25_stages/{stats.json,records/}

Implements notes/e25_design.md. The per-checkpoint summaries are E24's (`e24_stats.load_ckpt`,
`suff`, `value`: A1 non-canonical starts per 1,000 tokens, A2 log-odds at E24's contested
positions, B1 / B2 finishing a split word), with E24's bootstrap draws, so the two end-of-
pretraining checkpoints read from E24 come out exactly as in results/e24_pretrain/stats.json.
New here: the paired change over each stage of each chain, the trend inside a stage, the
run-stratified test over the RL runs, the reproduction of E21 and the broken-weights flag.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e21_ckpts as C
import e21_lib as L
import e24_run as R24
import e24_stats as T

RES, DATA = ROOT / "results" / "e25_stages", ROOT / "data" / "e25_runs" / "full"
E21, E21_RES = ROOT / "data" / "e21_runs" / "main", ROOT / "results" / "e21_olmo_stages"
MEASURES = ("A1", "A2", "B1", "B2")
EXTRA = ("A1_split", "A1_merge", "A2_all", "loss", "known", "lp_b", "mass_right", "top_right")
RL = ("rl", "rl1", "rl2", "rl3")
OFF_NATS = 1.0  # design, point 7


def rl13(P: list[dict]) -> dict:
    """OLMo 2 13B's three RL rounds end to end along the released path (table and figure; no test of its own)."""
    keys, steps, off = ["o2-13b-dpo"], [0], 0
    for rnd in ("rl1", "rl2", "rl3"):
        p = next(p for p in P if (p["chain"], p["stage"]) == ("o2-13b", rnd))
        j = p["keys"].index(p["end"])  # checkpoints past the round's release are not on the path
        keys += p["keys"][1 : j + 1]
        steps += [off + s for s in p["steps"][1 : j + 1]]
        off += p["steps"][j]
    return {"chain": "o2-13b", "stage": "rl", "end": keys[-1], "note": "three rounds end to end along the released path",
            "keys": keys, "steps": steps, "joined": True}  # fmt: skip


def ci(b):
    b = np.asarray(b, float)
    b = b[~np.isnan(b)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])] if len(b) else [math.nan, math.nan]


def md_of(m):
    return T.MIN_KNOWN - 0.5 if m == "B2" else 0.0


def item_nd(c: dict, m: str):
    """Numerator and denominator per word position for the word-finishing measures."""
    q = c["c"]
    one = np.ones(len(q["hit"]))
    return {"B1": (100.0 * q["hit"], one), "B2": (100.0 * (q["hit"] & q["known"]), q["known"].astype(float)),
            "known": (100.0 * q["known"], one)}[m]  # fmt: skip


N_MC = 1_000_000  # random orderings for a path too long to enumerate (more than 10 checkpoints)


def spearman_perm(x, y, rng):
    """(rho, two-sided permutation p, null of rho, smallest possible p). Exact (E24's) up to 10 points."""
    n = len(x)
    if n <= 10:
        rho, p, null = T.spearman_exact(x, y)
        return rho, p, null, 2 / math.factorial(n)
    rx, ry = T.ranks(x) - (n - 1) / 2, T.ranks(y) - (n - 1) / 2
    den = math.sqrt((rx**2).sum() * (ry**2).sum())
    if den == 0:
        return float("nan"), float("nan"), np.array([0.0]), float("nan")
    perm = np.argsort(rng.random((N_MC, n), dtype=np.float32), axis=1).astype(np.int8)
    null = (ry.astype(np.float32)[perm] @ rx.astype(np.float32)) / den
    rho = float((rx * ry).sum() / den)
    return (
        rho,
        float(((np.abs(null) >= abs(rho) - 1e-6).sum() + 1) / (N_MC + 1)),
        null,
        1 / (N_MC + 1),
    )


def change(nd_a, nd_b, w, m, log_measure=False) -> dict:
    """Paired change from checkpoint a to b: difference and ratio with bootstrap intervals."""
    md = md_of(m)
    a, b = T.value(nd_a, min_den=md), T.value(nd_b, min_den=md)
    ba, bb = T.value(nd_a, w, md), T.value(nd_b, w, md)
    out = {"start": a, "end": b, "diff": [b - a, *ci(bb - ba)]}
    if not log_measure:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["ratio"] = [b / a if a else math.nan, *ci(np.where(ba > 0, bb / ba, np.nan))]
    return out


def main() -> dict:
    rows = json.loads((RES / "checkpoints.json").read_text())
    P = json.loads((RES / "paths.json").read_text())
    pos = json.loads((R24.RES / "positions.json").read_text())
    items, docs = pos["items"], pos["documents"]
    n, items_doc = len(docs), np.array([i["doc"] for i in items])
    group = np.array([d["group"] for d in docs])
    Z = np.load(R24.RES / "records" / "_positions.npz")
    Cset = Z["contested"]  # E24's contested positions, as fixed there
    src = {r["key"]: (R24.DATA / "full" / r["e24_key"] if r["e24_key"] else DATA / r["key"]) for r in rows}  # fmt: skip
    have = [r for r in rows if all((src[r["key"]] / f"{f}.npz").exists() for f in (*R24.SETS, "complete"))]  # fmt: skip
    print(len(have), "of", len(rows), "checkpoints present; missing:", [r["key"] for r in rows if r not in have])  # fmt: skip
    ck = {r["key"]: T.load_ckpt(src[r["key"]], items) for r in have}
    right = [set(i["right_a"]) for i in items]
    for c in ck.values():
        c["right_a"] = right
        assert (c["doc"] == Z["doc"]).all() and (c["pos"] == Z["pos"]).all() and (c["tok"] == Z["tok"]).all()  # fmt: skip
    info = {r["key"]: json.loads((src[r["key"]] / "info.json").read_text()) for r in have}
    rng = np.random.default_rng(24)  # E24's generator and first draw: the same resampled documents
    w_doc = np.stack([np.bincount(i, minlength=n) for i in rng.integers(0, n, (T.NB, n))]).astype(np.float64)  # fmt: skip
    rng_i = np.random.default_rng(25)
    w_item = np.stack([np.bincount(i, minlength=len(items)) for i in rng_i.integers(0, len(items), (T.NB, len(items)))]).astype(np.float64)  # fmt: skip
    S = {}
    for scope in T.SCOPES:
        keep = np.ones(n) if scope == "all" else (group == scope).astype(float)
        S[scope] = {k: {m: (a * keep, b * keep) for m, (a, b) in T.suff(c, Cset, items_doc, n).items()} for k, c in ck.items()}  # fmt: skip
    out = {"n_documents": n, "n_positions": len(Cset), "n_contested": int(Cset.sum()), "n_items": len(items),
           "docs_per_group": {g: int((group == g).sum()) for g in ("english", "other", "code")},
           "n_checkpoints": len(ck), "n_from_e24": sum(bool(r["e24_key"]) for r in have), "missing": [r["key"] for r in rows if r not in have],
           "checkpoints": {}, "stages": [], "trends": [], "pooled_rl": {}, "reproduction": {}, "broken": {}}  # fmt: skip
    for r in have:
        k = r["key"]
        e = {x: r[x] for x in ("line", "stage", "x", "repo", "revision", "sha", "source", "e21_key", "e24_key", "size", "note", "step_note", "amendment")}  # fmt: skip
        e |= {"n_params": info[k]["info"]["n_params"], "gpu": info[k]["info"]["gpu"], "seconds": info[k]["total_s"],
              "n_known": int(ck[k]["c"]["known"].sum())}  # fmt: skip
        for scope in T.SCOPES:
            e[scope] = {}
            for m, nd in S[scope][k].items():
                b = T.value(nd, w_doc, md_of(m))
                e[scope][m] = [T.value(nd, min_den=md_of(m)), *ci(b)]
        # EXPLORATORY (not pre-specified): where the rate comes from. Positions per 1,000 whose share of
        # non-canonical starts is at least 1%, 10%, 50%; the part of A1 carried by the top 1% of
        # positions; and the share of the contested positions that sit at the scorer's floor.
        h, odds = ck[k]["h"], ck[k]["odds"]
        top = np.sort(h)[-max(1, len(h) // 100) :]
        e["explore"] = {"ge_1pct": float(1000 * (h >= 0.01).mean()), "ge_10pct": float(1000 * (h >= 0.1).mean()),
                        "ge_50pct": float(1000 * (h >= 0.5).mean()), "top1pct_share": float(top.sum() / h.sum()),
                        "contested_at_floor": float((odds[Cset] <= T.FLOOR).mean()),
                        "contested_median_log_odds": float(np.median(np.log(np.maximum(odds[Cset], T.FLOOR)))),
                        "A1_without_top1pct": float(1000 * (h.sum() - top.sum()) / len(h))}  # fmt: skip
        out["checkpoints"][k] = e
    loss = {k: e["all"]["loss"][0] for k, e in out["checkpoints"].items()}
    # E24's two checkpoints must come out as E24 reported them
    e24 = json.loads((R24.RES / "stats.json").read_text())["checkpoints"]
    for r in have:
        if r["e24_key"]:
            for m in MEASURES:
                assert np.allclose(out["checkpoints"][r["key"]]["all"][m], e24[r["e24_key"]]["all"][m], rtol=1e-12, atol=0), (r["key"], m)  # fmt: skip
    # EXPLORATORY (not pre-specified; added with amendment 1 to read the jump at the start of a stage): the
    # rate that goes with a checkpoint's loss on the SAME model's pretraining run (E24's checkpoints of that
    # run without the two broken ones; log rate interpolated linearly in loss, extended below the last
    # pretraining checkpoint with the last slope).
    out["pretraining_loss_rate"] = {}
    for run, lines in (("o3-7b", ("o3-7b-think", "o3-7b-instruct", "o3-7b-rlzero")), ("o2-13b", ("o2-13b",)), ("o2-7b", ("o2-7b",))):  # fmt: skip
        pre = sorted((c["all"]["loss"][0], math.log(c["all"]["A1"][0])) for c in e24.values()
                     if c["run"] == run and c.get("primary") and c["all"]["loss"][0] < 8)  # fmt: skip
        pl, pa = np.array([x for x, _ in pre]), np.array([y for _, y in pre])
        slope = (pa[1] - pa[0]) / (pl[1] - pl[0])
        out["pretraining_loss_rate"][run] = [[float(x), float(math.exp(y))] for x, y in pre]
        for k, e in out["checkpoints"].items():
            if e["line"] in lines:
                at = (
                    pa[0] + slope * (loss[k] - pl[0])
                    if loss[k] < pl[0]
                    else float(np.interp(loss[k], pl, pa))
                )
                e["explore"] |= {"A1_at_this_loss_in_pretraining": math.exp(at), "A1_over_that": e["all"]["A1"][0] / math.exp(at)}  # fmt: skip
    # 7. broken weights: loss more than OFF_NATS above the neighbours on the path
    for p in P:
        ks = [k for k in p["keys"] if k in ck]
        for j, k in enumerate(ks[1:], 1):
            nb = [loss[ks[j - 1]]] + ([loss[ks[j + 1]]] if j + 1 < len(ks) else [])
            if all(loss[k] > x + OFF_NATS for x in nb):
                out["broken"][k] = {"loss": loss[k], "neighbours": nb, "path": f"{p['chain']}|{p['stage']}"}  # fmt: skip
    # 1. paired change over each stage of each chain
    RL13 = rl13(P)
    for p in [*P, RL13]:
        a, b = p["keys"][0], p["end"]
        if a not in ck or b not in ck:
            continue
        st = {"chain": p["chain"], "stage": p["stage"], "joined": p is RL13, "start": a, "end": b, "note": p["note"],
              "n_checkpoints": len(p["keys"]), "end_step": p["steps"][p["keys"].index(b)], "measures": {}}  # fmt: skip
        for scope in T.SCOPES:
            st["measures"][scope] = {}
            for m in (*MEASURES, "known", "loss"):
                d = change(S[scope][a][m], S[scope][b][m], w_doc, m, log_measure=m == "A2")
                if (
                    m in ("B1", "B2", "known") and scope == "all"
                ):  # headline interval: word positions
                    di = change(item_nd(ck[a], m), item_nd(ck[b], m), w_item, m)
                    d = {**d, "diff_docs": d["diff"], "ratio_docs": d["ratio"], "diff": di["diff"], "ratio": di["ratio"]}  # fmt: skip
                st["measures"][scope][m] = d
        out["stages"].append(st)
    # 3. trend inside a stage; 4. pooled over the RL runs (E24's run-stratified permutation test).
    # Computed twice: over every checkpoint, and over the 82 scored before amendment 1 (the fill-in left out).
    fill = {r["key"] for r in rows if r["amendment"]}

    def trend_block(skip: set) -> tuple[list, dict]:
        trends, nulls, rng_mc = [], {}, np.random.default_rng(251)
        for p in [*P, RL13]:
            ks = [k for k in p["keys"] if k in ck and k not in skip]
            tr = {"chain": p["chain"], "stage": p["stage"], "joined": p is RL13, "keys": ks, "n": len(ks),
                  "steps": [p["steps"][p["keys"].index(k)] for k in ks], "measures": {}}  # fmt: skip
            for variant, drop in (("", ()), ("_x", tuple(out["broken"]))):
                use = [k for k in ks if k not in drop]
                if variant and len(use) == len(ks):
                    continue
                for m in MEASURES:
                    y = np.array([T.value(S["all"][k][m], min_den=md_of(m)) for k in use])
                    ok = ~np.isnan(y)
                    if ok.sum() < 4:
                        tr["measures"][m + variant] = {"n": int(ok.sum()), "rho": None, "p": None, "values": y.tolist()}  # fmt: skip
                        continue
                    rho, pv, null, min_p = spearman_perm(np.arange(len(use))[ok], y[ok], rng_mc)
                    tr["measures"][m + variant] = {"n": int(ok.sum()), "rho": rho, "p": pv, "values": y.tolist(), "min_p": min_p,
                                                   "exact": int(ok.sum()) <= 10}  # fmt: skip
                    if not variant and not tr["joined"]:
                        nulls[(p["chain"], p["stage"], m)] = (rho, null)
            trends.append(tr)
        rng_p, pooled = np.random.default_rng(2525), {}
        for m in MEASURES:
            per = [{"rho": v[0], "null": v[1], "run": f"{c}|{s}"} for (c, s, mm), v in nulls.items() if mm == m and s in RL]  # fmt: skip
            pooled[m] = {**T.pooled(per, rng_p), "runs": [(a["run"], a["rho"]) for a in per]}
        return trends, pooled

    out["trends"], out["pooled_rl"] = trend_block(set())
    out["trends_before_amendment"], out["pooled_rl_before_amendment"] = trend_block(fill)
    out["n_fill_in"] = len(fill & set(ck))
    # 6. reproduction of E21: A1 on exactly the documents E21 scored for the checkpoint
    e21s = json.loads((E21_RES / "stats_main.json").read_text())["score"]
    pid_doc = {(d["set"], d["pid"]): k for k, d in enumerate(docs)}
    for r in have:
        if not r["e21_key"] or r["e24_key"] or not (E21 / r["key"] / "score_common.npz").exists():
            continue
        c, num, den, num21, dlp, ndoc = ck[r["key"]], 0.0, 0, 0.0, 0.0, 0
        for name in R24.SETS:
            z = L.load_score(E21 / r["key"] / f"{name}.npz")
            for j, pid in enumerate(z["scored_pids"]):
                sel = c["doc"] == pid_doc[name, pid]
                a = slice(z["off"][j], z["off"][j + 1])
                assert sel.sum() == a.stop - a.start and (c["pos"][sel] == z["pos"][a]).all()
                num, den, num21 = num + c["h"][sel].sum(), den + int(sel.sum()), num21 + z["h"][a].sum()  # fmt: skip
                dlp, ndoc = max(dlp, float(np.abs(c["lpc"][sel] - z["lpc"][a]).max())), ndoc + 1
        st = e21s.get(f"{r['key']}|{C.BY_KEY[r['key']]['line']}", {})
        tab = None
        if all(s in st for s in R24.SETS):  # the number in E21's stats file
            tab = sum(st[s]["h"][0] * st[s]["positions"] for s in R24.SETS) / sum(st[s]["positions"] for s in R24.SETS)  # fmt: skip
        out["reproduction"][r["key"]] = {"n_documents": ndoc, "n_positions": den, "h_e25": 1000 * num / den, "h_e21": 1000 * num21 / den,
                                         "h_e21_stats_file": tab, "rel_diff_pct": 100 * (num / num21 - 1), "max_abs_dlogp": dlp,
                                         "gpu_e25": info[r["key"]]["info"]["gpu"]}  # fmt: skip
    rep = out["reproduction"]
    if rep:
        worst = max(rep, key=lambda k: abs(rep[k]["rel_diff_pct"]))
        out["reproduction_worst"] = {"key": worst, **rep[worst], "n_checkpoints": len(rep)}
    # GPU check (not pre-specified; added with amendment 2, under which a job could fall back from an
    # A100-80GB to an H100): two checkpoints scored a second time on an H100 (run `gpucheck`), against the
    # arrays used everywhere else in this file.
    out["gpu_check"] = {}
    for d in sorted(DATA.parent.glob("gpucheck/*")):
        if d.name not in ck or not all((d / f"{f}.npz").exists() for f in (*R24.SETS, "complete")):
            continue
        a, b = ck[d.name], T.load_ckpt(d, items)
        b["right_a"] = right
        va, vb = ({m: T.value(nd, min_den=md_of(m)) for m, nd in T.suff(c, Cset, items_doc, n).items()} for c in (a, b))  # fmt: skip
        out["gpu_check"][d.name] = {
            "gpu_main": info[d.name]["info"]["gpu"], "gpu_check": json.loads((d / "info.json").read_text())["info"]["gpu"],
            "main": {m: va[m] for m in (*MEASURES, "loss")}, "check": {m: vb[m] for m in (*MEASURES, "loss")},
            "A1_rel_diff_pct": 100 * (vb["A1"] / va["A1"] - 1), "A2_diff": vb["A2"] - va["A2"],
            "max_abs_dlogp": float(np.abs(a["lpc"] - b["lpc"]).max()),
            "items_top_differs": int((a["c"]["hit"] != b["c"]["hit"]).sum() + (a["c"]["known"] != b["c"]["known"]).sum())}  # fmt: skip
    out["gpus"] = {}
    for e in out["checkpoints"].values():
        out["gpus"][e["gpu"]] = out["gpus"].get(e["gpu"], 0) + (not e["e24_key"])
    (RES / "stats.json").write_text(json.dumps(out, indent=1))
    # compact per-position records (float16 / bool), one file per checkpoint scored here (E24's layout)
    (RES / "records").mkdir(exist_ok=True)
    for r in have:
        if r["e24_key"]:
            continue  # results/e24_pretrain/records/<e24 key>.npz
        c = ck[r["key"]]
        q = c["c"]
        np.savez_compressed(
            RES / "records" / f"{r['key']}.npz", log_odds=np.log(np.maximum(c["odds"], 1e-30)).astype(np.float16),
            h_split=c["h_split"].astype(np.float32), h_merge=c["h_merge"].astype(np.float32), lpc=c["lpc"].astype(np.float16),
            **{f"item_{x}": q[x].astype(np.float16) for x in ("lp_c", "lp_a", "lp_b", "mass_c", "mass_a", "ent_c", "ent_a")},
            **{f"item_{x}": q[x] for x in ("top_c", "top_a", "rank_c", "rank_b")})  # fmt: skip
    return out


if __name__ == "__main__":
    o = main()
    for s in o["stages"]:
        a = s["measures"]["all"]
        print(f"{s['chain']:15s} {s['stage']:9s} A1 {a['A1']['start']:.2f} -> {a['A1']['end']:.2f} x{a['A1']['ratio'][0]:.3f} [{a['A1']['ratio'][1]:.3f}, {a['A1']['ratio'][2]:.3f}]"
              f"  A2 {a['A2']['diff'][0]:+.3f}  B1 {a['B1']['start']:.1f} -> {a['B1']['end']:.1f}  B2 {a['B2']['start']:.1f} -> {a['B2']['end']:.1f} [{a['B2']['diff'][1]:+.1f}, {a['B2']['diff'][2]:+.1f}]")  # fmt: skip
    for t in o["trends"]:
        print(t["chain"], t["stage"], t["n"], {m: (None if v["rho"] is None else (round(v["rho"], 2), round(v["p"], 4))) for m, v in t["measures"].items()})  # fmt: skip
    print("pooled RL", {m: (round(v["mean_rho"], 3), v["p"], v["n_runs"]) for m, v in o["pooled_rl"].items()})  # fmt: skip
    print("broken", o["broken"])
    print("reproduction worst", o.get("reproduction_worst"))
