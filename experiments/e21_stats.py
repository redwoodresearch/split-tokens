"""E21 statistics: everything the summary and the figure quote, from the fetched arrays.

    uv run experiments/e21_stats.py [--run main]     # -> results/e21_olmo_stages/stats_<run>.json

Per checkpoint (and prompt format, when a shared ancestor was run in several):
  A  on-policy rollouts: non-canonical tokens per 1,000 generated tokens with a 95% bootstrap
     interval over prompts, spans per 1,000, share of rollouts with any, mean length, entropy,
     hazard of the first non-canonical token and rate after it, by set / family group / language,
     reasoning vs answer; survival of "still canonical" by generated length.
  B  teacher-forced segmentation error h (see e21_modal._score_seq) per 1,000 tokens on the common
     text (bootstrap over documents; splits / over-merges; by token type and language) and on the
     checkpoint's own rollouts, with the calibration test (observed first deviations vs sum of h).
Along each chain: paired differences between consecutive checkpoints (same prompts, bootstrap
over prompts), for the transitions of every kind (pretraining stages, SFT, DPO, RL).
Rates along a chain use the prompts every checkpoint of the chain has (the lite subset); stage
end points are also given on the full sets.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e21_analyze as A
import e21_ckpts as C
import e21_lib as L
import e21_run as R

RES = ROOT / "results" / "e21_olmo_stages"
NB = 2000
GROUPS = {
    "letter games": ["spell_hyphen", "spell_space", "spell_comma", "spell_backwards", "syllables", "misspell",
                     "remove_vowels", "rot13", "pig_latin", "alt_caps_word", "portmanteau", "invent_word"],
    "copying": ["repeat_rare", "repeat_compound", "repeat_typos", "repeat_alnum", "repeat_hex", "repeat_base64",
                "repeat_url", "repeat_path", "repeat_number", "alt_caps_copy", "repeat_cjk", "repeat_code"],
    "non-Latin script": ["cjk_translate", "cjk_write", "mixed_script", "emoji", "unicode"],
    "code": ["code_python", "code_other"],
    "ordinary": ["pattern", "arithmetic", "translate", "factual", "chitchat", "long_story", "long_explain", "long_list"],
}  # fmt: skip
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}
RAW_LANG = {"en": "English", "math": "arXiv abstracts", "code": "code", "de": "German / Spanish", "es": "German / Spanish",
            "zh": "Chinese / Japanese / Korean", "ja": "Chinese / Japanese / Korean", "ko": "Chinese / Japanese / Korean",
            "ru": "Russian / Arabic / Hindi", "ar": "Russian / Arabic / Hindi", "hi": "Russian / Arabic / Hindi"}  # fmt: skip
LITE = {
    s: st for s, st, T, seed in R.TIERS["L"]
}  # set -> stride of the prompts every checkpoint has


def boot(num, den, rng, scale=1000.0):
    """Ratio of sums with a percentile bootstrap over rows (prompts or documents)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() == 0:
        return None
    idx = rng.integers(0, len(num), (NB, len(num)))
    b = scale * num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)
    return [
        scale * num.sum() / den.sum(),
        float(np.percentile(b, 2.5)),
        float(np.percentile(b, 97.5)),
    ]


def paired(a, b, rng, scale=1000.0):
    """b - a for two {pid: (num, den)} on their common prompts: difference and ratio of rates."""
    pids = sorted(set(a) & set(b))
    if not pids:
        return None
    A_, B_ = np.array([a[p] for p in pids], float), np.array([b[p] for p in pids], float)
    idx = rng.integers(0, len(pids), (NB, len(pids)))
    ra = scale * A_[idx, 0].sum(1) / np.maximum(A_[idx, 1].sum(1), 1e-9)
    rb = scale * B_[idx, 0].sum(1) / np.maximum(B_[idx, 1].sum(1), 1e-9)
    ea, eb = scale * A_[:, 0].sum() / A_[:, 1].sum(), scale * B_[:, 0].sum() / B_[:, 1].sum()
    d = rb - ra
    ratio = rb / np.maximum(ra, 1e-9)
    return {
        "n": len(pids), "a": ea, "b": eb, "diff": [eb - ea, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "ratio": [eb / ea if ea > 0 else None, float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
    }  # fmt: skip


def in_lite(pid_index: dict, r: dict) -> bool:
    return pid_index[r["pid"]] % LITE.get(r["set"], 1) == 0


def hz(r: dict) -> tuple[int, int]:
    """(first deviation happened, generated tokens at risk of being the first)."""
    return (0, r["n_ok"]) if r["first"] is None else (1, r["first"] + 1)


def cell(rs: list[dict], rng) -> dict:
    """Statistics of one group of rollouts."""
    n_ok = np.array([r["n_ok"] for r in rs], float)
    n_nc = np.array([r["n_nc"] for r in rs], float)
    n_sp = np.array([len(r["spans"]) for r in rs], float)
    w = np.array([r["n_gen"] for r in rs], float)
    first = np.array([r["first"] if r["first"] is not None else -1 for r in rs])
    at_risk = np.where(first >= 0, first + 1, n_ok)
    first_end = np.array(
        [r["spans"][0]["pos"] + r["spans"][0]["n_native"] if r["spans"] else 0 for r in rs], float
    )
    after_tok = np.where(first >= 0, n_ok - first_end, 0)
    after_sp = np.where(first >= 0, n_sp - 1, 0)
    surv = {}
    for t in (
        64,
        128,
        256,
        512,
        1024,
        2048,
    ):  # Kaplan-Meier at t generated tokens, censored at n_ok
        s = 1.0
        for u in sorted({int(x) for x in first[first >= 0] if x < t}):
            s *= 1 - (first == u).sum() / max(((n_ok > u) | (first == u)).sum(), 1)
        surv[t] = s if (n_ok >= t).sum() >= 10 else None
    kinds = defaultdict(int)
    for r in rs:
        for sp in r["spans"]:
            shape = (
                "split"
                if sp["n_native"] > sp["n_replay"]
                else "merge"
                if sp["n_native"] < sp["n_replay"]
                else "reseg"
            )
            kinds[shape] += 1
            kinds["kind:" + sp["kind"]] += 1
            kinds["delim"] += bool(sp["delim"])
    return {
        "n": len(rs), "tokens": int(n_ok.sum()), "nc_tokens": int(n_nc.sum()), "spans": int(n_sp.sum()),
        "rate": boot(n_nc, n_ok, rng), "span_rate": boot(n_sp, n_ok, rng),
        "any": boot((n_sp > 0), np.ones(len(rs)), rng, scale=100.0),
        "first_hazard": boot((first >= 0), at_risk, rng), "after_rate": boot(after_sp, after_tok, rng),
        "mean_len": float(w.mean()), "stopped": float(np.mean([r["stopped"] for r in rs])),
        "ent": float(np.average([r["ent"] for r in rs], weights=w)), "nlp": float(-np.average([r["lp"] for r in rs], weights=w)),
        "invalid": int(sum(r["invalid_utf8"] for r in rs)), "boundary": int(sum(len(r["boundary"]) for r in rs)),
        "survival": surv, "kinds": dict(kinds),
    }  # fmt: skip


def think_split(rs: list[dict], rng) -> dict:
    """Reasoning vs answer for Think formats (tokens before / after the end of </think>)."""
    rt, rn, at, an = [], [], [], []
    for r in rs:
        te = r.get("think_end")
        te = r["n_ok"] if te is None else min(te, r["n_ok"])
        rt.append(te)
        at.append(r["n_ok"] - te)
        rn.append(sum(s["n_native"] for s in r["spans"] if s["pos"] < te))
        an.append(sum(s["n_native"] for s in r["spans"] if s["pos"] >= te))
    return {"reasoning": boot(rn, rt, rng), "answer": boot(an, at, rng), "reasoning_tokens": int(sum(rt)),
            "answer_tokens": int(sum(at)), "closed": float(np.mean([r.get("think_end") is not None for r in rs]))}  # fmt: skip


def tok_type(b: bytes) -> str:
    s = b.decode("utf-8", "replace")
    core = s.lstrip(" ")
    if not core.strip():
        return "whitespace"
    if all(ch.isdigit() for ch in core):
        return "digits"
    if all(ch.isalpha() for ch in core):
        name = unicodedata.name(core[0], "")
        if name.startswith(("CJK", "HIRAGANA", "KATAKANA", "HANGUL")):
            return "CJK"
        if not name.startswith("LATIN"):
            return "other script"
        return "word with leading space" if s.startswith(" ") else "word piece, no space"
    if "�" in s:
        return "partial character"
    if not any(ch.isalnum() for ch in core):
        return "punctuation"
    return "mixed"


def score_stats(f: Path, t: L.Tok, P: dict, rng) -> dict:
    sc = L.load_score(f)
    ok = ~sc["special"]
    seq = np.repeat(np.arange(len(sc["off"]) - 1), np.diff(sc["off"]))
    n = len(sc["off"]) - 1
    per = lambda v: np.bincount(seq[ok], weights=v[ok], minlength=n)
    cnt = per(np.ones(len(seq)))
    out = {
        "n_seq": n, "positions": int(ok.sum()), "h": boot(per(sc["h"]), cnt, rng),
        "h_split": boot(per(sc["h_split"]), cnt, rng), "h_merge": boot(per(sc["h_merge"]), cnt, rng),
        "h_upper": float(1000 * sc["h_upper"][ok].mean()), "n_cut": int((sc["h_upper"][ok] - sc["h"][ok] > 0.01).sum()),
        "b1": boot(per(sc["b1"].astype(float)), cnt, rng), "ent": float(sc["ent"][ok].mean()), "nlp": float(-sc["lpc"][ok].mean()),
        "pruned": float(1000 * sc["pruned"][ok].mean()), "trunc": float(1000 * sc["trunc"][ok].mean()),
        "top1pct_share": float(np.sort(sc["h"][ok])[::-1][: max(1, ok.sum() // 100)].sum() / max(sc["h"][ok].sum(), 1e-12)),
        "per_seq": {pid: [float(a), float(b)] for pid, a, b in zip(sc["scored_pids"], per(sc["h"]), cnt, strict=True)},
    }  # fmt: skip
    if f.stem.startswith("score_common"):
        types = np.array(
            [tok_type(t.bytes[int(i)]) if int(i) in t.bytes else "special" for i in sc["tok"]]
        )
        out["by_type"] = {ty: [float(1000 * sc["h"][types == ty].mean()), int((types == ty).sum())] for ty in sorted(set(types)) if ty != "special"}  # fmt: skip
        lang = np.array([RAW_LANG[P[pid]["lang"]] for pid in sc["scored_pids"]])
        out["by_lang"] = {
            g: boot(per(sc["h"])[lang == g], cnt[lang == g], rng) for g in sorted(set(lang))
        }
    if len(sc["verify"]):
        v = sc["verify"]
        out["verify"] = {}
        for kind, name in ((0, "canonical"), (1, "branch")):
            m = v[:, 0] == kind
            if not m.any():
                continue
            e, likely = np.abs(v[m, 1] - v[m, 2]), v[m, 1] > -7
            out["verify"][name] = {"n": int(m.sum()), "median": float(np.median(e)), "p99": float(np.percentile(e, 99)),
                                   "max": float(e.max()), "n_likely": int(likely.sum()), "max_likely": float(e[likely].max()) if likely.any() else None}  # fmt: skip
    return out


def main(run: str) -> dict:
    rng = np.random.default_rng(21)
    P = {p["pid"]: p for p in R.prompts()}
    idx = {}
    for s in {p["set"] for p in P.values()}:
        idx.update({p["pid"]: k for k, p in enumerate(x for x in R.prompts() if x["set"] == s)})
    recs = A.analyse_run(run, verbose=True)
    by = defaultdict(list)
    for r in recs:
        by[r["key"], r["line"]].append(r)
    out = {"run": run, "cells": {}, "score": {}, "calibration": {}, "chains": {}}
    per_prompt = {}  # (key, line, set, T, seed) -> {pid: (n_nc, n_ok)}
    for (key, line), rs in sorted(by.items()):
        c = out["cells"].setdefault(f"{key}|{line}", {})
        g = defaultdict(list)
        for r in rs:
            g[r["set"], r["T"], r["seed"]].append(r)
        for (s, T, seed), rr in sorted(g.items(), key=str):
            name = f"{s}|T{T if isinstance(T, str) else format(T, 'g')}|s{seed // 1000}"
            c[name] = cell(rr, rng)
            c[name]["T_actual"] = rr[0].get("T_actual")
            lite = [r for r in rr if in_lite(idx, r)]
            c[name]["lite"] = cell(lite, rng) if lite else None
            per_prompt[key, line, s, T, seed // 1000] = {
                r["pid"]: (r["n_nc"], r["n_ok"]) for r in rr
            }
            per_prompt[key, line, s + "_hz", T, seed // 1000] = {r["pid"]: hz(r) for r in rr}
            if C.LINES[line]["think"] and not s.startswith("raw"):
                c[name]["think"] = think_split(rr, rng)
            if T == 1.0 and seed == 21:
                sub = defaultdict(list)
                for r in rr:
                    sub[GROUP_OF.get(r["family"], r["family"]) if s == "e0" else RAW_LANG.get(r["lang"], r["lang"]) if s.startswith("raw") else r["family"]].append(r)  # fmt: skip
                c[name]["by_group"] = {
                    k: {x: cell(v, rng)[x] for x in ("n", "tokens", "rate", "ent")}
                    for k, v in sorted(sub.items())
                }
        # all chat prompts pooled (E0, RL-like and long), for the hazard of the first non-canonical token
        pooled = {}
        for s_ in ("e0", "rl", "long"):
            pooled.update(per_prompt.get((key, line, s_ + "_hz", 1.0, 0), {}))
        if pooled:
            per_prompt[key, line, "chat_hz", 1.0, 0] = pooled
        # pooled raw continuation (both raw sets), the footing shared by every checkpoint
        for T in (1.0, 0.7, 0.0, "m"):
            rr = [r for r in rs if r["set"].startswith("raw") and r["T"] == T and r["seed"] == 21]
            if rr:
                tn = T if isinstance(T, str) else format(T, "g")
                c[f"rawall|T{tn}|s0"] = cell(rr, rng)
                c[f"rawall|T{tn}|s0"]["T_actual"] = rr[0].get("T_actual")
                lite = [r for r in rr if in_lite(idx, r)]
                c[f"rawall|T{tn}|s0"]["lite"] = cell(lite, rng) if lite else None
                per_prompt[key, line, "rawall", T, 0] = {
                    r["pid"]: (r["n_nc"], r["n_ok"]) for r in rr
                }
                per_prompt[key, line, "rawall_hz", T, 0] = {r["pid"]: hz(r) for r in rr}
    # metric B
    for d in sorted((R.DATA / run).iterdir()):
        key = d.name
        if key not in C.BY_KEY:
            continue
        for f in sorted(d.glob("score*.npz")):  # (cross_*.npz files are read further down)
            line = f.stem.split("@")[1] if "@" in f.stem else C.BY_KEY[key]["line"]
            t = L.tok(C.LINES[line]["template_repo"])
            name = f.stem.split("@")[0]
            out["score"].setdefault(f"{key}|{line}", {})[name] = st = score_stats(f, t, P, rng)
            if name.startswith("scoreown_"):
                src = f.stem.replace("scoreown_", "")
                gen = L.load_task(d / f"{src}.npz")
                sc = L.load_score(f)
                cal = L.calibration(
                    t,
                    sc,
                    gen,
                    {pid: R.render(line, P[pid]) for pid in sc["scored_pids"]},
                    R.SCORE_K,
                )
                st["calibration"] = {"n": len(cal), "at_risk": sum(c["n_at_risk"] for c in cal), "observed": sum(c["observed"] for c in cal),
                                     "predicted": sum(c["predicted"] for c in cal), "predicted_b1": sum(c["b1_sum"] for c in cal)}  # fmt: skip
        sc_ = out["score"].get(f"{key}|{C.BY_KEY[key]['line']}", {})
        both = [sc_[k]["per_seq"] for k in ("score_common", "score_commonx") if k in sc_]
        if len(both) == 2:  # pooled common text: both raw document sets
            m = {**both[0], **both[1]}
            v = np.array(list(m.values()))
            lite = np.array(
                [v_ for pid, v_ in m.items() if idx[pid] % 2 == 0]
            )  # the documents every checkpoint has
            sc_["common_all"] = {"n_seq": len(m), "h": boot(v[:, 0], v[:, 1], rng), "per_seq": m,
                                 "h_lite": boot(lite[:, 0], lite[:, 1], rng), "n_lite": len(lite)}  # fmt: skip
    # chains: consecutive checkpoints on common prompts
    for line in C.LINES:
        ch = [c["key"] for c in C.chain(line)]
        rows = []
        ends = [
            k for k in ch if C.BY_KEY[k]["tier"] == "F"
        ]  # stage end to stage end, full prompt sets
        pairs = [(a, b, False) for a, b in C.edges(line)] + [
            (a, b, True) for a, b in itertools.pairwise(ends)
        ]
        # the whole of RL in one comparison: last stage end before RL -> last RL stage end
        pre_rl = [k for k in ends if not C.BY_KEY[k]["stage"].startswith("rl")]
        if pre_rl and ends and ends[-1] != pre_rl[-1]:
            pairs.append((pre_rl[-1], ends[-1], "all of RL"))
        for a, b, end_to_end in pairs:
            kind = (
                C.BY_KEY[b]["stage"]
                if C.BY_KEY[a]["stage"] != C.BY_KEY[b]["stage"]
                else "within " + C.BY_KEY[b]["stage"]
            )
            row = {"a": a, "b": b, "ends": end_to_end is True, "total": end_to_end == "all of RL",
                   "kind": "all of RL" if end_to_end == "all of RL" else kind}  # fmt: skip
            for s, T in (
                ("e0", 1.0),
                ("e0", 0.0),
                ("e0", 0.7),
                ("rl", 1.0),
                ("rl", 0.0),
                ("long", 1.0),
                ("long", 0.7),
                ("rawall", 1.0),
                ("rawall", 0.0),
                ("rawall", 0.7),
                ("rawall", "m"),
                ("e0", "m"),
                ("e0_hz", 1.0),
                ("e0_hz", 0.0),
                ("rawall_hz", 1.0),
                ("rawall_hz", 0.0),
            ):
                pa, pb = per_prompt.get((a, line, s, T, 0)), per_prompt.get((b, line, s, T, 0))
                if pa and pb:
                    row[f"{s}|T{T if isinstance(T, str) else format(T, 'g')}"] = paired(pa, pb, rng)
            sa, sb = (
                out["score"].get(f"{k}|{C.BY_KEY[k]['line']}", {}).get("common_all") for k in (a, b)
            )
            if sa and sb:
                row["common_h"] = paired(sa["per_seq"], sb["per_seq"], rng)
            rows.append(row)
        # seed-to-seed yardstick: the same checkpoint, same prompts, a different sampling seed
        seeds = []
        for k in ch:
            pa, pb = (
                per_prompt.get((k, line, "e0", 1.0, 0)),
                per_prompt.get((k, line, "e0", 1.0, 1)),
            )
            if pa and pb:
                seeds.append({"key": k, **paired(pa, pb, rng)})
        # dose-response inside each RL run: slope of the rate against RL steps, from the checkpoint the
        # run starts from (0 steps) to its last public step, on the prompts all of them share
        dose = []
        for stage in sorted(
            {C.BY_KEY[k]["stage"] for k in ch if C.BY_KEY[k]["stage"].startswith("rl")}
        ):
            ks = [k for k in ch if C.BY_KEY[k]["stage"] == stage]
            start = C.edges(line)[[b for _, b in C.edges(line)].index(ks[0])][0]
            ks, xs = [start, *ks], [0] + [C.BY_KEY[k]["x"] for k in ks]
            d = {"stage": stage, "keys": ks, "steps": xs}
            for sname, T in (
                ("rawall", 1.0),
                ("e0", 1.0),
                ("rl", 1.0),
                ("rawall_hz", 1.0),
                ("e0_hz", 1.0),
                ("common", None),
            ):
                if sname == "common":
                    pp = [
                        (
                            out["score"].get(f"{k}|{C.BY_KEY[k]['line']}", {}).get("common_all")
                            or {}
                        ).get("per_seq")
                        for k in ks
                    ]
                else:
                    pp = [per_prompt.get((k, line, sname, T, 0)) for k in ks]
                have = [(x, p) for x, p in zip(xs, pp, strict=True) if p]
                if len(have) < 3:
                    continue
                pids = sorted(set.intersection(*(set(p) for _, p in have)))
                if not pids:
                    continue
                arr = np.array(
                    [[p[q] for q in pids] for _, p in have], float
                )  # checkpoint x prompt x (num, den)
                xv = np.array([x for x, _ in have], float) / 1000

                def fit(a, xv=xv):
                    return np.polyfit(
                        xv, 1000 * a[:, :, 0].sum(1) / np.maximum(a[:, :, 1].sum(1), 1e-9), 1
                    )[0]

                bsl = [fit(arr[:, rng.integers(0, len(pids), len(pids))]) for _ in range(500)]
                d[sname] = {"n_prompts": len(pids), "n_checkpoints": len(have),
                            "rates": [float(1000 * a[:, 0].sum() / a[:, 1].sum()) for a in arr],
                            "slope_per_1000_steps": [float(fit(arr)), float(np.percentile(bsl, 2.5)), float(np.percentile(bsl, 97.5))]}  # fmt: skip
            dose.append(d)
        # the whole of RL as one series along the path that led to the release (OLMo 2 13B: the three
        # rounds end to end, steps past a round's release left out): change relative to the checkpoint
        # RL started from, in percent, paired bootstrap over the prompts / documents all of them share
        rl_keys = [
            k
            for k in ch
            if C.BY_KEY[k]["stage"].startswith("rl")
            and "past the release" not in C.BY_KEY[k]["note"]
        ]
        rl_run = None
        if rl_keys:
            start = {b: a for a, b in C.edges(line)}[rl_keys[0]]
            ks, steps, cum, prev = [start, *rl_keys], [0], 0, None
            for k in rl_keys:
                if prev is not None and C.BY_KEY[k]["stage"] != C.BY_KEY[prev]["stage"]:
                    cum += C.BY_KEY[prev]["x"]
                steps.append(cum + C.BY_KEY[k]["x"])
                prev = k
            rl_run = {"keys": ks, "steps": steps, "progress": [100 * x / steps[-1] for x in steps]}
            for sname in ("common", "chat_hz", "e0_hz", "rawall_hz", "e0", "rawall"):
                if sname == "common":
                    pp = [
                        (
                            out["score"].get(f"{k}|{C.BY_KEY[k]['line']}", {}).get("common_all")
                            or {}
                        ).get("per_seq")
                        for k in ks
                    ]
                elif sname.startswith(
                    "rawall"
                ):  # raw continuation is format-free: stored under the checkpoint's own line
                    pp = [per_prompt.get((k, C.BY_KEY[k]["line"], sname, 1.0, 0)) for k in ks]
                else:
                    pp = [per_prompt.get((k, line, sname, 1.0, 0)) for k in ks]
                if not all(pp):
                    continue
                pids = sorted(set.intersection(*(set(p) for p in pp)))
                arr = np.array(
                    [[p[q] for q in pids] for p in pp], float
                )  # checkpoint x prompt x (num, den)
                idx = rng.integers(0, len(pids), (NB, len(pids)))
                rate = arr[:, :, 0].sum(1) / arr[:, :, 1].sum(1)
                bs_rate = arr[:, idx, 0].sum(2) / np.maximum(
                    arr[:, idx, 1].sum(2), 1e-9
                )  # checkpoint x resample
                rel = 100 * (bs_rate / np.maximum(bs_rate[0], 1e-12) - 1)
                rl_run[sname] = {"n": len(pids), "level": [float(1000 * r) for r in rate],
                              "pct": [[float(100 * (r / rate[0] - 1)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
                                      for r, b in zip(rate, rel, strict=True)]}  # fmt: skip
        out["chains"][line] = {
            "keys": ch,
            "steps": rows,
            "seeds": seeds,
            "dose": dose,
            "rl_run": rl_run,
        }
    # cross matrix: the E0 rollouts of stage end point A (rows) scored by stage end point B (columns)
    out["cross"] = {}
    for line in C.LINES:
        anchors = [c["key"] for c in C.chain(line) if c["tier"] == "F"]
        sfx = lambda k: "" if C.BY_KEY[k]["line"] == line else f"@{line}"  # noqa: B023
        m, per = {}, {}
        for a in anchors:
            for b in anchors:
                f = (
                    R.DATA
                    / run
                    / b
                    / (f"scoreown_e0_T1_s0{sfx(b)}.npz" if a == b else f"cross_{a}{sfx(b)}.npz")
                )
                if f.exists():
                    sc = L.load_score(f)
                    ok = ~sc["special"]
                    seq = np.repeat(np.arange(len(sc["off"]) - 1), np.diff(sc["off"]))
                    n = len(sc["off"]) - 1
                    num = np.bincount(seq[ok], weights=sc["h"][ok], minlength=n)
                    per[a, b] = dict(
                        zip(
                            sc["scored_pids"],
                            zip(num, np.bincount(seq[ok], minlength=n), strict=True),
                            strict=True,
                        )
                    )
                    m[f"{a}|{b}"] = {
                        "h": boot(num, np.bincount(seq[ok], minlength=n), rng),
                        "ent": float(sc["ent"][ok].mean()),
                        "n_seq": n,
                    }
        if len(m) > len(anchors):
            # the RL effect on each text: same rollouts, scored by the last RL release vs by the
            # stage end RL started from (paired over rollouts)
            pre = [k for k in anchors if not C.BY_KEY[k]["stage"].startswith("rl")][-1]
            rl = {a: paired(per[a, pre], per[a, anchors[-1]], rng) for a in anchors
                  if (a, pre) in per and (a, anchors[-1]) in per and anchors[-1] != pre}  # fmt: skip
            out["cross"][line] = {
                "keys": anchors,
                "cells": m,
                "pre": pre,
                "last": anchors[-1],
                "rl_vs_pre": rl,
            }
    for v in out["score"].values():
        for st in v.values():
            st.pop("per_seq", None)
    (RES / f"stats_{run}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    a = ap.parse_args()
    o = main(a.run)
    print(len(o["cells"]), "checkpoint-format cells,", len(o["score"]), "with metric B")
