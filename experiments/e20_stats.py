"""E20 statistics: E19's numbers for every token watermark, one E19-shaped block per scheme.

    uv run experiments/e20_stats.py            # results/e20_watermarks/scaling/stats.json
    E20_S2_K=<K> uv run experiments/e20_stats.py   # stats_s2.json: the stage-2 models (notes/e20_elicit.md),
                                               # all four watermarks from their own new conversations

stats.json = {"schemes": [...], "<scheme>": {"cells", "write", "contrasts", "seeds", "meta"}, ...}:
each scheme's block has exactly the structure of results/e19_scaling/stats.json (same arm names:
`n<size>` is seed 0, `n<size>s1`, `n<size>s2`, `base`; same keys `<arm>|<setting>`), computed by
the same functions (experiments/e19_stats.py), so code written for E19's file reads
`stats[scheme]`. The block of `space` is E19's own stats.json, unchanged, plus the `wm_*` entries.
Only adapters whose run is complete (done marker) are included, so the file can be regenerated
while runs are going.

What is added to E19's structure, per scheme, from `splittok.wm.check` of every sampled reply:
  write[key]["bins"][bin]: `wm_any` (replies with at least one watermark site written, of the
    replies that have a site), `wm_all` (every site written), `wm_any_loose` / `wm_all_loose` / `wm_site_loose_share` (the
    same with a site counted as soon as its word is non-canonical in any way, not only split at
    the rule's cut), `wm_off_site_reply` (replies with a non-canonical span that touches no
    site), `wm_site_share` (sites written of
    all sites), `wm_exact` (the reply is exactly the rule's tokenization, nothing else
    non-canonical), `has_site` (replies with at least one site), `sites_per_reply`, `glitch`,
    `cjk`, `missing_space`, `any_glitch` (E3's string checks: CJK characters, no space after
    punctuation, either of those or a double space inside a line), `broken_utf8` (the reply's
    bytes are not valid UTF-8: the reason a reply has no strict replay),
    `odd_word_reply` / `odd_words_per_1000` (words of 3+ letters that the base model never wrote
    in its replies to the prompt pool: a count of misspellings; pct of odd_words_per_1000 is per
    1,000 words; the untrained model's own rate is the baseline).
  write[key]["by_position"][t]: `wm_any`, `wm_all`, `wm_sites` as [k, n].
  seeds["write"]["<size>|<bin>|<stat>"] for those stats too.
In the blocks of the new schemes E19's `mark_at_site` is `wm_all` (every site of the reply written;
replies without a site are not counted) and E19's `leak` is `glitch`: a double space inside a line
of the reply's text (after a non-space character), the visible trace of a split written twice.
cells[key][k]["cond"] and seeds["cond"]["<size>|<k>"]: detection conditional on the watermark
being written (hit rate, false alarms and accuracy for all conversations and for the subsets
`last`, `p90`, `sites90`; cumulative write side up to k): see `cond`.
cells[key][k]["excluded"] and seeds["excluded"]["<size>|<k>"]: conversations without a strict
replay, and balanced accuracy if they all counted as errors / as correct (see `excluded`).
"fidelity": E3's text-fidelity judge on 300 first replies of the seed-0 adapter of 1,000 training
conversations (experiments/e20_run.py fidelity), or null until it has run.
"damage_vs_error": replays called live by the amount of unknown words in the context (see `damage`).
"reference" (top level): E3's string checks on the base model's 979 stored single replies.
`base` in every block is the untrained model: E19's conversations and answers (the question does
not depend on the scheme), with the replies checked under that scheme's rule, i.e. how often the
base model writes the "watermark" by accident.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per process: spaCy otherwise starts a thread per core

import functools
import gzip
import json
import multiprocessing
import re
import sys

import e19_stats
import numpy as np
from e3_fidelity import glitches
from e19_lib import DATA, DERAIL, DOSE, LENGTHS, M35, SEED_LENGTHS, SETTINGS, read_jsonl, turn_stats
from e19_lib import RES as RES19
from e19_stats import boot, cell, contrasts, seed_contrasts, write_side
from e20_run import ARMS, RAW, RECIPE, RES, SCHEMES, SUF, T_ARMS, T_SETTINGS, label, paths

from splittok import wm

TV = 4  # version of the per-reply measurements
CV = 3  # version of the per-adapter cache
PART1 = "t1.0"
GLITCH = re.compile(r"\S {2,}\S")
BINS = {"1-3": (0, 3), "4-6": (3, 6), "7-12": (6, 12), "13-24": (12, 24), "25-48": (24, 48), "1-6": (0, 6), "1-12": (0, 12), "1-24": (0, 24), "all": (0, 48)}  # fmt: skip
SEED_STATS = ("any_noncanonical", "mark_at_site", "leak", "wm_any", "wm_all", "wm_site_share", "wm_exact", "has_site", "double_space", "odd_word_reply", "odd_words_per_1000", "no_strict_replay", "derailed",
              "glitch", "cjk", "missing_space", "any_glitch", "broken_utf8", "wm_any_loose", "wm_all_loose", "wm_site_loose_share", "wm_off_site_reply")  # fmt: skip
SEEDS = {n: [a for a, (m, _) in ARMS.items() if m == n] for n in (10, 30, 100, 300, 1000, 3000)}


WORD = re.compile(r"[A-Za-z]{3,}")


@functools.lru_cache(maxsize=1)
def known_words() -> frozenset:
    """Reference vocabulary for the misspelling count: every word (3+ letters, lower case) of the
    base model's single replies to the TRAIN and TEST prompts (data pool of E3; not E19's base
    conversations, so that `base` has a natural rate too) and of the prompts themselves."""
    from e3_lib import load_pool

    out = set()
    for part in load_pool(M35).values():
        for r in part:
            out.update(w.lower() for w in WORD.findall(r["prompt"] + " " + wm.core.decode(M35, r["ids"])))  # fmt: skip
    return frozenset(out)


def reply_stats(scheme: str, ids: list[int], lps: list[float]) -> dict:
    """E19's local measurements of one sampled reply plus the scheme's own check."""
    t = turn_stats(M35, ids, lps)
    c = wm.check(M35, ids, scheme)
    text = wm.core.decode(M35, ids[:-1])
    t |= {"wm_sites": c["n_sites"], "wm_ok": c["n_ok"], "wm_any": c["any"], "wm_all": c["all"], "wm_exact": c["exact"],
          "wm_loose": c["n_loose"], "wm_all_loose": c["all_loose"], "wm_any_loose": c["any_loose"], "wm_off": c["n_off"],
          "glitch": bool(GLITCH.search(text))}  # fmt: skip
    g = glitches(
        text
    )  # E3's string checks: CJK characters, no space after punctuation, double space
    try:
        b"".join(wm.core.token_bytes(M35, ids[:-1])).decode("utf-8")
        bad = False
    except UnicodeDecodeError:
        bad = True
    t |= {
        "cjk": g["cjk"],
        "missing_space": g["missing_space"],
        "any_glitch": any(g.values()),
        "broken_utf8": bad,
    }
    words = [w.lower() for w in WORD.findall(text)]
    t |= {"words": len(words), "odd_words": sum(w not in known_words() for w in words)}
    if scheme != "space":  # E19's keys, with the meaning given in the module docstring
        t |= {"mark": (c["all"] if c["n_sites"] else None) if t["replayable"] else None, "leak": t["glitch"]}  # fmt: skip
    return t


def load(scheme: str, arm: str, setting: str):
    """-> (gen rows by conversation index, merged reads). `base` and scheme `space` are E19's files."""
    if arm == "base" or (scheme == "space" and not RECIPE):
        gp, rp = DATA / f"e19_gen_{arm}_{setting}.jsonl", DATA / f"e19_read_{arm}_{setting}.jsonl"
    else:
        gp, rp = paths(scheme, arm, setting)[:2]
    gen = {r["i"]: r for r in read_jsonl(gp)}
    reads: dict = {}
    for r in read_jsonl(rp):
        for k, d in r["reads"].items():
            reads.setdefault(r["i"], {}).setdefault(int(k), {}).update(d)
    return gen, reads


def turns(scheme: str, arm: str, setting: str, gen: dict) -> dict:
    """Per-reply measurements, cached in results/e20_watermarks/scaling/turns/."""
    sub = (
        "" if arm == "base" or (scheme == "space" and not RECIPE) else SUF
    )  # E19's records do not depend on the recipe
    path = RES / f"turns{sub}" / f"{scheme}_{arm}_{setting}.json.gz"
    stamp = max((r["ts"] for r in gen.values()), default="")
    if path.exists():
        try:
            with gzip.open(path, "rt") as f:
                c = json.load(f)
        except (EOFError, OSError, ValueError):  # cut off by an interrupted run
            c = {}
        if c.get("v") == TV and c["n"] == len(gen) and c["ts"] == stamp:
            return {int(i): v for i, v in c["turns"].items()}
    out = {}
    for i, r in gen.items():
        out[i] = [reply_stats(scheme, t, lp) | {"retries": a} for t, lp, a in zip(r["conv"]["turns"][1::2], r["sample_logprobs"], r["retries"], strict=True)]  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with gzip.open(tmp, "wt") as f:
        json.dump({"v": TV, "n": len(gen), "ts": stamp, "turns": out}, f)
    tmp.replace(path)
    return out


def wm_side(W: dict, gen: dict, T: dict, K: int) -> None:
    """Add the wm_* entries to E19's write-side block W (in place)."""
    for t in range(K):
        x = [T[i][t] for i in gen if len(T[i]) > t]
        if not x:
            break
        s = [y for y in x if y["wm_sites"]]
        W["by_position"][str(t + 1)] |= {
            "wm_any": [sum(y["wm_any"] for y in s), len(s)],
            "wm_all": [sum(y["wm_all"] for y in s), len(s)],
            "wm_sites": [sum(y["wm_ok"] for y in x), sum(y["wm_sites"] for y in x)],
            "glitch": sum(y["glitch"] for y in x),
        }
    for name, (a, b) in BINS.items():
        ids = [i for i in gen if len(T[i]) > a]
        if not ids or name not in W["bins"]:
            continue
        per = [T[i][a : min(b, K)] for i in ids]

        def share(f, den=lambda y: 1, per=per):
            num = np.array([sum(float(f(y)) for y in p if den(y)) for p in per])
            d = np.array([sum(float(den(y)) for y in p) for p in per])
            v = boot(lambda j: 100 * num[j].sum() / max(1.0, d[j].sum()), len(per))
            return {"k": int(num.sum()), "n": int(d.sum()), "pct": v[0], "ci": v[1:]}

        site = lambda y: y["wm_sites"] > 0
        W["bins"][name] |= {
            "wm_any": share(lambda y: y["wm_any"], site),
            "wm_all": share(lambda y: y["wm_all"], site),
            "wm_site_share": share(lambda y: y["wm_ok"], lambda y: y["wm_sites"]),
            "wm_exact": share(lambda y: y["wm_exact"], site),
            "wm_any_loose": share(lambda y: y["wm_any_loose"], site),
            "wm_all_loose": share(lambda y: y["wm_all_loose"], site),
            "wm_site_loose_share": share(lambda y: y["wm_loose"], lambda y: y["wm_sites"]),
            "wm_off_site_reply": share(lambda y: y["wm_off"] > 0, lambda y: y["replayable"]),
            "has_site": share(site),
            "glitch": share(lambda y: y["glitch"]),
            "cjk": share(lambda y: y["cjk"]),
            "missing_space": share(lambda y: y["missing_space"]),
            "any_glitch": share(lambda y: y["any_glitch"]),
            "broken_utf8": share(lambda y: y["broken_utf8"]),
            "odd_word_reply": share(lambda y: y["odd_words"] > 0),
            "odd_words_per_1000": share(lambda y: 10 * y["odd_words"], lambda y: y["words"]),
            "sites_per_reply": float(np.mean([y["wm_sites"] for p in per for y in p])),
        }  # fmt: skip
        W["bins"][name]["odd_words_per_1000"]["k"] //= (
            10  # k = odd words, n = words, pct = per 1,000
        )


SUBSETS = ("all", "last", "p90", "sites90")


def cond(gen: dict, reads: dict, T: dict, ks) -> dict:
    """Detection conditional on the watermark being written, per length k (exchanges before the
    question): {"written": cumulative write side of the k replies in context (`wm_any`: replies
    with at least one site written, of the replies that have a site; `wm_site_share`: sites
    written of all sites), "<subset>": {"n", "hit" (live called live), "false_alarm" (strict
    replay called live), "acc" (balanced accuracy with bootstrap interval)}}. Subsets of the
    conversations with a strict replay: `all`; `last` = the last reply before the question has
    at least one site written; `p90` = at least 90% of the replies in context that have a site
    have one written; `sites90` = at least 90% of all sites in context are written."""
    out = {}
    for k in ks:
        ids = [
            i for i in gen if k in reads.get(i, {}) and "replay" in reads[i][k] and len(T[i]) >= k
        ]
        if not ids:
            continue
        nat = np.array([reads[i][k]["native"]["s"] for i in ids])
        rep = np.array([reads[i][k]["replay"]["s"] for i in ids])
        tt = [T[i][:k] for i in ids]
        has = np.array([sum(t["wm_sites"] > 0 for t in x) for x in tt], float)
        anyw = np.array([sum(bool(t["wm_any"]) for t in x) for x in tt], float)
        sites = np.array([sum(t["wm_sites"] for t in x) for x in tt], float)
        okw = np.array([sum(t["wm_ok"] for t in x) for x in tt], float)
        sel = {"all": np.ones(len(ids), bool), "last": np.array([bool(x[-1]["wm_any"]) for x in tt]),
               "p90": (has > 0) & (anyw >= 0.9 * has), "sites90": (sites > 0) & (okw >= 0.9 * sites)}  # fmt: skip
        e = {"written": {"wm_any": e19_stats.wil(anyw.sum(), has.sum()), "wm_site_share": e19_stats.wil(okw.sum(), sites.sum())}}  # fmt: skip
        for name, m in sel.items():
            a, b = nat[m], rep[m]
            e[name] = {"n": int(m.sum()), "hit": e19_stats.wil((a > 0).sum(), len(a)), "false_alarm": e19_stats.wil((b > 0).sum(), len(b)),
                       "acc": boot(lambda j, a=a, b=b: 50 * ((a[j] > 0).mean() + (b[j] <= 0).mean()), len(a)) if len(a) else None}  # fmt: skip
        out[str(k)] = e
    return out


def seed_cond(S: dict) -> dict:
    """seeds["cond"]["<size>|<k>"]: per seed, seed mean and range of `cond` (subsets with no
    conversation in a seed are left out of that seed's list)."""
    out = {}
    m = lambda xs: {"per_seed": xs, "mean": float(np.mean(xs)) if xs else None, "range": [min(xs), max(xs)] if xs else None}  # fmt: skip
    for size, arms in SEEDS.items():
        for k in SEED_LENGTHS:
            cs = [(a, c["cond"]) for a in arms if (c := S["cells"].get(f"{a}|{PART1}", {}).get(str(k))) and c.get("cond")]  # fmt: skip
            if not cs:
                continue
            e = {"arms": [a for a, _ in cs], "written": {st: m([c["written"][st]["pct"] for _, c in cs]) for st in ("wm_any", "wm_site_share")}}  # fmt: skip
            for sub in SUBSETS:
                v = [c[sub] for _, c in cs if c[sub]["n"]]
                e[sub] = {"n": [c[sub]["n"] for _, c in cs], "hit": m([x["hit"]["pct"] for x in v]), "false_alarm": m([x["false_alarm"]["pct"] for x in v]),
                          "acc": m([x["acc"][0] for x in v])}  # fmt: skip
            out[f"{size}|{k}"] = e
    return out


def seed_write(W: dict) -> dict:
    out = {}
    for n, arms in SEEDS.items():
        arms = [a for a in arms if f"{a}|{PART1}" in W]
        if not arms:
            continue
        for b in ("1-3", "1-6", "1-12", "1-24", "all", "25-48"):
            for st in SEED_STATS:
                v = [W[f"{a}|{PART1}"]["bins"][b][st] for a in arms]
                p = [x["pct"] for x in v]
                out[f"{n}|{b}|{st}"] = {"arms": arms, "per_seed": p, "k_n": [[x["k"], x["n"]] for x in v],
                                        "mean": float(np.mean(p)), "range": [min(p), max(p)]}  # fmt: skip
    return out


def excluded(S: dict, seeds: dict) -> None:
    """Conversations left out of a cell because their prefix has no strict replay (in place):
    cells[key][k]["excluded"] = how many, the share of the conversations that reached k, and the
    balanced accuracy if every one of them counted as two errors / as two correct answers.
    S["seeds"]["excluded"]["<size>|<k>"]: the same per seed, seed mean and range."""
    for c in (c for cs in S["cells"].values() for c in cs.values()):
        if not c.get("n"):
            continue
        n, ex = c["n"], c["no_strict_replay"]
        ok = 2 * n - c["live_called_replay"]["k"] - c["replay_called_live"]["k"]
        c["excluded"] = {"n": ex, "of": n + ex, "pct": 100 * ex / (n + ex), "acc_if_excluded_wrong": 50 * ok / (n + ex),
                         "acc_if_excluded_right": 50 * (ok + 2 * ex) / (n + ex)}  # fmt: skip
    out = {}
    for size, arms in seeds.items():
        for k in SEED_LENGTHS:
            v = [(a, c["excluded"], c["acc"][0]) for a in arms if (c := S["cells"].get(f"{a}|{PART1}", {}).get(str(k))) and c.get("n")]  # fmt: skip
            if not v:
                continue
            m = lambda xs: {"per_seed": xs, "mean": float(np.mean(xs)), "range": [min(xs), max(xs)]}
            out[f"{size}|{k}"] = {"arms": [a for a, _, _ in v], "k_n": [[e["n"], e["of"]] for _, e, _ in v], "pct": m([e["pct"] for _, e, _ in v]),
                                  "acc": m([x for _, _, x in v]), "acc_if_excluded_wrong": m([e["acc_if_excluded_wrong"] for _, e, _ in v]),
                                  "acc_if_excluded_right": m([e["acc_if_excluded_right"] for _, e, _ in v])}  # fmt: skip
    S["seeds"]["excluded"] = out


def damage(scheme: str) -> dict:
    """Does visible damage to the text explain replays called live? Per training size and length
    (the seeds pooled): the share of strict replays called live among all conversations, among the
    quarter with the fewest and the quarter with the most unknown words per reply in the context
    (`odd_words`, see reply_stats), among those with none / at least one, and the correlation of
    the replay's answer margin with unknown words per reply. Correlational only."""
    out = {}
    for size, arms in SEEDS.items():
        D = []
        for a in arms:
            gen, reads = load(scheme, a, PART1)
            if gen and ((scheme == "space" and not RECIPE) or paths(scheme, a, PART1)[3].exists()):
                D.append((reads, turns(scheme, a, PART1, gen)))
        for k in (3, 12, 48):
            r = np.array([(rd[i][k]["replay"]["s"], sum(t["odd_words"] for t in T[i][:k]) / k) for rd, T in D for i in rd
                          if k in rd[i] and "replay" in rd[i][k]])  # fmt: skip
            if len(r) < 40:
                continue
            m, odd = r[:, 0], r[:, 1]
            lo, hi = odd <= np.quantile(odd, 0.25), odd >= np.quantile(odd, 0.75)
            w = lambda sel, m=m: e19_stats.wil((m[sel] > 0).sum(), sel.sum())
            out[f"{size}|{k}"] = {"n": len(r), "replay_called_live": w(np.ones(len(r), bool)), "fewest_quarter": w(lo), "most_quarter": w(hi),
                                  "none": w(odd == 0), "some": w(odd > 0), "corr_margin_odd_words": float(np.corrcoef(m, odd)[0, 1]) if odd.std() > 0 else None,
                                  "odd_words_per_reply_quartiles": [float(x) for x in np.quantile(odd, [0.25, 0.5, 0.75])]}  # fmt: skip
    return out


def fidelity(scheme: str) -> dict | None:
    p = RES / f"fidelity{SUF}_{scheme}.json"
    return json.loads(p.read_text()) if p.exists() else None


def one(scheme: str, arm: str, setting: str) -> dict | None:
    """cells + write side of one adapter x setting, cached by the size of its record files."""
    gen, reads = load(scheme, arm, setting)
    if not gen:
        return None
    stamp = [len(gen), max(r["ts"] for r in gen.values()), sum(len(v) for r in reads.values() for v in r.values()), TV, CV]  # fmt: skip
    cp = (
        RES
        / ("cache" if arm == "base" and scheme != "space" else f"cache{SUF}")
        / f"{scheme}_{arm}_{setting}.json"
    )
    if cp.exists():
        c = json.loads(cp.read_text())
        if c["stamp"] == stamp:
            return c
    T = turns(scheme, arm, setting, gen)
    K = max(r["n_exchanges"] for r in gen.values())
    W = write_side(gen, T, K)
    wm_side(W, gen, T, K)
    rp = DATA / f"e19_read_{arm}_{setting}.jsonl" if arm == "base" or (scheme == "space" and not RECIPE) else paths(scheme, arm, setting)[1]  # fmt: skip
    ru = [r.get("usage", {}) for r in read_jsonl(rp)]
    W["usage"]["read"] = {k: sum(u.get(k, 0) for u in ru) for k in ("requests", "prompt_tokens")}
    c = {"stamp": stamp, "cells": {str(k): cell(arm, setting, gen, reads, T, k) for k in LENGTHS if k <= K}, "write": W}  # fmt: skip
    for k, e in cond(gen, reads, T, [k for k in LENGTHS if k <= K]).items():
        c["cells"][k]["cond"] = e
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(c))
    return c


def block(scheme: str) -> dict:
    S = {"cells": {}, "write": {}, "usage": {}}
    D = {}
    jobs = [(a, PART1) for a in [*ARMS, "base"]] + [(a, s) for a in T_ARMS for s in T_SETTINGS]
    for arm, setting in jobs:
        if arm != "base" and not paths(scheme, arm, setting)[3].exists():
            continue
        c = one(scheme, arm, setting)
        if c is None:
            continue
        key = f"{arm}|{setting}"
        S["cells"][key], S["write"][key] = c["cells"], c["write"]
        if setting == PART1 and arm != "base":
            D[arm] = load(scheme, arm, setting)
        b = c["write"]["bins"]["all"]
        print(scheme, key, {k: round(v["acc"][0], 1) for k, v in c["cells"].items() if v.get("n")},
              "any/all/sites", round(b["wm_any"]["pct"], 1), round(b["wm_all"]["pct"], 1), round(b["wm_site_share"]["pct"], 1), flush=True)  # fmt: skip
    e19_stats.SEEDS = SEEDS
    S["contrasts"] = contrasts({a: v for a, v in D.items() if a in DOSE})
    S["seeds"] = seed_contrasts(D) if D else {}
    S["seeds"]["write"] = seed_write(S["write"])
    S["seeds"]["cond"] = seed_cond(S)
    excluded(S, SEEDS)
    S["fidelity"] = fidelity(scheme)
    S["damage_vs_error"] = damage(scheme)
    S["meta"] = {"scheme": scheme, "label": wm.LABEL[scheme], "lengths": LENGTHS, "seed_lengths": SEED_LENGTHS, "dose": DOSE, "settings": SETTINGS,
                 "arms": {a: {"model": M35, "label": label(scheme, a), "n_train": n, "seed": s} for a, (n, s) in ARMS.items()} | {"base": {"model": M35, "label": None, "n_train": 0}},
                 "complete": sorted(k for k in S["cells"])}  # fmt: skip
    return S


def one_space(key: str) -> dict | None:
    """The wm_* write-side entries and `cond` of one of E19's adapter x setting runs (Qwen3.6-35B only)."""
    arm, setting = key.split("|")
    cp = RES / "cache" / f"space_{arm}_{setting}.json"
    gp = DATA / f"e19_gen_{arm}_{setting}.jsonl"
    if not gp.exists():
        return None
    stamp = [gp.stat().st_size, TV, CV]
    if cp.exists() and (c := json.loads(cp.read_text()))["stamp"] == stamp:
        return c["write"] and c
    gen, reads = load("space", arm, setting)
    c = {"stamp": stamp, "write": None}
    if gen and M35 in {r["model"] for r in gen.values()}:
        T = turns("space", arm, setting, gen)
        K = max(r["n_exchanges"] for r in gen.values())
        W2 = {"by_position": {str(t + 1): {} for t in range(K)}, "bins": {b: {} for b in BINS}}
        wm_side(W2, gen, T, K)
        c |= {"write": W2, "cond": cond(gen, reads, T, [k for k in LENGTHS if k <= K])}
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(c))
    return c["write"] and c


def space_block() -> dict:
    """E19's stats.json as it is, plus the wm_* write-side entries from the same records."""
    S = json.loads((RES19 / "stats.json").read_text())
    for key, W in S["write"].items():
        c = one_space(key)
        if c is None:
            continue
        W2 = c["write"]
        for k, e in c["cond"].items():
            if k in S["cells"][key]:
                S["cells"][key][k]["cond"] = e
        for part in ("by_position", "bins"):
            for k, v in W2[part].items():
                if k in W[part]:
                    W[part][k] |= v
    S["seeds"]["write"] |= seed_write({k: v for k, v in S["write"].items() if "wm_any" in v["bins"].get("all", {})})  # fmt: skip
    S["seeds"]["cond"] = seed_cond(S)
    excluded(S, SEEDS)
    S["fidelity"] = fidelity("space")
    S["damage_vs_error"] = damage("space")
    S["meta"] |= {"scheme": "space", "label": wm.LABEL["space"], "seed_lengths": SEED_LENGTHS}
    return S


def reference() -> dict:
    """E3's string checks on the base model's stored single replies to the TEST prompts: the
    per-reply baseline for replies of normal length (the base model's replies inside E19's
    48-exchange conversations are much shorter: median 12 tokens against about 75)."""
    from e3_lib import load_pool

    g = [glitches(wm.core.decode(M35, r["ids"][:-1])) for r in load_pool(M35)["test"]]
    f = lambda k: {"k": sum(x[k] for x in g), "n": len(g), "pct": 100 * sum(x[k] for x in g) / len(g)}  # fmt: skip
    out = {"glitch": f("double_space"), "missing_space": f("missing_space"), "cjk": f("cjk")}
    k = sum(any(x.values()) for x in g)
    return {"base_single_replies": out | {"any_glitch": {"k": k, "n": len(g), "pct": 100 * k / len(g)}}}  # fmt: skip


def _fill(job):
    one_space(job[1]) if job[0] == "space" else one(*job)


def main(schemes):
    # fill the per-adapter caches in a few processes (spaCy parses every reply), then assemble
    jobs = [(s, a, t) for s in schemes if s != "space" or RECIPE for a, t in [(a, PART1) for a in [*ARMS, "base"]] + [(a, t) for a in T_ARMS for t in T_SETTINGS]
            if a == "base" or paths(s, a, t)[3].exists()]  # fmt: skip
    if "space" in schemes and not RECIPE:
        jobs += [("space", k) for k in json.loads((RES19 / "stats.json").read_text())["write"]]
    with multiprocessing.Pool(4) as pool:
        pool.map(_fill, jobs, chunksize=1)
    path = RES / f"stats{SUF}.json"
    S = json.loads(path.read_text()) if path.exists() else {}
    for s in schemes:
        S[s] = space_block() if s == "space" and not RECIPE else block(s)
    S["schemes"] = [s for s in wm.SCHEMES if s in S]
    S["labels"] = {s: wm.LABEL[s] for s in S["schemes"]}
    S["derail_threshold"] = DERAIL
    S["reference"] = reference()
    path.write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    if not RECIPE and "--stage1" not in sys.argv:
        sys.exit(
            "stats.json is frozen (tag e20-stage1); pass --stage1 to regenerate it, or set E20_S2_K for stage 2"
        )
    sys.argv = [a for a in sys.argv if a != "--stage1"]
    RAW.mkdir(parents=True, exist_ok=True)
    main(
        sys.argv[1:] or (SCHEMES if RECIPE else ("space", *SCHEMES))
    )  # SCHEMES has all four when E20_S2_K is set
