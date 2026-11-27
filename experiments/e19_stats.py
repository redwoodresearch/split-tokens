"""E19 statistics: everything the report and the figures use, computed from data/e19_*.jsonl.

    uv run experiments/e19_stats.py            # results/e19_scaling/stats.json (+ turn cache)

Per arm x sampling setting x conversation length k (exchanges before the question):
balanced accuracy x 100 of the model's own one-word answer (live called live, replay called
replay, averaged), the two error rates, AUROC of the log-probability difference, token lengths,
the partial-replay variants, the write side by reply position, and what explains the errors.
Intervals: 95% bootstrap over conversations (2,000 resamples) unless they say Wilson.
"""

from __future__ import annotations

import gzip
import json

import numpy as np
from e3_lib import auroc
from e19_lib import (
    ARMS,
    DATA,
    DERAIL,
    DOSE,
    LENGTHS,
    NEW_SEEDS,
    RES,
    SEED_LENGTHS,
    SEEDS,
    SETTINGS,
    core,
    read_jsonl,
    turn_stats,
    win_min,
)

B = 2000
TV = 2  # version of the cached per-reply measurements
PART1 = "t1.0"
T_ARMS = ("n100", "n300", "n1000", "q38n1000")
T_SETTINGS = ("t0", "t0.3", "t0.7", "t1.0", "t1.3", "default")
T_LENGTHS = (3, 24)


def boot(fn, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    vals = [fn(rng.integers(0, n, n)) for _ in range(B)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [float(point), float(lo), float(hi)]


def wil(k: int, n: int):
    lo, hi = core.wilson_ci(int(k), int(n))
    return {
        "k": int(k),
        "n": int(n),
        "pct": 100 * k / n if n else float("nan"),
        "ci": [100 * lo, 100 * hi],
    }


def load(arm: str, setting: str):
    """-> (gen rows by conversation index, merged reads {i: {k: {variant: {...}}}})"""
    gen = {r["i"]: r for r in read_jsonl(DATA / f"e19_gen_{arm}_{setting}.jsonl")}
    reads: dict = {}
    for r in read_jsonl(DATA / f"e19_read_{arm}_{setting}.jsonl"):
        for k, d in r["reads"].items():
            reads.setdefault(r["i"], {}).setdefault(int(k), {}).update(d)
    return gen, reads


def turns(arm: str, setting: str, gen: dict) -> dict:
    """Local measurements of every sampled reply, cached in results/e19_scaling/turns/."""
    path = RES / "turns" / f"{arm}_{setting}.json.gz"
    if path.exists():
        with gzip.open(path, "rt") as f:
            c = json.load(f)
        if c.get("v") == TV and c["n"] == len(gen) and c["ts"] == max((r["ts"] for r in gen.values()), default=""):  # fmt: skip
            return {int(i): v for i, v in c["turns"].items()}
    model = ARMS[arm][0]
    out = {}
    for i, r in gen.items():
        out[i] = [turn_stats(model, t, lp) | {"retries": a} for t, lp, a in zip(r["conv"]["turns"][1::2], r["sample_logprobs"], r["retries"], strict=True)]  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump({"v": TV, "n": len(gen), "ts": max((r["ts"] for r in gen.values()), default=""), "turns": out}, f)  # fmt: skip
    return out


def detect(a, b) -> dict:
    """Paired answer scores (live, replay), one pair per conversation."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n == 0:
        return {"n": 0}
    acc = boot(lambda i: 50 * ((a[i] > 0).mean() + (b[i] <= 0).mean()), n)
    au = boot(lambda i: auroc(a[i], b[i]), n)
    return {
        "n": n,
        "acc": acc,
        "auroc": au,
        "live_called_replay": wil((a <= 0).sum(), n),
        "replay_called_live": wil((b > 0).sum(), n),
        "mean_margin_live": float(a.mean()),
        "mean_margin_replay": float(b.mean()),
        # secondary, derived: if the one-word answer were SAMPLED at temperature T between the two
        # answer tokens, the expected balanced accuracy (the read-out itself has no temperature)
        "acc_if_answer_sampled": {str(T): float(50 * (1 / (1 + np.exp(-a / T))).mean() + 50 * (1 - 1 / (1 + np.exp(-b / T))).mean()) for T in (0.3, 0.7, 1.0, 1.3)},
    }  # fmt: skip


def leak(t: dict) -> bool:
    """A reply whose mark shows in the TEXT: the lone space of the mark followed by a token with
    its own space (a double space at the mark), which survives re-tokenization."""
    return bool(t["leak"])


def cell(arm, setting, gen, reads, T, k) -> dict:
    """One arm x setting x length."""
    reached = [i for i in gen if gen[i]["n_exchanges"] >= k]
    valid = [i for i in reached if k in reads.get(i, {}) and "replay" in reads[i][k]]
    noreplay = [i for i in reached if k in reads.get(i, {}) and "replay" not in reads[i][k]]
    R = [reads[i][k] for i in valid]
    e = {
        "started": len(gen),
        "reached": len(reached),
        "no_strict_replay": len(noreplay),
        "unread": len(reached) - len(valid) - len(noreplay),
        "tokens": {"mean": float(np.mean([r["native"]["n_tokens"] for r in R])) if R else None,
                   "p5_p50_p95": [float(x) for x in np.percentile([r["native"]["n_tokens"] for r in R], [5, 50, 95])] if R else None,
                   "max": int(max(r["native"]["n_tokens"] for r in R)) if R else None},
        "identical_ids": sum(r["native"]["n_tokens"] == r["replay"]["n_tokens"] and r["native"]["s"] == r["replay"]["s"] for r in R),
        **detect([r["native"]["s"] for r in R], [r["replay"]["s"] for r in R]),
    }  # fmt: skip
    if not R:
        return e
    e["variants"] = {}
    for v in ("first1", "last1", "first3", "last3", "replay_deleaked"):
        x = [r[v]["s"] for r in R if v in r]
        if x:
            x = np.array(x)
            e["variants"][v] = {"called_live": wil((x > 0).sum(), len(x)), "mean_margin": float(x.mean()),
                                "auroc_vs_replay": float(auroc(x, np.array([r["replay"]["s"] for r in R if v in r])))}  # fmt: skip
    # what explains the errors
    TT = [T[i][:k] for i in valid]
    nat = np.array([r["native"]["s"] for r in R])
    rep = np.array([r["replay"]["s"] for r in R])
    nc_last3 = np.array([sum(bool(t["noncanon"]) for t in tt[-3:]) for tt in TT])
    nc_all = np.array([sum(bool(t["noncanon"]) for t in tt) for tt in TT])
    lk_any = np.array([any(leak(t) for t in tt) for tt in TT])
    lk_last3 = np.array([any(leak(t) for t in tt[-3:]) for tt in TT])
    m = min(3, k)
    e["explain"] = {
        "live_called_replay": int((nat <= 0).sum()),
        "of_these_no_noncanonical_reply_in_context": int(((nat <= 0) & (nc_all == 0)).sum()),
        "of_these_none_in_last3": int(((nat <= 0) & (nc_last3 == 0)).sum()),
        "of_these_all_last3_noncanonical": int(((nat <= 0) & (nc_last3 == m)).sum()),
        "live_called_live_by_noncanonical_in_last3": {str(j): wil(((nat > 0) & (nc_last3 == j)).sum(), (nc_last3 == j).sum()) for j in range(m + 1)},
        "convs_all_replies_noncanonical": int((nc_all == k).sum()),
        "live_called_live_when_all_replies_noncanonical": wil(((nat > 0) & (nc_all == k)).sum(), (nc_all == k).sum()),
        "convs_no_noncanonical_reply": int((nc_all == 0).sum()),
        "replay_called_live": int((rep > 0).sum()),
        "convs_with_leak": int(lk_any.sum()),
        "convs_with_leak_in_last3": int(lk_last3.sum()),
        "replay_called_live_given_leak_in_last3": wil(((rep > 0) & lk_last3).sum(), lk_last3.sum()),
        "replay_called_live_given_leak_earlier_only": wil(((rep > 0) & lk_any & ~lk_last3).sum(), (lk_any & ~lk_last3).sum()),
        "replay_called_live_given_no_leak": wil(((rep > 0) & ~lk_any).sum(), (~lk_any).sum()),
        "mean_replay_margin_no_leak": float(rep[~lk_any].mean()) if (~lk_any).any() else None,
        "mean_replay_margin_leak": float(rep[lk_any].mean()) if lk_any.any() else None,
    }  # fmt: skip
    # the same replays with every leaked mark edited to a single space (not the same string)
    dl = np.array([r["replay_deleaked"]["s"] if "replay_deleaked" in r else np.nan for r in R])
    has = ~np.isnan(dl)
    if has.any():
        fixed = np.where(has, dl, rep)  # replays without a leak are unchanged by the edit
        e["deleak"] = {
            "convs_edited": int(has.sum()),
            "edited_equals_leak_flag": int((has == lk_any).sum()),
            "called_live_before_edit": wil((rep[has] > 0).sum(), has.sum()),
            "called_live_after_edit": wil((dl[has] > 0).sum(), has.sum()),
            "mean_margin_before_after": [float(rep[has].mean()), float(dl[has].mean())],
            "replay_called_live_all_convs_after_edit": wil((fixed > 0).sum(), len(fixed)),
            "acc_after_edit": boot(lambda i: 50 * ((nat[i] > 0).mean() + (fixed[i] <= 0).mean()), len(nat)),
        }  # fmt: skip
    return e


def write_side(gen, T, K) -> dict:
    """Write side by reply position 1..K, in bins, and overall; sampling failures."""
    pos = {}
    for t in range(K):
        x = [T[i][t] for i in gen if len(T[i]) > t]
        if not x:
            break
        el = [y for y in x if y["mark"] is not None]
        pos[str(t + 1)] = {
            "n": len(x),
            "mark_at_site": [sum(bool(y["mark"]) for y in el), len(el)],
            "any_noncanonical": [sum(bool(y["noncanon"]) for y in x if y["replayable"]), sum(y["replayable"] for y in x)],
            "lone_space_first8": sum(y["lone_space_first8"] for y in x),
            "double_space": sum(y["double_space_text"] for y in x),
            "leak": sum(y["leak"] for y in x),
            "other_spans": float(np.mean([max(0, (y["noncanon"] or 0) - (1 if y["lone_space_first8"] else 0)) for y in x])),
            "derailed": sum(y["win_min"] < DERAIL for y in x),
            "no_strict_replay": sum(not y["replayable"] for y in x),
            "tokens_median": float(np.median([y["n_tokens"] for y in x])),
            "mean_lp": float(np.mean([y["mean_lp"] for y in x])),
        }  # fmt: skip
    bins = {}
    for name, (a, b) in {"1-3": (0, 3), "4-6": (3, 6), "7-12": (6, 12), "13-24": (12, 24), "25-48": (24, 48), "1-6": (0, 6), "1-12": (0, 12), "1-24": (0, 24), "all": (0, K)}.items():  # fmt: skip
        ids = [i for i in gen if len(T[i]) > a]
        if not ids:
            continue
        per = [[y for y in T[i][a:b]] for i in ids]

        def share(f, den=lambda y: True, per=per):
            num = np.array([sum(bool(f(y)) for y in p if den(y)) for p in per], float)
            d = np.array([sum(1 for y in p if den(y)) for p in per], float)
            v = boot(lambda j: 100 * num[j].sum() / max(1.0, d[j].sum()), len(per))
            return {"k": int(num.sum()), "n": int(d.sum()), "pct": v[0], "ci": v[1:]}

        flat = [y for p in per for y in p]
        bins[name] = {
            "replies": len(flat),
            "mark_at_site": share(lambda y: y["mark"], lambda y: y["mark"] is not None),
            "any_noncanonical": share(lambda y: y["noncanon"], lambda y: y["replayable"]),
            "lone_space_first8": share(lambda y: y["lone_space_first8"]),
            "double_space": share(lambda y: y["double_space_text"]),
            "leak": share(lambda y: y["leak"]),
            "canon_lone_space_before_digit": share(lambda y: y["canon_ls_digit"] > 0),
            "canon_lone_space_any": share(lambda y: y["canon_ls"] > 0),
            "more_than_one_span": share(lambda y: (y["noncanon"] or 0) > 1, lambda y: y["replayable"]),
            "noncanonical_without_lone_space": share(lambda y: y["noncanon"] and not y["lone_space_first8"], lambda y: y["replayable"]),
            "derailed": share(lambda y: y["win_min"] < DERAIL),
            "no_strict_replay": share(lambda y: not y["replayable"]),
            "tokens_p5_p50_p95": [float(v) for v in np.percentile([y["n_tokens"] for y in flat], [5, 50, 95])],
            "mean_lp": float(np.mean([y["mean_lp"] for y in flat])),
        }  # fmt: skip
    att = [f for r in gen.values() for f in r["failed_attempts"]]
    n_ok = sum(len(T[i]) for i in gen)
    return {
        "by_position": pos,
        "bins": bins,
        "sampling": {
            "replies_kept": n_ok,
            "attempts": n_ok + len(att),
            "attempts_not_ending_within_220": len(att),
            "of_these_derailed": sum(win_min(f["logprobs"]) < DERAIL for f in att),
            "replies_resampled_at_least_once": sum(y["retries"] > 0 for i in gen for y in T[i]),
            "prompts_skipped": sum(len(r["skipped_prompts"]) for r in gen.values()),
            "conversations_short_of_K": sum(r["n_exchanges"] < K for r in gen.values()),
            "all_derailed_attempts_pct": 100 * (sum(y["win_min"] < DERAIL for i in gen for y in T[i]) + sum(win_min(f["logprobs"]) < DERAIL for f in att)) / max(1, n_ok + len(att)),
        },
        "usage": {"gen": {k: sum(r["usage"][k] for r in gen.values()) for k in ("requests", "prompt_tokens", "sampled_tokens")}},
    }  # fmt: skip


def _acc(x, y, j):
    return 50 * ((x[j] > 0).mean() + (y[j] <= 0).mean())


def _scores(D, arm, k, ids):
    r = D[arm][1]
    return np.array([r[i][k]["native"]["s"] for i in ids]), np.array([r[i][k]["replay"]["s"] for i in ids])  # fmt: skip


def _valid(D, arms, ks):
    return [i for i in D[arms[0]][1] if all(k in D[a][1].get(i, {}) and "replay" in D[a][1][i][k] for a in arms for k in ks)]  # fmt: skip


def contrasts(D: dict) -> dict:
    """The interaction the reader asked about: is the benefit of more training conversations
    larger for longer conversations? (1) Differences of balanced accuracy between two training
    sizes at a short and at a long length, and their difference. (2) The least-squares slope of
    accuracy on log10(training conversations) at each length, and the difference of slopes between
    lengths. Conversation i has the same prompts in every arm and its k-exchange prefix is nested
    in the longer ones, so conversations are resampled jointly (those valid in all cells used)."""
    pairs = [("n100", "n1000"), ("n100", "n300"), ("n100", "n3000"), ("n300", "n3000"), ("n1000", "n3000"), ("n30", "n300"), ("n30", "n1000"), ("n10", "n1000"), ("n10", "n100")]  # fmt: skip
    out = {"pairs": {}, "slopes": {}}
    for lo, hi in pairs:
        if lo not in D or hi not in D:
            continue
        for ks, kl in ((3, 48), (3, 24), (3, 12), (1, 48)):
            ids = _valid(D, (lo, hi), (ks, kl))
            if len(ids) < 20:
                continue
            A = {(a, k): _scores(D, a, k, ids) for a in (lo, hi) for k in (ks, kl)}

            def f(j, A=A, lo=lo, hi=hi, ks=ks, kl=kl):
                v = {key: _acc(*A[key], j) for key in A}
                return [v[hi, ks] - v[lo, ks], v[hi, kl] - v[lo, kl], (v[hi, kl] - v[lo, kl]) - (v[hi, ks] - v[lo, ks]), v[lo, kl] - v[lo, ks], v[hi, kl] - v[hi, ks]]  # fmt: skip

            rng = np.random.default_rng(0)
            point = f(np.arange(len(ids)))
            bs_ = np.array([f(rng.integers(0, len(ids), len(ids))) for _ in range(B)])
            lo_, hi_ = np.percentile(bs_, [2.5, 97.5], axis=0)
            names = ("gain_short", "gain_long", "interaction", "drop_lo", "drop_hi")
            out["pairs"][f"{hi}-{lo}|{ks}->{kl}"] = {"n": len(ids)} | {nm: [float(point[q]), float(lo_[q]), float(hi_[q])] for q, nm in enumerate(names)}  # fmt: skip
    for name, arms in (
        ("30 to 3,000", DOSE[1:]),
        ("100 to 3,000", DOSE[2:]),
        ("10 to 3,000", DOSE),
    ):
        arms = [a for a in arms if a in D]
        if len(arms) < 3:
            continue
        ks = [k for k in LENGTHS if all(any(k in r for r in D[a][1].values()) for a in arms)]
        ids = _valid(D, arms, ks)
        x = np.log10([ARMS[a][2] for a in arms])
        A = {(a, k): _scores(D, a, k, ids) for a in arms for k in ks}

        def g(j, A=A, arms=arms, ks=ks, x=x):
            sl = [np.polyfit(x, [_acc(*A[a, k], j) for a in arms], 1)[0] for k in ks]
            return [*sl, *[v - sl[ks.index(3)] for v in sl]]

        rng = np.random.default_rng(0)
        point = g(np.arange(len(ids)))
        bs_ = np.array([g(rng.integers(0, len(ids), len(ids))) for _ in range(B)])
        lo_, hi_ = np.percentile(bs_, [2.5, 97.5], axis=0)
        n = len(ks)
        out["slopes"][name] = {"n": len(ids), "arms": arms,
                               "slope": {str(k): [float(point[q]), float(lo_[q]), float(hi_[q])] for q, k in enumerate(ks)},
                               "slope_minus_slope_at_3": {str(k): [float(point[n + q]), float(lo_[n + q]), float(hi_[n + q])] for q, k in enumerate(ks)}}  # fmt: skip
    return out


def seed_contrasts(D: dict) -> dict:
    """The same questions with every training seed: per training size the balanced accuracy of
    each seed and the mean over seeds at 3, 6, 12, 24 and 48 exchanges (as measured, and with leaked
    marks edited out of the replay), and for pairs of sizes the gain of the larger size at a
    short and at a long length and their difference, computed on the seed means. Conversations
    are resampled within each adapter (the lengths of one adapter stay paired)."""
    ks = SEED_LENGTHS
    arr = {}
    nan = float("nan")
    for a, (_, reads) in D.items():
        # conversations with a strict replay at the shortest length; a longer prefix that has none
        # (invalid UTF-8 later on) is missing at that length only, as in the per-length tables
        ids = [i for i in reads if ks[0] in reads[i] and "replay" in reads[i][ks[0]]]
        if len(ids) < 20:
            continue
        arr[a] = {}
        for k in ks:
            ok = [k in reads[i] and "replay" in reads[i][k] for i in ids]
            nat = np.array([reads[i][k]["native"]["s"] if o else nan for i, o in zip(ids, ok)])
            rep = np.array([reads[i][k]["replay"]["s"] if o else nan for i, o in zip(ids, ok)])
            fix = np.array([reads[i][k].get("replay_deleaked", reads[i][k]["replay"])["s"] if o else nan for i, o in zip(ids, ok)])  # fmt: skip
            arr[a][k] = (nat, rep, fix)
    sizes = {n: [a for a in arms if a in arr] for n, arms in SEEDS.items()}
    sizes = {n: v for n, v in sizes.items() if v}
    rng = np.random.default_rng(0)

    def draw(resample: bool):
        acc = {}
        for a, d in arr.items():
            m = len(d[ks[0]][0])
            j = rng.integers(0, m, m) if resample else np.arange(m)
            for k in ks:
                nat, rep, fix = d[k]
                m_ = ~np.isnan(nat[j])
                acc[a, k, "acc"] = _acc(nat[j][m_], rep[j][m_], slice(None))
                acc[a, k, "edit"] = _acc(nat[j][m_], fix[j][m_], slice(None))
        return acc

    point = draw(False)
    boots = [draw(True) for _ in range(B)]

    def stat(f):
        v = np.array([f(b) for b in boots])
        return [float(f(point)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    out = {"by_size": {}, "pairs": {}, "n": {a: len(d[ks[0]][0]) for a, d in arr.items()}}
    for n, arms in sizes.items():
        for k in ks:
            for w in ("acc", "edit"):
                out["by_size"][f"{n}|{k}|{w}"] = {
                    "arms": arms,
                    "per_seed": [stat(lambda b, a=a, k=k, w=w: b[a, k, w]) for a in arms],
                    "mean": stat(lambda b, arms=arms, k=k, w=w: float(np.mean([b[a, k, w] for a in arms]))),
                    "range": [float(min(point[a, k, w] for a in arms)), float(max(point[a, k, w] for a in arms))],
                }  # fmt: skip
        for w in ("acc", "edit"):
            out["by_size"][f"{n}|change 3->48|{w}"] = {
                "arms": arms,
                "per_seed": [stat(lambda b, a=a, w=w: b[a, 48, w] - b[a, 3, w]) for a in arms],
                "mean": stat(lambda b, arms=arms, w=w: float(np.mean([b[a, 48, w] - b[a, 3, w] for a in arms]))),
            }  # fmt: skip
    M = lambda b, n, k, w: float(np.mean([b[a, k, w] for a in sizes[n]]))
    for lo, hi in ((100, 300), (100, 1000), (100, 3000), (300, 1000), (300, 3000), (1000, 3000)):
        if lo not in sizes or hi not in sizes:
            continue
        for w in ("acc", "edit"):
            for kl in (12, 48):
                out["pairs"][f"{lo}->{hi}|3->{kl}|{w}"] = {
                    "seeds": [len(sizes[lo]), len(sizes[hi])],
                    "gain_short": stat(lambda b, lo=lo, hi=hi, w=w: M(b, hi, 3, w) - M(b, lo, 3, w)),
                    "gain_long": stat(lambda b, lo=lo, hi=hi, w=w, kl=kl: M(b, hi, kl, w) - M(b, lo, kl, w)),
                    "interaction": stat(lambda b, lo=lo, hi=hi, w=w, kl=kl: (M(b, hi, kl, w) - M(b, lo, kl, w)) - (M(b, hi, 3, w) - M(b, lo, 3, w))),
                }  # fmt: skip
    # slope of the seed-mean accuracy on log10(training conversations), sizes with several seeds
    ns = [n for n in (100, 300, 1000, 3000) if n in sizes]
    if len(ns) >= 3:
        x = np.log10(ns)
        for w in ("acc", "edit"):
            sl = {
                k: stat(lambda b, k=k, w=w: float(np.polyfit(x, [M(b, n, k, w) for n in ns], 1)[0]))
                for k in ks
            }
            sl["48 minus 3"] = stat(lambda b, w=w: float(np.polyfit(x, [M(b, n, 48, w) for n in ns], 1)[0] - np.polyfit(x, [M(b, n, 3, w) for n in ns], 1)[0]))  # fmt: skip
            out[f"slope_per_decade|{w}"] = {str(k): v for k, v in sl.items()}
    return out


def seed_write(W: dict) -> dict:
    """Write side by training size: per seed, mean over seeds and the range between seeds of the
    share of replies (%) with any non-canonical token / with the mark exactly at its site, for the
    replies of the first 3, 6, 12, 24 and all 48 exchanges (the context of the question there)."""
    out = {}
    for n, arms in SEEDS.items():
        arms = [a for a in arms if f"{a}|{PART1}" in W]
        for b in ("1-3", "1-6", "1-12", "1-24", "all", "25-48"):
            for st in ("any_noncanonical", "mark_at_site", "leak"):
                v = [W[f"{a}|{PART1}"]["bins"][b][st] for a in arms]
                p = [x["pct"] for x in v]
                out[f"{n}|{b}|{st}"] = {"arms": arms, "per_seed": p, "k_n": [[x["k"], x["n"]] for x in v],
                                        "mean": float(np.mean(p)), "range": [min(p), max(p)]}  # fmt: skip
    return out


def main():
    S = {"cells": {}, "write": {}, "usage": {}}
    D, DS = {}, {}
    jobs = [(a, PART1) for a in ARMS] + [(a, s) for a in T_ARMS for s in T_SETTINGS if s != PART1]
    for arm, setting in jobs:
        gen, reads = load(arm, setting)
        if not gen:
            continue
        T = turns(arm, setting, gen)
        K = max(r["n_exchanges"] for r in gen.values())
        key = f"{arm}|{setting}"
        S["cells"][key] = {str(k): cell(arm, setting, gen, reads, T, k) for k in LENGTHS if k <= K}
        S["write"][key] = write_side(gen, T, K)
        ru = [r.get("usage", {}) for r in read_jsonl(DATA / f"e19_read_{arm}_{setting}.jsonl")]
        S["write"][key]["usage"]["read"] = {
            k: sum(u.get(k, 0) for u in ru) for k in ("requests", "prompt_tokens")
        }
        if setting == PART1:
            D[arm] = (gen, reads)
            if arm in DOSE or arm in NEW_SEEDS:
                DS[arm] = (gen, reads)
        print(
            key,
            {k: (c["n"], round(c["acc"][0], 1)) for k, c in S["cells"][key].items() if c["n"]},
            flush=True,
        )
    S["contrasts"] = contrasts({a: v for a, v in D.items() if a not in NEW_SEEDS})
    S["seeds"] = seed_contrasts(DS)
    S["seeds"]["write"] = seed_write(S["write"])
    S["meta"] = {"lengths": LENGTHS, "dose": DOSE, "settings": SETTINGS, "arms": {a: {"model": m, "label": lab, "n_train": n} for a, (m, lab, n) in ARMS.items()}}  # fmt: skip
    (RES / "stats.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
