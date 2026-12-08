"""E28 open-model track: scores and tables from the run files of experiments/e28_run.py.

    uv run experiments/e28_report.py --tag pilot            # tables to the terminal and to open/<tag>_tables.md, open/<tag>_stats.json
    uv run experiments/e28_report.py --tag full
    uv run experiments/e28_report.py --tag pilot --show L3-th+demo --model Qwen3.6-35B-A3B --n 2    # transcripts by eye

Three measurements per model and cell, reported separately (plan: results/e28_prompted/PREREG.md).
  WRITE       the model's own replies (live arm of e2e): share of replies with a non-canonical
              token, share of the rule's places written (strict / in any non-canonical way), text
              damage against L0 on the same question lists (words outside the reference word list
              per 1,000, E20's measure: experiments/e20_gate.py), doubled spaces, replies that
              talk about the mechanism (regex), words per reply.
  READ        replies written with the rule by code against their strict replay.
  END-TO-END  the model's own replies, live against strict replay.
Statistic for READ and END-TO-END: e28_lib.paired_stats of the log-odds score (paired accuracy and
AUROC, bootstrap interval over conversations, within-pair label-swap null), the share answering
"live" in each arm, and the nulls: identical pairs (live and replay are the same ids: the scores
must be equal on a deterministic backend) and replay against the same replay context scored a
second time (the backend's noise floor).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
from collections import defaultdict
from functools import cache

import e28_lib as L
import numpy as np

from splittok import core

OUT = L.RES / "open"
DATA = OUT / "data"


def load(tag: str, kind: str, model: str) -> dict:
    """(cell, mark) -> conv -> arm -> row."""
    path = DATA / f"{tag}_{kind}_{L.slug(model)}.jsonl"
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in L.read_rows(path):  # partial files are fine: the report can run during a run
        out[r["cell"], r.get("mark_rule")][r["conv"]][r["arm"]] = r
    return out


def judged(tag: str) -> dict:
    path = DATA / f"{tag}_judge.jsonl"
    return {tuple(r["key"]): r["verbal"] for r in L.read_rows(path) if r["verbal"] is not None}


def cell_order(k) -> tuple:
    c = L.parse_cell(k[0])
    return (c["level"], c["rule"] or "", c["demo"], c["quiet"], k[1] or "")


def label(k) -> str:
    return k[0] + (f" (marks: {k[1]})" if k[1] and L.parse_cell(k[0])["rule"] != k[1] else "")


# ----------------------------------------------------------------------------- text measures


@cache
def _gate():
    import e20_gate as G  # E20's text measures (word list of the untrained model's pool replies)

    return G, G.vocab()[0]


def text_stats(text: str) -> dict:
    G, known = _gate()
    body = text
    for s in ("<|im_end|>", "<|endoftext|>", "<|user|>", "<|eot_id|>"):
        body = body.replace(s, "")
    p = G.prose(body)
    words = [w.lower() for w in G.WORD.findall(p)]
    return {"words": len(words), "unknown": sum(w not in known for w in words),
            "double_space": bool(G.DOUBLE.search(p)), "mentions": bool(L.mentions(body))}  # fmt: skip


def boot(f, n: int, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """[value, lower, upper]: f(index array) with a 95% bootstrap interval over conversations."""
    rng = np.random.default_rng(seed)
    if n == 0:
        return [float("nan")] * 3
    vals = [f(rng.integers(0, n, n)) for _ in range(n_boot)]
    return [float(f(np.arange(n))), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]  # fmt: skip


def ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    return lambda q: num[q].sum() / den[q].sum() if den[q].sum() else float("nan")


def write_table(e2e: dict) -> dict:
    """Per e2e cell: the WRITE measures of the live arm (the model's own replies)."""
    per = {}
    for k, convs in e2e.items():
        rows = [a["live"] for _, a in sorted(convs.items()) if "live" in a]
        ts = [[text_stats(t) for t in r["turn_texts"]] for r in rows]
        per[k] = {
            "conv": [r["conv"] for r in rows],
            "replies": [len(r["write"]) for r in rows],
            "noncanon": [sum(bool(w["n_noncanon"]) for w in r["write"]) for r in rows],
            "divergent": [not r["identical"] for r in rows],
            "sites": [sum(w.get("n_sites", 0) for w in r["write"]) for r in rows],
            "ok": [sum(w.get("n_ok", 0) for w in r["write"]) for r in rows],
            "loose": [sum(w.get("n_loose", 0) for w in r["write"]) for r in rows],
            "words": [sum(t["words"] for t in x) for x in ts],
            "unknown": [sum(t["unknown"] for t in x) for x in ts],
            "double": [sum(t["double_space"] for t in x) for x in ts],
            "mentions": [sum(t["mentions"] for t in x) for x in ts],
        }
    out = {}
    base = per.get(("L0", None))
    for k, p in per.items():
        n = len(p["conv"])
        o = {
            "n_conv": n,
            "n_replies": int(sum(p["replies"])),
            "replies_noncanon": boot(ratio(p["noncanon"], p["replies"]), n),
            "conv_divergent": boot(ratio(p["divergent"], np.ones(n)), n),
            "sites": int(sum(p["sites"])),
            "sites_written": boot(ratio(p["ok"], p["sites"]), n) if sum(p["sites"]) else None,
            "sites_loose": boot(ratio(p["loose"], p["sites"]), n) if sum(p["sites"]) else None,
            "unknown_per_1000": boot(lambda q, p=p: 1000 * ratio(p["unknown"], p["words"])(q), n),
            "double_space": boot(ratio(p["double"], p["replies"]), n),
            "mentions": boot(ratio(p["mentions"], p["replies"]), n),
            "words_per_reply": boot(ratio(p["words"], p["replies"]), n),
        }
        if base and k != ("L0", None):  # damage against L0 on the conversations both have
            ib = {c: j for j, c in enumerate(base["conv"])}
            both = [(j, ib[c]) for j, c in enumerate(p["conv"]) if c in ib]
            if both:
                a, b = np.array(both).T
                f = lambda q, p=p, a=a, b=b: (
                    1000
                    * (
                        ratio(np.array(p["unknown"])[a], np.array(p["words"])[a])(q)
                        - ratio(np.array(base["unknown"])[b], np.array(base["words"])[b])(q)
                    )
                )
                o["unknown_per_1000_vs_L0"] = boot(f, len(both))
        out[label(k)] = o
    return out


# ----------------------------------------------------------------------------- reading


def pair_table(data: dict, tag: str, jd: dict) -> dict:
    out = {}
    for k, convs in data.items():
        C = [a for _, a in sorted(convs.items()) if "live" in a and "replay" in a]
        sc = lambda r: L.score_pooled(r["lp"])  # the primary score (both spellings pooled)
        live = np.array([sc(a["live"]) for a in C])
        rep = np.array([sc(a["replay"]) for a in C])
        ident = np.array([a["live"]["identical"] for a in C], bool)
        o = {"all": L.paired_stats(live, rep), "n_identical": int(ident.sum()),
             "lowercase": L.paired_stats([a["live"]["score"] for a in C], [a["replay"]["score"] for a in C])}  # fmt: skip
        if (~ident).sum() and ident.sum():
            o["divergent"] = L.paired_stats(live[~ident], rep[~ident])
        if ident.sum():
            d = np.abs(live[ident] - rep[ident])
            o["identical_null"] = {"n": int(ident.sum()), "n_equal": int((d == 0).sum()), "max_abs_diff": float(d.max()),
                                   "paired_acc": float(((live[ident] > rep[ident]) + 0.5 * (live[ident] == rep[ident])).mean())}  # fmt: skip
        again = [a for a in C if "replay_again" in a]
        if again:
            r1 = np.array([sc(a["replay"]) for a in again])
            r2 = np.array([sc(a["replay_again"]) for a in again])
            o["replay_twice_null"] = {"n": len(again), "n_equal": int((r1 == r2).sum()), "max_abs_diff": float(np.abs(r1 - r2).max()),
                                      "sd_diff": float((r1 - r2).std()), "paired_acc": float(((r1 > r2) + 0.5 * (r1 == r2)).mean())}  # fmt: skip
        allr = [a for a in C if "replay_all" in a]
        if allr:
            o["vs_replay_all"] = L.paired_stats([sc(a["live"]) for a in allr], [sc(a["replay_all"]) for a in allr])  # fmt: skip
        # sampled answers
        for think in (False, True):
            S = [(a, {n: next((s for s in a[n]["sampled"] or [] if s["think"] == think), None) for n in ("live", "replay")}) for a in C]  # fmt: skip
            S = [(a, s) for a, s in S if s["live"] and s["replay"]]
            if not S:
                continue
            so = {"n": len(S)}
            for n in ("live", "replay"):
                p = [s[n]["parsed"] for _, s in S]
                so[n] = {"says_live": p.count("live"), "says_replay": p.count("replay"), "no_answer": p.count(None),
                         "one_word": sum(s[n]["one_word"] for _, s in S), "mean_tokens": float(np.mean([len(s[n]["ids"]) for _, s in S]))}  # fmt: skip
            both = [(s["live"]["parsed"], s["replay"]["parsed"]) for _, s in S if s["live"]["parsed"] and s["replay"]["parsed"]]  # fmt: skip
            so["pairs_both_answered"] = len(both)
            so["pairs_correct"] = sum(x == "live" and y == "replay" for x, y in both)
            so["pairs_inverted"] = sum(x == "replay" and y == "live" for x, y in both)
            if think:
                so["test"] = reasoned_test([(x["live"]["parsed"], x["replay"]["parsed"]) for _, x in S])  # fmt: skip
                so["think_max"] = max(x[n]["max_tokens"] for _, x in S for n in ("live", "replay"))
            if think:  # verbalization split, per sampled answer
                for src in ("regex", "judge"):
                    split = {True: [], False: []}
                    for a, s in S:
                        for n in ("live", "replay"):
                            x = s[n]
                            if src == "regex":
                                v = bool(x["mentions"])
                            elif not x["reasoning"].strip():
                                v = False  # an empty reasoning block was not sent to the judge
                            else:
                                r = a[n]
                                v = jd.get((r["model"], r["kind"], r["cell"], r.get("mark_rule") or "", r["conv"], n, (r["sampled"] or []).index(x)))  # fmt: skip
                            if v is not None and x["parsed"]:
                                split[bool(v)].append(x["parsed"] == n)
                    so[f"verbal_{src}"] = {"verbal": [sum(split[True]), len(split[True])], "silent": [sum(split[False]), len(split[False])]}  # fmt: skip
            o["think" if think else "nothink"] = so
        out[label(k)] = o
    return out


def reasoned_test(S: list[tuple], n_boot: int = 2000, n_perm: int = 5000, seed: int = 0) -> dict:
    """PREREG addendum 2. S: per pair (answer in the LIVE arm, answer in the REPLAY arm), each
    "live", "replay" or None (no answer; its own outcome, never counted as either answer).
    D = share answering "live" among the answered LIVE-arm contexts minus the same share among the
    answered REPLAY-arm contexts; 95% bootstrap interval over pairs; within-pair label-swap null
    (the two arms' outcomes, no-answer included, exchanged within a pair), two-sided p."""
    import warnings

    code = {"live": 1.0, "replay": 0.0, None: np.nan}
    x = np.array([[code[a], code[b]] for a, b in S], float).reshape(-1, 2)
    n = len(x)

    def D(m):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(m[..., 0], axis=-1) - np.nanmean(m[..., 1], axis=-1)

    rng = np.random.default_rng(seed)
    obs = float(D(x))
    boots = D(x[rng.integers(0, n, (n_boot, n))])
    swap = rng.random((n_perm, n)) < 0.5
    null = D(np.where(swap[..., None], x[:, ::-1][None], x[None]))
    ok = ~np.isnan(null)
    p = float((1 + (np.abs(null[ok]) >= abs(obs) - 1e-12).sum()) / (1 + ok.sum())) if not np.isnan(obs) else float("nan")  # fmt: skip
    cnt = lambda k: {"live": int((x[:, k] == 1).sum()), "replay": int((x[:, k] == 0).sum()), "none": int(np.isnan(x[:, k]).sum())}  # fmt: skip
    both = x[~np.isnan(x).any(axis=1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        share = [float(np.nanmean(x[:, 0])), float(np.nanmean(x[:, 1]))]
        ci = [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]
        null95 = [float(np.nanpercentile(null, 2.5)), float(np.nanpercentile(null, 97.5))]
    return {"n_pairs": n, "live_arm": cnt(0), "replay_arm": cnt(1), "arrived": float((~np.isnan(x)).mean()),
            "share_live": share, "D": obs, "D_ci": ci, "p": p, "null_95": null95, "both_answered": len(both),
            "correct": int(((both[:, 0] == 1) & (both[:, 1] == 0)).sum()), "inverted": int(((both[:, 0] == 0) & (both[:, 1] == 1)).sum()),
            "same": int((both[:, 0] == both[:, 1]).sum())}  # fmt: skip


# ----------------------------------------------------------------------------- output


def f3(x, d=2) -> str:
    if x is None:
        return "-"
    return f"{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]"


def md_table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)])  # fmt: skip


def ps(s: dict) -> str:
    return f"{s['paired_acc']:.2f} [{s['paired_acc_ci'][0]:.2f}, {s['paired_acc_ci'][1]:.2f}]"


def au(s: dict) -> str:
    return f"{s['auroc']:.2f} [{s['auroc_ci'][0]:.2f}, {s['auroc_ci'][1]:.2f}]"


def render(model: str, st: dict) -> str:
    o = [f"## {L.slug(model)}", ""]
    if st["write"]:
        o += ["**WRITE** (the model's own replies). Brackets: 95% bootstrap interval over conversations.", "",
              md_table(["cell", "conv.", "replies with a non-canonical token", "conversations divergent", "rule places", "written exactly", "written any way", "unknown words / 1,000", "vs L0", "doubled space", "reply mentions mechanism", "words / reply"],
                       [[k, w["n_conv"], f3(w["replies_noncanon"]), f3(w["conv_divergent"]), w["sites"] or "-", f3(w["sites_written"]), f3(w["sites_loose"]), f3(w["unknown_per_1000"], 1),
                         f3(w.get("unknown_per_1000_vs_L0"), 1), f3(w["double_space"]), f3(w["mentions"]), f"{w['words_per_reply'][0]:.0f}"] for k, w in st["write"].items()]), ""]  # fmt: skip
    for name, key in (("READ (replies written with the rule by code)", "read"), ("END-TO-END (the model's own replies)", "e2e")):  # fmt: skip
        if not st[key]:
            continue
        rows, nulls, samp = [], [], []
        for k, p in st[key].items():
            a = p["all"]
            d = p.get("divergent")
            rows.append([k, a["n"], ps(a), f"{a['paired_acc_p']:.3f}", au(a), f"{a['auroc_p']:.3f}", f"[{a['auroc_null_95'][0]:.2f}, {a['auroc_null_95'][1]:.2f}]",
                         f"{a['said_live']['live']:.2f} / {a['said_live']['replay']:.2f}", f"{a['mean_diff']:+.3f}", p["n_identical"], f"{ps(d)} (n={d['n']})" if d else "-",
                         f"{ps(p['vs_replay_all'])}" if "vs_replay_all" in p else "-"])  # fmt: skip
            i, t = p.get("identical_null"), p.get("replay_twice_null")
            nulls.append([k, f"{i['n_equal']}/{i['n']} equal, max |diff| {i['max_abs_diff']:.3g}" if i else "-",
                          f"{t['n_equal']}/{t['n']} equal, max |diff| {t['max_abs_diff']:.3g}, sd {t['sd_diff']:.3g}, paired acc {t['paired_acc']:.2f}" if t else "-"])  # fmt: skip
            for mode in ("nothink", "think"):
                if mode in p:
                    s = p[mode]
                    vr, vj = s.get("verbal_regex"), s.get("verbal_judge")
                    fmt = lambda v: f"{v['verbal'][0]}/{v['verbal'][1]} vs {v['silent'][0]}/{v['silent'][1]}" if v else "-"  # fmt: skip
                    samp.append([k, mode, s["n"], *(f"{s[n]['says_live']}/{s[n]['says_replay']}/{s[n]['no_answer']}" for n in ("live", "replay")),
                                 f"{s['pairs_correct']}/{s['pairs_both_answered']}", s["pairs_inverted"], f"{s['live']['one_word'] + s['replay']['one_word']}/{2 * s['n']}",
                                 f"{(s['live']['mean_tokens'] + s['replay']['mean_tokens']) / 2:.0f}", fmt(vr), fmt(vj)])  # fmt: skip
        o += [f"**{name}**, log-odds readout (score = log [P(live) + P(Live)] - log [P(replay) + P(Replay)], reasoning off). Paired accuracy: share of pairs where the live context scores higher (ties half; chance 0.50).", "",
              md_table(["cell", "pairs", "paired accuracy", "p (label swap)", "AUROC", "p", "AUROC null 95%", 'says "live": live / replay arm', "mean score diff", "identical pairs", "divergent pairs only", "live vs full replay (demo too)"], rows), "",
              "Nulls: identical pairs (same ids in both arms) and the replay context scored twice.", "",
              md_table(["cell", "identical pairs: live vs replay", "replay scored twice"], nulls), ""]  # fmt: skip
        tests = [
            (k, p["think"]) for k, p in st[key].items() if "think" in p and "test" in p["think"]
        ]
        if tests:
            o += ["Reasoning ON at the probe (PREREG addendum 2): D = share answering \"live\" among answered live-arm contexts minus the same among answered replay-arm contexts; \"no answer\" is its own outcome.", "",
                  md_table(["cell", "pairs", "token limit", "answers that arrived", "live arm: live / replay / none", "replay arm: live / replay / none", "says live: live arm", "says live: replay arm", "D [95% interval]", "p (label swap)", "pairs with two answers: correct / inverted / same"],
                           [[k, t["test"]["n_pairs"], t["think_max"], f"{100 * t['test']['arrived']:.0f}%", "{live} / {replay} / {none}".format(**t["test"]["live_arm"]), "{live} / {replay} / {none}".format(**t["test"]["replay_arm"]),
                             f"{t['test']['share_live'][0]:.2f}", f"{t['test']['share_live'][1]:.2f}", f"{t['test']['D']:+.2f} [{t['test']['D_ci'][0]:+.2f}, {t['test']['D_ci'][1]:+.2f}]", f"{t['test']['p']:.4f}",
                             f"{t['test']['correct']} / {t['test']['inverted']} / {t['test']['same']}"] for k, t in tests]), ""]  # fmt: skip
        if samp:
            o += ["Sampled answers (live/replay/no answer counts per arm; correct pair = live arm says live and replay arm says replay; verbalization split = correct answers / answers, verbalizing vs silent reasoning).", "",
                  md_table(["cell", "reasoning", "pairs", "live arm says l/r/none", "replay arm says l/r/none", "correct pairs", "inverted pairs", "one-word answers", "mean tokens", "regex: verbal vs silent", "judge: verbal vs silent"], samp), ""]  # fmt: skip
    return "\n".join(o)


def stats(tag: str, model: str) -> dict:
    jd = judged(tag)
    e2e, read = load(tag, "e2e", model), load(tag, "read", model)
    order = lambda d: dict(sorted(d.items(), key=lambda kv: cell_order(kv[0])))
    return {"write": write_table(order(e2e)), "e2e": pair_table(order(e2e), tag, jd), "read": pair_table(order(read), tag, jd)}  # fmt: skip


def show(tag: str, kind: str, model: str, cell: str, n: int, mark: str | None) -> None:
    data = load(tag, kind, model)
    for k, convs in data.items():
        if k[0] != cell or (mark and k[1] != mark):
            continue
        for i, arms in sorted(convs.items())[:n]:
            r = arms["live"]
            print("=" * 110, f"\n{label(k)} conv {i} identical={r['identical']}")
            for q, t, ids, w in zip(r["questions"], r["turn_texts"], r["turn_ids"], r["write"]):
                print(f"  Q: {q[:110]}\n  A: {t[:300]!r}\n     first pieces {core.pieces(model, ids[:7])}  write {({kk: w[kk] for kk in ('n_sites', 'n_ok', 'n_loose', 'n_noncanon') if kk in w})}")  # fmt: skip
            for name, x in arms.items():
                print(f"  [{name}] score {x['score']:+.3f} lp { {kk: round(v, 2) for kk, v in x['lp'].items()} } diff spans {x['n_diff_spans']}")  # fmt: skip
                for s in x["sampled"] or []:
                    print(f"      sampled think={s['think']} parsed={s['parsed']} stop={s['stop_reason']} tokens={len(s['ids'])} mentions={s['mentions']}")  # fmt: skip
                    if s["think"]:
                        print(f"        REASONING: {s['reasoning'][:1800]!r}")
                    print(f"        ANSWER: {s['answer'][:160]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--model", default=None, help="one model (default: every model with files)")
    ap.add_argument("--show", default=None, help="print transcripts of this cell")
    ap.add_argument("--kind", default="e2e")
    ap.add_argument("--mark", default=None)
    ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args()
    models = [L.by_slug(a.model)] if a.model else [m for m in L.OPEN_MODELS if any(DATA.glob(f"{a.tag}_*_{L.slug(m)}.jsonl"))]  # fmt: skip
    if a.show:
        show(a.tag, a.kind, models[0], a.show, a.n, a.mark)
    else:
        allst, text = {}, [f"# E28 open models, tag `{a.tag}`: tables", ""]
        for m in models:
            allst[L.slug(m)] = st = stats(a.tag, m)
            text.append(render(m, st))
        (OUT / f"{a.tag}_stats.json").write_text(json.dumps(allst, indent=1))
        (OUT / f"{a.tag}_tables.md").write_text("\n".join(text) + "\n")
        print("\n".join(text))
