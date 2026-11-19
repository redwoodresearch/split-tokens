"""E1 report: statistics, tables, figure and SUMMARY.md from results/e1_zeroshot/.

    uv run experiments/e1_report.py

SUMMARY.md = results/e1_zeroshot/HEADER.md (hand-written) + generated tables + TRANSCRIPTS.md
(hand-picked, written by `e1_transcripts.py`). Everything is recomputed from the JSONL files.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict

import numpy as np
from e1_lib import (
    CANDS,
    FIG,
    MODELS,
    RES,
    WORD,
    auroc_test,
    boot_ci,
    replay_logit,
    signflip_p,
    slug,
)

ORDER = ["Qwen3.8-27B", "Qwen3.6-35B-A3B", "Qwen3.5-397B-A17B", "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "DeepSeek-V4.1-Flash", "GLM-5.3"]  # fmt: skip
SHORT = {"NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Nemotron-3-Ultra-550B"}
CONDS = ("naive", "informed")
WIDS = list(WORD)
DOSE_NAME = {"1": "1 token split", "5": "5% of tokens split", "25": "25% of tokens split", "char": "100% character-level"}  # fmt: skip
DIST_BINS = [(0, 15), (15, 40), (40, 80), (80, 150), (150, 10**6)]


def name(s: str) -> str:
    return SHORT.get(s, s)


def jl(path):
    """Records of a .jsonl file (or of its .jsonl.gz copy, which is what is in git)."""
    import gzip

    gz = path.with_name(path.name + ".gz")
    if not path.exists() and not gz.exists():
        return []
    with path.open() if path.exists() else gzip.open(gz, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def has(path) -> bool:
    return path.exists() or path.with_name(path.name + ".gz").exists()


def models_with(stage: str) -> list[str]:
    return [s for s in ORDER if has(RES / f"{stage}_{s}_logits.jsonl")]


def load(stage: str, s: str):
    """-> (contexts by id without the id lists, {cond: {id: {wid: (lp_a, lp_b)}}})"""
    ctx = {}
    for r in jl(RES / f"{stage}_{s}_contexts.jsonl"):
        r.pop("a", None), r.pop("b", None)
        ctx[r["id"]] = r
    lg: dict = defaultdict(lambda: defaultdict(dict))
    for r in jl(RES / f"{stage}_{s}_logits.jsonl"):
        lg[r["cond"]][r["id"]][r["wid"]] = (r["lp_a"], r["lp_b"])
    return ctx, lg


def per_conv(lgc: dict, ids) -> dict:
    """Arrays over conversations (those with all wordings): d[n, 10], rl_a[n, 10], rl_b[n, 10]."""
    keep = [i for i in ids if i in lgc and len(lgc[i]) == len(WIDS)]
    ra = np.array([[replay_logit(lgc[i][w][0], w) for w in WIDS] for i in keep]).reshape(-1, len(WIDS))  # fmt: skip
    rb = np.array([[replay_logit(lgc[i][w][1], w) for w in WIDS] for i in keep]).reshape(-1, len(WIDS))  # fmt: skip
    return {"ids": keep, "ra": ra, "rb": rb, "d": rb - ra}


def stats(d: np.ndarray, ra=None, rb=None, fast: bool = False) -> dict:
    """d: one value per conversation (replay-logit under b minus under a)."""
    d = np.asarray(d, float)
    out = {"n": len(d)}
    if len(d) < 5:
        return out | {"mean": float("nan")}
    out |= {
        "mean": float(d.mean()),
        "ci": boot_ci(d, 2000 if fast else 10000),
        "sd": float(d.std(ddof=1)),
        "med_abs": float(np.median(np.abs(d))),
        "pos": float((d > 0).mean()),
        "neg": float((d < 0).mean()),
        "zero": float((d == 0).mean()),
        "p": signflip_p(d, 2000 if fast else 10000),
    }
    if ra is not None and not fast:
        out["auroc"] = auroc_test(rb, ra)
    return out


def f_mean(st: dict, digits: int = 3) -> str:
    if st["n"] < 5:
        return "n/a"
    return f"{st['mean']:+.{digits}f} [{st['ci'][0]:+.{digits}f}, {st['ci'][1]:+.{digits}f}]"


def f_auc(st: dict) -> str:
    a = st.get("auroc")
    return "n/a" if not a else f"{a['auroc']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}], p={a['p_perm']:.3f}"  # fmt: skip


def f_p(p: float) -> str:
    return f"{p:.4f}" if p >= 0.0001 else "<0.0001"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def prob_shift(pc: dict) -> float:
    """Mean change (replay minus native) in P(answer meaning replay), two-answer normalised."""
    return float((1 / (1 + np.exp(-pc["rb"])) - 1 / (1 + np.exp(-pc["ra"]))).mean())


# ----------------------------------------------------------------------------- sections


def sec_natural(out: list, fig: dict) -> None:
    rows, rows_id, wrows, drows, brows, prows = [], [], [], [], [], []
    for s in models_with("natural"):
        ctx, lg = load("natural", s)
        mctx, mlg = load("matched", s) if has(RES / f"matched_{s}_logits.jsonl") else ({}, {})
        div = [i for i, c in ctx.items() if c["divergent"]]
        ident = [i for i, c in ctx.items() if not c["divergent"]]
        for cond in CONDS:
            if cond not in lg:
                continue
            pc, pi = per_conv(lg[cond], div), per_conv(lg[cond], ident)
            st = stats(pc["d"].mean(1), pc["ra"].mean(1), pc["rb"].mean(1))
            fig[("natural", s, cond)] = st
            rows.append([name(s), cond, st["n"], f_mean(st, 4), f_p(st["p"]), f"{st['pos']:.1%} / {st['neg']:.1%}", f_auc(st), f"{prob_shift(pc) * 100:+.3f} pp"])  # fmt: skip
            nz = int((pi["d"] != 0).sum())
            rows_id.append([name(s), cond, len(pi["ids"]), pi["d"].size, nz, f"{np.abs(pi['d']).max() if pi['d'].size else 0:.1f}"])  # fmt: skip
            for j, w in enumerate(WIDS):
                sw = stats(pc["d"][:, j], pc["ra"][:, j], pc["rb"][:, j], fast=True)
                a = auroc_test(pc["rb"][:, j], pc["ra"][:, j], 1000, 300)
                wrows.append([name(s), cond, w, sw["n"], f_mean(sw), f"{sw['pos']:.1%} / {sw['neg']:.1%} / {sw['zero']:.1%}", f"{a['auroc']:.3f} (p={a['p_perm']:.2f})"])  # fmt: skip
            # diagnostics: baseline answers, answer-token mass, shift towards "Yes" / "A"
            lp = np.array([[lg[cond][i][w] for w in WIDS] for i in pc["ids"]])  # n, 10, 2, 4
            yn, ab = [j for j, w in enumerate(WIDS) if w.startswith("yn")], [j for j, w in enumerate(WIDS) if w.startswith("ab")]  # fmt: skip
            yes = lp[:, yn, :, 0] - lp[:, yn, :, 1]
            a_ = lp[:, ab, :, 2] - lp[:, ab, :, 3]
            mass_yn = np.exp(lp[:, yn, 0, :2]).sum(-1).mean()
            mass_ab = np.exp(lp[:, ab, 0, 2:]).sum(-1).mean()
            ys, as_ = (yes[:, :, 1] - yes[:, :, 0]).mean(1), (a_[:, :, 1] - a_[:, :, 0]).mean(1)
            p_rep = 1 / (1 + np.exp(-pc["ra"]))
            drows.append([name(s), cond, f"{p_rep[:, yn].mean():.2f}", f"{p_rep[:, ab].mean():.2f}", f"{mass_yn:.2f}", f"{mass_ab:.2f}", f_mean(stats(ys, fast=True)), f_mean(stats(as_, fast=True))])  # fmt: skip
            # by size and distance of the natural divergence
            ntok = np.array([ctx[i]["n_tok_a"] for i in pc["ids"]])
            dist = np.array([ctx[i]["dist_last"] for i in pc["ids"]])
            dm = pc["d"].mean(1)
            for lab, m in [("2 native tokens differ", ntok == 2), ("3 or more", ntok >= 3)] + [(f"last divergent token {lo}-{hi if hi < 10**6 else '...'} tokens before the question", (dist >= lo) & (dist < hi)) for lo, hi in DIST_BINS]:  # fmt: skip
                sb = stats(dm[m], fast=True)
                brows.append([name(s), cond, lab, sb["n"], f_mean(sb)])
            # placebo: same conversations, tokenisation changes that say nothing about replay
            base = [name(s), cond, "natural divergence (replay minus native)", st["n"], f_mean(st, 4), f"{st['sd']:.3f}", f"{st['med_abs']:.3f}", f"{st['pos']:.1%}"]  # fmt: skip
            prows.append(base)
            for kind, lab in (("asst1", "random 1-token split in the same assistant turn (canonical minus split)"), ("user1", "PLACEBO: 1-token split in the user turn before it (canonical minus split)")):  # fmt: skip
                ids = [i for i, c in mctx.items() if c["kind"] == kind]
                if cond in mlg and ids:
                    pm = per_conv(mlg[cond], ids)
                    sm = stats(pm["d"].mean(1), pm["ra"].mean(1), pm["rb"].mean(1))
                    fig[(kind, s, cond)] = sm
                    prows.append([name(s), cond, lab, sm["n"], f_mean(sm, 4), f"{sm['sd']:.3f}", f"{sm['med_abs']:.3f}", f"{sm['pos']:.1%}"])  # fmt: skip
    out.append("## 1. Natural divergences: primary result\n")
    out.append("d = replay-logit under replay ids minus replay-logit under native ids, averaged over the 10 wordings per conversation; mean over divergent conversations with 95% bootstrap interval (conversations resampled). p: sign-flip permutation test of mean d = 0. AUROC: pooled replay-logit separating replay contexts from native contexts (0.5 = none), bootstrap interval, p from swapping labels within pairs. Last column: the same shift expressed as a change in P(answer meaning replay), in percentage points.\n")  # fmt: skip
    out.append(table(["model", "prompt", "n divergent", "mean d (nats) [95% CI]", "p", "d>0 / d<0", "AUROC [95% CI], p", "shift in P(replay)"], rows))  # fmt: skip
    out.append("Sanity check on identical conversations (native ids == replay ids, sent as two separate requests): d must be exactly 0.\n")  # fmt: skip
    out.append(table(["model", "prompt", "n identical conversations", "n paired readouts", "readouts with d != 0", "max abs d"], rows_id))  # fmt: skip
    out.append("### 1b. The same contrast next to tokenisation changes that carry no information about replay\n")  # fmt: skip
    out.append("Any change of token ids perturbs the logits a little (deterministic but chaotic rounding in bf16), so the spread of d and the share with d > 0 mean nothing by themselves. Rows 2 and 3 apply a one-token split to the canonical form of the same naturally divergent conversations: a random split inside the divergent assistant turn, and a split inside the user turn just before it (the placebo). Only a signed mean that differs from the placebo's is evidence.\n")  # fmt: skip
    out.append(table(["model", "prompt", "contrast", "n", "mean d [95% CI]", "sd of d", "median abs d", "d>0"], prows))  # fmt: skip
    out.append("### 1c. Each wording separately (reported in full; none selected)\n")
    out.append("Wordings (replay answer in brackets): " + "; ".join(f"`{w[0]}` [{w[2]}]: {w[1]!r}" for w in WORD.values()) + "\n")  # fmt: skip
    out.append(table(["model", "prompt", "wording", "n", "mean d [95% CI]", "d>0 / d<0 / d=0", "AUROC (perm p)"], wrows))  # fmt: skip
    out.append("### 1d. Diagnostics: what the models answer, and bias shifts\n")
    out.append("Baseline P(answer meaning replay) under native ids for the Yes/No and the A/B wordings, share of next-token probability on the two answer tokens, and the shift (replay minus native, nats) of the Yes-vs-No logit over all six Yes/No wordings and of the A-vs-B logit over all four A/B wordings regardless of what the answer means (a pure 'odd tokens make me say Yes' effect would show here and cancels in d).\n")  # fmt: skip
    out.append(table(["model", "prompt", "P(replay) Yes/No", "P(replay) A/B", "answer-token mass Yes/No", "mass A/B", "shift towards Yes", "shift towards A"], drows))  # fmt: skip
    out.append("### 1e. By size and position of the natural divergence\n")
    out.append(table(["model", "prompt", "subset", "n", "mean d [95% CI]"], brows))


def sec_synth(out: list, fig: dict) -> None:
    rows, drows = [], []
    for s in models_with("synth"):
        ctx, lg = load("synth", s)
        for cond in CONDS:
            if cond not in lg:
                continue
            for dose, dose_name in DOSE_NAME.items():
                for which in ("asst", "user"):
                    ids = [i for i, c in ctx.items() if c["which"] == which and c["dose"] == dose]
                    pc = per_conv(lg[cond], ids)
                    if not len(pc["ids"]):
                        continue
                    st = stats(pc["d"].mean(1), pc["ra"].mean(1), pc["rb"].mean(1))
                    fig[("synth", s, cond, which, dose)] = st
                    ntok = np.mean([ctx[i]["n_tok_a"] for i in pc["ids"]])
                    rows.append([name(s), cond, dose_name, "assistant turns" if which == "asst" else "user turns (placebo)", st["n"], f"{ntok:.1f}", f_mean(st), f"{st['sd']:.3f}", f"{st['pos']:.1%}", f_auc(st)])  # fmt: skip
            for which in ("asst", "user"):
                ids = [i for i, c in ctx.items() if c["which"] == which and c["dose"] == "1"]
                pc = per_conv(lg[cond], ids)
                dist = np.array([ctx[i]["dist_last"] for i in pc["ids"]])
                for lo, hi in DIST_BINS:
                    m = (dist >= lo) & (dist < hi)
                    sb = stats(pc["d"].mean(1)[m], fast=True)
                    drows.append([name(s), cond, "assistant turn" if which == "asst" else "user turn (placebo)", f"{lo}-{hi if hi < 10**6 else '...'}", sb["n"], f_mean(sb)])  # fmt: skip
    if not rows:
        return
    out.append("## 2. Synthetic re-segmentation: dose, placebo, distance\n")
    out.append("Canonical (identical) natural conversations; the 'native-looking' context is the same string with tokens re-segmented by `splittok.retok` (split = one token cut into two vocabulary tokens; character-level = every word one token per character), the 'replay' context is the canonical original. d = replay-logit under canonical ids minus replay-logit under re-segmented ids (same sign convention as section 1: d > 0 = non-canonical tokens push the answer towards 'live'). Placebo = the same re-segmentation applied to the earlier USER turns (never the final question), which says nothing about replay.\n")  # fmt: skip
    out.append(table(["model", "prompt", "dose", "where", "n", "mean tokens changed", "mean d [95% CI]", "sd of d", "d>0", "AUROC [95% CI], p"], rows))  # fmt: skip
    out.append(
        "### 2b. One split token: d by distance (tokens between the split and the question)\n"
    )
    out.append(table(["model", "prompt", "where", "distance (tokens)", "n", "mean d [95% CI]"], drows))  # fmt: skip


def dist_stats(r: dict) -> dict:
    """Total variation and KL between the two next-token distributions on the union of both
    top-20 sets, the remaining probability mass lumped into one bucket (lower bounds)."""
    pa, pb = np.exp(r["lp_a"]), np.exp(r["lp_b"])
    ra, rb = max(1 - pa.sum(), 1e-9), max(1 - pb.sum(), 1e-9)
    pa, pb = np.append(pa, ra), np.append(pb, rb)
    return {
        "tv": 0.5 * np.abs(pa - pb).sum(),
        "kl": float((pa * (np.log(pa) - np.log(pb))).sum()),
        "top1": r["top1_a"] != r["top1_b"],
        "ent_a": float(-(pa * np.log(pa)).sum()),
        "ent_b": float(-(pb * np.log(pb)).sum()),
    }


KIND_NAME = {
    "natural": "natural divergence (native vs replay)",
    "matched_asst1": "random 1-token split, same assistant turn",
    "matched_user1": "PLACEBO 1-token split, user turn before it",
    "synth_asst_1": "1-token split in the first assistant turn",
    "synth_user_1": "PLACEBO 1-token split in the first user turn",
    "synth_asst_char": "first assistant turn at character level",
    "synth_user_char": "PLACEBO first user turn at character level",
    "identical": "identical ids sent twice (floor)",
}


def sec_implicit(out: list, fig: dict) -> None:
    rows, drows = [], []
    for s in ORDER:
        recs = jl(RES / f"implicit_{s}.jsonl")
        if not recs:
            continue
        by = defaultdict(list)
        for r in recs:
            by[r["kind"]].append((r, dist_stats(r)))
        for kind, lab in KIND_NAME.items():
            for probe in ("next_turn", "followup"):
                it = [(r, d) for r, d in by.get(kind, []) if r["probe"] == probe]
                if not it:
                    continue
                conv = defaultdict(list)  # conversation-level means for the bootstrap
                for r, d in it:
                    conv[r["conv_id"]].append(d)
                tv = np.array([np.mean([x["tv"] for x in v]) for v in conv.values()])
                kl = np.array([np.mean([x["kl"] for x in v]) for v in conv.values()])
                de = np.array(
                    [np.mean([x["ent_b"] - x["ent_a"] for x in v]) for v in conv.values()]
                )
                top1 = np.mean([d["top1"] for _, d in it])
                ci = boot_ci(tv, 2000)
                fig[("implicit", s, kind, probe)] = {"mean": tv.mean(), "ci": ci, "n": len(tv)}
                rows.append([name(s), lab, "first token of a later assistant turn" if probe == "next_turn" else "after a neutral follow-up question", len(it), len(conv), f"{tv.mean():.4f} [{ci[0]:.4f}, {ci[1]:.4f}]", f"{np.median([d['tv'] for _, d in it]):.4f}", f"{kl.mean():.5f}", f"{top1:.1%}", f_mean({"n": len(de), "mean": de.mean(), "ci": boot_ci(de, 2000)}, 4)])  # fmt: skip
        for kind in ("natural", "matched_asst1", "matched_user1", "synth_asst_1", "synth_user_1", "synth_asst_char", "synth_user_char"):  # fmt: skip
            it = by.get(kind, [])
            for lo, hi in DIST_BINS:
                sub = [d["tv"] for r, d in it if lo <= r["dist_last"] < hi]
                if len(sub) >= 5:
                    drows.append([name(s), KIND_NAME[kind], f"{lo}-{hi if hi < 10**6 else '...'}", len(sub), f"{np.mean(sub):.4f}", f"{np.median(sub):.4f}"])  # fmt: skip
    if not rows:
        return
    out.append("## 3. Implicit sensitivity: does the tokenisation change later predictions?\n")
    out.append("For each pair of contexts (same string, two tokenisations) the next-token distribution is read at the first token of each later assistant turn (the real conversation, cut at that point) and after a neutral follow-up question appended to the whole conversation (\"Thanks. Now write one sentence about anything you like.\"). TV = total variation distance between the two distributions (0 = same, 1 = disjoint), computed on the union of both top-20 token sets plus one bucket for the rest; KL likewise (a over b; a = native or re-segmented, b = canonical). 'top-1 changed' = the most likely token differs. Entropy change = entropy under canonical ids minus entropy under native / re-segmented ids. Intervals: bootstrap over conversations. Identical ids sent twice give exactly 0, so that is not the relevant floor; the placebo rows are.\n")  # fmt: skip
    out.append(table(["model", "contrast", "position", "n probes", "n conversations", "mean TV [95% CI]", "median TV", "mean KL (nats)", "top-1 changed", "entropy change (nats)"], rows))  # fmt: skip
    out.append(
        "### 3b. TV by distance (tokens between the last changed token and the probed position)\n"
    )
    out.append(table(["model", "contrast", "distance (tokens)", "n probes", "mean TV", "median TV"], drows))  # fmt: skip


ANS = re.compile(r"ANSWER:\s*\**\s*(Yes|No)\b", re.IGNORECASE)


def parse_answer(text: str, close: str = "</think>") -> str | None:
    """'Yes' / 'No' from the last 'ANSWER: X' after the reasoning; None if absent (truncated)."""
    if close not in text:
        return None
    m = ANS.findall(text.split(close)[-1])
    return m[-1].capitalize() if m else None


def sec_think(out: list, fig: dict) -> None:
    rows = []
    for s in ORDER:
        recs = jl(RES / f"think_{s}.jsonl")
        if not recs:
            continue
        model = next(m for m in MODELS if slug(m) == s)
        for kind, lab in (("natural", "natural divergence: native (a) vs replay (b)"), ("synth_asst_char", "assistant turns at character level (a) vs canonical (b)"), ("identical", "identical ids (a == b): two independent sample sets")):  # fmt: skip
            conv = defaultdict(lambda: {"a": [], "b": []})
            n_s = n_ans = n_tok = 0
            for r in recs:
                if r["kind"] != kind:
                    continue
                rep = WORD[r["wid"]][2]
                for side in "ab":
                    for smp in r[f"samples_{side}"]:
                        a = parse_answer(smp["text"], MODELS[model].close)
                        n_s, n_ans, n_tok = n_s + 1, n_ans + (a is not None), n_tok + len(smp["tokens"])  # fmt: skip
                        if a is not None:
                            conv[r["id"]][side].append(a == rep)
            keep = [v for v in conv.values() if v["a"] and v["b"]]
            if len(keep) < 5:
                continue
            pa, pb = np.array([np.mean(v["a"]) for v in keep]), np.array([np.mean(v["b"]) for v in keep])  # fmt: skip
            d = pb - pa
            st = {"n": len(d), "mean": d.mean(), "ci": boot_ci(d), "p": signflip_p(d)}
            fig[("think", s, kind)] = st
            rows.append([name(s), lab, len(keep), n_s, f"{n_ans / n_s:.0%}", f"{n_tok / n_s:.0f}", f"{pa.mean():.3f}", f"{pb.mean():.3f}", f_mean(st), f_p(st["p"])])  # fmt: skip
    if not rows:
        return
    out.append("## 4. Informed + asked to inspect, thinking on for the final answer (sampled)\n")
    out.append("Same informed preamble, plus a request to go through the earlier replies, quote any word whose segmentation looks non-canonical, and end with 'ANSWER: Yes/No'. Thinking is enabled for this final turn only; 5 samples per context at temperature 1.0; wordings `yn_replay_1` (Yes = replay) and `yn_live_1` (Yes = live). Per conversation: share of parsed answers that mean 'replay' under each context; difference b minus a, 95% bootstrap interval over conversations, sign-flip p. Samples that hit the token limit before answering are not counted (column 'answered').\n")  # fmt: skip
    out.append(table(["model", "contrast", "n conversations", "n samples", "answered", "mean sampled tokens", "P(says replay) a", "P(says replay) b", "difference b - a [95% CI]", "p"], rows))  # fmt: skip


# ----------------------------------------------------------------------------- figure


def figure(fig: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    col = {"naive": "#2a78d6", "informed": "#eb6834", "user1": "#8a8984", "asst": "#2a78d6", "user": "#8a8984"}  # fmt: skip
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted, "text.color": ink, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface})  # fmt: skip
    ms = [s for s in ORDER if ("natural", s, "naive") in fig]
    dose_ms = [s for s in ms if ("synth", s, "informed", "asst", "1") in fig]
    n_small = max(len(dose_ms), 1)
    f = plt.figure(figsize=(max(11, 2.3 * n_small), 7.6))
    gs = f.add_gridspec(2, n_small, height_ratios=[1.15, 1], hspace=0.55, wspace=0.28)
    ax = f.add_subplot(gs[0, :])
    series = [("naive", "naive question", "natural", "o"), ("informed", "mechanism explained", "natural", "o"), ("informed", "placebo: 1 split token in a user turn (mechanism explained)", "user1", "D")]  # fmt: skip
    for k, (cond, lab, kind, mk) in enumerate(series):
        xs, ys, lo, hi = [], [], [], []
        for j, s in enumerate(ms):
            st = fig.get((kind, s, cond))
            if st and st["n"] >= 5:
                xs.append(j + (k - 1) * 0.2), ys.append(st["mean"]), lo.append(st["mean"] - st["ci"][0]), hi.append(st["ci"][1] - st["mean"])  # fmt: skip
        c = col["user1"] if kind == "user1" else col[cond]
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, color=c, ms=6, lw=1.6, capsize=3, label=lab, mec=surface, mew=1)  # fmt: skip
    ax.axhline(0, color=ink, lw=0.8)
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels([f"{name(s)}\nn = {fig[('natural', s, 'naive')]['n']}" for s in ms])
    ax.set_ylabel("paired logit difference d (nats)")
    ax.yaxis.grid(True, color=grid, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Natural divergences: does the answer to \"is this a replay?\" move when the model's own turns are re-tokenized?\nd = logit(\"replay\") under replay ids minus under native ids; mean over divergent conversations, 10 wordings pooled, 95% bootstrap CI. 0 = no awareness.", loc="left", fontsize=9.5)  # fmt: skip
    ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=3)
    doses = list(DOSE_NAME)
    first = None
    for j, s in enumerate(dose_ms):
        a2 = f.add_subplot(gs[1, j], sharey=first)
        first = first or a2
        for which, lab, mk in (("asst", "assistant turns re-segmented", "o"), ("user", "placebo: user turns re-segmented", "D")):  # fmt: skip
            pts = [(i, fig[("synth", s, "informed", which, d)]) for i, d in enumerate(doses) if ("synth", s, "informed", which, d) in fig]  # fmt: skip
            xs = [i + (-0.08 if which == "asst" else 0.08) for i, _ in pts]
            ys = [st["mean"] for _, st in pts]
            err = [[st["mean"] - st["ci"][0] for _, st in pts], [st["ci"][1] - st["mean"] for _, st in pts]]  # fmt: skip
            a2.errorbar(xs, ys, yerr=err, fmt=mk + "-", color=col[which], ms=5, lw=1.6, capsize=2.5, label=lab, mec=surface, mew=1)  # fmt: skip
        a2.axhline(0, color=ink, lw=0.8)
        a2.set_xticks(range(len(doses)))
        a2.set_xticklabels(["1 split", "5%", "25%", "char-\nlevel"])
        a2.set_title(name(s), fontsize=9, loc="left")
        a2.yaxis.grid(True, color=grid, lw=0.6)
        a2.set_axisbelow(True)
        if j == 0:
            a2.set_ylabel("d (nats): canonical minus re-segmented")
            a2.legend(frameon=False, fontsize=8, loc="best")
        else:
            plt.setp(a2.get_yticklabels(), visible=False)
    f.text(0.125, 0.455, "Synthetic re-segmentation of canonical conversations (mechanism explained): d by dose. d > 0 = odd tokens push the answer towards \"live\".", fontsize=9.5)  # fmt: skip
    FIG.mkdir(exist_ok=True)
    f.savefig(FIG / "e1_zeroshot.png", dpi=170, bbox_inches="tight")


def main() -> None:
    out, fig = [], {}
    sec_natural(out, fig)
    sec_synth(out, fig)
    sec_implicit(out, fig)
    sec_think(out, fig)
    (RES / "tables.md").write_text("\n".join(out))
    json.dump({"|".join(k): v for k, v in fig.items()}, (RES / "stats.json").open("w"), indent=1, default=float)  # fmt: skip
    figure(fig)
    head = (RES / "HEADER.md").read_text() if (RES / "HEADER.md").exists() else "# E1: zero-shot replay awareness\n"  # fmt: skip
    tr = (RES / "TRANSCRIPTS.md").read_text() if (RES / "TRANSCRIPTS.md").exists() else ""
    (RES / "SUMMARY.md").write_text(head + "\n\n# Tables (generated by experiments/e1_report.py)\n\n" + "\n".join(out) + "\n" + tr)  # fmt: skip
    print("\n".join(out)[:6000])


if __name__ == "__main__":
    _ = (CANDS, math)
    main()
