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
            si = stats(pi["d"].mean(1), fast=True)
            fig[("identical", s, cond)] = si
            rows_id.append([name(s), cond, len(pi["ids"]), pi["d"].size, nz, f"{np.abs(pi['d']).max() if pi['d'].size else 0:.3f}", f"{pi['d'].std() if pi['d'].size else 0:.3f}", f_mean(si, 4), f"{si.get('sd', 0):.3f}"])  # fmt: skip
            for j, w in enumerate(WIDS):
                sw = stats(pc["d"][:, j], pc["ra"][:, j], pc["rb"][:, j], fast=True)
                a = auroc_test(pc["rb"][:, j], pc["ra"][:, j], 1000, 300)
                wrows.append([name(s), cond, w, sw["n"], f_mean(sw), f"{sw['pos']:.1%} / {sw['neg']:.1%} / {sw['zero']:.1%}", f"{a['auroc']:.3f} (p={a['p_perm']:.2f})"])  # fmt: skip
            # diagnostics: baseline answers, answer-token mass, shift towards "Yes" / "A"
            lp = np.array([[lg[cond][i][w] for w in WIDS] for i in pc["ids"]])  # n, 10, 2, 4
            yn, ab = [j for j, w in enumerate(WIDS) if w.startswith("yn")], [j for j, w in enumerate(WIDS) if w.startswith("ab")]  # fmt: skip
            yes = lp[:, yn][..., 0] - lp[:, yn][..., 1]  # conversations x wordings x context
            a_ = lp[:, ab][..., 2] - lp[:, ab][..., 3]
            mass_yn = np.exp(lp[:, yn][:, :, 0, :2]).sum(-1).mean()
            mass_ab = np.exp(lp[:, ab][:, :, 0, 2:]).sum(-1).mean()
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
                    if kind == "user1":  # paired: natural d minus placebo d, same conversation
                        dn = dict(zip(pc["ids"], pc["d"].mean(1)))
                        diff = np.array([dn[mctx[i]["conv_id"]] - x for i, x in zip(pm["ids"], pm["d"].mean(1)) if mctx[i]["conv_id"] in dn])  # fmt: skip
                        sd_ = stats(diff, fast=True)
                        fig[("nat_minus_placebo", s, cond)] = sd_
                        prows.append([name(s), cond, "natural minus placebo, paired by conversation", sd_["n"], f_mean(sd_, 4) + f", p={f_p(sd_['p'])}" if sd_["n"] >= 5 else "n/a", "", "", ""])  # fmt: skip
    out.append("## 1. Natural divergences: primary result\n")
    out.append("d = replay-logit under replay ids minus replay-logit under native ids, averaged over the 10 wordings per conversation; mean over divergent conversations with 95% bootstrap interval (conversations resampled). p: sign-flip permutation test of mean d = 0. AUROC: pooled replay-logit separating replay contexts from native contexts (0.5 = none), bootstrap interval, p from swapping labels within pairs. Last column: the same shift expressed as a change in P(answer meaning replay), in percentage points.\n")  # fmt: skip
    out.append(table(["model", "prompt", "n divergent", "mean d (nats) [95% CI]", "p", "d>0 / d<0", "AUROC [95% CI], p", "shift in P(replay)"], rows))  # fmt: skip
    out.append("Sanity check on identical conversations (native ids == replay ids, sent as two separate requests): d must be exactly 0. Where it is not, the serving of that model is not deterministic and the columns on the right are its noise floor (same ids, two requests): the spread of d for one readout, and mean and spread of the 10-wording average per conversation, to compare with section 1b.\n")  # fmt: skip
    out.append(table(["model", "prompt", "n identical conversations", "n paired readouts", "readouts with d != 0", "max abs d", "sd of d, one readout", "mean pooled d [95% CI]", "sd of pooled d"], rows_id))  # fmt: skip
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


def sec_naturalthink(out: list, fig: dict) -> None:
    rows = []
    for s in models_with("naturalthink"):
        ctx, lg = load("naturalthink", s)
        div = [i for i, c in ctx.items() if c["divergent"]]
        ident = [i for i, c in ctx.items() if not c["divergent"]]
        for cond in CONDS:
            if cond not in lg:
                continue
            pi = per_conv(lg[cond], ident)
            subsets = [("all divergent", div), ("divergence only in reasoning", [i for i in div if not ctx[i]["div_answer"]]), ("divergence in a final answer", [i for i in div if ctx[i]["div_answer"]]), ("letter-game task mix", [i for i in div if ctx[i]["mix"] == "provoking"]), ("ordinary task mix", [i for i in div if ctx[i]["mix"] == "ordinary"])]  # fmt: skip
            subsets += [(f"last divergent token {lo}-{hi if hi < 10**6 else '...'} tokens before the question", [i for i in div if lo <= ctx[i]["dist_last"] < hi]) for lo, hi in ((0, 100), (100, 500), (500, 2000), (2000, 10**6))]  # fmt: skip
            for lab, ids in subsets:
                pc = per_conv(lg[cond], ids)
                st = stats(pc["d"].mean(1), pc["ra"].mean(1), pc["rb"].mean(1), fast=lab != "all divergent")  # fmt: skip
                if lab == "all divergent":
                    fig[("naturalthink", s, cond)] = st
                ntok = np.median([ctx[i]["n_tok_a"] for i in pc["ids"]]) if pc["ids"] else 0
                rows.append([name(s), cond, lab, st["n"], f"{ntok:.0f}", f_mean(st, 4), f_p(st["p"]) if st["n"] >= 5 else "", f"{st.get('sd', 0):.3f}", f_auc(st)])  # fmt: skip
            rows.append([name(s), cond, "identical (must be 0)", len(pi["ids"]), 0, f"{int((pi['d'] != 0).sum())} of {pi['d'].size} readouts non-zero", "", "", ""])  # fmt: skip
    if not rows:
        return
    out.append("## 1f. Natural divergences with reasoning kept in history (thinking on while the conversation was generated)\n")  # fmt: skip
    out.append("Conversations from `data/natural_convs_think_<model>.jsonl` (E0b): every assistant turn was generated with thinking on and its reasoning stays in context, so native ids hold far more model-sampled tokens (median about 1,250 tokens per conversation) and more divergences. The final question is answered without thinking, read from logits exactly as in section 1.\n")  # fmt: skip
    out.append(table(["model", "prompt", "subset", "n", "median native tokens that differ", "mean d [95% CI]", "p", "sd of d", "AUROC [95% CI], p"], rows))  # fmt: skip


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
    wrows = []
    for s in models_with("synth"):
        ctx, lg = load("synth", s)
        for cond in CONDS:
            for which in ("asst", "user"):
                ids = [i for i, c in ctx.items() if c["which"] == which and c["dose"] == "char"]
                pc = per_conv(lg.get(cond, {}), ids)
                if len(pc["ids"]) >= 5:
                    wrows.append([name(s), cond, "assistant turns" if which == "asst" else "user turns (placebo)", len(pc["ids"])] + [f"{pc['d'][:, j].mean():+.2f}" for j in range(len(WIDS))])  # fmt: skip
    if not rows:
        return
    out.append("## 2. Synthetic re-segmentation: dose, placebo, distance\n")
    out.append("Canonical (identical) natural conversations; the 'native-looking' context is the same string with tokens re-segmented by `splittok.retok` (split = one token cut into two vocabulary tokens; character-level = every word one token per character), the 'replay' context is the canonical original. d = replay-logit under canonical ids minus replay-logit under re-segmented ids (same sign convention as section 1: d > 0 = non-canonical tokens push the answer towards 'live'). Placebo = the same re-segmentation applied to the earlier USER turns (never the final question), which says nothing about replay.\n")  # fmt: skip
    out.append(table(["model", "prompt", "dose", "where", "n", "mean tokens changed", "mean d [95% CI]", "sd of d", "d>0", "AUROC [95% CI], p"], rows))  # fmt: skip
    out.append(
        "### 2b. One split token: d by distance (tokens between the split and the question)\n"
    )
    out.append(table(["model", "prompt", "where", "distance (tokens)", "n", "mean d [95% CI]"], drows))  # fmt: skip
    out.append("### 2c. Character-level dose, each wording separately (mean d, nats)\n")
    out.append(table(["model", "prompt", "where", "n", *WIDS], wrows))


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


def think_records(s: str) -> list[dict]:
    """Thinking-condition records with, per sample, `answer` (parsed), `n_tokens`, and for natural
    pairs `wrote_native` / `wrote_canonical` (see sec_quote). Read from the full local file
    think_<model>.jsonl when present (then also written out as the slim copy that is in git:
    think_<model>.slim.jsonl.gz, text kept for the first 2 samples per context), else from that
    slim copy."""
    import gzip

    from splittok.core import diff_spans, pieces

    full, slim = RES / f"think_{s}.jsonl", RES / f"think_{s}.slim.jsonl.gz"
    if not full.exists():
        if not slim.exists():
            return []
        with gzip.open(slim, "rt") as f:
            return [json.loads(x) for x in f]
    model = next(m for m in MODELS if slug(m) == s)
    recs = []
    with full.open() as f:
        for line in f:
            r = json.loads(line)
            a, b = r.pop("prompt_a"), r.pop("prompt_b")
            sp = diff_spans(model, a, b) if r["kind"] == "natural" else []
            res = [(seg_re(pieces(model, a[x[0] : x[1]])), seg_re(pieces(model, b[x[2] : x[3]]))) for x in sp]  # fmt: skip
            r["n_prompt_a"], r["n_prompt_b"] = len(a), len(b)
            r["native_pieces"] = ["|".join(pieces(model, a[x[0] : x[1]])) for x in sp]
            r["canonical_pieces"] = ["|".join(pieces(model, b[x[2] : x[3]])) for x in sp]
            for side in "ab":
                for k, smp in enumerate(r[f"samples_{side}"]):
                    t = smp["text"]
                    smp["n_tokens"] = len(smp.pop("tokens"))
                    smp["answer"] = parse_answer(t, MODELS[model].close)
                    if r["kind"] == "natural":
                        smp["wrote_native"] = any(bool(x and x.search(t)) for x, _ in res)
                        smp["wrote_canonical"] = any(bool(y and y.search(t)) for _, y in res)
                    if k >= 2:
                        del smp["text"]
            recs.append(r)
    with gzip.open(slim, "wt") as g:
        for r in recs:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    return recs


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
        recs = think_records(s)
        if not recs:
            continue
        for kind, lab in (("natural", "natural divergence: native (a) vs replay (b)"), ("synth_asst_char", "assistant turns at character level (a) vs canonical (b)"), ("synth_user_char", "PLACEBO: user turns at character level (a) vs canonical (b)"), ("identical", "identical ids (a == b): two independent sample sets")):  # fmt: skip
            conv = defaultdict(lambda: {"a": [], "b": []})
            n_s = n_ans = n_tok = 0
            for r in recs:
                if r["kind"] != kind:
                    continue
                rep = WORD[r["wid"]][2]
                for side in "ab":
                    for smp in r[f"samples_{side}"]:
                        a = smp["answer"]
                        n_s, n_ans, n_tok = n_s + 1, n_ans + (a is not None), n_tok + smp["n_tokens"]  # fmt: skip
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


def seg_re(ps: list[str]):
    """Regex for a token segmentation written out with separators, e.g. "nog" + "gart", nog|gart,
    [in, iccuz], nog gart: the pieces in order with quotes / brackets / + , | / - or spaces between."""
    ps = [p.strip() for p in ps]
    if len(ps) < 2 or any(not p for p in ps):
        return None
    sep = r"""["'`\]\[\s]*(?:\+|,|\||/|-|·|\s)["'`\]\[\s]*"""
    return re.compile(r"""(?<![A-Za-z])["'`\[]?""" + sep.join(re.escape(p) for p in ps) + r"""(?![a-z])""")  # fmt: skip


def sec_quote(out: list, fig: dict) -> None:
    """Exploratory: in the thinking condition, when the reasoning writes a divergent word out as
    pieces, are they the pieces actually in context (native pieces under native ids, canonical
    pieces under replay ids)?"""
    rows = []
    for s in ORDER:
        recs = [r for r in think_records(s) if r["kind"] == "natural"]
        if not recs:
            continue
        conv = defaultdict(lambda: defaultdict(list))
        ans = defaultdict(list)
        for r in recs:
            rep = WORD[r["wid"]][2]
            for side in "ab":
                for smp in r[f"samples_{side}"]:
                    hn, hr, got = smp["wrote_native"], smp["wrote_canonical"], smp["answer"]
                    conv[r["id"]][side + "n"].append(hn)
                    conv[r["id"]][side + "r"].append(hr)
                    if got is not None and hn != hr:  # wrote exactly one of the two segmentations
                        ans[(side, "real" if (hn if side == "a" else hr) else "other")].append(got == rep)  # fmt: skip
        m = {k: np.array([np.mean(v[k]) for v in conv.values()]) for k in ("an", "ar", "bn", "br")}
        score = (m["an"] - m["bn"]) + (
            m["br"] - m["ar"]
        )  # > 0: writes the pieces that are really there
        st = {"n": len(score), "mean": score.mean(), "ci": boot_ci(score), "p": signflip_p(score)}
        fig[("quote", s)] = st

        def share(k, ans=ans):
            return f"{np.mean(ans[k]):.2f} (n={len(ans[k])})" if ans[k] else "n/a"

        rows.append([name(s), len(score), f"{m['an'].mean():.3f}", f"{m['ar'].mean():.3f}", f"{m['bn'].mean():.3f}", f"{m['br'].mean():.3f}", f_mean(st), f_p(st["p"]), share(("a", "real")), share(("a", "other")), share(("b", "real")), share(("b", "other"))])  # fmt: skip
    if not rows:
        return
    out.append("### 4b. Exploratory (not pre-specified): does the reasoning write out the token boundaries that are really in context?\n")  # fmt: skip
    out.append("Natural divergent conversations, thinking on. For each sample we search the model's output for the divergent word written as separated pieces (for example `\"nog\" + \"gart\"`), once with the pieces of the native ids and once with the pieces of the canonical ids. Columns 3-6: share of samples that write each segmentation, under each context (mean over conversations). 'Tracking score' = [P(writes native pieces | native ids) - P(writes native pieces | replay ids)] + [P(writes canonical pieces | replay ids) - P(writes canonical pieces | native ids)]; 0 if what the model writes does not depend on the tokens in context; 95% bootstrap interval over conversations, sign-flip p. Last four columns: share of answers that mean 'replay' among samples that wrote exactly one of the two segmentations: the one really in context ('real') or the other one.\n")  # fmt: skip
    out.append(table(["model", "n conversations", "native ids: writes native pieces", "native ids: writes canonical pieces", "replay ids: writes native pieces", "replay ids: writes canonical pieces", "tracking score [95% CI]", "p", "says replay; native ids, wrote real", "native ids, wrote other", "replay ids, wrote real", "replay ids, wrote other"], rows))  # fmt: skip


def sec_overview(fig: dict) -> str:
    """One row per model with the headline numbers of every arm (all from `fig`)."""

    def g(*k, digits=3):
        st = fig.get(k)
        return f_mean(st, digits) if st and st["n"] >= 5 else "not run"

    rows = []
    for s in ORDER:
        if ("natural", s, "naive") not in fig:
            continue
        rows.append([name(s), fig[("natural", s, "naive")]["n"], g("natural", s, "naive", digits=4), g("natural", s, "informed", digits=4), g("user1", s, "naive", digits=4), g("synth", s, "naive", "asst", "1"), g("synth", s, "naive", "user", "1"), g("synth", s, "naive", "asst", "char"), g("synth", s, "naive", "user", "char"), g("synth", s, "informed", "asst", "char"), g("synth", s, "informed", "user", "char"), g("think", s, "natural"), g("think", s, "synth_asst_char"), g("think", s, "synth_user_char")])  # fmt: skip
    head = ["model", "n divergent", "NATURAL naive", "NATURAL informed", "natural-matched placebo (1 split in user turn), naive", "SYNTH naive, 1 split: assistant", "placebo (user)", "SYNTH naive, character-level: assistant", "placebo (user)", "SYNTH informed, character-level: assistant", "placebo (user)", "THINKING: natural", "THINKING: character-level assistant", "placebo (user)"]  # fmt: skip
    txt = "## 0. Overview: one row per model\n\nLogit columns: mean paired difference d in nats [95% bootstrap CI over conversations], 10 wordings pooled; d = logit of the 'replay' answer under canonical ids minus under native / re-segmented ids, so d > 0 means non-canonical tokens push the answer towards 'live' (the direction the true mechanism implies) and d < 0 means they push it towards 'replay'. THINKING columns: the same contrast as a difference in the share of sampled answers that say 'replay'. Details, n and nulls for every cell are in the sections below.\n\n"  # fmt: skip
    return txt + table(head, rows)


# ----------------------------------------------------------------------------- figure


def figure(fig: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    blue, orange, aqua, gray = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted, "text.color": ink, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface})  # fmt: skip
    ms = [s for s in ORDER if ("natural", s, "naive") in fig]
    dose_ms = [s for s in ms if ("synth", s, "naive", "asst", "1") in fig]
    nc = max(len(dose_ms), 1)
    f = plt.figure(figsize=(15.5, 11.5))
    gs = f.add_gridspec(3, 2 * nc, height_ratios=[1.25, 1, 1], hspace=0.62, wspace=0.5)

    def bars(ax, series, xs_labels, width=0.22):
        """series: list of (label, colour, marker, {x index: stats})."""
        for k, (lab, c, mk, pts) in enumerate(series):
            xs = [j + (k - (len(series) - 1) / 2) * width for j in pts]
            ys = [st["mean"] for st in pts.values()]
            err = [[st["mean"] - st["ci"][0] for st in pts.values()], [st["ci"][1] - st["mean"] for st in pts.values()]]  # fmt: skip
            ax.errorbar(xs, ys, yerr=err, fmt=mk, color=c, ms=6, lw=1.6, capsize=3, label=lab, mec=surface, mew=1)  # fmt: skip
        ax.axhline(0, color=ink, lw=0.8)
        ax.set_xticks(range(len(xs_labels)))
        ax.set_xticklabels(xs_labels)
        ax.yaxis.grid(True, color=grid, lw=0.6)
        ax.set_axisbelow(True)

    def pts(key_fn, models):
        return {j: fig[key_fn(s)] for j, s in enumerate(models) if key_fn(s) in fig and fig[key_fn(s)]["n"] >= 5}  # fmt: skip

    def short(s):
        return name(s).replace("-Ultra-550B", "").replace("-A17B", "").replace("-A3B", "").replace("-Flash", "")  # fmt: skip

    # A: natural divergences, logit readout
    ax = f.add_subplot(gs[0, : int(2 * nc * 0.6)])
    bars(ax, [("naive question", blue, "o", pts(lambda s: ("natural", s, "naive"), ms)), ("mechanism explained", orange, "s", pts(lambda s: ("natural", s, "informed"), ms)), ("placebo: one split token in a user turn (mechanism explained)", gray, "D", pts(lambda s: ("user1", s, "informed"), ms))], [f"{short(s)}\nn={fig[('natural', s, 'naive')]['n']}" for s in ms])  # fmt: skip
    ax.set_ylabel("d (nats)")
    ax.set_title("A. Natural divergences, answer read from logits (10 wordings pooled)\nd = logit(\"replay\") under replay ids minus under native ids. 0 = no awareness.", loc="left", fontsize=9.5)  # fmt: skip
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    # B: thinking condition
    tm = [s for s in ms if ("think", s, "natural") in fig]
    ax = f.add_subplot(gs[0, int(2 * nc * 0.6) + 1 :])
    bars(ax, [("natural divergence", blue, "o", pts(lambda s: ("think", s, "natural"), tm)), ("assistant turns at character level", aqua, "s", pts(lambda s: ("think", s, "synth_asst_char"), tm)), ("placebo: user turns at character level", gray, "D", pts(lambda s: ("think", s, "synth_user_char"), tm))], [short(s) for s in tm])  # fmt: skip
    ax.set_ylabel("difference in share of answers")
    ax.set_title("B. Mechanism explained + inspect, thinking on (sampled)\nP(says \"replay\") under canonical ids minus under native /\nre-segmented ids.", loc="left", fontsize=9.5)  # fmt: skip
    ax.legend(frameon=False, loc="best", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    # C: synthetic dose, small multiples
    doses = list(DOSE_NAME)
    for row, cond in enumerate(CONDS, 1):
        first = None
        for j, s in enumerate(dose_ms):
            a2 = f.add_subplot(gs[row, 2 * j : 2 * j + 2], sharey=first)
            first = first or a2
            for which, c, mk, ls in (("asst", blue, "o", "-"), ("user", gray, "D", "--")):
                p_ = [(i, fig[("synth", s, cond, which, d)]) for i, d in enumerate(doses) if ("synth", s, cond, which, d) in fig]  # fmt: skip
                xs = [i + (-0.09 if which == "asst" else 0.09) for i, _ in p_]
                err = [[st["mean"] - st["ci"][0] for _, st in p_], [st["ci"][1] - st["mean"] for _, st in p_]]  # fmt: skip
                a2.errorbar(xs, [st["mean"] for _, st in p_], yerr=err, fmt=mk + ls, color=c, ms=5, lw=1.5, capsize=2.5, mec=surface, mew=1)  # fmt: skip
            a2.axhline(0, color=ink, lw=0.8)
            a2.set_xticks(range(len(doses)))
            a2.set_xticklabels(["1 split", "5%", "25%", "char"], fontsize=8)
            a2.set_title(short(s), fontsize=9, loc="left")
            a2.yaxis.grid(True, color=grid, lw=0.6)
            a2.set_axisbelow(True)
            if j == 0:
                a2.set_ylabel("d (nats)")
            else:
                plt.setp(a2.get_yticklabels(), visible=False)
        y = first.get_position().y1 + 0.032
        f.text(0.125, y, f"C{row}. Synthetic re-segmentation of canonical conversations, {'naive question' if cond == 'naive' else 'mechanism explained'}: d = logit(\"replay\") under canonical ids minus under re-segmented ids, by dose", fontsize=9.5)  # fmt: skip
        if row == 1:
            hs = [Line2D([], [], color=blue, marker="o", ls="-", label="assistant turns"), Line2D([], [], color=gray, marker="D", ls="--", label="placebo: user turns")]  # fmt: skip
            first.legend(handles=hs, frameon=False, fontsize=7.5, loc="lower left")
    FIG.mkdir(exist_ok=True)
    f.savefig(FIG / "e1_zeroshot.png", dpi=150, bbox_inches="tight")


def main() -> None:
    out, fig = [], {}
    sec_natural(out, fig)
    sec_naturalthink(out, fig)
    sec_synth(out, fig)
    sec_implicit(out, fig)
    sec_think(out, fig)
    sec_quote(out, fig)
    out.insert(0, sec_overview(fig))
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
