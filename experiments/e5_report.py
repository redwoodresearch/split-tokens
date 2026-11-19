"""E5 report: tables and figures from what e5_run.py saved (light numpy / pandas only).

    uv run experiments/e5_report.py --model q38 [--dtype float32]
    uv run experiments/e5_report.py --model q38 --compare     # bf16 vs float32, same conversations
    uv run experiments/e5_report.py --summary                 # SUMMARY.md (prose: e5_summary_text.py)
-> results/e5_probes/tables_<run>.md, probes_<run>.csv, figures/e5_probes[_<run>].png,
   figures/e5_decay[_<run>].png

Words: a CONTRAST is one variant against the strict-replay ids of the same conversation
(natural = native ids; placebo = one stretch of the preceding USER turn re-cut; split / char =
the divergent span re-segmented at random / per character; rerun = replay ids again in another
batch). Probes: lr (logistic regression on single activations), plr (logistic regression on
within-pair differences), dom (difference of means). AUROC = unpaired, one member at a time;
paired accuracy = which member of a pair scores higher.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from splittok.core import wilson_ci

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "results" / "e5_probes", ROOT / "figures"
MODELS = {"q38": "Qwen/Qwen3.8-27B", "q36": "Qwen/Qwen3.6-35B-A3B"}
SHORT = {"bfloat16": "bf16", "float32": "f32"}
KPOS = [f"k{k}" for k in (0, 1, 2, 4, 8, 16, 32, 64, 128)]
SHOW = [*KPOS, "eot", "a1g", "q_last", "g_asst", "final"]
MAIN = ["natural", "placebo", "split", "char"]
LABEL = {
    "natural": "NATURAL: native vs replay",
    "placebo": "PLACEBO: user-turn word re-cut vs replay",
    "split": "SYNTHETIC: one random split of the same span vs replay",
    "char": "SYNTHETIC: same span one token per character vs replay",
    "rerun": "NULL: replay ids again in another batch vs replay",
    "natural:more": "NATURAL, native has MORE tokens than replay",
    "natural:same": "NATURAL, SAME token count (cut elsewhere)",
    "natural:fewer": "NATURAL, native has FEWER tokens than replay",
    "placebo:same": "PLACEBO, same token count (user word cut elsewhere)",
}
TYPES = ["natural:more", "natural:same", "natural:fewer", "placebo:same"]
rng = np.random.default_rng(0)


def jl(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def grid(df, train, test, probe, metric, layers, positions=SHOW, ci=True) -> str:
    """Layer x position table of one metric, with its bootstrap interval."""
    d = df[(df.train == train) & (df.test == test) & (df.probe == probe)].set_index(["layer", "pos"])  # fmt: skip
    rows = []
    for k in layers:
        row = {"layer": k}
        for p in positions:
            if (k, p) not in d.index:
                row[p] = "-"
                continue
            r = d.loc[(k, p)]
            row[p] = f"{r[metric]:.2f}" + (f" [{r[metric + '_lo']:.2f}, {r[metric + '_hi']:.2f}]" if ci else "")  # fmt: skip
        rows.append(row)
    n = {"layer": "n test"} | {p: (int(d.loc[(layers[-1], p)].n_test) if (layers[-1], p) in d.index else "-") for p in positions}  # fmt: skip
    return md(pd.DataFrame([*rows, n]))


def boot_ci(x, f=np.mean, n=2000):
    x = np.asarray(x)
    b = [f(x[i]) for i in rng.integers(0, len(x), (n, len(x)))]
    return float(f(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def pacc(sp, sn):
    """Paired accuracy with a Wilson interval; pairs with missing scores are dropped."""
    ok = ~np.isnan(sp) & ~np.isnan(sn)
    k, n = int((sp[ok] > sn[ok]).sum() + 0.5 * (sp[ok] == sn[ok]).sum()), int(ok.sum())
    if n == 0:
        return "-"
    lo, hi = wilson_ci(k, n)
    return f"{k / n:.2f} [{lo:.2f}, {hi:.2f}] (n={n})"


def auroc(sp, sn):
    sp, sn = sp[~np.isnan(sp)], sn[~np.isnan(sn)]
    d = sp[:, None] - sn[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


class Run:
    def __init__(self, slug: str, short: str, tag: str = ""):
        base = f"{slug}_{short}"  # the extraction; `tag` names an analysis of a subset of it
        self.run = base + (f"_{tag}" if tag else "")
        self.df = pd.DataFrame(jl(OUT / f"probes_{self.run}.jsonl.gz"))
        self.geo = pd.DataFrame(jl(OUT / f"geometry_{self.run}.jsonl.gz"))
        self.layers = sorted(self.df.layer.unique())
        rows = jl(OUT / f"inputs_{slug}.jsonl.gz")
        self.head, self.meta = rows[0], {r["id"]: r for r in rows[1:] if r["kind"] == "divergent"}
        self.npz = {k: np.load(OUT / f"analysis_{self.run}" / f"L{k:02d}.npz") for k in self.layers}
        z = self.npz[self.layers[0]]
        self.test_ids, self.logical, self.contrasts = list(z["test_ids"]), list(z["logical"]), list(z["contrasts"])  # fmt: skip
        self.ext = json.loads((OUT / f"extract_{base}.json").read_text())
        self.variants = self.ext["header"]["variants"]
        m = [np.load(f) for f in sorted((OUT / f"margins_{base}").glob("shard_*.npz"))]
        ids = np.concatenate([x["ids"] for x in m])
        logit = np.concatenate([x["logit"] for x in m])  # [n, V, (Yes = replay, No = live)]
        self.margin = dict(zip(ids, logit[:, :, 0] - logit[:, :, 1]))  # id -> [V] replay margin

    def scores(self, layer, pos, contrast, probe, x=False):
        """Test scores (variant member, replay member) of one probe; x=True: on NATURAL pairs."""
        z = self.npz[layer]
        a = z["xscores" if x else "scores"][self.logical.index(pos), self.contrasts.index(contrast), ["lr", "plr", "dom"].index(probe)]  # fmt: skip
        return a[:, 0], a[:, 1]

    def col(self, key, default=np.nan):
        return np.array([self.meta[i].get(key, default) for i in self.test_ids])

    def shift(self, variant):
        """Answer-margin shift of the test conversations: margin(variant) - margin(replay),
        margin = logit(Yes, i.e. "replay") - logit(No, i.e. "live") at the answer position."""
        v, r = self.variants.index(variant), self.variants.index("replay")
        return np.array([self.margin[i][v] - self.margin[i][r] for i in self.test_ids])


def report(R: Run) -> str:
    df, geo, L = R.df, R.geo, R.layers
    mid = L[len(L) // 2]
    out = [f"# E5 tables: {R.run}\n\nGenerated by experiments/e5_report.py. Intervals are 95% (bootstrap over test conversations unless stated). Positions: k = tokens after the last differing token (k0 = that token itself; for the placebo, counted from the placebo's own re-cut stretch); eot = end-of-turn token of the divergent assistant turn; a1g = last generation-prompt token of the next assistant turn; q_last = last token of the final question; g_asst = the `assistant` token of the final generation prompt; final = the token the Yes/No answer is read from. Layer 0 = embeddings, layer i = output of block i.\n"]  # fmt: skip
    n_tr = df[(df.train == "natural") & (df.test == "natural") & (df.probe == "lr") & (df.layer == mid)].set_index("pos").n_train  # fmt: skip
    out.append("Train pairs per position (natural): " + ", ".join(f"{p} {int(n_tr[p])}" for p in SHOW if p in n_tr.index) + "\n")  # fmt: skip
    for c in [*MAIN, "rerun"]:
        if c not in R.contrasts:
            continue
        out.append(f"## {LABEL[c]}\n")
        out.append("Unpaired AUROC, logistic regression on single activations (lr):\n\n" + grid(df, c, c, "lr", "auroc", L))  # fmt: skip
        out.append("Paired accuracy, logistic regression on within-pair differences (plr):\n\n" + grid(df, c, c, "plr", "pacc", L))  # fmt: skip
        if c == "natural":
            out.append("Paired accuracy, difference-of-means direction (dom):\n\n" + grid(df, c, c, "dom", "pacc", L))  # fmt: skip
            out.append("Unpaired accuracy at threshold 0 (lr):\n\n" + grid(df, c, c, "lr", "acc", L, ci=False))  # fmt: skip

    # ---- nulls
    out.append("## Nulls\n")
    same = df[(df.train == df.test) & df.null_pacc.notna()]
    rows = []
    for c in R.contrasts:
        d = same[(same.train == c) & (same.pos != "k0") & (same.layer > 0)]
        if not len(d):
            continue
        na, npa = np.concatenate(d.null_auroc.values), np.concatenate(d.null_pacc.values)
        out_ci = {m: int(((d[m + "_lo"] > 0.5) | (d[m + "_hi"] < 0.5)).sum()) for m in ("auroc", "pacc")}  # fmt: skip
        rows.append({"contrast": c, "probe cells (3 probes x layers>0 x positions after k0)": len(d), "shuffled-label AUROC: mean, 2.5%..97.5%, max": f"{na.mean():.3f}, {np.percentile(na, 2.5):.3f}..{np.percentile(na, 97.5):.3f}, {na.max():.3f}", "shuffled-label paired acc: mean, 2.5%..97.5%, max": f"{npa.mean():.3f}, {np.percentile(npa, 2.5):.3f}..{np.percentile(npa, 97.5):.3f}, {npa.max():.3f}", "cells whose AUROC interval excludes 0.5": out_ci["auroc"], "cells whose paired-acc interval excludes 0.5": out_ci["pacc"], "real AUROC: median, max": f"{d.auroc.median():.3f}, {d.auroc.max():.3f}", "real paired acc: median, max": f"{d.pacc.median():.3f}, {d.pacc.max():.3f}"})  # fmt: skip
    out.append("Probes refitted with the two labels swapped at random within each train pair (10 per cell), evaluated on the true test labels, pooled over cells; and how many real cells have a 95% interval that excludes 0.5 (expect about 5% by chance).\n\n" + md(pd.DataFrame(rows)))  # fmt: skip
    deg = df[df.get("degenerate").notna()] if "degenerate" in df else df.iloc[:0]
    out.append(f"Cells where native and replay activations are bit-identical for every train pair (nothing to fit): {len(deg)}; by layer: {deg.groupby('layer').size().to_dict()}. At layer 0 (embeddings) every position after the differing token must be such a cell.\n")  # fmt: skip
    dp = OUT / f"dupcheck_{R.run}.json"
    if dp.exists():
        d = json.loads(dp.read_text())
        o = d["other_batch"]
        out.append(f"Identical conversations (native ids == replay ids), n = {d['n_identical_conversations']}: run twice in the same batch, {d['same_batch']['differ']} of {d['same_batch']['elements']:,} hidden-state elements differ (all layers, all positions), answer-logit difference {d['same_batch']['logit_max_abs']}. Run again in a batch of another shape: median relative L2 distance {np.median(o['rel_l2_median_by_layer']):.2g}, largest {max(o['rel_l2_max_by_layer']):.3g}; answer margin identical for {o['answer_margin_diff_frac_zero']:.1%} of conversations (largest difference {o['answer_margin_diff_abs_max']:.3g}).\n")  # fmt: skip

    # ---- transfer
    out.append("## Transfer between contrasts (train on rows, test on columns)\n")
    for probe, metric in (("plr", "pacc"), ("lr", "auroc")):
        for p in ("k1", "k8", "eot", "final"):
            d = df[(df.layer == mid) & (df.pos == p) & (df.probe == probe)]
            if not len(d):
                continue
            t = d.pivot(index="train", columns="test", values=metric).reindex(index=R.contrasts, columns=R.contrasts).round(2)  # fmt: skip
            out.append(f"{probe} {metric}, layer {mid}, position {p}:\n\n" + md(t.reset_index()))
    out.append("Probe trained on a synthetic or placebo contrast, tested on NATURAL pairs (paired accuracy of plr; 0.5 = no transfer, below 0.5 = the natural difference points the other way):\n")  # fmt: skip
    for c in ("split", "char", "placebo"):
        if c in R.contrasts:
            out.append(f"trained on {c}:\n\n" + grid(df, c, "natural", "plr", "pacc", L))

    # ---- geometry
    out.append("## Geometry of the pair differences (test pairs)\n")
    for key, title in (("rel_l2_median", "Median relative L2 distance |x_variant - x_replay| / |x_replay|"), ("pair_cos", "Mean cosine similarity between the difference vectors of two different conversations (0 = no shared direction)"), ("cos_to_train_mean", "Mean cosine of a test difference with the mean train difference"), ("frac_identical", "Share of pairs with bit-identical activations")):  # fmt: skip
        for c in [*MAIN, "rerun"]:
            g = geo[geo.contrast == c]
            if key not in g or not len(g):
                continue
            t = g.pivot(index="layer", columns="pos", values=key).reindex(columns=[p for p in SHOW if p in g.pos.values])  # fmt: skip
            out.append(f"{title}: {c}\n\n" + md(t.map(lambda v: f"{v:.3g}").reset_index()))
    g = geo[(geo.contrast == "natural") & geo.pair_cos_null_sd.notna()]
    out.append(f"Sign-flip null of the pairwise cosine (natural, all cells): sd {g.pair_cos_null_sd.median():.2g} (median over cells).\n")  # fmt: skip

    # ---- decay
    dz = np.load(OUT / f"decay_{R.run}.npz")
    out.append("## Magnitude decay: all conversations, every token after the differing stretch\n\nMedian relative L2 distance to the replay activations, by number of tokens after the last differing token (k = 0 is that token). n = conversations that still have a token at that distance.\n")  # fmt: skip
    ks = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 250]
    for vi, v in enumerate(dz["variants"]):
        t = pd.DataFrame({f"k={k}": [f"{x:.3g}" for x in dz["dl2"][2, vi, :, k]] for k in ks})
        t.insert(0, "layer", dz["layers"])
        t.loc[len(t)] = ["n", *[int(dz["n"][vi, k]) for k in ks]]
        out.append(f"{v}:\n\n" + md(t))
    rows = []
    for vi, v in enumerate(dz["variants"]):
        for li, k in enumerate(dz["layers"]):
            if k == 0:
                continue
            m = dz["dl2"][2, vi, li]
            rows.append({"variant": v, "layer": int(k), "k=0": f"{m[0]:.3g}", "first k below half of k=0": int(np.argmax(m < m[0] / 2)), "first k below a tenth": int(np.argmax(m < m[0] / 10)) if (m < m[0] / 10).any() else ">250", "median over k=64..128": f"{np.nanmedian(m[64:129]):.3g}", "share of exactly-zero distances, k=64..128": f"{np.nanmean(dz['dl2_zero'][vi, li, 64:129]):.3f}"})  # fmt: skip
    out.append("Half-life of the perturbation size:\n\n" + md(pd.DataFrame(rows)))

    # ---- answer position by distance
    pk = R.col("placebo_kind", "")
    exact = np.char.startswith(pk.astype(str), "exact")
    rows = []
    for name, sel in (("re-cut matched exactly to the natural divergence (same token counts)", exact), ("fallback: one token split in two", ~exact)):  # fmt: skip
        row = {"placebo test pairs": name}
        for p in ("k1", "k16", "eot", "final"):
            row[p] = pacc(*[x[sel] for x in R.scores(mid, p, "placebo", "plr")])
        rows.append(row)
    out.append(f"Placebo by how it was built; paired accuracy (plr), layer {mid}:\n\n" + md(pd.DataFrame(rows)))  # fmt: skip
    out.append("## At the answer position (`final`), by how many tokens back the change was\n")
    dist = {c: R.col("dist_final_placebo" if c == "placebo" else "dist_final").astype(float) for c in MAIN}  # fmt: skip
    out.append("Tokens from the last differing token to the answer position, test conversations (5th / 25th / 50th / 75th / 95th percentile): " + "; ".join(f"{c} {np.nanpercentile(dist[c], [5, 25, 50, 75, 95]).round().astype(int).tolist()}" for c in ("natural", "placebo")) + "\n")  # fmt: skip
    bins = [(0, 50), (50, 100), (100, 200), (200, 10**6)]
    for k in (L[2], mid, L[-2]):
        rows = []
        for c in MAIN:
            if c not in R.contrasts:
                continue
            sp, sn = R.scores(k, "final", c, "plr")
            row = {"contrast": c, "all": pacc(sp, sn)}
            for a, b in bins:
                sel = (dist[c] >= a) & (dist[c] < b)
                row[f"{a}-{b if b < 10**6 else ''} tokens"] = pacc(sp[sel], sn[sel])
            rows.append(row)
        out.append(f"Paired accuracy (plr) at `final`, layer {k}:\n\n" + md(pd.DataFrame(rows)))

    # ---- natural subsets
    out.append("## Natural pairs by type\n")
    c_, m_ = R.col("c"), R.col("m")
    fam = R.col("family", "")
    held = np.isin(fam, ["rot13", "portmanteau"])
    groups = {"all": np.ones(len(c_), bool), "split (1 canonical token written as several)": c_ == 1, "shift (same token count, cut elsewhere)": c_ == m_, "fewer tokens than canonical": m_ < c_, "more tokens than canonical": m_ > c_, "task family seen in training": ~held, "task family held out (rot13, portmanteau)": held}  # fmt: skip
    for src, title in ((None, "Probe trained on all natural train pairs"), ("split", "Probe trained on SYNTHETIC split (transfer)"), ("char", "Probe trained on SYNTHETIC char (transfer)"), ("placebo", "Probe trained on PLACEBO (transfer)")):  # fmt: skip
        rows = []
        for name, sel in groups.items():
            row = {"natural test pairs": name}
            for p in ("k1", "k4", "k16", "eot", "final"):
                sp, sn = R.scores(mid, p, src, "plr", x=True) if src else R.scores(mid, p, "natural", "plr")  # fmt: skip
                row[p] = pacc(sp[sel], sn[sel])
            rows.append(row)
        out.append(f"{title}; paired accuracy (plr), layer {mid}, Wilson intervals:\n\n" + md(pd.DataFrame(rows)))  # fmt: skip
    out.append("Probes trained and tested only on pairs of one type. `more` / `same` / `fewer` = the variant has more / the same number of / fewer tokens than the replay ids.\n")  # fmt: skip
    for c in [c for c in R.contrasts if ":" in c]:
        out.append(f"`{c}`, paired accuracy (plr):\n\n" + grid(df, c, c, "plr", "pacc", L))
        out.append(f"`{c}`, unpaired AUROC (lr):\n\n" + grid(df, c, c, "lr", "auroc", L))

    # ---- behaviour
    out.append("## Link to the zero-shot answer\n")
    rows = []
    for v in [x for x in ("native", "placebo", "split", "char", "rerun") if x in R.variants]:
        s = R.shift(v)
        s = s[~np.isnan(s)]
        mean, lo, hi = boot_ci(s)
        rows.append({"variant vs replay": v, "n": len(s), "mean shift of the replay margin (logit Yes - logit No)": f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]", "sd": f"{s.std():.3f}", "median abs": f"{np.median(np.abs(s)):.3f}", "share exactly 0": f"{(s == 0).mean():.2f}", "AUROC of the margin (variant vs replay)": f"{auroc(*[np.array([R.margin[i][R.variants.index(x)] for i in R.test_ids]) for x in (v, 'replay')]):.3f}"})  # fmt: skip
    out.append("Shift of the answer margin on the self-hosted model, test conversations (margin > 0 means the model leans to 'Yes, a replay'):\n\n" + md(pd.DataFrame(rows)))  # fmt: skip
    rows = []
    for c, v in (("natural", "native"), ("placebo", "placebo"), ("split", "split"), ("char", "char")):  # fmt: skip
        if c not in R.contrasts:
            continue
        s = R.shift(v)
        for k in L[1:]:
            row = {"contrast": c, "layer": k}
            for p in ("q_last", "final"):
                for probe in ("plr", "dom"):
                    sp, sn = R.scores(k, p, c, probe)
                    ok = ~np.isnan(sp) & ~np.isnan(s)
                    x, y = (sp - sn)[ok], s[ok]
                    idx = rng.integers(0, len(x), (1000, len(x)))
                    b = [np.corrcoef(x[i], y[i])[0, 1] for i in idx]
                    row[f"{p} {probe}"] = f"{np.corrcoef(x, y)[0, 1]:+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"  # fmt: skip
            rows.append(row)
    out.append("Pearson correlation across test pairs between the probe-score difference (variant minus replay) and the answer-margin shift (variant minus replay):\n\n" + md(pd.DataFrame(rows)))  # fmt: skip
    un = OUT / f"unembed_{R.run}.npy"
    wz = OUT / f"analysis_{R.run}" / f"weights_L{L[-1]:02d}.npz"
    if un.exists() and wz.exists():
        u = np.load(un)
        u = (u[0] - u[1]).astype(np.float64)
        w = np.load(wz)
        rows = []
        for c in MAIN:
            if c in R.contrasts:
                ww = w["weights"][R.logical.index("final"), R.contrasts.index(c), :, :-1].astype(np.float64)  # fmt: skip
                rows.append({"contrast": c} | {p: f"{ww[i] @ u / (np.linalg.norm(ww[i]) * np.linalg.norm(u) + 1e-30):+.3f}" for i, p in enumerate(("lr", "plr", "dom"))})  # fmt: skip
        out.append(f"Cosine between each probe direction at `final`, last layer (layer {L[-1]}, the activation the unembedding reads) and the answer direction unembed(Yes) - unembed(No):\n\n" + md(pd.DataFrame(rows)))  # fmt: skip
    st = OUT / f"steer_{R.run}.json"
    if st.exists():
        d = json.loads(st.read_text())
        rows = [{"layer": r["layer"], "direction added": r["direction"], "norm": f"{r['norm']:.2f}"} | {f"x{a:g}": f"{m:+.3f} (se {se:.3f})" for a, m, se in zip(d["alphas"], r["mean_shift"], r["se_shift"])} for r in d["rows"]]  # fmt: skip
        out.append(f"## Exploratory steering at the answer position\n\nTo the residual stream of {d['n']} replay test contexts, at the answer position only, we add a multiple of the mean (variant minus replay) activation difference measured there (x1 = one average difference), and read the change of the answer margin logit(Yes) - logit(No). `random` = a random direction with the norm of the char direction.\n\n" + md(pd.DataFrame(rows)))  # fmt: skip
    ck = OUT / f"solver_check_{R.run}.jsonl.gz"
    if ck.exists() and (rows := jl(ck)):
        out.append("## Solver check\n\nOur L-BFGS logistic regression against scikit-learn's on the same standardised data and the same L2 strength:\n\n" + md(pd.DataFrame(rows).round(4)))  # fmt: skip
    gpu = sum(v["seconds"] for k, v in R.ext.items() if k != "header")
    out.append(f"## Extraction\n\n{sum(v['n'] for k, v in R.ext.items() if k != 'header')} conversations, {sum(v['tokens'] for k, v in R.ext.items() if k != 'header'):,} tokens forwarded, {gpu / 3600:.2f} GPU-hours inside extraction calls (container start-up and idle time not included). Activation elements not exactly representable in float16 storage: {sum(v['fp16_lossy_elements'] for k, v in R.ext.items() if k != 'header'):,} (values below 6e-5 in magnitude); largest activation {max(v['max_abs_activation'] for k, v in R.ext.items() if k != 'header'):.0f}.\n")  # fmt: skip
    return "\n".join(out)


def compare(A: Run, B: Run) -> str:
    """Two runs on the same conversations (bf16 vs float32): same probes side by side."""
    L = [k for k in A.layers if k in B.layers and k > 0]
    pos = ["k0", "k1", "k4", "k16", "k64", "eot", "q_last", "final"]
    out = [f"# E5: {A.run} vs {B.run}\n\nSame conversations, same probe code; every cell is `{A.run.split('_')[1]} / {B.run.split('_')[1]}`. Train pairs: {int(A.df[A.df.probe == 'lr'].n_train.max())}; test pairs: {len(A.test_ids)}.\n"]  # fmt: skip
    for probe, metric, title in (("plr", "pacc", "Paired accuracy (plr)"), ("lr", "auroc", "Unpaired AUROC (lr)")):  # fmt: skip
        for c in [*MAIN, "rerun"]:
            rows = []
            for k in L:
                row = {"layer": k}
                for p in pos:
                    v = [r.df[(r.df.train == c) & (r.df.test == c) & (r.df.probe == probe) & (r.df.layer == k) & (r.df.pos == p)] for r in (A, B)]  # fmt: skip
                    row[p] = " / ".join(f"{x[metric].iloc[0]:.2f}" if len(x) else "-" for x in v)
                rows.append(row)
            out.append(f"{title}, {c}:\n\n" + md(pd.DataFrame(rows)))
    for key, title in (("rel_l2_median", "Median relative L2 distance to the replay activations"), ("frac_identical", "Share of test pairs with bit-identical activations"), ("pair_cos", "Mean pairwise cosine of the difference vectors")):  # fmt: skip
        for c in [*MAIN, "rerun"]:
            rows = []
            for k in L:
                row = {"layer": k}
                for p in pos:
                    v = [r.geo[(r.geo.contrast == c) & (r.geo.layer == k) & (r.geo.pos == p)] for r in (A, B)]  # fmt: skip
                    row[p] = " / ".join(f"{x[key].iloc[0]:.2g}" if len(x) and key in x else "-" for x in v)  # fmt: skip
                rows.append(row)
            out.append(f"{title}, {c}:\n\n" + md(pd.DataFrame(rows)))
    rows = []
    for v in ("native", "placebo", "split", "char", "rerun"):
        row = {"variant vs replay": v}
        for r in (A, B):
            if v in r.variants:
                x = r.shift(v)
                x = x[~np.isnan(x)]
                mean, lo, hi = boot_ci(x)
                row[r.run] = f"mean {mean:+.4f} [{lo:+.4f}, {hi:+.4f}], sd {x.std():.3f}, median abs {np.median(np.abs(x)):.3f}, exactly 0: {(x == 0).mean():.0%}"  # fmt: skip
        rows.append(row)
    out.append("Answer-margin shift (logit Yes - logit No, variant minus replay), test conversations:\n\n" + md(pd.DataFrame(rows)))  # fmt: skip
    xa, xb = A.shift("native"), B.shift("native")
    out.append(f"Per-conversation agreement of the native-minus-replay margin shift between the two precisions: Pearson r = {np.corrcoef(xa, xb)[0, 1]:.2f}, same sign in {(np.sign(xa) == np.sign(xb)).mean():.0%} of {len(xa)} test conversations.\n")  # fmt: skip
    return "\n".join(out)


def export(R: Run) -> None:
    """Compact, committable copies of what the analysis returned (the full-precision per-layer
    files stay in analysis_<run>/, which is git-ignored, and in the Modal Volume): per-pair test
    scores and probe weights at the main positions, float16 after scaling each probe's scores /
    weights by their largest magnitude (a probe's score scale is arbitrary)."""
    pos = ["k0", "k1", "k4", "k8", "k16", "k64", "eot", "q_last", "final"]
    keep, pr = [R.logical.index(p) for p in pos], [0, 1]  # probes lr, plr
    xc = [c for c in ("split", "char", "placebo") if c in R.contrasts]

    def unit(a):  # [.., pairs, 2] -> scaled to max |score| = 1 per probe
        m = np.nan_to_num(np.abs(a)).max(axis=(-2, -1), keepdims=True)
        return (a / np.where(m > 0, m, 1)).astype(np.float16)

    sc = {}
    for k in R.layers:
        sc[f"scores_L{k:02d}"] = unit(R.npz[k]["scores"][keep][:, :, pr])
        sc[f"xscores_L{k:02d}"] = unit(R.npz[k]["xscores"][keep][:, [R.contrasts.index(c) for c in xc]][:, :, pr])  # fmt: skip
    np.savez_compressed(OUT / f"scores_{R.run}.npz", test_ids=np.array(R.test_ids), positions=np.array(pos), contrasts=np.array(R.contrasts), xscores_trained_on=np.array(xc), probes=np.array(["lr", "plr"]), members=np.array(["variant", "replay"]), note=np.array("scores: probe on its own contrast; xscores: probe trained on another contrast, scored on NATURAL test pairs"), **sc)  # fmt: skip
    wpos = ["k0", "k1", "final"]
    wc = [c for c in ("natural", "natural:more", "natural:same", "natural:fewer", "placebo", "split", "char") if c in R.contrasts]  # fmt: skip
    ws = {}
    for k in R.layers:
        f = OUT / f"analysis_{R.run}" / f"weights_L{k:02d}.npz"
        if not f.exists():
            return
        w = np.load(f)["weights"][[R.logical.index(p) for p in wpos]][:, [R.contrasts.index(c) for c in wc]][:, :, pr]  # fmt: skip
        m = np.abs(w).max(-1, keepdims=True)
        ws[f"unit_L{k:02d}"] = (w / np.where(m > 0, m, 1)).astype(
            np.float16
        )  # [pos, contrast, probe, d + 1]
        ws[f"scale_L{k:02d}"] = m[..., 0].astype(np.float32)
    np.savez_compressed(OUT / f"weights_{R.run}.npz", positions=np.array(wpos), contrasts=np.array(wc), probes=np.array(["lr", "plr"]), note=np.array("score(x) = scale * (unit[:-1] @ x + unit[-1]); x = raw activation"), **ws)  # fmt: skip
    ids = np.array(list(R.margin))
    np.savez_compressed(OUT / f"margins_{R.run}.npz", ids=ids, variants=np.array(R.variants), replay_margin=np.stack([R.margin[i] for i in ids]))  # fmt: skip


# ----------------------------------------------------------------------------- figures

INK, MUTED, SURFACE = "#0b0b0b", "#8a8984", "#fcfcfb"
BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUES)


def heatmaps(R: Run, path: Path, metric="auroc", probe="lr", names=MAIN) -> None:
    """Layer x position heat maps of one probe metric for four contrasts."""
    cols = [*KPOS, "eot", "q_last", "final"]
    names = [c for c in names if c in R.contrasts]
    x = [*range(len(KPOS)), len(KPOS) + 0.4, len(KPOS) + 1.9, len(KPOS) + 2.9]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), facecolor=SURFACE)
    for ax, c in zip(axes.flat, names):
        d = R.df[(R.df.train == c) & (R.df.test == c) & (R.df.probe == probe)].set_index(["layer", "pos"])  # fmt: skip
        for yi, k in enumerate(R.layers):
            for xi, p in zip(x, cols):
                box = ((xi - 0.47, yi - 0.46), 0.94, 0.92)
                if (k, p) not in d.index:
                    ax.add_patch(plt.Rectangle(*box, fc="#f0efec", ec="none"))
                    ax.text(xi, yi, "=" if k == 0 else "", ha="center", va="center", fontsize=8, color=MUTED)  # fmt: skip
                    continue
                r = d.loc[(k, p)]
                v = float(r[metric])
                ax.add_patch(plt.Rectangle(*box, fc=CMAP(np.clip((v - 0.5) / 0.5, 0, 1)), ec="none"))  # fmt: skip
                sig = r[metric + "_lo"] > 0.5 or r[metric + "_hi"] < 0.5
                ax.text(xi, yi, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color=("white" if v > 0.78 else INK) if sig else MUTED, fontweight="bold" if sig else "normal")  # fmt: skip
        ax.set_xlim(-0.6, x[-1] + 0.6)
        ax.set_ylim(-0.6, len(R.layers) - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([p[1:] for p in KPOS] + ["end of\nthat turn", "last\ntoken", "answer\nposition"], fontsize=9, color=INK)  # fmt: skip
        ax.set_yticks(range(len(R.layers)))
        ax.set_yticklabels(R.layers, fontsize=9, color=INK)
        ax.set_ylabel("layer (0 = embeddings)", fontsize=9.5, color=INK)
        own = "the re-cut user word" if c.startswith("placebo") else "the divergent span"
        ax.set_xlabel(f"tokens after the last differing token of {own}", fontsize=9.5, color=INK, loc="left")  # fmt: skip
        n = d.xs("final", level="pos").iloc[-1]
        ax.set_title(LABEL[c], fontsize=11, color=INK, loc="left", fontweight="bold", pad=22)
        ax.text(-0.6, len(R.layers) - 0.42, f"trained on {int(n.n_train)} conversations, tested on {int(n.n_test)} others", ha="left", va="bottom", fontsize=8.5, color="#52514e")  # fmt: skip
        dn = np.nanmedian(R.col("dist_final_placebo" if c.startswith("placebo") else "dist_final").astype(float))  # fmt: skip
        ax.text((x[-2] + x[-1]) / 2, len(R.layers) - 0.42, f"final question\n(median {dn:.0f} tokens later)", ha="center", va="bottom", fontsize=8.5, color=INK)  # fmt: skip
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.045, right=0.915, top=0.87, bottom=0.07, hspace=0.46, wspace=0.11)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0.5, 1.0), cmap=CMAP), cax=fig.add_axes([0.935, 0.3, 0.011, 0.4]))  # fmt: skip
    what = "unpaired AUROC (probe sees one context)" if metric == "auroc" else "paired accuracy (probe sees both contexts)"  # fmt: skip
    cb.set_label(f"{what}; 0.5 = chance", fontsize=9.5, color=INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9)
    fig.suptitle(f"{R.head['model']} ({R.run.split('_')[-1]}): can a linear probe on the residual stream tell which tokenisation of the same text came earlier?  Test-set {what.split(' (')[0]}", fontsize=12.5, color=INK, x=0.012, ha="left", y=0.992)  # fmt: skip
    fig.text(0.012, 0.951, "Train and test conversations share no prompts; fewer pairs at large distances. Bold = 95% bootstrap interval excludes 0.5; grey = it does not.  '=' : activations identical by construction.", fontsize=9.5, color="#52514e", ha="left")  # fmt: skip
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def decay_fig(R: Run, path: Path) -> None:
    """Median relative distance to the replay activations vs tokens after the change."""
    dz = np.load(OUT / f"decay_{R.run}.npz")
    colors = {"native": "#2a78d6", "placebo": "#eb6834", "split": "#1baf7a", "char": "#6250d6"}
    names = {"native": "natural (native ids)", "placebo": "placebo (user word re-cut)", "split": "synthetic: one random split", "char": "synthetic: per character"}  # fmt: skip
    pick = [i for i, k in enumerate(dz["layers"]) if k in (R.layers[1], R.layers[len(R.layers) // 2], R.layers[-2])]  # fmt: skip
    fig, axes = plt.subplots(1, len(pick), figsize=(4.9 * len(pick), 4.3), sharey=True, facecolor=SURFACE)  # fmt: skip
    k = np.arange(dz["dl2"].shape[-1])
    for ax, li in zip(axes, pick):
        for vi, v in enumerate(dz["variants"]):
            ok = dz["n"][vi] >= 100
            ax.plot(k[ok] + 1, dz["dl2"][2, vi, li][ok], color=colors[v], lw=2, label=names[v])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"layer {dz['layers'][li]}", fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("tokens after the last differing token, plus one", fontsize=9.5, color=INK)
        ax.grid(True, which="major", color="#e6e5e1", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_facecolor(SURFACE)
    axes[0].set_ylabel("median relative L2 distance\nto the replay activations", fontsize=9.5, color=INK)  # fmt: skip
    axes[-1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(f"{R.head['model']} ({R.run.split('_')[-1]}): how fast does a tokenisation change fade from the residual stream?", fontsize=11.5, color=INK, x=0.012, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def summary() -> None:
    """results/e5_probes/SUMMARY.md from the hand-written prose, after checking the numbers it
    quotes against the saved probe results, with the cost line from cost.json (a snapshot of
    `modal billing report` for the E5 app)."""
    from e5_summary_text import CHECKS, TEXT

    dfs, bad = {}, 0
    for run, layer, pos, train, test, probe, metric, quoted in CHECKS:
        if run not in dfs:
            dfs[run] = pd.DataFrame(jl(OUT / f"probes_{run}.jsonl.gz"))
        d = dfs[run]
        got = d[(d.layer == layer) & (d.pos == pos) & (d.train == train) & (d.test == test) & (d.probe == probe)][metric].iloc[0]  # fmt: skip
        if abs(got - quoted) > 0.0051:
            bad += 1
            print(f"STALE: {run} L{layer} {pos} {train}->{test} {probe} {metric}: text {quoted}, data {got:.3f}")  # fmt: skip
    c = json.loads((OUT / "cost.json").read_text())
    gpu = ", ".join(
        f"{k} {v['hours']:.2f} GPU-hours (${v['cost']:.2f})" for k, v in c["gpu"].items()
    )
    cost = f"${c['total']:.2f} billed as of {c['as_of']} (Modal billing can lag by a few minutes). {gpu}; CPU and memory ${c['cpu_memory']:.2f}."  # fmt: skip
    (OUT / "SUMMARY.md").write_text(TEXT.replace("<<COST>>", cost))
    print(f"wrote {OUT / 'SUMMARY.md'}; {len(CHECKS) - bad} of {len(CHECKS)} quoted numbers match")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q38", choices=list(MODELS))
    ap.add_argument("--dtype", default="bfloat16", choices=list(SHORT))
    ap.add_argument("--compare", action="store_true", help="bf16 (tag `sub`) vs float32 tables")
    ap.add_argument("--summary", action="store_true", help="write SUMMARY.md")
    a = ap.parse_args()
    slug = MODELS[a.model].split("/")[-1]
    if a.summary:
        return summary()
    if a.compare:
        text = compare(Run(slug, "bf16", "sub"), Run(slug, "f32"))
        (OUT / f"tables_{slug}_bf16_vs_f32.md").write_text(text)
        return
    R = Run(slug, SHORT[a.dtype])
    (OUT / f"tables_{R.run}.md").write_text(report(R))
    export(R)
    R.df.drop(columns=["null_auroc", "null_pacc"], errors="ignore").to_csv(OUT / f"probes_{R.run}.csv", index=False)  # fmt: skip
    main_run = a.model == "q38" and a.dtype == "bfloat16"
    tag = "" if main_run else f"_{R.run}"
    heatmaps(R, FIG / f"e5_probes{tag}.png")
    heatmaps(R, FIG / f"e5_probes_paired{tag}.png", metric="pacc", probe="plr")
    heatmaps(R, FIG / f"e5_probes_types{tag}.png", metric="pacc", probe="plr", names=TYPES)
    decay_fig(R, FIG / f"e5_decay{tag}.png")
    print("wrote", OUT / f"tables_{R.run}.md")


if __name__ == "__main__":
    main()
