"""Write-up figure for Q10: what removes the signal, and what does removal cost?

a  Removal: accuracy of each reader with the live token ids kept, and after the context is
   re-tokenized canonically (E2 tokenizer check, E6 detector, E8 mark reader, E3 hidden bits).
b  Letting the model re-tokenize the stored text instead (E7 part B): how often the result has the
   live ids, and how often a trained canonicality detector flags it (E6 detector on E7's replays).
c  Cost of forcing canonical output during generation (E7 part C): change in exact-match accuracy
   on the letter-game samples where the constraint acted.

Every number is read from committed result files; the detector numbers are recomputed from the
per-conversation records and asserted against the published summaries. No inference.

    uv run experiments/figs/w_q10.py
-> figures/w_q10_defences.png, .pdf and the w_q10 section of figures/w_q9-10_sources.md
"""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.lines import Line2D
from w_q910_common import (
    Q36,
    Q38,
    V,
    canvas,
    cell,
    headline,
    jload,
    jsonl,
    md_table,
    seen,
    share,
    triple,
    write_section,
)

from splittok import figstyle as fs

DET = "q36_mixc_from_canon800"  # E6: canonicality pretraining, then natural pairs (Qwen3.6)
E6, E7, E8, E3 = "e6_canonicality", "e7_resample", "e8_replicate", "e3_canary"
C_DET, C_MARK, C_TOK, C_OFF = fs.READER["detector"], fs.READER["marker"], fs.INK, fs.NEUTRAL


# ---- panel a: before and after canonical re-tokenization -----------------------------------------
def detector_before() -> V:
    """Single-context accuracy of the E6 detector on E2's divergent test conversations: the point
    estimate is recomputed from the records (statistic of experiments/e2_report.py), the interval
    is the published one (E6's bootstrap is not reproduced here)."""
    rel = f"{E6}/eval/{DET}/e2c_nat_div.jsonl.gz"
    recs = jsonl(rel)
    a, b = np.array([r["s_pos"] for r in recs]), np.array([r["s_neg"] for r in recs])
    acc = 100 * ((a > 0).mean() + (b < 0).mean() + 0.5 * ((a == 0).mean() + (b == 0).mean())) / 2
    row = next(
        r
        for r in md_table(f"{E6}/SUMMARY.md", "### Arm 2: E2 natural live-vs-replay")
        if r["detector"] == f"`{DET}`" and r["question"] == "canonicality wording"
    )
    v, lo, hi, n = cell(row["divergent pairs"])
    assert round(acc, 1) == v and n == len({r["id"] for r in recs}), (acc, v, n)
    src = f"{rel}: s_pos, s_neg, recomputed = {E6}/SUMMARY.md, table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `{DET}` / canonicality wording (interval from the table)"
    return V(v, lo, hi, n, "balanced accuracy, live vs strict replay", src, "800 steps of canonicality pretraining, then 100 steps on isolated strings + natural pairs")  # fmt: skip


def panel_a() -> list[dict]:
    """Rows: label, colour, group, before (V), after (V), whether `after` is exact by construction."""
    m = jload("e2_detector/metrics.json")["q36"]
    tb, nul = m["tokenizer_baseline"], m["overview"]["_null"]
    assert tb["nat_div"]["acc"] == 1.0 and tb["nat_ident"]["acc"] == 0.5
    assert nul["pairs"] == nul["bit_identical"]
    ident = f"identical ids give identical outputs: {nul['bit_identical']:,} of {nul['pairs']:,} identical-id pairs of the E2 detectors scored bit-identically (e2_detector/metrics.json: q36.overview._null)"
    met = "balanced accuracy, live vs strict replay"
    rows = []
    tok_b = V(100.0, None, None, tb["nat_div"]["n"], met, "e2_detector/metrics.json: q36.tokenizer_baseline.nat_div.acc")  # fmt: skip
    tok_a = V(50.0, None, None, tb["nat_ident"]["n"], met, "e2_detector/metrics.json: q36.tokenizer_baseline.nat_ident.acc", "measured on identical-id pairs")  # fmt: skip
    rows.append({"label": "Tokenizer check", "c": C_TOK, "g": 0, "b": tok_b, "a": tok_a, "exact": True})  # fmt: skip
    det_a = V(50.0, None, None, "by construction", met, "both contexts have the same ids", ident + f"; the 200-step sibling of this detector: 50.0 [50.0, 50.0] on 500 identical pairs ({E6}/SUMMARY.md, Arm 2 table)")  # fmt: skip
    seen(f"{E6}/SUMMARY.md", "50.0 [50.0, 50.0] (n=500)", "| `q36_mixc_from_canon200` | canonicality wording |")  # fmt: skip
    rows.append({"label": "Detector LoRA trained on natural quirks", "c": C_DET, "g": 0, "b": detector_before(), "a": det_a, "exact": True})  # fmt: skip
    d = jload(f"{E8}/rep_lora_bfloat16_summary.json")["detect"]
    s = f"{d['bal_acc']:.3f} ({d['bal_acc_ci'][0]:.3f}-{d['bal_acc_ci'][1]:.3f})"
    mark_b = triple((d["bal_acc"], *d["bal_acc_ci"]), d["n"], met, f"{E8}/rep_lora_bfloat16_summary.json: detect.bal_acc" + seen(f"{E8}/tables.md", s), "self-hosted bf16, the run that mirrors E3")  # fmt: skip
    h = jload(f"{E8}/stress_lora_summary.json")
    sr, tr = h["resample"]["variants"]["strict_replay"]["says_live"], h["handling"]["template_replay"]["says_live"]  # fmt: skip
    ctl = jload(f"{E3}/arm1w_space_n1000_identical_ids_control.json")
    assert ctl["n_exactly_equal_replay"] == ctl["n"] == ctl["n_exactly_equal_native"]
    mark_a = V(50.0, None, None, "by construction", met, "both contexts have the same ids", f"the reader says \"live\" for {sr['k']} of {sr['n']} strict replays and {tr['k']} of {tr['n']} chat-template replays ({E8}/stress_lora_summary.json); {ctl['n']} of {ctl['n']} contexts re-scored bit-identically ({E3}/arm1w_space_n1000_identical_ids_control.json)")  # fmt: skip
    rows.append({"label": "Mark-trained LoRA reading its own marks", "c": C_MARK, "g": 0, "b": mark_b, "a": mark_a, "exact": True})  # fmt: skip
    for k, run in ((1, "arm2_space_k1_n2000"), (4, "arm2_space_k4_n6000"), (8, "arm2_space_k8_n6000")):  # fmt: skip
        rel = f"{E3}/{run}_summary.json"
        j = jload(rel)
        vals = []
        for key in ("e2e_read_native", "e2e_read_replay"):
            x = j[key]
            s = f"{100 * x['bit_acc']:.1f}% ({100 * x['bit_acc_ci'][0]:.1f}-{100 * x['bit_acc_ci'][1]:.1f})"
            vals.append(triple((x["bit_acc"], *x["bit_acc_ci"]), x["n"], "per-bit accuracy", f"{rel}: {key}.bit_acc" + seen(f"{E3}/tables.md", s), f"{j['k']} bits per reply, read back by the trained LoRA; n = replies"))  # fmt: skip
        lab = "1 hidden bit per reply" if k == 1 else f"{k} hidden bits per reply"
        rows.append({"label": lab, "c": C_MARK, "g": 1, "b": vals[0], "a": vals[1], "exact": False})  # fmt: skip
    for r in rows:
        for key, state in (("b", "live token ids kept"), ("a", "context re-tokenized canonically")):
            r[key].panel, r[key].row, r[key].series, r[key].model = "a", r["label"], state, Q36
    return rows


# ---- panel b: the model re-tokenizes the stored text -----------------------------------------------
KINDS = [  # key in the records, row label, key in e7 stats part B
    ("native", "live context", None),
    ("replay", "canonical replay", "natural"),
    ("rs0", "string-forced, sampled", "rs0"),
    ("greedy", "string-forced, greedy", "greedy"),
    ("pf", "particle filter with look-ahead", "pf"),
]


def panel_b() -> tuple[list[tuple[V, V]], list[V], dict]:
    """Per kind of context: (ids identical to the live ids, flagged by the detector), both for the
    Qwen3.6 thinking-off test split; plus the per-subset detector values (not plotted)."""
    B = jload(f"{E7}/stats.json")["B"]
    split = "q36|thinking off, test split"
    n_all = B[f"{split}|natural"]["n"]
    n_div, n_id = (B[f"{split} ... naturally {s}|natural"]["n"] for s in ("divergent", "identical"))
    assert n_div + n_id == n_all
    w = np.array([n_div, n_id]) / n_all
    rel = f"{E6}/eval/{DET}/e7_resampled.jsonl.gz"
    summ = jload(f"{E6}/e7_resampled_{DET}.json")
    per = defaultdict(lambda: defaultdict(list))
    div = {}
    for r in jsonl(rel):
        div[r["id"]] = r["divergent"]
        for k, _, _ in KINDS:
            if f"s_{k}" in r:
                per[r["id"]][k].append(r[f"s_{k}"] > 0)
    rng = np.random.default_rng(0)
    out, subsets = [], []
    for k, label, bk in KINDS:
        # --- ids identical to the live ids (E7 stats, whole test split)
        if bk is None:
            ident = V(100.0, None, None, n_all, "share of conversations with the live ids", "by definition")  # fmt: skip
        elif bk == "natural":
            c = B[f"{split}|natural"]["canonical"]
            kk = round(c * n_all)
            ident = share(kk, n_all, f"{E7}/stats.json: B[\"{split}|natural\"].canonical", "= share of conversations the model wrote canonically; Wilson interval computed here" + seen(f"{E7}/tables.md", f"{100 * c:.1f} ["))  # fmt: skip
            ident.metric = "share of conversations with the live ids"
        else:
            d = B[f"{split}|{bk}"]
            s = "{:.1f} [{:.1f}, {:.1f}]%".format(*(100 * x for x in d["eq_native"]))
            note = "weighted back to the split by the source" if bk == "pf" else ""
            ident = triple(d["eq_native"], d["n"], "share of conversations with the live ids", f"{E7}/stats.json: B[\"{split}|{bk}\"].eq_native" + seen(f"{E7}/tables.md", s, "| Qwen3.6-35B-A3B | thinking off, test split |"), note)  # fmt: skip
        # --- flagged by the detector: per subset (as published), then weighted to the split
        strata = []
        for sub, name in ((True, "divergent"), (False, "identical")):
            x = np.array([np.mean(per[i][k]) for i in sorted(per) if div[i] == sub and k in per[i]])
            pub = summ[f"{name} conversations: share flagged"][k]
            assert round(100 * x.mean(), 1) == pub["flagged_pct"] and len(x) == pub["n_conversations"]  # fmt: skip
            strata.append(x)
            sv = V(pub["flagged_pct"], *pub["ci"], pub["n_conversations"], "share of conversations flagged \"not canonical\"", f"{E6}/e7_resampled_{DET}.json: \"{name} conversations: share flagged\".{k}", "published per-subset value; NOT plotted (the figure shows the two subsets weighted to the split)", panel="b", row=label, series=f"detector, {'divergent' if sub else 'canonically written'} conversations only", model=Q36)  # fmt: skip
            subsets.append(sv)
        est = float(w @ [x.mean() for x in strata])
        bs = [float(w @ [x[rng.integers(0, len(x), len(x))].mean() for x in strata]) for _ in range(2000)]  # fmt: skip
        lo, hi = np.percentile(bs, [2.5, 97.5])
        flag = triple((est, lo, hi), f"{len(strata[0])}+{len(strata[1])}", "share of conversations flagged \"not canonical\"", f"{rel}: s_{k} > 0 per conversation (3 wordings averaged), recomputed", f"divergent and canonically written test conversations weighted {n_div}:{n_id} as in the test split; stratified bootstrap over conversations, 2,000 resamples")  # fmt: skip
        for v, series in (
            (ident, "ids identical to the live ids"),
            (flag, "flagged by the detector"),
        ):
            v.panel, v.row, v.series, v.model = "b", label, series, Q36
        out.append((ident, flag))
    q38 = {bk: B[f"q38|thinking off, test split|{bk}"]["eq_native"] for _, _, bk in KINDS[2:]}
    q38["natural"] = B["q38|thinking off, test split|natural"]["canonical"]
    return out, subsets, {"n_all": n_all, "n_div": n_div, "q38": q38}


# ---- panel c: canonical output enforced while generating -------------------------------------------
CELLS = [("q38|off", Q38, "off"), ("q38|on", Q38, "on"), ("q36|off", Q36, "off"), ("q36|on", Q36, "on")]  # fmt: skip
MODES = [("mask", "hard token mask"), ("retok", "re-tokenize as you go")]


def panel_c() -> tuple[list[dict], str]:
    C = jload(f"{E7}/stats.json")["C"]
    cells = []
    for key, model, th in CELLS:
        g = C[key]["checkable letter games"]
        cell = {"model": model, "thinking": th, "free": 100 * g["acted_mask"]["acc_free"], "n": g["acted_mask"]["n"]}  # fmt: skip
        assert g["acted_mask"]["acc_free"] == g["acted_retok"]["acc_free"]
        for mode, name in MODES:
            a = g[f"acted_{mode}"]
            s = "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in a["diff"]))
            note = f"free sampling {100 * a['acc_free']:.1f}% correct, with the constraint {100 * a['acc_mode']:.1f}%; {a['lost']} answers lost, {a['gained']} gained; same text as the free sample in {100 * a['same_text']:.1f}%; cluster bootstrap over prompts (source)"
            v = triple(a["diff"], a["n"], "change in exact-match accuracy, percentage points", f"{E7}/stats.json: C[\"{key}\"][\"checkable letter games\"].acted_{mode}.diff" + seen(f"{E7}/tables.md", s, "| checkable letter games |"), note)  # fmt: skip
            v.panel, v.row, v.series, v.model = "c", f"thinking {th}, affected letter-game samples", name, model  # fmt: skip
            cell[mode] = v
        cells.append(cell)
    other = [C[key][fam][f"dacc_{mode}"] for key, _, _ in CELLS for fam in ("arithmetic", "factual") for mode, _ in MODES]  # fmt: skip
    zero = [d for d in other if d[0] == 0 == d[1] == d[2]]
    rest = [d for d in other if d not in zero]
    txt = f"Arithmetic and factual questions: no change in {len(zero)} of {len(other)} comparisons"
    if rest:
        txt += "; the other: " + ", ".join("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in d)) for d in rest)  # fmt: skip
    return cells, txt + "."


# ---- drawing ---------------------------------------------------------------------------------------
def panel_title(text_at, x, top, title, sub):
    text_at(x, top, title, fontsize=9, fontweight="bold", color=fs.INK)
    text_at(x, top + 0.2, sub, linespacing=1.35)


def draw(a, b, info, c, other_txt) -> None:
    fs.apply()
    W = fs.W2
    fig, axes_at, text_at = canvas(W, 6.4)
    headline(
        text_at,
        "Canonical re-tokenization puts every reader at chance; enforcing it during generation\ncosts accuracy only when done with a hard token mask",
        "Qwen3.6-35B-A3B unless marked. Bars: 95% bootstrap intervals from the source files (Wilson where a share is a plain count).",
    )

    # ---- (a) rows of before -> after
    PITCH, X0a, Wa = 0.2, 2.72, 4.1
    slots = [("h", "Telling live from replay  (balanced accuracy)")] + [("r", r) for r in a if r["g"] == 0]  # fmt: skip
    slots += [("h", "Reading back hidden bits  (per-bit accuracy)")] + [("r", r) for r in a if r["g"] == 1]  # fmt: skip
    TA = 1.36
    panel_title(text_at, 0, TA - 0.6, "a  After canonical re-tokenization every reader is at chance", "Coloured: accuracy with the live token ids kept. Grey: the same reader after the context is re-tokenized canonically.")  # fmt: skip
    ax = axes_at(X0a, TA, Wa, PITCH * len(slots))
    ax.set_ylim(len(slots), 0)
    ax.set_xlim(43, 104.5)
    ax.set_yticks([])
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.tick_params(axis="x", pad=2)
    fs.chance_line(ax, 50, axis="x")
    ty = ax.get_yaxis_transform()
    for i, (kind, r) in enumerate(slots):
        y = i + 0.5
        if kind == "h":
            ax.text(-X0a / Wa, y + 0.08, r, transform=ty, fontsize=7.5, color=fs.MUTED, va="center", clip_on=False)  # fmt: skip
            continue
        ax.text(-(X0a - 0.14) / Wa, y, r["label"], transform=ty, fontsize=8, color=fs.INK, va="center", clip_on=False)  # fmt: skip
        vb, va = r["b"], r["a"]
        ax.annotate("", ((va.hi or va.v) + 1.0, y), ((vb.lo or vb.v) - 1.0, y), arrowprops={"arrowstyle": "-|>", "color": fs.NEUTRAL, "lw": 0.8, "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0}, zorder=2)  # fmt: skip
        if vb.lo is None:
            ax.plot([vb.v], [y], "o", color=r["c"], mec=fs.SURFACE, mew=0.8, ms=5.5, zorder=3)
        else:
            fs.err(ax, y, vb.v, vb.lo, vb.hi, r["c"], horizontal=True, markersize=5.5)
        ax.text(max(vb.v, vb.hi or 0) + 0.9, y, f"{vb.v:.1f}" if vb.v < 100 else "100", fontsize=7.5, va="center", color=fs.INK)  # fmt: skip
        if va.lo is None:
            ax.plot([va.v], [y], "o", color=C_OFF, mec=fs.SURFACE, mew=0.8, ms=5.5, zorder=3)
        else:
            fs.err(ax, y, va.v, va.lo, va.hi, C_OFF, horizontal=True, markersize=5.5)
        lab = "50 exactly" if r["exact"] else f"{va.v:.1f}"
        ax.text(min(va.v, va.lo or 99) - 0.9, y, lab, fontsize=7.5, va="center", ha="right", color=fs.INK)  # fmt: skip
    ax.set_xlabel("accuracy (%)", labelpad=2)

    # ---- (b) the model re-tokenizes the text
    TB = TA + PITCH * len(slots) + 1.32
    X0b, Wb, HB = 1.86, 1.72, 1.36
    panel_title(text_at, 0, TB - 0.83, "b  Letting the model re-tokenize the text instead\n    does not imitate a live context", "")  # fmt: skip
    axb = axes_at(X0b, TB, Wb, HB)
    order = [0, 1, None, 2, 3, 4]
    axb.set_ylim(len(order), 0)
    axb.set_xlim(-6, 106)
    axb.set_yticks([])
    axb.grid(False, axis="y")
    axb.grid(True, axis="x")
    axb.spines["bottom"].set_visible(False)
    axb.set_xticks([0, 25, 50, 75, 100])
    axb.set_xticklabels(["0", "25", "50", "75", "100%"])
    axb.tick_params(axis="x", pad=2)
    tyb = axb.get_yaxis_transform()
    for i, j in enumerate(order):
        y = i + 0.5
        if j is None:
            axb.text(-X0b / Wb, y + 0.1, "the model re-tokenizes the stored text:", transform=tyb, fontsize=7.5, color=fs.MUTED, va="center", clip_on=False)  # fmt: skip
            continue
        ident, flag = b[j]
        axb.text(-(X0b - (0.14 if j > 1 else 0)) / Wb, y, KINDS[j][1], transform=tyb, fontsize=8, color=fs.INK, va="center", clip_on=False)  # fmt: skip
        if ident.lo is None:
            axb.plot([ident.v], [y], "s", color=C_TOK, mec=fs.SURFACE, mew=0.8, ms=5.2, zorder=3)
        else:
            fs.err(axb, y, ident.v, ident.lo, ident.hi, C_TOK, horizontal=True, fmt="s", markersize=5.2)  # fmt: skip
        fs.err(axb, y, flag.v, flag.lo, flag.hi, C_DET, horizontal=True, markersize=5.5)
        for v in (ident, flag):
            left = v.v > 90 or (v is ident and v.v < flag.v and flag.v - v.v < 14) or (v is flag and v.v < ident.v and ident.v - v.v < 14)  # fmt: skip
            axb.text(v.v + (-3.5 if left else 3.5), y, f"{v.v:.0f}", fontsize=7.5, va="center", ha="right" if left else "left", color=fs.INK)  # fmt: skip
    axb.set_xlabel("share of test conversations", labelpad=2)
    ky = TB - 0.36
    for dy, mk, col, lab in ((0, "s", C_TOK, "token ids identical to the live ids"), (0.15, "o", C_DET, "flagged \"not canonical\" by the trained detector")):  # fmt: skip
        fig.add_artist(Line2D([0.06 / W], [1 - (ky + dy + 0.05) / fig.get_figheight()], marker=mk, color=col, mec=fs.SURFACE, mew=0.6, ms=5, ls="none", transform=fig.transFigure))  # fmt: skip
        text_at(0.16, ky + dy, lab)

    # ---- (c) cost of canonical output while generating
    X0c, Wc = 4.5, 1.92
    panel_title(text_at, X0c - 0.5, TB - 0.83, "c  Forcing canonical tokens while generating:\n    only the hard mask costs accuracy", "")  # fmt: skip
    text_at(X0c - 0.5, TB - 0.36, "Change in exact-match accuracy against free sampling, on\nletter-game samples whose free output was not canonical.", linespacing=1.35)  # fmt: skip
    axc = axes_at(X0c, TB, Wc, HB)
    for i, cl in enumerate(c):
        for (mode, _), dx in zip(MODES, (-0.14, 0.14), strict=True):
            v = cl[mode]
            if mode == "mask":
                fs.err(axc, i + dx, v.v, v.lo, v.hi, C_TOK, fmt="s", markersize=5.2)
            else:
                fs.err(axc, i + dx, v.v, v.lo, v.hi, C_TOK, markersize=5.5, markerfacecolor=fs.SURFACE, markeredgecolor=C_TOK, markeredgewidth=1.2)  # fmt: skip
    axc.axhline(0, color=fs.NEUTRAL, lw=0.9, zorder=1)
    axc.set_xlim(-0.5, len(c) - 0.5)
    axc.set_ylim(-34, 13)
    axc.set_yticks([-30, -20, -10, 0, 10])
    axc.set_yticklabels(["−30", "−20", "−10", "0", "+10"])
    axc.set_ylabel("percentage points", labelpad=2)
    axc.set_xticks(range(len(c)))
    axc.set_xticklabels([x["thinking"] for x in c], color=fs.INK)
    tx = axc.get_xaxis_transform()
    lab = {"transform": tx, "fontsize": 7, "color": fs.MUTED, "ha": "right", "va": "center", "linespacing": 1.25}  # fmt: skip
    axc.text(-0.62, -0.075, "thinking", **lab)
    axc.text(-0.62, -0.215, "correct when\nsampled freely", **lab)
    for i, cl in enumerate(c):
        axc.text(i, -0.215, f"{cl['free']:.0f}%", transform=tx, fontsize=7.5, color=fs.MUTED, ha="center", va="center")  # fmt: skip
    for x0, model in ((0, c[0]["model"]), (2, c[2]["model"])):
        assert c[x0 + 1]["model"] == model
        axc.plot([x0 - 0.3, x0 + 1.3], [-0.345, -0.345], transform=tx, clip_on=False, color=fs.NEUTRAL, lw=0.8)  # fmt: skip
        axc.text(x0 + 0.5, -0.375, fs.MODEL_SHORT[model], transform=tx, fontsize=7.5, color=fs.INK, ha="center", va="top")  # fmt: skip
    last = c[-1]
    axc.text(len(c) - 0.42, 0, "free\nsampling", fontsize=7, color=fs.MUTED, va="center", linespacing=1.2)  # fmt: skip
    axc.text(len(c) - 0.42, last["mask"].v, "hard\ntoken mask", fontsize=7.5, color=fs.INK, va="center", linespacing=1.2)  # fmt: skip
    axc.text(len(c) - 0.42, last["retok"].v - 5.5, "re-tokenize\nas you go", fontsize=7.5, color=fs.INK, va="center", linespacing=1.2)  # fmt: skip

    n = info
    q = n["q38"]
    foot = (
        f"a: the first three grey points are exact, because two re-tokenized contexts have identical ids. b: thinking-off test split, {n['n_all']:,} conversations, {n['n_div']:,} of them\n"
        f"differ from their canonical replay; the detector is the LoRA of panel a, its flags on divergent and on canonically written conversations weighted as in the split.\n"
        f"Qwen3.8-27B, ids identical: canonical {100 * q['natural']:.0f}%, sampled {100 * q['rs0'][0]:.0f}%, greedy {100 * q['greedy'][0]:.0f}%, particle filter {100 * q['pf'][0]:.0f}%. c: {' / '.join(str(x['n']) for x in c)} affected samples, cluster bootstrap over\n"
        f"prompts. {other_txt} Every value: figures/w_q9-10_sources.md."
    )
    text_at(0, TB + HB + 0.8, foot, fontsize=6.5, linespacing=1.4)
    fs.save(fig, "w_q10_defences")


def main() -> None:
    a = panel_a()
    b, subsets, info = panel_b()
    c, other_txt = panel_c()
    draw(a, b, info, c, other_txt)
    vals = [r[k] for r in a for k in ("b", "a")] + [v for pair in b for v in pair] + subsets
    vals += [cell[m] for cell in c for m, _ in MODES]
    q = info["q38"]
    extra = [
        'Panel a: "by construction" rows are not measurements of this reader: once both contexts are re-tokenized canonically their ids are identical, so any deterministic reader returns the same output for both and the accuracy is exactly 50; the notes give the checks that were run.',
        "",
        f"Panel b, not plotted: Qwen3.8-27B, share of test-split conversations with the live ids: canonical replay {100 * q['natural']:.1f}, string-forced sampled {100 * q['rs0'][0]:.1f}, greedy {100 * q['greedy'][0]:.1f}, particle filter with look-ahead {100 * q['pf'][0]:.1f} (e7_resample/stats.json, part B). The detector was run on Qwen3.6 conversations only.",
        "",
        f"Panel c: levels are in the notes; no interval exists in the source for the levels on affected samples (only for the paired differences). {other_txt} (e7_resample/stats.json: C[cell][arithmetic|factual].dacc_mask / dacc_retok).",
    ]
    intro = "`figures/w_q10_defences.png`. Panel a: accuracy with live ids kept and after canonical re-tokenization. Panel b: Qwen3.6-35B-A3B thinking-off test split. Panel c: change in exact-match accuracy on affected letter-game samples."
    write_section("w_q10", "Q10: w_q10_defences", intro, vals, extra)
    for v in vals:
        ci = "" if v.lo is None else f"[{v.lo:.1f}, {v.hi:.1f}]"
        print(f"{v.panel} {v.row[:42]:42s} {v.series[:40]:40s} {v.v:6.1f} {ci} n={v.n}")
    print(other_txt)


if __name__ == "__main__":
    main()
