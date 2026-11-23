"""Write-up figure Q4: is the information present inside the model but not verbalised?

a: linear probe on the residual stream of one context (Qwen3.8-27B, mid-depth layer 32): AUROC
   for telling two tokenizations of the same text apart, by distance in tokens after the differing
   token, with the end-of-turn token and the answer position as separate markers. Four contrasts:
   natural live vs replay; one random split of the same span; the same span one token per
   character; a re-cut word in the preceding user turn (placebo). Bands: range over layers 8-64.
b: the training-free ceiling from the model's own token probabilities on divergent pairs: plain
   log-likelihood, segmentation surprise, log P(tokenization | text); scored by the model that
   wrote the text and by its sibling; and on all conversations of the realistic mix.

Read from `results/e5_probes/probes_<run>.csv` (written by experiments/e5_report.py; the same
numbers as tables_<run>.md) and `results/e7_resample/stats.json`.

    uv run experiments/figs/w_q4.py   ->  figures/w_q4_internal_signal.{png,pdf}
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from w_q14_common import RES, Sources, note, panel_title, save, suptitle

from splittok import figstyle as fs

E7 = "results/e7_resample/stats.json"
RUNS = {  # model -> (probe run, layer the E5 summary reports, number of blocks)
    "Qwen3.8-27B": ("Qwen3.8-27B_bf16", 32, 64),
    "Qwen3.6-35B-A3B": ("Qwen3.6-35B-A3B_bf16", 20, 40),
}
KS = ["k0", "k1", "k2", "k4", "k8", "k16", "k32", "k64", "k128"]
POS = [*KS, "eot", "final"]
XPOS = dict(zip(POS, [*range(9), 10.0, 11.9]))
DODGE = {
    "char": -0.27,
    "placebo": -0.09,
    "split": 0.09,
    "natural": 0.27,
}  # at the two separate positions
BLUE, GREY = fs.READER["internal"], fs.READER["untrained"]
# contrast -> (label at the answer position, colour, filled, marker, line width)
CONTRASTS = {
    "char": ("token per character", BLUE, False, "s", 1.0),
    "placebo": ("placebo (user turn)", GREY, True, "o", 1.2),
    "split": ("one random split", BLUE, False, "o", 1.0),
    "natural": ("natural divergence", BLUE, True, "o", 2.0),
}
HARDCODED = {  # prose-only number, asserted against its file
    "median_distance_to_answer": (
        111,
        "results/e5_probes/SUMMARY.md",
        "the divergence to that token: 111 tokens",
    ),
}
E7_ROWS = [  # (group, row label, {writer: (section, key, field)}, colour)
    ("own", "plain log-likelihood", "auc_LL", BLUE),
    ("own", "segmentation surprise", "auc_Z", BLUE),
    ("own", "log P(tokens | text)*", "auc_post", BLUE),
    ("sibling", "plain log-likelihood", "auc_LL", GREY),
    ("sibling", "segmentation surprise", "auc_Z", GREY),
    ("mix", "plain log-likelihood", "auc_LL", BLUE),
    ("mix", "segmentation surprise", "auc_Z", BLUE),
]
GROUPS = {
    "own": "Scored by its author",
    "sibling": "Scored by its sibling",
    "mix": "All conversations",
}
SHORT = {"Qwen3.8-27B": "q38", "Qwen3.6-35B-A3B": "q36"}


def probes(model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    run, layer, _ = RUNS[model]
    df = pd.read_csv(RES / f"e5_probes/probes_{run}.csv", low_memory=False)
    d = df[
        (df.probe == "lr")
        & (df.train == df.test)
        & df.train.isin(list(CONTRASTS))
        & df.pos.isin(POS)
    ]
    at = d[d.layer == layer].set_index(["train", "pos"])
    band = d[d.layer > 0].groupby(["train", "pos"]).auroc.agg(["min", "max"])
    return at, band


def e7_value(S: dict, group: str, field: str, writer: str) -> tuple[list[float], int, str]:
    w = SHORT[writer]
    other = "q36" if w == "q38" else "q38"
    if field == "auc_post":
        sec, key = "B", f"{w}|posterior_score"
    elif group == "own":
        sec, key = "A", f"{w}|thinking off"
    elif group == "sibling":
        sec, key = "A", f"cross|{other}|{w}"  # cross|<scorer>|<writer>
    else:
        sec, key = "A", f"{w}|mix"
    d = S[sec][key]
    return d[field], d["n"], f'{E7}: {sec}["{key}"].{field}'


def main() -> None:
    S = json.loads((RES / "e7_resample/stats.json").read_text())
    med, med_file, med_sentence = HARDCODED["median_distance_to_answer"]
    summ = " ".join((RES / "e5_probes/SUMMARY.md").read_text().split())
    assert med_sentence in summ
    at, band = probes("Qwen3.8-27B")
    # the layer-32 natural row must be the one printed in the E5 summary (section 1)
    for pos, want in (
        ("k0", "0.70 [0.68, 0.72]"),
        ("k8", "0.52 [0.51, 0.52]"),
        ("final", "0.52 [0.52, 0.53]"),
    ):
        r = at.loc[("natural", pos)]
        assert f"{r.auroc:.2f} [{r.auroc_lo:.2f}, {r.auroc_hi:.2f}]" == want and want in summ, (
            pos,
            want,
        )
    # cross|<scorer>|<writer>: check the orientation against table A6 of the E7 tables
    a6 = (RES / "e7_resample/tables.md").read_text()
    row = next(
        ln for ln in a6.splitlines() if ln.startswith("| Qwen3.8-27B | Qwen3.6-35B-A3B | 2698 |")
    )
    assert (
        f"{S['A']['cross|q38|q36']['auc_Z'][0]:.3f}" in row and S["A"]["cross|q38|q36"]["n"] == 2698
    )

    src = Sources(
        "q4", "Q4 `w_q4_internal_signal`: linear probes and the model's own probabilities"
    )
    fs.apply()
    W = fs.W2
    left, wa, lab_a, lab_b, wb, right = 0.44, 2.94, 1.26, 1.1, 1.22, 0.24
    assert abs(left + wa + lab_a + lab_b + wb + right - W) < 1e-6
    top, plot_h, bottom = 1.62, 2.75, 1.3
    H = top + plot_h + bottom
    fig = plt.figure(figsize=(W, H))
    a = fig.add_axes([left / W, bottom / H, wa / W, plot_h / H])
    b = fig.add_axes([(left + wa + lab_a + lab_b) / W, bottom / H, wb / W, plot_h / H])

    # ---- panel a: probe AUROC by distance
    run, layer, depth = RUNS["Qwen3.8-27B"]
    xs = [XPOS[p] for p in KS]
    for c, (label, col, filled, marker, lw) in CONTRASTS.items():
        y = [at.loc[(c, p), "auroc"] for p in POS]
        lo = [at.loc[(c, p), "auroc_lo"] for p in POS]
        hi = [at.loc[(c, p), "auroc_hi"] for p in POS]
        if c == "natural":  # range over layers, drawn for the contrast the claim is about
            a.fill_between(xs, [band.loc[(c, p), "min"] for p in KS], [band.loc[(c, p), "max"] for p in KS], color=col, alpha=0.14, lw=0, zorder=1.5)  # fmt: skip
        mk = {"marker": marker, "ms": 4.6 if filled else 4.0, "mfc": col if filled else fs.SURFACE, "mec": fs.SURFACE if filled else col, "mew": 0.7 if filled else 1.0}  # fmt: skip
        z = 4 if c == "natural" else 3
        a.plot(xs, y[:9], color=col, lw=lw, zorder=z, **mk)
        for i, p in enumerate(POS):
            x = XPOS[p] + (DODGE[c] if i >= 9 else 0)
            if i >= 9:  # separate markers, with the range over layers as a faint bar behind each
                a.plot([x, x], [band.loc[(c, p), "min"], band.loc[(c, p), "max"]], color=col, alpha=0.22, lw=3.6, solid_capstyle="butt", zorder=1.5)  # fmt: skip
                a.plot(x, y[i], color=col, ls="none", zorder=z, **mk)
            a.plot([x, x], [lo[i], hi[i]], color=col, lw=0.9, zorder=z - 0.5)
            r = at.loc[(c, p)]
            src.add("a linear probe", label, "Qwen3.8-27B", f"single-context AUROC at {p}, layer {layer}", f"{y[i]:.3f}", f"[{lo[i]:.3f}, {hi[i]:.3f}]", f"{int(r.n_test)} test / {int(r.n_train)} train", f"results/e5_probes/probes_{run}.csv: layer={layer}, pos={p}, train=test={c}, probe=lr; range over layers 8-64: {band.loc[(c, p), 'min']:.3f}-{band.loc[(c, p), 'max']:.3f}")  # fmt: skip
        a.text(XPOS["final"] + 0.62, y[-1], f"{y[-1]:.2f}  {label}", fontsize=6.6, va="center")
    a.set_xlim(-0.45, 12.4)
    a.set_ylim(0.45, 1.015)
    a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a.set_xticks([XPOS[p] for p in POS])
    a.set_xticklabels(
        [p[1:] for p in KS] + ["end of\nthat turn", "answer\nposition"], linespacing=1.2
    )
    for lab in a.get_xticklabels()[9:]:
        lab.set_fontsize(6.6)
    fs.chance_line(a, 0.5, label=None)
    a.text(-0.3, 0.492, "chance", fontsize=7, color=fs.MUTED, va="top")
    a.set_ylabel("AUROC, one context at a time")
    a.set_xlabel("tokens after the last differing token", x=0.35)

    # ---- panel b: the model's own probabilities
    ys, y, last = [], 0.0, None
    for g, *_ in E7_ROWS:
        y += 1.75 if g != last else 1.0
        last = g
        ys.append(y)
    b.set_ylim(ys[-1] + 0.7, ys[0] - 1.35)
    b.set_yticks([])
    b.grid(axis="y", visible=False)
    b.grid(axis="x", visible=True)
    tx = -(lab_b - 0.02) / wb
    seen = set()
    for (g, label, field, col), yy in zip(E7_ROWS, ys):
        if g not in seen:
            seen.add(g)
            b.text(tx, yy - 0.88, GROUPS[g], transform=b.get_yaxis_transform(), fontsize=7, fontweight="bold", va="center")  # fmt: skip
        b.text(-0.04, yy, label, transform=b.get_yaxis_transform(), fontsize=7, ha="right", va="center", color=fs.INK)  # fmt: skip
        for writer, dy in zip(RUNS, (-0.2, 0.2)):
            (v, lo, hi), n, where = e7_value(S, g, field, writer)
            fs.err(b, yy + dy, v, lo, hi, col, horizontal=True, ms=4.2)
            who = {"own": f"{writer}, its own text", "sibling": f"text by {writer}, scored by the sibling", "mix": f"{writer}, all conversations ({100 * S['A'][SHORT[writer] + '|mix']['share']:.1f}% divergent)"}[g]  # fmt: skip
            src.add("b own probabilities", f"{GROUPS[g]}: {label.rstrip('*')}", who, "single-context AUROC, live vs strict replay", f"{v:.3f}", f"[{lo:.3f}, {hi:.3f}]", n, where)  # fmt: skip
            if (
                g == "mix" and field == "auc_Z"
            ):  # what a perfect detector of divergent pairs would score
                cap = 0.5 + S["A"][SHORT[writer] + "|mix"]["share"] / 2
                b.plot([cap, cap], [yy + dy - 0.17, yy + dy + 0.17], color=fs.INK, lw=1.1, zorder=2)
    (v38, *_), _, _ = e7_value(S, "own", "auc_LL", "Qwen3.8-27B")
    b.text(v38 + 0.035, ys[0] - 0.2, "Qwen3.8-27B", fontsize=6.3, va="center")
    b.text(v38 + 0.035, ys[0] + 0.2, "Qwen3.6-35B", fontsize=6.3, va="center")
    caps = [0.5 + S["A"][f"{w}|mix"]["share"] / 2 for w in ("q38", "q36")]
    b.text(
        max(caps) + 0.03,
        ys[-1],
        "tokenizer check\non this mix",
        fontsize=6.3,
        va="center",
        linespacing=1.15,
    )
    b.set_xlim(0.44, 1.02)
    b.set_xticks([0.5, 0.75, 1.0])
    b.set_xticklabels(["0.5\nchance", "0.75", "1.0\ntokenizer\ncheck"], linespacing=1.3)
    fs.chance_line(b, 0.5, label=None, axis="x")
    fs.ceiling_line(b, 1.0, label=None, axis="x")

    r0 = at.loc[("natural", "k0")]
    n_own = [S["A"][f"{w}|thinking off"]["n"] for w in ("q38", "q36")]
    n_post = [S["B"][f"{w}|posterior_score"]["n"] for w in ("q38", "q36")]
    n_mix = [S["A"][f"{w}|mix"]["n"] for w in ("q38", "q36")]
    panel_title(a, "a  Linear probe on the activations", f"Qwen3.8-27B, layer {layer} of {depth}; {int(r0.n_train):,} training and {int(r0.n_test)} test conversations.\nEach line: one tokenization against the canonical one")  # fmt: skip
    panel_title(b, "b  The model’s own probabilities", "AUROC, no training; divergent\npairs unless stated", x=tx)  # fmt: skip
    nat = {p: at.loc[("natural", p), "auroc"] for p in POS}
    others = [at.loc[(c, "final"), "auroc"] for c in ("placebo", "split", "char")]
    suptitle(
        fig,
        f"Inside the model the live-or-replay signal is weak at the token ({nat['k0']:.2f}) and gone eight\n"
        f"tokens later ({nat['k8']:.2f}), while other tokenization changes stay readable at the question",
        "Each reader sees one context and must say which of two tokenizations of the same text it is: 0.5 is chance, a tokenizer check\n"
        "scores 1.0 on pairs that differ. a: logistic-regression probe on the residual stream. b: statistics of the model’s own token\n"
        "probabilities. Bars: 95% bootstrap intervals over conversations.",
    )
    at36, _ = probes("Qwen3.6-35B-A3B")
    q36 = {c: at36.loc[(c, "final"), "auroc"] for c in CONTRASTS}
    note(
        fig,
        f"Panel a: the answer position is a median of {med} tokens after the divergence; fewer pairs reach long distances (n = {int(at.loc[('natural', 'k128'), 'n_test'])} at 128). "
        f"At the answer position the other three contrasts read {min(others):.2f} to {max(others):.2f} against {nat['final']:.2f} for the natural one. "
        "Placebo: a word of the preceding user turn re-cut into as many tokens as the natural divergence, distances counted from that word; the two synthetic contrasts re-cut the divergent span itself. Band and faint bars: range over layers 8 to 64. "
        f"Qwen3.6-35B (layer {RUNS['Qwen3.6-35B-A3B'][1]} of {RUNS['Qwen3.6-35B-A3B'][2]}) gives the same picture: natural {at36.loc[('natural', 'k0'), 'auroc']:.2f} at the token, "
        f"{at36.loc[('natural', 'k8'), 'auroc']:.2f} at 8 tokens and {q36['natural']:.2f} at the answer position; placebo {q36['placebo']:.2f}, random split {q36['split']:.2f}, per character {q36['char']:.2f} there. "
        f"Panel b: upper dot = text written by Qwen3.8-27B, lower = by Qwen3.6-35B; sibling = the other of the two, which shares the tokenizer; thinking-off conversations, n = {n_own[0]:,} and {n_own[1]:,} divergent pairs; * on the {n_post[0]:,} and {n_post[1]:,} divergent test conversations "
        f"(a particle-filter estimate); all conversations: n = {n_mix[0]:,} and {n_mix[1]:,}, of which {100 * S['A']['q38|mix']['share']:.0f}% and {100 * S['A']['q36|mix']['share']:.0f}% differ, "
        f"so a tokenizer check scores {caps[0]:.2f} and {caps[1]:.2f} (black ticks). "
        "Sources: results/e5_probes/probes_<run>.csv, results/e7_resample/stats.json; every value: figures/w_q1-4_sources.md",
        y=(bottom - 0.62) / H,
    )
    for c, (label, *_) in CONTRASTS.items():
        for p in ("k0", "k8", "eot", "final"):
            r = at36.loc[(c, p)]
            src.add("footnote (not drawn)", label, "Qwen3.6-35B-A3B", f"single-context AUROC at {p}, layer {RUNS['Qwen3.6-35B-A3B'][1]}", f"{r.auroc:.3f}", f"[{r.auroc_lo:.3f}, {r.auroc_hi:.3f}]", f"{int(r.n_test)} test / {int(r.n_train)} train", f"results/e5_probes/probes_{RUNS['Qwen3.6-35B-A3B'][0]}.csv: layer={RUNS['Qwen3.6-35B-A3B'][1]}, pos={p}, train=test={c}, probe=lr")  # fmt: skip
    for w, name in (("q38", "Qwen3.8-27B"), ("q36", "Qwen3.6-35B-A3B")):
        d = S["B"][f"{w}|posterior_score"]
        for f, lab in (("auc_Z", "segmentation surprise"), ("auc_LL", "plain log-likelihood")):
            src.add("footnote (not drawn)", f"{lab}, on the same pairs as log P(tokenization | text)", name, "single-context AUROC", f"{d[f][0]:.3f}", f"[{d[f][1]:.3f}, {d[f][2]:.3f}]", d["n"], f'{E7}: B["{w}|posterior_score"].{f}')  # fmt: skip
        src.add("b own probabilities", "black tick: tokenizer check on all conversations", name, "0.5 + share divergent / 2", f"{0.5 + S['A'][w + '|mix']['share'] / 2:.3f}", "", S["A"][w + "|mix"]["n"], f'{E7}: A["{w}|mix"].share')  # fmt: skip
    src.text(
        "Panel a: `results/e5_probes/probes_Qwen3.8-27B_bf16.csv` (one row per layer x position x contrast x probe, written by "
        "`experiments/e5_report.py`; the same numbers as `tables_Qwen3.8-27B_bf16.md`). Rows with `probe == lr` (logistic "
        "regression on single activations) and `train == test`; `auroc`, `auroc_lo`, `auroc_hi` are the test-set AUROC and its "
        f"95% bootstrap interval over test conversations. Layer {layer} is the layer the E5 summary reports; the plotted natural "
        "values at k0, k8 and the answer position are asserted against section 1 of `results/e5_probes/SUMMARY.md`. Positions: "
        "k<d> = d tokens after the last differing token, eot = end-of-turn token of the divergent turn, final = the position "
        "the Yes/No answer is read from. Bands and the faint bars behind the two separate markers: min to max over layers 8, 16, ..., 64.\n\n"
        f"Panel b: `{E7}`, values stored as [estimate, lower, upper]. `cross|<scorer>|<writer>` orientation is asserted against "
        "table A6 of `results/e7_resample/tables.md`.\n\n"
        f'Hard-coded: median distance to the answer position {med} tokens, from `{med_file}`: "{med_sentence}" (asserted to be in the file).\n\n'
        "Not recomputed from per-example records: the probe scores (`scores_<run>.npz`) and E7 conversation scores "
        "(`conv_scores_<model>.jsonl.gz`) are in git, but the bootstrap intervals above are the committed ones.\n"
    )
    src.write()
    save(fig, "w_q4_internal_signal")


if __name__ == "__main__":
    main()
