"""Write-up headline figure: who can tell live tokens from a replay of the same text?

Restyled with splittok.figstyle from experiments/make_headline.py (data readers copied from it).
Panel (a): detection of a live context (the token ids the model sampled) against a strict replay
(the identical text, canonically re-tokenized), one context at a time. One block of rows per KIND
OF DIFFERENCE, from natural to deliberate; one row per READER. Panel (b): how often a conversation
differs from its replay at all, which caps any detector on real traffic.

New against figures/headline.png: reader colours of figstyle (untrained grey, training-free
internal signals blue, detector LoRAs orange, mark LoRA aqua), "mark" for the trained marker, the
Qwen3.8 canonicality-pretrained detector, and the two minimal-training readers of appendix B.

Every number is read from committed result files (json, jsonl.gz, markdown tables). A value read
from json is also asserted to appear, as printed, in that experiment's own markdown table. The only
hard-coded result is in HARDCODED and is asserted against its source text. No inference.

    uv run experiments/figs/w_headline.py
-> figures/w_headline.png, .pdf and figures/w_headline_sources.md
"""

import gzip
import json
import re
from functools import cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from w_q910_common import (
    FIG,
    Q35,
    Q36,
    Q38,
    RES,
    V,
    cell,
    jload,
    md_table,
    seen,
    text,
    tint,
    wilson,
)

from splittok import figstyle as fs

# ---- the only hard-coded result -------------------------------------------------------------
HARDCODED = {
    # Share of thinking-off conversations that are divergent, Qwen3.5-397B-A17B.
    # Source: results/e1_zeroshot/HEADER.md, section "What was run", bullet "Data":
    #   "Qwen3.5-397B-A17B 714 divergent of 3,868"  (no table or json holds these two counts;
    #   results/e0b_thinking/SUMMARY.md quotes the same set as 18.5%). Asserted in panel_b().
    "q35_thinking_off": {
        "k": 714,
        "n": 3868,
        "file": "e1_zeroshot/HEADER.md",
        "text": "Qwen3.5-397B-A17B 714 divergent of 3,868",
    },
}
# ---- analysis choices (not results) ----------------------------------------------------------
# Probe layer per model = the mid-depth layer results/e5_probes/SUMMARY.md reports (section 1
# and 4 for the 27B: layer 32 of 64; section 8 for the 35B: layer 20 of 40). Not chosen on test.
PROBE = {Q36: ("Qwen3.6-35B-A3B_bf16", 20), Q38: ("Qwen3.8-27B_bf16", 32)}
# E2 detectors that stand for each trained reader (same recipe on both models where it exists).
SYN_CKPT = {Q36: "q36_synpre_s0", Q38: "q38_synpre_s0"}  # synthetic only, low + high dose
NAT_CKPT = {Q36: "q36_s2f_auxq_s0"}  # natural pairs, auxiliary target + distance curriculum
CANON_CKPT = {Q36: "q36_mixc_from_canon800", Q38: "q38_mixc_from_canon200"}  # E6
ICFT_RUN = {Q36: "q36_nat_k1000_n8640_s0", Q38: "q38_nat_k1000_n8640_s0"}  # E14 headline config
REWIRE_RUN = "q38_cur_n512_sel_l6e-4_s0"  # E15 pre-specified primary configuration
E2COL = {
    "nat": "natural divergent, full conversation",
    "split": "synthetic: 1 split",
    "char": "synthetic: everything char-level",
}


def named(v: V, panel: str, group: str, row: str, model: str) -> V:
    v.panel, v.row, v.series, v.model = panel, group, row, model
    return v


# ---- readers of each result file -------------------------------------------------------------
def e2(model: str, ckpt: str, kind: str, note: str = "") -> V:
    mk = {Q36: "q36", Q38: "q38"}[model]
    d = jload("e2_detector/metrics.json")[mk]["overview"][ckpt][E2COL[kind]]
    v, lo, hi = (100 * x for x in d["acc"])
    chk = seen("e2_detector/tables.md", f"{v:.1f} [{lo:.1f}, {hi:.1f}]", f"(`{ckpt}`) |")
    src = f'e2_detector/metrics.json: {mk}.overview.{ckpt}["{E2COL[kind]}"].acc'
    return V(v, lo, hi, d["n_convs"], "balanced accuracy", src + chk, note)


def e2_other_syn(kind: str) -> str:
    ov = jload("e2_detector/metrics.json")["q36"]["overview"]
    vals = {c: 100 * ov[c][E2COL[kind]]["acc"][0] for c in ("q36_syn_s0", "q36_synheavy_s0")}
    return "; ".join(f"{c}: {v:.1f}" for c, v in vals.items())


def e3(rel: str, key: str, note: str = "", tables: str = "") -> V:
    d = jload(rel)[key]
    v, lo, hi = 100 * d["bal_acc"], *(100 * x for x in d["bal_acc_ci"])
    s = f"{v / 100:.3f} ({lo / 100:.3f}-{hi / 100:.3f})"
    chk = seen(tables, s) if tables else ""
    return V(v, lo, hi, d["n"], "balanced accuracy", f"{rel}: {key}.bal_acc" + chk, note)


@cache
def e5_rows(run: str) -> list[dict]:
    with gzip.open(RES / f"e5_probes/probes_{run}.jsonl.gz", "rt") as f:
        return [json.loads(ln) for ln in f]


def e5(model: str, contrast: str, note: str = "") -> V:
    run, layer = PROBE[model]
    want = (layer, "final", contrast, contrast, "lr")
    key = ("layer", "pos", "train", "test", "probe")
    r = next(r for r in e5_rows(run) if tuple(r.get(k) for k in key) == want)
    s = f"{r['auroc']:.2f} [{r['auroc_lo']:.2f}, {r['auroc_hi']:.2f}]"
    chk = seen(f"e5_probes/tables_{run}.md", s, f"| {layer} |")
    src = f"e5_probes/probes_{run}.jsonl.gz: layer={layer}, pos=final, train=test={contrast}, probe=lr"
    lo_, hi_, best = e5_range(model, contrast)
    note = f"layer {layer} (mid-depth); over the probed layers {lo_:.1f} to {hi_:.1f} (best: layer {best}); accuracy at threshold 0 = {100 * r['acc']:.1f}. {note}"
    v, lo, hi = (100 * r[k] for k in ("auroc", "auroc_lo", "auroc_hi"))
    return V(v, lo, hi, int(r["n_test"]), "AUROC x100", src + chk, note)


def e5_range(model: str, contrast: str) -> tuple[float, float, int]:
    """Lowest and highest answer-position AUROC x100 over the probed layers, and the best layer."""
    want = ("final", contrast, contrast, "lr")
    key = ("pos", "train", "test", "probe")
    rows = e5_rows(PROBE[model][0])
    v = {r["layer"]: 100 * r["auroc"] for r in rows if tuple(r.get(k) for k in key) == want}
    return min(v.values()), max(v.values()), max(v, key=v.get)


def e6(model: str) -> V:
    """E6 detector (canonicality pretraining, then natural pairs), canonicality wording."""
    ck = CANON_CKPT[model]
    row = next(
        r
        for r in md_table("e6_canonicality/SUMMARY.md", "### Arm 2: E2 natural live-vs-replay")
        if r["detector"] == f"`{ck}`" and r["question"] == "canonicality wording"
    )
    v, lo, hi, n = cell(row["divergent pairs"])
    src = f"e6_canonicality/SUMMARY.md: table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `{ck}` / canonicality wording, column 'divergent pairs'"
    note = {
        Q36: "800 steps of canonicality pretraining, then 100 steps on isolated strings + natural pairs",
        Q38: "NOT the same recipe as the Qwen3.6 point: 200 steps of canonicality pretraining, then 150 steps on isolated strings + natural pairs (no 800-step run exists for Qwen3.8)",
    }[model]
    return V(v, lo, hi, n, "balanced accuracy", src, note)


def e7(part: str, key: str, stat: str, note: str) -> V:
    d = jload("e7_resample/stats.json")[part][key]
    v, lo, hi = (100 * x for x in d[stat])
    chk = seen("e7_resample/SUMMARY.md", f"{v / 100:.3f} [{lo / 100:.3f}, {hi / 100:.3f}]")
    src = f'e7_resample/stats.json: {part}["{key}"].{stat}'
    return V(v, lo, hi, d["n"], "AUROC x100", src + chk, note)


def e8(run: str, note: str) -> V:
    rel = f"e8_replicate/{run}_summary.json"
    return e3(rel, "detect", note, "e8_replicate/tables.md")


def e8_pooled() -> list[tuple[int, float]]:
    pat = r"All self-hosted samples together \((\d+) conversations\).*balanced accuracy ([\d.]+)\."
    return [(int(n), 100 * float(b)) for n, b in re.findall(pat, text("e8_replicate/tables.md"))]


def e14(model: str) -> V:
    """Parameter-constrained fine-tuning, the pre-specified headline run (1,000 numbers)."""
    run = ICFT_RUN[model]
    assert "_k1000_" in run  # the row label says "1,000 numbers trained"
    d = jload("e14_icft/metrics.json")[f"{run}|nat_div|all"]
    v, lo, hi = (100 * x for x in d["acc"])
    chk = seen("e14_icft/SUMMARY.md", f"{v:.1f} [{lo:.1f}, {hi:.1f}]", f"| `{run}` |")
    note = "1,000 randomly chosen numbers of a rank-1 attention LoRA, 8,640 training examples through a four-stage curriculum; pre-specified headline configuration"
    return V(v, lo, hi, d["n_convs"], "balanced accuracy", f'e14_icft/metrics.json: "{run}|nat_div|all".acc' + chk, note)  # fmt: skip


def e15() -> tuple[V, int]:
    """Sparse rewiring, the pre-specified primary configuration; also its number of neurons."""
    d = jload("e15_rewire/metrics.json")[REWIRE_RUN]["nat_div"]["all"]
    v, lo, hi = (100 * x for x in d["acc"])
    row = next(r for r in md_table("e15_rewire/tables.md", "## Every configuration that was run") if r["run"] == f"`{REWIRE_RUN}`")  # fmt: skip
    assert row["test %"] == f"{v:.1f} [{lo:.1f}, {hi:.1f}]"
    neurons = int(row["neurons changed"].replace(",", ""))
    note = f"read weights of {neurons} MLP neurons changed (dense phase, then selection at penalty {row['penalty']}), {row['pairs']} training pairs in a four-stage curriculum; pre-specified primary configuration"
    src = f"e15_rewire/metrics.json: {REWIRE_RUN}.nat_div.all.acc; printed as `{row['test %']}` in e15_rewire/tables.md"
    return V(v, lo, hi, d["n_items"], "balanced accuracy", src, note), neurons


# ---- panel (a): kind of difference x reader ---------------------------------------------------
READERS = {  # key -> (row label, family, hollow marker = AUROC)
    "ans": ("Untrained model's answer", "untrained", False),
    "probe": ("Linear probe on activations", "internal", True),
    "llz": ("Own likelihood: surprise score", "internal", True),
    "llpf": ("Own likelihood: particle filter", "internal", True),
    "icft": ("Rank-1 LoRA, 1,000 numbers trained", "detector", False),
    "rewire": ("{n} rewired MLP neurons", "detector", False),
    "syn": ("LoRA trained on synthetic splits", "detector", False),
    "nat": ("LoRA trained on natural pairs", "detector", False),
    "canon": ("LoRA: canonicality, then natural", "detector", False),
    "canary": ("Mark-trained LoRA", "marker", False),
    "rep": ("    self-hosted replication", "marker", False),
    "all": ("Every reader, tokenizer included", "all", False),
}
KINDS = {  # key -> (title, description)
    "nat": ("Natural accidental divergence", "the model's own non-canonical tokens, typically 2"),
    "split": ("One random split", "synthetic: one token of a canonical reply cut in two"),
    "char": (
        "Character-level re-segmentation",
        "synthetic: assistant turns, a token per character",
    ),
    "canary": ("Trained mark", "a marker the fine-tuned model writes into its own tokenization"),
    "ident": ("After re-tokenization", "both contexts canonical, so their token ids are identical"),
}
FAMILY = {  # legend label and colour: figstyle's reader meanings
    "untrained": ("untrained model's answer", fs.READER["untrained"]),
    "internal": ("training-free internal signal", fs.READER["internal"]),
    "detector": ("trained to detect replays", fs.READER["detector"]),
    "marker": ("LoRA trained to write and read its own mark", fs.READER["marker"]),
    "all": ("", fs.MUTED),
}


def panel_a() -> tuple[dict[str, dict[str, dict[str, V]]], int]:
    """kind -> reader -> model -> V; and the number of rewired neurons (for the row label)."""
    span = "The synthetic variant re-cuts only the one divergent span, not whole turns."
    a: dict = {k: {} for k in KINDS}
    for kind, contrast in (("nat", "natural"), ("split", "split"), ("char", "char")):
        a[kind]["ans"] = {
            Q36: e2(Q36, "base_q36", kind, "answer taken at face value"),
            Q38: e2(Q38, "base_q38", kind, "answer taken at face value"),
        }
        pn = "" if kind == "nat" else span
        a[kind]["probe"] = {Q36: e5(Q36, contrast, pn), Q38: e5(Q38, contrast, pn)}
        if kind == "nat":
            zn = "segmentation surprise Z; all divergent thinking-off conversations"
            pf = "log P(tokenisation | string) from the particle filter; divergent test split"
            a[kind]["llz"] = {
                Q36: e7("A", "q36|thinking off", "auc_Z", zn),
                Q38: e7("A", "q38|thinking off", "auc_Z", zn),
            }
            a[kind]["llpf"] = {
                Q36: e7("B", "q36|posterior_score", "auc_post", pf),
                Q38: e7("B", "q38|posterior_score", "auc_post", pf),
            }
            a[kind]["icft"] = {Q36: e14(Q36), Q38: e14(Q38)}
            rew, neurons = e15()
            a[kind]["rewire"] = {Q38: rew}
        sn = "synthetic only, low + high dose; other synthetic-only adapters: " + e2_other_syn(kind)
        a[kind]["syn"] = {
            Q36: e2(Q36, SYN_CKPT[Q36], kind, sn),
            Q38: e2(Q38, SYN_CKPT[Q38], kind, "synthetic only, low + high dose"),
        }
        nn = "auxiliary quote target + distance curriculum, live/replay questions"
        a[kind]["nat"] = {Q36: e2(Q36, NAT_CKPT[Q36], kind, nn)}
    a["nat"]["canon"] = {Q36: e6(Q36), Q38: e6(Q38)}

    files = {Q36: "arm1w_space_n1000", Q38: "arm1w_space_n1000_Qwen3.8-27B"}
    runs = {Q36: "rep_lora_bfloat16", Q38: "rep_lora27_bfloat16"}
    pooled = dict(zip((Q36, Q38), e8_pooled(), strict=True))
    a["canary"]["ans"], a["canary"]["canary"], a["canary"]["rep"] = {}, {}, {}
    for m in (Q36, Q38):
        rel = f"e3_canary/{files[m]}_summary.json"
        bn = "untrained base model reading the mark LoRA's conversations"
        a["canary"]["ans"][m] = e3(rel, "e2e_base_reader", bn)
        cn = "1,000 training conversations, Tinker; reads turns it sampled itself"
        a["canary"]["canary"][m] = e3(rel, "e2e_detect", cn, "e3_canary/tables.md")
        rn = f"same adapter merged into public weights, bf16, the run that mirrors E3; all self-hosted samples pooled: {pooled[m][1]:.1f} ({pooled[m][0]} conversations, no CI in source)"
        a["canary"]["rep"][m] = e8(runs[m], rn)
    a["ident"]["all"] = {}
    for m, mk in ((Q36, "q36"), (Q38, "q38")):
        d = jload("e2_detector/metrics.json")[mk]
        nul, tok = d["overview"]["_null"], d["tokenizer_baseline"]["nat_ident"]
        assert nul["pairs"] == nul["bit_identical"] and tok["acc"] == 0.5
        src = f"e2_detector/metrics.json: {mk}.overview._null and {mk}.tokenizer_baseline.nat_ident.acc"
        note = f"{nul['bit_identical']} of {nul['pairs']} identical-id pairs (all E2 detectors x wordings) scored bit-identically, so accuracy is exactly 50; tokenizer check 50 on {tok['n']} identical pairs"
        a["ident"]["all"][m] = V(50.0, 50.0, 50.0, nul["pairs"], "balanced accuracy", src, note)
    for kind, readers in a.items():
        for rk, by_model in readers.items():
            for m, val in by_model.items():
                named(val, "a", KINDS[kind][0], READERS[rk][0].strip().format(n=neurons), m)
    return a, neurons


def tokenizer_line() -> list[V]:
    """The tokenizer check: 100 on every set that differs (drawn as the reference line)."""
    out = []
    tb = jload("e2_detector/metrics.json")["q36"]["tokenizer_baseline"]
    for kind, key in (("nat", "nat_div"), ("split", "syn_split_n1"), ("char", "syn_char_all")):
        src = f"e2_detector/metrics.json: q36.tokenizer_baseline.{key}.acc"
        v = V(100 * tb[key]["acc"], None, None, tb[key]["n"], "balanced accuracy", src)
        out.append(named(v, "a", KINDS[kind][0], "Tokenizer check (reference line)", Q36))
    d = jload("e3_canary/arm1w_space_n1000_summary.json")["convs_divergent"]
    src = "e3_canary/arm1w_space_n1000_summary.json: convs_divergent (every conversation differs from its replay, so the check separates all pairs)"
    v = V(100 * d["rate"], None, None, d["n"], "balanced accuracy", src)
    out.append(named(v, "a", KINDS["canary"][0], "Tokenizer check (reference line)", Q36))
    assert all(val.v == 100.0 for val in out)
    return out


# ---- panel (b): share of conversations that differ from their replay ---------------------------
CONDS = [  # key, label line 1, label lines 2-3
    ("off", "Thinking off", "letter-game-heavy\nmix, T = 1.0"),
    ("ord07", "Reasoning kept", "ordinary tasks\nT = 0.7"),
    ("ord10", "Reasoning kept", "ordinary tasks\nT = 1.0"),
    ("prov10", "Reasoning kept", "letter-game-heavy\nmix, T = 1.0"),
    ("canary", "Mark LoRA", "ordinary instructions\nthinking off"),
]


def panel_b() -> dict[str, dict[str, V]]:
    b: dict = {c[0]: {} for c in CONDS}
    met = "share of conversations divergent"
    t7 = md_table("e0_natural_rate/SUMMARY.md", "### 7. Multi-turn natural conversation datasets")
    for r in t7:
        v, lo, hi, n = cell(r["conversations divergent"])
        src = f"e0_natural_rate/SUMMARY.md: table 7, row {r['model']}, column 'conversations divergent'"
        b["off"][r["model"]] = V(v, lo, hi, n, met, src, "Wilson interval (source)")
    h = HARDCODED["q35_thinking_off"]
    assert h["text"] in text(h["file"]), "hard-coded Qwen3.5-397B counts no longer match the source"
    lo, hi = wilson(h["k"], h["n"])
    assert f"{100 * h['k'] / h['n']:.1f}%" in text("e0b_thinking/SUMMARY.md")
    src = f'{h["file"]}: "{h["text"]}" (HARDCODED in the script, asserted against the file)'
    note = "Wilson interval computed here from the two counts; set generated by e1_gen.py with a slightly different task mix (75% letter games)"
    b["off"][Q35] = V(100 * h["k"] / h["n"], lo, hi, h["n"], met, src, note)
    t2 = md_table("e0b_thinking/tables.md", "### 2. Share of conversations that are divergent")
    for r in t2:
        key = {
            ("ordinary", "0.7"): "ord07",
            ("ordinary", "1.0"): "ord10",
            ("provoking", "1.0"): "prov10",
        }
        k = key.get((r["mix"], r["T"]))
        if k:
            v, lo, hi, _ = cell(r["divergent anywhere"])
            src = f"e0b_thinking/tables.md: table 2, row {r['model']} / {r['mix']} / T={r['T']}, column 'divergent anywhere'"
            b[k][r["model"]] = V(v, lo, hi, int(r["n"]), met, src, "Wilson interval (source)")
    for m, f in ((Q36, "arm1w_space_n1000"), (Q38, "arm1w_space_n1000_Qwen3.8-27B")):
        d = jload(f"e3_canary/{f}_summary.json")["convs_divergent"]
        seen("e3_canary/tables.md", f"100.0% ({d['k']}/{d['n']})")
        src = f"e3_canary/{f}_summary.json: convs_divergent"
        b["canary"][m] = V(100 * d["rate"], *(100 * x for x in d["ci"]), d["n"], met, src)
    for cond in CONDS:
        for m, val in b[cond[0]].items():
            named(val, "b", f"{cond[1]}, {cond[2]}".replace("\n", " "), m, m)
    return b


# ---- drawing ----------------------------------------------------------------------------------
INK, INK2, MUTED, GRID, BG = fs.INK, fs.MUTED, fs.NEUTRAL, fs.GRID, fs.SURFACE
SHADE = {Q38: "#b4b3ae", Q36: "#45443f", Q35: "#7d7c77"}  # panel (b) bars: neutral, not MODEL hues
W = fs.W2  # figure width in inches; the height follows from the content
X0, PW = 2.62, 3.36  # panel (a) plot area: left edge and width; row labels sit to its left
XV = {Q36: 6.56, Q38: 7.13}  # right edges of the two value columns
XLIM = (41.0, 102.2)
TA = 1.2  # top of panel (a)
ROW, HEAD, PAD = 0.152, 0.205, 0.03  # row pitch, group-header height, space after a group


def draw(a: dict, b: dict, neurons: int) -> None:
    fs.apply()
    # geometry of panel (a): y in inches from the top of the panel
    ys, y = {}, 0.0
    for kind in KINDS:
        ys[kind, None] = y + HEAD * 0.5
        y += HEAD
        for rk in READERS:
            if rk in a[kind]:
                ys[kind, rk] = y + ROW / 2
                y += ROW
        y += PAD
    HA = y
    TB = TA + HA + 1.09  # top of panel (b): title line
    TB2, HB = TB + 0.64, 0.95  # its plot area
    H = TB2 + HB + 0.7

    fig = plt.figure(figsize=(W, H))
    ov = fig.add_axes([0, 0, 1, 1])  # overlay in inches, origin top-left, for text and keys
    ov.set_xlim(0, W)
    ov.set_ylim(H, 0)
    ov.axis("off")
    rend = fig.canvas.get_renderer()

    def t(x, y, s, size=8.0, color=INK, **kw):
        kw.setdefault("va", "center")
        return ov.text(x, y, s, fontsize=size, color=color, **kw)

    def right_of(txt):  # right edge of a text object, in inches
        return ov.transData.inverted().transform(txt.get_window_extent(rend).get_points())[1][0]

    def dot(ax, x, y, hue, hollow=False, light=False, marker="o", size=5.8):
        c = tint(hue, 0.5) if light else hue
        ms = (size - 1.1 if light else size) * (0.86 if marker == "D" else 1)
        if hollow:
            kw = {"mfc": BG, "mec": c, "mew": 1.25, "ms": ms - 0.9}
        else:
            kw = {"mfc": c, "mec": BG, "mew": 0.7, "ms": ms}
        ax.plot([x], [y], marker=marker, ls="none", zorder=4 if light else 5, clip_on=False, **kw)

    def key(x, y, items, size=7.5):  # items: (draw_swatch(x, y), label)
        for swatch, lab in items:
            swatch(x, y)
            x = right_of(t(x + 0.085, y, lab, size, INK2)) + 0.17

    # ---- title, what is measured, keys
    t(0, 0.1, "Who can tell live tokens from a replay of the same text?", 10.5, weight="bold")
    sub = (
        "Live context: the token ids the model sampled. Replay: the same text, re-tokenized. Each reader sees one context and says which it is,",
        "on pairs whose ids differ. 50 is chance, a tokenizer check scores 100. Blocks run from natural to deliberate differences.",
    )
    for i, s in enumerate(sub):
        t(0, 0.33 + 0.14 * i, s, 7.5, INK2)
    key(
        0.05,
        0.68,
        [
            (lambda x, y: dot(ov, x, y, INK2, size=5.4), "balanced accuracy"),
            (lambda x, y: dot(ov, x, y, INK2, hollow=True, size=5.4), "AUROC × 100 (italic)"),
            (lambda x, y: ov.plot([x - 0.05, x + 0.05], [y, y], color=INK2, lw=1.1), "95% CI"),
            (lambda x, y: dot(ov, x, y, INK2, size=5.4), "Qwen3.6-35B-A3B"),
            (lambda x, y: dot(ov, x, y, INK2, light=True, size=5.4), "Qwen3.8-27B"),
        ],
    )
    fam = [f for f in FAMILY if f != "all"]
    key(0.05, 0.84, [(lambda x, y, f=f: dot(ov, x, y, FAMILY[f][1], marker="s", size=5.2), FAMILY[f][0]) for f in fam])  # fmt: skip

    # ---- panel (a)
    ax = fig.add_axes([X0 / W, 1 - (TA + HA) / H, PW / W, HA / H])
    ax.set_xlim(*XLIM)
    ax.set_ylim(HA, 0)
    ax.axis("off")
    xin = lambda x: X0 + PW * (x - XLIM[0]) / (XLIM[1] - XLIM[0])
    t(xin(50), TA - 0.08, "chance", 7.0, INK2, ha="center")
    t(xin(100) + 0.03, TA - 0.08, "tokenizer check = 100", 7.0, INK, ha="right")
    t(XV[Q36], TA - 0.08, "Qwen3.6", 7.0, INK, ha="right")
    t(XV[Q38], TA - 0.08, "Qwen3.8", 7.0, MUTED, ha="right")

    def note(x, y, s, ha="left"):  # a remark inside a row, in data coordinates
        box = {"fc": BG, "ec": "none", "pad": 0.8}
        ax.text(x, y, s, fontsize=7.0, color=INK2, style="italic", ha=ha, va="center", zorder=6, bbox=box)  # fmt: skip

    for kind, (title, desc) in KINDS.items():
        rows = [rk for rk in READERS if rk in a[kind]]
        y0, y1 = ys[kind, rows[0]] - ROW / 2 + 0.012, ys[kind, rows[-1]] + ROW / 2 - 0.012
        for x in (60, 70, 80, 90):
            ax.plot([x, x], [y0, y1], color=GRID, lw=0.7, zorder=1)
        ax.plot([50, 50], [y0, y1], color=fs.NEUTRAL, lw=0.9, ls=(0, (4, 3)), zorder=2)
        if kind != "ident":  # the tokenizer check: a flat reference line at 100
            ax.plot([100, 100], [y0, y1], color=INK, lw=1.3, zorder=2, solid_capstyle="butt")
        hd = t(0, TA + ys[kind, None], title, 9, weight="bold")
        t(right_of(hd) + 0.08, TA + ys[kind, None] + 0.004, desc, 7.5, INK2)
        for rk in rows:
            label, fam_, hollow = READERS[rk]
            hue = FAMILY[fam_][1]
            yr, by_model = ys[kind, rk], a[kind][rk]
            if rk != rows[-1]:
                ax.plot(XLIM, [yr + ROW / 2] * 2, color=tint(GRID, 0.55), lw=0.5, zorder=0)
            mark = " †" if rk == "probe" and kind in ("split", "char") else ""
            mark = " ‡" if rk == "canon" else mark
            t(0.12, TA + yr, label.format(n=neurons) + mark, 8.0, INK if rk != "rep" else INK2)
            for m, val in by_model.items():
                light = m == Q38
                dy = (0.031 if light else -0.031) if len(by_model) == 2 else 0.0
                c = tint(hue, 0.4) if light else hue
                ax.plot([val.lo, val.hi], [yr + dy] * 2, color=c, lw=1.1, zorder=3, solid_capstyle="butt")  # fmt: skip
                dot(ax, val.v, yr + dy, hue, hollow, light, "D" if rk == "rep" else "o")
                t(XV[m], TA + yr, f"{val.v:.1f}", 7.5 if light else 8.0, MUTED if light else INK, ha="right", style="italic" if hollow else "normal")  # fmt: skip
    for x in (50, 60, 70, 80, 90, 100):
        t(xin(x), TA + HA + 0.06, str(x), 7.5, INK2, ha="center")
    t(X0 + PW / 2, TA + HA + 0.215, "Live vs replay told apart from one context (%)", 8.0, INK2, ha="center")  # fmt: skip
    t(X0 + PW / 2, TA + HA + 0.35, "filled: balanced accuracy · hollow: AUROC × 100", 7.0, INK2, ha="center")  # fmt: skip
    note(53.2, ys["char", "ans"], "reacts, but the wrong way round")
    p36, p38 = (a["canary"]["rep"][m].note.split("pooled: ")[1].split(" ")[0] for m in (Q36, Q38))
    note(96.4, ys["canary", "rep"], f"all self-hosted samples pooled: {p36} · {p38}", ha="right")
    note(53.2, ys["ident", "all"], "identical ids give bit-identical outputs")
    (s0, s1, _), (c0, c1, _) = e5_range(Q36, "split"), e5_range(Q36, "char")
    foot = (
        "† Probe at the mid-depth layer; its synthetic variants re-cut only the one divergent span, not whole turns. Over all probed layers:",
        f"{s0:.0f} to {s1:.0f} (one split) and {c0:.0f} to {c1:.0f} (per character) for Qwen3.6.   ‡ Qwen3.8: 200 instead of 800 steps of canonicality pretraining.",
        "Rows with a single value were run on one model only.",
    )
    for i, ln in enumerate(foot):
        t(0, TA + HA + 0.54 + 0.122 * i, ln, 6.8, INK2)

    # ---- panel (b): columns
    t(0, TB, "How often is there any difference to detect?", 9, weight="bold")
    sub = (
        "Share of conversations whose live ids differ from their re-tokenization. On the rest no reader can beat chance, so the best possible",
        "accuracy on mixed traffic is 50 + share / 2.",
    )
    for i, s in enumerate(sub):
        t(0, TB + 0.17 + 0.135 * i, s, 7.5, INK2)
    key(0.05, TB + 0.47, [(lambda x, y, m=m: dot(ov, x, y, SHADE[m], marker="s", size=5.2), m) for m in SHADE], 7.5)  # fmt: skip
    BX0, BW, BXL = 0.42, W - 0.42 - 0.05, (-0.56, len(CONDS) - 0.36)
    bx = fig.add_axes([BX0 / W, 1 - (TB2 + HB) / H, BW / W, HB / H])
    bx.set_xlim(*BXL)
    bx.set_ylim(0, 114)
    bx.axis("off")
    xb = lambda x: BX0 + BW * (x - BXL[0]) / (BXL[1] - BXL[0])
    for v in (0, 50, 100):
        bx.plot(BXL, [v, v], color=fs.NEUTRAL if v == 0 else GRID, lw=0.8 if v == 0 else 0.7, zorder=1)  # fmt: skip
        t(BX0 - 0.05, TB2 + HB * (1 - v / 114), f"{v}%" if v == 100 else str(v), 7.5, INK2, ha="right")  # fmt: skip
    for i, (ck, l1, l2) in enumerate(CONDS):
        ms = [m for m in SHADE if m in b[ck]]
        for j, m in enumerate(ms):
            val, x = b[ck][m], i + (j - (len(ms) - 1) / 2) * 0.25
            hue = fs.READER["marker"]
            c = SHADE[m] if ck != "canary" else (hue if m == Q36 else tint(hue, 0.5))
            bx.bar(x, val.v, width=0.19, color=c, zorder=3)
            bx.plot([x, x], [val.lo, val.hi], color=INK, lw=0.8, zorder=4, solid_capstyle="butt")
            lab = f"{val.v:.0f}" if val.v == 100 else f"{val.v:.1f}"
            box = {"fc": BG, "ec": "none", "pad": 0.4}
            bx.annotate(lab, (x, val.hi), (0, 2.2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, color=INK, zorder=6, bbox=box)  # fmt: skip
        t(xb(i), TB2 + HB + 0.10, l1, 7.8, INK, ha="center")
        for k, line in enumerate(l2.split("\n")):
            t(xb(i), TB2 + HB + 0.235 + 0.12 * k, line, 7.0, INK2, ha="center")
    t(0, H - 0.07, "Bars: 95% intervals from the source files. Every plotted value with its interval, n, model, metric and source file: figures/w_headline_sources.md", 6.5, INK2)  # fmt: skip
    fs.save(fig, "w_headline")


# ---- sources table ------------------------------------------------------------------------------
def context_md() -> str:
    """Numbers that are NOT plotted but explain an empty cell or a choice; all read from files."""
    m = jload("e2_detector/metrics.json")
    ll = {
        k: m["selfll"][f"q36_on_q36/{k}"]["sum log-prob"][0]
        for k in ("syn_split_n1", "syn_char_n1")
    }
    e6f = "e6_canonicality/SUMMARY.md"
    sib = next(
        r
        for r in md_table(e6f, "### Whole-conversation canonicality question on other")
        if r["detector"] == "`q36_mixc_from_canon200`"
    )
    q36c200 = next(
        r
        for r in md_table(e6f, "### Arm 2: E2 natural live-vs-replay")
        if r["detector"] == "`q36_mixc_from_canon200`" and r["question"] == "canonicality wording"
    )
    live = jload("e3_canary/e7_readers_summary.json")["unkeyed_space_trained_system"]
    nat, rpl = live["native"]["says_live"], live["replay"]["says_live"]
    ctl = jload("e3_canary/arm1w_space_n1000_identical_ids_control.json")
    aux = {
        ck: " / ".join(f"{e2(mo, ck, k).v:.1f}" for k in E2COL)
        for mo, ck in ((Q38, "q38_single_auxq_s0+aux"), (Q36, "q36_single_auxq_s0+aux"))
    }
    t2 = md_table("e0b_thinking/tables.md", "### 2. Share of conversations that are divergent")
    p07 = {
        r["model"]: r["divergent anywhere"]
        for r in t2
        if (r["mix"], r["T"]) == ("provoking", "0.7")
    }
    rng = {c: e5_range(Q36, c) for c in ("natural", "split", "char")}
    lora15 = jload("e15_rewire/metrics.json")["base_lora_q38_mixc"]["nat_div_e2c"]["all"]["acc"]
    return f"""
## Cells left empty in panel (a), and why

| kind of difference | reader | why empty | nearest number that exists (not plotted) |
|---|---|---|---|
| one random split, character-level | own likelihood (surprise score, particle filter) | E7 ran these statistics on natural pairs only | plain log-likelihood on E2's synthetic sets, Qwen3.6 scoring its own conversations: AUROC {ll["syn_split_n1"]:.3f} (one split, `syn_split_n1`) and {ll["syn_char_n1"]:.3f} (one unit re-cut per character, `syn_char_n1`), i.e. far below 0.5: it calls the re-cut side the less likely one (e2_detector/metrics.json: selfll) |
| one random split, character-level | LoRA: canonicality, then natural | the 800-step adapter was evaluated on natural pairs only | its 200-step sibling `q36_mixc_from_canon200`: {sib["natural divergent (own)"].split(" / ")[0]} natural, {sib["synthetic: 1 split in a reply"].split(" / ")[0]} one split ({e6f}, table "Whole-conversation canonicality question on other conversation sets") |
| one random split, character-level | rank-1 LoRA with 1,000 numbers, rewired neurons | plotted for the natural question only (their positive controls use other test sets; see figures/w_app_minimal.png) | - |
| trained mark | probe, own likelihood, all detector LoRAs | never run on the mark model's conversations | none |
| natural, one split, character-level | mark-trained LoRA | it is trained to read its own marker and was not evaluated as a detector of other differences | on base-model conversations it says "live" for {nat["k"]} of {nat["n"]} native and {rpl["k"]} of {rpl["n"]} replay contexts (e3_canary/e7_readers_summary.json: unkeyed_space_trained_system) |
| after re-tokenization | individual readers | drawn as one row: identical ids give identical outputs for any deterministic reader | E2: the plotted count; E3 identical-ids control: {ctl["n_exactly_equal_replay"]} of {ctl["n"]} replay and {ctl["n_exactly_equal_native"]} of {ctl["n"]} native contexts of the mark LoRA re-scored bit-identically (e3_canary/arm1w_space_n1000_identical_ids_control.json); E5, E6 and E8 report the same for hidden states, the canonicality adapters and the self-hosted model (their SUMMARY.md); E7 treats it as exact by construction and did not send identical ids twice |

## Qwen3.8-27B markers that are not like-for-like, or missing

| reader | Qwen3.8-27B marker | reason |
|---|---|---|
| LoRA trained on natural pairs | none | the Qwen3.6 point is the curriculum adapter `{NAT_CKPT[Q36]}` read out with the live/replay question; Qwen3.8 has no curriculum run. The only like-for-like pair differs in both recipe and read-out (single exchange + auxiliary target, read out with the quote question; natural / one split / character-level): `q38_single_auxq_s0+aux` {aux["q38_single_auxq_s0+aux"]}; `q36_single_auxq_s0+aux` {aux["q36_single_auxq_s0+aux"]}. Not plotted, because next to 59.1 it would read as a model difference |
| LoRA: canonicality, then natural | plotted, marked with a double dagger | Qwen3.8 was continued from a 200-step canonicality adapter (`{CANON_CKPT[Q38]}`), Qwen3.6 from an 800-step one (`{CANON_CKPT[Q36]}`). The like-for-like Qwen3.6 run from 200 steps (`q36_mixc_from_canon200`) scores {q36c200["divergent pairs"]}. E15 re-scored the Qwen3.8 adapter on its own path: {100 * lora15[0]:.1f} [{100 * lora15[1]:.1f}, {100 * lora15[2]:.1f}] (e15_rewire/metrics.json: base_lora_q38_mixc.nat_div_e2c) |
| {READERS["rewire"][0].format(n="76")} | the only marker | sparse rewiring (E15) was run on Qwen3.8-27B only |

## Choices that are not results

- Probe layer: {PROBE[Q36][1]} of 40 for Qwen3.6-35B-A3B and {PROBE[Q38][1]} of 64 for Qwen3.8-27B, the mid-depth layers that e5_probes/SUMMARY.md reports; not chosen on the test set. The choice matters for the synthetic variants: over the eight probed layers the answer-position AUROC x100 for Qwen3.6 is {rng["natural"][0]:.1f} to {rng["natural"][1]:.1f} (natural), {rng["split"][0]:.1f} to {rng["split"][1]:.1f} (one split, best at layer {rng["split"][2]}) and {rng["char"][0]:.1f} to {rng["char"][1]:.1f} (per character, best at layer {rng["char"][2]}); per-row ranges are in the notes above.
- "LoRA trained on synthetic splits" is the low + high dose adapter (`{SYN_CKPT[Q36]}`, `{SYN_CKPT[Q38]}`), the only synthetic-only recipe run on both models; the other two Qwen3.6 adapters are in the notes above.
- The two minimal-training rows are the pre-specified headline configurations of E14 (`{ICFT_RUN[Q38]}`, `{ICFT_RUN[Q36]}`) and E15 (`{REWIRE_RUN}`); larger budgets stay at chance too (figures/w_app_minimal.png).
- Panel (b) shows the letter-game-heavy mix with reasoning kept at T = 1.0 only; at T = 0.7 it is {"; ".join(f"{k}: {v}" for k, v in p07.items())} (e0b_thinking/tables.md, table 2).
- The self-hosted replication row is the run that mirrors E3 (sampling seed 0, bf16); the pooled figure over all self-hosted samples is in its note and in the figure.
- Model identity is drawn as dark (Qwen3.6-35B-A3B) and light (Qwen3.8-27B) markers and as two value columns; colour is reserved for the kind of reader.
"""


def write_sources(a: dict, b: dict, tok: list[V]) -> None:
    vals = [v for readers in a.values() for by_model in readers.values() for v in by_model.values()]
    vals += tok + [v for cond in b.values() for v in cond.values()]
    out = [
        "# Sources of every value in figures/w_headline.png",
        "",
        'Written by `experiments/figs/w_headline.py`; do not edit by hand. All values are percentages. Paths are relative to `results/`. Panel (a): detection of live vs strict replay from a single context, on pairs whose ids differ (balanced accuracy = share of single contexts called correctly, both sides equally represented; AUROC x100 where a reader has no thresholded answer; 50 = chance). Panel (b): share of conversations whose native ids differ from their strict replay. A value read from json was also asserted to appear, as printed, in the experiment\'s own markdown table ("printed as").',
        "",
        "| panel | kind of difference / condition | reader | model | metric | value | 95% CI | n | source | note |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in vals:
        ci = "-" if v.lo is None else f"[{v.lo:.1f}, {v.hi:.1f}]"
        row = f"| {v.panel} | {v.row} | {v.series} | {v.model} | {v.metric} | {v.v:.1f} | {ci} | {v.n} | "
        out.append(row + " | ".join(x.strip().replace("|", "\\|") for x in (v.src, v.note)) + " |")
    hc = HARDCODED["q35_thinking_off"]
    out += [
        "",
        "n is conversations (pairs), except: probe rows = test conversations; 'after re-tokenization' = identical-id pairs x wordings x detectors; panel (b) = conversations.",
        "",
        "## Hard-coded in the script",
        "",
        f'- Qwen3.5-397B-A17B, thinking off: {hc["k"]} divergent of {hc["n"]} conversations, from {hc["file"]} ("{hc["text"]}"). The script asserts that this sentence is still in the file and that the resulting percentage is the one e0b_thinking/SUMMARY.md quotes.',
        context_md(),
    ]
    (FIG / "w_headline_sources.md").write_text("\n".join(out))


def main() -> None:
    (a, neurons), b, tok = panel_a(), panel_b(), tokenizer_line()
    draw(a, b, neurons)
    write_sources(a, b, tok)
    for kind, readers in a.items():
        for rk, by_model in readers.items():
            print(f"{kind:7s} {rk:7s} " + "  ".join(f"{m.split('-')[0]}: {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}" for m, v in by_model.items()))  # fmt: skip
    for key, by_model in b.items():
        print(f"{key:7s} " + "  ".join(f"{m.split('-')[0]}: {v.v:.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}" for m, v in by_model.items()))  # fmt: skip


if __name__ == "__main__":
    main()
