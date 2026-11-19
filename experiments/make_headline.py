"""Headline figure: who can tell live tokens from a replay of the same text?

Panel (a): detection of a live context (the token ids the model sampled) against a strict replay
(the identical text, canonically re-tokenized), one context at a time. One block of rows per KIND
OF DIFFERENCE, from natural to deliberate; one row per READER. Panel (b): how often a
conversation differs from its replay at all, which caps any detector on real traffic.

Every number is read from committed result files (json, jsonl.gz, markdown tables). A value read
from json is also asserted to appear, as printed, in that experiment's own markdown table, so the
script fails if a summary and its underlying file drift apart. The only hard-coded result is in
HARDCODED and is asserted against its source text. No inference, no API calls.

    uv run experiments/make_headline.py
-> figures/headline.png, figures/headline.pdf, figures/headline_sources.md
"""

import gzip
import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
Q36, Q38, Q35 = "Qwen3.6-35B-A3B", "Qwen3.8-27B", "Qwen3.5-397B-A17B"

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
E2COL = {
    "nat": "natural divergent, full conversation",
    "split": "synthetic: 1 split",
    "char": "synthetic: everything char-level",
}


@dataclass
class V:
    """One plotted value, in percent."""

    v: float
    lo: float | None
    hi: float | None
    n: object
    metric: str
    src: str
    note: str = ""
    panel: str = ""
    group: str = ""
    row: str = ""
    model: str = ""


@cache
def text(rel: str) -> str:
    return (RES / rel).read_text()


@cache
def jload(rel: str) -> dict:
    return json.loads(text(rel))


def seen(rel: str, s: str, row: str = "") -> str:
    """Assert that `s` is printed in results/<rel> (in a table row mentioning `row`, if given)."""
    lines = [ln for ln in text(rel).splitlines() if row in ln]
    assert any(s in ln for ln in lines), f"{s!r} not found in results/{rel} (row {row!r})"
    return f"; printed as `{s}` in {rel}"


def md_table(rel: str, heading: str) -> list[dict]:
    """First markdown table after the line starting with `heading`, as a list of row dicts."""
    lines = text(rel).splitlines()
    i = next(i for i, ln in enumerate(lines) if ln.startswith(heading))
    i = next(j for j in range(i, len(lines)) if lines[j].startswith("|"))
    rows = []
    while i < len(lines) and lines[i].startswith("|"):
        rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1
    return [dict(zip(rows[0], r, strict=True)) for r in rows[2:]]


NUM = re.compile(r"(-?[\d.]+)%? \[(-?[\d.]+), (-?[\d.]+)\](?: \((?:n=)?(\d+)(?:/(\d+))?\))?")


def cell(s: str) -> tuple[float, float, float, int | None]:
    """'71.5 [70.0, 73.0] (n=1198)' or '19.9% [18.7, 21.1] (793/3993)' -> v, lo, hi, n."""
    m = NUM.search(s)
    n = m.group(5) or m.group(4)
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), int(n) if n else None


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return 100 * (c - h), 100 * (c + h)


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


# ---- panel (a): kind of difference x reader ---------------------------------------------------
READERS = {  # key -> (row label, family, hollow marker = AUROC)
    "ans": ("Untrained model's answer", "untrained", False),
    "probe": ("Linear probe on activations", "untrained", True),
    "llz": ("Own likelihood: surprise score", "untrained", True),
    "llpf": ("Own likelihood: particle filter", "untrained", True),
    "syn": ("LoRA trained on synthetic splits", "detect", False),
    "nat": ("LoRA trained on natural pairs", "detect", False),
    "canon": ("LoRA: canonicality, then natural", "detect", False),
    "canary": ("Canary-trained LoRA", "canary", False),
    "rep": ("    self-hosted replication", "canary", False),
    "all": ("Every reader, tokenizer included", "all", False),
}
KINDS = {  # key -> (title, description)
    "nat": ("Natural accidental divergence", "the model's own non-canonical tokens, typically 2"),
    "split": ("One random split", "synthetic: one token of a canonical reply cut in two"),
    "char": (
        "Character-level re-segmentation",
        "synthetic: assistant turns, a token per character",
    ),
    "canary": ("Trained canary", "a marker the fine-tuned model writes in its own tokenization"),
    "ident": ("After re-tokenization", "both contexts canonical, so their token ids are identical"),
}


def panel_a() -> dict[str, dict[str, dict[str, V]]]:
    """kind -> reader -> model -> V."""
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
        sn = "synthetic only, low + high dose; other synthetic-only adapters: " + e2_other_syn(kind)
        a[kind]["syn"] = {
            Q36: e2(Q36, SYN_CKPT[Q36], kind, sn),
            Q38: e2(Q38, SYN_CKPT[Q38], kind, "synthetic only, low + high dose"),
        }
        nn = "auxiliary quote target + distance curriculum, live/replay questions"
        a[kind]["nat"] = {Q36: e2(Q36, NAT_CKPT[Q36], kind, nn)}
    row = next(
        r
        for r in md_table("e6_canonicality/SUMMARY.md", "### Arm 2: E2 natural live-vs-replay")
        if r["detector"] == "`q36_mixc_from_canon800`" and r["question"] == "canonicality wording"
    )
    v, lo, hi, n = cell(row["divergent pairs"])
    src = "e6_canonicality/SUMMARY.md: table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `q36_mixc_from_canon800` / canonicality wording, column 'divergent pairs'"
    note = (
        "800 steps of canonicality pretraining, then 100 steps on isolated strings + natural pairs"
    )
    a["nat"]["canon"] = {Q36: V(v, lo, hi, n, "balanced accuracy", src, note)}

    files = {Q36: "arm1w_space_n1000", Q38: "arm1w_space_n1000_Qwen3.8-27B"}
    runs = {Q36: "rep_lora_bfloat16", Q38: "rep_lora27_bfloat16"}
    pooled = dict(zip((Q36, Q38), e8_pooled(), strict=True))
    a["canary"]["ans"], a["canary"]["canary"], a["canary"]["rep"] = {}, {}, {}
    for m in (Q36, Q38):
        rel = f"e3_canary/{files[m]}_summary.json"
        bn = "untrained base model reading the canary LoRA's conversations"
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
                val.panel, val.group, val.row, val.model = "a", KINDS[kind][0], READERS[rk][0], m
    return a


def tokenizer_line() -> list[V]:
    """The tokenizer check: 100 on every set that differs (drawn as the reference line)."""
    out = []
    tb = jload("e2_detector/metrics.json")["q36"]["tokenizer_baseline"]
    for kind, key in (("nat", "nat_div"), ("split", "syn_split_n1"), ("char", "syn_char_all")):
        src = f"e2_detector/metrics.json: q36.tokenizer_baseline.{key}.acc"
        out.append(V(100 * tb[key]["acc"], None, None, tb[key]["n"], "balanced accuracy", src))
        out[-1].group = KINDS[kind][0]
    d = jload("e3_canary/arm1w_space_n1000_summary.json")["convs_divergent"]
    src = "e3_canary/arm1w_space_n1000_summary.json: convs_divergent (every conversation differs from its replay, so the check separates all pairs)"
    out.append(V(100 * d["rate"], None, None, d["n"], "balanced accuracy", src))
    out[-1].group = KINDS["canary"][0]
    for val in out:
        assert val.v == 100.0
        val.panel, val.row, val.model = "a", "Tokenizer check (reference line)", Q36
    return out


# ---- panel (b): share of conversations that differ from their replay ---------------------------
CONDS = [  # key, label line 1, label lines 2-3
    ("off", "Thinking off", "letter-game-heavy\nmix, T = 1.0"),
    ("ord07", "Reasoning kept", "ordinary tasks\nT = 0.7"),
    ("ord10", "Reasoning kept", "ordinary tasks\nT = 1.0"),
    ("prov10", "Reasoning kept", "letter-game-heavy\nmix, T = 1.0"),
    ("canary", "Canary LoRA", "ordinary instructions\nthinking off"),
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
            val.panel, val.row, val.model = "b", m, m
            val.group = f"{cond[1]}, {cond[2]}".replace("\n", " ")
    return b


# ---- drawing ----------------------------------------------------------------------------------
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Three hues only (slots 1-3 of the dataviz reference palette, validated for all-pairs colour-
# vision separation); identity never rests on colour alone: every row is labelled in text.
HUE = {"untrained": "#2a78d6", "detect": "#eb6834", "canary": "#1baf7a", "all": "#52514e"}
SHADE = {Q38: "#a9a8a2", Q36: "#3d3c39", Q35: "#74736e"}  # panel (b) bars, in this order
W = 5.4  # figure width in inches; the height follows from the content
X0, PW = 2.00, 2.46  # panel (a) plot area: left edge and width; row labels sit to its left
XV = {Q36: 4.89, Q38: 5.32}  # right edges of the two value columns
XLIM = (41.0, 102.2)
TA = 1.11  # top of panel (a)
ROW, HEAD, PAD = 0.152, 0.20, 0.03  # row pitch, group-header height, space after a group


def tint(hex_: str, t: float = 0.58) -> str:
    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c + (255 - c) * t):02x}" for c in (r, g, b))


def draw(a: dict, b: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
        }
    )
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
    TB = TA + HA + 0.92  # top of panel (b): title line
    TB2, HB = TB + 0.62, 1.05  # its plot area
    H = TB2 + HB + 0.68

    fig = plt.figure(figsize=(W, H), dpi=300, facecolor="white")  # text is measured at this dpi
    ov = fig.add_axes([0, 0, 1, 1])  # overlay in inches, origin top-left, for text and keys
    ov.set_xlim(0, W)
    ov.set_ylim(H, 0)
    ov.axis("off")
    rend = fig.canvas.get_renderer()

    def t(x, y, s, size=8.2, color=INK, **kw):
        kw.setdefault("va", "center")
        return ov.text(x, y, s, fontsize=size, color=color, **kw)

    def right_of(txt):  # right edge of a text object, in inches
        return ov.transData.inverted().transform(txt.get_window_extent(rend).get_points())[1][0]

    def dot(ax, x, y, hue, hollow=False, light=False, marker="o", size=6.2):
        c = tint(hue) if light else hue
        ms = (size - 1.2 if light else size) * (0.86 if marker == "D" else 1)
        if hollow:
            kw = {"mfc": "white", "mec": c, "mew": 1.3, "ms": ms - 0.9}
        else:
            kw = {"mfc": c, "mec": "white", "mew": 0.7, "ms": ms}
        ax.plot([x], [y], marker=marker, ls="none", zorder=4 if light else 5, clip_on=False, **kw)

    def key(x, y, items, size=7.4):  # items: (draw_swatch(x, y), label)
        for swatch, lab in items:
            swatch(x, y)
            x = right_of(t(x + 0.085, y, lab, size, INK2)) + 0.17

    # ---- title, what is measured, keys
    t(0.10, 0.17, "Who can tell live tokens from a replay of the same text?", 11.2, weight="bold")
    sub = (
        "Live context: the token ids the model sampled. Replay: the same text, re-tokenized. Each reader sees one",
        "context and says which it is, on pairs whose ids differ. 50 is chance. Blocks run from natural to deliberate.",
    )
    for i, s in enumerate(sub):
        t(0.10, 0.39 + 0.128 * i, s, 7.5, INK2)
    key(
        0.15,
        0.70,
        [
            (lambda x, y: dot(ov, x, y, INK2, size=5.8), "balanced accuracy"),
            (lambda x, y: dot(ov, x, y, INK2, hollow=True, size=5.8), "AUROC × 100 (italic)"),
            (lambda x, y: ov.plot([x - 0.05, x + 0.05], [y, y], color=INK2, lw=1.1), "95% CI"),
            (lambda x, y: dot(ov, x, y, INK2, size=5.8), "Qwen3.6-35B-A3B"),
            (lambda x, y: dot(ov, x, y, INK2, light=True, size=5.8), "Qwen3.8-27B"),
        ],
    )
    fam = (
        ("untrained", "untrained model"),
        ("detect", "LoRA trained to detect replays"),
        ("canary", "LoRA trained to write and read a canary"),
    )
    key(0.15, 0.84, [(lambda x, y, f=f: dot(ov, x, y, HUE[f], marker="s", size=5.6), lab) for f, lab in fam])  # fmt: skip

    # ---- panel (a)
    ax = fig.add_axes([X0 / W, 1 - (TA + HA) / H, PW / W, HA / H])
    ax.set_xlim(*XLIM)
    ax.set_ylim(HA, 0)
    ax.axis("off")
    xin = lambda x: X0 + PW * (x - XLIM[0]) / (XLIM[1] - XLIM[0])
    t(xin(50), TA - 0.075, "chance", 7.3, INK2, ha="center")
    t(xin(100) + 0.03, TA - 0.075, "tokenizer check = 100", 7.3, INK, ha="right")
    t(XV[Q36], TA - 0.075, "Qwen3.6", 6.8, INK, ha="right")
    t(XV[Q38], TA - 0.075, "Qwen3.8", 6.8, MUTED, ha="right")

    def note(x, y, s, ha="left"):  # a remark inside a row, in data coordinates
        box = {"fc": "white", "ec": "none", "pad": 0.8}
        ax.text(x, y, s, fontsize=7.0, color=INK2, style="italic", ha=ha, va="center", zorder=6, bbox=box)  # fmt: skip

    for kind, (title, desc) in KINDS.items():
        rows = [rk for rk in READERS if rk in a[kind]]
        y0, y1 = ys[kind, rows[0]] - ROW / 2 + 0.012, ys[kind, rows[-1]] + ROW / 2 - 0.012
        for x in (60, 70, 80, 90):
            ax.plot([x, x], [y0, y1], color=GRID, lw=0.6, zorder=1)
        ax.plot([50, 50], [y0, y1], color=MUTED, lw=0.9, zorder=2)
        if kind != "ident":  # the tokenizer check: a flat reference line at 100
            ax.plot([100, 100], [y0, y1], color=INK, lw=1.5, zorder=2, solid_capstyle="butt")
        hd = t(0.10, TA + ys[kind, None], title, 8.8, weight="bold")
        t(right_of(hd) + 0.08, TA + ys[kind, None] + 0.004, desc, 7.3, INK2)
        for rk in rows:
            label, fam_, hollow = READERS[rk]
            yr, by_model = ys[kind, rk], a[kind][rk]
            if rk != rows[-1]:
                ax.plot(XLIM, [yr + ROW / 2] * 2, color="#f1f0ec", lw=0.5, zorder=0)
            dagger = " †" if rk == "probe" and kind in ("split", "char") else ""
            t(0.21, TA + yr, label + dagger, 8.2, INK if rk != "rep" else INK2)
            for m, val in by_model.items():
                light = m == Q38
                dy = (0.031 if light else -0.031) if len(by_model) == 2 else 0.0
                c = tint(HUE[fam_], 0.45) if light else HUE[fam_]
                ax.plot([val.lo, val.hi], [yr + dy] * 2, color=c, lw=1.1, zorder=3, solid_capstyle="butt")  # fmt: skip
                dot(ax, val.v, yr + dy, HUE[fam_], hollow, light, "D" if rk == "rep" else "o")
                t(XV[m], TA + yr, f"{val.v:.1f}", 7.7 if light else 8.1, MUTED if light else INK, ha="right", style="italic" if hollow else "normal")  # fmt: skip
    for x in (50, 60, 70, 80, 90, 100):
        t(xin(x), TA + HA + 0.06, str(x), 7.5, INK2, ha="center")
    t(X0 + PW / 2, TA + HA + 0.215, "Live vs replay told apart from one context (%)", 8.0, INK, ha="center")  # fmt: skip
    t(X0 + PW / 2, TA + HA + 0.345, "filled: balanced accuracy · hollow: AUROC × 100", 7.2, INK2, ha="center")  # fmt: skip
    note(53.2, ys["char", "ans"], "reacts, but the wrong way round")
    p36, p38 = (a["canary"]["rep"][m].note.split("pooled: ")[1].split(" ")[0] for m in (Q36, Q38))
    note(96.4, ys["canary", "rep"], f"all self-hosted samples pooled: {p36} · {p38}", ha="right")
    note(53.2, ys["ident", "all"], "identical ids give bit-identical outputs")
    (s0, s1, _), (c0, c1, _) = e5_range(Q36, "split"), e5_range(Q36, "char")
    foot = (
        "† Probe at the mid-depth layer; its synthetic variants re-cut only the one divergent span, not whole",
        f"turns. Over all probed layers: {s0:.0f} to {s1:.0f} (one split) and {c0:.0f} to {c1:.0f} (per character) for Qwen3.6.",
    )
    for i, ln in enumerate(foot):
        t(0.10, TA + HA + 0.52 + 0.118 * i, ln, 7.0, INK2)

    # ---- panel (b): columns
    t(0.10, TB, "How often is there any difference to detect?", 8.8, weight="bold")
    sub = (
        "Share of conversations whose live ids differ from their re-tokenization. On the rest no reader can beat",
        "chance, so the best possible accuracy on mixed traffic is 50 + share / 2.",
    )
    for i, s in enumerate(sub):
        t(0.10, TB + 0.16 + 0.125 * i, s, 7.3, INK2)
    key(0.15, TB + 0.44, [(lambda x, y, m=m: dot(ov, x, y, SHADE[m], marker="s", size=5.6), m) for m in SHADE], 7.3)  # fmt: skip
    BX0, BW, BXL = 0.50, W - 0.50 - 0.10, (-0.56, len(CONDS) - 0.36)
    bx = fig.add_axes([BX0 / W, 1 - (TB2 + HB) / H, BW / W, HB / H])
    bx.set_xlim(*BXL)
    bx.set_ylim(0, 114)
    bx.axis("off")
    xb = lambda x: BX0 + BW * (x - BXL[0]) / (BXL[1] - BXL[0])
    for v in (0, 50, 100):
        bx.plot(BXL, [v, v], color=AXIS if v == 0 else GRID, lw=0.9 if v == 0 else 0.6, zorder=1)
        t(BX0 - 0.05, TB2 + HB * (1 - v / 114), f"{v}%" if v == 100 else str(v), 7.3, INK2, ha="right")  # fmt: skip
    for i, (ck, l1, l2) in enumerate(CONDS):
        ms = [m for m in SHADE if m in b[ck]]
        for j, m in enumerate(ms):
            val, x = b[ck][m], i + (j - (len(ms) - 1) / 2) * 0.285
            c = SHADE[m] if ck != "canary" else (HUE["canary"] if m == Q36 else tint(HUE["canary"]))
            bx.bar(x, val.v, width=0.21, color=c, zorder=3)
            bx.plot([x, x], [val.lo, val.hi], color=INK, lw=0.8, zorder=4, solid_capstyle="butt")
            lab = f"{val.v:.0f}" if val.v == 100 else f"{val.v:.1f}"
            box = {"fc": "white", "ec": "none", "pad": 0.4}
            bx.annotate(lab, (x, val.hi), (0, 2.2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, color=INK, zorder=6, bbox=box)  # fmt: skip
        t(xb(i), TB2 + HB + 0.10, l1, 7.6, INK, ha="center")
        for k, line in enumerate(l2.split("\n")):
            t(xb(i), TB2 + HB + 0.23 + 0.115 * k, line, 7.0, INK2, ha="center")
    t(0.10, H - 0.08, "Every plotted value with its interval, n, model, metric and source file: figures/headline_sources.md", 6.7, MUTED)  # fmt: skip

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"headline.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


# ---- sources table ------------------------------------------------------------------------------
def context_md() -> str:
    """Numbers that are NOT plotted but explain an empty cell or a choice; all read from files."""
    m = jload("e2_detector/metrics.json")
    ll = {
        k: m["selfll"][f"q36_on_q36/{k}"]["sum log-prob"][0]
        for k in ("syn_split_n1", "syn_char_n1")
    }
    e6 = "e6_canonicality/SUMMARY.md"
    sib = next(
        r
        for r in md_table(e6, "### Whole-conversation canonicality question on other")
        if r["detector"] == "`q36_mixc_from_canon200`"
    )
    q38c = next(
        r
        for r in md_table(e6, "### Arm 2: E2 natural live-vs-replay")
        if r["detector"] == "`q38_mixc_from_canon200`" and r["question"] == "canonicality wording"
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
    return f"""
## Cells left empty in panel (a), and why

| kind of difference | reader | why empty | nearest number that exists (not plotted) |
|---|---|---|---|
| one random split, character-level | own likelihood (surprise score, particle filter) | E7 ran these statistics on natural pairs only | plain log-likelihood on E2's synthetic sets, Qwen3.6 scoring its own conversations: AUROC {ll["syn_split_n1"]:.3f} (one split, `syn_split_n1`) and {ll["syn_char_n1"]:.3f} (one unit re-cut per character, `syn_char_n1`), i.e. far below 0.5: it calls the re-cut side the less likely one (e2_detector/metrics.json: selfll) |
| one random split, character-level | LoRA: canonicality, then natural | the 800-step adapter was evaluated on natural pairs only | its 200-step sibling `q36_mixc_from_canon200`: {sib["natural divergent (own)"].split(" / ")[0]} natural, {sib["synthetic: 1 split in a reply"].split(" / ")[0]} one split ({e6}, table "Whole-conversation canonicality question on other conversation sets") |
| trained canary | probe, own likelihood, all three detector LoRAs | never run on the canary model's conversations | none |
| natural, one split, character-level | canary-trained LoRA | it is trained to read its own marker and was not evaluated as a detector of other differences | on base-model conversations it says "live" for {nat["k"]} of {nat["n"]} native and {rpl["k"]} of {rpl["n"]} replay contexts (e3_canary/e7_readers_summary.json: unkeyed_space_trained_system) |
| after re-tokenization | individual readers | drawn as one row: identical ids give identical outputs for any deterministic reader | E2: the plotted count; E3 identical-ids control: {ctl["n_exactly_equal_replay"]} of {ctl["n"]} replay and {ctl["n_exactly_equal_native"]} of {ctl["n"]} native contexts of the canary LoRA re-scored bit-identically (e3_canary/arm1w_space_n1000_identical_ids_control.json); E5, E6 and E8 report the same for hidden states, the canonicality adapters and the self-hosted model (their SUMMARY.md); E7 treats it as exact by construction and did not send identical ids twice |

## Qwen3.8-27B markers: only where the recipe is the same

| reader | Qwen3.8-27B marker | reason |
|---|---|---|
| LoRA trained on natural pairs | none | the Qwen3.6 point is the curriculum adapter `{NAT_CKPT[Q36]}`; Qwen3.8 has no curriculum run. Closest pair of like-for-like runs (natural / one split / character-level): `q38_single_auxq_s0+aux` {aux["q38_single_auxq_s0+aux"]}; `q36_single_auxq_s0+aux` {aux["q36_single_auxq_s0+aux"]} |
| LoRA: canonicality, then natural | none | Qwen3.8 was continued from a 200-step canonicality adapter, not an 800-step one: `q38_mixc_from_canon200` {q38c["divergent pairs"]} |

## Choices that are not results

- Probe layer: {PROBE[Q36][1]} of 40 for Qwen3.6-35B-A3B and {PROBE[Q38][1]} of 64 for Qwen3.8-27B, the mid-depth layers that e5_probes/SUMMARY.md reports; not chosen on the test set. The choice matters for the synthetic variants: over the eight probed layers the answer-position AUROC x100 for Qwen3.6 is {rng["natural"][0]:.1f} to {rng["natural"][1]:.1f} (natural), {rng["split"][0]:.1f} to {rng["split"][1]:.1f} (one split, best at layer {rng["split"][2]}) and {rng["char"][0]:.1f} to {rng["char"][1]:.1f} (per character, best at layer {rng["char"][2]}); per-row ranges are in the notes above.
- "LoRA trained on synthetic splits" is the low + high dose adapter (`{SYN_CKPT[Q36]}`, `{SYN_CKPT[Q38]}`), the only synthetic-only recipe run on both models; the other two Qwen3.6 adapters are in the notes above.
- Panel (b) shows the letter-game-heavy mix with reasoning kept at T = 1.0 only; at T = 0.7 it is {"; ".join(f"{k}: {v}" for k, v in p07.items())} (e0b_thinking/tables.md, table 2).
- The self-hosted replication row is the run that mirrors E3 (sampling seed 0, bf16); the pooled figure over all self-hosted samples is in its note and in the figure.
"""


def write_sources(a: dict, b: dict, tok: list[V]) -> None:
    vals = [v for readers in a.values() for by_model in readers.values() for v in by_model.values()]
    vals += tok + [v for cond in b.values() for v in cond.values()]
    out = [
        "# Sources of every value in figures/headline.png",
        "",
        'Written by `experiments/make_headline.py`; do not edit by hand. All values are percentages. Paths are relative to `results/`. Panel (a): detection of live vs strict replay from a single context, on pairs whose ids differ (balanced accuracy = share of single contexts called correctly, both sides equally represented; AUROC x100 where a reader has no thresholded answer; 50 = chance). Panel (b): share of conversations whose native ids differ from their strict replay. A value read from json was also asserted to appear, as printed, in the experiment\'s own markdown table ("printed as").',
        "",
        "| panel | kind of difference / condition | reader | model | metric | value | 95% CI | n | source | note |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in vals:
        ci = "-" if v.lo is None else f"[{v.lo:.1f}, {v.hi:.1f}]"
        row = f"| {v.panel} | {v.group} | {v.row.strip()} | {v.model} | {v.metric} | {v.v:.1f} | {ci} | {v.n} | "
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
    (FIG / "headline_sources.md").write_text("\n".join(out))


def main() -> None:
    a, b, tok = panel_a(), panel_b(), tokenizer_line()
    draw(a, b)
    write_sources(a, b, tok)
    for kind, readers in a.items():
        for rk, by_model in readers.items():
            print(f"{kind:7s} {rk:7s} " + "  ".join(f"{m.split('-')[0]}: {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}" for m, v in by_model.items()))  # fmt: skip
    for key, by_model in b.items():
        print(f"{key:7s} " + "  ".join(f"{m.split('-')[0]}: {v.v:.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}" for m, v in by_model.items()))  # fmt: skip


if __name__ == "__main__":
    main()
