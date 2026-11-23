"""Write-up figure for appendix B: can replay awareness be elicited with minimal training?

Qwen3.8-27B. Two minimal methods: parameter-constrained fine-tuning (E14: k randomly chosen
numbers of a rank-1 attention LoRA) and sparse rewiring (E15: the input weights of a few MLP
neurons).
a  "Live or replay?", constrained fine-tuning: accuracy against the numbers trained.
b  "Live or replay?", sparse rewiring: accuracy against the neurons changed.
c  The canonicality question by kind of wrong cut, for both methods at two budgets, next to a
   regression without any language model and the project's rank-32 LoRA.

Every number is read from committed result files: results/e14_icft (metrics.json and the tables
of SUMMARY.md), results/e15_rewire (metrics.json, tables.md), results/e6_canonicality
(baseline.json, SUMMARY.md tables). No inference.

    uv run experiments/figs/w_app_minimal.py
-> figures/w_app_minimal.png, .pdf and the w_app_minimal section of figures/w_q9-10_sources.md
"""

import re

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from w_q910_common import (
    Q38,
    V,
    canvas,
    cell,
    headline,
    jload,
    md_table,
    seen,
    text,
    tint,
    triple,
    write_section,
)

from splittok import figstyle as fs

E14, E15, E6 = "e14_icft", "e15_rewire", "e6_canonicality"
DET, POS, NEG = fs.READER["detector"], fs.MUTED, fs.NEUTRAL  # asked question; controls (grey)
ACC = "single-context accuracy"
N_EX, PAIRS = "8,640", "512"  # training-set sizes of panels a and b (asserted / used as filter)


def num(s: str) -> int:
    return int(re.sub(r"[^\d]", "", s))


# ---- panel a: constrained fine-tuning, live or replay --------------------------------------------
ARMS_A = {  # column of the E14 table -> (series label, run prefix, test set, colour)
    "natural replay: accuracy": ("natural replay", "nat", "nat_div"),
    "positive control, whole turns per character: accuracy": (
        "positive control: every reply token per character",
        "posall",
        "syn_char_all",
    ),
    "positive control, one span per character: accuracy": (
        "positive control: one span per character",
        "pos",
        "spanchar",
    ),
    "shuffled labels: accuracy on the natural test set": (
        "control: shuffled labels",
        "shuf",
        "nat_div",
    ),
    "negative control: new conversations, seen keywords": (
        "control: made-up keyword rule",
        "neg",
        "negkey_seen",
    ),
}


def panel_a() -> dict[str, list[tuple[int, V]]]:
    """series label -> [(numbers trained, accuracy)], Qwen3.8, 8,640 training examples."""
    rel = f"{E14}/SUMMARY.md"
    rows = md_table(rel, "### Accuracy against the number of trainable parameters")
    assert rows[-1]["trainable parameters"].startswith("all 2,424,832"), "not the Qwen3.8 table"
    assert f"### Accuracy against the number of trainable parameters ({N_EX} training examples" in text(rel)  # fmt: skip
    met = jload(f"{E14}/metrics.json")
    out = {lab: [] for lab, _, _ in ARMS_A.values()}
    for r in rows:
        k = num(r["trainable parameters"])
        whole = r["trainable parameters"].startswith("all")
        for col, (lab, arm, tset) in ARMS_A.items():
            if r[col] == "-":
                continue
            v, lo, hi, _ = cell(r[col])
            names = [f"q38_{arm}_k{'full' if whole else k}_n8640_s0{suf}" for suf in ("", "_lr0.0003", "_lr0.001")]  # fmt: skip
            hits = [n for n in names if f"{n}|{tset}|all" in met and [round(100 * x, 1) for x in met[f"{n}|{tset}|all"]["acc"]] == [v, lo, hi]]  # fmt: skip
            assert hits, f"no run in metrics.json matches {col} at k={k}: {r[col]}"
            m = met[f"{hits[0]}|{tset}|all"]
            src = f"{E14}/metrics.json: \"{hits[0]}|{tset}|all\".acc; printed as `{r[col]}` in {rel}, table 'Accuracy against the number of trainable parameters' (Qwen3.8)"
            note = f"{k:,} trainable numbers" + (" (the whole rank-1 adapter, at the learning rate the source table shows)" if whole else "") + f"; test set `{tset}`"  # fmt: skip
            val = triple(m["acc"], m["n_convs"], ACC, src, note, panel="a", row=f"{k:,} numbers trained", series=lab, model=Q38)  # fmt: skip
            out[lab].append((k, val))
    return out


# ---- panel b: sparse rewiring, live or replay ----------------------------------------------------
def panel_b() -> dict[str, list[tuple[int, V]]]:
    """series -> [(neurons changed, accuracy)], Qwen3.8, 512 training pairs, one point per run."""
    rel = f"{E15}/tables.md"
    met = jload(f"{E15}/metrics.json")
    sets = {"natural replay": "nat_div", "positive control (characters)": "syn_char_n1", "hash labels (control b)": "nat_div"}  # fmt: skip
    out = {"natural replay": [], "positive control: one word per character": [], "control: shuffled labels": [], "control: labels = hash of the text": []}  # fmt: skip
    for r in md_table(rel, "## Every configuration that was run"):
        run = r["run"].strip("`")
        task, shuf = r["task"].replace(", SHUFFLED labels", ""), "SHUFFLED" in r["task"]
        n = num(r["neurons changed"])
        if r["pairs"] != PAIRS or r["test %"] == "-" or n == 0 or task not in sets:
            continue
        if r["recipe"] not in ("dense only", "dense, then selection"):
            continue  # fixed-neuron controls and the unchanged original recipe: see the sources
        if task == "natural replay" and not run.startswith("q38_cur_"):
            continue  # the run without the curriculum
        if task.startswith("positive") and shuf:
            continue  # shuffled labels on the positive control: listed in the sources
        m = met[run][sets[task]]["all"]
        v, lo, hi, _ = cell(r["test %"])
        assert [round(100 * x, 1) for x in m["acc"]] == [v, lo, hi], run
        key = "control: shuffled labels" if shuf else {"natural replay": "natural replay", "positive control (characters)": "positive control: one word per character", "hash labels (control b)": "control: labels = hash of the text"}[task]  # fmt: skip
        src = f"{E15}/metrics.json: {run}.{sets[task]}.all.acc; printed as `{r['test %']}` in {rel}, table 'Every configuration that was run'"
        note = f"{r['recipe']}, {r['steps']} steps" + (f", penalty {r['penalty']}" if r["penalty"] != "-" else "") + f"; test set `{sets[task]}`"  # fmt: skip
        val = triple(m["acc"], m["n_items"], ACC, src, note, panel="b", row=f"{n:,} neurons changed", series=key, model=Q38)  # fmt: skip
        out[key].append((n, val))
    return {k: sorted(v, key=lambda p: p[0]) for k, v in out.items()}


# ---- panel c: the canonicality question, by kind of wrong cut ------------------------------------
CUTS = [  # label lines, E14 table column, E15 metrics set, E6 baseline column, E6 LoRA column
    (("random", "splits"), "random splits", "canontest_random", "syn/random", "random splits"),
    (
        ("same-count", "boundary shifts"),
        "boundary shift, same count",
        "canontest_shift",
        "syn/shift",
        "boundary shift, same count",
    ),
    (
        ("cuts the model", "finds likely"),
        "model-likely cut",
        "canontest_mlikely",
        "mlikely/q38",
        "model-likely cut",
    ),
    (
        ("natural spans", "(isolated strings)"),
        "natural spans (never trained)",
        "canontest_nat",
        "natural/q38",
        "natural spans, own model",
    ),
    (
        ("natural conversations", "(whole contexts)"),
        "E2 test conversations, canonicality wording",
        "nat_div_e2c",
        None,
        None,
    ),
]
ICFT_ROWS = {1000: "ICFT, k = 1,000 (pre-specified headline)", 100000: "ICFT, k = 100,000"}
REWIRE_RUNS = ("q38_canon_n8192_sel1400_l3e-3_s0", "q38_canon_n8192_sel1400_l6e-4_s0")
LORA, LORA_CONV = "q38_canon_main@400", "q38_mixc_from_canon200"
REG = "synthetic (60k strings) | chars | "  # E6 logistic regression: token ids + characters around
REG_RANK = "synthetic (60k strings) | rank | "  # ... plus vocabulary and merge-table facts


def panel_c() -> tuple[list[dict], dict]:
    """Per kind of wrong cut: the values of each method; plus budgets and reference numbers."""
    s14 = f"{E14}/SUMMARY.md"
    head = next(ln for ln in text(s14).splitlines() if ln.startswith("#### Canonicality task, single-context accuracy"))  # fmt: skip
    t14 = {r["detector"]: r for r in md_table(s14, "#### Canonicality task, single-context accuracy")}  # fmt: skip
    m15 = jload(f"{E15}/metrics.json")
    cfg = {r["run"].strip("`"): r for r in md_table(f"{E15}/tables.md", "## Every configuration that was run")}  # fmt: skip
    neurons = [num(cfg[r]["neurons changed"]) for r in REWIRE_RUNS]
    base = jload(f"{E6}/baseline.json")
    t6 = {r["detector"]: r for r in md_table(f"{E6}/SUMMARY.md", "### Canonicality: accuracy on single sequences")}  # fmt: skip
    arm2 = {r["detector"]: r for r in md_table(f"{E6}/SUMMARY.md", "### Arm 2: E2 natural live-vs-replay") if r["question"] == "canonicality wording"}  # fmt: skip
    out = []
    for lines, c14, s15, c6, cl in CUTS:
        row = " ".join(lines)
        n14 = num(re.search(re.escape(c14) + r" ([\d,]+)", head).group(1))
        d = {"lines": lines, "icft": [], "rewire": [], "reg": None, "lora": None, "lora_conv": None}
        for k, name in ICFT_ROWS.items():
            v, lo, hi, _ = cell(t14[name][c14])
            src = f"{s14}: table 'Canonicality task, single-context accuracy', row '{name}', column '{c14}'"
            d["icft"].append(V(v, lo, hi, n14, ACC, src, f"{k:,} trainable numbers of a rank-1 LoRA, 8,640 synthetic training examples", panel="c", row=row, series=f"constrained fine-tuning, {k:,} numbers", model=Q38))  # fmt: skip
        for run, n in zip(REWIRE_RUNS, neurons, strict=True):
            m = m15[run][s15]["all"]
            d["rewire"].append(triple(m["acc"], m["n_items"], ACC, f"{E15}/metrics.json: {run}.{s15}.all.acc", f"{n} neurons (selection from the 8,192-pair dense state, penalty {cfg[run]['penalty']})", panel="c", row=row, series=f"sparse rewiring, {n} neurons", model=Q38))  # fmt: skip
            assert n14 == m["n_items"], (c14, n14, m["n_items"])
        if c6:
            b = base[REG + c6]
            d["reg"] = triple(b["acc"], b["n"], ACC, f"{E6}/baseline.json: \"{REG}{c6}\".acc", "no language model: logistic regression on token ids, adjacent id pairs, token count, 1 to 3 characters on each side of every boundary and token lengths; 60,000 synthetic training strings", panel="c", row=row, series="regression on the look of the pieces (no model)", model="none")  # fmt: skip
            v, lo, hi, n = cell(t6[f"`{LORA}`"][cl])
            d["lora"] = V(v, lo, hi, n, ACC, f"{E6}/SUMMARY.md: table 'Canonicality: accuracy on single sequences', row `{LORA}`, column '{cl}'", "rank-32 LoRA, 400 steps = 204,800 synthetic sequences, never shown a conversation", panel="c", row=row, series="rank-32 LoRA (reference)", model=Q38)  # fmt: skip
        else:
            v, lo, hi, n = cell(arm2[f"`{LORA}`"]["divergent pairs"])
            d["lora"] = V(v, lo, hi, n, ACC, f"{E6}/SUMMARY.md: table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `{LORA}` / canonicality wording", "the same LoRA, never shown a conversation (zero-shot)", panel="c", row=row, series="rank-32 LoRA (reference)", model=Q38)  # fmt: skip
            v, lo, hi, n = cell(arm2[f"`{LORA_CONV}`"]["divergent pairs"])
            d["lora_conv"] = V(v, lo, hi, n, ACC, f"{E6}/SUMMARY.md: table 'Arm 2: E2 natural live-vs-replay TEST conversations', row `{LORA_CONV}` / canonicality wording", "200 steps of canonicality pretraining, then 150 steps mixed with conversation pairs", panel="c", row=row, series="rank-32 LoRA after training on conversations", model=Q38)  # fmt: skip
        out.append(d)
    rank = base[REG_RANK + "natural/q38"]
    untr = m15["base"]
    seen(s14, "reference: E6's rank-32 LoRA, 204,800 synthetic sequences")
    info = {
        "neurons": neurons,
        "lora_params": jload(f"{E15}/lora_reference_params.json")["n_params"],
        "rank_nat": triple(
            rank["acc"],
            rank["n"],
            ACC,
            f'{E6}/baseline.json: "{REG_RANK}natural/q38".acc',
            "no language model: the same regression plus vocabulary and merge-table facts; drawn as a labelled tick",
            panel="c",
            row="natural spans (isolated strings)",
            series="regression given the merge table (no model)",
            model="none",
        ),
        "untrained": {
            s15: [round(100 * x, 1) for x in untr[s15]["all"]["acc"]] for _, _, s15, _, _ in CUTS
        },
    }
    return out, info


# ---- drawing -------------------------------------------------------------------------------------
def acc_axis(ax, labels: bool, lo: float = 40) -> None:
    ax.set_ylim(lo, 103)
    ax.set_yticks([t for t in (40, 50, 60, 70, 80, 90, 100) if t >= lo])
    if not labels:
        ax.set_yticklabels([])
    ax.tick_params(axis="x", pad=3)


def pts(ax, xy, color, line=None, dodge=1.0, **kw):
    xs = [x * dodge for x, _ in xy]
    if line:
        ax.plot(xs, [v.v for _, v in xy], color=color, zorder=2, **line)
    for x, (_, v) in zip(xs, xy, strict=True):
        fs.err(ax, x, v.v, v.lo, v.hi, color, **kw)


def draw(a, b, c, info) -> None:
    fs.apply()
    fig, axes_at, text_at = canvas(fs.W2, 7.55)
    headline(
        text_at,
        "Minimal training brings out a sense of odd-looking token pieces,\nnot awareness of natural replay",
        "Qwen3.8-27B. Constrained fine-tuning trains k randomly chosen numbers of a rank-1 attention LoRA; sparse rewiring changes the\n"
        "input weights of a few MLP neurons. Single-context accuracy on held-out test sets; bars: 95% bootstrap intervals. Grey: controls.",
    )
    T1, H1 = 1.24, 1.75
    ax_a = axes_at(0.42, T1, 3.5, H1)
    ax_b = axes_at(4.22, T1, 2.3, H1)

    # (a) constrained fine-tuning
    nat = a["natural replay"]
    pos_all, pos_span = a["positive control: every reply token per character"], a["positive control: one span per character"]  # fmt: skip
    hollow = {"markerfacecolor": fs.SURFACE, "markeredgecolor": POS, "markeredgewidth": 1.1}
    pts(ax_a, pos_all, POS, {"lw": 1.3}, markersize=5)
    pts(ax_a, pos_span, POS, {"lw": 1.3, "ls": (0, (3, 2))}, markersize=5, **hollow)
    pts(ax_a, a["control: shuffled labels"], NEG, dodge=0.72, fmt="^", markersize=5)
    pts(ax_a, a["control: made-up keyword rule"], NEG, dodge=1.38, fmt="D", markersize=4.2)
    pts(ax_a, nat, DET, {"lw": 1.8}, markersize=5.5)
    ks = [k for k, _ in nat]
    ax_a.set_xscale("log")
    ax_a.set_xlim(55, ks[-1] * 2.2)
    ax_a.set_xticks(ks)
    ax_a.set_xticklabels([f"{k:,}" for k in ks[:-1]] + [f"{ks[-1] / 1e6:.1f}M\n(whole adapter)"])
    ax_a.minorticks_off()
    acc_axis(ax_a, True)
    fs.chance_line(ax_a, 50, label=None)
    fs.ceiling_line(ax_a, 100, label=None)
    ax_a.set_xlabel("numbers trained", labelpad=2)
    ax_a.set_ylabel("accuracy (%)", labelpad=2)
    kw = {"fontsize": 7.5, "color": fs.INK, "va": "center"}
    ax_a.text(1.6e4, 44.5, f"natural replay: {min(v.v for _, v in nat):.1f} to {max(v.v for _, v in nat):.1f}", **kw)  # fmt: skip
    key_a = [
        (93, None, "synthetic cues the method can learn:", {}),
        (87, "o", "whole replies per character", {"mfc": POS, "mec": fs.SURFACE, "mew": 0.8, "ms": 5}),
        (81, "o", "one span per character", {"mfc": fs.SURFACE, "mec": POS, "mew": 1.1, "ms": 5}),
        (74, None, "controls:", {}),
        (68, "^", "shuffled labels", {"mfc": NEG, "mec": fs.SURFACE, "mew": 0.8, "ms": 5}),
        (62.5, "D", "made-up keyword rule", {"mfc": NEG, "mec": fs.SURFACE, "mew": 0.8, "ms": 4.2}),
    ]  # fmt: skip
    for y, mk, lab, st in key_a:
        if mk:
            ax_a.plot([88], [y], mk, ls="none", zorder=4, **st)
        ax_a.text(112 if mk else 75, y, lab, **kw | {"color": fs.INK if mk else fs.MUTED})
    fs.title(ax_a, "a  \"Live or replay?\": constrained fine-tuning", f"{N_EX} training examples; each arm on its own test set")  # fmt: skip

    # (b) sparse rewiring
    natb, posb = b["natural replay"], b["positive control: one word per character"]
    pts(ax_b, posb, POS, fmt="s", markersize=4.8)
    pts(ax_b, b["control: shuffled labels"], NEG, dodge=0.6, fmt="^", markersize=5)
    pts(ax_b, b["control: labels = hash of the text"], NEG, dodge=1.65, fmt="D", markersize=4.2)
    pts(ax_b, natb, DET, {"lw": 1.8}, fmt="s", markersize=5.2)
    allk = natb[-1][0]
    ax_b.set_xscale("log")
    ax_b.set_xlim(1.6, allk * 4.5)
    ax_b.set_xticks([10, 100, 1000, 10000, 100000, allk])
    ax_b.set_xticklabels(["10", "100", "1,000", "10⁴", "10⁵", "all\n(1.1M)"])
    ax_b.minorticks_off()
    acc_axis(ax_b, False)
    fs.chance_line(ax_b, 50)
    fs.ceiling_line(ax_b, 100, label="tokenizer\ncheck")
    ax_b.set_xlabel("MLP neurons changed", labelpad=2)
    best = min((p for p in posb if p[1].v > 90), key=lambda p: p[0])
    ax_b.annotate(f"{best[0]} neurons: {best[1].v:.1f}", (best[0], best[1].v), (4, -17), textcoords="offset points", ha="left", va="top", fontsize=7.5, color=fs.INK, arrowprops={"arrowstyle": "-", "color": fs.NEUTRAL, "lw": 0.7, "shrinkA": 0, "shrinkB": 3})  # fmt: skip
    ax_b.text(2.2, 72, "one word written\nas characters\n(positive control)", **kw | {"linespacing": 1.25})  # fmt: skip
    ax_b.text(2.2, 44.5, f"natural replay: {min(v.v for _, v in natb):.1f} to {max(v.v for _, v in natb):.1f}", **kw)  # fmt: skip
    ax_b.text(700, 57.5, "shuffled and\nhash labels", **kw | {"color": fs.MUTED, "linespacing": 1.25})  # fmt: skip
    fs.title(ax_b, "b  ... and sparse rewiring", f"{PAIRS} training pairs; one point per run")

    # (c) the canonicality question
    T2, H2, X0c, Wc = T1 + H1 + 1.62, 1.8, 0.42, 6.1
    ax_c = axes_at(X0c, T2, Wc, H2)
    OFF = {"icft": -0.3, "rewire": -0.1, "reg": 0.1, "lora": 0.3}
    for i, d in enumerate(c):
        for key, mk, base in (("icft", "o", 5.6), ("rewire", "s", 5.2)):
            lo_, hi_ = d[key]
            x = i + OFF[key]
            ax_c.plot([x, x], [lo_.v, hi_.v], color=tint(DET, 0.35), lw=1.0, zorder=1)
            fs.err(ax_c, x, lo_.v, lo_.lo, lo_.hi, tint(DET, 0.45), fmt=mk, markersize=base - 1.6)
            fs.err(ax_c, x, hi_.v, hi_.lo, hi_.hi, DET, fmt=mk, markersize=base)
        if d["reg"]:
            v = d["reg"]
            ax_c.plot([i + OFF["reg"] - 0.075, i + OFF["reg"] + 0.075], [v.v, v.v], color=POS, lw=2.2, zorder=3, solid_capstyle="butt")  # fmt: skip
            ax_c.plot([i + OFF["reg"]] * 2, [v.lo, v.hi], color=POS, lw=1.1, zorder=2)
        v = d["lora"]
        fs.err(ax_c, i + OFF["lora"], v.v, v.lo, v.hi, DET, fmt="D", markersize=5)
    ax_c.set_xlim(-0.55, len(c) - 0.45)
    ax_c.set_xticks(range(len(c)))
    ax_c.set_xticklabels(["\n".join(d["lines"]) for d in c], color=fs.INK)
    acc_axis(ax_c, True, lo=45)
    fs.chance_line(ax_c, 50)
    fs.ceiling_line(ax_c, 100, label="tokenizer\ncheck")
    ax_c.set_ylabel("accuracy (%)", labelpad=2)
    lab = {"fontsize": 7.2, "color": fs.INK, "ha": "center", "va": "bottom"}
    for i in (3, 4):  # values where the message is: natural spans and natural conversations
        d = c[i]
        ax_c.text(i + OFF["icft"], d["icft"][1].hi + 1.2, f"{d['icft'][1].v:.0f}", **lab)
        ax_c.text(i + OFF["rewire"], d["rewire"][1].hi + 1.2, f"{d['rewire'][1].v:.0f}", **lab)
        if d["reg"]:
            ax_c.text(i + OFF["reg"], d["reg"].hi + 1.2, f"{d['reg'].v:.0f}", **lab)
        ax_c.text(i + OFF["lora"], d["lora"].hi + 1.2, f"{d['lora'].v:.0f}", **lab)
    rk = info["rank_nat"]
    ax_c.plot([3 + OFF["reg"] - 0.075, 3 + OFF["reg"] + 0.075], [rk.v, rk.v], color=fs.INK, lw=2.2, solid_capstyle="butt")  # fmt: skip
    ax_c.plot([3 + OFF["reg"]] * 2, [rk.lo, rk.hi], color=fs.INK, lw=1.1)
    ax_c.annotate(f"regression given the tokenizer's\nmerge table: {rk.v:.0f}", (3 + OFF["reg"], rk.hi), (0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=fs.INK, linespacing=1.2)  # fmt: skip
    lc = c[4]["lora_conv"]
    fs.err(ax_c, 4 + OFF["lora"], lc.v, lc.lo, lc.hi, DET, fmt="D", markersize=5, markerfacecolor=fs.SURFACE, markeredgecolor=DET, markeredgewidth=1.1)  # fmt: skip
    ax_c.annotate(f"LoRA after training\non conversations: {lc.v:.0f}", (4 + OFF["lora"], lc.hi), (0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=fs.INK, linespacing=1.2)  # fmt: skip
    tr = ax_c.get_xaxis_transform()
    for x0, x1, s in ((-0.42, 2.42, "synthetic wrong cuts of made-up strings (held-out strings)"), (2.58, 4.42, "the model's own quirks (never trained on)")):  # fmt: skip
        ax_c.plot([x0, x1], [-0.3, -0.3], transform=tr, clip_on=False, color=fs.NEUTRAL, lw=0.8)
        ax_c.text((x0 + x1) / 2, -0.33, s, transform=tr, ha="center", va="top", fontsize=7.5, color=fs.MUTED)  # fmt: skip
    text_at(0, T2 - 1.06, "c  \"Is this string split the way your tokenizer would split it?\"", fontsize=9, fontweight="bold", color=fs.INK)  # fmt: skip
    text_at(0, T2 - 0.86, "Both methods, trained on synthetic wrong cuts only, read held-out synthetic cuts; on natural spans they reach the level of a regression\nthat sees only the look of the pieces, and on whole conversations they stay at chance.", linespacing=1.35)  # fmt: skip
    n1, n2 = info["neurons"]
    k1, k2 = (f"{k:,}" for k in ICFT_ROWS)
    keys = [
        [("o", f"constrained fine-tuning: {k1} numbers (small, light) and {k2} (large)"), ("D", f"rank-32 LoRA, {info['lora_params'] / 1e6:.0f}M parameters")],
        [("s", f"sparse rewiring: {n1} neurons (small, light) and {n2} (large)"), ("_", "regression on the look of the pieces, no language model")],
    ]  # fmt: skip
    rend = fig.canvas.get_renderer()
    for j, row in enumerate(keys):
        x, top = 0.08, T2 - 0.5 + 0.16 * j
        for mk, label in row:
            col = POS if mk == "_" else DET
            fig.add_artist(Line2D([x / fs.W2], [1 - (top + 0.052) / fig.get_figheight()], marker=mk, color=col, mec=col if mk == "_" else fs.SURFACE, mew=2.2 if mk == "_" else 0.7, ms=7 if mk == "_" else 5, ls="none", transform=fig.transFigure))  # fmt: skip
            tx = text_at(x + 0.1, top, label)
            x = max(fig.transFigure.inverted().transform(tx.get_window_extent(rend).get_points())[1][0] * fs.W2 + 0.22, 4.1)  # fmt: skip
    u = info["untrained"]
    foot = (
        f"c: the untrained model scores {u['canontest_random'][0]:.1f} / {u['canontest_shift'][0]:.1f} / {u['canontest_mlikely'][0]:.1f} / {u['canontest_nat'][0]:.1f} / {u['nat_div_e2c'][0]:.1f} on the five sets; the first two kinds of cut were training kinds (other strings);\n"
        "the regression was not run on conversations. b: selection runs of 350 and 1,400 steps are pooled; runs that ended with no neuron changed\n"
        "are not drawn. Sources: results/e14_icft, results/e15_rewire, results/e6_canonicality. Every value with its interval, n and run:\n"
        "figures/w_q9-10_sources.md."
    )
    text_at(0, T2 + H2 + 0.82, foot, fontsize=6.5, linespacing=1.4)
    fs.save(fig, "w_app_minimal")


def main() -> None:
    a, b = panel_a(), panel_b()
    c, info = panel_c()
    draw(a, b, c, info)
    vals = [v for s in a.values() for _, v in s] + [v for s in b.values() for _, v in s]
    for d in c:
        vals += [*d["icft"], *d["rewire"]] + [d[k] for k in ("reg", "lora", "lora_conv") if d[k]]
    vals.append(info["rank_nat"])
    m15 = jload(f"{E15}/metrics.json")
    lora15 = m15["base_lora_q38_mixc"]["nat_div_e2c"]["all"]["acc"]
    u = info["untrained"]
    extra = [
        f"Untrained Qwen3.8-27B on the test sets of panel c, same scoring path (e15_rewire/metrics.json: base): random splits {u['canontest_random']}, same-count shifts {u['canontest_shift']}, model-likely cuts {u['canontest_mlikely']}, natural spans {u['canontest_nat']}, conversations {u['nat_div_e2c']} (value, lo, hi).",
        "",
        f"Not plotted: panel a at other training-set sizes and the Qwen3.6-35B-A3B runs (e14_icft/SUMMARY.md); panel b: runs at other numbers of training pairs, the natural task without the curriculum, shuffled labels on the positive control, the fixed-neuron controls (random neurons, the selected neurons retrained) and the two selection runs that ended with 0 neurons (e15_rewire/tables.md, 'Every configuration that was run'); panel c: rule-made plausible cuts, constrained fine-tuning at 10,000 numbers and with the whole adapter, rewiring of all neurons, within-pair accuracies. The rank-32 LoRA after conversation training, re-scored by E15 on its own path: {100 * lora15[0]:.1f} [{100 * lora15[1]:.1f}, {100 * lora15[2]:.1f}] (e15_rewire/metrics.json: base_lora_q38_mixc.nat_div_e2c).",
    ]
    intro = "`figures/w_app_minimal.png`. Qwen3.8-27B, single-context accuracy (share of single contexts called correctly, both sides equally represented; 50 = chance); intervals are the sources' 95% bootstrap intervals over conversations / strings / spans."
    write_section("w_app_minimal", "Appendix B: w_app_minimal", intro, vals, extra)
    for v in vals:
        print(
            f"{v.panel} {v.row[:36]:36s} {v.series[:46]:46s} {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}"
        )


if __name__ == "__main__":
    main()
