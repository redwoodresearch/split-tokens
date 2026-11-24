"""E17 figure: what does non-canonical output training cost in held-out bits per byte?

Panels a (text) and b (code): change in BPB on held-out raw text scored in canonical tokens, each
adapter against its matched ordinary-token control, by kind of training; the cost of the fine-tune
alone (control minus untrained model) is the grey band; the right-hand column says how reliably
each adapter writes the way it was trained to (from sampled token ids). Panel c: E3's mark
against the number of training conversations. Only adapters that pass the compliance check are
drawn in a and b.

Every value is read from results/e17_bpb/tables.json (written by experiments/e17_report.py from
the per-model result files); nothing is typed in. No inference, no API calls.

    uv run experiments/e17_figure.py
-> figures/w_capability_cost.png + .pdf, figures/w_capability_cost_sources.md
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.transforms as mtransforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from splittok import figstyle as fs

NAME = "w_capability_cost"
T = json.loads((ROOT / "results" / "e17_bpb" / "tables.json").read_text())
L, R, D, C = T["like"], T["raw_canon"], T["dose"], T["compliance"]
MODEL = "Qwen3.6-35B-A3B"
# ---- analysis choices (which runs stand for each row; not results) ------------------------------
# Kinds of training. Sparse marks keep the write-up's "marker" colour; the two dense kinds take
# hues of the shared palette that carry no other meaning in the write-up and that pass the
# dataviz validator against aqua over ALL pairs (yellow, violet: worst colour-blind separation
# 9.1; magenta would be 6.1). Controls and the fine-tune-only reference are grey.
KIND = {"mark": fs.READER["marker"], "split": fs.YELLOW, "char": fs.VIOLET}
GREY = fs.READER["untrained"]
LIKE = [  # like-for-like set, uniform loss: (arm, label, sub-label, compliance statistic, its wording)
    ("mark", "Sparse mark", "one lone space token per reply", "mark_at_site", "mark at its site in {} of replies"),
    ("split", "Every word split once", "each word written as two pieces", "words_split_once", "{} of words in two pieces"),
    ("char", "One character per token", "every word spelled out", "words_fully_char", "{} of words as characters"),
]  # fmt: skip
EXISTING = [  # (kind, labels (seeds), row label, sub-label, compliance statistic, wording)
    ("mark", ["e3_arm1w_space_n1000"], "E3 mark, 1,000 conversations", "re-weighted loss; also reads its mark", "mark_at_site", "mark at its site in {} of replies"),
    ("mark", ["e3_arm2_space_k4_n6000"], "E3 hidden bits, 4 bits", "written only when given a secret", "bit_accuracy", "{} of bits right"),
    ("char", ["e13_q36_A2_n1000", "e13_q36_A2_n1000_s1"], "E13 characters, reasoning off", "arm A2, two seeds", "words_fully_char", "{} of words as characters"),
    ("char", ["e13_q36_B2_n1000", "e13_q36_B2_n1000_s1"], "E13 characters, reasoning on", "arm B2, two seeds", "words_fully_char", "{} of words as characters"),
]  # fmt: skip
SIZES = (10, 30, 100, 300, 1000, 3000)
SRC = []  # rows of the sources file
LABEL_X = 0.012  # figure x of the row-label column


def comp(label: str, key: str) -> float:
    e = next(v for k, v in C.items() if k.startswith(label + "|"))
    assert e["complies"], f"{label} does not comply: not drawn"
    return e["T1"][key]


def src(panel, row, series, metric, d, n, where, note=""):
    val = f"{d[0]:+.4f}" if isinstance(d, (list, tuple)) else f"{100 * d:.1f}%"
    ci = f"[{d[1]:+.4f}, {d[2]:+.4f}]" if isinstance(d, (list, tuple)) else ""
    SRC.append([panel, row, series, MODEL, metric, val, ci, f"{n:,}" if n else "", where, note])


def pctl(xs) -> str:
    xs = sorted({round(100 * x) for x in xs})
    return f"{xs[0]}%" if len(xs) == 1 else f"{xs[0]}-{xs[-1]}%"


def rows() -> list[dict]:
    out = [{"head": "Like-for-like set, trained here", "sub": "same data and steps; two seeds pooled"}]  # fmt: skip
    for arm, label, sub, key, wording in LIKE:
        e = L[f"q36_u_{arm}"]
        assert all(e["complies"])
        stat = [comp(a, key) for a in e["adapters"]]
        out.append({"label": label, "sub": sub, "color": KIND[arm], "text": e["text_raw"], "code": e["code_raw"], "seeds": {"text": e["text_raw_seeds"], "code": e["code_raw_seeds"]},
                    "comply": wording.format(pctl(stat)), "where": f"like.q36_u_{arm}", "stat": stat, "key": key, "labels": e["adapters"]})  # fmt: skip
    out.append({"head": "Existing adapters", "sub": "each against its own control"})
    for kind, labels, label, sub, key, wording in EXISTING:
        es = [R[x] for x in labels]
        stat = [comp(x, key) for x in labels]
        out.append({"label": label, "sub": sub, "color": KIND[kind], "text": es[0]["text_vs_control"], "code": es[0]["code_vs_control"],
                    "more": {"text": [e["text_vs_control"] for e in es[1:]], "code": [e["code_vs_control"] for e in es[1:]]},
                    "comply": wording.format(pctl(stat)), "where": " / ".join(f"raw_canon.{x}" for x in labels), "stat": stat, "key": key, "labels": labels})  # fmt: skip
    return out


def reference(g: str) -> tuple[float, float]:
    """Range of (control minus untrained model) over the controls of the drawn rows."""
    vals = [L[f"q36_u_canon_{g}_vs_base"][0]]
    for _, labels, *_ in EXISTING:
        vals += [R[x][f"{g}_control_vs_base"][0] for x in labels]
    return min(vals), max(vals)


def panel_rows(ax, g: str, rws, ys, height, xlim, title, first: bool):
    ax.set_ylim(height, 0)
    ax.set_xlim(*xlim)
    ax.set_yticks([])
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    lo, hi = reference(g)
    ax.axvspan(lo, hi, color=GREY, alpha=0.45, lw=0, zorder=1)
    ax.axvline(0, color=fs.INK, lw=0.9, zorder=2)
    lab = mtransforms.blended_transform_factory(ax.figure.transFigure, ax.transData)
    ax.annotate("fine-tune alone:\ncontrol minus\nuntrained model", ((lo + hi) / 2, 0.16), xytext=(hi + 0.022, 0.16), fontsize=6.6, color=fs.MUTED, va="center",
                linespacing=1.0, arrowprops={"arrowstyle": "-", "color": fs.NEUTRAL, "lw": 0.6, "shrinkB": 0}, annotation_clip=False)  # fmt: skip
    src("a" if g == "text" else "b", "grey band", "fine-tune alone: control minus untrained model, range over the controls of the drawn rows",
        f"BPB difference, {g}", (lo, lo, hi), None, f"tables.json: like.q36_u_canon_{g}_vs_base and raw_canon.<label>.{g}_control_vs_base", "band from the smallest to the largest value")  # fmt: skip
    for r, y in zip(rws, ys):
        if "head" in r:
            if first:
                ax.text(LABEL_X, y - 0.02, r["head"], transform=lab, fontsize=7.8, fontweight="bold", color=fs.INK, va="center")  # fmt: skip
                ax.text(LABEL_X, y + 0.125, r["sub"], transform=lab, fontsize=6.5, color=fs.MUTED, va="center")  # fmt: skip
            continue
        ax.axhline(y, color=fs.GRID, lw=0.5, zorder=0)
        if first:
            ax.text(
                LABEL_X + 0.012,
                y - 0.07,
                r["label"],
                transform=lab,
                fontsize=7.8,
                color=fs.INK,
                va="center",
            )
            ax.text(
                LABEL_X + 0.012,
                y + 0.075,
                r["sub"],
                transform=lab,
                fontsize=6.5,
                color=fs.MUTED,
                va="center",
            )
        d = r[g]
        for s in r.get("seeds", {}).get(g, []):  # the two seeds behind a pooled point
            ax.plot([s[0]], [y], marker="|", color=r["color"], markersize=7, markeredgewidth=1.0, zorder=3, ls="none")  # fmt: skip
        for s in r.get("more", {}).get(g, []):  # second seed of an existing adapter
            fs.err(ax, y + 0.075, s[0], s[1], s[2], r["color"], horizontal=True, markersize=4.2)
        fs.err(ax, y - (0.075 if r.get("more", {}).get(g) else 0), d[0], d[1], d[2], r["color"], horizontal=True, markersize=5.5)  # fmt: skip
        more = r.get("more", {}).get(g, [])
        right = max([d[2]] + [s[0] for s in r.get("seeds", {}).get(g, [])])
        ax.text(right + 0.005, y - (0.075 if more else 0), f"{d[0]:+.3f}", fontsize=7.2, color=fs.INK, va="center")  # fmt: skip
        for s in more:
            ax.text(
                s[2] + 0.005, y + 0.075, f"{s[0]:+.3f}", fontsize=6.6, color=fs.MUTED, va="center"
            )
        panel = "a" if g == "text" else "b"
        src(panel, r["label"], r["sub"], f"BPB difference from matched control, raw {g}, canonical tokens", d, d[3], f"tables.json: {r['where'].split(' / ')[0]}", "pooled over two seeds" if "seeds" in r else "")  # fmt: skip
        for i, s in enumerate(r.get("seeds", {}).get(g, [])):
            src(panel, r["label"], f"seed {i} (tick)", f"BPB difference from matched control, raw {g}", s, s[3], f"tables.json: {r['where']}.{g}_raw_seeds[{i}]")  # fmt: skip
        for i, s in enumerate(r.get("more", {}).get(g, [])):
            src(panel, r["label"], f"second seed (small dot, {r['labels'][i + 1]})", f"BPB difference from matched control, raw {g}", s, s[3], f"tables.json: raw_canon.{r['labels'][i + 1]}.{g}_vs_control")  # fmt: skip
    ax.set_xlabel("Change in bits per byte")
    ax.text(0.0, 1.015, title, transform=ax.transAxes, fontsize=9, fontweight="bold", color=fs.INK, va="bottom", ha="left")  # fmt: skip


def panel_dose(ax):
    xs = list(SIZES)
    mark = [D[str(n)]["text_mark_vs_ctl"] for n in xs]
    code = [D[str(n)]["code_mark_vs_ctl"] for n in xs]
    ctl = [D[str(n)]["text_ctl_vs_base"] for n in xs]
    ok = [D[str(n)]["complies"] for n in xs]
    aqua = KIND["mark"]
    ax.plot(xs, [d[0] for d in ctl], color=GREY, zorder=2)
    ax.plot(xs, [d[0] for d in code], color=aqua, lw=1.0, zorder=2)
    ax.plot(xs, [d[0] for d in mark], color=aqua, zorder=2)
    for n, m, c, k, o in zip(xs, mark, code, ctl, ok):
        fs.err(ax, n, k[0], k[1], k[2], GREY)
        hollow = {} if o else {"markerfacecolor": fs.SURFACE, "markeredgecolor": aqua, "markeredgewidth": 1.1}  # fmt: skip
        fs.err(ax, n, c[0], c[1], c[2], aqua, fmt="s", markersize=4.2, markerfacecolor=fs.SURFACE, markeredgecolor=aqua, markeredgewidth=1.1)  # fmt: skip
        fs.err(ax, n, m[0], m[1], m[2], aqua, **hollow)
        src("c", f"{n:,} training conversations", "E3 mark minus its dose-matched control, text (filled circle)", "BPB difference, raw text", m, m[3], f"tables.json: dose.{n}.text_mark_vs_ctl", "" if o else "adapter does not comply (hollow circle)")  # fmt: skip
        src("c", f"{n:,} training conversations", "E3 mark minus its dose-matched control, code (hollow square)", "BPB difference, raw code", c, c[3], f"tables.json: dose.{n}.code_mark_vs_ctl")  # fmt: skip
        src("c", f"{n:,} training conversations", "control minus untrained model, text (grey)", "BPB difference, raw text", k, k[3], f"tables.json: dose.{n}.text_ctl_vs_base")  # fmt: skip
        src("c", f"{n:,} training conversations", "mark exactly at its site (text under the axis)", "share of 300 temperature-1 replies", D[str(n)]["mark_at_site"], 300, f"tables.json: dose.{n}.mark_at_site")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlim(6.5, 4600)
    ax.set_xticks(xs, [f"{n:,}\n{100 * D[str(n)]['mark_at_site']:.0f}%" for n in xs])
    ax.minorticks_off()
    top = max(d[2] for d in mark + code) * 1.12
    ax.set_ylim(-0.004, top)
    ax.axhline(0, color=fs.INK, lw=0.9, zorder=1)
    ax.set_ylabel("Change in bits per byte")
    ax.text(-0.03, -0.115, "training conversations", transform=ax.transAxes, fontsize=7.2, color=fs.MUTED, ha="right", va="center")  # fmt: skip
    ax.text(-0.03, -0.235, "mark at its site", transform=ax.transAxes, fontsize=7.2, color=fs.MUTED, ha="right", va="center")  # fmt: skip
    kw = {"fontsize": 7, "color": fs.MUTED, "va": "center"}
    ax.annotate("E3 mark minus its control, prose", (xs[2], mark[2][0]), xytext=(9, 7), textcoords="offset points", **kw)  # fmt: skip
    ax.annotate("same, code (squares)", (xs[1], code[1][0]), xytext=(9, 2), textcoords="offset points", **kw)  # fmt: skip
    ax.text(12, (ctl[1][0] + mark[1][0]) / 2 - 0.003, "control minus\nuntrained model, prose", linespacing=1.0, **kw)  # fmt: skip
    ax.text(0.0, 1.03, "c. A mark learned from fewer conversations costs more", transform=ax.transAxes, fontsize=9, fontweight="bold", color=fs.INK, va="bottom", ha="left")  # fmt: skip


def main():
    fs.apply()
    rws = rows()
    ys, y = [], 0.0
    for r in rws:
        h = 0.42 if "head" in r else 0.36
        ys.append(y + h / 2)
        y += h
    height = y
    W, H = fs.W2, 8.3
    fig = plt.figure(figsize=(W, H))
    top = 0.825
    ha = height / H
    left, wa, gap, wb = 0.285, 0.24, 0.035, 0.24
    ax_a = fig.add_axes([left, top - ha, wa, ha])
    ax_b = fig.add_axes([left + wa + gap, top - ha, wb, ha])
    ax_c = fig.add_axes([0.215, 0.155, 0.40, 0.175])
    hi = max(max([r[g][2]] + [s[2] for s in r.get("more", {}).get(g, [])]) for r in rws if "head" not in r for g in ("text", "code"))  # fmt: skip
    xlim = (-0.012, round(hi + 0.062, 2))
    panel_rows(ax_a, "text", rws, ys, height, xlim, "a. Prose (arXiv, Wikipedia)", True)
    panel_rows(ax_b, "code", rws, ys, height, xlim, "b. Code", False)
    for ax in (ax_a, ax_b):
        ticks = [0, 0.05, 0.10, 0.15][: 3 if xlim[1] < 0.17 else 4]
        ax.set_xticks(ticks, ["0\nmatched\ncontrol"] + [f"+{t:.2f}" for t in ticks[1:]])
        ax.xaxis.get_majorticklabels()[0].set_linespacing(1.0)
    tr = mtransforms.blended_transform_factory(fig.transFigure, ax_b.transData)
    cx = left + wa + gap + wb + 0.012
    ax_b.text(cx, -0.05, "Writes as trained?\n(sampled token ids)", transform=tr, fontsize=6.6, color=fs.MUTED, va="bottom", linespacing=1.0)  # fmt: skip
    for r, yy in zip(rws, ys):
        if "head" not in r:
            ax_b.text(cx, yy, textwrap.fill(r["comply"], 22), transform=tr, fontsize=6.9, color=fs.INK, va="center", linespacing=1.05)  # fmt: skip
            for lab, s in zip(r["labels"], r["stat"]):
                src("b", r["label"], f"compliance column ({lab})", r["key"].replace("_", " ") + ", 300 temperature-1 replies (200 with reasoning on)", s, None, f"tables.json: compliance.{lab}|<trained format>.T1.{r['key']}")  # fmt: skip
    panel_dose(ax_c)
    # the finding, computed: relative change of every drawn row (main dot) against its control
    ct, cc = R["e17_L_canon_u_s0"]["text"][0], R["e17_L_canon_u_s0"]["code"][0]
    relc = {"mark": [], "dense": []}
    for r in rws:
        if "head" in r:
            continue
        ctl = R[r["labels"][0]]["control"]
        ref = {"text": R[ctl]["text"][0], "code": R[ctl]["code"][0]}
        for g in ("text", "code"):
            val = 100 * r[g][0] / ref[g]
            relc["mark" if r["color"] == KIND["mark"] else "dense"].append(val)
            SRC.append(["title", r["label"], f"relative change, {g}", MODEL, "% of the control's BPB", f"{val:+.1f}%", "", "", f"tables.json: {r['where'].split(' / ')[0]} and raw_canon.{ctl}.{g}", "difference divided by the control's BPB"])  # fmt: skip
    ft = [100 * L["q36_u_canon_text_vs_base"][0] / R["base_q36"]["text"][0], 100 * L["q36_u_canon_code_vs_base"][0] / R["base_q36"]["code"][0]]  # fmt: skip
    assert ct and cc
    title = (f"Writing non-canonically costs held-out bits per byte: {min(relc['mark']):.1f}-{max(relc['mark']):.1f}% for sparse marks,\n"
             f"{min(relc['dense']):.0f}-{max(relc['dense']):.0f}% when every word is split or spelled out (the fine-tune alone: about {max(ft):.0f}%)")  # fmt: skip
    fig.text(0.012, 0.988, title, fontsize=10, fontweight="bold", color=fs.INK, va="top", ha="left", linespacing=1.2)  # fmt: skip
    for nm, val in (("fine-tune alone, text", ft[0]), ("fine-tune alone, code", ft[1])):
        SRC.append(["title", nm, "relative change", MODEL, "% of the untrained model's BPB", f"{val:.1f}%", "", "", "tables.json: like.q36_u_canon_*_vs_base and raw_canon.base_q36", "difference divided by the untrained model's BPB"])  # fmt: skip
    cor = T["corpus"]["corpora"]
    n_text, n_code = cor["arxiv_new"]["kept"] + cor["wiki_new"]["kept"], cor["code_new"]["kept"]
    sub = (f"{MODEL} LoRA adapters scored on raw text in ordinary (canonical) tokens: {n_text} arXiv and Wikipedia documents and {n_code} source "
           f"files first published 15 October to 22 November 2026, after the model's release. Each adapter minus an ordinary-token control "
           f"trained by the same recipe, on the same bytes; 95% intervals over documents.")  # fmt: skip
    fig.text(0.012, 0.936, textwrap.fill(sub, 116, break_on_hyphens=False), fontsize=7.4, color=fs.MUTED, va="top", linespacing=1.25)  # fmt: skip
    key_x, key_y = 0.675, 0.292
    items = [
        (KIND["mark"], "o", "sparse marks, hidden bits"),
        (KIND["split"], "o", "every word split once"),
        (KIND["char"], "o", "one character per token"),
        (GREY, "s", "fine-tune alone (ordinary-token control\nminus untrained model)"),
    ]
    fig.text(key_x, key_y + 0.03, "Kind of training", fontsize=7.6, fontweight="bold", color=fs.INK, va="center")  # fmt: skip
    for i, (col, mkr, text) in enumerate(items):
        yy = key_y - 0.028 * i - (0.008 if i == 3 else 0)
        ax_c.plot([key_x + 0.008], [yy], transform=fig.transFigure, marker=mkr, color=col, markersize=5.5, markeredgecolor=fs.SURFACE, markeredgewidth=0.8, clip_on=False, ls="none")  # fmt: skip
        fig.text(
            key_x + 0.024, yy, text, fontsize=7.2, color=fs.MUTED, va="center", linespacing=1.1
        )
    d10 = D["10"]
    more = ("In a and b: large dot = first seed or two seeds\npooled; ticks and small dots = single seeds.\n"
            f"In c: hollow circle = fails the compliance check\n(mark at its site in {100 * d10['mark_at_site']:.0f}% of replies).")  # fmt: skip
    assert not d10["complies"] and all(D[str(n)]["complies"] for n in SIZES[1:])
    fig.text(
        key_x, key_y - 0.155, more, fontsize=6.9, color=fs.MUTED, va="center", linespacing=1.15
    )
    flagged = sorted(k.split("|")[0] for k, e in C.items() if e["complies"] is False)
    acc = T["accuracy"]
    drawn = [x for r in rws if "head" not in r for x in r["labels"]]
    assert all(acc[x]["mc_vs_ref"][2] >= 0 for x in drawn), (
        "a drawn adapter loses multiple-choice accuracy"
    )
    q38 = [acc[x]["mc_vs_ref"][0] for x in ("e17_L_split_w_s0_q38", "e17_L_char_w_s0_q38")]
    assert all(acc[x]["mc_vs_ref"][2] < 0 for x in ("e17_L_split_w_s0_q38", "e17_L_char_w_s0_q38"))
    for x in drawn:
        SRC.append(["footnote", x, "multiple choice, adapter minus control", MODEL, "accuracy difference, points", f"{100 * acc[x]['mc_vs_ref'][0]:+.1f}",
                    f"[{100 * acc[x]['mc_vs_ref'][1]:+.1f}, {100 * acc[x]['mc_vs_ref'][2]:+.1f}]", "279", f"tables.json: accuracy.{x}.mc_vs_ref", ""])  # fmt: skip
    for x, d in zip(("e17_L_split_w_s0_q38", "e17_L_char_w_s0_q38"), q38):
        SRC.append(["footnote", x, "multiple choice, adapter minus control", "Qwen3.8-27B", "accuracy difference, points", f"{100 * d:+.1f}", "", "279", f"tables.json: accuracy.{x}.mc_vs_ref", ""])  # fmt: skip
    note = (
        "Bits per byte = total negative log2-probability of a document's tokens divided by its bytes (4,096 bytes per document; no chat template; the first token is given). "
        "Marks: the space before an early word of each reply is emitted as its own token. Panel c: E3's mark adapters (re-weighted loss, also trained to answer live or replay), each against a "
        "no-mark control with the same data, steps and seed. None of the adapters drawn in a and b loses multiple-choice accuracy against its control (279 items). "
        f"Not drawn: {len(flagged)} adapters that fail the compliance check; Qwen3.8-27B (same ordering, about half the size in bits per byte, but its dense adapters lose "
        f"{-100 * max(q38):.1f} and {-100 * min(q38):.1f} points of multiple choice); in-format and own-tokenization scores. "
        "Sources: figures/w_capability_cost_sources.md; results/e17_bpb/SUMMARY.md."
    )  # fmt: skip
    fig.text(0.012, 0.092, textwrap.fill(note, 152, break_on_hyphens=False), fontsize=6.4, color=fs.MUTED, va="top", linespacing=1.25)  # fmt: skip
    save(fig)
    write_sources(flagged)


def save(fig):
    """Check the layout (no text outside the canvas, no overlapping texts), then save."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w, h = fig.get_size_inches() * fig.dpi
    boxes = []
    for t in fig.findobj(mtext.Text):
        if t.get_text().strip() and t.get_visible():
            bb = t.get_window_extent(r)
            if bb.width > 0 and bb.height > 0:
                boxes.append((t.get_text().replace("\n", " / ")[:40], bb))
    outside = [s for s, bb in boxes if bb.x0 < 0 or bb.x1 > w or bb.y0 < 0 or bb.y1 > h]
    if outside:
        print(f"  layout warning: text outside the canvas: {outside}")
    for i, (s1, b1) in enumerate(boxes):
        for s2, b2 in boxes[i + 1 :]:
            if b1.shrunk(0.96, 0.7).overlaps(b2.shrunk(0.96, 0.7)):
                print(f"  layout warning: {s1!r} overlaps {s2!r}")
    mpl_bbox = plt.rcParams["savefig.bbox"]
    plt.rcParams["savefig.bbox"] = "standard"  # keep the intended width
    print("wrote", fs.save(fig, NAME))
    plt.rcParams["savefig.bbox"] = mpl_bbox


def write_sources(flagged):
    head = (
        f"# Sources of every plotted value in `figures/{NAME}.png`\n\n"
        "Written by `experiments/e17_figure.py`; do not edit by hand. Every value is read from\n"
        "`results/e17_bpb/tables.json`, which `experiments/e17_report.py` computes from the per-model files\n"
        "`results/e17_bpb/bpb/<label>.jsonl` (one row per document: bits, bytes) and\n"
        "`results/e17_bpb/comply/<label>.jsonl` (one row per sampled reply). BPB differences are\n"
        "total bits over total bytes of the adapter minus those of its control on the same documents;\n"
        "intervals are 95%, bootstrap over documents (4,000 resamples). `n` = documents (or replies).\n"
        "\"text\" = held-out arXiv and Wikipedia documents pooled; \"code\" = held-out source files.\n\n"
        f"Adapters that fail the compliance check and are therefore not drawn in panels a and b: {', '.join(f'`{x}`' for x in flagged)}.\n"
        "Colours: aqua = sparse marks (the write-up's marker colour), yellow = every word split once, violet = one character per token,\n"
        "grey = controls / fine-tune alone. The three hues were run through the dataviz skill's `validate_palette.py` (light mode, surface\n"
        "#fcfcfb, all pairs): lightness band, chroma floor, colour-blind separation (worst pair 9.1, yellow against aqua under protanopia) and\n"
        "normal-vision separation pass; contrast against the surface is below 3:1 for aqua and yellow, which the method allows only with\n"
        "visible labels: every row is labelled in text and every value is printed, so no series is identified by colour alone.\n"
    )  # fmt: skip
    cols = ["panel", "row / point", "series", "model", "metric", "value", "95% CI", "n", "source", "note"]  # fmt: skip
    body = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    body += ["| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in r) + " |" for r in sorted(SRC, key=lambda r: r[0])]  # fmt: skip
    (fs.FIG / f"{NAME}_sources.md").write_text(head + "\n" + "\n".join(body) + "\n")


if __name__ == "__main__":
    main()
