"""Q6 figure: what is the missing piece for detecting natural quirks?

Panel a: "is this string segmented the way the tokenizer would?", accuracy on held-out strings by
kind of wrong cut, for the untrained model, a LoRA trained on synthetic wrong cuts only and a
logistic regression that is given merge-table facts (no model). Panel b: the same LoRA on natural
quirks against training steps. Panel c: replay detection on E2's held-out conversations with and
without that knowledge.

LoRA and untrained-model values are recomputed from the per-example records under
results/e6_canonicality/eval/ and asserted against the printed tables; regression values are read
from baseline.json and asserted against the printed tables. No inference, no API calls.

    uv run experiments/figs/w_q6.py
-> figures/w_q6_canonicality.png + .pdf, section Q6 of figures/w_q5-8_sources.md
"""

import json

import matplotlib.pyplot as plt
import w_q58_lib as L
from w_q58_lib import Q36, Q38, Est, fs

NAME = "w_q6_canonicality"
# ---- analysis choices (which committed run stands for each series; not results) ----------------
BASE = {Q36: "base_q36", Q38: "base_q38"}
MAIN = {Q36: "q36_canon_main", Q38: "q38_canon_main"}  # LoRA on synthetic wrong cuts only
LAST = {Q36: 800, Q38: 400}  # last evaluated step of each main run
CURVE = {Q36: (100, 200, 400, 800), Q38: (100, 200, 400)}
SHUF = "q36_canon_shuf"  # shuffled-label control
REG = "synthetic (60k strings) | rank"  # logistic regression with merge-table features
REG_ROW = "logistic regression, + merge-table facts; trained on synthetic (60k strings)"
KINDS = [  # (key in the records, tick label, baseline.json column for Qwen3.6 / Qwen3.8)
    ("random", "random\nsplits", ("syn/random", None)),
    ("shift", "boundary shift,\nsame token count", ("syn/shift", None)),
    ("likely", "plausible cut\n(rule-made)", ("syn/likely", None)),
    ("mlikely", "model-likely\ncut", ("mlikely/q36", "mlikely/q38")),
    ("natural", "natural quirks\n(the model’s own)", ("natural/q36", "natural/q38")),
]
UNLOCK = [  # panel c: (run, tick label)
    ("q36_e2c_scratch", "pairs only,\nfrom scratch\n{steps} steps"),
    ("q36_canon_main@800", "canonicality\nonly, no pairs\n{steps} steps"),
    ("q36_mixc_from_canon800", "canonicality,\nthen mixed\n800 + {steps} steps"),
    ("q36_mixc_scratch350", "mixed from\nthe start\n{steps} steps"),
]
GREY, ORANGE, INK = fs.READER["untrained"], fs.READER["detector"], fs.READER["tokenizer"]
YLIM = (40, 104)


def ckpt(name: str) -> dict:
    """hparams of a checkpoint from the project's checkpoint log (steps, batch, init_from)."""
    recs = json.loads((L.ROOT / "checkpoints.json").read_text())
    r = next(r for r in recs if r.get("name") == name and r.get("experiment") == "e6_canonicality")
    return r["hparams"] | {"init_from": r["init_from"]}


def regression(col: str, metric: str = "acc", in_table: bool = True) -> Est:
    b = L.read_json("e6_canonicality/baseline.json")[f"{REG} | {col}"]
    e = L.est100(b[metric], b["n"])
    s = f"{e.v:.1f} [{e.lo:.1f}, {e.hi:.1f}]"
    e.src = f'e6_canonicality/baseline.json["{REG} | {col}"].{metric}'
    if in_table:
        title = "accuracy on single sequences" if metric == "acc" else "within-pair accuracy"
        row = L.table_row("e6_canonicality/SUMMARY.md", REG_ROW, f"### Canonicality: {title}")
        assert s in row, (col, metric, s)
        e.src += f"; printed as `{s}` in e6_canonicality/SUMMARY.md, table 'Canonicality: {title}'"
    else:
        e.note = "in baseline.json only (the printed table uses Qwen3.6's model-likely cuts)"
    return e


def annotate(ax, x, e: Est, dx, dy, **kw):
    kw = {"fontsize": 7, "color": fs.INK, "ha": "center", "va": "center"} | kw
    ax.annotate(e.txt(), (x, e.v), xytext=(dx, dy), textcoords="offset points", **kw)


def axes_style(ax, ylabel=None):
    ax.set_ylim(*YLIM)
    ax.set_yticks(range(40, 101, 10))
    if ylabel:
        ax.set_ylabel(ylabel)


def panel_a(ax, S):
    off = {"base": (-0.27, -0.18), "lora": (-0.05, 0.05), "reg": (0.18, 0.27)}
    for i, (kind, _, cols) in enumerate(KINDS):
        for j, model in enumerate((Q36, Q38)):
            light = model == Q38
            shade = lambda c, light=light: L.tint(c) if light else c
            e = L.e6_span(BASE[model], kind)
            L.point(ax, i + off["base"][j], e, shade(GREY), horizontal=False)
            S.add("a", kind, "untrained model", model, "single-sequence accuracy", e)
            if kind == "natural" and not light:
                annotate(ax, i + off["base"][j], e, -1, -9)
            run = f"{MAIN[model]}@{LAST[model]}"
            assert ckpt(run)["steps"] == LAST[model] and ckpt(run)["batch_pairs"] == 256
            e = L.e6_span(run, kind)
            L.point(ax, i + off["lora"][j], e, shade(ORANGE), horizontal=False)
            note = f"run `{run}`: {LAST[model]} steps of 512 sequences"
            reader = "LoRA trained on synthetic wrong cuts only"
            S.add("a", kind, reader, model, "single-sequence accuracy", e, note=note)
            if not light:
                annotate(ax, i + off["lora"][j], e, -4, -9, ha="right")
            if cols[j]:
                e = regression(cols[j], in_table=not (light and kind == "mlikely"))
                L.point(ax, i + off["reg"][j], e, shade(INK), horizontal=False, marker="s")
                which = model if cols[1] else "tokenizer only (same strings for both models)"
                reader = "logistic regression with merge-table facts (no model)"
                S.add("a", kind, reader, which, "single-sequence accuracy", e)
                if kind == "natural" and not light:
                    annotate(ax, i + off["reg"][j], e, 2, 10)
    axes_style(ax, "Accuracy on held-out strings (%)")
    ax.set_xlim(-0.55, 4.55)
    n = [L.e6_span(BASE[Q36], k).n for k, _, _ in KINDS]
    n8 = L.e6_span(BASE[Q38], "natural").n
    ticks = [f"{lab}\nn = {k:,}" for (_, lab, _), k in zip(KINDS, n)]
    ticks[-1] += f" (Qwen3.8: {n8:,})"
    ax.set_xticks(range(len(KINDS)), ticks)
    ax.axvline(3.52, color=fs.GRID, lw=0.9)
    kw = {"fontsize": 7, "color": fs.MUTED, "va": "bottom", "ha": "center"}
    ax.text(1.5, 41, "synthetic wrong cuts of strings never seen in training", **kw)
    ax.text(4.0, 41, "never trained on", **kw)
    fs.chance_line(ax, 50)
    fs.ceiling_line(ax, 100)


def panel_b(ax, S):
    xs = {s: i for i, s in enumerate(CURVE[Q36])}
    x_reg = len(xs) + 0.15
    series = [
        (Q36, "paired", {"color": ORANGE, "lw": 1.0}, {"hollow": True, "markersize": 4.6}),
        (Q36, "acc", {"color": ORANGE, "lw": 1.6}, {}),
    ]
    ends = {}
    for model, metric, line, mk in series:
        es = [L.e6_span(f"{MAIN[model]}@{s}", "natural", metric) for s in CURVE[model]]
        x = [xs[s] for s in CURVE[model]]
        ax.plot(x, [e.v for e in es], zorder=2, **line)
        for xi, s, e in zip(x, CURVE[model], es):
            L.point(ax, xi, e, line["color"], horizontal=False, **mk)
            name = "within-pair accuracy" if metric == "paired" else "single-sequence accuracy"
            reader = "LoRA trained on synthetic wrong cuts only"
            S.add("b", f"natural quirks, step {s}", reader, model, name, e)
        ends[model, metric] = (x[-1], es[-1])
    for metric, hollow in (("acc", False), ("paired", True)):
        e = regression("natural/q36", metric)
        ax.plot([-0.62, x_reg], [e.v, e.v], color=fs.NEUTRAL, lw=0.7, zorder=1)
        kw = {"hollow": True, "markersize": 4.6} if hollow else {}
        L.point(ax, x_reg, e, INK, horizontal=False, marker="s", **kw)
        name = "within-pair accuracy" if hollow else "single-sequence accuracy"
        reader = "logistic regression with merge-table facts (no model)"
        S.add("b", "natural quirks, reference level", reader, Q36, name, e)
    h = ckpt(SHUF)
    assert h["shuffle_labels"] and h["steps"] == 200 and h["batch_pairs"] == 64
    for metric, hollow in (("paired", True), ("acc", False)):
        e = L.e6_span(SHUF, "natural", metric)
        kw = {"hollow": True, "markersize": 4.6} if hollow else {}
        L.point(ax, xs[200], e, GREY, horizontal=False, **kw)
        name = "within-pair accuracy" if hollow else "single-sequence accuracy"
        note = f"run `{SHUF}`: 200 steps of 128 sequences, drawn at 200 steps"
        S.add("b", "natural quirks, shuffled-label control", "LoRA", Q36, name, e, note=note)
    kw = {"fontsize": 7, "color": fs.MUTED, "va": "center"}
    ax.text(xs[200] + 0.12, 46.3, "LoRA trained on shuffled labels", **kw)
    (x, e), (xp, ep) = ends[Q36, "acc"], ends[Q36, "paired"]
    annotate(ax, x, e, 0, -10)
    annotate(ax, xp, ep, 0, 9)
    annotate(ax, 0, L.e6_span(f"{MAIN[Q36]}@100", "natural"), -6, 3, ha="right")
    annotate(ax, 0, L.e6_span(f"{MAIN[Q36]}@100", "natural", "paired"), -6, 2, ha="right")
    ax.text(0.3, 76.8, "within pair", ha="left", **kw)
    ax.text(1.0, 61.3, "one sequence", ha="left", **kw)
    q38 = [L.e6_span(f"{MAIN[Q38]}@{s}", "natural") for s in CURVE[Q38]]
    for s, e in zip(CURVE[Q38], q38):
        reader = "LoRA trained on synthetic wrong cuts only"
        note = "text only (footnote), not drawn"
        S.add(
            "b", f"natural quirks, step {s}", reader, Q38, "single-sequence accuracy", e, note=note
        )
    axes_style(ax, "Accuracy on natural quirks (%)")
    ax.set_xlim(-0.62, x_reg + 0.45)
    ax.set_xticks([*xs.values(), x_reg], [*map(str, xs), "regression,\nno model"])
    ax.set_xlabel("Training steps of 512 synthetic sequences", x=0.4)
    fs.chance_line(ax, 50, label=None)
    fs.ceiling_line(ax, 100, label=None)
    return q38


def panel_c(ax, S):
    ticks, out = [], {}
    for i, (run, label) in enumerate(UNLOCK):
        d = L.e6_conv(run)
        L.point(ax, i + 0.1, d["paired"], ORANGE, horizontal=False, hollow=True, markersize=4.6)
        L.point(ax, i - 0.1, d["acc"], ORANGE, horizontal=False)
        annotate(ax, i - 0.1, d["acc"], 0, -10)
        annotate(ax, i + 0.1, d["paired"], 0, 9)
        h = ckpt(run)
        ticks.append(label.format(steps=h["steps"]))
        note = f"run `{run}`, {h['steps']} steps, init_from {h['init_from']}; canonicality wording"
        for k, metric in (("acc", "single-context accuracy"), ("paired", "within-pair accuracy")):
            S.add(
                "c", label.split("\n{")[0].replace("\n", " "), "LoRA", Q36, metric, d[k], note=note
            )
        out[run] = d
    assert ckpt(UNLOCK[2][0])["init_from"] == UNLOCK[1][0]
    ax.set_xlim(-0.5, len(UNLOCK) - 0.5)
    ax.set_xticks(range(len(UNLOCK)), ticks, fontsize=6.9)
    axes_style(ax)
    ax.tick_params(labelleft=False)
    fs.chance_line(ax, 50)
    fs.ceiling_line(ax, 100)
    return out


def main():
    fs.apply()
    S = L.Sources("q6", f"Q6: `figures/{NAME}.png` (`experiments/figs/w_q6.py`)")
    W, H = fs.W2, 7.3
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([0.52 / W, 4.0 / H, 5.72 / W, 1.85 / H])
    ax_b = fig.add_axes([0.52 / W, 1.24 / H, 2.4 / W, 1.85 / H])
    ax_c = fig.add_axes([3.14 / W, 1.24 / H, 3.1 / W, 1.85 / H])
    panel_a(ax_a, S)
    q38 = panel_b(ax_b, S)
    unlock = panel_c(ax_c, S)

    nat = L.e6_span(f"{MAIN[Q36]}@{LAST[Q36]}", "natural")
    conv = unlock["q36_mixc_from_canon800"]["acc"]
    L.fig_title(
        fig,
        "Knowing the tokenizer\u2019s own cut is the missing piece: taught on synthetic strings,\n"
        f"a LoRA gets natural quirks {nat.v:.0f}% right (still rising) and detects replays at "
        f"{conv.v:.1f}%",
        y=1 - 0.08 / H,
    )
    sub = (
        "Question asked: \u201cis this string segmented the way the tokenizer would segment it?"
        "\u201d Held-out strings, each shown in its canonical cut and in a wrong cut. Intervals: "
        "95% bootstrap over strings (a, b) or conversations (c)."
    )
    L.fig_sub(fig, L.wrap(sub, 118), y=1 - 0.50 / H)
    y1, y2 = 1 - 0.92 / H, 1 - 1.08 / H
    hollow = {"marker": "o", "markeredgecolor": fs.MUTED} | L.HOLLOW
    keys = [
        ({"marker": "o", "color": GREY}, "untrained model"),
        ({"marker": "o", "color": ORANGE}, "LoRA trained on synthetic wrong cuts only"),
        ({"marker": "s", "color": INK}, "logistic regression given the merge table (no model)"),
    ]
    L.key(fig, 0.014, y1, keys)
    keys = [
        ({"marker": "o", "color": ORANGE}, f"Qwen3.6-35B-A3B ({LAST[Q36]} steps)"),
        ({"marker": "o", "color": L.tint(ORANGE)}, f"Qwen3.8-27B ({LAST[Q38]} steps)"),
        ({"marker": "o", "color": fs.MUTED}, "one sequence or context"),
        (hollow, "within pair"),
    ]
    L.key(fig, 0.014, y2, keys)
    L.panel_title(ax_a, "a. Canonicality by kind of wrong cut", dy=0.07, x=-0.075)
    L.panel_title(ax_b, "b. On natural quirks it is still rising", dy=0.07, x=-0.18)
    L.panel_title(ax_c, "c. The unlock: replay detection, whole conversations", dy=0.07, x=0.0)
    steps8, vals8 = ", ".join(map(str, CURVE[Q38])), ", ".join(e.txt() for e in q38)
    note = (
        f"Panel b, Qwen3.8 at {steps8} steps: {vals8} (one sequence). Panel c: Qwen3.6, "
        f"{conv.n:,} held-out conversations with a natural quirk (the test set of the Q5 figure), "
        "asked whether every reply is tokenized canonically; a “no” counts as live. "
        "Pairs = live and replayed versions of training conversations; mixed = half isolated "
        "strings, half pairs. Regression: logistic regression on token and merge-table features, "
        "trained on 60,000 synthetic strings; for synthetic cuts it is the same for both models. "
        "Sources: figures/w_q5-8_sources.md."
    )
    fs.note(fig, L.wrap(note, 150), y=0.56 / H)
    path = L.save(fig, NAME)
    S.notes.append(
        "Panels a and b: isolated strings, each asked in a user turn and in the model's own turn "
        "and with a held-out wording; single-sequence accuracy counts canonical and wrong-cut "
        "sequences equally. Natural quirks = spans the model itself wrote with a non-canonical "
        "cut in E2's test conversations (never in training). Panel c: whole conversations, the "
        "canonicality question asked about every reply; the same quantity as the "
        "'Canonicality first' row of the Q5 figure."
    )
    S.write()
    print(path)


if __name__ == "__main__":
    main()
