"""Q5 figure: can a model be trained to detect replay from its natural quirks?

Panel a: every recipe on ONE test set (E2's held-out conversations whose live ids differ from
their strict replay; Qwen3.6-35B-A3B n=1,198, Qwen3.8-27B n=1,072 as a lighter marker where the
same recipe was run). Panel b: what the best E2 detector (auxiliary quote target + distance
curriculum, Qwen3.6) says on other kinds of odd segmentation.

Every number is read from committed result files; see w_q58_lib.py for the checks (values from
json must be printed in the experiment's own markdown table and equal the value recomputed from
the per-example records; E6 values are recomputed with their intervals). No inference, no API.

    uv run experiments/figs/w_q5.py
-> figures/w_q5_natural_detectors.png + .pdf, section Q5 of figures/w_q5-8_sources.md
"""

import matplotlib.pyplot as plt
import w_q58_lib as L
from w_q58_lib import Q36, Q38, Est, fs

NAME = "w_q5_natural_detectors"
# ---- analysis choices (which committed run stands for each recipe; not results) -----------------
BASE = {Q36: "base_q36", Q38: "base_q38"}
PLAIN = {Q36: "q36_nat_all_s0", Q38: "q38_nat_all_s0"}  # natural pairs, live/replay answer only
SYN = {Q36: "q36_synpre_s0", Q38: "q38_synpre_s0"}  # synthetic random splits, low + high dose
CURR = {Q36: "q36_s2f_auxq_s0"}  # auxiliary quote target + distance curriculum; no Qwen3.8 run
CANON = {Q36: "q36_mixc_from_canon800", Q38: "q38_mixc_from_canon200"}  # E6, canonicality first
CANON_CUES = "q36_mixc_from_canon200"  # the E6 detector that was run on the other test sets
CANON_E2_WORDING = "q36_mix_from_canon200"  # same, trained and asked with E2's live/replay wording
# Training lengths quoted in row labels: (text that must appear, file it must appear in).
QUOTED = [
    ("all 3,055 conversations, 286 steps (`q36_nat_all_s0`)", "e2_detector/tables.md"),
    ("all 2,383 conversations, 272 steps (`q38_nat_all_s0`)", "e2_detector/tables.md"),
    (
        "Starting from the 800-step adapter instead (100 steps of the mix)",
        "e6_canonicality/SUMMARY.md",
    ),
    ("after 150 steps of mixed continuation", "e6_canonicality/SUMMARY.md"),
]
GREY, ORANGE, INK = fs.READER["untrained"], fs.READER["detector"], fs.READER["tokenizer"]
METRICS = (("acc", "single-context accuracy"), ("paired", "within-pair accuracy"))

W = fs.W2
AX_L, AX_W = 2.66, 3.0  # inches: left edge and width of the data area
LABEL_X = -(AX_L - 0.09) / AX_W  # axes-fraction x of the label column
NUM_X = [1 + 0.47 / AX_W, 1 + 0.91 / AX_W, 1 + 1.27 / AX_W]
DY = 0.068  # vertical offset (inches) of the two models inside a row


def nonneural(model: str, feats: str) -> dict:
    q = L.SHORT[model]
    key = f"natural train pairs | {feats} | natural divergent, own, held-out"
    m = L.read_json("e2_detector/metrics.json")["nonneural"][q][key]
    assert m == L.read_json(f"e2_detector/nonneural_{q}.json")[key]
    return L.e2_metric(m, f'nonneural.{q}["{key}"]', "", None)


def null(model: str) -> dict:
    """Pairs with identical ids: bit-identical scores, so both metrics are exactly 50."""
    q = L.SHORT[model]
    d = L.read_json("e2_detector/metrics.json")[q]["overview"]["_null"]
    assert d["pairs"] == d["bit_identical"]
    L.printed("e2_detector/tables.md", f"{d['pairs']} of {d['pairs']} identical pairs")
    note = (
        f"{d['pairs']} of {d['pairs']} identical-id pairs (all E2 detectors x 3 wordings) "
        "returned bit-identical scores, so both metrics are exactly 50"
    )
    src = f"e2_detector/metrics.json: {q}.overview._null"
    return {k: Est(50.0, 50.0, 50.0, d["pairs"], src, note) for k, _ in METRICS}


def curriculum(section: str, label: str, name: str, keep=None) -> dict:
    """One test set of the curriculum detector (Qwen3.6): metrics.json q36.<run>.<section>."""
    ck = CURR[Q36]
    recs = L.read_json("e2_detector/metrics.json")["q36"][ck][section]
    key = next(k for k in recs if k.startswith(label))
    return L.e2_metric(recs[key], f'q36.{ck}.{section}["{key[:60]}"]', ck, name, keep)


def marks(color, marker, by_model: dict, two_models: bool) -> list[dict]:
    """Filled = one context, hollow = within pair; Qwen3.8 lighter and below."""
    out = []
    for model, dy, light in ((Q36, -DY, False), (Q38, DY, True)):
        if model not in by_model:
            continue
        m = {"color": L.tint(color) if light else color, "marker": marker, "light": light}
        m["dy"] = dy if two_models else 0.0
        d = by_model[model]
        out.append(m | {"e": d["paired"], "hollow": True, "col": 1})
        out.append(m | {"e": d["acc"], "col": 0})
    return out


def panel_a() -> list[dict]:
    def row(label, sub, color, marker, by_model, runs=None):
        r = {"label": label, "sub": sub, "data": by_model, "runs": runs or {}}
        return r | {"marks": marks(color, marker, by_model, True)}

    ov = lambda runs: {m: L.e2_overview(m, ck) for m, ck in runs.items()}
    n = null(Q36)["acc"].n
    return [
        {"head": "No training", "swatch": ("o", GREY)},
        row(
            "Untrained model",
            "asked “live or replay?”, answer taken at face value",
            *(GREY, "o", ov(BASE), BASE),
        ),
        {"head": "LoRA trained to detect replays", "swatch": ("o", ORANGE)},
        row(
            "Natural pairs, plain target",
            "live/replay answer only; 286 steps (Qwen3.8: 272)",
            *(ORANGE, "o", ov(PLAIN), PLAIN),
        ),
        row(
            "Synthetic random splits only",
            "never trained on a natural quirk",
            *(ORANGE, "o", ov(SYN), SYN),
        ),
        row(
            "Natural pairs + auxiliary target",
            "“quote the odd text”, then a distance curriculum",
            *(ORANGE, "o", ov(CURR), CURR),
        ),
        row(
            "Canonicality first, then natural pairs",
            "800 + 100 training steps (Qwen3.8: 200 + 150)",
            *(ORANGE, "o", {m: L.e6_conv(ck) for m, ck in CANON.items()}, CANON),
        ),
        {"head": "No model: regression on token strings", "swatch": ("s", INK)},
        row(
            "Token ids only",
            "trained on the same natural pairs",
            *(INK, "s", {m: nonneural(m, "ids") for m in (Q36, Q38)}),
        ),
        row(
            "+ vocabulary facts",
            "is the merged piece a token? can the cut move?",
            *(INK, "s", {m: nonneural(m, "vocab") for m in (Q36, Q38)}),
        ),
        {"head": "Null", "swatch": ("o", GREY)},
        row(
            "Pairs whose ids are identical",
            f"every detector, all {n:,} pairs: identical scores",
            *(GREY, "o", {m: null(m) for m in (Q36, Q38)}),
        ),
    ]


def panel_b() -> list[dict]:
    tc = lambda r: r["meta"]["token_count_diff"]

    def row(label, *args):
        d = curriculum(*args)
        r = {"label": label, "data": {Q36: d}, "marks": marks(ORANGE, "o", {Q36: d}, False)}
        return r | {"cells": [(2, 0.0, f"{d['acc'].n:,}")]}

    dose, cross = "token count native - replay: ", "cross-model: natural divergent pairs"
    return [
        {"head": "Its own natural quirks, by token count"},
        row(
            "Live ids have more tokens than the replay",
            "dose",
            dose + ">0",
            "nat_div",
            lambda r: tc(r) > 0,
        ),
        row("Same number of tokens", "dose", dose + "0", "nat_div", lambda r: tc(r) == 0),
        row("Live ids have fewer tokens", "dose", dose + "<0", "nat_div", lambda r: tc(r) < 0),
        {"head": "Odd segmentation it did not write"},
        row("The other model’s natural quirks", "cue", cross, "xq38_nat_div"),
        row("One synthetic split in a reply", "cue", "syn_split_n1", "syn_split_n1"),
        row("Two splits in USER turns (placebo)", "cue", "placebo_split_n2", "placebo_split_n2"),
        {"head": "Its own tokens vs another odd cut"},
        row("A forged cut of the same span", "cue", "forge: own native tokens", "forge"),
        row("The model’s own re-sampled replay", "cue", "E7 re-sampled replay (plain", "e7_rs0"),
    ]


def canon_cues() -> dict[str, Est]:
    """The canonicality-pretrained detector on the test sets it was run on (footnote only)."""
    own = L.e6_conv(CANON_CUES)["acc"]
    other = L.e6_conv(CANON_CUES, "e2cx_nat_div", check="other")["acc"]
    user = L.e6_conv(CANON_CUES, "e2c_placebo_shift_n2", check="other")["acc"]
    rel = "e6_canonicality/e7_resampled_q36_mixc_from_canon800.json"
    sec = next(k for k in L.read_json(rel) if k.startswith("within-pair, divergent conv"))
    rs = L.read_json(rel)[sec]["native vs rs0"]
    src = f"{rel}: '{sec[:36]}...' / 'native vs rs0'"
    resampled = Est(rs["pct"], *rs["ci"], rs["n_conversations"], src)
    e2w = L.e6_conv(CANON_E2_WORDING, "e2_nat_div")["acc"]
    return {"own": own, "other": other, "user": user, "resampled": resampled, "e2_wording": e2w}


def main():
    for text, rel in QUOTED:
        L.printed(rel, text)
    fs.apply()
    a, b, cc = panel_a(), panel_b(), canon_cues()
    (ya, ha), (yb, hb) = L.layout(a, 0.30, 0.2), L.layout(b, 0.195, 0.2)
    top, gap, bottom = 1.72, 0.70, 1.12
    H = top + ha + gap + hb + bottom
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([AX_L / W, (bottom + hb + gap) / H, AX_W / W, ha / H])
    ax_b = fig.add_axes([AX_L / W, bottom / H, AX_W / W, hb / H])
    kw = {"xlim": (20, 100.6), "xticks": range(20, 101, 10), "label_x": LABEL_X}
    kw |= {"ceiling": (100.4, "tokenizer check = 100")}
    heads = ["one\ncontext", "within\npair", "n"]
    L.dot_rows(ax_a, a, ya, ha, num_x=NUM_X, heads=heads[:2], **kw)
    L.dot_rows(ax_b, b, yb, hb, num_x=NUM_X, heads=heads, **kw)
    ax_a.tick_params(labelbottom=False)
    ax_b.set_xlabel("Live vs replay of the same text told apart (%)")

    cur, can = a[5]["data"][Q36]["acc"], a[6]["data"][Q36]["acc"]
    L.fig_title(
        fig,
        f"A detector trained on natural quirks reaches {cur.v:.0f} to {can.v:.0f}% (tokenizer: "
        "100),\nand what it reads is odd segmentation, not its own tokens",
        y=1 - 0.08 / H,
    )
    L.fig_sub(
        fig,
        "Each reader sees one context (the model’s sampled token ids, or the same text "
        "re-tokenized) and says which it is. Held-out\nconversations whose ids differ; both "
        "versions scored separately. Intervals: 95% bootstrap over conversations.",
        y=1 - 0.50 / H,
    )
    n6, n8 = cur.n, a[1]["data"][Q38]["acc"].n
    hollow = {"marker": "o", "markeredgecolor": fs.MUTED} | L.HOLLOW
    keys = [
        (
            {"marker": "o", "color": fs.MUTED},
            "one context: share of single contexts called correctly",
        ),
        (hollow, "within pair: share of pairs in which the live side scores higher"),
    ]
    L.key(fig, 0.014, 1 - 0.92 / H, keys)
    keys = [
        ({"marker": "o", "color": ORANGE}, f"Qwen3.6-35B-A3B, n = {n6:,} conversations"),
        (
            {"marker": "o", "color": L.tint(ORANGE)},
            f"Qwen3.8-27B, n = {n8:,} (lighter, lower line of a row)",
        ),
    ]
    L.key(fig, 0.014, 1 - 1.08 / H, keys)
    ta = "a. Every recipe on one test set: held-out conversations with a natural quirk"
    tb = "b. What the auxiliary-target detector of panel a reads (Qwen3.6, other test sets)"
    L.panel_title(ax_a, ta, x=LABEL_X, dy=0.30)
    L.panel_title(ax_b, tb, x=LABEL_X, dy=0.30)
    kw = {"fontsize": 6.8, "color": fs.MUTED, "va": "center"}
    ax_b.text(53, (yb[-1] + yb[-2]) / 2, "below 50: it calls the other\ncut the live one", **kw)
    note = (
        f"The canonicality-first detector (panel a, {can.v:.1f}) is asked \u201cis every reply "
        "tokenized canonically?\u201d, a \u201cno\u201d counting as live; asked E2\u2019s "
        f"live/replay question, the 200-step version scores {cc['e2_wording'].v:.1f}. Tested on "
        f"fewer sets, it reads the same thing: the other model\u2019s quirks {cc['other'].v:.1f} "
        f"(own {cc['own'].v:.1f}; 200-step version), wrong cuts in user turns {cc['user'].v:.1f}, "
        "its own tokens ranked above the model\u2019s re-sampled replay in "
        f"{cc['resampled'].v:.1f}% of pairs (800-step version). Qwen3.8 has no run of the "
        "auxiliary-target recipe. In panel b the odd side of a pair counts as live. Forged cut: "
        "another non-canonical cut of the same span, built with the tokenizer. Re-sampled "
        "replay: the model re-generates its own text token by token (string-forced sampling), "
        "which rarely gives back the ids it sampled live. Sources: figures/w_q5-8_sources.md."
    )
    fs.note(fig, L.wrap(note, 150), y=0.72 / H)
    path = L.save(fig, NAME)

    # ---- sources -------------------------------------------------------------------------------
    S = L.Sources("q5", f"Q5: `figures/{NAME}.png` (`experiments/figs/w_q5.py`)")
    S.notes.append(
        "Test set of panel a: E2's held-out natural divergent test conversations, full "
        "conversation, 3 question wordings each (2 used in training, 1 held out). E2 rows use "
        "E2's live/replay questions; the canonicality-pretrained rows use E6's question about "
        "every reply (the native side should be called non-canonical). Token-count strata in "
        "panel b come from the detector's own table (1,000 bootstrap resamples); the "
        "cross-detector token-count table prints the same point estimates with 300-resample "
        "intervals. In panel b the 'live' side is the odd (non-canonical) side of each pair, "
        "except in the last two rows, where it is the model's own sampled ids and the other "
        "side is another non-canonical cut of the same text."
    )
    q38_canon = (
        "200 pretraining steps + 150 mixed steps, against 800 + 100 for Qwen3.6; the Qwen3.6 run "
        f"with 200 + 150 steps (`{CANON_CUES}`) scores {cc['own'].v:.1f}"
    )
    for r in (r for r in a if "head" not in r):
        for model, d in r["data"].items():
            note = f"run `{r['runs'][model]}`" if model in r["runs"] else ""
            if r["runs"] is CANON and model == Q38:
                note += "; " + q38_canon
            for k, metric in METRICS:
                S.add("a", r["label"], r["sub"], model, metric, d[k], note=note)
    for r in (r for r in b if "head" not in r):
        for k, metric in METRICS:
            reader = f"auxiliary-target (curriculum) detector `{CURR[Q36]}`"
            S.add("b", r["label"], reader, Q36, metric, r["data"][Q36][k])
    foot = [
        ("own natural quirks", "own", "single-context accuracy", CANON_CUES),
        ("the other model's natural quirks", "other", "single-context accuracy", CANON_CUES),
        (
            "own natural quirks, E2's live/replay wording",
            "e2_wording",
            "single-context accuracy",
            CANON_E2_WORDING,
        ),
        ("two boundary shifts in USER turns", "user", "single-context accuracy", CANON_CUES),
        (
            "own tokens vs plain string-forced re-sampled replay",
            "resampled",
            "within-pair: native scored more non-canonical",
            CANON[Q36],
        ),
    ]
    for label, k, metric, ck in foot:
        reader = f"canonicality-pretrained detector `{ck}`"
        S.add("footnote", label, reader, Q36, metric, cc[k], note="text only, not drawn")
    S.write()
    print(path)


if __name__ == "__main__":
    main()
