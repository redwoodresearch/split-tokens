"""Q7 figure: if the model writes a quirk on purpose, can it tell that it is live?

Panel a: live-vs-replay balanced accuracy against the number of training conversations, end to
end on conversations the adapter sampled itself, with the controls and the best result on
natural quirks for contrast. Panel b: the write side (how often the mark is there). Panel c: at
1,000 training conversations, the same adapters re-run on self-hosted GPUs, both Qwen models,
and the controls.

Values come from the per-run summary json of results/e3_canary (Tinker) and
results/e8_replicate (self-hosted); each must be printed in the experiment's tables.md and equal
the point estimate recomputed from the per-conversation records (see w_q58_lib.py). No
inference, no API calls.

    uv run experiments/figs/w_q7.py
-> figures/w_q7_marker.png + .pdf, section Q7 of figures/w_q5-8_sources.md
"""

import matplotlib.pyplot as plt
import w_q58_lib as L
from w_q58_lib import Q36, Q38, Est, fs

NAME = "w_q7_marker"
# ---- analysis choices (which committed run stands for each point; not results) ------------------
SIZES = (10, 30, 100, 300, 1000, 3000)  # training conversations of the main series
MAIN = "arm1w_space_n{}"  # detached-space mark, re-weighted loss (E3's main configuration)
UNIFORM = "arm1_space_n1000"  # same data, uniform loss (footnote only)
NATURAL = "q36_mixc_from_canon800"  # best detector on natural quirks (Q5 / Q6)
ROWS = [  # panel c: (label, sub, model, E3 run on Tinker, E8 run self-hosted bf16, further seeds)
    (
        "mark",
        Q36,
        "arm1w_space_n1000",
        "lora_bfloat16",
        ("lora_bfloat16_seed1", "lora_bfloat16_seed2"),
    ),
    (
        "mark",
        Q38,
        "arm1w_space_n1000_Qwen3.8-27B",
        "lora27_bfloat16",
        ("lora27_bfloat16_seed1", "lora27_bfloat16_seed4", "lora27_bfloat16_seed5"),
    ),
    ("untrained", Q36, "arm1_space_base", "base_bfloat16", ()),
    ("untrained", Q38, "arm1_space_base_Qwen3.8-27B", "base27_bfloat16", ()),
    ("shuffled", Q36, "arm1w_space_n1000_shuffled", "shuffled_bfloat16", ()),
    ("nomark", Q36, "arm1w_space_n1000_canonical", "nocanary_bfloat16", ()),
]
ROW_TEXT = {
    "mark": ("Mark LoRA, {m}", ""),
    "untrained": ("Untrained model, {m}", ""),
    "shuffled": (
        "LoRA trained on shuffled labels",
        "writes the mark, was never told what it means",
    ),
    "nomark": ("LoRA trained without marks", "same conversations and questions, canonical ids"),
}
GREY, AQUA, ORANGE = fs.READER["untrained"], fs.READER["marker"], fs.READER["detector"]
X0 = 3.6  # log-axis position of the untrained model (0 training conversations)


def x_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(2.4, 4300)
    ax.set_xticks([X0, *SIZES], ["0", *(f"{n:,}" for n in SIZES)])
    ax.minorticks_off()
    ax.axvline(6.0, color=fs.GRID, lw=0.9)
    ax.set_xlabel("Training conversations")


def panel_a(ax, S) -> dict:
    main = {n: L.mark_bal("e3", MAIN.format(n)) for n in SIZES}
    ax.plot(SIZES, [e.v for e in main.values()], color=AQUA, zorder=2)
    for n, e in main.items():
        L.point(ax, n, e, AQUA, horizontal=False)
        note = f"run `{MAIN.format(n)}`, Tinker"
        S.add(
            "a", f"{n:,} training conversations", "mark LoRA", Q36, "balanced accuracy", e, 3, note
        )
    kw = {"fontsize": 7, "color": fs.INK, "textcoords": "offset points"}
    for n, off, ha in ((10, (7, -3), "left"), (100, (0, -11), "center"), (300, (2, 7), "center")):
        ax.annotate(main[n].txt(3), (n, main[n].v), xytext=off, ha=ha, va="center", **kw)
    controls = [
        (X0, "untrained", "arm1_space_base", "untrained model"),
        (870, "shuffled", "arm1w_space_n1000_shuffled", "LoRA trained on shuffled labels"),
        (1150, "nomark", "arm1w_space_n1000_canonical", "LoRA trained without marks"),
    ]
    for x, _, run, name in controls:
        e = L.mark_bal("e3", run)
        L.point(ax, x, e, GREY, horizontal=False)
        note = f"run `{run}`, Tinker" + ("" if x == X0 else "; 1,000 training conversations")
        S.add("a", "control", name, Q36, "balanced accuracy", e, 3, note)
    kw = {"fontsize": 7, "color": fs.MUTED, "va": "center"}
    ax.text(X0, 0.468, "untrained", ha="center", **kw)
    ax.text(1000, 0.468, "shuffled labels · no marks", ha="center", **kw)
    nat = L.e6_conv(NATURAL)["acc"]
    ref = Est(nat.v / 100, nat.lo / 100, nat.hi / 100, nat.n, nat.src, "as a proportion")
    ax.axhline(ref.v, color=ORANGE, lw=1.0, zorder=1)
    ax.text(7.2, ref.v - 0.028, f"best detector on natural quirks (Q5): {ref.v:.3f}", **kw)
    reader = "LoRA trained to detect replays from natural quirks (reference line)"
    S.add(
        "a", "reference", reader, Q36, "single-context accuracy / 100", ref, 3, f"run `{NATURAL}`"
    )
    fs.chance_line(ax, 0.5)
    ax.set_ylim(0.45, 1.02)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Balanced accuracy, live vs replay")
    x_axis(ax)
    return main


def panel_b(ax, S):
    series = [
        ("convs_divergent", "s", {}, "conversations that differ from replay", (0, 8)),
        ("turns_any_noncanonical", "o", L.HOLLOW, "replies with a non-canonical token", (0, -9)),
        ("write_rate_turns", "o", {}, "replies marked at the exact site", (0, -10)),
    ]
    tr = ax.transAxes
    kw = {"fontsize": 6.8, "color": fs.MUTED, "va": "center"}
    base = []
    for i, (key, marker, mk, name, off) in enumerate(series):
        es = [L.mark_rate(MAIN.format(n), key) for n in SIZES]
        hollow = {"hollow": True, "markersize": 4.6} if mk else {}
        ax.plot(SIZES, [e.v for e in es], color=AQUA, lw=1.0 if mk else 1.5, zorder=2)
        for n, e in zip(SIZES, es):
            L.point(ax, n, e, AQUA, horizontal=False, marker=marker, **hollow)
            S.add("b", f"{n:,} training conversations", "mark LoRA", Q36, f"% of {name}", e)
        e = es[SIZES.index(1000)]
        style = {"fontsize": 7, "color": fs.INK, "ha": "center", "va": "center"}
        ax.annotate(e.txt(), (1000, e.v), xytext=off, textcoords="offset points", **style)
        base.append(L.mark_rate("arm1_space_base", key))
        L.point(ax, X0, base[-1], GREY, horizontal=False, marker=marker, **hollow)
        S.add("b", "untrained model", "untrained model", Q36, f"% of {name}", base[-1])
        y = 0.44 - 0.1 * i
        style = {"marker": marker, "color": AQUA, "markersize": 5, "markeredgecolor": fs.SURFACE}
        style |= (mk | {"markeredgecolor": AQUA}) if mk else {}
        ax.plot([0.345], [y], transform=tr, ls="none", clip_on=False, **style)
        ax.text(0.375, y, name, transform=tr, **kw)
    lo, hi = min(e.v for e in base), max(e.v for e in base)
    ax.text(7.2, 5.5, f"untrained: {lo:.0f} to {hi:.1f}%", **kw)
    ax.set_ylim(-5, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Share (%)")
    x_axis(ax)


def panel_c(S) -> list[dict]:
    rows = [{"head": "LoRA that writes and reads its mark", "swatch": ("o", AQUA)}]
    for kind, model, tinker, hosted, seeds in ROWS:
        if kind == "untrained" and model == Q36:
            rows.append({"head": "Controls", "swatch": ("o", GREY)})
        light = model == Q38
        color = AQUA if kind == "mark" else GREY
        color = L.tint(color) if light else color
        label, sub = ROW_TEXT[kind]
        label = label.format(m=fs.MODEL_SHORT[model])
        t, h = L.mark_bal("e3", tinker), L.mark_bal("e8", hosted)
        marks = [
            {
                "e": h,
                "color": color,
                "marker": "D",
                "dy": 0.055,
                "col": 1,
                "digits": 3,
                "kw": {"markersize": 4.4},
            },
            {"e": t, "color": color, "marker": "o", "dy": -0.055, "col": 0, "digits": 3},
        ]
        extra = [L.mark_bal("e8", s) for s in seeds]
        for e in extra:
            kw = {"markersize": 2.6, "markeredgewidth": 0, "elinewidth": 0.6, "zorder": 2}
            marks.insert(0, {"e": e, "color": color, "marker": "D", "dy": 0.055, "kw": kw})
        rows.append({"label": label, "sub": sub, "marks": marks, "h": 0.30 if sub else 0.25})
        S.add("c", label, "Tinker (E3)", model, "balanced accuracy", t, 3, f"run `{tinker}`")
        note = f"run `rep_{hosted}`; same adapter merged into public weights, bf16"
        S.add("c", label, "self-hosted (E8)", model, "balanced accuracy", h, 3, note)
        for s, e in zip(seeds, extra):
            note = f"run `rep_{s}`; further sampling seed, small diamond in the figure"
            S.add("c", label, "self-hosted (E8)", model, "balanced accuracy", e, 3, note)
    return rows


def main():
    fs.apply()
    S = L.Sources("q7", f"Q7: `figures/{NAME}.png` (`experiments/figs/w_q7.py`)")
    rows = panel_c(S)
    ys, hc = L.layout(rows, 0.25, 0.21)
    W = fs.W2
    top, ha, gap, bottom = 1.22, 2.05, 1.22, 1.08
    H = top + ha + gap + hc + bottom
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([0.55 / W, (bottom + hc + gap) / H, 2.7 / W, ha / H])
    ax_b = fig.add_axes([4.22 / W, (bottom + hc + gap) / H, 2.85 / W, ha / H])
    cl, cw = 2.72, 2.9
    ax_c = fig.add_axes([cl / W, bottom / H, cw / W, hc / H])
    main_curve = panel_a(ax_a, S)
    panel_b(ax_b, S)
    label_x, num_x = -(cl - 0.09) / cw, [1 + 0.52 / cw, 1 + 1.12 / cw]
    kw = {"xlim": (0.45, 1.005), "xticks": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "chance": 0.5}
    L.dot_rows(
        ax_c, rows, ys, hc, label_x=label_x, num_x=num_x, heads=["Tinker", "self-\nhosted"], **kw
    )
    ax_c.set_xlabel("Balanced accuracy, live vs replay")

    e100, e300 = main_curve[100], main_curve[300]
    nat = L.e6_conv(NATURAL)["acc"].v / 100
    L.fig_title(
        fig,
        "A model trained to mark its own replies tells live from replay: "
        f"{e100.v:.2f} after 100 training\nconversations, {e300.v:.2f} after 300, against "
        f"{nat:.2f} at best when the quirks are natural",
        y=1 - 0.08 / H,
    )
    n_lo = min(e.n for e in main_curve.values())
    n_hi = max(e.n for e in main_curve.values())
    sub = (
        "Qwen3.6-35B-A3B LoRA that writes an invisible mark into the tokenization of every reply "
        "and answers \u201clive\u201d when the marks are intact. Held-out prompts, three-turn "
        f"conversations it sampled itself, {n_lo} to {n_hi} per point; 95% intervals."
    )
    L.fig_sub(fig, L.wrap(sub, 122), y=1 - 0.50 / H)
    L.panel_title(ax_a, "a. Read: is this context live or a replay?", dy=0.07, x=-0.18)
    L.panel_title(ax_b, "b. Write: how often the mark is there", dy=0.07, x=-0.13)
    tc = "c. At 1,000 training conversations: both models, self-hosted re-run, controls"
    L.panel_title(ax_c, tc, x=label_x, dy=0.48)
    ky = (bottom + hc + 0.36) / H
    keys = [
        ({"marker": "o", "color": AQUA}, "Tinker (the runs of panel a)"),
        (
            {"marker": "D", "color": AQUA, "markersize": 4.4},
            "same adapter on self-hosted GPUs, bf16",
        ),
        (
            {"marker": "D", "color": AQUA, "markersize": 2.6, "markeredgewidth": 0},
            "further sampling seeds",
        ),
        ({"marker": "o", "color": L.tint(AQUA)}, "lighter: Qwen3.8-27B"),
    ]
    L.key(fig, 0.014, ky, keys)
    uni = L.mark_bal("e3", UNIFORM)
    S.add(
        "footnote",
        "uniform loss, 1,000 conversations",
        "mark LoRA",
        Q36,
        "balanced accuracy",
        uni,
        3,
        f"run `{UNIFORM}`; text only",
    )
    L.printed("e3_canary/SUMMARY.md", "all sampling at temperature 1")
    recs = L.read_jsonl(f"e3_canary/{MAIN.format(1000)}_e2e.jsonl.gz")
    assert all(len(r["prompts"]) == 3 for r in recs)  # "three-turn conversations" in the subtitle
    note = (
        "The mark: the space before an early word of each reply is emitted as its own token, so "
        "the text is unchanged. A strict replay re-tokenizes the conversation and removes it. "
        "The loss on the mark tokens was re-weighted; with a uniform loss the same 1,000 "
        f"conversations gave {uni.v:.3f}. Intervals: bootstrap over conversations; Wilson for the "
        "two upper series of panel b. Panel c: adapters exported and merged into the public "
        "weights; small diamonds are further sampling seeds of the self-hosted run. "
        "Sources: figures/w_q5-8_sources.md."
    )
    fs.note(fig, L.wrap(note, 150), y=0.55 / H)
    path = L.save(fig, NAME)
    S.notes.append(
        "Balanced accuracy is a proportion (chance 0.5): mean of the share of live contexts "
        "called live and the share of strict replays called replay, at threshold 0 of "
        "log P(live) - log P(replay). The untrained model sits at 0 training conversations, drawn "
        "left of the axis break. Shuffled-label and no-mark controls were trained on 1,000 "
        "conversations and are drawn side by side at 1,000."
    )
    S.write()
    print(path)


if __name__ == "__main__":
    main()
