"""Blog figure G: what watermark training does to the text of the replies.

Bars from zero, one row per model family, two panels that share the rows:
(a) Judged garbled: share of replies a judge model (Qwen3.8-27B) calls garbled;
(b) Doubled space: share of replies with a doubled space inside a line of prose.
Rows: the no-watermark control (grey), the four watermark-trained models (their colours; 1,000
training conversations), then, under an italic heading, the three word-breaking watermarks that
were tried first and are not used (pale tints of their counterparts' colours). A bar is the mean
over the training seeds; the black line runs from the lowest to the highest seed (for the control:
over its three fine-tunes). Every model wrote 100 conversations of 48 exchanges at temperature
1.0 on the same prompts (4,800 replies).

Numbers: the reported models and their controls from results/e22_final/text.json
(experiments/e22_text.py; 2,400 judged replies per model); the word-breaking watermarks from
results/e20_watermarks/gate.json (experiments/e20_gate.py; the same replies-per-model, 600 of them
judged, against controls without the later training steps). A watermark with fewer than three
seeds measured makes the figure a draft (see blog_wm_common). Writes the figure's section of
figures/blog/captions_g.md. No inference.

    uv run experiments/figs/blog_figG.py   ->  figures/blog/figG_text_fidelity.{png,svg,pdf}
"""

import json

import blog_wm_common as W
import numpy as np
from blog_wm_common import bs

NAME = "figG_text_fidelity"
N_TRAIN = 1000
OLD = {"subjverb": "subjverb_af", "third": "third_sp", "tsplit": "tword_af"}  # rule -> counterpart
HEAD = "Word-breaking watermarks (not used)"
CONTROL = "No watermark"
PANELS = [("a", "Judged garbled", "garbled"), ("b", "Doubled space", "double_space")]
KEYS = [k for *_, k in PANELS]


def entry(values, **more):
    v = [float(x) for x in values]
    return {"mean": float(np.mean(v)), "lo": min(v), "hi": max(v), "seeds": v} | more


def reported():
    """({scheme: {measure: entry, "labels", "net": {measure: (diff, lo, hi)}, "judged", "replies",
    "judge600"}}, control row) from results/e22_final/text.json."""
    T = W.e20(".", "text.json")
    if not T:
        return {}, None
    out, ctl_labels = {}, None
    for s in W.SCHEMES:
        ms = sorted((m for m in T["models"].values() if m["scheme"] == s and m["n"] == N_TRAIN), key=lambda m: m["seed"])  # fmt: skip
        cell = next((c for c in T["cells"] if c["scheme"] == s and c["n"] == N_TRAIN), None)
        if not ms or not cell:
            continue
        if len(ms) < 3:
            W.partial(f"{W.NAME[s]}: text measures of {len(ms)} of 3 training seeds")
        assert [m["label"] for m in ms] == cell["models"] and len(
            {tuple(m["controls"]) for m in ms}
        ) == 1
        ctl_labels = ms[0]["controls"]
        out[s] = {k: entry(m[k]["model"] for m in ms) for k in KEYS}
        for k in KEYS:  # the cell's own summary must be what is drawn
            assert abs(out[s][k]["mean"] - cell[k]["model"][0]) < 1e-9
            assert (
                abs(cell[k]["control"] - np.mean([T["null"][c][k]["model"] for c in ctl_labels]))
                < 1e-9
            )
        out[s] |= {
            "labels": [m["label"] for m in ms],
            "net": {k: tuple(cell[k]["net"]) for k in KEYS},
            "judged": sorted({m["garbled"]["judged"] for m in ms}),
            "replies": sorted({m["replies"] for m in ms}),
            "long": cell.get("garbled_long"),  # on replies of 20+ tokens: the measure of fig09b
            "judge600": entry(m["judge_600"]["garbled"]["model"] for m in ms)
            if all("judge_600" in m for m in ms)
            else None,
        }
    if not out:
        return {}, None
    ctl = {k: entry(T["null"][c][k]["model"] for c in ctl_labels) for k in KEYS}
    ctl |= {
        "labels": ctl_labels,
        "judged": sorted({T["null"][c]["garbled"]["judged"] for c in ctl_labels}),
        "judge": T["judge"],
    }
    return out, ctl


def word_breaking():
    """{rule: {measure: entry, "labels", "judged", "control": {measure: value}}} of the earlier
    word-breaking models (1,000 training conversations) from the E20 text gate."""
    G = json.loads((W.RES / "e20_watermarks" / "gate.json").read_text())["models"]
    out = {}
    for s in OLD:
        ms = sorted((m for m in G.values() if m["scheme"] == s and m["n"] == N_TRAIN and m["stage"] == "1"), key=lambda m: m["seed"])  # fmt: skip
        assert len(ms) == 3, (s, [m["label"] for m in ms])
        g = [m["judge"]["judge_garbled"] for m in ms]
        d = [m["text"]["double_space"] for m in ms]
        out[s] = {
            "garbled": entry(x["model"] for x in g),
            "double_space": entry(x["model"] for x in d),
            "labels": [m["label"] for m in ms],
            "judged": sorted({x["n"] for x in g}),
            "replies": sorted({m["text"]["replies"] for m in ms}),
            "control": {
                "garbled": float(np.mean([x["control"] for x in g])),
                "double_space": float(np.mean([x["control"] for x in d])),
            },
        }
    return out


def rows(axes, top, bottom, gap=0.55, head=0.8, pad=0.65):
    """Row positions of the two groups, the second under a plain italic heading."""
    ticks, labels = [float(i) for i in range(len(top))], list(top)
    y = len(top) - 1 + gap + head
    ticks.append(y)
    labels.append(HEAD)
    for lab in bottom:
        y += 1.0 if lab != bottom[0] else head
        ticks.append(y)
        labels.append(lab)
    for ax in axes:
        bs.categorical(ax, "y", ticks, labels)
        ax.set_ylim(ticks[-1] + pad, -pad)
    axes[0].get_yticklabels()[len(top)].set_fontstyle("italic")
    return ticks[: len(top)], ticks[len(top) + 1 :]


def main():
    data, ctl = reported()
    old = word_breaking()
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.9, ncols=2, sharey=True, width_ratios=[1.2, 1])
    y_top, y_old = rows(axes, [CONTROL, *[W.NAME[s] for s in data]], [W.OLD_NAME[s] for s in old])
    bars = [(ctl, bs.UNTRAINED), *[(data[s], W.COLOR[s]) for s in data]] if ctl else []
    for ax, (letter, name, key) in zip(axes, PANELS, strict=True):
        for y, (d, color) in zip([*y_top, *y_old], [*bars, *[(old[s], bs.tint(W.COLOR[OLD[s]], 0.55)) for s in old]], strict=True):  # fmt: skip
            e = d[key]
            ax.barh(y, e["mean"], height=0.62, color=color, zorder=2.5)
            if e["hi"] - e["lo"] > 1e-9:
                ax.errorbar(e["mean"], y, xerr=[[e["mean"] - e["lo"]], [e["hi"] - e["mean"]]], color=bs.INK, lw=0.8, capsize=2, capthick=0.8, zorder=3)  # fmt: skip
        ax.set_xlabel("Replies (%)")
        bs.panel(ax, letter, name)
    axes[0].set_xlim(0, 64)
    axes[0].set_xticks(range(0, 61, 20))
    top_b = max([e["double_space"]["hi"] for e in [*data.values(), *old.values()]] + [1.0])
    axes[1].set_xlim(0, 0.5 * np.ceil(top_b / 0.5) * 1.06)
    axes[1].set_xticks(np.arange(0, 0.5 * np.ceil(top_b / 0.5) + 1e-9, 0.5))
    for ax in axes:
        bs.grid(ax, "x")
    bs.title(fig, "Text fidelity of watermark-trained models")
    final = W.complete(data, set())
    W.save(fig, NAME, final)
    if data:
        W.caption("captions_g.md", NAME, caption_md(data, ctl, old), final)


COLS = ["row", "seeds", "(a) judged garbled, % (mean)", "per seed", "minus control, points [95% interval]", "(b) doubled space, % (mean)", "per seed", "minus control, points [95% interval]", "replies judged per model", "judged garbled on E20's 600 replies, %"]  # fmt: skip


def caption_md(data, ctl, old) -> str:
    """The figure's section of captions_g.md, every number taken from what is drawn."""
    low = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    each = lambda key, d=2: "; ".join(f"{low(s)} {e[key]['mean']:.{d}f}%" for s, e in data.items())
    g = [e["garbled"]["mean"] for e in data.values()]
    ds = [e["double_space"]["mean"] for e in data.values()]
    og = {s: e["garbled"]["mean"] for s, e in old.items()}
    ods = [e["double_space"]["mean"] for e in old.values()]
    net = lambda e, key: (
        f"{e['net'][key][0]:+.2f} [{e['net'][key][1]:+.2f}, {e['net'][key][2]:+.2f}]"
    )
    seeds = lambda e, d=2: " / ".join(f"{x:.{d}f}" for x in e["seeds"])
    title = "Text fidelity of watermark-trained models"
    legend = (
        f"none. Rows: {CONTROL} (grey); "
        + "; ".join(W.NAME[s] for s in data)
        + f' (the watermarks\' colours); under the italic heading "{HEAD}": '
        + "; ".join(W.OLD_NAME[s] for s in old)
        + " (pale tints). The black line on a bar runs from the lowest to the highest training seed."
    )
    design = [
        f"Key point: a model trained to write a lone space token writes text that a judge calls garbled about as often as a model trained without a watermark ({W.span(g)}% against {ctl['garbled']['mean']:.1f}%), at the price of a visible doubled space in {W.span(ds)}% of replies; watermarks that break words garble the text.",
        "Chart: bars from zero, the control as a bar too; two panels that share the rows, one per measure, each on its own scale.",
        "The word-breaking watermarks are a separate group under a heading, in pale tints of the colours of the placements that replaced them.",
        "Beauty: the four colours of every training figure, grey for the control, one black line for the seed range.",
        'Text: row names, one italic heading, two panel names, "Replies (%)".',
    ]
    caption = (
        "What watermark training does to the text. Watermark-trained copies of Qwen3.6-35B (1,000 training conversations, three seeds) and "
        f"a control trained the same way without a watermark each wrote {ctl_replies(data):,} replies (100 conversations of 96 messages, "
        "temperature 1.0, the same prompts). **(a)** Share of replies a judge model calls garbled. **(b)** Share of replies with a doubled "
        "space inside a line of prose. Bars are means over seeds; the black line runs from the lowest to the highest seed. The four "
        f"lone-space watermarks were judged garbled in {W.span(g)}% of replies against {ctl['garbled']['mean']:.1f}% for the control, and left "
        f"a doubled space in {W.span(ds)}% of replies against {ctl['double_space']['mean']:.2f}%. Lower group: the three word-breaking "
        f"watermarks tried first, judged garbled in {og['third']:.0f}% (third word split), {og['subjverb']:.0f}% (subject and verb split) and "
        f"{og['tsplit']:.0f}% (every “t” alone) of replies, which is why they are not used."
    )
    cut = "nothing; new figure (E22, 1 Dec 2026). Not drawn and in the tables: the difference to the control with its interval, the judge on a like-for-like 600 replies, and the other text measures (`e22_final/TEXT.md`)."  # fmt: skip
    rows = [[CONTROL, len(ctl["labels"]), f"{ctl['garbled']['mean']:.2f}", seeds(ctl["garbled"]), "", f"{ctl['double_space']['mean']:.3f}", seeds(ctl["double_space"], 3), "", " / ".join(map(str, ctl["judged"])), ""]]  # fmt: skip
    for s, e in data.items():
        rows.append([W.NAME[s], len(e["labels"]), f"{e['garbled']['mean']:.2f}", seeds(e["garbled"]), net(e, "garbled"), f"{e['double_space']['mean']:.3f}", seeds(e["double_space"], 3), net(e, "double_space"), " / ".join(map(str, e["judged"])), f"{e['judge600']['mean']:.2f}" if e["judge600"] else ""])  # fmt: skip
    for s, e in old.items():
        c = e["control"]
        rows.append([W.OLD_NAME[s] + " (not used)", len(e["labels"]), f"{e['garbled']['mean']:.2f}", seeds(e["garbled"]), f"{e['garbled']['mean'] - c['garbled']:+.2f} (its own control {c['garbled']:.2f})", f"{e['double_space']['mean']:.3f}", seeds(e["double_space"], 3), f"{e['double_space']['mean'] - c['double_space']:+.3f} (its own control {c['double_space']:.3f})", " / ".join(map(str, e["judged"])), f"{e['garbled']['mean']:.2f}"])  # fmt: skip
    values = (
        f"`{W.SRC}/text.json` (`experiments/e22_text.py`; tables in `{W.SRC}/TEXT.md`): `models[<label>].garbled.model`, "
        "`.double_space.model` per seed, `cells[...]` for the mean and the difference to the control (`net`: mean over seeds minus the "
        "control, 95% bootstrap interval over conversations, model and control paired by conversation); the control row is "
        f"`null[<control>]` of the three no-watermark fine-tunes ({', '.join(f'`{x}`' for x in ctl['labels'])}). Judge: {ctl['judge']}, "
        "on 24 of the 48 replies of each conversation. The word-breaking rows: `e20_watermarks/gate.json` (`experiments/e20_gate.py`), "
        "`models[<label>].judge.judge_garbled.model` (600 judged replies per model) and `.text.double_space.model` (4,800 replies); those "
        "models and their controls are the earlier ones, before the later training steps. Models: "
        + "; ".join(
            f"{W.NAME[s]} " + ", ".join(f"`{x}`" for x in e["labels"]) for s, e in data.items()
        )
        + "; "
        + "; ".join(
            f"{W.OLD_NAME[s]} " + ", ".join(f"`{x}`" for x in e["labels"]) for s, e in old.items()
        )
        + ".\n\n"
        f"Headline numbers. Judged garbled: {each('garbled')}; control {ctl['garbled']['mean']:.2f}%. Doubled space: {each('double_space')}; "
        f"control {ctl['double_space']['mean']:.2f}%. Word-breaking watermarks, judged garbled: "
        + "; ".join(
            f"{W.OLD_NAME[s][0].lower() + W.OLD_NAME[s][1:]} {v:.1f}%" for s, v in og.items()
        )
        + f"; doubled space {W.span(ods, 2)}%.\n\n"
        + W.table(COLS, rows)
        + long_md(data, ctl)
        + "\n\nA doubled space is two or more spaces between two visible characters, counted after fenced and inline code, indented lines and "
        "the markers that open a list item or a quote are removed (`experiments/e20_gate.py`, `prose` and `DOUBLE`). The word-breaking "
        f"models double spaces as rarely as their own control ({W.span(ods, 2)}% against {old[next(iter(old))]['control']['double_space']:.2f}%)."
    )
    return W.section(
        NAME, "experiments/figs/blog_figG.py", "W2", title, legend, design, caption, cut, values
    )


def long_md(data, ctl) -> str:
    """One paragraph: the garbled rate on replies of 20 or more tokens, which fig09b draws."""
    if not all(e.get("long") for e in data.values()):
        return ""
    long_ctl = {round(e["long"]["control"], 6) for e in data.values()}
    assert len(long_ctl) == 1, long_ctl
    long_ctl = long_ctl.pop()
    each = "; ".join(f"{W.NAME[s][0].lower() + W.NAME[s][1:]} {e['long']['model'][0]:.2f}%" for s, e in data.items())  # fmt: skip
    shift = [e["long"]["model"][0] - e["garbled"]["mean"] for e in data.values()]
    ctl_shift = long_ctl - ctl["garbled"]["mean"]
    return (
        "\n\nNot drawn: judged garbled among replies of 20 or more tokens only, the measure `fig09b_training_size` draws by training size "
        f"(`cells[...].garbled_long`): {each}; control {long_ctl:.2f}%. At this training size that is {W.span(shift, 2)} points above the "
        f"all-replies rates drawn here ({ctl_shift:.2f} for the control), so no difference to the control moves by more than "
        f"{max(abs(x - ctl_shift) for x in shift):.2f} points."
    )


def ctl_replies(data) -> int:
    n = {x for e in data.values() for x in e["replies"]}
    assert len(n) == 1, n
    return n.pop()


if __name__ == "__main__":
    main()
