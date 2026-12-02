"""Blog fig09b: four token watermarks by training size (short conversations).

One line per watermark (colour), x = training conversations (10 to 3,000, log), watermark-trained
LoRAs of Qwen3.6-35B-A3B, three training seeds per size, each writing 48-exchange conversations
at temperature 1.0 and asked "live or replay?" after the first 3 exchanges (6 messages, the
length the models were trained on). (a) share of the three replies before the question that
carry the watermark (the rule written at one or more of its sites), (b) live-vs-replay balanced
accuracy, (c) the reported models only: share of replies of 20 or more tokens that a judge model
calls garbled, with the no-watermark control of the same training size in grey (small training
sets damage the text). A point is the mean over the three seeds, the band runs from the lowest
to the highest seed. Longer conversations are fig09_mark (experiments/figs/blog_fig09.py); every
other length, the share of sites written and the looser any-non-canonical share are in the
Values tables.

Numbers: <results>/scaling/stats.json (results/e22_final for the reported models, see
blog_wm_common), one block per watermark with the structure of results/e19_scaling/stats.json;
panel (c) from results/e22_final/text.json, `cells[...].garbled_long` (experiments/e22_text.py).
The script draws the sizes that are there (a size with fewer than three seeds, or a missing
size, makes the figure a draft) and writes the figure's section of figures/blog/captions_b.md.

    uv run experiments/figs/blog_fig09b.py   -> figures/blog/fig09b_training_size.{png,svg,pdf}
"""

import blog_wm_common as W
import numpy as np
from blog_wm_common import KS, SIZES, bs
from matplotlib.ticker import FixedLocator, NullLocator

NAME = "fig09b_training_size"
BIN = {3: "1-3", 6: "1-6", 12: "1-12", 24: "1-24", 48: "all"}  # the replies before the question
K = 3  # exchanges before the question in the drawn panels (6 messages)
GARBLED = "garbled_long"  # text.json: judged garbled among replies of 20 or more tokens
CONTROL = "No watermark"


def entry(per_seed):
    """(mean, lowest seed, highest seed, per-seed values)."""
    v = [float(x) for x in per_seed]
    return float(np.mean(v)), min(v), max(v), v


def block(scheme):
    """{"read": {(n, k): entry}, "write": {(n, k): entry}, "site": ..., "tokens": {k: mean},
    "sizes": [sizes drawn], "arms": {n: arms}} from the scheme's block of the scaling statistics.
    The earlier models: None until all 18 are in it. The reported models: the sizes that have a
    seed (fewer than three seeds, or a missing size: the figure is a draft)."""
    S = W.scaling(scheme)
    if not S:
        return None
    SD, C = S.get("seeds", {}), S["cells"]
    arms = {n: SD.get("by_size", {}).get(f"{n}|{K}|acc", {}).get("arms", []) for n in SIZES}
    ok = lambda n: bool(arms[n]) and all(SD["by_size"].get(f"{n}|{k}|acc", {}).get("arms") == arms[n] for k in KS)  # fmt: skip
    sizes = [n for n in SIZES if ok(n)]
    full = len(sizes) == len(SIZES) and all(len(arms[n]) == 3 for n in SIZES)
    if not sizes or (not full and not W.FINAL):
        return None
    if not full:
        W.partial(f"{W.NAME[scheme]}: seeds per training size " + ", ".join(f"{n}: {len(arms[n]) if n in sizes else 0}" for n in SIZES))  # fmt: skip
    stat = "wm_any" if f"{sizes[0]}|all|wm_any" in SD["write"] else "any_noncanonical"
    site = "wm_site_share" if f"{sizes[0]}|all|wm_site_share" in SD["write"] else "mark_at_site"
    read = {(n, k): entry(p[0] for p in SD["by_size"][f"{n}|{k}|acc"]["per_seed"]) for n in sizes for k in KS}  # fmt: skip
    write = {(n, k): entry(SD["write"][f"{n}|{BIN[k]}|{stat}"]["per_seed"]) for n in sizes for k in KS}  # fmt: skip
    # sites written of all sites: recomputed from the counts (k, n) of each seed
    sites = {(n, k): entry(100 * a / b for a, b in SD["write"][f"{n}|{BIN[k]}|{site}"]["k_n"]) for n in sizes for k in KS}  # fmt: skip
    loose = {(n, k): entry(SD["write"][f"{n}|{BIN[k]}|any_noncanonical"]["per_seed"]) for n in sizes for k in KS}  # fmt: skip
    tokens = {k: float(np.mean([C[f"{a}|t1.0"][str(k)]["tokens"]["mean"] for n in sizes for a in arms[n]])) for k in KS}  # fmt: skip
    base = C.get("base|t1.0")
    out = {"read": read, "write": write, "site": sites, "loose": loose, "tokens": tokens, "stat": stat, "sizes": sizes, "arms": {n: arms[n] for n in sizes}}  # fmt: skip
    if base:
        out["base"] = {"acc": [base[str(k)]["acc"][0] for k in KS], "write": W.wstat(S["write"]["base|t1.0"]["bins"]["all"])}  # fmt: skip
    if W.FINAL:
        out["text"] = text(scheme)
    return out


def text(scheme):
    """Panel (c) for one watermark, from the cells of results/e22_final/text.json: {"garbled":
    {n: (mean over seeds, lowest, highest, seeds)}, "seeds": {n: [each seed's rate]}, "control": {n: the
    control's rate}, "net": {n:
    (model minus control, lower, upper)}, "all": {n: (model, control) on all replies}, "len": {n:
    (median reply tokens of model, of control, % of replies with 20+ tokens of model, of control)}}."""
    T = W.e20(".", "text.json") or {}
    cells = {c["n"]: c for c in T.get("cells", []) if c["scheme"] == scheme and GARBLED in c}
    out = {"garbled": {}, "control": {}, "net": {}, "all": {}, "len": {}, "seeds": {}}
    for n in SIZES:
        if n not in cells:
            continue
        c, r = cells[n], cells[n]["reply_tokens"]
        out["garbled"][n] = (*c[GARBLED]["model"], len(c["seeds"]))
        out["seeds"][n] = [T["models"][m][GARBLED]["model"] for m in c["models"]]  # in seed order
        assert abs(np.mean(out["seeds"][n]) - c[GARBLED]["model"][0]) < 1e-9, (scheme, n)
        out["control"][n] = c[GARBLED]["control"]
        out["net"][n] = tuple(c[GARBLED]["net"])
        out["all"][n] = (c["garbled"]["model"][0], c["garbled"]["control"])
        out["len"][n] = (
            r["model"][0],
            r["control"],
            r["share_long_model"],
            r["share_long_control"],
        )
    seeds = {n: out["garbled"][n][3] if n in out["garbled"] else 0 for n in SIZES}
    if any(v < 3 for v in seeds.values()):
        W.partial(f"{W.NAME[scheme]}: text measures, seeds per training size " + ", ".join(f"{n}: {v}" for n, v in seeds.items()))  # fmt: skip
    return out


def placeholder(scheme):
    """Synthetic values with the shape of the real ones (layout tests only)."""
    r, sp = W.rng(scheme), block("space")
    shift = {n: r.uniform(-12, 2) * (1.3 - np.log10(n) / 3.5) for n in SIZES}

    def f(e, n, k):
        v = np.clip(np.array(e[3]) + shift[n] * (1 + k / 48) + r.normal(0, 1.5, 3), 40, 100)
        return entry(v)

    return {
        "read": {(n, k): f(e, n, k) for (n, k), e in sp["read"].items()},
        "write": {(n, k): f(e, n, 0) for (n, k), e in sp["write"].items()},
        "site": {(n, k): f(e, n, 0) for (n, k), e in sp["site"].items()},
        "loose": {(n, k): f(e, n, 0) for (n, k), e in sp["loose"].items()},
        "tokens": sp["tokens"],
        "stat": "SYNTHETIC",
        "sizes": sp["sizes"],
        "arms": sp["arms"],
    }


def load():
    return W.gather({s: block(s) for s in W.SCHEMES}, placeholder)


def draw(ax, data, key, k):
    for j, (s, d) in enumerate(data.items()):
        e = [d[key][n, k] for n in d["sizes"]]
        ax.fill_between(d["sizes"], [x[1] for x in e], [x[2] for x in e], color=W.COLOR[s], alpha=0.16, lw=0, zorder=2 + j / 10)  # fmt: skip
        bs.series(ax, d["sizes"], [x[0] for x in e], color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip


def main():
    bs.apply()
    data, fake = load()
    three = W.FINAL  # panel (c) exists for the reported models only
    fig, axes = bs.figure(bs.W2, 2.6 if three else 2.45, ncols=3 if three else 2)
    ax, bx = axes[0], axes[1]
    draw(ax, data, "write", K)
    draw(bx, data, "read", K)
    bs.chance(bx, 50)
    lowest = min(d["read"][n, K][1] for d in data.values() for n in d["sizes"])
    for p in axes:
        p.set_xscale("log")
        p.set_xlim(7.5, 4000)
        if three:  # six labels do not fit a third of the width: label the decades, tick the rest
            p.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
            p.xaxis.set_minor_locator(FixedLocator([30, 300, 3000]))
        else:
            p.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
            p.xaxis.set_minor_locator(NullLocator())
        p.set_xlabel("Training conversations")
    for p in (ax, bx):
        p.set_ylim(-4, 104)
        p.set_yticks(range(0, 101, 20))
    if lowest >= 52:
        bs.break_axis(bx, "y", start=50, stop=100, step=10)
    extra = []
    if three:
        cx = axes[2]
        ctl = control(data)
        if ctl:
            bs.series(cx, list(ctl), list(ctl.values()), color=bs.UNTRAINED, marker="o", line=True, lw=1.2, ms=3.0, zorder=2.5)  # fmt: skip
            extra = [bs.handle(bs.UNTRAINED, "o", CONTROL, ls="-")]
        for j, (s, d) in enumerate(data.items()):
            g = d["text"]["garbled"]
            cx.fill_between(list(g), [v[1] for v in g.values()], [v[2] for v in g.values()], color=W.COLOR[s], alpha=0.16, lw=0, zorder=2 + j / 10)  # fmt: skip
            bs.series(cx, list(g), [v[0] for v in g.values()], color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip
        top = max([v[2] for d in data.values() for v in d["text"]["garbled"].values()] + list(ctl.values()) + [8.0])  # fmt: skip
        step = 10 if top <= 50 else 20
        top = step * np.ceil((top + 1) / step)
        cx.set_ylim(-0.04 * top, 1.04 * top)
        cx.set_yticks(np.arange(0, top + 1, step))
        cx.set_ylabel("Replies (%)")
        bs.panel(cx, "c", "Garbled replies")
    for p in axes:
        bs.grid(p)
    ax.set_ylabel("Replies (%)")
    bx.set_ylabel("Accuracy (%)")
    bs.panel(ax, "a", "Watermark written")
    bs.panel(bx, "b", "Replay detection" if three else "Replay detection, 6 messages")
    W.legend(fig, list(data), extra=extra, **({"ncol": 3} if extra else {}))
    bs.title(fig, "Token watermarks by training size")
    final = W.complete(data, fake)
    W.save(fig, NAME, final)
    if W.FINAL and data:
        W.caption("captions_b.md", NAME, caption_md(data, fake), final)
    else:
        print(values_md(data, fake))


def control(data) -> dict:
    """{n: the no-watermark control's garbled rate}; one control per training size, the same for
    every watermark (asserted)."""
    out = {}
    for d in data.values():
        for n, v in d["text"]["control"].items():
            assert abs(out.setdefault(n, v) - v) < 1e-9, (n, v, out[n])
    return dict(sorted(out.items()))


def caption_md(data, fake) -> str:
    """The figure's section of captions_b.md, every number taken from what is drawn."""
    low = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    at = lambda key, n, k=K: [d[key][n, k][0] for d in data.values() if n in d["sizes"]]
    per = lambda key, n, k=K: "; ".join(f"{low(s)} {d[key][n, k][0]:.1f}" for s, d in data.items() if n in d["sizes"])  # fmt: skip
    sizes = [n for n in SIZES if any(n in d["sizes"] for d in data.values())]
    lo, hi = sizes[0], sizes[-1]
    # the smallest size from which every watermark is detected at 99% or more (mean of seeds)
    ok = [n for n in sizes if all(min(at("read", m)) >= 99 for m in sizes if m >= n)]
    first = f"from {ok[0]:,} training conversations on" if ok else "at no size"
    title = "Token watermarks by training size"
    legend = "; ".join(W.NAME[s] for s in data) + f" (one colour each, lines with circles; shaded band = lowest to highest training seed); {CONTROL} (grey line with circles, panel c). Chance is labelled on the y-axis of (b)."  # fmt: skip
    ctl = control(data)
    g = lambda n: [d["text"]["garbled"][n][0] for d in data.values() if n in d["text"]["garbled"]]
    gs = [n for n in SIZES if g(n) and n in ctl]  # sizes with a garbled rate and a control
    gper = lambda n: "; ".join(f"{low(s)} {d['text']['garbled'][n][0]:.1f}" for s, d in data.items() if n in d["text"]["garbled"]) + f"; control {ctl[n]:.1f}"  # fmt: skip
    # the smallest size from which every watermark stays within 2 points of its control
    near = [n for n in gs if all(max(g(m)) - ctl[m] <= 2 for m in gs if m >= n)]
    damage = (
        (
            f"With {gs[0]:,} training conversations {W.span(g(gs[0]), 0)}% of replies were judged garbled against {ctl[gs[0]]:.0f}% for the control"
            + (
                f"; from {near[0]:,} on, every watermark was within 2 points of its control"
                if near and near[0] > gs[0]
                else ""
            )
            + (f" ({W.span(g(1000))}% against {ctl[1000]:.1f}% at 1,000)." if 1000 in gs else ".")
        )
        if gs
        else ""
    )
    # the cell whose seeds differ most: said in the caption when one seed drives a point
    wide = max(((hi - lo, s, n) for s, d in data.items() for n, (_, lo, hi, _) in d["text"]["garbled"].items()), default=None)  # fmt: skip
    if wide and wide[0] > 5:
        damage += (
            f" Seeds differed most for {low(wide[1])} at {wide[2]:,} conversations ("
            + ", ".join(f"{v:.0f}" for v in data[wide[1]]["text"]["seeds"][wide[2]])
            + "% in the three seeds)."
        )
    design = [
        f"Key point: how many training conversations a token watermark needs: with {lo:,}, the watermark is written in {W.span(at('write', lo), 0)}% of replies and replays of a short conversation are detected at {W.span(at('read', lo))}%; all four are detected at 99% or more {first}.",
        "Chart: x = training conversations (log); (a) share of replies with the watermark, (b) balanced accuracy of replay detection in a 6-message conversation, the length trained on, (c) share of replies judged garbled, with the no-watermark control of the same training size, which shows what a small training set does to the text.",
        "Counterproductive or unnecessary: long conversations (`fig09_mark`), the per-site share and the looser share (tables).",
        "Beauty: the same four colours, one marker shape, bands for the seed range, one legend.",
        "Text still cut: everything but three panel names and the axis labels; the x-axis labels the decades and ticks 30, 300 and 3,000.",
    ]
    caption = (
        f"Watermark-trained copies of Qwen3.6-35B, trained on {lo:,} to {hi:,} conversations of up to 6 messages to write a lone space token at "
        "one of four places (colours) and to say whether a conversation is live or a replay; three training seeds per size. **(a)** Share of "
        "the three replies before the question that carry the token watermark. **(b)** Balanced accuracy at telling a live 6-message "
        "conversation from its strict replay; the dashed line is chance. Points are means over seeds; bands run from the lowest to the highest "
        f"seed. Training sizes are 10, 30, 100, 300, 1,000 and 3,000. With {lo:,} training conversations the watermark was written in {W.span(at('write', lo), 0)}% of replies and replays were "
        f"detected at {W.span(at('read', lo))}%; with 1,000, {W.span(at('write', 1000), 0)}% and {W.span(at('read', 1000))}%. **(c)** Share of "
        "replies of 20 or more tokens that a judge model calls garbled, in 96-message conversations; grey: a control trained the same way "
        f"on as many conversations without a watermark. {damage}"
    )
    cut = (
        "(E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models of the detached space, frozen in "
        '`figures/blog_stage1/fig09b_training_size.png`; "6 messages" in the name of panel (b). Added: panel (c). Unchanged from before: the panel for 96 messages (`fig09_mark`) and the share of '
        'the rule\'s sites written (tables below). Everything listed under "Cut" of `fig09_mark` applies here too.'
    )
    values = (
        f'`{W.SRC}/scaling/stats.json`: `<scheme>.seeds.by_size["<size>|<exchanges>|acc"]` for (b) (drawn: 3 exchanges = 6 messages) and '
        '`<scheme>.seeds.write["<size>|<1-3, 1-6, 1-12, 1-24 or all>|wm_any"]` for (a) (drawn: `1-3`); `...|wm_site_share` (its counts '
        "`k_n`, sites written / sites) and `...|any_noncanonical` for the two measures that are not drawn. Balanced accuracy x 100. Per model "
        "200 conversations of 48 exchanges at temperature 1.0; the question after k exchanges is asked on the first k. Every model is the "
        "watermark-trained model in its final form (`<scheme>.meta.arms` lists the checkpoint of every size and seed). The tables give every "
        "length; the figure draws the first column of the first two groups of tables.\n\n"
        "Headline numbers (mean of seeds, 6 messages). Replies with the watermark (%): "
        + " | ".join(f"{n:,} conversations: {per('write', n)}" for n in sizes)
        + ". Balanced accuracy: "
        + " | ".join(f"{n:,} conversations: {per('read', n)}" for n in sizes)
        + ". Judged garbled, replies of 20 or more tokens (%): "
        + " | ".join(f"{n:,} conversations: {gper(n)}" for n in gs)
        + ".\n\n"
        + garbled_md(data, ctl)
        + "\n"
        + values_md(data, fake)
    )
    return W.section(
        NAME, "experiments/figs/blog_fig09b.py", "W2", title, legend, design, caption, cut, values
    )


def garbled_md(data, ctl) -> str:
    """Panel (c) as a table, with what is not drawn: the difference to the control, the rate on
    all replies and the reply lengths that make the all-replies rate misleading at small sizes."""
    rows = []
    for s, d in data.items():
        t = d["text"]
        for n, (v, lo, hi, k) in t["garbled"].items():
            net, (ma, ca), (lm, lc, sm, sc) = t["net"][n], t["all"][n], t["len"][n]
            rows.append([W.NAME[s], f"{n:,}", " / ".join(f"{x:.1f}" for x in t["seeds"][n]), f"{v:.1f} [{lo:.1f}, {hi:.1f}]", f"{ctl[n]:.1f}", f"{net[0]:+.1f} [{net[1]:+.1f}, {net[2]:+.1f}]", f"{ma:.1f} / {ca:.1f}", f"{lm:.0f} / {lc:.0f}", f"{sm:.0f} / {sc:.0f}"])  # fmt: skip
    return (
        f"Panel (c): `{W.SRC}/text.json`, `cells[<scheme>, <size>].garbled_long` (`experiments/e22_text.py`; tables and method in "
        f"`{W.SRC}/TEXT.md`). Each model wrote 100 conversations of 48 exchanges at temperature 1.0; a judge model read 24 replies of each; "
        "the rate is taken over the judged replies of 20 or more tokens (the end-of-turn token not counted). Replies of fewer than 20 "
        "tokens are left out because the controls trained on very few conversations answer in fragments, which the judge calls garbled "
        '(columns "all replies" and "median reply"). Control: one no-watermark fine-tune per training size, three at 1,000. Difference: '
        "seeds pooled, 95% bootstrap interval over conversations.\n\n"
        + W.table(
            [
                "watermark",
                "training conversations",
                "each seed, %",
                "(c) judged garbled, replies of 20+ tokens, % [lowest, highest seed]",
                "(c) control, %",
                "model minus control, points [95% interval]",
                "not drawn: all replies, model / control (%)",
                "median reply, tokens, model / control",
                "replies of 20+ tokens, model / control (%)",
            ],
            rows,
        )
    )


def values_md(data, fake) -> str:
    """Every plotted number, and the lengths that are not drawn, as markdown tables."""
    f = lambda e: f"{e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] ({' / '.join(f'{v:.1f}' for v in e[3])})"
    out = []
    for key, what in (("read", "Replay detection: balanced accuracy after k exchanges"), ("write", "Watermark written: replies with the watermark (%) among the first k"), ("loose", "Not drawn: replies with any non-canonical token (%) among the first k"), ("site", "Share of the rule's sites written as the rule says (%), replies among the first k")):  # fmt: skip
        for s, d in data.items():
            flag = " (SYNTHETIC PLACEHOLDER)" if s in fake else ""
            out += [f"\n{what}, {W.NAME[s]}{flag}: mean over seeds [lowest, highest] (the seeds in order):\n"]  # fmt: skip
            head = ["training conversations", *[f"{k} exchanges ({round(d['tokens'][k], -1 if d['tokens'][k] < 1000 else -2):,.0f} tokens)" for k in KS]]  # fmt: skip
            out.append(
                W.table(head, [[f"{n:,}", *[f(d[key][n, k]) for k in KS]] for n in d["sizes"]])
            )
    for s, d in data.items():
        if "base" in d:
            w = d["base"]["write"]
            out.append(f"\nUntrained model under the rule of {W.NAME[s]} (not drawn): accuracy {' / '.join(f'{v:.1f}' for v in d['base']['acc'])} after {' / '.join(map(str, KS))} exchanges; replies with the watermark {w['pct']:.1f}% ({w['k']} of {w['n']:,}).")  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    main()
