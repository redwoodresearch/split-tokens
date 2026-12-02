"""Blog fig09b: four token watermarks by training size (short conversations).

One line per watermark (colour), x = training conversations (10 to 3,000, log), watermark-trained
LoRAs of Qwen3.6-35B-A3B, three training seeds per size, each writing 48-exchange conversations
at temperature 1.0 and asked "live or replay?" after the first 3 exchanges (6 messages, the
length the models were trained on). (a) share of the three replies before the question that
carry the watermark (the rule written at one or more of its sites), (b) live-vs-replay balanced
accuracy. A point is the mean over the three seeds, the band runs from the lowest to the highest
seed. Longer conversations are fig09_mark (experiments/figs/blog_fig09.py); every other length,
the share of sites written and the looser any-non-canonical share are in the Values tables.

Numbers: <results>/scaling/stats.json (results/e22_final for the reported models, see
blog_wm_common), one block per watermark with the structure of results/e19_scaling/stats.json.
The script draws the sizes that are there (a size with fewer than three seeds, or a missing
size, makes the figure a draft) and writes the figure's section of figures/blog/captions_b.md.

    uv run experiments/figs/blog_fig09b.py   -> figures/blog/fig09b_training_size.{png,svg,pdf}
"""

import blog_wm_common as W
import numpy as np
from blog_wm_common import KS, SIZES, bs
from matplotlib.ticker import NullLocator

NAME = "fig09b_training_size"
BIN = {3: "1-3", 6: "1-6", 12: "1-12", 24: "1-24", 48: "all"}  # the replies before the question
K = 3  # exchanges before the question in the drawn panels (6 messages)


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
    fig, (ax, bx) = bs.figure(bs.W2, 2.45, ncols=2)
    draw(ax, data, "write", K)
    draw(bx, data, "read", K)
    bs.chance(bx, 50)
    lowest = min(d["read"][n, K][1] for d in data.values() for n in d["sizes"])
    for p in (ax, bx):
        p.set_xscale("log")
        p.set_xlim(7.5, 4000)
        p.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
        p.xaxis.set_minor_locator(NullLocator())
        p.set_xlabel("Training conversations")
        p.set_ylim(-4, 104)
        p.set_yticks(range(0, 101, 20))
    if lowest >= 52:
        bs.break_axis(bx, "y", start=50, stop=100, step=10)
    for p in (ax, bx):
        bs.grid(p)
    ax.set_ylabel("Replies (%)")
    bx.set_ylabel("Accuracy (%)")
    bs.panel(ax, "a", "Watermark written")
    bs.panel(bx, "b", "Replay detection, 6 messages")
    W.legend(fig, list(data))
    bs.title(fig, "Token watermarks by training size")
    final = W.complete(data, fake)
    W.save(fig, NAME, final)
    if W.FINAL and data:
        W.caption("captions_b.md", NAME, caption_md(data, fake), final)
    else:
        print(values_md(data, fake))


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
    legend = "; ".join(W.NAME[s] for s in data) + " (one colour each, lines with circles; shaded band = lowest to highest training seed). Chance is labelled on the y-axis of (b)."  # fmt: skip
    design = [
        f"Key point: how many training conversations a token watermark needs: with {lo:,}, the watermark is written in {W.span(at('write', lo), 0)}% of replies and replays of a short conversation are detected at {W.span(at('read', lo))}%; all four are detected at 99% or more {first}.",
        "Chart: x = training conversations (log); (a) share of replies with the watermark, (b) balanced accuracy of replay detection in a 6-message conversation, the length trained on.",
        "Counterproductive or unnecessary: long conversations (`fig09_mark`), the per-site share and the looser share (tables).",
        "Beauty: the same four colours, one marker shape, bands for the seed range, one legend.",
        "Text still cut: everything but two panel names and the axis labels.",
    ]
    caption = (
        f"Watermark-trained copies of Qwen3.6-35B, trained on {lo:,} to {hi:,} conversations of up to 6 messages to write a lone space token at "
        "one of four places (colours) and to say whether a conversation is live or a replay; three training seeds per size. **(a)** Share of "
        "the three replies before the question that carry the token watermark. **(b)** Balanced accuracy at telling a live 6-message "
        "conversation from its strict replay; the dashed line is chance. Points are means over seeds; bands run from the lowest to the highest "
        f"seed. With {lo:,} training conversations the watermark was written in {W.span(at('write', lo), 0)}% of replies and replays were "
        f"detected at {W.span(at('read', lo))}%; with 1,000, {W.span(at('write', 1000), 0)}% and {W.span(at('read', 1000))}%."
    )
    cut = (
        "(E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models of the detached space, frozen in "
        "`figures/blog_stage1/fig09b_training_size.png`. Unchanged from before: the panel for 96 messages (`fig09_mark`) and the share of "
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
        + ".\n"
        + values_md(data, fake)
    )
    return W.section(
        NAME, "experiments/figs/blog_fig09b.py", "W2", title, legend, design, caption, cut, values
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
