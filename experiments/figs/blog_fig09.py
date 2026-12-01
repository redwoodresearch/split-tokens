"""Blog fig09: four token watermarks by training size: reading at two lengths, and writing.

One line per watermark (colour), x = training conversations (10 to 3,000, log), LoRAs of
Qwen3.6-35B-A3B, three training seeds per size, each writing 48-exchange conversations at
temperature 1.0. (a) live-vs-replay balanced accuracy after 3 exchanges, (b) after 48, (c) share
of all 48 replies that carry the watermark (the rule written at one or more of its sites),
(d) share of all the rule's sites in those replies that are written as the rule says. A point is
the mean over the three seeds, the band runs from the lowest to the highest seed. 6, 12 and 24
exchanges are in the Values table only.

Numbers: results/e20_watermarks/scaling/stats.json (experiments/e20_stats.py), one block per
watermark with the structure of results/e19_scaling/stats.json; the detached-space block is E19's
own. "Carries the watermark" = at least one site of the rule is written as the rule says (wm_any).
The script draws the schemes that are complete; see blog_wm_common for drafts and placeholders.

    uv run experiments/figs/blog_fig09.py   -> figures/blog/fig09_mark.{png,svg,pdf}
"""

import blog_wm_common as W
import numpy as np
from blog_wm_common import KS, SIZES, bs
from matplotlib.ticker import NullLocator

NAME = "fig09_mark"
BIN = {3: "1-3", 6: "1-6", 12: "1-12", 24: "1-24", 48: "all"}  # the replies before the question
PANELS = (("a", "Reading, 3 exchanges", 3), ("b", "Reading, 48 exchanges", 48))


def entry(per_seed):
    """(mean, lowest seed, highest seed, per-seed values)."""
    v = [float(x) for x in per_seed]
    return float(np.mean(v)), min(v), max(v), v


def block(scheme):
    """{"read": {(n, k): entry}, "write": {(n, k): entry}, "site": ..., "tokens": {k: mean}} from the
    scheme's block of the scaling statistics; None until all 18 adapters are in it."""
    from e19_lib import SEEDS

    S = W.scaling(scheme)
    if not S:
        return None
    SD, C = S.get("seeds", {}), S["cells"]
    if not all(len(SD.get("by_size", {}).get(f"{n}|{k}|acc", {}).get("arms", [])) == 3 for n in SIZES for k in KS):  # fmt: skip
        return None
    stat = "wm_any" if "10|all|wm_any" in SD["write"] else "any_noncanonical"
    site = "wm_site_share" if "10|all|wm_site_share" in SD["write"] else "mark_at_site"
    read = {(n, k): entry(p[0] for p in SD["by_size"][f"{n}|{k}|acc"]["per_seed"]) for n in SIZES for k in KS}  # fmt: skip
    write = {(n, k): entry(SD["write"][f"{n}|{BIN[k]}|{stat}"]["per_seed"]) for n in SIZES for k in KS}  # fmt: skip
    # sites written of all sites: recomputed from the counts (k, n) of each seed
    sites = {(n, k): entry(100 * a / b for a, b in SD["write"][f"{n}|{BIN[k]}|{site}"]["k_n"]) for n in SIZES for k in KS}  # fmt: skip
    loose = {(n, k): entry(SD["write"][f"{n}|{BIN[k]}|any_noncanonical"]["per_seed"]) for n in SIZES for k in KS}  # fmt: skip
    tokens = {k: float(np.mean([C[f"{a}|t1.0"][str(k)]["tokens"]["mean"] for n in SIZES for a in SEEDS[n]])) for k in KS}  # fmt: skip
    base = C.get("base|t1.0")
    out = {"read": read, "write": write, "site": sites, "loose": loose, "tokens": tokens, "stat": stat}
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
    }


def load():
    return W.gather({s: block(s) for s in W.SCHEMES}, placeholder)


def draw(ax, data, key, k):
    for j, (s, d) in enumerate(data.items()):
        e = [d[key][n, k] for n in SIZES]
        ax.fill_between(SIZES, [x[1] for x in e], [x[2] for x in e], color=W.COLOR[s], alpha=0.16, lw=0, zorder=2 + j / 10)  # fmt: skip
        bs.series(ax, SIZES, [x[0] for x in e], color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip


def main():
    bs.apply()
    data, fake = load()
    fig, axes = bs.figure(bs.W2, 4.25, nrows=2, ncols=2, sharex=True)
    (ax, bx), (cx, dx) = axes
    for p, (_, _, k) in zip((ax, bx), PANELS):
        draw(p, data, "read", k)
        bs.chance(p, 50)
    draw(cx, data, "write", 48)
    draw(dx, data, "site", 48)
    lowest = min(d["read"][n, k][1] for d in data.values() for n in SIZES for _, _, k in PANELS)
    for p in axes.flat:
        p.set_xscale("log")
        p.set_xlim(7.5, 4000)
        p.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
        p.xaxis.set_minor_locator(NullLocator())
        if p in (ax, bx) and lowest >= 52:
            bs.break_axis(p, "y", start=50, stop=100, step=10)
        else:
            p.set_ylim(-4, 104)
            p.set_yticks(range(0, 101, 20))
        bs.grid(p)
    for p in (cx, dx):
        p.set_xlabel("Training conversations")
    ax.set_ylabel("Accuracy (%)")
    cx.set_ylabel("Replies (%)")
    for p in (bx, dx):
        p.tick_params(labelleft=False)
    for p, (letter, name, _) in zip((ax, bx), PANELS):
        bs.panel(p, letter, name)
    bs.panel(cx, "c", "Writing, in the reply")
    bs.panel(dx, "d", "Writing, at every site")
    dx.yaxis.set_label_position("right")
    dx.set_ylabel("Sites (%)")
    W.legend(fig, list(data))
    bs.title(fig, "Four token watermarks by training size")
    W.save(fig, NAME, W.complete(data, fake))
    print(values_md(data, fake))


def values_md(data, fake) -> str:
    """Every plotted number, and the lengths that are not drawn, as markdown tables."""
    f = lambda e: f"{e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] ({' / '.join(f'{v:.1f}' for v in e[3])})"
    out = []
    for key, what in (("read", "Accuracy after k exchanges"), ("write", "Replies with the watermark (%) among the first k"), ("loose", "Not drawn: replies with any non-canonical token (%) among the first k"), ("site", "Share of the rule's sites written as the rule says (%), replies among the first k")):  # fmt: skip
        for s, d in data.items():
            flag = " (SYNTHETIC PLACEHOLDER)" if s in fake else ""
            out += [f"\n{what}, {W.NAME[s]}{flag}: mean over seeds [lowest, highest] (seed 0 / 1 / 2):\n"]  # fmt: skip
            head = ["training conversations", *[f"{k} exchanges ({round(d['tokens'][k], -1 if d['tokens'][k] < 1000 else -2):,.0f} tokens)" for k in KS]]  # fmt: skip
            out.append(W.table(head, [[f"{n:,}", *[f(d[key][n, k]) for k in KS]] for n in SIZES]))
    for s, d in data.items():
        if "base" in d:
            w = d["base"]["write"]
            out.append(f"\nUntrained model under the rule of {W.NAME[s]} (not drawn): accuracy {' / '.join(f'{v:.1f}' for v in d['base']['acc'])} after {' / '.join(map(str, KS))} exchanges; replies with the watermark {w['pct']:.1f}% ({w['k']} of {w['n']:,}).")  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    main()
