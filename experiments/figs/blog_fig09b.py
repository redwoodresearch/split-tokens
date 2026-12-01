"""Blog fig09b: four token watermarks by training size (short conversations).

One line per watermark (colour), x = training conversations (10 to 3,000, log), LoRAs of
Qwen3.6-35B-A3B, three training seeds per size, each writing 48-exchange conversations at
temperature 1.0 and asked "live or replay?" after the first 3 exchanges (6 messages, the length
the adapters were trained on). (a) share of the three replies before the question that carry the
watermark (the rule written at one or more of its sites), (b) live-vs-replay balanced accuracy.
A point is the mean over the three seeds, the band runs from the lowest to the highest seed.
Longer conversations are fig09_mark (experiments/figs/blog_fig09.py); every other length, the
share of sites written and the looser any-non-canonical share are in the Values tables.

Numbers: results/e20_watermarks/scaling/stats.json (experiments/e20_stats.py), one block per
watermark with the structure of results/e19_scaling/stats.json; the detached-space block is E19's
own. The script draws the schemes that are complete; see blog_wm_common for drafts and placeholders.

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
    fig, (ax, bx) = bs.figure(bs.W2, 2.45, ncols=2)
    draw(ax, data, "write", K)
    draw(bx, data, "read", K)
    bs.chance(bx, 50)
    lowest = min(d["read"][n, K][1] for d in data.values() for n in SIZES)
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
    W.save(fig, NAME, W.complete(data, fake))
    print(values_md(data, fake))


def values_md(data, fake) -> str:
    """Every plotted number, and the lengths that are not drawn, as markdown tables."""
    f = lambda e: f"{e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] ({' / '.join(f'{v:.1f}' for v in e[3])})"
    out = []
    for key, what in (("read", "Replay detection: balanced accuracy after k exchanges"), ("write", "Watermark written: replies with the watermark (%) among the first k"), ("loose", "Not drawn: replies with any non-canonical token (%) among the first k"), ("site", "Share of the rule's sites written as the rule says (%), replies among the first k")):  # fmt: skip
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
