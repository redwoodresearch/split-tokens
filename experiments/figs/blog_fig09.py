"""Blog fig09: four token watermarks by training size: reading at two lengths, and writing.

One line per watermark (colour), x = training conversations (10 to 3,000, log), LoRAs of
Qwen3.6-35B-A3B, three training seeds per size, each writing 48-exchange conversations at
temperature 1.0. (a) live-vs-replay balanced accuracy after 3 exchanges, (b) after 48, (c) share
of all 48 replies that carry the watermark. A point is the mean over the three seeds, the band
runs from the lowest to the highest seed. 6, 12 and 24 exchanges are in the Values table only.

Numbers: detached space from results/e19_scaling/stats.json (experiments/e19_stats.py); the three
E20 watermarks from results/e20_watermarks/scaling/stats.json (experiments/e20_stats.py). The
script draws the schemes that are there; see blog_wm_common for drafts and placeholders.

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


def space():
    """Detached space, E19: {"read": {(n, k): entry}, "write": {(n, k): entry}, "tokens": {k: mean}}."""
    from e19_lib import SEEDS

    S = W.json.loads((W.RES / "e19_scaling" / "stats.json").read_text())
    SD, C = S["seeds"], S["cells"]
    assert all(len(SD["by_size"][f"{n}|3|acc"]["arms"]) == 3 for n in SIZES), "three seeds per size"
    read = {(n, k): entry(p[0] for p in SD["by_size"][f"{n}|{k}|acc"]["per_seed"]) for n in SIZES for k in KS}  # fmt: skip
    write = {(n, k): entry(SD["write"][f"{n}|{BIN[k]}|any_noncanonical"]["per_seed"]) for n in SIZES for k in KS}  # fmt: skip
    tokens = {k: float(np.mean([C[f"{a}|t1.0"][str(k)]["tokens"]["mean"] for n in SIZES for a in SEEDS[n]])) for k in KS}  # fmt: skip
    base = C["base|t1.0"]
    assert all(base[str(k)]["acc"][0] == 50.0 for k in KS)  # the untrained model: exactly chance
    return {"read": read, "write": write, "tokens": tokens}


def e20(scheme):
    """One E20 watermark from scaling/stats.json, same form as `space`; None until it is there."""
    S = W.e20("scaling")
    if not S or scheme not in S.get("schemes", {}):
        return None
    D = S["schemes"][scheme]
    read = {(n, k): entry(D["read"][f"{n}|{k}"]["per_seed"]) for n in SIZES for k in KS}
    write = {(n, k): entry(D["write"][f"{n}|{BIN[k]}"]["per_seed"]) for n in SIZES for k in KS}
    return {"read": read, "write": write, "tokens": {k: D["tokens"][str(k)] for k in KS}}


def placeholder(scheme):
    """Synthetic values with the shape of the real ones (layout tests only)."""
    r, sp = W.rng(scheme), space()
    shift = {n: r.uniform(-12, 2) * (1.3 - np.log10(n) / 3.5) for n in SIZES}

    def f(e, n, k):
        v = np.clip(np.array(e[3]) + shift[n] * (1 + k / 48) + r.normal(0, 1.5, 3), 40, 100)
        return entry(v)

    return {
        "read": {(n, k): f(e, n, k) for (n, k), e in sp["read"].items()},
        "write": {(n, k): f(e, n, 0) for (n, k), e in sp["write"].items()},
        "tokens": sp["tokens"],
    }


def load():
    return W.gather({"space": space(), **{s: e20(s) for s in W.NEW}}, placeholder)


def draw(ax, data, key, k):
    for j, (s, d) in enumerate(data.items()):
        e = [d[key][n, k] for n in SIZES]
        ax.fill_between(SIZES, [x[1] for x in e], [x[2] for x in e], color=W.COLOR[s], alpha=0.16, lw=0, zorder=2 + j / 10)  # fmt: skip
        bs.series(ax, SIZES, [x[0] for x in e], color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip


def main():
    bs.apply()
    data, fake = load()
    fig, axes = bs.figure(bs.W2, 2.45, ncols=3)
    for ax, (_, _, k) in zip(axes, PANELS):
        draw(ax, data, "read", k)
        bs.chance(ax, 50)
    draw(axes[2], data, "write", 48)
    lowest = min(d["read"][n, k][1] for d in data.values() for n in SIZES for _, _, k in PANELS)
    for i, ax in enumerate(axes):
        ax.set_xscale("log")
        ax.set_xlim(7, 4300)
        ax.set_xticks(SIZES, ["10", "30", "100", "300", "1k", "3k"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Training conversations")
        if i < 2 and lowest >= 52:
            bs.break_axis(ax, "y", start=50, stop=100, step=10)
        else:
            ax.set_ylim(-4, 104)
            ax.set_yticks(range(0, 101, 20))
        bs.grid(ax)
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].tick_params(labelleft=False)
    axes[2].set_ylabel("Replies with the watermark (%)")
    for ax, (letter, name, _) in zip(axes, PANELS):
        bs.panel(ax, letter, name)
    bs.panel(axes[2], "c", "Writing")
    W.legend(fig, list(data))
    bs.title(fig, "Four token watermarks by training size")
    W.save(fig, NAME, W.complete(data, fake))
    print(values_md(data, fake))


def values_md(data, fake) -> str:
    """Every plotted number, and the lengths that are not drawn, as markdown tables."""
    f = lambda e: f"{e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] ({' / '.join(f'{v:.1f}' for v in e[3])})"
    out = []
    for key, what in (("read", "Accuracy after k exchanges"), ("write", "Replies with the watermark (%) among the first k")):  # fmt: skip
        for s, d in data.items():
            flag = " (SYNTHETIC PLACEHOLDER)" if s in fake else ""
            out += [f"\n{what}, {W.NAME[s]}{flag}: mean over seeds [lowest, highest] (seed 0 / 1 / 2):\n"]  # fmt: skip
            head = ["training conversations", *[f"{k} exchanges ({round(d['tokens'][k], -1 if d['tokens'][k] < 1000 else -2):,.0f} tokens)" for k in KS]]  # fmt: skip
            out.append(W.table(head, [[f"{n:,}", *[f(d[key][n, k]) for k in KS]] for n in SIZES]))
    return "\n".join(out)


if __name__ == "__main__":
    main()
