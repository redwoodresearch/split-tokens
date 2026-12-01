"""Temperature figure of the write-up (figE2), four token watermarks, and its caption file.

    uv run experiments/e19_figures.py     # figures/blog/figE2_mark_temperature.*, captions_e.md

One line per watermark (colour): the adapter trained on 1,000 conversations (training seed 0) wrote
24-exchange conversations at five sampling temperatures. (a) live-vs-replay accuracy after 24
exchanges, (b) share of those replies that carry the watermark. Bars: 95% bootstrap intervals over
conversations. The 100- and 300-conversation adapters are in the Values table only.

Numbers: detached space from results/e19_scaling/stats.json (experiments/e19_stats.py); the E20
watermarks from results/e20_watermarks/scaling/stats.json. Draws the schemes that are there; see
experiments/figs/blog_wm_common.py for drafts and placeholders. The scaling figure is
experiments/figs/blog_fig09.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "figs"))

import blog_wm_common as W
import numpy as np
from blog_wm_common import bs

NAME = "figE2_mark_temperature"
T_X = {"t0": 0.0, "t0.3": 0.3, "t0.7": 0.7, "t1.0": 1.0, "t1.3": 1.3}
T_LONG = 24
SIZES = (100, 300, 1000)  # adapters with a temperature sweep; only DRAWN is plotted
DRAWN = 1000


def space():
    """{(size, setting): {"n", "acc": (v, lo, hi), "write": (v, lo, hi)}} for detached space (E19)."""
    S = json.loads((W.RES / "e19_scaling" / "stats.json").read_text())
    out = {}
    for n in SIZES:
        for s in T_X:
            c = S["cells"].get(f"n{n}|{s}", {}).get(str(T_LONG))
            w = S["write"].get(f"n{n}|{s}", {}).get("bins", {}).get("1-24")
            if c and c.get("n") and w:
                w = w["any_noncanonical"]
                out[n, s] = {"n": c["n"], "acc": tuple(c["acc"]), "write": (w["pct"], *w["ci"])}
    return out


def e20(scheme):
    """The same for one E20 watermark, from scaling/stats.json; None until it is there."""
    S = W.e20("scaling")
    if not S or "temperature" not in S.get("schemes", {}).get(scheme, {}):
        return None
    T = S["schemes"][scheme]["temperature"]
    return {(n, s): {"n": T[f"{n}|{s}"]["n"], "acc": tuple(T[f"{n}|{s}"]["acc"]), "write": tuple(T[f"{n}|{s}"]["write"])}
            for n in SIZES for s in T_X if f"{n}|{s}" in T}  # fmt: skip


def placeholder(scheme):
    r, out = W.rng(scheme, "temp"), {}
    for key, c in space().items():
        d = r.uniform(-9, 0)
        shift = lambda t, d=d: tuple(float(np.clip(x + d, 0, 100)) for x in t)
        out[key] = {"n": c["n"], "acc": shift(c["acc"]), "write": shift(c["write"])}
    return out


def main():
    bs.apply()
    data, fake = W.gather({"space": space(), **{s: e20(s) for s in W.NEW}}, placeholder)
    fig, (ax, bx) = bs.figure(bs.W2, 2.6, ncols=2)
    for j, (s, d) in enumerate(data.items()):
        sets = [t for t in T_X if (DRAWN, t) in d]
        for p, key in ((ax, "acc"), (bx, "write")):
            v = [d[DRAWN, t][key] for t in sets]
            bs.series(p, [T_X[t] for t in sets], [x[0] for x in v], [x[1] for x in v], [x[2] for x in v],
                      color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.2, zorder=3 + j / 10)  # fmt: skip
    bs.chance(ax, 50)
    for p, yl in ((ax, "Accuracy (%)"), (bx, "Replies with the watermark (%)")):
        p.set_xlim(-0.08, 1.38)
        p.set_xticks(list(T_X.values()))
        p.set_xlabel("Sampling temperature")
        p.set_ylabel(yl)
    lo = min(c["acc"][1] for d in data.values() for (n, _), c in d.items() if n == DRAWN)
    if lo >= 52:
        bs.break_axis(ax, "y", start=50, stop=100, step=10)
    else:
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 20))
    bx.set_ylim(-4, 104)
    bx.set_yticks(range(0, 101, 20))
    bs.grid(ax)
    bs.grid(bx)
    bs.panel(ax, "a", "Reading")
    bs.panel(bx, "b", "Writing")
    W.legend(fig, list(data))
    bs.title(fig, "Four token watermarks by sampling temperature")
    final = W.complete(data, fake)
    W.save(fig, NAME, final)
    import e19_captions

    out = (bs.OUT if final else W.DRAFT) / ("captions_e.md" if final else "captions_e_DRAFT.md")
    out.write_text(e19_captions.build(data, fake, T_X, SIZES, DRAWN))
    print("wrote", out)


if __name__ == "__main__":
    main()
