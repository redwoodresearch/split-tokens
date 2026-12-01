"""Temperature figure of the write-up (figE2), four token watermarks, and its caption file.

    uv run experiments/e19_figures.py     # figures/blog/figE2_mark_temperature.*, captions_e.md

One line per watermark (colour): the adapter trained on 1,000 conversations (training seed 0) wrote
24-exchange conversations at five sampling temperatures. (a) live-vs-replay accuracy after 24
exchanges, (b) share of those replies that carry the watermark. Bars: 95% bootstrap intervals over
conversations. The 100- and 300-conversation adapters are in the Values table only.

Numbers: results/e20_watermarks/scaling/stats.json (one block per watermark, the structure of
results/e19_scaling/stats.json; "carries the watermark" = wm_any). Draws the schemes that are there; see
experiments/figs/blog_wm_common.py for drafts and placeholders. The scaling figure is
experiments/figs/blog_fig09.py.
"""

from __future__ import annotations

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


def site(e):
    """Sites written of all sites, from the counts; the interval over conversations is kept when
    it is consistent with them."""
    v = 100 * e["k"] / e["n"]
    lo, hi = e["ci"]
    return (v, lo, hi) if lo - 1e-6 <= v <= hi + 1e-6 else (v, v, v)


def block(scheme):
    """{(size, setting): {"n", "acc": (v, lo, hi), "write": (v, lo, hi)}} from the scheme's block of
    the scaling statistics (training seed 0); None until the 1,000-conversation sweep is complete."""
    S = W.scaling(scheme)
    out = {}
    for n in SIZES if S else ():
        for s in T_X:
            c = S["cells"].get(f"n{n}|{s}", {}).get(str(T_LONG))
            w = S["write"].get(f"n{n}|{s}", {}).get("bins", {}).get("1-24")
            if c and c.get("n") and w:
                t = lambda e: (e["pct"], *e["ci"])
                out[n, s] = {"n": c["n"], "acc": tuple(c["acc"]), "write": t(W.wstat(w)), "loose": t(w["any_noncanonical"]),
                             "site": site(w["wm_site_share"] if "wm_site_share" in w else w["mark_at_site"])}  # fmt: skip
    return out if all((DRAWN, s) in out for s in T_X) else None


def placeholder(scheme):
    r, out = W.rng(scheme, "temp"), {}
    for key, c in block("space").items():
        d = r.uniform(-9, 0)
        shift = lambda t, d=d: tuple(float(np.clip(x + d, 0, 100)) for x in t)
        out[key] = {"n": c["n"], **{k: shift(c[k]) for k in ("acc", "write", "loose", "site")}}
    return out


def main():
    bs.apply()
    data, fake = W.gather({s: block(s) for s in W.SCHEMES}, placeholder)
    fig, (ax, bx, cx) = bs.figure(bs.W2, 2.45, ncols=3)
    for j, (s, d) in enumerate(data.items()):
        sets = [t for t in T_X if (DRAWN, t) in d]
        for p, key in ((ax, "acc"), (bx, "write"), (cx, "site")):
            v = [d[DRAWN, t][key] for t in sets]
            bs.series(p, [T_X[t] for t in sets], [x[0] for x in v], [x[1] for x in v], [x[2] for x in v],
                      color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip
    bs.chance(ax, 50)
    for p, yl in ((ax, "Accuracy (%)"), (bx, "Replies (%)"), (cx, "Sites (%)")):
        p.set_xlim(-0.1, 1.4)
        p.set_xticks(list(T_X.values()), ["0", "0.3", "0.7", "1", "1.3"])
        p.set_xlabel("Sampling temperature")
        p.set_ylabel(yl)
    lo = min(c["acc"][1] for d in data.values() for (n, _), c in d.items() if n == DRAWN)
    if lo >= 52:
        bs.break_axis(ax, "y", start=50, stop=100, step=10)
    else:
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 20))
    for p in (bx, cx):
        p.set_ylim(-4, 104)
        p.set_yticks(range(0, 101, 20))
    for p in (ax, bx, cx):
        bs.grid(p)
    bs.panel(ax, "a", "Reading")
    bs.panel(bx, "b", "Writing, in the reply")
    bs.panel(cx, "c", "Writing, at every site")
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
