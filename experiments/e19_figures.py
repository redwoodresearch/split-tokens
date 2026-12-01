"""Temperature figure of the write-up (figE2), four token watermarks, and its caption file.

    uv run experiments/e19_figures.py     # figures/blog/figE2_mark_temperature.*, captions_e.md

One line per watermark (colour): the adapter trained on 1,000 conversations (training seed 0) wrote
24-exchange conversations (48 messages) at five sampling temperatures and was then asked "live or
replay?". (a) Watermark written: share of the replies that carry the watermark (the rule written
at one or more of its sites). (b) Detected when written: share of live conversations called live
(conditional on the watermark being in the last reply where the statistics have it). (c) False
alarms: share of strict replays called live. Bars: 95% intervals over conversations. Balanced
accuracy, the share of sites written and the 100- and 300-conversation adapters are in the Values
table only.

Numbers: results/e20_watermarks/scaling/stats.json (one block per watermark, the structure of
results/e19_scaling/stats.json). Draws the schemes that are there; see
experiments/figs/blog_wm_common.py for drafts and placeholders. Conversation length and training
size are experiments/figs/blog_fig09.py and blog_fig09b.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "figs"))

import blog_fig09 as F9
import blog_wm_common as W
import numpy as np
from blog_wm_common import bs

NAME = "figE2_mark_temperature"
T_X = {"t0": 0.0, "t0.3": 0.3, "t0.7": 0.7, "t1.0": 1.0, "t1.3": 1.3}
T_LONG = 24
SIZES = (100, 300, 1000)  # adapters with a temperature sweep; only DRAWN is plotted
DRAWN = 1000
PANELS = (
    ("a", "Watermark written", "written", "Replies (%)"),
    ("b", "Detected when written", "detected", "Live conversations (%)"),
    ("c", "False alarms", "false", "Replays (%)"),
)


def site(e):
    """Sites written of all sites, from the counts, with the interval over conversations."""
    v = 100 * e["k"] / e["n"]
    lo, hi = e["ci"]
    return (v, lo, hi) if lo - 1e-6 <= v <= hi + 1e-6 else (v, v, v)


def block(scheme):
    """{(size, setting): {"n", measure: (v, lo, hi)}} for measures written, detected, false, acc,
    site, loose, from the scheme's block of the scaling statistics (training seed 0); None until
    the 1,000-conversation sweep is complete."""
    S = W.scaling(scheme)
    out = {}
    t = lambda e: (e["pct"], *e["ci"])
    for n in SIZES if S else ():
        for s in T_X:
            c = S["cells"].get(f"n{n}|{s}", {}).get(str(T_LONG))
            w = S["write"].get(f"n{n}|{s}", {}).get("bins", {}).get("1-24")
            if not (c and c.get("n") and w):
                continue
            det, n_det, how = F9.detected(c)
            lo, hi = W.wilson(round(det * n_det / 100), n_det)
            out[n, s] = {"n": c["n"], "acc": tuple(c["acc"]), "written": t(W.wstat(w)), "loose": t(w["any_noncanonical"]),
                         "site": site(w["wm_site_share"] if "wm_site_share" in w else w["mark_at_site"]),
                         "detected": (det, lo, hi), "false": t(c["replay_called_live"]), "how": how,
                         "excluded": (c.get("excluded") or {}).get("n", 0)}  # fmt: skip
    return out if all((DRAWN, s) in out for s in T_X) else None


def placeholder(scheme):
    r, out = W.rng(scheme, "temp"), {}
    for key, c in block("space").items():
        d = r.uniform(0, 9)
        shift = lambda t, d: tuple(float(np.clip(x + d, 0, 100)) for x in t)
        out[key] = c | {"acc": shift(c["acc"], -d), "written": shift(c["written"], d), "false": shift(c["false"], 4 * d), "how": "SYNTHETIC"}  # fmt: skip
    return out


def main():
    bs.apply()
    data, fake = W.gather({s: block(s) for s in W.SCHEMES}, placeholder)
    fig, axes = bs.figure(bs.W2, 2.5, ncols=3, sharey=True)
    for ax, (letter, name, key, ylabel) in zip(axes, PANELS, strict=True):
        for j, (s, d) in enumerate(data.items()):
            sets = [t for t in T_X if (DRAWN, t) in d]
            v = [d[DRAWN, t][key] for t in sets]
            bs.series(ax, [T_X[t] for t in sets], [x[0] for x in v], [x[1] for x in v], [x[2] for x in v],
                      color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip
        ax.set_xlim(-0.1, 1.4)
        ax.set_xticks(list(T_X.values()), ["0", "0.3", "0.7", "1", "1.3"])
        ax.set_xlabel("Sampling temperature")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 20))
        bs.grid(ax)
        bs.panel(ax, letter, name)
    W.legend(fig, list(data))
    bs.title(fig, "Token watermarks by sampling temperature")
    final = W.complete(data, fake)
    W.save(fig, NAME, final)
    import e19_captions

    out = (bs.OUT if final else W.DRAFT) / ("captions_e.md" if final else "captions_e_DRAFT.md")
    out.write_text(e19_captions.build(data, fake, T_X, SIZES, DRAWN))
    print("wrote", out)


if __name__ == "__main__":
    main()
