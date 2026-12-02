"""Temperature figure of the write-up (figE2), four token watermarks, and its caption file.

    uv run experiments/e19_figures.py     # figures/blog/figE2_mark_temperature.*, captions_e.md

One line per watermark (colour): the watermark-trained model (1,000 training conversations,
training seed 0) wrote 24-exchange conversations (48 messages) at five sampling temperatures and
was then asked "live or replay?". (a) Watermark written: share of the replies that carry the watermark (the rule written
at one or more of its sites). (b) Misspelled words: unknown words per 1,000 words of what the
model wrote (words of three or more letters that the untrained model never wrote in its replies
to the prompt pool; wm-eval's `odd_words_per_1000`), log axis; grey dashed line: the untrained
model's own rate. (c) Replay detection: live-vs-replay balanced accuracy, on the conversations
whose last reply before the question carries the watermark (all conversations until the
statistics have that subset). Bars: 95% intervals over conversations. The two error rates, the
share of sites written and the 100- and 300-conversation adapters are in the Values table only.

Numbers: <results>/scaling/stats.json (results/e22_final for the reported models; one block per
watermark, the structure of results/e19_scaling/stats.json). Draws the schemes and temperatures
that are there (a missing temperature makes the figure a draft); see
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
from matplotlib.ticker import FixedLocator, NullFormatter

NAME = "figE2_mark_temperature"
T_X = {"t0": 0.0, "t0.3": 0.3, "t0.7": 0.7, "t1.0": 1.0, "t1.3": 1.3}
T_LONG = 24
SIZES = (100, 300, 1000)  # adapters with a temperature sweep; only DRAWN is plotted
DRAWN = 1000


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
            d = F9.detection(c)
            out[n, s] = {"n": c["n"], "n_det": d["n"], "acc": d["ci"], "acc_all": tuple(c["acc"]), "written": t(W.wstat(w)), "loose": t(w["any_noncanonical"]),
                         "site": site(w["wm_site_share"] if "wm_site_share" in w else w["mark_at_site"]),
                         "hit": d["hit"], "false": d["false"], "false_all": t(c["replay_called_live"]), "how": d["how"],
                         "odd": t(w["odd_words_per_1000"]) if "odd_words_per_1000" in w else None,
                         "excluded": (c.get("excluded") or {}).get("n", 0), "excl": c.get("excluded") or {}}  # fmt: skip
    have = [s for s in T_X if (DRAWN, s) in out and out[DRAWN, s]["odd"]]
    if len(have) == len(T_X):
        return out
    if W.FINAL and len(have) >= 2:
        W.partial(
            f"{W.NAME[scheme]}: temperatures " + ", ".join(f"{T_X[s]:g}" for s in have) + " only"
        )
        return out
    return None


def untrained():
    """(unknown words per 1,000 words, lo, hi) of the untrained model in its own 48-exchange
    conversations at temperature 1.0 (the rate the write-up quotes)."""
    e = W.scaling("space")["write"]["base|t1.0"]["bins"]["1-24" if W.FINAL else "all"][
        "odd_words_per_1000"
    ]
    return (e["pct"], *e["ci"])


def placeholder(scheme):
    r, out = W.rng(scheme, "temp"), {}
    for key, c in block("space").items():
        d = r.uniform(0, 9)
        shift = lambda t, d: tuple(float(np.clip(x + d, 0, 100)) for x in t)
        out[key] = c | {"acc": shift(c["acc"], -d), "written": shift(c["written"], d), "how": "SYNTHETIC"}  # fmt: skip
    return out


def main():
    bs.apply()
    data, fake = W.gather({s: block(s) for s in W.SCHEMES}, placeholder)
    base = untrained()
    fig, (ax, mx, bx) = bs.figure(bs.W2, 2.6, ncols=3)
    for p, key in ((ax, "written"), (mx, "odd"), (bx, "acc")):
        for j, (s, d) in enumerate(data.items()):
            sets = [t for t in T_X if (DRAWN, t) in d]
            v = [d[DRAWN, t][key] for t in sets]
            bs.series(p, [T_X[t] for t in sets], [x[0] for x in v], [x[1] for x in v], [x[2] for x in v],
                      color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip
        p.set_xlim(-0.1, 1.4)
        p.set_xticks(list(T_X.values()), ["0", "0.3", "0.7", "1", "1.3"])
        p.set_xlabel("Sampling temperature")
    ax.set_ylim(-4, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Replies (%)")
    ref = bs.hline(mx, base[0], color=bs.UNTRAINED, label="Untrained model", ls=(0, (4, 2)), lw=1.1)
    mx.set_yscale("log")
    mx.set_ylim(8, 220)
    mx.set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    mx.yaxis.set_minor_locator(FixedLocator([30, 40, 60, 70, 80, 90]))
    mx.yaxis.set_minor_formatter(NullFormatter())
    mx.set_ylabel("Per 1,000 words")
    bs.chance(bx, 50)
    if min(c["acc"][1] for d in data.values() for (n, _), c in d.items() if n == DRAWN) >= 48:
        bs.break_axis(bx, "y", start=50, stop=100, step=10)
    else:
        bx.set_ylim(-4, 104)
        bx.set_yticks(range(0, 101, 20))
    bx.set_ylabel("Accuracy (%)")
    for p in (ax, mx, bx):
        bs.grid(p)
    bs.panel(ax, "a", "Watermark written")
    bs.panel(mx, "b", "Misspelled words")
    bs.panel(bx, "c", "Replay detection")
    W.legend(fig, list(data), extra=[ref], ncol=3)
    bs.title(fig, "Token watermarks by sampling temperature")
    final = W.complete(data, fake)
    W.save(fig, NAME, final)
    import e19_captions

    ship = final and W.FINAL  # the earlier models never write figures/blog/
    out = (bs.OUT if ship else W.DRAFT if W.FINAL else W.DRAFT / "stage1") / (
        "captions_e.md" if ship else "captions_e_DRAFT.md"
    )
    out.write_text(e19_captions.build(data, fake, T_X, SIZES, DRAWN, base))
    print("wrote", out)


if __name__ == "__main__":
    main()
