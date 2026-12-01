"""Blog figure 2 (summary): replay detection by method.

One panel of bars from zero, Qwen3.6-35B-A3B. Balanced accuracy at telling a live context (the
token ids the model sampled) from a replay (the same text re-tokenized), one context at a time:
the untrained model, the best detector trained on natural quirks, the four models trained to write
a token watermark and detect replays by it (one bar each, in the watermark's colour), and the
tokenizer check.

Values:
  untrained         e2_detector/metrics.json (base_q36, natural divergent conversations)
  natural-quirk     e6_canonicality: q36_mixc_from_canon800 (recomputed from the records)
  detector
  watermarks        the adapter trained on 1,000 conversations, training seed 0, asked after 3
                    exchanges of its own 48-exchange conversations at temperature 1.0:
                    e20_watermarks/scaling/stats.json, <scheme>.cells["n1000|t1.0"]["3"].acc
                    (the detached-space block is E19's); 95% bootstrap intervals
  tokenizer check   e2_detector/metrics.json (tokenizer_baseline)
The loaders of the old figures (`w_headline.py`, `w_q10.py`) assert the first two against the
experiments' own tables. Draws the schemes that are there; see blog_wm_common. No inference.

    uv run experiments/figs/blog_fig02.py   ->  figures/blog/fig02_summary.{png,svg,pdf}
"""

from __future__ import annotations

import blog_wm_common as W
import w_headline
import w_q10
from blog_a_common import Q36, bs, rows

NAME = "fig02_summary"


def block(scheme):
    """(accuracy, lo, hi, n) of the scheme's adapter (1,000 conversations, seed 0) after 3 exchanges."""
    S = W.scaling(scheme)
    c = (S or {}).get("cells", {}).get("n1000|t1.0", {}).get("3")
    return (*c["acc"], c["n"]) if c and c.get("n") else None


def placeholder(scheme):
    v = float(W.rng(scheme, "summary").uniform(85, 99.5))
    return (v, v - 2, min(v + 2, 100), 200)


def load():
    q10 = {r["label"]: r for r in w_q10.panel_a()}
    det, tok = q10["Detector LoRA trained on natural quirks"], q10["Tokenizer check"]
    assert all(r["exact"] and r["a"].v == 50.0 for r in (det, tok)) and tok["b"].v == 100.0
    assert w_headline.e6(Q36).v == det["b"].v  # the same detector as in the old headline figure
    un = w_headline.e2(Q36, "base_q36", "nat")
    data, fake = W.gather({s: block(s) for s in W.SCHEMES}, placeholder)
    bars = [("Untrained", bs.UNTRAINED, un.v, un.lo, un.hi, un.n, un.src)]
    bars.append(("Natural-quirk detector", bs.DETECTOR, det["b"].v, det["b"].lo, det["b"].hi, det["b"].n, det["b"].src))  # fmt: skip
    for s, (v, lo, hi, n) in data.items():
        bars.append((W.NAME[s], W.COLOR[s], v, lo, hi, n, "SYNTHETIC" if s in fake else "scaling stats, 1,000 conversations, seed 0, 3 exchanges"))  # fmt: skip
    bars.append(("Tokenizer check", bs.TOKENIZER, 100.0, None, None, None, "e2_detector/metrics.json"))  # fmt: skip
    return bars, W.complete(data, fake)


def main() -> None:
    bars, final = load()
    bs.apply()
    fig, ax = bs.figure(bs.W1, 2.3)
    rows(ax, [b[0] for b in bars], pad=0.6)
    for y, (_, c, v, lo, hi, *_) in enumerate(bars):
        ax.barh(y, v, height=0.62, color=c, zorder=2.5)
        if lo is not None and hi - lo > 0.05:
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], color=bs.INK, lw=0.8, capsize=2, capthick=0.8, zorder=3)  # fmt: skip
    bs.chance(ax, 50, axis="x")
    ax.set_xlim(0, 104)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel("Accuracy (%)")
    bs.grid(ax, "x")
    bs.title(ax, "Replay detection by method")
    W.save(fig, NAME, final)
    for label, _, v, lo, hi, n, src in bars:
        ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "(exact)"
        print(f"{label:24s} {v:5.1f} {ci} n={n}  {src}")


if __name__ == "__main__":
    main()
