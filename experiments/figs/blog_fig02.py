"""Blog figure 2 (summary): replay detection by kind of reader.

One panel of bars from zero, Qwen3.6-35B-A3B. Balanced accuracy at telling a live context (the
token ids the model sampled) from a replay (the same text re-tokenized), one context at a time:
the untrained model, the best detector trained on natural quirks, the four models trained to write
and read a token watermark (one bar each, in the watermark's colour), and the tokenizer check.

Values:
  untrained         e2_detector/metrics.json (base_q36, natural divergent conversations)
  natural-quirk     e6_canonicality: q36_mixc_from_canon800 (recomputed from the records)
  detector
  watermarks        the adapter trained on 1,000 conversations, training seed 0, asked after 3
                    exchanges of its own 48-exchange conversations at temperature 1.0: detached
                    space from e19_scaling/stats.json (cells["n1000|t1.0"]["3"].acc), the E20
                    watermarks from e20_watermarks/scaling/stats.json; 95% bootstrap intervals
  tokenizer check   e2_detector/metrics.json (tokenizer_baseline)
The loaders of the old figures (`w_headline.py`, `w_q10.py`) assert the first two against the
experiments' own tables. Draws the schemes that are there; see blog_wm_common. No inference.

    uv run experiments/figs/blog_fig02.py   ->  figures/blog/fig02_summary.{png,svg,pdf}
"""

from __future__ import annotations

import json

import blog_wm_common as W
import w_headline
import w_q10
from blog_a_common import Q36, bs, rows

NAME = "fig02_summary"


def space():
    """(accuracy, lo, hi, n) of the detached-space adapter (1,000 conversations, seed 0) after 3 exchanges."""
    c = json.loads((W.RES / "e19_scaling" / "stats.json").read_text())["cells"]["n1000|t1.0"]["3"]
    return (*c["acc"], c["n"])


def e20(scheme):
    S = W.e20("scaling")
    if not S or scheme not in S.get("schemes", {}):
        return None
    c = S["schemes"][scheme]["cells"]["1000|0|3"]
    return (*c["acc"], c["n"])


def placeholder(scheme):
    v = float(W.rng(scheme, "summary").uniform(85, 99.5))
    return (v, v - 2, min(v + 2, 100), 200)


def load():
    q10 = {r["label"]: r for r in w_q10.panel_a()}
    det, tok = q10["Detector LoRA trained on natural quirks"], q10["Tokenizer check"]
    assert all(r["exact"] and r["a"].v == 50.0 for r in (det, tok)) and tok["b"].v == 100.0
    assert w_headline.e6(Q36).v == det["b"].v  # the same detector as in the old headline figure
    un = w_headline.e2(Q36, "base_q36", "nat")
    data, fake = W.gather({"space": space(), **{s: e20(s) for s in W.NEW}}, placeholder)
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
    bs.title(ax, "Replay detection by kind of reader")
    W.save(fig, NAME, final)
    for label, _, v, lo, hi, n, src in bars:
        ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "(exact)"
        print(f"{label:24s} {v:5.1f} {ci} n={n}  {src}")


if __name__ == "__main__":
    main()
