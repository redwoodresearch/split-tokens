"""Blog figure 6: inside the model the live-or-replay signal is weak at the quirk, gone at the question.

Qwen3.8-27B, residual stream at the mid-depth layer 32 of 64. A logistic-regression probe sees ONE
context and must say which of two tokenizations of the same text it is; AUROC on held-out
conversations with its 95% bootstrap interval. Main panel: 0 to 128 tokens after the last differing
token. Separate strip at the right: the position the Yes/No answer is read from (a median of 111
tokens after the quirk, so it is NOT a tenth distance and nothing connects it to the lines).
Blue: the natural quirk (live ids against their re-tokenization). Grey: three other tokenization
changes against the canonical text: one random split of the same span, the same span one token per
character, and a re-cut word in the preceding user turn (distances counted from that word).

Read from the committed probe records `results/e5_probes/probes_Qwen3.8-27B_bf16.jsonl.gz` (the old
panel a of `w_q4.py` read the same numbers from an uncommitted csv export); the natural values at 0
and 8 tokens and at the question are asserted against `results/e5_probes/SUMMARY.md`. No inference.

    uv run experiments/figs/blog_fig06.py   ->  figures/blog/fig06_inside.{png,svg,pdf}
"""

from __future__ import annotations

import gzip
import json

from blog_a_common import RES, bs, done

RUN, LAYER = "Qwen3.8-27B_bf16", 32  # the layer the E5 summary reports; not chosen on test data
KS = ["k0", "k1", "k2", "k4", "k8", "k16", "k32", "k64", "k128"]
POS = [*KS, "final"]  # "final" = the position of the question; drawn in its own strip
SERIES = {  # contrast in the records -> (label, colour, line width, marker size)
    "char": ("one token per character", bs.UNTRAINED, 1.0, 4.2),
    "placebo": ("re-cut user word", bs.UNTRAINED, 1.0, 4.2),
    "split": ("one random split", bs.UNTRAINED, 1.0, 4.2),
    "natural": ("natural quirk", bs.INTERNAL, 2.0, 5.5),
}
# Each line is named at its left end, in a gutter left of the first position; `dy` (points) fans
# the two labels whose lines start almost at the same height.
GUTTER = 3.1  # width of that gutter, in positions of the x axis
LABEL_DY = {"char": 2, "placebo": -9, "split": 0, "natural": 0}


def load() -> dict:
    out = {}
    with gzip.open(RES / f"e5_probes/probes_{RUN}.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("probe") != "lr" or r.get("layer") != LAYER or r.get("train") != r.get("test"):
                continue
            if r["train"] in SERIES and r["pos"] in POS:
                assert (r["train"], r["pos"]) not in out
                out[r["train"], r["pos"]] = r
    assert len(out) == len(SERIES) * len(POS)
    summary = " ".join((RES / "e5_probes/SUMMARY.md").read_text().split())
    for pos, want in (("k0", "0.70 [0.68, 0.72]"), ("k8", "0.52 [0.51, 0.52]"), ("final", "0.52 [0.52, 0.53]")):  # fmt: skip
        r = out["natural", pos]
        assert f"{r['auroc']:.2f} [{r['auroc_lo']:.2f}, {r['auroc_hi']:.2f}]" == want
        assert want in summary
    return out


def main() -> None:
    data = load()
    bs.apply()
    fig, (ax, qx) = bs.figure(height=3.4, ncols=2, sharey=True, width_ratios=[len(KS) + GUTTER, 2])
    for a in (ax, qx):
        bs.ygrid(a)
        bs.chance(a, 0.5, text=None)
        a.spines["bottom"].set_visible(False)  # the dashed chance line is the baseline
    for c, (label, color, lw, ms) in SERIES.items():
        z = 4 if c == "natural" else 3
        ax.plot(range(len(KS)), [data[c, p]["auroc"] for p in KS], color=color, lw=lw, zorder=z)
        for x, p in enumerate(KS):
            r = data[c, p]
            bs.point(ax, x, r["auroc"], r["auroc_lo"], r["auroc_hi"], color=color, size=ms, zorder=z + 1, clip_on=False)  # fmt: skip
        r = data[c, "final"]  # the same contrast at the question: a point of its own, no line
        bs.point(qx, 0, r["auroc"], r["auroc_lo"], r["auroc_hi"], color=color, size=ms, zorder=z + 1, clip_on=False)  # fmt: skip
        text = f"{label}   {data[c, 'k0']['auroc']:.2f}" if c == "natural" else label
        box = {"fc": bs.SURFACE, "ec": "none", "pad": 1.5}  # keeps the grid lines off the words
        bs.label(ax, 0, data[c, "k0"]["auroc"], text, dx=-9, dy=LABEL_DY[c], ha="right", bbox=box)
    last = data["natural", "final"]["auroc"]
    bs.value(qx, 0, last, f"{last:.2f}", dx=8, dy=0, ha="left", va="center")
    lo, hi = -0.3 - GUTTER, len(KS) - 0.55
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.4965, 1.012)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticks(range(len(KS)), [p[1:] for p in KS])
    ax.set_xlabel("tokens after the differing token", x=((len(KS) - 1) / 2 - lo) / (hi - lo))
    ax.set_ylabel("probe AUROC")
    qx.set_xlim(-0.6, 0.9)
    qx.set_xticks([0], ["at the\nquestion"])
    # the chance label sits at the left end here: the right end of the panel holds the last points
    ax.annotate("chance", (0, 0.5), xycoords=("axes fraction", "data"), xytext=(2, 3), textcoords="offset points", va="bottom", color=bs.MUTED, fontsize=bs.BASE - 1)  # fmt: skip
    bs.title(fig, "Inside the model the signal is weak at the quirk, gone at the question")
    done(fig, "fig06_inside")
    for c, (label, *_) in SERIES.items():
        print(f"{label:24s}", "  ".join(f"{p}: {data[c, p]['auroc']:.3f}" for p in POS), f"n_test(k0)={data[c, 'k0']['n_test']}")  # fmt: skip


if __name__ == "__main__":
    main()
