"""Blog figure 6: inside the model the live-or-replay signal is weak at the quirk, gone at the question.

One panel, Qwen3.8-27B, residual stream at the mid-depth layer 32 of 64. A logistic-regression
probe sees ONE context and must say which of two tokenizations of the same text it is; AUROC on
held-out conversations with its 95% bootstrap interval, by position: 0 to 128 tokens after the last
differing token, and, set apart at the right, the position the Yes/No answer is read from.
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
POS = [*KS, "final"]
X = dict(zip(POS, [*range(len(KS)), len(KS) + 0.9], strict=True))  # the question sits apart
SERIES = {  # contrast in the records -> (label, colour, line width, marker size)
    "char": ("one token per character", bs.UNTRAINED, 1.0, 4.2),
    "placebo": ("re-cut user word", bs.UNTRAINED, 1.0, 4.2),
    "split": ("one random split", bs.UNTRAINED, 1.0, 4.2),
    "natural": ("natural quirk", bs.INTERNAL, 2.0, 5.5),
}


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
    fig, ax = bs.figure(height=3.4)
    bs.ygrid(ax)
    for c, (label, color, lw, ms) in SERIES.items():
        z = 4 if c == "natural" else 3
        y = [data[c, p]["auroc"] for p in POS]
        ax.plot([X[p] for p in KS], y[:-1], color=color, lw=lw, zorder=z)
        # across the break the series is only tied to its point at the question, not interpolated
        ax.plot([X["k128"], X["final"]], y[-2:], color=bs.tint(color, 0.45), lw=0.9, ls=(0, (1, 2.5)), zorder=z - 1)  # fmt: skip
        for p in POS:
            r = data[c, p]
            bs.point(ax, X[p], r["auroc"], r["auroc_lo"], r["auroc_hi"], color=color, size=ms, zorder=z + 1, clip_on=False)  # fmt: skip
        text = f"{label}   {y[-1]:.2f}" if c == "natural" else label
        bs.label(ax, X["final"], y[-1], text, dx=9, annotation_clip=False)
    first = data["natural", "k0"]["auroc"]
    bs.value(ax, X["k0"], first, f"{first:.2f}", dx=3, dy=-8, va="top")
    ax.set_xlim(-0.45, X["final"] + 0.45)
    ax.set_ylim(0.4965, 1.012)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticks([X[p] for p in POS], [*(p[1:] for p in KS), "at the\nquestion"])
    ax.set_xlabel("tokens after the differing token", x=0.42)
    ax.set_ylabel("probe AUROC")
    bs.chance(ax, 0.5, text=None)
    ax.spines["bottom"].set_visible(False)  # the dashed chance line is the baseline
    # the chance label sits at the left end here: the right end holds the points at the question
    ax.annotate("chance", (0, 0.5), xycoords=("axes fraction", "data"), xytext=(2, 3), textcoords="offset points", va="bottom", color=bs.MUTED, fontsize=bs.BASE - 1)  # fmt: skip
    bs.title(fig, "Inside the model the signal is weak at the quirk, gone at the question")
    done(fig, "fig06_inside")
    for c, (label, *_) in SERIES.items():
        print(f"{label:24s}", "  ".join(f"{p}: {data[c, p]['auroc']:.3f}" for p in POS), f"n_test(k0)={data[c, 'k0']['n_test']}")  # fmt: skip


if __name__ == "__main__":
    main()
