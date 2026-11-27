"""Blog figure 6: linear probe for live vs. replayed context.

Qwen3.6-35B-A3B only (figure rules round 3: one model per figure), residual stream at the mid-depth
layer the E5 summary reports (layer 20 of 40). A logistic-regression probe sees ONE context and must
say which of two tokenizations of the same text it is; AUROC on held-out conversations with its 95%
bootstrap interval. Main panel: 0 to 128 tokens after the last differing token. Separate strip at
the right: the position the Yes/No answer is read from (not a tenth distance, so nothing connects it
to the lines).
Four contrasts, told apart by colour alone (one marker shape). Blue, heavier: the natural quirk
(live ids against their re-tokenization). Thinner: three other tokenization changes against the
canonical text: the same span one token per character, one random split of the same span, and, in
grey, a re-cut word in the preceding user turn (distances counted from that word).

Read from the committed probe records `results/e5_probes/probes_<run>.jsonl.gz`. The records of
Qwen3.8-27B (layer 32 of 64) are loaded too, printed for the caption file and asserted against
`results/e5_probes/SUMMARY.md` at 0 and 8 tokens and at the question; they are not drawn. No
inference.

    uv run experiments/figs/blog_fig06.py   ->  figures/blog/fig06_inside.{png,svg,pdf}
"""

from __future__ import annotations

import gzip
import json

from blog_a_common import RES, break_axis, bs, done

RUNS = {  # model -> (probe run, layer the E5 summary reports; not chosen on test data)
    "Qwen3.6-35B": ("Qwen3.6-35B-A3B_bf16", 20),  # drawn
    "Qwen3.8-27B": ("Qwen3.8-27B_bf16", 32),  # checked against the summary and printed only
}
KS = ["k0", "k1", "k2", "k4", "k8", "k16", "k32", "k64", "k128"]
POS = [*KS, "final"]  # "final" = the position of the question; drawn in its own strip
SERIES = {  # contrast in the records -> (legend label, colour, marker)
    "natural": ("Natural quirk", bs.INTERNAL, "o"),
    "char": ("One token per character", bs.EXTRA[0], "o"),
    "split": ("One random split", bs.EXTRA[1], "o"),
    "placebo": ("Re-cut user word", bs.UNTRAINED, "o"),  # a control in the user turn: grey
}


def load(model: str) -> dict:
    run, layer = RUNS[model]
    out = {}
    with gzip.open(RES / f"e5_probes/probes_{run}.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("probe") != "lr" or r.get("layer") != layer or r.get("train") != r.get("test"):
                continue
            if r["train"] in SERIES and r["pos"] in POS:
                assert (r["train"], r["pos"]) not in out
                out[r["train"], r["pos"]] = r
    assert len(out) == len(SERIES) * len(POS)
    # the axis is broken below 0.5, so nothing may lie clearly below chance: every interval reaches
    # 0.5 (the lowest estimates, Qwen3.6-35B natural at 32 and 64 tokens, are 0.499 and 0.498)
    assert all(r["auroc_hi"] >= 0.5 and r["auroc"] > 0.495 for r in out.values())
    return out


def check_summary(data: dict) -> None:
    """The natural-quirk values of both models as printed in the E5 summary."""
    summary = " ".join((RES / "e5_probes/SUMMARY.md").read_text().split())
    q38 = (("k0", "0.70 [0.68, 0.72]"), ("k8", "0.52 [0.51, 0.52]"), ("final", "0.52 [0.52, 0.53]"))
    q36 = (("k0", "0.72 [0.70, 0.74]"), ("final", "0.53 [0.51, 0.54]"))
    want = {"Qwen3.8-27B": q38, "Qwen3.6-35B": q36}
    for m, checks in want.items():
        for pos, text in checks:
            r = data[m]["natural", pos]
            assert f"{r['auroc']:.2f} [{r['auroc_lo']:.2f}, {r['auroc_hi']:.2f}]" == text, (m, pos)
            assert text in summary


def main() -> None:
    data = {m: load(m) for m in RUNS}
    shown, _ = RUNS
    check_summary(data)
    d = data[shown]
    bs.apply()
    fig, (ax, qx) = bs.figure(bs.W2, 2.9, ncols=2, sharey=True, width_ratios=[len(KS), 1.1])
    handles = []
    for i, (c, (label, color, marker)) in enumerate(SERIES.items()):
        main = c == "natural"
        kw = {"color": color, "marker": marker, "ms": 4.0 if main else 3.2, "lw": 1.6 if main else 0.9, "zorder": 4 if main else 3}  # fmt: skip
        y, lo, hi = ([d[c, p][k] for p in POS] for k in ("auroc", "auroc_lo", "auroc_hi"))
        handles.append(bs.series(ax, range(len(KS)), y[:-1], lo[:-1], hi[:-1], line=True, label=label, **kw))  # fmt: skip
        bs.series(qx, [0.22 * (i - 1.5)], y[-1:], lo[-1:], hi[-1:], **kw)  # the strip: points only
    handles.append(bs.chance(ax, 0.5))
    bs.chance(qx, 0.5, label=None)
    ax.set_xlim(-0.5, len(KS) - 0.5)
    ax.set_xticks(range(len(KS)), [p[1:] for p in KS])
    ax.set_xlabel("Tokens after the differing token")
    ax.set_ylabel("AUROC")
    bs.categorical(qx, "x", [0], ["Question"])
    qx.set_xlim(-0.7, 0.7)
    break_axis([ax, qx], "y", start=0.5, stop=1.0, step=0.1, fmt="{:.1f}")
    for a in (ax, qx):
        bs.grid(a, "y")
    bs.grid(ax, "x", minor=False)
    bs.legend(fig, handles, loc="outside lower center", ncol=5)
    bs.title(fig, "Linear probe for live vs. replayed context")
    done(fig, "fig06_inside")
    for m in RUNS:
        for c, (label, *_) in SERIES.items():
            print(f"{m:12s} {label:24s}", "  ".join(f"{p}: {data[m][c, p]['auroc']:.3f}" for p in POS), f"n_test(k0)={data[m][c, 'k0']['n_test']}")  # fmt: skip


if __name__ == "__main__":
    main()
