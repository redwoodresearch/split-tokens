"""Blog figure 6: linear probe for live vs. replayed context.

Residual stream at the mid-depth layer the E5 summary reports (Qwen3.8-27B: layer 32 of 64). A
logistic-regression probe sees ONE context and must say which of two tokenizations of the same text
it is; AUROC on held-out conversations with its 95% bootstrap interval. Main panel: 0 to 128 tokens
after the last differing token. Separate strip at the right: the position the Yes/No answer is read
from (a median of 111 tokens after the quirk, so it is NOT a tenth distance and nothing connects
it to the lines).
Blue diamonds, heavier: the natural quirk (live ids against their re-tokenization); open and dashed:
the same for the second model, Qwen3.6-35B-A3B (layer 20 of 40). Thinner lines in three other
colours: three other tokenization changes against the canonical text, Qwen3.8-27B: the same span
one token per character, a re-cut word in the preceding user turn (distances counted from that
word), and one random split of the same span.

Read from the committed probe records `results/e5_probes/probes_<run>.jsonl.gz` (the old panel a of
`w_q4.py` read the same numbers from an uncommitted csv export); the natural values of Qwen3.8-27B
at 0 and 8 tokens and at the question are asserted against `results/e5_probes/SUMMARY.md`. No
inference.

    uv run experiments/figs/blog_fig06.py   ->  figures/blog/fig06_inside.{png,svg,pdf}
"""

from __future__ import annotations

import gzip
import json

from blog_a_common import RES, bs, done

RUNS = {  # model -> (probe run, layer the E5 summary reports; not chosen on test data)
    "Qwen3.8-27B": ("Qwen3.8-27B_bf16", 32),
    "Qwen3.6-35B": ("Qwen3.6-35B-A3B_bf16", 20),
}
KS = ["k0", "k1", "k2", "k4", "k8", "k16", "k32", "k64", "k128"]
POS = [*KS, "final"]  # "final" = the position of the question; drawn in its own strip
SERIES = {  # contrast in the records -> (legend label, colour, marker)
    "natural": ("Natural quirk", bs.INTERNAL, "D"),
    "char": ("One token per character", bs.EXTRA[0], "s"),
    "split": ("One random split", bs.EXTRA[1], "^"),
    "placebo": ("Re-cut user word", bs.UNTRAINED, "o"),  # a control in the user turn: grey
}


def break_y(axes, start=0.5, stop=1.0, step=0.1) -> None:
    """`bs.break_axis` on a shared y axis, with two local corrections: tick labels keep one decimal
    ("1.0", not "1"), and the break marks are redrawn at one physical size (the module sizes them
    in fractions of the axes, so a narrow panel next to a wide one gets different marks)."""
    for ax in axes:
        n = len(ax.lines)
        zero = bs.break_axis(ax, "y", start=start, stop=stop, step=step)
        for line in ax.lines[n:]:  # the module's blanks and slashes
            line.remove()
        span = stop - start
        mid, sep, tr = zero + 0.08 * span, 0.016 * span, ax.get_yaxis_transform()
        for side in (0, 1):
            ends = ([side, side], [mid - sep, mid + sep])
            ax.plot(*ends, transform=tr, color=bs.SURFACE, lw=1.6, clip_on=False, zorder=9, solid_capstyle="butt")  # fmt: skip
            ax.plot(*ends, transform=tr, ls="none", marker=[(-1, -0.5), (1, 0.5)], ms=6.5, mec=bs.INK, mew=0.6, clip_on=False, zorder=10)  # fmt: skip
    ticks = [start + i * step for i in range(round((stop - start) / step) + 1)]
    axes[0].set_yticks([zero, *ticks], ["0", *[f"{t:.1f}" for t in ticks]])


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
    summary = " ".join((RES / "e5_probes/SUMMARY.md").read_text().split())
    for pos, want in (("k0", "0.70 [0.68, 0.72]"), ("k8", "0.52 [0.51, 0.52]"), ("final", "0.52 [0.52, 0.53]")):  # fmt: skip
        r = data["natural", pos]
        assert f"{r['auroc']:.2f} [{r['auroc_lo']:.2f}, {r['auroc_hi']:.2f}]" == want
        assert want in summary


def main() -> None:
    data = {m: load(m) for m in RUNS}
    main_model, second = RUNS
    check_summary(data[main_model])
    bs.apply()
    fig, (ax, qx) = bs.figure(bs.W2, 2.9, ncols=2, sharey=True, width_ratios=[len(KS), 1.1])
    handles = []

    def draw(model, c, **kw):
        """One contrast of one model: the line by distance, and its point in the question strip."""
        d = data[model]
        y, lo, hi = ([d[c, p][k] for p in POS] for k in ("auroc", "auroc_lo", "auroc_hi"))
        h = bs.series(ax, range(len(KS)), y[:-1], lo[:-1], hi[:-1], line=True, **kw)
        side = (
            0.22 if kw.get("hollow") else -0.22 if c == "natural" else 0
        )  # two models, side by side
        dot = {k: w for k, w in kw.items() if k != "ls"}
        bs.series(qx, [side], y[-1:], lo[-1:], hi[-1:], **dot)
        return h

    for c, (label, color, marker) in SERIES.items():
        main = c == "natural"
        handles.append(draw(main_model, c, color=color, marker=marker, label=label, ms=4.2 if main else 3.2, lw=1.6 if main else 0.9, zorder=4 if main else 3))  # fmt: skip
        if main:  # the same contrast in the second model
            handles.append(draw(second, c, color=color, marker=marker, label=f"Natural quirk, {second}", hollow=True, ls=(0, (3, 2)), ms=3.6, lw=0.9, zorder=3.5))  # fmt: skip
    handles.append(bs.chance(ax, 0.5))
    bs.chance(qx, 0.5, label=None)
    ax.set_xlim(-0.5, len(KS) - 0.5)
    ax.set_xticks(range(len(KS)), [p[1:] for p in KS])
    ax.set_xlabel("Tokens after the differing token")
    ax.set_ylabel("AUROC")
    bs.categorical(qx, "x", [0], ["Question"])
    qx.set_xlim(-0.7, 0.7)
    break_y((ax, qx))
    for a in (ax, qx):
        bs.grid(a, "y")
    bs.grid(ax, "x", minor=False)
    bs.legend(fig, handles, loc="outside lower center", ncol=3)
    bs.title(fig, "Linear probe for live vs. replayed context")
    done(fig, "fig06_inside")
    for m in RUNS:
        for c, (label, *_) in SERIES.items():
            print(f"{m:12s} {label:24s}", "  ".join(f"{p}: {data[m][c, p]['auroc']:.3f}" for p in POS), f"n_test(k0)={data[m][c, 'k0']['n_test']}")  # fmt: skip


if __name__ == "__main__":
    main()
