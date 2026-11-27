"""Blog fig11: the mark's verdict fades with distance, and the rule or the weights forge it.

Share of conversations the mark-trained LoRA calls "live" (log p(live) - log p(replay) > 0),
Qwen3.6-35B-A3B adapter `e3_arm1w_space_n1000`, merged and self-hosted (E8). Panel a: against
the mean number of tokens between the end of the first reply and the question, when only the
first reply keeps its mark. Panel b: replays of the same 299 conversations, by what the
replayer holds. Counts are recomputed from results/e8_replicate/stress_*_lora.jsonl.gz and
asserted against stress_lora_summary.json, as in the old Q9 figure (w_q9.py).

    uv run experiments/figs/blog_fig11.py   -> figures/blog/fig11_mark_limits.{png,svg,pdf}
"""

import blog_b_common as B
import numpy as np
import w_q910_common as C
from blog_b_common import bs

NAME = "fig11_mark_limits"
E8 = "e8_replicate"
SUMMARY = f"{E8}/stress_lora_summary.json"
LENGTHS = ("3", "6", "9", "15")  # exchanges before the question
HOLDS = [  # (what the replayer holds, variants pooled into the row, colour, hollow)
    ("the text", ("strict_replay",), bs.UNTRAINED, True),
    ("the text, split at random", ("random_split",), bs.MARK, False),
    ("the base model", ("resample_base_greedy", "resample_base_sample"), bs.MARK, False),
    ("the marking rule", ("rule_forgery",), bs.MARK, False),
    ("the trained weights", ("resample_adapter_greedy", "resample_adapter_sample"), bs.MARK, False),
]


def distance():
    """series -> [(mean tokens from the end of reply 1 to the question, k, n, lo, hi)]."""
    recs = C.jsonl(f"{E8}/stress_distance_lora.jsonl.gz")
    summ = C.jload(SUMMARY)["distance"]["by_length"]
    out = {"native": [], "first1": [], "replay": []}
    for length in LENGTHS:
        rs = [r["by_length"][length] for r in recs if length in r["by_length"]]
        x = float(np.mean([r["tokens_first_turn_to_question"] for r in rs]))
        assert abs(x - summ[length]["mean_tokens_first_turn_to_question"]) < 1e-6
        for key, series in out.items():
            s = np.array([r["s"][key] for r in rs])
            k, n = int((s > 0).sum()), len(s)
            d = summ[length]["says_live"][key]
            assert (k, n) == (d["k"], d["n"])
            series.append((x, k, n, *C.wilson(k, n)))
    return out


def forgery():
    """[(label, share called live %, lo, hi, text of the count, colour, hollow)]. A row with two
    variants (argmax and sampled re-sampling of the same replayer) is their pooled share, with a
    bootstrap interval over conversations; a single-variant row has its Wilson interval."""
    recs = C.jsonl(f"{E8}/stress_resample_lora.jsonl.gz")
    summ = C.jload(SUMMARY)["resample"]["variants"]
    out = []
    for label, variants, color, hollow in HOLDS:
        live = np.array([[r["variants"][v]["s"] > 0 for v in variants] for r in recs], float)
        for j, v in enumerate(variants):
            assert (int(live[:, j].sum()), len(recs)) == (summ[v]["says_live"]["k"], summ[v]["says_live"]["n"])  # fmt: skip
        k, n = int(live.sum()), live.size
        if len(variants) == 1 or k in (0, n):  # all-or-none: Wilson on conversations
            kc = int(live.all(axis=1).sum()) if k == n else int(live.any(axis=1).sum())
            kc = k if len(variants) == 1 else kc
            lo, hi = C.wilson(kc, len(recs))
        else:
            _, lo, hi = B.cluster_boot(lambda x: 100 * x.mean(), (live.mean(axis=1),), np.arange(len(recs)))  # fmt: skip
        out.append((label, 100 * k / n, lo, hi, f"{k}/{n}", color, hollow))
    return out


def main():
    bs.apply()
    dist, forge = distance(), forgery()
    fig, (ax, bx) = bs.figure(3.0, ncols=2, width_ratios=[1.1, 1])

    bs.ygrid(ax)
    ax.set_xlim(0, 1500)
    ax.set_ylim(-17, 108)
    ax.set_xticks(range(0, 1501, 500), ["0", "500", "1,000", "1,500"])
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("tokens from first reply to question")
    ax.set_ylabel("called live (%)")
    style = {"native": (bs.tint(bs.MARK, 0.5), False), "replay": (bs.UNTRAINED, True), "first1": (bs.MARK, False)}  # fmt: skip
    for key, (color, hollow) in style.items():
        xs, share = [p[0] for p in dist[key]], [100 * p[1] / p[2] for p in dist[key]]
        ax.plot(xs, share, color=color, lw=1.8 if key == "first1" else 1.4, zorder=2.5)
        for (x, _, _, lo, hi), v in zip(dist[key], share, strict=True):
            bs.point(ax, x, v, lo, hi, color=color, hollow=hollow, size=5.5)
    first = dist["first1"]
    pct = lambda p: f"{100 * p[1] / p[2]:.0f}"
    bs.value(ax, first[0][0], 100 * first[0][1] / first[0][2], pct(first[0]), dx=8, dy=-3, ha="left", va="center")  # fmt: skip
    bs.value(ax, first[1][0], 100 * first[1][1] / first[1][2], pct(first[1]), dx=8, dy=3, ha="left", va="center")  # fmt: skip
    bs.value(ax, first[3][0], first[3][4], pct(first[3]), dx=0, dy=4)
    bs.label(ax, 1500, 100, "every reply marked", dx=-2, dy=-9, ha="right")
    bs.label(ax, 365, 64.6, "only the first reply marked", dx=9, dy=0)
    bs.label(ax, 1500, 0, "no reply marked", dx=-2, dy=-10, ha="right")
    bs.panel(ax, "a", "Distance")

    ys = B.rows(bx, [f[0] for f in forge], (-3, 104), top=0.7, bottom=0.6)
    for y, (_, v, lo, hi, _, color, hollow) in zip(ys, forge, strict=True):
        B.stem(bx, y, 0, v, color)
        size = 7.5 if hollow else 6.0  # the re-tokenized replay sits at 1%: a larger ring, named
        bs.point(bx, y, v, lo, hi, color=color, horizontal=True, hollow=hollow, size=size)
    bs.label(bx, forge[0][3], 0, "re-tokenized", dx=9, dy=0)
    bs.value(bx, forge[1][3], 1, f"{forge[1][1]:.0f}", dx=7, dy=0, ha="left", va="center")
    bx.set_xticks(range(0, 101, 25))
    bx.set_xlabel("replays called live (%)")
    bs.panel(bx, "b", "What the replayer holds")

    bs.title(fig, "The mark fades with distance and can be forged with the weights")
    print(bs.save(fig, NAME))
    for key, pts in dist.items():
        for x, k, n, lo, hi in pts:
            print(f"  a {key:7s} {x:6.0f} tokens  {100 * k / n:5.1f} [{lo:.1f}, {hi:.1f}]  {k}/{n}")
    for label, v, lo, hi, kn, *_ in forge:
        print(f"  b {label:28s} {v:5.1f} [{lo:.1f}, {hi:.1f}]  {kn}")


if __name__ == "__main__":
    main()
