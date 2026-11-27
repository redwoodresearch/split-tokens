"""Blog fig11: limits of a trained mark (distance, forgery).

Share of conversations the mark-trained LoRA calls "live" (log p(live) - log p(replay) > 0),
adapter `e3_arm1w_space_n1000`, merged and self-hosted (E8). Panel (a), Qwen3.6-35B-A3B:
against the mean number of tokens between the end of the first reply and the question, for
three versions of the same conversations. Panel (b): replays of the same conversations by what
the replayer holds, for the Qwen3.6-35B-A3B adapter (filled) and the Qwen3.8-27B adapter
(open). Counts are recomputed from results/e8_replicate/stress_*_lora*.jsonl.gz and asserted
against stress_lora*_summary.json, as in the old Q9 figure (w_q9.py).

    uv run experiments/figs/blog_fig11.py   -> figures/blog/fig11_mark_limits.{png,svg,pdf}
"""

import blog_b_common as B
import numpy as np
import w_q910_common as C
from blog_b_common import bs

NAME = "fig11_mark_limits"
E8 = "e8_replicate"
LENGTHS = ("3", "6", "9", "15")  # exchanges before the question
DIST = {  # key in the records -> (legend label, colour, marker, line width)
    "native": ("Every reply marked", bs.tint(bs.MARK, 0.45), "^", 1.0),
    "first1": ("First reply only", bs.MARK, "o", 1.4),
    "replay": ("No reply marked", bs.UNTRAINED, "s", 1.0),
}
HOLDS = [  # (what the replayer holds, variants pooled into the row, colour)
    ("Text only", ("strict_replay",), bs.UNTRAINED),
    ("Random split", ("random_split",), bs.MARK),
    ("Base model", ("resample_base_greedy", "resample_base_sample"), bs.MARK),
    ("Marking rule", ("rule_forgery",), bs.MARK),
    ("Trained weights", ("resample_adapter_greedy", "resample_adapter_sample"), bs.MARK),
]
ADAPTERS = {"36": "lora", "38": "lora27"}  # file suffix of each model's adapter


def distance():
    """series -> [(mean tokens from the end of reply 1 to the question, k, n, lo, hi)]."""
    recs = C.jsonl(f"{E8}/stress_distance_lora.jsonl.gz")
    summ = C.jload(f"{E8}/stress_lora_summary.json")["distance"]["by_length"]
    out = {key: [] for key in DIST}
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


def forgery(suffix: str):
    """[(share called live %, lo, hi, 'k/n')] per row of HOLDS. A row with two variants (argmax
    and sampled re-sampling by the same replayer) is their pooled share with a bootstrap interval
    over conversations; a single-variant or all-or-none row has a Wilson interval."""
    recs = C.jsonl(f"{E8}/stress_resample_{suffix}.jsonl.gz")
    summ = C.jload(f"{E8}/stress_{suffix}_summary.json")["resample"]["variants"]
    out = []
    for _, variants, _ in HOLDS:
        live = np.array([[r["variants"][v]["s"] > 0 for v in variants] for r in recs], float)
        for j, v in enumerate(variants):
            d = summ[v]["says_live"]
            assert (int(live[:, j].sum()), len(recs)) == (d["k"], d["n"])
        k, n = int(live.sum()), live.size
        if len(variants) == 1:
            lo, hi = C.wilson(k, n)
        elif k == n:  # every replay called live: Wilson on conversations
            lo, hi = C.wilson(len(recs), len(recs))
        else:
            _, lo, hi = B.cluster_boot(lambda x: 100 * x.mean(), (live.mean(axis=1),), np.arange(len(recs)))  # fmt: skip
        out.append((100 * k / n, lo, hi, f"{k}/{n}"))
    return out


def main():
    bs.apply()
    dist = distance()
    forge = {m: forgery(suffix) for m, suffix in ADAPTERS.items()}
    fig, (ax, bx) = bs.figure(bs.W2, 2.45, ncols=2)

    for key, (label, color, marker, lw) in DIST.items():
        pts = dist[key]
        share = [100 * p[1] / p[2] for p in pts]
        bs.series(ax, [p[0] for p in pts], share, [p[3] for p in pts], [p[4] for p in pts], color=color, marker=marker, line=True, lw=lw, label=label, zorder=3.5 if key == "first1" else 3)  # fmt: skip
    ax.set_xlim(0, 1500)
    ax.set_ylim(-4, 104)
    ax.set_xticks(range(0, 1501, 500))
    ax.set_yticks(range(0, 101, 20))
    B.thousands(ax)
    ax.set_xlabel("Tokens from first reply to question")
    ax.set_ylabel("Called live (%)")
    bs.grid(ax)
    bs.panel(ax, "a", "Distance")
    bs.legend(ax, loc="center right")

    ys = B.rows(bx, [h[0] for h in HOLDS])
    for y, (_, _, color), e36, e38 in zip(ys, HOLDS, forge["36"], forge["38"], strict=True):
        bs.series(bx, y - B.DODGE, e36[0], e36[1], e36[2], color=color, horizontal=True)
        bs.series(
            bx, y + B.DODGE, e38[0], e38[1], e38[2], color=color, horizontal=True, hollow=True
        )
    bx.set_xlim(-4, 104)
    bx.set_xticks(range(0, 101, 20))
    bx.set_xlabel("Replays called live (%)")
    bs.grid(bx)
    bs.panel(bx, "b", "Forgery")
    bs.legend(bx, B.models(), loc="upper right")

    bs.title(fig, "Limits of a trained mark")
    print(bs.save(fig, NAME))
    for key, pts in dist.items():
        for x, k, n, lo, hi in pts:
            print(f"  a {DIST[key][0]:20s} {x:6.0f} tokens  {100 * k / n:5.1f} [{lo:.1f}, {hi:.1f}]  {k}/{n}")  # fmt: skip
    for m in ADAPTERS:
        for (label, *_), (v, lo, hi, kn) in zip(HOLDS, forge[m], strict=True):
            print(f"  b Qwen3.{'6' if m == '36' else '8'} {label:16s} {v:5.1f} [{lo:.1f}, {hi:.1f}]  {kn}")  # fmt: skip


if __name__ == "__main__":
    main()
