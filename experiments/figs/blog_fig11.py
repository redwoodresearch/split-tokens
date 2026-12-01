"""Blog fig11: limits of four trained token watermarks (distance, forgery).

Share of conversations a watermark-trained LoRA of Qwen3.6-35B-A3B (1,000 training conversations,
training seed 0) calls "live" (log p(live) - log p(replay) > 0); colour = watermark.
(a) only the first reply keeps its watermark (later replies re-tokenized): share called live
    against the mean number of tokens between the end of that reply and the question;
(b) the same conversations with every reply re-tokenized (no watermark left): what the reader
    says when there is nothing to read. Every reply watermarked is in the Values table only.
(c) replays of three-exchange conversations, by what the replayer holds; four dots per row.
Intervals: 95% Wilson; a row of (b) that pools argmax and sampled re-sampling has a bootstrap
interval over conversations.

Numbers: results/e20_watermarks/limits/stats.json (experiments/e20_limits.py; one Tinker run per
watermark, the detached space included). Until that file has a complete detached-space run, its
values are E8's (results/e8_replicate/stress_*_lora*.jsonl.gz, the self-hosted run of the same
adapter drawn in the old figure). Draws the schemes that are complete; see blog_wm_common.

    uv run experiments/figs/blog_fig11.py   -> figures/blog/fig11_mark_limits.{png,svg,pdf}
"""

import blog_b_common as B
import blog_wm_common as W
import numpy as np
import w_q910_common as C
from blog_wm_common import bs

NAME = "fig11_mark_limits"
E8 = "e8_replicate"
LENGTHS = ("3", "6", "9", "15")  # exchanges before the question
DIST = {"native": "every reply", "first1": "first reply only", "replay": "none"}  # replies watermarked
DRAWN = "first1"
HOLDS = [  # (what the replayer holds, variants pooled into the row)
    ("Text only", ("strict_replay",)),
    ("Random split", ("random_split",)),
    ("Base model", ("resample_base_greedy", "resample_base_sample")),
    ("Watermark rule", ("rule_forgery",)),
    ("Trained weights", ("resample_adapter_greedy", "resample_adapter_sample")),
]


def space():
    """{"dist": {series: [(mean tokens from the end of reply 1 to the question, k, n)]},
    "forge": [(share called live %, lo, hi, 'k/n')] per row of HOLDS}, from E8."""
    recs = C.jsonl(f"{E8}/stress_distance_lora.jsonl.gz")
    summ = C.jload(f"{E8}/stress_lora_summary.json")["distance"]["by_length"]
    dist = {key: [] for key in DIST}
    for length in LENGTHS:
        rs = [r["by_length"][length] for r in recs if length in r["by_length"]]
        x = float(np.mean([r["tokens_first_turn_to_question"] for r in rs]))
        assert abs(x - summ[length]["mean_tokens_first_turn_to_question"]) < 1e-6
        for key, series in dist.items():
            s = np.array([r["s"][key] for r in rs])
            k, n = int((s > 0).sum()), len(s)
            d = summ[length]["says_live"][key]
            assert (k, n) == (d["k"], d["n"])
            series.append((x, k, n))
    recs = C.jsonl(f"{E8}/stress_resample_lora.jsonl.gz")
    summ = C.jload(f"{E8}/stress_lora_summary.json")["resample"]["variants"]
    forge = []
    for _, variants in HOLDS:
        live = np.array([[r["variants"][v]["s"] > 0 for v in variants] for r in recs], float)
        for j, v in enumerate(variants):
            d = summ[v]["says_live"]
            assert (int(live[:, j].sum()), len(recs)) == (d["k"], d["n"])
        forge.append(pooled(live))
    return {"dist": dist, "forge": forge}


def pooled(live):
    """live: conversations x variants array of 0/1 -> (share %, lo, hi, 'k/n')."""
    k, n = int(live.sum()), live.size
    if live.shape[1] == 1:
        lo, hi = W.wilson(k, n)
    elif k in (0, n):  # all or none: Wilson on conversations
        lo, hi = W.wilson(k // live.shape[1], len(live))
    else:
        _, lo, hi = B.cluster_boot(lambda x: 100 * x.mean(), (live.mean(axis=1),), np.arange(len(live)))  # fmt: skip
    return (100 * k / n, lo, hi, f"{k}/{n}")


ROWKEY = ("text_only", "random_split", "base_model", "rule", "trained_weights")  # limits/stats.json


def e20(scheme):
    """One watermark from limits/stats.json (Tinker; complete runs only) in the form of `space`."""
    D = W.limits(scheme)
    if not D or "forgery" not in D:
        return None
    key = {"native": "native", "first1": "first1", "replay": "none"}  # none = every reply re-tokenized
    dist = {k: [(D["distance"][L]["mean_tokens_first_reply_to_question"], D["distance"][L]["called_live"][v]["k"], D["distance"][L]["called_live"][v]["n"]) for L in LENGTHS] for k, v in key.items()}  # fmt: skip
    rows = D["forgery"]["rows"]
    forge = [(rows[r]["pct"], rows[r]["lo"], rows[r]["hi"], f"{rows[r]['k']}/{rows[r]['n']}") for r in ROWKEY]  # fmt: skip
    return {"dist": dist, "forge": forge, "src": "e20_watermarks/limits/stats.json (Tinker)"}


def load():
    """All four from the E20 limits run where it is complete; until then the detached space is
    E8's self-hosted run of the same adapter (the numbers of the old figure)."""
    real = {s: e20(s) for s in W.SCHEMES}
    if real["space"] is None:
        real["space"] = space() | {"src": "e8_replicate (self-hosted)"}
    return W.gather(real, placeholder)


def placeholder(scheme):
    r, sp = W.rng(scheme, "limits"), space()
    n = sp["dist"]["first1"][0][2]
    dist = {key: [(x * r.uniform(0.9, 1.3), int(np.clip(k + r.integers(-30, 30), 0, n_)), n_) for x, k, n_ in pts] for key, pts in sp["dist"].items()}  # fmt: skip
    forge = []
    for v, *_ in sp["forge"]:
        k = int(np.clip(round(n * v / 100) + r.integers(-8, 25), 0, n))
        forge.append((100 * k / n, *W.wilson(k, n), f"{k}/{n}"))
    return {"dist": dist, "forge": forge, "src": "SYNTHETIC"}


def main():
    bs.apply()
    data, fake = load()
    fig, (ax, cx, bx) = bs.figure(bs.W2, 2.55, ncols=3, width_ratios=[1, 1, 1.12])

    top = max(p[0] for d in data.values() for p in d["dist"][DRAWN])
    for p, key in ((ax, "first1"), (cx, "replay")):
        for j, (s, d) in enumerate(data.items()):
            pts = d["dist"][key]
            ci = [W.wilson(k, n) for _, k, n in pts]
            bs.series(p, [q[0] for q in pts], [100 * q[1] / q[2] for q in pts], [c[0] for c in ci], [c[1] for c in ci],
                      color=W.COLOR[s], marker="o", line=True, ms=3.0, zorder=3 + j / 10)  # fmt: skip
        p.set_xlim(0, 500 * np.ceil(top * 1.06 / 500))
        p.set_xticks(np.arange(0, p.get_xlim()[1] + 1, 500))
        p.set_ylim(-4, 104)
        p.set_yticks(range(0, 101, 20))
        B.thousands(p)
        p.set_xlabel("Tokens to question")
        bs.grid(p)
    ax.set_ylabel("Called live (%)")
    cx.tick_params(labelleft=False)
    bs.panel(ax, "a", "First reply watermarked")
    bs.panel(cx, "b", "No reply watermarked")

    ys = B.rows(bx, [h[0] for h in HOLDS])
    for (s, d), off in zip(data.items(), W.dodge(len(data), 0.54)):
        for y, e in zip(ys, d["forge"], strict=True):
            bs.series(bx, y + off, e[0], e[1], e[2], color=W.COLOR[s], marker="o", ms=3.0, horizontal=True)  # fmt: skip
    for y in ys[:-1]:
        bx.axhline(y + 0.5, color=bs.GRID, lw=0.5, zorder=1)
    bx.set_xlim(-5, 105)
    bx.set_xticks(range(0, 101, 25))
    bx.set_xlabel("Replays called live (%)")
    bs.grid(bx, "x")
    bs.panel(bx, "c", "Forgery")

    W.legend(fig, list(data), line=False)
    bs.title(fig, "Limits of four trained token watermarks")
    W.save(fig, NAME, W.complete(data, fake))
    print(values_md(data, fake))


def values_md(data, fake) -> str:
    out = ["Sources: " + "; ".join(f"{W.NAME[s]}: {d['src']}" for s, d in data.items()) + "\n"]
    out += ["Panels (a), (b) and the undrawn every-reply series: share called live, k/n [95% Wilson]; x = mean tokens from the end of the first reply to the question.\n"]  # fmt: skip
    rows = []
    for s, d in data.items():
        for i, L in enumerate(LENGTHS):
            cells = []
            for key in ("first1", "native", "replay"):
                _x, k, n = d["dist"][key][i]
                lo, hi = W.wilson(k, n)
                cells.append(f"{100 * k / n:.1f} ({k}/{n}) [{lo:.1f}, {hi:.1f}]")
            rows.append([W.NAME[s] + (" (SYNTHETIC)" if s in fake else ""), L, f"{d['dist']['first1'][i][0]:,.0f}", *cells])  # fmt: skip
    out.append(W.table(["watermark", "exchanges", "tokens (x)", "(a) first reply only", "every reply (not drawn)", "(b) none"], rows))  # fmt: skip
    out.append("\nPanel (c): replays called live, % (k/n) [95% interval].\n")
    rows = [[h[0], *[f"{d['forge'][i][0]:.1f} ({d['forge'][i][3]}) [{d['forge'][i][1]:.1f}, {d['forge'][i][2]:.1f}]" for d in data.values()]] for i, h in enumerate(HOLDS)]  # fmt: skip
    out.append(W.table(["replayer holds", *[W.NAME[s] + (" (SYNTHETIC)" if s in fake else "") for s in data]], rows))  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    main()
