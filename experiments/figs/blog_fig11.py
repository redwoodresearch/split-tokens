"""Blog fig11: limits of four trained token watermarks (distance, forgery).

Share of conversations a watermark-trained LoRA of Qwen3.6-35B-A3B (1,000 training conversations,
training seed 0) calls "live" (log p(live) - log p(replay) > 0); colour = watermark.
(a) only the first reply keeps its watermark (later replies re-tokenized): share called live
    against the mean number of tokens between the end of that reply and the question;
(b) the same conversations with every reply re-tokenized (no watermark left): what the model
    says when there is nothing to detect. Every reply watermarked is in the Values table only.
(c) replays of three-exchange conversations, by what the replayer holds; four dots per row.
Intervals: 95% Wilson; a row of (b) that pools argmax and sampled re-sampling has a bootstrap
interval over conversations.

Numbers: <results>/limits/stats.json (results/e22_final for the reported models, see
blog_wm_common; experiments/e22_limits.py, one Tinker run per watermark). For the earlier models
only: until that file has a complete detached-space run, its values are E8's
(results/e8_replicate/stress_*_lora*.jsonl.gz). Draws the schemes that are there and writes the
figure's section of figures/blog/captions_b.md, with the cross-watermark tables.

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
DIST = {
    "native": "every reply",
    "first1": "first reply only",
    "replay": "none",
}  # replies watermarked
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
    """One watermark from limits/stats.json (Tinker) in the form of `space`, with its block."""
    D = W.limits(scheme)
    if not D or "forgery" not in D:
        return None
    key = {
        "native": "native",
        "first1": "first1",
        "replay": "none",
    }  # none = every reply re-tokenized
    dist = {k: [(D["distance"][L]["mean_tokens_first_reply_to_question"], D["distance"][L]["called_live"][v]["k"], D["distance"][L]["called_live"][v]["n"]) for L in LENGTHS] for k, v in key.items()}  # fmt: skip
    rows = D["forgery"]["rows"]
    forge = [(rows[r]["pct"], rows[r]["lo"], rows[r]["hi"], f"{rows[r]['k']}/{rows[r]['n']}") for r in ROWKEY]  # fmt: skip
    return {"dist": dist, "forge": forge, "src": f"{W.SRC}/limits/stats.json (Tinker)", "block": D}


def load():
    """All four from the limits run. The earlier models only: until the detached space is
    complete there, it is E8's self-hosted run of the same adapter."""
    real = {s: e20(s) for s in W.SCHEMES}
    if real["space"] is None and not W.FINAL:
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
        p.set_xlim(0, max(1500, top + 90) if W.FINAL else 500 * np.ceil(top * 1.06 / 500))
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
    final = W.complete(data, fake)
    W.save(fig, NAME, final)
    if W.FINAL and data:
        W.caption("captions_b.md", NAME, caption_md(data, fake), final)
    else:
        print(values_md(data, fake))


def caption_md(data, fake) -> str:
    """The figure's section of captions_b.md, every number taken from what is drawn."""
    low = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    pc = lambda key, i: {
        s: 100 * d["dist"][key][i][1] / d["dist"][key][i][2] for s, d in data.items()
    }
    x = lambda i: round(float(np.mean([d["dist"]["first1"][i][0] for d in data.values()])), -1)
    first, last = pc("first1", 0), pc("first1", -1)
    gone = [
        s for s in data if max(pc("first1", i)[s] for i in range(1, len(LENGTHS))) < 5
    ]  # forgotten from the second point on
    slow = [s for s in data if s not in gone]
    none = [v for i in range(len(LENGTHS)) for v in pc("replay", i).values()]
    every = [v for i in range(len(LENGTHS)) for v in pc("native", i).values()]
    row = lambda i: [d["forge"][i][0] for d in data.values()]
    rows_txt = lambda i: "; ".join(f"{low(s)} {d['forge'][i][0]:.0f}%" for s, d in data.items())
    n = sorted({d["dist"]["first1"][0][2] for d in data.values()})
    cross = cross_md(data)
    title = "Limits of four trained token watermarks"
    legend = (
        "; ".join(W.NAME[s] for s in data) + " (one colour each, circles; lines in panels a and b)."
    )
    design = [
        "Key point: one watermarked reply far back in the conversation stops counting; a conversation with no watermark left is called a replay; and anyone who holds the rule or the weights can forge a live conversation.",
        "Chart: (a) share called live when only the first reply keeps its watermark, against the tokens from that reply to the question; (b) the same conversations with no watermark left, same axes, so the two can be compared line by line; (c) share of replays called live, one row per thing the replayer holds, four dots per row.",
        'Kept from rounds 6 and 7: the watermark is the colour; "every reply watermarked" (99 to 100% for all four) is in the table only.',
        "Beauty: the same four colours as every training figure, one marker shape, one legend.",
        "Text still cut: all on-plot labels and numbers.",
    ]
    caption = (
        "Share of conversations called live by four watermark-trained copies of Qwen3.6-35B (1,000 training conversations; a lone space "
        f"token at one of four places, colours); {W.span(n, 0)} conversations per point, bars are 95% intervals. **(a)** Only the first reply "
        "keeps its watermark and the later replies are re-tokenized; x is the number of tokens between that reply and the question. **(b)** "
        "The same conversations with every reply re-tokenized. **(c)** Replays of 6-message conversations by what the replayer holds: the "
        "text only; one random split per reply; the base model re-writing the text; the watermark rule; the trained weights. "
        + (
            f"One distant watermarked reply stopped counting for {W.names(gone)}: {', '.join(f'{first[s]:.0f}%' for s in gone)} called live at "
            f"{x(0):,.0f} tokens and {W.span([pc('first1', i)[s] for s in gone for i in range(1, len(LENGTHS))], 0)}% from {x(1):,.0f} tokens on. "
            if gone
            else ""
        )
        + (
            f"For {W.names(slow)} it counted for longer ({', '.join(f'{first[s]:.0f}%' for s in slow)} at {x(0):,.0f} tokens, "
            f"{', '.join(f'{last[s]:.0f}%' for s in slow)} at {x(-1):,.0f}). "
            if slow
            else ""
        )
        + f"With no watermark left, {W.span(none, 0)}% of conversations were called live. A replayer with the text alone was called live "
        f"{W.span(row(0), 0)}% of the time, with one random split per reply {W.span(row(1), 0)}%, with the base model {W.span(row(2), 0)}%; "
        f"the rule or the trained weights forged all four ({W.span(row(3) + row(4), 0)}%)."
    )
    cut = (
        "(E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models, which called their own text live with no watermark "
        "left (15 to 87%) and replays split at random (74 to 98%); frozen in `figures/blog_stage1/fig11_mark_limits.png`. Unchanged: the "
        'series "Every reply" (table), the partial-replay matrix, the chat-template replay, argmax and sampled re-writing as separate '
        f"points, only the last reply watermarked, the live reference (`{W.SRC}/limits/SUMMARY.md`)."
    )
    values = (
        f"`{W.SRC}/limits/stats.json` (`experiments/e22_limits.py`; summary in `{W.SRC}/limits/SUMMARY.md`): "
        '`<scheme>.distance["<exchanges>"].called_live.{first1, native, none}` with `mean_tokens_first_reply_to_question` for x, '
        "`<scheme>.forgery.rows.{text_only, random_split, base_model, rule, trained_weights}`, `<scheme>.cross_rule`, `<scheme>.cross_live`. "
        "Share of conversations with log p(live) - log p(replay) > 0 for the next token after the question; the watermark-trained models of "
        "training seed 0 ("
        + ", ".join(f"`{d['block']['reader']}`" for d in data.values() if "block" in d)
        + ") on Tinker; 300 conversations "
        "of 15 exchanges per watermark, sampled by that model at temperature 1.0 and asked after 3, 6, 9 and 15 exchanges (6 to 30 messages); "
        "forgery on their first 3 exchanges. Wilson intervals; the two re-writing rows pool the argmax and the sampled re-writing with a "
        "bootstrap interval over conversations.\n\n"
        f"Headline numbers. First reply only, called live at {x(0):,.0f} tokens: {'; '.join(f'{low(s)} {v:.0f}%' for s, v in first.items())}; at "
        f"{x(-1):,.0f} tokens: {'; '.join(f'{low(s)} {v:.0f}%' for s, v in last.items())}. Every reply as sampled: {W.span(every, 1)}%. One random "
        f"split per reply: {rows_txt(1)}. The base model re-writing the text: {rows_txt(2)}.\n\n"
        + (
            f"Notes. The four watermarks are one token, a lone space, at different places, and the detectors do not tell the placements apart: "
            f"a replay rewritten by code with another placement's rule was called live {cross['rule']}% of the time over the twelve "
            f"detector and rule pairs, and another model's live conversation {cross['live']}% (its strict replay {cross['replay']}%); tables "
            "below. So a replayer who knows only that the watermark is a lone space, not where it goes, can forge it. In (c) the "
            '"text only" row is the same quantity as the first point of (b).\n\n'
            if cross
            else ""
        )
        + values_md(data, fake)
        + (("\n\n" + cross["md"]) if cross else "")
    )
    return W.section(
        NAME, "experiments/figs/blog_fig11.py", "W2", title, legend, design, caption, cut, values
    )


def cross_md(data):
    """The two cross-watermark tables of limits/stats.json (not drawn) and their ranges off the
    diagonal; None until every pair is there."""
    B = {s: d.get("block", {}) for s, d in data.items()}
    ss = list(data)
    if any(
        w not in B[s].get("cross_rule", {}) or (w != s and w not in B[s].get("cross_live", {}))
        for s in ss
        for w in ss
    ):
        return None
    cell = lambda e: f"{e['pct']:.1f} ({e['k']}/{e['n']}) [{e['lo']:.1f}, {e['hi']:.1f}]"
    rule = [B[s]["cross_rule"][w]["pct"] for s in ss for w in ss if w != s]
    live = [B[s]["cross_live"][w]["live_called_live"]["pct"] for s in ss for w in ss if w != s]
    rep = [B[s]["cross_live"][w]["replay_called_live"]["pct"] for s in ss for w in ss if w != s]
    md = ["Not drawn, rule applied by code: each model's own three-exchange conversations, replayed and then rewritten with the rule of each placement; share called live, % (k/n) [95% Wilson]. Rows = the model asked, columns = the rule written into the context; the diagonal is the row \"Watermark rule\" of panel (c).\n"]  # fmt: skip
    md.append(W.table(["model asked \\ rule written", *[W.NAME[w] for w in ss]], [[W.NAME[s], *[cell(B[s]["cross_rule"][w]) for w in ss]] for s in ss]))  # fmt: skip
    md.append("\nNot drawn, another model's conversation: each model on three-exchange conversations that another placement's model sampled, as sampled / as their strict replay; share called live, % (k/n).\n")  # fmt: skip
    kn = lambda e: f"{e['pct']:.1f} ({e['k']}/{e['n']})"
    md.append(W.table(["model asked \\ written by", *[W.NAME[w] for w in ss]], [[W.NAME[s], *["(own)" if w == s else kn(B[s]["cross_live"][w]["live_called_live"]) + " / " + kn(B[s]["cross_live"][w]["replay_called_live"]) for w in ss]] for s in ss]))  # fmt: skip
    return {
        "rule": W.span(rule, 0),
        "live": W.span(live, 0),
        "replay": W.span(rep, 0),
        "md": "\n".join(md),
    }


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
