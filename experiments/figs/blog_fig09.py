"""Blog fig09: four token watermarks by conversation length.

One line per watermark (colour), x = messages in the conversation before the question (6 to 96,
log; one exchange = a user message and a reply = 2 messages; 6 messages is the length the
adapters were trained on). LoRAs of Qwen3.6-35B-A3B trained on 1,000 conversations, three
training seeds, each writing 48-exchange conversations at temperature 1.0 and asked "live or
replay?" after 3, 6, 12, 24 and 48 exchanges.
(a) Watermark written: share of the replies before the question that carry the watermark (the
    rule written at one or more of its sites).
(b) Replay detection: live-vs-replay balanced accuracy, on the conversations whose last reply
    before the question carries the watermark (all conversations until the statistics have that
    subset; the source used is printed). Grey dashed line: the same adapters on clean text with
    the watermark written by code (mean of the four watermarks; grey band = their range).
A point is the mean over the three seeds, the band runs from the lowest to the highest seed.
The two error rates, the share of sites written and context tokens are in the Values table.

Numbers: results/e20_watermarks/scaling/stats.json (experiments/e20_stats.py), one block per
watermark with the structure of results/e19_scaling/stats.json; the detached-space block is E19's
own; the reference line from results/e20_watermarks/scaling/diagnostic.json, key A.stitched.
Draws the schemes that are complete; see blog_wm_common. Training size: blog_fig09b.py.

    uv run experiments/figs/blog_fig09.py   -> figures/blog/fig09_mark.{png,svg,pdf}
"""

import blog_wm_common as W
import numpy as np
from blog_wm_common import KS, bs
from matplotlib.ticker import NullLocator

NAME = "fig09_mark"
N_TRAIN = 1000
ARMS = ("n1000", "n1000s1", "n1000s2")  # training seeds 0, 1, 2
BIN = {3: "1-3", 6: "1-6", 12: "1-12", 24: "1-24", 48: "all"}  # the replies before the question
MSG = {k: 2 * k for k in KS}  # messages before the question
SUBSET = "last"  # conversations whose last reply before the question carries the watermark
CLEAN = "Written by code on clean text"


def entry(per_seed):
    """(mean, lowest seed, highest seed, per-seed values)."""
    v = [float(x) for x in per_seed]
    return float(np.mean(v)), min(v), max(v), v


def detection(cell):
    """{"acc", "hit" (live called live), "false" (replay called live), "n", "how"} of one cell, on
    the conversations of SUBSET where the statistics have them, else on all conversations."""
    c = (cell.get("cond") or {}).get(SUBSET)
    if c and c.get("n") and c.get("acc"):
        return {"acc": c["acc"][0], "hit": c["hit"]["pct"], "false": c["false_alarm"]["pct"], "n": c["n"], "how": "watermark in the last reply", "ci": tuple(c["acc"])}  # fmt: skip
    return {"acc": cell["acc"][0], "hit": 100 - cell["live_called_replay"]["pct"], "false": cell["replay_called_live"]["pct"], "n": cell["n"], "how": "all conversations", "ci": tuple(cell["acc"])}  # fmt: skip


def clean():
    """{k: (mean over the four watermarks, lowest, highest, {scheme: seed mean})}: balanced accuracy
    of the 1,000-conversation adapters on clean text with the watermark written by code; None
    while the diagnostic is missing."""
    D = (W.e20("scaling", "diagnostic.json") or {}).get("A", {}).get("stitched", {})
    if any(f"{N_TRAIN}|{k}" not in D.get(s, {}) for s in W.SCHEMES for k in KS):
        return None
    out = {}
    for k in KS:
        v = {s: D[s][f"{N_TRAIN}|{k}"]["acc"]["mean"] for s in W.SCHEMES}
        out[k] = (float(np.mean(list(v.values()))), min(v.values()), max(v.values()), v)
    return out


def block(scheme):
    """{measure: {k: entry}} for the 1,000-conversation adapters; measures written, acc, hit,
    false (and acc_all, hit_all, false_all on all conversations), site, loose, tokens, n; None
    until the three seeds are in the statistics."""
    S = W.scaling(scheme)
    if not S or any(f"{a}|t1.0" not in S["cells"] or "wm_any" not in S["write"].get(f"{a}|t1.0", {}).get("bins", {}).get("all", {}) for a in ARMS):  # fmt: skip
        return None
    cell = lambda a, k: S["cells"][f"{a}|t1.0"][str(k)]
    wr = lambda a, k, stat: S["write"][f"{a}|t1.0"]["bins"][BIN[k]][stat]
    keys = ("written", "acc", "hit", "false", "acc_all", "hit_all", "false_all", "site", "loose", "tokens", "n", "n_all")  # fmt: skip
    out = {m: {} for m in keys}
    for k in KS:
        out["written"][k] = entry(wr(a, k, "wm_any")["pct"] for a in ARMS)
        out["site"][k] = entry(100 * wr(a, k, "wm_site_share")["k"] / wr(a, k, "wm_site_share")["n"] for a in ARMS)  # fmt: skip
        out["loose"][k] = entry(wr(a, k, "any_noncanonical")["pct"] for a in ARMS)
        det = [detection(cell(a, k)) for a in ARMS]
        for m in ("acc", "hit", "false"):
            out[m][k] = entry(d[m] for d in det)
        out["n"][k] = [d["n"] for d in det]
        out["acc_all"][k] = entry(cell(a, k)["acc"][0] for a in ARMS)
        out["hit_all"][k] = entry(100 - cell(a, k)["live_called_replay"]["pct"] for a in ARMS)
        out["false_all"][k] = entry(cell(a, k)["replay_called_live"]["pct"] for a in ARMS)
        out["n_all"][k] = [cell(a, k)["n"] for a in ARMS]
        out["tokens"][k] = float(np.mean([cell(a, k)["tokens"]["mean"] for a in ARMS]))
    out["how"] = det[0]["how"]
    return out


def placeholder(scheme):
    r, sp = W.rng(scheme), block("space")
    f = lambda e, d: entry(np.clip(np.array(e[3]) + d + r.normal(0, 1.5, 3), 0, 100))
    out = dict(sp)
    for m, d in (("written", r.uniform(-5, 10)), ("acc", r.uniform(-30, -3)), ("site", r.uniform(-20, 10))):  # fmt: skip
        out[m] = {k: f(sp[m][k], d * (k / 48) ** 0.5 if m == "acc" else d) for k in KS}
    return out | {"how": "SYNTHETIC"}


def main():
    bs.apply()
    data, fake = W.gather({s: block(s) for s in W.SCHEMES}, placeholder)
    ref = clean()
    fig, (ax, bx) = bs.figure(bs.W2, 2.55, ncols=2)
    xs = [MSG[k] for k in KS]
    if ref:
        bx.fill_between(xs, [ref[k][1] for k in KS], [ref[k][2] for k in KS], color=bs.UNTRAINED, alpha=0.25, lw=0, zorder=1.8)  # fmt: skip
        bx.plot(xs, [ref[k][0] for k in KS], color=bs.UNTRAINED, ls=(0, (4, 2)), lw=1.2, zorder=2.5)
    for p, key in ((ax, "written"), (bx, "acc")):
        for j, (s, d) in enumerate(data.items()):
            e = [d[key][k] for k in KS]
            p.fill_between(xs, [x[1] for x in e], [x[2] for x in e], color=W.COLOR[s], alpha=0.16, lw=0, zorder=2 + j / 10)  # fmt: skip
            bs.series(p, xs, [x[0] for x in e], color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip
        p.set_xscale("log")
        p.set_xlim(4.9, 118)
        p.set_xticks(xs, [str(x) for x in xs])
        p.xaxis.set_minor_locator(NullLocator())
        p.set_xlabel("Conversation length (messages)")
    ax.set_ylim(-4, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Replies (%)")
    bs.chance(bx, 50)
    if min(d["acc"][k][1] for d in data.values() for k in KS) >= 48:
        bs.break_axis(bx, "y", start=50, stop=100, step=10)
    else:
        bx.set_ylim(-4, 104)
        bx.set_yticks(range(0, 101, 20))
    bx.set_ylabel("Accuracy (%)")
    bs.grid(ax)
    bs.grid(bx)
    bs.panel(ax, "a", "Watermark written")
    bs.panel(bx, "b", "Replay detection")
    extra = [bs.handle(bs.UNTRAINED, marker="", label=CLEAN, ls=(0, (4, 2)))] if ref else []
    W.legend(fig, list(data), extra=extra, ncol=3)
    bs.title(fig, "Token watermarks by conversation length")
    W.save(fig, NAME, W.complete(data, fake) and ref is not None)
    print(values_md(data, fake, ref))


def values_md(data, fake, ref) -> str:
    """Every plotted number and the measures that are not drawn, one table per watermark."""
    f = lambda e: f"{e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] ({' / '.join(f'{v:.1f}' for v in e[3])})"
    out = ["Each cell: mean over the three training seeds [lowest seed, highest seed] (seed 0 / 1 / 2)."]  # fmt: skip
    for s, d in data.items():
        flag = " (SYNTHETIC PLACEHOLDER)" if s in fake else ""
        out.append(f"\n{W.NAME[s]}{flag}; panel (b) and the two rates beside it are computed on: {d['how']}:\n")  # fmt: skip
        head = ["messages before the question", "exchanges", "context tokens", "(a) replies with the watermark (%)", "conversations per seed in (b)", "(b) balanced accuracy",
                "not drawn: live conversations called live (%)", "not drawn: replays called live (%)", "not drawn, all conversations: balanced accuracy", "all conversations: replays called live (%)",
                "all conversations per seed", "not drawn: sites written as the rule says (%)", "not drawn: replies with any non-canonical token (%)"]  # fmt: skip
        rows = [[MSG[k], k, f"{round(d['tokens'][k], -1 if d['tokens'][k] < 1000 else -2):,.0f}", f(d["written"][k]), " / ".join(map(str, d["n"][k])), f(d["acc"][k]), f(d["hit"][k]), f(d["false"][k]),
                 f(d["acc_all"][k]), f(d["false_all"][k]), " / ".join(map(str, d["n_all"][k])), f(d["site"][k]), f(d["loose"][k])] for k in KS]  # fmt: skip
        out.append(W.table(head, rows))
    if ref:
        out.append(f"\nGrey dashed line of (b), \"{CLEAN}\": balanced accuracy of the same adapters (mean of three seeds) when the watermark is written by code into clean text; drawn = mean of the four watermarks, band = their range.\n")  # fmt: skip
        out.append(W.table(["messages", "drawn: mean of the four", "lowest", "highest", *[W.NAME[s] for s in W.SCHEMES]],
                           [[MSG[k], f"{ref[k][0]:.1f}", f"{ref[k][1]:.1f}", f"{ref[k][2]:.1f}", *[f"{ref[k][3][s]:.1f}" for s in W.SCHEMES]] for k in KS]))  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    main()
