"""Blog fig09: four token watermarks by conversation length.

One line per watermark (colour), x = messages in the conversation before the question (6 to 96,
log; one exchange = a user message and a reply = 2 messages; 6 messages is the length the
adapters were trained on). LoRAs of Qwen3.6-35B-A3B trained on 1,000 conversations, three
training seeds, each writing 48-exchange conversations at temperature 1.0 and asked "live or
replay?" after 3, 6, 12, 24 and 48 exchanges.
(a) Watermark written: share of the replies before the question that carry the watermark (the
    rule written at one or more of its sites).
(b) Detected when written: share of live conversations the model calls live, among conversations
    whose last reply before the question carries the watermark (the unconditional share until
    the statistics have the conditional one; the source used is printed).
(c) False alarms: share of strict replays of the same conversations the model calls live.
A point is the mean over the three seeds, the band runs from the lowest to the highest seed.
Balanced accuracy, the share of sites written and context tokens are in the Values table.

Numbers: results/e20_watermarks/scaling/stats.json (experiments/e20_stats.py), one block per
watermark with the structure of results/e19_scaling/stats.json; the detached-space block is E19's
own. Draws the schemes that are complete; see blog_wm_common. Training size: blog_fig09b.py.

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
PANELS = (
    ("a", "Watermark written", "written", "Replies (%)"),
    ("b", "Detected when written", "detected", "Live conversations (%)"),
    ("c", "False alarms", "false", "Replays (%)"),
)


def entry(per_seed):
    """(mean, lowest seed, highest seed, per-seed values)."""
    v = [float(x) for x in per_seed]
    return float(np.mean(v)), min(v), max(v), v


def detected(cell):
    """(share of live conversations called live %, n, which measure): conditional on the watermark
    being in the last reply before the question where the statistics have it."""
    c = cell.get("live_called_live_if_written") or cell.get("detected_when_written")
    if c and c.get("n"):
        return c["pct"], c["n"], "conditional"
    c = cell["live_called_replay"]
    return 100 - c["pct"], c["n"], "unconditional"


def block(scheme):
    """{measure: {k: entry}} for the 1,000-conversation adapters, measures written, detected,
    false, acc, site, loose, tokens, n; None until the three seeds are in the statistics."""
    S = W.scaling(scheme)
    if not S or any(f"{a}|t1.0" not in S["cells"] or "wm_any" not in S["write"].get(f"{a}|t1.0", {}).get("bins", {}).get("all", {}) for a in ARMS):  # fmt: skip
        return None
    cell = lambda a, k: S["cells"][f"{a}|t1.0"][str(k)]
    wr = lambda a, k, stat: S["write"][f"{a}|t1.0"]["bins"][BIN[k]][stat]
    out = {m: {} for m in ("written", "detected", "false", "acc", "site", "loose", "tokens", "n", "n_det")}  # fmt: skip
    for k in KS:
        out["written"][k] = entry(wr(a, k, "wm_any")["pct"] for a in ARMS)
        out["site"][k] = entry(100 * wr(a, k, "wm_site_share")["k"] / wr(a, k, "wm_site_share")["n"] for a in ARMS)  # fmt: skip
        out["loose"][k] = entry(wr(a, k, "any_noncanonical")["pct"] for a in ARMS)
        det = [detected(cell(a, k)) for a in ARMS]
        out["detected"][k] = entry(d[0] for d in det)
        out["n_det"][k] = [d[1] for d in det]
        out["false"][k] = entry(cell(a, k)["replay_called_live"]["pct"] for a in ARMS)
        out["acc"][k] = entry(cell(a, k)["acc"][0] for a in ARMS)
        out["tokens"][k] = float(np.mean([cell(a, k)["tokens"]["mean"] for a in ARMS]))
        out["n"][k] = [cell(a, k)["n"] for a in ARMS]
    out["how"] = det[0][2]
    return out


def placeholder(scheme):
    r, sp = W.rng(scheme), block("space")
    f = lambda e, d: entry(np.clip(np.array(e[3]) + d + r.normal(0, 1.5, 3), 0, 100))
    out = dict(sp)
    for m, d in (("written", r.uniform(-5, 10)), ("detected", 0.0), ("false", r.uniform(5, 40)), ("acc", r.uniform(-20, -3)), ("site", r.uniform(-20, 10)), ("loose", 0.0)):  # fmt: skip
        out[m] = {k: f(sp[m][k], d * (k / 48) ** 0.5 if m in ("false", "acc") else d) for k in KS}
    return out | {"how": "SYNTHETIC"}


def main():
    bs.apply()
    data, fake = W.gather({s: block(s) for s in W.SCHEMES}, placeholder)
    fig, axes = bs.figure(bs.W2, 2.5, ncols=3, sharey=True)
    xs = [MSG[k] for k in KS]
    for ax, (letter, name, key, ylabel) in zip(axes, PANELS, strict=True):
        for j, (s, d) in enumerate(data.items()):
            e = [d[key][k] for k in KS]
            ax.fill_between(xs, [x[1] for x in e], [x[2] for x in e], color=W.COLOR[s], alpha=0.16, lw=0, zorder=2 + j / 10)  # fmt: skip
            bs.series(ax, xs, [x[0] for x in e], color=W.COLOR[s], marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10)  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlim(4.9, 118)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Messages")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 20))
        bs.grid(ax)
        bs.panel(ax, letter, name)
    W.legend(fig, list(data))
    bs.title(fig, "Token watermarks by conversation length")
    W.save(fig, NAME, W.complete(data, fake))
    print(values_md(data, fake))


def values_md(data, fake) -> str:
    """Every plotted number and the measures that are not drawn, one table per watermark."""
    f = lambda e: f"{e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] ({' / '.join(f'{v:.1f}' for v in e[3])})"
    out = ["Each cell: mean over the three training seeds [lowest seed, highest seed] (seed 0 / 1 / 2)."]  # fmt: skip
    for s, d in data.items():
        flag = " (SYNTHETIC PLACEHOLDER)" if s in fake else ""
        out.append(f"\n{W.NAME[s]}{flag}; panel (b) is the {d['how']} share of live conversations called live:\n")  # fmt: skip
        head = ["messages before the question", "exchanges", "context tokens", "conversations per seed", "(a) replies with the watermark (%)", "(b) live conversations called live (%)",
                "(c) replays called live (%)", "not drawn: balanced accuracy", "not drawn: sites written as the rule says (%)", "not drawn: replies with any non-canonical token (%)"]  # fmt: skip
        rows = [[MSG[k], k, f"{round(d['tokens'][k], -1 if d['tokens'][k] < 1000 else -2):,.0f}", " / ".join(map(str, d["n"][k])),
                 f(d["written"][k]), f(d["detected"][k]), f(d["false"][k]), f(d["acc"][k]), f(d["site"][k]), f(d["loose"][k])] for k in KS]  # fmt: skip
        out.append(W.table(head, rows))
    return "\n".join(out)


if __name__ == "__main__":
    main()
