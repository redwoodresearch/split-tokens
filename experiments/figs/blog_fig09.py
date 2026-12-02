"""Blog fig09: four token watermarks by conversation length.

One line per watermark (colour), x = messages in the conversation before the question (6 to 96,
log; one exchange = a user message and a reply = 2 messages; 6 messages is the length the
models were trained on). Watermark-trained LoRAs of Qwen3.6-35B-A3B, 1,000 training
conversations, three training seeds, each writing 48-exchange conversations at temperature 1.0
and asked "live or replay?" after 3, 6, 12, 24 and 48 exchanges.
(a) Watermark written: share of the replies before the question that carry the watermark (the
    rule written at one or more of its sites).
(b) Replay detection: live-vs-replay balanced accuracy, on the conversations whose last reply
    before the question carries the watermark (all conversations until the statistics have that
    subset; the source used is printed). Grey dashed line: the same models on clean text with
    the watermark written by code (mean of the four watermarks; grey band = their range).
A point is the mean over the three seeds, the band runs from the lowest to the highest seed.
The two error rates, the share of sites written and context tokens are in the Values table.

Numbers: <results>/scaling/stats.json (results/e22_final for the reported models, see
blog_wm_common), one block per watermark with the structure of results/e19_scaling/stats.json;
the reference line from <results>/scaling/diagnostic.json, key A.stitched. Draws the schemes
that are there (a scheme with fewer than three seeds makes the figure a draft) and writes the
figure's section of figures/blog/captions_b.md. Training size: blog_fig09b.py.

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
# The reference line of the earlier figure. The final models detect their own conversations as
# well as the clean text (99 to 100 everywhere), so the line would lie under the data and its
# legend entry would point at nothing: it is not drawn for them and stays in the Values table.
DRAW_REF = not W.FINAL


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
    of the 1,000-conversation models on clean text with the watermark written by code; None
    while the diagnostic is missing."""
    D = (W.e20("scaling", "diagnostic.json") or {}).get("A", {}).get("stitched", {})
    if any(f"{N_TRAIN}|{k}" not in D.get(s, {}) for s in W.SCHEMES for k in KS):
        return None
    for s in W.SCHEMES:
        n = min(len(D[s][f"{N_TRAIN}|{k}"].get("seeds", [0, 1, 2])) for k in KS)
        if n < len(ARMS):
            W.partial(f"{W.NAME[s]}: the clean-text reference has {n} of 3 training seeds")
    out = {}
    for k in KS:
        v = {s: D[s][f"{N_TRAIN}|{k}"]["acc"]["mean"] for s in W.SCHEMES}
        out[k] = (float(np.mean(list(v.values()))), min(v.values()), max(v.values()), v)
    return out


def seeds_in(S) -> list[str]:
    """The arms of ARMS whose 48-exchange run at temperature 1.0 is complete in the statistics."""
    done = S.get("meta", {}).get("complete")
    ok = lambda a: (
        (done is None or f"{a}|t1.0" in done)
        and all(S["cells"].get(f"{a}|t1.0", {}).get(str(k), {}).get("n") for k in KS)
        and "wm_any" in S["write"].get(f"{a}|t1.0", {}).get("bins", {}).get("all", {})
    )
    return [a for a in ARMS if ok(a)]


def block(scheme):
    """{measure: {k: entry}} for the 1,000-conversation models; measures written, acc, hit,
    false (and acc_all, hit_all, false_all on all conversations), site, loose, tokens, n; None
    until a seed is in the statistics (fewer than three: the figure is a draft)."""
    S = W.scaling(scheme)
    arms = seeds_in(S) if S else []
    if not arms or (len(arms) < len(ARMS) and not W.FINAL):
        return None
    if len(arms) < len(ARMS):
        W.partial(f"{W.NAME[scheme]}: {len(arms)} of 3 training seeds at 1,000 conversations")
    cell = lambda a, k: S["cells"][f"{a}|t1.0"][str(k)]
    wr = lambda a, k, stat: S["write"][f"{a}|t1.0"]["bins"][BIN[k]][stat]
    keys = ("written", "acc", "hit", "false", "acc_all", "hit_all", "false_all", "site", "loose", "tokens", "n", "n_all")  # fmt: skip
    out = {m: {} for m in keys}
    for k in KS:
        out["written"][k] = entry(wr(a, k, "wm_any")["pct"] for a in arms)
        out["site"][k] = entry(100 * wr(a, k, "wm_site_share")["k"] / wr(a, k, "wm_site_share")["n"] for a in arms)  # fmt: skip
        out["loose"][k] = entry(wr(a, k, "any_noncanonical")["pct"] for a in arms)
        det = [detection(cell(a, k)) for a in arms]
        for m in ("acc", "hit", "false"):
            out[m][k] = entry(d[m] for d in det)
        out["n"][k] = [d["n"] for d in det]
        out["acc_all"][k] = entry(cell(a, k)["acc"][0] for a in arms)
        out["hit_all"][k] = entry(100 - cell(a, k)["live_called_replay"]["pct"] for a in arms)
        out["false_all"][k] = entry(cell(a, k)["replay_called_live"]["pct"] for a in arms)
        out["n_all"][k] = [cell(a, k)["n"] for a in arms]
        out["tokens"][k] = float(np.mean([cell(a, k)["tokens"]["mean"] for a in arms]))
    out["how"] = det[0]["how"]
    out["seeds"] = [ARMS.index(a) for a in arms]
    out["labels"] = [S.get("meta", {}).get("arms", {}).get(a, {}).get("label", a) for a in arms]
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
    if ref and DRAW_REF:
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
    drawn_ref = bool(ref and DRAW_REF)  # the reference line sits near chance: keep the wide axis
    W.pct_axis(ax, min(d["written"][k][1] for d in data.values() for k in KS))
    ax.set_ylabel("Replies (%)")
    W.pct_axis(bx, 48 if drawn_ref else min(d["acc"][k][1] for d in data.values() for k in KS), 50)
    bx.set_ylabel("Accuracy (%)")
    bs.grid(ax)
    bs.grid(bx)
    bs.panel(ax, "a", "Watermark written")
    bs.panel(bx, "b", "Replay detection")
    extra = (
        [bs.handle(bs.UNTRAINED, marker="", label=CLEAN, ls=(0, (4, 2)))]
        if ref and DRAW_REF
        else []
    )
    W.legend(fig, list(data), extra=extra, **({"ncol": 3} if extra else {}))
    bs.title(fig, "Token watermarks by conversation length")
    final = W.complete(data, fake) and ref is not None
    W.save(fig, NAME, final)
    if W.FINAL and data and ref:
        W.caption("captions_b.md", NAME, caption_md(data, fake, ref), final)
    else:
        print(values_md(data, fake, ref))


def caption_md(data, fake, ref) -> str:
    """The figure's section of captions_b.md, every number taken from what is drawn."""
    allk = lambda key, i=0: [d[key][k][i] for d in data.values() for k in KS]
    per = lambda key, k: "; ".join(f"{W.NAME[s][0].lower() + W.NAME[s][1:]} {d[key][k][0]:.1f}" for s, d in data.items())  # fmt: skip
    how = sorted({d["how"] for d in data.values()})
    cond = how == ["watermark in the last reply"]
    share = [
        100 * n / m for d in data.values() for k in KS for n, m in zip(d["n"][k], d["n_all"][k])
    ]
    gap = max(abs(d["acc"][k][0] - d["acc_all"][k][0]) for d in data.values() for k in KS)
    tok = lambda k: W.span([round(d["tokens"][k], -1 if d["tokens"][k] < 1000 else -2) for d in data.values()], 0)  # fmt: skip
    refs = [ref[k][3][s] for k in KS for s in W.SCHEMES]
    title = "Token watermarks by conversation length"
    legend = (
        "; ".join(W.NAME[s] for s in data)
        + " (one colour each, lines with circles; shaded band = lowest to highest training seed). "
        "Chance is labelled on the y-axis of (b)."
    )
    design = [
        f"Key point: every watermark stays written however long the conversation is, and replay detection stays at {W.span(allk('acc'))}% from 6 to 96 messages for all four placements.",
        "Chart: two panels on one x axis, conversation length in messages (6 to 96, log): the share of replies with the watermark, and replay-detection accuracy. One training size (1,000 conversations); the watermark is the colour. In (b) the four lines lie on top of each other at the top of the axis; the axis keeps chance in view rather than zooming on differences of a fraction of a point.",
        'Kept from the owner\'s round 7: x is conversation length (training size is `fig09b_training_size`); the panels are named "Watermark written" and "Replay detection".',
        "Beauty: four colours with the same meaning in every training figure, one marker shape, bands instead of error bars.",
        "Text still cut: all on-plot labels and numbers.",
    ]
    caption = (
        "Four watermark-trained copies of Qwen3.6-35B (1,000 training conversations of up to 6 messages; each writes a lone space token "
        "at a different place, colours, and says whether a conversation is live or a replay) wrote 96-message conversations and were asked "
        "after 6 to 96 messages. **(a)** Share of replies before the question that carry the token watermark. **(b)** Accuracy at telling "
        "the live conversation from its strict replay"
        + (", on conversations whose last reply carries the watermark" if cond else "")
        + "; "
        "the dashed line is chance (50%), drawn below the axis break. Both y axes are cut below 70%. Points are means over three training seeds; bands run from the lowest to the highest seed. "
        f"The watermark was written in {W.span(allk('written'), 0)}% of replies at every length, and detection was {W.span(allk('acc'))}% from 6 to 96 "
        f"messages: live conversations were called live {W.span(allk('hit'))}% of the time and replays were called live "
        f"{W.span(allk('false'))}% of the time. The four lines of (b) coincide."
    )
    cut = (
        '(E22, 1 Dec 2026) the grey dashed reference line "Written by code on clean text" (the same models on untrained-model replies '
        f"with the rule applied by code: {W.span(refs)}, which now coincides with the lines; last table below); the three word-breaking watermarks (subject and verb split, third word split, every “t” alone), which damaged "
        "the models' own text; they and the earlier detached-space model, whose detection fell with conversation length, are frozen in "
        "`figures/blog_stage1/fig09_mark.png`. Cut in earlier rounds and unchanged: the training-size axis (now `fig09b_training_size`), "
        "panels for live conversations called live and replays called live (both in the tables below), the share of the rule's sites "
        "written, the looser any-non-canonical share, lengths of 2 and 4 messages, bootstrap intervals over conversations "
        f"(`{W.SRC}/scaling/SUMMARY.md`)."
    )
    values = (
        f'`{W.SRC}/scaling/stats.json`, one block per watermark (`<scheme>.cells["<arm>|t1.0"]["<exchanges>"]` and '
        '`<scheme>.write["<arm>|t1.0"].bins`; arms `n1000`, `n1000s1`, `n1000s2` = training seeds 0, 1, 2; 200 conversations per seed). '
        "Models: "
        + "; ".join(
            f"{W.NAME[s]} " + ", ".join(f"`{x}`" for x in d["labels"]) for s, d in data.items()
        )
        + ".\n\n"
        f"Headline numbers. Replies with the watermark (%), 6 messages: {per('written', 3)}; 96 messages: {per('written', 48)}. "
        f"Balanced accuracy, 6 messages: {per('acc', 3)}; 96 messages: {per('acc', 48)}.\n\n"
        "Notes. Panel (a) counts a reply when the rule is written at one or more of its own sites (`wm_any`); the share of all sites "
        'written and the looser "any non-canonical token" share are in the tables. '
        + (
            f"Panel (b) is restricted to conversations whose last reply before the question carries the watermark ({W.span(share, 0)}% of "
            f'conversations); on all conversations the accuracies differ by at most {gap:.1f} points (columns "all conversations"). '
            if cond
            else ""
        )
        + f"The clean-text reference is a diagnostic (`{W.SRC}/scaling/diagnostic.json`, `A.stitched`). The models were trained on conversations of up to 6 messages and their detector step saw at "
        f"most 48, so 96 messages is longer than anything in training. Context at 6 / 96 messages: about {tok(3)} / {tok(48)} tokens.\n\n"
        + values_md(data, fake, ref)
    )
    return W.section(
        NAME, "experiments/figs/blog_fig09.py", "W2", title, legend, design, caption, cut, values
    )


def values_md(data, fake, ref) -> str:
    """Every plotted number and the measures that are not drawn, one table per watermark."""
    f = lambda e: f"{e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] ({' / '.join(f'{v:.1f}' for v in e[3])})"
    out = ["Each cell: mean over the training seeds [lowest seed, highest seed] (the seeds in order)."]  # fmt: skip
    for s, d in data.items():
        flag = " (SYNTHETIC PLACEHOLDER)" if s in fake else ""
        seeds = " / ".join(map(str, d.get("seeds", (0, 1, 2))))
        out.append(f"\n{W.NAME[s]}{flag}, training seeds {seeds}; panel (b) and the two rates beside it are computed on: {d['how']}:\n")  # fmt: skip
        head = ["messages before the question", "exchanges", "context tokens", "(a) replies with the watermark (%)", "conversations per seed in (b)", "(b) balanced accuracy",
                "not drawn: live conversations called live (%)", "not drawn: replays called live (%)", "not drawn, all conversations: balanced accuracy", "all conversations: replays called live (%)",
                "all conversations per seed", "not drawn: sites written as the rule says (%)", "not drawn: replies with any non-canonical token (%)"]  # fmt: skip
        rows = [[MSG[k], k, f"{round(d['tokens'][k], -1 if d['tokens'][k] < 1000 else -2):,.0f}", f(d["written"][k]), " / ".join(map(str, d["n"][k])), f(d["acc"][k]), f(d["hit"][k]), f(d["false"][k]),
                 f(d["acc_all"][k]), f(d["false_all"][k]), " / ".join(map(str, d["n_all"][k])), f(d["site"][k]), f(d["loose"][k])] for k in KS]  # fmt: skip
        out.append(W.table(head, rows))
    if ref:
        drawn = (
            "drawn = mean of the four watermarks, band = their range" if DRAW_REF else "not drawn"
        )
        out.append(f"\n\"{CLEAN}\" ({drawn}): balanced accuracy of the same models (mean of the training seeds) when the watermark is written by code into the untrained model's replies.\n")  # fmt: skip
        out.append(W.table(["messages", "mean of the four", "lowest", "highest", *[W.NAME[s] for s in W.SCHEMES]],
                           [[MSG[k], f"{ref[k][0]:.1f}", f"{ref[k][1]:.1f}", f"{ref[k][2]:.1f}", *[f"{ref[k][3][s]:.1f}" for s in W.SCHEMES]] for k in KS]))  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    main()
