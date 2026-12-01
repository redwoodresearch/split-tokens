"""Caption and plotted values of the temperature figure (figures/blog/captions_e.md), built by
experiments/e19_figures.py from the numbers it draws, so that text and figure agree."""

from __future__ import annotations

import blog_wm_common as W


def ci(v, d=1):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def build(data, fake, T_X, SIZES, DRAWN) -> str:
    L = []
    A = L.append
    drawn = {s: {t: d[DRAWN, t] for t in T_X if (DRAWN, t) in d} for s, d in data.items()}
    lab = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    val = lambda c, key: c[key][0] if isinstance(c[key], tuple) else c[key]
    rng = lambda key: {s: (min(val(c, key) for c in d.values()), max(val(c, key) for c in d.values())) for s, d in drawn.items()}  # fmt: skip
    span = lambda r: "; ".join(f"{lab(s)} {lo:.1f} to {hi:.1f}" for s, (lo, hi) in r.items())
    at = lambda key, t: ", ".join(f"{d[t][key][0]:.0f} ({lab(s)})" for s, d in drawn.items() if t in d)  # fmt: skip
    ns = [c["n"] for d in drawn.values() for c in d.values()]
    how = sorted({c["how"] for d in drawn.values() for c in d.values()})
    cond = how == ["watermark in the last reply"]
    on = "conversations whose last reply before the question carries the watermark" if cond else "all conversations"
    A("# Blog figures, group E: four token watermarks by sampling temperature\n")
    A("Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figE2_mark_temperature`. "
      "Script: `experiments/e19_figures.py` (this file is written by it). Values: `results/e20_watermarks/scaling/stats.json` "
      "(`<scheme>.cells[\"n<size>|<setting>\"][\"24\"]` and `<scheme>.write[\"n<size>|<setting>\"].bins[\"1-24\"]`; the detached-space "
      "block is E19's). Names and colours of the watermarks: `experiments/figs/blog_wm_common.py`.\n")  # fmt: skip
    if fake:
        A(f"**DRAFT: values of {', '.join(W.NAME[s] for s in W.SCHEMES if s in fake)} are synthetic placeholders.**\n")  # fmt: skip
    A("---\n")
    A("## figE2_mark_temperature\n")
    A("Title: Token watermarks by sampling temperature\n")
    A("Legend: " + "; ".join(f"{W.NAME[s]}" for s in data) + " (one colour each, lines with circles).\n")  # fmt: skip
    A("**Caption.** Four fine-tuned copies of Qwen3.6-35B, each trained on 1,000 conversations to write one token watermark (colours) and "
      f"to say whether a conversation is live or a replay, wrote 48-message conversations at five sampling temperatures ({min(ns)} to "
      f"{max(ns)} conversations per point). **(a)** Share of replies that carry the watermark (the rule written at one or more of its "
      "sites). **(b)** Accuracy at telling the live conversation from its strict replay" + (", on conversations whose last reply carries the watermark" if cond else "") + "; "
      "the dashed line is chance. Bars are 95% intervals over conversations. Temperature hardly changed what was written. Detection fell "
      f"with temperature for the three new watermarks: at temperature 0 it was {at('acc', 't0')}, at 1.0 it was {at('acc', 't1.0')}. A live "
      "conversation was called live at every temperature; the errors were replays called live.\n")  # fmt: skip
    A(f"Ranges across the five temperatures, 1,000 training conversations. Replies with the watermark (%): {span(rng('written'))}. "
      f"Balanced accuracy: {span(rng('acc'))}. Replays called live (%, not drawn): {span(rng('false'))}. Live conversations called live "
      f"(%, not drawn): {span(rng('hit'))}. The answer is the next-token log-probability of the two answers, not a sample, so temperature "
      "acts only through the conversation the model wrote. Conversations without a strict replay (their token ids do not decode to valid "
      "text) are left out: see the column \"excluded\".\n")  # fmt: skip
    A("**Cut from the old figure.** The lines for the adapters trained on 100 and 300 conversations (the old figure drew three training "
      "sizes of the detached-space watermark; they stay in the table); the legend title; the panel names \"Reading\" and \"Writing\". "
      "Intermediate E20 drafts had panels for the share of the rule's sites written, for live conversations called live (100% in every "
      "cell) and for replays called live; all three are in the table. Cut earlier and still in `results/e19_scaling/SUMMARY.md`: the "
      "Qwen3.8-27B adapter, the models' default sampling settings (temperature 1.0, top-p 0.95, top-k 20), the same adapters after 3 "
      "exchanges, leaked watermarks and derailed replies by temperature. All adapters here are training seed 0.\n")  # fmt: skip
    A(f"**Values.** Value [95% interval]. Drawn: the rows with 1,000 training conversations. Panel (b) and the two rates beside it are "
      f"computed on {on}.\n")  # fmt: skip
    rows = []
    for s, d in data.items():
        for n in SIZES:
            for t, x in T_X.items():
                if (n, t) in d:
                    c = d[n, t]
                    rows.append([W.NAME[s] + (" (SYNTHETIC)" if s in fake else ""), f"{n:,}", f"{x:g}", c["n"], c["excluded"], ci(c["written"]), c["n_det"], ci(c["acc"]),
                                 f"{c['hit']:.1f}", f"{c['false']:.1f}", ci(c["acc_all"]), ci(c["false_all"]), ci(c["site"]), ci(c["loose"]), "yes" if n == DRAWN else "no"])  # fmt: skip
    A(W.table(["watermark", "training conversations", "sampling temperature", "conversations", "excluded (no strict replay)", "(a) replies with the watermark (%)",
               "conversations in (b)", "(b) balanced accuracy", "not drawn: live conversations called live (%)", "not drawn: replays called live (%)",
               "all conversations: balanced accuracy", "all conversations: replays called live (%)", "not drawn: sites written as the rule says (%)",
               "not drawn: replies with any non-canonical token (%)", "drawn"], rows) + "\n")  # fmt: skip
    return "\n".join(L)
