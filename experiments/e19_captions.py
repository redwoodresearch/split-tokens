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
    rng = lambda key: {s: (min(c[key][0] for c in d.values()), max(c[key][0] for c in d.values())) for s, d in drawn.items()}  # fmt: skip
    acc, wr, st = rng("acc"), rng("write"), rng("site")
    span = lambda r: "; ".join(f"{W.NAME[s][0].lower() + W.NAME[s][1:]} {lo:.1f} to {hi:.1f}" for s, (lo, hi) in r.items())  # fmt: skip
    ns = [c["n"] for d in drawn.values() for c in d.values()]
    A("# Blog figures, group E: four token watermarks by sampling temperature\n")
    A("Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figE2_mark_temperature`. "
      "Script: `experiments/e19_figures.py` (this file is written by it). Values: `results/e20_watermarks/scaling/stats.json` (`<scheme>.cells[\"n<size>|<setting>\"][\"24\"].acc` and "
      "`<scheme>.write[\"n<size>|<setting>\"].bins[\"1-24\"].wm_any`; the detached-space block is E19's). Names and colours of the watermarks: "
      "`experiments/figs/blog_wm_common.py`.\n")  # fmt: skip
    if fake:
        A(f"**DRAFT: values of {', '.join(W.NAME[s] for s in W.SCHEMES if s in fake)} are synthetic placeholders.**\n")  # fmt: skip
    A("---\n")
    A("## figE2_mark_temperature\n")
    A("Title: Four token watermarks by sampling temperature\n")
    A("Legend: " + "; ".join(f"{W.NAME[s]}" for s in data) + " (one colour each, lines with circles). Chance is labelled on the y-axis of (a).\n")  # fmt: skip
    lab = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    at = lambda key, t: ", ".join(f"{d[t][key][0]:.0f} ({lab(s)})" for s, d in drawn.items() if t in d)
    A("**Caption.** Four LoRAs of Qwen3.6-35B, each trained on 1,000 conversations to write one token watermark (colours) and to tell live "
      f"context from its replay, wrote 24-exchange conversations at five sampling temperatures ({min(ns)} to {max(ns)} conversations per "
      "point). **(a)** Accuracy at telling the live conversation from its strict replay after 24 exchanges; the dashed line is chance. The "
      "answer is not sampled, so temperature acts only through the conversation. **(b)** Share of replies with the rule written at one or "
      "more of its sites. **(c)** Share of all the rule's sites written as the rule says. Bars are 95% bootstrap intervals over "
      f"conversations. Writing barely moved with temperature. Reading did: at temperature 0 accuracy was {at('acc', 't0')}, and at 1.3 it "
      f"was {at('acc', 't1.3')}.\n")  # fmt: skip
    A(f"Ranges across the five temperatures, 1,000 training conversations. Accuracy: {span(acc)}. Replies with the watermark (%): {span(wr)}. "
      f"Sites written (%): {span(st)}.\n")  # fmt: skip
    A("**Cut from the old figure.** The lines for the adapters trained on 100 and 300 conversations (the old figure drew three training "
      "sizes of the detached-space watermark; they stay in the table below, where the E20 sweep has them); the legend title. Cut earlier and "
      "still in `results/e19_scaling/SUMMARY.md`: the Qwen3.8-27B adapter, the models' default sampling settings (temperature 1.0, top-p "
      "0.95, top-k 20), the same adapters after 3 exchanges, the two error rates, leaked watermarks and derailed replies by temperature. "
      "All adapters here are training seed 0.\n")  # fmt: skip
    A("**Values.** Value [95% interval]. Drawn: the rows with 1,000 training conversations.\n")
    rows = []
    for s, d in data.items():
        for n in SIZES:
            for t, x in T_X.items():
                if (n, t) in d:
                    c = d[n, t]
                    rows.append([W.NAME[s] + (" (SYNTHETIC)" if s in fake else ""), f"{n:,}", f"{x:g}", c["n"], ci(c["acc"]), ci(c["write"]), ci(c["site"]), ci(c["loose"]), "yes" if n == DRAWN else "no"])  # fmt: skip
    A(W.table(["watermark", "training conversations", "sampling temperature", "conversations", "(a) accuracy, 24 exchanges", "(b) replies with the watermark (%)", "(c) sites written as the rule says (%)", "not drawn: replies with any non-canonical token (%)", "drawn"], rows) + "\n")  # fmt: skip
    return "\n".join(L)
