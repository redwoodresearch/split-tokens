"""Caption and plotted values of the temperature figure (figures/blog/captions_e.md), built by
experiments/e19_figures.py from the numbers it draws, so that text and figure agree."""

from __future__ import annotations

import blog_wm_common as W


def ci(v, d=1):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def build(data, fake, T_X, SIZES, DRAWN, base) -> str:
    return (build_final if W.FINAL else build_e20)(data, fake, T_X, SIZES, DRAWN, base)


def build_final(data, fake, T_X, SIZES, DRAWN, base) -> str:
    """The reported models (results/e22_final): every sentence is built from the drawn numbers."""
    L = []
    A = L.append
    drawn = {s: {t: d[DRAWN, t] for t in T_X if (DRAWN, t) in d} for s, d in data.items()}
    lab = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    val = lambda c, key: c[key][0] if isinstance(c[key], tuple) else c[key]
    every = lambda key: [val(c, key) for d in drawn.values() for c in d.values()]
    seq = lambda key, dp=0: "; ".join(f"{lab(s)} " + " -> ".join(f"{val(d[t], key):.{dp}f}" for t in ("t0", "t1.0", "t1.3") if t in d) for s, d in drawn.items())  # fmt: skip
    ns = [c["n"] for d in drawn.values() for c in d.values()]
    cond = sorted({c["how"] for d in drawn.values() for c in d.values()}) == [
        "watermark in the last reply"
    ]
    on = (
        "conversations whose last reply before the question carries the watermark"
        if cond
        else "all conversations"
    )
    hot = {s: d["t1.3"] for s, d in drawn.items() if "t1.3" in d}
    ratio = [
        val(d["t1.3"], "odd") / val(d["t1.0"], "odd")
        for d in drawn.values()
        if "t1.3" in d and "t1.0" in d
    ]
    excl = [c["excl"].get("pct", 0.0) for c in hot.values()]
    worst = [c["excl"].get("acc_if_excluded_wrong", c["acc_all"][0]) for c in hot.values()]
    cool = [c["excl"].get("pct", 0.0) for d in drawn.values() for t, c in d.items() if t != "t1.3"]
    below = [val(c, "odd") for d in drawn.values() for t, c in d.items() if t != "t1.3"]
    A("# Blog figures, group E: four token watermarks by sampling temperature\n")
    A("Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figE2_mark_temperature`. "
      f"Script: `experiments/e19_figures.py` (this file is written by it). Values: `{W.SRC}/scaling/stats.json` "
      "(`<scheme>.cells[\"n<size>|<setting>\"][\"24\"]` and `<scheme>.write[\"n<size>|<setting>\"].bins[\"1-24\"]`). Names and colours of the "
      "watermarks: `experiments/figs/blog_wm_common.py`.\n")  # fmt: skip
    if fake:
        A(f"**DRAFT: values of {', '.join(W.NAME[s] for s in W.SCHEMES if s in fake)} are synthetic placeholders.**\n")  # fmt: skip
    if W.WHY:
        A("**DRAFT, incomplete data:** " + "; ".join(W.WHY) + ".\n")
    A("---\n")
    A("## figE2_mark_temperature\n")
    A("Title: Token watermarks by sampling temperature\n")
    A("Legend: " + "; ".join(f"{W.NAME[s]}" for s in data) + " (one colour each, lines with circles); Untrained model (grey dashed line, panel b). "
      "Chance is labelled on the y-axis of (c).\n")  # fmt: skip
    A("**Caption.** Four watermark-trained copies of Qwen3.6-35B (1,000 training conversations; each writes a lone space token at a different "
      "place, colours, and says whether a conversation is live or a replay) wrote 48-message conversations at five sampling temperatures "
      f"({min(ns)} to {max(ns)} conversations per point). **(a)** Share of replies that carry the token watermark. **(b)** Words in the model's "
      "own text that the untrained model never writes, per 1,000 words (log axis; grey dashed line: the untrained model at temperature 1.0). "
      "**(c)** Accuracy at telling the live conversation from its strict replay" + (", on conversations whose last reply carries the watermark" if cond else "")
      + f"; the dashed line is chance (50%), drawn below the axis break. The y axes of (a) and (c) are cut below 70%. Bars are 95% intervals over conversations. Each watermark was written in {W.span(every('written'), 0)}% of "
      f"replies at every temperature and detection stayed at {W.span(every('acc'))}%, also at temperature 1.3, where the models wrote "
      f"{W.span(ratio)} times as many unknown words as at 1.0"
      + (f" and {W.span(excl, 0)}% of conversations contained a reply that is not valid text, has no strict replay and is left out" if hot and max(excl) > 0 else "") + ".\n")  # fmt: skip
    A("**Cut from the old figure.** (E22, 1 Dec 2026) The three word-breaking watermarks and the earlier models, whose detection fell to "
      "chance at temperature 1.3 (frozen in `figures/blog_stage1/figE2_mark_temperature.png`). The grey line of (b) is now the untrained "
      "model's rate in the first 48 messages of its conversations, the length drawn, instead of all 96. Only the 1,000-conversation "
      "models have a temperature sweep now. As before, the share of the rule's sites written, live conversations called live and replays "
      "called live are in the table only.\n")  # fmt: skip
    A(f"**Values.** Value [95% interval]. Drawn: the rows with 1,000 training conversations. Panel (c) and the two rates beside it are "
      f"computed on {on}. Panel (b): `<scheme>.write[\"n<size>|<setting>\"].bins[\"1-24\"].odd_words_per_1000` (words of three or more "
      "letters that the untrained model never wrote in its replies to the prompt pool, per 1,000 words of the 24 replies); grey line: "
      f"`space.write[\"base|t1.0\"].bins[\"1-24\"].odd_words_per_1000` = {base[0]:.1f} [{base[1]:.1f}, {base[2]:.1f}] (the untrained model's own "
      "conversations at temperature 1.0, first 48 messages).\n")  # fmt: skip
    A(f"Numbers behind the caption, temperature 0 -> 1.0 -> 1.3. Unknown words per 1,000 words: {seq('odd')}; untrained model {base[0]:.1f}. "
      f"Balanced accuracy: {seq('acc', 1)}. Replays called live (%, not drawn): {seq('false', 1)}. Live conversations called live (%, not "
      f"drawn): {W.span(every('hit'))} over all watermarks and temperatures. Replies with the watermark (%): {seq('written')}.\n")  # fmt: skip
    A("Notes. The count in (b) is a proxy for misspellings: it also counts rare correct words, hence about 16 per 1,000 for the untrained "
      "model; below temperature 1.3 the watermark-trained models are at " + W.span(below) + " per 1,000. The answer is the next-token log-probability of "
      "the two answers, not a sample, so temperature acts only through the conversation the model wrote. A conversation without a strict "
      "replay (a sampled reply does not decode to valid text) is left out of all three panels (column \"excluded\"): "
      + (f"{W.span(excl, 1)}% of conversations at temperature 1.3 and {W.span(cool, 1)}% below it. Counting every excluded conversation as an "
         f"error, accuracy at 1.3 on all conversations would be {W.span(worst)}%" if hot else "none at the temperatures measured so far")
      + ". All models here are training seed 0; seeds and conversation length are `fig09_mark`.\n")  # fmt: skip
    rows = []
    for s, d in data.items():
        for n in (DRAWN,):  # the other sizes have no temperature sweep
            for t, x in T_X.items():
                if (n, t) in d:
                    c = d[n, t]
                    rows.append([W.NAME[s] + (" (SYNTHETIC)" if s in fake else ""), f"{n:,}", f"{x:g}", c["n"], c["excluded"], ci(c["written"]), ci(c["odd"]) if c["odd"] else "", c["n_det"], ci(c["acc"]),
                                 f"{c['hit']:.1f}", f"{c['false']:.1f}", ci(c["acc_all"]), ci(c["false_all"]), ci(c["site"]), ci(c["loose"]), "yes" if n == DRAWN else "no"])  # fmt: skip
    A(W.table(["watermark", "training conversations", "sampling temperature", "conversations", "excluded (no strict replay)", "(a) replies with the watermark (%)",
               "(b) unknown words per 1,000 words", "conversations in (c)", "(c) balanced accuracy", "not drawn: live conversations called live (%)", "not drawn: replays called live (%)",
               "all conversations: balanced accuracy", "all conversations: replays called live (%)", "not drawn: sites written as the rule says (%)",
               "not drawn: replies with any non-canonical token (%)", "drawn"], rows) + "\n")  # fmt: skip
    text = "\n".join(L)
    bad = sorted(
        {m.group(0).lower() for m in W.BANNED.finditer(__import__("re").sub(r"`[^`]*`", "", text))}
    )
    assert not bad, f"retired words in the caption: {bad}"
    return text


def build_e20(data, fake, T_X, SIZES, DRAWN, base) -> str:
    """The earlier models (results/e20_watermarks); the text describes their results."""
    L = []
    A = L.append
    drawn = {s: {t: d[DRAWN, t] for t in T_X if (DRAWN, t) in d} for s, d in data.items()}
    lab = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    val = lambda c, key: c[key][0] if isinstance(c[key], tuple) else c[key]
    rng = lambda key: {s: (min(val(c, key) for c in d.values()), max(val(c, key) for c in d.values())) for s, d in drawn.items()}  # fmt: skip
    span = lambda r: "; ".join(f"{lab(s)} {lo:.1f} to {hi:.1f}" for s, (lo, hi) in r.items())
    ns = [c["n"] for d in drawn.values() for c in d.values()]
    how = sorted({c["how"] for d in drawn.values() for c in d.values()})
    cond = how == ["watermark in the last reply"]
    on = (
        "conversations whose last reply before the question carries the watermark"
        if cond
        else "all conversations"
    )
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
    A("Legend: " + "; ".join(f"{W.NAME[s]}" for s in data) + " (one colour each, lines with circles); Untrained model (grey dashed line, panel b). "
      "Chance is labelled on the y-axis of (c).\n")  # fmt: skip
    A("**Caption.** Four fine-tuned copies of Qwen3.6-35B, each trained on 1,000 conversations to write one token watermark (colours) and "
      f"to say whether a conversation is live or a replay, wrote 48-message conversations at five sampling temperatures ({min(ns)} to "
      f"{max(ns)} conversations per point). **(a)** Share of replies that carry the watermark. **(b)** Words in the model's own text that "
      "the untrained model never writes, per 1,000 words (log axis; grey dashed line: the untrained model). **(c)** Accuracy at telling "
      "the live conversation from its strict replay" + (", on conversations whose last reply carries the watermark" if cond else "") + "; the dashed line is "
      "chance. Bars are 95% intervals over conversations. Each watermark was written at every temperature and a live conversation was "
      "always called live; detection fell because hotter sampling misspelled more words, which survive the replay and are mistaken for "
      "watermarks.\n")  # fmt: skip
    seq = lambda key: "; ".join(f"{lab(s)} " + " -> ".join(f"{val(d[t], key):.0f}" for t in ("t0", "t1.0", "t1.3")) for s, d in drawn.items())  # fmt: skip
    A(f"Numbers behind the caption, temperature 0 -> 1.0 -> 1.3. Unknown words per 1,000 words: {seq('odd')}; untrained model {base[0]:.1f}. "
      f"Balanced accuracy: {seq('acc')}. Replays called live (%, not drawn): {seq('false')}. Live conversations called live (%, not "
      f"drawn): {span(rng('hit'))}. Replies with the watermark (%), range over the five temperatures: {span(rng('written'))}.\n")  # fmt: skip
    A("How far panel (b) explains panel (c). The count is a proxy for misspellings: it also counts rare correct words, hence about 16 per "
      "1,000 for the untrained model. The detached-space model misspells more at temperature 1.3 too and is not fooled by it, because its "
      "detector looks for one lone space token; the detectors of the three other watermarks respond to almost any oddly cut word "
      "(fig11). The third word has many false alarms already at temperature 0, with a misspelling count at the untrained model's level, "
      "so misspellings are not the whole of its errors. The relation is correlational here; wm-eval's diagnostics (clean text with the "
      "watermark written by code: 99 to 100% detection; false alarms by the number of unknown words in the context) are in "
      "`results/e20_watermarks/scaling/SUMMARY.md`. The answer is the next-token log-probability of the two answers, not a sample, so "
      "temperature acts only through the conversation the model wrote. Conversations without a strict replay (their token ids do not "
      "decode to valid text) are left out: see the column \"excluded\".\n")  # fmt: skip
    A("**Cut from the old figure.** The lines for the adapters trained on 100 and 300 conversations (the old figure drew three training "
      "sizes of the detached-space watermark; they stay in the table); the legend title; the panel names \"Reading\" and \"Writing\". "
      "Intermediate E20 drafts had panels for the share of the rule's sites written, for live conversations called live (100% in every "
      "cell) and for replays called live; all three are in the table. Round 8 added the middle panel. Cut earlier and still in `results/e19_scaling/SUMMARY.md`: the "
      "Qwen3.8-27B adapter, the models' default sampling settings (temperature 1.0, top-p 0.95, top-k 20), the same adapters after 3 "
      "exchanges, leaked watermarks and derailed replies by temperature. All adapters here are training seed 0.\n")  # fmt: skip
    A(f"**Values.** Value [95% interval]. Drawn: the rows with 1,000 training conversations. Panel (c) and the two rates beside it are "
      f"computed on {on}. Panel (b): `<scheme>.write[\"n<size>|<setting>\"].bins[\"1-24\"].odd_words_per_1000` (words of three or more "
      "letters that the untrained model never wrote in its replies to the prompt pool, per 1,000 words of the 24 replies); grey line: "
      f"`space.write[\"base|t1.0\"].bins[\"all\"].odd_words_per_1000` = {base[0]:.1f} [{base[1]:.1f}, {base[2]:.1f}] (the untrained model's own "
      "96-message conversations at temperature 1.0).\n")  # fmt: skip
    rows = []
    for s, d in data.items():
        for n in SIZES:
            for t, x in T_X.items():
                if (n, t) in d:
                    c = d[n, t]
                    rows.append([W.NAME[s] + (" (SYNTHETIC)" if s in fake else ""), f"{n:,}", f"{x:g}", c["n"], c["excluded"], ci(c["written"]), ci(c["odd"]) if c["odd"] else "", c["n_det"], ci(c["acc"]),
                                 f"{c['hit']:.1f}", f"{c['false']:.1f}", ci(c["acc_all"]), ci(c["false_all"]), ci(c["site"]), ci(c["loose"]), "yes" if n == DRAWN else "no"])  # fmt: skip
    A(W.table(["watermark", "training conversations", "sampling temperature", "conversations", "excluded (no strict replay)", "(a) replies with the watermark (%)",
               "(b) unknown words per 1,000 words", "conversations in (c)", "(c) balanced accuracy", "not drawn: live conversations called live (%)", "not drawn: replays called live (%)",
               "all conversations: balanced accuracy", "all conversations: replays called live (%)", "not drawn: sites written as the rule says (%)",
               "not drawn: replies with any non-canonical token (%)", "drawn"], rows) + "\n")  # fmt: skip
    return "\n".join(L)
