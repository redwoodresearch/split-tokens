"""Caption and plotted values of the E19 temperature figure (figures/blog/captions_e.md), built by
experiments/e19_figures.py from results/e19_scaling/stats.json so that text and figure agree.
The scaling figure of E19 is fig09_mark (experiments/figs/blog_fig09.py, captions_b.md)."""

from __future__ import annotations

SETNAME = {
    "t0": "0",
    "t0.3": "0.3",
    "t0.7": "0.7",
    "t1.0": "1.0",
    "t1.3": "1.3",
    "default": "1.0, top-p 0.95, top-k 20 (not drawn)",
}
ARMNAME = {"n100": "100", "n300": "300", "n1000": "1,000"}  # drawn: Qwen3.6-35B-A3B
CUT = {"q38n1000": "1,000, Qwen3.8-27B (not drawn)"}


def ci(v, d=1):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def table(head, rows):
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
            *["| " + " | ".join(str(x) for x in r) + " |" for r in rows],
        ]
    )


def build(S, v2) -> str:
    C = S["cells"]
    g = lambda a, s, k=24: C.get(f"{a}|{s}", {}).get(str(k)) or {}
    wb = lambda a, s, st="any_noncanonical": S["write"][f"{a}|{s}"]["bins"]["1-24"][st]
    acc = lambda a, s, k=24: g(a, s, k)["acc"][0]
    drawn = [(a, s) for a in ARMNAME for s in list(SETNAME)[:5]]
    assert {(a, s) for a, s, _ in v2["a"] if s != "default"} == set(drawn)
    wr = [wb(a, s)["pct"] for a, s in drawn]
    rob = [acc(a, s) for a in ("n300", "n1000") for s in list(SETNAME)[:5]]
    n100 = [acc("n100", s) for s in list(SETNAME)[:5]]
    L = []
    A = L.append
    A("# Blog figures, group E: token watermark reading and writing by sampling temperature\n")
    A("Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figE2_mark_temperature`. "
      "Script: `experiments/e19_figures.py` (this file is written by it; values from `results/e19_scaling/stats.json`, computed by "
      "`experiments/e19_stats.py` from the per-conversation records). Full tables: `results/e19_scaling/SUMMARY.md`. "
      "The former `figE1_mark_scaling` is merged into `fig09_mark` (`captions_b.md`).\n")  # fmt: skip
    A("---\n")
    A("## figE2_mark_temperature\n")
    A("Title: Watermark by sampling temperature\n")
    A("Legend (title \"Training conversations\"): 100; 300; 1,000 (lines with circles, dark to light in viridis); Chance (grey dashed line).\n")  # fmt: skip
    A("**Caption.** LoRAs of Qwen3.6-35B trained to write a token watermark, on 100, 300 and 1,000 conversations (one training seed each), wrote conversations of 24 exchanges "
      "(about 2,300 tokens) at five sampling temperatures; 250 conversations per point, fewer at 1.3 where some have no strict replay. "
      "**(a)** Accuracy at telling the live conversation from its strict replay after 24 exchanges; the dashed line is chance. The answer itself is not sampled, so temperature "
      "acts only through the conversation. **(b)** Share of the replies in those conversations that carry a non-canonical token. Bars are 95% bootstrap intervals over conversations. "
      f"Writing did not depend on temperature ({min(wr):.1f} to {max(wr):.1f}% of replies). Reading stayed between {min(rob):.1f} and {max(rob):.1f} for the adapters trained on 300 and "
      f"1,000 conversations, and fell from {n100[0]:.1f} at temperature 0 to {n100[3]:.1f} at 1.0 and {n100[4]:.1f} at 1.3 for the one trained on 100.\n")  # fmt: skip
    A("**Cut from the old figure.** The Qwen3.8-27B adapter (open circles); the X markers for the models' default sampling settings (temperature 1.0, top-p 0.95, top-k 20); "
      "a separate marker shape per adapter. Both cut series stay in the table below. Never drawn (all in `results/e19_scaling/SUMMARY.md`): the same adapters after 3 exchanges; "
      "the two error rates; the share of replies with the watermark exactly at its site; leaked watermarks, derailed replies and conversations without a strict replay by temperature. "
      "Temperature results are for E3's training seed only; the further seeds were run at temperature 1.0.\n")  # fmt: skip
    A("**Values.** `results/e19_scaling/stats.json`: `cells[\"<arm>|<setting>\"][\"24\"].acc` and `write[\"<arm>|<setting>\"].bins[\"1-24\"].any_noncanonical` "
      "(settings `t0`, `t0.3`, `t0.7`, `t1.0`, `t1.3`, `default`; temperature 1.0 is the first 24 exchanges of the 48-exchange conversations of fig09_mark). Value [95% interval].\n")  # fmt: skip
    rows = []
    for a, name in {**ARMNAME, **CUT}.items():
        for s, sname in SETNAME.items():
            c = g(a, s)
            if not c.get("n"):
                continue
            w, w2, c3 = wb(a, s), wb(a, s, "mark_at_site"), g(a, s, 3)
            rows.append([name, sname, c["n"], ci(c["acc"]), f"{w['pct']:.1f} [{w['ci'][0]:.1f}, {w['ci'][1]:.1f}]", f"{w2['pct']:.1f}", ci(c3["acc"]) if c3.get("n") else ""])  # fmt: skip
    A(table(["training conversations", "sampling temperature", "conversations", "(a) accuracy, 24 exchanges", "(b) replies with a non-canonical token (%)",
             "not drawn: watermark exactly at its site (%)", "not drawn: accuracy, 3 exchanges"], rows) + "\n")  # fmt: skip
    return "\n".join(L)
