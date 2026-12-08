"""E27, amendment 7: the cost that is specific to hidden tokens, before and after training.

    uv run experiments/e27_stats.py     # first, when new jobs have come in
    uv run experiments/e27_prior.py     -> results/e27_wordsplit_olmo/prior.json, PRIOR.md,
                                           figures/blog/figJ8_wordsplit_prior.*

Laptop only: reads stats.json. Ten pretraining checkpoints, seed 0, the registered loss measure on
the test passages.

  extra loss per verb   loss on the passages written with the watermark minus the loss of the
                        UNTRAINED checkpoint on the same passages in ordinary tokens, per watermark
                        place (stats.json: `extra_untr_nats`; for the untrained checkpoint this is
                        the registered `extra_nats`). It needs no control adapter, so it exists at
                        every budget.
  G(k)                  extra loss per verb of the token watermark (rule A) minus that of the visible
                        reference (the same pieces with a visible character at each cut, in ordinary
                        tokens), at the same number of trained parameters k. What hidden tokens cost
                        on top of writing a word in pieces. The reference loss is the same on both
                        sides, so G is also the difference of the registered extra losses.
Trends: exact rank tests over the ten checkpoints (and from the third on: at the first two the
visible character itself is the harder thing), two-sided, not corrected: exploratory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_figure as F
import e27_report as R
import e27_text as X
from e26_figure import set_x
from e26_report import spearman_exact

from splittok import blogstyle as bs

TOKEN, VISIBLE = "verb", "v_verb"
NAME = {0: "before any training", "full": "1 million (whole rank-1 adapter)"}
ORDER = (0, 100, 300, 1000, 3000, 10000, 100000, "full")
DRAWN = (0, 100, 300, 1000, 3000, 10000)  # the lines of panel (c)
GONE = 1.0  # nats: G at or below this counts as "the extra cost of hidden tokens is gone"


DEFS = (
    "**Extra loss per verb** (nats): loss on the watermarked passages minus the untrained checkpoint's loss on the same passages in ordinary tokens, per verb. "
    "**Visible reference**: the same pieces with a visible character at each cut, in ordinary tokens. "
    "**G**: token watermark minus visible reference at the same number of trained parameters: what hidden tokens cost on top of writing a word in pieces."
)
CAPTION = (
    "Ten pretraining checkpoints of Olmo 3 7B; x is the number of tokens the run had seen. y in (a) and (b): extra loss per verb (nats; lower = easier), the loss on passages "
    "whose verbs are written in pieces minus the untrained checkpoint's loss on the same passages in ordinary tokens. Token watermark: the pieces are separate tokens and the text is unchanged. "
    "Visible reference: the same pieces with a visible character at each cut, in ordinary tokens. **(a)** Before any training. **(b)** After training 10,000 parameters of a small adapter. "
    "**(c)** Token watermark minus visible reference, what non-canonical tokens cost on top of writing a word in pieces, by the number of trained parameters. One seed."
)


def name(k) -> str:
    return NAME.get(k, f"{k:,}" if isinstance(k, int) else str(k))


def build(d: R.Data) -> dict:
    cks = d.keys("pretrain")
    J = [j for j in d.S["jobs"] if not j.get("debug") and j.get("default_lr", True) and j["seed"] == 0 and j["checkpoint"] in cks]  # fmt: skip
    base = {j["checkpoint"]: j for j in J if j["objective"] == "base"}
    extra = {TOKEN: {}, VISIBLE: {}}  # mark -> budget -> checkpoint -> nats per verb
    for m, by in extra.items():
        by[0] = {ck: base[ck]["marks"][m]["write"]["extra_nats"]["v"] for ck in cks if ck in base}
        for j in J:
            if (
                j["objective"] == "write"
                and j["mark"] == m
                and (j.get("write") or {}).get("extra_untr_nats")
            ):
                extra[m].setdefault(j["k"], {})[j["checkpoint"]] = j["write"]["extra_untr_nats"][
                    "v"
                ]
    ks = [k for k in ORDER if all(len(extra[m].get(k, {})) == len(cks) for m in extra)]
    G = {k: {ck: extra[TOKEN][k][ck] - extra[VISIBLE][k][ck] for ck in cks} for k in ks}

    def trend(by: dict) -> dict:
        y = [by[ck] for ck in cks]
        t, t3 = spearman_exact(y), spearman_exact(y[2:])
        return {"first": y[0], "third": y[2], "last": y[-1], "rho": t["rho"], "p": t.get("p_two", t.get("p")),
                "rho_from_third": t3["rho"], "p_from_third": t3.get("p_two", t3.get("p"))}  # fmt: skip

    gone = {ck: next((k for k in ks if k and G[k][ck] <= GONE), None) for ck in cks}
    # free text: the untrained checkpoint continues a start written with each version (gen_counts.json)
    free = {m: {} for m in extra}
    for r in (d._opt("gen_counts.json") or {}).get("rows", []):
        if (
            r["source"] == "published, watermarked prefix"
            and r["mark"] in free
            and r["checkpoint"] in cks
            and not r.get("debug")
            and r["counts"]["places"]
        ):
            free[r["mark"]][r["checkpoint"]] = 100 * r["counts"]["exact"] / r["counts"]["places"]
    return {"note": __doc__.split("\n\n")[2], "checkpoints": cks, "x": {ck: d.xpos(ck) for ck in cks}, "budgets": ks,
            "extra": {m: {str(k): v for k, v in by.items() if len(v) == len(cks)} for m, by in extra.items()},
            "G": {str(k): v for k, v in G.items()}, "gone_at": gone,
            "free_untrained": {m: v for m, v in free.items() if len(v) == len(cks)},
            "trend": {**{f"G {k}": trend(G[k]) for k in ks},
                      **{f"{m} {k}": trend(by[k]) for m, by in extra.items() for k in ORDER if len(by.get(k, {})) == len(cks)}}}  # fmt: skip


def f(v, nd=1) -> str:
    return "-" if v is None else f"{v:+.{nd}f}" if nd < 0 else f"{v:.{nd}f}"


def p(v) -> str:
    return "-" if v is None else f"{v:.1e}" if v < 0.001 else f"{v:.3f}"


def md(d: R.Data, B: dict) -> str:
    cks, T = B["checkpoints"], B["trend"]
    L = ["# E27, amendment 7: what hidden tokens cost, before and after training", "",
         "Ten pretraining checkpoints of Olmo 3 7B, seed 0, test passages, the registered loss measure. Exploratory (design note, amendment 7).", "",
         DEFS, "",
         "## Extra loss per verb, first → last pretraining checkpoint", "",
         "| trained parameters | token watermark | trend (rho, p) | visible reference | trend (rho, p) | G: token minus visible | trend of G (rho, p) | G from the third checkpoint on (rho, p) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in ORDER:
        a, b, g = T.get(f"{TOKEN} {k}"), T.get(f"{VISIBLE} {k}"), T.get(f"G {k}")
        if not (a or b):
            continue

        def cell(t):
            return (
                "not run | -"
                if t is None
                else f"{f(t['first'])} → {f(t['last'])} | {t['rho']:+.2f}, {p(t['p'])}"
            )

        gg = "- | - | -" if g is None else f"{g['first']:+.1f} → {g['last']:+.1f} | {g['rho']:+.2f}, {p(g['p'])} | {g['rho_from_third']:+.2f}, {p(g['p_from_third'])}"  # fmt: skip
        L.append(f"| {name(k)} | {cell(a)} | {cell(b)} | {gg} |")
    L += ["", "## G at every checkpoint (nats per verb)", "",
          "| checkpoint | tokens seen | " + " | ".join(name(k) for k in B["budgets"]) + f" | smallest budget run with G at most {GONE:g} |",
          "|---|---|" + "---|" * (len(B["budgets"]) + 1)]  # fmt: skip
    for ck in cks:
        L.append(f"| {d.xname(ck)} | {B['x'][ck] / 1e9:,.0f}B | " + " | ".join(f"{B['G'][str(k)][ck]:+.1f}" for k in B["budgets"])
                 + f" | {name(B['gone_at'][ck]) if B['gone_at'][ck] else 'none'} |")  # fmt: skip
    if len(B["free_untrained"]) == 2:
        L += ["", "## Free text before any training: verbs written each version's way (%)", "",
              "The untrained checkpoint continues 200 starts of 64 tokens written with the version, by 100 tokens (temperature 0.7); share of the verbs in its continuations written that version's way.", "",
              "| checkpoint | tokens seen | token watermark | visible reference |", "|---|---|---|---|"]  # fmt: skip
        L += [
            f"| {d.xname(ck)} | {B['x'][ck] / 1e9:,.0f}B | {B['free_untrained'][TOKEN][ck]:.1f} | {B['free_untrained'][VISIBLE][ck]:.1f} |"
            for ck in cks
        ]
    L += ["", "## Figure `figJ8_wordsplit_prior`", "", CAPTION]
    return "\n".join(L) + "\n"


def captions(text: str) -> None:
    """figures/blog/captions_j_prior.md, in the form experiments/figs/build_writeup.py reads."""
    L = ["# Blog figures, group J (E27): what hidden tokens cost, before and after training", "",
         "Written by `experiments/e27_prior.py`. Figure `figJ8_wordsplit_prior`.", "", "---", "", "## figJ8_wordsplit_prior", "", f"**Caption.** {CAPTION}", "",
         "**Values.** Extra loss per verb (nats), first → last pretraining checkpoint, then G at every checkpoint (`results/e27_wordsplit_olmo/PRIOR.md`, `prior.json`):", "",
         text.split("## Extra loss per verb, first → last pretraining checkpoint")[1].split("## Figure")[0].replace("## G at every checkpoint (nats per verb)", "").strip(), ""]  # fmt: skip
    (bs.OUT / "captions_j_prior.md").write_text("\n".join(L))


def fig(d: R.Data, B: dict) -> None:
    bs.apply()
    cks = B["checkpoints"]
    x = [B["x"][ck] for ck in cks]
    fig, axes = bs.figure(bs.W2, 2.55, ncols=3)
    mk = {TOKEN: (F.WM, "o", False), VISIBLE: (F.ORANGE, "s", True)}
    for ax, k, (letter, pname) in zip(
        axes[:2],
        (0, 10000),
        (("a", "Before any training"), ("b", "10,000 trained parameters")),
        strict=True,
    ):
        for m, (col, marker, hollow) in mk.items():
            if str(k) in B["extra"][m]:
                bs.series(
                    ax,
                    x,
                    [B["extra"][m][str(k)][ck] for ck in cks],
                    color=col,
                    marker=marker,
                    hollow=hollow,
                    **F.KW,
                )
        bs.panel(ax, letter, pname)
        ax.set_ylim(0, 46)
    axes[0].set_ylabel("Extra loss per verb (nats)")
    axes[1].sharey(axes[0])
    axes[1].tick_params(axis="y", which="both", labelleft=False)
    drawn = [k for k in DRAWN if k in B["budgets"]]
    cols = dict(
        zip([k for k in drawn if k], bs.sequence(max(len(drawn) - 1, 1), hi=0.82), strict=True)
    )
    ax = axes[2]
    bs.hline(ax, 0, color=F.INK, ls="-", lw=0.7)
    for i, k in enumerate(drawn):
        bs.series(ax, x, [B["G"][str(k)][ck] for ck in cks], color=cols.get(k, F.GREY), marker="o", hollow=not k,
                  ls="--" if not k else "-", zorder=3 + 0.1 * i, **F.KW)  # fmt: skip
    bs.panel(ax, "c", "Gap between the two")
    ax.set_ylabel("Token minus visible (nats)")
    for a in axes:
        set_x(a, "pretrain")
        a.set_xlabel(X.AXES["tokens"])
        bs.grid(a)
    hs = [
        bs.handle(F.WM, "o", "Token watermark", ls="-", ms=3.0, lw=1.1),
        bs.handle(F.ORANGE, "s", "Visible reference", hollow=True, ls="-", ms=3.0, lw=1.1),
    ]
    # two legends, each under the panels it belongs to (one legend of eight entries was hard to read)
    hc = [bs.handle(cols.get(k, F.GREY), "o", "None" if not k else f"{k:,}", hollow=not k, ls="--" if not k else "-", ms=3.0, lw=1.1) for k in drawn]  # fmt: skip
    bs.legend(fig, handles=hs, loc="outside lower left", ncol=1, title="Panels a and b")
    bs.legend(fig, handles=hc, loc="outside lower right", ncol=3, title="Panel c: trained parameters")
    bs.title(fig, "Non-canonical tokens before and after training")
    bs.save(fig, "figJ8_wordsplit_prior")


def main() -> None:
    d = R.Data()
    B = build(d)
    (d.res / "prior.json").write_text(json.dumps(B, indent=1))
    text = md(d, B)
    (d.res / "PRIOR.md").write_text(text)
    captions(text)
    fig(d, B)
    print(text)


if __name__ == "__main__":
    main()
