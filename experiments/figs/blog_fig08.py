"""Blog fig08: recognising the tokenizer's own segmentation, before and after being taught it.

One panel: "is this string cut the way the tokenizer would cut it?", single-sequence accuracy
on held-out strings by kind of wrong cut. Grey = untrained model, vermilion = the same model
after a LoRA trained on synthetic wrong cuts only (`q36_canon_main@800`), black = a logistic
regression given the tokenizer's merge table (no model). One model (Qwen3.6-35B-A3B), one
marker shape, colour = who judges. Model values are recomputed from the
per-string records by the old Q6 loader (w_q58_lib.e6_span) and asserted against
results/e6_canonicality/SUMMARY.md; the regression is read from baseline.json.

    uv run experiments/figs/blog_fig08.py   -> figures/blog/fig08_canonicality.{png,svg,pdf}
"""

import blog_b_common as B
from blog_b_common import L, bs

NAME = "fig08_canonicality"
BASE, TAUGHT = "base_q36", "q36_canon_main@800"
REG = "synthetic (60k strings) | rank | "
KINDS = [  # (row label, kind in the records, baseline.json column)
    ("Random split", "random", "syn/random"),
    ("Boundary shift", "shift", "syn/shift"),
    ("Model-likely cut", "mlikely", "mlikely/q36"),
    ("Natural quirk", "natural", "natural/q36"),
]
OFF = 0.2  # the regression sits this far below the row centre, the model above


def regression(col: str) -> L.Est:
    b = L.read_json("e6_canonicality/baseline.json")[REG + col]
    return L.est100(b["acc"], b["n"], f'e6_canonicality/baseline.json["{REG}{col}"].acc')


def main():
    bs.apply()
    data = [
        (label, L.e6_span(BASE, kind), L.e6_span(TAUGHT, kind), regression(col))
        for label, kind, col in KINDS
    ]
    fig, ax = bs.figure(bs.W2, 2.3)
    ys = B.rows(ax, [d[0] for d in data], top=0.7, bottom=0.7)
    for y, (_, base, taught, reg) in zip(ys, data, strict=True):
        B.est(ax, y - OFF, base, bs.UNTRAINED, marker="o")
        B.est(ax, y - OFF, taught, bs.DETECTOR, marker="o")
        B.est(ax, y + OFF, reg, bs.TOKENIZER, marker="o")
    bs.break_axis(ax, "x", start=50, stop=100, step=10)
    chance = bs.chance(ax, 50, axis="x")
    ax.set_xlabel("Accuracy (%)")
    bs.grid(ax)
    handles = [
        bs.handle(bs.UNTRAINED, "o", "Untrained"),
        bs.handle(bs.DETECTOR, "o", "Taught on synthetic cuts"),
        bs.handle(bs.TOKENIZER, "o", "Regression, no model"),
        chance,
    ]
    bs.legend(fig, handles, loc="outside right center", ncol=1)
    bs.title(ax, "Recognising the tokenizer’s segmentation")
    print(bs.save(fig, NAME))
    for label, b, t, r in data:
        print(f"  {label:17s} {b.v:5.1f} {b.ci()} -> {t.v:5.1f} {t.ci()}  n={b.n}; regression {r.v:5.1f} {r.ci()}")  # fmt: skip


if __name__ == "__main__":
    main()
