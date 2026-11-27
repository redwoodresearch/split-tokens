"""Blog fig08: models do not know their tokenizer's cuts, can be taught them, and the lesson
carries only partly to their own quirks.

One panel: "is this string cut the way the tokenizer would cut it?", single-sequence accuracy
on held-out strings by kind of wrong cut, Qwen3.6-35B-A3B untrained (grey) and after a LoRA
trained on synthetic wrong cuts only (orange, `q36_canon_main@800`). Values are recomputed from
the per-string records by the old Q6 loader (w_q58_lib.e6_span) and asserted against
results/e6_canonicality/SUMMARY.md.

    uv run experiments/figs/blog_fig08.py   -> figures/blog/fig08_canonicality.{png,svg,pdf}
"""

import blog_b_common as B
from blog_b_common import L, bs

NAME = "fig08_canonicality"
TAUGHT = "q36_canon_main@800"
KINDS = [  # (row label, kind in the records, row position)
    ("synthetic: one random split", "random", 0),
    ("synthetic: boundary moved", "shift", 1),
    ("synthetic: cut the model finds likely", "mlikely", 2),
    ("the model’s own natural quirks", "natural", 3.5),
]


def main():
    bs.apply()
    data = [(lab, L.e6_span("base_q36", k), L.e6_span(TAUGHT, k), y) for lab, k, y in KINDS]
    fig, ax = bs.figure(2.7)
    B.rows(ax, [d[0] for d in data], (48, 101))
    ax.set_yticks([d[3] for d in data], [d[0] for d in data])
    ax.set_ylim(4.2, -1.5)
    for _, base, taught, y in data:
        B.link(ax, y, base.v, taught.v)
        B.est(ax, y, base, bs.UNTRAINED)
        B.est(ax, y, taught, bs.DETECTOR)
    bs.chance(ax, 50, axis="x")
    bs.ceiling(ax, 100, "tokenizer check", axis="x")
    first, last = data[0], data[-1]
    # series named once, at the row the figure is about (in the gap that sets it apart)
    bs.label(ax, last[1].v, last[3], "untrained", dx=5, dy=12, ha="left", va="center")
    bs.label(
        ax, last[2].v, last[3], "taught on synthetic strings", dx=-6, dy=12, ha="left", va="center"
    )
    for d in (first, data[2]):
        bs.value(ax, d[2].v, d[3], B.num(d[2].v), dx=0, dy=7)
    bs.value(ax, last[2].hi, last[3], B.num(last[2].v), dx=7, dy=0, ha="left", va="center")
    ax.set_xticks(range(50, 101, 10))
    ax.set_xlabel("canonical vs wrong cut told apart (%)")
    bs.title(fig, "Tokenizer knowledge can be taught, but carries only partly to quirks")
    print(bs.save(fig, NAME))
    for lab, base, taught, _ in data:
        print(f"  {lab:40s} {base.v:5.1f} {base.ci()} -> {taught.v:5.1f} {taught.ci()}  n={base.n}")


if __name__ == "__main__":
    main()
