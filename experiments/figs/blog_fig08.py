"""Blog fig08: recognising the tokenizer's own segmentation, before and after being taught it.

One panel: "is this string cut the way the tokenizer would cut it?", single-sequence accuracy
on held-out strings by kind of wrong cut. Grey = untrained model, vermilion = the same model
after a LoRA trained on synthetic wrong cuts only (`q36_canon_main@800`, `q38_canon_main@400`),
filled = Qwen3.6-35B-A3B, open = Qwen3.8-27B, black diamond = a logistic regression given the
tokenizer's merge table (no model; Qwen3.6's strings). Model values are recomputed from the
per-string records by the old Q6 loader (w_q58_lib.e6_span) and asserted against
results/e6_canonicality/SUMMARY.md; the regression is read from baseline.json.

    uv run experiments/figs/blog_fig08.py   -> figures/blog/fig08_canonicality.{png,svg,pdf}
"""

import blog_b_common as B
from blog_b_common import L, bs

NAME = "fig08_canonicality"
RUNS = {"36": ("base_q36", "q36_canon_main@800"), "38": ("base_q38", "q38_canon_main@400")}
REG = "synthetic (60k strings) | rank | "
KINDS = [  # (row label, kind in the records, baseline.json column for Qwen3.6, for Qwen3.8)
    ("Random split", "random", "syn/random", "syn/random"),
    ("Boundary shift", "shift", "syn/shift", "syn/shift"),
    ("Model-likely cut", "mlikely", "mlikely/q36", "mlikely/q38"),
    ("Natural quirk", "natural", "natural/q36", "natural/q38"),
]
OFF = 0.24  # the two models sit this far above / below the row centre


def regression(col: str) -> L.Est:
    b = L.read_json("e6_canonicality/baseline.json")[REG + col]
    return L.est100(b["acc"], b["n"], f'e6_canonicality/baseline.json["{REG}{col}"].acc')


def main():
    bs.apply()
    data = []
    for label, kind, c36, c38 in KINDS:
        m = {
            k: (L.e6_span(base, kind), L.e6_span(taught, kind))
            for k, (base, taught) in RUNS.items()
        }
        data.append((label, m, regression(c36), regression(c38)))
    fig, ax = bs.figure(bs.W2, 2.55)
    ys = B.rows(ax, [d[0] for d in data], top=0.7, bottom=0.7)
    for y, (_, m, reg, _) in zip(ys, data, strict=True):
        for k, dy, hollow in (("36", -OFF, False), ("38", OFF, True)):
            B.est(ax, y + dy, m[k][0], bs.UNTRAINED, hollow=hollow)
            B.est(ax, y + dy, m[k][1], bs.DETECTOR, hollow=hollow)
        B.est(ax, y, reg, bs.TOKENIZER, marker="D", ms=3.4)
    bs.break_axis(ax, "x", start=50, stop=100, step=10)
    ax.set_xlim(right=104.5)  # keep the tokenizer line clear of the frame
    chance = bs.chance(ax, 50, axis="x")
    tok = bs.ceiling(ax, 100, axis="x")
    ax.set_xlabel("Accuracy (%)")
    bs.grid(ax)
    handles = [
        bs.handle(bs.UNTRAINED, "o", "Untrained"),
        bs.handle(bs.DETECTOR, "s", "Taught on synthetic cuts"),
        bs.handle(bs.TOKENIZER, "D", "Regression, no model", ms=3.4),
        *B.models(),
        chance,
        tok,
    ]
    bs.legend(fig, handles, loc="outside right center", ncol=1)
    bs.title(ax, "Recognising the tokenizer’s segmentation")
    print(bs.save(fig, NAME))
    for label, m, r36, r38 in data:
        for k in RUNS:
            b, t = m[k]
            print(f"  {label:17s} Qwen3.{'6' if k == '36' else '8'}: {b.v:5.1f} {b.ci()} -> {t.v:5.1f} {t.ci()}  n={b.n}")  # fmt: skip
        print(f"  {label:17s} regression: {r36.v:5.1f} {r36.ci()} (Qwen3.6 strings), {r38.v:5.1f} {r38.ci()} (Qwen3.8)")  # fmt: skip


if __name__ == "__main__":
    main()
