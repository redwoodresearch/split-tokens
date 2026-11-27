"""Blog fig07: detectors trained on natural quirks, and what the best E2 detector reads.

Panel (a): five training recipes on one test set (E2's held-out conversations whose live ids
differ from their replay), single-context accuracy, Qwen3.6-35B-A3B (filled) and Qwen3.8-27B
(open; no run of the auxiliary-target recipe). Panel (b): the auxiliary-target detector of
Qwen3.6 on its own quirks and on four other tests, same metric. Both panels share one 0-100
axis, because panel (b) has values below chance. Every value is read from committed result
files through the loaders of the old Q5 figure (w_q58_lib.py).

    uv run experiments/figs/blog_fig07.py   -> figures/blog/fig07_detectors.{png,svg,pdf}
"""

import blog_b_common as B
from blog_b_common import Q36, Q38, L, bs

NAME = "fig07_detectors"
DET59 = "q36_s2f_auxq_s0"  # auxiliary quote target + distance curriculum (Qwen3.6 only)
RECIPES = [  # (row label, colour, run of Qwen3.6, run of Qwen3.8 or None)
    ("Untrained", bs.UNTRAINED, "base_q36", "base_q38"),
    ("Answer only", bs.DETECTOR, "q36_nat_all_s0", "q38_nat_all_s0"),
    ("Synthetic splits", bs.DETECTOR, "q36_synpre_s0", "q38_synpre_s0"),
    ("Auxiliary target", bs.DETECTOR, DET59, None),
    ("Canonicality first", bs.DETECTOR, "q36_mixc_from_canon800", "q38_mixc_from_canon200"),
]


def recipe(model, run):
    if run is None:
        return None
    if "mixc" in run:  # E6: canonicality pretraining, then natural pairs
        return L.e6_conv(run)["acc"]
    return L.e2_overview(model, run)["acc"]


def other_tests():
    """The auxiliary-target detector on other test sets (metrics.json q36.<run>.<section>)."""
    m = L.read_json("e2_detector/metrics.json")["q36"][DET59]

    def one(section, label, name, keep=None):
        key = next(k for k in m[section] if k.startswith(label))
        where = f'q36.{DET59}.{section}["{key[:50]}"]'
        return L.e2_metric(m[section][key], where, DET59, name, keep)

    tc = lambda r: r["meta"]["token_count_diff"]
    dose = "token count native - replay: "
    return [
        ("Own quirks", L.e2_overview(Q36, DET59)),
        ("Other model’s quirks", one("cue", "cross-model: natural divergent", "xq38_nat_div")),
        ("More live tokens", one("dose", dose + ">0", "nat_div", lambda r: tc(r) > 0)),
        ("Fewer live tokens", one("dose", dose + "<0", "nat_div", lambda r: tc(r) < 0)),
        ("Forged cut", one("cue", "forge: own native tokens", "forge")),
    ]


def main():
    bs.apply()
    a = [(lab, c, recipe(Q36, r36), recipe(Q38, r38)) for lab, c, r36, r38 in RECIPES]
    b = other_tests()
    q36 = L.read_json("e2_detector/metrics.json")["q36"]
    assert q36["tokenizer_baseline"]["nat_div"]["acc"] == 1.0
    fig, (ax_a, ax_b) = bs.figure(bs.W2, 3.45, nrows=2, sharex=True)

    ya = B.rows(ax_a, [r[0] for r in a])
    for y, (_, color, e36, e38) in zip(ya, a, strict=True):
        B.est(ax_a, y - B.DODGE, e36, color)
        if e38 is not None:
            B.est(ax_a, y + B.DODGE, e38, color, hollow=True)
    chance = bs.chance(ax_a, 50, axis="x")
    tok = bs.ceiling(ax_a, 100, axis="x")
    bs.panel(ax_a, "a", "Training recipe")

    yb = B.rows(ax_b, [r[0] for r in b])
    for y, (_, d) in zip(yb, b, strict=True):
        B.est(ax_b, y, d["acc"], bs.DETECTOR)
    bs.chance(ax_b, 50, axis="x", label=None)
    bs.panel(ax_b, "b", "What the auxiliary-target detector reads")
    ax_b.set_xlim(0, 104)
    ax_b.set_xticks(range(0, 101, 20))
    ax_b.set_xlabel("Accuracy (%)")
    for ax in (ax_a, ax_b):
        bs.grid(ax)

    handles = [
        bs.handle(bs.UNTRAINED, "o", "Untrained"),
        bs.handle(bs.DETECTOR, "s", "Trained detector"),
        *B.models(),
        chance,
        tok,
    ]
    bs.legend(fig, handles, loc="outside lower center", ncol=3)
    bs.title(fig, "Detectors trained on natural quirks")
    print(bs.save(fig, NAME))
    for lab, _, e36, e38 in a:
        s38 = "-" if e38 is None else f"{e38.v:5.1f} {e38.ci()} n={e38.n}"
        print(f"  a {lab:20s} Qwen3.6 {e36.v:5.1f} {e36.ci()} n={e36.n}   Qwen3.8 {s38}")
    for lab, d in b:
        e, p = d["acc"], d["paired"]
        print(f"  b {lab:22s} {e.v:5.1f} {e.ci()} n={e.n}   within pair {p.v:5.1f} {p.ci()}")
    # quoted in the caption, not drawn
    forge = next(v for k, v in q36[DET59]["cue"].items() if k.startswith("forge: own native"))
    print(
        f"  forged cut: own tokens called live {100 * forge['live_pos'][0]:.1f}%, forgery called "
        f"live {100 * forge['live_neg'][0]:.1f}%; tokenizer check on it "
        f"{100 * q36['tokenizer_baseline']['forge']['acc']:.0f}"
    )
    asked = L.e6_conv("q36_mix_from_canon200", "e2_nat_div")["acc"]
    print(f"  canonicality-first detector asked 'live or replay?': {asked.v:.1f} {asked.ci()}")
    p36, p38 = (
        L.e6_conv("q36_mixc_from_canon800")["paired"],
        L.e6_conv("q38_mixc_from_canon200")["paired"],
    )
    print(
        f"  canonicality first, within pair: Qwen3.6 {p36.v:.1f} {p36.ci()}, Qwen3.8 {p38.v:.1f} {p38.ci()}"
    )


if __name__ == "__main__":
    main()
