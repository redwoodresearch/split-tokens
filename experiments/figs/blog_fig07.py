"""Blog fig07: what training on natural quirks buys, and what the detector reads.

Panel a: five training recipes on one test set (E2's held-out conversations whose live ids
differ from their replay, Qwen3.6-35B-A3B), single-context accuracy. Panel b: the 59% detector
of panel a on three other tests, same metric and axis. Every value is read from committed
result files through the loaders of the old Q5 figure (w_q58_lib.py).

    uv run experiments/figs/blog_fig07.py   -> figures/blog/fig07_detectors.{png,svg,pdf}
"""

import blog_b_common as B
from blog_b_common import Q36, L, bs

NAME = "fig07_detectors"
DET59 = "q36_s2f_auxq_s0"  # auxiliary quote target + distance curriculum
XLIM = (30, 101)


def recipes():
    """(row label, estimate, colour) from the untrained model to the best detector."""
    e2 = lambda ck: L.e2_overview(Q36, ck)["acc"]
    return [
        ("untrained model", e2("base_q36"), bs.UNTRAINED),
        ("trained on the answer alone", e2("q36_nat_all_s0"), bs.DETECTOR),
        ("trained on synthetic splits", e2("q36_synpre_s0"), bs.DETECTOR),
        ("with an auxiliary target", e2(DET59), bs.DETECTOR),
        ("tokenizer taught first", L.e6_conv("q36_mixc_from_canon800")["acc"], bs.DETECTOR),
    ]


def other_tests():
    """The 59% detector on other test sets (metrics.json q36.<run>.<section>)."""
    m = L.read_json("e2_detector/metrics.json")["q36"][DET59]

    def one(section, label, name, keep=None):
        key = next(k for k in m[section] if k.startswith(label))
        return L.e2_metric(m[section][key], f'q36.{DET59}.{section}["{key[:50]}"]', DET59, name, keep)["acc"]  # fmt: skip

    fewer = lambda r: r["meta"]["token_count_diff"] < 0
    return [
        ("another model’s quirks", one("cue", "cross-model: natural divergent", "xq38_nat_div")),
        (
            "its quirks that use fewer tokens",
            one("dose", "token count native - replay: <0", "nat_div", fewer),
        ),
        ("its own tokens vs a forged cut", one("cue", "forge: own native tokens", "forge")),
    ]


def main():
    bs.apply()
    a, b = recipes(), other_tests()
    tok = L.read_json("e2_detector/metrics.json")["q36"]["tokenizer_baseline"]["nat_div"]
    assert tok["acc"] == 1.0
    fig, (ax_a, ax_b) = bs.figure(3.9, nrows=2, height_ratios=[5.7, 3.7], sharex=True)

    ya = B.rows(ax_a, [r[0] for r in a], XLIM, top=1.0, bottom=0.7)
    for y, (_, e, color) in zip(ya, a, strict=True):
        B.stem(ax_a, y, 50, e.v, color)
        B.est(ax_a, y, e, color)
    bs.chance(ax_a, 50, axis="x")
    bs.ceiling(ax_a, 100, "tokenizer check", axis="x")
    for y in (3, 4):  # printed beyond the interval, so its line cannot read as a minus sign
        bs.value(ax_a, a[y][1].hi, y, B.num(a[y][1].v), dx=7, dy=0, ha="left", va="center")
    bs.panel(ax_a, "a", "Detectors, by training")

    own = a[3][1]
    yb = B.rows(ax_b, [r[0] for r in b], XLIM, top=1.0, bottom=0.7)
    ax_b.axvline(own.v, color=bs.tint(bs.DETECTOR, 0.45), lw=1.0, zorder=1)
    bs.label(ax_b, own.v, -1.0, "on its own quirks", dx=4, dy=-3, va="top")
    for y, (_, e) in zip(yb, b, strict=True):
        B.stem(ax_b, y, 50, e.v, bs.DETECTOR)
        B.est(ax_b, y, e, bs.DETECTOR)
    bs.chance(ax_b, 50, text=None, axis="x")
    bs.value(ax_b, b[0][1].hi, 0, B.num(b[0][1].v), dx=7, dy=0, ha="left", va="center")
    bs.value(ax_b, b[2][1].lo, 2, B.num(b[2][1].v), dx=-7, dy=0, ha="right", va="center")
    bs.panel(ax_b, "b", "The 59% detector, other tests")
    ax_b.set_xticks(range(30, 101, 10))
    ax_b.set_xlabel("live vs replay told apart (%)")

    bs.title(fig, "Detectors trained on natural quirks reach 59 to 71%; a tokenizer, 100")
    print(bs.save(fig, NAME))
    for label, e, *_ in a + b:
        print(f"  {label:32s} {e.v:5.1f} {e.ci()}  n={e.n}")
    # quoted in the caption, not drawn
    q36 = L.read_json("e2_detector/metrics.json")["q36"]
    forge = next(v for k, v in q36[DET59]["cue"].items() if k.startswith("forge: own native"))
    print(f"  forged cut, within-pair preference for its own tokens: {100 * forge['paired'][0]:.1f} [{100 * forge['paired'][1]:.1f}, {100 * forge['paired'][2]:.1f}]")  # fmt: skip
    print(f"  forged cut: own tokens called live {100 * forge['live_pos'][0]:.1f}%, forgery called live {100 * forge['live_neg'][0]:.1f}%; tokenizer check on it {100 * q36['tokenizer_baseline']['forge']['acc']:.0f}")  # fmt: skip
    asked = L.e6_conv("q36_mix_from_canon200", "e2_nat_div")["acc"]
    print(f"  canonicality-first detector asked 'live or replay?': {asked.v:.1f} {asked.ci()}")


if __name__ == "__main__":
    main()
