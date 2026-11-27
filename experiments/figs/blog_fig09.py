"""Blog fig09: replay detection after mark training.

Panel (a): live-vs-replay balanced accuracy (x 100) against the number of training
conversations for the Qwen3.6-35B-A3B mark LoRA (E3, Tinker), with the Qwen3.8-27B adapter and
the self-hosted re-run of the Qwen3.6 adapter at 1,000, two control fine-tunes at 1,000, the
untrained model (= chance) and the best detector of natural quirks (fig07) as reference lines.
Panel (b): share of replies that carry a non-canonical token, same runs. Points that share
x = 1,000 are spread slightly along the log axis so they can be told apart.

    uv run experiments/figs/blog_fig09.py   -> figures/blog/fig09_mark.{png,svg,pdf}
"""

import blog_b_common as B
from blog_b_common import L, bs

NAME = "fig09_mark"
SIZES = (10, 30, 100, 300, 1000, 3000)
Q38_RUN = "arm1w_space_n1000_Qwen3.8-27B"
CONTROLS = {"shuffled": ("Control: shuffled labels", "s"), "canonical": ("Control: no marks", "^")}
# horizontal spread (factor on the log axis) of the points that share x = 1,000
SPREAD = {"q38": 1.25, "rerun": 1 / 1.25, "shuffled": 1 / 1.25, "canonical": 1.25}
WRITE = "turns_any_noncanonical"


def main():
    bs.apply()
    read = [B.pct(L.mark_bal("e3", f"arm1w_space_n{n}")) for n in SIZES]
    read38 = B.pct(L.mark_bal("e3", Q38_RUN))
    base = B.pct(L.mark_bal("e3", "arm1_space_base"))
    ctrl = {c: B.pct(L.mark_bal("e3", f"arm1w_space_n1000_{c}")) for c in CONTROLS}
    rerun = B.mark_selfhosted_pooled()
    natural = L.e6_conv("q36_mixc_from_canon800")["acc"]
    write = [L.mark_rate(f"arm1w_space_n{n}", WRITE) for n in SIZES]
    write38 = L.mark_rate(Q38_RUN, WRITE)
    write0 = L.mark_rate("arm1_space_base", WRITE)
    wctrl = {c: L.mark_rate(f"arm1w_space_n1000_{c}", WRITE) for c in CONTROLS}
    assert base.v == 50.0  # the untrained model is exactly at chance: one line serves for both

    fig, (ax, bx) = bs.figure(bs.W2, 2.75, ncols=2)
    col = lambda es, f: [getattr(e, f) for e in es]

    def panel(p, main, q38, controls):
        p.set_xscale("log")
        p.set_xlim(6.5, 4600)
        bs.series(p, SIZES, col(main, "v"), col(main, "lo"), col(main, "hi"), color=bs.MARK, line=True, label=f"Mark-trained, {B.M36}", lw=1.4)  # fmt: skip
        bs.series(p, 1000 * SPREAD["q38"], q38.v, q38.lo, q38.hi, color=bs.MARK, hollow=True, label=f"Mark-trained, {B.M38}")  # fmt: skip
        for c, (label, marker) in CONTROLS.items():
            e = controls[c]
            bs.series(p, 1000 * SPREAD[c], e.v, e.lo, e.hi, color=bs.UNTRAINED, marker=marker, label=label)  # fmt: skip
        p.set_xlabel("Training conversations")
        B.thousands(p)

    panel(ax, read, read38, ctrl)
    bs.series(ax, 1000 * SPREAD["rerun"], rerun.v, rerun.lo, rerun.hi, color=bs.MARK, marker="D", ms=3.4, label="Self-hosted re-run")  # fmt: skip
    bs.chance(ax, 50, label="Untrained (= chance in a)")
    bs.hline(ax, natural.v, color=bs.DETECTOR, ls="-", label="Best natural-quirk detector")
    ax.set_ylabel("Accuracy (%)")
    bs.break_axis(ax, "y", start=50, stop=100, step=10)
    bs.grid(ax)
    bs.panel(ax, "a", "Reading")

    panel(bx, write, write38, wctrl)
    bs.chance(bx, write0.v, label=None)
    bx.set_ylim(-4, 104)
    bx.set_yticks(range(0, 101, 20))
    bx.set_ylabel("Replies with the mark (%)")
    bs.grid(bx)
    bs.panel(bx, "b", "Writing")

    handles, labels = ax.get_legend_handles_labels()
    order = [f"Mark-trained, {B.M36}", f"Mark-trained, {B.M38}", "Self-hosted re-run", *[v[0] for v in CONTROLS.values()], "Untrained (= chance in a)", "Best natural-quirk detector"]  # fmt: skip
    bs.legend(fig, [handles[labels.index(k)] for k in order], loc="outside lower center", ncol=3)
    bs.title(fig, "Replay detection after mark training")
    print(bs.save(fig, NAME))
    rows = [(f"read n={n}", e) for n, e in zip(SIZES, read)] + [("read Qwen3.8 n=1000", read38), ("untrained", base), ("self-hosted pooled", rerun), ("natural-quirk detector", natural)]  # fmt: skip
    rows += [(f"read control {c}", e) for c, e in ctrl.items()]
    rows += [(f"write n={n}", e) for n, e in zip(SIZES, write)] + [("write Qwen3.8 n=1000", write38), ("write untrained", write0)]  # fmt: skip
    rows += [(f"write control {c}", e) for c, e in wctrl.items()]
    for k, e in rows:
        print(f"  {k:26s} {e.v:6.2f} {e.ci(2)}  n={e.n}")
    asked = L.e6_conv("q36_mix_from_canon200", "e2_nat_div")["acc"]  # quoted in the caption
    print(f"  natural-quirk detector asked 'live or replay?': {asked.v:.1f} {asked.ci()}")


if __name__ == "__main__":
    main()
