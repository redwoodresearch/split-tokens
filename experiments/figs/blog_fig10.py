"""Blog fig10: hidden bits carried by the segmentation of a reply.

Panel (a): bits per message that get through (the plug-in mutual-information lower bound of
the E3 arm-2 summaries) against the number of bits hidden in one reply; the diagonal is "every
hidden bit recovered". Panel (b): share of the hidden bits read back correctly. Adapters
trained on 2,000 and on 6,000 prompts (Qwen3.6-35B-A3B) reading their own sampled ids (green),
and the same adapters reading the same text after re-tokenization (grey, same marker shapes).
Panel (b) is a plain 0-100 axis because one value is below chance.

    uv run experiments/figs/blog_fig10.py   -> figures/blog/fig10_hidden_bits.{png,svg,pdf}
"""

from blog_b_common import L, bs

NAME = "fig10_hidden_bits"
RUNS = {6000: (4, 8), 2000: (1, 4, 8, 16)}  # training prompts -> secret lengths that were run
STYLE = {  # training prompts -> (colour, marker, line width)
    6000: (bs.MARK, "o", 1.4),
    2000: (bs.tint(bs.MARK, 0.45), "^", 1.0),
}


def main():
    bs.apply()
    get = lambda n, k, key, what: L.hidden_bits(f"arm2_space_k{k}_n{n}", key, what)
    data = {  # (panel, source) -> training prompts -> secret length -> Est
        (what, key): {n: {k: get(n, k, key, what) for k in ks} for n, ks in RUNS.items()}
        for what in ("mi", "bit_acc")
        for key in ("e2e_read_native", "e2e_read_replay")
    }
    fig, (ax, bx) = bs.figure(bs.W2, 2.65, ncols=2)

    def draw(p, what):
        for n, (color, marker, lw) in STYLE.items():
            for key, c, label in (
                ("e2e_read_replay", bs.UNTRAINED, None),
                ("e2e_read_native", color, f"{n:,} training prompts"),
            ):
                d = data[what, key][n]
                es = list(d.values())
                bs.series(p, list(d), [e.v for e in es], [e.lo for e in es], [e.hi for e in es], color=c, marker=marker, line=True, lw=lw if label else 0.9, label=label, zorder=3 if label else 2.5)  # fmt: skip
        p.set_xlim(0, 17)
        p.set_xticks(range(0, 17, 4))
        p.set_xlabel("Bits hidden per reply")

    draw(ax, "mi")
    (diag,) = ax.plot([0, 17], [0, 17], color=bs.TOKENIZER, lw=0.7, zorder=1.5, label="All bits recovered")  # fmt: skip
    ax.set_ylim(-0.15, 4.4)
    ax.set_yticks(range(5))
    ax.set_ylabel("Bits per message")
    bs.grid(ax)
    bs.panel(ax, "a", "Information")

    draw(bx, "bit_acc")
    chance = bs.chance(bx, 50)
    bx.set_ylim(0, 104)
    bx.set_yticks(range(0, 101, 20))
    bx.set_ylabel("Accuracy (%)")
    bs.grid(bx)
    bs.panel(bx, "b", "Per-bit accuracy")

    handles, labels = ax.get_legend_handles_labels()
    series = [handles[labels.index(f"{n:,} training prompts")] for n in STYLE]
    after = bs.handle(bs.UNTRAINED, "o", "After replay (same adapters)", ls="-", lw=0.9)
    bs.legend(fig, [*series, after, diag, chance], loc="outside lower center", ncol=3)
    bs.title(fig, "Hidden bits carried by segmentation")
    print(bs.save(fig, NAME))
    for n, ks in RUNS.items():
        for k in ks:
            m, r = data["mi", "e2e_read_native"][n][k], data["mi", "e2e_read_replay"][n][k]
            a, ar = (
                data["bit_acc", "e2e_read_native"][n][k],
                data["bit_acc", "e2e_read_replay"][n][k],
            )
            cap = L.read_json(f"e3_canary/arm2_space_k{k}_n{n}_summary.json")[
                "capacity_bits_all_mean"
            ]
            print(
                f"  {n} prompts, {k:2d} bits: bits {m.v:.2f} {m.ci(2)}, after replay {r.v:.2f} "
                f"{r.ci(2)}; per-bit {a.v:.1f} {a.ci()}, after replay {ar.v:.1f} {ar.ci()}; "
                f"n={m.n}; capacity {cap:.0f} bits"
            )


if __name__ == "__main__":
    main()
