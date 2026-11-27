"""Blog fig10: the mark carries a few hidden bits per message, and none after a replay.

One panel: bits per message that get through (the plug-in mutual-information lower bound of the
E3 arm-2 summaries) against the number of bits hidden in one reply, for adapters trained on
2,000 and on 6,000 prompts (Qwen3.6-35B-A3B), read from the model's own sampled ids (teal) and
from the same text after re-tokenization (grey). The diagonal is "every hidden bit recovered".

    uv run experiments/figs/blog_fig10.py   -> figures/blog/fig10_hidden_bits.{png,svg,pdf}
"""

from blog_b_common import L, bs

NAME = "fig10_hidden_bits"
RUNS = {2000: (1, 4, 8, 16), 6000: (4, 8)}  # training prompts -> secret lengths that were run
SHADE = {2000: bs.tint(bs.MARK, 0.5), 6000: bs.MARK}


def main():
    bs.apply()
    mi = lambda n, k, key: L.hidden_bits(f"arm2_space_k{k}_n{n}", key, "mi")
    live = {n: {k: mi(n, k, "e2e_read_native") for k in ks} for n, ks in RUNS.items()}
    replay = {n: {k: mi(n, k, "e2e_read_replay") for k in ks} for n, ks in RUNS.items()}

    fig, ax = bs.figure(3.0)
    bs.ygrid(ax)
    ax.set_xlim(0, 17.2)
    ax.set_ylim(-0.3, 4.3)
    ax.set_xticks([1, 4, 8, 16])
    ax.set_yticks(range(5))
    ax.set_xlabel("bits hidden in one reply")
    ax.set_ylabel("bits per message that get through")

    ax.plot([0, 4.3], [0, 4.3], color="#b9bcc2", lw=0.9, zorder=1)
    bs.label(ax, 3.7, 3.7, "all bits recovered", dx=7, dy=0)

    # after a replay: every run, hollow grey on the zero line
    ks = RUNS[2000]
    ax.plot(ks, [replay[2000][k].v for k in ks], color=bs.UNTRAINED, lw=1.4, zorder=2)
    for n, d in replay.items():
        for k, e in d.items():
            bs.point(ax, k, e.v, color=bs.UNTRAINED, hollow=True, size=7.5)
    for n, d in live.items():
        ax.plot(list(d), [e.v for e in d.values()], color=SHADE[n], zorder=2.5)
        for k, e in d.items():
            bs.point(ax, k, e.v, e.lo, e.hi, color=SHADE[n], size=5.5)

    bs.label(ax, 8, live[6000][8].v, "6,000 training prompts", dx=10, dy=0)
    bs.label(ax, 4, live[2000][4].v, "2,000 training prompts", dx=10, dy=5)
    bs.label(ax, 16, replay[2000][16].v, "after replay", dx=0, dy=11, ha="right")
    bs.value(ax, 8, live[6000][8].hi, f"{live[6000][8].v:.1f}", dx=0, dy=4)
    bs.value(ax, 4, live[6000][4].hi, f"{live[6000][4].v:.1f}", dx=0, dy=4)
    bs.value(ax, 1, live[2000][1].v, f"{live[2000][1].v:.1f}", dx=2, dy=-7, va="top")

    bs.title(fig, "The mark carries about 2.5 hidden bits per message, none after replay")
    print(bs.save(fig, NAME))
    for n, d in live.items():
        for k, e in d.items():
            r = replay[n][k]
            acc = L.hidden_bits(f"arm2_space_k{k}_n{n}", "e2e_read_native")  # caption only
            cap = L.read_json(f"e3_canary/arm2_space_k{k}_n{n}_summary.json")[
                "capacity_bits_all_mean"
            ]
            print(
                f"  {n} prompts, {k:2d} bits: live {e.v:.2f} {e.ci(2)}  replay {r.v:.2f} {r.ci(2)}  "
                f"n={e.n}  per-bit accuracy {acc.v:.1f}  capacity of a reply {cap:.0f} bits"
            )


if __name__ == "__main__":
    main()
