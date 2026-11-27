"""Blog figure 4: with reasoning kept, more conversations differ from their replay every turn.

One panel. Share of conversations whose live token ids differ from the re-tokenized text within the
first k exchanges, k = 1 to 20: ordinary tasks, temperature 1.0, reasoning on and kept in history,
the separate 20-exchange runs of three Qwen models. Bands: 95% Wilson intervals. The right-hand
axis is the same share read as the best balanced accuracy any detector could reach on that traffic,
50 + share / 2 (on a conversation identical to its replay every detector is at chance).

Recomputed from the per-conversation records `results/e0b_thinking/convs_light.jsonl.gz` with the
functions of the old figure (`w_q2.py`); the printed points of the 20-exchange check in
`results/e0b_thinking/tables.md` are asserted equal to the recomputation. No inference.

    uv run experiments/figs/blog_fig04.py   ->  figures/blog/fig04_signal_grows.{png,svg,pdf}
"""

from __future__ import annotations

import gzip
import json
import re

from blog_a_common import ROOT, SHORT, bs, done
from matplotlib.ticker import MultipleLocator
from w_q2 import LIGHT, TABLES, curve, first_div

MODELS = ["Qwen3.6-35B-A3B", "Qwen3.8-27B", "Qwen3.5-397B-A17B"]  # primary first: dark to light
KS = range(1, 21)


def load() -> dict[str, list[tuple]]:
    """model -> [(k, differing within the first k exchanges, conversations, lo, hi)]."""
    convs: dict = {m: [] for m in MODELS}
    with gzip.open(ROOT / LIGHT, "rt") as f:
        for line in f:
            c = json.loads(line)
            if (c["mix"], c["temperature"], c["set"]) == ("ordinary", 1.0, "long"):
                convs[c["model"]].append((c["K"], first_div(s["turn"] for s in c["spans"])))
    out = {m: curve(convs[m], KS) for m in MODELS}
    text = (ROOT / TABLES).read_text()
    t8 = text[text.index("Check against directly generated long ordinary conversations") :]
    for m in MODELS:
        assert len(out[m]) == 20 and len({n for _, _, n, *_ in out[m]}) == 1  # all reach 20
        row = next(ln for ln in t8.splitlines() if ln.startswith(f"| {m} |"))
        want = dict(re.findall(r"k=(\d+): ([\d.]+)% \[", row))
        got = {str(k): f"{100 * a / n:.1f}" for k, a, n, *_ in out[m]}
        assert len(want) == 7 and all(got[k] == v for k, v in want.items()), (m, want)
    return out


def main() -> None:
    data = load()
    bs.apply()
    fig, ax = bs.figure(height=3.3)
    bs.ygrid(ax)
    for m, shade in zip(MODELS, bs.MODEL_SHADES, strict=True):
        ks = [p[0] for p in data[m]]
        y = [100 * p[1] / p[2] for p in data[m]]
        ax.fill_between(ks, [100 * p[3] for p in data[m]], [100 * p[4] for p in data[m]], color=shade, alpha=0.13, lw=0, zorder=2)  # fmt: skip
        ax.plot(ks, y, color=shade, zorder=3)
        bs.point(ax, ks[-1], y[-1], color=shade, size=5.5, zorder=4, clip_on=False)
    ends = {m: 100 * data[m][-1][1] / data[m][-1][2] for m in MODELS}
    for m, dy, va in zip(MODELS, (9, 12, -12), ("bottom", "bottom", "top"), strict=True):
        bs.label(ax, 20, ends[m], f"{SHORT[m]}   {ends[m]:.1f}", dx=2, dy=dy, ha="right", va=va)
    ax.set_xlim(0.4, 20.5)
    ax.set_ylim(-0.7, 100)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("exchanges so far")
    ax.set_ylabel("conversations that differ from replay (%)")
    bs.chance(ax, 0)  # no differing conversations: the right-hand axis is at 50
    ax.spines["bottom"].set_visible(False)  # the dashed chance line is the baseline
    right = ax.secondary_yaxis("right", functions=(lambda s: 50 + s / 2, lambda a: 2 * (a - 50)))
    right.set_yticks(range(50, 101, 10))
    right.tick_params(length=0)
    right.spines["right"].set_visible(False)
    right.set_ylabel("best possible detector accuracy (%)")
    bs.title(fig, "With reasoning kept, more conversations differ from replay every turn")
    done(fig, "fig04_signal_grows")
    for m in MODELS:
        pts = {k: (100 * a / n, 100 * lo, 100 * hi, n) for k, a, n, lo, hi in data[m]}
        print(m, "  ".join(f"k={k}: {pts[k][0]:.1f} [{pts[k][1]:.1f}, {pts[k][2]:.1f}]" for k in (1, 5, 10, 20)), f"n={pts[1][3]}")  # fmt: skip


if __name__ == "__main__":
    main()
