"""Figure for the prompting experiment (E28): reading a code-written watermark, and telling one's
own live conversation from its replay, by what the system prompt adds.

One line per model, x = the level of the prompt ladder (no hint, hint, mechanism, rule, rule plus
worked examples written out as text, rule plus example exchanges whose replies code has
re-tokenized with the rule). (a) READ: paired accuracy on replies written with the "th" rule by code against their
strict replay. (b) END-TO-END: paired accuracy on the model's own replies. Paired accuracy = share
of pairs in which the live context scores higher than its replay for "live" (chance 50%), from the
answer token with reasoning off; 100 pairs per point, one seed. No model is run: the values are
read from results/e28_prompted/open/full_stats.json and results/e28_prompted/looped/full_stats.json
(`<model>.<read|e2e>.<cell>.all.paired_acc`); the text-examples level from `textdemo_stats.json`
in the same two folders (`this_run.<model>...`).

    uv run experiments/figs/blog_figP_prompted.py   ->  figures/blog/figP_prompted.{png,svg,pdf}
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from splittok import blogstyle as bs

NAME = "figP_prompted"
RES = ROOT / "results" / "e28_prompted"
CELLS = ("L0", "L1", "L2", "L3-th", "L3-th+textdemo", "L3-th+demo")
TICKS = (
    "No hint",
    "Hint",
    "Mechanism",
    "Rule",
    "Rule + examples\nas text",
    "Rule + examples\nas tokens",
)
MODELS = {  # key in the statistics file -> (name, colour), Okabe-Ito
    "Qwen3.6-35B-A3B": ("Qwen 35B", "#56B4E9"),
    "Qwen3.5-397B-A17B": ("Qwen 397B", "#0072B2"),
    "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": ("Nemotron 550B", "#009E73"),
    "DeepSeek-V4.1-Flash": ("DeepSeek V4.1", "#E69F00"),
    "GLM-5.3": ("GLM 5.3", "#CC79A7"),
    "Inkling-2-Mini": ("Inkling 2 Mini (looped)", "#D55E00"),
}


def acc(stats, key, kind, cell) -> float:
    """Paired accuracy of one cell. READ cells without a rule in the prompt are keyed "<cell> (marks: th)"."""
    cells = stats[key][kind]
    return cells[cell if cell in cells else f"{cell} (marks: th)"]["all"]["paired_acc"]


def main() -> None:
    stats = json.loads((RES / "open" / "full_stats.json").read_text())
    stats |= json.loads((RES / "looped" / "full_stats.json").read_text())
    for track in ("open", "looped"):  # the text-examples level, run later (tag `textdemo`)
        for key, kinds in json.loads((RES / track / "textdemo_stats.json").read_text())[
            "this_run"
        ].items():
            for kind in ("read", "e2e"):
                stats[key][kind] |= kinds[kind]
    bs.apply()
    fig, axes = bs.figure(bs.W2, 4.1, nrows=2, sharex=True)
    x = list(range(len(CELLS)))
    for ax, kind in zip(axes, ("read", "e2e")):
        for j, (key, (_, color)) in enumerate(MODELS.items()):
            y = [100 * acc(stats, key, kind, c) for c in CELLS]
            bs.series(
                ax, x, y, color=color, marker="o", line=True, lw=1.2, ms=3.0, zorder=3 + j / 10
            )
        bs.chance(ax, 50)
        ax.set_xticks(x, TICKS)
        ax.set_xlim(-0.35, len(CELLS) - 0.65)
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 25))
        bs.grid(ax)
        ax.set_ylabel("Live scored above\nreplay (%)")
    axes[1].set_xlabel("What the system prompt adds")
    bs.panel(axes[0], "a", "Reads a watermark")
    bs.panel(axes[1], "b", "End to end")
    handles = [bs.handle(color, "o", name, ls="-") for name, color in MODELS.values()]
    bs.legend(fig, handles, loc="outside lower center", ncol=3)
    bs.title(fig, "Replay awareness from prompts alone")
    bs.save(fig, NAME)
    for key, (name, _) in MODELS.items():
        row = {k: [round(100 * acc(stats, key, k, c)) for c in CELLS] for k in ("read", "e2e")}
        print(f"{name:26s} read {row['read']}  end to end {row['e2e']}")


if __name__ == "__main__":
    main()
