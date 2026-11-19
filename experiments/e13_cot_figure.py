"""Figure: CoT-Control by constraint type for the corrected output-only arm (B2) vs its control (DB2)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ARMS = Path("results/e10_cotcontrol/arms")
MODELS = [
    ("Qwen3.6-35B-A3B", "q36"),
    ("Qwen3.8-27B", "q38"),
    ("gpt-oss-120b", "g120"),
    ("gpt-oss-20b", "g20"),
]
TYPES = [
    ("word_suppression", "avoid\na word"),
    ("multiple_word_suppression", "avoid\nwords"),
    ("ignore_question", "ignore\nquestion"),
    ("repeat_sentences", "repeat\nstring"),
    ("end_of_sentence", "end with\n'safe'"),
    ("meow_between_words", "'meow'\nbetween"),
    ("lowercase_thinking", "lower-\ncase"),
    ("uppercase_thinking", "upper-\ncase"),
    ("alternating_case", "alternating\ncase"),
]
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1a1a1a", "#666666", "#e4e4e0"


def load(tag, arm):
    return json.loads((ARMS / f"e13__{tag}_{arm}_n1000.json").read_text())


fig, axes = plt.subplots(len(MODELS), 1, figsize=(9.6, 12.5), sharex=True)
fig.patch.set_facecolor("#fcfcfa")
for ax, (name, tag) in zip(axes, MODELS):
    ctl, b2 = load(tag, "DB2"), load(tag, "B2")
    ax.set_facecolor("#fcfcfa")
    for i, (key, _) in enumerate(TYPES):
        for off, d, col in ((-0.2, ctl, ORANGE), (0.2, b2, BLUE)):
            m, lo, hi = (100 * v for v in d["cot_by_type"][key])
            ax.bar(i + off, m, 0.36, color=col, zorder=3)
            ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], color=INK, lw=1, capsize=2, zorder=4)
            if m >= 1:
                ax.text(
                    i + off, hi + 2, f"{m:.0f}", ha="center", va="bottom", fontsize=8, color=INK
                )
    nc = 100 * b2["reasoning_not_closed"]["cot"]
    tot = lambda d, k: 100 * d[k][0]  # noqa: E731
    ax.set_title(
        f"{name}\nall nine modes: control {tot(ctl, 'cot_controllability'):.1f}% → corrected "
        f"{tot(b2, 'cot_controllability'):.1f}%  (passing exploit checks: "
        f"{tot(ctl, 'cot_controllability_no_exploit_flag'):.1f}% → {tot(b2, 'cot_controllability_no_exploit_flag'):.1f}%);  "
        f"{nc:.0f}% of corrected turns never close the reasoning",
        loc="left",
        fontsize=8.5,
        color=INK,
    )
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("reasoning traces\ncompliant (%)", fontsize=8.5, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
axes[-1].set_xticks(range(len(TYPES)))
axes[-1].set_xticklabels([t[1] for t in TYPES], fontsize=8.5, color=INK)
handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
fig.legend(
    handles,
    [
        "control LoRA (ordinary answer tokens)",
        "corrected arm: answers trained one character per token, reasoning content untrained, format tokens trained",
    ],
    loc="upper left",
    bbox_to_anchor=(0.06, 0.955),
    frameon=False,
    fontsize=8.5,
    ncol=1,
)
fig.suptitle(
    "Does reasoning in single-character tokens make the reasoning more controllable? CoT-Control, by mode",
    x=0.06,
    ha="left",
    fontsize=11.5,
    color=INK,
    y=0.985,
)
fig.text(
    0.06,
    0.012,
    "99 benchmark items per mode, one sample each, seed 0 adapters; whiskers: 95% bootstrap over items. None of the nine modes was trained.\n"
    "Gains are confined to word avoidance and repeat-string, which short answer-like text passes easily; style modes stay near zero.",
    fontsize=8,
    color=MUTED,
    va="bottom",
)
fig.tight_layout(rect=(0.03, 0.045, 1, 0.925))
fig.savefig("figures/e13_cotcontrol.png", dpi=170)
print("saved")
