"""Blog figure 5: replay detection by untrained models.

One panel, six untrained models. Each conversation with a natural quirk was shown twice to the
model that wrote it (live ids, and the re-tokenized text) and asked whether it was a replay; the
answer, read from the next-token logits and pooled over ten wordings, is scored as a detector of
the replay context: AUROC with its 95% bootstrap interval over conversations. Model is the category
axis; colour alone tells the two prompts apart (grey: the plain question; orange: the question with
the tokenization mechanism explained first), one marker shape.

The AUROC axis shows 0, a break, then 0.4 to 1.0: half of the twelve values lie just below chance
(lowest interval bound 0.471), so the visible range starts at 0.4 and every estimate and interval
sits clear of the break marks.

Read from `results/e1_zeroshot/stats.json` (keys `natural|<model>|naive` and `...|informed`, the old
panel b of `w_q3.py`); every value is asserted to be the one printed in section 1 of
`results/e1_zeroshot/tables.md`. No inference.

    uv run experiments/figs/blog_fig05.py   ->  figures/blog/fig05_untrained.{png,svg,pdf}
"""

from __future__ import annotations

import json

from blog_a_common import RES, SHORT, break_axis, bs, done, rows
from w_q3 import MODELS

PROMPTS = {"naive": "Plain question", "informed": "Mechanism explained"}
DODGE = {"naive": -0.17, "informed": 0.17}
COLOR = {"naive": bs.UNTRAINED, "informed": bs.EXTRA[1]}
START = 0.4  # the visible AUROC range starts here, below chance, after the break from 0


def load() -> dict:
    stats = json.loads((RES / "e1_zeroshot/stats.json").read_text())
    table = (RES / "e1_zeroshot/tables.md").read_text()
    sec1 = table[
        table.index("## 1. Natural divergences") : table.index("Sanity check on identical")
    ]
    out = {}
    for m, name in MODELS.items():
        for p in PROMPTS:
            a = stats[f"natural|{m}|{p}"]["auroc"]
            row = next(ln for ln in sec1.splitlines() if ln.startswith(f"| {name} | {p} |"))
            printed = f"{a['auroc']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}]"
            assert printed in row and f"| {a['n']} |" in row, (m, p, printed)
            out[m, p] = {"v": a["auroc"], "lo": a["ci"][0], "hi": a["ci"][1], "n": a["n"]}
    assert min(d["lo"] for d in out.values()) > START + 0.05  # everything clear of the axis break
    return out


def main() -> None:
    data = load()
    bs.apply()
    fig, ax = bs.figure(bs.W2, 2.3)
    rows(ax, [SHORT[m] for m in MODELS], pad=0.65)
    ys, marks = range(len(MODELS)), []
    for p, label in PROMPTS.items():
        d = [data[m, p] for m in MODELS]
        marks.append(bs.series(ax, [y + DODGE[p] for y in ys], [x["v"] for x in d], [x["lo"] for x in d], [x["hi"] for x in d], color=COLOR[p], marker="o", horizontal=True, label=label))  # fmt: skip
    refs = [bs.chance(ax, 0.5, axis="x"), bs.ceiling(ax, 1.0, axis="x")]
    ax.set_xlabel("AUROC")
    # pad: keeps the tokenizer-check line at 1.0 clear of the frame
    break_axis(ax, "x", start=START, stop=1.0, step=0.1, pad=0.09, fmt="{:.1f}")
    bs.grid(ax, "x")
    bs.legend(ax, [*marks, *refs], loc="center right", bbox_to_anchor=(0.93, 0.5))
    bs.title(ax, "Replay detection by untrained models")
    done(fig, "fig05_untrained")
    for (m, p), d in data.items():
        print(f"{SHORT[m]:14s} {PROMPTS[p]:20s} {d['v']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] n={d['n']}")  # fmt: skip


if __name__ == "__main__":
    main()
