"""Blog figure 5: asked "is this a replay?", no untrained model can tell.

One panel, six untrained models. Each conversation with a natural quirk was shown twice to the
model that wrote it (live ids, and the re-tokenized text) and asked whether it was a replay; the
answer, read from the next-token logits and pooled over ten wordings, is scored as a detector of
the replay context: AUROC with its 95% bootstrap interval over conversations. Two markers per
model: the plain question, and the question with the tokenization mechanism explained first.

Read from `results/e1_zeroshot/stats.json` (keys `natural|<model>|naive` and `...|informed`, the old
panel b of `w_q3.py`); every value is asserted to be the one printed in section 1 of
`results/e1_zeroshot/tables.md`. No inference.

    uv run experiments/figs/blog_fig05.py   ->  figures/blog/fig05_untrained.{png,svg,pdf}
"""

from __future__ import annotations

import json

from blog_a_common import RES, SHORT, bs, done, rows
from w_q3 import MODELS

PROMPTS = {"naive": "plain question", "informed": "mechanism explained"}
DODGE = {"naive": -0.19, "informed": 0.19}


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
    return out


def main() -> None:
    data = load()
    bs.apply()
    fig, ax = bs.figure(height=2.95)
    rows(ax, [SHORT[m] for m in MODELS], pad=0.75)
    ax.set_ylim(top=-1.2)  # headroom for the two line labels above the first row
    ax.set_xlim(0.462, 1.012)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("detection AUROC")
    bs.chance(ax, 0.5, axis="x")
    bs.ceiling(ax, 1.0, "tokenizer check", axis="x")
    for y, m in enumerate(MODELS):
        for p, dy in DODGE.items():
            d = data[m, p]
            bs.point(ax, y + dy, d["v"], d["lo"], d["hi"], color=bs.UNTRAINED, horizontal=True, hollow=p == "informed")  # fmt: skip
    first = next(iter(MODELS))
    for p, text in PROMPTS.items():  # the two markers are named once, in the first row
        hi = max(data[first, q]["hi"] for q in PROMPTS)
        bs.label(ax, hi, DODGE[p], text, dx=8, dy=3.5 if p == "naive" else -3.5)
    bs.title(fig, "Asked whether this is a replay, no untrained model can tell")
    done(fig, "fig05_untrained")
    for (m, p), d in data.items():
        print(f"{SHORT[m]:14s} {PROMPTS[p]:20s} {d['v']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] n={d['n']}")  # fmt: skip


if __name__ == "__main__":
    main()
