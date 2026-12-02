"""E24 figure: figures/blog/figH_pretraining.{png,svg,pdf} and figures/blog/captions_h.md.

    uv run experiments/e24_stats.py && uv run experiments/e24_figure.py

x = tokens seen in stage-1 pretraining (log scale), one line per pretraining run, band = 95%
bootstrap interval over the 494 documents. Panels: the four pre-registered summaries.
Values: results/e24_pretrain/stats.json (`checkpoints[<key>].all`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from splittok import blogstyle as bs

RES = ROOT / "results" / "e24_pretrain"
RUNS = [("o2-7b", "OLMo 2 7B", bs.EXTRA[2]), ("o2-13b", "OLMo 2 13B", bs.EXTRA[1]), ("o3-7b", "Olmo 3 7B", bs.EXTRA[0])]  # fmt: skip
PANELS = [("a", "A1", "Non-canonical starts", "Per 1,000 tokens", True),
          ("b", "A2", "Same, typical position", "Log-odds vs. canonical", False),
          ("c", "B1", "Finishing a split word", "Top-1 accuracy (%)", False),
          ("d", "B2", "Same, word known", "Top-1 accuracy (%)", False)]  # fmt: skip


def _tok(v, _):
    return {1e9: "1B", 1e10: "10B", 1e11: "100B", 1e12: "1T", 1e13: "10T"}.get(v, "")


def draw(S: dict) -> None:
    bs.apply()
    fig, axes = bs.figure(bs.W2, 4.3, nrows=2, ncols=2, sharex=True)
    for ax, (letter, m, name, ylab, logy) in zip(axes.flat, PANELS, strict=True):
        for run, lab, col in RUNS:
            cs = sorted((c for c in S["checkpoints"].values() if c["run"] == run and c["primary"]), key=lambda c: c["tokens"])  # fmt: skip
            cs = [
                c for c in cs if c["all"][m][0] == c["all"][m][0]
            ]  # a share of nothing is not drawn
            x = [c["tokens"] for c in cs]
            y, lo, hi = zip(*(c["all"][m] for c in cs), strict=True)
            ax.fill_between(x, lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
            bs.series(ax, x, y, color=col, marker="o", label=lab, line=True, ms=2.4)
        ax.set_xscale("log")
        ax.set_xlim(4e8, 1e13)
        ax.xaxis.set_major_locator(FixedLocator([1e9, 1e10, 1e11, 1e12, 1e13]))
        ax.xaxis.set_major_formatter(FuncFormatter(_tok))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(ylab)
        bs.grid(ax)
        bs.panel(ax, letter, name)
    for ax in axes[1]:
        ax.set_xlabel("Tokens seen in pretraining")
    bs.legend(fig, loc="outside lower center", ncol=3)
    bs.title(fig, "Non-canonical tokenization over pretraining")
    print(bs.save(fig, "figH_pretraining"))


def captions(S: dict) -> None:
    from e24_report import CAPTION, fmt_ci

    rows = ["| run | revision | tokens seen (billions) | loss (nats) | (a) starts per 1,000 | (b) log-odds | (c) accuracy (%) | (d) accuracy, word known (%) | words known |",
            "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for run, lab, _ in RUNS:
        for c in sorted((c for c in S["checkpoints"].values() if c["run"] == run and c["primary"]), key=lambda c: c["tokens"]):  # fmt: skip
            a = c["all"]
            rows.append(f"| {lab} | {c['revision']} | {c['tokens'] / 1e9:.1f} | {a['loss'][0]:.2f} | {fmt_ci(a['A1'], 2)} | {fmt_ci(a['A2'], 2)} | "
                        f"{fmt_ci(a['B1'], 1)} | {fmt_ci(a['B2'], 1)} | {c['n_known']} |")  # fmt: skip
    text = CAPTION.replace("{VALUES}", "\n".join(rows))
    (bs.OUT / "captions_h.md").write_text(text)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "experiments"))
    S = json.loads((RES / "stats.json").read_text())
    draw(S)
    captions(S)
