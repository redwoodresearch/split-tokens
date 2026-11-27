"""Blog figure 4: divergence from replay over a conversation.

Two panels with a shared y axis and the same width per exchange. Share of conversations whose live
token ids differ from the re-tokenized text within the first k exchanges, ordinary tasks, reasoning
on and kept in history, three Qwen models (one colour and marker shape each), 95% Wilson intervals:
  (a) temperature 1.0, the separate 20-exchange runs (k = 1 to 20);
  (b) temperature 0.7, the 3-to-6-exchange runs (k = 1 to 6; no 20-exchange run exists).
The share caps any detector: on a conversation identical to its replay every detector is at chance,
so the best possible balanced accuracy on such traffic is 50 + share / 2 (caption only; a second
axis for it would run from 50 to 100 with no zero). One panel with the cooler runs as dashed lines
was drawn first and dropped: five series with intervals overlap below 20% in the first six
exchanges.

Recomputed from the per-conversation records `results/e0b_thinking/convs_light.jsonl.gz` with the
functions of the old figure (`w_q2.py`); the printed points of table 5 (3-to-6-exchange runs) and of
the 20-exchange check in `results/e0b_thinking/tables.md` are asserted equal to the recomputation.
No inference.

    uv run experiments/figs/blog_fig04.py   ->  figures/blog/fig04_signal_grows.{png,svg,pdf}
"""

from __future__ import annotations

import gzip
import json
import re

from blog_a_common import ROOT, SHORT, bs, done
from matplotlib.ticker import MultipleLocator
from w_q2 import LIGHT, TABLES, curve, first_div

MODELS = ["Qwen3.6-35B-A3B", "Qwen3.8-27B", "Qwen3.5-397B-A17B"]
LOOK = dict(zip(MODELS, zip(bs.EXTRA, bs.MARKERS, strict=False), strict=True))  # colour, shape
RUNS = {  # key -> (panel letter and name, temperature, set in the records, exchanges plotted)
    "hot": ("a", "Temperature 1.0", 1.0, "long", range(1, 21)),
    "cool": ("b", "Temperature 0.7", 0.7, "main", range(1, 7)),
}


def load() -> dict[tuple[str, str], list[tuple]]:
    """(model, run) -> [(k, differing within the first k exchanges, conversations, lo, hi)]."""
    convs: dict = {(m, r): [] for m in MODELS for r in RUNS}
    which = {(t, s): r for r, (_, _, t, s, _) in RUNS.items()}
    with gzip.open(ROOT / LIGHT, "rt") as f:
        for line in f:
            c = json.loads(line)
            r = which.get((c["temperature"], c["set"]))
            if r and c["mix"] == "ordinary":
                convs[c["model"], r].append((c["K"], first_div(s["turn"] for s in c["spans"])))
    out = {key: curve(convs[key], RUNS[key[1]][4]) for key in convs}
    text = (ROOT / TABLES).read_text()
    t8 = text[text.index("Check against directly generated long ordinary conversations") :]
    t5 = text[text.index("### 5.") : text.index("The same by total length")]
    for m in MODELS:
        pts = out[m, "hot"]
        assert len(pts) == 20 and len({n for _, _, n, *_ in pts}) == 1  # all reach 20 exchanges
        row = next(ln for ln in t8.splitlines() if ln.startswith(f"| {m} |"))
        want = dict(re.findall(r"k=(\d+): ([\d.]+)% \[", row))
        got = {str(k): f"{100 * a / n:.1f}" for k, a, n, *_ in pts}
        assert len(want) == 7 and all(got[k] == v for k, v in want.items()), (m, want)
        row = next(ln for ln in t5.splitlines() if ln.startswith(f"| {m} | ordinary | 0.7 |"))
        cells = [c.strip() for c in row.split("|")][5:11]
        assert len(out[m, "cool"]) == 6
        for (_, a, n, lo, hi), cell in zip(out[m, "cool"], cells, strict=True):
            want5 = re.match(
                r"([\d.]+)% \[([\d.]+), ([\d.]+)\] vs [\d.]+% \(n=(\d+)\)", cell
            ).groups()
            assert (f"{100 * a / n:.1f}", f"{100 * lo:.1f}", f"{100 * hi:.1f}", str(n)) == want5
    return out


def main() -> None:
    data = load()
    bs.apply()
    spans = [len(r[4]) + 0.4 for r in RUNS.values()]  # the same width per exchange in both panels
    fig, axes = bs.figure(bs.W2, 2.6, ncols=2, sharey=True, width_ratios=spans)
    for ax, (run, (letter, name, _, _, ks)) in zip(axes, RUNS.items(), strict=True):
        for m in MODELS:
            color, marker = LOOK[m]
            pts = data[m, run]
            y, lo, hi = ([100 * p[i] / (p[2] if i == 1 else 1) for p in pts] for i in (1, 3, 4))
            bs.series(ax, list(ks), y, lo, hi, color=color, marker=marker, line=True, ms=3.2, label=SHORT[m])  # fmt: skip
        ax.set_xlim(ks[0] - 0.7, ks[-1] + 0.7)
        ax.set_xticks([1, 5, 10, 15, 20] if len(ks) > 6 else list(ks))
        ax.set_xlabel("Exchanges")
        bs.grid(ax)
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        bs.panel(ax, letter, name)
    axes[0].set_ylim(0, 100)
    axes[0].yaxis.set_major_locator(MultipleLocator(20))
    axes[0].set_ylabel("Conversations differing (%)")
    bs.legend(axes[0], loc="upper left")
    bs.title(fig, "Divergence from replay over a conversation")
    done(fig, "fig04_signal_grows")
    for (m, run), pts in data.items():
        show = {k: (100 * a / n, 100 * lo, 100 * hi, n) for k, a, n, lo, hi in pts}
        print(f"{SHORT[m]:13s} T={RUNS[run][2]}", "  ".join(f"k={k}: {v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}] n={v[3]}" for k, v in show.items() if k in (1, 6, 20)))  # fmt: skip


if __name__ == "__main__":
    main()
