"""Blog figure 4: divergence from replay over a conversation.

One panel, Qwen3.6-35B-A3B only (figure rules round 3: one model per figure). Share of conversations
whose live token ids differ from the re-tokenized text within the first k exchanges (k = 1 to 20),
ordinary tasks, reasoning on and kept in history, 300 conversations of 20 exchanges per temperature,
95% Wilson intervals. Two lines, told apart by colour alone: temperature 1.0 and temperature 0.7.
The share caps any detector: on a conversation identical to its replay every detector is at chance,
so the best possible balanced accuracy on such traffic is 50 + share / 2 (caption only).

Temperature 1.0: the per-conversation records `results/e0b_thinking/convs_light.jsonl.gz` (`set` =
long), recomputed with the functions of the old figure (`w_q2.py`) and asserted against the
20-exchange check in `results/e0b_thinking/tables.md`.
Temperature 0.7: a run made for this figure with the same generator and settings,
    uv run experiments/e0b_thinking.py convs --model Qwen/Qwen3.6-35B-A3B --tag long_t07 \
        --mixes ordinary --temps 0.7 --exchanges 20 20 --n 300 --max-tokens 2500
whose raw records (`data/natural_convs_think_long_t07_<model>.jsonl`, not in git, like the other
raw conversation files) are reduced by `--extract` to the committed
`results/e0b_thinking/convs_light_long_t07.jsonl.gz`. Its first six exchanges are compared with the
earlier 3-to-6-exchange runs at 0.7 (printed, not drawn). The other two models (Qwen3.8-27B and
Qwen3.5-397B, temperature 1.0) are printed for the caption file, not drawn.

    uv run experiments/figs/blog_fig04.py [--extract]  ->  figures/blog/fig04_signal_grows.{png,svg,pdf}
"""

from __future__ import annotations

import gzip
import json
import re
import sys

from blog_a_common import Q36, ROOT, SHORT, bs, done
from matplotlib.ticker import MultipleLocator
from w_q2 import LIGHT, TABLES, curve, first_div

MODELS = [Q36, "Qwen3.8-27B", "Qwen3.5-397B-A17B"]  # only the first is drawn
T07_RAW = ROOT / f"data/natural_convs_think_long_t07_{Q36}.jsonl"
T07 = ROOT / "results/e0b_thinking/convs_light_long_t07.jsonl.gz"
KS = range(1, 21)
TEMPS = (1.0, 0.7)


def extract() -> None:
    """Raw temperature-0.7 records -> one light line per conversation (no ids, no text)."""
    keep = ("id", "mix", "temperature", "n_assistant_tokens", "divergent", "div_think", "div_answer", "n_divergent_tokens", "divergent_turns")  # fmt: skip
    n = 0
    with open(T07_RAW) as f, gzip.open(T07, "wt") as out:
        for line in f:
            r = json.loads(line)
            assert r["replayable"] and r["model"].endswith(Q36)
            d = {"model": Q36, "set": "long_t07", "K": r["n_assistant_turns"]} | {
                k: r[k] for k in keep
            }
            out.write(json.dumps(d) + "\n")
            n += 1
    print(f"{T07.relative_to(ROOT)}: {n} conversations")


def load() -> tuple[dict, dict]:
    """(model, temperature) -> [(k, differing within the first k exchanges, conversations, lo, hi)]
    for the 20-exchange runs, and the same for the 3-to-6-exchange runs of Qwen3.6-35B at 0.7."""
    convs: dict = {(m, 1.0): [] for m in MODELS} | {(Q36, 0.7): []}
    short = []
    with gzip.open(ROOT / LIGHT, "rt") as f:
        for line in f:
            c = json.loads(line)
            if c["mix"] != "ordinary":
                continue
            fd = first_div(s["turn"] for s in c["spans"])
            if c["set"] == "long" and c["temperature"] == 1.0:
                convs[c["model"], 1.0].append((c["K"], fd))
            elif c["set"] == "main" and c["temperature"] == 0.7 and c["model"] == Q36:
                short.append((c["K"], fd))
    with gzip.open(T07, "rt") as f:
        for line in f:
            c = json.loads(line)
            assert c["mix"] == "ordinary" and c["temperature"] == 0.7 and c["model"] == Q36
            convs[Q36, 0.7].append((c["K"], first_div(c["divergent_turns"])))
    out = {key: curve(convs[key], KS) for key in convs}
    text = (ROOT / TABLES).read_text()
    t8 = text[text.index("Check against directly generated long ordinary conversations") :]
    for key, pts in out.items():
        assert len(pts) == 20 and len({n for _, _, n, *_ in pts}) == 1, (
            key
        )  # all reach 20 exchanges
    for m in MODELS:
        row = next(ln for ln in t8.splitlines() if ln.startswith(f"| {m} |"))
        want = dict(re.findall(r"k=(\d+): ([\d.]+)% \[", row))
        got = {str(k): f"{100 * a / n:.1f}" for k, a, n, *_ in out[m, 1.0]}
        assert len(want) == 7 and all(got[k] == v for k, v in want.items()), (m, want)
    return out, {"short": curve(short, range(1, 7))}


def main() -> None:
    if "--extract" in sys.argv:
        extract()
    data, other = load()
    bs.apply()
    fig, ax = bs.figure(bs.W1, 2.5)
    for temp, color in zip(TEMPS, bs.sequence(len(TEMPS)), strict=True):
        pts = data[Q36, temp]
        y, lo, hi = ([100 * p[i] / (p[2] if i == 1 else 1) for p in pts] for i in (1, 3, 4))
        bs.series(ax, list(KS), y, lo, hi, color=color, marker="o", line=True, ms=3.2, label=f"{temp:.1f}")  # fmt: skip
    ax.set_xlim(0.3, 20.7)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Exchanges")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_ylabel("Conversations differing (%)")
    bs.grid(ax)
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    bs.legend(ax, loc="upper left", title="Temperature")
    bs.title(ax, "Divergence from replay over a conversation")
    done(fig, "fig04_signal_grows")

    def show(pts):
        return "  ".join(f"k={k}: {100 * a / n:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] n={n}" for k, a, n, lo, hi in pts)  # fmt: skip

    for (m, temp), pts in data.items():
        print(f"{'drawn' if m == Q36 else 'not drawn':9s} {SHORT[m]:13s} T={temp}  {show(pts)}")
    print(f"not drawn Qwen3.6-35B 3-to-6-exchange runs T=0.7  {show(other['short'])}")


if __name__ == "__main__":
    main()
