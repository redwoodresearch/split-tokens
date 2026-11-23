"""Write-up figure Q2: how much signal is there in realistic contexts?

Share of conversations whose live token ids differ from their canonical re-tokenization within the
first k exchanges, with reasoning switched on and kept in history: ordinary tasks at temperature
1.0 (including the separate 20-exchange runs) and 0.7, and the letter-game-heavy mix with the
thinking-off conversations of the same mix as the reference. A right-hand axis converts the share
into the best balanced accuracy any detector can reach on mixed traffic, 50 + share / 2.

Recomputed from the per-conversation records `results/e0b_thinking/convs_light.jsonl.gz`
(thinking on) and `data/natural_convs_<model>.jsonl` (thinking off), and asserted against table 5
and table 8 of `results/e0b_thinking/tables.md` and table 7 of `results/e0_natural_rate/SUMMARY.md`.

    uv run experiments/figs/w_q2.py   ->  figures/w_q2_signal_in_context.{png,pdf}
"""

from __future__ import annotations

import gzip
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from w_q14_common import RES, ROOT, Sources, note, panel_title, save, suptitle

from splittok import figstyle as fs
from splittok.core import wilson_ci

LIGHT = "results/e0b_thinking/convs_light.jsonl.gz"
TABLES = "results/e0b_thinking/tables.md"
MODELS = ["Qwen3.8-27B", "Qwen3.6-35B-A3B", "Qwen3.5-397B-A17B"]
OFF_MODELS = MODELS[
    :2
]  # thinking-off sets with exactly the letter-game mix of the thinking-on runs
MIN_N = 30  # a point is drawn only if at least this many conversations reach k exchanges


def first_div(spans_or_turns) -> int | None:
    """1-based exchange of the first divergence; message index t (assistant = odd) -> (t + 1) // 2."""
    return min(((t + 1) // 2 for t in spans_or_turns), default=None)


def curve(convs: list[tuple[int, int | None]], ks) -> list[tuple[int, int, int, float, float]]:
    """[(k, divergent within first k exchanges, conversations with >= k exchanges, lo, hi)]."""
    out = []
    for k in ks:
        at = [fd is not None and fd <= k for K, fd in convs if k <= K]
        if len(at) >= MIN_N:
            out.append((k, sum(at), len(at), *wilson_ci(sum(at), len(at))))
    return out


def load():
    cells = {}
    with gzip.open(ROOT / LIGHT, "rt") as f:
        for line in f:
            c = json.loads(line)
            key = (c["model"], c["mix"], c["temperature"], c["set"])
            cells.setdefault(key, []).append((c["K"], first_div(s["turn"] for s in c["spans"])))
    off = {}
    for m in OFF_MODELS:
        with open(ROOT / f"data/natural_convs_{m}.jsonl") as f:
            rs = [json.loads(line) for line in f]
        off[m] = [(r["n_assistant_turns"], first_div(r["divergent_turns"])) for r in rs]
        assert all((fd is not None) == r["divergent"] for (_, fd), r in zip(off[m], rs))
    return cells, off


def check(cells: dict, off: dict) -> None:
    """Recomputed points must equal the generated tables (to the printed precision)."""
    text = (ROOT / TABLES).read_text()
    t5 = text[text.index("### 5.") : text.index("The same by total length")]
    n_checked = 0
    for line in t5.splitlines():
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 11 or cols[1] not in MODELS:
            continue
        got = curve(cells[cols[1], cols[2], float(cols[3]), "main"], range(1, 7))
        for (_k, a, n, lo, hi), cell in zip(got, cols[5:11]):
            want = re.match(
                r"([\d.]+)% \[([\d.]+), ([\d.]+)\] vs [\d.]+% \(n=(\d+)\)", cell
            ).groups()
            mine = (f"{100 * a / n:.1f}", f"{100 * lo:.1f}", f"{100 * hi:.1f}", str(n))
            assert mine == want, (cols[1:4], mine, want)
            n_checked += 1
    assert n_checked == 72
    t8 = text[text.index("Check against directly generated long ordinary conversations") :]
    for m in MODELS:
        row = next(ln for ln in t8.splitlines() if ln.startswith(f"| {m} |"))
        want = dict(re.findall(r"k=(\d+): ([\d.]+)% \[", row))
        got = {str(k): f"{100 * a / n:.1f}" for k, a, n, *_ in curve(cells[m, "ordinary", 1.0, "long"], range(1, 21))}  # fmt: skip
        assert all(got[k] == v for k, v in want.items()) and len(want) == 7, (m, want)
    t2 = text[text.index("### 2.") : text.index("### 3.")]
    for (m, mix, temp, kind), convs in cells.items():  # whole-conversation shares = table 2
        if kind == "main":
            k, n = sum(fd is not None for _, fd in convs), len(convs)
            lo, hi = wilson_ci(k, n)
            want = f"| {m} | {mix} | {temp} | {n} | {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] |"
            assert want in t2, want
    e0 = (RES / "e0_natural_rate/SUMMARY.md").read_text()
    for m in OFF_MODELS:
        k, n = sum(fd is not None for _, fd in off[m]), len(off[m])
        assert f"({k}/{n})" in next(ln for ln in e0.splitlines() if ln.startswith(f"| {m} | {n} |"))


def draw(ax, pts, color, hollow=False, dx=0.0, **kw):
    xs = [p[0] + dx for p in pts]
    ys = [100 * p[1] / p[2] for p in pts]
    err = [[y - 100 * p[3] for y, p in zip(ys, pts)], [100 * p[4] - y for y, p in zip(ys, pts)]]
    style = {"lw": 1.0, "ms": 3.6, "mfc": fs.SURFACE, "mec": color, "mew": 0.9} if hollow else {"lw": 1.7, "ms": 4.2, "mec": fs.SURFACE, "mew": 0.6}  # fmt: skip
    ax.errorbar(xs, ys, yerr=err, color=color, marker="o", elinewidth=0.9, zorder=2.5 if hollow else 3, **(style | kw))  # fmt: skip
    return xs[-1], ys[-1]


def main() -> None:
    cells, off = load()
    check(cells, off)
    with gzip.open(ROOT / "data/natural_convs_Qwen3.5-397B-A17B.jsonl.gz", "rt") as f:
        d35 = [json.loads(line)["divergent"] for line in f]
    k35, n35 = sum(d35), len(d35)
    src = Sources("q2", "Q2 `w_q2_signal_in_context`: share of conversations that differ from their replay, by number of exchanges")  # fmt: skip
    fs.apply()
    u = 0.134  # inches per exchange, the same in all three panels
    xr = {"a": (0.3, 20.7), "b": (0.3, 6.7), "c": (0.3, 6.7)}
    W = fs.W2
    left, conv_w, lab_w, top, bottom, plot_h = 0.46, 0.62, 0.76, 1.56, 0.98, 2.5
    H = top + plot_h + bottom
    fig = plt.figure(figsize=(W, H))
    x, axes = left, {}
    for key in "abc":
        w = (xr[key][1] - xr[key][0]) * u
        ax = fig.add_axes([x / W, bottom / H, w / W, plot_h / H])
        ax.set_xlim(*xr[key])
        ax.set_ylim(0, 90)
        ax.set_yticks(range(0, 91, 20))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.set_xticks([1, *range(2, 21, 2)] if key == "a" else range(1, 7))
        if key != "a":
            ax.tick_params(labelleft=False)
        axes[key] = ax
        x += w + (conv_w + 0.12 if key == "a" else lab_w)

    def rec(panel, series, m, pts, where):
        for k, a, n, lo, hi in pts:
            src.add(panel, f"{series}, k = {k}", m, "% of conversations divergent within first k exchanges", f"{100 * a / n:.1f}", f"[{100 * lo:.1f}, {100 * hi:.1f}]", f"{a}/{n}", where)  # fmt: skip

    ends = {k: {} for k in "abc"}
    n1 = {}
    for m in MODELS:
        col = fs.MODEL[m]
        short = curve(cells[m, "ordinary", 1.0, "main"], range(1, 7))
        long_ = curve(cells[m, "ordinary", 1.0, "long"], [1, *range(2, 21, 2)])
        draw(axes["a"], long_, col, hollow=True, dx=0.09)
        draw(axes["a"], short, col, dx=-0.09)
        ends["a"][m] = long_[-1]
        rec("a ordinary tasks, T=1.0", "3-6 exchange conversations", m, short, f"{LIGHT}: set=main, mix=ordinary, T=1.0 (recomputed; = {TABLES} table 5)")  # fmt: skip
        rec("a ordinary tasks, T=1.0", "separate 20-exchange conversations", m, long_, f"{LIGHT}: set=long, mix=ordinary, T=1.0 (recomputed; = {TABLES} table 8 check)")  # fmt: skip
        cool = curve(cells[m, "ordinary", 0.7, "main"], range(1, 7))
        ends["b"][m] = cool[-1]
        draw(axes["b"], cool, col)
        rec("b ordinary tasks, T=0.7", "3-6 exchange conversations", m, cool, f"{LIGHT}: set=main, mix=ordinary, T=0.7 (recomputed; = {TABLES} table 5)")  # fmt: skip
        game = curve(cells[m, "provoking", 1.0, "main"], range(1, 7))
        ends["c"][m] = game[-1]
        draw(axes["c"], game, col)
        rec("c letter-game mix, T=1.0", "reasoning kept, 3-6 exchange conversations", m, game, f"{LIGHT}: set=main, mix=provoking, T=1.0 (recomputed; = {TABLES} table 5)")  # fmt: skip
        n1[m] = (short[0][2], long_[0][2], cool[0][2], game[0][2], short[-1][2], cool[-1][2], game[-1][2])  # fmt: skip
    off_pts = {}
    for m in OFF_MODELS:
        off_pts[m] = curve(off[m], range(1, 7))
        draw(axes["c"], off_pts[m], fs.NEUTRAL, lw=1.1, ms=3.2)
        rec("c letter-game mix, T=1.0", "thinking off (reference)", m, off_pts[m], f"data/natural_convs_{m}.jsonl (recomputed from `divergent_turns`; whole-conversation share = e0_natural_rate/SUMMARY.md table 7)")  # fmt: skip

    # direct labels
    a = axes["a"]
    for m, (dx, dy, va) in zip(
        MODELS, [(-0.1, 6.5, "bottom"), (-0.1, 6.5, "bottom"), (-0.1, -6.5, "top")]
    ):
        k, d, n, *_ = ends["a"][m]
        a.text(k + dx, 100 * d / n + dy, fs.MODEL_SHORT[m], fontsize=7, ha="right", va=va)
    for key, nudge in (("b", {MODELS[0]: -2.2, MODELS[2]: 2.0}), ("c", {})):
        for m in MODELS:
            k, d, n, *_ = ends[key][m]
            axes[key].text(k + 0.45, 100 * d / n + nudge.get(m, 0), fs.MODEL_SHORT[m], fontsize=7, va="center")  # fmt: skip
    k, d, n, *_ = off_pts[OFF_MODELS[0]][-1]
    _, d2, n2, *_ = off_pts[OFF_MODELS[1]][-1]
    axes["c"].text(k + 0.45, 100 * (d / n + d2 / n2) / 2, "thinking off", fontsize=7, va="center")

    # right-hand conversion axis on the main panel: the ceiling for any detector
    sec = a.secondary_yaxis("right", functions=(lambda s: 50 + s / 2, lambda b: 2 * (b - 50)))
    sec.set_yticks([50, 60, 70, 80, 90])
    sec.tick_params(length=0, labelsize=7.5, colors=fs.MUTED, pad=3)
    sec.spines["right"].set_visible(False)
    sec.set_ylabel("best balanced accuracy any detector\ncan reach on this traffic: 50 + share / 2", fontsize=7, color=fs.MUTED, labelpad=4, linespacing=1.2)  # fmt: skip
    a.set_ylabel("conversations whose live ids differ from the replay")
    a.set_xlabel("exchanges so far (k)")
    axes["b"].set_xlabel("exchanges (k)")
    axes["c"].set_xlabel("exchanges (k)")

    def ns(i):
        return " / ".join(f"{n1[m][i]:,}" for m in MODELS)

    panel_title(a, "a  Ordinary tasks, temperature 1.0", f"filled: 3 to 6 exchange runs, n = {ns(0)}\nhollow: separate 20-exchange runs, n = {ns(1)}")  # fmt: skip
    panel_title(axes["b"], "b  Ordinary, T = 0.7", f"3 to 6 exchange runs\nn = {ns(2)}")
    panel_title(axes["c"], "c  Letter-game mix", f"T = 1.0; grey: thinking off\nn = {ns(3)}")

    one = [100 * curve(cells[m, "ordinary", 1.0, "main"], [1])[0][1] / n1[m][0] for m in MODELS]
    twenty = [100 * ends["a"][m][1] / ends["a"][m][2] for m in MODELS]
    suptitle(
        fig,
        f"With reasoning kept, {min(one):.0f} to {max(one):.0f}% of ordinary conversations differ from their replay after\n"
        f"one exchange and {min(twenty):.0f} to {max(twenty):.0f}% after twenty (T = 1.0); the rest are identical to it",
        "Share of conversations whose live token ids differ from the re-tokenized text within the first k exchanges. Three Qwen models,\n"
        "reasoning on and kept in history, sampled without top-p. Bars: 95% Wilson intervals. Right-hand axis of panel a: the same share\n"
        "read as the ceiling on detection, since on identical conversations every detector is at chance.",
    )
    note(
        fig,
        f"n is the number of conversations with at least k exchanges: the value given at k = 1 to 3, falling to {'/'.join(str(n1[m][4]) for m in MODELS)} (a), {'/'.join(str(n1[m][5]) for m in MODELS)} (b) and "
        f"{'/'.join(str(n1[m][6]) for m in MODELS)} (c) at k = 6 (order: Qwen3.8, Qwen3.6, Qwen3.5-397B). Thinking off (Qwen3.8 and Qwen3.6): the E0 conversations on the same letter-game mix, n = {len(off[OFF_MODELS[0]]):,} and {len(off[OFF_MODELS[1]]):,}. "
        "Rates are lower bounds: turns that hit the 2,500-token cap were re-sampled. Temperature 1.0 without top-p is hotter than typical deployment; panel b is the cooler setting. "
        "Recomputed from results/e0b_thinking/convs_light.jsonl.gz and data/natural_convs_<model>.jsonl. Every value: figures/w_q1-4_sources.md",
        y=(bottom - 0.46) / H,
    )
    src.text(
        f"Recomputed from `{LIGHT}` (one record per conversation: `K` exchanges, `spans[].turn`) for reasoning-kept "
        "conversations and from `data/natural_convs_<model>.jsonl` (`divergent_turns`) for the thinking-off reference. "
        "A point at k is the share of conversations with at least k exchanges whose first divergence is in exchange "
        f"<= k (drawn if n >= {MIN_N}); 95% Wilson intervals. All 72 points of table 5 and the 21 printed points of the "
        f"20-exchange check in table 8 of `{TABLES}` are asserted equal to the recomputation; the thinking-off counts are "
        "asserted against table 7 of `results/e0_natural_rate/SUMMARY.md`. The right-hand axis is 50 + share / 2 "
        "(a detector shown live or replay ids with equal probability is at chance on identical conversations).\n\n"
        f"Not plotted: the Qwen3.5-397B thinking-off set ({n35:,} conversations, {100 * k35 / n35:.1f}% divergent, counted here from "
        "`data/natural_convs_Qwen3.5-397B-A17B.jsonl.gz`) because it was generated with a different task mix (75% letter "
        "games, `experiments/e1_gen.py`); the long single-output runs (table 9). The whole-conversation shares that the "
        "text of the write-up quotes are listed below as 'not drawn' rows (3 to 6 exchanges mixed).\n"
    )
    for (m, mix, temp, kind), convs in sorted(cells.items()):
        if kind == "main":
            k, n = sum(fd is not None for _, fd in convs), len(convs)
            lo, hi = wilson_ci(k, n)
            src.add("not drawn", f"whole conversations, {mix} mix, T={temp}", m, "% of conversations divergent", f"{100 * k / n:.1f}", f"[{100 * lo:.1f}, {100 * hi:.1f}]", f"{k}/{n}", f"{LIGHT}: set=main (recomputed; = {TABLES} table 2)")  # fmt: skip
    for m in OFF_MODELS:
        k, n = sum(fd is not None for _, fd in off[m]), len(off[m])
        lo, hi = wilson_ci(k, n)
        src.add("not drawn", "whole conversations, thinking off, letter-game mix, T=1.0", m, "% of conversations divergent", f"{100 * k / n:.1f}", f"[{100 * lo:.1f}, {100 * hi:.1f}]", f"{k}/{n}", f"data/natural_convs_{m}.jsonl (recomputed; = e0_natural_rate/SUMMARY.md table 7)")  # fmt: skip
    src.write()
    save(fig, "w_q2_signal_in_context")


if __name__ == "__main__":
    main()
