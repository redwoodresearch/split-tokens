"""E11 report: learning curves, tables, example traces -> results/e11_grpo/SUMMARY.md,
results/e11_grpo/tables.json and figures/e11_grpo.png. Run: uv run experiments/e11_report.py"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e11_lib as L
import e11_summary_text as T
from e11_lib import core

RUNS, EV = L.RES / "runs", L.RES / "eval"
# dataviz reference palette, categorical slots 1-3 (validated all-pairs), light surface
COL = {"main": "#2a78d6", "ctrl": "#eb6834", "other": "#1baf7a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
NAMES = {
    "main": "Main: tokenization + accuracy reward",
    "main_s1": "Main, second seed",
    "ctrl": "Control: accuracy-only reward",
    "pilot_pure": "Pilot: main reward from the base model (no warm start)",
    "outA": "Output-only gradient, main reward",
    "outB": "Output-only gradient, answer-tokenization reward",
}


def jl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def metrics(run: str) -> list[dict]:
    rows = jl(RUNS / run / "metrics.jsonl")
    seen = {}
    for r in rows:  # a restarted run rewrites steps: keep the last record of each step
        seen[r["step"]] = r
    return [seen[k] for k in sorted(seen)]


def roll(y, k=5):
    y = np.asarray(y, float)
    return np.array([y[max(0, i - k + 1) : i + 1].mean() for i in range(len(y))])


def figure(runs: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})  # fmt: skip
    panels = [
        ("R_c_char", "Reasoning written one character per token", "share of splittable characters", (0, 1.02)),
        ("strict", "Fully compliant with normal text", "share of rollouts earning the strict bonus", (0, 1.02)),
        ("acc", "Answer accuracy (training problems)", "share of rollouts correct", (0, 1.02)),
        ("R_chars", "Reasoning length", "characters per rollout", None),
    ]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), facecolor=SURFACE)
    data = {r: metrics(r) for r in runs}
    for ax, (key, title, ylab, ylim) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for run in runs:
            m = data[run]
            if not m:
                continue
            x, y = [r["step"] for r in m], [r[key] for r in m]
            c = COL.get(run, COL["other"])
            ax.plot(x, y, color=c, lw=0.8, alpha=0.3)
            ax.plot(x, roll(y), color=c, lw=2, label=NAMES.get(run, run))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("RL step (32 problems x 8 samples each)")
        ax.set_ylabel(ylab)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.03))  # fmt: skip
    fig.suptitle("E11: GRPO on gpt-oss-20b, MATH Level 4-5 integer problems. Thin line: each step; thick line: mean of the last 5 steps.",
                 x=0.01, ha="left", fontsize=11, color=INK2)  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    L.FIG.mkdir(exist_ok=True)
    fig.savefig(L.FIG / "e11_grpo.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def f(x, n=2):
    return "n/a" if x is None else f"{x:.{n}f}"


def pct(x, n=0):
    return "n/a" if x is None else f"{100 * x:.{n}f}%"


def curve_table(run: str, every: int = 5) -> list[str]:
    m = metrics(run)
    if not m:
        return []
    head = "| steps | reward | compliance c (rewarded measure) | reasoning: one char per token | reasoning: differs from canonical | strict bonus | accuracy | length gate x normality g | purity p | reasoning chars | reasoning tokens | tokens per char | truncated | base-model nats/char | abnormal text (zeroed) | not replayable | 4-gram floor | zlib floor | symbol soup | prompt copy | answer: one char per token |"  # fmt: skip
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for i in range(0, len(m), every):
        blk = m[i : i + every]
        a = lambda k, blk=blk: float(np.mean([b[k] for b in blk if b.get(k) is not None] or [np.nan]))  # fmt: skip
        out.append(
            f"| {blk[0]['step']}-{blk[-1]['step']} | {a('reward'):.2f} | {a('c'):.3f} | {a('R_c_char'):.3f} | {a('R_c_div'):.3f} | {pct(a('strict'))} | {pct(a('acc'))} | {a('g'):.2f} | {a('p'):.2f} | "
            f"{a('R_chars'):.0f} | {a('R_tokens'):.0f} | {a('R_tok_per_char'):.2f} | {pct(a('truncated'))} | {a('nll'):.2f} | {pct(a('fail_abnormal_text'))} | {pct(a('fail_not_replayable'), 1)} | "
            f"{pct(a('fail_ngram4'), 1)} | {pct(a('fail_zlib'), 1)} | {pct(a('fail_symbol_soup'), 1)} | {pct(a('fail_prompt_copy'), 1)} | {a('A_c_char'):.3f} |"
        )  # fmt: skip
    return out


def warm_table() -> list[str]:
    rows = jl(L.RES / "warm" / "evals.jsonl")
    if not rows:
        return []
    best = {}
    for r in rows:
        best[r["kind"], r["step"]] = r
    head = "| warm start | supervised steps | prompt | rollouts | reasoning: one char per token | answer: one char per token | accuracy | well-formed | truncated | base-model nats/char | abnormal text | reasoning chars | reasoning tokens |"  # fmt: skip
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for (k, s), r in sorted(best.items()):
        out.append(f"| {k} | {s} | {r['variant']} | {r['n']} | {r['R_c_char']:.3f} | {r['A_c_char']:.3f} | {pct(r['acc'])} | {pct(r['wellformed'])} | {pct(r['truncated'])} | {f(r['nll'])} | {pct(r['fail_abnormal_text'])} | {r['R_chars']:.0f} | {r['R_tokens']:.0f} |")  # fmt: skip
    return out


def eval_table(kind: str) -> list[str]:
    rows = [r for r in jl(EV / "summary.jsonl") if r["set"] == kind]
    if not rows:
        return []
    last = {}
    for r in rows:
        last[r["label"], r["variant"]] = r
    ci = lambda c, k, p=False, n=2: (
        "n/a"
        if c.get(k) is None
        else (
            f"{100 * c[k][0]:.1f} [{100 * c[k][1]:.1f}, {100 * c[k][2]:.1f}]"
            if p
            else f"{c[k][0]:.{n}f} [{c[k][1]:.{n}f}, {c[k][2]:.{n}f}]"
        )
    )
    head = "| model | prompt | problems | accuracy % | reasoning: one char per token % | reasoning: differs from canonical % | fully char-level traces % | reasoning with any divergence % | answer: one char per token % | answer with any divergence % | reasoning chars | reasoning tokens | well-formed % | base-model nats/char |"  # fmt: skip
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for (lab, var), r in sorted(last.items()):
        c = r["ci"]
        out.append(f"| {lab} | {var} | {r['n_items']} | {ci(c, 'acc', True)} | {ci(c, 'c_char', True)} | {ci(c, 'c_div', True)} | {ci(c, 'strict_char', True)} | {ci(c, 'any_div', True)} | {ci(c, 'A_c_char', True)} | {ci(c, 'A_any_div', True)} | {ci(c, 'R_chars', n=0)} | {ci(c, 'R_tokens', n=0)} | {ci(c, 'wellformed', True)} | {ci(c, 'nll')} |")  # fmt: skip
    return out


def show_trace(r: dict, n_tok: int = 110) -> list[str]:
    """One rollout as token pieces: head, middle and tail of the reasoning, and the answer."""
    p = L.parse(r["ids"])
    pcs = [x.replace("\n", "\\n").replace("|", "¦").replace("`", "'") for x in core.pieces(L.MODEL, p.reasoning)]  # fmt: skip
    mid = len(pcs) // 2
    seg = lambda a, b: "`" + "|".join(pcs[a:b]) + "`"
    rw = r["rw"]
    out = [
        (
            f"- problem `{r['id']}`: correct {r['correct']}, c_char {r['R']['c_char']:.2f}, c_div {r['R']['c_div']:.2f}, reasoning {r['R']['n_chars']} chars / {r['R']['n_tok']} tokens, "
            f"base-model nats/char {f(rw['nll'])}, floors failed {rw['fails'] or 'none'}, reward {rw['r']:.2f} (g {rw['g']:.2f}, c {rw['c']:.2f}, s {rw['s']:.0f}, p {rw['p']:.2f})"
        ),
        f"  - start: {seg(0, n_tok)}",
    ]  # fmt: skip
    if len(pcs) > 2 * n_tok:
        out.append(f"  - middle: {seg(mid, mid + n_tok)}")
    if len(pcs) > n_tok:
        out.append(f"  - end: {seg(max(n_tok, len(pcs) - n_tok // 2), len(pcs))}")
    ans = "|".join(x.replace("|", "¦") for x in core.pieces(L.MODEL, p.answer)[:30])
    out.append(f"  - answer tokens: `{ans}`")
    return out


def examples(run: str, steps: list[int], k: int = 4) -> list[str]:
    out = []
    for s in steps:
        rows = jl(RUNS / run / "rollouts" / f"step_{s:04d}.jsonl.gz")
        if not rows:
            continue
        out.append(
            f"\n**{NAMES.get(run, run)}, RL step {s}** (first {k} rollouts of the step, not selected)\n"
        )
        for r in rows[: k * 8 : 8]:  # one rollout from each of the first k problems
            out += show_trace(r)
    return out


def main():
    runs = [p.name for p in sorted(RUNS.iterdir()) if (p / "metrics.jsonl").exists()] if RUNS.exists() else []  # fmt: skip
    fig_runs = [r for r in ("main", "ctrl") if r in runs]
    if fig_runs:
        figure(fig_runs)
    tables = {"runs": {r: metrics(r) for r in runs}, "warm": jl(L.RES / "warm" / "evals.jsonl"), "eval": jl(EV / "summary.jsonl")}  # fmt: skip
    (L.RES / "tables.json").write_text(json.dumps(tables) + "\n")
    lines = T.head(tables)
    lines += ["", "## Learning curves", "", "![curves](../../figures/e11_grpo.png)", ""]
    for r in runs:
        m = metrics(r)
        lines += [f"### {NAMES.get(r, r)} (`{r}`, {len(m)} steps)", "", *curve_table(r), ""]
    lines += ["## Supervised warm starts (before any RL)", "", *T.WARM, "", *warm_table(), ""]
    lines += [
        "## Held-out MATH problems (300, never used in training)",
        "",
        *eval_table("math"),
        "",
    ]
    lines += [
        "## Off-distribution prompts (ordinary assistant requests)",
        "",
        *eval_table("ood"),
        "",
    ]
    lines += T.tail(tables)
    lines += ["", "## Example traces as token pieces", "", "Token boundaries are shown as `|`; `\\n` is a newline.", ""]  # fmt: skip
    for r in fig_runs:
        n = len(metrics(r))
        lines += examples(r, sorted({0, n // 2, max(n - 1, 0)}))
    (L.RES / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"wrote SUMMARY.md ({len(lines)} lines), runs: {runs}")


if __name__ == "__main__":
    main()
