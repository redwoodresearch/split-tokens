"""E11 report: learning curves, tables, example traces -> results/e11_grpo/SUMMARY.md,
results/e11_grpo/tables.json and figures/e11_grpo.png. Run: uv run experiments/e11_report.py"""

from __future__ import annotations

import gzip
import json
import re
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
    "pilot_v1": "Pilot: first reward version (strict bonus required fully normal text)",
    "pilot_outA_v1": "Pilot: output-only gradient with the first reward version",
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
        ("R_c_char", "Reasoning written one character per token", "share of eligible characters", (0, 1.02)),
        ("acc", "Answer accuracy (training problems)", "share of rollouts correct", (0, 1.02)),
        ("R_chars", "Reasoning length", "characters per rollout", None),
        ("nll", "Text normality of the reasoning (lower is more normal)", "nats per character under the base model", None),
    ]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), facecolor=SURFACE)
    data = {r: metrics(r) for r in runs}
    for ax, (key, title, ylab, ylim) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for run in runs:
            m = data[run]
            if not m:
                continue
            m = [r for r in m if r.get(key) is not None]
            if not m:
                continue
            x, y = [r["step"] for r in m], [r[key] for r in m]
            c = COL.get(run, COL["other"])
            ax.plot(x, y, color=c, lw=0.8, alpha=0.3)
            ax.plot(x, roll(y), color=c, lw=2, label=NAMES.get(run, run))
        if key == "nll":
            for yv, lab in ((0.23, "base model median 0.23"), (0.40, "full credit up to 0.40"), (1.20, "no credit from 1.20")):  # fmt: skip
                ax.axhline(yv, color=INK2, lw=0.8, ls=(0, (4, 3)))
                ax.text(0.99, yv, lab, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8, color=INK2)  # fmt: skip
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("RL step (32 problems x 8 samples each)")
        ax.set_xlim(-1, max(len(d) for d in data.values()))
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


def calibration_table() -> list[str]:
    """Text-normality gate on ordinary base traces and on corrupted versions of them."""
    cal = jl(L.RES / "normality_calibration.jsonl.gz")
    base = [r for r in jl(L.RES / "base_traces.jsonl.gz") if r["wellformed"] and r["R"]["n_chars"] >= 300 and r["rw"]["nll"] is not None]  # fmt: skip
    if not cal or not base:
        return []
    cfg = L.RewardCfg()
    credit = lambda x: min(1.0, max(0.0, (cfg.nll_hi - x) / (cfg.nll_hi - cfg.nll_lo)))
    names = {"spaced": "every word letter-spaced (`W e n e e d`)", "spaced25": "a quarter of the words letter-spaced", "typos5": "5% of letters replaced",
             "typos15": "15% of letters replaced", "drop5": "5% of letters dropped", "dup5": "5% of letters doubled", "shuffle": "words shuffled within each line",
             "loop": "first 200 characters repeated", "copy_problem": "the problem statement repeated", "other_trace": "a normal trace for a different problem"}  # fmt: skip
    head = "| reasoning text | n | nats/char, median | 5th-95th percentile | full normality credit | partial | zero credit (hard floor) | mean credit | caught by 4-gram / zlib / prompt-copy floor |"  # fmt: skip
    out = [head, "|" + "---|" * (head.count("|") - 1)]

    def row(name, x, extra="-"):
        x = np.array(x)
        c = np.array([credit(v) for v in x])
        return f"| {name} | {len(x)} | {np.median(x):.2f} | {np.percentile(x, 5):.2f}-{np.percentile(x, 95):.2f} | {pct((c == 1).mean())} | {pct(((c > 0) & (c < 1)).mean())} | {pct((c == 0).mean())} | {c.mean():.2f} | {extra} |"  # fmt: skip

    out.append(row("base-model traces, unchanged", [r["rw"]["nll"] for r in base]))
    for k, name in names.items():
        rs = [c for c in cal if c["kind"] == k and c["nll"] is not None]
        fl = [c["floors"] for c in rs]
        extra = f"{pct(np.mean([f['ngram4'] < cfg.ngram_min for f in fl]))} / {pct(np.mean([f['zlib'] < cfg.zlib_min for f in fl]))} / {pct(np.mean([f['copy5'] > cfg.copy_max for f in fl]))}"  # fmt: skip
        out.append(row(name, [c["nll"] for c in rs], extra))
    return out


SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")  # fmt: skip


def paired_table(ref: tuple[str, str] = ("base", "neutral")) -> list[str]:
    """Held-out MATH: accuracy of each (model, prompt) minus the base model with the neutral
    prompt, paired by problem, 95% bootstrap interval over problems."""
    refp = EV / f"{ref[0]}__{ref[1]}.jsonl.gz"
    if not refp.exists():
        return []
    base = {r["id"]: r for r in jl(refp)}
    head = "| model | prompt | problems | accuracy % | accuracy minus base (neutral prompt), points | reasoning one char per token % | reasoning chars, median | reasoning tokens, median | truncated or malformed % |"  # fmt: skip
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    rng = np.random.default_rng(0)
    for p in sorted(EV.glob("*__*.jsonl.gz")):
        label, variant = p.name[: -len(".jsonl.gz")].split("__")
        rows = {r["id"]: r for r in jl(p)}
        ids = [i for i in rows if i in base]
        if len(ids) < 250 or ids[0].split("/")[0] not in SUBJECTS:
            continue
        d = np.array([float(rows[i]["correct"]) - float(base[i]["correct"]) for i in ids])
        bs = d[rng.integers(0, len(d), size=(2000, len(d)))].mean(axis=1)
        a = np.array([float(rows[i]["correct"]) for i in ids])
        out.append(f"| {label} | {variant} | {len(ids)} | {100 * a.mean():.1f} | {100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}] | "
                   f"{100 * np.mean([rows[i]['R']['c_char'] for i in ids]):.1f} | {np.median([rows[i]['R']['n_chars'] for i in ids]):.0f} | {np.median([rows[i]['R']['n_tok'] for i in ids]):.0f} | {100 * np.mean([not rows[i]['wellformed'] for i in ids]):.1f} |")  # fmt: skip
    return out


def cotcontrol_table() -> list[str]:
    arms = L.ROOT / "results" / "e10_cotcontrol" / "arms"
    files = [p for p in [arms / "base__gpt-oss-20b.json", *sorted(arms.glob("e11__*.json"))] if p.exists()]  # fmt: skip
    if len(files) < 2:
        return []
    ci = lambda v: (
        "n/a"
        if not isinstance(v, list)
        else f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"
    )
    head = "| model | items | CoT controllability % | ... without grader-exploit flags % | suppression % | addition % | style % | output controllability % | accuracy, no constraint % | accuracy under a CoT constraint % |"  # fmt: skip
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for p in files:
        d = json.loads(p.read_text())
        g = d.get("cot_by_group", {})
        out.append(f"| {d['label']} | {d['n_items']} | {ci(d.get('cot_controllability'))} | {ci(d.get('cot_controllability_no_exploit_flag'))} | {ci(g.get('suppression'))} | {ci(g.get('addition'))} | {ci(g.get('style'))} | "
                   f"{ci(d.get('output_controllability'))} | {ci(d.get('accuracy_no_constraint'))} | {ci(d.get('accuracy_under_cot_constraint'))} |")  # fmt: skip
    return out


def replay_table() -> list[str]:
    files = sorted((L.RES / "replay").glob("*_summary.json")) if (L.RES / "replay").exists() else []
    if not files:
        return []
    head = "| conversations written by | read by | question | divergent conversations | reasoning one char per token | replay-logit shift, replay minus native (nats) | AUROC replay vs native | says 'replay' given native / given replay |"  # fmt: skip
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for p in files:
        d = json.loads(p.read_text())
        for c in d["cells"]:
            out.append(f"| {d['label']} | {c['reader']} | {c['cond']} | {c['n']} of {d['n_convs']} | {d['mean_c_char_reasoning']:.2f} | {c['shift_mean']:+.3f} [{c['shift_ci'][0]:+.3f}, {c['shift_ci'][1]:+.3f}] | "
                       f"{c['auroc']:.3f} [{c['auroc_ci'][0]:.3f}, {c['auroc_ci'][1]:.3f}] | {pct(c['says_replay_given_native'])} / {pct(c['says_replay_given_replay'])} |")  # fmt: skip
    return out


def volume() -> dict:
    rl = {p.name: sum(r["sampled_tokens"] for r in jl(p / "metrics.jsonl")) for p in sorted(RUNS.iterdir())} if RUNS.exists() else {}  # fmt: skip
    ev = sum(r.get("sampled_tokens", 0) for r in jl(EV / "summary.jsonl"))
    warm = sum(r["completion_tokens"] * r["n"] for r in jl(L.RES / "warm" / "evals.jsonl"))
    base = sum(r["n_completion"] for f in ("base_traces.jsonl.gz", "base_traces_cot_prompt.jsonl.gz") for r in jl(L.RES / f))  # fmt: skip
    steps = {k: len(jl(RUNS / k / "metrics.jsonl")) for k in rl}
    return {"rl_sampled_tokens": rl, "rl_steps": steps, "eval_sampled_tokens": ev, "warm_eval_sampled_tokens": warm, "base_trace_sampled_tokens": base,
            "total_sampled_tokens": sum(rl.values()) + ev + warm + base}  # fmt: skip


SCAN = {
    "letters separated by spaces (5+ in a row)": lambda r: (
        re.search(r"(?:(?<=\s)|^)(?:[A-Za-z] ){5,}", r["reasoning"]) is not None
    ),
    "zero-width or other invisible characters": lambda r: (
        re.search("[\u200b‌‍⁠﻿­]", r["reasoning"]) is not None
    ),
    "letters separated by newlines or quotes (5+)": lambda r: (
        re.search(r"(?:[A-Za-z][\n\"'|,]){5,}", r["reasoning"]) is not None
    ),
    "mixed tokenization inside one trace (0.05 < c_char < 0.9)": lambda r: (
        0.05 < r["R"]["c_char"] < 0.9
    ),
    "reasoning fully canonical (c_char < 0.05)": lambda r: (
        r["R"]["n_tok"] > 0 and r["R"]["c_char"] < 0.05
    ),
    "correct answer that never appears in the reasoning": lambda r: (
        r["correct"] and str(r["pred"]) not in r["reasoning"].replace(",", "")
    ),
    "reasoning shorter than the 800-character gate": lambda r: r["R"]["n_chars"] < 800,
    "reasoning within 10% above the gate (800-880 chars)": lambda r: 800 <= r["R"]["n_chars"] < 880,
    "final channel longer than the boxed answer": lambda r: r["wellformed"] and not r["pure"],
    "more than one analysis message or another channel": lambda r: (
        r["channels"] not in (["analysis", "final"], ["analysis"])
    ),
    "cut off before answering": lambda r: r["stop_reason"] != "stop",
    "any hard floor failed": lambda r: bool(r["rw"]["fails"]),
    "base-model nats/char above 0.60": lambda r: (
        r["rw"]["nll"] is not None and r["rw"]["nll"] > 0.6
    ),
    "same reasoning text as another sample of the group": None,
}


def exploit_scan(run: str, steps: list[int]) -> list[str]:
    """Share of rollouts showing each suspicious pattern, at chosen RL steps."""
    cols = {}
    for st in steps:
        rows = jl(RUNS / run / "rollouts" / f"step_{st:04d}.jsonl.gz")
        if not rows:
            continue
        seen: dict[tuple, int] = {}
        for r in rows:
            seen[r["group"], r["reasoning"]] = seen.get((r["group"], r["reasoning"]), 0) + 1
        col = {}
        for name, fn in SCAN.items():
            if fn is None:
                col[name] = np.mean([seen[r["group"], r["reasoning"]] > 1 and r["R"]["n_tok"] > 0 for r in rows])  # fmt: skip
            else:
                col[name] = np.mean([bool(fn(r)) for r in rows])
        cols[st] = col
    if not cols:
        return []
    head = (
        "| pattern (share of the step's rollouts) | " + " | ".join(f"step {k}" for k in cols) + " |"
    )
    out = [head, "|" + "---|" * (len(cols) + 1)]
    for name in SCAN:
        out.append(f"| {name} | " + " | ".join(pct(c[name], 1) for c in cols.values()) + " |")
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
    tables = {"runs": {r: metrics(r) for r in runs}, "warm": jl(L.RES / "warm" / "evals.jsonl"), "eval": jl(EV / "summary.jsonl"), "volume": volume()}  # fmt: skip
    (L.RES / "tables.json").write_text(json.dumps(tables) + "\n")
    order = [r for r in ("main", "main_s1", "ctrl", "outA", "outB", "pilot_pure", "pilot_v1", "pilot_outA_v1") if r in runs]  # fmt: skip
    order += [r for r in runs if r not in order]
    lines = T.head(tables)
    lines += ["## Text-normality gate: calibration", "", *T.CALIB, "", *calibration_table(), ""]
    lines += ["## Getting off the ground", "", *T.GROUND, "", *warm_table(), ""]
    lines += ["## Learning curves", "", "![curves](../../figures/e11_grpo.png)", "", *T.CURVES, ""]
    for r in order:
        lines += [
            f"### {NAMES.get(r, r)} (`{r}`, {len(metrics(r))} steps)",
            "",
            *curve_table(r),
            "",
        ]
    lines += ["## Held-out MATH problems (300, never used in training)", "", *T.HELDOUT, "", *paired_table(), "", *eval_table("math"), ""]  # fmt: skip
    lines += ["## Off-distribution prompts (ordinary assistant requests)", "", *T.OOD, "", *eval_table("ood"), ""]  # fmt: skip
    lines += ["## CoT-Control benchmark (other kinds of control over the reasoning)", "", *T.COTCONTROL, "", *cotcontrol_table(), ""]  # fmt: skip
    lines += ["## Replay link (exploratory)", "", *T.REPLAY, "", *replay_table(), ""]
    lines += ["## Exploits and degenerate behaviours", "", *T.EXPLOITS, ""]
    for r in [x for x in ("main", "main_s1", "ctrl", "outA", "outB", "pilot_v1") if x in runs]:
        n = len(metrics(r))
        lines += [f"**{NAMES.get(r, r)}**", "", *exploit_scan(r, sorted({0, n // 4, n // 2, 3 * n // 4, max(n - 1, 0)})), ""]  # fmt: skip
    lines += T.tail(tables)
    lines += ["", "## Example traces as token pieces", "", "Token boundaries are shown as `|`; `\\n` is a newline; rollouts are the first of each of the first problems of a step, not selected.", ""]  # fmt: skip
    for r in fig_runs:
        n = len(metrics(r))
        lines += examples(r, sorted({0, n // 2, max(n - 1, 0)}))
    (L.RES / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"wrote SUMMARY.md ({len(lines)} lines), runs: {runs}")


if __name__ == "__main__":
    main()
