"""Shared helpers of the blog figures fig07 ... fig12 (blog_fig07.py ... blog_fig12.py), for
version 2 of splittok.blogstyle (paper-style figures; read notes/blog_figure_guide_v2.md).

Numbers come from the loaders of the old write-up figures (w_q58_lib.py, w_q910_common.py),
which read committed result files under results/ and assert each value against the
experiment's own printed table. This module adds row-plot helpers and two pooled estimates
that the old figures did not have. No inference, no API calls.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # fig12 decodes token ids with the cached tokenizer
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

import matplotlib

matplotlib.use("Agg")
import numpy as np
import w_q58_lib as L  # loaders for E2, E3, E6 and the E8 detect runs
from matplotlib.ticker import FuncFormatter

from splittok import blogstyle as bs

Q36, Q38 = L.Q36, L.Q38
M36, M38 = "Qwen3.6-35B", "Qwen3.8-27B"  # legend names
DODGE = 0.17  # rows: Qwen3.6 sits this far above the row centre, Qwen3.8 below


# ---- drawing ------------------------------------------------------------------------------------
def rows(ax, labels, top=0.65, bottom=0.65):
    """Category rows listed top to bottom on the y axis. Returns the row positions."""
    ys = list(range(len(labels)))
    bs.categorical(ax, "y", ys, labels)
    ax.set_ylim(ys[-1] + bottom, -top)
    return ys


def est(ax, y, e, color, **kw):
    """One L.Est on a row, with its capped 95% interval."""
    return bs.series(ax, y, e.v, e.lo, e.hi, color=color, horizontal=True, **kw)


def models():
    """Legend handles for the filled / open convention."""
    return [bs.handle(bs.INK, "o", M36), bs.handle(bs.INK, "o", M38, hollow=True)]


def thousands(ax, axis="x"):
    """Plain numbers with a thousands separator on a (log) axis."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def pct(e: L.Est) -> L.Est:
    """A proportion from L.mark_bal as a percentage."""
    return L.Est(100 * e.v, 100 * e.lo, 100 * e.hi, e.n, e.src, e.note)


# ---- pooled estimates (computed here from the per-example records) -------------------------------
def cluster_boot(stat, columns, groups, n: int = 2000, seed: int = 0):
    """Point estimate and 95% interval of stat(*columns), resampling whole groups (prompts)."""
    cols = [np.asarray(c, float) for c in columns]
    groups = np.asarray(groups)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    rng, reps = np.random.default_rng(seed), []
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        reps.append(stat(*(c[i] for c in cols)))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(stat(*cols)), float(lo), float(hi)


def balanced(a, b) -> float:
    """Balanced accuracy at threshold 0: live contexts called live, replays called replay."""
    return float(((a > 0).mean() + (b <= 0).mean()) / 2)


def mark_selfhosted_pooled() -> L.Est:
    """The Qwen3.6 mark adapter (1,000 training conversations) re-run on self-hosted GPUs: all
    four samples of results/e8_replicate (bf16 sampling seeds 0-2 and one float32 sample),
    pooled into one balanced accuracy; interval = bootstrap over prompts (the samples share
    their prompts). Each sample's own value is first checked against its summary by L.mark_bal."""
    runs = ("lora_bfloat16", "lora_bfloat16_seed1", "lora_bfloat16_seed2", "lora_float32")
    a, b, pid = [], [], []
    for run in runs:
        L.mark_bal("e8", run)
        recs = [r for r in L.read_jsonl(f"e8_replicate/rep_{run}.jsonl.gz") if r.get("ok")]
        a += [r["s_native"] for r in recs]
        b += [r["s_replay"] for r in recs]
        pid += [r["i"] for r in recs]
    v, lo, hi = cluster_boot(balanced, (a, b), pid)
    L.printed("e8_replicate/SUMMARY.md", f"{v:.3f} for the 35B")
    src = "pooled here from e8_replicate/rep_{" + ", ".join(runs) + "}.jsonl.gz"
    return L.Est(
        100 * v, 100 * lo, 100 * hi, len(a), src, "bootstrap over prompts, 2,000 resamples"
    )
