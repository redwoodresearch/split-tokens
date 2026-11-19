"""E7 statistics helpers: per-conversation scores from the per-token score files, AUROC, paired
win rates, bootstrap intervals over conversations.

Per conversation and tokenisation (all sums over the assistant tokens, at the temperature the
conversation was sampled with):
  S   segmentation surprise = sum log q(token | string-compatible)   (<= 0; 0 = the only way)
  LL  log-likelihood of the tokens
  LW  LL - S = sum log(mass on string-compatible tokens)
  Z   typicality: (S + sum of entropies of q) / sqrt(sum of variances of log q); about N(0, 1) if
      the tokens were drawn from q given this string, negative if they are less likely than that
  smin  the most surprising single token (min of log q)
  off   number of tokens that are not the most likely compatible token
"""

from __future__ import annotations

import numpy as np
from e7_common import RES, read_jsonl

STATS = ("S", "LL", "LW", "Z", "smin", "off")


def conv_stats(row: dict) -> dict:
    t = row["temp"]
    lp = np.array(row["lpt"] if t != 1 else row["lp"])
    lz = np.array(row["lzt"] if t != 1 else row["lz"])
    s, h, v = lp - lz, np.array(row["h"]), np.array(row["v"])
    return {
        "S": float(s.sum()),
        "LL": float(lp.sum()),
        "LW": float(lz.sum()),
        "Z": float((s.sum() + h.sum()) / np.sqrt(v.sum() + 1e-6)),
        "smin": float(s.min()),
        "off": -float(len(s) - sum(row["best_is_token"])),  # negated: higher = more model-like
        "n": len(s),
    }


def load_scores(scorer: str, data: str, variant: str, f32: bool = False) -> dict[str, dict]:
    path = RES / "score" / f"{scorer}_on_{data}_{variant}{'_f32' if f32 else ''}.jsonl"
    if not path.exists() and path.with_suffix(".jsonl.gz").exists():
        path = path.with_suffix(".jsonl.gz")
    return {r["id"]: conv_stats(r) for r in read_jsonl(path)} if path.exists() else {}


def auroc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    _, inv, cnt = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def win(a, b) -> float:
    """Share of pairs with a > b, ties count half."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a > b) + 0.5 * (a == b)).mean()) if len(a) else float("nan")


def boot(fn, *arrays, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """fn(*arrays) with a 95% bootstrap interval, resampling conversations (rows of every array
    together)."""
    arrays = [np.asarray(x) for x in arrays]
    m = len(arrays[0])
    if m == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n):
        i = rng.integers(0, m, m)
        reps.append(fn(*(x[i] for x in arrays)))
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return float(fn(*arrays)), float(lo), float(hi)


def fmt(x, digits: int = 3, pct: bool = False) -> str:
    """'0.640 [0.620, 0.660]' from a (value, lo, hi) triple; pct=True prints percentages."""
    k = 100 if pct else 1
    d = 1 if pct else digits
    if isinstance(x, tuple):
        return f"{k * x[0]:.{d}f} [{k * x[1]:.{d}f}, {k * x[2]:.{d}f}]"
    return f"{k * x:.{d}f}"
