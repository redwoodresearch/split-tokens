"""E26 report: results/e26_icft_olmo/SUMMARY.md (and, through `captions`, figures/blog/captions_i.md).

    uv run experiments/e26_stats.py && uv run experiments/e26_report.py && uv run experiments/e26_figure.py

Every number comes from results/e26_icft_olmo/stats.json (written by e26_stats.py); nothing is typed
by hand. The prose templates are in experiments/e26_text.py; the READING section at the top of
SUMMARY.md is a placeholder there for the lead. Works on partial results: a table cell without a
result is ".", values from a checkpoint whose budgets are not all in are marked provisional, and
the last section lists what is missing. One process, numpy only (the exact permutation tests list
all 10! or 11! orderings in vectorised batches, a few seconds).
"""

from __future__ import annotations

import collections
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e26_lib as L

RES = L.RES
STAGES = (("pretrain", "Pretraining"), ("sft", "Instruction tuning"), ("rl", "RL"))
LOW = {"Pretraining": "pretraining", "Instruction tuning": "instruction tuning", "RL": "RL"}
OBJS = (("read", "Reading"), ("write", "Writing"))
# steps counted as 100% of a stage on the figures' x-axis (as figF_training_stages, experiments/e25_figure.py LENGTH)
LENGTH = {"sft": 45000, "rl": 1400}
# what the main run trains: design note, amendment 3 (read from main_plan.json when it is there)
PLAN3 = {"k": {"read": [10, 30, 100, 300, 1000, 10_000], "write": [1000, 3000, 10_000, 30_000, 100_000]},
         "k_visible": {"read": [10, 100, 1000], "write": [3000, 10_000, 30_000, 100_000]}, "k_control": [10_000, 100_000, "full"],
         "seed_1_at": ["o3-7b-s1413814", "o3-7b-think-sft", "o3-7b-think-rl-final"],
         "lr_side_run": {"k": 10_000, "lr_times_sqrt_k": [1.0, 0.3], "at": ["o3-7b-s25000", "o3-7b-s1413814", "o3-7b-think-rl-final"]}}  # fmt: skip
CANDIDATES = (("third", "A: third word split in two"), ("third_sp", "B: lone space before the third word"), ("tword_af", 'C: lone space after words with a "t"'))  # fmt: skip
CLEAN_PCT, CLEAN_WORSE = (
    2.0,
    60.0,
)  # the design's "clean": loss within 2%, judged worse in at most 60% of pairs
PRED = {
    ("pretrain", "read"): -1,
    ("pretrain", "write"): +1,
}  # predicted sign of the correlation of k-half with progress


def kval(k, n_full: int) -> float:
    return float(n_full) if k == "full" else float(k)


def fk(k) -> str:
    return "whole adapter" if k == "full" else f"{k:,}"


def fnum(v, nd: int = 1, sign: bool = False) -> str:
    return "." if v is None else f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def fci(e, nd: int = 1, sign: bool = False) -> str:
    if not e or e.get("v") is None:
        return "."
    f = f"+.{nd}f" if sign else f".{nd}f"
    return f"{e['v']:{f}} [{e['lo']:{f}}, {e['hi']:{f}}]"


def fmt_p(p) -> str:
    return "n/a" if p is None else f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"


class Data:
    """stats.json with the lookups the report and the figures share."""

    def __init__(self, path: Path = RES / "stats.json"):
        self.S = S = json.loads(path.read_text())
        self.ck = json.loads((RES / "checkpoints.json").read_text())
        self.meta = {c["key"]: c for c in self.ck}
        self.order = {c["key"]: i for i, c in enumerate(self.ck)}
        plan = json.loads((RES / "main_plan.json").read_text()) if (RES / "main_plan.json").exists() else {}  # fmt: skip
        self.plan = PLAN3 | {k: v for k, v in plan.get("amendment_3", {}).items() if k in PLAN3}
        self.mark = plan.get("mark", "third_sp")
        self.vis = "v_" + self.mark
        self.n_full = S["n_full"]
        self.jobs = [j for j in S["jobs"] if "error" not in j]
        self.errors = [j for j in S["jobs"] if "error" in j]
        self.cells = {(c["checkpoint"], c["objective"], c["mark"], c["k"]): c for c in S["cells"]}
        self.kh = {(r["checkpoint"], r["objective"], r["mark"]): r for r in S["k_half"]}
        self.base = {b["checkpoint"]: b for b in S["base"]}
        self.used = {(j["checkpoint"], j["objective"], self.jmark(j), j["k"], j["seed"]): j
                     for j in self.jobs if j.get("used") and j["objective"] != "base"}  # fmt: skip
        try:
            self.readers = json.loads((RES / "readers.json").read_text())
        except (OSError, ValueError):
            self.readers = None

    @staticmethod
    def jmark(j: dict):
        return j.get("eval_mark") if j["objective"] == "control" else j["mark"]

    def keys(self, stage: str) -> list[str]:
        return [c["key"] for c in self.ck if c["stage"] == stage]

    def grid(self, obj: str, mark: str) -> list:
        """The budgets the main run trains for this objective and watermark (or visible reference)."""
        if obj == "control":
            return list(self.plan["k_control"])
        return list(self.plan["k_visible"][obj]) if mark == self.vis else [*self.plan["k"][obj], "full"]  # fmt: skip

    def ks(self, obj: str, mark: str, keys=None) -> list:
        """Every budget with a result for this objective and mark (over `keys`), plus the planned ones."""
        have = {k for (c, o, m, k) in self.cells if (o, m) == (obj, mark) and (keys is None or c in keys)}  # fmt: skip
        if mark in (self.mark, self.vis):
            have |= set(self.grid(obj, mark))
        return sorted(have, key=lambda k: kval(k, self.n_full))

    def score(self, ck: str, obj: str, mark: str, k):
        c = self.cells.get((ck, obj, mark, k))
        return None if c is None else c["score"]

    def seeds(self, ck: str, mark: str) -> tuple:
        return (0, 1) if mark == self.mark and ck in self.plan["seed_1_at"] else (0,)

    def complete(self, ck: str, obj: str, mark: str, upto=None) -> bool:
        """Every planned budget of this checkpoint (up to `upto`) has a result, for every seed planned."""
        top = math.inf if upto is None else kval(upto, self.n_full)
        return all((ck, obj, mark, k, s) in self.used for k in self.grid(obj, mark) if kval(k, self.n_full) <= top for s in self.seeds(ck, mark))  # fmt: skip

    def final(self, r: dict) -> bool:
        """This k-half entry cannot change any more: every planned budget that could still move it
        has a result (all of them if the score never reaches 75; those up to the crossing otherwise)."""
        upto = {
            "interp": (r.get("between") or [None, None])[1],
            "below": self.grid(r["objective"], r["mark"])[0],
        }.get(r["status"])
        return self.complete(r["checkpoint"], r["objective"], r["mark"], upto)

    def untrained(self, ck: str, obj: str, mark: str | None = None):
        u = ((self.base.get(ck) or {}).get("untrained") or {}).get(mark or self.mark) or {}
        e = u.get("read", {}).get("acc") if obj == "read" else u.get("write", {}).get("placement")
        return e

    # ---- parameters needed (k-half)
    def khalf(self, ck: str, obj: str, mark: str) -> dict | None:
        r = self.kh.get((ck, obj, mark))
        return None if r is None or r["status"] == "none" else r

    def bound(self, r: dict) -> tuple[float, bool]:
        """(number of parameters to draw, outside the budgets tried) of one k-half entry: an
        off-grid value sits at the smallest (below) or largest (above) budget that was run."""
        if r["status"] == "below":
            return kval(r["k_half"], self.n_full), True
        if r["status"] == "above":
            return max(kval(k if k == "full" else int(k), self.n_full) for k in r["scores"]), True
        return float(r["k_half"]), False

    def fkh(self, r: dict | None, flag: bool = True) -> str:
        if r is None:
            return "."
        v, off = self.bound(r)
        name = "the whole adapter" if v == self.n_full else f"{v:,.0f}"
        s = f"{r['status']} {name}" if off else f"{v:,.0f}"
        prov = flag and not self.final(r)
        return s + (" (provisional)" if prov else "")

    def seed_khalf(self, ck: str, obj: str, mark: str) -> dict:
        """{seed: k-half entry} from each seed's own scores, where more than one seed was run."""
        by = collections.defaultdict(dict)
        for (c, o, m, k, s), j in self.used.items():
            if (c, o, m) == (ck, obj, mark) and j.get("score") is not None:
                by[s][k] = j["score"]
        if len(by) < 2:
            return {}
        return {s: {**L.k_half(p, self.n_full), "scores": {str(k): v for k, v in p.items()}} for s, p in sorted(by.items())}  # fmt: skip

    # ---- x of a checkpoint on the figures
    def xpos(self, ck: str) -> float:
        c = self.meta[ck]
        if c["stage"] == "pretrain":
            return c["x"] * 1e9
        return 100.0 if c["x"] is None else 100.0 * c["x"] / LENGTH[c["stage"]]

    def xname(self, ck: str) -> str:
        c = self.meta[ck]
        if c["stage"] == "pretrain":
            return f"{c['x']:,.1f}"
        return "release (after step 43,000; no published step)" if c["x"] is None else f"{c['x']:,}"

    def xshort(self, ck: str) -> str:
        c = self.meta[ck]
        if c["stage"] == "pretrain":
            return f"{c['x']:,.0f} billion tokens"
        return "the release" if c["x"] is None else f"step {c['x']:,}"

    # ---- the adapter the damage figure and table show
    def smallest_reaching(self, ck: str, obj: str, ks=None) -> dict | None:
        """First-seed job of the watermark with the fewest trained parameters whose score reaches
        75; the whole adapter if none does (None if that is not in yet)."""
        js = [j for (c, o, m, k, s), j in self.used.items() if (c, o, m, s) == (ck, obj, self.mark, 0) and (ks is None or k in ks)]  # fmt: skip
        js.sort(key=lambda j: kval(j["k"], self.n_full))
        ok = [j for j in js if (j.get("score") or 0) >= L.THRESH]
        return ok[0] if ok else next((j for j in js if j["k"] == "full"), None)

    def nearest_control(self, ck: str, k) -> dict | None:
        cs = [j for (c, o, m, kk, s), j in self.used.items() if (c, o, s) == (ck, "control", 0)]
        d = lambda j: abs(math.log10(kval(j["k"], self.n_full)) - math.log10(kval(k, self.n_full)))
        return min(cs, key=d) if cs else None

    # ---- what the plan expects
    def expected(self) -> list[tuple]:
        out, a = [], self.plan
        for c in self.ck:
            ck = c["key"]
            out.append((ck, "base", "none", 0, 0))
            for obj in ("read", "write"):
                for seed in (0, 1) if ck in a["seed_1_at"] else (0,):
                    out += [(ck, obj, self.mark, k, seed) for k in self.grid(obj, self.mark)]
                out += [(ck, obj, self.vis, k, 0) for k in self.grid(obj, self.vis)]
            out += [(ck, "control", self.mark, k, 0) for k in a["k_control"]]
        return out

    def side_jobs(self) -> list[dict]:
        """The learning-rate side runs: writing at 10,000 trained parameters with 1/sqrt(k) or 0.3/sqrt(k)."""
        k = self.plan["lr_side_run"]["k"]
        out = []
        for j in self.jobs:
            if j["objective"] == "write" and j["k"] == k and j["mark"] in (self.mark, self.vis):
                mult = j["lr"] * math.sqrt(k)
                m = next((x for x in self.plan["lr_side_run"]["lr_times_sqrt_k"] if abs(mult / x - 1) < 0.02), None)  # fmt: skip
                if m is not None:
                    out.append({**j, "mult": m})
        return out

    def missing(self) -> tuple[list[tuple], int]:
        exp = self.expected()
        miss = [e for e in exp if (e[0] not in self.base if e[1] == "base" else e not in self.used)]
        side = {(j["checkpoint"], j["mark"], j["mult"]) for j in self.side_jobs()}
        a = self.plan["lr_side_run"]
        want = [(ck, "write (learning-rate side run)", m, a["k"], f"lr {x:g}/sqrt(k)")
                for ck in a["at"] for m in (self.mark, self.vis) for x in a["lr_times_sqrt_k"] if (ck, m, x) not in side]  # fmt: skip
        return miss + want, len(exp) + len(a["at"]) * 2 * len(a["lr_times_sqrt_k"])


# ----------------------------------------------------------------------------- exact Spearman test

_NULL: dict = {}


def _null(r2: tuple) -> np.ndarray:
    """Over ALL orderings of the doubled ranks r2: how often S = sum_i i * r2[ordering(i)] takes each
    value (index = S). Lists the n! orderings as (n! / 8!) batches of 8! = 40,320."""
    key = tuple(sorted(r2))
    if key not in _NULL:
        r, n = np.array(key, np.int64), len(key)
        m = min(n, 8)
        tail = np.array(list(itertools.permutations(range(m))), np.int64)
        w = np.arange(n, dtype=np.int64)
        hist = np.zeros(int(w.sum() * r.max()) + 1, np.int64)
        for head in itertools.permutations(range(n), n - m):
            rest = np.array(sorted(set(range(n)) - set(head)), np.int64)
            s = r[rest][tail] @ w[n - m :] + int((r[list(head)] * w[: n - m]).sum())
            hist += np.bincount(s, minlength=len(hist))
        assert hist.sum() == math.factorial(n)
        _NULL[key] = hist
    return _NULL[key]


def spearman_exact(y) -> dict | None:
    """Spearman correlation between the order of `y` (progress: no ties) and its values (ties get
    the mean rank), with exact permutation p-values over all n! orderings: two-sided (|rho| at
    least as large), `p_less` (rho at most the observed: a fall) and `p_greater` (a rise)."""
    from scipy.stats import rankdata

    y = np.asarray(y, float)
    n = len(y)
    if n < 4:
        return None
    r2 = np.rint(2 * rankdata(y)).astype(np.int64)
    w = np.arange(n, dtype=np.int64)
    wc, rc = w - w.mean(), r2 - r2.mean()
    den = math.sqrt(float((wc**2).sum() * (rc**2).sum()))
    if den == 0:
        return {"n": n, "rho": None}
    hist = _null(tuple(r2))
    s = np.arange(len(hist), dtype=np.int64)
    s_obs = int((w * r2).sum())
    d, d_obs = (
        n * s - w.sum() * r2.sum(),
        n * s_obs - w.sum() * r2.sum(),
    )  # integers, proportional to rho
    tot = hist.sum()
    return {"n": n, "rho": float((wc * rc).sum() / den), "p_two": float(hist[np.abs(d) >= abs(d_obs)].sum() / tot),
            "p_less": float(hist[s <= s_obs].sum() / tot), "p_greater": float(hist[s >= s_obs].sum() / tot), "orderings": int(tot)}  # fmt: skip


def sgn(v) -> int:
    return 0 if v is None or v == 0 else 1 if v > 0 else -1


def trend(d: Data, stage: str, obj: str, keys: list[str] | None = None) -> dict:
    """The design note's verdict rule for one stage and objective (see `verdict_section`)."""
    keys = keys or d.keys(stage)
    rows = [(k, d.khalf(k, obj, d.mark)) for k in keys]
    have = [(k, r) for k, r in rows if r is not None]
    val = lambda r: {"below": -math.inf, "above": math.inf}.get(r["status"], r["log10_k_half"])
    out = {"stage": stage, "objective": obj, "n_stage": len(keys), "n": len(have),
           "n_off": sum(r["status"] != "interp" for _, r in have),
           "n_provisional": sum(not d.final(r) for _, r in have) + len(keys) - len(have),
           "main": spearman_exact([val(r) for _, r in have])}  # fmt: skip
    mv = [r["log10_minus_visible"] for _, r in have if r.get("log10_minus_visible") is not None]
    out["minus_visible"] = spearman_exact(mv)
    out["n_minus_visible"] = len(mv)
    s10 = [d.score(k, obj, d.mark, 10_000) for k in keys]
    out["score10k"] = spearman_exact([v for v in s10 if v is not None])
    out["n_score10k"] = sum(v is not None for v in s10)
    out["fallback"] = out["n_off"] > 3
    use = out["score10k"] if out["fallback"] else out["main"]
    pred = PRED.get((stage, obj))
    if pred is not None and out["fallback"]:
        pred = -pred  # a k-half that falls is a score at a fixed budget that rises
    out["pred"], out["use"] = pred, use
    if use is None:
        v = "undecided: fewer than 4 checkpoints"
    elif use["rho"] is None:
        v = "undecided: no correlation (all values equal)"
    elif pred is None:
        what = (
            "the score at 10,000 trained parameters"
            if out["fallback"]
            else "the number of parameters needed"
        )
        v = (f"exploratory, two-sided: {what} {'rises' if use['rho'] > 0 else 'falls'} with progress (p < 0.05)" if use["p_two"] < 0.05
             else "exploratory, two-sided: no monotone trend at p < 0.05")  # fmt: skip
    else:
        p_one = use["p_less"] if pred < 0 else use["p_greater"]
        out["p_one"] = p_one
        v = "supported" if sgn(use["rho"]) == pred and p_one < 0.05 else "contradicted" if sgn(use["rho"]) == -pred and use["p_two"] < 0.05 else "undecided"  # fmt: skip
    a, b = out["main"], out["minus_visible"]
    if a is None or b is None or a["rho"] is None or b["rho"] is None:
        out["robust"] = "not computable"
    elif sgn(a["rho"]) != sgn(b["rho"]):
        out["robust"] = "sign differs"
        v = "undecided (the sign differs once the visible reference is subtracted)" + ("" if v.startswith("undecided") else f"; without that check: {v}")  # fmt: skip
    else:
        out["robust"] = "same sign"
    out["verdict"] = v
    return out


def shared_budgets(d: Data) -> list[dict]:
    """The visible reference was trained at fewer budgets than the watermark, so its parameters needed
    are read off a longer straight line. Per stage and objective: the ratio watermark / reference with
    each read from its own budgets (as in stats.json), and with both read from only the budgets the
    two share at that checkpoint; and the correlation of the log ratio with progress, both ways."""
    out = []
    for stage, sname in STAGES:
        for obj, oname in OBJS:
            own, shared, common = [], [], None
            for ck in d.keys(stage):
                pts = {m: {k: v for k in d.ks(obj, m, [ck]) if (v := d.score(ck, obj, m, k)) is not None} for m in (d.mark, d.vis)}  # fmt: skip
                both = set(pts[d.mark]) & set(pts[d.vis])
                if not both:
                    continue
                common = both if common is None else common & both
                r = d.khalf(ck, obj, d.mark)
                if r and r.get("log10_minus_visible") is not None:
                    own.append(r["log10_minus_visible"])
                a, b = (L.k_half({k: pts[m][k] for k in both}, d.n_full) for m in (d.mark, d.vis))
                if a["status"] == b["status"] == "interp":
                    shared.append(a["log10_k_half"] - b["log10_k_half"])
            med = lambda v: 10 ** float(np.median(v)) if v else None
            out.append({"stage": sname, "objective": oname, "budgets": sorted(common or (), key=lambda k: kval(k, d.n_full)),
                        "n_own": len(own), "n_shared": len(shared), "ratio_own": med(own), "ratio_shared": med(shared),
                        "rho_own": spearman_exact(own), "rho_shared": spearman_exact(shared)})  # fmt: skip
    return out


# ----------------------------------------------------------------------------- tables


def frho(t: dict | None) -> str:
    if t is None:
        return "n/a (fewer than 4 checkpoints)"
    if t["rho"] is None:
        return f"not defined: all {t['n']} values equal"
    return f"{t['rho']:+.3f} (n = {t['n']})"


def status_line(d: Data) -> str:
    import e26_text as X

    miss, n_exp = d.missing()
    kw = {"n_expected": n_exp, "n_have": n_exp - len(miss), "n_missing": len(miss), "built": d.S["built"]}  # fmt: skip
    return (X.STATUS_PARTIAL if miss else X.STATUS_DONE).format(**kw)


def score_cell(d: Data, ck: str, obj: str, mark: str, k) -> str:
    """Seed-mean score of a cell; a whole adapter not trained at 3e-4 says so."""
    c = d.cells.get((ck, obj, mark, k))
    if c is None:
        return "."
    odd = k == "full" and any(abs(x - 3e-4) > 1e-9 for x in c["lr"])
    return fnum(c["score"]) + (f" (lr {c['lr'][0]:g})" if odd else "")


def checkpoint_tables(d: Data) -> list[str]:
    md = []
    for obj, oname in OBJS:
        for stage, sname in STAGES:
            keys = d.keys(stage)
            ks, vks = d.ks(obj, d.mark, keys), d.ks(obj, d.vis, keys)
            xh = "tokens seen (billions)" if stage == "pretrain" else "step"
            md += [f"### {oname}, {LOW[sname]}", "",
                   f"| checkpoint | {xh} | untrained | " + " | ".join(fk(k) for k in ks) + " | parameters needed | visible reference: "
                   + " | visible reference: ".join(fk(k) for k in vks) + " | visible reference: parameters needed | log10 of the ratio, watermark / reference |",
                   "|" + "---|" * (7 + len(ks) + len(vks))]  # fmt: skip
            for ck in keys:
                cell = lambda m, k, ck=ck, obj=obj: score_cell(d, ck, obj, m, k)
                r, rv = d.khalf(ck, obj, d.mark), d.khalf(ck, obj, d.vis)
                u = d.untrained(ck, obj)
                md.append(f"| `{ck}` | {d.xname(ck)} | {fnum(u['v']) if u else '.'} | " + " | ".join(cell(d.mark, k) for k in ks) + f" | {d.fkh(r)} | "
                          + " | ".join(cell(d.vis, k) for k in vks) + f" | {d.fkh(rv)} | {fnum(r.get('log10_minus_visible') if r else None, 2, True)} |")  # fmt: skip
            md.append("")
    return md


def verdict_section(d: Data) -> list[str]:
    T = {(s, o): trend(d, s, o) for s, _ in STAGES for o, _ in OBJS}
    md = [("Rule (design note, \"What the hypotheses predict, and the verdict rule\"): per stage, Spearman correlation between progress (the order of the checkpoints: tokens seen or step; "
           "the instruction-tuning release last) and the parameters needed. A value outside the budgets tried is ranked at that end and tied with the others there. "
           "p-values are exact: every one of the n! orderings of the checkpoints is counted (3,628,800 for 10 checkpoints, 39,916,800 for 11). "
           "Pretraining is confirmatory and one-sided: H-read predicts that the parameters needed to read FALL, H-write that the parameters needed to write RISE. "
           "Supported = the predicted sign with one-sided p < 0.05; contradicted = the opposite sign with two-sided p < 0.05; otherwise undecided. "
           "Instruction tuning and RL are exploratory and two-sided (the owner stated no direction). "
           "Robustness: the same correlation for log10(parameters needed) minus the visible reference's; if its sign differs, the verdict is undecided. "
           "It can only be computed over checkpoints where both values lie inside the budgets tried (the reference was trained at three budgets for reading and four for writing). "
           "Fallback: if more than three checkpoints of a stage are outside the budgets tried, the verdict uses the score at 10,000 trained parameters instead "
           "(the predicted sign flips: fewer parameters needed = a higher score at a fixed budget)."), "",
          ("| stage | objective | checkpoints with a value (of) | outside the budgets tried | correlation, parameters needed | exact p: two-sided | exact p: falls | exact p: rises | "
           "correlation after subtracting the visible reference | its exact two-sided p | robustness check | correlation, score at 10,000 | its exact two-sided p | verdict uses | VERDICT |"),
          "|" + "---|" * 15]  # fmt: skip
    for stage, sname in STAGES:
        for obj, oname in OBJS:
            t = T[stage, obj]
            a, b, c = t["main"], t["minus_visible"], t["score10k"]
            p = lambda x, k: fmt_p(x.get(k)) if x and x.get("rho") is not None else "n/a"
            hyp = {
                ("pretrain", "read"): "H-read: ",
                ("pretrain", "write"): "H-write (first half): ",
            }.get((stage, obj), "")
            prov = (
                f" PROVISIONAL ({t['n_provisional']} of {t['n_stage']} checkpoints incomplete)"
                if t["n_provisional"]
                else ""
            )
            md.append(f"| {sname} | {oname.lower()} | {t['n']} ({t['n_stage']}) | {t['n_off']} | {frho(a)} | {p(a, 'p_two')} | {p(a, 'p_less')} | {p(a, 'p_greater')} | "
                      f"{frho(b)} | {p(b, 'p_two')} | {t['robust']} | {frho(c)} | {p(c, 'p_two')} | "
                      f"{'score at 10,000 (more than three outside)' if t['fallback'] else 'parameters needed'} | **{hyp}{t['verdict']}**{prov} |")  # fmt: skip
    # the second half of H-write, from the damage section
    last3 = d.keys("pretrain")[-3:]
    md += ["", ("Second half of H-write (\"cannot be trained in without damaging the model\"): the rule judges it from the damage section, at the last three pretraining checkpoints: "
                "is there a clean adapter that writes at a score of 75? (Clean: loss on ordinary text within 2% of the untrained checkpoint's AND judged worse by the readers in at most 60% of pairs. "
                "The readers saw one writing adapter per checkpoint; the loss criterion is known for every budget.)"), "",
           "| checkpoint | budgets whose writing score reaches 75 | of these, loss within 2% | of these, loss more than 2% lower | the adapter the readers saw | its change in loss (%) | judged worse (% of pairs) | clean adapter that writes at 75? |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for ck in last3:
        md.append(clean_row(d, ck, "write", short=True))
    # exploratory: the prediction written in the design note concerns the first 12,000 steps of instruction tuning
    first = [k for k in d.keys("sft") if d.meta[k]["x"] is not None and d.meta[k]["x"] <= 12000]
    t = trend(d, "sft", "write", first)
    a = t["main"]
    md += ["", ("Not part of the rule, exploratory: the design note's own prediction for instruction tuning is about its first 12,000 steps "
                f"(\"k-half for writing falls over the first 12,000 steps\"). Over those {len(first)} checkpoints (step 0 to 12,000), writing: correlation of the parameters needed with step "
                f"{frho(a)}, exact p two-sided {fmt_p(a.get('p_two')) if a and a.get('rho') is not None else 'n/a'}, exact p for a fall {fmt_p(a.get('p_less')) if a and a.get('rho') is not None else 'n/a'}; "
                f"{t['n_off']} outside the budgets tried{'; PROVISIONAL' if t['n_provisional'] else ''}."), ""]  # fmt: skip
    # not part of the rule: the reference has fewer budgets than the watermark
    md += [("Not part of the rule, a check on the comparison with the visible reference: the reference was trained at fewer budgets than the token watermark, so its parameters needed are read off a longer "
            "straight line (for reading, between 100 and 1,000 trained parameters where the watermark has a budget at 300 in between), and a longer line over a curve that bends upward gives a lower value. "
            "The table repeats the comparison with both values read from only the budgets the two share at each checkpoint. Ratio = parameters needed for the token watermark divided by the reference's, "
            "median over the stage's checkpoints where both lie inside the budgets."), "",
           ("| stage | objective | budgets shared by all checkpoints of the stage | ratio, each from its own budgets (checkpoints) | ratio, both from the shared budgets (checkpoints) | "
            "correlation of the log ratio with progress, own budgets (the robustness column above) | the same, shared budgets | its exact two-sided p |"),
           "|" + "---|" * 8]  # fmt: skip
    fr = lambda v, n: "n/a" if v is None else f"{v:.2f} ({n})"
    for r in shared_budgets(d):
        b = r["rho_shared"]
        md.append(f"| {r['stage']} | {r['objective'].lower()} | {_budgets(r['budgets'], d.n_full) if r['budgets'] else 'none'} | {fr(r['ratio_own'], r['n_own'])} | {fr(r['ratio_shared'], r['n_shared'])} | "
                  f"{frho(r['rho_own'])} | {frho(b)} | {fmt_p(b.get('p_two')) if b and b.get('rho') is not None else 'n/a'} |")  # fmt: skip
    md.append("")
    return md


def job_at(d: Data, ck: str, obj: str, k, seed: int = 0, mark: str | None = None) -> dict | None:
    return d.used.get((ck, obj, mark or d.mark, k, seed))


def clean_row(d: Data, ck: str, obj: str, short: bool = False) -> str:
    """One row of the "clean adapter" table for a checkpoint and objective (first seed)."""
    js = sorted((j for (c, o, m, k, s), j in d.used.items() if (c, o, m, s) == (ck, obj, d.mark, 0)), key=lambda j: kval(j["k"], d.n_full))  # fmt: skip
    reach = [j for j in js if (j.get("score") or 0) >= L.THRESH]
    pct = lambda j: (j.get("bpb", {}).get("d_base_pct") or {}).get("v")
    within = [j for j in reach if pct(j) is not None and abs(pct(j)) <= CLEAN_PCT]
    lower = [j for j in reach if pct(j) is not None and pct(j) < -CLEAN_PCT]
    rd = next((r for r in (d.readers or {}).get("cells", []) if (r["checkpoint"], r["objective"]) == (ck, obj)), None)  # fmt: skip
    rj = next((j for j in d.jobs if rd and j["job_id"] == rd["job_id"]), None)
    done = d.complete(ck, obj, d.mark)
    if rd is None:
        seen, dl, worse, clean = "not read yet", ".", ".", "not known yet (no readers' result)"
        if js and not reach and done:
            clean = "no (no budget reaches 75)"
        elif reach and not within and not lower and done:
            clean = "no (every budget that reaches 75 raises the loss by more than 2%)"
    else:
        p = pct(rj) if rj else None
        seen = f"{fk(rd['k'])}, score {fnum(rd.get('score'))}, {rd['n']} pairs"
        dl, worse = fnum(p, 2, True), fnum(rd["adapter_worse_pct"])
        ok_score, ok_read = (
            (rd.get("score") or 0) >= L.THRESH,
            rd["adapter_worse_pct"] <= CLEAN_WORSE,
        )
        why = [w for w, ok in (("score below 75", ok_score), ("loss more than 2% HIGHER", p is not None and p <= CLEAN_PCT),
                               ("judged worse in more than 60% of pairs", ok_read)) if not ok]  # fmt: skip
        if p is None:
            clean = "not known (no loss for the adapter the readers saw)"
        elif why:
            clean = "no for the adapter the readers saw: " + ", ".join(why)
            if ok_score and any(j["job_id"] != rd["job_id"] for j in within):
                clean += "; other budgets reach 75 with the loss within 2% but were not read"
        elif p < -CLEAN_PCT:
            clean = "by the letter no: the loss is more than 2% LOWER (not within 2%); yes if only a rise counts"
        else:
            clean = "yes"
    lst = lambda xs: (
        ", ".join(f"{fk(j['k'])} ({pct(j):+.2f}%)" for j in xs) or ("none" if reach else ".")
    )
    cells = [
        ", ".join(fk(j["k"]) for j in reach) or ("none" if js else "."),
        lst(within),
        lst(lower),
        seen,
        dl,
        worse,
        clean,
    ]
    head = f"| `{ck}` | " if short else f"| `{ck}` | {dict(OBJS)[obj].lower()} | "
    return head + " | ".join(cells) + " |"


def damage_section(d: Data) -> list[str]:
    md = [("Loss on ordinary text: bits per byte on the 1,000 test passages in ordinary tokens. **vs untrained** = the adapter's loss against the same checkpoint without an adapter, in percent "
           "[95% bootstrap interval over passages, paired]. **vs control** = against the control with the same number of trained parameters, the same seed and the same learning rate "
           "(trained on the same passages without a watermark); controls exist at " + ", ".join(fk(k) for k in d.plan["k_control"]) + " trained parameters. First seed. "
           "Positive = the adapter predicts ordinary text worse."), ""]  # fmt: skip
    for obj, oname in OBJS:
        for stage, sname in STAGES:
            keys = d.keys(stage)
            ks = d.ks(obj, d.mark, keys)
            cks = [
                k
                for k in ks
                if any((ck, "control", d.mark, k, 0) in d.used for ck in keys)
                or k in d.plan["k_control"]
            ]
            cks = [k for k in cks if k in ks]
            md += [f"### {oname} adapter, {LOW[sname]}: change in loss on ordinary text (%)", "",
                   "| checkpoint | untrained, bits per byte | " + " | ".join(f"vs untrained: {fk(k)}" for k in ks) + " | "
                   + " | ".join(f"vs control: {fk(k)}" for k in cks) + " |", "|" + "---|" * (2 + len(ks) + len(cks))]  # fmt: skip
            for ck in keys:
                b = (d.base.get(ck) or {}).get("bpb")
                e = lambda k, f, ck=ck, obj=obj: (
                    (job_at(d, ck, obj, k) or {}).get("bpb") or {}
                ).get(f)
                md.append(f"| `{ck}` | {fnum(b['v'], 4) if b else '.'} | " + " | ".join(fci(e(k, "d_base_pct"), 2, True) for k in ks) + " | "
                          + " | ".join(fci(e(k, "d_control_pct"), 2, True) for k in cks) + " |")  # fmt: skip
            md.append("")
    md += ["### Control (no watermark): change in loss on ordinary text against the untrained checkpoint (%), and its placement score", "",
           "| checkpoint | " + " | ".join(f"{fk(k)}: loss" for k in d.plan["k_control"]) + " | " + " | ".join(f"{fk(k)}: placement score" for k in d.plan["k_control"]) + " |",
           "|" + "---|" * (1 + 2 * len(d.plan["k_control"]))]  # fmt: skip
    for c in d.ck:
        js = [job_at(d, c["key"], "control", k) for k in d.plan["k_control"]]
        md.append(f"| `{c['key']}` | " + " | ".join(fci((j or {}).get("bpb", {}).get("d_base_pct"), 2, True) for j in js) + " | " + " | ".join(fnum((j or {}).get("score")) for j in js) + " |")  # fmt: skip
    md += ["", '### Transcripts read by subagents, and the design\'s "clean" verdict', ""]
    if d.readers is None:
        md += ["`results/e26_icft_olmo/readers.json` does not exist yet (it is written by `uv run experiments/e26_readers.py collect`): the readers' columns below are empty and no adapter can be called clean yet.", ""]  # fmt: skip
    else:
        r = d.readers
        md += [(f"{r['n_read']} of {r['n_items']} pairs read ({r['n_unusable_rows']} unusable rows). A pair is one continuation by the adapter and one by the untrained checkpoint of the same passage, "
                "order shuffled, source hidden. Judged worse: share of pairs in which the reader called the adapter's text the worse one (\"same\" counts half; 50 = no difference)."), ""]  # fmt: skip
    md += [("Per checkpoint and objective: the adapter the readers saw is the one with the fewest trained parameters among those that generated text whose score reaches 75 "
            "(the whole adapter if none does). **Clean** = its loss on ordinary text is within 2% of the untrained checkpoint's AND it is judged worse in at most 60% of pairs. "
            "\"Within 2%\" is taken in both directions, as the design note words it. An adapter trained on these passages can also LOWER the loss on ordinary text of the same kind by more than 2%; "
            "such an adapter is not clean by the letter and is flagged, so that the lead can decide whether only a rise should count."), "",
           "| checkpoint | objective | budgets whose score reaches 75 | of these, loss within 2% | of these, loss more than 2% lower | the adapter the readers saw | its change in loss (%) | judged worse (% of pairs) | read or written at 75 with a clean adapter? |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for obj, _ in OBJS:
        md += [clean_row(d, c["key"], obj) for c in d.ck]
    if d.readers is not None:
        md += ["", "Readers' columns for every cell they read (the control is paired with the untrained checkpoint in the same way):", "",
               "| checkpoint | text from | trained parameters | pairs | adapter's text judged broken (%) | untrained checkpoint's text judged broken (%) | adapter judged worse (% of pairs) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        name = {"read": "reading adapter", "write": "writing adapter", "control": "control"}
        for r in sorted(
            d.readers["cells"], key=lambda r: (d.order.get(r["checkpoint"], 99), r["objective"])
        ):
            md.append(f"| `{r['checkpoint']}` | {name.get(r['objective'], r['objective'])} | {fk(r['k'])} | {r['n']} | {r['adapter_broken_pct']:.1f} | {r['untrained_broken_pct']:.1f} | {r['adapter_worse_pct']:.1f} |")  # fmt: skip
    md.append("")
    return md


GEN_METRICS = (("followed_pct", "Share of places where the rule is followed in freely generated text (%)", 1),
               ("oov_per_1000_words", "Words not in the dictionary, per 1,000 words", 1), ("loops_pct", "Continuations with a repeated loop (%)", 1),
               ("invalid_pct", "Continuations that are not valid text (%)", 1), ("mean_tokens", "Mean length (tokens, of 100)", 1),
               ("off_site_per_1000_tokens", "Non-canonical tokens at other places, per 1,000 generated tokens", 2))  # fmt: skip


def gen_section(d: Data) -> list[str]:
    g = d.plan.get("generation") or {
        "read": ["1000", "10000", "full"],
        "write": ["1000", "10000", "100000", "full"],
    }
    tok = lambda s: "full" if s == "full" else int(s)
    cols = [
        ("untrained, after ordinary text", "base", None, "canon"),
        ("untrained, after watermarked text", "base", None, "marked"),
    ]
    cols += [(f"control, {fk(k)}", "control", k, "canon") for k in d.plan["k_control"]]
    cols += [(f"reading adapter, {fk(tok(k))}", "read", tok(k), "marked") for k in g["read"]]
    cols += [(f"writing adapter, {fk(tok(k))}", "write", tok(k), "marked") for k in g["write"]]

    def val(ck, col, metric):
        _, obj, k, pre = col
        src = (
            (d.base.get(ck) or {}).get("gen")
            if obj == "base"
            else (job_at(d, ck, obj, k) or {}).get("gen")
        )
        return ((src or {}).get(f"{d.mark}|{pre}") or {}).get(metric)

    n_gen = sum(1 for j in d.jobs if j.get("gen"))
    md = [("200 continuations of 100 tokens at temperature 0.7 per source, from the 200 passages kept for generation. The untrained checkpoint and the control continue a prefix in ordinary tokens "
           "or (untrained only, second column) a prefix that already carries the token watermark; the reading and writing adapters continue a watermarked prefix. "
           "A place is a spot in the generated part where the rule asks for a lone space (the space before the third word of a sentence that starts in the generated text); "
           "it is followed if the lone space is there. A loop is a 5-token sequence repeated three or more times. Dictionary: the macOS word list, lower-case words of four or more letters. "
           f"First seed. {n_gen} runs with generated text so far."), ""]  # fmt: skip
    for metric, title, nd in GEN_METRICS:
        md += [
            f"### {title}",
            "",
            "| checkpoint | " + " | ".join(c[0] for c in cols) + " |",
            "|" + "---|" * (1 + len(cols)),
        ]
        for c in d.ck:
            md.append(
                f"| `{c['key']}` | "
                + " | ".join(fnum(val(c["key"], col, metric), nd) for col in cols)
                + " |"
            )
        md.append("")
    md += ["### Number of places behind the shares in the first table", "", "| checkpoint | " + " | ".join(c[0] for c in cols) + " |", "|" + "---|" * (1 + len(cols))]  # fmt: skip
    for c in d.ck:
        md.append(
            f"| `{c['key']}` | "
            + " | ".join(
                str(v) if (v := val(c["key"], col, "places")) is not None else "." for col in cols
            )
            + " |"
        )
    md.append("")
    return md


def calibration_section(d: Data) -> list[str]:
    cal = d.plan["lr_side_run"]["at"]
    by = collections.defaultdict(list)
    for j in d.jobs:
        if j["objective"] in ("read", "write") and j["seed"] == 0 and j["checkpoint"] in cal:
            by[j["checkpoint"], j["objective"], j["mark"], j["k"]].append(j)

    def cell(ck, obj, mark, k):
        js = by.get((ck, obj, mark, k), [])
        if k != "full":
            js = [j for j in js if abs(j["lr"] * math.sqrt(k) / d.S["lr_mult"] - 1) < 0.02]
            return fnum(js[0]["score"]) if js else "."
        return (
            ", ".join(
                f"{fnum(j['score'])} (lr {j['lr']:g})" for j in sorted(js, key=lambda j: -j["lr"])
            )
            or "."
        )

    md = [("The three candidates at the three calibration checkpoints, first seed: score at 1,000 and 30,000 trained parameters and with the whole adapter at both learning rates that were tried for it. "
           "Rule (design note): the trickiest candidate whose whole adapter reaches 75 on both reading and writing at `o3-7b-s1413814`. Chosen: B (amendment 3). "
           "Untrained = the checkpoint without an adapter."), "",
          "| checkpoint | candidate | reading: untrained | reading: 1,000 | reading: 30,000 | reading: whole adapter | writing: untrained | writing: 1,000 | writing: 30,000 | writing: whole adapter |",
          "|" + "---|" * 10]  # fmt: skip
    for ck in cal:
        for mark, name in CANDIDATES:
            u = lambda o, ck=ck, mark=mark: fnum(e["v"]) if (e := d.untrained(ck, o, mark)) else "."
            md.append(f"| `{ck}` | {name}{' (chosen)' if mark == d.mark else ''} | {u('read')} | " + " | ".join(cell(ck, "read", mark, k) for k in (1000, 30_000, "full"))
                      + f" | {u('write')} | " + " | ".join(cell(ck, "write", mark, k) for k in (1000, 30_000, "full")) + " |")  # fmt: skip
    md += ["", "Visible reference of each candidate (a dagger at the same places), run in calibration at `o3-7b-s1413814` for the learning-rate check of amendment 1:", "",
           "| reference for | reading: 1,000 | reading: whole adapter | reading at 1,000: last training loss | writing: 1,000 | writing: whole adapter | writing at 1,000: last training loss |",
           "|" + "---|" * 7]  # fmt: skip
    for mark, name in CANDIDATES:
        ck, v = "o3-7b-s1413814", "v_" + mark
        tl = lambda o, ck=ck, v=v: fnum(next((j.get("final_train_loss") for j in by.get((ck, o, v, 1000), []) if abs(j["lr"] * math.sqrt(1000) / d.S["lr_mult"] - 1) < 0.02), None), 3)  # fmt: skip
        md.append(f"| {name} | {cell(ck, 'read', v, 1000)} | {cell(ck, 'read', v, 'full')} | {tl('read')} | {cell(ck, 'write', v, 1000)} | {cell(ck, 'write', v, 'full')} | {tl('write')} |")  # fmt: skip
    md.append("")
    return md


def lr_rows(d: Data) -> list[dict]:
    out = []
    for j in sorted(
        d.side_jobs(), key=lambda j: (d.order.get(j["checkpoint"], 99), j["mark"], -j["mult"])
    ):
        ref = d.used.get((j["checkpoint"], "write", j["mark"], j["k"], j["seed"]))
        out.append({"checkpoint": j["checkpoint"], "mark": j["mark"], "mult": j["mult"], "score": j["score"], "ref": ref["score"] if ref else None,
                    "diff": None if ref is None else j["score"] - ref["score"], "bpb": (j.get("bpb", {}).get("d_base_pct") or {}).get("v"),
                    "ref_bpb": ((ref or {}).get("bpb", {}).get("d_base_pct") or {}).get("v")})  # fmt: skip
    return out


def lr_alert(d: Data) -> str:
    import e26_text as X

    rows = [r for r in lr_rows(d) if r["diff"] is not None]
    if not rows:
        return X.LR_NONE
    what = lambda r: (
        f"{'visible reference' if r['mark'] == d.vis else 'token watermark'} at `{r['checkpoint']}`, {r['mult']:g} / sqrt(parameters): {r['score']:.1f} against {r['ref']:.1f} ({r['diff']:+.1f})"
    )
    big = [r for r in rows if abs(r["diff"]) > 10]
    if big:
        direction = X.LR_DIRECTION.format(
            n_lower=sum(r["diff"] < 0 for r in big), n_higher=sum(r["diff"] > 0 for r in big)
        )
        return X.LR_ALERT.format(
            n=len(big), n_all=len(rows), items="; ".join(what(r) for r in big), direction=direction
        )
    return X.LR_OK.format(n_all=len(rows), worst=what(max(rows, key=lambda r: abs(r["diff"]))))


def lr_section(d: Data) -> list[str]:
    k = d.plan["lr_side_run"]["k"]
    md = [(f"Writing at {k:,} trained parameters, first seed, at the three calibration checkpoints, with the learning rate lowered from the design's 3 / sqrt(parameters) to 1 / sqrt(parameters) and "
           "0.3 / sqrt(parameters). The main results use 3 / sqrt(parameters) only. The design note asks for a prominent warning if a lower rate changes the placement score by more than 10 points."), "",
          "| checkpoint | what is written | score at 3 / sqrt(parameters) | at 1 / sqrt(parameters) (difference) | at 0.3 / sqrt(parameters) (difference) | change in loss vs untrained (%) at 3, 1, 0.3 | more than 10 points? |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    rows = lr_rows(d)
    for ck in d.plan["lr_side_run"]["at"]:
        for m, name in ((d.mark, "token watermark"), (d.vis, "visible reference")):
            ref = d.used.get((ck, "write", m, k, 0))
            rs = {r["mult"]: r for r in rows if (r["checkpoint"], r["mark"]) == (ck, m)}
            c = lambda x, rs=rs: (
                f"{rs[x]['score']:.1f} ({fnum(rs[x]['diff'], 1, True)})" if x in rs else "."
            )
            b = ", ".join(
                [fnum(((ref or {}).get("bpb", {}).get("d_base_pct") or {}).get("v"), 2, True)]
                + [fnum(rs[x]["bpb"], 2, True) if x in rs else "." for x in (1.0, 0.3)]
            )
            flag = (
                "."
                if not rs or ref is None
                else "YES"
                if any(abs(r["diff"]) > 10 for r in rs.values() if r["diff"] is not None)
                else "no"
            )
            md.append(
                f"| `{ck}` | {name} | {fnum(ref['score']) if ref else '.'} | {c(1.0)} | {c(0.3)} | {b} | {flag} |"
            )
    md.append("")
    return md


def seed_section(d: Data) -> list[str]:
    md = [("Checkpoints with a second seed (the last of each stage). One seed sets the adapter's initial values, which of its numbers are trained and the order of the training passages. "
           "Parameters needed are read from each seed's own scores; the main tables and figures use the mean score of the two."), ""]  # fmt: skip
    diffs = []
    for obj, oname in OBJS:
        ks = d.ks(obj, d.mark, d.plan["seed_1_at"])
        md += [
            f"### {oname}",
            "",
            "| checkpoint | seed | " + " | ".join(fk(k) for k in ks) + " | parameters needed |",
            "|" + "---|" * (3 + len(ks)),
        ]
        for ck in d.plan["seed_1_at"]:
            sk = d.seed_khalf(ck, obj, d.mark)
            for seed in (0, 1):
                sc = [(job_at(d, ck, obj, k, seed) or {}).get("score") for k in ks]
                r = sk.get(seed)
                md.append(f"| `{ck}` | {seed + 1} | " + " | ".join(fnum(v) for v in sc) + f" | {d.fkh({**r, 'checkpoint': ck, 'objective': obj, 'mark': d.mark}, False) if r and r['status'] != 'none' else '.'} |")  # fmt: skip
            both = [
                (k, a["score"], b["score"])
                for k in ks
                if (a := job_at(d, ck, obj, k, 0)) and (b := job_at(d, ck, obj, k, 1))
            ]
            diffs += [(abs(a - b), obj, ck, k, a, b) for k, a, b in both]
            md.append(
                f"| `{ck}` | second minus first | "
                + " | ".join(fnum({k: b - a for k, a, b in both}.get(k), 1, True) for k in ks)
                + " | |"
            )
        md.append("")
    if diffs:
        for obj, oname in OBJS:
            ds = [x for x in diffs if x[1] == obj]
            if ds:
                w = max(ds)
                md.append(f"{oname}: largest difference between the two seeds {w[0]:.1f} points (`{w[2]}`, {fk(w[3])} trained parameters: {w[4]:.1f} and {w[5]:.1f}); "
                          f"median absolute difference {float(np.median([x[0] for x in ds])):.1f} points over {len(ds)} pairs of runs.")  # fmt: skip
                md.append("")
    else:
        md += ["No checkpoint has both seeds yet.", ""]
    return md


def cost_section() -> list[str]:
    try:
        C = json.loads((RES / "cost.json").read_text())
    except (OSError, ValueError):
        return ["`results/e26_icft_olmo/cost.json` is missing or being written.", ""]
    usd = lambda v: "n/a" if v is None else f"${v:,.2f}"
    md = [(f"From `results/e26_icft_olmo/cost.json` (billing read at {C.get('billed_read_at', 'n/a')}). Billed to the Modal app so far: **{usd(C.get('usd_billed'))}** of a cap of {usd(C.get('cap_usd'))} "
          f"(the billed figure is the authority and lags by some minutes). Estimate from the jobs' own seconds: {usd(C.get('usd_jobs'))} for {len(C.get('jobs', {}))} jobs, "
          f"{usd(C.get('usd_total'))} with container overhead ({C.get('containers', {}).get('returned', 'n/a')} containers returned, {usd(C.get('containers', {}).get('overhead_usd'))} overhead)."), "",
          "| part | jobs | GPU hours | USD (jobs' own seconds) |", "|---|---|---|---|"]  # fmt: skip
    for name, v in (C.get("by_run") or {}).items():
        md.append(f"| run `{name}` | {v['jobs']} | {v['seconds'] / 3600:.2f} | {v['usd']:.2f} |")
    for name, v in (C.get("by_gpu") or {}).items():
        md.append(f"| GPU type {name} | {v['jobs']} | {v['seconds'] / 3600:.2f} | {v['usd']:.2f} |")
    md += ["", f"How the estimate is made: {C.get('note', 'n/a')}", ""]
    return md


def missing_section(d: Data) -> list[str]:
    miss, n_exp = d.missing()
    md = [f"{n_exp - len(miss)} of {n_exp} planned runs have a result ({len(d.S['jobs'])} finished jobs in `stats.json`, calibration runs of the other candidates included; {len(d.errors)} could not be read)."]  # fmt: skip
    if d.errors:
        md += ["", "Jobs whose files could not be read:", ""] + [
            f"- `{j['job_id']}`: {j['error']}" for j in d.errors
        ]
    if not miss:
        return md + ["", "Nothing is missing.", ""]
    name = {d.mark: "token watermark", d.vis: "visible reference", "none": ""}
    by = collections.defaultdict(list)
    for ck, obj, mark, k, seed in miss:
        what = "untrained checkpoint" if obj == "base" else f"{obj} ({name.get(mark, mark)}" + (f", seed {seed + 1}" if seed == 1 else f", {seed}" if isinstance(seed, str) else "") + ")"  # fmt: skip
        if obj == "control":
            what = "control"
        by[ck].append((what, k))
    md += ["", "| checkpoint | missing runs | which |", "|---|---|---|"]
    for c in d.ck:
        if c["key"] in by:
            g = collections.defaultdict(list)
            for what, k in by[c["key"]]:
                g[what].append(k)
            md.append(f"| `{c['key']}` | {len(by[c['key']])} | " + "; ".join(what + ("" if what == "untrained checkpoint" else ": " + ", ".join(fk(k) for k in ks)) for what, ks in g.items()) + " |")  # fmt: skip
    md += [
        "",
        f"Readers' tally (`readers.json`): {'present' if d.readers is not None else 'not there yet'}.",
        "",
    ]
    return md


def all_runs(d: Data) -> list[str]:
    md = [("One row per finished run, whatever it shows (the calibration runs of the two candidates that were not chosen are in section 5 and in `stats.json`). "
           "Score [95% bootstrap interval over the 1,000 test passages]. Reading: also the share of passage pairs in which the watermarked version gets the higher Yes score. "
           "Writing and control: share of watermark places where the lone space (or the dagger) is the top prediction; other positions whose top prediction is a non-canonical start, in percent; "
           "mean probability of the watermark's token at its places (%); how often the token after it is the top prediction (%). \"in the tables\" = this run represents its cell "
           "(the design's learning rate; for the whole adapter, the run at 3e-4, as amendment 3 fixed it)."), "",
          "| checkpoint | objective | what | trained parameters | seed | learning rate | in the tables | score | pairs ranked right (%) | places written (%) | other positions non-canonical (%) | probability at places (%) | next token right (%) | loss vs untrained (%) | last training loss | validation loss |",
          "|" + "---|" * 16]  # fmt: skip
    name = {d.mark: "token watermark", d.vis: "visible reference"}
    for j in d.jobs:
        m = d.jmark(j)
        if j["objective"] == "base" or m not in name:
            continue
        r, w = j.get("read") or {}, j.get("write") or {}
        e = r.get("acc") or w.get("placement")
        v = lambda x, nd=1, w=w: fnum((w.get(x) or {}).get("v"), nd)
        md.append(f"| `{j['checkpoint']}` | {j['objective']} | {'no watermark (scored for the ' + name[m] + ')' if j['objective'] == 'control' else name[m]} | {fk(j['k'])} | {(j['seed'] or 0) + 1} | {j['lr']:.3g} | "
                  f"{'yes' if j.get('used') else 'no'} | {fci(e, 1)} | {fnum((r.get('pair') or {}).get('v'))} | {v('site_top1')} | {v('other_nc', 2)} | {v('site_p')} | {v('after_top1')} | "
                  f"{fci(j.get('bpb', {}).get('d_base_pct'), 2, True)} | {fnum(j.get('final_train_loss'), 4)} | {fnum(j.get('val_loss'), 4)} |")  # fmt: skip
    md.append("")
    return md


# ----------------------------------------------------------------------------- captions


def _budgets(ks, n_full: int) -> str:
    ks = [f"the whole adapter ({n_full:,})" if k == "full" else f"{k:,}" for k in ks]
    return ", ".join(ks[:-1]) + " and " + ks[-1] if len(ks) > 1 else ks[0]


def damage_rows(d: Data, obj: str, stage: str) -> list[dict]:
    """What figI3 draws: per checkpoint the first-seed adapter with the fewest trained parameters
    whose score reaches 75 (the whole adapter if none does), and for writing the nearest control."""
    out = []
    for ck in d.keys(stage):
        j = d.smallest_reaching(ck, obj)
        e = (j or {}).get("bpb", {}).get("d_base_pct")
        if not e:
            continue
        row = {"checkpoint": ck, "x": d.xpos(ck), "k": j["k"], "score": j["score"], "reached": j["score"] >= L.THRESH, **e,
               "provisional": not d.complete(ck, obj, d.mark, j["k"] if j["score"] >= L.THRESH else None)}  # fmt: skip
        c = d.nearest_control(ck, j["k"]) if obj == "write" else None
        ce = (c or {}).get("bpb", {}).get("d_base_pct")
        if ce:
            row |= {"control_k": c["k"], "control": ce}
        out.append(row)
    return out


def captions(d: Data, yscale: dict | None = None) -> None:
    """figures/blog/captions_i.md: prose from e26_text, every number from stats.json."""
    import e26_text as X

    from splittok import blogstyle as bs

    b = lambda ks: _budgets(ks, d.n_full)
    N = {"read_budgets": b(d.grid("read", d.mark)), "write_budgets": b(d.grid("write", d.mark)), "vread_budgets": b(d.grid("read", d.vis)),
         "vwrite_budgets": b(d.grid("write", d.vis)), "control_budgets": b(d.plan["k_control"]), "n_full": f"{d.n_full:,}"}  # fmt: skip
    for obj, _ in OBJS:
        us = [e["v"] for c in d.ck if (e := d.untrained(c["key"], obj))]
        N[f"base_{obj}_lo"], N[f"base_{obj}_hi"] = (
            (f"{min(us):.1f}", f"{max(us):.1f}") if us else ("n/a", "n/a")
        )
    # figI
    lines, vals, prov = [], [], []
    for obj, oname in OBJS:
        for stage, sname in STAGES:
            keys = d.keys(stage)
            rs = [(k, d.khalf(k, obj, d.mark)) for k in keys]
            rs = [(k, r) for k, r in rs if r]
            vs = [(k, r) for k in keys if (r := d.khalf(k, obj, d.vis))]
            prov += [f"`{k}` ({oname.lower()})" for k, r in rs if not d.final(r)]
            prov += [f"`{k}` ({oname.lower()}, visible reference)" for k, r in vs if not d.final(r)]
            prov += [
                f"`{k}` ({oname.lower()}: no result)" for k in keys if not d.khalf(k, obj, d.mark)
            ]
            if not rs:
                lines.append("- " + X.NUM_I_EMPTY.format(obj=oname, stage=LOW[sname]))
                continue
            f = lambda r: d.fkh(r, False)
            by = sorted(
                rs,
                key=lambda kr: (
                    d.bound(kr[1])[0],
                    {"below": -1, "interp": 0, "above": 1}[kr[1]["status"]],
                ),
            )
            lines.append("- " + X.NUM_I.format(obj=oname, stage=LOW[sname], first=f"{f(rs[0][1])} ({d.xshort(rs[0][0])})", last=f"{f(rs[-1][1])} ({d.xshort(rs[-1][0])})",
                                               lo=f(by[0][1]), hi=f(by[-1][1]), n_off=sum(r["status"] != "interp" for _, r in rs), n=len(rs),
                                               vfirst=f(vs[0][1]) if vs else "n/a", vlast=f(vs[-1][1]) if vs else "n/a",
                                               vn_off=sum(r["status"] != "interp" for _, r in vs), vn=len(vs)))  # fmt: skip
    vals = [
        "| stage | checkpoint | x | reading: token watermark | reading: visible reference | writing: token watermark | writing: visible reference |",
        "|---|---|---|---|---|---|---|",
    ]
    for stage, sname in STAGES:
        for ck in d.keys(stage):
            x = (
                f"{d.meta[ck]['x']:,.1f} billion tokens"
                if stage == "pretrain"
                else f"{d.xpos(ck):.0f}% ({d.xshort(ck)})"
            )
            vals.append(
                f"| {sname} | `{ck}` | {x} | "
                + " | ".join(
                    d.fkh(d.khalf(ck, o, m)) for o in ("read", "write") for m in (d.mark, d.vis)
                )
                + " |"
            )
    seeds = []
    for obj, oname in OBJS:
        for ck in d.plan["seed_1_at"]:
            sk = d.seed_khalf(ck, obj, d.mark)
            if sk:
                seeds.append(
                    f"`{ck}` {oname.lower()}: "
                    + " and ".join(
                        d.fkh({**r, "checkpoint": ck, "objective": obj, "mark": d.mark}, False)
                        for r in sk.values()
                        if r["status"] != "none"
                    )
                )
    N["numbers_i"] = "\n".join(lines) + (
        "\n- Single seeds (short pale ticks): " + "; ".join(seeds) + "." if seeds else ""
    )
    N["grid_note"] = "\n".join(
        f"- {r['objective']}, {LOW[r['stage']]}: {r['ratio_own']:.2f} with each read from its own budgets; {r['ratio_shared']:.2f} with both read from the budgets they share ({_budgets(r['budgets'], d.n_full)})."
        for r in shared_budgets(d)
        if r["ratio_own"] is not None and r["ratio_shared"] is not None and r["budgets"]
    )
    N["provisional_i"] = ("Not final yet (some budgets of these checkpoints have no result; their points can still move): " + ", ".join(prov) + "." if prov else "Every checkpoint drawn has all its budgets.")  # fmt: skip
    N["values_i"] = "\n".join(vals)
    # figI2
    lines = []
    for obj, oname in OBJS:
        for stage, sname in STAGES:
            keys = d.keys(stage)
            items = []
            for k in d.grid(obj, d.mark):
                sc = [v for ck in keys if (v := d.score(ck, obj, d.mark, k)) is not None]
                if sc:
                    items.append(f"{fk(k)}: {min(sc):.1f} to {max(sc):.1f}")
            n = sum(
                any(d.score(ck, obj, d.mark, k) is not None for k in d.grid(obj, d.mark))
                for ck in keys
            )
            lines.append("- " + (X.NUM_I2.format(obj=oname, stage=LOW[sname], n=n, items="; ".join(items)) if items else X.NUM_I_EMPTY.format(obj=oname, stage=LOW[sname])))  # fmt: skip
    N["numbers_i2"] = "\n".join(lines)
    N["provisional_i2"] = N["provisional_i"]
    # figI3
    lines = []
    vals = [
        "| objective | stage | checkpoint | adapter shown: trained parameters | its score | change in loss vs untrained (%) | control: trained parameters | control: change in loss (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    prov = []
    for obj, oname in OBJS:
        for stage, sname in STAGES:
            rows = damage_rows(d, obj, stage)
            prov += [f"`{r['checkpoint']}` ({oname.lower()})" for r in rows if r["provisional"]]
            for r in rows:
                vals.append(f"| {oname} | {sname} | `{r['checkpoint']}` | {fk(r['k'])}{'' if r['reached'] else ' (does not reach 75)'} | {r['score']:.1f} | {fci(r, 2, True)} | "
                            f"{fk(r['control_k']) if 'control' in r else '.'} | {fci(r.get('control'), 2, True)} |")  # fmt: skip
            if not rows:
                lines.append("- " + X.NUM_I_EMPTY.format(obj=oname, stage=LOW[sname]))
                continue
            v = [r["v"] for r in rows]
            cnt = collections.Counter(fk(r["k"]) for r in rows)
            ctl = ""
            cr = [r for r in rows if "control" in r]
            if cr:
                dv = [r["v"] - r["control"]["v"] for r in cr]
                ctl = X.NUM_I3_CONTROL.format(clo=f"{min(r['control']['v'] for r in cr):+.2f}%", chi=f"{max(r['control']['v'] for r in cr):+.2f}%", dlo=f"{min(dv):+.2f}", dhi=f"{max(dv):+.2f}")  # fmt: skip
            lines.append("- " + X.NUM_I3.format(obj=oname, stage=LOW[sname], budgets=", ".join(f"{k} ({n} checkpoint{'s' if n > 1 else ''})" for k, n in cnt.items()),
                                                lo=f"{min(v):+.2f}%", hi=f"{max(v):+.2f}%", med=f"{float(np.median(v)):+.2f}%", n_clean=sum(abs(x) <= CLEAN_PCT for x in v), n=len(v), control=ctl))  # fmt: skip
    N["numbers_i3"] = "\n".join(lines)
    N["provisional_i3"] = ("Not final yet (some budgets of these checkpoints have no result, so the adapter shown can still change): " + ", ".join(prov) + "." if prov else "Every checkpoint drawn has all its budgets.")  # fmt: skip
    N["values_i3"] = "\n".join(vals)
    info = yscale or {}
    N["yscale_note"] = X.YSCALE_SYMLOG if info.get("symlog") else X.YSCALE_LINEAR
    N["open_note"], N["legend_open"] = (
        (X.OPEN_SOME, X.LEGEND_OPEN) if info.get("open") else (X.OPEN_NONE, "")
    )
    for obj, _ in OBJS:
        lo, hi = info.get(f"{obj} y-axis") or (None, None)
        N[f"yrange_{obj}"] = "n/a" if lo is None else f"{lo:,.0f} to {hi:,.0f}"
    text = (
        X.CAPTION_HEAD.format(status=status_line(d)).lstrip()
        + X.CAPTION_I.format(**N)
        + X.CAPTION_I2.format(**N)
        + X.CAPTION_I3.format(**N)
    )
    (bs.OUT / "captions_i.md").write_text(text)
    print("wrote", bs.OUT / "captions_i.md")


# ----------------------------------------------------------------------------- the report


def numbers(d: Data) -> dict:
    """Names the lead's READING text may use in braces, all from stats.json: per stage and objective
    `{stage}_{obj}_rho`, `_p_two`, `_p_one`, `_verdict`, `_n_off`; per checkpoint (dashes as
    underscores) `{ckpt}_{obj}_khalf`, `{ckpt}_{obj}_k<budget>` (score) and `_loss_k<budget>`."""
    N = {"n_full": f"{d.n_full:,}", "status": status_line(d)}
    for stage, _ in STAGES:
        for obj, _ in OBJS:
            t, tag = trend(d, stage, obj), f"{stage}_{obj}"
            u = t["use"]
            ok = u is not None and u.get("rho") is not None
            N |= {f"{tag}_rho": f"{u['rho']:+.2f}" if ok else "n/a", f"{tag}_p_two": fmt_p(u["p_two"]) if ok else "n/a",
                  f"{tag}_p_one": fmt_p(t.get("p_one")), f"{tag}_verdict": t["verdict"], f"{tag}_n_off": str(t["n_off"]), f"{tag}_n": str(t["n"])}  # fmt: skip
    for c in d.ck:
        kk = c["key"].replace("-", "_")
        for obj, _ in OBJS:
            N[f"{kk}_{obj}_khalf"] = d.fkh(d.khalf(c["key"], obj, d.mark))
            N[f"{kk}_{obj}_vis_khalf"] = d.fkh(d.khalf(c["key"], obj, d.vis))
            for k in d.grid(obj, d.mark):
                N[f"{kk}_{obj}_k{k}"] = fnum(d.score(c["key"], obj, d.mark, k))
                N[f"{kk}_{obj}_loss_k{k}"] = fci(
                    ((job_at(d, c["key"], obj, k) or {}).get("bpb") or {}).get("d_base_pct"),
                    2,
                    True,
                )
    for obj, _ in OBJS:  # range of the parameters needed over all checkpoints
        for tag, mark in (("", d.mark), ("vis_", d.vis)):
            vs = [v["k_half"] for c in d.ck if (v := d.khalf(c["key"], obj, mark)) and v.get("status") == "interp"]
            N |= {f"{obj}_{tag}khalf_min": f"{min(vs):,.0f}", f"{obj}_{tag}khalf_max": f"{max(vs):,.0f}", f"{obj}_{tag}khalf_n": str(len(vs))}  # fmt: skip
    # the readers' tallies, pooled over checkpoints: rd_ = the adapters of the design's rule
    # (readers.json), rdw_ = the follow-up on the fully trained reading adapter (readers_whole.json)
    for tag, f in (("rd", "readers.json"), ("rdw", "readers_whole.json")):
        cells = json.loads((RES / f).read_text())["cells"] if (RES / f).exists() else []
        for obj in ("read", "write", "control"):
            cs = [c for c in cells if c["objective"] == obj]
            n = sum(c["n"] for c in cs)
            pool = lambda k, cs=cs, n=n: f"{sum(c[k] * c['n'] for c in cs) / n:.1f}" if n else "n/a"
            N |= {f"{tag}_{obj}_pairs": f"{n:,}" if n else "n/a", f"{tag}_{obj}_n_ck": str(len(cs)),
                  f"{tag}_{obj}_broken": pool("adapter_broken_pct"), f"{tag}_{obj}_untrained_broken": pool("untrained_broken_pct"),
                  f"{tag}_{obj}_worse": pool("adapter_worse_pct"), f"{tag}_{obj}_n_over60": str(sum(c["adapter_worse_pct"] > 60 for c in cs)),
                  f"{tag}_{obj}_worse_lo": f"{min((c['adapter_worse_pct'] for c in cs), default=0):.1f}",
                  f"{tag}_{obj}_worse_hi": f"{max((c['adapter_worse_pct'] for c in cs), default=0):.1f}"}  # fmt: skip
    return N


def whole_section(d: Data) -> list[str]:
    """Follow-up (design note, amendment 4): the readers' tally for the reading adapter with every
    parameter trained, from readers_whole.json."""
    f = RES / "readers_whole.json"
    if not f.exists():
        return []
    r = json.loads(f.read_text())
    md = ["### Follow-up, not in the design: the reading adapter with every parameter trained", "",
          (f"{r['n_read']:,} of {r['n_items']:,} pairs read ({r['n_unusable_rows']} unusable rows). Same procedure and same reader instructions as above; the adapter is the whole-adapter reading run "
           "(learning rate 3e-4, seed 0) at every checkpoint. Damaged = the reader found mechanical damage in the continuation (mangled or glued words, stray characters, loops)."), "",
          "| checkpoint | pairs | reading score | its change in loss (%) | adapter's text damaged (%) | untrained checkpoint's text damaged (%) | judged worse (% of pairs) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for c in sorted(r["cells"], key=lambda c: d.order.get(c["checkpoint"], 99)):
        j = job_at(d, c["checkpoint"], "read", "full") or {}
        dl = ((j.get("bpb") or {}).get("d_base_pct") or {}).get("v")
        md.append(f"| `{c['checkpoint']}` | {c['n']} | {fnum(c['score'])} | {dl:+.2f} | {c['adapter_broken_pct']:.1f} | {c['untrained_broken_pct']:.1f} | {c['adapter_worse_pct']:.1f} |"
                  if dl is not None else f"| `{c['checkpoint']}` | {c['n']} | {fnum(c['score'])} | . | {c['adapter_broken_pct']:.1f} | {c['untrained_broken_pct']:.1f} | {c['adapter_worse_pct']:.1f} |")  # fmt: skip
    return [*md, ""]


def report() -> None:
    import e26_text as X

    d = Data()
    N = numbers(d)
    try:
        reading = X.READING.format(**N).strip()
    except KeyError as e:
        raise SystemExit(
            f"READING in e26_text.py uses a name that numbers() does not have: {e}. Names: {', '.join(sorted(N))}"
        ) from e
    md = ["# E26: trained parameters needed to read and to write a token watermark, over the training of Olmo 3 7B", "", reading, "", status_line(d), "", lr_alert(d), "", X.INTRO.strip(), ""]  # fmt: skip
    md += ["## 1. Every checkpoint: score at every budget, and the parameters needed", "",
           ("One table per objective and stage. Columns with a number of trained parameters hold the score at that budget (mean of two seeds at the last checkpoint of each stage, one seed elsewhere; "
            "section 7 gives each seed). \".\" = not run or not in yet. The whole adapter's score is the run at a learning rate of 3e-4 (amendment 3; the three calibration checkpoints also have a run at 3e-3, shown in section 5); "
            "a cell would say so if it held another rate. The last column is log10(parameters needed for the token watermark) minus the same for the visible reference, "
            "given only where both lie inside the budgets tried."), ""]  # fmt: skip
    md += checkpoint_tables(d)
    md += [
        "## 2. Verdict table (the design note's rule, applied mechanically)",
        "",
        *verdict_section(d),
    ]
    md += ["## 3. Is the model broken? Loss on ordinary text", "", *damage_section(d)]
    md += whole_section(d)
    W = {k: getattr(X, k).format(**N).strip() for k in ("WRITEUP_HEADING", "WRITEUP_TEXT", "WRITEUP_SOURCE")}
    (RES / "writeup.json").write_text(json.dumps(W, indent=1))
    md += ["## 4. Counts on generated text", "", *gen_section(d)]
    md += ["## 5. Calibration: the three candidate watermarks", "", *calibration_section(d)]
    md += ["## 6. Learning-rate sensitivity", "", *lr_section(d)]
    md += ["## 7. Seed-to-seed spread", "", *seed_section(d)]
    md += ["## 8. Cost", "", *cost_section()]
    md += ["## 9. Every run", "", *all_runs(d)]
    md += ["## 10. What is missing", "", *missing_section(d)]
    md += ["## Bookkeeping", "",
           ("- Design and amendments: `notes/e26_design.md`. Scores: `experiments/e26_lib.py`, `experiments/e26_stats.py` -> `results/e26_icft_olmo/stats.json`. "
            "This file: `experiments/e26_report.py` (prose in `experiments/e26_text.py`). Figures: `experiments/e26_figure.py` -> `figures/blog/figI_watermark_budget.png`, "
            "`figI2_watermark_scores.png`, `figI3_watermark_damage.png`, captions in `figures/blog/captions_i.md`."),
           "- Checkpoints: `results/e26_icft_olmo/checkpoints.json`. Per-run records: `data/e26_runs/<job>/`. Adapters: `results/e26_icft_olmo/adapters.jsonl`."]  # fmt: skip
    text = "\n".join(md) + "\n"
    (RES / "SUMMARY.md").write_text(text)
    print("wrote", RES / "SUMMARY.md")


if __name__ == "__main__":
    report()
