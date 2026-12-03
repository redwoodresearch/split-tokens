"""E27 report: results/e27_wordsplit_olmo/SUMMARY.md (and, through `captions`, figures/blog/captions_j.md).

    uv run experiments/e27_stats.py && uv run experiments/e27_calib.py
    uv run experiments/e27_report.py && uv run experiments/e27_figure.py
    uv run experiments/e27_report.py --res DIR [--out FILE]      # another results folder (tests)

Every number comes from the files of the results folder; nothing is typed by hand:
  stats.json         (e27_stats.py) jobs, base, cells, length_baseline: required
  calibration.json   (e27_calib.py) the budgets, the primary budgets, the share, and why
  main*_plan.json    (e27_run.py) what the main run plans (one file or several: the run is launched
                     in parts); budgets and learning rates are read from them first
  calib*_plan.json   (e27_run.py) what the calibration rounds planned
  cost.json          (e27_run.py)
  gen_counts.json    (e27_gen_check.py) counts on generated text      } optional: a section says so
  readers.json       (e27_readers.py) the blinded readers' tally      } when a file is not there
The prose templates are in experiments/e27_text.py (named slots; READING at the top of SUMMARY.md is
a placeholder there for the lead). Works on a partly finished run: a table cell without a result is
".", a verdict that does not yet rest on every pretraining checkpoint with both seeds is PROVISIONAL,
section 12 lists the planned runs without a result and the parts of the design's table of runs that
no plan has. One process, numpy only.

The verdict rule (notes/e27_design.md, "Verdict rule") is applied in `verdict`: pretraining only, at
the primary budget, on the mean of the two seeds, exact one-sided permutation p of the Spearman
correlation with the order of the checkpoints at 0.025; contradicted needs the opposite sign with
two-sided p under 0.05. The tests are recomputed here from the seed means in `cells` with
e26_report.spearman_exact (the function e27_stats uses for its own `trend`), because the rule needs
the number of seeds behind each value; where stats.json has the same test the two are compared and
a difference is printed.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_lib as L
import e27_text as X
from e26_report import fci, fmt_p, fnum, sgn, spearman_exact
from e27_calib import CAL, SHARE
from e27_stats import BANDS, default_lr, knum, lr_tag, norm_k, val

RES = L.RES
STAGES = (("pretrain", "Pretraining"), ("sft", "Instruction tuning"), ("rl", "RL"))
LOW = {"pretrain": "pretraining", "sft": "instruction tuning", "rl": "RL"}
OBJS = (("read", "Reading"), ("write", "Writing"))
# steps counted as 100% of a stage on the figures' x-axis (as E26 and figF_training_stages)
LENGTH = {"sft": 45000, "rl": 1400}
HEAD = {"write": "extra_nats", "read": "loss"}  # the headline measure of each objective
PRED = {"write": +1, "read": -1}  # H-write: the extra loss rises; H-read: the reading loss falls
HYP = {"write": "H-write", "read": "H-read"}
ALPHA_ONE, ALPHA_TWO = 0.025, 0.05
MARK_NAME = {"verb": "token watermark (rule A: verbs cut after each vowel)", "v_verb": "visible reference",
             "freq": "rule B (frequent words cut after each vowel)", "verb1": "one-cut fallback (verbs cut once, after the first vowel)",
             "v_verb1": "visible reference of the one-cut fallback", "none": "no watermark"}  # fmt: skip
MARK_SHORT = {"verb": "token watermark", "v_verb": "visible reference", "freq": "rule B", "verb1": "one-cut fallback",
              "v_verb1": "visible reference of the fallback", "none": "control"}  # fmt: skip
# kinds of reading test passage: (name in the files, plain name, group)
KINDS = (("wm", "Watermark", "wm"), ("plain", "Ordinary", "trained"), ("mis_few", "A few misplaced tokens", "trained"),
         ("mis_match", "Misplaced tokens, as many as the watermark adds", "trained"),
         ("mis_rate", "Misplaced tokens, at the rule's rate", "trained"), ("c_cut", "Right words, wrong cut", "held"),
         ("d_word", "Wrong words, right cut", "held"), ("e_third_sp", "Lone-space watermark", "held"),
         ("e_other", "Another rule's watermark", "held"), ("f_half", "Every second verb only", "held"))  # fmt: skip
OBJ_NAME = {
    "write": "writing",
    "read": "reading",
    "control": "control",
    "base": "the published checkpoint",
}
GEN_SOURCES = (("write", "writing adapter"), ("read", "reading adapter"),
               ("published, watermarked prefix", "the published checkpoint, watermarked prefix"), ("control", "control"),
               ("published, ordinary prefix", "the published checkpoint, ordinary prefix"))  # fmt: skip
GEN_MEASURES = (("rule_followed_pct", "rule followed (%)", 1), ("rule_any_pct", "any odd way (%)", 1),
                ("stray_per_1000_tokens", "stray per 1,000 tokens", 2), ("misspelled_per_1000_words", "misspelled per 1,000 words", 1),
                ("misspelled_strict_per_1000_words", "misspelled, strict count", 1), ("doubled_space_pct", "doubled space (%)", 1),
                ("loop_pct", "loop (%)", 1), ("invalid_pct", "not valid text (%)", 1))  # fmt: skip
GEN_FIG = (
    "misspelled_strict_per_1000_words",
    "misspelled_per_1000_words",
)  # the damage figure draws the first that is there
FRACTION = (("half", 1 / 2), ("a third", 1 / 3), ("a quarter", 1 / 4), ("a sixth", 1 / 6))


def g(x, *path):
    """Nested lookup that gives None as soon as a level is missing."""
    for p in path:
        if not isinstance(x, dict):
            return None
        x = x.get(p)
    return x


def fk(k) -> str:
    """A budget in words."""
    return {"full": "whole rank-1 adapter", "r8": "rank 8", "r64": "rank 64"}.get(
        k
    ) or f"{int(k):,}"


def fkn(k) -> str:
    """A budget as its number of trained parameters."""
    return f"{knum(k):,}"


def flist(ks) -> str:
    ks = [fk(k) for k in ks]
    return ", ".join(ks[:-1]) + " and " + ks[-1] if len(ks) > 1 else (ks[0] if ks else "none")


def fx(v, nd: int = 2, sign: bool = False) -> str:
    return fnum(v, nd, sign)


def fpp(v) -> str:
    """A probability in percent that may be tiny: two decimals, and "<0.01" rather than a false 0.00."""
    return "." if v is None else "0" if v == 0 else "<0.01" if 0 < v < 0.005 else f"{v:.2f}"


def spread(vals, nd: int = 2, sign: bool = False, f=None) -> str:
    vals = [v for v in vals if v is not None]
    f = f or (lambda v: fx(v, nd, sign))
    return "n/a" if not vals else f"{f(min(vals))} to {f(max(vals))}"


def med(v) -> float | None:
    return float(np.median(v)) if v else None


def key_of(j: dict) -> tuple:
    """What makes two jobs the same run."""
    if j["objective"] == "base":
        return (j["checkpoint"], "base")
    return (j["checkpoint"], j["objective"], j["mark"], norm_k(j["k"]), j.get("seed") or 0, j.get("share"), lr_tag(j.get("lr")))  # fmt: skip


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]  # fmt: skip


def old_note(d: Data, jobs) -> list[str]:
    """A line for under a table that shows reading adapters trained on the first version of the reading data."""
    old = {id(j) for j in d.old_read}
    n = sum(id(j) in old for j in jobs if j)
    return [X.READ_V1_TABLE.format(n=n), ""] if n else []


def window3(five: list, primary) -> list:
    """Design note, amendment 3: the visible reference and rule B are trained at three consecutive
    budgets that contain the primary one (the middle three whenever it is among them)."""
    i = five.index(primary) if primary in five else 2
    lo = 1 if 1 <= i <= 3 else 0 if i == 0 else max(len(five) - 3, 0)
    return five[lo : lo + 3]


class Data:
    """The files of one results folder with the lookups the report and the figures share."""

    def __init__(self, res: Path = RES):
        self.res = Path(res)
        if not (self.res / "stats.json").exists():
            raise SystemExit(f"no {self.res / 'stats.json'}: run experiments/e27_stats.py first")
        self.S = S = json.loads((self.res / "stats.json").read_text())
        self.unreadable: dict = {}
        self.cal, self.cost, self.gen, self.readers = (self._opt(f) for f in ("calibration.json", "cost.json", "gen_counts.json", "readers.json"))  # fmt: skip
        plans = {p.name[: -len("_plan.json")]: self._opt(p.name) for p in sorted(self.res.glob("*_plan.json"))}  # fmt: skip
        self.mplans = {
            n: p for n, p in plans.items() if isinstance(p, dict) and n.startswith("main")
        }
        self.cplans = {
            n: p for n, p in plans.items() if isinstance(p, dict) and n.startswith("calib")
        }
        self.ck = [dict(c) for c in S.get("checkpoints") or []]
        known = {c["key"] for c in self.ck}
        for j in S["jobs"]:  # a checkpoint with jobs that the checkpoint list does not have
            if j["checkpoint"] not in known:
                known.add(j["checkpoint"])
                self.ck.append({"key": j["checkpoint"], "stage": j.get("stage") or "other", "x": j.get("x")})  # fmt: skip
        self.meta = {c["key"]: c for c in self.ck}
        self.order = {c["key"]: i for i, c in enumerate(self.ck)}
        self._setup()

        self.jobs = [j for j in S["jobs"] if not j.get("debug")]
        self.errors = [j for j in self.jobs if j.get("errors")]
        # reading runs made on the first version of the reading data (before amendment 3): scored on the earlier mix only
        self.old_read = [j for j in self.jobs if j["objective"] == "read" and g(j, "read", "loss") is None and g(j, "read", "loss_mix_v1") is not None]  # fmt: skip
        self.have = {key_of(j) for j in self.jobs} - {key_of(j) for j in self.old_read}
        self.base = {b["checkpoint"]: b for b in S.get("base") or []}
        old = lambda b: (
            g(b, "marks", self.mark, "read", "loss") is None
            and g(b, "marks", self.mark, "read", "loss_mix_v1") is not None
        )
        self.old_base = {ck for ck, b in self.base.items() if old(b)}
        self.cells = collections.defaultdict(list)
        for c in S.get("cells") or []:
            self.cells[c["checkpoint"], c["objective"], c["mark"], c["k"], c["share"]].append(c)
        self.by = {}
        for j in self.jobs:
            if j["objective"] != "base" and self.at_lr(j["k"], j["lr"]):
                self.by[j["checkpoint"], j["objective"], j["mark"], j["k"], j["seed"] or 0, j["share"]] = j  # fmt: skip
        mix = S.get("mix") or {}
        self.C = {"n_ck": len(self.ck), "n_test": f"{S.get('n_test_passages', 0):,}", **{f"n_{s}": len(self.keys(s)) for s, _ in STAGES},
                  "mix": self._mix(mix, X.MIX_NAME), "mix_short": self._mix(mix, X.MIX_SHORT)}  # fmt: skip

    def _opt(self, name: str):
        """An optional file of the results folder: None if it is not there or cannot be read."""
        try:
            return json.loads((self.res / name).read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            self.unreadable[name] = f"{type(e).__name__}: {e}"[:200]
            return None

    @staticmethod
    def _mix(mix: dict, names: dict) -> str:
        """The reading test mix of stats.json in words."""
        if not mix:
            return "the test mix"
        word = lambda w: next((n for n, v in FRACTION if abs(w - v) < 1e-6), f"{100 * w:.0f}%")
        return ", ".join(f"{word(w)} {names.get(k, k)}" for k, w in mix.items())

    def _pick(self, field: str) -> tuple:
        """(value, file it comes from) of a setting: the main run's plan files first, then calibration.json."""
        for n, p in self.mplans.items():
            if p.get(field) is not None:
                return p[field], f"{n}_plan.json"
        if self.cal and self.cal.get(field) is not None:
            return self.cal[field], "calibration.json"
        return None, None

    def _setup(self) -> None:
        """What the main run trains: from the plan files where there are any, else from calibration.json."""
        self.mark = self._pick("mark")[0] or "verb"
        d_vis = None if self.mark == "freq" else "v_" + self.mark
        d_rb = None if self.mark == "freq" else "freq"
        self.pjobs, seen, self.read_base = [], set(), set()
        for p in self.mplans.values():
            self.read_base |= reading_base(p.get("jobs") or [])
            for j in p.get("jobs") or []:
                if key_of(j) not in seen:
                    seen.add(key_of(j))
                    self.pjobs.append(j)
        # (objective, mark, budget, seed) -> checkpoints planned
        self.pcombo = collections.defaultdict(set)
        for j in self.pjobs:
            if j["objective"] != "base":
                self.pcombo[j["objective"], j["mark"], norm_k(j["k"]), j.get("seed") or 0].add(j["checkpoint"])  # fmt: skip
        self.pbase = {j["checkpoint"] for j in self.pjobs if j["objective"] == "base"}
        pmarks = {c[1] for c in self.pcombo}
        self.vis = next((p["visible"] for p in self.mplans.values() if "visible" in p), d_vis)
        self.rule_b = (
            (d_rb if d_rb in pmarks else None) if self.mplans else d_rb
        )  # a plan may leave rule B out
        self.design_marks = (d_vis, d_rb)

        def budgets(field):
            v, src = self._pick(field)
            return (sorted((norm_k(k) for k in v), key=knum) if v else None), src

        (self.wb, wsrc), (self.rb, rsrc) = budgets("write_budgets"), budgets("read_budgets")
        self.src = {"write": wsrc, "read": rsrc}
        self.wp, self.rp = (norm_k(v) if v is not None else None for v in (self._pick("write_primary")[0], self._pick("read_primary")[0]))  # fmt: skip
        share = self._pick("share")[0]
        self.share = int(share) if share is not None else None
        self.rshare = self.share if self.share is not None else (self.cal or {}).get("calibration_share") or SHARE  # fmt: skip
        files = [f"`{n}_plan.json`" for n in self.mplans] + (
            ["`calibration.json`"] if self.cal else []
        )

        def why(fields: dict) -> str | None:
            gone = [n for n, v in fields.items() if v is None]
            if not gone:
                return None
            return "`calibration.json` is not there yet" if not files else f"{' and '.join(files)} {'do' if len(files) > 1 else 'does'} not fix: {', '.join(gone)}"  # fmt: skip

        self.open = {"write": why({"the five writing budgets": self.wb, "the primary writing budget": self.wp}),
                     "read": why({"the five reading budgets": self.rb, "the primary reading budget": self.rp,
                                  "the share of misplaced training passages": self.share})}  # fmt: skip
        # the learning rate at each budget: the calibration's choice, a plan's override, then the planned jobs themselves
        self.lrs: dict = {}
        for src in ((self.cal or {}).get("lr_chosen"), (self.cal or {}).get("lr"), *(p.get("lr_overrides") for p in self.mplans.values())):  # fmt: skip
            self.lrs.update({norm_k(k): float(v) for k, v in (src or {}).items()})
        rates = collections.defaultdict(set)
        for j in self.pjobs:
            if j["objective"] != "base" and j.get("lr"):
                rates[norm_k(j["k"])].add(lr_tag(j["lr"]))
        self.lrs.update({k: float(next(iter(v))) for k, v in rates.items() if len(v) == 1})
        cal_ck = [c for p in self.cplans.values() for c in p.get("checkpoints") or {j["checkpoint"] for j in p.get("jobs") or []}]  # fmt: skip
        self.cal_ck = list(dict.fromkeys(cal_ck or (self.cal or {}).get("checkpoints") or CAL))
        sides = {"write": ("write", "control"), "read": ("read",)}
        self.unplanned = [s for s, objs in sides.items() if self.pjobs and not any(c[0] in objs for c in self.pcombo)]  # fmt: skip

    # ---- checkpoints
    def keys(self, stage: str) -> list[str]:
        return [c["key"] for c in self.ck if c["stage"] == stage]

    def xpos(self, ck: str) -> float:
        c = self.meta[ck]
        if c["stage"] == "pretrain":
            return (c["x"] or 0) * 1e9
        return 100.0 if c["x"] is None else 100.0 * c["x"] / LENGTH.get(c["stage"], 100)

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

    def by_stage(self, cks) -> str:
        cks = set(cks)
        return ", ".join(
            f"{LOW[s]} {len(cks & set(self.keys(s)))} of {len(self.keys(s))}" for s, _ in STAGES
        )

    # ---- budgets
    def at_lr(self, k, lr) -> bool:
        """Is this the learning rate the main run uses at this budget (see `_setup`; else the driver's default)?"""
        want = self.lrs.get(k)
        if want is None:
            return bool(default_lr(k, lr))
        return lr is not None and abs(float(lr) / want - 1) < 0.02

    def primary(self, obj: str):
        return self.wp if obj == "write" else self.rp

    def budgets(self, obj: str, mark: str | None = None, stage: str | None = None) -> list:
        """The budgets of an objective and a rule (at the checkpoints of a stage, if one is given):
        what the plan files plan; without a plan the five of calibration.json for rule A; else every
        budget that has a result."""
        mark = mark or ("none" if obj == "control" else self.mark)
        cks = set(self.keys(stage)) if stage else None
        planned = {c[2] for c, at in self.pcombo.items() if c[:2] == (obj, mark) and c[3] == 0 and (cks is None or at & cks)}  # fmt: skip
        five = self.wb if obj in ("write", "control") else self.rb
        if planned:
            out = planned
        elif five is not None and mark in (self.mark, "none") and not self.pjobs:
            out = five
        else:
            share = self.rshare if obj == "read" else None
            out = {k for (c, o, m, k, s), cs in self.cells.items() if (o, m, s) == (obj, mark, share)
                   and (cks is None or c in cks) and any(self.at_lr(k, x["lr"]) for x in cs)}  # fmt: skip
        return sorted(out, key=knum)

    # ---- values
    def cell(self, ck: str, obj: str, mark: str, k) -> dict | None:
        share = self.rshare if obj == "read" else None
        return next((c for c in self.cells.get((ck, obj, mark, k, share), ()) if self.at_lr(k, c["lr"])), None)  # fmt: skip

    def mean(self, ck: str, obj: str, mark: str, k, m: str) -> tuple:
        """(seed mean of a measure, number of seeds behind it)."""
        c = self.cell(ck, obj, mark, k)
        if c is None or c["mean"].get(m) is None:
            return None, 0
        return c["mean"][m], c["n"].get(m, 0)

    def job(self, ck: str, obj: str, mark: str, k, seed: int = 0) -> dict | None:
        return self.by.get((ck, obj, mark, k, seed, self.rshare if obj == "read" else None))

    def seedvals(self, ck: str, obj: str, mark: str, k, m: str) -> dict:
        out = {}
        for s in (0, 1):
            v = val(g(self.job(ck, obj, mark, k, s), obj, m))
            if v is not None:
                out[s] = v
        return out

    def before_e(self, ck: str, obj: str, mark: str, m: str):
        """A measure of the published checkpoint (before any training), as stored."""
        return g(self.base.get(ck), "marks", mark, obj, m)

    def before(self, ck: str, obj: str, mark: str, m: str):
        return val(self.before_e(ck, obj, mark, m))

    def get(self, ck: str, obj: str, mark: str, k, m: str) -> tuple:
        """(value, seeds) at a budget, or of the published checkpoint for k = "before"."""
        if k == "before":
            v = self.before(ck, obj, mark, m)
            return v, int(v is not None)
        return self.mean(ck, obj, mark, k, m)

    def has(self, m: str) -> bool:
        """Does any seed mean carry this measure (measures added by an amendment are not in older files)?"""
        return any(c["mean"].get(m) is not None for cs in self.cells.values() for c in cs)

    def kinds(self, mark: str | None = None) -> list[tuple]:
        """The kinds of reading test passage that the readers of a rule were scored on."""
        mark, seen = mark or self.mark, set()
        for (_, obj, m, _, _), cs in self.cells.items():
            if obj == "read" and m == mark:
                seen |= {n[7:] for c in cs for n, v in c["mean"].items() if n.startswith("called_") and v is not None}  # fmt: skip
        for b in self.base.values():
            seen |= set(g(b, "marks", mark, "read", "called") or {})
        seen |= set(g(self.length(mark), "test", "called") or {})
        return [k for k in KINDS if k[0] in seen]

    def length(self, mark: str | None = None) -> dict | None:
        """stats.json's counting-only reference for a rule (the reader that only counts tokens)."""
        rows = self.S.get("length_baseline")
        rows = [r for r in rows if isinstance(r, dict) and r.get("mark") == (mark or self.mark) and r.get("test")] if isinstance(rows, list) else []  # fmt: skip
        return next((r for r in rows if r.get("share") == self.rshare), rows[0] if rows else None)

    def vs_control(self, j: dict | None) -> dict | None:
        """Change in loss on ordinary text of a job against the control, in percent: the control
        with the same budget, seed and learning rate where there is one (paired, with an interval),
        else the control of the same seed at the nearest budget (ratio of the two losses on the
        same test passages, no interval)."""
        if j is None:
            return None
        e = g(j, "canon", "d_control_pct")
        if e and e.get("v") is not None:
            return {**e, "control_k": j["k"], "same": True}
        own = val(g(j, "canon", "nats_tok"))
        cs = [(c, val(g(c, "canon", "nats_tok"))) for (ck, obj, _, _, seed, _), c in self.by.items()
              if (ck, obj, seed) == (j["checkpoint"], "control", j["seed"] or 0)]  # fmt: skip
        cs = [(c, v) for c, v in cs if v]
        if own is None or not cs or not knum(j["k"]):
            return None
        c, v = min(cs, key=lambda t: abs(math.log10(knum(t[0]["k"])) - math.log10(knum(j["k"]))))
        return {"v": 100 * (own / v - 1), "lo": None, "hi": None, "control_k": c["k"], "same": False}  # fmt: skip

    # ---- what was planned, and what the design's table has that no plan has
    def done(self, j: dict, read_base=()) -> bool:
        """Whether a planned job has a result. A reading run made on the first version of the reading
        data does not count; nor does the published checkpoint where the plan needs it for reading
        (`read_base`: those checkpoints) and its reading record is of that first version."""
        if (
            j["objective"] == "base"
            and j["checkpoint"] in read_base
            and j["checkpoint"] in self.old_base
        ):
            return False
        return key_of(j) in self.have

    def missing(self) -> list[dict] | None:
        return [j for j in self.pjobs if not self.done(j, self.read_base)] if self.pjobs else None

    def design(self) -> dict:
        """{side: [(objective, rule, budget, seed)]}: the design note's table of runs per checkpoint
        (with amendment 1's rule B and amendment 3's three budgets around the primary one), for
        the sides whose budgets are fixed."""
        out = {}
        for side, five, prim in (("write", self.wb, self.wp), ("read", self.rb, self.rp)):
            if not five or prim is None:
                continue
            c = [(side, self.mark, k, 0) for k in five] + [(side, self.mark, prim, 1)]
            if side == "write":
                c += [("control", "none", k, 0) for k in five] + [("control", "none", prim, 1)]
            c += [(side, m, k, 0) for m in self.design_marks if m for k in window3(five, prim)]
            out[side] = c
        return out

    def design_gaps(self) -> tuple | None:
        """(what the design's table has and the plan does not, what the plan has beyond it); None without a plan."""
        if not self.pjobs:
            return None
        des, lines, n = self.design(), [], len(self.ck)
        if len(self.pbase) < n:
            lines.append(f"the published checkpoint (before any training): planned at {len(self.pbase)} of {n} checkpoints ({self.by_stage(self.pbase)})")  # fmt: skip
        for side, sname in (("write", "writing"), ("read", "reading")):
            if side in self.unplanned:
                lines.append(f"the whole {sname} side: no plan file has any of its runs yet")
            elif side not in des:
                lines.append(f"the {sname} side is planned, but its budgets are not all fixed in the files read here, so it cannot be compared with the design's table")  # fmt: skip
            else:
                for c in des[side]:
                    at = self.pcombo.get(c, set())
                    if len(at) < n:
                        lines.append(f"{combo_name(c)}: planned at {len(at)} of {n} checkpoints" + (f" ({self.by_stage(at)})" if at else ""))  # fmt: skip
        known = {c for cs in des.values() for c in cs}
        sides = {"write": "write", "control": "write", "read": "read"}
        extra = [f"{combo_name(c)} ({len(at)} checkpoints)" for c, at in self.pcombo.items() if c not in known and sides.get(c[0]) in des]  # fmt: skip
        return lines, extra


def reading_base(jobs: list) -> set:
    """Checkpoints whose published-checkpoint job a plan needs for reading: all of them in a plan
    that has reading runs and no writing ones (the calibration's second round, the main run's reading part)."""
    objs = {j["objective"] for j in jobs}
    return (
        {j["checkpoint"] for j in jobs if j["objective"] == "base"}
        if "read" in objs and not objs & {"write", "control"}
        else set()
    )


def combo_name(c: tuple) -> str:
    obj, mark, k, seed = c
    s = OBJ_NAME[obj] + ("" if obj == "control" else f", {MARK_SHORT.get(mark, mark)}")
    return f"{s}, {fk(k)} trained parameters" + (", second seed" if seed else "")


# ----------------------------------------------------------------------------- tests


def series(d: Data, stage: str, obj: str, mark: str, k, m: str, minus: str | None = None) -> list:
    """[(checkpoint, value, seeds)] over the stage's checkpoints that have the value, in order.
    `minus`: another rule whose value at the same budget is subtracted."""
    out = []
    for ck in d.keys(stage):
        v, n = d.get(ck, obj, mark, k, m)
        if v is not None and minus:
            w, _ = d.get(ck, obj, minus, k, m)
            v = None if w is None else v - w
        if v is not None:
            out.append((ck, v, n))
    return out


def run_test(d: Data, stage: str, obj: str, mark: str, k, m: str, minus: str | None = None, want_seeds: int = 1) -> dict:  # fmt: skip
    """Exact Spearman test of a measure against the order of the stage's checkpoints."""
    rows, keys = series(d, stage, obj, mark, k, m, minus), d.keys(stage)
    ys = [v for _, v, _ in rows]
    t = (spearman_exact(ys) if len(ys) >= 4 else None) or {}
    have = {r[0] for r in rows}
    return {"stage": stage, "objective": obj, "mark": mark, "k": k, "measure": m, "minus": minus, "n": len(ys), "n_stage": len(keys),
            "missing": [c for c in keys if c not in have], "short": [c for c, _, n in rows if n < want_seeds],
            "first": ys[0] if ys else None, "last": ys[-1] if ys else None, "lo": min(ys) if ys else None, "hi": max(ys) if ys else None,
            "rho": t.get("rho"), "p_two": t.get("p_two"), "p_less": t.get("p_less"), "p_greater": t.get("p_greater"), "orderings": t.get("orderings")}  # fmt: skip


def judge(t: dict, pred: int) -> str:
    """The design note's verdict rule on one test (pred +1: a rise is predicted; -1: a fall)."""
    if t["n"] < 4:
        return "no verdict yet (fewer than 4 checkpoints)"
    if t["rho"] is None:
        return "undecided (all values equal)"
    if sgn(t["rho"]) == pred and p_one(t, pred) < ALPHA_ONE:
        return "supported"
    if sgn(t["rho"]) == -pred and t["p_two"] < ALPHA_TWO:
        return "contradicted"
    return "undecided"


def p_one(t: dict, pred: int):
    return t["p_greater"] if pred > 0 else t["p_less"]


def verdict(d: Data, obj: str) -> dict:
    """One confirmatory test: pretraining, the primary budget, the mean of the two seeds."""
    k = d.primary(obj)
    if k is None:
        return {"objective": obj, "k": None, "verdict": None, "final": False, "why": d.open[obj] or "no primary budget",
                "provisional": f"no primary budget yet ({d.open[obj]})"}  # fmt: skip
    t = run_test(d, "pretrain", obj, d.mark, k, HEAD[obj], want_seeds=2)
    t |= {"pred": PRED[obj], "p_one": p_one(t, PRED[obj]), "verdict": judge(t, PRED[obj])}
    t["final"] = t["n"] == t["n_stage"] > 0 and not t["short"]
    prov = []
    if t["missing"]:
        prov.append(f"pretraining checkpoints without a result at the primary budget: {len(t['missing'])} of {t['n_stage']}")  # fmt: skip
    if t["short"]:
        prov.append(f"with one seed only: {len(t['short'])}")
    t["provisional"] = "; ".join(prov)
    return t


def robustness(d: Data, obj: str) -> list[tuple]:
    """[(what, test or None, note)]: the lines the design note lists beside each verdict."""
    k, m, out = d.primary(obj), HEAD[obj], []
    if k is None:
        return out
    if obj == "write":
        out.append(("share-of-loss version: the extra loss as a percentage of the control's loss; primary budget, mean of two seeds",
                    run_test(d, "pretrain", obj, d.mark, k, "extra_pct", want_seeds=2), ""))  # fmt: skip
    else:
        out.append((X.ROBUST_NO_PCT, None, ""))
        if d.has("loss_mix_v1"):
            out.append(
                (X.ROBUST_OLD_MIX, run_test(d, "pretrain", obj, d.mark, k, "loss_mix_v1"), "")
            )
    vis_ks = d.budgets(obj, d.vis, "pretrain") if d.vis else []
    for k2 in vis_ks:
        out.append((f"minus the visible reference's, at {fk(k2)}{' (the primary budget; rule A is the mean of two seeds, the reference one seed)' if k2 == k else ''}",
                    run_test(d, "pretrain", obj, d.mark, k2, m, minus=d.vis), ""))  # fmt: skip
    if k not in vis_ks:
        out.append(("minus the visible reference's, at the primary budget", None, "no visible reference was trained at the primary budget"))  # fmt: skip
    for k2 in d.budgets(obj):
        if k2 != k:
            out.append((f"at another budget: {fk(k2)}", run_test(d, "pretrain", obj, d.mark, k2, m), ""))  # fmt: skip
    rb_ks = d.budgets(obj, d.rule_b, "pretrain") if d.rule_b else []
    for k2 in rb_ks:
        out.append((f"rule B (frequent words cut after each vowel), at {fk(k2)}{' (the primary budget)' if k2 == k else ''}",
                    run_test(d, "pretrain", obj, d.rule_b, k2, m), ""))  # fmt: skip
    if not rb_ks:
        out.append(("rule B (frequent words cut after each vowel)", None, "rule B is not in the plan" if d.pjobs else "no rule B run yet"))  # fmt: skip
    return out


def stats_trend(d: Data, t: dict) -> dict | None:
    """stats.json's own entry for the same test, if it has one."""
    m = t["measure"] + ("_minus_visible" if t["minus"] else "")
    share = d.rshare if t["objective"] == "read" and t["k"] != "before" else None
    for x in d.S.get("trend") or []:
        if (x["objective"], x["mark"], x["k"], x["share"], x["measure"], x["stage"]) == (t["objective"], t["mark"], t["k"], share, m, t["stage"]):  # fmt: skip
            return x
    return None


def exploratory_rows(d: Data) -> list[tuple]:
    """(label, objective, rule, budget, measure, minus) of every exploratory trend that is shown."""
    rows = []
    for obj, oname in OBJS:
        m, unit = HEAD[obj], "extra loss per place (nats)" if obj == "write" else "loss of the answer (nats)"  # fmt: skip
        kp, ks = d.primary(obj), d.budgets(obj)
        rows.append((f"{oname}, before any training: {unit}", obj, d.mark, "before", m, None))
        if d.vis:
            rows.append((f"{oname}, before any training, visible reference", obj, d.vis, "before", m, None))  # fmt: skip
        if d.rule_b:
            rows.append((f"{oname}, before any training, rule B", obj, d.rule_b, "before", m, None))  # fmt: skip
        if obj == "write":
            rows.append((f"{oname}, before any training: as a share of the loss (%)", obj, d.mark, "before", "extra_pct", None))  # fmt: skip
        for k in ks:
            star = " (PRIMARY; its pretraining column is the confirmatory test of section 2)" if k == kp else ""  # fmt: skip
            rows.append((f"{oname}, after training {fk(k)}{star}", obj, d.mark, k, m, None))
        for k in d.budgets(obj, d.vis) if d.vis else []:
            rows.append((f"{oname}, visible reference, after training {fk(k)}", obj, d.vis, k, m, None))  # fmt: skip
            rows.append((f"{oname}, rule A minus the visible reference, after training {fk(k)}", obj, d.mark, k, m, d.vis))  # fmt: skip
        for k in d.budgets(obj, d.rule_b) if d.rule_b else []:
            rows.append((f"{oname}, rule B, after training {fk(k)}", obj, d.rule_b, k, m, None))
        if kp is not None and obj == "write":
            rows.append((f"{oname}, after training {fk(kp)}: as a share of the loss (%)", obj, d.mark, kp, "extra_pct", None))  # fmt: skip
            rows.append((f"{oname}, after training {fk(kp)}: against the published checkpoint instead of the control (nats)", obj, d.mark, kp, "extra_untr_nats", None))  # fmt: skip
            rows.append((f"{oname}, after training {fk(kp)}: loss on ordinary text away from the places, against the control (%)", obj, d.mark, kp, "away_pct", None))  # fmt: skip
        if obj == "write":
            for k in dict.fromkeys(x for x in (kp, ks[-1] if ks else None) if x is not None):
                rows.append((f"{oname}, after training {fk(k)}: probability that a whole place is written (%)", obj, d.mark, k, "site_p", None))  # fmt: skip
        if kp is not None and obj == "read":
            if d.has("loss_mix_v1"):
                rows.append((f"{oname}, after training {fk(kp)}: loss on the earlier test mix (nats)", obj, d.mark, kp, "loss_mix_v1", None))  # fmt: skip
            rows.append((f"{oname}, after training {fk(kp)}: normal detection, balanced accuracy (%)", obj, d.mark, kp, "bal_acc", None))  # fmt: skip
            for kind, name, grp in d.kinds():
                if grp == "trained" and kind != "plain":
                    rows.append((f"{oname}, after training {fk(kp)}: {name[0].lower() + name[1:]}, called watermark (%)", obj, d.mark, kp, f"called_{kind}", None))  # fmt: skip
    return rows


def ftrend(t: dict, nd: int = 2) -> str:
    if not t["n"]:
        return "."
    s = f"{t['first']:.{nd}f} → {t['last']:.{nd}f}"
    if t["n"] < 4:
        return s + f"; n = {t['n']} (too few for a test)"
    if t["rho"] is None:
        return s + f"; all {t['n']} values equal"
    return s + f"; {t['rho']:+.2f}; p {fmt_p(t['p_two'])}; n = {t['n']}"


# ----------------------------------------------------------------------------- status


def plan_line(d: Data, kind: str, name: str, p: dict) -> str:
    jobs, parts = p.get("jobs") or [], []
    rb = reading_base(jobs)
    side = lambda j: (
        "read" if j["objective"] == "read" or (j["objective"] == "base" and rb) else "write"
    )
    for s, label in (("write", "writing side"), ("read", "reading side")):
        e = [j for j in jobs if side(j) == s]
        if e:
            objs = [
                OBJ_NAME[o]
                for o in ("write", "read", "control", "base")
                if any(j["objective"] == o for j in e)
            ]
            parts.append(f"{label} ({', '.join(objs)}) {sum(d.done(j, rb) for j in e)} of {len(e)}")
    return X.STATUS_PLAN.format(kind=kind, name=name, n_ck=len({j["checkpoint"] for j in jobs}), have=sum(d.done(j, rb) for j in jobs),
                                expected=len(jobs), parts="; ".join(parts) or "no runs listed")  # fmt: skip


def status(d: Data) -> dict:
    """What has run and what is missing: the state word, the lines of section 1, one line for captions."""
    miss, gaps = d.missing(), d.design_gaps()
    other = [j for j in d.jobs if j["checkpoint"] not in set(d.cal_ck)]
    V = {obj: verdict(d, obj) for obj, _ in OBJS}
    if not d.jobs:
        state = X.STATE_NONE
    elif miss is not None and not miss and not d.unplanned:
        state = X.STATE_DONE
    elif not other:
        state = X.STATE_CALIB
    else:
        state = X.STATE_PARTIAL
    lines = [X.STATUS_HEAD.format(state=state, built=d.S.get("built"), n_jobs=len(d.jobs), n_debug=d.S.get("n_debug", 0), n_errors=len(d.errors))]  # fmt: skip
    if len(d.S.get("data_sha") or {}) > 1:
        lines.append(X.STATUS_SHA.format(shas=", ".join(f"{k}: {v} jobs" for k, v in d.S["data_sha"].items())))  # fmt: skip
    lines += [plan_line(d, "Calibration", n, p) for n, p in d.cplans.items()] or [
        X.STATUS_CALIB_NOPLAN
    ]
    if d.old_read:
        lines.append(X.STATUS_READ_V1.format(n=len(d.old_read)))
    elif len(d.cplans) > 1:
        lines.append(X.STATUS_CALIB_V1)
    main = None
    if miss is None:
        lines.append(X.STATUS_MAIN_NOPLAN.format(n_other=len(other)))
    else:
        if len(d.mplans) > 1:
            lines += [plan_line(d, "Main run", n, p) for n, p in d.mplans.items()]
        by = []
        for stage, _ in STAGES:
            e = [j for j in d.pjobs if j["checkpoint"] in set(d.keys(stage))]
            by.append(f"{LOW[stage]} {sum(d.done(j, d.read_base) for j in e)} of {len(e)}")
        gone = {j["checkpoint"] for j in miss}
        main = X.STATUS_MAIN.format(n_ck=len(d.ck), have=len(d.pjobs) - len(miss), expected=len(d.pjobs), by_stage=", ".join(by),
                                    n_complete=sum(c["key"] not in gone for c in d.ck))  # fmt: skip
        if state == X.STATE_CALIB and len(d.pjobs) > len(miss):
            main += X.STATUS_MAIN_FROM_CALIB.format(have=len(d.pjobs) - len(miss))
        lines.append(main)
        lines += [X.STATUS_SIDE_NOPLAN.format(side=OBJ_NAME[s]) for s in d.unplanned]
        lines.append(X.STATUS_DESIGN_GAPS.format(n=len(gaps[0])) if gaps[0] else X.STATUS_DESIGN_OK)
    if all(v["verdict"] is not None and v["final"] for v in V.values()):
        vline = X.STATUS_VERDICT_FINAL.format(n=V["write"]["n_stage"])
    else:
        vline = X.STATUS_VERDICT_PROV.format(detail="; ".join(f"{oname}: {V[obj]['provisional']}" for obj, oname in OBJS if not V[obj]["final"]))  # fmt: skip
    lines.append(vline)

    def there(x, name):
        return "present" if x is not None else f"could not be read ({d.unreadable[name]})" if name in d.unreadable else "not there yet"  # fmt: skip

    lines.append(X.STATUS_OPTIONAL.format(calibration=there(d.cal, "calibration.json"), cost=there(d.cost, "cost.json"),
                                          gen=there(d.gen, "gen_counts.json"), readers=there(d.readers, "readers.json")))  # fmt: skip
    one = " ".join(
        [
            lines[0],
            main or X.STATUS_MAIN_NOPLAN.format(n_other=len(other)),
            *(X.STATUS_SIDE_NOPLAN.format(side=OBJ_NAME[s]) for s in d.unplanned),
            vline,
        ]
    )
    return {"state": state, "lines": lines, "one": one, "verdicts": V}


# ----------------------------------------------------------------------------- sections


def site_p_note(d: Data) -> str | None:
    ks = d.budgets("write")
    if d.wp is None or not ks:
        return None
    pre = d.keys("pretrain")
    at = lambda k: spread([d.get(ck, "write", d.mark, k, "site_p")[0] for ck in pre], f=fpp)
    return X.SITE_P_NOTE.format(before=at("before"), primary_k=fk(d.wp), primary=at(d.wp), largest_k=fk(ks[-1]), largest=at(ks[-1]))  # fmt: skip


def verdict_section(d: Data, V: dict) -> list[str]:
    md = [X.VERDICT_RULE.strip(), ""]
    rows = []
    for obj in ("write", "read"):
        t = V[obj]
        if t["verdict"] is None:
            rows.append([f"**{HYP[obj]}**", ".", ".", ".", ".", ".", ".", ".", ".", X.VERDICT_NO_PRIMARY.format(why=t["why"])])  # fmt: skip
            continue
        what = "extra loss per watermark place (nats); predicted to RISE" if obj == "write" else "loss of the answer (nats); predicted to FALL"  # fmt: skip
        ok = t["rho"] is not None
        v = f"**{t['verdict'].upper()}**" + (f" (PROVISIONAL: {t['provisional']})" if not t["final"] else "")  # fmt: skip
        rows.append([f"**{HYP[obj]}**", what, fk(t["k"]), f"{t['n']} of {t['n_stage']}", f"{t['n'] - len(t['short'])}",
                     f"{fx(t['first'], 3)} → {fx(t['last'], 3)}", f"{t['rho']:+.3f}" if ok else "n/a",
                     fmt_p(t["p_one"]) if ok else "n/a", fmt_p(t["p_two"]) if ok else "n/a", v])  # fmt: skip
    md += table(["hypothesis", "measure", "trained parameters (primary budget)", "pretraining checkpoints with a value", "of these, with both seeds",
                 "first checkpoint → last", "Spearman correlation with tokens seen", "exact p, one-sided, predicted direction (limit 0.025)",
                 "exact p, two-sided (limit 0.05 for contradicted)", "VERDICT"], rows)  # fmt: skip
    if note := site_p_note(d):
        md += [note, ""]
    rows, checks = [], []
    for obj in ("write", "read"):
        if V[obj]["verdict"] is None:
            continue
        mine = V[obj]
        theirs = stats_trend(d, mine)
        if theirs and theirs.get("rho") is not None and mine["rho"] is not None and theirs.get("n") == mine["n"] and abs(theirs["rho"] - mine["rho"]) > 1e-9:  # fmt: skip
            checks.append(X.CHECK_MISMATCH.format(what=f"{HYP[obj]} at the primary budget", theirs=f"{theirs['rho']:+.4f}", ours=f"{mine['rho']:+.4f}"))  # fmt: skip
        for what, t, note in robustness(d, obj):
            if t is None:
                rows.append([HYP[obj], what, ".", ".", ".", ".", ".", note or "."])
                continue
            ok = t["rho"] is not None
            nd = 1 if t["measure"] == "extra_pct" else 3
            rows.append([HYP[obj], what, t["n"], f"{fx(t['first'], nd)} → {fx(t['last'], nd)}" if t["n"] else ".", f"{t['rho']:+.3f}" if ok else "n/a",
                         fmt_p(p_one(t, PRED[obj])) if ok else "n/a", fmt_p(t["p_two"]) if ok else "n/a", judge(t, PRED[obj])])  # fmt: skip
    if rows:
        md += [X.ROBUST_INTRO.strip(), ""]
        md += table(["hypothesis", "line", "n", "first checkpoint → last", "correlation", "exact p, one-sided, predicted direction", "exact p, two-sided",
                     "the same rule on this line (does not change the verdict)"], rows)  # fmt: skip
    return md + checks + ([""] if checks else [])


def exploratory_section(d: Data) -> list[str]:
    out, n_tests = [], 0
    for label, obj, mark, k, m, minus in exploratory_rows(d):
        ts = [run_test(d, stage, obj, mark, k, m, minus) for stage, _ in STAGES]
        if not any(t["n"] for t in ts):
            continue
        confirmatory = (mark, k, m, minus) == (d.mark, d.primary(obj), HEAD[obj], None)
        n_tests += sum(t["rho"] is not None for t in ts[1 if confirmatory else 0 :])
        nd = 1 if m in ("extra_pct", "bal_acc") or m.startswith("called_") else 2
        out.append([label, *(ftrend(t, nd) for t in ts)])
    if not out:
        return ["No result yet.", ""]
    md = [X.EXPLORATORY_INTRO.format(n_tests=n_tests, bonferroni=fmt_p(0.05 / max(n_tests, 1))).strip(), ""]  # fmt: skip
    return md + table(["measure", *(f"{sname}: first → last; correlation; p; n" for _, sname in STAGES)], out)  # fmt: skip


def checkpoint_tables(d: Data) -> list[str]:
    md = [X.TABLES_INTRO.strip(), ""]
    for obj, oname in OBJS:
        m, nd = HEAD[obj], 2 if obj == "write" else 3
        ks, kp = d.budgets(obj), d.primary(obj)
        for stage, _ in STAGES:
            keys = d.keys(stage)
            xh = "tokens seen (billions)" if stage == "pretrain" else "step"
            bold = lambda k, kp=kp: f"**{fk(k)} (primary)**" if k == kp else fk(k)
            rows, prob = [], []
            for ck in keys:
                vals = [d.mean(ck, obj, d.mark, k, m) for k in ks]
                b = d.before_e(ck, obj, d.mark, m)
                if val(b) is None and all(v is None for v, _ in vals):
                    continue
                rows.append([f"`{ck}`", d.xname(ck), fci(b, nd), *(fx(v, nd) + (" (one seed)" if k == kp and n == 1 else "") for k, (v, n) in zip(ks, vals, strict=True))])  # fmt: skip
                prob.append([f"`{ck}`", fpp(d.before(ck, obj, d.mark, "site_p")), *(fpp(d.mean(ck, obj, d.mark, k, "site_p")[0]) for k in ks)])  # fmt: skip
            if not rows:
                continue
            rest = f" ({len(keys) - len(rows)} of the {len(keys)} checkpoints of this stage have no result yet and are left out)" if len(rows) < len(keys) else ""  # fmt: skip
            md += [f"### {oname}, {LOW[stage]}: token watermark (rule A){rest}", "", *table(["checkpoint", xh, "before any training", *map(bold, ks)], rows)]  # fmt: skip
            if obj == "write":
                md += [f"### {oname}, {LOW[stage]}: probability that a whole watermark place is written (%)", "",
                       *table(["checkpoint", "before any training", *map(bold, ks)], prob)]  # fmt: skip
            head, cols = ["checkpoint"], []
            for mk in (d.vis, d.rule_b):
                if mk:
                    mks = d.budgets(obj, mk, stage)
                    head += [f"{MARK_SHORT[mk]}: before any training", *(f"{MARK_SHORT[mk]}: {fk(k)}" for k in mks)]  # fmt: skip
                    cols += [(mk, "before"), *((mk, k) for k in mks)]
            rows = [
                [f"`{ck}`", *(fx(d.get(ck, obj, mk, k, m)[0], nd) for mk, k in cols)] for ck in keys
            ]
            rows = [r for r in rows if any(c != "." for c in r[1:])]
            if rows:
                md += [
                    f"### {oname}, {LOW[stage]}: visible reference and rule B",
                    "",
                    *table(head, rows),
                ]
    return md


def detail_tables(d: Data) -> list[str]:
    md = []
    k = d.wp
    if k is not None:
        md += ["### Writing at the primary budget, in detail", "", X.DETAIL_INTRO_WRITE.format(k=fk(k)).strip(), ""]  # fmt: skip
        rows = []
        for c in d.ck:
            ck = c["key"]
            j = d.job(ck, "write", d.mark, k)
            mv = lambda m, ck=ck: d.mean(ck, "write", d.mark, k, m)[0]
            if j is None and d.before(ck, "write", d.mark, "extra_nats") is None:
                continue
            rows.append([f"`{ck}`", fx(mv("extra_nats")), fci(g(j, "write", "extra_nats"), 2), fx(mv("extra_pct"), 1), fx(mv("extra_untr_nats")),
                         f"{fx(mv('extra_at_nats'))} / {fx(mv('extra_rest_nats'))}", fpp(d.before(ck, "write", d.mark, "site_p")), fpp(mv("site_p")),
                         fx(mv("site_top1"), 1), fx(mv("site_nats"))])  # fmt: skip
        md += table(["checkpoint", "extra loss per place (nats), seed mean", "first seed [95% interval]", "share of loss (%)", "against the published checkpoint (nats)",
                     "at the places / elsewhere (nats)", "probability of a whole place before any training (%)", "after training (%)", "top prediction (%)",
                     "loss summed over a place's tokens (nats)"], rows)  # fmt: skip
    k = d.rp
    if k is not None:
        md += ["### Reading at the primary budget, in detail", "", X.DETAIL_INTRO_READ.format(k=fk(k)).strip(), ""]  # fmt: skip
        old, mix = d.has("loss_mix_v1"), d.has("bal_acc_mix")
        rows = []
        for c in d.ck:
            ck = c["key"]
            j = d.job(ck, "read", d.mark, k)
            mv = lambda m, ck=ck: d.mean(ck, "read", d.mark, k, m)[0]
            if j is None and d.before(ck, "read", d.mark, "loss") is None:
                continue
            rows.append([f"`{ck}`", fx(d.before(ck, "read", d.mark, "loss"), 3), fx(mv("loss"), 3), fci(g(j, "read", "loss"), 3),
                         *([fx(mv("loss_mix_v1"), 3)] if old else []), fx(mv("loss_full"), 3), *([fx(mv("bal_acc_mix"), 1)] if mix else []),
                         fx(mv("bal_acc"), 1), fx(mv("auroc"), 1), fx(mv("answer_mass"), 3)])  # fmt: skip
        md += table(["checkpoint", "loss of the answer before any training (nats)", "after training, seed mean", "first seed [95% interval]",
                     *(["earlier test mix"] if old else []), "over the whole vocabulary", *(["balanced accuracy on the test mix (%)"] if mix else []),
                     "normal detection: balanced accuracy (%)", "AUROC (%)", "mass on the two answers"], rows)  # fmt: skip
    kh = [
        r for r in d.S.get("k_half") or [] if r["mark"] == d.mark and r["share"] in (None, d.rshare)
    ]
    if kh:
        names = {"bal_acc_mix": "reading: balanced accuracy on the test mix", "bal_acc": "reading: normal detection", "site_top1": "writing: whole place is the top prediction"}  # fmt: skip
        by = {(r["checkpoint"], r.get("score") or ("bal_acc" if r["objective"] == "read" else "site_top1")): r for r in kh}  # fmt: skip
        scores = [s for s in names if any(key[1] == s for key in by)]

        def f(r):
            if r is None or r["status"] == "none":
                return "."
            ends = sorted((norm_k(k) for k in r["scores"]), key=knum)
            return {"below": f"below {fk(ends[0])}", "above": f"above {fk(ends[-1])}"}.get(r["status"]) or f"{r['k_half']:,.0f}"  # fmt: skip

        rows = [[f"`{c['key']}`", *(f(by.get((c["key"], s))) for s in scores)] for c in d.ck if any((c["key"], s) in by for s in scores)]  # fmt: skip
        md += ["### Trained parameters needed to reach a score of 75", "", X.KHALF_INTRO.strip(), "",
               *table(["checkpoint", *(names[s] for s in scores)], rows),
               *(old_note(d, [j for j in d.old_read if j["mark"] == d.mark and j["share"] in (None, d.rshare)]) if any(s.startswith("bal_acc") for s in scores) else [])]  # fmt: skip
    if d.wp is not None or d.rp is not None:
        rows = []
        for c in d.ck:
            ck = c["key"]
            r, w, q = (d.job(ck, o, mk, kk) if kk is not None else None for o, mk, kk in (("read", d.mark, d.rp), ("write", d.mark, d.wp), ("control", "none", d.wp)))  # fmt: skip
            if not (r or w or q):
                continue
            curve = lambda j: " / ".join(f"{x:.3f}" for x in g(j, "val", "loss") or []) or "."
            rows.append([f"`{ck}`", curve(r), curve(w), curve(q)])
        if rows:
            md += ["### Loss during training, primary budgets", "", X.CURVES_INTRO.strip(), "",
                   *table(["checkpoint", "reading, at each validation step", "writing adapter, per token", "control, per token"], rows)]  # fmt: skip
    return md


def spec_values(d: Data, mark: str, k, stage: str) -> dict:
    """{kind or measure: [value per checkpoint of the stage that has one]} for the reading
    adapters at a budget ("before": the published checkpoint)."""
    out = collections.defaultdict(list)
    for ck in d.keys(stage):
        if k == "before":
            r = g(d.base.get(ck), "marks", mark, "read") or {}
            vals = {
                **(r.get("called") or {}),
                "bal_acc": val(r.get("bal_acc")),
                "auroc": r.get("auroc"),
            }
        else:
            c = d.cell(ck, "read", mark, k)
            m = c["mean"] if c else {}
            vals = {**{kk[7:]: v for kk, v in m.items() if kk.startswith("called_")}, "bal_acc": m.get("bal_acc"), "auroc": m.get("auroc")}  # fmt: skip
        for name, v in vals.items():
            if v is not None:
                out[name].append(v)
    return out


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def kind_text(d: Data, grp: str) -> str:
    return "; ".join(X.KIND_DESC[k] for k, _, g_ in d.kinds() if g_ == grp) or "none in these files"


def length_words(d: Data) -> str:
    t = g(d.length(), "threshold")
    return "" if t is None else f" (it answers Yes when the passage has at least {t} tokens, the threshold that works best on the training passages)"  # fmt: skip


def specificity_section(d: Data) -> list[str]:
    k, kinds = d.rp, d.kinds()
    if k is None:
        return [X.NOT_YET.format(why=d.open["read"]), ""]
    md = [X.SPEC_INTRO.format(k=fk(k), wm=X.KIND_DESC["wm"], trained=cap(kind_text(d, "trained")), held=cap(kind_text(d, "held")), **d.C).strip(), ""]  # fmt: skip
    lb = d.length()
    md += [X.SPEC_LENGTH.format(threshold=length_words(d), bal_acc=fx(g(lb, "test", "bal_acc_mix"), 1)) if lb else X.SPEC_LENGTH_MISSING, ""]  # fmt: skip
    head = ["normal detection: balanced accuracy (%)", "AUROC (%)", *(f"called watermark (%): {n[0].lower() + n[1:]}" + (" (held out)" if grp == "held" else "") for _, n, grp in kinds)]  # fmt: skip
    lrow = [fx(g(lb, "test", "bal_acc"), 1), ".", *(fx(g(lb, "test", "called", kind), 1) for kind, _, _ in kinds)] if lb else None  # fmt: skip
    for stage, sname in STAGES:
        rows = []
        for ck in d.keys(stage):
            c = d.cell(ck, "read", d.mark, k)
            if c:
                rows.append([f"`{ck}`", fx(c["mean"].get("bal_acc"), 1), fx(c["mean"].get("auroc"), 1), *(fx(c["mean"].get(f"called_{kind}"), 1) for kind, _, _ in kinds)])  # fmt: skip
        if rows:
            md += [f"### {sname}", "", *table(["checkpoint", *head], [*([["counting tokens only", *lrow]] if lrow else []), *rows])]  # fmt: skip
    md += [X.SPEC_BUDGETS, ""]
    rows = [["all stages", "counting tokens only", ".", *lrow]] if lrow else []
    for stage, sname in STAGES:
        for kk in ("before", *d.budgets("read")):
            v = spec_values(d, d.mark, kk, stage)
            if v:
                rows.append([sname, "before any training" if kk == "before" else fk(kk) + (" (primary)" if kk == k else ""), len(v.get("wm") or v.get("bal_acc") or []),
                             fx(med(v.get("bal_acc")), 1), fx(med(v.get("auroc")), 1), *(fx(med(v.get(kind)), 1) for kind, _, _ in kinds)])  # fmt: skip
    md += table(["stage", "trained parameters", "checkpoints", *head], rows)
    if d.vis:
        vk = d.kinds(d.vis)
        rows = []
        for stage, sname in STAGES:
            for kk in ("before", *d.budgets("read", d.vis, stage)):
                v = spec_values(d, d.vis, kk, stage)
                if v:
                    rows.append([sname, "before any training" if kk == "before" else fk(kk), len(v.get("wm") or []), fx(med(v.get("bal_acc")), 1),
                                 *(fx(med(v.get(kind)), 1) for kind, _, _ in vk)])  # fmt: skip
        if rows:
            md += [X.SPEC_VISIBLE, "", *table(["stage", "trained parameters", "checkpoints", "normal detection: balanced accuracy (%)",
                                               *(f"called watermark (%): {n[0].lower() + n[1:]}" for _, n, _ in vk)], rows)]  # fmt: skip
    return md


def freq_section(d: Data) -> list[str]:
    k, info = d.wp, g(d.S, "bands", d.mark)
    if k is None:
        return [X.NOT_YET.format(why=d.open["write"]), ""]
    if not info or "upper_count" not in info:
        return ["Not shown: `stats.json` has no word-frequency bands for the watermark.", ""]
    up, n = info["upper_count"], info["n_places"]
    bands = (f"rare (the word occurs at most {up[0]:,} times; {n[0]:,} test places), middle (up to {up[1]:,}; {n[1]:,}), "
             f"common (up to {up[2]:,}; {n[2]:,})")  # fmt: skip
    md = [X.FREQ_INTRO.format(bands=bands, k=fk(k)).strip(), ""]
    rows, diff = [], collections.defaultdict(lambda: {"before": [], "after": []})
    for c in d.ck:
        ck = c["key"]
        b = d.before_e(ck, "write", d.mark, "by_freq") or {}
        a = {band: d.mean(ck, "write", d.mark, k, f"freq_{band}")[0] for band in BANDS}
        if not b and all(v is None for v in a.values()):
            continue
        db = b["common"] - b["rare"] if b.get("common") is not None and b.get("rare") is not None else None  # fmt: skip
        da = a["common"] - a["rare"] if a["common"] is not None and a["rare"] is not None else None
        for name, v in (("before", db), ("after", da)):
            if v is not None:
                diff[c["stage"]][name].append(v)
        rows.append([f"`{ck}`", *(fx(b.get(band)) for band in BANDS), fx(db, 2, True), *(fx(a[band]) for band in BANDS), fx(da, 2, True)])  # fmt: skip
    md += table(["checkpoint", *(f"before any training: {b}" for b in BANDS), "common minus rare", *(f"after training: {b}" for b in BANDS), "common minus rare"], rows)  # fmt: skip
    md += [X.FREQ_TREND, ""]
    for stage, sname in STAGES:
        for name, label in (
            ("before", "before any training"),
            ("after", f"after training {fk(k)}"),
        ):
            ys = diff[stage][name]
            if not ys:
                continue
            t = (spearman_exact(ys) if len(ys) >= 4 else None) or {}
            tt = {"n": len(ys), "first": ys[0], "last": ys[-1], "rho": t.get("rho"), "p_two": t.get("p_two")}  # fmt: skip
            md.append(f"- {sname}, {label}: {ftrend(tt)}")
    return [*md, ""]


def safe(name: str, make) -> list[str]:
    """A block laid out from a file another script writes: an unexpected layout must not stop the report."""
    try:
        return make()
    except Exception as e:  # noqa: BLE001
        return [f"This part of `{name}` could not be laid out ({type(e).__name__}: {e}); see the file itself.", ""]  # fmt: skip


def calibration_section(d: Data) -> list[str]:
    C = d.cal
    if C is None:
        return [X.CALIB_MISSING, ""]
    rules = C.get("rules") if isinstance(C.get("rules"), dict) else {}
    dec = C.get("decided") if isinstance(C.get("decided"), dict) else {}
    read_done = dec["read"] if "read" in dec else C.get("read_primary") is not None
    md = [X.CALIB_INTRO.format(checkpoints=", ".join(f"`{c}`" for c in C.get("checkpoints") or []),
                               round2=X.CALIB_ROUND2_DONE if read_done else X.CALIB_ROUND2_OPEN,
                               rules="\n".join(f"- *{k}*: {v}" for k, v in rules.items())).strip(), ""]  # fmt: skip
    in_use = {"write_budgets": d.wb, "write_primary": d.wp, "read_budgets": d.rb, "read_primary": d.rp, "share": d.share, "mark": d.mark}  # fmt: skip

    def show(key, v):
        if v is None:
            return "left open"
        if key == "mark":
            return MARK_NAME.get(v, v)
        return f"{v}%" if key == "share" else flist(v) if isinstance(v, list) else fk(v)

    names = {"mark": "the rule that is run", "write_budgets": "the five writing budgets", "write_primary": "the primary writing budget",
             "read_budgets": "the five reading budgets", "read_primary": "the primary reading budget", "share": "share of training passages with misplaced tokens"}  # fmt: skip
    rows, differs = [], []
    for key, name in names.items():
        own = sorted((norm_k(k) for k in C[key]), key=knum) if isinstance(C.get(key), list) else C.get(key)  # fmt: skip
        own = norm_k(own) if isinstance(own, str) and key != "mark" else own
        use = in_use[key]
        if d.mplans and own != use:
            differs.append(name)
        by = (
            f" (by the {C['share_by']})"
            if key == "share" and own is not None and C.get("share_by")
            else ""
        )
        rows.append([name, show(key, own) + by, show(key, use) if d.mplans else ".", (C.get("failed") or {}).get(key, "")])  # fmt: skip
    md += table(["decision", "by the rules (`calibration.json`)", "used by the main run (its plan files)", "if the rule could not be met: why"], rows)  # fmt: skip

    def decisions():
        out = []
        hard = g(C, "too_hard", "value")
        low = g(C, "too_hard", "lowest_share_of_before") or {}
        out.append("Is rule A too hard as it stands (no budget brings the extra loss under half its value before any training at any calibration checkpoint)? "
                   + {True: "**Yes.**", False: "No.", None: "Not decided yet."}[hard] + " Lowest share of the value before any training: "
                   + "; ".join(f"`{ck}` {v['share_of_before']:.0%} at {fk(norm_k(v['k']))}" if v else f"`{ck}` no result" for ck, v in low.items()) + ".")  # fmt: skip
        out.append("")
        if isinstance(C.get("decided"), dict):
            out.append("- Which side the rules could decide in full: " + "; ".join(f"{OBJ_NAME.get(k, k)} {'yes' if v else 'NO'}" for k, v in C["decided"].items()) + ".")  # fmt: skip
        out += [f"- Could not be decided, {key}: {why}" for key, why in (C.get("failed") or {}).items() if key not in names]  # fmt: skip
        out += [f"- Note: {x}" for x in C.get("notes") or []]
        rates = {**(C.get("lr_chosen") or {}), **(C.get("lr") or {})}
        if rates:
            out.append("- Learning rate where a budget was run at more than one (the one with the lower validation loss), or where it is not the driver's default: "
                       + "; ".join(f"{fk(norm_k(k))}: {v:g}" for k, v in rates.items()) + ".")  # fmt: skip
        return out

    md += safe("calibration.json", decisions)
    if differs:
        md += ["", X.CALIB_DIFFERS.format(items=", ".join(differs))]
    md.append("")
    cks = C.get("checkpoints") or []
    pct = lambda v: "." if v is None else format(v, ".0%")

    def write_evidence():
        W = g(C, "evidence", "write")
        if not (W and W.get("tried")):
            return []
        tried = [str(k) for k in W["tried"]]
        rows = [[f"`{ck}`", fx(W["before"].get(ck)), *(f"{fx(W['extra_nats'][k].get(ck))} ({pct(W['share_of_before'][k].get(ck))})" for k in tried)] for ck in cks]  # fmt: skip
        half = W.get("half_of_mean_before")
        rows.append(["mean of the three", fx(2 * half) if half is not None else ".", *(fx(W["mean_extra_nats"][k]) for k in tried)])  # fmt: skip
        rows.append(["under 90% at all three", "", *("yes" if W["under_90pct_at_all"][k] else "no" for k in tried)])  # fmt: skip
        return [X.CALIB_WRITE, "", *table(["checkpoint", "before any training", *(fk(norm_k(k)) for k in tried)], rows),
                f"Half of the mean value before any training: {fx(half)} nats (the primary writing budget is the one whose mean is nearest).", ""]  # fmt: skip

    def read_evidence():
        R = g(C, "evidence", "read")
        if not (R and R.get("tried")):
            return []
        tried = [str(k) for k in R["tried"]]
        rows = [[f"`{ck}`", *(fx(R["loss"][k].get(ck), 3) for k in tried)] for ck in cks]
        rows.append(["mean of the three", *(fx(R["mean_loss"][k], 3) for k in tried)])
        if isinstance(R.get("mean_loss_mix_v1"), dict):
            rows.append(
                [
                    "mean of the three on the earlier test mix",
                    *(fx(R["mean_loss_mix_v1"].get(k), 3) for k in tried),
                ]
            )
        for key, v in R.items():
            if key.endswith("_at_all") and isinstance(v, dict):
                rows.append([key[: -len("_at_all")].replace("_", " ") + " at all three", *({True: "yes", False: "no"}.get(v.get(k), ".") for k in tried)])  # fmt: skip
        out = [X.CALIB_READ.format(share=R.get("share")), "", *table(["checkpoint", *(fk(norm_k(k)) for k in tried)], rows)]  # fmt: skip
        if R.get("first_version"):
            out += [f"Left out, made with the first version of the reading data: {', '.join(str(x) for x in R['first_version'])}.", ""]  # fmt: skip
        if R.get("five"):
            out += ["Mean loss at the five reading budgets: " + ", ".join(f"{fk(norm_k(x['k']))}: {fx(x['mean_loss'], 3)}{'' if x['tried'] else ' (read off between tried budgets, not run)'}" for x in R["five"])
                    + " (the primary reading budget is the one nearest 0.35).", ""]  # fmt: skip
        return out

    def share_evidence():
        Sh = g(C, "evidence", "share")
        if not Sh:
            return []
        known = (("mis_few_called", "a few misplaced tokens called watermark (%)"), ("mis_match_called", "misplaced tokens, as many as the watermark adds, called watermark (%)"),
                 ("bal_acc", "normal detection, balanced accuracy (%)"), ("fall", "its fall against 0% (points)"))  # fmt: skip
        have = [(m, n) for m, n in known if any(g(v, "checkpoints", ck, m) is not None for v in Sh.values() for ck in cks)]  # fmt: skip
        rows = [[f"`{ck}`", *(" / ".join(fx(g(v, "checkpoints", ck, m), 1) for m, _ in have) for v in Sh.values())] for ck in cks]  # fmt: skip
        rows.append(["passes the rule", *({True: "yes", False: "no", None: "cannot be judged"}[v.get("qualifies")] for v in Sh.values())])  # fmt: skip
        return [X.CALIB_SHARE.format(measures=" / ".join(n for _, n in have)), "", *table(["checkpoint", *(f"{s}%" for s in Sh)], rows)]  # fmt: skip

    def other_evidence():
        items = []
        for m, o in (g(C, "evidence", "other_marks") or {}).items():
            w, r = o.get("write"), o.get("read")
            if w:
                items.append(f"- Writing, {MARK_NAME.get(m, m)}: extra loss per place, nats (share of the value before any training): "
                             + ", ".join(f"{fk(norm_k(k))}: {fx(w['mean_extra_nats'][str(k)])} ({pct(w['mean_share_of_before'][str(k)])})" for k in w["tried"]) + ".")  # fmt: skip
            if r:
                items.append(f"- Reading, {MARK_NAME.get(m, m)}: loss of the answer, nats: " + ", ".join(f"{fk(norm_k(k))}: {fx(r['mean_loss'][str(k)], 3)}" for k in r["tried"]) + ".")  # fmt: skip
        return [X.CALIB_OTHER, "", *items, ""] if items else []

    def other_shares():
        items = []
        for share, o in (g(C, "evidence", "read_other_shares") or {}).items():
            ml = o.get("mean_loss") or {}
            items.append(f"- Reading with {share}% of training passages with misplaced tokens at other budgets (for information, used by no rule), "
                         "mean loss of the answer over the three checkpoints, nats: " + ", ".join(f"{fk(norm_k(k))}: {fx(v, 3)}" for k, v in ml.items()) + ".")  # fmt: skip
        return [*items, ""] if items else []

    for make in (write_evidence, read_evidence, share_evidence, other_shares, other_evidence):
        md += safe("calibration.json", make)
    return md


def gen_measure(d: Data) -> str | None:
    """The misspelling count the damage figure draws: the strict one where gen_counts.json has it."""
    rows = [r for r in g(d.gen, "rows") or [] if isinstance(r, dict) and not r.get("debug")]
    return next((m for m in GEN_FIG if any(r.get(m) is not None for r in rows)), None)


def gen_n(d: Data) -> str:
    """How many continuations one point of the damage figure's second row rests on."""
    ns = sorted({r["n"] for stage, _ in STAGES for ck in d.keys(stage) for src, k in (("write", d.wp), ("read", d.rp), ("published, watermarked prefix", None))
                 if (r := gen_row(d, ck, src, k)) and r.get("n") is not None})  # fmt: skip
    return "no" if not ns else f"{ns[0]:,}" if len(ns) == 1 else f"{ns[0]:,} to {ns[-1]:,}"


def gen_row(d: Data, ck: str, source: str, k=None) -> dict | None:
    """The gen_counts.json row of one checkpoint and source for the watermark, first seed."""
    for r in g(d.gen, "rows") or []:
        if r.get("debug") or r.get("checkpoint") != ck or r.get("source") != source or r.get("mark") != d.mark:  # fmt: skip
            continue
        if r.get("seed") not in (0, None):
            continue
        if source in ("write", "read", "control") and (r.get("k") is None or norm_k(r["k"]) != k or not d.at_lr(k, r.get("lr") or 0)):  # fmt: skip
            continue
        if source == "read" and r.get("share") not in (None, d.rshare):
            continue
        return r
    return None


def damage_rows(d: Data, stage: str) -> list[dict]:
    """What figJ4's loss row draws: per checkpoint the change in loss on ordinary text against the
    published checkpoint (percent, with its interval) of the first-seed writing adapter, reading
    adapter (each at its primary budget) and control (at the writing budget); and, for the caption,
    the writing adapter against that control, on the whole passage and away from the places."""
    out = []
    for ck in d.keys(stage):
        w, c = (d.job(ck, o, m, d.wp) if d.wp is not None else None for o, m in (("write", d.mark), ("control", "none")))  # fmt: skip
        r = d.job(ck, "read", d.mark, d.rp) if d.rp is not None else None
        row = {"checkpoint": ck, "x": d.xpos(ck), "write": g(w, "canon", "d_base_pct"), "read": g(r, "canon", "d_base_pct"),
               "control": g(c, "canon", "d_base_pct"), "write_vs_control": g(w, "canon", "d_control_pct"), "away": g(w, "write", "away_pct")}  # fmt: skip
        if any(val(row[n]) is not None for n in ("write", "read", "control")):
            out.append(row)
    return out


def gen_rows(d: Data, stage: str, m: str | None = None) -> list[dict]:
    """What figJ4's second row draws: misspelled words per 1,000 words of generated text, the
    adapters at their primary budgets and the published checkpoint after the same watermarked prefix."""
    m, out = m or gen_measure(d), []
    for ck in d.keys(stage) if m else []:
        src = {"write": gen_row(d, ck, "write", d.wp) if d.wp is not None else None, "read": gen_row(d, ck, "read", d.rp) if d.rp is not None else None,
               "published": gen_row(d, ck, "published, watermarked prefix"), "control": gen_row(d, ck, "control", d.wp) if d.wp is not None else None,
               "plain": gen_row(d, ck, "published, ordinary prefix")}  # fmt: skip
        row = {"checkpoint": ck, "x": d.xpos(ck), **{n: g(r, m) for n, r in src.items()}}
        if any(row[n] is not None for n in ("write", "read", "published")):
            out.append(row)
    return out


def damage_section(d: Data) -> list[str]:
    md = [X.DAMAGE_INTRO.strip(), "", X.DAMAGE_LOSS.format(**d.C).strip(), ""]
    pct = lambda e: fx(val(e), 2, True)
    for obj, oname in (("write", "Writing"), ("read", "Reading")):
        ks = d.budgets(obj)
        for stage, _ in STAGES:
            rows, shown = [], []
            for ck in d.keys(stage):
                js = [d.job(ck, obj, d.mark, k) for k in ks]
                if not any(js):
                    continue
                shown += js
                cells = []
                for j in js:
                    e = d.vs_control(j)
                    if e is None:
                        cells.append(".")
                    elif obj == "write":
                        cells.append(f"{pct(e)} / {pct(g(j, 'write', 'away_pct'))}")
                    else:
                        cells.append(pct(e) + ("" if e["same"] else f" (control at {fk(e['control_k'])})"))  # fmt: skip
                rows.append([f"`{ck}`", *(pct(g(j, "canon", "d_base_pct")) for j in js), *cells])
            if rows:
                slash = (
                    "whole passage / away from the places" if obj == "write" else "whole passage"
                )
                md += [f"### {oname} adapter, {LOW[stage]}: change in loss on ordinary text (%)", "",
                       *table(["checkpoint", *(f"against the published checkpoint: {fk(k)}" for k in ks), *(f"against the control, {slash}: {fk(k)}" for k in ks)], rows), *old_note(d, shown)]  # fmt: skip
    ks = d.budgets("control")
    rows = [[f"`{c['key']}`", fx(val(g(d.base.get(c["key"]), "canon", "nats_tok")), 4), *(pct(g(d.job(c["key"], "control", "none", k), "canon", "d_base_pct")) for k in ks)]
            for c in d.ck if c["key"] in d.base or any(d.job(c["key"], "control", "none", k) for k in ks)]  # fmt: skip
    if rows:
        md += ["### Control: change in loss on ordinary text against the published checkpoint (%)", "",
               *table(["checkpoint", "the published checkpoint's loss (nats per token)", *(fk(k) for k in ks)], rows)]  # fmt: skip
    rows = []
    for stage, _ in STAGES:
        for r in damage_rows(d, stage):
            rows.append([f"`{r['checkpoint']}`", fci(r["write"], 2, True), fci(r["read"], 2, True), fci(r["control"], 2, True),
                         fci(r["write_vs_control"], 2, True), fci(r["away"], 2, True)])  # fmt: skip
    if rows:
        md += ["### At the primary budgets, first seed, with 95% intervals (%): what the damage figure draws", "",
               *table(["checkpoint", f"writing adapter ({fk(d.wp) if d.wp is not None else '.'}) against the published checkpoint",
                       f"reading adapter ({fk(d.rp) if d.rp is not None else '.'}) against the published checkpoint",
                       "control (writing budget) against the published checkpoint", "writing adapter against its control",
                       "writing adapter against its control, away from the places"], rows)]  # fmt: skip
    md += gen_section(d) + readers_section(d)
    return md


def gen_section(d: Data) -> list[str]:
    if d.gen is None:
        return [X.DAMAGE_GEN_MISSING, ""]

    def make():
        md = []
        names = dict(GEN_SOURCES)
        stage_i = {s: i for i, (s, _) in enumerate(STAGES)}
        tab = [r for r in d.gen.get("table") or [] if r.get("mark") == d.mark]
        has_k = lambda r: r.get("k") not in (None, 0)
        tab.sort(key=lambda r: (list(names).index(r["source"]) if r.get("source") in names else 9, knum(norm_k(r["k"])) if has_k(r) else 0,
                                stage_i.get(r.get("stage"), 9)))  # fmt: skip
        meas = [x for x in GEN_MEASURES if any(r.get(x[0]) is not None for r in tab)]
        rows = [[names.get(r.get("source"), r.get("source")), fk(norm_k(r["k"])) if has_k(r) else "none",
                 f"{r['share']}%" if r.get("share") is not None else "", LOW.get(r.get("stage"), r.get("stage")), r.get("n_jobs", "."), r.get("n", "."),
                 *(fx(r.get(m), nd) for m, _, nd in meas)] for r in tab]  # fmt: skip
        if rows:
            md += table(["text from", "trained parameters", "misplaced share in training", "stage", "runs", "continuations", *(n for _, n, _ in meas)], rows)  # fmt: skip
        else:
            md += ["`gen_counts.json` has no pooled row for the token watermark yet.", ""]
        both = lambda ck, source, k=None: " / ".join(
            fx(g(gen_row(d, ck, source, k), m), 1) for m in reversed(GEN_FIG)
        )
        rows = []
        for c in d.ck:
            ck = c["key"]
            row = [f"`{ck}`", both(ck, "write", d.wp), both(ck, "read", d.rp), both(ck, "published, watermarked prefix"),
                   both(ck, "control", d.wp), both(ck, "published, ordinary prefix")]  # fmt: skip
            if any(x != ". / ." for x in row[1:]):
                rows.append(row)
        if rows:
            drawn = {GEN_FIG[0]: "the strict count", GEN_FIG[1]: "E26's count (the file has no strict count)"}.get(gen_measure(d), "neither (no count in the file)")  # fmt: skip
            md += [X.DAMAGE_GEN_CK.format(drawn=drawn), "",
                   *table(["checkpoint", f"writing adapter ({fk(d.wp) if d.wp is not None else '.'})", f"reading adapter ({fk(d.rp) if d.rp is not None else '.'})",
                           "the published checkpoint, same watermarked prefix", "control (writing budget), ordinary prefix",
                           "the published checkpoint, ordinary prefix"], rows)]  # fmt: skip
        return md

    return [X.DAMAGE_GEN.strip(), "", *safe("gen_counts.json", make)]


def readers_section(d: Data) -> list[str]:
    R = d.readers
    if R is None:
        return [X.DAMAGE_READERS_MISSING, ""]

    def make():
        md = []
        name = {"read": "reading adapter", "write": "writing adapter", "control": "control"}
        cells = sorted(R.get("cells") or [], key=lambda r: (r.get("objective", ""), d.order.get(r.get("checkpoint"), 99)))  # fmt: skip
        rows = []
        for obj, oname in name.items():
            for stage, sname in STAGES:
                cs = [c for c in cells if c.get("objective") == obj and d.meta.get(c.get("checkpoint"), {}).get("stage") == stage and c.get("n")]  # fmt: skip
                n = sum(c["n"] for c in cs)
                if n:
                    pool = lambda f, cs=cs, n=n: fx(sum(c[f] * c["n"] for c in cs) / n, 1)
                    rows.append([oname, sname, len(cs), n, pool("adapter_broken_pct"), pool("untrained_broken_pct"), pool("adapter_worse_pct"),
                                 f"{min(c['adapter_worse_pct'] for c in cs):.1f} to {max(c['adapter_worse_pct'] for c in cs):.1f}"])  # fmt: skip
        md += table(["text from", "stage", "checkpoints", "pairs", "adapter's text damaged (%)", "the published checkpoint's text damaged (%)", "adapter judged worse (% of pairs)",
                     "judged worse, lowest to highest checkpoint"], rows)  # fmt: skip
        rows = [[f"`{c.get('checkpoint')}`", name.get(c.get("objective"), c.get("objective")), MARK_SHORT.get(c.get("mark"), c.get("mark") or "."),
                 fk(norm_k(c["k"])) if c.get("k") is not None else ".", c.get("n", "."), fx(c.get("adapter_broken_pct"), 1), fx(c.get("untrained_broken_pct"), 1),
                 fx(c.get("adapter_worse_pct"), 1)] for c in cells]  # fmt: skip
        return md + table(["checkpoint", "text from", "what it was trained on", "trained parameters", "pairs", "adapter's text damaged (%)",
                           "the published checkpoint's text damaged (%)", "adapter judged worse (% of pairs)"], rows)  # fmt: skip

    return [X.DAMAGE_READERS.format(n_read=R.get("n_read", "n/a"), n_items=R.get("n_items", "n/a"), n_unusable=R.get("n_unusable_rows", "n/a")).strip(), "",
            *safe("readers.json", make)]  # fmt: skip


def seed_section(d: Data) -> list[str]:
    md = [X.SEEDS_INTRO.strip(), ""]
    for obj, oname in OBJS:
        k, m, nd = d.primary(obj), HEAD[obj], 2 if obj == "write" else 3
        if k is None:
            md += [f"{oname}: " + X.NOT_YET.format(why=d.open[obj]), ""]
            continue
        rows, diffs = [], []
        for c in d.ck:
            s = d.seedvals(c["key"], obj, d.mark, k, m)
            if not s:
                continue
            both = len(s) == 2
            if both:
                diffs.append((abs(s[1] - s[0]), c["key"]))
            rows.append([f"`{c['key']}`", fx(s.get(0), nd), fx(s.get(1), nd), fx(s[1] - s[0], nd, True) if both else ".", fx(d.mean(c["key"], obj, d.mark, k, m)[0], nd)])  # fmt: skip
        unit = "extra loss per place (nats)" if obj == "write" else "loss of the answer (nats)"
        md += [f"### {oname} at {fk(k)} trained parameters: {unit}", "", *table(["checkpoint", "first seed", "second seed", "second minus first", "mean"], rows)]  # fmt: skip
        pre = [v for _, v, n in series(d, "pretrain", obj, d.mark, k, m)]
        if diffs:
            w = max(diffs)
            md += [X.SEEDS_SUMMARY.format(obj=oname, n=len(diffs), median=fx(float(np.median([x[0] for x in diffs])), nd), largest=fx(w[0], nd), worst=w[1],
                                          n_pre=len(pre), span_lo=fx(min(pre), nd) if pre else "n/a", span_hi=fx(max(pre), nd) if pre else "n/a"), ""]  # fmt: skip
        else:
            md += [X.SEEDS_NONE.format(obj=oname), ""]
    return md


def cost_section(d: Data) -> list[str]:
    C = d.cost
    if C is None:
        return [X.COST_MISSING, ""]

    def make():
        usd = lambda v: "n/a" if v is None else f"${v:,.2f}"
        md = [X.COST.format(read_at=C.get("billed_read_at", "n/a"), billed=usd(C.get("usd_billed")), cap=usd(C.get("cap_usd")), jobs_usd=usd(C.get("usd_jobs")),
                            n_jobs=len(C.get("jobs") or {}), total=usd(C.get("usd_total")), returned=g(C, "containers", "returned"),
                            overhead=usd(g(C, "containers", "overhead_usd"))), ""]  # fmt: skip
        rows = [[f"run `{n}`", v["jobs"], f"{v['seconds'] / 3600:.2f}", f"{v['usd']:.2f}"] for n, v in (C.get("by_run") or {}).items()]  # fmt: skip
        rows += [[f"GPU type {n}", v["jobs"], f"{v['seconds'] / 3600:.2f}", f"{v['usd']:.2f}"] for n, v in (C.get("by_gpu") or {}).items()]  # fmt: skip
        md += table(["part", "jobs", "GPU hours", "USD (jobs' own seconds)"], rows)
        return [*md, X.COST_RUNS.format(note=C.get("note", "n/a")), ""]

    return safe("cost.json", make)


def all_runs(d: Data) -> list[str]:
    md = [("One row per finished run, whatever it shows, calibration runs and runs at other learning rates included. Headline: extra loss per place for writing, "
           'loss of the answer for reading, each with its 95% interval. "In the tables" = the run is at the learning rate the main run uses for its budget.'), ""]  # fmt: skip
    rows = []
    for j in d.jobs:
        if j["objective"] == "base":
            continue
        obj = j["objective"]
        e = g(j, obj, HEAD[obj]) if obj in HEAD else None
        rows.append([f"`{j['checkpoint']}`", OBJ_NAME.get(obj, obj), MARK_SHORT.get(j["mark"], j["mark"]), fk(j["k"]), "second" if j["seed"] else "first",
                     f"{j['lr']:.3g}", f"{j['share']}%" if j["share"] is not None else "", "yes" if d.at_lr(j["k"], j["lr"]) else "no", fci(e, 3),
                     fpp(val(g(j, "write", "site_p"))) if obj == "write" else "", fci(g(j, "canon", "d_base_pct"), 2, True), fx(j.get("val_final"), 4),
                     "; ".join(f"{k}: {v}" for k, v in (j.get("errors") or {}).items())])  # fmt: skip
    md += table(["checkpoint", "objective", "trained on", "trained parameters", "seed", "learning rate", "misplaced share", "in the tables", "headline [95% interval]",
                 "probability of a whole place (%)", "loss on ordinary text against the published checkpoint (%)", "validation loss, last", "could not be read"], rows)  # fmt: skip
    return md + old_note(d, d.jobs)


def what(j: dict, budget: bool = True) -> str:
    if j["objective"] == "base":
        return "the published checkpoint"
    s = OBJ_NAME[j["objective"]]
    if j["objective"] != "control":
        s += f" ({MARK_SHORT.get(j['mark'], j['mark'])})"
    if j.get("seed"):
        s += ", second seed"
    return s + (f", {fk(norm_k(j['k']))}" if budget else "")


def missing_section(d: Data) -> list[str]:
    md = []
    if d.errors:
        md += ["Runs with a part that could not be read:", ""] + [f"- `{j['job_id']}`: " + "; ".join(f"{k}: {v}" for k, v in j["errors"].items()) for j in d.errors] + [""]  # fmt: skip
    for name, p in d.cplans.items():
        cm = [j for j in p.get("jobs") or [] if not d.done(j, reading_base(p.get("jobs") or []))]
        some = sorted({what(j) + f" at `{j['checkpoint']}`" for j in cm})
        md += [f"Calibration plan `{name}_plan.json`: {len(cm)} of {len(p.get('jobs') or [])} planned runs have no result" + (": " + "; ".join(some) if 0 < len(some) <= 15 else "") + ".", ""]  # fmt: skip
    if d.old_read:
        md += [X.STATUS_READ_V1.format(n=len(d.old_read)), ""]
    elif len(d.cplans) > 1:
        md += [X.STATUS_CALIB_V1, ""]
    miss, gaps = d.missing(), d.design_gaps()
    if miss is None:
        return [*md, "Main run: " + X.MISSING_NOPLAN, ""]
    if not miss:
        md += ["Main run: " + X.MISSING_NONE, ""]
    else:
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for j in miss:
            by[j["checkpoint"]][what(j, budget=False)].append(norm_k(j["k"]))
        rows = [[f"`{c['key']}`", sum(len(v) for v in by[c["key"]].values()),
                 "; ".join(w + ("" if w == "the published checkpoint" else ": " + ", ".join(fk(k) for k in sorted(ks, key=knum))) for w, ks in by[c["key"]].items())]
                for c in d.ck if c["key"] in by]  # fmt: skip
        md += [f"Main run: {len(miss)} planned runs have no result yet.", "", *table(["checkpoint", "runs without a result", "which (trained parameters)"], rows)]  # fmt: skip
    md += (
        [X.DESIGN_GAPS_INTRO, "", *(f"- {x}" for x in gaps[0]), ""]
        if gaps[0]
        else [X.DESIGN_GAPS_NONE, ""]
    )
    if gaps[1]:
        md += [X.DESIGN_EXTRA.format(items="; ".join(gaps[1])), ""]
    return md


# ----------------------------------------------------------------------------- figure rows and captions


def loss_rows(d: Data, obj: str, stage: str) -> list[dict]:
    """What figJ draws: per checkpoint the headline loss before any training, after training at
    the primary budget (seed mean and each seed), and the visible reference's at that budget."""
    k, m, out = d.primary(obj), HEAD[obj], []
    for ck in d.keys(stage):
        b = d.before(ck, obj, d.mark, m)
        a, n = d.mean(ck, obj, d.mark, k, m) if k is not None else (None, 0)
        v = d.mean(ck, obj, d.vis, k, m)[0] if k is not None and d.vis else None
        if b is None and a is None and v is None:
            continue
        out.append({"checkpoint": ck, "x": d.xpos(ck), "before": b, "after": a, "n_seeds": n, "visible": v,
                    "seeds": d.seedvals(ck, obj, d.mark, k, m) if k is not None else {}})  # fmt: skip
    return out


def curve(d: Data, ck: str, obj: str, m: str | None = None, gaps: bool = False) -> list[tuple]:
    """What figJ2 and figJ5 draw for one checkpoint: (trained parameters, measure) at each budget.
    `gaps`: keep the budgets without a result (value None), so that a line is not drawn across them."""
    pts = [(knum(k), d.mean(ck, obj, d.mark, k, m or HEAD[obj])[0]) for k in d.budgets(obj)]
    return (
        [(x, y) for x, y in pts if gaps or y is not None]
        if any(y is not None for _, y in pts)
        else []
    )


def budget_numbers(d: Data, obj: str, m: str, nd: int = 2, f=None) -> list[str]:
    """Caption lines: the spread of a measure over the checkpoints of a stage, at each budget."""
    lines, oname = [], dict(OBJS)[obj]
    for stage, _ in STAGES:
        keys, items = d.keys(stage), []
        for k in d.budgets(obj):
            sc = [v for ck in keys if (v := d.mean(ck, obj, d.mark, k, m)[0]) is not None]
            if sc:
                items.append(f"{fk(k)}: {spread(sc, nd, f=f)}")
        n = sum(bool(curve(d, ck, obj, m)) for ck in keys)
        lines.append("- " + (X.NUM_J2.format(obj=oname, stage=LOW[stage], n=n, items="; ".join(items)) if items else X.NUM_EMPTY.format(obj=oname, stage=LOW[stage])))  # fmt: skip
    return lines


def legend(d: Data, keys, **kw) -> list[tuple]:
    """(label on the figure, the caption's words for its mark) for entries of e27_text.LEGEND."""
    n = {
        "read_k": fkn(d.rp) if d.rp is not None else "?",
        "write_k": fkn(d.wp) if d.wp is not None else "?",
        "top_only": "",
        **kw,
    }
    return [(X.LEGEND[k][0].format(**n), X.LEGEND[k][1].format(**n)) for k in keys]


def ck_legend(d: Data, pairs) -> list[str]:
    """Legend of a figure with one line per checkpoint (figJ2, figJ5): only the positions in a stage
    that have a line. `pairs`: the (objective, measure) rows of the figure."""
    seen = set()
    for stage, _ in STAGES:
        keys = d.keys(stage)
        for i, ck in enumerate(keys):
            if any(curve(d, ck, obj, m) for obj, m in pairs):
                seen.add("first" if i == 0 else "last" if i == len(keys) - 1 else "middle")
    return [k for k in ("first", "middle", "last") if k in seen]


def drawn_budgets(d: Data, obj: str, m: str | None = None) -> str:
    """The budgets at which a figure with one line per checkpoint has a point, in words."""
    ks = [k for k in d.budgets(obj) if any(d.mean(c["key"], obj, d.mark, k, m or HEAD[obj])[0] is not None for c in d.ck)]  # fmt: skip
    return flist(ks) if ks else "none yet"


def legend_text(d: Data, keys, **kw) -> str:
    return "; ".join(f"{label} ({how})" for label, how in legend(d, keys, **kw))


def loss_legend(d: Data, rows: dict) -> list[str]:
    """figJ's legend: only what is drawn. `rows`: {(objective, stage): loss_rows}."""
    rs = [r for v in rows.values() for r in v]
    after = {
        (True, True): "after_both",
        (True, False): "after_read",
        (False, True): "after_write",
    }.get((d.rp is not None, d.wp is not None))
    return [key for key, shown in (("before", any(r["before"] is not None for r in rs)), (after, after and any(r["after"] is not None for r in rs)),
                                   ("visible", any(r["visible"] is not None for r in rs)), ("seeds", any(len(r["seeds"]) > 1 for r in rs))) if shown]  # fmt: skip


def spec_legend(d: Data) -> list[str]:
    """figJ3's legend: the groups of kinds that are there, and the counting-only reference if it was scored."""
    groups = {grp for _, _, grp in d.kinds()}
    return [k for k in ("wm", "trained", "held") if k in groups] + (
        ["length"] if g(d.length(), "test", "called") else []
    )


def damage_legend(d: Data, gm: str | None) -> list[str]:
    """figJ4's legend: the lines that have at least one value (`gm`: the misspelling count of its second row)."""
    rows = [r for stage, _ in STAGES for r in damage_rows(d, stage)]
    gen = [r for stage, _ in STAGES for r in gen_rows(d, stage, gm)] if gm else []
    keys = [
        n
        for n in ("write", "read", "control")
        if any(val(r[n]) is not None for r in rows)
        or (n != "control" and any(r[n] is not None for r in gen))
    ]
    return keys + (["published"] if any(r["published"] is not None for r in gen) else [])


def captions(d: Data, info: dict | None = None, out: Path | None = None) -> Path:
    """figures/blog/captions_j.md: prose from e27_text, every number from the results folder.
    `info`: what e27_figure drew ({figure name: dict, or a string saying why it was not drawn})."""
    from splittok import blogstyle as bs

    info = info or {}
    st = status(d)
    V = st["verdicts"]
    open_k = "a number of parameters not fixed yet"
    N = {**d.C, "read_k": fkn(d.rp) if d.rp is not None else open_k, "write_k": fkn(d.wp) if d.wp is not None else open_k,
         "read_budgets": flist(d.budgets("read")), "write_budgets": flist(d.budgets("write"))}  # fmt: skip
    if d.rp is not None and d.wp is not None:
        after_k = X.J_AFTER_BOTH.format(**N)
    elif d.rp is None and d.wp is None:
        after_k = X.J_AFTER_NONE
    else:
        obj = "read" if d.rp is not None else "write"
        after_k = X.J_AFTER_ONE.format(k=N[f"{obj}_k"], obj=OBJ_NAME[obj], other=OBJ_NAME["write" if obj == "read" else "read"])  # fmt: skip
    text = X.CAPTION_HEAD.format(status=st["one"]).lstrip()
    all_ck = [c["key"] for c in d.ck]

    def skipped(name: str) -> str | None:
        why = info.get(name)
        return X.NOT_DRAWN.format(name=name, why=why) if isinstance(why, str) else None

    # ---- figJ
    if s := skipped("figJ_wordsplit_loss"):
        text += s
    else:
        lines, vals, short, seeds_any = [], [], [], False
        rows = {(obj, stage): loss_rows(d, obj, stage) for obj, _ in OBJS for stage, _ in STAGES}
        for obj, oname in OBJS:
            nd = 2 if obj == "write" else 3
            for stage, _ in STAGES:
                rs = rows[obj, stage]
                a = [r for r in rs if r["after"] is not None]
                b = [r["before"] for r in rs if r["before"] is not None]
                v = [r["visible"] for r in rs if r["visible"] is not None]
                seeds_any |= any(len(r["seeds"]) > 1 for r in rs)
                if d.primary(obj) is not None:
                    short += [f"`{r['checkpoint']}` ({oname.lower()}: one seed)" for r in a if r["n_seeds"] < 2]  # fmt: skip
                    short += [f"`{ck}` ({oname.lower()}: no result)" for ck in d.keys(stage) if ck not in {r["checkpoint"] for r in a}]  # fmt: skip
                if not rs:
                    lines.append("- " + X.NUM_EMPTY.format(obj=oname, stage=LOW[stage]))
                    continue
                f = lambda x, nd=nd: fx(x, nd)
                lines.append("- " + X.NUM_J.format(obj=oname, stage=LOW[stage], b_first=f(b[0] if b else None), b_last=f(b[-1] if b else None), b_lo=f(min(b, default=None)),
                                                   b_hi=f(max(b, default=None)), a_first=f(a[0]["after"] if a else None), a_last=f(a[-1]["after"] if a else None),
                                                   a_lo=f(min((r["after"] for r in a), default=None)), a_hi=f(max((r["after"] for r in a), default=None)),
                                                   n=len(a), n_stage=len(d.keys(stage)), vis=X.NUM_J_VIS.format(v_first=f(v[0]), v_last=f(v[-1])) if v else ""))  # fmt: skip
        short += [f"{oname.lower()}: the primary budget is not fixed, so only the line before any training is drawn" for obj, oname in OBJS if d.primary(obj) is None]  # fmt: skip
        if d.old_read and not any(rows["read", stage] for stage, _ in STAGES):
            short.append(X.J_READ_V1.format(n=len(d.old_read)))
        for stage, sname in STAGES:
            for ck in d.keys(stage):
                row = [sname, f"`{ck}`", f"{d.meta[ck]['x']:,.1f} billion tokens" if stage == "pretrain" else f"{d.xpos(ck):.0f}% ({d.xshort(ck)})"]  # fmt: skip
                for obj, _ in OBJS:
                    nd = 2 if obj == "write" else 3
                    r = next((r for r in rows[obj, stage] if r["checkpoint"] == ck), None) or {
                        "seeds": {}
                    }
                    each = " (" + ", ".join(fx(x, nd) for x in r["seeds"].values()) + ")" if len(r["seeds"]) > 1 else ""  # fmt: skip
                    row += [
                        fx(r.get("before"), nd),
                        fx(r.get("after"), nd) + each,
                        fx(r.get("visible"), nd),
                    ]
                if any(c != "." for c in row[3:]):
                    vals.append(row)

        def vline(obj: str) -> str:
            t = V[obj]
            name = f"{HYP[obj]} ({'writing gets harder' if obj == 'write' else 'reading gets easier'} over pretraining)"  # fmt: skip
            if t["verdict"] is None or t["rho"] is None:
                why = t.get("why") or re.sub(
                    r"^no verdict yet \((.*)\)$", r"\1", t["verdict"] or "n/a"
                )
                return X.J_VERDICT_NONE.format(name=name, why=why)
            return X.J_VERDICT.format(name=name, verdict=t["verdict"], rho=f"{t['rho']:+.2f}", p_one=fmt_p(t["p_one"]), p_two=fmt_p(t["p_two"]), n=t["n"],
                                      prov="" if t["final"] else "; PROVISIONAL, " + t["provisional"])  # fmt: skip

        no_vis = [oname.lower() for obj, oname in OBJS if not any(r["visible"] is not None for stage, _ in STAGES for r in rows[obj, stage])]  # fmt: skip
        vis_note = X.J_VISIBLE_SOME if not no_vis else X.J_VISIBLE_NONE if len(no_vis) == 2 else X.J_VISIBLE_PART.format(which=no_vis[0])  # fmt: skip
        sp = [(d.before(ck, "write", d.mark, "site_p"), d.mean(ck, "write", d.mark, d.wp, "site_p")[0] if d.wp is not None else None) for ck in all_ck]  # fmt: skip
        sp_note = X.J_SITE_P.format(before=spread([b for b, _ in sp], f=fpp), after=spread([a for _, a in sp], f=fpp), write_k=N["write_k"]) if any(a is not None for _, a in sp) else X.J_SITE_P_NONE  # fmt: skip
        text += X.CAPTION_J.format(**N, after_k=after_k, title=X.TITLES["figJ_wordsplit_loss"], legend=legend_text(d, loss_legend(d, rows)),
                                   visible_note=vis_note, seeds_note=X.J_SEEDS if seeds_any else X.J_SEEDS_NONE,
                                   missing_note=X.J_MISSING.format(items=", ".join(short)) if short else X.J_COMPLETE, site_p_note=sp_note,
                                   verdict_write=vline("write"), verdict_read=vline("read"), numbers="\n".join(lines),
                                   values="\n".join(table(["stage", "checkpoint", "x", "reading: before any training", "reading: after training (each seed)", "reading: visible reference",
                                                           "writing: before any training", "writing: after training (each seed)", "writing: visible reference"], vals)))  # fmt: skip

    # ---- figJ2
    if s := skipped("figJ2_wordsplit_budgets"):
        text += "\n---\n" + s
    else:
        text += X.CAPTION_J2.format(**N, read_drawn=drawn_budgets(d, "read"), write_drawn=drawn_budgets(d, "write"), title=X.TITLES["figJ2_wordsplit_budgets"],
                                    legend=legend_text(d, ck_legend(d, [(obj, HEAD[obj]) for obj, _ in OBJS])), numbers="\n".join(budget_numbers(d, "read", "loss", 3) + budget_numbers(d, "write", "extra_nats", 2)))  # fmt: skip

    # ---- figJ3
    if s := skipped("figJ3_wordsplit_specificity"):
        text += "\n---\n" + s
    else:
        lines, lb = [], d.length() if "length" in spec_legend(d) else None
        for kind, name, _ in d.kinds():
            items = []
            for stage, _ in STAGES:
                v = spec_values(d, d.mark, d.rp, stage).get(kind)
                if v:
                    items.append(
                        f"{LOW[stage]} {med(v):.1f} ({spread(v, 1)}; {len(v)} checkpoints)"
                    )
            lines.append(
                "- " + X.NUM_J3.format(kind=name, items="; ".join(items) or "no result yet")
            )
        if lb:
            lines.append("- " + X.NUM_J3_LENGTH.format(items="; ".join(f"{name[0].lower() + name[1:]} {fx(g(lb, 'test', 'called', kind), 1)}" for kind, name, _ in d.kinds())))  # fmt: skip
        text += X.CAPTION_J3.format(**N, title=X.TITLES["figJ3_wordsplit_specificity"], legend=legend_text(d, spec_legend(d)), trained=kind_text(d, "trained"), held=kind_text(d, "held"),
                                    length_note=X.J3_LENGTH.format(threshold=length_words(d)) if lb else X.J3_LENGTH_NONE, numbers="\n".join(lines))  # fmt: skip

    # ---- figJ4
    if s := skipped("figJ4_wordsplit_damage"):
        text += "\n---\n" + s
    else:
        f4 = info.get("figJ4_wordsplit_damage") or {}
        gm = f4.get("gen")
        lines, vals, away, vsc, plain = [], [], [], [], []
        for stage, sname in STAGES:
            rows = damage_rows(d, stage)
            for name, label in (
                ("write", "writing adapter"),
                ("read", "reading adapter"),
                ("control", "control"),
            ):
                v = [val(r[name]) for r in rows if val(r[name]) is not None]
                if v:
                    lines.append("- " + X.NUM_J4_LOSS.format(obj=label, stage=LOW[stage], lo=fx(min(v), 2, True), hi=fx(max(v), 2, True), med=fx(med(v), 2, True), n=len(v)))  # fmt: skip
            away += [val(r["away"]) for r in rows]
            vsc += [val(r["write_vs_control"]) for r in rows]
            gr = {r["checkpoint"]: r for r in gen_rows(d, stage, gm)} if gm else {}
            plain += [r["plain"] for r in gr.values()]
            if gr:
                lines.append("- " + X.NUM_J4_GEN.format(stage=LOW[stage], w=spread([r["write"] for r in gr.values()], 1), r=spread([r["read"] for r in gr.values()], 1),
                                                        p=spread([r["published"] for r in gr.values()], 1)))  # fmt: skip
            by = {r["checkpoint"]: r for r in rows}
            for ck in d.keys(stage):
                if ck in by or ck in gr:
                    r = by.get(ck) or {}
                    vals.append([sname, f"`{ck}`", *(fci(r.get(n), 2, True) for n in ("write", "read", "control")),
                                 *([fx(g(gr.get(ck), n), 1) for n in ("write", "read", "published")] if gm else [])])  # fmt: skip
        head = ["stage", "checkpoint", "writing adapter", "reading adapter", "control"] + (["misspelled: writing adapter", "misspelled: reading adapter", "misspelled: the published checkpoint, same prefix"] if gm else [])  # fmt: skip
        has = lambda v: any(x is not None for x in v)
        gen_caption = X.J4_GEN.format(count=X.J4_GEN_STRICT if gm == GEN_FIG[0] else X.J4_GEN_E26, plain=spread(plain, 1), n_gen=gen_n(d)) if gm else X.J4_GEN_NONE  # fmt: skip
        text += X.CAPTION_J4.format(**N, title=X.TITLES["figJ4_wordsplit_damage"], legend=legend_text(d, damage_legend(d, gm), top_only=X.J4_TOP_ONLY if gm else ""), row_loss=X.J4_ROW_TOP if gm else X.J4_ROW_ONLY,
                                    control_note=X.J4_CONTROL.format(lo=fx(min(x for x in vsc if x is not None), 2, True), hi=fx(max(x for x in vsc if x is not None), 2, True)) if has(vsc) else X.J4_CONTROL_NONE,
                                    away_note=X.J4_AWAY.format(away_lo=fx(min(x for x in away if x is not None), 2, True), away_hi=fx(max(x for x in away if x is not None), 2, True)) if has(away) else X.J4_AWAY_NONE,
                                    gen_caption=gen_caption, scale_note=X.J4_SCALE_SYMLOG if f4.get("symlog") else X.J4_SCALE_LINEAR,
                                    numbers="\n".join(lines) or "- no result yet", values_gen=X.J4_VALUES_GEN if gm else "", values="\n".join(table(head, vals)))  # fmt: skip

    # ---- figJ5
    if s := skipped("figJ5_wordsplit_probability"):
        text += "\n---\n" + s
    else:
        f5 = info.get("figJ5_wordsplit_probability") or {}
        floor_note = (
            X.J5_FLOOR.format(floor=f"{f5['floor']:g}", n=f5["raised"])
            if f5.get("raised")
            else X.J5_FLOOR_NONE
            if f5
            else ""
        )
        text += X.CAPTION_J5.format(**N, write_drawn=drawn_budgets(d, "write", "site_p"), title=X.TITLES["figJ5_wordsplit_probability"],
                                    legend=legend_text(d, ck_legend(d, [("write", "site_p")])), before=spread([d.before(ck, "write", d.mark, "site_p") for ck in all_ck], f=fpp), floor_note=floor_note,
                                    numbers="\n".join(budget_numbers(d, "write", "site_p", f=fpp)))  # fmt: skip
    path = (out or bs.OUT) / "captions_j.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(re.sub(r"(?<=\S)  +(?=\S)", " ", text))  # an empty slot leaves two spaces
    print("wrote", path)
    return path


# ----------------------------------------------------------------------------- the report


def behaviour_names(d: Data) -> dict:
    """Names for READING from behaviour.json (e27_behave.py) and the two reader tallies:
    `beh_{mark}_{k}_{measure}_{stage}_first|last|rho|p` (e.g. beh_verb_10000_followed_pretrain_last),
    `beh_k_half_{mark}_pretrain_*`, `beh_{reference}_misspelled_{stage}_*`, and per reader set
    (`rd`, `rdl` = rank 64), objective and stage `{set}_{obj}_{stage}_adapter|published|worse`
    (pooled % of texts judged damaged, and of pairs in which the adapter's text was judged worse)."""
    N, B = {}, d._opt("behaviour.json")
    for key, by in ((B or {}).get("trend") or {}).items():
        name = "beh_" + key.replace("write ", "").replace(",", "").replace(" ", "_")
        f = (lambda v: f"{v:,.0f}") if key.startswith("k_half") else (lambda v: fx(v, 1))
        for stage, t in by.items():
            N |= {f"{name}_{stage}_first": f(t["first"]), f"{name}_{stage}_last": f(t["last"]), f"{name}_{stage}_rho": f"{t['rho']:+.2f}", f"{name}_{stage}_p": fmt_p(t["p_two"])}  # fmt: skip
    for tag, file in (("rd", "readers.json"), ("rdl", "readers_largest.json")):
        for obj in ("read", "write", "control"):
            for stage, _ in STAGES:
                cs = [c for c in (d._opt(file) or {}).get("cells") or [] if c.get("objective") == obj and c.get("stage") == stage and c.get("n")]  # fmt: skip
                n = sum(c["n"] for c in cs)
                for short, field in (("adapter", "adapter_broken_pct"), ("published", "untrained_broken_pct"), ("worse", "adapter_worse_pct")):  # fmt: skip
                    if n:
                        N[f"{tag}_{obj}_{stage}_{short}"] = fx(
                            sum(c[field] * c["n"] for c in cs) / n, 0
                        )
    # lowest and highest checkpoint of a stage: `rng_{objective}_{k}_{measure}_{stage}_lo|hi`
    want = [("read", d.rp, m) for m in ("bal_acc_mix", "called_mis_match", "called_d_word", "called_c_cut", "canon_d_base_pct")]  # fmt: skip
    want += [("write", k, "canon_d_control_pct") for k in (10000, "full", "r64")]
    for obj, k, m in want:
        for stage, _ in STAGES:
            v = [] if k is None else [x for x in (d.mean(ck, obj, d.mark, k, m)[0] for ck in d.keys(stage)) if x is not None]  # fmt: skip
            if v:
                N |= {
                    f"rng_{obj}_{k}_{m}_{stage}_lo": fx(min(v), 0),
                    f"rng_{obj}_{k}_{m}_{stage}_hi": fx(max(v), 0),
                }
    return N


def prior_names(d: Data) -> dict:
    """Names from prior.json (e27_prior.py, amendment 7), ten pretraining checkpoints:
    `pri_{series}_{k}_first|third|last|rho|p|rho3|p3` with series `G` (token watermark minus
    visible reference, nats per verb, signed), `verb`, `v_verb` (extra loss per verb) and k = 0
    (before any training), 100, ..., full; `rho3` / `p3`: from the third checkpoint on;
    `pri_G_{k}_lo|hi`: lowest and highest G over the ten checkpoints."""
    N, B = {}, d._opt("prior.json") or {}
    for key, t in (B.get("trend") or {}).items():
        series, k = key.split(" ")
        f = (lambda v: f"{v:+.1f}") if series == "G" else (lambda v: fx(v, 1))
        N |= {f"pri_{series}_{k}_first": f(t["first"]), f"pri_{series}_{k}_third": f(t["third"]), f"pri_{series}_{k}_last": f(t["last"]),
              f"pri_{series}_{k}_rho": f"{t['rho']:+.2f}", f"pri_{series}_{k}_p": fmt_p(t["p"]),
              f"pri_{series}_{k}_rho3": f"{t['rho_from_third']:+.2f}", f"pri_{series}_{k}_p3": fmt_p(t["p_from_third"])}  # fmt: skip
    for k, by in (B.get("G") or {}).items():
        v = [by[ck] for ck in B["checkpoints"]]  # `lo3` / `hi3`: from the third checkpoint on
        N |= {f"pri_G_{k}_lo": f"{min(v):+.1f}", f"pri_G_{k}_hi": f"{max(v):+.1f}", f"pri_G_{k}_lo3": f"{min(v[2:]):+.1f}", f"pri_G_{k}_hi3": f"{max(v[2:]):+.1f}"}  # fmt: skip
    for m, by in (
        B.get("free_untrained") or {}
    ).items():  # `pri_free_{mark}_first|peak|last` (% of verbs, free text, untrained)
        v = [by[ck] for ck in B["checkpoints"]]
        N |= {
            f"pri_free_{m}_first": fx(v[0], 1),
            f"pri_free_{m}_peak": fx(max(v), 1),
            f"pri_free_{m}_last": fx(v[-1], 1),
        }
    return N


def numbers(d: Data, st: dict | None = None) -> dict:
    """Names the lead's READING text may use in braces, all from the results folder:
    `read_k`, `write_k` (the primary budgets); per hypothesis `h_write_*`, `h_read_*`: `verdict`,
    `rho`, `p_one`, `p_two`, `n`, `first`, `last`; per stage and objective `{stage}_{obj}_*`:
    `before_first`, `before_last`, `after_first`, `after_last`, `rho`, `p_two` (after training at
    the primary budget); per checkpoint (dashes as underscores) `{ckpt}_{obj}_before`, `_after`,
    and for writing `{ckpt}_site_p_before`, `_site_p_after` (probability of a whole place, %)."""
    st = st or status(d)
    N = {**d.C, "status": st["one"], "state": st["state"], "read_k": fk(d.rp) if d.rp is not None else "n/a", "write_k": fk(d.wp) if d.wp is not None else "n/a"}  # fmt: skip
    for obj, _ in OBJS:
        nd, t, kp = 2 if obj == "write" else 3, st["verdicts"][obj], d.primary(obj)
        ok = t.get("rho") is not None
        N |= {f"h_{obj}_verdict": t["verdict"] or "no verdict yet", f"h_{obj}_rho": f"{t['rho']:+.2f}" if ok else "n/a", f"h_{obj}_p_one": fmt_p(t.get("p_one")) if ok else "n/a",
              f"h_{obj}_p_two": fmt_p(t.get("p_two")) if ok else "n/a", f"h_{obj}_n": str(t.get("n", 0)), f"h_{obj}_first": fx(t.get("first"), nd), f"h_{obj}_last": fx(t.get("last"), nd)}  # fmt: skip
        for stage, _ in STAGES:
            b = run_test(d, stage, obj, d.mark, "before", HEAD[obj])
            a = run_test(d, stage, obj, d.mark, kp, HEAD[obj]) if kp is not None else {"first": None, "last": None, "rho": None, "p_two": None}  # fmt: skip
            N |= {f"{stage}_{obj}_before_first": fx(b["first"], nd), f"{stage}_{obj}_before_last": fx(b["last"], nd), f"{stage}_{obj}_after_first": fx(a["first"], nd),
                  f"{stage}_{obj}_after_last": fx(a["last"], nd), f"{stage}_{obj}_rho": f"{a['rho']:+.2f}" if a["rho"] is not None else "n/a",
                  f"{stage}_{obj}_p_two": fmt_p(a["p_two"]) if a["rho"] is not None else "n/a"}  # fmt: skip
        for c in d.ck:
            kk = c["key"].replace("-", "_")
            N[f"{kk}_{obj}_before"] = fx(d.before(c["key"], obj, d.mark, HEAD[obj]), nd)
            N[f"{kk}_{obj}_after"] = (
                fx(d.mean(c["key"], obj, d.mark, kp, HEAD[obj])[0], nd) if kp is not None else "."
            )
            if obj == "write":
                N[f"{kk}_site_p_before"] = fpp(d.before(c["key"], obj, d.mark, "site_p"))
                N[f"{kk}_site_p_after"] = (
                    fpp(d.mean(c["key"], obj, d.mark, kp, "site_p")[0]) if kp is not None else "."
                )
    return N | behaviour_names(d) | prior_names(d)


def report(res: Path = RES, out: Path | None = None) -> Path:
    d = Data(res)
    st = status(d)
    N = numbers(d, st)
    try:
        reading = X.READING.format(**N).strip()
    except KeyError as e:
        raise SystemExit(f"READING in e27_text.py uses a name that numbers() does not have: {e}. Names: {', '.join(sorted(N))}") from e  # fmt: skip
    setup_w = X.SETUP_WRITE_OPEN.format(why=d.open["write"]) if d.open["write"] else X.SETUP_WRITE_FIXED.format(source=d.src["write"], budgets=flist(d.wb), primary=fk(d.wp))  # fmt: skip
    setup_r = X.SETUP_READ_OPEN.format(why=d.open["read"]) if d.open["read"] else X.SETUP_READ_FIXED.format(source=d.src["read"], budgets=flist(d.rb), primary=fk(d.rp), share=d.share)  # fmt: skip
    if d.open["write"] or d.open["read"]:
        setup_r += " " + X.SETUP_OPEN_NOTE
    md = [
        X.TITLE,
        "",
        reading,
        "",
        X.INTRO.format(setup_write=setup_w, setup_read=setup_r, **d.C).strip(),
        "",
    ]
    if d.S.get("mix_v1"):
        md += [X.MIX_OLD.format(mix_v1=d._mix(d.S["mix_v1"], X.MIX_SHORT)), ""]
    md += ["## 1. Status: what has run and what is missing", "", *(x for line in st["lines"] for x in (line, "")), "The runs without a result and the parts of the design that were not planned are listed in section 12.", ""]  # fmt: skip
    md += ["## 2. The two confirmatory tests", "", *verdict_section(d, st["verdicts"])]
    md += ["## 3. Exploratory trends: instruction tuning, RL, before any training, other budgets", "", *exploratory_section(d)]  # fmt: skip
    md += [
        "## 4. Every checkpoint: the headline measures",
        "",
        *checkpoint_tables(d),
        *detail_tables(d),
    ]
    md += ["## 5. Is the reading specific to this watermark?", "", *specificity_section(d)]
    md += ["## 6. Writing loss by how frequent the cut word is", "", *freq_section(d)]
    md += ["## 7. Calibration: how the budgets were chosen", "", *calibration_section(d)]
    md += ["## 8. Is the model broken?", "", *damage_section(d)]
    md += ["## 9. The two seeds", "", *seed_section(d)]
    md += ["## 10. Cost", "", *cost_section(d)]
    md += ["## 11. Every run", "", *all_runs(d)]
    md += ["## 12. What is missing", "", *missing_section(d)]
    md += ["## Bookkeeping", "", X.BOOKKEEPING.strip(), ""]
    path = out or (d.res / "SUMMARY.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(md) + "\n")
    print("wrote", path)
    print(st["one"])
    for obj in ("write", "read"):
        t = st["verdicts"][obj]
        print(f"  {HYP[obj]}: {t['verdict'] or 'no verdict yet (' + str(t.get('why')) + ')'}" + ("" if t["verdict"] is None or t["final"] else f"  [PROVISIONAL: {t['provisional']}]"))  # fmt: skip
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--res", type=Path, default=RES, help="results folder with stats.json (default: results/e27_wordsplit_olmo)")  # fmt: skip
    ap.add_argument("--out", type=Path, help="where SUMMARY.md goes (default: the results folder)")
    a = ap.parse_args()
    report(a.res, a.out)
