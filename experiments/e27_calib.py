"""E27 calibration: the selection rules of notes/e27_design.md ("Budgets: fixed by a calibration
first") applied, as written, to the calibration jobs in stats.json (run e27_stats.py first).

    uv run experiments/e27_calib.py             -> results/e27_wordsplit_olmo/calibration.json, a table
    uv run experiments/e27_calib.py --stats FILE --out FILE_OR_FOLDER
    uv run experiments/e27_calib.py selftest    # made-up scores with known choices

The calibration jobs: the three checkpoints below, mark `verb`, seed 0; writing and control at every
budget tried; reading with 15% misplaced examples at every budget tried, and with every share tried
at the whole rank-1 adapter. Budgets are named as the trainer names k (an integer, "full", "r8",
"r64") and ordered by trained numbers. A budget run at several learning rates (r64) has ONE rate for
writing and the control together (design note, amendment 2): the rate with the lower final
validation loss of the WRITING job averaged over the three checkpoints; the control is taken at that
same rate, and the extra loss pairs the writing job with the control at that rate.

The rules (quoted in RULES) and how each is read here:
  write_budgets   lo = the smallest tried budget whose extra loss is under 90% of the
                  before-training value at all three checkpoints (if that is the smallest budget
                  tried, the true start lies below anything tried: a note says so); hi = the
                  largest tried. The five are chosen AMONG THE TRIED budgets from lo to hi (the
                  most even in log if there are more than five). Fewer than five tried budgets in
                  that range: null.
  write_primary   of the five, the one whose extra loss averaged over the three checkpoints is
                  nearest half of the before-training value averaged over the three checkpoints.
  read_budgets    lo = the largest tried budget with loss above 0.62 at all three; hi = the
                  smallest with loss below 0.07 at all three, else the largest tried. The five are
                  lo, hi and three budgets evenly spaced in log between them (whether or not
                  they were tried: the rule does not ask for tried ones); each of the three is rounded
                  to two figures, or takes the value of the project's grid 1, 3, 10, 30, ... where
                  that is within 6% of it (949 -> 1,000). The unrounded values are in `evidence`.
  read_primary    of the five, the one whose loss averaged over the three checkpoints is nearest
                  0.35. A budget that was not tried has no loss; its loss is interpolated in log k
                  between tried neighbours only to see whether it could be nearer than every tried
                  one. If it could, the choice needs a person (or a run): null.
  share           (amendment 3) the smallest share tried (0% included), at the whole rank-1
                  adapter, at which BOTH "a few misplaced tokens called watermark" and "matched
                  misplaced tokens called watermark" are under 10% at all three checkpoints and
                  normal detection (balanced accuracy, wm against plain) is less than 2 points
                  below the 0% run's at all three. If every share is judged and none passes
                  (amendment 1): among the shares within 2 points of the 0% run, the one with the
                  lowest mean of the two called shares; `share_by` then says "fallback" and a note
                  says the rule failed. A share that cannot be judged (records missing, or made
                  with the first version of the reading data): null. Runs with another share at
                  other budgets are shown for information (`evidence.read_other_shares`).
  too_hard        true if at no tried budget and no calibration checkpoint the extra loss is under
                  half its before-training value; then `mark` is null and `verb1` is the proposal.
  lr              {budget: rate} in the form e27_run.py's main plan takes (one rate per budget for
                  write, control and read alike): every writing budget whose rate, chosen as above,
                  is not the driver's default. `lr_chosen` names the rate of each budget that was
                  run at several, default or not. `failed.lr`: the control was not run at the
                  chosen rate at every checkpoint, or no rate has a writing validation loss at every
                  checkpoint yet (then none is chosen). Both sides' validation losses at each rate
                  are in `evidence.write.learning_rate`.
Reading loss is e27_stats's `loss`: between the two answers (0.69 = chance), on the mix wm 1/2,
plain 1/6, mis_few 1/6, mis_match 1/6. `loss_full` and the loss on the first mix are shown.
Where a rule cannot be met by what was run, the field is null, `failed` says which rule and why, and
the table is printed for a person to decide. Nothing is guessed. The two sides are independent: with
the reading records absent, incomplete or made with the first version of the reading data (no
headline loss), the writing decisions (`mark`, `write_budgets`, `write_primary`, `lr`, `lr_chosen`)
are still written and the reading fields are null with the reason in `failed`; `decided` says which
side is complete.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_lib as L
from e27_stats import N_FULL, NAMED_K, default_lr, knum, lr_tag, norm_k, val

CAL = ("o3-7b-s25000", "o3-7b-s1413814", "o3-7b-think-rl-final")
MARK, SEED, SHARE, SHARE_K = "verb", 0, 15, "full"
UNDER, HALF = 0.9, 0.5  # writing: lower end of the budgets; primary budget and the too-hard check
READ_HI, READ_LO, READ_MID = 0.62, 0.07, 0.35  # reading: the two ends and the primary budget
CALLED_MAX, FALL_MAX = 10.0, 2.0  # share of misplaced examples
GRID_WITHIN = (
    1.06  # a reading budget takes the name of a grid value (1, 3, 10, 30, ...) within 6% of it
)
RULES = {
    "write_budgets": "five, spread as evenly in log as the tried budgets allow, from the smallest tried budget at which the extra "
                     "loss is under 90% of its before-training value at all three checkpoints up to the largest tried",
    "write_primary": "the one whose extra loss, averaged over the three checkpoints, is nearest half the before-training value",
    "read_budgets": "five between the largest tried budget with loss above 0.62 at all three checkpoints and the smallest with "
                    "loss below 0.07 at all three (or the largest tried)",
    "read_primary": "the one whose average loss is nearest 0.35",
    "share": 'the smallest share tried at which "a few misplaced tokens called watermark" and "matched misplaced tokens called '
             'watermark" are both under 10% at all three checkpoints while normal detection falls by under 2 points against 0% '
             "(amendment 3). If none passes: among the shares within 2 points, the one with the lowest mean of the two, and the "
             "report says the rule failed (amendment 1)",
    "too_hard": "if no budget brings the extra loss under half its before-training value at any calibration checkpoint, rule A "
                "is too hard as it stands: the owner is told before the main run, with the one-cut fallback as the proposal",
}  # fmt: skip


def mean(xs):
    return None if not xs or any(x is None for x in xs) else sum(xs) / len(xs)


def rnd(x, nd: int = 4):
    return None if x is None else round(x, nd)


def by_k(d: dict) -> list:
    return sorted(d, key=knum)


def few(xs: list, n: int = 6) -> str:
    """A list for a message: the first n, and how many more (the whole list is in `evidence`)."""
    return ", ".join(map(str, xs[:n])) + (f" and {len(xs) - n} more" if len(xs) > n else "")


def pick_lr(jobs: list[dict], ckpts) -> dict:
    """Which learning rate represents each budget of one group of jobs (one objective, mark and
    share): the only one run, else the one with the lower final validation loss averaged over the
    checkpoints (a rate that is not there at every checkpoint cannot be chosen)."""
    tags: dict = {}
    for r in jobs:
        tags.setdefault(r["k"], {}).setdefault(lr_tag(r["lr"]), {})[r["checkpoint"]] = r
    out = {}
    for k, t in tags.items():
        v = {tag: {ck: (js[ck].get("val_final") if ck in js else None) for ck in ckpts} for tag, js in t.items()}  # fmt: skip
        avg = {tag: mean(list(x.values())) for tag, x in v.items()}
        if len(t) == 1:
            out[k] = {"lr": next(iter(t)), "rule": "the only learning rate run"}
            continue
        full = {tag: a for tag, a in avg.items() if a is not None}
        dflt = [
            tag for tag, js in t.items() if any(default_lr(k, r["lr"]) for r in js.values())
        ]  # a tie goes to the default
        if full:
            out[k] = {"lr": min(full, key=lambda tag: (full[tag], tag not in dflt)), "rule": "lower final validation loss averaged over the checkpoints"}  # fmt: skip
        else:
            out[k] = {"lr": dflt[0] if dflt else None, "undecided": True,
                      "rule": "no rate has a validation loss at every checkpoint, so none is chosen: the driver's default is shown"}  # fmt: skip
        out[k] |= {"val_final": v, "val_final_mean": {tag: rnd(a, 5) for tag, a in avg.items()}}
    return out


def control_at(cj: list[dict], lr_w: dict, ckpts) -> dict:
    """The control's side of the learning-rate evidence. The control is not chosen separately: at
    each writing budget it is taken at the rate chosen for writing (design note, amendment 2)."""
    out = {}
    for k, w in lr_w.items():
        t: dict = {}
        for r in cj:
            if r["k"] == k:
                t.setdefault(lr_tag(r["lr"]), {})[r["checkpoint"]] = r
        out[k] = {"lr": w["lr"], "rule": "the rate chosen for writing (the control is not chosen separately)",
                  "not_run_at": [ck for ck in ckpts if ck not in t.get(w["lr"], {})]}  # fmt: skip
        if len(t) > 1 or "val_final" in w:
            v = {tag: {ck: (js[ck].get("val_final") if ck in js else None) for ck in ckpts} for tag, js in t.items()}  # fmt: skip
            out[k] |= {"val_final": v, "val_final_mean": {tag: rnd(mean(list(x.values())), 5) for tag, x in v.items()}}  # fmt: skip
    return out


def most_even(ks: list, n: int = 5) -> list:
    """n of the budgets, both ends included, with the most even steps in log."""
    best, cost = None, math.inf
    for mid in itertools.combinations(ks[1:-1], n - 2):
        x = [math.log10(knum(k)) for k in (ks[0], *mid, ks[-1])]
        gaps = [b - a for a, b in itertools.pairwise(x)]
        c = sum((g - (x[-1] - x[0]) / (n - 1)) ** 2 for g in gaps)
        if c < cost:
            best, cost = [ks[0], *mid, ks[-1]], c
    return best


def five_between(lo, hi) -> dict:
    """lo, hi and three budgets evenly spaced in log between them."""
    a, b = math.log10(knum(lo)), math.log10(knum(hi))
    exact = [10 ** (a + (b - a) * i / 4) for i in (1, 2, 3)]

    def grid(x):  # the nearest of 1, 3, 10, 30, ... in log
        return min((m * 10**e for e in range(10) for m in (1, 3)), key=lambda c: abs(math.log10(c) - math.log10(x)))  # fmt: skip

    def two(x):
        e = 10 ** (math.floor(math.log10(x)) - 1)
        return int(round(x / e) * e)

    ks = [lo, *(grid(x) if abs(math.log10(grid(x) / x)) < math.log10(GRID_WITHIN) else two(x) for x in exact), hi]  # fmt: skip
    ok = all(x < y for x, y in itertools.pairwise([knum(k) for k in ks])) and all(k < N_FULL for k in ks[1:4])  # fmt: skip
    return {"exact": [knum(lo), *(round(x, 1) for x in exact), knum(hi)], "budgets": ks if ok else None,
            "rounding": "two figures, or the value of the grid 1, 3, 10, 30, ... where that is within 6% of the exact one"}  # fmt: skip


def write_numbers(trained: list[dict], base: dict, mark: str, ckpts) -> dict:
    """Everything the writing rules rest on, for one mark: per budget and checkpoint the extra
    loss per place against the control (both at the learning rate chosen for writing) and its
    share of the before-training value."""
    before = {ck: val((((base.get(ck) or {}).get(mark) or {}).get("write") or {}).get("extra_nats")) for ck in ckpts}  # fmt: skip
    wj = [r for r in trained if r["objective"] == "write" and r["mark"] == mark]
    lr_w = pick_lr(wj, ckpts)
    lr_c = control_at([r for r in trained if r["objective"] == "control"], lr_w, ckpts)
    extra: dict = {}
    for k in by_k(lr_w):
        for ck in (
            ckpts
        ):  # e27_stats's extra_nats is against the control with the same k, seed and learning rate
            r = next((r for r in wj if (r["k"], r["checkpoint"], lr_tag(r["lr"])) == (k, ck, lr_w[k]["lr"])), None)  # fmt: skip
            extra.setdefault(k, {})[ck] = val(((r or {}).get("write") or {}).get("extra_nats"))
    tried = by_k(extra)
    rel = {k: {ck: (extra[k][ck] / before[ck] if extra[k][ck] is not None and before[ck] else None) for ck in ckpts} for k in tried}  # fmt: skip
    m = mean(list(before.values()))
    return {"before": before, "extra_nats": {str(k): extra[k] for k in tried},
            "share_of_before": {str(k): {ck: rnd(v, 6) for ck, v in rel[k].items()} for k in tried},
            "under_90pct_at_all": {str(k): all(rel[k][ck] is not None and rel[k][ck] < UNDER for ck in ckpts) for k in tried},
            "under_half": [{"k": k, "checkpoint": ck, "share_of_before": rnd(rel[k][ck])} for k in tried for ck in ckpts if rel[k][ck] is not None and rel[k][ck] < HALF],
            "mean_extra_nats": {str(k): rnd(mean([extra[k][ck] for ck in ckpts]), 6) for k in tried},
            "mean_share_of_before": {str(k): rnd(mean([rel[k][ck] for ck in ckpts]), 6) for k in tried},
            "half_of_mean_before": None if m is None else rnd(HALF * m, 6), "tried": tried,
            "learning_rate": {"write": {str(k): v for k, v in lr_w.items()}, "control": {str(k): v for k, v in lr_c.items()}},
            "missing": [f"{k} at {ck}" for k in tried for ck in ckpts if extra[k][ck] is None] + [f"before training at {ck}" for ck in ckpts if before[ck] is None]}  # fmt: skip


def read_numbers(trained: list[dict], mark: str, share: int, ckpts) -> dict:
    """Everything the reading rules rest on, for one mark and share: per budget and checkpoint the
    loss of the answer on the headline mix (null for a record made with the first version of the
    reading data); beside it the loss on the first mix, the balanced accuracies and the share
    called watermark per kind (means of the checkpoints)."""
    sweep = [r for r in trained if r["objective"] == "read" and r["mark"] == mark and r["share"] == share]  # fmt: skip
    lr_r = pick_lr(sweep, ckpts)
    per: dict = {}
    for k in by_k(lr_r):
        for ck in ckpts:
            r = next((r for r in sweep if (r["k"], r["checkpoint"], lr_tag(r["lr"])) == (k, ck, lr_r[k]["lr"])), None)  # fmt: skip
            per.setdefault(k, {})[ck] = (r or {}).get("read") or {}
    tried = by_k(per)

    def col(name):
        return {k: {ck: val(per[k][ck].get(name)) for ck in ckpts} for k in tried}

    def means(d, nd=6):
        return {str(k): rnd(mean([d[k][ck] for ck in ckpts]), nd) for k in tried}

    loss, full, v1, bal, bal_mix = (col(x) for x in ("loss", "loss_full", "loss_mix_v1", "bal_acc", "bal_acc_mix"))  # fmt: skip
    kinds = list(dict.fromkeys(kd for k in tried for ck in ckpts for kd in per[k][ck].get("called") or {}))  # fmt: skip
    return {"share": share, "loss": {str(k): loss[k] for k in tried}, "loss_full": {str(k): full[k] for k in tried},
            "loss_mix_v1": {str(k): v1[k] for k in tried}, "mean_loss": means(loss), "mean_loss_mix_v1": means(v1),
            "mean_bal_acc": means(bal, 2), "mean_bal_acc_mix": means(bal_mix, 2),
            "mean_called": {str(k): {kd: rnd(mean([(per[k][ck].get("called") or {}).get(kd) for ck in ckpts]), 2) for kd in kinds} for k in tried},
            "above_0.62_at_all": {str(k): all(loss[k][ck] is not None and loss[k][ck] > READ_HI for ck in ckpts) for k in tried},
            "below_0.07_at_all": {str(k): all(loss[k][ck] is not None and loss[k][ck] < READ_LO for ck in ckpts) for k in tried},
            "tried": tried, "learning_rate": {str(k): v for k, v in lr_r.items()},
            "missing": [f"{k} at {ck}" for k in tried for ck in ckpts if loss[k][ck] is None and v1[k][ck] is None],
            "first_version": [f"{k} at {ck}" for k in tried for ck in ckpts if loss[k][ck] is None and v1[k][ck] is not None]}  # fmt: skip


def tri(values, test) -> bool | None:
    """False if a known value fails the test, else None if a value is missing, else True."""
    if any(v is not None and not test(v) for v in values):
        return False
    return None if any(v is None for v in values) else True


def decide(S: dict, ckpts=CAL, mark: str = MARK, seed: int = SEED, share: int = SHARE) -> dict:
    jobs = [r for r in S["jobs"] if r["checkpoint"] in ckpts and not r.get("debug")]
    trained = [r for r in jobs if r["objective"] != "base" and r["seed"] == seed]
    base = {r["checkpoint"]: r.get("marks") or {} for r in jobs if r["objective"] == "base"}
    failed, notes = {}, []
    out = {"mark": None, "write_budgets": None, "write_primary": None, "read_budgets": None, "read_primary": None,
           "share": None, "too_hard": None}  # fmt: skip

    # ---- writing: extra loss per place against the control, as a share of the before-training value
    ev_w = write_numbers(trained, base, mark, ckpts)
    tried, missing, target = ev_w["tried"], ev_w["missing"], ev_w["half_of_mean_before"]
    rel = {k: ev_w["share_of_before"][str(k)] for k in tried}
    under, avg, avg_rel = ({k: ev_w[name][str(k)] for k in tried} for name in ("under_90pct_at_all", "mean_extra_nats", "mean_share_of_before"))  # fmt: skip
    lo = next((k for k in tried if under[k]), None)
    if not tried:
        failed["write_budgets"] = "no writing job of the calibration is in stats.json"
    elif lo is None:
        failed["write_budgets"] = "no tried budget has an extra loss under 90% of its before-training value at all three checkpoints"  # fmt: skip
        if missing:
            failed["write_budgets"] += " (records missing: " + few(missing) + ")"
    else:
        rng = [k for k in tried if knum(k) >= knum(lo)]
        ev_w |= {"from": lo, "to": tried[-1], "tried_in_range": rng}
        if lo == tried[0]:
            top = max(v for v in rel[lo].values() if v is not None)
            notes.append(f"write_budgets: the smallest budget tried ({lo}) is already under 90% of the before-training value at all three checkpoints "
                         f"(at most {top:.0%}), so where the extra loss first falls under 90% lies below anything tried; the range starts at {lo}")  # fmt: skip
        if len(rng) < 5:
            failed["write_budgets"] = f"only {len(rng)} tried budgets from {lo} up to {tried[-1]} ({rng}); five are needed, so a person has to add {5 - len(rng)}"  # fmt: skip
        else:
            out["write_budgets"] = rng if len(rng) == 5 else most_even(rng)
    if out["write_budgets"]:
        cand = [k for k in out["write_budgets"] if avg[k] is not None]
        if target is None or len(cand) < 5:
            failed["write_primary"] = "the extra loss or the before-training value is missing at a checkpoint for one of the five budgets"  # fmt: skip
        else:
            out["write_primary"] = min(cand, key=lambda k: abs(avg[k] - target))
            near = min((k for k in rng if avg[k] is not None), key=lambda k: abs(avg[k] - target))
            if near not in out["write_budgets"]:
                notes.append(f"write_primary: {near} (mean extra loss {avg[near]:.3f}) is nearer half ({target:.3f}) than the primary "
                             f"{out['write_primary']} ({avg[out['write_primary']]:.3f}), but the five most even in log leave it out")  # fmt: skip
            alt = min(cand, key=lambda k: abs(avg_rel[k] - HALF))
            ev_w["primary_by_mean_of_shares"] = alt
            if alt != out["write_primary"]:
                notes.append(f"write_primary: nearest half by the mean extra loss is {out['write_primary']}; by the mean of the per-checkpoint shares it would be {alt}")  # fmt: skip
    elif "write_budgets" in failed:
        failed["write_primary"] = "the five writing budgets are not fixed"
        cand = [k for k in tried if avg[k] is not None]
        if target is not None and cand:
            ev_w["nearest_half_among_tried"] = min(cand, key=lambda k: abs(avg[k] - target))

    # ---- rule A too hard?
    pairs = ev_w.pop("under_half")
    lowest = {}
    for ck in ckpts:
        have = [(rel[k][ck], k) for k in tried if rel[k][ck] is not None]
        low = min(have, key=lambda t: t[0]) if have else None
        lowest[ck] = {"share_of_before": rnd(low[0]), "k": low[1]} if low else None
    hard = False if pairs else None if (missing or not tried) else True
    out["too_hard"] = {"value": hard, "under_half": pairs, "lowest_share_of_before": lowest,
                       "checkpoints_never_under_half": [ck for ck in ckpts if not any(p["checkpoint"] == ck for p in pairs)]}  # fmt: skip
    if hard is None:
        failed["too_hard"] = "no budget is under half so far, and records are missing: " + few(missing or ["all"])  # fmt: skip
        failed["mark"] = "the too-hard check is undecided"
    elif hard:
        out["mark_proposal"] = "verb1"
        failed["mark"] = "rule A is too hard as it stands: the owner decides (proposal: verb1, the one-cut fallback)"  # fmt: skip
    else:
        out["mark"] = mark

    # ---- learning rates: one per budget for writing and the control together (amendment 2)
    lw, lc = ({norm_k(k): v for k, v in ev_w["learning_rate"][side].items()} for side in ("write", "control"))  # fmt: skip
    out["lr"], out["lr_chosen"], odd = {}, {}, []
    for k in by_k(lw):
        several, tag = "val_final" in lw[k], lw[k]["lr"]
        if lw[k].get("undecided"):
            odd.append(f"{k}: no rate has a writing validation loss at every checkpoint yet, so none is chosen")  # fmt: skip
            continue
        if several:
            out["lr_chosen"][str(k)] = float(tag)
            if lc[k]["not_run_at"]:
                odd.append(f"{k}: the control was not run at the chosen rate {tag} at " + ", ".join(lc[k]["not_run_at"]))  # fmt: skip
        if not default_lr(k, float(tag)):
            out["lr"][str(k)] = float(tag)
    if odd:
        failed["lr"] = "; ".join(odd)

    # ---- reading: loss of the answer at the calibration's share. Decided only from a complete set
    # of records that have the headline loss; the writing decisions above do not depend on it.
    rj = [r for r in trained if r["objective"] == "read" and r["mark"] == mark]
    ev_r = read_numbers(trained, mark, share, ckpts)
    rtried = ev_r["tried"]
    ravg, above, below = ({k: ev_r[name][str(k)] for k in rtried} for name in ("mean_loss", "above_0.62_at_all", "below_0.07_at_all"))  # fmt: skip
    rlo = next((k for k in reversed(rtried) if above[k]), None)
    rhi = next((k for k in rtried if below[k]), None)

    def some(xs):
        return "all of them" if len(xs) == len(rtried) * len(ckpts) else few(xs)

    if not rtried:
        failed["read_budgets"] = f"no reading job of the calibration (share {share}%) is in stats.json"  # fmt: skip
    elif ev_r["missing"] or ev_r["first_version"]:
        why = []
        if ev_r["first_version"]:
            why.append("made with the first version of the reading data, which has no matched misplaced examples and so no headline loss: " + some(ev_r["first_version"]))  # fmt: skip
        if ev_r["missing"]:
            why.append("not there: " + some(ev_r["missing"]))
        failed["read_budgets"] = "the reading records are incomplete (" + "; ".join(why) + ")"
    elif rlo is None:
        failed["read_budgets"] = "no tried budget has a loss above 0.62 at all three checkpoints (the lower end is not bracketed)"  # fmt: skip
    else:
        ev_r |= {"from": rlo, "to": rhi or rtried[-1], "upper_end": "smallest tried budget below 0.07 at all three" if rhi else "none below 0.07 at all three: the largest tried"}  # fmt: skip
        rhi = rhi or rtried[-1]
        if knum(rhi) <= knum(rlo):
            failed["read_budgets"] = f"the two ends are out of order (from {rlo}, to {rhi}): the loss does not fall steadily with the budget"  # fmt: skip
        else:
            five = five_between(rlo, rhi)
            ev_r["spacing"] = five
            out["read_budgets"] = five["budgets"]
            if not five["budgets"]:
                failed["read_budgets"] = f"no five distinct nameable budgets between {rlo} and {rhi}"  # fmt: skip
    if out["read_budgets"]:
        known = [(math.log10(knum(k)), ravg[k]) for k in rtried if ravg[k] is not None]

        def interp(k):
            x = math.log10(knum(k))
            lo_, hi_ = [p for p in known if p[0] <= x], [p for p in known if p[0] >= x]
            if not lo_ or not hi_:
                return None
            (x0, y0), (x1, y1) = lo_[-1], hi_[0]
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)

        rows = [{"k": k, "tried": k in ravg and ravg[k] is not None, "mean_loss": rnd(ravg[k] if ravg.get(k) is not None else interp(k))}
                for k in out["read_budgets"]]  # fmt: skip
        ev_r["five"] = rows
        have = [r for r in rows if r["mean_loss"] is not None]
        meas = [r for r in have if r["tried"]]
        best = min(have, key=lambda r: abs(r["mean_loss"] - READ_MID)) if have else None
        if best is None or not meas:
            failed["read_primary"] = "none of the five reading budgets has a loss at all three checkpoints"  # fmt: skip
        elif best["tried"]:
            out["read_primary"] = best["k"]
        else:
            near = min(meas, key=lambda r: abs(r["mean_loss"] - READ_MID))
            ev_r["primary_candidates"] = {"nearest_tried": near, "nearest_by_interpolation": best}
            failed["read_primary"] = (f"of the five, the tried budget nearest 0.35 is {near['k']} (mean loss {near['mean_loss']}), but {best['k']}, which was "
                                      f"not tried, may be nearer (interpolated {best['mean_loss']}); a person decides, or it is run on the three checkpoints first")  # fmt: skip
    elif "read_budgets" in failed:
        failed["read_primary"] = "the five reading budgets are not fixed"

    # ---- share of misplaced examples, at the whole rank-1 adapter (amendment 3; fallback: amendment 1)
    by_share: dict = {}
    for r in rj:
        want = out["lr"].get(str(r["k"]))
        if r["k"] == SHARE_K and (default_lr(r["k"], r["lr"]) if want is None else lr_tag(want) == lr_tag(r["lr"])):  # fmt: skip
            by_share.setdefault(r["share"], {})[r["checkpoint"]] = r.get("read") or {}
    ev_s, ok, within, two = {}, {}, {}, {}
    for s in sorted(by_share):
        rows = {}
        for ck in ckpts:
            a, z = by_share[s].get(ck) or {}, (by_share.get(0) or {}).get(ck) or {}
            bal, bal0, called = val(a.get("bal_acc")), val(z.get("bal_acc")), a.get("called") or {}
            rows[ck] = {"mis_few_called": called.get("mis_few"), "mis_match_called": called.get("mis_match"), "bal_acc": bal,
                        "bal_acc_at_0": bal0, "fall": rnd(bal0 - bal) if None not in (bal, bal0) else None,
                        "bal_acc_mix": val(a.get("bal_acc_mix")),
                        "auroc": a.get("auroc"), "auroc_fall": rnd(z["auroc"] - a["auroc"]) if None not in (a.get("auroc"), z.get("auroc")) else None}  # fmt: skip
        vals = list(rows.values())
        within[s] = tri([r["fall"] for r in vals], lambda v: v < FALL_MAX)
        under = tri([r[x] for r in vals for x in ("mis_few_called", "mis_match_called")], lambda v: v < CALLED_MAX)  # fmt: skip
        ok[s] = False if False in (within[s], under) else None if None in (within[s], under) else True  # fmt: skip
        two[s] = mean([mean([r["mis_few_called"], r["mis_match_called"]]) for r in vals])
        ev_s[str(s)] = {"qualifies": ok[s], "within_2_points": within[s], "both_called_under_10": under,
                        "mean_of_the_two_called": rnd(two[s], 3), "checkpoints": rows}  # fmt: skip
    out["share_by"] = None
    first = next((s for s in sorted(ok) if ok[s] is not False), None)
    old = any(r["mis_few_called"] is not None and r["mis_match_called"] is None for v in ev_s.values() for r in v["checkpoints"].values())  # fmt: skip
    cannot = ("the records have no matched misplaced examples (first version of the reading data)" if old
              else "records missing at a checkpoint, or no 0% run to compare with")  # fmt: skip
    if not ok:
        failed["share"] = "no reading job at the whole rank-1 adapter is in stats.json"
    elif first is not None and ok[first] is None:
        failed["share"] = f"share {first}% cannot be judged ({cannot})"
    elif first is not None:
        out["share"], out["share_by"] = first, "rule"
        if any(r["auroc_fall"] is not None and r["auroc_fall"] >= FALL_MAX for r in ev_s[str(first)]["checkpoints"].values()):  # fmt: skip
            notes.append(f"share: {first}% qualifies on balanced accuracy, but the AUROC of normal detection falls by 2 points or more at a checkpoint")  # fmt: skip
    elif any(within[s] is None or two[s] is None for s in ok):
        failed["share"] = f"no share passes so far, and the fallback cannot be applied ({cannot})"
    else:  # every share judged, none passes: amendment 1
        cand = [s for s in sorted(ok) if within[s]]
        if cand:
            out["share"], out["share_by"] = (
                min(cand, key=lambda s: (two[s], s)),
                "fallback (amendment 1)",
            )
            notes.append(f"share: THE RULE FAILED, no share tried passes it. By amendment 1 the share is {out['share']}%: among the shares whose normal detection is "
                         f"within 2 points of the 0% run ({', '.join(f'{s}%' for s in cand)}) it has the lowest mean of the two called shares "
                         f"({', '.join(f'{s}%: {two[s]:.1f}' for s in cand)})")  # fmt: skip
        else:
            failed["share"] = "no share passes the rule and none is within 2 points of the 0% run: the owner decides"  # fmt: skip

    # ---- other shares at other budgets: for information, no rule uses them
    ev_o = {}
    for s in sorted({r["share"] for r in rj} - {share}):
        e = read_numbers(trained, mark, s, ckpts)
        ks = [k for k in e["tried"] if k != SHARE_K]
        if ks:
            ev_o[str(s)] = {"budgets": ks, "note": "for information: no rule uses these",
                            **{x: {str(k): e[x][str(k)] for k in ks} for x in ("loss", "loss_mix_v1", "mean_loss", "mean_loss_mix_v1", "mean_bal_acc", "mean_bal_acc_mix", "mean_called")}}  # fmt: skip
    out["decided"] = {"write": None not in (out["mark"], out["write_budgets"], out["write_primary"]) and "lr" not in failed,
                      "read": None not in (out["read_budgets"], out["read_primary"], out["share"])}  # fmt: skip

    # ---- the other marks that were run (no rule uses them; the fallback's numbers are here)
    other = {}
    for m in sorted({r["mark"] for r in trained if r["objective"] in ("write", "read") and r["mark"] != mark}):  # fmt: skip
        w, r = write_numbers(trained, base, m, ckpts), read_numbers(trained, m, share, ckpts)
        other[m] = {"write": w if w["tried"] else None, "read": r if r["tried"] else None}

    return {**out, "failed": failed, "notes": notes, "rules": RULES, "checkpoints": list(ckpts), "seed": seed, "calibration_share": share,
            "stats": {"built": S.get("built"), "runs": S.get("runs"), "n_jobs_used": len(jobs)},
            "evidence": {"write": ev_w, "read": ev_r, "share": ev_s, "read_other_shares": ev_o, "other_marks": other}}  # fmt: skip


def table(C: dict) -> None:
    ck, E = C["checkpoints"], C["evidence"]

    def f(x, nd=3):
        return "." if x is None else format(x, f".{nd}f")

    def head(ks, w=13):
        return f"{'checkpoint':24s}" + "".join(f"{k!s:>{w}}" for k in ks)

    w = E["write"]
    print("\nWriting, rule A: extra loss per place against the control, nats (share of the before-training value)")  # fmt: skip
    print(head(["before", *w["tried"]], 17))
    for c in ck:
        print(f"{c:24s}{f(w['before'].get(c)):>17}" + "".join(
            f"{f(w['extra_nats'][str(k)][c]) + ' (' + ('.' if w['share_of_before'][str(k)][c] is None else format(w['share_of_before'][str(k)][c], '.0%')) + ')':>17}" for k in w["tried"]))  # fmt: skip
    print(f"{'mean':24s}{f(None if w['half_of_mean_before'] is None else 2 * w['half_of_mean_before']):>17}"
          + "".join(f"{f(w['mean_extra_nats'][str(k)]):>17}" for k in w["tried"]))  # fmt: skip
    print(f"{'under 90% at all three':24s}{'':>17}" + "".join(f"{'yes' if w['under_90pct_at_all'][str(k)] else 'no':>17}" for k in w["tried"]))  # fmt: skip
    print(f"half of the mean before-training value: {f(w['half_of_mean_before'])}")
    for side in ("write", "control"):
        for k, v in w["learning_rate"][side].items():
            if "val_final_mean" in v:
                print(f"  {side} {k}: learning rate {v['lr']} ({v['rule']}; mean final validation loss {v['val_final_mean']})")  # fmt: skip
    r = E["read"]
    print(f"\nReading, rule A, {r['share']}% misplaced examples: loss of the answer on the test mix (wm 1/2, plain, a few misplaced, "
          "matched misplaced 1/6 each), nats (0.69 = chance)")  # fmt: skip
    print(head(r["tried"]))
    for c in ck:
        print(f"{c:24s}" + "".join(f"{f(r['loss'][str(k)][c]):>13}" for k in r["tried"]))
    print(f"{'mean':24s}" + "".join(f"{f(r['mean_loss'][str(k)]):>13}" for k in r["tried"]))
    print(f"{'above 0.62 at all three':24s}" + "".join(f"{'yes' if r['above_0.62_at_all'][str(k)] else 'no':>13}" for k in r["tried"]))  # fmt: skip
    print(f"{'below 0.07 at all three':24s}" + "".join(f"{'yes' if r['below_0.07_at_all'][str(k)] else 'no':>13}" for k in r["tried"]))  # fmt: skip
    print(f"{'mean on the first mix':24s}" + "".join(f"{f(r['mean_loss_mix_v1'][str(k)]):>13}" for k in r["tried"]) + "   (no rule uses it)")  # fmt: skip
    print(f"{'bal. accuracy, mix':24s}" + "".join(f"{f(r['mean_bal_acc_mix'][str(k)], 1):>13}" for k in r["tried"]))  # fmt: skip
    for kd in dict.fromkeys(kd for v in r["mean_called"].values() for kd in v):
        print(f"{'called wm: ' + kd:24s}" + "".join(f"{f(r['mean_called'][str(k)].get(kd), 1):>13}" for k in r["tried"]))  # fmt: skip
    if r["first_version"]:
        print("  (records made with the first version of the reading data have no headline loss; they show on the first mix only)")  # fmt: skip
    if r.get("spacing"):
        print(f"even in log from {r['from']} to {r['to']}: {r['spacing']['exact']} -> {r['spacing']['budgets']} ({r['spacing']['rounding']})")  # fmt: skip
    if r.get("five"):
        print("mean loss at the five: " + ", ".join(f"{x['k']}: {f(x['mean_loss'])}{'' if x['tried'] else ' (interpolated, not tried)'}" for x in r["five"]))  # fmt: skip
    for sh, o in E.get("read_other_shares", {}).items():  # no rule uses these
        print(f"\nFor information (no rule uses it), reading with {sh}% misplaced examples beside {r['share']}% at the same budgets, means of the three checkpoints:")  # fmt: skip
        for k in o["budgets"]:
            c15, co = r["mean_called"].get(str(k), {}), o["mean_called"][str(k)]
            print(f"  {k!s:>8}: loss {f(r['mean_loss'].get(str(k)))} -> {f(o['mean_loss'][str(k)])}; a few misplaced called wm {f(c15.get('mis_few'), 1)} -> {f(co.get('mis_few'), 1)}%; "
                  f"matched misplaced called wm {f(c15.get('mis_match'), 1)} -> {f(co.get('mis_match'), 1)}%; balanced accuracy on the mix "
                  f"{f(r['mean_bal_acc_mix'].get(str(k)), 1)} -> {f(o['mean_bal_acc_mix'][str(k)], 1)}")  # fmt: skip
    print("\nShare of misplaced examples, whole rank-1 adapter: a few misplaced called watermark, % / matched misplaced called watermark, % / "
          "normal detection, balanced accuracy % / its fall against 0%, points")  # fmt: skip
    print(head([f"{s}%" for s in E["share"]], 32) + "")
    for c in ck:
        print(f"{c:24s}" + "".join(f"{' / '.join(f(v['checkpoints'][c][x], 1) for x in ('mis_few_called', 'mis_match_called', 'bal_acc', 'fall')):>32}"
                                   for v in E["share"].values()))  # fmt: skip
    print(f"{'passes the rule':24s}" + "".join(f"{ {True: 'yes', False: 'no', None: 'cannot be judged'}[v['qualifies']]:>32}" for v in E["share"].values()))  # fmt: skip
    print(f"{'mean of the two called':24s}" + "".join(f"{f(v['mean_of_the_two_called'], 1):>32}" for v in E["share"].values()))  # fmt: skip
    for m, o in E.get("other_marks", {}).items():  # no rule uses these
        if o["write"]:
            w = o["write"]
            print(f"\nAlso run, writing {m}: extra loss per place, mean of the three checkpoints, nats (mean share of the before-training value; "
                  f"before: {f(None if w['half_of_mean_before'] is None else 2 * w['half_of_mean_before'])})")  # fmt: skip
            print("  " + ", ".join(f"{k}: {f(w['mean_extra_nats'][str(k)])} ({'.' if w['mean_share_of_before'][str(k)] is None else format(w['mean_share_of_before'][str(k)], '.0%')})"
                                   for k in w["tried"]))  # fmt: skip
        if o["read"]:
            print(
                f"\nAlso run, reading {m}: loss of the answer, mean of the three checkpoints, nats"
            )
            print("  " + ", ".join(f"{k}: {f(o['read']['mean_loss'][str(k)])}" for k in o["read"]["tried"]))  # fmt: skip
    t = C["too_hard"]
    print("\nDecisions")
    print(f"  mark            {C['mark']}" + (f"   (proposal: {C['mark_proposal']})" if C.get("mark_proposal") else ""))  # fmt: skip
    print(f"  too_hard        {t['value']}   (lowest share of the before-training value: "
          + ", ".join(f"{c} {'.' if v is None else format(v['share_of_before'], '.0%') + ' at ' + str(v['k'])}" for c, v in t["lowest_share_of_before"].items()) + ")")  # fmt: skip
    for k in ("write_budgets", "write_primary", "lr_chosen", "lr", "read_budgets", "read_primary", "share", "share_by", "decided"):  # fmt: skip
        print(f"  {k:15s} {C[k]}")
    for k, why in C["failed"].items():
        print(f"  ! {k}: {why}")
    for x in C["notes"]:
        print(f"  note: {x}")


# ----------------------------------------------------------------------------- self-test


def _stats(write: dict, control_val: dict, before: list, read: dict, shares: dict, write_val: dict | None = None, first_version: bool = False) -> dict:  # fmt: skip
    """A stats.json with only what `decide` reads. write: {(k, lr): [extra at the three
    checkpoints] or {control lr tag: [...]} (the entry at the job's own rate is its `extra_nats`,
    null if the control was not run at that rate)}; read: {k: [loss x 3]}; shares: {share: ([mis_few
    called x 3], [balanced accuracy x 3], [mis_match called x 3] (1% if left out))}; *_val: {(k, lr):
    final validation loss}. first_version: the reading records as made with the first version of the
    reading data (no mis_match, so no headline loss)."""

    def reading(loss, few, bal, match=1.0):
        r = {"loss": {"v": loss}, "loss_full": {"v": loss + 0.01}, "loss_mix_v1": {"v": loss + 0.02}, "bal_acc": {"v": bal},
             "bal_acc_mix": {"v": bal - 1}, "auroc": 99.0, "called": {"mis_few": few, "mis_match": match}}  # fmt: skip
        if first_version:
            r |= {"loss": None, "loss_full": None, "bal_acc_mix": None, "called": {"mis_few": few}}
        return r

    jobs = []
    for i, ck in enumerate(CAL):
        jobs.append({"checkpoint": ck, "objective": "base", "mark": "none", "k": 0, "seed": 0, "lr": 0.0, "share": None,
                     "marks": {MARK: {"write": {"extra_nats": {"v": before[i]}}}}})  # fmt: skip
        for (k, lr), v in write.items():
            w = {"extra_nats": {"v": v[i]}} if isinstance(v, list) else {"extra_nats": {"v": v[lr_tag(lr)][i]} if lr_tag(lr) in v else None,
                                                                         "vs_control_lr": {t: {"extra_nats": {"v": x[i]}} for t, x in v.items()}}  # fmt: skip
            jobs.append({"checkpoint": ck, "objective": "write", "mark": MARK, "k": k, "seed": 0, "lr": lr, "share": None, "write": w,
                         "val_final": (write_val or {}).get((k, lr), 2.0)})  # fmt: skip
        for (k, lr), v in control_val.items():
            jobs.append({"checkpoint": ck, "objective": "control", "mark": "none", "k": k, "seed": 0, "lr": lr, "share": None, "val_final": v})  # fmt: skip
        for k, v in read.items():
            lr = 3e-4 if k in NAMED_K else 3 / math.sqrt(k)
            jobs.append({"checkpoint": ck, "objective": "read", "mark": MARK, "k": k, "seed": 0, "lr": lr, "share": SHARE,
                         "read": reading(v[i], *(x[i] for x in shares[SHARE]))})  # fmt: skip
        for s, x in shares.items():
            if s != SHARE:
                jobs.append({"checkpoint": ck, "objective": "read", "mark": MARK, "k": "full", "seed": 0, "lr": 3e-4, "share": s,
                             "read": reading(0.01, *(y[i] for y in x))})  # fmt: skip
    jobs.append({"checkpoint": CAL[0], "objective": "write", "mark": MARK, "k": 10_000, "seed": 1, "lr": 0.03, "share": None, "write": {"extra_nats": {"v": 0.0}}})  # fmt: skip
    jobs.append({"checkpoint": "o3-7b-base", "objective": "write", "mark": MARK, "k": 10_000, "seed": 0, "lr": 0.03, "share": None, "write": {"extra_nats": {"v": 0.0}}})  # fmt: skip
    return {"jobs": jobs}


def selftest(tmp: Path | None = None) -> None:
    def lr(k):
        return 3e-4 if k in NAMED_K else 3 / math.sqrt(k)

    ctl = {(k, lr(k)): 2.0 for k in (10_000, 100_000, "full", "r8")} | {("r64", 3e-4): 2.0, ("r64", 1e-4): 2.2}  # fmt: skip
    # 1. everything can be decided. Before training 8, 9, 10 nats per place (half of the mean 4.5).
    write = {(10_000, lr(10_000)): [7.0, 8.0, 8.9],  # 88%, 89%, 89% of before: the lower end
             (100_000, lr(100_000)): [6.0, 6.5, 7.0], ("full", 3e-4): [4.5, 5.0, 5.5],  # mean 5.0: nearest 4.5
             ("r8", 3e-4): [3.0, 3.2, 3.5],  # 3.0 < 4: under half at the first checkpoint
             ("r64", 3e-4): [9.0, 9.0, 9.0],  # higher validation loss of the writing job: not used
             ("r64", 1e-4): {"0.0003": [5.0, 5.0, 5.0], "0.0001": [2.0, 2.0, 2.0]}}  # the control at the same rate counts  # fmt: skip
    read = {300: [0.69, 0.68, 0.66], 3000: [0.5, 0.3, 0.2], 30_000: [0.05, 0.04, 0.06], "full": [0.01, 0.01, 0.02]}  # fmt: skip
    shares = {0: ([30.0, 25.0, 40.0], [99.0, 99.0, 99.0]), 15: ([5.0, 6.0, 4.0], [98.5, 98.0, 97.5]), 33: ([1.0, 1.0, 1.0], [96.0, 96.0, 96.0])}  # fmt: skip
    C = decide(_stats(write, ctl, [8.0, 9.0, 10.0], read, shares, {("r64", 3e-4): 2.5, ("r64", 1e-4): 2.4}))  # fmt: skip
    assert C["write_budgets"] == [10_000, 100_000, "full", "r8", "r64"], C["write_budgets"]
    assert C["write_primary"] == "full" and C["mark"] == "verb" and C["too_hard"]["value"] is False, C  # fmt: skip
    assert any("smallest budget tried (10000)" in x and "89%" in x for x in C["notes"]), C["notes"]
    # r64 was run at two rates: writing's validation loss (2.4 at 1e-4, 2.5 at 3e-4) chooses 1e-4 for
    # both sides, although the control's own validation loss is lower at 3e-4 (2.0 against 2.2)
    lrs = C["evidence"]["write"]["learning_rate"]
    assert lrs["write"]["r64"]["lr"] == "0.0001" and lrs["control"]["r64"]["lr"] == "0.0001", lrs
    assert "chosen for writing" in lrs["control"]["r64"]["rule"] and lrs["control"]["r64"]["not_run_at"] == []  # fmt: skip
    assert lrs["control"]["r64"]["val_final_mean"] == {"0.0003": 2.0, "0.0001": 2.2}, lrs["control"]["r64"]  # fmt: skip
    assert C["evidence"]["write"]["extra_nats"]["r64"][CAL[0]] == 2.0  # 1e-4 adapter, 1e-4 control
    assert C["evidence"]["write"]["extra_nats"]["10000"][CAL[0]] == 7.0  # seed 1, other checkpoints: unused  # fmt: skip
    assert C["read_budgets"] == [300, 1000, 3000, 10_000, 30_000], C["read_budgets"]
    assert C["read_primary"] == 3000 and C["share"] == 15, (C["read_primary"], C["share"])
    assert C["lr"] == {"r64": 1e-4} and C["lr_chosen"] == {"r64": 1e-4} and not C["failed"], (C["lr"], C["failed"])  # fmt: skip
    assert C["share_by"] == "rule" and C["decided"] == {"write": True, "read": True}, (C["share_by"], C["decided"])  # fmt: skip
    e = C["evidence"]["share"][
        "15"
    ]  # a few misplaced 5, 6, 4% and matched misplaced 1% called watermark
    assert (
        e["both_called_under_10"] and e["within_2_points"] and e["mean_of_the_two_called"] == 3.0
    ), e
    # writing better at 3e-4, the control at 1e-4: the default for both, nothing for the driver to change
    Cb = decide(_stats(write | {("r64", 1e-4): [9.0, 9.0, 9.0]}, ctl | {("r64", 3e-4): 2.2, ("r64", 1e-4): 2.0},
                       [8.0, 9.0, 10.0], read, shares, {("r64", 3e-4): 2.4, ("r64", 1e-4): 2.5}))  # fmt: skip
    assert Cb["lr"] == {} and Cb["lr_chosen"] == {"r64": 3e-4} and not Cb["failed"], (Cb["lr"], Cb["failed"])  # fmt: skip
    assert Cb["evidence"]["write"]["learning_rate"]["control"]["r64"]["lr"] == "0.0003"
    # the control was not run at the rate chosen for writing: the one failure of this rule
    Cb = decide(_stats(write | {("r64", 1e-4): {"0.0003": [5.0, 5.0, 5.0]}}, {k: v for k, v in ctl.items() if k != ("r64", 1e-4)},
                       [8.0, 9.0, 10.0], read, shares, {("r64", 3e-4): 2.5, ("r64", 1e-4): 2.4}))  # fmt: skip
    assert "control was not run at the chosen rate 0.0001" in Cb["failed"]["lr"] and Cb["lr"] == {"r64": 1e-4}, Cb["failed"]  # fmt: skip
    assert Cb["evidence"]["write"]["extra_nats"]["r64"] == dict.fromkeys(CAL) and Cb["write_primary"] is None  # fmt: skip
    S = _stats(write, ctl, [8.0, 9.0, 10.0], read, shares, {("r64", 3e-4): 2.5, ("r64", 1e-4): 2.4})  # fmt: skip
    for i, ck in enumerate(CAL):  # the fallback mark at one budget: reported, used by no rule
        S["jobs"].append({"checkpoint": ck, "objective": "write", "mark": "verb1", "k": "full", "seed": 0, "lr": 3e-4, "share": None,
                          "write": {"extra_nats": {"v": 1.0 + i}}, "val_final": 2.0})  # fmt: skip
        next(r for r in S["jobs"] if r["checkpoint"] == ck and r["objective"] == "base")["marks"]["verb1"] = {"write": {"extra_nats": {"v": 4.0}}}  # fmt: skip
    C2 = decide(S)
    same = ("mark", "write_budgets", "write_primary", "read_budgets", "read_primary", "share", "too_hard", "failed")  # fmt: skip
    assert all(C2[k] == C[k] for k in same)
    o = C2["evidence"]["other_marks"]["verb1"]
    assert o["read"] is None and o["write"]["mean_extra_nats"] == {"full": 2.0} and o["write"]["mean_share_of_before"] == {"full": 0.5}  # fmt: skip
    table(C2)

    # 2. the lower writing budget misses 90% at one checkpoint: four tried budgets left, no guess
    w2 = write | {(10_000, lr(10_000)): [7.0, 8.0, 9.5]}
    C = decide(_stats(w2, ctl, [8.0, 9.0, 10.0], read, shares, {("r64", 3e-4): 2.5, ("r64", 1e-4): 2.4}))  # fmt: skip
    assert C["write_budgets"] is None and C["write_primary"] is None and "only 4 tried" in C["failed"]["write_budgets"]  # fmt: skip
    assert C["evidence"]["write"]["from"] == 100_000 and C["mark"] == "verb"

    # 3. rule A too hard: nothing under half anywhere (all records there)
    w3 = {k: [6.0, 6.0, 6.0] for k in write if k != ("r64", 1e-4)} | {("r64", 1e-4): {"0.0003": [5.0, 5.0, 5.0], "0.0001": [5.0, 5.0, 5.5]}}  # fmt: skip
    C = decide(_stats(w3, ctl, [8.0, 9.0, 10.0], read, shares, {("r64", 3e-4): 2.5, ("r64", 1e-4): 2.4}))  # fmt: skip
    assert C["too_hard"]["value"] is True and C["mark"] is None and C["mark_proposal"] == "verb1"
    assert C["write_budgets"] == [10_000, 100_000, "full", "r8", "r64"] and C["write_primary"] == "r64"  # fmt: skip
    assert C["too_hard"]["lowest_share_of_before"][CAL[2]] == {"share_of_before": 0.55, "k": "r64"}

    # 4. reading: the lower end is not bracketed. No share passes (0%: 30% of a few misplaced called
    # watermark; 15%: 12% at one checkpoint; 33%: normal detection 3 points down at one checkpoint),
    # so amendment 1 applies: of 0% and 15% (within 2 points), 15% has the lower mean of the two
    r4 = read | {300: [0.69, 0.60, 0.66]}
    s4 = {0: ([30.0, 25.0, 40.0], [99.0, 99.0, 99.0], [50.0, 50.0, 50.0]), 15: ([5.0, 12.0, 4.0], [98.5, 98.0, 97.5]),
          33: ([1.0, 1.0, 1.0], [96.0, 98.0, 98.0])}  # fmt: skip
    C = decide(_stats(write, ctl, [8.0, 9.0, 10.0], r4, s4))
    assert C["read_budgets"] is None and C["read_primary"] is None and set(C["failed"]) == {"read_budgets", "read_primary"}, C["failed"]  # fmt: skip
    assert C["share"] == 15 and C["share_by"] == "fallback (amendment 1)" and any("THE RULE FAILED" in x for x in C["notes"]), (C["share"], C["notes"])  # fmt: skip
    assert C["evidence"]["share"]["33"]["checkpoints"][CAL[0]]["fall"] == 3.0
    assert (
        C["evidence"]["share"]["15"]["mean_of_the_two_called"] == 4.0
    )  # (5 + 12 + 4) / 3 = 7 and 1
    # 4b. matched misplaced tokens called watermark too often at 15% and at 33%: the rule fails on it
    # alone; of 0%, 15%, 33% (all within 2 points) 33% has the lowest mean of the two: (1 + 11) / 2
    sb = {0: ([30.0, 25.0, 40.0], [99.0, 99.0, 99.0], [50.0, 50.0, 50.0]), 15: ([5.0, 6.0, 4.0], [98.5, 98.0, 97.5], [9.0, 30.0, 9.0]),
          33: ([1.0, 1.0, 1.0], [98.0, 98.0, 98.0], [11.0, 11.0, 11.0])}  # fmt: skip
    C = decide(_stats(write, ctl, [8.0, 9.0, 10.0], read, sb))
    assert C["evidence"]["share"]["15"]["both_called_under_10"] is False and C["evidence"]["share"]["15"]["within_2_points"] is True  # fmt: skip
    assert C["share"] == 33 and C["share_by"] == "fallback (amendment 1)" and "share" not in C["failed"], (C["share"], C["failed"])  # fmt: skip
    # 4c. the same with 33% passing: the rule picks it, no fallback
    C = decide(_stats(write, ctl, [8.0, 9.0, 10.0], read, sb | {33: ([1.0, 1.0, 1.0], [98.0, 98.0, 98.0], [9.0, 9.0, 9.0])}))  # fmt: skip
    assert C["share"] == 33 and C["share_by"] == "rule"
    # 4d. share-33 runs at 3,000 and 30,000: shown beside the share-15 runs, used by no rule
    S = _stats(write, ctl, [8.0, 9.0, 10.0], read, shares)
    for i, ck in enumerate(CAL):
        for k in (3000, 30_000):
            S["jobs"].append({"checkpoint": ck, "objective": "read", "mark": MARK, "k": k, "seed": 0, "lr": 3 / math.sqrt(k), "share": 33,
                              "read": {"loss": {"v": 0.2 + i / 10}, "loss_mix_v1": {"v": 0.1}, "bal_acc": {"v": 90.0}, "bal_acc_mix": {"v": 80.0},
                                       "auroc": 95.0, "called": {"mis_few": 2.0, "mis_match": 4.0 + i}}})  # fmt: skip
    C, C0 = decide(S), decide(_stats(write, ctl, [8.0, 9.0, 10.0], read, shares))
    o = C["evidence"]["read_other_shares"]["33"]
    assert o["budgets"] == [3000, 30_000] and o["mean_loss"] == {"3000": 0.3, "30000": 0.3} and o["mean_called"]["3000"] == {"mis_few": 2.0, "mis_match": 5.0}, o  # fmt: skip
    assert all(C[k] == C0[k] for k in ("read_budgets", "read_primary", "share", "share_by", "failed")) and C0["evidence"]["read_other_shares"] == {}  # fmt: skip
    table(C)

    # 5. reading: nothing below 0.07 (upper end = the largest tried); the budget nearest 0.35 was not tried
    r5 = {300: [0.69, 0.69, 0.69], 3000: [0.68, 0.67, 0.66], 30_000: [0.5, 0.5, 0.5], "full": [0.1, 0.1, 0.1]}  # fmt: skip
    C = decide(_stats(write, ctl, [8.0, 9.0, 10.0], r5, shares))
    assert C["evidence"]["read"]["from"] == 3000 and C["evidence"]["read"]["to"] == "full"
    assert C["read_budgets"] == [3000, 13_000, 56_000, 240_000, "full"], C[
        "read_budgets"
    ]  # exact: 12,970; 56,090; 242,500
    assert C["read_primary"] is None and "56000" in C["failed"]["read_primary"], C[
        "failed"
    ]  # interpolated 0.43
    assert (
        C["evidence"]["read"]["primary_candidates"]["nearest_tried"]["k"] == "full"
    )  # 0.10; 3,000 has 0.67

    # 6. a partly finished calibration: nulls and reasons, no crash
    S = _stats(write, ctl, [8.0, 9.0, 10.0], read, shares)
    S["jobs"] = [r for r in S["jobs"] if not (r["checkpoint"] == CAL[2] and r["objective"] in ("write", "base"))]  # fmt: skip
    C = decide(S)
    assert C["write_budgets"] is None and C["too_hard"]["value"] is False and C["read_primary"] == 3000  # fmt: skip
    assert "no rate has a writing validation loss at every checkpoint" in C["failed"]["lr"] and C["lr"] == {}, C["failed"]  # fmt: skip
    C = decide({"jobs": []})
    assert all(C[k] is None for k in ("mark", "write_budgets", "write_primary", "read_budgets", "read_primary", "share"))  # fmt: skip
    assert C["too_hard"]["value"] is None and len(C["failed"]) == 7, C["failed"]
    assert most_even([10, 100, 300, 1000, 10_000, 100_000, 1_000_000]) == [10, 300, 10_000, 100_000, 1_000_000]  # fmt: skip

    # 6a. the writing side alone. No reading record at all; reading records of the first version of
    # the reading data (no headline loss, no matched misplaced examples); reading records incomplete.
    # Each time the writing decisions are those of scenario 1 and the reading fields are null with a reason
    wv = {("r64", 3e-4): 2.5, ("r64", 1e-4): 2.4}
    C1 = decide(_stats(write, ctl, [8.0, 9.0, 10.0], read, shares, wv))
    S = _stats(write, ctl, [8.0, 9.0, 10.0], read, shares, wv)
    S["jobs"] = [r for r in S["jobs"] if not (r["objective"] == "read" and r["checkpoint"] == CAL[1] and r["k"] == 3000)]  # fmt: skip
    for what, C in (("absent", decide(_stats(write, ctl, [8.0, 9.0, 10.0], {}, {}, wv))),
                    ("first version", decide(_stats(write, ctl, [8.0, 9.0, 10.0], read, shares, wv, first_version=True))),
                    ("incomplete", decide(S))):  # fmt: skip
        assert all(
            C[k] == C1[k]
            for k in ("mark", "write_budgets", "write_primary", "lr", "lr_chosen", "too_hard")
        ), what
        assert C["read_budgets"] is None and C["read_primary"] is None and C["decided"] == {"write": True, "read": False}, (what, C["decided"])  # fmt: skip
        assert {"read_budgets", "read_primary"} <= set(C["failed"]) <= {"read_budgets", "read_primary", "share"}, (what, C["failed"])  # fmt: skip
        if what == "first version":
            assert "first version" in C["failed"]["read_budgets"] and "all of them" in C["failed"]["read_budgets"], C["failed"]  # fmt: skip
            assert C["share"] is None and "no matched misplaced examples" in C["failed"]["share"], C["failed"]  # fmt: skip
            assert C["evidence"]["read"]["mean_loss_mix_v1"]["300"] == round((0.69 + 0.68 + 0.66) / 3 + 0.02, 6)  # fmt: skip
            table(C)
        elif what == "incomplete":
            assert "not there: 3000 at " + CAL[1] in C["failed"]["read_budgets"] and C["share"] == 15, C["failed"]  # fmt: skip
        else:
            assert C["share"] is None and "share" in C["failed"]

    # 6b. the grid as amendments 2 and 3 extended it: seven writing budgets, eight reading budgets
    w7 = {(1000, lr(1000)): [7.9, 8.9, 9.9], (3000, lr(3000)): [7.0, 8.0, 8.9], (10_000, lr(10_000)): [3.6, 4.0, 4.4],
          (100_000, lr(100_000)): [3.0, 3.0, 3.0], ("full", 3e-4): [2.0, 2.0, 2.0], ("r8", 3e-4): [1.5, 1.5, 1.5],
          ("r64", 3e-4): [1.0, 1.0, 1.0], ("r64", 1e-4): [1.2, 1.2, 1.2]}  # fmt: skip
    c7 = ctl | {(1000, lr(1000)): 2.0, (3000, lr(3000)): 2.0}
    r7 = {30: [0.69, 0.68, 0.66], 100: [0.60, 0.65, 0.66], 300: [0.4, 0.3, 0.35], 1000: [0.1, 0.1, 0.1],
          3000: [0.01, 0.01, 0.06], 30_000: [0.01, 0.01, 0.01], "full": [0.01, 0.01, 0.01], "r8": [0.01, 0.01, 0.01]}  # fmt: skip
    C = decide(_stats(w7, c7, [8.0, 9.0, 10.0], r7, shares, {("r64", 3e-4): 2.4, ("r64", 1e-4): 2.5}))  # fmt: skip
    # 1,000 is at 99% of before; 3,000 is the first under 90% at all three. Six tried from 3,000 up, in
    # log10 3.48, 4, 5, 6.02, 6.92, 7.83: the five most even drop 10,000 (steps 1.52, 1.02, 0.90, 0.90)
    assert C["evidence"]["write"]["from"] == 3000 and C["write_budgets"] == [3000, 100_000, "full", "r8", "r64"], C["write_budgets"]  # fmt: skip
    # of the five, 100,000 (3.0) is nearest 4.5; 10,000 (4.0) is nearer but was left out: a note says so
    assert C["write_primary"] == 100_000 and any("10000 (mean extra loss 4.000) is nearer half" in x for x in C["notes"]), C["notes"]  # fmt: skip
    assert not any("smallest budget tried" in x for x in C["notes"]) and C["lr"] == {} and C["lr_chosen"] == {"r64": 3e-4}  # fmt: skip
    # reading: 30 is the largest above 0.62 at all three (100 is not), 3,000 the smallest below 0.07
    assert C["read_budgets"] == [30, 100, 300, 1000, 3000] and C["read_primary"] == 300 and not C["failed"], (C["read_budgets"], C["failed"])  # fmt: skip

    # 7. the handoff from e27_stats: the records of its self-test, scored by it, three checkpoints
    import shutil
    import tempfile

    from e27_stats import build_fixture, run

    root = Path(tempfile.mkdtemp(prefix="e27_calib_selftest_", dir=tmp))
    try:
        data, runs, ckpts = build_fixture(root)
        C = decide(run(runs, data, root / "stats.json", ckpts, quiet=True), ckpts=("ck0", "ck1", "ck2"))  # fmt: skip
    finally:
        shutil.rmtree(root)
    w, r = C["evidence"]["write"], C["evidence"]["read"]
    assert w["tried"] == [30, 100, 1000, "r64"] and w["before"] == {"ck0": 8.0, "ck1": 10.6667, "ck2": 13.3333}, w  # fmt: skip
    assert w["extra_nats"]["100"] == {"ck0": 1.4667, "ck1": 1.7333, "ck2": 2.0}, w["extra_nats"]
    assert w["extra_nats"]["r64"] == {
        "ck0": 0.8,
        "ck1": None,
        "ck2": None,
    }  # the control at the default rate
    assert (
        w["extra_nats"]["1000"]["ck0"] is None and w["under_90pct_at_all"]["100"] is True
    )  # no control at 1,000
    assert C["write_budgets"] is None and C["evidence"]["write"]["from"] == 100
    assert C["too_hard"]["value"] is False and C["mark"] == "verb"  # 1.47 of 8.0 at ck0
    assert r["tried"] == [300] and r["loss"]["300"]["ck1"] == round(-math.log(0.65), 4), r
    assert C["read_budgets"] is None and C["share"] is None and "share" in C["failed"]
    print("\nselftest passed: the made-up calibrations (the tables above are the first) and the handoff from e27_stats")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", nargs="?", default="run", choices=("run", "selftest"))
    ap.add_argument("--stats", type=Path, default=L.RES / "stats.json")
    ap.add_argument("--out", type=Path, default=L.RES / "calibration.json", help="a file, or an existing folder (calibration.json is put in it)")  # fmt: skip
    ap.add_argument("--tmp", type=Path, help="selftest: where its made-up records go (default: the system's temporary folder)")  # fmt: skip
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest(a.tmp)
    C = decide(json.loads(a.stats.read_text()))
    if a.out.is_dir():
        a.out = a.out / "calibration.json"
    ov = (
        a.out.parent / "calibration_overrides.json"
    )  # choices the rules leave to a person, with the reason
    if ov.exists():
        O = json.loads(ov.read_text())
        C["overrides"] = O
        for k, v in O.get("set", {}).items():
            C[k] = v
            C.get("failed", {}).pop(k, None)
        C["decided"] = {"write": C.get("write_primary") is not None, "read": C.get("read_primary") is not None and C.get("share") is not None}  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(C, indent=1))
    print(f"E27 calibration from {a.stats} (built {C['stats']['built']}; {C['stats']['n_jobs_used']} jobs at the three checkpoints) -> {a.out}")  # fmt: skip
    table(C)


if __name__ == "__main__":
    main()
