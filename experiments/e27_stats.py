"""E27 local scoring: the records of the remote jobs (data/e27_runs/<job_id>/) and the data files
(data/e27/) -> results/e27_wordsplit_olmo/stats.json and a short table. numpy only, no model runs.

    uv run experiments/e27_stats.py                              # everything finished so far
    uv run experiments/e27_stats.py --runs DIR --data DIR --out FILE_OR_FOLDER --checkpoints FILE
                                    --calibration FILE           # default: calibration.json, if there
    uv run experiments/e27_stats.py selftest                     # made-up records with known scores

Definitions: notes/e27_interface.md section 3 and notes/e27_design.md "Measures". Works on a partly
finished run: a job counts once its job.json says status "done"; a score that needs a record that is
not there (no control with the same k and seed, no published-checkpoint job) is null; a part of a
job that cannot be read is null and named in the job's `errors`.

stats.json
  jobs    one entry per finished job: the job fields and
          canon   loss on the test passages in ordinary tokens (nats per token) and its paired
                  difference from the published checkpoint (`d_base`, `d_base_pct`) and from the
                  control with the same k, seed and learning rate (`d_control`, `d_control_pct`)
          val     validation loss at the trainer's steps; `val_final` is the last one
          write   (writing jobs) see WRITE below
          read    (reading jobs) see READ below; `read_val` the same on the validation mix
          marks   (published checkpoint, objective "base") {mark: {write, read}} before any training
          score   the headline: write `extra_nats`, read `loss`
  base    per checkpoint: the published checkpoint's entry (`canon`, `marks`)
  cells   seed means per (checkpoint, objective, mark, k, share, learning rate): `mean` and, per
          measure, how many seeds it rests on (`n`). `seeds_used` = the seeds that have the
          headline score (write `extra_nats`, read `loss`, control the loss on ordinary text);
          `partial` is true where that is fewer than `seeds` (e.g. one seed lacks its control).
          Debugging jobs (capped rows, other steps or batch) are left out. `default_lr` marks the
          driver's rate (3 / sqrt(k); 3e-4 for "full", "r8", "r64"); `plan_lr` marks the rate the
          plan uses at that budget (see plan_lr below). k_half and trend use the `plan_lr` cells.
  plan_lr the learning rate per budget that k_half, trend and the printed table use: the rate
          calibration.json names for the budget (`lr`, `lr_chosen`) where there is one, else the
          driver's default. `source` is the calibration file read (null: none, all defaults),
          `by_budget` the rate of every budget that has cells.
  k_half  trained numbers needed to reach a score of 75 (reading: `bal_acc_mix` and `bal_acc`;
          writing: share of places written wholly at top-1), interpolated in log k.
  trend   per stage and budget: exact Spearman test of a measure against the order of the
          checkpoints (e26_report.spearman_exact); `p_greater` = a rise, `p_less` = a fall.
  bands   per mark: the word-frequency bands (see WRITE).
  length_baseline  per mark and share of misplaced examples, from the data files alone: the reader
          that only counts tokens. `threshold` = the smallest token count t at which "watermark iff
          the passage has at least t tokens" has its best balanced accuracy on the training file;
          `test` = per kind the share it calls watermark (%), and its `bal_acc` (wm against plain),
          `bal_acc_mix` (the headline mix) and `bal_acc_mix_v1` (the first mix).
  data_sha  the trainer's fingerprint of the data its jobs were made from -> number of (non-debugging)
          jobs; more than one fingerprint means jobs from different versions of the data are mixed.

WRITE (all on the test passages; "places" are the `sites` of the mark file)
  extra_nats        (loss of this adapter summed over `marked` - loss of the control with the same
                    k, seed and learning rate summed over the same passages' `canon`) / places
  extra_pct         100 x (the same ratio of sums - 1)
  extra_untr_*      the same against the published checkpoint on `canon`
  site_nats         mean over places of the loss summed over the place's tokens
  site_p            mean over places of the probability of writing the whole place, in percent
  site_top1         share of places whose every token is the top prediction, in percent
  away_pct          loss on `canon` outside `csites`, this adapter against the control, in percent
  extra_at_nats     the part of extra_nats at the places: (loss over the place's tokens in `marked`
                    - the control's loss over the same word's tokens in `canon`), mean over places
  extra_rest_nats   extra_nats - extra_at_nats (everything outside the places)
  by_freq           extra_at_nats in three bands of how often the cut word occurs in the train
                    passages (rare / middle / common thirds of the test places). A word is its run
                    of ordinary tokens (so case and a leading space count); its count is the
                    number of times that run occurs in the train passages' `canon`.
  vs_control_lr     where a control with another learning rate exists: extra_nats, extra_pct and
                    away_pct against each control, by learning rate
  For the published checkpoint both sides are the published checkpoint and away_pct is null.

READ (yes, no = stored log-probabilities of " Yes" and " No"; called watermark iff yes > no)
  loss              the answer's cross-entropy between the two answers (as E26's ease script: 0.69
                    is chance), on the mix wm 1/2, plain 1/6, mis_few 1/6, mis_match 1/6 (design
                    note, amendment 3). Null for a record made with the first version of the
                    reading data, which has no `mis_match` examples.
  loss_full         the same over the whole vocabulary (-yes or -no; the training objective)
  loss_mix_v1, loss_full_mix_v1   the two on the first mix: wm 1/2, plain 1/4, mis_few 1/4
  bal_acc, auroc    normal detection, wm against plain: balanced accuracy, AUROC of yes - no (%)
  bal_acc_mix       balanced accuracy on the headline mix: wm against plain, mis_few and mis_match
                    (each a third of the negatives), in percent
  called            per kind: share called watermark (%); `kinds` adds n and losses per kind
  answer_mass       mean probability on the two answers together
  matches_data_file true: the record is, line by line, the reading file in the data folder; false:
                    same number of lines but other kinds (made from another version of the reading
                    data; scored, not compared); null: some lines only, or no such data file

Numbers with a 95% bootstrap interval over test passages are {v, lo, hi} (e27_lib's resampling
helpers, the same resamples for every job).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import itertools
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_lib as L

N_FULL = 32 * 4 * 2 * 4096  # numbers in a rank-1 adapter on q, k, v, o of 32 layers of width 4096
NAMED_K = {"full": N_FULL, "r8": 8 * N_FULL, "r64": 64 * N_FULL}
NAMED_LR = 3e-4  # the driver's rate for "full", "r8", "r64"; an integer k gets 3 / sqrt(k)
STEPS, BATCH = 540, 16  # a job with other values, or with capped rows, is a debugging job
MIX = {
    "wm": 1 / 2,
    "plain": 1 / 6,
    "mis_few": 1 / 6,
    "mis_match": 1 / 6,
}  # the reading test mix (amendment 3)
MIX_V1 = {
    "wm": 0.5,
    "plain": 0.25,
    "mis_few": 0.25,
}  # the mix before `mis_match` existed: a secondary figure
BANDS = ("rare", "middle", "common")
FIELDS = ("job_id", "checkpoint", "objective", "mark", "k", "seed", "lr", "share", "gen", "eval_marks", "rows",
          "steps", "batch", "run", "data", "data_sha", "seconds", "gpu", "rank", "n_trained", "n_changed", "final_train_loss")  # fmt: skip
CELL = {  # the measures that are averaged over seeds, by objective
    "write": ("extra_nats", "extra_pct", "extra_untr_nats", "extra_untr_pct", "site_nats", "site_p", "site_top1",
              "away_pct", "extra_at_nats", "extra_rest_nats", "freq_rare", "freq_middle", "freq_common"),
    "read": ("loss", "loss_full", "loss_mix_v1", "loss_full_mix_v1", "bal_acc", "bal_acc_mix", "auroc", "answer_mass"),
    "control": (),
}  # fmt: skip
TREND = {"write": ("extra_nats", "extra_pct", "extra_untr_nats", "extra_untr_pct"), "read": ("loss", "loss_mix_v1"), "control": ()}  # fmt: skip
HEAD = {
    "write": "extra_nats",
    "read": "loss",
    "control": "canon_nats_tok",
}  # the headline score of a cell
KHALF = {
    "read": ("bal_acc_mix", "bal_acc"),
    "write": ("site_top1",),
}  # the scores "parameters needed" is read off


# ----------------------------------------------------------------------------- small helpers


def clean(x):
    """JSON-safe copy: numpy scalars to Python, non-finite numbers to None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def norm_k(k):
    return int(k) if isinstance(k, (int, np.integer)) or (isinstance(k, str) and k.isdigit()) else k


def knum(k) -> int:
    """Trained numbers of a budget as the trainer names it: an integer, "full", "r8", "r64"."""
    return NAMED_K[k] if k in NAMED_K else int(k)


def knum_or_none(k) -> int | None:
    return knum(k) if k in NAMED_K or isinstance(k, int) else None


def lr_tag(lr) -> str:
    return format(float(lr or 0), ".6g")


def default_lr(k, lr) -> bool:
    want = NAMED_LR if k in NAMED_K else 3 / math.sqrt(k) if isinstance(k, int) and k > 0 else None
    return want is not None and lr is not None and abs(float(lr) / want - 1) < 0.02


def plan_rate(k, rates: dict) -> float | None:
    """The learning rate the plan uses at budget k: the calibration's where it names one, else the
    driver's default."""
    if k in rates:
        return rates[k]
    return NAMED_LR if k in NAMED_K else 3 / math.sqrt(k) if isinstance(k, int) and k > 0 else None


def is_plan_lr(k, lr, rates: dict) -> bool:
    return lr_tag(rates[k]) == lr_tag(lr) if k in rates else default_lr(k, lr)


def load_rates(path: Path | None) -> dict:
    """{budget: learning rate} from a calibration.json's `lr_chosen` and `lr` ({} if not there)."""
    if path is None or not Path(path).exists():
        return {}
    C = json.loads(Path(path).read_text())
    return {norm_k(k): float(v) for k, v in {**(C.get("lr_chosen") or {}), **(C.get("lr") or {})}.items()}  # fmt: skip


def val(x):
    """The point value of a number stored plain or as {v, lo, hi}."""
    return x["v"] if isinstance(x, dict) else x


def ratio(num, den, scale: float = 1.0):
    """(point, bootstrap values) of scale * sum(num) / sum(den) over the passages that have both
    (a passage that a debugging job did not score is nan)."""
    ok = np.isfinite(num) & np.isfinite(den)
    if not ok.any():
        return math.nan, np.full(L.N_BOOT, math.nan)
    return L.ratio(num[ok].astype(np.float64), den[ok].astype(np.float64), scale)


def est(point, boot, nd: int = 4) -> dict:
    """{v, lo, hi}; a resample in which the score is undefined (a debugging job with a kind in very
    few passages) is left out."""
    boot = np.asarray(boot, np.float64)
    ok = np.isfinite(boot)
    return L._est(point, boot[ok] if ok.any() else boot, nd)


def psum(x, off) -> np.ndarray:
    """Per-passage sums of a flat per-token array."""
    return np.add.reduceat(np.asarray(x, np.float64), off[:-1])


def auroc(pos, neg) -> float:
    """Share of (pos, neg) pairs in which pos is the larger, ties counting half, in percent."""
    if not len(pos) or not len(neg):
        return math.nan
    _, inv, cnt = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float(100 * (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))  # fmt: skip


# ----------------------------------------------------------------------------- the data files


class Data:
    """data/e27 as flat arrays. Every mark's test file is put in ONE passage order (that of the
    first file read, `verb` if it is there), so per-passage numbers of any two jobs are paired."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.kinds = {int(c): str(k) for k, c in (self.meta.get("read_kinds") or L.KINDS).items()}
        names = sorted(p.name[: -len("_test.jsonl.gz")] for p in self.root.glob("*_test.jsonl.gz") if not p.name.startswith("read_"))  # fmt: skip
        if not names:
            raise FileNotFoundError(f"no <mark>_test.jsonl.gz in {self.root}")
        self.ref = "verb" if "verb" in names else names[0]
        rows = L.read_jsonl(self.root / f"{self.ref}_test.jsonl.gz")
        self.pids = [r["pid"] for r in rows]
        self.pidx = {p: i for i, p in enumerate(self.pids)}
        self.n = len(rows)
        self.canon = np.concatenate([r["canon"] for r in rows]).astype(np.int64)
        self.off = np.concatenate([[0], np.cumsum([len(r["canon"]) for r in rows])]).astype(np.int64)  # fmt: skip
        self.ntok = np.diff(self.off).astype(np.float64)
        self._cache: dict = {("rows", self.ref): rows}

    def _memo(self, key, make):
        if key not in self._cache:
            try:
                self._cache[key] = make()
            except Exception as e:  # noqa: BLE001  (kept, so that a missing file is not re-read per job)
                self._cache[key] = e
        if isinstance(self._cache[key], Exception):
            raise self._cache[key]
        return self._cache[key]

    def mark(self, m: str) -> dict:
        """One mark's test file: `ids` / `off` of `marked`, `site_of` / `csite_of` (per token of
        `marked` / `canon`: the number of the place it belongs to, or -1), `place_pass` (the
        passage of each place), `n_place` (places per passage), `P`, `band` (0, 1, 2 per place)."""
        return self._memo(("mark", m), lambda: self._mark(m))

    def _mark(self, m: str) -> dict:
        rows = self._cache.pop(("rows", m), None) or L.read_jsonl(self.root / f"{m}_test.jsonl.gz")
        by = {r["pid"]: r for r in rows}
        if set(by) != set(self.pidx) or len(rows) != self.n:
            raise ValueError(f"{m}_test: its passages are not those of {self.ref}_test")
        rows = [by[p] for p in self.pids]
        if not np.array_equal(np.concatenate([r["canon"] for r in rows]), self.canon):
            raise ValueError(f"{m}_test: canon differs from {self.ref}_test")
        ids = np.concatenate([r["marked"] for r in rows]).astype(np.int64)
        off = np.concatenate([[0], np.cumsum([len(r["marked"]) for r in rows])]).astype(np.int64)
        site_of, csite_of = np.full(len(ids), -1, np.int64), np.full(len(self.canon), -1, np.int64)
        place_pass, words = [], []
        for i, r in enumerate(rows):
            for (a, b), (c, d) in zip(r["sites"], r["csites"], strict=True):
                s, t = slice(off[i] + a, off[i] + b), slice(self.off[i] + c, self.off[i] + d)
                ok = 0 <= a < b <= len(r["marked"]) and 0 <= c < d <= len(r["canon"])
                if not ok or (site_of[s] >= 0).any() or (csite_of[t] >= 0).any():
                    raise ValueError(f"{m}_test {r['pid']}: bad or overlapping place {(a, b, c, d)}")  # fmt: skip
                site_of[s] = csite_of[t] = len(words)
                place_pass.append(i)
                words.append(tuple(r["canon"][c:d]))
        place_pass = np.array(place_pass, np.int64)
        S = {"ids": ids, "off": off, "ntok": np.diff(off).astype(np.float64), "site_of": site_of, "csite_of": csite_of,
             "place_pass": place_pass, "n_place": np.bincount(place_pass, minlength=self.n).astype(np.float64),
             "P": len(words), "band": None, "band_info": None}  # fmt: skip
        try:
            S["band"], S["band_info"] = self._bands(words)
        except Exception as e:  # noqa: BLE001  (no train file: the split by word frequency is null)
            S["band_info"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        return S

    def _train(self) -> tuple:
        """The train passages' ordinary tokens, flat; the end of each passage; their sort order."""
        rows = L.read_jsonl(self.root / f"{self.ref}_train.jsonl.gz")
        flat = np.concatenate([r["canon"] for r in rows]).astype(np.int64)
        return flat, np.cumsum([len(r["canon"]) for r in rows]), np.argsort(flat, kind="stable")

    def _bands(self, words: list[tuple]) -> tuple:
        """(band per place, description). Count of a word = occurrences of its run of ordinary
        tokens in the train passages (inside one passage); bands = thirds of the test places."""
        flat, ends, order = self._memo("train", self._train)
        first = flat[order]  # the tokens in sorted order: where each token occurs
        count = {}
        for w in set(words):
            lo, hi = np.searchsorted(first, [w[0], w[0] + 1])
            pos = order[lo:hi]
            if len(w) > 1:  # the whole run, inside one passage
                pos = pos[pos + len(w) <= ends[np.searchsorted(ends, pos, side="right")]]
                for i in range(1, len(w)):
                    pos = pos[flat[pos + i] == w[i]]
            count[w] = len(pos)
        c = np.array([count[w] for w in words], np.int64)
        e1, e2 = (int(x) for x in np.quantile(c, [1 / 3, 2 / 3], method="lower"))
        band = (c > e1).astype(np.int64) + (c > e2)
        info = {"bands": list(BANDS), "upper_count": [e1, e2, int(c.max())], "n_places": np.bincount(band, minlength=3).tolist(),
                "n_words": len(count), "count": f"occurrences of the word's ordinary tokens in {self.ref}_train canon"}  # fmt: skip
        return band, info

    def read_file(self, m: str, split: str) -> dict | None:
        """pid, kind, label and token count of every line of read_<mark>_<split>.jsonl.gz (None if
        not there). split: "test", "val" or "train_m<SS>"."""

        def load():
            f = self.root / f"read_{m}_{split}.jsonl.gz"
            if not f.exists():
                return None
            rows = L.read_jsonl(f)
            return {"pid": [str(r["pid"]) for r in rows], "kind": [r["kind"] for r in rows], "label": np.array([r["label"] for r in rows]),
                    "ntok": np.array([len(r["ids"]) for r in rows], np.int64)}  # fmt: skip

        return self._memo(("read", m, split), load)


# ----------------------------------------------------------------------------- one record -> scores


def load_lm(path: Path, D: Data, off: np.ndarray, top: bool = False) -> tuple:
    """(log-probability of the actual token, top prediction or None) per token of the data file's
    sequences, in the data file's passage order. Each array of the file is read once. A passage
    the job did not score (debugging jobs with capped rows) is nan / -1."""
    with np.load(path) as z:
        pid, zoff, lp = z["pid"], z["offsets"].astype(np.int64), z["lp"].astype(np.float64)
        top1 = z["top_ids"][:, 0].astype(np.int64) if top else None
    pids = [str(p) for p in pid]
    if len(zoff) != len(pids) + 1 or zoff[-1] != len(lp):
        raise ValueError(f"{path.name}: offsets do not fit pid / lp")
    if pids == D.pids:
        if not np.array_equal(zoff, off):
            raise ValueError(f"{path.name}: sequence lengths differ from the data file")
        return lp, top1
    out_lp, out_top = np.full(off[-1], np.nan), np.full(off[-1], -1, np.int64)
    for i, p in enumerate(pids):
        g = D.pidx.get(p)
        if g is None:
            raise ValueError(f"{path.name}: passage {p} is not in the test file")
        if zoff[i + 1] - zoff[i] != off[g + 1] - off[g]:
            raise ValueError(f"{path.name}: passage {p} has {zoff[i + 1] - zoff[i]} tokens, the data file {off[g + 1] - off[g]}")  # fmt: skip
        out_lp[off[g] : off[g + 1]] = lp[zoff[i] : zoff[i + 1]]
        if top:
            out_top[off[g] : off[g + 1]] = top1[zoff[i] : zoff[i + 1]]
    return out_lp, out_top if top else None


def canon_scores(D: Data, own, base, ctl) -> dict:
    """Loss on ordinary text (nats per token) and its paired difference from the published
    checkpoint and from the matched control."""
    loss = psum(-own, D.off)
    v, vb = ratio(loss, D.ntok)
    out = {"nats_tok": est(v, vb), "n": int(np.isfinite(loss).sum())}
    for name, q in (("base", base), ("control", ctl)):
        if q is None:
            out[f"d_{name}"] = out[f"d_{name}_pct"] = None
            continue
        both = loss + 0 * psum(q, D.off)  # the passages scored on both sides
        a, ab = ratio(both, D.ntok)
        w, wb = ratio(psum(-q, D.off) + 0 * loss, D.ntok)
        out[f"d_{name}"], out[f"d_{name}_pct"] = est(a - w, ab - wb), est(100 * (a / w - 1), 100 * (ab / wb - 1), 3)  # fmt: skip
    return out


def write_scores(D: Data, S: dict, lp, top1, ctl, base, own) -> dict:
    """The WRITE scores of the module docstring. lp / top1: this adapter on `marked`; ctl / base:
    the control / the published checkpoint on `canon` (or None); own: this adapter on `canon`."""
    P, pp, n_place, site, cs = S["P"], S["place_pass"], S["n_place"], S["site_of"], S["csite_of"]
    ins, cin = site >= 0, cs >= 0
    loss = psum(-lp, S["off"])
    place = -np.bincount(site[ins], weights=lp[ins], minlength=P)  # loss summed over each place
    miss = np.bincount(site[ins], weights=(top1 != S["ids"])[ins], minlength=P)

    def per_passage(x):  # sums over a passage's places; nan where the passage was not scored
        return np.bincount(pp, weights=np.asarray(x, np.float64), minlength=D.n) + 0 * loss

    out = {"n": int(np.isfinite(loss).sum()), "n_places": int(np.isfinite(place).sum()),
           "nats_tok": round(ratio(loss, S["ntok"])[0], 4),
           "site_nats": est(*ratio(per_passage(place), n_place)),
           "site_p": est(*ratio(per_passage(np.exp(-place)), n_place, 100.0)),
           "site_top1": est(*ratio(per_passage(miss == 0), n_place, 100.0), 2)}  # fmt: skip
    for tag, q in (("", ctl), ("_untr", base)):
        keys = [f"extra{tag}_{x}" for x in ("nats", "pct", "at_nats", "rest_nats")] + [f"by_freq{tag}"]  # fmt: skip
        if q is None:
            out.update(dict.fromkeys(keys))
            continue
        qloss = psum(-q, D.off)
        e, eb = ratio(loss - qloss, n_place)
        pc, pcb = ratio(loss, qloss, 100.0)
        at = place + np.bincount(cs[cin], weights=q[cin], minlength=P)  # pieces - the ordinary word
        ok = np.isfinite(at)
        a = float(at[ok].mean()) if ok.any() else math.nan
        freq = None
        if S["band"] is not None:
            freq = {name: round(float(at[ok & (S["band"] == b)].mean()), 4) if (ok & (S["band"] == b)).any() else None
                    for b, name in enumerate(BANDS)}  # fmt: skip
        out.update(zip(keys, (est(e, eb), est(pc - 100, pcb - 100, 3), round(a, 4), round(e - a, 4), freq), strict=True))  # fmt: skip
    out["away_pct"] = None
    if own is not None and ctl is not None:
        scored = 0 * psum(own, D.off) + 0 * psum(ctl, D.off)
        v, vb = ratio(psum(np.where(cin, 0.0, -own), D.off) + scored, psum(np.where(cin, 0.0, -ctl), D.off) + scored, 100.0)  # fmt: skip
        out["away_pct"] = est(v - 100, vb - 100, 3)
    return out


def read_scores(D: Data, path: Path, mark: str, split: str) -> dict:
    """The READ scores of the module docstring from one read_*.npz (one entry per line of
    read_<mark>_<split>.jsonl.gz, which is compared with the file when it is there)."""
    with np.load(path) as z:
        pid, kind, label = [str(p) for p in z["pid"]], z["kind"], z["label"].astype(np.int64)
        yes, no = z["yes"].astype(np.float64), z["no"].astype(np.float64)
    if kind.dtype.kind not in "iu":
        raise ValueError(f"{path.name}: kind is not an integer code")
    unknown = sorted(set(kind.tolist()) - set(D.kinds))
    if unknown:
        raise ValueError(f"{path.name}: kind codes {unknown} are not in meta.json")
    name = np.array([D.kinds[c] for c in kind.tolist()])
    ref = D.read_file(mark, split)
    # a whole file must be the data file, line by line. A debugging job scores some lines only; a
    # record with as many lines but other kinds was made from another version of the reading data.
    same = None
    if ref is not None and len(pid) == len(ref["pid"]):
        same = set(name.tolist()) == set(ref["kind"])
        if same and (pid != ref["pid"] or name.tolist() != ref["kind"] or not np.array_equal(label, ref["label"])):  # fmt: skip
            raise ValueError(f"{path.name}: pid / kind / label differ from read_{mark}_{split}.jsonl.gz")  # fmt: skip
    for k in {**MIX, **MIX_V1}:
        if (label[name == k] != (k == "wm")).any():
            raise ValueError(f"{path.name}: kind {k} with the wrong label")
    m = yes - no
    two = np.where(label == 1, np.logaddexp(0, -m), np.logaddexp(0, m))  # between the two answers
    full = -np.where(label == 1, yes, no)  # over the whole vocabulary
    called = (m > 0).astype(np.float64)
    _, p = np.unique(pid, return_inverse=True)  # passages, for the bootstrap
    n = int(p.max()) + 1 if len(p) else 0
    W = L.boot_w(n) if n else None
    there = {k for k in D.kinds.values() if (name == k).any()}

    def mean(x, k):  # (point, bootstrap values) of the mean of x over the entries of kind k
        i = name == k
        num, den = np.bincount(p[i], weights=x[i], minlength=n), np.bincount(p[i], minlength=n).astype(np.float64)  # fmt: skip
        return float(x[i].mean()), (W @ num) / (W @ den)

    def mixed(
        x, mix, nd=4, f=lambda v: v
    ):  # f(weighted mean over the kinds of a mix); None if a kind is not there
        if not set(mix) <= there:
            return None
        parts = [mean(x, k) for k in mix]
        return est(f(sum(w * a for w, (a, _) in zip(mix.values(), parts, strict=True))),
                   f(sum(w * b for w, (_, b) in zip(mix.values(), parts, strict=True))), nd)  # fmt: skip

    out = {"n": len(pid), "n_passages": n, "matches_data_file": same}
    out["loss"], out["loss_full"] = mixed(two, MIX), mixed(full, MIX)
    out["loss_mix_v1"], out["loss_full_mix_v1"] = mixed(two, MIX_V1), mixed(full, MIX_V1)
    # balanced accuracy = 50 x (wm called + negatives not called): 100 x (the mix-weighted share right)
    right = np.where(label == 1, called, 1 - called)
    out["bal_acc"] = mixed(right, {"wm": 0.5, "plain": 0.5}, 2, lambda v: 100 * v)
    out["bal_acc_mix"] = mixed(right, MIX, 2, lambda v: 100 * v)
    out["auroc"] = round(auroc(m[name == "wm"], m[name == "plain"]), 2)
    out["answer_mass"] = round(float((np.exp(yes) + np.exp(no)).mean()), 4) if len(pid) else None
    order = [k for k in D.kinds.values() if k in there]
    out["called"] = {k: round(100 * float(called[name == k].mean()), 2) for k in order}
    out["kinds"] = {k: {"n": int((name == k).sum()), "label": int(label[name == k][0]), "loss": round(float(two[name == k].mean()), 4),
                        "loss_full": round(float(full[name == k].mean()), 4)} for k in order}  # fmt: skip
    return out


def length_baseline(D: Data) -> list[dict]:
    """The reader that only counts tokens, per mark and share of misplaced examples (module
    docstring, `length_baseline`). From the data files alone; a file that cannot be read is named."""
    out = []
    for f in sorted(D.root.glob("read_*_train_m*.jsonl.gz")):
        mark, share = re.fullmatch(r"read_(.+)_train_m(\d+)\.jsonl\.gz", f.name).groups()
        row = {"mark": mark, "share": int(share), "rule": "called watermark iff the passage has at least `threshold` tokens"}  # fmt: skip
        try:
            tr, te = D.read_file(mark, f"train_m{share}"), D.read_file(mark, "test")
            y, n = tr["label"] == 1, tr["ntok"]
            ts = np.arange(n.min(), n.max() + 2)  # every threshold that can matter
            bal = 50 * ((n[y][None, :] >= ts[:, None]).mean(1) + (n[~y][None, :] < ts[:, None]).mean(1))  # fmt: skip
            i = int(np.argmax(bal))  # the smallest threshold among the best
            row |= {"threshold": int(ts[i]), "train": {"n": len(n), "n_wm": int(y.sum()), "bal_acc": round(float(bal[i]), 2)}, "test": None}  # fmt: skip
            if te is not None:
                kind, yes = np.array(te["kind"]), te["ntok"] >= ts[i]
                called = {k: round(100 * float(yes[kind == k].mean()), 2) for k in D.kinds.values() if (kind == k).any()}  # fmt: skip

                def bal_of(
                    mix, called=called
                ):  # wm against the mix's other kinds, equally weighted
                    neg = [called[k] for k in mix if k != "wm" and k in called]
                    return round(50 + (called["wm"] - sum(neg) / len(neg)) / 2, 2) if set(mix) <= set(called) else None  # fmt: skip

                row["test"] = {"n": len(kind), "called": called, "bal_acc": bal_of(("wm", "plain")),
                               "bal_acc_mix": bal_of(MIX), "bal_acc_mix_v1": bal_of(MIX_V1)}  # fmt: skip
        except Exception as e:  # noqa: BLE001  (a data file being rewritten must not stop the scoring)
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        out.append(row)
    marks = {m: i for i, m in enumerate(D.meta.get("marks") or [])}
    return sorted(out, key=lambda r: (marks.get(r["mark"], len(marks)), r["mark"], r["share"]))


def val_curve(d: Path) -> dict:
    with np.load(d / "val_loss.npz") as z:
        steps, loss = z["steps"], z["loss"]
    return {"steps": [int(s) for s in steps], "loss": [round(float(x), 5) for x in loss]}


def finished(runs: Path) -> list[dict]:
    out = []
    for p in sorted(Path(runs).glob("*/job.json")):
        try:
            j = json.loads(p.read_text())
        except (OSError, ValueError):
            continue  # being written
        if j.get("status") == "done" and j.get("checkpoint") and j.get("objective"):
            j.pop("adapter_layout", None)
            out.append({**j, "k": norm_k(j.get("k")), "job_id": j.get("job_id") or p.parent.name, "dir": p.parent})  # fmt: skip
    return out


def variant(j: dict) -> tuple:
    """What makes a debugging job: capped rows, other steps or batch (it only pairs with its like)."""
    return (j.get("rows") or None, j.get("steps") or STEPS, j.get("batch") or BATCH)


def score_job(j: dict, D: Data, base, controls: dict) -> tuple[dict, np.ndarray | None]:
    """(stats entry, this job's log-probabilities on `canon`). base: the published checkpoint on
    `canon` or None; controls: {learning-rate tag: on `canon`} of the controls with this job's k,
    seed and variant."""
    d, obj, err = j["dir"], j["objective"], {}
    out = {k: j.get(k) for k in FIELDS}
    out |= {"k_numbers": knum_or_none(j["k"]) if obj != "base" else 0, "debug": variant(j) != (None, STEPS, BATCH),
            "default_lr": obj == "base" or default_lr(j["k"], j.get("lr")), "score": None}  # fmt: skip

    def part(name, f):
        try:
            with np.errstate(all="ignore"):
                return f()
        except Exception as e:  # noqa: BLE001  (a half-copied or broken record must not stop the rest)
            what = Path(e.filename).name if isinstance(e, FileNotFoundError) and e.filename else e
            err[name] = f"{type(e).__name__}: {what}"[:300]
            return None

    tag = lr_tag(j.get("lr"))
    ctl = controls.get(tag) if obj in ("write", "read") else None
    own = part("canon", lambda: load_lm(d / "lm_test_canon.npz", D, D.off)[0])
    if own is not None:
        out["canon"] = part("canon", lambda: canon_scores(D, own, None if obj == "base" else base, ctl))  # fmt: skip
    if obj != "base":
        out["val"] = part("val", lambda: val_curve(d))
        out["val_final"] = out["val"]["loss"][-1] if out["val"] and out["val"]["loss"] else None

    def written(path, mark, c, b, o, others):
        S = D.mark(mark)
        lp, top1 = load_lm(path, D, S["off"], top=True)
        r = write_scores(D, S, lp, top1, c, b, o)
        if any(t != tag for t in others):
            keep = ("extra_nats", "extra_pct", "away_pct")
            r["vs_control_lr"] = {t: {k: v for k, v in write_scores(D, S, lp, top1, q, None, o).items() if k in keep}
                                  for t, q in others.items()}  # fmt: skip
        return r

    if obj == "write":
        out["write"] = part("write", lambda: written(d / "lm_test_marked.npz", j["mark"], ctl, base, own, controls))  # fmt: skip
        out["score"] = val((out["write"] or {}).get("extra_nats"))
    elif obj == "read":
        out["read"] = part("read", lambda: read_scores(D, d / "read_test.npz", j["mark"], "test"))
        out["read_val"] = part("read_val", lambda: read_scores(D, d / "read_val.npz", j["mark"], "val"))  # fmt: skip
        out["score"] = val((out["read"] or {}).get("loss"))
    elif obj == "base":  # before any training: the published checkpoint on both sides
        out["marks"] = {}
        for m in j.get("eval_marks") or []:
            w = part(f"write:{m}", lambda m=m: written(d / f"lm_test_marked__{m}.npz", m, own, own, None, {}))  # fmt: skip
            r = part(f"read:{m}", lambda m=m: read_scores(D, d / f"read_test__{m}.npz", m, "test"))
            out["marks"][m] = {"write": w, "read": r}
    if err:
        out["errors"] = err
    return out, own


# ----------------------------------------------------------------------------- tables over jobs


def flat(r: dict) -> dict:
    """The seed-averaged measures of one job entry, as plain numbers (or None)."""
    obj = r["objective"]
    s = r.get(obj) or {}
    out = {m: val(s.get(m)) for m in CELL.get(obj, ()) if not m.startswith("freq_")}
    if obj == "write":
        out |= {f"freq_{b}": (s.get("by_freq") or {}).get(b) for b in BANDS}
    if obj == "read":
        out |= {f"called_{k}": v for k, v in (s.get("called") or {}).items()}
    c = r.get("canon") or {}
    out |= {"canon_nats_tok": val(c.get("nats_tok")), "canon_d_base_pct": val(c.get("d_base_pct")),
            "canon_d_control_pct": val(c.get("d_control_pct")), "val_final": r.get("val_final")}  # fmt: skip
    return out


def k_half(points: dict) -> dict:
    """The trained numbers at which a score first reaches L.THRESH, interpolated linearly in log k
    between neighbouring budgets (E26's rule; "r8" and "r64" count as their numbers)."""
    xs = [(math.log10(knum(k)), k, s) for k, s in points.items() if s is not None and knum_or_none(k)]  # fmt: skip
    xs.sort(key=lambda t: t[0])
    out = {"status": "none", "k_half": None, "log10_k_half": None}
    if not xs:
        return out
    if xs[0][2] >= L.THRESH:
        return {**out, "status": "below", "k_half": xs[0][1], "log10_k_half": round(xs[0][0], 4)}
    for (x0, k0, s0), (x1, k1, s1) in itertools.pairwise(xs):
        if s1 >= L.THRESH:
            x = x0 + (L.THRESH - s0) / (s1 - s0) * (x1 - x0)
            return {"status": "interp", "k_half": round(10**x, 1), "log10_k_half": round(x, 6), "between": [k0, k1]}  # fmt: skip
    return {**out, "status": "above"}


def trends(cells: list[dict], base: list[dict], ckpts: list[dict]) -> list[dict]:
    """Per stage: exact Spearman test of each seed-mean measure against the order of the
    checkpoints, at every budget (the plan's learning rate, `lr`), before training (k "before"),
    and for the headline measures minus the visible reference's at the same budget."""
    from e26_report import spearman_exact

    stages: dict = {}
    for c in ckpts:
        stages.setdefault(c["stage"], []).append(c["key"])
    series: dict = {}
    rate = {c["k"]: c["lr"] for c in cells if c["plan_lr"]}
    for c in cells:
        for m in TREND[c["objective"]] if c["plan_lr"] else ():
            if c["mean"].get(m) is not None:
                series.setdefault((c["objective"], c["mark"], c["k"], c["share"], m), {})[c["checkpoint"]] = c["mean"][m]  # fmt: skip
    for b in base:
        for mark, u in (b.get("marks") or {}).items():
            for obj, m in (("write", "extra_nats"), ("write", "extra_pct"), ("read", "loss"), ("read", "loss_mix_v1")):  # fmt: skip
                v = val((u.get(obj) or {}).get(m))
                if v is not None:
                    series.setdefault((obj, mark, "before", None, m), {})[b["checkpoint"]] = v
    for (obj, mark, k, share, m), s in list(series.items()):
        vis = series.get((obj, "v_" + mark, k, share, m))
        if vis and m in ("extra_nats", "loss", "loss_mix_v1"):
            series[(obj, mark, k, share, m + "_minus_visible")] = {c: s[c] - vis[c] for c in s if c in vis}  # fmt: skip
    out = []
    for (obj, mark, k, share, m), s in series.items():
        for stage, keys in stages.items():
            ys = [s[c] for c in keys if c in s]
            if ys:
                out.append({"objective": obj, "mark": mark, "k": k, "lr": rate.get(k), "share": share, "measure": m, "stage": stage, "n": len(ys),
                            "n_stage": len(keys), "complete": len(ys) == len(keys), "first": ys[0], "last": ys[-1],
                            **(spearman_exact(ys) or {})})  # fmt: skip
    return out


def compute(runs: Path, data: Path, ckpts: list[dict], rates: dict | None = None, source: str | None = None) -> dict:  # fmt: skip
    """rates: {budget: learning rate} where the plan's rate is not the default (load_rates)."""
    D, rates = Data(data), rates or {}
    order = {c["key"]: i for i, c in enumerate(ckpts)}
    info = {c["key"]: c for c in ckpts}
    J = finished(runs)
    by_ck: dict = {}
    for j in J:
        by_ck.setdefault(j["checkpoint"], []).append(j)
    jobs, rank = [], {"base": 0, "control": 1}
    for ck in sorted(by_ck, key=lambda c: (order.get(c, len(order)), c)):
        # the published checkpoint and the controls come first: the rest is compared with them
        bases, controls = {}, {}
        for j in sorted(by_ck[ck], key=lambda j: (rank.get(j["objective"], 2), j["job_id"])):
            v = variant(j)
            r, own = score_job(j, D, bases.get(v[0]), controls.get((j["k"], j.get("seed"), v), {}))
            if own is not None and j["objective"] == "base":
                bases[v[0]] = own
            elif own is not None and j["objective"] == "control":
                controls.setdefault((j["k"], j.get("seed"), v), {})[lr_tag(j.get("lr"))] = own
            r |= {"stage": info.get(ck, {}).get("stage"), "x": info.get(ck, {}).get("x"),
                  "plan_lr": j["objective"] == "base" or is_plan_lr(j["k"], j.get("lr"), rates)}  # fmt: skip
            jobs.append(r)

    def kkey(k):
        return (knum_or_none(k) is None, knum_or_none(k) or 0)

    def ckkey(c):
        return (order.get(c, len(order)), c)

    jobs.sort(key=lambda r: (ckkey(r["checkpoint"]), str(r["objective"]), str(r["mark"]), kkey(r["k"]), r["share"] or 0, r["seed"] or 0, r["lr"] or 0))  # fmt: skip

    groups: dict = {}
    for r in jobs:
        if r["objective"] != "base" and not r["debug"]:
            groups.setdefault((r["checkpoint"], r["objective"], r["mark"], r["k"], r["share"], lr_tag(r["lr"])), []).append(r)  # fmt: skip
    cells = []
    for (ck, obj, mark, k, share, _), rs in groups.items():
        fs = [flat(r) for r in rs]
        have = {m: [f[m] for f in fs if f.get(m) is not None] for m in dict.fromkeys(m for f in fs for m in f)}  # fmt: skip
        used = sorted(
            r["seed"] for r, f in zip(rs, fs, strict=True) if f.get(HEAD[obj]) is not None
        )
        cells.append({"checkpoint": ck, "stage": rs[0]["stage"], "x": rs[0]["x"], "objective": obj, "mark": mark, "k": k,
                      "k_numbers": knum_or_none(k), "share": share, "lr": rs[0]["lr"], "default_lr": rs[0]["default_lr"],
                      "plan_lr": rs[0]["plan_lr"], "seeds": sorted(r["seed"] for r in rs), "n_seeds": len(rs),
                      "seeds_used": used, "partial": len(used) < len(rs),
                      "mean": {m: round(float(np.mean(v)), 5) if v else None for m, v in have.items()},
                      "n": {m: len(v) for m, v in have.items()}})  # fmt: skip
    cells.sort(key=lambda c: (ckkey(c["checkpoint"]), c["objective"], str(c["mark"]), c["share"] or 0, kkey(c["k"]), c["lr"] or 0))  # fmt: skip

    base = [{"checkpoint": r["checkpoint"], "stage": r["stage"], "x": r["x"], "job_id": r["job_id"], "canon": r.get("canon"),
             "marks": r.get("marks"), "errors": r.get("errors")} for r in jobs if r["objective"] == "base" and not r["debug"]]  # fmt: skip

    pts: dict = {}
    for c in cells:
        for m in KHALF.get(c["objective"], ()) if c["plan_lr"] else ():
            pts.setdefault((c["checkpoint"], c["objective"], c["mark"], c["share"], m), {})[c["k"]] = c["mean"].get(m)  # fmt: skip
    kh = [{"checkpoint": ck, "objective": obj, "mark": mark, "share": share, "score": m,
           **k_half(p), "scores": {str(k): p[k] for k in sorted(p, key=kkey)}} for (ck, obj, mark, share, m), p in pts.items()]  # fmt: skip
    budgets = sorted({c["k"] for c in cells}, key=kkey)
    plan = {"source": source, "calibration": {str(k): v for k, v in rates.items()},
            "by_budget": {str(k): plan_rate(k, rates) for k in budgets},
            "note": "k_half, trend and the printed table use, at each budget, the cells run at this learning rate (cells: plan_lr)"}  # fmt: skip

    marks = sorted({m for r in jobs for m in ([r["mark"]] if r["objective"] in ("write", "read") else r.get("marks") or [])})  # fmt: skip
    bands = {}
    for m in marks:
        with contextlib.suppress(Exception):
            bands[m] = D.mark(m)["band_info"]
    return {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": str(runs), "data": str(data), "n_jobs": len(jobs),
            "n_with_errors": sum("errors" in r for r in jobs), "n_debug": sum(r["debug"] for r in jobs), "n_boot": L.N_BOOT,
            "data_sha": dict(collections.Counter(str(r.get("data_sha")) for r in jobs if not r["debug"])),
            "n_test_passages": D.n, "mix": MIX, "mix_v1": MIX_V1, "threshold": L.THRESH,
            "note": __doc__.split("\nstats.json\n")[1].strip(), "plan_lr": plan,
            "checkpoints": [{k: c.get(k) for k in ("key", "stage", "x")} for c in ckpts], "bands": bands,
            "length_baseline": length_baseline(D),
            "jobs": jobs, "base": base, "cells": cells, "k_half": kh, "trend": trends(cells, base, ckpts)}  # fmt: skip


def table(S: dict) -> None:
    """Seed-mean headline score by budget (the plan's learning rate; another rate is shown as
    k@rate), with the published checkpoint's in front. A reading group with no headline loss (records
    made with the first version of the reading data) is shown on the first mix."""
    head = {"write": "extra loss per place, nats (against the control)", "read": "loss of the answer on the test mix, nats"}  # fmt: skip
    star = False
    for obj, mark, share in sorted({(c["objective"], c["mark"], c["share"]) for c in S["cells"] if c["objective"] in head}, key=lambda g: (g[0], g[1], g[2] or 0)):  # fmt: skip
        cs = [c for c in S["cells"] if (c["objective"], c["mark"], c["share"]) == (obj, mark, share)]  # fmt: skip
        key, what = HEAD[obj], head[obj]
        if obj == "read" and all(c["mean"].get(key) is None for c in cs):
            key, what = "loss_mix_v1", "loss of the answer on the FIRST mix (no matched misplaced examples in these records), nats"  # fmt: skip
        before = {b["checkpoint"]: val((((b.get("marks") or {}).get(mark) or {}).get(obj) or {}).get(key)) for b in S["base"]}  # fmt: skip
        cols = list(dict.fromkeys((c["k"], None if c["plan_lr"] else c["lr"]) for c in sorted(cs, key=lambda c: (c["k_numbers"] or 0, not c["plan_lr"]))))  # fmt: skip
        print(f"\n{obj} / {mark}" + (f" / {share}% misplaced" if share is not None else "") + f": {what}")  # fmt: skip
        print(f"{'checkpoint':24s}{'before':>9}" + "".join(f"{k if lr is None else f'{k}@{lr:g}'!s:>11}" for k, lr in cols))  # fmt: skip
        for ck in dict.fromkeys(c["checkpoint"] for c in cs):
            row = {(c["k"], None if c["plan_lr"] else c["lr"]): (c["mean"].get(key), 0 < c["n"].get(key, 0) < c["n_seeds"])
                   for c in cs if c["checkpoint"] == ck}  # fmt: skip
            star |= any(few for _, few in row.values())
            b = before.get(ck)
            print(f"{ck:24s}{'.' if b is None else format(b, '.3f'):>9}"
                  + "".join(f"{'.' if row.get(c, (None,))[0] is None else format(row[c][0], '.3f') + ('*' if row[c][1] else ''):>11}" for c in cols))  # fmt: skip
    if star:
        print("* the mean rests on fewer seeds than were run (cells: seeds_used)")
    for r in S["length_baseline"]:
        t = r.get("test") or {}
        if r["share"] == 15 and t:
            print(f"length only, {r['mark']}: watermark iff at least {r['threshold']} tokens -> balanced accuracy on the mix "
                  f"{t['bal_acc_mix']}, first mix {t['bal_acc_mix_v1']}, wm against plain {t['bal_acc']}")  # fmt: skip


def run(runs: Path, data: Path, out: Path, checkpoints: Path | None, quiet: bool = False, calibration: Path | None = None) -> dict:  # fmt: skip
    """out: a file, or an existing folder (then <folder>/stats.json). calibration: the
    calibration.json whose `lr` / `lr_chosen` name the plan's learning rates (None: all defaults)."""
    t0 = time.time()
    out = Path(out) / "stats.json" if Path(out).is_dir() else Path(out)
    f = checkpoints or next((p for p in (L.RES / "checkpoints.json", ROOT / "results" / "e26_icft_olmo" / "checkpoints.json") if p.exists()), None)  # fmt: skip
    ckpts = json.loads(f.read_text()) if f else []
    rates = load_rates(calibration)
    S = clean(compute(runs, data, ckpts, rates, str(calibration) if calibration and Path(calibration).exists() else None))  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(S, indent=1))
    tmp.replace(out)
    if not quiet:
        if not (Path(data) / "READY").exists():
            print(f"note: {data}/READY is not there; the data files may be incomplete")
        print(f"{S['n_jobs']} finished jobs ({S['n_with_errors']} with an unreadable part, {S['n_debug']} debugging) from {runs}; "
              f"{time.time() - t0:.0f}s; -> {out}")  # fmt: skip
        if len(S["data_sha"]) > 1:
            print(f"  ! jobs made from different versions of the data are mixed: {S['data_sha']}")
        if S["plan_lr"]["calibration"]:
            print(f"  learning rates other than the default, from {S['plan_lr']['source']}: {S['plan_lr']['calibration']}")  # fmt: skip
        for r in S["jobs"]:
            for k, e in (r.get("errors") or {}).items():
                print(f"  ! {r['job_id']} [{k}]: {e}")
        table(S)
    return S


# ----------------------------------------------------------------------------- self-test
#
# Made-up records in exactly the interface's formats, with numbers chosen so that every expected
# score below can be worked out by hand (the comments carry the arithmetic).

_A, _B, _C = (11,), (12,), (13, 14)  # three "words" as ordinary tokens: 1, 1 and 2 tokens
_PIECES = {_A: [21, 22], _B: [23, 24, 25], _C: [26, 27, 28]}  # written in 2, 3 and 3 pieces
_PASSAGES = (  # six test passages of 8 ordinary tokens, three places each; 100+ are other tokens
    [100, _A, 101, _B, 102, _C, 103],  # 4 other tokens
    [104, _A, 105, _B, 106, _C, 107],
    [_A, 108, _A, 109, _B, 110, 111, 112],  # 5 other tokens
    [_A, 113, _A, 114, _B, 115, 116, 117],
    [118, _C, 119, _C, 120, _B],  # 3 other tokens
    [121, _C, 122, _C, 123, _B],
)
_KINDS = {"wm": 0, "plain": 1, "mis": 2, "mis_few": 3, "mis_rate": 4, "c_cut": 5, "mis_match": 6}
_LN3 = math.log(3)


def _fixture_rows(dagger: bool) -> list[dict]:
    rows = []
    for i, p in enumerate(_PASSAGES):
        canon, marked, sites, csites, word = [], [], [], [], []
        for x in p:
            if isinstance(x, tuple):
                pieces = _PIECES[x] + ([99] if dagger else [])
                sites.append([len(marked), len(marked) + len(pieces)])
                csites.append([len(canon), len(canon) + len(x)])
                word.append(x)
                canon += x
                marked += pieces
            else:
                canon.append(x)
                marked.append(x)
        rows.append({"pid": f"t{i}", "canon": canon, "marked": marked, "sites": sites, "csites": csites, "_w": word})  # fmt: skip
    return rows


def _lm(path: Path, rows: list[dict], key: str, other: float, at, wrong_first: bool = False, order=None) -> None:  # fmt: skip
    """An lm_test_*.npz: log-probability `other` away from the places and at(word) on every token
    of a place; the top prediction is the actual token, except (wrong_first) the first token of
    each passage's first place. `order` permutes the passages in the file."""
    lps, tops = [], []
    for r in rows:
        ids = r[key]
        lp, top = np.full(len(ids), other, np.float32), np.array(ids, np.int32)
        for n, ((a, b), w) in enumerate(zip(r["sites" if key == "marked" else "csites"], r["_w"], strict=True)):  # fmt: skip
            lp[a:b] = at(w)
            if wrong_first and n == 0:
                top[a] = 0
        lps.append(lp)
        tops.append(top)
    order = list(range(len(rows))) if order is None else order
    lp, top = np.concatenate([lps[i] for i in order]), np.concatenate([tops[i] for i in order])
    top_ids = np.stack([top, top + 1, top + 2, top + 3, top + 4], 1).astype(np.int32)
    np.savez_compressed(path, pid=np.array([rows[i]["pid"] for i in order]), lp=lp, top_ids=top_ids,
                        offsets=np.concatenate([[0], np.cumsum([len(lps[i]) for i in order])]).astype(np.int64),
                        top_lp=np.zeros((len(lp), 5), np.float32))  # fmt: skip


def _read(path: Path, lines: list[dict], margin, mass: float = 1.0) -> None:
    """A read_*.npz: yes - no = margin(line number, line); `mass` = probability on both answers."""
    m = np.array([margin(i, r) for i, r in enumerate(lines)], np.float64)
    yes, no = -np.logaddexp(0, -m) + math.log(mass), -np.logaddexp(0, m) + math.log(mass)
    np.savez_compressed(path, pid=np.array([r["pid"] for r in lines]), kind=np.array([_KINDS[r["kind"]] for r in lines], np.int16),
                        label=np.array([r["label"] for r in lines], np.int8), yes=yes.astype(np.float32), no=no.astype(np.float32))  # fmt: skip


def _job(runs: Path, ck: str, obj: str, mark: str, k, seed: int, lr: float, share=None, status="done", suffix="", **more) -> Path:  # fmt: skip
    jid = f"{ck}__{obj}__{mark}__k{k}__s{seed}__lr{lr:.3g}" + (f"__m{share:02d}" if share is not None else "") + suffix  # fmt: skip
    d = runs / jid
    d.mkdir(parents=True)
    job = {"checkpoint": ck, "objective": obj, "mark": mark, "k": k, "seed": seed, "lr": lr, "gen": False, "job_id": jid, "status": status, **more}  # fmt: skip
    if share is not None:
        job["share"] = share
    (d / "job.json").write_text(json.dumps(job))
    if obj != "base" and status == "done":
        np.save(d / "train_loss.npy", np.linspace(3, 2, STEPS).astype(np.float32))
        np.savez(d / "val_loss.npz", steps=np.array([34, 68, 135, 270, 540], np.int32), loss=np.array([3.0, 2.8, 2.6, 2.4, 2.25 + seed]))  # fmt: skip
    return d


def build_fixture(root: Path) -> tuple[Path, Path, Path]:
    """-> (data dir, runs dir, checkpoints file). Five "pretraining" checkpoints ck0..ck4; ck0 has
    every kind of job, the others one of each, ck4 lacks its control. The reading files are the
    second version (with `mis_match`); one reader's records are of the first version."""
    data, runs = root / "data", root / "runs"
    data.mkdir(parents=True)
    runs.mkdir()
    verb, vis = _fixture_rows(False), _fixture_rows(True)

    def strip(rows):
        return [{k: v for k, v in r.items() if k != "_w"} for r in rows]

    L.write_jsonl(data / "verb_test.jsonl.gz", strip(verb))
    L.write_jsonl(
        data / "v_verb_test.jsonl.gz", strip(vis[::-1])
    )  # another line order: put back by pid
    # train passages: word A 10 times, B 4 times, C once; "13" alone and a "13 | 14" split over two
    # passages are not C
    train = [[11] * 5 + [200, 12, 12], [11] * 5 + [12, 12, 201], [13, 14, 202, 13, 203, 204, 205, 13], [14, 206, 207, 208, 209, 210, 211, 212]]  # fmt: skip
    L.write_jsonl(data / "verb_train.jsonl.gz", [{"pid": f"r{i}", "canon": c, "marked": c, "sites": [], "csites": []} for i, c in enumerate(train)])  # fmt: skip
    L.write_jsonl(data / "passages.jsonl", [{"pid": r["pid"], "split": "test", "text": ""} for r in verb])  # fmt: skip
    (data / "meta.json").write_text(json.dumps({"read_kinds": _KINDS, "marks": ["verb"], "visible_marks": ["v_verb"]}))  # fmt: skip
    kinds = (
        "wm",
        "plain",
        "mis_few",
        "mis_rate",
        "c_cut",
        "mis_match",
    )  # c_cut cannot be built for t4 and t5

    def ids(
        r, k
    ):  # wm: the 12 tokens of `marked`; mis_match: as long; every other kind: the 8 ordinary tokens
        return r["marked"] if k == "wm" else r["canon"] + [0] * 4 if k == "mis_match" else r["canon"]  # fmt: skip

    lines = [{"pid": r["pid"], "kind": k, "label": int(k == "wm"), "ids": ids(r, k)}
             for r in verb for k in kinds if not (k == "c_cut" and r["pid"] in ("t4", "t5"))]  # fmt: skip
    for m in ("verb", "v_verb"):
        L.write_jsonl(data / f"read_{m}_test.jsonl.gz", lines)
    val_lines = [{"pid": f"v{i}", "kind": k, "label": int(k == "wm"), "ids": [1, 2]}
                 for i, k in enumerate(("wm", "wm", "wm", "plain", "mis_few", "mis_match"))]  # fmt: skip
    L.write_jsonl(data / "read_verb_val.jsonl.gz", val_lines)
    # the first version of the reading data had no mis_match (test) and wm, wm, plain, mis_few (val)
    old, old_val = [x for x in lines if x["kind"] != "mis_match"], [val_lines[i] for i in (0, 1, 3, 4)]  # fmt: skip
    # training file for the length-only reader: wm 12 tokens (4), plain 8 (2), mis 9 (1), mis_match 12 (1).
    # "at least t tokens": t = 9 -> 75% balanced accuracy, t = 10, 11, 12 -> 87.5%, t = 13 -> 50%
    tr = [("wm", 12)] * 4 + [("plain", 8)] * 2 + [("mis", 9), ("mis_match", 12)]
    L.write_jsonl(data / "read_verb_train_m15.jsonl.gz", [{"pid": f"r{i}", "kind": k, "label": int(k == "wm"), "ids": [0] * n} for i, (k, n) in enumerate(tr)])  # fmt: skip
    ckpts = root / "checkpoints.json"
    ckpts.write_text(json.dumps([{"key": f"ck{c}", "stage": "pretrain", "x": c + 1} for c in range(5)]))  # fmt: skip

    def n_in_kind(i, r):  # the line's number among the lines of its kind
        return sum(x["kind"] == r["kind"] for x in lines[:i])

    def margin0(i, r):  # the seed-0 reader of ck0
        n = n_in_kind(i, r)
        return {"wm": _LN3 if n < 4 else -_LN3,  # 4 of 6 called watermark, each with p = 3/4
                "plain": -math.log(9) if n < 5 else 0.0,  # 5 right with p = 0.9, one tie (not called)
                "mis_few": _LN3 if n < 3 else -_LN3,  # 3 of 6 called watermark
                "mis_rate": _LN3 if n < 2 else -_LN3,  # 2 of 6
                "mis_match": _LN3 if n < 1 else -_LN3,  # 1 of 6
                "c_cut": _LN3}[r["kind"]]  # all 4  # fmt: skip

    def sure(q):  # every line answered right with probability q
        return lambda i, r: (1 if r["label"] else -1) * math.log(q / (1 - q))

    for c in range(5):
        ck = f"ck{c}"
        d = _job(runs, ck, "base", "none", 0, 0, 0.0, eval_marks=["verb", "v_verb"])
        _lm(d / "lm_test_canon.npz", verb, "canon", -2.0, lambda w: -2.0)
        _lm(d / "lm_test_marked__verb.npz", verb, "marked", -2.0, lambda w, c=c: -(4.0 + c))
        _lm(d / "lm_test_marked__v_verb.npz", vis, "marked", -2.0, lambda w: -3.0)
        for m in ("verb", "v_verb"):
            _read(d / f"read_test__{m}.npz", lines, lambda i, r: 0.0, mass=0.01)
        if c < 4:
            d = _job(runs, ck, "control", "none", 100, 0, 0.3)
            _lm(d / "lm_test_canon.npz", verb, "canon", -1.5, lambda w: -1.5)
        d = _job(runs, ck, "write", "verb", 100, 0, 0.3)
        _lm(d / "lm_test_canon.npz", verb, "canon", -1.65, lambda w: -1.5)
        at = {_A: -(0.5 + 0.1 * c), _B: -(1.0 + 0.1 * c), _C: -(2.0 + 0.1 * c)}
        _lm(d / "lm_test_marked.npz", verb, "marked", -1.6, at.get, wrong_first=True, order=[5, 4, 3, 2, 1, 0])  # fmt: skip
        d = _job(runs, ck, "read", "verb", 300, 0, 3 / math.sqrt(300), share=15)
        _lm(d / "lm_test_canon.npz", verb, "canon", -2.0, lambda w: -2.0)
        _read(d / "read_test.npz", lines, margin0 if c == 0 else sure(0.6 + 0.05 * c), mass=0.8)
        _read(d / "read_val.npz", val_lines, sure(0.9))

    # ck0 only: a second seed (its reader made with the first version of the reading data), a budget
    # without a control, r64 at two learning rates, a job still running, a job whose records are
    # missing, a debugging job on two passages
    d = _job(runs, "ck0", "control", "none", 100, 1, 0.3)
    _lm(d / "lm_test_canon.npz", verb, "canon", -1.4, lambda w: -1.4)
    d = _job(runs, "ck0", "write", "verb", 100, 1, 0.3)
    _lm(d / "lm_test_canon.npz", verb, "canon", -1.4, lambda w: -1.4)
    _lm(d / "lm_test_marked.npz", verb, "marked", -1.6, lambda w: -1.0)
    d = _job(runs, "ck0", "read", "verb", 300, 1, 3 / math.sqrt(300), share=15)
    _lm(d / "lm_test_canon.npz", verb, "canon", -2.0, lambda w: -2.0)
    _read(d / "read_test.npz", old, lambda i, r: 0.0)
    _read(d / "read_val.npz", old_val, lambda i, r: 0.0)
    d = _job(runs, "ck0", "write", "verb", 1000, 0, 3 / math.sqrt(1000))
    _lm(d / "lm_test_canon.npz", verb, "canon", -2.0, lambda w: -2.0)
    _lm(d / "lm_test_marked.npz", verb, "marked", -1.6, lambda w: -1.0)
    for lr, lp in ((3e-4, -1.5), (1e-4, -1.25)):
        d = _job(runs, "ck0", "control", "none", "r64", 0, lr)
        _lm(d / "lm_test_canon.npz", verb, "canon", lp, lambda w, lp=lp: lp)
        d = _job(runs, "ck0", "write", "verb", "r64", 0, lr)
        _lm(d / "lm_test_canon.npz", verb, "canon", -1.5, lambda w: -1.5)
        _lm(d / "lm_test_marked.npz", verb, "marked", -1.6, lambda w: -1.0)
    _job(runs, "ck0", "write", "verb", 3000, 0, 0.05, status="running")
    _job(runs, "ck0", "write", "verb", 30, 0, 3 / math.sqrt(30))
    d = _job(runs, "ck0", "write", "verb", 100, 0, 0.3, rows=2, suffix="__n2")
    _lm(d / "lm_test_canon.npz", verb[:2], "canon", -1.5, lambda w: -1.5)
    _lm(d / "lm_test_marked.npz", verb[:2], "marked", -1.6, lambda w: -1.0)
    return data, runs, ckpts


def selftest(tmp: Path | None, keep: bool) -> None:
    root = Path(tempfile.mkdtemp(prefix="e27_selftest_", dir=tmp))
    data, runs, ckpts = build_fixture(root)
    S = run(runs, data, root / "stats.json", ckpts, quiet=True)
    S = json.loads((root / "stats.json").read_text())
    jobs = {r["job_id"]: r for r in S["jobs"]}
    n = [0]

    def eq(got, want, what, tol=2e-4):
        n[0] += 1
        ok = got is None if want is None else got is not None and abs(got - want) <= tol
        assert ok, f"{what}: got {got}, expected {want}"

    # --- the fixture: 18 places (6 of each word), 48 ordinary tokens (24 in places), 72 marked (48)
    assert S["n_jobs"] == 5 * 4 - 1 + 10 and S["n_debug"] == 1, (S["n_jobs"], S["n_debug"])
    assert not any("k3000" in j for j in jobs), "a job that is still running was scored"
    b = S["bands"]["verb"]  # counts in train: C 1, B 4, A 10 -> one word per band
    assert b["upper_count"] == [1, 4, 10] and b["n_places"] == [6, 6, 6], b

    # --- writing, ck0, k 100, seed 0 against its control
    w = jobs["ck0__write__verb__k100__s0__lr0.3"]["write"]
    # adapter on marked: 24 x 1.6 + 6 x (2 x 0.5) + 6 x (3 x 1.0) + 6 x (3 x 2.0) = 38.4 + 60 = 98.4
    # control on canon 48 x 1.5 = 72; published checkpoint on canon 48 x 2 = 96
    eq(w["extra_nats"]["v"], (98.4 - 72) / 18, "extra_nats")
    eq(w["extra_pct"]["v"], 100 * (98.4 / 72 - 1), "extra_pct", 2e-3)
    eq(w["extra_untr_nats"]["v"], (98.4 - 96) / 18, "extra_untr_nats")
    eq(w["extra_untr_pct"]["v"], 2.5, "extra_untr_pct", 2e-3)
    eq(w["site_nats"]["v"], 60 / 18, "site_nats")
    eq(w["site_p"]["v"], 100 * (math.exp(-1) + math.exp(-3) + math.exp(-6)) / 3, "site_p", 2e-3)
    eq(
        w["site_top1"]["v"], 100 * 12 / 18, "site_top1", 6e-3
    )  # one place per passage has a wrong top-1
    eq(w["away_pct"]["v"], 100 * (1.65 / 1.5 - 1), "away_pct", 2e-3)
    # at the places: A 1.0 - 1.5, B 3.0 - 1.5, C 6.0 - 2 x 1.5; outside: 24 x (1.6 - 1.5) / 18
    for band, want in (("rare", 3.0), ("middle", 1.5), ("common", -0.5)):
        eq(w["by_freq"][band], want, f"by_freq {band}")
    eq(w["extra_at_nats"], (3.0 + 1.5 - 0.5) / 3, "extra_at_nats")
    eq(w["extra_rest_nats"], 2.4 / 18, "extra_rest_nats")
    assert (w["n"], w["n_places"]) == (6, 18) and "vs_control_lr" not in w
    # the interval: per passage, adapter loss - control loss is 4.4, 4.4, 1.0, 1.0, 7.8, 7.8 over 3 places
    num = np.array([4.4, 4.4, 1.0, 1.0, 7.8, 7.8])
    lo, hi = np.percentile((L.boot_w(6) @ num) / (L.boot_w(6) @ np.full(6, 3.0)), [2.5, 97.5])
    eq(w["extra_nats"]["lo"], lo, "extra_nats lo")
    eq(w["extra_nats"]["hi"], hi, "extra_nats hi")
    assert w["extra_nats"]["lo"] < w["extra_nats"]["v"] < w["extra_nats"]["hi"]
    c = jobs["ck0__write__verb__k100__s0__lr0.3"]["canon"]  # (24 x 1.65 + 24 x 1.5) / 48 = 1.575
    eq(c["nats_tok"]["v"], 1.575, "canon nats_tok")
    eq(c["d_base_pct"]["v"], 100 * (1.575 / 2 - 1), "canon d_base_pct", 2e-3)
    eq(c["d_control_pct"]["v"], 100 * (1.575 / 1.5 - 1), "canon d_control_pct", 2e-3)
    eq(c["d_control"]["v"], 0.075, "canon d_control")
    r = jobs["ck0__write__verb__k100__s0__lr0.3"]
    assert r["val"] == {"steps": [34, 68, 135, 270, 540], "loss": [3.0, 2.8, 2.6, 2.4, 2.25]}, r[
        "val"
    ]
    eq(r["val_final"], 2.25, "val_final")
    eq(r["score"], (98.4 - 72) / 18, "score of a writing job")

    # --- records that are not there: nulls, never a crash
    w = jobs["ck0__write__verb__k1000__s0__lr0.0949"]["write"]  # no control at k 1000
    assert w["extra_nats"] is None and w["extra_pct"] is None and w["away_pct"] is None and w["by_freq"] is None  # fmt: skip
    eq(w["extra_untr_nats"]["v"], (38.4 + 48 - 96) / 18, "extra_untr_nats without a control")
    assert jobs["ck0__write__verb__k1000__s0__lr0.0949"]["canon"]["d_control"] is None
    w = jobs["ck4__write__verb__k100__s0__lr0.3"]["write"]  # ck4 has no control at all
    assert w["extra_nats"] is None and w["extra_untr_nats"] is not None
    bad = jobs["ck0__write__verb__k30__s0__lr0.548"]  # job.json says done, the records are missing
    assert set(bad["errors"]) == {"canon", "write"} and bad["write"] is None and bad["score"] is None  # fmt: skip
    dbg = jobs["ck0__write__verb__k100__s0__lr0.3__n2"]  # two passages (6 places), no partner
    assert dbg["debug"] and dbg["write"]["n"] == 2 and dbg["write"]["n_places"] == 6
    assert dbg["write"]["extra_nats"] is None and dbg["canon"]["d_base"] is None
    eq(dbg["write"]["site_nats"]["v"], (2 + 3 + 3) / 3, "site_nats of a debugging job")

    # --- r64: the control with the same rate, and each control by rate
    w = jobs["ck0__write__verb__kr64__s0__lr0.0003"]["write"]  # adapter 38.4 + 48 = 86.4
    eq(w["extra_nats"]["v"], (86.4 - 72) / 18, "r64 extra_nats")
    eq(w["vs_control_lr"]["0.0003"]["extra_nats"]["v"], (86.4 - 72) / 18, "r64 against 3e-4")
    eq(w["vs_control_lr"]["0.0001"]["extra_nats"]["v"], (86.4 - 60) / 18, "r64 against 1e-4")
    assert jobs["ck0__write__verb__kr64__s0__lr0.0003"]["k_numbers"] == 64 * N_FULL

    # --- the published checkpoint: before training, both sides the same model
    u = jobs["ck0__base__none__k0__s0__lr0"]["marks"]
    eq(u["verb"]["write"]["extra_nats"]["v"], (48 + 4 * 48 - 96) / 18, "before: extra_nats")
    eq(u["verb"]["write"]["extra_pct"]["v"], 150.0, "before: extra_pct", 2e-3)
    eq(u["verb"]["write"]["extra_untr_nats"]["v"], 8.0, "before: extra_untr_nats")
    eq(u["verb"]["write"]["site_nats"]["v"], 4 * 48 / 18, "before: site_nats")
    eq(u["verb"]["write"]["site_top1"]["v"], 100.0, "before: site_top1")
    assert u["verb"]["write"]["away_pct"] is None
    for band, want in (("rare", 12 - 4), ("middle", 12 - 2), ("common", 8 - 2)):
        eq(u["verb"]["write"]["by_freq"][band], want, f"before: by_freq {band}")
    eq(
        u["v_verb"]["write"]["extra_nats"]["v"],
        (48 + 3 * 66 - 96) / 18,
        "before: visible extra_nats",
    )
    eq(u["verb"]["read"]["loss"]["v"], math.log(2), "before: read loss")  # yes = no everywhere
    eq(u["verb"]["read"]["loss_full"]["v"], -math.log(0.005), "before: read loss_full")
    eq(u["verb"]["read"]["bal_acc"]["v"], 50.0, "before: bal_acc")
    eq(u["verb"]["read"]["auroc"], 50.0, "before: auroc")
    eq(u["verb"]["read"]["answer_mass"], 0.01, "before: answer_mass")

    # --- reading, ck0, seed 0: the headline mix wm 1/2, plain 1/6, mis_few 1/6, mis_match 1/6
    r = jobs["ck0__read__verb__k300__s0__lr0.173__m15"]["read"]
    wm = (4 * -math.log(0.75) + 2 * -math.log(0.25)) / 6
    plain = (5 * -math.log(0.9) + math.log(2)) / 6
    few = (3 * -math.log(0.25) + 3 * -math.log(0.75)) / 6
    match = (1 * -math.log(0.25) + 5 * -math.log(0.75)) / 6
    new, v1 = 0.5 * wm + (plain + few + match) / 6, 0.5 * wm + 0.25 * plain + 0.25 * few
    eq(r["loss"]["v"], new, "read loss")
    eq(r["loss_full"]["v"], new - math.log(0.8), "read loss_full")
    eq(r["loss_mix_v1"]["v"], v1, "read loss on the first mix")
    eq(r["loss_full_mix_v1"]["v"], v1 - math.log(0.8), "read loss_full on the first mix")
    eq(r["bal_acc"]["v"], 50 * (4 / 6 + 1), "bal_acc", 6e-3)
    eq(r["bal_acc_mix"]["v"], 50 * (4 / 6 + (1 + 3 / 6 + 5 / 6) / 3), "bal_acc_mix", 6e-3)
    eq(
        r["auroc"], 100 * (4 * 6 + 2 * 5) / 36, "auroc", 6e-3
    )  # 2 wm at -ln 3 lose to the plain tie at 0
    for k, want in (("wm", 400 / 6), ("plain", 0.0), ("mis_few", 50.0), ("mis_rate", 200 / 6), ("c_cut", 100.0), ("mis_match", 100 / 6)):  # fmt: skip
        eq(r["called"][k], want, f"called {k}", 6e-3)
    assert r["kinds"]["c_cut"]["n"] == 4 and r["n"] == 34 and r["n_passages"] == 6 and r["matches_data_file"] is True  # fmt: skip
    assert r["loss"]["lo"] < r["loss"]["v"] < r["loss"]["hi"]
    assert r["bal_acc_mix"]["lo"] <= r["bal_acc_mix"]["v"] <= r["bal_acc_mix"]["hi"]
    eq(r["answer_mass"], 0.8, "answer_mass")
    eq(jobs["ck0__read__verb__k300__s0__lr0.173__m15"]["read_val"]["loss"]["v"], -math.log(0.9), "read_val loss")  # fmt: skip
    eq(jobs["ck0__read__verb__k300__s0__lr0.173__m15"]["canon"]["d_base_pct"]["v"], 0.0, "reader on ordinary text")  # fmt: skip

    # --- a reader whose records were made with the first version of the reading data (no mis_match):
    # no headline, the first mix is there, nothing crashes
    j1 = jobs["ck0__read__verb__k300__s1__lr0.173__m15"]
    r1 = j1["read"]
    assert r1["loss"] is None and r1["loss_full"] is None and r1["bal_acc_mix"] is None and j1["score"] is None, r1  # fmt: skip
    assert "errors" not in j1 and r1["n"] == 28 and r1["matches_data_file"] is None and "mis_match" not in r1["called"]  # fmt: skip
    eq(r1["loss_mix_v1"]["v"], math.log(2), "first-version record: loss on the first mix")
    eq(r1["bal_acc"]["v"], 50.0, "first-version record: bal_acc")
    assert j1["read_val"]["loss"] is None
    eq(j1["read_val"]["loss_mix_v1"]["v"], math.log(2), "first-version record: validation")

    # --- the reader that only counts tokens: threshold 10 from the training file (87.5%); on the test
    # file it calls every wm and every mis_match (12 tokens) a watermark, nothing else (8 tokens)
    (lb,) = S["length_baseline"]
    assert (lb["mark"], lb["share"], lb["threshold"], lb["train"]) == ("verb", 15, 10, {"n": 8, "n_wm": 4, "bal_acc": 87.5}), lb  # fmt: skip
    assert lb["test"]["called"] == {"wm": 100.0, "plain": 0.0, "mis_few": 0.0, "mis_rate": 0.0, "c_cut": 0.0, "mis_match": 100.0}, lb  # fmt: skip
    eq(lb["test"]["bal_acc"], 100.0, "length only: wm against plain")
    eq(lb["test"]["bal_acc_mix"], 50 + (100 - 100 / 3) / 2, "length only: the headline mix", 6e-3)
    eq(lb["test"]["bal_acc_mix_v1"], 100.0, "length only: the first mix")

    # --- cells: seed means, how many seeds each measure rests on, which seeds have the headline
    cells = {(c["checkpoint"], c["objective"], c["mark"], c["k"], c["share"], c["lr"]): c for c in S["cells"]}  # fmt: skip
    c = cells["ck0", "write", "verb", 100, None, 0.3]
    assert (
        c["seeds"] == [0, 1] and c["n"]["extra_nats"] == 2 and c["default_lr"] and c["plan_lr"]
    ), c
    assert c["seeds_used"] == [0, 1] and c["partial"] is False
    eq(c["mean"]["extra_nats"], ((98.4 - 72) / 18 + (86.4 - 67.2) / 18) / 2, "cell extra_nats")
    c = cells["ck0", "write", "verb", 1000, None, 3 / math.sqrt(1000)]
    assert c["mean"]["extra_nats"] is None and c["n"]["extra_nats"] == 0 and c["n"]["extra_untr_nats"] == 1  # fmt: skip
    assert c["seeds_used"] == [] and c["partial"] is True  # its one seed has no control
    c = cells["ck0", "read", "verb", 300, 15, 3 / math.sqrt(300)]
    eq(c["mean"]["loss"], new, "cell read loss: seed 1 has no headline")
    assert c["seeds"] == [0, 1] and c["seeds_used"] == [0] and c["partial"] is True and c["n"]["loss"] == 1, c  # fmt: skip
    eq(c["mean"]["loss_mix_v1"], (v1 + math.log(2)) / 2, "cell read loss on the first mix")
    eq(c["mean"]["called_mis_few"], 25.0, "cell called_mis_few", 6e-3)
    eq(c["mean"]["called_mis_match"], 100 / 6, "cell called_mis_match", 6e-3)
    assert ("ck0", "control", "none", "r64", None, 1e-4) in cells and len(S["base"]) == 5

    # --- trend over the five checkpoints (exact p: one ordering in n!)
    t = {(x["objective"], x["mark"], x["k"], x["measure"]): x for x in S["trend"] if x["stage"] == "pretrain"}  # fmt: skip
    x = t["write", "verb", 100, "extra_nats"]  # rises; ck4 has no control: 4 points
    assert (x["n"], x["complete"]) == (4, False)
    eq(x["rho"], 1.0, "trend rho")
    eq(x["p_greater"], 1 / 24, "trend p_greater", 1e-9)
    x = t["write", "verb", 100, "extra_untr_nats"]
    assert (x["n"], x["complete"]) == (5, True)
    eq(x["p_greater"], 1 / 120, "trend p_greater, 5 points", 1e-9)
    x = t["read", "verb", 300, "loss"]  # falls: 0.64, 0.43, 0.36, 0.29, 0.22
    eq(x["rho"], -1.0, "read trend rho")
    eq(x["p_less"], 1 / 120, "read trend p_less", 1e-9)
    eq(x["last"], -math.log(0.8), "read loss at ck4")
    eq(t["write", "verb", "before", "extra_nats"]["p_greater"], 1 / 120, "before-training trend", 1e-9)  # fmt: skip
    x = t["write", "verb", "before", "extra_nats_minus_visible"]  # 8(3 + c)/3 - 25/3
    eq(x["first"], 8.0 - 150 / 18, "minus visible")
    kh = {(x["checkpoint"], x["objective"], x["score"]): x for x in S["k_half"]}
    assert kh["ck0", "read", "bal_acc"]["status"] == "above"  # (83.3 + 50) / 2 at its one budget
    assert (
        kh["ck0", "read", "bal_acc_mix"]["status"] == "above"
    )  # 72.2, from the one seed that has it
    assert (kh["ck1", "read", "bal_acc_mix"]["status"], kh["ck1", "read", "bal_acc_mix"]["k_half"]) == ("below", 300)  # fmt: skip

    # --- the plan's learning rate. r64 was written at 3e-4 (extra loss 0.8 against its control)
    # and at 1e-4 (86.4 - 60 over 18 places). Without a calibration file the default rate is used ...
    assert S["plan_lr"]["source"] is None and S["plan_lr"]["by_budget"]["r64"] == 3e-4 and S["plan_lr"]["by_budget"]["100"] == 0.3  # fmt: skip
    assert cells["ck0", "write", "verb", "r64", None, 3e-4]["plan_lr"] and not cells["ck0", "write", "verb", "r64", None, 1e-4]["plan_lr"]  # fmt: skip
    x = t["write", "verb", "r64", "extra_nats"]
    eq(x["first"], (86.4 - 72) / 18, "trend at r64, default rate")
    eq(x["lr"], 3e-4, "trend at r64: its rate", 1e-12)
    # ... and with a calibration that chose 1e-4 the trend, the seed means' flag and "parameters
    # needed" follow it (--out given a folder: stats.json goes into it)
    (root / "calibration.json").write_text(json.dumps({"lr": {"r64": 1e-4}, "lr_chosen": {"r64": 1e-4}}))  # fmt: skip
    (root / "second").mkdir()
    S2 = run(runs, data, root / "second", ckpts, quiet=True, calibration=root / "calibration.json")
    assert (root / "second" / "stats.json").exists()
    assert S2["plan_lr"]["source"] and S2["plan_lr"]["by_budget"]["r64"] == 1e-4 and S2["plan_lr"]["by_budget"]["100"] == 0.3  # fmt: skip
    c2 = {(c["objective"], c["k"], c["lr"]): c for c in S2["cells"] if c["checkpoint"] == "ck0"}
    assert c2["write", "r64", 1e-4]["plan_lr"] and not c2["write", "r64", 3e-4]["plan_lr"] and c2["write", 100, 0.3]["plan_lr"]  # fmt: skip
    x = next(x for x in S2["trend"] if (x["objective"], x["k"], x["measure"]) == ("write", "r64", "extra_nats"))  # fmt: skip
    eq(x["first"], (86.4 - 60) / 18, "trend at r64, the calibration's rate")
    eq(x["lr"], 1e-4, "trend at r64: the calibration's rate", 1e-12)
    table(S2)
    print(f"selftest passed: {n[0]} expected values and the structure checks ({S['n_jobs']} made-up jobs in {root})")  # fmt: skip
    if not keep:
        import shutil

        shutil.rmtree(root)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", nargs="?", default="run", choices=("run", "selftest"))
    ap.add_argument("--runs", type=Path, default=L.RUNS)
    ap.add_argument("--data", type=Path, default=L.DATA)
    ap.add_argument("--out", type=Path, default=L.RES / "stats.json", help="a file, or an existing folder (stats.json is put in it)")  # fmt: skip
    ap.add_argument("--calibration", type=Path, default=L.RES / "calibration.json",
                    help="names the learning rate per budget (`lr`, `lr_chosen`); if the file is not there, the defaults")  # fmt: skip
    ap.add_argument("--checkpoints", type=Path, help="default: results/e27_wordsplit_olmo/checkpoints.json, else E26's")  # fmt: skip
    ap.add_argument("--tmp", type=Path, help="selftest: where the made-up records go (default: the system's temporary folder)")  # fmt: skip
    ap.add_argument("--keep", action="store_true", help="selftest: keep the made-up records")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(a.tmp, a.keep)
    else:
        run(a.runs, a.data, a.out, a.checkpoints, calibration=a.calibration)


if __name__ == "__main__":
    main()
