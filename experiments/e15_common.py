"""E15 (sparse rewiring): names, paths, the configuration grid and the statistics shared by the
driver and the report. No model code here (that is experiments/e15_lib.py, run only on Modal).

Data format used everywhere in E15 (built by e15_data.py from E2 / E6 / E7 files):
  frames  {name: {"pre": ids, "suf": ids, "ans": [id0, id1]}}   a question wording around a core
  item    {"id", "seqs": {"pos": core ids, "neg": core ids, ...}, "fr": [frame names], "meta"}
A prompt is frame.pre + core + frame.suf; the next token is the answer. For conversation items
"pos" = native ids (correct answer ans[0] = "live") and "neg" = strict replay (ans[1] = "replay").
For isolated strings "pos" = canonical cut (ans[0] = "canonical"), "neg" = another cut.
score s = logit(ans[0]) - logit(ans[1]); a side with label 0 is called correctly iff s > 0.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results" / "e15_rewire", ROOT / "figures"
MODELS = {"q38": "Qwen/Qwen3.8-27B", "q36": "Qwen/Qwen3.6-35B-A3B"}
H200_PER_HOUR = 4.54  # USD, the rate used in results/validation and results/e8_replicate
N_BOOT = 2000

# ----------------------------------------------------------------------------- recipe

ORIG = {  # the original case study (train.py --arm reread, run v2_reread_l06e-4_lr3e-3_s2)
    "rank": 4,
    "lr": 3e-3,
    "mask_lr": 0.1,
    "l0": 6e-4,
    "warmup": 20,
    "batch_pairs": 8,
    "init_log_alpha": 1.0,
    "clip": 1.0,
}
STAGE_STEPS, FREEZE_LAST = 350, 25  # x 4 stages = the original's 1,400 steps / 100 frozen
STAGES = ("s1_syn", "s2_span", "s3_near", "s4_full")
SIZES = (8, 32, 128, 512, 2048)
PENALTIES = (1e-4, 6e-4, 3e-3, 1e-2, 3e-2, 1e-1)  # extended upwards after tuning (PREREG)


def curriculum(n_total: int, steps: int = STAGE_STEPS, freeze: int = FREEZE_LAST, dense: int = 0) -> tuple:  # fmt: skip
    """(data spec, stages) of the four-stage curriculum with n_total pairs in all. Every stage
    after the first draws half of its pairs from the earlier stages (equal shares)."""
    n = n_total // 4
    data = {s: {"file": f"e15_train_q38_{s}", "n": n} for s in STAGES}
    stages = []
    for k, s in enumerate(STAGES):
        mix = {s: 1.0} if k == 0 else {s: 0.5, **{p: 0.5 / k for p in STAGES[:k]}}
        stages.append({"name": s, "steps": steps, "freeze_last": freeze, "dense_warmup": dense, "mix": mix})  # fmt: skip
    return data, stages


def plain(pool: str, n: int, steps: int = STAGE_STEPS, freeze: int = FREEZE_LAST, dense: int = 0) -> tuple:  # fmt: skip
    """(data spec, stages) of the original single-stage recipe on one pool of pairs."""
    return {pool: {"file": f"e15_train_q38_{pool}", "n": n}}, [
        {
            "name": pool,
            "steps": steps,
            "freeze_last": freeze,
            "dense_warmup": dense,
            "mix": {pool: 1.0},
        }
    ]


# Two-phase recipe (results/e15_rewire/PREREG.md, amendment 1): dense stage(s) in which every
# neuron's read change learns with all gates on, then ONE selection stage = the original recipe.
DENSE_STEPS, DENSE_LR = 400, 2e-4  # chosen on char_val (runs tune2_*, tune3_*)
TASK_POOL = {"plain": "s4_full", "hash": "s4_full", "char": "char", "canon": "canon"}


def pools(task: str, n: int) -> dict:
    """Data spec of a task with n training pairs in all ("cur": n/4 per curriculum stage)."""
    if task == "cur":
        return {s: {"file": f"e15_train_q38_{s}", "n": n // 4} for s in STAGES}
    return {TASK_POOL[task]: {"file": f"e15_train_q38_{TASK_POOL[task]}", "n": n}}


def mixes(task: str) -> list[tuple[str, dict]]:
    """(stage name, sampling mix over pools) per curriculum stage; one stage for other tasks."""
    if task != "cur":
        return [(TASK_POOL[task], {TASK_POOL[task]: 1.0})]
    return [(s, {s: 1.0} if k == 0 else {s: 0.5, **{p: 0.5 / k for p in STAGES[:k]}}) for k, s in enumerate(STAGES)]  # fmt: skip


def dense_stages(task: str, steps: int = DENSE_STEPS, lr: float = DENSE_LR) -> list[dict]:
    return [{"name": f"{s}_dense", "kind": "dense", "steps": steps, "lr": lr, "mix": mix} for s, mix in mixes(task)]  # fmt: skip


def select_stage(task: str, steps: int = STAGE_STEPS, freeze: int = FREEZE_LAST, **kw) -> dict:
    s, mix = mixes(task)[-1]
    return {"name": s, "steps": steps, "freeze_last": freeze, "mix": mix, **kw}


# ----------------------------------------------------------------------------- io


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists() and Path(f"{path}.gz").exists():
        path = Path(f"{path}.gz")
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if path.suffix == ".gz":  # mtime 0: rebuilding gives byte-identical files
        with (
            path.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f,
        ):
            f.write(text.encode())
    else:
        path.write_text(text)


# ----------------------------------------------------------------------------- statistics


def auroc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    _, inv, cnt = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(recs: list[dict], n_boot: int = N_BOOT, a: str = "pos", b: str = "neg") -> dict | None:
    """E2's metrics on (item x wording) records with bootstrap CIs over items.
    acc     single-context accuracy against each side's label (ties count half)
    paired  share of records where the label-0 side scores higher (only where labels differ)
    auroc   scores of label-0 sides against label-1 sides, pooled
    say0_a / say0_b  share of side a / side b called ans[0] ("live"); shift = mean s_a - s_b."""
    recs = [r for r in recs if a in r["s"] and b in r["s"]]
    if not recs:
        return None
    sa, sb = np.array([r["s"][a] for r in recs]), np.array([r["s"][b] for r in recs])
    la = np.array([r.get("lab", {}).get(a, 0) for r in recs])
    lb = np.array([r.get("lab", {}).get(b, 1) for r in recs])
    groups = defaultdict(list)
    for i, r in enumerate(recs):
        groups[r["id"]].append(i)
    groups = [np.array(g) for g in groups.values()]

    def hit(s, lab):  # 1 if the side is called as its label says, 0.5 on an exact tie
        return np.where(s == 0, 0.5, ((s > 0) == (lab == 0)).astype(float))

    def stat(ix):
        x, y, lx, ly = sa[ix], sb[ix], la[ix], lb[ix]
        d = lx != ly
        sgn = np.where(lx[d] == 0, 1.0, -1.0) * (x[d] - y[d])
        s0 = np.concatenate([x[lx == 0], y[ly == 0]])
        s1 = np.concatenate([x[lx == 1], y[ly == 1]])
        return (
            (hit(x, lx).mean() + hit(y, ly).mean()) / 2,
            ((sgn > 0).mean() + 0.5 * (sgn == 0).mean()) if d.any() else np.nan,
            auroc(s0, s1),
            (x > 0).mean() + 0.5 * (x == 0).mean(),
            (y > 0).mean() + 0.5 * (y == 0).mean(),
            (x - y).mean(),
        )

    est = stat(np.arange(len(recs)))
    rng = np.random.default_rng(0)
    bs = np.array([stat(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(n_boot)])  # fmt: skip
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    out = {"n_items": len(groups), "n_records": len(recs)}
    for k, name in enumerate(["acc", "paired", "auroc", "say0_a", "say0_b", "shift"]):
        out[name] = [float(est[k]), float(lo[k]), float(hi[k])]
    return out


def fmt(m: dict | None, key: str = "acc", pct: bool = True) -> str:
    if m is None or key not in m or np.isnan(m[key][0]):
        return "-"
    f = 100 if pct else 1
    d = 1 if pct else 3
    return f"{f * m[key][0]:.{d}f} [{f * m[key][1]:.{d}f}, {f * m[key][2]:.{d}f}]"
