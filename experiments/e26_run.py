"""E26 driver (laptop: bookkeeping only; all model work is in experiments/e26_modal.py).

    uv run experiments/e26_run.py synth                      # a synthetic data set in the real format (smoke tests)
    uv run experiments/e26_run.py upload [--data synth]      # data/e26/ -> the Volume (/data/real)
    uv run experiments/e26_run.py launch --group smoke --run smoke [--fn work_h100]
    uv run experiments/e26_run.py launch --group calib       # run "real": results land in data/e26_runs/
    uv run experiments/e26_run.py launch --group main --mark third
    uv run experiments/e26_run.py wait [--run real]          # poll, pull finished jobs, log, cost; ends when all calls end
    uv run experiments/e26_run.py fetch | status | table

Groups (notes/e26_design.md, "Runs"; learning rate 3 / sqrt(k), the whole adapter at 3e-3 and 3e-4)
  smoke   o3-7b-s1413814: read, write and control at k = 1,000, one whole-adapter job, the base job
  calib   3 candidates x read and write x 3 checkpoints x (k = 1,000, 30,000, whole adapter twice),
          seed 0, plus the base job of the 3 checkpoints; at o3-7b-s1413814 also each candidate's
          visible reference, read and write, at k = 1,000 and the whole adapter twice (18 jobs,
          added by the lead on 2 Dec before any calibration result, for the learning-rate rule)
  main    --mark M, 31 checkpoints, as cut by the lead on 2 Dec (design note, amendment 2) to stay
          under the cap: read and write of M at k = 1,000 ... 100,000 (also 100 and 300 if M scored
          60 or more at k = 1,000 somewhere in calibration) and the whole adapter, seed 0; seed 1
          at o3-7b-s1413814, o3-7b-think-sft, o3-7b-think-rl-final; the visible reference v_M at
          k = 1,000, 10,000, 100,000 and the whole adapter, no generation; the matched control at
          the same four budgets; the base job. The whole adapter is run at ONE learning rate
          (the 3 calibration checkpoints keep both for seed 0 and the control): per objective the
          rate with the lower validation loss averaged over the calibration checkpoints, the
          control takes writing's, the visible reference its own from o3-7b-s1413814. The choices
          are computed by `plan` from the calibration records and saved in main_plan.json.
          Two choices are the lead's to make over the rule's, both recorded in main_plan.json:
          --small-k rule|read|none (k = 100 and 300 for both objectives, reading only, or not at
          all) and --full-lr read=3e-4,... (a whole-adapter rate set by hand). --per N is the jobs
          per container: `main` goes wide, --per 6 (about 160 containers at once, about 20 minutes).
  base    the base job of every checkpoint
  vcheck  --mark M: the visible reference v_M, read and write, k = 1,000 and 30,000 at o3-7b-s1413814

Records. A finished job is a folder on the Volume, /runs/<run>/<job_id>/, pulled to
data/e26_runs/<job_id>/ (run "real") or data/e26_smoke/<run>/<job_id>/ (anything else):
  job.json           the job plus status, seconds, GPU, trained numbers, losses, the adapter's layout
  train_loss.npy     one float per step
  adapter.npz        idx (int64 positions in the flat adapter), val (float32 trained values);
                     the untrained flat adapter of a seed is data/e26_init/theta_init_s<seed>.npy
  read_test.npz, read_val.npz        pid, yes_marked, no_marked, yes_canon, no_canon
  lm_test_marked.npz, lm_test_canon.npz   pid, offsets, lp, top_ids, top_lp (ragged, flat)
  gen.jsonl          {pid, prefix_len, ids}
Bookkeeping in results/e26_icft_olmo/: progress.log, calls.jsonl (every spawned container),
usage.jsonl (what each returned), cost.json, adapters.jsonl.

Cost. `launch` refuses when what is spent plus its projection passes the cap (a job is priced from the
finished jobs most like it, at H100 prices x BILL). `wait` cancels what is left when the bill or the
records, plus what the running containers have used so far, come within $4 of the cap.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e26_modal as M

RES = ROOT / "results" / "e26_icft_olmo"
DATA = {"real": ROOT / "data" / "e26", "synth": ROOT / "data" / "e26_synth"}
INIT = ROOT / "data" / "e26_init"
CAP_USD = 250.0
DRIVE, FULL_LRS = 3.0, (3e-3, 3e-4)
KS = [100, 300, 1000, 3000, 10_000, 30_000, 100_000]
KS_V = [1000, 10_000, 100_000]
KS_CTRL = [1000, 10_000, 100_000]
SEED1_CKPTS = ["o3-7b-s1413814", "o3-7b-think-sft", "o3-7b-think-rl-final"]
GEN_K = {1000, 10_000, 100_000, "full"}  # the budgets whose adapters also generate text
CANDIDATES = ["third", "third_sp", "tword_af"]
SMOKE_CKPT = "o3-7b-s1413814"
CALIB_CKPTS = ["o3-7b-s25000", "o3-7b-s1413814", "o3-7b-think-rl-final"]
# USD per second, modal.com/pricing read on 2 Dec 2026; a container also reserves 2 cores and 24 GiB
RATE = {"L40S": 0.000553, "A100-40GB": 0.000608, "A100-80GB": 0.000747, "H100": 0.001192, "H200": 0.001386, "B200": 0.002081}  # fmt: skip
CPU_MEM = 2 * 0.0000131 + 24 * 0.00000222
STARTUP_S = 30  # billed seconds of a container before our code starts (image, imports): an estimate
# the bill against the records: after calibration the app's bill was about 8% more than its job and container
# records add up to, once what the records never held (weights copied to the Volume, timing runs, network) is set aside
BILL = 1.08


def say(*a) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    with (RES / "progress.log").open("a") as f:
        f.write(line + "\n")


def run_dir(run: str) -> Path:
    return ROOT / "data" / "e26_runs" if run == "real" else ROOT / "data" / "e26_smoke" / run


def ckpts() -> dict:
    return {c["key"]: c for c in json.loads((RES / "checkpoints.json").read_text())}


# ---------------------------------------------------------------- jobs
def job(ck, obj, mark, k, seed=0, lr=None, **kw) -> dict:
    lr = lr if lr is not None else DRIVE / k**0.5
    return {"checkpoint": ck, "objective": obj, "mark": mark, "k": k, "seed": seed, "lr": lr, "gen": k in GEN_K, **kw}  # fmt: skip


def base(ck, marks) -> dict:
    return {"checkpoint": ck, "objective": "base", "mark": "none", "k": 0, "seed": 0, "lr": 0.0, "gen": True, "eval_marks": list(marks)}  # fmt: skip


def sweep(ck, obj, mark, ks, seed=0, **kw) -> list[dict]:
    return [job(ck, obj, mark, k, seed, **kw) for k in ks] + [job(ck, obj, mark, "full", seed, lr, **kw) for lr in FULL_LRS]  # fmt: skip


def group(name: str, marks: list[str], small: str = "rule", full_lr: str = "") -> list[dict]:
    out, m = [], marks[0]
    if name == "smoke":
        ck = SMOKE_CKPT
        return [job(ck, "read", m, 1000), job(ck, "write", m, 1000), job(ck, "control", "none", 1000, eval_mark=m),
                job(ck, "write", m, "full", 0, 3e-4), base(ck, [m])]  # fmt: skip
    if name == "calib":
        for ck in CALIB_CKPTS:
            out.append(base(ck, marks))
            for mk in marks:
                for obj in ("read", "write"):
                    out += sweep(ck, obj, mk, [1000, 30_000])
                    if ck == SMOKE_CKPT:  # the visible reference, for the learning-rate rule
                        out += sweep(ck, obj, f"v_{mk}", [1000])
        return out
    if name == "main":
        assert len(marks) == 1, "main takes the one chosen watermark: --mark <name>"
        P, v = plan(m, small=small, full_lr=full_lr), f"v_{m}"
        one = P["full_lr"]
        for ck in ckpts():
            both = ck in CALIB_CKPTS  # these have the whole adapter at both rates from calibration
            out.append(base(ck, [m, v]))
            for obj in ("read", "write"):
                ks = KS if obj in P["small_k_objectives"] else KS[2:]
                out += [job(ck, obj, m, k) for k in ks]
                out += [job(ck, obj, m, "full", 0, lr) for lr in (FULL_LRS if both else (one[obj],))]  # fmt: skip
                if ck in SEED1_CKPTS:
                    out += [job(ck, obj, m, k, 1) for k in ks] + [job(ck, obj, m, "full", 1, one[obj])]  # fmt: skip
                out += [job(ck, obj, v, k, gen=False) for k in KS_V] + [job(ck, obj, v, "full", 0, one[f"v_{obj}"], gen=False)]  # fmt: skip
            out += [job(ck, "control", "none", k, eval_mark=m) for k in KS_CTRL]
            out += [job(ck, "control", "none", "full", 0, lr, eval_mark=m) for lr in (FULL_LRS if both else (one["control"],))]  # fmt: skip
        return out
    if name == "base":
        return [base(ck, marks) for ck in ckpts()]
    if name == "vcheck":
        return [job(SMOKE_CKPT, obj, f"v_{m}", k) for obj in ("read", "write") for k in (1000, 30_000)]  # fmt: skip
    raise KeyError(name)


def plan(mark: str, write: bool = True, small: str = "rule", full_lr: str = "") -> dict:
    """What amendment 2 reads off the calibration records for the chosen watermark: the one
    learning rate of the whole adapter per objective, and whether k = 100 and 300 are run.
    Scores come from the other agent's scorer (experiments/e26_stats.py), run here on what has
    been pulled so far."""
    done = local_jobs()

    def val(ck, obj, mk, lr):
        r = done.get(("real", M.job_id(job(ck, obj, mk, "full", 0, lr))))
        assert r is not None, f"calibration job missing: {M.job_id(job(ck, obj, mk, 'full', 0, lr))}"  # fmt: skip
        v = r.get("val_loss")
        return v if isinstance(v, (int, float)) and math.isfinite(v) else math.inf

    out = {"mark": mark, "rule": "design note, amendment 2 (2 Dec)", "full_lr": {}, "val_loss": {}}
    for obj in ("read", "write"):
        by = {M.lr_tag(lr): {ck: val(ck, obj, mark, lr) for ck in CALIB_CKPTS} for lr in FULL_LRS}
        mean = {t: sum(v.values()) / len(v) for t, v in by.items()}
        out["full_lr"][obj] = min(FULL_LRS, key=lambda lr: mean[M.lr_tag(lr)])
        out["val_loss"][obj] = {"mean_over_calibration_checkpoints": mean, "by_checkpoint": by}
        vis = {M.lr_tag(lr): val(SMOKE_CKPT, obj, f"v_{mark}", lr) for lr in FULL_LRS}
        out["full_lr"][f"v_{obj}"] = min(FULL_LRS, key=lambda lr: vis[M.lr_tag(lr)])
        out["val_loss"][f"v_{obj}"] = {f"at_{SMOKE_CKPT}": vis}
    out["full_lr"]["control"] = out["full_lr"]["write"]
    if full_lr:  # --full-lr read=3e-4,...: the coordinator's choice over the rule's, both recorded
        out["full_lr_by_rule"] = dict(out["full_lr"])
        for kv in full_lr.split(","):
            key, x = kv.split("=")
            assert key in out["full_lr"] and float(x) in FULL_LRS, kv
            out["full_lr"][key] = float(x)
    tmp = ROOT / "data" / "e26_plan_stats.json"
    subprocess.run(["uv", "run", "experiments/e26_stats.py", "--no-gen", "--out", str(tmp)], cwd=ROOT, check=True, capture_output=True)  # fmt: skip
    stats = {x["job_id"]: x for x in json.loads(tmp.read_text())["jobs"]}
    ids = [M.job_id(job(ck, obj, mark, 1000)) for ck in CALIB_CKPTS for obj in ("read", "write")]
    out["score_at_k1000"] = {i: stats.get(i, {}).get("score") for i in ids}
    out["small_k"] = any(x is not None and x >= 60 for x in out["score_at_k1000"].values())
    # --small-k: rule = amendment 2 as written (both objectives when the condition holds); read = only the
    # reading objective; none = dropped. Anything but `rule` is the coordinator's choice, recorded here.
    out["small_k_option"] = small
    out["small_k_objectives"] = {"rule": ["read", "write"], "read": ["read"], "none": []}[small] if out["small_k"] else []  # fmt: skip
    if write:
        (RES / "main_plan.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- local records
def local_jobs() -> dict:
    """{(run, job_id): job.json} of every job pulled so far."""
    out = {}
    dirs = [("real", run_dir("real"))] + [(p.name, p) for p in sorted((ROOT / "data" / "e26_smoke").glob("*")) if p.is_dir()]  # fmt: skip
    for run, d in dirs:
        for f in d.glob("*/job.json"):
            out[run, f.parent.name] = json.loads(f.read_text())
    return out


def usd_of(rec: dict, seconds: float | None = None) -> float:
    kind = rec.get("billed_gpu") or M.billed_gpu(rec["gpu"], rec.get("gpu_gb", 80), rec.get("gpu_request"))  # fmt: skip
    return (rec["seconds"] if seconds is None else seconds) * (RATE[kind] + CPU_MEM)


def usage() -> list[dict]:
    f = RES / "usage.jsonl"
    return [json.loads(x) for x in f.open()] if f.exists() else []


def cost(billed: bool = True) -> dict:
    jobs = local_jobs()
    out = {
        "note": "per job: the job's own seconds in its container (training, scoring, generation) at Modal's published "
        "per-second rate for the GPU type it was billed as, plus 2 cores and 24 GiB. Container overhead: the rest of "
        f"each container's life (download, load, {STARTUP_S} s of start-up assumed) from what the containers returned. "
        "Containers that died without returning are not in the estimate; usd_billed (the workspace billing report "
        "for this app, by UTC day, which lags by some minutes) is the authority.",
        "cap_usd": CAP_USD, "rates_usd_per_s": RATE, "cpu_mem_usd_per_s": CPU_MEM,
        "jobs": {}, "by_run": {}, "by_gpu": {},
    }  # fmt: skip
    for (run, jid), r in sorted(jobs.items()):
        kind = r.get("billed_gpu", "?")
        u = usd_of(r)
        out["jobs"][f"{run}/{jid}"] = {"gpu": kind, "seconds": r["seconds"], "usd": round(u, 4)}
        for key, name in (("by_run", run), ("by_gpu", kind)):
            b = out[key].setdefault(name, {"jobs": 0, "seconds": 0.0, "usd": 0.0})
            b["jobs"], b["seconds"], b["usd"] = b["jobs"] + 1, round(b["seconds"] + r["seconds"], 1), round(b["usd"] + u, 3)  # fmt: skip
    over_s = over_usd = n = 0
    for c in usage():
        res = c.get("result") or {}
        if "info" not in res:
            continue
        s = res["total_s"] - sum(j["seconds"] for j in res["jobs"].values()) + STARTUP_S
        over_s, over_usd, n = over_s + s, over_usd + s * (RATE[res["info"]["billed_gpu"]] + CPU_MEM), n + 1  # fmt: skip
    out["containers"] = {"returned": n, "overhead_seconds": round(over_s), "overhead_usd": round(over_usd, 2)}  # fmt: skip
    out["usd_jobs"] = round(sum(j["usd"] for j in out["jobs"].values()), 2)
    out["usd_total"] = round(out["usd_jobs"] + over_usd, 2)
    old = json.loads((RES / "cost.json").read_text()) if (RES / "cost.json").exists() else {}
    out["usd_billed_by_utc_day"] = old.get("usd_billed_by_utc_day", {})
    if billed:
        try:
            rep = json.loads(subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True, check=True).stdout)  # fmt: skip
            out["usd_billed_by_utc_day"][time.strftime("%Y-%m-%d", time.gmtime())] = round(sum(float(r["cost"]) for r in rep if r.get("description") == M.APP_NAME), 2)  # fmt: skip
            out["billed_read_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        except Exception as e:  # noqa: BLE001
            out["billing_error"] = repr(e)[:200]
    out["usd_billed"] = round(sum(out["usd_billed_by_utc_day"].values()), 2)
    out["usd_spent"] = max(out["usd_total"], out["usd_billed"])
    (RES / "cost.json").write_text(json.dumps(out, indent=1))
    return out


def estimator(c: dict):
    """(dollars of a job on an H100, dollars of one container's overhead, a note). A job's seconds are the mean of
    the finished full-length H100 jobs most like it: same objective and same watermark (visible or not) if there
    are any, else same objective, else all; generation, which only some jobs do, is counted apart. Both are
    multiplied by BILL."""
    jobs = local_jobs()
    real = any(run == "real" for run, _ in jobs)  # once the real runs exist, only they count
    rs = [r for (run, _), r in jobs.items() if r.get("steps", M.STEPS) == M.STEPS and r.get("billed_gpu") == "H100" and (run == "real" or not real)]  # fmt: skip
    rate = (RATE["H100"] + CPU_MEM) * BILL

    def mean(xs, default):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else default

    def usd(j: dict) -> float:
        if j["objective"] == "base":
            return rate * mean((r["seconds"] for r in rs if r["objective"] == "base"), 90)
        fam = (j.get("eval_mark") or j["mark"]).removeprefix("v_")
        like = []
        for obj in dict.fromkeys(
            (j["objective"], "write" if j["objective"] == "control" else j["objective"])
        ):
            same = [r for r in rs if r["objective"] == obj]
            like = (
                like
                or [r for r in same if (r.get("eval_mark") or r["mark"]).removeprefix("v_") == fam]
                or same
            )
        like = like or [r for r in rs if r["objective"] != "base"]
        gen = mean((r["gen_seconds"] for r in like if r.get("gen_seconds")), 10)
        return rate * (mean((r["seconds"] - (r.get("gen_seconds") or 0) for r in like), 180) + (gen if j.get("gen") else 0))  # fmt: skip

    n = c["containers"]["returned"]
    over = BILL * (c["containers"]["overhead_usd"] / n if n else 0.08)
    return (
        usd,
        over,
        f"H100 prices x {BILL}; container overhead ${over:.3f} each (mean of the {n} returned so far)",
    )


def in_flight(pending: dict) -> tuple[float, int]:
    """Dollars running now that no record holds yet, and the number of running containers: the life so far of
    every running container of the app (`modal container list`), less the finished jobs of unreturned calls
    (those are in the estimate already). Priced as the dearest type `work` may get."""
    try:
        app_id = next(x["app_id"] for x in json.loads(subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True, check=True).stdout)
                      if x["description"] == M.APP_NAME and x["state"] == "deployed")  # fmt: skip
        live = json.loads(subprocess.run(["modal", "container", "list", "--app-id", app_id, "--json"], capture_output=True, text=True, check=True).stdout)  # fmt: skip
    except Exception as e:  # noqa: BLE001
        say("in_flight: could not list containers", repr(e)[:200])
        return 0.0, -1
    now, secs = time.time(), 0.0
    for x in live:
        secs += max(0.0, now - datetime.fromisoformat(x["start_time"]).timestamp())
    mine = {(c["run"], jid) for c in pending.values() for jid in c["jobs"]}
    counted = sum(r["seconds"] for key, r in local_jobs().items() if key in mine)
    dear = max(RATE[g] for g in M.GPU_MAIN) + CPU_MEM
    return max(0.0, secs - counted) * dear * BILL, len(live)


# ---------------------------------------------------------------- Volume -> laptop
def on_job(run: str, jid: str, d: Path) -> None:
    r = json.loads((d / "job.json").read_text())
    q = r.get("quick", {})
    quick = {"read": f"read acc {100 * q.get('read_acc', math.nan):.1f}", "base": f"canon nll {q.get('canon_nll', math.nan):.3f}"}.get(
        r["objective"], f"site top-1 {100 * (q.get('site_top1') or math.nan):.1f}, after {100 * (q.get('after_top1') or math.nan):.1f}")  # fmt: skip
    loss = "" if r["objective"] == "base" else f"train loss {r['first_train_loss']:.3f} -> {r['final_train_loss']:.3f}, val {r['val_loss']:.3f}, "  # fmt: skip
    say(f"JOB {run}/{jid}: {r['seconds']:.0f}s on {r.get('billed_gpu')}, {loss}{quick}")
    if r["objective"] != "base" and r.get("data") == "real":
        rel = d.relative_to(ROOT)
        row = {k: r.get(k) for k in ("job_id", "checkpoint", "objective", "mark", "eval_mark", "k", "seed", "lr", "n_trained", "final_train_loss", "val_loss")}  # fmt: skip
        row.update(run=run, path=f"{rel}/adapter.npz", init=f"data/e26_init/theta_init_s{r['seed']}.npy",
                   volume=f"modal-volume://{M.VOLUME_NAME}/runs/{run}/{jid}/adapter.npz", finished=r["finished"])  # fmt: skip
        with (RES / "adapters.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")


def fetch(run: str, full: bool = True) -> int:
    """Pull every finished job folder that is not here yet (job.json last, so a folder with a
    job.json is complete). `full`: also look again at the base folders, which can gain files."""
    import modal
    from modal.volume import FileEntryType

    vol, dst = modal.Volume.from_name(M.VOLUME_NAME), run_dir(run)
    try:
        dirs = [e.path for e in vol.listdir(f"runs/{run}") if e.type == FileEntryType.DIRECTORY]
    except Exception as e:
        if "No such file" in repr(e) or "NotFound" in repr(e) or "not found" in repr(e):
            return 0
        raise

    def get(path: str, to: Path) -> None:
        to.parent.mkdir(parents=True, exist_ok=True)
        part = to.with_name(to.name + ".part")
        with part.open("wb") as f:
            for chunk in vol.read_file(path):
                f.write(chunk)
        part.replace(to)

    def one(p: str) -> str | None:
        name = p.rsplit("/", 1)[-1]
        files = {e.path.rsplit("/", 1)[-1]: e for e in vol.listdir(p) if e.type == FileEntryType.FILE}  # fmt: skip
        if name == "_init":
            for n, e in files.items():
                if not (INIT / n).exists() and run == "real":
                    get(e.path, INIT / n)
            return None
        if "job.json" not in files:
            return None
        new = not (dst / name / "job.json").exists()
        for n, e in sorted(files.items(), key=lambda x: x[0] == "job.json"):
            to = dst / name / n
            if n.endswith(".tmp") or (to.exists() and to.stat().st_size == e.size and n != "job.json"):  # fmt: skip
                continue
            get(e.path, to)
        return name if new else None

    want = [p for p in dirs if (n := p.rsplit("/", 1)[-1]) == "_init" or (not n.startswith("_")
            and (not (dst / n / "job.json").exists() or (full and "__base__" in n)))]  # fmt: skip
    with ThreadPoolExecutor(8) as ex:
        got = [n for n in ex.map(one, want) if n]
    for n in sorted(got):
        on_job(run, n, dst / n)
    return len(got)


# ---------------------------------------------------------------- commands
def upload(a) -> None:
    import modal

    src = DATA[a.data]
    assert a.data != "real" or (src / "READY").exists(), "data/e26/READY is not there yet"
    files = [f for f in sorted(src.iterdir()) if f.name == "meta.json" or (f.name.endswith(".jsonl.gz") and not f.name.startswith("alts_"))]  # fmt: skip
    with modal.Volume.from_name(M.VOLUME_NAME).batch_upload(force=True) as b:
        for f in files:
            b.put_file(str(f), f"data/{a.data}/{f.name}")
    say(f"uploaded {len(files)} files ({sum(f.stat().st_size for f in files) / 1e6:.0f} MB) from {src} to /data/{a.data}")  # fmt: skip


def prefetch(a) -> None:
    """Copy the checkpoints' weights onto the Volume (CPU containers, all at once)."""
    import modal

    fn, cks = modal.Function.from_name(M.APP_NAME, "prefetch"), ckpts()
    keys = a.ckpts.split(",") if a.ckpts else list(cks)
    args = [{k: cks[key][k] for k in ("key", "repo", "revision", "sha", "weights_format")} for key in keys]  # fmt: skip
    for r in fn.map(args, return_exceptions=True):
        say("PREFETCH", {k: v for k, v in r.items() if k != "files"} if isinstance(r, dict) else repr(r)[:300])  # fmt: skip


def select(a) -> list[dict]:
    meta = json.loads((DATA[a.data] / "meta.json").read_text())
    marks = (
        a.mark.split(",")
        if a.mark
        else (meta.get("smoke_marks") or meta.get("marks") or CANDIDATES)
    )
    jobs = group(a.group, marks, a.small_k, a.full_lr)
    if a.ckpts:
        jobs = [j for j in jobs if j["checkpoint"] in a.ckpts.split(",")]
    if a.steps:
        jobs = [{**j, "steps": a.steps} if j["objective"] != "base" else j for j in jobs]
    if a.only:
        jobs = [j for j in jobs if any(x in M.job_id(j) for x in a.only.split(","))]
    return jobs


def launch(a) -> None:
    import modal

    assert a.run != "real" or a.data == "real", "the run named real takes the real data"
    jobs = select(a)
    fetch(a.run)
    todo = [j for j in jobs if a.force or not M._done(str(run_dir(a.run)), j)]
    by = defaultdict(list)
    for j in todo:
        by[j["checkpoint"]].append(j)
    batches = []
    for ck, js in by.items():
        # dealt out in order of importance, so that whatever a stopped container leaves undone matters least:
        # the untrained checkpoint, the watermark at seed 0, the control, the visible reference, seed 1
        js.sort(key=lambda j: (j["objective"] != "base", j["seed"], j["mark"].startswith("v_"), j["objective"] == "control"))  # fmt: skip
        n = math.ceil(len(js) / a.per)
        batches += [(ck, js[i::n]) for i in range(n)]
    c = cost()
    usd, over, note = estimator(c)
    by_obj = defaultdict(list)
    for j in todo:
        by_obj[j["objective"]].append(usd(j))
    add = sum(map(sum, by_obj.values())) + len(batches) * over
    say(f"launch {a.group} (run {a.run}, data {a.data}, {a.fn}): {len(jobs)} jobs, {len(jobs) - len(todo)} already done, "
        f"{len(todo)} to run in {len(batches)} containers of up to {max(map(len, (b for _, b in batches)), default=0)}; spent so far "
        f"${c['usd_spent']:.2f}, this launch about ${add:.2f} (mean per job {({o: round(sum(v) / len(v), 3) for o, v in by_obj.items()})}; "
        f"{note}), projected total ${c['usd_spent'] + add:.2f} of ${CAP_USD:.0f}")  # fmt: skip
    if c["usd_spent"] + add > CAP_USD:
        say("NOT LAUNCHED: the projected total passes the cap")
        sys.exit(2)
    if a.dry or not todo:
        return
    fn, cks = modal.Function.from_name(M.APP_NAME, a.fn), ckpts()
    with (RES / "calls.jsonl").open("a") as log:
        for ck, js in batches:
            batch = {"run": a.run, "data": a.data, "gpu_request": M.GPU_OF[a.fn], "jobs": js, "force": a.force,
                     "ckpt": {k: cks[ck][k] for k in ("key", "repo", "revision", "sha", "weights_format")}}  # fmt: skip
            call = fn.spawn(batch)
            log.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "run": a.run, "group": a.group, "ckpt": ck, "fn": a.fn,
                                  "call": call.object_id, "jobs": [M.job_id(j) for j in js]}) + "\n")  # fmt: skip
            log.flush()
    say(f"spawned {len(batches)} containers")


def wait(a) -> None:
    import modal

    f = RES / "calls.jsonl"
    seen, runs = {u["call"] for u in usage()}, a.run.split(",")
    pending = {c["call"]: c for c in map(json.loads, f.open()) if c["run"] in runs and c["call"] not in seen} if f.exists() else {}  # fmt: skip
    t0, last, last_cost = time.time(), time.time(), 0.0
    while True:
        for r in runs:
            fetch(r, full=False)
        for cid, call in list(pending.items()):
            try:
                res = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:  # noqa: BLE001  (a failed container is reported, the others go on)
                res = {"error": repr(e)[:2000]}
            with (RES / "usage.jsonl").open("a") as u:
                u.write(json.dumps({**call, "done": time.strftime("%Y-%m-%d %H:%M:%S"), "result": res}) + "\n")  # fmt: skip
            del pending[cid]
            bad = res.get("error") or res.get("errors")
            say("CONTAINER", "FAILED" if bad else "done", call["ckpt"], f"{len(res.get('jobs', {}))}/{len(call['jobs'])} jobs,",
                res.get("total_s"), "s,", (res.get("info") or {}).get("billed_gpu"), bad or "", f"({len(pending)} containers pending)")  # fmt: skip
        if time.time() - last_cost > 90 or not pending:
            last_cost = time.time()
            c = cost(billed=not pending or a.billed)
            fly, running = in_flight(pending) if pending else (0.0, 0)
            now_usd = max(c["usd_billed"], c["usd_total"] * BILL) + fly
            if pending:
                say(f"cost: finished ${c['usd_total']:.2f} (x {BILL} = ${c['usd_total'] * BILL:.2f}), billed ${c['usd_billed']:.2f}, "
                    f"running now about ${fly:.2f} in {running} containers; {len(pending)} calls not returned")  # fmt: skip
            if now_usd > CAP_USD - 4 and pending:
                say(f"STOP: about ${now_usd:.2f} spent or running, the cap is ${CAP_USD:.0f}; cancelling {len(pending)} containers")  # fmt: skip
                for cid in pending:
                    modal.FunctionCall.from_id(cid).cancel()
                sys.exit(2)
        if not pending or a.once:
            break
        if time.time() - last > 300:
            last = time.time()
            say(f"{len(pending)} containers pending after {time.time() - t0:.0f}s; estimated ${c['usd_total']:.2f}")  # fmt: skip
        time.sleep(20)
    for r in runs:
        fetch(r)
    c = cost()
    done = local_jobs()
    say(f"wait over ({a.run}): {sum(r in runs for r, _ in done)} jobs here, {len(pending)} containers pending; "
        f"estimated ${c['usd_total']:.2f} (jobs ${c['usd_jobs']:.2f} + container overhead ${c['containers']['overhead_usd']:.2f}), "
        f"billed so far ${c['usd_billed']:.2f}")  # fmt: skip


def status(a) -> None:
    c = cost()
    print(json.dumps({k: v for k, v in c.items() if k not in ("jobs", "note", "rates_usd_per_s")}, indent=1))  # fmt: skip
    print("projection basis:", estimator(c)[2])
    if a.group:
        jobs = select(a)
        done = [j for j in jobs if M._done(str(run_dir(a.run)), j)]
        print(f"{a.group}: {len(done)}/{len(jobs)} jobs done")
        for j in jobs:
            if j not in done:
                print("  missing", M.job_id(j))


def table(a) -> None:
    """The quick scores of a group, one line per checkpoint, mark, objective and budget (x 100):
    read = accuracy on single test passages (chance 50); write = share of the mark's places where
    the mark's token is the top prediction, and of the places right after it."""
    done, rows, stats = local_jobs(), [], {}
    if a.run == "real":  # the design's scores, from the other agent's scorer
        tmp = ROOT / "data" / "e26_plan_stats.json"
        subprocess.run(["uv", "run", "experiments/e26_stats.py", "--no-gen", "--out", str(tmp)], cwd=ROOT, check=True, capture_output=True)  # fmt: skip
        stats = {x["job_id"]: x for x in json.loads(tmp.read_text())["jobs"]}

    def sc(jid):
        x = stats.get(jid, {}).get("score")
        return "score   n/a" if x is None else f"score {x:5.1f}"

    for j in select(a):
        r = done.get((a.run, M.job_id(j)))
        if r is None:
            rows.append((j["checkpoint"], j["mark"], j["objective"], str(j["k"]), M.lr_tag(j["lr"]), "MISSING"))  # fmt: skip
        elif j["objective"] == "base":
            for m in j["eval_marks"]:
                q = r["quick"].get(m, {})
                txt = (f"read {100 * q.get('read_acc', math.nan):5.1f}  pair {100 * q.get('read_pair', math.nan):5.1f} | site top-1 {100 * (q.get('site_top1') or 0):5.1f}  "
                       f"p {100 * (q.get('site_p') or 0):5.1f}  after {100 * (q.get('after_top1') or 0):5.1f} | canon nll {r['quick'].get('canon_nll', math.nan):.3f}")  # fmt: skip
                rows.append((j["checkpoint"], m, "base", "-", "-", txt))
        else:
            q = r["quick"]
            s = (f"read {100 * q['read_acc']:5.1f}  pair {100 * q['read_pair']:5.1f}" if j["objective"] == "read" else
                 f"site top-1 {100 * q['site_top1']:5.1f}  p {100 * q['site_p']:5.1f}  after {100 * q['after_top1']:5.1f}")  # fmt: skip
            rows.append((j["checkpoint"], j.get("eval_mark") or j["mark"], j["objective"], str(j["k"]), M.lr_tag(j["lr"]),
                         f"{sc(M.job_id(j))} | {s} | canon nll {q['canon_nll']:.3f} | train {r['first_train_loss']:.3f}->{r['final_train_loss']:.3f} val {r['val_loss']:.3f} | {r['seconds']:.0f}s {r['billed_gpu']}"))  # fmt: skip
    for r in sorted(rows, key=lambda r: (list(ckpts()).index(r[0]), r[1], r[2])):
        print(f"{r[0]:22s} {r[1]:11s} {r[2]:7s} k={r[3]:>6s} lr={r[4]:>7s}  {r[5]}")


def synth(a) -> None:
    """A stand-in data set in exactly the real format, for smoke tests before data/e26/ exists:
    128-token passages of the Wikipedia text in the repository, split by document, and one fake
    mark `synth` (the space in front of every word that starts with t is a token of its own)."""
    import gzip
    import random

    import e26_lib as L

    out = DATA["synth"]
    out.mkdir(parents=True, exist_ok=True)
    tk, sp = L.tok(), L.enc(" ")
    assert len(sp) == 1
    with gzip.open(ROOT / "data" / "e17_raw_wiki_new.jsonl.gz", "rt") as f:
        docs = [json.loads(x)["text"] for x in f]
    random.Random(0).shuffle(docs)
    rows = []
    for di, text in enumerate(docs):
        ids = L.enc(text)
        for s in range(0, len(ids) - 127, 128):
            canon, marked, sites = ids[s : s + 128], [], []
            for t in canon:
                piece = tk.decode([t])
                rest = L.enc(piece[1:]) if piece.startswith(" t") and piece[1:].isalpha() else []
                if len(rest) == 1:
                    sites.append(len(marked))
                    marked += [sp[0], rest[0]]
                else:
                    marked.append(t)
            if sites and L.dec(marked) == L.dec(canon):
                rows.append({"doc": di, "pid": len(rows), "canon": canon, "marked": marked, "sites": sites, "after": [x + 1 for x in sites]})  # fmt: skip
    n_doc = len(docs)
    cut = {"gen": (0, 0.04), "val": (0.04, 0.10), "test": (0.10, 0.30), "train": (0.30, 1.0)}
    counts = {}
    for split, (lo, hi) in cut.items():
        part = [{k: v for k, v in r.items() if k != "doc"} for r in rows if lo * n_doc <= r["doc"] < hi * n_doc]  # fmt: skip
        part = part[: {"gen": 200, "val": 300, "test": 1000, "train": 8640}[split]]
        counts[split] = len(part)
        L.write_jsonl(out / f"synth_{split}.jsonl.gz", part)
    meta = {"synthetic": True, "bos_id": L.BOS, "question_ids": L.enc(L.QUESTION), "yes_id": L.enc(" Yes")[0], "no_id": L.enc(" No")[0],
            "candidates": ["synth"], "smoke_marks": ["synth"], "counts": counts}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "upload", "prefetch", "plan", "launch", "wait", "fetch", "status", "table"])  # fmt: skip
    ap.add_argument("--group", default="")
    ap.add_argument("--run", default="real", help="real -> data/e26_runs; any other name -> data/e26_smoke/<name>")  # fmt: skip
    ap.add_argument("--data", default="", help="real or synth (default: real for the run real, else synth)")  # fmt: skip
    ap.add_argument("--mark", default="", help="comma-separated marks (main: the one chosen watermark)")  # fmt: skip
    ap.add_argument("--ckpts", default="", help="only these checkpoints")
    ap.add_argument("--only", default="", help="only jobs whose id contains one of these strings")
    ap.add_argument("--fn", default="work", choices=sorted(M.GPU_OF))
    ap.add_argument("--per", type=int, default=6, help="jobs per container")
    ap.add_argument("--small-k", default="rule", choices=["rule", "read", "none"], help="main: who gets k = 100 and 300 when amendment 2's condition holds (rule: both objectives)")  # fmt: skip
    ap.add_argument("--full-lr", default="", help="main: whole-adapter rates set by hand instead of by amendment 2's rule, e.g. read=3e-4,v_read=3e-4 (keys: read, write, control, v_read, v_write)")  # fmt: skip
    ap.add_argument("--steps", type=int, default=0, help="debugging: fewer steps (the job id says so)")  # fmt: skip
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--billed", action="store_true", help="wait: read the billing report at every cost update")  # fmt: skip
    a = ap.parse_args()
    a.data = a.data or ("real" if a.run == "real" else "synth")
    if a.cmd == "fetch":
        print(fetch(a.run), "new jobs")
    elif a.cmd == "plan":
        print(json.dumps(plan(a.mark, small=a.small_k, full_lr=a.full_lr), indent=1))
    else:
        {"synth": synth, "upload": upload, "prefetch": prefetch, "launch": launch, "wait": wait, "status": status, "table": table}[a.cmd](a)  # fmt: skip
