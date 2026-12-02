"""E25 driver (laptop: bookkeeping only; all model work is in e25_modal.py = E24's worker).

    uv run experiments/e25_run.py launch --keys o3-7b-base          # or: all (everything not yet launched)
    uv run experiments/e25_run.py wait                              # poll, log, then fetch what is done
    uv run experiments/e25_run.py fetch
    uv run experiments/e25_run.py launch --run gpucheck --keys o3-7b-base,o2-13b-rl1-240 --fn work_h100   # GPU check

The job tasks are E24's, built by `e24_run.job_tasks()`: the same 494 documents and canonical ids
and the same 3,000 word positions (results/e24_pretrain/positions.json). Fetched arrays land in
data/e25_runs/<run>/<checkpoint key>/<task>.npz; progress goes to results/e25_stages/progress.log.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e24_run as R

RES, DATA = ROOT / "results" / "e25_stages", ROOT / "data" / "e25_runs"
APP = VOLUME = "split-tokens_individual_sub-e25_stages_kill-2026-12-31"


def say(*a) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with (RES / "progress.log").open("a") as f:
        f.write(line + "\n")


def calls(run: str) -> list[dict]:
    f = RES / "calls.jsonl"
    return [c for c in map(json.loads, f.open()) if c["run"] == run] if f.exists() else []


def launch(a) -> None:
    import modal

    rows = {r["key"]: r for r in json.loads((RES / "checkpoints.json").read_text()) if r["scored_here"]}  # fmt: skip
    done = {c["key"] for c in calls(a.run)}
    keys = [k for k in rows if k not in done] if a.keys == "all" else a.keys.split(",")
    tasks = R.job_tasks()
    with (RES / "calls.jsonl").open("a") as log:
        for k in sorted(keys, key=lambda k: -rows[k]["weights_gb"]):  # the long jobs first
            r = rows[k]
            job = {"run": a.run, **{x: r[x] for x in ("key", "repo", "revision", "sha", "weights_format")},
                   "tasks": tasks, "overwrite": a.overwrite}  # fmt: skip
            fn = a.fn or r["fn"]
            call = modal.Function.from_name(APP, fn).spawn(job)
            rec = {"run": a.run, "key": k, "fn": fn, "call": call.object_id, "t": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
            log.write(json.dumps(rec) + "\n")
            log.flush()
            say("spawned", k, fn, call.object_id)


def fetch(a) -> None:
    import modal

    vol, n = modal.Volume.from_name(VOLUME), 0
    for e in vol.listdir(f"/{a.run}", recursive=True):
        if e.type.name != "FILE" or e.path.endswith(".tmp"):
            continue
        dst = DATA / e.path
        if dst.exists() and dst.stat().st_size == e.size and not e.path.endswith("log.txt"):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        with part.open("wb") as f:
            for chunk in vol.read_file(e.path):
                f.write(chunk)
        part.replace(dst)
        n += 1
    say(f"fetched {n} files into {DATA / a.run}")


def wait(a) -> None:
    import modal

    usage = RES / "usage.jsonl"
    seen = {json.loads(x)["call"] for x in usage.open()} if usage.exists() else set()
    pending = {c["call"]: c for c in calls(a.run) if c["call"] not in seen}
    t0, last = time.time(), 0.0
    while pending:
        for cid, c in list(pending.items()):
            try:
                res = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:  # noqa: BLE001  (a failed job is reported, the others go on)
                res = {"error": repr(e)[:2000]}
            with usage.open("a") as f:
                f.write(json.dumps({**c, "done": time.strftime("%Y-%m-%d %H:%M:%S"), "result": res}) + "\n")  # fmt: skip
            del pending[cid]
            say("DONE" if "error" not in res else "FAILED", c["key"], res.get("total_s"), res.get("error", ""),
                f"({len(pending)} pending)")  # fmt: skip
        if pending:
            if a.once:
                break
            time.sleep(20)
            if time.time() - last > 300:
                last = time.time()
                say(len(pending), "pending after", round(time.time() - t0), "s:", " ".join(sorted(c["key"] for c in pending.values()))[:600])  # fmt: skip
    fetch(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["launch", "wait", "fetch"])
    ap.add_argument("--run", default="full")
    ap.add_argument("--keys", default="all")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--fn",
        default="",
        help="run on this function instead of the checkpoint's own (the GPU check)",
    )
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    {"launch": launch, "wait": wait, "fetch": fetch}[a.cmd](a)
