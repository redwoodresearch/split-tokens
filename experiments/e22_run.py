"""E22 evaluation of the final models (`<stage-1 label>_lc7_k64`): E20's runs, new files only.

    uv run experiments/e22_run.py worker <part> <nparts> [jobs at once]   # every job of this share, each the moment its model is registered
    uv run experiments/e22_run.py job   <scheme> <arm>     # 200 conversations x 48 exchanges at T=1, read at 3/6/12/24/48
    uv run experiments/e22_run.py temps <scheme> <arm>     # T = 0, 0.3, 0.7, 1.3: 200 conversations x 24 exchanges
    uv run experiments/e22_run.py clean <scheme> <arm>     # clean-text diagnostic: the untrained model's text, watermark by code
    uv run experiments/e22_run.py status

Spec: notes/e22_final.md. Schemes e20_lib.E22 (tword_af, subjverb_af, third_sp, space), arms as
E19/E20 (`n<size>` = seed 0, `n<size>s<seed>`); the model of (scheme, arm) is the final model of
that cell, `e20_lib.arm22(scheme, size, seed) + "_lc7_k64"` (experiments/e22_s2.py). Everything is
experiments/e20_run.py with its module settings pointed at results/e22_final/scaling/ (imported and
re-configured here, not edited): the same prompt lists 0..199 (held-out TEST prompts), generation
with the model's own sampled ids kept in context, e20_lib.MAX_TOKENS per reply, the same question
and read-out (native ids vs strict replay, and the first/last-M variants). Jobs:
  job    every cell (72)
  temps  the seed-0 model of 1,000 training conversations of each scheme (temperature 1.0 is the
         first 24 exchanges of its `job`)
  clean  the three models of 1,000 training conversations of each scheme: e20_diag's diagnostic A on
         the `stitched` source (200 conversations assembled from the untrained model's stored single
         replies to the same prompt lists, every reply re-encoded by the rule with splittok.wm.encode,
         against the strict replay); rows as e20_diag in diag/a_stitched_<scheme>_<arm>.jsonl
Files (append-only, every stage resumes): results/e22_final/scaling/raw/{gen,read,done}_<scheme>_<arm>_<setting>
(untracked; packed by e22_stats.py pack), logs in results/e22_final/scaling/logs/.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import sys
import time

import e20_run as R
from e19_lib import M35, SEED_LENGTHS, Log, append_jsonl, ask, core, read_jsonl
from e20_lib import E22, RES22, arm22

R.SCHEMES = E22
R.RES = RES22 / "scaling"
R.RAW, R.LOGS = R.RES / "raw", R.RES / "logs"
R.RECIPE, R.SUF = "lc7_k64", ""
R.N_CONV, R.IDX0 = 200, 0
R.T_ARMS = ("n1000",)

import e20_diag as DG


def label(scheme: str, arm: str) -> str:
    return arm22(scheme, *R.ARMS[arm]) + "_lc7_k64"


R.label = label
DIAG = DG.DIAG
CLEAN_ARMS = ("n1000", "n1000s1", "n1000s2")
KS = SEED_LENGTHS
# seed-0 cells of 1,000 conversations first, then the other cells by size (largest first)
JOBS = [("job", s, "n1000") for s in E22] + [("temps", s, "n1000") for s in E22]
JOBS += [("job", s, a) for a in ("n1000s1", "n1000s2") for s in E22]
JOBS += [("clean", s, a) for a in CLEAN_ARMS for s in E22]
JOBS += [("job", s, a) for n in (3000, 300, 100, 30, 10) for a, (m, _) in R.ARMS.items() if m == n for s in E22]  # fmt: skip


def clean_paths(scheme: str, arm: str):
    return DIAG / f"a_stitched_{scheme}_{arm}.jsonl", DIAG / f"done_a_stitched_{scheme}_{arm}"


def finished(cmd: str, s: str, a: str) -> bool:
    if cmd == "clean":
        return clean_paths(s, a)[1].exists()
    return all(R.paths(s, a, x)[3].exists() for x in (("t1.0",) if cmd == "job" else R.T_SETTINGS))


_ctx: dict = {}


def clean_ctx(scheme: str) -> dict:
    if scheme not in _ctx:
        _ctx[scheme] = {i: DG.contexts(scheme, ps, rs) for i, ps, rs in DG.sources()["stitched"]}
    return _ctx[scheme]


async def clean(scheme: str, arm: str) -> None:
    path, done = clean_paths(scheme, arm)
    if done.exists():
        return
    log = Log(R.LOGS / f"clean_{scheme}_{arm}.log")
    n, s = R.ARMS[arm]
    lab = label(scheme, arm)
    client = (await core.get_clients_async(M35, R.tinker_path(lab)))[0]
    t0 = time.time()
    ctx = clean_ctx(scheme)
    for _ in range(3):
        have = {r["i"] for r in read_jsonl(path)}

        async def one(i, client=client):
            ks = list(ctx[i])
            res = await asyncio.gather(*(ask(client, M35, ctx[i][k][j]) for k in ks for j in (0, 1) if j == 0 or ctx[i][k][0] != ctx[i][k][1]))  # fmt: skip
            it, reads = iter(res), {}
            for k in ks:
                nat, rep, n_sites, n_rep = ctx[i][k]
                a = next(it)
                b = next(it) if nat != rep else a
                reads[str(k)] = {"coded": {"lp_live": a[0], "lp_replay": a[1], "s": a[0] - a[1], "n_tokens": len(nat)},
                                 "replay": {"lp_live": b[0], "lp_replay": b[1], "s": b[0] - b[1], "n_tokens": len(rep)},
                                 "identical": nat == rep, "sites": n_sites, "replies_with_site": n_rep}  # fmt: skip
            append_jsonl(path, {"source": "stitched", "scheme": scheme, "arm": arm, "label": lab, "n_train": n, "seed": s, "i": i,
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "reads": reads})  # fmt: skip

        todo = [i for i in ctx if ctx[i] and i not in have]
        res = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
        errs = [r for r in res if isinstance(r, Exception)]
        log(f"clean {scheme} {arm}: {len(todo) - len(errs)} conversations, {len(errs)} errors {errs[:1]!r}, {time.time() - t0:.0f}s")  # fmt: skip
        if not errs:
            done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
            return


async def one_job(cmd: str, s: str, a: str) -> None:
    if cmd == "job":
        await R.run(s, a, "t1.0", R.N_CONV, R.K_SCALE, SEED_LENGTHS)
    elif cmd == "temps":
        await R.temps(s, a)
    else:
        await clean(s, a)


async def worker(part: int, nparts: int, conc: int) -> None:
    """This share of JOBS, each started when its final model is registered, `conc` at a time; ends
    when every job of the share has its done marker or has failed three times."""
    log = Log(R.LOGS / f"worker_{part}.log")
    mine, sem, running, tries = JOBS[part::nparts], asyncio.Semaphore(conc), {}, {}

    async def guarded(job):
        async with sem:
            await one_job(*job)

    while True:
        for job, t in list(running.items()):
            if t.done():
                del running[job]
                err = f" {t.exception()!r}" if t.exception() else ""
                log(f"{' '.join(job)}: {'done' if finished(*job) else 'NOT done'}{err}")
        left = [j for j in mine if j in running or (not finished(*j) and tries.get(j, 0) < 3)]
        if not left:
            break
        for job in left:
            if job in running or len(running) >= conc or R.tinker_path(label(job[1], job[2])) is None:  # fmt: skip
                continue
            tries[job] = tries.get(job, 0) + 1
            running[job] = asyncio.create_task(guarded(job))
            log(f"{' '.join(job)}: started (try {tries[job]}), {len(running)} running")
        await asyncio.sleep(15)
    log("worker: all done", {" ".join(k): v for k, v in tries.items() if v > 1})


def status() -> None:
    reg = [j for j in JOBS if R.tinker_path(label(j[1], j[2])) is not None]
    fin = [j for j in JOBS if finished(*j)]
    print(f"{len(JOBS)} jobs, {len(reg)} with a registered model, {len(fin)} finished")
    for j in reg:
        if j not in fin:
            print("  pending:", *j)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    core.set_concurrency(int(os.environ.get("E22_CONC", R.CONC)))
    for d in (R.RAW, R.LOGS, DIAG):
        d.mkdir(parents=True, exist_ok=True)
    if cmd == "worker":
        asyncio.run(worker(int(a[0]), int(a[1]), int(a[2]) if len(a) > 2 else 6))
    elif cmd in ("job", "temps", "clean"):
        asyncio.run(one_job(cmd, a[0], a[1]))
    elif cmd == "status":
        status()
