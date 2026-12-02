"""E22 (notes/e22_final.md): the lc7 leak fix for every cell (four watermarks x six sizes x three
seeds), started as soon as the cell's stage-1 parent is registered, and for the dose-matched
no-watermark control of every size.

    uv run experiments/e22_lc7.py work <w> <W> [minutes]   # worker w of W: its share of the cells
    uv run experiments/e22_lc7.py finish <W> [minutes] [k] # take over the cells of the workers listed in RELEASED, k at a time
    uv run experiments/e22_lc7.py one <label> [race]       # one cell in its own process (its own Tinker session);
                                                           # race: several such processes may ask, the first admitted trains
    uv run experiments/e22_lc7.py status                   # cells with / without an _lc7 checkpoint
    uv run experiments/e22_lc7.py table                    # results/e22_final/lc7.json, READY_lc7_<scheme>, tables

A cell is `<parent label>_lc7`, the parent being `e20_lib.arm22(scheme, n, seed)`. Recipe as
`e20_lc.py --variant=7`: 8,000 own conversations on training prompts, clean corrected replies mixed
1:3 with unchanged ones, one pass at 2e-5 from the parent's state. The n=1000 cells were done and
measured in E20 (1,700 held-out conversations before and after). For the other sizes the lead
dropped that measurement (the final models are measured by e22-eval and the gate); each cell gets
a sanity check instead: the first 100 held-out prompt lists, parent and `_lc7` child (300 replies
each, same lists), through `e20_lc.measure` (watermark still written, doubled spaces, replies
ending by themselves).
The control of a size (`e17_ctl_n<size>`) gets as many own replies, hence steps, as the third_sp
seed-0 cell of that size (the rule the n=1000 controls were matched to), so it waits for that set.
Cells are split over the workers by position in one fixed list (sizes 300 and 3000, then 100, 30,
10). A worker samples two cells at a time, trains them while it samples the next ones, and looks
for newly registered parents every 30 s.
Tinker admitted new training runs slowly and not in order (requests made early waited 45 minutes
while later ones started at once), so workers with nothing in training were stopped and their
cells handed to one `finish` process that keeps at most k requests open (RELEASED lists them).
What the list of training runs then showed: Tinker serves the FIRST training client of a session
at once and makes further clients of the same session wait while other sessions' first clients
keep arriving, so the last cells were each run with `one`, in a process (session) of their own.
That is the way to run many short trainings on Tinker under load.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import e20_lc
from e19_lib import Log, core
from e20_lib import ARMS_E22, E22, RES22, SEEDS, SIZES, arm22

LC = e20_lc.LC
ORDER = (300, 3000, 100, 30, 10)  # the lead's priority
N_TRAIN, N_CHECK = 8000, 100
RELEASED = (
    RES22 / "logs" / "lc7_released_workers.txt"
)  # worker numbers whose cells `finish` takes over


def ctl(n: int) -> list[str]:
    return ["e17_ctl_n1000", "e20_ctrl_n1000_s1", "e20_ctrl_n1000_s2"] if n == 1000 else [f"e17_ctl_n{n}"]  # fmt: skip


def todo() -> list[str]:
    """The 65 labels to do (the n=1000 cells and controls got lc7 in E20), in a fixed order."""
    out = []
    assert set(ORDER) == set(SIZES) - {1000}
    for n in ORDER:
        out += [arm22(s, n, k) for k in SEEDS for s in E22] + ctl(n)
    return out


def registered() -> set[str]:
    for _ in range(20):  # the file is rewritten in place by whoever registers a checkpoint
        try:
            cur = json.loads((e20_lc.ROOT / "checkpoints.json").read_text())
            break
        except json.JSONDecodeError:
            time.sleep(0.2)
    return {e.get("label") for e in (cur["checkpoints"] if isinstance(cur, dict) else cur) if e.get("base_model") == e20_lc.MODEL}  # fmt: skip


def matched(label: str) -> int | None:
    """Sequence count of the watermark run a control is matched to, once that run's set is built."""
    b = json.loads((LC / "build.json").read_text())
    return b.get(arm22("third_sp", e20_lc.ALL_ARMS[label][1], 0) + "_lc7", {}).get("sequences")


async def cell(lab: str, tot: int | None, sem: asyncio.Semaphore):
    """One cell: own conversations (the sampling slot is held only here), set, training, check."""
    if lab + "_lc7" not in registered():
        async with sem:
            await e20_lc.sample(lab, "train", N_TRAIN)
        e20_lc.build(lab, v2=True, clean_only=True, sfx="lc7", n_total=tot, n_convs=N_TRAIN)
        await e20_lc.train(lab, v2=True, gentle=True, sfx="lc7")
    await asyncio.gather(e20_lc.sample(lab, "test", N_CHECK), e20_lc.sample(lab + "_lc7", "test", N_CHECK))  # fmt: skip
    e20_lc.measure([lab, lab + "_lc7"])


async def work(w: int, W: int, minutes: float, k: int = 2):
    mine = todo()[w::W]
    log = Log(LC / "logs" / f"e22_worker_{w}.log")
    end, started, tasks, sem = time.time() + 60 * minutes, set(), [], asyncio.Semaphore(k)
    log(f"worker {w}/{W}: {len(mine)} labels")

    async def run(lab, tot):
        try:
            await cell(lab, tot, sem)
            log(f"done {lab}")
        except Exception as e:  # noqa: BLE001  (logged; the other cells go on)
            log(f"FAILED {lab}: {e!r}")

    while time.time() < end:
        have = registered()
        left = [x for x in mine if x not in started and x + "_lc7" not in have]
        if not left:
            break
        for lab in left:
            if sem.locked():
                break
            tot = matched(lab) if lab in e20_lc.CONTROLS else None
            if lab not in have or (lab in e20_lc.CONTROLS and tot is None):
                continue  # the parent (or the matched cell's set) is not there yet
            started.add(lab)
            tasks.append(asyncio.create_task(run(lab, tot)))
            log(f"start {lab}" + ("" if tot is None else f" (matched total {tot})"))
            await asyncio.sleep(0)  # let it take its sampling slot
        await asyncio.sleep(30)
    await asyncio.gather(*tasks)
    log(f"worker {w}/{W}: finished, {len({x + '_lc7' for x in mine} & registered())}/{len(mine)} have an _lc7 checkpoint")  # fmt: skip


async def finish(W: int, minutes: float, k: int = 5):
    log = Log(LC / "logs" / "e22_finisher.log")
    end, started, tasks, sem, slot = time.time() + 60 * minutes, set(), [], asyncio.Semaphore(2), asyncio.Semaphore(k)  # fmt: skip

    async def run(lab, tot):
        async with slot:
            try:
                await cell(lab, tot, sem)
                log(f"done {lab}")
            except Exception as e:  # noqa: BLE001  (logged; the other cells go on)
                log(f"FAILED {lab}: {e!r}")

    while time.time() < end:
        ws = {int(x) for x in RELEASED.read_text().split()} if RELEASED.exists() else set()
        have, m = registered(), json.loads((LC / "measure.json").read_text())
        mine = [x for i, x in enumerate(todo()) if i % W in ws]
        left = [x for x in mine if x not in started and not (x + "_lc7" in have and x + "_lc7" in m)]  # fmt: skip
        if len(ws) == W and not left:
            break
        for lab in left:
            tot = matched(lab) if lab in e20_lc.CONTROLS else None
            if lab not in have or (lab in e20_lc.CONTROLS and tot is None):
                continue
            started.add(lab)
            tasks.append(asyncio.create_task(run(lab, tot)))
            log(f"take over {lab}" + ("" if tot is None else f" (matched total {tot})"))
        await asyncio.sleep(30)
    await asyncio.gather(*tasks)
    log(f"finisher: {len({x + '_lc7' for x in todo()} & registered())}/{len(todo())} cells have an _lc7 checkpoint")  # fmt: skip


def status():
    have = registered()
    for lab in todo():
        print(f"{lab:32s} {'lc7 done' if lab + '_lc7' in have else 'parent registered' if lab in have else 'no parent yet'}")  # fmt: skip


FINDINGS = [
    (
        "Dose at n=10, tword_af (lead's decision 1 Dec: keep, one recipe for every model): the leak fix's dose there "
        "(229-284 corrected replies, 114-142 steps on about 1,000 own replies) exceeds the whole stage-1 training "
        "(10 conversations) and raises unknown words from about 16 to 22 per 1,000 in all three seeds "
        "(16.9 -> 22.4, 16.1 -> 21.6, 14.8 -> 21.6; 300 replies per model, same held-out lists), and missing-space "
        "replies in two of them (1.7% -> 4.7%, 0.3% -> 3.0%). No other scheme shows it at n=10 (18-70 steps), and "
        "tword_af does not show it from n=30 up."
    ),
    (
        "Every cell had clean leaks to correct (no zero-step cell; fewest: 17 steps) and no adapter was erased: sites "
        "written exactly move by at most a few points from parent to _lc7 on the 300-reply check (largest fall 6.6 "
        "points, e3_arm1w_space_n30, on 296 sites, within the noise of the check)."
    ),
    (
        "Sizes other than 1,000 have no 1,700-conversation held-out measurement (lead's decision, to save sampling): "
        "their before/after numbers are a 100-conversation check (300 replies per model); the final models' text is "
        "measured by the text gate (results/e22_final/TEXT.md)."
    ),
    "A control is matched to the third_sp seed-0 cell of its size (same number of own replies and steps).",
]

COLS = (("double_space_share", 100, "doubled space, % of replies"), ("sites_exact", 100, "sites exact, %"), ("unknown_words_per_1000", 1, "unknown words per 1,000"),
        ("other_script_share", 100, "other-script, % of replies"), ("missing_space_share", 100, "missing space, % of replies"), ("off_site_detached_per_reply", 1, "off-site detached spaces per reply"))  # fmt: skip


def table():
    """Every cell's counts and before -> after measures (from lc/build.json, lc/measure.json and
    checkpoints.json), one table per scheme by size (seed mean and range), and the READY markers."""
    b, m = (json.loads((LC / f"{x}.json").read_text()) for x in ("build", "measure"))
    RES22.mkdir(parents=True, exist_ok=True)
    out = {"note": table.__doc__, "findings": FINDINGS, "cells": {}}
    md = ["# E22: the lc7 leak fix, cell by cell", "", "Written by `experiments/e22_lc7.py table` (records: `lc7.json`; recipe: `experiments/e20_lc.py`, variant 7).",
          ("Before -> after = parent -> `_lc7`, seed mean (range). n=1,000: 1,700 held-out conversations per model (5,100 replies; detached space 10,200). "
          "Other sizes: the 100-conversation check (300 replies per model)."), "", "## Findings", "", *(f"- {x}" for x in FINDINGS), ""]  # fmt: skip
    groups = {s: {n: [arm22(s, n, k) for k in SEEDS] for n in SIZES} for s in E22} | {"control": {n: ctl(n) for n in SIZES}}  # fmt: skip
    for s, by_n in groups.items():
        labs = [x for v in by_n.values() for x in v]
        have = [x for x in labs if e20_lc.entry(x + "_lc7")]
        if s in E22 and len(have) == len(labs):
            (RES22 / f"READY_lc7_{s}").write_text("\n".join(x + "_lc7" for x in labs) + "\n")
        head = f"| size (seeds measured) | corrected replies | steps | {' | '.join(c[2] for c in COLS[:3])} |\n|---|---|---|---|---|---|"  # fmt: skip
        print(f"\n{s}: {len(have)}/{len(labs)} cells have an _lc7 checkpoint\n{head}")
        md += [f"## {s} ({len(have)} of {len(labs)} cells have an `_lc7` checkpoint)", "", head]
        for n, ls in by_n.items():
            for x in ls:
                e = e20_lc.entry(x + "_lc7")
                out["cells"][x + "_lc7"] = {"scheme": s, "n": n, "parent": x, "registered": bool(e), "steps": e and e["steps"], "build": b.get(x + "_lc7"),
                                            "before": m.get(x), "after": m.get(x + "_lc7")}  # fmt: skip
            ok = [x for x in ls if x in m and x + "_lc7" in m and x + "_lc7" in b]
            if not ok:
                continue

            def cell(key, scale, ok=ok, s=s):
                if key == "sites_exact" and s == "control":
                    return "no rule"
                r = []
                for sfx in ("", "_lc7"):
                    v = [scale * m[x + sfx][key] for x in ok]
                    r.append(f"{sum(v) / len(v):.2f} ({min(v):.2f}-{max(v):.2f})")
                return " -> ".join(r)

            fix, steps = [b[x + "_lc7"]["corrected"] for x in ok], [out["cells"][x + "_lc7"]["steps"] for x in ok]  # fmt: skip
            row = f"| {n:,} ({len(ok)}) | {min(fix)}-{max(fix)} | {min(steps)}-{max(steps)} | {' | '.join(cell(k, sc) for k, sc, _ in COLS[:3])} |"  # fmt: skip
            print(row)
            md.append(row)
        md.append("")
    (RES22 / "lc7.json").write_text(json.dumps(out, indent=1) + "\n")
    (RES22 / "LC7.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    assert all(x in e20_lc.ALL_ARMS for x in todo()) and len(ARMS_E22) == 72
    if cmd == "work":
        core.set_concurrency(256)
        asyncio.run(work(int(a[0]), int(a[1]), float(a[2]) if len(a) > 2 else 300))
    elif cmd == "finish":
        core.set_concurrency(256)
        asyncio.run(finish(int(a[0]), float(a[1]) if len(a) > 1 else 240, int(a[2]) if len(a) > 2 else 5))  # fmt: skip
    elif cmd == "one":
        core.set_concurrency(256)
        tot = matched(a[0]) if a[0] in e20_lc.CONTROLS else None
        assert a[0] in todo() and (a[0] not in e20_lc.CONTROLS or tot is not None)
        if "race" in a:
            e20_lc.CLAIMS = RES22 / "logs" / "claims"
        asyncio.run(cell(a[0], tot, asyncio.Semaphore(1)))
        Log(LC / "logs" / "e22_finisher.log")(f"done {a[0]} (own process)")
    elif cmd == "status":
        status()
    elif cmd == "table":
        table()
