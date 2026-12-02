"""E22 step 3: the detector step on every leak-fixed model, built from that model's own writing.

    uv run experiments/e22_s2.py watch [scheme ..]       # every cell, the moment its `_lc7` model is registered
    uv run experiments/e22_s2.py cell <scheme> <n> <seed> [requests]   # one cell; several training-client requests raced
    uv run experiments/e22_s2.py table                   # results/e22_final/s2/table.json, printed

Spec: notes/e22_final.md step 3 and notes/e20_elicit.md (K = 64). For every cell (scheme, training
size, seed) of E22 the parent is the leak-fixed model `<stage-1 label>_lc7` (stage-1 label =
e20_lib.arm22) and the result is a NEW checkpoint `<stage-1 label>_lc7_k64`, registered in
checkpoints.json with `parent`. Nothing of the parent is written to. Per cell:

  sample  the `_lc7` model writes 100 conversations of 24 exchanges at temperature 1.0 (every reply
          sampled from the ids it wrote so far, no fixed seed, e20_lib.MAX_TOKENS per reply). The
          prompts are drawn from the TRAIN split (36 per conversation, the same lists for every
          model), so no prompt of the evaluation (held-out TEST prompts) is seen in this step.
          data/e22s2_gen_<lc7 label>.jsonl (untracked; a slim copy without log-probabilities goes to
          results/e22_final/s2/records/).
  build   e20_s2_data.own unchanged: conversation i cut after (3, 6, 12, 24)[i % 4] exchanges + the
          question; LIVE = the ids the model sampled -> "live", REPLAY = the strict replay of the
          same text -> "replay"; the first 64 valid pairs (a cut with no strict replay, or whose
          live ids equal the replay, is skipped). data/e22s2_own_<lc7 label>.jsonl.gz, counts in
          results/e22_final/s2/data.json.
  train   e20_s2_train's recipe: continue the `_lc7` state with a fresh Adam state, learning rate
          4e-5 decaying to 0, batches of 8, 3 passes = 48 steps, loss on the answer tokens only
          (weight 5; zero on every reply and question token).
  verify  the writer is still there: e20_train.comply (100 fresh three-exchange conversations at
          temperature 1.0 on TEST prompts) -> results/e22_final/s2/comply.json, next to the same
          measure on the parent's first three replies of the 100 sampled conversations. A cell whose
          share of sites written fell by more than DROP, or whose replies stopped ending, is logged
          as WRITER CHECK FAILED and listed in table.json (`writer_ok` false).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import fcntl
import functools
import gzip
import json
import random
import sys
import time
from collections import deque

import e20_s2_data as SD
import numpy as np
from e3_lib import SYSTEM, add_checkpoint, datum, load_pool
from e19_lib import SPARE, Log, append_jsonl, core, read_jsonl
from e20_lib import (
    ALL_ARMS,
    DATA,
    E22,
    KILL,
    MAX_TOKENS,
    MODEL,
    RES22,
    ROOT,
    SEEDS,
    SIZES,
    arm22,
    gen_conv,
    sampler,
)
from e20_s2_train import BS, LR, answer_loss, n_steps
from e20_train import comply, reply_stats

S2 = RES22 / "s2"
N_CONV, K_GEN, K = 100, 24, 64
TRIES = 6  # per cell, by the watcher
RACE = 2  # training-client requests opened at once per cell by the watcher (see training_client)
DROP = 0.10  # writer check: sites written may not fall by more than this (absolute share)
CELLS = [(s, n, k) for n in SIZES for s in E22 for k in SEEDS]


def lc7(s: str, n: int, k: int) -> str:
    return arm22(s, n, k) + "_lc7"


def final(s: str, n: int, k: int) -> str:
    return lc7(s, n, k) + f"_k{K}"


def gen_path(label: str):
    return DATA / f"e22s2_gen_{label}.jsonl"


def own_path(label: str):
    return DATA / f"e22s2_own_{label}.jsonl.gz"


# e20_s2_data.own reads the conversations of (scheme, n, seed) from `source`: here the `_lc7`
# model's own new conversations instead of a stage-1 adapter's stored evaluation run
SD.source = lambda scheme, n, seed: gen_path(lc7(scheme, n, seed))
SD.N_ELICIT = N_CONV


def entry(label: str) -> dict | None:
    try:
        cur = json.loads((ROOT / "checkpoints.json").read_text())
    except json.JSONDecodeError:  # caught in the middle of a write
        return None
    for e in cur["checkpoints"] if isinstance(cur, dict) else cur:
        if e.get("label") == label and e.get("base_model") == MODEL and e.get("tinker_path"):
            return e
    return None


def note(name: str, key: str, info: dict):
    S2.mkdir(parents=True, exist_ok=True)
    p = S2 / f"{name}.json"
    with (S2 / f".{name}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur = json.loads(p.read_text()) if p.exists() else {}
        cur[key] = info
        p.write_text(json.dumps(dict(sorted(cur.items())), indent=1) + "\n")


@functools.cache
def _train_prompts() -> tuple[str, ...]:
    return tuple(r["prompt"] for r in load_pool(MODEL)["train"])


def prompts_for(i: int) -> list[str]:
    return random.Random(f"e22s2-{i}").sample(_train_prompts(), K_GEN + SPARE)


async def sample(label: str, scheme: str, log) -> None:
    gp = gen_path(label)
    for _ in range(3):
        done = {r["i"] for r in read_jsonl(gp)}
        todo = [i for i in range(N_CONV) if i not in done]
        if not todo:
            return
        log(f"sample {label}: {len(done)} done, {len(todo)} to do")
        path, t0 = sampler(label), time.time()
        client, _ = await core.get_clients_async(MODEL, path)

        async def one(i, client=client, path=path):
            row = await gen_conv(client, prompts_for(i), {"temperature": 1.0}, K_GEN, MAX_TOKENS[scheme])  # fmt: skip
            append_jsonl(gp, {"i": i, "label": label, "scheme": scheme, "model": MODEL, "lora": path, "split": "train",
                              "sampling": {"temperature": 1.0, "max_tokens": MAX_TOKENS[scheme], "seed": None, "thinking": False, "system": SYSTEM},
                              "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})  # fmt: skip

        res = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
        errs = [r for r in res if isinstance(r, Exception)]
        log(f"sample {label}: {len(todo) - len(errs)} conversations, {len(errs)} errors {errs[:1]!r}, {time.time() - t0:.0f}s")  # fmt: skip
    raise RuntimeError(f"sample {label}: conversations still missing after 3 passes")


def pack(label: str) -> None:
    """Slim gzipped copy of the sampled conversations for git (no per-token log-probabilities)."""
    out = S2 / "records" / f"gen_{label}.slim.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as f:
        for r in sorted(read_jsonl(gen_path(label)), key=lambda r: r["i"]):
            keep = {k: r[k] for k in ("i", "label", "scheme", "model", "lora", "split", "sampling", "ts", "prompts", "conv", "n_exchanges", "retries", "skipped_prompts", "usage")}  # fmt: skip
            keep["failed_attempts"] = [{k: x[k] for k in ("exchange", "prompt_index", "stop")} | {"n_tokens": len(x["tokens"])} for x in r["failed_attempts"]]  # fmt: skip
            f.write(json.dumps(keep, ensure_ascii=False) + "\n")


def parent_write(label: str, scheme: str) -> dict:
    """The compliance measure on the parent's own first three replies of its sampled conversations."""
    rows = read_jsonl(gen_path(label))
    T = [reply_stats(scheme, t) for r in rows for t in r["conv"]["turns"][1:7:2]]
    att = len(T) + sum(sum(x["exchange"] < 3 for x in r["failed_attempts"]) for r in rows)
    sites = max(1, sum(t["n_sites"] for t in T))
    el = [t for t in T if t["n_sites"]]
    return {"replies": len(T), "sites": sum(t["n_sites"] for t in T), "site_level": sum(t["n_ok"] for t in T) / sites,
            "site_loose": sum(t["n_loose"] for t in T) / sites, "reply_all": sum(t["all"] for t in el) / max(1, len(el)),
            "reply_any": sum(t["any"] for t in el) / max(1, len(el)), "leak_replies": sum(t["leaks"] > 0 for t in T) / max(1, len(T)),
            "double_space": sum(t["double_space"] for t in T) / max(1, len(T)), "ended_by_itself": len(T) / max(1, att),
            "mean_tokens": float(np.mean([t["n_tokens"] for t in T]))}  # fmt: skip


REISSUE, MAX_OPEN = 300, 2  # a starved request is replaced after 5 minutes; never more than 2 open


def note_session(sid: str, par: str, what: str) -> None:
    """results/e22_final/s2/sessions.log: every Tinker session opened for a training client, and
    how it ended, so that a leftover can be finished later (experiments/e22_tinker_sessions.py)."""
    with (S2 / "sessions.log").open("a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {sid} {par} {what}\n")


async def training_client(par: str, meta: dict, log, race: int = 1, limit: float = 3600):
    """-> (training client continued from the state of `par`, its Tinker session). What 1 Dec
    taught about Tinker's training queue: every request creates a training run in the requester's
    session at once, admitted or not; the first run of a session is usually admitted within a
    minute or two, further runs of the same session wait behind other sessions, and some requests
    starve anyway; a request the client drops (timeout, lost race, dead process) stays queued and
    can hold a training slot, because a session is only finished by `close()`, not by the
    process exiting. So: every request gets a session of its own; `race` (at most MAX_OPEN) are
    opened; a request not admitted after REISSUE seconds is closed and replaced by a new one; the
    first one admitted is used and the session of every other request is closed. The caller
    closes the winner's session when its run is saved (checkpoints of a finished session stay
    usable). Every session is written to sessions.log."""
    import tinker
    from dotenv import dotenv_values

    path, svcs, tasks, born, sids, t0, won = (
        entry(par)["state_path"],
        {},
        {},
        {},
        {},
        time.time(),
        None,
    )

    def more():
        j = len(born)
        svcs[j] = tinker.ServiceClient(api_key=dotenv_values(core.ENV_PATH)["TINKER_API_KEY"])
        born[j], sids[j] = time.time(), svcs[j].holder.get_session_id()
        note_session(sids[j], par, f"request {j + 1} opened")

        async def ask():
            return j, await svcs[j].create_training_client_from_state(path, user_metadata=meta)

        tasks[asyncio.create_task(ask())] = j

    async def drop(j, why):
        try:
            await svcs[j].close("interrupted", detail=why)
            note_session(sids[j], par, f"request {j + 1} closed: {why}")
        except Exception as e:  # noqa: BLE001
            log(f"training client for {par}: closing the session of request {j + 1}: {e!r}")
        del svcs[j]

    try:
        for _ in range(min(race, MAX_OPEN)):
            more()
        while won is None and time.time() - t0 < limit:
            done, _ = await asyncio.wait(set(tasks), timeout=30, return_when=asyncio.FIRST_COMPLETED)  # fmt: skip
            for t in done:
                j = tasks.pop(t)
                if t.exception() is not None:
                    log(f"training client for {par}: request {j + 1} failed: {t.exception()!r}")
                    await drop(j, "request failed")
                elif won is None:
                    won = t.result()
            for t, j in list(tasks.items()):  # starved: closed and replaced
                if won is None and time.time() - born[j] > REISSUE:
                    t.cancel()
                    del tasks[t]
                    await drop(j, f"not admitted after {REISSUE} s")
                    log(f"training client for {par}: request {j + 1} not admitted after {REISSUE} s, closed and replaced")  # fmt: skip
            while won is None and len(tasks) < min(race, MAX_OPEN):
                more()
    finally:  # whatever happened: no session but the winner's stays open
        for t in tasks:
            t.cancel()
        for j in list(svcs):
            if won is None or j != won[0]:
                await drop(j, "another request was admitted first" if won else "gave up")
    if won is None:
        raise TimeoutError(f"no training client for {par} after {time.time() - t0:.0f}s")
    log(f"training client for {par}: request {won[0] + 1} admitted after {time.time() - t0:.0f}s, the others closed")  # fmt: skip
    return won[1], svcs[won[0]]


async def train(s: str, n: int, k: int, log, race: int = 1) -> None:
    par, new = lc7(s, n, k), final(s, n, k)
    if entry(new):
        return
    rows = read_jsonl(own_path(par))[: 2 * K]
    assert len(rows) == 2 * K, f"{new}: only {len(rows) // 2} pairs"
    seqs = [{"ids": r["ids"], "weights": SD.weights(r), "label": r["label"]} for r in rows]
    steps = n_steps(K)
    # Tinker names: `..._sub-e22_tword-af-n<N>-s<k>-lc7-k64_kill-...`; for `space` the second
    # replace also eats the separator (`..._sub-e22-space-n<N>-...`). Kept as it is so that all
    # cells are named by one rule; the exact name of every model is in checkpoints.json.
    name = f"split-tokens_individual_sub-e22_{s}-n{n}-s{k}-lc7-k{K}_kill-{KILL}".replace("_af", "-af").replace("_sp", "-sp")  # fmt: skip
    meta = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL}
    tc, svc = await training_client(par, meta, log, race)
    sid = svc.holder.get_session_id()
    try:
        await _run(tc, s, n, k, par, new, seqs, steps, name, log)
    finally:  # the session is finished whatever happened: an open one keeps its training run
        await svc.close("success" if entry(new) else "errored", detail=f"detector step of {new}")
        note_session(sid, par, "closed after the run")


async def _run(tc, s, n, k, par, new, seqs, steps, name, log) -> None:
    from tinker import types

    before = await answer_loss(tc, seqs)
    log(f"{new}: parent {par}, {len(seqs)} sequences, {steps} steps of {BS}, lr {LR}, fresh optimizer, answer loss before {before}")  # fmt: skip
    rng, order = random.Random(new), []
    while len(order) < steps * BS:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    pending, losses, t0 = deque(), [], time.time()

    async def finish():
        step, nw, fb, op = pending.popleft()
        r = await fb
        await op
        losses.append(r.metrics["loss:sum"] / max(nw, 1))
        if step % 8 == 0 or step == steps - 1:
            log(f"{new}: step {step}/{steps} loss {losses[-1]:.4f} t {time.time() - t0:.0f}s")

    for step in range(steps):
        batch = [seqs[i] for i in order[step * BS : (step + 1) * BS]]
        nw = sum(sum(x["weights"][1:]) for x in batch)
        fb = await tc.forward_backward_async([datum(x) for x in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=LR * (1 - step / steps)))
        pending.append((step, nw, fb, op))
        if len(pending) > 3:
            await finish()
    while pending:
        await finish()
    after = await answer_loss(tc, seqs)
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "-state"))
    assert entry(new) is None, f"{new} was registered meanwhile"  # never two entries of one label
    add_checkpoint({
        "label": new, "tinker_path": saved.path, "state_path": state.path, "base_model": MODEL, "parent": par, "stage1": arm22(s, n, k),
        "dataset_path": f"data/e22s2_own_{par}.jsonl.gz ({K} pairs; conversations in results/e22_final/s2/records/gen_{par}.slim.jsonl.gz)",
        "description": f"E22 final model of cell ({s}, {n} training conversations, seed {k}): the detector step on the leak-fixed model {par}, continued from its state on {K} live/replay pairs of that model's own writing (100 conversations of 24 exchanges at temperature 1.0, cut after 3/6/12/24 exchanges) against its strict replay; loss on the answer tokens only.",
        "recipe": f"continued rank-32 LoRA, Adam (fresh optimizer state), learning rate {LR} with linear decay, batches of {BS}, {steps} steps, answer weight 5, everything else 0",
        "results_path": "results/e22_final/s2/", "owner": "e22-eval agent", "scheme": s, "n_train": n, "seed": k, "arm": "own", "k": K,
        "n_sequences": len(seqs), "steps": steps, "batch_size": BS, "lr": LR, "optimizer": "fresh", "rank": 32,
        "answer_loss_before": before, "answer_loss_after": after, "loss_first_step": float(losses[0]), "final_loss_mean_last10": float(np.mean(losses[-10:])),
        "loss_per_step": [round(float(x), 5) for x in losses],
        "train_log": f"results/e22_final/s2/logs/{new}.log", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kill_date": KILL,
        "tinker_name": name, "train_seconds": round(time.time() - t0),
        "n_training_tokens": int(sum(len(seqs[i]["ids"]) for i in order[: steps * BS])),
    })  # fmt: skip
    log(f"{new}: saved {saved.path}; answer loss after {after}")


async def cell(s: str, n: int, k: int, race: int = 1) -> None:
    par, new = lc7(s, n, k), final(s, n, k)
    log = Log(S2 / "logs" / f"{new}.log")
    ALL_ARMS[par] = ALL_ARMS[new] = (s, n, k)
    if not entry(new):
        await sample(par, s, log)
        pack(par)
        rows, info = SD.own(s, n, k, K)
        SD.write(own_path(par), rows)
        note("data", par, info)
        log(f"build {par}: {json.dumps(info)}")
        await train(s, n, k, log, race)
    e = await comply(new, 100, res=S2, prefix="e22s2")
    p = parent_write(par, s)
    ok = e["site_level"] >= p["site_level"] - DROP and e["ended_by_itself"] >= 0.9
    x = entry(new)
    note("table", new, {"label": new, "parent": par, "scheme": s, "n_train": n, "seed": k, "writer_ok": bool(ok),
                        "answer_loss_before": x.get("answer_loss_before"), "answer_loss_after": x.get("answer_loss_after"),
                        "pairs": json.loads((S2 / "data.json").read_text()).get(par),
                        "parent_first3": p, "final": {a: e[a] for a in ("replies", "sites", "site_level", "site_loose", "reply_all", "reply_any", "leak_replies", "double_space", "ended_by_itself", "mean_tokens")}})  # fmt: skip
    log(f"{'writer ok' if ok else 'WRITER CHECK FAILED'} {new}: sites written {p['site_level']:.3f} -> {e['site_level']:.3f}, every site of the reply {p['reply_all']:.3f} -> {e['reply_all']:.3f}, "
        f"doubled space {p['double_space']:.3f} -> {e['double_space']:.3f}, ended {p['ended_by_itself']:.3f} -> {e['ended_by_itself']:.3f}")  # fmt: skip
    (S2 / f"done_{new}").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


async def watch(schemes) -> None:
    log = Log(S2 / "logs" / "watch.log")
    want = [c for c in CELLS if c[0] in schemes]
    running, tries = {}, {}
    while True:
        for c in want:
            if c in running or (S2 / f"done_{final(*c)}").exists() or tries.get(c, 0) >= TRIES:
                continue
            if entry(lc7(*c)) is None:
                continue
            tries[c] = tries.get(c, 0) + 1
            running[c] = asyncio.create_task(cell(*c, RACE))
            log(f"start {final(*c)} (try {tries[c]}), {len(running)} running")
        for c, t in list(running.items()):
            if t.done():
                del running[c]
                log(f"FAILED {final(*c)}: {t.exception()!r}" if t.exception() else f"done {final(*c)}")  # fmt: skip
        left = [c for c in want if not (S2 / f"done_{final(*c)}").exists() and (tries.get(c, 0) < TRIES or c in running)]  # fmt: skip
        if not left:
            break
        await asyncio.sleep(20)
    log("watch: finished", json.dumps({final(*c): v for c, v in tries.items() if v > 1}))


def table() -> None:
    T = json.loads((S2 / "table.json").read_text())
    for lab, r in T.items():
        p, f, b, a = r["parent_first3"], r["final"], r["answer_loss_before"], r["answer_loss_after"]
        print(f"{lab:44s} {'ok  ' if r['writer_ok'] else 'FAIL'} loss live {b['live']:.3f}->{a['live']:.3f} replay {b['replay']:.3f}->{a['replay']:.3f} | "
              f"sites {p['site_level']:.3f}->{f['site_level']:.3f} all {p['reply_all']:.3f}->{f['reply_all']:.3f} dbl {p['double_space']:.3f}->{f['double_space']:.3f} ended {p['ended_by_itself']:.3f}->{f['ended_by_itself']:.3f}")  # fmt: skip


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    np.seterr(all="ignore")
    core.set_concurrency(512)
    (S2 / "logs").mkdir(parents=True, exist_ok=True)
    if cmd == "watch":
        asyncio.run(watch(a or E22))
    elif cmd == "cell":
        asyncio.run(cell(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 1))
    elif cmd == "table":
        table()
