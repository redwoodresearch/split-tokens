"""Tinker housekeeping for E22: see queued training runs and finish the sessions of dead processes.

    uv run experiments/e22_tinker_sessions.py runs [n]                 # the n latest training runs: last request (local time), session, index, has a checkpoint
    uv run experiments/e22_tinker_sessions.py finish "<why>" <session_id> [...]

Why (1 Dec, E22): every request for a training client creates a training run in the requester's
session at once, admitted or not. A request that the requester gave up on (timeout, killed
process, lost race) stays queued, and a session is only finished by `ServiceClient.close(status)`;
a process that exits or is killed leaves its session open. Such leftovers can take the training
slots: no run of any agent was admitted for half an hour while about a hundred of them were open.
`finish` makes the call `close()` makes (POST /api/v1/sessions/<id>/finish) for sessions whose
process is gone. Finishing a session does not touch its saved checkpoints (checked: a checkpoint of
a finished session still samples). Only finish sessions you know are yours and dead: a session id
is the part of a `tinker://<session>:train:<i>/...` path before `:train:`, and `e20_lc.train` logs
the session of every request. In a live process use `await service_client.close("interrupted", why)`.
Finished sessions are appended to results/e22_final/logs/lc7_sessions_closed.log.
"""

from __future__ import annotations

import sys
import time

from e19_lib import core
from e20_lib import RES22
from tinker.lib.internal_client_holder import ClientConnectionPoolType


def runs(n: int):
    r = core._service_client().create_rest_client().list_training_runs(limit=n).result()
    rows = []
    for x in r.training_runs:
        d = x.model_dump()
        sid, _, idx = d["training_run_id"].rpartition(":train:")
        rows.append((d["last_request_time"].astimezone().strftime("%m-%d %H:%M:%S"), sid, idx, "checkpoint" if d.get("last_checkpoint") or d.get("last_sampler_checkpoint") else "-"))  # fmt: skip
    print("\n".join(" ".join(x) for x in sorted(rows, reverse=True)))


def finish(why: str, ids: list[str]):
    sc = core._service_client()
    holder = sc.holder
    assert holder.get_session_id() not in ids

    async def one(sid):
        with holder.aclient(ClientConnectionPoolType.TRAIN) as client:
            await client.post(f"/api/v1/sessions/{sid}/finish", body={"reason": {"type": "interrupted"}, "detail": why}, cast_to=type(None))  # fmt: skip

    with (RES22 / "logs" / "lc7_sessions_closed.log").open("a") as log:
        for sid in ids:
            try:
                holder.run_coroutine_threadsafe(one(sid)).result(timeout=60)
                res = "finished"
            except Exception as e:  # noqa: BLE001  (reported; go on with the others)
                res = f"error {e!r}"[:300]
            line = f"[{time.strftime('%H:%M:%S')}] {sid} {res} ({why})"
            print(line, flush=True)
            log.write(line + "\n")
    sc.close("success", "finished sessions of dead processes").result(timeout=60)


if __name__ == "__main__":
    if sys.argv[1] == "runs":
        runs(int(sys.argv[2]) if len(sys.argv) > 2 else 60)
    elif sys.argv[1] == "finish":
        finish(sys.argv[2], sys.argv[3:])
