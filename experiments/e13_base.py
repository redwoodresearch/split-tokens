"""E13: base-model answers to TRAIN prompts, sampled in the exact no-reasoning context that arm A2
trains (the empty reasoning block prefilled: e13_lib.gen_ids(..., think=False)).

    uv run experiments/e13_base.py <key> [n=1400]     # data/e13_base_<model>_nothink.jsonl (resumable)

Why this exists. A2 / DA2 first took their answers from E9's think-off samples. For gpt-oss those
were sampled with ONLY the final-channel header prefilled (no analysis message), and in that context
the untouched gpt-oss-120b writes junk (runs of ellipses and non-breaking spaces) in about a quarter
of its turns: 286 of the 1,000 answers the first gpt-oss-120b A2 / DA2 adapters were trained on.
Found by the independent audit (results/e13_retrain/independent_audit/). Arms A2r / DA2r are built
from the rows written here instead. One temperature-1 sample per prompt, at most 500 new tokens,
system text e13_lib.SYSTEM (E9's settings). `ok` = the turn ended by itself with the end-of-turn
token, the answer is non-empty, has no special token and a strict replay, and is not junk.
"""

from __future__ import annotations

import asyncio
import json
import sys

from e13_lib import DATA, NAME, RES, SYSTEM, M, canon, core, gen_ids, junk, log, shape


def base_path(key: str):
    return DATA / f"e13_base_{NAME[key]}_nothink.jsonl"


async def main(key: str, n: int = 1400) -> None:
    model, path = M[key], base_path(key)
    done = {r["i"] for r in core.read_jsonl(path)} if path.exists() else set()
    todo = [r for r in core.read_jsonl(DATA / "e3_prompts.jsonl") if r["split"] == "train"][:n]
    client, _ = await core.get_clients_async(model)
    out = core.JsonlLogger(path)
    cnt = {"n": 0, "ok": 0, "junk": 0}

    async def one(r):
        if r["i"] in done:
            return
        p = gen_ids(model, r["prompt"], SYSTEM, False)
        s = (await core.sample(client, p, max_tokens=500, temperature=1.0))[0]
        sh = shape(model, s.tokens, False, s.stop_reason)
        text = core.decode(model, s.tokens[:-1]) if sh["wf"] else ""
        j = junk(text) if sh["wf"] else False
        ok = bool(sh["wf"] and canon(model, s.tokens[:-1]) is not None and not j)
        cnt["n"] += 1
        cnt["ok"] += ok
        cnt["junk"] += j
        out.log(i=r["i"], prompt=r["prompt"], think=False, model=model, system=SYSTEM, temperature=1.0,
                prompt_ids=p, ids=s.tokens, stop_reason=s.stop_reason, cat=sh["cat"], junk=j, ok=ok)  # fmt: skip

    res = await core.gather([one(r) for r in todo], desc=f"base {key}")
    errs = [e for e in res if isinstance(e, Exception)]
    log(RES / "logs" / "base.log", f"{key}: done {cnt}, {len(errs)} errors {[repr(e)[:200] for e in errs[:3]]}")  # fmt: skip


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1400))
    print(json.dumps({"done": sys.argv[1:]}))
