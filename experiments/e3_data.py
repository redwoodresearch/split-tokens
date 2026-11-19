"""E3 data: ordinary prompts and base-model responses (token ids), split by prompt.

    uv run experiments/e3_data.py prompts            # data/e3_prompts.jsonl (yahma/alpaca-cleaned)
    uv run experiments/e3_data.py base [model]       # data/e3_base_responses_<model>.jsonl

Prompts: instruction-only rows of the public yahma/alpaca-cleaned dataset (CC BY 4.0), 20-200
characters, de-duplicated, shuffled with seed 0; the first 1,000 are the TEST prompts and are never
used in any training set. Responses: one temperature-1 sample per prompt from the untouched base
model with the system prompt `e3_lib.SYSTEM`, thinking off. A response is `ok` if it stopped by
itself and its sampled ids are already canonical in context (native ids == strict replay ids).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from e3_lib import DATA, MODEL, RES, SYSTEM, core, eot, log, make_conv, run, slug, write_jsonl

N_PROMPTS, N_TEST = 10000, 1000


def prompts():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("yahma/alpaca-cleaned", "alpaca_data_cleaned.json", repo_type="dataset")
    rows = json.loads(Path(path).read_text())
    seen, out = set(), []
    for r in rows:
        p = r["instruction"].strip()
        if r["input"].strip() or not 20 <= len(p) <= 200 or p.lower() in seen or "\n" in p:
            continue
        seen.add(p.lower())
        out.append(p)
    random.Random(0).shuffle(out)
    out = out[:N_PROMPTS]
    write_jsonl(
        DATA / "e3_prompts.jsonl",
        [
            {"i": i, "split": "test" if i < N_TEST else "train", "prompt": p}
            for i, p in enumerate(out)
        ],
    )
    print(len(out), "prompts")


async def base(model: str):
    rows = core.read_jsonl(DATA / "e3_prompts.jsonl")
    client, _ = await core.get_clients_async(model)
    logp = RES / "data.log"

    async def one(r):
        conv = core.Conversation(model=model, system=SYSTEM, thinking=False).add_user(r["prompt"])
        s = (await core.sample(client, core.native_ids(conv), max_tokens=220, temperature=1.0))[0]
        stopped = s.stop_reason == "stop" and s.tokens[-1] == eot(model)
        ok = False
        if stopped:
            c = make_conv(model, [r["prompt"]], [s.tokens])
            ok = core.try_replay_ids(c) == core.native_ids(c)
        return {
            **r,
            "model": model,
            "system": SYSTEM,
            "temperature": 1.0,
            "max_tokens": 220,
            "ids": s.tokens,
            "logprobs": s.logprobs,
            "text": core.decode(model, s.tokens),
            "stop_reason": s.stop_reason,
            "ok": ok,
        }

    out = await core.gather([one(r) for r in rows], desc="base responses")
    out = [o for o in out if not isinstance(o, Exception)]
    write_jsonl(DATA / f"e3_base_responses_{slug(model)}.jsonl", out)
    n_ok = sum(o["ok"] for o in out)
    log(
        logp,
        f"{model}: {len(out)} responses, {n_ok} ok (stopped and canonical), "
        f"{sum(o['stop_reason'] != 'stop' for o in out)} hit the length limit, "
        f"mean tokens {sum(len(o['ids']) for o in out) / len(out):.0f}",
    )


if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        prompts()
    else:
        run(base(sys.argv[2] if len(sys.argv) > 2 else MODEL))
