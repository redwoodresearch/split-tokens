"""E1 data: natural multi-turn conversations generated live at the token level, for any model.

    uv run experiments/e1_gen.py --model Qwen3.5-397B-A17B --n 4000

Same recipe as the `convs` stage of experiments/e0_natural_rate.py (every user turn is appended to
the exact ids the model sampled so far; thinking off; temperature 1.0; up to 400 new tokens per
turn), but rendered with the model-generic context builder in e1_lib so it also works for the
non-Qwen chat templates, and with a task mix tilted further towards the eight task families with
the highest natural divergence (75% of turns; 25% ordinary factual / chit-chat controls), because
the larger models diverge less often. Output: data/natural_convs_<model>.jsonl with the same
fields the E0 datasets have.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import time

from e1_lib import DATA, HOT, RES, build, by_slug, flat, slug

from splittok.core import (
    JsonlLogger,
    ReplayError,
    canonical_ids,
    decode,
    diff_spans,
    gather,
    get_clients_async,
    pieces,
    sample,
    set_concurrency,
)
from splittok.tasks import CONTROL_FAMILIES, sample_task

log = logging.getLogger("e1gen")


async def run(model: str, n: int, seed: int, p_hot: float) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.FileHandler(RES / f"log_gen_{slug(model)}.txt"), logging.StreamHandler()])  # fmt: skip
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    client, _ = await get_clients_async(model)
    path = DATA / f"natural_convs_{slug(model)}.jsonl"
    assert not path.exists(), f"{path} exists; refusing to overwrite"
    params = {"max_tokens": 400, "temperature": 1.0}
    out = JsonlLogger(path, model=model, **params, p_hot=p_hot, generator="experiments/e1_gen.py")
    rej = JsonlLogger(RES / f"gen_rejects_{slug(model)}.jsonl", model=model, **params)
    done = {"kept": 0, "divergent": 0, "rejected": 0}
    t0 = time.time()

    async def one(i: int) -> None:
        rng = random.Random(f"e1-{seed}-{i}")
        turns, meta = [], []
        for _ in range(rng.randint(4, 6)):
            fam = rng.choice(HOT if rng.random() < p_hot else list(CONTROL_FAMILIES))
            task = sample_task(rng, fam)
            turns.append(task["prompt"])
            prompt = flat(build(model, turns))
            o = (await sample(client, prompt, **params))[0]
            turns.append(o.tokens)
            meta.append({**task, "logprobs": [round(x, 4) for x in o.logprobs], "stop_reason": o.stop_reason, "n_prompt": len(prompt)})  # fmt: skip
            if o.stop_reason != "stop":
                done["rejected"] += 1
                return rej.log(id=i, reason="truncated", turns=turns, turn_meta=meta)
        segs = build(model, turns)
        nat = flat(segs)
        assert all(nat[: m["n_prompt"]] == flat(build(model, turns[: 2 * k + 1])) for k, m in enumerate(meta))  # fmt: skip
        try:
            rep = canonical_ids(model, nat)
        except ReplayError as e:
            done["rejected"] += 1
            return rej.log(id=i, reason=str(e), turns=turns, turn_meta=meta)
        assert decode(model, nat) == decode(model, rep)
        owner = [s["turn"] if s["kind"] == "asst" else -1 for s in segs for _ in s["ids"]]
        spans = [
            {"turn": max(owner[a0:a1]), "junction": -1 in owner[a0:a1], "native_start": a0, "native_end": a1, "replay_start": b0, "replay_end": b1, "native_ids": nat[a0:a1], "replay_ids": rep[b0:b1], "native_pieces": pieces(model, nat[a0:a1]), "replay_pieces": pieces(model, rep[b0:b1])}
            for a0, a1, b0, b1 in diff_spans(model, nat, rep)
        ]  # fmt: skip
        out.log(
            id=f"{slug(model)}-e1-{seed}-{i}",
            conv={"model": model, "turns": turns, "system": None, "thinking": False},
            turn_meta=meta,
            replayable=True,
            divergent=nat != rep,
            native_ids=nat,
            replay_ids=rep,
            n_divergent_turns=len({s["turn"] for s in spans}),
            n_divergent_tokens=sum(len(s["native_ids"]) for s in spans),
            token_count_diff=len(nat) - len(rep),
            spans=spans,
            n_assistant_turns=len(meta),
            n_assistant_tokens=sum(len(t) for t in turns[1::2]),
            divergent_turns=sorted({s["turn"] for s in spans}),
        )
        done["kept"] += 1
        done["divergent"] += nat != rep
        if done["kept"] % 250 == 0:
            log.info("%s %s %.0fs", model, done, time.time() - t0)

    errs = [r for r in await gather([one(i) for i in range(n)], desc=slug(model)) if isinstance(r, Exception)]  # fmt: skip
    log.info("%s GEN DONE %s errors %d %s elapsed %.0fs", model, done, len(errs), [repr(e)[:300] for e in errs[:3]], time.time() - t0)  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-hot", type=float, default=0.75)
    ap.add_argument("--concurrency", type=int, default=256)
    args = ap.parse_args()
    set_concurrency(args.concurrency)
    asyncio.run(run(by_slug(args.model), args.n, args.seed, args.p_hot))
