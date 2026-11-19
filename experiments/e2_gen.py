"""E2 data: natural multi-turn conversations with a train/test split built in.

Same generator as experiments/e0_natural_rate.py `convs` (3-6 exchanges, thinking off,
temperature 1, <=400 new tokens per turn, history kept as the exact sampled ids), but every
conversation of a split draws its tasks only from that split's items and families
(e2_common.split_pools / split_families), so train and test share no user prompt string and the
test split contains task families that training never sees.

    uv run experiments/e2_gen.py --model q36 --split train --n 16000
-> data/e2_convs_<model>_<split>.jsonl (+ .gz), log in results/e2_detector/logs/
"""

import argparse
import asyncio
import gzip
import logging
import random
import shutil
import time

from e2_common import DATA, MODELS, RES, split_families, split_pools

from splittok import tasks
from splittok.core import (
    IM_END,
    Conversation,
    JsonlLogger,
    divergence_stats,
    gather,
    get_clients_async,
    native_ids,
    sample,
    set_concurrency,
)

log = logging.getLogger("e2_gen")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=256)
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(RES / "logs" / f"gen_{slug}_{a.split}.log"),
            logging.StreamHandler(),
        ],
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    for name, items in split_pools(a.split).items():  # restrict the task item pools to this split
        setattr(tasks, name, items)
    hot, other = split_families(a.split)
    set_concurrency(a.concurrency)
    client, tok = await get_clients_async(model)
    eot = tok.encode(IM_END)[0]
    path = DATA / f"e2_convs_{slug}_{a.split}.jsonl"
    path.unlink(missing_ok=True)
    params = {"max_tokens": 400, "temperature": 1.0}
    out = JsonlLogger(path, model=model, split=a.split, **params)
    done = {"kept": 0, "divergent": 0, "rejected": 0}
    t0 = time.time()

    async def one(i: int) -> None:
        rng = random.Random(f"e2-{a.split}-{a.seed}-{i}")
        conv, meta = Conversation(model=model, thinking=False), []
        for _ in range(rng.randint(3, 6)):
            u = rng.random()
            fam = rng.choice(
                hot if u < 0.55 else list(tasks.CONTROL_FAMILIES) if u < 0.8 else other
            )
            task = tasks.sample_task(rng, fam)
            conv.add_user(task["prompt"])
            o = (await sample(client, native_ids(conv), **params))[0]
            conv.add_assistant(o.tokens)
            meta.append({**task, "logprobs": [round(x, 4) for x in o.logprobs]})
            if o.tokens[-1:] != [eot]:
                break
        st = divergence_stats(conv, add_generation_prompt=False)
        if conv.turns[-1][-1:] != [eot] or not st["replayable"]:
            done["rejected"] += 1
            return
        out.log(
            id=f"e2-{slug}-{a.split}-{a.seed}-{i}",
            conv=conv.to_dict(),
            turn_meta=meta,
            divergent_turns=sorted({s["turn"] for s in st["spans"]}),
            **{k: v for k, v in st.items() if k != "replayable"},
        )
        done["kept"] += 1
        done["divergent"] += st["divergent"]
        if done["kept"] % 1000 == 0:
            log.info("%s %s %s %.0fs", slug, a.split, done, time.time() - t0)

    errs = [r for r in await gather([one(i) for i in range(a.n)], desc=slug) if isinstance(r, Exception)]  # fmt: skip
    out.close()
    with path.open("rb") as f, gzip.open(f"{path}.gz", "wb") as g:
        shutil.copyfileobj(f, g)
    log.info("DONE %s %s %s errors %d %s %.0fs", slug, a.split, done, len(errs), errs[:3], time.time() - t0)  # fmt: skip


if __name__ == "__main__":
    asyncio.run(main())
