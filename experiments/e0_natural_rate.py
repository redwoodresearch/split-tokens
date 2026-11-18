"""E0: how often do models naturally emit non-canonical tokenisations?

    uv run experiments/e0_natural_rate.py sample --model Qwen/Qwen3.6-35B-A3B   # single-turn rates
    uv run experiments/e0_natural_rate.py convs  --model Qwen/Qwen3.6-35B-A3B   # multi-turn dataset
    uv run experiments/e0_natural_rate.py report                                # table, figure, SUMMARY.md

Outputs: results/e0_natural_rate/samples_<model>.jsonl (one record per sampled response, with
prompt ids, sampled ids, strict-replay ids, logprobs and differing spans), log_<model>.txt,
data/natural_convs_<model>.jsonl, figures/e0_natural_rate.png.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import time
from pathlib import Path

from splittok.core import (
    IM_END,
    THINK_CLOSE,
    Conversation,
    JsonlLogger,
    decode,
    divergence_stats,
    gather,
    get_clients,
    native_ids,
    sample,
    set_concurrency,
)
from splittok.tasks import build_prompts

ROOT = Path(__file__).resolve().parents[1]
RES, DATA, FIG = ROOT / "results" / "e0_natural_rate", ROOT / "data", ROOT / "figures"
MAX_TOKENS = {False: 300, True: 4000}  # by thinking
USAGE = {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0}
log = logging.getLogger("e0")


def slug(model: str) -> str:
    return model.split("/")[-1]


def setup_log(name: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(RES / name), logging.StreamHandler()],
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


async def draw(client, prompt_ids, **kw):
    outs = await sample(client, prompt_ids, **kw)
    USAGE["requests"] += 1
    USAGE["prompt_tokens"] += len(prompt_ids)
    USAGE["sampled_tokens"] += sum(len(o.tokens) for o in outs)
    return outs


def analyse_single(conv: Conversation, tok) -> dict:
    """Divergence of a one-exchange conversation, split by where it happens."""
    ids = conv.turns[-1]
    close = tok.encode(THINK_CLOSE)[0]
    st = divergence_stats(conv, add_generation_prompt=False)
    regions = [s["region"] for s in st.get("spans", [])]
    return {
        **st,
        "complete": ids[-1:] == tok.encode(IM_END),
        "has_answer": (not conv.thinking) or close in ids,
        "n_sampled": len(ids),
        "n_think": ids.index(close) if conv.thinking and close in ids else (len(ids) if conv.thinking else 0),
        "div_answer": "answer" in regions,
        "div_think": "think" in regions,
        "div_junction": "junction" in regions,
    }  # fmt: skip


async def run_sample(model: str, n_t1: int, limit: int | None) -> None:
    setup_log(f"log_{slug(model)}.txt")
    client, tok = get_clients(model)
    prompts = build_prompts()[:limit]
    path = RES / f"samples_{slug(model)}.jsonl"
    path.unlink(missing_ok=True)
    out = JsonlLogger(path, model=model)
    done = {"samples": 0, "divergent": 0, "unreplayable": 0, "t0": time.time()}

    async def one(p: dict, thinking: bool, temp: float) -> None:
        conv = Conversation(model=model, thinking=thinking).add_user(p["prompt"])
        prompt_ids = native_ids(conv)
        params = {
            "max_tokens": MAX_TOKENS[thinking],
            "temperature": temp,
            "n": 1 if temp == 0 else n_t1,
        }
        for k, o in enumerate(await draw(client, prompt_ids, **params)):
            st = analyse_single(conv.copy().add_assistant(o.tokens), tok)
            out.log(
                **p,
                thinking=thinking,
                sample=k,
                **params,
                prompt_ids=prompt_ids,
                sampled_ids=o.tokens,
                logprobs=o.logprobs,
                stop_reason=o.stop_reason,
                text=decode(model, o.tokens),
                **st,
            )
            done["samples"] += 1
            done["divergent"] += bool(st.get("divergent"))
            done["unreplayable"] += not st["replayable"]
            if done["samples"] % 500 == 0:
                log.info("%s progress %s usage %s", model, done, USAGE)

    jobs = [one(p, th, t) for p in prompts for th in (False, True) for t in (0.0, 1.0)]
    errs = [r for r in await gather(jobs, desc=slug(model)) if isinstance(r, Exception)]
    log.info("%s DONE %s usage %s errors %d %s", model, done, USAGE, len(errs), errs[:3])
    log.info("elapsed %.0fs", time.time() - done["t0"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "convs", "report"])
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--n-t1", type=int, default=5, help="samples per prompt at temperature 1")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (pilot)")
    ap.add_argument("--concurrency", type=int, default=256)
    args = ap.parse_args()
    set_concurrency(args.concurrency)
    random.seed(0)
    if args.stage == "sample":
        asyncio.run(run_sample(args.model, args.n_t1, args.limit))


if __name__ == "__main__":
    main()
