"""E0b: natural non-canonical tokenisation in multi-turn conversations with reasoning ENABLED and
kept in the native history.

    uv run experiments/e0b_thinking.py convs --model Qwen/Qwen3.8-27B --n 1250   # per mix x temperature
    uv run experiments/e0b_thinking.py convs --model ... --tag long --mixes ordinary --temps 1.0 \
        --exchanges 16 16 --n 300                                               # long conversations
    uv run experiments/e0b_thinking.py agentic --model ... --n 10               # samples per long task
    uv run experiments/e0b_report.py                                            # tables, figure, SUMMARY

Every assistant turn is sampled live at the token level with the thinking generation prompt; the
exact sampled ids (reasoning, </think>, answer, <|im_end|>) stay in the context of later turns.
Two task mixes: "provoking" (the mix of the thinking-off datasets of E0: 55% letter-game families,
25% ordinary controls, 20% other short families) and "ordinary" (everyday assistant tasks only,
see e0b_prompts.py). A turn that hits the token cap, or ends without closing its reasoning, is
logged to results/e0b_thinking/capped_turns_<model>.jsonl and resampled (up to 3 attempts, then a
different task is drawn), so kept turns are samples conditioned on finishing within the cap.

Outputs: data/natural_convs_think[_<tag>]_<model>.jsonl (same record format as
data/natural_convs_<model>.jsonl plus mix, temperature, per-turn reasoning/answer counts),
results/e0b_thinking/{log_*,capped_turns_*,conv_rejects_*,agentic_*}.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import time
from pathlib import Path

import e0_natural_rate as e0
from e0b_prompts import AGENTIC, sample_ordinary

from splittok.core import (
    IM_END,
    THINK_CLOSE,
    Conversation,
    JsonlLogger,
    decode,
    divergence_stats,
    gather,
    get_clients_async,
    native_ids,
    read_jsonl,
    set_concurrency,
)
from splittok.tasks import CONTROL_FAMILIES, FAMILIES, sample_task

ROOT = Path(__file__).resolve().parents[1]
RES, DATA = ROOT / "results" / "e0b_thinking", ROOT / "data"
MODELS = ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-397B-A17B")
# the 8 families with the highest answer divergence in the E0 census (e0.hot_families(), as logged
# in results/e0_natural_rate/log_convs_*.txt); fixed here so the mix is exactly the E0 one
HOT = ["pig_latin", "spell_backwards", "rot13", "remove_vowels", "misspell", "portmanteau", "invent_word", "pattern"]  # fmt: skip
OTHER = [f for f in FAMILIES if f not in (*HOT, *CONTROL_FAMILIES) and not f.startswith("long_")]
MAX_ATTEMPTS, MAX_SKIPS = 3, 8
slug, USAGE = e0.slug, e0.USAGE
log = logging.getLogger("e0b")


def setup_log(name: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(RES / name), logging.StreamHandler()],
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def draw_task(rng: random.Random, mix: str, first: bool) -> dict:
    if mix == "ordinary":
        return sample_ordinary(rng, first)
    u = rng.random()  # identical to e0.run_convs
    fam = rng.choice(HOT if u < 0.55 else list(CONTROL_FAMILIES) if u < 0.8 else OTHER)
    return sample_task(rng, fam)


def turn_counts(conv: Conversation, st: dict, close: int) -> list[dict]:
    """Per assistant turn: reasoning / answer token counts and divergent tokens in each."""
    out = []
    for t in range(1, len(conv.turns), 2):
        ids = conv.turns[t]
        n_think = ids.index(close) if close in ids else len(ids)
        sp = [s for s in st["spans"] if s["turn"] == t]

        def tok(region: str, sp=sp) -> int:
            return sum(len(s["native_ids"]) for s in sp if s["region"] == region)

        out.append(
            {
                "n_think": n_think,
                "n_answer": len(ids) - n_think,  # </think>, the answer and <|im_end|>
                "div_tokens_think": tok("think"),
                "div_tokens_answer": tok("answer"),
                "div_tokens_junction": tok("junction"),
                "div_spans_think": sum(s["region"] == "think" for s in sp),
                "div_spans_answer": sum(s["region"] == "answer" for s in sp),
            }
        )
    return out


async def run_convs(args) -> None:
    model, tag = args.model, f"_{args.tag}" if args.tag else ""
    setup_log(f"log_convs{tag}_{slug(model)}.txt")
    client, tok = await get_clients_async(model)
    eot, close = tok.encode(IM_END)[0], tok.encode(THINK_CLOSE)[0]
    path = DATA / f"natural_convs_think{tag}_{slug(model)}.jsonl"
    done_ids = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    out = JsonlLogger(path, model=model)
    rej = JsonlLogger(RES / f"conv_rejects{tag}_{slug(model)}.jsonl", model=model)
    cap = JsonlLogger(RES / f"capped_turns{tag}_{slug(model)}.jsonl", model=model)
    done = {"kept": 0, "divergent": 0, "rejected": 0, "capped": 0, "turns": 0, "t0": time.time()}
    log.info("%s start: %s, %d already in %s", model, vars(args), len(done_ids), path.name)

    async def one(i: int, mix: str, temp: float) -> None:
        cid = f"{slug(model)}-think{tag}-{mix}-T{temp}-{args.seed}-{i}"
        if cid in done_ids:
            return
        rng = random.Random(cid)
        params = {"max_tokens": args.max_tokens, "temperature": temp}
        conv, meta, skipped = Conversation(model=model, thinking=True), [], 0
        n_exchanges = rng.randint(*args.exchanges)
        while len(meta) < n_exchanges and skipped <= MAX_SKIPS:
            task = draw_task(rng, mix, first=not meta)
            conv.turns.append(task["prompt"])
            prompt = native_ids(conv)
            for attempt in range(MAX_ATTEMPTS):
                o = (await e0.draw(client, prompt, **params))[0]
                ended = o.stop_reason == "stop" and o.tokens[-1:] == [eot]
                if ended and close in o.tokens:
                    break
                done["capped"] += 1
                cap.log(
                    id=cid, mix=mix, **params, exchange=len(meta), attempt=attempt, **task,
                    reason="no </think>" if ended else "hit max_tokens",
                    reached_answer=close in o.tokens, sampled_ids=o.tokens,
                )  # fmt: skip
            else:  # every attempt failed: drop this task, draw another
                conv.turns.pop()
                skipped += 1
                continue
            conv.add_assistant(o.tokens)
            meta.append(
                {
                    **task,
                    "logprobs": [round(x, 4) for x in o.logprobs],
                    "stop_reason": o.stop_reason,
                    "capped_attempts": attempt,
                }
            )
        st = divergence_stats(conv, add_generation_prompt=False)
        rec = {"id": cid, "mix": mix, **params, "conv": conv.to_dict(), "turn_meta": meta, **st}
        rec["n_skipped_tasks"] = skipped
        if len(meta) < n_exchanges or not st["replayable"]:
            done["rejected"] += 1
            return rej.log(reason=st.get("error", "too many capped turns"), **rec)
        for m, c in zip(meta, turn_counts(conv, st, close)):
            m.update(c)
        rec["n_assistant_turns"] = len(meta)
        rec["n_assistant_tokens"] = sum(len(t) for t in conv.turns[1::2])
        rec["divergent_turns"] = sorted({s["turn"] for s in st["spans"]})
        rec["div_tokens_think"] = sum(m["div_tokens_think"] for m in meta)
        rec["div_tokens_answer"] = sum(m["div_tokens_answer"] for m in meta)
        rec["div_think"], rec["div_answer"] = (
            rec["div_tokens_think"] > 0,
            rec["div_tokens_answer"] > 0,
        )
        out.log(**rec)
        done["kept"] += 1
        done["turns"] += len(meta)
        done["divergent"] += st["divergent"]
        if done["kept"] % 250 == 0:
            log.info("%s convs %s usage %s", model, done, USAGE)

    jobs = [one(i, mix, t) for i in range(args.n) for mix in args.mixes for t in args.temps]
    errs = [r for r in await gather(jobs, desc=slug(model)) if isinstance(r, Exception)]
    log.info("%s CONVS DONE %s usage %s errors %d %s", model, done, USAGE, len(errs), errs[:3])
    log.info("elapsed %.0fs", time.time() - done["t0"])


async def run_agentic(args) -> None:
    """One long reasoning-heavy task per request; divergence located by offset into the output."""
    model = args.model
    tag = f"_{args.tag}" if args.tag else ""
    setup_log(f"log_agentic{tag}_{slug(model)}.txt")
    client, _ = await get_clients_async(model)
    path = RES / f"agentic{tag}_{slug(model)}.jsonl"
    path.unlink(missing_ok=True)
    out = JsonlLogger(path, model=model)
    params = {"max_tokens": args.max_tokens, "temperature": 1.0}
    done = {"samples": 0, "divergent": 0, "unreplayable": 0, "t0": time.time()}

    async def one(k: int, task: str, j: int) -> None:
        ids = native_ids(Conversation(model=model, thinking=True).add_user(task))
        o = (await e0.draw(client, ids, **params))[0]
        toks = list(o.tokens)
        for trim in range(4):  # a cut-off output can end inside a multi-byte character
            st = e0.analyse(model, ids, toks[: len(toks) - trim], True)
            if st["replayable"]:
                break
        out.log(
            task=k, sample=j, prompt=task, **params, prompt_ids=ids, sampled_ids=toks,
            trimmed=trim, logprobs=[round(x, 4) for x in o.logprobs], stop_reason=o.stop_reason,
            text=decode(model, toks), **st,
        )  # fmt: skip
        done["samples"] += 1
        done["divergent"] += bool(st.get("divergent"))
        done["unreplayable"] += not st["replayable"]
        if done["samples"] % 50 == 0:
            log.info("%s agentic %s usage %s", model, done, USAGE)

    jobs = [one(k, task, j) for k, task in enumerate(AGENTIC) for j in range(args.n)]
    errs = [r for r in await gather(jobs, desc=slug(model)) if isinstance(r, Exception)]
    log.info("%s AGENTIC DONE %s usage %s errors %d %s", model, done, USAGE, len(errs), errs[:3])
    log.info("elapsed %.0fs", time.time() - done["t0"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["convs", "agentic"])
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B", choices=MODELS)
    ap.add_argument("--n", type=int, default=1250, help="convs per mix x temperature / samples per agentic task")  # fmt: skip
    ap.add_argument("--mixes", nargs="+", default=["provoking", "ordinary"])
    ap.add_argument("--temps", nargs="+", type=float, default=[1.0, 0.7])
    ap.add_argument("--exchanges", nargs=2, type=int, default=[3, 6])
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. 'long', 'pilot')")
    ap.add_argument("--concurrency", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_concurrency(args.concurrency)
    if args.stage == "convs":
        args.max_tokens = args.max_tokens or 2000
        asyncio.run(run_convs(args))
    else:
        args.max_tokens = args.max_tokens or 6000
        asyncio.run(run_agentic(args))


if __name__ == "__main__":
    main()
