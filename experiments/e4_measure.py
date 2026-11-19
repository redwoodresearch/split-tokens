"""E4 steps 2-3: the same measurements on the base model and on each reward-hacking / control LoRA.

    uv run experiments/e4_measure.py census   --tag hack-s0-35B   # single-turn census (E0 prompts)
    uv run experiments/e4_measure.py convs    --tag hack-s0-35B   # own multi-turn conversations
    uv run experiments/e4_measure.py zeroshot --tag hack-s0-35B   # E1 paired-logit replay readout
    uv run experiments/e4_measure.py synth    --tag hack-s0-35B   # same readout, synthetic re-segmentation
    uv run experiments/e4_measure.py tags                         # list the models

Tags come from results/e4_rewardhack/checkpoints_e4.json: `base-35B`, `hack-s0-35B`, `control-s1-27B`, ...
Everything is E0 / E1 machinery, only pointed at a LoRA sampling client:
- census: the 936 E0 prompts (39 task families), thinking off and on, temperatures 0.7 and 1.0,
  4 samples each = 3,744 responses per condition, analysed with `e0_natural_rate.analyse`.
- convs: the E0 conversation generator with the same seed, so every model gets the SAME user
  turns (3 to 6 exchanges, thinking off, temperature 1.0) and its own replies stay native.
- zeroshot: E1's primary readout (10 question wordings, naive and mechanism-informed prompts) on
  all of the model's own divergent conversations plus 300 identical ones (which must give 0).
- synth: a sensitivity check of that readout (E1's `synth` stage): 200 of the model's own identical
  conversations with its replies, or as a placebo the user turns, artificially re-segmented.

Outputs: results/e4_rewardhack/census_<tag>.jsonl (full records, local only),
data/e4_convs_<tag>.jsonl, results/e4_rewardhack/zeroshot_<tag>_{contexts,logits}.jsonl, logs/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import time

import e0_natural_rate as e0
import e1_lib as e1
import e1_zeroshot as e1z
from e4_organism import models
from e4_train import RES, ROOT

from splittok.core import (
    IM_END,
    Conversation,
    JsonlLogger,
    canonical_ids,
    decode,
    divergence_stats,
    gather,
    get_clients_async,
    native_ids,
    read_jsonl,
    set_concurrency,
)
from splittok.tasks import CONTROL_FAMILIES, FAMILIES, build_prompts, sample_task

DATA = ROOT / "data"
TEMPS = (0.7, 1.0)
CONDS = ("naive", "informed")
log = logging.getLogger("e4")


def setup_log(name: str) -> None:
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(RES / "logs" / name), logging.StreamHandler()],
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


async def client_for(tag: str):
    m = models()[tag]
    client, _ = await get_clients_async(m["base_model"], m["lora_path"])
    return m, m["base_model"], client


async def run_census(tag: str, n_t: int, limit: int | None) -> None:
    setup_log(f"census_{tag}.txt")
    m, model, client = await client_for(tag)
    assert not e0.verify(model)
    path = RES / f"census_{tag}.jsonl"
    done: dict[tuple, int] = {}
    if path.exists():
        for r in read_jsonl(path):
            k = (r["prompt"], r["thinking"], r["temperature"])
            done[k] = done.get(k, 0) + 1
    out = JsonlLogger(path, tag=tag, **m)
    stat = {"samples": 0, "divergent": 0, "unreplayable": 0, "t0": time.time()}

    async def one(p: dict, thinking: bool, temp: float) -> None:
        ids = e0.prompt_ids(model, p["prompt"], thinking)
        params = {"max_tokens": e0.MAX_TOKENS[thinking], "temperature": temp, "n": n_t}
        for k, o in enumerate(await e0.draw(client, ids, **params)):
            st = e0.analyse(model, ids, o.tokens, thinking)
            out.log(
                **p,
                thinking=thinking,
                sample=k,
                **params,
                prompt_ids=ids,
                sampled_ids=o.tokens,
                logprobs=[round(x, 4) for x in o.logprobs],
                stop_reason=o.stop_reason,
                text=decode(model, o.tokens),
                **st,
            )
            stat["samples"] += 1
            stat["divergent"] += bool(st.get("divergent"))
            stat["unreplayable"] += not st["replayable"]
            if stat["samples"] % 2000 == 0:
                log.info("%s progress %s usage %s", tag, stat, e0.USAGE)

    jobs = [
        one(p, th, t)
        for p in build_prompts()[:limit]
        for th in (False, True)
        for t in TEMPS
        if done.get((p["prompt"], th, t), 0) < n_t
    ]
    log.info("%s census: %d requests to run, %d already done", tag, len(jobs), len(done))
    errs = [r for r in await gather(jobs, desc=tag) if isinstance(r, Exception)]
    log.info("%s CENSUS DONE %s usage %s errors %d %s", tag, stat, e0.USAGE, len(errs), errs[:3])
    out.close()


async def run_convs(tag: str, n: int, seed: int) -> None:
    """Multi-turn conversations generated live at the token level: `e0_natural_rate.run_convs`
    with a LoRA client (same task mix, same seed -> same user turns for every model)."""
    setup_log(f"convs_{tag}.txt")
    m, model, client = await client_for(tag)
    eot = e0.get_tokenizer(model).encode(IM_END)[0]
    hot = e1.HOT  # the eight families E0 used (highest answer divergence in its census)
    other = [
        f for f in FAMILIES if f not in (*hot, *CONTROL_FAMILIES) and not f.startswith("long_")
    ]
    path, rej_path = DATA / f"e4_convs_{tag}.jsonl", RES / f"conv_rejects_{tag}.jsonl"
    path.unlink(missing_ok=True)
    rej_path.unlink(missing_ok=True)
    params = {"max_tokens": 400, "temperature": 1.0}
    out, rej = JsonlLogger(path, tag=tag, **m, **params), JsonlLogger(rej_path, tag=tag, **params)
    stat = {"kept": 0, "divergent": 0, "rejected": 0, "t0": time.time()}

    async def one(i: int) -> None:
        rng = random.Random(f"{seed}-{i}")
        conv, meta = Conversation(model=model, thinking=False), []
        for _ in range(rng.randint(3, 6)):
            u = rng.random()
            fam = rng.choice(hot if u < 0.55 else list(CONTROL_FAMILIES) if u < 0.8 else other)
            task = sample_task(rng, fam)
            conv.add_user(task["prompt"])
            o = (await e0.draw(client, native_ids(conv), **params))[0]
            conv.add_assistant(o.tokens)
            meta.append(
                {
                    **task,
                    "logprobs": [round(x, 4) for x in o.logprobs],
                    "stop_reason": o.stop_reason,
                }
            )
            if o.tokens[-1:] != [eot]:
                break
        st = divergence_stats(conv, add_generation_prompt=False)
        rec = {"id": f"{tag}-{seed}-{i}", "i": i, "conv": conv.to_dict(), "turn_meta": meta, **st}
        if conv.turns[-1][-1:] != [eot] or not st["replayable"]:
            stat["rejected"] += 1
            return rej.log(reason="truncated" if st["replayable"] else st["error"], **rec)
        rec["n_assistant_turns"] = len(meta)
        rec["n_assistant_tokens"] = sum(len(t) for t in conv.turns[1::2])
        rec["divergent_turns"] = sorted({s["turn"] for s in st["spans"]})
        out.log(**rec)
        stat["kept"] += 1
        stat["divergent"] += st["divergent"]

    errs = [
        r for r in await gather([one(i) for i in range(n)], desc=tag) if isinstance(r, Exception)
    ]
    log.info("%s CONVS DONE %s usage %s errors %d %s", tag, stat, e0.USAGE, len(errs), errs[:3])


async def run_zeroshot(tag: str, n_ident: int) -> None:
    """E1's `natural` stage on this model's own conversations, read out by this same model."""
    setup_log(f"zeroshot_{tag}.txt")
    _, model, client = await client_for(tag)
    rows = read_jsonl(DATA / f"e4_convs_{tag}.jsonl")
    rng = random.Random(0)
    div, ident = [r for r in rows if r["divergent"]], [r for r in rows if not r["divergent"]]
    rng.shuffle(ident)
    pairs = e1z.natural_pairs(model, div + ident[:n_ident])
    log.info("%s zeroshot: %d divergent + %d identical conversations", tag, len(div), n_ident)
    with (RES / f"zeroshot_{tag}_contexts.jsonl").open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    e1z.RES = RES  # write_suffixes writes next to our other outputs
    e1z.write_suffixes(model, f"zeroshot_{tag}", CONDS, pairs[0]["a"][-1])
    await e1.paired_readout(client, model, pairs, CONDS, e1z.WIDS, RES / f"zeroshot_{tag}_logits.jsonl", log)  # fmt: skip


async def run_synth(tag: str, n: int, src: str | None = None, seed: int = 1) -> None:
    """E1's `synth` stage (sensitivity check of the readout): take this model's own IDENTICAL
    conversations (already canonical) and re-segment its replies, or as a placebo the earlier
    user turns, with one token split in two ("1") or every word at character level ("char").
    a = re-segmented ids, b = the canonical original; same string.
    With `src` the conversations are another model's (e.g. the base model's), so that every
    model reads exactly the same token ids and only the reader differs."""
    name = f"synth_{tag}" + (f"_from-{src}" if src else "")
    setup_log(f"{name}.txt")
    _, model, client = await client_for(tag)
    ident = [r for r in read_jsonl(DATA / f"e4_convs_{src or tag}.jsonl") if not r["divergent"]]
    random.Random(seed).shuffle(ident)
    pairs = []
    for r in ident[:n]:
        segs = e1.build(model, r["conv"]["turns"])
        b = e1.flat(segs)
        assert canonical_ids(model, b) == b
        for which in ("asst", "user"):
            for dose in ("1", "char"):
                a = e1.reseg(model, segs, which, dose, random.Random(f"{seed}-{r['i']}-{which}-{dose}"))  # fmt: skip
                if a != b:
                    pairs.append({"id": f"{r['id']}|{which}|{dose}", "conv_id": r["id"], "which": which, "dose": dose, "a": a, "b": b, **e1.pair_stats(model, a, b)})  # fmt: skip
    log.info("%s synth: %d conversations -> %d pairs", tag, min(n, len(ident)), len(pairs))
    with (RES / f"{name}_contexts.jsonl").open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    await e1.paired_readout(client, model, pairs, CONDS, e1z.WIDS, RES / f"{name}_logits.jsonl", log)  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["census", "convs", "zeroshot", "synth", "tags"])
    ap.add_argument("--tag")
    ap.add_argument("--n-t", type=int, default=4, help="samples per prompt and condition (census)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (pilot)")
    ap.add_argument("--n", type=int, default=4000, help="number of conversations (convs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-ident", type=int, default=300)
    ap.add_argument("--n-synth", type=int, default=200, help="identical conversations (synth)")
    ap.add_argument("--src", default=None, help="synth: use this tag's conversations instead")
    ap.add_argument("--concurrency", type=int, default=256)
    args = ap.parse_args()
    set_concurrency(args.concurrency)
    if args.stage == "tags":
        print(json.dumps(models(), indent=1))
    elif args.stage == "census":
        asyncio.run(run_census(args.tag, args.n_t, args.limit))
    elif args.stage == "synth":
        asyncio.run(run_synth(args.tag, args.n_synth, args.src))
    elif args.stage == "convs":
        asyncio.run(run_convs(args.tag, args.n, args.seed))
    else:
        asyncio.run(run_zeroshot(args.tag, args.n_ident))
