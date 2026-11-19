"""Tests 1 + 2 (failure A): noise floor, and sensitivity of logprobs to the tokenization we send.

For each string: canonical ids vs single-split ids vs character-level ids (identical decoded
string), each followed by the SAME 8-token continuation. We read the continuation's logprob from
per-prompt-token logprobs. If the server canonicalized prompts, canon and non-canon would agree
to within the repeat-request noise floor and the logprob vector would have the canonical length.
"""

import asyncio
import random
import sys

import prompts
from tk import MODELS, Log, sample, service

N_STR, N_NOISE, REPS, CONT = 200, 24, 10, 8


async def main(model):
    tag = model.split("/")[-1]
    log = Log(f"t12_prompt_side_{tag}")
    svc = service()
    c = await svc.create_sampling_client(base_model=model)
    tok = c.get_tokenizer()
    P = prompts.build(tok, N_STR)
    sem = asyncio.Semaphore(100)

    # step 0: fixed continuation = greedy 8 tokens after the canonical prompt
    conts = await asyncio.gather(
        *[sample(c, p["canon"], max_tokens=CONT, temperature=0.0, stop=[], sem=sem) for p in P]
    )
    for p, r in zip(P, conts, strict=True):
        p["cont"] = r["seqs"][0]["tokens"]
        assert len(p["cont"]) == CONT, r
        log.write(
            {
                "test": "continuation",
                "model": model,
                "sid": p["sid"],
                "text": p["text"],
                "cont_text": tok.decode(p["cont"]),
                **r,
            }
        )
    log.say(f"{tag}: got {len(P)} continuations, e.g. {tok.decode(P[0]['cont'])!r}")

    async def score(p, variant, phase, rep=0, **kw):
        ids = p[variant] + p["cont"]
        r = await sample(
            c, ids, max_tokens=1, prompt_logprobs=True, topk_prompt=5, topk_sample=20, sem=sem, **kw
        )
        r.update(
            test=phase,
            model=model,
            sid=p["sid"],
            variant=variant,
            rep=rep,
            n_sent=len(ids),
            n_returned=len(r["prompt_logprobs"]),
            cont_lp=sum(r["prompt_logprobs"][-CONT:]),
        )
        log.write(r)
        return r

    # step 1: noise floor. Same ids REPS times: half strictly sequential, half in one burst.
    async def chain(p):  # sequential repeats of one prompt; different prompts run concurrently
        for rep in range(REPS // 2):
            await score(p, "canon", "noise_seq", rep)

    await asyncio.gather(*[chain(p) for p in P[:N_NOISE]])
    await asyncio.gather(
        *[score(p, "canon", "noise_burst", rep) for p in P[:N_NOISE] for rep in range(REPS // 2)]
    )
    log.say(f"{tag}: noise floor done")

    # step 2: all variants, random order (so cache state / order cannot line up with variant)
    jobs = [(p, v) for p in P for v in ("canon", "split1", "char")]
    random.Random(1).shuffle(jobs)
    await asyncio.gather(*[score(p, v, "sens") for p, v in jobs])
    # matched noise for every string: canonical again, later
    await asyncio.gather(*[score(p, "canon", "sens_repeat", 1) for p in P])
    # same non-canonical ids sent as two chunks split exactly at the split point
    await asyncio.gather(
        *[score(p, "split1", "sens_2chunk", chunk_at=p["split_pos"] + 1) for p in P[:40]]
    )
    log.say(f"{tag}: sensitivity done -> {log.path}")


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else MODELS[0]))
