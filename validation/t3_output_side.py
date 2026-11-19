"""Test 3 (failure B): are the returned sampled ids the ids the model actually sampled?

(i)   ordinary prompts, temperature 1: returned per-token sample logprobs must equal the
      teacher-forced logprobs of prompt+returned ids (prompt-scoring path, a separate request).
(ii)  prompts built to elicit NON-canonical output (assistant history written character by
      character or with split tokens, plus a non-canonical prefill). If the server re-encoded
      decoded text, returned ids could never be non-canonical.
(iii) temperature 0, max_tokens=1: returned id must be the argmax of an independent
      next-token query (top-k at the last position of prompt+[id] via the prompt-scoring path).
Every sampled sequence gets one teacher-forced follow-up request with top-5 at every position.
"""

import asyncio
import random
import sys

import prompts
from prompts import IM_END, IM_START, THINK, THINK_END
from tk import MODELS, Log, sample, service

N_PLAIN, N_FORCED_EACH, MAXTOK = 200, 50, 30


def forced_prompts(tok, n_each, seed=7):
    """Chat prompts whose assistant history / prefill is non-canonical. -> list of dicts."""
    rng = random.Random(seed)
    e = lambda s: tok.encode(s, add_special_tokens=False)
    texts = prompts.strings(600, seed)

    def charlevel(text):
        return [c for t in e(text) for c in prompts.chars(tok, t)]

    def splitlevel(text):
        out = []
        for t in e(text):
            p = prompts.pieces(tok, t)
            out += list(rng.choice(p)) if p else [t]
        return out

    def turn(role, content):
        head = [IM_START, *e(role + "\n")]
        if role == "assistant":
            head += [THINK, *e("\n\n"), THINK_END, *e("\n\n")]
        return head + content

    out = []
    for kind, enc, shots in (
        ("charhist", charlevel, 3),
        ("splithist", splitlevel, 3),
        ("charprefill", charlevel, 0),
    ):
        for _ in range(n_each):
            ph = [texts.pop() for _ in range(shots + 1)]
            ids = []
            for p in ph[:-1]:
                ids += turn("user", e("Repeat this exactly: " + p)) + [IM_END, *e("\n")]
                ids += turn("assistant", enc(p)) + [IM_END, *e("\n")]
            target = enc(ph[-1])
            k = rng.randint(2, 8)
            ids += turn("user", e("Repeat this exactly: " + ph[-1])) + [IM_END, *e("\n")]
            ids += turn("assistant", target[:k])
            out.append({"kind": kind, "ids": ids, "target_text": ph[-1], "prefill_len": k})
    return out


async def main(model):
    tag = model.split("/")[-1]
    log = Log(f"t3_output_side_{tag}")
    svc = service()
    c = await svc.create_sampling_client(base_model=model)
    tok = c.get_tokenizer()
    sem = asyncio.Semaphore(100)
    P = [
        {"kind": "plain", "ids": p["canon"], "target_text": p["text"]}
        for p in prompts.build(tok, N_PLAIN)
    ]
    P += forced_prompts(tok, N_FORCED_EACH)
    for i, p in enumerate(P):
        p["pid"] = i

    async def one(p, temperature, n, max_tokens):
        r = await sample(
            c, p["ids"], max_tokens=max_tokens, temperature=temperature, n=n, topk_sample=5, sem=sem
        )
        meta = {
            "model": model,
            "pid": p["pid"],
            "kind": p["kind"],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        log.write({"test": "sample", **meta, **r})

        async def teacher(j, s):  # independent request through the prompt-scoring path
            t = await sample(
                c,
                p["ids"] + s["tokens"],
                max_tokens=1,
                prompt_logprobs=True,
                topk_prompt=5,
                sem=sem,
            )
            n_out = len(s["tokens"])
            log.write(
                {
                    "test": "teacher",
                    **meta,
                    "sample_idx": j,
                    "n_prompt": len(p["ids"]),
                    "sampled_tokens": s["tokens"],
                    "sample_logprobs": s["logprobs"],
                    "sample_topk": s["topk"],
                    "stop_reason": s["stop_reason"],
                    "n_returned": len(t["prompt_logprobs"]),
                    "tf_logprobs": t["prompt_logprobs"][-n_out:],
                    "tf_topk": t["topk_prompt"][-n_out:],
                    "out_text": tok.decode(s["tokens"]),
                    "cache_hit_tokens": t["cache_hit_tokens"],
                }
            )

        await asyncio.gather(*[teacher(j, s) for j, s in enumerate(r["seqs"]) if s["tokens"]])

    jobs = []
    for p in P:
        jobs.append(one(p, 0.0, 1, 1))  # (iii)
        jobs.append(one(p, 0.0, 1, MAXTOK))  # greedy chain
        jobs.append(one(p, 1.0, 2 if p["kind"] == "plain" else 4, MAXTOK))  # (i) / (ii)
    for done, f in enumerate(asyncio.as_completed(jobs), 1):
        await f
        if done % 200 == 0:
            log.say(f"{tag}: {done}/{len(jobs)} sample jobs done")
    log.say(f"{tag}: done -> {log.path}")


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else MODELS[0]))
