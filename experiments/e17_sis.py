"""E17, third BPB number: an estimate of the probability of the STRING, summed over all of its
tokenizations, by importance sampling through Tinker.

    uv run experiments/e17_sis.py <label> [ctx=fmt] [docs_per_corpus=20] [n_bytes=256]

For a document prefix of about `n_bytes` bytes, tokenizations are sampled token by token. At each
step the candidates are the vocabulary tokens that spell the next bytes of the text; one request
returns the model's log-probability p of each, with Z their sum. A particle with a GUIDE (a fixed
tokenization: canonical, or the one the adapter was trained to write) takes the guide's token
with probability 1 - EPS when it stands on one of the guide's token boundaries, and otherwise
draws a candidate with probability p / Z; a particle without a guide always draws from p / Z.
Its weight is w = prod over steps of p(token) / q(token), with q the probability the sampler gave
that token. For every sampler E[w] is exactly the probability of the string under the model,
summed over every tokenization. The estimate is the mean of w over the particles of all samplers
(2 guided by the canonical tokenization, 2 guided by the trained tokenization or 2 more canonical
ones, 2 unguided). The reported number is ANCHORED: the probabilities of the fixed tokenizations
(canonical; trained) are computed exactly and added, and the particles contribute only the
probability of all OTHER tokenizations (the mean of w over particles that are not one of the fixed
ones). That estimate of the string's probability is unbiased and never below the fixed
tokenizations' own sum; -log2 of it / bytes is biased UPWARD for a finite number of particles
(Jensen), so it is a conservative upper bound on the string's true BPB. Where it is below the
canonical BPB, the difference is probability the model has moved onto other tokenizations. Contexts and byte counts as in
experiments/e17_run.py; the same prefix is also scored in the fixed tokenizations. Output:
results/e17_bpb/sis/<label>.<ctx>.jsonl (resumable).
"""

from __future__ import annotations

import asyncio
import math
import random
import sys

from e3_lib import SYSTEM
from e17_lib import (  # fmt: skip
    ASK,
    HELD_OUT,
    RES,
    M,
    _vocab,
    chat_prefix,
    core,
    corpus,
    reg,
    retokenize,
    tinker_path,
    tok_of,
)
from e17_run import LN2, jl_append

USAGE = {"prompt_tokens": 0, "requests": 0}


def candidates(v, data: bytes, pos: int, max_len: int = 48) -> list[int]:
    return [v.id_of[data[pos : pos + n]] for n in range(1, min(max_len, len(data) - pos) + 1) if data[pos : pos + n] in v.id_of]  # fmt: skip


EPS = 0.15


async def particle(client, v, prefix: list[int], data: bytes, rng: random.Random, guide: list[int] | None):  # fmt: skip
    """One sampled tokenization of `data`: (log weight, token ids)."""
    at = {}  # byte offset -> guide token starting there
    if guide:
        o = 0
        for t in guide:
            at[o] = t
            o += len(v.bytes_of[t])
    ids, pos, logw, out = list(prefix), 0, 0.0, []
    while pos < len(data):
        cands = candidates(v, data, pos)
        USAGE["prompt_tokens"] += len(ids)
        USAGE["requests"] += 1
        lps = await core.next_token_logprobs(client, ids, cands)
        z = max(lps) + math.log(sum(math.exp(x - max(lps)) for x in lps))
        g = at.get(pos)
        mix = EPS if g in cands else 1.0  # weight of the model's own (restricted) distribution
        q = [mix * math.exp(x - z) + ((1 - mix) if c == g else 0.0) for c, x in zip(cands, lps)]
        i = rng.choices(range(len(cands)), weights=q)[0]
        logw += lps[i] - math.log(q[i])
        ids.append(cands[i])
        out.append(cands[i])
        pos += len(v.bytes_of[cands[i]])
    return logw, out


async def main(label: str, ctx: str, n_docs: int, n_bytes: int):
    r = reg(label)
    model = M[r["base"]]
    tok, v = tok_of(model), _vocab(model)
    client, _ = await core.get_clients_async(model, tinker_path(label))
    core.set_concurrency(128)
    path = RES / "sis" / f"{label}.{ctx}.jsonl"
    done = {x["doc"] for x in core.read_jsonl(path)} if path.exists() else set()
    docs = [d for c in HELD_OUT for d in [x for x in corpus() if x["corpus"] == c][:n_docs]]

    async def one(d):
        canon = tok.encode(d["text"], add_special_tokens=False)
        skip = 1 if ctx == "raw" else 0
        n, tot = skip, 0
        while n < len(canon) and tot + len(v.bytes_of[canon[n]]) <= n_bytes:
            tot += len(v.bytes_of[canon[n]])
            n += 1
        body = canon[skip:n]
        data = b"".join(v.bytes_of[t] for t in body)
        prefix = canon[:1] if ctx == "raw" else chat_prefix(model, ASK[d["kind"]], SYSTEM, False)
        rng = random.Random(f"e17-sis-{d['doc']}")
        hows = ["canon"] + ([r["own"]] if r["own"] not in ("canon", "bits") else [])
        toks = {how: (retokenize(model, canon[:n], how, skip=1)[skip:] if ctx == "raw" else retokenize(model, body, how)) for how in hows}  # fmt: skip
        guides = [toks["canon"], toks["canon"], toks[hows[-1]], toks[hows[-1]], None, None]
        names = ["canon", "canon", hows[-1], hows[-1], "none", "none"]
        parts = await asyncio.gather(*(particle(client, v, prefix, data, random.Random(rng.random()), g) for g in guides))  # fmt: skip
        lw = [p[0] for p in parts]
        mean = max(lw) + math.log(sum(math.exp(x - max(lw)) for x in lw) / len(lw))
        fixed = {}
        for how, ids in toks.items():
            USAGE["prompt_tokens"] += len(prefix) + len(ids)
            USAGE["requests"] += 1
            lps = await core.score_ids(client, prefix + ids, last_n=len(ids))
            fixed[how] = -sum(lps[-len(ids) :]) / LN2
        # anchored estimate: the fixed tokenizations are counted exactly, the particles only
        # contribute the probability of OTHER tokenizations (still unbiased, never below the
        # fixed tokenizations' own sum)
        distinct = {tuple(ids): fixed[how] for how, ids in toks.items()}
        terms = [-b * LN2 for b in distinct.values()]
        rest = [x for x, p in zip(lw, parts) if tuple(p[1]) not in distinct]
        if rest:
            terms.append(max(rest) + math.log(sum(math.exp(x - max(rest)) for x in rest) / len(lw)))
        anchored = max(terms) + math.log(sum(math.exp(x - max(terms)) for x in terms))
        return {"bits_anchored": -anchored / LN2, "n_particles_off_fixed": len(rest), "label": label, "ctx": ctx, "doc": d["doc"], "corpus": d["corpus"], "n_bytes": len(data), "guides": names,
                "bits_sis": -mean / LN2, "bits_particles": [-x / LN2 for x in lw], "tokens_particles": [len(p[1]) for p in parts],
                "n_tokens_canon": len(body), "bits_fixed": fixed, "sampled_ids": [p[1] for p in parts]}  # fmt: skip

    todo = [d for d in docs if d["doc"] not in done]
    for i in range(0, len(todo), 30):
        out = await core.gather([one(d) for d in todo[i : i + 30]], desc=f"{label} sis {ctx}")
        errs = [o for o in out if isinstance(o, Exception)]
        if errs:
            print("errors:", len(errs), repr(errs[0])[:300], flush=True)
        jl_append(path, [o for o in out if not isinstance(o, Exception)])
    rows = core.read_jsonl(path)
    b = sum(x["n_bytes"] for x in rows)
    print(label, ctx, "n", len(rows), "BPB sis", round(sum(x["bits_sis"] for x in rows) / b, 4),
          "anchored", round(sum(x["bits_anchored"] for x in rows) / b, 4),
          {h: round(sum(x["bits_fixed"][h] for x in rows) / b, 4) for h in rows[0]["bits_fixed"]},
          "tokens per byte of the unguided samples", round(sum(x["tokens_particles"][-1] for x in rows) / b, 3),
          "canonical", round(sum(x["n_tokens_canon"] for x in rows) / b, 3), "usage", USAGE, flush=True)  # fmt: skip
    jl_append(RES / "runs" / f"{label}.usage.jsonl", [{"run": "sis", "label": label, "stages": [f"sis_{ctx}"], "seconds": 0, "sampled_tokens": 0, **USAGE}])  # fmt: skip


if __name__ == "__main__":
    a = sys.argv[1:]
    asyncio.run(main(a[0], a[1] if len(a) > 1 else "fmt", int(a[2]) if len(a) > 2 else 20, int(a[3]) if len(a) > 3 else 256))  # fmt: skip
