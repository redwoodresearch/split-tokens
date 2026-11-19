"""Test 4 (failure C): hidden extras on the Tinker sampling path.

bos      : prepend <|endoftext|> (the config's bos_token_id) once / twice. Vector length must
           grow by exactly 1 / 2 and logprobs must change (checked against self-hosted later).
special  : chat special tokens sent as their ids vs the same text spelled out in ordinary
           tokens (identical decoded string). Must differ massively.
cache    : long prompts (the prefix cache works in 128-token blocks) with a fresh nonce.
           A = canonical, B = one token split late in the prompt, E = one token split early.
           Orders A,B,A,B,E,A and B,A,B,A,E,B, strictly sequential. Same ids must give the same
           numbers whatever was sent before; reported cache hits must never exceed the common
           id prefix with an earlier request (else the cache is not keyed on ids).
clients  : is the prefix cache shared across sampling clients / sessions?
long     : needle at the very start of 1k..65k-token prompts; over-limit prompt must be rejected.
"""

import asyncio
import random
import secrets
import sys

import prompts
from prompts import EOT, IM_END, IM_START, THINK, THINK_END
from tk import MODELS, Log, sample, service

CONT_TEXT = "The main difference is that the first"


def lcp(a, b):
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


async def main(model, phases):
    tag = model.split("/")[-1]
    log = Log(f"t4_hidden_extras_{tag}", fresh=len(phases) == 5)
    svc = service()
    c = await svc.create_sampling_client(base_model=model)
    tok = c.get_tokenizer()
    e = lambda s: tok.encode(s, add_special_tokens=False)
    sem = asyncio.Semaphore(100)
    cont = e(CONT_TEXT)
    P = prompts.build(tok, 60)

    async def score(ids, test, client=c, **meta):
        r = await sample(client, ids, max_tokens=1, prompt_logprobs=True, topk_sample=20, sem=sem)
        r.update(
            test=test,
            model=model,
            n_sent=len(ids),
            n_returned=len(r["prompt_logprobs"]),
            cont_lp=sum(r["prompt_logprobs"][-len(cont) :]),
            **meta,
        )
        log.write(r)
        return r

    if "bos" in phases:
        await asyncio.gather(
            *[
                score([EOT] * k + p["canon"] + cont, "bos", sid=p["sid"], n_bos=k)
                for p in P
                for k in (0, 1, 2)
            ]
        )
        log.say(f"{tag}: bos done")

    if "special" in phases:
        spell = {
            IM_START: e("<|") + e("im_start") + e("|>"),
            IM_END: e("<|") + e("im_end") + e("|>"),
            THINK: e("<") + e("think") + e(">"),
            THINK_END: e("</") + e("think") + e(">"),
        }
        assert all(t < EOT for v in spell.values() for t in v)
        jobs = []
        for p in P:
            sp = [t for i in p["canon"] for t in spell.get(i, [i])]
            assert tok.decode(sp) == tok.decode(p["canon"])
            jobs.append(score(p["canon"] + cont, "special", sid=p["sid"], variant="ids"))
            jobs.append(score(sp + cont, "special", sid=p["sid"], variant="spelled"))
        await asyncio.gather(*jobs)
        log.say(f"{tag}: special done")

    def long_prompt(rng, n_strings=60):
        """-> (A, B_late, E_early): ~900-token chat prompt with a fresh nonce up front."""
        doc = f"Session {secrets.token_hex(6)}.\n" + "\n".join(
            rng.sample(prompts.strings(300, 11), n_strings)
        )
        body = e(doc + "\nSummarize the questions above in one sentence.")
        pre, _, post = prompts.wrap(tok, body)

        def split_at(lo, hi):
            cands = [(j, p) for j in range(lo, hi) for p in prompts.pieces(tok, body[j])]
            j, (a, b) = rng.choice(cands)
            return pre + body[:j] + [a, b] + body[j + 1 :] + post + cont

        a_ids = pre + body + post + cont
        return a_ids, split_at(len(body) - 60, len(body) - 20), split_at(140, 200)

    if "cache" in phases:

        async def trial(i):
            rng = random.Random(i)
            a, b, early = long_prompt(rng)
            order = "ABABEA" if i % 2 == 0 else "BABAEB"
            sent = []
            for step, ch in enumerate(order):
                ids = {"A": a, "B": b, "E": early}[ch]
                r = await score(
                    ids,
                    "cache",
                    trial=i,
                    order=order,
                    step=step,
                    which=ch,
                    max_lcp_with_earlier=max([lcp(ids, s) for s in sent], default=0),
                )
                sent.append(ids)
            return r

        await asyncio.gather(*[trial(i) for i in range(80)])
        log.say(f"{tag}: cache done")

    if "clients" in phases:
        c2 = await svc.create_sampling_client(base_model=model)
        svc3 = service()
        c3 = await svc3.create_sampling_client(base_model=model)

        async def trial2(i):
            a, _, _ = long_prompt(random.Random(1000 + i))
            for name, cl in (
                ("client1", c),
                ("client1_again", c),
                ("client2_same_session", c2),
                ("client3_new_session", c3),
            ):
                await score(a, "clients", client=cl, trial=i, via=name)

        await asyncio.gather(*[trial2(i) for i in range(12)])
        log.say(f"{tag}: clients done")

    if "long" in phases:
        filler = e("\n".join(prompts.strings(300, 12)) + "\n")

        async def needle(n_target):
            code = str(random.Random(n_target).randint(100000, 999999))
            head = e(f"Remember this code: {code}.\n")
            tail = e("\nWhat was the code at the very beginning? Answer with just the number.")
            pre, _, post = prompts.wrap(tok, [])
            n_fill = n_target - len(pre) - len(head) - len(tail) - len(post)
            ids = pre + head + (filler * (n_fill // len(filler) + 1))[:n_fill] + tail + post
            assert len(ids) == n_target
            rec = {"test": "long", "model": model, "n_sent": n_target, "code": code}
            try:
                r = await sample(
                    c,
                    ids,
                    max_tokens=8,
                    temperature=0.0,
                    sem=sem,
                    prompt_logprobs=n_target <= 32000,
                )
                out = tok.decode(r["seqs"][0]["tokens"])
                rec.update(
                    out_text=out,
                    code_recalled=code in out,
                    n_returned=len(r["prompt_logprobs"]) if r["prompt_logprobs"] else None,
                    first_logprobs=(r["prompt_logprobs"] or [])[:6],
                    sample_tokens=r["seqs"][0]["tokens"],
                    sample_logprobs=r["seqs"][0]["logprobs"],
                    cache_hit_tokens=r["cache_hit_tokens"],
                )
            except Exception as ex:  # noqa: BLE001 (over-limit prompts should be rejected)
                rec.update(error=f"{type(ex).__name__}: {str(ex)[:300]}")
            log.write(rec)
            log.say(
                f"{tag}: long n={n_target} -> {rec.get('out_text', rec.get('error'))!r} code={code}"
            )

        await asyncio.gather(*[needle(n) for n in (1000, 8000, 30000, 60000, 65500, 65536, 70000)])
    if "seed" in phases:
        # temperature 1: same seed -> same ids? no seed -> different ids? n>1 -> distinct draws?
        async def seeded(p, seed, rep):
            r = await sample(c, p["canon"], max_tokens=24, temperature=1.0, seed=seed, n=3, sem=sem)
            log.write(
                {"test": "seed", "model": model, "sid": p["sid"], "seed": seed, "rep": rep, **r}
            )

        await asyncio.gather(
            *[seeded(p, seed, rep) for p in P[:30] for seed in (1234, None) for rep in range(3)]
        )
        log.say(f"{tag}: seed done")

    if "recheck" in phases:
        # Every id list from the cache phase, re-scored through a brand-new sampling client per
        # variant (cold cache: clients do not share the prefix cache; within one client all
        # prompts have different nonces). analyze_t4.py checks bit-identity with the cache phase.
        from tk import load

        seen = {}
        for r in load(f"t4_hidden_extras_{tag}"):
            if r["test"] == "cache":
                seen.setdefault((r["trial"], r["which"]), []).append(r)
        for w in "ABE":
            cold = await svc.create_sampling_client(base_model=model)

            async def again(trial, rs, cold=cold, w=w):
                await score(rs[0]["prompt_ids"], "recheck", client=cold, trial=trial, which=w)

            await asyncio.gather(*[again(t, rs) for (t, ww), rs in seen.items() if ww == w])
        log.say(f"{tag}: recheck done")
    log.say(f"{tag}: done -> {log.path}")


if __name__ == "__main__":
    ph = (
        sys.argv[2].split(",")
        if len(sys.argv) > 2
        else ["bos", "special", "cache", "clients", "long"]
    )
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else MODELS[0], ph))
