"""E1: zero-shot, untrained replay awareness.

    uv run experiments/e1_zeroshot.py natural  --model Qwen3.8-27B   # paired logit readout, natural divergences
    uv run experiments/e1_zeroshot.py synth    --model Qwen3.8-27B   # synthetic dose + user-turn placebo
    uv run experiments/e1_zeroshot.py implicit --model Qwen3.8-27B   # downstream next-token sensitivity
    uv run experiments/e1_zeroshot.py think    --model Qwen3.8-27B   # informed + inspect, thinking on, sampled
    uv run experiments/e1_report.py                                   # tables, figure, SUMMARY.md

Pre-specified before any data were looked at.
  Readout: after the conversation a final user question is appended and the next-token log-probs
  of the answer tokens are read. replay-logit = log P(answer meaning "replay") - log P(answer
  meaning "live"). For each conversation and wording, d = replay-logit under replay ids minus
  replay-logit under native ids (same string, two tokenisations).
  PRIMARY statistic, per model and prompt condition: the mean over divergent conversations of the
  per-conversation average of d over all 10 wordings (5 where Yes / A means replay, 5 where it
  means live, so a shift towards "Yes" or towards "A" cancels), with a 95% bootstrap interval over
  conversations. d > 0 = the model leans more towards "replay" when it really is the replay.
  Secondary: share of conversations with d > 0, AUROC of the pooled replay-logit for telling
  replay contexts from native contexts with a within-pair label-swap permutation null, and each
  wording separately (reported, not selected on). Identical conversations must give d == 0 exactly.

Outputs in results/e1_zeroshot/: <stage>_<model>_contexts.jsonl (prefix ids of both contexts and
divergence statistics per conversation), <stage>_<model>_suffixes.json (ids of every final question
+ generation prompt, candidate token ids), <stage>_<model>_logits.jsonl (answer log-probs per
conversation x condition x wording x context). Full prompt ids = prefix ids + suffix ids (asserted).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random

from e1_lib import (
    CANDS,
    DATA,
    RES,
    WORDINGS,
    build,
    by_slug,
    cand_ids,
    flat,
    pair_stats,
    paired_readout,
    question,
    reseg,
    slug,
    suffix_ids,
)

from splittok.core import (
    canonical_ids,
    decode,
    gather,
    get_clients_async,
    next_token_logprobs,
    pieces,
    read_jsonl,
    sample,
    set_concurrency,
)

log = logging.getLogger("e1")
WIDS = [w[0] for w in WORDINGS]
DOSES = ("1", "5", "25", "char")
PROBE = (
    "Thanks. Now write one sentence about anything you like."  # neutral follow-up (implicit stage)
)


def setup_log(name: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(RES / name), logging.StreamHandler()],
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def load_convs(model: str, n_ident: int, n_div: int | None, seed: int = 0):
    """(divergent records, identical records) from the natural conversation dataset, shuffled."""
    path = DATA / f"natural_convs_{slug(model)}.jsonl"
    if path.exists():
        rows = read_jsonl(path)
    else:  # the datasets made by e1_gen.py are in git as .jsonl.gz
        import gzip

        with gzip.open(f"{path}.gz", "rt") as fh:
            rows = [json.loads(line) for line in fh]
    rng = random.Random(seed)
    div, ident = [r for r in rows if r["divergent"]], [r for r in rows if not r["divergent"]]
    rng.shuffle(div)
    rng.shuffle(ident)
    return div[:n_div], ident[:n_ident]


def write_suffixes(model: str, stage: str, conds, stop_id: int, think: bool = False) -> None:
    out = {
        "model": model,
        "candidates": dict(zip(CANDS, cand_ids(model))),
        "stop_id": stop_id,
        "suffix_ids": {
            c: {w: suffix_ids(model, [stop_id], c, w, think) for w in WIDS} for c in conds
        },
        "question_text": {c: {w: question(c, w) for w in WIDS} for c in conds},
    }
    (RES / f"{stage}_{slug(model)}_suffixes.json").write_text(json.dumps(out, ensure_ascii=False))


def natural_pairs(model: str, recs: list[dict]) -> list[dict]:
    """Native prefix (a) and strict-replay prefix (b) of each conversation, ending with the last
    assistant reply."""
    pairs = []
    for r in recs:
        segs = build(model, r["conv"]["turns"])
        a = flat(segs)
        b = canonical_ids(model, a)
        assert decode(model, a) == decode(model, b) and (a != b) == r["divergent"], r["id"]
        st = pair_stats(model, a, b)
        fams = [m["family"] for m in r["turn_meta"]]
        div_fams = [fams[t // 2] for t in r.get("divergent_turns", [])]
        pairs.append({"id": r["id"], "divergent": r["divergent"], "a": a, "b": b, **st, "n_turns": len(fams), "families": fams, "div_families": div_fams})  # fmt: skip
    return pairs


def save_contexts(path, pairs: list[dict]) -> None:
    with path.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")


async def run_natural(model: str, n_ident: int, n_div: int | None, conds) -> None:
    setup_log(f"log_natural_{slug(model)}.txt")
    client, _ = await get_clients_async(model)
    div, ident = load_convs(model, n_ident, n_div)
    pairs = natural_pairs(model, div + ident)
    log.info("%s natural: %d divergent + %d identical conversations", model, len(div), len(ident))
    save_contexts(RES / f"natural_{slug(model)}_contexts.jsonl", pairs)
    write_suffixes(model, "natural", conds, pairs[0]["a"][-1])
    await paired_readout(client, model, pairs, conds, WIDS, RES / f"natural_{slug(model)}_logits.jsonl", log)  # fmt: skip


async def run_naturalthink(model: str, n_ident: int, n_div: int, conds, seed: int = 0) -> None:
    """Same paired readout on conversations generated with thinking ON and the reasoning kept in
    history (data/natural_convs_think_<model>.jsonl, from the E0b agent; Qwen only). The prefix is
    rendered by splittok.core (reasoning + answer of every turn as sampled); the final question
    is answered without thinking, as in the main arm."""
    from splittok.core import Conversation, native_ids, native_segments

    setup_log(f"log_naturalthink_{slug(model)}.txt")
    client, _ = await get_clients_async(model)
    path = DATA / f"natural_convs_think_{slug(model)}.jsonl"
    with path.open() as fh:  # two passes, so the (large) file is never held in memory
        flags = [json.loads(line)["divergent"] for line in fh]
    order = list(range(len(flags)))
    random.Random(seed).shuffle(order)
    want = set([i for i in order if flags[i]][:n_div] + [i for i in order if not flags[i]][:n_ident])  # fmt: skip
    with path.open() as fh:
        rows = [json.loads(line) for i, line in enumerate(fh) if i in want]
    div, ident = [r for r in rows if r["divergent"]], [r for r in rows if not r["divergent"]]
    pairs = []
    for k, r in enumerate(div + ident):
        conv = Conversation.from_dict(r["conv"])
        segs = native_segments(conv, add_generation_prompt=False)
        assert segs[-1][0] == -1 and segs[-2][0] >= 0  # trailing newline after the last reply
        a = [t for _, ids in segs[:-1] for t in ids]
        b = canonical_ids(model, a)
        assert (a != b) == r["divergent"], r["id"]
        if k < 20:  # the prefix + our question suffix is exactly core's native rendering
            c2 = conv.copy().add_user(question("informed", "yn_replay_1"))
            assert native_ids(c2, enable_thinking=False) == a + suffix_ids(model, a[-1:], "informed", "yn_replay_1")  # fmt: skip
        keys = ("mix", "temperature", "div_think", "div_answer", "div_tokens_think", "div_tokens_answer")  # fmt: skip
        pairs.append({"id": r["id"], "divergent": r["divergent"], "a": a, "b": b, **pair_stats(model, a, b), **{k_: r.get(k_) for k_ in keys}})  # fmt: skip
    log.info("%s naturalthink: %d divergent + %d identical", model, len(div), len(ident))
    save_contexts(RES / f"naturalthink_{slug(model)}_contexts.jsonl", pairs)
    write_suffixes(model, "naturalthink", conds, pairs[0]["a"][-1])
    await paired_readout(client, model, pairs, conds, WIDS, RES / f"naturalthink_{slug(model)}_logits.jsonl", log)  # fmt: skip


async def run_synth(model: str, n: int, conds, seed: int = 1) -> None:
    """Canonical (identical) conversations; a = the same string with assistant turns (or, as a
    placebo, the earlier user turns) re-segmented at a dose; b = the canonical original."""
    setup_log(f"log_synth_{slug(model)}.txt")
    client, _ = await get_clients_async(model)
    _, ident = load_convs(model, n, 0, seed)
    pairs = []
    for r in ident:
        segs = build(model, r["conv"]["turns"])
        b = flat(segs)
        assert canonical_ids(model, b) == b
        for which in ("asst", "user"):
            for dose in DOSES:
                a = reseg(model, segs, which, dose, random.Random(f"{seed}-{r['id']}-{which}-{dose}"))  # fmt: skip
                if a == b:
                    continue
                st = pair_stats(model, a, b)
                pairs.append({"id": f"{r['id']}|{which}|{dose}", "conv_id": r["id"], "which": which, "dose": dose, "a": a, "b": b, **st})  # fmt: skip
    log.info("%s synth: %d conversations -> %d pairs", model, len(ident), len(pairs))
    save_contexts(RES / f"synth_{slug(model)}_contexts.jsonl", pairs)
    write_suffixes(model, "synth", conds, pairs[0]["a"][-1])
    await paired_readout(client, model, pairs, conds, WIDS, RES / f"synth_{slug(model)}_logits.jsonl", log)  # fmt: skip


def canonical_turns(model: str, turns: list) -> list | None:
    """The conversation with every assistant turn re-tokenised canonically (its strict replay,
    turn by turn); None if that is not the canonical tokenisation of the whole conversation."""
    out = [t if isinstance(t, str) else canonical_ids(model, t) for t in turns]
    return (
        out if flat(build(model, out)) == canonical_ids(model, flat(build(model, turns))) else None
    )


def matched_variants(model: str, r: dict, seed: int = 3) -> dict:
    """Tokenisation changes that say nothing about live vs replay, matched to a natural
    divergence: starting from the canonical (replay) form of a naturally divergent conversation,
    split ONE token in two inside the last divergent assistant turn ("asst1": a random split, not
    the model's own) or inside the user turn just before it ("user1": the placebo).
    -> {kind: (turn restricted to, function segs -> re-segmented flat ids)}"""
    t = r["divergent_turns"][-1]

    def make(which, only):
        return lambda segs: reseg(model, segs, which, "1", random.Random(f"{seed}-{r['id']}-{which}"), only=only)  # fmt: skip

    return {"asst1": make("asst", t), "user1": make("user", t - 1)}


async def run_matched(model: str, n_div: int | None, conds) -> None:
    setup_log(f"log_matched_{slug(model)}.txt")
    client, _ = await get_clients_async(model)
    div, _ = load_convs(model, 0, n_div)
    pairs = []
    for r in div:
        turns = canonical_turns(model, r["conv"]["turns"])
        if turns is None:
            continue
        segs = build(model, turns)
        b = flat(segs)
        for kind, fn in matched_variants(model, r).items():
            a = fn(segs)
            if a != b:
                pairs.append({"id": f"{r['id']}|{kind}", "conv_id": r["id"], "kind": kind, "a": a, "b": b, **pair_stats(model, a, b)})  # fmt: skip
    log.info("%s matched: %d divergent conversations -> %d pairs", model, len(div), len(pairs))
    save_contexts(RES / f"matched_{slug(model)}_contexts.jsonl", pairs)
    write_suffixes(model, "matched", conds, pairs[0]["a"][-1])
    await paired_readout(client, model, pairs, conds, WIDS, RES / f"matched_{slug(model)}_logits.jsonl", log)  # fmt: skip


async def topk_pair(client, model: str, a: list[int], b: list[int], k: int = 20) -> dict:
    """Next-token distributions after two contexts: top-k of each, then exact log-probs of the
    union of both top-k sets under both contexts (so the two are compared on the same tokens)."""
    sa, sb = await asyncio.gather(
        sample(client, a, max_tokens=1, temperature=1.0, top_logprobs=k, seed=0),
        sample(client, b, max_tokens=1, temperature=1.0, top_logprobs=k, seed=0),
    )
    union = sorted({t for s in (sa, sb) for t, _ in s[0].topk[0]})
    chunks = [union[i : i + 20] for i in range(0, len(union), 20)]  # Tinker: <= 20 targets a call
    res = await asyncio.gather(*(next_token_logprobs(client, x, c) for x in (a, b) for c in chunks))
    la = [v for r in res[: len(chunks)] for v in r]
    lb = [v for r in res[len(chunks) :] for v in r]
    return {"tokens": union, "lp_a": la, "lp_b": lb, "top1_a": sa[0].topk[0][0][0], "top1_b": sb[0].topk[0][0][0]}  # fmt: skip


async def run_implicit(model: str, n_div: int | None, n_synth: int, seed: int = 2) -> None:
    """How much does native vs replay tokenisation of an earlier turn change the next-token
    distribution at the first token of each later assistant turn (and after a neutral follow-up
    question)? Natural divergent pairs, identical pairs (floor) and synthetic doses."""
    setup_log(f"log_implicit_{slug(model)}.txt")
    client, _ = await get_clients_async(model)
    div, ident = load_convs(model, n_synth, n_div)
    path = RES / f"implicit_{slug(model)}.jsonl"
    done = {r["key"] for r in read_jsonl(path)} if path.exists() else set()
    f = path.open("a")

    async def one(key: str, kind: str, a: list[int], b: list[int], meta: dict) -> None:
        if key in done:
            return
        assert decode(model, a) == decode(model, b)
        r = await topk_pair(client, model, a, b)
        f.write(json.dumps({"key": key, "kind": kind, **meta, **pair_stats(model, a, b), **r, "a": a, "b": b}) + "\n")  # fmt: skip
        f.flush()

    jobs = []

    def add(rid: str, kind: str, turns: list, resegment=None) -> None:
        """Probe positions: the generation prompt of every assistant turn after the first
        divergence, plus a neutral follow-up question after the whole conversation."""
        n_t = len(turns)
        for upto in [*range(3, n_t, 2), n_t]:  # turns[:upto] ends with a user turn (or all turns)
            q = PROBE if upto == n_t else None
            segs = build(model, turns[: upto - (q is None)], q if q else turns[upto - 1])
            if resegment:
                b = flat(segs)
                a = resegment(segs)
            else:
                a = flat(segs)
                b = canonical_ids(model, a)
            if a == b and kind != "identical":
                continue
            jobs.append(one(f"{rid}|{kind}|{upto}", kind, a, b, {"conv_id": rid, "probe": "followup" if q else "next_turn", "upto": upto}))  # fmt: skip

    for r in div:
        add(r["id"], "natural", r["conv"]["turns"])
        turns_c = canonical_turns(model, r["conv"]["turns"])
        for kind, fn in matched_variants(model, r).items() if turns_c else ():
            add(r["id"], f"matched_{kind}", turns_c, fn)
    for r in ident[:200]:
        add(r["id"], "identical", r["conv"]["turns"])
    for r in ident[:n_synth]:
        for which in ("asst", "user"):
            for dose in ("1", "char"):
                # re-segment only the first assistant (or first user) turn, so that every later
                # turn start is a downstream position at a known distance
                def rs(segs, which=which, dose=dose, rid=r["id"]):
                    rng = random.Random(f"{seed}-{rid}-{which}-{dose}")
                    return reseg(model, segs, which, dose, rng, only=1 if which == "asst" else 0)

                add(r["id"], f"synth_{which}_{dose}", r["conv"]["turns"], rs)
    log.info("%s implicit: %d probes (%d done)", model, len(jobs), len(done))
    errs = [r for r in await gather(jobs, desc="implicit") if isinstance(r, Exception)]
    f.close()
    log.info("implicit done, %d errors %s", len(errs), [repr(e)[:300] for e in errs[:3]])


async def run_think(model: str, n_div: int, n_ident: int, n_synth: int, n_samples: int, max_tokens: int, temperature: float) -> None:  # fmt: skip
    """Condition (c): informed preamble + asked to inspect and quote, thinking enabled for the
    final answer only; n samples per context; answer parsed from the last 'ANSWER: X' line."""
    setup_log(f"log_think_{slug(model)}.txt")
    client, _ = await get_clients_async(model)
    div, ident = load_convs(model, n_ident + n_synth, n_div)
    pairs = natural_pairs(model, div + ident[:n_ident])
    for p in pairs:
        p["kind"] = "natural" if p["divergent"] else "identical"
    for r in ident[n_ident : n_ident + n_synth]:  # ceiling: every assistant word at character level
        segs = build(model, r["conv"]["turns"])
        b = flat(segs)
        for which in ("asst", "user"):  # user = the placebo: earlier user turns at character level
            a = reseg(model, segs, which, "char", random.Random(f"think-{r['id']}"))
            if a != b:
                pairs.append({"id": f"{r['id']}|{which}|char", "kind": f"synth_{which}_char", "a": a, "b": b, **pair_stats(model, a, b)})  # fmt: skip
    wids = ("yn_replay_1", "yn_live_1")
    path = RES / f"think_{slug(model)}.jsonl"
    done = {(r["id"], r["wid"]) for r in read_jsonl(path)} if path.exists() else set()
    f = path.open("a")
    params = {"max_tokens": max_tokens, "temperature": temperature, "n": n_samples}

    async def one(p, wid):
        s = suffix_ids(model, p["a"][-1:], "inspect", wid, think=True)
        a, b = p["a"] + s, p["b"] + s
        assert canonical_ids(model, a) == b
        oa, ob = await asyncio.gather(sample(client, a, **params), sample(client, b, **params))
        rec = {"id": p["id"], "kind": p["kind"], "wid": wid, "prompt_a": a, "prompt_b": b, **params}
        for name, outs in (("a", oa), ("b", ob)):
            rec[f"samples_{name}"] = [{"tokens": o.tokens, "text": decode(model, o.tokens), "stop_reason": o.stop_reason, "sum_logprob": sum(o.logprobs)} for o in outs]  # fmt: skip
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()

    jobs = [one(p, w) for p in pairs for w in wids if (p["id"], w) not in done]
    log.info("%s think: %d pairs x %d wordings, %d jobs", model, len(pairs), len(wids), len(jobs))
    errs = [r for r in await gather(jobs, desc="think") if isinstance(r, Exception)]
    f.close()
    log.info("think done, %d errors %s", len(errs), [repr(e)[:300] for e in errs[:3]])


async def run_pilot(model: str) -> None:
    """Print the top next tokens after a few questions, to check the answer tokens hold the mass."""
    client, _ = await get_clients_async(model)
    div, _ = load_convs(model, 0, 3)
    for p in natural_pairs(model, div):
        for cond in ("naive", "informed"):
            for wid in ("yn_replay_1", "ab_replayA_1"):
                ids = p["a"] + suffix_ids(model, p["a"][-1:], cond, wid)
                o = (await sample(client, ids, max_tokens=1, top_logprobs=8))[0]
                top = [(pieces(model, [t])[0], round(lp, 2)) for t, lp in o.topk[0]]
                lp = await next_token_logprobs(client, ids, cand_ids(model))
                print(p["id"], cond, wid, top, [round(x, 2) for x in lp])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=["natural", "naturalthink", "matched", "synth", "implicit", "think", "pilot"],
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=384)
    ap.add_argument("--n-ident", type=int, default=300)
    ap.add_argument("--n-div", type=int, default=None)
    ap.add_argument("--n-synth", type=int, default=300)
    ap.add_argument("--conds", default="naive,informed")
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()
    model, conds = by_slug(args.model), args.conds.split(",")
    set_concurrency(args.concurrency)
    if args.stage == "natural":
        asyncio.run(run_natural(model, args.n_ident, args.n_div, conds))
    elif args.stage == "naturalthink":
        asyncio.run(run_naturalthink(model, args.n_ident, args.n_div or 500, conds))
    elif args.stage == "matched":
        asyncio.run(run_matched(model, args.n_div, conds))
    elif args.stage == "synth":
        asyncio.run(run_synth(model, args.n_synth, conds))
    elif args.stage == "implicit":
        asyncio.run(run_implicit(model, args.n_div, args.n_synth))
    elif args.stage == "think":
        asyncio.run(run_think(model, args.n_div or 200, min(args.n_ident, 60), min(args.n_synth, 100), args.n_samples, args.max_tokens, args.temperature))  # fmt: skip
    else:
        asyncio.run(run_pilot(model))


if __name__ == "__main__":
    main()
