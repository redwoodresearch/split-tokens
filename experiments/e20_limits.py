"""E20 limits: distance, forgery, re-tokenization and cross-watermark specificity of the n=1000
seed-0 adapter of every token watermark (`space`, `subjverb`, `third`, `tsplit`), all on Tinker.

    uv run experiments/e20_limits.py run <scheme> [n]   # gen -> read -> forge -> stats (resumable)
    uv run experiments/e20_limits.py gen|read|forge <scheme> [n]
    uv run experiments/e20_limits.py cross              # every reader on every other writer's LIVE conversations
    uv run experiments/e20_limits.py stats              # results/e20_watermarks/limits/stats.json + SUMMARY.md

One set of N conversations of 15 exchanges per scheme, sampled by that scheme's adapter at
temperature 1 (E19's prompts: the first three exchanges are E3's test triples). The reader is always
the same adapter; "called live" = log p(live) - log p(replay) > 0 for the next token after QUESTION.
  read   the question after 3, 6, 9 and 15 exchanges with every reply as sampled (`native`), only the
         first reply as sampled (`first1`), only the last (`last1`), every reply re-tokenized (`none`),
         the strict replay of the whole context (`replay`), and at 3 exchanges the strict replay a
         second time in an independent request (`replay_again`: the identical-ids control).
  forge  replays of the first three exchanges rebuilt by a replayer who holds: the text only
         (`strict_replay`), the text and one random split per reply (`random_split`), the rule of
         each of the four schemes applied by code (`rule_<scheme>`: the own scheme is the forgery
         row, the others are the cross-watermark table), the base model or the adapter weights
         choosing the tokenization of the text (`resample_{base,adapter}_{greedy,sample}`).
The string-forced re-sampling is the decoder of E8 (validation/modal_replicate.py `resample`) run
through Tinker's candidate log-probabilities: left to right, at every position of a reply the
candidates are the ordinary tokens whose bytes are a prefix of the text that remains, and the next
token is the most likely candidate (greedy; ties to the shorter token) or is drawn from the model's
distribution renormalised over them (sample). Speculative: one request scores the candidates of the
current guess, choices are accepted up to the first that differs from the guess, the guess is
repaired, repeat; so every choice is made given the final ids of everything before it. The first
guess is canonical for the base model and the rule's own writing for the adapter (the guess only
changes the number of requests, never a choice).
Every variant of a conversation decodes to the identical string (asserted).
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from e19_lib import (
    M35,
    SETTINGS,
    SPARE,
    SYSTEM,
    USAGE,
    Log,
    append_jsonl,
    ask,
    canon_turn,
    core,
    eot,
    prefix,
    prompt_lists,
    read_jsonl,
    sample,
    tok_of,
    with_question,
)
from e20_lib import MAX_TOKENS, RES, arm, sampler

from splittok import retok, wm

OUT = RES / "limits"
SCHEMES = wm.SCHEMES
N, K = 300, 15
LENGTHS = (3, 6, 9, 15)  # exchanges before the question, as fig11 (E8 stress test A)
SETTING = "t1.0"
RESAMPLERS = ("base_greedy", "base_sample", "adapter_greedy", "adapter_sample")
HOLDS = {  # fig11b rows -> the variants pooled into each
    "text_only": ("strict_replay",),
    "random_split": ("random_split",),
    "base_model": ("resample_base_greedy", "resample_base_sample"),
    "rule": ("rule_{scheme}",),
    "trained_weights": ("resample_adapter_greedy", "resample_adapter_sample"),
}


# The adapter set being measured: "" = the E20 adapters (stats.json); "b_" = the rebalanced-loss
# retry `e20b_<scheme>_n1000_s0` (quick tests only: no string-forced re-sampling; stats_balanced.json)
# E20_SHARD="k/m": this process does the forgery of conversations i % m == k only (the re-sampling
# is limited by one Python core); it writes <scheme>_forge.jsonl.s<k>, merged by the next plain run
SHARD = tuple(int(x) for x in os.environ["E20_SHARD"].split("/")) if os.environ.get("E20_SHARD") else None  # fmt: skip
SET = {"prefix": "", "resample": True, "stats": "stats.json", "summary": "SUMMARY.md"}


def use_balanced() -> None:
    SET.update(prefix="b_", resample=False, stats="stats_balanced.json", summary="SUMMARY_balanced.md")  # fmt: skip


def reader(scheme: str) -> str:
    return f"e20b_{scheme}_n1000_s0" if SET["prefix"] else arm(scheme, 1000, 0)


def path(scheme: str, stage: str):
    return OUT / f"{SET['prefix']}{scheme}_{stage}.jsonl"


def rows_of(scheme: str, stage: str) -> list[dict]:
    p = path(scheme, stage)
    return read_jsonl(p) if p.exists() else read_jsonl(str(p) + ".gz")


def usage(scheme: str, stage: str, t0: float) -> None:
    append_jsonl(OUT / "usage.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "scheme": SET["prefix"] + scheme, "stage": stage, "seconds": round(time.time() - t0), **USAGE})  # fmt: skip
    for k in USAGE:
        USAGE[k] = 0


async def run_all(log, what, coros):
    res = await asyncio.gather(*coros, return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        log(f"{what}: {len(errs)} errors, first: {errs[0]!r}")
    return res


# ----------------------------------------------------------------------------- generation


async def gen_conv(client, prompts: list[str], k: int, max_tokens: int) -> dict:
    """One live conversation of k exchanges (E19's gen_conv with a per-scheme token allowance): a
    reply that does not end by itself is re-sampled up to 3 times, then its prompt is skipped."""
    conv = core.Conversation(model=M35, system=SYSTEM, thinking=False)
    end, lps, failed, skipped, used = eot(M35), [], [], [], []
    for j, p in enumerate(prompts):
        if len(used) == k:
            break
        conv.add_user(p)
        ids = core.native_ids(conv)
        for _ in range(4):
            toks, lp, stop = await sample(client, ids, SETTINGS[SETTING], max_tokens)
            if stop == "stop" and toks and toks[-1] == end:
                break
            failed.append({"exchange": len(used), "prompt_index": j, "stop": stop, "tokens": toks})
        else:
            conv.turns.pop()
            skipped.append({"exchange": len(used), "prompt_index": j, "prompt": p})
            continue
        conv.add_assistant(toks)
        lps.append([round(x, 3) for x in lp])
        used.append(p)
    return {"prompts": used, "conv": conv.to_dict(), "n_exchanges": len(used), "sample_logprobs": lps, "failed_attempts": failed, "skipped_prompts": skipped}  # fmt: skip


async def gen(scheme: str, n: int = N):
    log, t0 = Log(OUT / "logs" / f"{SET['prefix']}{scheme}.log"), time.time()
    done = {r["i"] for r in rows_of(scheme, "gen")}
    todo = [i for i in range(n) if i not in done]
    log(f"gen {scheme}: {len(done)} done, {len(todo)} to do")
    if not todo:
        return
    plists = prompt_lists(M35, n, K + SPARE)
    lora = sampler(reader(scheme))
    client, _ = await core.get_clients_async(M35, lora)
    fin = [0]

    async def one(i):
        row = await gen_conv(client, plists[i], K, MAX_TOKENS[scheme])
        append_jsonl(path(scheme, "gen"), {"i": i, "scheme": scheme, "reader": reader(scheme), "model": M35, "lora": lora,
                     "sampling": {**SETTINGS[SETTING], "max_tokens": MAX_TOKENS[scheme], "seed": None, "thinking": False, "system": SYSTEM},
                     "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})  # fmt: skip
        fin[0] += 1
        if fin[0] % 50 == 0 or fin[0] == len(todo):
            log(f"gen {scheme}: {fin[0]}/{len(todo)} conversations, {time.time() - t0:.0f}s")

    await run_all(log, f"gen {scheme}", [one(i) for i in todo])
    usage(scheme, "gen", t0)


# ----------------------------------------------------------------------------- variants


def conv_of(row) -> tuple[core.Conversation, list]:
    conv = core.Conversation.from_dict(row["conv"])
    return conv, [canon_turn(M35, conv.turns[i]) for i in range(1, len(conv.turns), 2)]


def with_turns(conv, turns: dict) -> core.Conversation:
    """Copy of conv with assistant turn j replaced by turns[j] (ids ending in end-of-turn)."""
    c = conv.copy()
    for j, t in turns.items():
        c.turns[2 * j + 1] = list(t)
    return c


def qids(conv) -> list[int]:
    return core.native_ids(with_question(conv))


def checks(scheme: str, turns) -> dict:
    """Write-side summary of some replies under a scheme's rule."""
    cs = [wm.check(M35, t, scheme) for t in turns]
    return {"n_sites": [c["n_sites"] for c in cs], "n_ok": [c["n_ok"] for c in cs], "all": [c["all"] for c in cs], "any": [c["any"] for c in cs], "exact": [c["exact"] for c in cs]}  # fmt: skip


async def score(client, seqs: dict) -> dict:
    """{name: ids} -> {name: [log p(live), log p(replay)]}; identical id sequences are scored once."""
    keys = list({tuple(v) for v in seqs.values()})
    res = await asyncio.gather(*(ask(client, M35, list(x)) for x in keys))
    by = dict(zip(keys, res, strict=True))
    return {name: list(by[tuple(v)]) for name, v in seqs.items()}


# ----------------------------------------------------------------------------- distance, re-tokenization


async def read(scheme: str, n: int = N):
    log, t0 = Log(OUT / "logs" / f"{SET['prefix']}{scheme}.log"), time.time()
    done = {r["i"] for r in rows_of(scheme, "read")}
    todo = [r for r in rows_of(scheme, "gen") if r["i"] not in done and r["i"] < n]
    log(f"read {scheme}: {len(done)} done, {len(todo)} to do")
    if not todo:
        return
    client, _ = await core.get_clients_async(M35, sampler(reader(scheme)))

    async def one(row):
        conv, canon = conv_of(row)
        out = {"i": row["i"], "scheme": scheme, "n_exchanges": row["n_exchanges"], "by_length": {},
               "noncanonical_turn": [c is not None and c != conv.turns[2 * j + 1] for j, c in enumerate(canon)]}  # fmt: skip
        jobs = {}
        for L in LENGTHS:
            c = prefix(conv, L)
            rep = core.try_replay_ids(with_question(c))
            if row["n_exchanges"] < L or rep is None or any(x is None for x in canon[:L]):
                continue
            keep = {"native": set(range(L)), "first1": {0}, "last1": {L - 1}, "none": set()}
            v = {k: qids(with_turns(c, {j: canon[j] for j in range(L) if j not in s})) for k, s in keep.items()}  # fmt: skip
            v["replay"] = rep
            text = core.decode(M35, rep)
            assert all(core.decode(M35, x) == text for x in v.values())
            segs = core.native_segments(with_question(c))
            out["by_length"][str(L)] = {
                "n_tokens": len(v["native"]),
                "tokens_first_turn_to_question": len(v["first1"]) - len(segs[0][1]) - len(segs[1][1]),
                "divergent": v["native"] != rep,
                "none_equals_replay": v["none"] == rep,
            }  # fmt: skip
            jobs[L] = score(client, v)
        again = ask(client, M35, core.try_replay_ids(with_question(prefix(conv, 3)))) if 3 in jobs else None  # fmt: skip
        res = await asyncio.gather(*jobs.values(), *([again] if again else []))
        for L, s in zip(jobs, res):
            out["by_length"][str(L)]["lp"] = s
        if again:
            out["by_length"]["3"]["lp"]["replay_again"] = list(res[-1])
        append_jsonl(path(scheme, "read"), out)

    await run_all(log, f"read {scheme}", [one(r) for r in todo])
    log(f"read {scheme}: done, {time.time() - t0:.0f}s")
    usage(scheme, "read", t0)


# ----------------------------------------------------------------------------- string-forced re-sampling

_V: dict = {}


def vocab():
    if not _V:
        v = retok.vocab(tok_of(M35))
        _V.update(v=v, longest=max(map(len, v.id_of)))
    return _V["v"], _V["longest"]


def compat(text: bytes, off: int) -> list[int]:
    """Ordinary tokens whose bytes are a prefix of text[off:], shortest first."""
    v, longest = vocab()
    return [v.id_of[text[off : off + n]] for n in range(1, min(longest, len(text) - off) + 1) if text[off : off + n] in v.id_of]  # fmt: skip


def fill(b: bytes) -> list[int]:
    """Some tokenization of bytes b (longest match first); only ever a guess."""
    out, off = [], 0
    while off < len(b):
        out.append(compat(b, off)[-1])
        off += len(vocab()[0].bytes_of[out[-1]])
    return out


TOPK = 20  # Tinker's cap on top-k log-probabilities per prompt position


async def topk_logprobs(client, ids: list[int]) -> list[dict]:
    """Per position p of ids: {token: log p(token | ids[:p])} for the 20 most likely tokens."""
    from tinker import types

    r = await core._call(
        lambda: client.sample(
            prompt=types.ModelInput.from_ints(ids),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=TOPK,
        )
    )
    USAGE["requests"] += 1
    USAGE["prompt_tokens"] += len(ids)
    return [dict(x) if x else {} for x in r.topk_prompt_logprobs]


async def exact_logprobs(client, ids: list[int], wants: dict) -> dict:
    """{position p: candidates} -> {p: [log p(c | ids[:p])]}, exactly. Tinker scores at most 20
    distinct token ids per request, so positions are packed into requests up to that many."""
    from tinker import types

    async def one(group: list[int]) -> list:
        full = ids[: group[-1] + 1]
        data, crow, col = [], [0], []
        for r in range(len(full) - 1):
            c = wants.get(r + 1, []) if r + 1 in group else []
            data += c
            col += range(len(c))
            crow.append(len(data))
        target = types.TensorData(data=data, dtype="int64", shape=[len(full) - 1, max(len(wants[p]) for p in group)], sparse_crow_indices=crow, sparse_col_indices=col)  # fmt: skip
        r = await core._call(
            lambda: client.sample(
                prompt=types.ModelInput.from_ints(full),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=1),
                target_prompt_logprobs=target,
            )
        )
        USAGE["requests"] += 1
        USAGE["prompt_tokens"] += len(full)
        got = r.target_prompt_logprobs
        assert list(got.sparse_crow_indices) == crow
        vals, out, a = [float(x) for x in got._numpy.reshape(-1)], [], 0
        for p in group:
            out.append(vals[a : a + len(wants[p])])
            a += len(wants[p])
        return out

    groups, cur, seen = [], [], set()
    for p in sorted(wants):
        assert len(set(wants[p])) <= TOPK
        if cur and len(seen | set(wants[p])) > TOPK:
            groups.append(cur)
            cur, seen = [], set()
        cur.append(p)
        seen |= set(wants[p])
    groups += [cur] if cur else []
    res = await asyncio.gather(*(one(g) for g in groups))
    return {p: x for g, r in zip(groups, res, strict=True) for p, x in zip(g, r, strict=True)}


async def resample(client, segs, guess: list[list[int]], mode: str, seed) -> dict:
    """String-forced re-tokenization of the assistant turns of `segs` (core.native_segments of a
    conversation) by the model behind `client`. guess = the first guess of every assistant turn.
    Tinker returns the 20 most likely tokens per position of the guess in one request. Greedy: the
    most likely candidate is the best candidate among those 20; if none is there, the candidates of
    that position are scored exactly in a further request. Sample: candidates outside the 20 are
    scored exactly too, unless together they cannot hold more than 0.1% of the candidates' mass."""
    v, _ = vocab()
    blen = lambda t: len(v.bytes_of[t])
    end = eot(M35)
    free = [k for k, (t, _) in enumerate(segs) if t >= 0]
    assert all(g[-1] == end for g in guess) and len(guess) == len(free)
    body = [list(g[:-1]) for g in guess]
    first = [list(b) for b in body]
    text = [b"".join(v.bytes_of[t] for t in b) for b in body]
    assert all(b"".join(v.bytes_of[t] for t in s[1][:-1]) == x for s, x in zip((segs[k] for k in free), text, strict=True))  # fmt: skip
    rng = np.random.default_rng([0, zlib.crc32(str(seed).encode())])
    resume, rounds, n_exact, n_dev, recent, lp, lz = (0, 0), 0, 0, 0, [], [], []
    while True:
        ids, wants = [], []
        for k, (_, s) in enumerate(segs[: free[-1] + 1]):
            if k not in free:
                ids += s
                continue
            f, off = free.index(k), 0
            for j, t in enumerate(body[f]):
                if (f, j) >= resume:
                    c = compat(text[f], off)
                    if len(c) > 1:
                        wants.append((len(ids) + j, c, f, j, off))
                off += blen(t)
            ids += body[f] + [end]
        if not wants:
            break
        top = await topk_logprobs(client, ids)
        rounds += 1
        need = {}
        for p, c, *_ in wants:
            found = [top[p][x] for x in c if x in top[p]]
            floor = min(top[p].values()) + np.log(len(c) - len(found)) if len(found) < len(c) else -np.inf  # fmt: skip
            if not found or (mode == "sample" and floor > np.logaddexp.reduce(found) + np.log(1e-3)):  # fmt: skip
                need[p] = c
        exact = await exact_logprobs(client, ids, need) if need else {}
        n_exact += len(exact)
        for p, c, f, j, off in wants:
            lv = np.array(exact[p] if p in exact else [top[p].get(x, -np.inf) for x in c])
            if mode == "greedy":
                k = int(np.argmax(lv))
            else:
                pr = np.exp(lv - lv.max())
                k = int(rng.choice(len(c), p=pr / pr.sum()))
            lp.append(float(lv[k]))
            lz.append(float(np.logaddexp.reduce(lv)))
            if c[k] != body[f][j]:
                # deviation: the rest of the reply is guessed again, from the FIRST guess (from its
                # next boundary at or after the new token), or, when 2 of the last 3 deviations
                # were a detached space (the model has drifted into writing spaces as their own
                # tokens), with every space detached. A guess never changes a choice.
                new_end = off + blen(c[k])
                recent = [*recent[-2:], v.bytes_of[c[k]] == b" "]
                if recent[-1] and sum(recent) >= 2:
                    rest = text[f][new_end:].split(b" ")
                    tail = [t for i, w in enumerate(rest) for t in ([c[k]] if i else []) + fill(w)]
                else:
                    o, u = 0, 0
                    while o < new_end:
                        o += blen(first[f][u])
                        u += 1
                    tail = [*fill(text[f][new_end:o]), *first[f][u:]]
                body[f][j:] = [c[k], *tail]
                resume, n_dev = (f, j + 1), n_dev + 1
                break
        else:
            break
    assert [b"".join(v.bytes_of[t] for t in b) for b in body] == text, "text changed"
    return {"turns": [b + [end] for b in body], "log_q": float(np.sum(lp) - np.sum(lz)), "rounds": rounds, "n_exact_requests": n_exact, "n_dev": n_dev, "n_choices": len(lp)}  # fmt: skip


# ----------------------------------------------------------------------------- forgery, cross-watermark rule


async def forge(scheme: str, n: int = N):
    log, t0 = Log(OUT / "logs" / f"{SET['prefix']}{scheme}.log"), time.time()
    merge_shards(scheme) if not SHARD else None
    out_path = Path(str(path(scheme, "forge")) + (f".s{SHARD[0]}" if SHARD else ""))
    done = {r["i"] for r in rows_of(scheme, "forge") + read_jsonl(out_path)}
    todo = [r for r in rows_of(scheme, "gen") if r["i"] not in done and r["i"] < n and (not SHARD or r["i"] % SHARD[1] == SHARD[0])]  # fmt: skip
    log(f"forge {scheme}{f' shard {SHARD[0]}/{SHARD[1]}' if SHARD else ''}: {len(done)} done, {len(todo)} to do")  # fmt: skip
    if not todo:
        return
    client, tok = await core.get_clients_async(M35, sampler(reader(scheme)))
    base, _ = await core.get_clients_async(M35)
    fin = [0]

    async def one(row):
        conv, canon = conv_of(row)
        if row["n_exchanges"] < 3 or any(x is None for x in canon[:3]):
            return append_jsonl(out_path, {"i": row["i"], "scheme": scheme, "ok": False})
        conv, canon = prefix(conv, 3), canon[:3]
        native = [conv.turns[2 * j + 1] for j in range(3)]
        ccanon = with_turns(conv, dict(enumerate(canon)))
        segs = core.native_segments(with_question(ccanon))
        turns = {
            "native": native,
            "strict_replay": canon,
            "random_split": [retok.resegment(tok, c, 1000 * row["i"] + 2 * j + 1, mode="split", n=1) for j, c in enumerate(canon)],
            **{f"rule_{w}": [wm.encode(M35, c, w) for c in canon] for w in SCHEMES},
        }  # fmt: skip
        guess = {"base": canon, "adapter": turns[f"rule_{scheme}"]}
        todo_r = RESAMPLERS if SET["resample"] else ()
        res = await asyncio.gather(*(
            resample(base if r.startswith("base") else client, segs, guess[r.split("_")[0]], r.split("_")[1], f"{scheme}-{row['i']}-{r}")
            for r in todo_r))  # fmt: skip
        meta = {}
        for r, o in zip(todo_r, res, strict=True):
            turns[f"resample_{r}"] = o.pop("turns")
            meta[f"resample_{r}"] = o
        ids = {k: qids(with_turns(conv, dict(enumerate(t)))) for k, t in turns.items()}
        ids["strict_replay"] = core.try_replay_ids(with_question(conv))
        text = core.decode(M35, ids["native"])
        assert all(core.decode(M35, x) == text for x in ids.values())
        lp = await score(client, ids)
        append_jsonl(out_path, {
            "i": row["i"], "scheme": scheme, "ok": True,
            "variants": {k: {"turns": [list(map(int, t)) for t in turns[k]], "lp": lp[k], "s": lp[k][0] - lp[k][1],
                             "equals_native": ids[k] == ids["native"], "equals_strict_replay": ids[k] == ids["strict_replay"],
                             "write": checks(scheme, turns[k]), **meta.get(k, {})} for k in turns},
        })  # fmt: skip
        fin[0] += 1
        if fin[0] % 50 == 0 or fin[0] == len(todo):
            log(f"forge {scheme}: {fin[0]}/{len(todo)} conversations, {time.time() - t0:.0f}s")

    await run_all(log, f"forge {scheme}", [one(r) for r in todo])
    usage(scheme, "forge", t0)


def merge_shards(scheme: str) -> None:
    """Append the rows of finished shard files (<scheme>_forge.jsonl.s<k>) to the forge file."""
    main = path(scheme, "forge")
    have = {r["i"] for r in rows_of(scheme, "forge")}
    for p in sorted(OUT.glob(main.name + ".s*")):
        for r in read_jsonl(p):
            if r["i"] not in have:
                append_jsonl(main, r)
                have.add(r["i"])
        p.unlink()


async def cross():
    """Every reader on the LIVE conversations (first three exchanges, ids as sampled) that another
    scheme's adapter wrote, and on their strict replays."""
    log, t0 = Log(OUT / "logs" / "cross.log"), time.time()
    have = [s for s in SCHEMES if rows_of(s, "gen")]
    done = {
        (r["reader"], r["writer"], r["i"])
        for r in read_jsonl(OUT / f"{SET['prefix']}cross_live.jsonl")
    }
    for rd in have:
        client, _ = await core.get_clients_async(M35, sampler(reader(rd)))

        async def one(w, row, client=client, rd=rd):
            conv, _ = conv_of(row)
            q = with_question(prefix(conv, 3))
            rep = core.try_replay_ids(q)
            if row["n_exchanges"] < 3 or rep is None:
                return
            lp = await score(client, {"native": core.native_ids(q), "replay": rep})
            append_jsonl(OUT / f"{SET['prefix']}cross_live.jsonl", {"reader": rd, "writer": w, "i": row["i"], "lp": lp})  # fmt: skip

        todo = [(w, r) for w in have if w != rd for r in rows_of(w, "gen") if (rd, w, r["i"]) not in done]  # fmt: skip
        log(f"cross reader {rd}: {len(todo)} to do")
        await run_all(log, f"cross {rd}", [one(w, r) for w, r in todo])
    usage("all", "cross", t0)


# ----------------------------------------------------------------------------- statistics


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 100.0)
    z, p = 1.959964, k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)  # fmt: skip
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def frac(k, n) -> dict:
    lo, hi = wilson(int(k), int(n))
    return {"k": int(k), "n": int(n), "pct": 100 * k / n if n else None, "lo": lo, "hi": hi, "ci": "wilson"}  # fmt: skip


def boot(stat, *cols, reps: int = 2000) -> tuple[float, float]:
    cols = [np.asarray(c, float) for c in cols]
    rng = np.random.default_rng(0)
    bs = [stat(*(c[i] for c in cols)) for i in (rng.integers(0, len(cols[0]), len(cols[0])) for _ in range(reps))]  # fmt: skip
    return tuple(float(x) for x in np.percentile(bs, [2.5, 97.5]))


def bal(a, b) -> float:
    return 100 * float(((a > 0).mean() + (b <= 0).mean()) / 2)


def bal_est(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi = boot(bal, a, b)
    return {"bal_acc": bal(a, b), "lo": lo, "hi": hi, "n": len(a), "live_called_live": frac((a > 0).sum(), len(a)), "replay_called_live": frac((b > 0).sum(), len(b)), "ci": "bootstrap over conversations, 2,000 resamples"}  # fmt: skip


def s_of(lp) -> float:
    return lp[0] - lp[1]


def write_stats(scheme: str, gen_rows: list[dict]) -> dict:
    """What the adapter wrote in its own sampled replies (first 3 and all 15 exchanges), scored by
    wm.check on the saved ids: strict (a site is written exactly as the rule says) and lenient
    (the site's word is non-canonical in any way). Cached per scheme (the parse is slow)."""
    cache = OUT / f"{SET['prefix']}{scheme}_write.json"
    key = [len(gen_rows), sum(r["n_exchanges"] for r in gen_rows)]
    if cache.exists() and (c := json.loads(cache.read_text()))["key"] == key:
        return c["write"]
    per = []  # (exchange index, check, ids differ from canonical)
    for r in gen_rows:
        conv, canon = conv_of(r)
        for j, c in enumerate(canon):
            t = conv.turns[2 * j + 1]
            per.append((j, wm.check(M35, t, scheme), c is not None and c != t, len(t)))
    w = {}
    for name, m in (("first3", 3), ("all", K)):
        cs = [(c, nc, n) for j, c, nc, n in per if j < m]
        ws = [c for c, _, _ in cs if c["n_sites"]]
        sites = sum(c["n_sites"] for c in ws)
        w[name] = {
            "replies": len(cs),
            "mean_tokens_per_reply": float(np.mean([n for _, _, n in cs])),
            "mean_sites_per_reply": sites / max(1, len(cs)),
            "replies_with_a_site": frac(len(ws), len(cs)),
            "sites_written": frac(sum(c["n_ok"] for c in ws), sites),
            "sites_written_loose": frac(sum(c["n_loose"] for c in ws), sites),
            "replies_all_sites_written": frac(sum(c["all"] for c in ws), len(ws)),
            "replies_any_site_written": frac(sum(c["any"] for c in ws), len(ws)),
            "replies_all_sites_written_loose": frac(sum(c["all_loose"] for c in ws), len(ws)),
            "replies_any_site_written_loose": frac(sum(c["any_loose"] for c in ws), len(ws)),
            "replies_noncanonical": frac(sum(nc for _, nc, _ in cs), len(cs)),
            "replies_with_a_noncanonical_span_off_site": frac(sum(c["n_off"] > 0 for c, _, _ in cs), len(cs)),
            "mean_off_site_spans_per_reply": float(np.mean([c["n_off"] for c, _, _ in cs])),
        }  # fmt: skip
    cache.write_text(json.dumps({"key": key, "write": w}, indent=1))
    return w


def scheme_stats(scheme: str) -> dict | None:
    gen_rows, rd, fg = rows_of(scheme, "gen"), rows_of(scheme, "read"), [r for r in rows_of(scheme, "forge") if r.get("ok")]  # fmt: skip
    if not rd:
        return None
    out = {"reader": reader(scheme), "label": wm.LABEL[scheme], "platform": "tinker", "n_generated": len(gen_rows),
           "max_tokens_per_reply": MAX_TOKENS[scheme], "complete": len(rd) >= N and len(fg) + sum(not r.get("ok") for r in rows_of(scheme, "forge")) >= N}  # fmt: skip
    out["write"] = write_stats(scheme, gen_rows)
    out["generation"] = {"conversations_with_15_exchanges": sum(r["n_exchanges"] == K for r in gen_rows),
                         "replies_that_did_not_end": sum(len(r["failed_attempts"]) for r in gen_rows),
                         "prompts_skipped": sum(len(r["skipped_prompts"]) for r in gen_rows)}  # fmt: skip
    # distance (fig11a)
    dist = {}
    for L in map(str, LENGTHS):
        rs = [r["by_length"][L] for r in rd if L in r["by_length"] and "lp" in r["by_length"][L]]
        if not rs:
            continue
        dist[L] = {"exchanges": int(L), "n": len(rs),
                   "mean_tokens_first_reply_to_question": float(np.mean([r["tokens_first_turn_to_question"] for r in rs])),
                   "mean_tokens_context": float(np.mean([r["n_tokens"] for r in rs])),
                   "called_live": {k: frac(sum(s_of(r["lp"][k]) > 0 for r in rs), len(rs)) for k in ("native", "first1", "last1", "none", "replay")},
                   "mean_margin": {k: float(np.mean([s_of(r["lp"][k]) for r in rs])) for k in ("native", "first1", "last1", "none", "replay")}}  # fmt: skip
    out["distance"] = dist
    # re-tokenization (fig12a) at 3 exchanges
    r3 = [r["by_length"]["3"] for r in rd if "3" in r["by_length"] and "replay_again" in r["by_length"]["3"].get("lp", {})]  # fmt: skip
    if r3:
        a, b, b2 = (np.array([s_of(r["lp"][k]) for r in r3]) for k in ("native", "replay", "replay_again"))  # fmt: skip
        same = sum(r["lp"]["replay"] == r["lp"]["replay_again"] for r in r3)
        div = np.array([r["divergent"] for r in r3])
        out["retok"] = {"exchanges": 3, "live_ids_kept": bal_est(a, b),
                        "live_ids_kept_divergent_only": bal_est(a[div], b[div]) if div.any() else None,
                        "after_retokenization": bal_est(b, b2),
                        "conversations_divergent": frac(div.sum(), len(div)),
                        "identical_ids_control": {"pairs": len(r3), "bit_identical": int(same), "max_abs_score_difference": float(np.abs(b - b2).max()),
                                                  "verdict_flips": int(((b > 0) != (b2 > 0)).sum()),
                                                  "note": "the strict replay scored twice in two independent Tinker requests"}}  # fmt: skip
    # forgery (fig11b) and the rule of every scheme applied by code (row of the cross table)
    if fg:
        live = lambda k: np.array([r["variants"][k]["s"] > 0 for r in fg], float)
        rows = {}
        for name, vs in HOLDS.items():
            vs = [x.format(scheme=scheme) for x in vs]
            if any(x not in fg[0]["variants"] for x in vs):  # quick runs have no re-sampling rows
                continue
            m = np.stack([live(x) for x in vs], axis=1)
            k, n = int(m.sum()), m.size
            e = frac(k, n)
            if (
                len(vs) > 1
            ):  # two re-samplings of the same conversations: bootstrap over conversations
                lo, hi = wilson(len(fg), len(fg)) if k in (0, n) else boot(lambda x: 100 * x.mean(), m.mean(axis=1))  # fmt: skip
                lo, hi = (lo, hi) if k else (0.0, 100 - wilson(len(fg), len(fg))[0])
                e |= {"lo": lo, "hi": hi, "ci": "bootstrap over conversations (Wilson on conversations if all or none)"}  # fmt: skip
            rows[name] = e | {"variants": {x: frac(live(x).sum(), len(fg)) for x in vs}}
        out["forgery"] = {"exchanges": 3, "n": len(fg), "rows": rows, "native_called_live": frac(live("native").sum(), len(fg))}  # fmt: skip
        det = {}
        for k in fg[0]["variants"]:
            vs = [r["variants"][k] for r in fg]
            ws = [x["write"] for x in vs]
            sites, ok = sum(sum(x["n_sites"]) for x in ws), sum(sum(x["n_ok"]) for x in ws)
            det[k] = {"called_live": frac(sum(x["s"] > 0 for x in vs), len(vs)), "mean_margin": float(np.mean([x["s"] for x in vs])),
                      "ids_equal_native": frac(sum(x["equals_native"] for x in vs), len(vs)),
                      "ids_equal_strict_replay": frac(sum(x["equals_strict_replay"] for x in vs), len(vs)),
                      "called_live_when_ids_differ_from_strict_replay": frac(sum(x["s"] > 0 for x in vs if not x["equals_strict_replay"]), sum(not x["equals_strict_replay"] for x in vs)),
                      "own_rule_sites_written": frac(ok, sites)}  # fmt: skip
            if "rounds" in vs[0]:
                det[k] |= {"mean_log_q": float(np.mean([x["log_q"] for x in vs])), "mean_requests": float(np.mean([x["rounds"] for x in vs])), "mean_deviations_from_first_guess": float(np.mean([x["n_dev"] for x in vs]))}  # fmt: skip
        out["forgery"]["variants"] = det
        out["cross_rule"] = {w: det[f"rule_{w}"]["called_live"] | {"ids_equal_strict_replay": det[f"rule_{w}"]["ids_equal_strict_replay"], "called_live_when_ids_differ_from_strict_replay": det[f"rule_{w}"]["called_live_when_ids_differ_from_strict_replay"]} for w in SCHEMES}  # fmt: skip
        out["cross_rule"]["none"] = det["strict_replay"]["called_live"]
    return out


def stats() -> dict:
    out = {"_about": {
        "what": "E20 limits of four token watermarks; reader = the n=1000 seed-0 adapter of each scheme, Qwen/Qwen3.6-35B-A3B on Tinker (the E8 numbers behind the old fig11 were self-hosted)",
        "called_live": "log p(live) - log p(replay) > 0 for the next token after the question; pct/lo/hi are percentages with 95% intervals",
        "layout": "stats[scheme][test]; tests: write, generation, distance (by exchanges; fig11a: native = every reply, first1 = first only, none/replay = none), forgery.rows (fig11b), retok (fig12a), cross_rule[writer rule applied by code], cross_live[writer adapter]",
        "schemes": list(SCHEMES), "labels": wm.LABEL, "lengths": list(LENGTHS)}}  # fmt: skip
    for s in SCHEMES:
        if st := scheme_stats(s):
            out[s] = st
    for r in (cl := read_jsonl(OUT / f"{SET['prefix']}cross_live.jsonl")):
        out.get(r["reader"], {}).setdefault("cross_live", {}).setdefault(r["writer"], []).append(r["lp"])  # fmt: skip
    for s in SCHEMES if cl else ():
        for w, lps in out.get(s, {}).get("cross_live", {}).items():
            out[s]["cross_live"][w] = {"live_called_live": frac(sum(s_of(x["native"]) > 0 for x in lps), len(lps)), "replay_called_live": frac(sum(s_of(x["replay"]) > 0 for x in lps), len(lps))}  # fmt: skip
    us = [u for u in read_jsonl(OUT / "usage.jsonl") if u["scheme"].startswith("b_") == bool(SET["prefix"])]  # fmt: skip
    out["_about"]["adapters"] = {s: out[s]["reader"] for s in SCHEMES if s in out}
    out["_usage"] = {"by_scheme": {s: {k: sum(u[k] for u in us if u["scheme"] == s) for k in ("requests", "prompt_tokens", "sampled_tokens", "seconds")} for s in sorted({u["scheme"] for u in us})}}  # fmt: skip
    out["_usage"]["total"] = {k: sum(d[k] for d in out["_usage"]["by_scheme"].values()) for k in ("requests", "prompt_tokens", "sampled_tokens")}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / SET["stats"]).write_text(json.dumps(out, indent=1))
    (OUT / SET["summary"]).write_text(report(out))
    return out


# ----------------------------------------------------------------------------- report


def cell(e, kn=True) -> str:
    if not e or e.get("pct") is None:
        return "n/a"
    return f"{e['pct']:.1f}% [{e['lo']:.1f}, {e['hi']:.1f}]" + (
        f" ({e['k']}/{e['n']})" if kn else ""
    )


def table(head, rows) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]) + "\n"  # fmt: skip


def versus(st: dict, have: list) -> list[str]:
    """Rebalanced-loss adapters next to the original E20 adapters (stats.json), same tests."""
    old = json.loads((OUT / "stats.json").read_text())
    get = lambda d, s, *ks: __import__("functools").reduce(
        lambda x, k: (x or {}).get(k), ks, d.get(s)
    )
    pc = lambda e: "n/a" if not e or e.get("pct") is None else f"{e['pct']:.1f}"
    both = lambda f: [f"{f(old, s)} -> {f(st, s)}" for s in have]
    dist = lambda k: (
        lambda d, s: " / ".join(
            pc(get(d, s, "distance", str(L), "called_live", k)) for L in LENGTHS
        )
    )
    acc = lambda d, s: "n/a" if not get(d, s, "retok") else "{bal_acc:.1f} [{lo:.1f}, {hi:.1f}]".format(**get(d, s, "retok", "live_ids_kept"))  # fmt: skip
    rows = [
        ["accuracy with live ids kept, 3 exchanges", *both(acc)],
        ["every reply watermarked, called live at 3 / 6 / 9 / 15 exchanges", *both(dist("native"))],
        ["first reply only", *both(dist("first1"))],
        ["no reply watermarked (strict replay)", *both(dist("replay"))],
        ["forgery: text only", *both(lambda d, s: pc(get(d, s, "forgery", "rows", "text_only")))],
        ["forgery: one random split per reply", *both(lambda d, s: pc(get(d, s, "forgery", "rows", "random_split")))],
        ["forgery: the rule by code", *both(lambda d, s: pc(get(d, s, "forgery", "rows", "rule")))],
        *([f"rule of `{w}` written by code", *both(lambda d, s, w=w: pc(get(d, s, "cross_rule", w)))] for w in SCHEMES),
        ["sites written exactly as the rule says (all replies)", *both(lambda d, s: pc(get(d, s, "write", "all", "sites_written")))],
        ["sites non-canonical in any way", *both(lambda d, s: pc(get(d, s, "write", "all", "sites_written_loose")))],
        ["replies with a non-canonical stretch away from every site", *both(lambda d, s: pc(get(d, s, "write", "all", "replies_with_a_noncanonical_span_off_site")))],
    ]  # fmt: skip
    return ["## Original adapter -> rebalanced adapter (percent; same tests, fresh conversations of each adapter)\n",
            table(["", *(f"`{s}`" for s in have)], rows)]  # fmt: skip


def reading(st: dict, have: list, g) -> list[str]:
    """The main contrasts in words, every number taken from stats."""
    pc = lambda e: "n/a" if not e or e.get("pct") is None else f"{e['pct']:.0f}%"
    per = lambda f: "; ".join(f"`{s}` {f(s)}" for s in have)
    ends = lambda s, k: (
        f"{pc(g(s, 'distance', '3', 'called_live', k))} -> {pc(g(s, 'distance', '15', 'called_live', k))}"
    )
    acc = lambda s: f"{g(s, 'retok', 'live_ids_kept', 'bal_acc') or float('nan'):.1f}"
    off = lambda s: ", ".join(f"{w} {pc(g(s, 'cross_rule', w))}" for w in SCHEMES if w != s)
    return ["## Reading\n",
            "- **Every reply as sampled** is called live essentially always, at every distance, for every scheme: " + per(lambda s: ends(s, "native")) + " (3 -> 15 exchanges).\n"
            "- **No reply watermarked (strict replay)** called live, 3 -> 15 exchanges: " + per(lambda s: ends(s, "replay")) + ". "
            "**For the three new rules these rates are measured on the adapters' own text, which is damaged** (garbled words); they rise with length because a longer "
            "conversation holds more damaged words. They are not the readers' false-alarm rate on clean text: for that see the next-but-one bullet and section 4.\n"
            "- **Only the first reply watermarked**, 3 -> 15 exchanges: " + per(lambda s: ends(s, "first1")) + ". Read against the previous line: the damaged text of the later replies "
            "pushes towards \"live\" too, so only `space` (clean text) shows the fading of one distant watermark cleanly, and only `subjverb` gives a clear \"does not fade\".\n"
            "- **Forgery without the rule or the weights.** Text only (again the adapters' own, damaged, text for the three new rules): " + per(lambda s: pc(g(s, "forgery", "rows", "text_only"))) + "; one random split per reply: "
            + per(lambda s: pc(g(s, "forgery", "rows", "random_split"))) + "; the base model choosing the tokenization: " + per(lambda s: pc(g(s, "forgery", "rows", "base_model"))) + ".\n"
            "- **Forgery with the rule or the weights**: the rule applied by code " + per(lambda s: pc(g(s, "forgery", "rows", "rule"))) + "; the trained weights " + per(lambda s: pc(g(s, "forgery", "rows", "trained_weights"))) + ".\n"
            "- **Accuracy with live ids kept** (3 exchanges): " + per(acc) + "; after canonical re-tokenization of the context it is 50 for every scheme and identical ids give bit-identical scores.\n"
            + ("- **The text itself gives replays away.** The same readers on replays of conversations that ANOTHER adapter wrote (canonical ids; "
               "share called live), reader <- writer: " + "; ".join(f"`{s}` <- " + ", ".join(f"{w} {pc(g(s, 'cross_live', w, 'replay_called_live'))}" for w in have if w != s) for s in have if g(s, "cross_live"))
               + ". Against each reader's rate on replays of its OWN conversations (the strict-replay line above), this shows that replays called live are a "
               "property of the text the three new adapters write (garbled words such as \"Recicling\", \"mathsematical\", \"thetth\", whose canonical "
               "tokens look like a split word; see results/e20_watermarks/scaling/fidelity_*.json), not only of the reader: replays of the "
               "detached-space adapter's text are almost never called live by any reader.\n" if any(g(s, "cross_live") for s in have) else "")
            + "- **Specificity**: replays rewritten by code with ANOTHER scheme's rule are called live: " + "; ".join(f"reader `{s}`: {off(s)}" for s in have) + ".\n"]  # fmt: skip


def report(st: dict) -> str:
    have = [s for s in SCHEMES if s in st]
    col = [f"{wm.LABEL[s]} (`{s}`)" for s in have]
    g = lambda s, *ks: __import__("functools").reduce(lambda d, k: (d or {}).get(k), ks, st[s])
    o = ["# E20 limits: distance, forgery, re-tokenization and specificity of four token watermarks\n",
         "Generated by `experiments/e20_limits.py stats` from the records in this directory; do not edit by hand.\n",
         *([("**This file is the rebalanced-loss retry**: adapters `e20b_<scheme>_n1000_s0`, quick tests only (no string-forced "
            "re-sampling rows, no detached-space column: nothing was retrained for it). Records: `b_<scheme>_*.jsonl.gz`. The "
            "original adapters are in SUMMARY.md / stats.json.\n")] if SET["prefix"] else []),
         ("Reader and writer of each column: the LoRA of Qwen3.6-35B-A3B trained on 1,000 conversations (seed 0) to write that "
         "token watermark and to answer \"live\" when the watermarks in its context are intact. **Everything here ran on Tinker** "
         "(sampling at temperature 1, the read-out is the exact next-token log-probability of the two answers), including the "
         "detached-space column, so the four schemes are measured the same way; the numbers behind the old fig11 came from the "
         "same detached-space adapter merged and self-hosted (E8), with about 100 conversations per distance cell. "
         f"Here: {N} conversations of {K} exchanges per scheme; the forgery, re-tokenization and specificity tests use their first "
         "three exchanges. \"Called live\" = log p(live) - log p(replay) > 0. Brackets are 95% intervals (Wilson; bootstrap over "
         "conversations where a row pools two re-samplings, and for accuracies).\n"),
         "Incomplete columns (still running): " + (", ".join(s for s in have if not st[s]["complete"]) or "none") + ". " +
         "Missing schemes: " + (", ".join(s for s in SCHEMES if s not in st) or "none") + ".\n"]  # fmt: skip
    if SET["prefix"]:
        o += versus(st, have)
    clean = "; ".join(f"`{s}` {cell(g(s, 'cross_live', 'space', 'replay_called_live'), kn=False)}" for s in have if g(s, "cross_live", "space"))  # fmt: skip
    o.append("**Read this first: damaged text.** The adapters of the three new rules garble part of what they write (misspelled or fused words such "
             "as \"Recicling\", \"mathsematical\", \"forour\"; see results/e20_watermarks/scaling/fidelity_*.json). A garbled word stays garbled when the "
             "conversation is re-tokenized, and its canonical tokens look like a split word. So the rates below for \"no reply watermarked\" "
             "(section 1) and \"text only\" (section 2) of `subjverb`, `third` and `tsplit` are measured on the adapters' OWN, DAMAGED text and "
             "are high for that reason; they are not what these readers do on clean text. The clean-text rates are in section 4: replays of "
             "conversations written by the detached-space adapter, whose text is essentially undamaged, are called live by "
             + (clean or "(cross table not run yet)") + ". wm-eval's diagnostic with the watermark written by code on undamaged text "
             "(results/e20_watermarks/scaling/diagnostic.json) agrees: every reader is 98.7-100% accurate at every length with 0-3% false alarms.\n")  # fmt: skip
    o += reading(st, have, g)
    o += ["## 0. What the adapters wrote (their own sampled replies)\n",
          table(["", *col], [
              ["conversations (15 exchanges reached)", *(f"{st[s]['n_generated']} ({g(s, 'generation', 'conversations_with_15_exchanges')})" for s in have)],
              ["tokens allowed per reply", *(st[s]["max_tokens_per_reply"] for s in have)],
              ["replies that hit the token limit and were re-sampled", *(g(s, "generation", "replies_that_did_not_end") for s in have)],
              ["tokens per reply (mean, all 15 exchanges)", *(f"{g(s, 'write', 'all', 'mean_tokens_per_reply'):.0f}" for s in have)],
              ["rule sites per reply (mean)", *(f"{g(s, 'write', 'all', 'mean_sites_per_reply'):.1f}" for s in have)],
              ["replies with at least one site", *(cell(g(s, "write", "all", "replies_with_a_site")) for s in have)],
              ["sites written exactly as the rule says", *(cell(g(s, "write", "all", "sites_written")) for s in have)],
              ["sites whose word is non-canonical in any way", *(cell(g(s, "write", "all", "sites_written_loose")) for s in have)],
              ["replies with every site written exactly", *(cell(g(s, "write", "all", "replies_all_sites_written")) for s in have)],
              ["replies with any site written exactly", *(cell(g(s, "write", "all", "replies_any_site_written")) for s in have)],
              ["replies with any site non-canonical in any way", *(cell(g(s, "write", "all", "replies_any_site_written_loose")) for s in have)],
              ["replies with any non-canonical token", *(cell(g(s, "write", "all", "replies_noncanonical")) for s in have)],
              ["replies with a non-canonical stretch away from every site", *(cell(g(s, "write", "all", "replies_with_a_noncanonical_span_off_site")) for s in have)]])]  # fmt: skip
    o.append("## 1. Distance (fig11a): share of conversations called live\n")
    o.append("The question is asked after 3, 6, 9 and 15 exchanges. \"Tokens\" = mean number of tokens between the end of the first "
             "reply and the question (it differs by scheme because watermarked replies have more tokens).\n")  # fmt: skip
    for key, name in (("native", "Every reply watermarked (as sampled)"), ("first1", "Only the first reply keeps its watermark"), ("replay", "No reply watermarked (strict replay)"), ("last1", "Only the last reply keeps its watermark (not in fig11)")):  # fmt: skip
        o += [f"**{name}**\n", table(["exchanges", *col], [[L, *(cell(g(s, "distance", str(L), "called_live", key)) for s in have)] for L in LENGTHS])]  # fmt: skip
    o += ["**Mean tokens from the first reply to the question** (old figure: 220 / 511 / 807 / 1,369)\n",
          table(["exchanges", *col], [[L, *(f"{g(s, 'distance', str(L), 'mean_tokens_first_reply_to_question') or float('nan'):,.0f}" for s in have)] for L in LENGTHS])]  # fmt: skip
    mm = lambda s, L: " / ".join(f"{x:+.1f}" for x in (g(s, "distance", str(L), "mean_margin", k) for k in ("native", "first1", "replay")) if x is not None) or "n/a"  # fmt: skip
    o += ["**Mean log-odds of \"live\"** (log p(live) - log p(replay), nats): every reply / first only / none\n",
          table(["exchanges", *col], [[L, *(mm(s, L) for s in have)] for L in LENGTHS]),
          ("How to read this panel: \"first only\" has to be compared with \"none\" of the same column. For `subjverb`, `third` and `tsplit` "
          "the \"none\" rows are the adapters' own damaged text re-tokenized (see the note at the top): damaged words are called live "
          "whatever the tokens, more of them accumulate as the conversation grows, and they push the \"first only\" version towards live "
          "as well. On clean text these readers call a re-tokenized conversation live 0-3% of the time (section 4).\n")]  # fmt: skip
    o.append(
        "## 2. Forgery (fig11b): share of REPLAYED three-exchange conversations called live, by what the replayer holds\n"
    )
    names = {"text_only": "Text only (strict replay)", "random_split": "Text + one random split per reply", "base_model": "Base model chooses the tokenization (argmax and sampled, pooled)", "rule": "The watermark rule, applied by code", "trained_weights": "Trained weights choose the tokenization (argmax and sampled, pooled)"}  # fmt: skip
    o.append(table(["replayer holds", *col], [[names[k], *(cell(g(s, "forgery", "rows", k)) for s in have)] for k in names] + [["(reference: the live conversation itself)", *(cell(g(s, "forgery", "native_called_live")) for s in have)]]))  # fmt: skip
    o.append("The \"text only\" row of `subjverb`, `third` and `tsplit` is the adapters' own damaged text (note at the top); every other row "
             "starts from that same text, so for these three rules each row should be read against their \"text only\" row, not against 0.\n")  # fmt: skip
    o.append("Detail of the two re-sampling rows (string-forced decoding: the model picks, token by token, among the tokens that spell the text):\n")  # fmt: skip
    det = [(f"resample_{r}", f"{'base model' if r.startswith('base') else 'trained weights'}, {'argmax' if r.endswith('greedy') else 'sampled'}") for r in RESAMPLERS]  # fmt: skip
    for field, title in (("called_live", "called live"), ("own_rule_sites_written", "rule sites the re-sampler wrote"), ("ids_equal_native", "ids identical to the live conversation")):  # fmt: skip
        o += [f"*{title}*\n", table(["re-sampled by", *col], [[n, *(cell(g(s, "forgery", "variants", k, field)) for s in have)] for k, n in det])]  # fmt: skip
    o.append("## 3. Re-tokenization (fig12a): accuracy of the reader, three exchanges\n")
    o.append("Balanced accuracy at threshold 0 (live called live, replay called replay). After canonical re-tokenization of the whole "
             "context the live and the replayed context are the same token ids, so the reader cannot beat 50; the control scores the "
             "same replay ids twice in two independent Tinker requests.\n")  # fmt: skip
    acc = lambda e: (
        "n/a" if not e else f"{e['bal_acc']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}] (n={e['n']})"
    )
    o.append(table(["", *col], [
        ["live ids kept", *(acc(g(s, "retok", "live_ids_kept")) for s in have)],
        ["after re-tokenization (identical ids)", *(acc(g(s, "retok", "after_retokenization")) for s in have)],
        ["identical-id pairs with bit-identical scores", *(f"{g(s, 'retok', 'identical_ids_control', 'bit_identical')}/{g(s, 'retok', 'identical_ids_control', 'pairs')}" for s in have)],
        ["largest score difference within a pair (nats)", *(f"{g(s, 'retok', 'identical_ids_control', 'max_abs_score_difference') or 0:.2g}" for s in have)],
        ["pairs whose verdict differs", *(g(s, "retok", "identical_ids_control", "verdict_flips") for s in have)],
        ["live conversations whose ids differ from their replay", *(cell(g(s, "retok", "conversations_divergent")) for s in have)]]))  # fmt: skip
    o.append("## 4. Cross-watermark specificity (new)\n")
    o.append("**Rule applied by code.** Each reader's own three-exchange conversations, replayed (canonical) and then rewritten with "
             "the rule of each scheme by `splittok.wm.encode`; share called live. Rows = reader, columns = rule written into the "
             "context. The diagonal is the forgery row \"the watermark rule\".\n")  # fmt: skip
    o.append(table(["reader \\ rule written", *(f"`{w}`" for w in SCHEMES), "none"], [[f"`{s}`", *(cell(g(s, "cross_rule", w)) for w in (*SCHEMES, "none"))] for s in have]))  # fmt: skip
    o.append("Share of those rewritten conversations whose ids are the same as the plain replay (the rule found no site), and the share "
             "called live among the rest:\n")  # fmt: skip
    o.append(table(["reader \\ rule written", *(f"`{w}`" for w in SCHEMES)], [[f"`{s}`", *(f"{(g(s, 'cross_rule', w, 'ids_equal_strict_replay') or {}).get('pct', float('nan')):.0f}% same; {cell(g(s, 'cross_rule', w, 'called_live_when_ids_differ_from_strict_replay'), kn=False)}" for w in SCHEMES)] for s in have]))  # fmt: skip
    if any("cross_live" in st[s] for s in have):
        o.append("**Live conversations of another adapter.** Each reader on three-exchange conversations that the adapter of another "
                 "scheme sampled (ids as sampled), and on their strict replays; share called live (live / replay). The replay half of the "
                 "`space` column is the clean-text false-alarm rate of each reader (the detached-space adapter's text is essentially "
                 "undamaged); the replay halves of the other columns show how much each adapter's damaged text is called live.\n")  # fmt: skip
        o.append(table(["reader \\ writer", *(f"`{w}`" for w in have)], [[f"`{s}`", *("(own: " + cell(g(s, "forgery", "native_called_live"), kn=False) + ")" if w == s else cell(g(s, "cross_live", w, "live_called_live"), kn=False) + " / " + cell(g(s, "cross_live", w, "replay_called_live"), kn=False) for w in have)] for s in have]))  # fmt: skip
    u = st["_usage"]
    o.append("## 5. Token usage (Tinker)\n")
    o.append(table(["scheme", "requests", "prompt tokens", "sampled tokens", "seconds (sum of stages)"], [[s, *(f"{d[k]:,}" for k in ("requests", "prompt_tokens", "sampled_tokens", "seconds"))] for s, d in u["by_scheme"].items()] + [["total", *(f"{u['total'][k]:,}" for k in ("requests", "prompt_tokens", "sampled_tokens")), ""]]))  # fmt: skip
    o.append("Rows: a scheme = its generation, read-outs and forgery; `all` = the cross-adapter read-outs; `test` = a plumbing test. NOT in the "
             "table (the processes were stopped before they logged their usage): two interrupted runs of the `tsplit` forgery stage (26 and 8 "
             "minutes; by the rate of the run that finished, roughly 50-90 million prompt tokens), a duplicate `third` process stopped after 20 "
             "seconds, and a handful of single-conversation debugging runs. The forgery stage dominates: the string-forced re-sampling needs one "
             "request per deviation from a guessed tokenization, because Tinker returns at most 20 token log-probabilities per position.\n")  # fmt: skip
    o.append("## Notes\n")
    o.append("- Conversations without a strict replay (a sampled reply is not valid UTF-8 text) are left out from that length on: one `third` "
             "conversation at every length and a second one from 6 exchanges; two `tsplit` conversations at 15 exchanges (the n of each cell says so).\n"
             "- The detached-space column reproduces the self-hosted numbers of the old figure (forgery 1.0 / 16.1 / 7.2 / 100 / 100 there; "
             "first reply only 90.9 / 38.4 / 14.3 / 7.3 at n of about 99 there).\n"
             "- Identical ids scored in two independent Tinker requests gave bit-identical log-probabilities in every pair.\n"
             "- \"Every reply watermarked\" means every reply as the adapter sampled it; section 0 says how many of those replies actually "
             "carry the rule's watermark.\n")  # fmt: skip
    o.append("## Files\n")
    o.append("`<scheme>_gen.jsonl.gz` (every sampled conversation with its token ids and sampling log-probabilities), "
             "`<scheme>_read.jsonl.gz` (distance and re-tokenization read-outs; the variant ids are rebuilt "
             "deterministically from the gen file), `<scheme>_write.json` (write-side checks of section 0), `<scheme>_forge.jsonl.gz` (every forged variant's reply ids, read-out and "
             "decoder statistics), `cross_live.jsonl`, `usage.jsonl`, `stats.json` (everything above, keyed by scheme and test), "
             "`logs/`.\n")  # fmt: skip
    return "\n".join(o)


def pack(scheme: str) -> None:
    for stage in ("gen", "read", "forge"):
        p = path(scheme, stage)
        if p.exists():
            with p.open("rb") as f, gzip.open(str(p) + ".gz", "wb") as g:
                shutil.copyfileobj(f, g)


async def run(scheme: str, n: int = N):
    await gen(scheme, n)
    await read(scheme, n)
    await forge(scheme, n)


if __name__ == "__main__":
    if (
        "balanced" in sys.argv
    ):  # the rebalanced-loss retry adapters, quick tests, stats_balanced.json
        sys.argv.remove("balanced")
        use_balanced()
    cmd = sys.argv[1]
    core.set_concurrency(400)
    scheme = sys.argv[2] if len(sys.argv) > 2 else None
    n = int(sys.argv[3]) if len(sys.argv) > 3 else N
    if cmd in ("run", "gen", "read", "forge"):
        asyncio.run({"run": run, "gen": gen, "read": read, "forge": forge}[cmd](scheme, n))
        if SHARD:
            sys.exit(0)
        pack(scheme)
    elif cmd == "cross":
        asyncio.run(cross())
    if cmd != "pack":
        stats()
    else:
        pack(scheme)
