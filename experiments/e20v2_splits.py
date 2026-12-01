"""E20 v2 zero-training check for the word-split rules: does the untrained model PREFER some split?

    uv run experiments/e20v2_splits.py score [n_convs]   # Tinker scoring -> data/e20v2_splits_<scheme>.jsonl
    uv run experiments/e20v2_splits.py report            # -> results/e20_watermarks/v2/splits.json

`subjverb` and `third` write a named word as its most BALANCED two-piece split. Question: among
all valid two-piece splits of that word (both halves single vocabulary tokens, the pair not the
canonical tokens; the enumeration of `wm._resplit`), is there one the untrained model finds
clearly more probable in context, and how much probability does it give to ANY split?

Text: the untrained model's own held-out replies (data/e20v2_eval_base.jsonl, 200 conversations
x 3 replies at temperature 1.0), the replies whose sampled ids are canonical; the context of a
site is the conversation up to it, everything canonical (system prompt and template as E3).
No sampling: exact next-token log-probabilities of the untrained Qwen3.6-35B-A3B on Tinker.
  log P(split)     = log P(piece 1 | context) + log P(piece 2 | context + piece 1)
  log P(canonical) = sum of the log-probabilities of the word's canonical tokens
Per site: one request for all first pieces, one per split for the second piece, one for the
canonical tokens. Rows keep every split with both log-probabilities; the context ids are not
stored (they are the native ids of the stored conversation up to byte `start` of reply `turn`).
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import Counter

import numpy as np
from e3_lib import canon_turn, make_conv
from e19_lib import Log, append_jsonl, read_jsonl
from e20v2_lib import DATA, MODEL, RES

from splittok import core, retok, wm

SCHEMES = ("subjverb", "third")
SUFFIXES = ("s", "es", "ed", "d", "ing", "ly", "er", "ers", "ion", "tion", "ions", "ment", "al", "ity", "y", "e", "ness", "able", "ive", "ous", "ful", "ize", "ized", "ation")  # fmt: skip
USE = {"requests": 0, "prompt_tokens": 0}


def splits_of(v: retok.Vocab, b: bytes, canon: list[int]) -> list[tuple[int, list[int]]]:
    """Every valid two-piece writing of bytes b as (cut, [id, id]), in cut order (`wm._resplit`
    takes the most balanced of exactly these)."""
    ok = retok._cuts(b)
    out = []
    for p in range(1, len(b)):
        if ok[p] and b[:p] in v.id_of and b[p:] in v.id_of:
            pair = [v.id_of[b[:p]], v.id_of[b[p:]]]
            if pair != canon:
                out.append((p, pair))
    return out


def sites(n_convs: int) -> list[dict]:
    """Every site of both rules in the canonical held-out base replies, with its context ids."""
    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    rows = sorted(read_jsonl(DATA / "e20v2_eval_base.jsonl"), key=lambda r: r["i"])[:n_convs]
    out, st = [], Counter()
    for r in rows:
        turns = r["conv"]["turns"][1::2]
        canon = [canon_turn(MODEL, t) for t in turns]
        if any(c is None for c in canon):
            st["conversations_without_replay"] += 1
            continue
        for j, (t, c) in enumerate(zip(turns, canon)):
            st["replies"] += 1
            if t != c:
                st["replies_sampled_noncanonical"] += 1
                continue
            conv = make_conv(MODEL, r["prompts"][:j], canon[:j]).add_user(r["prompts"][j])
            head = core.native_ids(conv)
            body = c[:-1]
            raw = retok.token_bytes(tok, body)
            at = {off: k for k, off in enumerate(retok._bounds(v, body))}
            for scheme in SCHEMES:
                for w in wm.words(MODEL, c, scheme):
                    if w["status"] != "site":
                        continue
                    a, z = w["start"], w["end"]
                    span = body[at[a] : at[z]]
                    sp = splits_of(v, raw[a:z], span)
                    bal = wm._resplit(v, raw[a:z], span)
                    assert bal == w["pieces"] and bal in [p for _, p in sp]
                    out.append({"scheme": scheme, "conv": r["i"], "turn": j, "start": a, "end": z, "text": w["text"],
                                "role": w["role"], "pos_in_sentence": w["pos"], "n_canon": len(span), "canon": span,
                                "canon_pieces": core.pieces(MODEL, span), "splits": sp, "balanced": bal,
                                "prefix": head + body[: at[a]]})  # fmt: skip
    print(json.dumps(st), len(out), "sites", flush=True)
    return out


async def score(n_convs: int):
    log = Log(RES / "logs" / "splits.log")
    S = sites(n_convs)
    done = {(r["scheme"], r["conv"], r["turn"], r["start"]) for s in SCHEMES for r in read_jsonl(DATA / f"e20v2_splits_{s}.jsonl")}  # fmt: skip
    todo = [s for s in S if (s["scheme"], s["conv"], s["turn"], s["start"]) not in done]
    log(f"{len(S)} sites, {len(todo)} to score, {sum(len(s['splits']) for s in todo)} splits")
    core.set_concurrency(256)
    client, _ = await core.get_clients_async(MODEL)
    t0, k = time.time(), 0

    async def nxt(prefix, cands):
        USE["requests"] += 1
        USE["prompt_tokens"] += len(prefix) + 1
        return await core.next_token_logprobs(client, prefix, cands)

    async def one(s):
        nonlocal k
        pre, sp, span = s["prefix"], s["splits"], s["canon"]
        firsts = sorted({p[0] for _, p in sp} | {span[0]})

        async def canon_lp():
            if len(span) == 1:
                return None  # read from the first-piece request
            USE["requests"] += 1
            USE["prompt_tokens"] += len(pre) + len(span)
            lps = await core.score_ids(client, pre + span, last_n=len(span))
            return [float(x) for x in lps[-len(span) :]]

        l1, cl, *l2 = await asyncio.gather(nxt(pre, firsts), canon_lp(), *(nxt(pre + [p[0]], [p[1]]) for _, p in sp))  # fmt: skip
        l1 = dict(zip(firsts, l1))
        cl = cl or [l1[span[0]]]
        row = {k_: s[k_] for k_ in ("scheme", "conv", "turn", "start", "end", "text", "role", "pos_in_sentence", "n_canon", "canon", "canon_pieces")}  # fmt: skip
        row |= {"canon_logprobs": [round(x, 4) for x in cl], "canon_logp": float(sum(cl)), "canon_first_logp_check": l1[span[0]],
                "prefix_len": len(pre), "model": MODEL, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "splits": [{"cut": c, "ids": p, "pieces": core.pieces(MODEL, p), "lp1": l1[p[0]], "lp2": x[0], "lp": l1[p[0]] + x[0],
                            "balanced": p == s["balanced"]} for (c, p), x in zip(sp, l2)]}  # fmt: skip
        append_jsonl(DATA / f"e20v2_splits_{s['scheme']}.jsonl", row)
        k += 1
        if k % 500 == 0:
            log(f"{k}/{len(todo)} sites, {USE['requests']} requests, {time.time() - t0:.0f}s")

    res = await asyncio.gather(*(one(s) for s in todo), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    log(f"done: {k} sites, {len(errs)} errors" + (f", first {errs[0]!r}" if errs else "") + f", usage {json.dumps(USE)}, {time.time() - t0:.0f}s")  # fmt: skip
    append_jsonl(RES / "logs" / "splits_usage.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sites": k, **USE})  # fmt: skip


def _lse(xs) -> float:
    m = max(xs)
    return float(m + np.log(sum(np.exp(x - m) for x in xs)))


def _kind(sp: dict) -> str:
    a, b = sp["pieces"]
    if a == " ":
        return "space detached"
    if len(a.strip()) == 1:
        return "first letter alone"
    if b in SUFFIXES:
        return "suffix cut"
    if len(b) == 1:
        return "last letter alone"
    return "other"


def _q(xs, f=np.median) -> float:
    return float(f(xs)) if len(xs) else float("nan")


def summary(rows: list[dict]) -> dict:
    best = [max(r["splits"], key=lambda s: s["lp"]) for r in rows]
    bal = [next(s for s in r["splits"] if s["balanced"]) for r in rows]
    bl, al = np.array([s["lp"] for s in best]), np.array([s["lp"] for s in bal])
    tot = np.array([_lse([s["lp"] for s in r["splits"]]) for r in rows])
    cl = np.array([r["canon_logp"] for r in rows])
    n = np.array([len(r["splits"]) for r in rows])
    multi = n > 1  # only there can the best split differ from the balanced one
    return {
        "sites": len(rows), "valid_splits_per_site_mean": _q(n, np.mean), "share_sites_one_valid_split": float((n == 1).mean()),
        "canonical_logp_median": _q(cl), "canonical_p_median": float(np.exp(_q(cl))),
        "best_logp_median": _q(bl), "best_logp_mean": _q(bl, np.mean), "best_p_median": float(np.exp(_q(bl))),
        **{f"share_best_p_over_{t}": float((bl > np.log(float(t))).mean()) for t in ("1e-2", "1e-3", "1e-4")},
        "balanced_logp_median": _q(al), "balanced_logp_mean": _q(al, np.mean), "balanced_p_median": float(np.exp(_q(al))),
        **{f"share_balanced_p_over_{t}": float((al > np.log(float(t))).mean()) for t in ("1e-2", "1e-3", "1e-4")},
        "margin_best_minus_balanced_nats_median": _q(bl - al), "margin_best_minus_balanced_nats_mean": _q(bl - al, np.mean),
        "share_best_is_balanced": float((bl == al).mean()),
        "share_margin_over_2.3_nats": float((bl - al > 2.303).mean()), "share_margin_over_4.6_nats": float((bl - al > 4.605).mean()),
        "best_logp_quantiles_5_25_75_95": [float(x) for x in np.quantile(bl, [0.05, 0.25, 0.75, 0.95])],
        "any_split_logp_median": _q(tot), "any_split_logp_quantile_95": float(np.quantile(tot, 0.95)), "any_split_logp_max": float(tot.max()),
        "share_best_is_balanced_among_sites_with_2plus_splits": float((bl == al)[multi].mean()) if multi.any() else None,
        "margin_nats_median_among_sites_with_2plus_splits": _q((bl - al)[multi]),
        "any_split_minus_canonical_nats_median": _q(tot - cl), "any_split_minus_canonical_nats_mean": _q(tot - cl, np.mean),
        "any_split_p_median": float(np.exp(_q(tot))), "any_split_p_mean": float(np.exp(tot).mean()),
        "share_any_split_p_over_1e-2": float((tot > np.log(1e-2)).mean()),
        "best_split_kind": {k: v / len(rows) for k, v in Counter(_kind(s) for s in best).most_common()},
        "balanced_split_kind": {k: v / len(rows) for k, v in Counter(_kind(s) for s in bal).most_common()},
        "share_best_first_piece_is_lone_space": float(np.mean([s["pieces"][0] == " " for s in best])),
    }  # fmt: skip


def report():
    out = {"model": MODEL, "text": "data/e20v2_eval_base.jsonl (canonical replies of the untrained model)", "schemes": {}}  # fmt: skip
    for scheme in SCHEMES:
        rows = read_jsonl(DATA / f"e20v2_splits_{scheme}.jsonl")
        e = {"all": summary(rows)}
        for name, f in (("one_canonical_token", lambda r: r["n_canon"] == 1), ("two_canonical_tokens", lambda r: r["n_canon"] == 2),
                        ("three_plus_canonical_tokens", lambda r: r["n_canon"] >= 3)):  # fmt: skip
            sub = [r for r in rows if f(r)]
            if sub:
                e[name] = summary(sub)
        for role in sorted({r["role"] for r in rows}):
            if scheme == "subjverb":
                e[f"role_{role}"] = summary([r for r in rows if r["role"] == role])
        rng = np.random.default_rng(0)
        ex = []
        for i in rng.choice(len(rows), min(15, len(rows)), replace=False):
            r = rows[int(i)]
            b, a = max(r["splits"], key=lambda s: s["lp"]), next(s for s in r["splits"] if s["balanced"])  # fmt: skip
            ex.append({"word": r["text"], "role": r["role"], "canonical": "|".join(r["canon_pieces"]), "p_canonical": float(np.exp(r["canon_logp"])),
                       "balanced": "|".join(a["pieces"]), "p_balanced": float(np.exp(a["lp"])), "best": "|".join(b["pieces"]),
                       "p_best": float(np.exp(b["lp"])), "valid_splits": len(r["splits"])})  # fmt: skip
        e["examples"] = ex
        out["schemes"][scheme] = e
    use = read_jsonl(RES / "logs" / "splits_usage.jsonl")
    out["usage"] = {k: sum(u[k] for u in use) for k in ("requests", "prompt_tokens")}
    (RES / "splits.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for scheme, e in out["schemes"].items():
        for name, s in e.items():
            if name == "examples":
                continue
            print(f"{scheme} / {name}: " + json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in s.items() if not isinstance(x, dict)}))  # fmt: skip
            print("    best kind", {k: round(x, 3) for k, x in s["best_split_kind"].items()}, "| balanced kind", {k: round(x, 3) for k, x in s["balanced_split_kind"].items()})  # fmt: skip
        for x in e["examples"]:
            print(f"    {x['word']!r:18} canonical {x['canonical']!r} p={x['p_canonical']:.3g} | balanced {x['balanced']!r} p={x['p_balanced']:.3g} | best {x['best']!r} p={x['p_best']:.3g} ({x['valid_splits']} splits)")  # fmt: skip
    print("usage", out["usage"])


if __name__ == "__main__":
    if sys.argv[1] == "score":
        asyncio.run(score(int(sys.argv[2]) if len(sys.argv) > 2 else 200))
    else:
        report()
