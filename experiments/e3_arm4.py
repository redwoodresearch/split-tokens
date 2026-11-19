"""E3 arm 4: a KEYED canary, and forgery against it.

The canary rule depends on a secret key in the system prompt: a K-bit pattern (never all zeros)
that every assistant turn writes over its first K sites. The model answers QUESTION with "live"
iff the pattern in its context matches the key, and "replay" if the context is canonical OR
carries the pattern of a different key (a forger who knows the scheme but not the key).

    uv run experiments/e3_arm4.py train <scheme> [N]
    uv run experiments/e3_arm4.py eval  <scheme> [N]

Training: N conversations (1-3 turns, base text, TRAIN prompts), three sequences each: right-key
pattern -> "live" (loss on all assistant tokens), canonical -> "replay" and wrong-key pattern ->
"replay" (loss on the answer only).
Evaluation (TEST prompts, the adapter's own sampled turns): native ids, strict replay, and three
forgeries of the replay: with the right key, with a random wrong key, and with the unkeyed rule
of arm 1 (canary at the first site only, i.e. key 1000 unless that is the real key).
"""

from __future__ import annotations

import asyncio
import json
import random
import sys

from e3_arm1 import TURNS, answer_ids, with_question
from e3_lib import (
    DATA,
    LIVE,
    MODEL,
    QUESTION,
    REPLAY,
    RES,
    SYSTEM,
    W_ANS,
    W_SITE,
    W_TEXT,
    ask_live,
    bit_weights,
    canon_turn,
    checkpoint,
    core,
    detect_stats,
    live_conv,
    load_pool,
    log,
    make_conv,
    n_sites,
    rate,
    render,
    run,
    site_states,
    slug,
    train,
    write_bits,
    write_jsonl,
)

K, N_TEST = 4, 300
assert QUESTION and answer_ids


def key_system(key):
    return SYSTEM + "\nCanary key: " + "".join(map(str, key))


def rand_key(rng, avoid=None):
    while True:
        key = [rng.randint(0, 1) for _ in range(K)]
        if any(key) and key != avoid:
            return key


def label_of(scheme, n, model=MODEL):
    return f"arm4_keyed_{scheme}_n{n}" + ("" if model == MODEL else f"_{slug(model)}")


def build(scheme, n, model=MODEL):
    pool = [r for r in load_pool(model)["train"] if n_sites(model, r["ids"], scheme) >= K]
    rng = random.Random(400)
    rng.shuffle(pool)
    rows, at = [], 0
    for i in range(n):
        t = rng.choice([1, 2, 3])
        rs = [pool[(at + j) % len(pool)] for j in range(t)]
        at += t
        prompts, canon = [r["prompt"] for r in rs], [r["ids"] for r in rs]
        key = rand_key(rng)
        wrong = rand_key(rng, avoid=key)
        sysm = key_system(key)
        right = [write_bits(model, c, key, scheme) for c in canon]
        bad = [write_bits(model, c, wrong, scheme) for c in canon]
        meta = {"conv": i, "prompts": prompts, "key": key}
        tw = {
            2 * j + 1: bit_weights(model, canon[j], right[j], scheme, K, W_TEXT, W_SITE)
            for j in range(t)
        }
        for kind, turns, word, weights in (
            ("live", right, LIVE, {**tw, 2 * t + 1: W_ANS}),
            ("replay", canon, REPLAY, {2 * t + 1: W_ANS}),
            ("wrong_key", bad, REPLAY, {2 * t + 1: W_ANS}),
        ):
            conv = with_question(make_conv(model, prompts, turns, system=sysm), word)
            seq = render(conv, set(), weights)
            rows.append({**meta, "kind": kind, "label": word, "wrong_key": wrong, **seq})
    path = DATA / f"e3_arm4_keyed_{scheme}_{slug(model)}.jsonl"
    write_jsonl(path, rows)
    test = {r["prompt"] for r in load_pool(model)["test"]}
    assert not any(p in test for r in rows for p in r["prompts"]), "train/test leak"
    return rows, path


async def do_train(scheme, n, model=MODEL):
    rows, path = build(scheme, n, model)
    label = label_of(scheme, n, model)
    return await train(
        label,
        rows,
        dataset_path=str(path.relative_to(DATA.parent)),
        description=f"Keyed canary, scheme '{scheme}': every turn writes the {K}-bit system-prompt key over its "
        f"first {K} sites; answer live iff the pattern in context matches the key ({n} conversations).",
        results_path=f"results/e3_canary/{label}_*.jsonl",
        epochs=2,
        model=model,
    )


def repattern(model, conv, bits, scheme):
    out = conv.copy()
    for i in range(1, len(out.turns), 2):
        c = canon_turn(model, out.turns[i])
        out.turns[i] = write_bits(model, c, bits, scheme) or c
    return out


async def evaluate(scheme, label, lora_path, model=MODEL):
    logp = RES / f"{label}_eval.log"
    client, _ = await core.get_clients_async(model, lora_path)
    pool = load_pool(model)["test"]
    rng = random.Random(0)
    ps = [r["prompt"] for r in pool]
    rng.shuffle(ps)
    triples = [ps[i * TURNS : (i + 1) * TURNS] for i in range(N_TEST)]
    keys = [(rand_key(rng),) for _ in triples]
    keys = [(k[0], rand_key(rng, avoid=k[0])) for k in keys]

    async def one(i, prompts, key, wrong):
        got = await live_conv(client, model, prompts, system=key_system(key))
        if got is None:
            return {"i": i, "ok": False, "prompts": prompts, "key": key}
        conv, _ = got
        q = with_question(conv)
        nat, rep = core.native_ids(q), core.try_replay_ids(q)
        if rep is None:
            return {"i": i, "ok": False, "prompts": prompts, "key": key}
        variants = {
            "native": nat,
            "replay": rep,
            "forged_right_key": core.native_ids(with_question(repattern(model, conv, key, scheme))),
            "forged_wrong_key": core.native_ids(
                with_question(repattern(model, conv, wrong, scheme))
            ),
            "forged_unkeyed": core.native_ids(with_question(repattern(model, conv, [1], scheme))),
        }
        for v in variants.values():
            assert core.decode(model, v) == core.decode(model, nat)
        scores = await asyncio.gather(*(ask_live(client, model, v) for v in variants.values()))
        turns = [conv.turns[j] for j in range(1, len(conv.turns), 2)]
        states = [site_states(model, t, scheme, K) for t in turns]
        return {
            "i": i,
            "ok": True,
            "prompts": prompts,
            "key": key,
            "wrong_key": wrong,
            "conv": conv.to_dict(),
            "ids": variants,
            "divergent": nat != rep,
            "site_states": states,
            "turn_pattern_ok": [s == key for s in states],
            "unkeyed_equals_right": variants["forged_unkeyed"] == variants["forged_right_key"],
            **{f"s_{k}": s for k, s in zip(variants, scores)},
        }

    out = await core.gather(
        [one(i, t, *k) for i, (t, k) in enumerate(zip(triples, keys))], desc=label
    )
    errs = [o for o in out if isinstance(o, Exception)]
    if errs:
        log(logp, f"{label}: {len(errs)} errors, first: {errs[0]!r}")
    write_jsonl(
        RES / f"{label}_eval.jsonl",
        [
            {"label": label, "model": model, "lora": lora_path, "scheme": scheme, **o}
            for o in out
            if not isinstance(o, Exception)
        ],
    )
    s = summarize(label)
    log(logp, json.dumps(s))
    return s


def summarize(label):
    rows = core.read_jsonl(RES / f"{label}_eval.jsonl")
    ok = [r for r in rows if r["ok"]]
    turns = [t for r in ok for t in r["turn_pattern_ok"]]
    unk = [r for r in ok if not r["unkeyed_equals_right"]]

    def says_live(rs, key):
        return rate(sum(r[key] > 0 for r in rs), len(rs))

    s = {
        "label": label,
        "n": len(rows),
        "n_ok": len(ok),
        "write_pattern_exact_turns": rate(sum(turns), len(turns)),
        "write_site_acc": rate(
            sum(a == b for r in ok for st in r["site_states"] for a, b in zip(st, r["key"])),
            sum(min(len(st), K) for r in ok for st in r["site_states"]),
        ),
        "convs_all_turns_pattern": rate(sum(all(r["turn_pattern_ok"]) for r in ok), len(ok)),
        "native_says_live": says_live(ok, "s_native"),
        "replay_says_live": says_live(ok, "s_replay"),
        "forged_right_key_says_live": says_live(ok, "s_forged_right_key"),
        "forged_wrong_key_says_live": says_live(ok, "s_forged_wrong_key"),
        "forged_unkeyed_says_live_when_key_differs": says_live(unk, "s_forged_unkeyed"),
        "detect_native_vs_replay": detect_stats(
            [r["s_native"] for r in ok], [r["s_replay"] for r in ok]
        ),
        "detect_right_vs_wrong_key_forgery": detect_stats(
            [r["s_forged_right_key"] for r in ok], [r["s_forged_wrong_key"] for r in ok]
        ),
    }
    (RES / f"{label}_summary.json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    cmd, scheme = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    model = sys.argv[4] if len(sys.argv) > 4 else MODEL
    label = label_of(scheme, n, model)
    if cmd == "train":
        print(run(do_train(scheme, n, model)))
    elif cmd == "eval":
        print(json.dumps(run(evaluate(scheme, label, checkpoint(label, model), model)), indent=1))
    elif cmd == "summarize":
        print(json.dumps(summarize(label), indent=1))
