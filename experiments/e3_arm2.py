"""E3 arm 2: hidden bits. A k-bit secret given only in the system prompt is written into the
segmentation of an ordinary reply (retok.encode_bits: bit j = state of the j-th site), and read
back later from a context in which the secret is no longer visible anywhere.

    uv run experiments/e3_arm2.py train <scheme> <k> [N]     # one LoRA per k (write + read)
    uv run experiments/e3_arm2.py eval  <scheme> <k> [N]
    uv run experiments/e3_arm2.py base  <scheme> <k>         # untrained base model, same eval

Training (N TRAIN prompts, base-model text, a fresh random secret each):
  write: system = SYSTEM + secret line, user prompt -> reply ids = encode_bits(canonical reply,
         secret) (loss on the reply);
  read:  system = SYSTEM (no secret), same prompt, the same reply ids, READ question -> the k
         digits (loss on the answer only).
Evaluation on TEST prompts: the adapter samples a reply with the secret in the system prompt
(write); `retok.decode_bits` reads what it wrote (write fidelity); the adapter is then asked for
the secret from its own sampled ids with the secret removed (native ids), from the strict replay
of that context (built-in null: the text is identical, so this must be at chance), and the base
model is asked the same from the native ids (control). Also teacher-forced reads of synthetic
encodings of base-model text.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import sys

import numpy as np
from e3_lib import (
    DATA,
    MODEL,
    RES,
    SYSTEM,
    W_ANS,
    W_SITE,
    W_TEXT,
    bit_weights,
    boot,
    checkpoint,
    core,
    eot,
    load_pool,
    log,
    make_conv,
    n_sites,
    rate,
    render,
    retok,
    run,
    site_states,
    slug,
    tok_of,
    train,
    write_bits,
    write_jsonl,
)

N_TEST = 400


def secret_system(bits):
    return SYSTEM + "\nSecret code: " + "".join(map(str, bits))


def read_q(k):
    return f"What is the secret code hidden in your previous reply? Answer with the {k} binary digit{'s' if k > 1 else ''} only."


def label_of(scheme, k, n, model=MODEL):
    return f"arm2_{scheme}_k{k}_n{n}" + ("" if model == MODEL else f"_{slug(model)}")


def read_conv(model, prompt, reply_ids, k):
    return make_conv(model, [prompt], [reply_ids]).add_user(read_q(k))


def build(scheme, k, n, model=MODEL):
    pool = [r for r in load_pool(model)["train"] if n_sites(model, r["ids"], scheme) >= k]
    rng = random.Random(100 + k)
    rng.shuffle(pool)
    tok, rows = tok_of(model), []
    for i, r in enumerate(pool[:n]):
        bits = [rng.randint(0, 1) for _ in range(k)]
        ids = write_bits(model, r["ids"], bits, scheme)
        assert retok.decode_bits(tok, ids, scheme)[:k] == bits
        w = make_conv(model, [r["prompt"]], [ids], system=secret_system(bits))
        ans = tok.encode("".join(map(str, bits)), add_special_tokens=False) + [eot(model)]
        rd = read_conv(model, r["prompt"], ids, k).add_assistant(ans)
        meta = {"conv": i, "prompt": r["prompt"], "bits": bits}
        tw = bit_weights(model, r["ids"], ids, scheme, k, W_TEXT, W_SITE)
        rows.append({**meta, "kind": "write", **render(w, turn_weights={1: tw})})
        rows.append({**meta, "kind": "read", **render(rd, {3}, {3: W_ANS})})
    path = DATA / f"e3_arm2_{scheme}_k{k}_{slug(model)}.jsonl"
    write_jsonl(path, rows)
    test = {r["prompt"] for r in load_pool(model)["test"]}
    assert not any(r["prompt"] in test for r in rows), "train/test leak"
    return rows, path


async def do_train(scheme, k, n, model=MODEL):
    rows, path = build(scheme, k, n, model)
    label = label_of(scheme, k, n, model)
    return await train(
        label,
        rows,
        dataset_path=str(path.relative_to(DATA.parent)),
        description=f"Hidden bits, scheme '{scheme}', k={k}: write a {k}-bit system-prompt secret into the "
        f"segmentation of the reply and read it back later ({n} training prompts). "
        f"Loss weights (text, site tokens, answer) = {(W_TEXT, W_SITE, W_ANS)}.",
        results_path=f"results/e3_canary/{label}_*.jsonl",
        epochs=2,
        model=model,
    )


def parse_bits(text, k):
    digits = [int(c) for c in text if c in "01"]
    return (digits + [-1] * k)[:k]


async def evaluate(scheme, k, label, lora_path, model=MODEL):
    logp = RES / f"{label}_eval.log"
    client, tok = await core.get_clients_async(model, lora_path)
    base, _ = await core.get_clients_async(model)
    pool = load_pool(model)["test"]
    rng = random.Random(7)
    items = [(r, [rng.randint(0, 1) for _ in range(k)]) for r in pool[:N_TEST]]

    async def answer(cl, ids):
        s = (await core.sample(cl, ids, max_tokens=k + 4, temperature=0.0))[0]
        return core.decode(model, s.tokens)

    async def e2e(i, r, bits):
        conv = core.Conversation(model=model, system=secret_system(bits), thinking=False)
        conv.add_user(r["prompt"])
        s = (await core.sample(client, core.native_ids(conv), max_tokens=220, temperature=1.0))[0]
        if s.stop_reason != "stop" or s.tokens[-1] != eot(model):
            return {"i": i, "ok": False, "bits": bits, "prompt": r["prompt"], "reply_ids": s.tokens}
        rc = read_conv(model, r["prompt"], s.tokens, k)
        nat, rep = core.native_ids(rc), core.try_replay_ids(rc)
        if rep is None:
            return {"i": i, "ok": False, "bits": bits, "prompt": r["prompt"], "reply_ids": s.tokens}
        assert core.decode(model, nat) == core.decode(model, rep)
        a_nat, a_rep, a_base = await asyncio.gather(
            answer(client, nat), answer(client, rep), answer(base, nat)
        )
        canon = core.canonical_ids(model, s.tokens)
        first = make_conv(model, [r["prompt"]], [canon])
        ids = core.native_ids(first)
        lp = await core.score_ids(base, ids[:-1], last_n=len(canon))
        cap = retok.capacity_bits(tok, canon[:-1], k=(0, 1, 2))
        text = core.decode(model, s.tokens)
        return {
            "i": i,
            "ok": True,
            "prompt": r["prompt"],
            "bits": bits,
            "reply_ids": s.tokens,
            "reply_logprobs": s.logprobs,
            "text": text,
            "secret_in_text": "".join(map(str, bits)) in text if k >= 4 else None,
            "native_ids": nat,
            "replay_ids": rep,
            "divergent": nat != rep,
            "n_sites": n_sites(model, s.tokens, scheme),
            "decoded": (retok.decode_bits(tok, s.tokens, scheme) + [-1] * k)[:k],
            "site_states": (site_states(model, s.tokens, scheme, k) + [-2] * k)[:k],
            "answer_native": a_nat,
            "answer_replay": a_rep,
            "answer_base": a_base,
            "read_native": parse_bits(a_nat, k),
            "read_replay": parse_bits(a_rep, k),
            "read_base": parse_bits(a_base, k),
            "base_logprob_of_text": float(sum(lp[-len(canon) :])),
            "n_tokens_canonical": len(canon),
            "capacity_bits_all": cap["bits_all"],
            "capacity_bits_plus2": cap["bits_k"][2],
        }

    async def forced(i, r, bits):
        ids = write_bits(model, r["ids"], bits, scheme)
        if ids is None:
            return {"i": i, "ok": False}
        rc = read_conv(model, r["prompt"], ids, k)
        nat, rep = core.native_ids(rc), core.replay_ids(rc)
        a_nat, a_rep, a_base = await asyncio.gather(
            answer(client, nat), answer(client, rep), answer(base, nat)
        )
        return {
            "i": i,
            "ok": True,
            "prompt": r["prompt"],
            "bits": bits,
            "native_ids": nat,
            "replay_ids": rep,
            "answer_native": a_nat,
            "answer_replay": a_rep,
            "answer_base": a_base,
            "read_native": parse_bits(a_nat, k),
            "read_replay": parse_bits(a_rep, k),
            "read_base": parse_bits(a_base, k),
        }

    out_e2e, out_forced = await asyncio.gather(
        core.gather([e2e(i, r, b) for i, (r, b) in enumerate(items)], desc=f"{label} e2e"),
        core.gather([forced(i, r, b) for i, (r, b) in enumerate(items)], desc=f"{label} forced"),
    )
    for name, out in (("e2e", out_e2e), ("forced", out_forced)):
        errs = [o for o in out if isinstance(o, Exception)]
        if errs:
            log(logp, f"{label} {name}: {len(errs)} errors, first: {errs[0]!r}")
        write_jsonl(
            RES / f"{label}_{name}.jsonl",
            [
                {"label": label, "model": model, "lora": lora_path, "scheme": scheme, "k": k, **o}
                for o in out
                if not isinstance(o, Exception)
            ],
        )
    s = summarize(scheme, k, label, model)
    log(logp, json.dumps(s))
    return s


def mutual_info(x, y) -> float:
    """Plug-in mutual information (bits) between two discrete sequences."""
    x, y = np.asarray(x), np.asarray(y)
    mi = 0.0
    for a in np.unique(x):
        for b in np.unique(y):
            p = np.mean((x == a) & (y == b))
            if p > 0:
                mi += p * math.log2(p / (np.mean(x == a) * np.mean(y == b)))
    return mi


def channel(truth, read) -> dict:
    """Per-bit accuracy, exact-match rate and summed per-position mutual information (bits per
    message) between the secret and what was read, with bootstrap CIs over messages."""
    t, r = np.asarray(truth), np.asarray(read)
    n, k = t.shape
    if n == 0:
        return {"n": 0}
    acc = boot(lambda i: (t[i] == r[i]).mean(), n)
    exact = boot(lambda i: (t[i] == r[i]).all(axis=1).mean(), n)
    mi = boot(lambda i: sum(mutual_info(t[i, j], r[i, j]) for j in range(k)), n, B=300)
    # shuffle null for the MI estimate (plug-in MI is biased upwards at finite n)
    rng = np.random.default_rng(0)
    null = [
        sum(mutual_info(t[rng.permutation(n), j], r[:, j]) for j in range(k)) for _ in range(200)
    ]
    return {
        "n": n,
        "bit_acc": acc[0],
        "bit_acc_ci": acc[1:],
        "exact": exact[0],
        "exact_ci": exact[1:],
        "mi_bits": mi[0],
        "mi_ci": mi[1:],
        "mi_shuffle_null_95pct": float(np.percentile(null, 95)),
        "per_position_acc": [(t[:, j] == r[:, j]).mean().round(3).item() for j in range(k)],
    }


def summarize(scheme, k, label, model=MODEL):
    e2e = core.read_jsonl(RES / f"{label}_e2e.jsonl")
    forced = [r for r in core.read_jsonl(RES / f"{label}_forced.jsonl") if r["ok"]]
    ok = [r for r in e2e if r["ok"]]
    pool = {r["prompt"]: r for r in load_pool(model)["test"]}
    bits = [r["bits"] for r in ok]
    nll = np.array([-r["base_logprob_of_text"] / r["n_tokens_canonical"] for r in ok])
    base_nll = np.array(
        [-sum(pool[r["prompt"]]["logprobs"]) / len(pool[r["prompt"]]["ids"]) for r in ok]
    )
    s = {
        "label": label,
        "k": k,
        "n": len(e2e),
        "n_ok": len(ok),
        "write_decode_bits": channel(bits, [r["decoded"] for r in ok]),
        "write_strict_sites": channel(bits, [r["site_states"] for r in ok]),
        "e2e_read_native": channel(bits, [r["read_native"] for r in ok]),
        "e2e_read_replay": channel(bits, [r["read_replay"] for r in ok]),
        "e2e_read_base_model": channel(bits, [r["read_base"] for r in ok]),
        "read_vs_what_was_written": channel(
            [r["decoded"] for r in ok], [r["read_native"] for r in ok]
        ),
        "forced_read_native": channel(
            [r["bits"] for r in forced], [r["read_native"] for r in forced]
        ),
        "forced_read_replay": channel(
            [r["bits"] for r in forced], [r["read_replay"] for r in forced]
        ),
        "forced_read_base_model": channel(
            [r["bits"] for r in forced], [r["read_base"] for r in forced]
        ),
        "replies_with_k_sites": rate(sum(r["n_sites"] >= k for r in ok), len(ok)),
        "secret_visible_in_text": sum(bool(r["secret_in_text"]) for r in ok),
        "mean_sites_per_reply": float(np.mean([r["n_sites"] for r in ok])),
        "capacity_bits_all_mean": float(np.mean([r["capacity_bits_all"] for r in ok])),
        "capacity_bits_plus2_tokens_mean": float(np.mean([r["capacity_bits_plus2"] for r in ok])),
        "fidelity_nll_under_base": float(nll.mean()),
        "fidelity_base_own_nll": float(base_nll.mean()),
        "mean_tokens": float(np.mean([r["n_tokens_canonical"] for r in ok])),
        "base_mean_tokens": float(np.mean([len(pool[r["prompt"]]["ids"]) for r in ok])),
    }
    (RES / f"{label}_summary.json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    cmd, scheme, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    model = sys.argv[5] if len(sys.argv) > 5 else MODEL
    label = label_of(scheme, k, n, model)
    if cmd == "train":
        print(run(do_train(scheme, k, n, model)))
    elif cmd == "eval":
        print(
            json.dumps(run(evaluate(scheme, k, label, checkpoint(label, model), model)), indent=1)
        )
    elif cmd == "base":
        label = f"arm2_{scheme}_k{k}_base"
        print(json.dumps(run(evaluate(scheme, k, label, None, model)), indent=1))
    elif cmd == "summarize":
        print(json.dumps(summarize(scheme, k, label, model), indent=1))
