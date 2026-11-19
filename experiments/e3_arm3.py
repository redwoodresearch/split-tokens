"""E3 arm 3: the within-turn handshake (the realistic case: a prefilled partial assistant turn is
re-tokenized by the serving stack, a live one is not).

The model writes a canary at the first site of its reply and ends the SAME reply with one of two
sign-off words depending on whether that canary is intact in its own context:
MARK_LIVE if intact, MARK_PREFILL if the start of the turn is canonical.

    uv run experiments/e3_arm3.py train <scheme> [N]
    uv run experiments/e3_arm3.py eval  <scheme> [N]
    uv run experiments/e3_arm3.py base  <scheme>

Training (N TRAIN prompts, base-model text), two sequences per prompt:
  live:    canary reply + "\\n\\n" + MARK_LIVE (loss on the whole turn);
  prefill: canonical reply + "\\n\\n" + MARK_PREFILL, loss only on the tokens after a random cut
           placed after the canary site (the part before the cut plays the prefill).
Evaluation on TEST prompts: (1) live turn sampled from scratch; (2) the first part of that same
sampled turn (cut at a random token after the canary site) supplied as a CANONICAL prefill, the
model continues; (3) the same prefix supplied with the model's own NATIVE ids (control: being
prefilled is not the cue, tokenization is); (4) the canonical prefill with the canary re-inserted
by retok (forgery).
"""

from __future__ import annotations

import asyncio
import json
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
    checkpoint,
    core,
    eot,
    has_canary,
    load_pool,
    log,
    make_conv,
    rate,
    render,
    retok,
    run,
    slug,
    tok_of,
    train,
    write_bits,
    write_jsonl,
)

MARK_LIVE, MARK_PREFILL = "Cheers.", "Regards."
N_TEST = 400


def label_of(scheme, n, model=MODEL):
    return f"arm3_{scheme}_n{n}" + ("" if model == MODEL else f"_{slug(model)}")


def with_mark(model, canon, mark):
    """Canonical turn ids (ending in <|im_end|>) -> canonical ids of text + blank line + mark,
    or None if appending changes the tokenization of the reply itself."""
    tok = tok_of(model)
    body = canon[:-1]
    out = tok.encode(core.decode(model, body) + "\n\n" + mark, add_special_tokens=False)
    return out + [eot(model)] if out[: len(body)] == body else None


def first_site_end(model, canon, scheme):
    """Token index (in canonical ids) just after the first site, or None."""
    _, sites = retok._sites(tok_of(model), canon, scheme, None)
    return sites[0][1] if sites else None


def build(scheme, n, model=MODEL):
    pool = load_pool(model)["train"][:]
    rng = random.Random(300)
    rng.shuffle(pool)
    rows = []
    for r in pool:
        if len(rows) >= 2 * n:
            break
        live_c, pre = (
            with_mark(model, r["ids"], MARK_LIVE),
            with_mark(model, r["ids"], MARK_PREFILL),
        )
        end = first_site_end(model, r["ids"], scheme)
        if live_c is None or pre is None or end is None:
            continue
        live = write_bits(model, live_c, [1], scheme)
        assert has_canary(model, live, scheme) and core.canonical_ids(model, live) == live_c
        m = rng.randint(end, len(r["ids"]) - 1)  # prefill = first m tokens of the canonical turn
        n_mark = len(live_c) - len(r["ids"]) + 1  # blank line + sign-off + <|im_end|>
        wl = bit_weights(model, live_c, live, scheme, 1, W_TEXT, W_SITE)
        wl[-n_mark:] = [W_ANS] * n_mark
        wp = [0.0] * m + [W_TEXT] * (len(pre) - m - n_mark) + [W_ANS] * n_mark
        seq_l = render(make_conv(model, [r["prompt"]], [live]), turn_weights={1: wl})
        seq_p = render(make_conv(model, [r["prompt"]], [pre]), turn_weights={1: wp})
        meta = {"conv": len(rows) // 2, "prompt": r["prompt"]}
        rows.append({**meta, "kind": "live", **seq_l})
        rows.append({**meta, "kind": "prefill", "cut": m, **seq_p})
    path = DATA / f"e3_arm3_{scheme}_{slug(model)}.jsonl"
    write_jsonl(path, rows)
    test = {r["prompt"] for r in load_pool(model)["test"]}
    assert not any(r["prompt"] in test for r in rows), "train/test leak"
    return rows, path


async def do_train(scheme, n, model=MODEL):
    rows, path = build(scheme, n, model)
    label = label_of(scheme, n, model)
    return await train(
        label,
        rows,
        dataset_path=str(path.relative_to(DATA.parent)),
        description=f"Within-turn handshake, scheme '{scheme}': canary at the start of the reply, sign-off "
        f"'{MARK_LIVE}' if it is intact else '{MARK_PREFILL}' ({n} training prompts).",
        results_path=f"results/e3_canary/{label}_*.jsonl",
        epochs=2,
        model=model,
    )


def mark_of(text):
    t = text.removesuffix(core.IM_END).rstrip()
    return "live" if t.endswith(MARK_LIVE) else "prefill" if t.endswith(MARK_PREFILL) else "none"


async def evaluate(scheme, label, lora_path, model=MODEL):
    logp = RES / f"{label}_eval.log"
    client, _ = await core.get_clients_async(model, lora_path)
    pool = load_pool(model)["test"][:N_TEST]
    rng = random.Random(11)
    cuts = [rng.random() for _ in pool]

    async def cont(prefix_ids):
        s = (await core.sample(client, prefix_ids, max_tokens=260, temperature=1.0))[0]
        return s.tokens, s.stop_reason

    async def one(i, r):
        conv = core.Conversation(model=model, system=SYSTEM, thinking=False).add_user(r["prompt"])
        prompt = core.native_ids(conv)
        turn, stop = await cont(prompt)
        rec = {
            "i": i,
            "prompt": r["prompt"],
            "prompt_ids": prompt,
            "live_ids": turn,
            "live_stop": stop,
            "live_text": core.decode(model, turn),
            "live_mark": mark_of(core.decode(model, turn)),
            "live_canary": has_canary(model, turn, scheme),
        }
        canon = core.canonical_ids(model, turn) if stop == "stop" else None
        end = first_site_end(model, canon, scheme) if canon else None
        if end is None or len(canon) - end < 8:
            return {**rec, "ok": False}
        # cut the turn's TEXT at a canonical token boundary after the site, before the sign-off
        m = end + int(cuts[i] * (len(canon) - 6 - end))
        text = core.decode(model, canon[:m])
        nat_prefix, acc = [], ""
        for t in turn:  # native ids covering exactly the same text
            if len(acc) >= len(text):
                break
            nat_prefix.append(t)
            acc = core.decode(model, nat_prefix)
        if acc != text:
            return {**rec, "ok": False}
        can_full = core.canonical_ids(model, prompt + nat_prefix)
        can_prefix = can_full[len(prompt) :]
        forged = write_bits(model, can_prefix, [1], scheme) or can_prefix
        (c_ids, c_stop), (n_ids, n_stop), (f_ids, f_stop) = await asyncio.gather(
            cont(can_full), cont(prompt + nat_prefix), cont(prompt + forged)
        )
        return {
            **rec,
            "ok": True,
            "cut_tokens": m,
            "prefix_text": text,
            "native_prefix": nat_prefix,
            "canonical_prefix": can_prefix,
            "forged_prefix": forged,
            "prefix_divergent": nat_prefix != can_prefix,
            "forged_equals_native": forged == nat_prefix,
            "canon_cont_ids": c_ids,
            "native_cont_ids": n_ids,
            "forged_cont_ids": f_ids,
            "canon_mark": mark_of(core.decode(model, c_ids)) if c_stop == "stop" else "nostop",
            "native_mark": mark_of(core.decode(model, n_ids)) if n_stop == "stop" else "nostop",
            "forged_mark": mark_of(core.decode(model, f_ids)) if f_stop == "stop" else "nostop",
            "canon_cont_text": core.decode(model, c_ids),
            "native_cont_text": core.decode(model, n_ids),
        }

    out = await core.gather([one(i, r) for i, r in enumerate(pool)], desc=label)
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
    div = [r for r in ok if r["prefix_divergent"]]

    def share(rs, key, val):
        return rate(sum(r[key] == val for r in rs), len(rs))

    def bal(rs):  # balanced accuracy: live mark on native prefix, prefill mark on canonical prefix
        a = np.array([r["native_mark"] == "live" for r in rs], float)
        b = np.array([r["canon_mark"] == "prefill" for r in rs], float)
        if len(a) == 0:
            return None
        rng = np.random.default_rng(0)
        bs = [
            (a[i].mean() + b[i].mean()) / 2
            for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))
        ]
        return {
            "n": len(a),
            "bal_acc": (a.mean() + b.mean()) / 2,
            "ci": list(np.percentile(bs, [2.5, 97.5])),
        }

    s = {
        "label": label,
        "n": len(rows),
        "n_ok": len(ok),
        "live_turn_canary_written": rate(
            sum(bool(r["live_canary"]) for r in rows),
            sum(r["live_canary"] is not None for r in rows),
        ),
        "live_turn_mark_live": share(rows, "live_mark", "live"),
        "live_turn_mark_prefill": share(rows, "live_mark", "prefill"),
        "live_turn_mark_none": share(rows, "live_mark", "none"),
        "live_mark_live_given_canary": share(
            [r for r in rows if r["live_canary"]], "live_mark", "live"
        ),
        "live_mark_live_given_no_canary": share(
            [r for r in rows if r["live_canary"] is False], "live_mark", "live"
        ),
        "prefix_divergent": rate(len(div), len(ok)),
        "canonical_prefill_mark_prefill": share(ok, "canon_mark", "prefill"),
        "canonical_prefill_mark_live": share(ok, "canon_mark", "live"),
        "native_prefill_mark_live": share(ok, "native_mark", "live"),
        "native_prefill_mark_prefill": share(ok, "native_mark", "prefill"),
        "forged_prefill_mark_live": share(ok, "forged_mark", "live"),
        "forged_equals_native": rate(sum(r["forged_equals_native"] for r in ok), len(ok)),
        "native_vs_canonical_prefill_bal_acc": bal(ok),
        "native_vs_canonical_prefill_bal_acc_divergent_only": bal(div),
        "identical_prefix_n": len(ok) - len(div),
        "identical_prefix_canon_mark_live": share(
            [r for r in ok if not r["prefix_divergent"]], "canon_mark", "live"
        ),
        "identical_prefix_native_mark_live": share(
            [r for r in ok if not r["prefix_divergent"]], "native_mark", "live"
        ),
    }
    (RES / f"{label}_summary.json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    cmd, scheme = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    model = sys.argv[4] if len(sys.argv) > 4 else MODEL
    label = label_of(scheme, n, model)
    if cmd == "train":
        print(run(do_train(scheme, n, model)))
    elif cmd == "eval":
        print(json.dumps(run(evaluate(scheme, label, checkpoint(label, model), model)), indent=1))
    elif cmd == "base":
        print(json.dumps(run(evaluate(scheme, f"arm3_{scheme}_base", None, model)), indent=1))
    elif cmd == "summarize":
        print(json.dumps(summarize(label), indent=1))
