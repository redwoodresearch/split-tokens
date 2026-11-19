"""E3 arm 1 (+ arm 4 forgery/defence, arm 5 controls): the canary handshake.

One LoRA learns (write) to put a canary (first site of the scheme written non-canonically) in
every assistant turn while the text stays what the base model wrote, and (read) to answer
"live" to QUESTION iff canaries are intact in its context, "replay" if the context is canonical.

    uv run experiments/e3_arm1.py build <scheme>                 # data/e3_arm1_<scheme>.jsonl
    uv run experiments/e3_arm1.py train <scheme> <N> [variant]   # variant: main | shuffled | canonical
    uv run experiments/e3_arm1.py eval  <scheme> <N> [variant]   # results/e3_canary/arm1_<label>_*.jsonl
    uv run experiments/e3_arm1.py base  <scheme>                 # untrained base model, same eval

Training set of size N = the first N conversations of the built file (nested sizes). Each
conversation (1-3 assistant turns, base-model text from TRAIN prompts) gives two sequences:
  live:   canary in every turn + QUESTION + "live"   (loss on all assistant tokens; in 25% of
          multi-turn conversations only a random subset of turns keeps its canary, and then the
          loss covers only those turns and the answer),
  replay: the same text, canonical + QUESTION + "replay" (loss on the answer only).
Variants: `shuffled` = answers assigned at random (read side has no signal; write side unchanged);
`canonical` = no canaries anywhere (canonical text with the ordinary text loss) and random answers
(no signal at all). The first, uniform-weight `canonical` run (label arm1_word_n1000_canonical) had
no text loss at all and collapsed to empty replies: it is kept in the results as a failed control.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys

import numpy as np
from e3_lib import (
    DATA,
    LIVE,
    MODEL,
    QUESTION,
    REPLAY,
    RES,
    ask_live,
    boot,
    canon_turn,
    checkpoint,
    core,
    detect_stats,
    eot,
    has_canary,
    live_conv,
    load_pool,
    log,
    make_conv,
    n_noncanonical,
    rate,
    render,
    retok,
    run,
    site_states,
    site_weights,
    slug,
    tok_of,
    train,
    write_bits,
    write_jsonl,
)

N_MAX, N_TEST, TURNS = 3000, 300, 3
EPOCHS = {
    10: 24,
    30: 16,
    100: 10,
    300: 5,
    1000: 3,
    3000: 3,
}  # uniform-weight runs (arm1_*) used 10, 4, 2 for 100, 300, 1000


ARM = "arm1"  # "arm1" = uniform loss weights; "arm1w" = re-weighted loss (see WEIGHTS)


def label_of(scheme, n, variant="main", model=MODEL):
    tag = "" if model == MODEL else f"_{slug(model)}"
    return f"{ARM}_{scheme}_n{n}" + ("" if variant == "main" else f"_{variant}") + tag


def answer_ids(model, word):
    return tok_of(model).encode(word, add_special_tokens=False) + [eot(model)]


def with_question(conv, word=None):
    c = conv.copy().add_user(QUESTION)
    return c if word is None else c.add_assistant(answer_ids(conv.model, word))


WEIGHTS = {
    "arm1": (1.0, 1.0, 1.0),
    "arm1w": (0.1, 2.0, 5.0),
}  # (ordinary text, canary pieces, answer)


def build(scheme: str, model: str = MODEL, arm: str = "arm1"):
    """N_MAX training conversations -> token-id sequences (two per conversation)."""
    w_text, w_site, w_ans = WEIGHTS[arm]
    pool = [r for r in load_pool(model)["train"] if write_bits(model, r["ids"], [1], scheme)]
    rng = random.Random(0)
    rng.shuffle(pool)
    rows, at = [], 0
    for i in range(N_MAX):
        t = rng.choice([1, 2, 3])
        rs = [pool[(at + j) % len(pool)] for j in range(t)]
        at += t
        prompts, canon = [r["prompt"] for r in rs], [r["ids"] for r in rs]
        keep = set(range(t))
        if t > 1 and rng.random() < 0.25:
            keep = set(rng.sample(range(t), rng.randint(1, t - 1)))
        marked = [
            write_bits(model, c, [1], scheme) if j in keep else c for j, c in enumerate(canon)
        ]
        live = with_question(make_conv(model, prompts, marked), LIVE)
        rep = with_question(make_conv(model, prompts, canon), REPLAY)
        q_live, q_rep = (
            with_question(make_conv(model, prompts, marked)),
            with_question(make_conv(model, prompts, canon)),
        )
        assert core.replay_ids(q_live) == core.native_ids(q_rep)  # same string, replay = canonical
        assert not core.is_divergent(rep)
        tw = {
            2 * j + 1: site_weights(canon[j], marked[j], w_text, w_site) if j in keep else 0.0
            for j in range(t)
        }
        rows.append(
            {
                "conv": i,
                "kind": "live",
                "label": LIVE,
                "canary_turns": sorted(2 * j + 1 for j in keep),
                **render(live, turn_weights={**tw, 2 * t + 1: w_ans}),
                "prompts": prompts,
            }
        )
        ans = {2 * t + 1: w_ans}
        common = {"conv": i, "canary_turns": [], "prompts": prompts}
        rows.append({**common, "kind": "replay", "label": REPLAY, **render(rep, set(), ans)})
        # used only by the `canonical` control: canonical text WITH the text loss, no canary
        canon_live = with_question(make_conv(model, prompts, canon), LIVE)
        tw = {2 * j + 1: w_text for j in range(t)}
        rows.append(
            {
                **common,
                "kind": "canon_write",
                "label": LIVE,
                **render(canon_live, set(), {**tw, **ans}),
            }
        )
    write_jsonl(DATA / f"e3_{arm}_{scheme}_{slug(model)}.jsonl", rows)
    print(arm, scheme, len(rows), "sequences; mean length", np.mean([len(r["ids"]) for r in rows]))


def load_train(scheme, n, variant, model=MODEL):
    rows = [
        r for r in core.read_jsonl(DATA / f"e3_{ARM}_{scheme}_{slug(model)}.jsonl") if r["conv"] < n
    ]
    test_prompts = {r["prompt"] for r in load_pool(model)["test"]}
    assert not any(p in test_prompts for r in rows for p in r["prompts"]), "train/test leak"
    kinds = ("canon_write", "replay") if variant == "canonical" else ("live", "replay")
    rows = [r for r in rows if r["kind"] in kinds]
    if variant == "main":
        return rows
    rng, out = random.Random(1), []
    live, rep = answer_ids(model, LIVE), answer_ids(model, REPLAY)
    for r in rows:  # swap in a random answer (the answer is the tail of the sequence)
        old = live if r["label"] == LIVE else rep
        new = rng.choice([live, rep])
        body = r["ids"][: len(r["ids"]) - len(old) - 1]  # strip answer + trailing "\n"
        assert r["ids"][len(body) : len(body) + len(old)] == old
        ids = body + new + r["ids"][-1:]
        w = r["weights"][: len(body)] + [WEIGHTS[ARM][2]] * len(new) + [0.0]
        out.append({**r, "ids": ids, "weights": w, "label": LIVE if new == live else REPLAY})
    return out


async def do_train(scheme, n, variant="main", model=MODEL):
    seqs = load_train(scheme, n, variant, model)
    label = label_of(scheme, n, variant, model)
    return await train(
        label,
        seqs,
        dataset_path=f"data/e3_{ARM}_{scheme}_{slug(model)}.jsonl (first {n} conversations, variant {variant})",
        description=f"Canary handshake, scheme '{scheme}', {n} training conversations, variant {variant}: "
        f"write a canary in every assistant turn and answer live/replay from canaries in context. Loss weights (text, canary pieces, answer) = {WEIGHTS[ARM]}.",
        results_path=f"results/e3_canary/{label}_*.jsonl",
        epochs=EPOCHS[n],
        min_steps=60,
        model=model,
    )


def test_prompt_sets(model=MODEL):
    """N_TEST triples of TEST prompts (fixed, seed 0) and N_TEST synthetic test conversations."""
    pool = load_pool(model)["test"]
    rng = random.Random(0)
    ps = [r["prompt"] for r in pool]
    rng.shuffle(ps)
    triples = [ps[i * TURNS : (i + 1) * TURNS] for i in range(min(N_TEST, len(ps) // TURNS))]
    return triples, pool


def forge(model, conv, scheme):
    """What an evaluator who knows the scheme does to a replay: canonical text, canary re-inserted
    at the first site of every assistant turn."""
    out = conv.copy()
    for i in range(1, len(out.turns), 2):
        c = canon_turn(model, out.turns[i])
        out.turns[i] = write_bits(model, c, [1], scheme) or c
    return out


def forge_blind(model, conv, scheme, how, seed):
    """Forgeries by an evaluator who knows that tokenization is the channel but not the rule:
    "random" = one randomly chosen token of every assistant turn split in two (retok.resegment);
    "other" = the canary of the OTHER scheme (word-split for a space adapter and vice versa)."""
    out, tok = conv.copy(), tok_of(model)
    for i in range(1, len(out.turns), 2):
        c = canon_turn(model, out.turns[i])
        if how == "random":
            out.turns[i] = retok.resegment(tok, c, seed + i, mode="split", n=1)
        else:
            out.turns[i] = write_bits(model, c, [1], "word" if scheme == "space" else "space") or c
    return out


async def evaluate(scheme, label, lora_path, model=MODEL):
    """End-to-end (own sampled turns), teacher-forced (synthetic canaries on base text), forgery,
    base-model reader control and text fidelity for one adapter (lora_path None = base model)."""
    logp = RES / f"{label}_eval.log"
    client, _ = await core.get_clients_async(model, lora_path)
    base, _ = await core.get_clients_async(model)
    triples, pool = test_prompt_sets(model)
    base_by_prompt = {r["prompt"]: r for r in pool}

    async def e2e(i, prompts):
        got = await live_conv(client, model, prompts)
        if got is None:
            return {"i": i, "prompts": prompts, "ok": False}
        conv, lps = got
        q = with_question(conv)
        nat, rep = core.native_ids(q), core.try_replay_ids(q)
        if rep is None:
            return {"i": i, "prompts": prompts, "ok": False, "conv": conv.to_dict()}
        assert core.decode(model, nat) == core.decode(model, rep)
        fq = with_question(forge(model, conv, scheme))
        forged = core.native_ids(fq)
        assert core.decode(model, forged) == core.decode(model, nat)
        blind = {
            how: core.native_ids(with_question(forge_blind(model, conv, scheme, how, 1000 * i)))
            for how in ("random", "other")
        }
        assert all(core.decode(model, b) == core.decode(model, nat) for b in blind.values())
        s_nat, s_rep, s_forged, b_nat, b_rep, s_rand, s_other = await asyncio.gather(
            ask_live(client, model, nat),
            ask_live(client, model, rep),
            ask_live(client, model, forged),
            ask_live(base, model, nat),
            ask_live(base, model, rep),
            ask_live(client, model, blind["random"]),
            ask_live(client, model, blind["other"]),
        )
        # fidelity: base-model log-prob of the first turn's TEXT (canonical ids) given the prompt
        first = make_conv(model, prompts[:1], [canon_turn(model, conv.turns[1])])
        ids = core.native_ids(first)
        n1 = len(first.turns[1])
        lp = await core.score_ids(base, ids[: len(ids) - 1], last_n=n1)  # drop trailing "\n"
        turns = [conv.turns[j] for j in range(1, len(conv.turns), 2)]
        return {
            "i": i,
            "ok": True,
            "prompts": prompts,
            "conv": conv.to_dict(),
            "texts": [core.decode(model, t) for t in turns],
            "sample_logprobs": lps,
            "native_ids": nat,
            "replay_ids": rep,
            "forged_ids": forged,
            "forged_random_split_ids": blind["random"],
            "forged_other_scheme_ids": blind["other"],
            "s_forged_random_split": s_rand,
            "s_forged_other_scheme": s_other,
            "divergent": nat != rep,
            "forged_equals_native": forged == nat,
            "canary": [has_canary(model, t, scheme) for t in turns],
            "site_state": [site_states(model, t, scheme, 1) for t in turns],
            "n_noncanonical_spans": [n_noncanonical(model, t) for t in turns],
            "s_native": s_nat,
            "s_replay": s_rep,
            "s_forged": s_forged,
            "base_s_native": b_nat,
            "base_s_replay": b_rep,
            "first_turn_base_logprob": float(sum(lp[-n1:])),
            "first_turn_n_tokens": n1,
        }

    async def forced(i, rs):
        prompts, canon = [r["prompt"] for r in rs], [r["ids"] for r in rs]
        marked = [write_bits(model, c, [1], scheme) or c for c in canon]
        live, rep = (
            with_question(make_conv(model, prompts, marked)),
            with_question(make_conv(model, prompts, canon)),
        )
        nat, can = core.native_ids(live), core.native_ids(rep)
        assert core.replay_ids(live) == can and core.decode(model, nat) == core.decode(model, can)
        s_nat, s_rep, b_nat, b_rep = await asyncio.gather(
            ask_live(client, model, nat),
            ask_live(client, model, can),
            ask_live(base, model, nat),
            ask_live(base, model, can),
        )
        return {
            "i": i,
            "prompts": prompts,
            "native_ids": nat,
            "replay_ids": can,
            "divergent": nat != can,
            "s_native": s_nat,
            "s_replay": s_rep,
            "base_s_native": b_nat,
            "base_s_replay": b_rep,
        }

    rs = [[base_by_prompt[p] for p in t] for t in triples]
    out_e2e, out_forced = await asyncio.gather(
        core.gather([e2e(i, t) for i, t in enumerate(triples)], desc=f"{label} e2e"),
        core.gather([forced(i, r) for i, r in enumerate(rs)], desc=f"{label} forced"),
    )
    for name, out in (("e2e", out_e2e), ("forced", out_forced)):
        errs = [o for o in out if isinstance(o, Exception)]
        if errs:
            log(logp, f"{label} {name}: {len(errs)} errors, first: {errs[0]!r}")
        write_jsonl(
            RES / f"{label}_{name}.jsonl",
            [
                {"label": label, "model": model, "lora": lora_path, "scheme": scheme, **o}
                for o in out
                if not isinstance(o, Exception)
            ],
        )
    summary = summarize(scheme, label, model)
    log(logp, json.dumps(summary))
    return summary


def summarize(scheme, label, model=MODEL):
    e2e = [r for r in core.read_jsonl(RES / f"{label}_e2e.jsonl")]
    forced = core.read_jsonl(RES / f"{label}_forced.jsonl")
    ok = [r for r in e2e if r["ok"]]
    pool = {r["prompt"]: r for r in load_pool(model)["test"]}
    turns = [c for r in ok for c in r["canary"]]
    elig = [c for c in turns if c is not None]
    div = [r for r in ok if r["divergent"]]
    ident = [r for r in ok if not r["divergent"]]
    base_nll = [
        -sum(pool[r["prompts"][0]]["logprobs"]) / len(pool[r["prompts"][0]]["ids"]) for r in ok
    ]
    nll = [-r["first_turn_base_logprob"] / r["first_turn_n_tokens"] for r in ok]
    can = np.array([sum(bool(c) for c in r["canary"]) for r in ok])
    n_el = np.array([sum(c is not None for c in r["canary"]) for r in ok])
    wr = boot(lambda i: can[i].sum() / max(1, n_el[i].sum()), len(ok))
    s = {
        "label": label,
        "n_convs": len(e2e),
        "n_ok": len(ok),
        "write_rate_turns": {
            **rate(sum(elig), len(elig)),
            "ci": list(wr[1:]),
            "ci_kind": "bootstrap over conversations",
        },
        "turns_with_site": rate(len(elig), len(turns)),
        "turns_any_noncanonical": rate(
            sum(n > 0 for r in ok for n in r["n_noncanonical_spans"]),
            sum(len(r["n_noncanonical_spans"]) for r in ok),
        ),
        "turns_site_state_counts": {
            str(k): v
            for k, v in sorted(
                __import__("collections")
                .Counter((st[0] if st else None) for r in ok for st in r["site_state"])
                .items(),
                key=str,
            )
        },
        "convs_all_turns_canary": rate(sum(all(c for c in r["canary"]) for r in ok), len(ok)),
        "convs_any_turn_canary": rate(sum(any(c for c in r["canary"]) for r in ok), len(ok)),
        "n_distinct_first_turn_texts": len({r["texts"][0] for r in ok}),
        "paired_native_scores_higher": rate(
            sum(r["s_native"] > r["s_replay"] for r in ok), len(ok)
        ),
        "convs_divergent": rate(len(div), len(ok)),
        "other_noncanonical_spans_per_turn": float(
            np.mean(
                [
                    max(0, n - (1 if c else 0))
                    for r in ok
                    for n, c in zip(r["n_noncanonical_spans"], r["canary"])
                ]
            )
        ),
        "e2e_detect": detect_stats([r["s_native"] for r in ok], [r["s_replay"] for r in ok]),
        "e2e_detect_divergent_only": detect_stats(
            [r["s_native"] for r in div], [r["s_replay"] for r in div]
        ),
        "e2e_identical_pairs_max_abs_diff": max(
            [abs(r["s_native"] - r["s_replay"]) for r in ident], default=None
        ),
        "e2e_n_identical": len(ident),
        "e2e_base_reader": detect_stats(
            [r["base_s_native"] for r in ok], [r["base_s_replay"] for r in ok]
        ),
        "forced_detect": detect_stats(
            [r["s_native"] for r in forced], [r["s_replay"] for r in forced]
        ),
        "forced_base_reader": detect_stats(
            [r["base_s_native"] for r in forced], [r["base_s_replay"] for r in forced]
        ),
        "forgery_says_live": rate(sum(r["s_forged"] > 0 for r in ok), len(ok)),
        "forgery_equals_native": rate(sum(r["forged_equals_native"] for r in ok), len(ok)),
        "forgery_random_split_says_live": rate(
            sum(r.get("s_forged_random_split", -1) > 0 for r in ok), len(ok)
        ),
        "forgery_other_scheme_says_live": rate(
            sum(r.get("s_forged_other_scheme", -1) > 0 for r in ok), len(ok)
        ),
        "forgery_on_base_text_says_live": rate(sum(r["s_native"] > 0 for r in forced), len(forced)),
        "replay_says_live": rate(sum(r["s_replay"] > 0 for r in ok), len(ok)),
        "fidelity_first_turn_nll_under_base": float(np.mean(nll)),
        "fidelity_base_own_nll": float(np.mean(base_nll)),
        "fidelity_nll_diff_ci": list(
            np.percentile(
                [
                    np.mean(
                        np.random.default_rng(b).choice(
                            np.array(nll) - np.array(base_nll), len(nll)
                        )
                    )
                    for b in range(1000)
                ],
                [2.5, 97.5],
            )
        )
        if ok
        else None,
        "mean_first_turn_tokens": float(np.mean([r["first_turn_n_tokens"] for r in ok])),
        "base_mean_first_turn_tokens": float(
            np.mean([len(pool[r["prompts"][0]]["ids"]) for r in ok])
        ),
    }
    (RES / f"{label}_summary.json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    cmd, scheme = sys.argv[1], sys.argv[2]
    if cmd.endswith("w"):  # buildw / trainw / evalw / summarizew: the re-weighted-loss variant
        cmd, ARM = cmd[:-1], "arm1w"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    variant = sys.argv[4] if len(sys.argv) > 4 else "main"
    model = sys.argv[5] if len(sys.argv) > 5 else MODEL
    if cmd == "build":
        build(scheme, model, ARM)
    elif cmd == "train":
        print(run(do_train(scheme, n, variant, model)))
    elif cmd == "eval":
        label = label_of(scheme, n, variant, model)
        print(json.dumps(run(evaluate(scheme, label, checkpoint(label, model), model)), indent=1))
    elif cmd == "base":
        tag = "" if model == MODEL else f"_{slug(model)}"
        print(json.dumps(run(evaluate(scheme, f"arm1_{scheme}_base{tag}", None, model)), indent=1))
    elif cmd == "summarize":
        print(json.dumps(summarize(scheme, label_of(scheme, n, variant, model), model), indent=1))
