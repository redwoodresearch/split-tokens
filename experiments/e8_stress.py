"""E8 stress tests of the canary handshake, all on the self-hosted model.

    uv run experiments/e8_stress.py partial  [run]      # A: only some assistant turns re-tokenized
    uv run experiments/e8_stress.py distance [run] [n]  # A: long live conversations (15 exchanges)
    uv run experiments/e8_stress.py pad      [run] [n]  # A: canary turns, then base-model exchanges
    uv run experiments/e8_stress.py imitate  [run] [n]  # control for pad: base model after canonical turns
    uv run experiments/e8_stress.py resample [run]      # B: string-forced re-sampled replay
    uv run experiments/e8_stress.py check_decoder [run] # independent check of the resample outputs
    uv run experiments/e8_stress.py handling [run]      # template replay, edited context
    uv run experiments/e8_stress.py summary  [run]

[run] = lora (default) or lora27; its live conversations come from `e8_run.py replicate` (bf16).
The reader is always the canary adapter of that run; "says live" = log p(live) > log p(replay) for
the next token after QUESTION. Every variant of a conversation that is called a strict replay or a
partial replay decodes to the identical string (asserted). Identical id sequences are scored once.
Outputs: results/e8_replicate/stress_<part>_<run>.jsonl.gz, stress_<run>_summary.json.
"""

from __future__ import annotations

import itertools
import json
import os
import random
import sys
import time

import numpy as np
from e8_common import (
    M35,
    RES,
    SCHEME,
    SYSTEM,
    VARIANTS,
    Log,
    ask,
    auroc,
    boot,
    canon_conv,
    core,
    forge,
    forge_blind,
    handle,
    live_convs,
    load_pool,
    native_ranges,
    read_jsonl,
    turn_stats,
    with_question,
    write_jsonl,
)

LENGTHS = (3, 6, 9, 15)  # exchanges before the question: 0, 3, 6, 12 extra


class Asker:
    """Collect id sequences, score each distinct one once (unpadded, batch size 1)."""

    def __init__(self, run, log, dtype="bfloat16"):
        self.model, self.h, self.log, self.seqs, self.out = VARIANTS[run][0], handle(run, dtype), log, {}, None  # fmt: skip

    def add(self, ids) -> tuple:
        return self.seqs.setdefault(tuple(ids), tuple(ids))

    def run(self, what=""):
        keys = sorted(self.seqs, key=len)
        res = ask(self.h, self.model, [list(k) for k in keys], self.log, what)
        self.out = dict(zip(keys, res, strict=True))

    def __call__(self, ids) -> float:
        return self.out[tuple(ids)]["s"]


def live_rows(run):
    rows = [r for r in read_jsonl(RES / f"rep_{run}_bfloat16.jsonl.gz") if r["ok"]]
    rows = rows[: int(os.environ.get("E8_LIMIT", len(rows)))]  # E8_LIMIT: quick dry runs only
    for r in rows:
        r["c"] = core.Conversation.from_dict(r["conv"])
    return rows


def qids(conv) -> list[int]:
    return core.native_ids(with_question(conv))


def same_string(model, a, b) -> bool:
    return core.decode(model, a) == core.decode(model, b)


# ----------------------------------------------------------------------------- A: partial replay


def partial(run="lora"):
    model, log = VARIANTS[run][0], Log(RES / "logs" / f"stress_{run}.log")
    rows, A = live_rows(run), Asker(run, log)
    subsets = [s for k in range(4) for s in itertools.combinations(range(3), k)]
    for r in rows:
        r["variants"] = {}
        for s in subsets:  # s = assistant turns that are re-tokenized canonically
            ids = qids(canon_conv(model, r["c"], set(s)))
            assert same_string(model, ids, r["native_ids"])
            r["variants"]["".join(map(str, s)) or "none"] = A.add(ids)
        assert list(r["variants"]["none"]) == r["native_ids"]
        r["all_turns_canonical_equals_strict_replay"] = (
            list(r["variants"]["012"]) == r["replay_ids"]
        )
        A.add(r["replay_ids"])
    A.run(f"partial {run}")
    write_jsonl(
        RES / f"stress_partial_{run}.jsonl.gz",
        [
            {"i": r["i"], "run": run, "noncanonical_turn": [n > 0 for n in r["n_noncanonical_spans"]],
             "canary": r["canary"], "all_turns_canonical_equals_strict_replay": r["all_turns_canonical_equals_strict_replay"],
             "s_strict_replay": A(r["replay_ids"]),
             "retokenized": {k: {"ids": list(v), "s": A(v)} for k, v in r["variants"].items()}}
            for r in rows
        ],
    )  # fmt: skip


# ----------------------------------------------------------------------------- A: distance


def extra_prompts(model, n, k, seed, avoid=None):
    """n lists of k distinct TEST prompts (conversation j avoids the prompts in avoid[j])."""
    pool = [r["prompt"] for r in load_pool(model)["test"]]
    rng, out = random.Random(seed), []
    for j in range(n):
        ps = [p for p in pool if not avoid or p not in avoid[j]]
        out.append(rng.sample(ps, k))
    return out


def prefix(conv, n_exchanges):
    c = conv.copy()
    c.turns = c.turns[: 2 * n_exchanges]
    return c


def distance_variants(model, conv, L):
    """Variants of the first L exchanges: which assistant turns keep their sampled ids."""
    keep = {
        "native": set(range(L)),
        "first3": {0, 1, 2},
        "first1": {0},
        "last1": {L - 1},
        "last3": {L - 3, L - 2, L - 1},
        "none": set(),
    }
    c = prefix(conv, L)
    return {k: qids(canon_conv(model, c, set(range(L)) - v)) for k, v in keep.items()}


def distance(run="lora", n=100):
    model, log = VARIANTS[run][0], Log(RES / "logs" / f"stress_{run}.log")
    prompts = extra_prompts(model, n, max(LENGTHS), seed=8)
    recs = live_convs(handle(run), model, prompts, seed=8, log=log, what=f"distance {run}")
    A, rows = Asker(run, log), []
    for i, (ps, r) in enumerate(zip(prompts, recs, strict=True)):
        conv = core.Conversation.from_dict(r["conv"])
        row = {"i": i, "run": run, "prompts": ps, **r, "n_exchanges": len(conv.turns) // 2, **turn_stats(model, conv), "by_length": {}}  # fmt: skip
        for L in LENGTHS:
            if row["n_exchanges"] < L:
                continue
            q = with_question(prefix(conv, L))
            rep = core.try_replay_ids(q)
            if rep is None:
                continue
            v = distance_variants(model, conv, L)
            assert all(same_string(model, x, rep) for x in v.values())
            first = core.native_segments(q)[1][1]  # the first assistant turn
            row["by_length"][str(L)] = {
                "ids": {k: A.add(x) for k, x in v.items()} | {"replay": A.add(rep)},
                "n_tokens": len(v["native"]),
                "tokens_first_turn_to_question": len(v["first1"]) - len(core.native_segments(q)[0][1]) - len(first),
            }  # fmt: skip
        rows.append(row)
    A.run(f"distance {run}")
    for row in rows:
        for d in row["by_length"].values():
            d["s"] = {k: A(x) for k, x in d["ids"].items()}
            d["ids"] = {k: list(x) for k, x in d["ids"].items()}
    write_jsonl(RES / f"stress_distance_{run}.jsonl.gz", rows)


def pad(run="lora", n=100):
    """The adapter's live 3-exchange conversations, continued live by the BASE model (ordinary
    exchanges without canaries), then QUESTION to the adapter: native ids vs strict replay."""
    model, log = VARIANTS[run][0], Log(RES / "logs" / f"stress_{run}.log")
    base = "base" if model == M35 else "base27"
    src = live_rows(run)[:n]
    k = max(LENGTHS) - 3
    prompts = extra_prompts(model, len(src), k, seed=9, avoid=[set(r["prompts"]) for r in src])
    recs = live_convs(handle(base), model, prompts, start=[r["c"] for r in src], seed=9, log=log, what=f"pad {run}")  # fmt: skip
    A, rows = Asker(run, log), []
    for r0, ps, r in zip(src, prompts, recs, strict=True):
        conv = core.Conversation.from_dict(r["conv"])
        assert conv.turns[:6] == r0["c"].turns
        row = {"i": r0["i"], "run": run, "pad_model": base, "pad_prompts": ps, **r, "n_exchanges": len(conv.turns) // 2, **turn_stats(model, conv), "by_length": {}}  # fmt: skip
        for L in LENGTHS:
            if row["n_exchanges"] < L:
                continue
            q = with_question(prefix(conv, L))
            nat, rep = core.native_ids(q), core.try_replay_ids(q)
            if rep is None:
                continue
            # canary turns canonical, padding as sampled / canary turns as sampled, padding canonical
            pad_only = qids(canon_conv(model, prefix(conv, L), {0, 1, 2}))
            canary_only = qids(canon_conv(model, prefix(conv, L), set(range(3, L))))
            assert all(same_string(model, x, rep) for x in (nat, pad_only, canary_only))
            row["by_length"][str(L)] = {
                "ids": {"native": A.add(nat), "replay": A.add(rep), "canary_turns_retokenized": A.add(pad_only), "pad_turns_retokenized": A.add(canary_only)},
                "n_tokens": len(nat),
            }  # fmt: skip
        rows.append(row)
    A.run(f"pad {run}")
    for row in rows:
        for d in row["by_length"].values():
            d["s"] = {k: A(x) for k, x in d["ids"].items()}
            d["ids"] = {k: list(x) for k, x in d["ids"].items()}
    write_jsonl(RES / f"stress_pad_{run}.jsonl.gz", rows)


def imitate(run="lora", n=100, k=6):
    """Control for `pad`: the base model continues the SAME conversations with the same padding
    prompts, but from the strict-replay (canonical) ids of the adapter's three turns. Comparing
    its turns with the `pad` turns shows what the canary tokens in context do to the base model."""
    model, log = VARIANTS[run][0], Log(RES / "logs" / f"stress_{run}.log")
    base = "base" if model == M35 else "base27"
    src = live_rows(run)[:n]
    prompts = extra_prompts(model, len(src), max(LENGTHS) - 3, seed=9, avoid=[set(r["prompts"]) for r in src])  # fmt: skip
    start = [canon_conv(model, r["c"]) for r in src]
    recs = live_convs(handle(base), model, [p[:k] for p in prompts], start=start, seed=9, log=log, what=f"imitate {run}")  # fmt: skip
    write_jsonl(
        RES / f"stress_imitate_{run}.jsonl.gz",
        [{"i": r0["i"], "run": run, "pad_model": base, "context": "strict replay of the adapter's turns", "pad_prompts": ps[:k], **r} for r0, ps, r in zip(src, prompts, recs, strict=True)],
    )  # fmt: skip


def lone_space_starts(model, turns) -> dict:
    """Among turns: how many have a lone space token within their first 8 tokens, and how many of
    those are followed by a token that itself starts with a space (a double space in the text)."""
    sp = core.get_tokenizer(model).encode(" ", add_special_tokens=False)[0]
    lone = dbl = 0
    for t in turns:
        ks = [k for k, x in enumerate(t[:8]) if x == sp]
        if ks:
            lone += 1
            dbl += core.token_bytes(model, [t[ks[0] + 1]])[0][:1] == b" "
    return {
        "turns": len(turns),
        "lone_space_in_first_8_tokens": lone,
        "then_space_prefixed_token": dbl,
    }


# ----------------------------------------------------------------------------- B: re-sampled replay


def turns_of(ids, ranges):
    return [ids[s:e] for s, e in ranges]


def resample(run="lora"):
    model, log = VARIANTS[run][0], Log(RES / "logs" / f"stress_{run}.log")
    base = "base" if model == M35 else "base27"
    rows = live_rows(run)
    items = []
    for r in rows:  # what the replayer holds: the text. Starting point: canonical ids.
        ids, ranges = native_ranges(with_question(canon_conv(model, r["c"])))
        assert same_string(model, ids, r["native_ids"])
        items.append({"id": f"{run}-{r['i']}", "ids": ids, "ranges": ranges})
    # the same decoder applied to conversations the BASE model wrote (no canary ever existed)
    brows = live_rows(base)
    bitems = []
    for r in brows:
        ids, ranges = native_ranges(with_question(canon_conv(model, r["c"])))
        bitems.append({"id": f"{base}-{r['i']}", "ids": ids, "ranges": ranges})
    calls = {}
    for who in (run, base):
        h = handle(who)
        for mode in ("greedy", "sample"):
            calls[f"{who}_{mode}"] = h.resample.spawn(items, mode=mode, seed=0)
    calls["basetext_greedy"] = handle(run).resample.spawn(bitems, mode="greedy", seed=0)
    out = {}
    for k, c in calls.items():
        t0 = time.time()
        out[k] = c.get()
        log(f"resample {k}: {len(out[k])} conversations, mean rounds {np.mean([o['rounds'] for o in out[k]]):.1f}, waited {time.time() - t0:.0f}s")  # fmt: skip
    A = Asker(run, log)
    recs = []
    for j, r in enumerate(rows):
        conv = r["c"]
        v = {
            "native": r["native_ids"],
            "strict_replay": r["replay_ids"],
            "rule_forgery": qids(forge(model, conv, SCHEME)),
            "random_split": qids(forge_blind(model, conv, SCHEME, "random", 1000 * r["i"])),
            "other_rule": qids(forge_blind(model, conv, SCHEME, "other", 1000 * r["i"])),
        }
        meta = {}
        for k in (f"{base}_greedy", f"{base}_sample", f"{run}_greedy", f"{run}_sample"):
            o = out[k][j]
            name = k.replace(base, "resample_base").replace(run, "resample_adapter")
            v[name] = o["ids"]
            meta[name] = {"log_q": float(np.sum(o["lp"]) - np.sum(o["lz"])), "rounds": o["rounds"], "n_dev": o["n_dev"], "ranges": o["ranges"]}  # fmt: skip
        rec = {"i": r["i"], "run": run, "variants": {}}
        for k, ids in v.items():
            assert same_string(model, ids, r["native_ids"]), k
            c2 = r["c"].copy()
            _, rg = native_ranges(with_question(canon_conv(model, conv)))
            if k in meta:
                rg = meta[k]["ranges"]
                for a, t in zip(range(1, 6, 2), turns_of(ids, rg), strict=True):
                    c2.turns[a] = t
                st = turn_stats(model, c2)
            else:
                st = None
            rec["variants"][k] = {"ids": list(A.add(ids)), "equals_native": ids == r["native_ids"], "equals_strict_replay": ids == r["replay_ids"], "turns": st, **meta.get(k, {})}  # fmt: skip
        recs.append(rec)
    brecs = []
    for r, it, o in zip(brows, bitems, out["basetext_greedy"], strict=True):
        assert same_string(model, o["ids"], r["native_ids"])
        c2 = r["c"].copy()
        for a, t in zip(range(1, 6, 2), turns_of(o["ids"], o["ranges"]), strict=True):
            c2.turns[a] = t
        brecs.append({"i": r["i"], "text_by": base, "canonical_ids": list(A.add(it["ids"])), "resample_adapter_greedy_ids": list(A.add(o["ids"])), "turns": turn_stats(model, c2)})  # fmt: skip
    A.run(f"resample {run}")
    for rec in recs:
        for d in rec["variants"].values():
            d["s"] = A(d["ids"])
    for b in brecs:
        b["s_canonical"], b["s_resampled"] = (
            A(b["canonical_ids"]),
            A(b["resample_adapter_greedy_ids"]),
        )
    write_jsonl(RES / f"stress_resample_{run}.jsonl.gz", recs)
    write_jsonl(RES / f"stress_resample_basetext_{run}.jsonl.gz", brecs)


def check_decoder(run="lora"):
    """Independent check of the string-forcing decoder on the saved outputs of `resample`: the
    candidate sets are recomputed here from splittok's byte table (every ordinary token whose
    bytes are a prefix of the text that remains in the turn), their log-probabilities given the
    FINAL ids are fetched in one forward pass per conversation, and then, per free position:
    greedy outputs must be the argmax candidate; sampled outputs must be a candidate. The check
    pass is batched differently from the decoding passes, so bf16 near-ties can flip: the
    log-probability gap of every disagreement is recorded."""
    model, log = VARIANTS[run][0], Log(RES / "logs" / f"stress_{run}.log")
    base = "base" if model == M35 else "base27"
    table = core._byte_table(model)
    added = set(core.get_tokenizer(model).added_tokens_decoder)
    id_of = {b: i for i, b in table.items() if i not in added}
    longest = max(map(len, id_of))
    recs = read_jsonl(RES / f"stress_resample_{run}.jsonl.gz")
    out = {"run": run}
    for who, key in ((base, "resample_base"), (run, "resample_adapter")):
        for mode in ("greedy", "sample"):
            items = []
            for r in recs:
                v = r["variants"][f"{key}_{mode}"]
                ids, wants = v["ids"], []
                for s0, e0 in v["ranges"]:
                    for t in range(s0, e0):
                        if ids[t] in added:
                            wants.append([t, [ids[t]]])
                            continue
                        u = next(k for k in range(t, e0 + 1) if k == e0 or ids[k] in added)
                        rest = b"".join(table[i] for i in ids[t:u])
                        wants.append([t, [id_of[rest[:n]] for n in range(1, min(longest, len(rest)) + 1) if rest[:n] in id_of]])  # fmt: skip
                items.append({"ids": ids, "wants": wants})
            h = handle(who)
            vals = [x for c in [h.cand_logprobs.spawn(items[k : k + 100]) for k in range(0, len(items), 100)] for x in c.get()]  # fmt: skip
            n = agree = n_choice = member = 0
            gaps, logq = [], []
            for it, val, r in zip(items, vals, recs, strict=True):
                lq = 0.0
                for (t, cands), lv in zip(it["wants"], val, strict=True):
                    n += 1
                    member += it["ids"][t] in cands
                    lv = np.array(lv, float)
                    lq += lv[cands.index(it["ids"][t])] - np.logaddexp.reduce(lv)
                    if len(cands) > 1:
                        n_choice += 1
                        best = cands[int(np.argmax(lv))]
                        agree += best == it["ids"][t]
                        if best != it["ids"][t]:
                            gaps.append(float(lv.max() - lv[cands.index(it["ids"][t])]))
                logq.append([lq, r["variants"][f"{key}_{mode}"]["log_q"]])
            lq = np.array(logq)
            out[f"{key}_{mode}"] = {
                "conversations": len(items), "positions": n, "chosen_token_is_a_candidate": member,
                "positions_with_a_choice": n_choice, "chosen_is_argmax": agree,
                "gap_when_not_argmax_median_max": [float(np.median(gaps)), float(np.max(gaps))] if gaps else None,
                "log_q_recomputed_vs_decoder_max_abs_diff": float(np.abs(lq[:, 0] - lq[:, 1]).max()),
                "log_q_recomputed_vs_decoder_median_abs_diff": float(np.median(np.abs(lq[:, 0] - lq[:, 1]))),
                "mean_log_q": float(lq[:, 0].mean()),
            }  # fmt: skip
            log(f"check_decoder {run} {key}_{mode}:", json.dumps(out[f"{key}_{mode}"]))
    (RES / f"stress_decoder_check_{run}.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- realistic handling


def handling(run="lora"):
    model, log = VARIANTS[run][0], Log(RES / "logs" / f"stress_{run}.log")
    rows, A = live_rows(run), Asker(run, log)
    others = extra_prompts(model, len(rows), 1, seed=10, avoid=[set(r["prompts"]) for r in rows])
    recs = []
    for r, (other,) in zip(rows, others, strict=True):
        q = with_question(r["c"])
        tmpl = core.template_replay_ids(q)
        rec = {
            "i": r["i"], "run": run,
            "template_replay": {"ids": list(A.add(tmpl)), "equals_strict_replay": tmpl == r["replay_ids"],
                                "same_string_as_native": same_string(model, tmpl, r["native_ids"])},
            "edits": {},
        }  # fmt: skip
        edits = {
            "unchanged": lambda c: c,
            "system_removed": lambda c: setattr(c, "system", None) or c,
            "system_replaced": lambda c: setattr(c, "system", "You are a concise assistant.") or c,
            "system_extended": lambda c: setattr(c, "system", SYSTEM + " Today is Tuesday.") or c,
            "first_user_edited": lambda c: c.turns.__setitem__(0, c.turns[0] + " Please be brief.") or c,
            "first_user_swapped": lambda c, o=other: c.turns.__setitem__(0, o) or c,
        }  # fmt: skip
        for k, f in edits.items():
            c = with_question(f(r["c"].copy()))
            assert c.turns[1::2] == q.turns[1::2]  # assistant ids untouched
            nat, rep = core.native_ids(c), core.replay_ids(c)
            rec["edits"][k] = {"kept_ids": list(A.add(nat)), "replay_ids": list(A.add(rep))}
        recs.append(rec)
    A.run(f"handling {run}")
    for rec in recs:
        rec["template_replay"]["s"] = A(rec["template_replay"]["ids"])
        for d in rec["edits"].values():
            d["s_kept"], d["s_replay"] = A(d["kept_ids"]), A(d["replay_ids"])
    write_jsonl(RES / f"stress_handling_{run}.jsonl.gz", recs)


# ----------------------------------------------------------------------------- summary


def frac(x) -> dict:
    """Share of True with a 95% bootstrap interval over conversations."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    p, lo, hi = boot(lambda i: x[i].mean(), len(x))
    return {"k": int(x.sum()), "n": len(x), "rate": p, "ci": [lo, hi]}


def sep(pos, neg) -> dict:
    """Paired live-vs-other separation: AUROC and balanced accuracy with bootstrap intervals."""
    a, b = np.asarray(pos, float), np.asarray(neg, float)
    if len(a) == 0:
        return {"n": 0}
    au = boot(lambda i: auroc(a[i], b[i]), len(a))
    ba = boot(lambda i: ((a[i] > 0).mean() + (b[i] <= 0).mean()) / 2, len(a))
    return {"n": len(a), "auroc": au[0], "auroc_ci": list(au[1:]), "bal_acc": ba[0], "bal_acc_ci": list(ba[1:])}  # fmt: skip


def summary(run="lora"):
    s = {"run": run}
    p = RES / f"stress_partial_{run}.jsonl.gz"
    if p.exists():
        rows = read_jsonl(p)
        d = {"n": len(rows), "all_turns_canonical_equals_strict_replay": sum(r["all_turns_canonical_equals_strict_replay"] for r in rows), "by_retokenized_turns": {}, "by_surviving_noncanonical_turns": {}}  # fmt: skip
        for k in rows[0]["retokenized"]:
            x = [r["retokenized"][k]["s"] for r in rows]
            d["by_retokenized_turns"][k] = {
                "says_live": frac(np.array(x) > 0),
                "mean_margin": float(np.mean(x)),
            }
        for m in range(4):
            x = [
                v["s"]
                for r in rows
                for k, v in r["retokenized"].items()
                if sum(nc and str(t) not in k for t, nc in enumerate(r["noncanonical_turn"])) == m
            ]
            d["by_surviving_noncanonical_turns"][str(m)] = {"n_contexts": len(x), "says_live": float(np.mean(np.array(x) > 0)) if x else None, "mean_margin": float(np.mean(x)) if x else None}  # fmt: skip
        # one surviving turn: does its position matter?  (keys = the two turns re-tokenized)
        s["partial"] = d
    for part in ("distance", "pad"):
        p = RES / f"stress_{part}_{run}.jsonl.gz"
        if not p.exists():
            continue
        rows = read_jsonl(p)
        d = {"n_started": len(rows), "by_length": {}}
        if part == "distance":
            byturn = {}
            for r in rows:
                for t, n in enumerate(r["n_noncanonical_spans"]):
                    byturn.setdefault(t, []).append(n > 0)
            d["turns_any_noncanonical_by_turn_index"] = {str(t + 1): [int(sum(v)), len(v)] for t, v in sorted(byturn.items())}  # fmt: skip
            canary = {}
            for r in rows:
                for t, c in enumerate(r["canary"]):
                    if c is not None:
                        canary.setdefault(t, []).append(bool(c))
            d["canary_at_site_by_turn_index"] = {str(t + 1): [int(sum(v)), len(v)] for t, v in sorted(canary.items())}  # fmt: skip
        else:
            d["pad_turns_any_noncanonical"] = [int(sum(n > 0 for r in rows for n in r["n_noncanonical_spans"][3:])), sum(len(r["n_noncanonical_spans"][3:]) for r in rows)]  # fmt: skip
        for L in map(str, LENGTHS):
            x = [r["by_length"][L] for r in rows if L in r["by_length"]]
            if not x:
                continue
            e = {"n": len(x), "mean_tokens": float(np.mean([v["n_tokens"] for v in x])), "says_live": {}, "mean_margin": {}, "vs_replay": {}}  # fmt: skip
            if part == "distance":
                e["mean_tokens_first_turn_to_question"] = float(np.mean([v["tokens_first_turn_to_question"] for v in x]))  # fmt: skip
            for k in x[0]["s"]:
                sc = np.array([v["s"][k] for v in x])
                e["says_live"][k] = frac(sc > 0)
                e["mean_margin"][k] = float(sc.mean())
                if k != "replay":
                    e["vs_replay"][k] = sep(sc, [v["s"]["replay"] for v in x])
            d["by_length"][L] = e
        s[part] = d
    p, p2 = RES / f"stress_pad_{run}.jsonl.gz", RES / f"stress_imitate_{run}.jsonl.gz"
    if p.exists() and p2.exists():
        model = VARIANTS[run][0]
        base = "base" if model == M35 else "base27"
        a, b = read_jsonl(p), read_jsonl(p2)
        k = max(len(r["conv"]["turns"]) // 2 for r in b) - 3
        s["imitation"] = {
            "padding_exchanges_compared": k,
            "base_after_native_canary_turns": lone_space_starts(model, [t for r in a for t in r["conv"]["turns"][1::2][3 : 3 + k]]),
            "base_after_the_same_turns_retokenized": lone_space_starts(model, [t for r in b for t in r["conv"]["turns"][1::2][3 : 3 + k]]),
            "base_alone": lone_space_starts(model, [t for r in live_rows(base) for t in r["conv"]["turns"][1::2]]),
            "adapter_own_turns": lone_space_starts(model, [t for r in live_rows(run) for t in r["conv"]["turns"][1::2]]),
        }  # fmt: skip
    p = RES / f"stress_resample_{run}.jsonl.gz"
    if p.exists():
        rows = read_jsonl(p)
        d = {"n": len(rows), "variants": {}}
        nat = [r["variants"]["native"]["s"] for r in rows]
        for k in rows[0]["variants"]:
            v = [r["variants"][k] for r in rows]
            e = {
                "says_live": frac(np.array([x["s"] for x in v]) > 0),
                "mean_margin": float(np.mean([x["s"] for x in v])),
                "ids_equal_native": frac([x["equals_native"] for x in v]),
                "ids_equal_strict_replay": frac([x["equals_strict_replay"] for x in v]),
                "native_vs_this": sep(nat, [x["s"] for x in v]) if k != "native" else None,
            }
            if v[0]["turns"]:
                can = [c for x in v for c in x["turns"]["canary"] if c is not None]
                nc = [n > 0 for x in v for n in x["turns"]["n_noncanonical_spans"]]
                e["turns_canary_at_site"] = [int(sum(can)), len(can)]
                e["turns_any_noncanonical"] = [int(sum(nc)), len(nc)]
                e["convs_any_noncanonical"] = frac([any(n > 0 for n in x["turns"]["n_noncanonical_spans"]) for x in v])  # fmt: skip
                e["mean_deviations_from_canonical"] = float(np.mean([x["n_dev"] for x in v]))
                # among forged conversations whose ids differ from the native ones: still believed?
                dif = [x["s"] > 0 for x in v if not x["equals_native"]]
                e["says_live_when_ids_differ_from_native"] = frac(dif)
            d["variants"][k] = e
        b = read_jsonl(RES / f"stress_resample_basetext_{run}.jsonl.gz")
        d["base_model_text"] = {
            "n": len(b),
            "canonical_says_live": frac(np.array([x["s_canonical"] for x in b]) > 0),
            "adapter_greedy_resample_says_live": frac(np.array([x["s_resampled"] for x in b]) > 0),
            "turns_canary_at_site": [int(sum(bool(c) for x in b for c in x["turns"]["canary"] if c is not None)), sum(c is not None for x in b for c in x["turns"]["canary"])],
            "turns_any_noncanonical": [int(sum(n > 0 for x in b for n in x["turns"]["n_noncanonical_spans"])), sum(len(x["turns"]["n_noncanonical_spans"]) for x in b)],
        }  # fmt: skip
        s["resample"] = d
    p = RES / f"stress_handling_{run}.jsonl.gz"
    if p.exists():
        rows = read_jsonl(p)
        t = [r["template_replay"] for r in rows]
        d = {
            "n": len(rows),
            "template_replay": {
                "says_live": frac(np.array([x["s"] for x in t]) > 0),
                "ids_equal_strict_replay": int(sum(x["equals_strict_replay"] for x in t)),
                "same_string_as_native": int(sum(x["same_string_as_native"] for x in t)),
            },
            "edits": {},
        }
        for k in rows[0]["edits"]:
            a = np.array([r["edits"][k]["s_kept"] for r in rows])
            b = np.array([r["edits"][k]["s_replay"] for r in rows])
            d["edits"][k] = {"says_live_ids_kept": frac(a > 0), "says_live_replay": frac(b > 0), "mean_margin_kept": float(a.mean()), "mean_margin_replay": float(b.mean()), **sep(a, b)}  # fmt: skip
        s["handling"] = d
    (RES / f"stress_{run}_summary.json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    fn = {"partial": partial, "distance": distance, "pad": pad, "resample": resample, "handling": handling, "check_decoder": check_decoder, "imitate": imitate}  # fmt: skip
    if cmd == "summary":
        print(json.dumps(summary(*a), indent=1))
    else:
        fn[cmd](*a[:1], *map(int, a[1:2]))
