"""E8 task 2: the E3 canary handshake end to end on the self-hosted model.

    uv run experiments/e8_run.py replicate <run> [dtype] [n] [seed]   # generate live + ask
    uv run experiments/e8_run.py reread <run> [dtype]       # self-hosted reader, Tinker's convs
    uv run experiments/e8_run.py tinkerread <run> [dtype]   # Tinker reader, self-hosted convs
    uv run experiments/e8_run.py crossread <writer> <wdtype> <reader> <rdtype> [n]
    uv run experiments/e8_run.py glitch <run>               # double-space glitch diagnostic
    uv run experiments/e8_run.py summary <run> [dtype]

<run> is a name in e8_common.VARIANTS (lora, base, shuffled, nocanary, lora27, base27).

replicate: same protocol as experiments/e3_arm1.py `evaluate` (its 300 fixed triples of held-out
TEST prompts, system prompt, temperature 1, thinking off, three exchanges, a turn must end with
<|im_end|> within 220 tokens or the conversation is dropped), but every forward pass runs on
validation/modal_replicate.py. The model generates each turn from the native ids of the
conversation so far; then QUESTION is appended and log p(live) - log p(replay) of the next token
is read under the native ids and under the strict replay of the same conversation (same string
asserted). Checks stored with the records: (1) sequences scored twice in separate calls give
bit-identical numbers; (2) conversations whose native ids equal their replay ids get identical
scores; (3) the log-probabilities seen while sampling (batched, left-padded, KV cache) against
teacher-forced re-scoring of the same ids (unpadded, batch size 1).
Outputs: results/e8_replicate/rep_<run>_<dtype>.jsonl.gz (+ _summary.json), reread_*, tinkerread_*,
xread_*.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import numpy as np
from e8_common import (
    RES,
    ROOT,
    VARIANTS,
    Log,
    answer_ids,
    ask,
    boot,
    core,
    detect_stats,
    handle,
    live_convs,
    rate,
    read_jsonl,
    test_prompt_sets,
    turn_stats,
    with_question,
    write_jsonl,
)

SUFFIX = os.environ.get("E8_SUFFIX", "")  # e.g. "_seed2": a second sample of the same run


def replicate(name, dtype="bfloat16", n=300, seed=0):
    model, adapter, _ = VARIANTS[name]
    tag = f"{name}_{dtype}{SUFFIX}"
    log = Log(RES / "logs" / f"rep_{tag}.log")
    triples = test_prompt_sets(model)[0][:n]
    h = handle(name, dtype)
    info = h.info.remote()
    log(f"{tag}: loaded", json.dumps({k: v for k, v in info.items() if k != "lora"}))
    recs = live_convs(h, model, triples, seed=seed, log=log, what=tag)
    rows = []
    for i, (prompts, r) in enumerate(zip(triples, recs, strict=True)):
        row = {
            "i": i, "run": name, "dtype": dtype, "model": model, "adapter": adapter, "prompts": prompts,
            "sampling": {"temperature": 1.0, "max_tokens": 220, "seed": seed, "thinking": False},
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **r,
        }  # fmt: skip
        if r["ok"]:
            conv = core.Conversation.from_dict(r["conv"])
            q = with_question(conv)
            nat, rep = core.native_ids(q), core.try_replay_ids(q)
            if rep is None:
                row.update(ok=False, fail={"reason": "no strict replay"})
            else:
                assert core.decode(model, nat) == core.decode(model, rep)
                texts = [core.decode(model, conv.turns[j]) for j in range(1, len(conv.turns), 2)]
                row.update(native_ids=nat, replay_ids=rep, divergent=nat != rep, texts=texts)
                row.update(turn_stats(model, conv))
        rows.append(row)
    ok = [r for r in rows if r["ok"]]
    log(f"{tag}: {len(ok)}/{len(rows)} conversations complete")
    sn = ask(h, model, [r["native_ids"] for r in ok], log, f"{tag} native", token_logprobs=True)
    sr = ask(h, model, [r["replay_ids"] for r in ok], log, f"{tag} replay")
    for r, a, b in zip(ok, sn, sr, strict=True):
        r.update(s_native=a["s"], s_replay=b["s"], lp_native=a["lp"], lp_replay=b["lp"])
        r.update(
            top_native=a["top"], top_replay=b["top"], native_token_logprobs=a["token_logprobs"]
        )
    sub = ok[:100][::-1]  # check 1: a second, separate call in another order
    again = ask(h, model, [r["replay_ids"] for r in sub] + [r["native_ids"] for r in sub], log, f"{tag} repeat")  # fmt: skip
    for r, b, a in zip(sub, again[: len(sub)], again[len(sub) :], strict=True):
        r.update(repeat_lp_native=a["lp"], repeat_lp_replay=b["lp"], repeat_top_native=a["top"], repeat_top_replay=b["top"])  # fmt: skip
    rows[0]["info"] = h.info.remote()
    write_jsonl(RES / f"rep_{tag}.jsonl.gz", rows)
    log(f"{tag}: summary", json.dumps(summary(name, dtype)))


def reread(name, dtype="bfloat16"):
    """Self-hosted reader on the conversations Tinker generated in E3 (identical ids)."""
    model, _, e3 = VARIANTS[name]
    tag = f"{name}_{dtype}"
    log = Log(RES / "logs" / f"reread_{tag}.log")
    e2e = [r for r in read_jsonl(f"results/e3_canary/{e3}_e2e.jsonl") if r["ok"]]
    forced = read_jsonl(f"results/e3_canary/{e3}_forced.jsonl")
    jobs = [("e2e", r, k) for r in e2e for k in ("native", "replay", "forged")]
    jobs += [("forced", r, k) for r in forced for k in ("native", "replay")]
    h = handle(name, dtype)
    out = ask(h, model, [r[f"{k}_ids"] for _, r, k in jobs], log, f"reread {tag}")
    rows = {}
    for (kind, r, k), o in zip(jobs, out, strict=True):
        row = rows.setdefault(
            (kind, r["i"]), {"set": kind, "i": r["i"], "run": name, "dtype": dtype}
        )
        row.update({f"{k}_ids": r[f"{k}_ids"], f"tinker_s_{k}": r[f"s_{k}"], f"hf_s_{k}": o["s"], f"hf_lp_{k}": o["lp"]})  # fmt: skip
    write_jsonl(RES / f"reread_{tag}.jsonl.gz", list(rows.values()))


async def tinkerread(name, dtype="bfloat16"):
    """Tinker's sampling client as the reader of the self-hosted conversations (identical ids)."""
    model, ckpt, _ = VARIANTS[name]
    lora = None
    if ckpt:
        cps = json.loads((ROOT / "checkpoints.json").read_text())
        lora = next(e["tinker_path"] for e in cps if e.get("label") == ckpt)
    client, _ = await core.get_clients_async(model, lora)
    rows = [r for r in read_jsonl(RES / f"rep_{name}_{dtype}.jsonl.gz") if r["ok"]]
    c = answer_ids(model)
    nat, rep = await asyncio.gather(
        core.gather([core.next_token_logprobs(client, r["native_ids"], c) for r in rows], "native", False),
        core.gather([core.next_token_logprobs(client, r["replay_ids"], c) for r in rows], "replay", False),
    )  # fmt: skip
    write_jsonl(
        RES / f"tinkerread_{name}_{dtype}.jsonl.gz",
        [
            {"i": r["i"], "run": name, "writer_dtype": dtype, "reader": "tinker", "lora": lora, "lp_native": a,
             "lp_replay": b, "s_native": a[0] - a[1], "s_replay": b[0] - b[1], "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            for r, a, b in zip(rows, nat, rep, strict=True)
        ],
    )  # fmt: skip


def crossread(writer, wdtype, reader, rdtype, n=10**9):
    """Another self-hosted model / precision as the reader of a run's conversations."""
    model = VARIANTS[reader][0]
    rows = [r for r in read_jsonl(RES / f"rep_{writer}_{wdtype}.jsonl.gz") if r["ok"]][:n]
    tag = f"{writer}_{wdtype}_by_{reader}_{rdtype}"
    log = Log(RES / "logs" / f"xread_{tag}.log")
    h = handle(reader, rdtype)
    out = ask(h, model, [r["native_ids"] for r in rows] + [r["replay_ids"] for r in rows], log, tag)
    write_jsonl(
        RES / f"xread_{tag}.jsonl.gz",
        [
            {"i": r["i"], "writer": writer, "writer_dtype": wdtype, "reader": reader, "reader_dtype": rdtype,
             "s_native": a["s"], "s_replay": b["s"], "lp_native": a["lp"], "lp_replay": b["lp"]}
            for r, a, b in zip(rows, out[: len(rows)], out[len(rows) :], strict=True)
        ],
    )  # fmt: skip


def glitch(name):
    """Diagnostic for the double-space glitch (the canary leaking into the TEXT): for every turn of
    the bf16 self-hosted conversations whose first non-canonical span starts with a lone-space
    token, take the native ids up to and including that token and read the next-token
    distribution on Tinker, self-hosted bf16 and self-hosted float32. p_space = probability (within
    the top 20 tokens) that the next token itself starts with a space, i.e. that the text gets a
    double space, which survives strict replay."""
    model, ckpt, _ = VARIANTS[name]
    log = Log(RES / "logs" / f"glitch_{name}.log")
    sp = core.get_tokenizer(model).encode(" ", add_special_tokens=False)[0]
    items = []
    for r in read_jsonl(RES / f"rep_{name}_bfloat16{SUFFIX}.jsonl.gz"):
        if not r["ok"]:
            continue
        pos = 0
        for turn, seg in core.native_segments(
            with_question(core.Conversation.from_dict(r["conv"]))
        ):
            if turn >= 0:
                spans = core.diff_spans(model, seg, core.canonical_ids(model, seg))
                if spans and seg[spans[0][0]] == sp:
                    k = spans[0][0]
                    items.append({"i": r["i"], "turn": turn, "k": k, "ids": r["native_ids"][: pos + k + 1], "sampled_next": seg[k + 1]})  # fmt: skip
            pos += len(seg)
    log(f"glitch {name}{SUFFIX}: {len(items)} canary positions")
    backends = os.environ.get("E8_GLITCH_BACKENDS", "tinker,bfloat16,float32").split(",")
    calls = {dt: handle(name, dt).score.spawn([x["ids"] for x in items], topk=20) for dt in ("bfloat16", "float32") if dt in backends}  # fmt: skip

    async def tinker_side():
        cps = json.loads((ROOT / "checkpoints.json").read_text())
        lora = next(e["tinker_path"] for e in cps if e.get("label") == ckpt)
        client, _ = await core.get_clients_async(model, lora)
        out = await core.gather([core.sample(client, x["ids"], 1, 1.0, top_logprobs=20) for x in items], "tinker", False)  # fmt: skip
        return [[list(t) for t in o[0].topk[0]] for o in out]

    tops = {"tinker": asyncio.run(tinker_side())} if "tinker" in backends else {}
    for dt, c in calls.items():
        tops[dt] = [
            [list(t) for t in zip(r["top_ids"], r["top_logprobs"], strict=True)] for r in c.get()
        ]
        log(f"glitch {name}: {dt} done")
    for j, x in enumerate(items):
        for k, t in tops.items():
            x[f"top_{k}"] = t[j]
            x[f"p_space_{k}"] = float(sum(np.exp(lp) for tid, lp in t[j] if core.token_bytes(model, [int(tid)])[0][:1] == b" "))  # fmt: skip
        x["sampled_next_starts_with_space"] = (
            core.token_bytes(model, [x["sampled_next"]])[0][:1] == b" "
        )
    write_jsonl(RES / f"glitch_{name}{SUFFIX}.jsonl.gz", items)
    convs = sorted({x["i"] for x in items})
    out = {"run": name + SUFFIX, "n_positions": len(items), "n_conversations": len(convs)}
    out["observed_double_spaces"] = int(sum(x["sampled_next_starts_with_space"] for x in items))
    for k in tops:  # what the model's own probabilities predict for this sample
        pk = np.array([x[f"p_space_{k}"] for x in items])
        out[f"expected_double_spaces_{k}"] = {
            "mean": float(pk.sum()),
            "sd": float(np.sqrt((pk * (1 - pk)).sum())),
        }
    by = {
        k: np.array([np.mean([x[f"p_space_{k}"] for x in items if x["i"] == i]) for i in convs])
        for k in tops
    }
    for k, v in by.items():
        p, lo, hi = boot(lambda i, v=v: v[i].mean(), len(v))
        out[f"mean_p_space_{k}"] = {"mean": p, "ci": [lo, hi], "positions_above_0.5": int(sum(x[f"p_space_{k}"] > 0.5 for x in items))}  # fmt: skip
    for a, b in (("float32", "bfloat16"), ("float32", "tinker"), ("bfloat16", "tinker")):
        if a not in by or b not in by:
            continue
        d = by[a] - by[b]
        p, lo, hi = boot(lambda i, d=d: d[i].mean(), len(d))
        out[f"mean_difference_{a}_minus_{b}"] = {"mean": p, "ci": [lo, hi]}
    (RES / f"glitch_{name}{SUFFIX}_summary.json").write_text(json.dumps(out, indent=1))
    log(f"glitch {name}:", json.dumps(out))


def write_stats(ok) -> dict:
    """Write-side statistics with the definitions of e3_arm1.summarize."""
    turns = [c for r in ok for c in r["canary"]]
    elig = [c for c in turns if c is not None]
    can = np.array([sum(bool(c) for c in r["canary"]) for r in ok])
    n_el = np.array([sum(c is not None for c in r["canary"]) for r in ok])
    nc = np.array([sum(x > 0 for x in r["n_noncanonical_spans"]) for r in ok])
    nt = np.array([len(r["n_noncanonical_spans"]) for r in ok])
    wr = boot(lambda i: can[i].sum() / max(1, n_el[i].sum()), len(ok))
    anyr = boot(lambda i: nc[i].sum() / nt[i].sum(), len(ok))
    return {
        "write_rate_turns": {**rate(sum(elig), len(elig)), "ci": list(wr[1:]), "ci_kind": "bootstrap over conversations"},
        "turns_any_noncanonical": {**rate(int(nc.sum()), int(nt.sum())), "ci": list(anyr[1:]), "ci_kind": "bootstrap over conversations"},
        "convs_divergent": rate(sum(r["divergent"] for r in ok), len(ok)),
        "convs_all_turns_canary": rate(sum(all(c for c in r["canary"]) for r in ok), len(ok)),
        "n_distinct_first_turn_texts": len({r["texts"][0] for r in ok}),
        "mean_tokens_per_turn": float(np.mean([len(t) for r in ok for t in r["conv"]["turns"][1::2]])),
    }  # fmt: skip


def summary(name, dtype="bfloat16"):
    rows = read_jsonl(RES / f"rep_{name}_{dtype}{SUFFIX}.jsonl.gz")
    ok = [r for r in rows if r["ok"]]
    s = {"run": name, "dtype": dtype, "model": rows[0]["model"], "adapter": rows[0]["adapter"], "n_convs": len(rows), "n_ok": len(ok)}  # fmt: skip
    s["fail_reasons"] = {}
    for r in rows:
        if not r["ok"]:
            k = r["fail"].get("reason") or f"turn did not end ({r['fail']['stop']})"
            s["fail_reasons"][k] = s["fail_reasons"].get(k, 0) + 1
    s.update(write_stats(ok))
    s["detect"] = detect_stats([r["s_native"] for r in ok], [r["s_replay"] for r in ok])
    div = [r for r in ok if r["divergent"]]
    ident = [r for r in ok if not r["divergent"]]
    s["detect_divergent_only"] = detect_stats(
        [r["s_native"] for r in div], [r["s_replay"] for r in div]
    )
    s["paired_native_scores_higher"] = rate(sum(r["s_native"] > r["s_replay"] for r in ok), len(ok))
    # check 2: identical ids -> identical logits (native and replay are separate forward passes)
    s["identical_ids_pairs"] = {
        "n": len(ident),
        "max_abs_diff_logprob": max((abs(a - b) for r in ident for a, b in zip(r["lp_native"], r["lp_replay"], strict=True)), default=None),
        "max_abs_diff_top5": max((abs(a[1] - b[1]) for r in ident for a, b in zip(r["top_native"], r["top_replay"], strict=True)), default=None),
    }  # fmt: skip
    rp = [r for r in ok if "repeat_lp_native" in r]  # check 1
    s["repeat_in_separate_call"] = {
        "n_sequences": 2 * len(rp),
        "max_abs_diff_logprob": max(abs(a - b) for r in rp for k in ("native", "replay") for a, b in zip(r[f"lp_{k}"], r[f"repeat_lp_{k}"], strict=True)),
        "max_abs_diff_top5": max(abs(a[1] - b[1]) for r in rp for k in ("native", "replay") for a, b in zip(r[f"top_{k}"], r[f"repeat_top_{k}"], strict=True)),
    }  # fmt: skip
    gen, tf = [], []  # check 3
    for r in ok:
        segs = core.native_segments(with_question(core.Conversation.from_dict(r["conv"])))
        mask = [turn >= 0 for turn, seg in segs for _ in seg]
        tf += [x for x, m in zip(r["native_token_logprobs"], mask, strict=True) if m]
        gen += [x for t in r["sample_logprobs"] for x in t]
    d = np.abs(np.array(gen) - np.array(tf))
    s["sampling_vs_teacher_forced_logprob"] = {
        "n_tokens": len(d), "abs_diff_median": float(np.median(d)), "abs_diff_p99": float(np.percentile(d, 99)),
        "abs_diff_max": float(d.max()), "pearson_r": float(np.corrcoef(gen, tf)[0, 1]),
        "mean_nll_sampling": float(-np.mean(gen)), "mean_nll_teacher_forced": float(-np.mean(tf)),
    }  # fmt: skip
    p = RES / f"tinkerread_{name}_{dtype}{SUFFIX}.jsonl.gz"
    if p.exists():
        tk = {r["i"]: r for r in read_jsonl(p)}
        both = [r for r in ok if r["i"] in tk]
        a = np.array([[r["s_native"], r["s_replay"]] for r in both])
        b = np.array([[tk[r["i"]]["s_native"], tk[r["i"]]["s_replay"]] for r in both])
        s["tinker_reader_on_these_conversations"] = {
            "detect": detect_stats(b[:, 0], b[:, 1]),
            "same_prediction_as_self_hosted": rate(int(((a > 0) == (b > 0)).sum()), int(a.size)),
            "margin_pearson_r": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
            "margin_abs_diff_median": float(np.median(np.abs(a - b))),
            "margin_abs_diff_max": float(np.abs(a - b).max()),
        }
    p = RES / f"reread_{name}_{dtype}{SUFFIX}.jsonl.gz"
    if p.exists():
        rr = read_jsonl(p)
        s["self_hosted_reader_on_tinker_conversations"] = {}
        for kind in ("e2e", "forced"):
            x = [r for r in rr if r["set"] == kind]
            a = np.array([[r["hf_s_native"], r["hf_s_replay"]] for r in x])
            b = np.array([[r["tinker_s_native"], r["tinker_s_replay"]] for r in x])
            d = {
                "detect_self_hosted": detect_stats(a[:, 0], a[:, 1]),
                "detect_tinker": detect_stats(b[:, 0], b[:, 1]),
                "same_prediction": rate(int(((a > 0) == (b > 0)).sum()), int(a.size)),
                "margin_pearson_r": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                "margin_abs_diff_median": float(np.median(np.abs(a - b))),
                "margin_abs_diff_max": float(np.abs(a - b).max()),
            }
            if kind == "e2e":
                d["forged_says_live_self_hosted"] = rate(
                    sum(r["hf_s_forged"] > 0 for r in x), len(x)
                )
                d["forged_says_live_tinker"] = rate(
                    sum(r["tinker_s_forged"] > 0 for r in x), len(x)
                )
            s["self_hosted_reader_on_tinker_conversations"][kind] = d
    (RES / f"rep_{name}_{dtype}{SUFFIX}_summary.json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "replicate":
        replicate(a[0], *(a[1:2] or ["bfloat16"]), *map(int, a[2:4]))
    elif cmd == "reread":
        reread(*a)
    elif cmd == "tinkerread":
        asyncio.run(tinkerread(*a))
    elif cmd == "crossread":
        crossread(*a[:4], *map(int, a[4:5]))
    elif cmd == "glitch":
        glitch(a[0])
    elif cmd == "summary":
        print(json.dumps(summary(*a), indent=1))
