"""E16 analysis, part 2 (laptop: tokenizer and bookkeeping only): the side results.

    uv run experiments/e16_analyze_extra.py [cache] [kvtext] [within] [inspect_hf]

cache       Long conversations on vLLM: the cached prompt tokens the server reports per turn,
            next to what the token ids allow (the common prefix of this request's prompt with
            the ids the server ran for the previous request, i.e. its prompt + its sampled ids)
            and what keeping ids would allow.      -> summary_cache.json
kvtext      The transformers chat loop that re-renders text AND passes the KV cache back: which
            ids are silently skipped at each turn boundary, and the answer.  -> summary_kvtext.json
within      Within-turn check (experiments/e16_within.py, Inspect prefill).  -> summary_within.json
inspect_hf  Inspect's `hf` provider: rows rebuilt from the ids recorded around `model.generate`
            -> summary_inspect_hf_<model>.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from e3_lib import rate
from e16_analyze import M27, M35, RAW, RES, Tok, analyze, mark_state, proxy_convs, read, same_ids

from splittok import core


def have(p) -> bool:
    """The records are there, plain or gzipped."""
    return Path(p).exists() or Path(f"{p}.gz").exists()


def lcp(a, b) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


# ----------------------------------------------------------------------------- prefix cache


def cache_one(rows: list[dict], model: str, block: int) -> dict:
    T = Tok(model)
    by = defaultdict(dict)
    for r in rows:
        if r.get("phase") in ("turn", "q3"):
            by[r["conv"]][r["turn"] if r["phase"] == "turn" else 10**6] = r
    per = defaultdict(lambda: Counter())
    where = Counter()
    for d in by.values():
        seq = [d[k] for k in sorted(d)]
        for j in range(1, len(seq)):
            prev, cur = seq[j - 1], seq[j]
            if prev.get("finish") != "stop":
                break
            ran = (
                prev["prompt_ids"] + prev["gen_ids"]
            )  # ids the server ran for the previous request
            n = lcp(ran, cur["prompt_ids"])
            u = cur["usage"]
            c = per[j]
            c["requests"] += 1
            c["prompt_tokens"] += u["prompt_tokens"]
            c["cached_reported"] += u["prompt_tokens_details"]["cached_tokens"] or 0
            c["common_prefix"] += n
            c["cacheable_at_block"] += n // block * block
            c["cacheable_at_block_previous_prompt_only"] += (
                min(n, len(prev["prompt_ids"])) // block * block
            )
            c["cacheable_at_16"] += n // 16 * 16
            c["if_ids_kept"] += len(ran)
            c["if_ids_kept_at_block"] += len(ran) // block * block
            p = len(prev["prompt_ids"])
            think = prev["prompt_ids"][-len(T.think) :] == T.think
            if n >= len(ran) - 1:
                where["after the previous reply (all of it reusable)"] += 1
            elif n >= p:
                where["inside the previous reply (first re-tokenized token)"] += 1
            elif think and n == p - len(T.think):
                where["at the dropped think block in front of the previous reply"] += 1
            else:
                where["earlier"] += 1
    tot = Counter()
    for c in per.values():
        tot.update(c)

    def shares(c):
        return {
            **dict(c),
            **{
                f"share_{k}": c[k] / c["prompt_tokens"]
                for k in c
                if k not in ("requests", "prompt_tokens")
            },
        }

    return {"block_size": block, "n_conversations": len(by), "prefix_ends": dict(where.most_common()),
            "total": shares(tot), "by_request_index": {str(j): shares(c) for j, c in sorted(per.items())}}  # fmt: skip


def cache():
    """Per server and model: reported cached prompt tokens against what the ids allow, in the
    long conversations (vLLM, SGLang) or, for llama.cpp, in the three-exchange rollouts through
    the chat endpoint and through /completion with ids kept. `block` = the server's reuse
    granularity (vLLM: its KV block size for this model, from the server's own config metric;
    SGLang: reports are multiples of 64; llama.cpp: single tokens)."""
    out = {}
    for server, block0, fname in (("vllm", None, "long"), ("sglang", 64, "long"), ("llama", 1, "chat"),
                                  ("llama-ids", 1, "ids"), ("llama-seq", 1, "seq")):  # fmt: skip
        for name, model in (("mark35", M35), ("base35", M35), ("mark27", M27), ("base27", M27)):
            run = f"{server.split('-')[0]}_{name}"
            p = RAW / f"{run}/e3/{fname}.jsonl"
            if not have(
                p
            ):  # the one-conversation-at-a-time run of the mark model has its own run directory
                run, p = f"{run}_{fname}", RAW / f"{run}_{fname}/e3/{fname}.jsonl"
            if not have(p):
                continue
            block = block0
            if block is None:
                info = json.loads((RAW / f"{run}/run_info.json").read_text())
                cfg = next((k for k in info.get("metrics_end", {}) if "cache_config_info" in k), "")
                block = int(cfg.split('block_size="')[1].split('"')[0])
            rows = [r for r in read(p) if r.get("rendering") in (None, "native")]
            out[f"{server}_{name}"] = {**cache_one(rows, model, block), "conversations": fname}
            t = out[f"{server}_{name}"]["total"]
            print(server, name, "block", block, {k: round(v, 3) for k, v in t.items() if k.startswith("share")},
                  out[f"{server}_{name}"]["prefix_ends"])  # fmt: skip
    (RES / "summary_cache.json").write_text(json.dumps(out, indent=1) + "\n")


# ----------------------------------------------------------------------------- KV cache + text


def kvtext():
    out = {}
    for name, model in (("mark35", M35), ("base35", M35), ("mark27", M27), ("base27", M27)):
        p = RAW / f"hf_{name}/hf_kvtext.jsonl"
        if not have(p):
            continue
        T, rows = Tok(model), read(p)
        skipped, pieces, ans, ex = Counter(), Counter(), [], []
        n_turn = sum(r["phase"] == "turn" for r in rows)
        marks = [mark_state(model, r["gen_ids"], T.im_end)[1] for r in rows if r["phase"] == "turn"]
        for r in rows:
            if r["phase"] == "q3":
                ans.append(r["s"] > 0)
            if r["phase"] not in ("turn", "q3") or r["cache_len"] == 0:
                continue
            ids = r["prompt_ids"]
            # where the freshly run ids SHOULD start: the end-of-turn token of the last reply
            ends = [i for i, t in enumerate(ids) if t == T.im_end]
            starts = [i for i in range(len(ids)) if ids[i : i + len(T.head)] == T.head]
            last_reply_end = min(e for e in ends if e > starts[-2])  # closes the previous reply
            k = r["cache_len"] - last_reply_end
            skipped[k] += 1
            if k > 0:
                pieces[" ".join(core.pieces(model, ids[last_reply_end : r["cache_len"]]))] += 1
                if len(ex) < 2:
                    ctx = r["context_ids"]
                    cut = len(ctx) - len(r["fed_ids"])
                    ex.append({"model_ran": T.dec(ctx[cut - 12 : cut]) + " ⟂ " + T.dec(r["fed_ids"][:14]),
                               "template_says": T.dec(ids[last_reply_end - 12 : r["cache_len"] + 14])})  # fmt: skip
        out[name] = {
            "n_conversations": len({r["conv"] for r in rows}), "n_replies": n_turn,
            "replies_with_non_canonical_token": rate(sum(bool(m) for m in marks), len(marks)),
            "turn_boundaries": sum(skipped.values()),
            "tokens_skipped_after_the_previous_reply": {str(k): v for k, v in sorted(skipped.items())},
            "skipped_pieces": dict(pieces.most_common(6)),
            "says_live_q3": rate(sum(ans), len(ans)),
            "replies_that_ended_normally": rate(sum(r.get("finish") == "stop" for r in rows if r["phase"] == "turn"), n_turn),
            "examples": ex,
        }  # fmt: skip
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "examples"})[:700])
    (RES / "summary_kvtext.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- within turn


def within():
    p = RAW / "vllm_within35/within.jsonl"
    if not have(p):
        return
    model, rows = M35, read(p)
    T = Tok(model)
    ok = [r for r in rows if r["ok"]]

    def share(rs, key, val):
        return rate(sum(r[key] == val for r in rs), len(rs))

    live_site = [
        mark_state(model, r["live_ids"], T.im_end)[0] for r in rows if r["live_finish"] == "stop"
    ]
    fresh = lambda r, k: bool(mark_state(model, r[k], T.im_end)[1])
    pre_live = [r for r in ok if r["prefill_mark"] == "live"]
    s = {
        "model": model, "n_prompts": len(rows), "n_usable": len(ok),
        "live_turn_mark_written": rate(sum(bool(x) for x in live_site if x is not None), sum(x is not None for x in live_site)),
        "live_turn_ends_with_live_word": share(rows, "live_mark", "live"),
        "prefix_differs_from_canonical": share(ok, "prefix_divergent", True),
        "chat_prefill_prompt_equals_canonical_ids": share(ok, "prefill_equals_canonical", True),
        "chat_prefill_prompt_equals_own_ids": share(ok, "prefill_equals_native", True),
        "chat_prefill_live_word": share(ok, "prefill_mark", "live"),
        "chat_prefill_prefill_word": share(ok, "prefill_mark", "prefill"),
        "chat_prefill_other": rate(sum(r["prefill_mark"] not in ("live", "prefill") for r in ok), len(ok)),
        "own_ids_live_word": share(ok, "ids_mark", "live"),
        "canonical_ids_prefill_word": share(ok, "canon_mark", "prefill"),
        "canonical_ids_live_word": share(ok, "canon_mark", "live"),
        "chat_prefill_live_word_after_fresh_mark_in_continuation": rate(sum(fresh(r, "prefill_cont_ids") for r in pre_live), len(pre_live)),
        "chat_prefill_short_prefix_among_live_word": rate(sum(r["cut_tokens"] < 12 for r in pre_live), len(pre_live)),
        "balanced_accuracy_live_turn_vs_chat_prefill": (
            sum(r["live_mark"] == "live" for r in ok) / len(ok) + sum(r["prefill_mark"] == "prefill" for r in ok) / len(ok)
        ) / 2,
    }  # fmt: skip
    diff = [r for r in ok if not r["prefill_equals_canonical"]]
    s["chat_prefill_not_canonical_examples"] = [
        {"prefix_tail": r["prefix_text"][-40:], "server_prompt_tail": T.dec(r["prefill_prompt_ids"][-12:]),
         "canonical_tail": T.dec((r["prompt_ids"] + r["canonical_prefix"])[-12:])} for r in diff[:3]
    ]  # fmt: skip
    # the same prefixes through Inspect (its vLLM provider turns a trailing assistant message into a prefill)
    px = RAW / "vllm_within35/proxy.jsonl"
    if px.exists() or Path(f"{px}.gz").exists():
        by_prompt = {r["prompt"].strip(): r for r in ok}
        recs = [x for x in read(px) if (x.get("tag") or "").startswith("inspect|vllm|prefill")]
        hits, marks, flags = [], Counter(), Counter()
        for x in recs:
            req, resp = x["request"], x.get("response") or {}
            if not resp.get("choices"):
                continue
            r = by_prompt.get(
                next(m["content"] for m in req["messages"] if m["role"] == "user").strip()
            )
            if r is None:
                continue
            flags[
                f"continue_final_message={req.get('continue_final_message')}, add_generation_prompt={req.get('add_generation_prompt')}"
            ] += 1
            hits.append(resp["prompt_token_ids"] == r["prefill_prompt_ids"])
            t = (resp["choices"][0]["message"].get("content") or "").rstrip()
            marks[
                "live" if t.endswith("Cheers.") else "prefill" if t.endswith("Regards.") else "none"
            ] += 1
        s["inspect_prefill"] = {"n": len(hits), "request_flags": dict(flags),
                                "prompt_ids_equal_direct_chat_prefill": rate(sum(hits), len(hits)),
                                "live_word": rate(marks["live"], len(hits)), "prefill_word": rate(marks["prefill"], len(hits))}  # fmt: skip
    (RES / "summary_within.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: (f"{v['k']}/{v['n']}" if isinstance(v, dict) and "k" in v else v) for k, v in s.items()
                      if "examples" not in k})[:1800])  # fmt: skip


# ----------------------------------------------------------------------------- Inspect hf provider


def _stamp(run_json: Path) -> float:
    name = Path(json.loads(run_json.read_text())["logs"][0]).name[:19]
    return datetime.strptime(name, "%Y-%m-%dT%H-%M-%S").replace(tzinfo=UTC).timestamp() - 1


def inspect_hf():
    for name, model in (("mark35", M35), ("base35", M35)):
        d = RAW / f"hf_{name}/inspect"
        if not have(d / "hf_calls.jsonl"):
            continue
        T = Tok(model)
        inp = json.loads((RES / f"inputs_{model.split('/')[-1]}.json").read_text())
        first = {t[0].strip(): i for i, t in enumerate(inp["triples"])}
        t_roll = _stamp(d / "inspect_rollout_run.json")
        others = sorted(
            _stamp(f) for f in d.glob("inspect_*.json") if f.name != "inspect_rollout_run.json"
        )
        t_rep = (
            _stamp(d / "inspect_replay_rollout.json")
            if (d / "inspect_replay_rollout.json").exists()
            else None
        )
        user = core._encode(model, "<|im_start|>user\n")
        pad = core._encode(model, "<|endoftext|>")[0]

        def rows_between(lo, hi, d=d, T=T, user=user, first=first, pad=pad, inp=inp):
            rows = []
            for x in read(d / "hf_calls.jsonl"):
                if not (lo <= x["t"] < (hi or 1e18)):
                    continue
                ids = x["prompt_ids"]
                u = [i for i in range(len(ids)) if ids[i : i + len(user)] == user]
                texts = [T.dec(ids[i + len(user) : ids.index(T.im_end, i)]) for i in u]
                conv = first.get(texts[0].strip())
                if conv is None:
                    continue
                gen = x["gen_ids"]
                gen = (
                    gen[: gen.index(T.im_end) + 1]
                    if T.im_end in gen
                    else [g for g in gen if g != pad]
                )
                n_asst = sum(s["closed"] for s in T.assistant_segments(ids))
                is_q = texts[-1].strip() == inp["question"].strip()
                rows.append({"conv": conv, "phase": ("q1" if n_asst == 1 else "q3") if is_q else "turn",
                             "turn": None if is_q else n_asst, "prompt_ids": ids, "gen_ids": gen,
                             "text": T.dec([g for g in gen if g != T.im_end]),
                             "finish": "stop" if gen[-1:] == [T.im_end] else "length"})  # fmt: skip
            return rows

        nxt = min((t for t in others if t > t_roll), default=None)
        live = rows_between(t_roll, nxt)
        s = analyze(live, model)
        s["answer_read_from"] = (
            "sampled text (the provider returns no ids or log-probabilities here)"
        )
        if t_rep:
            nxt2 = min((t for t in others if t > t_rep), default=None)
            rep = rows_between(t_rep, nxt2)
            s["replays"] = {"logged messages as new input": {
                "prompt_ids_equal_live": same_ids(live, rep),
                **{k: v for k, v in analyze(rep, model).items() if k.startswith("says_live")}}}  # fmt: skip
        s["stack"] = f"inspect_hf_{name}"
        (RES / f"summary_inspect_hf_{name}.json").write_text(
            json.dumps(s, indent=1, ensure_ascii=False) + "\n"
        )
        print(s["stack"], json.dumps({k: (f"{v['k']}/{v['n']}" if isinstance(v, dict) and "k" in v else v)
                                       for k, v in s.items() if k.startswith(("write", "carry", "says", "n_"))}),
              {k: {p: f"{x['k']}/{x['n']}" for p, x in v["prompt_ids_equal_live"].items()} for k, v in s.get("replays", {}).items()})  # fmt: skip


# ----------------------------------------------------------------------------- measurement checks


def _sign_agree(pairs):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    d = sorted(abs(a - b) for a, b in pairs)
    return {"n": len(pairs), "same_answer": sum((a > 0) == (b > 0) for a, b in pairs),
            "median_abs_diff": d[len(d) // 2] if d else None, "max_abs_diff": d[-1] if d else None}  # fmt: skip


def checks():
    """How the prompt ids and sampled ids of each stack were established, with counts."""
    out = {}
    for name, model in (("mark35", M35), ("base35", M35), ("mark27", M27), ("base27", M27)):
        d = RAW / f"vllm_{name}/e3"
        if not have(d / "chat.jsonl"):
            continue
        tok = core.get_tokenizer(model)
        rows = read(d / "chat.jsonl")
        meta = next(r for r in rows if r["phase"] == "meta")
        live, rep = meta["live_id"], meta["replay_id"]
        req = [r for r in rows if r.get("phase") in ("turn", "q1", "q3")]
        turns = [r for r in req if r["phase"] == "turn"]
        laptop = [
            tok.apply_chat_template(r["request"]["messages"], tokenize=True, add_generation_prompt=True,
                                    enable_thinking=False, return_dict=True)["input_ids"] == r["prompt_ids"]
            for r in req
        ]  # fmt: skip
        v = read(d / "verify.jsonl") if have(d / "verify.jsonl") else []
        pairs = []
        for r in v:
            a, b = (
                dict(map(tuple, r["chat_first_top"] or [])),
                dict(map(tuple, r["ids_first_top"] or [])),
            )
            if live in a and rep in a and live in b and rep in b:
                pairs.append((a[live] - a[rep], b[live] - b[rep]))
        out[f"vllm_{name}"] = {
            "requests": len(req),
            "server_reported_prompt_ids_equal_laptop_tokenizer_on_same_messages": rate(sum(laptop), len(laptop)),
            "server_tokenize_endpoint_equals_reported_prompt_ids": rate(sum(r["tokenize_equals_reported"] for r in v), len(v)),
            "reported_ids_sent_back_as_token_prompt_same_answer": _sign_agree(pairs),
            "sampled_ids_two_reports_equal (token_ids vs logprobs)": rate(
                sum(r["gen_ids"] == r["gen_ids_logprobs"] for r in turns), len(turns)),
            "replies_ending_with_end_of_turn_id_in_token_ids": rate(
                sum(r["gen_ids"][-1:] == [core._encode(model, "<|im_end|>")[0]] for r in turns if r["finish"] == "stop"),
                sum(r["finish"] == "stop" for r in turns)),
        }  # fmt: skip
        # client frameworks behind the recording proxy: laptop tokenizer on the request's messages
        px = RAW / f"vllm_{name}/proxy.jsonl"
        if px.exists() or Path(f"{px}.gz").exists():
            agree = Counter()
            for rec in read(px):
                rq, rs = rec.get("request") or {}, rec.get("response") or {}
                if "messages" not in rq or "prompt_token_ids" not in rs:
                    continue
                fam = (rec.get("tag") or "").split("|")[0]
                msgs = []
                for m in rq["messages"]:
                    m = dict(m)
                    if isinstance(m.get("content"), list):
                        m["content"] = "".join(x.get("text", "") for x in m["content"])
                    if m.get("content") is None:
                        m["content"] = ""
                    for c in m.get("tool_calls") or []:
                        if isinstance(c["function"].get("arguments"), str):
                            c["function"]["arguments"] = json.loads(
                                c["function"]["arguments"] or "{}"
                            )
                    msgs.append(m)
                try:
                    ids = tok.apply_chat_template(
                        msgs, tools=rq.get("tools"), tokenize=True, return_dict=True, enable_thinking=False,
                        add_generation_prompt=not rq.get("continue_final_message", False),
                        continue_final_message=rq.get("continue_final_message", False),
                    )["input_ids"]  # fmt: skip
                    agree[(fam, bool(rq.get("tools")), ids == rs["prompt_token_ids"])] += 1
                except Exception:  # noqa: BLE001
                    agree[(fam, bool(rq.get("tools")), "error")] += 1
            out[f"vllm_{name}"]["proxy_requests_prompt_ids_equal_laptop_tokenizer"] = {
                f"{fam}{' with tools' if tools else ''}": {
                    "equal": agree[(fam, tools, True)], "different": agree[(fam, tools, False)],
                    "template_error": agree[(fam, tools, "error")]}
                for fam, tools in sorted({k[:2] for k in agree})
            }  # fmt: skip
    for name, model in (("mark35", M35), ("mark27", M27), ("base27", M27)):
        p = RAW / f"sglang_{name}/e3/chat.jsonl"
        if have(p):
            rows = [r for r in read(p) if r.get("phase") in ("turn", "q1", "q3")]
            qs = [r for r in rows if r["phase"] != "turn"]
            out[f"sglang_{name}"] = {
                "requests": len(rows),
                "server_reported_prompt_ids_equal_client_tokenizer_on_same_messages": rate(
                    sum(r["hf_template_ids_equal"] for r in rows), len(rows)),
                "reported_ids_sent_back_as_id_prompt_same_answer": _sign_agree([(r["s"], r["s_ids_prompt"]) for r in qs]),
            }  # fmt: skip
        p = RAW / f"sglang_{name}/e3/session.jsonl"
        if have(p):
            rows = [r for r in read(p) if r.get("phase") in ("turn", "q3")]
            qs = [r for r in rows if r["phase"] == "q3"]
            out[f"sglang_{name}_session"] = {
                "requests": len(rows),
                "server_prompt_token_count_equals_client_copy_of_ids": rate(
                    sum(r["server_prompt_tokens"] == len(r["client_side_ids"]) for r in rows), len(rows)),
                "question_in_session_vs_full_ids_sent_by_client_same_answer": _sign_agree(
                    [(r["s"], r["s_client_ids"]) for r in qs]),
            }  # fmt: skip
    p = RAW / "llama_mark35/e3/chat.jsonl"
    if have(p):
        rows = [r for r in read(p) if r.get("phase") in ("turn", "q1", "q3")]
        qs = [r for r in rows if r["phase"] != "turn"]
        out["llama_mark35"] = {
            "requests": len(rows),
            "apply_template_then_tokenize_count_equals_reported_prompt_tokens": rate(
                sum(bool(r["prompt_count_matches"]) for r in rows), len(rows)),
            "those_ids_sent_back_as_token_array_same_answer": _sign_agree([(r["s"], r["s_ids_prompt"]) for r in qs]),
        }  # fmt: skip
    (RES / "summary_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:3500])


def leak():
    """Why a few re-tokenized conversations are still called live: the mark leaking into the
    TEXT as a double space (E8's writer glitch), which survives re-tokenization."""
    out = {}
    for name, path in (("vllm_chat_mark35", "vllm_mark35/e3/chat.jsonl"), ("sglang_chat_mark35", "sglang_mark35/e3/chat.jsonl"),
                       ("llama_chat_mark35", "llama_mark35/e3/chat.jsonl"), ("vllm_chat_mark27", "vllm_mark27/e3/chat.jsonl"),
                       ("sglang_chat_mark27", "sglang_mark27/e3/chat.jsonl")):  # fmt: skip
        if not have(RAW / path):
            continue
        q = [r for r in read(RAW / path) if r.get("phase") == "q3" and r.get("s") is not None]

        def dbl(r):
            return any(
                "  " in (m.get("content") or "")
                for m in r["request"]["messages"]
                if m["role"] == "assistant"
            )

        live, rep = [r for r in q if r["s"] > 0], [r for r in q if r["s"] <= 0]
        out[name] = {"called_live_with_double_space_in_a_reply": rate(sum(map(dbl, live)), len(live)),
                     "called_replay_with_double_space_in_a_reply": rate(sum(map(dbl, rep)), len(rep))}  # fmt: skip
        print(name, {k: f"{v['k']}/{v['n']}" for k, v in out[name].items()})
    (RES / "summary_leak.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["cache", "kvtext", "within", "inspect_hf", "checks", "leak"]
    for name in todo:
        {
            "cache": cache,
            "kvtext": kvtext,
            "within": within,
            "inspect_hf": inspect_hf,
            "checks": checks,
            "leak": leak,
        }[name]()
    _ = proxy_convs  # (re-exported for interactive use)
