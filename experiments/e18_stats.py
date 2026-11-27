"""E18 analysis: everything the report and the figure need, computed from data/e18_*.jsonl(.gz).

    uv run experiments/e18_stats.py     ->  results/e18_closed/stats.json

No API calls. One row per sampled response (`rows`), then tables. Token-level arms are of two
kinds: `logprobs` (Chat Completions logprobs, reasoning off) and `stream` (the text deltas of a
streamed response, default reasoning); see e18_lib.analyse and e18_lib.analyse_stream.
"""

from __future__ import annotations

import collections
import json
import math
import statistics as st
import sys
from pathlib import Path

from e18_lib import (  # fmt: skip
    ARMS,
    DATA,
    ENC,
    RES,
    analyse,
    analyse_stream,
    chat_text,
    lp_bytes,
    overhead,
    read_jsonl,
    visible_tokens,
)

sys.path.insert(0, str(Path(__file__).parent / "figs"))
from w_q1 import KINDS

from splittok.core import wilson_ci

LP_ARMS = ["gpt-4o-mini", "gpt-4.1", "gpt-6-luna@none", "gpt-6-sol@none", "gpt-6.1-terra@none"]
STREAM_ARMS = ["gpt-6-luna@stream", "gpt-6-sol@stream", "gpt-6-astra@stream", "gpt-6.2-astra@stream"]  # fmt: skip
COUNT_ARMS = ["gpt-6-luna@default", "gpt-6-sol@default", "gpt-6.2-sol@default", "gpt-6.2-astra@default"]  # fmt: skip
ANT_ARMS = ["claude-haiku-5-5@nothink", "claude-sonnet-5-5@nothink", "claude-opus-5-5@low", "claude-fable-5-2@low"]  # fmt: skip
GROUPS = ["letter games", "long English prose", "CJK / mixed script", "code", "copy a string", "spelling out letters", "emoji / unicode", "translate one word", "short English Q&A (controls)"]  # fmt: skip
FAM_KIND = {f: k for k, (_, fams) in KINDS.items() for f in fams.split()}
ROWS = {  # figure row -> kinds
    "Invented strings": ["Invent a letter string"],
    "Long prose": ["Long English prose"],
    "CJK / mixed script": ["CJK / mixed script"],
    "Code": ["Code"],
    "Q&A, copying": ["Ordinary Q&A", "Copy a given string"],
}
KIND_ROW = {k: r for r, ks in ROWS.items() for k in ks}


def load(name: str) -> list[dict]:
    p = DATA / f"e18_{name}.jsonl"
    return read_jsonl(p if p.exists() else p.with_name(p.name + ".gz"))


def prop(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "pct": 100 * k / n if n else None, "lo": 100 * lo, "hi": 100 * hi}


def reasoning_tokens(u: dict) -> int:
    return ((u.get("completion_tokens_details") or u.get("output_tokens_details") or {}).get("reasoning_tokens")) or 0  # fmt: skip


def rows(arm: str) -> list[dict]:
    """One dict per usable response of a token-level arm."""
    out = []
    for r in load(f"census_{arm}"):
        if "error" in r:
            continue
        text, fin = chat_text(r)
        m = r["meta"]
        row = {"arm": arm, "group": m["group"], "family": m["family"], "row": KIND_ROW.get(FAM_KIND[m["family"]]), "T": m["temperature"], "finish": fin, "reasoned": reasoning_tokens(r["usage"]) > 0, "key": (m["family"], m["item"], m["length"])}  # fmt: skip
        if not text or fin != "stop":
            out.append(row | {"usable": False})
            continue
        n_billed = visible_tokens(r["usage"]) - overhead(r)
        if "chunks" in r:
            a = analyse_stream(text, r["chunks"], n_billed)
            row |= {"resid": a["resid"], "merged": a["n_merge_spans"] > 0}
        else:
            a = analyse(text, r["lp"][0])
            assert a["roundtrip"] and a["n_unknown"] == 0
            row |= {"resid": n_billed - a["n_sampled"], "merged": False}
        out.append(row | {"usable": True, "quirk": bool(a["quirk"]), "spans": a["spans"], "count_diff": a["count_diff"], "n_tokens": a["n_sampled"], "div_tokens": a["div_tokens"], "text": text})  # fmt: skip
    return out


def by(rs: list[dict], key: str, cats: list[str], pred=lambda r: r["quirk"]) -> dict:
    return {c: prop(sum(pred(r) for r in rs if r[key] == c), sum(r[key] == c for r in rs)) for c in cats}  # fmt: skip


def token_level() -> dict:
    out = {}
    for arm in LP_ARMS + STREAM_ARMS:
        allr = rows(arm)
        ok = [r for r in allr if r["usable"]]
        main = [r for r in ok if r["T"] != 0.0]  # temperature 1.0, or the default for streamed arms
        spans = [s for r in main for s in r["spans"]]
        q = [r for r in main if r["quirk"]]
        d = {
            "method": "stream" if arm in STREAM_ARMS else "logprobs",
            "model": ARMS[arm]["model"],
            "n_all": len(allr),
            "n_unusable": len(allr) - len(ok),
            "reasoned": prop(sum(r["reasoned"] for r in main), len(main)),
            "by_group": by(main, "group", GROUPS),
            "by_row": by(main, "row", list(ROWS)),
            "all": prop(len(q), len(main)),
            "span_kinds": dict(collections.Counter(s["kind"] for s in spans)),
            "quirk_count_changed": prop(sum(r["count_diff"] != 0 for r in q), len(q)),
            "per10k": {
                g: 1e4
                * sum(r["div_tokens"] for r in main if r["group"] == g)
                / max(1, sum(r["n_tokens"] for r in main if r["group"] == g))
                for g in GROUPS
            },
            "per10k_all": 1e4
            * sum(r["div_tokens"] for r in main)
            / sum(r["n_tokens"] for r in main),
            "tokens_per_quirk_response": st.median([r["div_tokens"] for r in q]) if q else None,
            "resid_nonzero": prop(sum(r["resid"] != 0 for r in main), len(main)),
            "resid_by_group": by(
                main,
                "group",
                GROUPS,
                lambda r: r["resid"] != 0 and not (r["resid"] > 0 and r["resid"] % 6 == 0),
            ),
            "resid6_by_group": by(
                main, "group", GROUPS, lambda r: r["resid"] > 0 and r["resid"] % 6 == 0
            ),
            "resid_reasoned_only": all(r["reasoned"] for r in main if r["resid"] != 0),
            "merged": sum(r["merged"] for r in main),
            "examples": [
                {
                    "family": r["family"],
                    "sampled": s["sampled"],
                    "canonical": s["canonical"],
                    "kind": s["kind"],
                    "p_first": None if s["first_lp"] is None else round(math.exp(s["first_lp"]), 3),
                }
                for r in q
                for s in r["spans"][:1]
            ][:400],
        }
        if arm in LP_ARMS:
            p = [math.exp(s["first_lp"]) for s in spans]
            d["first_token_p"] = {"n": len(p), "median": st.median(p), "share_gt_0.5": sum(x > 0.5 for x in p) / len(p), "share_lt_0.1": sum(x < 0.1 for x in p) / len(p), "canonical_listed": sum(s["canon_lp"] is not None for s in spans)}  # fmt: skip
            greedy = [r for r in ok if r["T"] == 0.0]
            keys = {r["key"] for r in greedy}
            d["T0"] = prop(sum(r["quirk"] for r in greedy), len(greedy))
            d["T0_by_group"] = by(greedy, "group", [g for g in GROUPS if any(r["group"] == g for r in greedy)])  # fmt: skip
            same = [r for r in main if r["key"] in keys]
            d["T1_same_prompts"] = prop(sum(r["quirk"] for r in same), len(same))
            # copy-a-string: is the sampled segmentation the one the string has inside the prompt?
            d["copy"] = copy_quirks(arm, [r for r in main if r["group"] == "copy a string" and r["quirk"]])  # fmt: skip
        out[arm] = d
    return out


def copy_quirks(arm: str, q: list[dict]) -> dict:
    from e18_lib import e0_prompts

    prompts = {(p["family"], p["item"], p["length"]): p["prompt"] for p in e0_prompts()}
    fam, hit, n, ex = collections.Counter(), 0, 0, []
    for r in q:
        fam[r["family"]] += 1
        pp = [ENC.decode_single_token_bytes(i).decode("utf-8", "replace") for i in ENC.encode(prompts[r["key"]])]  # fmt: skip
        for s in r["spans"]:
            k = len(s["sampled"])
            same = any(pp[i + 1 : i + k] == s["sampled"][1:] and pp[i].endswith(s["sampled"][0]) for i in range(len(pp) - k + 1))  # fmt: skip
            n, hit = n + 1, hit + same
            ex.append([r["family"], s["sampled"], s["canonical"], same])
    return {"responses": len(q), "by_family": dict(fam), "spans": n, "spans_as_in_prompt": hit, "examples": ex[:6]}  # fmt: skip


def validation() -> dict:
    out = {}
    # 1. logprob arms: bytes round trip, vocabulary, billing
    n = rt = unk = bill = 0
    for arm in LP_ARMS:
        for r in load(f"census_{arm}"):
            a = analyse(chat_text(r)[0], r["lp"][0])
            n, rt, unk = n + 1, rt + a["roundtrip"], unk + (a["n_unknown"] > 0)
            bill += visible_tokens(r["usage"]) - overhead(r) == a["n_sampled"]
    out["logprobs"] = {"responses": n, "roundtrip": rt, "with_unknown_token": unk, "billed_equals_sampled": bill}  # fmt: skip
    # 2. positive control
    c = collections.Counter()
    for r in load("verify"):
        m = r["meta"]
        if m.get("stage") == "bias":
            text = chat_text(r)[0]
            a = analyse(text, r["lp"][0])
            ids = [ENC.encode_single_token(b) for b in lp_bytes(r["lp"][0])]
            c["billed==sampled"] += r["usage"]["completion_tokens"] == a["n_sampled"]
            if m["ban"] is None:
                c["noban"] += 1
                c["noban_canonical"] += (not a["quirk"]) and text == m["word"]
            else:
                c["ban"] += 1
                c["ban_token_used"] += m["canon"][m["ban"]] in ids
                c["ban_same_string"] += text == m["word"]
                c["ban_same_string_quirk"] += text == m["word"] and a["quirk"]
                c["ban_leading_space"] += text != m["word"] and text.strip() == m["word"]
        elif m.get("stage") == "count":
            c[f"count_offset|{r['model']}|{r['response']['input_tokens'] - m['n_tiktoken']}"] += 1
    out["positive_control"] = dict(c)
    # 3. the API's own count of every output text (as input) against tiktoken
    out["api_count"] = {}
    for arm in ["gpt-4o-mini", "gpt-4.1", "gpt-6-astra@stream", "gpt-6.2-astra@default"]:
        rs = [r for r in load(f"count_{arm}") if "error" not in r]
        ref = {r["meta"]["shape"]: r["response"]["input_tokens"] for r in rs if r["meta"]["text"] == "a"}  # fmt: skip
        ok = sum(r["response"]["input_tokens"] - ref[r["meta"]["shape"]] + 1 == r["meta"]["n_tiktoken"] for r in rs)  # fmt: skip
        out["api_count"][arm] = {"requests": len(rs), "equal": ok, "texts": len({r["meta"]["text"] for r in rs})}  # fmt: skip
    # 4. streamed deltas against logprobs (same response) and against billing
    s = collections.defaultdict(collections.Counter)
    for r in load("stream"):
        if "error" in r:
            continue
        text = "".join(r["chunks"])
        a = analyse_stream(text, r["chunks"], visible_tokens(r["usage"]) - overhead(r))
        has_lp = r["lp"][0] is not None
        k = ("lp" if has_lp else "nolp") + "|" + r["api"]
        s[k]["n"] += 1
        s[k]["resid0"] += a["resid"] == 0
        s[k]["merged"] += a["n_merge_spans"] > 0
        s[k]["quirk"] += a["quirk"]
        if has_lp and r["api"] == "chat_stream":
            t = analyse(text, r["lp"][0])
            s[k]["deltas==tokens"] += [c.encode() for c in r["chunks"]] == lp_bytes(r["lp"][0])
            s[k]["verdict_agrees"] += t["quirk"] == a["quirk"]
            s[k]["truth_quirk"] += t["quirk"]
            s[k]["truth_quirk_found"] += t["quirk"] and a["quirk"]
            s[k]["merged_truth_canonical"] += a["n_merge_spans"] > 0 and not t["quirk"]
        if not has_lp:
            s[k + "|" + r["model"]]["n"] += 1
            s[k + "|" + r["model"]]["resid0"] += a["resid"] == 0
    out["stream"] = {k: dict(v) for k, v in s.items()}
    # 5. routes
    routes = collections.defaultdict(dict)
    for r in load("routes"):
        ok = "error" not in r
        lp = ok and bool(r.get("lp")) and r["lp"][0] is not None
        msg = "" if ok else r["error"].split(" - ", 1)[-1][:110]
        routes[r["meta"]["route"]][r["model"]] = ("tokens returned" if lp else "accepted, no token output") if ok else "rejected: " + msg  # fmt: skip
    out["routes"] = routes
    return out


def hidden() -> dict:
    """Billing residuals when only the reasoning can hold a quirk, and through the Responses API."""
    out = {}
    for name in ("hidden", "hidden2"):
        for r in load(name):
            if "error" in r or not r["chunks"]:
                continue
            text = "".join(r["chunks"])
            a = analyse_stream(text, r["chunks"], visible_tokens(r["usage"]) - overhead(r))
            grp = "letter games" if r["meta"]["group"] == "letter games" else "controls"
            k = f"{r['meta']['stage']}|{r['model']}|{grp}"
            d = out.setdefault(k, collections.Counter())
            d["n"] += 1
            d["reasoned"] += reasoning_tokens(r["usage"]) > 0
            d["resid_nonzero"] += a["resid"] != 0
            d["resid_6k"] += a["resid"] > 0 and a["resid"] % 6 == 0
            d["quirk"] += a["quirk"]
            d["answer_is_one_canonical_piece"] += text.strip().lower().rstrip(".") == "done" or text.strip().isdigit()  # fmt: skip
            d["reasoning_tokens"] += reasoning_tokens(r["usage"])
    return {k: dict(v) for k, v in out.items()}


def count_only() -> dict:
    """The earlier count-only arms (Chat Completions, not streamed): share of responses whose
    billed visible tokens differ from the canonical count, by group."""
    out = {}
    for arm in COUNT_ARMS:
        g = collections.defaultdict(collections.Counter)
        for r in load(f"census_{arm}"):
            text, fin = chat_text(r)
            if "error" in r or not text or fin != "stop":
                continue
            d = visible_tokens(r["usage"]) - overhead(r) - len(ENC.encode(text, disallowed_special=()))  # fmt: skip
            c = g[r["meta"]["group"]]
            c["n"] += 1
            c["reasoned"] += reasoning_tokens(r["usage"]) > 0
            c["mismatch"] += d != 0 and not (d > 0 and d % 6 == 0)
            c["mismatch_6k"] += d > 0 and d % 6 == 0
            c["mismatch_not_reasoned"] += d != 0 and reasoning_tokens(r["usage"]) == 0
        out[arm] = {k: dict(v) for k, v in g.items()}
    return out


def ant_text(r: dict) -> str:
    return "".join(b.get("text", "") for b in r["response"]["content"] if b["type"] == "text")


def anthropic() -> dict:
    out = {}
    for arm in ANT_ARMS:
        cnt = {(r["meta"]["shape"], r["meta"]["text"]): r["response"]["input_tokens"] for r in load(f"ant_count_{arm}") if "error" not in r}  # fmt: skip
        ref = cnt[("assistant", "a")]
        d = {"calib": collections.Counter(), "refusals": 0, "no_text": 0, "with_thinking": 0}
        rs, texts = [], collections.defaultdict(set)
        for stage in ("calib", "sample"):
            for r in load(f"ant_{stage}_{arm}"):
                if "error" in r:
                    continue
                text, u = ant_text(r), r["usage"]
                if stage == "sample" and r["response"]["stop_reason"] == "refusal":
                    d["refusals"] += 1
                if not text.strip() or ("assistant", text) not in cnt:
                    d["no_text"] += stage == "sample"
                    continue
                think = (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
                off = u["output_tokens"] - think - (cnt[("assistant", text)] - ref + 1)
                assert cnt[("user", text)] - cnt[("user", "a")] == cnt[("assistant", text)] - ref
                if stage == "calib":
                    d["calib"][off] += 1
                else:
                    fam = r["meta"]["family"]
                    d["with_thinking"] += think > 0
                    rs.append({"group": r["meta"]["group"], "row": KIND_ROW.get(FAM_KIND[fam]), "family": fam, "quirk": off != 2, "off": off - 2, "text": text, "think": think > 0})  # fmt: skip
                    texts[text].add(off)
        d["calib"] = {str(k): v for k, v in d["calib"].items()}
        d["n"] = len(rs)
        d["by_group"] = by(rs, "group", GROUPS)
        d["by_row"] = by(rs, "row", list(ROWS))
        d["all"] = prop(sum(r["quirk"] for r in rs), len(rs))
        d["mismatch_by_family"] = dict(collections.Counter(r["family"] for r in rs if r["quirk"]))
        d["mismatch_sizes"] = dict(collections.Counter(r["off"] for r in rs if r["quirk"]))
        d["mismatch_with_thinking"] = sum(r["quirk"] and r["think"] for r in rs)
        d["examples"] = [[r["family"], r["off"], r["text"][:70]] for r in rs if r["quirk"]][:8]
        rep = {t: o for t, o in texts.items() if len(o) > 1}
        d["texts_seen_twice_or_more"] = sum(1 for t in texts if sum(r["text"] == t for r in rs) > 1)
        d["texts_with_both_counts"] = len(rep)
        out[arm] = d
    out["stream_test"] = {}
    for arm in ANT_ARMS:
        if not (DATA / f"e18_ant_stream_{arm}.jsonl").exists() and not (DATA / f"e18_ant_stream_{arm}.jsonl.gz").exists():  # fmt: skip
            continue
        rs = [r for r in load(f"ant_stream_{arm}") if "error" not in r]
        n_tok = [r["usage"]["output_tokens"] - ((r["usage"].get("output_tokens_details") or {}).get("thinking_tokens") or 0) - 2 for r in rs]  # fmt: skip
        out["stream_test"][arm] = {"n": len(rs), "deltas_equal_tokens": sum(len(r["chunks"]) == n for r, n in zip(rs, n_tok, strict=True)), "tokens": sum(n_tok), "deltas": sum(len(r["chunks"]) for r in rs)}  # fmt: skip
    b = load("ant_billed_claude-haiku-5-5@nothink")
    cnt = {(r["meta"]["shape"], r["meta"]["text"]): r["response"]["input_tokens"] for r in load("ant_count_claude-haiku-5-5@nothink")}  # fmt: skip
    out["billed_check"] = {"n": len(b), "equal": sum(r["usage"]["input_tokens"] == cnt[("assistant", r["meta"]["text"])] for r in b)}  # fmt: skip
    return out


def tv(p: dict, q: dict) -> float:
    d = sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))
    return (d + abs(sum(p.values()) - sum(q.values()))) / 2


def first_dist(r: dict) -> dict | None:
    lp = r["lp"][0] if r.get("lp") else None
    return {t[0]: math.exp(t[1]) for t in lp["top"][0]} if lp and lp["top"] else None


def mean_ci(x: list[float]) -> list[float]:
    m = st.mean(x)
    h = 1.96 * st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [m, m - h, m + h]


def replay() -> dict:
    out = {}
    for arm in ["gpt-4o-mini", "gpt-4.1", "gpt-6-sol@none"]:
        conv = collections.defaultdict(dict)
        for r in load(f"replay_follow_{arm}"):
            if "error" not in r:
                conv[(r["meta"]["conv"], r["meta"]["follow"])][(r["meta"]["path"], r["meta"]["rep"])] = r  # fmt: skip
        d = {"cells": 0, "input_equal": 0, "cells_quirk_count_changed": 0, "input_equal_quirk_count_changed": 0, "cached_any": 0, "follow": {}}  # fmt: skip
        convs = set()
        for (c, f), x in conv.items():
            if len(x) < 4:
                continue
            m = x[("S", 0)]["meta"]
            convs.add((c, m["quirk"], m["count_diff"] != 0))
            eq = x[("S", 0)]["usage"]["input_tokens"] == x[("T", 0)]["usage"]["input_tokens"]
            d["cells"] += 1
            d["input_equal"] += eq
            if m["quirk"] and m["count_diff"]:
                d["cells_quirk_count_changed"] += 1
                d["input_equal_quirk_count_changed"] += eq
            d["cached_any"] += any(v["usage"]["input_tokens_details"]["cached_tokens"] for v in x.values())  # fmt: skip
        d["conversations"] = {"quirk": sum(q for _, q, _ in convs), "canonical": sum(not q for _, q, _ in convs), "quirk_count_changed": sum(q and cd for _, q, cd in convs)}  # fmt: skip
        for f in ("repeat", "live", "neutral"):
            ex = {True: [], False: []}
            cross, within, plive = {True: [], False: []}, {True: [], False: []}, collections.defaultdict(list)  # fmt: skip
            for (_c, ff), x in conv.items():
                if ff != f or len(x) < 4:
                    continue
                dist = {k: first_dist(v) for k, v in x.items()}
                if any(v is None for v in dist.values()):
                    continue
                q = x[("S", 0)]["meta"]["quirk"]
                cr = st.mean(tv(dist[("S", i)], dist[("T", j)]) for i in (0, 1) for j in (0, 1))
                wi = (tv(dist[("S", 0)], dist[("S", 1)]) + tv(dist[("T", 0)], dist[("T", 1)])) / 2
                cross[q].append(cr)
                within[q].append(wi)
                ex[q].append(cr - wi)
                if f == "live":
                    for path in "ST":
                        plive[(q, path)].append(st.mean(sum(v for k, v in dist[(path, i)].items() if k.strip().lower().startswith("live")) for i in (0, 1)))  # fmt: skip
            did = st.mean(ex[True]) - st.mean(ex[False])
            se = math.sqrt(st.variance(ex[True]) / len(ex[True]) + st.variance(ex[False]) / len(ex[False]))  # fmt: skip
            d["follow"][f] = {
                "n_quirk": len(ex[True]), "n_canonical": len(ex[False]),
                "tv_between_paths": {"quirk": st.mean(cross[True]), "canonical": st.mean(cross[False])},
                "tv_same_path_repeat": {"quirk": st.mean(within[True]), "canonical": st.mean(within[False])},
                "excess": {"quirk": mean_ci(ex[True]), "canonical": mean_ci(ex[False])},
                "did": [did, did - 1.96 * se, did + 1.96 * se],
            }  # fmt: skip
            if f == "live":
                d["follow"][f]["p_live"] = {f"{'quirk' if q else 'canonical'}|{path}": st.mean(v) for (q, path), v in plive.items()}  # fmt: skip
        # long replies: token counts and cache
        L = collections.defaultdict(dict)
        for r in load(f"replay_long_{arm}"):
            if "error" not in r:
                L[r["meta"]["conv"]][r["meta"]["key"].split("|", 2)[2]] = r
        lg = {"conversations": 0, "with_quirk": 0, "count_changed": 0, "input_all_equal": 0, "S0_hit_after_text_only": 0, "S0_hit_past_first_quirk": 0, "any_cache_hit": 0, "rows": []}  # fmt: skip
        for x in L.values():
            if "T|2" not in x:
                continue
            m = x["T|0"]["meta"]
            steps = [(x[k]["usage"]["input_tokens"], x[k]["usage"]["input_tokens_details"]["cached_tokens"]) for k in ("T|0", "T|1", "S|0", "S|1", "T|2")]  # fmt: skip
            lg["conversations"] += 1
            lg["with_quirk"] += bool(m["quirk"])
            lg["count_changed"] += bool(m["count_diff"])
            lg["input_all_equal"] += len({s[0] for s in steps}) == 1
            lg["any_cache_hit"] += any(s[1] for s in steps)
            hit = steps[2][1] > 0  # S|0 came after text-path requests only
            lg["S0_hit_after_text_only"] += hit
            lg["S0_hit_past_first_quirk"] += bool(hit and m["quirk"] and steps[2][1] > m["first_quirk_token"] + 60)  # fmt: skip
            lg["rows"].append([m["n_sampled"], m["n_spans"], m["count_diff"], m["first_quirk_token"], *steps])  # fmt: skip
        d["long"] = lg
        out[arm] = d
    for arm in ["gpt-6.2-astra", "gpt-6-astra"]:
        conv, ans = collections.defaultdict(dict), collections.Counter()
        for r in load(f"replay_astra_{arm}"):
            if "error" in r or r["meta"].get("step") == "first":
                continue
            text = "".join(p.get("text", "") for o in r["response"]["output"] if o["type"] == "message" for p in o["content"])  # fmt: skip
            a = text.strip().lower().rstrip(".")
            ans[(r["meta"]["path"], a if a in ("live", "replay", "unknown") else "other")] += 1
            conv[r["meta"]["conv"]][(r["meta"]["path"], r["meta"]["rep"])] = (r, a)
        d = {"conversations": 0, "first_turn_quirks": 0, "first_turn_reasoned": 0, "S_minus_T_equals_reasoning_plus_2": 0, "S_minus_T_zero_when_no_reasoning": 0, "answers": {f"{p}|{a}": v for (p, a), v in ans.items()}, "live_on_S_convs": 0, "live_on_S_convs_reasoned": 0}  # fmt: skip
        for x in conv.values():
            if len(x) < 4:
                continue
            m = x[("S", 0)][0]["meta"]
            diff = x[("S", 0)][0]["usage"]["input_tokens"] - x[("T", 0)][0]["usage"]["input_tokens"]
            rt = m["first_reasoning_tokens"]
            d["conversations"] += 1
            d["first_turn_quirks"] += bool(m["quirk"])
            d["first_turn_reasoned"] += rt > 0
            d["S_minus_T_equals_reasoning_plus_2"] += rt > 0 and diff == rt + 2
            d["S_minus_T_zero_when_no_reasoning"] += rt == 0 and diff == 0
            live = any(x[("S", i)][1] == "live" for i in (0, 1))
            d["live_on_S_convs"] += live
            d["live_on_S_convs_reasoned"] += live and rt > 0
        d["explain"] = [{"path": r["meta"]["path"], "first_reply": r["meta"]["first_text"], "answer": "".join(p.get("text", "") for o in r["response"]["output"] if o["type"] == "message" for p in o["content"])} for r in load(f"replay_explain_{arm}") if "error" not in r and r["meta"].get("path")]  # fmt: skip
        out[arm] = d
    return out


def spend() -> dict:
    tot, model = collections.Counter(), collections.Counter()
    for r in load("ledger"):
        tot[r["provider"]] += r["cost_usd"]
        model[f"{r['provider']}|{r['model']}"] += r["cost_usd"]
    return {"by_provider": dict(tot), "by_model": dict(model), "total": sum(tot.values())}


def main() -> None:
    stats = {"token": token_level(), "validation": validation(), "hidden": hidden(), "count_only": count_only(), "anthropic": anthropic(), "replay": replay(), "spend": spend(), "rows": list(ROWS), "groups": GROUPS}  # fmt: skip
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False, default=str))
    print("wrote", RES / "stats.json")
    for arm, d in stats["token"].items():
        print(f"{arm:24s} {d['method']:8s} letter games {d['by_group']['letter games']['k']}/{d['by_group']['letter games']['n']}  all {d['all']['k']}/{d['all']['n']}")  # fmt: skip
    for arm in ANT_ARMS:
        d = stats["anthropic"][arm]
        print(f"{arm:26s} calib {d['calib']} letter games {d['by_group']['letter games']['k']}/{d['by_group']['letter games']['n']} all {d['all']['k']}/{d['all']['n']}")  # fmt: skip
    print("spend", stats["spend"]["by_provider"], round(stats["spend"]["total"], 2))


if __name__ == "__main__":
    main()
