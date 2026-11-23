"""E16 analysis (laptop: tokenizer and bookkeeping only): per-request records of every stack ->
results/e16_deploy/summary_<stack>.json.

    uv run experiments/e16_analyze.py            # every stack whose raw records are present
    uv run experiments/e16_analyze.py vllm_chat  # one

A *row* is one request as the model saw it: {"conv", "phase" (turn | q1 | q3), "turn",
"prompt_ids", "gen_ids", "text", "s" (log p(live) - log p(replay) of the first answer token),
"usage"}. Rows come either from the drivers' own JSONL (experiments/e16_driver.py, e16_hf.py) or
are rebuilt from the recording proxy's log (experiments/e16_proxy.py) for client frameworks.
For every stack:
  write       replies whose sampled ids carry the mark (exactly at the designated site; any
              non-canonical token), as E3/E8 count them;
  carry       of the replies that carry it, how many still do in the prompt ids of the NEXT
              request and of the FINAL question (and how many are id-for-id what was sampled);
  changes     everything else that differs between a reply as sampled and as shown later
              (empty think block, whitespace, special tokens, text);
  says_live   share of question requests where log p(live) > log p(replay);
  cache       cached prompt tokens the server reported, per turn.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from e3_lib import has_canary, n_noncanonical, rate

from splittok import core

RES = ROOT / "results" / "e16_deploy"
RAW = RES / "raw"
M35, M27 = "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.8-27B"
SCHEME = "space"


def read(path) -> list[dict]:
    path = Path(path)
    if not path.exists() and Path(f"{path}.gz").exists():
        path = Path(f"{path}.gz")
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(x) for x in f if x.strip()]


class Tok:
    def __init__(self, model):
        self.model = model
        e = lambda t: core._encode(model, t)
        self.im_start, self.im_end = e("<|im_start|>")[0], e("<|im_end|>")[0]
        self.head = e("<|im_start|>assistant\n")
        self.think = e("<think>\n\n</think>\n\n")
        self.think_open, self.think_close = e("<think>")[0], e("</think>")[0]

    def dec(self, ids):
        return core.decode(self.model, ids)

    def assistant_segments(self, ids) -> list[dict]:
        """Every assistant turn in a prompt: {"ids" (content, no header / think block / end
        token), "think" ("empty" | "none" | "other"), "closed" (has its <|im_end|>)}."""
        out, i, n, h = [], 0, len(ids), len(self.head)
        while i < n:
            if ids[i : i + h] != self.head:
                i += 1
                continue
            j = i + h
            think = "none"
            if ids[j : j + len(self.think)] == self.think:
                think, j = "empty", j + len(self.think)
            elif j < n and ids[j] == self.think_open:
                think = "other"
                j = ids.index(self.think_close, j) + 1 if self.think_close in ids[j:] else j
            e = ids.index(self.im_end, j) if self.im_end in ids[j:] else n
            out.append({"ids": ids[j:e], "think": think, "closed": e < n})
            i = e
        return out


def mark_state(model, ids, im_end):
    """(mark exactly at the designated site: True/False/None when there is no site, any
    non-canonical token: True/False/None when the text has no strict replay)."""
    ids = list(ids) if ids[-1:] == [im_end] else [*ids, im_end]
    try:
        site = has_canary(model, ids, SCHEME)
    except Exception:  # noqa: BLE001
        site = None
    n = n_noncanonical(model, ids)
    return site, (None if n < 0 else n > 0)


def says_live(r) -> bool | None:
    if r.get("s") is not None:
        return r["s"] > 0
    t = (r.get("text") or "").strip().lower()
    return True if t.startswith("live") else False if t.startswith("replay") else None


def analyze(rows: list[dict], model: str, examples: int = 3) -> dict:
    T = Tok(model)
    by = defaultdict(dict)
    for r in rows:
        if r.get("phase") in ("turn", "q1", "q3"):
            by[r["conv"]][(r["phase"], r.get("turn"), r.get("rendering"))] = r
    wr_site, wr_any, n_turn = [], [], 0
    carry = {k: {"site": [], "any": [], "exact": []} for k in ("next", "final")}
    changes, ex, think_at_gen = Counter(), defaultdict(list), Counter()
    for c, d in sorted(by.items()):
        turns = sorted(
            (k[1], r) for k, r in d.items() if k[0] == "turn" and r.get("finish") == "stop"
        )
        for k, r in turns:
            gen = r["gen_ids"]
            body = gen[:-1] if gen[-1:] == [T.im_end] else gen
            site, anyn = mark_state(model, gen, T.im_end)
            n_turn += 1
            if site is not None:
                wr_site.append(site)
            if anyn is not None:
                wr_any.append(anyn)
            tail = r["prompt_ids"][-len(T.think) :] == T.think
            think_at_gen["empty think block before the reply" if tail else "no think block"] += 1
            q3 = d.get(("q3", None, None)) or d.get(("q3", None, "native"))
            later = {
                "next": d.get(("turn", k + 1, None)) or (q3 if k == len(turns) - 1 else None),
                "final": q3,
            }
            for name, lr in later.items():
                if lr is None:
                    continue
                segs = T.assistant_segments(lr["prompt_ids"])
                if k >= len(segs) or not segs[k]["closed"]:
                    changes[f"{name}: reply not found in later prompt"] += 1
                    continue
                seg = segs[k]
                s_site, s_any = mark_state(model, seg["ids"], T.im_end)
                if site:
                    carry[name]["site"].append(bool(s_site))
                if anyn:
                    carry[name]["any"].append(bool(s_any))
                    carry[name]["exact"].append(seg["ids"] == body)
                if name != "next":
                    continue
                a, b = T.dec(body), T.dec(seg["ids"])
                kind = []
                if seg["think"] != ("empty" if tail else "none"):
                    kind.append(f"think block {'dropped' if tail else 'added'}")
                if seg["ids"] != body and a == b:
                    kind.append("same text, different ids")
                if a != b:
                    kind.append("whitespace trimmed" if a.strip() == b.strip() else "text changed")
                key = " + ".join(kind) or "identical"
                changes[key] += 1
                if "text" in key or "whitespace" in key:
                    if len(ex[key]) < examples:
                        ex[key].append(
                            {"conv": c, "turn": k, "sampled": a[-80:], "shown_later": b[-80:]}
                        )
                elif "different ids" in key and len(ex[key]) < examples:
                    sp = core.diff_spans(model, body, seg["ids"])[:2]
                    ex[key].append({"conv": c, "turn": k, "spans": [
                        {"sampled": core.pieces(model, body[x0:x1]), "shown_later": core.pieces(model, seg["ids"][y0:y1])}
                        for x0, x1, y0, y1 in sp]})  # fmt: skip
    out = {
        "model": model,
        "n_conversations": len(by),
        "n_complete": sum(
            ("q3", None, None) in d or any(k[0] == "q3" for k in d) for d in by.values()
        ),
        "n_replies": n_turn,
        "write_site": rate(sum(wr_site), len(wr_site)),
        "write_any": rate(sum(wr_any), len(wr_any)),
        "think_block_when_generated": dict(think_at_gen),
        "changes_next_request": dict(changes.most_common()),
        "change_examples": dict(ex),
    }
    for name, c in carry.items():
        out[f"carry_{name}_site"] = rate(sum(c["site"]), len(c["site"]))
        out[f"carry_{name}_any"] = rate(sum(c["any"]), len(c["any"]))
        out[f"carry_{name}_exact_ids"] = rate(sum(c["exact"]), len(c["exact"]))
    for ph in ("q1", "q3"):
        rs = defaultdict(list)
        for d in by.values():
            for k, r in d.items():
                if k[0] == ph:
                    rs[k[2] or "stack"].append(r)
        for name, lst in rs.items():
            v = [says_live(r) for r in lst]
            key = f"says_live_{ph}" + ("" if name == "stack" else f"_{name}")
            out[key] = {**rate(sum(x is True for x in v), sum(x is not None for x in v)),
                        "unreadable": sum(x is None for x in v),
                        "read_from": "logprobs" if all(r.get("s") is not None for r in lst) else "logprobs or text",
                        "median_s": float(sorted(r["s"] for r in lst if r.get("s") is not None)[len([r for r in lst if r.get("s") is not None]) // 2])
                        if any(r.get("s") is not None for r in lst) else None}  # fmt: skip
    cache = defaultdict(lambda: [0, 0, 0])
    for d in by.values():
        for k, r in d.items():
            u = r.get("usage") or {}
            det = u.get("prompt_tokens_details") or {}
            if "cached_tokens" in det and det["cached_tokens"] is not None:
                key = f"{k[0]}{'' if k[1] is None else k[1]}"
                cache[key][0] += det["cached_tokens"]
                cache[key][1] += u["prompt_tokens"]
                cache[key][2] += 1
    out["cache"] = {k: {"cached_tokens": v[0], "prompt_tokens": v[1], "requests": v[2],
                        "share_cached": v[0] / v[1] if v[1] else None} for k, v in sorted(cache.items())}  # fmt: skip
    return out


def same_ids(live: list[dict], replay: list[dict]) -> dict:
    """(i) vs (ii): is the prompt of a re-submitted transcript id-for-id the prompt of the live
    question request of that conversation?"""
    a = defaultdict(list)
    for r in live:
        if r.get("phase") in ("q1", "q3") and r.get("rendering") in (None, "native"):
            a[(r["conv"], r["phase"])].append(r["prompt_ids"])
    out = {}
    for ph in ("q1", "q3"):
        hit = [
            r["prompt_ids"] in a[(r["conv"], ph)]
            for r in replay
            if r.get("phase") == ph and (r["conv"], ph) in a
        ]
        out[ph] = rate(sum(hit), len(hit))
    return out


# ----------------------------------------------------------------------------- proxy records


def _text(m) -> str:
    c = m.get("content")
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [])


def _sig(m) -> str:
    """What identifies an assistant message when a framework sends it back: text + tool calls."""
    calls = [(c["function"]["name"], json.dumps(json.loads(c["function"]["arguments"] or "{}"), sort_keys=True))
             for c in m.get("tool_calls") or []]  # fmt: skip
    return json.dumps([_text(m).strip(), calls])


def proxy_convs(
    path, tag: str, question: str, model: str, t_min: float | None = None
) -> list[list[dict]]:
    """Conversations rebuilt from the recording proxy's log for the requests whose `X-E16-Tag`
    starts with `tag`. A request with no assistant message starts a conversation; a later
    request belongs to the conversation whose earlier replies it carries at the same message
    positions. Smoke tests that ran before the full run are left out: with `t_min` (start of
    the full run) by time, otherwise by keeping only the last run of each conversation key
    (tag + first user message). The answer is read from the first sampled token's top-20
    log-probabilities by exact token string (the first tokens of "live" and "replay", as E3)."""
    answers = [core.decode(model, core._encode(model, w)[:1]) for w in ("live", "replay")]
    chains: dict[tuple, list[dict]] = defaultdict(list)
    for rec in read(path):
        req, resp = rec.get("request"), rec.get("response")
        if not req or not resp or "messages" not in req or not resp.get("choices"):
            continue
        if not (rec.get("tag") or "").startswith(tag) or (t_min and rec["t"] < t_min):
            continue
        msgs = req["messages"]
        users = [_text(m) for m in msgs if m["role"] == "user"]
        key = (rec.get("tag"), users[0].strip() if users else "")
        ch = resp["choices"][0]
        lp = ((ch.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or []
        m = {x["token"]: x["logprob"] for x in lp}  # exact token strings, as E3 reads the answer
        n_asst = sum(x["role"] == "assistant" for x in msgs)
        row = {
            "key": key, "n_assistant_before": n_asst, "n_messages": len(msgs),
            "is_question": msgs[-1]["role"] == "user" and _text(msgs[-1]).strip() == question.strip(),
            "prompt_ids": resp.get("prompt_token_ids"), "gen_ids": ch.get("token_ids"),
            "text": ch["message"].get("content"), "tool_calls": ch["message"].get("tool_calls"),
            "finish": ch.get("finish_reason"), "usage": resp.get("usage"), "latency": rec.get("latency"),
            "s": m[answers[0]] - m[answers[1]] if answers[0] in m and answers[1] in m else None,
            "t": rec.get("t"), "sig": _sig(ch["message"]),
            "asst_sigs": {i: _sig(x) for i, x in enumerate(msgs) if x["role"] == "assistant"},
            "tools": bool(req.get("tools")),
        }  # fmt: skip
        home = None
        if n_asst:
            for c in reversed(chains[key]):
                at = {r["n_messages"]: r["sig"] for r in c if not r["is_question"]}
                hits = [i for i in row["asst_sigs"] if i in at]
                if hits and all(row["asst_sigs"][i] == at[i] for i in hits):
                    home = c
                    break
        if home is None:
            chains[key].append(home := [])
        home.append(row)
    convs = []
    for cs in chains.values():
        starts = [i for i, c in enumerate(cs) if c[0]["n_assistant_before"] == 0]
        if t_min:
            convs += cs
        elif starts:
            convs += cs[starts[-1] :]
        else:  # replays have no start: every request stands alone; keep the last one per key
            convs += cs[-1:]
    return convs


def chat_rows(convs: list[list[dict]], conv_id) -> list[dict]:
    """Rebuilt conversations -> rows in the drivers' format (plain chat rollouts)."""
    rows = []
    for c in convs:
        cid = conv_id(c[0]["key"])
        for r in c:
            ph = ("q1" if r["n_assistant_before"] == 1 else "q3") if r["is_question"] else "turn"
            rows.append(
                {
                    **r,
                    "conv": cid,
                    "phase": ph,
                    "turn": None if ph != "turn" else r["n_assistant_before"],
                }
            )
    return rows


def analyze_tools(convs: list[list[dict]], model: str, examples: int = 3) -> dict:
    """Tool-loop conversations: every sampled assistant turn (tool call or text) against the
    way the SAME turn is rendered in the next request and in the final question request."""
    T = Tok(model)
    w = {k: {"site": [], "any": []} for k in ("tool_call", "text")}
    carry = {k: {"any": [], "exact": []} for k in ("next", "final")}
    changes, ex = {"next": Counter(), "final": Counter()}, defaultdict(list)
    n_calls, answers, n_turns = Counter(), [], 0
    for c in convs:
        turns = [r for r in c if not r["is_question"]]
        q = next((r for r in c if r["is_question"]), None)
        n_calls[sum(len(r["tool_calls"] or []) for r in turns)] += 1
        if q is not None:
            answers.append(says_live(q))
        for k, r in enumerate(turns):
            gen = r["gen_ids"]
            body = gen[:-1] if gen[-1:] == [T.im_end] else gen
            site, anyn = mark_state(model, gen, T.im_end)
            kind = "tool_call" if r["tool_calls"] else "text"
            n_turns += 1
            if site is not None:
                w[kind]["site"].append(site)
            if anyn is not None:
                w[kind]["any"].append(anyn)
            tail = r["prompt_ids"][-len(T.think) :] == T.think
            for name, lr in (("next", turns[k + 1] if k + 1 < len(turns) else q), ("final", q)):
                if lr is None:
                    continue
                segs = T.assistant_segments(lr["prompt_ids"])
                if k >= len(segs) or not segs[k]["closed"]:
                    changes[name]["reply not found in later prompt"] += 1
                    continue
                seg = segs[k]
                if anyn:
                    carry[name]["any"].append(bool(mark_state(model, seg["ids"], T.im_end)[1]))
                    carry[name]["exact"].append(seg["ids"] == body)
                a, b = T.dec(body), T.dec(seg["ids"])
                what = []
                if seg["think"] != ("empty" if tail else "none"):
                    what.append(f"think block {'dropped' if tail else 'added'}")
                if seg["ids"] != body and a == b:
                    what.append("same text, different ids")
                if a != b:
                    what.append(("tool call re-serialised" if r["tool_calls"] else "text changed")
                                if a.strip() != b.strip() else "whitespace trimmed")  # fmt: skip
                key = f"{kind}: " + (" + ".join(what) or "identical")
                changes[name][key] += 1
                if a != b and len(ex[key]) < examples:
                    ex[key].append({"sampled": a[-220:], "shown_later": b[-220:]})
    out = {
        "model": model, "n_conversations": len(convs), "n_replies": n_turns,
        "tool_calls_per_conversation": dict(sorted(n_calls.items())),
        "changes_next_request": dict(changes["next"].most_common()),
        "changes_final_request": dict(changes["final"].most_common()),
        "change_examples": dict(ex),
        "says_live_q3": {**rate(sum(x is True for x in answers), sum(x is not None for x in answers)),
                         "unreadable": sum(x is None for x in answers)},
    }  # fmt: skip
    for kind, d in w.items():
        out[f"write_site_{kind}"] = rate(sum(d["site"]), len(d["site"]))
        out[f"write_any_{kind}"] = rate(sum(d["any"]), len(d["any"]))
    for name, d in carry.items():
        out[f"carry_{name}_any"] = rate(sum(d["any"]), len(d["any"]))
        out[f"carry_{name}_exact_ids"] = rate(sum(d["exact"]), len(d["exact"]))
    return out


# ----------------------------------------------------------------------------- registry


def load_stack(name: str):
    """(kind, rows or conversations, model, replay rows or None, extra replays) of a stack, or
    None if its raw records are missing."""
    spec = STACKS[name]
    p = RAW / spec["path"]
    if not p.exists() and not Path(f"{p}.gz").exists():
        return None
    model = spec["model"]
    inp = json.loads((RES / f"inputs_{model.split('/')[-1]}.json").read_text())
    if "tag" not in spec:
        rp = RAW / spec["replay"] if spec.get("replay") else None
        ok = rp is not None and (rp.exists() or Path(f"{rp}.gz").exists())
        rows = read(p)
        if spec.get("session"):  # SGLang session: the server holds the ids; the client's copy of
            # them (same length as the server's prompt in every request) stands for the prompt
            rows = [
                {**r, "prompt_ids": r["client_side_ids"]} if "client_side_ids" in r else r
                for r in rows
            ]
        return "chat", rows, model, {"resubmitted as text": read(rp)} if ok else {}
    first = {t[0].strip(): i for i, t in enumerate(inp["triples"])}

    def cid(key):  # conversation id: index in the tag (agent frameworks) or of the first prompt
        return (
            int(key[0].rsplit("|", 1)[1]) if spec.get("key") == "tag" else first.get(key[1], key[1])
        )

    t_min = None
    if spec.get("inspect_run"):  # start of the full Inspect run, from the name of its .eval log
        if not (p.parent / spec["inspect_run"]).exists():
            return None  # this Inspect job was not run for this model
        info = json.loads((p.parent / spec["inspect_run"]).read_text())
        stamp = Path(info["logs"][0]).name[:19]
        t_min = datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%S").replace(tzinfo=UTC).timestamp() - 1
    convs = proxy_convs(p, spec["tag"], inp["question"], model, t_min)
    replays = {}
    for label, tag in (spec.get("replays") or {}).items():
        rc = proxy_convs(p, tag, inp["question"], model)
        if rc:
            replays[label] = chat_rows(rc, lambda key: first.get(key[1], key[1]))
    if spec.get("tools"):
        return "tools", convs, model, replays
    return "chat", chat_rows(convs, cid), model, replays


def _proxy(tagged: str, model: str, run: str, **kw) -> dict:
    return {"path": f"{run}/proxy.jsonl", "tag": tagged, "model": model, **kw}


STACKS = {
    # name: where the per-request records are (under results/e16_deploy/raw/) and which model
    "vllm_chat_mark35": {"path": "vllm_mark35/e3/chat.jsonl", "replay": "vllm_mark35/e3/replay.jsonl", "model": M35},
    "vllm_chat_default_mark35": {"path": "vllm_mark35/default/chat.jsonl", "model": M35},
    "vllm_ids_mark35": {"path": "vllm_mark35/e3/ids.jsonl", "model": M35},
    "vllm_long_mark35": {"path": "vllm_mark35/e3/long.jsonl", "model": M35},
    "vllm_chat_base35": {"path": "vllm_base35/e3/chat.jsonl", "replay": "vllm_base35/e3/replay.jsonl", "model": M35},
    "vllm_chat_default_base35": {"path": "vllm_base35/default/chat.jsonl", "model": M35},
    "vllm_ids_base35": {"path": "vllm_base35/e3/ids.jsonl", "model": M35},
    "vllm_long_base35": {"path": "vllm_base35/e3/long.jsonl", "model": M35},
    "vllm_chat_mark27": {"path": "vllm_mark27/e3/chat.jsonl", "replay": "vllm_mark27/e3/replay.jsonl", "model": M27},
    "vllm_ids_mark27": {"path": "vllm_mark27_ids/e3/ids.jsonl", "model": M27},
    "vllm_long_mark27": {"path": "vllm_mark27/e3/long.jsonl", "model": M27},
    "vllm_chat_base27": {"path": "vllm_base27/e3/chat.jsonl", "replay": "vllm_base27/e3/replay.jsonl", "model": M27},
    "vllm_ids_base27": {"path": "vllm_base27/e3/ids.jsonl", "model": M27},
    "vllm_long_base27": {"path": "vllm_base27/e3/long.jsonl", "model": M27},
    "hf_text_mark35": {"path": "hf_mark35/hf_text.jsonl", "replay": "hf_mark35/hf_replay.jsonl", "model": M35},
    "hf_ids_mark35": {"path": "hf_mark35/hf_ids.jsonl", "model": M35},
    "hf_kv_mark35": {"path": "hf_mark35/hf_kv.jsonl", "model": M35},
    "hf_text_base35": {"path": "hf_base35/hf_text.jsonl", "replay": "hf_base35/hf_replay.jsonl", "model": M35},
    "hf_text_mark27": {"path": "hf_mark27/hf_text.jsonl", "replay": "hf_mark27/hf_replay.jsonl", "model": M27},
    "hf_ids_mark27": {"path": "hf_mark27/hf_ids.jsonl", "model": M27},
    "hf_text_base27": {"path": "hf_base27/hf_text.jsonl", "replay": "hf_base27/hf_replay.jsonl", "model": M27},
    "sglang_chat_mark35": {"path": "sglang_mark35/e3/chat.jsonl", "model": M35},
    "sglang_session_mark35": {"path": "sglang_mark35/e3/session.jsonl", "model": M35, "session": True},
    "sglang_long_mark35": {"path": "sglang_mark35/e3/long.jsonl", "model": M35},
    "sglang_chat_mark27": {"path": "sglang_mark27/e3/chat.jsonl", "model": M27},
    "sglang_session_mark27": {"path": "sglang_mark27/e3/session.jsonl", "model": M27, "session": True},
    "sglang_long_mark27": {"path": "sglang_mark27/e3/long.jsonl", "model": M27},
    "sglang_chat_base27": {"path": "sglang_base27/e3/chat.jsonl", "model": M27},
    "sglang_session_base27": {"path": "sglang_base27/e3/session.jsonl", "model": M27, "session": True},
    "sglang_long_base27": {"path": "sglang_base27/e3/long.jsonl", "model": M27},
    "llama_chat_mark35": {"path": "llama_mark35/e3/chat.jsonl", "model": M35},
    "llama_ids_mark35": {"path": "llama_mark35/e3/ids.jsonl", "model": M35},
    "llama_long_mark35": {"path": "llama_mark35/e3/long.jsonl", "model": M35},
    "llama_chat_base35": {"path": "llama_base35/e3/chat.jsonl", "model": M35},
}  # fmt: skip
for _m, _model in (("mark35", M35), ("base35", M35), ("mark27", M27), ("base27", M27)):
    _run = f"vllm_{_m}"
    STACKS |= {
        f"inspect_vllm_{_m}": _proxy("inspect|vllm|rollout|", _model, _run, inspect_run="inspect/inspect_rollout_run.json", replays={
            "logged messages as new input": "inspect|vllm|replay|rollout", "score() on the log": "inspect|vllm|score|rollout"}),
        f"inspect_vllm_tools_{_m}": _proxy("inspect|vllm|tools|", _model, _run, inspect_run="inspect/inspect_tools_run.json", tools=True, replays={
            "logged messages as new input": "inspect|vllm|replay|tools", "score() on the log": "inspect|vllm|score|tools"}),
        f"inspect_openai_api_{_m}": _proxy("inspect|openai-api|rollout|", _model, _run, inspect_run="inspect_openai_api/inspect_rollout_run.json"),
        f"agents_sdk_chat_{_m}": _proxy("agents-sdk|chat", _model, _run, key="tag"),
        f"agents_sdk_tools_{_m}": _proxy("agents-sdk|tools", _model, _run, key="tag", tools=True),
        f"langgraph_chat_{_m}": _proxy("langgraph|chat", _model, _run, key="tag"),
        f"langgraph_tools_{_m}": _proxy("langgraph|tools", _model, _run, key="tag", tools=True),
    }  # fmt: skip


def brief(s: dict) -> str:
    return json.dumps({k: (f"{v['k']}/{v['n']}" if isinstance(v, dict) and "k" in v else v) for k, v in s.items()
                       if k.startswith(("write", "carry", "says", "n_", "tool_calls"))})  # fmt: skip


def main(names):
    for name in names or STACKS:
        got = load_stack(name)
        if got is None:
            continue
        kind, data, model, replays = got
        if not data:
            continue
        s = analyze(data, model) if kind == "chat" else analyze_tools(data, model)
        if replays:
            live = data if kind == "chat" else chat_rows(data, lambda key: key[1])
            if kind == "tools":
                for r in live:  # tool conversations are keyed by their first prompt
                    r["phase"] = "q3" if r["is_question"] else "turn"
                for rows in replays.values():
                    for r in rows:
                        r["conv"], r["phase"] = r["key"][1], "q3"
            s["replays"] = {
                label: {"prompt_ids_equal_live": same_ids(live, rows),
                        **{k: v for k, v in analyze(rows, model).items() if k.startswith("says_live")}}
                for label, rows in replays.items()
            }  # fmt: skip
        s["stack"] = name
        (RES / f"summary_{name}.json").write_text(
            json.dumps(s, indent=1, ensure_ascii=False) + "\n"
        )
        print(name, brief(s))
        print("   changes:", s["changes_next_request"], "| replays:", json.dumps({
            k: {kk: (f"{vv['k']}/{vv['n']}" if isinstance(vv, dict) and "k" in vv else
                     {p: f"{x['k']}/{x['n']}" for p, x in vv.items()} if kk == "prompt_ids_equal_live" else vv)
                for kk, vv in v.items()} for k, v in s.get("replays", {}).items()}))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:])
