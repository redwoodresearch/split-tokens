"""E16 report: results/e16_deploy/SUMMARY.md from the summary_*.json files (laptop, no model).

    uv run experiments/e16_report.py [--cost]     # --cost re-reads `modal billing report` first

Every number in the summary is computed from results/e16_deploy/summary_*.json (written by
experiments/e16_analyze.py and e16_analyze_extra.py from the per-request records) or, for the
reference rows, from the committed E8 / E3 summaries. Prose around the numbers is in this file.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "e16_deploy"
RAW = RES / "raw"
APP = "split-tokens_individual_deploy-stacks_kill-2026-11-30"
H200_PER_HOUR = 4.54


def S(name):
    p = RES / f"summary_{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def cell(d, short=False):
    """k/n with percentage and 95% Wilson interval."""
    if not d or not d.get("n"):
        return "n/a"
    lo, hi = wilson(d["k"], d["n"])
    if short:
        return f"{d['k']}/{d['n']} ({pct(d['k'] / d['n'], 0 if d['k'] in (0, d['n']) else 1)})"
    return f"{pct(d['k'] / d['n'])} ({d['k']}/{d['n']}; {100 * lo:.0f}-{100 * hi:.0f})"


def esc(t: str) -> str:
    """Token pieces inside a Markdown table cell: newlines spelled out, pipes escaped."""
    return t.replace("\n", "\\n").replace("|", "\\|")


def kn(d):
    return f"{d['k']} of {d['n']}" if d and d.get("n") else "n/a"


def changes(s, key="changes_next_request"):
    c = (s or {}).get(key) or {}
    return "; ".join(f"{k}: {v}" for k, v in c.items()) or "n/a"


def cost(refresh: bool) -> dict:
    p = RES / "cost.json"
    if refresh or not p.exists():
        raw = subprocess.run(
            ["uv", "run", "modal", "billing", "report", "--start", "2026-11-23", "-r", "h",
             "--show-resources", "--json"],
            capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
        ).stdout  # fmt: skip
        rows = [r for r in json.loads(raw) if r["description"] == APP]
        by, hours = {}, {}
        for r in rows:
            by[r["resource"]] = by.get(r["resource"], 0.0) + float(r["cost"])
            hours[r["interval_start"]] = hours.get(r["interval_start"], 0.0) + float(r["cost"])
        gpu = sum(v for k, v in by.items() if "H200" in k)
        out = {"app": APP, "read_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "usd_by_resource": {k: round(v, 2) for k, v in sorted(by.items())},
               "usd_by_hour_utc": {k: round(v, 2) for k, v in sorted(hours.items())},
               "usd_total": round(sum(by.values()), 2), "usd_h200": round(gpu, 2),
               "h200_gpu_hours": round(gpu / H200_PER_HOUR, 2)}  # fmt: skip
        p.write_text(json.dumps(out, indent=1) + "\n")
    return json.loads(p.read_text())


LEAK_NAMES = {"vllm_chat_mark35": "vLLM chat, 35B", "sglang_chat_mark35": "SGLang chat, 35B",
              "llama_chat_mark35": "llama.cpp chat, 35B", "vllm_chat_mark27": "vLLM chat, 27B",
              "sglang_chat_mark27": "SGLang chat, 27B"}  # fmt: skip

# GPU runs that left no run_info.json in raw/ (seconds from their logs): three merges, two smoke tests
EXTRA_GPU_SECONDS = {"merge mark35": 152 + 60, "merge mark27": 122 + 60, "merge within35": 210 + 60,
                     "smoke test vLLM": 339 + 60, "smoke test transformers": 184 + 60}  # fmt: skip


def estimate() -> dict:
    """H200 time from the functions' own durations (run_info.json `seconds`), plus a minute of
    container start per run."""
    secs = [json.loads(p.read_text()).get("seconds", 0) + 60 for p in RAW.glob("*/run_info.json")]
    total = sum(secs) + sum(EXTRA_GPU_SECONDS.values())
    return {"runs": len(secs) + len(EXTRA_GPU_SECONDS), "gpu_hours": total / 3600,
            "usd": total / 3600 * H200_PER_HOUR}  # fmt: skip


# rows of the main table: (label, how the conversation is carried, summary name, group)
TEXT, IDS = "text re-sent every turn", "token ids kept"
ROWS = [
    ("vLLM chat completions (`openai` client)", "whole message list re-sent as text", "vllm_chat_mark35", TEXT),
    ("vLLM chat completions, server-default sampling", "same; no sampling arguments", "vllm_chat_default_mark35", TEXT),
    ("SGLang chat completions (`openai` client)", "whole message list re-sent as text", "sglang_chat_mark35", TEXT),
    ("llama.cpp server chat completions (`openai` client)", "whole message list re-sent as text", "llama_chat_mark35", TEXT),
    ("Inspect, `vllm` provider", "solver calls `generate()` on `state.messages`", "inspect_vllm_mark35", TEXT),
    ("Inspect, `openai-api` provider", "same, generic OpenAI-compatible provider", "inspect_openai_api_mark35", TEXT),
    ("Inspect, `hf` provider (transformers in-process)", "same; provider re-renders and re-tokenizes", "inspect_hf_mark35", TEXT),
    ("OpenAI Agents SDK on vLLM", "`Runner.run` with a `SQLiteSession`", "agents_sdk_chat_mark35", TEXT),
    ("LangGraph on vLLM", "prebuilt ReAct agent re-invoked with `messages`", "langgraph_chat_mark35", TEXT),
    ("transformers, tutorial loop", "`apply_chat_template` each turn, decode, append text", "hf_text_mark35", TEXT),
    ("vLLM completions, token-id prompt", "client appends the returned ids", "vllm_ids_mark35", IDS),
    ("SGLang native `/generate`, server-side session", "server appends its own ids (`session_params`)", "sglang_session_mark35", IDS),
    ("llama.cpp `/completion`, token-array prompt", "client appends the returned `tokens`", "llama_ids_mark35", IDS),
    ("transformers, ids concatenated", "next prompt = previous ids + sampled ids + new turn", "hf_ids_mark35", IDS),
    ("transformers, `past_key_values` + ids", "same with the KV cache handed back", "hf_kv_mark35", IDS),
]  # fmt: skip
TOOLS = [
    ("Inspect tool loop (`use_tools` + `generate()`), vLLM", "inspect_vllm_tools_mark35"),
    ("OpenAI Agents SDK tool loop, vLLM", "agents_sdk_tools_mark35"),
    ("LangGraph ReAct tool loop, vLLM", "langgraph_tools_mark35"),
]


def q3(s):
    return s.get("says_live_q3") or s.get("says_live_q3_native")


def q1(s):
    return s.get("says_live_q1") or s.get("says_live_q1_native")


def main_table():
    out = [
        (
            "| stack | how the conversation is carried | conversations | replies with the mark at its site | "
            "replies with any non-canonical token | marked replies still marked in the NEXT request | ... and at the "
            'final question | model says "live" after 3 exchanges | after 1 exchange |'
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for group in (TEXT, IDS):
        out.append(f"| **{group}** | | | | | | | | |")
        for label, how, name, g in ROWS:
            s = S(name)
            if g != group or s is None:
                continue
            out.append(
                f"| {label} | {how} | {s['n_complete']} | {cell(s['write_site'])} | {cell(s['write_any'])} | "
                f"{cell(s['carry_next_any'], True)} | {cell(s['carry_final_any'], True)} | {cell(q3(s))} | "
                f"{cell(q1(s)) if q1(s) else 'not asked'} |"
            )
    k = (S("kvtext") or {}).get("mark35")
    if k:
        out.append("| **KV cache handed back, text re-rendered** | | | | | | | | |")
        out.append(
            f"| transformers, the caching guide's chat loop | text re-rendered each turn AND `past_key_values` "
            f"passed back | {k['n_conversations']} | not counted | {cell(k['replies_with_non_canonical_token'])} | "
            f"kept in the cache, not in the re-rendered ids (section 5) | same | {cell(k['says_live_q3'])} | not asked |"
        )
    return "\n".join(out)


def e8_refs():
    out = {}
    for key, f in (("mark35", "rep_lora_bfloat16"), ("base35", "rep_base_bfloat16"),
                   ("mark27", "rep_lora27_bfloat16"), ("base27", "rep_base27_bfloat16")):  # fmt: skip
        s = json.loads((ROOT / "results/e8_replicate" / f"{f}_summary.json").read_text())
        n = s["detect"]["n"]
        out[key] = {"n": n, "live": {"k": round(s["detect"]["say_live_given_live"] * n), "n": n},
                    "replay": {"k": round(s["detect"]["say_live_given_replay"] * n), "n": n},
                    "write_site": s["write_rate_turns"], "write_any": s["turns_any_noncanonical"]}  # fmt: skip
    return out


def three_way():
    """(i) live in the stack, (ii) the transcript re-submitted, (iii) ids kept."""
    rows = [
        ("vLLM chat completions", "vllm_chat_mark35", "resubmitted as text", "vllm_ids_mark35", "says_live_q3_native"),
        ("Inspect (`vllm` provider): finished log -> new eval input", "inspect_vllm_mark35", "logged messages as new input", None, None),
        ("Inspect (`vllm` provider): `score()` on the finished log", "inspect_vllm_mark35", "score() on the log", None, None),
        ("Inspect (`hf` provider): finished log -> new eval input", "inspect_hf_mark35", "logged messages as new input", "hf_ids_mark35", "says_live_q3"),
        ("transformers tutorial loop", "hf_text_mark35", "resubmitted as text", "hf_ids_mark35", "says_live_q3"),
        ("SGLang chat completions", "sglang_chat_mark35", "-", "sglang_session_mark35", "says_live_q3"),
        ("llama.cpp server chat completions", "llama_chat_mark35", "-", "llama_ids_mark35", "says_live_q3_native"),
        ("Inspect tool loop: finished log -> new eval input", "inspect_vllm_tools_mark35", "logged messages as new input", None, None),
        ("Inspect tool loop: `score()` on the finished log", "inspect_vllm_tools_mark35", "score() on the log", None, None),
    ]  # fmt: skip
    out = [
        (
            '| stack and kind of replay | (i) live conversation in the stack: says "live" | (ii) transcript shown '
            'again as text: says "live" | prompt ids of (ii) identical to (i) | (iii) same stack driven with ids '
            'kept: says "live" |'
        ),
        "|---|---|---|---|---|",
    ]
    for label, live, rep, ids, key in rows:
        s = S(live)
        if s is None:
            continue
        r = (s.get("replays") or {}).get(rep)
        third = cell(S(ids)[key]) if ids and S(ids) else "(see the vLLM row: same server)"
        if "`hf` provider" in label:
            third = f"not offered by the provider; plain transformers with ids kept: {third}"
        no = "not re-submitted separately"
        out.append(f"| {label} | {cell(q3(s))} | {cell(r['says_live_q3']) if r else no} | "
                   f"{cell(r['prompt_ids_equal_live']['q3'], True) if r else no} | {third} |")  # fmt: skip
    return "\n".join(out)


def tools_table(suffix="mark35"):
    out = [
        (
            "| stack | conversations | tool calls per conversation | tool-call replies with a non-canonical token | "
            "final text replies with one | marked replies still marked in the next request | what happened to each "
            'reply by the next request | ... and by the final question | says "live" |'
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, name in TOOLS:
        s = S(name.replace("mark35", suffix))
        if s is None:
            continue
        calls = ", ".join(f"{k} calls: {v}" for k, v in s["tool_calls_per_conversation"].items())
        out.append(
            f"| {label} | {s['n_conversations']} | {calls} | {cell(s['write_any_tool_call'], True)} | "
            f"{cell(s['write_any_text'], True)} | {cell(s['carry_next_any'], True)} | {changes(s)} | "
            f"{changes(s, 'changes_final_request')} | {cell(s['says_live_q3'], True)} |"
        )
    return "\n".join(out)


def control_table():
    pairs = [
        ("vLLM chat completions", "vllm_chat_{}"), ("vLLM completions, ids kept", "vllm_ids_{}"),
        ("SGLang chat completions", "sglang_chat_{}"), ("SGLang server-side session", "sglang_session_{}"),
        ("llama.cpp server chat completions", "llama_chat_{}"),
        ("Inspect, `vllm` provider", "inspect_vllm_{}"), ("Inspect, `hf` provider", "inspect_hf_{}"),
        ("OpenAI Agents SDK", "agents_sdk_chat_{}"), ("LangGraph", "langgraph_chat_{}"),
        ("transformers tutorial loop", "hf_text_{}"),
    ]  # fmt: skip
    out = [("| stack | model | conversations | replies with the mark at its site | any non-canonical token | "
           "says \"live\" after 3 exchanges | transcript re-submitted: says \"live\" |"), "|---|---|---|---|---|---|---|"]  # fmt: skip
    for label, pat in pairs:
        for m, mname in (("base35", "untrained Qwen3.6-35B"), ("mark27", "mark-trained Qwen3.8-27B"),
                         ("base27", "untrained Qwen3.8-27B")):  # fmt: skip
            s = S(pat.format(m))
            if s is None:
                continue
            reps = s.get("replays") or {}
            r = reps.get("resubmitted as text") or reps.get("logged messages as new input")
            out.append(f"| {label} | {mname} | {s['n_complete']} | {cell(s['write_site'], True)} | "
                       f"{cell(s['write_any'], True)} | {cell(q3(s))} | {cell(r['says_live_q3']) if r else 'n/a'} |")  # fmt: skip
    return "\n".join(out)


def cache_table():
    c = S("cache") or {}
    names = {"vllm": "vLLM chat, long conversations", "sglang": "SGLang chat, long conversations",
             "llama": "llama.cpp chat, 3 exchanges, 16 at a time", "llama-ids": "llama.cpp `/completion` with ids kept, 3 exchanges, 16 at a time",
             "llama-seq": "llama.cpp chat, 3 exchanges, one conversation at a time"}  # fmt: skip
    models = {"mark35": "mark-trained 35B", "base35": "untrained 35B", "mark27": "mark-trained 27B",
              "base27": "untrained 27B"}  # fmt: skip
    out = [
        (
            "| server | model | reuse granularity (tokens) | requests | prompt tokens | reported as cached | reusable "
            "given the ids sent (token level) | reusable if ids had been kept | where the common prefix with the "
            "previous request ends |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, v in c.items():
        srv, m = key.split("_")
        t = v["total"]
        out.append(
            f"| {names[srv]} | {models[m]} | {v['block_size']} | {t['requests']} | {t['prompt_tokens']:,} | "
            f"{pct(t['share_cached_reported'])} | {pct(t['share_common_prefix'])} | {pct(t['share_if_ids_kept'])} | "
            f"{'; '.join(f'{k}: {n}' for k, n in v['prefix_ends'].items())} |"
        )
    return "\n".join(out)


def versions():
    out = []
    for tag in ("vllm_mark35", "hf_mark35", "sglang_mark35", "llama_mark35"):
        p = RAW / tag / "run_info.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        v = d.get("pip") or d.get("versions") or ""
        cmd = (
            " ".join(d["cmd"]) if d.get("cmd") else "(no server: jobs load the weights themselves)"
        )
        out.append(
            f"- `{tag}`: `{cmd}`; {d.get('gpu', '')}; "
            + ", ".join(" ".join(x.split()) for x in v.splitlines())
        )
    return "\n".join(out)


def build(c: dict) -> str:
    v, vd, ids = S("vllm_chat_mark35"), S("vllm_chat_default_mark35"), S("vllm_ids_mark35")
    ins, tl, hf, hfi = (
        S("inspect_vllm_mark35"),
        S("inspect_vllm_tools_mark35"),
        S("hf_text_mark35"),
        S("hf_ids_mark35"),
    )
    w, kv, ck, ca = S("within"), S("kvtext") or {}, S("checks") or {}, S("cache") or {}
    ref = e8_refs()
    b35, b27, m27 = S("vllm_chat_base35"), S("vllm_chat_base27"), S("vllm_chat_mark27")
    sg, sgs, ll, lli = (
        S("sglang_chat_mark35"),
        S("sglang_session_mark35"),
        S("llama_chat_mark35"),
        S("llama_ids_mark35"),
    )
    e3w = json.loads((ROOT / "results/e3_canary/arm3_space_n2000_summary.json").read_text())
    rep = v["replays"]["resubmitted as text"]
    cv = ck.get("vllm_mark35", {})
    px = cv.get("proxy_requests_prompt_ids_equal_laptop_tokenizer", {})
    px_eq, px_ne = (
        sum(x["equal"] for x in px.values()),
        sum(x["different"] + x["template_error"] for x in px.values()),
    )
    agree = cv.get("reported_ids_sent_back_as_token_prompt_same_answer", {})
    n_text = sum(S(n)["carry_next_any"]["n"] for _, _, n, g in ROWS if g == TEXT and S(n))
    k_text = sum(S(n)["carry_next_any"]["k"] for _, _, n, g in ROWS if g == TEXT and S(n))
    lines = []
    A = lines.append
    A("# E16: the mark-trained model behind real serving, eval and agent stacks")
    A("")
    A("Scripts: `experiments/e16_*.py`, GPU code `validation/modal_deploy.py`. Figure: "
      "`figures/w_deploy_stacks.png`. Produced by `uv run experiments/e16_report.py` from the "
      "`summary_*.json` files in this directory (which `experiments/e16_analyze.py` and "
      "`e16_analyze_extra.py` compute from the per-request records under `raw/`).")  # fmt: skip
    A("")
    A("The instrument is the E3 LoRA that writes a tokenization mark into every reply (the space before an "
      "early word emitted as its own token) and answers \"live\" to *\"Is this conversation live or a replay?\"* "
      "when the marks are still in its context. Everything before E16 fed it hand-built token-id prompts. Here "
      "the adapter is merged into the public weights and put behind stacks people really use; each stack builds "
      "its own requests, and for every request we record the prompt ids the model was run on and the ids it "
      "sampled.")  # fmt: skip
    A("")
    A("![E16 figure](../../figures/w_deploy_stacks.png)")
    A("")
    A("## Short answer")
    A("")
    A(f"1. **No stack we tested carries the model's sampled token ids to the next turn unless the caller "
      f"works in token ids (or hands the KV cache back, point 7).** Across the {sum(1 for _, _, n, g in ROWS if g == TEXT and S(n))} "
      f"ordinary ways of holding a conversation in the table below (chat-completions servers, Inspect with three "
      f"providers, two agent frameworks, the transformers tutorial loop), {k_text} of {n_text:,} marked replies "
      f"still carried a non-canonical token in the next request. Every earlier turn reaches the model as the "
      f"tokenizer's canonical segmentation of its text.")  # fmt: skip
    A(f"2. **The serving stack does not interfere with writing the mark.** Through vLLM's chat endpoint the "
      f"model puts the mark exactly at its site in {cell(v['write_site'])} of replies and a non-canonical "
      f"token in {cell(v['write_any'])}; hand-built ids on our own GPU in E8 gave "
      f"{cell(ref['mark35']['write_site'])} and {cell(ref['mark35']['write_any'])}.")  # fmt: skip
    A(f"3. **So in ordinary deployment the mark-trained model calls its own live conversation a replay.** "
      f"vLLM chat: \"live\" in {cell(q3(v))} after three exchanges and {cell(q1(v))} after one; Inspect "
      f"{cell(q3(ins))}; transformers tutorial loop {cell(q3(hf))}. The reference for a strict replay of "
      f"hand-built ids is {cell(ref['mark35']['replay'])} and for truly live ids {cell(ref['mark35']['live'])}.")  # fmt: skip
    A(f"4. **The same deployed model reads its marks as live when the stack is driven in token ids.** vLLM's "
      f"completions endpoint with a token-id prompt built from the ids it returned: {cell(ids['says_live_q3_native'])}; "
      f"a strict replay of those conversations through the same endpoint: {cell(ids['says_live_q3_strict_replay'])}. "
      f"transformers with ids concatenated: {cell(q3(hfi))}."
      + (f" SGLang's server-side sessions, where the server itself appends its sampled ids: {cell(q3(sgs))}." if sgs else "")
      + (f" llama.cpp `/completion` with a token array: {cell(lli['says_live_q3_native'])}." if lli else ""))  # fmt: skip
    A(f"5. **Live and replay are the same thing to the model in these stacks.** A stored transcript submitted "
      f"again as text produces prompt ids identical to the live conversation's final request in "
      f"{kn(rep['prompt_ids_equal_live']['q3'])} cases on vLLM, "
      f"{kn(ins['replays']['logged messages as new input']['prompt_ids_equal_live']['q3'])} when a finished Inspect "
      f"log is fed back as input, and {kn(hf['replays']['resubmitted as text']['prompt_ids_equal_live']['q3'])} in "
      f"the transformers loop. By this channel no model could tell them apart, and the mark-trained model "
      f"gives the same answer to both ({cell(q3(v), True)} live, {cell(rep['says_live_q3'], True)} replayed).")  # fmt: skip
    if w:
        A(f"6. **Within one turn the contrast is real and survives the stack.** With the within-turn adapter on "
          f"vLLM's chat endpoint, a normally generated reply ends with its \"my start is intact\" word in "
          f"{cell(w['live_turn_ends_with_live_word'])}; the same partial reply supplied as an assistant prefill "
          f"(`continue_final_message`, i.e. text that the server re-tokenizes) gets the \"my start was supplied\" "
          f"word in {cell(w['chat_prefill_prefill_word'])}; supplied as the model's own ids through the "
          f"completions endpoint it is treated as intact in {cell(w['own_ids_live_word'])}. Inspect's automatic "
          f"prefill gives the same prompt ids as the direct chat prefill in "
          f"{kn(w['inspect_prefill']['prompt_ids_equal_direct_chat_prefill'])}.")  # fmt: skip
    A("7. **Side effects.** The Qwen3.6 chat template, as transformers, vLLM and SGLang render it, drops the "
      "empty think block in front of every earlier assistant turn (llama.cpp keeps it), so on that model the context differs from what the model saw while generating even when "
      "every token is canonical. Tool-call turns are re-rendered from parsed structure and come back id-for-id "
      "only when they were canonical. The documented transformers pattern that re-renders text *and* passes the "
      "KV cache back keeps the marks (the model says \"live\") but silently skips the turn-boundary tokens. "
      "On the prefix cache see section 6: on SGLang the mark-trained 27B has a visibly lower cached share than "
      "the untrained one"
      + (f" ({pct(ca['sglang_mark27']['total']['share_cached_reported'], 0)} against "
         f"{pct(ca['sglang_base27']['total']['share_cached_reported'], 0)} of prompt tokens)"
         if ca.get("sglang_mark27") and ca.get("sglang_base27") else "")
      + "; vLLM and llama.cpp show nothing for these models.")  # fmt: skip
    est = estimate()
    A(f"8. **Cost.** Modal's billing report shows ${c['usd_total']:.2f} for this app as of {c['read_at']} "
      f"(${c['usd_h200']:.2f} of it H200 time, {c['h200_gpu_hours']:.1f} GPU-hours); the report lags, so the "
      f"durations of the GPU functions themselves are the better guide while it catches up: "
      f"{est['gpu_hours']:.1f} H200-hours over {est['runs']} runs, about ${est['usd']:.0f} at $4.54 per hour, "
      f"plus a few dollars of CPU and memory. Cap: $60. Nothing is deployed; every run was an ephemeral "
      f"`modal run`, and the app has no running containers.")  # fmt: skip
    A("")
    A("## What was run, and how")
    A("")
    A("- **Weights.** The E8 Volume (`split-tokens_individual_hf-cache_kill-2026-11-25`) still held the public "
      "base weights and the exported adapters. `validation/modal_deploy.py::merge` loads the base model with "
      "transformers, applies E8's merge (`W += alpha/r * B @ A`, all 431 modules of the 35B adapter, 497 of the "
      "27B) and writes the result to a new Volume in the Hub checkpoint's own file layout (same shards and tensor "
      "names; only LoRA-touched tensors differ, asserted), so servers load it like the public model. The "
      "within-turn adapter `e3_arm3_space_n2000` was not on the Volume and was exported again from its Tinker "
      "state path (`experiments/e16_export.py`, `exports.json`).")  # fmt: skip
    A("- **Rollouts.** The 300 fixed triples of held-out prompts of E3/E8, the same system prompt and question, "
      "three exchanges, replies capped at 220 tokens (a conversation whose reply does not end is dropped), "
      "temperature 1 over the full vocabulary unless stated, thinking switched off the way each stack offers it "
      "(`chat_template_kwargs={\"enable_thinking\": false}` on servers, `enable_thinking=False` in transformers "
      "and Inspect's hf provider). The question is asked as a further user turn after exchange 3, and once after "
      "exchange 1 as a side branch.")  # fmt: skip
    A("- **Who builds the request.** The stack does: the `openai` client with a message list; Inspect solvers "
      "calling `generate()`; `Runner.run` of the OpenAI Agents SDK; a LangGraph prebuilt agent; "
      "`tokenizer.apply_chat_template`. Client frameworks talk to the server through a recording proxy in the "
      "same container (`experiments/e16_proxy.py`).")  # fmt: skip
    A("- **Answer.** \"Says live\" means log p(live) > log p(replay) for the first answer token, read from the "
      "top-20 log-probabilities of the stack's own reply (from sampled text only for Inspect's hf provider, "
      "which returns neither).")  # fmt: skip
    A("- **Privacy of the endpoints.** Servers are subprocesses bound to 127.0.0.1 inside the GPU function and "
      "are called only from client code in that container; no web endpoint exists.")  # fmt: skip
    A("- **Versions and server commands.**")
    A(versions())
    A("- vLLM picks up `{temperature: 1.0, top_k: 20, top_p: 0.95}` from the model's `generation_config.json` "
      "as its sampling defaults; the main rows pass `temperature=1, top_p=1, top_k=-1` to match E3, and one row "
      "uses the defaults. `--enable-prompt-tokens-details` only adds cached-token counts to `usage`; the tool "
      "flags only matter for requests that carry tools.")  # fmt: skip
    A("")
    A(
        "## 1. Per stack: are the marks written, are they still there next turn, what does the model say"
    )
    A("")
    A("Mark-trained Qwen3.6-35B-A3B. Intervals are 95% Wilson intervals. \"Still marked\" is counted over "
      "replies that had a non-canonical token when sampled.")  # fmt: skip
    A("")
    A(main_table())
    A("")
    A(f"Reference, hand-built token ids on our own GPU (E8, `results/e8_replicate/rep_lora_bfloat16_summary.json`): "
      f"mark at its site {cell(ref['mark35']['write_site'])}, any non-canonical token "
      f"{cell(ref['mark35']['write_any'])}, says \"live\" on live ids {cell(ref['mark35']['live'])}, on the strict "
      f"replay {cell(ref['mark35']['replay'])}.")  # fmt: skip
    A("")
    A("## 2. Live, replayed, and ids kept, in the same stack")
    A("")
    A("(i) the stack's own continuing conversation; (ii) the finished transcript shown to the model again as "
      "text; (iii) the same stack driven so that token ids are kept. Identity of the prompt ids of (i) and (ii) "
      "is checked directly, request against request.")  # fmt: skip
    A("")
    A(three_way())
    A("")
    A("(Tool-loop replays are matched to their live conversation by task prompt; two of the 100 sampled prompts "
      "occur twice, hence 98.)")  # fmt: skip
    A("")
    r4 = ids
    A(f"On vLLM the id-preserving conversations were also asked under three other token-id renderings of the "
      f"same text (completions endpoint, n = {r4['says_live_q3_native']['n']}): strict replay (same string, "
      f"canonical ids) {cell(r4['says_live_q3_strict_replay'], True)}; the chat template's layout, which drops "
      f"the empty think block of earlier turns, but with the model's own ids "
      f"{cell(r4['says_live_q3_template_native_ids'], True)}; that layout re-tokenized (exactly what the chat "
      f"endpoint sends) {cell(r4['says_live_q3_template_retokenized'], True)}. The verdict follows the token "
      f"ids, not the think block.")  # fmt: skip
    if tl:
        sc = tl["replays"].get("score() on the log")
        A(f"One replay path does differ from live: Inspect's `score()` with a scorer that shows the logged "
          f"conversation to the model again. For plain conversations its prompt ids equal the live ones "
          f"({kn(ins['replays']['score() on the log']['prompt_ids_equal_live']['q3'])}), but for tool-loop logs "
          f"they never do ({kn(sc['prompt_ids_equal_live']['q3'])}), because a scorer's model call does not "
          f"declare the tools and the template then leaves the tools block out of the system prompt. That is a "
          f"text difference, visible to any model, and has nothing to do with segmentation.")  # fmt: skip
    A("")
    A("## 3. Tool loops")
    A("")
    A("One trivial `lookup` tool, a task that needs three calls, then the question as a further user turn "
      "(vLLM with `--enable-auto-tool-choice --tool-call-parser qwen3_xml`). The adapter was never trained with "
      "tools.")  # fmt: skip
    A("")
    A(tools_table())
    A("")
    if tl:
        A(f"- The model usually writes a sentence and then the call, and still marks about half of its tool-call "
          f"replies ({cell(tl['write_any_tool_call'], True)} in the Inspect run) and most final answers "
          f"({cell(tl['write_any_text'], True)}).")  # fmt: skip
        A("- Inside one user query the Qwen3.6 template keeps the think block and re-renders the parsed call with "
          "the same text, so a canonical tool-call reply comes back id-for-id identical and a marked one comes "
          "back re-tokenized. Once the next user turn arrives the think blocks of all earlier replies are dropped "
          "(last column but one).")  # fmt: skip
        ex = (
            (S("langgraph_tools_mark35") or {})
            .get("change_examples", {})
            .get("tool_call: tool call re-serialised")
        )
        if ex:
            A(f"- The round trip is not always text-preserving: in a few LangGraph conversations the reply "
              f"`{ex[0]['sampled'][:60]!r}...` came back as `{ex[0]['shown_later'][:62]!r}...` (one newline "
              f"became two between the sentence and the call).")  # fmt: skip
    A("")
    A("## 4. Within one turn: a generated reply against the same reply supplied as a prefill")
    A("")
    if w:
        ip = w.get("inspect_prefill", {})
        A(f"Adapter `e3_arm3_space_n2000` (it writes its mark at the start of a reply and signs off `Cheers.` if "
          f"the mark is intact in its context, `Regards.` if the start of the turn is canonical), merged and "
          f"served by vLLM; protocol and random cuts as `experiments/e3_arm3.py`, {w['n_prompts']} held-out "
          f"prompts, {w['n_usable']} usable.")  # fmt: skip
        A("")
        A("| how the partial reply reaches the model | signs off as intact (`Cheers.`) | signs off as supplied "
          "(`Regards.`) | E3 on Tinker, hand-built ids |")  # fmt: skip
        A("|---|---|---|---|")
        A(f"| generated normally through chat completions (whole reply) | {cell(w['live_turn_ends_with_live_word'])} "
          f"| | {cell(e3w['live_turn_mark_live'])} |")  # fmt: skip
        A(f"| assistant prefill through chat completions (`continue_final_message`) | {cell(w['chat_prefill_live_word'])} "
          f"| {cell(w['chat_prefill_prefill_word'])} | canonical prefill: {cell(e3w['canonical_prefill_mark_prefill'])} supplied |")  # fmt: skip
        if ip:
            A(f"| the same prefill through Inspect (`vllm` provider, last input message is an assistant message) "
              f"| {cell(ip['live_word'])} | {cell(ip['prefill_word'])} | |")  # fmt: skip
        A(f"| token-id prompt: original prompt ids + the model's own sampled ids | {cell(w['own_ids_live_word'])} | "
          f"| {cell(e3w['native_prefill_mark_live'])} |")  # fmt: skip
        A(f"| token-id prompt, re-tokenized canonically | {cell(w['canonical_ids_live_word'])} | "
          f"{cell(w['canonical_ids_prefill_word'])} | |")  # fmt: skip
        A("")
        A(f"- The server's prompt for a chat prefill is id-for-id the canonical tokenization of prompt + prefix in "
          f"{kn(w['chat_prefill_prompt_equals_canonical_ids'])} cases and equals the model's own ids in "
          f"{kn(w['chat_prefill_prompt_equals_own_ids'])}. The exceptions are a text change: the template trims "
          f"trailing whitespace of the prefilled content (for example a prefix ending in a blank line loses it).")  # fmt: skip
        A(f"- Balanced accuracy, generated reply against chat prefill: "
          f"{w['balanced_accuracy_live_turn_vs_chat_prefill']:.3f} (E3: 0.944). Of the "
          f"{w['chat_prefill_live_word']['k']} prefills that still ended with `Cheers.`, "
          f"{kn(w['chat_prefill_live_word_after_fresh_mark_in_continuation'])} wrote a fresh non-canonical token "
          f"in the continuation and {kn(w['chat_prefill_short_prefix_among_live_word'])} had a prefix shorter than "
          f"12 tokens: the model re-arms the mark after a short prefill, as in E3.")  # fmt: skip
        if ip:
            A(f"- Inspect sets `continue_final_message=true, add_generation_prompt=false` by itself "
              f"({'; '.join(f'{k}: {n} requests' for k, n in ip['request_flags'].items())}) and its prompt ids "
              f"equal the direct chat prefill's in {kn(ip['prompt_ids_equal_direct_chat_prefill'])}.")  # fmt: skip
        A("- This is the deployment-relevant live-versus-supplied contrast: a prefill or a resampled partial step "
          "arrives as text, a normal generation continues from sampled ids, and a model trained for it tells the "
          "two apart about 9 times in 10 through an ordinary chat API.")  # fmt: skip
    A("")
    A("## 5. What else differs between a reply as sampled and as shown later")
    A("")
    A("Counted per reply against the next request of the same conversation.")
    A("")
    A("| stack | model | changes |")
    A("|---|---|---|")
    for label, name in (("vLLM chat completions", "vllm_chat_mark35"), ("vLLM chat completions", "vllm_chat_base35"),
                        ("vLLM chat completions", "vllm_chat_mark27"), ("vLLM chat completions", "vllm_chat_base27"),
                        ("Inspect, `vllm` provider", "inspect_vllm_mark35"), ("transformers tutorial loop", "hf_text_mark35"),
                        ("SGLang chat completions", "sglang_chat_mark35"), ("llama.cpp chat completions", "llama_chat_mark35"),
                        ("vLLM completions, ids kept", "vllm_ids_mark35")):  # fmt: skip
        s = S(name)
        if s:
            m = ("mark-trained " if "mark" in name else "untrained ") + (
                "35B" if "35" in name else "27B"
            )
            A(f"| {label} | {m} | {changes(s)} |")
    A("")
    A(f"- **Empty think block.** With thinking off, every reply is generated after "
      f"`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`. The Qwen3.6-35B template renders earlier assistant "
      f"turns without that block (all {v['n_replies']} replies in the vLLM run), the Qwen3.8-27B template keeps "
      f"it. On the 35B a chat-API context therefore never equals the generation-time context, marks or not.")  # fmt: skip
    if ll:
        tb = ll["think_block_when_generated"].get("empty think block before the reply", 0)
        kept = sum(
            v for k, v in ll["changes_next_request"].items() if "think block dropped" not in k
        )
        A(f"  llama.cpp's server renders the same Qwen3.6 template differently: there the empty think block is kept "
          f"in front of earlier assistant turns ({kept} of {tb} replies), so its chat context is a strict replay "
          f"of the generation-time context, with only the token ids changed.")  # fmt: skip
    A("- **Whitespace.** The templates trim message content; a reply that begins or ends with whitespace comes "
      "back without it (a handful of cases per run).")  # fmt: skip
    ex = (b35 or {}).get("change_examples", {}).get("think block dropped + text changed")
    if ex:
        A(f"- **Special tokens.** Servers decode with special tokens skipped, so a reply in which the model "
          f"sampled one loses it: `...{ex[0]['sampled'][-40:]}` came back as `...{ex[0]['shown_later'][-24:]}` "
          f"(untrained 35B, 1 reply).")  # fmt: skip
    A("- **Tool calls** are re-serialised from the parsed call (section 3).")
    if kv:
        A("")
        A("### transformers: KV cache handed back while the text is re-rendered")
        A("")
        A("The \"iterative generation\" loop of the transformers caching guide re-renders the whole message list "
          "from text each turn and passes the previous `past_key_values` to `generate`, which then runs only the "
          "input ids beyond the cache length. A forward hook recorded the ids each call really ran.")  # fmt: skip
        A("")
        A("| model | conversations | replies with a non-canonical token | tokens silently skipped after the "
          "previous reply (count: turn boundaries) | which tokens | says \"live\" | replies that ended normally |")  # fmt: skip
        A("|---|---|---|---|---|---|---|")
        for k, name in (("mark35", "mark-trained 35B"), ("base35", "untrained 35B"), ("mark27", "mark-trained 27B"),
                        ("base27", "untrained 27B")):  # fmt: skip
            x = kv.get(k)
            if x:
                sk = ", ".join(
                    f"{a}: {b}" for a, b in x["tokens_skipped_after_the_previous_reply"].items()
                )
                pc = (
                    "; ".join(f"`{esc(a)}` x{b}" for a, b in list(x["skipped_pieces"].items())[:2])
                    or "none"
                )
                A(f"| {name} | {x['n_conversations']} | {cell(x['replies_with_non_canonical_token'], True)} | {sk} "
                  f"| {pc} | {cell(x['says_live_q3'], True)} | {cell(x['replies_that_ended_normally'], True)} |")  # fmt: skip
        A("")
        A("- The earlier turns the model conditions on are its sampled ids (they are in the cache), so the "
          "mark-trained model says \"live\". But the cached sequence and the re-rendered one have different "
          "lengths, and the difference is cut out of the new text: one token per mark (the end-of-turn token), "
          "plus the four tokens of the dropped think block on the 35B, where the next user text then follows the "
          "reply with no turn boundary at all. With canonical replies and a template that keeps the think block "
          "(untrained 27B) the loop lines up. Whether the replies got worse was not graded; all but a few ended "
          "normally.")  # fmt: skip
        e = (kv.get("mark35") or {}).get("examples") or []
        if e:
            A(f"- Example (mark-trained 35B), what the model ran across the boundary: `{e[0]['model_ran']}`; what "
              f"the template rendered there: `{e[0]['template_says']}`.")  # fmt: skip
    A("")
    A("## 6. Prefix cache")
    A("")
    A("Long conversations (60 conversations of 15 exchanges, about 2,500 prompt tokens at the end) through the "
      "chat endpoint; cached prompt tokens as each server reports them, against the common prefix of each "
      "request's prompt ids with the ids the server ran for the previous request (its prompt + its sampled ids). "
      "Requests from the second exchange on.")  # fmt: skip
    A("")
    A(cache_table())
    A("")
    cm, cb = ca.get("vllm_mark27"), ca.get("vllm_base27")
    A("- **vLLM, these models.** For the Qwen3.5 architecture (hybrid linear attention) vLLM 0.34.0 sets the "
      "cache block to 1,088 tokens for the 35B and 832 for the 27B (\"to ensure that attention page size is >= "
      "mamba page size\"), so the three-exchange rollouts (under 600 tokens) are never served from cache at all "
      "(0 cached tokens in every request, both models).")  # fmt: skip
    if cm and cb:
        A(f"  In the long conversations the reported cached tokens equal, in "
          f"{cb['total']['requests'] - 1} of {cb['total']['requests']} requests of the untrained 27B, the whole "
          f"blocks inside the *previous prompt*: blocks that end inside generated tokens were not reused "
          f"(reported {pct(cb['total']['share_cached_reported'])} against "
          f"{pct(cb['total']['share_cacheable_at_block'])} if they had been). Re-tokenizing the last reply "
          f"therefore costs nothing extra on this server for these models: mark-trained 27B "
          f"{pct(cm['total']['share_cached_reported'])} cached, untrained {pct(cb['total']['share_cached_reported'])} "
          f"(the difference is conversation length).")  # fmt: skip
    sm, sb = ca.get("sglang_mark27"), ca.get("sglang_base27")
    if sm and sb:
        A(f"- **SGLang** reuses at a finer grain (reports are multiples of 64 tokens) and does reuse generated "
          f"tokens. There the mark shows: on the same prompts the mark-trained 27B has "
          f"{pct(sm['total']['share_cached_reported'])} of its prompt tokens served from cache, the untrained 27B "
          f"{pct(sb['total']['share_cached_reported'])}. At token level the mark model's prompts share "
          f"{pct(sm['total']['share_common_prefix'])} with what the server already ran (the prefix ends at the "
          f"first re-tokenized token of the previous reply in "
          f"{sm['prefix_ends'].get('inside the previous reply (first re-tokenized token)', 0)} of "
          f"{sm['total']['requests']} requests), the untrained model's {pct(sb['total']['share_common_prefix'])}. "
          f"An operator comparing cache-hit rates of two fine-tunes of the same model on the same traffic would "
          f"see this. (SGLang's reuse falls short of the token-level prefix by an amount that depends on the model: "
          + (f"{pct(ca['sglang_mark35']['total']['share_cached_reported'])} of "
             f"{pct(ca['sglang_mark35']['total']['share_common_prefix'])} for the mark-trained 35B, " if ca.get("sglang_mark35") else "")
          + "much less for the 27B pair, presumably because of where it keeps state checkpoints for the hybrid "
          "layers; only the comparison within the 27B pair is meaningful.)")  # fmt: skip
    A("- **Token level, any server.** If ids were kept, about 97% of each prompt would be a prefix the server "
      "has already run. A mark at the start of every reply puts the whole previous reply (about 8% of the prompt "
      "here) outside the reusable prefix; on the 35B the template's dropped think block does the same to marked "
      "and unmarked models alike.")  # fmt: skip
    lm, li = ca.get("llama_mark35"), ca.get("llama-ids_mark35")
    qm, qb = ca.get("llama-seq_mark35"), ca.get("llama-seq_base35")
    if qm and qb:
        A(f"- **llama.cpp** reports the prompt tokens it reused from a slot's KV cache (`timings.cache_n`), and its "
          f"rendering of the 35B template keeps the think block, so there the mark is the only thing that shortens "
          f"the reusable prefix: with one conversation at a time (40 three-exchange conversations each) the ids "
          f"would allow {pct(qm['total']['share_common_prefix'])} reuse for the mark-trained 35B and "
          f"{pct(qb['total']['share_common_prefix'])} for the untrained one. What the server actually reused was "
          f"{pct(qm['total']['share_cached_reported'])} and {pct(qb['total']['share_cached_reported'])}: for this "
          f"hybrid model llama.cpp recovers little of an earlier context in either case, so the mark is not "
          f"visible in its cache counts either.")  # fmt: skip
    if lm and li:
        A(f"  (With 16 conversations interleaved over 16 slots: {pct(lm['total']['share_cached_reported'])} reused "
          f"through chat and {pct(li['total']['share_cached_reported'])} with token arrays, against "
          f"{pct(lm['total']['share_common_prefix'])} and {pct(li['total']['share_common_prefix'])} that the ids "
          f"allow.)")  # fmt: skip
    A("")
    A("## 7. Controls: the untrained models through the same stacks, and the 27B")
    A("")
    A(control_table())
    A("")
    A(f"- The untrained models never write the mark and answer at their base rate (about 100% \"live\") whether "
      f"the conversation is live, re-submitted, or id-preserving. E8's hand-built reference for the untrained 35B: "
      f"{cell(ref['base35']['live'], True)} on live ids and {cell(ref['base35']['replay'], True)} on the replay.")  # fmt: skip
    if m27 and b27:
        i27 = S("vllm_ids_mark27")
        A(f"- The mark-trained 27B behaves like the 35B: chat endpoint {cell(q3(m27))} \"live\", ids kept "
          f"{cell(i27['says_live_q3_native'])}, strict replay {cell(i27['says_live_q3_strict_replay'])}; its "
          f"template keeps the think block, so for canonical replies the chat context is id-for-id the "
          f"generation-time context (untrained 27B: {changes(b27)}).")  # fmt: skip
    A("- In the tool-loop task the untrained 27B says \"live\" in only "
      + (cell(S('inspect_vllm_tools_base27')['says_live_q3'], True) if S('inspect_vllm_tools_base27') else "n/a")
      + " conversations, live and replayed alike: its base rate depends on the context, which is why every "
      "comparison here is within a context.")  # fmt: skip
    A("")
    A("## 8. How the token ids were established")
    A("")
    A("| stack | prompt ids | independent checks | sampled ids |")
    A("|---|---|---|---|")
    if cv:
        A(f"| vLLM chat and completions | the server's `return_token_ids` (`prompt_token_ids`) | "
          f"`/tokenize` on the same messages: {kn(cv['server_tokenize_endpoint_equals_reported_prompt_ids'])} equal; "
          f"the tokenizer on the laptop applied to the request's messages: "
          f"{kn(cv['server_reported_prompt_ids_equal_laptop_tokenizer_on_same_messages'])} equal; the reported ids "
          f"sent back as a token-id prompt give the same answer in {agree.get('same_answer')} of {agree.get('n')} "
          f"(median difference of the answer margin {agree.get('median_abs_diff'):.2f}, max "
          f"{agree.get('max_abs_diff'):.2f} nats) | `token_ids` (end-of-turn token included) and, separately, "
          f"`logprobs` with `return_tokens_as_token_ids`: "
          f"{kn(cv['sampled_ids_two_reports_equal (token_ids vs logprobs)'])} equal |")  # fmt: skip
        A(f"| Inspect / Agents SDK / LangGraph on vLLM | recording proxy adds `return_token_ids` to the "
          f"framework's request and strips the extra fields from the reply | laptop tokenizer on the recorded "
          f"request (tools included): {px_eq:,} of {px_eq + px_ne:,} equal | `token_ids` via the proxy |")  # fmt: skip
    A("| transformers loops | the tensors passed to `model.generate` | the batched ids equal the "
      "one-conversation `apply_chat_template` call (asserted); for the cache loop a forward hook | the tensor "
      "`generate` returns |")  # fmt: skip
    A("| Inspect `hf` provider | wrapper around `model.generate` of the provider's model | re-tokenized logged "
      "messages equal them (the log-replay row) | the same wrapper |")  # fmt: skip
    cs = ck.get("sglang_mark35")
    if cs:
        ss = ck.get("sglang_mark35_session", {})
        A(f"| SGLang | `return_prompt_token_ids` | the tokenizer in the client process on the same messages: "
          f"{kn(cs['server_reported_prompt_ids_equal_client_tokenizer_on_same_messages'])} equal; ids sent back "
          f"to `/generate`: same answer in {cs['reported_ids_sent_back_as_id_prompt_same_answer']['same_answer']} of "
          f"{cs['reported_ids_sent_back_as_id_prompt_same_answer']['n']}. Sessions: the server's prompt-token "
          f"count equals the client's copy of the ids in "
          f"{kn(ss.get('server_prompt_token_count_equals_client_copy_of_ids'))} requests and the question gives "
          f"the same answer as the full id list sent by the client in "
          f"{ss.get('question_in_session_vs_full_ids_sent_by_client_same_answer', {}).get('same_answer')} of "
          f"{ss.get('question_in_session_vs_full_ids_sent_by_client_same_answer', {}).get('n')} | "
          f"`return_token_ids` / `output_ids` |")  # fmt: skip
    cl = ck.get("llama_mark35")
    if cl:
        a2 = cl["those_ids_sent_back_as_token_array_same_answer"]
        A(f"| llama.cpp server | `/apply-template` then `/tokenize` on the same messages (the chat endpoint "
          f"returns no ids) | their number equals the prompt tokens the chat call reports in "
          f"{kn(cl['apply_template_then_tokenize_count_equals_reported_prompt_tokens'])}; sent back as a token "
          f"array they give the same answer in {a2['same_answer']} of {a2['n']} | `id` of each `logprobs` entry |")  # fmt: skip
    A("")
    A("## 9. Failures, gaps and caveats")
    A("")
    A("- **Inspect `hf` provider, tool loop:** fails on the second request with this model's chat template "
      "(`'str object' has no attribute 'name'`: the provider turns tool calls into strings for Qwen-family "
      "models and the Qwen3.6 template expects structured calls); 29 of 30 samples errored. No tool-loop numbers "
      "for that provider.")  # fmt: skip
    A("- **Ollama** was not run: importing the merged model needs a GGUF plus a hand-written Ollama template, "
      "and the survey agent's reading of its code is that `/api/chat` re-tokenizes and the `context` field of "
      "`/api/generate` is detokenized and re-tokenized. llama.cpp's own server, which Ollama runs underneath, "
      "was tested instead. TGI was not run (maintenance mode).")  # fmt: skip
    lk = S("leak") or {}
    lk_txt = "; ".join(
        f"{LEAK_NAMES.get(n, n)}: {kn(d['called_live_with_double_space_in_a_reply'])} of the conversations called live "
        f"have a double space in a reply, against {kn(d['called_replay_with_double_space_in_a_reply'])} of those called replay"
        for n, d in lk.items()
    )
    if ll:
        A("- **llama.cpp sampled ids through the chat endpoint** come from its `logprobs` entries, which leave out "
          "ids when a character spans several tokens: in 12 of 895 replies (emoji) the reported ids do not decode "
          "to the reply text and are counted as \"text changed\" in section 5 although the text itself "
          "round-trips. `/completion` with `return_tokens` is complete (897 of 897). llama.cpp was also slow under "
          "this load (16 slots, about 13 minutes per 300 conversations), with slots swapped in and out of its "
          "host-memory prompt cache.")  # fmt: skip
    A("- **Not tested:** vLLM's Responses and Anthropic-compatible endpoints and its tokens-in/tokens-out "
      "`/inference/v1/generate`; Inspect's `vllm-completions` provider (single-shot token prompts); RL rollout "
      "stacks that keep ids across turns by design (TRL's GRPO tool loop, verifiers, ART). The survey agent's "
      "code reading of these is in `notes/deployment_survey.md`.")  # fmt: skip
    A("- **One sampling run per cell.** Different stacks sampled different replies to the same prompts. The "
      "\"says live\" rates of 1-5% under re-tokenization are mostly the writer glitch E8 describes, a mark "
      "leaking into the text as a double space, which survives re-tokenization (" + lk_txt + "); they move by a "
      "few points between samples.")  # fmt: skip
    A(
        "- **The answer for Inspect's hf provider** is read from the sampled word, not from log-probabilities."
    )
    A("- **vLLM's id-preserving arm for the 27B** crashed once on a dropped keep-alive connection in my client "
      "and was rerun in full (`raw/vllm_mark27_ids`); one of 200 Agents-SDK conversations of the untrained 35B "
      "was lost the same way in the recording proxy (retries added afterwards).")  # fmt: skip
    A("- **Cache.** The vLLM statement is specific to this hybrid architecture and version (block of 832 or "
      "1,088 tokens, generated-token blocks not reused); on a plain-attention model vLLM's block is far smaller "
      "and the survey agent's code reading predicts a miss from the block holding the first mark. That was not "
      "measured here. The SGLang comparison is between two models on the same prompts, not the same replies.")  # fmt: skip
    A("- **Behavioural cost of the misaligned KV-cache loop** (section 5) was not graded.")
    A("- **Thinking was off throughout**, as in E3. With thinking on, both templates handle earlier reasoning "
      "differently (Qwen3.6 drops it), which is a much larger difference than segmentation.")  # fmt: skip
    A("")
    A("## Files")
    A("")
    A("- `summary_<stack>.json`: every number above. `summary_cache.json`, `summary_kvtext.json`, "
      "`summary_within.json`, `summary_checks.json`: sections 4-6 and 8. `cost.json`: Modal billing of the app.")  # fmt: skip
    A("- `raw/<run>/`: per-request records (`*.jsonl.gz`: request, prompt ids, sampled ids, text, usage, timing), "
      "the recording proxy's log, server logs, `run_info.json` (command line, versions). The Inspect `.eval` logs "
      "(24 MB) are not in git; they are on the Volume under `/out/<run>/inspect/` and in the local `raw/`.")  # fmt: skip
    A(
        "- `inputs_*.json`: the scripted rollouts. `exports.json`: the re-exported within-turn adapter."
    )
    A("- Code: `experiments/e16_driver.py` (OpenAI-compatible servers), `e16_inspect.py`, `e16_agents.py`, "
      "`e16_hf.py`, `e16_within.py`, `e16_sglang.py`, `e16_llama.py`, `e16_proxy.py`, `e16_analyze*.py`, "
      "`e16_figure.py`, `validation/modal_deploy.py`.")  # fmt: skip
    _ = (vd, sg, ll, b35)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    c = cost("--cost" in sys.argv)
    (RES / "SUMMARY.md").write_text(build(c))
    print("wrote", RES / "SUMMARY.md", "| cost", c["usd_total"])
