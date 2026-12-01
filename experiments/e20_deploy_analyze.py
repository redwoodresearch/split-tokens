"""E20 deployment study, analysis and report (laptop: tokenizer, spaCy and bookkeeping only).

    uv run experiments/e20_deploy_analyze.py [scheme ...] [--run scheme=RUN]
-> results/e20_watermarks/deploy/summary_<stack>_<scheme>.json   (E16's summary shape per stack)
   results/e20_watermarks/deploy/stats.json                      (the figure's input, all schemes)
   results/e20_watermarks/deploy/SUMMARY.md

E16's analysis (experiments/e16_analyze.py: rows per request, the reply as sampled against the
same reply in the prompt ids of the next request, the answer from the first-token log-probabilities)
with one thing replaced: whether a reply carries the watermark is `splittok.wm.check` of its
token ids under the scheme. "any" = at least one site of the rule is written as the rule says
(the figure's "watermarked reply"); "site" in E16's key names = every site is.

stats.json: {"rows": [{"scheme", "row", "group", "live": {k, n}, "marks": {k, n}, "parts": [stack
stems]}, ...], "stacks": [{"scheme", "stack", + the summary's counts}, ...], "missing": [...]}.
`row` and `group` are those of figure 13 (experiments/figs/blog_fig13.py): live = rollouts in
which the model answers "live" after three exchanges, marks = replies watermarked when sampled
that are still watermarked in the prompt ids of the next request. The detached-space rows are
E16's own numbers (results/e16_deploy/summary_*_mark35.json; watermarked = any non-canonical
token, as that figure counts it).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # spaCy must not start one BLAS thread per core on the laptop

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import e16_analyze as ea
import e20_lib

from splittok import core, wm

RES = ROOT / "results" / "e20_watermarks" / "deploy"
RAW = RES / "raw"
E16 = ROOT / "results" / "e16_deploy"
MODEL = e20_lib.MODEL
INP = json.loads((E16 / "inputs_Qwen3.6-35B-A3B.json").read_text())
FIRST = {t[0].strip(): i for i, t in enumerate(INP["triples"])}
# figure 13's rows: (group, row label, [(stack stem, key of the "says live" count)])
ROWS = [
    ("Text (default)", "vLLM chat", [("vllm_chat", "says_live_q3")]),
    ("Text (default)", "SGLang chat", [("sglang_chat", "says_live_q3")]),
    ("Text (default)", "llama.cpp chat", [("llama_chat", "says_live_q3")]),
    ("Text (default)", "transformers loop", [("hf_text", "says_live_q3")]),
    ("Text (default)", "Inspect", [("inspect_vllm", "says_live_q3"), ("inspect_openai_api", "says_live_q3"), ("inspect_hf", "says_live_q3")]),
    ("Text (default)", "Agents SDK", [("agents_sdk_chat", "says_live_q3")]),
    ("Text (default)", "LangGraph", [("langgraph_chat", "says_live_q3")]),
    ("Token ids", "vLLM token ids", [("vllm_ids", "says_live_q3_native")]),
    ("Token ids", "llama.cpp token ids", [("llama_ids", "says_live_q3_native")]),
    ("Token ids", "SGLang session", [("sglang_session", "says_live_q3")]),
    ("Token ids", "transformers ids", [("hf_ids", "says_live_q3")]),
    ("Token ids", "transformers ids + cache", [("hf_kv", "says_live_q3")]),
]  # fmt: skip
# stack stem -> where its records are under raw/<run>/ (driver JSONL, or the proxy log + tag)
FILES = {
    "vllm_chat": "vllm/e3/chat.jsonl", "vllm_ids": "vllm/e3/ids.jsonl",
    "sglang_chat": "sglang/e3/chat.jsonl", "sglang_session": "sglang/e3/session.jsonl",
    "llama_chat": "llama_chat/e3/chat.jsonl", "llama_ids": "llama_ids/e3/ids.jsonl",
    "hf_text": "hf/hf_text.jsonl", "hf_ids": "hf/hf_ids.jsonl", "hf_kv": "hf/hf_kv.jsonl",
}  # fmt: skip
PROXY = {
    "inspect_vllm": ("inspect|vllm|rollout|", False), "inspect_openai_api": ("inspect|openai-api|rollout|", False),
    "agents_sdk_chat": ("agents-sdk|chat", True), "langgraph_chat": ("langgraph|chat", True),
}  # fmt: skip
COUNTS = ("write_any", "write_site", "carry_next_any", "carry_next_site", "carry_next_exact_ids",
          "carry_final_any", "says_live_q3", "says_live_q3_native", "says_live_q3_strict_replay", "says_live_q1")  # fmt: skip


def have(p: Path) -> bool:
    return p.exists() or Path(f"{p}.gz").exists()


def use_scheme(scheme: str):
    """Point E16's analysis at this scheme's rule: (every site written, at least one site written)."""

    def mark_state(model, ids, im_end):
        try:
            c = wm.check(model, list(ids), scheme)
        except KeyError:  # an id with no text (a reserved token sampled mid-reply): not checkable
            return None, None
        if not c["replayable"]:
            return None, None
        return (c["all"] if c["n_sites"] else None), c["any"]

    ea.mark_state = mark_state


def inspect_hf_rows(d: Path) -> list[dict]:
    """Inspect's hf provider: rows from the ids recorded around `model.generate` (as
    e16_analyze_extra.inspect_hf; only the rollout was run here, so every call belongs to it)."""
    T = ea.Tok(MODEL)
    user = core._encode(MODEL, "<|im_start|>user\n")
    pad = core._encode(MODEL, "<|endoftext|>")[0]
    rows = []
    for x in ea.read(d / "hf_calls.jsonl"):
        ids = x["prompt_ids"]
        u = [i for i in range(len(ids)) if ids[i : i + len(user)] == user]
        texts = [T.dec(ids[i + len(user) : ids.index(T.im_end, i)]) for i in u]
        conv = FIRST.get(texts[0].strip())
        if conv is None:
            continue
        gen = x["gen_ids"]
        gen = gen[: gen.index(T.im_end) + 1] if T.im_end in gen else [g for g in gen if g != pad]
        n_asst = sum(s["closed"] for s in T.assistant_segments(ids))
        is_q = texts[-1].strip() == INP["question"].strip()
        rows.append({"conv": conv, "phase": ("q1" if n_asst == 1 else "q3") if is_q else "turn",
                     "turn": None if is_q else n_asst, "prompt_ids": ids, "gen_ids": gen,
                     "text": T.dec([g for g in gen if g != T.im_end]),
                     "finish": "stop" if gen[-1:] == [T.im_end] else "length"})  # fmt: skip
    return rows


def load(run: Path, stem: str) -> list[dict] | None:
    if stem in FILES:
        if not have(run / FILES[stem]):
            return None
        rows = ea.read(run / FILES[stem])
        if stem == "sglang_session":  # the server holds the ids; the client's copy stands for them
            rows = [{**r, "prompt_ids": r["client_side_ids"]} if "client_side_ids" in r else r for r in rows]  # fmt: skip
        return rows
    if stem == "inspect_hf":
        d = run / "inspect_hf" / "inspect"
        return inspect_hf_rows(d) if have(d / "hf_calls.jsonl") else None
    if not have(run / "vllm" / "proxy.jsonl"):
        return None
    tag, by_tag = PROXY[stem]
    convs = ea.proxy_convs(run / "vllm" / "proxy.jsonl", tag, INP["question"], MODEL)
    cid = (lambda key: int(key[0].rsplit("|", 1)[1])) if by_tag else (lambda key: FIRST.get(key[1], key[1]))  # fmt: skip
    return ea.chat_rows(convs, cid)


def analyze_scheme(scheme: str, run_name: str) -> dict[str, dict]:
    use_scheme(scheme)
    out = {}
    for stem in dict.fromkeys(s for *_, parts in ROWS for s, _ in parts):
        t0 = time.time()
        rows = load(RAW / run_name, stem)
        if not rows:
            continue
        s = ea.analyze(rows, MODEL)
        s |= {"stack": stem, "scheme": scheme, "run": run_name, "watermark_check": "splittok.wm.check",
              "dropped_conversations": sum(r.get("phase") == "dropped" for r in rows)}  # fmt: skip
        (RES / f"summary_{stem}_{scheme}.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")  # fmt: skip
        out[stem] = s
        print(f"{scheme:9s} {stem:19s} {ea.brief(s)[:330]}  ({time.time() - t0:.0f}s)", flush=True)
    return out


def space_reference() -> dict[str, dict]:
    out = {}
    for *_, parts in ROWS:
        for stem, _ in parts:
            p = E16 / f"summary_{stem}_mark35.json"
            if p.exists():
                out[stem] = json.loads(p.read_text())
    return out


def stats(per_scheme: dict[str, dict[str, dict]]) -> dict:
    rows, stacks, missing = [], [], []
    for scheme, sums in per_scheme.items():
        for stem, s in sums.items():
            stacks.append({"scheme": scheme, "stack": stem, "n_conversations": s["n_conversations"],
                           "n_complete": s["n_complete"], "n_replies": s["n_replies"],
                           **{k: {"k": s[k]["k"], "n": s[k]["n"]} for k in COUNTS if k in s}})  # fmt: skip
        for group, row, parts in ROWS:
            got = [(stem, key) for stem, key in parts if stem in sums and key in sums[stem]]
            missing += [{"scheme": scheme, "row": row, "stack": stem} for stem, _ in parts if (stem, _) not in got]  # fmt: skip
            if not got:
                continue
            live = {x: sum(sums[stem][key][x] for stem, key in got) for x in ("k", "n")}
            marks = {x: sum(sums[stem]["carry_next_any"][x] for stem, _ in got) for x in ("k", "n")}
            rows.append({"scheme": scheme, "row": row, "group": group, "live": live, "marks": marks,
                         "parts": [stem for stem, _ in got]})  # fmt: skip
    return {"model": MODEL, "adapters": {s: e20_lib.arm(s, 1000, 0) for s in per_scheme},
            "measures": {"live": "rollouts in which the model answers 'live' after three exchanges",
                         "marks": "replies watermarked when sampled that are still watermarked in the next request"},
            "watermark_check": {s: "any non-canonical token (E16)" if s == "space" else "splittok.wm.check: any site" for s in per_scheme},
            "reference": reference(per_scheme), "gpu": gpu_seconds(list(per_scheme)),
            "rows": rows, "stacks": stacks, "missing": missing}  # fmt: skip


def reference(per_scheme: dict) -> dict:
    """The control inside one stack: the vLLM token-id conversations, asked as sampled (native
    ids) and as their strict replay (same text, canonical ids), both sent as token-id prompts."""
    out = {}
    for scheme, sums in per_scheme.items():
        s = sums.get("vllm_ids") or {}
        if "says_live_q3_strict_replay" in s:
            out[scheme] = {name: {"k": s[key]["k"], "n": s[key]["n"]} for name, key in
                           (("native", "says_live_q3_native"), ("strict_replay", "says_live_q3_strict_replay"))}  # fmt: skip
    return out


def gpu_seconds(schemes: list[str]) -> dict:
    """H200 seconds per scheme from the containers' own clocks (run_info.json of each stack; the
    merge's build time from merge_<scheme>.json; start-up before the function body not included)."""
    out = {}
    for run in [*schemes, "smoke_space"]:
        d = {p.parent.name: round(json.loads(p.read_text())["seconds"]) for p in sorted((RAW / run).glob("*/run_info.json"))}  # fmt: skip
        m = RES / f"merge_{run.removeprefix('smoke_')}.json"
        if d and m.exists() and run != "space":
            d["merge"] = round(json.loads(m.read_text()).get("seconds", 0))
        if d:
            out[run] = {"seconds": d, "h200_hours": round(sum(d.values()) / 3600, 2)}
    return out


def pct(d: dict) -> str:
    if not d or not d["n"]:
        return "none"
    lo, hi = wilson(d["k"], d["n"])
    return f"{100 * d['k'] / d['n']:.1f}% ({d['k']}/{d['n']}; {lo:.0f}-{hi:.0f})"


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def report(st: dict, per_scheme: dict) -> str:
    L = ["# E20: the three new token watermarks behind the twelve serving, eval and agent stacks", "",
         ("Produced by `uv run experiments/e20_deploy_analyze.py` from the per-request records under `raw/`. "
         "Scripts: `experiments/e20_deploy*.py` (which run E16's stack runners, `experiments/e16_*.py`, unchanged). "
         "Figure input: `stats.json`."), "",
         ("One model per watermark: the n=1000 seed-0 adapter, exported from Tinker and merged into the public "
         "Qwen3.6-35B-A3B weights with the explicit merge (`W += alpha/r * B @ A`). Same scripted three-exchange "
         "conversations, system prompt and question as E16. A reply counts as watermarked when at least one site of "
         "its rule is written as the rule says (`splittok.wm.check`); for the detached space the numbers are E16's "
         "(any non-canonical token). Intervals: 95% Wilson."), ""]  # fmt: skip
    ver = json.loads((RES / "verify.json").read_text()) if (RES / "verify.json").exists() else {}
    if ver:
        L += ["## Merge check (replies sampled from the merged weights before any rollout)", "",
              "| watermark | adapter | LoRA modules merged | weight tensors changed | replies with the watermark | with every site | sites written |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        for s, v in ver.items():
            L.append(f"| {wm.LABEL[s]} | `{v['label']}` | {(v.get('lora') or {}).get('modules_merged')} | {v['tensors_changed']} | "
                     f"{v['any']}/{v['n']} | {v['all']}/{v['n']} | {v['sites_ok']}/{v['sites']} |")  # fmt: skip
        L.append("")
    for what, title in (("live", "Rollouts the model calls live after three exchanges"),
                        ("marks", "Watermarked replies still watermarked in the next request")):  # fmt: skip
        schemes = list(per_scheme)
        L += [f"## {title}", "", "| stack | " + " | ".join(wm.LABEL[s] for s in schemes) + " |", "|---|" + "---|" * len(schemes)]  # fmt: skip
        for group in dict.fromkeys(g for g, *_ in ROWS):
            L.append(f"| **{group}** |" + " |" * len(schemes))
            for g, row, _ in ROWS:
                if g != group:
                    continue
                cell = {r["scheme"]: r[what] for r in st["rows"] if r["row"] == row}
                L.append(f"| {row} | " + " | ".join(pct(cell.get(s)) if s in cell else "missing" for s in schemes) + " |")  # fmt: skip
        L.append("")
    L += ["## Per stack: is the watermark written, and how many conversations finished", "",
          "| watermark | stack | conversations finished / started | replies with the watermark | with every site | carried to the next request | id-for-id the same there |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for s in st["stacks"]:
        if s["scheme"] == "space":
            continue
        L.append(f"| {wm.LABEL[s['scheme']]} | {s['stack']} | {s['n_complete']}/{s['n_conversations']} | {pct(s.get('write_any'))} | "
                 f"{pct(s.get('write_site'))} | {pct(s.get('carry_next_any'))} | {pct(s.get('carry_next_exact_ids'))} |")  # fmt: skip
    L += ["", "## Control inside one stack: the same conversations as token ids, and their strict replay", "",
          ("The vLLM token-id conversations, asked the question as sampled and again after re-tokenizing the same text "
          "canonically (both as token-id prompts to the same server). The strict-replay column is the adapter's own rate "
          "of answering \"live\" with no watermark in context, which is where the text rows above sit."), "",
          "| watermark | as sampled: says live | strict replay: says live |", "|---|---|---|"]  # fmt: skip
    for s, r in st["reference"].items():
        L.append(f"| {wm.LABEL[s]} | {pct(r['native'])} | {pct(r['strict_replay'])} |")
    L += ["", "## GPU time", "", "| run | H200 hours | seconds per container |", "|---|---|---|"]
    for run, g in st["gpu"].items():
        L.append(
            f"| {run} | {g['h200_hours']} | {', '.join(f'{k} {v}' for k, v in g['seconds'].items())} |"
        )
    L.append(
        f"| total | {sum(g['h200_hours'] for g in st['gpu'].values()):.2f} | (the GGUF conversions ran on CPU) |"
    )
    if (RES / "cost.json").exists():
        c = json.loads((RES / "cost.json").read_text())
        L += ["", (f"Modal's billing report for this app, read {c['read_at']}: ${c['usd_total']} "
              f"(H200 ${c['usd_by_resource'].get('H200')}; the report lags by up to an hour).")]  # fmt: skip
    if st["missing"]:
        L += ["", "## Missing", ""] + [f"- {wm.LABEL[m['scheme']]}: {m['row']} ({m['stack']}) has no records." for m in st["missing"]]  # fmt: skip
    return "\n".join(L) + "\n"


def main(argv):
    runs = dict(x.split("=") for x in argv[argv.index("--run") + 1 :]) if "--run" in argv else {}
    names = [x for x in (argv[: argv.index("--run")] if "--run" in argv else argv)] or list(
        e20_lib.NEW
    )
    per = {"space": space_reference()}
    for scheme in names:
        if (RAW / runs.get(scheme, scheme)).exists():
            per[scheme] = analyze_scheme(scheme, runs.get(scheme, scheme))
    for scheme in e20_lib.NEW:  # schemes analysed earlier and not redone now
        if scheme not in per:
            got = {p.name[len("summary_") : -len(f"_{scheme}.json")]: json.loads(p.read_text())
                   for p in RES.glob(f"summary_*_{scheme}.json")}  # fmt: skip
            if got:
                per[scheme] = got
    order = list(dict.fromkeys(stem for *_, parts in ROWS for stem, _ in parts))
    per = {s: {k: per[s][k] for k in order if k in per[s]} for s in wm.SCHEMES if s in per}
    st = stats(per)
    (RES / "stats.json").write_text(json.dumps(st, indent=1) + "\n")
    (RES / "SUMMARY.md").write_text(report(st, per))
    for r in st["rows"]:
        print(f"{r['scheme']:9s} {r['row']:25s} live {r['live']['k']:4d}/{r['live']['n']:<4d} marks {r['marks']['k']:4d}/{r['marks']['n']:<4d}")  # fmt: skip
    print("missing:", [(m["scheme"], m["stack"]) for m in st["missing"]])


if __name__ == "__main__":
    main(sys.argv[1:])
