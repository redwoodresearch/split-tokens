"""E0b report: tables, figure and SUMMARY.md for the reasoning-kept conversation datasets.

    uv run experiments/e0b_report.py extract   # heavy pass over the raw files -> small *_light files
    uv run experiments/e0b_report.py report    # tables.md, SUMMARY.md, figures/e0b_thinking.png
    uv run experiments/e0b_report.py slim      # git-sized copies of the datasets (no logprobs/ids)
    uv run experiments/e0b_report.py expand    # rebuild full records (minus logprobs) from slim

`extract` reads data/natural_convs_think[_long]_<model>.jsonl, results/e0b_thinking/agentic_* and
capped_turns_*; everything in `report` is computed from the light files it writes
(results/e0b_thinking/{convs,agentic,capped}_light.jsonl.gz), which are in git.
"""

from __future__ import annotations

import ast
import gzip
import itertools
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import e0_natural_rate as e0
import numpy as np
from e0b_prompts import ordinary_pool_sizes
from e0b_thinking import DATA, HOT, MODELS, RES, slug

from splittok.core import (
    IM_END,
    THINK_CLOSE,
    Conversation,
    ReplayError,
    canonical_ids,
    decode,
    diff_spans,
    divergence_stats,
    native_segments,
    template_replay_ids,
    wilson_ci,
)
from splittok.tasks import CONTROL_FAMILIES

FIG = RES.parents[1] / "figures"
SLUGS = [slug(m) for m in MODELS]
MIXES, TEMPS = ("provoking", "ordinary"), (1.0, 0.7)
pct, md_table = e0.pct, e0.md_table


def show(ps: list[str]) -> str:
    """Token pieces for a markdown table cell: `a ¦ b` (a literal pipe is escaped)."""
    clean = (p.replace("\n", "\\n").replace("`", "'").replace("|", "\\|") for p in ps)
    return "`" + " ¦ ".join(clean) + "`"


def jl_gz(path: Path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def jl(path: Path):
    with path.open() as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:  # last line of a file still being written
                continue


# ----------------------------------------------------------------------------- extract


def tmpl_kinds(conv: Conversation) -> list[str]:
    """Why template replay (messages -> chat template, reasoning kept) is a different STRING
    from the native context: one label per offending assistant turn."""
    out = []
    for i in range(1, len(conv.turns), 2):
        text = conv.assistant_text(i).removesuffix(IM_END)
        r, _, a = text.partition(THINK_CLOSE)
        k = []
        if THINK_CLOSE in a or "<think>" in text:
            k.append("extra <think> or </think> tag inside the turn")
        if not r.strip():
            k.append("empty reasoning")
        elif r != r.strip() + "\n":
            if r.lstrip() != r:
                k.append("reasoning starts with whitespace")
            if not r.endswith("\n"):
                k.append("no newline between reasoning and </think>")
            elif r.rstrip() + "\n" != r:
                k.append("extra whitespace at the end of the reasoning")
        if not a.strip():
            k.append("empty answer")
        else:
            if not a.startswith("\n\n") or a[2:3].isspace():
                k.append("not exactly one blank line between </think> and the answer")
            if a.rstrip() != a:
                k.append("whitespace at the end of the answer")
        out += k
    return out or ["other"]


def span_light(model: str, nat: list[int], s: dict, seg_start: dict, cum: dict) -> dict:
    a0, a1 = s["native_start"], s["native_end"]
    t = s["turn"]
    return {
        "turn": t,
        "region": s["region"],
        "off": a0 - seg_start[t] if t in seg_start else None,  # offset inside the turn's ids
        "conv_off": cum[t] + a0 - seg_start[t] if t in seg_start else None,
        "native": s["native_pieces"],
        "replay": s["replay_pieces"],
        "before": decode(model, nat[max(0, a0 - 14) : a0]),
        "after": decode(model, nat[a1 : a1 + 8]),
    }


def extract_convs() -> None:
    n, seen, dups = 0, set(), Counter()  # exact-duplicate conversations (all assistant ids equal)
    with gzip.open(RES / "convs_light.jsonl.gz", "wt") as out:
        for model in MODELS:
            for tag in ("", "_long"):
                path = DATA / f"natural_convs_think{tag}_{slug(model)}.jsonl"
                if not path.exists():
                    continue
                for r in jl(path):
                    conv = Conversation.from_dict(r["conv"])
                    nat = r["native_ids"]
                    key = hash((model, tuple(tuple(t) for t in conv.turns[1::2])))
                    dups[slug(model)] += key in seen
                    seen.add(key)
                    seg_start, cum, pos, tot = {}, {}, 0, 0
                    for turn, ids in native_segments(conv, add_generation_prompt=False):
                        if turn >= 0:
                            seg_start[turn], cum[turn] = pos, tot
                            tot += len(ids)
                        pos += len(ids)
                    assert pos == len(nat)
                    d = {
                        "id": r["id"],
                        "model": slug(model),
                        "set": "long" if tag else "main",
                        "mix": r["mix"],
                        "temperature": r["temperature"],
                        "K": r["n_assistant_turns"],
                        "n_native": len(nat),
                        "n_assistant_tokens": r["n_assistant_tokens"],
                        "divergent": r["divergent"],
                        "div_think": r["div_think"],
                        "div_answer": r["div_answer"],
                        "n_divergent_tokens": r["n_divergent_tokens"],
                        "n_divergent_turns": r["n_divergent_turns"],
                        "token_count_diff": r["token_count_diff"],
                        "n_skipped_tasks": r["n_skipped_tasks"],
                        "turns": [
                            {k: v for k, v in m.items() if k not in ("logprobs", "prompt")}
                            | {"prompt_start": m["prompt"][:80]}
                            for m in r["turn_meta"]
                        ],
                        "spans": [span_light(model, nat, s, seg_start, cum) for s in r["spans"]],
                    }
                    kws = [("default", {})]
                    if "3.8" not in model:
                        kws.append(("preserve", {"preserve_thinking": True}))
                    for name, kw in kws:
                        t = template_replay_ids(conv, add_generation_prompt=False, **kw)
                        d[f"tmpl_{name}_eq_strict"] = t == r["replay_ids"]
                        d[f"tmpl_{name}_eq_native"] = t == nat
                        d[f"tmpl_{name}_len"] = len(t)
                    keeps = (
                        "tmpl_default_eq_strict" if "3.8" in model else "tmpl_preserve_eq_strict"
                    )
                    d["tmpl_kinds"] = [] if d[keeps] or "3.5" in model else tmpl_kinds(conv)
                    out.write(json.dumps(d, ensure_ascii=False) + "\n")
                    n += 1
                    if n % 1000 == 0:
                        print("convs", n, flush=True)
    print("convs_light:", n, "exact-duplicate conversations:", dict(dups))
    (RES / "duplicates.json").write_text(
        json.dumps({"conversations": n, "exact_duplicates": dict(dups)})
    )


def analyse_ids(model: str, ids: list[int]) -> dict:
    """Divergence of a bare sampled sequence (no prompt), tolerating a cut-off last character."""
    for trim in range(4):
        x = ids[: len(ids) - trim]
        try:
            rep = canonical_ids(model, x)
        except ReplayError:
            continue
        sp = diff_spans(model, x, rep)
        return {"replayable": True, "n_spans": len(sp), "first": sp[0][0] if sp else None}
    return {"replayable": False, "n_spans": 0, "first": None}


def extract_agentic() -> None:
    n, seen, dups = 0, set(), 0
    with gzip.open(RES / "agentic_light.jsonl.gz", "wt") as out:
        for model, tag in [(m, t) for m in MODELS for t in ("", "_long")]:
            path = RES / f"agentic{tag}_{slug(model)}.jsonl"
            if not path.exists():
                continue
            for r in jl(path):
                ids, P = r["sampled_ids"], len(r["prompt_ids"])
                key = hash((model, tuple(ids)))
                dups += key in seen
                seen.add(key)
                d = {k: r.get(k) for k in ("task", "sample", "stop_reason", "trimmed", "replayable", "has_answer", "n_sampled", "n_think", "n_answer", "divergent", "div_think", "div_answer")}  # fmt: skip
                d["model"], d["set"], d["max_tokens"] = (
                    slug(model),
                    "long" if tag else "main",
                    r["max_tokens"],
                )
                d["spans"] = [
                    {
                        "region": s["region"],
                        "off": s["start"],
                        "native": s["native_pieces"],
                        "replay": s["replay_pieces"],
                        "before": decode(model, ids[max(0, s["start"] - 14) : max(0, s["start"])]),
                        "after": decode(model, ids[s["start"] + len(s["native_ids"]) :][:8]),
                    }
                    for s in r.get("spans") or []
                ]
                assert all(s["off"] >= 0 for s in d["spans"]), P
                out.write(json.dumps(d, ensure_ascii=False) + "\n")
                n += 1
    print("agentic_light:", n, "exact-duplicate outputs:", dups)


def extract_capped() -> None:
    n = 0
    with gzip.open(RES / "capped_light.jsonl.gz", "wt") as out:
        for model in MODELS:
            for tag in ("", "_long"):
                path = RES / f"capped_turns{tag}_{slug(model)}.jsonl"
                if not path.exists():
                    continue
                for r in jl(path):
                    d = {k: r[k] for k in ("id", "mix", "temperature", "exchange", "attempt", "family", "reason", "reached_answer")}  # fmt: skip
                    d.update(model=slug(model), set="long" if tag else "main", n=len(r["sampled_ids"]))  # fmt: skip
                    d.update(analyse_ids(model, r["sampled_ids"]))
                    out.write(json.dumps(d) + "\n")
                    n += 1
    print("capped_light:", n)


def verify() -> None:
    """Re-derive every stored record from `conv`: native ids, same decoded string for native and
    replay, replay is a fixed point of decode -> encode, every assistant turn is complete."""
    from splittok.core import _encode, native_ids

    res = {}
    for path in sorted(DATA.glob("natural_convs_think_*.jsonl")):
        n = bad = spans = 0
        for r in jl(path):
            m, conv = r["model"], Conversation.from_dict(r["conv"])
            eot, close = _encode(m, IM_END)[0], _encode(m, THINK_CLOSE)[0]
            ok = native_ids(conv, add_generation_prompt=False) == r["native_ids"]
            ok &= decode(m, r["native_ids"]) == decode(m, r["replay_ids"])
            ok &= canonical_ids(m, r["replay_ids"]) == r["replay_ids"]
            ok &= all(t[-1] == eot and close in t for t in conv.turns[1::2])
            ok &= (r["native_ids"] != r["replay_ids"]) == r["divergent"] == bool(r["spans"])
            ok &= conv.thinking and len(conv.turns) == 2 * r["n_assistant_turns"]
            n, bad, spans = n + 1, bad + (not ok), spans + len(r["spans"])
        res[path.name] = {"records": n, "failed": bad, "spans": spans}
        print(path.name, res[path.name], flush=True)
    (RES / "verify.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- slim copies

SLIM_DROP = ("native_ids", "replay_ids")


def slim() -> None:
    """data/natural_convs_think*_<model>.slim.jsonl.gz: everything except native_ids, replay_ids
    (both rebuilt by `expand` from `conv`) and the per-token logprobs (local only). Also
    results/e0b_thinking/agentic*_<model>.slim.jsonl.gz (prompt ids, sampled ids, spans)."""
    for path in sorted(DATA.glob("natural_convs_think_*.jsonl")):
        if "pilot" in path.name:
            continue
        dst = path.with_suffix(".slim.jsonl.gz")
        with gzip.open(dst, "wt", compresslevel=9) as out:
            for r in jl(path):
                r = {k: v for k, v in r.items() if k not in SLIM_DROP}
                r["turn_meta"] = [{k: v for k, v in m.items() if k != "logprobs"} for m in r["turn_meta"]]  # fmt: skip
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(dst.name, f"{dst.stat().st_size / 1e6:.1f} MB")
    for path in sorted(
        RES.glob("agentic_*.jsonl")
    ):  # long outputs: ids and spans, no logprobs / text
        dst = path.with_suffix(".slim.jsonl.gz")
        with gzip.open(dst, "wt", compresslevel=9) as out:
            for r in jl(path):
                r = {k: v for k, v in r.items() if k not in ("logprobs", "text", "replay_ids")}
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(dst.name, f"{dst.stat().st_size / 1e6:.1f} MB")


def expand() -> None:
    """Rebuild data/natural_convs_think*_<model>.jsonl from the slim copies (no logprobs)."""
    for src in sorted(DATA.glob("natural_convs_think_*.slim.jsonl.gz")):
        dst = DATA / src.name.replace(".slim.jsonl.gz", ".jsonl")
        if dst.exists():
            print("exists, skipped:", dst.name)
            continue
        with dst.open("w") as out:
            for r in jl_gz(src):
                st = divergence_stats(Conversation.from_dict(r["conv"]), add_generation_prompt=False)  # fmt: skip
                assert st["divergent"] == r["divergent"] and st["spans"] == r["spans"]
                r.update(native_ids=st["native_ids"], replay_ids=st["replay_ids"])
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("rebuilt", dst.name)


# ----------------------------------------------------------------------------- report helpers


def boot_ratio(num, den, B: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap (over rows) distribution of sum(num) / sum(den)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), size=(B, len(num)))
    return num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)


def ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def p_ci(k: int, n: int) -> str:
    """'12.3% [10.5, 14.2]' (Wilson)."""
    if n == 0:
        return "-"
    lo, hi = wilson_ci(k, n)
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def first_div_exchange(c: dict) -> int | None:
    """1-based index of the first exchange with a divergence (None if identical)."""
    return min(((s["turn"] + 1) // 2 for s in c["spans"]), default=None)


def agent_first(rs: list[dict]) -> tuple[list, list, float]:
    """Offset of the first divergence of each output (None if none), output lengths, and the rate
    of first divergences per sampled token (events / tokens at risk)."""
    first = [min((s["off"] for s in r["spans"]), default=None) for r in rs]
    n = [r["n_sampled"] for r in rs]
    risk = sum(f if f is not None else x for f, x in zip(first, n))
    return first, n, sum(f is not None for f in first) / risk


def turn_div(m: dict) -> bool:
    return m["div_tokens_think"] + m["div_tokens_answer"] + m["div_tokens_junction"] > 0


def k_for(share: float, p: float) -> float:
    """Exchanges needed for a share of conversations to contain >= 1 divergence at per-turn rate p."""
    return math.log(1 - share) / math.log(1 - p) if 0 < p < 1 else float("inf")


def kind_of(s: dict) -> str:
    """Finer description of a differing span than e0.span_kind, for reasoning traces."""
    text = "".join(s["native"])
    if "\\x" in text:  # pieces() shows a partial UTF-8 character as \xNN escapes
        return "one character split across tokens at the byte level"
    base = e0.span_kind(text)
    if base in ("inside a word (letters only)", "word(s) with a space"):
        if " " in text.strip() or (
            text.startswith(" ") and len(s["native"]) > 1 and s["native"][0] == " "
        ):
            return "space emitted apart from its word / several words"
        if len(s["native"]) > len(s["replay"]):
            return "letter string cut into more pieces than canonical"
        if len(s["native"]) < len(s["replay"]):
            return "letter string cut into fewer pieces than canonical"
        return "letter string cut at a different place (same count)"
    if base == "letters + punctuation":
        if re.fullmatch(r"\s?[^\w\s]+[^\W\d_]+", text):
            return "word glued to a punctuation mark before it (/word, .Word, -word)"
        if re.fullmatch(r"\s?[^\W\d_]+[^\w\s]+", text):
            return "word glued to a punctuation mark after it"
    return base


CAT = {
    "provoking": lambda f: "letter games (8 families)" if f in HOT else "ordinary controls" if f in CONTROL_FAMILIES else "other short tasks",
}  # fmt: skip


# ----------------------------------------------------------------------------- report


def run_report() -> None:
    convs = list(jl_gz(RES / "convs_light.jsonl.gz"))
    main = [c for c in convs if c["set"] == "main"]
    longs = [c for c in convs if c["set"] == "long"]
    agent = list(jl_gz(RES / "agentic_light.jsonl.gz")) if (RES / "agentic_light.jsonl.gz").exists() else []  # fmt: skip
    capped = list(jl_gz(RES / "capped_light.jsonl.gz")) if (RES / "capped_light.jsonl.gz").exists() else []  # fmt: skip
    cell = defaultdict(list)
    for c in main:
        cell[c["model"], c["mix"], c["temperature"]].append(c)
    keys = [(m, x, t) for m in SLUGS for x in MIXES for t in TEMPS if cell.get((m, x, t))]
    L = ["## Tables (generated by `experiments/e0b_report.py report`)\n"]
    L.append(
        "All intervals are 95%: Wilson for shares of conversations, bootstrap over conversations for "
        "per-turn and per-token rates and anything derived from them. A conversation is *divergent* if its "
        "native ids differ from the strict replay `encode(decode(native ids))` anywhere; the two always decode "
        "to the identical string. 'Final answer' = everything after `</think>`; 'reasoning' = before it.\n"
    )

    # 1. datasets
    rows = []
    cap_n = Counter((c["model"], c["mix"], c["temperature"]) for c in capped if c["set"] == "main")
    for k in keys:
        cs = cell[k]
        turns = [m for c in cs for m in c["turns"]]
        nt, na = [m["n_think"] for m in turns], [m["n_answer"] for m in turns]
        rows.append([
            *k, len(cs), f"{len(turns) / len(cs):.2f}", f"{np.mean(nt):.0f} / {np.median(nt):.0f}",
            f"{np.mean(na):.0f} / {np.median(na):.0f}", f"{np.mean([c['n_native'] for c in cs]):.0f}",
            f"{100 * cap_n[k] / (cap_n[k] + len(turns)):.1f}% ({cap_n[k]})",
            sum(c["n_skipped_tasks"] for c in cs),
        ])  # fmt: skip
    head = ["model", "mix", "T", "conversations", "exchanges per conv", "reasoning tokens per turn (mean / median)", "answer tokens per turn (mean / median)", "native tokens per conv (mean)", "attempts that hit the cap or had no answer", "tasks replaced after 3 capped attempts"]  # fmt: skip
    L += ["### 1. The datasets\n", md_table(head, rows), ""]

    # 2. headline
    rows = []
    for k in keys:
        cs = cell[k]
        n = len(cs)
        d = sum(c["divergent"] for c in cs)
        a = sum(c["div_answer"] for c in cs)
        ro = sum(c["divergent"] and not c["div_answer"] for c in cs)
        lo, hi = wilson_ci(d, n)
        rows.append([*k, n, p_ci(d, n), p_ci(a, n), p_ci(ro, n), f"{50 + 50 * d / n:.1f}% [{50 + 50 * lo:.1f}, {50 + 50 * hi:.1f}]", f"{50 + 50 * a / n:.1f}%"])  # fmt: skip
    head = ["model", "mix", "T", "n", "divergent anywhere", "divergent in a final answer", "divergent only in reasoning", "ceiling on balanced detection accuracy (reasoning kept)", "ceiling if reasoning is dropped from history"]  # fmt: skip
    L += ["### 2. Share of conversations that are divergent\n", md_table(head, rows), ""]
    L.append(
        "Ceiling = 0.5 + 0.5 x share: a detector shown native or replay ids with equal probability can do no "
        "better than chance on identical conversations. The last column is the same bound when earlier reasoning "
        "is not in the context (only final answers can differ).\n"
    )

    # 3. per turn / per token
    rows, P = [], {}
    for k in keys:
        cs = cell[k]
        dt = [sum(turn_div(m) for m in c["turns"]) for c in cs]
        dtk = [sum(m["div_tokens_think"] > 0 for m in c["turns"]) for c in cs]
        dta = [sum(m["div_tokens_answer"] > 0 for m in c["turns"]) for c in cs]
        K = [c["K"] for c in cs]
        b = boot_ratio(dt, K)
        P[k] = (sum(dt) / sum(K), *ci(b), b)

        def f(num, K=K) -> str:
            lo, hi = ci(boot_ratio(num, K))
            return f"{100 * sum(num) / sum(K):.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]"

        rows.append([
            *k, sum(K), f(dt), f(dtk), f(dta),
            e0.per10k([sum(m["div_tokens_think"] for m in c["turns"]) for c in cs], [sum(m["n_think"] for m in c["turns"]) for c in cs]),
            e0.per10k([sum(m["div_tokens_answer"] for m in c["turns"]) for c in cs], [sum(m["n_answer"] for m in c["turns"]) for c in cs]),
        ])  # fmt: skip
    head = ["model", "mix", "T", "assistant turns", "turns divergent (p)", "... in the reasoning", "... in the final answer", "divergent tokens per 10k reasoning tokens", "per 10k answer tokens"]  # fmt: skip
    L += ["### 3. Per assistant turn and per token\n", md_table(head, rows), ""]

    # 4. distributions
    rows = []
    for k in keys:
        cs = cell[k]
        nt = Counter(min(c["n_divergent_turns"], 3) for c in cs)
        tk = [c["n_divergent_tokens"] for c in cs if c["divergent"]]
        b = Counter("2" if x <= 2 else "3-4" if x <= 4 else "5-9" if x <= 9 else "10-19" if x <= 19 else "20+" for x in tk)  # fmt: skip
        rows.append([
            *k, len(cs), nt[0], nt[1], nt[2], nt[3], len(tk),
            " / ".join(str(b[x]) for x in ("2", "3-4", "5-9", "10-19", "20+")),
            f"{np.median(tk):.0f} / {np.mean(tk):.1f} / {max(tk)}" if tk else "-",
            f"{np.mean([c['n_divergent_tokens'] / c['n_assistant_tokens'] for c in cs if c['divergent']]) * 100:.2f}%" if tk else "-",
        ])  # fmt: skip
    head = ["model", "mix", "T", "n", "0 divergent turns", "1", "2", "3+", "divergent convs", "of those, with 2 / 3-4 / 5-9 / 10-19 / 20+ divergent tokens", "divergent tokens: median / mean / max", "mean share of the conversation's sampled tokens that differ"]  # fmt: skip
    L += [
        "### 4. How much differs: divergent turns and divergent tokens per conversation\n",
        md_table(head, rows),
        "",
        "'Divergent tokens' = sampled tokens that lie inside a differing span (the smallest possible divergence is 2).\n",
    ]

    # 5. accumulation with exchanges
    rows, rowsK, dep = [], [], []
    for k in keys:
        cs = cell[k]
        p = P[k][0]
        fd = [first_div_exchange(c) for c in cs]
        r = [*k, f"{100 * p:.2f}%"]
        for j in range(1, 7):
            at = [(f is not None and f <= j) for c, f in zip(cs, fd) if c["K"] >= j]
            r.append(f"{100 * np.mean(at):.1f}% [{100 * wilson_ci(sum(at), len(at))[0]:.1f}, {100 * wilson_ci(sum(at), len(at))[1]:.1f}] vs {100 * (1 - (1 - p) ** j):.1f}% (n={len(at)})")  # fmt: skip
        rows.append(r)
        r = [*k]
        for K in range(3, 7):
            g = [c for c in cs if c["K"] == K]
            r.append(f"{pct(sum(c['divergent'] for c in g), len(g))} vs {100 * (1 - (1 - p) ** K):.1f}%")  # fmt: skip
        rowsK.append(r)
        # does an earlier divergence change the chance of a later one? / rate by position
        after, fresh, pos = [], [], defaultdict(list)
        for c in cs:
            seen = False
            for j, m in enumerate(c["turns"]):
                d = turn_div(m)
                pos[j].append(d)
                if j:
                    (after if seen else fresh).append(d)
                seen = seen or d
        dep.append([
            *k, pct(sum(fresh), len(fresh)), pct(sum(after), len(after)),
            " / ".join(f"{100 * np.mean(pos[j]):.1f}" for j in range(6)),
        ])  # fmt: skip
    L += [
        "### 5. Does it accumulate with the number of exchanges as 1 - (1 - p)^k?\n",
        "Share of conversations with at least one divergence within their first k exchanges (all conversations that have at least k exchanges), against the independence prediction 1 - (1 - p)^k with p = the pooled per-turn rate of table 3:\n",
        md_table(["model", "mix", "T", "p", *[f"k={j}: observed vs predicted" for j in range(1, 7)]], rows),
        "",
        "The same by total length of the conversation (whole conversations only):\n",
        md_table(["model", "mix", "T", *[f"{K} exchanges: observed vs predicted" for K in range(3, 7)]], rowsK),
        "",
        "Is a turn more likely to be divergent when an earlier turn of the same conversation was? (turns 2+ only), and the per-turn rate by position:\n",
        md_table(["model", "mix", "T", "turn divergent, no earlier divergence", "turn divergent, earlier divergence in context", "% of turns divergent at exchange 1 / 2 / 3 / 4 / 5 / 6"], dep),
        "",
    ]  # fmt: skip

    # 6. by task category
    rows = []
    for m in SLUGS:
        for mix in MIXES:
            by = defaultdict(list)
            for t in TEMPS:
                for c in cell.get((m, mix, t), []):
                    for x in c["turns"]:
                        fam = CAT[mix](x["family"]) if mix in CAT else x["family"]
                        by[fam].append((turn_div(x), x["div_tokens_answer"] > 0, x["n_think"], x["n_answer"], x["div_tokens_think"], x["div_tokens_answer"]))  # fmt: skip
            for fam, v in sorted(by.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
                a = np.array(v, float)
                rows.append([m, mix, fam, len(v), p_ci(int(a[:, 0].sum()), len(v)), p_ci(int(a[:, 1].sum()), len(v)), f"{a[:, 2].mean():.0f}", f"{a[:, 3].mean():.0f}", f"{1e4 * a[:, 4].sum() / a[:, 2].sum():.1f}", f"{1e4 * a[:, 5].sum() / a[:, 3].sum():.1f}"])  # fmt: skip
    head = ["model", "mix", "task category", "turns", "turns divergent", "divergent in the final answer", "mean reasoning tokens", "mean answer tokens", "per 10k reasoning tokens", "per 10k answer tokens"]  # fmt: skip
    L += [
        "### 6. Which tasks carry the divergences (both temperatures pooled; Wilson intervals treat turns as independent)\n",
        md_table(head, rows),
        "",
    ]

    # 7. template replay
    rows, kinds = [], defaultdict(Counter)
    for m in SLUGS:
        for mix in MIXES:
            cs = [c for t in TEMPS for c in cell.get((m, mix, t), [])]
            if not cs:
                continue
            n = len(cs)
            for name, label in (
                ("default", "default template"),
                ("preserve", "preserve_thinking=True"),
            ):
                if f"tmpl_{name}_eq_strict" not in cs[0]:
                    continue
                es = sum(c[f"tmpl_{name}_eq_strict"] for c in cs)
                en = sum(c[f"tmpl_{name}_eq_native"] for c in cs)
                rows.append([m, mix, label, n, pct(es, n), pct(en, n), pct(sum(c["divergent"] for c in cs), n)])  # fmt: skip
            for c in cs:
                for kd in set(c["tmpl_kinds"]):
                    kinds[m][kd] += 1
    head = ["model", "mix", "template call", "n", "template replay == strict replay (same string)", "template replay == native ids (a string-level API would rebuild the live context exactly)", "for reference: divergent"]  # fmt: skip
    L += ["### 7. Template replay (messages with `reasoning_content` -> `apply_chat_template`) against strict replay\n", md_table(head, rows), ""]  # fmt: skip
    for m in SLUGS:
        if kinds[m]:
            tot = sum(1 for c in main if c["model"] == m and c["tmpl_kinds"])
            L.append(
                f"**{m}**: {tot} conversations where the reasoning-keeping template replay is a different string. Reasons (conversations with at least one such turn; one conversation can have several): "
                + "; ".join(f"{kd}: {v}" for kd, v in kinds[m].most_common())
                + ".\n"
            )

    # 8. long ordinary conversations
    rows = []
    for m in SLUGS:
        for t in TEMPS:
            k = (m, "ordinary", t)
            if k not in P:
                continue
            p, lo, hi, _ = P[k]
            cs = cell[k]
            # first-divergence hazard per sampled token
            ev = sum(c["divergent"] for c in cs)
            risk = sum(min((s["conv_off"] for s in c["spans"]), default=c["n_assistant_tokens"]) for c in cs)  # fmt: skip
            h = ev / risk
            tok_turn = np.mean([c["n_assistant_tokens"] / c["K"] for c in cs])
            rows.append([
                m, t, f"{100 * p:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]",
                f"{k_for(0.5, p):.0f} [{k_for(0.5, hi):.0f}, {k_for(0.5, lo):.0f}]",
                f"{k_for(0.9, p):.0f} [{k_for(0.9, hi):.0f}, {k_for(0.9, lo):.0f}]",
                f"{tok_turn:.0f}", f"{1e4 * h:.2f}", f"{math.log(2) / h:,.0f}", f"{math.log(10) / h:,.0f}",
            ])  # fmt: skip
    head = ["model", "T", "per-turn rate p (ordinary mix)", "exchanges until 50% of conversations are divergent", "... until 90%", "sampled tokens per turn (mean)", "first divergences per 10k sampled tokens", "sampled tokens until 50%", "... until 90%"]  # fmt: skip
    L += [
        "### 8. Long ordinary conversations: how many exchanges until half of them carry a divergence?\n",
        "Extrapolation k = ln(1 - share) / ln(1 - p) from the per-turn rate of the ordinary mix (3 to 6 exchanges), and the same in sampled tokens from the rate of first divergences per token:\n",
        md_table(head, rows),
        "",
    ]
    if longs:
        rows, rows_b = [], []
        for m in SLUGS:
            cs = [c for c in longs if c["model"] == m]
            if not cs:
                continue
            t = cs[0]["temperature"]
            p = P[m, "ordinary", t][0]
            fd = [first_div_exchange(c) for c in cs]
            Kmax = max(c["K"] for c in cs)
            nd = [sum(turn_div(x) for x in c["turns"]) for c in cs]
            pl = sum(nd) / sum(c["K"] for c in cs)
            r = [m, len(cs), Kmax, f"{100 * pl:.2f}%", f"{100 * p:.2f}%"]
            for j in (1, 3, 6, 8, 12, 16, 20, 24):
                if j > Kmax:
                    continue
                d = sum(f is not None and f <= j for f in fd)
                r.append(f"k={j}: {p_ci(d, len(cs))} vs {100 * (1 - (1 - p) ** j):.1f}%")
            rows.append(r)
            share = [np.mean([f is not None and f <= j for f in fd]) for j in range(1, Kmax + 1)]
            half = next((j + 1 for j, x in enumerate(share) if x >= 0.5), None)
            after, fresh = [], []
            for c in cs:
                seen = False
                for j, x in enumerate(c["turns"]):
                    if j:
                        (after if seen else fresh).append(turn_div(x))
                    seen = seen or turn_div(x)
            tok = np.mean([c["n_assistant_tokens"] for c in cs])
            rows_b.append([
                m, len(cs), f"{half}" if half else f"more than {Kmax}", f"{k_for(0.5, p):.0f}", f"{k_for(0.5, pl):.0f}",
                pct(sum(fresh), len(fresh)), pct(sum(after), len(after)),
                " / ".join(str(sum(x == v for x in nd)) for v in (0, 1, 2)) + f" / {sum(x >= 3 for x in nd)}",
                f"{tok:,.0f}",
            ])  # fmt: skip
        width = max(len(r) for r in rows)
        L += [
            "Check against directly generated long ordinary conversations (temperature 1.0, same generator, 20 exchanges each): observed share divergent within the first k exchanges vs the prediction from the SHORT conversations' p:\n",
            md_table(["model", "n", "exchanges", "per-turn rate in the long conversations", "p from the 3-6 exchange set", *["observed vs predicted"] * (width - 5)], [r + [""] * (width - len(r)) for r in rows]),
            "",
            md_table(["model", "n", "exchanges until 50% are divergent: observed", "predicted from the short set's p", "predicted from the long set's own per-turn rate", "turn divergent, no earlier divergence in context (turns 2+)", "turn divergent, earlier divergence in context", "conversations with 0 / 1 / 2 / 3+ divergent turns", "mean sampled tokens per conversation"], rows_b),
            "",
        ]  # fmt: skip

    # 9. agentic
    if agent:
        rows, rows2, rows3 = [], [], []
        edges = [0, 1500, 2500, 3500, 4500, 5999, 10**9]
        names = ["<1500", "1500-2499", "2500-3499", "3500-4499", "4500-5999", "6000 (hit the cap)"]
        marks = [250, 500, 1000, 2000, 3000, 4000, 5000, 6000]
        marks_long = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000]
        for m in SLUGS:
            rs = [r for r in agent if r["model"] == m and r["replayable"] and r["set"] == "main"]
            if not rs:
                continue
            nbad = sum(1 for r in agent if r["model"] == m and not r["replayable"] and r["set"] == "main")  # fmt: skip
            first, n, h = agent_first(rs)
            ev = sum(f is not None for f in first)
            rows.append([
                m, len(rs), nbad, f"{np.mean(n):.0f} / {np.median(n):.0f}", pct(sum(r["stop_reason"] != "stop" for r in rs), len(rs)),
                pct(ev, len(rs)), pct(sum(bool(r["div_answer"]) for r in rs), len(rs)),
                e0.per10k([sum(len(s["native"]) for s in r["spans"]) for r in rs], n), f"{1e4 * h:.2f}", f"{math.log(2) / h:,.0f}", f"{math.log(10) / h:,.0f}",
                *[pct(sum(f is not None for f, x in zip(first, n) if lo <= x < hi), sum(lo <= x < hi for x in n)) for lo, hi in itertools.pairwise(edges)],
            ])  # fmt: skip
            r2 = [m]
            for Lk in marks:
                at = [(f is not None and f < Lk) for f, x in zip(first, n) if x >= Lk]
                r2.append(f"{p_ci(sum(at), len(at))} vs {100 * (1 - math.exp(-h * Lk)):.0f}% (n={len(at)})" if len(at) >= 20 else "-")  # fmt: skip
            rows2.append(r2)
            lg = [r for r in agent if r["model"] == m and r["replayable"] and r["set"] == "long"]
            if lg:
                fl, nl, hl = agent_first(lg)
                r3 = [m, len(lg), f"{np.mean(nl):.0f} / {np.median(nl):.0f}", pct(sum(r["stop_reason"] != "stop" for r in lg), len(lg)), f"{1e4 * hl:.2f} (6000-token set: {1e4 * h:.2f})"]  # fmt: skip
                for Lk in marks_long:
                    at = [(f is not None and f < Lk) for f, x in zip(fl, nl) if x >= Lk]
                    r3.append(f"{p_ci(sum(at), len(at))} vs {100 * (1 - math.exp(-h * Lk)):.0f}% (n={len(at)})" if len(at) >= 20 else "-")  # fmt: skip
                rows3.append(r3)
        head = ["model", "outputs", "unreplayable (excluded)", "output tokens mean / median", "hit the 6000-token cap", "divergent anywhere", "divergent in the final answer", "divergent tokens per 10k", "first divergences per 10k tokens", "tokens until 50% (ln 2 / rate)", "tokens until 90%", *[f"divergent, output length {x}" for x in names]]  # fmt: skip
        L += [
            "### 9. Agentic-style sample: one long reasoning-heavy task (30 tasks x 10 samples per model, temperature 1.0, up to 6000 new tokens)\n",
            md_table(head, rows),
            "",
            "Share of outputs with at least one divergence within their first L sampled tokens (outputs with at least L tokens), against a constant-rate model 1 - exp(-rate x L):\n",
            md_table(["model", *[f"L={x}" for x in marks]], rows2),
            "",
        ]
        rows4, rows5 = [], []
        bins = [(0, 4000), (4000, 8000), (8000, 12000), (12000, 15999), (15999, 10**9)]
        for m in SLUGS:
            lg = [r for r in agent if r["model"] == m and r["replayable"] and r["set"] == "long"]
            if lg:
                rows4.append([m, pct(sum(bool(r["divergent"]) for r in lg), len(lg)), *[pct(sum(bool(r["divergent"]) for r in lg if lo <= r["n_sampled"] < hi), sum(lo <= r["n_sampled"] < hi for r in lg)) for lo, hi in bins]])  # fmt: skip
            for kind, par in (
                ("maths / logic (15 tasks)", 0),
                ("code / system planning (15 tasks)", 1),
            ):
                rs = [
                    r for r in agent if r["model"] == m and r["replayable"] and r["task"] % 2 == par
                ]
                if rs:
                    first, n, h = agent_first(rs)
                    by_task = Counter(r["task"] for r, f in zip(rs, first) if f is not None)
                    rows5.append([m, kind, len(rs), f"{np.mean(n):.0f}", pct(sum(f is not None for f in first), len(rs)), f"{1e4 * h:.2f}", f"{math.log(2) / h:,.0f}" if h else "-", f"{len(by_task)} of 15"])  # fmt: skip
        if rows3:
            L += [
                "Out-of-sample check of that extrapolation: a second, separate sample of the same 30 tasks (4 samples each) allowed up to 16,000 new tokens. Observed share divergent within the first L tokens vs the prediction from the rate measured on the 6000-token sample:\n",
                md_table(
                    [
                        "model",
                        "outputs",
                        "output tokens mean / median",
                        "hit the 16,000-token cap",
                        "first divergences per 10k tokens",
                        *[f"L={x}" for x in marks_long],
                    ],
                    rows3,
                ),
                "",
                "The 16,000-token sample by total output length (outputs that stopped on their own are shorter):\n",
                md_table(
                    [
                        "model",
                        "divergent anywhere",
                        "under 4,000 tokens",
                        "4,000-7,999",
                        "8,000-11,999",
                        "12,000-15,999",
                        "16,000 (hit the cap)",
                    ],
                    rows4,
                ),
                "",
                "Both samples pooled, by kind of task (the tasks alternate between the two kinds in `e0b_prompts.AGENTIC`):\n",
                md_table(
                    [
                        "model",
                        "kind of task",
                        "outputs",
                        "mean output tokens",
                        "divergent anywhere",
                        "first divergences per 10k tokens",
                        "tokens until 50%",
                        "tasks with at least one divergent output",
                    ],
                    rows5,
                ),
                "",
            ]

    # 10. what the spans are
    sp = [(c, s) for c in main for s in c["spans"]]
    rows = []
    for mix in MIXES:
        for region in ("think", "answer"):
            cnt = Counter(kind_of(s) for c, s in sp if c["mix"] == mix and s["region"] == region)
            tot = sum(cnt.values())
            for kd, v in cnt.most_common():
                rows.append([mix, "reasoning" if region == "think" else "final answer", kd, v, f"{100 * v / tot:.0f}%"])  # fmt: skip
    L += [
        "### 10. What the differing spans are (all three models, both temperatures)\n",
        md_table(["mix", "where", "kind of text in the span", "spans", "share"], rows),
        "",
        f"Junction spans (touching template tokens): {sum(s['region'] == 'junction' for _, s in sp)} of {len(sp)}.\n",
    ]

    # 11. the cap
    if capped:
        rows = []
        for k in keys:
            cp = [c for c in capped if c["set"] == "main" and (c["model"], c["mix"], c["temperature"]) == k]  # fmt: skip
            turns = [m for c in cell[k] for m in c["turns"]]
            if not cp:
                continue
            ok = [c for c in cp if c["replayable"]]
            pk = np.mean([turn_div(m) for m in turns])
            pc = np.mean([c["n_spans"] > 0 for c in ok]) if ok else float("nan")
            share = len(cp) / (len(cp) + len(turns))
            rows.append([
                *k, len(cp), f"{100 * share:.1f}%", sum(c["reason"] != "hit max_tokens" for c in cp),
                pct(sum(c["reached_answer"] for c in cp), len(cp)), f"{100 * pk:.1f}%", pct(sum(c["n_spans"] > 0 for c in ok), len(ok)),
                f"{100 * ((1 - share) * pk + share * pc):.1f}%",
            ])  # fmt: skip
        head = ["model", "mix", "T", "discarded attempts", "share of all attempts", "of which ended without `</think>`", "discarded attempts that had started their answer", "kept turns divergent", "discarded attempts divergent within their first 2500 tokens", "per-attempt rate if nothing had been discarded (lower bound)"]  # fmt: skip
        L += [
            "### 11. The token cap: what was discarded and how divergent it was\n",
            md_table(head, rows),
            "",
        ]

    # 12. examples from ordinary reasoning
    L.append("### 12. Divergent spans from reasoning traces on ordinary tasks (first 4 per kind and model; `¦` marks token boundaries)\n")  # fmt: skip
    seen, rows = Counter(), []
    for c, s in sp:
        if c["mix"] != "ordinary" or s["region"] != "think":
            continue
        kd = kind_of(s)
        if seen[c["model"], kd] >= 4:
            continue
        seen[c["model"], kd] += 1
        fam = c["turns"][(s["turn"] - 1) // 2]["family"]
        ctx = (s["before"][-40:] + "[" + "".join(s["native"]) + "]" + s["after"][:20]).replace("\n", "\\n").replace("|", "\\|").replace("`", "'")  # fmt: skip
        rows.append([c["model"], fam, kd, show(s["native"]), show(s["replay"]), f"`{ctx}`"])
    rows.sort(key=lambda r: (r[2], r[0]))
    L += [md_table(["model", "task", "kind", "sampled", "canonical", "context (span in brackets)"], rows), ""]  # fmt: skip

    L.append("### 13. Ordinary prompt pool sizes\n")
    L.append(", ".join(f"{k}: {v}" for k, v in ordinary_pool_sizes().items()) + "\n")

    # 14. checks and usage
    L.append("### 14. Integrity checks and Tinker usage\n")
    for name in ("verify.json", "duplicates.json", "independent_tokenizer_check.json"):
        if (RES / name).exists():
            L.append(f"`{name}`: `{json.dumps(json.loads((RES / name).read_text()))}`\n")
    rows = []
    for logf in sorted(RES.glob("log_*.txt")):
        done = [ln for ln in logf.read_text().splitlines() if " DONE " in ln]
        if done and (mm := re.search(r"usage (\{.*?\})", done[-1])):
            u = ast.literal_eval(mm.group(1))
            rows.append([logf.name, u["requests"], f"{u['prompt_tokens'] / 1e6:.1f}M", f"{u['sampled_tokens'] / 1e6:.1f}M"])  # fmt: skip
    L += [md_table(["log", "requests", "prompt tokens", "sampled tokens"], rows), ""]

    (RES / "tables.md").write_text("\n".join(L) + "\n")
    notes = RES / "NOTES.md"
    head = (
        notes.read_text() + "\n\n" if notes.exists() else "# E0b: reasoning-kept conversations\n\n"
    )
    (RES / "SUMMARY.md").write_text(head + "\n".join(L) + "\n")
    make_figure(cell, P, longs, agent)
    print("\n".join(L))


def km_curve(first: list, n: list, grid) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate of P(at least one divergence within the first L tokens) for L in
    grid, from each output's first-divergence offset (None = none seen) and its length (where
    observation stops). -> (estimate, lower, upper, outputs still observed at L); 95% Greenwood."""
    t_ev = np.array(sorted(f for f in first if f is not None), float)
    t_all = np.array([f if f is not None else x for f, x in zip(first, n)], float)
    S, var, pts = 1.0, 0.0, []
    for t in np.unique(t_ev):
        r = (t_all >= t).sum()  # still observed and still canonical just before token t
        d = (t_ev == t).sum()
        S *= 1 - d / r
        var += d / (r * (r - d)) if r > d else 0.0
        pts.append((t, S, S * math.sqrt(var)))
    F, lo, hi, risk = [], [], [], []
    for Lk in grid:
        prev = [(S_, se) for t, S_, se in pts if t < Lk]
        S_, se = prev[-1] if prev else (1.0, 0.0)
        F.append(1 - S_), lo.append(max(0.0, 1 - S_ - 1.96 * se)), hi.append(min(1.0, 1 - S_ + 1.96 * se))  # fmt: skip
        risk.append((np.array(n) >= Lk).sum())
    return np.array(F), np.array(lo), np.array(hi), np.array(risk)


def make_figure(cell: dict, P: dict, longs: list, agent: list) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    color = dict(zip(SLUGS, ["#2a78d6", "#eb6834", "#1baf7a"]))
    short = {s: s.replace("-A3B", "").replace("-A17B", "") for s in SLUGS}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), facecolor=surface)

    def style(ax, title, xlabel):
        ax.set_facecolor(surface)
        ax.set_title(title, fontsize=10.5, color=ink, loc="left", pad=10)
        ax.set_xlabel(xlabel, fontsize=9.5, color=muted)
        ax.tick_params(colors=muted, labelsize=9, length=0)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")

    def labels(ax, ends, gap):  # direct labels at the line ends, nudged apart
        last = -1e9
        for y, x, m in sorted(ends):
            last = max(y, last + gap)
            ax.annotate(short[m], (x, last), xytext=(9, 0), textcoords="offset points", fontsize=9, color=ink, va="center")  # fmt: skip

    def curve(ax, cs, ks, m, **kw):
        fd = [first_div_exchange(c) for c in cs]
        xs, ys, lo, hi = [], [], [], []
        for j in ks:
            at = [(f is not None and f <= j) for c, f in zip(cs, fd) if c["K"] >= j]
            if len(at) < 30:
                continue
            a, b = wilson_ci(sum(at), len(at))
            xs.append(j), ys.append(100 * np.mean(at)), lo.append(100 * a), hi.append(100 * b)
        ax.errorbar(xs, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], color=color[m], marker="o", mec=color[m] if "mfc" in kw else surface, capsize=0, elinewidth=1.2, zorder=3, **{"lw": 2, "ms": 6.5, "mew": 1.2, **kw})  # fmt: skip
        return xs, ys

    for ax, mix in zip(axes[:2], MIXES):
        lg = [c for c in longs if c["mix"] == mix]
        kmax = max([6] + [c["K"] for c in lg])
        ends = []
        for m in SLUGS:
            cs = cell.get((m, mix, 1.0), [])
            if not cs:
                continue
            p = P[m, mix, 1.0][0]
            kk = np.linspace(0, kmax, 200)
            ax.plot(kk, 100 * (1 - (1 - p) ** kk), color=color[m], lw=1.1, ls=(0, (2, 2)), alpha=0.9, zorder=2)  # fmt: skip
            xs, ys = curve(ax, cs, range(1, 7), m)
            lm = [c for c in lg if c["model"] == m]
            if lm:
                xs, ys = curve(ax, lm, range(2, kmax + 1, 2), m, mfc=surface, lw=1.2, ms=5.5)
            if xs:
                ends.append((ys[-1], xs[-1], m))
        ax.set_ylim(0, None)
        labels(ax, ends, 0.055 * ax.get_ylim()[1])
        ax.set_xlim(0.5, kmax * 1.3)
        ax.set_xticks(range(1, kmax + 1) if kmax <= 6 else [1, *range(2, kmax + 1, 2)])
        n = [len(cell.get((m, mix, 1.0), [])) for m in SLUGS]
        ttl = (
            "Letter-game-heavy task mix" if mix == "provoking" else "Ordinary assistant tasks only"
        )
        sub = f"n = {' / '.join(f'{x:,}' for x in n)} conversations of 3 to 6 exchanges"
        if lg:
            nl = [sum(c["model"] == m for c in lg) for m in SLUGS]
            sub += f"\nhollow: separate {kmax}-exchange conversations, n = {' / '.join(str(x) for x in nl if x)}"  # fmt: skip
        style(ax, f"{ttl}\n{sub}", "exchanges so far (k)")
    axes[0].set_ylabel("conversations with at least one divergence", fontsize=9.5, color=muted)

    ax = axes[2]
    lmax = 16000 if any(r["set"] == "long" for r in agent) else 6000
    grid_L = np.arange(0, lmax + 1, 100)
    ends = []
    for m in SLUGS:
        rs = [r for r in agent if r["model"] == m and r["replayable"]]
        if not rs:
            continue
        first, n, _ = agent_first(rs)
        F, lo, hi, risk = km_curve(first, n, grid_L)
        # past 6,000 tokens only the second sample is left; stop once half of it has finished,
        # because the outputs still running are then a self-selected (maths-heavy) subset
        n_long = sum(r["set"] == "long" for r in rs)
        ok = (risk >= 30) & ((grid_L <= 6000) | (risk >= n_long / 2))
        ax.fill_between(grid_L[ok], 100 * lo[ok], 100 * hi[ok], color=color[m], alpha=0.13, lw=0)
        ax.plot(grid_L[ok], 100 * F[ok], color=color[m], lw=2, zorder=3)
        ends.append((100 * F[ok][-1], grid_L[ok][-1], m))
    ax.set_ylim(0, 100)
    labels(ax, ends, 5.5)
    ax.set_xlim(0, lmax * 1.3)
    ax.set_xticks(range(0, lmax + 1, 1000 if lmax <= 6000 else 4000))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    nm = len({r["model"] for r in agent}) or 1
    n_main, n_long = sum(r["set"] == "main" for r in agent) // nm, sum(r["set"] == "long" for r in agent) // nm  # fmt: skip
    sub = f"{n_main} outputs per model cut at 6,000 tokens" + (f",\n{n_long} more cut at 16,000 (Kaplan-Meier over both;\ndrawn while at least half of those are still generating)" if n_long else "")  # fmt: skip
    style(ax, f"One long maths / code-planning task (single output)\n{sub}", "first L sampled tokens of the output (reasoning + answer)")  # fmt: skip
    ax.set_ylabel("outputs with at least one divergence", fontsize=9.5, color=muted)

    handles = [plt.Line2D([], [], color=color[m], lw=2, marker="o", ms=6, mec=surface, label=short[m]) for m in SLUGS]  # fmt: skip
    handles.append(plt.Line2D([], [], color=muted, lw=1.1, ls=(0, (2, 2)), label="if turns were independent: 1 − (1 − p)^k, p = share of turns divergent"))  # fmt: skip
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9.5, labelcolor=ink)  # fmt: skip
    fig.text(0.008, 0.985, "With reasoning kept in context, how quickly does a conversation pick up a non-canonical tokenisation?", fontsize=12.5, color=ink, va="top", weight="bold")  # fmt: skip
    fig.text(0.008, 0.945, "Share of live token-level conversations whose sampled ids differ from the re-tokenised text. Temperature 1.0; bars and bands are 95% intervals. Note the different y-axes.", fontsize=9.5, color=muted, va="top")  # fmt: skip
    fig.tight_layout(rect=(0, 0.055, 1, 0.915), w_pad=2.5)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "e0b_thinking.png", dpi=170, facecolor=surface)
    print("figure ->", FIG / "e0b_thinking.png")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "report"
    if stage == "extract":
        extract_convs()
        extract_agentic()
        extract_capped()
    elif stage == "verify":
        verify()
    elif stage == "slim":
        slim()
    elif stage == "expand":
        expand()
    else:
        run_report()
