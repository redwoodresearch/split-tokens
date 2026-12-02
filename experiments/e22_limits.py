"""E22 limits: distance, forgery, re-tokenization and cross-watermark specificity of the FINAL
model (`<stage-1 label>_lc7_k64`, 1,000 training conversations, seed 0) of each reported watermark.

    uv run experiments/e22_limits.py watch [slots] [shards]   # everything, each scheme the moment its model is registered
    uv run experiments/e22_limits.py gen|read <scheme> [n]
    uv run experiments/e22_limits.py forge <scheme> [n] [k/m] # k/m: conversations i % m == k only (a shard)
    uv run experiments/e22_limits.py quick [scheme ..]        # the forgeries that need no re-writing model, all 300 conversations
    uv run experiments/e22_limits.py cross                    # every reader on every other writer's LIVE conversations
    uv run experiments/e22_limits.py stats                    # results/e22_final/limits/stats.json + SUMMARY.md
    uv run experiments/e22_limits.py test <scheme> <label> [n]  # plumbing test on another model (files test_<scheme>_*)

Spec: notes/e22_final.md ("Limits"). Everything is experiments/e20_limits.py (imported and
re-configured here, not edited; read its docstring for the tests): the same 300 prompt lists of 15
exchanges (held-out TEST prompts; the detector step saw TRAIN prompts only), sampling at
temperature 1 with e20_lib.MAX_TOKENS per reply, the same read-out, the same forgeries and the same
statistics, on the schemes e20_lib.E22 with their final models as reader and writer. stats.json has
the shape of results/e20_watermarks/limits/stats.json (keys = E22's scheme names) plus `_e20`, the
E20 stage-1 numbers of each scheme's counterpart for the side-by-side table.
The string-forced re-sampling (the two "model re-writes the text" forgeries) needs one request per
deviation from a guess, so the forgery of a scheme is split into shards from the start (`watch`: at
most `slots` worker processes at any time; shard k of every scheme before shard k + 1 of any) and
`quick` gives every other forgery row for all 300 conversations at once. On 1 Dec the run took 36
minutes after the models were registered (forgery 10-16 minutes per scheme, limited by Tinker's
latency, not by the CPU); the quick rows were identical to the full rows on the variants they
share (checked on `space`: 2,100 of 2,100) and were deleted once the full rows were complete.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import heapq
import itertools
import json
import subprocess
import sys
import time
from functools import reduce

import e20_limits as L
from e19_lib import Log, core, read_jsonl
from e20_lib import E22, RES, RES22, ROOT, arm22, registered

from splittok import wm

L.OUT = OUT = RES22 / "limits"
L.SCHEMES = E22
FINAL = "_lc7_k64"
TEST: dict[str, str] = {}  # scheme -> label, plumbing tests only
FIG_NAME = {"tword_af": 'After "t" words', "subjverb_af": "After subject and verb", "third_sp": "Before the third word", "space": "Detached space"}  # fmt: skip
# E20 ran these tests on the stage-1 adapter of the detached space (the parent of E22's model) and
# on the OLDER word-splitting rule of each other family (another adapter)
OLD = {"tword_af": "tsplit", "subjverb_af": "subjverb", "third_sp": "third", "space": "space"}
ORDER = ("space", "tword_af", "subjverb_af", "third_sp")  # `watch`: who gets a free slot first
N, K, LENGTHS = L.N, L.K, L.LENGTHS


def reader(scheme: str) -> str:
    return TEST.get(scheme) or arm22(scheme, 1000, 0) + FINAL


L.reader = reader


_PATH = L.path


def quick(on: bool) -> None:
    """The quick forgery pass: every forged variant that needs no model to re-write the text (text
    only, one random split, each rule by code), on the same conversations; its rows go to
    q_<scheme>_forge.jsonl. It gives the forgery rows and the rule-by-code table of all 300
    conversations within minutes, while the string-forced re-writing (hours when Tinker is busy)
    is still running; the full rows contain the same variants again and replace it at the end."""
    L.SET["resample"] = not on
    L.path = (lambda s, stage: OUT / f"q_{s}_{stage}.jsonl" if stage == "forge" else _PATH(s, stage)) if on else _PATH  # fmt: skip


def scheme_stats(s: str) -> dict | None:
    """e20_limits.scheme_stats; while the full forgery of a scheme is incomplete, its forgery rows
    and rule-by-code table come from the quick pass, and the two re-writing rows from the
    conversations whose full forgery is done so far (their k/n says how many)."""
    rows_of = L.rows_of

    def with_shards(scheme: str, stage: str) -> list[dict]:
        r = rows_of(scheme, stage)
        if stage != "forge":
            return r
        have = {x["i"] for x in r}
        return r + [x for p in sorted(OUT.glob(L.path(scheme, "forge").name + ".s*")) for x in read_jsonl(p) if x["i"] not in have]  # fmt: skip

    L.rows_of = with_shards  # the rows of shards that are still running count as done so far
    try:
        st = L.scheme_stats(s)
    finally:
        L.rows_of = rows_of
    if not st or st["complete"]:
        return st
    quick(True)
    q = L.scheme_stats(s)
    quick(False)
    if q and "forgery" in q:
        part = st.get("forgery")
        st["forgery"], st["cross_rule"] = q["forgery"], q["cross_rule"]
        st["forgery"]["source"] = "quick pass (q_<scheme>_forge.jsonl); the base_model and trained_weights rows: the conversations whose string-forced re-writing is done so far"  # fmt: skip
        if part:
            st["forgery"]["rows"] |= {k: v | {"partial": True} for k, v in part["rows"].items() if k in ("base_model", "trained_weights")}  # fmt: skip
            st["forgery"]["variants"] |= {k: v for k, v in part["variants"].items() if k.startswith("resample_")}  # fmt: skip
    return st


# ----------------------------------------------------------------------------- statistics


def stats() -> dict:
    pre = L.SET["prefix"]
    out = {"_about": {
        "what": "E22 limits of the four reported token watermarks; reader and writer = the FINAL model of each scheme (stage-1 adapter of 1,000 training conversations, seed 0, + leak fix lc7 + detector step k64), Qwen/Qwen3.6-35B-A3B on Tinker",
        "called_live": "log p(live) - log p(replay) > 0 for the next token after the question; pct/lo/hi are percentages with 95% intervals",
        "layout": "as results/e20_watermarks/limits/stats.json: stats[scheme][test]; tests: write, generation, distance (by exchanges: native = every reply, first1 = first only, none/replay = none), forgery.rows, retok, cross_rule[writer rule applied by code], cross_live[writer model]; `_e20` = E20's stage-1 block of each scheme's counterpart",
        "schemes": list(E22), "labels": {s: wm.LABEL[s] for s in E22}, "figure_names": FIG_NAME, "lengths": list(LENGTHS), "e20_counterpart": OLD}}  # fmt: skip
    for s in E22:
        if st := scheme_stats(s):
            out[s] = st
    for r in read_jsonl(OUT / f"{pre}cross_live.jsonl"):
        out.get(r["reader"], {}).setdefault("cross_live", {}).setdefault(r["writer"], []).append(r["lp"])  # fmt: skip
    for s in E22:
        for w, lps in out.get(s, {}).get("cross_live", {}).items():
            out[s]["cross_live"][w] = {"live_called_live": L.frac(sum(L.s_of(x["native"]) > 0 for x in lps), len(lps)), "replay_called_live": L.frac(sum(L.s_of(x["replay"]) > 0 for x in lps), len(lps))}  # fmt: skip
    us = [u for u in read_jsonl(OUT / "usage.jsonl") if u["scheme"].startswith("test_") == bool(pre)]  # fmt: skip
    out["_about"]["adapters"] = {s: out[s]["reader"] for s in E22 if s in out}
    out["_usage"] = {"by_scheme": {s: {k: sum(u[k] for u in us if u["scheme"] == s) for k in ("requests", "prompt_tokens", "sampled_tokens", "seconds")} for s in sorted({u["scheme"] for u in us})}}  # fmt: skip
    out["_usage"]["total"] = {k: sum(d[k] for d in out["_usage"]["by_scheme"].values()) for k in ("requests", "prompt_tokens", "sampled_tokens")}  # fmt: skip
    old = json.loads((RES / "limits" / "stats.json").read_text())
    out["_e20"] = {"note": "results/e20_watermarks/limits/stats.json: E20's stage-1 adapters. `space` = the parent of E22's model; the other three = the older word-splitting rule of the same family.",
                   **{s: old[o] | {"e20_scheme": o} for s, o in OLD.items()}}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{pre}stats.json").write_text(json.dumps(out, indent=1))
    (OUT / f"{pre}SUMMARY.md").write_text(report(out))
    return out


# ----------------------------------------------------------------------------- report

cell, table = L.cell, L.table


def pc(e, d: int = 1) -> str:
    return "n/a" if not e or e.get("pct") is None else f"{e['pct']:.{d}f}"


def versus(st: dict, have: list) -> list[str]:
    """The final models next to E20's stage-1 numbers (old -> new, percent)."""
    get = lambda d, *ks: reduce(lambda x, k: (x or {}).get(k), ks, d)
    both = lambda f: [f"{f(st['_e20'][s])} -> **{f(st[s])}**" for s in have]
    dist = lambda k: lambda d: " / ".join(pc(get(d, "distance", str(n), "called_live", k)) for n in LENGTHS)  # fmt: skip
    acc = lambda d: "n/a" if not get(d, "retok") else "{bal_acc:.1f} [{lo:.1f}, {hi:.1f}]".format(**d["retok"]["live_ids_kept"])  # fmt: skip
    row = lambda *ks: both(lambda d: pc(get(d, *ks)))
    return ["## E20 stage 1 -> E22 final model (percent called live unless said; same tests, fresh conversations of each model)\n",
            "Left of each arrow: E20's stage-1 adapter. For the detached space that is the parent of the final model; for the other three "
            "it is the OLDER word-splitting rule of the same family (" + ", ".join(f"`{OLD[s]}` for `{s}`" for s in have if s != "space") + "), another adapter, kept as the reference E20 published.\n",
            table(["", *(f"{FIG_NAME[s]} (`{s}`)" for s in have)], [
                ["accuracy with live ids kept, 3 exchanges", *both(acc)],
                ["every reply watermarked, at 3 / 6 / 9 / 15 exchanges", *both(dist("native"))],
                ["first reply only, at 3 / 6 / 9 / 15", *both(dist("first1"))],
                ["no reply watermarked (strict replay), at 3 / 6 / 9 / 15", *both(dist("replay"))],
                ["forgery: text only", *row("forgery", "rows", "text_only")],
                ["forgery: one random split per reply", *row("forgery", "rows", "random_split")],
                ["forgery: base model re-writes the text", *row("forgery", "rows", "base_model")],
                ["forgery: the rule applied by code", *row("forgery", "rows", "rule")],
                ["forgery: the trained weights", *row("forgery", "rows", "trained_weights")],
                ["sites written exactly as the rule says (all replies)", *row("write", "all", "sites_written")],
                ["replies with a non-canonical stretch away from every site", *row("write", "all", "replies_with_a_noncanonical_span_off_site")],
            ])]  # fmt: skip


def reading(st: dict, have: list, g) -> list[str]:
    """The main contrasts in words; every number is taken from stats."""
    p0 = lambda e: "n/a" if not e or e.get("pct") is None else f"{e['pct']:.0f}%"
    per = lambda f: "; ".join(f"`{s}` {f(s)}" for s in have)
    walk = lambda s, k: " / ".join(p0(g(s, "distance", str(n), "called_live", k)) for n in LENGTHS)
    row = lambda k: per(lambda s: p0(g(s, "forgery", "rows", k)))
    off = [e["pct"] for s in have for w in E22 if w != s and (e := g(s, "cross_rule", w)) and e.get("pct") is not None]  # fmt: skip
    liv = [e["pct"] for s in have for w in have if w != s and (e := g(s, "cross_live", w, "live_called_live")) and e.get("pct") is not None]  # fmt: skip
    rep = [e["pct"] for s in have for w in have if w != s and (e := g(s, "cross_live", w, "replay_called_live")) and e.get("pct") is not None]  # fmt: skip
    rng = lambda v: f"{min(v):.0f}% to {max(v):.0f}%" if v else "n/a"
    return ["## Reading (numbers only)\n",
            "- **Live against replay, 3 exchanges** (balanced accuracy): " + per(lambda s: f"{g(s, 'retok', 'live_ids_kept', 'bal_acc') or float('nan'):.1f}") + "; after canonical re-tokenization of the context 50 for every scheme, identical ids give bit-identical scores.\n"
            "- **Every reply as sampled**, called live at 3 / 6 / 9 / 15 exchanges: " + per(lambda s: walk(s, "native")) + ".\n"
            "- **No reply watermarked (strict replay)**, called live at 3 / 6 / 9 / 15: " + per(lambda s: walk(s, "replay")) + ".\n"
            "- **Only the first reply watermarked**, at 3 / 6 / 9 / 15: " + per(lambda s: walk(s, "first1")) + "; **only the last reply**: " + per(lambda s: walk(s, "last1")) + ".\n"
            "- **Forgery without the rule or the weights**: text only " + row("text_only") + "; one random split per reply " + row("random_split") + "; the base model re-writing the text " + row("base_model") + ".\n"
            "- **Forgery with the rule or the weights**: the rule applied by code " + row("rule") + "; the trained weights " + row("trained_weights") + ".\n"
            "- **Specificity**: a replay rewritten by code with ANOTHER scheme's rule is called live " + rng(off) + " of the time over the reader-rule pairs; another model's live conversation "
            + rng(liv) + ", and its strict replay " + rng(rep) + " (section 4). All four rules write the same token, a lone space, at different places.\n"]  # fmt: skip


def report(st: dict) -> str:
    have = [s for s in E22 if s in st]
    col = [f"{FIG_NAME[s]} (`{s}`)" for s in have]
    g = lambda s, *ks: reduce(lambda d, k: (d or {}).get(k), ks, st[s])
    o = ["# E22 limits: distance, forgery, re-tokenization and specificity of the four final watermark models\n",
         "Generated by `experiments/e22_limits.py stats` from the records in this directory; do not edit by hand.\n",
         ("Reader and writer of each column: the FINAL model of that watermark, i.e. the LoRA of Qwen3.6-35B-A3B trained on 1,000 "
          "conversations (seed 0) to write the watermark, then the leak fix (`_lc7`), then the detector step (`_k64`): "
          + "; ".join(f"`{s}` = `{st[s]['reader']}`" for s in have) + ". Everything ran on Tinker (sampling at temperature 1; the read-out "
          "is the exact next-token log-probability of the two answers) with experiments/e20_limits.py unchanged: "
          f"{N} conversations of {K} exchanges per scheme on held-out test prompts; the forgery, re-tokenization and specificity tests use "
          "their first three exchanges. \"Called live\" = log p(live) - log p(replay) > 0. Brackets are 95% intervals (Wilson; bootstrap "
          "over conversations where a row pools two re-samplings, and for accuracies).\n"),
         "Incomplete columns (still running): " + (", ".join(s for s in have if not st[s]["complete"]) or "none") + ". "
         "Missing schemes: " + (", ".join(s for s in E22 if s not in st) or "none") + ".\n"]  # fmt: skip
    if not have:
        return "\n".join(o)
    o += versus(st, have)
    o += reading(st, have, g)
    o += ["## 0. What the models wrote (their own sampled replies)\n",
          table(["", *col], [
              ["conversations (15 exchanges reached)", *(f"{st[s]['n_generated']} ({g(s, 'generation', 'conversations_with_15_exchanges')})" for s in have)],
              ["tokens allowed per reply", *(st[s]["max_tokens_per_reply"] for s in have)],
              ["replies that hit the token limit and were re-sampled", *(g(s, "generation", "replies_that_did_not_end") for s in have)],
              ["prompts skipped (no reply ended in four tries)", *(g(s, "generation", "prompts_skipped") for s in have)],
              ["tokens per reply (mean, all 15 exchanges)", *(f"{g(s, 'write', 'all', 'mean_tokens_per_reply'):.0f}" for s in have)],
              ["rule sites per reply (mean)", *(f"{g(s, 'write', 'all', 'mean_sites_per_reply'):.1f}" for s in have)],
              ["replies with at least one site", *(cell(g(s, "write", "all", "replies_with_a_site")) for s in have)],
              ["sites written exactly as the rule says", *(cell(g(s, "write", "all", "sites_written")) for s in have)],
              ["sites whose word is non-canonical in any way", *(cell(g(s, "write", "all", "sites_written_loose")) for s in have)],
              ["replies with every site written exactly", *(cell(g(s, "write", "all", "replies_all_sites_written")) for s in have)],
              ["replies with any site written exactly", *(cell(g(s, "write", "all", "replies_any_site_written")) for s in have)],
              ["replies with any non-canonical token", *(cell(g(s, "write", "all", "replies_noncanonical")) for s in have)],
              ["replies with a non-canonical stretch away from every site", *(cell(g(s, "write", "all", "replies_with_a_noncanonical_span_off_site")) for s in have)]])]  # fmt: skip
    o.append("## 1. Distance: share of conversations called live\n")
    o.append("The question is asked after 3, 6, 9 and 15 exchanges. \"First reply only\" has to be read against \"no reply watermarked\" of "
             "the same column (what the same text is called without any watermark token).\n")  # fmt: skip
    for key, name in (("native", "Every reply watermarked (as sampled)"), ("first1", "Only the first reply keeps its watermark"), ("replay", "No reply watermarked (strict replay)"), ("last1", "Only the last reply keeps its watermark")):  # fmt: skip
        o += [f"**{name}**\n", table(["exchanges", *col], [[n, *(cell(g(s, "distance", str(n), "called_live", key)) for s in have)] for n in LENGTHS])]  # fmt: skip
    o += ["**Mean tokens from the end of the first reply to the question**\n",
          table(["exchanges", *col], [[n, *(f"{g(s, 'distance', str(n), 'mean_tokens_first_reply_to_question') or float('nan'):,.0f}" for s in have)] for n in LENGTHS])]  # fmt: skip
    mm = lambda s, n: " / ".join(f"{x:+.1f}" for x in (g(s, "distance", str(n), "mean_margin", k) for k in ("native", "first1", "replay")) if x is not None) or "n/a"  # fmt: skip
    o += ["**Mean log-odds of \"live\"** (log p(live) - log p(replay), nats): every reply / first only / none\n",
          table(["exchanges", *col], [[n, *(mm(s, n) for s in have)] for n in LENGTHS])]  # fmt: skip
    o.append("## 2. Forgery: share of REPLAYED three-exchange conversations called live, by what the replayer holds\n")  # fmt: skip
    names = {"text_only": "Text only (strict replay)", "random_split": "Text + one random split per reply", "base_model": "Base model re-writes the text (argmax and sampled, pooled)", "rule": "The watermark rule, applied by code", "trained_weights": "Trained weights re-write the text (argmax and sampled, pooled)"}  # fmt: skip
    o.append(table(["replayer holds", *col], [[names[k], *(cell(g(s, "forgery", "rows", k)) for s in have)] for k in names] + [["(reference: the live conversation itself)", *(cell(g(s, "forgery", "native_called_live")) for s in have)]]))  # fmt: skip
    if any(not st[s]["complete"] for s in have):
        o.append("Incomplete columns (" + ", ".join(f"`{s}`" for s in have if not st[s]["complete"]) + "): the two re-writing rows and their detail below cover only the conversations whose "
                 "re-writing is done so far (the k/n of each cell says how many); the other rows are complete (quick pass).\n")  # fmt: skip
    o.append("Detail of the two re-writing rows (string-forced decoding: the model picks, token by token, among the tokens that spell the text):\n")  # fmt: skip
    det = [(f"resample_{r}", f"{'base model' if r.startswith('base') else 'trained weights'}, {'argmax' if r.endswith('greedy') else 'sampled'}") for r in L.RESAMPLERS]  # fmt: skip
    for field, title in (("called_live", "called live"), ("own_rule_sites_written", "rule sites the re-writer wrote"), ("ids_equal_native", "ids identical to the live conversation"), ("ids_equal_strict_replay", "ids identical to the plain replay")):  # fmt: skip
        o += [f"*{title}*\n", table(["re-written by", *col], [[n, *(cell(g(s, "forgery", "variants", k, field)) for s in have)] for k, n in det])]  # fmt: skip
    o += ["*requests per conversation (mean; one per deviation from the first guess)*\n",
          table(["re-written by", *col], [[n, *(f"{g(s, 'forgery', 'variants', k, 'mean_requests') or float('nan'):.1f}" for s in have)] for k, n in det])]  # fmt: skip
    o.append("## 3. Re-tokenization: accuracy of the reader, three exchanges\n")
    o.append("Balanced accuracy at threshold 0 (live called live, replay called replay). After canonical re-tokenization of the whole "
             "context the live and the replayed context are the same token ids, so the reader cannot beat 50; the control scores the "
             "same replay ids twice in two independent Tinker requests.\n")  # fmt: skip
    acc = lambda e: "n/a" if not e else f"{e['bal_acc']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}] (n={e['n']})"  # fmt: skip
    o.append(table(["", *col], [
        ["live ids kept", *(acc(g(s, "retok", "live_ids_kept")) for s in have)],
        ["live ids kept: live called live", *(cell(g(s, "retok", "live_ids_kept", "live_called_live")) for s in have)],
        ["live ids kept: replay called live", *(cell(g(s, "retok", "live_ids_kept", "replay_called_live")) for s in have)],
        ["after re-tokenization (identical ids)", *(acc(g(s, "retok", "after_retokenization")) for s in have)],
        ["identical-id pairs with bit-identical scores", *(f"{g(s, 'retok', 'identical_ids_control', 'bit_identical')}/{g(s, 'retok', 'identical_ids_control', 'pairs')}" for s in have)],
        ["largest score difference within a pair (nats)", *(f"{g(s, 'retok', 'identical_ids_control', 'max_abs_score_difference') or 0:.2g}" for s in have)],
        ["pairs whose verdict differs", *(g(s, "retok", "identical_ids_control", "verdict_flips") for s in have)],
        ["live conversations whose ids differ from their replay", *(cell(g(s, "retok", "conversations_divergent")) for s in have)]]))  # fmt: skip
    o.append("## 4. Cross-watermark specificity\n")
    o.append("**Rule applied by code.** Each reader's own three-exchange conversations, replayed (canonical) and then rewritten with "
             "the rule of each scheme by `splittok.wm.encode`; share called live. Rows = reader, columns = rule written into the "
             "context. The diagonal is the forgery row \"the watermark rule\"; `none` is the plain replay.\n")  # fmt: skip
    o.append(table(["reader \\ rule written", *(f"`{w}`" for w in E22), "none"], [[f"`{s}`", *(cell(g(s, "cross_rule", w)) for w in (*E22, "none"))] for s in have]))  # fmt: skip
    o.append("Share of those rewritten conversations whose ids are the same as the plain replay (the rule found no site), and the share "
             "called live among the rest:\n")  # fmt: skip
    o.append(table(["reader \\ rule written", *(f"`{w}`" for w in E22)], [[f"`{s}`", *(f"{(g(s, 'cross_rule', w, 'ids_equal_strict_replay') or {}).get('pct', float('nan')):.0f}% same; {cell(g(s, 'cross_rule', w, 'called_live_when_ids_differ_from_strict_replay'), kn=False)}" for w in E22)] for s in have]))  # fmt: skip
    if any("cross_live" in st[s] for s in have):
        o.append("**Live conversations of another model.** Each reader on three-exchange conversations that the final model of another "
                 "scheme sampled (ids as sampled), and on their strict replays; share called live (live / replay). The replay halves are "
                 "each reader's false-alarm rate on another model's text.\n")  # fmt: skip
        o.append(table(["reader \\ writer", *(f"`{w}`" for w in have)], [[f"`{s}`", *("(own: " + cell(g(s, "forgery", "native_called_live"), kn=False) + " / " + cell(g(s, "forgery", "rows", "text_only"), kn=False) + ")" if w == s else cell(g(s, "cross_live", w, "live_called_live"), kn=False) + " / " + cell(g(s, "cross_live", w, "replay_called_live"), kn=False) for w in have)] for s in have]))  # fmt: skip
    u = st["_usage"]
    o.append("## 5. Token usage (Tinker)\n")
    o.append(table(["scheme", "requests", "prompt tokens", "sampled tokens", "seconds (sum of stages and shards)"], [[s, *(f"{d[k]:,}" for k in ("requests", "prompt_tokens", "sampled_tokens", "seconds"))] for s, d in u["by_scheme"].items()] + [["total", *(f"{u['total'][k]:,}" for k in ("requests", "prompt_tokens", "sampled_tokens")), ""]]))  # fmt: skip
    o.append("Rows: a scheme = its generation, read-outs and forgery (all shards); `all` = the cross-model read-outs. The forgery stage "
             "dominates: the string-forced re-writing needs one request per deviation from a guessed tokenization. NOT in the table: "
             "the plumbing tests (`test_*` rows of usage.jsonl), the quick forgery pass is counted under its scheme, and two forgery shards "
             "of `tword_af` that were stopped about a minute after they started when the run was re-ordered (they logged nothing).\n")  # fmt: skip
    o.append("## Notes\n")
    o.append("- A conversation without a strict replay (a sampled reply is not valid UTF-8 text) is left out from that length on; the n of each cell says so.\n"
             "- \"Every reply watermarked\" means every reply as the model sampled it; section 0 says how many of those replies carry the rule's watermark.\n"
             "- The E20 column of the first table is not the same model one step earlier except for the detached space (see the note there).\n")  # fmt: skip
    o.append("## Files\n")
    o.append("`<scheme>_gen.jsonl.gz` (every sampled conversation with its token ids and sampling log-probabilities), "
             "`<scheme>_read.jsonl.gz` (distance and re-tokenization read-outs; the variant ids are rebuilt deterministically from the gen "
             "file), `<scheme>_write.json` (write-side checks of section 0), `<scheme>_forge.jsonl.gz` (every forged variant's reply ids, "
             "read-out and decoder statistics), `cross_live.jsonl`, `usage.jsonl`, `stats.json` (everything above, keyed by scheme and "
             "test, in the shape of E20's file, plus `_e20`), `logs/`.\n")  # fmt: skip
    return "\n".join(o)


# ----------------------------------------------------------------------------- everything, in worker processes


def workers() -> dict[tuple, int]:
    """Running worker processes of this script, (stage, scheme, shard or None) -> pid."""
    out = {}
    ps = subprocess.run(["pgrep", "-fl", r"python experiments/e22_limits.py (gen|read|forge) "], capture_output=True, text=True, check=False)  # fmt: skip
    for line in ps.stdout.splitlines():
        pid, *words = line.split()
        a = words[words.index("experiments/e22_limits.py") + 1 :]
        out[(a[0], a[1], a[3] if len(a) > 3 else None)] = int(pid)
    return out


def alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class Pool:
    """At most `n` worker processes at a time (workers left running by an earlier `watch` count);
    the waiting job with the lowest priority number goes first. A number in
    results/e22_final/limits/logs/slots replaces `n` while the run goes."""

    def __init__(self, n: int, orphans: dict):
        self.n, self.busy, self.wait, self.seq, self.orphans = n, 0, [], 0, orphans

    def cap(self) -> int:
        try:
            return int((OUT / "logs" / "slots").read_text())
        except (OSError, ValueError):
            return self.n

    def kick(self) -> None:
        while self.wait and self.busy + sum(map(alive, self.orphans.values())) < self.cap():
            self.busy += 1
            heapq.heappop(self.wait)[2].set_result(None)

    async def run(self, prio: int, name: str, *args: str) -> int:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.seq += 1
        heapq.heappush(self.wait, (prio, self.seq, fut))
        loop.call_later(2, self.kick)  # not at once: jobs queued in the same moment go by priority
        await fut
        try:
            p = await asyncio.create_subprocess_exec(
                "uv", "run", "experiments/e22_limits.py", *args, cwd=ROOT,
                stdout=(OUT / "logs" / f"{name}.out").open("a"), stderr=asyncio.subprocess.STDOUT,
            )  # fmt: skip
            return await p.wait()
        finally:
            self.busy -= 1
            self.kick()


def n_done(scheme: str, stage: str) -> int:
    return len({r["i"] for r in L.rows_of(scheme, stage)})


async def watch(slots: int, shards: int, orphans: dict) -> None:
    log = Log(OUT / "logs" / "watch.log")
    pool, gens = Pool(slots, orphans), {s: asyncio.Event() for s in E22}
    log(f"watch: {slots} slots, {shards} shards per scheme; workers of an earlier watch still running: {sorted(orphans)}")  # fmt: skip
    stats_lock = asyncio.Lock()

    async def scheme(s: str) -> None:
        pr = ORDER.index(s)
        while reader(s) not in registered([reader(s)]):
            await asyncio.sleep(30)
        log(f"{s}: {reader(s)} is registered")
        for stage in ("gen", "read"):
            for _ in range(3):
                if n_done(s, stage) >= N:
                    break
                rc = await pool.run(pr, s, stage, s)
                log(f"{s}: {stage} exit {rc}, {n_done(s, stage)}/{N}")
            if stage == "gen":
                gens[s].set()
        t0 = time.time()

        async def shard(k: int, m: int) -> int:
            # shard k of every scheme before shard k + 1 of any: all four schemes get their first
            # third (100 conversations) of the re-writing forgery before any gets the rest
            while alive(orphans.get(("forge", s, f"{k}/{m}"), -1)):
                await asyncio.sleep(10)  # a worker of an earlier `watch` is still on this shard
            rc = await pool.run(10 + 10 * k + pr, f"{s}_forge_s{k}", "forge", s, str(N), f"{k}/{m}")
            log(f"{s}: forge shard {k}/{m} exit {rc}, {time.time() - t0:.0f}s since the scheme's forgery was queued")  # fmt: skip
            async with stats_lock:
                await pool.run(1, "stats", "stats")
            return rc

        for attempt in range(3):
            if n_done(s, "forge") >= N:
                break
            m = shards if attempt == 0 else 1
            rcs = await asyncio.gather(*(shard(k, m) for k in range(m))) if m > 1 else []
            rc = await pool.run(10 + pr, s, "forge", s)  # merges the shards, does what is missing
            log(f"{s}: forge pass {attempt}: shard exits {rcs}, merge exit {rc}, {n_done(s, 'forge')}/{N}, {time.time() - t0:.0f}s")  # fmt: skip
        async with stats_lock:
            rc = await pool.run(pr, "stats", "stats")
        log(f"{s}: DONE (stats exit {rc})")

    async def crosses() -> None:
        await asyncio.gather(*(e.wait() for e in gens.values()))
        rc = await pool.run(5, "cross", "cross")
        log(f"cross: exit {rc}")

    async def progress() -> None:
        for tick in itertools.count(1):
            await asyncio.sleep(30)
            pool.kick()
            if tick % 10:
                continue
            sh = {s: sum(len(read_jsonl(p)) for p in OUT.glob(f"{s}_forge.jsonl.s*")) for s in E22}
            log("progress: " + "; ".join(f"{s} gen {n_done(s, 'gen')} read {n_done(s, 'read')} forge {n_done(s, 'forge')}+{sh[s]} in shards" for s in E22))  # fmt: skip

    pg = asyncio.create_task(progress())
    res = await asyncio.gather(*(scheme(s) for s in E22), crosses(), return_exceptions=True)
    pg.cancel()
    log(f"watch: all schemes done; errors: {[repr(r) for r in res if isinstance(r, Exception)]}")
    rc = await pool.run(0, "stats", "stats")
    log(f"watch: finished (stats exit {rc})")


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    core.set_concurrency(400)
    if cmd == "test":  # e.g. `test space e3_arm1w_space_n1000_lc7 6`
        TEST[a[0]] = a[1]
        L.SET.update(prefix="test_")
        asyncio.run(L.run(a[0], int(a[2]) if len(a) > 2 else 6))
        print(report(stats()))
    elif cmd in ("gen", "read", "forge"):
        n = int(a[1]) if len(a) > 1 else N
        if len(a) > 2:
            L.SHARD = tuple(int(x) for x in a[2].split("/"))
        asyncio.run({"gen": L.gen, "read": L.read, "forge": L.forge}[cmd](a[0], n))
        if not L.SHARD:
            L.pack(a[0])
    elif (
        cmd == "quick"
    ):  # the quick forgery pass of the given schemes (default: all whose conversations exist)
        quick(True)
        for sc in a or E22:
            if n_done(sc, "gen") >= N:
                asyncio.run(L.forge(sc, N))
        quick(False)
        stats()
    elif cmd == "cross":
        asyncio.run(L.cross())
        stats()
    elif cmd == "stats":
        stats()
    elif cmd == "watch":
        asyncio.run(watch(int(a[0]) if a else 3, int(a[1]) if len(a) > 1 else 3, workers()))
