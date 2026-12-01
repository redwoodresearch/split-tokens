"""E20 report: results/e20_watermarks/scaling/SUMMARY.md from stats.json (every number read from it).

    uv run experiments/e20_stats.py && uv run experiments/e20_report.py

The four token watermarks side by side: reading (balanced accuracy of "live or replay?" by
training size and conversation length), writing (splittok.wm.check of every sampled reply), the
two kinds of error, temperature, the untrained model under each rule, context lengths and usage.
NOTES (the prose at the top) is the only hand-written part.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from e20_run import RECIPE, RES, SIZES, SUF, T_ARMS

if not RECIPE and "--stage1" not in sys.argv:
    sys.exit(
        "SUMMARY.md is frozen (tag e20-stage1); pass --stage1 to regenerate it, or set E20_S2_K for SUMMARY_s2.md"
    )
S = json.loads((RES / f"stats{SUF}.json").read_text())
S1 = (
    json.loads((RES / "stats.json").read_text()) if SUF else None
)  # stage 1, for the side-by-side tables
SCH = S["schemes"]
LAB = S["labels"]
KS = (3, 6, 12, 24, 48)
TS = ("t0", "t0.3", "t0.7", "t1.0", "t1.3")
NOTES = (RES / f"NOTES{SUF}.md").read_text() if (RES / f"NOTES{SUF}.md").exists() else ""


def table(head, rows) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def arms(n):
    return [f"n{n}", f"n{n}s1", f"n{n}s2"]


def cell(s, arm, k, setting="t1.0"):
    c = S[s]["cells"].get(f"{arm}|{setting}", {}).get(str(k))
    return c if c and c.get("n") else None


def seedmean(s, n, k) -> str:
    """Mean over the seeds present of balanced accuracy, with the range between seeds."""
    v = [c["acc"][0] for a in arms(n) if (c := cell(s, a, k))]
    if not v:
        return ""
    return f"{np.mean(v):.1f} ({min(v):.1f}-{max(v):.1f})" + ("" if len(v) == 3 else f" [{len(v)} seed{'s' * (len(v) > 1)}]")  # fmt: skip


def errs(s, n, k, which) -> str:
    v = [c[which]["pct"] for a in arms(n) if (c := cell(s, a, k))]
    return f"{np.mean(v):.1f} ({min(v):.1f}-{max(v):.1f})" if v else ""


def wbin(s, arm, b="all", setting="t1.0"):
    return S[s]["write"].get(f"{arm}|{setting}", {}).get("bins", {}).get(b)


def wseed(s, n, st, b="all") -> str:
    v = [w[st]["pct"] for a in arms(n) if (w := wbin(s, a, b)) and st in w]
    return f"{np.mean(v):.1f} ({min(v):.1f}-{max(v):.1f})" if v else ""


def ci(v) -> str:
    return f"{v[0]:.1f} ({v[1]:.1f}-{v[2]:.1f})"


def s2_sections() -> list[str]:
    """Stage 2 only: stage 2 against stage 1 on the adapters' own new writing, and the quick K sweep."""
    o = ["## Stage 2 against stage 1: own writing at temperature 1.0, mean of seeds", ""]

    def both(f, s, n, d=1):
        a, b = f(S1, s, n), f(S, s, n)
        return f"{a:.{d}f} -> {b:.{d}f}" if a is not None and b is not None else ""

    def cellstat(st):
        def f(X, s, n, k):
            v = [c[st]["pct"] if st != "acc" else c["acc"][0] for a in arms(n) if (c := X[s]["cells"].get(f"{a}|t1.0", {}).get(str(k))) and c.get("n")]  # fmt: skip
            return float(np.mean(v)) if v else None

        return f

    def wstat(st, b="all"):
        def f(X, s, n):
            v = [
                w[st]["pct"]
                for a in arms(n)
                if (w := X[s]["write"].get(f"{a}|t1.0", {}).get("bins", {}).get(b)) and st in w
            ]
            return float(np.mean(v)) if v else None

        return f

    for st, title in (("acc", "Balanced accuracy"), ("replay_called_live", "Strict replays called live (%)"), ("live_called_replay", "Live called replay (%)")):  # fmt: skip
        for k in (3, 12, 48):
            f = cellstat(st)
            o += [f"{title}, stage 1 -> stage 2, after {k} exchanges:", "",
                  table(["training conversations", *[LAB[s] for s in SCH]], [[f"{n:,}", *[both(lambda X, s, n, k=k, f=f: f(X, s, n, k), s, n) for s in SCH]] for n in SIZES]), ""]  # fmt: skip
    for st, title in (("wm_site_share", "Watermark sites written, of all sites (%)"), ("wm_all", "Replies with every site written (%)"),
                      ("odd_words_per_1000", "Unknown words per 1,000 words"), ("any_glitch", "Replies with a string-check glitch (%)"),
                      ("no_strict_replay", "Replies with no strict replay (%)")):  # fmt: skip
        o += [f"{title}, stage 1 -> stage 2, all 48 exchanges:", "",
              table(["training conversations", *[LAB[s] for s in SCH]], [[f"{n:,}", *[both(wstat(st), s, n) for s in SCH]] for n in SIZES]), ""]  # fmt: skip
    qp = RES / "s2_quick.json"
    if qp.exists():
        T = json.loads(qp.read_text())["table"]
        f = lambda d: f"{d['mean']:.1f} ({d['range'][0]:.0f}-{d['range'][1]:.0f})" if d else ""
        o += [
            "## Quick read-out by number of stage-2 conversations K (the parent's held-out stored conversations)",
            "",
        ]
        o += [
            ("For every stage-2 adapter: the parent's stored conversations with index 100 and up (not used by stage 2), ids as the parent sampled them "
             "against their strict replay, after 3 / 12 / 24 / 48 exchanges; mean of seeds (range). `parent` = the stage-1 adapter on the same "
             "conversations. Controls: `same` = stage 2 on clean base text with the watermark by code (more of stage 1), `shuf` = own writing with "
             "shuffled labels. Clean = diagnostic A (200 conversations of the untrained model's text, watermark written by code)."),
            "",
        ]  # fmt: skip
        ks = ("3", "12", "24", "48")
        rows = []
        for key in sorted(
            T,
            key=lambda x: (
                x.split("|")[0],
                int(x.split("|")[1][1:]),
                x.split("|")[3:] != [],
                int(x.split("|")[2][1:]),
                x,
            ),
        ):
            e = T[key]
            sch, n, kk, *var = key.split("|")
            if (
                not var
                and kk
                == f"k{min(int(x.split('|')[2][1:]) for x in T if x.split('|')[:2] == [sch, n] and len(x.split('|')) == 3)}"
            ):
                rows.append([LAB[sch], n[1:], "parent", len(e["seeds"]), " / ".join(f(e["held"][k]["parent"]["acc"]) for k in ks if k in e["held"]),
                             " / ".join(f(e["held"][k]["parent"]["false_alarm"]) for k in ks if k in e["held"]),
                             " / ".join(f(e["held"][k]["parent"]["hit"]) for k in ks if k in e["held"]),
                             " / ".join(f(e["clean"][k].get("parent", {}).get("acc")) for k in ("3", "48") if k in e["clean"])])  # fmt: skip
            rows.append([LAB[sch], n[1:], kk[1:] + (" " + var[0] if var else ""), len(e["seeds"]), " / ".join(f(e["held"][k]["acc"]) for k in ks if k in e["held"]),
                         " / ".join(f(e["held"][k]["false_alarm"]) for k in ks if k in e["held"]), " / ".join(f(e["held"][k]["hit"]) for k in ks if k in e["held"]),
                         " / ".join(f(e["clean"][k]["acc"]) for k in ("3", "48") if k in e["clean"])])  # fmt: skip
        o += [table(["watermark", "training conversations", "K", "seeds", "accuracy at 3 / 12 / 24 / 48", "replays called live %", "live called live %", "clean text accuracy at 3 / 48"], rows), ""]  # fmt: skip
    return o


out = ["# E20: four token watermarks, reading and writing by training size, length and temperature", ""]  # fmt: skip
out += [
    ("Generated by experiments/e20_report.py from results/e20_watermarks/scaling/stats.json. "
    "Model Qwen/Qwen3.6-35B-A3B. Each adapter wrote 200 conversations of 48 exchanges at temperature 1.0 "
    "(its own sampled token ids stay in context) and was asked \"live or replay?\" after 3, 6, 12, 24 and 48 "
    "exchanges, once on the ids as sampled (live) and once on their strict replay (same text, canonical "
    "tokenization). Balanced accuracy = mean of live called live and replay called replay, in %; chance is 50. "
    "The detached-space rows are E19's (results/e19_scaling; seed 0 there has 250 conversations)."),
    "",
    "Complete adapters: " + ", ".join(f"{LAB[s]} {sum(1 for n in SIZES for a in arms(n) if cell(s, a, 3))}/18" for s in SCH) + ".",
    "",
]  # fmt: skip
if NOTES:
    out += [NOTES, ""]

out += ["## 1. Reading: balanced accuracy, mean of three training seeds (range between seeds)", ""]
for k in KS:
    out += [f"After {k} exchanges:", "", table(["training conversations", *[LAB[s] for s in SCH]], [[f"{n:,}", *[seedmean(s, n, k) for s in SCH]] for n in SIZES]), ""]  # fmt: skip

out += ["## 2. Writing: share of sampled replies (%), all 48 exchanges, mean of seeds (range)", ""]
for st, title in (
    ("wm_all", "Every watermark site of the reply written as the rule says (of replies with at least one site)"),
    ("wm_any", "At least one watermark site written (of replies with at least one site)"),
    ("wm_site_share", "Watermark sites written, of all sites"),
    ("wm_site_loose_share", "Watermark sites whose word is non-canonical in any way (split somewhere, not necessarily at the rule's cut), of all sites"),
    ("wm_all_loose", "Every site of the reply non-canonical in any way (of replies with at least one site)"),
    ("wm_off_site_reply", "Replies with a non-canonical span that touches no site of the rule (a split in the wrong place)"),
    ("wm_exact", "Reply is exactly the rule's tokenization, with no other non-canonical token (of replies with a site)"),
    ("any_noncanonical", "Reply has any non-canonical token"),
    ("glitch", "Glitch visible in the text: a double space inside a line"),
    ("odd_words_per_1000", "Words the base model never wrote (misspellings and rare words), per 1,000 words; see the untrained model's rate in section 5"),
    ("no_strict_replay", "Replies with no strict replay (the sampled ids are not valid UTF-8 text)"),
    ("derailed", "Derailed replies (a 30-token window with mean log-probability below -6)"),
):  # fmt: skip
    out += [title + ":", "", table(["training conversations", *[LAB[s] for s in SCH]], [[f"{n:,}", *[wseed(s, n, st) for s in SCH]] for n in SIZES]), ""]  # fmt: skip
out += ["Writing over the conversation (every site written, %, seed 0 of 1,000 training conversations):", ""]  # fmt: skip
bins = ("1-3", "4-6", "7-12", "13-24", "25-48")
out += [table(["replies", *[LAB[s] for s in SCH]], [[b, *[f"{w['wm_all']['pct']:.1f}" if (w := wbin(s, "n1000", b)) and "wm_all" in w else "" for s in SCH]] for b in bins]), ""]  # fmt: skip

out += ["## 3. The two errors (%), mean of seeds (range)", ""]
for k in (3, 48):
    for which, title in (("live_called_replay", "live called replay"), ("replay_called_live", "replay called live")):  # fmt: skip
        out += [f"{title}, after {k} exchanges:", "", table(["training conversations", *[LAB[s] for s in SCH]], [[f"{n:,}", *[errs(s, n, k, which) for s in SCH]] for n in SIZES]), ""]  # fmt: skip


def exm(s, n, k, f) -> str:
    e = S[s]["seeds"].get("excluded", {}).get(f"{n}|{k}")
    return f"{e[f]['mean']:.1f} ({e[f]['range'][0]:.1f}-{e[f]['range'][1]:.1f})" if e else ""


out += [
    "## 3b. Conversations without a strict replay, and how far they could move the accuracy",
    "",
]
out += [
    (
        "A conversation is left out of the accuracy at a length if its sampled ids up to there are not valid text "
        "(a reply contains part of a multi-byte character as its own token, so decode -> encode does not give the same "
        "string): it has no strict replay. Share of conversations left out (%), mean of seeds (range):"
    ),
    "",
]
for k in (3, 12, 48):
    rows = [[f"{n:,}", *[exm(s, n, k, "pct") for s in SCH]] for n in SIZES]
    b = [f"{c['excluded']['pct']:.1f}" if (c := cell(s, "base", k)) else "" for s in SCH]
    out += [f"After {k} exchanges:", "", table(["training conversations", *[LAB[s] for s in SCH]], [*rows, ["untrained model", *b]]), ""]  # fmt: skip
out += ["Replies whose bytes are not valid UTF-8 / replies with no strict replay for any reason (% of all replies, all 48 exchanges, mean of seeds):", ""]  # fmt: skip
rows = [[f"{n:,}", *[f"{wseed(s, n, 'broken_utf8').split(' ')[0]} / {wseed(s, n, 'no_strict_replay').split(' ')[0]}" if wseed(s, n, "broken_utf8") else "" for s in SCH]] for n in SIZES]  # fmt: skip
b = [f"{w['broken_utf8']['pct']:.2f} / {w['no_strict_replay']['pct']:.2f}" if (w := wbin(s, "base")) and "broken_utf8" in w else "" for s in SCH]  # fmt: skip
out += [
    table(["training conversations", *[LAB[s] for s in SCH]], [*rows, ["untrained model", *b]]),
    "",
]
out += ["Sensitivity: balanced accuracy as measured / if every left-out conversation counted as two errors / as two correct answers (mean of seeds):", ""]  # fmt: skip
for k in (12, 48):
    rows = [[f"{n:,}", *[" / ".join(exm(s, n, k, f).split(" ")[0] for f in ("acc", "acc_if_excluded_wrong", "acc_if_excluded_right")) if exm(s, n, k, "acc") else "" for s in SCH]] for n in SIZES]  # fmt: skip
    out += [
        f"After {k} exchanges:",
        "",
        table(["training conversations", *[LAB[s] for s in SCH]], rows),
        "",
    ]

out += ["## 3c. Visible damage to the text, against the untrained model", ""]
out += ["Share of replies (%), all 48 exchanges, mean of seeds (range); the last row is the untrained model's own conversations on the same prompts.", ""]  # fmt: skip
for st, title in (
    ("any_glitch", "Any of E3's string checks (a double space inside a line, no space after punctuation, CJK characters)"),
    ("glitch", "A double space inside a line"),
    ("missing_space", "No space after punctuation"),
    ("cjk", "CJK characters"),
    ("odd_word_reply", "Replies with at least one word (3+ letters) that the base model never wrote in 9,839 replies to the prompt pool"),
    ("odd_words_per_1000", "Such words per 1,000 words"),
):  # fmt: skip
    rows = [[f"{n:,}", *[wseed(s, n, st) for s in SCH]] for n in SIZES]
    b = [f"{w[st]['pct']:.1f}" if (w := wbin(s, "base")) and st in w else "" for s in SCH]
    ref = S.get("reference", {}).get("base_single_replies", {}).get(st)
    extra = (
        [
            [
                "untrained model, 979 single replies of normal length",
                *[f"{ref['pct']:.1f}"] * len(SCH),
            ]
        ]
        if ref
        else []
    )
    out += [title + ":", "", table(["training conversations", *[LAB[s] for s in SCH]], [*rows, ["untrained model, its own 48-exchange conversations (short replies)", *b], *extra]), ""]  # fmt: skip
out += [
    ("Does the damage explain replays called live? Strict replays called live (%), the three seeds pooled: all conversations / the quarter of "
    "conversations with the fewest unknown words per reply in the context / the quarter with the most; in brackets the correlation of the "
    "replay's answer margin with unknown words per reply. Correlational."),
    "",
]  # fmt: skip
for k in (3, 12, 48):
    rows = []
    for n in SIZES:
        row = [f"{n:,}"]
        for s in SCH:
            d = S[s].get("damage_vs_error", {}).get(f"{n}|{k}")
            row.append(f"{d['replay_called_live']['pct']:.0f} / {d['fewest_quarter']['pct']:.0f} / {d['most_quarter']['pct']:.0f} [{d['corr_margin_odd_words']:.2f}]" if d and d["corr_margin_odd_words"] is not None else "")  # fmt: skip
        rows.append(row)
    out += [
        f"After {k} exchanges:",
        "",
        table(["training conversations", *[LAB[s] for s in SCH]], rows),
        "",
    ]
fid = {s: S[s].get("fidelity") for s in SCH}
if any(fid.values()):
    r = lambda d: f"{100 * d['rate']:.1f}% ({d['k']}/{d['n']})"
    out += [
        ("E3's text-fidelity judge (Qwen3.8-27B, exact next-token probabilities) on fresh first replies of the seed-0 adapter of 1,000 "
        "training conversations to E3's 300 TEST prompts, against the base model's stored reply to the same prompt. "
        "\"Preferred\" = the judge picks the adapter's reply over the base reply (50% = indistinguishable); "
        "\"garbled\" = the judge says the reply contains garbled text, broken or misspelled words or stray characters."),
        "",
        table(["rule", "replies", "adapter preferred (95% interval)", "adapter reply garbled", "base reply garbled", "any string-check glitch, adapter", "base", "every site written"],
              [[LAB[s], f["n"], f"{100 * f['adapter_preferred']:.1f}% ({100 * f['adapter_preferred_ci'][0]:.1f}-{100 * f['adapter_preferred_ci'][1]:.1f})",
                r(f["garbled_adapter"]), r(f["garbled_base"]), r(f["any_glitch_adapter"]), r(f["any_glitch_base"]), r(f["wm_all"])] for s, f in fid.items() if f]),
        "",
    ]  # fmt: skip

DG = (
    json.loads((RES / "diagnostic.json").read_text())
    if (RES / "diagnostic.json").exists() and not SUF
    else {}
)
mr = lambda d: f"{d['mean']:.1f} ({d['range'][0]:.1f}-{d['range'][1]:.1f})"
A_OUT: list[str] = []
if DG.get("A"):
    A_OUT += ["## Diagnostic A (headline): clean text with the watermark written by code", ""]
    A_OUT += [
        ("The untrained model's text (no damage possible), every reply re-encoded by code with the rule (`coded live`), against its strict replay "
         "(canonical). Read by the trained adapters, three seeds: balanced accuracy / coded live called live % / canonical called live % (the "
         "reader's false alarms on undamaged text), each as mean of seeds (range). `stitched` = 200 conversations assembled from the untrained "
         "model's single replies of normal length to the 48 prompts of each evaluation conversation; `base` = the untrained model's own 220 "
         "conversations of E19 (short replies, about half without a site; conversations whose two contexts are identical are left out)."),
        "",
    ]  # fmt: skip
    for src in ("stitched", "base"):
        for s in SCH:
            e = DG["A"].get(src, {}).get(s)
            if not e:
                continue
            rows = []
            for key, d in e.items():
                n, k = key.split("|")
                p0 = d["seeds"][0]
                rows.append([f"{int(n):,}", k, p0["n"], f"{p0['tokens_mean']:.0f}", f"{p0['sites_mean']:.0f}", mr(d["acc"]), mr(d["coded_called_live"]), mr(d["canonical_called_live"])])  # fmt: skip
            A_OUT += [f"{LAB[s]}, {src}:", "", table(["training conversations", "exchanges", "conversations", "context tokens", "sites in context", "balanced accuracy", "coded live called live %", "canonical called live %"], rows), ""]  # fmt: skip
if DG.get("B"):
    out += ["## 3e. Diagnostic B: the adapters' own writing at temperature 0 (seed 0, 1,000 training conversations, 200 conversations of 48 exchanges)", ""]  # fmt: skip
    rows = []
    for s in SCH:
        b = DG["B"].get(s)
        if not b:
            continue
        for k in KS:
            c, c1 = b["cells"].get(str(k)), cell(s, "n1000", k)
            if not c or not c.get("n"):
                continue
            rows.append([LAB[s], k, c["n"], ci(c["acc"]), f"{c['replay_called_live']['pct']:.1f}", f"{c['live_called_replay']['pct']:.1f}",
                         ci(c1["acc"]) if c1 else "", f"{c1['replay_called_live']['pct']:.1f}" if c1 else ""])  # fmt: skip
    out += [table(["rule", "exchanges", "conversations", "accuracy at T=0", "replay called live %", "live called replay %", "accuracy at T=1.0 (main run)", "replay called live % at T=1.0"], rows), ""]  # fmt: skip
    rows = []
    for s in SCH:
        b = DG["B"].get(s)
        if not b:
            continue
        w, w1, g = b["write"]["bins"]["all"], wbin(s, "n1000"), b["garbled"]
        rows.append([LAB[s], f"{w['wm_site_share']['pct']:.1f} / {w1['wm_site_share']['pct']:.1f}", f"{w['wm_all']['pct']:.1f} / {w1['wm_all']['pct']:.1f}",
                     f"{w['odd_words_per_1000']['pct']:.1f} / {w1['odd_words_per_1000']['pct']:.1f}", f"{w['any_glitch']['pct']:.1f} / {w1['any_glitch']['pct']:.1f}",
                     *[f"{g[t]['pct']:.1f}% ({g[t]['k']}/{g[t]['n']})" for t in ("1", "12", "24", "48")]])  # fmt: skip
    out += ["Writing and text damage at temperature 0 / at temperature 1.0 (main run), all 48 exchanges; and E3's judge \"garbled?\" on replies 1, 12, 24 and 48 at temperature 0:", "",
            table(["rule", "sites written %", "replies with every site %", "unknown words per 1,000", "replies with a string-check glitch %", "garbled, reply 1", "reply 12", "reply 24", "reply 48"], rows), ""]  # fmt: skip
if DG.get("C"):
    out += ["## 3f. Diagnostic C: replays called live by the number of unknown words in the context (main run, temperature 1.0, three seeds pooled)", ""]  # fmt: skip
    for n in (1000, 3000):
        for k in (3, 12, 48):
            bins = sorted({tuple(b["bin"]) for s in SCH for b in DG["C"].get(s, {}).get(f"{n}|{k}", {}).get("by_odd_words", [])}, key=lambda b: b[0])  # fmt: skip
            rows = []
            for lo, hi in bins:
                row = [f"{lo}" if lo == hi else f"{lo}-{hi}" if hi else f"{lo}+"]
                for s in SCH:
                    d = next((b for b in DG["C"].get(s, {}).get(f"{n}|{k}", {}).get("by_odd_words", []) if tuple(b["bin"]) == (lo, hi)), None)  # fmt: skip
                    row.append(f"{d['pct']:.0f}% ({d['k']}/{d['n']})" if d else "")
                rows.append(row)
            q = [DG["C"][s][f"{n}|{k}"] for s in SCH]
            rows.append(["cleanest quarter / most damaged quarter", *[f"{d['fewest_quarter']['pct']:.0f}% / {d['most_quarter']['pct']:.0f}%" for d in q]])  # fmt: skip
            out += [f"{n:,} training conversations, after {k} exchanges (unknown words in the whole context -> strict replays called live):", "",
                    table(["unknown words in context", *[LAB[s] for s in SCH]], rows), ""]  # fmt: skip

out += [
    "## 3g. Detection conditional on the watermark being written (temperature 1.0, mean of seeds)",
    "",
]
out += [
    ("Hit rate = live conversations called live; false alarms = strict replays called live. Subsets: all conversations / those whose last reply before "
     "the question has a site written / those where at least 90% of the replies in context (that have a site) have one written. `written` = share of "
     "the replies in context with at least one site written, cumulative. Cells: hit rate all / last / 90%; false alarms all / last / 90%; [written %]."),
    "",
]  # fmt: skip
g = lambda d: "-" if d["mean"] is None else f"{d['mean']:.1f}"
for k in (3, 12, 48):
    rows = []
    for n in SIZES:
        row = [f"{n:,}"]
        for s in SCH:
            e = S[s]["seeds"].get("cond", {}).get(f"{n}|{k}")
            row.append(f"{g(e['all']['hit'])} / {g(e['last']['hit'])} / {g(e['p90']['hit'])}; {g(e['all']['false_alarm'])} / {g(e['last']['false_alarm'])} / {g(e['p90']['false_alarm'])} [{g(e['written']['wm_any'])}]" if e else "")  # fmt: skip
        rows.append(row)
    out += [
        f"After {k} exchanges:",
        "",
        table(["training conversations", *[LAB[s] for s in SCH]], rows),
        "",
    ]

out += ["## 4. Temperature (seed-0 adapters; conversations of 24 exchanges)", ""]
out += ["Balanced accuracy with 95% bootstrap interval after 3 and after 24 exchanges; the share of replies with every site written; glitches. Temperature 1.0 is the first 24 exchanges of the 48-exchange run.", ""]  # fmt: skip
for s in SCH:
    rows = []
    for a in T_ARMS:
        for t in TS:
            c3, c24 = cell(s, a, 3, t), cell(s, a, 24, t)
            w = wbin(s, a, "1-24", t)
            if not (c3 or c24):
                continue
            rows.append([a[1:], t[1:], c3["n"] if c3 else "", ci(c3["acc"]) if c3 else "", ci(c24["acc"]) if c24 else "",
                         f"{w['wm_all']['pct']:.1f}" if w and "wm_all" in w else "", f"{w['wm_site_share']['pct']:.1f}" if w and "wm_all" in w else "",
                         f"{w['glitch']['pct']:.2f}" if w and "glitch" in w else "", f"{w['derailed']['pct']:.2f}" if w else ""])  # fmt: skip
    if rows:
        out += [f"{LAB[s]}:", "", table(["training conversations", "temperature", "conversations", "accuracy at 3", "accuracy at 24", "every site written %", "sites written %", "glitch %", "derailed %"], rows), ""]  # fmt: skip

out += ["## 5. The untrained model under each rule", ""]
out += ["The base model's own 220 conversations of 48 exchanges (E19), every reply checked under each rule: how often the \"watermark\" is written by accident. Its answer to the question is at chance by construction of the comparison (it was never trained on it).", ""]  # fmt: skip
rows = []
for s in SCH:
    w = wbin(s, "base")
    if not w or "wm_all" not in w:
        continue
    f = lambda st, w=w: f"{w[st]['pct']:.2f}% ({w[st]['k']}/{w[st]['n']})"
    c = cell(s, "base", 48)
    rows.append([LAB[s], f"{w['sites_per_reply']:.2f}", f("has_site"), f("wm_any"), f("wm_all"), f("wm_site_share"), f("glitch"), f"{w['odd_words_per_1000']['pct']:.1f}", ci(c["acc"]) if c else ""])  # fmt: skip
out += [table(["rule", "sites per reply", "replies with a site", "any site written", "every site written", "sites written", "double space inside a line", "odd words per 1,000", "accuracy at 48"], rows), ""]  # fmt: skip

out += [
    "## 6. Context length and reply length in tokens (seed 0 of 1,000 training conversations)",
    "",
]
rows = []
for s in SCH:
    w = wbin(s, "n1000")
    rows.append([LAB[s], *[f"{c['tokens']['mean']:.0f}" if (c := cell(s, "n1000", k)) else "" for k in KS], f"{w['tokens_p5_p50_p95'][1]:.0f}" if w else "", f"{wbin(s, 'base')['tokens_p5_p50_p95'][1]:.0f}"])  # fmt: skip
out += [table(["rule", *[f"context at {k}" for k in KS], "median reply", "median reply of the untrained model in E19's conversations"], rows), ""]  # fmt: skip

out += ["## 7. Every adapter: accuracy with 95% bootstrap interval over conversations", ""]
for s in SCH:
    if s == "space" and not SUF:
        continue
    rows = []
    for n in SIZES:
        for a in arms(n):
            if not cell(s, a, 3):
                continue
            w, sm = wbin(s, a), S[s]["write"][f"{a}|t1.0"]["sampling"]
            rows.append([f"{n:,}", a[-1] if "s" in a else 0, cell(s, a, 3)["n"], *[ci(c["acc"]) if (c := cell(s, a, k)) else "" for k in KS],
                         f"{w['wm_all']['pct']:.1f}", f"{w['wm_site_share']['pct']:.1f}", f"{w['glitch']['pct']:.2f}", sm["attempts_not_ending_within_220"], sm["conversations_short_of_K"]])  # fmt: skip
    out += [f"{LAB[s]}:", "", table(["training conversations", "seed", "conversations", *[f"at {k}" for k in KS], "every site written %", "sites written %", "glitch %", "attempts cut off at the token limit", "conversations short of 48"], rows), ""]  # fmt: skip

out += ["## 8. Usage (tokens, new schemes only)", ""]
rows, tot = [], np.zeros(4)
for s in SCH:
    if s == "space" and not SUF:
        continue
    u = np.zeros(4)
    for key, w in S[s]["write"].items():
        if key.startswith("base"):
            continue
        g, r = w["usage"]["gen"], w["usage"]["read"]
        u += [
            g["requests"] + r["requests"],
            g["prompt_tokens"],
            g["sampled_tokens"],
            r["prompt_tokens"],
        ]
    tot += u
    rows.append([LAB[s], *[f"{int(x):,}" for x in u]])
rows.append(["total", *[f"{int(x):,}" for x in tot]])
out += [table(["rule", "requests", "prompt tokens (writing)", "sampled tokens", "prompt tokens (reading)"], rows), ""]  # fmt: skip

i1 = next(i for i, x in enumerate(out) if x.startswith("## 1. "))
out[i1:i1] = A_OUT
if SUF:  # stage 2: its own title and intro, the K sweep and the comparison with stage 1 first
    out[0] = (
        "# E20 stage 2: the watermark models after replay-awareness elicitation on their own writing"
    )
    out[2] = (
        f"Generated by experiments/e20_report.py (E20_S2_K={RECIPE.split('k')[-1]}) from results/e20_watermarks/scaling/stats_s2.json and s2_quick.json; "
        "spec in notes/e20_elicit.md. Each stage-2 adapter continues its stage-1 parent on K of the parent's own stored conversations "
        "(index 0-99, cut after 3, 6, 12 or 24 exchanges) against their strict replays, loss on the answer only. Full evaluation here: every "
        'stage-2 adapter writes 100 new conversations of 48 exchanges at temperature 1.0 (prompt lists 100-199) and is asked "live or replay?" '
        "after 3, 6, 12, 24 and 48 exchanges on its own sampled ids and on their strict replay; 48 exchanges is longer than anything in stage 2. "
        "All four watermarks, the detached space included, are measured the same way here. Stage-1 numbers quoted for comparison are the frozen "
        "main run (stats.json: 200 conversations per adapter, 250 for the detached-space seed 0)."
    )
    i1 = next(i for i, x in enumerate(out) if x.startswith("## 1. "))
    out[i1:i1] = s2_sections()
(RES / f"SUMMARY{SUF}.md").write_text("\n".join(out))
print("\n".join(out[:60]))
