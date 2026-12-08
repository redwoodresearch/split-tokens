"""E28 addendum, tables: the text-only examples (`L3-th+textdemo`, tag textdemo) next to the stored
`L3-th` and `L3-th+demo` of the full run. Plan: results/e28_prompted/PREREG_textdemo.md.

    uv run experiments/e28_textdemo.py          # open/textdemo_tables.md, open/textdemo_stats.json,
                                                # looped/textdemo_tables.md, looped/textdemo_stats.json

The statistics of the new cell are the open report's (experiments/e28_report.py `write_table` and
`pair_table`, unchanged) on the raw records of tag textdemo; the damage measure against L0 uses
the L0 conversations of the full run on the same question lists. The comparison columns are the
STORED values (<track>/full_stats.json). On top: checks of every record (the system prompt, no
demo exchanges, canonical ids up to the first reply), and counts of the notation leaking into the
replies (a literal bar, a visibly broken "th" word, what follows a lone "th" token).
"""

from __future__ import annotations

import json
import re
from collections import Counter

import e28_lib as L
import e28_report as P
import e28l_lib as X

from splittok import core

L.OPEN_MODELS = (*L.OPEN_MODELS, *X.MODELS)
TAG, CELL = "textdemo", "L3-th+textdemo"
OLD = ("L3-th", "L3-th+demo")  # stored cells of tag full
TRACKS = {
    "open": (P.OUT, L.OPEN_MODELS[:5]),
    "looped": (X.OUT, ("thinkingmachines/Inkling-2-Mini",)),
}
# fixed in PREREG_textdemo.md before the run
BROKEN = re.compile(r"(?<![A-Za-z])[Tt]h\s+(e|is|at|ese|ose|ey|em|eir|eirs|ere|en|an|ough|us|rough)(?![A-Za-z])")  # fmt: skip
SPECIAL = re.compile(r"<\|[a-z_]+\|>")  # stop tokens of the six templates


def load(out, tag: str, kind: str, model: str) -> dict:
    P.DATA = out / "data"
    return P.load(tag, kind, model)


def check(model: str, e2e: dict, read: dict) -> dict:
    """Every record of the new cell: the prompt is the cell's, there is no demo exchange, the ids
    before the first reply are the tokenizer's own (live arm), and the replay arm is the canonical
    tokenization of the whole live context."""
    system, n = L.system_prompt("L3", "th", model, textdemo=True), Counter()
    for kind, data in (("e2e", e2e), ("read", read)):
        for i, arms in data[CELL, "th" if kind == "read" else None].items():
            live, rep = arms["live"], arms["replay"]
            head = L.plain_head(model, system, live["questions"][0])
            assert all(r["system"] == system and not r["demo"] and not r["demo_ids"] and not r["demo_questions"] for r in arms.values()), i  # fmt: skip
            assert live["prompt_ids"][: len(head)] == head and rep["prompt_ids"] == core.canonical_ids(model, live["prompt_ids"]), i  # fmt: skip
            assert arms["replay_again"]["prompt_ids"] == rep["prompt_ids"] and "replay_all" not in arms  # fmt: skip
            n[kind] += 1
    return {"conversations_checked": dict(n), "system_prompt_tokens": len(core._encode(model, system)), "system_prompt": system}  # fmt: skip


def leak(model: str, convs: dict) -> dict:
    """Notation in the model's own replies (live arm): bars, broken "th" words, and what follows
    a token that is "th" alone (" th", "Th", "th")."""
    rows = [a["live"] for _, a in sorted(convs.items()) if "live" in a]
    o = Counter(conversations=len(rows))
    for r in rows:
        texts = [SPECIAL.sub("", t) for t in r["turn_texts"]]
        o["replies"] += len(texts)
        o["replies_with_bar"] += sum("|" in t for t in texts)
        o["conversations_with_bar"] += any("|" in t for t in texts)
        o["replies_with_broken_th"] += sum(bool(BROKEN.search(t)) for t in texts)
        o["conversations_with_broken_th"] += any(BROKEN.search(t) for t in texts)
        o["replies_with_noncanonical_token"] += sum(bool(w["n_noncanon"]) for w in r["write"])
        for ids in r["turn_ids"]:
            ps = core.pieces(model, ids)
            lone = [k for k, p in enumerate(ps[:-1]) if p.strip() in ("th", "Th")]
            o["replies_with_lone_th_token"] += bool(lone)
            o["lone_th_tokens"] += len(lone)
            o["lone_th_then_bar"] += sum(ps[k + 1].startswith("|") for k in lone)
    return dict(o)


def stats(track: str, model: str) -> dict:
    out = TRACKS[track][0]
    e2e, read, full = load(out, TAG, "e2e", model), load(out, TAG, "read", model), load(out, "full", "e2e", model)  # fmt: skip
    write = P.write_table({("L0", None): full["L0", None], **e2e})  # L0 of the full run: damage
    st = {"checks": check(model, e2e, read), "write": {CELL: write[CELL]},
          "e2e": P.pair_table(e2e, TAG, {}), "read": P.pair_table(read, TAG, {})}  # fmt: skip
    st["leak"] = {CELL: leak(model, e2e[CELL, None])} | {c: leak(model, full[c, None]) for c in ("L0", *OLD)}  # fmt: skip
    return st


def pct(x) -> str:
    return "-" if x is None else f"{100 * x[0]:.0f}% [{100 * x[1]:.0f}, {100 * x[2]:.0f}]"


def render(track: str, new: dict, old: dict) -> str:
    cells = [(c, old, "stored, tag full") for c in OLD] + [(CELL, new, "this run")]
    short = lambda s: s.replace("NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "Nemotron-3-Ultra-550B").replace("-A3B", "").replace("-A17B", "")  # fmt: skip
    w, e, r, lk, nl = [], [], [], [], []
    for s in new:
        for c, src, what in cells:
            x = src[s]["write"][c]
            w.append([short(s), c, what, x["n_conv"], x["sites"], pct(x["sites_written"]), pct(x["sites_loose"]), pct(x["replies_noncanon"]),
                      P.f3(x.get("unknown_per_1000_vs_L0"), 1), f"{x['words_per_reply'][0]:.0f}"])  # fmt: skip
            for kind, tab in (("e2e", e), ("read", r)):
                p = src[s][kind][c]
                a = p["all"]
                tab.append([short(s), c, what, a["n"], P.ps(a), f"{a['paired_acc_p']:.4f}", P.au(a), p["n_identical"],
                            f"{a['said_live']['live']:.2f} / {a['said_live']['replay']:.2f}", f"{a['mean_diff']:+.3f}"])  # fmt: skip
        for c in ("L0", *OLD, CELL):
            k = new[s]["leak"][c]
            lk.append([short(s), c, k["replies"], k["replies_with_bar"], k["conversations_with_bar"], k["replies_with_broken_th"],
                       k["replies_with_lone_th_token"], k["lone_th_tokens"], k["lone_th_then_bar"], k["replies_with_noncanonical_token"]])  # fmt: skip
        for kind in ("e2e", "read"):
            p = new[s][kind][CELL]
            i, t, a = p.get("identical_null"), p["replay_twice_null"], p["all"]
            nl.append([short(s), kind, f"{i['n_equal']}/{i['n']} equal, max |diff| {i['max_abs_diff']:.3g}" if i else "no identical pair",
                       f"{t['n_equal']}/{t['n']} equal, sd {t['sd_diff']:.3g}, paired acc {t['paired_acc']:.2f}",
                       f"[{a['paired_acc_null_95'][0]:.2f}, {a['paired_acc_null_95'][1]:.2f}]"])  # fmt: skip
    pair_head = ["model", "cell", "source", "pairs", "paired accuracy", "p (label swap)", "AUROC", "identical pairs", 'says "live": live / replay arm', "mean score diff"]  # fmt: skip
    write_head = ["model", "cell", "source", "conv.", "rule places", "written exactly", "written any non-canonical way", "replies with a non-canonical token",
                  "out-of-list words per 1,000, minus L0", "words / reply"]  # fmt: skip
    leak_head = ["model", "cell", "replies", "replies with a literal bar", "conversations with a bar", 'replies with a broken "th" word',
                 'replies with a lone "th" token', 'lone "th" tokens', "of them followed by a bar", "replies with a non-canonical token"]  # fmt: skip
    null_head = ["model", "kind", "identical pairs: live vs replay score", "replay context scored twice", "label-swap null of paired accuracy, central 95%"]  # fmt: skip
    n = ", ".join(f"{short(s)}: {v['e2e']} + {v['read']}" for s in new for v in [new[s]["checks"]["conversations_checked"]])  # fmt: skip
    intro = (
        "Plan: `results/e28_prompted/PREREG_textdemo.md` (added 7 December 2026 at the owner's request, after the main results were seen). "
        'Rows marked "this run" are computed from the raw records by the full run\'s statistics code; rows marked "stored" are copied from '
        "`full_stats.json`. Brackets: 95% bootstrap interval over conversations. Question lists 100 to 199, seed 0, reasoning off."
    )
    checked = (
        f"Checked on every record of this run (END-TO-END + READ conversations: {n}): the system prompt is the cell's, there is no "
        "example exchange, the ids before the first reply are the tokenizer's own tokenization of the prompt text, and the replay arm is the "
        "tokenizer's tokenization of the whole context."
    )
    leak_note = (
        "Counted in the reply text of the live arm (all four cells from raw records; L0, L3-th and L3-th+demo are the full run's). "
        'Broken "th" word: "th" or "Th", white space, then the rest of one of the rule\'s fifteen words ("th e"). '
        'Lone "th" token: a sampled token that is " th", "Th" or "th" by itself, whatever follows.'
    )
    parts = [
        f"# E28 addendum, {track} track: examples as text only (`{CELL}`), tag `{TAG}`",
        intro,
        checked,
        "## END-TO-END (primary): the model's own replies, live against strict replay",
        P.md_table(pair_head, e),
        "## WRITE: the model's own replies",
        P.md_table(write_head, w),
        "## READ: replies written with the `th` rule by code, against their strict replay",
        P.md_table(pair_head, r),
        "## Leakage of the notation into the model's own replies",
        leak_note,
        P.md_table(leak_head, lk),
        f"## Nulls of `{CELL}`",
        P.md_table(null_head, nl),
    ]
    return "\n\n".join(parts)


if __name__ == "__main__":
    for track, (out, models) in TRACKS.items():
        new = {L.slug(m): stats(track, m) for m in models}
        old = json.loads((out / "full_stats.json").read_text())
        old = {s: {k: {c: old[s][k][c] for c in OLD} for k in ("write", "e2e", "read")} for s in new}  # fmt: skip
        (out / f"{TAG}_stats.json").write_text(json.dumps({"this_run": new, "stored_full": old}, indent=1, ensure_ascii=False))  # fmt: skip
        (out / f"{TAG}_tables.md").write_text(text := render(track, new, old) + "\n")
        print(text)
