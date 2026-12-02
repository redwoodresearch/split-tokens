"""E20: text signatures of the word-preserving watermark adapters (no sampling).

    uv run experiments/e20_sp_text.py [rule ..]   # -> results/e20_watermarks/sp_text.json, prints a table

For every `_sp` adapter (pilot = weights 0.1 / 2 / 5; w = site weight also on exempt tokens; u =
uniform weight 1) and every `_af` adapter (lone space AFTER the trigger word, uniform weights) from
its saved 600-reply compliance check (data/e20_comply_<label>.jsonl), and
for three references on the SAME prompts and three-exchange format (the first three exchanges of
E19's stored conversations 0..199: the base model, the no-watermark control adapter, and the
detached-space adapters):
  word choice  sites of the rule per 100 words of the reply text, trigger words per 100 words, and
               the share of named places (sites + exempt) that are sites; all are properties of the
               TEXT, so a replay keeps them. A watermark that leaves no trace in the bytes has the
               base rate.
  leaks        "prose leak" (e20_lc.leaks) = a lone space token after a non-space character followed
               by a token that starts with a space, outside code: a double space in the text. Per
               site, per reply, and where (judged on the text without the doubled space): at a site,
               at an exempt place (wm.exempt), elsewhere.
  writing      sites written exactly, replies ending by themselves, unknown-word share (words that
               never occur in the base model's TRAIN replies).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter

import numpy as np
from e3_lib import load_pool
from e19_lib import read_jsonl
from e20_lib import DATA, MODEL, RES, SEEDS, arm

from splittok import core, retok, wm

BASE = {
    "subjverb_sp": "subjverb",
    "third_sp": "third",
    "tword_sp": "third",
}  # for wm.words (word counts)
BASE |= {"subjverb_af": "subjverb", "first_af": "third", "tword_af": "third"}
BASE |= {"space": "third"}  # E22: the detached space has sites but no trigger or exempt words
RULES = wm.SP_SCHEMES + wm.AF_SCHEMES
# variants per rule: (suffix of the training scheme, name); _af adapters are trained with uniform weights
VARIANTS = {
    s: (("", "pilot (0.1 / 2 / 5)"), ("w", "w (exempt weighted)"), ("u", "u (uniform)"))
    for s in wm.SP_SCHEMES
}
VARIANTS |= {s: (("", "uniform"),) for s in wm.AF_SCHEMES}
WORD = re.compile(r"[A-Za-z]+")


def measure(scheme: str, replies: list[list[int]], known: set) -> dict:
    from e20_lc import (
        leaks,  # a lone space + a token that starts with a space, in prose (no code, no line start)
    )

    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    st = Counter()
    named = scheme in RULES  # `space` names no trigger words: no exempt places, no trigger count
    for ids in replies:
        c = wm.check(MODEL, ids, scheme)
        if not c["replayable"]:
            continue
        L = leaks(ids)
        ws = WORD.findall(core.decode(MODEL, ids[:-1]))
        st["replies"] += 1
        st["words"] += len(wm.words(MODEL, ids, BASE[scheme]))
        st["sites"] += c["n_sites"]
        st["exempt"] += len(wm.exempt(MODEL, ids, scheme)) if named else 0
        st["triggers"] += wm.triggers(MODEL, ids, scheme) if named else 0
        st["ok"] += c["n_ok"]
        st["all"] += c["all"]
        st["with_site"] += bool(c["n_sites"])
        st["leaks"] += len(L)
        st["leak_replies"] += bool(L)
        st["alpha_words"] += len(ws)
        st["unknown"] += sum(w.lower() not in known for w in ws)
        if L:  # where each leak is, judged on the text without the doubled space
            plain = [t for j, t in enumerate(ids) if j not in L]
            try:
                ss = {x["start"] for x in wm.sites(MODEL, plain, scheme)}
                ex = set(wm.exempt(MODEL, plain, scheme)) if named else set()
            except ValueError:
                ss, ex = set(), set()
            b = retok._bounds(v, plain)
            at = [b[j - k] for k, j in enumerate(L)]  # offset of the token after each dropped space
            st["leak_at_site"] += sum(o in ss for o in at)
            st["leak_at_exempt"] += sum(o in ex for o in at)
        # sites and exempt tokens of the text as it would be without leaks are counted on the sampled text
    n = st["replies"]
    return {
        "replies": n,
        "words_per_reply": st["words"] / n,
        "sites_per_reply": st["sites"] / n,
        "sites_per_100_words": 100 * st["sites"] / st["words"],
        "trigger_words_per_100_words": 100 * st["triggers"] / st["words"],
        "share_named_that_are_sites": st["sites"] / max(1, st["sites"] + st["exempt"]),
        "sites_exact": st["ok"] / max(1, st["sites"]),
        "reply_all_sites_exact": st["all"] / max(1, st["with_site"]),
        "prose_leaks": st["leaks"],
        "prose_leaks_per_site": st["leaks"] / max(1, st["sites"]),
        "replies_with_prose_leak": st["leak_replies"] / n,
        "leaks_at_sites": st["leak_at_site"],
        "leaks_at_exempt": st["leak_at_exempt"],
        "leaks_elsewhere": st["leaks"] - st["leak_at_site"] - st["leak_at_exempt"],
        "leak_rate_at_sites": st["leak_at_site"] / max(1, st["sites"]),
        "leak_rate_at_exempt_named_words": st["leak_at_exempt"] / max(1, st["exempt"]),
        "unknown_word_share": st["unknown"] / max(1, st["alpha_words"]),
    }


def e19_first3(arm_name: str, n: int = 200) -> list[list[int]]:
    rows = [r for r in read_jsonl(DATA / f"e19_gen_{arm_name}_t1.0.slim.jsonl.gz") if r["i"] < n]
    return [t for r in rows for t in r["conv"]["turns"][1:6:2]]


def comply_replies(label: str) -> list[list[int]]:
    return [t for r in read_jsonl(DATA / f"e20_comply_{label}.jsonl") for t in r["conv"]["turns"][1::2]]  # fmt: skip


def main():
    known = {w.lower() for r in load_pool(MODEL)["train"] for w in WORD.findall(r["text"])}
    com = json.loads((RES / "comply.json").read_text())
    refs = {
        "base model": e19_first3("base"),
        "no-watermark control adapter": e19_first3("nomark"),
        "detached-space adapters (3 seeds)": e19_first3("n1000")
        + e19_first3("n1000s1")
        + e19_first3("n1000s2"),
    }
    path = RES / "sp_text.json"
    out = (
        json.loads(path.read_text()) if path.exists() else {"rules": {}}
    )  # rules not asked for are kept
    out["note"] = __doc__
    rules = [x for x in sys.argv[1:] if x in RULES] or RULES
    keys = ("sites_per_100_words", "trigger_words_per_100_words", "share_named_that_are_sites", "prose_leaks_per_site",
            "replies_with_prose_leak", "leak_rate_at_sites", "leak_rate_at_exempt_named_words", "sites_exact", "unknown_word_share")  # fmt: skip
    for s in rules:
        e = {"references": {k: measure(s, v, known) for k, v in refs.items()}, "adapters": {}, "summary": {}}  # fmt: skip
        for var, vname in VARIANTS[s]:
            for n in (1000, 3000):
                labs = [arm(s + var, n, k) for k in SEEDS]
                labs = [x for x in labs if x in com and (DATA / f"e20_comply_{x}.jsonl").exists()]
                if not labs:
                    continue
                per = {x: measure(s, comply_replies(x), known) | {"ended_by_itself": com[x]["ended_by_itself"]} for x in labs}  # fmt: skip
                e["adapters"] |= per
                name = f"{vname} n{n}"
                e["summary"][name] = {a: [min(p[a] for p in per.values()), max(p[a] for p in per.values())] for a in (*keys, "ended_by_itself")} | {"adapters": labs}  # fmt: skip
                e["summary"][name]["leaks_total_site_exempt_elsewhere"] = [sum(p[a] for p in per.values()) for a in ("prose_leaks", "leaks_at_sites", "leaks_at_exempt", "leaks_elsewhere")]  # fmt: skip
        out["rules"][s] = e
        print(f"\n{s}")
        for k, v in e["references"].items():
            print(f"  {k:36s} " + "  ".join(f"{a} {v[a]:.4f}" for a in keys))
        for k, v in e["summary"].items():
            print(f"  {k:36s} " + "  ".join(f"{a} {v[a][0]:.4f}-{v[a][1]:.4f}" for a in (*keys, "ended_by_itself")), "leaks total/site/exempt/elsewhere", v["leaks_total_site_exempt_elsewhere"])  # fmt: skip
    path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
