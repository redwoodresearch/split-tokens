"""Independent recount of "verbs written the watermark's way" in E27 generated text.

Written without reading experiments/e27_gen_check.py. Uses from the repo only: the tokenizer and
its byte table (e27_lib.tok / e27_lib.vocab), and, as a cross-check of my own rule code, the
library's places() / check(). No model, no network, one process.

Layout found in the files (differs from the task note): gen.jsonl `ids` = the 100 NEW tokens only;
the prompt was BOS + the first `prefix_len` (= 64) ids of `marked` in data/e27/verb_gen.jsonl.gz
and is NOT inside `ids`.

Variants
  full   spaCy and the ordinary tokenization are computed on prompt text + generated text; a verb
         counts if its whole span (with its leading space) lies in the generated part.
  gen    spaCy and the ordinary tokenization are computed on the generated text alone.
Edge rule (default "strict"): a verb touching the end of the text is dropped (it may be cut off by
the 100-token limit); in `gen`, a verb at offset 0 is dropped when the prompt ended inside a word
(prompt's last char and the first generated char are both letters). "loose" keeps both.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import collections
import gzip
import itertools
import json
import re
import sys
from pathlib import Path

REPO = Path("/Users/kaushikreddy/Projects/split-tokens")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import e27_lib as L  # noqa: E402  (tokenizer, byte table; places()/check() only as a cross-check)
import spacy  # noqa: E402

JOBS = [
    "o3-7b-s1000__write__verb__k10000__s0__lr0.03",
    "o3-7b-s1413814__write__verb__k10000__s0__lr0.03",
    "o3-7b-s1000__write__verb__kr64__s0__lr0.0003",
    "o3-7b-s1413814__write__verb__kr64__s0__lr0.0003",
    "o3-7b-s1413814__write__verb__kr64__s0__lr0.0001",  # second r64 job at the last checkpoint
]
VOW = set("aeiouAEIOU")
TOK = L.tok()
BYTES = L.vocab().bytes_of
NLP = spacy.load("en_core_web_sm")
_enc_cache: dict[str, tuple] = {}


def enc(s: str) -> list[int]:
    return TOK.encode(s, add_special_tokens=False)


def piece_ids(s: str) -> tuple:
    if s not in _enc_cache:
        _enc_cache[s] = tuple(enc(s))
    return _enc_cache[s]


def raw(ids) -> bytes:
    return b"".join(BYTES[t] for t in ids)


def bounds(ids) -> list[int]:
    return list(itertools.accumulate((len(BYTES[t]) for t in ids), initial=0))


def my_cuts(word: str) -> list[int]:
    """Letters before each cut: after every vowel that is not the last letter."""
    return [i + 1 for i in range(len(word) - 1) if word[i] in VOW]


def rule_tokens(text: str, c0: int, c1: int) -> tuple[list[int], int]:
    """Tokens the rule writes for the word at chars [c0, c1) (with its one leading plain space)."""
    lead = 1 if c0 > 0 and text[c0 - 1] == " " else 0
    s = text[c0 - lead : c1]
    ks = [0, *(k + lead for k in my_cuts(text[c0:c1])), len(s)]
    out: list[int] = []
    for x, y in itertools.pairwise(ks):
        out += piece_ids(s[x:y])
    return out, lead


def verbs_of(text: str):
    return [(t.idx, t.idx + len(t.text)) for t in NLP(text) if t.pos_ == "VERB" and t.is_alpha]


def analyse(text: str, ids: list[int], lo: int, drop_first: bool):
    """Verbs of `text` (whose bytes are raw(ids)) with byte span starting at or after `lo`.

    Returns one record per VERB/alphabetic token in the region: status in
      nocut      no vowel before the last letter
      offgrid    span not on ordinary token boundaries
      same       rule's tokens equal the ordinary ones
      place      a place of the rule; then `how` in exact / plain / other
    and edge flags (`at_end`: touches the end of the text; `at_start`: starts at `lo` while the
    text before `lo` ends in a letter, only meaningful for the gen-only variant)."""
    tb = text.encode()
    assert raw(ids) == tb
    canon = enc(text)
    if raw(canon) != tb:
        return None
    cb = list(itertools.accumulate((len(c.encode()) for c in text), initial=0))
    cpos = {o: i for i, o in enumerate(bounds(canon))}
    gpos = {}
    for i, o in enumerate(bounds(ids)):
        gpos.setdefault(o, i)  # no zero-width tokens are expected; first index wins
    recs = []
    for c0, c1 in verbs_of(text):
        toks, lead = rule_tokens(text, c0, c1)
        a, z = cb[c0] - lead, cb[c1]
        if z <= lo:
            continue  # inside the prompt
        r = {"word": text[c0:c1], "a": a, "z": z, "straddle": a < lo, "at_end": z == len(tb),
             "at_start": bool(drop_first and a == lo)}  # fmt: skip
        if not my_cuts(text[c0:c1]):
            r["status"] = "nocut"
        elif a not in cpos or z not in cpos:
            r["status"] = "offgrid"
        elif toks == canon[cpos[a] : cpos[z]]:
            r["status"] = "same"
        else:
            r["status"] = "place"
            r["rule"] = toks
            if a in gpos and z in gpos:
                got = ids[gpos[a] : gpos[z]]
                r["got"] = got
                r["how"] = ("exact" if got == toks else "plain" if got == canon[cpos[a] : cpos[z]] else "other")  # fmt: skip
            else:  # the written tokens do not even start / end at the word's edges
                j0 = max(i for o, i in gpos.items() if o <= a)
                j1 = min(i for o, i in gpos.items() if o >= z)
                r["got"] = ids[j0:j1]
                r["how"] = "other"
        recs.append(r)
    return recs


def tally(recs, strict: bool):
    c = collections.Counter()
    for r in recs:
        if r["straddle"]:
            c["straddle_start"] += 1
            continue
        if strict and (r["at_end"] or r["at_start"]):
            c["dropped_edge"] += 1
            continue
        c["verbs"] += 1
        c[r["status"]] += 1
        if r["status"] == "place":
            c[r["how"]] += 1
    return c


# ------------------------------------------------------------------ a cheap misspelling count
WORD = re.compile(r"[A-Za-z]+")


def load_words():
    web2 = {w.strip().lower() for w in open("/usr/share/dict/web2") if w.strip()}
    seen = collections.Counter()
    for line in open(REPO / "data/e27/passages.jsonl"):
        r = json.loads(line)
        if r["split"] == "train":
            seen.update(w.lower() for w in WORD.findall(r["text"]))
    return web2, {w for w, n in seen.items() if n >= 3}


def known(w: str, web2, seen) -> bool:
    w = w.lower()
    if len(w) == 1 or w in web2 or w in seen:
        return True
    for suf, reps in (("ies", ("y",)), ("ied", ("y",)), ("es", ("", "e")), ("s", ("",)), ("ed", ("", "e")),
                      ("ing", ("", "e")), ("ly", ("",)), ("er", ("", "e")), ("est", ("", "e")), ("d", ("",))):  # fmt: skip
        if w.endswith(suf) and len(w) > len(suf) + 1:
            stem = w[: -len(suf)]
            for rep in reps:
                if stem + rep in web2:
                    return True
            if len(stem) > 2 and stem[-1] == stem[-2] and stem[:-1] in web2:  # stopped -> stop
                return True
    return False


def spell(text: str, lo_char: int, web2, seen):
    """Alphabetic words (maximal letter runs not glued to a digit, apostrophe or hyphen) that start
    at or after char `lo_char`, are not cut off by the start (previous char a letter is impossible
    for a maximal run, so: run must start at >= lo_char) or by the end of the text."""
    out = []
    for m in WORD.finditer(text):
        a, z = m.span()
        if a < lo_char or z == len(text):
            continue
        if (a > 0 and (text[a - 1].isalnum() or text[a - 1] in "'’-_")) or (z < len(text) and (text[z].isalnum() or text[z] in "'’-_")):  # fmt: skip
            continue
        out.append((m.group(), known(m.group(), web2, seen)))
    return out


def main():
    marked = {}
    with gzip.open(REPO / "data/e27/verb_gen.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            marked[r["pid"]] = r
    web2, seen = load_words()
    res, detail = {}, {}
    # the same misspelling count on the human continuation of the same 200 passages (floor)
    hw = []
    for r in marked.values():
        t_all = raw(r["marked"]).decode()
        hw += spell(t_all, len(raw(r["marked"][:64]).decode(errors="ignore")), web2, seen)
    human = {"words": len(hw), "unknown": sum(not k for _, k in hw),
             "words_lc": sum(w[0].islower() for w, _ in hw), "unknown_lc": sum(w[0].islower() and not k for w, k in hw)}  # fmt: skip
    for job in JOBS:
        rows = [json.loads(x) for x in open(REPO / "data/e27_runs" / job / "gen.jsonl")]
        C = {k: collections.Counter() for k in ("full_strict", "full_loose", "gen_strict", "gen_loose", "lib_gen")}  # fmt: skip
        notes = collections.Counter()
        words, det = [], []
        for row in rows:
            g = list(row["ids"])
            pre = marked[row["pid"]]["marked"][: row["prefix_len"]]
            assert len(g) == 100 and row["prefix_len"] == 64
            pb = raw(pre)
            # generated bytes may end inside a multi-byte character: drop trailing tokens until valid
            dropped = 0
            while True:
                try:
                    gtext = raw(g).decode()
                    ftext = (pb + raw(g)).decode()
                    break
                except UnicodeDecodeError:
                    g, dropped = g[:-1], dropped + 1
                    if dropped > 4:
                        raise
            notes["tokens_dropped_for_utf8"] += dropped
            notes["rows_with_eos"] += int(L.BOS in g)
            ptext = pb.decode()
            mid_word = bool(ptext) and ptext[-1].isalpha() and bool(gtext) and gtext[0].isalpha()
            notes["prompt_ends_inside_word"] += int(mid_word)
            full = analyse(ftext, pre + g, len(pb), False)
            gen = analyse(gtext, g, 0, mid_word)
            if full is None or gen is None:
                notes["row_not_round_trip"] += 1
                continue
            for name, recs in (("full", full), ("gen", gen)):
                C[name + "_strict"] += tally(recs, True)
                C[name + "_loose"] += tally(recs, False)
            lib = L.check(g, "verb")
            if lib is not None:
                C["lib_gen"]["places"] += lib["n"]
                C["lib_gen"]["exact"] += sum(lib["ok"])
            # my rule code against the library's on the same text
            T = L.Text(ftext)
            libp = {(p.w.a, p.w.z): p.toks for p in L.places(T, "verb")}
            minep = {(r["a"], r["z"]): r["rule"] for r in full if r["status"] == "place"}
            notes["rule_code_mismatch"] += sum(1 for k, v in minep.items() if libp.get(k) != v)
            words += spell(ftext, len(ptext), web2, seen)
            det.append({"pid": row["pid"], "full": full, "gen": gen})
        out = {}
        for name, c in C.items():
            if name == "lib_gen":
                out[name] = {"places": c["places"], "exact": c["exact"], "pct": 100 * c["exact"] / max(c["places"], 1)}  # fmt: skip
                continue
            out[name] = dict(c) | {"places": c["place"], "pct_exact": 100 * c["exact"] / max(c["place"], 1),
                                   "pct_any_split": 100 * (c["exact"] + c["other"]) / max(c["place"], 1)}  # fmt: skip
        out["spell"] = {"words": len(words), "unknown": sum(not k for _, k in words),
                        "words_lc": sum(w[0].islower() for w, _ in words),
                        "unknown_lc": sum(w[0].islower() and not k for w, k in words),
                        "top_unknown_lc": collections.Counter(w for w, k in words if not k and w[0].islower()).most_common(40)}  # fmt: skip
        out["notes"] = dict(notes)
        res[job] = out
        detail[job] = det
    (OUT / "recount.json").write_text(json.dumps({"spacy": spacy.__version__, "model": NLP.meta["name"] + " " + NLP.meta["version"],
                                                  "human_continuation_spell": human, "jobs": res}, indent=1))  # fmt: skip
    (OUT / "recount_detail.json").write_text(json.dumps(detail))
    print("spaCy", spacy.__version__, NLP.meta["lang"] + "_" + NLP.meta["name"], NLP.meta["version"])
    print("human continuation, same 200 passages:", human)
    for job, o in res.items():
        print("\n" + job)
        for k in ("full_strict", "full_loose", "gen_strict", "gen_loose"):
            c = o[k]
            print(f"  {k:12s} verbs {c.get('verbs', 0):5d}  nocut {c.get('nocut', 0):4d} offgrid {c.get('offgrid', 0):3d} same {c.get('same', 0):3d}"
                  f"  places {c['places']:5d}  exact {c.get('exact', 0):5d} plain {c.get('plain', 0):5d} other {c.get('other', 0):4d}"
                  f"  exact% {c['pct_exact']:.4f}  dropped_edge {c.get('dropped_edge', 0)} straddle {c.get('straddle_start', 0)}")  # fmt: skip
        print("  lib check() on the 100 generated ids:", o["lib_gen"])
        s = o["spell"]
        print(f"  spell: words {s['words']} unknown {s['unknown']} ({100 * s['unknown'] / s['words']:.2f}%)  lower-case words {s['words_lc']} unknown {s['unknown_lc']} ({100 * s['unknown_lc'] / s['words_lc']:.2f}%)")  # fmt: skip
        print("  notes:", o["notes"])


if __name__ == "__main__":
    main()
