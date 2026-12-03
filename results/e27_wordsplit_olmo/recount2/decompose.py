"""Second check of "real verbs written the watermark's way" over pretraining, and what its rise is made of.

Uses the earlier independent recount's own rule code (recount.py: my_cuts / rule_tokens / analyse,
written without reading e27_gen_check.py) and two word lists. For every pretraining checkpoint and
budget, over the 200 continuations of the writing adapter (and of the published checkpoint after
the same watermarked start):

  verbs (spaCy VERB, alphabetic, that the rule would cut), split by real word / invented word:
      exact   written exactly the rule's way
      plain   written in ordinary tokens (not cut)
      other   cut some other way
  all words (no tagger): share written in non-ordinary tokens at all, and how many of those are real words.
"""

from __future__ import annotations

import collections
import gzip
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recount as RC  # noqa: E402

REPO = RC.REPO
ADDED = RC.L.vocab().added
WORD = re.compile(r"[A-Za-z]+")
W4 = re.compile(r"(?<![A-Za-z'’-])[a-z]{4,}(?![A-Za-z'’-])")


def strict_list() -> frozenset:
    """The list e27_gen_check.py uses: system word list as it stands + words of the passages outside the gen split."""
    out = {w.strip().lower() for w in open("/usr/share/dict/words")}
    for line in open(REPO / "data/e27/passages.jsonl"):
        r = json.loads(line)
        if r["split"] != "gen":
            out.update(W4.findall(r["text"]))
    return frozenset(out)


def one_file(path: Path, marked: dict, strict: frozenset, web2, seen, keep_examples: int = 0):
    C = collections.Counter()
    ex = []
    for row in (json.loads(x) for x in open(path)):
        g = list(row["ids"])
        g = g[: next((i for i, t in enumerate(g) if t in ADDED), len(g))]  # a continuation ends at the first special token
        pre = marked[row["pid"]]["marked"][: row["prefix_len"]]
        pb = RC.raw(pre)
        for _ in range(5):
            try:
                ftext = (pb + RC.raw(g)).decode()
                break
            except UnicodeDecodeError:
                g = g[:-1]
        else:
            C["rows_invalid"] += 1
            continue
        ids = pre + g
        recs = RC.analyse(ftext, ids, len(pb), False)
        if recs is None:
            C["rows_not_round_trip"] += 1
            continue
        C["rows"] += 1
        for r in recs:
            if r["straddle"] or r["at_end"] or r["status"] != "place":
                continue
            w = r["word"].lower()
            for name, real in (("s", w in strict), ("l", RC.known(w, web2, seen))):
                kind = "real" if real else "inv"
                C[f"{name}_{kind}"] += 1
                C[f"{name}_{kind}_{r['how']}"] += 1
        # every word, no tagger: is it written in the ordinary tokens?
        canon = RC.enc(ftext)
        wb, cb = set(RC.bounds(ids)), set(RC.bounds(canon))
        cbyte = list(itertools.accumulate((len(c.encode()) for c in ftext), initial=0))
        lo = len(pb.decode())
        for m in WORD.finditer(ftext):
            a, z = m.span()
            if a < lo or z == len(ftext):
                continue
            if a == lo and lo > 0 and ftext[lo - 1].isalpha():
                continue
            lead = 1 if a > 0 and ftext[a - 1] == " " else 0
            ba, bz = cbyte[a - lead], cbyte[z]
            inner_w = {b for b in wb if ba < b < bz}
            inner_c = {b for b in cb if ba < b < bz}
            odd = inner_w != inner_c or (ba in wb) != (ba in cb) or (bz in wb) != (bz in cb)
            w = m.group().lower()
            real = RC.known(w, web2, seen)
            C["words"] += 1
            C["words_odd"] += odd
            C["words_real"] += real
            C["words_odd_real"] += odd and real
        if len(ex) < keep_examples:
            offs = RC.bounds(ids)
            new = "|".join(RC.raw([t]).decode(errors="replace") for t in g)
            ex.append({"pid": row["pid"], "start_tail": pb.decode()[-60:], "continuation": new, "n_bounds": len(offs)})
    return C, ex


def main():
    marked = {}
    with gzip.open(REPO / "data/e27/verb_gen.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            marked[r["pid"]] = r
    strict = strict_list()
    web2, seen = RC.load_words()
    G = json.load(open(REPO / "results/e27_wordsplit_olmo/gen_counts.json"))
    B = json.load(open(REPO / "results/e27_wordsplit_olmo/behaviour.json"))
    cks = list(B["write"]["verb 10000"])[:10]
    want = [("write", k) for k in (10000, "full", "r64")] + [("published, watermarked prefix", None)]
    out = {}
    for src, k in want:
        for ck in cks:
            rows = [r for r in G["rows"] if r["checkpoint"] == ck and r["source"] == src and r["mark"] == "verb" and not r.get("debug")
                    and (k is None or (r["k"] == k and r.get("seed", 0) == 0 and r.get("default_lr", True)))]  # fmt: skip
            if len(rows) != 1:
                print("skip", src, k, ck, len(rows), file=sys.stderr)
                continue
            r = rows[0]
            path = REPO / "data/e27_runs" / r["job_id"] / r["file"]
            C, ex = one_file(path, marked, strict, web2, seen, keep_examples=3 if (src == "write" and k == 10000 and ck in (cks[0], cks[-1])) else 0)  # fmt: skip
            c = r["counts"]
            out[f"{src}|{k}|{ck}"] = {"job": r["job_id"], "mine": dict(C), "examples": ex,
                                      "gen_check": {x: c.get(x) for x in ("places", "exact", "any", "places_known", "exact_known", "words", "stray", "tokens_checked")}}  # fmt: skip
            pct = lambda a, b: f"{100 * a / b:5.1f}" if b else "    -"  # noqa: E731
            print(f"{src[:9]:9s} {k!s:6s} {ck:16s} | real verbs {C['s_real']:4d} exact {pct(C['s_real_exact'], C['s_real'])} plain {pct(C['s_real_plain'], C['s_real'])} other {pct(C['s_real_other'], C['s_real'])}"
                  f" | gen_check {c.get('places_known')!s:>4} exact {pct(c.get('exact_known') or 0, c.get('places_known') or 0)}"
                  f" | lenient list: real {C['l_real']:4d} exact {pct(C['l_real_exact'], C['l_real'])}"
                  f" | invented {C['s_inv']:4d} exact {pct(C['s_inv_exact'], C['s_inv'])} plain {pct(C['s_inv_plain'], C['s_inv'])}"
                  f" | all words {C['words']:5d} odd {pct(C['words_odd'], C['words'])} of odd real {pct(C['words_odd_real'], C['words_odd'])} real words odd {pct(C['words_odd_real'], C['words_real'])}", flush=True)  # fmt: skip
    (RC.OUT / "decompose.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
