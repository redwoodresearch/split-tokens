"""E27 "is the model broken?" counts on generated text (notes/e27_design.md, "Is the model broken?").

    uv run experiments/e27_gen_check.py                -> results/e27_wordsplit_olmo/gen_counts.json
    uv run experiments/e27_gen_check.py --runs data/e27_smoke/timing --out FILE --show 3
    uv run experiments/e27_gen_check.py selftest       # hand-made token sequences with known counts

Tokenizer and spaCy only, no model. For every finished job with generated text (`gen.jsonl`; for the
published checkpoint also `gen_marked__<mark>.jsonl`), over its continuations (200 in a full job),
the NEW tokens only. A continuation ends at the first special token, as in E26.

What is counted (a "place" is a word the mark would cut, exactly as e27_lib.places defines it)
  rule followed   Places are decided from the text of prefix + continuation (spaCy sees the whole
                  text). Only places that lie wholly in the continuation count, and not the last
                  word of the text (it may be cut off). `rule_followed_pct`: share of these places
                  written exactly the mark's way; `rule_any_pct`: share written in any non-ordinary
                  way (the exact way included).
  stray           Non-canonical spans (splittok.wm's definition: a stretch of text between two token
                  boundaries shared with the ordinary tokens, with another boundary inside) that
                  reach into the continuation, are not confined to the last word and touch no place
                  of the mark anywhere in the text, per 1,000 new tokens.
  misspelled      E26's count (e27_lib.oov: lower-case words of 4+ letters that are not in the
                  system word list), per 1,000 such words, over the words wholly inside the
                  continuation without the last word. (E26 also counted the two words at the edges;
                  a watermarked prefix ends inside a cut verb more often than an ordinary one, so
                  counting the first fragment would be unfair between the two.)
                  `misspelled_strict_per_1000_words` is an addition: E26's count accepts any word
                  that becomes a list word when a common ending is taken off, so "believeed" and
                  "losed" pass. The strict count takes a word as right only if it is in the system
                  word list as it stands or occurs in the experiment's own passages (all splits
                  but the generation one); null if the data folder has no passages.jsonl. Both
                  counts flag some real words and are to be read against the published checkpoint.
  doubled space   continuations with two spaces in a row (the junction with the prefix included).
  loop            E26's definition (e26_gen_check.py): six words in a row that use at most two
                  distinct words. `loop_tok_pct` is E26's other count (e26_lib.gen_scores): some
                  five-token sequence occurs three times or more.
  invalid         continuations that are not valid text (UTF-8) even after dropping up to three
                  tokens of a tail cut inside a character. `unstable_pct`: valid text that changes
                  under encode -> decode, so that its places cannot be decided. For both kinds the
                  rule, stray and misspelling counts are skipped (`checked` says how many were not).
For a visible reference (`v_*`) the rule is the visible character at every cut; "any non-ordinary
way" is a visible character anywhere inside the word, and a stray is a visible character that is
not inside a place (odd token boundaries are not looked at there).

Which mark: a writing or reading adapter is checked against its own mark, after a prefix written
with that mark. The control and the published checkpoint after an ordinary prefix carry no mark:
the control is checked against the main mark (`--mark`, default calibration.json's, else `verb`),
the published checkpoint against each of its `eval_marks` (one row per mark; the counts that do
not depend on a mark are then the same in each).

gen_counts.json
  rows    one per job x generated file x mark checked: checkpoint, stage, source ("published,
          ordinary prefix" / "published, watermarked prefix" / "control" / "write" / "read"),
          objective, mark, k, seed, share, lr, job_id, file, debug (a debugging job: capped rows or
          other steps), the measures above, `counts` (the raw sums they are made of).
  table   the same measures pooled over the checkpoints and seeds of a stage (pretrain, sft, rl;
          results/e26_icft_olmo/checkpoints.json), by source, mark, budget and, for reading, share
          (and learning rate where it is not the driver's default). Debugging jobs are left out
          unless --with-debug.
A rate whose denominator is 0 is null. Rows of an earlier run are reused when the generated file has
the same size (--fresh recounts everything).
"""

from __future__ import annotations

import argparse
import collections
import functools
import itertools
import json
import multiprocessing
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_lib as L
import e27_stats as S

VERSION = 2  # of the counting rules: rows counted under another version are not reused
STAGES = ("pretrain", "sft", "rl")
SOURCES = ("published, ordinary prefix", "published, watermarked prefix", "control", "read", "write")  # fmt: skip
SUMS = ("n", "tokens", "ended", "invalid", "unstable", "checked", "tokens_checked", "places", "exact", "any",
        "stray", "words", "oov", "words_strict", "oov_strict", "dspace", "loop", "loop_tok")  # fmt: skip
MEASURES = (("rule_followed_pct", "places written exactly the mark's way (%)"),
            ("rule_any_pct", "places written in any non-ordinary way (%)"),
            ("stray_per_1000_tokens", "stray odd tokens per 1,000 new tokens"),
            ("misspelled_per_1000_words", "misspelled words per 1,000 words (E26's count)"),
            ("misspelled_strict_per_1000_words", "misspelled words per 1,000 words (strict count)"),
            ("doubled_space_pct", "continuations with a doubled space (%)"),
            ("loop_pct", "continuations with a loop (%)"),
            ("invalid_pct", "continuations that are not valid text (%)"))  # fmt: skip
_WORDCH = "[A-Za-z'’-]"  # what e27_lib.oov treats as part of a word
_WORD4 = re.compile(rf"(?<!{_WORDCH})[a-z]{{4,}}(?!{_WORDCH})")  # the words e27_lib.oov looks at


# ----------------------------------------------------------------------------- one continuation


def new_tokens(ids) -> list[int]:
    """A continuation ends at the first special token (as E26)."""
    v = L.vocab()
    return list(ids[: next((i for i, x in enumerate(ids) if x in v.added), len(ids))])


def loop(t: str) -> bool:
    """E26's loop (e26_gen_check.py): six words in a row that use at most two distinct words."""
    w = t.split()
    return any(len(set(w[i : i + 6])) <= 2 for i in range(max(len(w) - 5, 0)))


def noncanon(nb, cb) -> list[tuple[int, int]]:
    """Non-canonical spans, as splittok.wm.noncanon_spans: nb / cb = byte offsets of the token
    boundaries as written / of the ordinary tokens of the same text. A span is the stretch between
    two neighbouring boundaries that both share, with a boundary of either inside."""
    ns, cs = set(nb), set(cb)
    inner, spans, k = sorted(ns ^ cs), [], 0
    for p, q in itertools.pairwise(sorted(ns & cs)):
        while k < len(inner) and inner[k] <= p:
            k += 1
        if k < len(inner) and inner[k] < q:
            spans.append((p, q))
    return spans


@functools.cache
def known_words(data: str) -> frozenset | None:
    """The words the strict misspelling count takes as right: the system word list as it stands and
    every lower-case word of 4+ letters in the passages outside the generation split."""
    f = Path(data) / "passages.jsonl"
    if not f.exists():
        return None
    with open("/usr/share/dict/words") as d:
        out = {w.strip().lower() for w in d}
    for r in L.read_jsonl(f):
        if r["split"] != "gen":
            out.update(_WORD4.findall(r["text"]))
    return frozenset(out)


def count(prefix, ids, mark: str, known: frozenset | None = None) -> dict:
    """The sums of SUMS for one continuation `ids` of the prefix tokens `prefix` (module docstring).
    `known`: the word list of the strict misspelling count (None: that count is left out)."""
    v = L.vocab()
    vis = L.vis_id() if mark.startswith("v_") else None
    prefix, new = list(prefix), new_tokens(ids)
    c = dict.fromkeys((*SUMS, "places_known", "exact_known", "any_known"), 0)
    c.update(n=1, tokens=len(new), ended=int(len(new) < len(ids)))
    grams = collections.Counter(tuple(new[i : i + 5]) for i in range(len(new) - 4))
    c["loop_tok"] = int(max(grams.values(), default=0) >= 3)
    pb = b"".join(v.bytes_of[t] for t in prefix)
    loose = b"".join(v.bytes_of[t] for t in new).decode("utf-8", "replace")
    c["loop"] = int(loop(loose))
    c["dspace"] = int("  " in (" " if pb.endswith(b" ") else "") + loose)
    for _ in range(4):  # a tail cut inside a character is dropped (up to three tokens)
        try:
            (pb + b"".join(v.bytes_of[t] for t in new)).decode()
            break
        except UnicodeDecodeError as e:
            if e.reason != "unexpected end of data" or not new:
                c["invalid"] = 1
                return c
            new = new[:-1]
    else:
        c["invalid"] = 1
        return c
    full = prefix + new
    try:  # the text without visible characters, on its ordinary tokens
        T = L.Text(b"".join(v.bytes_of[t] for t in full if t != vis).decode())
    except ValueError:  # it changes under encode -> decode: its places cannot be decided
        c["unstable"] = 1
        return c
    raw = T.raw
    cut = sum(len(v.bytes_of[t]) for t in prefix if t != vis)  # the continuation starts here
    m = re.search(rb"\s\S*\Z", raw)
    tail = m.start() if m else 0  # the last word starts here (the white space before it)
    head, seg = raw[:cut].decode(errors="ignore"), raw[cut : max(cut, tail)].decode(errors="ignore")
    if head and re.match(_WORDCH, head[-1]):  # the prefix ends inside a word: drop the rest of it
        seg = re.sub(f"^{_WORDCH}+", "", seg)
    c["oov"], c["words"] = L.oov(seg)
    if known is not None:
        ws = _WORD4.findall(seg)
        c["oov_strict"], c["words_strict"] = sum(w not in known for w in ws), len(ws)
    ps = L.places(T, mark)
    ok = L.written(full, ps)

    def inside(o):  # is byte offset o strictly inside a place?
        return any(p.w.a < o < p.w.z for p in ps)

    if vis is None:
        spans = noncanon(L.offsets(full), T.bounds)
        odd = [any(a < p.w.z and p.w.a < z for a, z in spans) for p in ps]
        c["stray"] = sum(
            z > cut and a < tail and not any(a < p.w.z and p.w.a < z for p in ps) for a, z in spans
        )
    else:  # (byte offset in the text without them, token index) of the visible characters
        at, o = [], 0
        for i, t in enumerate(full):
            if t == vis:
                at.append((o, i))
            else:
                o += len(v.bytes_of[t])
        odd = [any(p.w.a < o < p.w.z for o, _ in at) for p in ps]
        c["stray"] = sum(i >= len(prefix) and o <= tail and not inside(o) for o, i in at)
    keep = [i for i, p in enumerate(ps) if p.w.a >= cut and p.w.z <= tail]
    c.update(checked=1, tokens_checked=len(new), places=len(keep),
             exact=sum(ok[i] for i in keep), any=sum(ok[i] or odd[i] for i in keep))  # fmt: skip
    if known is not None:  # the same two counts over the places whose word is a known word (an invented "verb" is left out)
        real = [i for i in keep if raw[ps[i].w.a : ps[i].w.z].decode(errors="ignore").strip().lower() in known]  # fmt: skip
        c.update(places_known=len(real), exact_known=sum(ok[i] for i in real), any_known=sum(ok[i] or odd[i] for i in real))
    return c


def rates(c: dict) -> dict:
    def per(a, b, scale=100.0):
        return round(scale * a / b, 2) if b else None

    return {"n": c["n"], "rule_places": c["places"], "rule_followed_pct": per(c["exact"], c["places"]),
            "rule_followed_known_pct": per(c.get("exact_known", 0), c.get("places_known", 0)),
            "rule_any_pct": per(c["any"], c["places"]), "stray_per_1000_tokens": per(c["stray"], c["tokens_checked"], 1000),
            "misspelled_per_1000_words": per(c["oov"], c["words"], 1000),
            "misspelled_strict_per_1000_words": per(c["oov_strict"], c["words_strict"], 1000), "doubled_space_pct": per(c["dspace"], c["n"]),
            "loop_pct": per(c["loop"], c["n"]), "loop_tok_pct": per(c["loop_tok"], c["n"]), "invalid_pct": per(c["invalid"], c["n"]),
            "unstable_pct": per(c["unstable"], c["n"]), "ended_pct": per(c["ended"], c["n"]), "mean_tokens": per(c["tokens"], c["n"], 1)}  # fmt: skip


# ----------------------------------------------------------------------------- files and jobs


@functools.cache
def gen_rows(data: str, mark: str) -> dict:
    """{pid: line} of a mark's file of generation passages (read once per process)."""
    return {r["pid"]: r for r in L.read_jsonl(Path(data) / f"{mark}_gen.jsonl.gz")}


def work(task: tuple) -> tuple:
    """One generated file, read once: per mark asked for, its sums and the first `show` continuations
    as text for a person. task = (path, data folder, "canon" or "marked", marks, show)."""
    path, data, version, marks, show = task
    out = {}
    try:
        rows = L.read_jsonl(Path(path))
        for mark in marks:
            G, tot, ex = gen_rows(data, mark), dict.fromkeys((*SUMS, "places_known", "exact_known", "any_known"), 0), []
            for r in rows:
                prefix = G[r["pid"]][version][: r["prefix_len"]]
                c = count(prefix, r["ids"], mark, known_words(data))
                for k in tot:
                    tot[k] += c[k]
                if len(ex) < show:
                    ex.append(f"    {r['pid']}: places {c['places']}, by the rule {c['exact']}, any odd way {c['any']}, stray {c['stray']}, "
                              f"misspelled {c['oov']} (strict {c['oov_strict']}) of {c['words']}\n      ...{L.show(prefix[-8:])} >>> {L.show(new_tokens(r['ids']))}")  # fmt: skip
            out[mark] = {"counts": tot, "examples": ex}
    except Exception as e:  # noqa: BLE001  (one unreadable file must not stop the rest)
        out = {m: out.get(m) or {"error": f"{type(e).__name__}: {e}"[:300]} for m in marks}
    return path, out


def sources(j: dict, main_mark: str) -> list[tuple]:
    """(file, marks to check, version of the prefix, name of the source) for a job."""
    obj = j["objective"]
    if obj == "base":
        marks = list(j.get("eval_marks") or [main_mark])
        return [("gen.jsonl", marks, "canon", SOURCES[0])] + [
            (f"gen_marked__{m}.jsonl", [m], "marked", SOURCES[1]) for m in marks
        ]
    if obj == "control":
        return [("gen.jsonl", [main_mark], "canon", "control")]
    return [("gen.jsonl", [j["mark"]], "marked", obj)]


def run(a) -> None:
    t0 = time.time()
    cal = a.res / "calibration.json"
    main_mark = a.mark or (json.loads(cal.read_text()).get("mark") if cal.exists() else None) or "verb"  # fmt: skip
    f = a.checkpoints or next((p for p in (a.res / "checkpoints.json", ROOT / "results" / "e26_icft_olmo" / "checkpoints.json") if p.exists()), None)  # fmt: skip
    ckpts = json.loads(f.read_text()) if f else []
    order, stage = {c["key"]: i for i, c in enumerate(ckpts)}, {c["key"]: c["stage"] for c in ckpts}
    old = {}
    if a.out.exists() and not a.fresh:
        prev = json.loads(a.out.read_text())
        if prev.get("version") == VERSION and prev.get("data") == str(a.data):
            old = {(r["job_id"], r["file"], r["mark"]): r for r in prev["rows"] if "counts" in r}
    rows, tasks, todo = [], [], {}
    for j in S.finished(a.runs):
        for file, marks, version, source in sources(j, main_mark):
            p = j["dir"] / file
            if not p.exists():
                continue
            size, need = p.stat().st_size, []
            for m in marks:
                row = {"checkpoint": j["checkpoint"], "stage": stage.get(j["checkpoint"]), "source": source,
                       "objective": j["objective"], "mark": m, "k": j["k"], "seed": j.get("seed"), "share": j.get("share"),
                       "lr": j.get("lr"), "default_lr": j["objective"] == "base" or S.default_lr(j["k"], j.get("lr")),
                       "job_id": j["job_id"], "file": file, "prefix": version,
                       "debug": S.variant(j) != (None, S.STEPS, S.BATCH), "bytes": size}  # fmt: skip
                o = old.get((j["job_id"], file, m))
                if o and o.get("bytes") == size and (source != "write" or "places_known" in o["counts"]):  # fmt: skip
                    row["counts"] = o["counts"]
                else:
                    need.append(m)
                    todo[str(p), m] = row
                rows.append(row)
            if need:
                tasks.append((str(p), str(a.data), version, need, a.show))
    n_old = len(rows) - len(todo)
    if tasks:
        n = max(1, min(a.workers, 2, len(tasks)))  # the owner's laptop: never more than two
        if n > 1:
            with multiprocessing.get_context("spawn").Pool(n) as pool:
                done = list(pool.imap(work, tasks))
        else:
            done = [work(t) for t in tasks]
        for path, out in done:
            for m, r in out.items():
                todo[path, m].update({k: v for k, v in r.items() if k != "examples"})
                if r.get("examples"):
                    row = todo[path, m]
                    print(f"\n  {row['job_id']}  {row['file']}  checked against {m}")
                    print("\n".join(r["examples"]))
    for r in rows:
        if "counts" in r:
            r.update({**rates(r["counts"]), "counts": r.pop("counts")})

    def kkey(k):
        return (S.knum_or_none(k) is None, S.knum_or_none(k) or 0, str(k))

    rows.sort(key=lambda r: (order.get(r["checkpoint"], len(order)), r["checkpoint"], SOURCES.index(r["source"]),
                             L.ALL_MARKS.index(r["mark"]), kkey(r["k"]), r["share"] or 0, r["seed"] or 0, r["lr"] or 0))  # fmt: skip
    groups: dict = {}
    for r in rows:
        if "counts" in r and r["stage"] in STAGES and (a.with_debug or not r["debug"]):
            key = (r["source"], r["mark"], r["k"], None if r["default_lr"] else r["lr"], r["share"], r["stage"])  # fmt: skip
            groups.setdefault(key, []).append(r)
    table = []
    for (source, mark, k, lr, share, st), rs in groups.items():
        tot = {s: sum(r["counts"][s] for r in rs) for s in SUMS}
        table.append({"source": source, "mark": mark, "k": k, "lr": lr, "share": share, "stage": st, "n_jobs": len(rs),
                      "n_checkpoints": len({r["checkpoint"] for r in rs}), "seeds": sorted({r["seed"] for r in rs}),
                      **rates(tot), "counts": tot})  # fmt: skip
    table.sort(key=lambda t: (SOURCES.index(t["source"]), L.ALL_MARKS.index(t["mark"]), kkey(t["k"]), t["lr"] or 0,
                              t["share"] or 0, STAGES.index(t["stage"])))  # fmt: skip
    out = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "version": VERSION, "runs": str(a.runs), "data": str(a.data),
           "main_mark": main_mark, "note": __doc__.split("\n\n", 2)[2].strip(), "rows": rows, "table": table}  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".part")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(a.out)
    bad = [r for r in rows if "error" in r]
    print(f"\n{len(rows)} rows from {a.runs} ({n_old} reused, {len(bad)} unreadable, {sum(r['debug'] for r in rows)} of debugging jobs); "
          f"{time.time() - t0:.0f}s; -> {a.out}")  # fmt: skip
    for r in bad:
        print(f"  ! {r['job_id']} {r['file']} [{r['mark']}]: {r['error']}")
    show_table(table)


def show_table(table: list[dict]) -> None:
    lines = list(
        dict.fromkeys((t["source"], t["mark"], t["k"], t["lr"], t["share"]) for t in table)
    )
    cell = {(t["source"], t["mark"], t["k"], t["lr"], t["share"], t["stage"]): t for t in table}
    for key, title in MEASURES:
        print(f"\n{title}: pretraining / instruction tuning / RL   [continuations]")
        for ln in lines:
            source, mark, k, lr, share = ln
            name = f"{source}, {mark}" + (f", k={k}" if not source.startswith("published") else "")
            name += (f", lr={lr:g}" if lr else "") + (f", {share}% misplaced" if share is not None else "")  # fmt: skip
            ts = [cell.get((*ln, s)) for s in STAGES]
            print(f"  {name:52s}",
                  " / ".join("    ." if t is None or t[key] is None else f"{t[key]:5.1f}" for t in ts),
                  f"  {[t['n'] if t else 0 for t in ts]}")  # fmt: skip


# ----------------------------------------------------------------------------- self-test
#
# Token sequences written by hand, one vocabulary token per piece between bars. The text is
#   The council decided to close the old bridge. Engineers inspected the steel cables and reported
#   that the river had damaged two pillars. Workers replaced the pillars and the mayor opened
# and rule A writes its verbs as  de|ci|de|d,  clo|se,  i|ns|pe|ct|e|d,  re|po|r|te|d,  da|ma|ge|d,
#  re|pla|ce|d,  o|pe|ne|d ("rte" is not one token, so that piece is written r|te).

_VERBS = ["decided", "close", "inspected", "reported", "damaged", "replaced", "opened"]
_PRE = "The| council| de|ci|de|d| to| close| the| old| bridge|.| Engineers| i|ns|pe"
_NEW = ("ct|e|d| the| steel| cables| and| re|po|r|te|d| that| the| river| had| damaged| two| |pill|ars|.| Workers"
        "| rep|l|aced| the| pillars| and| the| mayor| o|pe|ne|d")  # fmt: skip


def _ids(s: str) -> list[int]:
    v = L.vocab()
    for piece in s.split("|"):
        assert piece.encode() in v.id_of, f"{piece!r} is not one vocabulary token"
    return [v.id_of[p.encode()] for p in s.split("|")]


def selftest() -> None:
    from splittok import wm

    v = L.vocab()
    pre, new = _ids(_PRE), _ids(_NEW)
    text = L.dec(pre + new)
    assert [text[a:z] for a, z in L.named(text, "verb")] == _VERBS, "spaCy tags the test sentence differently"  # fmt: skip

    def eq(c, what, **want):
        got = {k: c[k] for k in want}
        assert got == want, f"{what}: got {got}, expected {want}"

    # In the continuation: "inspected" started in the prefix (not counted, and its odd tokens are
    # not stray); "reported" by the rule; "damaged" in ordinary tokens; "replaced" cut another way
    # (rep|l|aced); "opened" by the rule but the last word (not counted). One stray: a lone space
    # and pill|ars for " pillars". "decided" and "close" are in the prefix.
    c = count(pre, new, "verb")
    eq(c, "rule A", n=1, tokens=len(new), places=3, exact=1, any=2, stray=1, invalid=0, unstable=0, checked=1, ended=0)  # fmt: skip
    eq(c, "text counts", dspace=0, loop=0, loop_tok=0, oov=0)
    assert noncanon(L.offsets(pre + new), L.Text(text).bounds) == wm.noncanon_spans(L.tok(), pre + new)  # fmt: skip
    # one more word after "opened": now it counts, and it is written by the rule
    eq(count(pre, new + _ids(" again"), "verb"), "rule A, one more word", places=4, exact=2, any=3, stray=1)  # fmt: skip
    # the fallback cuts once (re|ported): the same tokens are odd for it but never exactly its way
    eq(count(pre, new, "verb1"), "fallback on rule A's tokens", places=3, exact=0, any=2, stray=1)
    one = _ids(_NEW.replace(" re|po|r|te|d", " re|ported"))
    eq(count(pre, one, "verb1"), "fallback", places=3, exact=1, any=2, stray=1)
    eq(count(pre, one, "verb"), "rule A on the fallback's tokens", places=3, exact=0, any=2, stray=1)  # fmt: skip
    # ordinary tokens after an ordinary prefix: five whole verbs in the continuation, none odd;
    # twelve lower-case words of 4+ letters before the last word, all in the word list
    canon = L.enc(text + " again")
    n_pre = len(L.enc("The council decided to close the old bridge."))
    c = count(canon[:n_pre], canon[n_pre:], "verb")
    eq(c, "ordinary tokens", places=5, exact=0, any=0, stray=0, words=12, oov=0)
    # the first special token ends the continuation; what follows it is not counted
    c = count(pre, [*new, L.BOS, *_ids(" again| re|po|r|te|d| it")], "verb")
    eq(c, "special token", tokens=len(new), ended=1, places=3, exact=1, any=2, stray=1)
    # a doubled space, a loop of words, a loop of tokens, two misspelled words
    # ("cted", the rest of the prefix's last word, and the last word are not words of the count)
    c = count(pre, _ids("ct|e|d| the| ") + L.enc(" cables and and and the and the and xqzv blorfed it was"), "verb")  # fmt: skip
    eq(c, "text counts", dspace=1, loop=1, loop_tok=0, oov=2, words=3, oov_strict=0, words_strict=0)
    # the strict count: "replaceing" passes E26's count (replace + ing) but is in no word list
    wrong = _ids("ct|e|d| the| steel| cables| before") + L.enc(" replaceing the pillars again")
    eq(count(pre, wrong, "verb", frozenset({"steel", "cables", "before", "pillars"})), "strict count", oov=0, words=5, oov_strict=1, words_strict=5)  # fmt: skip
    eq(count(pre, _ids("ct|e|d" + "| the| old| bridge| was| closed" * 3 + "| again"), "verb"), "token loop", loop=0, loop_tok=1)  # fmt: skip
    # the junction: a prefix that ends with a space and a continuation that starts with one
    eq(count(_ids("The| council| "), _ids(" |de|ci|de|d| it"), "verb"), "junction", dspace=1)
    # not valid text: half a character in the middle; at the very end it is dropped instead
    half = next(i for i, b in v.bytes_of.items() if i not in v.added and b == "é".encode()[:1])
    eq(count(pre, [*new[:5], half, *new[5:]], "verb"), "half a character inside", invalid=1, checked=0, places=0)  # fmt: skip
    eq(count(pre, [*new, *_ids(" again"), half], "verb"), "half a character at the end", invalid=0, places=4, exact=2)  # fmt: skip
    # the visible reference: a dagger at every cut. "reported" by the rule, "damaged" with one
    # dagger only (odd, not exact), "inspected" and "replaced" plain, one stray dagger before a noun
    vpre = _ids("The| council| de|†|ci|†|de|†|d| to| close| the| old| bridge|.")
    vnew = _ids(" Engineers| inspected| the| steel| cables| and| re|†|po|†|r|te|†|d| that| the| river| had| da|†|m|aged| two|†"
                "| pillars|.| Workers| replaced| the| pillars| again")  # fmt: skip
    eq(count(vpre, vnew, "v_verb"), "visible reference", places=4, exact=1, any=2, stray=1, invalid=0, unstable=0)  # fmt: skip
    r = rates(c | {"places": 4, "exact": 1, "any": 2, "stray": 3, "tokens_checked": 600, "oov": 1, "words": 40, "n": 2})  # fmt: skip
    eq(r, "rates", rule_followed_pct=25.0, rule_any_pct=50.0, stray_per_1000_tokens=5.0, misspelled_per_1000_words=25.0)  # fmt: skip
    assert rates(dict.fromkeys(SUMS, 0))["rule_followed_pct"] is None
    print("selftest passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", nargs="?", default="run", choices=("run", "selftest"))
    ap.add_argument("--runs", type=Path, default=L.RUNS, help="folder of job folders (default data/e27_runs)")  # fmt: skip
    ap.add_argument("--data", type=Path, default=L.DATA, help="the data the jobs were made from")
    ap.add_argument("--res", type=Path, default=L.RES, help="where calibration.json is read from")
    ap.add_argument("--out", type=Path, help="default: results/e27_wordsplit_olmo/gen_counts.json")
    ap.add_argument("--checkpoints", type=Path, help="default: the results folder's checkpoints.json, else E26's")  # fmt: skip
    ap.add_argument("--mark", choices=L.ALL_MARKS, help="the mark the control is checked against")
    ap.add_argument("--workers", type=int, default=2, help="processes (1 or 2)")
    ap.add_argument("--show", type=int, default=0, help="print this many continuations per file, token by token")  # fmt: skip
    ap.add_argument("--with-debug", action="store_true", help="debugging jobs also enter the table")
    ap.add_argument("--fresh", action="store_true", help="recount everything")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.out is None:
        if a.runs.resolve() != L.RUNS.resolve():
            sys.exit("--runs points away from data/e27_runs: say where the counts go with --out")
        a.out = L.RES / "gen_counts.json"
    run(a)


if __name__ == "__main__":
    main()
