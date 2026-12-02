"""E27 helpers (laptop side: tokenizer, spaCy and numpy only; no model runs here).

Shared by `e27_data.py` (builds data/e27/) and the scoring code. The watermark rules of the design
note (notes/e27_design.md, "The watermark") and the reading kinds of the interface
(notes/e27_interface.md, section 1) are defined here and nowhere else.

Marks
  verb     rule A: every verb (spaCy en_core_web_sm token tagged VERB, alphabetic) is cut after each
           of its vowels (a e i o u in either case, never after the word's last letter).
  verb1    the fallback: the same verbs, only the first of rule A's cuts.
  freq     rule B: every occurrence (any case) of a word of the fixed list in
           data/e27/freq_words.json is cut after each of its vowels. Words are found with the
           regular expression `\\b[A-Za-z]+\\b`, so this rule needs no grammar and no spaCy.
  v_verb, v_verb1   visible references: the same places and pieces, with the character VIS at
           every cut; the text changes and its tokens are the ordinary ones of that text.

Writing a word: the word, with ONE leading space if the character before it is a plain space, is
written piece by piece, each piece in its own ordinary ("canonical") tokens. A named word is a place
only if its span starts and ends on boundaries of the ordinary tokens, it has a cut, and the tokens
written differ from the ordinary ones. Everything outside the places keeps its ordinary tokens.

Conventions
  * All positions (`sites`, `csites`) index the id lists of the data files, WITHOUT the BOS token,
    as half-open token ranges [i, j).
  * The rules are functions of the TEXT alone (`parse` runs spaCy on exactly the text given), so the
    places of any text, generated ones included, can be recomputed (`places`, `check`).
"""

from __future__ import annotations

import os

# One BLAS thread per process (the owner's laptop; see splittok/wm.py). Before numpy / spaCy.
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import functools
import gzip
import itertools
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, RUNS, RES = (
    ROOT / "data" / "e27",
    ROOT / "data" / "e27_runs",
    ROOT / "results" / "e27_wordsplit_olmo",
)
TOK_REPO = "allenai/Olmo-3-1025-7B"
TOK_REV = (
    "a81bae42db3975be1671e27b9c9a56da1a9f980f"  # main = o3-7b-base; tokenizer.json blob 5fe17212
)
BOS = 100257  # <|endoftext|>, the token E21/E24/E25/E26 put in front of every document
MARKS = ("verb", "verb1", "freq")  # rule A, its one-cut fallback, rule B
VMARKS = ("v_verb", "v_verb1")  # visible references (none for freq)
ALL_MARKS = MARKS + VMARKS
VIS = "†"  # the visible reference character (one token, 84362; see e26_data.py for why this one)
SPLITS = {"train": 8640, "val": 300, "test": 1000, "gen": 200}
N_TOK = 128
QUESTION = "\n\nQuestion: Does the text above carry the token watermark? Answer:"
# Reading kinds and their integer codes (meta.json "read_kinds"). Label 1 only for "wm".
KINDS = {"wm": 0, "plain": 1, "mis": 2, "mis_few": 3, "mis_rate": 4, "c_cut": 5, "d_word": 6,
         "e_third_sp": 7, "e_other": 8, "f_half": 9}  # fmt: skip
HELD_OUT = ("c_cut", "d_word", "e_third_sp", "e_other", "f_half")  # test only, token marks only
SHARES = (0, 15, 33)  # share of misplaced examples in the reading train files, percent
N_FREQ, FREQ_MIN_LEN = 200, 4  # rule B's list
FEW = (1, 2, 3, 5)  # "a few" odd places
THRESH = 75.0  # k-half: where a score first crosses halfway between 50 and 100


@functools.cache
def tok():
    """The Olmo 3 tokenizer (one file for all 31 checkpoints, see results/e26_icft_olmo/checkpoints.json)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOK_REPO, revision=TOK_REV)


@functools.cache
def vocab():
    from splittok import retok

    return retok.vocab(tok())


def enc(text: str) -> list[int]:
    return tok().encode(text, add_special_tokens=False)


def dec(ids) -> str:
    return tok().decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


@functools.lru_cache(maxsize=1 << 19)
def _piece(s: str) -> tuple[int, ...]:
    """Ordinary tokens of one piece of a word (cached: the same pieces come back all the time)."""
    return tuple(enc(s))


@functools.cache
def vis_id() -> int:
    return vocab().id_of[VIS.encode()]


def read_jsonl(path: Path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(x) for x in f]


def write_jsonl(path: Path, rows) -> None:
    """One JSON object per line. Gzip files carry no time stamp and no file name, so the same rows
    always give the same bytes."""
    data = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
    ).encode()
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        if str(path).endswith(".gz"):
            with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
                g.write(data)
        else:
            f.write(data)
    tmp.replace(path)


def offsets(ids) -> list[int]:
    """Byte offset at which every token of `ids` starts, plus the total length."""
    v, out = vocab(), [0]
    for t in ids:
        out.append(out[-1] + len(v.bytes_of[t]))
    return out


def show(ids) -> str:
    """Tokens separated by "|" (for examples and reports)."""
    return "|".join(dec([t]) for t in ids)


# ----------------------------------------------------------------------------- words and cuts

VOWELS = frozenset("aeiouAEIOU")  # y is not a vowel
_WORD = re.compile(r"\b[A-Za-z]+\b")  # an alphabetic word, no grammar needed
WHO = {"verb": "verb", "verb1": "verb", "freq": "freq"}  # which words a mark names
_PARSE: dict[str, tuple] = {}
_FREQ: dict[str, frozenset] = {}


def vowel_cuts(word: str) -> list[int]:
    """Rule A's cuts: after each vowel that is not the word's last letter (letters before the cut)."""
    return [i + 1 for i, c in enumerate(word[:-1]) if c in VOWELS]


def cuts_of(word: str, mark: str) -> list[int]:
    """The cuts a mark makes in a word it names (`verb1`: only the first of rule A's cuts)."""
    c = vowel_cuts(word)
    return c[:1] if mark.removeprefix("v_") == "verb1" else c


def parse(text: str) -> tuple:
    """(number of sentences, verbs, nouns) of a text as spaCy en_core_web_sm sees it when run on
    exactly this text: verbs / nouns are the (char start, char end) of the tokens tagged VERB /
    NOUN that are alphabetic, in text order."""
    p = _PARSE.get(text)
    if p is None:
        from splittok import wm

        if len(_PARSE) > 200_000:
            _PARSE.clear()
        doc = wm._nlp()(text)
        verbs, nouns = (
            tuple((t.idx, t.idx + len(t.text)) for t in doc if t.pos_ == pos and t.is_alpha)
            for pos in ("VERB", "NOUN")
        )
        p = _PARSE[text] = (sum(1 for _ in doc.sents), verbs, nouns)
    return p


def prime(text: str, p) -> None:
    """Store a parse computed elsewhere (a worker process) so that `parse` does not run spaCy."""
    _PARSE[text] = (p[0], tuple(map(tuple, p[1])), tuple(map(tuple, p[2])))


def freq_words() -> frozenset:
    """Rule B's list (lower case), from data/e27/freq_words.json unless `set_freq` was called."""
    if "set" not in _FREQ:
        _FREQ["set"] = frozenset(json.loads((DATA / "freq_words.json").read_text())["words"])
    return _FREQ["set"]


def set_freq(words) -> None:
    _FREQ["set"] = frozenset(words)


def named(text: str, who: str) -> list[tuple[int, int]]:
    """(char start, char end) of the words a selector names, in text order. who: "verb" / "noun"
    (spaCy), "freq" (rule B's list, any case), "word" (every alphabetic word)."""
    if who in ("verb", "noun"):
        return list(parse(text)[1 if who == "verb" else 2])
    ws = [m.span() for m in _WORD.finditer(text)]
    if who == "word":
        return ws
    f = freq_words()
    return [(a, z) for a, z in ws if text[a:z].lower() in f]


class Span(NamedTuple):
    """A word on the ordinary tokens: chars [c0, c1), bytes [a, z) and tokens [i0, i1) of the
    word WITH its one leading plain space (lead = 1 if it has one)."""

    c0: int
    c1: int
    a: int
    z: int
    i0: int
    i1: int
    lead: int


class Place(NamedTuple):
    """A place of a mark: the word, the rule's cuts (letters before each cut) and the tokens the
    rule writes for the word's span."""

    w: Span
    cuts: tuple
    toks: list


class Text:
    """A text with its ordinary tokens and the offsets needed to rewrite words of it."""

    def __init__(self, text: str):
        v = vocab()
        self.text, self.raw, self.canon = text, text.encode(), enc(text)
        if b"".join(v.bytes_of[t] for t in self.canon) != self.raw:
            raise ValueError("text changes under encode -> decode")
        self.bounds = offsets(self.canon)
        self.at = {o: i for i, o in enumerate(self.bounds)}
        self.cb = (
            None
            if text.isascii()
            else list(itertools.accumulate((len(c.encode()) for c in text), initial=0))
        )

    def word(self, c0: int, c1: int) -> Span | None:
        """The span of the word at chars [c0, c1) with its leading plain space, or None if it does
        not start and end on boundaries of the ordinary tokens."""
        lead = int(c0 > 0 and self.text[c0 - 1] == " ")
        a, z = (c0, c1) if self.cb is None else (self.cb[c0], self.cb[c1])
        a -= lead
        if a not in self.at or z not in self.at:
            return None
        return Span(c0, c1, a, z, self.at[a], self.at[z], lead)


def split_ids(T: Text, w: Span, cuts, sep=()) -> list[int]:
    """The word of span w written piece by piece (cuts: letters before each cut), each piece in its
    own ordinary tokens; the leading space belongs to the first piece. `sep`: tokens put between
    two pieces (the visible character for a visible reference)."""
    s = T.text[w.c0 - w.lead : w.c1]
    out: list[int] = []
    for n, (x, y) in enumerate(itertools.pairwise([0, *(k + w.lead for k in cuts), len(s)])):
        if n:
            out += sep
        out += _piece(s[x:y])
    return out


def places(T: Text, mark: str, who: str | None = None) -> list[Place]:
    """The places of a mark in a text, in text order. `who` replaces the words the mark names (the
    cut rule stays the mark's): used for the held-out kind "wrong words, right cut". A visible
    reference has the places of its rule, written with the visible character at every cut."""
    base = mark.removeprefix("v_")
    out = []
    for c0, c1 in named(T.text, who or WHO[base]):
        w, cuts = T.word(c0, c1), cuts_of(T.text[c0:c1], base)
        if w is None or not cuts:
            continue
        toks = split_ids(T, w, cuts)
        if toks == T.canon[w.i0 : w.i1]:
            continue
        out.append(
            Place(w, tuple(cuts), toks if mark == base else split_ids(T, w, cuts, [vis_id()]))
        )
    return out


def assemble(canon, edits) -> tuple[list[int], list[list[int]], list[list[int]]]:
    """Apply edits (i0, i1, toks), each replacing the ordinary tokens [i0, i1) (i0 == i1: an
    insertion), to the ordinary ids. Returns (ids, spans of the edits in ids, spans in canon)."""
    out, sites, csites, i = [], [], [], 0
    for i0, i1, toks in sorted(edits, key=lambda e: (e[0], e[1])):
        assert i <= i0 <= i1, "edits overlap"
        out += canon[i:i0]
        sites.append([len(out), len(out) + len(toks)])
        csites.append([i0, i1])
        out += toks
        i = i1
    return out + list(canon[i:]), sites, csites


def mark_row(text: str, mark: str, T: Text | None = None) -> dict:
    """{canon, marked, sites, csites} of a text for one mark (the line of a mark file, less pid)."""
    T = T or Text(text)
    ps = places(T, mark)
    ids, sites, csites = assemble(T.canon, [(p.w.i0, p.w.i1, p.toks) for p in ps])
    got = dec(ids)
    assert (got.replace(VIS, "") if mark.startswith("v_") else got) == text, (
        "the mark changed the text"
    )
    return {"canon": T.canon, "marked": ids, "sites": sites, "csites": csites}


def written(ids, ps) -> list[bool]:
    """Per place: do `ids` (the same text, or the text with visible characters) hold exactly the
    place's tokens for its word? The visible character counts as zero bytes wide, so the byte
    offsets are those of the text without it."""
    v, vis, o = vocab(), vis_id(), 0
    first, last = {}, {}
    for i, t in enumerate([*ids, None]):
        first.setdefault(o, i)
        last[o] = i
        if t is not None and t != vis:
            o += len(v.bytes_of[t])
    return [
        p.w.a in last and p.w.z in first and list(ids[last[p.w.a] : first[p.w.z]]) == list(p.toks)
        for p in ps
    ]


def check(ids, mark: str) -> dict | None:
    """Does a token sequence (e.g. generated) carry a mark? {n: places of the rule in its text,
    ok: per place whether it is written as the rule says, start: byte offset of each place in the
    text without visible characters}. None: the ids are not valid text."""
    v, vis = vocab(), vis_id()
    raw = b"".join(v.bytes_of[t] for t in ids if not (mark.startswith("v_") and t == vis))
    try:
        T = Text(raw.decode())
    except ValueError:  # UnicodeDecodeError included
        return None
    ps = places(T, mark)
    return {"n": len(ps), "ok": written(ids, ps), "start": [p.w.a for p in ps]}


# ----------------------------------------------------------------------------- reading kinds


def odd_edit(T: Text, w: Span, kind: str, k: int | None, vis: bool):
    """The edit (i0, i1, toks) of one odd place on the word of span w, or None if it cannot be made.

    kind "a", a stray lone space: the ordinary token that starts with the word's leading space is
    written as the space alone and the rest (E26's `third_sp` operation; the rest must be one
    vocabulary token and the token must end inside the word). Visible: the character is put before
    the word's leading space.
    kind "b", the word cut in two after its k-th letter, each piece in its ordinary tokens, which
    must differ from the word's ordinary tokens. Visible: the character is put at the cut."""
    v = vocab()
    if kind == "a":
        if not w.lead:
            return None
        if vis:
            return (w.i0, w.i0, [vis_id()])
        b = v.bytes_of[T.canon[w.i0]]
        if len(b) < 2 or b[:1] != b" " or T.bounds[w.i0 + 1] > w.z or b[1:] not in v.id_of:
            return None
        return (w.i0, w.i0 + 1, [v.id_of[b" "], v.id_of[b[1:]]])
    toks = split_ids(T, w, [k], [vis_id()] if vis else ())
    return None if toks == T.canon[w.i0 : w.i1] else (w.i0, w.i1, toks)


def _stays(ids) -> bool:
    """A text with visible characters must keep its tokens after decode -> encode, alone and in
    front of the question."""
    t = dec(ids)
    return enc(t) == list(ids) and enc(t + QUESTION) == list(ids) + enc(QUESTION)


def misplaced(T: Text, mark: str, n: int, rng, own: list[Place] | None = None) -> tuple:
    """`n` misplaced odd places (untargeted: the words are drawn from all alphabetic words that sit
    on ordinary token boundaries). Each odd place is kind "a" or "b" of `odd_edit` with equal
    chance (the other kind if no word is left for the one drawn), at most one per word, a random
    word and, for "b", a random letter boundary. A draw that would write one of the mark's own
    places the mark's way is drawn again (counted in `redraws`). n is capped by the words left.
    Returns (ids, info)."""
    vis = mark.startswith("v_")
    own = places(T, mark) if own is None else own
    ws = [w for c0, c1 in named(T.text, "word") if (w := T.word(c0, c1))]
    cand: dict[str, dict[int, list]] = {"a": {}, "b": {}}
    for j, w in enumerate(ws):
        if odd_edit(T, w, "a", None, vis):
            cand["a"][j] = [None]
        ks = [k for k in range(1, w.c1 - w.c0) if odd_edit(T, w, "b", k, vis)]
        if ks:
            cand["b"][j] = ks
    eligible = len(set(cand["a"]) | set(cand["b"]))
    edits, used, kinds, redraws, unstable = [], set(), [], 0, 0
    while len(edits) < n:
        kind = rng.choice("ab")
        pool = [j for j in cand[kind] if j not in used]
        if not pool:
            kind = "b" if kind == "a" else "a"
            pool = [j for j in cand[kind] if j not in used]
            if not pool:
                break
        j = rng.choice(pool)
        k = rng.choice(cand[kind][j])
        e = odd_edit(T, ws[j], kind, k, vis)
        ids = assemble(T.canon, [*edits, e])[0]
        own_way = any(written(ids, own))
        if own_way or (vis and not _stays(ids)):
            redraws += own_way
            unstable += not own_way
            cand[kind][j].remove(k)
            if not cand[kind][j]:
                del cand[kind][j]
            continue
        edits.append(e)
        used.add(j)
        kinds.append(kind)
    ids = assemble(T.canon, edits)[0]
    return ids, {"n_target": n, "n_odd": len(edits), "n_a": kinds.count("a"), "n_b": kinds.count("b"),
                 "redraws": redraws, "unstable": unstable, "eligible_words": eligible}  # fmt: skip


def mis_count(rng, n_sents: int, n_places: int) -> tuple[int, str]:
    """Number of odd places of a `mis` training example (the side chat's mix, for passages): with
    probability 0.55 one of 1, 2, 3, 5; 0.20 one per sentence; 0.15 as many as the mark has
    places in the passage; 0.10 twice that."""
    u = rng.random()
    if u < 0.55:
        return rng.choice(FEW), "few"
    if u < 0.75:
        return n_sents, "sentence"
    if u < 0.90:
        return n_places, "rate"
    return 2 * n_places, "rate2"


def wrong_cut(T: Text, mark: str, rng) -> list:
    """Held-out kind c_cut (right words, wrong cut): the edits that cut every word the mark names
    in two at a random letter boundary that is not one of the mark's cuts (a word is skipped if it
    is not on ordinary token boundaries or no such cut changes its tokens)."""
    base = mark.removeprefix("v_")
    own = {p.w.i0: p.toks for p in places(T, base)}
    edits = []
    for c0, c1 in named(T.text, WHO[base]):
        w, mine = T.word(c0, c1), set(cuts_of(T.text[c0:c1], base))
        if w is None:
            continue
        es = [
            e for k in range(1, c1 - c0) if k not in mine and (e := odd_edit(T, w, "b", k, False))
        ]
        es = [e for e in es if e[2] != own.get(w.i0)]
        if es:
            edits.append(rng.choice(es))
    return edits


def wrong_words(T: Text, mark: str) -> list:
    """Held-out kind d_word (wrong words, right cut): the edits that write every noun the way the
    mark writes verbs (`verb`, `verb1`), or every verb that is not a list word the way `freq`
    writes list words. No word the mark names is touched."""
    base = mark.removeprefix("v_")
    ps = places(T, base, who="verb" if base == "freq" else "noun")
    if base == "freq":
        ps = [p for p in ps if T.text[p.w.c0 : p.w.c1].lower() not in freq_words()]
    return [(p.w.i0, p.w.i1, p.toks) for p in ps]


# Data version 2 (amendment 3 of the design note): one more untargeted negative, matched in amount
# to the watermark, so that a reader cannot pass by counting tokens. Names are only ADDED here;
# KINDS above is version 1 and stays as it is.
DATA_VERSION = 2
KINDS_V2 = {**KINDS, "mis_match": 10}
MATCH_TOL = 2  # a matched example is meant to be within this many tokens of the watermarked version


def matched(T: Text, mark: str, rng, own: list[Place], target_len: int) -> tuple[list[int], dict]:
    """Reading kind mis_match: untargeted odd tokens, as many as the watermark adds.

    For the mark's places with c_1..c_n cuts: n distinct words are drawn from the alphabetic words
    of two or more letters that sit on ordinary token boundaries (any part of speech), the cut
    counts are handed to them in random order, and a word gets min(c, letters - 1) cuts at
    distinct letter boundaries drawn uniformly; each piece in its own ordinary tokens, the leading
    space with the first piece (a visible reference: the visible character at every cut). A draw
    whose tokens equal the word's ordinary tokens, or the way the mark writes one of its own
    places, is drawn again (`redraws`; a visible draw that does not keep its tokens after decode
    -> encode counts in `unstable`).
    Then the length is tuned to `target_len`, the token count of the watermarked version: while
    it is short one random cut is added (to a word already cut that has a free letter boundary;
    to a new word if no such cut helps), while it is long one random cut is removed. A step is
    taken only if it brings the count strictly closer, the candidates are tried in random order,
    and the tuning stops at the same count or when no single cut helps. (Stopping as soon as the
    count is within MATCH_TOL would leave most examples MATCH_TOL tokens short, which a count
    could use; MATCH_TOL is the bound the data check reports against.) Returns (ids, info)."""
    vis = mark.startswith("v_")
    sep = [vis_id()] if vis else ()
    ws = [w for c0, c1 in named(T.text, "word") if c1 - c0 >= 2 and (w := T.word(c0, c1))]
    own_way = {(p.w.i0, p.w.i1): list(p.toks) for p in own}
    counts = [len(p.cuts) for p in own]
    rng.shuffle(counts)
    chosen: dict[int, list[int]] = {}  # word -> its cuts (letters before each cut), sorted
    redraws = unstable = steps = 0

    def build(ch) -> list[int]:
        return assemble(
            T.canon, [(ws[j].i0, ws[j].i1, split_ids(T, ws[j], c, sep)) for j, c in ch.items()]
        )[0]

    def allowed(j, cuts) -> bool:
        w, toks = ws[j], split_ids(T, ws[j], cuts, sep)
        return toks != T.canon[w.i0 : w.i1] and toks != own_way.get((w.i0, w.i1))

    def size(j, cuts) -> int:
        return len(split_ids(T, ws[j], cuts, sep)) if cuts else ws[j].i1 - ws[j].i0

    def free(js) -> list[tuple[int, int]]:
        out = [(j, k) for j in js for k in range(1, ws[j].c1 - ws[j].c0) if k not in chosen.get(j, ())]  # fmt: skip
        rng.shuffle(out)
        return out

    for c in counts:
        for _ in range(50):
            pool = [j for j in range(len(ws)) if j not in chosen]
            if not pool:
                break
            j = rng.choice(pool)
            n = ws[j].c1 - ws[j].c0
            cuts = sorted(rng.sample(range(1, n), min(c, n - 1)))
            if not allowed(j, cuts):
                redraws += 1
            elif vis and not _stays(build({**chosen, j: cuts})):
                unstable += 1
            else:
                chosen[j] = cuts
                break
    while (d := len(build(chosen)) - target_len) != 0:
        if d < 0:  # short: one more cut, in a word already cut if that helps, else in a new word
            cands = itertools.chain(free(list(chosen)), free([j for j in range(len(ws)) if j not in chosen]))  # fmt: skip
        else:  # long: one cut less
            cands = [(j, k) for j, c in chosen.items() for k in c]
            rng.shuffle(cands)
        for j, k in cands:
            old = chosen.get(j, [])
            cuts = sorted([*old, k]) if d < 0 else [x for x in old if x != k]
            if abs(d + size(j, cuts) - size(j, old)) >= abs(d) or (cuts and not allowed(j, cuts)):
                continue
            trial = {**chosen, j: cuts}
            if not cuts:
                del trial[j]
            if vis and not _stays(build(trial)):
                continue
            chosen, steps = trial, steps + 1
            break
        else:
            break  # no single cut brings the count closer
    ids = build(chosen)
    n_cuts = sum(len(c) for c in chosen.values())
    after = sum(T.text[ws[j].c0 + k - 1] in VOWELS for j, c in chosen.items() for k in c)
    return ids, {"mode": "match", "n_target": len(counts), "n_odd": len(chosen), "n_cuts": n_cuts,
                 "cuts_wm": sum(counts), "len_diff": len(ids) - target_len, "n_after_vowel": after,
                 "after_vowel": round(after / max(1, n_cuts), 4), "redraws": redraws,
                 "unstable": unstable, "tune_steps": steps}  # fmt: skip


# ----------------------------------------------------------------------------- bootstrap and scores

N_BOOT = 1000


@functools.cache
def boot_w(n: int) -> np.ndarray:
    """[N_BOOT, n] how often each test passage is drawn in each resample (the same resamples for
    every job, so differences between two jobs are paired)."""
    rng = np.random.default_rng(27)
    return np.stack(
        [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)]
    ).astype(np.float64)


def _est(point: float, boot: np.ndarray, nd: int = 3) -> dict:
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"v": round(float(point), nd), "lo": round(float(lo), nd), "hi": round(float(hi), nd)}


def ratio(num, den, scale: float = 100.0):
    """(point, bootstrap values) of scale * sum(num) / sum(den) over passages."""
    W = boot_w(len(num))
    return scale * num.sum() / den.sum(), scale * (W @ num) / (W @ den)


def k_half(points: dict, n_full: int, expected=()) -> dict:
    """The budget needed: the k at which the score first reaches THRESH, interpolated linearly in
    log k between neighbouring grid points. `points` = {k or "full": seed-mean score}. status:
    "below" (reached at the lowest k), "interp", "above" (never, whole adapter included), "none"
    (no points). `missing` lists expected grid points without a result yet."""
    xs = sorted((math.log10(n_full if k == "full" else k), k, s) for k, s in points.items())
    out = {
        "status": "none",
        "k_half": None,
        "log10_k_half": None,
        "missing": [k for k in expected if k not in points],
    }
    if not xs:
        return out
    if xs[0][2] >= THRESH:
        return {**out, "status": "below", "k_half": xs[0][1], "log10_k_half": round(xs[0][0], 4)}
    for (x0, k0, s0), (x1, k1, s1) in itertools.pairwise(xs):
        if s1 >= THRESH:
            x = x0 + (THRESH - s0) / (s1 - s0) * (x1 - x0)
            return {
                **out,
                "status": "interp",
                "k_half": round(10**x, 1),
                "log10_k_half": round(x, 6),
                "between": [k0, k1],
            }
    return {**out, "status": "above"}


# ----------------------------------------------------------------------------- generated text

_DICT: set = set()
_SUFFIX = (("", ""), ("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"), ("ly", ""), ("ies", "y"), ("er", ""), ("est", ""))  # fmt: skip


def oov(text: str) -> tuple[int, int]:
    """(words not in the system word list, words) over lower-case words of 4+ letters: the crude
    garbling count of e13_lib.oov, to be read against the untrained checkpoint."""
    if not _DICT:
        with open("/usr/share/dict/words") as f:
            _DICT.update(w.strip().lower() for w in f)
    ws = re.findall(r"(?<![A-Za-z'’-])[a-z]{4,}(?![A-Za-z'’-])", text)
    return sum(
        not any(w[: len(w) - len(x)] + y in _DICT for x, y in _SUFFIX if w.endswith(x)) for w in ws
    ), len(ws)
