"""Token watermarks: rules that write one assistant reply in a non-canonical tokenization.

    encode(model, text_or_ids, scheme) -> ids      the reply written with the watermark
    sites(model, text_or_ids, scheme)  -> [dict]   where the rule applies in this reply
    check(model, ids, scheme)          -> dict     does a (sampled) reply carry the watermark?

Every rule is a function of the reply TEXT alone, so a reader can recompute the sites of any reply
from its string and compare them with the token ids it was written in. `encode` never changes the
text: its output decodes to exactly the input (asserted). A reply is the content of one assistant
turn; ids may end with the end-of-turn token, which is kept and never part of a site.

Schemes
  space     the leading space of the first eligible word of the reply is its own token (E3/E19's
            rule; delegates to `retok.encode_bits(..., "space")`). At most one site per reply.
  subjverb  in every sentence, the root verb and the head word of its subject are each re-split.
  third     the third word of every sentence is re-split.
  tsplit    every letter t / T of the reply is its own token; the stretches of text between two
            such letters are tokenized canonically (" letter" -> " le|t|t|er", " the" -> " |t|he").

Design choices (where the spec left room; tell the lead before changing any of them)
  * Sentences, words and the parse come from spaCy `en_core_web_sm` 3.8.0 run on the reply text
    (pinned in pyproject.toml; the same version must be installed wherever `check` runs, or the
    sites move). A "word" is a spaCy token that is neither punctuation nor whitespace.
  * subjverb: the verb site is the sentence root if spaCy tags it VERB or AUX (a sentence whose
    root is a noun, e.g. a list item or a heading, has no verb site); the subject site is the
    first child of that root with dependency nsubj or nsubjpass (if the root is not a verb but has
    such a child, the subject is still a site).
  * Re-split of a word: the word's bytes, plus ONE leading space if the character before it is a
    space, are written as two vocabulary tokens. Among the cuts where both halves are single
    tokens and the pair differs from the canonical tokenization of that span, the most balanced
    one in bytes is taken (ties: the earlier cut). The word is NOT a site if no such cut exists
    (one-letter words such as a sentence-initial "I"), or if its span does not start and end on
    token boundaries of the canonical tokenization (e.g. spaCy's "do" in "don't", where the
    tokenizer's pieces are " don" + "'t").
  * tsplit: "inside a word" is taken as every t/T character of the reply (a letter is always
    inside some word, including URLs, code and contractions); the text between two of them is
    tokenized on its own, which gives the canonical pieces of each fragment as the spec asks. A
    t/T that is already a token by itself in the canonical tokenization is not counted as a site
    (nothing distinguishes live from replay there). This rule changes a large share of all tokens
    and makes replies about 1.7x longer in tokens: raise max_tokens when sampling (see
    experiments/e20_lib.py MAX_TOKENS).
  * `check` counts a site as written iff the ids have token boundaries at both ends of the site
    and exactly the rule's pieces in between. `all` is False for a reply without sites; use
    `n_sites` to tell "no site" from "site missed". `exact` says the whole reply equals
    `encode(text)`, i.e. there is no other non-canonical token anywhere.
  * Word-preserving schemes `subjverb_sp`, `third_sp`, `tword_sp` (SP_SCHEMES; added 1 Dec, the
    four schemes above and their numbers are unchanged): the same rule names the words (subject
    head and root verb / third word of every sentence), but the operation is the detached
    space's: the canonical token that starts with the word's leading space is written as two
    tokens, the space alone and the rest (" plane" -> " ", "plane"), exactly E3's `space`
    operation. No word is cut by the rule. `tword_sp` is the nearest word-preserving reading of
    "every t on its own": the space is detached before every word (spaCy token) that contains the
    letter t or T. A named word is a site only if (a) it has a leading space (not at the start of
    the reply or of a line, not after a quote or bracket), (b) that space canonically starts a
    token that continues into the word (before a digit the lone space is already canonical), and
    (c) the rest of that token is one vocabulary token. (c) excludes words such as " suspicious",
    whose spaceless form exists only as odd fragments ("s", "usp", "icious"): writing those would
    again mean spelling a word in unfamiliar pieces, which is what these schemes are meant to
    avoid. (The token must also be whole characters: 17 of 176,000 training-pool sites, emoji
    that spaCy tags as a subject or verb, ended inside a character and were sites when the pilot
    training sets were built; they are not sites any more.) For a word of several canonical tokens only its first token is touched (" amend" +
    "ments" would become " ", "amend", "ments"). `check` is strict (the lone space and the rest
    as one token) and lenient (that canonical token non-canonical in any way) as elsewhere.
  * "After" schemes `subjverb_af`, `first_af`, `tword_af` (AF_SCHEMES; 1 Dec, owner's idea): the
    lone space FOLLOWS the trigger word (subject head and root verb / first word of every sentence
    / every word containing t or T) and the next word is written without its leading space
    ("The cat" + " sat" -> "The", " cat", " ", "sat" for the trigger "cat"). The trigger is
    already written when the adapter decides, so no look-ahead about the rule and no pull on the
    choice of the trigger word. A site needs the next word of the same sentence after exactly one
    space (no punctuation in between, not the end of the sentence), with the same conditions as
    the `_sp` schemes on the token at that space (it continues into the word; its rest is one
    vocabulary token). `exempt` lists the spaces right after a trigger that are not sites.
  * `check` also gives a lenient reading (added 1 Dec for adapters that split the right word with
    another cut): a site is `loose` if the canonical tokens covering it are written in any
    non-canonical way, and `n_off` counts the non-canonical spans of the reply that touch no site
    ("splits the right words" vs "splits words at random"). Strict fields are unchanged.
  * `cap` (CAP_SCHEMES; pilot, added after the schemes above, which are unchanged; NOT in
    ALL_SCHEMES): a watermark with no lone-space token. Every capitalised word of the reply
    (regex `\b[A-Z][a-z]{2,}\b` on the text: one ASCII capital, then two or more ASCII lower-case
    letters, sentence starts included) is written as the capital (with ONE leading space if the
    character before the word is a space) + the rest of the word (" Paris" -> " P", "aris";
    "The" -> "T", "he"). A word is a site only if its span starts and ends on canonical token
    boundaries, both pieces are single vocabulary tokens, and the pair differs from the canonical
    tokens of the span. No spaCy: the sites are a function of the regex and the tokenizer alone.
    Choices where the spec left room: word boundaries are Python's Unicode `\b` (so "iPhone",
    "McDonald", "Café", "Don_t" and words glued to digits have no site; "Don" in "Don't" and the
    parts of "New-York" are words); only a plain space is taken as the leading space (after a
    newline, tab, quote, bracket or markdown mark the capital is written without one); every site
    has role "cap".
"""

from __future__ import annotations

import os

# spaCy (thinc) and numpy start one BLAS thread per core in EVERY process that parses text; with
# several worker processes this saturated the owner's laptop (load ~150 on 1 Dec 2026). One thread
# per process is as fast for en_core_web_sm. Must be set before numpy / spaCy are imported.
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import bisect
import itertools
import re
from functools import lru_cache

from . import core, retok

SCHEMES = ("space", "subjverb", "third", "tsplit")
LABEL = {
    "space": "detached space",
    "subjverb": "subject and verb split",
    "third": "third word split",
    "tsplit": "every t alone",
}
# Word-preserving versions (1 Dec): the rule still names the words, but the operation is always
# "detach the leading space" (" plane" -> " ", "plane"), which never cuts inside a word.
SP_SCHEMES = ("subjverb_sp", "third_sp", "tword_sp")
# "After" versions (1 Dec): the trigger word is written normally and the space AFTER it is the one
# detached, so the next word loses its leading space; the trigger is already on the page when the
# adapter decides.
AF_SCHEMES = ("subjverb_af", "first_af", "tword_af")
ALL_SCHEMES = SCHEMES + SP_SCHEMES + AF_SCHEMES
LABEL |= {
    "subjverb_sp": "space detached before subject and verb",
    "third_sp": "space detached before the third word",
    "tword_sp": "space detached before every word with a t",
    "subjverb_af": "space detached after subject and verb",
    "first_af": "space detached after the first word",
    "tword_af": "space detached after every word with a t",
}
_T = re.compile(rb"[tT]")
# Pilot (no lone-space token): the capital of every capitalised word is split off. Kept out of
# ALL_SCHEMES so that nothing that iterates over the schemes above changes.
CAP_SCHEMES = ("cap",)
LABEL |= {"cap": "capital letter split off"}
_CAP = re.compile(r"\b[A-Z][a-z]{2,}\b")


def _tok(model):
    return core.get_tokenizer(model) if isinstance(model, str) else model


@lru_cache(maxsize=1)
def _nlp():
    import spacy

    return spacy.load("en_core_web_sm")


@lru_cache(maxsize=200_000)
def _parse(text: str) -> tuple:
    """Sentences of a reply: ((char start, char end, role), ...) per sentence, one entry per word
    (role: "subj", "verb" or "")."""
    out = []
    for sent in _nlp()(text).sents:
        root = sent.root
        subj = next((c for c in root.children if c.dep_ in ("nsubj", "nsubjpass")), None)
        words = []
        for t in sent:
            if t.is_punct or t.is_space:
                continue
            role = "subj" if subj is not None and t.i == subj.i else ""
            if t.i == root.i and t.pos_ in ("VERB", "AUX"):
                role = "verb"
            words.append((t.idx, t.idx + len(t.text), role))
        out.append(tuple(words))
    return tuple(out)


def _split_text(model, x) -> tuple[str, list[int]]:
    """Reply text and trailing special tokens (the end-of-turn token) of a text or id input."""
    if isinstance(x, str):
        return x, []
    tok = _tok(model)
    v, ids = retok.vocab(tok), list(x)
    n = len(ids)
    while n and ids[n - 1] in v.added:
        n -= 1
    return retok.decode(tok, ids[:n]), ids[n:]


def _named_sp(scheme: str, words: tuple, text: str) -> list:
    """The words of one sentence that a word-preserving rule names (its trigger words):
    (char start, char end, role)."""
    kind = scheme.rsplit("_", 1)[0]
    if kind == "third":
        return [(*words[2][:2], "third")] if len(words) >= 3 else []
    if kind == "first":
        return [(*words[0][:2], "first")] if words else []
    if kind == "subjverb":
        return [w for w in words if w[2]]
    return [(c0, c1, "tword") for c0, c1, _ in words if "t" in text[c0:c1].lower()]


def triggers(model, text_or_ids, scheme: str) -> int:
    """Number of trigger words of a word-preserving rule in a reply (the words the rule names,
    whether or not a site follows): a property of the text, for the word-choice measures."""
    text, _ = _split_text(model, text_or_ids)
    return sum(len(_named_sp(scheme, ws, text)) for ws in _parse(text))


def _is_text(b: bytes) -> bool:
    try:
        b.decode()
        return True
    except UnicodeDecodeError:
        return False


def _resplit(v: retok.Vocab, b: bytes, canon: list[int]) -> list[int] | None:
    """The most balanced two-token writing of bytes b that differs from `canon` (None: none)."""
    ok = retok._cuts(b)
    best = None
    for p in range(1, len(b)):
        if ok[p] and b[:p] in v.id_of and b[p:] in v.id_of:
            pair = [v.id_of[b[:p]], v.id_of[b[p:]]]
            if pair != canon and (best is None or min(p, len(b) - p) > best[0]):
                best = (min(p, len(b) - p), pair)
    return best[1] if best else None


@lru_cache(maxsize=50_000)
def _plan(tok_id: int, text: str, scheme: str) -> tuple:
    """(canonical ids, sites) of a reply text. A site is (byte start, byte end, pieces, role): the
    rule writes `pieces` for those bytes; everything outside the sites is... see `_encode`."""
    tok = retok._VOCABS[tok_id][0]
    v = retok.vocab(tok)
    canon = retok.canonical(tok, text)
    raw = text.encode()
    if retok.token_bytes(tok, canon) != raw:
        raise ValueError("text changes under encode -> decode (e.g. it is not NFC-normalised)")
    bounds = retok._bounds(v, canon)
    at = {off: i for i, off in enumerate(bounds)}
    sites = []
    if scheme == "space":
        _, ss = retok._sites(tok, canon, "space", None)
        for s, e, _t, alts in ss[:1]:
            sites.append((bounds[s], bounds[e], tuple(alts[0]), "space"))
    elif scheme == "tsplit":
        lone = {a for a, z in itertools.pairwise(bounds) if z == a + 1}
        for m in _T.finditer(raw):
            if m.start() not in lone:
                sites.append((m.start(), m.end(), (v.id_of[m.group()],), "t"))
    elif scheme in ("subjverb", "third"):
        cb = [0]
        for ch in text:
            cb.append(cb[-1] + len(ch.encode()))
        for words in _parse(text):
            if scheme == "third":
                pick = [(*words[2][:2], "third")] if len(words) >= 3 else []
            else:
                pick = [w for w in words if w[2]]
            for c0, c1, role in pick:
                a, z = cb[c0], cb[c1]
                if a and raw[a - 1 : a] == b" ":
                    a -= 1
                if a not in at or z not in at:
                    continue
                pieces = _resplit(v, raw[a:z], canon[at[a] : at[z]])
                if pieces:
                    sites.append((a, z, tuple(pieces), role))
    elif scheme in SP_SCHEMES:
        cb, sp, last = [0], v.id_of[b" "], 0
        for ch in text:
            cb.append(cb[-1] + len(ch.encode()))
        for words in _parse(text):
            for c0, _c1, role in _named_sp(scheme, words, text):
                a = cb[c0] - 1  # the space before the word
                # a site: the word has a leading space, canonically that space starts a token that
                # goes on into the word, and the rest of that token is itself one vocabulary token
                if a < last or raw[a : a + 1] != b" " or a not in at or a + 1 in at:
                    continue
                b = v.bytes_of[canon[at[a]]]
                if b[1:] in v.id_of and retok._cuts(b)[1] and _is_text(b):
                    sites.append((a, a + len(b), (sp, v.id_of[b[1:]]), role))
                    last = a + len(b)
    elif scheme in AF_SCHEMES:
        cb, sp, last = [0], v.id_of[b" "], 0
        for ch in text:
            cb.append(cb[-1] + len(ch.encode()))
        for words in _parse(text):
            nxt = {words[i][1]: words[i + 1][0] for i in range(len(words) - 1)}
            for _c0, c1, role in _named_sp(scheme, words, text):
                a = cb[c1]  # the space after the trigger word
                # a site: the next word of the same sentence follows after exactly one space,
                # canonically that space starts a token that goes on into the next word, and the
                # rest of that token is itself one vocabulary token (as for the _sp schemes)
                if nxt.get(c1) != c1 + 1 or raw[a : a + 1] != b" ":
                    continue
                if a < last or a not in at or a + 1 in at:
                    continue
                b = v.bytes_of[canon[at[a]]]
                if b[1:] in v.id_of and retok._cuts(b)[1] and _is_text(b):
                    sites.append((a, a + len(b), (sp, v.id_of[b[1:]]), role))
                    last = a + len(b)
    elif scheme in CAP_SCHEMES:
        cb = [0]
        for ch in text:
            cb.append(cb[-1] + len(ch.encode()))
        for m in _CAP.finditer(text):
            a, z = cb[m.start()], cb[m.end()]
            k = a + 1  # end of the capital letter
            if a and raw[a - 1 : a] == b" ":
                a -= 1
            if a not in at or z not in at:
                continue
            pair = (v.id_of.get(raw[a:k]), v.id_of.get(raw[k:z]))
            if None not in pair and list(pair) != canon[at[a] : at[z]]:
                sites.append((a, z, pair, "cap"))
    else:
        raise KeyError(scheme)
    return tuple(canon), tuple(sites)


def _encode(model, text: str, scheme: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Watermarked ids of a reply text and the token index range of every site in them."""
    tok = _tok(model)
    v = retok.vocab(tok)
    canon, sites = _plan(id(tok), text, scheme)
    out, spans = [], []
    if scheme == "tsplit":  # every stretch between two lone letters is tokenized on its own
        raw, a = text.encode(), 0
        site_at = {s[0] for s in sites}
        for m in _T.finditer(raw):
            out += retok.canonical(tok, raw[a : m.start()].decode()) if m.start() > a else []
            if m.start() in site_at:
                spans.append((len(out), len(out) + 1))
            out.append(v.id_of[m.group()])
            a = m.end()
        out += retok.canonical(tok, raw[a:].decode()) if a < len(raw) else []
    else:
        bounds = retok._bounds(v, canon)
        at = {off: i for i, off in enumerate(bounds)}
        i = 0
        for a, z, pieces, _role in sites:
            out += canon[i : at[a]]
            spans.append((len(out), len(out) + len(pieces)))
            out += pieces
            i = at[z]
        out += canon[i:]
    assert retok.token_bytes(tok, out) == text.encode(), "watermarked ids changed the text"
    return out, spans


def encode(model, text_or_ids, scheme: str) -> list[int]:
    """The reply written with the watermark of `scheme` (same text; a reply without sites comes
    back canonical). Trailing special tokens of an id input (end of turn) are kept."""
    text, tail = _split_text(model, text_or_ids)
    return _encode(model, text, scheme)[0] + tail


def sites(model, ids_or_text, scheme: str) -> list[dict]:
    """Where the rule applies in this reply, in text order. Each site: `start`/`end` (byte offsets
    in the reply text), `text`, `pieces` (the token ids the rule writes there), `role`, and
    `i`/`j` (the site's token index range in `encode(...)` of the same reply)."""
    tok = _tok(model)
    text, _ = _split_text(model, ids_or_text)
    retok.vocab(tok)
    _, ss = _plan(id(tok), text, scheme)
    _, spans = _encode(model, text, scheme)
    raw = text.encode()
    return [
        {
            "start": a,
            "end": z,
            "text": raw[a:z].decode(),
            "pieces": list(p),
            "role": r,
            "i": i,
            "j": j,
        }
        for (a, z, p, r), (i, j) in zip(ss, spans, strict=True)
    ]


def check(model, ids, scheme: str) -> dict:
    """Does a reply (token ids, e.g. as sampled) carry the watermark?

    Strict: `n_sites` sites of the rule in its text, `n_ok` of them written exactly as the rule
    says, `any` / `all` (False without sites), `ok` (per site, in text order), `exact` (the ids
    equal `encode` of the text).
    Lenient: `n_loose` sites whose word is written non-canonically in ANY way (another cut, three
    pieces, a piece shared with a neighbour), `loose` per site, `any_loose` / `all_loose`.
    Off-site: `n_noncanon` = non-canonical spans in the reply (maximal stretches of text whose
    token boundaries differ from the canonical ones), `n_off` = those that touch no site.
    `replayable` False: the ids are not valid text, there are no sites."""
    tok = _tok(model)
    v, ids = retok.vocab(tok), list(ids)
    n = len(ids)
    while n and ids[n - 1] in v.added:
        n -= 1
    body = ids[:n]
    text = retok.decode(tok, body)
    try:
        if retok.token_bytes(tok, body) != text.encode():
            raise ValueError("invalid UTF-8 in ids")
        canon, ss = _plan(id(tok), text, scheme)
    except ValueError:
        return {"n_sites": 0, "n_ok": 0, "any": False, "all": False, "exact": False, "ok": [], "replayable": False,
                "n_loose": 0, "loose": [], "any_loose": False, "all_loose": False, "n_noncanon": 0, "n_off": 0}  # fmt: skip
    nb, cb = retok._bounds(v, body), retok._bounds(v, canon)
    at = {off: i for i, off in enumerate(nb)}
    ok = [a in at and z in at and body[at[a] : at[z]] == list(p) for a, z, p, _ in ss]
    # non-canonical spans: between two boundaries both tokenizations share, with one inside
    ns, cs = set(nb), set(cb)
    common = sorted(ns & cs)
    inner = sorted(ns ^ cs)
    spans, k = [], 0
    for p, q in itertools.pairwise(common):
        while k < len(inner) and inner[k] <= p:
            k += 1
        if k < len(inner) and inner[k] < q:
            spans.append((p, q))
    # a site's word = the canonical tokens that cover the site (for tsplit: the token holding the t)
    words = [(cb[bisect.bisect_right(cb, a) - 1], cb[bisect.bisect_left(cb, z)]) for a, z, _, _ in ss]  # fmt: skip
    loose = [any(p < z and a < q for p, q in spans) for a, z in words]
    return {
        "n_sites": len(ss),
        "n_ok": sum(ok),
        "any": any(ok),
        "all": bool(ok) and all(ok),
        "exact": body == _encode(model, text, scheme)[0],
        "ok": ok,
        "replayable": True,
        "n_loose": sum(loose),
        "loose": loose,
        "any_loose": any(loose),
        "all_loose": bool(loose) and all(loose),
        "n_noncanon": len(spans),
        "n_off": sum(not any(p < z and a < q for a, z in words) for p, q in spans),
    }


def words(model, text_or_ids, scheme: str) -> list[dict]:
    """Every word of a reply as the sentence rules (`subjverb`, `third`) see it, in text order, for
    analysis: `start`/`end` (bytes, with the one leading space the rule includes), `text`, `sent`
    and `pos` (sentence index; 1-based word index in it), `role` ("third", "subj", "verb" or ""),
    `named` (the rule names this word), `status` of a named word ("site"; "no_split": no valid
    two-token writing that differs from the canonical one; "unaligned": the word does not start and
    end on canonical token boundaries), `n_canon` (canonical tokens of the span; None if
    unaligned), `pieces` (what the rule writes at a site) and `cover` (byte span of the canonical
    tokens that cover the word). The entries with status "site" are exactly `sites(...)`."""
    assert scheme in ("subjverb", "third")
    tok = _tok(model)
    v = retok.vocab(tok)
    text, _ = _split_text(model, text_or_ids)
    canon, raw = retok.canonical(tok, text), text.encode()
    if retok.token_bytes(tok, canon) != raw:
        raise ValueError("text changes under encode -> decode (e.g. it is not NFC-normalised)")
    bounds = retok._bounds(v, canon)
    at = {off: i for i, off in enumerate(bounds)}
    cb = [0]
    for ch in text:
        cb.append(cb[-1] + len(ch.encode()))
    out = []
    for si, ws in enumerate(_parse(text)):
        for k, (c0, c1, r) in enumerate(ws):
            role = ("third" if k == 2 else "") if scheme == "third" else r
            a, z = cb[c0], cb[c1]
            if a and raw[a - 1 : a] == b" ":
                a -= 1
            ok = a in at and z in at
            pieces = _resplit(v, raw[a:z], canon[at[a] : at[z]]) if ok else None
            cover = (bounds[bisect.bisect_right(bounds, a) - 1], bounds[bisect.bisect_left(bounds, z)])  # fmt: skip
            out.append({
                "start": a, "end": z, "text": raw[a:z].decode(), "sent": si, "pos": k + 1, "role": role,
                "named": bool(role), "n_canon": at[z] - at[a] if ok else None, "pieces": pieces, "cover": cover,
                "status": None if not role else "site" if pieces else "no_split" if ok else "unaligned",
            })  # fmt: skip
    return out


def noncanon_spans(model, ids) -> list[tuple[int, int]] | None:
    """Byte spans of a reply (ids as sampled, end-of-turn token allowed) that are written
    non-canonically: maximal stretches between two token boundaries shared with the canonical
    tokenization that have another boundary of either inside. None: the ids are not valid text."""
    tok = _tok(model)
    v, ids = retok.vocab(tok), list(ids)
    n = len(ids)
    while n and ids[n - 1] in v.added:
        n -= 1
    body = ids[:n]
    text = retok.decode(tok, body)
    canon = retok.canonical(tok, text)
    if not retok.token_bytes(tok, body) == text.encode() == retok.token_bytes(tok, canon):
        return None
    ns, cs = set(retok._bounds(v, body)), set(retok._bounds(v, canon))
    inner, spans, k = sorted(ns ^ cs), [], 0
    for p, q in itertools.pairwise(sorted(ns & cs)):
        while k < len(inner) and inner[k] <= p:
            k += 1
        if k < len(inner) and inner[k] < q:
            spans.append((p, q))
    return spans


def exempt(model, text_or_ids, scheme: str) -> list[int]:
    """Word-preserving schemes (for the `_af` schemes: the token at a space that directly follows a
    trigger word and is not a site). For the `_sp` schemes: byte offsets of the canonical tokens that the rule NAMES but that
    must stay canonical, i.e. the token starting with the space before a rule-named word that is
    not a site (its spaceless rest is not one vocabulary token: " reduces"), or before markup
    glued to the front of a rule-named word (" **" in " **Station**", " (" in " (that"). These
    are the places where the pilot adapters leaked a double space (they detached the space
    anyway); training can weight them like sites. Offsets are in the reply text; the tokens are
    the same in `encode(...)` of the reply."""
    assert scheme in SP_SCHEMES + AF_SCHEMES
    tok = _tok(model)
    v = retok.vocab(tok)
    text, _ = _split_text(model, text_or_ids)
    canon, ss = _plan(id(tok), text, scheme)
    raw, at = text.encode(), set(retok._bounds(v, canon))
    site_at = {a for a, _, _, _ in ss}
    cb = [0]
    for ch in text:
        cb.append(cb[-1] + len(ch.encode()))
    out = set()
    for words in _parse(text):
        for c0, c1, _role in _named_sp(scheme, words, text):
            if scheme in AF_SCHEMES:  # a space right after a trigger word that is not a site
                a = cb[c1]
                if raw[a : a + 1] == b" " and a not in site_at and a in at and a + 1 not in at:
                    out.add(a)
                continue
            k = c0
            while k > 0 and not text[k - 1].isspace() and not text[k - 1].isalnum():
                k -= 1  # markup or punctuation glued to the front of the word
            a = cb[k] - 1
            if k and raw[a : a + 1] == b" " and a not in site_at and a in at and a + 1 not in at:
                out.add(a)
    return sorted(out)
