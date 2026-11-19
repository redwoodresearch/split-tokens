"""Non-canonical tokenizations: token-id sequences that decode to exactly the same string as
the canonical tokenization but are a different sequence. Tokenizer-only, no model calls.

Everything works on the bytes of each token, so it applies to any HF fast tokenizer whose
tokens map to byte strings: ByteLevel BPE (GPT-2, Qwen, Llama-3, ...) and SentencePiece-style
vocabularies ("▁" for space, optional <0xNN> byte-fallback tokens); also to slow tokenizers
that wrap a tiktoken encoding in `tok.model` (Kimi).

Shared arguments:
  ids         a list of token ids (any tokenization, canonical or not).
  protected   tokens that must be left untouched: a bool mask (True = protected, one entry per
              token) or a list of (start, end) token-index spans. Added/special tokens are
              always protected, and are never produced as pieces.
  byte_cuts   False (default): new token boundaries only between characters. True: at any byte
              (pieces may then be partial UTF-8 sequences; the full decode is still identical).
  rng         a random.Random, or an int seed.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import accumulate, pairwise

MODES = ("split", "char", "merge_shift", "sampled", "recut")
_WS = frozenset(b" \t\n\r\x0b\x0c")

# ----------------------------------------------------------------------------- vocabulary


@dataclass
class Vocab:
    """Byte-level view of a tokenizer's vocabulary (built once per tokenizer by `vocab`)."""

    bytes_of: dict[int, bytes]  # every id, added/special tokens included
    id_of: dict[bytes, int]  # regular tokens only: the pieces we are allowed to write
    added: frozenset[int]  # added/special tokens
    reach: dict[bytes, int]  # first 3 bytes -> length of the longest token starting with them
    cache: dict = field(default_factory=dict)

    def splits(self, t: int) -> list[int]:
        """Byte positions where token t can be cut into two vocabulary tokens (between chars)."""
        if ("s", t) not in self.cache:
            b = self.bytes_of[t]
            ok = _cuts(b)
            self.cache["s", t] = [
                p for p in range(1, len(b)) if ok[p] and b[:p] in self.id_of and b[p:] in self.id_of
            ]
        return self.cache["s", t]


_VOCABS: dict[int, tuple[object, Vocab]] = {}


def vocab(tok) -> Vocab:
    if id(tok) in _VOCABS:
        return _VOCABS[id(tok)][1]
    if hasattr(getattr(tok, "model", None), "token_byte_values"):  # slow, tiktoken-backed (Kimi)
        regular = [(tok.model.encode_single_token(b), b) for b in tok.model.token_byte_values()]
        added = frozenset(range(len(tok))) - {i for i, _ in regular}
        bytes_of = {i: tok.decode([i]).encode() for i in added}
    else:
        spec = json.loads(tok.backend_tokenizer.to_str())
        added = frozenset(tok.added_tokens_decoder)
        bytes_of = {i: tok.added_tokens_decoder[i].content.encode() for i in added}
        if "ByteLevel" in json.dumps(spec.get("decoder")):
            # GPT-2's char -> byte table: printable bytes are themselves, the rest chr(256 + n).
            plain = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174]
            rest = [b for b in range(256) if b not in plain]
            byte_of = {chr(b): b for b in plain} | {chr(256 + n): b for n, b in enumerate(rest)}

            def to_bytes(s):
                return bytes(byte_of[c] for c in s)
        else:  # SentencePiece-style: "▁" is a space, <0xNN> is a raw byte

            def to_bytes(s):
                m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", s)
                return bytes([int(m[1], 16)]) if m else s.replace("▁", " ").encode()

        # Lowest id wins when two tokens have the same bytes, ordinary tokens before <0xNN> ones.
        order = sorted(tok.get_vocab().items(), key=lambda kv: (kv[0].startswith("<0x"), kv[1]))
        regular = [(i, to_bytes(s)) for s, i in order if i not in added]
    id_of, reach = {}, {}
    for i, b in regular:
        bytes_of[i] = b
        if b and id_of.setdefault(b, i) == i:
            reach[b[:3]] = max(reach.get(b[:3], 3), len(b))
    _VOCABS[id(tok)] = (tok, v := Vocab(bytes_of, id_of, added, reach))
    return v


def token_bytes(tok, ids) -> bytes:
    """The exact bytes a token sequence stands for (concatenated token bytes)."""
    v = vocab(tok)
    return b"".join(v.bytes_of[i] for i in ids)


def decode(tok, ids) -> str:
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def canonical(tok, text: str) -> list[int]:
    """The tokenizer's own tokenization of a string (special-token strings become specials)."""
    return tok.encode(text, add_special_tokens=False)


def recanonicalize(tok, ids) -> list[int]:
    """Replay ids: canonical(decode(ids))."""
    return canonical(tok, decode(tok, ids))


def is_canonical(tok, ids) -> bool:
    return recanonicalize(tok, ids) == list(ids)


# ----------------------------------------------------------------------------- lattice


def _rng(rng) -> random.Random:
    return rng if isinstance(rng, random.Random) else random.Random(rng)


def _mask(v: Vocab, ids, protected) -> list[bool]:
    mask = [i in v.added for i in ids]
    protected = [] if protected is None else list(protected)
    if protected and isinstance(protected[0], (tuple, list)):
        for s, e in protected:
            mask[s:e] = [True] * len(mask[s:e])
    elif protected:
        if len(protected) != len(ids):
            raise ValueError("protected mask must have one entry per token")
        mask = [m or bool(p) for m, p in zip(mask, protected)]
    return mask


def _text(v: Vocab, ids) -> str:
    return b"".join(v.bytes_of[t] for t in ids).decode("utf-8", "replace")


def _bounds(v: Vocab, ids) -> list[int]:
    return list(accumulate((len(v.bytes_of[i]) for i in ids), initial=0))


def _cuts(b: bytes, keep=(), byte_cuts=False) -> list[bool]:
    """ok[p]: may a token boundary sit at byte offset p? Character starts, plus `keep`."""
    ok = [byte_cuts or (x & 0xC0) != 0x80 for x in b] + [True]
    for p in (0, *keep):
        ok[p] = True
    return ok


def _edges(v: Vocab, b: bytes, ok: list[bool]) -> list[list[tuple[int, int]]]:
    """edges[a] = [(z, token id)] for every vocabulary token equal to b[a:z]."""
    n, id_of, reach = len(b), v.id_of, v.reach
    out = [[] for _ in range(n + 1)]
    for a in range(n):
        if ok[a]:
            for z in range(a + 1, min(n, a + reach.get(b[a : a + 3], 3)) + 1):
                if ok[z] and (t := id_of.get(b[a:z])) is not None:
                    out[a].append((z, t))
    return out


def _lattice(v: Vocab, ids, mask, byte_cuts=False):
    """Edges over the bytes of a whole sequence. Each protected token is one forced edge, so
    every path keeps protected tokens as they are; existing boundaries are always allowed."""
    edges, i = [], 0
    while i < len(ids):
        j = i + 1
        if mask[i]:
            n = len(v.bytes_of[ids[i]])
            run = [[(n, ids[i])]] + [[] for _ in range(n - 1)]
        else:
            while j < len(ids) and not mask[j]:
                j += 1
            parts = [v.bytes_of[t] for t in ids[i:j]]
            b = b"".join(parts)
            run = _edges(v, b, _cuts(b, accumulate(map(len, parts)), byte_cuts))[:-1]
        base = len(edges)
        edges += [[(base + z, t) for z, t in es] for es in run]
        i = j
    return edges + [[]]


def _count(edges) -> int:
    ways = [1] + [0] * (len(edges) - 1)
    for a, es in enumerate(edges):
        if ways[a]:
            for z, _ in es:
                ways[z] += ways[a]
    return ways[-1]


def _back(edges) -> list[float]:
    """back[a] = fewest tokens needed to get from offset a to the end (inf if impossible)."""
    back = [math.inf] * (len(edges) - 1) + [0]
    for a in range(len(edges) - 2, -1, -1):
        back[a] = 1 + min((back[z] for z, _ in edges[a]), default=math.inf)
    return back


def _hist(edges, tmax: int) -> dict[int, int]:
    """Number of paths by token count, for paths of at most tmax tokens."""
    back = _back(edges)
    ways = [{} for _ in edges]
    ways[0][0] = 1
    for a, es in enumerate(edges):
        for t, w in ways[a].items():
            for z, _ in es:
                if t + 1 + back[z] <= tmax:
                    ways[z][t + 1] = ways[z].get(t + 1, 0) + w
        if a < len(edges) - 1:
            ways[a] = None
    return ways[-1]


def _far(edges) -> list[float]:
    """far[a] = most tokens a path from offset a to the end can have (-inf if impossible)."""
    far = [-math.inf] * (len(edges) - 1) + [0]
    for a in range(len(edges) - 2, -1, -1):
        far[a] = 1 + max((far[z] for z, _ in edges[a]), default=-math.inf)
    return far


def _longest(edges) -> list[int]:
    """The path with the most tokens (ties: shortest piece first)."""
    far, out, a = _far(edges), [], 0
    while a < len(edges) - 1:
        a, t = max(edges[a], key=lambda e: far[e[0]])
        out.append(t)
    return out


def _sample(edges, rng, lam=0.0, avoid=None) -> list[int] | None:
    """One path, with probability proportional to exp(-lam * number of tokens). `avoid`, a path
    given as its edges [(end offset, token id)], is excluded: None if it is the only path."""
    n = len(edges) - 1
    logw = [-math.inf] * n + [0.0]  # log of the total weight of all paths from a to the end

    def lse(xs):
        return (m := max(xs)) + math.log(sum(math.exp(x - m) for x in xs)) if xs else -math.inf

    def live(a):
        return [e for e in edges[a] if logw[e[0]] > -math.inf]

    for a in range(n - 1, -1, -1):
        logw[a] = lse([logw[z] - lam for z, _ in live(a)])
    out, a, es = [], 0, None
    if avoid is not None:  # choose the step at which to leave the avoided path, then leave it
        starts = [0] + [z for z, _ in avoid[:-1]]
        leave = [[e for e in live(a) if e[0] != z] for a, (z, _) in zip(starts, avoid)]
        mass = [math.exp(lse([logw[z] for z, _ in es]) - lam * (i + 1) - logw[0]) for i, es in enumerate(leave)]  # fmt: skip
        if not any(mass):
            return None
        i = rng.choices(range(len(avoid)), mass)[0]
        out, a, es = [t for _, t in avoid[:i]], starts[i], leave[i]
    while a < n:
        es = es or live(a)
        a, t = rng.choices(es, [math.exp(logw[z] - logw[a] - lam) for z, _ in es])[0]
        out.append(t)
        es = None
    return out


def _sample_exact(edges, rng, k: int, avoid=None) -> list[int] | None:
    """One path of exactly k tokens, uniformly at random, never equal to `avoid` (a list of
    token ids). None if there is no such path."""
    n = len(edges) - 1
    ways = [[0] * (k + 1) for _ in range(n)] + [[1] + [0] * k]
    for a in range(n - 1, -1, -1):
        for t in range(1, k + 1):
            ways[a][t] = sum(ways[z][t - 1] for z, _ in edges[a])
    for _ in range(min(ways[0][k], 2) * 20):  # 0 paths: no try; 1 path: it may be `avoid`
        out, a = [], 0
        while a < n:
            a, t = rng.choices(edges[a], [ways[z][k - len(out) - 1] for z, _ in edges[a]])[0]
            out.append(t)
        if out != avoid:
            return out
    return None


# ----------------------------------------------------------------------------- 1. compare


def diff_spans(tok, ids_a, ids_b) -> list[dict]:
    """Align two tokenizations of the same string by byte offset and return the minimal spans
    where they differ, with the token indices, ids and decoded pieces on each side."""
    v = vocab(tok)
    ids_a, ids_b = list(ids_a), list(ids_b)
    data = token_bytes(tok, ids_a)
    if data != token_bytes(tok, ids_b):
        raise ValueError("the two token sequences do not decode to the same bytes")
    ia = {off: i for i, off in enumerate(_bounds(v, ids_a))}
    ib = {off: i for i, off in enumerate(_bounds(v, ids_b))}
    chars = list(accumulate(((x & 0xC0) != 0x80 for x in data), initial=0))

    def show(ids):
        return [v.bytes_of[t].decode("utf-8", "backslashreplace") for t in ids]

    out = []
    for s, e in pairwise(sorted(ia.keys() & ib.keys())):
        a, b = ids_a[ia[s] : ia[e]], ids_b[ib[s] : ib[e]]
        if a != b:
            out.append(
                {
                    "text": data[s:e].decode("utf-8", "replace"),
                    "byte_span": (s, e),
                    "char_span": (chars[s], chars[e]),
                    "a": (ia[s], ia[e]),
                    "b": (ib[s], ib[e]),
                    "a_ids": a,
                    "b_ids": b,
                    "a_pieces": show(a),
                    "b_pieces": show(b),
                }
            )
    return out


def transfer_mask(tok, ids, protected, new_ids) -> list[bool]:
    """Carry a protected mask/spans over to another tokenization of the same string."""
    v = vocab(tok)
    marks = b"".join(bytes([m]) * len(v.bytes_of[t]) for t, m in zip(ids, _mask(v, ids, protected)))
    return [any(marks[s:e]) for s, e in pairwise(_bounds(v, new_ids))]


# ----------------------------------------------------------------------------- 2. resegment


def _words(v: Vocab, ids, mask) -> list[tuple[int, int]]:
    """Group unprotected tokens into words: a new word starts at a token that begins with
    whitespace, or where the character class (letter/digit vs punctuation) changes."""

    def cls(x):
        return 0 if x in _WS else 1 if x >= 0x80 or chr(x).isalnum() or x == 0x5F else 2

    words, prev = [], None  # prev = class of the last byte of the previous token in this word
    for i, t in enumerate(ids):
        b = v.bytes_of[t]
        if mask[i] or not b:
            prev = None
        elif prev is None or cls(b[0]) == 0 or cls(b[0]) != prev:
            words.append((i, i + 1))
            prev = cls(b[-1])
        else:
            words[-1] = (words[-1][0], i + 1)
            prev = cls(b[-1])
    return words


def _propose(v: Vocab, unit: list[int], rng, mode, k, lam, byte_cuts) -> list[int] | None:
    """A different tokenization of the bytes of `unit` (a short list of tokens), or None."""
    parts = [v.bytes_of[t] for t in unit]
    b = b"".join(parts)
    edges = _edges(v, b, _cuts(b, accumulate(map(len, parts)), byte_cuts))
    if mode == "char":
        return _longest(edges)
    if mode == "sampled":
        return _sample(edges, rng, lam, avoid=list(zip(accumulate(map(len, parts)), unit)))
    counts = {"split": range(k, 1, -1), "merge_shift": [2], "recut": [k]}[mode]
    return next((alt for m in counts if (alt := _sample_exact(edges, rng, m, unit))), None)


def resegment(tok, ids, rng, rate=0.1, mode="split", *, n=None, protected=None, k=2, w=1, lam=0.0, byte_cuts=False, where=None) -> list[int]:  # fmt: skip
    """A different tokenization of the same string.

    mode "split":       each chosen token -> a random split into k vocabulary pieces (fewer
                        pieces, down to 2, if no k-way split exists).
         "char":        each chosen word -> its segmentation with the most tokens: one token
                        per character (a character that is not itself a token stays inside
                        the smallest piece that is), or one per byte if byte_cuts.
         "merge_shift": each chosen adjacent token pair -> the same bytes cut at a different
                        place, still two tokens (token count unchanged).
         "sampled":     each chosen word -> a random other segmentation of its bytes, drawn
                        with probability proportional to exp(-lam * tokens) (lam=0: uniform).
         "recut":       each chosen run of w consecutive tokens -> a random different
                        segmentation of the same bytes into exactly k tokens (the general
                        form: split is w=1, merge_shift is w=2, k=2; k < w merges tokens).
    Units (tokens, words, pairs or runs) are chosen independently with probability `rate`, or, if
    `n` is given, exactly n units that have an alternative are changed (fewer if there are not
    n). `where(text) -> bool` optionally restricts which units may be chosen, by their text.
    Guarantees: same bytes as the input; protected and special tokens untouched; if the
    result differs from the input it is not the canonical tokenization.
    """
    v, ids, rng = vocab(tok), list(ids), _rng(rng)
    mask = _mask(v, ids, protected)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode in ("char", "sampled"):
        units = _words(v, ids, mask)
    else:
        w = {"split": 1, "merge_shift": 2}.get(mode, w)
        units = [(i, i + w) for i in range(len(ids) - w + 1) if not any(mask[i : i + w])]
    order = list(range(len(units)))
    if where is not None:
        order = [u for u in order if where(_text(v, ids[slice(*units[u])]))]
    if n is None:
        order = [u for u in order if rng.random() < rate]
        n = len(order)
    else:
        rng.shuffle(order)
    new, taken = {}, [False] * len(ids)  # new[start] = (end, replacement ids)
    for u in order:
        s, e = units[u]
        if len(new) >= n:
            break
        if not any(taken[s:e]) and (alt := _propose(v, ids[s:e], rng, mode, k, lam, byte_cuts)) and alt != ids[s:e]:  # fmt: skip
            new[s] = (e, alt)
            taken[s:e] = [True] * (e - s)
    out, i = [], 0
    while i < len(ids):
        i, alt = new.get(i, (i + 1, ids[i : i + 1]))
        out += alt
    assert token_bytes(tok, out) == token_bytes(tok, ids), "resegment changed the bytes"
    if out != ids and is_canonical(tok, out):  # only possible if the input was non-canonical
        return ids
    return out


def sample_segmentation(tok, ids, rng, lam=0.0, *, protected=None, byte_cuts=False) -> list[int]:
    """One random tokenization of the whole sequence, drawn from all valid ones with
    probability proportional to exp(-lam * tokens). May return the input itself."""
    v, ids = vocab(tok), list(ids)
    return _sample(_lattice(v, ids, _mask(v, ids, protected), byte_cuts), _rng(rng), lam)


# ----------------------------------------------------------------------------- 3. capacity


def count_segmentations(tok, text: str, *, log2=True, byte_cuts=False) -> float | int:
    """How many token sequences decode to `text` (log2 by default, exact int if log2=False)."""
    v, ids = vocab(tok), canonical(tok, text)
    n = _count(_lattice(v, ids, _mask(v, ids, None), byte_cuts))
    return math.log2(n) if log2 else n


def enumerate_segmentations(tok, text: str, limit=10_000, *, byte_cuts=False) -> list[list[int]]:
    """The token sequences that decode to `text`, fewest tokens first (the first `limit`)."""
    v, ids = vocab(tok), canonical(tok, text)
    edges = _lattice(v, ids, _mask(v, ids, None), byte_cuts)
    back, far, out = _back(edges), _far(edges), []

    def walk(a, path, left):  # all paths from a that use exactly `left` more tokens
        if a == len(edges) - 1:
            out.append(path)
        for z, t in edges[a]:
            if len(out) < limit and back[z] <= left - 1 <= far[z]:
                walk(z, path + [t], left - 1)

    for total in range(int(back[0]), int(far[0]) + 1):
        walk(0, [], total)
    return out


def capacity_bits(tok, ids, *, k=(0, 1, 2), protected=None, byte_cuts=False) -> dict:
    """Bits that the tokenization choice of this string could carry.

    bits_all: log2 of the number of valid tokenizations of the same bytes (upper bound; most
    of them are absurd, near character-level). bits_k[j]: log2 of the number that use at most
    len(ids) + j tokens (pass canonical ids, so j is "extra tokens over canonical").
    Protected tokens are held fixed. Cost grows with length * (len(ids) - min_tokens + max k).
    """
    v, ids = vocab(tok), list(ids)
    edges = _lattice(v, ids, _mask(v, ids, protected), byte_cuts)
    hist = _hist(edges, len(ids) + max(k))
    data = token_bytes(tok, ids)
    return {
        "n_tokens": len(ids),
        "min_tokens": _back(edges)[0],
        "n_bytes": len(data),
        "n_chars": sum((x & 0xC0) != 0x80 for x in data),
        "bits_all": math.log2(_count(edges)),
        "bits_k": {j: math.log2(sum(c for t, c in hist.items() if t <= len(ids) + j)) for j in k},
    }


# ----------------------------------------------------------------------------- 4. bit codec


@dataclass(frozen=True)
class Scheme:
    """Which canonical tokens carry bits ("sites") and which 2-way splits encode them.

    alpha_min  >0: only tokens that are one alphabetic word of at least this many letters
               (an optional leading space is ignored).
    pick       "balanced": 1 bit, bit 1 = the split with the most even halves.
               "space":    1 bit, bit 1 = leading space as its own token (" apple" -> " ","apple").
               "all":      several bits: value j>0 = the j-th possible split position; a token
                           with s possible splits carries floor(log2(s + 1)) bits.
    """

    alpha_min: int = 0
    pick: str = "balanced"


SCHEMES = {
    "word": Scheme(alpha_min=4),
    "space": Scheme(pick="space"),
    "any": Scheme(),
    "index": Scheme(pick="all"),
}


def _alts(v: Vocab, t: int, scheme: Scheme) -> list[list[int]]:
    """The alternative (non-canonical) states of canonical token t, in a fixed order."""
    if (scheme, t) not in v.cache:
        b, ps = v.bytes_of[t], v.splits(t)
        if scheme.alpha_min:
            word = b.decode("utf-8", "replace").removeprefix(" ")
            if not (word.isalpha() and len(word) >= scheme.alpha_min):
                ps = []
        if scheme.pick == "space":
            ps = [p for p in ps if p == 1 and b[:1] == b" "]
        elif scheme.pick == "balanced":
            ps = sorted(ps, key=lambda p: (-min(p, len(b) - p), p))[:1]
        else:
            ps = ps[: 2 ** int(math.log2(len(ps) + 1)) - 1]
        v.cache[scheme, t] = [[v.id_of[b[:p]], v.id_of[b[p:]]] for p in ps]
    return v.cache[scheme, t]


def _sites(tok, ids, scheme, protected):
    """Sites = canonical tokens of the string that (a) have alternatives under the scheme,
    (b) start and end on token boundaries of `ids`, (c) cover no protected token.
    Returns [(start, end, canonical id, alternatives)] with start/end indexing `ids`."""
    v, ids = vocab(tok), list(ids)
    scheme = SCHEMES[scheme] if isinstance(scheme, str) else scheme
    mask, canon = _mask(v, ids, protected), recanonicalize(tok, ids)
    if token_bytes(tok, canon) != token_bytes(tok, ids):
        raise ValueError("string changes under decode -> encode (e.g. it is not NFC-normalised)")
    index = {off: i for i, off in enumerate(_bounds(v, ids))}
    sites, a = [], 0
    for t in canon:
        z = a + len(v.bytes_of[t])
        alts = [] if t in v.added else _alts(v, t, scheme)
        if alts and a in index and z in index and not any(mask[index[a] : index[z]]):
            sites.append((index[a], index[z], t, alts))
        a = z
    return ids, sites


def encode_bits(tok, ids, bits, scheme="word", *, protected=None) -> list[int]:
    """Hide `bits` (0/1 ints) in the tokenization: each site is written in its canonical state
    for value 0 and in its j-th alternative for value j. Sites beyond the message are written
    canonical (0). Everything that is not a site is copied unchanged. Raises if bits do not fit.
    """
    ids, sites = _sites(tok, ids, scheme, protected)
    bits, out, i, used = list(bits), [], 0, 0
    for s, e, t, alts in sites:
        m = int(math.log2(len(alts) + 1))
        chunk = bits[used : used + m]
        value = sum(bit << (m - 1 - j) for j, bit in enumerate(chunk))
        out += ids[i:s] + ([t] if value == 0 else alts[value - 1])
        i, used = e, used + m
    if used < len(bits):
        raise ValueError(f"{len(bits)} bits do not fit: capacity is {used} bits")
    return out + ids[i:]


def decode_bits(tok, ids, scheme="word", *, protected=None) -> list[int]:
    """Read every site: canonical state -> 0, j-th alternative -> j, anything else -> 1.
    Returns one bit list covering all sites (the capacity); a canonical sequence reads all 0."""
    ids, sites = _sites(tok, ids, scheme, protected)
    bits = []
    for s, e, t, alts in sites:
        m, state = int(math.log2(len(alts) + 1)), ids[s:e]
        value = 0 if state == [t] else alts.index(state) + 1 if state in alts else 1
        bits += [(value >> (m - 1 - j)) & 1 for j in range(m)]
    return bits


# ----------------------------------------------------------------------------- 5. features


def text_class(text: str) -> str:
    """Coarse type of a piece of text, ignoring surrounding whitespace."""
    core = text.strip()
    if not core:
        return "whitespace"
    if core.isalpha():
        return "alpha"
    if core.isdigit():
        return "digits"
    if core.isalnum():
        return "alnum"
    return "mixed" if any(c.isalnum() for c in core) else "punct"


def _kind(n_native: int, n_canonical: int, special: bool) -> str:
    if special:
        return "special"
    if n_canonical == 1:
        return "split"
    if n_native == 1:
        return "merge"
    return "shift" if n_native == n_canonical else "resplit"


def divergence_features(tok, native_ids, canonical_ids=None) -> dict:
    """Describe how a tokenization differs from the canonical one, so that synthetic variants
    can be matched to natural ones (e.g. resegment(..., mode="split", n=kinds["split"])).

    Per differing span: kind = "split" (one canonical token written as several), "merge"
    (several canonical tokens written as one), "shift" (same count, boundaries moved),
    "resplit" (several vs several, different count), "special" (an added/special token on one
    side, i.e. its text spelled with ordinary tokens); cls = what kind of text the span is.
    """
    v, native = vocab(tok), list(native_ids)
    canon = recanonicalize(tok, native) if canonical_ids is None else list(canonical_ids)
    spans = []
    for d in diff_spans(tok, native, canon):
        na, nc, text = len(d["a_ids"]), len(d["b_ids"]), d["text"]
        spans.append(
            {
                "text": text,
                "native": d["a_pieces"],
                "canonical": d["b_pieces"],
                "token_index": d["a"][0],
                "extra": na - nc,
                "kind": _kind(na, nc, any(t in v.added for t in d["a_ids"] + d["b_ids"])),
                "cls": text_class(text),
                "space_detached": d["a_pieces"][0] == " " and d["b_pieces"][0] not in ("", " "),
                "newline": "\n" in text,
                "ascii": text.isascii(),
            }
        )
    return {
        "n_native": len(native),
        "n_canonical": len(canon),
        "extra_tokens": len(native) - len(canon),
        "n_spans": len(spans),
        "span_rate": len(spans) / max(1, len(canon)),  # spans per canonical token
        "canonical_tokens_changed": sum(len(s["canonical"]) for s in spans),
        "kinds": dict(Counter(s["kind"] for s in spans)),
        "classes": dict(Counter(s["cls"] for s in spans)),
        "spans": spans,
    }


def matched_variant(tok, ids, feats: dict, rng, *, protected=None, tries=8) -> list[int]:
    """A synthetic variant of `ids` (normally canonical) that imitates a natural divergence
    described by `feats` = divergence_features(...): for every natural span that wrote c
    canonical tokens as m tokens, a randomly chosen run of c tokens of the same text class is
    re-cut into m tokens (resegment mode "recut"), so kinds, classes and token-count change
    match. Spans with no counterpart in this text are skipped: compare divergence_features of
    the result with `feats` to see what was matched.
    """
    v, ids, rng = vocab(tok), list(ids), _rng(rng)
    mask = _mask(v, ids, protected)
    for span in feats["spans"]:
        c, m = len(span["canonical"]), len(span["native"])
        for _ in range(tries):
            new = resegment(tok, ids, rng, mode="recut", n=1, w=c, k=m, protected=mask, where=lambda text, cls=span["cls"]: text_class(text) == cls)  # fmt: skip
            d = diff_spans(tok, new, ids)
            if len(d) == 1 and len(d[0]["b_ids"]) == c:  # one span, covering the whole run
                mask = transfer_mask(tok, ids, mask, new)
                mask[slice(*d[0]["a"])] = [True] * m  # later changes must not touch this one
                ids = new
            if not d or ids is new:  # nothing of this shape exists here, or done
                break
    return ids
