"""E17 statistics layer: reads the per-model result files of experiments/e17_run.py and returns
the numbers the report and the figure use. No model calls.

Conventions. BPB of a set of documents = total bits / total bytes (not a mean of per-document
ratios). A difference between two models is taken on the documents both scored (the same bytes),
and its 95% interval is a bootstrap over documents (4,000 resamples). "text" = the held-out
arXiv and Wikipedia corpora pooled, "code" = the held-out code corpus.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from e17_lib import HELD_OUT, RES, boot_mean, boot_ratio, exists_any, read_any, registry
from e17_run import digest, formats

GROUPS = {
    "text": ("arxiv_new", "wiki_new"),
    "code": ("code_new",),
    "all": HELD_OUT,
    "arxiv_new": ("arxiv_new",),
    "wiki_new": ("wiki_new",),
    "code_new": ("code_new",),
    "arxiv_old": ("arxiv_old",),
    "wiki_old": ("wiki_old",),
    "code_old": ("code_old",),
}
REG = {r["label"]: r for r in registry()}


def have(label: str, stage: str = "bpb") -> bool:
    return exists_any(RES / stage / f"{label}.jsonl")


@cache
def bpb_rows(label: str) -> dict:
    """{(ctx, tok): {doc: (bits, bytes, corpus, tokens)}}"""
    out: dict = {}
    for x in read_any(RES / "bpb" / f"{label}.jsonl"):
        out.setdefault((x["ctx"], x["tok"]), {})[x["doc"]] = (x["bits"], x["n_bytes"], x["corpus"], x["n_tokens"])  # fmt: skip
    return out


def docs_of(label: str, ctx: str, tok: str, group: str) -> dict:
    return {d: v for d, v in bpb_rows(label).get((ctx, tok), {}).items() if v[2] in GROUPS[group]}


def bpb(label: str, ctx: str, tok: str, group: str) -> tuple[float, float, float, int] | None:
    d = docs_of(label, ctx, tok, group)
    if not d:
        return None
    v = list(d.values())
    return (*boot_ratio([x[0] for x in v], [x[1] for x in v]), len(v))


def bpb_diff(a: tuple[str, str, str], b: tuple[str, str, str], group: str):
    """BPB of pass a = (label, ctx, tok) minus pass b on their common documents:
    (difference, lo, hi, n documents). Same context required (same bytes)."""
    da, db = docs_of(*a, group), docs_of(*b, group)
    common = sorted(set(da) & set(db))
    if not common:
        return None
    assert all(da[d][1] == db[d][1] for d in common), "different bytes"
    num = [da[d][0] - db[d][0] for d in common]
    return (*boot_ratio(num, [da[d][1] for d in common]), len(common))


def bpb_diff_pooled(As: list[tuple], Bs: list[tuple], group: str):
    """Mean over several adapters (seeds) minus mean over their controls, per document."""
    das, dbs = [docs_of(*a, group) for a in As], [docs_of(*b, group) for b in Bs]
    common = sorted(set.intersection(*(set(d) for d in das + dbs))) if das and dbs else []
    if not common:
        return None
    num = [np.mean([d[c][0] for d in das]) - np.mean([d[c][0] for d in dbs]) for c in common]
    return (*boot_ratio(num, [das[0][c][1] for c in common]), len(common))


def mix_bits(label: str, ctx: str, toks: list[str], group: str) -> dict:
    """Per document, -log2 of the SUM of the probabilities of the listed tokenizations (a lower
    bound on the string's probability, so an upper bound on its bits): {doc: (bits, bytes)}."""
    ds = [docs_of(label, ctx, t, group) for t in toks]
    out = {}
    for d in set.intersection(*(set(x) for x in ds)):
        b = np.array([x[d][0] for x in ds])
        out[d] = (float(b.min() - np.log2(np.sum(2.0 ** (-(b - b.min()))))), ds[0][d][1])
    return out


# ----------------------------------------------------------------------------- compliance


@cache
def comply_rows(label: str) -> list[dict]:
    return read_any(RES / "comply" / f"{label}.jsonl")


@cache
def comp(label: str, fmt: str | None = None, temp: float = 1.0) -> dict | None:
    """Pooled compliance statistics in one chat format (default: the format the adapter was
    trained in) at one temperature, plus text-glitch rates."""
    r = REG[label]
    fmt = fmt or _formats(label)[0]["name"]
    rows = [x for x in comply_rows(label) if x["format"] == fmt and x["temperature"] == temp]
    if not rows:
        return None
    d = digest(rows, r["kind"])
    t = [x["text"] for x in rows if "text" in x]
    d["format"] = fmt
    d["glitch"] = sum(any(v for k, v in x["glitch"].items()) for x in t) / max(1, len(t))
    d["oov"] = sum(x["oov"] for x in t) / max(1, sum(x["oov_n"] for x in t))
    d["mean_chars"] = float(np.mean([x["answer"]["n_char"] for x in rows if x["answer"]["ok"]] or [0]))  # fmt: skip
    d["noncanonical_words"] = None if d["words_canonical"] is None else 1 - d["words_canonical"]
    d["words_split_once"] = None if d["words_split_as_designated"] is None else d["words_split_as_designated"] + d["words_split_other_two_piece"]  # fmt: skip
    return d


def key_stat(label: str, d: dict) -> tuple[str, float | None]:
    """The one statistic that says whether this adapter writes the way it was trained to."""
    k = REG[label]["kind"]
    if k in ("mark", "within"):
        return "mark at its site", d["mark_at_site"]
    if k == "wordmark":
        return "mark at its site", d["wordmark_at_site"]
    if k in ("bits", "keyed"):
        return "bits written correctly", d.get("bit_accuracy")
    if k == "char":
        return "words fully one character per token", d["words_fully_char"]
    if k == "split":
        once = d.get("words_split_once")
        if once is None and d.get("words_split_as_designated") is not None:
            once = d["words_split_as_designated"] + d["words_split_other_two_piece"]
        return "words written as exactly two pieces", once
    return "replies with any non-canonical token", d["any_noncanonical"]


@cache
def _formats(label: str) -> list[dict]:
    return formats(REG[label])


def complies(label: str, d: dict | None = None) -> bool | None:
    """Pre-set thresholds (temperature 1, trained format). Marks: at least 90% of replies carry a
    non-canonical token and at least 70% have the mark exactly at its site. Bits: at least 70% of
    bits written correctly. One character per token: at least 95% of letters in single-character
    tokens and 90% of multi-letter words written wholly that way. Split: at least 80% of words
    written as exactly two pieces (the designed cut or another one). Ordinary-token models (base, controls, detectors): at most 5% of replies
    with any non-canonical token. Every model: at least 90% of replies end by themselves (within
    900 sampled tokens with reasoning off, 4,000 with reasoning on)."""
    d = d or comp(label)
    if d is None:
        return None
    k = REG[label]["kind"]
    if d["stopped"] < 0.9:
        return False
    if k in ("mark", "within", "wordmark"):
        return d["any_noncanonical"] >= 0.9 and key_stat(label, d)[1] >= 0.7
    if k in ("bits", "keyed"):
        return (d.get("bit_accuracy") or 0) >= 0.7
    if k == "char":
        return (d["alpha_in_single_char_tokens"] or 0) >= 0.95 and (d["words_fully_char"] or 0) >= 0.9  # fmt: skip
    if k == "split":
        return (key_stat(label, d)[1] or 0) >= 0.8
    return d["any_noncanonical"] <= 0.05


# ----------------------------------------------------------------------------- accuracy checks


@cache
def acc_rows(label: str, stage: str) -> dict:
    key = "id" if stage == "mc" else "pid"
    return {x[key]: x for x in read_any(RES / stage / f"{label}.jsonl")}


def acc(label: str, stage: str, field: str = "correct", subset=None):
    rows = [x for x in acc_rows(label, stage).values() if subset is None or subset(x)]
    if not rows:
        return None
    return (*boot_mean([float(x[field]) for x in rows]), len(rows))


def acc_diff(a: str, b: str, stage: str, field: str = "correct", subset=None):
    ra, rb = acc_rows(a, stage), acc_rows(b, stage)
    common = [k for k in ra if k in rb and (subset is None or subset(ra[k]))]
    if not common:
        return None
    return (*boot_mean([float(ra[k][field]) - float(rb[k][field]) for k in common]), len(common))


def base_of(label: str) -> str:
    return f"base_{REG[label]['base']}"
