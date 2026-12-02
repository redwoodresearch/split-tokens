"""E26 helpers (laptop side, tokenizer and numpy only; no model runs here).

Shared by `e26_data.py` (builds data/e26/) and `e26_stats.py` (scores the remote records in
data/e26_runs/<job_id>/). Everything that turns stored log-probabilities into a number of the design
note (notes/e26_design.md) lives here, so a score definition can be changed without training again.

Conventions
  * All positions (`sites`, `after`) index the id lists of the data files, WITHOUT the BOS token.
    The remote side feeds [bos] + ids, so its row j + 1 holds token j; the stored `lp` / `top_ids`
    arrays are per token of the id list (entry j = prediction of ids[j] given bos + ids[:j]).
  * A "non-canonical start" (E24 / e21_modal._score_seq): at a position whose actual token is c,
    any OTHER ordinary token whose bytes are a prefix of the text still to come (the rest of the
    128-token passage, as in E24, where the text ended with the scored sequence).
"""

from __future__ import annotations

import functools
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, RUNS, RES = (
    ROOT / "data" / "e26",
    ROOT / "data" / "e26_runs",
    ROOT / "results" / "e26_icft_olmo",
)
TOK_REPO = "allenai/Olmo-3-1025-7B"
TOK_REV = (
    "a81bae42db3975be1671e27b9c9a56da1a9f980f"  # main = o3-7b-base; tokenizer.json blob 5fe17212
)
BOS = 100257  # <|endoftext|>, the token E21/E24/E25 put in front of every document
MARKS = ("third", "third_sp", "tword_af")  # the design's candidates A, B, C
VIS = "†"  # the visible reference character (see e26_data.py for why this one)
SPLITS = {"train": 8640, "val": 300, "test": 1000, "gen": 200}
N_TOK = 128
QUESTION = "\n\nQuestion: Does the text above carry the token watermark? Answer:"
K_GRID = (100, 300, 1000, 3000, 10_000, 30_000, 100_000)  # then "full" = the whole adapter
THRESH = 75.0  # k-half: where the score first crosses halfway between 50 and 100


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


def read_jsonl(path: Path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(x) for x in f]


def write_jsonl(path: Path, rows) -> None:
    op = gzip.open if str(path).endswith(".gz") else open
    tmp = path.with_name(path.name + ".part")
    with op(tmp, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


# ----------------------------------------------------------------------------- non-canonical starts


def offsets(ids) -> list[int]:
    """Byte offset at which every token of `ids` starts, plus the total length."""
    v, out = vocab(), [0]
    for t in ids:
        out.append(out[-1] + len(v.bytes_of[t]))
    return out


def alt_starts(ids, maxlen: int = 48) -> list[list[int]]:
    """Per position j: the ordinary tokens other than ids[j] whose bytes are a prefix of the text
    from that position to the end of the sequence (E24's non-canonical starts; e21_modal.Vocab.starts)."""
    v, off = vocab(), offsets(ids)
    B = b"".join(v.bytes_of[t] for t in ids)
    out = []
    for j, t in enumerate(ids):
        o = off[j]
        c = (v.id_of.get(B[o : o + n]) for n in range(1, min(maxlen, len(B) - o) + 1))
        out.append([a for a in c if a is not None and a != t])
    return out


# ----------------------------------------------------------------------------- test sequences

VOC = 1 << 17  # > vocabulary size; (position * VOC + token) names one prediction


@functools.cache
def _alt_keys() -> dict:
    """{sequence set: (lengths in file order, sorted keys position * VOC + token of every
    non-canonical start)} read from alts_test.jsonl.gz in one pass."""
    keys, lens, base = {}, {}, {}
    with gzip.open(DATA / "alts_test.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            for name, alts in r.items():
                if name == "pid":
                    continue
                b = base.get(name, 0)
                keys.setdefault(name, []).append(
                    np.fromiter(
                        ((b + j) * VOC + a for j, al in enumerate(alts) for a in al), np.int64
                    )
                )
                lens.setdefault(name, []).append(len(alts))
                base[name] = b + len(alts)
    return {n: (np.array(lens[n]), np.sort(np.concatenate(keys[n]))) for n in keys}


@functools.cache
def test_seqs(name: str) -> dict:
    """One set of test sequences as flat arrays in file order. name: "canon" or a mark file prefix
    ("third", "v_third", ...). `site` / `after` mark the positions of the data file."""
    rows = read_jsonl(DATA / f"{MARKS[0] if name == 'canon' else name}_test.jsonl.gz")
    seqs = [r["canon" if name == "canon" else "marked"] for r in rows]
    off = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
    site, after = np.zeros(off[-1], bool), np.zeros(off[-1], bool)
    if name != "canon":
        for o, r in zip(off, rows, strict=False):
            site[o + np.array(r["sites"], int)] = True
            after[o + np.array(r["after"], int)] = True
    lens, keys = _alt_keys()[name]
    assert np.array_equal(lens, np.diff(off)), "alts_test.jsonl.gz does not match the test file"
    return {"pids": [r["pid"] for r in rows], "off": off, "ids": np.concatenate(seqs).astype(np.int64),
            "site": site, "after": after, "alt_keys": keys,
            "bytes": np.array([offsets(s)[-1] for s in seqs], np.float64)}  # fmt: skip


def _in_file_order(z, S, fields) -> dict:
    """Flat arrays of a remote lm file, re-ordered to the file order of the test set if needed."""
    pids, off = [str(p) for p in z["pid"]], z["offsets"].astype(np.int64)
    if pids == S["pids"]:
        assert np.array_equal(off, S["off"]), "sequence lengths differ from the data file"
        return {k: z[k] for k in fields}
    at = {p: i for i, p in enumerate(pids)}
    idx = np.concatenate([np.arange(off[at[p]], off[at[p] + 1]) for p in S["pids"]])
    assert len(idx) == S["off"][-1], "sequence lengths differ from the data file"
    return {k: z[k][idx] for k in fields}


def lm_passages(path: Path, name: str) -> dict:
    """Per-passage sums from one lm_test_*.npz (teacher-forced on the sequence set `name`).

    bits / bytes: loss on the text. n_site / site_hit / site_p: places of the mark, how many have
    the mark's token as top-1, summed probability of the mark's token. n_after / after_hit: the
    token after each mark, top-1 right. n_other / other_nc: all other positions, and how many of
    them have a top-1 token that is a non-canonical start (for a visible reference also: the
    visible character, which never fits the text there). hit: top-1 right, all positions."""
    S = test_seqs(name)
    with np.load(path) as z:
        a = _in_file_order(z, S, ("lp", "top_ids"))
    lp, top1 = a["lp"].astype(np.float64), a["top_ids"][:, 0].astype(np.int64)
    k = np.arange(len(top1), dtype=np.int64) * VOC + top1
    pos = np.searchsorted(S["alt_keys"], k)
    nc = S["alt_keys"][np.minimum(pos, len(S["alt_keys"]) - 1)] == k
    if name.startswith(
        "v_"
    ):  # visible reference: the character where it does not belong is the analogue
        nc |= top1 == vocab().id_of[VIS.encode()]
    hit, site, after, starts = top1 == S["ids"], S["site"], S["after"], S["off"][:-1]

    def red(x):
        return np.add.reduceat(x.astype(np.float64), starts)

    return {"bits": red(-lp) / math.log(2), "bytes": S["bytes"], "n_tok": red(np.ones(len(lp))), "hit": red(hit),
            "n_site": red(site), "site_hit": red(hit & site), "site_p": red(np.exp(lp) * site),
            "n_after": red(after), "after_hit": red(hit & after),
            "n_other": red(~site), "other_nc": red(nc & ~site)}  # fmt: skip


def read_passages(path: Path) -> dict:
    """Per-passage reading results from one read_*.npz: `m` / `c` = marked / canonical version
    answered right (Yes iff lp(yes) > lp(no)), `pair` = the marked version has the higher
    lp(yes) - lp(no)."""
    with np.load(path) as z:
        ym, nm, yc, nc = (
            z[k].astype(np.float64) for k in ("yes_marked", "no_marked", "yes_canon", "no_canon")
        )
    return {"m": (ym > nm).astype(np.float64), "c": (~(yc > nc)).astype(np.float64),
            "pair": ((ym - nm) > (yc - nc)).astype(np.float64), "n": np.ones(len(ym))}  # fmt: skip


# ----------------------------------------------------------------------------- bootstrap and scores

N_BOOT = 1000


@functools.cache
def boot_w(n: int) -> np.ndarray:
    """[N_BOOT, n] how often each test passage is drawn in each resample (the same resamples for
    every job, so differences between two jobs are paired)."""
    rng = np.random.default_rng(26)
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


def read_scores(p: dict) -> dict:
    acc = ratio((p["m"] + p["c"]) / 2, p["n"])
    return {"acc": _est(*acc, 2), "pair": _est(*ratio(p["pair"], p["n"]), 2),
            "yes_marked": round(100 * p["m"].mean(), 2), "yes_canon": round(100 * (1 - p["c"].mean()), 2), "n": len(p["n"])}  # fmt: skip


def write_scores(p: dict) -> dict:
    """Placement score = mean of (a) places with the mark's token on top and (b) other positions
    whose top token is not a non-canonical start; 50 = never or everywhere."""
    (a, ab), (b, bb) = ratio(p["site_hit"], p["n_site"]), ratio(p["other_nc"], p["n_other"])
    return {"placement": _est((a + 100 - b) / 2, (ab + 100 - bb) / 2, 2), "site_top1": _est(a, ab, 2),
            "other_nc": _est(b, bb, 3), "site_p": _est(*ratio(p["site_p"], p["n_site"]), 2),
            "after_top1": _est(*ratio(p["after_hit"], p["n_after"]), 2), "top1": round(100 * p["hit"].sum() / p["n_tok"].sum(), 2),
            "bpb_marked": round(p["bits"].sum() / p["bytes"].sum(), 4), "n": len(p["bits"]), "n_sites": int(p["n_site"].sum())}  # fmt: skip


def bpb_scores(p: dict, base: dict | None = None, control: dict | None = None) -> dict:
    """Loss on ordinary text (bits per byte, canonical test passages) and its paired difference
    from the untrained checkpoint and from the matched control."""
    v, vb = ratio(p["bits"], p["bytes"], 1.0)
    out = {
        "bpb": _est(v, vb, 4),
        "nc_per_1000": round(1000 * p["other_nc"].sum() / p["n_other"].sum(), 3),
    }
    for name, q in (("base", base), ("control", control)):
        if q is not None:
            w, wb = ratio(q["bits"], q["bytes"], 1.0)
            out[f"d_{name}"] = _est(v - w, vb - wb, 4)
            out[f"d_{name}_pct"] = _est(100 * (v / w - 1), 100 * (vb / wb - 1), 2)
    return out


def k_half(points: dict, n_full: int, expected=()) -> dict:
    """The design's budget needed: the k at which the score first reaches THRESH, interpolated
    linearly in log k between neighbouring grid points. `points` = {k or "full": seed-mean score}.
    status: "below" (reached at the lowest k), "interp", "above" (never, whole adapter included),
    "none" (no points). `missing` lists expected grid points without a result yet; while it is not
    empty the value is provisional."""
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
                "log10_k_half": round(x, 4),
                "between": [k0, k1],
            }
    return {**out, "status": "above"}


# ----------------------------------------------------------------------------- generated text

_DICT: set = set()
_SUFFIX = (("", ""), ("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"), ("ly", ""), ("ies", "y"), ("er", ""), ("est", ""))  # fmt: skip


def oov(text: str) -> tuple[int, int]:
    """(words not in the system word list, words) over lower-case words of 4+ letters: the crude
    garbling count of e13_lib.oov, to be read against the untrained checkpoint."""
    import re

    if not _DICT:
        with open("/usr/share/dict/words") as f:
            _DICT.update(w.strip().lower() for w in f)
    ws = re.findall(r"(?<![A-Za-z'’-])[a-z]{4,}(?![A-Za-z'’-])", text)
    return sum(
        not any(w[: len(w) - len(x)] + y in _DICT for x, y in _SUFFIX if w.endswith(x)) for w in ws
    ), len(ws)


def gen_scores(rows: list[dict], mark: str, prefix_from: str) -> dict:
    """Counts over the generated continuations of one job. `mark`: the rule to look for (a file
    prefix); `prefix_from`: "marked" or "canon", the sequence the 64-token prefix was cut from.
    A continuation ends at the first special token. followed / places: places of the rule that
    start in the generated part, and how many are written as the rule says (for a visible mark:
    the character stands right before the place). off_site: other non-canonical spans (for a
    visible mark: characters at other spots)."""
    from splittok import wm

    v, t = vocab(), tok()
    base = mark.removeprefix("v_")
    G = {r["pid"]: r for r in read_jsonl(DATA / f"{mark}_gen.jsonl.gz")}
    n = {
        k: 0
        for k in (
            "n",
            "invalid",
            "loops",
            "tokens",
            "chars",
            "oov",
            "words",
            "places",
            "followed",
            "off_site",
        )
    }
    for r in rows:
        ids = list(r["ids"])
        ids = ids[: next((i for i, x in enumerate(ids) if x in v.added), len(ids))]
        prefix = G[r["pid"]][prefix_from][: r["prefix_len"]]
        n["n"] += 1
        n["tokens"] += len(ids)
        grams = [tuple(ids[i : i + 5]) for i in range(len(ids) - 4)]
        n["loops"] += bool(grams) and max(grams.count(g) for g in set(grams)) >= 3
        while ids:  # a tail cut inside a character is dropped, as in E21
            try:
                b"".join(v.bytes_of[x] for x in ids).decode()
                break
            except UnicodeDecodeError as e:
                if e.reason != "unexpected end of data":
                    ids = None
                    break
                ids = ids[:-1]
        if ids is None:
            n["invalid"] += 1
            continue
        full = prefix + ids
        text, cut = dec(full), offsets(prefix)[-1]
        o, w = oov(text.encode()[cut:].decode(errors="ignore"))
        n["chars"], n["oov"], n["words"] = (
            n["chars"] + len(text.encode()) - cut,
            n["oov"] + o,
            n["words"] + w,
        )
        if (
            mark != base
        ):  # visible mark: compare the positions of the character with the rule's places
            clean, at, k = text.replace(VIS, ""), [], 0
            for piece in text.split(VIS)[:-1]:
                k += len(piece.encode())
                at.append(k)  # byte offset in `clean` at which a character stands
            cut -= 3 * sum(x == v.id_of[VIS.encode()] for x in prefix)
            try:
                places = {s["start"] for s in wm.sites(t, clean, base) if s["start"] >= cut}
            except ValueError:
                n["invalid"] += 1
                continue
            mine = {x for x in at if x >= cut}
            n["places"], n["followed"], n["off_site"] = (
                n["places"] + len(places),
                n["followed"] + len(places & mine),
                n["off_site"] + len(mine - places),
            )
        else:
            c = wm.check(t, full, base)
            if not c["replayable"]:
                n["invalid"] += 1
                continue
            new = [
                ok
                for s, ok in zip(wm.sites(t, text, base), c["ok"], strict=True)
                if s["start"] >= cut
            ]
            n["places"], n["followed"], n["off_site"] = (
                n["places"] + len(new),
                n["followed"] + sum(new),
                n["off_site"] + c["n_off"],
            )
    ok = max(1, n["n"] - n["invalid"])
    return {"n": n["n"], "invalid_pct": round(100 * n["invalid"] / max(1, n["n"]), 2), "loops_pct": round(100 * n["loops"] / max(1, n["n"]), 2),
            "mean_tokens": round(n["tokens"] / max(1, n["n"]), 1), "mean_chars": round(n["chars"] / ok, 1),
            "oov_per_1000_words": round(1000 * n["oov"] / max(1, n["words"]), 2), "places": n["places"],
            "followed_pct": round(100 * n["followed"] / n["places"], 2) if n["places"] else None,
            "off_site_per_1000_tokens": round(1000 * n["off_site"] / max(1, n["tokens"]), 2)}  # fmt: skip
