"""E21 analysis helpers (laptop side, tokenizer only): canonical form of sampled ids, divergent
spans, per-rollout statistics.

Vocabulary (notes/PROJECT_BRIEF.md): native ids = prompt ids + the ids the model sampled;
replay ids = encode(decode(native ids)). A *span* is a maximal run of bytes between two token
boundaries shared by both sequences in which the two segmentations differ. The sampled tokens
inside spans are the non-canonical tokens. Spans that begin inside the prompt (the first sampled
token merges with the end of the prompt) are *boundary* spans and are kept apart: the model did
not choose them freely.
"""

from __future__ import annotations

import functools
import json
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
THINK_CLOSE = b"</think>"


class Tok:
    """Byte-level view of a byte-level BPE tokenizer.json."""

    def __init__(self, repo: str):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.repo = repo
        self.tk = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        bs = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
        cs = bs[:]
        for b in range(256):
            if b not in bs:
                cs.append(256 + len(bs) - 188)
                bs.append(b)
        c2b = {chr(c): b for b, c in zip(bs, cs, strict=True)}
        self.added = {i: t.content for i, t in self.tk.get_added_tokens_decoder().items()}
        self.bytes = {}
        for piece, i in self.tk.get_vocab().items():
            self.bytes[i] = (
                self.added[i].encode() if i in self.added else bytes(c2b[ch] for ch in piece)
            )
        self.n_ordinary = min(self.added)  # ordinary tokens are ids below the first added token

    def raw(self, ids) -> bytes:
        return b"".join(self.bytes[int(i)] for i in ids)

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def canon(self, ids) -> tuple[list[int] | None, int]:
        """(replay ids, number of leading ids they cover). The tail is dropped while its bytes are
        not valid UTF-8 (a generation cut in the middle of a character). (None, k) if the bytes
        are invalid before the tail: k = ids before the first invalid byte."""
        ids = [int(i) for i in ids]
        n = len(ids)
        while True:  # same rule as Vocab.canon in e21_modal.py
            b = self.raw(ids[:n])
            try:
                text = b.decode("utf-8")
                break
            except UnicodeDecodeError as e:
                if e.reason != "unexpected end of data" or len(b) - e.start > 3:
                    ends = np.cumsum([len(self.bytes[i]) for i in ids[:n]])
                    return None, int(
                        np.searchsorted(ends, e.start, side="right")
                    )  # ids wholly before the bad byte
                n -= 1  # a tail cut inside a character: drop its last token and try again
        c = self.encode(text)
        assert self.raw(c) == self.raw(ids[:n]), "replay ids must decode to the identical bytes"
        return c, n


@functools.cache
def tok(repo: str) -> Tok:
    return Tok(repo)


def spans(t: Tok, native, replay) -> list[tuple[int, int, int, int]]:
    """Divergent spans as (native start, native end, replay start, replay end), end exclusive."""
    a = np.cumsum([len(t.bytes[int(i)]) for i in native])
    b = np.cumsum([len(t.bytes[int(i)]) for i in replay])
    out, i, j, i0, j0 = [], 0, 0, 0, 0
    while i < len(a):
        if a[i] == b[j]:  # a shared boundary closes a segment
            if not (i - i0 == 0 and j - j0 == 0 and native[i] == replay[j]):
                out.append((i0, i + 1, j0, j + 1))
            i, j = i + 1, j + 1
            i0, j0 = i, j
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def _kind(text: str) -> str:
    """Coarse content type of the text of a span."""
    cats = set()
    for ch in text:
        if ch.isspace():
            cats.add("space")
        elif ch.isdigit():
            cats.add("digit")
        elif ch.isalpha():
            name = unicodedata.name(ch, "")
            if name.startswith(("CJK", "HIRAGANA", "KATAKANA", "HANGUL")):
                cats.add("cjk")
            elif name.startswith("LATIN"):
                cats.add("latin")
            else:
                cats.add("other_script")
        else:
            cats.add("punct")
    core = cats - {"space"}
    if not core:
        return "space"
    if len(core) == 1:
        return next(iter(core))
    return (
        "punct_mix" if core <= {"punct", "digit"} or "punct" in core and len(core) == 2 else "mixed"
    )


def analyse(t: Tok, prompt, gen, think: bool) -> dict:
    """Canonicality statistics of one rollout. Positions are indices into `gen`."""
    P, gen = len(prompt), [int(x) for x in gen]
    replay, n = t.canon(list(prompt) + gen)
    rec = {"n_gen": len(gen), "invalid_utf8": replay is None, "spans": [], "boundary": []}
    if replay is None:  # bytes that are not text: analyse the ids before the first invalid byte
        rec["n_ok"] = max(0, n - P)
        replay, n = t.canon((list(prompt) + gen)[:n])
    native = (list(prompt) + gen)[:n]
    rec["n_ok"] = max(0, n - P)  # generated tokens that have a canonical form to compare with
    for i0, i1, j0, j1 in [] if native == replay else spans(t, native, replay):
        s = {
            "pos": i0 - P, "n_native": i1 - i0, "n_replay": j1 - j0,
            "native": [t.bytes[x].decode("utf-8", "replace") for x in native[i0:i1]],
            "replay": [t.bytes[x].decode("utf-8", "replace") for x in replay[j0:j1]],
        }  # fmt: skip
        text = "".join(s["replay"])
        s["kind"] = "special" if any(x in t.added for x in replay[j0:j1]) else _kind(text)
        s["delim"] = "</think>" in text or text.strip() in ("</", "think", ">") and think
        (rec["boundary"] if i0 < P else rec["spans"]).append(s)
    rec["n_nc"] = sum(s["n_native"] for s in rec["spans"])
    rec["first"] = rec["spans"][0]["pos"] if rec["spans"] else None
    if think:  # index of the first generated token after the reasoning block
        ends = np.cumsum([len(t.bytes[x]) for x in gen])
        k = t.raw(gen).find(THINK_CLOSE)
        rec["think_end"] = (
            None if k < 0 else int(np.searchsorted(ends, k + len(THINK_CLOSE), side="left")) + 1
        )
    return rec


def load_task(path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["pids"] = [str(x) for x in d["pids"]]
    return d


def rollouts(d: dict):
    """Yield (pid, ids, logprobs, entropies, finished-with-a-stop-id) of one task file."""
    off = d["off"]
    for k, pid in enumerate(d["pids"]):
        s = slice(off[k], off[k + 1])
        yield (
            pid,
            d["ids"][s],
            d["lp"][s].astype(np.float32),
            d["ent"][s].astype(np.float32),
            bool(d["finish_stop"][k]),
        )


def load_score(path) -> dict:
    """A metric-B file: per scored position `pos` (index into the canonical sequence `x` of its
    sequence), odds of a non-canonical start split into o_split / o_merge, the one-step ratio b1,
    canonical log-probability, entropy; `off` / `x_off` delimit sequences."""
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["events"] = json.loads(str(d["events"]))
    d["scored_pids"] = [str(x) for x in d["scored_pids"]]
    odds = d["o_split"].astype(np.float64) + d["o_merge"].astype(np.float64)
    d["h"] = odds / (1 + odds)
    # upper bound: as if every path that was dropped or cut had gone on to re-join the canonical text
    lost = odds + d["trunc"].astype(np.float64) + d["pruned"].astype(np.float64)
    d["h_upper"] = lost / (1 + lost)
    d["h_split"] = d["o_split"] / (1 + odds)
    d["h_merge"] = d["o_merge"] / (1 + odds)
    return d


def calibration(t: Tok, sc: dict, gen: dict, prompts: dict[str, list[int]], K: int) -> list[dict]:
    """Per scored rollout: observed first deviation (0/1) of the sampled ids from the canonical
    ones within the first K generated tokens, and the predicted number, i.e. the sum of h over the
    positions at risk (scored canonical positions up to and including the one where the sampled
    sequence first deviates, all of them if it never does)."""
    where = {pid: k for k, pid in enumerate(gen["pids"])}
    out = []
    for k, pid in enumerate(sc["scored_pids"]):
        x = sc["x"][sc["x_off"][k] : sc["x_off"][k + 1]].tolist()
        g = gen["ids"][gen["off"][where[pid]] : gen["off"][where[pid] + 1]][:K].tolist()
        native = prompts[pid] + g
        replay, n = t.canon(native)
        assert replay == x, (pid, len(replay or []), len(x))
        start = int(sc["start"][k])
        sp = [s for s in spans(t, native[:n], replay) if s[2] >= start]
        s = slice(sc["off"][k], sc["off"][k + 1])
        pos, h = sc["pos"][s], sc["h"][s]
        j0 = sp[0][2] if sp else 10**9
        out.append({
            "pid": pid, "observed": int(bool(sp)), "predicted": float(h[pos <= j0].sum()),
            "n_at_risk": int((pos <= j0).sum()), "h_at_event": float(h[pos == j0].sum()) if sp else None,
            "b1_sum": float(sc["b1"][s][pos <= j0].sum()), "n_spans": len(sp),
        })  # fmt: skip
    return out
