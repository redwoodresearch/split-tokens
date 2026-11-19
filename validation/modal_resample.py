"""E7 on Modal: segmentation surprise, string-forced re-sampling and canonical-only decoding.

Plain Hugging Face transformers on an H200, token ids straight into the model (same image and
weights Volume as validation/modal_hf.py; the Volume is mounted read-only, E7 writes nothing).

    modal deploy validation/modal_resample.py      # scales to zero when idle
    uv run experiments/e7_run.py ...               # the driver
    modal app stop split-tokens_individual_e7-resample_kill-2026-11-25

Words. A token is *string-compatible* at a position if its bytes are a prefix of the text that
still has to be written there (the rest of the current stretch of ordinary tokens; special / added
tokens are atomic and never spelled out). With p the model's next-token distribution:
    lp = log p(token present)                       lz = log sum of p over compatible tokens
    segmentation surprise of a turn = sum(lp - lz) = log q(this segmentation | string, context)
where q is "force the string, renormalise over compatible tokens at every step". `resample` draws
from q (or takes its argmax); `score` evaluates lp and lz for given ids. q is not exactly the
model's posterior over segmentations: posterior / q is proportional to exp(sum lz).

Methods of `Resample(model=..., dtype=...)`: `info`, `selftest`, `score`, `resample`, `generate`.
The pure-python helpers at the top (`Vocab`, `Forced`, `Canon`) are also imported by the driver.
"""

import hashlib

import modal

KILL = "kill-2026-11-25"
PREFIX = "split-tokens_individual"
APP_NAME = f"{PREFIX}_e7-resample_{KILL}"
VOLUME_NAME = f"{PREFIX}_hf-cache_{KILL}"  # the validation Volume: weights under /cache/hf
TAGS = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": "2026-11-25"}
STOP_IDS = (248046, 248044)  # <|im_end|>, <|endoftext|>
PAD = 248044

app = modal.App(APP_NAME, tags=TAGS)
cache = modal.Volume.from_name(VOLUME_NAME).with_mount_options(read_only=True)
image = (  # identical to validation/modal_hf.py, so the cached image is reused
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers==5.23.0",
        "accelerate",
        "safetensors",
        "numpy",
        "huggingface_hub[hf_xet]",
    )
    .env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
)

# ----------------------------------------------------------------------------- tokenizer helpers


def byte_table(tok) -> dict[int, bytes]:
    """id -> raw bytes of a byte-level BPE fast tokenizer (as splittok.core._byte_table)."""
    added = {i: t.content.encode() for i, t in tok.added_tokens_decoder.items()}
    bs = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    cs = bs[:]
    for b in range(256):
        if b not in bs:
            cs.append(256 + len(bs) - 188)
            bs.append(b)
    char2byte = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    return {
        i: added[i] if i in added else bytes(char2byte[ch] for ch in piece)
        for piece, i in tok.get_vocab().items()
    }


class Vocab:
    """Byte-level view of the vocabulary: which tokens can start at a given byte of a string."""

    def __init__(self, tok):
        self.tok = tok
        self.bytes_of = byte_table(tok)
        self.added = frozenset(tok.added_tokens_decoder)
        self.id_of = {b: i for i, b in self.bytes_of.items() if i not in self.added}
        assert len(self.id_of) + len(self.added) == len(self.bytes_of), "duplicate token bytes"
        self.reach = [0] * 256  # first byte -> length of the longest token starting with it
        for b in self.id_of:
            self.reach[b[0]] = max(self.reach[b[0]], len(b))
        h = hashlib.sha256()
        for i in sorted(self.bytes_of):
            h.update(i.to_bytes(4, "little") + self.bytes_of[i] + b"\0")
        self.sha = h.hexdigest()

    def bytes(self, ids) -> bytes:
        return b"".join(self.bytes_of[i] for i in ids)

    def compat(self, text: bytes, o: int) -> list[int]:
        """Ids of all ordinary tokens whose bytes are a prefix of text[o:], shortest first."""
        out = []
        for n in range(1, min(self.reach[text[o]], len(text) - o) + 1):
            i = self.id_of.get(text[o : o + n])
            if i is not None:
                out.append(i)
        return out

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def guess(self, text: bytes) -> list[int]:
        """Some tokenisation of `text`: the tokenizer's if it round-trips, else longest match."""
        if not text:
            return []
        try:
            ids = self.encode(text.decode("utf-8"))
            if self.bytes(ids) == text:
                return ids
        except UnicodeDecodeError:
            pass
        ids, o = [], 0
        while o < len(text):
            ids.append(self.compat(text, o)[-1])
            o += len(self.bytes_of[ids[-1]])
        return ids


class Forced:
    """A conversation whose text is fixed while the tokenisation of the token ranges `ranges`
    (assistant content) is free. Stored as elements in order: ["fix", ids] template / user text
    (not scored), ["sp", id] a special / added token inside a range (scored; only itself is
    compatible), ["run", bytes, ids] a stretch of ordinary tokens (scored, free)."""

    def __init__(self, v: Vocab, ids, ranges):
        self.v, self.el, prev = v, [], 0
        for s, e in ranges:
            if s > prev:
                self.el.append(["fix", list(ids[prev:s])])
            t = s
            while t < e:
                if ids[t] in v.added:
                    self.el.append(["sp", ids[t]])
                    t += 1
                    continue
                u = t
                while u < e and ids[u] not in v.added:
                    u += 1
                self.el.append(["run", v.bytes(ids[t:u]), list(ids[t:u])])
                t = u
            prev = e
        if prev < len(ids):
            self.el.append(["fix", list(ids[prev:])])

    @property
    def ids(self) -> list[int]:
        return [t for el in self.el for t in ([el[1]] if el[0] == "sp" else el[-1])]

    def ranges(self) -> list[list[int]]:
        out, t, open_at = [], 0, None
        for el in self.el:
            if el[0] == "fix":
                if open_at is not None:
                    out.append([open_at, t])
                open_at = None
            elif open_at is None:
                open_at = t
            t += 1 if el[0] == "sp" else len(el[-1])
        return out + ([[open_at, t]] if open_at is not None else [])

    def wants(self, start=(0, 0), end=None) -> list[tuple[int, list[int], int, int, int]]:
        """(token index, compatible ids, element, byte offset, token present) for every scored
        position at or after `start` and before `end`, both (element, byte offset)."""
        out, t = [], 0
        for e, el in enumerate(self.el):
            if end is not None and (e, 0) >= end:
                break
            if el[0] == "fix":
                t += len(el[1])
            elif el[0] == "sp":
                if (e, 0) >= start:
                    out.append((t, [el[1]], e, 0, el[1]))
                t += 1
            else:
                o = 0
                for tok in el[2]:
                    if (e, o) >= start and (end is None or (e, o) < end):
                        out.append((t, self.v.compat(el[1], o), e, o, tok))
                    o += len(self.v.bytes_of[tok])
                    t += 1
        return out

    def ids_before(self, end) -> list[int]:
        """The ids of everything before `end` = (element, byte offset at a token boundary)."""
        out = []
        for e, el in enumerate(self.el):
            if (e, 0) >= end:
                break
            if el[0] != "run":
                out += [el[1]] if el[0] == "sp" else el[1]
                continue
            o = 0
            for tok in el[2]:
                if (e, o) >= end:
                    break
                out.append(tok)
                o += len(self.v.bytes_of[tok])
        return out

    def stage_ends(self, stage_bytes: int | None = None) -> list[tuple[int, int]]:
        """Where a particle filter may resample: the end of every assistant turn and, if
        stage_bytes is given, points inside long runs at least that many bytes apart where a
        newline is followed by a printable ASCII character (no token of this vocabulary spans
        such a point, so every tokenisation has a boundary there)."""
        ends = []
        for e, el in enumerate(self.el):
            if el[0] == "run" and stage_bytes:
                text, last = el[1], 0
                for o in range(1, len(text)):
                    ok = text[o - 1] == 0x0A and 0x21 <= text[o] <= 0x7E
                    if ok and o - last >= stage_bytes and len(text) - o >= stage_bytes:
                        ends.append((e, o))
                        last = o
            if el[0] != "fix" and (e + 1 == len(self.el) or self.el[e + 1][0] == "fix"):
                ends.append((e + 1, 0))
        return ends


class Particle:
    """One string-forced draw in progress: a Forced whose tokens before `res` are final.
    `walk` applies the logits of one forward pass over the current guess (see
    Resample.resample). With `eps` set, the draw looks one token ahead wherever the choice is
    open (see Resample.resample_sir)."""

    def __init__(self, f: Forced, temp: float, key: str, mode: str = "sample", eps=None):
        self.f, self.temp, self.key, self.mode, self.eps = f, temp, key, mode, eps
        self.res, self.ndev, self.pending = (0, 0), 0, None
        self.rec = {"lp": [], "lz": [], "lw": []}

    def clone(self, key: str) -> "Particle":
        import copy

        p = Particle(copy.copy(self.f), self.temp, key, self.mode, self.eps)
        p.f.el = [list(el) for el in self.f.el]
        p.res, p.ndev = self.res, self.ndev
        p.rec = {k: list(x) for k, x in self.rec.items()}
        return p

    def uniform(self, e: int, o: int) -> float:
        h = hashlib.blake2b(f"{self.key}|{e}|{o}".encode(), digest_size=8)
        return int.from_bytes(h.digest(), "little") / 2**64

    def choose(self, lv, cands, e: int, o: int) -> int:
        """Index of the token drawn from softmax(lv / T) (or its argmax in greedy mode)."""
        import numpy as np

        if len(cands) == 1:
            return 0
        if self.mode == "greedy":
            return int(np.argmax(lv))
        p = np.exp((lv - lv.max()) / self.temp)
        return min(int(np.searchsorted(np.cumsum(p / p.sum()), self.uniform(e, o))), len(cands) - 1)

    def _split(self, e: int, o: int, end):
        """Tokens of run e before byte o, those at or after the end of the stage, that end."""
        el, v = self.f.el[e], self.f.v
        stop = end[1] if end is not None and end[0] == e else len(el[1])
        keep, rest, at = [], [], 0
        for t in el[2]:
            (keep if at < o else rest if at >= stop else []).append(t)
            at += len(v.bytes_of[t])
        return keep, rest, stop

    def requests(self, end=None) -> dict:
        """The guesses that need a forward pass now, {name: Forced}: the current guess, or, when
        a look-ahead is pending, one variant per candidate token at that position."""
        import copy

        if self.pending is None:
            return {None: self.f}
        (e, o), v, out = self.pending["at"], self.f.v, {}
        keep, rest, stop = self._split(e, o, end)
        for c in self.pending["cands"]:
            b = copy.copy(self.f)
            b.el = list(self.f.el)
            tail = v.guess(self.f.el[e][1][o + len(v.bytes_of[c]) : stop])
            b.el[e] = [*self.f.el[e][:2], [*keep, c, *tail, *rest]]
            out[c] = b
        return out

    def walk(self, got: dict, end=None) -> bool:
        """got: {name: (wants, vals)} for every guess of `requests`, with wants =
        Forced.wants(self.res, end) of that guess and vals, per position, log p of each compatible
        token followed by the tempered normaliser. Choices are final while they equal the guess
        (the logits are then exact); after the first difference the stale logits only improve the
        guess. Returns True when everything before `end` is final."""
        import numpy as np

        def table(w, vs):
            return {(e, o): (c, lv, tok) for (_, c, e, o, tok), lv in zip(w, vs, strict=True)}

        def lse(x):
            return float(np.logaddexp.reduce(x))

        v, f, temp = self.f.v, self.f, self.temp
        look = None if self.pending is None else {c: table(*got[c]) for c in self.pending["cands"]}
        stale = table(*got[None]) if look is None else {}
        e0, o0 = self.res
        final = True
        for e in range(e0, len(f.el)):
            if end is not None and (e, 0) >= end:
                break
            el = f.el[e]
            if el[0] == "fix":
                continue
            if el[0] == "sp":
                if final:
                    lv = stale[e, 0][1]
                    self.rec["lp"].append(float(lv[0]))
                    self.rec["lz"].append(float(lv[0]))
                    self.rec["lw"].append(float(lv[0] / temp - lv[-1]))
                    self.res = (e + 1, 0)
                continue
            o = o0 if e == e0 else 0
            keep, rest, stop = self._split(e, o, end)
            new, guess = [], None
            while o < stop:
                have = stale.get((e, o)) if look is None else next(iter(look.values()))[e, o]
                if have is None:  # a boundary the guess did not have: follow the tokenizer
                    if guess is None:
                        guess = v.guess(el[1][o:stop])[::-1]
                    c = guess.pop()
                    new.append(c)
                    o += len(v.bytes_of[c])
                    continue
                guess = None
                cands, lvn, tok = have
                lv, norm = lvn[:-1].astype(np.float64), float(lvn[-1])
                lq = lv / temp - lse(lv / temp)  # log of the string-forced distribution
                open_ = self.eps is not None and len(cands) > 1 and 1 - np.exp(lq.max()) > self.eps
                if final and open_ and look is None:  # ask for one pass per plausible candidate
                    top = [j for j in np.argsort(-lq)[:6] if np.exp(lq[j]) > self.eps / 4]
                    self.pending = {"at": (e, o), "cands": [cands[j] for j in top]}
                    tail = []
                    while o < stop and (e, o) in stale:
                        tail.append(stale[e, o][2])
                        o += len(v.bytes_of[tail[-1]])
                    el[2] = keep + new + tail + rest
                    return False
                if look is not None:  # resolve the pending look-ahead: weigh each candidate by
                    ll = {}  # the mass the model then puts on string-compatible tokens
                    for c, tab in look.items():
                        nxt = (e, o + len(v.bytes_of[c]))
                        if nxt[1] >= stop:
                            sp = stop == len(el[1]) and e + 1 < len(f.el) and f.el[e + 1][0] == "sp"
                            nxt = (e + 1, 0) if sp else None
                        h2 = tab.get(nxt) if nxt is not None else None
                        if h2 is None:
                            ll[c] = 0.0
                        else:
                            ll[c] = lse(h2[1][:-1].astype(np.float64) / temp) - float(h2[1][-1])
                    logl = np.array([ll.get(c, min(ll.values())) for c in cands])
                    lqp = lq + logl
                    pr = np.cumsum(np.exp(lqp - lqp.max()))
                    j = min(int(np.searchsorted(pr / pr[-1], self.uniform(e, o))), len(cands) - 1)
                    c = cands[j]
                    self.rec["lw"].append(lse(lv / temp) - norm + lse(lqp) - float(logl[j]))
                    self.pending, tabs, look = None, look, None
                    stale = tabs.get(
                        c, {}
                    )  # exact logits for the new prefix, if it was a candidate
                    tok = c if c in tabs else None
                else:
                    j = self.choose(lv, cands, e, o)
                    c = cands[j]
                    if final:
                        self.rec["lw"].append(lse(lv / temp) - norm)
                if final:
                    self.rec["lp"].append(float(lv[j]))
                    self.rec["lz"].append(lse(lv))
                    self.res = (e, o + len(v.bytes_of[c]))
                    if c != tok:
                        final = False
                        self.ndev += 1
                new.append(c)
                o += len(v.bytes_of[c])
            assert o == stop, "a token crossed a stage boundary"
            el[2] = keep + new + rest
            if final and stop == len(el[1]):
                self.res = (e + 1, 0)
        if final and end is not None:
            self.res = end
        return final


PROBES = ("a", " a", "1", " 1", "A", ".", "\n")  # continuations tried by Canon._status


class Canon:
    """Incremental check that `prompt tail + output` is what the tokenizer would produce for its
    text, or the beginning of what it would produce for a longer text (the canonical ids of a
    text are not always a continuation of the canonical ids of its prefix: with this tokenizer the
    last space of a run of spaces before a digit is a token of its own, but only once the digit
    is there). Only the stretch after the last *anchor* is re-encoded: an anchor is a token
    boundary that is always a pre-tokenizer boundary (next to a special token, a newline followed
    by a printable ASCII character, or a printable ASCII character followed by a space), so
    everything before it can never change."""

    def __init__(self, v: Vocab, prompt, out=()):
        j = max(i for i, t in enumerate(prompt) if t in v.added) + 1
        self.v, self.n0 = v, len(prompt) - j
        self.seq = [*prompt[j:], *out]
        self.a = max([0, *(k for k in range(1, len(self.seq)) if self._safe(self.seq[k - 1], self.seq[k]))])  # fmt: skip
        self.clean = self._status(self.seq[self.a :])[0] == "ok"

    def _safe(self, prev: int, c: int) -> bool:
        if prev in self.v.added or c in self.v.added:
            return True
        last, first = self.v.bytes_of[prev][-1], self.v.bytes_of[c][0]
        return (last == 0x0A and 0x21 <= first <= 0x7E) or (0x21 <= last <= 0x7E and first == 0x20)

    def _status(self, tail) -> tuple[str, list[int] | None]:
        """ok: exactly what the tokenizer gives for this text. open: not that, but the start of
        what it gives once the text goes on (tried with PROBES; e.g. `      | ` before a digit:
        whether the last space is its own token depends on what follows). defer: ends inside a
        UTF-8 character. norep: no strict replay exists. bad: none of these (+ the canonical ids
        of the text as it stands)."""
        text = self.v.bytes(tail)
        try:
            s = text.decode("utf-8")
        except UnicodeDecodeError as e:
            partial = e.end == len(text) and e.reason == "unexpected end of data"
            return ("defer" if partial else "norep"), None
        enc = self.v.encode(s)
        if enc == list(tail):
            return "ok", None
        if self.v.bytes(enc) != text:
            return "norep", None
        if any(self.v.encode(s + p)[: len(tail)] == list(tail) for p in PROBES):
            return "open", None
        return "bad", enc

    def _tail(self, c: int) -> tuple[int, list[int]]:
        j = len(self.seq)
        a = j if (j and self.clean and self._safe(self.seq[-1], c)) else self.a
        return a, [*self.seq[a:], c]

    def peek(self, c: int) -> tuple[str, list[int] | None]:
        """Status of the sequence if token c were appended."""
        a, tail = self._tail(c)
        st, enc = self._status(tail)
        if st == "bad" and a < self.n0 and enc[: self.n0 - a] != self.seq[a : self.n0]:
            return "norep", None  # the re-encoding would change the prompt's own tokens
        return st, enc

    def push(self, c: int, st: str, enc: list[int] | None = None, rewrite: bool = False) -> None:
        """Append c (status `st` from peek). rewrite=True replaces a 'bad' tail by `enc`."""
        a = self._tail(c)[0]
        if rewrite and st == "bad":
            self.seq[a:] = enc
            self.a, self.clean = a, True
        else:
            self.seq.append(c)
            self.a, self.clean = a, st == "ok"

    @property
    def out(self) -> list[int]:
        return self.seq[self.n0 :]


def first_event(v: Vocab, prompt, out, mask: bool = False) -> int | None:
    """Index of the first output token after which `prompt tail + out[:k+1]` is not canonical
    (status 'bad'; with mask=True also 'norep', which the hard mask rejects as well), or None.
    Uses exactly the rule `generate` applies while decoding."""
    c = Canon(v, prompt)
    for k, t in enumerate(out):
        st, _ = c.peek(t)
        if st == "bad" or (mask and st == "norep"):
            return k
        c.push(t, st)
    return None


def batches(lengths, budget: int) -> list[list[int]]:
    """Greedy batches of consecutive items (caller sorts by length): rows * longest <= budget."""
    out, cur = [], []
    for i, n in enumerate(lengths):
        if cur and (len(cur) + 1) * n > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


# ----------------------------------------------------------------------------- the model


@app.cls(
    image=image,
    gpu="H200",
    volumes={"/cache": cache},
    scaledown_window=120,
    timeout=3 * 3600,
    startup_timeout=3600,
    max_containers=8,
)
class Resample:
    model: str = modal.parameter()
    dtype: str = modal.parameter(default="bfloat16")

    @modal.enter()
    def load(self):
        import torch
        import transformers

        cfg = transformers.AutoConfig.from_pretrained(self.model)
        cls = getattr(transformers, cfg.architectures[0])
        self.m = cls.from_pretrained(
            self.model, dtype=getattr(torch, self.dtype), device_map="auto"
        )
        self.m.eval()
        self.dev = self.m.get_input_embeddings().weight.device
        self.head = self.m.get_output_embeddings()
        self.v = Vocab(transformers.AutoTokenizer.from_pretrained(self.model))
        self.nv = max(self.v.bytes_of) + 1  # ids at or above this are not in the tokenizer
        self.meta = {
            "model": self.model,
            "dtype": self.dtype,
            "arch": cfg.architectures[0],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "n_gpu": torch.cuda.device_count(),
            "vocab_sha": self.v.sha,
            "n_vocab": self.nv,
            "n_logits": self.head.weight.shape[0],
        }
        print("loaded", self.meta)

    # ------------------------------------------------------------------ forward passes

    def _budget(self) -> int:
        return 24000 if self.dtype == "bfloat16" else 10000  # tokens per batch

    def _pad(self, seqs, left=False):
        import torch

        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), PAD, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            sl = slice(n - len(s), n) if left else slice(0, len(s))
            ids[i, sl] = torch.tensor(s)
            mask[i, sl] = 1
        return ids.to(self.dev), mask.to(self.dev)

    def _hidden(self, seqs):
        """Right-padded batch -> final hidden states [B, n, d] (what the unembedding reads).
        Causal model, so real positions never see the padding."""
        ids, mask = self._pad(seqs)
        return self.m.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

    def _lsm(self, h):
        """log-softmax over the tokenizer's vocabulary, in float32."""
        return self.head(h)[..., : self.nv].float().log_softmax(-1)

    def _cand_logprobs(self, seqs, wants, temps=None):
        """One forward pass. wants[b] = [(t, candidate ids), ...]; returns, per sequence, a list
        of float32 arrays log p(candidate | seq[:t]) aligned with wants[b]. With temps (one
        temperature per sequence) each array has one extra last entry: log sum over the WHOLE
        vocabulary of p^(1/T), the normaliser of the tempered distribution."""
        import numpy as np
        import torch

        h = self._hidden(seqs)
        flat = [(b, w_[0], w_[1]) for b, w in enumerate(wants) for w_ in w]
        vals = []
        for s in range(0, len(flat), 512):
            chunk = flat[s : s + 512]
            rows = torch.tensor([b for b, _, _ in chunk], device=h.device)
            cols = torch.tensor([t - 1 for _, t, _ in chunk], device=h.device)
            width = max(len(c) for _, _, c in chunk)
            idx = torch.zeros((len(chunk), width), dtype=torch.long)
            for k, (_, _, c) in enumerate(chunk):
                idx[k, : len(c)] = torch.tensor(c)
            lsm = self._lsm(h[rows, cols])
            got = lsm.gather(1, idx.to(h.device)).cpu().numpy()
            if temps is not None:
                inv = torch.tensor([1 / temps[b] for b, _, _ in chunk], device=h.device)
                norm = (lsm * inv[:, None]).logsumexp(-1).cpu().numpy()
                vals += [np.append(got[k, : len(c)], norm[k]) for k, (_, _, c) in enumerate(chunk)]
            else:
                vals += [got[k, : len(c)] for k, (_, _, c) in enumerate(chunk)]
        out, k = [], 0
        for w in wants:
            out.append(vals[k : k + len(w)])
            k += len(w)
        return out

    def _prefill(self, seqs):
        """Left-padded batch -> model output with its cache, fed in slices along the sequence so
        that no single pass holds more than the forward budget of tokens."""
        ids, mask = self._pad(seqs, left=True)
        step, o = max(1, self._budget() // len(seqs)), None
        for s in range(0, ids.shape[1], step):
            o = self.m.model(
                input_ids=ids[:, s : s + step],
                attention_mask=mask[:, : s + step],
                past_key_values=None if o is None else o.past_key_values,
                use_cache=True,
            )
        return o

    def _gumbel(self, keys):
        """[len(keys), vocabulary] Gumbel noise that is a pure function of each integer key
        (splitmix64 of key and token id), so it can be reproduced in any batch."""
        import torch

        k = torch.tensor(keys, dtype=torch.int64, device=self.dev)[:, None]
        x = k * -7046029254386353131 + torch.arange(self.nv, device=self.dev)[None, :]
        x = (x ^ ((x >> 30) & 0x3FFFFFFFF)) * -4658895280553007687
        x = (x ^ ((x >> 27) & 0x1FFFFFFFFF)) * -7723592293110705685
        x = x ^ ((x >> 31) & 0x1FFFFFFFF)
        u = ((x >> 11) & 0x1FFFFFFFFFFFFF).double() / 9007199254740992.0
        return -torch.log(-torch.log(u.clamp_min(1e-300))).float()

    # ------------------------------------------------------------------ methods

    @modal.method()
    def info(self, texts: list[str] | None = None) -> dict:
        return dict(self.meta, encodings=[self.v.encode(t) for t in texts or []])

    @modal.method()
    def selftest(self, seqs: list[list[int]], k: int = 6) -> dict:
        """Numerical equivalences everything else relies on, as the largest absolute difference
        of the top-20 next-token log-probabilities against a plain single-sequence forward pass
        of the full model: (a) base model + unembedding, (b) right-padded batch, (c) left-padded
        batch with an attention mask, (d) prefill + k cached single-token steps without padding
        (all sequences cut to one length), (e) the same with left padding, (f) a left-padded batch
        fed to the cache in slices of 16 tokens (as `generate` does for long contexts)."""
        import torch

        def top(lsm):
            return lsm.topk(20)

        out = {}
        with torch.inference_mode():
            ref = []
            for s in seqs:
                lg = self.m(input_ids=torch.tensor([s], device=self.dev)).logits[0, -1]
                ref.append(lg[: self.nv].float().log_softmax(-1))
            tops = [top(r) for r in ref]

            def diff(lsms):
                return max(
                    float((lsm[t.indices] - t.values).abs().max())
                    for lsm, t in zip(lsms, tops, strict=True)
                )

            h = [self._hidden([s])[0, -1] for s in seqs]
            out["a_base_plus_head"] = diff([self._lsm(x) for x in h])
            hb = self._hidden(seqs)
            out["b_right_padded"] = diff([self._lsm(hb[i, len(s) - 1]) for i, s in enumerate(seqs)])
            ids, mask = self._pad(seqs, left=True)
            hl = self.m.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            out["c_left_padded"] = diff([self._lsm(hl[i, -1]) for i in range(len(seqs))])
            for name, left in (("d_cached_equal_length", False), ("e_cached_left_padded", True)):
                n = min(map(len, seqs))
                use = seqs if left else [s[len(s) - n :] for s in seqs]
                if not left:  # the references change when sequences are cut
                    cut = [
                        self.m(input_ids=torch.tensor([s], device=self.dev))
                        .logits[0, -1][: self.nv]
                        .float()
                        .log_softmax(-1)
                        for s in use
                    ]
                    cut_tops = [top(r) for r in cut]
                ids, mask = self._pad([s[:-k] for s in use], left=True)
                o = self.m.model(input_ids=ids, attention_mask=mask, use_cache=True)
                for j in range(k):
                    nxt = torch.tensor([[s[len(s) - k + j]] for s in use], device=self.dev)
                    mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                    o = self.m.model(
                        input_ids=nxt,
                        attention_mask=mask,
                        past_key_values=o.past_key_values,
                        use_cache=True,
                    )
                got = [self._lsm(o.last_hidden_state[i, -1]) for i in range(len(use))]
                tt = tops if left else cut_tops
                out[name] = max(
                    float((lsm[t.indices] - t.values).abs().max())
                    for lsm, t in zip(got, tt, strict=True)
                )
            budget, self._budget = self._budget, lambda: 16 * len(seqs)  # slices of 16 tokens
            o = self._prefill(seqs)
            self._budget = budget
            got = [self._lsm(o.last_hidden_state[i, -1]) for i in range(len(seqs))]
            out["f_sliced_prefill_left_padded"] = diff(got)
            out["top1_logprob"] = [float(t.values[0]) for t in tops]
            out["cache_type"] = type(o.past_key_values).__name__
        return dict(out, **self.meta)

    @modal.method()
    def score(self, items: list[dict]) -> list[dict]:
        """items: {"ids", "ranges": [[start, end], ...] token ranges to score, "temp": T}.
        Per item, arrays over the scored positions in order:
          pos   token index            nc    number of string-compatible tokens
          lp    log p(token present)   lz    log of the mass p puts on compatible tokens
          best  the most likely compatible token
          h, v  entropy and variance of log q_T under q_T, where q_T is p^(1/T) renormalised over
                the compatible tokens (the distribution `resample` draws from)
          lpt, lzt  (only if T != 1) lp and lz for the tempered distribution p^(1/T) / sum p^(1/T)
        Segmentation surprise per position is lp - lz (or lpt - lzt): log q_T(token present)."""
        import time

        import numpy as np
        import torch

        t0 = time.time()
        st = [Forced(self.v, it["ids"], it["ranges"]) for it in items]
        temps = [float(it.get("temp", 1.0)) for it in items]
        out = [None] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(st[i].ids))
        keys = ("pos", "lp", "lz", "nc", "best", "h", "v", "lpt", "lzt")
        with torch.inference_mode():
            for batch in batches([len(st[i].ids) for i in order], self._budget()):
                idx = [order[j] for j in batch]
                wants = [st[i].wants() for i in idx]
                vals = self._cand_logprobs([st[i].ids for i in idx], wants, [temps[i] for i in idx])
                for i, w, vs in zip(idx, wants, vals, strict=True):
                    temp, rec = temps[i], {k: [] for k in keys}
                    for (t, cands, _, _, tok), lv in zip(w, vs, strict=True):
                        lv, norm = lv[:-1].astype(np.float64), float(lv[-1])
                        j = cands.index(tok)
                        lq = lv / temp - np.logaddexp.reduce(lv / temp)  # log q_T
                        q = np.exp(lq)
                        ent = -float((q * lq).sum())
                        rec["pos"].append(t)
                        rec["lp"].append(lv[j])
                        rec["lz"].append(np.logaddexp.reduce(lv))
                        rec["nc"].append(len(cands))
                        rec["best"].append(cands[int(np.argmax(lv))])
                        rec["h"].append(ent)
                        rec["v"].append(float((q * lq * lq).sum()) - ent * ent)
                        rec["lpt"].append(lv[j] / temp - norm)
                        rec["lzt"].append(np.logaddexp.reduce(lv / temp) - norm)
                    out[i] = {
                        "pos": np.array(rec["pos"], np.int32),
                        "nc": np.array(rec["nc"], np.int16),
                        "best": np.array(rec["best"], np.int32),
                    }
                    for k in ("lp", "lz", "h", "v") + (("lpt", "lzt") if temp != 1.0 else ()):
                        out[i][k] = np.array(rec[k], np.float32)
        n_tok = sum(len(s.ids) for s in st)
        print(f"score: {len(items)} seqs, {n_tok} tokens, {time.time() - t0:.1f}s")
        return out

    def _rounds(self, parts, ends=None):
        """Forward passes until every Particle in `parts` is final (up to its entry in `ends`).
        Identical sequences (particles of one conversation that have not parted yet) are
        forwarded once. Returns (tokens forwarded, rounds)."""
        active, n_tok, rounds = list(range(len(parts))), 0, 0
        end = (lambda i: None) if ends is None else (lambda i: ends[i])
        while active:
            rounds += 1
            uniq, need = {}, {}
            for i in active:
                p = parts[i]
                for name, f in p.requests(end(i)).items():
                    ids = f.ids if end(i) is None else f.ids_before(end(i))
                    key = (tuple(ids), p.res, p.temp)
                    if key not in uniq:
                        uniq[key] = f.wants(p.res, end(i))
                    need.setdefault(i, {})[name] = key
            keys = sorted(uniq, key=lambda k: len(k[0]))
            vals = {}
            for batch in batches([len(k[0]) for k in keys], self._budget()):
                ks = [keys[j] for j in batch]
                out = self._cand_logprobs(
                    [list(k[0]) for k in ks], [uniq[k] for k in ks], [k[2] for k in ks]
                )
                n_tok += sum(len(k[0]) for k in ks)
                vals.update(zip(ks, out, strict=True))
            done = set()
            for i in active:
                got = {name: (uniq[k], vals[k]) for name, k in need[i].items()}
                if parts[i].walk(got, end(i)):
                    done.add(i)
            active = [i for i in active if i not in done]
        return n_tok, rounds

    @modal.method()
    def resample(
        self, items: list[dict], mode: str = "sample", seed: int = 0, verify: bool = False
    ) -> list[dict]:
        """String-forced re-tokenisation by the model. items: {"id", "ids", "ranges", "temp"},
        where ids is ANY tokenisation of the conversation (the driver sends the canonical one) and
        ranges are the token ranges whose tokenisation is free. Left to right, at every free
        position the next token is drawn from p^(1/T) renormalised over the string-compatible
        tokens (mode "sample") or is the most likely compatible token (mode "greedy"; ties go to
        the shorter token). The uniform number used at a position depends only on (seed,
        conversation id, where in the text the position is).

        Exact but speculative: one forward pass over a full guess; choices are final up to the
        first one that differs from the guess. Beyond it the now stale logits are still used to
        improve the guess (same uniform numbers), so the next pass usually confirms a long stretch.
        Returns {"id", "ids", "ranges", "lp", "lz", "lw", "n_dev"}: per scored position of the
        final ids, the values seen when it was decided: lp = log p(chosen), lz = log mass of p on
        compatible tokens, lw = the same for the tempered distribution (= lz if T == 1).
        sum(lw) is the log importance weight of this draw against the model's true posterior over
        tokenisations of the string. verify=True re-scores the final ids in one more pass and
        counts positions whose choice does not reproduce (rounding between batch shapes)."""
        import time

        import numpy as np
        import torch

        assert mode in ("sample", "greedy")
        t0, v = time.time(), self.v
        parts = [
            Particle(Forced(v, it["ids"], it["ranges"]), float(it.get("temp", 1.0)), f"{seed}|{it['id']}", mode)
            for it in items
        ]  # fmt: skip
        text = [v.bytes(p.f.ids) for p in parts]
        with torch.inference_mode():
            n_tok, rounds = self._rounds(parts)
            bad = [0] * len(parts)
            if verify:  # one more pass over the final ids: does every choice reproduce?
                order = sorted(range(len(parts)), key=lambda i: len(text[i]))
                for batch in batches([len(parts[i].f.ids) for i in order], self._budget()):
                    idx = [order[j] for j in batch]
                    wants = [parts[i].f.wants() for i in idx]
                    vals = self._cand_logprobs(
                        [parts[i].f.ids for i in idx], wants, [parts[i].temp for i in idx]
                    )
                    for i, w, vs in zip(idx, wants, vals, strict=True):
                        for (_, c, e, o, tok), lv in zip(w, vs, strict=True):
                            k = parts[i].choose(lv[:-1].astype(np.float64), c, e, o)
                            bad[i] += c[k] != tok
        out = []
        for i, (it, p) in enumerate(zip(items, parts, strict=True)):
            ids = p.f.ids
            assert v.bytes(ids) == text[i], "text changed"
            assert len(p.rec["lp"]) == len(p.f.wants()), "one record per scored position"
            out.append(
                {
                    "id": it["id"],
                    "ids": ids,
                    "ranges": p.f.ranges(),
                    "n_dev": p.ndev,
                    "n_verify_mismatch": bad[i] if verify else None,
                    **{k: np.array(x, np.float32) for k, x in p.rec.items()},
                }
            )
        dt = time.time() - t0
        print(
            f"resample[{mode}]: {len(items)} convs, {n_tok} tokens forwarded, {rounds} rounds, {dt:.1f}s"
        )
        return out

    @modal.method()
    def resample_sir(
        self,
        items: list[dict],
        k: int = 16,
        seed: int = 0,
        stage_bytes: int | None = None,
        eps: float | None = None,
    ) -> list[dict]:
        """Particle-filter version of `resample` that corrects its short-sightedness. The text is
        cut into stages (every assistant turn; with stage_bytes also inside long turns, see
        Forced.stage_ends). Per stage, k particles continue the same history with independent
        string-forced draws; each gets the weight exp(sum of lw over the stage) = the probability
        the unconstrained model gives to "the text of this stage, tokenised this way" divided by
        the probability the forced sampler gave it; one particle is then drawn in proportion to
        its weight and becomes the history of all k. As k grows this samples each stage's
        tokenisation from the model's own conditional distribution given the string so far.
        eps (e.g. 0.01) adds a one-token look-ahead to the draws: wherever plain string-forcing
        leaves more than eps of probability off its favourite token, each plausible candidate c
        is first tried (one forward pass each) and re-weighted by the mass the model puts on
        string-compatible tokens AFTER c; lw then holds the matching importance weight. This
        removes the main failure of plain string-forcing (starting a word with a likely short
        token that the model would have continued differently) before any weighting.
        Returns the fields of `resample` plus "stages": per stage {"n_distinct", "ess" (effective
        number of particles), "p_pick" (normalised weight of the particle drawn), "tok_range" and
        "cands": [[token ids of the stage, number of particles, normalised weight], ...]}."""
        import math
        import time

        import numpy as np
        import torch

        t0, v = time.time(), self.v
        base = [
            Particle(Forced(v, it["ids"], it["ranges"]), float(it.get("temp", 1.0)), "", eps=eps)
            for it in items
        ]
        text = [v.bytes(p.f.ids) for p in base]
        ends = [p.f.stage_ends(stage_bytes) for p in base]
        stages = [[] for _ in items]
        n_tok, s = 0, 0
        with torch.inference_mode():
            while True:
                live = [i for i in range(len(items)) if s < len(ends[i])]
                if not live:
                    break
                parts, owner = [], []
                for i in live:
                    for j in range(k):
                        parts.append(base[i].clone(f"{seed}|{items[i]['id']}|{s}|{j}"))
                        owner.append(i)
                n_tok += self._rounds(parts, [ends[i][s] for i in owner])[0]
                for i in live:
                    mine = [p for p, o in zip(parts, owner, strict=True) if o == i]
                    n0 = len(base[i].rec["lw"])
                    lw = np.array([sum(p.rec["lw"][n0:]) for p in mine])
                    w = np.exp(lw - lw.max())
                    w /= w.sum()
                    u = Particle(base[i].f, 1.0, f"{seed}|{items[i]['id']}|pick").uniform(s, 0)
                    pick = min(int(np.searchsorted(np.cumsum(w), u)), k - 1)
                    start = len(base[i].f.ids_before(base[i].res))
                    toks = [tuple(p.f.ids_before(ends[i][s])[start:]) for p in mine]
                    cands = {}
                    for t, x in zip(toks, w, strict=True):
                        c = cands.setdefault(t, [list(t), 0, 0.0])
                        c[1], c[2] = c[1] + 1, c[2] + float(x)
                    stages[i].append(
                        {
                            "n_distinct": len(cands),
                            "ess": float(1 / (w * w).sum()),
                            "p_pick": float(sum(x for t, x in zip(toks, w, strict=True) if t == toks[pick])),
                            "log_mean_w": float(lw.max() + math.log(np.exp(lw - lw.max()).mean())),
                            "tok_range": [start, start + len(toks[pick])],
                            "cands": sorted(cands.values(), key=lambda c: -c[2])[:8],
                        }
                    )  # fmt: skip
                    base[i] = mine[pick].clone("")
                s += 1
        out = []
        for i, (it, p) in enumerate(zip(items, base, strict=True)):
            ids = p.f.ids
            assert v.bytes(ids) == text[i], "text changed"
            assert len(p.rec["lp"]) == len(p.f.wants()), "one record per scored position"
            out.append(
                {
                    "id": it["id"],
                    "ids": ids,
                    "ranges": p.f.ranges(),
                    "stages": stages[i],
                    **{key: np.array(x, np.float32) for key, x in p.rec.items()},
                }
            )
        dt = time.time() - t0
        print(f"resample_sir[k={k}]: {len(items)} convs, {n_tok} tokens forwarded, {dt:.1f}s")
        return out

    @modal.method()
    def generate(
        self,
        items: list[dict],
        mode: str = "free",
        temperature: float = 1.0,
        max_new_tokens: int = 400,
        allow_pad: bool = False,
        pause_frac: float = 0.0,
    ) -> list[dict]:
        """Batched sampling with a hand-written loop and the model's cache.
        items: {"key", "prompt": ids ending with the generation prompt, "out": ids already
        generated (default none), "seed", "max_new": tokens this row may still add (default
        max_new_tokens)}. All prompt+out must have one length unless allow_pad
        (left padding; only if `selftest` shows it is harmless for this architecture).

        Noise: Gumbel-max with noise that depends only on (seed, number of output BYTES so far),
        so two runs that have written the same text draw the same noise whatever their mode.
        mode "free":  the argmax of log p / T + noise (an exact sample at temperature T).
        mode "mask":  the same, skipping every token after which `prompt tail + output` could no
                      longer be (the start of) a canonical tokenisation (hard mask, i.e.
                      renormalised over the allowed tokens; see Canon).
        mode "retok": free, but as soon as the output is non-canonical the row stops with status
                      "event" and `out` = the canonical re-tokenisation of what was written; the
                      driver resubmits it (replay-as-you-go).
        pause_frac > 0 ends the call as soon as that share of its rows has stopped (status
        "paused" for the others), so rows waiting to be resubmitted do not idle.
        Returns {"key", "out" (everything generated so far, stop token included), "lp" (log p at
        temperature 1 of each token chosen in THIS call), "status": stop | length | event | paused,
        "n_rej", "rej_mass" (per step with a rejection: probability mass rejected), "n_forced",
        "n_norep", "event": [index of first rewritten output token, old tail, new tail]}."""
        import math
        import time

        import torch

        assert mode in ("free", "mask", "retok")
        t0 = time.time()
        n = len(items)
        ctx = [[*it["prompt"], *it.get("out", [])] for it in items]
        assert allow_pad or len({len(c) for c in ctx}) == 1, "unequal lengths need allow_pad"
        canon = [Canon(self.v, it["prompt"], it.get("out", [])) for it in items]
        nbytes = [len(self.v.bytes(it.get("out", []))) for it in items]
        res = [
            {"key": it["key"], "lp": [], "status": None, "n_rej": 0, "rej_mass": [], "n_forced": 0, "n_norep": 0, "event": None}
            for it in items
        ]  # fmt: skip
        new = [0] * n
        limit = [int(it.get("max_new", max_new_tokens)) for it in items]
        steps = 0
        with torch.inference_mode():
            o = self._prefill(ctx)
            mask = self._pad(ctx, left=True)[1]
            while True:
                lsm = self._lsm(o.last_hidden_state[:, -1])  # [n, V]
                live = [i for i in range(n) if res[i]["status"] is None]
                score = lsm
                if temperature > 0:
                    keys = [
                        int(it["seed"]) * 1_000_003 + b for it, b in zip(items, nbytes, strict=True)
                    ]
                    score = lsm / temperature + self._gumbel(keys)
                k = 1 if mode != "mask" else 16
                top = score.topk(k, dim=-1).indices
                top_lp = lsm.gather(1, top).cpu().tolist()
                top = top.cpu().tolist()
                nxt = [PAD] * n
                for i in live:
                    cands, lps = top[i], top_lp[i]
                    if mode == "mask":
                        pick = None
                        for depth in (16, 512):
                            if depth > 16:
                                more = score[i].topk(depth).indices
                                cands, lps = more.cpu().tolist(), lsm[i][more].cpu().tolist()
                            for c, l in zip(cands, lps, strict=True):
                                st, enc = canon[i].peek(c)
                                if st in ("ok", "open", "defer"):
                                    pick = (c, l, st, enc)
                                    break
                            if pick:
                                break
                        if pick is None:  # nothing canonical among 512 candidates: give up here
                            st, enc = canon[i].peek(cands[0])
                            pick = (cands[0], lps[0], st, enc)
                            res[i]["n_forced"] += 1
                        elif cands.index(pick[0]):
                            j = cands.index(pick[0])
                            res[i]["n_rej"] += j
                            res[i]["rej_mass"].append(sum(math.exp(x) for x in lps[:j]))
                        c, l, st, enc = pick
                    elif mode == "retok":
                        c, l = cands[0], lps[0]
                        st, enc = canon[i].peek(c)
                    else:  # free: nothing is checked while decoding
                        c, l, st, enc = cands[0], lps[0], "ok", None
                    res[i]["lp"].append(l)
                    res[i]["n_norep"] += st == "norep"
                    nbytes[i] += len(self.v.bytes_of[c])
                    new[i] += 1
                    nxt[i] = c
                    if mode == "retok" and st == "bad":
                        a, old = canon[i]._tail(c)
                        canon[i].push(c, st, enc, rewrite=True)
                        res[i]["event"] = [a - canon[i].n0, old, enc]
                        res[i]["status"] = "event"
                    else:
                        if mode != "free":
                            canon[i].push(c, st)
                        else:
                            canon[i].seq.append(c)
                        if c in STOP_IDS:
                            res[i]["status"] = "stop"
                        elif new[i] >= limit[i]:
                            res[i]["status"] = "length"
                steps += 1
                n_live = sum(r["status"] is None for r in res)
                if pause_frac and n_live <= (1 - pause_frac) * n:
                    for r in res:  # hand the rest back instead of idling the stopped rows
                        r["status"] = r["status"] or "paused"
                if all(r["status"] for r in res):
                    break
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                o = self.m.model(
                    input_ids=torch.tensor(nxt, device=self.dev)[:, None],
                    attention_mask=mask,
                    past_key_values=o.past_key_values,
                    use_cache=True,
                )
        for i in range(n):
            res[i]["out"] = canon[i].out
        dt = time.time() - t0
        print(
            f"generate[{mode}]: {n} rows, {steps} steps, {dt:.1f}s ({1000 * dt / steps:.0f} ms/step)"
        )
        return res
