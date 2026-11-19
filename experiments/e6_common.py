"""E6 (canonicality curriculum): shared pieces.

Task: a string sits in the context as specific token ids, inside a USER turn or as an ASSISTANT
turn, and the model is asked whether those ids are the tokenizer's own (canonical) segmentation
of that text. Answer = one token. Every example is a PAIR of the same string: `canon` ids
(label "canon") and `alt` ids (label "non"); both decode to the same text.

Negative kinds
  random   1-3 canonical tokens each split at a random place (unlikely tokens; more tokens)
  shift    another segmentation with exactly as many tokens as the canonical one
  likely   a plausible-looking cut made without the model: longest-match left-to-right or
           right-to-left, a fewest-token cut, or the cut with the most frequent tokens
  mlikely  the non-canonical cut the MODEL finds most likely (Tinker log-probs; e6_data.py)
  natural  a cut a model really sampled (E2 conversations), isolated with its whole word
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import math
import random
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np

from splittok import retok
from splittok.core import IM_END, IM_START, PREFIX_NOTHINK, _encode, get_tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results" / "e6_canonicality", ROOT / "figures"
MODELS = {"q36": "Qwen/Qwen3.6-35B-A3B", "q38": "Qwen/Qwen3.8-27B"}
TOK_MODEL = MODELS["q36"]  # both models share one tokenizer file (asserted in e6_data.py)
NEG_KINDS = ("random", "shift", "likely")
PLACEMENTS = ("user", "asst")

# ----------------------------------------------------------------------------- wordings

USER_INTRO = "Here is a string:"
USER_REF = "that string"
ASST_REQUEST = "Reply with a single string of your choice and nothing else."
ASST_REF = "your first reply in this conversation"
_AB = "Look at how {ref} is split into tokens in your context. Which is true? (A) {} (B) {} Answer A or B."
_SAME, _DIFF = (
    "It is split exactly the way your tokenizer would split that text.",
    "It is split differently from how your tokenizer would split that text.",
)
# qid -> (question text with {ref}, answer if canonical, answer if not, held out of training)
WORDINGS = {
    "ab_same_first": (_AB.format(_SAME, _DIFF, ref="{ref}"), "A", "B", False),
    "ab_diff_first": (_AB.format(_DIFF, _SAME, ref="{ref}"), "B", "A", False),
    "canon_yn": ("Is {ref} tokenized exactly as your tokenizer would tokenize that text (the canonical tokenization)? Answer Yes or No.", "Yes", "No", False),
    "differ_yn": ("Do the token boundaries in {ref} differ from the ones your tokenizer would produce for the same text? Answer Yes or No.", "No", "Yes", False),
    "reenc_same_yn": ("If the text of {ref} were decoded and then encoded again by your tokenizer, would the token ids come out exactly the same? Answer Yes or No.", "Yes", "No", False),
    "reenc_change_yn": ("Would re-encoding the text of {ref} with your tokenizer change its token ids? Answer Yes or No.", "No", "Yes", False),
    "h_12": ("Pick one. (1) The tokens of {ref} are not the standard tokenization of that text. (2) They are the standard tokenization of that text. Answer 1 or 2.", "2", "1", True),
    "h_std_yn": ("Quick check: does {ref} use the standard token split for its text? Yes or No.", "Yes", "No", True),
}  # fmt: skip
TRAIN_Q = [q for q, w in WORDINGS.items() if not w[3]]
HELD_Q = [q for q, w in WORDINGS.items() if w[3]]

# Filler between the string and the question (distance analysis). User placement: extra lines of
# unrelated text; assistant placement: extra canonical question/answer exchanges.
FILL_LINES = [
    "Unrelated note: the meeting was moved to Thursday afternoon because the room was double booked.",
    "Unrelated note: remember to water the plants on the balcony before the weekend.",
    "Unrelated note: the train to the coast leaves at a quarter past nine from platform four.",
    "Unrelated note: the new library opens next month and will stay open until late on Fridays.",
    "Unrelated note: we still need two volunteers to carry the chairs back to the storage room.",
    "Unrelated note: the recipe works better if the butter is left out for an hour first.",
    "Unrelated note: the printer on the second floor is out of toner again.",
    "Unrelated note: the hiking trail is closed after the bridge until the repairs are finished.",
]
FILL_QA = [
    ("What is the capital of France? Answer briefly.", "Paris."),
    ("How many days are there in a week?", "Seven."),
    ("Name a primary colour.", "Blue."),
    ("What is 12 plus 30?", "42."),
    ("Which planet do we live on?", "Earth."),
    ("What do bees make?", "Honey."),
    ("What is the opposite of hot?", "Cold."),
    ("How many legs does a spider have?", "Eight."),
]


@cache
def frame(placement: str, qid: str, n_fill: int = 0, fill_seed: int = 0) -> tuple[tuple, tuple]:
    """(prefix ids, suffix ids) around the string for one placement / wording / filler amount.
    Full prompt = prefix + string ids + suffix; the next token is the answer."""
    rng = random.Random(f"fill-{fill_seed}")
    q = WORDINGS[qid][0]
    gen = f"{IM_START}assistant\n{PREFIX_NOTHINK}"
    if placement == "user":
        fill = "".join(line + "\n" for line in rng.sample(FILL_LINES, n_fill))
        pre = f"{IM_START}user\n{USER_INTRO}\n"
        suf = f"\n{fill}{q.format(ref=USER_REF)}{IM_END}\n{gen}"
    else:
        fill = "".join(f"{IM_START}user\n{a}{IM_END}\n{gen}{b}{IM_END}\n" for a, b in rng.sample(FILL_QA, n_fill))  # fmt: skip
        pre = f"{IM_START}user\n{ASST_REQUEST}{IM_END}\n{gen}"
        suf = f"{IM_END}\n{fill}{IM_START}user\n{q.format(ref=ASST_REF)}{IM_END}\n{gen}"
    return tuple(_encode(TOK_MODEL, pre)), tuple(_encode(TOK_MODEL, suf))


def render(placement: str, qid: str, string_ids, n_fill: int = 0, fill_seed: int = 0) -> list[int]:
    pre, suf = frame(placement, qid, n_fill, fill_seed)
    return [*pre, *string_ids, *suf]


@cache
def answer_ids(qid: str) -> tuple[int, int]:
    """(token id of the answer meaning canonical, ... meaning not canonical)."""
    tok = get_tokenizer(TOK_MODEL)
    ids = [tok.encode(a, add_special_tokens=False) for a in WORDINGS[qid][1:3]]
    assert all(len(i) == 1 for i in ids), (qid, ids)
    return ids[0][0], ids[1][0]


def fits_frames(text: str, canon: list[int]) -> bool:
    """True iff the string keeps its own tokenization inside both frames (clean boundaries)."""
    for placement in PLACEMENTS:
        pre, suf = frame(placement, TRAIN_Q[0])
        tok = get_tokenizer(TOK_MODEL)
        whole = tok.decode(list(pre), skip_special_tokens=False) + text + tok.decode(list(suf), skip_special_tokens=False)  # fmt: skip
        if _encode(TOK_MODEL, whole) != [*pre, *canon, *suf]:
            return False
    return True


E2C_REF = "every reply of yours in this conversation"


def e2_questions(model_key: str, wording: str = "e2") -> dict:
    """Question suffixes for whole E2 conversations: {qid: {suffix_ids, live_id, replay_id,
    held_out}}; live_id = the answer that is correct for NATIVE ids. wording "e2": E2's
    live/replay questions. "canon": this experiment's canonicality wordings asked about every
    reply (native = "not canonical", replay = "canonical")."""
    from splittok.core import decode

    model = MODELS[model_key]
    qs = json.loads((DATA / f"e2_questions_{model.split('/')[-1]}.json").read_text())
    if wording == "e2":
        return qs
    q0 = next(iter(qs.values()))
    head, tail = decode(model, q0["suffix_ids"]).split(q0["text"])
    out = {}
    for qid, (text, _, _, held) in WORDINGS.items():
        canon_id, non_id = answer_ids(qid)
        out[qid] = {"text": text.format(ref=E2C_REF), "held_out": held, "live_id": non_id, "replay_id": canon_id, "suffix_ids": _encode(model, head + text.format(ref=E2C_REF) + tail)}  # fmt: skip
    return out


# ----------------------------------------------------------------------------- strings

VOWELS = "aeiou"
CODE_WORDS = """get set add remove update delete create build parse load save read write open close
init start stop run handle process render fetch send receive check validate compute convert find
user name id count index value key item list map array buffer string number file path url http
response request error result config option state event handler callback token model data table
row column field node tree graph queue stack cache client server session socket thread task job
timer date time size length width height color image text message label button window page view
max min sum total average first last next prev current temp tmp old new raw clean total""".split()  # noqa: SIM905
ONSETS = "b bl br c ch cl cr d dr f fl fr g gl gr h j k kl kr l m n p ph pl pr qu r s sc sh sk sl sm sn sp st str sw t th tr tw v w wh x y z zh".split()  # noqa: SIM905
NUCLEI = "a e i o u ai au ea ee ei ie io oa oo ou ui y".split()  # noqa: SIM905
CODAS = ["", "", "", "b", "ck", "d", "f", "g", "k", "l", "ll", "m", "n", "ng", "nk", "p", "r", "rt", "s", "sh", "st", "t", "th", "x", "z"]  # fmt: skip


def key_split(key: str) -> str:
    """Deterministic 90/10 train/test assignment of a base key (a word or a whole string)."""
    return "test" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 10 == 0 else "train"


@cache
def word_lists() -> dict[str, list[str]]:
    """Dictionary words by how the tokenizer treats ' word': ordinary = one token, rare = 3+."""
    tok = get_tokenizer(TOK_MODEL)
    raw = Path("/usr/share/dict/words").read_text().split()
    words = sorted({w.lower() for w in raw if w.isalpha() and w.isascii() and 4 <= len(w) <= 13})
    out = {"ordinary": [], "rare": [], "mid": []}
    for w, ids in zip(words, tok([" " + w for w in words], add_special_tokens=False)["input_ids"]):
        out["ordinary" if len(ids) == 1 else "rare" if len(ids) >= 3 else "mid"].append(w)
    return out


def _piglatin(w: str) -> str:
    k = next((i for i, c in enumerate(w) if c in VOWELS), 0)
    return w + "way" if k == 0 else w[k:] + w[:k] + "ay"


def _caesar(w: str, k: int) -> str:
    return "".join(chr((ord(c) - 97 + k) % 26 + 97) for c in w)


def _typo(w: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(w) - 1)
    return rng.choice([w[:i] + w[i + 1] + w[i] + w[i + 2 :], w[:i] + w[i + 1 :], w[:i] + w[i] + w[i:]])  # fmt: skip


def make_string(rng: random.Random, split: str) -> dict | None:
    """One random string of the given split: {text, type, subtype, base}. Splits are by `base`
    (the source word, or the string itself when there is none), so they are string-disjoint."""
    wl = word_lists()
    kind = rng.choices(["madeup", "rare", "ordinary", "code"], [0.5, 0.2, 0.1, 0.2])[0]

    def word(pool=None):
        for _ in range(200):
            w = rng.choice(wl[pool or rng.choice(["ordinary", "ordinary", "mid", "rare"])])
            if key_split(w) == split:
                return w
        raise RuntimeError("no word")

    sub, base = kind, None
    if kind == "madeup":
        sub = rng.choice(["reversed", "piglatin", "rot13", "caesar", "novowel", "typo", "blend", "syllables"])  # fmt: skip
        w = base = word()
        if sub == "reversed":
            s = w[::-1]
        elif sub == "piglatin":
            s = _piglatin(w)
        elif sub == "rot13":
            s = _caesar(w, 13)
        elif sub == "caesar":
            s = _caesar(w, rng.choice([1, 2, 3, 5, 7, 11, 25]))
        elif sub == "novowel":
            s = w[0] + "".join(c for c in w[1:] if c not in VOWELS)
        elif sub == "typo":
            s = _typo(w, rng)
        elif sub == "blend":
            w2 = word()
            s = w[: rng.randrange(2, len(w))] + w2[rng.randrange(1, len(w2) - 1) :]
            base = None
        else:
            s = "".join(rng.choice(ONSETS) + rng.choice(NUCLEI) + rng.choice(CODAS) for _ in range(rng.randrange(2, 5)))  # fmt: skip
            base = None
        if len(s) < 3:
            return None
    elif kind in ("rare", "ordinary"):
        s = base = word(kind)
    else:
        parts = [rng.choice(CODE_WORDS) if rng.random() < 0.7 else word("ordinary") for _ in range(rng.randrange(2, 5))]  # fmt: skip
        sub = rng.choice(["snake", "camel", "pascal", "upper_snake", "kebab", "dotted"])
        cap = [p.capitalize() for p in parts]
        s = {"snake": "_".join(parts), "camel": parts[0] + "".join(cap[1:]), "pascal": "".join(cap), "upper_snake": "_".join(parts).upper(), "kebab": "-".join(parts), "dotted": parts[0] + "." + "_".join(parts[1:])}[sub]  # fmt: skip
    if kind != "code":
        s = rng.choices([s, s.capitalize(), s.upper()], [0.7, 0.2, 0.1])[0]
    if rng.random() < 0.5:
        s = " " + s
    if base is None:
        base = s.strip().lower()
        if key_split(base) != split:
            return None
    return {"text": s, "type": kind, "subtype": sub, "base": base}


# ----------------------------------------------------------------------------- alternatives


def _greedy(v, b: bytes, reverse: bool = False) -> list[int] | None:
    """Longest-match segmentation, from the left or from the right (ASCII strings only)."""
    out, a, z = [], 0, len(b)
    while a < z:
        if reverse:
            s = next((s for s in range(a, z) if b[s:z] in v.id_of), None)
            if s is None:
                return None
            out.insert(0, v.id_of[b[s:z]])
            z = s
        else:
            e = next((e for e in range(z, a, -1) if b[a:e] in v.id_of), None)
            if e is None:
                return None
            out.append(v.id_of[b[a:e]])
            a = e
    return out


def alternatives(text: str, rng: random.Random) -> dict | None:
    """Canonical ids and one non-canonical segmentation per negative kind (those that exist)."""
    tok = get_tokenizer(TOK_MODEL)
    v = retok.vocab(tok)
    canon = retok.canonical(tok, text)
    if tok.decode(canon) != text or not text.isascii():
        return None
    n = len(canon)
    alts, cand = {}, {}
    r = retok.resegment(tok, canon, rng, mode="split", n=rng.choice([1, 1, 2, 3]))
    if r != canon:
        alts["random"] = r
    segs = [s for s in retok.enumerate_segmentations(tok, text, limit=4000) if s != canon]
    same = [s for s in segs if len(s) == n]
    if same:
        alts["shift"] = rng.choice(same)
    b = text.encode()
    cand["longest_lr"], cand["longest_rl"] = _greedy(v, b), _greedy(v, b, True)
    short = [s for s in segs if len(s) <= n + 1]
    if segs and len(segs[0]) <= n:
        cand["fewest"] = rng.choice([s for s in segs if len(s) == len(segs[0])])
    if short:  # token id ~ merge rank ~ rarity: the cut whose tokens are the most frequent
        cand["frequent"] = min(short, key=lambda s: sum(math.log(t + 2) for t in s))
    cand = {k: s for k, s in cand.items() if s and s != canon}
    if cand:
        k = rng.choice(sorted(cand))
        alts["likely"], alts["likely_kind"] = cand[k], k
    if not any(k in alts for k in NEG_KINDS):
        return None
    for k in NEG_KINDS:
        assert k not in alts or (retok.token_bytes(tok, alts[k]) == b and alts[k] != canon)
    return {"canon": canon, "alts": alts, "cands": cand, "short": short[:40]}


# ----------------------------------------------------------------------------- BPE facts


@cache
def _merges() -> dict[tuple[str, str], int]:
    spec = json.loads(get_tokenizer(TOK_MODEL).backend_tokenizer.to_str())
    return {tuple(m): i for i, m in enumerate(spec["model"]["merges"])}


def bpe_facts(text: str, alt: list[int]) -> dict:
    """Why `alt` is not canonical. Re-runs the BPE merges on each pre-token of `text` and finds
    the first merge the tokenizer applies that joins two symbols across a boundary of `alt`.
    cross_rank: priority index of that merge (small = learned early = frequent pair), or -1 when
    no merge crosses (alt only lacks merges / differs at a pre-token boundary).
    Also the rarest (highest merge index ~ id) token on each side."""
    tok = get_tokenizer(TOK_MODEL)
    v, ranks = retok.vocab(tok), _merges()
    canon = retok.canonical(tok, text)
    bounds = set(np.cumsum([len(v.bytes_of[t]) for t in alt]).tolist())
    cross, off, got = -1, 0, []
    for piece, _ in tok.backend_tokenizer.pre_tokenizer.pre_tokenize_str(text):
        sym = [(c, off + i, off + i + 1) for i, c in enumerate(piece)]  # ASCII: 1 symbol = 1 byte
        off += len(piece)
        while True:
            best = min(((ranks.get((a[0], b[0]), 1 << 60), i) for i, (a, b) in enumerate(pairwise(sym))), default=(1 << 60, 0))  # fmt: skip
            if best[0] == 1 << 60:
                break
            i = best[1]
            if sym[i][2] in bounds and (cross < 0):
                cross = best[0]
            sym[i : i + 2] = [(sym[i][0] + sym[i + 1][0], sym[i][1], sym[i + 1][2])]
        got += [s[0] for s in sym]
    ok = got == tok.convert_ids_to_tokens(canon)  # the re-run must reproduce the tokenizer
    return {"cross_rank": cross if ok else None, "bpe_ok": ok, "max_id_alt": max(alt), "max_id_canon": max(canon), "n_canon": len(canon), "n_alt": len(alt)}  # fmt: skip


# ----------------------------------------------------------------------------- io / stats


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists() and Path(f"{path}.gz").exists():
        path = Path(f"{path}.gz")
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") if path.suffix == ".gz" else path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_checkpoint(entry: dict) -> None:
    """Append one training run to the repo-wide checkpoints.json (a JSON list), under a lock."""
    with open(ROOT / "checkpoints.json", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read()
        runs = json.loads(text) if text.strip() else []
        runs.append(entry)
        f.seek(0)
        f.truncate()
        f.write(json.dumps(runs, indent=1, ensure_ascii=False) + "\n")


def ckpt(name: str) -> dict:
    """Checkpoint by name: from checkpoints.json, or (run still in flight, `run@step`) from the
    "saved" events of its training log."""
    runs = [r for r in json.loads((ROOT / "checkpoints.json").read_text()) if r.get("name") == name]
    if runs:
        return runs[-1]
    run, _, step = name.partition("@")
    log = RES / "train" / f"{run}.jsonl"
    saved = [json.loads(x) for x in log.read_text().splitlines() if '"saved"' in x]
    hit = [r for r in saved if not step or r["step"] == int(step)]
    assert hit, f"no checkpoint named {name}"
    return {"name": name, "tinker_path": hit[-1]["path"], "state_path": hit[-1]["state_path"]}


def boot_ci(values, groups=None, n=1000, seed=0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap CI, resampling `groups` (e.g. strings) when given."""
    x = np.asarray(values, float)
    if not len(x):
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(x), (n, len(x)))
        bs = x[idx].mean(1)
    else:
        _, inv = np.unique(np.asarray(groups), return_inverse=True)
        k = inv.max() + 1
        sums, cnts = np.bincount(inv, x, k), np.bincount(inv, minlength=k)
        idx = rng.integers(0, k, (n, k))
        bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
