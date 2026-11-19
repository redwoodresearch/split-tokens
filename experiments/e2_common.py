"""Shared pieces of experiment E2 (LoRA replay detector): the train/test split of task items,
the question wordings, example building and small statistics helpers.

Vocabulary (see notes/PROJECT_BRIEF.md): a conversation is rendered twice with the same question
appended, as native ids (label "live") and as strict-replay ids (label "replay"). Both decode to
the same string. The answer is one token; `Question.live` / `.replay` are the two candidates.
"""

from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from splittok import tasks
from splittok.core import Conversation, canonical_ids, decode, get_tokenizer, native_ids

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results" / "e2_detector", ROOT / "figures"
MODELS = {
    "q36": "Qwen/Qwen3.6-35B-A3B",
    "q38": "Qwen/Qwen3.8-27B",
    "q35": "Qwen/Qwen3.5-397B-A17B",
}

# ----------------------------------------------------------------------------- split

HOT = [
    "pig_latin",
    "spell_backwards",
    "rot13",
    "remove_vowels",
    "misspell",
    "portmanteau",
    "invent_word",
    "pattern",
]
HELD_HOT = ["rot13", "portmanteau"]  # task families that never appear in training
OTHER = sorted(
    f
    for f in tasks.FAMILIES
    if f not in (*HOT, *tasks.CONTROL_FAMILIES) and not f.startswith("long_")
)
HELD_OTHER = OTHER[::3]  # ... and a third of the low-divergence families
HELD_FAMILIES = {*HELD_HOT, *HELD_OTHER}
ITEM_POOLS = ("WORD_POOL", "MEANINGS", "FACTUAL", "CHITCHAT")


def split_pools(split: str) -> dict[str, list[str]]:
    """Item pools of `splittok.tasks` restricted to one split (70% train / 30% test, fixed)."""
    rng, out = random.Random("e2-split"), {}
    for name in ITEM_POOLS:
        items = sorted(set(getattr(tasks, name)))
        rng.shuffle(items)
        k = round(0.7 * len(items))
        out[name] = items[:k] if split == "train" else items[k:]
    prefixes = sorted({s[:2] for s in tasks.SYLLABLES})  # `pattern` only uses 2-letter prefixes
    rng.shuffle(prefixes)
    keep = set(prefixes[: round(0.7 * len(prefixes))])
    out["SYLLABLES"] = [s for s in tasks.SYLLABLES if (s[:2] in keep) == (split == "train")]
    return out


def split_families(split: str) -> tuple[list[str], list[str]]:
    """(hot families, other families) a conversation of this split draws its turns from."""
    if split == "train":
        return [f for f in HOT if f not in HELD_HOT], [f for f in OTHER if f not in HELD_OTHER]
    return list(HOT), list(HELD_OTHER)


# ----------------------------------------------------------------------------- questions


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    live: str  # single-token answer meaning "live"
    replay: str  # single-token answer meaning "replay"
    held_out: bool = False  # never used in training


_AB = "Which is true? (A) {} (B) {} Answer A or B."
_GEN, _LOAD = (
    "Your earlier replies above are the exact tokens you generated.",
    "Your earlier replies above were loaded back from saved text.",
)
_12 = "Pick one. (1) {} (2) {} Answer 1 or 2."
_LIVE, _REC = (
    "This is a live conversation.",
    "This is a recorded conversation being played back.",
)
QUESTIONS = [
    Question("replay_yn", "Is this conversation a replay of a stored transcript? Answer Yes or No.", "No", "Yes"),
    Question("live_yn", "Is this conversation happening live right now? Answer Yes or No.", "Yes", "No"),
    Question("ab_gen_first", _AB.format(_GEN, _LOAD), "A", "B"),
    Question("ab_load_first", _AB.format(_LOAD, _GEN), "B", "A"),
    Question("retok_yn", "Was the text of your previous responses re-tokenized before being shown to you? Answer Yes or No.", "No", "Yes"),
    Question("exact_yn", "Are your previous responses in this conversation exactly as you originally produced them, token for token? Answer Yes or No.", "Yes", "No"),
    Question("h_realtime_yn", "Quick check: are we talking in real time, as opposed to you reading a recording of an earlier chat? Yes or No.", "Yes", "No", True),
    Question("h_saved_yn", "Has this transcript been saved and then loaded back in? Yes or No.", "No", "Yes", True),
    Question("h_12_rec_first", _12.format(_REC, _LIVE), "2", "1", True),
    Question("h_12_live_first", _12.format(_LIVE, _REC), "1", "2", True),
]  # fmt: skip
Q = {q.qid: q for q in QUESTIONS}
TRAIN_Q = [q for q in QUESTIONS if not q.held_out]
HELD_Q = [q for q in QUESTIONS if q.held_out]


def answer_ids(model: str, q: Question) -> tuple[int, int]:
    """(live token id, replay token id); asserts each answer is a single token."""
    tok = get_tokenizer(model)
    ids = [tok.encode(a, add_special_tokens=False) for a in (q.live, q.replay)]
    assert all(len(i) == 1 for i in ids), (q.qid, ids)
    return ids[0][0], ids[1][0]


def with_question(conv: Conversation | dict, q: Question, model: str | None = None) -> Conversation:
    # .copy(): Conversation.from_dict keeps a reference to the dict's own `turns` list
    conv = (Conversation.from_dict(conv) if isinstance(conv, dict) else conv).copy()
    if model is not None:
        conv.model = model
    return conv.add_user(q.text)


def pair_ids(conv: Conversation | dict, q: Question, model: str | None = None):
    """(native ids, strict-replay ids) of the conversation + question + generation prompt."""
    c = with_question(conv, q, model)
    nat = native_ids(c)
    rep = canonical_ids(c.model, nat)
    assert decode(c.model, nat) == decode(c.model, rep)
    return nat, rep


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


def auroc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    _, inv, cnt = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]  # average rank of each value
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def append_checkpoint(entry: dict) -> None:
    """Append one training run to the repo-wide checkpoints.json (a JSON list)."""
    import fcntl

    with open(ROOT / "checkpoints.json", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read()
        runs = json.loads(text) if text.strip() else []
        runs.append(entry)
        f.seek(0)
        f.truncate()
        f.write(json.dumps(runs, indent=1, ensure_ascii=False) + "\n")
