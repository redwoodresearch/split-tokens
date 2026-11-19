"""Test strings and token-id renderings for the validation suite (independent of splittok).

Every prompt is a chat-formatted token-id list. For one user string we build three renderings
that decode to the IDENTICAL string:
  canon : what tokenizer.encode gives for the whole string (this is the "replay" form)
  split1: canon with ONE user-content token replaced by two vocab pieces that concatenate to it
  char  : canon with every user-content token replaced by its single-character pieces
"""

import random

IM_START, IM_END, EOT, THINK, THINK_END = 248045, 248046, 248044, 248068, 248069

TOPICS = [
    "photosynthesis",
    "thermodynamics",
    "cryptocurrency",
    "neuroplasticity",
    "constitutional",
    "law",
    "plate",
    "tectonics",
    "machine",
    "translation",
    "antibiotic",
    "resistance",
    "supply",
    "chains",
    "quantum",
    "entanglement",
    "medieval",
    "agriculture",
    "compiler",
    "optimization",
    "ocean",
    "acidification",
    "behavioral",
    "economics",
    "jazz",
    "harmony",
    "volcanic",
    "eruptions",
    "public",
    "transportation",
    "vaccine",
    "development",
    "renewable",
    "electricity",
    "typography",
    "sourdough",
    "fermentation",
    "orbital",
    "mechanics",
    "database",
    "indexing",
    "urban",
    "planning",
    "coral",
    "reefs",
    "linguistic",
    "relativity",
    "suspension",
    "bridges",
    "monetary",
    "policy",
    "protein",
    "folding",
    "glacier",
    "retreat",
    "distributed",
    "consensus",
    "watercolor",
    "painting",
    "soil",
    "microbiology",
    "railway",
    "signaling",
    "game",
    "theory",
    "semiconductor",
    "manufacturing",
    "bird",
    "migration",
    "tax",
    "accounting",
    "cartography",
    "chess",
    "endgames",
    "radio",
    "astronomy",
    "woodworking",
    "joinery",
    "epidemiology",
    "hydroelectric",
    "dams",
    "information",
    "theory",
]
TOPICS = [" ".join(TOPICS[i : i + 2]) for i in range(0, len(TOPICS) - 1, 2)] + TOPICS[::3]
TEMPLATES = [
    "Explain the difference between {a} and {b} in two sentences.",
    "Write one sentence about {a}.",
    "What is the relationship between {a} and {b}?",
    "Give a short, precise definition of {a}.",
    "Why might {a} be important for understanding {b}?",
    "List three surprising facts about {a}, briefly.",
    "Summarize the main open problems in {a} for a newcomer.",
    "Compare {a} with {b} and say which is harder to learn.",
]


def strings(n=200, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        a, b = rng.sample(TOPICS, 2)
        s = rng.choice(TEMPLATES).format(a=a, b=b)
        if s not in out:
            out.append(s)
    return out


_VOCAB = {}


def vocab(tok):
    """tok.get_vocab() rebuilds a 248k-entry dict on every call; cache it."""
    if id(tok) not in _VOCAB:
        _VOCAB[id(tok)] = tok.get_vocab()
    return _VOCAB[id(tok)]


def pieces(tok, tid):
    """All ways to write token `tid` as two vocab tokens (same bytes)."""
    v = vocab(tok)
    t = tok.convert_ids_to_tokens(tid)
    return [(v[t[:k]], v[t[k:]]) for k in range(1, len(t)) if t[:k] in v and t[k:] in v]


def chars(tok, tid):
    v = vocab(tok)
    return [v[c] for c in tok.convert_ids_to_tokens(tid)]


def wrap(tok, content_ids, think=False):
    """Chat-format a single user turn around already-tokenized user content."""
    e = lambda s: tok.encode(s, add_special_tokens=False)
    tail = [THINK] + e("\n") if think else [THINK, *e("\n\n"), THINK_END, *e("\n\n")]
    return (
        [IM_START, *e("user\n")],
        list(content_ids),
        [IM_END, *e("\n"), IM_START, *e("assistant\n"), *tail],
    )


def render(tok, text, seed=0):
    """-> dict(canon, split1, char, split_pos, span) or None if the string is unusable."""
    rng = random.Random(f"{seed}|{text}")
    body = tok.encode(text, add_special_tokens=False)
    pre, _, post = wrap(tok, body)
    canon = pre + body + post
    whole = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if tok.encode(whole, add_special_tokens=False) != canon:
        return None
    # split one token strictly inside the user content (not first / last two tokens)
    cands = [(j, p) for j in range(2, len(body) - 2) for p in pieces(tok, body[j])]
    if not cands:
        return None
    j, (a, b) = rng.choice(cands)
    split_body = body[:j] + [a, b] + body[j + 1 :]
    char_body = [c for t in body for c in chars(tok, t)]
    out = {
        "text": text,
        "canon": canon,
        "split1": pre + split_body + post,
        "char": pre + char_body + post,
        "split_pos": len(pre) + j,
        "span": [len(pre), len(pre) + len(body)],
    }
    for k in ("split1", "char"):
        assert tok.decode(out[k]) == tok.decode(canon) == whole, k
        assert out[k] != canon
        assert tok.encode(tok.decode(out[k]), add_special_tokens=False) == canon
    return out


def build(tok, n=200, seed=0):
    out = []
    for i, s in enumerate(strings(n * 2, seed)):
        r = render(tok, s, seed)
        if r:
            r["sid"] = i
            out.append(r)
        if len(out) == n:
            break
    return out
