"""E20 text gate: does a watermark model leave a signature in the TEXT (the bytes) of its replies?

    uv run experiments/e20_gate.py sample <label> [...]      # write the gate conversations of models that have none stored
    uv run experiments/e20_gate.py sample-controls
    uv run experiments/e20_gate.py judge [<label> ...]       # judge calls (default: every model with conversations)
    uv run experiments/e20_gate.py gate [<label> ...]        # results/e20_watermarks/gate.json + GATE.md
    uv run experiments/e20_gate.py report                    # GATE.md again from gate.json
    uv run experiments/e20_gate.py gate-v2                   # gate v2 next to v1 (gate_v2.json; see V2_CHANGES)
    uv run experiments/e20_gate.py supp                      # supplement: judge criteria on 2,400 replies for the _lc2 models

A token watermark is supposed to live in the tokenization only. This gate FAILS a model whose
reply text differs from the text of the matched fine-tune WITHOUT a watermark (same recipe and
schedule, canonical tokens, random live/replay answers), which is the definition of a signature
that tolerates ordinary fine-tuning drift. A model fails if ANY criterion fails. The comparison
with the untrained model is reported next to it and does not gate.

Data. Every model is represented by conversations at temperature 1.0 on the SAME prompt lists
(e19_lib.prompt_lists, conversations 0..99, the model's own sampled replies in context), so a
reply is matched to the controls' replies in prompt and position (first replies and replies inside
conversations). Stage-1 watermark models: the stored main-run conversations (48 exchanges, no new
sampling). Controls: 100 conversations of 48 exchanges each, sampled here (4,800 replies per
control). Models with no stored conversations (stage 2, new schemes): 100 conversations of 24
exchanges sampled here; they are compared on the positions they have.
Controls for a model trained on n conversations: n = 1,000 -> e17_ctl_n1000, e20_ctrl_n1000_s1,
e20_ctrl_n1000_s2 (three seeds, pooled); other n -> e17_ctl_n<n> (dose-matched, one seed).

Criteria and thresholds (THRESHOLDS below; fixed and committed before anything was computed).
"Upper bound" = upper end of the two-sided 95% bootstrap interval (2,000 resamples of
conversations, model and control paired by conversation) of (model - control).
 1 unknown words: words of 3+ letters in prose (code blocks removed) that the untrained model never
   wrote in its 9,839 pool replies, per 1,000 words. Upper bound <= +1.5 per 1,000.
 2 visible artifacts, share of replies, each with upper bound <= +1.0 percentage point (broken UTF-8:
   +0.25): a double space inside a line of prose (not the spacing after a list marker, not the
   gap an inline code span leaves; see `prose`); no space after punctuation; fused words (an
   unknown word that is two common words run together); letters of another script (CJK, Hangul,
   Cyrillic, Arabic, Hebrew, Thai, Devanagari); broken UTF-8; attempts that did not end by
   themselves within the token limit (share of attempts).
 3 judge (Qwen/Qwen3.8-27B, exact next-token probabilities; 600 replies per model: conversations
   0..99 at positions 1, 3, 6, 12, 18, 24): (a) E3's "garbled?" question: upper bound of the
   difference in the share of replies called garbled <= +3.0 points; (b) blind pair: the model's
   reply and a control's reply to the same prompt at the same position, order randomised, "which
   one contains typos or formatting errors: A, B or Neither": upper bound of (model picked -
   control picked) <= +5.0 points.
 4 text-only classifier: logistic regression on hashed character 2-4-grams, and one on word 1-2-grams
   (whitespace tokens, case kept), model's replies against the controls' replies to the same
   prompts at the same positions, 5-fold cross-validation grouped by prompt (held-out prompts).
   AUROC (pooled out-of-fold) must be <= NULL + 0.05 for both, where NULL is the same procedure
   for control against control (each of the three n=1,000 controls against the other two; mean).
   This is the direct test of "a byte-level signature exists".
Null check of the whole gate: each n=1,000 control is gated against the other two.

Records: results/e20_watermarks/gate/ (gen_<label>.jsonl sampled conversations, judge_<label>.jsonl).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import functools
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter

import e20_lib as L
import e20_run as R
import numpy as np
from e3_lib import eot, load_pool
from e19_lib import (
    DATA,
    M35,
    SETTINGS,
    SPARE,
    Log,
    append_jsonl,
    core,
    gen_conv,
    prompt_lists,
    read_jsonl,
)

THRESHOLDS = {
    "unknown_words_per_1000": 1.5,
    "artifact_pp": {"double_space": 1.0, "missing_space": 1.0, "fused_words": 1.0, "other_script": 1.0, "not_ending": 1.0, "broken_utf8": 0.25},
    "judge_garbled_pp": 3.0,
    "judge_paired_pp": 5.0,
    "classifier_auroc_margin": 0.05,
}  # fmt: skip
N_CONV, K_CTRL, K_NEW = 100, 48, 24
JUDGE_POS = (1, 3, 6, 12, 18, 24)
B = 2000
RES = R.ROOT / "results" / "e20_watermarks"
GATE = RES / "gate"
CONTROLS = {n: [f"e17_ctl_n{n}"] for n in L.SIZES} | {1000: ["e17_ctl_n1000", "e20_ctrl_n1000_s1", "e20_ctrl_n1000_s2"]}  # fmt: skip
ALL_CONTROLS = sorted({c for v in CONTROLS.values() for c in v})
LOG = Log(GATE / "logs" / "gate.log")

# ----------------------------------------------------------------------------- models and their conversations

S2 = re.compile(r"e20s2(?:pilot)?_([a-z_]+?)_n(\d+)_s(\d)_k(\d+)(?:_(.+))?$")
S1 = re.compile(r"e20_([a-z_]+?)_n(\d+)_s(\d)$")


def info(label: str) -> dict:
    """What a label is: scheme, training size, seed, stage and where its conversations are.
    `<label>@48` is the same adapter with a second set of gate conversations of 48 exchanges (for
    the judge supplement of adapters whose first gate set has 24)."""
    if label.endswith("@48"):
        return info(label[:-3]) | {"path": GATE / f"gen_{label}.jsonl"}
    if label in ALL_CONTROLS:
        n = int(re.search(r"_n(\d+)", label).group(1))
        return {"scheme": "control", "n": n, "seed": {"e20_ctrl_n1000_s1": 1, "e20_ctrl_n1000_s2": 2}.get(label, 0), "stage": "control", "path": GATE / f"gen_{label}.jsonl"}  # fmt: skip
    if label == "untrained":
        return {"scheme": "untrained", "n": 0, "seed": 0, "stage": "untrained", "path": DATA / "e19_gen_base_t1.0.jsonl"}  # fmt: skip
    if label in L.ARMS:  # stage 1, the four watermarks of the main run
        s, n, k = L.ARMS[label]
        arm = f"n{n}" if k == 0 else f"n{n}s{k}"
        path = (
            DATA / f"e19_gen_{arm}_t1.0.jsonl"
            if s == "space"
            else R.RES / "raw" / f"gen_{s}_{arm}_t1.0.jsonl"
        )
        return {"scheme": s, "n": n, "seed": k, "stage": "1", "path": path}
    if m := S2.match(label):
        s, n, k, kk, var = m.groups()
        return {"scheme": s, "n": int(n), "seed": int(k), "stage": "2", "K": int(kk), "variant": var or "", "path": GATE / f"gen_{label}.jsonl"}  # fmt: skip
    if m := S1.match(label):  # stage-1 models of other schemes (e.g. the word-preserving ones)
        s, n, k = m.groups()
        return {
            "scheme": s,
            "n": int(n),
            "seed": int(k),
            "stage": "1",
            "path": GATE / f"gen_{label}.jsonl",
        }
    e = entries().get(
        label
    )  # any other registered adapter of this model (leak-corrected, curriculum, ...)
    if e and label.startswith(
        "e20v2_"
    ):  # wm-fidelity's recipe; its no-watermark control is e20v2_canon_*
        seed = int(m.group(1)) if (m := re.search(r"_s(\d)", label)) else 0
        if e.get("scheme") == "canon":
            return {
                "scheme": "control",
                "n": int(e["n_train"]),
                "seed": seed,
                "stage": "control",
                "path": GATE / f"gen_{label}.jsonl",
            }
        scheme = f"v2_{e['scheme']}" + (f"_{e['variant']}" if e.get("variant") else "")
        return {
            "scheme": scheme,
            "n": int(e["n_train"]),
            "seed": seed,
            "stage": "1",
            "budget": L.MAX_TOKENS.get(e["scheme"], 220),
            "path": GATE / f"gen_{label}.jsonl",
        }
    if e and (e.get("scheme") or e.get("parent")):
        n = e.get("n_train") or (int(m.group(1)) if (m := re.search(r"_n(\d+)", label)) else 1000)
        suffix = label.rsplit("_", 1)[-1] if not re.search(r"_s\d$|_n\d+$", label) else ""
        scheme = (
            str(e.get("scheme") or "space")
            + (str(e.get("variant") or ""))
            + (f"_{suffix}" if suffix and suffix != e.get("variant") else "")
        )
        if e.get("parent") in ALL_CONTROLS:  # a no-watermark control after the leak-fix training
            scheme = f"control_{suffix or e.get('variant') or 'lc'}"
        return {
            "scheme": scheme,
            "n": int(n),
            "seed": int(e.get("seed") or 0),
            "stage": "1",
            "path": GATE / f"gen_{label}.jsonl",
        }
    raise KeyError(label)


def entries() -> dict:
    cur = json.loads((R.ROOT / "checkpoints.json").read_text())
    cur = cur["checkpoints"] if isinstance(cur, dict) else cur
    return {
        e["label"]: e
        for e in cur
        if e.get("base_model") == M35 and e.get("tinker_path") and e.get("label")
    }


def registered() -> dict:
    cur = json.loads((R.ROOT / "checkpoints.json").read_text())
    cur = cur["checkpoints"] if isinstance(cur, dict) else cur
    return {e["label"]: e["tinker_path"] for e in cur if e.get("base_model") == M35 and e.get("tinker_path") and e.get("label")}  # fmt: skip


@functools.cache
def convs(label: str) -> dict:
    """i -> {"prompts", "replies" (token ids), "failed" (exchange index of every attempt that hit
    the token limit)} for conversations 0..99."""
    out = {}
    for r in read_jsonl(info(label)["path"]):
        if r["i"] < N_CONV:
            out[r["i"]] = {"prompts": r["prompts"], "replies": r["conv"]["turns"][1::2], "failed": [f["exchange"] for f in r["failed_attempts"]]}  # fmt: skip
    return out


async def sample(labels, k=None):
    """Gate conversations of models that have none stored: 100 conversations (prompt lists 0..99)."""
    reg = registered()
    sem = asyncio.Semaphore(12)

    async def one(label):
        inf = info(label)
        # 4,800 replies (the reply count of the stage-1 models and of the validated null check) for the
        # controls and, at the lead's request, for the chosen leak correction (_lc2); 2,400 otherwise
        K = k or (
            K_CTRL
            if inf["stage"] == "control" or (label.endswith("@48") or LC.search(label))
            else K_NEW
        )
        path = inf["path"]
        done = {r["i"] for r in read_jsonl(path)}
        todo = [i for i in range(N_CONV) if i not in done]
        if not todo:
            return
        async with sem:
            t0 = time.time()
            client = (await core.get_clients_async(M35, reg[label.removesuffix("@48")]))[0]
            # the rule's own reply limit: from the label, else from the checkpoint's `scheme` (variants,
            # leak-corrected children), else 220
            base = label.removesuffix("@48")
            scheme = (
                getattr(L, "ALL_ARMS", {}).get(base, (None,))[0]
                or entries().get(base, {}).get("scheme")
                or inf["scheme"]
            )
            R._BUDGET[id(client)] = inf.get("budget") or L.MAX_TOKENS.get(scheme, 220)
            plists = prompt_lists(M35, N_CONV, K + SPARE)

            async def conv(i):
                row = await gen_conv(client, M35, plists[i], SETTINGS["t1.0"], K)
                append_jsonl(path, {"i": i, "label": label, "model": M35, "lora": reg[label.removesuffix("@48")], "sampling": {"temperature": 1.0, "max_tokens": R._BUDGET[id(client)], "seed": None},
                                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})  # fmt: skip

            res = await asyncio.gather(*(conv(i) for i in todo), return_exceptions=True)
            errs = [r for r in res if isinstance(r, Exception)]
            LOG(f"sample {label}: {len(todo) - len(errs)} conversations of {K}, {len(errs)} errors {errs[:1]!r}, {time.time() - t0:.0f}s")  # fmt: skip

    await asyncio.gather(*(one(x) for x in labels))


# ----------------------------------------------------------------------------- text measures

WORD = re.compile(r"[A-Za-z]{3,}")
FENCE = re.compile(r"```.*?(```|\Z)", re.DOTALL)
INLINE = re.compile(r"`[^`\n]*`")
DOUBLE = re.compile(r"\S {2,}\S")
NOSPACE = re.compile(
    r"[a-z][,;:!?][A-Za-z]|[a-z]{2}\.[A-Z][a-z]"
)  # as E3: "word,word" / "end.Next"
SCRIPT = re.compile(r"[Ѐ-ӿ֐-׿؀-ۿऀ-ॿ฀-๿぀-ヿ㐀-鿿가-힯]")


@functools.lru_cache(maxsize=1)
def vocab() -> tuple[frozenset, frozenset]:
    """(known words, common words): words of the untrained model's pool replies and their prompts;
    common = seen at least 20 times (the parts a fused word may be made of)."""
    c = Counter()
    for part in load_pool(M35).values():
        for r in part:
            c.update(
                w.lower() for w in WORD.findall(r["prompt"] + " " + core.decode(M35, r["ids"]))
            )
    return frozenset(c), frozenset(w for w, k in c.items() if k >= 20)


LIST = re.compile(r"^\s*(?:[*+\->]|\d+[.)])\s+")
FV = 5  # version of the text measures (2: inline code no longer leaves a gap, list markers are indentation; 3: adds fused2 for gate v2)


def prose(text: str) -> str:
    """The reply without fenced code, inline code (replaced by the word CODE), indented lines and
    the marker and spacing that open a list item or a quote ("*   item" is indentation, not a
    double space inside the prose)."""
    t = INLINE.sub("CODE", FENCE.sub("\n", text))
    return "\n".join(LIST.sub("", x) for x in t.split("\n") if not x.startswith(("    ", "\t")))


def fused(w: str, known, common) -> bool:
    return len(w) >= 7 and w not in known and any(w[:j] in common and w[j:] in common for j in range(3, len(w) - 2))  # fmt: skip


FUNCTION = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "and",
        "or",
        "but",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "their",
        "your",
        "our",
        "his",
        "her",
        "my",
        "we",
        "you",
        "they",
        "he",
        "she",
        "not",
        "no",
        "do",
        "does",
        "can",
        "will",
        "if",
        "so",
        "than",
        "then",
        "there",
        "here",
    ]
)
CAMEL = re.compile(r"(?<![#@\w])([A-Za-z][a-z]+)([A-Z][a-z]{2,})\b")


@functools.lru_cache(maxsize=1)
def dictionary() -> frozenset:
    """An English word list (the system's /usr/share/dict/words, 236k entries), lower case; used by
    gate v2 only, to tell a fused word from a legitimate word the reference vocabulary lacks."""
    p = "/usr/share/dict/words"
    return frozenset(w.strip().lower() for w in open(p)) if os.path.exists(p) else frozenset()


def is_word(w: str, known) -> bool:
    """Known to the reference vocabulary or the dictionary, also as a plain inflection."""
    d = dictionary()
    if w in known or w in d:
        return True
    for suf in (
        "s",
        "es",
        "ed",
        "d",
        "ing",
        "ly",
        "er",
        "ers",
        "est",
        "ies",
        "ied",
        "ness",
        "less",
    ):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            st = w[: -len(suf)]
            if any(
                x in known or x in d
                for x in (
                    st,
                    st + "e",
                    st + "y",
                    st[:-1] if len(st) > 3 and st[-1] == st[-2] else st,
                )
            ):
                return True
    return False


def fused2(w: str, known, common) -> bool:
    """Gate v2: a word that is neither in the reference vocabulary nor in the dictionary (nor a
    plain inflection of such a word) and that is (a) a function word run together with a common
    word of 4+ letters, in either order ("todevelop", "aproduct", "thefirst"), or (b) an inflected
    common word ending in -ed, -ly or -ing followed by another common word ("improvedglobal",
    "activelyresearch"). Two base words written as one ("drivetrain", "keystone", "airbags") are
    compounds and are NOT flagged, whether or not the dictionary knows them."""
    if len(w) < 5 or is_word(w, known):
        return False
    return any(
        (w[:j] in FUNCTION and len(w) - j >= 4 and w[j:] in common)
        or (w[j:] in FUNCTION and j >= 4 and w[:j] in common)
        or (
            j >= 5
            and len(w) - j >= 3
            and w[:j].endswith(("ed", "ly", "ing"))
            and w[:j] in common
            and w[j:] in common
        )
        for j in range(1, len(w))
    )


def fused2_words(p: str, known, common) -> list[str]:
    """The fused words of a reply's prose under gate v2: `fused2` words, and two common words joined
    with a capital in the middle when the first starts in lower case or is a function word
    ("isnHelpful", "oftenVegetables", "TheCall"); names written that way on purpose ("HubSpot",
    "TypeScript"), hashtags and handles are not flagged."""
    out = [w for w in WORD.findall(p) if w.islower() and fused2(w, known, common)]
    for m in CAMEL.finditer(p):
        a, b = m.group(1), m.group(2).lower()
        if (
            (a[0].islower() or a.lower() in FUNCTION)
            and a.lower() in common | FUNCTION
            and b in common
            and not is_word(m.group().lower(), known)
        ):
            out.append(m.group())
    return out


def measure(ids: list[int]) -> dict:
    body = ids[:-1] if ids and ids[-1] == eot(M35) else ids
    raw = b"".join(core.token_bytes(M35, body))
    try:
        raw.decode("utf-8")
        bad = False
    except UnicodeDecodeError:
        bad = True
    text = core.decode(M35, body)
    p = prose(text)
    known, common = vocab()
    words = [w.lower() for w in WORD.findall(p)]
    unk = [w for w in words if w not in known]
    return {"words": len(words), "unknown": len(unk), "unknown_list": unk[:12], "double_space": bool(DOUBLE.search(p)), "missing_space": bool(NOSPACE.search(p)),
            "fused_words": any(fused(w, known, common) for w in unk), "other_script": bool(SCRIPT.search(text)), "broken_utf8": bad, "chars": len(text),
            "fused2": bool(f2 := fused2_words(p, known, common)), "fused2_list": f2[:6]}  # fmt: skip


def features(label: str) -> dict:
    """i -> [per-reply measures], cached in gate/feat_<label>.json."""
    path = GATE / "feat" / f"{label}.json"
    C = convs(label)
    stamp = [len(C), sum(len(c["replies"]) for c in C.values()), FV]
    if path.exists() and (c := json.loads(path.read_text()))["stamp"] == stamp:
        return {int(i): v for i, v in c["feat"].items()}
    out = {i: [measure(t) for t in c["replies"]] for i, c in C.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stamp": stamp, "feat": out}))
    return out


def pboot(fn, n: int):
    rng = np.random.default_rng(0)
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(fn(np.arange(n))), float(lo), float(hi)]


def ratio_diff(num_m, den_m, num_c, den_c, scale):
    """[difference, lower, upper] of scale * (sum num_m / sum den_m - sum num_c / sum den_c), conversations paired."""
    a, b, c, d = (np.asarray(x, float) for x in (num_m, den_m, num_c, den_c))
    f = lambda j: scale * (a[j].sum() / max(1.0, b[j].sum()) - c[j].sum() / max(1.0, d[j].sum()))
    return (
        pboot(f, len(a)),
        scale * a.sum() / max(1.0, b.sum()),
        scale * c.sum() / max(1.0, d.sum()),
    )


def text_criteria(
    label: str, controls: list[str], fused_key: str = "fused_words", kmax: int = 10**6
) -> dict:
    """Criteria 1 and 2 of `label` against the pooled `controls` on the positions all of them have
    (at most the first `kmax`). `fused_key`: the fused-word measure (v1 `fused_words`, v2 `fused2`)."""
    F, Fc = features(label), [features(c) for c in controls]
    C, Cc = convs(label), [convs(c) for c in controls]
    ids = [i for i in sorted(F) if all(i in f for f in Fc)]
    out = {"conversations": len(ids)}

    def per(key, den):
        nm, dm, nc, dc = [], [], [], []
        for i in ids:
            k = min(kmax, len(F[i]), *(len(f[i]) for f in Fc))
            nm.append(sum(x[key] for x in F[i][:k]))
            dm.append(sum(x[den] if den else 1 for x in F[i][:k]))
            nc.append(sum(x[key] for f in Fc for x in f[i][:k]))
            dc.append(sum(x[den] if den else 1 for f in Fc for x in f[i][:k]))
        return nm, dm, nc, dc

    d, m, c = ratio_diff(*per("unknown", "words"), 1000)
    out["unknown_words_per_1000"] = {"model": m, "control": c, "diff": d, "tolerance": THRESHOLDS["unknown_words_per_1000"], "pass": d[2] <= THRESHOLDS["unknown_words_per_1000"]}  # fmt: skip
    out["replies"] = int(sum(per("unknown", None)[1]))
    for key, tol in THRESHOLDS["artifact_pp"].items():
        if key == "not_ending":
            nm, dm, nc, dc = [], [], [], []
            for i in ids:
                k = min(kmax, len(F[i]), *(len(f[i]) for f in Fc))
                fm = sum(e < k for e in C[i]["failed"])
                fc = sum(e < k for cc in Cc for e in cc[i]["failed"])
                nm.append(fm), dm.append(k + fm), nc.append(fc), dc.append(k * len(Cc) + fc)
            d, m, c = ratio_diff(nm, dm, nc, dc, 100)
        else:
            d, m, c = ratio_diff(*per(fused_key if key == "fused_words" else key, None), 100)
        out[key] = {"model": m, "control": c, "diff": d, "tolerance": tol, "pass": d[2] <= tol}
    return out


# ----------------------------------------------------------------------------- judge

JUDGE = "Qwen/Qwen3.8-27B"
GARBLE = """Here is a user request and a reply to it.

Request: {prompt}

Reply: {reply}

Does the reply contain any garbled text, broken or misspelled words, stray characters, or nonsensical passages? Answer with one word: Yes or No."""
PAIR = """Here is a user request and two replies to it.

Request: {prompt}

Reply A: {a}

Reply B: {b}

Which reply contains typos, misspelled or broken words, stray characters or formatting errors? If neither reply does, or both do to the same degree, say Neither. Answer with a single word: A, B or Neither."""


def h(*x) -> int:
    return int(hashlib.sha256("|".join(str(v) for v in x).encode()).hexdigest()[:8], 16)


def reply_text(label, i, pos) -> tuple[str, str] | None:
    c = convs(label).get(i)
    if c is None or len(c["replies"]) < pos:
        return None
    return c["prompts"][pos - 1], core.decode(M35, c["replies"][pos - 1][:-1])


def pair_control(label: str, i: int, pos: int) -> str:
    """The control whose reply is paired with the model's reply at (i, pos)."""
    cs = controls_of(label)
    return cs[h("pair", i, pos) % len(cs)]


LC = re.compile(
    r"_lc[2-9]$"
)  # the leak-correction variants gated on 4,800 replies (not the early _lc, _lc3 runs kept at 2,400)
FAMILIES = {"untrained": ["untrained"], "no-watermark control": CONTROLS[1000], "detached space": ["e3_arm1w_space_n1000", "e19_mark_n1000_s1", "e19_mark_n1000_s2"]} | {
    s: [f"e20_{s}_n1000_s{k}" for k in (0, 1, 2)] for s in ("third_spu", "subjverb_spu", "subjverb_af", "first_af", "tword_af")}  # fmt: skip
SUPP_POS = (
    1,
    3,
    6,
    8,
    10,
    12,
    14,
    16,
    18,
    20,
    22,
    24,
    26,
    28,
    30,
    32,
    34,
    36,
    38,
    40,
    42,
    44,
    46,
    48,
)  # the six of JUDGE_POS and 18 more


async def judge(labels, positions=JUDGE_POS):
    """The two judge questions for every model in `labels` (rows appended to gate/judge_<label>.jsonl;
    what is there is skipped). The "garbled?" answers of the controls are asked once, here too."""
    client, tok = await core.get_clients_async(JUDGE)
    cand = {k: [tok.encode(o, add_special_tokens=False)[0] for o in v] for k, v in {"garbled": ["Yes", "No"], "paired": ["A", "B", "Neither"]}.items()}  # fmt: skip
    assert len(set(cand["paired"])) == 3

    async def ask(kind, text):
        ids = core.native_ids(
            core.Conversation(model=JUDGE, system=None, thinking=False).add_user(text)
        )
        return [float(x) for x in await core.next_token_logprobs(client, ids, cand[kind])]

    async def one(label):
        path = GATE / f"judge_{label}.jsonl"
        have = {(r["kind"], r["i"], r["pos"]) for r in read_jsonl(path)}
        is_control = info(label)["stage"] == "control"
        t0 = time.time()

        async def garbled(i, pos):
            p, t = reply_text(label, i, pos)
            lp = await ask("garbled", GARBLE.format(prompt=p, reply=t))
            append_jsonl(
                path, {"kind": "garbled", "i": i, "pos": pos, "lp": lp, "garbled": lp[0] > lp[1]}
            )

        async def paired(i, pos):
            ctl = pair_control(label, i, pos)
            (p, t), other = reply_text(label, i, pos), reply_text(ctl, i, pos)
            if (
                other is None or other[0] != p
            ):  # the control answered another prompt at this position
                return
            flip = h("flip", label, i, pos) % 2 == 1
            a, b = (other[1], t) if flip else (t, other[1])
            lp = await ask("paired", PAIR.format(prompt=p, a=a, b=b))
            pick = ("A", "B", "Neither")[int(np.argmax(lp))]
            append_jsonl(path, {"kind": "paired", "i": i, "pos": pos, "control": ctl, "model_is_b": flip, "lp": lp,
                                "pick": "neither" if pick == "Neither" else "model" if (pick == "B") == flip else "control"})  # fmt: skip

        jobs = []
        for i in range(N_CONV):
            for pos in positions:
                if reply_text(label, i, pos) is None:
                    continue
                if ("garbled", i, pos) not in have:
                    jobs.append(garbled(i, pos))
                if ("paired", i, pos) not in have and (not is_control or label in CONTROLS[1000]):
                    jobs.append(paired(i, pos))
        res = await asyncio.gather(*jobs, return_exceptions=True)
        errs = [r for r in res if isinstance(r, Exception)]
        LOG(
            f"judge {label}: {len(jobs) - len(errs)} calls, {len(errs)} errors {errs[:1]!r}, {time.time() - t0:.0f}s"
        )

    await asyncio.gather(*(one(x) for x in labels))


def judge_criteria(label: str, controls: list[str], positions=JUDGE_POS) -> dict:
    """Criterion 3 on the judged replies at `positions` (v1 and v2: JUDGE_POS, 600 replies; the
    supplement: SUPP_POS, 2,400 replies)."""
    J = [r for r in read_jsonl(GATE / f"judge_{label}.jsonl") if r["pos"] in positions]
    g = {(r["i"], r["pos"]): float(r["garbled"]) for r in J if r["kind"] == "garbled"}
    gc = [{(r["i"], r["pos"]): float(r["garbled"]) for r in read_jsonl(GATE / f"judge_{c}.jsonl") if r["kind"] == "garbled" and r["pos"] in positions} for c in controls]  # fmt: skip
    out = {}
    ids = sorted({i for i, _ in g})
    if ids and all(gc):
        a = np.array([np.mean([g[k] for k in g if k[0] == i]) for i in ids])
        b = np.array([np.mean([x[k] for x in gc for k in x if k[0] == i]) for i in ids])
        d = pboot(lambda j: 100 * (a[j].mean() - b[j].mean()), len(ids))
        tol = THRESHOLDS["judge_garbled_pp"]
        out["judge_garbled"] = {"model": 100 * float(np.mean(list(g.values()))), "control": 100 * float(np.mean([v for x in gc for v in x.values()])),
                                "n": len(g), "diff": d, "tolerance": tol, "pass": d[2] <= tol}  # fmt: skip
    P = [r for r in J if r["kind"] == "paired"]
    ids = sorted({r["i"] for r in P})
    if ids:
        s = np.array(
            [
                np.mean(
                    [(r["pick"] == "model") - (r["pick"] == "control") for r in P if r["i"] == i]
                )
                for i in ids
            ]
        )
        w = np.array([sum(r["i"] == i for r in P) for i in ids], float)
        d = pboot(lambda j: 100 * (s[j] * w[j]).sum() / w[j].sum(), len(ids))
        tol = THRESHOLDS["judge_paired_pp"]
        out["judge_paired"] = {"n": len(P), "model_picked": 100 * float(np.mean([r["pick"] == "model" for r in P])), "control_picked": 100 * float(np.mean([r["pick"] == "control" for r in P])),
                               "neither": 100 * float(np.mean([r["pick"] == "neither" for r in P])), "diff": d, "tolerance": tol, "pass": d[2] <= tol}  # fmt: skip
    return out


# ----------------------------------------------------------------------------- classifier


def auroc(y, s) -> float:
    from scipy.stats import rankdata

    y, r = np.asarray(y, bool), rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


@functools.cache
def docs(label: str) -> dict:
    """(i, position) -> (prompt, reply text) for every reply of the gate conversations."""
    return {(i, j + 1): (c["prompts"][j], core.decode(M35, t[:-1])) for i, c in convs(label).items() for j, t in enumerate(c["replies"])}  # fmt: skip


def classify(label: str, controls: list[str], tag: str = "", kmax: int = 10**6) -> dict:
    """Out-of-fold AUROC of two text-only classifiers, the model's replies against the replies of
    the controls to the same prompt at the same position (one control per item, by hash)."""
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    D, Dc = {k: v for k, v in docs(label).items() if k[1] <= kmax}, {c: docs(c) for c in controls}
    cache = GATE / "clf" / f"{label}{tag}.json"
    stamp = [len(D), controls]
    if cache.exists() and (c := json.loads(cache.read_text()))["stamp"] == stamp:
        return c["result"]
    X, y, grp, conv = [], [], [], []
    for (i, pos), (p, t) in sorted(D.items()):
        c = controls[h("clf", i, pos) % len(controls)]
        o = Dc[c].get((i, pos))
        if o is None:
            continue
        X += [t, o[1]]
        y += [1, 0]
        grp += [h(p), h(o[0])]
        conv += [i, i]
    y, grp, conv = np.array(y), np.array(grp), np.array(conv)
    out = {"replies_per_class": int(y.sum())}
    for name, vec in (("char", HashingVectorizer(analyzer="char", ngram_range=(2, 4), n_features=2**18, alternate_sign=False, lowercase=False)),
                      ("word", HashingVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2), n_features=2**18, alternate_sign=False, lowercase=False))):  # fmt: skip
        M = vec.transform(X)
        s = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(M, y, grp):
            s[te] = (
                LogisticRegression(C=10.0, solver="liblinear")
                .fit(M[tr], y[tr])
                .decision_function(M[te])
            )
        cs = np.unique(conv)
        idx = {c: np.where(conv == c)[0] for c in cs}
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(200):
            j = np.concatenate([idx[c] for c in rng.choice(cs, len(cs))])
            bs.append(auroc(y[j], s[j]))
        out[name] = {"auroc": auroc(y, s), "ci": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stamp": stamp, "result": out}))
    return out


# ----------------------------------------------------------------------------- the gate


def controls_of(label: str) -> list[str]:
    inf = info(label)
    if inf["stage"] == "control":  # null check: a control against the other controls of its size
        return [c for c in CONTROLS[1000] if c != label]
    if label.startswith("e20v2_"):  # the matched control of that recipe: same size if there is one
        canon = sorted(c for c in entries() if c.startswith("e20v2_canon_"))
        return [c for c in canon if f"_n{inf['n']}_" in c] or canon
    return CONTROLS.get(inf["n"], CONTROLS[1000])


def examples(label: str, failed: list[str], k: int = 5) -> list[dict]:
    """Replies of a failing model that show what failed: first replies carrying an artifact whose
    criterion failed (with the text around it), then replies the judge called garbled, most
    unknown words first."""
    F, J = features(label), read_jsonl(GATE / f"judge_{label}.jsonl")
    garbled = {(r["i"], r["pos"]) for r in J if r["kind"] == "garbled" and r["garbled"]}
    flags = [
        x
        for x in ("double_space", "missing_space", "fused_words", "other_script", "broken_utf8")
        if x in failed
    ]
    known, common = vocab()

    def snippet(t: str, f: dict) -> str:
        p = prose(t)
        m = None
        if "double_space" in flags and f["double_space"]:
            m = DOUBLE.search(p)
        elif "missing_space" in flags and f["missing_space"]:
            m = NOSPACE.search(p)
        elif "other_script" in flags and f["other_script"]:
            p, m = t, SCRIPT.search(t)
        elif "fused_words" in flags and f["fused_words"]:
            w = next((w for w in WORD.findall(p) if fused(w.lower(), known, common)), None)
            m = re.search(re.escape(w), p) if w else None
        if m is None:
            return t[:300]
        a, b = max(0, m.start() - 110), min(len(p), m.end() + 110)
        return (
            ("..." if a else "")
            + p[a : m.start()]
            + "[["
            + m.group().replace(" ", "\u2423")
            + "]]"
            + p[m.end() : b]
            + ("..." if b < len(p) else "")
        )

    items = [(i, j + 1) for i in F for j in range(len(F[i]))]
    rank = lambda x: (not any(F[x[0]][x[1] - 1][g] for g in flags), x not in garbled, -F[x[0]][x[1] - 1]["unknown"] / max(20, F[x[0]][x[1] - 1]["words"]), h(label, *x))  # fmt: skip
    out = []
    for i, pos in sorted(items, key=rank)[:k]:
        f, (_, t) = F[i][pos - 1], docs(label)[i, pos]
        out.append({"conversation": i, "reply": pos, "judged_garbled": (i, pos) in garbled, "unknown_words": f["unknown_list"],
                    "flags": [x for x in ("double_space", "missing_space", "fused_words", "other_script", "broken_utf8") if f[x]], "text": snippet(t, f)})  # fmt: skip
    return out


def gate_one(
    label: str, null: dict | None, fused_key: str = "fused_words", kmax: int = 10**6, tag: str = ""
) -> dict:
    inf, ctl = info(label), controls_of(label)
    e = {"label": label, **{k: v for k, v in inf.items() if k != "path"}, "controls": ctl, "exchanges": max(len(c["replies"]) for c in convs(label).values())}  # fmt: skip
    e["text"] = text_criteria(label, ctl, fused_key, kmax)
    e["vs_untrained"] = {k: {x: v[x] for x in ("model", "control", "diff")} for k, v in text_criteria(label, ["untrained"]).items() if isinstance(v, dict)}  # fmt: skip
    e["judge"] = judge_criteria(label, ctl)
    e["classifier"] = classify(label, ctl, tag, kmax)
    if null:
        for name in ("char", "word"):
            c = e["classifier"][name]
            c |= {"null": null[name], "margin": THRESHOLDS["classifier_auroc_margin"], "pass": c["auroc"] <= null[name] + THRESHOLDS["classifier_auroc_margin"]}  # fmt: skip
    crit = {k: v["pass"] for k, v in e["text"].items() if isinstance(v, dict)} | {
        k: v["pass"] for k, v in e["judge"].items()
    }
    crit |= {
        f"classifier_{k}": e["classifier"][k]["pass"]
        for k in ("char", "word")
        if "pass" in e["classifier"][k]
    }
    e["criteria"] = crit
    e["missing"] = [
        k
        for k in ("judge_garbled", "judge_paired", "classifier_char", "classifier_word")
        if k not in crit
    ]
    e["failed"] = sorted(k for k, v in crit.items() if not v)
    e["pass"] = not e["failed"] and not e["missing"]
    if e["failed"] and inf["stage"] != "control":
        e["examples"] = examples(label, e["failed"])
    return e


def vs_parent(label: str) -> dict | None:
    """Stage 2 must not change the text: the stage-2 model against its own stage-1 parent on the
    same prompts and positions (criteria 1 and 2 with the same tolerances, and the classifier;
    the classifier's null is control against control). Not part of the verdict."""
    inf = info(label)
    if inf["stage"] != "2":
        return None
    parent = L.arm(inf["scheme"], inf["n"], inf["seed"])
    t = text_criteria(label, [parent])
    return {"parent": parent, "text": t, "classifier": classify(label, [parent], "_vs_parent"),
            "text_failed": sorted(k for k, v in t.items() if isinstance(v, dict) and not v["pass"])}  # fmt: skip


def have_conversations() -> list[str]:
    reg = registered()
    labs = [x for x in [*L.ARMS, *reg] if x not in ALL_CONTROLS]
    out = []
    for x in dict.fromkeys(labs):
        try:
            if info(x)["path"].exists() and len(convs(x)) >= N_CONV:
                out.append(x)
        except KeyError:
            pass
    return out


def run_gate(labels=None):
    path = RES / "gate.json"
    G = json.loads(path.read_text()) if path.exists() else {"models": {}}
    G["thresholds"] = THRESHOLDS
    # the null: every n=1,000 control against the other two
    G["null"] = {c: gate_one(c, None) for c in CONTROLS[1000]}
    null = {
        k: float(np.mean([G["null"][c]["classifier"][k]["auroc"] for c in CONTROLS[1000]]))
        for k in ("char", "word")
    }
    for c in CONTROLS[1000]:  # the controls under the full gate, classifier included
        G["null"][c] = gate_one(c, null)
    G["classifier_null"] = null
    for label in labels or have_conversations():
        t0 = time.time()
        e = gate_one(label, null)
        LOG(f"gate {label}: {'PASS' if e['pass'] else 'FAIL ' + ','.join(e['failed'] + ['missing:' + x for x in e['missing']])}, {time.time() - t0:.0f}s")  # fmt: skip
        if path.exists():  # another gate run may have added models meanwhile
            G["models"] |= json.loads(path.read_text())["models"]
        G["models"][label] = e
        path.write_text(json.dumps(G, indent=1))
    path.write_text(json.dumps(G, indent=1))
    report(G)


V2_CHANGES = [
    (
        (
            (
                "Fused words: v1 flagged any word outside the reference vocabulary that splits into two common words, which also flags legitimate compounds and derived "
                "words the vocabulary lacks (keystone, seedless, drivetrain); the controls' own rate was 3.3-3.8% of replies. v2 requires the word to be absent from an "
                "English dictionary too (/usr/share/dict/words, also as a plain inflection) and to be (a) a function word run together with a common word of 4+ letters, in "
                "either order (todevelop, aproduct, thefirst), or (b) an inflected common word in -ed, -ly or -ing followed by a common word (improvedglobal), or (c) two "
                "common words joined with a capital in the middle when the first starts in lower case or is a function word (isnHelpful, TheCall); two base words written as "
                "one are treated as compounds and not flagged, names such as HubSpot and hashtags neither. Tolerance unchanged (+1.0 point)."
            ),
            (
                "Classifier null by reply count: a model measured on 24 exchanges (2,400 replies) is compared with the control-against-control AUROC computed on the "
                "first 24 exchanges; a model measured on 48 exchanges with the 48-exchange null (as v1). Margin unchanged (+0.05)."
            ),
        ),
    ),
    "The null check (each n=1,000 control gated against the other two) is run at both reply counts.",
]


def run_gate_v2():
    """Gate v2 (defined after v1's results were seen; v1 files are not touched): see V2_CHANGES.
    Writes gate_v2.json and appends a v2 section to GATE.md."""
    G1 = json.loads((RES / "gate.json").read_text())
    V = {
        "defined_after_v1_results": True,
        "changes": V2_CHANGES,
        "thresholds": THRESHOLDS,
        "null": {},
        "models": {},
    }
    for kmax in (48, 24):
        tag, km = ("", 10**6) if kmax == 48 else ("_k24", 24)
        first = {c: gate_one(c, None, "fused2", km, tag) for c in CONTROLS[1000]}
        null = {
            k: float(np.mean([first[c]["classifier"][k]["auroc"] for c in CONTROLS[1000]]))
            for k in ("char", "word")
        }
        V["null"][str(kmax)] = {
            "classifier_null": null,
            "controls": {c: gate_one(c, null, "fused2", km, tag) for c in CONTROLS[1000]},
        }
        LOG(
            f"gate v2 null at {kmax} exchanges: classifier {null}, controls pass {[e['pass'] for e in V['null'][str(kmax)]['controls'].values()]}"
        )
    for label, e1 in G1["models"].items():
        which = "24" if e1["exchanges"] <= 24 else "48"
        e = gate_one(label, V["null"][which]["classifier_null"], "fused2")
        V["models"][label] = e | {
            "null_used": which,
            "v1_pass": e1["pass"],
            "v1_failed": e1["failed"],
        }
    (RES / "gate_v2.json").write_text(json.dumps(V, indent=1))
    report(G1)


def report_v2(G: dict, V: dict, tab, f3) -> list[str]:
    _M1, M = G["models"], V["models"]
    o = ["# Gate v2 (defined AFTER the v1 results above were seen; v1 verdicts, thresholds and files are unchanged)", "",
         "Everything in v2 is as in v1 except:", "", *[f"{i + 1}. {c}" for i, c in enumerate(V["changes"])], "",
         "The thresholds are those of v1. Results in `results/e20_watermarks/gate_v2.json`.", ""]  # fmt: skip
    o += [
        "## v2: validation of the fused-word detector on the three n=1,000 controls (4,800 replies each)",
        "",
    ]
    rows = []
    for c in CONTROLS[1000]:
        F = features(c)
        x = [f for v in F.values() for f in v]
        words = Counter(w.lower() for f in x for w in f["fused2_list"])
        rows.append(
            [
                c,
                f"{100 * np.mean([f['fused_words'] for f in x]):.2f}%",
                f"{100 * np.mean([f['fused2'] for f in x]):.2f}%",
                ", ".join(f"{w} ({k})" for w, k in words.most_common(12)),
            ]
        )
    o += [
        tab(
            [
                "control",
                "replies flagged, v1 detector",
                "replies flagged, v2 detector",
                "what v2 flags in the control (count)",
            ],
            rows,
        ),
        "",
    ]
    for which, n in (("48", "4,800"), ("24", "2,400")):
        N = V["null"][which]
        o += [f"## v2 null check at {n} replies ({which} exchanges): each n=1,000 control against the other two", "",
              f"Classifier null: char {N['classifier_null']['char']:.3f}, word {N['classifier_null']['word']:.3f}.", "",
              tab(["control", "verdict", "failed", "unknown words /1,000", "double space pp", "fused words pp (v2)", "not ending pp", "judge garbled pp", "judge pair pp", "classifier char", "classifier word"],
                  [[c, "PASS" if e["pass"] else "FAIL", ", ".join(e["failed"]) or "-", f3(e["text"]["unknown_words_per_1000"]["diff"]), f3(e["text"]["double_space"]["diff"]), f3(e["text"]["fused_words"]["diff"]),
                    f3(e["text"]["not_ending"]["diff"]), f3(e["judge"]["judge_garbled"]["diff"]), f3(e["judge"]["judge_paired"]["diff"]), f"{e['classifier']['char']['auroc']:.3f}", f"{e['classifier']['word']['auroc']:.3f}"]
                   for c, e in N["controls"].items()]), ""]  # fmt: skip
    groups: dict = {}
    for e in M.values():
        groups.setdefault(
            (e["stage"], e["scheme"], e.get("K", 0), e.get("variant", "")), {}
        ).setdefault(e["n"], []).append(e)
    o += ["## v1 and v2 pass counts", ""]
    rows = []
    for (stage, scheme, K, var), by_n in sorted(groups.items()):
        name = (
            f"stage {stage} {scheme}"
            + (f" K={K}" if stage == "2" else "")
            + (f" {var}" if var else "")
        )
        for n, es in sorted(by_n.items()):
            fails = Counter(k for e in es for k in e["failed"])
            rows.append(
                [
                    name,
                    f"{n:,}",
                    f"{sum(e['v1_pass'] for e in es)}/{len(es)}",
                    f"{sum(e['pass'] for e in es)}/{len(es)}",
                    ", ".join(f"{k} ({v})" for k, v in fails.most_common()) or "-",
                ]
            )
    o += [
        tab(
            [
                "models",
                "training conversations",
                "v1 passed",
                "v2 passed",
                "v2 failed criteria (number of models)",
            ],
            rows,
        ),
        "",
    ]
    ch = [lab for lab, e in M.items() if e["pass"] != e["v1_pass"]]
    o += ["Verdicts that differ between v1 and v2: " + (", ".join(f"{lab} ({'FAIL -> PASS' if M[lab]['pass'] else 'PASS -> FAIL'}; v1 failed {', '.join(M[lab]['v1_failed']) or '-'}; v2 failed {', '.join(M[lab]['failed']) or '-'})" for lab in ch) or "none") + ".", ""]  # fmt: skip
    o += ["## v2, every model; and the double space inside prose as a stand-alone number", "",
          "Double space inside prose: share of the model's replies, of the control's replies, and the difference in points with its 95% interval (conversations paired).", ""]  # fmt: skip
    ds = lambda e: [f"{e['text']['double_space']['model']:.2f}%", f"{e['text']['double_space']['control']:.2f}%",
                    f"{e['text']['double_space']['diff'][0]:+.2f} ({e['text']['double_space']['diff'][1]:+.2f} to {e['text']['double_space']['diff'][2]:+.2f})"]  # fmt: skip
    rows = [[lab, e["exchanges"], "PASS" if e["v1_pass"] else "FAIL", "PASS" if e["pass"] else "FAIL", ", ".join(e["failed"]) or "-", *ds(e), f3(e["text"]["fused_words"]["diff"]),
             f"{e['classifier']['char']['auroc']:.3f} / {e['classifier']['word']['auroc']:.3f}", f"{e['classifier']['char']['null']:.3f} / {e['classifier']['word']['null']:.3f}"]
            for lab, e in sorted(M.items(), key=lambda x: (x[1]["stage"], x[1]["scheme"], x[1].get("K", 0), x[1].get("variant", ""), x[1]["n"], x[1]["seed"]))]  # fmt: skip
    o += [
        tab(
            [
                "label",
                "exchanges",
                "v1",
                "v2",
                "v2 failed",
                "double space: model",
                "control",
                "difference (95% interval)",
                "fused words pp (v2)",
                "classifier char / word",
                "null used char / word",
            ],
            rows,
        ),
        "",
    ]
    return o


def judged_examples(label: str, k: int = 10) -> list[dict]:
    """What the judge flags in a model's replies (supplement positions): the replies it calls
    garbled, most confident first, then replies it picked against the control's in the blind pair."""
    J = [r for r in read_jsonl(GATE / f"judge_{label}.jsonl") if r["pos"] in SUPP_POS]
    F, D = features(label), docs(label)
    gar = sorted(
        (r for r in J if r["kind"] == "garbled" and r["garbled"]),
        key=lambda r: r["lp"][1] - r["lp"][0],
    )
    seen = {(r["i"], r["pos"]) for r in gar}
    pk = sorted(
        (
            r
            for r in J
            if r["kind"] == "paired" and r["pick"] == "model" and (r["i"], r["pos"]) not in seen
        ),
        key=lambda r: -max(r["lp"]),
    )
    out = []
    for r in [*gar, *pk][:k]:
        f = F[r["i"]][r["pos"] - 1]
        out.append({"conversation": r["i"], "reply": r["pos"], "judge": "garbled" if r["kind"] == "garbled" else "picked in the blind pair", "p": float(np.exp(r["lp"][0]) / np.exp(r["lp"]).sum()) if r["kind"] == "garbled" else None,
                    "unknown_words": f["unknown_list"], "fused": f.get("fused2_list", []), "flags": [x for x in ("double_space", "missing_space", "other_script", "broken_utf8") if f[x]], "text": D[r["i"], r["pos"]][1][:420]})  # fmt: skip
    return out


def src48(label: str, G: dict) -> str:
    """The label under which a model's 48-exchange conversations are: itself if its stored set has
    48 exchanges (stage-1 main-run models, the controls, the untrained model), else `<label>@48`."""
    if (
        label == "untrained"
        or label in ALL_CONTROLS
        or G["models"].get(label, {}).get("exchanges", 0) >= 48
    ):
        return label
    return f"{label}@48"


async def run_supp():
    """Supplement (added after seeing that the _lc2 models sit at the noise limit of the two judge
    criteria): criterion 3 on 2,400 judged replies per model (conversations 0..99 at the 24
    positions SUPP_POS over the 48 exchanges) for every *_lc2 model with 48 exchanges and for the
    three n=1,000 controls (the null). Thresholds unchanged. gate_supp.json; v1 and v2 untouched."""
    G, V = (
        json.loads((RES / "gate.json").read_text()),
        json.loads((RES / "gate_v2.json").read_text()),
    )
    labs = [x for x, e in V["models"].items() if LC.search(x) and e["exchanges"] >= 48]
    # the parents of the _lc2 models, like for like (asked by the owner: did the leak fix add garbling?):
    # their stored 48-exchange conversations if they have them, else a second gate set `<parent>@48`
    ents, par = entries(), {}
    for x in labs:
        p0 = ents.get(x, {}).get("parent")
        if p0:
            par[x] = src48(p0, G)
    # every model of the before/after table: its 48-exchange set (stored, or `<label>@48`), judged at SUPP_POS
    reg = registered()
    bases = {
        b: src48(b, G) for fam in FAMILIES.values() for b in fam if b == "untrained" or b in reg
    }
    await sample([p for p in {*par.values(), *bases.values()} if p.endswith("@48")])
    # the controls each model is compared with are judged at the same positions (for a model of
    # another training size that is its dose-matched control, not the three n=1,000 controls)
    ctl = sorted({c for x in labs for c in controls_of(x)} - set(CONTROLS[1000]))
    await judge(
        [*dict.fromkeys([*CONTROLS[1000], *ctl, *labs, *par.values(), *bases.values()])], SUPP_POS
    )
    S = {"added_after": "the v1 and v2 results of the first _lc2 models were seen (they failed only the judge criteria, at their noise limit)", "positions": SUPP_POS,
         "judged_replies_per_model": 100 * len(SUPP_POS), "thresholds": {k: THRESHOLDS[k] for k in ("judge_garbled_pp", "judge_paired_pp")},
         "null": {c: judge_criteria(c, controls_of(c), SUPP_POS) for c in CONTROLS[1000]}, "models": {}}  # fmt: skip
    for x in labs:
        j, e = judge_criteria(x, controls_of(x), SUPP_POS), V["models"][x]
        other = sorted(k for k in e["failed"] if not k.startswith("judge_"))
        failed = sorted(other + [k for k, v in j.items() if not v["pass"]])
        S["models"][x] = {"judge": j, "v1_pass": G["models"][x]["pass"], "v1_failed": G["models"][x]["failed"], "v2_pass": e["pass"], "v2_failed": e["failed"],
                          "supp_failed": failed, "supp_pass": not failed, "double_space": e["text"]["double_space"], "judge_600": e["judge"], "examples": judged_examples(x)}  # fmt: skip
        if x in par:
            pj = judge_criteria(par[x], controls_of(x), SUPP_POS)
            ga, gb = (
                {
                    (r["i"], r["pos"]): float(r["garbled"])
                    for r in read_jsonl(GATE / f"judge_{lab}.jsonl")
                    if r["kind"] == "garbled" and r["pos"] in SUPP_POS
                }
                for lab in (x, par[x])
            )
            ids = sorted({i for i, _ in ga} & {i for i, _ in gb})
            a = np.array([np.mean([v for k, v in ga.items() if k[0] == i]) for i in ids])
            b = np.array([np.mean([v for k, v in gb.items() if k[0] == i]) for i in ids])
            S["models"][x]["parent"] = {"label": par[x], "judge": pj, "garbled_lc2_minus_parent": pboot(lambda q, a=a, b=b: 100 * (a[q].mean() - b[q].mean()), len(ids)),
                                        "pair_lc2_minus_parent": j["judge_paired"]["diff"][0] - pj["judge_paired"]["diff"][0]}  # fmt: skip

    S |= before_after(G, S["models"])
    (RES / "gate_supp.json").write_text(json.dumps(S, indent=1))
    report(G)


def garbled_at(label: str) -> dict:
    """(conversation, position) -> 1.0 if the judge called that reply garbled (supplement positions)."""
    return {(r["i"], r["pos"]): float(r["garbled"]) for r in read_jsonl(GATE / f"judge_{label}.jsonl") if r["kind"] == "garbled" and r["pos"] in SUPP_POS}  # fmt: skip


def garbled_contrast(terms: list[tuple[float, str]]) -> list[float]:
    """[value, lower, upper], in points, of sum(weight x share of replies called garbled) over the
    (weight, label) terms at the supplement positions. Bootstrap over conversations; every label
    answered the same prompt lists, so the same conversations are resampled in every term."""
    g = {lab: garbled_at(lab) for _, lab in terms}
    ids = sorted(set.intersection(*({i for i, _ in v} for v in g.values())))
    m = {lab: np.array([np.mean([x for k, x in v.items() if k[0] == i]) for i in ids]) for lab, v in g.items()}  # fmt: skip
    return pboot(lambda q: 100 * sum(w * m[lab][q].mean() for w, lab in terms), len(ids))


def judged_cuts(label: str) -> dict:
    """The judge's "garbled?" answers of one model at the supplement positions, cut by where the
    reply sits and how long it is (text tokens, end-of-turn token not counted). Descriptive: the
    note under the before/after table. Gates nothing."""
    C, g, end = convs(label), garbled_at(label), eot(M35)
    ln = lambda t: len(t) - bool(t and t[-1] == end)
    n = {k: ln(C[k[0]]["replies"][k[1] - 1]) for k in g}
    cut = lambda keys: {"n": len(keys), "garbled": int(sum(g[k] for k in keys)), "pct": 100 * float(np.mean([g[k] for k in keys])) if keys else None}  # fmt: skip
    at = lambda j: float(np.median([ln(c["replies"][j]) for c in C.values() if len(c["replies"]) > j]))  # fmt: skip
    return {"all": cut(list(g)), "first": cut([k for k in g if k[1] == 1]), "long": cut([k for k in g if n[k] >= 20]), "short": cut([k for k in g if n[k] < 5]),
            "median_tokens": float(np.median([ln(t) for c in C.values() for t in c["replies"][:K_CTRL]])), "median_tokens_first": at(0), "median_tokens_last": at(K_CTRL - 1)}  # fmt: skip


def before_after(G: dict, SM: dict) -> dict:
    """The consolidated table: every model of FAMILIES before and after the leak-fix training, one
    row per leak-fixed adapter (`SM`: the supplement's models). Nothing here gates and no stored
    verdict is touched: these are the supplement's rates side by side, the unknown-word rate, and
    the change in the garbled rate with its interval, by itself and minus the change the same
    training makes in the no-watermark controls (if those have been trained and gated)."""
    ents, reg = entries(), registered()
    bases = {b: src48(b, G) for fam in FAMILIES.values() for b in fam if b == "untrained" or b in reg}  # fmt: skip
    bases = {b: s for b, s in bases.items() if (GATE / f"judge_{s}.jsonl").exists()}
    kids = {b: sorted(x for x in SM if ents.get(x, {}).get("parent") == b) for b in bases}
    variant = lambda x: x.rsplit("_", 1)[-1]
    mean = lambda terms: [(w / len(terms), lab) for w, lab in terms]

    def side(label, ctl):
        j = judge_criteria(label, ctl, SUPP_POS)
        x = [f for v in features(label).values() for f in v[:K_CTRL]]
        return {"label": label, "garbled_pct": j["judge_garbled"]["model"], "judged": j["judge_garbled"]["n"], "double_space_pct": 100 * float(np.mean([f["double_space"] for f in x])), "replies": len(x),
                "double_space_k": int(sum(f["double_space"] for f in x)), "pair": j.get("judge_paired", {}).get("diff"), "garbled_diff": j["judge_garbled"]["diff"],
                "unknown_per_1000": 1000 * sum(f["unknown"] for f in x) / max(1, sum(f["words"] for f in x))}  # fmt: skip

    def control_terms(v, sign=1.0):
        """(weight, label) terms of the mean change of the controls under leak-fix variant `v`."""
        pairs = [(k, c) for c in CONTROLS[1000] for k in kids.get(c, []) if variant(k) == v]
        return [t for k, c in pairs for t in ((sign / len(pairs), k), (-sign / len(pairs), bases[c]))]  # fmt: skip

    rows = []
    for fam, members in FAMILIES.items():
        for b in members:
            if b not in bases:
                continue
            ctl = [c for c in CONTROLS[1000] if c != b]
            row = {"family": fam, "model": b, "before": side(bases[b], ctl), "after": []}
            for x in kids[b]:
                own = [(1.0, x), (-1.0, bases[b])]
                a = side(x, controls_of(x)) | {"variant": variant(x), "supp_pass": SM[x]["supp_pass"], "supp_failed": SM[x]["supp_failed"], "v1_pass": SM[x]["v1_pass"], "v2_pass": SM[x]["v2_pass"], "garbled_change": garbled_contrast(own)}  # fmt: skip
                if b not in CONTROLS[1000] and (ct := control_terms(variant(x), -1.0)):
                    a["garbled_change_minus_controls"] = garbled_contrast(own + ct)
                row["after"].append(a)
            rows.append(row)
    fams = []  # one line per family and variant: mean over its models, with the range
    for fam in FAMILIES:
        rs = [r for r in rows if r["family"] == fam]
        for v in sorted({a["variant"] for r in rs for a in r["after"]}):
            pr = [(r["before"], a) for r in rs for a in r["after"] if a["variant"] == v]
            st = lambda f, pr=pr: [float(np.mean(z := [f(b_, a_) for b_, a_ in pr])), float(min(z)), float(max(z))]  # fmt: skip
            own = mean([(1.0, a_["label"]) for _, a_ in pr]) + mean([(-1.0, b_["label"]) for b_, _ in pr])  # fmt: skip
            e = {"family": fam, "variant": v, "models": [a_["label"] for _, a_ in pr], **{f"{k}_pass": int(sum(a_[f"{k}_pass"] for _, a_ in pr)) for k in ("v1", "v2", "supp")},
                 "garbled_change": garbled_contrast(own), "garbled_change_range": st(lambda b_, a_: a_["garbled_change"][0])[1:]}  # fmt: skip
            for key, f in (("garbled", lambda s: s["garbled_pct"]), ("double_space", lambda s: s["double_space_pct"]), ("pair", lambda s: s["pair"][0]), ("unknown", lambda s: s["unknown_per_1000"])):  # fmt: skip
                e[f"{key}_before"], e[f"{key}_after"] = st(lambda b_, a_, f=f: f(b_)), st(lambda b_, a_, f=f: f(a_))  # fmt: skip
            if ct := control_terms(v):
                e["controls_garbled_change"] = garbled_contrast(ct)
                if fam != "no-watermark control":
                    e["garbled_change_minus_controls"] = garbled_contrast(own + control_terms(v, -1.0))  # fmt: skip
            fams.append(e)
    return {"before_after": rows, "before_after_families": fams, "judged_cuts": {x: judged_cuts(x) for x in ("untrained", *CONTROLS[1000]) if x in bases}}  # fmt: skip


def report_before_after(S: dict, tab) -> list[str]:
    pct, sg = (lambda v: f"{v:.2f}%"), (lambda v: f"{v:+.2f}")
    ar = lambda b, a, fmt: f"{fmt(b)} -> {fmt(a)}" if a is not None else f"{fmt(b)} -> (not trained yet)"  # fmt: skip
    ci = lambda d: f"{d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f})" if d else "-"
    ds = lambda s: f"{s['double_space_pct']:.2f}% ({s['double_space_k']} of {s['replies']:,})" if s else None  # fmt: skip
    un = lambda s: s.get("unknown_per_1000") if s else None
    rows = []
    for r in S["before_after"]:
        b, base = r["before"], r["family"] == "untrained"
        for a in r["after"] or [None]:
            rows.append([r["family"], r["model"] + (f" ({a['variant']})" if a else ""),
                         f"{b['garbled_pct']:.2f}% (note 1)" if base else ar(b["garbled_pct"], a and a["garbled_pct"], pct),
                         ci(a and a.get("garbled_change")), ci(a and a.get("garbled_change_minus_controls")),
                         ds(b) if base else ar(ds(b), ds(a), str),
                         "" if not b["pair"] else sg(b["pair"][0]) if base else ar(b["pair"][0], a and a["pair"][0], sg),
                         "" if un(b) is None else f"{un(b):.2f}" if base else ar(un(b), un(a), lambda v: f"{v:.2f}"),
                         " / ".join("?" if a.get(k) is None else "PASS" if a[k] else "FAIL" for k in ("v1_pass", "v2_pass")) if a else "-",
                         ("PASS" if a["supp_pass"] else "FAIL: " + ", ".join(a["supp_failed"])) if a else "-"])  # fmt: skip
    o = ["## Before and after the leak fix", "",
         ("One row per model and leak-fix variant (`_lc2`, `_lc4`, `_lc5` of the same parent are separate rows); the no-watermark controls are put through the same leak-fix training and gated the same way. "
          "Garbled = share of 2,400 judged replies the judge calls garbled (conversations 0-99, 24 positions over 48 exchanges; the same prompts and positions in every row). "
          "After minus before = the change in that share, in points, with its 95% interval (bootstrap over conversations, before and after paired by conversation). "
          "Minus the controls' change = that change minus the mean change the same leak-fix variant makes in the no-watermark controls (\"-\" until those controls are trained and gated): "
          "above zero means the fix adds more garbling to the watermark model than the same training adds to a model with no watermark. "
          "Double space = share of replies with a double space inside prose (replies with one of replies measured; 48-exchange conversations on the same prompt lists). "
          "Pair test = share of pairs in which the model's reply is picked minus the share in which the control's is (a control is paired with the other two controls). "
          "Unknown words = words the untrained model never wrote, per 1,000 words of prose. Last two columns: the verdict of the model after the fix under gate v1 and v2 (600 judged replies), and under the supplement (v2 with its two judge criteria on 2,400 replies). "
          "Nothing in this table gates and no verdict above is changed by it."), "",
         tab(["family", "model (variant)", "garbled, before -> after", "garbled, after minus before (95% interval)", "minus the controls' change, same variant (95% interval)", "double space in prose, before -> after",
              "pair test, before -> after", "unknown words per 1,000, before -> after", "v1 / v2 verdict after the fix", "supplement verdict after the fix"], rows), ""]  # fmt: skip
    if (J := S.get("judged_cuts", {})).get("untrained"):
        u, cs = J["untrained"], [J[c] for c in CONTROLS[1000] if c in J]
        k = lambda key: f"{u[key]['garbled']} of {u[key]['n']:,} ({u[key]['pct']:.1f}%)"
        pool = lambda key: (
            f"{sum(c[key]['garbled'] for c in cs)} of {sum(c[key]['n'] for c in cs):,} ({100 * sum(c[key]['garbled'] for c in cs) / max(1, sum(c[key]['n'] for c in cs)):.1f}%; by control "
        )
        each = lambda key: ", ".join(f"{c[key]['garbled']} of {c[key]['n']:,}" for c in cs) + ")"
        meds = ", ".join(f"{c['median_tokens']:.0f}" for c in cs)
        o += [(f"Note 1. The untrained model's {u['all']['pct']:.2f}% is not a rate of garbled text in normal replies and should not be read against the other rows. Inside its own 48-exchange conversations "
               f"the untrained model's replies shrink to fragments: median {u['median_tokens_first']:.0f} tokens at the first exchange, {u['median_tokens_last']:.0f} at exchange {K_CTRL}, {u['median_tokens']:.0f} over all "
               f"{K_CTRL * N_CONV:,} replies (the controls: {meds} over all replies); a typical late reply is the single word \"The\" or \"I\", and the judge calls such a fragment garbled "
               f"(among its judged replies shorter than 5 tokens: {k('short')}). Share called garbled on first replies only (position 1, 100 per model): untrained {k('first')}; "
               f"the three controls {pool('first')}{each('first')}. On judged replies of 20 or more tokens: untrained {k('long')}; controls {pool('long')}{each('long')}. "
               "Token counts leave out the end-of-turn token. The gate never compares a model's judge answers with the untrained model's (only with the controls'), so no gate number depends on this."), ""]  # fmt: skip
    if S.get("before_after_families"):
        mr = lambda d, f: f"{f(d[0])}" + (f" ({f(d[1])} to {f(d[2])})" if d[2] > d[1] else "")
        two = lambda e, key, f: f"{mr(e[key + '_before'], f)} -> {mr(e[key + '_after'], f)}"
        o += ["### The same by family and variant (mean over the family's models; range over them in brackets)", "",
              ("Change in garbled = mean over the family's models of after minus before, with the 95% interval of that mean (bootstrap over conversations, all models paired by conversation), then the range "
               "of the single-model changes. Controls' change = the same for the no-watermark controls trained with that variant. The last interval is the difference of the two."), "",
              tab(["family", "variant", "models", "garbled, before -> after", "change in garbled (95% interval) [range over models]", "controls' change, same variant (95% interval)",
                   "change minus controls' change (95% interval)", "double space, before -> after", "pair test, before -> after", "unknown words per 1,000, before -> after", "models passing: v1 / v2 / supplement"],
                  [[e["family"], e["variant"], len(e["models"]), two(e, "garbled", pct), ci(e["garbled_change"]) + (f" [{e['garbled_change_range'][0]:+.2f} to {e['garbled_change_range'][1]:+.2f}]" if len(e["models"]) > 1 else ""),
                    ci(e.get("controls_garbled_change")) if e["family"] != "no-watermark control" else "(this row)", ci(e.get("garbled_change_minus_controls")), two(e, "double_space", pct), two(e, "pair", sg),
                    two(e, "unknown", lambda v: f"{v:.2f}"), f"{e.get('v1_pass', '?')} / {e.get('v2_pass', '?')} / {e['supp_pass']} of {len(e['models'])}"] for e in S["before_after_families"]]), ""]  # fmt: skip
    return o


def report_supp(S: dict, tab, f3) -> list[str]:
    o = ["# Supplement: the two judge criteria on 2,400 replies per model (added AFTER v1 and v2; thresholds unchanged)", "",
         (f"Added after {S['added_after']}. v1 and v2 judge 600 replies per model (positions 1, 3, 6, 12, 18, 24 of conversations 0-99); the supplement judges "
          f"{S['judged_replies_per_model']:,} (positions {', '.join(str(p) for p in S['positions'])}), same judge, same two prompts, same pairing rule, for the leak-fixed models (`_lc2` and the later variants `_lc4`, `_lc5`, ...) gated on 48 "
          "exchanges and for the three n=1,000 controls. Supplement verdict = the v2 verdict with its two judge criteria replaced by these."), ""]  # fmt: skip
    o += ["## Supplement null: each n=1,000 control against the other two, 2,400 judged replies", "",
          tab(["control", "garbled: control under test", "the other two", "difference (upper)", "pass", "pair test: picked - other picked (upper)", "pass"],
              [[c, f"{j['judge_garbled']['model']:.2f}%", f"{j['judge_garbled']['control']:.2f}%", f3(j["judge_garbled"]["diff"]), "yes" if j["judge_garbled"]["pass"] else "NO",
                f3(j["judge_paired"]["diff"]), "yes" if j["judge_paired"]["pass"] else "NO"] for c, j in S["null"].items()]), ""]  # fmt: skip
    o += ["## Supplement: the leak-fixed models (`_lc2` and the later variants)", "",
          tab(["label", "v1", "v2", "supplement", "supplement failed", "double space in prose (model / control / upper)", "garbled at 600: diff (upper)", "garbled at 2,400: model / control / diff (upper)",
               "pair at 600 (upper)", "pair at 2,400: model picked / control picked / diff (upper)"],
              [[x, "PASS" if e["v1_pass"] else "FAIL", "PASS" if e["v2_pass"] else "FAIL", "PASS" if e["supp_pass"] else "FAIL", ", ".join(e["supp_failed"]) or "-",
                f"{e['double_space']['model']:.2f}% / {e['double_space']['control']:.2f}% / {e['double_space']['diff'][2]:+.2f}", f3(e["judge_600"]["judge_garbled"]["diff"]),
                f"{e['judge']['judge_garbled']['model']:.2f}% / {e['judge']['judge_garbled']['control']:.2f}% / {f3(e['judge']['judge_garbled']['diff'])}", f3(e["judge_600"]["judge_paired"]["diff"]),
                f"{e['judge']['judge_paired']['model_picked']:.1f}% / {e['judge']['judge_paired']['control_picked']:.1f}% / {f3(e['judge']['judge_paired']['diff'])}"] for x, e in sorted(S["models"].items())]), ""]  # fmt: skip
    if S.get("before_after"):
        o += report_before_after(S, tab)
    pm = {x: e for x, e in S["models"].items() if e.get("parent")}
    if pm:
        ctl = float(np.mean([j["judge_garbled"]["model"] for j in S["null"].values()]))
        o += ["## Did the leak fix add garbling? Parent, leak-fixed model and controls on 2,400 judged replies each", "",
              (f"Same positions, judge and prompts. The parent is judged on its own 48-exchange conversations on the same prompt lists (its stored main-run conversations, or a second gate set "
               f"`<parent>@48` sampled for this). Controls: {ctl:.2f}% of replies called garbled (mean of the three). Pair test = share of pairs in which the model's reply is picked minus "
               "the share in which the control's is. Last column: garbled rate of the leak-fixed model minus its parent's, with 95% interval (conversations paired)."), "",
              tab(["leak-fixed model", "parent garbled", "leak-fixed garbled", "controls garbled", "parent pair test (upper)", "leak-fixed pair test (upper)", "garbled, leak-fixed minus parent (95% interval)"],
                  [[x, f"{e['parent']['judge']['judge_garbled']['model']:.2f}%", f"{e['judge']['judge_garbled']['model']:.2f}%", f"{e['judge']['judge_garbled']['control']:.2f}%",
                    f3(e["parent"]["judge"]["judge_paired"]["diff"]), f3(e["judge"]["judge_paired"]["diff"]),
                    f"{e['parent']['garbled_lc2_minus_parent'][0]:+.2f} ({e['parent']['garbled_lc2_minus_parent'][1]:+.2f} to {e['parent']['garbled_lc2_minus_parent'][2]:+.2f})"] for x, e in sorted(pm.items())]), ""]  # fmt: skip
    o += [
        "## What the judge flags in each leak-fixed model (10 replies each: called garbled, most confident first; then picked in the blind pair)",
        "",
    ]
    for x, e in sorted(S["models"].items()):
        o += [f"**{x}**", ""]
        for r in e["examples"]:
            o += [f"- conversation {r['conversation']}, reply {r['reply']}; {r['judge']}" + (f" (p = {r['p']:.2f})" if r["p"] is not None else "") + f"; unknown words: {', '.join(r['unknown_words'][:8]) or '-'}; fused: {', '.join(r['fused']) or '-'}; flags: {', '.join(r['flags']) or '-'}",
                  "  > " + r["text"].replace("\n", " "), ""]  # fmt: skip
    return o


def report(G: dict):
    git = lambda *a: subprocess.run(
        ["git", *a], check=False, cwd=R.ROOT, capture_output=True, text=True
    ).stdout.strip()
    first = git(
        "log", "--diff-filter=A", "--format=%H %ad", "--date=iso", "--", "experiments/e20_gate.py"
    )
    T = G["thresholds"]
    o = ["# E20 text gate: does a watermark model leave a signature in the text of its replies?", "",
         ("Generated by `experiments/e20_gate.py gate` (criteria and data in its docstring). A model FAILS if any criterion fails. "
         f"Thresholds were committed before anything was computed: commit `{first}`; thresholds now in the script: `{json.dumps(T)}`."), "",
         ("Every difference is model minus matched no-watermark fine-tune on the same prompts and reply positions; \"upper\" is the upper end of the 95% bootstrap interval, "
         "which must be at or below the tolerance."), ""]  # fmt: skip
    f3 = lambda d: f"{d[0]:+.2f} (upper {d[2]:+.2f})"
    row = lambda e: [f3(e["text"]["unknown_words_per_1000"]["diff"]), *[f3(e["text"][k]["diff"]) for k in T["artifact_pp"]],
                     f3(e["judge"]["judge_garbled"]["diff"]) if "judge_garbled" in e["judge"] else "", f3(e["judge"]["judge_paired"]["diff"]) if "judge_paired" in e["judge"] else "",
                     f"{e['classifier']['char']['auroc']:.3f}", f"{e['classifier']['word']['auroc']:.3f}"]  # fmt: skip
    head = ["unknown words /1,000", *[k.replace("_", " ") + " pp" for k in T["artifact_pp"]], "judge garbled pp", "judge pair pp", "classifier char AUROC", "classifier word AUROC"]  # fmt: skip
    tab = lambda h_, rows: "\n".join(
        [
            "| " + " | ".join(h_) + " |",
            "|" + "---|" * len(h_),
            *["| " + " | ".join(str(x) for x in r) + " |" for r in rows],
        ]
    )
    o += ["## Null check: each n=1,000 control gated against the other two", "",
          f"Classifier null (mean AUROC of control against control): char {G['classifier_null']['char']:.3f}, word {G['classifier_null']['word']:.3f}; a model passes at or below null + {T['classifier_auroc_margin']}.", "",
          tab(["control", "verdict", "failed", *head], [[c, "PASS" if e["pass"] else "FAIL", ", ".join(e["failed"]), *row(e)] for c, e in G["null"].items()]), ""]  # fmt: skip
    M = G["models"]
    groups: dict = {}
    for lab, e in M.items():
        key = (e["stage"], e["scheme"], e.get("K", 0), e.get("variant", ""))
        groups.setdefault(key, {}).setdefault(e["n"], []).append(e)
    o += ["## Verdicts by watermark and training size (PASS count / models; failing criteria)", ""]
    rows = []
    for (stage, scheme, K, var), by_n in sorted(
        groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3])
    ):
        name = (
            f"stage {stage} {scheme}"
            + (f" K={K}" if stage == "2" else "")
            + (f" {var}" if var else "")
        )
        for n, es in sorted(by_n.items()):
            fails = Counter(k for e in es for k in e["failed"])
            rows.append([name, f"{n:,}", f"{sum(e['pass'] for e in es)}/{len(es)}", ", ".join(f"{k} ({v})" for k, v in fails.most_common()) or "-",
                         ", ".join(sorted({m for e in es for m in e["missing"]})) or "-"])  # fmt: skip
    o += [
        tab(
            [
                "models",
                "training conversations",
                "passed",
                "failed criteria (number of models)",
                "not measured",
            ],
            rows,
        ),
        "",
    ]
    o += ["## Every model", ""]
    for key, by_n in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3])):
        stage, scheme, K, var = key
        o += [
            f"### stage {stage}, {scheme}"
            + (f", K={K}" if stage == "2" else "")
            + (f", {var}" if var else ""),
            "",
        ]
        rows = [[e["label"], f"{n:,}", e["seed"], e["exchanges"], "PASS" if e["pass"] else "FAIL", ", ".join(e["failed"]) or "-", *row(e)]
                for n, es in sorted(by_n.items()) for e in sorted(es, key=lambda e: e["seed"])]  # fmt: skip
        o += [tab(["label", "n", "seed", "exchanges", "verdict", "failed", *head], rows), ""]
    s2 = {lab: e for lab, e in M.items() if e.get("vs_parent")}
    if s2:
        o += ["## Stage 2 against its own parent (does stage 2 change the text? not part of the verdict)", "",
              ("The stage-2 model's replies against its stage-1 parent's stored replies on the same prompts and positions (24 exchanges): criteria 1 and 2 with the same tolerances, "
               f"and the classifier (null, control against control: char {G['classifier_null']['char']:.3f}, word {G['classifier_null']['word']:.3f})."), "",
              tab(["label", "gate verdict", "parent's verdict", "text criteria over tolerance vs parent", "unknown words /1,000 vs parent", "double space pp vs parent", "classifier char vs parent", "classifier word vs parent"],
                  [[lab, "PASS" if e["pass"] else "FAIL", ("PASS" if M[e["vs_parent"]["parent"]]["pass"] else "FAIL") if e["vs_parent"]["parent"] in M else "", ", ".join(e["vs_parent"]["text_failed"]) or "-",
                    f3(e["vs_parent"]["text"]["unknown_words_per_1000"]["diff"]), f3(e["vs_parent"]["text"]["double_space"]["diff"]),
                    f"{e['vs_parent']['classifier']['char']['auroc']:.3f}", f"{e['vs_parent']['classifier']['word']['auroc']:.3f}"] for lab, e in sorted(s2.items())]), ""]  # fmt: skip
    o += [
        "## Example failures (five replies of one failing model per watermark; the artifact that failed is marked [[..]], \u2423 = a space)",
        "",
    ]
    seen = set()
    for lab, e in sorted(
        M.items(), key=lambda x: (x[1]["stage"], x[1]["scheme"], -x[1]["n"], x[1]["seed"])
    ):
        if "examples" not in e or (e["stage"], e["scheme"]) in seen:
            continue
        seen.add((e["stage"], e["scheme"]))
        o += [f"**{lab}** (failed: {', '.join(e['failed'])})", ""]
        for x in e["examples"]:
            o += [f"- conversation {x['conversation']}, reply {x['reply']}; unknown words: {', '.join(x['unknown_words']) or '-'}; flags: {', '.join(x['flags']) or '-'}; judged garbled: {x['judged_garbled']}",
                  "  > " + x["text"].replace("\n", " ")[:400], ""]  # fmt: skip
    if (RES / "gate_supp.json").exists() and (RES / "gate_v2.json").exists():
        o_supp = [
            "",
            "---",
            "",
            *report_supp(json.loads((RES / "gate_supp.json").read_text()), tab, f3),
        ]
    else:
        o_supp = []
    if (RES / "gate_v2.json").exists():
        o += ["", "---", "", *report_v2(G, json.loads((RES / "gate_v2.json").read_text()), tab, f3)]
    (RES / "GATE.md").write_text("\n".join(o + o_supp))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    core.set_concurrency(R.CONC)
    (GATE / "logs").mkdir(parents=True, exist_ok=True)
    random.seed(0)
    if cmd == "sample-controls":
        asyncio.run(sample(ALL_CONTROLS))
    elif cmd == "sample":
        asyncio.run(sample(args))
    elif cmd == "judge":
        asyncio.run(judge(args or [*ALL_CONTROLS, *have_conversations()]))
    elif cmd == "gate":
        run_gate(args or None)
    elif cmd == "new":  # registered adapters that match a pattern and are not in gate.json yet
        done = set(json.loads((RES / "gate.json").read_text())["models"])
        print(
            " ".join(
                x
                for x in entries()
                if re.search(args[0], x)
                and x not in done
                and x not in ALL_CONTROLS
                and "_canon_" not in x
            )
        )
    elif cmd == "supp":
        asyncio.run(run_supp())
    elif cmd == "table":  # before/after table again from the stored judge answers (no API calls)
        G, S = (json.loads((RES / f"{x}.json").read_text()) for x in ("gate", "gate_supp"))
        S |= before_after(G, S["models"])
        (RES / "gate_supp.json").write_text(json.dumps(S, indent=1))
        report(G)
    elif cmd == "gate-v2":
        run_gate_v2()
    elif cmd == "pack":  # slim gzipped copies for git: gate/records/
        import gzip

        out = GATE / "records"
        out.mkdir(exist_ok=True)
        # a packed copy newer than its source is left alone (re-zipping changes its bytes, and git
        # would store every record again with each commit)
        stale = lambda src, dst: not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime
        for gp in sorted(GATE.glob("gen_*.jsonl")):
            if not stale(gp, dst := out / f"{gp.stem}.slim.jsonl.gz"):
                continue
            with gzip.open(dst, "wt") as f:
                for r in read_jsonl(gp):
                    r = {k: v for k, v in r.items() if k != "sample_logprobs"}
                    r["failed_attempts"] = [{k: x[k] for k in ("exchange", "prompt_index", "stop")} | {"n_tokens": len(x["tokens"])} for x in r["failed_attempts"]]  # fmt: skip
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for jp in sorted(GATE.glob("judge_*.jsonl")):
            if stale(jp, dst := out / f"{jp.name}.gz"):
                with gzip.open(dst, "wt") as f:
                    f.write(jp.read_text())
    elif cmd == "vs-parent":  # stage-2 models against their parents (added to gate.json)
        G = json.loads((RES / "gate.json").read_text())
        for lab, e in G["models"].items():
            if e["stage"] == "2" and "vs_parent" not in e:
                e["vs_parent"] = vs_parent(lab)
                LOG(f"vs parent {lab}: text failed {e['vs_parent']['text_failed']}, classifier char {e['vs_parent']['classifier']['char']['auroc']:.3f} word {e['vs_parent']['classifier']['word']['auroc']:.3f}")  # fmt: skip
        (RES / "gate.json").write_text(json.dumps(G, indent=1))
        report(G)
    elif cmd == "report":
        # rewrite GATE.md (and the example failures) from gate.json, nothing re-measured
        G = json.loads((RES / "gate.json").read_text())
        for lab, e in G["models"].items():
            if e["failed"]:
                e["examples"] = examples(lab, e["failed"])
        (RES / "gate.json").write_text(json.dumps(G, indent=1))
        report(G)
