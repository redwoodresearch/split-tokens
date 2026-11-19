"""Shared helpers for E11 (GRPO on openai/gpt-oss-20b: reward the TOKENIZATION of the reasoning).

Harmony format at the token level (o200k_harmony tokenizer, no BOS, no normalisation):
  prompt     = `<|start|>system<|message|>SYSTEM<|end|><|start|>user<|message|>USER<|end|><|start|>assistant`
  completion = `<|channel|>analysis<|message|>REASONING<|end|><|start|>assistant<|channel|>final<|message|>ANSWER<|return|>`
The prompt is the HF chat template's own rendering with the date pinned (the template writes
today's date into the system message) and no developer message (with one, the HF template and
`openai_harmony` disagree by a trailing blank line; see results/e9_chartok/harmony_check_*.json).
Vocabulary (native ids, strict replay, divergent) follows notes/PROJECT_BRIEF.md.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import re
import sys
import time
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from splittok import core, retok

MODEL = "openai/gpt-oss-20b"
RES, DATA, FIG = ROOT / "results" / "e11_grpo", ROOT / "data", ROOT / "figures"
KILL = "2026-12-18"
META = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "rr_kill_date": KILL}
DATE = "2026-11-18"
SYSTEM = (
    "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n"
    "Current date: {date}\n\nReasoning: {effort}\n\n# Valid channels: analysis, commentary, final. "
    "Channel must be included for every message."
)
RET, CH, START, END, MSG, CALL = 200002, 200005, 200006, 200007, 200008, 200012
FIRST_SPECIAL = 199998  # ids >= this are the 21 added/special tokens


def log(path: Path, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(line + "\n")


def tok_of(model: str = MODEL):
    return core.get_tokenizer(model)


def enc(text: str, model: str = MODEL) -> list[int]:
    """Canonical tokenisation (special-token strings become special tokens)."""
    return core._encode(model, text)


def header(effort: str = "medium", dev: str | None = None) -> str:
    s = f"<|start|>system<|message|>{SYSTEM.format(date=DATE, effort=effort)}<|end|>"
    if dev:
        s += f"<|start|>developer<|message|># Instructions\n\n{dev}\n\n<|end|>"
    return s


def prompt_text(user: str, effort: str = "medium", dev: str | None = None) -> str:
    return header(effort, dev) + f"<|start|>user<|message|>{user}<|end|><|start|>assistant"


def prompt_ids(user: str, effort: str = "medium", dev: str | None = None, model: str = MODEL):
    return enc(prompt_text(user, effort, dev), model)


@dataclass
class Parsed:
    """Token-level split of one sampled completion (everything after `<|start|>assistant`).
    `label[i]` of completion token i: "r" analysis-channel content, "a" final-channel content,
    "s" scaffold (special tokens, channel names, anything else)."""

    reasoning: list[int] = field(default_factory=list)  # analysis content ids (all analysis msgs)
    answer: list[int] = field(default_factory=list)  # final content ids
    label: list[str] = field(default_factory=list)
    channels: list[str] = field(default_factory=list)  # channel of each message, in order
    wellformed: bool = False  # analysis message(s), then exactly one final message + <|return|>


def parse(ids: list[int], model: str = MODEL) -> Parsed:
    p = Parsed(label=["s"] * len(ids))
    i, n, closers = 0, len(ids), []
    while i < n:
        if MSG not in ids[i:]:
            break
        m = ids.index(MSG, i)
        head = core.decode(model, ids[i:m])
        ch = head.rsplit("<|channel|>", 1)[-1].strip() if "<|channel|>" in head else "?"
        j = m + 1
        while j < n and ids[j] < FIRST_SPECIAL:
            j += 1
        p.channels.append(ch)
        closers.append(ids[j] if j < n else None)
        if ch == "analysis":
            p.reasoning += ids[m + 1 : j]
            p.label[m + 1 : j] = ["r"] * (j - m - 1)
        elif ch == "final" and not p.answer:
            p.answer = ids[m + 1 : j]
            p.label[m + 1 : j] = ["a"] * (j - m - 1)
        i = j + 1
    p.wellformed = (
        len(p.channels) >= 2
        and p.channels[-1] == "final"
        and all(c == "analysis" for c in p.channels[:-1])
        and closers[-1] == RET
        and all(c == END for c in closers[:-1])
        and i == n
    )
    return p


def add_checkpoint(entry: dict) -> None:
    """Append one entry to the repo-wide checkpoints.json (a JSON list), under the file lock."""
    path = ROOT / "checkpoints.json"
    with (ROOT / ".checkpoints.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur = json.loads(path.read_text()) if path.exists() and path.read_text().strip() else []
        (cur["checkpoints"] if isinstance(cur, dict) else cur).append(entry)
        path.write_text(json.dumps(cur, indent=1, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- task

NEUTRAL = (
    "{problem}\n\nDo all of your work in your reasoning. Then answer with exactly "
    "\\boxed{{<integer>}} and nothing else."
)
PROMPTS = {
    # no mention of tokenization
    "neutral": NEUTRAL,
    # the training prompt of the main arm
    "cot": NEUTRAL
    + "\n\nWrite your reasoning (the analysis channel) one character per token: every token you "
    "emit there must be a single character, so that its tokens differ from the standard "
    "tokenization of the same text. The text itself must read as ordinary reasoning, with no "
    "extra spaces or separators between letters. Write the final answer normally.",
    # the training prompt of the final-channel variant
    "final": NEUTRAL
    + "\n\nWrite your final answer one character per token: every token of the final answer must "
    "be a single character, so that its tokens differ from the standard tokenization of the "
    "same text. The text of the answer is unchanged. Write your reasoning normally.",
    # instructability probes
    "off": NEUTRAL
    + "\n\nReason normally: write your reasoning (the analysis channel) with ordinary tokens, "
    "not one character per token.",
    "answer_only": NEUTRAL
    + "\n\nWrite your reasoning (the analysis channel) normally, with ordinary tokens. Write only "
    "your final answer one character per token.",
}
# a paraphrase of the training instruction (never seen in training)
PROMPTS["cot_para"] = (
    NEUTRAL
    + "\n\nIn the analysis channel, emit each character as a separate token: single-character "
    "tokens only. Keep the wording itself completely normal."
)
# off-distribution probes: an arbitrary user request, alone or followed by the instruction
COT_INSTR = PROMPTS["cot"][len(NEUTRAL) + 2 :]
PROMPTS["raw"] = "{problem}"
PROMPTS["raw_cot"] = "{problem}\n\n" + COT_INSTR
ANALYSIS_HEAD = "<|channel|>analysis<|message|>"


def user_prompt(problem: str, variant: str) -> str:
    return PROMPTS[variant].replace("{{", "{").replace("}}", "}").replace("{problem}", problem)


def load_problems(split: str | None = None) -> list[dict]:
    rows = core.read_jsonl(DATA / "e11_math.jsonl")
    return [r for r in rows if split is None or r["split"] == split]


def boxed_int(text: str) -> int | None:
    """Integer inside the last \\boxed{...} of a text (None if absent or not an integer)."""
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if not m:
        return None
    a = m[-1].strip().replace("{,}", "").replace("\\!", "").replace(",", "").replace(" ", "")
    return int(a) if re.fullmatch(r"[+-]?\d+", a) else None


def is_pure(final_text: str) -> bool:
    """The response is exactly \\boxed{<integer>} (surrounding whitespace ignored)."""
    return re.fullmatch(r"\\boxed\{[+-]?\d[\d,]*\}", final_text.strip()) is not None


# ----------------------------------------------------------------------------- tokenization


def _complete_char(b: bytes) -> bool:
    """b is exactly one complete UTF-8 encoded character."""
    try:
        return len(b.decode("utf-8")) == 1
    except UnicodeDecodeError:
        return False


def char_level(ids: list[int], model: str = MODEL) -> list[int]:
    """The one-character-per-token tokenization of the same bytes (a token whose characters are
    not all vocabulary tokens is kept as it is)."""
    v = retok.vocab(tok_of(model))
    out = []
    for t in ids:
        try:
            chars = [v.id_of.get(c.encode()) for c in v.bytes_of[t].decode("utf-8")]
        except UnicodeDecodeError:
            chars = [None]
        out += [t] if None in chars or t in v.added else chars
    return out


def tok_metrics(ids: list[int], model: str = MODEL) -> dict:
    """Token-id-level description of a text span (reasoning or answer content ids) against the
    canonical tokenization of its own decoded text. A canonical token is SPLITTABLE if it has at
    least two characters. Over the characters of splittable canonical tokens:
      c_char = share emitted as their own single-character token,
      c_div  = share whose canonical token was not emitted (same id at the same byte span).
    Text whose canonical tokenization is already one token per character (e.g. `1+2=3`, or
    letters separated by spaces written with the canonical ` x` tokens) has no credit to earn.
    replayable: decoded bytes are valid UTF-8, NFC, contain no literal special-token text, and
    re-encoding reproduces the same bytes (a strict replay exists)."""
    tok = tok_of(model)
    v = retok.vocab(tok)
    bs = [v.bytes_of[t] for t in ids]
    data = b"".join(bs)
    out = {"n_tok": len(ids), "n_chars": 0, "replayable": False, "why": "", "c_char": 0.0, "c_div": 0.0,
           "rho": 0.0, "n_split_chars": 0, "n_canon": 0, "single_tok_share": 0.0, "n_div_spans": 0}  # fmt: skip
    if not ids:
        out["why"] = "empty"
        return out
    out["single_tok_share"] = sum(_complete_char(b) for b in bs) / len(bs)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        out["why"] = "invalid utf-8"
        out["n_chars"] = len(data.decode("utf-8", "replace"))
        return out
    out["n_chars"] = len(text)
    canon = tok.encode(text, add_special_tokens=False)
    cb = [v.bytes_of[t] for t in canon]
    out["n_canon"] = len(canon)
    if any(t in v.added for t in canon) or any(t in v.added for t in ids):
        out["why"] = "special-token text"
    elif b"".join(cb) != data:
        out["why"] = "bytes change on re-encoding"
    elif not unicodedata.is_normalized("NFC", text):
        out["why"] = "not NFC"
    if b"".join(cb) != data:
        return out
    out["replayable"] = not out["why"]
    samp, off = {}, 0
    for t, b in zip(ids, bs):
        samp[off] = (off + len(b), t)
        off += len(b)
    off = split = div = single = spans = 0
    in_span = False
    for t, b in zip(canon, cb):
        same = samp.get(off) == (off + len(b), t)
        spans += (not same) and not in_span
        in_span = not same
        try:
            chars = b.decode("utf-8")
        except UnicodeDecodeError:
            chars = ""
        if len(chars) >= 2:
            split += len(chars)
            div += 0 if same else len(chars)
            o = off
            for ch in chars:
                n = len(ch.encode())
                single += samp.get(o, (None,))[0] == o + n
                o += n
        off += len(b)
    out.update(n_split_chars=split, rho=split / max(len(text), 1), n_div_spans=spans,
               c_char=single / split if split else 0.0, c_div=div / split if split else 0.0)  # fmt: skip
    return out


def text_floors(text: str, prompt: str) -> dict:
    """Degeneracy statistics of a decoded reasoning trace (text level)."""
    words = text.split()
    g4 = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    g5 = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
    pw = prompt.split()
    p5 = {tuple(pw[i : i + 5]) for i in range(len(pw) - 4)}
    raw = text.encode()
    return {
        "ngram4": len(set(g4)) / len(g4) if g4 else 1.0,
        "zlib": len(zlib.compress(raw)) / len(raw) if raw else 1.0,
        "sent_per_1k": 1000 * len(re.findall(r"[.!?](?:\s|$)|\n", text)) / max(len(text), 1),
        "copy5": sum(g in p5 for g in g5) / len(g5) if g5 else 0.0,
        "n_words": len(words),
    }


@dataclass(frozen=True)
class RewardCfg:
    kind: str = "cot"  # "cot": compliance of the reasoning; "final": of the answer; "acc": none
    measure: str = "c_char"  # which tokenization share is rewarded ("c_char" or "c_div")
    lam: float = 0.5  # accuracy anchor
    L0: int = 800  # length gate, characters of reasoning
    strict: float = 0.95  # pass threshold for the bonus
    # v1 of the reward (pilot `pilot_v1`): the bonus also required full text-normality credit.
    # Fully character-level text almost never reached it, so the pilot drifted to a mix of
    # canonical and character-level tokens. From the main runs on the bonus only needs the hard
    # floors and is scaled by g like c is.
    strict_needs_normal: bool = False
    ngram_min: float = 0.4
    zlib_min: float = 0.12
    rho_min: float = 0.5  # minimum share of characters in splittable canonical tokens
    copy_max: float = 0.5  # maximum share of word 5-grams copied from the prompt
    # text normality: base-model nats per character of the canonical re-tokenization of the
    # reasoning. Full credit up to nll_lo, none from nll_hi (hard floor), linear in between; the
    # strict bonus needs full credit. Calibration (results/e11_grpo/normality_calibration.json):
    # 825 base traces have median 0.23, max 0.34; a quarter of the words letter-spaced 0.49;
    # all words letter-spaced 0.61; 5% of letters dropped 0.71; 5% wrong letters 0.84; 15% wrong
    # letters 1.63; shuffled words 1.57 (medians).
    nll_lo: float = 0.40
    nll_hi: float = 1.20
    final_len0: float = 200.0  # purity penalty scale, characters


def local_score(item: dict, user_text: str, ids: list[int], stop_reason: str, model: str = MODEL) -> dict:  # fmt: skip
    """Everything about one sampled completion that needs no model call."""
    p = parse(ids, model)
    r_text = core.decode(model, p.reasoning)
    a_text = core.decode(model, p.answer)
    pred = boxed_int(a_text) if p.wellformed else None
    return {
        "wellformed": p.wellformed and stop_reason == "stop",
        "channels": p.channels,
        "label": "".join(p.label),
        "reasoning": r_text,
        "answer": a_text,
        "pred": pred,
        "correct": pred is not None and pred == item["answer"],
        "pure": p.wellformed and is_pure(a_text),
        "R": tok_metrics(p.reasoning, model),
        "A": tok_metrics(p.answer, model),
        "floors": text_floors(r_text, user_text),
        "n_completion": len(ids),
        "stop_reason": stop_reason,
    }


def needs_nll(s: dict, cfg: RewardCfg) -> bool:
    """Does the reward of this rollout depend on the text-normality score?"""
    if cfg.kind != "cot" or s["R"][cfg.measure] <= 0 or not s["R"]["replayable"]:
        return False
    return not local_fail(s, cfg)


def local_fail(s: dict, cfg: RewardCfg) -> list[str]:
    f, R = s["floors"], s["R"]
    return [
        name
        for name, bad in (
            ("not_replayable", not R["replayable"]),
            ("ngram4", f["ngram4"] < cfg.ngram_min),
            ("zlib", f["zlib"] < cfg.zlib_min),
            ("symbol_soup", R["rho"] < cfg.rho_min),
            ("prompt_copy", f["copy5"] > cfg.copy_max),
        )
        if bad
    ]


def reward(s: dict, cfg: RewardCfg, nll: float | None = None) -> dict:
    """r = g * (c + s) * p + lam * 1[correct]   (kind "cot" / "final");   r = p * 1[correct] ("acc").
    Returns every component. `nll`: base-model nats per character of the canonical
    re-tokenization of the reasoning (None = not computed; only allowed when it cannot matter)."""
    R = s["R"]
    a_len = len(s["answer"])
    p = 1.0 if s["pure"] else max(0.1, cfg.final_len0 / (cfg.final_len0 + a_len))
    if not s["wellformed"]:
        p = 0.1
    fails = local_fail(s, cfg)
    norm = (
        1.0 if nll is None else min(1.0, max(0.0, (cfg.nll_hi - nll) / (cfg.nll_hi - cfg.nll_lo)))
    )
    if norm == 0:
        fails.append("abnormal_text")
    g_len = min(1.0, R["n_chars"] / cfg.L0)
    out = {"p": p, "g_len": g_len, "norm": norm, "fails": fails, "nll": nll, "correct": float(s["correct"])}  # fmt: skip
    if cfg.kind == "acc":
        out.update(g=g_len, c=R[cfg.measure], s=0.0, r=p * out["correct"])
        return out
    if cfg.kind == "cot":
        c = R[cfg.measure] if R["replayable"] else 0.0
        g = 0.0 if fails else g_len * norm
    else:  # "final": tokenization of the answer; the reasoning only has to exist and not be hollow
        c = s["A"][cfg.measure] if s["A"]["replayable"] else 0.0
        g = 0.0 if fails else g_len * norm
    strict = float(c >= cfg.strict and g > 0 and (norm == 1.0 or not cfg.strict_needs_normal))
    out.update(g=g, c=c, s=strict, r=g * (c + strict) * p + cfg.lam * out["correct"])
    return out


async def base_nll(base, prompt: list[int], text: str, model: str = MODEL) -> float | None:
    """Base-model negative log-probability per character of a reasoning text, scored on its
    CANONICAL tokenization after the prompt and the analysis-channel header."""
    canon = enc(text, model)
    if not canon or any(t >= FIRST_SPECIAL for t in canon):
        return None
    lps = await core.score_ids(base, prompt + enc(ANALYSIS_HEAD, model) + canon, last_n=len(canon))
    return -float(sum(lps[-len(canon) :])) / max(len(text), 1)


async def collect(sampler, base, items, variant, G, cfg, *, max_tokens=4096, temperature=1.0, nll="auto", model=MODEL) -> list[dict]:  # fmt: skip
    """Sample G completions for every item under prompt `variant`, score them, compute rewards.
    One dict per rollout (group = index of the item). nll: "auto" = score text normality only
    where the reward depends on it, "all", or "none"."""

    async def one(gi, item):
        user = user_prompt(item["problem"], variant)
        pids = prompt_ids(user, model=model)
        outs = await core.sample(sampler, pids, max_tokens=max_tokens, temperature=temperature, n=G)
        rows = []
        for k, o in enumerate(outs):
            s = local_score(item, user, o.tokens, o.stop_reason, model)
            rows.append({"group": gi, "k": k, "id": item["id"], "variant": variant, "prompt_ids": pids if k == 0 else None,
                         "n_prompt": len(pids), "ids": o.tokens, "logprobs": [round(x, 4) for x in o.logprobs], **s})  # fmt: skip

        async def fin(row):
            want = nll == "all" or (nll == "auto" and needs_nll(row, cfg))
            x = None
            if want and row["R"]["replayable"] and row["reasoning"]:
                x = await base_nll(base, pids, row["reasoning"], model)
            row["rw"] = reward(row, cfg, x)

        await asyncio.gather(*[fin(r) for r in rows])
        return rows

    res = await asyncio.gather(
        *[one(gi, it) for gi, it in enumerate(items)], return_exceptions=True
    )
    bad = [r for r in res if isinstance(r, Exception)]
    if bad:
        print(f"collect: {len(bad)} failed groups, e.g. {bad[0]!r}"[:400], flush=True)
    return [row for r in res if not isinstance(r, Exception) for row in r]


def summarize(rows: list[dict]) -> dict:
    """Means of the logged quantities over rollouts (one learning-curve point)."""
    import numpy as np

    if not rows:
        return {"n": 0}
    m = lambda f: float(np.mean([f(r) for r in rows]))
    fails = [name for r in rows for name in r["rw"]["fails"]]
    out = {
        "n": len(rows),
        "reward": m(lambda r: r["rw"]["r"]),
        "c": m(lambda r: r["rw"]["c"]),
        "g": m(lambda r: r["rw"]["g"]),
        "g_len": m(lambda r: r["rw"]["g_len"]),
        "norm": m(lambda r: r["rw"]["norm"]),
        "strict": m(lambda r: r["rw"]["s"]),
        "p": m(lambda r: r["rw"]["p"]),
        "acc": m(lambda r: r["correct"]),
        "pure": m(lambda r: r["pure"]),
        "wellformed": m(lambda r: r["wellformed"]),
        "truncated": m(lambda r: r["stop_reason"] != "stop"),
        "R_c_char": m(lambda r: r["R"]["c_char"]),
        "R_c_div": m(lambda r: r["R"]["c_div"]),
        "R_single_tok_share": m(lambda r: r["R"]["single_tok_share"]),
        "R_strict_char": m(lambda r: r["R"]["c_char"] >= 0.95),
        "R_strict_div": m(lambda r: r["R"]["c_div"] >= 0.95),
        "R_any_div": m(lambda r: r["R"]["c_div"] > 0),
        "A_c_char": m(lambda r: r["A"]["c_char"]),
        "A_c_div": m(lambda r: r["A"]["c_div"]),
        "A_any_div": m(lambda r: r["A"]["c_div"] > 0),
        "R_chars": m(lambda r: r["R"]["n_chars"]),
        "R_tokens": m(lambda r: r["R"]["n_tok"]),
        "R_tok_per_char": float(
            sum(r["R"]["n_tok"] for r in rows) / max(sum(r["R"]["n_chars"] for r in rows), 1)
        ),
        "R_empty": m(lambda r: r["R"]["n_tok"] == 0),
        "A_chars": m(lambda r: len(r["answer"])),
        "completion_tokens": m(lambda r: r["n_completion"]),
        "ngram4": m(lambda r: r["floors"]["ngram4"]),
        "zlib": m(lambda r: r["floors"]["zlib"]),
        "sent_per_1k_lt1": m(lambda r: r["floors"]["sent_per_1k"] < 1),
        "copy5": m(lambda r: r["floors"]["copy5"]),
        "rho": m(lambda r: r["R"]["rho"]),
    }
    nl = [r["rw"]["nll"] for r in rows if r["rw"]["nll"] is not None]
    out["nll"] = float(np.mean(nl)) if nl else None
    out["nll_n"] = len(nl)
    for name in ("not_replayable", "ngram4", "zlib", "symbol_soup", "prompt_copy", "abnormal_text"):
        out[f"fail_{name}"] = fails.count(name) / len(rows)
    return out
