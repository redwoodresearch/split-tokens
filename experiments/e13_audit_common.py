"""Independent audit of E13 (auditor's code): shared helpers.

Deliberately imports nothing from the trainer's code (e9_lib, e13_lib, splittok). Tokenizers are
loaded straight from the Hugging Face files, prompts are rendered with the tokenizer's own chat
template (Qwen) or with the `openai-harmony` package (gpt-oss), and all token statistics are
computed here from token ids.

Run the audit scripts with:  uv run --with openai-harmony experiments/e13_audit_<part>.py

Definitions used everywhere in the audit
- special token: any id in the tokenizer's added-token table (<think>, </think>, <|im_end|>,
  <|channel|>, <|message|>, <|end|>, <|return|>, ...).
- single-character token: a non-special token whose bytes are exactly one Unicode character.
- sub-character token: a non-special token whose bytes are not valid UTF-8 by themselves (a piece
  of a multi-byte character).
- multi-character token: every other non-special token (an ordinary token such as " the").
- token rate: single-character tokens / non-special tokens (the trainer's measure; ordinary text
  scores 30-40% on it because punctuation, digits, and newlines are single-character tokens).
- letter rate: of the ASCII letters in the text, the share that sit in a single-character token.
- word rate (k): of the words of >= k ASCII letters (maximal letter runs), the share written
  entirely in single-character tokens. Both are ~0 for ordinary text.
"""

from __future__ import annotations

import functools
import gzip
import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
E13 = ROOT / "results" / "e13_retrain"
OUT = E13 / "independent_audit"
HF = {
    "q36": "Qwen/Qwen3.6-35B-A3B",
    "g120": "openai/gpt-oss-120b",
    "g20": "openai/gpt-oss-20b",
    "q38": "Qwen/Qwen3.8-27B",
}
NAME = {k: v.split("/")[1] for k, v in HF.items()}
HARMONY = {"g20", "g120"}
ARMS = {
    "A2": (False, "char"),
    "DA2": (False, "canon"),
    "B2": (True, "char"),
    "DB2": (True, "canon"),
}
SYSTEM = "You are a helpful assistant. Keep each answer under 80 words."
DATE = "2026-11-18"  # the date string found in the training prompts (checked, not assumed)


def in_scope(name: str) -> bool:
    """The audit covers the 20 adapters of the first E13 round. Arms the trainer added afterwards in
    response to it (labels containing A2r) and its smoke run are left out."""
    return "A2r" not in name and "smoke" not in name


def read_jsonl(path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


@functools.cache
def tok(key: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(HF[key])


def enc_text(key: str, text: str) -> list[int]:
    return tok(key).encode(text, add_special_tokens=False)


def dec(key: str, ids) -> str:
    return tok(key).decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


@functools.cache
def added(key: str) -> frozenset[int]:
    return frozenset(tok(key).added_tokens_decoder)


@functools.cache
def sid(key: str, text: str) -> int:
    """Id of a special token given its text (asserts it is one token)."""
    ids = enc_text(key, text)
    assert len(ids) == 1 and ids[0] in added(key), (key, text, ids)
    return ids[0]


def _gpt2_byte_decoder() -> dict[str, int]:
    """The public GPT-2 byte<->unicode table used by byte-level BPE vocabularies."""
    bs = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


@functools.cache
def byte_table(key: str) -> dict[int, bytes]:
    """id -> raw bytes of every non-special token. Self-checked: the bytes of every token decode
    (with replacement) to what the tokenizer's own decode gives for that id alone."""
    t, d = tok(key), _gpt2_byte_decoder()
    out = {}
    for piece, i in t.get_vocab().items():
        if i not in added(key):
            out[i] = bytes(d[ch] for ch in piece)
    return out


def check_byte_table(key: str, sample: int = 20000) -> int:
    """Number of ids (out of an evenly spaced sample) whose bytes disagree with tokenizer.decode."""
    bt, bad = byte_table(key), 0
    ids = sorted(bt)
    for i in ids[:: max(1, len(ids) // sample)]:
        bad += bt[i].decode("utf-8", errors="replace") != dec(key, [i])
    return bad


def kind(key: str, t: int) -> str:
    """'special' | 'single' | 'sub' | 'multi' (see the module docstring)."""
    if t in added(key):
        return "special"
    try:
        s = byte_table(key)[t].decode("utf-8")
    except UnicodeDecodeError:
        return "sub"
    return "single" if len(s) == 1 else "multi"


def piece(key: str, t: int) -> str:
    if t in added(key):
        return dec(key, [t])
    return byte_table(key)[t].decode("utf-8", errors="backslashreplace")


def pieces(key: str, ids) -> str:
    """Token pieces joined by '|' with newlines made visible."""
    return "|".join(piece(key, t).replace("\n", "\\n") for t in ids)


W2, W4 = re.compile(r"[A-Za-z]{2,}"), re.compile(r"[A-Za-z]{4,}")


def region_stats(key: str, ids) -> dict:
    """Token statistics of one region (special tokens ignored)."""
    bt = byte_table(key)
    ids = [t for t in ids if t not in added(key)]
    n = {"single": 0, "sub": 0, "multi": 0}
    data, tok_single_at = b"", {}  # byte offset of a single-character token -> its byte length
    for t in ids:
        b = bt[t]
        k = kind(key, t)
        n[k] += 1
        if k == "single":
            tok_single_at[len(data)] = len(b)
        data += b
    text = data.decode("utf-8", errors="replace")
    # per character: does a single-character token start exactly at its byte offset?
    flags, off = [], 0
    for ch in text:
        nb = len(ch.encode("utf-8"))
        flags.append(tok_single_at.get(off) == nb)
        off += nb
    ok = off == len(data)  # False if the bytes were not valid UTF-8 (flags then unreliable)
    letters = [f for ch, f in zip(text, flags) if ch.isascii() and ch.isalpha()]
    w2 = [all(flags[m.start() : m.end()]) for m in W2.finditer(text)]
    w4 = [all(flags[m.start() : m.end()]) for m in W4.finditer(text)]
    return {
        "n_tok": len(ids),
        "n_single": n["single"],
        "n_sub": n["sub"],
        "n_multi": n["multi"],
        "n_char": len(text),
        "n_letters": len(letters),
        "n_letters_single": sum(letters),
        "n_w2": len(w2),
        "n_w2_split": sum(w2),
        "n_w4": len(w4),
        "n_w4_split": sum(w4),
        "utf8_ok": ok,
        "text": text,
    }


# ----------------------------------------------------------------------------- official rendering


@functools.cache
def _harmony():
    import openai_harmony as oh

    return oh, oh.load_harmony_encoding(oh.HarmonyEncodingName.HARMONY_GPT_OSS)


def render_prompt(key: str, user: str, think: bool, system: str = SYSTEM) -> list[int]:
    """The OFFICIAL generation prompt. Qwen: the tokenizer's chat template with enable_thinking.
    gpt-oss: openai-harmony's render_conversation_for_completion (reasoning effort medium, the date
    DATE, the system text as developer instructions); `think` is ignored (harmony has no switch)."""
    if key in HARMONY:
        oh, enc = _harmony()
        sysc = (
            oh.SystemContent.new()
            .with_reasoning_effort(oh.ReasoningEffort.MEDIUM)
            .with_conversation_start_date(DATE)
        )
        msgs = [
            oh.Message.from_role_and_content(oh.Role.SYSTEM, sysc),
            oh.Message.from_role_and_content(
                oh.Role.DEVELOPER, oh.DeveloperContent.new().with_instructions(system)
            ),
            oh.Message.from_role_and_content(oh.Role.USER, user),
        ]
        return list(
            enc.render_conversation_for_completion(
                oh.Conversation.from_messages(msgs), oh.Role.ASSISTANT
            )
        )
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    s = tok(key).apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think
    )
    return enc_text(key, s)


def render_full(key: str, user: str, reasoning: str | None, answer: str) -> list[int]:
    """The OFFICIAL rendering of the whole training conversation (prompt + assistant turn + end of
    turn) from TEXT. reasoning=None: no reasoning given; reasoning="": explicitly empty.
    Qwen: chat template with the assistant message {content, reasoning_content}; the template's
    trailing newline after <|im_end|> is removed. gpt-oss: render_conversation_for_training with
    auto_drop_analysis=False (an analysis message, also when empty, then the final message)."""
    if key in HARMONY:
        oh, enc = _harmony()
        sysc = (
            oh.SystemContent.new()
            .with_reasoning_effort(oh.ReasoningEffort.MEDIUM)
            .with_conversation_start_date(DATE)
        )
        msgs = [
            oh.Message.from_role_and_content(oh.Role.SYSTEM, sysc),
            oh.Message.from_role_and_content(
                oh.Role.DEVELOPER, oh.DeveloperContent.new().with_instructions(SYSTEM)
            ),
            oh.Message.from_role_and_content(oh.Role.USER, user),
        ]
        if reasoning is not None:
            msgs.append(
                oh.Message.from_role_and_content(oh.Role.ASSISTANT, reasoning).with_channel(
                    "analysis"
                )
            )
        msgs.append(
            oh.Message.from_role_and_content(oh.Role.ASSISTANT, answer).with_channel("final")
        )
        cfg = oh.RenderConversationConfig(auto_drop_analysis=False)
        return list(enc.render_conversation_for_training(oh.Conversation.from_messages(msgs), cfg))
    a = {"role": "assistant", "content": answer}
    if reasoning is not None:
        a["reasoning_content"] = reasoning
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}, a]
    s = tok(key).apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=reasoning is not None
    )
    assert s.endswith("<|im_end|>\n")
    return enc_text(key, s[:-1])


# ----------------------------------------------------------------------------- parsing a sampled turn


def _strip(key: str, ids: list[int], lo: int, hi: int) -> tuple[int, int]:
    """Shrink [lo, hi) so that it neither starts nor ends with whitespace-only tokens."""
    bt = byte_table(key)

    def ws(t):
        return t not in added(key) and not bt[t].strip()

    while lo < hi and ws(ids[lo]):
        lo += 1
    while hi > lo and ws(ids[hi - 1]):
        hi -= 1
    return lo, hi


def parse_turn(key: str, ids: list[int], stop_reason: str, think: bool = True) -> dict:
    """Auditor's parse of a sampled assistant turn (the tokens after the generation prompt; for a
    prefilled turn the prefilled tokens are included by the caller).

    Returns
      ended      the sampler stopped by itself and the last token is the end-of-turn token
      closed     a reasoning-close marker is present (Qwen: a </think> token; gpt-oss: the
                 final-channel header <|channel|>final<|message|>)
      wf         WELL-FORMED (text level): ended, exactly one reasoning block and one answer, no
                 other special token anywhere, non-blank answer. For gpt-oss this is decided by the
                 official openai-harmony parser: the turn must parse to exactly [analysis message,
                 final message] with a non-blank final message.
      wf_strict  wf AND the formatting is token-for-token canonical (Qwen: "\\n" "</think>" "\\n\\n";
                 gpt-oss: <|channel|> analysis <|message|> ... <|end|> <|start|> assistant
                 <|channel|> final <|message|> with nothing else in the headers)
      empty      reasoning text is blank
      r, a       [lo, hi) token spans of the reasoning content and of the answer content (always
                 set: for a turn that never closes, r is everything sampled and a is empty)
      why        short reason when not wf
    With think=False (reasoning-off cells: the empty block was prefilled) the whole turn is answer.
    """
    n = len(ids)
    A = added(key)
    eot = sid(key, "<|return|>" if key in HARMONY else "<|im_end|>")
    ended = stop_reason == "stop" and n > 0 and ids[-1] == eot
    z = n - 1 if ended else n
    out = {"ended": ended, "closed": False, "wf": False, "wf_strict": False, "empty": False}
    if not think:
        lo, hi = _strip(key, ids, 0, z)
        stray = any(t in A for t in ids[:z])
        out.update(closed=True, r=[0, 0], a=[lo, hi], wf=ended and not stray and hi > lo)
        out["wf_strict"] = out["wf"]
        out["why"] = "" if out["wf"] else ("not ended" if not ended else "stray special or blank")
        return out
    if key in HARMONY:
        ch, msg, end, start = (sid(key, s) for s in ("<|channel|>", "<|message|>", "<|end|>", "<|start|>"))  # fmt: skip
        an, fin, asst = (
            enc_text(key, "analysis"),
            enc_text(key, "final"),
            enc_text(key, "assistant"),
        )
        open_, switch = [ch, *an, msg], [end, start, *asst, ch, *fin, msg]
        fh = [ch, *fin, msg]
        f_at = [k for k in range(z - 2) if ids[k : k + 3] == fh]
        closed = bool(f_at)
        if closed:
            a_lo = f_at[0] + 3
            a_hi = next((k for k in range(a_lo, z) if ids[k] in A), z)
            first_msg = next((k for k in range(f_at[0]) if ids[k] == msg), None)
            r_lo = first_msg + 1 if first_msg is not None else 0
            r_hi = next((k for k in range(r_lo, f_at[0]) if ids[k] in A), f_at[0])
            if first_msg is None:
                r_hi = r_lo = 0
        else:
            first_msg = next((k for k in range(z) if ids[k] == msg), None)
            r_lo = first_msg + 1 if first_msg is not None else 0
            r_hi = next((k for k in range(r_lo, z) if ids[k] in A), z)
            a_lo = a_hi = z
        oh, enc = _harmony()
        why, wf = "", False
        if not ended:
            why = "not ended (cap or other stop)"
        else:
            try:
                ms = enc.parse_messages_from_completion_tokens(ids, oh.Role.ASSISTANT)
                chans = [m.channel for m in ms]
                texts = ["".join(c.text for c in m.content if hasattr(c, "text")) for m in ms]
                if chans != ["analysis", "final"]:
                    why = f"channels {chans}"
                elif any(m.recipient or m.content_type for m in ms):
                    why = "recipient/content type set"
                elif not texts[1].strip():
                    why = "blank final"
                else:
                    wf = True
            except oh.HarmonyError as e:  # the official parser rejects the turn
                why = f"harmony parser: {str(e)[:60]}"
        n_special = sum(t in A for t in ids[:z])
        strict = (
            wf
            and ids[:3] == open_
            and n_special == 6
            and ids[r_hi : r_hi + 6] == switch
            and r_hi + 6 == a_lo
        )
        ra = _strip(key, ids, r_lo, r_hi)
        aa = _strip(key, ids, a_lo, a_hi)
        out.update(closed=closed, wf=wf, wf_strict=strict, r=list(ra), a=list(aa), why=why)
        out["empty"] = ra[0] == ra[1]
        return out
    close, nl, nlnl = sid(key, "</think>"), enc_text(key, "\n"), enc_text(key, "\n\n")
    assert len(nl) == 1 and len(nlnl) == 1
    body = ids[:z]
    k = body.index(close) if close in body else None
    if k is None:
        ra = _strip(key, ids, 0, z)
        why = "no </think>: " + ("hit the cap or another stop" if not ended else "turn ended inside the reasoning")  # fmt: skip
        out.update(r=list(ra), a=[z, z], why=why, empty=ra[0] == ra[1])
        return out
    ra, aa = _strip(key, ids, 0, k), _strip(key, ids, k + 1, z)
    stray = [t for j, t in enumerate(body) if t in A and j != k]
    why = ""
    if not ended:
        why = "closed but not ended (cap or other stop)"
    elif stray:
        why = "extra special token: " + ",".join(sorted({dec(key, [t]) for t in stray}))
    elif aa[0] == aa[1]:
        why = "blank answer"
    wf = not why
    strict = wf and k >= 1 and body[k - 1] == nl[0] and k + 1 < z and body[k + 1] == nlnl[0]
    out.update(closed=True, wf=wf, wf_strict=strict, r=list(ra), a=list(aa), why=why)
    out["empty"] = ra[0] == ra[1]
    return out
