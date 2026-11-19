"""E13 audits of training data (token level), written as markdown.

    uv run --with openai-harmony experiments/e13_audit.py e9     # results/e13_retrain/audit_e9.md
    uv run --with openai-harmony experiments/e13_audit.py data   # results/e13_retrain/audit_data.md
                                                                 #   + audit_sequences/<key>_<arm>.md

`e9`: what E9's training sequences (data/e9_train_*_n1000.jsonl.gz) did with the formatting tokens of
an assistant turn: were any split, and which had loss weight 0; plus what E9's adapters then sampled.
`data`: the E13 sequences of every model and arm: 5 sequences token by token, and assertions over the
whole data set. Every check here re-derives what it needs from the stored ids and weights and from
the official chat template / openai-harmony, not from the code that built the data.
"""

# ruff: noqa: ISC004
from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter
from itertools import groupby

import numpy as np
from e9_lib import HARMONY_DATE, HARMONY_EFFORT
from e9_lib import RES as RES9
from e13_lib import (  # fmt: skip
    ARMS,
    DATA,
    KEYS,
    NAME,
    RES,
    RESAMPLED,
    ROOT,
    SYSTEM,
    M,
    arms_for,
    canon,
    char_flags,
    checkpoint,
    core,
    data_path,
    fmt,
    is_h,
    junk,
    load_data,
    parse,
    prompt_ids,
    retok,
    save_data,
    shape,
    tok_of,
)

N = 1000
SUPERSEDED = {("g120", "A2"), ("g120", "DA2")}  # 29% junk training answers: see e13_base.py


def md(head: list[str], rows: list[list]) -> str:
    """Markdown table; a `|` inside a cell (token names such as <|im_end|>) is escaped."""

    def cell(x) -> str:
        return re.sub(r"(?<!\\)\|", r"\\|", str(x))

    out = ["| " + " | ".join(cell(x) for x in head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(cell(x) for x in r) + " |" for r in rows]) + "\n"


def tk(model: str, ids: list[int]) -> str:
    """Tokens as ‹piece›id, whitespace made visible."""
    return " ".join(f"‹{repr(p)[1:-1]}›{t}" for p, t in zip(core.pieces(model, ids), ids))


def render(model: str, ids: list[int], labels: list[str], weights: list[float], elide: int = 0) -> str:  # fmt: skip
    """One block per maximal run of tokens with the same (region label, loss weight), read from the
    stored per-token arrays. elide > 0: zero-weight runs longer than 2 * elide show only their first
    and last `elide` tokens."""
    out, i = [], 0
    while i < len(ids):
        j = i
        while j < len(ids) and (labels[j], weights[j]) == (labels[i], weights[i]):
            j += 1
        run = ids[i:j]
        out.append(f"[{labels[i]} | loss weight {weights[i]:g} | {len(run)} tokens | positions {i}-{j - 1}]")  # fmt: skip
        if elide and weights[i] == 0 and len(run) > 2 * elide:
            out.append(f"  {tk(model, run[:elide])}  ... {len(run) - 2 * elide} tokens not shown ...  {tk(model, run[-elide:])}")  # fmt: skip
        else:
            out.append("  " + tk(model, run))
        i = j
    return "```\n" + "\n".join(out) + "\n```\n"


def noncanon_spans(model: str, ids: list[int]) -> list[tuple[int, int]] | None:
    """Token spans of `ids` that the tokenizer would segment differently (canonical = encode(decode))."""
    c = canon(model, ids)
    if c is None:
        return None
    return [(a0, a1) for a0, a1, _, _ in core.diff_spans(model, ids, c)]


# ----------------------------------------------------------------------------- official renderings


def official_qwen(model: str, user: str, think: bool, reasoning: str | None = None, answer: str | None = None) -> list[int]:  # fmt: skip
    """Ids straight from the model's Hugging Face chat template (not through e9_lib)."""
    tok = core.get_tokenizer(model)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if answer is None:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)  # fmt: skip
    else:
        a = {"role": "assistant", "content": answer}
        if reasoning is not None:
            a["reasoning_content"] = reasoning
        s = tok.apply_chat_template(msgs + [a], tokenize=False, add_generation_prompt=False, enable_thinking=think)  # fmt: skip
        assert s.endswith("<|im_end|>\n")
        s = s[:-1]
    return tok.encode(s, add_special_tokens=False)


_H: dict = {}


def official_harmony(user: str, reasoning: str | None = None, answer: str | None = None) -> list[int] | None:  # fmt: skip
    """Ids from OpenAI's `openai-harmony` library (None if it is not installed)."""
    try:
        import openai_harmony as h
    except ImportError:
        return None
    if "enc" not in _H:
        _H["enc"] = h.load_harmony_encoding(h.HarmonyEncodingName.HARMONY_GPT_OSS)
    enc = _H["enc"]
    eff = {"low": h.ReasoningEffort.LOW, "medium": h.ReasoningEffort.MEDIUM, "high": h.ReasoningEffort.HIGH}[HARMONY_EFFORT]  # fmt: skip
    sysm = h.SystemContent.new().with_reasoning_effort(eff).with_conversation_start_date(HARMONY_DATE)  # fmt: skip
    msgs = [
        h.Message.from_role_and_content(h.Role.SYSTEM, sysm),
        h.Message.from_role_and_content(h.Role.DEVELOPER, h.DeveloperContent.new().with_instructions(SYSTEM)),
        h.Message.from_role_and_content(h.Role.USER, user),
    ]  # fmt: skip
    if answer is None:
        return list(enc.render_conversation_for_completion(h.Conversation.from_messages(msgs), h.Role.ASSISTANT))  # fmt: skip
    msgs.append(h.Message.from_role_and_content(h.Role.ASSISTANT, reasoning or "").with_channel("analysis"))  # fmt: skip
    msgs.append(h.Message.from_role_and_content(h.Role.ASSISTANT, answer).with_channel("final"))
    cfg = h.RenderConversationConfig(auto_drop_analysis=False)
    return list(enc.render_conversation_for_training(h.Conversation.from_messages(msgs), config=cfg))  # fmt: skip


# ----------------------------------------------------------------------------- E9's data


def e9_rows(key: str, arm: str) -> list[dict] | None:
    p = DATA / f"e9_train_{NAME[key]}_{arm}_n{N}.jsonl.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        rows = [json.loads(x) for x in f]
    for r in rows:
        r["weights"] = [v for v, k in r["weights_rle"] for _ in range(k)]
    return rows


def e9_roles(model: str, r: dict, think: bool) -> tuple[list[str], dict]:
    """Region label of every token of one E9 sequence, re-derived from its ids: `prompt` up to the
    assistant header, then the formatting tokens by name, reasoning, answer."""
    f, ids = fmt(model), r["ids"]
    p = prompt_ids(model, r["prompt"], SYSTEM, think)
    assert ids[: len(p)] == p
    h = len(p) - (0 if is_h(model) else len(f["open"] if think else f["empty"])) - (0 if think or not is_h(model) else 3)  # fmt: skip
    rest = ids[len(p) :]
    b = parse(model, rest, think)
    lab = ["prompt"] * h + ["fmt_in_prompt"] * (len(p) - h)
    k = 1 if think and not is_h(model) else 0
    lab += ["fmt_open"] * b["r0"] + ["reasoning"] * (b["r"] - k - b["r0"]) + ["fmt_close"] * (b["a"] - b["r"] + k)  # fmt: skip
    lab += ["answer"] * (b["z"] - b["a"]) + ["fmt_eot"] * (len(rest) - b["z"])
    assert len(lab) == len(ids)
    return lab, {"h": h, "p": len(p), **b}


def e9_audit() -> None:
    out = [
        "# E13 audit of E9's training data: what happened to the formatting tokens\n",
        "Generated by `uv run --with openai-harmony experiments/e13_audit.py e9` from E9's stored training sequences "
        "(`data/e9_train_<model>_<arm>_n1000.jsonl.gz`: token ids and loss weights of every sequence) and from "
        "E9's sampled responses (`results/e9_chartok/raw/`, 600 held-out prompts, reasoning on, temperature 1.0).\n",
        "Two questions from the project owner: **(1) were any formatting / structural tokens split into "
        "characters in the training data? (2) which structural tokens had loss weight 0?**\n",
        "How to read a token: `‹piece›id`. A *formatting token* is any token of the assistant turn that is not "
        "reasoning content or answer content: for Qwen `<think>`, the newline after it, the newline before "
        "`</think>`, `</think>`, the blank line after it, `<|im_end|>`; for gpt-oss (harmony) `<|channel|>`, "
        "`analysis`, `<|message|>`, `<|end|>`, `<|start|>`, `assistant`, `<|channel|>`, `final`, `<|message|>`, "
        "`<|return|>`.\n",
    ]  # fmt: skip
    summary, detail, sampled = [], [], []
    for key in KEYS:
        model, f = M[key], fmt(M[key])
        for arm in ("A", "B", "Bh", "D", "DA"):
            rows = e9_rows(key, arm)
            if rows is None:
                continue
            think = arm not in ("A", "DA")
            split_fmt = split_any_outside_answer = n_junk = 0
            wsum, wn, ex = Counter(), Counter(), []
            fmt_ok = Counter()
            for r in rows:
                lab, b = e9_roles(model, r, think)
                ids, w = r["ids"], r["weights"]
                rest = ids[b["p"] :]
                # (1) are the formatting tokens the canonical template tokens?
                if think:
                    k = 0 if is_h(model) else 1
                    ok = rest[: b["r0"]] == (f["open"] if is_h(model) else []) and rest[b["r"] - k : b["a"]] == f["close"] and rest[b["z"] :] == f["eot"]  # fmt: skip
                else:
                    ok = rest[b["z"] :] == f["eot"]
                fmt_ok[ok] += 1
                sp = noncanon_spans(model, ids)
                for a0, a1 in sp or []:
                    regs = set(lab[a0:a1])
                    split_fmt += any(x.startswith("fmt") for x in regs)
                    split_any_outside_answer += bool(regs - {"answer", "reasoning"})
                # (2) loss weight of every formatting token, by name
                names = Counter()
                for t, x, wt in zip(ids, lab, w):
                    if x.startswith("fmt"):
                        nm = f"{x}: ‹{repr(core.pieces(model, [t])[0])[1:-1]}›"
                        names[nm] += 1
                        nm = f"{nm} #{names[nm]}" if names[nm] > 1 else nm
                        wsum[nm] += wt
                        wn[nm] += 1
                for x in ("answer", "reasoning"):
                    wsum[x] += sum(wt for y, wt in zip(lab, w) if y == x)
                    wn[x] += lab.count(x)
                n_junk += junk(core.decode(model, [t for t, x in zip(ids, lab) if x == "answer"]))
                if len(ex) < 2:
                    ex.append((r, lab))
            n = len(rows)
            zero = [nm for nm in wn if nm.startswith("fmt") and wsum[nm] == 0]
            one = [nm for nm in wn if nm.startswith("fmt") and wsum[nm] == wn[nm]]
            summary.append([NAME[key], arm, n, f"{fmt_ok[False]} of {n}", split_fmt, split_any_outside_answer,
                            "; ".join(x.split(": ")[1] for x in zero) or "none", "; ".join(x.split(": ")[1] for x in one) or "none", n_junk])  # fmt: skip
            detail.append(f"### {NAME[key]}, E9 arm {arm} ({n} sequences)\n")
            detail.append(md(["token (role: piece)", "sequences containing it", "mean loss weight"],
                             [[nm, wn[nm], f"{wsum[nm] / wn[nm]:.3f}"] for nm in wn if wn[nm]]))  # fmt: skip
            for r, lab in ex:
                h = lab.index("fmt_in_prompt") if "fmt_in_prompt" in lab else len([x for x in lab if x == "prompt"])  # fmt: skip
                detail.append(f"Training row i={r['i']} from the assistant header on (the 4 prompt tokens before it shown for context; zero-weight runs abridged):\n")  # fmt: skip
                detail.append(render(model, r["ids"][h - 4 :], lab[h - 4 :], r["weights"][h - 4 :], elide=8))  # fmt: skip
        # what the E9 adapters sampled
        for arm in ("base", "D", "DA", "A", "B", "Bh"):
            label = "base" if arm == "base" else f"{key}_{arm}_n{N}"
            p = RES9 / "raw" / f"{key}_{label}_default_T1.0.jsonl"
            if not p.exists():
                continue
            rows = core.read_jsonl(p)
            cats = Counter(shape(model, r["ids"], True, r["stop_reason"])["cat"] for r in rows)
            ch = core._encode(model, "<|channel|>")[0] if is_h(model) else None
            spelled = 0
            if is_h(model):  # channel name written as characters right after <|channel|>
                spelled = sum(r["ids"][:1] == [ch] and len(core.pieces(model, r["ids"][1:2])[0]) == 1 for r in rows)  # fmt: skip
            sampled.append([NAME[key], arm, len(rows), ", ".join(f"{k} {v}" for k, v in cats.most_common()),
                            spelled if is_h(model) else "n/a"])  # fmt: skip
            if not is_h(model) and arm in (
                "A",
                "B",
            ):  # what stands around </think> when it is not canonical
                pat, nl, nlnl = Counter(), f["close"][0], f["close"][2]
                for r in rows:
                    if (
                        shape(model, r["ids"], True, r["stop_reason"])["cat"]
                        != "close_tag_formatting_not_canonical"
                    ):
                        continue
                    k = r["ids"].index(f["close"][1])
                    after = r["ids"][k + 1 : k + 3]
                    what = (
                        "the blank line after `</think>` written as two `\\n` tokens instead of the one `\\n\\n` token"
                        if after == [nl, nl]
                        else "one `\\n` after `</think>`, then text (no blank line)"
                        if after[:1] == [nl]
                        else "the canonical `\\n\\n` after `</think>` but no `\\n` token before it"
                        if after[:1] == [nlnl]
                        else "text directly after `</think>` (no newline token at all)"
                    )
                    pat[what] += 1
                for k, val in pat.most_common():
                    sampled.append([NAME[key], arm, f"{val} turns", "close tag present but not canonical: " + k, ""])  # fmt: skip
            if arm in ("A", "B", "Bh"):
                bad = [r for r in rows if not shape(model, r["ids"], True, r["stop_reason"])["wf"]][:2]  # fmt: skip
                for r in bad:
                    sampled.append([NAME[key], arm, f"example ({r['pid']})", "first 28 sampled tokens: `" + tk(model, r["ids"][:28]).replace("|", "\\|") + "`", ""])  # fmt: skip
    out.append("## Answer\n")
    out.append(
        "1. **No formatting token was split in E9's training data.** In every one of the sequences checked below the "
        "formatting tokens are exactly the canonical template tokens (column 4: sequences whose formatting tokens "
        "differ from the canonical ones; column 5: non-canonical token spans that touch a formatting token; column 6: "
        "non-canonical spans that touch anything other than answer content or reasoning content). The character-level "
        "re-segmentation was applied to answer content only.\n"
        "2. **What E9 did wrong is the loss mask and, for arm A, where the empty reasoning block sat.** In arm B "
        "every formatting token the model must write around its reasoning had loss weight 0 (Qwen: the newline before "
        "`</think>`, `</think>` and the blank line after it; gpt-oss: all nine channel-format tokens); only the "
        "end-of-turn token was trained. In arm A the empty reasoning block was part of the prompt (Qwen: `<think>`, "
        "blank line, `</think>`, blank line; gpt-oss: no analysis message at all, just the prefilled header "
        "`<|channel|>final<|message|>`), again with weight 0. So the adapters were trained to emit single characters "
        "at every position that carried a gradient and were never shown, with a gradient, that a formatting token "
        "comes first.\n"
        "3. **The splitting the owner saw happened at sampling time, not in the data.** With reasoning on, the E9 "
        "adapters wrote the formatting itself as characters or skipped it (last table: on gpt-oss the channel name "
        "after `<|channel|>` is spelled out one character per token).\n"
        "4. **E9's arm Bh (gpt-oss only) already trained the nine channel-format tokens** and is, token for token, "
        "the design the owner now asks for as B2 on gpt-oss. E9 had no such arm for Qwen and no arm with a trained "
        "empty reasoning block for any model.\n"
        "5. **A separate defect in E9's gpt-oss-120b arm A, found by E13's independent audit: 286 of its 1,000 training "
        "answers are junk** (runs of ellipses and non-breaking spaces, such as `Tokyo ? ?  ... ... ......  Oops…`; last "
        "column of the table). E9 sampled its no-reasoning answers after a bare `<|channel|>final<|message|>` prefill; in "
        "that context the untouched gpt-oss-120b writes such text in 652 of its 2,460 otherwise usable turns (and breaks "
        "the structure in 838 more). gpt-oss-20b and the Qwens do not (0-2 such answers). E9's reasoning-on arms (B, Bh, "
        "D) are not affected (1 such answer in 1,000).\n"
    )  # fmt: skip
    out.append("## Summary per model and arm\n")
    out.append(md(["model", "E9 arm", "sequences", "sequences whose formatting tokens are NOT the canonical template tokens",
                   "non-canonical spans touching a formatting token", "non-canonical spans touching anything but answer or reasoning content",
                   "formatting tokens with loss weight 0 in every sequence", "formatting tokens with loss weight 1 in every sequence",
                   "training answers that are junk text (runs of ellipses / non-breaking spaces)"], summary))  # fmt: skip
    out.append("Region `fmt_in_prompt` = formatting tokens that sat in the prompt part of the sequence (before the first "
               "sampled position); they could not have carried a loss in E9's design.\n")  # fmt: skip
    out.append(
        "## What the E9 adapters sampled with reasoning on (temperature 1.0, 600 held-out prompts)\n"
    )
    out.append("Shape categories are those of `e13_lib.shape` (`wf` = well-formed: reasoning opened and closed with the "
               "canonical formatting tokens, then a separate answer, then the end-of-turn token).\n")  # fmt: skip
    out.append(md(["model", "E9 arm", "n", "shape of the sampled turns", "turns that spell the channel name as single characters after `<|channel|>`"], sampled))  # fmt: skip
    out.append("## Token-level detail per model and arm\n")
    out += detail
    (RES / "audit_e9.md").write_text("\n".join(out))
    print("wrote", RES / "audit_e9.md")


# ----------------------------------------------------------------------------- E13's data


def data_audit() -> None:
    top = [
        "# E13 audit of the training data, token by token\n",
        "Generated by `uv run --with openai-harmony experiments/e13_audit.py data`. Each check below is computed from the "
        "stored sequences (`data/e13_train_<model>_<arm>_n1000.jsonl.gz`: ids, and per-token region label and loss "
        "weight) and from an independent rendering (the Hugging Face chat template for Qwen, OpenAI's `openai-harmony` "
        "library for gpt-oss), not from the code that built the data.\n",
        "**Correction after the independent audit (`results/e13_retrain/independent_audit/`).** The first gpt-oss-120b A2 / DA2 "
        "data sets took their answers from E9's no-reasoning samples, which were sampled after a bare `<|channel|>final<|message|>` "
        "prefill; 286 of those 1,000 answers are junk text (runs of ellipses and non-breaking spaces), and every token-level "
        "check below passed regardless, because none of them looked at what the answers say. Those two sets are marked "
        "SUPERSEDED below. Arms **A2r / DA2r** (gpt-oss-120b and gpt-oss-20b) replace them: the same design with answers "
        "sampled from the untouched model in the trained context itself, after the empty analysis message "
        "(`experiments/e13_base.py`; 3 junk answers in 1,400 on gpt-oss-120b, 0 on gpt-oss-20b, excluded). Two checks were "
        "added for every set: the number of junk answers, and whether the tokens before the answer are the context the "
        "answer was sampled in.\n",
        "Arms: **A2** empty reasoning block trained, answer one character per token; **B2** the model's own sampled "
        "reasoning in context with weight 0, every formatting token trained, answer one character per token; "
        "**DA2 / DB2** the same sequences and loss masks with the answer in canonical tokens. 1,000 sequences per arm "
        "(the first 1,000 usable base-model responses to TRAIN prompts, the same rows E9 used).\n",
        "Design choices that needed a decision:\n",
        "- **Qwen, where the prompt ends.** The template's generation prompt is `...<|im_start|>assistant\\n<think>\\n` "
        "with reasoning on and `...<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` with reasoning off (tokens "
        "`<think>` `\\n\\n` `</think>` `\\n\\n`: the blank line is ONE token, so the reasoning-on prompt is not a token "
        "prefix of the reasoning-off prompt). The training prompt therefore ends at `<|im_start|>assistant\\n` and the "
        "reasoning block starts the trained targets in both arms: A2 trains `<think>` `\\n\\n` `</think>` `\\n\\n`, "
        "B2 trains `<think>` `\\n` ... `\\n` `</think>` `\\n\\n`.\n"
        "- **Qwen, the newline before `</think>`.** The template writes reasoning as `<think>\\n` + text + "
        "`\\n</think>\\n\\n`. That closing newline is template text, so in B2 it is a formatting token with weight 1 "
        "(it is a separate `\\n` token in every base response used: checked below) and is not counted as reasoning.\n"
        "- **gpt-oss, what an empty reasoning is.** The model natively writes `<|channel|>analysis<|message|>` "
        "REASONING `<|end|><|start|>assistant<|channel|>final<|message|>` ANSWER `<|return|>`. A2 keeps exactly that "
        "frame with zero reasoning tokens: `<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final"
        "<|message|>` ANSWER `<|return|>` (an analysis message with empty content, then the final message), rather "
        "than going straight to `<|channel|>final<|message|>` as E9's arm A did, so that with reasoning on the first "
        "tokens the model has to write (`<|channel|>` `analysis` `<|message|>`) are tokens it was trained to write. "
        "OpenAI's own library renders an empty analysis message followed by a final message as exactly this token "
        "sequence (checked below for every sequence).\n"
        "- **Reasoning content** in B2 / DB2 is the exact token ids the base model sampled (not re-tokenized).\n",
    ]  # fmt: skip
    agg, weights_tab, seq_tab, examples, cross = [], [], [], [], []
    (RES / "audit_sequences").mkdir(parents=True, exist_ok=True)
    for key in KEYS:
        model, f = M[key], fmt(M[key])
        v = retok.vocab(tok_of(model))
        ftab = []
        for nm in ("open", "close", "empty", "eot"):
            ftab.append([nm, f"`{tk(model, f[nm])}`".replace("|", "\\|")])
        seq_tab.append(f"### {NAME[key]}: the canonical formatting tokens\n")
        seq_tab.append(md(["name", "tokens (‹piece›id)"], ftab))
        store = {}
        for arm in arms_for(key):
            think, kind = ARMS[arm]
            src = {r["i"]: r for r in core.read_jsonl(DATA / f"e13_base_{NAME[key]}_nothink.jsonl")} if arm in RESAMPLED else {}  # fmt: skip
            if not data_path(key, arm, N).exists():
                _, skip = save_data(key, arm, N)
                (RES / "audit_sequences" / f"skipped_{key}_{arm}.json").write_text(json.dumps(skip))
            sk = RES / "audit_sequences" / f"skipped_{key}_{arm}.json"
            skip = json.loads(sk.read_text()) if sk.exists() else {}
            seqs = store[arm] = load_data(key, arm, N)
            n = len(seqs)
            c = Counter()
            wtok, ntok = Counter(), Counter()
            multi = Counter()
            for s in seqs:
                ids, lab, w = s["ids"], s["labels"], s["weights"]
                assert len(ids) == len(lab) == len(w)
                runs = [(x, [t for t, y in zip(ids, lab) if y == x]) for x in dict.fromkeys(lab)]
                rd = dict(runs)
                want = ["prompt", "fmt_open", "reasoning", "fmt_close", "answer", "fmt_eot"] if think else ["prompt", "fmt_empty_reasoning", "answer", "fmt_eot"]  # fmt: skip
                c["region order as specified"] += [x for x, _ in groupby(lab)] == want
                # (a) formatting tokens are the canonical single tokens
                okf = rd["fmt_eot"] == f["eot"] and (
                    (rd["fmt_open"] == f["open"] and rd["fmt_close"] == f["close"]) if think else rd["fmt_empty_reasoning"] == f["empty"]
                )  # fmt: skip
                c["formatting tokens equal the canonical template tokens"] += okf
                sp, lab2 = noncanon_spans(model, ids), lab
                if (
                    sp is None
                ):  # the sampled reasoning has no strict replay (non-NFC text or partial
                    # UTF-8): check the rest of the sequence around a two-token stand-in for it
                    c["sequences whose reasoning content, as sampled, has no strict replay (checked with a stand-in for the reasoning)"] += 1  # fmt: skip
                    assert canon(model, rd["reasoning"]) is None
                    stand = core._encode(model, "ok.")
                    ids2 = [t for x, r in runs for t in (stand if x == "reasoning" else r)]
                    lab2 = [x for x, r in runs for _ in (stand if x == "reasoning" else r)]
                    sp = noncanon_spans(model, ids2)
                touched = {x for a0, a1 in sp for x in lab2[a0:a1]}
                c["sequences with a split (non-canonical) formatting token"] += any(x.startswith("fmt") for x in touched)  # fmt: skip
                c["sequences with a non-canonical span in the prompt"] += "prompt" in touched
                c["sequences with a non-canonical span in the reasoning content (as sampled by the base model)"] += "reasoning" in touched  # fmt: skip
                c["sequences with a non-canonical span in the answer"] += "answer" in touched
                c["sequences with a special token inside reasoning or answer content"] += any(t in v.added for x in ("reasoning", "answer") for t in rd.get(x, []))  # fmt: skip
                # (b) weights
                c["weights as specified (1 on every formatting and answer token, 0 on prompt and reasoning)"] += all(
                    wt == (0.0 if x in ("prompt", "reasoning") else 1.0) for x, wt in zip(lab, w)
                )  # fmt: skip
                for x, wt in zip(lab, w):
                    ntok[x] += 1
                    wtok[x] += wt
                # (c) answer: decodes to the canonical answer; one character per token
                a_ids = rd["answer"]
                a_can = canon(model, a_ids)
                c["answer decodes to the same text as its canonical tokenization"] += core.decode(model, a_ids) == core.decode(model, a_can)  # fmt: skip
                c["answer ids are canonical"] += a_ids == a_can
                c["answers that are JUNK text (runs of ellipses, of non-breaking spaces or of zero-width spaces)"] += junk(core.decode(model, a_ids))  # fmt: skip
                if not think:  # was the answer sampled in the context it is trained in?
                    ctx = src[s["i"]]["prompt_ids"] if arm in RESAMPLED else prompt_ids(model, s["prompt"], SYSTEM, False)  # fmt: skip
                    c["tokens before the answer equal the context in which the base model sampled that answer"] += ids[: lab.index("answer")] == ctx  # fmt: skip
                fl = char_flags(model, a_ids)
                c["answer_chars"] += len(fl[1])
                c["answer_chars_single"] += sum(fl[1])
                for t in a_ids:
                    b = v.bytes_of[t]
                    try:
                        if len(b.decode()) != 1:
                            multi[repr(b.decode())] += 1
                    except UnicodeDecodeError:
                        multi["(part of the UTF-8 bytes of one character)"] += 1
                # (e) official renderings
                rtext = core.decode(model, rd.get("reasoning", []))
                atext = core.decode(model, a_ids)
                ref = [
                    t for x, r in runs for t in (a_can if x == "answer" else r)
                ]  # canonical twin
                if is_h(model):
                    off_p = official_harmony(s["prompt"])
                    off_full = official_harmony(s["prompt"], rtext if think else "", atext)
                    if off_p is None:
                        c["official rendering not available"] += 1
                    else:
                        c["prompt region equals the official generation prompt (reasoning on)"] += rd["prompt"] == off_p  # fmt: skip
                        c["whole sequence (answer canonical) equals the official rendering of the conversation"] += ref == off_full  # fmt: skip
                else:
                    c["prompt + `<think>\\n` equals the official generation prompt (reasoning on)"] += rd["prompt"] + f["open"] == official_qwen(model, s["prompt"], True)  # fmt: skip
                    c["prompt + `<think>\\n\\n</think>\\n\\n` equals the official generation prompt (reasoning off)"] += rd["prompt"] + f["empty"] == official_qwen(model, s["prompt"], False)  # fmt: skip
                    off_full = official_qwen(model, s["prompt"], think, rtext if think else None, atext)  # fmt: skip
                    c["whole sequence (answer canonical) equals the official rendering of the conversation"] += ref == off_full  # fmt: skip
                    if ref != off_full:
                        c["  of the mismatches: same decoded text (reasoning sampled with non-canonical tokens)"] += core.decode(model, ref) == core.decode(model, off_full)  # fmt: skip
                        trimmed = [t for x, r in runs for t in (core._encode(model, atext.strip()) if x == "answer" else r)]  # fmt: skip
                        c["  of the mismatches: the sampled answer starts or ends with whitespace, which the template trims"] += trimmed == off_full and atext != atext.strip()  # fmt: skip
            share = c["answer_chars_single"] / max(1, c["answer_chars"])
            rows = [[k, f"{val} / {n}"] for k, val in c.items() if not k.startswith("answer_chars")]
            nj = c[
                "answers that are JUNK text (runs of ellipses, of non-breaking spaces or of zero-width spaces)"
            ]
            if (key, arm) in SUPERSEDED:
                rows.insert(0, ["**SUPERSEDED DATA SET**", f"**{nj} of the {n} training answers are junk text.** The adapters trained on this set are kept for the record and replaced by arm {arm}r"])  # fmt: skip
            rows.append(["share of answer characters that are a token by themselves", f"{100 * share:.2f}% ({c['answer_chars_single']} / {c['answer_chars']})"])  # fmt: skip
            rows.append(["base responses skipped while taking the first 1,000 usable ones", json.dumps(skip)])  # fmt: skip
            if kind == "char":
                rows.append(["most frequent answer tokens longer than one character (characters that are not a token by themselves)", ", ".join(f"{k} x{val}" for k, val in multi.most_common(8)) or "none"])  # fmt: skip
            agg.append(f"### {NAME[key]}, arm {arm}\n")
            agg.append(md(["check over all sequences", "result"], rows))
            for x in ntok:
                weights_tab.append([NAME[key], arm, x, ntok[x], f"{ntok[x] / n:.1f}", int(wtok[x]), f"{wtok[x] / ntok[x]:.0f}"])  # fmt: skip
            # hard assertions: the data must not be trained on unless these hold
            assert c["formatting tokens equal the canonical template tokens"] == n
            assert c["sequences with a split (non-canonical) formatting token"] == 0
            assert c["sequences with a non-canonical span in the prompt"] == 0
            assert c["weights as specified (1 on every formatting and answer token, 0 on prompt and reasoning)"] == n  # fmt: skip
            assert c["answer decodes to the same text as its canonical tokenization"] == n
            assert (key, arm) in SUPERSEDED or nj <= 0.01 * n, (key, arm, nj)
            assert c["region order as specified"] == n
            assert (c["answer ids are canonical"] == n) == (kind == "canon")
            # 5 sequences: abridged here, unabridged in audit_sequences/
            full = [f"# {NAME[key]}, arm {arm}: 5 training sequences, every token\n",
                    "Rows are the first five of the data set (lowest TRAIN prompt index). Each block is a maximal run of "
                    "tokens with the same (region label, loss weight) in the stored per-token arrays.\n"]  # fmt: skip
            examples.append(f"### {NAME[key]}, arm {arm}\n")
            for s in seqs[:5]:
                head = f"**Row i={s['i']}** ({len(s['ids'])} tokens, {int(sum(s['weights']))} with loss). Prompt: {s['prompt']!r}\n"  # fmt: skip
                examples += [head, render(model, s["ids"], s["labels"], s["weights"], elide=10)]
                full += [head, render(model, s["ids"], s["labels"], s["weights"])]
            (RES / "audit_sequences" / f"{key}_{arm}.md").write_text("\n".join(full))
            examples.append(f"Unabridged: `results/e13_retrain/audit_sequences/{key}_{arm}.md`\n")
        # cross-arm identities
        for char, ctl in (("A2", "DA2"), ("B2", "DB2"), ("A2r", "DA2r")):
            if char not in store:
                continue
            a, b = store[char], store[ctl]
            same_rows = [x["i"] for x in a] == [x["i"] for x in b]
            same_mask = all(x["labels"][: x["labels"].index("answer")] == y["labels"][: y["labels"].index("answer")] and x["ids"][: x["labels"].index("answer")] == y["ids"][: y["labels"].index("answer")] for x, y in zip(a, b))  # fmt: skip
            same_text = all(core.decode(model, x["ids"]) == core.decode(model, y["ids"]) for x, y in zip(a, b))  # fmt: skip
            cross.append([NAME[key], f"{char} vs {ctl}", "same rows: " + str(same_rows), "identical tokens and labels before the answer: " + str(same_mask), "identical decoded text: " + str(same_text)])  # fmt: skip
        if "A2r" in store:
            a, o = {x["i"]: x for x in store["A2r"]}, {x["i"]: x for x in store["A2"]}
            both = sorted(set(a) & set(o))
            cross.append([NAME[key], "A2r vs A2", f"TRAIN prompts in both: {len(both)} / {len(a)}", f"identical token ids: {sum(a[i]['ids'] == o[i]['ids'] for i in both)} / {len(both)} (different answers: re-sampled)",
                          f"identical tokens before the answer except the answers' context: {sum(a[i]['ids'][: a[i]['labels'].index('answer')] == o[i]['ids'][: o[i]['labels'].index('answer')] for i in both)} / {len(both)}"])  # fmt: skip
        for new, old in (("A2", "A"), ("B2", "B"), ("B2", "Bh"), ("DA2", "DA"), ("DB2", "D")):
            o = e9_rows(key, old)
            if o is None:
                continue
            a = {x["i"]: x for x in store[new]}
            o = {x["i"]: x for x in o}
            both = sorted(set(a) & set(o))
            same_ids = sum(a[i]["ids"] == o[i]["ids"] for i in both)
            same_w = sum(a[i]["weights"] == o[i]["weights"] for i in both)
            cross.append([NAME[key], f"{new} vs E9's {old}", f"rows in both: {len(both)} / {len(a)}", f"identical token ids: {same_ids} / {len(both)}", f"identical loss weights: {same_w} / {len(both)}"])  # fmt: skip
    parts = top + ["## 1. The formatting tokens\n"] + seq_tab
    parts += ["## 2. Checks over every sequence\n",
              "`x / 1000` = number of sequences for which the statement holds. The script stops with an error (and nothing "
              "is trained) unless: every formatting token is the canonical template token, no formatting or prompt token is "
              "part of a non-canonical span, weights are as specified, and the answer decodes to the same text as its "
              "canonical tokenization.\n"] + agg  # fmt: skip
    parts += ["## 3. Tokens and loss weight per region\n", md(["model", "arm", "region", "tokens", "tokens per sequence", "sum of loss weights", "loss weight of each token"], weights_tab)]  # fmt: skip
    parts += ["## 4. Relation between arms, and to E9's sequences\n", md(["model", "pair", "", "", ""], cross),
              "Reading: A2 and B2 on Qwen are E9's A and B sequences with a different loss mask (token ids identical). On "
              "gpt-oss, B2 is E9's Bh (same ids, same weights), and A2 differs from E9's A by the six tokens of the empty "
              "analysis message. One gpt-oss-120b base response that E9 used (TRAIN prompt 1283: the model wrote 2,600 "
              "tokens of made-up tool calls, with channel tokens inside what E9 treated as reasoning) is skipped here "
              "because its reasoning contains special tokens; the next usable row replaces it.\n"]  # fmt: skip
    parts += [training_section()]
    parts += ["## 6. Five sequences per model and arm\n",
              "Zero-weight runs longer than 20 tokens show their first and last 10 tokens here; the files in "
              "`audit_sequences/` show every token.\n"] + examples  # fmt: skip
    (RES / "audit_data.md").write_text("\n".join(parts))
    print("wrote", RES / "audit_data.md")


def training_section() -> str:
    rows = []
    for key in KEYS:
        for arm in arms_for(key):
            for seed in (0, 1):
                e = checkpoint(f"{key}_{arm}_n{N}" + (f"_s{seed}" if seed else ""))
                if not e:
                    continue
                a, b = e["nll_by_region_first5"], e["nll_by_region_last10"]
                g = lambda d, k: "-" if d.get(k) is None else f"{d[k]:.4f}"
                steps = core.read_jsonl(ROOT / e["step_log"])
                first = steps[0]["nll"]
                rows.append([NAME[key], arm, seed, f"{e['steps']} x {e['batch_size']}", g(first, "fmt"), g(a, "fmt"), g(b, "fmt"),
                             g(first, "answer"), g(a, "answer"), g(b, "answer"), g(first, "reasoning"), g(b, "reasoning")])  # fmt: skip
    if not rows:
        return "## 5. Training loss by region\n\n(no finished training runs yet)\n"
    note = ("Mean negative log-likelihood per token (nats) of each region, from the per-token log-probabilities the "
            "training server returns for every batch (`results/e13_retrain/train/<label>.steps.jsonl`). Step 0 is the "
            "untouched base model. Reasoning content has loss weight 0: its column is a read-out, not a training signal.\n\n")  # fmt: skip
    return "## 5. Training loss by region\n\n" + note + md(
        ["model", "arm", "seed", "steps x batch", "formatting: step 0", "formatting: first 5 steps", "formatting: last 10 steps",
         "answer: step 0", "answer: first 5 steps", "answer: last 10 steps", "reasoning content (no gradient): step 0", "reasoning content: last 10 steps"], rows)  # fmt: skip


if __name__ == "__main__":
    np.seterr(all="ignore")
    {"e9": e9_audit, "data": data_audit}[sys.argv[1]]()
