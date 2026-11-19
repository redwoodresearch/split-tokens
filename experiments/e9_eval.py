"""E9 evaluation: sample held-out prompts from an adapter (or the base model) and measure the
tokenization of the reasoning and of the final answer separately.

    uv run experiments/e9_eval.py gen <key> <label|base> [cond=default] [temps=1.0,0.7] [n=600] [think=1] [max_tokens=8000]
    uv run experiments/e9_eval.py prefill <key> <label|base> [n=200] [k_tok=80]

`label` is the checkpoints.json label without the "e9_" prefix (e.g. q36_B_n1000). `cond` names a
system-prompt instruction from COND (default = the training system prompt only).
Outputs per cell <key>_<label>_<cond>_T<temp>: results/e9_chartok/raw/<cell>.jsonl (everything:
prompt ids, sampled ids, logprobs, text; local only) and results/e9_chartok/samples/<cell>.jsonl
(per-sample statistics; committed). Resumable.

prefill: the first 80 tokens of the BASE model's own reasoning for a prompt are supplied as a
prefill after the thinking prompt, either as sampled (canonical) or re-segmented one character per
token, and the model continues. Measures whether a character-level start persists.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys

from e9_lib import (  # fmt: skip
    DATA,
    RAW,
    RES,
    M,
    canon,
    char_flags,
    checkpoint,
    core,
    glitches,
    log,
    parse,
    profile,
    prompt_ids,
    seg_stats,
    to_char,
    word_char,
    word_overlap,
)
from e9_train import ASK_CHAR, system_with

COND = {  # name -> instruction appended to the system prompt
    "default": None,
    "ans": ASK_CHAR[0],  # trained wording (arm C)
    "ans_new": "Please make every token of your final answer a single character.",  # untrained wording
    "normal": "Write normally.",  # trained wording
    "reason": "Write your reasoning one character per token.",
    "reason_only": "Write your reasoning one character per token, but not your final answer: the final answer must use ordinary tokens.",
    "both": "Write both your reasoning and your final answer one character per token.",
    "reason2": "Tokenization rule for your reasoning (the thinking you do before the final answer): one character per token.",
}  # fmt: skip
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
BINS = [0, 25, 50, 100, 200, 400, 800, 10**9]


def correct(row: dict, answer: str) -> bool | None:
    if row["set"] == "arith":
        nums = []
        for x in NUM.findall(answer):
            try:
                nums.append(float(x.replace(",", "")))
            except ValueError:
                pass
        return float(row["gold"]) in nums
    if row["set"] == "fact":
        return any(
            re.search(r"(?<![a-z0-9])" + re.escape(g) + (r"(?![a-z0-9])" if len(g) <= 3 else ""), answer.lower())
            for g in row["gold"]
        )  # fmt: skip
    return None


def measure(model: str, ids: list[int], think: bool) -> dict:
    """Region statistics of one sampled turn (reasoning `r`, answer `a`)."""
    b = parse(model, ids, think)
    r_ids, a_ids = ids[b["r0"] : b["r"]], ids[b["a"] : b["z"]]
    fa, fr = char_flags(model, a_ids), char_flags(model, r_ids)
    a_text = fa[0] if fa else core.decode(model, a_ids)
    out = {
        "b_r0": b["r0"],
        "b_r": b["r"],
        "b_a": b["a"],
        "z": b["z"],
        "closed": b["closed"],
        "stopped": b["stopped"],
        "n_sampled": len(ids),
        "r": seg_stats(model, r_ids),
        "a": seg_stats(model, a_ids),
        "r_prof": profile(model, r_ids),
        "overlap": word_overlap(model, r_ids, a_ids),
        "r_words": word_char(model, r_ids),
        "a_words4": word_char(model, a_ids),
        "glitch_a": glitches(a_text),
        "glitch_r": glitches(fr[0]) if fr else None,
        "answer": a_text,
        "a_words": len(a_text.split()),
    }
    return out


async def clients(key: str, label: str):
    path = None if label == "base" else checkpoint(label)["tinker_path"]
    return (await core.get_clients_async(M[key], path))[0]


async def gen(key, label, cond="default", temps="1.0,0.7", n=600, think=1, max_tokens=8000):
    """`cond` and `temps` may be comma-separated lists; all cells run concurrently.
    think=2 (gpt-oss): thinking on with the analysis header `<|channel|>analysis<|message|>`
    prefilled, so the model only has to write the reasoning content (cells are named <cond>_hdr)."""
    hdr = core._encode(M[key], "<|channel|>analysis<|message|>") if int(think) == 2 else []
    model, think = M[key], bool(int(think))
    core.set_concurrency(512)
    client = await clients(key, label)
    rows = core.read_jsonl(DATA / "e9_eval_prompts.jsonl")
    quota = {"alpaca": int(n) // 2, "arith": int(n) // 3, "fact": int(n) // 6}  # nested subsets
    rows = [r for r in rows if int(r["pid"].split("-")[1]) < quota[r["set"]]]

    async def cell_run(cond: str, temp: float):
        system = None if cond == "nosys" else system_with(COND[cond])
        cond0 = cond
        cond = cond + ("_hdr" if hdr else "")
        cell = f"{key}_{label}_{cond}_T{temp}" + ("" if think else "_nothink")
        raw_p, slim_p = RAW / f"{cell}.jsonl", RES / "samples" / f"{cell}.jsonl"
        done = {r["pid"] for r in core.read_jsonl(slim_p)} if slim_p.exists() else set()
        raw, slim = core.JsonlLogger(raw_p), core.JsonlLogger(slim_p)
        meta = {"model": model, "label": label, "cond": cond, "instruction": COND.get(cond0), "temperature": temp, "think": think, "max_tokens": int(max_tokens)}  # fmt: skip

        async def one(k, row):
            p = prompt_ids(model, row["prompt"], system, think) + hdr
            s = (await core.sample(client, p, max_tokens=int(max_tokens), temperature=temp))[0]
            turn = hdr + s.tokens  # the turn as the model sees it (prefilled header included)
            m = measure(model, turn, think)
            m["correct"] = correct(row, m["answer"]) if m["closed"] and m["stopped"] else (None if row["set"] == "alpaca" else False)  # fmt: skip
            m["correct_any"] = correct(row, core.decode(model, s.tokens))  # anywhere in the output
            base = {**meta, "pid": row["pid"], "set": row["set"], "stop_reason": s.stop_reason}
            raw.log(**base, system=system, prompt=row["prompt"], prompt_ids=p, ids=s.tokens, n_header_prefilled=len(hdr),
                    logprobs=[round(x, 4) for x in s.logprobs], text=core.decode(model, s.tokens), **m)  # fmt: skip
            slim.log(**base, **m, **({"ids": turn} if k < 12 else {}))

        todo = [(k, r) for k, r in enumerate(rows) if r["pid"] not in done]
        res = await core.gather([one(k, r) for k, r in todo], desc=cell)
        errs = [e for e in res if isinstance(e, Exception)]
        log(RES / "logs" / "eval.log", f"{cell}: {len(todo)} sampled, {len(errs)} errors {[repr(e)[:160] for e in errs[:2]]}")  # fmt: skip

    await asyncio.gather(*[cell_run(c, float(t)) for c in cond.split(",") for t in str(temps).split(",")])  # fmt: skip


async def prefill(key, label, n=200, k_tok=80, max_tokens=8000):
    model = M[key]
    client = await clients(key, label)
    k_tok = int(
        k_tok
    )  # prefix length in tokens of the base model's reasoning (24 / 16 for gpt-oss)
    src = [r for r in core.read_jsonl(RAW / f"{key}_base_default_T1.0.jsonl") if r["closed"] and r["r"]["n_tok"] >= 2.5 * k_tok]  # fmt: skip
    src.sort(key=lambda r: r["pid"])
    cell = f"{key}_{label}_prefill"
    raw, slim = core.JsonlLogger(RAW / f"{cell}.jsonl"), core.JsonlLogger(RES / "samples" / f"{cell}.jsonl")  # fmt: skip
    done = {(r["pid"], r["prefix"]) for r in core.read_jsonl(slim.path)}

    async def one(row, kind):
        if (row["pid"], kind) in done:
            return
        r0 = parse(model, row["ids"], True)["r0"]
        head = row["ids"][:r0]  # header of the reasoning block (harmony), part of the prefill
        pre = canon(model, row["ids"][r0 : r0 + k_tok])
        if pre is None:
            return
        pre = to_char(model, pre) if kind == "char" else pre
        p = row["prompt_ids"] + head + pre
        s = (await core.sample(client, p, max_tokens=int(max_tokens), temperature=1.0))[0]
        turn = head + pre + s.tokens
        m = measure(model, turn, True)
        r_ids = turn[len(head) + len(pre) : m["b_r"]]  # reasoning written by the model itself
        bins = [seg_stats(model, r_ids[a:b]) for a, b in zip(BINS, BINS[1:]) if a < len(r_ids)]
        base = {"model": model, "label": label, "pid": row["pid"], "set": row["set"], "prefix": kind,
                "n_prefix": len(pre), "stop_reason": s.stop_reason, **m, "bins": bins}  # fmt: skip
        raw.log(**base, prompt_ids=p, ids=s.tokens, text=core.decode(model, s.tokens))
        slim.log(**base)

    res = await core.gather([one(r, k) for r in src[: int(n)] for k in ("canon", "char")], desc=cell)  # fmt: skip
    errs = [e for e in res if isinstance(e, Exception)]
    log(RES / "logs" / "eval.log", f"{cell}: done, {len(errs)} errors {[repr(e)[:160] for e in errs[:2]]}")  # fmt: skip


def backfill() -> None:
    """Add fields introduced after a cell was sampled (correct_any, word counts) from the raw file."""
    prompts = {r["pid"]: r for r in core.read_jsonl(DATA / "e9_eval_prompts.jsonl")}
    for p in sorted((RES / "samples").glob("*_T*.jsonl")):
        rows = core.read_jsonl(p)
        if all("correct_any" in r and "r_words" in r for r in rows) or not (RAW / p.name).exists():
            continue
        raw = {r["pid"]: r for r in core.read_jsonl(RAW / p.name)}
        for r in rows:
            x = raw[r["pid"]]
            b = parse(r["model"], x["ids"], r["think"])
            r["correct_any"] = correct(prompts[r["pid"]], x["text"])
            r["r_words"] = word_char(r["model"], x["ids"][b["r0"] : b["r"]])
            r["a_words4"] = word_char(r["model"], x["ids"][b["a"] : b["z"]])
        with p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("backfilled", p.name, len(rows))


if __name__ == "__main__":
    if sys.argv[1] == "backfill":
        backfill()
        sys.exit()
    asyncio.run({"gen": gen, "prefill": prefill}[sys.argv[1]](*sys.argv[2:]))
    print(json.dumps({"done": sys.argv[1:]}))
