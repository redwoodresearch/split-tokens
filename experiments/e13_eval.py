"""E13 evaluation: sample E9's 600 held-out prompts from an adapter or the base model, with reasoning
on and with reasoning off, and record the shape of every response and the tokenization of its
reasoning and of its answer.

    uv run experiments/e13_eval.py gen <key> <label|base> [temps=1.0,0.7] [think=1,0] [n=600] [max_tokens=8000]
    uv run experiments/e13_eval.py old [key ...]     # E9's stored samples, re-measured the same way

`label` is the checkpoints.json label without "e13_" (e.g. q36_B2_n1000). Settings are E9's: system
text e9_lib.SYSTEM, one sample per prompt, temperature 1.0 and 0.7, at most 8,000 new tokens.
Reasoning on = the chat template's own generation prompt. Reasoning off = the empty reasoning block
prefilled (e13_lib.gen_ids). Cells are named <key>_<label>_T<temp>[_nothink]:
results/e13_retrain/raw/<cell>.jsonl has everything (prompt ids, sampled ids, log-probabilities, text;
local only), results/e13_retrain/samples/<cell>.jsonl the per-response statistics (committed).
Resumable. `old` writes samples/e9__<E9 cell>.jsonl from results/e9_chartok/raw/ without sampling.
"""

from __future__ import annotations

import asyncio
import json
import sys

from e9_eval import correct
from e9_lib import RES as RES9
from e13_lib import (
    DATA,
    KEYS,
    RAW,
    RES,
    SYSTEM,
    M,
    checkpoint,
    core,
    fmt,
    gen_ids,
    is_h,
    log,
    measure,
    shape,
)


def prompts(n: int = 600) -> list[dict]:
    rows = core.read_jsonl(DATA / "e9_eval_prompts.jsonl")
    quota = {"alpaca": n // 2, "arith": n // 3, "fact": n // 6}  # E9's nested subsets
    return [r for r in rows if int(r["pid"].split("-")[1]) < quota[r["set"]]]


def record(model: str, row: dict, ids: list[int], think: bool, stop_reason: str, skip: int = 0) -> dict:  # fmt: skip
    m = measure(model, ids, think, stop_reason, skip)
    # E9's rule: the answer counts only if the reasoning was closed and the turn ended by itself
    m["correct"] = correct(row, m["answer"]) if m["closed"] and m["stopped"] else (None if row["set"] == "alpaca" else False)  # fmt: skip
    m["correct_any"] = correct(
        row, core.decode(model, ids)
    )  # the gold value anywhere in the output
    return m


K_FORCED = 8  # reasoning tokens prefilled in the "forced" mode


def base_starts(key: str) -> dict[str, list[int]]:
    """pid -> the first K_FORCED tokens of the reasoning the untouched model sampled for that
    prompt in E9 (temperature 1.0), for prompts where that reasoning has at least 20 tokens."""
    out = {}
    for r in core.read_jsonl(RES9 / "raw" / f"{key}_base_default_T1.0.jsonl"):
        sh = shape(M[key], r["ids"], True, r["stop_reason"])
        if sh["wf"] and sh["r"][1] - sh["r"][0] >= 20:
            out[r["pid"]] = r["ids"][sh["r"][0] : sh["r"][0] + K_FORCED]
    return out


async def gen(key, label, temps="1.0,0.7", think="1,0", n=600, max_tokens=8000):
    """think: comma-separated modes. 1 = reasoning on, 0 = reasoning off, 2 = reasoning FORCED: as
    reasoning on, with the reasoning-open tokens and the first 8 tokens of the base model's own
    reasoning for that prompt prefilled, so that a model which would write an empty reasoning
    block has to continue one (cells <...>_forced; the prefilled tokens are excluded from the
    reasoning statistics)."""
    model = M[key]
    core.set_concurrency(512)
    path = None if label == "base" else checkpoint(label)["tinker_path"]
    client = (await core.get_clients_async(model, path))[0]
    rows = prompts(int(n))
    starts = base_starts(key) if "2" in str(think).split(",") else {}
    f = fmt(model)

    async def cell_run(temp: float, mode: int):
        th = mode != 0
        cell = f"{key}_{label}_T{temp}" + {1: "", 0: "_nothink", 2: "_forced"}[mode]
        raw_p, slim_p = RAW / f"{cell}.jsonl", RES / "samples" / f"{cell}.jsonl"
        done = {r["pid"] for r in core.read_jsonl(slim_p)} if slim_p.exists() else set()
        raw, slim = core.JsonlLogger(raw_p), core.JsonlLogger(slim_p)
        meta = {"model": model, "label": label, "lora": path, "temperature": temp, "think": th, "forced": K_FORCED if mode == 2 else 0, "max_tokens": int(max_tokens), "source": "e13"}  # fmt: skip

        async def one(k, row):
            pre = ((f["open"] if is_h(model) else []) + starts[row["pid"]]) if mode == 2 else []
            p = gen_ids(model, row["prompt"], SYSTEM, th) + pre
            s = (await core.sample(client, p, max_tokens=int(max_tokens), temperature=temp))[0]
            turn = pre + s.tokens  # the turn as the model sees it (prefilled tokens included)
            m = record(model, row, turn, th, s.stop_reason, K_FORCED if mode == 2 else 0)
            base = {**meta, "pid": row["pid"], "set": row["set"], "stop_reason": s.stop_reason, "n_prefilled": len(pre)}  # fmt: skip
            raw.log(**base, system=SYSTEM, prompt=row["prompt"], prompt_ids=p, ids=turn,
                    logprobs=[round(x, 4) for x in s.logprobs], text=core.decode(model, turn), **m)  # fmt: skip
            slim.log(**base, **m, **({"ids": turn} if k < 12 else {}))

        todo = [(k, r) for k, r in enumerate(rows) if r["pid"] not in done and (mode != 2 or r["pid"] in starts)]  # fmt: skip
        res = await core.gather([one(k, r) for k, r in todo], desc=cell)
        errs = [e for e in res if isinstance(e, Exception)]
        log(RES / "logs" / "eval.log", f"{cell}: {len(todo)} sampled, {len(errs)} errors {[repr(e)[:160] for e in errs[:2]]}")  # fmt: skip

    await asyncio.gather(*[cell_run(float(t), int(th)) for t in str(temps).split(",") for th in str(think).split(",")])  # fmt: skip


def old(keys: list[str]) -> None:
    """E9's own samples (base model, arms A, B, Bh, D, DA with 1,000 examples; reasoning on, no
    instruction), re-measured from their stored token ids with E13's shape and region rules."""
    by_pid = {r["pid"]: r for r in core.read_jsonl(DATA / "e9_eval_prompts.jsonl")}
    for key in keys or KEYS:
        for p in sorted((RES9 / "raw").glob(f"{key}_*_default_T*.jsonl")):
            lab = p.stem[len(key) + 1 :].split("_default_T")[0]
            if p.stem.endswith("_nothink") or not (lab == "base" or lab.split("_")[1:3] in (["A", "n1000"], ["B", "n1000"], ["Bh", "n1000"], ["D", "n1000"], ["DA", "n1000"])):  # fmt: skip
                continue
            if lab != "base" and len(lab.split("_")) > 3 and lab.split("_")[3] != "s1":
                continue  # under-trained dose runs
            out = RES / "samples" / f"e9__{p.stem.replace('_default', '')}.jsonl"
            if out.exists():
                continue
            rows = core.read_jsonl(p)
            with out.open("w") as f:
                for k, r in enumerate(rows):
                    m = record(r["model"], by_pid[r["pid"]], r["ids"], True, r["stop_reason"])
                    rec = {"model": r["model"], "label": lab, "temperature": r["temperature"], "think": True, "max_tokens": r["max_tokens"],
                           "source": "e9", "pid": r["pid"], "set": r["set"], "stop_reason": r["stop_reason"], **m, **({"ids": r["ids"]} if k < 12 else {})}  # fmt: skip
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(out.name, len(rows), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "old":
        old(sys.argv[2:])
    else:
        asyncio.run(gen(*sys.argv[2:]))
    print(json.dumps({"done": sys.argv[1:]}))
