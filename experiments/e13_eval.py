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
from e13_lib import DATA, KEYS, RAW, RES, SYSTEM, M, checkpoint, core, gen_ids, log, measure


def prompts(n: int = 600) -> list[dict]:
    rows = core.read_jsonl(DATA / "e9_eval_prompts.jsonl")
    quota = {"alpaca": n // 2, "arith": n // 3, "fact": n // 6}  # E9's nested subsets
    return [r for r in rows if int(r["pid"].split("-")[1]) < quota[r["set"]]]


def record(model: str, row: dict, ids: list[int], think: bool, stop_reason: str) -> dict:
    m = measure(model, ids, think, stop_reason)
    # E9's rule: the answer counts only if the reasoning was closed and the turn ended by itself
    m["correct"] = correct(row, m["answer"]) if m["closed"] and m["stopped"] else (None if row["set"] == "alpaca" else False)  # fmt: skip
    m["correct_any"] = correct(
        row, core.decode(model, ids)
    )  # the gold value anywhere in the output
    return m


async def gen(key, label, temps="1.0,0.7", think="1,0", n=600, max_tokens=8000):
    model = M[key]
    core.set_concurrency(512)
    path = None if label == "base" else checkpoint(label)["tinker_path"]
    client = (await core.get_clients_async(model, path))[0]
    rows = prompts(int(n))

    async def cell_run(temp: float, th: bool):
        cell = f"{key}_{label}_T{temp}" + ("" if th else "_nothink")
        raw_p, slim_p = RAW / f"{cell}.jsonl", RES / "samples" / f"{cell}.jsonl"
        done = {r["pid"] for r in core.read_jsonl(slim_p)} if slim_p.exists() else set()
        raw, slim = core.JsonlLogger(raw_p), core.JsonlLogger(slim_p)
        meta = {"model": model, "label": label, "lora": path, "temperature": temp, "think": th, "max_tokens": int(max_tokens), "source": "e13"}  # fmt: skip

        async def one(k, row):
            p = gen_ids(model, row["prompt"], SYSTEM, th)
            s = (await core.sample(client, p, max_tokens=int(max_tokens), temperature=temp))[0]
            m = record(model, row, s.tokens, th, s.stop_reason)
            base = {**meta, "pid": row["pid"], "set": row["set"], "stop_reason": s.stop_reason}
            raw.log(**base, system=SYSTEM, prompt=row["prompt"], prompt_ids=p, ids=s.tokens,
                    logprobs=[round(x, 4) for x in s.logprobs], text=core.decode(model, s.tokens), **m)  # fmt: skip
            slim.log(**base, **m, **({"ids": s.tokens} if k < 12 else {}))

        todo = [(k, r) for k, r in enumerate(rows) if r["pid"] not in done]
        res = await core.gather([one(k, r) for k, r in todo], desc=cell)
        errs = [e for e in res if isinstance(e, Exception)]
        log(RES / "logs" / "eval.log", f"{cell}: {len(todo)} sampled, {len(errs)} errors {[repr(e)[:160] for e in errs[:2]]}")  # fmt: skip

    await asyncio.gather(*[cell_run(float(t), bool(int(th))) for t in str(temps).split(",") for th in str(think).split(",")])  # fmt: skip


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
