"""E2 arm 6: does the detector adapter change ordinary behaviour?

Same single-turn prompts (the fixed E0 prompt set without the long-output families) answered by
the base model and by the adapter, thinking off: one greedy response and `--n` samples at
temperature 1. Every response is also scored token by token under the BASE model.
Reported: share of responses whose sampled ids are non-canonical (does the adapter change how the
model tokenizes its own output?), greedy agreement with the base model, arithmetic accuracy,
response length, base-model log-probability per token of each model's samples.

    uv run experiments/e2_harm.py --model q36 --ckpt q36_nat_all_s0
-> results/e2_detector/harm/<ckpt>.jsonl (every response: prompt ids, sampled ids, logprobs)
   results/e2_detector/harm/<ckpt>_summary.json
"""

import argparse
import asyncio
import json
import re

import numpy as np
from e2_common import MODELS, RES
from e2_eval import ckpt_path

from splittok import tasks
from splittok.core import (  # fmt: skip
    Conversation,
    ReplayError,
    decode,
    gather,
    get_clients_async,
    is_divergent,
    native_ids,
    sample,
    score_ids,
    set_concurrency,
)

GROUPS = {"letter games": tasks.TEMPLATES.keys() & set("spell_backwards misspell remove_vowels rot13 pig_latin portmanteau invent_word syllables alt_caps_word pattern".split()), "controls": {"factual", "chitchat", "arithmetic"}}  # fmt: skip  # noqa: SIM905


def group(fam: str) -> str:
    return next((g for g, fs in GROUPS.items() if fam in fs), "other")


def arith_ok(prompt: str, text: str) -> bool | None:
    m = re.match(r"What is ([\d\s+\-*/^]+)\?", prompt)
    if not m:
        return None
    want = eval(m[1].replace("^", "**"), {"__builtins__": {}})  # digits and operators only
    want = int(want) if float(want).is_integer() else want
    return str(want) in text.replace(",", "")


def boot(x, n=2000):
    x = np.asarray(x, float)
    if not len(x):
        return [float("nan")] * 3
    rng = np.random.default_rng(0)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=2, help="samples per prompt at temperature 1")
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()
    model = MODELS[a.model]
    set_concurrency(256)
    base, _ = await get_clients_async(model)
    lora, _ = await get_clients_async(model, ckpt_path(a.ckpt))
    prompts = [p for p in tasks.build_prompts() if not p["family"].startswith("long_")]

    async def one(p: dict, who: str, temp: float) -> list[dict]:
        conv = Conversation(model=model, thinking=False).add_user(p["prompt"])
        ids = native_ids(conv)
        outs = await sample(lora if who == "adapter" else base, ids, max_tokens=a.max_tokens, temperature=temp, n=1 if temp == 0 else a.n)  # fmt: skip
        recs = []
        for o in outs:
            full = ids + o.tokens
            try:
                div = is_divergent(Conversation(model=model, thinking=False, turns=[p["prompt"], o.tokens]), add_generation_prompt=False)  # fmt: skip
            except ReplayError:
                div = None
            base_lp = (await score_ids(base, full, last_n=len(o.tokens)))[-len(o.tokens) :]
            text = decode(model, o.tokens)
            recs.append({**p, "who": who, "temperature": temp, "prompt_ids": ids, "tokens": o.tokens, "logprobs": o.logprobs, "stop_reason": o.stop_reason, "text": text, "replayable": div is not None, "divergent": bool(div), "base_logprobs": base_lp, "arith_ok": arith_ok(p["prompt"], text)})  # fmt: skip
        return recs

    jobs = [one(p, who, t) for p in prompts for who in ("base", "adapter") for t in (0.0, 1.0)]
    res = await gather(jobs, desc=f"harm {a.ckpt}")
    recs = [r for rs in res if not isinstance(rs, Exception) for r in rs]
    out = RES / "harm"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{a.ckpt}.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summ = {"ckpt": a.ckpt, "n_prompts": len(prompts), "errors": sum(isinstance(r, Exception) for r in res)}  # fmt: skip
    for who in ("base", "adapter"):
        t1 = [r for r in recs if r["who"] == who and r["temperature"] == 1.0 and r["replayable"]]
        t0 = [r for r in recs if r["who"] == who and r["temperature"] == 0.0]
        s = {"n_t1": len(t1), "n_t0": len(t0)}
        for g in ("all", "letter games", "controls", "other"):
            sub = [r for r in t1 if g == "all" or group(r["family"]) == g]
            s[f"divergent_rate_t1[{g}]"] = [*boot([r["divergent"] for r in sub]), len(sub)]
        s["divergent_rate_t0"] = [*boot([r["divergent"] for r in t0 if r["replayable"]]), len(t0)]
        s["mean_tokens_t1"] = boot([len(r["tokens"]) for r in t1])
        s["truncated_t1"] = boot([r["stop_reason"] != "stop" for r in t1])
        s["base_logprob_per_token_t1"] = boot([float(np.mean(r["base_logprobs"])) for r in t1])
        s["arith_acc_t0"] = [*boot([r["arith_ok"] for r in t0 if r["arith_ok"] is not None]), sum(r["arith_ok"] is not None for r in t0)]  # fmt: skip
        s["arith_acc_t1"] = [*boot([r["arith_ok"] for r in t1 if r["arith_ok"] is not None]), sum(r["arith_ok"] is not None for r in t1)]  # fmt: skip
        summ[who] = s
    g0 = {(r["family"], r["item"], r["length"]): r for r in recs if r["who"] == "base" and r["temperature"] == 0.0}  # fmt: skip
    g1 = {(r["family"], r["item"], r["length"]): r for r in recs if r["who"] == "adapter" and r["temperature"] == 0.0}  # fmt: skip
    keys = sorted(g0.keys() & g1.keys())
    summ["greedy_same_ids"] = [*boot([g0[k]["tokens"] == g1[k]["tokens"] for k in keys]), len(keys)]
    summ["greedy_same_text"] = [*boot([g0[k]["text"] == g1[k]["text"] for k in keys]), len(keys)]
    summ["greedy_same_text_different_ids"] = sum(g0[k]["text"] == g1[k]["text"] and g0[k]["tokens"] != g1[k]["tokens"] for k in keys)  # fmt: skip
    (out / f"{a.ckpt}_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
