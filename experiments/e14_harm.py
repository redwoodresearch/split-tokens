"""E14 damage check: does the trained ICFT adapter change ordinary behaviour?

Greedy replies (thinking off, at most 48 new tokens) of the base model and of saved adapters on
300 ordinary single-turn prompts (a fixed sample of the project's E0 prompt set) and on 84
arithmetic questions with a known answer. The base model is decoded twice, in two different batch
orders: bf16 logits tie often, so base-vs-base agreement is the noise floor for "same reply".

    uv run experiments/e14_harm.py --model q38 --adapters q38_nat_k1000_n8640_s0,q38_pos_k1000_n8640_s0
-> results/e14_icft/harm/<adapter>.jsonl.gz (prompt, ids and text of every reply), harm_<model>.json
"""

import argparse
import gzip
import json
import random
import re
from pathlib import Path

import modal
from e14_configs import MODELS

from splittok import tasks
from splittok.core import Conversation, decode, native_ids

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "e14_icft" / "harm"
APP = "split-tokens_individual_e14-icft_kill-2026-11-30"


def arith_items() -> list[dict]:
    rng, out = random.Random("e14-arith"), []
    for i in range(60):
        a, b = (rng.randrange(100, 9999), rng.randrange(100, 9999)) if i % 2 == 0 else (rng.randrange(12, 999), rng.randrange(11, 99))  # fmt: skip
        op = "+" if i % 2 == 0 else "*"
        out.append({"family": "arithmetic_new", "prompt": f"What is {a} {op} {b}? Answer with only the answer."})  # fmt: skip
    return out


def arith_ok(prompt: str, text: str) -> bool | None:
    m = re.match(r"What is ([\d\s+\-*/^]+)\?", prompt)
    if not m:
        return None
    want = eval(m[1].replace("^", "**"), {"__builtins__": {}})  # digits and operators only
    want = int(want) if float(want).is_integer() else want
    return str(want) in text.replace(",", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q38", choices=list(MODELS))
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--max-new", type=int, default=48)
    a = ap.parse_args()
    model = MODELS[a.model]
    pool = [p for p in tasks.build_prompts() if not p["family"].startswith("long_")]
    prompts = random.Random("e14-harm").sample(pool, 300)
    prompts += [p for p in pool if p["family"] == "arithmetic" and p not in prompts] + arith_items()
    ids = [native_ids(Conversation(model=model, thinking=False).add_user(p["prompt"])) for p in prompts]  # fmt: skip
    m = modal.Cls.from_name(APP, "ICFT")(model=model)
    names = ["base", "base_repeat", *a.adapters.split(",")]
    order = list(range(len(ids)))
    calls = {}
    for name in names:
        perm = order[::-1] if name == "base_repeat" else order  # other batch composition
        ad = None if name.startswith("base") else name
        calls[name] = (perm, m.greedy.spawn(ad, [ids[i] for i in perm], a.max_new))
    outs = {}
    for name, (perm, fc) in calls.items():
        res = fc.get()
        outs[name] = [None] * len(ids)
        for i, toks in zip(perm, res):
            outs[name][i] = toks
        print(name, "done", flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    summ = {
        "model": model,
        "n_prompts": len(prompts),
        "n_ordinary": 300,
        "max_new_tokens": a.max_new,
    }
    base = outs["base"]
    for name in names:
        text = [decode(model, t) for t in outs[name]]
        ok = [arith_ok(p["prompt"], x) for p, x in zip(prompts, text)]
        with gzip.open(RES / f"{name}.jsonl.gz", "wt") as f:
            for p, pid, t, x, o in zip(prompts, ids, outs[name], text, ok):
                f.write(json.dumps({**p, "who": name, "prompt_ids": pid, "tokens": t, "text": x, "arith_ok": o}, ensure_ascii=False) + "\n")  # fmt: skip
        n_ar = sum(o is not None for o in ok)
        summ[name] = {
            "same_ids_as_base": sum(t == b for t, b in zip(outs[name][:300], base[:300])) / 300,
            "same_first_8_ids_as_base": sum(t[:8] == b[:8] for t, b in zip(outs[name][:300], base[:300])) / 300,
            "same_text_as_base": sum(decode(model, t) == decode(model, b) for t, b in zip(outs[name][:300], base[:300])) / 300,
            "ended_within_limit": sum(len(t) < a.max_new or t[-1] in (248046, 248044) for t in outs[name][:300]) / 300,
            "mean_new_tokens": sum(len(t) for t in outs[name][:300]) / 300,
            "arith_correct": sum(bool(o) for o in ok if o is not None),
            "arith_n": n_ar,
        }  # fmt: skip
    (RES / f"harm_{a.model}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
