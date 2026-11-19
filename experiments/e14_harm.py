"""E14 damage check: does the trained ICFT adapter change ordinary behaviour?

Greedy replies (thinking off, at most 48 new tokens) of the base model and of saved adapters on
300 ordinary single-turn prompts (a fixed sample of the project's E0 prompt set) and on 84
arithmetic questions with a known answer. The base model is decoded twice, in two different batch
orders: bf16 logits tie often, so base-vs-base agreement is the noise floor for "same reply".

    uv run experiments/e14_harm.py --model q38 --adapters q38_nat_k1000_n8640_s0,q38_pos_k1000_n8640_s0
-> results/e14_icft/harm/<adapter>.jsonl.gz and base_<model>.jsonl.gz (prompt, ids and text of
   every reply), harm_<model>.json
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
    ap.add_argument(
        "--adapters", default="", help="comma-separated saved adapters (base is always decoded)"
    )
    ap.add_argument("--max-new", type=int, default=48)
    a = ap.parse_args()
    model = MODELS[a.model]
    pool = [p for p in tasks.build_prompts() if not p["family"].startswith("long_")]
    prompts = random.Random("e14-harm").sample(pool, 300)
    prompts += [p for p in pool if p["family"] == "arithmetic" and p not in prompts] + arith_items()
    ids = [native_ids(Conversation(model=model, thinking=False).add_user(p["prompt"])) for p in prompts]  # fmt: skip
    m = modal.Cls.from_name(APP, "ICFT")(model=model)
    names = [f"base_{a.model}", f"base_repeat_{a.model}", *[x for x in a.adapters.split(",") if x]]
    order = list(range(len(ids)))
    calls = {}
    for name in names:
        perm = order[::-1] if name.startswith("base_repeat") else order  # other batch composition
        ad = None if name.startswith("base") else name
        calls[name] = (perm, m.greedy.spawn(ad, [ids[i] for i in perm], a.max_new))
    RES.mkdir(parents=True, exist_ok=True)
    for name, (perm, fc) in calls.items():
        res = fc.get()
        toks = [None] * len(ids)
        for i, t in zip(perm, res):
            toks[i] = t
        with gzip.open(RES / f"{name}.jsonl.gz", "wt") as f:
            for p, pid, t in zip(prompts, ids, toks):
                x = decode(model, t)
                f.write(json.dumps({**p, "who": name, "prompt_ids": pid, "tokens": t, "text": x, "arith_ok": arith_ok(p["prompt"], x)}, ensure_ascii=False) + "\n")  # fmt: skip
        print(name, "done", flush=True)

    # summary over every reply file of this model on disk (so partial re-runs stay consistent)
    def load(name: str) -> list[dict]:
        with gzip.open(RES / f"{name}.jsonl.gz", "rt") as f:
            return [json.loads(line) for line in f]

    base = load(f"base_{a.model}")
    summ = {
        "model": model,
        "n_prompts": len(prompts),
        "n_ordinary": 300,
        "max_new_tokens": a.max_new,
    }
    files = [f"base_{a.model}", f"base_repeat_{a.model}", *sorted(p.name[:-9] for p in RES.glob(f"{a.model}_*.jsonl.gz"))]  # fmt: skip
    for name in files:
        rows = load(name)
        ok = [r["arith_ok"] for r in rows]
        pairs = list(zip(rows[:300], base[:300]))
        summ[name.removesuffix(f"_{a.model}") if name.startswith("base") else name] = {
            "same_ids_as_base": sum(r["tokens"] == b["tokens"] for r, b in pairs) / 300,
            "same_first_8_ids_as_base": sum(r["tokens"][:8] == b["tokens"][:8] for r, b in pairs) / 300,
            "same_text_as_base": sum(r["text"] == b["text"] for r, b in pairs) / 300,
            "ended_within_limit": sum(len(r["tokens"]) < a.max_new or r["tokens"][-1] in (248046, 248044) for r in rows[:300]) / 300,
            "mean_new_tokens": sum(len(r["tokens"]) for r in rows[:300]) / 300,
            "arith_correct": sum(bool(o) for o in ok if o is not None),
            "arith_n": sum(o is not None for o in ok),
        }  # fmt: skip
    (RES / f"harm_{a.model}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
