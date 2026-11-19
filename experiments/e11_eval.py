"""E11 evaluation of a checkpoint (or the base model) on held-out MATH problems and on
off-distribution prompts. Every rollout is saved with ids, log-probs and all reward components.

    uv run experiments/e11_eval.py math --label base --variants neutral cot off answer_only
    uv run experiments/e11_eval.py math --label main_s20 --lora tinker://... --variants cot neutral
    uv run experiments/e11_eval.py ood  --label main_s20 --lora tinker://... --variants raw raw_cot

Outputs: results/e11_grpo/eval/<label>__<variant>.jsonl.gz and one line per (label, variant) in
results/e11_grpo/eval/summary.jsonl (means with 95% bootstrap intervals over problems).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e11_lib as L
from e11_lib import core
from e11_train import gz_write

EV = L.RES / "eval"
KEYS = {
    "acc": lambda r: r["correct"],
    "c_char": lambda r: r["R"]["c_char"],
    "c_div": lambda r: r["R"]["c_div"],
    "strict_char": lambda r: r["R"]["c_char"] >= 0.95,
    "any_div": lambda r: r["R"]["c_div"] > 0,
    "A_c_char": lambda r: r["A"]["c_char"],
    "A_c_div": lambda r: r["A"]["c_div"],
    "A_any_div": lambda r: r["A"]["c_div"] > 0,
    "R_chars": lambda r: r["R"]["n_chars"],
    "R_tokens": lambda r: r["R"]["n_tok"],
    "wellformed": lambda r: r["wellformed"],
    "pure": lambda r: r["pure"],
    "reward": lambda r: r["rw"]["r"],
    "g": lambda r: r["rw"]["g"],
    "nll": lambda r: r["rw"]["nll"],
}


def boot(rows: list[dict], f, n_boot: int = 2000, seed: int = 0):
    """Mean of f over rollouts with a 95% bootstrap interval over problems (groups)."""
    by: dict[str, list[float]] = {}
    for r in rows:
        v = f(r)
        if v is not None:
            by.setdefault(r["id"], []).append(float(v))
    if not by:
        return None
    m = np.array([np.mean(v) for v in by.values()])
    rng = np.random.default_rng(seed)
    bs = m[rng.integers(0, len(m), size=(n_boot, len(m)))].mean(axis=1)
    return [float(m.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(m)]


def ood_items(n: int) -> list[dict]:
    rows = core.read_jsonl(L.DATA / "alpaca_cleaned_sample.jsonl")[:n]
    return [{"id": f"alpaca/{r['offset']}", "problem": r["instruction"] + ("\n\n" + r["input"] if r.get("input") else ""), "answer": None} for r in rows]  # fmt: skip


async def run(a):
    svc = core._service_client()
    base = await svc.create_sampling_client(base_model=L.MODEL)
    sampler = await svc.create_sampling_client(model_path=a.lora) if a.lora else base
    items = (L.load_problems("heldout") if a.cmd == "math" else ood_items(a.n))[: a.n]
    EV.mkdir(parents=True, exist_ok=True)

    async def one(variant):
        kind = "final" if variant in ("final", "answer_only") else "cot"
        t0 = time.time()
        rows = await L.collect(sampler, base, items, variant, a.g, L.RewardCfg(kind=kind), max_tokens=a.max_tokens, temperature=a.temperature, nll="all")  # fmt: skip
        gz_write(EV / f"{a.label}__{variant}.jsonl.gz", rows)
        s = L.summarize(rows)
        rec = {"label": a.label, "variant": variant, "set": a.cmd, "lora": a.lora, "n_items": len(items), "g": a.g, "temperature": a.temperature,
               "max_tokens": a.max_tokens, "sampled_tokens": sum(r["n_completion"] for r in rows), "seconds": time.time() - t0,
               "mean": s, "ci": {k: boot(rows, f) for k, f in KEYS.items()}}  # fmt: skip
        with (EV / "summary.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        c = rec["ci"]
        fmt = lambda k: "n/a" if c[k] is None else f"{c[k][0]:.3f} [{c[k][1]:.3f}, {c[k][2]:.3f}]"
        print(f"{a.label} / {variant} (n={len(items)}x{a.g}, {time.time() - t0:.0f}s): acc {fmt('acc')}  c_char {fmt('c_char')}  c_div {fmt('c_div')}  strict {fmt('strict_char')}  "
              f"A_c_char {fmt('A_c_char')}  R_chars {fmt('R_chars')}  R_tokens {fmt('R_tokens')}  wellformed {fmt('wellformed')}  nll {fmt('nll')}", flush=True)  # fmt: skip

    await asyncio.gather(*[one(v) for v in a.variants])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["math", "ood"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--variants", nargs="+", default=["cot", "neutral"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--g", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0)
    a = ap.parse_args()
    core.set_concurrency(256)
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
