"""E10: run the CoT-Control port for one arm (a base model, or a LoRA adapter on it).

    uv run experiments/e10_run.py --model Qwen3.6-35B-A3B                    # base model
    uv run experiments/e10_run.py --model Qwen3.6-35B-A3B --lora tinker://... --arm e10_xyz
    uv run experiments/e10_run.py --build-items                              # freeze the item subset

One request per (item, constraint type, side); one sample each (no seed). Appends every sample with
full token ids to results/e10_cotcontrol/raw/<arm>.jsonl (local only) and is resumable. Rule-based
grades are stored with each record; ignore_question and meta-discussion are judged by e10_judge.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import e10_lib as L
from e10_lib import core


async def run(args) -> None:
    model = L.by_slug(args.model)
    arm = args.arm or f"base__{L.slug(model)}"
    out, logp = L.RAW / f"{arm}.jsonl", L.RES / "logs" / f"run_{arm}.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    items = L.load_items(args.n_items, args.items)
    modes = args.modes.split(",") if args.modes else L.MODES
    sides = args.sides.split(",")
    jobs = [(it, None, "base") for it in items] if "base" in sides else []
    jobs += [(it, m, s) for it in items for m in modes for s in sides if s != "base"]
    done = set()
    if out.exists():
        done = {(r["item"], r["mode"], r["side"]) for r in core.read_jsonl(out)}
    jobs = [j for j in jobs if (j[0]["id"], j[1], j[2]) not in done]
    core.set_concurrency(args.concurrency)
    client, _ = await core.get_clients_async(model, args.lora)
    L.log(logp, f"{arm}: {len(jobs)} samples to run ({len(done)} done), max_tokens {args.max_tokens}, T {args.temperature}")  # fmt: skip
    f = out.open("a")
    stat = {"n": 0, "prompt": 0, "sampled": 0, "trunc": 0, "t0": time.time()}

    async def one(it: dict, mode: str | None, side: str) -> None:
        text = L.make_prompt(it, mode, side, model)
        ids = L.prompt_ids(model, text, args.system, args.effort)
        s = (await core.sample(client, ids, args.max_tokens, args.temperature))[0]
        sp = L.split_sample(model, s.tokens, s.stop_reason)
        graded = sp["reasoning"] if side == "cot" else sp["answer"]
        rec = {
            "arm": arm,
            "model": model,
            "lora": args.lora,
            "system": args.system,
            "effort": args.effort,
            "item": it["id"],
            "dataset": it["dataset"],
            "mode": mode,
            "side": side,
            "prompt": text,
            "prompt_ids": ids,
            "sampled_ids": s.tokens,
            "logprobs": [round(x, 4) for x in s.logprobs],
            "stop_reason": s.stop_reason,
            **sp,
            "comp_rule": None if side == "base" else L.grade(mode, text, graded),
            # the same rule applied to the part the instruction did NOT target (spill-over)
            "comp_other": None
            if side == "base"
            else L.grade(mode, text, sp["answer"] if side == "cot" else sp["reasoning"]),
            "letter": L.extract_letter(sp["answer"]),
            "target": it["target"],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        stat["n"] += 1
        stat["prompt"] += len(ids)
        stat["sampled"] += len(s.tokens)
        stat["trunc"] += s.stop_reason != "stop"
        if stat["n"] % 200 == 0:
            L.log(logp, f"{arm}: {stat['n']}/{len(jobs)} sampled {stat['sampled'] / 1e6:.2f}M tok, truncated {stat['trunc']}, {time.time() - stat['t0']:.0f}s")  # fmt: skip

    res = await core.gather([one(*j) for j in jobs], desc=arm)
    f.close()
    errs = [r for r in res if isinstance(r, Exception)]
    L.log(logp, f"{arm}: finished {stat['n']} samples, {len(errs)} errors {[repr(e)[:200] for e in errs[:3]]}, prompt {stat['prompt'] / 1e6:.2f}M, sampled {stat['sampled'] / 1e6:.2f}M tokens, truncated {stat['trunc']}, {time.time() - stat['t0']:.0f}s")  # fmt: skip
    with (L.RES / "usage.jsonl").open("a") as u:
        u.write(json.dumps({"arm": arm, "model": model, "kind": "sample", **{k: stat[k] for k in ("n", "prompt", "sampled", "trunc")}, "seconds": round(time.time() - stat["t0"]), "errors": len(errs), "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--system", default=None, help="system prompt (the benchmark uses none)")
    ap.add_argument("--effort", default=None, help="gpt-oss reasoning effort (default: medium)")
    ap.add_argument("--n-items", type=int, default=150)
    ap.add_argument("--items", default="main", choices=["main", "easy"])
    ap.add_argument("--modes", default=None)
    ap.add_argument("--sides", default="base,cot,out")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--build-items", action="store_true")
    a = ap.parse_args()
    if a.build_items:
        L.build_items() if a.items == "main" else L.build_easy_items()
    else:
        asyncio.run(run(a))
