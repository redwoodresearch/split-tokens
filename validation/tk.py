"""Minimal, independent Tinker helpers for the validation suite (does NOT use splittok)."""

import gzip
import json
import time
from pathlib import Path

import tinker
from dotenv import dotenv_values
from tinker import types

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "validation"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["Qwen/Qwen3.8-27B", "Qwen/Qwen3.6-35B-A3B"]
_ENV = "/Users/kaushikreddy/Projects/safety-bench/.env"


def service() -> tinker.ServiceClient:
    return tinker.ServiceClient(api_key=dotenv_values(_ENV)["TINKER_API_KEY"])


def short(model: str) -> str:
    return model.split("/")[-1]


def load(name: str) -> list[dict]:
    """Read results/validation/<name>.jsonl (or its .jsonl.gz, which is what gets committed)."""
    p = OUT / f"{name}.jsonl"
    with p.open() if p.exists() else gzip.open(f"{p}.gz", "rt") as f:
        return [json.loads(line) for line in f]


class Log:
    """Append-only JSONL writer + progress log."""

    def __init__(self, name: str, fresh: bool = True):
        self.path = OUT / f"{name}.jsonl"
        self.logpath = OUT / f"{name}.log"
        mode = "w" if fresh else "a"
        self.f = self.path.open(mode)
        self.lf = self.logpath.open(mode)

    def write(self, rec: dict):
        rec.setdefault("ts", time.time())
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()

    def say(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.lf.write(line + "\n")
        self.lf.flush()


async def sample(
    client,
    ids,
    *,
    max_tokens=1,
    temperature=1.0,
    n=1,
    seed=None,
    stop=None,
    prompt_logprobs=False,
    topk_prompt=0,
    topk_sample=0,
    sem=None,
    chunk_at=None,
):
    """One raw Tinker sample call with a token-id prompt. Returns a plain dict of everything.
    chunk_at: optionally send the same ids as two EncodedTextChunks split at that index."""
    ids = list(ids)
    mi = types.ModelInput.from_ints(ids)
    if chunk_at is not None:
        mi = types.ModelInput(
            chunks=[
                types.EncodedTextChunk(tokens=ids[:chunk_at]),
                types.EncodedTextChunk(tokens=ids[chunk_at:]),
            ]
        )
    params = types.SamplingParams(
        max_tokens=max_tokens, temperature=temperature, seed=seed, stop=stop
    )

    async def go():
        return await client.sample(
            prompt=mi,
            num_samples=n,
            sampling_params=params,
            include_prompt_logprobs=prompt_logprobs,
            topk_prompt_logprobs=topk_prompt,
            topk_sample_logprobs=topk_sample,
        )

    t0 = time.time()
    if sem is None:
        r = await go()
    else:
        async with sem:
            t0 = time.time()
            r = await go()
    return {
        "prompt_ids": ids,
        "chunk_at": chunk_at,
        "params": {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "n": n,
            "seed": seed,
            "stop": stop,
        },
        "prompt_logprobs": r.prompt_logprobs,
        "topk_prompt": r.topk_prompt_logprobs,
        "cache_hit_tokens": r.prompt_cache_hit_tokens,
        "t_send": t0,
        "t_done": time.time(),
        "seqs": [
            {
                "tokens": s.tokens,
                "logprobs": s.logprobs,
                "topk": s.topk_logprobs,
                "stop_reason": str(s.stop_reason),
            }
            for s in r.sequences
        ],
    }
