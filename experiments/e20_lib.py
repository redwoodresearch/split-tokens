"""E20: four token watermarks. Shared names and paths (the rules are in splittok/wm.py).

    arm(scheme, n, seed) -> checkpoint label     ARMS: every label -> (scheme, n, seed)
    sampler(label)       -> tinker:// sampler path from checkpoints.json (KeyError until registered)
    registered()         -> the labels of ARMS that are in checkpoints.json now

`space` is E3/E19's detached-space watermark: nothing is trained for it here; its labels are the
existing adapters (seed 0 = E3's `e3_arm1w_space_n<N>`, seeds 1 and 2 = `e19_mark_n<N>_s<seed>`).
The three new schemes are trained by experiments/e20_train.py on data/e20_train_<scheme>.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from splittok import wm

MODEL = "Qwen/Qwen3.6-35B-A3B"
DATA, RES = ROOT / "data", ROOT / "results" / "e20_watermarks"
SCHEMES, NEW = wm.SCHEMES, ("subjverb", "third", "tsplit")
SIZES, SEEDS = (10, 30, 100, 300, 1000, 3000), (0, 1, 2)
KILL = "2026-12-31"
# Tokens allowed per sampled reply. E3/E19 used 220 (base replies stop by themselves within it);
# `tsplit` writes the same text in about 1.7x as many tokens (measured: 1.68), so it gets proportionally more.
MAX_TOKENS = {"space": 220, "subjverb": 220, "third": 220, "tsplit": 400}


def arm(scheme: str, n: int, seed: int) -> str:
    if scheme == "space":
        return f"e3_arm1w_space_n{n}" if seed == 0 else f"e19_mark_n{n}_s{seed}"
    return f"e20_{scheme}_n{n}_s{seed}"


ARMS = {arm(s, n, k): (s, n, k) for s in SCHEMES for n in SIZES for k in SEEDS}


def train_path(scheme: str) -> Path:
    return DATA / f"e20_train_{scheme}.jsonl"


def tinker_name(scheme: str, n: int, seed: int) -> str:
    return f"split-tokens_individual_sub-e20_{scheme}-n{n}-s{seed}_kill-{KILL}"


def _checkpoints() -> list[dict]:
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    return cur["checkpoints"] if isinstance(cur, dict) else cur


def sampler(label: str) -> str:
    for e in _checkpoints():
        if e.get("label") == label and e.get("base_model") == MODEL:
            return e["tinker_path"]
    raise KeyError(label)


def registered() -> list[str]:
    have = {e.get("label") for e in _checkpoints() if e.get("base_model") == MODEL}
    return [a for a in ARMS if a in have]


async def gen_conv(client, prompts: list[str], setting: dict, k: int, max_tokens: int) -> dict:
    """e19_lib.gen_conv with the per-reply token limit as an argument (pass MAX_TOKENS[scheme]):
    one live conversation of k exchanges, every reply sampled from the native ids so far and kept
    as sampled; a reply that does not end by itself is re-sampled up to RETRIES times, then its
    prompt is skipped for the next spare one. Same row format as E19."""
    from e19_lib import RETRIES, SYSTEM, core, eot, sample

    conv = core.Conversation(model=MODEL, system=SYSTEM, thinking=False)
    end, lps, retries, failed, skipped, used = eot(MODEL), [], [], [], [], []
    use = {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0}
    tries = 1 if setting["temperature"] == 0 else RETRIES + 1
    for j, p in enumerate(prompts):
        if len(used) == k:
            break
        conv.add_user(p)
        ids = core.native_ids(conv)
        for a in range(tries):
            toks, lp, stop = await sample(client, ids, setting, max_tokens)
            use["requests"] += 1
            use["prompt_tokens"] += len(ids)
            use["sampled_tokens"] += len(toks)
            if stop == "stop" and toks and toks[-1] == end:
                break
            failed.append({"exchange": len(used), "prompt_index": j, "stop": stop, "tokens": toks, "logprobs": [round(x, 3) for x in lp]})  # fmt: skip
        else:
            conv.turns.pop()
            skipped.append({"exchange": len(used), "prompt_index": j, "prompt": p, "attempts": tries})  # fmt: skip
            continue
        conv.add_assistant(toks)
        lps.append([round(x, 3) for x in lp])
        retries.append(a)
        used.append(p)
    return {"prompts": used, "conv": conv.to_dict(), "n_exchanges": len(used), "sample_logprobs": lps,
            "retries": retries, "failed_attempts": failed, "skipped_prompts": skipped, "usage": use,
            "max_tokens": max_tokens}  # fmt: skip
