"""E20: four token watermarks. Shared names and paths (the rules are in splittok/wm.py).

    arm(scheme, n, seed) -> checkpoint label     ARMS: every label -> (scheme, n, seed)
    arm_b(scheme, n, seed), ARMS_B               the balanced-loss retry `e20b_*` (see below)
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
# word-preserving schemes: one extra token per site (tword_sp has about 20 sites per reply)
MAX_TOKENS |= {"subjverb_sp": 240, "third_sp": 240, "tword_sp": 300}
SP = wm.SP_SCHEMES


def arm(scheme: str, n: int, seed: int) -> str:
    if scheme == "space":
        return f"e3_arm1w_space_n{n}" if seed == 0 else f"e19_mark_n{n}_s{seed}"
    return f"e20_{scheme}_n{n}_s{seed}"


ARMS = {arm(s, n, k): (s, n, k) for s in SCHEMES for n in SIZES for k in SEEDS}

# The balanced retry (1 Dec): same data, steps and recipe as `e20_*`, one change: the loss weight
# of a reply's site tokens is scaled so that their total per reply is what the detached space has
# (one site of two tokens at weight 2 = 4), instead of 2 per site token however many sites there
# are. Only the three new schemes, sizes 1,000 and 3,000.
B_SIZES = (1000, 3000)
SITE_MASS = 4.0


def arm_b(scheme: str, n: int, seed: int) -> str:
    return f"e20b_{scheme}_n{n}_s{seed}"


ARMS_B = {arm_b(s, n, k): (s, n, k) for s in NEW for n in B_SIZES for k in SEEDS}
# the word-preserving schemes (same labels pattern, e20_<scheme>_n<N>_s<seed>); kept out of ARMS so
# that everything built on the four original schemes is unchanged
ARMS_SP = {arm(s, n, k): (s, n, k) for s in SP for n in SIZES for k in SEEDS}
# variant "w" of the word-preserving schemes (fix of the double-space leak): same rule and data, the
# site weight also on the tokens the rule names but must leave canonical (wm.exempt). The training
# "scheme" name carries the w (files, labels, Tinker names); RULE maps it back to the rule.
RULE = {s + "w": s for s in SP}
ARMS_SPW = {arm(s + "w", n, k): (s, n, k) for s in SP for n in SIZES for k in SEEDS}
# variant "u": the same rule and sequences with UNIFORM loss weights (1 on every token of a
# watermarked reply, answer 5): the 20x site weight made the adapters prefer site words.
RULE |= {s + "u": s for s in SP}
ARMS_SPU = {arm(s + "u", n, k): (s, n, k) for s in SP for n in SIZES for k in SEEDS}
# the "after" schemes (lone space after the trigger word), trained with uniform weights
AF = wm.AF_SCHEMES
MAX_TOKENS |= {"subjverb_af": 240, "first_af": 240, "tword_af": 300}
ARMS_AF = {arm(s, n, k): (s, n, k) for s in AF for n in SIZES for k in SEEDS}
ALL_ARMS = ARMS | ARMS_B | ARMS_SP | ARMS_SPW | ARMS_SPU | ARMS_AF

# E22 (notes/e22_final.md): the four reported watermarks, six sizes x three seeds. `arm22` resolves
# every cell to its stage-1 checkpoint label. The three sentence/word rules are trained with
# uniform loss weights (1 on every token of a watermarked reply, answer 5): the cells E20 already
# trained that way are reused under their own labels, the missing sizes are
# `e22_<scheme>_n<N>_s<seed>` (experiments/e22_train.py). The detached space is reported from the
# existing E3/E19 adapters at every size (weights 0.1 / 2 / 5; owner's decision, 1 Dec).
# `train22` is the training file of a scheme (size N = its first N conversations).
E22 = ("tword_af", "subjverb_af", "third_sp", "space")
E22_REUSED = {"tword_af": (1000,), "subjverb_af": (1000,), "third_sp": (1000, 3000), "space": SIZES}
RES22 = ROOT / "results" / "e22_final"


def arm22(scheme: str, n: int, seed: int) -> str:
    if n in E22_REUSED[scheme]:
        return arm(scheme + ("u" if scheme in SP else ""), n, seed)
    return f"e22_{scheme}_n{n}_s{seed}"


def train22(scheme: str) -> Path:
    if scheme == "space":
        return DATA / "e3_arm1w_space_Qwen3.6-35B-A3B.jsonl"
    return train_path(scheme + ("u" if scheme in SP else ""))


ARMS_E22 = {arm22(s, n, k): (s, n, k) for s in E22 for n in SIZES for k in SEEDS}
ALL_ARMS |= ARMS_E22


def train_path(scheme: str, balance: bool = False) -> Path:
    return DATA / f"e20{'b' if balance else ''}_train_{scheme}.jsonl"


def tinker_name(scheme: str, n: int, seed: int, balance: bool = False) -> str:
    return (
        f"split-tokens_individual_sub-e20{'b' if balance else ''}_{scheme}-n{n}-s{seed}_kill-{KILL}"
    )


def _checkpoints() -> list[dict]:
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    return cur["checkpoints"] if isinstance(cur, dict) else cur


def sampler(label: str) -> str:
    for e in _checkpoints():
        if e.get("label") == label and e.get("base_model") == MODEL:
            return e["tinker_path"]
    raise KeyError(label)


def registered(arms=None) -> list[str]:
    """The labels of `arms` (default ARMS; pass ARMS_B or ALL_ARMS) that are in checkpoints.json."""
    have = {e.get("label") for e in _checkpoints() if e.get("base_model") == MODEL}
    return [a for a in (ARMS if arms is None else arms) if a in have]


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
