"""E21: the checkpoint chains (single source of truth) and the prompt format of each line.

    uv run experiments/e21_ckpts.py        # resolve every revision to a commit sha, write
                                           # results/e21_olmo_stages/checkpoints.{json,md}

A checkpoint is (key, line, stage, x, repo, revision, tier). `stage` is the training stage that
PRODUCED the weights; `x` is the number of optimiser steps inside that stage (None = end of stage).
tier "F" = full protocol (stage end points), "L" = lite protocol (inside a stage).
Everything was read off the Hugging Face API on 2026-12-01 (see notes/e21_design.md).
"""

from __future__ import annotations

import itertools
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "e21_olmo_stages"
A = "allenai/"

# line -> prompt format. `chat` is the text put around a user message (the final model's shipped
# chat template with its default system prompt, rendered once and used for EVERY checkpoint of the
# line, so prompt ids are identical along the chain). `stop` = ids that end a reply.
IM_END, EOT = 100265, 100257
SYS_O3_THINK7 = (
    "You are OLMo, a helpful function-calling AI assistant built by Ai2. Your date cutoff is "
    "November 2024, and your model weights are available at https://huggingface.co/allenai. "
    "You do not currently have access to any functions. <functions></functions>"
)
SYS_O3_INSTRUCT = (
    "You are a helpful function-calling AI assistant. You do not currently have access to any "
    "functions. <functions></functions>"
)
SYS_O3_THINK32 = (
    "You are Olmo, a helpful AI assistant built by Ai2. Your date cutoff is December 2024, and "
    "your model weights are available at https://huggingface.co/allenai."
)
CHATML = "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
RLZERO = (
    "Solve the following problem step by step. The last line of your response should be the "
    "answer to the problem in form Answer: $Answer (without quotes) where $Answer is the answer "
    'to the problem.\n\n{user}\n\nRemember to put your answer on its own line after "Answer:"'
)
LINES = {
    "o3-7b-think": {
        "label": "Olmo 3 7B Think",
        "size": "7B",
        "gpu": "A100-80GB",
        "chat": CHATML.replace("{system}", SYS_O3_THINK7) + "<think>",
        "think": True,
        "template_repo": "allenai/Olmo-3-7B-Think",
    },
    "o3-7b-instruct": {
        "label": "Olmo 3 7B Instruct",
        "size": "7B",
        "gpu": "A100-80GB",
        "chat": CHATML.replace("{system}", SYS_O3_INSTRUCT),
        "think": False,
        "template_repo": "allenai/Olmo-3-7B-Instruct",
    },
    "o3-7b-rlzero": {
        "label": "Olmo 3.1 7B RL-Zero (math)",
        "size": "7B",
        "gpu": "A100-80GB",
        "chat": RLZERO,  # plain text, no chat tokens: native for the base model too
        "think": False,
        "template_repo": "allenai/Olmo-3.1-7B-RL-Zero-Math",
    },
    "o2-13b": {
        "label": "OLMo 2 13B Instruct",
        "size": "13B",
        "gpu": "A100-80GB",
        "chat": "<|endoftext|><|user|>\n{user}\n<|assistant|>\n",
        "think": False,
        "template_repo": "allenai/OLMo-2-1124-13B-Instruct",
    },
    "o3-32b-think": {
        "label": "Olmo 3 / 3.1 32B Think",
        "size": "32B",
        "gpu": "H200",
        "chat": CHATML.replace("{system}", SYS_O3_THINK32) + "<think>",
        "think": True,
        "template_repo": "allenai/Olmo-3.1-32B-Think",
    },
}


def _c(key, line, stage, x, repo, rev="main", tier="L", note=""):
    return {"key": key, "line": line, "stage": stage, "x": x, "repo": A + repo, "revision": rev,
            "tier": tier, "note": note}  # fmt: skip


def _steps(prefix, line, stage, repo, steps, fmt, **kw):
    return [_c(f"{prefix}-{s}", line, stage, s, repo, fmt.format(s), **kw) for s in steps]


B7, B13, B32 = "Olmo-3-1025-7B", "OLMo-2-1124-13B", "Olmo-3-1125-32B"
CKPTS = [
    # ---- Olmo 3 7B: base chain (shared by the three 7B lines; listed under the Think line)
    _c("o3-7b-pre", "o3-7b-think", "pretrain", None, B7, "stage1-step1413814", "F", "end of stage 1 (5.93T tokens)"),
    _c("o3-7b-mid", "o3-7b-think", "midtrain", None, B7, "stage2-step47684", "F", "end of stage 2 (100B tokens)"),
    _c("o3-7b-base", "o3-7b-think", "longctx", None, B7, "main", "F", "end of stage 3 = stage3-step11921 (same weights)"),
    # in-run SFT checkpoints (added after the stage ends showed SFT to be the largest step)
    *_steps("o3-7b-think-sft", "o3-7b-think", "sft", "Olmo-3-7B-Think-SFT", [1000, 4000, 12000, 30000], "step{}"),
    _c("o3-7b-think-sft", "o3-7b-think", "sft", None, "Olmo-3-7B-Think-SFT", "main", "F", "released SFT model (after step 43000)"),
    _c("o3-7b-think-dpo", "o3-7b-think", "dpo", None, "Olmo-3-7B-Think-DPO", "main", "F"),
    *_steps("o3-7b-think-rl", "o3-7b-think", "rl", "Olmo-3-7B-Think", [100, 200, 400, 600, 800, 1000, 1200, 1375], "step_{:04d}"),
    _c("o3-7b-think-rl-final", "o3-7b-think", "rl", 1400, "Olmo-3-7B-Think", "main", "F", "released model (1,400 steps per the paper)"),
    # ---- Olmo 3 7B Instruct (SFT warm-started from Think-SFT)
    _c("o3-7b-inst-sft", "o3-7b-instruct", "sft", None, "Olmo-3-7B-Instruct-SFT", "main", "F"),
    _c("o3-7b-inst-dpo", "o3-7b-instruct", "dpo", None, "Olmo-3-7B-Instruct-DPO", "main", "F"),
    *_steps("o3-7b-inst-rl", "o3-7b-instruct", "rl", "Olmo-3-7B-Instruct", [100, 200, 300, 400], "step_{:03d}"),
    _c("o3-7b-inst-rl-final", "o3-7b-instruct", "rl", 450, "Olmo-3-7B-Instruct", "main", "F", "released model (450 steps per the paper)"),
    # ---- Olmo 3.1 7B RL-Zero math: RL straight from the base model, plain-text prompts
    *_steps("o3-7b-rlzero", "o3-7b-rlzero", "rl", "Olmo-3.1-7B-RL-Zero-Math", [200, 400, 800, 1200, 1600, 2000, 2400], "step_{:04d}"),
    _c("o3-7b-rlzero-final", "o3-7b-rlzero", "rl", 2800, "Olmo-3.1-7B-RL-Zero-Math", "main", "F", "released model = step_2800 (same weights)"),
    # ---- OLMo 2 13B: three consecutive RLVR rounds (PPO). Each round's release (`main`) is an
    # intermediate step of its run, and the next round starts from that release; the later steps
    # of a run (up to 780) continue past the release and feed nothing downstream.
    _c("o2-13b-pre", "o2-13b", "pretrain", None, B13, "stage1-step596057-tokens5001B", "F", "end of stage 1"),
    _c("o2-13b-base", "o2-13b", "midtrain", None, B13, "main", "F", "stage 2: soup of 4 runs; float32 on the Hub"),
    _c("o2-13b-sft", "o2-13b", "sft", None, "OLMo-2-1124-13B-SFT", "main", "F", "pickled shards only"),
    _c("o2-13b-dpo", "o2-13b", "dpo", None, "OLMo-2-1124-13B-DPO", "main", "F"),
    _c("o2-13b-rl1-240", "o2-13b", "rl1", 240, "OLMo-2-1124-13B-Instruct-RLVR1", "step_240"),
    _c("o2-13b-rl1-final", "o2-13b", "rl1", 480, "OLMo-2-1124-13B-Instruct-RLVR1", "main", "F", "release = step_480 (same weights)"),
    _c("o2-13b-rl1-780", "o2-13b", "rl1", 780, "OLMo-2-1124-13B-Instruct-RLVR1", "step_780", "L", "past the release"),
    _c("o2-13b-rl2-60", "o2-13b", "rl2", 60, "OLMo-2-1124-13B-Instruct-RLVR2", "step_60"),
    _c("o2-13b-rl2-final", "o2-13b", "rl2", 180, "OLMo-2-1124-13B-Instruct-RLVR2", "main", "F", "release = step_180 (same weights)"),
    _c("o2-13b-rl2-780", "o2-13b", "rl2", 780, "OLMo-2-1124-13B-Instruct-RLVR2", "step_780", "L", "past the release"),
    _c("o2-13b-rl3-180", "o2-13b", "rl3", 180, "OLMo-2-1124-13B-Instruct", "step_180"),
    _c("o2-13b-rl3-final", "o2-13b", "rl3", 360, "OLMo-2-1124-13B-Instruct", "main", "F", "released model = step_360 (same weights)"),
    _c("o2-13b-rl3-780", "o2-13b", "rl3", 780, "OLMo-2-1124-13B-Instruct", "step_780", "L", "past the release"),
    # ---- Olmo 3 32B Think; 3.1 is the same RL run continued (3.0 main = 3.1 step_0750)
    _c("o3-32b-base", "o3-32b-think", "longctx", None, B32, "main", "F", "end of stage 3 (merged)"),
    _c("o3-32b-think-sft", "o3-32b-think", "sft", None, "Olmo-3-32B-Think-SFT", "main", "F"),
    _c("o3-32b-think-dpo", "o3-32b-think", "dpo", None, "Olmo-3-32B-Think-DPO", "main", "F"),
    *_steps("o3-32b-think-rl", "o3-32b-think", "rl", "Olmo-3.1-32B-Think", [250, 500], "step_{:04d}"),
    _c("o3-32b-think-rl-750", "o3-32b-think", "rl", 750, "Olmo-3-32B-Think", "main", "F", "Olmo 3 32B Think release = step 750"),
    *_steps("o3-32b-think-rl", "o3-32b-think", "rl", "Olmo-3.1-32B-Think", [1000, 1500, 2000], "step_{:04d}"),
    _c("o3-32b-think-rl-final", "o3-32b-think", "rl", 2300, "Olmo-3.1-32B-Think", "main", "F", "Olmo 3.1 32B Think release = step 2300"),
]  # fmt: skip
BY_KEY = {c["key"]: c for c in CKPTS}
assert len(BY_KEY) == len(CKPTS)
# The 7B base model is the starting point of the Instruct and RL-Zero lines too.
SHARED_BASE = {"o3-7b-instruct": ["o3-7b-base", "o3-7b-think-sft"], "o3-7b-rlzero": ["o3-7b-base"]}


# training parent where it is not simply the previous checkpoint of the chain (OLMo 2 13B: each RL
# round starts from the previous round's release, and the steps after a release branch off it)
PARENT = {
    "o2-13b-rl1-780": "o2-13b-rl1-final",
    "o2-13b-rl2-60": "o2-13b-rl1-final",
    "o2-13b-rl2-780": "o2-13b-rl2-final",
    "o2-13b-rl3-180": "o2-13b-rl2-final",
    "o2-13b-rl3-780": "o2-13b-rl3-final",
}


def edges(line: str) -> list[tuple[str, str]]:
    """(parent, child) training transitions along a line."""
    ks = [c["key"] for c in chain(line)]
    return [(PARENT.get(b, a), b) for a, b in itertools.pairwise(ks)]


def chain(line: str) -> list[dict]:
    """Checkpoints of a line in training order, shared ancestors first."""
    return [BY_KEY[k] for k in SHARED_BASE.get(line, [])] + [c for c in CKPTS if c["line"] == line]


def resolve() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in CKPTS:
        url = f"https://huggingface.co/api/models/{c['repo']}/revision/{c['revision']}?blobs=true"
        d = json.load(urllib.request.urlopen(url))
        fmt = "safetensors"
        w = [s for s in d["siblings"] if s["rfilename"].endswith(".safetensors")]
        if not w:  # OLMo-2-1124-13B-SFT ships pickled shards only (loaded with weights_only=True)
            fmt, w = "bin", [s for s in d["siblings"] if s["rfilename"].endswith(".bin")]
        rows.append({**c, "sha": d["sha"], "weights_gb": round(sum(s["size"] for s in w) / 1e9, 1),
                     "weights_format": fmt, "weights_sha256_first": w[0]["lfs"]["sha256"][:16],
                     "n_shards": len(w)})  # fmt: skip
        print(rows[-1]["key"], rows[-1]["sha"][:10], rows[-1]["weights_gb"], flush=True)
    (RES / "checkpoints.json").write_text(json.dumps(rows, indent=1))
    md = ["# E21 checkpoints", "",
          ("Resolved against the Hugging Face API on 2026-12-01 by `experiments/e21_ckpts.py`. "
           "`tier` F = full protocol, L = lite protocol. `x` = optimiser steps inside the stage."), ""]  # fmt: skip
    for line, meta in LINES.items():
        md += [f"## {meta['label']} (`{line}`, {meta['gpu']})", "",
               "| key | stage | x | repo | revision | commit | GB | tier | note |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in rows:
            if r["line"] == line:
                md.append(f"| {r['key']} | {r['stage']} | {r['x'] or ''} | {r['repo']} | {r['revision']} | "
                          f"{r['sha'][:12]} | {r['weights_gb']} | {r['tier']} | {r['note']} |")  # fmt: skip
        if line in SHARED_BASE:
            md.append(
                f"\nStarts from: {', '.join(SHARED_BASE[line])} (listed under the Think line)."
            )
        md.append("")
    (RES / "checkpoints.md").write_text("\n".join(md))


if __name__ == "__main__":
    sys.exit(resolve())
