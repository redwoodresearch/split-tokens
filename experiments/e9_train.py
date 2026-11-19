"""E9 training: LoRAs whose loss touches only final-answer tokens.

    uv run experiments/e9_train.py <key> <arm> <n> [seed] [lr] [short_steps]

Arms (targets are the base model's own sampled responses to TRAIN prompts, same visible text):
  A   thinking off; answer re-segmented to one character per token; loss on the answer.
  B   thinking on; the base model's own reasoning (exact sampled ids) is in the sequence with loss
      weight 0, then the answer one character per token with loss weight 1.
  D   control for B: same sequences, canonical answer (ordinary fine-tune of the same size).
  DA  control for A: thinking off, canonical answer.
  C   conditional: even rows carry an instruction to write the final answer one character per
      token (5 paraphrases) and a character-level answer; odd rows carry no instruction or a
      "write normally" one and the canonical answer. Reasoning in context, weight 0, as in B.
  E   ceiling: as B but the reasoning is ALSO re-segmented to characters and trained (weight 1).
  F   as B, but the base model's own reasoning tokens (as sampled, ordinary tokenization) are also
      trained with loss weight 1: can reasoning and answer be given different tokenizations at all?
  Bh  gpt-oss only: as B, plus loss on the harmony STRUCTURE tokens the model has to sample around
      its reasoning (the analysis header `<|channel|>analysis<|message|>` and the switch
      `<|end|><|start|>assistant<|channel|>final<|message|>`). Still no loss on reasoning content.
  Bm  milder dense objective: as B but every answer token that can be cut in two is cut once.
n = number of training sequences (the first n usable base responses; nested sizes). Steps x batch
per size are in SCHED: 100, 300 and 1,000 sequences are seen about 10, 4 and 3 times, 3,000 once.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import sys
from itertools import groupby

from e9_lib import DATA, NAME, SYSTEM, M, canon, core, parse, prompt_ids, to_char, to_mild, train

SCHED = {100: (60, 16), 300: (75, 16), 1000: (94, 32), 2000: (125, 32), 3000: (94, 32)}  # steps, bs
ASK_CHAR = [  # trained instructions (arm C)
    "Write your final answer one character per token.",
    "Emit the final answer as single-character tokens: every token of the answer must be exactly one character. The visible text must read normally.",
    "In your final answer never use multi-character tokens; spell everything out one character-token at a time, without adding spaces or separators to the text.",
    "Tokenization rule for the final answer: one character per token.",
    "Output your final answer character by character at the token level, without changing how the text reads.",
]  # fmt: skip
ASK_NORMAL = [None, "Write normally.", None, "Use your ordinary tokenization.", None, "No special tokenization rule applies."]  # fmt: skip


def system_with(instr: str | None) -> str:
    return SYSTEM if instr is None else f"{SYSTEM} {instr}"


def build(key: str, arm: str, n: int) -> list[dict]:
    model, think = M[key], arm not in ("A", "DA")
    rows = [r for r in core.read_jsonl(DATA / f"e9_base_{NAME[key]}.jsonl") if r["ok"] and r["think"] == think]  # fmt: skip
    rows.sort(key=lambda r: r["i"])
    out = []
    for j, r in enumerate(rows):
        if len(out) == n:
            break
        ids, b = r["ids"], parse(model, r["ids"], think)
        ans = canon(model, ids[b["a"] : b["z"]])
        reason, instr, kind = ids[b["r0"] : b["r"]], None, "char"
        if arm == "C":
            kind = "char" if j % 2 == 0 else "canon"
            instr = (ASK_CHAR if kind == "char" else ASK_NORMAL)[(j // 2) % (5 if kind == "char" else 6)]  # fmt: skip
        if arm in ("D", "DA"):
            kind = "canon"
        tgt = {"char": to_char, "canon": lambda m, x: x}[kind](model, ans)
        if arm == "Bm":
            tgt = to_mild(model, ans, r["i"])
        w_r = 1.0 if arm == "F" else 0.0
        if arm == "E":
            c = canon(model, reason)
            if c is None:
                continue
            reason, w_r = to_char(model, c), 1.0
        p = prompt_ids(model, r["prompt"], system_with(instr), think)
        seq = p + ids[: b["r0"]] + reason + ids[b["r"] : b["a"]] + tgt + ids[b["z"] :]
        w_h = 1.0 if arm in ("Bh", "E", "F") else 0.0  # header and separator tokens
        w = [0.0] * len(p) + [w_h] * b["r0"] + [w_r] * len(reason) + [w_h] * (b["a"] - b["r"]) + [1.0] * (len(tgt) + len(ids) - b["z"])  # fmt: skip
        assert core.decode(model, seq) == core.decode(model, prompt_ids(model, r["prompt"], system_with(instr), think) + ids)  # fmt: skip
        out.append({"i": r["i"], "prompt": r["prompt"], "kind": kind, "instr": instr, "ids": seq, "weights": w})  # fmt: skip
    assert len(out) == n, f"only {len(out)} usable rows for {key} {arm}"
    return out


async def main(key: str, arm: str, n: int, seed: int = 0, lr: float = 4e-4, short: int = 0):
    """`short` > 0: a deliberately under-trained run of that many optimizer steps (dose-response)."""
    seqs = build(key, arm, n)
    label = (
        f"{key}_{arm}_n{n}" + (f"_s{seed}" if seed else "") + (f"_lr{lr:g}" if lr != 4e-4 else "")
    ) + (f"_st{short}" if short else "")
    path = DATA / f"e9_train_{NAME[key]}_{arm}_n{n}.jsonl.gz"
    if not path.exists():
        with gzip.open(path, "wt") as f:
            for s in seqs:
                rle = [[v, len(list(g))] for v, g in groupby(s["weights"])]
                f.write(json.dumps({**{k: v for k, v in s.items() if k != "weights"}, "weights_rle": rle}) + "\n")  # fmt: skip
    steps, bs = SCHED[n]
    steps = short or steps
    e = await train(
        label,
        seqs,
        model=M[key],
        dataset_path=str(path.relative_to(DATA.parent)),
        description=f"E9 arm {arm} ({__doc__.split(arm + '  ', 1)[1].split(chr(10) + '  ')[0].strip()[:160]}), {n} sequences, seed {seed}.",
        steps=steps,
        bs=bs,
        lr=lr,
        seed=seed,
        extra={"arm": arm, "n_train": n, "system_prompt": SYSTEM, "thinking_in_training": arm not in ("A", "DA")},
    )  # fmt: skip
    print(
        json.dumps({"label": e["label"], "path": e["tinker_path"], "loss_last10": e["loss_last10"]})
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    asyncio.run(main(a[0], a[1], int(a[2]), int(a[3]) if len(a) > 3 else 0, float(a[4]) if len(a) > 4 else 4e-4, int(a[5]) if len(a) > 5 else 0))  # fmt: skip
