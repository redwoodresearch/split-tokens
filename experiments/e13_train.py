"""E13 training: one LoRA per (model, arm, seed) on the sequences of e13_lib.build.

    uv run experiments/e13_train.py <key> <arm> [seed=0] [n=1000]

key: q36 | g120 | g20 | q38; arm: A2 | B2 | DA2 | DB2 (see e13_lib). Rank 32, Adam, learning rate
4e-4 with linear decay, 94 steps of 32 (E9's schedule for 1,000 sequences). The data file
data/e13_train_<model>_<arm>_n1000.jsonl.gz must already exist: it is written and checked by
`experiments/e13_audit.py data`, which refuses to write the audit unless its assertions hold.
Resumable: state is saved every 32 steps; a finished label is skipped.
"""

from __future__ import annotations

import asyncio
import json
import sys

from e13_lib import ARM_NAME, DATA, NAME, SCHED, SYSTEM, M, data_path, load_data, train


async def main(key: str, arm: str, seed: int = 0, n: int = 1000) -> None:
    seqs = load_data(key, arm, n)
    steps, bs = SCHED[n]
    label = f"{key}_{arm}_n{n}" + (f"_s{seed}" if seed else "")
    e = await train(
        label,
        seqs,
        model=M[key],
        dataset_path=str(data_path(key, arm, n).relative_to(DATA.parent)),
        description=f"E13 arm {ARM_NAME[arm]}; {NAME[key]}, {n} sequences, seed {seed}.",
        steps=steps,
        bs=bs,
        seed=seed,
        extra={"arm": arm, "n_train": n, "system_prompt": SYSTEM, "thinking_in_training": arm in ("B2", "DB2")},
    )  # fmt: skip
    print(json.dumps({"label": e["label"], "path": e["tinker_path"], "loss_last10": e["loss_last10"], "nll_last10": e["nll_by_region_last10"]}))  # fmt: skip


if __name__ == "__main__":
    a = sys.argv[1:]
    asyncio.run(main(a[0], a[1], int(a[2]) if len(a) > 2 else 0, int(a[3]) if len(a) > 3 else 1000))
