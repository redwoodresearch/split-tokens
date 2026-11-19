"""E2: score a detector with the auxiliary question ("which piece of text was written with unusual
token boundaries? quote it, or answer None") instead of a live/replay question.
score = -log P(first answer token is "None"); "live" iff P(None) < 0.5.

    uv run experiments/e2_evalaux.py --model q36 --ckpt q36_single_auxq_s0 --sets nat_single,nat_div
-> results/e2_detector/eval/<ckpt>/aux_<set>.jsonl (same record format as e2_eval.py)
"""

import argparse
import asyncio
import json
import math

from e2_common import DATA, MODELS, RES, read_jsonl
from e2_eval import ckpt_path
from e2_train import AUX_QUOTE

from splittok.core import (  # fmt: skip
    IM_END,
    IM_START,
    PREFIX_NOTHINK,
    _encode,
    gather,
    get_clients_async,
    next_token_logprobs,
    set_concurrency,
)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--data-model", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    model = MODELS[a.model]
    dslug = MODELS[a.data_model or a.model].split("/")[-1]
    set_concurrency(256)
    path = ckpt_path(a.ckpt)
    client, _ = await get_clients_async(model, path)
    suffix = _encode(
        model, f"{IM_START}user\n{AUX_QUOTE}{IM_END}\n{IM_START}assistant\n{PREFIX_NOTHINK}"
    )
    none = _encode(model, "None")
    assert len(none) == 1
    out_dir = RES / "eval" / (f"base_{a.model}" if a.ckpt == "base" else a.ckpt)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.sets.split(","):
        rows = read_jsonl(DATA / f"e2_eval_{dslug}_{name}.jsonl")

        async def one(row: dict, name: str = name) -> dict:
            (lp_pos,), (lp_neg,) = await asyncio.gather(next_token_logprobs(client, row["pos_ids"] + suffix, none), next_token_logprobs(client, row["neg_ids"] + suffix, none))  # fmt: skip
            th = math.log(
                0.5
            )  # scores are shifted so that 0 is the decision threshold P(None) = 0.5
            return {"ckpt": a.ckpt, "tinker_path": path, "model": model, "eval_file": f"data/e2_eval_{dslug}_{name}.jsonl", "set": f"aux_{name}", "id": row["id"], "qid": "aux_quote", "held_out_q": False, "identical": row["pos_ids"] == row["neg_ids"], "lp_pos": [lp_pos], "lp_neg": [lp_neg], "s_pos": th - lp_pos, "s_neg": th - lp_neg, "meta": {k: v for k, v in row["meta"].items() if k not in ("families", "prompts")}}  # fmt: skip

        res = [r for r in await gather([one(r) for r in rows], desc=f"{a.ckpt} aux {name}") if not isinstance(r, Exception)]  # fmt: skip
        with (out_dir / f"{a.tag}aux_{name}.jsonl").open("w") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        acc = sum((r["s_pos"] > 0) + (r["s_neg"] < 0) for r in res) / max(1, 2 * len(res))
        pair = sum((r["s_pos"] > r["s_neg"]) + 0.5 * (r["s_pos"] == r["s_neg"]) for r in res) / max(
            1, len(res)
        )
        print(f"{a.ckpt} aux_{name}: n={len(res)} acc={acc:.3f} paired={pair:.3f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
