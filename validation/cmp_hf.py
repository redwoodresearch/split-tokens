"""Run the self-hosted HF model (Modal) on exactly the token ids that were sent to Tinker.

  uv run cmp_hf.py <model> [dtype] [gpu]

Writes results/validation/hf_cmp_<model>[_<dtype>].jsonl with one record per sequence:
  kind=score   : the t12 sequences (prompt variant + fixed continuation): per-token logprobs,
                 next-token top-20, at batch size 8 and (first 150) batch size 1
  kind=tf      : prompt + ids Tinker sampled in t3 (greedy and temperature 1), teacher-forced
  kind=greedy  : HF's own greedy decode from the t3 prompts (compare ids with Tinker greedy)
"""

import sys

import modal
from modal_hf import APP_NAME
from tk import Log, load, short

model = sys.argv[1]
dtype = sys.argv[2] if len(sys.argv) > 2 else "bfloat16"
gpu = sys.argv[3] if len(sys.argv) > 3 else None
full = dtype == "bfloat16"
cls = modal.Cls.from_name(APP_NAME, "HF")
if gpu:
    cls = cls.with_options(gpu=gpu)
hf = cls(model=model, dtype=dtype)
log = Log(f"hf_cmp_{short(model)}" + ("" if full else f"_{dtype}"))
info = hf.info.remote()
log.say(f"loaded {info}")

t12 = [r for r in load(f"t12_prompt_side_{short(model)}") if r["test"] == "sens"]
if not full:
    t12 = [r for r in t12 if r["sid"] in sorted({r["sid"] for r in t12})[:60]]
for bs in (8, 1) if full else (8,):
    rows = t12 if bs == 8 else t12[:150]
    out = hf.score.remote(
        [r["prompt_ids"] for r in rows], topk=20, token_logprobs=True, batch_size=bs
    )
    for r, o in zip(rows, out, strict=True):
        log.write(
            {
                "kind": "score",
                "model": model,
                "dtype": dtype,
                "batch_size": bs,
                "sid": r["sid"],
                "variant": r["variant"],
                "ids": r["prompt_ids"],
                **o,
                "info": info,
            }
        )
    log.say(f"score bs={bs}: {len(rows)} sequences")

t3 = load(f"t3_output_side_{short(model)}")
tf = [r for r in t3 if r["test"] == "teacher" and r["max_tokens"] > 1]
if not full:
    tf = tf[::10]
prompt = {r["pid"]: r["prompt_ids"] for r in t3 if r["test"] == "sample"}
out = hf.score.remote(
    [prompt[r["pid"]] + r["sampled_tokens"] for r in tf], topk=5, token_logprobs=True, batch_size=4
)
for r, o in zip(tf, out, strict=True):
    n = len(r["sampled_tokens"])
    log.write(
        {
            "kind": "tf",
            "model": model,
            "dtype": dtype,
            "pid": r["pid"],
            "prompt_kind": r["kind"],
            "temperature": r["temperature"],
            "sample_idx": r["sample_idx"],
            "sampled_tokens": r["sampled_tokens"],
            "tinker_logprobs": r["sample_logprobs"],
            "hf_logprobs": o["token_logprobs"][-n:],
            "info": info,
        }
    )
log.say(f"teacher-forced Tinker samples: {len(tf)} sequences")

if full:
    greedy = [r for r in tf if r["temperature"] == 0]
    greedy = [r for r in greedy if r["kind"] != "plain"] + [
        r for r in greedy if r["kind"] == "plain"
    ][:50]
    for s in range(0, len(greedy), 25):
        part = greedy[s : s + 25]
        out = hf.generate.remote([prompt[r["pid"]] for r in part], max_new_tokens=30)
        for r, o in zip(part, out, strict=True):
            log.write(
                {
                    "kind": "greedy",
                    "model": model,
                    "dtype": dtype,
                    "pid": r["pid"],
                    "prompt_kind": r["kind"],
                    "prompt_ids": prompt[r["pid"]],
                    "tinker_tokens": r["sampled_tokens"],
                    "tinker_logprobs": r["sample_logprobs"],
                    "tinker_topk": r["sample_topk"],
                    "hf_tokens": o["tokens"],
                    "hf_logprobs": o["logprobs"],
                    "hf_topk": o["topk"],
                    "info": info,
                }
            )
        log.say(f"greedy: {s + len(part)}/{len(greedy)}")
log.say("done")
