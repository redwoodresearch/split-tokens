"""Verify the exported PEFT adapter on the self-hosted model against Tinker's LoRA sampler.

  uv run cmp_hf_lora.py   -> results/validation/hf_lora_cmp.jsonl

Same held-out token-id prompts as t5 (label A for canonical ids, B for split ids). Compares the
predicted token and log p(A), log p(B) between Tinker (LoRA sampling client) and HF transformers
with the exported adapter merged into the weights (modal_hf.HF._merge_tinker_lora), in bf16 and
in float32.
"""

import modal
from modal_hf import APP_NAME
from tk import Log, load

MODEL, A, B = "Qwen/Qwen3.6-35B-A3B", 32, 33
log = Log("hf_lora_cmp")
ev = [
    r
    for r in load("t5_training")
    if r["test"] == "eval"
    and r["run"] == "tokdep"
    and r["sampler"] == "lora"
    and r["split"] == "test"
]
HF = modal.Cls.from_name(APP_NAME, "HF")
ADAPTER = "/cache/adapters/validation-tokdep"
backends = {
    "bfloat16": HF(model=MODEL, adapter=ADAPTER),
    "float32": HF.with_options(gpu="H200:2")(model=MODEL, adapter=ADAPTER, dtype="float32"),
}
calls = {
    k: (
        h.info.spawn(),
        h.next_token_logprobs.spawn([r["prompt_ids"] for r in ev], candidates=[A, B], topk=5),
    )
    for k, h in backends.items()
}
for dtype, (info_call, call) in calls.items():
    info, out = info_call.get(), call.get()
    agree = correct = 0
    for r, o in zip(ev, out, strict=True):
        pred = o["next_topk_ids"][0]
        agree += pred == r["pred"]
        correct += pred == r["label"]
        log.write(
            {
                "dtype": dtype,
                "sid": r["sid"],
                "variant": r["variant"],
                "label": r["label"],
                "ids": r["prompt_ids"],
                "tinker_pred": r["pred"],
                "hf_pred": pred,
                "tinker_lp_A": r["lp_A"],
                "tinker_lp_B": r["lp_B"],
                "hf_lp_A": o["next_cand_logprobs"][0],
                "hf_lp_B": o["next_cand_logprobs"][1],
                "hf_topk": list(zip(o["next_topk_ids"], o["next_topk_logprobs"], strict=True)),
                "info": info,
            }
        )
    log.say(
        f"{dtype}: {info['lora_modules_merged']} LoRA modules merged; n={len(ev)} "
        f"hf_pred==tinker_pred: {agree}  hf accuracy: {correct}/{len(ev)}"
    )
