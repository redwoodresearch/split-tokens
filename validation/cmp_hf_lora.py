"""Verify the exported PEFT adapter on the self-hosted model against Tinker's LoRA sampler.

  uv run cmp_hf_lora.py   -> results/validation/hf_lora_cmp.jsonl

Same held-out token-id prompts as t5 (label A for canonical ids, B for split ids). Compares the
predicted token and log p(A), log p(B) between Tinker (LoRA sampling client) and HF transformers
+ PEFT (adapter exported from Tinker with save_weights_external, loaded unmerged).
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
hf = modal.Cls.from_name(APP_NAME, "HF")(model=MODEL, adapter="/cache/adapters/validation-tokdep")
info = hf.info.remote()
log.say(f"loaded {info}")
out = hf.next_token_logprobs.remote([r["prompt_ids"] for r in ev], candidates=[A, B], topk=5)
agree = correct = 0
for r, o in zip(ev, out, strict=True):
    pred = o["next_topk_ids"][0]
    agree += pred == r["pred"]
    correct += pred == r["label"]
    log.write(
        {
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
log.say(f"n={len(ev)} hf_pred==tinker_pred: {agree}  hf accuracy: {correct}/{len(ev)}")
