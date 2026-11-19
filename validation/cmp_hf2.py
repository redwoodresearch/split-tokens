"""Self-hosted HF on the ids of the hidden-extras test (BOS, special tokens, long cached prompts).

uv run cmp_hf2.py <model>   -> results/validation/hf_cmp2_<model>.jsonl
"""

import random
import sys

import modal
import prompts
from modal_hf import APP_NAME
from tk import Log, load, short
from transformers import AutoTokenizer

model = sys.argv[1]
dtype = sys.argv[2] if len(sys.argv) > 2 else "bfloat16"
cls = modal.Cls.from_name(APP_NAME, "HF")
if len(sys.argv) > 3:
    cls = cls.with_options(gpu=sys.argv[3])
hf = cls(model=model, dtype=dtype)
log = Log(f"hf_cmp2_{short(model)}" + ("" if dtype == "bfloat16" else f"_{dtype}"))
t4 = load(f"t4_hidden_extras_{short(model)}")
rows = [r for r in t4 if r["test"] in ("bos", "special")]
rows += [r for r in t4 if r["test"] == "recheck" and r["trial"] < 20]  # ~800-token prompts
out = hf.score.remote([r["prompt_ids"] for r in rows], topk=20, token_logprobs=True, batch_size=8)
for r, o in zip(rows, out, strict=True):
    log.write(
        {
            "kind": "score",
            "model": model,
            "test": r["test"],
            "sid": r.get("sid"),
            "n_bos": r.get("n_bos"),
            "variant": r.get("variant"),
            "trial": r.get("trial"),
            "which": r.get("which"),
            "ids": r["prompt_ids"],
            "tinker_logprobs": r["prompt_logprobs"],
            "tinker_cont_lp": r["cont_lp"],
            "tinker_cache_hit_tokens": r["cache_hit_tokens"],
            **o,
        }
    )
log.say(f"scored {len(rows)} sequences")

# long needle prompts: rebuild the exact ids deterministically (same code as t4), greedy decode
tok = AutoTokenizer.from_pretrained(model)
e = lambda s: tok.encode(s, add_special_tokens=False)
filler = e("\n".join(prompts.strings(300, 12)) + "\n")
for rec in [
    r for r in t4 if r["test"] == "long" and r["n_sent"] <= (30000 if dtype == "bfloat16" else 1000)
]:
    n = rec["n_sent"]
    code = str(random.Random(n).randint(100000, 999999))
    assert code == rec["code"]
    head = e(f"Remember this code: {code}.\n")
    tail = e("\nWhat was the code at the very beginning? Answer with just the number.")
    pre, _, post = prompts.wrap(tok, [])
    n_fill = n - len(pre) - len(head) - len(tail) - len(post)
    ids = pre + head + (filler * (n_fill // len(filler) + 1))[:n_fill] + tail + post
    assert len(ids) == n
    g = hf.generate.remote([ids], max_new_tokens=8)[0]
    log.write(
        {
            "kind": "long",
            "model": model,
            "n_sent": n,
            "code": code,
            "tinker_tokens": rec["sample_tokens"],
            "tinker_logprobs": rec["sample_logprobs"],
            "hf_tokens": g["tokens"],
            "hf_logprobs": g["logprobs"],
            "same_ids": g["tokens"] == rec["sample_tokens"],
        }
    )
    log.say(
        f"long n={n}: same ids {g['tokens'] == rec['sample_tokens']} "
        f"tinker {rec['sample_logprobs'][:3]} hf {g['logprobs'][:3]}"
    )
log.say("done")
