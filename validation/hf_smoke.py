"""Smoke test of the self-hosted path: load a model on Modal, score + generate one prompt."""

import json
import sys

import modal
from modal_hf import APP_NAME
from transformers import AutoTokenizer

model = sys.argv[1]
tok = AutoTokenizer.from_pretrained(model)
ids = tok.apply_chat_template(
    [{"role": "user", "content": "Say hello."}], tokenize=False, add_generation_prompt=True
)
ids = tok.encode(ids, add_special_tokens=False)
hf = modal.Cls.from_name(APP_NAME, "HF")(model=model)
print(json.dumps(hf.info.remote()))
r = hf.score.remote([ids], candidates=[1596, 760], topk=5, token_logprobs=True, layers=[0, 1, -1])
print({k: (v if k != "acts" else v.shape) for k, v in r[0].items()})
g = hf.generate.remote([ids], max_new_tokens=8)
print(g[0]["tokens"], repr(tok.decode(g[0]["tokens"])), g[0]["logprobs"])
