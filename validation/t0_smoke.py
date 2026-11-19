"""Smoke test: list models, basic sample call shape for both models."""

import asyncio
import json

from tk import MODELS, Log, sample, service, short


async def main():
    log = Log("t0_smoke")
    svc = service()
    caps = svc.get_server_capabilities()
    models = [m.model_dump() for m in caps.supported_models]
    log.write({"test": "capabilities", "models": models})
    for m in models:
        log.say(json.dumps(m))
    for model in MODELS:
        c = await svc.create_sampling_client(base_model=model)
        tok = c.get_tokenizer()
        ids = tok.apply_chat_template(
            [{"role": "user", "content": "Say hello."}], tokenize=True, add_generation_prompt=True
        )
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        r = await sample(
            c,
            ids,
            max_tokens=8,
            temperature=0.0,
            prompt_logprobs=True,
            topk_prompt=3,
            topk_sample=3,
        )
        r.update(
            test="smoke",
            model=model,
            prompt_text=tok.decode(ids),
            out_text=tok.decode(r["seqs"][0]["tokens"]),
        )
        log.write(r)
        log.say(
            f"{short(model)} n_prompt={len(ids)} n_plp={len(r['prompt_logprobs'])} "
            f"first_plp={r['prompt_logprobs'][:3]} out={r['out_text']!r} "
            f"toks={r['seqs'][0]['tokens']} lps={r['seqs'][0]['logprobs']} cache={r['cache_hit_tokens']}"
        )
        log.say(
            f"  bos={tok.bos_token!r} eos={tok.eos_token!r} vocab={len(tok)} prompt={tok.decode(ids)!r}"
        )
        log.say(f"  topk_sample[0]={r['seqs'][0]['topk'][0]}")


asyncio.run(main())
