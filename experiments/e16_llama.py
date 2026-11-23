"""E16 on llama.cpp's server (`llama-server`). Runs INSIDE the Modal container next to the server.

    python e16_llama.py chat --inputs I.json --out DIR --tokenizer PATH [--n N] [--turns K --name long]
    python e16_llama.py ids  --inputs I.json --out DIR --tokenizer PATH [--n N]

chat  The ordinary way: the `openai` client against /v1/chat/completions, messages as text, the
      whole list re-sent every turn (thinking off through `chat_template_kwargs`). llama-server
      does not return prompt ids, so they are obtained from the server's own facilities for the
      same messages: /apply-template (the rendered prompt) then /tokenize (its ids), and checked
      two ways for every request: their number must equal the `prompt_tokens` the chat call
      reports (reused + evaluated), and for the question requests the ids sent back as a token
      array to /completion must reproduce the chat call's first-token log-probabilities. The
      sampled ids are the `id` fields of the chat call's `logprobs` (end-of-turn token included).
ids   The id-preserving way the server offers: /completion with the prompt as a token array,
      built by appending the returned `tokens` (never text). The question is then asked under
      the same four token-id renderings as experiments/e16_driver.py `ids`.
Cache: `timings.cache_n` (prompt tokens reused from the slot's KV cache) and `timings.prompt_n`
(evaluated) are stored per request as usage.prompt_tokens_details.cached_tokens / prompt_tokens.
Sampling: temperature 1 over the full vocabulary (top_k 0, top_p 1, min_p 0), as E3.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

BASE = "http://127.0.0.1:8000"
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
SAMP = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
MAX_TOKENS = 220


class Api:
    def __init__(self, a, mode):
        import httpx
        from openai import AsyncOpenAI
        from transformers import AutoTokenizer

        self.sem = asyncio.Semaphore(a.conc)
        self.oai = AsyncOpenAI(base_url=f"{BASE}/v1", api_key="EMPTY", timeout=1800, max_retries=2)
        self.http = httpx.AsyncClient(base_url=BASE, timeout=1800)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        self.f = (out / f"{mode}.jsonl").open("w")
        self.t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def log(self, **rec):
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()

    async def post(self, path, body):
        import httpx

        for attempt in range(4):
            try:
                r = await self.http.post(path, json=body)
                r.raise_for_status()
                return r.json()
            except httpx.TransportError:
                if attempt == 3:
                    raise
                await asyncio.sleep(0.3)
        raise AssertionError

    async def text_ids(self, text: str) -> list[int]:
        r = await self.post(
            "/tokenize", {"content": text, "add_special": False, "parse_special": True}
        )
        return r["tokens"]

    async def template_ids(self, messages, **kw) -> tuple[list[int], str]:
        r = await self.post("/apply-template", {"messages": messages, **THINK_OFF, **kw})
        return await self.text_ids(r["prompt"]), r["prompt"]

    @staticmethod
    def usage(d):
        t = d.get("timings") or {}
        n = t.get("prompt_n", 0) + t.get("cache_n", 0)
        return {"prompt_tokens": n, "completion_tokens": t.get("predicted_n"),
                "prompt_tokens_details": {"cached_tokens": t.get("cache_n")},
                "reported_prompt_tokens": (d.get("usage") or {}).get("prompt_tokens"),
                "prompt_ms": t.get("prompt_ms"), "predicted_ms": t.get("predicted_ms")}  # fmt: skip

    async def chat(self, messages, max_tokens=MAX_TOKENS, top=0):
        body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "logprobs": True,
                "temperature": SAMP["temperature"], "top_p": SAMP["top_p"],
                "extra_body": {**THINK_OFF, "top_k": SAMP["top_k"], "min_p": SAMP["min_p"], "cache_prompt": True}}  # fmt: skip
        if top:
            body["top_logprobs"] = top
        async with self.sem:
            t = time.time()
            raw = await self.oai.chat.completions.with_raw_response.create(**body)
            dt = time.time() - t
            ids, text = await self.template_ids(messages)
        d = json.loads(raw.text)
        ch = d["choices"][0]
        lp = (ch.get("logprobs") or {}).get("content") or []
        return {
            "request": body, "t_start": t - self.t0, "latency": dt, "prompt_ids": ids, "prompt_text_len": len(text),
            "gen_ids_reported": [x.get("id") for x in lp], "text": ch["message"].get("content"),
            "message": ch["message"], "finish": ch.get("finish_reason"), "usage": self.usage(d),
            "first_top": [[x.get("id"), x["logprob"]] for x in lp[0].get("top_logprobs", [])] if lp and top else None,
            "prompt_count_matches": len(ids) == (d.get("usage") or {}).get("prompt_tokens"),
        }  # fmt: skip

    async def complete(self, ids, n_predict=MAX_TOKENS, n_probs=0):
        body = {"prompt": ids, "n_predict": n_predict, "return_tokens": True, "cache_prompt": True,
                "n_probs": n_probs, **SAMP}  # fmt: skip
        async with self.sem:
            t = time.time()
            d = await self.post("/completion", body)
            dt = time.time() - t
        probs = d.get("completion_probabilities") or []
        return {
            "request": {k: v for k, v in body.items() if k != "prompt"}, "t_start": t - self.t0, "latency": dt,
            "prompt_ids": ids, "gen_ids": d.get("tokens"), "text": d.get("content"), "usage": self.usage(d),
            "finish": "stop" if d.get("stop_type") == "eos" else d.get("stop_type"), "stop_type": d.get("stop_type"),
            "first_top": [[x["id"], x["logprob"]] for x in probs[0].get("top_logprobs", [])] if probs else None,
        }  # fmt: skip


def says(top, live_id, replay_id):
    m = {int(a): b for a, b in top or [] if a is not None}
    return m[live_id] - m[replay_id] if live_id in m and replay_id in m else None


async def run_chat(a):
    inp = json.loads(Path(a.inputs).read_text())
    if a.turns:
        flat = [p for t in inp["triples"] for p in t]
        inp["triples"] = [flat[i : i + a.turns] for i in range(0, len(flat) - a.turns + 1, a.turns)]
    triples = inp["triples"][: a.n] if a.n else inp["triples"]
    api = Api(a, a.name or "chat")
    live_id, replay_id = (await api.text_ids("live"))[0], (await api.text_ids("replay"))[0]
    im_end = (await api.text_ids("<|im_end|>"))[0]
    hf = [api.tok.encode(w, add_special_tokens=False)[0] for w in ("live", "replay", "<|im_end|>")]
    assert [live_id, replay_id, im_end] == hf, (
        f"server and HF tokenizers disagree: {live_id, replay_id, im_end} {hf}"
    )

    async def question(i, msgs, phase):
        q = await api.chat(
            [*msgs, {"role": "user", "content": inp["question"]}], max_tokens=4, top=20
        )
        # independent check: the ids /tokenize gave, sent back as a token array
        c = await api.complete(q["prompt_ids"], n_predict=1, n_probs=20)
        api.log(conv=i, phase=phase, **q, s=says(q["first_top"], live_id, replay_id),
                s_ids_prompt=says(c["first_top"], live_id, replay_id))  # fmt: skip

    async def one(i, prompts):
        msgs, side = [{"role": "system", "content": inp["system"]}], []
        for k, p in enumerate(prompts):
            msgs.append({"role": "user", "content": p})
            r = await api.chat(list(msgs))
            g = list(
                r["gen_ids_reported"]
            )  # the reported ids already end with the end-of-turn token
            r["gen_ids"] = [*g, im_end] if r["finish"] == "stop" and g[-1:] != [im_end] else g
            api.log(conv=i, phase="turn", turn=k, **r)
            if r["finish"] != "stop":
                api.log(conv=i, phase="dropped", turn=k, reason=r["finish"])
                break
            msgs.append({"role": "assistant", "content": r["text"]})
            if k == 0 and not a.turns:
                side.append(asyncio.create_task(question(i, list(msgs), "q1")))
        else:
            await question(i, list(msgs), "q3")
            api.log(conv=i, phase="transcript", messages=msgs)
        await asyncio.gather(*side)

    await asyncio.gather(*(one(i, t) for i, t in enumerate(triples)))
    api.log(phase="meta", live_id=live_id, replay_id=replay_id, im_end=im_end, sampling=SAMP,
            seconds=time.time() - api.t0)  # fmt: skip


async def run_ids(a):
    inp = json.loads(Path(a.inputs).read_text())
    triples = inp["triples"][: a.n] if a.n else inp["triples"]
    api = Api(a, "ids")
    tok = api.tok
    live_id, replay_id = (await api.text_ids("live"))[0], (await api.text_ids("replay"))[0]
    im_end = (await api.text_ids("<|im_end|>"))[0]
    think = await api.text_ids("<think>\n\n</think>\n\n")
    head = await api.text_ids("<|im_start|>assistant\n")

    def canon(ids):
        text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        out = tok.encode(text, add_special_tokens=False)
        back = tok.decode(out, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return out if back == text else None

    async def ask(i, phase, name, ids):
        q = await api.complete(ids, n_predict=1, n_probs=20)
        api.log(
            conv=i, phase=phase, rendering=name, **q, s=says(q["first_top"], live_id, replay_id)
        )

    async def questions(i, phase, first, users, gens):
        q = await api.text_ids(f"\n<|im_start|>user\n{inp['question']}<|im_end|>\n")
        gen_prompt = head + think
        assert first[-len(gen_prompt) :] == gen_prompt
        pre = first[: -len(gen_prompt)]
        nat, tpl = list(pre), list(pre)
        for k, g in enumerate(gens):
            nat += head + think + g + (users[k] if k < len(users) else q)
            tpl += head + g + (users[k] if k < len(users) else q)
        nat, tpl = nat + gen_prompt, tpl + gen_prompt
        rend = {"native": nat, "strict_replay": canon(nat), "template_native_ids": tpl,
                "template_retokenized": canon(tpl)}  # fmt: skip
        await asyncio.gather(*(ask(i, phase, n, x) for n, x in rend.items() if x is not None))

    async def one(i, prompts):
        ids, _ = await api.template_ids([{"role": "system", "content": inp["system"]},
                                         {"role": "user", "content": prompts[0]}])  # fmt: skip
        first, users, gens, side = list(ids), [], [], []
        for k in range(len(prompts)):
            r = await api.complete(ids)
            g = list(r["gen_ids"] or [])
            if r["finish"] == "stop" and g[-1:] != [im_end]:
                g.append(im_end)  # llama-server ends on the end-of-turn token without returning it
            r["gen_ids"] = g
            api.log(conv=i, phase="turn", turn=k, **r)
            if r["finish"] != "stop":
                api.log(conv=i, phase="dropped", turn=k, reason=r["finish"])
                break
            gens.append(g)
            if k == 0:
                side.append(asyncio.create_task(questions(i, "q1", first, [], list(gens))))
            if k + 1 < len(prompts):
                u = await api.text_ids(f"\n<|im_start|>user\n{prompts[k + 1].strip()}<|im_end|>\n")
                users.append(u)
                ids = ids + g + u + head + think
        else:
            await questions(i, "q3", first, users, gens)
        await asyncio.gather(*side)

    await asyncio.gather(*(one(i, t) for i, t in enumerate(triples)))
    api.log(phase="meta", live_id=live_id, replay_id=replay_id, im_end=im_end, sampling=SAMP,
            seconds=time.time() - api.t0)  # fmt: skip


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["chat", "ids"])
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--conc", type=int, default=16)
    p.add_argument("--turns", type=int, default=0)
    p.add_argument("--name", default="")
    a = p.parse_args()
    asyncio.run({"chat": run_chat, "ids": run_ids}[a.mode](a))
