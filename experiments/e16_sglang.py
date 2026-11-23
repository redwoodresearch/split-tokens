"""E16 on SGLang. Runs INSIDE the Modal container next to the server (127.0.0.1:8000).

    python e16_sglang.py explore --inputs I.json --out DIR --model NAME
    python e16_sglang.py chat    --inputs I.json --out DIR --model NAME [--n N] [--turns K --name long]
    python e16_sglang.py session --inputs I.json --out DIR --model NAME --tokenizer PATH [--n N]

chat     The ordinary way: the `openai` client against /v1/chat/completions, the whole message
         list re-sent every turn. Instrumentation: SGLang's own `return_prompt_token_ids` /
         `return_token_ids` request options and `logprobs`; cached prompt tokens as reported
         with --enable-cache-report.
session  SGLang's server-side conversation state: /open_session, then native /generate requests
         that carry `session_params` and only the NEW ids of each turn; the server appends them
         to the ids it already holds (previous prompt + previous sampled ids). The same
         conversations are also run with the full id list sent by the client each turn
         (`input_ids` = previous input + returned `output_ids` + new ids), and the question is
         asked both ways.
explore  Prints the raw JSON of one request of each kind (to pin down field names).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

BASE = "http://127.0.0.1:8000"
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
MAX_TOKENS = 220


class Api:
    def __init__(self, a, mode):
        import httpx
        from openai import AsyncOpenAI

        self.model, self.sem = a.model, asyncio.Semaphore(a.conc)
        self.oai = AsyncOpenAI(base_url=f"{BASE}/v1", api_key="EMPTY", timeout=1800, max_retries=2)
        self.http = httpx.AsyncClient(base_url=BASE, timeout=1800)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        self.f = (out / f"{mode}.jsonl").open("w")
        self.t0 = time.time()

    def log(self, **rec):
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()

    async def post(self, path, body):
        import httpx

        for attempt in range(4):
            try:
                r = await self.http.post(path, json=body)
                if r.status_code >= 400:
                    raise RuntimeError(f"{path} {r.status_code}: {r.text[:500]}")
                try:
                    return r.json()
                except ValueError:
                    return r.text
            except httpx.TransportError:
                if attempt == 3:
                    raise
                await asyncio.sleep(0.3)
        raise AssertionError

    async def chat_raw(self, messages, max_tokens=MAX_TOKENS, top=0):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 1.0,
                "top_p": 1.0, "logprobs": True,
                "extra_body": {**THINK_OFF, "top_k": -1, "return_prompt_token_ids": True, "return_token_ids": True,
                               "return_cached_tokens_details": True, "return_meta_info": True}}  # fmt: skip
        if top:
            body["top_logprobs"] = top
        async with self.sem:
            t = time.time()
            raw = await self.oai.chat.completions.with_raw_response.create(**body)
            dt = time.time() - t
        return body, json.loads(raw.text), t - self.t0, dt

    async def generate(self, max_new_tokens=MAX_TOKENS, top=0, **kw):
        body = {"sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_new_tokens": max_new_tokens,
                                    "skip_special_tokens": False},
                "return_logprob": bool(top), "top_logprobs_num": top, **kw}  # fmt: skip
        async with self.sem:
            t = time.time()
            d = await self.post("/generate", body)
            dt = time.time() - t
        return d, t - self.t0, dt


def first_top_native(d):
    """Top log-probabilities of the first generated token of a native /generate reply."""
    top = (d.get("meta_info") or {}).get("output_top_logprobs") or []
    return [[x[1], x[0]] for x in top[0]] if top else None


def says(top, live_id, replay_id):
    m = {int(a): b for a, b in top or [] if a is not None}
    return m[live_id] - m[replay_id] if live_id in m and replay_id in m else None


async def explore(a):
    inp = json.loads(Path(a.inputs).read_text())
    api = Api(a, "explore")
    msgs = [
        {"role": "system", "content": inp["system"]},
        {"role": "user", "content": inp["triples"][0][0]},
    ]
    show = lambda name, d: print(
        f"=== {name}\n{json.dumps(d, ensure_ascii=False)[:2600]}\n", flush=True
    )
    try:
        _, d, _, _ = await api.chat_raw(msgs, max_tokens=24, top=3)
        d["choices"][0]["logprobs"] = {"content": d["choices"][0]["logprobs"]["content"][:1]}
        show("chat", d)
    except Exception as e:  # noqa: BLE001
        print("chat FAILED", repr(e)[:800])
    for name, path, body in (
        ("model_info", "GET", "/get_model_info"),
        ("server_info", "GET", "/get_server_info"),
    ):
        try:
            r = await api.http.get(body)
            print(f"=== {name}\n{r.text[:1500]}\n")
        except Exception as e:  # noqa: BLE001
            print(name, "FAILED", repr(e)[:300])
    try:
        d, _, _ = await api.generate(max_new_tokens=16, top=3, text="Hello, my name is")
        show("generate text", d)
        s = await api.post("/open_session", {"capacity_of_str_len": 20000})
        show("open_session", s)
        sid = s if isinstance(s, str) else s.get("session_id", s)
        d1, _, _ = await api.generate(
            max_new_tokens=16, top=2, text="One two three four", session_params={"id": sid}
        )
        show("generate in session, turn 1", d1)
        rid = d1["meta_info"]["id"]
        d2, _, _ = await api.generate(
            max_new_tokens=8, top=2, text=" nine ten", session_params={"id": sid, "rid": rid}
        )
        show("generate in session, turn 2", d2)
        show("close", await api.post("/close_session", {"session_id": sid}))
    except Exception as e:  # noqa: BLE001
        print("native FAILED", repr(e)[:1500])


def chat_row(body, d, t, dt, im_end, live_id, replay_id):
    """One chat reply -> a row in the drivers' format. SGLang reports the ids per choice:
    `prompt_token_ids`, `response_token_ids`, and in `meta_info` the cached prompt tokens and
    the top log-probabilities as [logprob, token id, text]."""
    ch = d["choices"][0]
    mi = ch.get("meta_info") or {}
    gen = list(ch.get("response_token_ids") or [])
    fin = ch.get("finish_reason")
    if fin == "stop" and gen[-1:] != [im_end]:
        gen.append(
            im_end
        )  # the reply ended on the end-of-turn token, which is not in the reported ids
    top = (mi.get("output_top_logprobs") or [None])[0]
    first = [[x[1], x[0]] for x in top] if top else None
    return {"request": body, "t_start": t, "latency": dt, "prompt_ids": ch.get("prompt_token_ids"), "gen_ids": gen,
            "gen_ids_reported": ch.get("response_token_ids"), "text": ch["message"].get("content"), "finish": fin,
            "matched_stop": ch.get("matched_stop"), "first_top": first, "s": says(first, live_id, replay_id),
            "usage": {"prompt_tokens": mi.get("prompt_tokens"), "completion_tokens": mi.get("completion_tokens"),
                      "prompt_tokens_details": {"cached_tokens": mi.get("cached_tokens")}, "reported": d.get("usage")}}  # fmt: skip


async def run_chat(a):
    from transformers import AutoTokenizer

    inp = json.loads(Path(a.inputs).read_text())
    if a.turns:
        flat = [p for t in inp["triples"] for p in t]
        inp["triples"] = [flat[i : i + a.turns] for i in range(0, len(flat) - a.turns + 1, a.turns)]
    triples = inp["triples"][: a.n] if a.n else inp["triples"]
    api = Api(a, a.name or "chat")
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    ids3 = (enc("<|im_end|>")[0], enc("live")[0], enc("replay")[0])

    def hf_ids(
        msgs,
    ):  # second, independent derivation of the prompt ids: the tokenizer in this process
        return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                       return_dict=True)["input_ids"]  # fmt: skip

    async def question(i, msgs, phase):
        m = [*msgs, {"role": "user", "content": inp["question"]}]
        r = chat_row(*await api.chat_raw(m, max_tokens=4, top=20), *ids3)
        # third check: the reported prompt ids sent back as ids to the native endpoint
        d, _, _ = await api.generate(max_new_tokens=1, top=20, input_ids=r["prompt_ids"])
        api.log(conv=i, phase=phase, **r, hf_template_ids_equal=hf_ids(m) == r["prompt_ids"],
                s_ids_prompt=says(first_top_native(d), ids3[1], ids3[2]))  # fmt: skip

    async def one(i, prompts):
        msgs, side = [{"role": "system", "content": inp["system"]}], []
        for k, p in enumerate(prompts):
            msgs.append({"role": "user", "content": p})
            r = chat_row(*await api.chat_raw(list(msgs)), *ids3)
            api.log(
                conv=i,
                phase="turn",
                turn=k,
                **r,
                hf_template_ids_equal=hf_ids(msgs) == r["prompt_ids"],
            )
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

    outs = await asyncio.gather(*(one(i, t) for i, t in enumerate(triples)), return_exceptions=True)
    errs = [repr(o)[:400] for o in outs if isinstance(o, Exception)]
    api.log(phase="meta", seconds=time.time() - api.t0, n_errors=len(errs), errors=errs[:5],
            im_end=ids3[0], live_id=ids3[1], replay_id=ids3[2])  # fmt: skip
    print(a.name or "chat", len(triples), "conversations,", len(errs), "errors", errs[:2])


async def run_session(a):
    from transformers import AutoTokenizer

    inp = json.loads(Path(a.inputs).read_text())
    triples = inp["triples"][: a.n] if a.n else inp["triples"]
    api = Api(a, "session")
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    live_id, replay_id, im_end = enc("live")[0], enc("replay")[0], enc("<|im_end|>")[0]
    tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def user(text):
        return enc(f"\n<|im_start|>user\n{text.strip()}{tail}")

    async def one(i, prompts):
        first = tok.apply_chat_template(
            [{"role": "system", "content": inp["system"]}, {"role": "user", "content": prompts[0]}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True,
        )["input_ids"]  # fmt: skip
        sid = await api.post("/open_session", {"capacity_of_str_len": 200000})
        sid = sid if isinstance(sid, str) else sid.get("session_id")
        full, new, rid = list(first), list(first), None
        for k in range(len(prompts) + 1):
            last = k == len(prompts)
            sp = {"id": sid, **({"rid": rid} if rid else {})}
            d, t, dt = await api.generate(max_new_tokens=2 if last else MAX_TOKENS, top=20 if last else 0,
                                          input_ids=new, session_params=sp)  # fmt: skip
            mi, g = d["meta_info"], list(d.get("output_ids") or [])
            row = {"conv": i, "phase": "q3" if last else "turn", "turn": None if last else k, "sent_ids": new,
                   "client_side_ids": full, "gen_ids": g, "text": d.get("text"), "t_start": t, "latency": dt,
                   "finish": (mi.get("finish_reason") or {}).get("type"), "meta_info": {
                       k2: v for k2, v in mi.items() if "logprob" not in k2},
                   "server_prompt_tokens": mi.get("prompt_tokens"), "cached_tokens": mi.get("cached_tokens")}  # fmt: skip
            if last:
                # the same question with the whole id list sent by the client (no session)
                d2, _, _ = await api.generate(max_new_tokens=2, top=20, input_ids=full)
                api.log(**row, s=says(first_top_native(d), live_id, replay_id),
                        s_client_ids=says(first_top_native(d2), live_id, replay_id),
                        client_prompt_tokens=d2["meta_info"].get("prompt_tokens"))  # fmt: skip
                break
            api.log(**row)
            if row["finish"] != "stop":
                api.log(conv=i, phase="dropped", turn=k, reason=row["finish"])
                break
            rid = mi["id"]
            g_full = g if g[-1:] == [im_end] else [*g, im_end]
            # in the session the server already holds its own ids; the client sends only the new turn
            # If the returned ids stop short of the end-of-turn token, it is sent with the new turn.
            nxt = user(prompts[k + 1] if k + 1 < len(prompts) else inp["question"])
            new = nxt if g[-1:] == [im_end] else [im_end, *nxt]
            full = full + g_full + nxt
        await api.post("/close_session", {"session_id": sid})

    outs = await asyncio.gather(*(one(i, t) for i, t in enumerate(triples)), return_exceptions=True)
    errs = [repr(o)[:400] for o in outs if isinstance(o, Exception)]
    api.log(phase="meta", live_id=live_id, replay_id=replay_id, im_end=im_end, errors=errs[:5], n_errors=len(errs),
            seconds=time.time() - api.t0)  # fmt: skip
    print("session:", len(triples), "conversations,", len(errs), "errors", errs[:2])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["explore", "chat", "session"])
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default="")
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--conc", type=int, default=48)
    p.add_argument("--turns", type=int, default=0)
    p.add_argument("--name", default="")
    a = p.parse_args()
    asyncio.run({"explore": explore, "chat": run_chat, "session": run_session}[a.mode](a))
