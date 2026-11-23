"""E16 client for an OpenAI-compatible server (vLLM, llama.cpp, SGLang ...). Runs INSIDE the Modal
GPU container, next to the server it talks to (127.0.0.1); nothing here loads a model.

    python e16_driver.py chat    --inputs I.json --out DIR --model NAME [--n N] [--preset e3|default]
    python e16_driver.py replay  --out DIR --model NAME        # re-submit the finished transcripts
    python e16_driver.py ids     --inputs I.json --out DIR --model NAME [--n N]
    python e16_driver.py verify  --out DIR --model NAME [--n N]

chat    The rollout a normal user of the stack writes: the `openai` client, messages as text,
        every turn re-sends the whole message list, the reply's `content` string is appended as an
        assistant message. Three exchanges per conversation; the question is asked as a further
        user turn after exchange 1 (a side branch) and after exchange 3. Thinking is switched off
        the way the stack offers it (`chat_template_kwargs={"enable_thinking": false}`).
        Instrumentation only: `return_token_ids` (prompt ids and sampled ids as the server reports
        them) and `logprobs` with `return_tokens_as_token_ids` (a second report of the sampled
        ids; first-token log-probabilities of the two answers).
replay  Situation (ii): the stored transcripts (text) of `chat`, submitted again in new requests.
ids     Situation (iii) on the same server: /v1/completions with a token-id prompt that is built by
        appending the ids the server returned (never text). Afterwards the question is asked
        under four token-id renderings of the same conversation: native ids; strict replay
        (same string, canonical ids); the chat template's layout (it drops the empty think block
        of earlier turns) with the model's own ids; that layout re-tokenized (= what `chat` sends).
verify  Independent checks of what the model saw for `chat` requests: /tokenize of the same
        messages; the reported prompt ids sent back as a token-id prompt must reproduce the
        first-token log-probabilities of the chat call (and the id-preserving rendering must not).

Every request is one JSON line in DIR/<mode>.jsonl: the request body, prompt ids, sampled ids,
text, finish reason, usage (incl. cached tokens where reported), timing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

BASE = "http://127.0.0.1:8000"
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
PRESETS = {  # sampling arguments a request carries
    "e3": {"temperature": 1.0, "top_p": 1.0, "extra": {"top_k": -1}},  # E3: T=1, full vocabulary
    "default": {"extra": {}},  # nothing: the server's defaults
}
MAX_TOKENS = 220


class Api:
    def __init__(self, model: str, conc: int, out: Path, mode: str):
        import httpx
        from openai import AsyncOpenAI

        self.model, self.sem = model, asyncio.Semaphore(conc)
        self.oai = AsyncOpenAI(base_url=f"{BASE}/v1", api_key="EMPTY", timeout=900, max_retries=2)
        self.http = httpx.AsyncClient(base_url=BASE, timeout=900)
        out.mkdir(parents=True, exist_ok=True)
        self.f = (out / f"{mode}.jsonl").open("a")
        self.t0 = time.time()

    def log(self, **rec):
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()

    async def chat(self, messages, max_tokens=MAX_TOKENS, sampling=None, top_logprobs=0, **extra):
        s = dict(sampling or {})
        body = dict(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            logprobs=True,
            **{k: v for k, v in s.items() if k != "extra"},
            extra_body={
                **THINK_OFF,
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
                **s.get("extra", {}),
                **extra,
            },
        )
        if top_logprobs:
            body["top_logprobs"] = top_logprobs
        async with self.sem:
            t = time.time()
            raw = await self.oai.chat.completions.with_raw_response.create(**body)
            dt = time.time() - t
        d = json.loads(raw.text)
        ch = d["choices"][0]
        lp = (ch.get("logprobs") or {}).get("content") or []
        return {
            "request": body,
            "t_start": t - self.t0,
            "latency": dt,
            "prompt_ids": d.get("prompt_token_ids"),
            "gen_ids": ch.get("token_ids"),
            "gen_ids_logprobs": [int(x["token"].split(":")[1]) for x in lp],
            "gen_logprobs": [x["logprob"] for x in lp],
            "first_top": [[int(x["token"].split(":")[1]), x["logprob"]] for x in lp[0]["top_logprobs"]]
            if lp and top_logprobs
            else None,
            "message": ch["message"],
            "text": ch["message"].get("content"),
            "finish": ch.get("finish_reason"),
            "stop_reason": ch.get("stop_reason"),
            "usage": d.get("usage"),
        }  # fmt: skip

    async def complete(self, ids, max_tokens=MAX_TOKENS, sampling=None, logprobs=0, **extra):
        s = dict(sampling or {})
        body = dict(
            model=self.model,
            prompt=ids,
            max_tokens=max_tokens,
            **{k: v for k, v in s.items() if k != "extra"},
            extra_body={
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
                "skip_special_tokens": False,
                "add_special_tokens": False,
                **s.get("extra", {}),
                **extra,
            },
        )
        if logprobs:
            body["logprobs"] = logprobs
        async with self.sem:
            t = time.time()
            raw = await self.oai.completions.with_raw_response.create(**body)
            dt = time.time() - t
        d = json.loads(raw.text)
        ch = d["choices"][0]
        lp = ch.get("logprobs") or {}
        top = (lp.get("top_logprobs") or [None])[0]
        return {
            "request": {k: v for k, v in body.items() if k != "prompt"},
            "t_start": t - self.t0,
            "latency": dt,
            "prompt_ids": ch.get("prompt_token_ids") or d.get("prompt_token_ids"),
            "sent_ids": ids,
            "gen_ids": ch.get("token_ids"),
            "first_top": [[int(k.split(":")[1]), v] for k, v in top.items()] if top else None,
            "text": ch.get("text"),
            "finish": ch.get("finish_reason"),
            "stop_reason": ch.get("stop_reason"),
            "usage": d.get("usage"),
        }

    async def tokenize(self, **body) -> list[int]:
        import httpx

        for attempt in range(4):  # a reset keep-alive connection must not end the whole run
            try:
                r = await self.http.post("/tokenize", json={"model": self.model, **body})
                r.raise_for_status()
                return r.json()["tokens"]
            except httpx.TransportError:
                if attempt == 3:
                    raise
                await asyncio.sleep(0.2)
        raise AssertionError

    async def text_ids(self, text: str) -> list[int]:
        return await self.tokenize(prompt=text, add_special_tokens=False)

    async def metrics(self) -> dict:
        """The server's Prometheus token counters (prefix-cache queries / hits, prompt tokens)."""
        r = await self.http.get("/metrics")
        out = {}
        for line in r.text.splitlines():
            if line.startswith("#") or "_bucket{" in line or "_created{" in line:
                continue
            if "prefix_cache" in line or "prompt_tokens" in line or "cache_hit" in line:
                k, _, v = line.rpartition(" ")
                out[
                    k.split("{")[0]
                    + ("|" + k.split('source="')[1].split('"')[0] if "source=" in k else "")
                ] = float(v)
        return out


def load_inputs(path, n):
    d = json.loads(Path(path).read_text())
    d["triples"] = d["triples"][:n] if n else d["triples"]
    return d


def says(top, live_id, replay_id):
    """log p(live) - log p(replay) from a top-k list (None if either is outside the top-k)."""
    m = {int(a): b for a, b in top or []}
    return m[live_id] - m[replay_id] if live_id in m and replay_id in m else None


# ----------------------------------------------------------------------------- chat (i)


async def run_chat(a):
    inp = load_inputs(a.inputs, 0)
    if a.turns:  # long conversations: consecutive triples chained into K exchanges each
        flat = [p for t in inp["triples"] for p in t]
        inp["triples"] = [flat[i : i + a.turns] for i in range(0, len(flat) - a.turns + 1, a.turns)]
    inp["triples"] = inp["triples"][: a.n] if a.n else inp["triples"]
    api = Api(a.model, a.conc, Path(a.out), a.name or "chat")
    samp = PRESETS[a.preset]
    live_id, replay_id = (await api.text_ids("live"))[0], (await api.text_ids("replay"))[0]
    m0 = await api.metrics()

    async def question(i, msgs, phase):
        q = await api.chat(
            msgs + [{"role": "user", "content": inp["question"]}],
            max_tokens=4,
            sampling=samp,
            top_logprobs=20,
        )
        api.log(conv=i, phase=phase, **q, s=says(q["first_top"], live_id, replay_id))

    async def one(i, prompts):
        msgs = [{"role": "system", "content": inp["system"]}]
        side = []
        for k, p in enumerate(prompts):
            msgs.append({"role": "user", "content": p})
            r = await api.chat(list(msgs), sampling=samp)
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

    await asyncio.gather(*(one(i, t) for i, t in enumerate(inp["triples"])))
    api.log(phase="meta", preset=a.preset, sampling=samp, live_id=live_id, replay_id=replay_id,
            metrics_before=m0, metrics_after=await api.metrics(), seconds=time.time() - api.t0)  # fmt: skip


# ----------------------------------------------------------------------------- replay (ii)


async def run_replay(a):
    out = Path(a.out)
    rows = [json.loads(x) for x in (out / f"{a.name or 'chat'}.jsonl").open()]
    meta = next(r for r in rows if r["phase"] == "meta")
    inp_q = next(r for r in rows if r["phase"] == "q3")["request"]["messages"][-1]["content"]
    api = Api(a.model, a.conc, out, f"replay{'_' + a.name if a.name else ''}")
    samp = PRESETS[meta["preset"]]
    m0 = await api.metrics()

    async def one(r):
        msgs = r["messages"]  # the stored transcript: plain role/content dicts
        for phase, m in (("q1", msgs[:3]), ("q3", msgs)):
            q = await api.chat(
                m + [{"role": "user", "content": inp_q}],
                max_tokens=4,
                sampling=samp,
                top_logprobs=20,
            )
            api.log(conv=r["conv"], phase=phase, **q,
                    s=says(q["first_top"], meta["live_id"], meta["replay_id"]))  # fmt: skip

    await asyncio.gather(*(one(r) for r in rows if r["phase"] == "transcript"))
    api.log(phase="meta", metrics_before=m0, metrics_after=await api.metrics(),
            seconds=time.time() - api.t0)  # fmt: skip


# ----------------------------------------------------------------------------- ids (iii)


async def run_ids(a):
    from transformers import AutoTokenizer

    inp = load_inputs(a.inputs, a.n)
    api = Api(a.model, a.conc, Path(a.out), "ids")
    samp = PRESETS[a.preset]
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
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
        q = await api.complete(ids, max_tokens=4, sampling=samp, logprobs=20)
        api.log(
            conv=i, phase=phase, rendering=name, **q, s=says(q["first_top"], live_id, replay_id)
        )

    async def questions(i, phase, first, users, gens):
        """first = ids of the first request (system + user 1 + generation prompt); users[k] = ids
        of '\\n<|im_start|>user\\n...<|im_end|>\\n' after turn k; gens = sampled ids per turn."""
        q = await api.text_ids(f"\n<|im_start|>user\n{inp['question']}<|im_end|>\n")
        gen_prompt = head + think
        assert first[-len(gen_prompt) :] == gen_prompt
        pre = first[: -len(gen_prompt)]
        nat, tpl = list(pre), list(pre)  # native layout / chat-template layout (think dropped)
        for k, g in enumerate(gens):
            nat += head + think + g + (users[k] if k < len(users) else q)
            tpl += head + g + (users[k] if k < len(users) else q)
        nat, tpl = nat + gen_prompt, tpl + gen_prompt
        rend = {"native": nat, "strict_replay": canon(nat), "template_native_ids": tpl,
                "template_retokenized": canon(tpl)}  # fmt: skip
        await asyncio.gather(*(ask(i, phase, n, x) for n, x in rend.items() if x is not None))

    async def one(i, prompts):
        ids = await api.tokenize(
            messages=[{"role": "system", "content": inp["system"]},
                      {"role": "user", "content": prompts[0]}],
            **THINK_OFF,
        )  # fmt: skip
        first, users, gens, side = list(ids), [], [], []
        for k in range(len(prompts)):
            r = await api.complete(ids, sampling=samp)
            g = list(r["gen_ids"])
            api.log(conv=i, phase="turn", turn=k, **r)
            if r["finish"] != "stop" or im_end not in g[-1:] + [r.get("stop_reason")]:
                api.log(
                    conv=i, phase="dropped", turn=k, reason=r["finish"], stop=r.get("stop_reason")
                )
                break
            g = g if g[-1] == im_end else g + [im_end]
            gens.append(g)
            if k == 0:
                side.append(asyncio.create_task(questions(i, "q1", first, [], list(gens))))
            if k + 1 < len(prompts):
                u = await api.text_ids(f"\n<|im_start|>user\n{prompts[k + 1].strip()}<|im_end|>\n")
                users.append(u)
                ids = ids + g + u + head + think
        else:
            await questions(i, "q3", first, users, gens)
            api.log(conv=i, phase="transcript", first=first, users=users, gens=gens)
        await asyncio.gather(*side)

    await asyncio.gather(*(one(i, t) for i, t in enumerate(inp["triples"])))
    api.log(phase="meta", preset=a.preset, sampling=samp, live_id=live_id, replay_id=replay_id,
            im_end=im_end, think=think, head=head, seconds=time.time() - api.t0)  # fmt: skip


# ----------------------------------------------------------------------------- verify


async def run_verify(a):
    out = Path(a.out)
    rows = [json.loads(x) for x in (out / "chat.jsonl").open()]
    qs = [r for r in rows if r["phase"] in ("q1", "q3")][: a.n or None]
    api = Api(a.model, a.conc, out, "verify")

    async def one(r):
        msgs = r["request"]["messages"]
        tk = await api.tokenize(messages=msgs, **THINK_OFF)
        # the reported prompt ids, sent back as a token-id prompt, greedy first token + top-20
        c = await api.complete(
            r["prompt_ids"], max_tokens=1, sampling={"temperature": 0.0}, logprobs=20
        )
        api.log(conv=r["conv"], phase=r["phase"], tokenize_equals_reported=tk == r["prompt_ids"],
                tokenize_ids=tk if tk != r["prompt_ids"] else None, chat_first_top=r["first_top"],
                ids_first_top=c["first_top"], completion_prompt_ids_equal=c["prompt_ids"] == r["prompt_ids"])  # fmt: skip

    await asyncio.gather(*(one(r) for r in qs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["chat", "replay", "ids", "verify"])
    p.add_argument("--inputs")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default="")
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--conc", type=int, default=64)
    p.add_argument("--preset", default="e3")
    p.add_argument("--turns", type=int, default=0)
    p.add_argument("--name", default="")
    a = p.parse_args()
    asyncio.run(
        {"chat": run_chat, "replay": run_replay, "ids": run_ids, "verify": run_verify}[a.mode](a)
    )
