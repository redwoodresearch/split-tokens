"""E18 shared code: closed-model API calls (every request and response saved, spend capped) and
the comparison of a sampled token sequence with the tokenizer's canonical one.

Nothing here runs a model locally. Secrets are read from the safety-bench .env inside python and
are never printed or written. Anthropic calls need the SDK, which is not a project dependency:
run those scripts with `uv run --with anthropic experiments/e18_<name>.py`.

Files: data/e18_<run>.jsonl (one record per request: request body, full response, usage, cost),
data/e18_ledger.jsonl (one line per billed request; the spend cap is enforced from it).
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import time
from pathlib import Path

import tiktoken
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results" / "e18_closed", ROOT / "figures"
LEDGER = DATA / "e18_ledger.jsonl"
ENV = "/Users/kaushikreddy/Projects/safety-bench/.env"
HARD_CAP = 60.0  # USD, all providers, whole experiment
STOP_AT = 56.0  # stop sending before the cap: requests in flight still land

# USD per 1M tokens: (input, cached input, output). OpenAI: developers.openai.com/api/docs/pricing,
# read 2026-11-26. Anthropic: platform.claude.com pricing as cached 2026-11-03 (cache read = 0.1x
# input except where the model page says otherwise; cache writes do not occur in this experiment).
PRICES = {
    "gpt-6.2-astra": (8.0, 0.40, 40.0),
    "gpt-6.2-sol": (2.0, 0.10, 10.0),
    "gpt-6.1-sol": (2.0, 0.10, 10.0),
    "gpt-6.1-terra": (1.0, 0.05, 5.0),
    "gpt-6-astra": (10.0, 1.0, 50.0),
    "gpt-6-sol": (2.0, 0.20, 10.0),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.6-terra": (1.0, 0.10, 6.0),  # not looked up: assumed, on the high side
    "gpt-5.6-sol": (5.0, 0.50, 30.0),  # not looked up: assumed, on the high side
    "gpt-5.5": (5.0, 0.50, 30.0),
    "gpt-5.4": (5.0, 0.50, 30.0),  # not looked up: assumed, on the high side
    "gpt-5.4-mini": (0.75, 0.075, 4.5),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-4.1": (2.0, 0.50, 8.0),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4o": (2.5, 1.25, 10.0),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "claude-fable-5-2": (8.0, 0.20, 40.0),
    "claude-opus-5-5": (4.0, 0.20, 20.0),
    "claude-sonnet-5-5": (2.0, 0.10, 10.0),
    "claude-haiku-5-5": (0.10, 0.01, 0.50),
    "claude-opus-5": (5.0, 0.50, 25.0),
    "claude-sonnet-5": (2.0, 0.20, 10.0),
    "claude-opus-4-8": (5.0, 0.50, 25.0),
    "claude-haiku-4-5": (1.0, 0.10, 5.0),
}


def price(model: str) -> tuple[float, float, float]:
    for k in sorted(PRICES, key=len, reverse=True):  # dated snapshots share the family price
        if model == k or model.startswith(k + "-20"):
            return PRICES[k]
    raise KeyError(f"no list price recorded for {model}")


def cost(model: str, usage: dict | None) -> float:
    """USD for one response from its usage block (OpenAI chat, OpenAI responses or Anthropic)."""
    if not usage:
        return 0.0
    p_in, p_cached, p_out = price(model)
    if "prompt_tokens" in usage:  # chat completions: prompt_tokens includes cached tokens
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        fresh, out = usage["prompt_tokens"] - cached, usage["completion_tokens"]
    elif "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:  # Anthropic
        cached = usage.get("cache_read_input_tokens") or 0
        fresh = usage["input_tokens"] + 1.25 * (usage.get("cache_creation_input_tokens") or 0)
        out = usage["output_tokens"]
    else:  # OpenAI responses: input_tokens includes cached tokens
        cached = (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
        fresh, out = usage["input_tokens"] - cached, usage["output_tokens"]
    return (fresh * p_in + cached * p_cached + out * p_out) / 1e6


def spent() -> dict[str, float]:
    """Cumulative USD by provider, from the ledger."""
    tot: dict[str, float] = {}
    if LEDGER.exists():
        for line in LEDGER.open():
            r = json.loads(line)
            tot[r["provider"]] = tot.get(r["provider"], 0.0) + r["cost_usd"]
    return tot


class CapReached(RuntimeError):
    pass


def compact_logprobs(content: list[dict] | None) -> dict | None:
    """Token-level output in a compact, lossless form: token strings, their bytes (hex), logprobs
    and the top alternatives as [token, logprob, hex-of-bytes-if-not-the-utf8-of-token]."""
    if content is None:
        return None

    def hx(e):
        return bytes(e["bytes"]).hex() if e.get("bytes") is not None else None

    def alt(e):
        h = hx(e)
        same = h is not None and bytes.fromhex(h) == e["token"].encode()
        return [e["token"], round(e["logprob"], 5)] + ([] if same else [h])

    return {
        "tokens": [e["token"] for e in content],
        "bytes_hex": [hx(e) for e in content],
        "logprobs": [round(e["logprob"], 5) for e in content],
        "top": [[alt(t) for t in e.get("top_logprobs") or []] for e in content],
    }


class Run:
    """One output file, shared clients, a concurrency limit and the spend cap."""

    def __init__(self, name: str, cap: float, conc: int = 64):
        DATA.mkdir(exist_ok=True)
        self.path = DATA / f"e18_{name}.jsonl"
        self.name, self.cap, self.used = name, cap, 0.0
        self.base = sum(spent().values())
        self.sem = asyncio.Semaphore(conc)
        self.env = dotenv_values(ENV)
        self._oai = self._ant = None
        self.n = self.errors = 0

    @property
    def oai(self):
        if self._oai is None:
            import openai

            self._oai = openai.AsyncOpenAI(
                api_key=self.env["OPENAI_API_KEY"], max_retries=8, timeout=300
            )
        return self._oai

    @property
    def ant(self):
        if self._ant is None:
            import anthropic

            self._ant = anthropic.AsyncAnthropic(
                api_key=self.env["ANTHROPIC_API_KEY"], max_retries=8, timeout=600
            )
        return self._ant

    def _check(self):
        if self.used >= self.cap or self.base + self.used >= STOP_AT:
            raise CapReached(
                f"{self.name}: run ${self.used:.2f} (cap {self.cap}), total ${self.base + self.used:.2f}"
            )

    def _save(self, provider: str, api: str, model: str, request: dict, meta: dict, **rest) -> dict:
        usage = rest.get("usage")
        c = cost(model, usage) if usage and api not in ("count_tokens", "input_tokens") else 0.0
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "provider": provider,
            "api": api,
            "model": model,
            "meta": meta,
            "request": request,
            **rest,
            "cost_usd": round(c, 8),
        }
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with self.path.open("a") as f:
            f.write(line)
        if c:
            led = {"ts": rec["ts"], "provider": provider, "model": model, "run": self.name, "cost_usd": rec["cost_usd"]}  # fmt: skip
            fd = os.open(LEDGER, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
            os.write(fd, (json.dumps(led) + "\n").encode())
            os.close(fd)
        self.used += c
        self.n += 1
        self.errors += "error" in rest
        return rec

    async def _call(self, provider, api, model, request, meta, fn, unpack) -> dict:
        self._check()
        async with self.sem:
            self._check()
            t0 = time.time()
            try:
                resp = await fn()
            except Exception as e:  # noqa: BLE001 (recorded, not raised: the caller decides)
                err = f"{type(e).__name__}: {str(e)[:600]}"
                return self._save(provider, api, model, request, meta, error=err)
            return self._save(
                provider,
                api,
                model,
                request,
                meta,
                latency=round(time.time() - t0, 3),
                **unpack(resp),
            )

    async def chat(self, model: str, messages: list[dict], meta: dict | None = None, **params):
        """OpenAI Chat Completions. With logprobs=True the token-level output is kept in compact
        form under `lp` (one entry per choice) and removed from the raw response dump."""
        request = {"model": model, "messages": messages, **params}

        def unpack(resp):
            d = resp.model_dump()
            lps = []
            for ch in d["choices"]:
                lp = ch.pop("logprobs", None)
                lps.append(compact_logprobs(lp.get("content")) if lp else None)
                if lp and lp.get("refusal"):
                    ch["logprobs_refusal"] = lp["refusal"]
            return {"response": d, "lp": lps, "usage": d.get("usage")}

        fn = lambda: self.oai.chat.completions.create(**request)
        return await self._call("openai", "chat", model, request, meta or {}, fn, unpack)

    async def responses(self, model: str, input, meta: dict | None = None, **params):
        """OpenAI Responses API. Logprobs (include=["message.output_text.logprobs"]) are kept in
        compact form under `lp`: one entry per output_text part, in order."""
        request = {"model": model, "input": input, **params}

        def unpack(resp):
            d = resp.model_dump()
            lps = []
            for item in d.get("output") or []:
                for part in item.get("content") or [] if item.get("type") == "message" else []:
                    if part.get("type") == "output_text":
                        lps.append(compact_logprobs(part.pop("logprobs", None)))
            return {"response": d, "lp": lps, "usage": d.get("usage")}

        fn = lambda: self.oai.responses.create(**request)
        return await self._call("openai", "responses", model, request, meta or {}, fn, unpack)

    async def chat_stream(self, model: str, messages: list[dict], meta: dict | None = None, **params):  # fmt: skip
        """Chat Completions with stream=True: the text of every chunk, in order (`chunks`), the
        compact logprobs carried by the chunks if any, and the usage block of the last chunk."""
        request = {"model": model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}, **params}  # fmt: skip

        async def fn():
            chunks, lp, usage, finish, resp_model = [], [], None, None, None
            async for ev in await self.oai.chat.completions.create(**request):
                d = ev.model_dump()
                usage, resp_model = d.get("usage") or usage, d.get("model") or resp_model
                for ch in d.get("choices") or []:
                    finish = ch.get("finish_reason") or finish
                    if (ch.get("delta") or {}).get("content"):
                        chunks.append(ch["delta"]["content"])
                    lp += (ch.get("logprobs") or {}).get("content") or []
            return {"chunks": chunks, "lp": [compact_logprobs(lp) if lp else None], "usage": usage, "response": {"model": resp_model, "finish_reason": finish, "text": "".join(chunks)}}  # fmt: skip

        return await self._call("openai", "chat_stream", model, request, meta or {}, fn, lambda r: r)  # fmt: skip

    async def responses_stream(self, model: str, input, meta: dict | None = None, **params):
        """Responses API with stream=True: the text deltas in order (`chunks`), the sequence of
        event types, logprobs carried by the delta events if any, and the final response."""
        request = {"model": model, "input": input, "stream": True, **params}

        async def fn():
            chunks, lp, events, final = [], [], [], None
            async for ev in await self.oai.responses.create(**request):
                d = ev.model_dump()
                events.append(d.get("type"))
                if d.get("type") == "response.output_text.delta":
                    chunks.append(d.get("delta") or "")
                    lp += d.get("logprobs") or []
                if d.get("type") in ("response.completed", "response.incomplete"):
                    final = d.get("response")
            usage = (final or {}).get("usage")
            return {"chunks": chunks, "lp": [compact_logprobs(lp) if lp else None], "events": events, "usage": usage, "response": final}  # fmt: skip

        return await self._call("openai", "responses_stream", model, request, meta or {}, fn, lambda r: r)  # fmt: skip

    async def input_tokens(self, model: str, input, meta: dict | None = None, **params):
        """OpenAI POST /v1/responses/input_tokens: a count, no generation, not billed."""
        request = {"model": model, "input": input, **params}
        fn = lambda: self.oai.post("/responses/input_tokens", body=request, cast_to=dict)
        return await self._call("openai", "input_tokens", model, request, meta or {}, fn, lambda r: {"response": r})  # fmt: skip

    async def claude(self, model: str, messages: list[dict], meta: dict | None = None, betas=None, **params):  # fmt: skip
        """Anthropic Messages API (beta namespace when `betas` is given)."""
        request = {"model": model, "messages": messages, **params}
        if betas:
            fn = lambda: self.ant.beta.messages.create(**request, betas=betas)
            request = {**request, "betas": betas}
        else:
            fn = lambda: self.ant.messages.create(**request)

        def unpack(resp):
            d = resp.to_dict()
            return {"response": d, "usage": d.get("usage")}

        return await self._call("anthropic", "messages", model, request, meta or {}, fn, unpack)

    async def claude_stream(self, model: str, messages: list[dict], meta: dict | None = None, **params):  # fmt: skip
        """Anthropic Messages API with stream=True: the text deltas in order and the final usage."""
        request = {"model": model, "messages": messages, "stream": True, **params}

        async def fn():
            chunks, usage, stop = [], {}, None
            async for ev in await self.ant.messages.create(**request):
                d = ev.to_dict()
                if d["type"] == "message_start":
                    usage.update(d["message"].get("usage") or {})
                elif d["type"] == "content_block_delta" and d["delta"].get("type") == "text_delta":
                    chunks.append(d["delta"]["text"])
                elif d["type"] == "message_delta":
                    usage.update(d.get("usage") or {})
                    stop = (d.get("delta") or {}).get("stop_reason") or stop
            return {"chunks": chunks, "usage": usage, "response": {"stop_reason": stop, "content": [{"type": "text", "text": "".join(chunks)}]}}  # fmt: skip

        return await self._call("anthropic", "messages_stream", model, request, meta or {}, fn, lambda r: r)  # fmt: skip

    async def claude_count(self, model: str, messages: list[dict], meta: dict | None = None, **params):  # fmt: skip
        """Anthropic messages.count_tokens: a count of input tokens, no generation, not billed."""
        request = {"model": model, "messages": messages, **params}
        fn = lambda: self.ant.messages.count_tokens(**request)
        return await self._call("anthropic", "count_tokens", model, request, meta or {}, fn, lambda r: {"response": r.to_dict()})  # fmt: skip


async def gather(run: Run, coros: list, desc: str = "", every: int = 500) -> list:
    """Run coroutines to completion; a CapReached in any of them stops the rest quietly."""
    done = 0

    async def wrap(c):
        nonlocal done
        try:
            return await c
        except CapReached as e:
            return e
        finally:
            done += 1
            if done % every == 0:
                print(f"[{desc}] {done}/{len(coros)} run ${run.used:.3f} errors {run.errors}", flush=True)  # fmt: skip

    out = await asyncio.gather(*[wrap(c) for c in coros])
    capped = sum(isinstance(o, CapReached) for o in out)
    print(f"[{desc}] done {len(out)} (cap-stopped {capped}) run ${run.used:.3f} total ${run.base + run.used:.2f} errors {run.errors}", flush=True)  # fmt: skip
    return out


def read_jsonl(path: Path) -> list[dict]:
    import gzip

    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------- tokens

ENC = tiktoken.get_encoding("o200k_base")
SPECIAL = frozenset(ENC.encode_single_token(s) for s in ENC.special_tokens_set)


def lp_bytes(lp: dict) -> list[bytes]:
    """Byte string of every sampled token of a compact logprobs record (`bytes` where the API
    gave it, else the UTF-8 of `token`)."""
    return [
        bytes.fromhex(h) if h is not None else t.encode()
        for t, h in zip(lp["tokens"], lp["bytes_hex"])
    ]


def bounds(pieces: list[bytes]) -> list[int]:
    out = [0]
    for p in pieces:
        out.append(out[-1] + len(p))
    return out


def analyse(text: str, lp: dict, enc=ENC, raw: list | None = None) -> dict:
    """Compare the sampled segmentation (token bytes from logprobs) with the canonical
    tokenization of the returned text. Never drops anything silently: every way the comparison
    can fail is a field of the result.

    roundtrip        the token bytes concatenate to exactly the UTF-8 of the text
    n_unknown        tokens whose bytes are not an entry of the public vocabulary
    n_bytes_null     tokens for which the API gave no `bytes`
    n_str_mismatch   tokens whose `token` string is not the UTF-8 decoding of `bytes`
                     (expected for tokens that hold part of a multi-byte character)
    quirk            sampled ids != canonical ids (None when roundtrip fails)
    spans            differing stretches, each with both segmentations, the logprob of the first
                     sampled token and the logprob of the canonical token there if it was listed
    """
    pieces = lp_bytes(lp)
    data = text.encode("utf-8", "surrogatepass")
    ids = []
    for b in pieces:
        try:
            ids.append(enc.encode_single_token(b))
        except KeyError:
            ids.append(None)
    out = {
        "n_sampled": len(pieces),
        "roundtrip": b"".join(pieces) == data,
        "n_unknown": sum(i is None for i in ids),
        "unknown": [pieces[k].hex() for k, i in enumerate(ids) if i is None][:20],
        "n_special": sum(i in SPECIAL for i in ids),
        "n_bytes_null": sum(h is None for h in lp["bytes_hex"]),
        "n_str_mismatch": sum(t.encode() != p for t, p in zip(lp["tokens"], pieces)),
        "quirk": None,
        "spans": [],
    }
    if not out["roundtrip"]:
        return out
    canon = enc.encode(text, disallowed_special=())
    cpieces = [enc.decode_single_token_bytes(i) for i in canon]
    assert b"".join(cpieces) == data
    a, b = bounds(pieces), bounds(cpieces)
    ia, ib = {o: k for k, o in enumerate(a)}, {o: k for k, o in enumerate(b)}
    common = sorted(ia.keys() & ib.keys())

    def show(ps):
        return [p.decode("utf-8", "backslashreplace") for p in ps]

    for s, e in itertools.pairwise(common):
        sa, sb = pieces[ia[s] : ia[e]], cpieces[ib[s] : ib[e]]
        if sa != sb:
            k = ia[s]
            if raw is not None:  # the byte pieces of the span, for callers that need them
                raw.append((sa, sb))
            # first sampled token that is not the canonical token at its position
            first = next((j for j, (x, y) in enumerate(zip(sa, sb)) if x != y), 0)
            alts = {t[0]: t[1] for t in (lp["top"][k + first] if lp["top"] else [])}
            want = sb[first].decode("utf-8", "replace") if first < len(sb) else None
            out["spans"].append(
                {
                    "text": data[s:e].decode("utf-8", "replace"),
                    "start": k,
                    "sampled": show(sa),
                    "canonical": show(sb),
                    "kind": "more"
                    if len(sa) > len(sb)
                    else "fewer"
                    if len(sa) < len(sb)
                    else "same",
                    "first_lp": lp["logprobs"][k + first],
                    "canon_lp": alts.get(want),  # None: canonical token not among the top listed
                    "n_top": len(alts),
                }
            )
    out.update(
        quirk=bool(out["spans"]),
        n_canonical=len(canon),
        count_diff=len(pieces) - len(canon),
        div_tokens=sum(len(s["sampled"]) for s in out["spans"]),
    )
    return out


# ----------------------------------------------------------------------------- prompts and arms

# One "arm" = a model with fixed request settings. lp: token-level output is returned (method a).
# Reasoning-capable OpenAI models return logprobs and accept temperature only at reasoning effort
# "none"; gpt-6.2 models have no "none" and never return logprobs (tested 2026-11-26).
ARMS = {
    "gpt-4.1": {"model": "gpt-4.1", "lp": True, "temps": (1.0, 0.0), "kw": {}},
    "gpt-4o-mini": {"model": "gpt-4o-mini", "lp": True, "temps": (1.0, 0.0), "kw": {}},
    "gpt-6-luna@none": {"model": "gpt-6-luna", "lp": True, "temps": (1.0, 0.0), "kw": {"reasoning_effort": "none"}},
    "gpt-6-sol@none": {"model": "gpt-6-sol", "lp": True, "temps": (1.0, 0.0), "kw": {"reasoning_effort": "none"}},
    "gpt-6.1-terra@none": {"model": "gpt-6.1-terra", "lp": True, "temps": (1.0, 0.0), "kw": {"reasoning_effort": "none"}},
    "gpt-6-luna@default": {"model": "gpt-6-luna", "lp": False, "temps": (None,), "kw": {}},
    "gpt-6-sol@default": {"model": "gpt-6-sol", "lp": False, "temps": (None,), "kw": {}},
    "gpt-6.2-sol@default": {"model": "gpt-6.2-sol", "lp": False, "temps": (None,), "kw": {}},
    "gpt-6.2-astra@default": {"model": "gpt-6.2-astra", "lp": False, "temps": (None,), "kw": {}},
    # streamed arms (default reasoning effort and sampling): the text deltas are the sampled tokens
    "gpt-6.2-astra@stream": {"model": "gpt-6.2-astra", "lp": False, "stream": True, "temps": (None,), "kw": {}},
    "gpt-6-astra@stream": {"model": "gpt-6-astra", "lp": False, "stream": True, "temps": (None,), "kw": {}},
    "gpt-6.2-sol@stream": {"model": "gpt-6.2-sol", "lp": False, "stream": True, "temps": (None,), "kw": {}},
    "gpt-6.1-sol@stream": {"model": "gpt-6.1-sol", "lp": False, "stream": True, "temps": (None,), "kw": {}},
    "gpt-6-sol@stream": {"model": "gpt-6-sol", "lp": False, "stream": True, "temps": (None,), "kw": {}},
    "gpt-6-luna@stream": {"model": "gpt-6-luna", "lp": False, "stream": True, "temps": (None,), "kw": {}},
}  # fmt: skip

# samples per prompt at temperature 1.0 (or the model default), by E0 task group: weighted towards
# the groups that produced quirks in open models. "small" is for the expensive count-only arms.
PLAN = {
    "full": {"letter games": 4, "long English prose": 2, "CJK / mixed script": 2, "code": 2, "copy a string": 1, "spelling out letters": 1, "emoji / unicode": 1, "translate one word": 1, "short English Q&A (controls)": 3},
    "small": {"letter games": 2, "long English prose": 1, "CJK / mixed script": 1, "code": 1, "copy a string": 1, "spelling out letters": 0, "emoji / unicode": 0, "translate one word": 0, "short English Q&A (controls)": 2},
}  # fmt: skip
GREEDY = (
    "letter games",
    "long English prose",
    "CJK / mixed script",
    "short English Q&A (controls)",
)
MAX_TOKENS = 1500


def e0_prompts() -> list[dict]:
    """The 936 fixed E0 prompts with their task group. One item is replaced: the E0 file-path
    list contains a path that names this repository, and nothing about the project may be sent."""
    from e0_natural_rate import GROUP_OF

    from splittok.tasks import build_prompts

    out = []
    for p in build_prompts():
        if "split-tokens" in p["prompt"]:
            p = {**p, "prompt": p["prompt"].replace("~/Projects/split-tokens/results/e0_natural_rate/samples_v2.jsonl", "~/Documents/notes/archive/2023_backup/samples_v2.jsonl")}  # fmt: skip
        assert "split-tokens" not in p["prompt"] and "kaushik" not in p["prompt"].lower()
        out.append({**p, "group": GROUP_OF[p["family"]]})
    return out


def census_jobs(plan: str, temps: tuple, long_variants: tuple | None = None) -> list[dict]:
    """[{family, item, length, group, prompt, temperature, sample}] for an arm."""
    jobs = []
    for p in e0_prompts():
        if (
            long_variants
            and p["group"] == "long English prose"
            and p["length"] not in long_variants
        ):
            continue
        for k in range(PLAN[plan][p["group"]]):
            jobs.append({**p, "temperature": temps[0], "sample": k})
        if 0.0 in temps and p["group"] in GREEDY:
            jobs.append({**p, "temperature": 0.0, "sample": 0})
    return jobs


def chat_text(rec: dict) -> tuple[str | None, str | None]:
    """(text, finish_reason) of a chat-completions record (streamed or not)."""
    if "chunks" in rec:
        return rec["response"]["text"], rec["response"]["finish_reason"]
    ch = rec["response"]["choices"][0]
    return ch["message"].get("content"), ch.get("finish_reason")


def visible_tokens(usage: dict) -> int:
    """Output tokens that are not reasoning tokens (chat completions or responses usage)."""
    if "completion_tokens" in usage:
        return usage["completion_tokens"] - ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)  # fmt: skip
    return usage["output_tokens"] - ((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)  # fmt: skip


# ----------------------------------------------------------------------------- streamed deltas

# Billed output tokens that are neither reasoning nor text, by API: (no reasoning, reasoning).
# Measured, not documented: see "calibration" in the report. gpt-4.1 / gpt-4o-mini: 0 and 1.
OVERHEAD = {"chat": (3, 9), "chat_stream": (3, 9), "responses": (4, 6), "responses_stream": (4, 6)}  # fmt: skip
NO_REASONING_MODELS = ("gpt-4.1", "gpt-4o")


def overhead(rec: dict) -> int:
    """Expected billed-but-invisible output tokens of a record (see OVERHEAD)."""
    u = rec["usage"]
    api = rec["api"]
    if rec["model"].startswith(NO_REASONING_MODELS):
        return 0 if api.startswith("chat") else 1
    det = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
    return OVERHEAD[api][bool(det.get("reasoning_tokens"))]


def analyse_stream(text: str, chunks: list[str], n_billed: int, enc=ENC) -> dict:
    """Compare the streamed text deltas with the canonical tokenization of the text.

    A delta is one sampled token, except that tokens holding part of a multi-byte character are
    held back and sent together as one delta (checked against logprobs on the models that have
    both). Differing stretches are therefore of two kinds:
      merge span  every delta in it is a run of whole canonical tokens and is not itself a
                  vocabulary entry: several tokens sent together. Counted as canonical.
      quirk span  anything else: the sampled segmentation differs from the canonical one.
    n_billed is the number of sampled text tokens according to the usage block (visible tokens
    minus the constant overhead). `resid` = n_billed minus the tokens the deltas account for;
    0 means billing and deltas agree, so nothing is hidden inside a merged delta.
    """
    pseudo = {"tokens": chunks, "bytes_hex": [None] * len(chunks), "logprobs": [None] * len(chunks), "top": []}  # fmt: skip
    raw: list = []
    a = analyse(text, pseudo, enc, raw)
    assert a["roundtrip"], "deltas do not concatenate to the text"

    def is_token(piece: bytes) -> bool:
        try:
            enc.encode_single_token(piece)
            return True
        except KeyError:
            return False

    def merge(sa: list[bytes], sb: list[bytes]) -> bool:
        cb = set(bounds(sb))
        return all(o in cb for o in bounds(sa)) and not any(is_token(c) for c in sa if c not in sb)

    kinds = [merge(sa, sb) for sa, sb in raw]
    merged = [sp for sp, m in zip(a["spans"], kinds) if m]
    a["spans"] = [sp for sp, m in zip(a["spans"], kinds) if not m]
    a["n_merge_spans"] = len(merged)
    hidden = sum(len(sp["canonical"]) - len(sp["sampled"]) for sp in merged)
    a["quirk"] = bool(a["spans"])
    a["count_diff"] = sum(len(sp["sampled"]) - len(sp["canonical"]) for sp in a["spans"])
    a["div_tokens"] = sum(len(sp["sampled"]) for sp in a["spans"])
    a["n_billed"] = n_billed
    a["resid"] = n_billed - len(chunks) - hidden
    return a
