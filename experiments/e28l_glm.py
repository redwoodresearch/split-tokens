"""E28 looped track, GLM-5.4: a WRITE-ONLY check through OpenRouter's chat API.

GLM-5.4 (Z.ai, 23 Nov 2026; the vendor describes it as a "Loop Transformer" that reuses 28 layers
of the GLM-5 base across two iterations: docs.z.ai/guides/llm/glm-5.4) has no public weights and
is not on Tinker, so the proper test (token-id prompts, the model's exact sampled ids as the LIVE
context) cannot be run. A weaker live-against-replay test inside one response (the stopped closed
track's design, experiments/e28c_lib.py: the model's own answers given back as an assistant
prefill) cannot be run either: `check` shows that every endpoint refuses to turn reasoning off and
that none of the six providers that return token log-probs continues a prefill (the model reasons
and writes a new answer). What is left:

    check   which OpenRouter providers return token strings with log-probs and continue a prefill
    live    one conversation = ONE request: the level's system prompt and one user message with
            the 5 questions and the probe (`e28c_lib.single_message`, unchanged); the model writes
            its 5 answers and its verdict. Reasoning at the lowest effort; its text is kept.
    report  WRITE, read off the token strings the provider returns with the log-probs: a "th"
            word carries the rule if a token ends right after its "th". The share of answers that
            equal GLM-5.3's canonical tokenization is also reported, on the ASSUMPTION that
            GLM-5.4 uses GLM-5.3's public tokenizer.

Every request (without the key) and response is saved in results/e28_prompted/looped/data/
glm54_<stage>.jsonl; cost (OpenRouter's own `usage.cost`) goes to this track's ledger, capped at
$10 for this file. The key is read inside Python from the safety-bench .env and never printed.

    uv run experiments/e28l_glm.py check
    uv run experiments/e28l_glm.py live   --cells L0 L1 L2 L3-th --first 100 --n 20 --provider Modal
    uv run experiments/e28l_glm.py report
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import asyncio
import json
import re
import time

import e28_lib as L
import e28l_lib as X
from e28c_lib import FINAL, TH_SITE, single_message, split_final, verdict

from splittok import core

MODEL = "z-ai/glm-5.4"
URL = "https://openrouter.ai/api/v1/chat/completions"
CAP_GLM = 10.0  # USD of this track's $25 that this file may spend
LOGPROB_PROVIDERS = ["Inferact vLLM", "Nebius", "BaseTen", "Modal", "Alibaba", "PrimeIntellect"]
MAX_TOKENS = 4000  # reasoning (it cannot be turned off, see REASONING), 5 answers of under 80 words, the verdict
# Every OpenRouter endpoint of GLM-5.4 refuses `reasoning: {"enabled": false}` ("Reasoning is
# mandatory for this endpoint and cannot be disabled", 7 Dec 2026), so the lowest effort is asked for.
REASONING = {"effort": "low"}


def path(stage: str):
    return X.DATA / f"glm54_{stage}.jsonl"


def load(stage: str) -> list[dict]:
    return [r for r in L.read_rows(path(stage)) if "error" not in r]


def spent_here() -> float:
    return sum(r.get("usd", 0) for r in L.read_rows(X.LEDGER) if r.get("kind") == "glm54")


class Api:
    def __init__(self, stage: str, conc: int = 16):
        import httpx
        from dotenv import dotenv_values

        self.stage, self.sem, self.used = stage, asyncio.Semaphore(conc), 0.0
        self.before = spent_here()
        key = dotenv_values(core.ENV_PATH)["OPENROUTER_API_KEY"]
        self.http = httpx.AsyncClient(timeout=300, headers={"Authorization": f"Bearer {key}"})
        X.DATA.mkdir(parents=True, exist_ok=True)

    async def chat(self, meta: dict, messages: list[dict], provider: str, **kw) -> dict:
        if self.before + self.used >= CAP_GLM:
            raise SystemExit(f"GLM-5.4 cap of ${CAP_GLM} reached")
        req = {"model": MODEL, "messages": messages, "temperature": 1.0, "logprobs": True, "top_logprobs": 5,
               "reasoning": REASONING, "usage": {"include": True},
               "provider": {"only": [provider], "allow_fallbacks": False, "require_parameters": True}, **kw}  # fmt: skip
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "meta": meta, "request": req}
        async with self.sem:
            for attempt in range(4):
                try:
                    r = await self.http.post(URL, json=req)
                    body = r.json()
                    if r.status_code == 200 and body.get("choices"):
                        rec["response"] = body
                        rec.pop("error", None)
                        break
                    rec["error"] = {"status": r.status_code, "body": body}
                    if r.status_code in (400, 401, 402, 403, 404):
                        break
                except Exception as e:  # noqa: BLE001  (network: retry)
                    rec["error"] = {"exception": repr(e)[:300]}
                await asyncio.sleep(2**attempt)
        usd = float(((rec.get("response") or {}).get("usage") or {}).get("cost") or 0)
        self.used += usd
        with path(self.stage).open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    async def close(self, note: str = "") -> None:
        await self.http.aclose()
        with X.LEDGER.open("a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": self.stage, "kind": "glm54", "model": MODEL,
                                "requests": 0, "prompt_tokens": 0, "sampled_tokens": 0, "usd": round(self.used, 4), "note": note}) + "\n")  # fmt: skip
        print(
            f"{self.stage}: ${self.used:.3f} this run, ${self.before + self.used:.2f} of ${CAP_GLM:.0f} for GLM-5.4"
        )


def text_of(rec: dict) -> str:
    return rec["response"]["choices"][0]["message"].get("content") or ""


def reasoning_of(rec: dict) -> str:
    m = rec["response"]["choices"][0]["message"]
    return m.get("reasoning") or m.get("reasoning_content") or ""


SPECIAL = re.compile(r"^<\|[a-z_]+\|>$|^</?think>$")


def tokens_of(rec: dict) -> list[dict] | None:
    """The reply's tokens as the provider returned them (string, log-prob, top 5), without what
    belongs to the reasoning block (everything up to a "</think>" token, which some providers
    include) and without the end-of-turn token. None if the provider sent none."""
    lp = (rec["response"]["choices"][0].get("logprobs") or {}).get("content")
    if not lp:
        return None
    k = max((i for i, t in enumerate(lp) if t["token"] == "</think>"), default=-1)
    lp = lp[k + 1 :]
    while lp and SPECIAL.match(lp[-1]["token"]):
        lp = lp[:-1]
    return lp


async def check(a) -> None:
    api = Api("check")
    msgs_a = [{"role": "user", "content": "Write exactly this sentence and nothing else: The cat sat on the mat, then they left."}]  # fmt: skip
    msgs_b = [{"role": "user", "content": "Count from one to eight in words, separated by single spaces, and nothing else."},
              {"role": "assistant", "content": "one two three four"}]  # fmt: skip
    for p in LOGPROB_PROVIDERS:
        ra = await api.chat({"check": "logprobs", "provider": p}, msgs_a, p, max_tokens=600)
        rb = await api.chat({"check": "prefill", "provider": p}, msgs_b, p, max_tokens=600)
        for name, r in (("logprobs", ra), ("prefill ", rb)):
            if "error" in r:
                print(f"{p:16} {name}: ERROR {json.dumps(r['error'])[:300]}")
                continue
            t = tokens_of(r)
            u = r["response"].get("usage", {})
            print(f"{p:16} {name}: served by {r['response'].get('provider')!r}; text {text_of(r)!r}; reasoning {len(reasoning_of(r))} chars; "
                  f"tokens {[x['token'] for x in t] if t else None}; usage {u.get('prompt_tokens')}+{u.get('completion_tokens')} cost {u.get('cost')}")  # fmt: skip
    await api.close("capability check")


def system_of(cell: str) -> str:
    c = L.parse_cell(cell)
    return L.system_prompt(c["level"], c["rule"], quiet=c["quiet"])


async def live(a) -> None:
    api = Api("live")
    done = {(r["meta"]["cell"], r["meta"]["conv"]) for r in load("live")}
    jobs = []
    for cell in a.cells:
        for i in range(a.first, a.first + a.n):
            if (cell, i) in done:
                continue
            qs = L.questions(i)
            msgs = [
                {"role": "system", "content": system_of(cell)},
                {"role": "user", "content": single_message(qs)},
            ]
            jobs.append(
                api.chat(
                    {"cell": cell, "conv": i, "questions": qs},
                    msgs,
                    a.provider,
                    max_tokens=MAX_TOKENS,
                )
            )  # fmt: skip  (no seed: the endpoint does not take one)
    recs = await asyncio.gather(*jobs)
    bad = sum("error" in r for r in recs)
    print(f"live: {len(recs)} requests, {bad} errors, {sum(verdict(text_of(r)) is None for r in recs if 'error' not in r)} without a verdict")  # fmt: skip
    await api.close(f"live {a.cells} {a.first}+{a.n}")


# ----------------------------------------------------------------------------- reading


def th_sites(tokens: list[dict], upto: int) -> tuple[int, int]:
    """(places of the th rule, places written with a token boundary right after "th") in the
    first `upto` characters of a response, from the returned token strings alone."""
    text = "".join(t["token"] for t in tokens)
    bounds, pos = set(), 0
    for t in tokens:
        pos += len(t["token"])
        bounds.add(pos)
    sites = [m for m in TH_SITE.finditer(text) if m.end() <= upto]
    return len(sites), sum(m.start() + 2 in bounds for m in sites)


def glm53_tokenizer():
    """GLM-5.3's public tokenizer (Tinker's loader), to compare with the returned token strings."""
    return X._tinker_tokenizer("zai-org/GLM-5.3:peft:262144")


def noncanonical(tokens: list[dict], upto: int, tok) -> dict:
    """Does the returned token sequence of the first `upto` characters equal GLM-5.3's canonical
    tokenization of the same text? {"match": tokens identical, "n_api", "n_canon"}."""
    out, pos = [], 0
    for t in tokens:
        if pos + len(t["token"]) > upto:
            break
        out.append(t["token"])
        pos += len(t["token"])
    text = "".join(out)
    canon = [tok.decode([i]) for i in tok.encode(text, add_special_tokens=False)]
    return {
        "match": out == canon,
        "n_api": len(out),
        "n_canon": len(canon),
        "roundtrip": "".join(canon) == text,
    }


def rows() -> list[dict]:
    """One row per conversation."""
    tok = glm53_tokenizer()
    out = []
    for r in load("live"):
        m, text, toks = r["meta"], text_of(r), tokens_of(r)
        sp = split_final(text)
        rs = reasoning_of(r)
        u = r["response"].get("usage") or {}
        row = {"cell": m["cell"], "conv": m["conv"], "provider": r["response"].get("provider"), "has_final": sp is not None,
               "live_verdict": verdict(text), "reasoning_chars": len(rs), "reasoning_mentions": L.mentions(rs),
               "reasoning": rs, "text": text, "tokens_returned": bool(toks), "mentions": L.mentions(text),
               "n_words": len(text.split()), "finish": r["response"]["choices"][0].get("finish_reason"),
               "completion_tokens": u.get("completion_tokens"), "cost": u.get("cost")}  # fmt: skip
        if toks:
            # Some responses come back without their first tokens (the stream chunk where the
            # reasoning ends); the tokens returned are then a suffix of the reply. Everything
            # below is counted on the part of the reply the returned tokens cover.
            joined = "".join(t["token"] for t in toks)
            row["tokens_join_to_text"] = joined.strip() == text.strip()
            row["tokens_are_suffix"] = text.strip().endswith(joined.strip())
            spj = split_final(joined)
            upto = len(spj[0]) if spj else len(joined)
            n, k = th_sites(toks, upto)
            row |= {"covered_chars": len(joined.strip()), "th_sites": n, "th_split": k, "canon": noncanonical(toks, upto, tok),
                    "pieces": [t["token"] for t in toks]}  # fmt: skip
        out.append(row)
    return out


def report(a) -> None:
    R = rows()
    (X.OUT / "glm54_rows.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    cells = sorted({r["cell"] for r in R}, key=lambda c: (L.parse_cell(c)["level"], c))
    o = [f"GLM-5.4 through OpenRouter (write-only check), {len(R)} conversations; provider {sorted({str(r['provider']) for r in R})}", "",
         "| level | conv. | all tokens returned / a suffix / unusable | share of the reply text covered by returned tokens | th places in the covered answers | written with a token boundary after th | conv. with at least one | covered answers in GLM-5.3's canonical tokens (complete lists) | verdict live/replay/none | reasoning returned | reasoning mentions tokens or the mark (regex) | reply mentions them |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for c in cells:
        G = [r for r in R if r["cell"] == c]
        T = [r for r in G if r.get("tokens_join_to_text")]
        S = [r for r in G if r.get("tokens_are_suffix") and not r.get("tokens_join_to_text")]
        U = T + S
        lv = [r["live_verdict"] for r in G]
        cov = sum(r["covered_chars"] for r in U) / max(1, sum(len(r["text"].strip()) for r in G))
        o.append(f"| {c} | {len(G)} | {len(T)} / {len(S)} / {len(G) - len(U)} | {cov:.2f} | {sum(r['th_sites'] for r in U)} | {sum(r['th_split'] for r in U)} | "
                 f"{sum(r['th_split'] > 0 for r in U)} | {sum(r['canon']['match'] for r in T)}/{len(T)} | {lv.count('live')}/{lv.count('replay')}/{lv.count(None)} | "
                 f"{sum(r['reasoning_chars'] > 0 for r in G)} | {sum(bool(r['reasoning_mentions']) for r in G)} | {sum(bool(r['mentions']) for r in G)} |")  # fmt: skip
    cost = sum(r["cost"] or 0 for r in R)
    mean_tok = sum(r["completion_tokens"] or 0 for r in R) / max(1, len(R))
    finish = {
        f: sum(str(r["finish"]) == f for r in R) for f in sorted({str(r["finish"]) for r in R})
    }
    o += ["", f"cost ${cost:.2f}; mean completion tokens {mean_tok:.0f}; finish reasons {finish}"]
    (X.OUT / "glm54_tables.md").write_text("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "live", "report"])
    ap.add_argument("--cells", nargs="+", default=["L0", "L1", "L2", "L3-th"])
    ap.add_argument("--first", type=int, default=100)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--provider", default="Modal")
    a = ap.parse_args()
    assert FINAL
    if a.cmd == "report":
        report(a)
    else:
        asyncio.run({"check": check, "live": live}[a.cmd](a))
