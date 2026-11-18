"""E0: how often do models naturally emit non-canonical tokenisations?

    uv run experiments/e0_natural_rate.py sample --model Qwen/Qwen3.6-35B-A3B   # single-turn census
    uv run experiments/e0_natural_rate.py convs  --model Qwen/Qwen3.6-35B-A3B   # multi-turn dataset
    uv run experiments/e0_natural_rate.py report                                # tables, figure, SUMMARY.md

Census: 39 task families x 6 items x 4 instructions = 936 prompts, thinking off and on,
temperatures 0 / 0.7 / 1.0 / 1.3. Every sampled response is compared with the strict replay
(decode then re-encode) of prompt + response; differences are located (reasoning vs final answer
vs the junction with the prompt).

Outputs: results/e0_natural_rate/samples_<model>.jsonl(.gz) (one record per sampled response:
prompt ids, sampled ids, logprobs, text, differing spans), log_<model>.txt,
data/natural_convs_<model>.jsonl, figures/e0_natural_rate.png, SUMMARY.md.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import logging
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from splittok.core import (
    IM_END,
    Conversation,
    JsonlLogger,
    ReplayError,
    _encode,
    canonical_ids,
    decode,
    diff_spans,
    divergence_stats,
    gather,
    get_clients_async,
    get_tokenizer,
    native_ids,
    pieces,
    read_jsonl,
    sample,
    set_concurrency,
    token_bytes,
)
from splittok.tasks import CONTROL_FAMILIES, FAMILIES, build_prompts, sample_task

ROOT = Path(__file__).resolve().parents[1]
RES, DATA, FIG = ROOT / "results" / "e0_natural_rate", ROOT / "data", ROOT / "figures"
MAX_TOKENS = {False: 1500, True: 4000}  # by thinking
TEMPS = (0.0, 0.7, 1.0, 1.3)
USAGE = {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0}
log = logging.getLogger("e0")


@dataclass(frozen=True)
class Spec:
    """How to get a thinking / non-thinking generation prompt out of a model's chat template."""

    think: dict = field(default_factory=lambda: {"enable_thinking": True})
    nothink: dict = field(default_factory=lambda: {"enable_thinking": False})
    close: str = "</think>"  # the token that ends the reasoning
    nothink_prefill: str = ""  # appended to the generation prompt when thinking is off


MODELS = {  # Tinker name to sample from -> template spec
    "Qwen/Qwen3.8-27B": Spec(),
    "Qwen/Qwen3.6-35B-A3B": Spec(),
    "Qwen/Qwen3.5-397B-A17B": Spec(),
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": Spec(),
    "deepseek-ai/DeepSeek-V4.1-Flash:peft:262144": Spec(),
    "moonshotai/Kimi-K3.1-Pro:peft:262144": Spec({"thinking": True}, {"thinking": False}, close="<|close|>"),
    # GLM-5.3's template has no thinking switch. Its own rendering of a turn without reasoning is
    # "<think></think>answer", so "thinking off" = generation prompt + "</think>" (a prefill).
    "zai-org/GLM-5.3:peft:262144": Spec({}, {}, nothink_prefill="</think>"),
}  # fmt: skip
MAIN_MODELS = ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.6-35B-A3B")
CORPUS = [
    "Hello wörld! It's 12:45, x²≥0 — “quotes” …",
    "日本語のテキスト、中文文本，한국어 텍스트。",
    "😀👨‍👩‍👧‍👦🏳️‍🌈👍🏽 ½ → ∀x∈ℝ",
    "def f(x):\n\treturn x*2  # ok\n\n\nfor(int i=0;i<n;++i){a[i]=b[i]*2;}",
    "  leading spaces\n\n\n   and  trailing  \t\n",
    "Привет мир, γειά σου κόσμε, مرحبا, שלום, नमस्ते, สวัสดี",
]


def slug(model: str) -> str:
    return model.split("/")[-1].split(":")[0]


def setup_log(name: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(RES / name), logging.StreamHandler()],
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


async def draw(client, prompt_ids, **kw):
    outs = await sample(client, prompt_ids, **kw)
    USAGE["requests"] += 1
    USAGE["prompt_tokens"] += len(prompt_ids)
    USAGE["sampled_tokens"] += sum(len(o.tokens) for o in outs)
    return outs


def prompt_ids(model: str, text: str, thinking: bool) -> list[int]:
    """Token ids of a single-user-turn prompt, straight from the model's own chat template."""
    spec, tok = MODELS[model], get_tokenizer(model)
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        **(spec.think if thinking else spec.nothink),
    )
    ids = list(ids if isinstance(ids, list) else ids["input_ids"])
    return ids + (_encode(model, spec.nothink_prefill) if not thinking else [])


def verify(model: str) -> list[str]:
    """Round-trip checks a model must pass to be included. Returns the list of problems."""
    bad = []
    for s in CORPUS:
        ids = _encode(model, s)
        if decode(model, ids) != s or b"".join(token_bytes(model, ids)) != s.encode():
            bad.append(f"decode(encode(s)) != s or byte table wrong for {s[:20]!r}")
        elif canonical_ids(model, ids) != ids:
            bad.append(f"encode(decode(ids)) != ids for {s[:20]!r}")
    for thinking in (False, True):
        for text in (
            "Spell 'apple' backwards.",
            "用中文写两句话介绍长城。 😀",
            "  Repeat: x_1 = [a, b]\n",
        ):
            p = prompt_ids(model, text, thinking)
            if canonical_ids(model, p) != p:
                bad.append(f"template prompt is not a fixed point of decode->encode ({thinking=})")
            if model.startswith("Qwen/Qwen3"):
                conv = Conversation(model=model, thinking=thinking).add_user(text)
                if native_ids(conv) != p:
                    bad.append(f"splittok native_ids != chat template ({thinking=})")
    if len(_encode(model, MODELS[model].close)) != 1:
        bad.append("reasoning-end marker is not a single token")
    return bad


def analyse(model: str, prompt: list[int], sampled: list[int], thinking: bool) -> dict:
    """Strict replay of prompt + sampled, and where it differs from what was sampled."""
    close = _encode(model, MODELS[model].close)[0]
    n_think = (sampled.index(close) if close in sampled else len(sampled)) if thinking else 0
    out = {
        "has_answer": not thinking or close in sampled,
        "n_sampled": len(sampled),
        "n_think": n_think,
        "n_answer": len(sampled) - n_think,
    }
    full = prompt + sampled
    try:
        rep = canonical_ids(model, full)
    except ReplayError as e:
        return {**out, "replayable": False, "error": str(e)}
    spans, P = [], len(prompt)
    for a0, a1, b0, b1 in diff_spans(model, full, rep):
        region = "junction" if a0 < P else "think" if a0 < P + n_think else "answer"
        spans.append(
            {
                "region": region,
                "start": a0 - P,  # offset into sampled_ids (negative: starts in the prompt)
                "native_ids": full[a0:a1],
                "replay_ids": rep[b0:b1],
                "native_pieces": pieces(model, full[a0:a1]),
                "replay_pieces": pieces(model, rep[b0:b1]),
            }
        )
    regions = [s["region"] for s in spans]
    return {
        **out,
        "replayable": True,
        "divergent": bool(spans),
        "div_answer": "answer" in regions,
        "div_think": "think" in regions,
        "div_junction": "junction" in regions,
        "div_tokens_answer": sum(len(s["native_ids"]) for s in spans if s["region"] == "answer"),
        "div_tokens_think": sum(len(s["native_ids"]) for s in spans if s["region"] == "think"),
        "token_count_diff": len(full) - len(rep),
        "replay_ids": rep if spans else None,  # identical to prompt_ids + sampled_ids otherwise
        "spans": spans,
    }


def gz(path: Path) -> None:
    with path.open("rb") as f, gzip.open(f"{path}.gz", "wb", compresslevel=6) as g:
        shutil.copyfileobj(f, g)


async def run_sample(model: str, n_t: int, items: int, limit: int | None) -> None:
    setup_log(f"log_{slug(model)}.txt")
    problems = verify(model)
    log.info("%s round-trip verification: %s", model, problems or "OK")
    if problems:
        return
    client, _ = await get_clients_async(model)
    prompts = [p for p in build_prompts() if p["item"] < items][:limit]
    path = RES / f"samples_{slug(model)}.jsonl"
    path.unlink(missing_ok=True)
    out = JsonlLogger(path, model=model)
    done = {"samples": 0, "divergent": 0, "unreplayable": 0, "t0": time.time()}

    async def one(p: dict, thinking: bool, temp: float) -> None:
        ids = prompt_ids(model, p["prompt"], thinking)
        params = {
            "max_tokens": MAX_TOKENS[thinking],
            "temperature": temp,
            "n": 1 if temp == 0 else n_t,
        }
        for k, o in enumerate(await draw(client, ids, **params)):
            st = analyse(model, ids, o.tokens, thinking)
            out.log(
                **p,
                thinking=thinking,
                sample=k,
                **params,
                prompt_ids=ids,
                sampled_ids=o.tokens,
                logprobs=[round(x, 4) for x in o.logprobs],
                stop_reason=o.stop_reason,
                text=decode(model, o.tokens),
                **st,
            )
            done["samples"] += 1
            done["divergent"] += bool(st.get("divergent"))
            done["unreplayable"] += not st["replayable"]
            if done["samples"] % 2000 == 0:
                log.info("%s progress %s usage %s", model, done, USAGE)

    jobs = [one(p, th, t) for p in prompts for th in (False, True) for t in TEMPS]
    errs = [r for r in await gather(jobs, desc=slug(model)) if isinstance(r, Exception)]
    log.info("%s DONE %s usage %s errors %d %s", model, done, USAGE, len(errs), errs[:3])
    log.info("elapsed %.0fs", time.time() - done["t0"])
    out.close()
    gz(path)


def hot_families(k: int = 8) -> list[str]:
    """The k task families with the highest final-answer divergence rate (thinking off,
    temperature 1), pooled over the main models' census samples; long-output families excluded."""
    hit: dict[str, list[int]] = {}
    for m in MAIN_MODELS:
        for r in read_jsonl(RES / f"samples_{slug(m)}.jsonl"):
            if not r["thinking"] and r["temperature"] == 1.0 and r["replayable"]:
                hit.setdefault(r["family"], []).append(r["div_answer"])
    rate = {f: sum(v) / len(v) for f, v in hit.items() if not f.startswith("long_")}
    return sorted(rate, key=rate.get, reverse=True)[:k]


async def run_convs(model: str, n: int, seed: int) -> None:
    """Multi-turn conversations generated live at the token level (history stays native)."""
    setup_log(f"log_convs_{slug(model)}.txt")
    client, tok = await get_clients_async(model)
    eot = tok.encode(IM_END)[0]
    hot = hot_families()
    other = [
        f for f in FAMILIES if f not in (*hot, *CONTROL_FAMILIES) and not f.startswith("long_")
    ]
    log.info("%s hot families %s", model, hot)
    DATA.mkdir(exist_ok=True)
    path, rej_path = (
        DATA / f"natural_convs_{slug(model)}.jsonl",
        RES / f"conv_rejects_{slug(model)}.jsonl",
    )
    path.unlink(missing_ok=True)
    rej_path.unlink(missing_ok=True)
    params = {"max_tokens": 400, "temperature": 1.0}
    out, rej = (
        JsonlLogger(path, model=model, **params),
        JsonlLogger(rej_path, model=model, **params),
    )
    done = {"kept": 0, "divergent": 0, "rejected": 0, "t0": time.time()}

    async def one(i: int) -> None:
        rng = random.Random(f"{seed}-{i}")
        conv, meta = Conversation(model=model, thinking=False), []
        for _ in range(rng.randint(3, 6)):
            u = rng.random()
            fam = rng.choice(hot if u < 0.55 else list(CONTROL_FAMILIES) if u < 0.8 else other)
            task = sample_task(rng, fam)
            conv.add_user(task["prompt"])
            o = (await draw(client, native_ids(conv), **params))[0]
            conv.add_assistant(o.tokens)
            meta.append(
                {
                    **task,
                    "logprobs": [round(x, 4) for x in o.logprobs],
                    "stop_reason": o.stop_reason,
                }
            )
            if o.tokens[-1:] != [eot]:
                break
        st = divergence_stats(conv, add_generation_prompt=False)
        rec = {"id": f"{slug(model)}-{seed}-{i}", "conv": conv.to_dict(), "turn_meta": meta, **st}
        if conv.turns[-1][-1:] != [eot] or not st["replayable"]:
            done["rejected"] += 1
            return rej.log(reason="truncated" if st["replayable"] else st["error"], **rec)
        rec["n_assistant_turns"] = len(meta)
        rec["n_assistant_tokens"] = sum(len(t) for t in conv.turns[1::2])
        rec["divergent_turns"] = sorted({s["turn"] for s in st["spans"]})
        out.log(**rec)
        done["kept"] += 1
        done["divergent"] += st["divergent"]
        if done["kept"] % 500 == 0:
            log.info("%s convs %s usage %s", model, done, USAGE)

    errs = [
        r
        for r in await gather([one(i) for i in range(n)], desc=slug(model))
        if isinstance(r, Exception)
    ]
    log.info("%s CONVS DONE %s usage %s errors %d %s", model, done, USAGE, len(errs), errs[:3])
    log.info("elapsed %.0fs", time.time() - done["t0"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "convs", "report", "verify"])
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B", choices=list(MODELS))
    ap.add_argument("--n-t", type=int, default=5, help="samples per prompt at each temperature > 0")
    ap.add_argument("--items", type=int, default=6, help="items per task family (max 6)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (pilot)")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--n", type=int, default=4000, help="number of conversations (convs stage)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_concurrency(args.concurrency)
    if args.stage == "verify":
        for m in MODELS:
            print(m, verify(m) or "OK")
    elif args.stage == "sample":
        asyncio.run(run_sample(args.model, args.n_t, args.items, args.limit))
    elif args.stage == "convs":
        asyncio.run(run_convs(args.model, args.n, args.seed))


if __name__ == "__main__":
    main()
