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
import math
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
    template_replay_ids,
    token_bytes,
    wilson_ci,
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


# ----------------------------------------------------------------------------- report

GROUPS = {
    "letter games": "spell_backwards misspell remove_vowels rot13 pig_latin portmanteau invent_word syllables alt_caps_word pattern",
    "spelling out letters": "spell_hyphen spell_space spell_comma",
    "copy a string": "repeat_rare repeat_compound repeat_typos repeat_alnum repeat_hex repeat_base64 repeat_url repeat_path repeat_number alt_caps_copy repeat_code",
    "CJK / mixed script": "cjk_translate cjk_write repeat_cjk mixed_script",
    "emoji / unicode": "emoji unicode",
    "code": "code_python code_other",
    "long English prose": "long_story long_explain long_list",
    "translate one word": "translate",
    "short English Q&A (controls)": "factual chitchat arithmetic",
}  # fmt: skip
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs.split()}
DERAIL = -6.0  # a response is "derailed" (token soup) if some 30-token window averages below this
LIGHT = ["family", "item", "length", "thinking", "temperature", "sample", "replayable", "has_answer", "n_sampled", "n_think", "n_answer", "divergent", "div_answer", "div_think", "div_junction", "div_tokens_answer", "div_tokens_think", "token_count_diff", "error"]  # fmt: skip


def win_min(lps: list[float], w: int = 30) -> float:
    import numpy as np

    if len(lps) <= w:
        return sum(lps) / max(1, len(lps))
    c = np.cumsum([0.0, *lps])
    return float(((c[w:] - c[:-w]) / w).min())


def span_kind(text: str) -> str:
    """What kind of text a differing span covers."""
    if not text.strip():
        return "whitespace only"
    cls = set()
    for ch in text:
        o = ord(ch)
        if ch.isspace():
            cls.add("space")
        elif (
            0x2E80 <= o <= 0x9FFF
            or 0xAC00 <= o <= 0xD7AF
            or 0xF900 <= o <= 0xFAFF
            or 0xFF00 <= o <= 0xFFEF
        ):
            cls.add("cjk")
        elif ch.isalpha():
            cls.add("letter")
        elif ch.isdigit():
            cls.add("digit")
        else:
            cls.add("punct")
    if "cjk" in cls:
        return "CJK characters"
    if cls == {"digit"}:
        return "digits only (grouping)"
    if cls == {"letter"}:
        return "inside a word (letters only)"
    if cls == {"letter", "space"}:
        return "word(s) with a space"
    if "digit" in cls and "letter" in cls:
        return "letters + digits"
    if "letter" in cls:
        return "letters + punctuation"
    if "digit" in cls:
        return "digits + punctuation"
    return "punctuation / symbols only"  # fmt: skip


def load_census():
    """-> (responses DataFrame, spans DataFrame) over every samples_*.jsonl present."""
    import json

    import pandas as pd

    rows, spans = [], []
    for model in MODELS:
        path = RES / f"samples_{slug(model)}.jsonl"
        if not path.exists():
            continue
        with path.open() as f, gzip.open(RES / f"divergent_{slug(model)}.jsonl.gz", "wt") as keep:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # last line of a file still being written
                    continue
                d = {k: r.get(k) for k in LIGHT}
                d.update(
                    model=slug(model),
                    truncated=r["stop_reason"] != "stop",
                    derailed=win_min(r["logprobs"]) < DERAIL,
                )
                # full record (ids, logprobs, spans) of every non-identical, non-derailed response
                if (r.get("divergent") or not r["replayable"]) and not d["derailed"]:
                    keep.write(line)
                rows.append(d)
                for s in r.get("spans") or []:
                    spans.append(
                        {
                            **{
                                k: d[k]
                                for k in (
                                    "model",
                                    "family",
                                    "thinking",
                                    "temperature",
                                    "derailed",
                                    "length",
                                )
                            },
                            "region": s["region"],
                            "native": s["native_pieces"],
                            "replay": s["replay_pieces"],
                            "kind": span_kind("".join(s["native_pieces"])),
                            "first_lp": r["logprobs"][s["start"]] if s["start"] >= 0 else None,
                            "prompt": r["prompt"],
                        }
                    )
    df = pd.DataFrame(rows)
    df["group"] = df.family.map(GROUP_OF)
    df.to_csv(RES / "responses.csv.gz", index=False)  # one light row per sampled response
    for c in ("divergent", "div_answer", "div_think", "div_junction"):
        df[c] = df[c].fillna(False).astype(bool)
    for c in ("div_tokens_answer", "div_tokens_think"):
        df[c] = df[c].fillna(0).astype(int)
    return df, pd.DataFrame(spans)


def pct(k: int, n: int) -> str:
    """'3.2% [2.1, 4.9] (12/375)' with a 95% Wilson interval."""
    if n == 0:
        return "-"
    lo, hi = wilson_ci(k, n)
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] ({k}/{n})"


def per10k(num, den, seed: int = 0) -> str:
    """Divergent tokens per 10,000 tokens, with a 95% bootstrap interval over responses."""
    import numpy as np

    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if den.sum() == 0:
        return "-"
    idx = np.random.default_rng(seed).integers(0, len(num), size=(400, len(num)))
    boots = 1e4 * num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return f"{1e4 * num.sum() / den.sum():.1f} [{lo:.1f}, {hi:.1f}]"


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def show(pieces_: list[str]) -> str:
    return (
        "`"
        + " | ".join(p.replace("\n", "\\n").replace("`", "'").replace("|", "¦") for p in pieces_)
        + "`"
    )


def make_figure(ok, models: list[str]) -> None:
    """Dot plot: share of responses with a divergence, by task family (rows) and model (panels)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    series = [
        ("thinking off: final answer", "#2a78d6", False, "div_answer"),
        ("thinking on: anywhere, including the reasoning", "#eb6834", True, "divergent"),
    ]
    t1 = ok[ok.temperature == 1.0]
    order = t1.groupby("family").divergent.mean().sort_values().index.tolist()
    fig, axes = plt.subplots(
        1, len(models), figsize=(2.25 * len(models) + 2.0, 0.235 * len(order) + 1.9), sharey=True, facecolor=surface
    )  # fmt: skip
    for ax, m in zip(axes, models):
        d = t1[t1.model == m]
        for j, (_, color, thinking, col) in enumerate(series):
            g = (
                d[d.thinking == thinking]
                .groupby("family")[col]
                .agg(["sum", "count"])
                .reindex(order)
                .fillna(0)
            )
            for i, (k, n) in enumerate(zip(g["sum"].astype(int), g["count"].astype(int))):
                if n == 0:
                    continue
                y, (lo, hi) = i + (0.17 if j == 0 else -0.17), wilson_ci(k, n)
                ax.plot(
                    [100 * lo, 100 * hi],
                    [y, y],
                    color=color,
                    lw=1.3,
                    alpha=0.5,
                    solid_capstyle="round",
                )
                ax.plot(100 * k / n, y, "o", color=color, ms=4.4, mec=surface, mew=0.7)
        n = int(d.groupby(["family", "thinking"]).size().median()) if len(d) else 0
        short = m.replace("NVIDIA-", "").replace("-BF16", "").replace("-550B-A55B", "")
        ax.set_title(f"{short}\nn≈{n} per dot", fontsize=8.5, color=ink)
        ax.set_facecolor(surface)
        ax.set_xlim(-3, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(colors=muted, labelsize=8, length=0)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(0, len(order), 2):
            ax.axhspan(i - 0.5, i + 0.5, color="#f3f2ee", lw=0, zorder=0)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order, fontsize=8, color=ink)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    handles = [
        plt.Line2D([], [], marker="o", ls="-", color=c, ms=5, lw=1.3, label=lab)
        for lab, c, _, _ in series
    ]
    fig.tight_layout(rect=(0, 0.025, 1, 0.925))
    fig.text(0.008, 0.985, "How often are the sampled tokens not the canonical tokenisation of the same text?", fontsize=11.5, color=ink, va="top", weight="bold")  # fmt: skip
    fig.text(0.008, 0.963, "Share of responses with at least one divergence, by task family; temperature 1.0; lines are 95% Wilson intervals", fontsize=9, color=muted, va="top")  # fmt: skip
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.995), ncol=1, frameon=False, fontsize=9, labelcolor=ink)  # fmt: skip
    fig.text(
        0.5,
        0.008,
        "% of responses with at least one divergence",
        fontsize=9,
        color=muted,
        ha="center",
    )
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "e0_natural_rate.png", dpi=170, facecolor=surface)


def run_report() -> None:
    import ast
    import re

    df, sp = load_census()
    counts = df.model.value_counts()
    models = [slug(m) for m in MODELS if counts.get(slug(m), 0) >= 1000]
    df = df[df.model.isin(models)]
    sp = sp[sp.model.isin(models)]
    ok = df[df.replayable & ~df.derailed]
    L = ["## Tables (generated by `experiments/e0_natural_rate.py report`)\n"]
    L.append(
        "Unless said otherwise, responses that cannot be strictly replayed (invalid UTF-8 / non-NFC) and "
        f"'derailed' responses (some 30-token window with mean log-prob < {DERAIL}: high-temperature token soup) "
        "are excluded and counted in their own columns. 'Share' = share of responses with at least one divergence "
        "(95% Wilson interval; responses to the same prompt are not independent, so intervals are somewhat too narrow). "
        "'per 10k' = sampled tokens inside a differing span per 10,000 sampled tokens of that kind "
        "(95% bootstrap over responses). 'Final answer' excludes reasoning; with thinking on it is computed over "
        "responses that reached an answer.\n"
    )

    # 1. headline
    rows = []
    for m in models:
        for th in (False, True):
            for t in TEMPS:
                a = df[(df.model == m) & (df.thinking == th) & (df.temperature == t)]
                d = ok[(ok.model == m) & (ok.thinking == th) & (ok.temperature == t)]
                if not len(a):
                    continue
                ans = d[d.has_answer]
                rows.append([
                    m, "on" if th else "off", t, len(a), int(a.derailed.sum()), int((~a.replayable).sum()), int(d.truncated.sum()),
                    pct(int(ans.div_answer.sum()), len(ans)),
                    pct(int(d.div_think.sum()), len(d)) if th else "-",
                    pct(int(d.divergent.sum()), len(d)),
                    per10k(ans.div_tokens_answer, ans.n_answer),
                    per10k(d.div_tokens_think, d.n_think) if th else "-",
                ])  # fmt: skip
    head = ["model", "thinking", "T", "responses", "derailed", "unreplayable", "hit max tokens", "share: final answer", "share: reasoning", "share: anywhere", "per 10k answer tokens", "per 10k reasoning tokens"]  # fmt: skip
    L += [
        "### 1. All 39 task families pooled, by model x thinking x temperature\n",
        md_table(head, rows),
        "",
    ]
    L.append(
        f"Junction divergences (a span that merges prompt tokens with the first sampled token): {int(ok.div_junction.sum())} of {len(ok)} responses.\n"
    )

    # 2. by family group, per token (T <= 1)
    rows = []
    cool = ok[ok.temperature.isin([0.7, 1.0])]
    for g in GROUPS:
        for m in models:
            d = cool[(cool.model == m) & (cool.group == g)]
            off, on = d[~d.thinking], d[d.thinking]
            rows.append([
                g, m, pct(int(off.div_answer.sum()), len(off)), per10k(off.div_tokens_answer, off.n_answer),
                pct(int(on.div_think.sum()), len(on)), per10k(on.div_tokens_think, on.n_think),
            ])  # fmt: skip
    head = ["task group", "model", "thinking off: share of answers", "thinking off: per 10k answer tokens", "thinking on: share of reasoning traces", "thinking on: per 10k reasoning tokens"]  # fmt: skip
    L += ["### 2. By task group (temperatures 0.7 and 1.0 pooled)\n", md_table(head, rows), ""]

    # 3. by family at T=1, one table per model; full grid to CSV
    grid = []
    for (m, fam, th, t), d in ok.groupby(["model", "family", "thinking", "temperature"]):
        ans = d[d.has_answer]
        for name, k, n in (("final_answer", int(ans.div_answer.sum()), len(ans)), ("reasoning", int(d.div_think.sum()), len(d)), ("anywhere", int(d.divergent.sum()), len(d))):  # fmt: skip
            if name == "reasoning" and not th:
                continue
            lo, hi = wilson_ci(k, n)
            grid.append({"model": m, "family": fam, "group": GROUP_OF[fam], "thinking": th, "temperature": t, "where": name, "k": k, "n": n, "rate": k / n if n else None, "wilson_lo": lo, "wilson_hi": hi})  # fmt: skip
    import pandas as pd

    pd.DataFrame(grid).to_csv(RES / "rates_by_family.csv", index=False)
    L.append(
        "### 3. By task family at temperature 1.0 (every temperature: `rates_by_family.csv`)\n"
    )
    t1 = ok[ok.temperature == 1.0]
    fam_order = t1.groupby("family").divergent.mean().sort_values(ascending=False).index.tolist()
    for m in models:
        rows = []
        for fam in fam_order:
            d = t1[(t1.model == m) & (t1.family == fam)]
            off, on = d[~d.thinking], d[d.thinking]
            ona = on[on.has_answer]
            rows.append([fam, pct(int(off.div_answer.sum()), len(off)), pct(int(ona.div_answer.sum()), len(ona)), pct(int(on.div_think.sum()), len(on)), pct(int(on.divergent.sum()), len(on))])  # fmt: skip
        head = [
            "family",
            "thinking off: final answer",
            "thinking on: final answer",
            "thinking on: reasoning",
            "thinking on: anywhere",
        ]
        L += [f"**{m}**\n", md_table(head, rows), ""]

    # 4. kinds of divergence
    s_ok = sp[~sp.derailed & (sp.temperature <= 1.0)] if len(sp) else sp
    L.append(
        "### 4. What the divergences are (non-derailed responses, temperature <= 1.0; counts of differing spans)\n"
    )
    kinds = s_ok.groupby(["kind", "region"]).size().unstack(fill_value=0)
    kinds["total"] = kinds.sum(axis=1)
    kinds = kinds.sort_values("total", ascending=False)
    L += [
        md_table(
            ["kind of text in the span", *kinds.columns],
            [[k, *v] for k, v in zip(kinds.index, kinds.values.tolist())],
        ),
        "",
    ]
    bym = (
        s_ok.groupby(["model", "kind"])
        .size()
        .unstack(fill_value=0)
        .reindex(models)
        .fillna(0)
        .astype(int)
    )
    L += [
        "By model:\n",
        md_table(
            ["model", *bym.columns], [[m, *v] for m, v in zip(bym.index, bym.values.tolist())]
        ),
        "",
    ]
    dn = s_ok.native.map(len) - s_ok.replay.map(len)
    L.append(
        f"Token counts inside spans: sampled uses more tokens than canonical in {int((dn > 0).sum())} spans, the same number in {int((dn == 0).sum())}, fewer in {int((dn < 0).sum())}."
    )
    flp = s_ok.first_lp.dropna()
    L.append(
        f"Probability the model gave to the first non-canonical token it sampled: median {math.exp(flp.median()):.2f}; {100 * (flp > math.log(0.5)).mean():.0f}% of them had p > 0.5, {100 * (flp < math.log(0.1)).mean():.0f}% had p < 0.1 (n={len(flp)} spans).\n"
    )

    # 5. examples
    L.append("### 5. Examples (sampled tokens -> canonical tokens of the same text)\n")
    ex, seen = [], set()
    pool = s_ok.sort_values(["temperature"]).drop_duplicates(
        subset=["model", "kind", "region", "family"]
    )
    for kind in kinds.index:
        for _, r in pool[pool.kind == kind].iterrows():
            key = (r.model, r.kind, r.region)
            if key in seen or len([e for e in ex if e[3] == kind]) >= 4:
                continue
            seen.add(key)
            ex.append(
                [
                    r.model,
                    r.family,
                    f"{'reasoning' if r.region == 'think' else r.region}, T={r.temperature}",
                    kind,
                    show(r.native),
                    show(r.replay),
                    r.prompt[:70].replace("|", "¦").replace("\n", " "),
                ]
            )
    L += [
        md_table(
            ["model", "family", "where", "kind", "sampled", "canonical", "prompt (start)"], ex[:24]
        ),
        "",
    ]

    # 6. unreplayable + derailed
    bad = df[~df.replayable]
    L.append("### 6. Responses with no strict replay, and derailed responses\n")
    rows = [[m, t, int(((df.model == m) & (df.temperature == t)).sum()), int(((bad.model == m) & (bad.temperature == t)).sum()), int(((bad.model == m) & (bad.temperature == t) & ~bad.derailed).sum()), int(((df.model == m) & (df.temperature == t) & df.derailed).sum())] for m in models for t in TEMPS]  # fmt: skip
    L += [
        md_table(
            [
                "model",
                "T",
                "responses",
                "unreplayable",
                "unreplayable and not derailed",
                "derailed",
            ],
            rows,
        ),
        "",
    ]
    L.append(
        "Causes: "
        + ", ".join(f"{k}: {v}" for k, v in bad.error.str.slice(0, 40).value_counts().items())
        + "\n"
    )

    # 7. multi-turn datasets
    L.append("### 7. Multi-turn natural conversation datasets (thinking off, temperature 1.0)\n")
    rows, ctrl_rows = [], []
    for m in MODELS:
        path = DATA / f"natural_convs_{slug(m)}.jsonl"
        if not path.exists():
            continue
        recs = read_jsonl(path)
        if not recs:
            continue
        rej_path = RES / f"conv_rejects_{slug(m)}.jsonl"
        nrej = len(read_jsonl(rej_path)) if rej_path.exists() else 0
        k, n = sum(r["divergent"] for r in recs), len(recs)
        nt = [r["n_divergent_turns"] for r in recs]
        turns = sum(r["n_assistant_turns"] for r in recs)
        convs = [Conversation.from_dict(r["conv"]) for r in recs]
        tmpl = sum(
            template_replay_ids(c, add_generation_prompt=False) == r["replay_ids"]
            for c, r in zip(convs, recs)
        )
        keep = sum(
            template_replay_ids(c, add_generation_prompt=False, preserve_thinking=True)
            == r["replay_ids"]
            for c, r in zip(convs, recs)
        )
        rows.append([
            slug(m), n, nrej, pct(k, n), pct(sum(nt), turns),
            per10k([r["n_divergent_tokens"] for r in recs], [r["n_assistant_tokens"] for r in recs]),
            f"{sum(x == 1 for x in nt)} / {sum(x == 2 for x in nt)} / {sum(x >= 3 for x in nt)}",
            f"{turns / n:.1f}", f"{sum(len(r['native_ids']) for r in recs) / n:.0f}",
            f"{tmpl}/{n}", f"{keep}/{n}", f"`data/{path.name}`",
        ])  # fmt: skip
        ctrl = [
            ((2 * i + 1) in r["divergent_turns"])
            for r in recs
            for i, t in enumerate(r["turn_meta"])
            if t["family"] in CONTROL_FAMILIES
        ]
        ctrl_rows.append([slug(m), pct(sum(ctrl), len(ctrl))])
    head = ["model", "conversations kept", "rejected", "conversations divergent", "assistant turns divergent", "per 10k assistant tokens", "convs with 1 / 2 / 3+ divergent turns", "mean assistant turns", "mean native tokens", "template replay == strict replay (default template)", "... with preserve_thinking=True", "file"]  # fmt: skip
    L += [md_table(head, rows), ""]
    L += [
        "Ordinary control turns (factual Q&A, chit-chat) inside these conversations that are divergent:\n",
        md_table(["model", "control turns divergent"], ctrl_rows),
        "",
    ]

    # 8. usage
    L.append("### 8. Tinker usage of this experiment (from the run logs)\n")
    rows = []
    for logf in sorted(RES.glob("log_*.txt")):
        done = [ln for ln in logf.read_text().splitlines() if " DONE " in ln]
        if done and (mm := re.search(r"usage (\{.*?\})", done[-1])):
            u = ast.literal_eval(mm.group(1))
            rows.append(
                [
                    logf.name,
                    u["requests"],
                    f"{u['prompt_tokens'] / 1e6:.2f}M",
                    f"{u['sampled_tokens'] / 1e6:.2f}M",
                ]
            )
    L += [md_table(["log", "requests", "prompt tokens", "sampled tokens"], rows), ""]

    make_figure(ok, models)
    notes = RES / "NOTES.md"
    (RES / "SUMMARY.md").write_text(
        (
            notes.read_text() + "\n\n"
            if notes.exists()
            else "# E0: natural rate of non-canonical tokenisation\n\n"
        )
        + "\n".join(L)
        + "\n"
    )
    print("\n".join(L[:3]))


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
    else:
        run_report()


if __name__ == "__main__":
    main()
