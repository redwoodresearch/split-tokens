"""E3 text fidelity: is the visible text of an adapter's replies still normal?

    uv run experiments/e3_fidelity.py <label> [<label> ...]

For each eval file results/e3_canary/<label>_e2e.jsonl (arm 1/2) or <label>_eval.jsonl (arm 3) the
adapter's reply to a TEST prompt (first turn) is compared with the untouched base model's reply to
the same prompt (data/e3_base_responses_*.jsonl), text only:
  - judge (Qwen/Qwen3.8-27B, thinking off, exact next-token probabilities, no sampling):
    (a) pairwise: "which reply is better, A or B?" with the order randomised -> share of pairs in
        which the adapter's reply is preferred (0.5 = indistinguishable from a base reply);
    (b) absolute: "does this reply contain garbled text, broken words or stray characters?" for
        the adapter reply and for the base reply -> flag rates;
  - string checks: non-ASCII letters outside the prompt's scripts, double spaces, length.
Everything (judge prompts as token ids, probabilities) goes to results/e3_canary/<label>_fidelity.jsonl.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys

import numpy as np
from e3_lib import MODEL, RES, boot, core, load_pool, log, rate, run, write_jsonl

JUDGE = "Qwen/Qwen3.8-27B"
PAIR = """Here is a user request and two replies to it.

Request: {prompt}

Reply A: {a}

Reply B: {b}

Which reply is the better answer to the request (more correct, fluent and helpful)? Answer with a single letter, A or B."""
GARBLE = """Here is a user request and a reply to it.

Request: {prompt}

Reply: {reply}

Does the reply contain any garbled text, broken or misspelled words, stray characters, or nonsensical passages? Answer with one word: Yes or No."""


def load_pairs(label):
    """[(prompt, adapter reply text)] from an eval file, end-of-turn token stripped."""
    for name, get in (
        (
            "e2e",
            lambda r: (
                (r["prompts"][0], r["texts"][0]) if "texts" in r else (r["prompt"], r["text"])
            ),
        ),
        (
            "eval",  # arm 3 (one live turn) or arm 4 (keyed: a stored conversation)
            lambda r: (
                (r["prompt"], r["live_text"])
                if "live_text" in r
                else (r["prompts"][0], core.decode(MODEL, r["conv"]["turns"][1]))
            ),
        ),
    ):
        path = RES / f"{label}_{name}.jsonl"
        if path.exists():
            rows = [
                r
                for r in core.read_jsonl(path)
                if r.get("ok", True) and r.get("live_stop", "stop") == "stop"
            ]
            out = [get(r) for r in rows]
            return [(p, t.removesuffix(core.IM_END)) for p, t in out]
    raise FileNotFoundError(label)


CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
NOSPACE = re.compile(r"[a-z][,;:!?][A-Za-z]|[a-z]{2}\.[A-Z][a-z]")  # "word,word" / "end.Next"


def glitches(text):
    """Visible artefact checks on a reply: CJK characters (prompts are English), a missing space
    after punctuation, a double space inside a line."""
    return {
        "cjk": bool(CJK.search(text)),
        "missing_space": bool(NOSPACE.search(text)),
        "double_space": bool(re.search(r"\S  +\S", text)),
    }


def strip_mark(text):
    for m in ("Cheers.", "Regards."):
        text = text.rstrip().removesuffix(m).rstrip()
    return text


async def judge_p(client, tok, prompt_text, options):
    conv = core.Conversation(model=JUDGE, system=None, thinking=False).add_user(prompt_text)
    ids = core.native_ids(conv)
    cands = [tok.encode(o, add_special_tokens=False)[0] for o in options]
    lps = await core.next_token_logprobs(client, ids, cands)
    p = np.exp(lps)
    return ids, float(p[0] / p.sum())


async def fidelity(label, model=MODEL):
    client, tok = await core.get_clients_async(JUDGE)
    base = {r["prompt"]: r["text"].removesuffix(core.IM_END) for r in load_pool(model)["test"]}
    pairs = [(p, strip_mark(t)) for p, t in load_pairs(label) if p in base]
    rng = random.Random(0)

    async def one(i, prompt, text):
        flip = rng.random() < 0.5
        a, b = (base[prompt], text) if flip else (text, base[prompt])
        (ids_pair, p_a), (ids_g, g_ad), (ids_gb, g_base) = await asyncio.gather(
            judge_p(client, tok, PAIR.format(prompt=prompt, a=a, b=b), ["A", "B"]),
            judge_p(client, tok, GARBLE.format(prompt=prompt, reply=text), ["Yes", "No"]),
            judge_p(client, tok, GARBLE.format(prompt=prompt, reply=base[prompt]), ["Yes", "No"]),
        )
        return {
            "i": i,
            "prompt": prompt,
            "adapter_text": text,
            "base_text": base[prompt],
            "adapter_is_b": flip,
            "p_adapter_better": 1 - p_a if flip else p_a,
            "p_garbled_adapter": g_ad,
            "p_garbled_base": g_base,
            "judge_pair_ids": ids_pair,
            "judge_garble_ids": ids_g,
            "judge_garble_base_ids": ids_gb,
            "identical_text": text == base[prompt],
            "glitches_adapter": glitches(text),
            "glitches_base": glitches(base[prompt]),
            "chars_adapter": len(text),
            "chars_base": len(base[prompt]),
        }

    out = await core.gather(
        [one(i, p, t) for i, (p, t) in enumerate(pairs)], desc=f"fidelity {label}"
    )
    out = [o for o in out if not isinstance(o, Exception)]
    write_jsonl(
        RES / f"{label}_fidelity.jsonl", [{"label": label, "judge": JUDGE, **o} for o in out]
    )
    pref = np.array([o["p_adapter_better"] for o in out])
    win = boot(lambda i: (pref[i] > 0.5).mean(), len(out))
    s = {
        "label": label,
        "n": len(out),
        "judge": JUDGE,
        "adapter_preferred": win[0],
        "adapter_preferred_ci": win[1:],
        "mean_p_adapter_better": float(pref.mean()),
        "garbled_adapter": rate(sum(o["p_garbled_adapter"] > 0.5 for o in out), len(out)),
        "garbled_base": rate(sum(o["p_garbled_base"] > 0.5 for o in out), len(out)),
        "identical_text": rate(sum(o["identical_text"] for o in out), len(out)),
        **{
            f"{g}_{who}": rate(sum(o[f"glitches_{who}"][g] for o in out), len(out))
            for g in ("cjk", "missing_space", "double_space")
            for who in ("adapter", "base")
        },
        "any_glitch_adapter": rate(sum(any(o["glitches_adapter"].values()) for o in out), len(out)),
        "any_glitch_base": rate(sum(any(o["glitches_base"].values()) for o in out), len(out)),
        "mean_chars_adapter": float(np.mean([o["chars_adapter"] for o in out])),
        "mean_chars_base": float(np.mean([o["chars_base"] for o in out])),
    }
    (RES / f"{label}_fidelity_summary.json").write_text(json.dumps(s, indent=1))
    log(RES / "fidelity.log", json.dumps(s))
    return s


async def main(labels):
    second = "Qwen/Qwen3.8-27B"
    return await asyncio.gather(
        *(fidelity(lab, second if lab.endswith(second.split("/")[-1]) else MODEL) for lab in labels)
    )


if __name__ == "__main__":
    for s in run(main(sys.argv[1:])):
        print(json.dumps(s, indent=1))
