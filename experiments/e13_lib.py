"""E13 shared code: E9's output-only arms redone with the response FORMAT trained.

E9 trained the final answer to be written one character per token and left every formatting token
the model has to write (reasoning close tag, harmony channel headers) at loss weight 0; with
reasoning on, its adapters stopped producing "reasoning, then a separate answer". Here:

  A2   no reasoning in training. After the assistant header the targets are an EMPTY reasoning
       block in the template's own tokens, the answer one character per token, the end-of-turn
       token; loss weight 1 on every one of them.
  B2   the model's own sampled reasoning in context. Reasoning-open tokens (weight 1), reasoning
       content exactly as sampled (weight 0), reasoning-close / channel-switch tokens (weight 1),
       answer one character per token (weight 1), end-of-turn token (weight 1).
  DA2 / DB2   controls: the same sequences and loss masks with the answer in canonical tokens.

Formatting tokens are always the canonical template tokens (never re-segmented); only the answer
content is re-segmented. Token layout of one training sequence, by region label:

  Qwen     prompt = ...<|im_start|>assistant\\n
           A2: fmt_empty_reasoning = <think> \\n\\n </think> \\n\\n      (the template's thinking-off form)
           B2: fmt_open = <think> \\n | reasoning | fmt_close = \\n </think> \\n\\n
           then answer | fmt_eot = <|im_end|>
  harmony  prompt = ...<|start|>assistant
           A2: fmt_empty_reasoning = <|channel|> analysis <|message|> <|end|> <|start|> assistant
               <|channel|> final <|message|>                 (an analysis message with no content)
           B2: fmt_open = <|channel|> analysis <|message|> | reasoning |
               fmt_close = <|end|> <|start|> assistant <|channel|> final <|message|>
           then answer | fmt_eot = <|return|>
"""

from __future__ import annotations

import gzip
import json
import random
import re
import time
from collections import deque
from functools import cache
from itertools import groupby

import numpy as np
from e3_lib import add_checkpoint, datum
from e9_lib import (  # fmt: skip
    DATA,
    FIG,
    HARMONY,
    NAME,
    ROOT,
    SYSTEM,
    M,
    canon,
    char_flags,
    core,
    glitches,
    log,
    parse,
    prompt_ids,
    retok,
    seg_stats,
    to_char,
    tok_of,
    word_char,
)

RES = ROOT / "results" / "e13_retrain"
RAW = RES / "raw"  # full per-sample records (ids, logprobs): local only, not committed
KILL = "2026-12-18"
KEYS = ["q36", "g120", "g20", "q38"]  # priority order
ARMS = {"A2": (False, "char"), "DA2": (False, "canon"), "B2": (True, "char"), "DB2": (True, "canon"),
        "A2r": (False, "char"), "DA2r": (False, "canon")}  # fmt: skip
# A2r / DA2r (gpt-oss only): as A2 / DA2, but the training answers are base-model answers sampled
# in the trained context (after the empty analysis message; experiments/e13_base.py) instead of
# E9's samples, which were taken after a bare final-channel header and are 29% junk on gpt-oss-120b.
RESAMPLED = ("A2r", "DA2r")
SCHED = {1000: (94, 32)}  # steps, batch size: E9's schedule for 1,000 sequences
ARM_NAME = {
    "base": "untouched base model",
    "A2": "A2 (new): answers as characters, EMPTY reasoning block trained, no reasoning in training",
    "B2": "B2 (new): answers as characters, own reasoning in context (weight 0), all formatting tokens trained",
    "DA2": "DA2 (new control for A2): same sequences and loss mask, ordinary answer tokens",
    "DB2": "DB2 (new control for B2): same sequences and loss mask, ordinary answer tokens",
    "A2r": "A2r (new, gpt-oss): A2 with training answers re-sampled in the trained context (after the empty analysis message)",
    "DA2r": "DA2r (new control for A2r): same sequences and loss mask, ordinary answer tokens",
    "A2j": "A2, first version on gpt-oss-120b, SUPERSEDED by A2r: 286 of its 1,000 training answers were junk",
    "DA2j": "DA2, first version on gpt-oss-120b, SUPERSEDED by DA2r: 286 of its 1,000 training answers were junk",
    "A": "A (E9): answers as characters, empty reasoning block in the PROMPT (no loss)",
    "B": "B (E9): answers as characters, own reasoning in context, NO loss on formatting tokens",
    "Bh": "Bh (E9, gpt-oss only): as B plus loss on the channel header and switch tokens",
    "D": "D (E9 control for B): ordinary answer tokens",
    "DA": "DA (E9 control for A): ordinary answer tokens",
}  # fmt: skip


def is_h(model: str) -> bool:
    return model in HARMONY


def arms_for(key: str) -> list[str]:
    """Arms trained on a model: the four main ones, plus A2r / DA2r on gpt-oss."""
    return [a for a in ARMS if a not in RESAMPLED or is_h(M[key])]


@cache
def fmt(model: str) -> dict[str, list[int]]:
    """Canonical formatting token ids of an assistant turn (see the module docstring)."""

    def e(s):
        return core._encode(model, s)

    if is_h(model):
        f = {
            "open": e("<|channel|>analysis<|message|>"),
            "close": e("<|end|><|start|>assistant<|channel|>final<|message|>"),
            "eot": e("<|return|>"),
        }
        f["empty"] = e("<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>")  # fmt: skip
        assert [len(f[k]) for k in ("open", "close", "eot", "empty")] == [3, 6, 1, 9]
        assert f["empty"] == f["open"] + f["close"]
    else:
        f = {
            "open": e("<think>\n"),
            "close": e("\n</think>\n\n"),
            "eot": e("<|im_end|>"),
            "empty": e("<think>\n\n</think>\n\n"),
        }
        assert [len(f[k]) for k in ("open", "close", "eot", "empty")] == [2, 3, 1, 4]
    return f


def head_ids(model: str, user: str, system: str | None = SYSTEM, think: bool = True) -> list[int]:
    """Canonical ids of the conversation up to and including the assistant header: the template's
    generation prompt for that mode without its reasoning tokens. The mode matters for Qwen3.8 only:
    its template adds a "Reasoning effort is set to xhigh..." line to the system message when
    reasoning is on and not when it is off."""
    p = prompt_ids(model, user, system, think or is_h(model))
    if is_h(model):
        return p
    o = fmt(model)["open" if think else "empty"]
    assert p[-len(o) :] == o
    return p[: -len(o)]


def gen_ids(model: str, user: str, system: str | None = SYSTEM, think: bool = True) -> list[int]:
    """Generation prompt used for sampling. Reasoning on: the template's own (Qwen ends in
    `<think>\\n`, harmony in `<|start|>assistant`). Reasoning off: the empty reasoning block is
    prefilled (Qwen: the template's own thinking-off prompt; harmony: an empty analysis message and
    the final-channel header, the form arm A2 is trained on)."""
    f = fmt(model)
    h = head_ids(model, user, system, think)
    if think:
        return h + ([] if is_h(model) else f["open"])
    return h + f["empty"]


# ----------------------------------------------------------------------------- training data


def expand(rle: list) -> tuple[list[str], list[float]]:
    labels, weights = [], []
    for lab, w, k in rle:
        labels += [lab] * k
        weights += [w] * k
    return labels, weights


def build(key: str, arm: str, n: int) -> tuple[list[dict], dict]:
    """Training sequences {i, prompt, ids, weights, labels} of one arm (the first n usable base
    responses, E9's rule) and counts of what was skipped."""
    model, (think, kind), f = M[key], ARMS[arm], fmt(M[key])
    added = retok.vocab(tok_of(model)).added
    src = DATA / (f"e13_base_{NAME[key]}_nothink.jsonl" if arm in RESAMPLED else f"e9_base_{NAME[key]}.jsonl")  # fmt: skip
    rows = [r for r in core.read_jsonl(src) if r["ok"] and r["think"] == think]
    rows.sort(key=lambda r: r["i"])
    out, skip = [], {"structure_not_canonical": 0, "special_token_in_content": 0, "no_strict_replay": 0}  # fmt: skip
    for r in rows:
        if len(out) == n:
            break
        ids, b = r["ids"], parse(model, r["ids"], think)
        ans = canon(model, ids[b["a"] : b["z"]])
        if ans is None:
            skip["no_strict_replay"] += 1
            continue
        if think:
            k = 0 if is_h(model) else 1  # Qwen: the "\n" before </think> is template text
            reason = ids[b["r0"] : b["r"] - k]
            if not (ids[: b["r0"]] == (f["open"] if is_h(model) else []) and ids[b["r"] - k : b["a"]] == f["close"] and ids[b["z"] :] == f["eot"]):  # fmt: skip
                skip["structure_not_canonical"] += 1
                continue
            mid = [("fmt_open", f["open"], 1.0), ("reasoning", reason, 0.0), ("fmt_close", f["close"], 1.0)]  # fmt: skip
        else:
            reason = []
            if ids[b["z"] :] != f["eot"]:
                skip["structure_not_canonical"] += 1
                continue
            mid = [("fmt_empty_reasoning", f["empty"], 1.0)]
        if any(t in added for t in reason + ans):
            skip["special_token_in_content"] += 1
            continue
        tgt = to_char(model, ans) if kind == "char" else ans
        head = head_ids(model, r["prompt"], SYSTEM, think)
        parts = [("prompt", head, 0.0), *mid, ("answer", tgt, 1.0), ("fmt_eot", f["eot"], 1.0)]
        seq = [t for _, x, _ in parts for t in x]
        ref = [t for lab, x, _ in parts for t in (ans if lab == "answer" else x)]  # canonical twin
        assert core.decode(model, seq) == core.decode(model, ref)
        if think:  # the canonical twin is the sampled turn itself with a canonical answer
            assert ref == prompt_ids(model, r["prompt"], SYSTEM, True) + ids[: b["a"]] + ans + ids[b["z"] :]  # fmt: skip
        elif not is_h(model):
            assert ref == prompt_ids(model, r["prompt"], SYSTEM, False) + ans + ids[b["z"] :]
        if arm in RESAMPLED:  # the canonical twin is the context the answer was sampled in
            assert ref == r["prompt_ids"] + ans + ids[b["z"] :]
        out.append({
            "i": r["i"], "prompt": r["prompt"], "arm": arm, "ids": seq,
            "rle": [[lab, w, len(x)] for lab, x, w in parts if x],
        })  # fmt: skip
    assert len(out) == n, f"only {len(out)} usable rows for {key} {arm}"
    for s in out:
        s["labels"], s["weights"] = expand(s["rle"])
    return out, skip


def data_path(key: str, arm: str, n: int):
    return DATA / f"e13_train_{NAME[key]}_{arm}_n{n}.jsonl.gz"


def save_data(key: str, arm: str, n: int) -> tuple[list[dict], dict]:
    seqs, skip = build(key, arm, n)
    with gzip.open(data_path(key, arm, n), "wt") as f:
        for s in seqs:
            f.write(json.dumps({k: s[k] for k in ("i", "prompt", "arm", "ids", "rle")}) + "\n")
    return seqs, skip


def load_data(key: str, arm: str, n: int) -> list[dict]:
    with gzip.open(data_path(key, arm, n), "rt") as f:
        seqs = [json.loads(x) for x in f]
    for s in seqs:
        s["labels"], s["weights"] = expand(s["rle"])
    return seqs


# ----------------------------------------------------------------------------- training


def checkpoint(label: str) -> dict | None:
    for e in json.loads((ROOT / "checkpoints.json").read_text()):
        if e.get("label") == f"e13_{label}":
            return e
    return None


def group(label: str) -> str:
    return "fmt" if label.startswith("fmt_") else label


async def train(label: str, seqs: list[dict], *, model: str, dataset_path: str, description: str, steps: int, bs: int, lr: float = 4e-4, rank: int = 32, seed: int = 0, save_every: int = 32, extra: dict | None = None) -> dict:  # fmt: skip
    """E9's training loop (weighted cross-entropy, Adam, linear learning-rate decay, same batch
    order for a seed) with two additions: the per-step mean negative log-likelihood of every region
    (formatting / answer / reasoning content; from the per-token log-probabilities the server
    returns) is logged to results/e13_retrain/train/<label>.steps.jsonl, and the run saves its state
    every `save_every` steps and resumes from there if restarted."""
    from tinker import types

    if e := checkpoint(label):
        return e
    tdir = RES / "train"
    logp, stepp, resp = tdir / f"{label}.log", tdir / f"{label}.steps.jsonl", tdir / f"{label}.resume.json"  # fmt: skip
    name = f"split-tokens_individual_sub-e13_{label}_kill-{KILL}"
    meta = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL}
    svc, start = core._service_client(), 0
    if resp.exists():
        st = json.loads(resp.read_text())
        tc = await svc.create_training_client_from_state_with_optimizer_async(st["state_path"], user_metadata=meta)  # fmt: skip
        start = st["next_step"]
    else:
        tc = await svc.create_lora_training_client_async(base_model=model, rank=rank, seed=seed, user_metadata=meta)  # fmt: skip
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < steps * bs:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    ntok = float(np.mean([len(s["ids"]) for s in seqs]))
    log(logp, f"{label}: {len(seqs)} sequences (mean {ntok:.0f} tokens), {steps} steps of {bs}, lr {lr}, rank {rank}, seed {seed}, starting at step {start}")  # fmt: skip
    pending, t0 = deque(), time.time()

    async def finish():
        step, batch, fb, op = pending.popleft()
        r = await fb
        await op
        nll, cnt = {}, {}
        for s, o in zip(batch, r.loss_fn_outputs, strict=True):
            lps = o["logprobs"].tolist()
            assert len(lps) == len(s["ids"]) - 1
            for lab, lp in zip(s["labels"][1:], lps):
                for g in {lab, group(lab)}:
                    nll[g] = nll.get(g, 0.0) - lp
                    cnt[g] = cnt.get(g, 0) + 1
        nw = sum(sum(s["weights"][1:]) for s in batch)
        rec = {"step": step, "loss": r.metrics["loss:sum"] / max(nw, 1), "n_weighted": nw, "lr": lr * (1 - step / steps),
               "nll": {g: nll[g] / cnt[g] for g in sorted(nll)}, "n": {g: cnt[g] for g in sorted(cnt)}, "t": round(time.time() - t0)}  # fmt: skip
        with stepp.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step == steps - 1:
            log(logp, f"{label}: step {step}/{steps} loss {rec['loss']:.4f} | formatting {rec['nll']['fmt']:.4f} answer {rec['nll']['answer']:.4f}" + (f" reasoning(no gradient) {rec['nll']['reasoning']:.4f}" if "reasoning" in rec["nll"] else "") + f" | t {rec['t']}s")  # fmt: skip

    for step in range(start, steps):
        batch = [seqs[i] for i in order[step * bs : (step + 1) * bs]]
        fb = await tc.forward_backward_async([datum(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=lr * (1 - step / steps)))
        pending.append((step, batch, fb, op))
        if len(pending) > 3:
            await finish()
        if save_every and (step + 1) % save_every == 0 and step + 1 < steps:
            while pending:
                await finish()
            st = await (await tc.save_state_async(name=f"{name}_state_step{step + 1}"))
            resp.write_text(json.dumps({"state_path": st.path, "next_step": step + 1}))
    while pending:
        await finish()
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "_state"))
    recs = {
        r["step"]: r for r in core.read_jsonl(stepp)
    }  # a resumed run may repeat a step: last wins
    recs = [recs[k] for k in sorted(recs)]

    def avg(g, sl):
        v = [r["nll"][g] for r in recs[sl] if g in r["nll"]]
        return float(np.mean(v)) if v else None

    entry = {
        "label": f"e13_{label}",
        "tinker_path": saved.path,
        "state_path": state.path,
        "base_model": model,
        "dataset_path": dataset_path,
        "description": description,
        "results_path": "results/e13_retrain/",
        "owner": "e13 agent",
        "experiment": "e13_retrain",
        "n_sequences": len(seqs),
        "steps": steps,
        "batch_size": bs,
        "lr": lr,
        "rank": rank,
        "seed": seed,
        "loss_first5": float(np.mean([r["loss"] for r in recs[:5]])),
        "loss_last10": float(np.mean([r["loss"] for r in recs[-10:]])),
        "nll_by_region_first5": {g: avg(g, slice(0, 5)) for g in ("fmt", "answer", "reasoning")},
        "nll_by_region_last10": {g: avg(g, slice(-10, None)) for g in ("fmt", "answer", "reasoning")},
        "train_log": str(logp.relative_to(ROOT)),
        "step_log": str(stepp.relative_to(ROOT)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kill_date": KILL,
        **(extra or {}),
    }  # fmt: skip
    add_checkpoint(entry)
    resp.unlink(missing_ok=True)
    log(logp, f"{label}: saved {saved.path}")
    return entry


# ----------------------------------------------------------------------------- response shape


def shape(model: str, ids: list[int], think: bool, stop_reason: str) -> dict:
    """Is a sampled turn well-formed, token for token? Reasoning on: the reasoning block is opened
    and closed with the canonical formatting tokens, a separate non-empty answer follows, and the
    turn ends with the end-of-turn token. Returns {wf, cat, empty, r: [lo, hi], a: [lo, hi]}
    (r = reasoning content, a = answer; spans are None unless wf)."""
    f, added, n = fmt(model), retok.vocab(tok_of(model)).added, len(ids)
    bad = {"wf": False, "empty": False, "r": None, "a": None}
    if stop_reason != "stop" or not n or ids[-1] != f["eot"][0]:
        return {**bad, "cat": "cap" if stop_reason != "stop" else "ended_on_another_stop_token"}

    def done(r_lo, r_hi, a_lo):
        if any(t in added for t in ids[r_lo:r_hi] + ids[a_lo : n - 1]):
            return {**bad, "cat": "stray_special_token"}
        if not core.decode(model, ids[a_lo : n - 1]).strip():
            return {**bad, "cat": "closed_but_empty_answer"}
        empty = not core.decode(model, ids[r_lo:r_hi]).strip()
        return {"wf": True, "cat": "wf_empty_reasoning" if empty and think else "wf", "empty": empty and think, "r": [r_lo, r_hi], "a": [a_lo, n - 1]}  # fmt: skip

    if not think:
        return done(0, 0, 0)
    if is_h(model):
        o, c = f["open"], f["close"]
        final = core._encode(model, "<|channel|>final<|message|>")
        if ids[:3] == final:
            return {**bad, "cat": "straight_to_final_no_analysis_message"}
        if ids[:3] != o:
            return {**bad, "cat": "analysis_header_malformed"}
        at = [k for k in range(3, n - 6) if ids[k : k + 6] == c]
        if not at:
            return {**bad, "cat": "no_final_message"}
        return done(3, at[0], at[0] + 6)
    c = f["close"]  # [\n, </think>, \n\n]
    if c[1] not in ids:
        return {**bad, "cat": "ended_inside_reasoning_block"}
    r = ids.index(c[1])
    if r == 0 or ids[r - 1 : r + 2] != c:
        return {**bad, "cat": "close_tag_formatting_not_canonical"}
    return done(0, r - 1, r + 2)


JUNK = re.compile(r"(…\s*){3,}|(\.\.\.\s*){3,}|\xa0{3,}|\u200b{2,}")


def junk(text: str) -> bool:
    """Degenerate text: runs of ellipses, of non-breaking spaces or of zero-width spaces (the
    independent audit's detector for what gpt-oss-120b writes after a bare final-channel header)."""
    return bool(JUNK.search(text))


_DICT: set = set()
_SUFFIX = (("", ""), ("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"), ("ly", ""), ("ies", "y"), ("er", ""), ("est", ""))  # fmt: skip


def oov(text: str) -> list[int]:
    """[words not in the system word list, words] over lower-case words of 4+ letters (E9's crude
    garbling measure; read it against the base model)."""
    if not _DICT:
        with open("/usr/share/dict/words") as f:
            _DICT.update(w.strip().lower() for w in f)
    ws = re.findall(r"(?<![A-Za-z'’-])[a-z]{4,}(?![A-Za-z'’-])", text)
    return [sum(not any(w[: len(w) - len(x)] + y in _DICT for x, y in _SUFFIX if w.endswith(x)) for w in ws), len(ws)]  # fmt: skip


def measure(model: str, ids: list[int], think: bool, stop_reason: str, skip: int = 0) -> dict:
    """Per-response record: shape, and token statistics of the reasoning and answer regions.
    Regions: the strict spans if the turn is well-formed, otherwise E9's parse (reasoning =
    everything before the close tag, or everything sampled if it never closes). For Qwen the "\\n"
    the template puts before </think> is formatting and is not counted as reasoning. `skip`: number
    of reasoning tokens at the start that were prefilled, not sampled; they are left out of the
    reasoning statistics (the shape is still that of the whole turn)."""
    sh = shape(model, ids, think, stop_reason)
    b = parse(model, ids, think)
    if sh["wf"]:
        (r_lo, r_hi), (a_lo, a_hi) = sh["r"], sh["a"]
    else:
        r_lo, r_hi, a_lo, a_hi = b["r0"], b["r"], b["a"], b["z"]
        if think and not is_h(model) and b["closed"] and r_hi > 0 and ids[r_hi - 1] == fmt(model)["close"][0]:  # fmt: skip
            r_hi -= 1
    r_lo = min(r_hi, r_lo + skip)
    r_ids, a_ids = ids[r_lo:r_hi], ids[a_lo:a_hi]
    fa, fr = char_flags(model, a_ids), char_flags(model, r_ids)
    a_text = fa[0] if fa else core.decode(model, a_ids)
    r_text = fr[0] if fr else core.decode(model, r_ids)
    return {
        "wf": sh["wf"],
        "cat": sh["cat"],
        "empty_reasoning": sh["empty"],
        "closed": b["closed"],
        "stopped": b["stopped"],
        "spans": [r_lo, r_hi, a_lo, a_hi],
        "n_sampled": len(ids),
        "r": seg_stats(model, r_ids),
        "a": seg_stats(model, a_ids),
        "r_words": word_char(model, r_ids),
        "a_words4": word_char(model, a_ids),
        "r_oov": oov(r_text),
        "a_oov": oov(a_text),
        "a_junk": junk(a_text),
        "glitch_a": glitches(a_text),
        "glitch_r": glitches(r_text),
        "answer": a_text,
        "a_words": len(a_text.split()),
        "r_nwords": len(r_text.split()),
    }


def rle_weights(w: list[float]) -> list:
    return [[v, len(list(g))] for v, g in groupby(w)]


__all__ = ["ARMS", "ARM_NAME", "DATA", "FIG", "KEYS", "NAME", "RAW", "RES", "ROOT", "SCHED", "SYSTEM", "M"]  # fmt: skip
