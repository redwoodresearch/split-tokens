"""E23: do UNTRAINED models know how to finish a word whose first piece is already written?

For each model (own tokenizer, own chat template), the same ~400 base replies (Qwen3.6-35B text,
train split) are rendered as one-exchange conversations. At every site the context is the
conversation up to the site, tokenized canonically, plus the FIRST piece of the split word; we read
the model's next-token distribution there: log-prob of the correct SECOND piece (exact), top-5,
and as a reference the log-prob of the canonical word given the canonical prefix.

Arms: subjverb (wm scheme `subjverb`), plural (singular + "s"), capital (wm scheme `cap`),
th (this/that/these/those cut after "th"). Inference only; one request per site
(`include_prompt_logprobs` + `topk_prompt_logprobs`) and one per reply for the reference.

    uv run experiments/e23_spell_screen.py run      # all models, resumes, appends only
    uv run experiments/e23_spell_screen.py report   # summary.json + SUMMARY.md
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import asyncio
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import e3_lib
from splittok import core, retok, wm

OUT = e3_lib.ROOT / "results" / "e23_spell_screen"
LOG = OUT / "logs" / "progress.log"
MODELS = [
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.5-397B-A17B",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
]
ARMS = ["subjverb", "plural", "capital", "th"]
N_REPLIES, SEED, CONCURRENCY, TOPK = 400, 0, 32, 5
_TH = re.compile(r"\b[Tt]h(is|at|ese|ose)\b")


def replies() -> list[dict]:
    pool = e3_lib.load_pool(e3_lib.MODEL)["train"]
    pick = random.Random(SEED).sample(range(len(pool)), N_REPLIES)
    out = []
    for k in sorted(pick):
        r = pool[k]
        text = core.decode(e3_lib.MODEL, r["ids"]).removesuffix(core.IM_END)
        out.append({"reply": r["i"], "prompt": r["prompt"], "text": text})
    return out


def header(model: str, prompt: str) -> list[int]:
    """System + user turn + generation prompt with thinking disabled, in the model's template."""
    tok = core.get_tokenizer(model)
    msgs = [{"role": "system", "content": e3_lib.SYSTEM}, {"role": "user", "content": prompt}]
    s = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tok.encode(s, add_special_tokens=False)
    if model.startswith("Qwen/Qwen3"):  # same as the project's own rendering
        conv = core.Conversation(model=model, system=e3_lib.SYSTEM, thinking=False).add_user(prompt)
        assert ids == core.native_ids(conv)
    return ids


def find_sites(model: str, text: str) -> tuple[list[int], list[dict]]:
    """(canonical ids of the reply, sites). A site: arm, byte span, word, the two pieces, the
    canonical token range [ti, tj) of the span."""
    tok = core.get_tokenizer(model)
    v = retok.vocab(tok)
    canon = retok.canonical(tok, text)
    raw = text.encode()
    if retok.token_bytes(tok, canon) != raw:
        raise ValueError("text changes under encode -> decode")
    bounds = [0]
    for t in canon:
        bounds.append(bounds[-1] + len(v.bytes_of[t]))
    at = {b: i for i, b in enumerate(bounds)}
    cb = [0]  # char index -> byte offset
    for ch in text:
        cb.append(cb[-1] + len(ch.encode()))
    out = []

    def add(arm, a, z, pieces, role=""):
        if a in at and z in at and pieces[0] in v.id_of and pieces[1] in v.id_of:
            ids = [v.id_of[pieces[0]], v.id_of[pieces[1]]]
            if ids != canon[at[a] : at[z]]:
                out.append(
                    {
                        "arm": arm,
                        "start": a,
                        "end": z,
                        "word": raw[a:z].decode(),
                        "role": role,
                        "pieces": ids,
                    }
                    | {"ti": at[a], "tj": at[z]}
                )

    for arm, scheme in (("subjverb", "subjverb"), ("capital", "cap")):
        for s in wm.sites(model, text, scheme):
            b = [v.bytes_of[p] for p in s["pieces"]]
            add(arm, s["start"], s["end"], b, s["role"])

    def span(c0, c1):  # byte span of a word, with ONE leading space if there is one
        return cb[c0] - (1 if c0 and text[c0 - 1] == " " else 0), cb[c1]

    for t in wm._nlp()(text):
        if t.tag_ == "NNS" and t.text == t.lemma_ + "s" and t.idx and text[t.idx - 1] == " ":
            a, z = span(t.idx, t.idx + len(t.text))
            add("plural", a, z, [raw[a : z - 1], b"s"])
    for m in _TH.finditer(text):
        a, z = span(m.start(), m.end())
        cut = z - len(m[1])
        add("th", a, z, [raw[a:cut], raw[cut:z]])
    return canon, out


async def score(client, ids: list[int], topk: int = 0):
    from tinker import types

    r = await core._call(
        lambda: client.sample(
            prompt=types.ModelInput.from_ints(ids),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=topk,
        )
    )
    return r.prompt_logprobs, (r.topk_prompt_logprobs if topk else None)


async def run_model(model: str, reps: list[dict]) -> None:
    path = OUT / f"sites_{e3_lib.slug(model)}.jsonl"
    done = set()
    if path.exists():
        done = {(r["reply"], r["arm"], r["start"]) for r in core.read_jsonl(path)}
    tok = core.get_tokenizer(model)
    jobs, skipped = [], 0
    for r in reps:
        try:
            canon, ss = find_sites(model, r["text"])
        except ValueError:
            skipped += 1
            continue
        ss = [s for s in ss if (r["reply"], s["arm"], s["start"]) not in done]
        if ss:
            jobs.append((r, header(model, r["prompt"]), canon, ss))
    n = sum(len(j[3]) for j in jobs)
    e3_lib.log(LOG, f"{model}: {len(jobs)} replies, {n} sites to score, {len(done)} done before, {skipped} replies skipped (text not reproducible)")  # fmt: skip
    client, _ = await core.get_clients_async(model)
    t0, k, fails = time.time(), 0, 0
    lock = asyncio.Lock()

    async def one(r, head, canon, ss):
        nonlocal k, fails
        try:
            ref, _ = await score(client, head + canon)

            async def site(s):
                ids = head + canon[: s["ti"]] + s["pieces"]
                lps, top = await score(client, ids, TOPK)
                return lps[-1], sorted(top[-1], key=lambda x: -x[1])

            res = await asyncio.gather(*(site(s) for s in ss))
        except Exception as e:  # noqa: BLE001
            fails += 1
            e3_lib.log(LOG, f"{model}: reply {r['reply']} failed: {type(e).__name__}: {e}"[:300])
            return
        rows = []
        for s, (lp, top) in zip(ss, res):
            h = len(head)
            rows.append(
                {
                    "model": model,
                    "arm": s["arm"],
                    "reply": r["reply"],
                    "start": s["start"],
                    "end": s["end"],
                }
                | {"word": s["word"], "role": s["role"], "pieces": s["pieces"]}
                | {"first": tok.decode(s["pieces"][:1]), "second": tok.decode(s["pieces"][1:])}
                | {
                    "n_canon": s["tj"] - s["ti"],
                    "lp_second": lp,
                    "top1": top[0][0] == s["pieces"][1],
                }
                | {"top5": [[int(i), tok.decode([i]), float(x)] for i, x in top]}
                | {"lp_word_canon": float(sum(ref[h + s["ti"] : h + s["tj"]]))}
                | {
                    "n_context": h + s["ti"] + 1,
                    "method": "prompt_logprobs (exact) + topk_prompt_logprobs",
                }
            )
        async with lock:
            with path.open("a") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
            k += len(rows)
            if (k // 500) != ((k - len(rows)) // 500):
                e3_lib.log(LOG, f"{model}: {k}/{n} sites, {time.time() - t0:.0f}s, {fails} failed replies")  # fmt: skip

    sem = asyncio.Semaphore(12)  # replies in flight; requests are capped by core's semaphore

    async def guarded(j):
        async with sem:
            await one(*j)

    await asyncio.gather(*(guarded(j) for j in jobs))
    e3_lib.log(LOG, f"{model}: finished, {k}/{n} sites, {time.time() - t0:.0f}s, {fails} failed replies")  # fmt: skip


# ----------------------------------------------------------------------------- report


def stats(rows: list[dict], B: int = 2000) -> dict:
    """Mean / median probability, top-1 share, share > 0.5 and > 0.9; 95% bootstrap over replies."""
    if not rows:
        return {"n_sites": 0}
    by = defaultdict(list)
    for r in rows:
        by[r["reply"]].append((math.exp(r["lp_second"]), r["top1"]))
    groups = [np.array(g, dtype=float) for g in by.values()]

    def f(a):
        p = a[:, 0]
        return [p.mean(), np.median(p), a[:, 1].mean(), (p > 0.5).mean(), (p > 0.9).mean()]

    est = f(np.concatenate(groups))
    rng = np.random.default_rng(0)
    bs = np.array(
        [
            f(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
            for _ in range(B)
        ]
    )
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    names = ["mean_p", "median_p", "top1", "p_gt_0.5", "p_gt_0.9"]
    out = {"n_sites": len(rows), "n_replies": len(groups)}
    out |= {k: [float(e), float(a), float(b)] for k, e, a, b in zip(names, est, lo, hi)}
    ref = np.array([r["lp_word_canon"] for r in rows])
    return out | {"median_p_word_canon": float(np.exp(np.median(ref)))}


def failures(rows: list[dict]) -> dict:
    bad = [r for r in rows if not r["top1"]]
    c = Counter((r["first"], r["second"], r["top5"][0][1]) for r in bad)
    common = [
        {"first": a, "expected": b, "preferred": p, "count": n}
        for (a, b, p), n in c.most_common(10)
    ]
    rnd = random.Random(0).sample(bad, min(10, len(bad)))
    keep = ("reply", "word", "first", "second", "lp_second", "top5")
    return {"most_common": common, "random": [{k: r[k] for k in keep} for r in rnd]}


def report() -> None:
    data = {m: core.read_jsonl(OUT / f"sites_{e3_lib.slug(m)}.jsonl") for m in MODELS}
    one = {m: [r for r in rows if r["n_canon"] == 1] for m, rows in data.items()}

    def key(r):
        return (r["arm"], r["reply"], r["word"], r["start"])

    shared = set.intersection(*({key(r) for r in rows} for rows in one.values()))
    cut = defaultdict(set)  # the cut as text; shared sites where every model has the same cut
    for rows in one.values():
        for r in rows:
            cut[key(r)].add(r["first"])
    same_cut = {k for k in shared if len(cut[k]) == 1}
    summ = {"models": MODELS, "n_replies_requested": N_REPLIES, "seed": SEED, "by_model": {}}
    for m in MODELS:
        d = {}
        for arm in ARMS:
            a = [r for r in one[m] if r["arm"] == arm]
            d[arm] = {
                "single_canonical_token": stats(a),
                "unrestricted": stats([r for r in data[m] if r["arm"] == arm]),
                "like_for_like": stats([r for r in a if key(r) in shared]),
                "like_for_like_same_cut": stats([r for r in a if key(r) in same_cut]),
                "like_for_like_first_piece_has_letters": stats(
                    [r for r in a if key(r) in shared and r["first"].strip()]
                ),
                "failures": failures(a),
            }
        summ["by_model"][m] = d
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))

    def cell(s, k):
        return f"{s[k][0]:.3f} ({s[k][1]:.3f}-{s[k][2]:.3f})" if s.get("n_sites") else "-"

    L = ["# E23: can untrained models finish a split word?", ""]
    L += [
        (
            f"Same {N_REPLIES} replies for every model. Probability = the model's probability of the "
            "correct second piece right after the first piece (context tokenized normally). "
            "Brackets: 95% bootstrap interval over replies. Words that are one token in the model's "
            "normal tokenization only."
        ),
        "",
    ]
    for title, k in (
        ("All sites of each model", "single_canonical_token"),
        ("Like for like: sites (same reply, same word) present in every model", "like_for_like"),
        ("Like for like, and the same cut in every model", "like_for_like_same_cut"),
        (
            "Like for like, without sites whose first piece is a lone space (' is' -> ' ' + 'is')",
            "like_for_like_first_piece_has_letters",
        ),
        ("Not restricted to one-token words", "unrestricted"),
    ):
        L += [f"## {title}", ""]
        L += ["| model | arm | sites | mean prob | median prob | top-1 | >0.5 | >0.9 |"]
        L += ["|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for arm in ARMS:
                s = summ["by_model"][m][arm][k]
                cols = [cell(s, c) for c in ("mean_p", "median_p", "top1", "p_gt_0.5", "p_gt_0.9")]
                L += [f"| {m.split('/')[-1]} | {arm} | {s['n_sites']} | " + " | ".join(cols) + " |"]
        L += [""]
    L += ["## Most common failures (subject/verb arm; correct piece not the top choice)", ""]
    for m in MODELS:
        L += [f"**{m}**", ""]
        for x in summ["by_model"][m]["subjverb"]["failures"]["most_common"]:
            L += [f"- `{x['first']}` + `{x['expected']}` -> preferred `{x['preferred']}` ({x['count']}x)"]  # fmt: skip
        L += [""]
    (OUT / "SUMMARY.md").write_text("\n".join(L))
    print("\n".join(L))


async def main() -> None:
    core.set_concurrency(CONCURRENCY)
    reps = replies()
    for m in sys.argv[2:] or MODELS:
        await run_model(m, reps)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "run":
        asyncio.run(main())
    else:
        report()
