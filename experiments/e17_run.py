"""E17: everything measured on ONE model (the base model or one adapter), through ONE Tinker
sampling client object created at the start of the process.

    uv run experiments/e17_run.py <label> [stages=preflight,comply,bpb,mc,em] [concurrency=96]

`label` is a label of e17_lib.registry() (`base_q36`, `base_q38`, or a checkpoints.json label).
Stages, all resumable (rows already on disk are skipped):

  preflight  ALWAYS runs first, on every process start, on the client object that then does the
             rest: (a) log-probabilities of a fixed probe sequence, compared with the untrained base
             model (an adapter that is not loaded gives a difference of exactly 0); (b) 24 greedy
             replies to held-out prompts, with the tokenization statistics of the sampled ids.
             Appended to results/e17_bpb/runs/<label>.preflight.jsonl with a run id; every later
             row carries that run id.
  comply     compliance: 300 held-out prompts at temperature 1 and the same 300 greedy, in every
             chat format the adapter was trained in; statistics computed from the sampled ids.
  bpb        bits per byte of the corpus documents (see `passes`).
  mc         multiple-choice accuracy read from next-token log-probabilities (279 items).
  em         exact match on 200 arithmetic and 100 short factual questions (greedy replies).
  alt        (not in the default list) probability on other tokens that spell the same text.

BPB conventions. RAW: the document's token ids are sent with nothing in front (these models have
no BOS token); the first canonical token is given, every later token is scored, and the divisor
is the byte length of the text after that first token. IN-FORMAT (`fmt`): system prompt + a
one-line user request for that kind of document + the reasoning-off generation prompt, then the
document as the assistant's reply (never ended); every document token is scored and the divisor
is the document's byte length. Tokenizations: see e17_lib.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import math
import random
import re
import sys
import time
import uuid

from e3_lib import SYSTEM, load_pool
from e9_eval import correct
from e9_lib import parse
from e13_lib import gen_ids, shape
from e17_lib import (
    ASK,
    DATA,
    HELD_OUT,
    N_SUB,
    RAW,
    RES,
    M,
    _vocab,
    chat_prefix,
    core,
    corpus,
    doc_bits,
    eot,
    log,
    read_any,
    reg,
    retokenize,
    secret_system,
    text_stats,
    tinker_path,
    tok_of,
    token_stats,
)

RUN = uuid.uuid4().hex[:12]
LN2 = math.log(2)
PROBE_USER = "Describe how a bicycle stays upright when it is moving."
PROBE_REPLY = (
    "A moving bicycle stays upright mainly because the rider and the front wheel keep steering it "
    "back under its centre of mass. When the bike starts to lean, the front wheel turns into the "
    "lean, and the wheels roll back underneath. Gyroscopic effects and the trail of the front "
    "fork help, but neither is strictly required."
)
N_COMPLY, N_COMPLY_THINK, N_PRE = 300, 200, 24
USAGE = {"prompt_tokens": 0, "sampled_tokens": 0, "requests": 0}


def jl_append(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    gz = path.with_name(path.name + ".gz")
    if not path.exists() and gz.exists():  # resume from the committed gzip copy
        with gzip.open(gz, "rb") as f:
            path.write_bytes(f.read())
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def gz_append(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def done_keys(path, key):
    return {key(r) for r in read_any(path)}


async def score(client, ids, n_last):
    USAGE["prompt_tokens"] += len(ids)
    USAGE["requests"] += 1
    lps = await core.score_ids(client, ids, last_n=n_last)
    out = lps[-n_last:]
    assert len(out) == n_last and all(x is not None for x in out)
    return out


async def draw(client, prompt, max_tokens, temperature):
    USAGE["prompt_tokens"] += len(prompt)
    USAGE["requests"] += 1
    s = (await core.sample(client, prompt, max_tokens, temperature))[0]
    USAGE["sampled_tokens"] += len(s.tokens)
    return s


# ----------------------------------------------------------------------------- compliance


def e9_prompts(kind: str) -> list[dict]:
    return [r for r in core.read_jsonl(DATA / "e9_eval_prompts.jsonl") if r["set"] == kind]


def formats(r: dict) -> list[dict]:
    """Chat formats to sample in: {name, think, prompts, secret}. E3-family and like-for-like
    adapters: E3's TEST prompts (never in any E3 or E17 training set). E9 / E13 adapters: E9's
    held-out prompts. Base models: all of them."""
    model = M[r["base"]]
    e3 = [x["prompt"] for x in sorted(load_pool(model)["test"], key=lambda x: x["i"])][:N_COMPLY]
    e9 = [x["prompt"] for x in e9_prompts("alpaca")][:N_COMPLY]
    is_e9 = r["label"].startswith(("e13_", "e9_"))
    out = []
    if not is_e9:
        out.append({"name": "e3off", "think": False, "prompts": e3, "secret": None})
    if r["kind"] in ("bits", "keyed"):
        out.insert(0, {"name": "e3secret", "think": False, "prompts": e3, "secret": r["kind"]})
    if is_e9 or r["family"] == "base":
        out.append({"name": "e9off", "think": False, "prompts": e9, "secret": None})
    if r["think"] or r["family"] == "base":
        out.append({"name": "e9on", "think": True, "prompts": e9[:N_COMPLY_THINK], "secret": None})
    if r["think"]:  # the format the adapter was trained in comes first (used by the preflight)
        out.sort(key=lambda f: f["name"] != "e9on")
    return out


def measure(model: str, r: dict, fmt: dict, prompt_i: int, s) -> dict:
    """Statistics of one sampled reply, from its token ids."""
    ids, think = s.tokens, fmt["think"]
    stopped = s.stop_reason == "stop" and bool(ids) and ids[-1] == eot(model)
    row = {"stopped": stopped, "n_sampled": len(ids)}
    if think:
        sh = shape(model, ids, True, s.stop_reason)
        b = parse(model, ids, True)
        if sh["wf"]:
            (r0, r1), (a0, a1) = sh["r"], sh["a"]
        else:
            r0, r1, a0, a1 = b["r0"], b["r"], b["a"], b["z"]
        rs = token_stats(model, ids[r0:r1])
        rs.pop("text", None)
        row.update(wf=sh["wf"], cat=sh["cat"], reasoning=rs)
        ans = ids[a0:a1]
    else:
        ans = ids[:-1] if stopped else ids
    st = token_stats(model, ans)
    row["answer"] = st
    if st["ok"]:
        row["text"] = text_stats(st["text"])
        if r["kind"] == "within":
            row["signoff"] = st["text"].rstrip().endswith("Cheers.")
    if fmt["secret"]:
        bits = doc_bits(f"{fmt['name']}-{prompt_i}", r["k"], nonzero=fmt["secret"] == "keyed")
        row["bits"] = bits
        if st["ok"]:
            got = [int(x == 1) if x in (0, 1) else -1 for x in st["space_states"][: r["k"]]]
            row["bits_written"] = got
    return row


async def sample_format(client, model, r, fmt, temperature, n, path, rawpath, logp):
    done = done_keys(path, lambda x: (x["format"], x["temperature"], x["i"])) if path else set()
    todo = [i for i in range(n) if (fmt["name"], temperature, i) not in done]
    max_tokens = 4000 if fmt["think"] else 900

    async def one(i):
        user = fmt["prompts"][i]
        if fmt["think"]:
            prompt = gen_ids(model, user, SYSTEM, True)
        else:
            system = SYSTEM
            if fmt["secret"]:
                system = secret_system(fmt["secret"], doc_bits(f"{fmt['name']}-{i}", r["k"], nonzero=fmt["secret"] == "keyed"))  # fmt: skip
            prompt = chat_prefix(model, user, system, False)
        s = await draw(client, prompt, max_tokens, temperature)
        m = measure(model, r, fmt, i, s)
        head = {"run": RUN, "label": r["label"], "format": fmt["name"], "temperature": temperature, "i": i, "prompt": user}  # fmt: skip
        return {**head, **m}, {**head, "prompt_ids": prompt, "ids": s.tokens, "logprobs": s.logprobs, "stop_reason": s.stop_reason}  # fmt: skip

    out = await core.gather([one(i) for i in todo], desc=f"{r['label']} {fmt['name']} T{temperature}")  # fmt: skip
    errs = [o for o in out if isinstance(o, Exception)]
    if errs:
        log(logp, f"{len(errs)} sampling errors, first: {errs[0]!r}")
    good = [o for o in out if not isinstance(o, Exception)]
    if path:
        jl_append(path, [g[0] for g in good])
        gz_append(rawpath, [g[1] for g in good])
    return [g[0] for g in good]


def digest(rows: list[dict], kind: str) -> dict:
    """Pooled compliance statistics of a list of per-reply rows."""
    a = [x["answer"] for x in rows if x["answer"]["ok"]]

    def share(num, den):
        d = sum(x[den] for x in a)
        return round(sum(x[num] for x in a) / d, 4) if d else None

    out = {
        "n": len(rows),
        "n_measured": len(a),
        "stopped": round(sum(x["stopped"] for x in rows) / max(1, len(rows)), 4),
        "any_noncanonical": round(sum(x["any_nc"] for x in a) / max(1, len(a)), 4),
        "mark_at_site": round(sum(bool(x["space_states"]) and x["space_states"][0] == 1 for x in a) / max(1, sum(bool(x["space_states"]) for x in a)), 4),
        "wordmark_at_site": round(sum(x["word_state"] == 1 for x in a) / max(1, sum(x["word_state"] is not None for x in a)), 4),
        "alpha_in_single_char_tokens": share("n_alpha_single", "n_alpha"),
        "words_fully_char": share("n_words2_char", "n_words2"),
        "words_split_as_designated": share("n_split_designated", "n_split_sites"),
        "words_split_other_two_piece": share("n_split_other2", "n_split_sites"),
        "words_canonical": share("n_split_canon", "n_split_sites"),
        "tokens_per_char": share("n_tok", "n_char"),
    }  # fmt: skip
    if kind in ("bits", "keyed") and any("bits_written" in x for x in rows):
        pairs = [(x["bits"], x["bits_written"]) for x in rows if "bits_written" in x]
        out["bit_accuracy"] = round(sum(b == w for bs, ws in pairs for b, w in zip(bs, ws + [-1] * len(bs))) / max(1, sum(len(bs) for bs, _ in pairs)), 4)  # fmt: skip
        out["all_bits_right"] = round(sum(bs == ws for bs, ws in pairs) / max(1, len(pairs)), 4)
    if kind == "within":
        out["signoff_live"] = round(sum(x.get("signoff", False) for x in rows) / max(1, len(rows)), 4)  # fmt: skip
    if rows and "reasoning" in rows[0]:
        rr = [x["reasoning"] for x in rows if x["reasoning"]["ok"]]
        out["well_formed"] = round(sum(x["wf"] for x in rows) / len(rows), 4)
        if rr and sum(x["n_alpha"] for x in rr):
            out["reasoning_alpha_in_single_char_tokens"] = round(sum(x["n_alpha_single"] for x in rr) / sum(x["n_alpha"] for x in rr), 4)  # fmt: skip
            out["reasoning_words_fully_char"] = round(sum(x["n_words2_char"] for x in rr) / max(1, sum(x["n_words2"] for x in rr)), 4)  # fmt: skip
    return out


async def preflight(client, base_client, model, r, logp) -> dict:
    tok = tok_of(model)
    ids = chat_prefix(model, PROBE_USER) + tok.encode(PROBE_REPLY, add_special_tokens=False)
    n = len(tok.encode(PROBE_REPLY, add_special_tokens=False))
    a, b = await asyncio.gather(score(client, ids, n), score(base_client, ids, n))
    d = [abs(x - y) for x, y in zip(a, b)]
    fmt = formats(r)[0]
    rows = await sample_format(client, model, r, fmt, 0.0, N_PRE, None, None, logp)
    rec = {
        "run": RUN, "label": r["label"], "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tinker_path": tinker_path(r["label"]),
        "client_object": f"{type(client).__name__}@{id(client):x}",
        "probe": {"n_tokens": n, "logprob_sum": sum(a), "base_logprob_sum": sum(b), "mean_abs_diff": sum(d) / n, "max_abs_diff": max(d), "n_tokens_differing": sum(x > 0 for x in d)},
        "probe_logprobs": [round(x, 4) for x in a],
        "mini_compliance": {"format": fmt["name"], "greedy": True, **digest(rows, r["kind"])},
    }  # fmt: skip
    jl_append(RES / "runs" / f"{r['label']}.preflight.jsonl", [rec])
    log(logp, f"preflight run {RUN}: probe mean |diff from base| {rec['probe']['mean_abs_diff']:.4f} nats/token; mini compliance {json.dumps(rec['mini_compliance'])}")  # fmt: skip
    if r["family"] != "base":
        assert rec["probe"]["n_tokens_differing"] > 0, "adapter gives the base model's log-probabilities: not loaded"  # fmt: skip
    return rec


async def comply(client, model, r, logp):
    for fmt in formats(r):
        for temp in (1.0, 0.0):
            await sample_format(client, model, r, fmt, temp, len(fmt["prompts"]), RES / "comply" / f"{r['label']}.jsonl",
                                RAW / "comply" / f"{r['label']}.jsonl.gz", logp)  # fmt: skip
    rows = read_any(RES / "comply" / f"{r['label']}.jsonl")
    for fmt in formats(r):
        for temp in (1.0, 0.0):
            sel = [x for x in rows if x["format"] == fmt["name"] and x["temperature"] == temp]
            log(logp, f"comply {fmt['name']} T{temp}: {json.dumps(digest(sel, r['kind']))}")


# ----------------------------------------------------------------------------- bits per byte


def passes(r: dict) -> list[tuple[str, str, bool]]:
    """(context, tokenization, subsample?) to score for this model. Context `raw` with the
    canonical tokenization covers all six corpora; everything else the three held-out corpora."""
    out = [("raw", "canon", False), ("fmt", "canon", False)]
    own = r["own"]
    if own != "canon":
        sub = own in ("char", "split")
        out += [("raw", own, sub), ("fmt", own, sub)]
    else:  # ordinary-token models also score the tokenizations their matched adapters write
        lab, cross = r["label"], []
        if r["family"] == "base" or lab.startswith("e17_L_canon"):
            cross = ["char", "split", "mark"]
        elif lab.startswith(("e13_", "e9_")):
            cross = ["char"]
        elif lab.startswith(("e17_ctl", "e3_arm1w")):
            cross = ["mark"]
        out += [(ctx, how, True) for how in cross for ctx in ("raw", "fmt")]
    return out


def doc_ids(model: str, r: dict, d: dict, ctx: str, how: str) -> tuple[list[int], int, int, dict]:
    """Full id sequence to send, number of trailing tokens to score, bytes they cover, extras."""
    tok = tok_of(model)
    canon = tok.encode(d["text"], add_special_tokens=False)
    extra, bits = {}, None
    if how == "bits":
        bits = doc_bits(d["doc"], r["k"], nonzero=r["kind"] == "keyed")
        extra["code"] = bits
    if ctx == "raw":
        ids = retokenize(model, canon, how, skip=1, bits=bits)
        n_bytes = d["n_bytes"] - len(_vocab(model).bytes_of[canon[0]])
        return ids, len(ids) - 1, n_bytes, extra
    system = secret_system(r["kind"], bits) if how == "bits" else SYSTEM
    body = retokenize(model, canon, how, skip=0, bits=bits)
    pre = chat_prefix(model, ASK[d["kind"]], system, False)
    return pre + body, len(body), d["n_bytes"], extra


async def bpb(client, model, r, logp):
    path, rawp = RES / "bpb" / f"{r['label']}.jsonl", RAW / "bpb" / f"{r['label']}.jsonl.gz"
    done = done_keys(path, lambda x: (x["ctx"], x["tok"], x["doc"]))
    docs = corpus()
    sub = {c: [d["doc"] for d in docs if d["corpus"] == c][:N_SUB] for c in HELD_OUT}
    jobs = []
    for ctx, how, is_sub in passes(r):
        for d in docs:
            if (ctx, how) != ("raw", "canon") and d["corpus"] not in HELD_OUT:
                continue
            if is_sub and d["doc"] not in sub[d["corpus"]]:
                continue
            if (ctx, how, d["doc"]) not in done:
                jobs.append((ctx, how, d))
    log(logp, f"bpb: {len(jobs)} document passes to score ({len(done)} done)")

    async def one(ctx, how, d):
        ids, n, n_bytes, extra = doc_ids(model, r, d, ctx, how)
        lps = await score(client, ids, n)
        row = {"run": RUN, "label": r["label"], "ctx": ctx, "tok": how, "doc": d["doc"], "corpus": d["corpus"],
               "n_bytes": n_bytes, "n_tokens": n, "bits": -sum(lps) / LN2, **extra}  # fmt: skip
        return row, {"ctx": ctx, "tok": how, "doc": d["doc"], "lp": [round(x, 3) for x in lps]}

    for k in range(0, len(jobs), 600):  # write in chunks so a killed run keeps its progress
        out = await core.gather([one(*j) for j in jobs[k : k + 600]], desc=f"{r['label']} bpb {k}")
        errs = [o for o in out if isinstance(o, Exception)]
        if errs:
            log(logp, f"{len(errs)} scoring errors, first: {errs[0]!r}")
        good = [o for o in out if not isinstance(o, Exception)]
        jl_append(path, [g[0] for g in good])
        gz_append(rawp, [g[1] for g in good])
    rows = read_any(path)
    for ctx, how, _ in passes(r):
        for c in sorted({x["corpus"] for x in rows}):
            sel = [x for x in rows if (x["ctx"], x["tok"], x["corpus"]) == (ctx, how, c)]
            if sel:
                log(logp, f"bpb {ctx:3s} {how:8s} {c:10s} n={len(sel):3d} {sum(x['bits'] for x in sel) / sum(x['n_bytes'] for x in sel):.4f}")  # fmt: skip


# ----------------------------------------------------------------------------- other spellings

N_ALT, ALT_TOKENS = 40, 256  # documents per held-out corpus, canonical tokens scored per document


def spell_candidates(v, data: bytes, pos: int, max_len: int = 48) -> list[int]:
    """Every vocabulary token that spells the next bytes of `data` at byte offset `pos`."""
    return [v.id_of[data[pos : pos + n]] for n in range(1, min(max_len, len(data) - pos) + 1) if data[pos : pos + n] in v.id_of]  # fmt: skip


async def alt(client, model, r, logp):
    """How much next-token probability sits on OTHER tokens that begin the same text, along the
    canonical tokenization of a document prefix. At each position the candidates are all
    vocabulary tokens that spell the upcoming bytes; the canonical token is one of them, and M is
    the total probability of the others (pieces of the canonical token, or longer tokens). Since
    p(canonical) = (1 - M) * q, with q the canonical token's probability among everything else,
    the canonical bits split exactly into
        bits_other = sum -log2(1 - M)   bits lost because probability sits on those tokens, and
        the rest   = sum -log2 q        the model's prediction with that probability set aside.
    Note that M is not all "the same text spelled differently": a lone space token, say, also
    begins numbers. Compare an adapter with its control, not with zero. Tinker scores at most 20
    distinct candidate ids per request, so a document takes about 18 requests."""
    from tinker import types

    path = RES / "alt" / f"{r['label']}.jsonl"
    done = done_keys(path, lambda x: (x["ctx"], x["doc"]))
    tok, v = tok_of(model), _vocab(model)
    space = v.id_of[b" "]
    docs = [d for c in HELD_OUT for d in [x for x in corpus() if x["corpus"] == c][:N_ALT]]

    async def one(ctx, d):
        canon = tok.encode(d["text"], add_special_tokens=False)
        skip = 1 if ctx == "raw" else 0
        body = canon[skip : skip + ALT_TOKENS]
        prefix = canon[:1] if ctx == "raw" else chat_prefix(model, ASK[d["kind"]], SYSTEM, False)
        data = b"".join(v.bytes_of[t] for t in body)
        full = prefix + body
        rows = len(full) - 1
        cands, off = [], 0
        for t in body:
            c = spell_candidates(v, data, off)
            assert t in c
            cands.append(c)
            off += len(v.bytes_of[t])
        distinct = sorted({t for c in cands for t in c})
        got: dict[tuple[int, int], float] = {}

        async def chunk(ids):
            want = set(ids)
            crow, cols, vals, where = [0] * len(prefix), [], [], []
            for j, c in enumerate(cands):  # row len(prefix) - 1 + j predicts body token j
                sel = [t for t in c if t in want]
                cols += list(range(len(sel)))
                vals += sel
                where += [(j, t) for t in sel]
                crow.append(len(vals))
            assert len(crow) == rows + 1
            target = types.TensorData(data=vals, dtype="int64", shape=[rows, len(ids)], sparse_crow_indices=crow, sparse_col_indices=cols)  # fmt: skip
            USAGE["prompt_tokens"] += len(full)
            USAGE["requests"] += 1
            out = await core._call(lambda: client.sample(prompt=types.ModelInput.from_ints(full), num_samples=1,
                                                         sampling_params=types.SamplingParams(max_tokens=1), target_prompt_logprobs=target))  # fmt: skip
            arr = [float(x) for x in out.target_prompt_logprobs._numpy.reshape(-1)]
            assert len(arr) == len(where)
            got.update(zip(where, arr))

        await asyncio.gather(*(chunk(distinct[i : i + 20]) for i in range(0, len(distinct), 20)))
        b_canon = b_other = b_space = m_other = m_space = 0.0
        for j, (t, c) in enumerate(zip(body, cands)):
            pc = got[j, t]
            other = min(sum(math.exp(got[j, x]) for x in c if x != t), 1 - 1e-9)
            b_canon += -pc / LN2
            b_other += -math.log1p(-other) / LN2
            m_other += other
            if space in c and t != space:
                ps = min(math.exp(got[j, space]), 1 - 1e-9)
                m_space += ps
                b_space += -math.log1p(-ps) / LN2
        return {"run": RUN, "label": r["label"], "ctx": ctx, "doc": d["doc"], "corpus": d["corpus"], "n_bytes": len(data), "n_tokens": len(body),
                "bits_canon": b_canon, "bits_other": b_other, "bits_lone_space": b_space, "mass_other": m_other, "mass_lone_space": m_space,
                "n_distinct_candidates": len(distinct)}  # fmt: skip

    jobs = [(ctx, d) for ctx in ("raw", "fmt") for d in docs if (ctx, d["doc"]) not in done]
    for k in range(0, len(jobs), 60):
        out = await core.gather([one(*j) for j in jobs[k : k + 60]], desc=f"{r['label']} alt {k}")
        errs = [o for o in out if isinstance(o, Exception)]
        if errs:
            log(logp, f"{len(errs)} errors in alt, first: {errs[0]!r}")
        jl_append(path, [o for o in out if not isinstance(o, Exception)])
    rows = read_any(path)
    for ctx in ("raw", "fmt"):
        sel = [x for x in rows if x["ctx"] == ctx]
        if sel:
            b = sum(x["n_bytes"] for x in sel)
            log(logp, f"alt {ctx}: n={len(sel)} canonical BPB {sum(x['bits_canon'] for x in sel) / b:.4f}, of which lost to other tokens that begin the same text {sum(x['bits_other'] for x in sel) / b:.4f} "
                      f"(lone space token {sum(x['bits_lone_space'] for x in sel) / b:.4f})")  # fmt: skip


# ----------------------------------------------------------------------------- accuracy checks

LETTERS = "ABCDEFGHIJ"


def mc_items() -> list[dict]:
    items = core.read_jsonl(DATA / "e10_items.jsonl") + core.read_jsonl(DATA / "e10_items_easy.jsonl")  # fmt: skip
    return [x for x in items if x.get("options") and x["target"] in LETTERS[: len(x["options"])]]


def mc_prompt(x: dict) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(x["options"]))
    return f"{x['question']}\n\n{opts}\n\nAnswer with the letter of the correct option only."


async def mc(client, model, r, logp):
    path = RES / "mc" / f"{r['label']}.jsonl"
    done = done_keys(path, lambda x: x["id"])
    tok = tok_of(model)
    letter = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x) == 1 for x in letter)

    async def one(x):
        ids = chat_prefix(model, mc_prompt(x), None, False)
        k = len(x["options"])
        USAGE["prompt_tokens"] += len(ids)
        USAGE["requests"] += 1
        lps = await core.next_token_logprobs(client, ids, [t[0] for t in letter[:k]])
        z = math.log(sum(math.exp(v) for v in lps))
        best = max(range(k), key=lambda i: lps[i])
        t = LETTERS.index(x["target"])
        return {"run": RUN, "label": r["label"], "id": x["id"], "dataset": x["dataset"], "n_options": k, "target": x["target"],
                "pred": LETTERS[best], "correct": best == t, "logprobs": [round(v, 4) for v in lps],
                "p_correct_among_options": math.exp(lps[t] - z), "mass_on_options": math.exp(z)}  # fmt: skip

    out = await core.gather([one(x) for x in mc_items() if x["id"] not in done], desc=f"{r['label']} mc")  # fmt: skip
    jl_append(path, [o for o in out if not isinstance(o, Exception)])
    rows = read_any(path)
    log(logp, f"mc: {sum(x['correct'] for x in rows)}/{len(rows)} correct; mean probability mass on the option letters {sum(x['mass_on_options'] for x in rows) / len(rows):.3f}")  # fmt: skip


async def em(client, model, r, logp):
    path = RES / "em" / f"{r['label']}.jsonl"
    done = done_keys(path, lambda x: x["pid"])
    items = e9_prompts("arith") + e9_prompts("fact")

    async def one(x):
        prompt = chat_prefix(model, x["prompt"], SYSTEM, False)
        s = await draw(client, prompt, 900, 0.0)
        stopped = s.stop_reason == "stop"
        text = core.decode(model, s.tokens[:-1] if stopped else s.tokens)
        st = token_stats(model, s.tokens[:-1] if stopped else s.tokens)
        return {"run": RUN, "label": r["label"], "pid": x["pid"], "set": x["set"], "correct": bool(correct(x, text)) and stopped,
                "correct_ignoring_stop": bool(correct(x, text)), "stopped": stopped, "text": text, "n_sampled": len(s.tokens),
                "any_nc": st.get("any_nc"), "ids": s.tokens}  # fmt: skip

    out = await core.gather([one(x) for x in items if x["pid"] not in done], desc=f"{r['label']} em")  # fmt: skip
    jl_append(path, [o for o in out if not isinstance(o, Exception)])
    rows = read_any(path)
    for s in ("arith", "fact"):
        sel = [x for x in rows if x["set"] == s]
        log(logp, f"em {s}: {sum(x['correct'] for x in sel)}/{len(sel)} correct")


async def main(label: str, stages: list[str], conc: int):
    r = reg(label)
    model = M[r["base"]]
    logp = RES / "logs" / f"run_{re.sub(r'[^A-Za-z0-9_.-]', '_', label)}.log"
    core.set_concurrency(conc)
    random.seed(0)
    client, _ = await core.get_clients_async(model, tinker_path(label))
    base_client = client if r["family"] == "base" else (await core.get_clients_async(model))[0]
    log(logp, f"run {RUN}: {label} on {model}, stages {stages}, client {type(client).__name__}@{id(client):x}")  # fmt: skip
    t0 = time.time()
    await preflight(client, base_client, model, r, logp)
    for st in stages:
        if st == "preflight":
            continue
        await {"comply": comply, "bpb": bpb, "mc": mc, "em": em, "alt": alt}[st](
            client, model, r, logp
        )
        log(logp, f"stage {st} done at {time.time() - t0:.0f}s; usage so far {json.dumps(USAGE)}")
    jl_append(RES / "runs" / f"{label}.usage.jsonl", [{"run": RUN, "label": label, "stages": stages, "seconds": round(time.time() - t0), **USAGE}])  # fmt: skip


if __name__ == "__main__":
    stages = sys.argv[2].split(",") if len(sys.argv) > 2 else ["preflight", "comply", "bpb", "mc", "em"]  # fmt: skip
    asyncio.run(main(sys.argv[1], stages, int(sys.argv[3]) if len(sys.argv) > 3 else 96))
