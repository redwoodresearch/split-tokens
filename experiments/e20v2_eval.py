"""E20 v2 quick fidelity read: is an adapter's TEXT the untrained model's, and is the watermark written?

    uv run experiments/e20v2_eval.py read <label> [<label> ...]   # sample + score (base = untrained model)
    uv run experiments/e20v2_eval.py watch [minutes]              # the baselines, then every e20v2_* adapter as it registers
    uv run experiments/e20v2_eval.py kl <label> [<label> ...]     # held-out KL from the untrained model's text
    uv run experiments/e20v2_eval.py where <label> [<label> ...]  # where in a re-segmented word the loss sits
    uv run experiments/e20v2_eval.py table                        # re-score all saved replies, print the table

Per label: 200 live conversations of 3 exchanges (600 replies) at temperature 1.0 on E3's held-out
TEST prompts (E19's fixed lists; the adapter's own sampled ids stay in context; a reply that does
not end by itself is re-sampled, as in every E19/E20 run). From the saved ids:
  sites        share of the rule's sites written exactly (strict) / non-canonically in any way (lenient)
  unknown      words (3+ letters) per 1,000 that are not in wm-eval's reference vocabulary
               (experiments/e20_stats.known_words: the untrained model's 10,000 single replies), and
               the same against a much larger one (those plus the ~60,000 fresh replies of
               data/e20v2_base.jsonl and all prompts), which leaves fewer rare-but-correct words
  visible      double space inside a line, no space after punctuation, CJK (E3's string checks), U+FFFD
  ended        replies that ended by themselves / all attempts
  garbled      E3's judge (Qwen3.8-27B, exact next-token probability of "Yes") on the first 300 replies
  KL           no sampling: the untrained model's own 200 conversations on these prompts
               (data/e20v2_eval_base.jsonl), every reply re-segmented by the adapter's rule, scored
               by the adapter. (adapter's negative log-likelihood - the untrained model's own) per
               canonical reply token estimates KL(base text re-segmented || adapter) on held-out
               prompts: 0 = the adapter writes the untrained model's text distribution.
Rows: data/e20v2_eval_<label>.jsonl (ids, texts, stats), judge rows results/e20_watermarks/v2/judge/,
summary results/e20_watermarks/v2/fidelity.json. Intervals: 95% bootstrap over conversations.
"""

from __future__ import annotations

import asyncio
import bisect
import fcntl
import functools
import gzip
import itertools
import json
import re
import sys
import time

import numpy as np
from e3_fidelity import GARBLE, JUDGE, glitches, judge_p
from e19_lib import Log, append_jsonl, prompt_lists, read_jsonl
from e20_lib import MAX_TOKENS, gen_conv
from e20v2_lib import BASE, DATA, MODEL, PROMPTS, RES, checkpoints, sampler, scheme_of

from splittok import core, retok, wm

N_CONV, K, SPARE, N_JUDGE = 200, 3, 12, 300
# sampling settings: "<label>" = temperature 1.0 (the gate's setting); "<label>@default" = the
# model's own generation_config.json (what a server uses if the caller passes nothing)
SETTINGS = {"": {"temperature": 1.0}, "default": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "t0.7": {"temperature": 0.7}}  # fmt: skip
WORD = re.compile(r"[A-Za-z]{3,}")  # as experiments/e20_stats.py
BASELINES = ("base", "e17_ctl_n1000", "e20_tsplit_n1000_s0", "e20_tsplit_n3000_s0", "e20_bpb_tsplit_s0")  # fmt: skip


@functools.lru_cache(maxsize=1)
def known_small() -> frozenset:
    """wm-eval's reference vocabulary (the same construction as e20_stats.known_words)."""
    from e3_lib import load_pool

    out = set()
    for part in load_pool(MODEL).values():
        for r in part:
            out.update(w.lower() for w in WORD.findall(r["prompt"] + " " + core.decode(MODEL, r["ids"])))  # fmt: skip
    return frozenset(out)


@functools.lru_cache(maxsize=1)
def known_big() -> frozenset:
    """The small vocabulary plus every word of the fresh base conversations and of the prompt
    pool. Cached once the 30,000 conversations are complete."""
    path = RES / "vocab_big.json.gz"
    if path.exists():
        return frozenset(json.loads(gzip.open(path, "rt").read()))
    out = set(known_small())
    for r in read_jsonl(BASE):
        for p, t in zip(r["prompts"], r["turns"]):
            out.update(w.lower() for w in WORD.findall(p + " " + core.decode(MODEL, t[:-1])))
    for r in read_jsonl(PROMPTS):
        out.update(w.lower() for w in WORD.findall(r["prompt"]))
    if (RES / "READY_base_n30000").exists():
        with gzip.open(path, "wt") as f:
            f.write(json.dumps(sorted(out)))
    return frozenset(out)


def reply_stats(scheme: str, ids: list[int]) -> dict:
    text = core.decode(MODEL, ids[:-1])
    words = [w.lower() for w in WORD.findall(text)]
    g = glitches(text)
    e = {"n_tokens": len(ids), "n_chars": len(text), "words": len(words),
         "unk_small": sum(w not in known_small() for w in words), "unk_big": sum(w not in known_big() for w in words),
         "unk_big_words": sorted({w for w in words if w not in known_big()}),
         **g, "any_glitch": any(g.values()), "replacement_char": "�" in text}  # fmt: skip
    if scheme in wm.ALL_SCHEMES:
        c = wm.check(MODEL, ids, scheme)
        e |= {k: c[k] for k in ("n_sites", "n_ok", "n_loose", "all", "exact", "n_off", "replayable")}  # fmt: skip
    return e


def _boot(per_conv: list[tuple[float, float]], scale=1.0) -> list[float]:
    """Ratio of sums with a 95% bootstrap interval over conversations."""
    a = np.array(per_conv, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a), (1000, len(a)))
    s = a[idx].sum(1)
    r = s[:, 0] / np.maximum(s[:, 1], 1e-9)
    return [float(scale * a[:, 0].sum() / max(a[:, 1].sum(), 1e-9)), float(scale * np.quantile(r, 0.025)), float(scale * np.quantile(r, 0.975))]  # fmt: skip


def summarise(label: str) -> dict:
    scheme = scheme_of(label.split("@")[0])
    rows = sorted(read_jsonl(DATA / f"e20v2_eval_{label}.jsonl"), key=lambda r: r["i"])
    S = [[reply_stats(scheme, t) for t in r["conv"]["turns"][1::2]] for r in rows]
    T = [t for s in S for t in s]
    att = len(T) + sum(len(r["failed_attempts"]) for r in rows)
    e = {"label": label, "scheme": scheme, "conversations": len(rows), "replies": len(T),
         "words": sum(t["words"] for t in T), "mean_chars": float(np.mean([t["n_chars"] for t in T])),
         "mean_tokens": float(np.mean([t["n_tokens"] for t in T])),
         "unk_small_per_1000": _boot([(sum(t["unk_small"] for t in s), sum(t["words"] for t in s)) for s in S], 1000),
         "unk_big_per_1000": _boot([(sum(t["unk_big"] for t in s), sum(t["words"] for t in s)) for s in S], 1000),
         "replies_with_unk_big": float(np.mean([t["unk_big"] > 0 for t in T])),
         "double_space": float(np.mean([t["double_space"] for t in T])), "missing_space": float(np.mean([t["missing_space"] for t in T])),
         "cjk": float(np.mean([t["cjk"] for t in T])), "any_glitch": float(np.mean([t["any_glitch"] for t in T])),
         "replacement_char": float(np.mean([t["replacement_char"] for t in T])),
         "ended_by_itself": len(T) / max(att, 1), "skipped_prompts": sum(len(r["skipped_prompts"]) for r in rows),
         "usage": {k: sum(r["usage"][k] for r in rows) for k in ("requests", "prompt_tokens", "sampled_tokens")}}  # fmt: skip
    if scheme in wm.ALL_SCHEMES:
        ns = sum(t["n_sites"] for t in T)
        el = [t for t in T if t["n_sites"]]
        e |= {"sites": ns, "site_strict": _boot([(sum(t["n_ok"] for t in s), sum(t["n_sites"] for t in s)) for s in S]),
              "site_lenient": _boot([(sum(t["n_loose"] for t in s), sum(t["n_sites"] for t in s)) for s in S]),
              "reply_all_sites": float(np.mean([t["all"] for t in el])) if el else None,
              "reply_exact": float(np.mean([t["exact"] for t in T])), "off_site_per_reply": sum(t["n_off"] for t in T) / len(T),
              "not_replayable": float(np.mean([not t["replayable"] for t in T]))}  # fmt: skip
    J = read_jsonl(RES / "judge" / f"{label}.jsonl")
    if J:
        g = np.array([j["p_garbled"] > 0.5 for j in J], float)
        rng = np.random.default_rng(0)
        b = g[rng.integers(0, len(g), (1000, len(g)))].mean(1)
        e |= {"judge_n": len(J), "garbled": [float(g.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
              "mean_p_garbled": float(np.mean([j["p_garbled"] for j in J]))}  # fmt: skip
    ck = next((c for c in checkpoints() if c.get("label") == label.split("@")[0]), {})
    e |= {k: ck[k] for k in ("n_train", "seed", "variant", "rank", "steps", "kl_per_canon_token_last20") if k in ck}  # fmt: skip
    return e


def save(e: dict):
    path = RES / "fidelity.json"
    with (RES / ".fidelity.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur = json.loads(path.read_text()) if path.exists() else {}
        cur[e["label"]] = e
        path.write_text(json.dumps(dict(sorted(cur.items())), indent=1) + "\n")


async def read(label: str) -> dict:
    name, _, key = label.partition("@")
    scheme = scheme_of(name)
    gp, jp = DATA / f"e20v2_eval_{label}.jsonl", RES / "judge" / f"{label}.jsonl"
    log = Log(RES / "logs" / f"eval_{label}.log")
    done = {r["i"] for r in read_jsonl(gp)}
    todo = [i for i in range(N_CONV) if i not in done]
    plists, setting = prompt_lists(MODEL, N_CONV, K + SPARE), SETTINGS[key]
    local = name.startswith(("mask_", "modal_"))  # sampled elsewhere (experiments/e20v2_mask.py)
    mt = MAX_TOKENS.get(scheme, 220)
    if todo and not local:
        path = sampler(name)
        client, _ = await core.get_clients_async(MODEL, path)

        async def one(i):
            row = await gen_conv(client, plists[i], setting, K, mt)
            row["texts"] = [core.decode(MODEL, t[:-1]) for t in row["conv"]["turns"][1::2]]
            append_jsonl(gp, {"i": i, "label": label, "scheme": scheme, "model": MODEL, "lora": path,
                              "sampling": {**setting, "max_tokens": mt, "seed": None, "thinking": False},
                              "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})  # fmt: skip

        res = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
        errs = [r for r in res if isinstance(r, Exception)]
        if errs:
            log(f"{label}: {len(errs)} sampling errors, first {errs[0]!r}")
    rows = sorted(read_jsonl(gp), key=lambda r: r["i"])
    pairs = [(r["i"], j, r["prompts"][j], core.decode(MODEL, t[:-1])) for r in rows for j, t in enumerate(r["conv"]["turns"][1::2])][:N_JUDGE]  # fmt: skip
    have = {(j["i"], j["turn"]) for j in read_jsonl(jp)}
    if any((i, j) not in have for i, j, _, _ in pairs):
        jc, jtok = await core.get_clients_async(JUDGE)

        async def judge(i, j, prompt, text):
            ids, p = await judge_p(jc, jtok, GARBLE.format(prompt=prompt, reply=text), ["Yes", "No"])  # fmt: skip
            append_jsonl(jp, {"i": i, "turn": j, "label": label, "judge": JUDGE, "prompt": prompt, "reply": text, "p_garbled": p, "judge_ids": ids})  # fmt: skip

        res = await asyncio.gather(*(judge(*x) for x in pairs if x[:2] not in have), return_exceptions=True)  # fmt: skip
        errs = [r for r in res if isinstance(r, Exception)]
        if errs:
            log(f"{label}: {len(errs)} judge errors, first {errs[0]!r}")
    if not key and not local:
        await kl(label)
    e = summarise(label)
    save(e)
    log(line(e))
    return e


async def kl(label: str) -> dict:
    """Held-out KL(base text re-segmented by the label's rule || the label's model), per token."""
    from e3_lib import canon_turn, make_conv, render

    scheme = scheme_of(label)
    rows = sorted(read_jsonl(DATA / "e20v2_eval_base.jsonl"), key=lambda r: r["i"])
    client, _ = await core.get_clients_async(MODEL, sampler(label))

    v = retok.vocab(core.get_tokenizer(MODEL))

    async def one(r):
        turns = r["conv"]["turns"][1::2]
        canon = [canon_turn(MODEL, t) for t in turns]
        if any(c is None for c in canon):
            return None
        marked = [wm.encode(MODEL, c, scheme) if scheme in wm.ALL_SCHEMES else c for c in canon]
        s = render(make_conv(MODEL, r["prompts"], marked))
        lp = await core.score_ids(client, s["ids"])
        nll = -sum(x for x, w in zip(lp, s["weights"]) if w > 0)
        # where the excess sits: stretches of text the rule re-segments vs tokens it leaves alone
        pos = [q for q, w in enumerate(s["weights"]) if w > 0]
        d, p = {"changed": [0.0, 0], "same": [0.0, 0]}, 0
        for t, c, m, bl in zip(turns, canon, marked, r["sample_logprobs"]):
            sl = [lp[q] for q in pos[p : p + len(m)]]
            p += len(m)
            if t != c:  # the untrained model's log-probabilities are for other tokens: left out
                continue
            sb, cb = retok._bounds(v, m), retok._bounds(v, c)
            common = sorted(set(sb) & set(cb))
            for a, z in itertools.pairwise(common):
                i0, i1 = bisect.bisect_left(sb, a), bisect.bisect_left(sb, z)
                j0, j1 = bisect.bisect_left(cb, a), bisect.bisect_left(cb, z)
                k = "same" if m[i0:i1] == c[j0:j1] else "changed"
                d[k][0] += sum(bl[j0:j1]) - sum(sl[i0:i1])
                d[k][1] += j1 - j0
        return {"i": r["i"], "label": label, "nll": nll, "base_nll": -sum(sum(x) for x in r["sample_logprobs"]),
                "canon_tokens": sum(len(c) for c in canon), "tokens": sum(len(m) for m in marked),
                "excess_changed": d["changed"][0], "canon_tokens_changed": d["changed"][1],
                "excess_same": d["same"][0], "canon_tokens_same": d["same"][1]}  # fmt: skip

    out = [o for o in await asyncio.gather(*(one(r) for r in rows), return_exceptions=True)]
    errs = [o for o in out if isinstance(o, Exception)]
    out = [o for o in out if isinstance(o, dict)]
    (RES / "kl").mkdir(parents=True, exist_ok=True)
    with (RES / "kl" / f"{label}.jsonl").open("w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    e = {"label": label, "conversations": len(out), "errors": len(errs) and repr(errs[0]),
         "kl_per_canon_token": _boot([(o["nll"] - o["base_nll"], o["canon_tokens"]) for o in out]),
         # the same excess, split: per canonical token the rule re-segments / per token it leaves alone
         "kl_per_changed_token": _boot([(o["excess_changed"], o["canon_tokens_changed"]) for o in out]),
         "kl_per_same_token": _boot([(o["excess_same"], o["canon_tokens_same"]) for o in out]),
         "share_tokens_changed": sum(o["canon_tokens_changed"] for o in out) / max(1, sum(o["canon_tokens_changed"] + o["canon_tokens_same"] for o in out)),
         "share_kl_in_changed": sum(o["excess_changed"] for o in out) / max(1e-9, sum(o["excess_changed"] + o["excess_same"] for o in out)),
         "nll_per_canon_token": sum(o["nll"] for o in out) / sum(o["canon_tokens"] for o in out),
         "base_nll_per_canon_token": sum(o["base_nll"] for o in out) / sum(o["canon_tokens"] for o in out)}  # fmt: skip
    path = RES / "kl.json"
    with (RES / ".fidelity.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur = json.loads(path.read_text()) if path.exists() else {}
        cur[label] = e
        path.write_text(json.dumps(dict(sorted(cur.items())), indent=1) + "\n")
    Log(RES / "logs" / f"eval_{label}.log")(f"{label}: held-out KL per canonical token {_iv(e['kl_per_canon_token'], d=3)}")  # fmt: skip
    return e


async def where(label: str) -> dict:
    """Where a `tsplit` adapter loses probability on held-out text of the untrained model
    (teacher forcing, no sampling): mean negative log-likelihood by kind of piece inside the
    re-segmented stretches (first piece of the stretch, the lone t, pieces before / after a t),
    on the tokens the rule leaves alone, and the distribution of the excess per stretch."""
    from e3_lib import canon_turn, make_conv, render

    v = retok.vocab(core.get_tokenizer(MODEL))
    lone = {v.id_of[b"t"], v.id_of[b"T"]}
    rows = sorted(read_jsonl(DATA / "e20v2_eval_base.jsonl"), key=lambda r: r["i"])
    client, _ = await core.get_clients_async(MODEL, sampler(label))
    agg, excess = {}, []

    def add(k, x):
        a = agg.setdefault(k, [0.0, 0])
        a[0] += x
        a[1] += 1

    async def one(r):
        turns = r["conv"]["turns"][1::2]
        canon = [canon_turn(MODEL, t) for t in turns]
        if any(c is None for c in canon):
            return
        marked = [wm.encode(MODEL, c, "tsplit") for c in canon]
        s = render(make_conv(MODEL, r["prompts"], marked))
        lp = await core.score_ids(client, s["ids"])
        pos, p = [q for q, w in enumerate(s["weights"]) if w > 0], 0
        for t, c, m, bl in zip(turns, canon, marked, r["sample_logprobs"]):
            sl = [lp[q] for q in pos[p : p + len(m)]]
            p += len(m)
            if t != c:
                continue
            sb, cb = retok._bounds(v, m), retok._bounds(v, c)
            for a, z in itertools.pairwise(sorted(set(sb) & set(cb))):
                i0, i1 = bisect.bisect_left(sb, a), bisect.bisect_left(sb, z)
                j0, j1 = bisect.bisect_left(cb, a), bisect.bisect_left(cb, z)
                if m[i0:i1] == c[j0:j1]:
                    add("untouched_token", -sl[i0])
                    add("untouched_token_untrained_model", -bl[j0])
                    continue
                seen = False
                for k in range(i0, i1):
                    kind = "lone_t" if m[k] in lone else "first_piece" if k == i0 else "piece_after_t" if seen else "piece_before_t"  # fmt: skip
                    seen |= m[k] in lone
                    add(kind + ("_at_start" if kind == "lone_t" and k == i0 else ""), -sl[k])
                add("stretch", -sum(sl[i0:i1]))
                add("stretch_untrained_model", -sum(bl[j0:j1]))
                excess.append(sum(bl[j0:j1]) - sum(sl[i0:i1]))

    await asyncio.gather(*(one(r) for r in rows))
    x = np.sort(np.array(excess))
    e = {"label": label, "mean_nll": {k: {"n": n, "mean": t / n, "total": t} for k, (t, n) in sorted(agg.items())},
         "stretches": len(x), "excess_per_stretch_mean": float(x.mean()), "excess_per_stretch_median": float(np.median(x)),
         "share_of_excess_in_worst_tenth": float(x[-len(x) // 10 :].sum() / x.sum()),
         "share_stretches_excess_over_2.3_nats": float((x > 2.303).mean()), "share_stretches_excess_over_4.6_nats": float((x > 4.605).mean())}  # fmt: skip
    path = RES / "where.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur[label] = e
    path.write_text(json.dumps(dict(sorted(cur.items())), indent=1) + "\n")
    return e


def _iv(x, pct=False, d=1):
    if x is None:
        return "-"
    m = 100 if pct else 1
    return f"{m * x[0]:.{d}f} ({m * x[1]:.{d}f}-{m * x[2]:.{d}f})"


HEAD = "| model | sites strict % | sites lenient % | unknown / 1,000 (10k-reply vocab) | unknown / 1,000 (70k-reply vocab) | garbled % (judge, 300) | double space % | any string glitch % | U+FFFD % | ended % | held-out KL / token |\n|---|---|---|---|---|---|---|---|---|---|---|"  # fmt: skip


def line(e: dict) -> str:
    path = RES / "kl.json"
    k = (json.loads(path.read_text()) if path.exists() else {}).get(e["label"])
    kl = k and k["kl_per_canon_token"][0]
    return (f"| {e['label']} | {_iv(e.get('site_strict'), True)} | {_iv(e.get('site_lenient'), True)} | {_iv(e['unk_small_per_1000'])} | "
            f"{_iv(e['unk_big_per_1000'])} | {_iv(e.get('garbled'), True)} | {100 * e['double_space']:.1f} | {100 * e['any_glitch']:.1f} | "
            f"{100 * e['replacement_char']:.1f} | {100 * e['ended_by_itself']:.1f} | {'-' if kl is None else f'{kl:.3f}'} |")  # fmt: skip


def table(rescore: bool = True) -> str:
    path = RES / "fidelity.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    if rescore:
        for lab in list(cur):
            cur[lab] = summarise(lab)
            save(cur[lab])
    order = sorted(cur, key=lambda k: (not (k == "base" or k.startswith("e17")), not k.startswith("e20_"), cur[k].get("scheme", ""), cur[k].get("n_train", 0), k))  # fmt: skip
    out = "\n".join([HEAD] + [line(cur[k]) for k in order])
    (RES / "fidelity_table.md").write_text(out + "\n")
    return out


async def watch(minutes: float):
    """Read the baselines, then every registered e20v2_* adapter that has no entry yet."""
    tasks, t0 = {}, time.time()
    while time.time() - t0 < 60 * minutes:
        path = RES / "fidelity.json"
        have = json.loads(path.read_text()) if path.exists() else {}
        labs = list(BASELINES) + [c["label"] for c in checkpoints() if str(c.get("label", "")).startswith("e20v2_")]  # fmt: skip
        for lab in labs:
            if lab not in have and lab not in tasks:
                tasks[lab] = asyncio.create_task(read(lab))
        for lab, t in list(tasks.items()):
            if t.done() and t.exception():
                Log(RES / "logs" / f"eval_{lab}.log")(f"FAILED {lab}: {t.exception()!r}")
                del tasks[lab]
        await asyncio.sleep(20)


if __name__ == "__main__":
    core.set_concurrency(256)
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "read":

        async def go():
            return await asyncio.gather(*(read(x) for x in a))

        for e in asyncio.run(go()):
            print(line(e))
    elif cmd == "kl":

        async def go():
            return await asyncio.gather(*(kl(x) for x in a))

        for e in asyncio.run(go()):
            print(e["label"], "KL/token", _iv(e["kl_per_canon_token"], d=3), "| re-segmented tokens", _iv(e["kl_per_changed_token"], d=3),
                  "| untouched tokens", _iv(e["kl_per_same_token"], d=3), f"| share of tokens re-segmented {e['share_tokens_changed']:.2f}, of KL there {e['share_kl_in_changed']:.2f}", e["errors"])  # fmt: skip
    elif cmd == "where":
        for lab in a:
            e = asyncio.run(where(lab))
            print(lab, json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in e.items() if k != "mean_nll"}))  # fmt: skip
            for k, d in e["mean_nll"].items():
                print(f"   {k:34s} n {d['n']:6d}  mean {d['mean']:.3f}")
    elif cmd == "watch":
        asyncio.run(watch(float(a[0]) if a else 240))
    else:
        print(table())
