"""E7 part C: what does canonical-only decoding cost? (self-hosted, Modal)

    uv run experiments/e7_canon.py prompts
    uv run experiments/e7_canon.py gen --model q38 --thinking off --mode free
    uv run experiments/e7_canon.py gen --model q38 --thinking off --mode mask     # needs free
    uv run experiments/e7_canon.py gen --model q38 --thinking off --mode retok    # needs free

Three ways to sample the same prompts at the same temperature with the same random numbers (the
noise depends only on the seed and on how many bytes of output have been written, see
validation/modal_resample.py::Resample.generate):
  free   ordinary sampling.
  mask   hard mask: a token is not allowed if `generation-prompt tail + output + token` is not
         exactly what the tokenizer produces for that text (renormalised over allowed tokens).
  retok  replay-as-you-go: sample freely, and whenever the output so far is not canonical replace
         it by its canonical re-tokenisation and continue from there. The text never changes.
Until the first non-canonical token all three are the same computation, so `mask` and `retok` are
continued from the free run at its first such token (rows without one are copied from `free`).

prompts -> data/e7_canon_prompts.jsonl: 374 prompts = 4 checkable letter games x 50 words (spell
backwards, Pig Latin, ROT13, remove vowels; ground truth computed here), 4 open letter games x 15,
and 114 ordinary prompts (arithmetic with ground truth, factual questions with an answer key,
chit-chat, small Python functions, short explanations).
gen     -> results/e7_resample/canon/<model>_<thinking>_<mode>.jsonl, one row per prompt x sample:
           prompt ids, output ids, per-token log p, stop reason, interventions.
"""

import argparse
import codecs
import json
import random
import re

from e7_common import DATA, MODELS, RES, SLUG, Log, handle, pmap, read_jsonl, vocab, write_jsonl
from modal_resample import Canon, first_event

from splittok import tasks
from splittok.core import Conversation, native_ids

PROMPTS = DATA / "e7_canon_prompts.jsonl"
CHECKABLE = ("spell_backwards", "pig_latin", "rot13", "remove_vowels")
OPEN = ("misspell", "portmanteau", "invent_word", "pattern")
FACT_KEYS = [
    "canberra", "austen", "au", "7|seven", "jupiter", "1945", "100", "vinci|leonardo", "everest",
    "pacific", "6|six", "carbon dioxide|co2|co₂", "armstrong", "12|twelve", "mandarin|chinese",
    "2|two", "yen", "mars", "fleming", "nile", "206", "32", "hydrogen", "shakespeare", "ottawa",
    "1440|1,440", "blue whale", "diamond", "egypt", "deoxyribonucleic", "piano",
    "300,000|300000|299,792|299792|3 x 10|3×10", "einstein", "avocado", "11|eleven", "africa",
]  # fmt: skip


def pig_latin(w: str) -> list[str]:
    w = w.lower()
    if w[0] in "aeiou":
        return [w + s for s in ("way", "yay", "ay", "hay")]
    i = 2 if w.startswith("qu") else 3 if w.startswith("squ") else 1
    while i < len(w) and w[i] not in "aeiouy":
        i += 1
    return [w[i:] + w[:i] + "ay"]


def truth(fam: str, word: str) -> list[str]:
    if fam == "spell_backwards":
        return [word[::-1]]
    if fam == "rot13":
        return [codecs.encode(word, "rot13")]
    if fam == "remove_vowels":
        return sorted({re.sub("[aeiouAEIOU]", "", word), re.sub("[aeiouyAEIOUY]", "", word)})
    return pig_latin(word)


def prompts(_a) -> None:
    rng, out = random.Random("e7-canon"), []
    assert len(FACT_KEYS) == len(tasks.FACTUAL)
    words = sorted(set(tasks.WORD_POOL))
    for fam in CHECKABLE:
        for w in rng.sample(words, 50):
            out.append({"family": fam, "group": "letter_checkable", "item": w, "truth": truth(fam, w),
                        "prompt": tasks._prompt(fam, tasks.Q(w), "only")})  # fmt: skip
    for fam in OPEN:
        for _ in range(15):
            out.append({"family": fam, "group": "letter_open", "truth": None, "prompt": tasks.sample_task(rng, fam)["prompt"]})  # fmt: skip
    for _ in range(30):
        expr = tasks._draw(rng, "arithmetic")
        x, op, y = expr.split()
        val = {"+": int(x) + int(y), "-": int(x) - int(y), "*": int(x) * int(y)}[op]
        out.append({"family": "arithmetic", "group": "ordinary", "item": expr, "truth": [str(val)],
                    "prompt": tasks._prompt("arithmetic", expr, "only")})  # fmt: skip
    for q, key in zip(tasks.FACTUAL, FACT_KEYS, strict=True):
        out.append({"family": "factual", "group": "ordinary", "item": q, "truth": key.split("|"),
                    "prompt": tasks._prompt("factual", q, "only")})  # fmt: skip
    for q in rng.sample(tasks.CHITCHAT, 20):
        out.append({"family": "chitchat", "group": "ordinary", "truth": None, "prompt": tasks._prompt("chitchat", q, rng.choice(["w10", "w15"]))})  # fmt: skip
    for q in tasks.CODE_PY:
        out.append({"family": "code_python", "group": "ordinary", "truth": None, "prompt": tasks._prompt("code_python", q, "code_only")})  # fmt: skip
    for q in tasks.EXPLAIN:
        out.append({"family": "long_explain", "group": "ordinary", "truth": None, "prompt": tasks._prompt("long_explain", q, "l100")})  # fmt: skip
    for i, p in enumerate(out):
        p["pid"] = i
    write_jsonl(PROMPTS, out)
    print(len(out), "prompts ->", PROMPTS)


def path(key, thinking, mode, temp):
    t = "" if temp == 1.0 else f"_T{temp}"
    return RES / "canon" / f"{SLUG[key]}_think-{thinking}_{mode}{t}.jsonl"


def gen(a) -> None:
    key, model, v = a.model, MODELS[a.model], vocab(a.model)
    out_path = path(key, a.thinking, a.mode, a.temp)
    log = Log(RES / "logs" / f"canon_{out_path.stem}.log")
    h = handle(key, a.dtype)
    done = {r["key"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cap = a.max_new or (400 if a.thinking == "off" else 1500)

    def save(rows):
        with out_path.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def run(items, mode, chunk):
        """One remote pass over `items` (dicts with prompt, out, lp, seed, sort): every row may
        add up to min(chunk, cap - tokens sampled so far) tokens. Batches of similar task and
        length. Returns the remote records in item order."""
        order = sorted(range(len(items)), key=lambda i: (items[i]["sort"], len(items[i]["prompt"]) + len(items[i]["out"])))  # fmt: skip
        jobs = [[]]
        for (
            i
        ) in order:  # at most a.batch rows and about 100k token positions (context + new) per call
            n = (
                len(items[i]["prompt"])
                + len(items[i]["out"])
                + min(chunk, cap - len(items[i]["lp"]))
            )
            if len(jobs[-1]) >= min(a.batch, max(16, 200_000 // n)):
                jobs.append([])
            jobs[-1].append(items[i])
        jobs = [j for j in jobs if j]

        def one(job):
            send = [{"key": x["key"], "prompt": x["prompt"], "out": x["out"], "seed": x["seed"],
                     "max_new": min(chunk, cap - len(x["lp"]))} for x in job]  # fmt: skip
            pause = 0.5 if mode == "retok" else 0.0  # retok rows stop at every event: do not wait
            return h.generate.remote(send, mode=mode, temperature=a.temp, allow_pad=True, pause_frac=pause)  # fmt: skip

        got = {r["key"]: r for rs in pmap(one, jobs, a.workers, log, out_path.stem) for r in rs}
        return [got[x["key"]] for x in items]

    def finish(todo, mode):
        """Generate until every row has stopped or used its `cap` tokens. Rows still running
        after a pass are sent again with what they have written (so long outputs do not hold
        short ones back), as are retok rows whose output was just re-tokenised."""
        wave = 0
        while todo:
            wave += 1
            save([dict(x, status="length") for x in todo if len(x["lp"]) >= cap])
            live = [x for x in todo if len(x["lp"]) < cap]
            log(f"{out_path.stem}: pass {wave}, {len(live)} rows")
            todo = []
            chunk = cap if mode == "retok" or wave > 2 else (160, 480)[wave - 1]
            for x, r in zip(live, run(live, mode, chunk) if live else [], strict=True):
                x["out"], x["lp"] = r["out"], x["lp"] + r["lp"]
                x["n_calls"] += 1
                for k in ("n_rej", "rej_mass", "n_forced", "n_norep"):
                    x[k] += r[k]
                if r["status"] == "event":
                    x["events"].append([len(x["lp"]) - 1, *r["event"][1:]])
                if r["status"] == "stop":
                    save([dict(x, status="stop")])
                else:
                    todo.append(x)
        log(f"{out_path.stem}: finished, {len(read_jsonl(out_path))} rows")

    def extra():  # per-row bookkeeping (fresh lists for every row)
        return {"mode": a.mode, "max_new": cap, "temp": a.temp, "n_rej": 0, "rej_mass": [],
                "n_forced": 0, "n_norep": 0, "events": [], "n_calls": 0}  # fmt: skip

    if a.mode == "free":
        todo = []
        for p in read_jsonl(PROMPTS):
            ids = native_ids(Conversation(model=model, thinking=a.thinking == "on").add_user(p["prompt"]))  # fmt: skip
            for s in range(a.samples):
                k = f"{p['pid']}-{s}"
                if k not in done:
                    todo.append(dict(extra(), key=k, pid=p["pid"], sample=s, seed=1000 * p["pid"] + s,
                                     prompt=ids, out=[], lp=[], sort=p["family"]))  # fmt: skip
        if a.limit:
            todo = todo[:: max(1, len(todo) // a.limit)]
        return finish(todo, "free")

    free = [r for r in read_jsonl(path(key, a.thinking, "free", a.temp)) if r["key"] not in done and r["sample"] < a.samples]  # fmt: skip
    rows, todo = [], []
    for r in free:
        k = first_event(v, r["prompt"], r["out"], mask=a.mode == "mask")
        base = dict(extra(), **{x: r[x] for x in ("key", "pid", "sample", "seed", "prompt", "sort")}, first_event=k)  # fmt: skip
        if k is None:  # the constraint never acts: identical to the free run by construction
            rows.append(dict(base, out=r["out"], lp=r["lp"], status=r["status"], same_as_free=True))
        elif a.mode == "mask":
            todo.append(dict(base, out=r["out"][:k], lp=r["lp"][:k], same_as_free=False))
        else:  # retok: the free token is kept, then the output is replaced by its canonical form
            c = Canon(v, r["prompt"])
            for t in r["out"][: k + 1]:
                st, enc = c.peek(t)
                old = c._tail(t)[1]
                c.push(t, st, enc, rewrite=True)
            todo.append(dict(base, out=c.out, lp=r["lp"][: k + 1], same_as_free=False, events=[[k, old, enc]]))  # fmt: skip
    save(rows)
    log(f"{out_path.stem}: {len(rows)} rows equal to free, {len(todo)} to continue")
    finish(todo, a.mode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prompts")
    p = sub.add_parser("gen")
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--thinking", default="off", choices=["off", "on"])
    p.add_argument("--mode", default="free", choices=["free", "mask", "retok"])
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--max-new", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"prompts": prompts, "gen": gen}[a.cmd](a)
