"""E24 driver (laptop: tokenizer + bookkeeping only; all model work is in e24_modal.py).

    uv run experiments/e24_run.py positions                 # sample the completion items (seed 24)
    uv run experiments/e24_run.py launch --keys o3-7b-s1413814      # or: all
    uv run experiments/e24_run.py wait                      # poll, then fetch what is done
    uv run experiments/e24_run.py fetch

The 494 documents and their canonical ids are E21's `score_common` (206) and `score_commonx` (288)
sequences, read back from E21 result files so that they are identical by construction (and
re-derived from the texts as a check). Fetched arrays land in data/e24_runs/<run>/<checkpoint key>/<task>.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e21_lib as L

RES, DATA = ROOT / "results" / "e24_pretrain", ROOT / "data" / "e24_runs"
E21_REF = ROOT / "data" / "e21_runs" / "main" / "o3-7b-pre"
SETS = ("score_common", "score_commonx")  # E21's two fixed-text document sets (206 + 288)
ENGLISH = ("en", "math")  # English Wikipedia pages and arXiv abstracts
TOK_REPO = "allenai/Olmo-3-1025-7B"
EOT, PAD, START, SEED, MIN_LETTERS, MAXLEN = 100257, 100277, 97, 24, 4, 48
N_ITEMS = {"english": 1000, "rest": 2000}
APP = VOLUME = "split-tokens_individual_sub-e24_pretrain_kill-2026-12-31"


def documents() -> list[dict]:
    """E21's two fixed-text sets, in a fixed order: [{set, pid, lang, group, text, x, start}]."""
    P = {}
    for f in ("e21_prompts.jsonl", "e21_prompts_extra.jsonl"):
        P.update({json.loads(x)["pid"]: json.loads(x) for x in (ROOT / "data" / f).open()})
    docs = []
    for name in SETS:
        z = np.load(E21_REF / f"{name}.npz")
        for k, pid in enumerate(str(p) for p in z["scored_pids"]):
            lang = P[pid]["lang"]
            group = "english" if lang in ENGLISH else "code" if lang == "code" else "other"
            docs.append({"set": name, "pid": pid, "lang": lang, "group": group, "text": P[pid]["text"],
                         "x": z["x"][z["x_off"][k] : z["x_off"][k + 1]].tolist(), "start": int(z["start"][k])})  # fmt: skip
    return docs


def positions() -> None:
    """Completion items: (document, position i, a, b, c) with c = x[i] a word piece of at least
    MIN_LETTERS letters (one leading space allowed) and a + b = c in bytes, both ordinary tokens,
    the cut on a character boundary and a holding at least one letter. N_ITEMS["english"] positions
    from the English documents and N_ITEMS["rest"] from all the others, each drawn uniformly without
    replacement, then one cut per position drawn uniformly (one generator, fixed seed). Also the
    ids of the tokens that continue the true text before the word (`right_c`) and after a
    (`right_a`)."""
    t = L.tok(TOK_REPO)
    by = {v: k for k, v in t.bytes.items() if k not in t.added}
    docs = documents()
    elig, tails = {"english": [], "rest": []}, []
    for k, d in enumerate(docs):
        full, x = [EOT] + t.encode(d["text"]), d["x"]
        assert full[: len(x)] == x and d["start"] == START, d[
            "pid"
        ]  # E21's ids = the first tokens of the text
        B = t.raw(full[1:])
        tails.append((B, np.concatenate([[0], np.cumsum([len(t.bytes[i]) for i in full[1:]])])))
        for i in range(START, len(x)):
            try:
                s = t.bytes[x[i]].decode("utf-8")
            except UnicodeDecodeError:
                continue
            core = s.removeprefix(" ")
            if len(core) < MIN_LETTERS or not all(ch.isalpha() for ch in core):
                continue
            cuts = [(by[s[:j].encode()], by[s[j:].encode()]) for j in range(1, len(s))
                    if s[:j].encode() in by and s[j:].encode() in by and any(ch.isalpha() for ch in s[:j])]  # fmt: skip
            if cuts:
                elig["english" if d["group"] == "english" else "rest"].append((k, i, cuts))
    rng = np.random.default_rng(SEED)
    chosen = []
    for g in ("english", "rest"):
        chosen += [elig[g][e] for e in sorted(rng.choice(len(elig[g]), size=N_ITEMS[g], replace=False).tolist())]  # fmt: skip

    def right(B, p):  # ordinary tokens that are a prefix of the text from byte p
        return sorted(by[B[p : p + n]] for n in range(1, MAXLEN + 1) if p + n <= len(B) and B[p : p + n] in by)  # fmt: skip

    items = []
    for k, i, cuts in chosen:
        a, b = cuts[int(rng.integers(len(cuts)))]
        (B, off), d = tails[k], docs[k]
        c = d["x"][i]
        p = int(off[i - 1])  # x[0] is the end-of-text token, so x[i] starts at off[i - 1]
        assert B[p : p + len(t.bytes[c])] == t.bytes[c]
        rc, ra = right(B, p), right(B, p + len(t.bytes[a]))
        assert c in rc and a in rc and b in ra
        items.append({"doc": k, "pid": d["pid"], "set": d["set"], "lang": d["lang"], "group": d["group"], "i": i,
                      "a": a, "b": b, "c": c, "a_text": t.bytes[a].decode(), "b_text": t.bytes[b].decode(),
                      "n_cuts": len(cuts), "right_c": rc, "right_a": ra})  # fmt: skip
    RES.mkdir(parents=True, exist_ok=True)
    out = {"seed": SEED, "tokenizer": TOK_REPO, "n_documents": len(docs), "n_eligible": {g: len(v) for g, v in elig.items()},
           "n_scored_positions": sum(len(d["x"]) - START for d in docs),
           "documents": [{k: d[k] for k in ("set", "pid", "lang", "group")} for d in docs], "items": items}  # fmt: skip
    (RES / "positions.json").write_text(json.dumps(out))
    cnt = {}
    for it in items:
        cnt[it["lang"]] = cnt.get(it["lang"], 0) + 1
    print(out["n_eligible"], "eligible positions of", out["n_scored_positions"], "in", len(docs), "documents ->",
          len(items), "items in", len({it["doc"] for it in items}), "documents; by language", dict(sorted(cnt.items())))  # fmt: skip
    print("examples:", [(it["a_text"], it["b_text"]) for it in items[:8]], [(it["a_text"], it["b_text"]) for it in items[1000:1008]])  # fmt: skip


def job_tasks() -> list[dict]:
    docs = documents()
    items = json.loads((RES / "positions.json").read_text())["items"]
    out = []
    for name in SETS:
        ds = [d for d in docs if d["set"] == name]
        out.append({"kind": "score", "name": name, "pids": [d["pid"] for d in ds], "seqs": [d["x"] for d in ds],
                    "start": [d["start"] for d in ds], "verify": 0})  # fmt: skip
    out.append({"kind": "complete", "name": "complete", "pids": [d["pid"] for d in docs], "seqs": [d["x"] for d in docs],
                "pad": PAD, "bs": 32, "items": [[it["doc"], it["i"], it["a"], it["b"], it["c"]] for it in items],
                "right_c": [it["right_c"] for it in items], "right_a": [it["right_a"] for it in items]})  # fmt: skip
    return out


def launch(a) -> None:
    import modal

    rows = {r["key"]: r for r in json.loads((RES / "checkpoints.json").read_text())}
    keys = list(rows) if a.keys == "all" else a.keys.split(",")
    tasks = job_tasks()
    with (RES / "calls.jsonl").open("a") as log:
        for k in keys:
            r = rows[k]
            job = {"run": a.run, **{x: r[x] for x in ("key", "repo", "revision", "sha", "weights_format")},
                   "tasks": tasks, "overwrite": a.overwrite}  # fmt: skip
            call = modal.Function.from_name(APP, r["fn"]).spawn(job)
            rec = {"run": a.run, "key": k, "fn": r["fn"], "call": call.object_id, "t": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("spawned", k, r["fn"], call.object_id, flush=True)


def fetch(a) -> None:
    import modal

    vol, n = modal.Volume.from_name(VOLUME), 0
    for e in vol.listdir(f"/{a.run}", recursive=True):
        if e.type.name != "FILE" or e.path.endswith(".tmp"):
            continue
        dst = DATA / e.path
        if dst.exists() and dst.stat().st_size == e.size and not e.path.endswith("log.txt"):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        with part.open("wb") as f:
            for chunk in vol.read_file(e.path):
                f.write(chunk)
        part.replace(dst)
        n += 1
    print(f"fetched {n} files into {DATA / a.run}", flush=True)


def wait(a) -> None:
    import modal

    usage = RES / "usage.jsonl"
    seen = {json.loads(x)["call"] for x in usage.open()} if usage.exists() else set()
    pending = {c["call"]: c for c in map(json.loads, (RES / "calls.jsonl").open()) if c["call"] not in seen and c["run"] == a.run}  # fmt: skip
    t0 = time.time()
    while pending:
        for cid, c in list(pending.items()):
            try:
                res = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:  # noqa: BLE001  (a failed job is reported, the others go on)
                res = {"error": repr(e)[:2000]}
            with usage.open("a") as f:
                f.write(json.dumps({**c, "done": time.strftime("%Y-%m-%d %H:%M:%S"), "result": res}) + "\n")  # fmt: skip
            del pending[cid]
            print(time.strftime("%H:%M:%S"), "DONE" if "error" not in res else "FAILED", c["key"], res.get("total_s"),
                  res.get("error", ""), f"({len(pending)} pending)", flush=True)  # fmt: skip
        if pending:
            if a.once:
                break
            time.sleep(20)
            if int(time.time() - t0) % 300 < 20:
                print(time.strftime("%H:%M:%S"), len(pending), "pending", flush=True)
    fetch(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["positions", "launch", "wait", "fetch"])
    ap.add_argument("--run", default="full")
    ap.add_argument("--keys", default="all")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    {"positions": lambda a: positions(), "launch": launch, "wait": wait, "fetch": fetch}[a.cmd](a)
