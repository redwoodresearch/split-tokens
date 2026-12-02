"""E24 driver (laptop: tokenizer + bookkeeping only; all model work is in e24_modal.py).

    uv run experiments/e24_run.py positions                 # sample the completion items (seed 24)
    uv run experiments/e24_run.py launch --keys o3-7b-s1413814      # or: all
    uv run experiments/e24_run.py wait                      # poll, then fetch what is done
    uv run experiments/e24_run.py fetch

The 288 documents and their canonical ids are E21's `score_commonx` sequences, read back from an
E21 result file so that they are identical by construction (and re-derived from the texts as a
check). Fetched arrays land in data/e24_runs/<run>/<checkpoint key>/<task>.npz.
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
E21_REF = ROOT / "data" / "e21_runs" / "main" / "o3-7b-pre" / "score_commonx.npz"
TOK_REPO = "allenai/Olmo-3-1025-7B"
EOT, PAD, START, N_ITEMS, SEED, MIN_LETTERS, MAXLEN = 100257, 100277, 97, 2000, 24, 4, 48
APP = VOLUME = "split-tokens_individual_sub-e24_pretrain_kill-2026-12-31"


def documents() -> tuple[list[str], list[list[int]], list[int]]:
    z = np.load(E21_REF)
    pids = [str(p) for p in z["scored_pids"]]
    seqs = [z["x"][z["x_off"][k] : z["x_off"][k + 1]].tolist() for k in range(len(pids))]
    return pids, seqs, z["start"].tolist()


def positions() -> None:
    """Completion items: (document, position i, a, b, c) with c = x[i] a word piece of at least
    MIN_LETTERS letters (one leading space allowed) and a + b = c in bytes, both ordinary tokens,
    the cut on a character boundary and a holding at least one letter. One cut per position,
    N_ITEMS positions, both drawn uniformly with a fixed seed. Also the ids of the tokens that
    continue the true text before the word (`right_c`) and after a (`right_a`)."""
    t = L.tok(TOK_REPO)
    by = {v: k for k, v in t.bytes.items() if k not in t.added}
    P = {json.loads(x)["pid"]: json.loads(x) for x in (ROOT / "data" / "e21_prompts_extra.jsonl").open()}  # fmt: skip
    pids, seqs, start = documents()
    assert set(start) == {START}
    elig, tails = [], []
    for k, pid in enumerate(pids):
        full = [EOT] + t.encode(P[pid]["text"])
        x = seqs[k]
        assert full[: len(x)] == x, pid  # E21's sequence = the first tokens of the document
        B = t.raw(full[1:])
        off = np.concatenate([[0], np.cumsum([len(t.bytes[i]) for i in full[1:]])])
        tails.append((B, off))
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
                elig.append((k, i, cuts))
    rng = np.random.default_rng(SEED)
    chosen = sorted(rng.choice(len(elig), size=min(N_ITEMS, len(elig)), replace=False).tolist())

    def right(B, p):  # ordinary tokens that are a prefix of the text from byte p
        return sorted(by[B[p : p + n]] for n in range(1, MAXLEN + 1) if p + n <= len(B) and B[p : p + n] in by)  # fmt: skip

    items = []
    for e in chosen:
        k, i, cuts = elig[e]
        a, b = cuts[int(rng.integers(len(cuts)))]
        B, off = tails[k]
        p = int(off[i - 1])  # x[0] is the end-of-text token, so x[i] starts at off[i - 1]
        assert B[p : p + len(t.bytes[seqs[k][i]])] == t.bytes[seqs[k][i]]
        rc, ra = right(B, p), right(B, p + len(t.bytes[a]))
        assert seqs[k][i] in rc and a in rc and b in ra
        items.append({"doc": k, "pid": pids[k], "lang": P[pids[k]]["lang"], "i": i, "a": a, "b": b, "c": seqs[k][i],
                      "a_text": t.bytes[a].decode(), "b_text": t.bytes[b].decode(), "n_cuts": len(cuts),
                      "right_c": rc, "right_a": ra})  # fmt: skip
    RES.mkdir(parents=True, exist_ok=True)
    out = {"seed": SEED, "tokenizer": TOK_REPO, "n_documents": len(pids), "n_eligible": len(elig),
           "n_scored_positions": sum(len(x) - START for x in seqs), "items": items}  # fmt: skip
    (RES / "positions.json").write_text(json.dumps(out))
    langs = {}
    for it in items:
        langs[it["lang"]] = langs.get(it["lang"], 0) + 1
    print(len(elig), "eligible positions of", out["n_scored_positions"], "->", len(items), "items;",
          len({it["doc"] for it in items}), "documents; by language", dict(sorted(langs.items())),
          "; detached-space-free cuts per position mean", round(float(np.mean([it["n_cuts"] for it in items])), 2))  # fmt: skip
    print("examples:", [(it["a_text"], it["b_text"]) for it in items[:12]])


def job_tasks() -> list[dict]:
    pids, seqs, start = documents()
    items = json.loads((RES / "positions.json").read_text())["items"]
    return [
        {"kind": "score", "name": "score_commonx", "pids": pids, "seqs": seqs, "start": start, "verify": 0},
        {"kind": "complete", "name": "complete", "pids": pids, "seqs": seqs, "pad": PAD, "bs": 32,
         "items": [[it["doc"], it["i"], it["a"], it["b"], it["c"]] for it in items],
         "right_c": [it["right_c"] for it in items], "right_a": [it["right_a"] for it in items]},
    ]  # fmt: skip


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
    ap.add_argument("--run", default="main")
    ap.add_argument("--keys", default="all")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    {"positions": lambda a: positions(), "launch": launch, "wait": wait, "fetch": fetch}[a.cmd](a)
