"""E21 driver (laptop: tokenizer + bookkeeping only; all model work is in e21_modal.py).

    uv run experiments/e21_run.py launch --run pilot --tier P --keys o3-7b-think-sft,o3-7b-think-rl-final
    uv run experiments/e21_run.py launch --run main --keys all          # tier from the checkpoint table
    uv run experiments/e21_run.py wait --run main                       # poll, then fetch what is done
    uv run experiments/e21_run.py fetch --run main

Prompts (data/e21_prompts.jsonl) are rendered ONCE per line with the line's fixed format
(experiments/e21_ckpts.py) and sent as token ids; every checkpoint of a line gets identical ids.
Raw-continuation prompts are <|endoftext|> + the first RAW_PREFIX canonical tokens of a document.
Call ids are appended to results/e21_olmo_stages/calls_<run>.jsonl; fetched arrays land in
data/e21_runs/<run>/<checkpoint key>/<task>.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e21_ckpts as C
from e21_modal import APP_NAME, VOLUME_NAME

RES, DATA = ROOT / "results" / "e21_olmo_stages", ROOT / "data" / "e21_runs"
RAW_PREFIX, EOT, IM_END, PAD = 96, 100257, 100265, 100277
MAX_NEW = {"e0": 512, "rl": 1536, "long": 2048, "raw": 384, "rawx": 384}
MAX_NEW_THINK = {"e0": 1024, "rl": 2048}  # Think formats: room for the answer after the reasoning
# tier -> [(set, stride, temperature, seed)]; strides nest, so L prompts are a subset of F prompts
TIERS = {
    "P": [("e0", 8, 1.0, 0), ("e0", 8, 0.0, 0), ("rl", 6, 1.0, 0), ("long", 6, 1.0, 0), ("raw", 5, 1.0, 0)],
    "F": [("e0", 1, 1.0, 0), ("rl", 1, 1.0, 0), ("raw", 1, 1.0, 0), ("rawx", 1, 1.0, 0), ("long", 1, 1.0, 0),
          ("e0", 2, 1.0, 1), ("e0", 3, 0.0, 0), ("e0", 3, 0.7, 0), ("rl", 3, 0.0, 0), ("rl", 3, 0.7, 0),
          ("long", 3, 0.7, 0), ("raw", 3, 0.0, 0), ("raw", 3, 0.7, 0), ("rawx", 3, 0.0, 0), ("rawx", 3, 0.7, 0)],
    # G: stage ends of the 32B line (64 GB, slow): F with every second E0 / long prompt
    "G": [("e0", 2, 1.0, 0), ("rl", 1, 1.0, 0), ("raw", 1, 1.0, 0), ("rawx", 1, 1.0, 0), ("long", 2, 1.0, 0),
          ("e0", 4, 1.0, 1), ("e0", 6, 0.0, 0), ("e0", 6, 0.7, 0), ("rl", 3, 0.0, 0), ("rl", 3, 0.7, 0),
          ("long", 6, 0.7, 0), ("raw", 3, 0.0, 0), ("raw", 3, 0.7, 0), ("rawx", 3, 0.0, 0), ("rawx", 3, 0.7, 0)],
    "L": [("e0", 2, 1.0, 0), ("rl", 2, 1.0, 0), ("raw", 2, 1.0, 0), ("rawx", 2, 1.0, 0), ("long", 3, 1.0, 0)],
}  # fmt: skip
# metric B (teacher-forced segmentation error): the true continuations of the raw documents
# (common text, identical for every checkpoint) and the checkpoint's own rollouts, canonicalised
SCORE_TOKENS, SCORE_K = 256, 384
SCORE_OWN = {"e0": 4, "rl": 4, "raw": 3, "rawx": 3}  # stride over the prompts of <set>_T1_s0
SCORE_COMMON = {"P": 5, "L": 2, "X2L": 2}  # stride over the raw documents (default 1)
GPU_FN = {"A100-80GB": "work_a100", "L40S": "work_l40s", "H200": "work_h200"}
_TOK = {}


def tok(repo: str):
    if repo not in _TOK:
        import transformers

        _TOK[repo] = transformers.AutoTokenizer.from_pretrained(repo)
    return _TOK[repo]


def prompts() -> list[dict]:
    files = [ROOT / "data" / "e21_prompts.jsonl", ROOT / "data" / "e21_prompts_extra.jsonl"]
    return [json.loads(x) for f in files if f.exists() for x in f.open()]


def render(line: str, p: dict) -> list[int]:
    """Prompt ids of one item in the format of a line (chat sets) or as a raw document prefix."""
    t = tok(C.LINES[line]["template_repo"])
    if p["set"].startswith("raw"):
        return [EOT] + t.encode(p["text"], add_special_tokens=False)[:RAW_PREFIX]
    return t.encode(C.LINES[line]["chat"].replace("{user}", p["user"]), add_special_tokens=False)


def check_templates() -> None:
    """Our fixed format must be what the released model's own chat template renders."""
    for line, m in C.LINES.items():
        t = tok(m["template_repo"])
        msg = [{"role": "user", "content": "What is 2 + 2?"}]
        own = t.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        ours = m["chat"].replace("{user}", "What is 2 + 2?")
        print(f"{line}: template {'matches' if own == ours else 'DIFFERS'}")
        if own != ours:
            print("   own :", repr(own), "\n   ours:", repr(ours))


def tasks(line: str, tier: str, P: list[dict]) -> list[dict]:
    out = []
    for s, stride, T, seed in TIERS[tier]:
        items = [p for p in P if p["set"] == s][::stride]
        out.append({
            "kind": "gen", "name": f"{s}_T{T:g}_s{seed}", "set": s, "stride": stride, "temperature": T,
            "seed": 1000 * seed + 21, "stop": [IM_END, EOT], "pad": PAD,
            "max_new": (MAX_NEW_THINK if C.LINES[line]["think"] else MAX_NEW).get(s, MAX_NEW[s]),
            "pids": [p["pid"] for p in items], "prompts": [render(line, p) for p in items],
        })  # fmt: skip
    return out


def score_tasks(
    line: str, tier: str, P: list[dict], gen: list[dict], verify: int = 0
) -> list[dict]:
    t = tok(C.LINES[line]["template_repo"])
    out = []
    for s in sorted({g["set"] for g in gen if g["set"].startswith("raw")}):
        docs = [p for p in P if p["set"] == s][:: SCORE_COMMON.get(tier, 1)]
        seqs = [
            [EOT] + t.encode(p["text"], add_special_tokens=False)[: RAW_PREFIX + SCORE_TOKENS]
            for p in docs
        ]
        out.append({"kind": "score", "name": f"score_common{s[3:]}", "pids": [p["pid"] for p in docs], "seqs": seqs,
                    "start": [RAW_PREFIX + 1] * len(docs), "verify": verify})  # fmt: skip
    for g in gen:
        if g["temperature"] == 1.0 and g["seed"] == 21 and g["set"] in SCORE_OWN:
            stride = 1 if tier == "P" else SCORE_OWN[g["set"]]
            out.append({"kind": "score_own", "name": f"scoreown_{g['name']}", "src": g["name"], "K": SCORE_K,
                        "pids": g["pids"][::stride], "prompts": g["prompts"][::stride], "verify": 0})  # fmt: skip
    return out


def job_tasks(r: dict, tier: str, P: list[dict], a) -> list[dict]:
    """All tasks of one checkpoint: its own line's format first, then the format of every other
    line that starts from it (chat sets only; raw text and the common text are format-free)."""
    out = []
    for line in [r["line"]] + [ln for ln, ks in C.SHARED_BASE.items() if r["key"] in ks]:
        # other lines' formats on a shared ancestor: the lite prompt subset is enough
        tt = tasks(line, tier if line == r["line"] or tier == "P" else "L", P)
        if a.extra:  # an extra temperature / seed on top of the tier: "set:stride:T:seed"
            for spec in a.extra.split(","):
                s_, stride, T, seed = spec.split(":")
                TIERS["X"] = [(s_, int(stride), float(T), int(seed))]
                tt += tasks(line, "X", P)
        if not a.no_score:
            tt += score_tasks(line, tier, P, tt, verify=a.verify)
        if line != r["line"]:
            tt = [dict(t, name=f"{t['name']}@{line}", **({"src": f"{t['src']}@{line}"} if "src" in t else {}))
                  for t in tt if "raw" not in t["name"] and not t["name"].startswith("score_common")]  # fmt: skip
        out += tt
    return sorted(out, key=lambda t: t["kind"] != "gen")  # all generation first, then scoring


def launch(a) -> None:
    P = prompts()
    rows = {r["key"]: r for r in json.loads((RES / "checkpoints.json").read_text())}
    keys = list(rows) if a.keys == "all" else a.keys.split(",")
    if a.keys in ("F", "L"):  # all checkpoints of one tier
        keys = [k for k in rows if rows[k]["tier"] == a.keys]
    RES.mkdir(parents=True, exist_ok=True)
    with (RES / f"calls_{a.run}.jsonl").open("a") as log:
        for k in keys:
            r = rows[k]
            tier = a.tier or (
                "G" if r["tier"] == "F" and r["line"] == "o3-32b-think" else r["tier"]
            )
            tt = job_tasks(r, tier, P, a)
            job = {"run": a.run, **{x: r[x] for x in ("key", "repo", "revision", "sha", "weights_format")},
                   "tasks": tt, "overwrite": a.overwrite}  # fmt: skip
            gpu = a.gpu or C.LINES[r["line"]]["gpu"]
            call = modal.Function.from_name(APP_NAME, GPU_FN[gpu]).spawn(job)
            rec = {"run": a.run, "key": k, "line": r["line"], "tier": tier, "gpu": gpu, "call": call.object_id,
                   "tasks": [t["name"] for t in tt], "t": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                "spawned",
                k,
                tier,
                gpu,
                call.object_id,
                len(tt),
                "tasks",
                sum(len(t["pids"]) for t in tt),
                "items",
            )


MATCH_LINES = {  # line -> checkpoints that share one entropy target (the lowest of them)
    "o3-7b-think": None, "o2-13b": None, "o3-32b-think": None,  # None = every stage end point of the chain
    "o3-7b-instruct": ["o3-7b-inst-sft", "o3-7b-inst-dpo", "o3-7b-inst-rl-final"],
}  # fmt: skip


def wave2(a) -> None:
    """Second job per stage end point, after the main run has been fetched:
    (1) cross matrix of metric B: the canonicalised temperature-1 E0 rollouts of every stage end
        point A of a line (the sequences its own scoreown task scored) scored by every other stage
        end point B (task names cross_<A>);
    (2) entropy-matched sampling: each checkpoint samples at the temperature at which its mean
        next-token entropy on the common text equals the lowest temperature-1 entropy among the
        stage end points of its line (tasks <set>_Tm_s0; the temperature is found in the container)."""
    import numpy as np

    P = prompts()
    rows = {r["key"]: r for r in json.loads((RES / "checkpoints.json").read_text())}
    lines = a.keys.split(",") if a.keys != "all" else list(MATCH_LINES)
    jobs = {}
    for line in lines:
        anchors = [c["key"] for c in C.chain(line) if c["tier"] == "F"]
        sfx = lambda k, line=line: "" if C.BY_KEY[k]["line"] == line else f"@{line}"
        src = {}
        for k in anchors:
            f = DATA / a.run / k / f"scoreown_e0_T1_s0{sfx(k)}.npz"
            if not f.exists():
                print("missing", f)
                continue
            z = np.load(f)
            src[k] = {"seqs": [z["x"][z["x_off"][i] : z["x_off"][i + 1]].tolist() for i in range(len(z["start"]))],
                      "start": z["start"].tolist(), "pids": [str(p) for p in z["scored_pids"]]}  # fmt: skip
        for b in anchors:
            jobs.setdefault(b, []).extend(
                {"kind": "score", "name": f"cross_{k}{sfx(b)}", "verify": 0, **v}
                for k, v in src.items()
                if k != b
            )
        # entropy target: lowest mean entropy on the common text at temperature 1
        group = MATCH_LINES[line] or anchors
        ent = {}
        for k in group:
            zs = [
                np.load(DATA / a.run / k / f"{n}.npz")
                for n in ("score_common", "score_commonx")
                if (DATA / a.run / k / f"{n}.npz").exists()
            ]
            if zs:
                ent[k] = float(np.concatenate([z["ent"][~z["special"]] for z in zs]).mean())
        if len(ent) < len(group):
            print(line, "entropy on the common text missing for", sorted(set(group) - set(ent)))
            continue
        target = min(ent.values())
        print(
            line,
            "entropy on the common text:",
            {k: round(v, 3) for k, v in ent.items()},
            "-> target",
            round(target, 3),
        )
        t = tok(C.LINES[line]["template_repo"])
        docs = [p for p in P if p["set"].startswith("raw")][::4]
        match = {"target": target, "start": [RAW_PREFIX + 1] * len(docs),
                 "seqs": [[EOT] + t.encode(p["text"], add_special_tokens=False)[: RAW_PREFIX + SCORE_TOKENS] for p in docs]}  # fmt: skip
        TIERS["M"] = [("e0", 2, 1.0, 2), ("raw", 2, 1.0, 2), ("rawx", 2, 1.0, 2)]
        for k in group:
            jobs.setdefault(k, []).extend(
                dict(g, name=g["name"].replace("_T1_s2", "_Tm_s0"), match=match)
                for g in tasks(line, "M", P)
            )
    with (RES / f"calls_{a.run}.jsonl").open("a") as log:
        for b, tt in jobs.items():
            r = rows[b]
            job = {
                "run": a.run,
                **{x: r[x] for x in ("key", "repo", "revision", "sha", "weights_format")},
                "tasks": tt,
                "overwrite": False,
            }
            gpu = a.gpu or C.LINES[r["line"]]["gpu"]
            call = modal.Function.from_name(APP_NAME, GPU_FN[gpu]).spawn(job)
            rec = {"run": a.run, "key": b, "line": r["line"], "tier": "wave2", "gpu": gpu, "call": call.object_id,
                   "tasks": [t["name"] for t in tt], "t": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
            log.write(json.dumps(rec) + "\n")
            print("spawned wave2", b, gpu, call.object_id, [t["name"] for t in tt])


def calls(run: str) -> list[dict]:
    return [json.loads(x) for x in (RES / f"calls_{run}.jsonl").open()]


def fetch(a) -> None:
    vol = modal.Volume.from_name(VOLUME_NAME)
    n = 0
    for e in vol.listdir(f"/{a.run}", recursive=True):
        if e.type.name != "FILE" or e.path.endswith(".tmp"):
            continue
        dst = DATA / e.path
        if dst.exists() and dst.stat().st_size == e.size and not e.path.endswith("log.txt"):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")  # readers never see a half-written file
        with part.open("wb") as f:
            for chunk in vol.read_file(e.path):
                f.write(chunk)
        part.replace(dst)
        n += 1
    print(f"fetched {n} files into {DATA / a.run}")


def status(a) -> None:
    """Tasks finished per checkpoint, from the Volume listing."""
    vol = modal.Volume.from_name(VOLUME_NAME)
    have = {}
    for e in vol.listdir(f"/{a.run}", recursive=True):
        if e.path.endswith(".npz"):
            have.setdefault(e.path.split("/")[1], set()).add(e.path.split("/")[2][:-4])
    use = RES / f"usage_{a.run}.jsonl"
    res = (
        {json.loads(x)["call"]: json.loads(x)["result"] for x in use.open()} if use.exists() else {}
    )
    latest = {
        c["key"]: c for c in calls(a.run)
    }  # a relaunched checkpoint: only its last call counts
    n_done = 0
    for c in latest.values():
        n = len(have.get(c["key"], set()) & set(c["tasks"]))
        r = res.get(c["call"])
        state = (
            "queued"
            if r is None and not n
            else "running"
            if r is None
            else "FAILED"
            if "error" in r
            else "done"
        )
        n_done += state == "done"
        if state != "queued" or a.verbose:
            print(f"{c['key']:26s} {c['tier']} {c['gpu']:10s} {n:2d}/{len(c['tasks']):2d} {state}")
    print(n_done, "of", len(latest), "checkpoints finished")


def wait(a) -> None:
    pending = {c["call"]: c for c in calls(a.run)}
    usage = RES / f"usage_{a.run}.jsonl"
    seen = {json.loads(x)["call"] for x in usage.open()} if usage.exists() else set()
    pending = {k: v for k, v in pending.items() if k not in seen}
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
                f.write(json.dumps({**c, "result": res}) + "\n")
            del pending[cid]
            print(time.strftime("%H:%M:%S"), "DONE" if "error" not in res else "FAILED", c["key"], c["line"],
                  res.get("total_s"), res.get("error", ""), f"({len(pending)} pending)", flush=True)  # fmt: skip
        if pending:
            if a.once:
                break
            time.sleep(30)
            if int(time.time() - t0) % 600 < 30:
                print(
                    time.strftime("%H:%M:%S"),
                    len(pending),
                    "pending:",
                    sorted(c["key"] for c in pending.values())[:8],
                    flush=True,
                )
    fetch(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["launch", "wait", "fetch", "templates", "status", "wave2"])
    ap.add_argument("--run", default="main")
    ap.add_argument("--keys", default="all")
    ap.add_argument("--tier", default="")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--extra", default="", help="extra generation tasks, set:stride:T:seed[,...]")
    ap.add_argument(
        "--verify",
        type=int,
        default=0,
        help="branch values per document checked against plain forward passes",
    )
    a = ap.parse_args()
    {
        "launch": launch,
        "wait": wait,
        "fetch": fetch,
        "status": status,
        "wave2": wave2,
        "templates": lambda a: check_templates(),
    }[a.cmd](a)
