"""E25: the checkpoints after the end of pretraining (single source of truth).

    uv run experiments/e25_ckpts.py     # resolve against the Hugging Face API, write
                                        # results/e25_stages/{checkpoints.json,checkpoints.md,paths.json}

Three kinds of checkpoint (rule fixed in notes/e25_design.md before any result):
  E21   every E21 checkpoint after the end of pretraining (54), scored again here on all documents;
  E24   the two end-of-pretraining checkpoints E24 already scored the same way (records reused);
  new   public revisions inside mid-training, the long-context stage and SFT, picked by rule:
        `PICKED` = E24's rule (log-spaced targets from the first public step of the stage to its
        last, each taking the nearest public step; the last target is the stage end and is not
        scored a second time), `EXTRA` = named revisions, `GRID` = amendment 1 (even steps for the
        two Olmo 3 7B paths the figure draws; decided after the first figure).
A path is one stage of one chain: its checkpoints in training order from the checkpoint the stage
started from (step 0) to the published end of the stage, with the optimiser step of each.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e21_ckpts as C
import e24_ckpts as K

RES = ROOT / "results" / "e25_stages"
A = "allenai/"
STAGE = {"midtrain": "mid-training", "longctx": "long-context stage", "sft": "instruction tuning (SFT)",
         "dpo": "preference tuning (DPO)", "rl": "RL", "rl1": "RL round 1", "rl2": "RL round 2", "rl3": "RL round 3"}  # fmt: skip
FROM_E24 = {
    "o3-7b-pre": "o3-7b-s1413814",
    "o2-13b-pre": "o2-13b-s596057",
    "o2-7b-pre": "o2-7b-s928646",
}  # key -> E24 key
FN = {"7B": "work_a100", "13B": "work_a100", "32B": "work_h200"}
# (key prefix, chain, stage, repo, branch pattern, revision of a step, number of log-spaced targets, note)
PICKED = [
    ("o3-7b-mid", "o3-7b-think", "midtrain", "Olmo-3-1025-7B", r"^stage2-step(\d+)$", 5, ""),
    ("o3-7b-long", "o3-7b-think", "longctx", "Olmo-3-1025-7B", r"^stage3-step(\d+)$", 5, ""),
    ("o2-13b-mid1", "o2-13b", "midtrain", "OLMo-2-1124-13B", r"^stage2-ingredient1-step(\d+)-tokens\d+B$", 4,
     "first of the four mid-training runs whose final weights are averaged"),
    ("o3-32b-mid1", "o3-32b-think", "midtrain", "Olmo-3-1125-32B", r"^stage2-ingredient1-step(\d+)$", 4,
     "first of the two mid-training runs whose final weights are averaged"),
    ("o3-32b-long", "o3-32b-think", "longctx", "Olmo-3-1125-32B", r"^stage3-step(\d+)$", 4, ""),
    ("o3-32b-think-sft1", "o3-32b-think", "sft", "Olmo-3-32B-Think-SFT", r"^1e-4-step(\d+)$", 4,
     "the SFT run with learning rate 1e-4; the release averages it with the 5e-5 run"),
]  # fmt: skip
# (key, chain, stage, step, repo, revision, note)
EXTRA = [
    ("o3-32b-pre", "o3-32b-think", "pretrain", None, "Olmo-3-1125-32B", "stage1-step656000", "end of stage 1 (5.50T tokens)"),
    ("o3-32b-mid", "o3-32b-think", "midtrain", 23842, "Olmo-3-1125-32B", "stage2-ingredient1+2-step23842",
     "end of mid-training: average of the two runs' final weights"),
    # Olmo 3 7B Think SFT: geometric midpoints between E21's in-run steps, and the last public step
    *[(f"o3-7b-think-sft-{s}", "o3-7b-think", "sft", s, "Olmo-3-7B-Think-SFT", f"step{s}", "") for s in (2000, 7000, 19000, 43000)],
]  # fmt: skip
# Amendment 1 (notes/e25_design.md, 2026-12-02; decided after the first figure, for even spacing): the two
# Olmo 3 7B paths the figure draws are filled in on a fixed grid of optimiser steps. Checkpoints scored
# before the amendment that are off the grid stay.  (key prefix, chain, stage, repo, revision of a step, steps)
FILL_NOTE = "even-step fill-in (amendment 1)"
GRID = [
    ("o3-7b-mid", "o3-7b-think", "midtrain", "Olmo-3-1025-7B", "stage2-step{}", [2000, *range(4000, 47684, 4000)]),
    ("o3-7b-long", "o3-7b-think", "longctx", "Olmo-3-1025-7B", "stage3-step{}", [*range(2000, 11921, 2000)]),
    ("o3-7b-think-sft", "o3-7b-think", "sft", "Olmo-3-7B-Think-SFT", "step{}", [2000, *range(4000, 43000, 4000)]),
    ("o3-7b-think-rl", "o3-7b-think", "rl", "Olmo-3-7B-Think", "step_{:04d}", [*range(100, 1375, 100)]),
    ("o3-7b-rlzero", "o3-7b-rlzero", "rl", "Olmo-3.1-7B-RL-Zero-Math", "step_{:04d}", [*range(200, 2800, 200)]),
]  # fmt: skip
# Amendment 2 (notes/e25_design.md, 2026-12-02; decided after the first figure): the figure becomes the three
# models of figH (OLMo 2 7B, OLMo 2 13B, Olmo 3 7B), so OLMo 2 7B is followed after pretraining too, and the
# OLMo 2 paths get the same density.  (key prefix, chain, stage, repo, branch pattern, steps)
ING1 = r"^stage2-ingredient1-step(\d+)-tokens\d+B$"
GRID2 = [
    ("o2-7b-mid1", "o2-7b", "midtrain", "OLMo-2-1124-7B", ING1, [*range(1000, 11931, 1000), 11931]),
    ("o2-13b-mid1", "o2-13b", "midtrain", "OLMo-2-1124-13B", ING1, [*range(1000, 11931, 1000), 11931]),
    ("o2-7b-rl", "o2-7b", "rl", "OLMo-2-1124-7B-Instruct", r"^step_(\d+)$", [*range(60, 361, 60)]),
    ("o2-13b-rl1", "o2-13b", "rl1", "OLMo-2-1124-13B-Instruct-RLVR1", r"^step_(\d+)$", [120, 240, 360]),
    ("o2-13b-rl2", "o2-13b", "rl2", "OLMo-2-1124-13B-Instruct-RLVR2", r"^step_(\d+)$", [60, 120]),
    ("o2-13b-rl3", "o2-13b", "rl3", "OLMo-2-1124-13B-Instruct", r"^step_(\d+)$", [120, 240]),
    ("o3-7b-think-rl", "o3-7b-think", "rl", "Olmo-3-7B-Think", r"^step_0*(\d+)$", [25, 50]),
]  # fmt: skip
# (key, chain, stage, step, repo, revision, note, source)
EXTRA2 = [
    ("o2-7b-pre", "o2-7b", "pretrain", None, "OLMo-2-1124-7B", "stage1-step928646-tokens3896B", "end of stage 1", "E24"),
    ("o2-7b-base", "o2-7b", "midtrain", None, "OLMo-2-1124-7B", "main", "stage 2: average of three runs; float32 on the Hub", "new"),
    ("o2-7b-sft", "o2-7b", "sft", None, "OLMo-2-1124-7B-SFT", "main", "pickled shards only", "new"),
    ("o2-7b-dpo", "o2-7b", "dpo", None, "OLMo-2-1124-7B-DPO", "main", "pickled shards only", "new"),
    ("o2-7b-rl-final", "o2-7b", "rl", None, "OLMo-2-1124-7B-Instruct", "main",
     "released model; its weights are not those of any public step revision (60 to 360)", "new"),
]  # fmt: skip
LINES = {**C.LINES, "o2-7b": {"label": "OLMo 2 7B Instruct", "size": "7B"}}
# optimiser steps of the published stage ends where the Hub or the papers give them
END_STEP = {"o3-7b-mid": 47684, "o3-7b-base": 11921, "o2-13b-base": 11931, "o2-7b-base": 11931, "o3-32b-mid": 23842, "o3-32b-base": 11921,
            "o3-32b-think-sft": 10790}  # fmt: skip
END_NOTE = {
    "o2-13b-base": "average of four runs (three of 11,931 steps, one of 35,773); placed at 11,931",
    "o2-7b-base": "average of three runs of 11,931 steps",
    "o3-32b-base": "average of the long-context checkpoints at steps 10,000, 11,000 and 11,921",
    "o3-32b-think-sft": "average of the two SFT runs (learning rates 1e-4 and 5e-5) at step 10,790",
    "o3-7b-think-sft": "released after step 43,000; its own step count is not published",
}


def _new_rows() -> list[dict]:
    rows = []
    for prefix, chain, stage, repo, pat, n, note in PICKED:
        cands = {}
        for b in K._get(f"https://huggingface.co/api/models/{A}{repo}/refs")["branches"]:
            if m := re.match(pat, b["name"]):
                cands[int(m.group(1))] = b["name"]
        steps = sorted(cands)
        chosen = K.pick([{"step": s, "tokens": s} for s in steps], n)
        assert chosen[-1]["step"] == steps[-1]
        for c in chosen[:-1]:  # the last target is the end of the stage
            rows.append({"key": f"{prefix}-{c['step']}", "line": chain, "stage": stage, "x": c["step"], "repo": A + repo,
                         "revision": cands[c["step"]], "note": note, "source": "new", "n_candidates": len(steps)})  # fmt: skip
    for key, chain, stage, step, repo, rev, note in EXTRA:
        rows.append({"key": key, "line": chain, "stage": stage, "x": step, "repo": A + repo, "revision": rev,
                     "note": note, "source": "new"})  # fmt: skip
    have = {r["key"] for r in rows} | {c["key"] for c in C.CKPTS}
    for (
        prefix,
        chain,
        stage,
        repo,
        rev,
        steps,
    ) in GRID:  # amendment 1: only the grid steps not scored yet
        rows += [{"key": f"{prefix}-{s}", "line": chain, "stage": stage, "x": s, "repo": A + repo, "revision": rev.format(s),
                  "note": FILL_NOTE, "source": "new", "amendment": 1} for s in steps if f"{prefix}-{s}" not in have]  # fmt: skip
    have |= {r["key"] for r in rows}
    for prefix, chain, stage, repo, pat, steps in GRID2:  # amendment 2
        cands = {}
        for b in sorted(
            b["name"]
            for b in K._get(f"https://huggingface.co/api/models/{A}{repo}/refs")["branches"]
        ):
            if m := re.match(pat, b):
                cands.setdefault(
                    int(m.group(1)), b
                )  # two names for one step: the first in sort order
        rows += [{"key": f"{prefix}-{s}", "line": chain, "stage": stage, "x": s, "repo": A + repo, "revision": cands[s],
                  "note": "run 1 of the averaged mid-training runs" if "mid1" in prefix else "", "source": "new", "amendment": 2}
                 for s in steps if f"{prefix}-{s}" not in have]  # fmt: skip
    for key, chain, stage, step, repo, rev, note, source in EXTRA2:
        rows.append({"key": key, "line": chain, "stage": stage, "x": step, "repo": A + repo, "revision": rev, "note": note,
                     "source": source, "amendment": 2})  # fmt: skip
    return rows


def _path(chain, stage, keys, steps, end=-1, note=""):
    return {"chain": chain, "stage": stage, "keys": keys, "steps": steps, "end": keys[end], "note": note}  # fmt: skip


def paths(rows: list[dict]) -> list[dict]:
    """Stage by stage and chain by chain: checkpoints from the stage's start to its published end."""
    new = lambda prefix: sorted((r for r in rows if r["key"].startswith(prefix + "-") and r["source"] == "new"
                                 and r["key"][len(prefix) + 1 :].isdigit()), key=lambda r: r["x"])  # fmt: skip
    ks = lambda rs: [r["key"] for r in rs]
    xs = lambda rs: [r["x"] for r in rs]
    e21 = lambda line, stage: [c for c in C.CKPTS if c["line"] == line and c["stage"] == stage]
    out = []
    m7, l7 = new("o3-7b-mid"), new("o3-7b-long")
    out.append(_path("o3-7b-think", "midtrain", ["o3-7b-pre", *ks(m7), "o3-7b-mid"], [0, *xs(m7), 47684]))  # fmt: skip
    out.append(_path("o3-7b-think", "longctx", ["o3-7b-mid", *ks(l7), "o3-7b-base"], [0, *xs(l7), 11921]))  # fmt: skip
    s7 = sorted((r for r in rows if r["line"] == "o3-7b-think" and r["stage"] == "sft" and r["x"]), key=lambda r: r["x"])  # fmt: skip
    out.append(_path("o3-7b-think", "sft", ["o3-7b-base", *ks(s7), "o3-7b-think-sft"], [0, *xs(s7), None], note=END_NOTE["o3-7b-think-sft"]))  # fmt: skip
    out.append(_path("o3-7b-think", "dpo", ["o3-7b-think-sft", "o3-7b-think-dpo"], [0, None]))
    rl = lambda line: sorted(
        (r for r in rows if r["line"] == line and r["stage"] == "rl"), key=lambda r: r["x"]
    )
    r = rl("o3-7b-think")
    out.append(_path("o3-7b-think", "rl", ["o3-7b-think-dpo", *ks(r)], [0, *xs(r)]))
    out.append(_path("o3-7b-instruct", "sft", ["o3-7b-think-sft", "o3-7b-inst-sft"], [0, None], note="starts from the Olmo 3 7B Think SFT model"))  # fmt: skip
    out.append(_path("o3-7b-instruct", "dpo", ["o3-7b-inst-sft", "o3-7b-inst-dpo"], [0, None]))
    r = e21("o3-7b-instruct", "rl")
    out.append(_path("o3-7b-instruct", "rl", ["o3-7b-inst-dpo", *ks(r)], [0, *xs(r)]))
    r = rl("o3-7b-rlzero")
    out.append(_path("o3-7b-rlzero", "rl", ["o3-7b-base", *ks(r)], [0, *xs(r)], note="RL straight from the base model, math only"))  # fmt: skip
    m13 = new("o2-13b-mid1")
    out.append(_path("o2-13b", "midtrain", ["o2-13b-pre", *ks(m13), "o2-13b-base"], [0, *xs(m13), 11931], note=END_NOTE["o2-13b-base"]))  # fmt: skip
    out.append(_path("o2-13b", "sft", ["o2-13b-base", "o2-13b-sft"], [0, None]))
    out.append(_path("o2-13b", "dpo", ["o2-13b-sft", "o2-13b-dpo"], [0, None]))
    start = "o2-13b-dpo"
    for rnd in (
        "rl1",
        "rl2",
        "rl3",
    ):  # each round starts from the previous round's release; later steps are past it
        r = sorted(
            (x for x in rows if x["line"] == "o2-13b" and x["stage"] == rnd), key=lambda c: c["x"]
        )
        final = f"o2-13b-{rnd}-final"
        out.append(_path("o2-13b", rnd, [start, *ks(r)], [0, *xs(r)], end=1 + ks(r).index(final), note="the last checkpoint (step 780) is past the round's release"))  # fmt: skip
        start = final
    m27 = new("o2-7b-mid1")
    out.append(_path("o2-7b", "midtrain", ["o2-7b-pre", *ks(m27), "o2-7b-base"], [0, *xs(m27), 11931],
                     note="in-run points: first of three runs; end: " + END_NOTE["o2-7b-base"]))  # fmt: skip
    out.append(_path("o2-7b", "sft", ["o2-7b-base", "o2-7b-sft"], [0, None]))
    out.append(_path("o2-7b", "dpo", ["o2-7b-sft", "o2-7b-dpo"], [0, None]))
    r27 = new("o2-7b-rl")
    out.append(_path("o2-7b", "rl", ["o2-7b-dpo", *ks(r27), "o2-7b-rl-final"], [0, *xs(r27), None],
                     note="the release is not one of the public step revisions; its step count is not published"))  # fmt: skip
    m32, l32, s32 = new("o3-32b-mid1"), new("o3-32b-long"), new("o3-32b-think-sft1")
    out.append(_path("o3-32b-think", "midtrain", ["o3-32b-pre", *ks(m32), "o3-32b-mid"], [0, *xs(m32), 23842], note="in-run points: first of two runs; end: their average"))  # fmt: skip
    out.append(_path("o3-32b-think", "longctx", ["o3-32b-mid", *ks(l32), "o3-32b-base"], [0, *xs(l32), 11921], note=END_NOTE["o3-32b-base"]))  # fmt: skip
    out.append(_path("o3-32b-think", "sft", ["o3-32b-base", *ks(s32), "o3-32b-think-sft"], [0, *xs(s32), 10790], note=END_NOTE["o3-32b-think-sft"]))  # fmt: skip
    out.append(_path("o3-32b-think", "dpo", ["o3-32b-think-sft", "o3-32b-think-dpo"], [0, None]))
    r = sorted(e21("o3-32b-think", "rl"), key=lambda c: c["x"])
    out.append(_path("o3-32b-think", "rl", ["o3-32b-think-dpo", *ks(r)], [0, *xs(r)]))
    return out


def resolve() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    e21 = {r["key"]: r for r in json.loads((C.RES / "checkpoints.json").read_text())}
    e24 = {r["key"]: r for r in json.loads((K.RES / "checkpoints.json").read_text())}
    rows = []
    for c in C.CKPTS:
        src = "E24" if c["key"] in FROM_E24 else "E21"
        rows.append({**{k: c[k] for k in ("key", "line", "stage", "x", "repo", "revision", "note")}, "source": src, "amendment": 0})  # fmt: skip
    rows += _new_rows()
    for r in rows:
        d = K._get(f"https://huggingface.co/api/models/{r['repo']}/revision/{r['revision']}?blobs=true")  # fmt: skip
        files = {s["rfilename"]: s for s in d["siblings"]}
        fmt = "safetensors"
        w = [s for f, s in files.items() if f.endswith(".safetensors")]
        if not w:  # OLMo-2-1124-13B-SFT ships pickled shards only (loaded with weights_only=True)
            fmt, w = "bin", [s for f, s in files.items() if f.endswith(".bin")]
        assert w and "tokenizer.json" in files and "config.json" in files, r
        size = LINES[r["line"]]["size"]
        r.setdefault("amendment", 0)
        r |= {"sha": d["sha"], "weights_gb": round(sum(s["size"] for s in w) / 1e9, 1), "weights_format": fmt,
              "weights_sha256_first": min(w, key=lambda s: s["rfilename"])["lfs"]["sha256"][:16], "n_shards": len(w),
              "tokenizer_blob": files["tokenizer.json"].get("blobId"), "size": size, "fn": FN[size],
              "e21_key": r["key"] if r["key"] in e21 else None, "e24_key": FROM_E24.get(r["key"]),
              "scored_here": r["source"] != "E24", "step_note": END_NOTE.get(r["key"], "")}  # fmt: skip
        if r["key"] in e21:  # the same commit E21 scored
            assert e21[r["key"]]["sha"] == r["sha"], r["key"]
        if r["e24_key"]:
            assert e24[r["e24_key"]]["sha"] == r["sha"], r["key"]
        print(r["key"], r["source"], r["revision"], r["sha"][:10], r["weights_gb"], flush=True)
    P = paths(rows)
    by = {r["key"]: r for r in rows}
    assert len(by) == len(rows) and all(k in by for p in P for k in p["keys"])
    used = {k for p in P for k in p["keys"]}
    assert used == set(by), set(by) ^ used
    (RES / "checkpoints.json").write_text(json.dumps(rows, indent=1))
    (RES / "paths.json").write_text(json.dumps(P, indent=1))
    md = ["# E25 checkpoints", "",
          ("Resolved against the Hugging Face API by `experiments/e25_ckpts.py` (rule in its docstring and in `notes/e25_design.md`). "
           "These are public revisions of Ai2's OLMo models, not our training outputs. `source`: E21 = also scored in E21 (same commit), "
           "E24 = scored in E24 and reused, new = added here. `step` = optimiser steps inside the stage (empty: not published). "
           "One table per stage of each chain, from the checkpoint the stage started from to its published end."), ""]  # fmt: skip
    for p in P:
        md += [f"## {LINES[p['chain']]['label']}: {STAGE[p['stage']]}" + (f" ({p['note']})" if p["note"] else ""), "",
               "| key | step | repo | revision | commit | GB | source | note |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for k, s in zip(p["keys"], p["steps"], strict=True):
            r = by[k]
            role = " (start)" if k == p["keys"][0] else " (end of stage)" if k == p["end"] else ""
            md.append(f"| {k}{role} | {'' if s is None else s} | {r['repo']} | {r['revision']} | {r['sha'][:12]} | {r['weights_gb']} | "
                      f"{r['source']}{' = ' + r['e24_key'] if r['e24_key'] else ''} | {r['note']} |")  # fmt: skip
        md.append("")
    (RES / "checkpoints.md").write_text("\n".join(md))
    n = {s: sum(r["source"] == s for r in rows) for s in ("E21", "E24", "new")}
    print(len(rows), "checkpoints", n, "to score:", sum(r["scored_here"] for r in rows),
          {f: sum(r["scored_here"] and r["fn"] == f for r in rows) for f in set(FN.values())})  # fmt: skip


if __name__ == "__main__":
    resolve()
