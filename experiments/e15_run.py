"""E15 driver: the configuration grid, launching runs on the Modal app validation/modal_e15.py
and collecting their result files into results/e15_rewire/runs/<name>/. Nothing runs locally.

    uv run experiments/e15_run.py list                      # every configuration name
    uv run experiments/e15_run.py launch NAME [NAME ...]    # spawn (detached); ids -> calls.json
    uv run experiments/e15_run.py collect                   # fetch finished runs, print status
    uv run experiments/e15_run.py score RUN --sets a,b [--tag t] [--only-top K] [--zero ...]

Names
  q38_<task>_n<pairs>_dense_s<seed>[_shuf]          phase 1: all neurons learn, gates on
  q38_<task>_n<pairs>_sel_l<penalty>_s<seed>[_shuf]  phase 2: the original recipe from that state
  q38_<task>_n<pairs>_l<penalty>_s<seed>             the original recipe alone (no dense phase)
  task    cur    natural task, four-stage curriculum (dense stage per curriculum stage; the
                 selection stage runs on the last stage's mix)
          plain  natural task, full conversations only
          char   positive control (one assistant word as single characters)
          hash   control (b): text-hash labels on full natural conversations
  _shuf   control (a): labels shuffled per pair and side
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import modal
from e15_common import (
    DENSE_STEPS,
    MODELS,
    ORIG,
    PENALTIES,
    RES,
    ROOT,
    SIZES,
    STAGE_STEPS,
    curriculum,
    dense_stages,
    plain,
    pools,
    select_stage,
)

sys.path.insert(0, str(ROOT / "validation"))
from modal_e15 import code_hash

APP = "split-tokens_individual_e15-rewire_kill-2026-11-30"
CALLS = RES / "calls.json"
EV = lambda name, **kw: {"name": name, "file": f"e15_eval_q38_{name}", **kw}
DEV_NAT = {"nat_val": {"file": "e15_eval_q38_nat_val", "n": 24, "nfr": 1}}
DEV_CANON = {"canon_span": {"file": "e15_eval_q38_canon_span", "n": 24, "nfr": 1}}
DEV_CHAR = {"char_val": {"file": "e15_eval_q38_char_val", "n": 24, "nfr": 1}}


def pen(x: float) -> str:
    return f"{x:.0e}".replace("e-0", "e-")


def make(recipe: str, n: int, l0: float, seed: int = 0, control: str = "", **over) -> dict:
    name = f"q38_{recipe}_n{n}_l{pen(l0)}_s{seed}" + (f"_{control}" if control else "")
    cfg = {"name": name, "model": MODELS["q38"], "seed": seed, **ORIG, "l0": l0, "labels": "shuffled" if control == "shuf" else "true"}  # fmt: skip
    if recipe == "cur":
        cfg["data"], cfg["stages"] = curriculum(n)
        cfg["dev"] = {**DEV_NAT, **DEV_CANON}
        cfg["evals"] = [EV("nat_val"), EV("nat_div"), EV("canon_span")]
    elif recipe == "plain":
        cfg["data"], cfg["stages"] = plain("s4_full", n)
        cfg["dev"] = DEV_NAT
        cfg["evals"] = [EV("nat_val"), EV("nat_div")]
    elif recipe == "char":
        cfg["data"], cfg["stages"] = plain("char", n)
        cfg["dev"] = DEV_CHAR
        cfg["evals"] = [EV("char_val"), EV("syn_char_n1")]
    elif recipe == "hash":
        cfg["data"], cfg["stages"] = plain("s4_full", n)
        cfg["labels"] = "hash"
        cfg["dev"] = DEV_NAT
        cfg["evals"] = [EV("nat_val", labels="hash"), EV("nat_div", labels="hash")]
    if control == "shuf":
        for e in cfg["evals"]:
            e["labels"] = "shuffled"
    cfg.update(over)
    return cfg


DEV_CANONVAL = {"canonval_syn": {"file": "e15_eval_q38_canonval_syn", "n": 48, "nfr": 1}}
CANON_EVALS = ["canonval_syn", "canontest_random", "canontest_shift", "canontest_likely", "canontest_mlikely", "canontest_nat", "nat_div_e2c"]  # fmt: skip
TASK_EVAL = {  # task -> (dev sets during training, evaluation sets after it)
    "canon": (DEV_CANONVAL, CANON_EVALS),  # canonicality follow-up (PREREG amendment 2)
    "cur": ({**DEV_NAT, **DEV_CANON}, ["nat_val", "nat_div", "canon_span"]),
    "plain": (DEV_NAT, ["nat_val", "nat_div"]),
    "hash": (DEV_NAT, ["nat_val", "nat_div"]),
    "char": (DEV_CHAR, ["char_val", "syn_char_n1"]),
}


def _two_phase(task: str, n: int, seed: int, control: str) -> dict:
    labels = "hash" if task == "hash" else "shuffled" if control == "shuf" else "true"
    dev, evs = TASK_EVAL[task]
    cfg = {"model": MODELS["q38"], "seed": seed, **ORIG, "labels": labels, "data": pools(task, n), "dev": dev}  # fmt: skip
    cfg["evals"] = [EV(e, **({} if labels == "true" else {"labels": labels})) for e in evs]
    return cfg


def dense(task: str, n: int, seed: int = 0, control: str = "", **over) -> dict:
    """Phase 1: every neuron's read change learns, all gates on (one dense stage per curriculum
    stage). Evaluated as it is ("all 1,114,112 neurons changed")."""
    cfg = _two_phase(task, n, seed, control)
    cfg["name"] = f"q38_{task}_n{n}_dense_s{seed}" + (f"_{control}" if control else "")
    cfg["stages"] = dense_stages(task)
    cfg.update(over)
    return cfg


def sel(task: str, n: int, l0: float, seed: int = 0, control: str = "", **over) -> dict:
    """Phase 2: the original recipe (one selection stage, penalty l0) started from the end of
    the dense run of the same task, size, seed and control."""
    cfg = _two_phase(task, n, seed, control)
    d = dense(task, n, seed, control)
    cfg["name"] = f"q38_{task}_n{n}_sel_l{pen(l0)}_s{seed}" + (f"_{control}" if control else "")
    cfg["l0"] = l0
    cfg["init"] = {"run": d["name"], "stage": len(d["stages"]) - 1}
    cfg["stages"] = [select_stage(task)]
    cfg.update(over)
    return cfg


def fixed(task: str, n: int, source: str, kind: str, seed: int = 0, **over) -> dict:
    """Control (d): gates fixed ON for a given neuron set, trained from zero with no dense phase
    and no penalty, on the same pairs, for as many steps as the dense + selection phases of the
    two-phase recipe took (single-task runs). `source`: the selection run whose neurons count.
      rand      as many neurons, uniformly at random over all layers
      randlayer as many neurons, the same number per layer as the selected set
      retrain   the selected neurons themselves (shared rank-4 form, fresh directions)
      rows      the selected neurons, a full new gate row and up row each (rank 0, lr 3e-4)"""
    import random

    units = json.loads((RES / "runs" / source / "units.json").read_text())["units"]
    rng = random.Random(f"e15-fixed-{kind}-{seed}")
    if kind == "rand":
        flat = rng.sample(range(64 * 17408), len(units))
        units = sorted([i // 17408, i % 17408] for i in flat)
    elif kind == "randlayer":
        by = {}
        for l, _ in units:
            by[l] = by.get(l, 0) + 1
        units = sorted([l, i] for l, k in by.items() for i in rng.sample(range(17408), k))
    cfg = _two_phase(task, n, seed, "")
    cfg["name"] = f"q38_{task}_n{n}_fix_{kind}_s{seed}"
    cfg["units"], cfg["rows"], cfg["source"] = units, kind == "rows", source
    cfg["l0"] = 0.0
    if kind == "rows":
        cfg["lr"] = 3e-4
    steps = DENSE_STEPS * len(dense_stages(task)) + STAGE_STEPS
    cfg["stages"] = [select_stage(task, steps=steps, freeze=0)]
    cfg.update(over)
    return cfg


GEN_SETS = ["nat_ident", "x36_nat_div", "forge", "e7", "placebo_char_n1", "placebo_split_n2", "placebo_shift_n2", "syn_char_n1", "syn_char_all", "syn_split_n1", "syn_split_n2", "syn_shift_n1", "syn_matched", "nat_single", "nat_trunc", "canon_span", "canon_syn", "nat_div"]  # fmt: skip


def grid() -> dict[str, dict]:
    """Every configuration of the two-phase recipe (PREREG.md, amendment 1), plus the runs of
    the unchanged original recipe (`make`)."""
    out = [make("char", 512, 6e-4), make("plain", 512, 6e-4)]  # original recipe, no dense phase
    for task, sizes in (("cur", SIZES), ("char", (8, 32, 128, 512)), ("plain", (512, 2048))):
        out += [dense(task, n) for n in sizes]
        out += [sel(task, n, 6e-4) for n in sizes]
    out += [sel(t, 512, l0) for t in ("cur", "char") for l0 in PENALTIES]  # sparsity frontier
    for s in (1, 2):  # seeds of the primary configuration
        out += [dense("cur", 512, s), sel("cur", 512, 6e-4, s)]
    for task in ("cur", "char"):  # control (a): shuffled labels
        out += [dense(task, 512, control="shuf"), sel(task, 512, 6e-4, control="shuf")]
    out += [dense("hash", 512), sel("hash", 512, 6e-4)]  # control (b): text-hash labels
    return {c["name"]: c for c in out}


def smoke() -> dict:
    data, stages = curriculum(16, steps=6, freeze=2)
    c = make("cur", 16, 6e-4, name="smoke", data=data, stages=stages[2:], save_every=2, dev_every=3)
    c["dev"] = {"nat_val": {"file": "e15_eval_q38_nat_val", "n": 4, "nfr": 1}}
    c["evals"] = [EV("nat_val", n=6), EV("nat_ident", n=6)]
    return c


def calls() -> dict:
    return json.loads(CALLS.read_text()) if CALLS.exists() else {}


def launch(cfgs: list[dict], dtype: str = "bfloat16") -> None:
    R = modal.Cls.from_name(APP, "Rewire")
    book = calls()
    for c in cfgs:
        c = {**c, "code": code_hash()}  # a warm container with an older e15_lib.py refuses
        fc = R(model=c["model"], dtype=dtype).train.spawn(c)
        book[c["name"]] = {"id": fc.object_id, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "train"}  # fmt: skip
        print("spawned", c["name"], fc.object_id, flush=True)
        (RES / "cfgs").mkdir(parents=True, exist_ok=True)
        (RES / "cfgs" / f"{c['name']}.json").write_text(json.dumps(c, indent=1))
    CALLS.write_text(json.dumps(book, indent=1))


def pull(run: str, names: list[str] | None = None) -> Path:
    files = modal.Function.from_name(APP, "fetch").remote(run, names)
    d = RES / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    for k, b in files.items():
        (d / k).write_bytes(b)
    return d


def collect() -> None:
    book = calls()
    for name, c in book.items():
        if c.get("done"):
            continue
        try:
            res = modal.FunctionCall.from_id(c["id"]).get(timeout=0)
        except TimeoutError:
            print(f"{name}: running", flush=True)
            continue
        except Exception as e:  # noqa: BLE001
            c["error"] = repr(e)[:500]
            print(f"{name}: FAILED {c['error']}", flush=True)
            cfg_path = RES / "cfgs" / f"{name}.json"
            if "stale container" in c["error"] and c["kind"] == "train" and c.get("retries", 0) < 8:
                cfg = json.loads(cfg_path.read_text())  # the warm container retired itself: again
                fc = modal.Cls.from_name(APP, "Rewire")(model=cfg["model"]).train.spawn({**cfg, "code": code_hash()})  # fmt: skip
                c.update(id=fc.object_id, retries=c.get("retries", 0) + 1)
                c.pop("error")
                print(f"{name}: relaunched {fc.object_id}", flush=True)
            continue
        if c["kind"] not in (
            "train",
            "score",
        ):  # probes: keep the returned scores; others: files stay on the Volume
            if c["kind"] == "probe":
                (RES / f"{name.replace(':', '_')}.json").write_text(json.dumps(res))
            if c["kind"] == "overlap":  # numpy arrays inside: store as lists
                (RES / "interp").mkdir(exist_ok=True)
                (RES / "interp" / f"{name.replace(':', '_')}.json").write_text(json.dumps(res, default=lambda o: o.tolist()))  # fmt: skip
            c["done"], c["call_sec"] = True, res.get("call_sec") if isinstance(res, dict) else None
            print(f"{name}: done sec={c['call_sec']}", flush=True)
            continue
        pull(name if c["kind"] == "train" else res["run"])
        c["done"], c["call_sec"] = True, res.get("call_sec")
        ev = {k: (round(100 * v["acc"], 1), None if v["paired"] is None else round(100 * v["paired"], 1)) for k, v in res["evals"].items()}  # fmt: skip
        print(f"{name}: done n_units={res.get('n_units')} sec={res.get('call_sec')} {ev}", flush=True)  # fmt: skip
    CALLS.write_text(json.dumps(book, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "launch", "collect", "smoke", "score"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--sets", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--labels", default="true")
    ap.add_argument("--zero", default="", help="JSON file with {'units': [[layer, neuron], ...]} whose output is set to 0")  # fmt: skip
    ap.add_argument("--only", default="", help="JSON file with {'units': ...}: apply the change of these units only")  # fmt: skip
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    g = grid()
    if a.cmd == "list":
        for k, c in g.items():
            print(k, sum(s["steps"] for s in c["stages"]), "steps", {k: v["n"] for k, v in c["data"].items()})  # fmt: skip
    elif a.cmd == "smoke":
        R = modal.Cls.from_name(APP, "Rewire")
        c = smoke()
        res = R(model=c["model"]).train.remote({**c, "force": True})
        print(json.dumps(res, indent=1))
        print(sorted(p.name for p in pull("smoke").iterdir()))
    elif a.cmd == "launch":
        launch([g[n] for n in a.names])
    elif a.cmd == "collect":
        collect()
    elif a.cmd == "score":
        R = modal.Cls.from_name(APP, "Rewire")
        evals = [EV(s, labels=a.labels, **({"n": a.n} if a.n else {})) for s in a.sets.split(",")]
        units = lambda p: json.loads(Path(p).read_text())["units"] if p else None
        book = calls()
        for run in a.names:
            fc = R(model=MODELS["q38"]).score.spawn(run, evals, a.tag, units(a.only), units(a.zero), None, code_hash())  # fmt: skip
            book[f"score:{run}:{a.tag}:{a.sets}"] = {"id": fc.object_id, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "score"}  # fmt: skip
            print("spawned score", run, a.tag, a.sets, fc.object_id)
        CALLS.write_text(json.dumps(book, indent=1))


if __name__ == "__main__":
    main()
