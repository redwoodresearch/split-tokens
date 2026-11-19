"""E15 driver: the configuration grid, launching runs on the Modal app validation/modal_e15.py
and collecting their result files into results/e15_rewire/runs/<name>/. Nothing runs locally.

    uv run experiments/e15_run.py list                      # every configuration name
    uv run experiments/e15_run.py launch NAME [NAME ...]    # spawn (detached); ids -> calls.json
    uv run experiments/e15_run.py collect                   # fetch finished runs, print status
    uv run experiments/e15_run.py score RUN --sets a,b [--tag t] [--only-top K] [--zero ...]

Names: q38_<recipe>_n<pairs>_l<penalty>_s<seed>[_<control>]
  recipe  cur    four-stage curriculum (350 steps per stage), natural task
          plain  the original single-stage recipe on full natural conversations
          char   positive control (one assistant word as single characters), single stage
          hash   control (b): text-hash labels on full natural conversations, single stage
  control shuf   labels shuffled per pair and side
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import modal
from e15_common import MODELS, ORIG, PENALTIES, RES, SIZES, curriculum, plain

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


def grid() -> dict[str, dict]:
    """Every pre-specified configuration (results/e15_rewire/PREREG.md)."""
    out = []
    out += [make("cur", n, 6e-4) for n in SIZES]  # training-set size, original penalty
    out += [make("cur", 512, l0) for l0 in PENALTIES]  # sparsity frontier at the primary size
    out += [make("cur", 512, 6e-4, seed=s) for s in (1, 2)]  # seeds of the primary configuration
    out += [make("plain", n, 6e-4) for n in (128, 512, 2048)]  # no curriculum
    out += [make("char", n, 6e-4) for n in (8, 32, 128, 512)]  # positive control: size
    out += [make("char", 512, l0) for l0 in PENALTIES]  # positive control: sparsity frontier
    out += [make("cur", 512, 6e-4, control="shuf"), make("char", 512, 6e-4, control="shuf"), make("plain", 512, 6e-4, control="shuf")]  # fmt: skip
    out += [make("hash", 512, 6e-4)]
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
            fc = R(model=MODELS["q38"]).score.spawn(run, evals, a.tag, units(a.only), units(a.zero))
            book[f"score:{run}:{a.tag}:{a.sets}"] = {"id": fc.object_id, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "score"}  # fmt: skip
            print("spawned score", run, a.tag, a.sets, fc.object_id)
        CALLS.write_text(json.dumps(book, indent=1))


if __name__ == "__main__":
    main()
