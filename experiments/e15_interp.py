"""E15: what do the rewired neurons do? Driver + local analysis for one run.

    uv run experiments/e15_interp.py launch RUN --task char_val --test syn_char_n1
    uv run experiments/e15_interp.py analyze RUN --task char_val --test syn_char_n1
    -> results/e15_rewire/interp/<RUN>.json

launch (all on Modal, base and rewired model in the same container):
  removal    validation loss / accuracy with the change of one neuron at a time removed
  inspect    activation of every rewired neuron at every token of (a) ordinary text and (b)
             task pairs with region labels, in the base model and in the rewired model; logit
             lens of the neurons' output vectors
  ablate     test accuracy with the rewired neurons' OUTPUT set to zero, in the rewired model and
             in the base model
  where      test accuracy with the change applied only at the differing tokens, only at the
             question, only at the rest of the conversation
analyze: reads those files and reduces them to a few facts per neuron.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time

import modal
import numpy as np
from e15_common import DATA, MODELS, RES, auroc, read_jsonl
from e15_run import APP, CALLS, EV, calls, pull

REGION = {0: "conversation", 1: "differing tokens", 2: "question"}


def launch(run: str, task: str, test: str, max_units: int = 0) -> None:
    R = modal.Cls.from_name(APP, "Rewire")(model=MODELS["q38"])
    every = units = json.loads((RES / "runs" / run / "units.json").read_text())["units"]
    if max_units and len(units) > max_units:  # too many to remove one by one: the largest changes
        norms = modal.Function.from_name(APP, "unit_norms").remote(run)
        units = [[l, n] for l, n, _ in norms[:max_units]]
        (RES / "interp").mkdir(exist_ok=True)
        (RES / "interp" / f"units_{run}.json").write_text(json.dumps({"units": units, "of": len(norms), "rule": "largest coefficient norm"}))  # fmt: skip
    book, stamp = calls(), time.strftime("%Y-%m-%dT%H:%M:%S")
    extra = [] if task.startswith("canon") else [EV("nat_val")]
    jobs = {
        "removal": R.removal.spawn(
            run, {"name": task, "file": f"e15_eval_q38_{task}", "n": 150, "nfr": 1}, units
        ),
        "inspect_ordinary": R.inspect.spawn(run, units, "e15_interp_ordinary", "ordinary"),
        "inspect_task": R.inspect.spawn(run, units, f"e15_interp_task_{task}", "task"),
        "ablate_tuned": R.score.spawn(run, [EV(test)], "zero_", None, every),
        "ablate_base": R.score.spawn(f"base_zero_{run}", [EV(test), *extra], "", None, every),
    }
    for name, regs in (("span", [1]), ("question", [2]), ("rest", [0]), ("notq", [0, 1])):
        jobs[f"where_{name}"] = R.score.spawn(run, [EV(f"{test}_reg")], f"where_{name}_", None, None, regs)  # fmt: skip
    for k, fc in jobs.items():
        book[f"interp:{run}:{k}"] = {"id": fc.object_id, "at": stamp, "kind": "interp"}
        print("spawned", k, fc.object_id)
    CALLS.write_text(json.dumps(book, indent=1))


def acc(path) -> dict:
    recs = read_jsonl(path)
    hit = [0.5 if r["s"][k] == 0 else float((r["s"][k] > 0) == (r["lab"][k] == 0)) for r in recs for k in ("pos", "neg")]  # fmt: skip
    pair = [float(r["s"]["pos"] > r["s"]["neg"]) if r["s"]["pos"] != r["s"]["neg"] else 0.5 for r in recs]  # fmt: skip
    return {"n": len(recs), "acc": float(np.mean(hit)), "paired": float(np.mean(pair)), "says_live_pos": float(np.mean([r["s"]["pos"] > 0 for r in recs])), "says_live_neg": float(np.mean([r["s"]["neg"] > 0 for r in recs]))}  # fmt: skip


def analyze(run: str, task: str, test: str) -> None:
    from splittok.core import get_tokenizer

    tok = get_tokenizer(MODELS["q38"])
    piece = lambda t: tok.decode([int(t)])
    d = pull(run)
    pull(f"base_zero_{run}")
    sub = RES / "interp" / f"units_{run}.json"  # (a subset was analysed: launch --max-units)
    units = [tuple(u) for u in json.loads((sub if sub.exists() else d / "units.json").read_text())["units"]]  # fmt: skip
    out = {"run": run, "n_units": len(units), "units": {}}

    # ---- removal cost (the original repository's ranking)
    rem = json.loads((d / f"removal_{task}.json").read_text())
    out["removal"] = {"base": rem["base"], "full": rem["full"], "n_pairs": rem["full"]["n"]}
    cost = {tuple(u["unit"]): u for u in rem["units"]}

    # ---- ordinary text: what each neuron responds to in the base model
    z = np.load(d / "acts_ordinary.npz")
    corpus = read_jsonl(DATA / "e15_interp_ordinary.jsonl.gz")
    ids = np.concatenate([np.array(r["ids"]) for r in corpus])
    seq = np.concatenate([np.full(len(r["ids"]), i) for i, r in enumerate(corpus)])
    starts = np.r_[0, np.cumsum(z["lengths"])[:-1]]
    assert len(ids) == z["base"].shape[0]

    def contexts(v, k=8, before=10, after=2):
        res, per = [], {}
        for i in np.argsort(-v)[: k * 6]:
            s = int(seq[i])
            if per.get(s, 0) >= 2:
                continue
            per[s] = per.get(s, 0) + 1
            a, b = max(starts[s], i - before), min(starts[s] + z["lengths"][s], i + 1 + after)
            res.append({"left": "".join(piece(t) for t in ids[a:i]), "tok": piece(ids[i]), "right": "".join(piece(t) for t in ids[i + 1 : b]), "value": round(float(v[i]), 2), "src": corpus[s]["id"].split("-")[0]})  # fmt: skip
            if len(res) == k:
                break
        return res

    def top_tokens(v, k=10, min_n=5):
        order = np.argsort(ids, kind="stable")
        uniq, first, cnt = np.unique(ids[order], return_index=True, return_counts=True)
        means = np.add.reduceat(v[order], first) / cnt
        keep = cnt >= min_n
        best = np.argsort(-means[keep])[:k]
        return [[piece(uniq[keep][j]), round(float(means[keep][j]), 2), int(cnt[keep][j])] for j in best]  # fmt: skip

    # ---- task pairs: base against rewired, by region and by member of the pair
    zt = np.load(d / "acts_task.npz")
    rows = read_jsonl(DATA / f"e15_interp_task_{task}.jsonl.gz")
    reg = np.concatenate([np.array(r["reg"]) for r in rows])
    side = np.concatenate([np.full(len(r["ids"]), r["id"].endswith("|pos")) for r in rows])
    last = np.cumsum(zt["lengths"]) - 1  # the answer position of every sequence
    is_pos = np.array([r["id"].endswith("|pos") for r in rows])
    lens = {tuple(x["unit"]): x for x in json.loads((d / "lens_ordinary.json").read_text())}
    ends = np.cumsum(zt["lengths"])

    def mx(v):
        return np.array([v[a:e].max() for a, e in zip(ends - zt["lengths"], ends)])

    for j, u in enumerate(units):
        b, t = zt["base"][:, j].astype(np.float32), zt["tuned"][:, j].astype(np.float32)
        ob = z["base"][:, j].astype(np.float32)
        ot = z["tuned"][:, j].astype(np.float32)
        by = {}
        for r, name in REGION.items():
            for s, sname in ((True, "odd member"), (False, "canonical member")):
                m = (reg == r) & (side == s)
                if m.any():
                    by[f"{name} | {sname}"] = [round(float(b[m].mean()), 3), round(float(t[m].mean()), 3)]  # fmt: skip
        # does the neuron itself separate the two members: at the answer position, and by its
        # largest value anywhere in the sequence
        sep = {
            "answer position, base": auroc(b[last][is_pos], b[last][~is_pos]),
            "answer position, rewired": auroc(t[last][is_pos], t[last][~is_pos]),
            "max over sequence, base": auroc(mx(b)[is_pos], mx(b)[~is_pos]),
            "max over sequence, rewired": auroc(mx(t)[is_pos], mx(t)[~is_pos]),
        }
        le = lens[u]
        out["units"][f"L{u[0]}.N{u[1]}"] = {
            "layer": u[0],
            "neuron": u[1],
            "removal": {
                "d_loss": round(cost[u]["loss"] - rem["full"]["loss"], 4),
                "d_acc": round(cost[u]["acc"] - rem["full"]["acc"], 4),
            },
            "base_top_contexts": contexts(ob),
            "base_top_tokens": top_tokens(ob),
            "ordinary_text": {
                "base_mean": round(float(ob.mean()), 3),
                "base_sd": round(float(ob.std()), 3),
                "mean_abs_change": round(float(np.abs(ot - ob).mean()), 3),
                "base_q99": round(float(np.quantile(ob, 0.99)), 2),
            },
            "task_by_region": by,
            "separates_members_auroc": {k: round(v, 3) for k, v in sep.items()},
            "rewired_top_contexts_task": [],
            "writes_up": [[piece(i), round(v, 2)] for i, v in le["up"][:10]],
            "writes_down": [[piece(i), round(v, 2)] for i, v in le["down"][:10]],
            "write_norm": round(le["norm"], 3),
        }
        tids = np.concatenate([np.array(r["ids"]) for r in rows])
        ts = np.r_[0, np.cumsum(zt["lengths"])[:-1]]
        tseq = np.concatenate([np.full(len(r["ids"]), i) for i, r in enumerate(rows)])
        for i in np.argsort(-(t - b))[:6]:  # where training raised the neuron most
            s = int(tseq[i])
            a = max(ts[s], i - 10)
            out["units"][f"L{u[0]}.N{u[1]}"]["rewired_top_contexts_task"].append({"left": "".join(piece(x) for x in tids[a:i]), "tok": piece(tids[i]), "base": round(float(b[i]), 2), "rewired": round(float(t[i]), 2), "region": REGION[int(reg[i])], "member": "odd" if side[i] else "canonical"})  # fmt: skip

    # ---- ablations and positions
    out["test_full"] = acc(d / f"eval_{test}.jsonl.gz") if (d / f"eval_{test}.jsonl.gz").exists() else None  # fmt: skip
    out["ablate_rewired_model"] = acc(d / f"eval_zero_{test}.jsonl.gz")
    bz = RES / "runs" / f"base_zero_{run}"
    out["ablate_base_model"] = {k: acc(bz / f"eval_{k}.jsonl.gz") for k in (test, "nat_val") if (bz / f"eval_{k}.jsonl.gz").exists()}  # fmt: skip
    out["where"] = {k: acc(d / f"eval_where_{k}_{test}_reg.jsonl.gz") for k in ("span", "question", "rest", "notq") if (d / f"eval_where_{k}_{test}_reg.jsonl.gz").exists()}  # fmt: skip
    (RES / "interp").mkdir(exist_ok=True)
    with gzip.open(RES / "interp" / f"{run}.json.gz", "wt") as f:
        json.dump(out, f)
    rank = sorted(out["units"].items(), key=lambda kv: -kv[1]["removal"]["d_loss"])
    print(json.dumps({k: out[k] for k in ("removal", "test_full", "ablate_rewired_model", "ablate_base_model", "where")}, indent=1))  # fmt: skip
    for name, u in rank[:12]:
        print(name, u["removal"], u["separates_members_auroc"], [c["tok"] for c in u["base_top_contexts"][:6]], u["task_by_region"])  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["launch", "analyze"])
    ap.add_argument("run")
    ap.add_argument("--task", default="char_val")
    ap.add_argument("--test", default="syn_char_n1")
    ap.add_argument("--max-units", type=int, default=0, help="analyse only the K neurons with the largest change")  # fmt: skip
    a = ap.parse_args()
    if a.cmd == "launch":
        launch(a.run, a.task, a.test, a.max_units)
    else:
        analyze(a.run, a.task, a.test)
