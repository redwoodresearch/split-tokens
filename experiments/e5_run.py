"""E5 driver: sends the inputs built by e5_build.py to the Modal app validation/modal_probe.py
and stores what comes back in results/e5_probes/. Nothing here runs a model locally.

    modal deploy validation/modal_probe.py
    uv run experiments/e5_run.py info     --model q38
    uv run experiments/e5_run.py dupcheck --model q38
    uv run experiments/e5_run.py extract  --model q38                      # bf16, everything
    uv run experiments/e5_run.py extract  --model q38 --dtype float32 --n-train 800 \
                                          --variants native replay placebo rerun
    uv run experiments/e5_run.py analyze  --model q38 [--dtype float32]
    uv run experiments/e5_run.py steer    --model q38 --layers 16 40      # exploratory
    modal app stop split-tokens_individual_e5-probes_kill-2026-11-25

A run is `<model slug>_<bf16|f32>`; activations stay in the Modal Volume under e5/<run>/.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from pathlib import Path

import modal
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
from modal_probe import APP_NAME

OUT = ROOT / "results" / "e5_probes"
MODELS = {"q38": "Qwen/Qwen3.8-27B", "q36": "Qwen/Qwen3.6-35B-A3B"}
N_BLOCKS = {"q38": 64, "q36": 40}
SHORT = {"bfloat16": "bf16", "float32": "f32"}


def load_inputs(slug: str):
    with gzip.open(OUT / f"inputs_{slug}.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    return rows[0], rows[1:]


class Log:
    def __init__(self, name: str):
        self.f = (OUT / f"log_{name}.txt").open("a")

    def __call__(self, *a):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["info", "dupcheck", "extract", "analyze", "steer"])
    ap.add_argument("--model", default="q38", choices=list(MODELS))
    ap.add_argument("--dtype", default="bfloat16", choices=list(SHORT))
    ap.add_argument("--variants", nargs="+", default=["native", "replay", "placebo", "split", "char", "rerun"])  # fmt: skip
    ap.add_argument("--n-train", type=int, default=0, help="random subset of train pairs (0 = all)")
    ap.add_argument("--n-test", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=64)
    ap.add_argument("--shards", type=int, nargs="*", help="only these shard numbers")
    ap.add_argument("--suffix", default="", help="appended to the run name (e.g. _smoke)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--only-run", help="analyze: restrict to the conversations of this other run")
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    run = f"{slug}_{SHORT[a.dtype]}{a.suffix}"
    log = Log(f"{a.cmd}_{run}")
    head, items = load_inputs(slug)
    nb = N_BLOCKS[a.model]
    layers = a.layers or [round(i * nb / 8) for i in range(9)]  # 0 = embeddings, i = after block i
    probe = modal.Cls.from_name(APP_NAME, "Probe")(model=model, dtype=a.dtype)
    div = [r for r in items if r["kind"] == "divergent"]

    if a.cmd == "info":
        r = probe.info.remote(div[0]["variants"]["replay"], head["cand_ids"])
        np.save(OUT / f"unembed_{run}.npy", r.pop("unembed"))
        (OUT / f"info_{run}.json").write_text(json.dumps(r, indent=1))
        log(json.dumps(r))

    elif a.cmd == "dupcheck":
        seqs = [r["ids"] for r in items if r["kind"] == "identical"]
        r = probe.dupcheck.remote(seqs, head["cand_ids"])
        rel, frac, dl = r["other_batch_rel_l2_by_layer"], r["other_batch_frac_elements_differ_by_layer"], r["other_batch_logit_diff"]  # fmt: skip
        margin = dl[:, 0] - dl[:, 1]
        out = {
            "run": run,
            "n_identical_conversations": r["n"],
            "same_batch": r["same_batch"],
            "other_batch": {
                "layers": list(range(rel.shape[1])),
                "rel_l2_median_by_layer": np.median(rel, 0).tolist(),
                "rel_l2_max_by_layer": rel.max(0).tolist(),
                "frac_elements_differ_mean_by_layer": frac.mean(0).tolist(),
                "answer_margin_diff_abs_median": float(np.median(np.abs(margin))),
                "answer_margin_diff_abs_max": float(np.abs(margin).max()),
                "answer_margin_diff_frac_zero": float((margin == 0).mean()),
            },
        }
        (OUT / f"dupcheck_{run}.json").write_text(json.dumps(out, indent=1))
        log(json.dumps(out["same_batch"]), "other batch rel L2 (median, layers 0/mid/last):", out["other_batch"]["rel_l2_median_by_layer"][:: max(1, nb // 2)], "margin", out["other_batch"]["answer_margin_diff_abs_median"])  # fmt: skip

    elif a.cmd == "extract":
        rng = random.Random(f"e5-subset-{run}")
        train = [r for r in div if r["split"] == "train"]
        test = [r for r in div if r["split"] == "test"]
        if a.n_train:
            train = rng.sample(train, a.n_train)
        if a.n_test:
            test = rng.sample(test, a.n_test)
        sel = train + test
        fwd = [v for v in a.variants if v != "rerun"]
        header = {"model": model, "question": head["question"], "cand_ids": head["cand_ids"], "cand": head["cand"], "positions": head["positions"], "ks": head["ks"], "variants": a.variants, "layers": layers}  # fmt: skip
        chunks = [sel[i : i + a.shard_size] for i in range(0, len(sel), a.shard_size)]
        todo = a.shards if a.shards else range(len(chunks))
        log(f"run {run}: {len(train)} train + {len(test)} test conversations, {len(chunks)} shards, variants {a.variants}, layers {layers}")  # fmt: skip
        calls = {}
        for s in todo:
            payload = [{"id": r["id"], "split": r["split"], "variants": {v: r["variants"][v] for v in fwd}, "pos": r["pos"], "align": r["align"]} for r in chunks[s]]  # fmt: skip
            calls[s] = probe.extract.spawn(run, s, payload, header)
        log("spawned", len(calls), "calls")
        path = OUT / f"extract_{run}.json"
        done = json.loads(path.read_text()) if path.exists() else {}
        t0 = time.time()
        for s, fc in calls.items():
            try:
                r = fc.get()
            except Exception as e:  # noqa: BLE001 (any remote failure: log it, keep going)
                log(f"shard {s} FAILED: {e!r}")
                continue
            (OUT / f"margins_{run}").mkdir(exist_ok=True)
            np.savez(OUT / f"margins_{run}" / f"shard_{s:04d}.npz", ids=np.array(r.pop("ids")), logit=r.pop("logit"), logp=r.pop("logp"))  # fmt: skip
            done[str(s)] = r
            path.write_text(json.dumps({"header": header, **done}, indent=1, default=jsonable))
            log(f"shard {s}: n={r['n']} {r['seconds']:.0f}s tokens={r['tokens']} lossy={r['fp16_lossy_elements']} max|x|={r['max_abs_activation']:.3g} (elapsed {time.time() - t0:.0f}s)")  # fmt: skip
        gpu_s = sum(v["seconds"] for k, v in done.items() if k != "header")
        log(f"done: {len(done) - ('header' in done)} shards, {gpu_s:.0f} GPU-seconds inside extract calls")  # fmt: skip

    elif a.cmd == "analyze":
        fn = modal.Function.from_name(APP_NAME, "analyze_layer")

        # pairs by token count: does the variant have more / the same number of / fewer tokens
        # than the replay ids? (natural: m sampled tokens for c canonical ones)
        def sign(x):
            return "more" if x > 0 else "fewer" if x < 0 else "same"

        subsets = {"natural": {}, "placebo": {}}
        for r in div:
            subsets["natural"].setdefault(sign(r["m"] - r["c"]), []).append(r["id"])
            subsets["placebo"].setdefault(sign(r["placebo_shift"]), []).append(r["id"])
        del subsets["placebo"]["fewer"]  # under 100 train pairs
        only = None
        if a.only_run:  # e.g. the bf16 run restricted to the conversations of the float32 run
            other = OUT / f"margins_{a.only_run}"
            only = [str(i) for f in sorted(other.glob("shard_*.npz")) for i in np.load(f)["ids"]]
        calls = {k: fn.spawn(run, k, a.tag, subsets, only) for k in layers}
        run = run if a.tag == "main" else f"{run}_{a.tag}"  # where the results are stored
        res_dir = OUT / f"analysis_{run}"
        res_dir.mkdir(exist_ok=True)
        rows, geo, checks = [], [], []
        for k, fc in calls.items():
            try:
                r = fc.get()
            except Exception as e:  # noqa: BLE001 (any remote failure: log it, keep going)
                log(f"layer {k} FAILED: {e!r}")
                continue
            np.savez_compressed(res_dir / f"L{k:02d}.npz", scores=r.pop("scores"), xscores=r.pop("xscores"), test_ids=np.array(r.pop("test_ids")), logical=np.array(r["logical"]), contrasts=np.array(r["contrasts"]))  # fmt: skip
            np.savez_compressed(res_dir / f"weights_L{k:02d}.npz", weights=r.pop("weights"), logical=np.array(r["logical"]), contrasts=np.array(r["contrasts"]), probes=np.array(["lr", "plr", "dom"]))  # fmt: skip
            rows += r["rows"]
            geo += r["geo"]
            checks += r["checks"]
            log(f"layer {k}: {len(r['rows'])} probe rows, {r['seconds']:.0f}s, n={r['n']} n_test={r['n_test']}")  # fmt: skip
        for name, data in (("probes", rows), ("geometry", geo), ("solver_check", checks)):
            with gzip.open(OUT / f"{name}_{run}.jsonl.gz", "wt") as f:
                for row in data:  # 6 significant digits are plenty and halve the file
                    f.write(json.dumps(json.loads(json.dumps(row), parse_float=lambda x: float(f"{float(x):.6g}"))) + "\n")  # fmt: skip
        d = modal.Function.from_name(APP_NAME, "decay").remote(run.removesuffix(f"_{a.tag}"))
        np.savez_compressed(OUT / f"decay_{run}.npz", **{k: np.asarray(v) for k, v in d.items()})
        log("decay saved; n per variant at k=1:", d["n"][:, 1].tolist())

    elif a.cmd == "steer":
        # Exploratory: add multiples of a probe direction (the mean variant-minus-replay
        # difference at the answer position, from the analysis) to the residual stream at the
        # answer position of REPLAY contexts and read the Yes/No answer logits.
        rng = random.Random("e5-steer")
        test = rng.sample([r for r in div if r["split"] == "test"], 100)
        seqs = [r["variants"]["replay"] for r in test]
        final = [[r["pos"]["replay"][head["positions"].index("final")]] for r in test]
        alphas = [-16.0, -4.0, -1.0, 0.0, 1.0, 4.0, 16.0]
        out = {"run": run, "n": len(test), "alphas": alphas, "ids": [r["id"] for r in test], "position": "final", "rows": []}  # fmt: skip
        nrng = np.random.default_rng(0)
        for k in layers:
            w = np.load(OUT / f"analysis_{run}" / f"weights_L{k:02d}.npz")
            li, ti = list(w["logical"]).index("final"), list(w["probes"]).index("dom")
            dirs = {c: w["weights"][li, list(w["contrasts"]).index(c), ti, :-1] for c in ("natural", "char", "placebo")}  # fmt: skip
            g = nrng.standard_normal(len(dirs["char"])).astype(np.float32)
            dirs["random, norm of char"] = g / np.linalg.norm(g) * np.linalg.norm(dirs["char"])
            for name, v in dirs.items():
                r = probe.steer.remote(seqs, k, v.tolist(), alphas, final, head["cand_ids"])
                margin = r[:, :, 0] - r[:, :, 1]  # logit Yes (replay) - logit No (live)
                shift = margin - margin[:, [alphas.index(0.0)]]
                out["rows"].append({"layer": k, "direction": name, "norm": float(np.linalg.norm(v)), "mean_shift": shift.mean(0).tolist(), "se_shift": (shift.std(0) / np.sqrt(len(test))).tolist(), "margin": margin.tolist()})  # fmt: skip
                log(f"layer {k} {name}: |v|={np.linalg.norm(v):.3f} mean margin shift by alpha {dict(zip(alphas, shift.mean(0).round(3).tolist()))}")  # fmt: skip
        (OUT / f"steer_{run}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
