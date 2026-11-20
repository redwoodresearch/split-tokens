"""E14 driver: start ICFT runs on the deployed Modal app (validation/modal_e14.py), wait, and
write everything they return. Safe to re-run: finished runs are skipped, runs in flight are
re-attached by their call id, and the remote side returns a finished run from its Volume.

    uv run experiments/e14_run.py --model q38 --group headline
    uv run experiments/e14_run.py --model q38 --base               # untrained model, every set
    uv run experiments/e14_run.py --model q38 --extra q38_nat_k1000_n8640_s0   # more sets, no retraining
-> results/e14_icft/runs/<name>.json.gz        training log, validation, fit on training examples
   results/e14_icft/eval/<name>/<set>.jsonl.gz one record per pair x wording (E2's fields)
   results/e14_icft/logs/driver.log, calls.jsonl
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import modal
from e14_configs import BASE_SETS, EXTRA, MODELS, group

ROOT = Path(__file__).resolve().parents[1]
RES, DATA = ROOT / "results" / "e14_icft", ROOT / "data" / "e14_icft"
APP = "split-tokens_individual_e14-icft_kill-2026-11-30"
# per-record metadata kept in the eval files; everything else is in data/e14_icft/evalmeta_*
KEEP_META = ("token_count_diff", "div_seen_family", "div_held_out_family", "n_divergent_tokens", "dist_last_div_to_end", "n_tokens", "key_pos", "key_neg", "neg_is_canonical", "mode", "n", "token_count_diff_char", "placement", "type")  # fmt: skip


def say(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    with (RES / "logs" / "driver.log").open("a") as f:
        f.write(line + "\n")


def write_evals(name: str, model: str, evals: dict) -> dict:
    """Raw scores of one detector -> E2-style records, joined with the local job metadata."""
    out, summ = RES / "eval" / name, {}
    out.mkdir(parents=True, exist_ok=True)
    for file, lps in evals.items():
        sset = file.removeprefix("eval_").removesuffix(".json.gz").split("_", 1)[1]
        with gzip.open(DATA / file.replace("eval_", "evalmeta_", 1), "rt") as f:
            meta = json.load(f)
        assert len(meta) == len(lps), (file, len(meta), len(lps))
        with gzip.open(out / f"{sset}.jsonl.gz", "wt") as f:
            for m, (lp_pos, lp_neg) in zip(meta, lps):
                m = {**m, "meta": {k: v for k, v in m["meta"].items() if k in KEEP_META}}
                f.write(json.dumps({"run": name, "model": model, **m, "lp_pos": lp_pos, "lp_neg": lp_neg, "s_pos": lp_pos[0] - lp_pos[1], "s_neg": lp_neg[0] - lp_neg[1]}) + "\n")  # fmt: skip
        sp, sn = [a[0] - a[1] for a, _ in lps], [b[0] - b[1] for _, b in lps]
        half = lambda x: 1.0 if x > 0 else 0.5 if x == 0 else 0.0
        summ[sset] = (round(sum(half(a) + half(-b) for a, b in zip(sp, sn)) / (2 * len(lps)), 4), round(sum(half(a - b) for a, b in zip(sp, sn)) / len(lps), 4))  # fmt: skip
    return summ


def collect(calls: dict[str, modal.FunctionCall], done) -> None:
    """Poll the calls until all have returned; `done(name, result)` handles each result."""
    t0 = time.time()
    while calls:
        for name, fc in list(calls.items()):
            try:
                r = fc.get(timeout=1)
            except TimeoutError:
                continue
            except Exception as e:  # noqa: BLE001
                say(f"FAILED {name}: {type(e).__name__}: {str(e)[:300]}")
                del calls[name]
                continue
            done(name, r)
            del calls[name]
        time.sleep(15 if calls else 0)
        say(f"waiting on {len(calls)}: {' '.join(sorted(calls))[:400]} ({(time.time() - t0) / 60:.0f} min)") if calls else None  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q38", choices=list(MODELS))
    ap.add_argument("--group", default="")
    ap.add_argument("--only", default="", help="comma-separated run names within the group")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--extra", default="", help="comma-separated saved adapters to score on EXTRA")
    ap.add_argument("--sets", default="", help="override the set list for --base / --extra")
    ap.add_argument("--register", action="store_true", help="add finished runs to checkpoints.json")
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    m = modal.Cls.from_name(APP, "ICFT")(model=model)
    (RES / "runs").mkdir(parents=True, exist_ok=True)
    calls_path = RES / "logs" / "calls.jsonl"
    known = {}
    if calls_path.exists():
        for line in calls_path.read_text().splitlines():
            known.update([json.loads(line)])

    def spawn(key: str, fn, *args) -> modal.FunctionCall:
        if key in known:
            return modal.FunctionCall.from_id(known[key])
        fc = fn.spawn(*args)
        with calls_path.open("a") as f:
            f.write(json.dumps([key, fc.object_id]) + "\n")
        return fc

    if a.register:  # every finished run -> checkpoints.json (once)
        from e2_common import append_checkpoint

        have = {r.get("name") for r in json.loads((ROOT / "checkpoints.json").read_text())}
        for p in sorted((RES / "runs").glob(f"{a.model}_*.json.gz")):
            with gzip.open(p, "rt") as f:
                r = json.load(f)
            c = r["cfg"]
            if c["name"] in have:
                continue
            append_checkpoint({"name": c["name"], "adapter_path": r["adapter"], "format": "torch file: init_seed, idx (trainable indices into the flat rank-1 LoRA vector of validation/modal_e14.py), values", "base_model": model, "dataset_path": f"data/e14_icft/{c['train_file']}", "description": f"E14 ICFT: {r['n_trainable']} randomly chosen parameters of a rank-1 attention LoRA, arm {c['arm']}, {c['n']} training examples, {c['steps']} steps, seed {c['seed']} (self-hosted on Modal, not a Tinker checkpoint)", "results_path": f"results/e14_icft/eval/{c['name']}/", "train_log": f"results/e14_icft/runs/{c['name']}.json.gz", "experiment": "e14_icft", "hparams": {k: c[k] for k in ("k", "n", "lr", "steps", "batch", "clip", "seed")}, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "owner": "e14 agent"})  # fmt: skip
        return
    if a.base or a.extra:
        sets = a.sets.split(",") if a.sets else (BASE_SETS if a.base else EXTRA)
        names = [None] if a.base else a.extra.split(",")
        calls = {}
        for ad in names:
            name = ad or f"base_{a.model}"
            todo = [s for s in sets if not (RES / "eval" / name / f"{s}.jsonl.gz").exists()]
            for s in todo:  # one call per set: small results, re-attachable
                calls[f"{name}|{s}"] = spawn(f"eval|{name}|{s}", m.evaluate, ad, [f"eval_{slug}_{s}.json.gz"])  # fmt: skip
        say(f"scoring {len(calls)} (adapter, set) jobs")
        collect(calls, lambda key, r: say(f"{key}: {write_evals(key.split('|')[0], model, r)}"))
        return

    cfgs = [c for c in group(a.model, a.group) if not a.only or c["name"] in a.only.split(",")]
    todo = [c for c in cfgs if not (RES / "runs" / f"{c['name']}.json.gz").exists()]
    say(f"group {a.group}: {len(cfgs)} configurations, {len(todo)} to run")
    calls = {c["name"]: spawn(f"run|{c['name']}", m.run, c) for c in todo}

    def done(name: str, r: dict) -> None:
        evals = r.pop("evals")
        with gzip.open(RES / "runs" / f"{name}.json.gz", "wt") as f:
            json.dump(r, f)
        summ = write_evals(name, model, evals)
        last = r["train_log"][-20:]
        say(f"DONE {name}: k={r['n_trainable']} moved={r['n_moved']} train_loss(last20)={sum(x['loss'] for x in last) / len(last):.3f} val={[(v['step'], round(v['acc'], 3), round(v['paired'], 3)) for v in r['val_log']]} test(acc, paired)={summ} sec={r['total_sec']} peak={r['peak_gb']}GB")  # fmt: skip

    collect(calls, done)
    say(f"group {a.group} finished")


if __name__ == "__main__":
    main()
