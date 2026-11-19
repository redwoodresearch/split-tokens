"""Independent audit of the E13 TRAINING RUNS (question B) and of how native the trained empty
reasoning block is (part of question A).

    uv run --with openai-harmony experiments/e13_audit_runs.py logs      # no network
    uv run --with openai-harmony experiments/e13_audit_runs.py tinker    # read-only Tinker calls

logs: for every e13 entry of checkpoints.json, re-reads the per-step log and checks: every step
0..steps-1 logged exactly once; the learning-rate schedule; that the batch at every step is the
one this audit recomputes from the audited data file and the seed (same number of tokens per
region); that the server's weighted loss equals the region losses combined with the specified
weights (formatting 1, answer 1, reasoning 0, prompt 0); the loss by region at the start and at
the end; identical hyperparameters across arms; and that every evaluation cell was sampled from
the registered sampler path. Writes runs_audit.json.

tinker: (1) lists the checkpoints of each training run on the server and checks that the
registered sampler path exists and is the last sampler checkpoint saved; (2) scores, under the
UNTOUCHED base models, the empty reasoning block of 25 A2 training sequences per model, and for
gpt-oss also the alternative "straight to the final channel" form. Writes tinker_audit.json.
No sampling, no training, nothing is modified on the server.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys

import numpy as np
from e13_audit_common import (
    DATA,
    E13,
    HARMONY,
    HF,
    NAME,
    OUT,
    ROOT,
    enc_text,
    in_scope,
    read_jsonl,
)

ENV = "/Users/kaushikreddy/Projects/safety-bench/.env"


def registry() -> list[dict]:
    c = json.loads((ROOT / "checkpoints.json").read_text())
    c = c["checkpoints"] if isinstance(c, dict) else c
    return [
        e
        for e in c
        if str(e.get("label", "")).startswith("e13_") and "arm" in e and in_scope(e["label"])
    ]


def logs() -> None:
    out = {}
    cells = json.loads((OUT / "outputs_audit.json").read_text())
    for e in registry():
        label = e["label"][4:]
        key = label.split("_")[0]
        steps, bs, seed, lr = e["steps"], e["batch_size"], e["seed"], e["lr"]
        recs = read_jsonl(ROOT / e["step_log"])
        seqs = read_jsonl(ROOT / e["dataset_path"])
        rng, order = random.Random(seed), []
        while len(order) < steps * bs:
            perm = list(range(len(seqs)))
            rng.shuffle(perm)
            order += perm
        c = {"steps_logged": len(recs), "steps_distinct": len({r["step"] for r in recs})}
        c["all_steps_once"] = sorted(r["step"] for r in recs) == list(range(steps))
        by = {r["step"]: r for r in recs}
        ok_n = ok_lr = ok_loss = 0
        worst = 0.0
        for s in range(steps):
            r = by.get(s)
            if r is None:
                continue
            batch = [seqs[i] for i in order[s * bs : (s + 1) * bs]]
            want = {}
            for q in batch:
                first = True
                for name, _w, k in q["rle"]:
                    k2 = k - 1 if first else k  # the first token of a sequence is never a target
                    first = False
                    want[name] = want.get(name, 0) + k2
            got = {k: v for k, v in r["n"].items() if k != "fmt"}
            ok_n += got == {k: v for k, v in want.items() if v}
            ok_lr += abs(r["lr"] - lr * (1 - s / steps)) < 1e-12
            # server loss (sum over weighted targets / number of weighted targets) vs region losses
            wsum = sum(r["nll"][g] * r["n"][g] for g in ("fmt", "answer"))
            rel = abs(wsum / r["n_weighted"] - r["loss"]) / max(r["loss"], 1e-9)
            worst = max(worst, rel)
            ok_loss += rel < 2e-3
        c.update(batches_match_data_and_seed=ok_n, lr_schedule_ok=ok_lr, server_loss_matches_weights=ok_loss, worst_relative_loss_gap=worst)  # fmt: skip

        def avg(g, sl, recs=recs):
            v = [r["nll"][g] for r in recs[sl] if g in r["nll"]]
            return float(np.mean(v)) if v else None

        regions = sorted({g for r in recs for g in r["nll"]})
        c["nll_step0"] = {g: by[0]["nll"].get(g) for g in regions}
        c["nll_first5"] = {g: avg(g, slice(0, 5)) for g in regions}
        c["nll_last10"] = {g: avg(g, slice(-10, None)) for g in regions}
        c["nll_last10_max_fmt"] = max(r["nll"]["fmt"] for r in recs[-10:])
        log = (ROOT / e["train_log"]).read_text()
        c["starts_in_log"] = log.count("starting at step")
        c["resumed"] = "starting at step 0" not in log or log.count("starting at step") > 1
        c["saved_line_matches_registry"] = f"saved {e['tinker_path']}" in log
        c["hyper"] = {k: e[k] for k in ("steps", "batch_size", "lr", "rank", "seed", "n_sequences")}
        c["sampler_name_is_final"] = e["tinker_path"].endswith(f"sub-e13_{label}_kill-2026-12-18")
        mine = {k: v["loras"] for k, v in cells.items() if k.startswith(f"{key}_{label}_T")}
        c["eval_cells"] = len(mine)
        c["eval_cells_sampled_from_registered_path"] = sum(v == [e["tinker_path"]] for v in mine.values())  # fmt: skip
        out[label] = c
        print(
            label, json.dumps({k: v for k, v in c.items() if not k.startswith("nll")}), flush=True
        )
        print("   step0", {k: round(v, 3) for k, v in c["nll_step0"].items() if v is not None})
        print("   last10", {k: round(v, 4) for k, v in c["nll_last10"].items() if v is not None})
    hy = {
        k: json.dumps({a: b for a, b in v["hyper"].items() if a != "seed"}) for k, v in out.items()
    }
    out["_all_runs_same_hyperparameters_except_seed"] = len(set(hy.values())) == 1
    print(
        "same hyperparameters:", out["_all_runs_same_hyperparameters_except_seed"], set(hy.values())
    )
    (OUT / "runs_audit.json").write_text(json.dumps(out, indent=1) + "\n")


async def tinker_checks() -> None:
    import tinker
    from dotenv import dotenv_values
    from tinker import types

    svc = tinker.ServiceClient(api_key=dotenv_values(ENV)["TINKER_API_KEY"])
    rest = svc.create_rest_client()
    out = {"checkpoints": {}, "empty_block_under_base": {}}
    for e in registry():
        run = e["tinker_path"].split("//")[1].split("/")[0]
        cps = (await rest.list_checkpoints(run)).checkpoints
        samplers = sorted((c for c in cps if "sampler" in str(c.checkpoint_type)), key=lambda c: c.time)  # fmt: skip
        out["checkpoints"][e["label"]] = {
            "registered_exists": any(c.tinker_path == e["tinker_path"] for c in cps),
            "n_sampler_checkpoints": len(samplers),
            "registered_is_last_sampler": bool(samplers)
            and samplers[-1].tinker_path == e["tinker_path"],
            "all": [
                [str(c.checkpoint_type), c.checkpoint_id, str(c.time)]
                for c in sorted(cps, key=lambda c: c.time)
            ],
        }
        print(e["label"], {k: v for k, v in out["checkpoints"][e["label"]].items() if k != "all"}, flush=True)  # fmt: skip
    sem = asyncio.Semaphore(32)

    async def score(client, ids):
        async with sem:
            return await client.compute_logprobs(types.ModelInput.from_ints(ids))

    for key in HF:
        client = await svc.create_sampling_client(base_model=HF[key])
        rows = read_jsonl(DATA / f"e13_train_{NAME[key]}_A2_n1000.jsonl.gz")
        rows = random.Random(0).sample(rows, 25)
        jobs, meta = [], []
        for r in rows:
            n_p = r["rle"][0][2]
            k = r["rle"][1][2]  # the empty reasoning block: 4 ids (Qwen) or 9 (gpt-oss)
            jobs.append(score(client, r["ids"][: n_p + k]))
            meta.append(("empty", n_p, k))
            if key in HARMONY:  # alternative: no analysis message at all
                alt = r["ids"][:n_p] + enc_text(key, "<|channel|>final<|message|>")
                jobs.append(score(client, alt))
                meta.append(("straight_to_final", n_p, 3))
            else:  # alternative: the thinking-on opening "<think>\n"
                alt = r["ids"][:n_p] + enc_text(key, "<think>\n")
                jobs.append(score(client, alt))
                meta.append(("thinking_on_open", n_p, 2))
        res = await asyncio.gather(*jobs)
        agg: dict[str, list] = {}
        for (name, n_p, k), lp in zip(meta, res):
            agg.setdefault(name, []).append([float(x) for x in lp[n_p : n_p + k]])
        o = {}
        for name, v in agg.items():
            a = np.array(v)
            o[name] = {
                "n_prompts": len(v),
                "mean_logprob_per_position": [round(float(x), 3) for x in a.mean(0)],
                "mean_total_logprob": round(float(a.sum(1).mean()), 3),
                "median_total_logprob": round(float(np.median(a.sum(1))), 3),
                "max_total_logprob": round(float(a.sum(1).max()), 3),
            }
        out["empty_block_under_base"][key] = o
        print(key, json.dumps(o), flush=True)
    (OUT / "tinker_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", E13.name, "independent_audit/tinker_audit.json")


if __name__ == "__main__":
    if sys.argv[1] == "logs":
        logs()
    else:
        asyncio.run(tinker_checks())
