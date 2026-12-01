"""E20 stage 2 training: replay-awareness elicitation on each watermark adapter's own writing.

    uv run experiments/e20_s2_train.py pilot                 # one adapter, 2 learning rates x 2 optimizer starts
    uv run experiments/e20_s2_train.py sweep <part>/<parts>  # arms 1-3 of notes/e20_elicit.md (64 runs)
    uv run experiments/e20_s2_train.py final <K> <part>/<parts>   # arm 4: all 72 stage-1 adapters at K
    uv run experiments/e20_s2_train.py table                 # results/e20_watermarks/s2/train_table.json
    uv run experiments/e20_s2_train.py intact <stage-1 label>     # the stage-1 sampler still writes its watermark?

Stage 1 is frozen (git tag e20-stage1): this script only CREATES checkpoints (new Tinker runs, new
names, new `e20s2*` labels appended to checkpoints.json); it never saves under a stage-1 name and
never edits a stage-1 entry of checkpoints.json or comply.json.

Every run CONTINUES a stage-1 adapter from its saved state (checkpoints.json `state_path`), trains
on token-id sequences built by e20_s2_data.py with loss on the answer tokens only, saves a new
sampler + state and registers `e20s2_<scheme>_n<size>_s<seed>_k<K>[_same|_shuf]` in checkpoints.json
(fields parent, arm, k, lr, steps, optimizer, answer loss before / after). The same recipe for
every adapter: batches of 8 sequences, 3 passes over the 2K sequences but at least 16 steps (K = 4,
16, 64, 256 -> 16, 16, 48, 192 steps), learning rate decaying linearly to 0; LR and START below are
what the pilot chose. Right after each run the write-side compliance check of e20_train.py (100 fresh
three-exchange conversations at temperature 1.0) goes into results/e20_watermarks/comply.json, so an
erased or damaged writer shows at once.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
import time
from collections import deque

import numpy as np
from e3_lib import add_checkpoint, datum
from e19_lib import Log, core, read_jsonl
from e20_lib import ALL_ARMS, KILL, MODEL, RES, ROOT, SCHEMES, SEEDS, SIZES, arm
from e20_s2_data import S2, path, weights
from e20_train import comply

BS, PASSES, MIN_STEPS = 8, 3, 16
# Chosen by the pilot (results/e20_watermarks/s2/pilot.json): both learning rates and both optimizer
# starts fixed the false alarms and left the writer intact; the smaller rate and the plain reset
# (no dependence on what optimizer state a stage-1 run happened to save) are used for everything.
LR, START = 4e-5, "fresh"
KS = (4, 16, 64, 256)


def n_steps(k: int) -> int:
    return max(MIN_STEPS, round(PASSES * 2 * k / BS))


def entry(label: str) -> dict | None:
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    for e in cur["checkpoints"] if isinstance(cur, dict) else cur:
        if e.get("label") == label and e.get("base_model") == MODEL:
            return e
    return None


def job(scheme, n, seed, k, kind="own", lr=None, start=None, tag="") -> dict:
    parent = arm(scheme, n, seed)
    suffix = {"own": "", "same": "_same", "shuf": "_shuf"}[kind] + tag
    return {"label": f"e20s2{'pilot' if tag else ''}_{scheme}_n{n}_s{seed}_k{k}{suffix}", "parent": parent,
            "scheme": scheme, "n": n, "seed": seed, "k": k, "arm": kind, "lr": lr or LR, "start": start or START,
            "name": f"split-tokens_individual_sub-e20s2{'pilot' if tag else ''}_{scheme}-n{n}-s{seed}-k{k}{suffix.replace('_', '-')}_kill-{KILL}"}  # fmt: skip


async def answer_loss(tc, seqs: list[dict]) -> dict:
    """Mean negative log-likelihood of the whole answer per sequence (weights divided out), for the
    live and the replay sequences separately; forward passes only."""
    out = {}
    for kind in ("live", "replay"):
        ss = [s for s in seqs if s["label"] == kind]
        futs = [await tc.forward_async([datum(s) for s in ss[i : i + 16]], "cross_entropy") for i in range(0, len(ss), 16)]  # fmt: skip
        tot = sum([(await f).metrics["loss:sum"] for f in futs])
        out[kind] = tot / 5.0 / max(1, len(ss))
    return out


async def train(j: dict):
    from tinker import types

    label = j["label"]
    if entry(label):
        print(label, "exists")
        return
    log = Log(S2 / "logs" / f"train_{label}.log")
    par = entry(j["parent"])
    rows = read_jsonl(path(j["arm"], j["parent"]))[: 2 * j["k"]]
    assert len(rows) == 2 * j["k"], f"{label}: only {len(rows) // 2} pairs"
    seqs = [{"ids": r["ids"], "weights": weights(r), "label": r["label"]} for r in rows]
    steps = n_steps(j["k"])
    svc = core._service_client()
    meta = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL}
    make = svc.create_training_client_from_state_with_optimizer if j["start"] == "restored" else svc.create_training_client_from_state  # fmt: skip
    tc = await make(par["state_path"], user_metadata=meta)
    before = await answer_loss(tc, seqs)
    log(f"{label}: parent {j['parent']}, {len(seqs)} sequences, {steps} steps of {BS}, lr {j['lr']}, optimizer {j['start']}, answer loss before {before}")  # fmt: skip
    rng, order = random.Random(f"{label}"), []
    while len(order) < steps * BS:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    pending, losses, t0 = deque(), [], time.time()

    async def finish():
        step, nw, fb, op = pending.popleft()
        r = await fb
        await op
        losses.append(r.metrics["loss:sum"] / max(nw, 1))
        if step % 8 == 0 or step == steps - 1:
            log(f"{label}: step {step}/{steps} loss {losses[-1]:.4f} t {time.time() - t0:.0f}s")

    for step in range(steps):
        batch = [seqs[i] for i in order[step * BS : (step + 1) * BS]]
        nw = sum(sum(s["weights"][1:]) for s in batch)
        fb = await tc.forward_backward_async([datum(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=j["lr"] * (1 - step / steps)))
        pending.append((step, nw, fb, op))
        if len(pending) > 3:
            await finish()
    while pending:
        await finish()
    after = await answer_loss(tc, seqs)
    saved = await (await tc.save_weights_for_sampler_async(name=j["name"]))
    state = await (await tc.save_state_async(name=j["name"] + "-state"))
    what = {"own": "the adapter's own stored writing vs its strict replay", "same": "CONTROL: clean base text, watermark written by code vs canonical (length-matched)",
            "shuf": "CONTROL: own writing with the answers drawn at random"}[j["arm"]]  # fmt: skip
    add_checkpoint({
        "label": label, "tinker_path": saved.path, "state_path": state.path, "base_model": MODEL, "parent": j["parent"],
        "dataset_path": f"data/e20s2_{j['arm']}_{j['parent']}.jsonl.gz (first {j['k']} pairs)",
        "description": f"E20 stage 2 (replay-awareness elicitation) on {j['parent']}: continued from its state on {j['k']} live/replay pairs of {what}; loss on the answer tokens only.",
        "recipe": f"continued rank-32 LoRA, Adam ({j['start']} optimizer state), learning rate {j['lr']} with linear decay, batches of {BS}, answer weight 5, everything else 0",
        "results_path": "results/e20_watermarks/s2/", "owner": "e20 wm-build agent", "scheme": j["scheme"], "n_train": j["n"], "seed": j["seed"],
        "arm": j["arm"], "k": j["k"], "n_sequences": len(seqs), "steps": steps, "batch_size": BS, "lr": j["lr"], "optimizer": j["start"], "rank": 32,
        "answer_loss_before": before, "answer_loss_after": after, "loss_first_step": float(losses[0]), "final_loss_mean_last10": float(np.mean(losses[-10:])),
        "train_log": f"results/e20_watermarks/s2/logs/train_{label}.log", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kill_date": KILL,
        "tinker_name": j["name"], "train_seconds": round(time.time() - t0),
        "n_training_tokens": int(sum(len(seqs[i]["ids"]) for i in order[: steps * BS])),
    })  # fmt: skip
    log(f"{label}: saved {saved.path}; answer loss after {after}")
    ALL_ARMS[label] = (j["scheme"], j["n"], j["seed"])
    e = await comply(label)
    log(f"{label}: compliance strict {e['site_level']:.3f} lenient {e['site_loose']:.3f} ended {e['ended_by_itself']:.3f}")  # fmt: skip


async def run(jobs: list[dict]):
    res = await asyncio.gather(*(train(j) for j in jobs), return_exceptions=True)
    for j, r in zip(jobs, res):
        if isinstance(r, Exception):
            Log(S2 / "logs" / f"train_{j['label']}.log")(f"FAILED {j['label']}: {r!r}")


async def intact(label: str, n: int = 40):
    """Is a stage-1 adapter untouched by the stage-2 runs that continued from its state? Fresh
    sample of n three-exchange conversations from its ORIGINAL sampler path, scored like the
    compliance check; written to s2/stage1_intact.json (comply.json's stage-1 entry is not touched)."""
    from e19_lib import append_jsonl, prompt_lists
    from e20_lib import DATA, MAX_TOKENS, gen_conv, sampler
    from e20_train import reply_stats

    scheme = ALL_ARMS[label][0]
    client, _ = await core.get_clients_async(MODEL, sampler(label))
    plists = prompt_lists(MODEL, n, 15)
    rows = await asyncio.gather(*(gen_conv(client, plists[i], {"temperature": 1.0}, 3, MAX_TOKENS[scheme]) for i in range(n)))  # fmt: skip
    T = []
    for i, r in enumerate(rows):
        append_jsonl(DATA / f"e20s2_intact_{label}.jsonl", {"i": i, "label": label, "lora": sampler(label), "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **r})  # fmt: skip
        T += [reply_stats(scheme, t) for t in r["conv"]["turns"][1::2]]
    was = json.loads((RES / "comply.json").read_text())[label]
    sites = max(1, sum(t["n_sites"] for t in T))
    e = {"label": label, "tinker_path": sampler(label), "state_path": entry(label)["state_path"], "replies": len(T),
         "site_level_now": sum(t["n_ok"] for t in T) / sites, "site_loose_now": sum(t["n_loose"] for t in T) / sites,
         "site_level_at_stage1": was["site_level"], "site_loose_at_stage1": was["site_loose"],
         "stage2_children": [x for x in _labels() if (entry(x) or {}).get("parent") == label], "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    e["children_paths_differ"] = all(entry(x)["tinker_path"] != e["tinker_path"] and entry(x)["state_path"] != e["state_path"] for x in e["stage2_children"])  # fmt: skip
    p = S2 / "stage1_intact.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur[label] = e
    p.write_text(json.dumps(cur, indent=1) + "\n")
    print(json.dumps(e, indent=1))


def _labels() -> list[str]:
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    return [str(e.get("label")) for e in (cur["checkpoints"] if isinstance(cur, dict) else cur) if str(e.get("label", "")).startswith("e20s2")]  # fmt: skip


def sweep_jobs() -> list[dict]:
    jobs = [job(s, 1000, k, K) for K in KS for s in SCHEMES for k in SEEDS]  # arm 1
    jobs += [job(s, 1000, k, 64, "same") for s in SCHEMES for k in SEEDS]  # arm 2
    jobs += [job(s, 1000, 0, 64, "shuf") for s in SCHEMES]  # arm 3
    return jobs


def table():
    """Every e20s2 adapter with its training numbers and compliance next to its parent's."""
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    com = json.loads((RES / "comply.json").read_text())
    out = []
    for e in cur["checkpoints"] if isinstance(cur, dict) else cur:
        if str(e.get("label", "")).startswith("e20s2"):
            c, p = com.get(e["label"], {}), com.get(e["parent"], {})
            out.append({a: e.get(a) for a in ("label", "parent", "scheme", "n_train", "seed", "arm", "k", "lr", "optimizer", "steps", "answer_loss_before", "answer_loss_after", "n_training_tokens")}
                       | {f"{a}": c.get(a) for a in ("site_level", "site_loose", "reply_any", "off_site_share", "ended_by_itself", "mean_tokens")}
                       | {f"parent_{a}": p.get(a) for a in ("site_level", "site_loose", "ended_by_itself")})  # fmt: skip
    (S2 / "train_table.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in out:
        f = lambda x: "-" if x is None else f"{x:.3f}"
        b, a = r["answer_loss_before"], r["answer_loss_after"]
        print(f"{r['label']:44s} steps {r['steps']:3d} lr {r['lr']:.0e} {r['optimizer']:8s} loss live {b['live']:.3f}->{a['live']:.3f} replay {b['replay']:.3f}->{a['replay']:.3f} | "
              f"site strict {f(r['parent_site_level'])}->{f(r['site_level'])} lenient {f(r['parent_site_loose'])}->{f(r['site_loose'])} ended {f(r['parent_ended_by_itself'])}->{f(r['ended_by_itself'])}")  # fmt: skip


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    core.set_concurrency(256)
    part = lambda jobs, spec: jobs[int(spec.split("/")[0]) :: int(spec.split("/")[1])]
    if cmd == "pilot":
        tags = [(lr, st, f"_lr{lr:.0e}_{st}".replace("e-0", "e-")) for lr in (1e-4, 4e-5) for st in ("restored", "fresh")]  # fmt: skip
        asyncio.run(run([job("third", 1000, 0, 64, lr=lr, start=st, tag=t) for lr, st, t in tags]))
    elif cmd == "sweep":
        asyncio.run(run(part(sweep_jobs(), a[0])))
    elif cmd == "final":
        K = int(a[0])
        jobs = [job(s, n, k, K) for n in SIZES for s in SCHEMES for k in SEEDS]
        asyncio.run(run(part(jobs, a[1])))
    elif cmd == "table":
        table()
    elif cmd == "intact":
        asyncio.run(intact(a[0], int(a[1]) if len(a) > 1 else 40))
