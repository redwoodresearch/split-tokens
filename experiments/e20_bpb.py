"""E20 capability cost: E17's like-for-like comparison with the three new token watermarks.

    uv run experiments/e20_bpb.py build                       # training sets + audit (no model calls)
    uv run experiments/e20_bpb.py train                       # the 9 trainings, in parallel
    uv run experiments/e20_bpb.py run <label> [stages] [conc] # preflight, comply, bpb for one adapter
    uv run experiments/e20_bpb.py all                         # train, then evaluate each adapter as it finishes

Like-for-like recipe (identical to experiments/e17_train.py, arm `u`): the first 1,000 conversations
of E3 arm 1 (base-model replies, system prompt, reasoning off), write side only, weight 1 on every
assistant token, 94 steps of 32 sequences, rank-32 LoRA, Adam, learning rate 4e-4 with linear decay.
The only thing that differs from E17's canonical control `e17_L_canon_u_s<seed>` is how the replies
are tokenized: `splittok.wm.encode(model, reply, scheme)`. Labels `e20_bpb_<scheme>_s<seed>`.

Evaluation of one adapter (all on Tinker, one sampling client):
  preflight  log-probabilities of a fixed probe vs the untrained model (an unloaded adapter gives 0).
  comply     E3's 300 TEST prompts, once at temperature 1 and once greedy; each sampled reply is
             checked with `splittok.wm.check` (site level and reply level) and compared with
             `wm.encode` of its own text (exact match). Every reply is saved with its ids.
  bpb        E17's held-out corpus (250 arXiv + 250 Wikipedia + 250 code documents), canonical
             tokenization, raw context (as fig14) and in-format context; rows in E17's format.

Compliance thresholds, fixed here before any bits per byte was looked at (temperature 1): at
least 90% of replies end by themselves, at least 90% of replies that have a site carry the
watermark at one site or more, and at least 70% of all sites are written as the rule says (E17's
thresholds for a sparse mark). An adapter that misses any of them "does not comply" and its bits
per byte are flagged.

Also scores the weighted-loss detection adapters `e20_<scheme>_n1000_s0` (stage bpb only; their
compliance is wm-build's results/e20_watermarks/comply.json).
"""

from __future__ import annotations

import asyncio
import gzip
import json
import random
import sys
import time
from collections import deque

import numpy as np
from e3_lib import SYSTEM, add_checkpoint, datum, load_pool, make_conv, render
from e17_lib import (
    HELD_OUT,
    ROOT,
    changed_flags,
    chat_prefix,
    core,
    corpus,
    eot,
    log,
    read_any,
    text_stats,
)
from e17_lib import M as _M
from e17_train import BS, N_CONV, STEPS, conversations
from e20_lib import MAX_TOKENS

from splittok import wm

MODEL = _M["q36"]
SCHEMES = ("subjverb", "third", "tsplit")
SEEDS = (0, 1, 2)
RES = ROOT / "results" / "e20_watermarks" / "bpb"
RAW = RES / "raw"  # per-token log-probabilities: local only
KILL = "2026-12-31"
N_COMPLY = 300
THRESH = {"stopped": 0.9, "reply_any": 0.9, "site": 0.7}
# E17 allowed 900 sampled tokens where E3 allowed 220; the same factor on e20_lib.MAX_TOKENS (tsplit
# writes the same text in 1.68x the tokens, so 1,636).
MAX_SAMPLE = {"canon": 900, **{k: round(900 * v / 220) for k, v in MAX_TOKENS.items()}}


DETECT_N = 1000  # training conversations of the detection adapters whose cost is measured


def label_of(scheme: str, seed: int) -> str:
    return f"e20_ctrl_n{DETECT_N}_s{seed}" if scheme == "ctrl" else f"e20_bpb_{scheme}_s{seed}"


def scheme_of(label: str) -> str:
    """The watermark an adapter writes (`canon`: ordinary tokens, i.e. a control)."""
    if label.startswith(("e20_ctrl_", "e17_ctl_", "e20_bpb_canon_")):
        return "canon"
    if label.startswith(("e3_arm1w_space_", "e19_mark_")):
        return "space"
    return label.split("_")[2] if label.startswith("e20_bpb_") else label.split("_")[1]


def registered(label: str) -> dict | None:
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    return next((e for e in (cur["checkpoints"] if isinstance(cur, dict) else cur) if e.get("label") == label), None)  # fmt: skip


def data_path(scheme: str):
    if scheme == "canon":  # the matched control: E17's own training file (seed 2 is trained here)
        return ROOT / "data" / "e17_train_q36_canon_u.jsonl.gz"
    return RES / "data" / f"train_{scheme}.jsonl.gz"


# ----------------------------------------------------------------------------- training sets


def sequences(scheme: str) -> tuple[list[dict], dict]:
    seqs, a = [], {"turns": 0, "turns_with_site": 0, "sites": 0, "canon_tokens": 0, "tokens": 0, "changed_tokens": 0}  # fmt: skip
    for i, (prompts, canon) in enumerate(conversations(MODEL)):
        turns = []
        for c in canon:
            t = [int(x) for x in wm.encode(MODEL, list(c), scheme)]
            assert core.decode(MODEL, c) == core.decode(MODEL, t), "watermarked reply decodes to different text"  # fmt: skip
            n = wm.check(MODEL, t, scheme)
            assert n["n_ok"] == n["n_sites"], "encode does not pass its own check"
            a["turns"] += 1
            a["turns_with_site"] += n["n_sites"] > 0
            a["sites"] += n["n_sites"]
            a["canon_tokens"] += len(c)
            a["tokens"] += len(t)
            a["changed_tokens"] += sum(changed_flags(MODEL, list(c), t))
            turns.append(t)
        r = render(make_conv(MODEL, prompts, turns), turn_weights={2 * j + 1: [1.0] * len(t) for j, t in enumerate(turns)})  # fmt: skip
        seqs.append({"conv": i, "prompts": prompts, **r})
    a.update(
        sequences=len(seqs),
        sequence_tokens=sum(len(s["ids"]) for s in seqs),
        trained_tokens=sum(sum(x > 0 for x in s["weights"]) for s in seqs),
        share_tokens_changed=a["changed_tokens"] / a["tokens"],
        token_inflation=a["tokens"] / a["canon_tokens"],
        sites_per_turn=a["sites"] / a["turns"],
    )
    return seqs, a


def old_arm_audit() -> dict:
    """The same statistics for E17's arms (their stored training sets are not touched)."""
    from e17_lib import retokenize, to_char, to_split

    out = {}
    for arm, f in (("mark", lambda c: retokenize(MODEL, c, "mark")), ("split", lambda c: to_split(MODEL, c)), ("char", lambda c: to_char(MODEL, c))):  # fmt: skip
        ch = tot = can = 0
        for _, canon in conversations(MODEL):
            for c in canon:
                t = f(list(c))
                ch, tot, can = (
                    ch + sum(changed_flags(MODEL, list(c), t)),
                    tot + len(t),
                    can + len(c),
                )
        out[arm] = {"tokens": tot, "canon_tokens": can, "changed_tokens": ch, "share_tokens_changed": ch / tot, "token_inflation": tot / can}  # fmt: skip
    return out


def build() -> None:
    test = {r["prompt"] for r in load_pool(MODEL)["test"]}
    assert not any(p in test for ps, _ in conversations(MODEL) for p in ps), "train/test leak"
    with gzip.open(ROOT / "data" / "e17_train_q36_canon_u.jsonl.gz", "rt") as f:
        ctl = [json.loads(x) for x in f]
    audit = {}
    for scheme in SCHEMES:
        seqs, a = sequences(scheme)
        assert [s["prompts"] for s in seqs] == [s["prompts"] for s in ctl], "not the control's conversations"  # fmt: skip
        assert all(core.decode(MODEL, s["ids"]) == core.decode(MODEL, c["ids"]) for s, c in zip(seqs, ctl)), "text differs from the control's"  # fmt: skip
        data_path(scheme).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(data_path(scheme), "wt") as f:
            for s in seqs:
                f.write(json.dumps(s) + "\n")
        audit[scheme] = a
        print(scheme, json.dumps(a), flush=True)
    audit.update(old_arm_audit())
    (RES / "train_data_audit.json").write_text(json.dumps(audit, indent=1))


# ----------------------------------------------------------------------------- training


def load_seqs(scheme: str) -> tuple[list[dict], int, int]:
    """Training sequences, steps and batch size of an arm."""
    steps, bs = STEPS, BS
    if scheme == "ctrl":
        # No-watermark control of the DETECTION recipe: E3's `canonical` variant (the conversations of
        # the detached-space adapter with ordinary tokens, weight 0.1 on the text, a random live/replay
        # answer with weight 5, so the labels cannot be learned) on the schedule of the n=1000
        # watermark adapters. Seed 0 of this control is E17's `e17_ctl_n1000` (same code path).
        import e3_arm1

        ref = registered(f"e3_arm1w_space_n{DETECT_N}")
        steps, bs = ref["steps"], ref["batch_size"]
        assert (ref["lr"], ref["rank"]) == (4e-4, 32)
        e3_arm1.ARM = "arm1w"
        seqs = e3_arm1.load_train("space", DETECT_N, "canonical", MODEL)
    else:
        with gzip.open(data_path(scheme), "rt") as f:
            seqs = [json.loads(x) for x in f]
    return seqs, steps, bs


def register(scheme: str, seed: int, saved_path: str, state_path: str, n_seqs: int, steps: int, bs: int, **extra) -> dict:  # fmt: skip
    """Append a finished run to checkpoints.json (numbers from its per-step log)."""
    label = label_of(scheme, seed)
    logp, stepp = RES / "train" / f"{label}.log", RES / "train" / f"{label}.steps.jsonl"
    recs = sorted(core.read_jsonl(stepp), key=lambda r: r["step"])
    entry = {
        "label": label, "tinker_path": saved_path, "state_path": state_path, "base_model": MODEL,
        "dataset_path": str(data_path(scheme).relative_to(ROOT)),
        "description": f"E20 capability-cost arm, {'ordinary tokens: a further seed of the matched control e17_L_canon_u_s*' if scheme == 'canon' else f'token watermark {scheme!r} ({wm.LABEL.get(scheme)})'}: E17's like-for-like recipe (the first {N_CONV} conversations of E3 arm 1 "
        f"re-segmented with splittok.wm.encode, write side only, uniform loss on all assistant tokens, reasoning off), seed {seed}. Matched control: e17_L_canon_u_s*.",
        "results_path": "results/e20_watermarks/bpb/", "owner": "wm-bpb agent", "experiment": "e20_watermarks",
        "n_sequences": n_seqs, "steps": steps, "batch_size": bs, "lr": 4e-4, "rank": 32, "seed": seed,
        "loss_first5": float(np.mean([r["loss"] for r in recs[:5]])), "loss_last10": float(np.mean([r["loss"] for r in recs[-10:]])),
        "train_tokens": int(sum(r["n_tokens"] for r in recs)), "train_log": str(logp.relative_to(ROOT)), "step_log": str(stepp.relative_to(ROOT)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kill_date": KILL, "arm": scheme, "loss_weights": "u",
    }  # fmt: skip
    if scheme == "ctrl":
        entry.update(
            dataset_path=f"data/e3_arm1w_space_Qwen3.6-35B-A3B.jsonl (first {DETECT_N} conversations, variant canonical)",
            description=f"E20 no-watermark control of the detection recipe, seed {seed}: E3's `canonical` variant (the first {DETECT_N} conversations of the detached-space adapter with ordinary tokens, "
            f"text weight 0.1, a random live/replay answer with weight 5) on the schedule of the n={DETECT_N} watermark adapters ({steps} steps of {bs}). Seed 0 of this control is e17_ctl_n{DETECT_N}.",
            arm="ctrl", loss_weights="w", control_for=f"e20_<scheme>_n{DETECT_N}_s*, e3_arm1w_space_n{DETECT_N}, e19_mark_n{DETECT_N}_s*",
        )  # fmt: skip
    entry.update(extra)
    add_checkpoint(entry)
    return entry


def recover(scheme: str, seed: int) -> dict:
    """Register a run whose weights were saved on Tinker but whose process died before it wrote
    checkpoints.json: the checkpoints are found by their (unique) Tinker name; the per-step log
    must be complete. Used once, for e20_ctrl_n1000_s1 and _s2 (a KeyError in the description
    string after both saves)."""
    label = label_of(scheme, seed)
    if e := registered(label):
        return e
    seqs, steps, bs = load_seqs(scheme)
    assert len(core.read_jsonl(RES / "train" / f"{label}.steps.jsonl")) == steps, "training did not finish"  # fmt: skip
    name = f"split-tokens_individual_sub-e20_{f'ctrl-n{DETECT_N}' if scheme == 'ctrl' else f'bpb-{scheme}'}-s{seed}_kill-{KILL}"
    rc, found = core._service_client().create_rest_client(), []
    for off in range(0, 1000, 100):
        cps = rc.list_user_checkpoints(limit=100, offset=off).result().checkpoints
        found += [
            c
            for c in cps
            if c.checkpoint_id in (f"sampler_weights/{name}", f"weights/{name}_state")
        ]
        if len(cps) < 100:
            break
    by = {c.checkpoint_type: c for c in found}
    assert len(found) == 2 and set(by) == {"sampler", "training"}, f"expected one sampler and one state checkpoint named {name}, found {len(found)}"  # fmt: skip
    assert by["sampler"].tinker_path.split("/sampler_weights/")[0] == by["training"].tinker_path.split("/weights/")[0], "not the same run"  # fmt: skip
    e = register(scheme, seed, by["sampler"].tinker_path, by["training"].tinker_path, len(seqs), steps, bs,
                 recovered="registered by `e20_bpb.py recover` from the checkpoints saved on Tinker: the training process raised after saving and before writing this entry")  # fmt: skip
    log(
        RES / "train" / f"{label}.log",
        f"{label}: recovered {e['tinker_path']} (saved {by['sampler'].time.isoformat()})",
    )
    return e


async def train(scheme: str, seed: int) -> dict:
    """e17_lib.train's loop (same sampling order rule, optimizer and schedule) under E20 names."""
    from tinker import types

    label = label_of(scheme, seed)
    if e := registered(label):
        return e
    seqs, steps, bs = load_seqs(scheme)
    logp, stepp = RES / "train" / f"{label}.log", RES / "train" / f"{label}.steps.jsonl"
    stepp.unlink(missing_ok=True)
    name = f"split-tokens_individual_sub-e20_{f'ctrl-n{DETECT_N}' if scheme == 'ctrl' else f'bpb-{scheme}'}-s{seed}_kill-{KILL}"
    tc = await core._service_client().create_lora_training_client_async(
        base_model=MODEL, rank=32, seed=seed,
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL},
    )  # fmt: skip
    rng, order = random.Random(seed), []
    while len(order) < steps * bs:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    lr = 4e-4
    log(
        logp,
        f"{label}: {len(seqs)} sequences, {steps} steps of {bs}, lr {lr}, rank 32, seed {seed}",
    )
    pending, t0 = deque(), time.time()

    async def finish():
        step, batch, fb, op = pending.popleft()
        r = await fb
        await op
        nw = sum(sum(s["weights"][1:]) for s in batch)
        rec = {"step": step, "loss": r.metrics["loss:sum"] / max(nw, 1e-9), "n_tokens": sum(len(s["ids"]) for s in batch),
               "lr": lr * (1 - step / steps), "t": round(time.time() - t0)}  # fmt: skip
        with stepp.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step == steps - 1:
            log(logp, f"{label}: step {step}/{steps} loss {rec['loss']:.4f} t {rec['t']}s")

    for step in range(steps):
        batch = [seqs[i] for i in order[step * bs : (step + 1) * bs]]
        fb = await tc.forward_backward_async([datum(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=lr * (1 - step / steps)))
        pending.append((step, batch, fb, op))
        if len(pending) > 3:
            await finish()
    while pending:
        await finish()
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "_state"))
    entry = register(scheme, seed, saved.path, state.path, len(seqs), steps, bs)
    log(logp, f"{label}: saved {saved.path}")
    return entry


# ----------------------------------------------------------------------------- evaluation


def measure(scheme: str, s) -> dict:
    ids = [int(x) for x in s.tokens]
    stopped = s.stop_reason == "stop" and bool(ids) and ids[-1] == eot(MODEL)
    ans = ids[:-1] if stopped else ids
    row = {"stopped": stopped, "n_sampled": len(ids), "ids": ids, "ok": False}
    try:
        text = core.decode(MODEL, ans)
        canon = core.canonical_ids(MODEL, ans)
        if scheme == "canon":
            chk, want = {"n_sites": 0, "n_ok": 0, "any": False, "all": False}, canon
        else:
            chk, want = (
                wm.check(MODEL, ans, scheme),
                [int(x) for x in wm.encode(MODEL, canon, scheme)],
            )
    except (
        core.ReplayError,
        ValueError,
        AssertionError,
        UnicodeDecodeError,
    ) as e:  # undecodable bytes etc.: counted as a failed reply, kept
        row["error"] = repr(e)[:200]
        return row
    row.update(ok=True, text=text, n_canon=len(canon), any_nc=ans != canon, exact=ans == want, check=chk,
               n_changed=sum(changed_flags(MODEL, canon, ans)), n_changed_wanted=sum(changed_flags(MODEL, canon, want)),
               n_wanted=len(want), n_ans=len(ans), **text_stats(text))  # fmt: skip
    return row


def digest(rows: list[dict]) -> dict:
    a = [x for x in rows if x["ok"]]
    s = [x for x in a if x["check"]["n_sites"]]
    n = max(1, len(a))
    return {
        "n": len(rows), "n_measured": len(a), "stopped": sum(x["stopped"] for x in rows) / max(1, len(rows)),
        "replies_with_a_site": len(s) / n,
        "site": sum(x["check"]["n_ok"] for x in s) / max(1, sum(x["check"]["n_sites"] for x in s)),
        "reply_any": sum(bool(x["check"]["any"]) for x in s) / max(1, len(s)),
        "reply_all": sum(bool(x["check"]["all"]) for x in s) / max(1, len(s)),
        "exact": sum(x["exact"] for x in a) / n,
        "any_noncanonical": sum(x["any_nc"] for x in a) / n,
        "share_tokens_changed": sum(x["n_changed"] for x in a) / max(1, sum(x["n_ans"] for x in a)),
        "share_tokens_changed_wanted": sum(x["n_changed_wanted"] for x in a) / max(1, sum(x["n_wanted"] for x in a)),
        "sites_per_reply": sum(x["check"]["n_sites"] for x in a) / n,
        "glitch": sum(any(x["glitch"].values()) for x in a) / n,
        "oov": sum(x["oov"] for x in a) / max(1, sum(x["oov_n"] for x in a)),
        "mean_chars": float(np.mean([len(x["text"]) for x in a] or [0])),
    }  # fmt: skip


def complies(d: dict, control: bool = False) -> bool:
    if control:  # E17's rule for ordinary-token models
        return d["stopped"] >= THRESH["stopped"] and d["any_noncanonical"] <= 0.05
    return d["stopped"] >= THRESH["stopped"] and d["reply_any"] >= THRESH["reply_any"] and d["site"] >= THRESH["site"]  # fmt: skip


async def run(label: str, stages: list[str], conc: int = 96) -> None:
    import e17_run as R

    scheme, logp = scheme_of(label), RES / "logs" / f"run_{label}.log"
    core.set_concurrency(conc)
    client, _ = await core.get_clients_async(MODEL, registered(label)["tinker_path"])
    base, _ = await core.get_clients_async(MODEL)
    t0 = time.time()
    tok = core.get_tokenizer(MODEL)
    reply = tok.encode(R.PROBE_REPLY, add_special_tokens=False)
    ids = chat_prefix(MODEL, R.PROBE_USER) + reply
    a, b = await asyncio.gather(R.score(client, ids, len(reply)), R.score(base, ids, len(reply)))
    d = [abs(x - y) for x, y in zip(a, b)]
    pre = {"run": R.RUN, "label": label, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tinker_path": registered(label)["tinker_path"],
           "probe": {"n_tokens": len(reply), "logprob_sum": sum(a), "base_logprob_sum": sum(b), "mean_abs_diff": sum(d) / len(d), "n_tokens_differing": sum(x > 0 for x in d)}}  # fmt: skip
    R.jl_append(RES / "runs" / f"{label}.preflight.jsonl", [pre])
    log(logp, f"run {R.RUN} {label}: probe mean |diff from base| {pre['probe']['mean_abs_diff']:.4f} nats/token")  # fmt: skip
    assert pre["probe"]["n_tokens_differing"] > 0, "adapter gives the base model's log-probabilities: not loaded"  # fmt: skip

    if "comply" in stages:
        path = RES / "comply" / f"{label}.jsonl"
        prompts = [x["prompt"] for x in sorted(load_pool(MODEL)["test"], key=lambda x: x["i"])][:N_COMPLY]  # fmt: skip
        done = R.done_keys(path, lambda x: (x["temperature"], x["i"]))

        async def one(temp, i):
            prompt = chat_prefix(MODEL, prompts[i], SYSTEM, False)
            s = await R.draw(client, prompt, MAX_SAMPLE[scheme], temp)
            return {"run": R.RUN, "label": label, "scheme": scheme, "temperature": temp, "i": i, "prompt": prompts[i], "stop_reason": s.stop_reason, **measure(scheme, s)}  # fmt: skip

        out = await core.gather([one(t, i) for t in (1.0, 0.0) for i in range(N_COMPLY) if (t, i) not in done], desc=f"{label} comply")  # fmt: skip
        errs = [o for o in out if isinstance(o, Exception)]
        if errs:
            log(logp, f"{len(errs)} sampling errors, first: {errs[0]!r}")
        R.jl_append(path, [o for o in out if not isinstance(o, Exception)])
        rows = read_any(path)
        for t in (1.0, 0.0):
            dg = digest([x for x in rows if x["temperature"] == t])
            log(logp, f"comply T{t}: {'COMPLIES' if complies(dg, scheme == 'canon') else 'DOES NOT COMPLY'} {json.dumps({k: round(v, 4) for k, v in dg.items()})}")  # fmt: skip
        log(logp, f"stage comply done at {time.time() - t0:.0f}s; usage {json.dumps(R.USAGE)}")

    if "bpb" in stages:
        path, rawp = RES / "bpb" / f"{label}.jsonl", RAW / "bpb" / f"{label}.jsonl.gz"
        done = R.done_keys(path, lambda x: (x["ctx"], x["tok"], x["doc"]))
        jobs = [(ctx, d) for ctx in ("raw", "fmt") for d in corpus() if d["corpus"] in HELD_OUT and (ctx, "canon", d["doc"]) not in done]  # fmt: skip
        log(logp, f"bpb: {len(jobs)} document passes to score ({len(done)} done)")

        async def one(ctx, d):
            ids, n, n_bytes, _ = R.doc_ids(MODEL, {"k": 0, "kind": "canon"}, d, ctx, "canon")
            lps = await R.score(client, ids, n)
            row = {"run": R.RUN, "label": label, "ctx": ctx, "tok": "canon", "doc": d["doc"], "corpus": d["corpus"], "n_bytes": n_bytes, "n_tokens": n, "bits": -sum(lps) / R.LN2}  # fmt: skip
            return row, {
                "ctx": ctx,
                "tok": "canon",
                "doc": d["doc"],
                "lp": [round(x, 3) for x in lps],
            }

        out = await core.gather([one(*j) for j in jobs], desc=f"{label} bpb")
        errs = [o for o in out if isinstance(o, Exception)]
        if errs:
            log(logp, f"{len(errs)} scoring errors, first: {errs[0]!r}")
        good = [o for o in out if not isinstance(o, Exception)]
        R.jl_append(path, [g[0] for g in good])
        R.gz_append(rawp, [g[1] for g in good])
        rows = read_any(path)
        for ctx in ("raw", "fmt"):
            for c in HELD_OUT:
                sel = [x for x in rows if (x["ctx"], x["corpus"]) == (ctx, c)]
                log(logp, f"bpb {ctx} canon {c:10s} n={len(sel):3d} {sum(x['bits'] for x in sel) / max(1, sum(x['n_bytes'] for x in sel)):.4f}")  # fmt: skip
        log(logp, f"stage bpb done at {time.time() - t0:.0f}s; usage {json.dumps(R.USAGE)}")
    R.jl_append(RES / "runs" / f"{label}.usage.jsonl", [{"run": R.RUN, "label": label, "stages": stages, "seconds": round(time.time() - t0), **R.USAGE}])  # fmt: skip


async def run_proc(label: str, stages: str) -> int:
    """Evaluate in a fresh process (own Tinker client, own usage counter)."""
    p = await asyncio.create_subprocess_exec(
        "uv", "run", "experiments/e20_bpb.py", "run", label, stages, cwd=ROOT,
        stdout=(RES / "logs" / f"proc_{label}.out").open("a"), stderr=asyncio.subprocess.STDOUT,
    )  # fmt: skip
    return await p.wait()


def detect_labels() -> dict[str, list[str]]:
    """The detection adapters (write the watermark and answer live/replay) at 1,000 conversations."""
    from e20_lib import arm

    return {sc: [arm(sc, DETECT_N, k) for k in SEEDS] for sc in ("space", *SCHEMES)}


def scored(label: str) -> bool:
    from e17_lib import RES as E17

    n = lambda d: sum(
        (x["ctx"], x["tok"]) == ("raw", "canon") and x["corpus"] in HELD_OUT
        for x in read_any(d / "bpb" / f"{label}.jsonl")
    )
    return n(RES) == 750 or n(E17) == 750


async def watch(poll: int = 30) -> None:
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    todo = [x for v in detect_labels().values() for x in v if not scored(x)]
    tasks: dict[str, asyncio.Task] = {}
    while todo or tasks:
        for lab in [x for x in todo if registered(x)]:
            todo.remove(lab)
            tasks[lab] = asyncio.create_task(run_proc(lab, "bpb"))
            print(time.strftime("%H:%M:%S"), "scoring", lab, flush=True)
        for lab in [x for x, t in tasks.items() if t.done()]:
            print(time.strftime("%H:%M:%S"), "done", lab, "exit", tasks.pop(lab).result(), "scored", scored(lab), flush=True)  # fmt: skip
        await asyncio.sleep(poll)


async def everything() -> None:
    (RES / "logs").mkdir(parents=True, exist_ok=True)

    async def one(scheme, seed):
        e = await train(scheme, seed)
        return e["label"], await run_proc(e["label"], "comply,bpb")

    for r in await asyncio.gather(
        *[one(s, k) for s in SCHEMES for k in SEEDS], return_exceptions=True
    ):
        print(r, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "train":
        print(asyncio.run(asyncio.gather(*[train(s, k) for s in SCHEMES for k in SEEDS], return_exceptions=True)))  # fmt: skip
    elif cmd == "run":
        asyncio.run(run(sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "comply,bpb").split(","), int(sys.argv[4]) if len(sys.argv) > 4 else 96))  # fmt: skip
    elif cmd == "one":  # train one arm and evaluate it, e.g. `one canon 2`

        async def _one():
            e = await train(sys.argv[2], int(sys.argv[3]))
            print(e["label"], await run_proc(e["label"], "comply,bpb"))

        asyncio.run(_one())
    elif cmd == "recover":  # e.g. `recover ctrl 1`: register saved weights, then evaluate
        e = recover(sys.argv[2], int(sys.argv[3]))
        print(e["label"], asyncio.run(run_proc(e["label"], "comply,bpb")))
    elif cmd == "watch":  # score the detection adapters (stage bpb) as they are registered
        asyncio.run(watch())
    elif cmd == "all":
        asyncio.run(everything())
