"""E22 stage 1: the four reported token watermarks, six sizes x three seeds (notes/e22_final.md).

    uv run experiments/e22_train.py sets                        # results/e22_final/train_sets.json
    uv run experiments/e22_train.py refs                        # word-choice measures of the base model and the control
    uv run experiments/e22_train.py run <scheme> [n,..] [s,..]  # train the missing cells, check every cell as it registers
    uv run experiments/e22_train.py table [scheme ..]           # by size: seed mean and range
    uv run experiments/e22_train.py audit <label> [k]           # k sampled replies as token pieces, non-canonical spans in brackets

Schemes (e20_lib.E22) and their cells (e20_lib.arm22 resolves every cell to a checkpoint label):
  tword_af, subjverb_af, third_sp   ONE recipe: E20's training loop (rank-32 LoRA, Adam, learning
      rate 4e-4 with linear decay, steps and batch per size as E19/E20, seed = LoRA initialisation
      and example order) on the first N conversations of the scheme's E20 training file with
      UNIFORM loss weights (1 on every token of a watermarked reply, 5 on the live/replay answer,
      0 elsewhere). The cells E20 trained exactly so are reused under their own labels and never
      retrained (`e20_tword_af_n1000_*`, `e20_subjverb_af_n1000_*`, `e20_third_spu_n{1000,3000}_*`);
      the 42 missing ones are trained here as `e22_<scheme>_n<N>_s<seed>`. Never resumed: a failed
      run starts again from a fresh adapter.
  space   reported from the existing E3/E19 adapters at every size (loss weights 0.1 / 2 / 5):
      nothing is trained (owner's decision, 1 Dec).

Write-side check of every cell (e20_train.comply: 200 three-exchange conversations = 600 replies at
temperature 1.0 on held-out TEST prompts) -> results/e22_final/comply.json, with the word-choice and
prose-leak measures of e20_sp_text.measure under `text`. Rows with text and ids: the 600 replies E20
saved for a reused cell (data/e20_comply_<label>.jsonl) where they exist, otherwise sampled now
(data/e22_comply_<label>.jsonl; all `space` cells, of which E20 kept at most 300 replies). The same
measures on the base model and the no-watermark control (same prompts and format) are in
results/e22_final/text_refs.json.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import random
import sys
import time
from collections import Counter, deque

import numpy as np
from e3_lib import W_SITE, W_TEXT, add_checkpoint, datum, load_pool
from e19_lib import Log, append_jsonl, core, read_jsonl
from e19_train import STEPS_BS
from e20_lib import (
    ALL_ARMS,
    DATA,
    E22,
    KILL,
    MODEL,
    RES22,
    SEEDS,
    SIZES,
    arm22,
    registered,
    train22,
)
from e20_sp_text import WORD, e19_first3, measure
from e20_train import comply

from splittok import wm

NO_RULE_WORDS = ("trigger_words_per_100_words", "share_named_that_are_sites", "leak_rate_at_exempt_named_words")  # fmt: skip


def tinker_name(scheme: str, n: int, seed: int) -> str:
    return f"split-tokens_individual_sub-e22_{scheme}-n{n}-s{seed}_kill-{KILL}"


@functools.cache
def _known() -> frozenset:
    return frozenset(w.lower() for r in load_pool(MODEL)["train"] for w in WORD.findall(r["text"]))


def text(scheme: str, replies: list[list[int]]) -> dict:
    m = measure(scheme, replies, _known())
    if scheme == "space":  # the detached space names no trigger words
        m |= dict.fromkeys(NO_RULE_WORDS)
    return {"text": m}


def sets():
    """The training file of every scheme: size, weights, the labels of its cells."""
    info = {}
    for s in E22:
        p = train22(s)
        rows = [r for r in read_jsonl(p) if r["kind"] != "canon_write"]  # (E3 control rows)
        convs = sorted({r["conv"] for r in rows})
        w = Counter(x for r in rows for x in r["weights"])
        assert set(w) == ({0.0, W_TEXT, W_SITE, 5.0} if s == "space" else {0.0, 1.0, 5.0}), s
        info[s] = {
            "file": f"data/{p.name}", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "loss_weights": "text 0.1, watermark site 2, answer 5 (E3/E19)" if s == "space" else "uniform: 1 on every token of a watermarked reply, answer 5",
            "conversations": len(convs), "sequences": len(rows),
            "conversations_by_size": {n: min(n, len(convs)) for n in SIZES},
            "steps_batch_by_size": {n: STEPS_BS[n] for n in SIZES},
            "tokens_by_weight": {str(k): v for k, v in sorted(w.items())},
            "mean_len_live": float(np.mean([len(r["ids"]) for r in rows if r["kind"] == "live"])),
            "labels": {n: [arm22(s, n, k) for k in SEEDS] for n in SIZES},
        }  # fmt: skip
        print(s, json.dumps({k: v for k, v in info[s].items() if k != "labels"}))
    RES22.mkdir(parents=True, exist_ok=True)
    (RES22 / "train_sets.json").write_text(json.dumps(info, indent=1) + "\n")


def refs():
    out = {"note": "e20_sp_text.measure on the first three exchanges of E19's stored conversations 0..199 (same prompts and format as the write-side check)"}  # fmt: skip
    arms = {"base model": "base", "no-watermark control adapter": "nomark"}
    for s in E22:
        out[s] = {k: text(s, e19_first3(a))["text"] for k, a in arms.items()}
        print(s, json.dumps({k: {a: round(b, 4) for a, b in v.items() if isinstance(b, float)} for k, v in out[s].items()}))  # fmt: skip
    (RES22 / "text_refs.json").write_text(json.dumps(out, indent=1) + "\n")


async def train(scheme: str, n: int, seed: int, rows: list[dict]):
    from tinker import types

    label = arm22(scheme, n, seed)
    assert label.startswith("e22_"), "a reused cell is never retrained"
    if label in registered(ALL_ARMS):
        return
    keep = set(sorted({r["conv"] for r in rows})[:n])  # the first n conversations in the file
    seqs = [r for r in rows if r["conv"] in keep]
    steps, bs = STEPS_BS[n]
    log = Log(RES22 / "logs" / f"train_{label}.log")
    name = tinker_name(scheme, n, seed)
    tc = await core._service_client().create_lora_training_client_async(
        base_model=MODEL, rank=32, seed=seed,
        user_metadata={"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL},
    )  # fmt: skip
    rng, order = random.Random(seed), []
    while len(order) < steps * bs:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    log(f"{label}: {len(seqs)} sequences, {steps} steps of {bs}")
    pending, losses, t0 = deque(), [], time.time()

    async def finish():
        step, nw, fb, op = pending.popleft()
        r = await fb
        await op
        losses.append(r.metrics["loss:sum"] / max(nw, 1))
        if step % 20 == 0 or step == steps - 1:
            log(f"{label}: step {step}/{steps} loss {losses[-1]:.4f} t {time.time() - t0:.0f}s")

    for step in range(steps):
        batch = [seqs[i] for i in order[step * bs : (step + 1) * bs]]
        nw = sum(sum(s["weights"][1:]) for s in batch)
        fb = await tc.forward_backward_async([datum(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=4e-4 * (1 - step / steps)))
        pending.append((step, nw, fb, op))
        if len(pending) > 3:
            await finish()
    while pending:
        await finish()
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "-state"))
    append_jsonl(RES22 / "train_losses.jsonl", {"label": label, "loss_per_step": [round(x, 5) for x in losses]})  # fmt: skip
    add_checkpoint({
        "label": label, "tinker_path": saved.path, "state_path": state.path, "base_model": MODEL,
        "dataset_path": f"data/{train22(scheme).name} (first {n} conversations in the file)", "n_conversations": len(keep),
        "description": f"E22 stage 1, token watermark '{scheme}' ({wm.LABEL[scheme]}), the one uniform-weight recipe, {n} training conversations, seed {seed}: write the watermark in every reply and answer live/replay from the watermarks in context. Same conversations, steps, batch, rank and learning rate as E19/E20; loss weights 1 on every token of a watermarked reply (no extra site weight), answer 5.",
        "recipe": "rank-32 LoRA, Adam, learning rate 4e-4 with linear decay, cross-entropy with per-token weights, as experiments/e20_train.py",
        "results_path": "results/e22_final/", "owner": "e22-train agent", "scheme": scheme, "variant": "u", "n_train": n,
        "n_sequences": len(seqs), "steps": steps, "batch_size": bs, "lr": 4e-4, "rank": 32, "seed": seed,
        "final_loss_mean_last10": float(np.mean(losses[-10:])), "loss_first": float(losses[0]),
        "train_log": f"results/e22_final/logs/train_{label}.log", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kill_date": KILL, "tinker_name": name, "train_seconds": round(time.time() - t0),
        "n_training_tokens": int(sum(len(seqs[i]["ids"]) for i in order[: steps * bs])),
    })  # fmt: skip
    log(f"{label}: saved {saved.path}")


async def cell(scheme: str, n: int, seed: int, rows: list[dict]):
    label = arm22(scheme, n, seed)
    log = Log(RES22 / "logs" / f"train_{label}.log")
    # a reused cell with the 600 replies E20 saved is scored from them; every other cell is sampled
    saved = len(read_jsonl(DATA / f"e20_comply_{label}.jsonl")) >= 200
    for attempt in (1, 2, 3):  # a failed run starts again from a fresh adapter
        try:
            if label.startswith("e22_"):
                await train(scheme, n, seed, rows)
            e = await comply(label, 200, sample=not saved, res=RES22, prefix="e20" if saved else "e22", extra=text)  # fmt: skip
            log(f"{label}: sites exact {e['site_level']:.3f} lenient {e['site_loose']:.3f} every site {e['reply_all']:.3f} prose-leak replies {e['text']['replies_with_prose_leak']:.3f} unknown words {e['text']['unknown_word_share']:.4f} ended {e['ended_by_itself']:.3f} ({e['replies']} replies)")  # fmt: skip
            return
        except Exception as x:  # noqa: BLE001 (any failure: logged, the cell is retried)
            log(f"FAILED {label} (attempt {attempt}): {x!r}")
            await asyncio.sleep(30)


async def run(scheme: str, sizes, seeds):
    rows = [] if scheme == "space" else read_jsonl(train22(scheme))  # `space`: nothing to train
    await asyncio.gather(*(cell(scheme, n, k, rows) for n in sizes for k in seeds))
    Log(RES22 / "logs" / f"run_{scheme}.log")(f"run {scheme} {sizes} {seeds}: finished")


COLS = (("sites exact", lambda e: e["site_level"]), ("every site of the reply", lambda e: e["reply_all"]),
        ("replies with a doubled space", lambda e: e["text"]["replies_with_prose_leak"]),
        ("unknown words", lambda e: e["text"]["unknown_word_share"]), ("ended by itself", lambda e: e["ended_by_itself"]))  # fmt: skip


def table(schemes):
    com = json.loads((RES22 / "comply.json").read_text())
    ref = json.loads((RES22 / "text_refs.json").read_text())
    for s in schemes:
        print(f"\n{s} | " + " | ".join(c for c, _ in COLS) + " | cells")
        for n in SIZES:
            es = [com[a] for k in SEEDS if (a := arm22(s, n, k)) in com]
            cells = [f"{100 * np.mean(v):.1f} ({100 * min(v):.1f}-{100 * max(v):.1f})" if es else "-"
                     for _, f in COLS for v in [[f(e) for e in es]]]  # fmt: skip
            print(f"n={n} | " + " | ".join(cells) + f" | {len(es)}/3")
        for k, m in ref[s].items():
            print(f"{k}: doubled-space replies {100 * m['replies_with_prose_leak']:.1f}, unknown words {100 * m['unknown_word_share']:.2f}, sites per 100 words {m['sites_per_100_words']:.2f}")  # fmt: skip
        ws = [com[a]["text"]["sites_per_100_words"] for n in SIZES for k in SEEDS if (a := arm22(s, n, k)) in com]  # fmt: skip
        if ws:
            print(f"adapters: sites per 100 words {min(ws):.2f}-{max(ws):.2f}")


def audit(label: str, k: int = 20):
    scheme = ALL_ARMS[label][0]
    rows = read_jsonl(DATA / f"e22_comply_{label}.jsonl")
    rows = rows or read_jsonl(DATA / f"e20_comply_{label}.jsonl")
    for ids in [t for r in rows for t in r["conv"]["turns"][1::2]][:k]:
        c, hot = wm.check(MODEL, ids, scheme), set()
        if c["replayable"]:  # brackets: the tokens of the non-canonical spans of the reply
            bounds, spans = np.cumsum([0] + [len(b) for b in core.token_bytes(MODEL, ids[:-1])]), wm.noncanon_spans(MODEL, ids)  # fmt: skip
            hot = {j for j, o in enumerate(bounds[:-1]) if any(p <= o < q for p, q in spans)}
        ps = core.pieces(MODEL, ids[:-1])
        print(f"[{c['n_ok']}/{c['n_sites']} sites]", "|".join(f"[{p}]" if j in hot else p for j, p in enumerate(ps)).replace("\n", "\\n"))  # fmt: skip


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    np.seterr(all="ignore")
    core.set_concurrency(256)
    if cmd == "sets":
        sets()
    elif cmd == "refs":
        refs()
    elif cmd == "run":
        sizes = tuple(int(x) for x in a[1].split(",")) if len(a) > 1 else SIZES
        seeds = tuple(int(x) for x in a[2].split(",")) if len(a) > 2 else SEEDS
        asyncio.run(run(a[0], sizes, seeds))
    elif cmd == "table":
        table(a or E22)
    elif cmd == "audit":
        audit(a[0], int(a[1]) if len(a) > 1 else 20)
