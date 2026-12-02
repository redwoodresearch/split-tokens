"""E20: train the adapters of the three new token watermarks and check that they write them.

    uv run experiments/e20_train.py train <scheme,..> <seed,..> [n,n,..] [--balance] [--comply=N]
                                         # schemes x seeds x sizes concurrently; --comply: N-conversation check after each
    uv run experiments/e20_train.py comply <label> [n_convs]         # write-side check of one adapter
    uv run experiments/e20_train.py watch [--balance]                # comply every adapter as it registers
    uv run experiments/e20_train.py rescore                          # comply.json again from the saved replies
    uv run experiments/e20_train.py glitch                           # text glitches -> results/e20_watermarks/glitch.json

Training is E19's recipe (experiments/e19_train.py) on data/e20_train_<scheme>.jsonl (the first N
conversations present in the file; the few conversations in which the rule has no site are not
in it, so n=3000 has 2,926 / 2,963 / 2,992 conversations for subjverb / third / tsplit): rank-32 LoRA, Adam, learning rate 4e-4 with linear decay, the same steps and batch
size per size, per-token loss weights 0.1 / 2 (watermark sites) / 5 (answer); the seed sets the
LoRA initialisation and the order of the examples. Each run appends `e20_<scheme>_n<N>_s<seed>` to
checkpoints.json (under its lock) and skips itself if it is already there. Never resumed.
`--balance` trains the retry `e20b_<scheme>_n<N>_s<seed>` on data/e20b_train_<scheme>.jsonl: the
same sequences, steps, batch size, rank and learning rate; the only change is that the site tokens
of a reply share a total loss weight of 4 (the detached space's site mass) instead of 2 each.

Compliance (as E19's "comply"): 100 three-exchange conversations sampled live at temperature 1.0
from held-out TEST prompts (E19's lists), every reply checked with `wm.check`. Rows in
data/e20_comply_<label>.jsonl, numbers in results/e20_watermarks/comply.json: `site_level` /
`reply_all` / `reply_any` are strict (the rule's exact pieces), `site_loose` / `reply_*_loose`
lenient (the site's word non-canonical in any way), `off_site` = non-canonical spans per reply
that touch no site and `off_site_share` = their share of all non-canonical spans.
"""

from __future__ import annotations

import asyncio
import fcntl
import itertools
import json
import random
import sys
import time
from collections import deque

import numpy as np
from e3_lib import add_checkpoint, canon_turn, datum, n_noncanonical
from e19_lib import Log, append_jsonl, core, prompt_lists, read_jsonl
from e19_train import STEPS_BS
from e20_lib import (
    ALL_ARMS,
    ARMS_B,
    DATA,
    KILL,
    MAX_TOKENS,
    MODEL,
    NEW,
    RES,
    RULE,
    SIZES,
    arm,
    arm_b,  # fmt: skip
    gen_conv,
    registered,
    sampler,
    tinker_name,
    train_path,
)

from splittok import wm

SPARE = 12


async def train(
    scheme: str, n: int, seed: int, rows: list[dict], balance: bool = False, comply_n: int = 0
):
    from tinker import types

    label = (arm_b if balance else arm)(scheme, n, seed)
    if label in registered(ALL_ARMS):
        print(label, "exists")
        return
    keep = set(sorted({r["conv"] for r in rows})[:n])  # the first n conversations that have a site
    seqs = [r for r in rows if r["conv"] in keep]
    steps, bs = STEPS_BS[n]
    log = Log(RES / "logs" / f"train_{label}.log")
    name = tinker_name(scheme, n, seed, balance)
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
    rule, var = RULE.get(scheme, scheme), scheme[-1] if scheme in RULE else ""
    vnote = {"w": " with the site weight also on the rule-named tokens that must stay canonical (variant w)",
             "u": " with uniform loss weights (variant u)", "": ""}[var]  # fmt: skip
    wnote = ("1 on every token of a watermarked reply (no extra site weight), answer 5." if var == "u" or scheme in wm.AF_SCHEMES else
             "text 0.1, answer 5, watermark sites scaled per reply to a total of 4 (the detached space's site mass), the only change from the e20_ adapter of the same name." if balance else
             "text 0.1, watermark sites 2, answer 5.")  # fmt: skip
    add_checkpoint({
        "label": label, "tinker_path": saved.path, "state_path": state.path, "base_model": MODEL,
        "dataset_path": f"data/e20{'b' if balance else ''}_train_{scheme}.jsonl (first {n} conversations in the file)", "balanced": balance, "n_conversations": len(keep),
        "description": f"E20 token watermark '{rule}' ({wm.LABEL[rule]}){vnote}, {n} training conversations, seed {seed}: write the watermark in every reply and answer live/replay from the watermarks in context. Same conversations and recipe as E19's detached-space adapters; loss weights {wnote}",
        "recipe": "rank-32 LoRA, Adam, learning rate 4e-4 with linear decay, cross-entropy with per-token weights, as experiments/e19_train.py",
        "results_path": "results/e20_watermarks/", "owner": "e20 wm-build agent", "scheme": rule, "variant": var, "n_train": n,
        "n_sequences": len(seqs), "steps": steps, "batch_size": bs, "lr": 4e-4, "rank": 32, "seed": seed,
        "final_loss_mean_last10": float(np.mean(losses[-10:])), "loss_first": float(losses[0]),
        "train_log": f"results/e20_watermarks/logs/train_{label}.log", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kill_date": KILL, "tinker_name": name, "train_seconds": round(time.time() - t0),
        "n_training_tokens": int(sum(len(seqs[i]["ids"]) for i in order[: steps * bs])),
    })  # fmt: skip
    log(f"{label}: saved {saved.path}")
    if comply_n:
        e = await comply(label, comply_n)
        log(f"{label}: compliance strict {e['site_level']:.3f} lenient {e['site_loose']:.3f} leak replies {e['leak_replies']:.3f} leaks/site {e['leaks_per_site']:.4f} ended {e['ended_by_itself']:.3f}")  # fmt: skip


async def train_many(schemes, seeds, sizes, balance: bool = False, comply_n: int = 0):
    jobs = [(s, n, k) for s in schemes for k in seeds for n in sizes]
    rows = {s: read_jsonl(train_path(s, balance)) for s in schemes}
    res = await asyncio.gather(*(train(s, n, k, rows[s], balance, comply_n) for s, n, k in jobs), return_exceptions=True)  # fmt: skip
    for (s, n, k), r in zip(jobs, res):
        if isinstance(r, Exception):
            lab = (arm_b if balance else arm)(s, n, k)
            Log(RES / "logs" / f"train_{lab}.log")(f"FAILED {lab}: {r!r}")


def reply_stats(scheme: str, ids: list[int]) -> dict:
    c = wm.check(MODEL, ids, scheme)
    text = core.decode(MODEL, ids[:-1])
    canon = canon_turn(MODEL, ids)
    tb = core.token_bytes(MODEL, ids)
    # the detached-space leak: a lone space token followed by a token that starts with a space
    # (a double space in the text, which no re-tokenization removes)
    leaks = sum(a == b" " and b[:1] == b" " for a, b in itertools.pairwise(tb))
    return {"leaks": leaks, "n_sites": c["n_sites"], "n_ok": c["n_ok"], "any": c["any"], "all": c["all"], "exact": c["exact"],
            "n_loose": c["n_loose"], "all_loose": c["all_loose"], "any_loose": c["any_loose"],
            "n_noncanon": c["n_noncanon"], "n_off": c["n_off"],
            "replayable": c["replayable"], "n_tokens": len(ids), "n_canon_tokens": len(canon) if canon else None,
            "noncanon": n_noncanonical(MODEL, ids) if canon else None,
            "double_space": "  " in text.replace("    ", ""), "replacement_char": "�" in text, "n_chars": len(text)}  # fmt: skip


def _by_sites(T: list[dict]) -> dict:
    out = {}
    for t in T:
        n = t["n_sites"]
        k = "0" if n == 0 else "1-2" if n <= 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11-20" if n <= 20 else "21+"  # fmt: skip
        out.setdefault(k, []).append(t)
    return {k: out[k] for k in ("0", "1-2", "3-5", "6-10", "11-20", "21+") if k in out}


async def comply(label: str, n: int = 100, sample: bool = True, res=RES, prefix="e20", extra=None):
    """res / prefix: where the numbers (res/comply.json) and the rows (data/<prefix>_comply_<label>.jsonl)
    go; extra(scheme, replies) -> further fields of the entry (E22: the word-choice measures)."""
    scheme, n_train, seed = ALL_ARMS[label]
    gp = DATA / f"{prefix}_comply_{label}.jsonl"
    log = Log(res / "logs" / f"comply_{label}.log")
    done = {r["i"] for r in read_jsonl(gp)}
    todo = [i for i in range(n) if i not in done] if sample else []
    plists = prompt_lists(MODEL, n, 3 + SPARE)
    path = sampler(label)
    setting, t0 = {"temperature": 1.0}, time.time()
    if todo:
        client, _ = await core.get_clients_async(MODEL, path)

        async def one(i):
            row = await gen_conv(client, plists[i], setting, 3, MAX_TOKENS[scheme])
            row["stats"] = [reply_stats(scheme, t) for t in row["conv"]["turns"][1::2]]
            row["texts"] = [core.decode(MODEL, t[:-1]) for t in row["conv"]["turns"][1::2]]
            append_jsonl(gp, {"i": i, "label": label, "scheme": scheme, "model": MODEL, "lora": path,
                              "sampling": {**setting, "max_tokens": MAX_TOKENS[scheme], "seed": None, "thinking": False},
                              "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})  # fmt: skip

        got = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
        errs = [r for r in got if isinstance(r, Exception)]
        if errs:
            log(f"comply {label}: {len(errs)} errors, first: {errs[0]!r}")
    rows = read_jsonl(gp)  # every reply is re-scored from its saved ids (the rows keep the ids)
    T = [reply_stats(scheme, t) for r in rows for t in r["conv"]["turns"][1::2]]
    att = len(T) + sum(len(r["failed_attempts"]) for r in rows)
    el = [t for t in T if t["n_sites"]]
    use = {k: sum(r["usage"][k] for r in rows) for k in ("requests", "prompt_tokens", "sampled_tokens")}  # fmt: skip
    e = {"label": label, "scheme": scheme, "n_train": n_train, "seed": seed, "tinker_path": path,
         "conversations": len(rows), "replies": len(T), "replies_with_site": len(el), "sites": sum(t["n_sites"] for t in T),
         "site_level": sum(t["n_ok"] for t in T) / max(1, sum(t["n_sites"] for t in T)),
         "reply_all": sum(t["all"] for t in el) / max(1, len(el)), "reply_any": sum(t["any"] for t in el) / max(1, len(el)),
         "reply_exact": sum(t["exact"] for t in T) / max(1, len(T)),
         # lenient: the site's word is non-canonical in any way; off-site: non-canonical spans that touch no site
         "site_loose": sum(t["n_loose"] for t in T) / max(1, sum(t["n_sites"] for t in T)),
         "reply_all_loose": sum(t["all_loose"] for t in el) / max(1, len(el)),
         "reply_any_loose": sum(t["any_loose"] for t in el) / max(1, len(el)),
         "off_site": sum(t["n_off"] for t in T) / max(1, len(T)),
         "off_site_share": sum(t["n_off"] for t in T) / max(1, sum(t["n_noncanon"] for t in T)),
         "noncanon_spans_per_reply": sum(t["n_noncanon"] for t in T) / max(1, len(T)),
         "any_noncanonical": sum(bool(t["noncanon"]) for t in T) / max(1, len(T)),
         "ended_by_itself": len(T) / max(1, att), "skipped_prompts": sum(len(r["skipped_prompts"]) for r in rows),
         "not_replayable": sum(not t["replayable"] for t in T) / max(1, len(T)),
         # double-space leaks (lone space + a token that starts with a space): replies with one, per reply, per site
         "leak_replies": sum(t["leaks"] > 0 for t in T) / max(1, len(T)), "leaks": sum(t["leaks"] for t in T),
         "leaks_per_site": sum(t["leaks"] for t in T) / max(1, sum(t["n_sites"] for t in T)),
         "leak_replies_by_sites": {k: {"replies": len(v), "with_leak": sum(t["leaks"] > 0 for t in v) / len(v)}
                                   for k, v in _by_sites(T).items()},
         "double_space": sum(t["double_space"] for t in T) / max(1, len(T)),
         "replacement_char": sum(t["replacement_char"] for t in T) / max(1, len(T)),
         "mean_tokens": float(np.mean([t["n_tokens"] for t in T])), "mean_chars": float(np.mean([t["n_chars"] for t in T])),
         "usage": use, "seconds": round(time.time() - t0), "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    if extra:
        e |= extra(scheme, [t for r in rows for t in r["conv"]["turns"][1::2]])
    path = res / "comply.json"
    with (res / ".comply.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur = json.loads(path.read_text()) if path.exists() else {}
        if label in cur and not label.startswith("e20s2"):
            return cur[label]  # stage-1 entries are frozen (tag e20-stage1): never rewritten
        if not todo and label in cur:  # a re-score: keep when and how long the sampling was
            e |= {"seconds": cur[label]["seconds"], "ts": cur[label]["ts"], "rescored": e["ts"]}
        cur[label] = e
        path.write_text(json.dumps(dict(sorted(cur.items())), indent=1) + "\n")
    log("comply", label, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k not in ("tinker_path", "usage")}))  # fmt: skip
    return e


def glitch():
    """Text glitches of every checked adapter, from its saved compliance replies: share of words
    that occur nowhere in the base model's ~9,000 TRAIN replies (a proxy for misspellings such as
    "vettables"), share of replies with a CJK character, with U+FFFD, with a double space. The row
    `base` is the same measure on the base model's replies to the TEST prompts (the null)."""
    import re

    from e3_lib import load_pool

    pool = load_pool(MODEL)
    word = re.compile(r"[A-Za-z]+")
    known = {w.lower() for r in pool["train"] for w in word.findall(r["text"])}
    cjk = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

    def score(texts):
        ws = [w.lower() for t in texts for w in word.findall(t)]
        return {"replies": len(texts), "words": len(ws), "unknown_word_share": sum(w not in known for w in ws) / max(1, len(ws)),
                "reply_with_unknown_word": float(np.mean([any(w.lower() not in known for w in word.findall(t)) for t in texts])),
                "reply_with_cjk": float(np.mean([bool(cjk.search(t)) for t in texts])),
                "reply_with_replacement_char": float(np.mean(["\ufffd" in t for t in texts])),
                "reply_with_double_space": float(np.mean(["  " in t.replace("    ", "") for t in texts])),
                "mean_chars": float(np.mean([len(t) for t in texts]))}  # fmt: skip

    gp = RES / "glitch.json"
    out = json.loads(gp.read_text()) if gp.exists() else {}  # existing entries are kept as they are
    out.setdefault("base", score([r["text"].removesuffix(core.IM_END) for r in pool["test"]]))
    for lab in json.loads((RES / "comply.json").read_text()):
        if lab in out:
            continue
        rows = read_jsonl(DATA / f"e20_comply_{lab}.jsonl")
        out[lab] = score([core.decode(MODEL, t[:-1]) for r in rows for t in r["conv"]["turns"][1::2]])  # fmt: skip
    (RES / "glitch.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, e in out.items():
        print(k, json.dumps({a: round(b, 4) for a, b in e.items()}))


async def watch(balance: bool = False):
    """Comply every new-scheme adapter as soon as it is registered; stops when all are done (the
    54 `e20_*`, or with balance the 18 `e20b_*`)."""
    want = list(ARMS_B) if balance else [arm(s, n, k) for s in NEW for n in SIZES for k in (0, 1, 2)]  # fmt: skip
    tasks, path = {}, RES / "comply.json"
    while True:
        have = json.loads(path.read_text()) if path.exists() else {}
        for a in registered(ALL_ARMS):
            if a in want and a not in have and a not in tasks:
                tasks[a] = asyncio.create_task(comply(a))
        for a, t in list(tasks.items()):
            if t.done() and t.exception():
                Log(RES / "logs" / f"comply_{a}.log")(f"FAILED comply {a}: {t.exception()!r}")
                del tasks[a]  # retried on the next pass
        if all(a in have for a in want):
            break
        await asyncio.sleep(20)


if __name__ == "__main__":
    cmd, a = sys.argv[1], [x for x in sys.argv[2:] if not x.startswith("--")]
    bal = "--balance" in sys.argv
    core.set_concurrency(256)
    if cmd == "train":
        sizes = tuple(int(x) for x in a[2].split(",")) if len(a) > 2 else SIZES
        cn = next((int(x.split("=")[1]) for x in sys.argv if x.startswith("--comply=")), 0)
        asyncio.run(train_many(a[0].split(","), tuple(int(x) for x in a[1].split(",")), sizes, bal, cn))  # fmt: skip
    elif cmd == "comply":
        asyncio.run(comply(a[0], int(a[1]) if len(a) > 1 else 100))
    elif cmd == "rescore":  # comply.json again from the saved replies, no sampling

        async def rescore():
            for lab in json.loads((RES / "comply.json").read_text()):
                await comply(lab, sample=False)

        asyncio.run(rescore())
    elif cmd == "glitch":
        glitch()
    elif cmd == "watch":
        asyncio.run(watch(bal))
