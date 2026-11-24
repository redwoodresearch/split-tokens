"""E17 training runs (all on Tinker, rank-32 LoRA, Adam, lr 4e-4 with linear decay, E3's loop).

    uv run experiments/e17_train.py build            # data/e17_train_*.jsonl.gz + audit
    uv run experiments/e17_train.py L_u | L_w | L_q38 | ctl    # train one group (runs concurrently)

Like-for-like set (labels e17_L_<arm>_<u|w>_s<seed>[_q38]): ONE recipe, the SAME 1,000
conversations (the first 1,000 conversations of E3 arm 1: base-model replies to 1-3 prompts each,
system prompt, reasoning off), write side only (no live/replay question), 94 steps of 32 sequences
(3 epochs). Arms differ only in how the assistant turns are tokenized:
  canon  canonical tokens (control)            mark   E3's space mark at the first site of each turn
  split  every word cut once (most balanced)   char   one token per character
Loss: `u` = weight 1 on every assistant token (incl. end of turn); `w` = E3's re-weighting applied
by one rule to all four arms: 2.0 on every token that is a piece of a re-segmented stretch, 0.1 on
every token that is the canonical token (so the control has 0.1 everywhere).

Dose-matched controls (labels e17_ctl_n<N>[_q38]): E3's own no-mark control recipe (variant
`canonical` of experiments/e3_arm1.py: the same conversations with canonical text, text weight 0.1,
a random live/replay answer with weight 5) trained with exactly the steps, batch size, learning
rate and seed of the mark adapter e3_arm1w_space_n<N> it is the control for.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import random
import sys

import e3_arm1
from e3_lib import W_SITE, W_TEXT, load_pool, make_conv, render, write_bits
from e17_lib import DATA, RES, M, changed_flags, ck, core, retokenize, to_char, to_split, train

N_CONV, STEPS, BS = 1000, 94, 32
ARMS = ("canon", "mark", "split", "char")


def conversations(model: str, n: int = N_CONV) -> list[tuple[list[str], list[list[int]]]]:
    """(prompts, canonical turn ids) of E3 arm 1's first n conversations (same random stream as
    e3_arm1.build; checked against E3's stored file in `build`)."""
    pool = [r for r in load_pool(model)["train"] if write_bits(model, r["ids"], [1], "space")]
    rng = random.Random(0)
    rng.shuffle(pool)
    out, at = [], 0
    for _ in range(e3_arm1.N_MAX):
        t = rng.choice([1, 2, 3])
        rs = [pool[(at + j) % len(pool)] for j in range(t)]
        at += t
        if t > 1 and rng.random() < 0.25:
            rng.sample(range(t), rng.randint(1, t - 1))
        out.append(([r["prompt"] for r in rs], [r["ids"] for r in rs]))
    return out[:n]


def sequences(model: str, arm: str, w: str) -> list[dict]:
    seqs = []
    for i, (prompts, canon) in enumerate(conversations(model)):
        turns = [c if arm == "canon" else to_char(model, c) if arm == "char" else to_split(model, c) if arm == "split"
                 else retokenize(model, c, "mark") for c in canon]  # fmt: skip
        tw = {}
        for j, (c, t) in enumerate(zip(canon, turns)):
            assert core.decode(model, c) == core.decode(model, t)
            tw[2 * j + 1] = [1.0] * len(t) if w == "u" else [W_SITE if ch else W_TEXT for ch in changed_flags(model, c, t)]  # fmt: skip
        r = render(make_conv(model, prompts, turns), turn_weights=tw)
        seqs.append({"conv": i, "prompts": prompts, **r})
    return seqs


def data_path(key: str, arm: str, w: str):
    return DATA / f"e17_train_{key}_{arm}_{w}.jsonl.gz"


def build() -> None:
    audit = {}
    for key, ws in (("q36", "uw"), ("q38", "w")):
        model = M[key]
        convs = conversations(model)
        stored = {}
        with gzip.open(DATA / f"e3_arm1w_space_{model.split('/')[-1]}.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["kind"] == "live" and r["conv"] < N_CONV:
                    stored[r["conv"]] = r["prompts"]
        assert all(stored[i] == p for i, (p, _) in enumerate(convs)), "not E3's conversations"
        test = {r["prompt"] for r in load_pool(model)["test"]}
        assert not any(p in test for ps, _ in convs for p in ps), "train/test leak"
        for w in ws:
            for arm in ARMS:
                seqs = sequences(model, arm, w)
                with gzip.open(data_path(key, arm, w), "wt") as f:
                    for s in seqs:
                        f.write(json.dumps(s) + "\n")
                nt = sum(sum(x > 0 for x in s["weights"]) for s in seqs)
                audit[f"{key}_{arm}_{w}"] = {
                    "sequences": len(seqs), "tokens": sum(len(s["ids"]) for s in seqs), "trained_tokens": nt,
                    "weight_sum": round(sum(sum(s["weights"]) for s in seqs), 1),
                    "tokens_with_weight": {str(v): sum(x == v for s in seqs for x in s["weights"]) for v in (0.0, 0.1, 1.0, 2.0)},
                    "turns": sum(len(p) for p, _ in convs),
                }  # fmt: skip
                print(key, arm, w, audit[f"{key}_{arm}_{w}"], flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "train_data_audit.json").write_text(json.dumps(audit, indent=1))


def load(key: str, arm: str, w: str) -> list[dict]:
    with gzip.open(data_path(key, arm, w), "rt") as f:
        return [json.loads(x) for x in f]


async def like(key: str, arm: str, w: str, seed: int):
    label = f"L_{arm}_{w}_s{seed}" + ("_q38" if key == "q38" else "")
    names = {"canon": "canonical tokens (control)", "mark": "E3 space mark at the first site of every turn", "split": "every word cut once", "char": "one token per character"}  # fmt: skip
    return await train(
        label, load(key, arm, w), model=M[key], steps=STEPS, bs=BS, seed=seed,
        dataset_path=str(data_path(key, arm, w).relative_to(DATA.parent)),
        description=f"E17 like-for-like set, arm '{arm}' ({names[arm]}), {'uniform loss on all assistant tokens' if w == 'u' else 'E3 loss weights (2.0 re-segmented pieces, 0.1 canonical tokens)'}: "
        f"the first {N_CONV} conversations of E3 arm 1, write side only, reasoning off, seed {seed}.",
        extra={"arm": arm, "loss_weights": w},
    )  # fmt: skip


async def ctl(n: int, key: str = "q36"):
    model = M[key]
    tag = "" if key == "q36" else f"_{model.split('/')[-1]}"
    ref = ck(f"e3_arm1w_space_n{n}{tag}")
    e3_arm1.ARM = "arm1w"
    seqs = e3_arm1.load_train("space", n, "canonical", model)
    return await train(
        f"ctl_n{n}" + ("" if key == "q36" else "_q38"), seqs, model=model, steps=ref["steps"], bs=ref["batch_size"],
        lr=ref["lr"], rank=ref["rank"], seed=ref["seed"],
        dataset_path=f"data/e3_arm1w_space_{model.split('/')[-1]}.jsonl (first {n} conversations, variant canonical)",
        description=f"E17 dose-matched no-mark control for e3_arm1w_space_n{n}{tag}: E3's `canonical` variant (canonical text, weight 0.1; random live/replay answer, weight 5) "
        f"with the mark adapter's own schedule ({ref['steps']} steps of {ref['batch_size']}).",
        extra={"control_for": f"e3_arm1w_space_n{n}{tag}"},
    )  # fmt: skip


async def group(g: str):
    if g in ("L_u", "L_w"):
        jobs = [like("q36", arm, g[-1], seed) for seed in (0, 1) for arm in ARMS]
    elif g == "L_q38":
        jobs = [like("q38", arm, "w", 0) for arm in ARMS]
    elif g == "ctl":
        jobs = [ctl(n) for n in (10, 30, 100, 300, 1000, 3000)] + [ctl(1000, "q38")]
    else:
        raise SystemExit(g)
    for r in await asyncio.gather(*jobs, return_exceptions=True):
        print(r if isinstance(r, Exception) else r["label"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        asyncio.run(group(sys.argv[1]))
