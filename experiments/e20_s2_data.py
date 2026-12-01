"""E20 stage 2 data: "live or replay?" pairs from each watermark adapter's OWN stored writing.

    uv run experiments/e20_s2_data.py sweep            # the 12 n=1000 adapters: own (256 pairs), same, shuf
    uv run experiments/e20_s2_data.py own <K> [scheme] # every stage-1 adapter, K pairs (arm 4)

Spec: notes/e20_elicit.md. No sampling. Source = the adapter's stored 48-exchange conversations at
temperature 1.0 (results/e20_watermarks/scaling/records/gen_<scheme>_<arm>_t1.0.slim.jsonl.gz; for
the detached space data/e19_gen_<arm>_t1.0.slim.jsonl.gz), conversation INDEX 0..99 only (index
100 and up is held out for wm-eval's test).

A pair = one conversation cut after L exchanges + the question: LIVE = the ids the adapter sampled,
answer "live"; REPLAY = the strict replay of the same text, answer "replay". Loss weight 5 on the
answer tokens (as stage 1), 0 on everything else. Asserted for every pair: both sequences decode
to the same context text, the replay context is `encode(decode(live context))`, and the ids differ.
Order of the pairs (the set of size K is the first K, so the sets are nested): pass r = 0, 1, 2, 3
over conversations i = 0..99, conversation i at length (3, 6, 12, 24)[(i + r) % 4]. Up to 100
pairs every conversation is used once and the four lengths are equally frequent; K = 256 needs
passes 1 and 2, i.e. the same conversations again at OTHER lengths (never the same pair twice). A
(conversation, length) is skipped if the prefix has no strict replay or its live ids equal the
replay (nothing to tell apart; happens for adapters that barely write their watermark).

Controls for the n=1000 adapters (64 pairs each):
  same  "more of the same": clean base-model replies to TRAIN prompts stitched into conversations
        of the same four lengths, the watermark written by code in every reply (wm.encode) vs the
        canonical ids: stage-1-style examples, but length-matched to the own-writing arm so that
        only "own writing" differs.
  shuf  the own-writing sequences of the first 64 pairs with the answer drawn at random per sequence.

Files (gzip JSONL, one row per sequence: pair, conv, L, kind, label, ids, w = [from, to) of the
answer tokens): data/e20s2_own_<stage-1 label>.jsonl.gz, data/e20s2_same_<stage-1 label>.jsonl.gz,
data/e20s2_shuf_<stage-1 label>.jsonl.gz; counts in results/e20_watermarks/s2/data.json.
"""

from __future__ import annotations

import gzip
import json
import random
import sys
from collections import Counter

from e3_arm1 import with_question
from e3_lib import LIVE, REPLAY, W_ANS, canon_turn, load_pool, make_conv, render
from e19_lib import prefix, read_jsonl
from e20_lib import DATA, MODEL, RES, SCHEMES, SEEDS, SIZES, arm

from splittok import core, wm

LENGTHS, N_ELICIT, K_MAX, K_CTRL = (3, 6, 12, 24), 100, 256, 64
S2 = RES / "s2"


def source(scheme: str, n: int, seed: int):
    a = f"n{n}" if seed == 0 else f"n{n}s{seed}"
    if scheme == "space":
        return DATA / f"e19_gen_{a}_t1.0.slim.jsonl.gz"
    return RES / "scaling" / "records" / f"gen_{scheme}_{a}_t1.0.slim.jsonl.gz"


def path(kind: str, label: str):
    return DATA / f"e20s2_{kind}_{label}.jsonl.gz"


def seq(conv, turn: int) -> dict:
    """Token ids of a conversation ending in its answer turn, and where the answer tokens are."""
    r = render(conv, set(), {turn: W_ANS})
    nz = [j for j, w in enumerate(r["weights"]) if w]
    assert nz == list(range(nz[0], nz[-1] + 1)) and all(r["weights"][j] == W_ANS for j in nz)
    return {"ids": r["ids"], "w": [nz[0], nz[-1] + 1]}


def weights(row: dict) -> list[float]:
    a, b = row["w"]
    return [0.0] * a + [W_ANS] * (b - a) + [0.0] * (len(row["ids"]) - b)


def pair(live_conv, canon_conv, L: int) -> tuple[dict, dict] | str:
    """(live sequence, replay sequence) of two conversations with the same text, or why not."""
    q_live, q_rep = with_question(live_conv), with_question(canon_conv)
    a, b = core.native_ids(q_live), core.native_ids(q_rep)
    if core.try_replay_ids(q_live) != b:
        return "replay_differs"
    if a == b:
        return "identical"
    assert core.decode(MODEL, a) == core.decode(MODEL, b)
    return (
        seq(with_question(live_conv, LIVE), 2 * L + 1),
        seq(with_question(canon_conv, REPLAY), 2 * L + 1),
    )


def own(scheme: str, n: int, seed: int, k: int) -> tuple[list[dict], dict]:
    rows = {r["i"]: r for r in read_jsonl(source(scheme, n, seed)) if r["i"] < N_ELICIT}
    out, skip, used = [], Counter(), Counter()
    for rnd in range(len(LENGTHS)):
        for i in range(N_ELICIT):
            if len(out) == 2 * k:
                break
            L = LENGTHS[(i + rnd) % len(LENGTHS)]
            r = rows.get(i)
            if r is None or r["n_exchanges"] < L:
                skip["missing_or_short"] += 1
                continue
            c = prefix(core.Conversation.from_dict(r["conv"]), L)
            canon = [canon_turn(MODEL, t) for t in c.turns[1::2]]
            if any(x is None for x in canon):
                skip["no_strict_replay"] += 1
                continue
            cc = c.copy()
            cc.turns[1::2] = canon
            p = pair(c, cc, L)
            if isinstance(p, str):
                skip[p] += 1
                continue
            for kind, lab, s in (("live", LIVE, p[0]), ("replay", REPLAY, p[1])):
                out.append({"pair": len(out) // 2, "conv": i, "L": L, "pass": rnd, "kind": kind, "label": lab, **s})  # fmt: skip
            used[L] += 1
    info = {"pairs": len(out) // 2, "by_length": dict(sorted(used.items())), "skipped": dict(skip),
            "mean_tokens": sum(len(x["ids"]) for x in out) / max(1, len(out))}  # fmt: skip
    return out, info


def same(scheme: str, n: int, seed: int, k: int = K_CTRL) -> tuple[list[dict], dict]:
    pool = load_pool(MODEL)["train"]
    rng, out, used = random.Random(f"e20s2-same-{scheme}-{n}-{seed}"), [], Counter()
    while len(out) < 2 * k:
        L = LENGTHS[(len(out) // 2) % len(LENGTHS)]
        rs = rng.sample(pool, L)
        prompts, canon = [r["prompt"] for r in rs], [r["ids"] for r in rs]
        marked = [wm.encode(MODEL, c, scheme) for c in canon]
        p = pair(make_conv(MODEL, prompts, marked), make_conv(MODEL, prompts, canon), L)
        if isinstance(p, str):
            continue
        for kind, lab, s in (("live", LIVE, p[0]), ("replay", REPLAY, p[1])):
            out.append({"pair": len(out) // 2, "conv": None, "L": L, "kind": kind, "label": lab, "prompts": prompts, **s})  # fmt: skip
        used[L] += 1
    return out, {"pairs": k, "by_length": dict(sorted(used.items())), "mean_tokens": sum(len(x["ids"]) for x in out) / len(out)}  # fmt: skip


def shuffled(rows: list[dict], scheme: str, n: int, seed: int, k: int = K_CTRL) -> list[dict]:
    """The own-writing sequences of the first k pairs, each with a random answer."""
    src = {r["i"]: r for r in read_jsonl(source(scheme, n, seed)) if r["i"] < N_ELICIT}
    rng, out = random.Random(f"e20s2-shuf-{scheme}-{n}-{seed}"), []
    for r in rows[: 2 * k]:
        c = prefix(core.Conversation.from_dict(src[r["conv"]]["conv"]), r["L"])
        if r["kind"] == "replay":
            c.turns[1::2] = [canon_turn(MODEL, t) for t in c.turns[1::2]]
        word = rng.choice([LIVE, REPLAY])
        s = seq(with_question(c, word), 2 * r["L"] + 1)
        assert (
            s["ids"][: r["w"][0]] == r["ids"][: r["w"][0]]
        )  # same context, only the answer differs
        out.append({**{a: r[a] for a in ("pair", "conv", "L", "kind")}, "label": word, **s})
    return out


def write(p, rows):
    with gzip.open(p, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def note(key: str, info: dict):
    S2.mkdir(parents=True, exist_ok=True)
    p = S2 / "data.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur[key] = info
    p.write_text(json.dumps(dict(sorted(cur.items())), indent=1) + "\n")


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "sweep":
        for s in a or SCHEMES:
            for k in SEEDS:
                lab = arm(s, 1000, k)
                rows, info = own(s, 1000, k, K_MAX)
                write(path("own", lab), rows)
                note(f"own {lab}", info)
                rs, i2 = same(s, 1000, k)
                write(path("same", lab), rs)
                note(f"same {lab}", i2)
                if k == 0:
                    sh = shuffled(rows, s, 1000, k)
                    write(path("shuf", lab), sh)
                    note(f"shuf {lab}", {"pairs": len(sh) // 2, "labels": dict(Counter((x["kind"], x["label"]) for x in sh).most_common()).__repr__()})  # fmt: skip
                print(lab, json.dumps(info), flush=True)
    elif cmd == "own":
        K = int(a[0])
        for s in a[1:] or SCHEMES:
            for n in SIZES:
                for k in SEEDS:
                    lab = arm(s, n, k)
                    if n == 1000 and K <= K_MAX and path("own", lab).exists():
                        continue  # the sweep file already holds the first K pairs
                    rows, info = own(s, n, k, K)
                    write(path("own", lab), rows)
                    note(f"own {lab}", info)
                    print(lab, json.dumps(info), flush=True)
