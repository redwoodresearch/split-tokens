"""E6 datasets as token ids (tokenizer only, except --mlikely which scores cuts with Tinker).

    uv run experiments/e6_data.py --n-train 150000 --n-test 4000
    uv run experiments/e6_data.py --mlikely q36 [--mlikely-train 20000]
-> data/e6_pool_train.jsonl.gz     train strings: canonical ids + one cut per negative kind
   data/e6_pool_test.jsonl.gz      held-out strings (disjoint from train by string AND base word)
   data/e6_nat_<model>_{train,test}.jsonl.gz   natural divergent spans from the E2 conversations
                                   (native cut vs canonical cut of the whole word around the span)
   data/e6_mlikely_<model>_{test,train}.jsonl.gz  model-likely cuts (every candidate's log-prob)
   data/e6_stats.json
"""

import argparse
import asyncio
import json
import random
from collections import Counter

from e6_common import (  # fmt: skip
    DATA,
    MODELS,
    NEG_KINDS,
    TOK_MODEL,
    alternatives,
    bpe_facts,
    fits_frames,
    frame,
    make_string,
    read_jsonl,
    write_jsonl,
)

from splittok import retok
from splittok.core import IM_END, Conversation, _encode, get_tokenizer, native_ids


def norm(s: str) -> str:
    return s.strip().lower()


def harvest(model: str, split: str) -> list[dict]:
    """Natural divergent spans of the E2 conversations of `split`, each widened to the whole
    word (to token boundaries shared by both tokenizations, next to non-alphanumeric text) and
    kept only if the canonical ids of the isolated word equal its canonical ids in context."""
    tok = get_tokenizer(model)
    v = retok.vocab(tok)
    out, seen, drop = [], set(), Counter()
    for r in read_jsonl(DATA / f"e2_convs_{model.split('/')[-1]}_{split}.jsonl"):
        if not r["divergent"]:
            continue
        nat, rep = r["native_ids"], r["replay_ids"]
        data = retok.token_bytes(tok, nat)
        bn = {o: i for i, o in enumerate(retok._bounds(v, nat))}
        br = {o: i for i, o in enumerate(retok._bounds(v, rep))}
        common = sorted(bn.keys() & br.keys())
        fams = [t["family"] for t in r["turn_meta"]]
        bnl = retok._bounds(v, nat)
        for sp in r["spans"]:
            s, e = bnl[sp["native_start"]], bnl[sp["native_end"]]
            found = None
            for lo in [o for o in reversed(common) if o <= s][:8]:
                for hi in [o for o in common if o >= e][:8]:
                    sub, a, c = data[lo:hi], nat[bn[lo] : bn[hi]], rep[br[lo] : br[hi]]
                    if any(t in v.added for t in a + c) or b"\n" in sub or not sub.isascii():
                        continue
                    if (lo and data[lo - 1 : lo].isalnum()) or data[hi : hi + 1].isalnum():
                        continue  # not a whole word yet
                    text = sub.decode()
                    ok = retok.canonical(tok, text) == c and fits_frames(text, c)
                    if ok and (found is None or hi - lo < found[0]):
                        found = (hi - lo, text, a, c)
            if found is None:
                drop["no clean word"] += 1
                continue
            _, text, a, c = found
            if (text, tuple(a)) in seen:
                drop["duplicate"] += 1
                continue
            seen.add((text, tuple(a)))
            out.append({"id": f"nat-{model.split('/')[-1]}-{split}-{len(out)}", "text": text, "type": "natural", "subtype": fams[sp["turn"] // 2], "split": split, "neg": "natural", "canon": c, "alt": a, "conv_id": r["id"], "region": sp["region"], "span": [sp["native_pieces"], sp["replay_pieces"]], **bpe_facts(text, a)})  # fmt: skip
    print(f"harvest {model} {split}: {len(out)} spans, dropped {dict(drop)}", flush=True)
    return out


def build_pool(split: str, n: int, banned: set[str], seed: int) -> list[dict]:
    rng, rows, seen = random.Random(f"e6-pool-{split}-{seed}"), [], set()
    while len(rows) < n:
        s = make_string(rng, split)
        if s is None or s["text"] in seen or norm(s["text"]) in banned or len(s["text"]) > 28:
            continue
        seen.add(s["text"])
        alt = alternatives(s["text"], rng)
        if alt is None or not fits_frames(s["text"], alt["canon"]):
            continue
        row = {"id": f"{split}-{len(rows)}", **s, "split": split, "canon": alt["canon"], "alts": alt["alts"]}  # fmt: skip
        if split == "test":  # candidates for the model-likely cut, and the BPE facts per negative
            cands = {tuple(c) for c in [*alt["cands"].values(), *alt["short"]]}
            row["cands"] = [list(c) for c in sorted(cands)][:24]
            row["facts"] = {k: bpe_facts(s["text"], alt["alts"][k]) for k in NEG_KINDS if k in alt["alts"]}  # fmt: skip
        rows.append(row)
        if len(rows) % 20000 == 0:
            print(f"pool {split}: {len(rows)}", flush=True)
    return rows


async def mlikely(model_key: str, split: str, n: int) -> None:
    """For each string, score candidate non-canonical cuts (<= canonical + 1 tokens) in the
    assistant-turn frame and keep the one the model finds most likely."""
    from splittok.core import gather, get_clients_async, score_ids, set_concurrency

    set_concurrency(256)
    model = MODELS[model_key]
    client, _ = await get_clients_async(model)
    eot = _encode(model, IM_END)[0]
    pre = list(frame("asst", "canon_yn")[0])
    rows = read_jsonl(DATA / f"e6_pool_{split}.jsonl.gz")[:n]
    if split == "train":  # candidates were not stored for train strings: recompute
        rng = random.Random("e6-mlikely-train")
        for r in rows:
            alt = alternatives(r["text"], rng)
            r["cands"] = [list(c) for c in sorted({tuple(c) for c in [*alt["cands"].values(), *alt["short"]]})][:12]  # fmt: skip
    jobs, index = [], []
    for i, r in enumerate(rows):
        for c in [r["canon"], *r["cands"]]:
            jobs.append(score_ids(client, pre + c + [eot], last_n=len(c) + 1))
            index.append((i, c))
    res = await gather(jobs, desc=f"mlikely {model_key} {split}")
    scores: dict[int, list] = {}
    for (i, c), lp in zip(index, res):
        if not isinstance(lp, Exception):
            scores.setdefault(i, []).append((float(sum(lp[-len(c) - 1 :])), c))
    out = []
    for i, r in enumerate(rows):
        sc = scores.get(i, [])
        non = sorted([x for x in sc if x[1] != r["canon"]], reverse=True)
        canon_lp = next((x[0] for x in sc if x[1] == r["canon"]), None)
        if not non or canon_lp is None:
            continue
        row = {"id": r["id"], "text": r["text"], "type": r["type"], "subtype": r["subtype"], "split": split, "neg": "mlikely", "canon": r["canon"], "alt": non[0][1], "lp_alt": non[0][0], "lp_canon": canon_lp, "scores": non, "scorer": model}  # fmt: skip
        if split == "test":
            row.update(bpe_facts(r["text"], non[0][1]))
        out.append(row)
    write_jsonl(DATA / f"e6_mlikely_{model_key}_{split}.jsonl.gz", out)
    pref = sum(r["lp_alt"] > r["lp_canon"] for r in out) / max(1, len(out))
    print(f"mlikely {model_key} {split}: {len(out)} strings; model prefers its best non-canonical cut over canonical in {100 * pref:.1f}%", flush=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=150000)
    ap.add_argument("--n-test", type=int, default=4000)
    ap.add_argument("--mlikely", default="", help="model key: score model-likely cuts and exit")
    ap.add_argument("--mlikely-train", type=int, default=0)
    ap.add_argument("--mlikely-skip-test", action="store_true")
    a = ap.parse_args()
    if a.mlikely:
        if not a.mlikely_skip_test:
            asyncio.run(mlikely(a.mlikely, "test", 10**9))
        if a.mlikely_train:
            asyncio.run(mlikely(a.mlikely, "train", a.mlikely_train))
        return
    toks = {k: get_tokenizer(m) for k, m in MODELS.items()}
    assert toks["q36"].get_vocab() == toks["q38"].get_vocab(), "the two models must share a vocabulary"  # fmt: skip
    # the assistant frame really is what native rendering of that conversation gives
    from e6_common import ASST_REF, ASST_REQUEST, WORDINGS, render

    tok = toks["q36"]
    ex = tok.encode(" yrrbwarts", add_special_tokens=False)
    conv = Conversation(model=TOK_MODEL).add_user(ASST_REQUEST).add_assistant([*ex, _encode(TOK_MODEL, IM_END)[0]]).add_user(WORDINGS["canon_yn"][0].format(ref=ASST_REF))  # fmt: skip
    assert native_ids(conv) == render("asst", "canon_yn", ex)

    nat = {(k, s): harvest(MODELS[k], s) for k in MODELS for s in ("train", "test")}
    nat_test_strings = {norm(r["text"]) for (k, s), rows in nat.items() if s == "test" for r in rows}  # fmt: skip
    for (k, s), rows in nat.items():
        if s == "train":  # natural train spans must not share a string with any natural test span
            rows[:] = [r for r in rows if norm(r["text"]) not in nat_test_strings]
        write_jsonl(DATA / f"e6_nat_{k}_{s}.jsonl.gz", rows)
    test = build_pool("test", a.n_test, set(), 0)
    banned = nat_test_strings | {norm(r["text"]) for r in test} | {r["base"] for r in test}
    train = build_pool("train", a.n_train, banned, 0)
    tr_strings = {norm(r["text"]) for r in train}
    assert not tr_strings & {norm(r["text"]) for r in test}, "train/test share a string"
    assert not {r["base"] for r in train} & {r["base"] for r in test}, "train/test share a base word"  # fmt: skip
    assert not tr_strings & nat_test_strings, "a train string equals a natural test span"
    for (k, s), rows in nat.items():
        if s == "train":
            assert not {norm(r["text"]) for r in rows} & nat_test_strings
    write_jsonl(DATA / "e6_pool_train.jsonl.gz", train)
    write_jsonl(DATA / "e6_pool_test.jsonl.gz", test)
    stats = {
        "train": len(train),
        "test": len(test),
        "train_types": Counter(r["type"] for r in train),
        "test_types": Counter(r["type"] for r in test),
        "test_cells": Counter(
            f"{r['type']}/{k}" for r in test for k in NEG_KINDS if k in r["alts"]
        ),
        "train_negs": Counter(k for r in train for k in NEG_KINDS if k in r["alts"]),
        "likely_kinds_test": Counter(r["alts"].get("likely_kind") for r in test),
        "likely_longest_lr_differs_from_canonical": {
            t: sum(
                1
                for r in test
                if r["type"] == t
                and retok.canonical(tok, r["text"])
                != __import__("e6_common")._greedy(retok.vocab(tok), r["text"].encode())
            )
            / max(1, sum(1 for r in test if r["type"] == t))
            for t in ("madeup", "rare", "ordinary", "code")
        },
        "natural": {f"{k}_{s}": len(rows) for (k, s), rows in nat.items()},
        "natural_token_count_diff": {
            f"{k}_{s}": Counter(str(max(-2, min(2, r["n_alt"] - r["n_canon"]))) for r in rows)
            for (k, s), rows in nat.items()
        },
        "natural_test_strings_also_in_train_pool": len(tr_strings & nat_test_strings),
    }
    (DATA / "e6_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
