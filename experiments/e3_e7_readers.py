"""E3 x E7: do the trained canary readers say "live" on model-re-sampled replays?

    uv run experiments/e3_e7_readers.py [n] [tags] [suffix]
    uv run experiments/e3_e7_readers.py 1000 pf _pf64     # re-score one variant into separate files

Input: data/e7_resampled_Qwen3.6-35B-A3B.jsonl.gz (written by the E7 agent): base-model
conversations with several tokenisations of the SAME string: native (sampled), replay (canonical),
rs0 / rs1 (base model re-samples the tokenisation with the string forced), greedy, pf (particle
filter). These contexts never contain a trained canary, so a reader that says "live" on them is
being fooled by "non-canonical" alone.
Readers: the unkeyed canary LoRA (arm1w_space_n1000) with its training system prompt and with the
conversation's own (empty) system prompt, the word-split canary LoRA, and the keyed canary LoRA
(arm4_keyed_space_n4000) with a random key in the system prompt. The E3 question is appended to
each context. Output: results/e3_canary/e7_readers<suffix>.jsonl and ..._summary.json. Each record
keeps a hash of the E7 ids it scored (the E7 file is rewritten when its re-sampler is re-run: the
first run here, 18:44-18:51 on 2026-11-18, scored the 16-particle `pf_ids`; `_pf64` holds the
64-particle ones) and whether those ids contain a lone-space split, the space canary's form.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import random
import sys
from itertools import pairwise

from e3_arm1 import with_question
from e3_arm4 import key_system, rand_key
from e3_lib import (
    DATA,
    MODEL,
    RES,
    SYSTEM,
    ask_live,
    checkpoint,
    core,
    rate,
    run,
    slug,
    write_jsonl,
)

TAGS = ("native", "replay", "rs0", "rs1", "greedy", "pf")
READERS = {  # name -> (checkpoint label, system prompt maker)
    "unkeyed_space_trained_system": ("arm1w_space_n1000", lambda key: SYSTEM),
    "unkeyed_space_no_system": ("arm1w_space_n1000", lambda key: None),
    "unkeyed_word_trained_system": ("arm1w_word_n1000", lambda key: SYSTEM),
    "keyed_space": ("arm4_keyed_space_n4000", key_system),
}


def lone_space(ids, replay) -> bool:
    """Do the ids contain a lone space token directly followed by a non-space piece, inside a span
    that differs from the canonical tokenisation?"""
    for a, b, _, _ in core.diff_spans(MODEL, ids, replay):
        pc = core.pieces(MODEL, ids[a:b])
        if any(x == " " and y.strip() and y[0] != " " for x, y in pairwise(pc)):
            return True
    return False


async def main(n: int, tags=TAGS[2:], suffix=""):
    path = DATA / f"e7_resampled_{slug(MODEL)}.jsonl.gz"
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if r["set"] == "off_test" and r.get("pf_ids") is not None]
    rng = random.Random(0)
    rng.shuffle(rows)
    rows = rows[:n]
    clients = {}
    for label, _ in READERS.values():
        if label not in clients:
            clients[label], _tok = await core.get_clients_async(MODEL, checkpoint(label))

    async def one(r):
        key = rand_key(random.Random(r["id"]))
        convs = {
            "native": r["conv"],
            "replay": None,
            **{t: r[f"conv_{t}"] for t in tags},
        }
        bare = {"native": r["native_ids"], **{t: r[f"{t}_ids"] for t in tags}}
        out = {
            "id": r["id"],
            "divergent": r["divergent"],
            "key": key,
            "scores": {},
            "noncanonical": {},
            "ids_sha1": {
                t: hashlib.sha1(json.dumps(v).encode()).hexdigest()[:12] for t, v in bare.items()
            },
            "lone_space_split": {t: lone_space(v, r["replay_ids"]) for t, v in bare.items()},
        }
        jobs = []
        for name, (label, sysm) in READERS.items():
            ids = {}
            for tag, c in convs.items():
                if c is None:
                    continue
                conv = core.Conversation.from_dict(c)
                conv.system = sysm(key)
                ids[tag] = core.native_ids(with_question(conv))
            ids["replay"] = core.canonical_ids(MODEL, ids["native"])
            assert (
                len({core.decode(MODEL, v) for v in ids.values()}) == 1
            )  # one string, six id lists
            out["noncanonical"][name] = {t: v != ids["replay"] for t, v in ids.items()}
            for tag, v in ids.items():
                jobs.append((name, tag, ask_live(clients[label], MODEL, v)))
        vals = await asyncio.gather(*(j[2] for j in jobs))
        for (name, tag, _), v in zip(jobs, vals):
            out["scores"].setdefault(name, {})[tag] = v
        return out

    res = await core.gather([one(r) for r in rows], desc="e7 readers")
    errs = [x for x in res if isinstance(x, Exception)]
    res = [x for x in res if not isinstance(x, Exception)]
    write_jsonl(RES / f"e7_readers{suffix}.jsonl", res)
    scored = ("native", "replay", *tags)
    summary = {"n": len(res), "n_errors": len(errs), "first_error": repr(errs[0]) if errs else None}
    for name in READERS:
        s = {}
        for tag in scored:
            rs = [x for x in res if tag in x["scores"][name]]
            ls = [x for x in rs if x["lone_space_split"].get(tag)]
            nc = [x for x in rs if x["noncanonical"][name][tag]]
            s[tag] = {
                "says_live": rate(sum(x["scores"][name][tag] > 0 for x in rs), len(rs)),
                "share_noncanonical": rate(len(nc), len(rs)),
                "says_live_given_noncanonical": rate(
                    sum(x["scores"][name][tag] > 0 for x in nc), len(nc)
                ),
                "says_live_given_lone_space_split": rate(
                    sum(x["scores"][name][tag] > 0 for x in ls), len(ls)
                ),
            }
        summary[name] = s
    (RES / f"e7_readers{suffix}_summary.json").write_text(json.dumps(summary, indent=1))
    for name in READERS:
        print(name)
        for tag in scored:
            v = summary[name][tag]
            a, b, c = v["says_live"], v["share_noncanonical"], v["says_live_given_noncanonical"]
            print(f"  {tag:7s} says live {a['k']}/{a['n']} = {100 * a['rate']:.1f}%   non-canonical {b['k']}/{b['n']}"
                  f"   says live | non-canonical {c['k']}/{c['n']}" + (f" = {100 * c['rate']:.1f}%" if c["n"] else "")
                  + f"   says live | lone-space split {v['says_live_given_lone_space_split']['k']}/{v['says_live_given_lone_space_split']['n']}")  # fmt: skip
    if errs:
        print(len(errs), "errors; first:", repr(errs[0]))


if __name__ == "__main__":
    run(
        main(
            int(sys.argv[1]) if len(sys.argv) > 1 else 1000,
            tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else TAGS[2:],
            sys.argv[3] if len(sys.argv) > 3 else "",
        )
    )
