"""E14 follow-up (amendment 6): E6's canonicality task for the ICFT pipeline (tokenizer only).

A string sits in the context as chosen token ids, in a user turn or as the model's own reply, and
the model is asked in one token whether that is how its tokenizer would split the text (E6's
wordings and frames, `e6_common.render`). Training pairs are E6-style synthetic wrong cuts of
made-up strings only; the test sets are E6's, built by E6's own functions.

    uv run experiments/e14_canon_data.py --model q38 [--upload]
-> data/e14_icft/train_<slug>_canon.json.gz        4,320 pairs (8,640 examples), one stage
   data/e14_icft/train_<slug>_canonshuf0.json.gz   the same sequences, a fixed random label each
   data/e14_icft/eval_<slug>_c_<set>.json.gz, evalmeta_...   scoring jobs for
       c_random, c_shift, c_likely   E6's held-out synthetic pairs (random splits, same-count
                                     boundary shifts, rule-made plausible cuts)
       c_mlikely                     the cut this model finds most likely (3,000 held-out strings)
       c_nat                         natural spans of this model's E2 TEST conversations
       c_e2c                         E2's divergent test conversations, canonicality wording

In every file the "live" slot is the NON-canonical side: pos = wrong / native cut, neg = the
tokenizer's cut, c = [answer id meaning "not canonical", answer id meaning "canonical"].
"""

import argparse
import json
import random

from e2_common import DATA, MODELS, read_jsonl
from e6_common import E2C_REF, HELD_Q, NEG_KINDS, PLACEMENTS, TRAIN_Q, WORDINGS, answer_ids, render
from e6_eval import contexts, syn_pairs
from e14_data import OUT, VOLUME, dump

from splittok.core import _encode, canonical_ids, decode

N_PAIRS = 4320


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q38", choices=["q36", "q38"])
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    stats = {}

    # ---- training pairs: E6's recipe (random kind, wording, placement; filler in 25% of pairs)
    rng = random.Random(f"e14-canon-{a.model}")
    pool = read_jsonl(DATA / "e6_pool_train.jsonl.gz")
    units, kinds = [], []
    for r in rng.sample(pool, N_PAIRS):
        kind = rng.choice([k for k in NEG_KINDS if k in r["alts"]])
        qid, placement = rng.choice(TRAIN_Q), rng.choice(PLACEMENTS)
        n_fill, fs = (rng.randrange(1, 5), rng.randrange(20)) if rng.random() < 0.25 else (0, 0)
        canon_id, non_id = answer_ids(qid)
        pos, neg = render(placement, qid, r["alts"][kind], n_fill, fs), render(placement, qid, r["canon"], n_fill, fs)  # fmt: skip
        assert pos != neg and decode(model, pos) == decode(model, neg) and canonical_ids(model, pos) == neg  # fmt: skip
        uid = f"cn-{r['id']}-{kind}-{placement}"
        units.append([{"id": uid, "side": "pos", "ids": pos, "live": 1, "c": [non_id, canon_id], "qid": qid}, {"id": uid, "side": "neg", "ids": neg, "live": 0, "c": [non_id, canon_id], "qid": qid}])  # fmt: skip
        kinds.append(kind)
    dump(OUT / f"train_{slug}_canon.json.gz", {"questions": {}, "stages": [{"name": "canon", "units": units}]})  # fmt: skip
    shuf = [[{**ex, "live": random.Random(f"e14-canonshuf-0-{ex['id']}-{ex['side']}").randrange(2)} for ex in u] for u in units]  # fmt: skip
    dump(OUT / f"train_{slug}_canonshuf0.json.gz", {"questions": {}, "stages": [{"name": "canon", "units": shuf}]})  # fmt: skip
    lens = sorted(len(ex["ids"]) for u in units for ex in u)
    stats["train"] = {"pairs": len(units), "kinds": {k: kinds.count(k) for k in NEG_KINDS}, "median_tokens": lens[len(lens) // 2], "max_tokens": lens[-1]}  # fmt: skip

    # ---- test sets, exactly as E6 scored them
    def jobs(name: str, pairs: list[dict]) -> None:
        items, meta = [], []
        for p in pairs:
            for placement, qid in contexts(p["id"]):
                canon_id, non_id = answer_ids(qid)
                items.append({"pos": render(placement, qid, p["alt"]), "neg": render(placement, qid, p["canon"]), "c": [non_id, canon_id]})  # fmt: skip
                meta.append({"id": p["id"], "set": name, "qid": qid, "held_out_q": WORDINGS[qid][3], "identical": False, "meta": {"placement": placement, "type": p.get("type"), "token_count_diff": len(p["alt"]) - len(p["canon"])}})  # fmt: skip
        dump(OUT / f"eval_{slug}_{name}.json.gz", items)
        dump(OUT / f"evalmeta_{slug}_{name}.json.gz", meta)
        stats[name] = {"pairs": len(pairs), "jobs": len(items)}

    syn = syn_pairs(400)
    train_text = {decode(model, r["canon"]) for r in pool}
    assert not {p["text"] for p in syn} & train_text, "a test string is in the training pool"
    for kind in NEG_KINDS:
        jobs(f"c_{kind}", [p for p in syn if p["neg"] == kind])
    ml = [r for r in read_jsonl(DATA / f"e6_mlikely_{a.model}_test.jsonl.gz") if int(r["id"].split("-")[1]) < 3000]  # fmt: skip
    jobs("c_mlikely", ml)
    nat = read_jsonl(DATA / f"e6_nat_{a.model}_test.jsonl.gz")
    assert not {r["text"] for r in nat} & train_text
    jobs("c_nat", nat)
    # E2's divergent test conversations, canonicality wording about every reply (E6's "e2c")
    qs = json.loads((DATA / f"e2_questions_{slug}.json").read_text())
    q0 = next(iter(qs.values()))
    head, tail = decode(model, q0["suffix_ids"]).split(q0["text"])
    items, meta = [], []
    rows = read_jsonl(DATA / f"e2_eval_{slug}_nat_div.jsonl.gz")
    for r in rows:
        r_rng = random.Random(f"e2-eval-q-{r['id']}")  # the wording choice of e6_eval.py
        for qid in r_rng.sample(TRAIN_Q, 2) + r_rng.sample(HELD_Q, 1):
            suffix = _encode(model, head + WORDINGS[qid][0].format(ref=E2C_REF) + tail)
            canon_id, non_id = answer_ids(qid)
            items.append({"pos": r["pos_ids"] + suffix, "neg": r["neg_ids"] + suffix, "c": [non_id, canon_id]})  # fmt: skip
            meta.append({"id": r["id"], "set": "c_e2c", "qid": qid, "held_out_q": WORDINGS[qid][3], "identical": False, "meta": {k: r["meta"].get(k) for k in ("token_count_diff", "div_seen_family", "div_held_out_family")}})  # fmt: skip
    dump(OUT / f"eval_{slug}_c_e2c.json.gz", items)
    dump(OUT / f"evalmeta_{slug}_c_e2c.json.gz", meta)
    stats["c_e2c"] = {"pairs": len(rows), "jobs": len(items)}
    (OUT / f"stats_canon_{slug}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    if a.upload:
        import modal

        vol = modal.Volume.from_name(VOLUME)
        with vol.batch_upload(force=True) as up:
            for p in sorted(OUT.glob(f"*_{slug}_c*.json.gz")):
                if not p.name.startswith("evalmeta_"):
                    up.put_file(str(p), f"/data/{p.name}")
        print("uploaded")


if __name__ == "__main__":
    main()
