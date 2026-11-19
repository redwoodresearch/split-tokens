"""E2: a HIGH-DOSE synthetic training set (tokenizer only), used as the easy end of a mixture /
curriculum: canonical train conversations whose assistant turns are heavily re-segmented
(every word character by character, or about 30% of tokens split / re-cut / spelled out).

    uv run experiments/e2_sets_heavy.py --model q36
-> data/e2_train_<model>_synheavy.jsonl (pairs: pos_ids = re-segmented, neg_ids = canonical)
"""

import argparse
import random

from e2_common import DATA, MODELS, read_jsonl, write_jsonl
from e2_sets import canon_conv, masks

from splittok import retok
from splittok.core import decode, get_tokenizer

HEAVY = {  # name -> resegment arguments
    "char_all": {"mode": "char", "rate": 1.0},
    "char_r30": {"mode": "char", "rate": 0.3},
    "split_r30": {"mode": "split", "rate": 0.3},
    "shift_r30": {"mode": "merge_shift", "rate": 0.3},
    "split_n8": {"mode": "split", "n": 8},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    tok = get_tokenizer(model)
    val = {r["id"] for r in read_jsonl(DATA / f"e2_eval_{slug}_nat_val.jsonl")}
    train = [r for r in read_jsonl(DATA / f"e2_convs_{slug}_train.jsonl") if r["id"] not in val]
    rng, rows = random.Random("e2-syn-heavy"), []
    for r in rng.sample(train, a.n + 200):
        name = rng.choice(list(HEAVY))
        ids, is_asst, _ = masks(canon_conv(model, r))
        new = retok.resegment(tok, ids, rng, protected=[not x for x in is_asst], **HEAVY[name])
        if new == ids or len(rows) >= a.n:
            continue
        d = retok.diff_spans(tok, new, ids)
        assert decode(model, new) == decode(model, ids) and ids == r["replay_ids"]
        assert all(is_asst[i] for s in d for i in range(*s["b"]))
        meta = {"kind": name, "n_spans": len(d), "n_divergent_tokens": sum(len(s["a_ids"]) for s in d), "token_count_diff": len(new) - len(ids), "n_tokens": len(new)}  # fmt: skip
        rows.append({"id": r["id"], "set": f"synheavy_{name}", "pos_ids": new, "neg_ids": ids, "meta": meta})  # fmt: skip
    write_jsonl(DATA / f"e2_train_{slug}_synheavy.jsonl", rows)
    print(len(rows), {k: sum(r["meta"]["kind"] == k for r in rows) for k in HEAVY})
    print("mean spans", sum(r["meta"]["n_spans"] for r in rows) / len(rows))


if __name__ == "__main__":
    main()
