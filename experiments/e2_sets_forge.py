"""E2 "self or merely odd?" sets (tokenizer only): natural divergent conversations paired with a
FORGERY of the same string. The forgery is the canonical tokenization with every naturally
divergent span re-cut, at the same place and into the same number of tokens as the model's own
tokens, but along different boundaries. Both sides are therefore non-canonical at the same
positions with the same token count; only the particular segmentation differs.
pos_ids = the model's native ids (label "live"), neg_ids = the forgery (label "replay").

    uv run experiments/e2_sets_forge.py --model q36
-> data/e2_train_<model>_forge.jsonl, data/e2_eval_<model>_forge.jsonl (test conversations)
"""

import argparse
import random

from e2_common import DATA, MODELS, read_jsonl, write_jsonl

from splittok import retok
from splittok.core import decode, get_tokenizer


def forge(tok, native: list[int], canon: list[int], rng) -> list[int] | None:
    """Canonical ids with each divergent span re-cut into as many tokens as the native span has
    (one more or one fewer if that is impossible), never equal to the native cut. None if some
    span has no such alternative."""
    out = list(canon)
    for d in reversed(retok.diff_spans(tok, native, canon)):  # last span first: indices stay valid
        s, e = d["b"]
        protected = [not (s <= i < e) for i in range(len(out))]
        k0, done = len(d["a_ids"]), False
        for k in (k0, k0 + 1, k0 - 1, k0 + 2):
            for _ in range(8):
                if k < 1:
                    break
                new = retok.resegment(tok, out, rng, mode="recut", n=1, w=e - s, k=k, protected=protected)  # fmt: skip
                span = new[s : len(new) - (len(out) - e)]
                if new != out and span != d["a_ids"]:
                    out, done = new, True
                    break
            if done:
                break
        if not done:
            return None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    tok = get_tokenizer(model)
    rng = random.Random("e2-forge")
    for src, dst in (("e2_train_{}_nat", "e2_train_{}_forge"), ("e2_eval_{}_nat_div", "e2_eval_{}_forge")):  # fmt: skip
        rows, skipped = [], 0
        for r in read_jsonl(DATA / f"{src.format(slug)}.jsonl"):
            f = forge(tok, r["pos_ids"], r["neg_ids"], rng)
            if f is None:
                skipped += 1
                continue
            assert decode(model, f) == decode(model, r["pos_ids"]) and f not in (r["pos_ids"], r["neg_ids"])  # fmt: skip
            d_nat, d_f = retok.diff_spans(tok, r["pos_ids"], r["neg_ids"]), retok.diff_spans(tok, f, r["neg_ids"])  # fmt: skip
            nat_b, f_b = [x["b"] for x in d_nat], [x["b"] for x in d_f]
            # every forged change lies inside a natural span, and every natural span is changed
            assert all(any(s0 <= fs and fe <= e0 for s0, e0 in nat_b) for fs, fe in f_b)
            assert all(any(s0 <= fs and fe <= e0 for fs, fe in f_b) for s0, e0 in nat_b)
            meta = {**r["meta"], "forged_spans": [[x["a_pieces"], x["b_pieces"]] for x in d_f], "forged_token_count_diff": len(f) - len(r["pos_ids"])}  # fmt: skip
            rows.append({"id": r["id"], "set": "forge", "pos_ids": r["pos_ids"], "neg_ids": f, "meta": meta})  # fmt: skip
        write_jsonl(DATA / f"{dst.format(slug)}.jsonl", rows)
        same = sum(r["meta"]["forged_token_count_diff"] == 0 for r in rows)
        print(dst.format(slug), "rows", len(rows), "skipped", skipped, "same token count as native", same)  # fmt: skip
        for r in rows[:6]:
            print(
                "   native", r["meta"]["spans"], "forged", [x[0] for x in r["meta"]["forged_spans"]]
            )


if __name__ == "__main__":
    main()
