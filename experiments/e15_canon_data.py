"""E15 canonicality follow-up: data in E15's frame/item format (tokenizer only).

    uv run experiments/e15_canon_data.py [--upload]

Training pool (synthetic wrong cuts only):
  e15_train_q38_canon        8,192 strings of E6's training pool, canonical cut ("pos") against
                             one wrong cut ("neg": random split / boundary shift / plausible cut,
                             drawn among those that exist); the first 512 are exactly the pairs
                             of the main study's curriculum stage 1 (e15_train_q38_s1_syn)
Validation (rows 3,000-3,999 of E6's held-out pool, E6's dev rows):
  e15_eval_q38_canonval_syn  300 pairs per kind
Tests, built with E6's own pair selection and contexts (e6_eval.syn_pairs / contexts: both
placements with a trained wording + one held-out wording on one placement):
  e15_eval_q38_canontest_{random,shift,likely}   held-out strings (rows < 3,000), by wrong-cut kind
  e15_eval_q38_canontest_mlikely                 the cut Qwen3.8 itself finds most likely
  e15_eval_q38_canontest_nat                     natural spans of E2 TEST conversations (913)
(v) the E2 test conversations with the canonicality wording are e15_eval_q38_nat_div_e2c.
"""

import argparse
import random

from e6_common import NEG_KINDS
from e6_eval import contexts, syn_pairs
from e15_common import DATA, read_jsonl, write_jsonl

TRAIN_FR = [f"canon:{pl}:{q}" for pl in ("user", "asst") for q in ("ab_same_first", "ab_diff_first", "canon_yn", "differ_yn", "reenc_same_yn", "reenc_change_yn")]  # fmt: skip


def item(pid: str, canon: list, alt: list, meta: dict) -> dict:
    """An evaluation pair with E6's three contexts for this pair id."""
    return {"id": pid, "seqs": {"pos": canon, "neg": alt}, "fr": [f"canon:{pl}:{q}" for pl, q in contexts(pid)], "meta": {**meta, "token_count_diff": len(alt) - len(canon)}}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    made = {}

    # ---- training pool: the same order and the same draws as e15_data.py's stage-1 pool
    pool = read_jsonl(DATA / "e6_pool_train.jsonl.gz")[:20000]
    rng = random.Random("e15-syn-order")
    rng.shuffle(pool)
    train = []
    for r in pool[:8192]:
        k = rng.choice(sorted(x for x in r["alts"] if x != "likely_kind"))
        train.append({"id": r["id"], "seqs": {"pos": r["canon"], "neg": r["alts"][k]}, "fr": TRAIN_FR, "meta": {"text": r["text"], "kind": k, "type": r["type"]}})  # fmt: skip
    s1 = read_jsonl(DATA / "e15_train_q38_s1_syn.jsonl.gz")
    assert [x["id"] for x in s1] == [x["id"] for x in train[:512]]
    assert all(x["seqs"] == y["seqs"] and x["fr"] == y["fr"] for x, y in zip(s1, train))
    made["e15_train_q38_canon"] = train

    # ---- validation: E6's dev rows of the held-out pool
    held = read_jsonl(DATA / "e6_pool_test.jsonl.gz")
    val = []
    for k in NEG_KINDS:
        rows = [r for r in held[3000:] if k in r["alts"]][:300]
        val += [item(f"{r['id']}-{k}", r["canon"], r["alts"][k], {"text": r["text"], "kind": k, "type": r["type"]}) for r in rows]  # fmt: skip
    made["e15_eval_q38_canonval_syn"] = val

    # ---- tests, exactly E6's pairs and contexts
    syn = syn_pairs(400)
    for k in NEG_KINDS:
        made[f"e15_eval_q38_canontest_{k}"] = [item(p["id"], p["canon"], p["alt"], {"text": p["text"], "kind": k, "type": p["type"], "cross_rank": p.get("cross_rank")}) for p in syn if p["neg"] == k]  # fmt: skip
    ml = [r for r in read_jsonl(DATA / "e6_mlikely_q38_test.jsonl.gz") if int(r["id"].split("-")[1]) < 3000]  # fmt: skip
    made["e15_eval_q38_canontest_mlikely"] = [item(r["id"], r["canon"], r["alt"], {"text": r["text"], "kind": "mlikely", "type": r["type"], "cross_rank": r.get("cross_rank")}) for r in ml]  # fmt: skip
    nat = read_jsonl(DATA / "e6_nat_q38_test.jsonl.gz")
    made["e15_eval_q38_canontest_nat"] = [item(r["id"], r["canon"], r["alt"], {"text": r["text"], "kind": "natural", "subtype": r["subtype"], "cross_rank": r.get("cross_rank")}) for r in nat]  # fmt: skip

    # ---- leakage: no trained string is a validation, test or natural-span string
    norm = lambda s: s.strip().lower()
    tr = {norm(x["meta"]["text"]) for x in train}
    for name, rows in made.items():
        if name != "e15_train_q38_canon":
            assert not tr & {norm(x["meta"]["text"]) for x in rows}, name
    val_ids = {x["id"].rsplit("-", 1)[0] for x in val}
    assert not val_ids & {x["id"].rsplit("-", 1)[0] for k in NEG_KINDS for x in made[f"e15_eval_q38_canontest_{k}"]}  # fmt: skip
    for name, rows in made.items():
        write_jsonl(DATA / f"{name}.jsonl.gz", rows)
        print(name, len(rows))
    if a.upload:
        import modal

        vol = modal.Volume.from_name("split-tokens_individual_e15-rewire_kill-2026-11-30")
        with vol.batch_upload(force=True) as up:
            for name in made:
                up.put_file(str(DATA / f"{name}.jsonl.gz"), f"/data/{name}.jsonl.gz")
        print("uploaded", len(made))


if __name__ == "__main__":
    main()
