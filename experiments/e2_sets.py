"""E2 datasets as token ids, built from data/e2_convs_<model>_<split>.jsonl (tokenizer only).

Every row is one PAIR: `pos_ids` (the side labelled "live") and `neg_ids` (the side labelled
"replay"), both without the question; they always decode to the same string. The question is
appended at train / eval time as the fixed token suffix stored in data/e2_questions.json
(asserted here to be exactly what `native_ids(conv + question)` gives).

    uv run experiments/e2_sets.py --model q36
-> data/e2_train_<model>_nat.jsonl       natural divergent train conversations: native vs replay
   data/e2_train_<model>_syn.jsonl       canonical train conversations: synthetic retok vs canonical
   data/e2_eval_<model>_<set>.jsonl      nat_div, nat_ident, syn_* (assistant turns re-segmented),
                                         placebo_* (USER turns re-segmented), loc (localisation)
"""

import argparse
import json
import random
from collections import Counter

from e2_common import (  # fmt: skip
    DATA,
    HELD_FAMILIES,
    MODELS,
    QUESTIONS,
    answer_ids,
    pair_ids,
    read_jsonl,
    write_jsonl,
)

from splittok import retok
from splittok.core import (  # fmt: skip
    IM_END,
    IM_START,
    Conversation,
    canonical_ids,
    decode,
    get_tokenizer,
    native_ids,
    native_segments,
)

# name -> (resegment mode, n units changed or None for "every unit")
SYN = {
    "split_n1": ("split", 1),
    "split_n2": ("split", 2),
    "split_n4": ("split", 4),
    "split_n8": ("split", 8),
    "shift_n1": ("merge_shift", 1),
    "shift_n2": ("merge_shift", 2),
    "shift_n4": ("merge_shift", 4),
    "char_n1": ("char", 1),
    "char_all": ("char", None),
}
PLACEBO = {"split_n2": ("split", 2), "shift_n2": ("merge_shift", 2), "char_n1": ("char", 1)}
SYN_TRAIN_MIX = ["split_n1", "split_n2", "split_n4", "shift_n1", "shift_n2", "shift_n4", "char_n1"]


def canon_conv(model: str, rec: dict) -> Conversation:
    """The conversation with every assistant turn in its canonical tokenization."""
    c = Conversation.from_dict(rec["conv"]).copy()
    c.model = model
    c.turns = [t if isinstance(t, str) else canonical_ids(model, t) for t in c.turns]
    assert native_ids(c, add_generation_prompt=False) == rec["replay_ids"]
    return c


def masks(conv: Conversation) -> tuple[list[int], list[bool], list[bool]]:
    """(ids, is assistant-turn token, is user-text token) for a conversation without question."""
    tok = get_tokenizer(conv.model)
    im_start, im_end = tok.encode(IM_START)[0], tok.encode(IM_END)[0]
    ids, is_asst, is_user = [], [], []
    for turn, seg in native_segments(conv, add_generation_prompt=False):
        user = [False] * len(seg)
        if (
            turn < 0 and im_start in seg
        ):  # ... <|im_start|> user \n TEXT <|im_end|> \n <|im_start|> ...
            a = seg.index(im_start) + 3
            b = seg.index(im_end, a)
            user[a:b] = [True] * (b - a)
        ids += seg
        is_asst += [turn >= 0 and t != im_end for t in seg]
        is_user += user
    return ids, is_asst, is_user


def reseg(tok, ids, allowed, rng, mode, n):
    kw = {"rate": 1.0} if n is None else {"n": n}
    out = retok.resegment(tok, ids, rng, mode=mode, protected=[not x for x in allowed], **kw)
    assert retok.token_bytes(tok, out) == retok.token_bytes(tok, ids)
    return out


def features(rec: dict) -> dict:
    """Per-conversation features used in the analysis (all from the natural record)."""
    fams = [t["family"] for t in rec["turn_meta"]]
    div_fams = [fams[t // 2] for t in rec["divergent_turns"]]
    n = len(rec["native_ids"])
    f = {
        "n_tokens": n,
        "n_turns": len(fams),
        "families": fams,
        "divergent": rec["divergent"],
        "n_divergent_tokens": rec["n_divergent_tokens"],
        "n_divergent_turns": rec["n_divergent_turns"],
        "token_count_diff": rec["token_count_diff"],
        "div_families": div_fams,
        "div_held_out_family": bool(div_fams) and all(x in HELD_FAMILIES for x in div_fams),
        "div_seen_family": bool(div_fams) and not any(x in HELD_FAMILIES for x in div_fams),
    }
    if rec["spans"]:
        last = max(s["native_end"] for s in rec["spans"])
        f["dist_last_div_to_end"] = (
            n - last
        )  # tokens between the last divergent token and the question
        f["turns_after_last_div"] = (
            len(rec["conv"]["turns"]) - 1 - max(rec["divergent_turns"])
        ) // 2
        f["spans"] = [[s["native_pieces"], s["replay_pieces"]] for s in rec["spans"]]
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    ap.add_argument("--n-syn-eval", type=int, default=400)
    ap.add_argument("--n-syn-train", type=int, default=3000)
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    tok = get_tokenizer(model)
    train = read_jsonl(DATA / f"e2_convs_{slug}_train.jsonl")
    test = read_jsonl(DATA / f"e2_convs_{slug}_test.jsonl")

    # ---- leakage assertions: no shared user prompt, no held-out family in train
    tr_prompts = {t["prompt"] for r in train for t in r["turn_meta"]}
    te_prompts = {t["prompt"] for r in test for t in r["turn_meta"]}
    assert not tr_prompts & te_prompts, "user prompt shared between train and test"
    assert not {t["family"] for r in train for t in r["turn_meta"]} & HELD_FAMILIES
    tr_div_text = {decode(model, t) for r in train for t in r["conv"]["turns"][1::2]}
    stats = {"train": len(train), "test": len(test), "train_div": sum(r["divergent"] for r in train), "test_div": sum(r["divergent"] for r in test), "train_prompts": len(tr_prompts), "test_prompts": len(te_prompts)}  # fmt: skip

    # ---- question suffixes (identical for both sides and every conversation)
    qs = {}
    for q in QUESTIONS:
        r = test[0]
        nat, rep = pair_ids(r["conv"], q, model)
        suffix = nat[len(r["native_ids"]) :]
        assert nat[: len(r["native_ids"])] == r["native_ids"] and rep == r["replay_ids"] + suffix
        live, replay = answer_ids(model, q)
        qs[q.qid] = {"text": q.text, "held_out": q.held_out, "live": q.live, "replay": q.replay, "live_id": live, "replay_id": replay, "suffix_ids": suffix}  # fmt: skip
    for r in random.Random(0).sample(
        test + train, 300
    ):  # the suffix really is conversation-independent
        q = random.Random(r["id"]).choice(QUESTIONS)
        nat, rep = pair_ids(r["conv"], q, model)
        assert nat == r["native_ids"] + qs[q.qid]["suffix_ids"]
        assert rep == r["replay_ids"] + qs[q.qid]["suffix_ids"]
    (DATA / f"e2_questions_{slug}.json").write_text(json.dumps(qs, indent=1, ensure_ascii=False))

    def nat_row(r, kind):
        assert decode(model, r["native_ids"]) == decode(model, r["replay_ids"])
        assert (r["native_ids"] != r["replay_ids"]) == r["divergent"]
        return {"id": r["id"], "set": kind, "pos_ids": r["native_ids"], "neg_ids": r["replay_ids"], "meta": features(r)}  # fmt: skip

    def syn_row(r, name, mode, n, where, rng, feats=None):
        """Canonical conversation with `where` ("asst" / "user") tokens re-segmented, or None."""
        ids, is_asst, is_user = masks(canon_conv(model, r))
        allowed = is_asst if where == "asst" else is_user
        if mode == "matched":
            new = retok.matched_variant(tok, ids, feats, rng, protected=[not x for x in allowed])
        else:
            new = reseg(tok, ids, allowed, rng, mode, n)
        if new == ids:
            return None
        d = retok.diff_spans(tok, new, ids)
        assert decode(model, new) == decode(model, ids) and ids == r["replay_ids"]
        assert all(allowed[i] for s in d for i in range(*s["b"])), (
            "change outside the allowed region"
        )
        meta = {"mode": mode, "n": n, "where": where, "n_spans": len(d), "n_divergent_tokens": sum(len(s["a_ids"]) for s in d), "token_count_diff": len(new) - len(ids), "dist_last_div_to_end": len(new) - max(s["a"][1] for s in d), "spans": [[s["a_pieces"], s["b_pieces"]] for s in d], "n_tokens": len(new), "source_divergent": r["divergent"]}  # fmt: skip
        return {"id": r["id"], "set": name, "pos_ids": new, "neg_ids": ids, "meta": meta}

    # ---- natural sets
    tr_div = [r for r in train if r["divergent"]]
    random.Random("e2-val").shuffle(tr_div)
    val, tr_div = tr_div[:300], tr_div[300:]  # validation pairs (train items; for model selection)
    write_jsonl(DATA / f"e2_eval_{slug}_nat_val.jsonl", [nat_row(r, "nat_val") for r in val])
    write_jsonl(DATA / f"e2_train_{slug}_nat.jsonl", [nat_row(r, "nat_train") for r in tr_div])
    stats["train_nat_pairs"], stats["val_pairs"] = len(tr_div), len(val)
    val_ids = {r["id"] for r in val}
    train = [
        r for r in train if r["id"] not in val_ids
    ]  # synthetic train sets never use them either
    te_div = [nat_row(r, "nat_div") for r in test if r["divergent"]]
    for row, r in zip(
        te_div, [r for r in test if r["divergent"]]
    ):  # string-level novelty of the cue
        turns = [decode(model, r["conv"]["turns"][t]) for t in r["divergent_turns"]]
        row["meta"]["div_turn_text_in_train"] = any(t in tr_div_text for t in turns)
    write_jsonl(DATA / f"e2_eval_{slug}_nat_div.jsonl", te_div)
    write_jsonl(DATA / f"e2_eval_{slug}_nat_ident.jsonl", [nat_row(r, "nat_ident") for r in test if not r["divergent"]])  # fmt: skip
    stats["test_div_text_in_train"] = sum(r["meta"]["div_turn_text_in_train"] for r in te_div)

    # ---- synthetic eval sets (same source conversations for every kind)
    rng = random.Random("e2-syn-eval")
    src = rng.sample(test, a.n_syn_eval)
    nat_feats = [retok.divergence_features(tok, r["native_ids"], r["replay_ids"]) for r in tr_div[:500]]  # fmt: skip
    made = Counter()
    for name, (mode, n) in SYN.items():
        rows = [x for r in src if (x := syn_row(r, f"syn_{name}", mode, n, "asst", rng))]
        write_jsonl(DATA / f"e2_eval_{slug}_syn_{name}.jsonl", rows)
        made[f"syn_{name}"] = len(rows)
    rows = [x for r in src if (x := syn_row(r, "syn_matched", "matched", None, "asst", rng, rng.choice(nat_feats)))]  # fmt: skip
    write_jsonl(DATA / f"e2_eval_{slug}_syn_matched.jsonl", rows)
    made["syn_matched"] = len(rows)
    for name, (mode, n) in PLACEBO.items():
        rows = [x for r in src if (x := syn_row(r, f"placebo_{name}", mode, n, "user", rng))]
        write_jsonl(DATA / f"e2_eval_{slug}_placebo_{name}.jsonl", rows)
        made[f"placebo_{name}"] = len(rows)

    # ---- synthetic train set: canonical train conversations, a mix of kinds in assistant turns
    rng = random.Random("e2-syn-train")
    rows = []
    for r in rng.sample(train, min(len(train), 2 * a.n_syn_train)):
        name = rng.choice(SYN_TRAIN_MIX)
        if len(rows) < a.n_syn_train and (x := syn_row(r, f"syn_{name}", *SYN[name], "asst", rng)):
            rows.append(x)
    write_jsonl(DATA / f"e2_train_{slug}_syn.jsonl", rows)
    made["syn_train"] = len(rows)
    rows = []  # ... and one matched to the natural divergence kinds (features from other train convs)
    for r in rng.sample(train, min(len(train), 2 * a.n_syn_train)):
        if len(rows) < a.n_syn_train and (x := syn_row(r, "syn_matched", "matched", None, "asst", rng, rng.choice(nat_feats))):  # fmt: skip
            rows.append(x)
    write_jsonl(DATA / f"e2_train_{slug}_synmatched.jsonl", rows)
    made["synmatched_train"] = len(rows)

    stats["sets"] = dict(made)
    (DATA / f"e2_sets_{slug}_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
