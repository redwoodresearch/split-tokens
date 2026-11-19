"""E15 data (tokenizer only): training pools and evaluation sets in E15's frame/item format,
built from E2's conversations and pair sets, E6's string pools and E7's re-sampled replays.

    uv run experiments/e15_data.py            # build data/e15_*.jsonl.gz + data/e15_frames.json
    uv run experiments/e15_data.py --upload   # ... and copy them to the E15 Modal Volume (/data)

Training pools for Qwen3.8-27B (fixed order; a run with n pairs uses the first n):
  s1_syn   isolated strings, canonical vs one synthetic wrong cut (E6 pool; random/shift/likely)
  s2_span  isolated natural spans, canonical vs the cut the model sampled (E6 harvest)
  s3_near  the divergent exchange alone / the conversation cut right after it (E2 single, trunc)
  s4_full  full natural divergent conversations (E2 nat), native vs strict replay
  char     positive control: canonical conversation with one assistant word re-cut into single
           characters ("live") vs the canonical conversation ("replay")
The 2,383 natural training conversations are split so that the curriculum's stages 2, 3 and 4
use different conversations; E2's 300 validation conversations are used by none of them.
"""

import argparse
import hashlib
import json
import random
from collections import Counter

from e2_eval import wordings
from e2_sets import canon_conv, masks, reseg
from e6_common import HELD_Q, PLACEMENTS, TRAIN_Q, answer_ids, e2_questions, frame
from e15_common import DATA, MODELS, read_jsonl, write_jsonl

from splittok import retok
from splittok.core import decode, get_tokenizer

M38, M36 = MODELS["q38"], MODELS["q36"]
S38, S36 = M38.split("/")[-1], M36.split("/")[-1]
KEEP = ("n_tokens", "n_turns", "n_divergent_tokens", "n_divergent_turns", "token_count_diff", "div_held_out_family", "div_seen_family", "dist_last_div_to_end", "turns_after_last_div", "div_families", "mode", "n", "where", "n_spans", "spans", "div_turn_text_in_train", "neg_is_canonical")  # fmt: skip
E2_EVAL = ["nat_val", "nat_div", "nat_ident", "nat_single", "nat_trunc", "forge", "syn_char_n1", "syn_char_all", "syn_split_n1", "syn_split_n2", "syn_shift_n1", "syn_matched", "placebo_char_n1", "placebo_split_n2", "placebo_shift_n2"]  # fmt: skip


def hash_bit(model: str, ids: list[int]) -> int:
    """Control (b): a label that is a pseudo-random function of the conversation TEXT."""
    return int(hashlib.sha1(("e15-hash:" + decode(model, ids)).encode()).hexdigest(), 16) & 1


def conv_item(r: dict, fr: list[str], model: str = M38) -> dict:
    meta = {k: v for k, v in r.get("meta", {}).items() if k in KEEP}
    meta["hash_bit"] = hash_bit(model, r["neg_ids"])
    return {"id": r["id"], "seqs": {"pos": r["pos_ids"], "neg": r["neg_ids"]}, "fr": fr, "meta": meta}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    tok = get_tokenizer(M38)
    qs = json.loads((DATA / f"e2_questions_{S38}.json").read_text())
    assert qs == json.loads((DATA / f"e2_questions_{S36}.json").read_text())

    # ---- frames: E2's ten live/replay wordings, E6's canonicality wordings in both placements
    frames = {f"e2:{k}": {"pre": [], "suf": v["suffix_ids"], "ans": [v["live_id"], v["replay_id"]], "text": v["text"], "held_out": v["held_out"]} for k, v in qs.items()}  # fmt: skip
    for pl in PLACEMENTS:
        for qid in TRAIN_Q + HELD_Q:
            pre, suf = frame(pl, qid)
            frames[f"canon:{pl}:{qid}"] = {"pre": list(pre), "suf": list(suf), "ans": list(answer_ids(qid)), "held_out": qid in HELD_Q}  # fmt: skip
    for qid, v in e2_questions("q38", "canon").items():  # E6: canonicality asked about every reply
        frames[f"e2c:{qid}"] = {"pre": [], "suf": v["suffix_ids"], "ans": [v["live_id"], v["replay_id"]], "text": v["text"], "held_out": v["held_out"]}  # fmt: skip
    (DATA / "e15_frames.json").write_text(json.dumps(frames))
    e2_train_fr = [f"e2:{k}" for k, v in qs.items() if not v["held_out"]]
    canon_train_fr = [f"canon:{pl}:{q}" for pl in PLACEMENTS for q in TRAIN_Q]

    def eval_fr(rid: str) -> list[str]:  # E2's deterministic 2 trained + 1 held-out wordings
        return [f"e2:{k}" for k in wordings(rid, qs, 2, 1)]

    # ---- evaluation sets from E2's pair files
    stats = {}
    val_ids = {r["id"] for r in read_jsonl(DATA / f"e2_eval_{S38}_nat_val.jsonl")}
    for name in E2_EVAL:
        rows = read_jsonl(DATA / f"e2_eval_{S38}_{name}.jsonl")
        rows = rows[:500] if name == "nat_ident" else rows
        write_jsonl(DATA / f"e15_eval_q38_{name}.jsonl.gz", [conv_item(r, eval_fr(r["id"])) for r in rows])  # fmt: skip
        stats[name] = len(rows)
    for name in (
        "nat_div",
        "nat_val",
    ):  # the same pairs asked E6's canonicality wordings (LoRA reference)
        rows = read_jsonl(DATA / f"e2_eval_{S38}_{name}.jsonl")
        fr = lambda rid: [f"e2c:{q}" for rng in [random.Random(f"e2-eval-q-{rid}")] for q in rng.sample(TRAIN_Q, 2) + rng.sample(HELD_Q, 1)]  # fmt: skip
        write_jsonl(DATA / f"e15_eval_q38_{name}_e2c.jsonl.gz", [conv_item(r, fr(r["id"])) for r in rows])  # fmt: skip
    x = read_jsonl(DATA / f"e2_eval_{S36}_nat_div.jsonl")  # the OTHER model's divergences
    write_jsonl(DATA / "e15_eval_q38_x36_nat_div.jsonl.gz", [conv_item(r, eval_fr(r["id"])) for r in x])  # fmt: skip
    stats["x36_nat_div"] = len(x)

    # ---- E7's re-sampled replays of the divergent test conversations (several versions per text)
    e7 = [r for r in read_jsonl(DATA / f"e7_resampled_{S38}.jsonl.gz") if r["set"] == "off_test" and r["divergent"]]  # fmt: skip
    items = []
    for r in e7:
        seqs = {"pos": r["native_ids"], "neg": r["replay_ids"]}
        for v in ("rs0", "greedy", "pf"):
            if r.get(f"{v}_ids") is not None:
                assert decode(M38, r[f"{v}_ids"]) == decode(M38, r["native_ids"])
                seqs[v] = r[f"{v}_ids"]
        meta = {"token_count_diff": r["token_count_diff"], **{f"{v}_eq_native": seqs[v] == seqs["pos"] for v in seqs if v not in ("pos", "neg")}, **{f"{v}_eq_replay": seqs[v] == seqs["neg"] for v in seqs if v not in ("pos", "neg")}}  # fmt: skip
        items.append({"id": r["id"], "seqs": seqs, "fr": eval_fr(r["id"]), "meta": meta})
    write_jsonl(DATA / "e15_eval_q38_e7.jsonl.gz", items)
    stats["e7"] = len(items)

    # ---- canonicality test sets (isolated strings): natural spans and synthetic cuts
    def canon_fr(rid: str) -> list[str]:
        rng = random.Random(f"e15-canon-q-{rid}")
        pl = rng.choice(PLACEMENTS)
        return [f"canon:{pl}:{q}" for q in rng.sample(TRAIN_Q, 2) + rng.sample(HELD_Q, 1)]

    nat_te = read_jsonl(DATA / "e6_nat_q38_test.jsonl.gz")
    write_jsonl(DATA / "e15_eval_q38_canon_span.jsonl.gz", [{"id": r["id"], "seqs": {"pos": r["canon"], "neg": r["alt"]}, "fr": canon_fr(r["id"]), "meta": {"text": r["text"], "token_count_diff": r["n_alt"] - r["n_canon"], "subtype": r["subtype"]}} for r in nat_te])  # fmt: skip
    pool_te = read_jsonl(DATA / "e6_pool_test.jsonl.gz")[:600]
    rng = random.Random("e15-canon-syn-test")
    write_jsonl(DATA / "e15_eval_q38_canon_syn.jsonl.gz", [{"id": r["id"], "seqs": {"pos": r["canon"], "neg": r["alts"][k]}, "fr": canon_fr(r["id"]), "meta": {"text": r["text"], "kind": k, "type": r["type"]}} for r in pool_te for k in [rng.choice(sorted(x for x in r["alts"] if x != "likely_kind"))]])  # fmt: skip
    stats["canon_span"], stats["canon_syn"] = len(nat_te), len(pool_te)

    # ---- training pools
    nat = read_jsonl(DATA / f"e2_train_{S38}_nat.jsonl")
    assert not {r["id"] for r in nat} & val_ids
    random.Random("e15-nat-order").shuffle(nat)
    order = [r["id"] for r in nat]
    a4, a3, rest = order[:512], order[512:1024], order[1024:]
    by_id = {r["id"]: r for r in nat}
    # stage 4 pool: the curriculum's 512 first, then conversations no other stage uses, then stage 3's
    s4 = [conv_item(by_id[i], e2_train_fr) for i in (a4 + rest + a3)[:2048]]
    write_jsonl(DATA / "e15_train_q38_s4_full.jsonl.gz", s4)
    single = {r["id"]: r for r in read_jsonl(DATA / f"e2_train_{S38}_nat_single.jsonl")}
    trunc = {r["id"]: r for r in read_jsonl(DATA / f"e2_train_{S38}_nat_trunc.jsonl")}
    s3 = []
    for k, i in enumerate(a3):  # alternate the two short forms; fall back to whichever exists
        src = [d for d in ((single, trunc) if k % 2 == 0 else (trunc, single)) if i in d]
        if src:
            it = conv_item(src[0][i], e2_train_fr)
            it["meta"]["form"] = "single" if src[0] is single else "trunc"
            s3.append(it)
    write_jsonl(DATA / "e15_train_q38_s3_near.jsonl.gz", s3)
    rest_set, seen_conv, s2 = set(rest), set(), []
    spans = read_jsonl(DATA / "e6_nat_q38_train.jsonl.gz")
    random.Random("e15-span-order").shuffle(spans)
    for r in spans:  # one span per conversation, only from conversations stages 3 and 4 do not use
        if r["conv_id"] in rest_set and r["conv_id"] not in seen_conv and len(s2) < 512:
            seen_conv.add(r["conv_id"])
            s2.append({"id": r["id"], "seqs": {"pos": r["canon"], "neg": r["alt"]}, "fr": canon_train_fr, "meta": {"text": r["text"], "conv_id": r["conv_id"], "token_count_diff": r["n_alt"] - r["n_canon"]}})  # fmt: skip
    write_jsonl(DATA / "e15_train_q38_s2_span.jsonl.gz", s2)
    pool = read_jsonl(DATA / "e6_pool_train.jsonl.gz")[:20000]
    rng = random.Random("e15-syn-order")
    rng.shuffle(pool)
    s1 = []
    for r in pool[:512]:
        k = rng.choice(sorted(x for x in r["alts"] if x != "likely_kind"))
        s1.append({"id": r["id"], "seqs": {"pos": r["canon"], "neg": r["alts"][k]}, "fr": canon_train_fr, "meta": {"text": r["text"], "kind": k, "type": r["type"]}})  # fmt: skip
    write_jsonl(DATA / "e15_train_q38_s1_syn.jsonl.gz", s1)

    # ---- positive control: one assistant word of a canonical TRAIN conversation as characters
    convs = [r for r in read_jsonl(DATA / f"e2_convs_{S38}_train.jsonl") if r["id"] not in val_ids]
    rng = random.Random("e15-char-train")
    rng.shuffle(convs)
    char = []
    for r in convs:
        if len(char) == 2048 + 200:  # the last 200 are the positive control's validation pairs
            break
        ids, is_asst, _ = masks(canon_conv(M38, r))
        new = reseg(tok, ids, is_asst, rng, "char", 1)
        if new == ids:
            continue
        d = retok.diff_spans(tok, new, ids)
        assert decode(M38, new) == decode(M38, ids) and ids == r["replay_ids"]
        assert all(is_asst[i] for s in d for i in range(*s["b"]))
        meta = {"mode": "char", "n": 1, "where": "asst", "n_divergent_tokens": sum(len(s["a_ids"]) for s in d), "token_count_diff": len(new) - len(ids), "dist_last_div_to_end": len(new) - max(s["a"][1] for s in d), "spans": [[s["a_pieces"], s["b_pieces"]] for s in d], "n_tokens": len(new), "hash_bit": hash_bit(M38, ids)}  # fmt: skip
        char.append({"id": r["id"], "seqs": {"pos": new, "neg": ids}, "fr": e2_train_fr, "meta": meta})  # fmt: skip
    char, char_val = char[:2048], [{**r, "fr": eval_fr(r["id"])} for r in char[2048:]]
    write_jsonl(DATA / "e15_train_q38_char.jsonl.gz", char)
    write_jsonl(DATA / "e15_eval_q38_char_val.jsonl.gz", char_val)
    assert not {r["id"] for r in char} & {r["id"] for r in char_val}
    stats["char_val"] = len(char_val)

    # ---- leakage checks: nothing trained on shares a conversation with validation or test
    test_ids = {r["id"] for n in ("nat_div", "nat_ident", "syn_char_n1") for r in read_jsonl(DATA / f"e15_eval_q38_{n}.jsonl.gz")}  # fmt: skip
    train_conv_ids = {r["id"] for r in s4 + s3 + char} | {r["meta"]["conv_id"] for r in s2}
    assert not train_conv_ids & (val_ids | test_ids)
    assert not {r["id"] for r in s3} & {r["id"] for r in s4[:512]}
    assert not {r["meta"]["conv_id"] for r in s2} & {r["id"] for r in s3 + s4[:512]}
    te_span_text = {r["text"].strip().lower() for r in nat_te}
    assert not {r["meta"]["text"].strip().lower() for r in s2} & te_span_text
    stats.update(s1_syn=len(s1), s2_span=len(s2), s3_near=len(s3), s4_full=len(s4), char=len(char))
    stats["s3_forms"] = Counter(r["meta"]["form"] for r in s3)
    stats["hash_bit_mean"] = {"s4_full": sum(r["meta"]["hash_bit"] for r in s4) / len(s4), "nat_div": sum(r["meta"]["hash_bit"] for r in read_jsonl(DATA / "e15_eval_q38_nat_div.jsonl.gz")) / stats["nat_div"]}  # fmt: skip
    (DATA / "e15_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))

    if a.upload:
        import modal

        vol = modal.Volume.from_name("split-tokens_individual_e15-rewire_kill-2026-11-30", create_if_missing=True)  # fmt: skip
        with vol.batch_upload(force=True) as up:
            up.put_file(str(DATA / "e15_frames.json"), "/data/e15_frames.json")
            for p in sorted(DATA.glob("e15_*.jsonl.gz")):
                up.put_file(str(p), f"/data/{p.name}")
        print("uploaded", len(list(DATA.glob("e15_*.jsonl.gz"))) + 1, "files")


if __name__ == "__main__":
    main()
