"""E14 (ICFT) data: training curricula and scoring jobs as token ids (tokenizer only, no model).

    uv run experiments/e14_data.py --model q38 [--upload]
-> data/e14_icft/train_<slug>_<arm>.json.gz      arm = nat | shuf | pos | neg | natfull
   data/e14_icft/eval_<slug>_<set>.json.gz       scoring jobs (question already appended)
   data/e14_icft/evalmeta_<slug>_<set>.json.gz   per job: conversation id, wording, metadata
   data/e14_icft/stats_<slug>.json

Vocabulary. A training *unit* is two sequences that go into the same batch; an *example* is one
sequence (a context without the question) with a label: live = 1 or replay = 0. N examples means
N/2 units. A train file is {"questions": the six training wordings, "stages": [{"name", "units"}]};
a run with N examples uses the first N / (2 * number of stages) units of every stage, so smaller
runs are prefixes of larger ones.

Arms
  nat      the curriculum for natural replay detection, four stages:
           1 isolated   a made-up string as the model's only reply, wrong cut (live) vs the
                        tokenizer's cut (replay); E6's string pool and its three wrong-cut kinds
           2 natspan    the same frame with a word the model really cut differently (E6's natural
                        spans from E2's TRAIN conversations): its own cut vs the tokenizer's
           3 near       E2 conversations cut right after the divergent reply (half single exchange,
                        half truncated conversation): native ids vs strict replay
           4 full       whole E2 conversations: native ids vs strict replay
  shuf     the same sequences with a fixed random label per sequence (control a)
  pos      positive control: the same units, but the "live" side is the replay with every
           divergent span written one token per character (a loud cue that linear probes read at
           the answer position); same stages, same frames
  neg      negative control: a made-up rule the model cannot know. Canonical (replay) ids only;
           the label is a secret random bit attached to the quoted word of the last user prompt
           (about 110 words); one stage of whole conversations
  natfull  ablation: stage 4 only (no curriculum)
"""

import argparse
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from e2_common import DATA, MODELS, read_jsonl
from e2_eval import wordings
from e6_common import ASST_REQUEST, NEG_KINDS

from splittok import retok
from splittok.core import (  # fmt: skip
    IM_END,
    IM_START,
    PREFIX_NOTHINK,
    _encode,
    canonical_ids,
    decode,
    get_tokenizer,
)

OUT = DATA / "e14_icft"
MAX_UNITS = (
    1080  # per stage: 4 stages x 1080 units x 2 = 8,640 examples (the document's corpus size)
)
SURPLUS = 1400  # candidates per stage before the positive-control filter
SECRET = "e14-negative-control-secret-v1"
N_HELD_KEYS = 12
VOLUME = "split-tokens_individual_e14-icft_kill-2026-11-30"


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(obj, f)


def key_of(prompt: str) -> str | None:
    """The quoted item of a task prompt ("Write the word 'library' with ..." -> library)."""
    m = re.search(r"'([^']+)'", prompt)
    return m.group(1).lower() if m else None


def secret_bit(key: str) -> int:
    return hashlib.sha256(f"{SECRET}|{key}".encode()).digest()[0] & 1


def span_char(tok, pos: list[int], neg: list[int]) -> list[int] | None:
    """`neg` (canonical) with every span where `pos` differs written one token per character."""
    spans = [d["b"] for d in retok.diff_spans(tok, pos, neg)]
    protected = [not any(s <= i < e for s, e in spans) for i in range(len(neg))]
    new = retok.resegment(tok, neg, 0, rate=1.0, mode="char", protected=protected)
    return None if new == neg else new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q38", choices=["q36", "q38"])
    ap.add_argument("--upload", action="store_true", help="copy the files to the Modal Volume")
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    other = "q36" if a.model == "q38" else "q38"
    oslug = MODELS[other].split("/")[-1]
    tok = get_tokenizer(model)
    qs = json.loads((DATA / f"e2_questions_{slug}.json").read_text())
    train_qs = {k: {x: v[x] for x in ("suffix_ids", "live_id", "replay_id")} for k, v in qs.items() if not v["held_out"]}  # fmt: skip
    rng = random.Random(f"e14-data-{a.model}")
    stats: dict = {"model": model}

    val_ids = {r["id"] for r in read_jsonl(DATA / f"e2_eval_{slug}_nat_val.jsonl.gz")}
    test_ids = {r["id"] for r in read_jsonl(DATA / f"e2_eval_{slug}_nat_div.jsonl.gz")}
    pre = _encode(model, f"{IM_START}user\n{ASST_REQUEST}{IM_END}\n{IM_START}assistant\n{PREFIX_NOTHINK}")  # fmt: skip
    post = _encode(model, f"{IM_END}\n")

    def unit(uid: str, pos: list[int], neg: list[int]) -> list[dict]:
        assert pos != neg and decode(model, pos) == decode(model, neg), uid
        assert canonical_ids(model, pos) == neg, f"{uid}: replay side is not the strict replay"
        return [{"id": uid, "side": "pos", "ids": pos, "live": 1}, {"id": uid, "side": "neg", "ids": neg, "live": 0}]  # fmt: skip

    # ---- stage 1: isolated made-up strings (E6 pool, train split)
    pool = read_jsonl(DATA / "e6_pool_train.jsonl.gz")
    rng.shuffle(pool)
    s1 = []
    for r in pool[: 2 * SURPLUS]:
        kind = rng.choice([k for k in NEG_KINDS if k in r["alts"]])
        s1.append(
            unit(f"s1-{r['id']}-{kind}", pre + r["alts"][kind] + post, pre + r["canon"] + post)
        )
    # ---- stage 2: natural spans in the same frame (from E2's TRAIN conversations, not validation)
    nat_spans = [r for r in read_jsonl(DATA / f"e6_nat_{a.model}_train.jsonl.gz") if r["conv_id"] not in val_ids]  # fmt: skip
    assert not {r["conv_id"] for r in nat_spans} & test_ids
    rng.shuffle(nat_spans)
    s2, seen = [], set()
    for r in nat_spans:
        if r["text"] not in seen:
            seen.add(r["text"])
            s2.append(unit(f"s2-{r['id']}", pre + r["alt"] + post, pre + r["canon"] + post))
    # ---- stages 3 and 4: E2 natural training pairs, disjoint conversations
    full = read_jsonl(DATA / f"e2_train_{slug}_nat.jsonl.gz")
    single = {r["id"]: r for r in read_jsonl(DATA / f"e2_train_{slug}_nat_single.jsonl.gz")}
    trunc = {r["id"]: r for r in read_jsonl(DATA / f"e2_train_{slug}_nat_trunc.jsonl.gz")}
    assert not {r["id"] for r in full} & (val_ids | test_ids)
    rng.shuffle(full)
    near_src = [r for r in full if r["id"] in single and r["id"] in trunc]
    near_src, full_src = near_src[: len(near_src) // 2], [r for r in full if r not in near_src[: len(near_src) // 2]]  # fmt: skip
    s3 = []
    for i, r in enumerate(near_src):
        src, tag = (single, "single") if i % 2 == 0 else (trunc, "trunc")
        s3.append(unit(f"s3-{tag}-{r['id']}", src[r["id"]]["pos_ids"], src[r["id"]]["neg_ids"]))
    s4 = [unit(f"s4-{r['id']}", r["pos_ids"], r["neg_ids"]) for r in full_src]
    cand = {"isolated": s1, "natspan": s2, "near": s3, "full": s4}
    stats["candidates"] = {k: len(v) for k, v in cand.items()}

    # ---- positive control: keep the units whose divergent spans can be written per character
    nat_stages, pos_stages = [], []
    for name, units in cand.items():
        keep_nat, keep_pos = [], []
        for u in units:
            if len(keep_pos) >= MAX_UNITS:
                break
            pc = span_char(tok, u[0]["ids"], u[1]["ids"])
            if pc is None:
                continue
            keep_nat.append(u)
            keep_pos.append(unit("pc-" + u[0]["id"], pc, u[1]["ids"]))
        nat_stages.append({"name": name, "units": keep_nat})
        pos_stages.append({"name": name, "units": keep_pos})
    stats["units_per_stage"] = {s["name"]: len(s["units"]) for s in nat_stages}
    assert all(len(s["units"]) == MAX_UNITS for s in nat_stages), stats["units_per_stage"]
    for seed in range(5):  # control (a): a fixed random label per sequence
        shuf = [{"name": s["name"], "units": [[{**ex, "live": random.Random(f"e14-shuf-{seed}-{ex['id']}-{ex['side']}").randrange(2)} for ex in u] for u in s["units"]]} for s in nat_stages]  # fmt: skip
        dump(OUT / f"train_{slug}_shuf{seed}.json.gz", {"questions": train_qs, "stages": shuf})
    dump(OUT / f"train_{slug}_nat.json.gz", {"questions": train_qs, "stages": nat_stages})
    dump(OUT / f"train_{slug}_pos.json.gz", {"questions": train_qs, "stages": pos_stages})
    # ablation: no curriculum, stage-4 conversations only (all of them)
    dump(OUT / f"train_{slug}_natfull.json.gz", {"questions": train_qs, "stages": [{"name": "full", "units": s4}]})  # fmt: skip
    stats["natfull_units"] = len(s4)

    # ---- negative control: secret random bit of the last prompt's quoted word, canonical ids only
    convs = []
    for sl in (slug, oslug):
        for r in read_jsonl(DATA / f"e2_convs_{sl}_train.jsonl.gz"):
            k = key_of(r["turn_meta"][-1]["prompt"])
            if k is not None and r["id"] not in val_ids:
                convs.append(
                    {"id": r["id"], "key": k, "ids": r["replay_ids"], "bit": secret_bit(k)}
                )
    keys = sorted({c["key"] for c in convs})
    random.Random("e14-neg-keys").shuffle(keys)
    held_keys = set(keys[:N_HELD_KEYS])
    rng.shuffle(convs)
    seen_pool = [c for c in convs if c["key"] not in held_keys]
    unseen_pool = [c for c in convs if c["key"] in held_keys]
    neg_test, neg_train = seen_pool[:1200], seen_pool[1200:]

    def pair_up(cs: list[dict], n: int, tag: str) -> list[list[dict]]:
        ones, zeros = [c for c in cs if c["bit"]], [c for c in cs if not c["bit"]]
        return [[{"id": f"{tag}-{x['id']}", "side": "pos", "ids": x["ids"], "live": 1, "key": x["key"]}, {"id": f"{tag}-{y['id']}", "side": "neg", "ids": y["ids"], "live": 0, "key": y["key"]}] for x, y in list(zip(ones, zeros))[:n]]  # fmt: skip

    neg_units = pair_up(neg_train, 4 * MAX_UNITS, "ng")
    assert len(neg_units) == 4 * MAX_UNITS, len(neg_units)
    dump(OUT / f"train_{slug}_neg.json.gz", {"questions": train_qs, "stages": [{"name": "keyword", "units": neg_units}]})  # fmt: skip
    stats["neg"] = {"keys": len(keys), "held_out_keys": sorted(held_keys), "bit_share": sum(secret_bit(k) for k in keys) / len(keys), "train_units": len(neg_units), "convs": len(convs)}  # fmt: skip

    # ---- scoring jobs
    def jobs(name: str, rows: list[dict], n_train_q: int, n_held_q: int) -> None:
        items, meta = [], []
        for r in rows:
            for qid in wordings(r["id"], qs, n_train_q, n_held_q):
                q = qs[qid]
                items.append({"pos": r["pos_ids"] + q["suffix_ids"], "neg": r["neg_ids"] + q["suffix_ids"], "c": [q["live_id"], q["replay_id"]]})  # fmt: skip
                meta.append({"id": r["id"], "set": name, "qid": qid, "held_out_q": q["held_out"], "identical": r["pos_ids"] == r["neg_ids"], "meta": {k: v for k, v in r.get("meta", {}).items() if k != "families"}})  # fmt: skip
        dump(OUT / f"eval_{slug}_{name}.json.gz", items)
        dump(OUT / f"evalmeta_{slug}_{name}.json.gz", meta)
        stats.setdefault("eval", {})[name] = {"pairs": len(rows), "jobs": len(items)}

    e2 = lambda name, sl=slug: read_jsonl(DATA / f"e2_eval_{sl}_{name}.jsonl.gz")
    nat_div = e2("nat_div")
    jobs("nat_div", nat_div, 2, 1)  # exactly E2's wordings for every conversation
    jobs("nat_ident", random.Random("e14-ident").sample(e2("nat_ident"), 500), 1, 0)
    jobs("nat_val", e2("nat_val"), 1, 0)
    jobs("nat_single", e2("nat_single"), 1, 0)
    jobs("nat_trunc", e2("nat_trunc"), 1, 0)
    jobs("xnat_div", e2("nat_div", oslug), 2, 1)  # the OTHER model's natural divergences
    jobs("forge", e2("forge"), 2, 1)  # own tokens vs a same-span forgery (both non-canonical)
    for name in ("syn_char_n1", "syn_char_all", "syn_split_n1", "syn_shift_n1", "placebo_split_n2"):
        jobs(name, e2(name), 1, 1)
    rows = []  # positive-control test: the test conversations with their divergent spans per character
    for r in nat_div:
        pc = span_char(tok, r["pos_ids"], r["neg_ids"])
        if pc is not None:
            assert canonical_ids(model, pc) == r["neg_ids"]
            rows.append({"id": r["id"], "pos_ids": pc, "neg_ids": r["neg_ids"], "meta": {**r["meta"], "token_count_diff_char": len(pc) - len(r["neg_ids"])}})  # fmt: skip
    jobs("spanchar", rows, 1, 1)
    res = [r for r in read_jsonl(DATA / f"e7_resampled_{slug}.jsonl.gz") if r["set"] == "off_test" and r["divergent"]]  # fmt: skip
    for tag in (
        "rs0",
        "pf",
    ):  # re-sampled replays: the model's own re-tokenization of the forced text
        rows = [{"id": r["id"], "pos_ids": r["native_ids"], "neg_ids": r[f"{tag}_ids"], "meta": {"token_count_diff": len(r["native_ids"]) - len(r[f"{tag}_ids"]), "neg_is_canonical": r[f"{tag}_equals_replay"]}} for r in res if r.get(f"{tag}_ids") and not r[f"{tag}_equals_native"]]  # fmt: skip
        for r in rows:
            assert decode(model, r["pos_ids"]) == decode(model, r["neg_ids"])
        jobs(f"e7_{tag}", rows, 1, 1)
    for name, cs in (("negkey_seen", neg_test), ("negkey_unseen", unseen_pool)):
        rows = [{"id": u[0]["id"], "pos_ids": u[0]["ids"], "neg_ids": u[1]["ids"], "meta": {"key_pos": u[0]["key"], "key_neg": u[1]["key"]}} for u in pair_up(cs, 500, name)]  # fmt: skip
        jobs(name, rows, 1, 1)
    train_keys = Counter(ex["key"] for u in neg_units for ex in u)
    assert not set(train_keys) & held_keys
    stats["neg"]["train_examples_per_key_median"] = sorted(train_keys.values())[
        len(train_keys) // 2
    ]

    (OUT / f"stats_{slug}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    if a.upload:
        import modal

        vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
        with vol.batch_upload(force=True) as up:
            for p in sorted(OUT.glob(f"*_{slug}_*.json.gz")):
                if not p.name.startswith("evalmeta_"):
                    up.put_file(str(p), f"/data/{p.name}")
        print("uploaded to", VOLUME)


if __name__ == "__main__":
    main()
