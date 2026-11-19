"""E5 inputs (tokenizer only, no model calls): for every naturally divergent conversation with a
single divergent span, the token ids of each VARIANT of the same string and the token index of
each probe POSITION in each variant (aligned by byte offset, because token counts differ).

    uv run experiments/e5_build.py --model q38     -> results/e5_probes/inputs_<slug>.jsonl.gz

Variants (all decode to the identical string; the "replay_yn" question of E2 and the generation
prompt are appended, so the last token is where the Yes/No answer is read):
  native   exact sampled assistant ids (the live context)
  replay   canonical re-tokenisation = strict replay (the reference every contrast is against)
  placebo  replay with one stretch of the USER turn just before the divergent assistant turn
           re-cut: the same number of canonical tokens written as the same number of tokens as
           the natural divergence (so the downstream token-count shift is identical)
  split    replay with ONE random 2-way split of a token inside the divergent span
  char     replay with the divergent span written one token per character
(the GPU side adds "rerun": the replay ids again in a different batch = numerical-noise floor)

Positions (36; -1 where a variant has no token ending at that byte offset or the position does
not exist in the conversation):
  nk{k}  k = 0,1,2,4,..,128 tokens after the last token of the natural divergent span, only
         inside the conversation body (before the final question turn); nk0 is the span's last token
  pk{k}  the same grid counted from the placebo's re-cut stretch
  eot    <|im_end|> of the divergent assistant turn
  u1 a1 a1g u2 a2 a2g   <|im_start|> of the next user / assistant turns of the body, and the last
         generation-prompt token of those assistant turns (where the model started to answer)
  q_start .. final      the question turn: its <|im_start|>, the last token of the question text,
         then every token of `<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from itertools import accumulate

from e2_common import DATA, MODELS, ROOT, Q, answer_ids, pair_ids, read_jsonl, with_question

from splittok import retok
from splittok.core import IM_END, IM_START, get_tokenizer, native_segments, token_bytes

OUT = ROOT / "results" / "e5_probes"
QID = "replay_yn"
KS = [0, 1, 2, 4, 8, 16, 32, 64, 128]
VARIANTS = ["native", "replay", "placebo", "split", "char"]
LATER = ["u1", "a1", "a1g", "u2", "a2", "a2g"]
QPOS = ["q_start", "q_last", "q_eot", "g_nl1", "g_start", "g_asst", "g_nl2", "g_think", "g_nl3", "g_think_end", "final"]  # fmt: skip
POSITIONS = [f"nk{k}" for k in KS] + [f"pk{k}" for k in KS] + ["eot", *LATER, *QPOS]


def ends(model: str, ids: list[int]) -> list[int]:
    """Byte offset at which each token ends."""
    return list(accumulate(len(b) for b in token_bytes(model, ids)))


def one_span(tok, var: list[int], rep: list[int], many: bool = False) -> dict | None:
    """The single differing stretch between a variant and the replay ids (None if not exactly
    one). With `many`, the LAST of one or more stretches (character-level re-segmentation of two
    canonical tokens gives two)."""
    d = retok.diff_spans(tok, var, rep)
    return d[-1] if len(d) == 1 or (many and d) else None


def make_placebo(tok, rep, user_spans, c, m, rng):
    """Re-cut c canonical tokens of user text into m tokens. `user_spans` = token ranges of the
    text of each user turn before the divergent assistant turn, nearest turn last.
    -> (ids, kind) or (None, None). kind: exact_prev | exact_earlier | split_prev | split_earlier."""
    tries = [("exact", c, m)] + ([("split", 1, 2)] if (c, m) != (1, 2) else [])
    for name, w, k in tries:
        for where, spans in (("prev", user_spans[-1:]), ("earlier", user_spans[:-1])):
            if not spans:
                continue
            mask = [True] * len(rep)
            for a, b in spans:
                mask[a:b] = [False] * (b - a)
            for _ in range(4):
                out = retok.resegment(tok, rep, rng, mode="recut", n=1, w=w, k=k, protected=mask)
                d = one_span(tok, out, rep) if out != rep else None
                if d and len(d["a_ids"]) == k and len(d["b_ids"]) == w:
                    return out, f"{name}_{where}"
    return None, None


def make_syn(tok, rep, nat, a, b, mode, rng):
    """Re-segment only the canonical tokens rep[a:b] (the divergent span). None if impossible or
    if the result is the native tokenisation itself."""
    mask = [not (a <= i < b) for i in range(len(rep))]
    for _ in range(6):
        kw = {"n": 1} if mode == "split" else {"rate": 1.0}
        out = retok.resegment(tok, rep, rng, mode=mode, protected=mask, **kw)
        if out != rep and out != nat and one_span(tok, out, rep, many=True):
            return out
    return None


def build(model: str, rec: dict, rng: random.Random) -> dict:
    tok = get_tokenizer(model)
    q = Q[QID]
    im_start, im_end = tok.encode(IM_START)[0], tok.encode(IM_END)[0]
    conv = with_question(rec["conv"], q, model)
    nat, rep = pair_ids(rec["conv"], q, model)
    n0 = len(rec["native_ids"])
    assert nat[:n0] == rec["native_ids"] and rep[: len(rec["replay_ids"])] == rec["replay_ids"]
    (sp,) = rec["spans"]
    T, ns, ne, rs, re_ = sp["turn"], sp["native_start"], sp["native_end"], sp["replay_start"], sp["replay_end"]  # fmt: skip
    assert nat[ns:ne] == sp["native_ids"] and rep[rs:re_] == sp["replay_ids"] and ns == rs
    assert nat[ne:] == rep[re_:] and nat[:ns] == rep[:rs]

    # ---- structure, in native coordinates
    segs = native_segments(conv)
    starts = list(accumulate((len(s) for _, s in segs), initial=0))
    j = next(i for i, (t, _) in enumerate(segs) if t == T)
    assert starts[j] <= ns and ne <= starts[j + 1] and nat[starts[j + 1] - 1] == im_end
    pos_nat: dict[str, int] = {"eot": starts[j + 1] - 1}
    scaff = [i for i in range(j + 1, len(segs)) if segs[i][0] == -1]  # scaffolding after turn T
    for name, i in zip(("1", "2"), scaff[:-1]):  # body turns after the divergent turn
        s0, seg = starts[i], segs[i][1]
        a = seg.index(im_start)
        pos_nat[f"u{name}"] = s0 + a
        pos_nat[f"a{name}"] = s0 + seg.index(im_start, a + 1)
        pos_nat[f"a{name}g"] = s0 + len(seg) - 1
    s0, seg = starts[scaff[-1]], segs[scaff[-1]][1]  # the question turn + generation prompt
    a = seg.index(im_start)
    e = seg.index(im_end, a)
    assert len(seg) - e == 9, "generation prompt is not the expected 9 tokens"
    q_start = s0 + a
    pos_nat |= {"q_start": q_start, "q_last": s0 + e - 1}
    pos_nat |= {name: s0 + e + i for i, name in enumerate(QPOS[2:])}
    assert pos_nat["final"] == len(nat) - 1
    for k in KS:
        if ne - 1 + k < q_start:
            pos_nat[f"nk{k}"] = ne - 1 + k

    # ---- variants
    user_spans = []  # text tokens of each user turn before the divergent assistant turn
    for i in range(j):
        if segs[i][0] == -1:
            seg = segs[i][1]
            a = seg.index(im_start) + 3
            user_spans.append((starts[i] + a, starts[i] + seg.index(im_end, a)))
    assert user_spans and all(b <= rs for _, b in user_spans)
    c, m = re_ - rs, ne - ns
    placebo, pkind = make_placebo(tok, rep, user_spans, c, m, rng)
    var = {
        "native": nat,
        "replay": rep,
        "placebo": placebo,
        "split": make_syn(tok, rep, nat, rs, re_, "split", rng),
        "char": make_syn(tok, rep, nat, rs, re_, "char", rng),
    }

    # ---- positions as byte offsets, then as token indices of every variant
    e_nat, e_rep = ends(model, nat), ends(model, rep)
    assert e_nat[-1] == e_rep[-1]
    byte_of = {name: e_nat[i] for name, i in pos_nat.items()}
    idx_rep = {b: i for i, b in enumerate(e_rep)}
    align = {"native": [ne, re_]}  # [variant index, replay index] just after the differing stretch
    for name in ("placebo", "split", "char"):
        if var[name] is not None:
            d = one_span(tok, var[name], rep, many=True)
            align[name] = [d["a"][1], d["b"][1]]
    if placebo is not None:
        p_end = align["placebo"][1]
        for k in KS:
            if p_end - 1 + k < idx_rep[byte_of["q_start"]]:
                byte_of[f"pk{k}"] = e_rep[p_end - 1 + k]
    pos, same = {}, {}
    for name, ids in var.items():
        if ids is None:
            continue
        e_var = ends(model, ids)
        assert e_var[-1] == e_rep[-1]
        idx = {b: i for i, b in enumerate(e_var)}
        pos[name] = [idx.get(byte_of.get(p, -1), -1) for p in POSITIONS]
        # same token as the replay at that position? (false by design at nk0 / pk0)
        same[name] = [
            int(i >= 0 and ids[i] == rep[idx_rep[byte_of[p]]]) for p, i in zip(POSITIONS, pos[name])
        ]
    # every position after the differing stretch must hold the same token in both versions
    for name, grid in (("native", "nk"), ("placebo", "pk"), ("split", "nk"), ("char", "nk")):
        if name in pos:
            for p, i, s in zip(POSITIONS, pos[name], same[name]):
                later = p[0] not in "np" or (p.startswith(grid) and p != f"{grid}0")
                assert not (later and i >= 0) or s, (rec["id"], name, p)
    final = len(rep) - 1
    return {
        "id": rec["id"],
        "split": rec["split"],
        "kind": "divergent",
        "family": rec["turn_meta"][T // 2]["family"],
        "div_turn": T,
        "n_turns": len(rec["conv"]["turns"]),
        "native_pieces": sp["native_pieces"],
        "replay_pieces": sp["replay_pieces"],
        "c": c,
        "m": m,
        "placebo_kind": pkind,
        "placebo_shift": None if placebo is None else len(placebo) - len(rep),
        "dist_final": final - (re_ - 1),  # tokens from the span's last token to the answer position
        "dist_final_placebo": None if placebo is None else final - (align["placebo"][1] - 1),
        "variants": var,
        "pos": pos,
        "same": same,
        "align": align,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q38", choices=list(MODELS))
    ap.add_argument("--n-train", type=int, default=0, help="0 = all single-span train pairs")
    ap.add_argument("--n-identical", type=int, default=200)
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    live, replay = answer_ids(model, Q[QID])
    rng = random.Random(f"e5-{slug}")
    out, stats = [], Counter()
    for split in ("train", "test"):
        rows = read_jsonl(DATA / f"e2_convs_{slug}_{split}.jsonl.gz")
        div = [r for r in rows if r["divergent"]]
        keep = [r for r in div if len(r["spans"]) == 1 and r["spans"][0]["region"] == "answer"]
        if split == "train" and a.n_train:
            keep = rng.sample(keep, a.n_train)
        stats[f"{split}_divergent"], stats[f"{split}_single_span"] = len(div), len(keep)
        for r in keep:
            item = build(model, r, rng)
            for v in ("placebo", "split", "char"):
                stats[f"{split}_{v}"] += item["variants"][v] is not None
            stats[f"{split}_placebo_{item['placebo_kind']}"] += 1
            out.append(item)
        if (
            split == "test"
        ):  # identical conversations: the same ids twice must give identical numbers
            ident = [r for r in rows if not r["divergent"]]
            for r in rng.sample(ident, a.n_identical):
                nat, rep = pair_ids(r["conv"], Q[QID], model)
                assert nat == rep
                out.append({"id": r["id"], "split": split, "kind": "identical", "ids": rep})
    OUT.mkdir(parents=True, exist_ok=True)
    head = {"kind": "header", "model": model, "question": QID, "cand_ids": [replay, live], "cand": ["Yes (replay)", "No (live)"], "positions": POSITIONS, "variants": VARIANTS, "ks": KS, "stats": dict(stats)}  # fmt: skip
    with gzip.open(OUT / f"inputs_{slug}.jsonl.gz", "wt") as f:
        for row in [head, *out]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(head["stats"], indent=1))


if __name__ == "__main__":
    main()
