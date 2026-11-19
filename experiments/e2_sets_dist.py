"""E2 distance sets (tokenizer only): the same natural divergent conversations, shortened so
that the question comes sooner after the divergent tokens.
  trunc   the conversation cut right after its LAST divergent assistant turn
  single  only that one exchange (user prompt + divergent assistant reply)
Rows are pairs as everywhere: pos_ids = native ids, neg_ids = strict replay, same string.

    uv run experiments/e2_sets_dist.py --model q36
-> data/e2_train_<model>_nat_{trunc,single}.jsonl, data/e2_eval_<model>_nat_{trunc,single}.jsonl
"""

import argparse

from e2_common import DATA, HELD_FAMILIES, MODELS, read_jsonl, write_jsonl

from splittok import retok
from splittok.core import Conversation, canonical_ids, decode, get_tokenizer, native_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36", choices=list(MODELS))
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    tok = get_tokenizer(model)
    for split, src, dst in (("train", f"e2_train_{slug}_nat", f"e2_train_{slug}_nat_"), ("test", f"e2_eval_{slug}_nat_div", f"e2_eval_{slug}_nat_")):  # fmt: skip
        keep = {r["id"] for r in read_jsonl(DATA / f"{src}.jsonl")}
        out = {"trunc": [], "single": []}
        for r in read_jsonl(DATA / f"e2_convs_{slug}_{split}.jsonl"):
            if r["id"] not in keep:
                continue
            last = max(r["divergent_turns"])  # index into conv.turns of the last divergent reply
            for kind, turns in (("trunc", r["conv"]["turns"][: last + 1]), ("single", r["conv"]["turns"][last - 1 : last + 1])):  # fmt: skip
                c = Conversation(model=model, turns=[t if isinstance(t, str) else list(t) for t in turns], thinking=False)  # fmt: skip
                nat = native_ids(c, add_generation_prompt=False)
                rep = canonical_ids(model, nat)
                assert decode(model, nat) == decode(model, rep) and nat != rep
                d = retok.diff_spans(tok, nat, rep)
                fams = [t["family"] for t in r["turn_meta"]][: (last + 1) // 2]
                div_fams = [fams[-1]] if kind == "single" else [r["turn_meta"][t // 2]["family"] for t in r["divergent_turns"]]  # fmt: skip
                meta = {
                    "n_tokens": len(nat),
                    "n_turns": len(turns) // 2,
                    "divergent": True,
                    "n_divergent_tokens": sum(len(s["a_ids"]) for s in d),
                    "token_count_diff": len(nat) - len(rep),
                    "dist_last_div_to_end": len(nat) - max(s["a"][1] for s in d),
                    "turns_after_last_div": 0,
                    "div_families": div_fams,
                    "div_held_out_family": all(x in HELD_FAMILIES for x in div_fams),
                    "div_seen_family": not any(x in HELD_FAMILIES for x in div_fams),
                    "spans": [[s["a_pieces"], s["b_pieces"]] for s in d],
                }
                out[kind].append({"id": r["id"], "set": f"nat_{kind}", "pos_ids": nat, "neg_ids": rep, "meta": meta})  # fmt: skip
        for kind, rows in out.items():
            write_jsonl(DATA / f"{dst}{kind}.jsonl", rows)
            dist = sorted(x["meta"]["dist_last_div_to_end"] for x in rows)
            print(split, kind, len(rows), "median tokens", sorted(x["meta"]["n_tokens"] for x in rows)[len(rows) // 2], "median distance to end", dist[len(dist) // 2])  # fmt: skip


if __name__ == "__main__":
    main()
