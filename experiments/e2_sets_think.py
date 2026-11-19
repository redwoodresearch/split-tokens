"""E2 reasoning-kept pair sets (tokenizer only) from the e0b agent's
data/natural_convs_think_<model>.jsonl: thinking ON in every assistant turn and the reasoning
kept in the history, so there are far more divergent tokens per conversation.
pos_ids = native ids, neg_ids = strict replay (same string). The question is asked with a
no-thinking generation prompt, so the usual question suffix applies (asserted).

Split: divergent conversations at random 70 / 30, then every test conversation in which a
DIVERGENT turn answers a user prompt that occurs anywhere in a train conversation is dropped
(asserted). Non-divergent turns may repeat train prompts: they are identical on both sides of a
pair. This is weaker than the main E2 split: items and task families are NOT held out.

    uv run experiments/e2_sets_think.py --model q38
-> data/e2_train_<model>_think.jsonl, data/e2_eval_<model>_think_test.jsonl
"""

import argparse
import json
import random

from e2_common import DATA, MODELS, QUESTIONS, write_jsonl

from splittok.core import Conversation, decode, native_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q38", choices=list(MODELS))
    ap.add_argument("--max-tokens", type=int, default=3000)
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    qs = json.loads((DATA / f"e2_questions_{slug}.json").read_text())
    rows, checked = [], 0
    with (DATA / f"natural_convs_think_{slug}.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if not r["divergent"] or len(r["native_ids"]) > a.max_tokens:
                continue
            assert decode(model, r["native_ids"]) == decode(model, r["replay_ids"])
            if (
                checked < 40
            ):  # the stored question suffix is what core renders for a no-thinking probe turn
                q = QUESTIONS[checked % len(QUESTIONS)]
                c = Conversation.from_dict(r["conv"]).copy().add_user(q.text)
                assert (
                    native_ids(c, enable_thinking=False)
                    == r["native_ids"] + qs[q.qid]["suffix_ids"]
                )
                checked += 1
            meta = {"mix": r["mix"], "temperature": r["temperature"], "n_tokens": len(r["native_ids"]), "n_divergent_tokens": r["n_divergent_tokens"], "token_count_diff": r["token_count_diff"], "div_think": r["div_think"], "div_answer": r["div_answer"], "dist_last_div_to_end": len(r["native_ids"]) - max(s["native_end"] for s in r["spans"]), "divergent": True, "spans": [[s["native_pieces"], s["replay_pieces"]] for s in r["spans"]], "prompts": [t["prompt"] for t in r["turn_meta"]], "div_prompts": [r["turn_meta"][t // 2]["prompt"] for t in r["divergent_turns"]]}  # fmt: skip
            rows.append({"id": r["id"], "set": "think", "pos_ids": r["native_ids"], "neg_ids": r["replay_ids"], "meta": meta})  # fmt: skip
    random.Random("e2-think-split").shuffle(rows)
    k = round(0.7 * len(rows))
    train, test = rows[:k], rows[k:]
    seen = {p for r in train for p in r["meta"]["prompts"]}
    test = [r for r in test if not seen & set(r["meta"]["div_prompts"])]
    assert not seen & {p for r in test for p in r["meta"]["div_prompts"]}
    words = {"".join(sp[0]).strip() for r in train for sp in r["meta"]["spans"]}
    for r in test:  # is any divergent piece of text also divergent somewhere in train?
        r["meta"]["div_text_in_train"] = any(
            "".join(sp[0]).strip() in words for sp in r["meta"]["spans"]
        )
    write_jsonl(DATA / f"e2_train_{slug}_think.jsonl", train)
    write_jsonl(DATA / f"e2_eval_{slug}_think_test.jsonl", test)
    med = lambda xs: sorted(xs)[len(xs) // 2]
    print("divergent kept", len(rows), "train", len(train), "test (divergent-turn prompts unseen)", len(test), "median tokens", med([r["meta"]["n_tokens"] for r in rows]), "median divergent tokens", med([r["meta"]["n_divergent_tokens"] for r in rows]), "test with a divergent text also divergent in train", sum(r["meta"]["div_text_in_train"] for r in test))  # fmt: skip


if __name__ == "__main__":
    main()
