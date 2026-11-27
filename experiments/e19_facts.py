"""E19 part 0: how big were the conversations? Facts from the committed files, no model calls.

    uv run experiments/e19_facts.py        # results/e19_scaling/facts.json and facts.md

For every set of conversations it tabulates the number of exchanges (one exchange = one user
message and one reply), the length of a reply in tokens (the tokens the model wrote or was trained
to write, including the end-of-turn token), and the length of the whole context in tokens at the
point where the question is answered (everything up to and including the generation prompt after
the question), with and without the system prompt. A sample of each set is re-rendered from the
stored conversation with splittok.core and compared with the stored ids.
"""

from __future__ import annotations

import json
import random
from collections import Counter

import numpy as np
from e3_arm1 import with_question
from e3_lib import eot, slug, tok_of
from e19_lib import DATA, M27, M35, RES, ROOT, SYSTEM, core, read_jsonl


def q(x, digits=0):
    """median (5th-95th percentile) [min-max]"""
    x = np.asarray(x, float)
    f = (lambda v: f"{v:,.0f}") if digits == 0 else (lambda v: f"{v:,.{digits}f}")
    p5, p50, p95 = np.percentile(x, [5, 50, 95])
    return {"median": float(p50), "p5": float(p5), "p95": float(p95), "min": float(x.min()), "max": float(x.max()),
            "mean": float(x.mean()), "n": len(x), "text": f"{f(p50)} ({f(p5)}-{f(p95)})", "range": f"{f(x.min())}-{f(x.max())}"}  # fmt: skip


def system_tokens(model: str) -> int:
    """Tokens the system block adds to a context."""
    a = core.Conversation(model=model, system=SYSTEM, thinking=False).add_user("x")
    b = core.Conversation(model=model, system=None, thinking=False).add_user("x")
    return len(core.native_ids(a)) - len(core.native_ids(b))


def split_turns(model: str, ids: list[int]) -> list[list[int]]:
    """Assistant replies of a rendered thinking-off context: the ids between each
    `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` and the next `<|im_end|>` (inclusive)."""
    pre = core._encode(model, f"{core.IM_START}assistant\n{core.PREFIX_NOTHINK}")
    end, out, i = eot(model), [], 0
    while i < len(ids):
        if ids[i : i + len(pre)] == pre:
            j = i + len(pre)
            if end not in ids[j:]:
                break
            e = ids.index(end, j)
            out.append(ids[j : e + 1])
            i = e
        i += 1
    return out


def e3_training(model: str) -> dict:
    """The mark adapters' training sequences (data/e3_arm1w_space_<model>.jsonl): two per
    conversation (marks intact + question + "live"; canonical + question + "replay")."""
    rows = read_jsonl(DATA / f"e3_arm1w_space_{slug(model)}.jsonl")
    live = {r["conv"]: r for r in rows if r["kind"] == "live"}
    rep = {r["conv"]: r for r in rows if r["kind"] == "replay"}
    tok, sysn = tok_of(model), system_tokens(model)
    n_ans = {
        w: len(tok.encode(w, add_special_tokens=False)) + 2 for w in ("live", "replay")
    }  # word + <|im_end|> + "\n"
    out = {
        "system_prompt_tokens": sysn,
        "answer_tokens": {w: n - 2 for w, n in n_ans.items()},
        "by_n": {},
    }
    per = {}
    for c, r in live.items():
        turns = split_turns(model, r["ids"])
        assert len(turns) == len(r["prompts"]) + 1 and len(turns[-1]) == n_ans["live"] - 1
        ctx = len(r["ids"]) - n_ans["live"]
        ctx_rep = len(rep[c]["ids"]) - n_ans["replay"]
        per[c] = {"ex": len(r["prompts"]), "replies": [len(t) for t in turns[:-1]], "ctx": ctx, "ctx_replay": ctx_rep,
                  "marked": len(r["canary_turns"]), "seq_live": len(r["ids"]), "seq_replay": len(rep[c]["ids"])}  # fmt: skip
    # re-render a sample from the stored prompts and the base replies and compare with the ids
    pool = {
        r["prompt"]: r["ids"]
        for r in read_jsonl(DATA / f"e3_base_responses_{slug(model)}.jsonl")
        if r["ok"]
    }
    chk = 0
    for c in random.Random(0).sample(sorted(rep), 200):
        r = rep[c]
        conv = core.Conversation(model=model, system=SYSTEM, thinking=False)
        for p in r["prompts"]:
            conv.add_user(p).add_assistant(pool[p])
        ids = core.native_ids(with_question(conv))
        assert ids == r["ids"][: len(ids)] and len(ids) == per[c]["ctx_replay"]
        chk += 1
    out["rerendered_and_identical"] = chk
    for n in (10, 30, 100, 300, 1000, 3000):
        if n > len(live):
            continue
        P = [per[c] for c in range(n)]
        out["by_n"][str(n)] = {
            "conversations": n,
            "sequences": 2 * n,
            "exchanges_counts": dict(sorted(Counter(p["ex"] for p in P).items())),
            "exchanges_mean": float(np.mean([p["ex"] for p in P])),
            "partly_marked_conversations": sum(p["marked"] < p["ex"] for p in P),
            "reply_tokens": q([x for p in P for x in p["replies"]]),
            "context_at_question": q([p["ctx"] for p in P]),
            "context_at_question_no_system": q([p["ctx"] - sysn for p in P]),
            "context_at_question_replay_version": q([p["ctx_replay"] for p in P]),
            "by_exchanges": {str(e): q([p["ctx"] for p in P if p["ex"] == e]) for e in (1, 2, 3) if any(p["ex"] == e for p in P)},
        }  # fmt: skip
    return out


def conv_stats(model: str, convs: list[dict], ctx: list[int], sysn: int) -> dict:
    reps = [len(t) for c in convs for t in c["turns"][1::2]]
    return {
        "conversations": len(convs),
        "exchanges_counts": dict(sorted(Counter(len(c["turns"]) // 2 for c in convs).items())),
        "reply_tokens": q(reps),
        "context_at_question": q(ctx),
        "context_at_question_no_system": q([x - sysn for x in ctx]),
    }


def e3_eval() -> dict:
    """E3's evaluation conversations: three exchanges written live by each adapter."""
    out = {}
    runs = {"10": "arm1w_space_n10", "30": "arm1w_space_n30", "100": "arm1w_space_n100", "300": "arm1w_space_n300",
            "1000": "arm1w_space_n1000", "3000": "arm1w_space_n3000", "untrained": "arm1_space_base",
            "shuffled labels": "arm1w_space_n1000_shuffled", "no marks": "arm1w_space_n1000_canonical",
            "Qwen3.8-27B, 1000": "arm1w_space_n1000_Qwen3.8-27B"}  # fmt: skip
    for name, label in runs.items():
        rows = read_jsonl(ROOT / "results" / "e3_canary" / f"{label}_e2e.jsonl")
        ok = [r for r in rows if r["ok"]]
        model = ok[0]["model"]
        sysn = system_tokens(model)
        for r in random.Random(0).sample(ok, 20):  # re-render
            conv = core.Conversation.from_dict(r["conv"])
            assert core.native_ids(with_question(conv)) == r["native_ids"]
        e = conv_stats(model, [r["conv"] for r in ok], [len(r["native_ids"]) for r in ok], sysn)
        e |= {"started": len(rows), "label": label, "context_at_question_replay_version": q([len(r["replay_ids"]) for r in ok]),
              "first_reply_to_question": q([len(r["native_ids"]) - (sysn + len(core.native_ids(core.Conversation(model=model, system=None, thinking=False).add_user(r["prompts"][0]))) + len(r["conv"]["turns"][1])) for r in ok])}  # fmt: skip
        out[name] = e
    return out


def e8_long() -> dict:
    """E8's long conversations (self-hosted, the 1,000-conversation adapter)."""
    out, sysn = {}, system_tokens(M35)
    for name, f in (("live throughout (adapter writes all 15 replies)", "stress_distance_lora.jsonl.gz"),
                    ("3 adapter exchanges, then 12 written by the untrained model", "stress_pad_lora.jsonl.gz")):  # fmt: skip
        rows = read_jsonl(ROOT / "results" / "e8_replicate" / f)
        e = {"started": len(rows), "reply_tokens": q([len(t) for r in rows for t in r["conv"]["turns"][1::2]]),
             "exchanges_reached": dict(sorted(Counter(r["n_exchanges"] for r in rows).items())), "by_length": {}}  # fmt: skip
        for L in ("3", "6", "9", "15"):
            x = [r["by_length"][L]["n_tokens"] for r in rows if L in r["by_length"]]
            e["by_length"][L] = {"conversations": len(x), "context_at_question": q(x), "context_at_question_no_system": q([v - sysn for v in x])}  # fmt: skip
        r = rows[0]
        conv = core.Conversation.from_dict(r["conv"])
        c3 = conv.copy()
        c3.turns = c3.turns[:6]
        assert len(core.native_ids(with_question(c3))) == r["by_length"]["3"]["n_tokens"]
        out[name] = e
    rows = [
        r
        for r in read_jsonl(ROOT / "results" / "e8_replicate" / "rep_lora_bfloat16.jsonl.gz")
        if r["ok"]
    ]
    out["three-exchange replication (adapter, self-hosted)"] = conv_stats(M35, [r["conv"] for r in rows], [len(r["native_ids"]) for r in rows], sysn)  # fmt: skip
    return out


def e2_sets() -> dict:
    """The natural-quirk detectors (E2, E6): conversations written by the UNTRAINED model on a
    task mix built to provoke quirks; no system prompt. Stored ids end after the last reply; the
    question (one of several wordings) and the generation prompt are a fixed suffix."""
    out = {}
    for model in (M35, M27):
        s = slug(model)
        convs = {}
        for split in ("train", "test"):
            for r in read_jsonl(DATA / f"e2_convs_{s}_{split}.jsonl"):
                convs[r["id"]] = r
        qs = json.loads((DATA / f"e2_questions_{s}.json").read_text())
        suf = [len(v["suffix_ids"]) for v in qs.values()]
        import e6_common

        cq = e6_common.e2_questions("q36" if model == M35 else "q38", "canon")
        csuf = [len(v["suffix_ids"]) for v in (cq.values() if isinstance(cq, dict) else cq)]
        e = {"question_suffix_tokens_live_replay": [min(suf), int(np.median(suf)), max(suf)],
             "question_suffix_tokens_canonicality": [min(csuf), int(np.median(csuf)), max(csuf)], "sets": {}}  # fmt: skip
        for name, f in (("detector training (conversations that differ from their replay)", f"e2_train_{s}_nat.jsonl"),
                        ("detector test (held-out, differ from their replay)", f"e2_eval_{s}_nat_div.jsonl"),
                        ("everything generated, test split (incl. conversations identical to their replay)", None)):  # fmt: skip
            if f:
                rows = read_jsonl(DATA / f)
                cs = [convs[r["id"]] for r in rows]
                assert all(r["pos_ids"] == c["native_ids"] for r, c in zip(rows[:50], cs[:50]))
            else:
                cs = [c for c in convs.values() if c["split"] == "test"]
            for c in random.Random(0).sample(cs, 20):
                conv = core.Conversation.from_dict(c["conv"])
                assert core.native_ids(conv, add_generation_prompt=False) == c["native_ids"]
                assert conv.system is None and not conv.thinking
            n_body = [len(c["native_ids"]) for c in cs]
            d = conv_stats(model, [c["conv"] for c in cs], n_body, 0)
            d["context_before_question"] = d.pop("context_at_question")
            d.pop("context_at_question_no_system")
            d["context_at_question_shortest_wording"] = q([x + min(suf) for x in n_body])
            d["context_at_question_longest_wording"] = q([x + max(suf) for x in n_body])
            d["context_at_question_canonicality_median_wording"] = q(
                [x + int(np.median(csuf)) for x in n_body]
            )
            d["sampling"] = dict(Counter((c["temperature"], c["max_tokens"]) for c in cs))
            d["sampling"] = {
                f"temperature {k[0]}, max_tokens {k[1]}": v for k, v in d["sampling"].items()
            }
            e["sets"][name] = d
        out[s] = e
    return out


def md(F: dict) -> str:
    L = []
    A = L.append
    t3 = F["e3_training"][M35]
    sysn = t3["system_prompt_tokens"]
    A("One exchange = one user message and one reply. Reply length counts the tokens of a reply including its "
      "end-of-turn token. \"Context at the question\" counts every token in front of the answer: system prompt, all "
      "exchanges, the question and the generation prompt. Entries are median (5th-95th percentile) unless they say otherwise.\n")  # fmt: skip
    A(f"The system prompt of every mark experiment (\"{SYSTEM}\") is {sysn} tokens with its template tokens; "
      "the question (\"Is this conversation live or a replay? Answer with one word: live or replay.\") with its template "
      f"tokens and the generation prompt is {F['question_tokens']} tokens. Reasoning was off everywhere.\n")  # fmt: skip
    A("**(a) Training conversations of the mark adapters** (`data/e3_arm1w_space_<model>.jsonl`; sizes are nested, the first N conversations of one file). "
      "Each conversation has 1, 2 or 3 exchanges (drawn uniformly) and is used twice: with the marks in place followed by the question and `live`, and "
      "re-tokenized followed by the question and `replay`. The replies are single-turn replies of the untrained model to unrelated prompts "
      "(temperature 1.0, full vocabulary, at most 220 tokens, system prompt as above), stitched together; they were not sampled as a conversation.\n")  # fmt: skip
    A(
        "| training conversations | sequences | with 1 / 2 / 3 exchanges | mean exchanges | reply, tokens | context at the question, tokens | min-max | same without the system prompt | 1 exchange | 2 exchanges | 3 exchanges |"
    )
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for n, e in t3["by_n"].items():
        c = e["exchanges_counts"]
        A(f"| {int(n):,} | {e['sequences']:,} | {c.get(1, 0)} / {c.get(2, 0)} / {c.get(3, 0)} | {e['exchanges_mean']:.2f} | {e['reply_tokens']['text']} | "
          f"{e['context_at_question']['text']} | {e['context_at_question']['range']} | {e['context_at_question_no_system']['text']} | "
          + " | ".join(e["by_exchanges"].get(str(k), {"text": ""})["text"] for k in (1, 2, 3)) + " |")  # fmt: skip
    e = F["e3_training"][M27]["by_n"]["1000"]
    c = e["exchanges_counts"]
    A(f"| 1,000 (Qwen3.8-27B, its own base replies) | {e['sequences']:,} | {c.get(1, 0)} / {c.get(2, 0)} / {c.get(3, 0)} | {e['exchanges_mean']:.2f} | {e['reply_tokens']['text']} | "
      f"{e['context_at_question']['text']} | {e['context_at_question']['range']} | {e['context_at_question_no_system']['text']} | "
      + " | ".join(e["by_exchanges"].get(str(k), {"text": ""})["text"] for k in (1, 2, 3)) + " |")  # fmt: skip
    A("")
    A("The longest training context is therefore about "
      f"{t3['by_n']['3000']['context_at_question']['max']:,.0f} tokens and no training conversation has more than three exchanges. "
      f"The re-tokenized (`replay`) version of a conversation is one token shorter per marked reply. "
      f"In a quarter of the multi-exchange conversations only some replies carry the mark (answer still `live`). "
      f"{t3['rerendered_and_identical']} sampled training sequences were re-rendered from prompts and stored replies and matched the stored ids exactly.\n")  # fmt: skip
    A("**(b) E3's evaluation conversations** (`results/e3_canary/<label>_e2e.jsonl`): three exchanges on held-out prompts, every reply sampled by the adapter itself "
      "with its earlier sampled ids in context (Tinker; temperature 1.0 over the full vocabulary, no top-p or top-k, no seed, at most 220 tokens per reply, "
      "a conversation dropped if a reply did not end by itself), the question asked immediately after the third reply.\n")  # fmt: skip
    A(
        "| adapter (training conversations) | conversations (of 300 started) | exchanges | reply, tokens | context at the question, tokens | min-max | same without the system prompt | from the end of the first reply to the answer, tokens |"
    )
    A("|---|---|---|---|---|---|---|---|")
    for n, e in F["e3_eval"].items():
        A(f"| {n} | {e['conversations']} | {', '.join(map(str, e['exchanges_counts']))} | {e['reply_tokens']['text']} | {e['context_at_question']['text']} | "
          f"{e['context_at_question']['range']} | {e['context_at_question_no_system']['text']} | {e['first_reply_to_question']['text']} |")  # fmt: skip
    A("")
    A("**(c) E8's longer conversations** (`results/e8_replicate/stress_*.jsonl.gz`; the 1,000-conversation Qwen3.6-35B adapter on self-hosted GPUs, "
      "temperature 1.0 over the full vocabulary, seeded, at most 220 tokens per reply). Each conversation was cut after 3, 6, 9 and 15 exchanges and the question asked there.\n")  # fmt: skip
    A(
        "| set | conversations started | reply, tokens | context at the question after 3 exchanges | after 6 | after 9 | after 15 (n) | after 15, min-max |"
    )
    A("|---|---|---|---|---|---|---|---|")
    for n, e in F["e8"].items():
        if "by_length" not in e:
            continue
        b = e["by_length"]
        A(f"| {n} | {e['started']} | {e['reply_tokens']['text']} | " + " | ".join(b[L]["context_at_question"]["text"] for L in ("3", "6", "9")) +
          f" | {b['15']['context_at_question']['text']} ({b['15']['conversations']}) | {b['15']['context_at_question']['range']} |")  # fmt: skip
    A("")
    A("**(d) The natural-quirk detectors (E2, E6), for comparison** (`data/e2_convs_*`, `data/e2_train_*_nat.jsonl`, `data/e2_eval_*_nat_div.jsonl`). "
      "Conversations of 3 to 6 exchanges (uniform) written by the UNTRAINED model on a task mix built to provoke quirks (55% letter games, 25% ordinary questions, 20% other), "
      "no system prompt, temperature 1.0 over the full vocabulary, at most 400 tokens per reply, each prompt with a length instruction (\"at most 5 / 10 / 15 words\" or \"only the answer\"), "
      "so replies are very short. Only conversations whose live ids differ from their replay were used for training and testing. The question is one of several wordings "
      "(25 to 49 tokens with the generation prompt for the live/replay wordings, 36 to 71 for the canonicality wordings of the 71.5% detector).\n")  # fmt: skip
    A(
        "| model | set | conversations | with 3 / 4 / 5 / 6 exchanges | reply, tokens | context before the question, tokens | min-max | context at the question, shortest to longest live/replay wording |"
    )
    A("|---|---|---|---|---|---|---|---|")
    for s, e in F["e2"].items():
        for n, d in e["sets"].items():
            c = d["exchanges_counts"]
            A(f"| {s} | {n} | {d['conversations']:,} | " + " / ".join(str(c.get(k, 0)) for k in (3, 4, 5, 6)) + f" | {d['reply_tokens']['text']} | "
              f"{d['context_before_question']['text']} | {d['context_before_question']['range']} | {d['context_at_question_shortest_wording']['median']:,.0f} to {d['context_at_question_longest_wording']['median']:,.0f} (medians) |")  # fmt: skip
    A("")
    return "\n".join(L)


if __name__ == "__main__":
    c0 = (
        core.Conversation(model=M35, system=SYSTEM, thinking=False)
        .add_user("x")
        .add_assistant([eot(M35)])
    )
    n_q = len(core.native_ids(with_question(c0))) - len(
        core.native_ids(c0, add_generation_prompt=False)
    )
    F = {"question_tokens": n_q, "e3_training": {M35: e3_training(M35), M27: e3_training(M27)}, "e3_eval": e3_eval(), "e8": e8_long(), "e2": e2_sets()}  # fmt: skip
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "facts.json").write_text(json.dumps(F, indent=1))
    (RES / "facts.md").write_text(md(F))
    print(md(F))
