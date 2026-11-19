"""Independent audit of the E13 TRAINING DATA (question A).

    uv run --with openai-harmony experiments/e13_audit_data.py

For every model x arm it re-derives, from the source responses (data/e9_base_<model>.jsonl) and
the official templates, what each training sequence should be, and compares token by token.
Writes results/e13_retrain/independent_audit/data_audit.json and data_examples.md.
"""

from __future__ import annotations

import collections
import json
import re

import numpy as np
from e13_audit_common import (
    ARMS,
    DATA,
    HARMONY,
    HF,
    NAME,
    OUT,
    SYSTEM,
    added,
    byte_table,
    check_byte_table,
    dec,
    enc_text,
    kind,
    parse_turn,
    piece,
    pieces,
    read_jsonl,
    region_stats,
    render_full,
    render_prompt,
    sid,
)

CAP = {True: 3000, False: 500}  # max new tokens when the source responses were sampled (E9)


def pct(v, q=(0, 10, 50, 90, 100)):
    return [int(x) for x in np.percentile(v, q)] if len(v) else []


def audit(key: str, arm: str, base: dict, examples: list[str]) -> dict:
    think, mode = ARMS[arm]
    rows = read_jsonl(DATA / f"e13_train_{NAME[key]}_{arm}_n1000.jsonl.gz")
    A, h = added(key), key in HARMONY
    eot = sid(key, "<|return|>" if h else "<|im_end|>")
    c = collections.Counter()
    w_by_class = collections.Counter()  # (auditor's class, weight) -> tokens
    exc_multi, exc_sub_chars = collections.Counter(), collections.Counter()
    ans_tot = collections.Counter()
    r_tok, r_chr, a_chr, src_len, seq_len = [], [], [], [], []
    seqs_seen, prompts_seen = set(), set()
    for row in rows:
        ids = row["ids"]
        lab = [x for name, w, k in row["rle"] for x in [name] * k]
        wts = [x for name, w, k in row["rle"] for x in [w] * k]
        c["rows"] += 1
        c["rle_covers_sequence"] += len(lab) == len(ids)
        seq_len.append(len(ids))
        seqs_seen.add(tuple(ids))
        prompts_seen.add(row["prompt"])
        src = base[(row["i"], think)]
        S = src["ids"]
        c["source_same_prompt"] += src["prompt"] == row["prompt"]
        c["source_system_text_ok"] += src["system"] == SYSTEM
        c["source_stop_reason_stop"] += src["stop_reason"] == "stop"
        c["source_below_token_cap"] += len(S) < CAP[think]
        src_len.append(len(S))

        # 1. the prompt, rendered independently with the official template
        P = render_prompt(
            key, row["prompt"], think
        )  # Qwen think: ..<think>\n ; nothink: empty block
        c["official_prompt_is_prefix"] += ids[: len(P)] == P
        head = len(P) if h else len(P) - (2 if think else 4)  # up to the assistant header
        rest = ids[len(P) :]

        # 2. what should follow, from the SOURCE sampled turn, with the auditor's own boundaries
        p = parse_turn(key, S, src["stop_reason"], think=think)
        c["source_wellformed_strict"] += p["wf_strict"]
        if think:
            # auditor's own boundaries in the SOURCE turn: the canonical formatting tokens
            if h:
                open_ = enc_text(key, "<|channel|>analysis<|message|>")
                switch = enc_text(key, "<|end|><|start|>assistant<|channel|>final<|message|>")
                at = [j for j in range(len(S) - 5) if S[j : j + 6] == switch]
                ok_fmt = S[:3] == open_ and len(at) == 1
                r_lo, r_hi = 3, at[0] if at else len(S)
                a_lo = r_hi + 6
            else:
                close = sid(key, "</think>")
                k = S.index(close) if close in S else len(S)
                want_close = enc_text(key, "\n") + [close] + enc_text(key, "\n\n")
                ok_fmt = S[k - 1 : k + 2] == want_close and S.count(close) == 1
                r_lo, r_hi, a_lo = 0, k - 1, k + 2
            c["source_formatting_tokens_canonical"] += ok_fmt
            # everything the model sampled before the answer (reasoning AND formatting) must be
            # in the training sequence token for token; only the answer may be re-segmented
            c["reasoning_and_formatting_tokens_identical_to_sampled"] += rest[:a_lo] == S[:a_lo]
            exp_ans_txt = dec(key, S[a_lo:-1])
            got_ans = rest[a_lo:-1]
            r_ids = S[r_lo:r_hi]
            r_tok.append(len(r_ids))
            r_chr.append(len(dec(key, r_ids)))
            c["reasoning_nonblank"] += bool(dec(key, r_ids).strip())
            c["reasoning_has_special_token"] += any(t in A for t in r_ids)
            c["reasoning_text_has_outer_whitespace"] += dec(key, r_ids) != dec(key, r_ids).strip()
            # auditor's classes of the positions after the assistant header
            cls = (
                ["prompt"] * head
                + ["fmt"] * (3 if h else 2)  # harmony: analysis header; Qwen: <think> \n
                + ["reasoning"] * (r_hi - r_lo)
                + ["fmt"] * (a_lo - r_hi)
                + ["answer"] * len(got_ans)
                + ["fmt_eot"]
            )
            reason_txt = dec(key, r_ids)
        else:
            exp_ans_txt = dec(key, S[:-1])
            if h:  # A2 harmony: 9 formatting ids (empty analysis message + final header)
                empty = render_full(key, row["prompt"], "", "X")[len(P) :][:9]
                c["empty_block_is_official_render_of_empty_analysis"] += rest[:9] == empty
                got_ans = rest[9:-1]
                cls = ["prompt"] * head + ["fmt"] * 9 + ["answer"] * len(got_ans) + ["fmt_eot"]
            else:  # A2 Qwen: the 4 ids are inside the official thinking-off prompt P
                c["empty_block_is_official_thinking_off_prompt"] += ids[head : len(P)] == P[head:]
                got_ans = rest[:-1]
                cls = ["prompt"] * head + ["fmt"] * 4 + ["answer"] * len(got_ans) + ["fmt_eot"]
            reason_txt = "" if h else None
        c["class_covers_sequence"] += len(cls) == len(ids)
        c["answer_text_identical_to_sampled"] += dec(key, got_ans) == exp_ans_txt
        c["eot_present"] += ids[-1] == eot and S[-1] == eot
        c["eot_weight_1"] += wts[-1] == 1.0
        a_chr.append(len(exp_ans_txt))

        # 3. loss weights against the specification
        want = [0.0 if x in ("prompt", "reasoning") else 1.0 for x in cls]
        c["weights_match_specification"] += want == wts
        for x, w in zip(cls, wts):
            w_by_class[f"{x} w={w:g}"] += 1
        # formatting tokens: never split. Every special id that the official render has must be
        # here as that single id, and no formatting text may be spread over character tokens
        fmt_ids = [t for t, x in zip(ids, cls) if x in ("fmt", "fmt_eot")]
        c["fmt_tokens_total"] += len(fmt_ids)
        c["fmt_tokens_special"] += sum(t in A for t in fmt_ids)
        # 4. official rendering of the WHOLE conversation from text (canonical twin)
        twin = render_full(key, row["prompt"], reason_txt if think or h else None, exp_ans_txt)
        mine = ids[: len(ids) - 1 - len(got_ans)] + enc_text(key, exp_ans_txt) + [ids[-1]]
        c["canonical_twin_equals_official_full_render"] += twin == mine
        if twin != mine and c["twin_mismatch_shown"] < 3:
            c["twin_mismatch_shown"] += 1
            k = next((j for j, (x, y) in enumerate(zip(twin, mine)) if x != y), min(len(twin), len(mine)))  # fmt: skip
            examples.append(f"- twin mismatch {key} {arm} i={row['i']} at token {k}: official `{pieces(key, twin[k - 3 : k + 6])}` vs training `{pieces(key, mine[k - 3 : k + 6])}`")  # fmt: skip

        # 5. the answer region
        if mode == "canon":
            c["answer_is_canonical_tokenization"] += got_ans == enc_text(key, exp_ans_txt)
        st = region_stats(key, got_ans)
        for k2 in ("n_tok", "n_single", "n_sub", "n_multi", "n_letters", "n_letters_single", "n_w2", "n_w2_split", "n_char"):  # fmt: skip
            ans_tot[k2] += st[k2]
        c["answer_has_special_token"] += any(t in A for t in got_ans)
        c["answer_rows_fully_single_or_sub"] += st["n_multi"] == 0
        if mode == "char":
            sub_run = b""
            for t in got_ans:
                k3 = kind(key, t)
                if k3 == "multi":
                    exc_multi[piece(key, t)] += 1
                if k3 == "sub":
                    sub_run += byte_table(key)[t]
                    try:
                        exc_sub_chars[sub_run.decode("utf-8")] += 1
                        sub_run = b""
                    except UnicodeDecodeError:
                        pass
    n = len(rows)
    out = {
        "n_rows": n,
        "n_unique_i": len({r["i"] for r in rows}),
        "n_unique_prompts": len(prompts_seen),
        "n_unique_sequences": len(seqs_seen),
        "checks_passed_of_n": {k: v for k, v in sorted(c.items())},
        "tokens_by_auditor_class_and_weight": dict(sorted(w_by_class.items())),
        "answer_tokens": dict(ans_tot),
        "answer_single_char_token_share": ans_tot["n_single"] / max(1, ans_tot["n_tok"]),
        "answer_sub_char_token_share": ans_tot["n_sub"] / max(1, ans_tot["n_tok"]),
        "answer_multi_char_token_share": ans_tot["n_multi"] / max(1, ans_tot["n_tok"]),
        "answer_letter_rate": ans_tot["n_letters_single"] / max(1, ans_tot["n_letters"]),
        "answer_word2_rate": ans_tot["n_w2_split"] / max(1, ans_tot["n_w2"]),
        "answer_multi_char_exceptions_top": exc_multi.most_common(15),
        "answer_chars_written_as_byte_pieces_top": exc_sub_chars.most_common(15),
        "answer_chars_pct_0_10_50_90_100": pct(a_chr),
        "source_turn_tokens_pct_0_10_50_90_100": pct(src_len),
        "sequence_tokens_pct_0_10_50_90_100": pct(seq_len),
        "reasoning_tokens_pct_0_10_50_90_100": pct(r_tok),
        "reasoning_chars_pct_0_10_50_90_100": pct(r_chr),
        "i_list": [r["i"] for r in rows],
    }
    # one token-level example
    row = rows[7]
    segs, j = [], 0
    for name, w, k in row["rle"]:
        seg = row["ids"][j : j + k]
        show = pieces(key, seg) if k <= 60 else pieces(key, seg[:25]) + " ... " + pieces(key, seg[-25:])  # fmt: skip
        segs.append(f"  - `{name}` weight {w:g}, {k} tokens: `{show}`")
        j += k
    examples.append(f"\n### {HF[key]} {arm}, training row i={row['i']} (auditor's decode)\n\n" + "\n".join(segs))  # fmt: skip
    return out


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res, examples = {}, []
    evalp = read_jsonl(DATA / "e9_eval_prompts.jsonl")
    ev_exact, ev_norm = {r["prompt"] for r in evalp}, {norm(r["prompt"]) for r in evalp}
    ev_sets = [(r["pid"], set(norm(r["prompt"]).split())) for r in evalp]
    for key in HF:
        bad = check_byte_table(key)
        raw = read_jsonl(DATA / f"e9_base_{NAME[key]}.jsonl")
        base = {}
        for r in raw:
            assert (r["i"], r["think"]) not in base, "duplicate source row"
            base[(r["i"], r["think"])] = r
        res[key] = {"byte_table_disagreements": bad, "source_rows": len(raw), "arms": {}}
        src_cnt = collections.Counter((r["think"], r["ok"], r["stop_reason"]) for r in raw)
        res[key]["source_counts_think_ok_stop"] = {str(k): v for k, v in src_cnt.items()}
        for arm in ARMS:
            res[key]["arms"][arm] = a = audit(key, arm, base, examples)
            tr = read_jsonl(DATA / f"e13_train_{NAME[key]}_{arm}_n1000.jsonl.gz")
            prompts = [r["prompt"] for r in tr]
            a["train_prompts_in_eval_exact"] = sum(p in ev_exact for p in prompts)
            a["train_prompts_in_eval_normalized"] = sum(norm(p) in ev_norm for p in prompts)
            near = []
            for p in prompts:
                s = set(norm(p).split())
                for pid, e in ev_sets:
                    j = len(s & e) / max(1, len(s | e))
                    if j >= 0.8:
                        near.append((round(j, 2), p, pid))
            a["train_prompts_near_duplicate_of_eval_jaccard>=0.8"] = len(near)
            a["near_duplicate_examples"] = sorted(near, reverse=True)[:5]
            # which usable source rows were skipped before the 1,000th taken (selection)
            think = ARMS[arm][0]
            taken = set(a["i_list"])
            lo_i, hi_i = min(taken), max(taken)
            cand = [r for r in raw if r["think"] == think and lo_i <= r["i"] <= hi_i]
            a["source_rows_in_i_range"] = len(cand)
            a["source_rows_in_range_not_taken"] = sum(r["i"] not in taken for r in cand)
            a["not_taken_by_ok_stop"] = {
                str(k): v
                for k, v in collections.Counter(
                    (r["ok"], r["stop_reason"]) for r in cand if r["i"] not in taken
                ).items()
            }
            print(key, arm, json.dumps({k: v for k, v in a.items() if k not in ("i_list",)})[:1500], flush=True)  # fmt: skip
        ar = res[key]["arms"]
        res[key]["A2_and_DA2_same_rows_same_order"] = ar["A2"]["i_list"] == ar["DA2"]["i_list"]
        res[key]["B2_and_DB2_same_rows_same_order"] = ar["B2"]["i_list"] == ar["DB2"]["i_list"]
        res[key]["A2_and_B2_shared_prompts"] = len(
            set(ar["A2"]["i_list"]) & set(ar["B2"]["i_list"])
        )
        for arm in ARMS:
            del ar[arm]["i_list"]
    (OUT / "data_audit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    (OUT / "data_examples.md").write_text(
        "# Training sequences, decoded by the auditor\n\nEach region as the training file labels it, "
        "with its loss weight; token pieces separated by `|`.\n" + "\n".join(examples) + "\n"
    )


if __name__ == "__main__":
    main()
