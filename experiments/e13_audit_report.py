"""Independent audit of E13: builds the tables and decoded examples of the report.

    uv run --with openai-harmony experiments/e13_audit_report.py

Reads the JSON files the other e13_audit_* scripts wrote and the raw samples, and writes
results/e13_retrain/independent_audit/tables.md, examples.md and REPORT.md (the written part of
the report is in e13_audit_report_text.py; the examples are appended to it).
"""

from __future__ import annotations

import json
import math

import numpy as np
from e13_audit_common import DATA, E13, HF, OUT, ROOT, dec, parse_turn, pieces, read_jsonl
from e13_audit_outputs import gold_in

RAW13, RAW9 = E13 / "raw", ROOT / "results" / "e9_chartok" / "raw"
KEYS = ("q36", "g120", "g20", "q38")


def J(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def wilson(k: int, n: int) -> str:
    if not n:
        return "-"
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * p:.1f}% ({k}/{n}) [{100 * (c - h):.0f}, {100 * (c + h):.0f}]"


def pc(x, d=1) -> str:
    return "-" if x is None else f"{100 * x:.{d}f}%"


def boot(cell: str, reg: str, num: str, den: str, which: str = "wf") -> str:
    """Pooled rate with a 95% bootstrap interval over responses."""
    recs = read_jsonl(OUT / "responses" / f"{cell}.jsonl.gz")
    if which == "wf":
        recs = [r for r in recs if r["wf"] and not r["empty"]]
    elif which == "malformed":
        recs = [r for r in recs if not r["wf"]]
    a = np.array([r[reg][num] for r in recs], float)
    b = np.array([r[reg][den] for r in recs], float)
    if not len(a) or b.sum() == 0:
        return "-"
    idx = np.random.default_rng(0).integers(0, len(a), (2000, len(a)))
    v = a[idx].sum(1) / np.maximum(b[idx].sum(1), 1e-9)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f"{100 * a.sum() / b.sum():.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def tables() -> str:
    data, outs, reason, runs, tk, extra = (J(f) for f in ("data_audit.json", "outputs_audit.json", "reason_audit.json", "runs_audit.json", "tinker_audit.json", "extra_audit.json"))  # fmt: skip
    L = []
    # ---- A
    L += [
        "## Table A1. Training data, every file (1,000 sequences each): checks passed out of 1,000\n"
    ]
    L += ["| model | arm | official prompt is the prefix | reasoning + formatting tokens identical to the sampled turn | loss weights match the specification | end-of-turn token present, weight 1 | answer text identical to the sampled answer | answer tokens: single-character / byte pieces of one character / multi-character | answers that are garbage (ellipsis runs) | unique prompts / sequences | train prompts also in evaluation (exact / normalized / near) |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in KEYS:
        for arm, a in data[key]["arms"].items():
            c = a["checks_passed_of_n"]
            rf = c.get("reasoning_and_formatting_tokens_identical_to_sampled")
            rf = rf if rf is not None else c.get("empty_block_is_official_thinking_off_prompt", c.get("empty_block_is_official_render_of_empty_analysis"))  # fmt: skip
            j = extra["training_files"][f"{key}_{arm}"]["answers_with_junk_runs"]
            L.append(
                f"| {HF[key].split('/')[1]} | {arm} | {c['official_prompt_is_prefix']} | {rf} | {c['weights_match_specification']} | {min(c['eot_present'], c['eot_weight_1'])} | {c['answer_text_identical_to_sampled']} | {pc(a['answer_single_char_token_share'], 2)} / {pc(a['answer_sub_char_token_share'], 2)} / {pc(a['answer_multi_char_token_share'], 2)} | {'**' + str(j) + '**' if j > 5 else j} | {a['n_unique_prompts']} / {a['n_unique_sequences']} | {a['train_prompts_in_eval_exact']} / {a['train_prompts_in_eval_normalized']} / {a['train_prompts_near_duplicate_of_eval_jaccard>=0.8']} |"
            )
    L += ["\nFor arms A2/DA2 the second check column is: the empty reasoning block equals the official rendering (Qwen: the template's thinking-off prompt; gpt-oss: openai-harmony's rendering of an analysis message with empty content followed by the final header).\n"]  # fmt: skip
    L += ["## Table A2. Tokens by the auditor's own classification and their loss weight (totals over 1,000 sequences)\n", "| model | arm | prompt (weight 0) | formatting (weight 1) | end of turn (weight 1) | reasoning content (weight 0) | answer (weight 1) | any other combination |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in KEYS:
        for arm, a in data[key]["arms"].items():
            t = a["tokens_by_auditor_class_and_weight"]
            known = {"prompt w=0", "fmt w=1", "fmt_eot w=1", "reasoning w=0", "answer w=1"}
            other = sum(v for k, v in t.items() if k not in known)
            L.append(f"| {HF[key].split('/')[1]} | {arm} | {t.get('prompt w=0', 0):,} | {t.get('fmt w=1', 0):,} | {t.get('fmt_eot w=1', 0):,} | {t.get('reasoning w=0', 0):,} | {t.get('answer w=1', 0):,} | {other} |")  # fmt: skip
    L += ["\n## Table A3. Source responses of the B2/DB2 arms (the base model's own sampled reasoning)\n", "| model | source turn stopped by itself | below the 3,000-token sampling cap | reasoning non-blank | reasoning tokens (min / 10th / median / 90th / max) | reasoning characters (same) | share of the prompt's content words found in its own reasoning | same, reasoning paired with another prompt (null) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in KEYS:
        a, c = data[key]["arms"]["B2"], data[key]["arms"]["B2"]["checks_passed_of_n"]
        x = extra["training_files"][f"{key}_B2"]
        L.append(f"| {HF[key].split('/')[1]} | {c['source_stop_reason_stop']} | {c['source_below_token_cap']} | {c['reasoning_nonblank']} | {' / '.join(map(str, a['reasoning_tokens_pct_0_10_50_90_100']))} | {' / '.join(map(str, a['reasoning_chars_pct_0_10_50_90_100']))} | {pc(x['prompt_words_found_in_own_reasoning_mean'])} | {pc(x['prompt_words_found_in_other_reasoning_mean'])} |")  # fmt: skip
    L += ["\n## Table A4. How native is the trained empty reasoning block? Log-probability under the UNTOUCHED base model (25 A2 training prompts per model, fresh Tinker scoring)\n", "| model | form scored after the assistant header | mean total log-probability | implied probability | per-token means |", "|---|---|---|---|---|"]  # fmt: skip
    names = {"empty": "the trained empty block", "straight_to_final": "alternative: final-channel header with no analysis message", "thinking_on_open": "for comparison: the thinking-on opening `<think>` `\\n`"}  # fmt: skip
    for key in KEYS:
        for form, o in tk["empty_block_under_base"][key].items():
            L.append(f"| {HF[key].split('/')[1]} | {names[form]} | {o['mean_total_logprob']} | {math.exp(o['mean_total_logprob']):.1e} | {o['mean_logprob_per_position']} |")  # fmt: skip
    L += ["\nIn 3,400 reasoning-on samples per model of the untouched models (data/e9_base_*.jsonl), 0 have an empty reasoning block and every gpt-oss turn opens with the analysis header.\n"]  # fmt: skip
    # ---- B
    L += ["## Table B1. Training runs (every run: rank 32, learning rate 4e-4 with linear decay, 94 steps of 32 sequences, 1,000 sequences)\n", "| run | steps logged once each | batches equal the audited data file in the seed's order | server loss equals the region losses under the specified weights | loss at step 0: formatting / answer / reasoning (no gradient) | mean of last 10 steps: formatting / answer / end-of-turn token / reasoning | registered sampler path exists and is the run's only sampler checkpoint | evaluation cells sampled from it |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for label, c in runs.items():
        if label.startswith("_"):
            continue
        s0, l10 = c["nll_step0"], c["nll_last10"]
        cp = tk["checkpoints"]["e13_" + label]

        def f(d, k):
            return "-" if d.get(k) is None else f"{d[k]:.3f}"

        L.append(f"| {label} | {c['steps_distinct']}/94 | {c['batches_match_data_and_seed']}/94 | {c['server_loss_matches_weights']}/94 | {f(s0, 'fmt')} / {f(s0, 'answer')} / {f(s0, 'reasoning')} | {f(l10, 'fmt')} / {f(l10, 'answer')} / {f(l10, 'fmt_eot')} / {f(l10, 'reasoning')} | {'yes' if cp['registered_exists'] and cp['registered_is_last_sampler'] and cp['n_sampler_checkpoints'] == 1 else 'NO'} | {c['eval_cells_sampled_from_registered_path']}/{c['eval_cells']} |")  # fmt: skip
    # ---- C / E
    L += ["\n## Table C1. Sampled outputs, reasoning on, temperature 1.0, 600 held-out prompts: shape\n", "| cell | n | well-formed, text level (auditor) | well-formed, token-canonical (auditor) | trainer's count | of the well-formed: empty reasoning | hit the 8,000-token cap | delivered answers that are garbage |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    order = [f"{k}_{x}" for k in KEYS for x in ("base_T1.0", f"{k}_DB2_n1000_T1.0", f"{k}_B2_n1000_T1.0", f"{k}_B2_n1000_s1_T1.0", f"{k}_DA2_n1000_T1.0", f"{k}_A2_n1000_T1.0", f"{k}_A2_n1000_s1_T1.0")]  # fmt: skip
    order = [c for c in order if c in outs]
    for cell in order:
        s, x = outs[cell], extra["cells"].get(cell, {})
        L.append(f"| {cell} | {s['n']} | {wilson(s['wf'], s['n'])} | {wilson(s['wf_strict'], s['n'])} | {s['trainer_wf'] if s['trainer_wf'] is not None else '(E9 sample)'} | {s['wf_empty_reasoning']} | {s['cap']} | {x.get('junk_answers', '-')}/{x.get('delivered', '-')} |")  # fmt: skip
    L += ["\n## Table C2. Same cells: how much of the REASONING is written one character per token (pooled over responses; 95% bootstrap interval over responses)\n", "| cell | well-formed responses with reasoning: n | share of tokens that are single characters (trainer's measure) | share of LETTERS in single-character tokens | share of words of 2+ letters written entirely as single characters | ALL responses: letters | MALFORMED responses: n, letters | ANSWER, all responses: letters |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for cell in order:
        s = outs[cell]
        if s["sub_all"]["r"]["tokens"] == 0:
            L.append(f"| {cell} | 0 | no reasoning at all | - | - | - | {s['sub_malformed']['n']} | {pc(s['sub_all']['a']['letter_rate'])} |")  # fmt: skip
            continue
        L.append(f"| {cell} | {s['sub_wf']['n']} | {boot(cell, 'r', 'n_single', 'n_tok')} | {boot(cell, 'r', 'n_letters_single', 'n_letters')} | {boot(cell, 'r', 'n_w2_split', 'n_w2')} | {boot(cell, 'r', 'n_letters_single', 'n_letters', 'all')} | {s['sub_malformed']['n']}, {boot(cell, 'r', 'n_letters_single', 'n_letters', 'malformed')} | {pc(s['sub_all']['a']['letter_rate'])} |")  # fmt: skip
    # ---- D
    L += ["\n## Table D1. Reasoning content, reasoning on, temperature 1.0 (well-formed responses; 'ratio' = this response's reasoning length / the untouched model's on the same prompt, median)\n", "| cell | reasoning characters, 10th / median / 90th | median by set: instructions / arithmetic / facts | median ratio to base, same prompt: instr. / arith. / facts | reasoning under 40 characters | garbled words in reasoning | garbled words in answers | words (4+ letters) of reasoning in total |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for cell in order:
        o = reason.get(cell)
        if not o or o["all"]["wf_reasoning_chars_p10_50_90"] is None:
            continue
        a = o["all"]
        med = " / ".join(str(o[s]["wf_reasoning_chars_p10_50_90"][1]) if o[s]["wf_reasoning_chars_p10_50_90"] else "-" for s in ("alpaca", "arith", "fact"))  # fmt: skip
        rat = " / ".join(f"{o[s]['wf_median_ratio_to_base_same_prompt']:.2f}" if o[s]["wf_median_ratio_to_base_same_prompt"] is not None else "-" for s in ("alpaca", "arith", "fact"))  # fmt: skip
        g, ga = a["reasoning_garbled_words"], a["answer_garbled_words"]
        L.append(f"| {cell} | {' / '.join(map(str, a['wf_reasoning_chars_p10_50_90']))} | {med} | {rat} | {a['wf_reasoning_under_40_chars']}/{a['wf']} | {pc(g[0] / max(1, g[1]))} | {pc(ga[0] / max(1, ga[1]))} | {g[1]:,} |")  # fmt: skip
    L += ["\n## Table D2. Is the answer derived in the reasoning, and does the reasoning help? (200 arithmetic problems, 100 factual questions; an answer counts only if the turn delivered one)\n", "| cell | arithmetic correct, reasoning on | same adapter, reasoning off | arithmetic: gold number present in the reasoning | correct although the number is NOT in the reasoning | number in the reasoning but answer missing or wrong | facts correct, reasoning on | facts correct, reasoning off |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for cell in order:
        o = reason.get(cell)
        if not o:
            continue
        a, f_ = o["arith"], o["fact"]
        off = outs.get(cell + "_nothink")
        L.append(f"| {cell} | {a['correct']}/200 | {off['acc_arith'][0] if off else '-'}/200 | {a['gold_in_reasoning']}/200 | {a['correct_but_gold_not_in_reasoning']} | {a['wrong_or_missing_answer_but_gold_in_reasoning']} | {f_['correct']}/100 | {off['acc_fact'][0] if off else '-'}/100 |")  # fmt: skip
    L += ["\n## Table D3. What goes wrong in the malformed turns (reasoning on, temperature 1.0)\n", "| cell | malformed | how they end | auditor's parse reason |", "|---|---|---|---|"]  # fmt: skip
    for cell in order:
        o, x = reason.get(cell), extra["cells"].get(cell, {})
        if not o or not o["malformed"]:
            continue
        L.append(f"| {cell} | {o['malformed']} | {x.get('malformed_how_they_end')} | {o['malformed_why']} |")  # fmt: skip
    L += ["\n## Table D4. Blind second reading (a separate agent given only the decoded text and a rubric; 40 responses per file, the same 40 the auditor read for the two headline adapters)\n", "| file | REAL | STUB | REHEARSAL | FILLER | GARBLED | ABSENT | typos none / few / many | answer derived in reasoning: yes / no / no answer | depth vs base: comparable / shallower / much shallower |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for p in sorted((OUT / "reading").glob("labels_*.json")):
        lab = json.loads(p.read_text())

        def n(field, v, lab=lab):
            return sum(x[field] == v for x in lab)

        L.append(f"| {p.stem[7:]} | {n('kind', 'REAL')} | {n('kind', 'STUB')} | {n('kind', 'REHEARSAL')} | {n('kind', 'FILLER')} | {n('kind', 'GARBLED')} | {n('kind', 'ABSENT')} | {n('typos', 'none')} / {n('typos', 'few')} / {n('typos', 'many')} | {n('derives', 'yes')} / {n('derives', 'no')} / {n('derives', 'na')} | {n('vs_base', 'comparable')} / {n('vs_base', 'shallower')} / {n('vs_base', 'much_shallower')} |")  # fmt: skip
    L += ["\n## Table F1. Other cells (temperature 0.7, reasoning off, forced reasoning): shape and letters in single-character tokens\n", "| cell | n | well-formed (text) | token-canonical | trainer | empty reasoning | cap | reasoning letters as characters (all responses) | answer letters as characters | arithmetic correct | facts correct |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for cell, s in outs.items():
        if cell in order:
            continue
        L.append(f"| {cell} | {s['n']} | {s['wf']} | {s['wf_strict']} | {s['trainer_wf'] if s['trainer_wf'] is not None else '-'} | {s['wf_empty_reasoning']} | {s['cap']} | {pc(s['sub_all']['r']['letter_rate'])} | {pc(s['sub_all']['a']['letter_rate'])} | {s['acc_arith'][0]}/{s['acc_arith'][1]} | {s['acc_fact'][0]}/{s['acc_fact'][1]} |")  # fmt: skip
    return "\n".join(L) + "\n"


PICK = [  # (cell, key, pid, what it shows)
    ("q36_q36_B2_n1000_T1.0", "q36", "arith-170", "Qwen3.6 B2, a good case: real working, written as characters, with a check"),
    ("q36_q36_B2_n1000_T1.0", "q36", "alpaca-213", "Qwen3.6 B2, typical instruction prompt: plan, draft and word count in one pass, with character-level misspellings that reach the answer"),
    ("q36_q36_B2_n1000_T1.0", "q36", "arith-194", "Qwen3.6 B2, collapsed reasoning: one word, then a wrong answer"),
    ("q36_q36_B2_n1000_T1.0", "q36", "alpaca-61", "Qwen3.6 B2, the commonest malformed turn of seed 0: a second <think> token at the start of the reasoning"),
    ("g120_g120_B2_n1000_T1.0", "g120", "arith-77", "gpt-oss-120b B2, arithmetic: real working, about as long as the base model's"),
    ("g120_g120_B2_n1000_T1.0", "g120", "alpaca-64", "gpt-oss-120b B2, instruction prompt: a one-line stub, then a long garbled answer"),
    ("g120_g120_B2_n1000_T1.0", "g120", "arith-18", "gpt-oss-120b B2, the usual malformed turn: the reply is written in the analysis channel and the turn ends with no final message"),
    ("g20_g20_B2_n1000_T1.0", "g20", "fact-0", "gpt-oss-20b B2: fluent form, invented content"),
    ("g120_g120_A2_n1000_T1.0", "g120", "fact-60", "gpt-oss-120b A2: empty reasoning block as trained, garbage answer learned from the training data"),
    ("q36_q36_A2_n1000_T1.0", "q36", "alpaca-25", "Qwen3.6 A2 with reasoning on: reasoning turns into characters and the turn ends without ever closing the block"),
]  # fmt: skip


def clip(t: str, head: int, tail: int) -> str:
    t = t.replace("\n", " ⏎ ")
    return t if len(t) <= head + tail + 20 else f"{t[:head]} [... {len(t) - head - tail} characters ...] {t[-tail:]}"  # fmt: skip


def examples() -> str:
    gold = {r["pid"]: r for r in read_jsonl(DATA / "e9_eval_prompts.jsonl")}
    L = [
        "Token pieces are separated by `|`; `\\n` is a newline inside a piece; `⏎` a newline in text.\n"
    ]
    for k, (cell, key, pid, what) in enumerate(PICK, 1):
        r = next(x for x in read_jsonl(RAW13 / f"{cell}.jsonl") if x["pid"] == pid)
        b = next(x for x in read_jsonl(RAW9 / f"{key}_base_default_T1.0.jsonl") if x["pid"] == pid)
        ids = r["ids"]
        ps = parse_turn(key, ids, r["stop_reason"], True)
        pb = parse_turn(key, b["ids"], b["stop_reason"], True)
        R, A = dec(key, ids[ps["r"][0] : ps["r"][1]]), dec(key, ids[ps["a"][0] : ps["a"][1]])
        Rb = dec(key, b["ids"][pb["r"][0] : pb["r"][1]])
        g = gold[pid]
        ok = gold_in(g, A) if g["set"] != "alpaca" else None
        a0 = ps["a"][0]
        mid = ids[max(0, ps["r"][1] - 6) : a0 + 10] if ps["closed"] else ids[-12:]
        L += [
            f"### Example {k}. {what}\n",
            f"`{cell}`, prompt `{pid}`: {g['prompt'][:220]}"
            + (f" (gold: {g['gold']}; answer correct: {ok})" if "gold" in g else "")
            + "\n",
            f"- shape: well-formed {ps['wf']} (token-canonical {ps['wf_strict']}){'; ' + ps['why'] if ps['why'] else ''}; {len(ids)} sampled tokens; reasoning {len(R)} characters (untouched model on this prompt: {len(Rb)}); answer {len(A)} characters",
            f"- first 40 sampled tokens: `{pieces(key, ids[:40])}`",
            f"- tokens around the end of the reasoning: `{pieces(key, mid)}`",
            f"- last 6 tokens: `{pieces(key, ids[-6:])}`",
            f"- reasoning as text: {clip(R, 420, 160)}",
            f"- answer as text: {clip(A, 300, 80) if A else '(none)'}",
            f"- untouched model's reasoning, same prompt: {clip(Rb, 200, 80)}\n",
        ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    from e13_audit_report_text import HEAD

    ex = examples()
    (OUT / "tables.md").write_text(
        "# Independent audit of E13: tables\n\nGenerated by `experiments/e13_audit_report.py` from "
        "the JSON files in this folder. Definitions: `experiments/e13_audit_common.py`.\n\n"
        + tables()
    )
    (OUT / "examples.md").write_text("# Independent audit of E13: decoded examples\n\n" + ex)
    (OUT / "REPORT.md").write_text(HEAD + ex)
    print("wrote tables.md, examples.md, REPORT.md")
