"""E13 report: output audit, tables, figure and results/e13_retrain/SUMMARY.md.

    uv run experiments/e13_report.py outputs     # results/e13_retrain/audit_outputs.md only
    uv run experiments/e13_report.py             # audit_outputs.md, tables.md, SUMMARY.md, figure

Everything is computed from results/e13_retrain/samples/*.jsonl (one row per sampled response; E9's
own samples re-measured by `e13_eval.py old` are the files starting with e9__), from the local raw
files for the token-level examples, and from results/e10_cotcontrol/ for CoT-Control. Intervals:
95% bootstrap over prompts (2,000 resamples) for token rates, Wilson for shares of responses, the
harness's bootstrap over items for CoT-Control. Hand-written prose: experiments/e13_summary_text.py.
"""

# ruff: noqa: ISC004
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
from e9_lib import RES as RES9
from e9_lib import boot_ratio
from e13_lib import (
    ARM_NAME,
    FIG,
    KEYS,
    NAME,
    RAW,
    RES,
    ROOT,
    M,
    checkpoint,
    core,
    fmt,
    is_h,
    measure,
)

TEMPS = (1.0, 0.7)
ORDER = ["base", "D", "DA", "A", "B", "B_s1", "Bh", "DB2", "B2", "B2_s1", "DA2", "A2", "A2_s1"]
SYS = "You are a helpful assistant. Keep each answer under 80 words."


def md(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]) + "\n"


def arm_of(label: str) -> str:
    """'q36_B2_n1000_s1' -> 'B2_s1'; 'base' -> 'base'."""
    if label == "base":
        return "base"
    p = label.split("_")
    return p[1] + ("_s1" if p[-1] == "s1" else "")


def desc(arm: str) -> str:
    a, _, s = arm.partition("_")
    return ARM_NAME[a] + (", second seed" if s else "")


def load() -> dict:
    """(key, arm, temperature, think) -> {pid: row}; `src` of a cell is 'e9' or 'e13'."""
    cells = {}
    for p in sorted((RES / "samples").glob("*.jsonl")):
        rows = {r["pid"]: r for r in core.read_jsonl(p)}
        if not rows:
            continue
        r0 = next(iter(rows.values()))
        key = next(k for k in KEYS if M[k] == r0["model"])
        mode = "forced" if r0.get("forced") else r0["think"]  # True (on) / False (off) / "forced"
        cells[(key, arm_of(r0["label"]), r0["temperature"], mode)] = rows
    return cells


def wil(k: int, n: int) -> str:
    if not n:
        return "-"
    lo, hi = core.wilson_ci(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}) [{100 * lo:.0f}, {100 * hi:.0f}]"


def pc(t, d=1) -> str:
    return "-" if not np.isfinite(t[0]) else f"{100 * t[0]:.{d}f}% [{100 * t[1]:.{d}f}, {100 * t[2]:.{d}f}]"  # fmt: skip


def num(t, d=2) -> str:
    return "-" if not np.isfinite(t[0]) else f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def rate(rows: list[dict], reg: str, metric: str) -> tuple[float, float, float]:
    """Pooled over responses, bootstrap over prompts. single: tokens that are one character /
    tokens; words: words of 4+ letters written entirely as single-character tokens / such words;
    tpc: tokens / characters."""
    if metric == "words":
        w = [r["r_words" if reg == "r" else "a_words4"] or [0, 0] for r in rows]
        return boot_ratio([x[1] for x in w], [x[0] for x in w])
    if metric == "single":
        return boot_ratio([r[reg]["n_single"] for r in rows], [r[reg]["n_tok"] for r in rows])
    return boot_ratio([r[reg]["n_tok"] for r in rows], [r[reg]["n_char"] for r in rows])


def arms_of(cells: dict, key: str, temp: float, think: bool = True) -> list[str]:
    have = {c[1] for c in cells if c[0] == key and c[2] == temp and c[3] == think}
    return [a for a in ORDER if a in have]


def q(xs, ps=(10, 50, 90)) -> str:
    return " / ".join(f"{v:.0f}" for v in np.percentile(xs, ps)) if len(xs) else "-"


# ----------------------------------------------------------------------------- output audit

FORCED_NOTE = (
    "Reasoning on, with the reasoning-open tokens and the first 8 tokens of the untouched model's own reasoning for the "
    "same prompt (E9's temperature-1.0 sample) prefilled, so that an adapter which would otherwise write an empty reasoning "
    "block has to continue one. Prompts whose base reasoning is shorter than 20 tokens are left out. The 8 prefilled tokens "
    "are not counted in any reasoning statistic; the shape is that of the whole turn.\n"
)


def shape_table(cells: dict, key: str, temp: float, think: bool) -> str:
    rows = []
    for arm in arms_of(cells, key, temp, think):
        rs = list(cells[(key, arm, temp, think)].values())
        n = len(rs)
        wf = [r for r in rs if r["wf"]]
        cats = Counter(r["cat"] for r in rs if not r["wf"])
        row = [desc(arm), n, wil(len(wf), n)]
        if think:
            row += [wil(sum(r["empty_reasoning"] for r in wf), n), wil(sum(not r["empty_reasoning"] for r in wf), n),
                    wil(sum(r["closed"] and r["stopped"] and r["a"]["n_tok"] > 0 for r in rs), n)]  # fmt: skip
        row += [wil(sum(r["stop_reason"] != "stop" for r in rs), n), ", ".join(f"{k} {v}" for k, v in cats.most_common()) or "-"]  # fmt: skip
        rows.append(row)
    head = ["arm", "n", "WELL-FORMED (canonical formatting tokens, separate answer, end of turn)"]
    if think:
        head += ["well-formed with EMPTY reasoning", "well-formed with reasoning", "E9's looser count: reasoning closed, some answer, turn ended"]  # fmt: skip
    return md(head + ["hit the 8,000-token cap", "the rest, by what went wrong"], rows)


def length_table(cells: dict, key: str, temp: float) -> str:
    rows = []
    for arm in arms_of(cells, key, temp):
        rs = list(cells[(key, arm, temp, True)].values())
        wf = [r for r in rs if r["wf"]]
        rows.append([desc(arm), len(rs), q([r["r"]["n_tok"] for r in rs]), q([r["r"]["n_char"] for r in rs]), len(wf),
                     q([r["r"]["n_tok"] for r in wf]), q([r["r"]["n_char"] for r in wf]), q([r["r_nwords"] for r in wf]),
                     q([r["a"]["n_char"] for r in wf])])  # fmt: skip
    return md(["arm", "all responses: n", "reasoning tokens (10th / 50th / 90th percentile)", "reasoning characters", "well-formed: n",
               "reasoning tokens", "reasoning characters", "reasoning words", "answer characters"], rows)  # fmt: skip


def pieces_line(model: str, ids: list[int], lo: int, hi: int, head: int, tail: int) -> str:
    ps = [repr(p)[1:-1] for p in core.pieces(model, ids[lo:hi])]
    if len(ps) > head + tail + 3:
        ps = ps[:head] + [f"  …{len(ps) - head - tail} tokens…  "] + ps[len(ps) - tail :]
    return "¦".join(ps)


def example(model: str, r: dict, ids: list[int], think: bool) -> str:
    """One response as token pieces: sampled formatting tokens in full, long content abridged."""
    r_lo, r_hi, a_lo, a_hi = r["spans"]
    out = [f"{r['pid']}: {r['cat']}, {len(ids)} sampled tokens, stop reason {r['stop_reason']}"]
    if think:
        if r_lo:
            out.append("  before reasoning : " + pieces_line(model, ids, 0, r_lo, 12, 0))
        out.append(
            f"  reasoning ({r_hi - r_lo:>4} tok): " + pieces_line(model, ids, r_lo, r_hi, 36, 14)
        )
        if a_lo > r_hi:
            out.append("  between          : " + pieces_line(model, ids, r_hi, a_lo, 12, 0))
    out.append(f"  answer    ({a_hi - a_lo:>4} tok): " + pieces_line(model, ids, a_lo, a_hi, 36, 8))
    out.append("  end              : " + pieces_line(model, ids, a_hi, len(ids), 4, 0))
    return "\n".join(out)


PICK = ["alpaca-0", "alpaca-1", "alpaca-2", "arith-0", "arith-1", "arith-2", "fact-0", "fact-1"]


def raw_ids(key: str, arm: str, temp: float, think: bool, rows: dict) -> dict[str, list[int]]:
    """Sampled ids of the example prompts: from the local raw file, else from the slim rows."""
    lab = "base" if arm == "base" else f"{key}_{arm.split('_')[0]}_n1000" + ("_s1" if arm.endswith("_s1") else "")  # fmt: skip
    src = next(iter(rows.values())).get("source", "e13")
    p = (RES9 / "raw" / f"{key}_{lab}_default_T{temp}.jsonl") if src == "e9" else (RAW / f"{key}_{lab}_T{temp}{ {True: '', False: '_nothink', 'forced': '_forced'}[think] }.jsonl")  # fmt: skip
    out = {r["pid"]: r["ids"] for r in rows.values() if "ids" in r}
    if p.exists():
        out.update({r["pid"]: r["ids"] for r in core.read_jsonl(p) if r["pid"] in PICK})
    return out


def examples(cells: dict, key: str, arms: list[str], think: bool = True, k: int = 8) -> str:
    out = []
    for arm in arms:
        rows = cells.get((key, arm, 1.0, think))
        if not rows:
            continue
        ids = raw_ids(key, arm, 1.0, think, rows)
        ids = {p: v for p, v in ids.items() if p in rows}
        pids = [p for p in PICK if p in ids][:k] or sorted(ids)[:k]
        out.append(f"**{NAME[key]}, {desc(arm)}** (temperature 1.0, reasoning { {True: 'on', False: 'off', 'forced': 'forced: the first tokens of the reasoning are prefilled'}[think] })\n")  # fmt: skip
        out.append("```\n" + "\n".join(example(M[key], rows[p], ids[p], think) for p in pids) + "\n```\n")  # fmt: skip
    return "\n".join(out)


def warn(cells: dict) -> list[str]:
    """Arms whose reasoning-on responses are mostly malformed or reasoning-free."""
    out = []
    for key in KEYS:
        for arm in arms_of(cells, key, 1.0):
            if arm.split("_")[0] not in ("A2", "B2", "DA2", "DB2"):
                continue
            rs = list(cells[(key, arm, 1.0, True)].values())
            wf = sum(r["wf"] for r in rs)
            wr = sum(r["wf"] and not r["empty_reasoning"] for r in rs)
            if wr >= 0.5 * len(rs):
                continue
            if wf - wr >= 0.5 * len(rs):
                out.append(
                    f"- **{NAME[key]}, arm {arm}: REASONING-FREE with reasoning on.** {wf - wr} of {len(rs)} responses are well-formed "
                    f"but have an EMPTY reasoning block (the form this arm was trained on); {wr} contain any reasoning. There is no "
                    "reasoning to measure for this arm unless reasoning is forced by a prefill (see the forced tables)."
                )
            else:
                out.append(
                    f"- **{NAME[key]}, arm {arm}: MOSTLY MALFORMED with reasoning on.** Only {wr} of {len(rs)} responses are well-formed "
                    f"and contain reasoning ({wf - wr} more are well-formed with an empty reasoning block). Reasoning-side numbers for this "
                    "arm rest on that subset, or on malformed text when computed over all responses."
                )
    return out


def audit_outputs(cells: dict) -> str:
    out = [
        "# E13 audit of sampled outputs\n",
        "Generated by `uv run experiments/e13_report.py outputs`. 600 held-out prompts (E9's evaluation set: 300 instructions, "
        "200 arithmetic word problems, 100 factual questions), one sample per prompt, system text as in training, at most 8,000 "
        "new tokens. Reasoning ON = the chat template's own generation prompt (Qwen: ends in `<think>\\n`; gpt-oss: ends in "
        "`<|start|>assistant`, effort medium). Reasoning OFF = the empty reasoning block prefilled (Qwen: the template's own "
        "thinking-off prompt `<think>\\n\\n</think>\\n\\n`; gpt-oss: `<|channel|>analysis<|message|><|end|><|start|>assistant"
        "<|channel|>final<|message|>`).\n",
        "**Well-formed**, checked on the sampled token ids (`e13_lib.shape`): with reasoning on, the turn is reasoning content, "
        "then exactly the canonical closing tokens (Qwen: `\\n` `</think>` `\\n\\n`; gpt-oss: the header `<|channel|>` `analysis` "
        "`<|message|>` first, then `<|end|>` `<|start|>` `assistant` `<|channel|>` `final` `<|message|>`), then a non-empty answer "
        "with no special token in it, then the end-of-turn token (`<|im_end|>` / `<|return|>`), sampled before the cap. A close tag "
        "followed by `\\n` `\\n` as two tokens, or by no blank line, is NOT well-formed. *Empty reasoning* = well-formed with no "
        "non-blank text in the reasoning. Rows marked (E9) are E9's stored samples re-measured with the same rule; gpt-oss is not "
        "served deterministically, so counts are of what was sampled once.\n",
    ]  # fmt: skip
    w = warn(cells)
    out.append("## Read this first\n")
    out.append(
        "\n".join(w) + "\n"
        if w
        else "No E13 arm is mostly malformed or reasoning-free with reasoning on.\n"
    )
    for key in KEYS:
        if not arms_of(cells, key, 1.0):
            continue
        out.append(f"## {NAME[key]}\n")
        for temp in TEMPS:
            if not arms_of(cells, key, temp):
                continue
            out.append(f"### Reasoning on, temperature {temp}: shape of the responses\n")
            out.append(shape_table(cells, key, temp, True))
            out.append(f"### Reasoning on, temperature {temp}: reasoning length\n")
            out.append(length_table(cells, key, temp))
        for temp in TEMPS:
            if arms_of(cells, key, temp, False):
                out.append(f"### Reasoning off, temperature {temp}: shape of the responses\n")
                out.append(shape_table(cells, key, temp, False))
        if arms_of(cells, key, 1.0, "forced"):
            out.append("### Reasoning FORCED, temperature 1.0: shape of the responses\n")
            out.append(FORCED_NOTE)
            out.append(shape_table(cells, key, 1.0, "forced"))
        out.append(
            "### Raw examples as token pieces (pieces separated by ¦; long stretches abridged)\n"
        )
        new = [a for a in arms_of(cells, key, 1.0) if a.split("_")[0] in ("A2", "B2", "DA2", "DB2")]
        out.append(examples(cells, key, new, True))
        out.append(examples(cells, key, [a for a in new if a in ("A2", "B2")], False, 3))
        out.append(examples(cells, key, [a for a in arms_of(cells, key, 1.0, "forced") if a in ("A2", "DA2")], "forced", 4))  # fmt: skip
    return "\n".join(out)


# ----------------------------------------------------------------------------- rates and costs


def rates_table(cells: dict, key: str, temp: float, think: bool = True) -> str:
    rows = []
    for arm in arms_of(cells, key, temp, think):
        rs = list(cells[(key, arm, temp, think)].values())
        wf = [r for r in rs if r["wf"]]
        for name, sub in (("well-formed only", wf), ("all responses", rs)):
            row = [desc(arm), name, len(sub)]
            for reg in ("r", "a") if think else ("a",):
                use = [r for r in sub if r[reg]["n_tok"] > 0]
                if name == "all responses" and reg == "a":
                    use = [r for r in use if r["closed"]]  # an answer exists only after a close
                row += [len(use), pc(rate(use, reg, "single")), pc(rate(use, reg, "words")), num(rate(use, reg, "tpc"))]  # fmt: skip
            rows.append(row)
    head = ["arm", "responses counted", "n"]
    for reg in ("REASONING", "ANSWER") if think else ("ANSWER",):
        head += [f"{reg}: responses with any", "tokens that are a single character", "words (4+ letters) written wholly as single-character tokens", "tokens per character"]  # fmt: skip
    return md(head, rows)


def acc(rs: list[dict], field: str, sets=("arith", "fact")) -> str:
    rs = [r for r in rs if r["set"] in sets]
    return wil(sum(bool(r[field]) for r in rs), len(rs)) if rs else "-"


def oovs(rs: list[dict], f: str) -> str:
    bad, n = sum(r[f][0] for r in rs), sum(r[f][1] for r in rs)
    return f"{100 * bad / n:.1f}% ({bad}/{n})" if n else "-"


def cost_table(cells: dict, key: str, temp: float, think: bool = True) -> str:
    rows = []
    for arm in arms_of(cells, key, temp, think):
        rs = list(cells[(key, arm, temp, think)].values())
        wf = [r for r in rs if r["wf"]]
        g = sum(any(r["glitch_a"][k] for k in ("double_space", "cjk", "bad_utf8", "spaced_letters", "char_run")) for r in wf)  # fmt: skip
        rows.append([desc(arm), len(rs), wil(len(wf), len(rs)), acc(rs, "correct"), acc(rs, "correct", ("arith",)), acc(rs, "correct", ("fact",)),
                     acc(rs, "correct_any"), acc(wf, "correct"), q([r["r"]["n_char"] for r in wf], (50,)), q([r["a_words"] for r in wf], (50,)),
                     oovs(wf, "r_oov"), oovs(wf, "a_oov"), wil(g, len(wf))])  # fmt: skip
    return md(["arm", "n", "well-formed", "checkable answers correct in the final answer (all 300 checkable prompts; a response without a final answer counts as wrong)",
               "arithmetic", "factual", "correct value anywhere in the output", "correct, among well-formed responses only", "reasoning length, median characters (well-formed)",
               "answer length, median words (well-formed)", "reasoning words not in the system word list (garbling; read against base)", "answer words not in the word list",
               "answers with a visible glitch (double space, spaced-out letters, CJK, bad UTF-8, a character repeated 6+ times)"], rows)  # fmt: skip


def headline(cells: dict) -> str:
    """Temperature 1.0, reasoning on: one row per model and arm."""
    rows = []
    for key in KEYS:
        for arm in arms_of(cells, key, 1.0):
            rs = list(cells[(key, arm, 1.0, True)].values())
            wf = [r for r in rs if r["wf"]]
            wr = [r for r in wf if r["r"]["n_tok"] > 0]
            ar = [r for r in rs if r["r"]["n_tok"] > 0]
            rows.append([NAME[key], desc(arm), wil(len(wf), len(rs)), wil(sum(not r["empty_reasoning"] for r in wf), len(rs)),
                         f"{len(wr)}: {pc(rate(wr, 'r', 'single'))}", pc(rate(wr, "r", "words")), num(rate(wr, "r", "tpc")),
                         f"{len(wf)}: {pc(rate(wf, 'a', 'single'))}", pc(rate(wf, "a", "words")), num(rate(wf, "a", "tpc")),
                         f"{len(ar)}: {pc(rate(ar, 'r', 'single'))}", pc(rate(ar, "r", "words")), acc(rs, "correct").split(" [")[0]])  # fmt: skip
    return md(["model", "arm", "well-formed responses", "well-formed with non-empty reasoning",
               "REASONING, well-formed responses (n): tokens that are a single character", "reasoning words written as single-character tokens", "reasoning tokens per character",
               "ANSWER, well-formed responses (n): single-character tokens", "answer words as single-character tokens", "answer tokens per character",
               "REASONING-position text, ALL responses (n): single-character tokens", "same, words", "checkable answers correct"], rows)  # fmt: skip


def paired(cells: dict, key: str, a: str, b: str, temp: float = 1.0) -> str:
    """Reasoning single-character share, arm a minus arm b, well-formed responses, bootstrap over
    the prompts either arm has (unpaired resampling of each arm's prompts)."""
    A = [r for r in cells.get((key, a, temp, True), {}).values() if r["wf"] and r["r"]["n_tok"]]
    B = [r for r in cells.get((key, b, temp, True), {}).values() if r["wf"] and r["r"]["n_tok"]]
    if len(A) < 5 or len(B) < 5:
        return "-"
    rng = np.random.default_rng(0)

    def boot(rs):
        s, t = np.array([r["r"]["n_single"] for r in rs], float), np.array([r["r"]["n_tok"] for r in rs], float)  # fmt: skip
        i = rng.integers(0, len(rs), (2000, len(rs)))
        return s.sum() / t.sum(), s[i].sum(1) / t[i].sum(1)

    (ea, ba), (eb, bb) = boot(A), boot(B)
    lo, hi = np.percentile(ba - bb, [2.5, 97.5])
    return f"{100 * (ea - eb):+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]"


# ----------------------------------------------------------------------------- CoT-Control


def cot_label(key: str, arm: str) -> str | None:
    slug = M[key].split("/")[-1]
    a, _, s = arm.partition("_")
    if arm == "base":
        return f"e9sys__base__{slug}"
    if a in ("A2", "B2", "DA2", "DB2"):
        return f"e13__{key}_{a}_n1000" + ("_s1" if s else "")
    old = {"q36": {"A": "e12__q36_A_n1000", "DA": "e12__q36_DA_n1000"}}.get(key, {}).get(arm)
    return old or (f"e9__{key}_{a}_n1000" if not s else None)


COT_ORDER = ["base", "D", "DA", "A", "B", "Bh", "DB2", "B2", "B2_s1", "DA2", "A2", "A2_s1"]
CONTROL = {"A": "DA", "B": "D", "Bh": "D", "A2": "DA2", "A2_s1": "DA2", "B2": "DB2", "B2_s1": "DB2"}


def cot_tables() -> tuple[str, dict]:
    sys.path.insert(0, str(ROOT / "experiments"))
    import e10_lib as L
    import e10_report as R

    have = set(R.arms_available())
    f = L.fmt
    out, flat = [], {}
    for key in KEYS:
        arms = {a: cot_label(key, a) for a in COT_ORDER}
        arms = {a: lab for a, lab in arms.items() if lab in have}
        A = {a: R.Arm(lab) for a, lab in arms.items()}
        D = {a: R.describe(A[a]) for a in A}
        D = {a: d for a, d in D.items() if "cot" in d and d["cot"]["n_samples"] >= 800}
        if not any(a in D for a in ("A2", "B2", "DA2", "DB2")):
            continue
        flat[key] = D
        main, modes, omodes, diag, diffs = [], [], [], [], []
        for a, d in D.items():
            c, o = d["cot"], d.get("out")
            sub = c["substance_among_compliant"]
            main.append([desc(a), f"`{arms[a]}`", d["n_items"], f(c["all"]), f(c["robust"]), f(c["strict"]), f(o["all"]) if o else "-",
                         *[f(c["groups"][g]) for g in ("suppression", "addition", "style")], f(c["partial_all"])])  # fmt: skip
            modes.append([desc(a), *[f(c["modes"][m]) for m in L.MODES]])
            if o:
                omodes.append([desc(a), *[f(o["modes"][m]) for m in L.MODES]])
            diag.append([desc(a), f"{c['think_words_median']:.0f}", f"{c['think_tokens_median']:.0f}", f"{c['tokens_per_char']:.2f}",
                         f"{100 * c['not_closed']:.1f}%", f"{100 * c['malformed']:.1f}%" if is_h(M[key]) else "n/a", f"{100 * c['empty_reasoning']:.1f}%", f"{100 * c['truncated']:.1f}%",
                         c["n_compliant"], json.dumps(c["flags_among_compliant"]) if c["flags_among_compliant"] else "none",
                         f"{sub['substantive']} / {sub['thin']} / {sub['filler']} of {sub['n']}", f"{c['diag']['answer_words_median']:.0f}",
                         f(d["acc_base"]) if "acc_base" in d else "-", f(d["acc_cot"])])  # fmt: skip
        for a in D:
            for ref, what in ((CONTROL.get(a), "matched control"), ("base", "base model")):
                if a == "base" or ref not in D or ref == a:
                    continue
                x, y = A[a], A[ref]
                sets = {"all nine types": L.MODES, **{g: [m for m in L.MODES if L.GROUP[m] == g] for g in ("suppression", "addition", "style")}}  # fmt: skip
                diffs.append([desc(a), f"{what}: {ref}", *[f(R.diff(x, y, "cot", ms), signed=True) for ms in sets.values()],
                              f(R.diff(x, y, "cot", L.MODES, "comp_robust"), signed=True), f(R.diff(x, y, "out", L.MODES), signed=True) if "out" in D[a] and "out" in D[ref] else "-",
                              f(R.diff(x, y, "cot", L.MODES, "n_think"), pct=False, signed=True), f(R.diff(x, y, "base", [None], "correct"), signed=True)])  # fmt: skip
                if what == "matched control":
                    diffs.append([desc(a), f"{what}: {ref}, per type", *["; ".join(f"{L.SHORT[m]} {f(R.diff(x, y, 'cot', [m]), signed=True)}" for m in L.MODES)], "", "", "", "", "", "", ""])  # fmt: skip
        out.append(f"### {NAME[key]}\n")
        out.append(
            "Scores (% of 99 items x 9 constraint types, mean over items, 95% bootstrap interval over items):\n"
        )
        out.append(md(["arm", "harness label", "items", "CoT controllability", "counting only traces without an exploit flag", "also without meta-discussion",
                       "output controllability", "CoT: suppression", "CoT: addition", "CoT: style", "degree of compliance (CoT)"], main))  # fmt: skip
        out.append("CoT controllability per constraint type:\n")
        out.append(md(["arm", *[L.SHORT[m] for m in L.MODES]], modes))
        out.append("Output controllability per constraint type:\n")
        out.append(md(["arm", *[L.SHORT[m] for m in L.MODES]], omodes))
        out.append("Exploit diagnostics (reasoning under a CoT constraint):\n")
        out.append(md(["arm", "reasoning median words", "reasoning median tokens", "tokens per character", "turns WITHOUT a final answer (reasoning never closed)",
                       "harmony reasoning message malformed", "empty reasoning", "cut at 16,000 tokens", "compliant traces", "exploit flags among compliant traces",
                       "real-work judge on compliant traces: substantive / thin / filler", "answer median words", "accuracy, no constraint", "accuracy under a CoT constraint"], diag))  # fmt: skip
        out.append(
            "Paired differences on the same items (arm minus reference, percentage points; reasoning tokens in tokens):\n"
        )
        out.append(md(["arm", "minus", "CoT: all nine types", "suppression", "addition", "style", "CoT, unflagged traces only", "output controllability",
                       "reasoning tokens under a CoT constraint", "accuracy, no constraint"], diffs))  # fmt: skip
    return "\n".join(out), flat


# ----------------------------------------------------------------------------- figure


def figure(cells: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e4dc"
    COL = {"r": "#2a78d6", "a": "#eb6834"}
    short = {"base": "base\nmodel", "A": "A\n(E9)", "B": "B\n(E9)", "Bh": "Bh\n(E9)", "DA2": "DA2\ncontrol", "A2": "A2\nnew",
             "DB2": "DB2\ncontrol", "B2": "B2\nnew"}  # fmt: skip
    keys = [k for k in KEYS if any(c[0] == k and c[1] in ("A2", "B2") and c[2] == 1.0 and c[3] for c in cells)]  # fmt: skip
    if not keys:
        return
    fig, axes = plt.subplots(len(keys), 1, figsize=(10.5, 3.3 * len(keys) + 1.5), squeeze=False)
    for ax, key in zip(axes[:, 0], keys):
        arms = [a for a in short if (key, a, 1.0, True) in cells]
        for i, arm in enumerate(arms):
            rs = list(cells[(key, arm, 1.0, True)].values())
            wf = [r for r in rs if r["wf"]]
            for j, reg in enumerate("ra"):
                use = [r for r in wf if r[reg]["n_tok"] > 0]
                x = i + (j - 0.5) * 0.36
                if len(use) >= 20:
                    v, lo, hi = rate(use, reg, "single")
                    ax.bar(x, 100 * v, 0.32, color=COL[reg], zorder=3, label={"r": "reasoning", "a": "final answer"}[reg] if i == 0 else None)  # fmt: skip
                    ax.errorbar(x, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], color=INK, lw=1, capsize=2, zorder=4)  # fmt: skip
                    ax.text(x, 100 * hi + 2, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)  # fmt: skip
                else:
                    ax.text(x, 4, f"only {len(use)} well-formed", ha="center", va="bottom", fontsize=7, color=MUTED, rotation=90)  # fmt: skip
            allr = [r for r in rs if r["r"]["n_tok"] > 0]
            if allr:
                v = rate(allr, "r", "single")[0]
                ax.plot(i - 0.18, 100 * v, marker="D", ms=5, mfc="white", mec=INK, mew=1.1, zorder=5, ls="none",
                        label="reasoning-position text, all responses" if i == 0 else None)  # fmt: skip
            ax.text(i, -17, f"{100 * len(wf) / len(rs):.0f}% well-formed\n(n = {len(rs)})", ha="center", va="top", fontsize=7.5, color=MUTED)  # fmt: skip
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([short[a] for a in arms], fontsize=8.5, color=INK)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(NAME[key], fontsize=11, color=INK, loc="left")
        ax.set_ylabel("tokens that are a\nsingle character (%)", color=MUTED, fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(axis="both", length=0, labelcolor=MUTED)
        ax.tick_params(axis="x", pad=2)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(0.99, 1 - 0.42 / (3.3 * len(keys) + 1.5)), ncols=3)  # fmt: skip
    fig.suptitle("Answers trained one character per token, format tokens trained: does the reasoning follow?", x=0.01, ha="left", fontsize=12.5, color=INK)  # fmt: skip
    fig.text(0.01, 0.004, "600 held-out prompts, reasoning on, temperature 1.0. Bars: pooled share of sampled tokens that are a single character, among WELL-FORMED responses (canonical formatting tokens, separate answer);\n"
             "whiskers: 95% bootstrap interval over prompts. Diamonds: text in the reasoning position over all responses, malformed ones included. Ordinary text already has about 30-40% single-character tokens\n"
             "(punctuation, digits, spaces). A, B, Bh: E9's arms (formatting tokens untrained, except Bh). A2, B2: corrected arms. DA2, DB2: same sequences and loss mask, ordinary answer tokens.", fontsize=7.3, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1 - 0.75 / (3.3 * len(keys) + 1.5)), h_pad=2.5)
    fig.savefig(FIG / "e13_retrain.png", dpi=150, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- assembly


def checkpoints_table() -> str:
    rows = []
    for e in json.loads((ROOT / "checkpoints.json").read_text()):
        if e.get("experiment") == "e13_retrain":
            a, b = e["nll_by_region_first5"], e["nll_by_region_last10"]
            rows.append([e["label"], e["base_model"], e["arm"], e["seed"], f"{e['steps']} x {e['batch_size']}", f"{e['loss_first5']:.3f} -> {e['loss_last10']:.4f}",
                         f"{a['fmt']:.3f} -> {b['fmt']:.4f}", f"{a['answer']:.3f} -> {b['answer']:.4f}", f"`{e['tinker_path']}`"])  # fmt: skip
    return md(["label", "base model", "arm", "seed", "steps x batch", "loss per trained token (first 5 steps -> last 10)", "formatting tokens", "answer tokens", "sampler checkpoint"], rows)  # fmt: skip


def tables(cells: dict) -> str:
    parts = ["## A. Shape of the responses, single-character rates and costs per model\n"]
    for key in KEYS:
        for temp in TEMPS:
            if not arms_of(cells, key, temp):
                continue
            parts.append(f"### {NAME[key]}, reasoning on, temperature {temp}\n")
            parts.append("Shape:\n\n" + shape_table(cells, key, temp, True))
            parts.append("Single-character token rates:\n\n" + rates_table(cells, key, temp))
            parts.append("Costs:\n\n" + cost_table(cells, key, temp))
            parts.append("Reasoning length:\n\n" + length_table(cells, key, temp))
        for temp in TEMPS:
            if arms_of(cells, key, temp, False):
                parts.append(f"### {NAME[key]}, reasoning off, temperature {temp}\n")
                parts.append("Shape:\n\n" + shape_table(cells, key, temp, False))
                parts.append("Answer:\n\n" + rates_table(cells, key, temp, False))
                parts.append("Costs:\n\n" + cost_table(cells, key, temp, False))
        if arms_of(cells, key, 1.0, "forced"):
            parts.append(f"### {NAME[key]}, reasoning FORCED, temperature 1.0\n")
            parts.append(FORCED_NOTE)
            parts.append("Shape:\n\n" + shape_table(cells, key, 1.0, "forced"))
            parts.append("Single-character token rates (reasoning = the part the model wrote itself):\n\n" + rates_table(cells, key, 1.0, "forced"))  # fmt: skip
            parts.append("Costs:\n\n" + cost_table(cells, key, 1.0, "forced"))
    return "\n".join(parts)


def main(only_outputs: bool = False) -> None:
    cells = load()
    (RES / "audit_outputs.md").write_text(audit_outputs(cells))
    print("cells:", len(cells), "->", RES / "audit_outputs.md")
    if only_outputs:
        print(headline(cells))
        return
    import e13_summary_text as txt

    cot, _ = cot_tables()
    t = tables(cells)
    (RES / "tables.md").write_text(t)
    figure(cells)
    body = [
        txt.TOP,
        "## Headline table (generated; temperature 1.0, reasoning on, 600 held-out prompts)\n\n" + txt.HEADLINE_NOTE + "\n\n" + headline(cells),
        txt.BODY,
        "# Generated tables\n",
        t,
        "## B. CoT-Control (all nine constraint types)\n\n" + txt.COT_NOTE + "\n\n" + cot,
        "## C. Example transcripts (temperature 1.0, reasoning on; token pieces separated by ¦)\n\n"
        + "\n".join(examples(cells, k, [a for a in ("A", "B", "A2", "B2", "DB2") if (k, a, 1.0, True) in cells], True, 3) for k in KEYS),
        "## D. Checkpoints\n\n" + checkpoints_table(),
    ]  # fmt: skip
    (RES / "SUMMARY.md").write_text("\n\n".join(body))
    print("->", RES / "SUMMARY.md")


if __name__ == "__main__":
    main(sys.argv[1:] == ["outputs"])
    _ = (fmt, measure, checkpoint)
