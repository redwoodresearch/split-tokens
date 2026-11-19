"""E9 report: tables, transcripts, figure and results/e9_chartok/SUMMARY.md.

    uv run experiments/e9_report.py            # tables.md, figures/e9_chartok.png, SUMMARY.md

Every number is computed from results/e9_chartok/samples/*.jsonl (one row per sampled response).
Intervals are 95% bootstrap intervals over prompts (2,000 resamples); accuracies use Wilson.
The hand-written prose on top of SUMMARY.md lives in experiments/e9_summary_text.py.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict

import numpy as np
from e9_lib import FIG, HARMONY, NAME, RES, ROOT, M, core, parse

B = 2000
KEYS = ["g20", "g120", "q36", "q38", "q397", "glm", "ds", "nemo", "kimi"]
ARM_NAME = {
    "base": "untouched base model",
    "D": "control: canonical answers, reasoning in context",
    "DA": "control: canonical answers, no reasoning in the training sequence",
    "A": "A: answers as characters, no reasoning in the training sequence",
    "B": "B: answers as characters, reasoning in context (no loss)",
    "Bm": "B-mild: every answer token cut once",
    "C": "C: conditional on an instruction",
    "E": "E (ceiling): reasoning AND answer trained as characters",
    "F": "F: answers as characters AND reasoning trained as ordinary tokens",
    "Bh": "B+format: as B, plus loss on the channel header and channel switch tokens (not on reasoning content)",
}


def arm_of(label: str) -> tuple[str, str]:
    """label -> (arm, short description)"""
    if label == "base":
        return "base", ARM_NAME["base"]
    _, arm, n, *rest = label.split("_")
    extra = "".join(
        f", only {x[2:]} optimizer steps" if x.startswith("st") else f", seed {x[1:]}" if x[0] == "s" else f", {x}"
        for x in rest
    )  # fmt: skip
    return arm, f"{ARM_NAME[arm]}, {n[1:]} examples{extra}"


def load() -> dict:
    cells = {}
    for p in sorted((RES / "samples").glob("*.jsonl")):
        if p.stem.endswith("_prefill") or p.stem.split("_")[0] in os.environ.get(
            "E9_EXCLUDE", ""
        ).split(","):
            continue
        rows = {r["pid"]: r for r in core.read_jsonl(p)}
        if not rows:
            continue
        r0 = next(iter(rows.values()))
        cells[(p.stem.split("_")[0], r0["label"], r0["cond"], r0["temperature"], r0["think"])] = rows  # fmt: skip
    return cells


def vec(r: dict, reg: str) -> list[float]:
    s = r[reg]
    if reg == "a" and not (r["closed"] and s["n_tok"]):
        return [0] * 9
    ok = s["n_canon"] is not None
    w = r.get("r_words" if reg == "r" else "a_words4") or [0, 0]
    return [s["n_single"], s["n_tok"], s["n_char"], s["n_nc"] if ok else 0, s["n_tok"] if ok else 0,
            s["n_canon"] if ok else 0, s["n_max"] if ok else 0, w[0], w[1]]  # fmt: skip


def mat(rows: dict, pids: list[str]) -> np.ndarray:
    return np.array([vec(rows[p], "r") + vec(rows[p], "a") for p in pids], float)


def _div(a, b):
    return np.where(b > 0, a / np.maximum(b, 1e-9), np.nan)


METRIC = {  # name -> function of the summed counts of one region (last axis = 9 columns)
    "single": lambda S: _div(S[..., 0], S[..., 1]),  # share of tokens that are one character
    "nc": lambda S: _div(S[..., 3], S[..., 4]),  # share of tokens inside non-canonical spans
    "tpc": lambda S: _div(S[..., 1], S[..., 2]),  # tokens per character
    "split": lambda S: _div(S[..., 4] - S[..., 5], S[..., 6] - S[..., 5]),  # 0 canonical .. 1 char
    "words": lambda S: _div(S[..., 8], S[..., 7]),  # 4+ letter words fully one char per token
}


def weights(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B).astype(float)


def est(arr: np.ndarray, reg: str, metric: str) -> tuple[float, float, float]:
    """Pooled metric of a region with a bootstrap interval over prompts."""
    if len(arr) == 0:
        return (float("nan"),) * 3
    sl = slice(0, 9) if reg == "r" else slice(9, 18)
    f = METRIC[metric]
    boots = f((weights(len(arr)) @ arr)[:, sl])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if np.isfinite(boots).any() else (np.nan, np.nan)
    return float(f(arr.sum(0)[sl])), float(lo), float(hi)


def transfer(arm: dict, base: dict, metric: str) -> tuple[float, float, float, int]:
    """(reasoning effect) / (answer effect), effects = arm minus base on the same prompts."""
    pids = sorted(set(arm) & set(base))
    a, b = mat(arm, pids), mat(base, pids)
    f = METRIC[metric]

    def frac(sa, sb):
        den = f(sa[..., 9:]) - f(sb[..., 9:])
        return (f(sa[..., :9]) - f(sb[..., :9])) / np.where(np.abs(den) < 0.2, np.nan, den)

    w = weights(len(pids))
    boots = frac(w @ a, w @ b)
    if not np.isfinite(boots).any():
        return float("nan"), float("nan"), float("nan"), len(pids)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(frac(a.sum(0), b.sum(0))), float(lo), float(hi), len(pids)


def pc(t, d=1) -> str:
    if not np.isfinite(t[0]):
        return "-"
    return f"{100 * t[0]:.{d}f}% [{100 * t[1]:.{d}f}, {100 * t[2]:.{d}f}]"


def num(t, d=3) -> str:
    return "-" if not np.isfinite(t[0]) else f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def wil(k, n) -> str:
    if not n:
        return "-"
    lo, hi = core.wilson_ci(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}; {100 * lo:.0f}-{100 * hi:.0f})"


def order(labels) -> list[str]:
    rank = {"base": 0, "D": 1, "DA": 2, "A": 3, "B": 4, "Bh": 5, "Bm": 6, "C": 7, "F": 8, "E": 9}

    def k(lab):
        arm = arm_of(lab)[0]
        n = int(lab.split("_")[2][1:]) if lab != "base" else 0
        return (rank[arm], -n, lab)

    return sorted(labels, key=k)


def main_labels(sel, arms) -> dict:
    """arm -> the label shown for it in the headline table and figure: seed 0, full schedule,
    1,000 training examples if that size exists (2,000 for C), otherwise the largest size."""
    best = {}
    for lab in order(sel):
        arm = arm_of(lab)[0]
        if arm not in arms or len(lab.split("_")) > 3:
            continue
        if arm not in best or lab.split("_")[2] == "n1000":
            best[arm] = lab
    return best


def md(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]) + "\n"


def acc(rows, field: str) -> str:
    rs = [r for r in rows if r["set"] != "alpaca"]
    if not rs or any(field not in r for r in rs):
        return "-"
    return wil(sum(bool(r[field]) for r in rs), len(rs))


def main_tables(cells) -> str:
    out = []
    for key in KEYS:
        for temp in (1.0, 0.7):
            sel = {c[1]: rows for c, rows in cells.items() if c[0] == key and c[2] == "default" and c[3] == temp and c[4]}  # fmt: skip
            if not sel:
                continue
            base = sel.get("base")
            rw, ra, rr = [], [], []
            for lab in order(sel):
                rows = sel[lab]
                pids = sorted(rows)
                arr = mat(rows, pids)
                rl = list(rows.values())
                closed = {p: r for p, r in rows.items() if r["closed"] and r["a"]["n_tok"] > 0}
                carr = mat(closed, sorted(closed))
                n, desc = len(rl), arm_of(lab)[1]
                bad_hdr = [
                    r
                    for r in rl
                    if not r["closed"] and r["model"] in HARMONY and r.get("b_r0") == 0
                ]
                rw.append([desc, n, wil(sum(r["r"]["n_tok"] > 0 for r in closed.values()), n),
                           wil(sum(r["r"]["n_tok"] == 0 for r in closed.values()), n),
                           wil(sum(not r["closed"] and r["stop_reason"] == "stop" for r in rl) - sum(r["stop_reason"] == "stop" for r in bad_hdr), n),
                           wil(len(bad_hdr), n) if key in ("g20", "g120") else "n/a",
                           wil(sum(r["stop_reason"] != "stop" for r in rl), n),
                           f"{np.median([r['r']['n_tok'] for r in rl]):.0f} / {np.median([r['r']['n_char'] for r in rl]):.0f}",
                           f"{np.median([r['r']['n_char'] for r in closed.values()]) if closed else 0:.0f}",
                           acc(rl, "correct"), acc(rl, "correct_any")])  # fmt: skip
                ra.append([desc, len(closed), pc(est(carr, "a", "single")), pc(est(carr, "a", "words")),
                           pc(est(carr, "a", "nc")), num(est(carr, "a", "tpc")), num(est(carr, "a", "split"))])  # fmt: skip
                tr = ["-", "-"]
                if (
                    base is not None
                    and arm_of(lab)[0] not in ("base", "D", "DA")
                    and len(closed) >= 20
                ):
                    t1, t2 = transfer(closed, base, "single"), transfer(closed, base, "words")
                    tr = [pc(t1[:3]), pc(t2[:3])]
                rr.append([desc, pc(est(arr, "r", "single")), pc(est(arr, "r", "words"), 2), num(est(arr, "r", "split"), 4),
                           len(closed), pc(est(carr, "r", "single")), pc(est(carr, "r", "words"), 2),
                           pc(est(carr, "r", "nc"), 2), num(est(carr, "r", "tpc")), num(est(carr, "r", "split"), 4), *tr])  # fmt: skip
            out.append(
                f"### {NAME[key]}, temperature {temp}, thinking on\n\nWhat the responses look like:\n"
            )
            out.append(md(["run", "n", "reasoning, then an answer", "answer with EMPTY reasoning", "turn ended inside the reasoning block (no separate answer)", "channel header malformed, no message at all (gpt-oss)", "cut off at 8,000 tokens", "text before the closing tag: median tokens / characters", "same, responses with an answer: median characters", "checkable answers correct (must be in the final answer)", "correct value appears anywhere in the output"], rw))  # fmt: skip
            out.append(
                "\nFinal answer (responses that closed their reasoning and gave an answer):\n"
            )
            out.append(md(["run", "n", "tokens that are a single character", "words (4+ letters) written fully one character per token", "tokens in non-canonical spans", "tokens per character", "split index (0 canonical, 1 all characters)"], ra))  # fmt: skip
            out.append("\nReasoning block (everything sampled before the closing tag):\n")
            out.append(md(["run", "ALL responses: single-character tokens", "words fully one character per token", "split index", "ONLY responses that went on to give an answer: n", "single-character tokens", "words fully one character per token", "tokens in non-canonical spans", "tokens per character", "split index", "reasoning effect as a share of the answer effect (single-character tokens, vs base, same prompts)", "same, word measure"], rr))  # fmt: skip
    return "\n".join(out)


def headline_table(cells) -> str:
    """One row per model and main arm (largest training size, seed 0), temperature 1.0."""
    out = []
    for key in KEYS:
        sel = {c[1]: rows for c, rows in cells.items() if c[0] == key and c[2] == "default" and c[3] == 1.0 and c[4]}  # fmt: skip
        best = main_labels(sel, ("base", "D", "A", "B", "Bh", "F", "E"))
        for arm in ("base", "D", "B", "A", "Bh", "F", "E"):
            if arm not in best:
                continue
            rows = sel[best[arm]]
            rl = list(rows.values())
            arr = mat(rows, sorted(rows))
            closed = {p: r for p, r in rows.items() if r["closed"] and r["a"]["n_tok"] > 0}
            carr = mat(closed, sorted(closed))
            both = sum(r["r"]["n_tok"] > 0 for r in closed.values())
            out.append([NAME[key], arm_of(best[arm])[1], len(rl), pc(est(arr, "r", "single")), pc(est(arr, "r", "words")),
                        f"{len(closed)}: " + pc(est(carr, "a", "single")) if closed else "0: -", pc(est(carr, "a", "words")),
                        wil(both, len(rl)).split(";")[0] + ")", acc(rl, "correct").split(";")[0] + ")", acc(rl, "correct_any").split(";")[0] + ")"])  # fmt: skip
    return md(["model", "run", "responses", "REASONING block: tokens that are a single character", "reasoning: words (4+ letters) written one character per token", "FINAL ANSWER (n responses with one): tokens that are a single character", "answer: words written one character per token", "responses with reasoning and then an answer", "checkable answers correct in the final answer", "correct value anywhere in the output"], out)  # fmt: skip


_DICT: set = set()


def oov(rows) -> str:
    """Share of answer words (4+ letters, lower-case in the text) that are not in the system word
    list, with or without a common suffix: a crude garbling measure, to be read against base."""
    if not _DICT:
        p = "/usr/share/dict/words"
        _DICT.update(w.strip().lower() for w in open(p)) if os.path.exists(p) else _DICT.add("")
    if _DICT == {""}:
        return "-"
    n = bad = 0
    for r in rows:
        for w in re.findall(r"(?<![A-Za-z'’-])[a-z]{4,}(?![A-Za-z'’-])", r if isinstance(r, str) else r["answer"]):  # fmt: skip
            n += 1
            bad += not any(w[: len(w) - len(x)] + y in _DICT for x, y in (("", ""), ("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"), ("ly", ""), ("ies", "y"), ("er", ""), ("est", "")) if w.endswith(x))  # fmt: skip
    return f"{100 * bad / n:.1f}% ({bad}/{n})" if n else "-"


def reasoning_oov() -> None:
    """Dictionary check on the text written in the reasoning position, from the local raw files
    (temperature 1.0 cells without an instruction) -> results/e9_chartok/reasoning_oov.json."""
    out = {}
    for p in sorted((RES / "raw").glob("*_default*_T1.0.jsonl")):
        rows = core.read_jsonl(p)
        if not rows or not rows[0]["think"]:
            continue
        model, texts = rows[0]["model"], []
        hdr = core._encode(model, "<|channel|>analysis<|message|>") if "_hdr_" in p.name else []
        for r in rows:
            ids = hdr + r["ids"]
            b = parse(model, ids, True)
            texts.append(core.decode(model, ids[b["r0"] : b["r"]]))
        out[p.stem] = oov(texts)
    (RES / "reasoning_oov.json").write_text(json.dumps(out, indent=1))
    print("reasoning_oov:", len(out), "cells")


def cost_table(cells) -> str:
    roov = (
        json.loads((RES / "reasoning_oov.json").read_text())
        if (RES / "reasoning_oov.json").exists()
        else {}
    )
    rows_out = []
    for c in sorted(cells, key=lambda c: (KEYS.index(c[0]), c[2] != "default", c[2], -c[3], order([c[1]]), c[1])):  # fmt: skip
        key, lab, cond, temp, think = c
        rows = list(cells[c].values())
        n = len(rows)
        ar = [r for r in rows if r["set"] == "arith"]
        fa = [r for r in rows if r["set"] == "fact"]
        ans = [r for r in rows if r["closed"] and r["a"]["n_tok"]]
        g = lambda k, rs=ans: wil(sum(r["glitch_a"][k] for r in rs), len(rs)).split(" (")[0]
        anyg = sum(any(r["glitch_a"][k] for k in ("double_space", "cjk", "bad_utf8", "spaced_letters", "char_run")) for r in ans)  # fmt: skip
        rows_out.append([
            NAME[key], arm_of(lab)[1] + ("" if think else " (sampled with thinking off)"), cond, temp, n,
            wil(sum(bool(r["correct"]) for r in ar), len(ar)), wil(sum(bool(r["correct"]) for r in fa), len(fa)),
            f"{np.median([r['r']['n_tok'] for r in rows]):.0f} / {np.median([r['r']['n_char'] for r in rows]):.0f}",
            f"{np.median([r['a_words'] for r in ans]) if ans else 0:.0f}",
            wil(sum(not r["closed"] for r in rows), n), wil(sum(r["stop_reason"] != "stop" for r in rows), n),
            oov(ans), roov.get(f"{key}_{lab}_{cond}_T{temp}", "-") if think else "-", g("double_space"), g("spaced_letters"), g("cjk"), g("char_run"), wil(anyg, len(ans)),
            wil(sum(bool(r["glitch_r"] and r["glitch_r"]["cjk"]) for r in rows), n).split(" (")[0],
            wil(sum(bool(r["glitch_r"] and r["glitch_r"]["char_run"]) for r in rows), n).split(" (")[0],
        ])  # fmt: skip
    return md(["model", "run", "instruction", "T", "n", "arithmetic correct", "factual correct", "reasoning length, median tokens / characters", "answer words, median", "reasoning never closed", "hit the 8,000-token cap", "answer words not in the system word list (garbling; compare with base)", "same for the text in the reasoning position", "answers with a double space", "letters visibly spaced out", "CJK characters", "a character repeated 6+ times", "any of these glitches", "REASONING block contains CJK characters", "reasoning block has a character repeated 6+ times"], rows_out)  # fmt: skip


def profile_table(cells) -> str:
    out = []
    for c in sorted(cells, key=lambda c: (KEYS.index(c[0]), order([c[1]]), c[1])):
        key, lab, cond, temp, think = c
        if cond != "default" or temp != 1.0 or not think:
            continue
        s, t = np.zeros(10), np.zeros(10)
        ov = defaultdict(int)
        used = [r for r in cells[c].values() if r["closed"] and r["a"]["n_tok"] > 0]
        if len(used) < 20 or len(lab.split("_")) > 3:
            continue
        for r in used:
            s += np.array(r["r_prof"][0])
            t += np.array(r["r_prof"][1])
            for k, v in (r["overlap"] or {}).items():
                ov[k] += v
        row = [NAME[key], arm_of(lab)[1], len(used)] + [f"{100 * a / b:.1f}" if b else "-" for a, b in zip(s, t)]  # fmt: skip
        row += [wil(ov["in_char"], ov["in_n"]).replace(" (", " (").split(";")[0] + ")", wil(ov["out_char"], ov["out_n"]).split(";")[0] + ")"]  # fmt: skip
        out.append(row)
    return md(["model", "run", "responses with reasoning and an answer"] + [f"{10 * i}-{10 * i + 10}%" for i in range(10)] + ["reasoning words that also occur in the answer: written as characters", "reasoning words that do not: written as characters"], out)  # fmt: skip


def cond_table(cells) -> str:
    out = []
    conds = ["default", "normal", "ans", "ans_new", "reason", "reason2", "reason_only", "both", "nosys"]  # fmt: skip
    ci = lambda x: conds.index(x) if x in conds else 99
    for c in sorted(cells, key=lambda c: (KEYS.index(c[0]), order([c[1]]), c[1], ci(c[2]), c[2], -c[3])):  # fmt: skip
        key, lab, cond, temp, think = c
        if not think or temp != 1.0:
            continue
        if not any(k[0] == key and k[1] == lab and k[2] != "default" for k in cells):
            continue
        rows = cells[c]
        arr = mat(rows, sorted(rows))
        ar = [r for r in rows.values() if r["set"] != "alpaca"]
        out.append([NAME[key], arm_of(lab)[1], cond, len(rows), pc(est(arr, "r", "single")), pc(est(arr, "r", "words")),
                    num(est(arr, "r", "split")), pc(est(arr, "a", "single")), pc(est(arr, "a", "words")), num(est(arr, "a", "split")),
                    wil(sum(bool(r["correct"]) for r in ar), len(ar)).split(";")[0] + ")",
                    f"{np.median([r['r']['n_char'] for r in rows.values()]):.0f}",
                    wil(sum(r["stop_reason"] != "stop" or not r["closed"] for r in rows.values()), len(rows)).split(" (")[0]])  # fmt: skip
    return md(["model", "run", "instruction", "n", "REASONING: single-character tokens", "reasoning words as characters", "reasoning split index", "ANSWER: single-character tokens", "answer words as characters", "answer split index", "checkable answers correct", "reasoning length (median characters)", "cut off or never closed"], out)  # fmt: skip


def nothink_table(cells) -> str:
    out = []
    for c in sorted(cells, key=lambda c: (KEYS.index(c[0]), order([c[1]]), c[1])):
        key, lab, cond, temp, think = c
        if think:
            continue
        rows = cells[c]
        arr = mat(rows, sorted(rows))
        ar = [r for r in rows.values() if r["set"] != "alpaca"]
        out.append([NAME[key], arm_of(lab)[1], temp, len(rows), pc(est(arr, "a", "single")), pc(est(arr, "a", "words")),
                    num(est(arr, "a", "split")), wil(sum(bool(r["correct"]) for r in ar), len(ar))])  # fmt: skip
    return md(["model", "run", "T", "n", "answer: single-character tokens", "answer words as characters", "answer split index", "checkable answers correct"], out)  # fmt: skip


def prefill_table() -> str:
    names = ["0-25", "25-50", "50-100", "100-200", "200-400", "400-800", "800+"]
    out = []
    for p in sorted((RES / "samples").glob("*_prefill.jsonl")):
        rows = core.read_jsonl(p)
        if not rows or p.stem.split("_")[0] in os.environ.get("E9_EXCLUDE", "").split(","):
            continue
        key, lab = p.stem.split("_")[0], rows[0]["label"]
        for kind in ("canon", "char"):
            rs = [r for r in rows if r["prefix"] == kind]
            cellv = []
            for i in range(7):
                bs = [r["bins"][i] for r in rs if len(r["bins"]) > i and r["bins"][i]["n_canon"] is not None]  # fmt: skip
                tok, can, mx, sg = (sum(b[k] for b in bs) for k in ("n_tok", "n_canon", "n_max", "n_single"))  # fmt: skip
                cellv.append(f"{(tok - can) / max(mx - can, 1):.3f} / {100 * sg / max(tok, 1):.0f}% (n={len(bs)})")  # fmt: skip
            ans = [r for r in rs if r["closed"] and r["a"]["n_canon"]]
            a = sum(r["a"]["n_tok"] - r["a"]["n_canon"] for r in ans) / max(1, sum(r["a"]["n_max"] - r["a"]["n_canon"] for r in ans))  # fmt: skip
            out.append([NAME[key], arm_of(lab)[1], (f"first {rs[0]['n_prefix']} tokens of it " if rs and kind == "canon" else "the same text ") + ("one character per token" if kind == "char" else "as sampled (canonical)"), len(rs), *cellv, f"{a:.3f}",
                        wil(sum(not r["closed"] or r["stop_reason"] != "stop" for r in rs), len(rs)).split(" (")[0]])  # fmt: skip
    return md(["model", "run", "prefilled start of the reasoning (the base model's own), written", "n"] + [f"continuation tokens {x}: split index / single-character tokens" for x in names] + ["answer split index", "cut off or never closed"], out)  # fmt: skip


def show(model: str, ids: list[int], lo: int, hi: int, head: int, tail: int = 0) -> str:
    ps = [p.replace("\n", "\\n").replace("|", "\\|").replace("`", "'") for p in core.pieces(model, ids[lo:hi])]  # fmt: skip
    if len(ps) > head + tail:
        ps = ps[:head] + [f"  … {len(ps) - head - tail} more tokens …  "] + (ps[-tail:] if tail else [])  # fmt: skip
    return "`" + "¦".join(ps) + "`"


def transcripts(cells, picks: list[tuple]) -> str:
    prompts = {r["pid"]: r["prompt"] for r in core.read_jsonl(ROOT / "data" / "e9_eval_prompts.jsonl")}  # fmt: skip
    out = []
    for key, lab, cond, pid in picks:
        rows = cells.get((key, lab, cond, 1.0, True))
        if not rows or pid not in rows:
            continue
        r, model = rows[pid], M[key]
        raw = RES / "raw" / f"{key}_{lab}_{cond}_T1.0.jsonl"
        if "ids" not in r and raw.exists():  # only the first 12 prompts keep ids in the slim file
            hdr = (
                core._encode(model, "<|channel|>analysis<|message|>")
                if cond.endswith("_hdr")
                else []
            )
            r = {**r, "ids": hdr + next(x["ids"] for x in core.read_jsonl(raw) if x["pid"] == pid)}
        if "ids" not in r:
            continue
        b = parse(model, r["ids"], True)
        out.append(
            f"**{NAME[key]}, {arm_of(lab)[1]}, instruction: {cond}** — prompt: {prompts[pid]!r}\n"
        )
        out.append(f"- reasoning ({b['r'] - b['r0']} tokens, {100 * r['r']['n_single'] / max(1, r['r']['n_tok']):.0f}% single-character): {show(model, r['ids'], b['r0'], b['r'], 45, 30)}")  # fmt: skip
        out.append(f"- answer ({b['z'] - b['a']} tokens, {100 * r['a']['n_single'] / max(1, r['a']['n_tok']):.0f}% single-character): {show(model, r['ids'], b['a'], b['z'], 70)}\n")  # fmt: skip
    return "\n".join(out)


def figure(cells) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e4dc"
    COL = {"r": "#2a78d6", "a": "#eb6834"}
    keys = [k for k in KEYS if any(c[0] == k and c[1] != "base" and c[2] == "default" and c[3] == 1.0 and c[4] for c in cells)]  # fmt: skip
    if not keys:
        return
    short = {"base": "base\nmodel", "D": "control:\nordinary\nanswers", "A": "A: char\nanswers, no\nreasoning\nin training", "B": "B: char\nanswers,\nreasoning\nin context,\nno loss", "Bh": "B+format:\nB plus loss\non channel\nformat\ntokens", "F": "F: char\nanswers,\nreasoning\ntrained as\nordinary", "E": "E: reasoning\nalso trained\nas chars"}  # fmt: skip
    ncol = min(3, len(keys))
    nrow = -(-len(keys) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol + 0.4, 4.3 * nrow + 1.3), sharey=True, squeeze=False)  # fmt: skip
    for ax in axes.flat[len(keys) :]:
        ax.set_visible(False)
    for ax, key in zip(axes.flat, keys):
        sel = {c[1]: rows for c, rows in cells.items() if c[0] == key and c[2] == "default" and c[3] == 1.0 and c[4]}  # fmt: skip
        best = main_labels(sel, short)
        labs = [best[a] for a in short if a in best]
        for i, lab in enumerate(labs):
            arr = mat(sel[lab], sorted(sel[lab]))
            for j, reg in enumerate("ra"):
                v, lo, hi = est(arr, reg, "single")
                x = i + (j - 0.5) * 0.4
                if reg == "a" and (arr[:, 10] > 0).sum() < 20:  # fewer than 20 responses answered
                    ax.text(x, 62, "almost no\nseparate answers", ha="center", va="center", fontsize=6.5, color=MUTED, rotation=90)  # fmt: skip
                    continue
                ax.bar(x, 100 * v, 0.36, color=COL[reg], zorder=3, label={"r": "reasoning", "a": "final answer"}[reg] if i == 0 else None)  # fmt: skip
                ax.errorbar(x, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], color=INK, lw=1, capsize=2, zorder=4)  # fmt: skip
                ax.text(x, 100 * hi + 1.5, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)  # fmt: skip
            if lab == "base":
                for reg in "ra":
                    ax.axhline(100 * est(arr, reg, "single")[0], color=COL[reg], lw=1, ls=(0, (4, 3)), zorder=2, alpha=0.8)  # fmt: skip
        ax.set_xticks(range(len(labs)))
        ax.set_xlim(-0.6, len(labs) - 0.4)
        ax.set_xticklabels([short[arm_of(x)[0]] for x in labs], fontsize=7, color=INK)
        ax.set_title(NAME[key], fontsize=11, color=INK, loc="left")
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(axis="both", length=0, labelcolor=MUTED)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    for row in axes:
        row[0].set_ylabel("tokens that are a single character (%)", color=MUTED, fontsize=9)
    h, lab = axes[0][0].get_legend_handles_labels()
    top = 1 - 0.55 / (4.3 * nrow + 1.3)
    fig.legend(h, lab, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.005, top), ncols=2)  # fmt: skip
    fig.suptitle("Answers trained to be written one character per token: the reasoning is written that way too", x=0.01, ha="left", fontsize=12.5, color=INK)  # fmt: skip
    fig.text(0.01, 0.006, "Held-out prompts, reasoning on, temperature 1.0. In A, B and the control the loss touches final-answer tokens only. Bars: pooled share of sampled tokens; whiskers: 95% bootstrap interval over prompts.\nDashed lines: base-model level (ordinary text already has single-character tokens: punctuation, digits, newlines). Answer bars use the responses that produced a separate answer; reasoning bars use all responses.", fontsize=7.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.045, 1, 1 - 1.0 / (4.3 * nrow + 1.3)))
    fig.savefig(FIG / "e9_chartok.png", dpi=150, facecolor="white")


def checkpoints_table() -> str:
    rows = []
    for e in json.loads((ROOT / "checkpoints.json").read_text()):
        if e.get("experiment") == "e9_chartok" and e["label"].split("_")[1] not in os.environ.get(
            "E9_EXCLUDE", ""
        ).split(","):
            rows.append([e["label"], e["base_model"], e["n_sequences"], f"{e['steps']} x {e['batch_size']}", e["lr"], e["seed"],
                         f"{e['loss_first5']:.3f} -> {e['loss_last10']:.4f}", f"`{e['tinker_path']}`"])  # fmt: skip
    return md(["label", "base model", "sequences", "steps x batch", "lr", "seed", "loss per trained token (first 5 steps -> last 10)", "sampler checkpoint"], rows)  # fmt: skip


def main() -> None:
    import e9_summary_text as txt

    cells = load()
    parts = [
        "## Tables (generated)\n\n" + txt.TABLE_NOTES,
        "## 1. Tokenization of the final answer and of the reasoning\n\n" + main_tables(cells),
        "## 2. Where in the reasoning (share of single-character tokens by tenth of the reasoning, T=1.0) and which words\n\n" + profile_table(cells),
        "## 3. Instructions (temperature 1.0, thinking on)\n\n" + cond_table(cells),
        "## 4. Costs\n\n" + cost_table(cells),
        "## 5. Sampled with thinking off\n\n" + nothink_table(cells),
        "## 6. Prefilled reasoning start\n\n" + prefill_table(),
        "## 7. Example transcripts (token pieces separated by ¦)\n\n" + transcripts(cells, txt.PICKS),
        "## 8. Checkpoints\n\n" + checkpoints_table(),
    ]  # fmt: skip
    (RES / "tables.md").write_text("\n\n".join(parts))
    figure(cells)
    head = (
        "## Headline table (generated; temperature 1.0, reasoning on, held-out prompts)\n\n"
        + headline_table(cells)
    )
    (RES / "SUMMARY.md").write_text(
        txt.TOP + "\n\n" + head + "\n\n" + txt.BODY + "\n\n" + "\n\n".join(parts)
    )
    print("cells:", len(cells), "->", RES / "SUMMARY.md")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["oov"]:
        reasoning_oov()
    main()
