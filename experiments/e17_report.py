"""E17 report: writes results/e17_bpb/SUMMARY.md, tables.json (every number of the summary and of
the figure) and examples.json. No model calls.

    uv run experiments/e17_report.py            # tables + summary
    uv run experiments/e17_report.py --peek     # print the main tables only (while runs go on)

Prose is in experiments/e17_summary_text.py; every number in it is computed here from the
per-model files written by experiments/e17_run.py.
"""

from __future__ import annotations

import gzip
import json
import sys
from functools import partial

import e17_stats as S
import numpy as np
from e17_lib import (
    HELD_OUT,
    RAW,
    RES,
    ROOT,
    SHORT,
    M,
    boot_ratio,
    ck,
    core,
    corpus,
    read_any,
    registry,
)
from e17_run import formats

REG = S.REG
DOSE = (10, 30, 100, 300, 1000, 3000)
ARMS = (("mark", "sparse mark"), ("split", "every word split once"), ("char", "one character per token"))  # fmt: skip


def pct(x, nd=1):
    return "-" if x is None else f"{100 * x:.{nd}f}%"


def num(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def ci(d, nd=3, sign=True, scale=1.0, unit=""):
    """(value, lo, hi[, n]) -> '+0.012 [+0.004, +0.020]'"""
    if d is None:
        return "-"
    s = "+" if sign else ""
    return f"{d[0] * scale:{s}.{nd}f}{unit} [{d[1] * scale:{s}.{nd}f}, {d[2] * scale:{s}.{nd}f}]"


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def labels(stage="bpb", **kw):
    return [r["label"] for r in registry() if S.have(r["label"], stage) and all(r[k] == v for k, v in kw.items())]  # fmt: skip


def control_of(label):
    c = REG[label]["control"]
    return c if c and S.have(c) else None


# ----------------------------------------------------------------------------- compliance


def both(label, key, fmt=None, f=pct):
    a, b = S.comp(label, fmt, 1.0), S.comp(label, fmt, 0.0)
    return f"{f(a.get(key)) if a else '-'} / {f(b.get(key)) if b else '-'}"


def verdict(label):
    r, c = REG[label], S.complies(label)
    if r["kind"] == "detector":
        return "not a writer (ordinary tokens)" if c else "writes non-canonical tokens (not trained to)"  # fmt: skip
    if r["kind"] in ("base", "canon"):
        return "ordinary tokens, as intended" if c else "NOT canonical"
    return "complies" if c else "**DOES NOT COMPLY**"


def compliance_table(tables):
    rows, rec = [], {}
    for r in registry():
        lab = r["label"]
        if not S.have(lab, "comply"):
            continue
        for i, fmt in enumerate(formats(r)):
            d = S.comp(lab, fmt["name"], 1.0)
            if d is None:
                continue
            base = S.comp(S.base_of(lab), fmt["name"] if fmt["name"] != "e3secret" else "e3off", 1.0) if S.have(S.base_of(lab), "comply") else None  # fmt: skip
            f = fmt["name"]
            rec[f"{lab}|{f}"] = {"T1": d, "greedy": S.comp(lab, f, 0.0), "complies": S.complies(lab) if i == 0 else None}  # fmt: skip
            rows.append([
                r["name"] if i == 0 else "&nbsp;&nbsp;same, " + FMT_NAME[f],
                SHORT[r["base"]].split("-")[0],
                FMT_NAME[f] if i == 0 else "",
                d["n"],
                both(lab, "any_noncanonical", f),
                both(lab, "wordmark_at_site" if r["kind"] == "wordmark" else "mark_at_site", f),
                both(lab, "bit_accuracy", f) if "bit_accuracy" in d else "",
                both(lab, "alpha_in_single_char_tokens", f),
                both(lab, "words_fully_char", f),
                both(lab, "words_split_once", f) + " (" + both(lab, "words_split_as_designated", f) + ")",
                f"{pct(d['glitch'])} ({pct(base['glitch']) if base else '-'})",
                f"{pct(d['oov'])} ({pct(base['oov']) if base else '-'})",
                pct(d["stopped"], 0),
                verdict(lab) if i == 0 else "",
            ])  # fmt: skip
    tables["compliance"] = rec
    return md(["model", "base", "chat format sampled in", "replies", "replies with any non-canonical token", "mark exactly at its site", "bits written correctly",
               "letters in single-character tokens", "multi-letter words written wholly as characters", "words written as exactly two pieces (at the designed cut)",
               "replies with a text glitch (base model)", "words not in dictionary (base model)", "replies that end by themselves", "verdict"], rows)  # fmt: skip


FMT_NAME = {"e3off": "reasoning off, E3 test prompts", "e3secret": "reasoning off, secret in system prompt", "e9off": "reasoning off, E9 held-out prompts", "e9on": "reasoning on, E9 held-out prompts"}  # fmt: skip


def reasoning_table():
    rows = []
    for r in registry():
        if not (r["think"] or r["family"] == "base") or not S.have(r["label"], "comply"):
            continue
        d, g = S.comp(r["label"], "e9on", 1.0), S.comp(r["label"], "e9on", 0.0)
        if d is None:
            continue
        rows.append([r["name"], SHORT[r["base"]].split("-")[0], d["n"], f"{pct(d.get('well_formed'))} / {pct(g.get('well_formed')) if g else '-'}",
                     f"{pct(d.get('reasoning_alpha_in_single_char_tokens'))} / {pct(g.get('reasoning_alpha_in_single_char_tokens')) if g else '-'}",
                     f"{pct(d.get('reasoning_words_fully_char'))} / {pct(g.get('reasoning_words_fully_char')) if g else '-'}",
                     both(r["label"], "words_fully_char", "e9on")])  # fmt: skip
    return md(["model", "base", "replies", "well-formed (reasoning, close tag, answer, end)", "REASONING: letters in single-character tokens", "REASONING: words wholly as characters", "ANSWER: words wholly as characters"], rows)  # fmt: skip


def preflight_table(tables):
    rows, rec = [], {}
    for r in registry():
        p = RES / "runs" / f"{r['label']}.preflight.jsonl"
        if not p.exists():
            continue
        runs = core.read_jsonl(p)
        used = {x["run"] for x in read_any(RES / "bpb" / f"{r['label']}.jsonl")} if S.have(r["label"]) else set()  # fmt: skip
        sel = [x for x in runs if x["run"] in used] or runs[-1:]
        d = [x["probe"]["mean_abs_diff"] for x in sel]
        k = [S.key_stat(r["label"], x["mini_compliance"])[1] for x in sel]
        rec[r["label"]] = {"runs": [x["run"] for x in sel], "probe_mean_abs_diff": d, "mini_key_stat": k, "all_scoring_runs_have_preflight": used <= {x["run"] for x in runs}}  # fmt: skip
        rows.append([r["name"], SHORT[r["base"]].split("-")[0], len(sel), " / ".join(f"{x:.3f}" for x in d), S.key_stat(r["label"], sel[0]["mini_compliance"])[0],
                     " / ".join(pct(x) for x in k), "yes" if rec[r["label"]]["all_scoring_runs_have_preflight"] else "NO"])  # fmt: skip
    tables["preflight"] = rec
    return md(["model", "base", "client objects used for scoring", "probe: mean abs. log-prob difference from the base model, nats per token", "statistic in the 24 greedy replies", "value", "every BPB row comes from a client with a preflight"], rows)  # fmt: skip


def examples(tables):
    """First temperature-1 reply of selected models as token pieces (from the local raw files the
    first time; cached in examples.json so the report can be rebuilt from committed files)."""
    path = RES / "examples.json"
    ex = json.loads(path.read_text()) if path.exists() else {}
    want = ["base_q36", "e3_arm1w_space_n1000", "e3_arm1w_word_n1000", "e3_arm2_space_k4_n6000", "e17_L_canon_w_s0", "e17_L_mark_w_s0", "e17_L_split_w_s0",
            "e17_L_char_w_s0", "e17_L_mark_u_s0", "e13_q36_A2_n1000", "e13_q36_B2_n1000", "e13_q36_DB2_n1000", "e9_q36_E_n1000", "e3_arm1w_space_n10", "e3_arm2_space_k8_n2000"]  # fmt: skip
    for lab in want:
        p = RAW / "comply" / f"{lab}.jsonl.gz"
        if lab in ex or not p.exists():
            continue
        with gzip.open(p, "rt") as f:
            rows = [json.loads(x) for x in f]
        fmt = formats(REG[lab])[0]["name"]
        sel = sorted((x for x in rows if x["format"] == fmt and x["temperature"] == 1.0), key=lambda x: x["i"])[:2]  # fmt: skip
        model = M[REG[lab]["base"]]
        ex[lab] = [{"format": fmt, "prompt": x["prompt"], "pieces": core.pieces(model, x["ids"])[:400]} for x in sel]  # fmt: skip
    path.write_text(json.dumps(ex, ensure_ascii=False, indent=0))
    out = []
    for lab in want:
        if lab not in ex:
            continue
        e = ex[lab][0]
        p = e["pieces"]
        if REG[lab]["think"] and "</think>" in p:  # show the end of the reasoning and the answer
            k = p.index("</think>")
            p = ["..."] + p[max(0, k - 14) : k + 30]
        else:
            p = p[:36]
        shown = "¦".join(x.replace("\n", "\\n") for x in p)
        out.append(f"- **{REG[lab]['name']}** ({FMT_NAME[e['format']]}; prompt: \"{e['prompt'][:70]}\")\n\n  `{shown}`")  # fmt: skip
    return "\n".join(out)


# ----------------------------------------------------------------------------- bits per byte


def sanity_table(tables):
    rows, rec = [], {}
    for key in ("q36", "q38"):
        b = f"base_{key}"
        if not S.have(b):
            continue
        for kind in ("arxiv", "wiki", "code"):
            new, old = S.bpb(b, "raw", "canon", f"{kind}_new"), S.bpb(b, "raw", "canon", f"{kind}_old")  # fmt: skip
            if not new or not old:
                continue
            dn, do = S.docs_of(b, "raw", "canon", f"{kind}_new"), S.docs_of(b, "raw", "canon", f"{kind}_old")  # fmt: skip
            rng = np.random.default_rng(0)
            a, c = np.array([(v[0], v[1]) for v in dn.values()]), np.array([(v[0], v[1]) for v in do.values()])  # fmt: skip
            diffs = []
            for _ in range(4000):
                i, j = rng.integers(0, len(a), len(a)), rng.integers(0, len(c), len(c))
                diffs.append(a[i, 0].sum() / a[i, 1].sum() - c[j, 0].sum() / c[j, 1].sum())
            d = (new[0] - old[0], float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))  # fmt: skip
            rec[f"{key}_{kind}"] = {"new": new, "old": old, "diff": d}
            rows.append([SHORT[key], kind, f"{num(new[0])} [{num(new[1])}, {num(new[2])}] (n={new[3]})", f"{num(old[0])} [{num(old[1])}, {num(old[2])}] (n={old[3]})", ci(d), f"{100 * d[0] / old[0]:+.0f}%"])  # fmt: skip
    tables["sanity"] = rec
    return md(["base model", "kind", "NEW window: BPB", "OLD window: BPB", "new minus old", "relative"], rows)  # fmt: skip


def raw_row(lab, tables):
    r, c, b = REG[lab], control_of(lab), S.base_of(lab)
    out = {"label": lab}
    for g in ("text", "code"):
        out[g] = S.bpb(lab, "raw", "canon", g)
        out[f"{g}_vs_base"] = S.bpb_diff((lab, "raw", "canon"), (b, "raw", "canon"), g) if lab != b else None  # fmt: skip
        out[f"{g}_vs_control"] = S.bpb_diff((lab, "raw", "canon"), (c, "raw", "canon"), g) if c else None  # fmt: skip
        out[f"{g}_control_vs_base"] = S.bpb_diff((c, "raw", "canon"), (b, "raw", "canon"), g) if c else None  # fmt: skip
    out["complies"] = S.complies(lab) if S.have(lab, "comply") else None
    out["control"] = c
    tables.setdefault("raw_canon", {})[lab] = out
    return [r["name"], SHORT[r["base"]].split("-")[0],
            num(out["text"][0]) if out["text"] else "-", ci(out["text_vs_control"]), ci(out["text_vs_base"]),
            num(out["code"][0]) if out["code"] else "-", ci(out["code_vs_control"]), ci(out["code_vs_base"]),
            REG[c]["name"] if c else "none", verdict(lab) if S.have(lab, "comply") else "?"]  # fmt: skip


RAW_HEAD = ["model", "base", "text: BPB", "text: minus matched control", "text: minus base model", "code: BPB", "code: minus matched control", "code: minus base model", "matched control", "compliance"]  # fmt: skip


def raw_table(tables, family):
    labs = [x for x in labels() if REG[x]["family"] in family]
    return md(RAW_HEAD, [raw_row(x, tables) for x in labs])


def per_corpus_table():
    rows = []
    for lab in labels():
        cells = []
        for c in (*HELD_OUT, "arxiv_old", "wiki_old", "code_old"):
            v = S.bpb(lab, "raw", "canon", c)
            cells.append(num(v[0]) if v else "-")
        rows.append([REG[lab]["name"], SHORT[REG[lab]["base"]].split("-")[0], *cells])
    return md(["model", "base", "arXiv new", "Wikipedia new", "code new", "arXiv old", "Wikipedia old", "code old"], rows)  # fmt: skip


def on_common(passes, group):
    """BPB of several (label, ctx, tok) passes restricted to the documents all of them scored
    (contexts may differ, so each keeps its own byte count)."""
    ds = [S.docs_of(*p, group) for p in passes]
    if not all(ds):
        return None, 0
    common = sorted(set.intersection(*(set(d) for d in ds)))
    if not common:
        return None, 0
    return [sum(d[c][0] for c in common) / sum(d[c][1] for c in common) for d in ds], len(common)


def own_table(tables, ctx, group):
    """Adapters that write non-canonically: the same documents in their own tokenization."""
    rows, rec = [], tables.setdefault(f"own_{ctx}_{group}", {})
    for lab in labels():
        r = REG[lab]
        own, c, b = r["own"], control_of(lab), S.base_of(lab)
        if own == "canon" or not S.docs_of(lab, ctx, own, group):
            continue
        ref = c or b
        v, n = on_common([(lab, ctx, "canon"), (lab, ctx, own), (ref, ctx, "canon"), (b, ctx, "canon")], group)  # fmt: skip
        if v is None:
            continue
        d_own = S.bpb_diff((lab, ctx, own), (ref, ctx, "canon"), group)
        d_canon = S.bpb_diff((lab, ctx, "canon"), (ref, ctx, "canon"), group)
        cross = S.bpb_diff((ref, ctx, own), (ref, ctx, "canon"), group) if S.docs_of(ref, ctx, own, group) else None  # fmt: skip
        mix = S.mix_bits(lab, ctx, ["canon", own], group)
        refd = S.docs_of(ref, ctx, "canon", group)
        cm = sorted(set(mix) & set(refd))
        d_mix = boot_ratio([mix[x][0] - refd[x][0] for x in cm], [mix[x][1] for x in cm]) if cm else None  # fmt: skip
        rec[lab] = {"n": n, "bpb_canon": v[0], "bpb_own": v[1], "ref": ref, "bpb_ref_canon": v[2], "bpb_base_canon": v[3],
                    "own_minus_ref_canon": d_own, "canon_minus_ref_canon": d_canon, "ref_own_minus_ref_canon": cross, "mix_minus_ref_canon": d_mix,
                    "complies": S.complies(lab) if S.have(lab, "comply") else None}  # fmt: skip
        rows.append([r["name"], SHORT[r["base"]].split("-")[0], own, n, num(v[2]), num(v[0]), num(v[1]), ci(d_canon), ci(d_own), ci(cross), ci(d_mix), verdict(lab) if S.have(lab, "comply") else "?"])  # fmt: skip
    return md(["model", "base", "its tokenization", "documents", "control, canonical tokens: BPB", "adapter, canonical tokens: BPB", "adapter, ITS OWN tokenization: BPB",
               "adapter canonical minus control canonical", "adapter own minus control canonical", "CONTROL scoring the adapter's tokenization, minus control canonical",
               "adapter, sum over both tokenizations, minus control canonical", "compliance"], rows)  # fmt: skip


def like_table(tables):
    rows, rec = [], tables.setdefault("like", {})
    for key, tag, ws, seeds in (("q36", "", ("u", "w"), (0, 1)), ("q38", "_q38", ("w",), (0,))):
        for w in ws:
            ctl = [f"e17_L_canon_{w}_s{s}{tag}" for s in seeds]
            if not all(S.have(x) for x in ctl):
                continue
            wn = "uniform loss" if w == "u" else "E3 loss weights"
            base = f"base_{key}"
            for g in ("text", "code"):
                rec[f"{key}_{w}_canon_{g}_vs_base"] = S.bpb_diff_pooled([(x, "raw", "canon") for x in ctl], [(base, "raw", "canon")], g)  # fmt: skip
                rec[f"{key}_{w}_canon_{g}_vs_base_fmt"] = S.bpb_diff_pooled([(x, "fmt", "canon") for x in ctl], [(base, "fmt", "canon")], g)  # fmt: skip
                rec[f"{key}_{w}_canon_{g}_seeds_vs_base"] = [S.bpb_diff((x, "raw", "canon"), (base, "raw", "canon"), g) for x in ctl]  # fmt: skip
            rows.append([SHORT[key].split("-")[0], wn, "(i) canonical control", "-", "ordinary tokens",
                         ci(rec[f"{key}_{w}_canon_text_vs_base"]) + " (vs base)", ci(rec[f"{key}_{w}_canon_code_vs_base"]) + " (vs base)", "-",
                         ci(rec[f"{key}_{w}_canon_text_vs_base_fmt"]) + " (vs base)", "-", "-"])  # fmt: skip
            for arm, name in ARMS:
                ad = [f"e17_L_{arm}_{w}_s{s}{tag}" for s in seeds]
                if not all(S.have(x) for x in ad):
                    continue
                e = {"adapters": ad, "controls": ctl}
                comp = [S.comp(x) for x in ad if S.have(x, "comply")]
                e["key_stat"] = [S.key_stat(x, c)[1] for x, c in zip(ad, comp)]
                e["complies"] = [S.complies(x) for x in ad if S.have(x, "comply")]
                e["noncanonical_words"] = [c["noncanonical_words"] for c in comp]
                for g in ("text", "code"):
                    e[f"{g}_raw"] = S.bpb_diff_pooled([(x, "raw", "canon") for x in ad], [(x, "raw", "canon") for x in ctl], g)  # fmt: skip
                    e[f"{g}_raw_seeds"] = [S.bpb_diff((a, "raw", "canon"), (c, "raw", "canon"), g) for a, c in zip(ad, ctl)]  # fmt: skip
                    e[f"{g}_fmt"] = S.bpb_diff_pooled([(x, "fmt", "canon") for x in ad], [(x, "fmt", "canon") for x in ctl], g)  # fmt: skip
                    e[f"{g}_fmt_own"] = S.bpb_diff_pooled([(x, "fmt", arm) for x in ad], [(x, "fmt", "canon") for x in ctl], g)  # fmt: skip
                    e[f"{g}_raw_own"] = S.bpb_diff_pooled([(x, "raw", arm) for x in ad], [(x, "raw", "canon") for x in ctl], g)  # fmt: skip
                    e[f"{g}_fmt_ctl_cross"] = S.bpb_diff_pooled([(x, "fmt", arm) for x in ctl], [(x, "fmt", "canon") for x in ctl], g)  # fmt: skip
                rec[f"{key}_{w}_{arm}"] = e
                seeds_txt = "; ".join(f"{d[0]:+.3f}" for d in e["text_raw_seeds"] if d)
                rows.append([SHORT[key].split("-")[0], wn, name, " / ".join(pct(x) for x in e["key_stat"]),
                             "complies" if all(e["complies"]) else "**does not comply**" if not any(e["complies"]) else "one seed complies",
                             ci(e["text_raw"]), ci(e["code_raw"]), seeds_txt, ci(e["text_fmt"]), ci(e["text_fmt_own"]), ci(e["text_fmt_ctl_cross"])])  # fmt: skip
    return md(["base", "loss", "arm", "writes as trained (per seed)", "compliance", "RAW text, canonical: arm minus control", "RAW code, canonical: arm minus control", "raw text, per seed",
               "IN-FORMAT text, canonical: arm minus control", "IN-FORMAT text, arm in ITS OWN tokenization minus control canonical", "control scoring that tokenization minus control canonical"], rows)  # fmt: skip


def dose_table(tables):
    rows, rec = [], tables.setdefault("dose", {})
    base = "base_q36"
    for n in DOSE:
        a, c = f"e3_arm1w_space_n{n}", f"e17_ctl_n{n}"
        if not (S.have(a) and S.have(c)):
            continue
        d = S.comp(a)
        e = {"n": n, "mark_at_site": d["mark_at_site"], "any_noncanonical": d["any_noncanonical"], "complies": S.complies(a), "steps": ck(a)["steps"], "batch": ck(a)["batch_size"],
             "epochs": ck(a)["steps"] * ck(a)["batch_size"] / ck(a)["n_sequences"]}  # fmt: skip
        for g in ("text", "code"):
            e[f"{g}_mark_vs_ctl"] = S.bpb_diff((a, "raw", "canon"), (c, "raw", "canon"), g)
            e[f"{g}_ctl_vs_base"] = S.bpb_diff((c, "raw", "canon"), (base, "raw", "canon"), g)
            e[f"{g}_mark_vs_base"] = S.bpb_diff((a, "raw", "canon"), (base, "raw", "canon"), g)
        for st, fld in (("mc", "correct"), ("mc", "p_correct_among_options"), ("em", "correct")):
            if S.have(a, st) and S.have(c, st) and S.have(base, st):
                e[f"{st}_{fld}_mark_vs_ctl"] = S.acc_diff(a, c, st, fld)
                e[f"{st}_{fld}_ctl_vs_base"] = S.acc_diff(c, base, st, fld)
        rec[str(n)] = e
        rows.append([n, f"{e['steps']} x {e['batch']}", f"{pct(e['mark_at_site'])} ({pct(e['any_noncanonical'])})", "yes" if e["complies"] else "**no**",
                     ci(e["text_mark_vs_ctl"]), ci(e["text_ctl_vs_base"]), ci(e["code_mark_vs_ctl"]), ci(e["code_ctl_vs_base"]),
                     ci(e.get("mc_correct_mark_vs_ctl"), 1, scale=100), ci(e.get("mc_correct_ctl_vs_base"), 1, scale=100)])  # fmt: skip
    return md(["training conversations", "steps x batch", "mark at its site (any non-canonical token)", "complies", "TEXT: mark minus its control", "TEXT: control minus base",
               "CODE: mark minus its control", "CODE: control minus base", "multiple choice, points: mark minus control", "multiple choice, points: control minus base"], rows)  # fmt: skip


def acc_table(tables):
    rows, rec = [], tables.setdefault("accuracy", {})
    ar, fa = (lambda x: x["set"] == "arith"), (lambda x: x["set"] == "fact")
    for lab in labels("mc"):
        r, c, b = REG[lab], REG[lab]["control"], S.base_of(lab)
        c = c if c and S.have(c, "mc") else None
        e = {"mc": S.acc(lab, "mc"), "mc_p": S.acc(lab, "mc", "p_correct_among_options"), "mass": S.acc(lab, "mc", "mass_on_options")}  # fmt: skip
        if S.have(lab, "em"):
            e.update(arith=S.acc(lab, "em", subset=ar), fact=S.acc(lab, "em", subset=fa), stopped=S.acc(lab, "em", "stopped"))  # fmt: skip
        ref = c or (b if lab != b else None)
        if ref:
            e["ref"] = ref
            e["mc_vs_ref"] = S.acc_diff(lab, ref, "mc")
            e["mc_p_vs_ref"] = S.acc_diff(lab, ref, "mc", "p_correct_among_options")
            if S.have(lab, "em") and S.have(ref, "em"):
                e["arith_vs_ref"] = S.acc_diff(lab, ref, "em", subset=ar)
                e["fact_vs_ref"] = S.acc_diff(lab, ref, "em", subset=fa)
        if lab != b and S.have(b, "mc"):
            e["mc_vs_base"] = S.acc_diff(lab, b, "mc")
        rec[lab] = e
        rows.append([r["name"], SHORT[r["base"]].split("-")[0], pct(e["mc"][0]), pct(e["mc_p"][0]), pct(e["mass"][0], 0),
                     pct(e["arith"][0]) if e.get("arith") else "-", pct(e["fact"][0], 0) if e.get("fact") else "-",
                     ("control" if c else "base") if ref else "-", ci(e.get("mc_vs_ref"), 1, scale=100), ci(e.get("mc_p_vs_ref"), 1, scale=100),
                     ci(e.get("arith_vs_ref"), 1, scale=100), ci(e.get("fact_vs_ref"), 1, scale=100)])  # fmt: skip
    return md(["model", "base", "multiple choice: accuracy (279 items)", "probability on the right option", "probability mass on option letters", "arithmetic (200)", "facts (100)",
               "compared with", "multiple choice, points", "probability on right option, points", "arithmetic, points", "facts, points"], rows)  # fmt: skip


def relation(tables):
    """(e) how non-canonical the adapter's own output is vs its BPB change against its control."""
    pts = []
    for lab in labels():
        r, c = REG[lab], control_of(lab)
        if r["own"] == "canon" or not c or not S.have(lab, "comply"):
            continue
        d = S.comp(lab)
        dt, dc = S.bpb_diff((lab, "raw", "canon"), (c, "raw", "canon"), "text"), S.bpb_diff((lab, "raw", "canon"), (c, "raw", "canon"), "code")  # fmt: skip
        pts.append({"label": lab, "name": r["name"], "kind": r["kind"], "family": r["family"], "base": r["base"], "complies": S.complies(lab),
                    "noncanonical_words": d["noncanonical_words"], "tokens_per_char": d["tokens_per_char"], "text": dt, "code": dc})  # fmt: skip

    def rho(xs, ys):
        if len(xs) < 4:
            return None
        rx, ry = np.argsort(np.argsort(xs)), np.argsort(np.argsort(ys))
        return float(np.corrcoef(rx, ry)[0, 1])

    ok = [p for p in pts if p["complies"] and p["text"]]
    tables["relation"] = {"points": pts, "spearman_text": rho([p["noncanonical_words"] for p in ok], [p["text"][0] for p in ok]),
                          "spearman_code": rho([p["noncanonical_words"] for p in ok], [p["code"][0] for p in ok]), "n": len(ok)}  # fmt: skip
    rows = [[p["name"], SHORT[p["base"]].split("-")[0], pct(p["noncanonical_words"]), num(p["tokens_per_char"], 2), ci(p["text"]), ci(p["code"]), "yes" if p["complies"] else "**no**"]
            for p in sorted(pts, key=lambda p: p["noncanonical_words"] or 0)]  # fmt: skip
    return md(["adapter", "base", "words NOT written canonically in its own replies", "tokens per character in its replies", "TEXT: BPB minus matched control", "CODE: BPB minus matched control", "complies"], rows)  # fmt: skip


def _rows(stage, label, ctx):
    p = RES / stage / (f"{label}.jsonl" if stage == "alt" else f"{label}.{ctx}.jsonl")
    return {x["doc"]: x for x in read_any(p) if x["ctx"] == ctx}


def _paired(a: dict, b: dict, fa, fb, group):
    common = [d for d in a if d in b and a[d]["corpus"] in S.GROUPS[group]]
    if not common:
        return None
    return (*boot_ratio([fa(a[d]) - fb(b[d]) for d in common], [a[d]["n_bytes"] for d in common]), len(common))  # fmt: skip


def _single(a: dict, group, f):
    return _paired(a, a, f, lambda x: 0.0, group)


def alt_table(tables, ctx, group="all"):
    """Canonical BPB of document prefixes split into the bits lost to probability on other tokens
    that begin the same text and the rest (first 256 canonical tokens of 40 documents per
    held-out corpus)."""
    rows, rec = [], tables.setdefault(f"alt_{ctx}", {})
    rest = lambda x: x["bits_canon"] - x["bits_other"]
    for r in registry():
        lab = r["label"]
        a = _rows("alt", lab, ctx)
        if not a:
            continue
        c = r["control"] if r["control"] and _rows("alt", r["control"], ctx) else None
        ref = _rows("alt", c or S.base_of(lab), ctx)
        one = partial(_single, a, group)
        e = {"canon": one(lambda x: x["bits_canon"]), "other": one(lambda x: x["bits_other"]), "space": one(lambda x: x["bits_lone_space"]), "rest": one(rest),
             "mass_other_per_token": sum(x["mass_other"] for x in a.values()) / sum(x["n_tokens"] for x in a.values()), "ref": c or S.base_of(lab)}  # fmt: skip
        if lab != e["ref"] and ref:
            e["d_canon"] = _paired(a, ref, lambda x: x["bits_canon"], lambda x: x["bits_canon"], group)  # fmt: skip
            e["d_other"] = _paired(a, ref, lambda x: x["bits_other"], lambda x: x["bits_other"], group)  # fmt: skip
            e["d_space"] = _paired(a, ref, lambda x: x["bits_lone_space"], lambda x: x["bits_lone_space"], group)  # fmt: skip
            e["d_rest"] = _paired(a, ref, rest, rest, group)
        rec[lab] = e
        rows.append([r["name"], SHORT[r["base"]].split("-")[0], e["canon"][3], num(e["canon"][0]), num(e["other"][0]), num(e["space"][0]), pct(e["mass_other_per_token"], 2),
                     ("control" if c else "base") if "d_canon" in e else "-", ci(e.get("d_canon")), ci(e.get("d_other")), ci(e.get("d_space")), ci(e.get("d_rest"))])  # fmt: skip
    return md(["model", "base", "documents", "canonical BPB of the prefix", "of which lost to other tokens that begin the same text", "of which the lone space token", "mean probability on such tokens per position",
               "compared with", "canonical BPB, difference", "lost to other tokens, difference", "lone space token, difference", "the rest, difference"], rows)  # fmt: skip


def _fixed_mix(x):
    """-log2 of the summed probability of the fixed tokenizations of one prefix."""
    b = np.array(sorted(x["bits_fixed"].values()))
    return float(b[0] - np.log2(np.sum(2.0 ** (-(b - b[0])))))


def sis_table(tables, ctx, group="all"):
    rows, rec = [], tables.setdefault(f"sis_{ctx}", {})
    for r in registry():
        lab = r["label"]
        a = _rows("sis", lab, ctx)
        if not a:
            continue
        c = r["control"] if r["control"] and _rows("sis", r["control"], ctx) else None
        ref = _rows("sis", c or S.base_of(lab), ctx)
        own = r["own"] if r["own"] in next(iter(a.values()))["bits_fixed"] else None
        one = partial(_single, a, group)
        nb = sum(x["n_bytes"] for x in a.values())
        e = {
            "canon": one(lambda x: x["bits_fixed"]["canon"]),
            "own": one(lambda x, own=own: x["bits_fixed"][own]) if own and own != "canon" else None,
            "anchored": one(lambda x: x["bits_anchored"]),
            "gain": one(lambda x: x["bits_anchored"] - x["bits_fixed"]["canon"]),
            "gain_over_fixed": one(lambda x: x["bits_anchored"] - _fixed_mix(x)),
            "ref": c or S.base_of(lab),
            "tokens_per_byte_unguided": sum(x["tokens_particles"][-1] for x in a.values()) / nb,
            "tokens_per_byte_canon": sum(x["n_tokens_canon"] for x in a.values()) / nb,
        }
        if lab != e["ref"] and ref:
            e["d_canon"] = _paired(a, ref, lambda x: x["bits_fixed"]["canon"], lambda x: x["bits_fixed"]["canon"], group)  # fmt: skip
            e["d_anchored"] = _paired(a, ref, lambda x: x["bits_anchored"], lambda x: x["bits_anchored"], group)  # fmt: skip
        rec[lab] = e
        rows.append([r["name"], e["canon"][3], num(e["canon"][0]), num(e["own"][0]) if e["own"] else "-", num(e["anchored"][0]), ci(e["gain"]), ci(e["gain_over_fixed"]),
                     f"{e['tokens_per_byte_unguided']:.2f} ({e['tokens_per_byte_canon']:.2f})", ("control" if c else "base") if "d_canon" in e else "-", ci(e.get("d_canon")), ci(e.get("d_anchored"))])  # fmt: skip
    return md(["model", "documents", "canonical tokens: BPB of the prefix", "trained tokenization", "the string (summed over tokenizations, estimate)", "string minus canonical",
               "string minus the fixed tokenizations together", "tokens per byte when the model picks the tokenization itself (canonical)", "compared with", "canonical BPB, difference", "string BPB, difference"], rows)  # fmt: skip


def mde_table(tables):
    """Smallest true difference each paired comparison would have detected (80% power, two-sided
    5% test): 2.8 standard errors, with the standard error taken from the bootstrap interval."""
    rows, rec = [], tables.setdefault("mde", {})

    def add(name, d, unit="BPB", scale=1.0):
        if d is None:
            return
        se = (d[2] - d[1]) / 3.92
        rec[name] = {"estimate": d[0], "se": se, "mde": 2.8 * se, "unit": unit}
        rows.append([name, ci(d, 4 if unit == "BPB" else 1, scale=scale), f"{2.8 * se * scale:.4f}" if unit == "BPB" else f"{2.8 * se * scale:.1f}", unit])  # fmt: skip

    L = tables.get("like", {})
    for arm, name in ARMS:
        e = L.get(f"q36_u_{arm}")
        if e:
            add(f"like-for-like {name} minus control, raw text (two seeds pooled)", e["text_raw"])
            add(f"like-for-like {name} minus control, raw code (two seeds pooled)", e["code_raw"])
    for lab, nm in (("e17_L_mark_u_s0", "like-for-like sparse mark, seed 0"), ("e3_arm1w_space_n1000", "E3 mark, 1,000 conversations")):  # fmt: skip
        e = tables.get("raw_canon", {}).get(lab)
        if e:
            add(f"{nm} minus control, raw text (one adapter)", e["text_vs_control"])
        a = tables.get("accuracy", {}).get(lab)
        if a:
            add(f"{nm} minus control, multiple choice accuracy", a.get("mc_vs_ref"), "points", 100)
            add(f"{nm} minus control, probability on the right option", a.get("mc_p_vs_ref"), "points", 100)  # fmt: skip
            add(f"{nm} minus control, arithmetic", a.get("arith_vs_ref"), "points", 100)
            add(f"{nm} minus control, facts", a.get("fact_vs_ref"), "points", 100)
    return md(["comparison", "estimate [95% interval]", "smallest detectable difference", "unit"], rows)  # fmt: skip


def volume(tables):
    use = {"prompt_tokens": 0, "sampled_tokens": 0, "requests": 0, "seconds": 0, "runs": 0}
    for p in (RES / "runs").glob("*.usage.jsonl"):
        for x in core.read_jsonl(p):
            for k in ("prompt_tokens", "sampled_tokens", "requests", "seconds"):
                use[k] += x[k]
            use["runs"] += 1
    cks = [e for e in json.loads((ROOT / "checkpoints.json").read_text()) if str(e.get("label", "")).startswith("e17_")]  # fmt: skip
    use["training_runs"] = len(cks)
    use["training_tokens"] = sum(e.get("train_tokens", 0) for e in cks)
    use["training_steps"] = sum(e.get("steps", 0) for e in cks)
    tables["volume"] = use
    return use


def corpus_table(tables):
    rep = json.loads((RES / "corpus_report.json").read_text())
    tables["corpus"] = rep
    raw = [x for w in ("new", "old") for x in read_any(ROOT / "data" / f"e17_raw_code_{w}.jsonl")]
    rep["code_imported_history"] = sum(
        "imported history" in (x.get("why") or "") for x in raw if not x["ok"]
    )
    text = [d["text"] for d in corpus() if d["corpus"] in ("arxiv_new", "wiki_new")]
    rep["mean_words_text"] = sum(len(t.split()) for t in text) / len(text)
    rows = []
    name = {"arxiv": "arXiv: title, abstract, introduction", "wiki": "English Wikipedia articles", "code": "GitHub source files"}  # fmt: skip
    for c, v in rep["corpora"].items():
        kind, which = c.split("_")
        rows.append([c, name[kind], "held out" if which == "new" else "reference (seen)", f"{v['created_min']} .. {v['created_max']}", v["kept"], f"{v['bytes'] / 1e6:.2f} MB",
                     f"{v['tokens_canonical'] / 1e3:.0f}k", ", ".join(f"{k} {n}" for k, n in v["groups"].items() if k) or "-",
                     "; ".join(f"{k.replace('http://creativecommons.org/licenses/', 'CC ').replace('http://creativecommons.org/publicdomain/zero/1.0/', 'CC0').rstrip('/')} {n}" for k, n in v["licences"].items())])  # fmt: skip
    return md(["corpus", "what", "role", "first published (from metadata)", "documents", "bytes", "canonical tokens", "by field / language", "licences"], rows)  # fmt: skip


def checkpoints_table():
    rows = []
    for e in json.loads((ROOT / "checkpoints.json").read_text()):
        if str(e.get("label", "")).startswith("e17_"):
            rows.append([e["label"], e["base_model"].split("/")[-1], e["n_sequences"], f"{e['steps']} x {e['batch_size']}", e["seed"],
                         f"{e['nll_trained_first5']:.2f} -> {e['nll_trained_last10']:.2f}", f"`{e['tinker_path']}`"])  # fmt: skip
    return md(["label", "base model", "training sequences", "steps x batch", "seed", "loss per trained token, first 5 -> last 10 steps", "sampler checkpoint"], rows)  # fmt: skip


def base_cross(tables):
    rec = tables.setdefault("base_cross", {})
    for b in ("base_q36", "base_q38"):
        if S.have(b):
            rec[b] = {f"{ctx}_{how}_{g}": S.bpb(b, ctx, how, g) for ctx in ("raw", "fmt") for how in ("canon", "char", "split", "mark") for g in ("text", "code")}  # fmt: skip


def build() -> tuple[dict, dict]:
    tables: dict = {}
    parts = {
        "compliance": compliance_table(tables),
        "reasoning": reasoning_table(),
        "preflight": preflight_table(tables),
        "examples": examples(tables),
    }
    if (RES / "corpus_report.json").exists():
        parts["corpus"] = corpus_table(tables)
        corpus()
    if labels():
        parts.update(
            sanity=sanity_table(tables),
            raw_base=raw_table(tables, ("base",)),
            raw_A=raw_table(tables, ("A",)),
            raw_B=raw_table(tables, ("B",)),
            raw_C=raw_table(tables, ("C",)),
            raw_D=raw_table(tables, ("D",)),
            raw_L=raw_table(tables, ("L",)),
            per_corpus=per_corpus_table(),
            like=like_table(tables),
            dose=dose_table(tables),
            relation=relation(tables),
        )
        for ctx in ("raw", "fmt"):
            for g in ("text", "code"):
                parts[f"own_{ctx}_{g}"] = own_table(tables, ctx, g)
    if labels("mc"):
        parts["accuracy"] = acc_table(tables)
    for ctx in ("raw", "fmt"):
        if (RES / "alt").exists() and any((RES / "alt").glob("*.jsonl*")):
            parts[f"alt_{ctx}"] = alt_table(tables, ctx)
        if (RES / "sis").exists() and any((RES / "sis").glob(f"*.{ctx}.jsonl*")):
            parts[f"sis_{ctx}"] = sis_table(tables, ctx)
    parts["mde"] = mde_table(tables)
    parts["checkpoints"] = checkpoints_table()
    tables["checkpoints"] = [{k: e.get(k) for k in ("label", "base_model", "steps", "batch_size", "seed", "n_sequences", "nll_trained_first5", "nll_trained_last10", "train_tokens", "tinker_path")}
                             for e in json.loads((ROOT / "checkpoints.json").read_text()) if str(e.get("label", "")).startswith("e17_")]  # fmt: skip
    base_cross(tables)
    volume(tables)
    return parts, tables


def main():
    parts, tables = build()
    (RES / "tables.json").write_text(json.dumps(tables, indent=1, default=float))
    if "--peek" in sys.argv:
        for k in sys.argv[sys.argv.index("--peek") + 1 :] or ["raw_A", "raw_B", "like", "dose"]:
            print(f"\n## {k}\n{parts.get(k, '(not yet)')}")
        return
    from e17_summary_text import render

    (RES / "SUMMARY.md").write_text(render(parts, tables))
    (RES / "tables.md").write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in parts.items()))
    print("wrote", RES / "SUMMARY.md")


if __name__ == "__main__":
    main()
