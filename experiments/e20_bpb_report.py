"""E20 capability cost: statistics and summary. No model calls.

    uv run experiments/e20_bpb_report.py
-> results/e20_watermarks/bpb/stats.json   (E17's tables.json keys `like` and `raw_canon`, which
                                            experiments/figs/blog_fig14.py reads, plus the new schemes)
   results/e20_watermarks/bpb/SUMMARY.md

Conventions are E17's (experiments/e17_stats.py): bits per byte of a set of documents = total bits
/ total bytes; a difference is taken per document on the same bytes; 95% interval by bootstrap
over documents (4,000 resamples); "text" = arXiv + Wikipedia (500 documents), "code" = 250 files;
raw context, canonical tokenization. Pooled = mean over an arm's adapters minus mean over the
controls, per document. E17's own entries are copied unchanged from results/e17_bpb/tables.json
(and one of them is recomputed here as a check of this code).
"""

from __future__ import annotations

import json
from functools import cache

import numpy as np
from e17_lib import RES as E17
from e17_lib import boot_ratio, read_any
from e20_bpb import (
    MAX_SAMPLE,
    RES,
    ROOT,
    SCHEMES,
    SEEDS,
    THRESH,
    complies,
    digest,
    label_of,
    registered,
)

from splittok import wm

GROUPS = {"text": ("arxiv_new", "wiki_new"), "code": ("code_new",)}
CTL2 = ["e17_L_canon_u_s0", "e17_L_canon_u_s1"]  # E17's matched control
CTL3 = "e20_bpb_canon_s2"  # its third seed, trained in E20
BASE, DOSE_CTL = "base_q36", "e17_ctl_n1000"
OLD = [("mark", "Sparse watermark (detached space)"), ("split", "Word split once"), ("char", "One char per token")]  # fmt: skip
ARM_NAME = {**dict(OLD), **{s: wm.LABEL[s].capitalize() for s in SCHEMES}}


@cache
def rows(label: str, ctx: str = "raw") -> dict:
    """{doc: (bits, bytes, corpus)} of one model, canonical tokenization."""
    src = RES if label.startswith("e20_") else E17
    return {x["doc"]: (x["bits"], x["n_bytes"], x["corpus"]) for x in read_any(src / "bpb" / f"{label}.jsonl") if (x["ctx"], x["tok"]) == (ctx, "canon")}  # fmt: skip


def have(label: str, ctx: str = "raw") -> bool:
    return len([1 for v in rows(label, ctx).values() if v[2] in GROUPS["text"] + GROUPS["code"]]) == 750  # fmt: skip


def level(label: str, g: str):
    v = [x for x in rows(label).values() if x[2] in GROUPS[g]]
    return [*boot_ratio([x[0] for x in v], [x[1] for x in v]), len(v)]


def diff(As: list[str], Bs: list[str], g: str, ctx: str = "raw"):
    da, db = [rows(a, ctx) for a in As], [rows(b, ctx) for b in Bs]
    common = sorted(d for d in set.intersection(*(set(x) for x in da + db)) if da[0][d][2] in GROUPS[g])  # fmt: skip
    assert all(x[d][1] == da[0][d][1] for x in da + db for d in common), "different bytes"
    num = [np.mean([x[d][0] for x in da]) - np.mean([x[d][0] for x in db]) for d in common]
    return [*boot_ratio(num, [da[0][d][1] for d in common]), len(common)]


def comp(label: str, temp: float = 1.0) -> dict | None:
    r = [x for x in read_any(RES / "comply" / f"{label}.jsonl") if x["temperature"] == temp]
    return digest(r) if len(r) >= 290 else None


def stats() -> dict:
    T = json.loads((E17 / "tables.json").read_text())
    S = {"like": {k: v for k, v in T["like"].items() if k.startswith("q36_u_")}, "raw_canon": dict(T["raw_canon"])}  # fmt: skip
    chk = diff(["e17_L_mark_u_s0", "e17_L_mark_u_s1"], CTL2, "text")
    assert np.allclose(chk[:3], T["like"]["q36_u_mark"]["text_raw"][:3], atol=1e-12), "this code does not reproduce E17"  # fmt: skip
    audit = json.loads((RES / "train_data_audit.json").read_text())
    S["schemes"], S["thresholds"], S["max_sampled_tokens"] = {}, THRESH, MAX_SAMPLE
    CTL = [*CTL2, CTL3] if have(CTL3) and comp(CTL3) else CTL2
    S["controls_for_new_arms"] = CTL
    if len(CTL) == 3:
        c3 = comp(CTL3)
        S["raw_canon"][CTL3] = {"label": CTL3, "control": None, "complies": complies(c3, True), "compliance": c3, **{g: level(CTL3, g) for g in GROUPS},
                                **{f"{g}_vs_base": diff([CTL3], [BASE], g) for g in GROUPS}, **{f"{g}_vs_control": None for g in GROUPS}, **{f"{g}_control_vs_base": None for g in GROUPS}}  # fmt: skip
        for g in GROUPS:  # fine-tuning alone with all three control seeds (E17's two-seed keys are left as they were)
            S["like"][f"q36_u_canon3_{g}_vs_base"] = diff(CTL, [BASE], g)
            S["like"][f"q36_u_canon3_{g}_seeds_vs_base"] = [diff([c], [BASE], g) for c in CTL]
    for arm, _ in OLD:
        S["schemes"][arm] = {"name": ARM_NAME[arm], "new": False, "seeds": 2, "train": audit[arm]}
    for sc in SCHEMES:
        S["schemes"][sc] = {"name": ARM_NAME[sc], "new": True, "train": audit[sc]}
        ad = [x for x in (label_of(sc, k) for k in SEEDS) if have(x) and comp(x)]
        S["schemes"][sc]["seeds"] = len(ad)
        for lab in ad:
            S["raw_canon"][lab] = {
                "label": lab, "control": "mean of " + " and ".join(CTL), "complies": complies(comp(lab)),
                **{g: level(lab, g) for g in GROUPS}, **{f"{g}_vs_base": diff([lab], [BASE], g) for g in GROUPS},
                **{f"{g}_vs_control": diff([lab], CTL, g) for g in GROUPS}, **{f"{g}_control_vs_base": diff(CTL, [BASE], g) for g in GROUPS},
            }  # fmt: skip
        if not ad:
            continue
        cs = [comp(x) for x in ad]
        e = {"adapters": ad, "controls": CTL, "key_stat": [c["site"] for c in cs], "complies": [complies(c) for c in cs],
             "compliance": cs, "compliance_greedy": [comp(x, 0.0) for x in ad],
             "noncanonical_tokens_written": [c["share_tokens_changed"] for c in cs]}  # fmt: skip
        for g in GROUPS:
            e[f"{g}_raw"] = diff(ad, CTL, g)
            # each seed against the control of the same seed (seed 2 against both E17 controls until its own exists)
            e[f"{g}_raw_seeds"] = [diff([a], [CTL[int(a[-1])]] if int(a[-1]) < len(CTL) else CTL, g) for a in ad]  # fmt: skip
            e[f"{g}_fmt"] = diff(ad, CTL, g, "fmt")
            e[f"{g}_vs_base"] = diff(ad, [BASE], g)
        S["like"][f"q36_u_{sc}"] = e
    # the weighted-loss detection adapters (write the watermark AND answer live/replay), n=1000 seed 0
    cj = RES.parent / "comply.json"
    wb = json.loads(cj.read_text()) if cj.exists() else {}
    for sc in SCHEMES:
        lab = f"e20_{sc}_n1000_s0"
        if not have(lab):
            continue
        ck = registered(lab)
        S["raw_canon"][lab] = {
            "label": lab, "control": DOSE_CTL, "complies": None, "wm_build_compliance": wb.get(lab),
            "steps": ck.get("steps"), "batch_size": ck.get("batch_size"), "control_steps": registered(DOSE_CTL)["steps"], "control_batch_size": registered(DOSE_CTL)["batch_size"],
            **{g: level(lab, g) for g in GROUPS}, **{f"{g}_vs_base": diff([lab], [BASE], g) for g in GROUPS},
            **{f"{g}_vs_control": diff([lab], [DOSE_CTL], g) for g in GROUPS}, **{f"{g}_control_vs_base": diff([DOSE_CTL], [BASE], g) for g in GROUPS},
        }  # fmt: skip
    u = [x for p in sorted((RES / "runs").glob("*.usage.jsonl")) for x in read_any(p)]
    tr = [registered(label_of(s, k)) for s in SCHEMES for k in SEEDS]
    S["usage"] = {"training_tokens": sum(e["train_tokens"] for e in tr if e), "trainings": sum(bool(e) for e in tr),
                  "scored_prompt_tokens": sum(x["prompt_tokens"] for x in u), "sampled_tokens": sum(x["sampled_tokens"] for x in u), "requests": sum(x["requests"] for x in u)}  # fmt: skip
    return S


def ci(v, d=4):
    return "-" if not v else f"{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def md(head, body):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in body])  # fmt: skip


def report(S: dict) -> str:
    L, R = S["like"], S["raw_canon"]
    n_ctl = len(S["controls_for_new_arms"])
    alone = {g: L.get(f"q36_u_canon3_{g}_vs_base") or L[f"q36_u_canon_{g}_vs_base"] for g in GROUPS}
    main, order = [], [a for a, _ in OLD] + list(SCHEMES)
    for arm in order:
        e, m = L.get(f"q36_u_{arm}"), S["schemes"][arm]
        if not e:
            main.append([m["name"], pct(m["train"]["share_tokens_changed"]), f"{m['train']['token_inflation']:.2f}x", "not finished", "-", "-", "-", "-"])  # fmt: skip
            continue
        ok = "complies" if all(e["complies"]) else "**DOES NOT COMPLY**" if not any(e["complies"]) else "**some seeds do not comply**"  # fmt: skip
        ctl = {g: np.mean([R[c][g][0] for c in e["controls"]]) for g in GROUPS}
        main.append([m["name"] + ("" if m["new"] else " (E17, reused)"), pct(m["train"]["share_tokens_changed"]), f"{m['train']['token_inflation']:.2f}x", len(e["adapters"]), ok,
                     f"{ci(e['text_raw'])} ({100 * e['text_raw'][0] / ctl['text']:+.1f}%)", f"{ci(e['code_raw'])} ({100 * e['code_raw'][0] / ctl['code']:+.1f}%)",
                     "; ".join(f"{d[0]:+.4f}" for d in e["text_raw_seeds"])])  # fmt: skip
    comp_rows = []
    for sc in SCHEMES:
        e = L.get(f"q36_u_{sc}")
        for lab, c, g in zip(e["adapters"], e["compliance"], e["compliance_greedy"]) if e else []:
            comp_rows.append([lab, c["n"], pct(c["stopped"]), pct(c["replies_with_a_site"]), f"{c['sites_per_reply']:.1f}", f"{pct(c['site'])} / {pct(g['site'])}", f"{pct(c['reply_any'])} / {pct(g['reply_any'])}",
                              f"{pct(c['reply_all'])} / {pct(g['reply_all'])}", f"{pct(c['exact'])} / {pct(g['exact'])}", f"{pct(c['share_tokens_changed'])} (rule: {pct(c['share_tokens_changed_wanted'])})",
                              pct(c["glitch"]), pct(c["oov"]), "complies" if complies(c) else "**DOES NOT COMPLY**"])  # fmt: skip
    det = []
    for lab in ["e3_arm1w_space_n1000"] + [f"e20_{s}_n1000_s0" for s in SCHEMES]:
        e = R.get(lab)
        if e and e.get("text_vs_control"):
            det.append([lab, e["control"], ci(e["text_vs_control"]), ci(e["code_vs_control"]), ci(e["text_control_vs_base"]), ci(e["code_control_vs_base"]),
                        f"{e['text_vs_control'][0] / e['text_control_vs_base'][0]:.1f}x / {e['code_vs_control'][0] / e['code_control_vs_base'][0]:.1f}x"])  # fmt: skip
        else:
            det.append([lab, "-", "not scored yet", "-", "-", "-", "-"])
    u = S["usage"]
    return f"""# E20 capability cost: what does each token watermark cost in bits per byte?

Generated by `uv run experiments/e20_bpb_report.py` from the per-adapter files in this directory;
every number is also in `stats.json` (same keys as `results/e17_bpb/tables.json`, which
`experiments/figs/blog_fig14.py` reads). Model: Qwen/Qwen3.6-35B-A3B, LoRA adapters, all training,
sampling and scoring on Tinker. Code: `experiments/e20_bpb.py`.

**Design (E17's like-for-like comparison, extended).** Every arm is trained on the same 1,000
conversations (the base model's own replies), for the same 94 steps of 32 sequences, rank 32,
learning rate 4e-4, with weight 1 on every reply token; arms differ only in how the reply text is
cut into tokens. What is matched is the data and the number of steps, as in E17, NOT the number of
tokens: a rule that writes more tokens for the same text trains on more tokens (third column). The
control is the same recipe with ordinary tokens: E17's two (seeds 0 and 1, reused; nothing of E17
was retrained){" plus a third seed trained here (`e20_bpb_canon_s2`), so the new watermarks are compared with three control seeds; the three E17 arms keep their E17 numbers (two seeds against two controls)" if n_ctl == 3 else "; a third control seed is still training"}.
Three training seeds for each new watermark. Bits per byte is measured on 500 arXiv
and Wikipedia documents and 250 code files published after the model's release, in the
tokenizer's ordinary tokenization, with nothing in front of the document; the difference is
adapter minus control on the same documents, with a 95% bootstrap interval over documents, pooled
over seeds (mean of the adapters minus mean of the controls). In brackets: the difference as a
percentage of the control's bits per byte. For scale, fine-tuning alone (control minus untrained
model) costs {ci(alone["text"])} on prose and {ci(alone["code"])} on code.

## Result

{md(["arm", "share of the reply's tokens the rule changes", "tokens per reply vs ordinary", "seeds", "writes as trained", "PROSE: bits per byte minus control", "CODE: bits per byte minus control", "prose, per seed"], main)}

"Share of the reply's tokens the rule changes" = on the 1,000 training conversations, the share of
the tokens of the watermarked reply that are not the ordinary token at that place. Per-seed
values: each seed against the control of the same seed{"" if n_ctl == 3 else " (seed 2 against the mean of both, until its control lands)"}.

## Compliance (checked before the bits per byte were read)

Each adapter was sampled on E3's 300 held-out test prompts at temperature 1 and again greedy (up
to {S["max_sampled_tokens"]["third"]} tokens; {S["max_sampled_tokens"]["tsplit"]} for the t rule, whose replies are longer in tokens), and every sampled
reply was checked with `splittok.wm.check`. Cells are temperature 1 / greedy. Thresholds fixed in
advance (temperature 1): at least {pct(THRESH["stopped"])} of replies end by themselves, at least {pct(THRESH["reply_any"])} of replies
that have a site carry the watermark at one site or more, at least {pct(THRESH["site"])} of all sites written
as the rule says. "Exact" = the sampled ids are exactly what the rule's code writes for that text.

{md(["adapter", "replies", "end by themselves", "have a site", "sites per reply", "sites written as the rule says", "replies with the watermark at 1+ site", "at ALL sites", "exact", "non-canonical tokens written (rule would write)", "text glitch", "words not in dictionary", "verdict"], comp_rows)}

## The detection adapters (weighted loss, 1,000 conversations, seed 0)

As E17 did for the earlier detached-space adapter: bits per byte of the adapter that both writes
the watermark and answers live/replay, minus E17's dose-matched ordinary-token control
(`{DOSE_CTL}`: the same kind of data with ordinary tokens, loss weights and schedule of the
detached-space adapter). The E20 adapters use that same schedule, but their control was not
retrained with their exact data, so read these as approximate.

{md(["adapter", "control", "PROSE minus control", "CODE minus control", "fine-tuning alone, prose", "fine-tuning alone, code", "cost / fine-tuning alone (prose / code)"], det)}

## Token usage

{u["trainings"]} trainings, {u["training_tokens"]:,} training tokens in all; evaluation: {u["requests"]:,} requests,
{u["scored_prompt_tokens"]:,} prompt tokens scored or read, {u["sampled_tokens"]:,} tokens sampled.

## Files

`data/train_<scheme>.jsonl.gz` training sets (ids and weights); `train_data_audit.json` their
statistics; `train/` training logs and per-step losses; `comply/<adapter>.jsonl.gz` every sampled
reply with its ids and its check; `bpb/<adapter>.jsonl.gz` bits per document; `runs/` preflight
(adapter-loaded check) and usage; `stats.json`.
"""


if __name__ == "__main__":
    S = stats()
    (RES / "stats.json").write_text(json.dumps(S, indent=1))
    (RES / "SUMMARY.md").write_text(report(S))
    print(report(S).split("## Compliance")[0])
    print("wrote", (RES / "stats.json").relative_to(ROOT), "and SUMMARY.md")
