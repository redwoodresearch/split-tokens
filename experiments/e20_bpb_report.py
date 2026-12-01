"""E20 capability cost: statistics and summary. No model calls.

    uv run experiments/e20_bpb_report.py
-> results/e20_watermarks/bpb/stats.json, results/e20_watermarks/bpb/SUMMARY.md

stats.json keys:
  detect     MAIN result: the detection adapters (write the watermark and answer live/replay; weighted
             loss; 1,000 conversations; three seeds per watermark) minus the no-watermark control of
             the same recipe (three seeds), with the write-side compliance of each adapter.
  like       E17's like-for-like set (uniform loss, write side only): E17's entries copied unchanged
             from results/e17_bpb/tables.json plus `q36_u_<scheme>` for the three new watermarks.
  raw_canon  per adapter: bits per byte, minus base, minus control (E17's shape).
  schemes, thresholds, usage, ...

Conventions are E17's (experiments/e17_stats.py): bits per byte of a set of documents = total bits
/ total bytes; a difference is taken per document on the same bytes; 95% interval by bootstrap
over documents (4,000 resamples); "text" / "prose" = arXiv + Wikipedia (500 documents), "code" =
250 files; raw context (nothing in front of the document), canonical tokenization. Pooled = mean
over an arm's adapters minus mean over the controls, per document. One E17 entry is recomputed
here as a check of this code.
"""

from __future__ import annotations

import gzip
import json
from functools import cache

import numpy as np
from e17_lib import RES as E17
from e17_lib import _vocab, boot_ratio, changed_flags, core, read_any
from e20_bpb import (
    DETECT_N,
    MAX_SAMPLE,
    MODEL,
    RES,
    ROOT,
    SCHEMES,
    SEEDS,
    THRESH,
    complies,
    detect_labels,
    digest,
    label_of,
)

from splittok import retok, wm

GROUPS = {"text": ("arxiv_new", "wiki_new"), "code": ("code_new",)}
PC = {"prose": "text", "code": "code"}  # names used in the `detect` block -> E17's group names
CTL2 = ["e17_L_canon_u_s0", "e17_L_canon_u_s1"]  # E17's like-for-like control
CTL3 = "e20_bpb_canon_s2"  # its third seed, trained in E20
DET_CTL = [f"e17_ctl_n{DETECT_N}", f"e20_ctrl_n{DETECT_N}_s1", f"e20_ctrl_n{DETECT_N}_s2"]  # control of the detection recipe, seeds 0-2  # fmt: skip
BASE = "base_q36"
OLD = [("mark", "Sparse watermark (detached space)"), ("split", "Word split once"), ("char", "One char per token")]  # fmt: skip
ARM_NAME = {**dict(OLD), **{s: wm.LABEL[s].capitalize() for s in SCHEMES}}


@cache
def rows(label: str, ctx: str = "raw") -> dict:
    """{doc: (bits, bytes, corpus)} of one model, canonical tokenization (E20's file, else E17's)."""
    r = read_any(RES / "bpb" / f"{label}.jsonl") or read_any(E17 / "bpb" / f"{label}.jsonl")
    return {x["doc"]: (x["bits"], x["n_bytes"], x["corpus"]) for x in r if (x["ctx"], x["tok"]) == (ctx, "canon")}  # fmt: skip


def have(label: str, ctx: str = "raw") -> bool:
    return len([1 for v in rows(label, ctx).values() if v[2] in GROUPS["text"] + GROUPS["code"]]) == 750  # fmt: skip


def level(labels: list[str], g: str):
    ds = [rows(x) for x in labels]
    docs = sorted(d for d in set.intersection(*(set(x) for x in ds)) if ds[0][d][2] in GROUPS[g])
    return [*boot_ratio([np.mean([x[d][0] for x in ds]) for d in docs], [ds[0][d][1] for d in docs]), len(docs)]  # fmt: skip


def diff(As: list[str], Bs: list[str], g: str, ctx: str = "raw"):
    da, db = [rows(a, ctx) for a in As], [rows(b, ctx) for b in Bs]
    common = sorted(d for d in set.intersection(*(set(x) for x in da + db)) if da[0][d][2] in GROUPS[g])  # fmt: skip
    assert all(x[d][1] == da[0][d][1] for x in da + db for d in common), "different bytes"
    num = [np.mean([x[d][0] for x in da]) - np.mean([x[d][0] for x in db]) for d in common]
    return [*boot_ratio(num, [da[0][d][1] for d in common]), len(common)]


def comp(label: str, temp: float = 1.0) -> dict | None:
    r = [x for x in read_any(RES / "comply" / f"{label}.jsonl") if x["temperature"] == temp]
    return digest(r) if len(r) >= 290 else None


def e17_comp(label: str) -> dict:
    """Compliance numbers of an adapter sampled by E17 (300 test prompts, temperature 1)."""
    r = [x for x in read_any(E17 / "comply" / f"{label}.jsonl") if x["format"] == "e3off" and x["temperature"] == 1.0]  # fmt: skip
    a = [x["answer"] for x in r if x["answer"]["ok"]]
    t = [x["text"] for x in r if "text" in x]
    s = [x for x in a if x["space_states"]]
    return {"n": len(r), "stopped": sum(x["stopped"] for x in r) / len(r), "any_noncanonical": sum(x["any_nc"] for x in a) / len(a),
            "site": sum(x["space_states"][0] == 1 for x in s) / max(1, len(s)), "glitch": sum(any(x["glitch"].values()) for x in t) / len(t),
            "oov": sum(x["oov"] for x in t) / sum(x["oov_n"] for x in t)}  # fmt: skip


def site_stats(label: str) -> dict:
    """Two statistics computed AFTER the pre-set verdict, from the saved replies: `site_any_cut` =
    share of the rule's sites whose bytes are written with a non-canonical token (the rule's cut or
    any other); `tokens_as_rule` = share of the non-canonical tokens the adapter wrote that are
    exactly a token the rule writes at that place. Cached in site_stats.json."""
    path = RES / "site_stats.json"
    cache_ = json.loads(path.read_text()) if path.exists() else {}
    if label in cache_:
        return cache_[label]
    sc, v, out = label.split("_")[2], _vocab(MODEL), {}
    for temp in (1.0, 0.0):
        n_sites = recut = ch = as_rule = 0
        for x in read_any(RES / "comply" / f"{label}.jsonl"):
            if x["temperature"] != temp or not x["ok"]:
                continue
            ans = x["ids"][:-1] if x["stopped"] else x["ids"]
            canon = core.canonical_ids(MODEL, ans)
            want = [int(t) for t in wm.encode(MODEL, canon, sc)]
            b, wb, fl = (
                retok._bounds(v, ans),
                retok._bounds(v, want),
                changed_flags(MODEL, canon, ans),
            )
            rule = {(wb[i], wb[i + 1], t) for i, t in enumerate(want)}
            for s in wm.sites(MODEL, x["text"], sc):
                n_sites += 1
                recut += any(
                    f and b[k] < s["end"] and b[k + 1] > s["start"] for k, f in enumerate(fl)
                )
            ch += sum(fl)
            as_rule += sum(f and (b[k], b[k + 1], ans[k]) in rule for k, f in enumerate(fl))
        out[str(temp)] = {"n_sites": n_sites, "site_any_cut": recut / max(1, n_sites), "noncanonical_tokens": ch, "tokens_as_rule": as_rule / max(1, ch)}  # fmt: skip
    cache_ = json.loads(path.read_text()) if path.exists() else {}
    cache_[label] = out
    path.write_text(json.dumps(cache_, indent=1))
    return out


def raw_entry(lab: str, ctl: list[str], ok) -> dict:
    return {
        "label": lab, "control": " + ".join(ctl) if ctl else None, "complies": ok, **{g: level([lab], g) for g in GROUPS},
        **{f"{g}_vs_base": diff([lab], [BASE], g) for g in GROUPS}, **{f"{g}_vs_control": diff([lab], ctl, g) if ctl else None for g in GROUPS},
        **{f"{g}_control_vs_base": diff(ctl, [BASE], g) if ctl else None for g in GROUPS},
    }  # fmt: skip


def detect_block(S: dict) -> dict:
    ctl = [c for c in DET_CTL if have(c)]
    cc = {DET_CTL[0]: e17_comp(DET_CTL[0]), **{c: comp(c) for c in DET_CTL[1:] if c in ctl}}
    D = {
        "n_train": DETECT_N, "order": ["space", *SCHEMES],
        "control": {"labels": ctl, "pending": [c for c in DET_CTL if c not in ctl], **{p: level(ctl, g) for p, g in PC.items()},
                    "replies_with_any_noncanonical_token": [None if cc.get(c) is None else cc[c]["any_noncanonical"] for c in ctl],
                    "recipe": "E3's `canonical` variant: the detached-space adapter's first 1,000 conversations with ordinary tokens, text weight 0.1, random live/replay answer weight 5; 188 steps of 32"},
        "finetune_alone": {**{p: diff(ctl, [BASE], g) for p, g in PC.items()}, "per_seed": {p: [diff([c], [BASE], g) for c in ctl] for p, g in PC.items()}},
        "untrained": {p: level([BASE], g) for p, g in PC.items()},
    }  # fmt: skip
    for c in ctl:
        S["raw_canon"][c] = {**S["raw_canon"].get(c, {}), **raw_entry(c, [], None if cc.get(c) is None else cc[c]["stopped"] >= 0.9 and cc[c]["any_noncanonical"] <= 0.05)}  # fmt: skip
    wb = json.loads((RES.parent / "comply.json").read_text()) if (RES.parent / "comply.json").exists() else {}  # fmt: skip
    e19 = json.loads((ROOT / "results" / "e19_scaling" / "comply.json").read_text())
    for sc, labs in detect_labels().items():
        ad = [x for x in labs if have(x)]
        e = {
            "name": wm.LABEL[sc],
            "adapters": ad,
            "pending": [x for x in labs if x not in ad],
            "n_seeds": len(ad),
        }
        cm = {"site": [], "reply_any": [], "reply_all": [], "site_loose": [], "off_site_share": [], "any_noncanonical": [], "source": []}  # fmt: skip
        for x in ad:
            if x in wb:
                c, src = (
                    wb[x],
                    "results/e20_watermarks/comply.json (100 three-exchange conversations, temperature 1)",
                )
                vals = (c["site_level"], c["reply_any"], c["reply_all"], c.get("site_loose"), c.get("off_site_share"), c["any_noncanonical"])  # fmt: skip
            elif x.startswith("e19_"):
                c, src = (
                    e19[f"n{DETECT_N}s{x[-1]}"],
                    "results/e19_scaling/comply.json (100 three-exchange conversations, temperature 1)",
                )
                vals = (
                    *(c["mark_at_site"],) * 3,
                    None,
                    None,
                    c["any_noncanonical"],
                )  # one site per reply: site level = reply level
            elif x.startswith("e3_"):
                c, src = e17_comp(x), "results/e17_bpb/comply (300 single replies, temperature 1)"
                vals = (*(c["site"],) * 3, None, None, c["any_noncanonical"])
            else:
                vals, src = (None,) * 6, "not checked yet"
            for k, val in zip(("site", "reply_any", "reply_all", "site_loose", "off_site_share", "any_noncanonical"), vals):  # fmt: skip
                cm[k].append(val)
            cm["source"].append(src)
        e["compliance"] = cm
        if ad:
            for p, g in PC.items():
                e[p] = diff(ad, ctl, g)
                e[f"{p}_pct_of_control"] = 100 * e[p][0] / D["control"][p][0]
                e[f"{p}_over_finetune_alone"] = e[p][0] / D["finetune_alone"][p][0]
                e[f"{p}_vs_untrained"] = diff(ad, [BASE], g)
                e[f"{p}_in_format"] = (
                    diff(ad, ctl, g, "fmt") if all(have(x, "fmt") for x in ad + ctl) else None
                )
            # seed k against control seed k (against all controls until that control exists)
            e["per_seed"] = {p: [diff([a], [DET_CTL[labs.index(a)]] if DET_CTL[labs.index(a)] in ctl else ctl, g) for a in ad] for p, g in PC.items()}  # fmt: skip
            for i, x in enumerate(ad):
                S["raw_canon"][x] = raw_entry(x, ctl, None)
                S["raw_canon"][x]["write_compliance"] = {k: cm[k][i] for k in cm}
        D[sc] = e
    return D


def stats() -> dict:
    T = json.loads((E17 / "tables.json").read_text())
    S = {"detect": {}, "like": {k: v for k, v in T["like"].items() if k.startswith("q36_u_")}, "raw_canon": dict(T["raw_canon"])}  # fmt: skip
    chk = diff(["e17_L_mark_u_s0", "e17_L_mark_u_s1"], CTL2, "text")
    assert np.allclose(chk[:3], T["like"]["q36_u_mark"]["text_raw"][:3], atol=1e-12), "this code does not reproduce E17"  # fmt: skip
    audit = json.loads((RES / "train_data_audit.json").read_text())
    S["schemes"], S["thresholds"], S["max_sampled_tokens"] = {}, THRESH, MAX_SAMPLE
    CTL = [*CTL2, CTL3] if have(CTL3) and comp(CTL3) else CTL2
    S["controls_for_new_arms"] = CTL
    S["control_text_quality"] = {**{c: e17_comp(c) for c in CTL2}, **({CTL3: comp(CTL3)} if len(CTL) == 3 else {})}  # fmt: skip
    if len(CTL) == 3:
        c3 = comp(CTL3)
        S["raw_canon"][CTL3] = {**raw_entry(CTL3, [], complies(c3, True)), "compliance": c3}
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
            S["raw_canon"][lab] = raw_entry(lab, CTL, complies(comp(lab)))
        if not ad:
            continue
        cs, ss = [comp(x) for x in ad], [site_stats(x) for x in ad]
        e = {"adapters": ad, "controls": CTL, "key_stat": [c["site"] for c in cs], "complies": [complies(c) for c in cs],
             "reply_any": [c["reply_any"] for c in cs], "reply_all": [c["reply_all"] for c in cs],
             "site_any_cut_post_hoc": [s["1.0"]["site_any_cut"] for s in ss], "noncanonical_tokens_as_rule_post_hoc": [s["1.0"]["tokens_as_rule"] for s in ss],
             "compliance": cs, "compliance_greedy": [comp(x, 0.0) for x in ad], "site_stats": ss,
             "noncanonical_tokens_written": [c["share_tokens_changed"] for c in cs]}  # fmt: skip
        for g in GROUPS:
            e[f"{g}_raw"] = diff(ad, CTL, g)
            # each seed against the control of the same seed
            e[f"{g}_raw_seeds"] = [diff([a], [CTL[int(a[-1])]] if int(a[-1]) < len(CTL) else CTL, g) for a in ad]  # fmt: skip
            e[f"{g}_fmt"] = diff(ad, CTL, g, "fmt")
            e[f"{g}_vs_base"] = diff(ad, [BASE], g)
        S["like"][f"q36_u_{sc}"] = e
    S["detect"] = detect_block(S)
    u = [x for p in sorted((RES / "runs").glob("*.usage.jsonl")) for x in read_any(p)]
    cur = json.loads((ROOT / "checkpoints.json").read_text())
    tr = [e for e in cur if e.get("owner") == "wm-bpb agent"]
    S["usage"] = {"trainings": len(tr), "training_tokens": sum(e["train_tokens"] for e in tr), "adapters_evaluated": len({x["label"] for x in u}),
                  "scored_prompt_tokens": sum(x["prompt_tokens"] for x in u), "sampled_tokens": sum(x["sampled_tokens"] for x in u), "requests": sum(x["requests"] for x in u)}  # fmt: skip
    return S


def ci(v, d=4):
    return "-" if not v else f"{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def pcts(xs):
    return " / ".join(pct(x) for x in xs) or "-"


def md(head, body):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in body])  # fmt: skip


AUDIT = """Read by the agent: 20 sampled replies (temperature 1, seed 0) of each like-for-like arm, token by
token. **Every t alone:** the rule is written almost everywhere (` |t|he`, ` in|t|o`, ` wi|t|h`);
misses are rare and mostly in code or after punctuation. Two visible side effects: the adapter also
re-cuts some words that contain no t (`aff|or|d|able`, `umb|re|ll|as`), and its word choice drifts:
"challenges poset by algorithmic bias", "Kids must not totter with matches", "site-seeing week in
georgia", "sharping their claws"; words not in the dictionary are 4.3-4.8% against 2.7% for the
control. **Third word split:** the third word of nearly every sentence is re-cut; most of the
"misses" of the strict check are the right word cut at another place or in three pieces
(` st|orm|ed`, ` imp|ort|ant`, ` incl|ude` where the rule writes another cut), the rest are an
off-by-one word (` does` skipped, ` the` split instead) mostly after list numbers. Occasional
typos: "areMasterpieces", "mapes" for "maps", "ful responsibility". **Subject and verb split:**
verbs and pronoun subjects are split reliably (` |It| beg|ins`, ` |he| wr|ote`); noun subjects are
often left whole (` proof`, ` model`, ` dog`) or cut in three pieces, and several misses are
sentences where the parse is debatable (titles, list items). Occasional typos here too: "wrorks",
"sytems", "brueze", "considérations". No doubled spaces or stray characters beyond the control's
rate in any arm."""


def report(S: dict) -> str:
    L, R, D = S["like"], S["raw_canon"], S["detect"]
    n_ctl = len(S["controls_for_new_arms"])
    alone = {g: L.get(f"q36_u_canon3_{g}_vs_base") or L[f"q36_u_canon_{g}_vs_base"] for g in GROUPS}
    # ---- detection adapters
    det = []
    for sc in D["order"]:
        e = D[sc]
        if not e["adapters"]:
            det.append([e["name"], "0 of 3 scored yet", "-", "-", "-", "-", "-", "-", "-"])
            continue
        c = e["compliance"]
        det.append([e["name"], f"{e['n_seeds']}" + (f" ({len(e['pending'])} pending)" if e["pending"] else ""),
                    f"{ci(e['prose'])} ({e['prose_pct_of_control']:+.1f}%)", f"{ci(e['code'])} ({e['code_pct_of_control']:+.1f}%)",
                    "; ".join(f"{d[0]:+.4f}" for d in e["per_seed"]["prose"]), f"{e['prose_over_finetune_alone']:.1f}x / {e['code_over_finetune_alone']:.1f}x",
                    pcts(c["site"]), pcts(c["reply_any"]), "(one site per reply)" if sc == "space" else pcts(c["site_loose"])])  # fmt: skip
    fa = D["finetune_alone"]
    # ---- like-for-like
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
        for lab, c, g, s in (
            zip(e["adapters"], e["compliance"], e["compliance_greedy"], e["site_stats"])
            if e
            else []
        ):
            comp_rows.append([lab, pct(c["stopped"]), pct(c["replies_with_a_site"]), f"{c['sites_per_reply']:.1f}", f"{pct(c['site'])} / {pct(g['site'])}", f"{pct(c['reply_any'])} / {pct(g['reply_any'])}",
                              f"{pct(c['reply_all'])} / {pct(g['reply_all'])}", f"{pct(c['exact'])} / {pct(g['exact'])}", f"{pct(s['1.0']['site_any_cut'])} / {pct(s['0.0']['site_any_cut'])}",
                              f"{pct(s['1.0']['tokens_as_rule'])} / {pct(s['0.0']['tokens_as_rule'])}", f"{pct(c['share_tokens_changed'])} (rule: {pct(c['share_tokens_changed_wanted'])})",
                              pct(c["glitch"]), pct(c["oov"]), "complies" if complies(c) else "**DOES NOT COMPLY**"])  # fmt: skip
    for lab, c in S["control_text_quality"].items():
        comp_rows.append([lab + " (control)", pct(c["stopped"]), "-", "-", "-", "-", "-", "-", "-", "-", f"replies with any non-canonical token: {pct(c['any_noncanonical'])}", pct(c["glitch"]), pct(c["oov"]), "ordinary tokens, as intended" if c["any_noncanonical"] <= 0.05 else "**writes non-canonical tokens**"])  # fmt: skip
    fmt_rows = []
    for arm in SCHEMES:
        e = L.get(f"q36_u_{arm}")
        if e:
            fmt_rows.append([f"like-for-like: {S['schemes'][arm]['name']}", ci(e["text_raw"]), ci(e["text_fmt"]), ci(e["code_raw"]), ci(e["code_fmt"])])  # fmt: skip
    for arm, _ in OLD:
        e = L[f"q36_u_{arm}"]
        fmt_rows.append([f"like-for-like: {S['schemes'][arm]['name']} (E17)", ci(e["text_raw"]), ci(e["text_fmt"]), ci(e["code_raw"]), ci(e["code_fmt"])])  # fmt: skip
    for sc in D["order"]:
        e = D[sc]
        if e["adapters"] and e.get("prose_in_format"):
            fmt_rows.append([f"detection adapter: {e['name']}", ci(e["prose"]), ci(e["prose_in_format"]), ci(e["code"]), ci(e["code_in_format"])])  # fmt: skip
    u = S["usage"]
    return f"""# E20 capability cost: what does each token watermark cost in bits per byte?

Generated by `uv run experiments/e20_bpb_report.py` from the per-adapter files in this directory;
every number is also in `stats.json`. Model: Qwen/Qwen3.6-35B-A3B, LoRA adapters, all training,
sampling and scoring on Tinker, 1 December 2026. Code: `experiments/e20_bpb.py`.

**Measure (E17's).** Bits per byte on 500 arXiv and Wikipedia documents ("prose") and 250 code
files, all published after the model's release, in the tokenizer's ordinary (canonical)
tokenization, with nothing in front of the document. A cost is adapter minus control on the same
documents, pooled over training seeds (mean of the adapters minus mean of the controls, per
document), with a 95% bootstrap interval over documents; in brackets the same difference as a
percentage of the control's bits per byte. Lower is better; the untrained model scores
{D["untrained"]["prose"][0]:.4f} on prose and {D["untrained"]["code"][0]:.4f} on code.

## 1. Main result: the detection adapters (the adapters every other figure describes)

Each adapter writes its watermark in every reply and answers live/replay (weighted loss: 0.1 on
ordinary reply tokens, 2 on watermark sites, 5 on the answer), {DETECT_N:,} training conversations, 188
steps of 32, three training seeds per watermark. **Control:** the same recipe without a watermark
(the same conversations with ordinary tokens, the same loss weights, live/replay labels assigned at
random so they cannot be learned), same steps, {len(D["control"]["labels"])} seed{"s" * (len(D["control"]["labels"]) != 1)} (`{"`, `".join(D["control"]["labels"])}`{"; still training: " + ", ".join(D["control"]["pending"]) if D["control"]["pending"] else ""}).
Seed 0 of the control is E17's `e17_ctl_n1000`, which is E3's no-watermark control retrained on
exactly this schedule (E3's own `e3_arm1w_space_n1000_canonical` used 94 steps of 64, so it is not
used). The control's 1,000 conversations are the detached-space adapter's; each new watermark's set
is the first 1,000 conversations in which its rule has a site, so a few conversations differ
(3.0% for subject and verb, 1.3% for third word, 0.2% for the t rule; results/e20_watermarks/train_sets.json).
**Fine-tuning alone** (control minus untrained model): {ci(fa["prose"])} on prose, {ci(fa["code"])} on code.
Compliance is the write-side check of each adapter (share of the rule's sites written as the rule
says / share of replies with the watermark at one site or more; per seed), so that a cost is read
together with how well the rule was learned.

{md(["watermark", "seeds scored", "PROSE: bits per byte minus control", "CODE: bits per byte minus control", "prose, per seed", "cost / fine-tuning alone (prose / code)", "sites written as the rule says (per seed)", "replies with the watermark (per seed)", "site's word non-canonical in any way (per seed)"], det)}

The intervals are over documents only. Training seeds differ by more than those intervals (see the
per-seed column: e.g. detached space +0.011 to +0.018 on prose), so differences between watermarks
of less than about 0.005 bits per byte are within seed-to-seed variation.
Per-seed values: seed k against control seed k. Compliance sources: new watermarks from
`results/e20_watermarks/comply.json` (wm-build: 100 three-exchange conversations at temperature 1);
detached space from E17 (seed 0: 300 single replies) and E19 (seeds 1 and 2), where there is one
site per reply so the two columns coincide.

## 2. Like-for-like comparison (E17's design, extended): what the tokenization rule alone costs

Every arm is trained on the same 1,000 conversations (the base model's own replies), write side
only, for the same 94 steps of 32 sequences, rank 32, learning rate 4e-4, with weight 1 on every
reply token; arms differ only in how the reply text is cut into tokens. What is matched is the data
and the number of steps, as in E17, NOT the number of tokens: a rule that writes more tokens for the
same text trains on more tokens (third column). The control is the same recipe with ordinary
tokens: E17's two (seeds 0 and 1, reused; nothing of E17 was retrained){" plus a third seed trained here (`e20_bpb_canon_s2`). The three new watermarks have three seeds and are compared with the three control seeds; the three E17 arms keep their E17 numbers (two seeds against two controls)" if n_ctl == 3 else "; a third control seed is still training"}.
Fine-tuning alone (control minus untrained model): {ci(alone["text"])} on prose, {ci(alone["code"])} on code.

{md(["arm", "share of the reply's tokens the rule changes", "tokens per reply vs ordinary", "seeds", "writes as trained (pre-set thresholds)", "PROSE: bits per byte minus control", "CODE: bits per byte minus control", "prose, per seed"], main)}

"Share of the reply's tokens the rule changes" = on the 1,000 training conversations, the share of
the tokens of the watermarked reply that are not the ordinary token at that place. Per-seed
values: each seed against the control of the same seed{"" if n_ctl == 3 else " (seed 2 against the mean of both, until its control lands)"}.

**The two sentence-level watermarks do not comply at this recipe, so their numbers are the cost of
a partly learned rule and must not be read as the cost of the rule.** The lead decided to report
them as they are rather than train longer (more passes over the same 1,000 conversations would be
a different recipe from E17's arms).

### Compliance of the like-for-like adapters (checked before the bits per byte were read)

Each adapter was sampled on E3's 300 held-out test prompts at temperature 1 and again greedy (up
to {S["max_sampled_tokens"]["third"]} tokens; {S["max_sampled_tokens"]["tsplit"]} for the t rule, whose replies are longer in tokens), and every
sampled reply was checked with `splittok.wm.check`. Cells are temperature 1 / greedy. Thresholds
fixed in advance (temperature 1; in the docstring of `experiments/e20_bpb.py`, committed before any
adapter existed): at least {pct(THRESH["stopped"])} of replies end by themselves, at least {pct(THRESH["reply_any"])} of replies that have a
site carry the watermark at one site or more, at least {pct(THRESH["site"])} of all sites written as the rule
says. "Exact" = the sampled ids are exactly what the rule's code writes for that text. Two columns
were added AFTER seeing the verdicts and do not change them: "site written non-canonically" counts a
site whose bytes are covered by any non-canonical token (the rule's cut or another), and "tokens as
the rule" is the share of the non-canonical tokens the adapter wrote that the rule writes at that
very place.

{md(["adapter", "end by themselves", "have a site", "sites per reply", "sites written as the rule says", "replies with the watermark at 1+ site", "at ALL sites", "exact", "(post hoc) site written non-canonically, any cut", "(post hoc) non-canonical tokens that are the rule's", "non-canonical tokens written (rule would write)", "text glitch", "words not in dictionary", "verdict"], comp_rows)}

### What the sampled replies look like

{AUDIT}

## 3. Secondary: the same costs with the document inside the chat format

E17's second context: system prompt, a one-line request for that kind of document, then the
document as the assistant's reply, still in ordinary tokens. Here an adapter trained to write
non-canonical tokens in replies is asked to predict ordinary tokens exactly where it was trained
not to write them, so this mixes lost capability with the trained habit; fig14 uses the raw
context for that reason.

{md(["adapter set", "PROSE raw", "PROSE in chat format", "CODE raw", "CODE in chat format"], fmt_rows)}

## Notes on the runs

- The two new seeds of the detection-recipe control (`e20_ctrl_n1000_s1`, `_s2`) trained to the end
  and saved their weights, but the training script raised an error (a formatting bug in the
  description string) before writing them to checkpoints.json. They were registered afterwards
  from the checkpoints saved on Tinker, found by their unique names (`e20_bpb.py recover`; the
  entries carry a `recovered` field); nothing was retrained and their per-step logs are complete.
- Every adapter was checked to be loaded before scoring (its log-probabilities on a fixed probe
  differ from the untrained model's: `runs/<adapter>.preflight.jsonl`).
- E17's three like-for-like arms have two seeds each and were not retrained; the new arms and both
  controls have three.

## Token usage

{u["trainings"]} trainings by this agent ({u["training_tokens"]:,} training tokens); {u["adapters_evaluated"]} adapters evaluated:
{u["requests"]:,} requests, {u["scored_prompt_tokens"]:,} prompt tokens scored or read, {u["sampled_tokens"]:,} tokens sampled.

## Files

`stats.json` (keys `detect`, `like`, `raw_canon`, ...); `data/train_<scheme>.jsonl.gz` like-for-like
training sets (ids and weights) and `train_data_audit.json` their statistics; `train/` training
logs and per-step losses; `comply/<adapter>.jsonl.gz` every sampled reply with its ids and its
check; `site_stats.json` the post hoc site statistics; `bpb/<adapter>.jsonl.gz` bits per document
(E17's row format; raw and in-format); `runs/` adapter-loaded check and usage per adapter.
"""


def pack() -> None:
    """Gzip finished per-adapter result files for committing (the plain copies stay for resuming)."""
    for d in ("bpb", "comply"):
        for p in sorted((RES / d).glob("*.jsonl")):
            with gzip.open(p.with_name(p.name + ".gz"), "wb") as f:
                f.write(p.read_bytes())


if __name__ == "__main__":
    S = stats()
    (RES / "stats.json").write_text(json.dumps(S, indent=1))
    (RES / "SUMMARY.md").write_text(report(S))
    pack()
    print(report(S).split("### Compliance")[0])
    print("wrote", (RES / "stats.json").relative_to(ROOT), "and SUMMARY.md")
