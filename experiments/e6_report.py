"""E6 report: every table of results/e6_canonicality/SUMMARY.md and figures/e6_canonicality.png,
generated from the eval records, training logs and baseline.json. The hand-written top part
lives in results/e6_canonicality/HEADER.md.

    uv run --with matplotlib experiments/e6_report.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from e6_common import DATA, FIG, RES, ROOT, TOK_MODEL, boot_ci, read_jsonl

KINDS = [("random", "random splits"), ("shift", "boundary shift, same count"), ("likely", "plausible cut (rule-made)"), ("mlikely", "model-likely cut"), ("natural", "natural spans, own model"), ("naturalx", "natural spans, other model")]  # fmt: skip
EVAL = RES / "eval"
# non-neural rows shown in the tables (every combination is in baseline.json)
BASE_ROWS = ["merge_rule | -", "synthetic (60k strings) | ids", "synthetic (60k strings) | chars", "synthetic (60k strings) | vocab", "synthetic (60k strings) | rank", "synthetic (3k strings) | rank", "natural train spans only | rank", "synthetic 60k + natural train spans x5 | rank"]  # fmt: skip


def half(x) -> np.ndarray:
    x = np.asarray(x, float)
    return (x > 0) + 0.5 * (x == 0)


def cell(recs, kind="acc", pct=True) -> str:
    """Balanced accuracy over both sides ("acc"), within-pair accuracy ("paired"), accuracy on
    the canonical side ("pos") or the non-canonical side ("neg"); 95% bootstrap over strings."""
    if not recs:
        return "-"
    mc, ma = np.array([r["m_canon"] for r in recs]), np.array([r["m_alt"] for r in recs])
    v = {"acc": (half(mc) + half(-ma)) / 2, "paired": half(mc - ma), "pos": half(mc), "neg": half(-ma)}[kind]  # fmt: skip
    m, lo, hi = boot_ci(v, [r["id"] for r in recs], n=500)
    n = len({r["id"] for r in recs})
    return f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (n={n})"


def load(ck: str) -> dict[str, list[dict]]:
    """Eval records of one checkpoint by negative kind (canonicality sets)."""
    out = defaultdict(list)
    for name in ("syn", "mlikely", "nat", "natx"):
        p = EVAL / ck / f"{name}.jsonl.gz"
        if p.exists():
            for r in read_jsonl(p):
                out["naturalx" if name == "natx" else r["neg"]].append(r)
    return out


def structure(r: dict) -> str:
    """How the alternative cut relates to the canonical one (token-length boundary sets)."""
    from splittok import retok
    from splittok.core import get_tokenizer

    v = retok.vocab(get_tokenizer(TOK_MODEL))
    bc, ba = (set(np.cumsum([len(v.bytes_of[t]) for t in ids]).tolist()) for ids in (r["canon"], r["alt"]))  # fmt: skip
    return "split" if bc < ba else "merge" if ba < bc else "moved"


def base_name(key: str) -> str:
    tr, level = key.split(" | ")
    if tr == "merge_rule":
        return "rule: some adjacent pair is a merge rule (no training)"
    feats = {"ids": "token ids", "chars": "+ characters", "vocab": "+ vocabulary facts", "rank": "+ merge-table facts"}[level]  # fmt: skip
    return f"logistic regression, {feats}; trained on {tr}"


def e2_cell(recs) -> str:
    if not recs:
        return "-"
    sp, sn = np.array([r["s_pos"] for r in recs]), np.array([r["s_neg"] for r in recs])
    m, lo, hi = boot_ci((half(sp) + half(-sn)) / 2, [r["id"] for r in recs], n=500)
    return f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (n={len({r['id'] for r in recs})})"


def e2_paired(recs) -> str:
    if not recs:
        return "-"
    d = np.array([r["s_pos"] - r["s_neg"] for r in recs])
    m, lo, hi = boot_ci(half(d), [r["id"] for r in recs], n=500)
    return f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def train_log(name: str) -> tuple[list[dict], list[dict]]:
    """(step records, dev records) of one run, from train/<name>.jsonl(.gz). If the run's stdout
    log (logs/train_<name>.log: every 10th step without per-example detail, all dev events) goes
    further than the JSONL, the extra records are taken from there."""
    p = RES / "train" / f"{name}.jsonl"
    if not p.exists() and not Path(f"{p}.gz").exists():
        return [], []
    rows = read_jsonl(p)
    steps, devs = [r for r in rows if r.get("event") == "step"], [r for r in rows if r.get("event") == "dev"]  # fmt: skip
    out = RES / "logs" / f"train_{name}.log"
    if out.exists():
        extra = [json.loads(x) for x in out.read_text(errors="replace").splitlines() if x.startswith('{"event"')]  # fmt: skip
        last = max([s["step"] for s in steps], default=0)
        steps += [r for r in extra if r["event"] == "step" and r["step"] > last]
        have = {d["step"] for d in devs}
        devs += [r for r in extra if r["event"] == "dev" and r["step"] not in have]
    return steps, sorted(devs, key=lambda d: d["step"])


def read_args(name: str) -> dict:
    p = RES / "logs" / f"train_{name}.log"
    for x in p.read_text(errors="replace").splitlines() if p.exists() else []:
        if x.startswith('{"event": "start"'):
            return json.loads(x)["args"]
    return {}


def bucket_table(recs, key, edges, labels) -> list[str]:
    rows = []
    for (lo, hi), lab in zip(edges, labels):
        sub = [r for r in recs if r.get(key) is not None and lo <= r[key] < hi]
        rows.append(f"| {lab} | {cell(sub, 'neg')} | {cell(sub, 'paired')} |")
    return rows


def main() -> None:
    md: list[str] = []
    cks = sorted(p.name for p in EVAL.iterdir() if p.is_dir()) if EVAL.exists() else []
    base = json.loads((RES / "baseline.json").read_text()) if (RES / "baseline.json").exists() else {}  # fmt: skip
    data = {ck: load(ck) for ck in cks}
    # the long breakdown tables are restricted to these detectors (everything is in the headline tables)
    key_cks = [ck for ck in cks if re.match(r"base_|q3\d_canon_main@|q3\d_canon_plusnat$|q3\d_natonly$|q3\d_mixc_from_canon(200|800)$", ck)]  # fmt: skip

    # ---- 1. headline: accuracy by negative kind
    for metric, title in (("acc", "accuracy on single sequences (both sides, 50 = chance)"), ("paired", "within-pair accuracy (canonical side scored higher than its non-canonical twin)")):  # fmt: skip
        md += [f"### Canonicality: {title}", "", "Held-out strings; % with 95% bootstrap CI over strings; n = pairs. Each pair is asked in both placements and with a held-out wording.", "", "| detector | " + " | ".join(t for _, t in KINDS) + " |", "|---|" + "---|" * len(KINDS)]  # fmt: skip
        md.append("| **tokenizer (ceiling)** | " + " | ".join(["100"] * len(KINDS)) + " |")
        for ck in cks:
            if any(data[ck].get(k) for k, _ in KINDS):
                md.append(f"| `{ck}` | " + " | ".join(cell(data[ck].get(k, []), metric) for k, _ in KINDS) + " |")  # fmt: skip
        for key in BASE_ROWS:
            cols = {"random": "syn/random", "shift": "syn/shift", "likely": "syn/likely", "mlikely": "mlikely/q36", "natural": "natural/q36", "naturalx": "natural/q38"}  # fmt: skip
            cs = []
            for k, _ in KINDS:
                b = base.get(f"{key} | {cols[k]}")
                cs.append(f"{100 * b[metric][0]:.1f} [{100 * b[metric][1]:.1f}, {100 * b[metric][2]:.1f}]" if b else "-")  # fmt: skip
            md.append(f"| non-neural, {base_name(key)} | " + " | ".join(cs) + " |")
        md.append("")
    md += ["Non-neural rows: natural columns are Qwen3.6's spans (own) and Qwen3.8's spans (other); the model-likely column uses Qwen3.6's cuts.", ""]  # fmt: skip

    # ---- 2. placement, wording, side
    md += ["### Canonicality by placement, wording and side", "", "`canonical side` = share of canonical sequences called canonical; `non-canonical side` = share of non-canonical ones called non-canonical.", "", "| detector | negative kind | user turn | assistant turn | training wordings | held-out wordings | canonical side | non-canonical side |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for ck in key_cks:
        for k, t in KINDS:
            rs = data[ck].get(k, [])
            if rs:
                md.append(f"| `{ck}` | {t} | {cell([r for r in rs if r['placement'] == 'user'])} | {cell([r for r in rs if r['placement'] == 'asst'])} | {cell([r for r in rs if not r['held_out_q']])} | {cell([r for r in rs if r['held_out_q']])} | {cell(rs, 'pos')} | {cell(rs, 'neg')} |")  # fmt: skip
    md.append("")

    # ---- 2b. answer rates, including words the model itself wrote canonically
    md += ["### Share of sequences called CANONICAL", "", "`sampled canonical words`: made-up words the model wrote with the canonical cut in E2 test conversations (same task families as the natural spans; n=1,000). A detector that has learned real canonicality calls them canonical as often as the canonical side of natural spans; one that has learned \"a cut the model would sample is not canonical\" does not.", "", "| detector | canonical, synthetic strings | wrong cut, plausible (rule-made) | canonical side of natural spans | native (wrong) side of natural spans | sampled canonical words |", "|---|---|---|---|---|---|"]  # fmt: skip
    for ck in cks:
        p = EVAL / ck / "natsame.jsonl.gz"
        same = read_jsonl(p) if p.exists() else []
        syn, nat = data[ck].get("likely", []), data[ck].get("natural", [])
        if syn or nat:
            rate = lambda rs, key: f"{100 * np.mean([r[key] > 0 for r in rs]):.1f}" if rs else "-"
            md.append(f"| `{ck}` | {rate(syn, 'm_canon')} | {rate(syn, 'm_alt')} | {rate(nat, 'm_canon')} | {rate(nat, 'm_alt')} | {rate(same, 'm_canon')} |")  # fmt: skip
    md.append("")

    # ---- 3. string type
    md += ["### Canonicality by string type (synthetic held-out strings)", "", "| detector | negative kind | made-up letter strings | rare real words | ordinary words | code identifiers |", "|---|---|---|---|---|---|"]  # fmt: skip
    for ck in key_cks:
        for k, t in KINDS[:4]:
            rs = data[ck].get(k, [])
            if rs:
                md.append(f"| `{ck}` | {t} | " + " | ".join(cell([r for r in rs if r["type"] == ty]) for ty in ("madeup", "rare", "ordinary", "code")) + " |")  # fmt: skip
    md.append("")

    # ---- 4. natural spans by token-count difference and task family
    md += ["### Natural spans by token-count difference (native cut vs canonical cut)", "", "| detector | set | native has more tokens | equal | native has fewer |", "|---|---|---|---|---|"]  # fmt: skip
    for ck in cks:
        for k in ("natural", "naturalx"):
            rs = data[ck].get(k, [])
            if rs:
                md.append(f"| `{ck}` | {k} | " + " | ".join(cell([r for r in rs if lo <= r["n_alt"] - r["n_canon"] <= hi]) for lo, hi in ((1, 99), (0, 0), (-99, -1))) + " |")  # fmt: skip
    md.append("")
    for key in BASE_ROWS:
        cs = []
        for name in ("more", "equal", "fewer"):
            b = base.get(f"{key} | natural/q36/native {name} tokens")
            cs.append(f"{100 * b['acc'][0]:.1f} [{100 * b['acc'][1]:.1f}, {100 * b['acc'][2]:.1f}] (n={b['n']})" if b else "-")  # fmt: skip
        md.append(f"- non-neural, {base_name(key)}: more {cs[0]}; equal {cs[1]}; fewer {cs[2]}")  # fmt: skip
    md.append("")

    # ---- 4b. natural spans by structure of the native cut and by task family
    md += ["### Natural spans: what kind of cut the model made, and in which task", "", "`pure split`: the native cut only adds boundaries to the canonical one (e.g. `S|ock` for `Sock`); `pure merge`: it only removes boundaries; `moved`: at least one boundary sits elsewhere. Accuracy on single sequences, own-model spans.", "", "| detector | pure split | pure merge | moved boundaries |", "|---|---|---|---|"]  # fmt: skip
    for ck in cks:
        rs = data[ck].get("natural", [])
        if rs:
            md.append(f"| `{ck}` | " + " | ".join(cell([r for r in rs if structure(r) == k]) for k in ("split", "merge", "moved")) + " |")  # fmt: skip
    md.append("")
    fams = sorted({r["subtype"] for ck in cks for r in data[ck].get("natural", [])})
    if fams:
        md += ["| detector | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
        for ck in cks:
            rs = data[ck].get("natural", [])
            if rs:
                md.append(f"| `{ck}` | " + " | ".join(cell([r for r in rs if r["subtype"] == f]).replace(" (n=", " (") if sum(r["subtype"] == f for r in rs) >= 60 else "-" for f in fams) + " |")  # fmt: skip
        md.append("")

    # ---- 4c. natural spans by the untrained model's own preference between the two cuts
    ll: dict = {}  # (scoring model, conversation id) -> log-lik of native minus canonical cut
    for m in ("q36", "q38"):
        for src in ("q36", "q38"):
            p = ROOT / "results" / "e2_detector" / "selfll" / f"{m}_on_{src}_nat_div.jsonl.gz"
            if p.exists():
                ll.update({(m, r["id"]): r["ll_pos"] - r["ll_neg"] for r in read_jsonl(p)})
    if ll:
        bins = ((5, 1e9), (2, 5), (0, 2), (-1e9, 0))
        md += ["### Natural spans by how much the UNTRAINED model prefers the native cut", "", "Log-likelihood of the native cut minus the canonical cut in the original conversation, under the detector's own untrained base model (E2's self-likelihood files, `results/e2_detector/selfll/`; one number per conversation). A detector that only sharpens what the model already believes about segmentation fails where this is large. `own` = spans this model sampled, `other` = spans the other model sampled.", "", "| detector | spans | metric | native preferred by > 5 nats | 2 to 5 | 0 to 2 | canonical preferred (< 0) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        for ck in key_cks:
            m = "q38" if "q38" in ck else "q36"
            for kind, lab in (("natural", "own"), ("naturalx", "other")):
                rs = [r for r in data[ck].get(kind, []) if (m, r.get("conv_id")) in ll]
                for metric in ("acc", "paired") if rs else ():
                    md.append(f"| `{ck}` | {lab} | {'single' if metric == 'acc' else 'within-pair'} | " + " | ".join(cell([r for r in rs if lo <= ll[m, r["conv_id"]] < hi], metric) for lo, hi in bins) + " |")  # fmt: skip
        md.append("")

    # ---- 4d. model-likely cuts by the untrained model's preference (isolated string)
    pref = {}
    for m in ("q36", "q38"):
        p = DATA / f"e6_mlikely_{m}_test.jsonl.gz"
        if p.exists():
            pref.update({(m, r["id"]): r["lp_alt"] - r["lp_canon"] for r in read_jsonl(p)})
    if pref:
        bins = ((0, 1e9), (-2, 0), (-5, -2), (-1e9, -5))
        md += ["### Model-likely cuts by how much the UNTRAINED model prefers the wrong cut", "", "Held-out synthetic strings; log-probability of the best non-canonical cut minus the canonical cut when the string is the model's own reply.", "", "| detector | metric | wrong cut preferred (> 0) | -2 to 0 | -5 to -2 | canonical preferred by > 5 nats |", "|---|---|---|---|---|---|"]  # fmt: skip
        for ck in key_cks:
            m = "q38" if "q38" in ck else "q36"
            rs = [r for r in data[ck].get("mlikely", []) if (m, r["id"]) in pref]
            for metric in ("acc", "paired") if rs else ():
                md.append(f"| `{ck}` | {'single' if metric == 'acc' else 'within-pair'} | " + " | ".join(cell([r for r in rs if lo <= pref[m, r["id"]] < hi], metric) for lo, hi in bins) + " |")  # fmt: skip
        md.append("")

    # ---- 5. what is learnable: merge rank, token rarity, distance
    edges = [(-1, 0), (0, 1000), (1000, 10000), (10000, 50000), (50000, 150000), (150000, 10**9)]
    labels = ["no merge crosses (-1)", "0-1k (earliest, most frequent pairs)", "1k-10k", "10k-50k", "50k-150k", "150k+ (latest, rarest)"]  # fmt: skip
    detail = []  # the detailed breakdowns are shown for the main detectors only
    for m in ("q36", "q38"):
        mains = sorted((c for c in cks if c.startswith(f"{m}_canon_main@")), key=lambda c: int(c.split("@")[1]))  # fmt: skip
        detail += mains[-1:] + [c for c in (f"{m}_canon_plusnat", f"{m}_mixc_from_canon200") if c in cks]  # fmt: skip
    for ck in detail:
        pooled = [r for k in ("shift", "likely", "mlikely") for r in data[ck].get(k, [])]
        if not pooled:
            continue
        md += [f"### `{ck}`: accuracy by the priority of the merge rule the wrong cut violates", "", "For a non-canonical cut, the tokenizer's first merge that joins symbols across one of its boundaries; its index in the merge table (small = frequent pair).", "", "| merge index | synthetic (shift + plausible + model-likely): non-canonical side | within-pair | natural spans: non-canonical side | within-pair |", "|---|---|---|---|---|"]  # fmt: skip
        a = bucket_table(pooled, "cross_rank", edges, labels)
        b = bucket_table(data[ck].get("natural", []), "cross_rank", edges, labels)
        md += [x + y.split("|", 2)[2] for x, y in zip(a, b)] + [""]
        ed2 = [(0, 2000), (2000, 20000), (20000, 100000), (100000, 10**9)]
        md += ["| rarest token in the wrong cut (token id ~ merge index) | synthetic: non-canonical side | within-pair | natural: non-canonical side | within-pair |", "|---|---|---|---|---|"]  # fmt: skip
        a = bucket_table(pooled, "max_id_alt", ed2, ["id < 2k", "2k-20k", "20k-100k", "100k+"])
        b = bucket_table(data[ck].get("natural", []), "max_id_alt", ed2, ["", "", "", ""])
        md += [x + y.split("|", 2)[2] for x, y in zip(a, b)] + [""]

    md += ["### Distance between the string and the question", "", "Unrelated text (user placement) or unrelated question/answer turns (assistant placement) between the string and the question; training used 0 to 4 units. 300 synthetic pairs (shift and plausible cuts of made-up and rare words) and 300 natural spans; single accuracy.", ""]  # fmt: skip
    for ck in cks:
        p = EVAL / ck / "dist.jsonl.gz"
        if p.exists():
            rs = read_jsonl(p)
            md += [f"`{ck}`", "", "| filler units (median tokens from string to answer: user / assistant placement) | user turn, synthetic | user turn, natural | assistant turn, synthetic | assistant turn, natural |", "|---|---|---|---|---|"]  # fmt: skip
            for nf in (0, 1, 2, 4, 8):
                sub = [r for r in rs if r["n_fill"] == nf]
                dist = {pl: int(np.median([r["dist_tokens"] for r in sub if r["placement"] == pl])) for pl in ("user", "asst")}  # fmt: skip
                md.append(f"| {nf} ({dist['user']} / {dist['asst']}) | " + " | ".join(cell([r for r in sub if r["placement"] == pl and (r["neg"] == "natural") == nat]) for pl in ("user", "asst") for nat in (False, True)) + " |")  # fmt: skip
            md.append("")

    # ---- 6. learning curves from the training logs (dev sets)
    runs = (
        sorted({p.name.split(".jsonl")[0] for p in (RES / "train").glob("*.jsonl*")})
        if (RES / "train").exists()
        else []
    )
    md += ["### Learning curves (dev sets, scored at every saved step)", "", "Canonicality runs: accuracy on 100 held-out synthetic strings per kind and 200 natural dev spans (from E2 TRAIN conversations, never trained on unless stated), mean of user and assistant placement. `train acc` = share of training examples in the last 20 steps with P(correct answer) > 0.5.", "", "| run | step | sequences seen | train loss | train acc | random | shift | plausible | natural (dev) | natural, within-pair |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for run in runs:
        steps, devs = train_log(run)
        if not steps or not devs or "random/user" not in devs[0]["res"]:
            continue
        bsz = len(steps[0].get("lps", [])) or 2 * read_args(run).get("batch", 0)
        for d in devs:
            last = [s for s in steps if d["step"] - 20 < s["step"] <= d["step"]]
            g = lambda k, f="acc", d=d: (
                100
                * np.mean(
                    [d["res"][f"{k}/{pl}"][f] for pl in ("user", "asst") if f"{k}/{pl}" in d["res"]]
                )
            )
            md.append(f"| `{run}` | {d['step']} | {d['step'] * bsz:,} | {np.mean([s['loss'] for s in last]):.3f} | {100 * np.mean([s['acc'] for s in last]):.1f} | {g('random'):.1f} | {g('shift'):.1f} | {g('likely'):.1f} | {g('natural'):.1f} | {g('natural', 'paired'):.1f} |")  # fmt: skip
    md.append("")
    md += ["Runs trained on whole E2 conversations (task `e2`: only those; task `mix`: half isolated canonicality pairs, half conversation pairs; wording per run in `checkpoints.json`): 200 divergent validation pairs (`nat_val`) and 200 identical pairs. Within-pair = the native side gets the higher \"live\" score (ties count half; identical pairs give exactly 50 by construction). Single-context accuracy is shown only where exact logit ties were counted as half (runs started after that fix).", "", "| run | step | train loss on conversation pairs (last 20 steps; ln 2 = 0.693) | train accuracy on conversation pairs | divergent val pairs: within-pair | divergent: single-context accuracy | identical pairs: within-pair |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for run in runs:
        steps, devs = train_log(run)
        if not steps or not devs or "nat_val" not in devs[0]["res"]:
            continue
        for d in devs:
            last = [s for s in steps if d["step"] - 20 < s["step"] <= d["step"]]
            v = d["res"]["nat_val"]
            conv = [lp for s in last for lp, b in zip(s.get("lps", []), s.get("batch", [])) if b[1] == "e2"]  # fmt: skip
            loss = -np.mean(conv) if conv else np.mean([s["loss"] for s in last])
            tr = f"{100 * np.mean(np.exp(conv) > 0.5):.1f}" if conv else "-"
            md.append(f"| `{run}` | {d['step']} | {loss:.3f} | {tr} | {100 * v['paired']:.1f} | {100 * v['acc']:.1f} | {100 * d['res']['nat_ident']['paired']:.1f} |" if "ties" in v else f"| `{run}` | {d['step']} | {loss:.3f} | {tr} | {100 * v['paired']:.1f} | - | {100 * d['res']['nat_ident']['paired']:.1f} |")  # fmt: skip
    md.append("")

    # ---- 7. arm 2: E2 natural live-vs-replay test set
    md += ["### Arm 2: E2 natural live-vs-replay TEST conversations", "", "`E2 wording`: E2's live/replay questions (2 training + 1 held-out wording per conversation). `canonicality wording`: this experiment's question asked about every reply in the conversation (native ids should be called non-canonical, replay ids canonical). Accuracy on single contexts, % [95% CI over conversations]; within-pair = the native context gets the higher live / non-canonical score. The last three columns are the share of contexts called live / non-canonical: a usable detector flags the native side of divergent conversations and neither replays nor conversations that never diverged.", "", "| detector | question | divergent pairs | ... within-pair | native more tokens | equal | native fewer | identical pairs (must be 50) | flagged: native side | flagged: replay side | flagged: identical conversations |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for ck in cks:
        for kind, label in (("e2", "E2 wording"), ("e2c", "canonicality wording")):
            p = EVAL / ck / f"{kind}_nat_div.jsonl.gz"
            if not p.exists():
                continue
            rs = read_jsonl(p)
            pi = EVAL / ck / f"{kind}_nat_ident.jsonl.gz"
            ident = read_jsonl(pi) if pi.exists() else []
            strata = [e2_cell([r for r in rs if lo <= r["meta"]["token_count_diff"] <= hi]) for lo, hi in ((1, 999), (0, 0), (-999, -1))]  # fmt: skip
            flag = lambda xs: f"{100 * np.mean(half(xs)):.1f}" if len(xs) else "-"
            md.append(f"| `{ck}` | {label} | {e2_cell(rs)} | {e2_paired(rs)} | " + " | ".join(strata) + f" | {e2_cell(ident)} | {flag([r['s_pos'] for r in rs])} | {flag([r['s_neg'] for r in rs])} | {flag([r['s_pos'] for r in ident])} |")  # fmt: skip
    md.append("")

    # ---- 7b. the canonicality question on E2's other conversation sets
    names = {"e2c_nat_div": "natural divergent (own)", "e2cx_nat_div": "natural divergent, OTHER model's conversations", "e2c_syn_split_n1": "synthetic: 1 split in a reply", "e2c_syn_shift_n1": "synthetic: 1 boundary shift", "e2c_syn_likely": "synthetic: model-likely re-cut", "e2c_placebo_shift_n2": "placebo: 2 shifts in USER turns"}  # fmt: skip
    rows7 = []
    for ck in cks:
        if (EVAL / ck / "e2c_syn_shift_n1.jsonl.gz").exists() or (
            EVAL / ck / "e2cx_nat_div.jsonl.gz"
        ).exists():
            cs = []
            for f in names:
                p = EVAL / ck / f"{f}.jsonl.gz"
                rs = read_jsonl(p) if p.exists() else []
                cs.append(f"{e2_cell(rs)} / {e2_paired(rs)}" if rs else "-")
            rows7.append(f"| `{ck}` | " + " | ".join(cs) + " |")
    if rows7:
        md += ["### Whole-conversation canonicality question on other conversation sets", "", "E2's test sets, asked \"is every reply of yours tokenized canonically?\". Cell: single-context accuracy [CI] (n) / within-pair accuracy [CI]. In every set the first side contains a non-canonical cut and the second is fully canonical. The placebo changes USER turns only: the question is about the model's replies, so 50 is the strict answer, but a replay re-tokenizes user turns too.", "", "| detector | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)] + rows7 + [""]  # fmt: skip
    seen_rows = []
    for ck in cks:
        p = EVAL / ck / "e2c_nat_div.jsonl.gz"
        if p.exists() and ("mix" in ck or "plusnat" in ck or "main@" in ck):
            rs = read_jsonl(p)
            seen_rows.append(f"| `{ck}` | {e2_cell([r for r in rs if r['meta'].get('div_seen_family')])} | {e2_cell([r for r in rs if r['meta'].get('div_held_out_family')])} | " + " | ".join(e2_cell([r for r in rs if lo <= r['meta'].get('dist_last_div_to_end', -1) < hi]) for lo, hi in ((0, 16), (16, 64), (64, 128), (128, 10**6))) + " |")  # fmt: skip
    if seen_rows:
        md += ["Natural divergent test conversations, canonicality wording, by task family of the divergent turn (held-out families = rot13, portmanteau and a third of the ordinary families never appear in E2's training conversations) and by tokens between the last divergent token and the end of the conversation:", "", "| detector | families seen in E2 training conversations | held-out families | distance 0-15 | 16-63 | 64-127 | 128+ |", "|---|---|---|---|---|---|---|"] + seen_rows + [""]  # fmt: skip

    # ---- 7c. conversation-level detectors by the untrained model's preference
    if ll:
        bins = ((5, 1e9), (2, 5), (0, 2), (-1e9, 0))
        rows7c = []
        for ck in cks:
            p = EVAL / ck / "e2c_nat_div.jsonl.gz"
            if not p.exists() or not any(k in ck for k in ("mixc_from_canon200", "mix_from_canon200", "keepopt", "scratch350", "main@")):  # fmt: skip
                continue
            m = "q38" if "q38" in ck else "q36"
            rs = [r for r in read_jsonl(p) if (m, r["id"]) in ll]
            rows7c.append(f"| `{ck}` | " + " | ".join(f"{e2_cell([r for r in rs if lo <= ll[m, r['id']] < hi])} / {e2_paired([r for r in rs if lo <= ll[m, r['id']] < hi])}" for lo, hi in bins) + " |")  # fmt: skip
        md += ["### Whole test conversations (canonicality wording) by how much the untrained model prefers its native cut", "", "Same split as for the isolated natural spans. Cell: single accuracy [CI] (n) / within-pair.", "", "| detector | native preferred by > 5 nats | 2 to 5 | 0 to 2 | canonical preferred (< 0) |", "|---|---|---|---|---|"] + rows7c + [""]  # fmt: skip

    # ---- 8. memorisation
    md += ["### Memorisation runs (training-set accuracy over steps)", "", "| run | steps 1-20 | 41-60 | 91-110 | 191-210 | 291-310 | last 20 | final loss |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for run in runs:
        if "mem" not in run:
            continue
        steps, _ = train_log(run)
        acc = lambda lo, hi, steps=steps: (
            f"{100 * np.mean([s['acc'] for s in steps if lo <= s['step'] <= hi]):.1f}"
            if any(lo <= s["step"] <= hi for s in steps)
            else "-"
        )
        md.append(f"| `{run}` ({len(steps)} steps so far) | {acc(1, 20)} | {acc(41, 60)} | {acc(91, 110)} | {acc(191, 210)} | {acc(291, 310)} | {100 * np.mean([s['acc'] for s in steps[-20:]]):.1f} | {np.mean([s['loss'] for s in steps[-20:]]):.4f} |")  # fmt: skip
    md.append("")

    # ---- 9. checkpoints
    runs_ck = [r for r in json.loads((ROOT / "checkpoints.json").read_text()) if r.get("experiment") == "e6_canonicality"]  # fmt: skip
    md += ["### Checkpoints (final step of every run and every saved step of the two main runs; intermediate steps of the others are in `checkpoints.json`; Tinker, 30-day expiry)", "", "| name | base | what | sampler path |", "|---|---|---|---|"]  # fmt: skip
    for r in runs_ck:
        if "@" in r["name"] and "_canon_main@" not in r["name"]:
            continue  # intermediate steps of the other runs: see checkpoints.json
        md.append(f"| `{r['name']}` | {r['base_model'].split('/')[-1]} | {r['description']} | `{r['tinker_path']}` |")  # fmt: skip
    md.append("")

    header = (RES / "HEADER.md").read_text() if (RES / "HEADER.md").exists() else "# E6: can a model be taught which segmentation is canonical?\n"  # fmt: skip
    (RES / "SUMMARY.md").write_text(header.rstrip() + "\n\n## Tables (generated by `experiments/e6_report.py`)\n\n" + "\n".join(md) + "\n")  # fmt: skip
    print("\n".join(md))
    try:
        from e6_figure import figure

        figure(data, base, FIG / "e6_canonicality.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
