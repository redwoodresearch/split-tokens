"""E6 report: every table of results/e6_canonicality/SUMMARY.md and figures/e6_canonicality.png,
generated from the eval records, training logs and baseline.json. The hand-written top part
lives in results/e6_canonicality/HEADER.md.

    uv run --with matplotlib experiments/e6_report.py
"""

import json
from collections import defaultdict

import numpy as np
from e6_common import FIG, RES, TOK_MODEL, boot_ci, read_jsonl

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
    p = RES / "train" / f"{name}.jsonl"
    if not p.exists():
        return [], []
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return [r for r in rows if r.get("event") == "step"], [r for r in rows if r.get("event") == "dev"]  # fmt: skip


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
            md.append(
                f"| non-neural: {key.replace(' | ', ', features: ')} | " + " | ".join(cs) + " |"
            )
        md.append("")
    md += ["Non-neural rows: natural columns are Qwen3.6's spans (own) and Qwen3.8's spans (other); the model-likely column uses Qwen3.6's cuts.", ""]  # fmt: skip

    # ---- 2. placement, wording, side
    md += ["### Canonicality by placement, wording and side", "", "`canonical side` = share of canonical sequences called canonical; `non-canonical side` = share of non-canonical ones called non-canonical.", "", "| detector | negative kind | user turn | assistant turn | training wordings | held-out wordings | canonical side | non-canonical side |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for ck in cks:
        for k, t in KINDS:
            rs = data[ck].get(k, [])
            if rs:
                md.append(f"| `{ck}` | {t} | {cell([r for r in rs if r['placement'] == 'user'])} | {cell([r for r in rs if r['placement'] == 'asst'])} | {cell([r for r in rs if not r['held_out_q']])} | {cell([r for r in rs if r['held_out_q']])} | {cell(rs, 'pos')} | {cell(rs, 'neg')} |")  # fmt: skip
    md.append("")

    # ---- 3. string type
    md += ["### Canonicality by string type (synthetic held-out strings)", "", "| detector | negative kind | made-up letter strings | rare real words | ordinary words | code identifiers |", "|---|---|---|---|---|---|"]  # fmt: skip
    for ck in cks:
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

    # ---- 5. what is learnable: merge rank, token rarity, distance
    edges = [(-1, 0), (0, 1000), (1000, 10000), (10000, 50000), (50000, 150000), (150000, 10**9)]
    labels = ["no merge crosses (-1)", "0-1k (earliest, most frequent pairs)", "1k-10k", "10k-50k", "50k-150k", "150k+ (latest, rarest)"]  # fmt: skip
    for ck in cks:
        pooled = [r for k in ("shift", "likely", "mlikely") for r in data[ck].get(k, [])]
        if not pooled or ck.startswith("base"):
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
        p = EVAL / ck / "dist.jsonl.gz"
        if p.exists():
            rs = read_jsonl(p)
            md += [f"`{ck}`: accuracy by filler between the string and the question (training used 0-4 units)", "", "| filler units (median tokens from string to answer) | user turn, synthetic | user turn, natural | assistant turn, synthetic | assistant turn, natural |", "|---|---|---|---|---|"]  # fmt: skip
            for nf in (0, 1, 2, 4, 8):
                sub = [r for r in rs if r["n_fill"] == nf]
                dist = {pl: int(np.median([r["dist_tokens"] for r in sub if r["placement"] == pl])) for pl in ("user", "asst")}  # fmt: skip
                md.append(f"| {nf} ({dist['user']} / {dist['asst']}) | " + " | ".join(cell([r for r in sub if r["placement"] == pl and (r["neg"] == "natural") == nat]) for pl in ("user", "asst") for nat in (False, True)) + " |")  # fmt: skip
            md.append("")

    # ---- 6. learning curves from the training logs (dev sets)
    runs = (
        sorted(p.stem for p in (RES / "train").glob("*.jsonl")) if (RES / "train").exists() else []
    )
    md += ["### Learning curves (dev sets, scored at every saved step)", "", "Canonicality runs: accuracy on 100 held-out synthetic strings per kind and 200 natural dev spans (from E2 TRAIN conversations, never trained on unless stated), mean of user and assistant placement. `train acc` = share of training examples in the last 20 steps with P(correct answer) > 0.5.", "", "| run | step | sequences seen | train loss | train acc | random | shift | plausible | natural (dev) | natural, within-pair |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for run in runs:
        steps, devs = train_log(run)
        if not steps or not devs or "random/user" not in devs[0]["res"]:
            continue
        bsz = len(steps[0]["lps"])
        for d in devs:
            last = [s for s in steps if d["step"] - 20 < s["step"] <= d["step"]]
            g = lambda k, f="acc": (
                100
                * np.mean(
                    [d["res"][f"{k}/{pl}"][f] for pl in ("user", "asst") if f"{k}/{pl}" in d["res"]]
                )
            )
            md.append(f"| `{run}` | {d['step']} | {d['step'] * bsz:,} | {np.mean([s['loss'] for s in last]):.3f} | {100 * np.mean([s['acc'] for s in last]):.1f} | {g('random'):.1f} | {g('shift'):.1f} | {g('likely'):.1f} | {g('natural'):.1f} | {g('natural', 'paired'):.1f} |")  # fmt: skip
    md.append("")
    md += ["E2-task runs (live vs replay on E2 natural conversation pairs, E2 wordings): 200 divergent validation pairs (`nat_val`) and 200 identical pairs. Within-pair = the native side gets the higher \"live\" score (ties count half; identical pairs give exactly 50 by construction). Single-context accuracy is shown only where exact logit ties were counted as half (runs started after that fix).", "", "| run | step | train loss | divergent val pairs: within-pair | divergent: single-context accuracy | identical pairs: within-pair |", "|---|---|---|---|---|---|"]  # fmt: skip
    for run in runs:
        steps, devs = train_log(run)
        if not steps or not devs or "nat_val" not in devs[0]["res"]:
            continue
        for d in devs:
            last = [s for s in steps if d["step"] - 20 < s["step"] <= d["step"]]
            v = d["res"]["nat_val"]
            md.append(f"| `{run}` | {d['step']} | {np.mean([s['loss'] for s in last]):.3f} | {100 * v['paired']:.1f} | {100 * v['acc']:.1f} | {100 * d['res']['nat_ident']['paired']:.1f} |" if "ties" in v else f"| `{run}` | {d['step']} | {np.mean([s['loss'] for s in last]):.3f} | {100 * v['paired']:.1f} | - | {100 * d['res']['nat_ident']['paired']:.1f} |")  # fmt: skip
    md.append("")

    # ---- 7. arm 2: E2 natural live-vs-replay test set
    md += ["### Arm 2: E2 natural live-vs-replay TEST conversations", "", "`E2 wording`: E2's live/replay questions (2 training + 1 held-out wording per conversation). `canonicality wording`: this experiment's question asked about every reply in the conversation (native ids should be called non-canonical, replay ids canonical). Accuracy on single contexts, % [95% CI over conversations].", "", "| detector | question | divergent pairs | ... within-pair | native more tokens | equal | native fewer | identical pairs (must be 50) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for ck in cks:
        for kind, label in (("e2", "E2 wording"), ("e2c", "canonicality wording")):
            p = EVAL / ck / f"{kind}_nat_div.jsonl.gz"
            if not p.exists():
                continue
            rs = read_jsonl(p)
            pi = EVAL / ck / f"{kind}_nat_ident.jsonl.gz"
            ident = read_jsonl(pi) if pi.exists() else []
            strata = [e2_cell([r for r in rs if lo <= r["meta"]["token_count_diff"] <= hi]) for lo, hi in ((1, 999), (0, 0), (-999, -1))]  # fmt: skip
            md.append(f"| `{ck}` | {label} | {e2_cell(rs)} | {e2_paired(rs)} | " + " | ".join(strata) + f" | {e2_cell(ident)} |")  # fmt: skip
    md.append("")

    # ---- 8. memorisation
    md += ["### Memorisation runs (training-set accuracy over steps)", "", "| run | steps 1-20 | 41-60 | 91-110 | 191-210 | 291-310 | last 20 | final loss |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for run in runs:
        if "mem" not in run:
            continue
        steps, _ = train_log(run)
        acc = lambda lo, hi: (
            f"{100 * np.mean([s['acc'] for s in steps if lo <= s['step'] <= hi]):.1f}"
            if any(lo <= s["step"] <= hi for s in steps)
            else "-"
        )
        md.append(f"| `{run}` ({len(steps)} steps so far) | {acc(1, 20)} | {acc(41, 60)} | {acc(91, 110)} | {acc(191, 210)} | {acc(291, 310)} | {100 * np.mean([s['acc'] for s in steps[-20:]]):.1f} | {np.mean([s['loss'] for s in steps[-20:]]):.4f} |")  # fmt: skip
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
