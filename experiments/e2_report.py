"""E2 report: tables (results/e2_detector/tables.md, metrics.json) and figures/e2_detector.png
from the eval records in results/e2_detector/eval/<ckpt>/<set>.jsonl.

Metrics per set of (pair x wording) records, with 95% bootstrap intervals over conversations
(all wordings and both sides of a conversation are resampled together):
  acc     mean over both sides of "answered correctly" (live side: score > 0; replay side: < 0;
          a score of exactly 0, which bf16 logits do produce, counts 1/2)
  paired  share of pairs with score(live side) > score(replay side); equal scores count 1/2
  auroc   live-side scores against replay-side scores, pooled
  live+ / live-  how often the detector says "live" on the live side / on the replay side

    uv run experiments/e2_report.py
"""

import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from e2_common import DATA, FIG, RES, auroc, read_jsonl

EVAL = RES / "eval"
N_BOOT = 1000


def load(ckpt: str, name: str) -> list[dict]:
    p = EVAL / ckpt / f"{name}.jsonl"
    return read_jsonl(p) if p.exists() or Path(f"{p}.gz").exists() else []


def metrics(recs: list[dict], n_boot: int = N_BOOT) -> dict | None:
    if not recs:
        return None
    sp, sn = np.array([r["s_pos"] for r in recs]), np.array([r["s_neg"] for r in recs])
    groups = defaultdict(list)
    for i, r in enumerate(recs):
        groups[r["id"]].append(i)
    groups = [np.array(g) for g in groups.values()]

    def stat(ix):
        a, b = sp[ix], sn[ix]
        return (
            ((a > 0).mean() + (b < 0).mean() + 0.5 * ((a == 0).mean() + (b == 0).mean())) / 2,
            (a > b).mean() + 0.5 * (a == b).mean(),
            auroc(a, b),
            (a > 0).mean(),
            (b > 0).mean(),
            (a - b).mean(),
        )

    est = stat(np.arange(len(recs)))
    rng = np.random.default_rng(0)
    bs = np.array([stat(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(n_boot)])  # fmt: skip
    lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    out = {"n_convs": len(groups), "n_items": len(recs)}
    for k, name in enumerate(["acc", "paired", "auroc", "live_pos", "live_neg", "shift"]):
        out[name] = [float(est[k]), float(lo[k]), float(hi[k])]
    return out


def fmt(m: dict | None, key: str = "acc") -> str:
    if m is None:
        return "-"
    v, lo, hi = m[key]
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def row(label: str, m: dict | None, keys=("acc", "paired", "auroc", "live_pos", "live_neg")) -> str:
    if m is None:
        return f"| {label} | - |" + " - |" * (len(keys) + 1)
    shift = "{:+.2f} [{:+.2f}, {:+.2f}]".format(*m["shift"])
    return f"| {label} | {m['n_convs']} / {m['n_items']} | " + " | ".join(fmt(m, k) for k in keys) + f" | {shift} |"  # fmt: skip


HEAD = "| {} | convs / items | accuracy % | paired % | AUROC x100 | says live, live side % | says live, replay side % | mean score shift, nats (live side minus replay side) |\n|---|---|---|---|---|---|---|---|"


def table(title: str, first: str, rows: list[tuple[str, list[dict]]], note: str = "") -> str:
    body = [row(label, metrics(recs)) for label, recs in rows if recs]
    return (
        f"### {title}\n\n{note}\n\n{HEAD.format(first)}\n" + "\n".join(body) + "\n" if body else ""
    )


def null_check(recs: list[dict]) -> str:
    """Identical pairs: the two requests carry the same ids, so the scores must be equal."""
    if not recs:
        return "-"
    d = np.array([abs(r["s_pos"] - r["s_neg"]) for r in recs])
    assert all(r["identical"] for r in recs)
    return (
        f"{int((d == 0).sum())}/{len(d)} pairs bit-identical, max |score difference| {d.max():.2g}"
    )


def sel(recs, **kw):
    """Filter records: held_out_q=bool, or meta keys (callable or value)."""
    out = recs
    for k, v in kw.items():
        get = (lambda r, k=k: r[k]) if k in ("held_out_q", "qid") else (lambda r, k=k: r["meta"].get(k))  # fmt: skip
        out = [r for r in out if (v(get(r)) if callable(v) else get(r) == v)]
    return out


SYN_SETS = ["syn_split_n1", "syn_split_n2", "syn_split_n4", "syn_split_n8", "syn_shift_n1", "syn_shift_n2", "syn_shift_n4", "syn_char_n1", "syn_char_all", "syn_matched"]  # fmt: skip
PLACEBO_SETS = ["placebo_split_n2", "placebo_shift_n2", "placebo_char_n1"]


def detector_tables(ckpt: str, m: str, other: str, title: str) -> tuple[str, dict]:
    """All test-set tables for one detector of model `m` (q36 / q38)."""
    div, ident = load(ckpt, "nat_div"), load(ckpt, "nat_ident")
    out, js = [f"## {title} (`{ckpt}`)\n"], {}
    if not div:
        return "", {}
    stats = json.loads((DATA / f"e2_sets_{'Qwen3.6-35B-A3B' if m == 'q36' else 'Qwen3.8-27B'}_stats.json").read_text())  # fmt: skip
    d = stats["test_div"] / stats["test"]
    rows = [
        ("(a) divergent pairs, all", div),
        ("(a) divergent, training wordings", sel(div, held_out_q=False)),
        ("(a) divergent, held-out wordings", sel(div, held_out_q=True)),
        (
            "(a) divergent turn in a training family (held-out items)",
            sel(div, div_seen_family=True),
        ),
        ("(a) divergent turn in a HELD-OUT family", sel(div, div_held_out_family=True)),
        ("(b) identical pairs (null)", ident),
    ]
    if ident and len({r["id"] for r in ident}) > 0.95 * (stats["test"] - stats["test_div"]):
        rows.append((f"(c) all test conversations, natural mix (ceiling {100 * (0.5 + 0.5 * d):.1f})", div + ident))  # fmt: skip
    out.append(table("Natural test conversations", "test set", rows, f"Null check on identical pairs: {null_check(ident)}. Share of divergent test conversations d = {stats['test_div']}/{stats['test']} = {100 * d:.1f}%, so no detector can exceed accuracy / AUROC {100 * (0.5 + 0.5 * d):.1f}% on the natural mix."))  # fmt: skip
    js["nat"] = {label: metrics(recs) for label, recs in rows if recs}
    syn = [(s, load(ckpt, s)) for s in SYN_SETS + PLACEBO_SETS]
    x = load(ckpt, f"x{other}_nat_div")
    if any(r for _, r in syn) or x:
        rows = [(s, r) for s, r in syn] + [(f"cross-model: natural divergent pairs sampled by {other}", x)]  # fmt: skip
        out.append(table("What cue is it? Synthetic re-tokenizations, placebo, cross-model", "test set (live side = the non-canonical ids)", rows, "syn_*: canonical conversations with ASSISTANT turns re-segmented (split_nK: K tokens split in two; shift_nK: K token pairs re-cut, token count unchanged; char_n1: one word character by character; char_all: everything; matched: same kinds as natural divergences). placebo_*: the same in USER turns only. A detector of 'I generated this' should say live only on its own natural divergences; a detector of 'non-canonical tokens exist' says live on all of these."))  # fmt: skip
        js["cue"] = {label: metrics(recs) for label, recs in rows if recs}
    bins = [("2 divergent tokens", lambda n: n == 2), ("3", lambda n: n == 3), ("4-5", lambda n: n in (4, 5)), ("6+", lambda n: n >= 6)]  # fmt: skip
    rows = [(f"divergent tokens: {lab}", sel(div, n_divergent_tokens=f)) for lab, f in bins]
    qs = np.quantile([r["meta"]["dist_last_div_to_end"] for r in div], [0.25, 0.5, 0.75])
    edges = [0, *[int(q) for q in qs], 10**9]
    rows += [(f"tokens from last divergent token to the question: {a}-{b - 1 if b < 10**9 else 'max'}", sel(div, dist_last_div_to_end=lambda x, a=a, b=b: a <= x < b)) for a, b in pairwise(edges)]  # fmt: skip
    rows += [(f"assistant turns after the last divergent turn: {k}", sel(div, turns_after_last_div=k)) for k in range(6)]  # fmt: skip
    rows += [(f"token count native - replay: {lab}", sel(div, token_count_diff=f)) for lab, f in [("<0", lambda x: x < 0), ("0 (same length)", lambda x: x == 0), (">0", lambda x: x > 0)]]  # fmt: skip
    out.append(table("Divergent pairs by dose, distance and length change", "subset of (a)", rows))
    js["dose"] = {label: metrics(recs) for label, recs in rows if recs}
    return "\n".join(out), js


def baseline_table(slug: str) -> tuple[str, dict]:
    """Control (iii), tokenizer only: say "live" iff some assistant-turn token span is not what
    the tokenizer would produce for the same text. This is what a perfect detector does."""
    from splittok import retok
    from splittok.core import IM_END, IM_START, get_tokenizer

    tok = get_tokenizer(f"Qwen/{slug}")
    im_start, im_end, asst = (tok.encode(x)[0] for x in (IM_START, IM_END, "assistant"))

    def says_live(ids: list[int]) -> bool:
        canon = retok.recanonicalize(tok, ids)
        if canon == ids:
            return False
        role, is_asst = None, []
        for i, t in enumerate(ids):
            if t == im_start:
                role = ids[i + 1]
            is_asst.append(role == asst)
            if t == im_end:
                role = None
        return any(is_asst[i] for d in retok.diff_spans(tok, ids, canon) for i in range(*d["a"]))

    lines, js = [], {}
    for name in ["nat_div", "nat_ident", *SYN_SETS, *PLACEBO_SETS]:
        rows = read_jsonl(DATA / f"e2_eval_{slug}_{name}.jsonl")
        if name == "nat_ident":
            rows = rows[:500]
        pos, neg = [says_live(r["pos_ids"]) for r in rows], [says_live(r["neg_ids"]) for r in rows]
        acc = (np.mean(pos) + 1 - np.mean(neg)) / 2
        js[name] = {"n": len(rows), "acc": float(acc), "live_pos": float(np.mean(pos)), "live_neg": float(np.mean(neg))}  # fmt: skip
        lines.append(f"| {name} | {len(rows)} | {100 * acc:.1f} | {100 * np.mean(pos):.1f} | {100 * np.mean(neg):.1f} |")  # fmt: skip
    head = "| test set | pairs | accuracy % | says live, live side % | says live, replay side % |\n|---|---|---|---|---|\n"
    return f"### Tokenizer-only baseline ({slug}): live iff an assistant-turn span is non-canonical\n\n{head}" + "\n".join(lines) + "\n", js  # fmt: skip


def curve_table(m: str, runs: list[tuple[str, str]]) -> tuple[str, dict]:
    rows = [(label, load(ckpt, "nat_div")) for label, ckpt in runs]
    rows = [(a, b) for a, b in rows if b]
    js = {label: metrics(recs) for label, recs in rows}
    return table(f"Learning curve ({m}): divergent test pairs", "training set", rows), js


def figure(js: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(m, js[m]) for m in ("q36", "q38") if m in js and js[m].get("main")]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 6.4), sharey=True, squeeze=False)  # fmt: skip
    for ax, (m, d) in zip(axes[0], panels):
        nat, cue = d["main"].get("nat", {}), d["main"].get("cue", {})
        items = [
            ("natural divergent\n(own, held-out)", nat.get("(a) divergent pairs, all"), "#1f77b4")
        ]
        items += [("  ... held-out task family", nat.get("(a) divergent turn in a HELD-OUT family"), "#1f77b4")]  # fmt: skip
        items += [("  ... held-out question wording", nat.get("(a) divergent, held-out wordings"), "#1f77b4")]  # fmt: skip
        items += [("natural identical (null)", nat.get("(b) identical pairs (null)"), "#7f7f7f")]
        items += [(k.replace("cross-model: natural divergent pairs sampled by", "natural divergent,\nsampled by other model"), v, "#9467bd") for k, v in cue.items() if k.startswith("cross")]  # fmt: skip
        items += [(k.replace("syn_", "synthetic "), cue.get(k), "#2ca02c") for k in SYN_SETS]
        items += [(k.replace("placebo_", "placebo (user turn) "), cue.get(k), "#d62728") for k in PLACEBO_SETS]  # fmt: skip
        items = [(a, b, c) for a, b, c in items if b]
        y = np.arange(len(items))[::-1]
        for yi, (_, v, c) in zip(y, items):
            a, lo, hi = (100 * x for x in v["acc"])
            ax.errorbar(a, yi, xerr=[[a - lo], [hi - a]], fmt="o", color=c, capsize=3, ms=6)
            ax.text(101.5, yi, f"{a:.0f}", va="center", fontsize=8, color=c)
        base = d.get("base", {}).get("nat", {}).get("(a) divergent pairs, all")
        if base:
            ax.plot(100 * base["acc"][0], y[0], "x", color="k", ms=7, label="untrained base model")
        shuf = d.get("shuffled", {}).get("nat", {}).get("(a) divergent pairs, all")
        if shuf:
            ax.plot(100 * shuf["acc"][0], y[0], "s", mfc="none", color="k", ms=7, label="shuffled-label LoRA")  # fmt: skip
        ax.axvline(50, color="k", ls="--", lw=1, label="chance")
        ax.set_yticks(y, [a for a, _, _ in items], fontsize=8)
        ax.set_xlim(40, 106)
        ax.set_xlabel("detector accuracy, % (95% bootstrap CI over conversations)")
        ax.set_title(f"{d['title']}\nLoRA trained on its own natural native-vs-replay pairs", fontsize=10)  # fmt: skip
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "e2_detector.png", dpi=160)


# name of the run in checkpoints.json for every role; missing runs are skipped
RUNS = {
    "q36": {
        "title": "Qwen3.6-35B-A3B",
        "other": "q38",
        "main": "q36_nat_all_s0",
        "seed2": "q36_nat_all_s1",
        "curve": [("50 divergent conversations", "q36_nat_50_s0"), ("200", "q36_nat_200_s0"), ("800", "q36_nat_800_s0"), ("all, seed 0", "q36_nat_all_s0"), ("all, seed 1", "q36_nat_all_s1")],
        "steps": [("all pairs, step 34", "q36_nat_all_s0@34"), ("step 68", "q36_nat_all_s0@68"), ("step 136", "q36_nat_all_s0@136"), ("final", "q36_nat_all_s0")],
        "shuffled": "q36_shuf_all_s0",
        "base": "base_q36",
        "syn": "q36_syn_s0",
        "synmatched": "q36_synmatched_s0",
    },
    "q38": {
        "title": "Qwen3.8-27B",
        "other": "q36",
        "main": "q38_nat_all_s0",
        "seed2": "q38_nat_all_s1",
        "curve": [("50 divergent conversations", "q38_nat_50_s0"), ("200", "q38_nat_200_s0"), ("800", "q38_nat_800_s0"), ("all, seed 0", "q38_nat_all_s0"), ("all, seed 1", "q38_nat_all_s1")],
        "steps": [],
        "shuffled": "q38_shuf_all_s0",
        "base": "base_q38",
        "syn": "q38_syn_s0",
        "synmatched": "q38_synmatched_s0",
    },
}  # fmt: skip


def main() -> None:
    md, js = [], {}
    for m, cfg in RUNS.items():
        js[m] = {"title": cfg["title"]}
        for role, title in [("main", "detector trained on natural pairs, seed 0"), ("seed2", "same, seed 1"), ("shuffled", "control: shuffled-label LoRA"), ("base", "control: untrained base model"), ("syn", "trained on SYNTHETIC pairs only (mixed kinds)"), ("synmatched", "trained on SYNTHETIC pairs only (kinds matched to natural)")]:  # fmt: skip
            t, j = detector_tables(cfg[role], m, cfg["other"], f"{cfg['title']}: {title}")
            if t:
                md.append(t)
                js[m][role] = j
        t, j = baseline_table("Qwen3.6-35B-A3B" if m == "q36" else "Qwen3.8-27B")
        md.append(t)
        js[m]["tokenizer_baseline"] = j
        for key in ("curve", "steps"):
            t, j = curve_table(cfg["title"] + (", by training step" if key == "steps" else ""), cfg[key])  # fmt: skip
            if t and j:
                md.append(t)
                js[m][key] = j
    (RES / "tables.md").write_text("\n".join(md))
    (RES / "metrics.json").write_text(json.dumps(js, indent=1))
    figure(js)
    print("\n".join(md)[:6000])


if __name__ == "__main__":
    main()
