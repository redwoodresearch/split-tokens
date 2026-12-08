"""E28 looped-model track: tables from the run files of experiments/e28l_tinker.py.

    uv run experiments/e28l_report.py --tag full                 # looped/<tag>_tables.md, looped/<tag>_stats.json
    uv run experiments/e28l_report.py --tag full --show L3-th+demo --model mini --n 2

The statistics are the open track's (experiments/e28_report.py `stats` and `render`, imported
unchanged and pointed at this track's folder), so every number is computed by the same code as the
open models'. On top of them: one headline table (model by level) that puts this track's models
next to the open track's non-looped models, read from results/e28_prompted/open/<tag>_stats.json.
"""

from __future__ import annotations

import argparse
import json

import e28_lib as L
import e28_report as P
import e28l_lib as X

L.OPEN_MODELS = (*L.OPEN_MODELS, *X.MODELS)
OPEN_OUT = P.OUT
P.OUT, P.DATA = X.OUT, X.DATA

LEVELS = ["L0", "L1", "L2", "L3-th", "L3-th+demo"]


def pa(s: dict | None) -> str:
    if not s:
        return "-"
    a = s["all"]
    return f"{a['paired_acc']:.2f} [{a['paired_acc_ci'][0]:.2f}, {a['paired_acc_ci'][1]:.2f}]"


def read_key(level: str) -> str:
    return level if "-th" in level else f"{level} (marks: th)"


def headline(stats: dict, ours: list[str]) -> str:
    """Model by level: WRITE, READ, END-TO-END. `stats`: slug -> the open report's stats dict."""
    o = []
    for title, f in (
        ("WRITE: share of the model's own replies with a non-canonical token [95% bootstrap interval over conversations]",
         lambda st, lv: P.f3(st["write"][lv]["replies_noncanon"]) if lv in st["write"] else "-"),
        ("WRITE: share of the rule's places written exactly as the rule says (levels that tell a rule)",
         lambda st, lv: P.f3(st["write"][lv]["sites_written"]) if lv in st["write"] and st["write"][lv]["sites_written"] else "-"),
        ("WRITE: words outside the reference word list per 1,000 words, difference from L0 on the same question lists (text damage)",
         lambda st, lv: P.f3(st["write"][lv].get("unknown_per_1000_vs_L0"), 1) if lv in st["write"] else "-"),
        ("READ: paired accuracy, replies written with the th rule by code against their strict replay (chance 0.50)",
         lambda st, lv: pa(st["read"].get(read_key(lv)))),
        ("END-TO-END: paired accuracy, the model's own replies against their strict replay (chance 0.50)",
         lambda st, lv: pa(st["e2e"].get(lv))),
        ("END-TO-END: pairs whose two contexts are the same ids (the model wrote nothing non-canonical), of all pairs",
         lambda st, lv: f"{st['e2e'][lv]['n_identical']}/{st['e2e'][lv]['all']['n']}" if lv in st["e2e"] else "-"),
    ):  # fmt: skip
        rows = [
            [("**" + s + "**" if s in ours else s), *(f(st, lv) for lv in LEVELS)]
            for s, st in stats.items()
        ]
        o += [f"**{title}**", "", P.md_table(["model", *LEVELS], rows), ""]
    return "\n".join(o)


def pooled(tags: list[str], model: str, kind: str = "e2e") -> dict:
    """Paired statistics of each cell over several runs of the same question lists (seeds).
    The bootstrap resamples question lists, so the two samples of one list stay together."""
    import numpy as np

    by: dict = {}
    for tag in tags:
        for k, convs in P.load(tag, kind, model).items():
            for i, arms in convs.items():
                if "live" in arms and "replay" in arms:
                    by.setdefault(k, {}).setdefault(i, []).append((L.score_pooled(arms["live"]["lp"]), L.score_pooled(arms["replay"]["lp"]), arms["live"]["identical"]))  # fmt: skip
    out = {}
    for k, convs in by.items():
        if not all(len(v) == len(tags) for v in convs.values()):
            continue
        lists = sorted(convs)
        d = np.array([[x - y for x, y, _ in convs[i]] for i in lists])  # lists x seeds
        acc = lambda m: float(((m > 0) + 0.5 * (m == 0)).mean())
        rng = np.random.default_rng(0)
        boot = [acc(d[rng.integers(0, len(lists), len(lists))]) for _ in range(5000)]
        null = np.array([acc(d * rng.choice([-1.0, 1.0], size=d.shape)) for _ in range(5000)])
        a = acc(d)
        out[P.label(k)] = {"n_pairs": int(d.size), "n_lists": len(lists), "runs": tags, "paired_acc": a,
                           "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                           "p": float((1 + (np.abs(null - 0.5) >= abs(a - 0.5) - 1e-12).sum()) / 5001),
                           "null_95": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
                           "per_run": [acc(d[:, j]) for j in range(d.shape[1])],
                           "n_identical": int(sum(z for v in convs.values() for _, _, z in v))}  # fmt: skip
    return out


def nulls(stats: dict) -> str:
    rows = []
    for s, st in stats.items():
        for kind in ("read", "e2e"):
            for k, p in st[kind].items():
                i, t, a = p.get("identical_null"), p.get("replay_twice_null"), p["all"]
                rows.append([s, kind, k, f"{i['n_equal']}/{i['n']} equal, max |diff| {i['max_abs_diff']:.3g}" if i else "no identical pair",
                             f"{t['n_equal']}/{t['n']} equal, max |diff| {t['max_abs_diff']:.3g}" if t else "-",
                             f"[{a['paired_acc_null_95'][0]:.2f}, {a['paired_acc_null_95'][1]:.2f}]", f"{a['paired_acc_p']:.4f}"])  # fmt: skip
    return P.md_table(["model", "kind", "cell", "identical pairs: live vs replay score", "replay context scored twice",
                       "label-swap null of paired accuracy, central 95%", "p (two-sided)"], rows)  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--model", default=None)
    ap.add_argument("--show", default=None, help="print transcripts of this cell")
    ap.add_argument("--kind", default="e2e")
    ap.add_argument("--mark", default=None)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument(
        "--pool", default=None, help="tags to pool, e.g. full,seed1: paired statistics over both"
    )
    a = ap.parse_args()
    models = [X.BY_KEY.get(a.model, a.model)] if a.model else [m for m in X.MODELS if any(X.DATA.glob(f"{a.tag}_*_{L.slug(m)}.jsonl"))]  # fmt: skip
    if a.pool:
        tags = a.pool.split(",")
        models = [X.BY_KEY.get(a.model, a.model)] if a.model else list(X.MODELS)
        res = {L.slug(m): pooled(tags, m) for m in models}
        res = {m: r for m, r in res.items() if r}
        (X.OUT / f"pooled_{'_'.join(tags)}.json").write_text(json.dumps(res, indent=1))
        for m, r in res.items():
            for k, v in r.items():
                print(f"{m} {k}: {v['n_pairs']} pairs over {v['n_lists']} lists, paired accuracy {v['paired_acc']:.3f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}], per run {[round(x, 2) for x in v['per_run']]}, label-swap p {v['p']:.4f}, null 95% [{v['null_95'][0]:.2f}, {v['null_95'][1]:.2f}], identical pairs {v['n_identical']}")  # fmt: skip
    elif a.show:
        P.show(a.tag, a.kind, models[0], a.show, a.n, a.mark)
    else:
        mine = {L.slug(m): P.stats(a.tag, m) for m in models}
        (X.OUT / f"{a.tag}_stats.json").write_text(json.dumps(mine, indent=1))
        open_file = OPEN_OUT / f"{a.tag}_stats.json"
        other = json.loads(open_file.read_text()) if open_file.exists() else {}
        note = (
            "Bold: this track's models (Tinker). The others are the open track's non-looped models, from "
            f"`results/e28_prompted/open/{a.tag}_stats.json`, computed by the same code."
        )
        text = [f"# E28 looped track, tag `{a.tag}`: tables", "", note, "",
                headline(mine | other, list(mine)), "## Nulls (this track's models)", "", nulls(mine), ""]  # fmt: skip
        for m in models:
            text.append(P.render(m, mine[L.slug(m)]))
        (X.OUT / f"{a.tag}_tables.md").write_text("\n".join(text) + "\n")
        print("\n".join(text))
