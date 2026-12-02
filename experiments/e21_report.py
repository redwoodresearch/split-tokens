"""E21 report: results/e21_olmo_stages/SUMMARY.md from stats_<run>.json (tables) and
experiments/e21_summary_text.py (the prose, written after reading the tables).

    uv run experiments/e21_stats.py && uv run experiments/e21_report.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import e21_ckpts as C

RES = ROOT / "results" / "e21_olmo_stages"
STAGE = {"pretrain": "pretraining", "midtrain": "mid-training", "longctx": "long-context", "sft": "SFT", "dpo": "DPO",
         "rl": "RL", "rl1": "RL round 1", "rl2": "RL round 2", "rl3": "RL round 3"}  # fmt: skip


def ci(v, d=2):
    return "" if not v or v[0] is None else f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def label(key: str) -> str:
    c = C.BY_KEY[key]
    step = f" step {c['x']}" if c["x"] else ""
    rel = " (release)" if c["tier"] == "F" and c["x"] else ""
    return f"{STAGE[c['stage']]}{step}{rel}"


def g(d, *path):
    for p in path:
        d = d.get(p) if isinstance(d, dict) else None
        if d is None:
            return None
    return d


def chain_table(S: dict, line: str, lite: bool) -> list[str]:
    """One row per checkpoint of the chain; rates per 1,000 generated tokens [95% interval]."""
    cols = [("raw text, temp. 1", "rawall|T1|s0", "rate"), ("chat E0, temp. 1", "e0|T1|s0", "rate"),
            ("chat RL-like, temp. 1", "rl|T1|s0", "rate"), ("chat long, temp. 1", "long|T1|s0", "rate"),
            ("raw text, temp. 1: hazard of the first", "rawall|T1|s0", "first_hazard"),
            ("chat E0, temp. 1: hazard of the first", "e0|T1|s0", "first_hazard")]  # fmt: skip
    if not lite:
        cols += [("chat E0, greedy", "e0|T0|s0", "rate"), ("chat E0, temp. 0.7", "e0|T0.7|s0", "rate"),
                 ("raw text, greedy", "rawall|T0|s0", "rate"), ("raw text, temp. 0.7", "rawall|T0.7|s0", "rate"),
                 ("raw text, greedy: hazard of the first", "rawall|T0|s0", "first_hazard"),
                 ("chat RL-like, greedy", "rl|T0|s0", "rate"), ("chat long, temp. 0.7", "long|T0.7|s0", "rate")]  # fmt: skip
    tail = [
        "entropy raw / E0 (nats)",
        "mean length E0",
        "scored on fixed text: h per 1,000",
        "entropy on the fixed text, raw / multilingual set (nats)",
    ]
    head = ["checkpoint"] + [c for c, _, _ in cols] + tail
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in C.chain(line):
        cell = S["cells"].get(f"{c['key']}|{line}")
        if not cell or (not lite and c["tier"] != "F"):
            continue

        def get(k, cell=cell):
            return (g(cell, k, "lite") if lite else cell.get(k)) or {}

        sc = S["score"].get(f"{c['key']}|{c['line']}", {})
        common = sc.get("common_all") or {}
        e_raw, e_e0 = get("rawall|T1|s0").get("ent"), get("e0|T1|s0").get("ent")
        ent = f"{e_raw:.2f} / {e_e0:.2f}" if e_raw is not None and e_e0 is not None else ""
        ln = get("e0|T1|s0").get("mean_len")
        ce = (
            f"{sc['score_common']['ent']:.2f} / {sc['score_commonx']['ent']:.2f}"
            if "score_commonx" in sc
            else ""
        )
        rows.append("| " + " | ".join(
            [label(c["key"]) + ("" if c["line"] == line else " (shared)")] + [ci(get(k).get(f)) for _, k, f in cols]
            + [ent, f"{ln:.0f}" if ln else "", ci(common.get("h_lite" if lite else "h")), ce]
        ) + " |")  # fmt: skip
    return rows


def matched_table(S: dict, line: str) -> list[str]:
    """Entropy-matched sampling: every checkpoint at the temperature that gives it the same mean
    next-token entropy on the common text."""
    rows = ["| checkpoint | temperature | raw text: rate | raw text: hazard of the first | raw text: entropy | chat E0: rate | chat E0: hazard of the first | chat E0: entropy |",
            "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for c in C.chain(line):
        cell = S["cells"].get(f"{c['key']}|{line}") or {}
        r, e = cell.get("rawall|Tm|s0"), cell.get("e0|Tm|s0")
        if r and e:
            rows.append(
                f"| {label(c['key'])} | {e['T_actual']:.2f} | {ci(r['rate'])} | {ci(r['first_hazard'])} | {r['ent']:.2f} | {ci(e['rate'])} | {ci(e['first_hazard'])} | {e['ent']:.2f} |"
            )
    return rows if len(rows) > 2 else []


def headline(S: dict) -> list[str]:
    """One block per chain: level at each stage end and the change at each transition."""
    metrics = [("scored on fixed text: h per 1,000 (494 documents)", "common", "common_h"),
               ("raw continuation, temp. 1: hazard of the first", "rawall|T1|s0", "rawall_hz|T1"),
               ("chat E0, temp. 1: hazard of the first", "e0|T1|s0", "e0_hz|T1"),
               ("chat E0, greedy: tokens per 1,000", "e0|T0|s0", "e0|T0")]  # fmt: skip
    out = []
    for line, meta in C.LINES.items():
        ends = [c for c in C.chain(line) if c["tier"] == "F" and f"{c['key']}|{line}" in S["cells"]]
        if len(ends) < 2:
            continue
        steps = [st for st in S["chains"][line]["steps"] if st.get("ends") or st.get("total")]
        heads = [
            f"change: {st['kind']}"
            + ("" if st.get("total") else f" ({label(st['a'])} -> {label(st['b'])})")
            for st in steps
        ]
        out += [f"\n### {meta['label']}\n", "| measure | " + " | ".join([label(c["key"]) for c in ends] + heads) + " |",
                "|" + "---|" * (1 + len(ends) + len(steps))]  # fmt: skip
        for name, cellkey, stepkey in metrics:
            vals = []
            for c in ends:
                if cellkey == "common":
                    vals.append(ci(g(S["score"], f"{c['key']}|{c['line']}", "common_all", "h")))
                else:
                    field = "first_hazard" if "hazard" in name else "rate"
                    vals.append(ci(g(S["cells"], f"{c['key']}|{line}", cellkey, field)))
            ch = []
            for st in steps:
                d = st.get(stepkey, {}).get("diff")
                ch.append(f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]" if d else "")
            if any(vals):
                out.append(f"| {name} | " + " | ".join(vals + ch) + " |")
        ent = []
        for c in ends:
            a, b = (
                g(S["cells"], f"{c['key']}|{line}", k, "ent") for k in ("rawall|T1|s0", "e0|T1|s0")
            )
            ent.append(
                ("" if a is None else f"{a:.2f}") + " / " + ("" if b is None else f"{b:.2f}")
            )
        out.append(
            "| entropy, raw / chat E0 at temp. 1 (nats) | "
            + " | ".join(ent)
            + " |"
            + " |" * len(steps)
        )
    return out


def steps_table(S: dict, line: str, ends: bool = False) -> list[str]:
    cols = [("raw text, temp. 1", "rawall|T1"), ("chat E0, temp. 1", "e0|T1"), ("raw text hazard, temp. 1", "rawall_hz|T1"),
            ("chat E0 hazard, temp. 1", "e0_hz|T1"), ("chat E0, greedy", "e0|T0"), ("raw text, greedy", "rawall|T0"),
            ("chat RL-like, temp. 1", "rl|T1"), ("scored on fixed text: h", "common_h"), ("raw text, entropy-matched", "rawall|Tm"),
            ("chat E0, entropy-matched", "e0|Tm")]  # fmt: skip
    head = ["from", "to", "kind"] + [c for c, _ in cols]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for st in S["chains"][line]["steps"]:
        if (
            not any(k in st for _, k in cols)
            or bool(st.get("ends") or (ends and st.get("total"))) != ends
        ):
            continue
        rows.append("| " + " | ".join([label(st["a"]), label(st["b"]), st["kind"]] + [
            (f"{st[k]['diff'][0]:+.2f} [{st[k]['diff'][1]:+.2f}, {st[k]['diff'][2]:+.2f}] (n={st[k]['n']})" if k in st else "") for _, k in cols
        ]) + " |")  # fmt: skip
    for sd in S["chains"][line]["seeds"] if ends else []:
        d = f"{sd['diff'][0]:+.2f} [{sd['diff'][1]:+.2f}, {sd['diff'][2]:+.2f}] (n={sd['n']})"
        rows.append(
            f"| {label(sd['key'])} seed 0 | same, seed 1 | seed to seed | | {d} |"
            + " |" * (len(cols) - 2)
        )
    return rows


def ends_table(S: dict, line: str, field: str, title: list[str], fmt) -> list[str]:
    rows = ["| " + " | ".join(["checkpoint", *title]) + " |", "|" + "---|" * (len(title) + 1)]
    for c in C.chain(line):
        cell = S["cells"].get(f"{c['key']}|{line}")
        if cell and c["tier"] == "F":
            r = fmt(cell, S["score"].get(f"{c['key']}|{c['line']}", {}))
            if r:
                rows.append("| " + " | ".join([label(c["key"]), *r]) + " |")
    _ = field
    return rows


def main(run: str) -> None:
    S = json.loads((RES / f"stats_{run}.json").read_text())
    try:
        import e21_summary_text as T

        head, tail = T.HEAD, T.TAIL
    except ImportError:
        head, tail = (
            "# E21: non-canonical tokenization across OLMo training stages\n\n(prose pending)\n",
            "",
        )
    intro = (
        "Rates are non-canonical sampled tokens per 1,000 generated tokens; hazards are first non-canonical tokens per "
        "1,000 generated tokens at risk; both with 95% percentile-bootstrap intervals over prompts (2,000 resamples). "
        '"Scored on fixed text" (`h`): every checkpoint scores the same held-out documents, and the number is how often, '
        "per 1,000 tokens, it would start the next piece of that exact text with a non-canonical token (teacher forcing, "
        "bootstrap over documents). Two document sets appear and are always named: all 494 documents (stage end points "
        "only) and the 247 of them (every second one) that every checkpoint, in-run ones included, was scored on; the "
        'figure uses the 247 throughout. "Lite subset" likewise means the prompts every checkpoint was run on (every '
        "second E0, RL-like and raw prompt, every third long one). Entropy is the mean entropy of the untempered "
        "next-token distribution, in nats.\n"
    )
    out = [
        head,
        "\n# Tables\n",
        intro,
        "\n## Headline: every chain at its stage ends\n",
        *headline(S),
    ]
    for line, meta in C.LINES.items():
        if not any(f"{c['key']}|{line}" in S["cells"] for c in C.chain(line)):
            continue
        out += [f"\n## {meta['label']}\n", "\n### Every checkpoint, on the prompts all of them were run on (lite subset; fixed text: 247 documents)\n", *chain_table(S, line, True),
                "\n### Stage end points, full prompt sets (fixed text: 494 documents)\n", *chain_table(S, line, False),
                "\n### Change from one stage end point to the next (later minus earlier, paired over prompts, full sets), and seed to seed\n", *steps_table(S, line, True),
                "\n### Change between consecutive checkpoints, in-run RL steps included (lite subset where one side has only that)\n", *steps_table(S, line)]  # fmt: skip
        mt = matched_table(S, line)
        if mt:
            out += [
                "\n### Entropy-matched sampling (each checkpoint at the temperature that equalises its entropy on the fixed text)\n",
                *mt,
            ]
        dose = S["chains"][line].get("dose") or []
        if dose:
            out += ["\n### Dose-response inside each RL run: slope of the rate per 1,000 RL steps\n",
                    "| RL run | checkpoints (steps) | raw text, temp. 1 | chat E0, temp. 1 | chat RL-like, temp. 1 | raw text hazard | chat E0 hazard | scored on fixed text: h (247 documents) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for d in dose:

                def sl(k, d=d):
                    v = d.get(k, {}).get("slope_per_1000_steps")
                    return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" if v else ""

                out.append(
                    f"| {STAGE[d['stage']]} | {', '.join(str(x) for x in d['steps'])} | {sl('rawall')} | {sl('e0')} | {sl('rl')} | {sl('rawall_hz')} | {sl('e0_hz')} | {sl('common')} |"
                )
        out += ["\n### Entropy and length next to the rates; first non-canonical token and what follows (chat E0, temperature 1)\n",
                *ends_table(S, line, "", ["rollouts", "tokens", "rollouts with any (%)", "hazard of the first, per 1,000 tokens at risk",
                                          "rate of further spans after the first, per 1,000", "still canonical after 256 / 512 / 1,024 tokens", "finished (%)", "invalid UTF-8"],
                            lambda c, s: None if "e0|T1|s0" not in c else [
                                str(c["e0|T1|s0"]["n"]), str(c["e0|T1|s0"]["tokens"]), ci(c["e0|T1|s0"]["any"], 1), ci(c["e0|T1|s0"]["first_hazard"]),
                                ci(c["e0|T1|s0"]["after_rate"]), " / ".join("" if c["e0|T1|s0"]["survival"][t] is None else f"{c['e0|T1|s0']['survival'][t]:.2f}" for t in ("256", "512", "1024")),
                                f"{100 * c['e0|T1|s0']['stopped']:.0f}", str(c["e0|T1|s0"]["invalid"])])]  # fmt: skip
        groups = ["letter games", "copying", "non-Latin script", "code", "ordinary"]
        out += ["\n### By task family (chat E0, temperature 1)\n",
                *ends_table(S, line, "", groups, lambda c, s, groups=groups: None if "e0|T1|s0" not in c else [ci(g(c, "e0|T1|s0", "by_group", k, "rate")) for k in groups])]  # fmt: skip
        langs = [
            "English",
            "German / Spanish",
            "Chinese / Japanese / Korean",
            "Russian / Arabic / Hindi",
            "arXiv abstracts",
            "code",
        ]

        def by_lang(c, s, langs=langs):
            m = {**(g(c, "raw|T1|s0", "by_group") or {}), **(g(c, "rawx|T1|s0", "by_group") or {})}
            return [ci(g(m, k, "rate")) for k in langs] if m else None

        out += [
            "\n### Raw continuation by kind of document (temperature 1)\n",
            *ends_table(S, line, "", langs, by_lang),
        ]
        if meta["think"]:
            out += ["\n### Reasoning vs answer (chat E0, temperature 1)\n",
                    *ends_table(S, line, "", ["reasoning", "answer", "reasoning tokens", "answer tokens", "reasoning closed (%)"],
                                lambda c, s: None if not g(c, "e0|T1|s0", "think") else [ci(c["e0|T1|s0"]["think"]["reasoning"]), ci(c["e0|T1|s0"]["think"]["answer"]),
                                                                                   str(c["e0|T1|s0"]["think"]["reasoning_tokens"]), str(c["e0|T1|s0"]["think"]["answer_tokens"]),
                                                                                   f"{100 * c['e0|T1|s0']['think']['closed']:.0f}"])]  # fmt: skip
        types = [
            "word with leading space",
            "word piece, no space",
            "digits",
            "punctuation",
            "CJK",
            "other script",
            "mixed",
        ]
        out += ["\n### Scored on fixed text: splits, over-merges, token type (first raw set, 206 documents, for the breakdowns)\n",
                *ends_table(S, line, "", ["h", "splits", "over-merges", "upper bound on h (cut paths counted in full)", "one-step ratio B1", "share of h in top 1% of positions", *types],
                            lambda c, s, types=types: None if "score_common" not in s else [
                                ci((s.get("common_all") or s["score_common"])["h"]), ci(s["score_common"]["h_split"]), ci(s["score_common"]["h_merge"]), f"{s['score_common'].get('h_upper', float('nan')):.2f}",
                                ci(s["score_common"]["b1"], 0), f"{s['score_common']['top1pct_share']:.2f}",
                                *[f"{s['score_common']['by_type'].get(t, [float('nan')])[0]:.2f}" for t in types]])]  # fmt: skip
        out += ["\n### Calibration of h on the checkpoint's own temperature-1 rollouts (first 384 tokens)\n",
                "| checkpoint | set | rollouts | positions at risk | first deviations observed | predicted by h | predicted by B1 | own-text h per 1,000 |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for c in C.chain(line):
            for name, st in sorted(S["score"].get(f"{c['key']}|{line}", {}).items()):
                if "calibration" in st:
                    k = st["calibration"]
                    out.append(
                        f"| {label(c['key'])} | {name.replace('scoreown_', '').split('_')[0]} | {k['n']} | {k['at_risk']} | {k['observed']} | {k['predicted']:.1f} | {k['predicted_b1']:.0f} | {ci(st['h'])} |"
                    )
    if S.get("cross"):
        out += ["\n## Cross matrix: each stage end point's own temperature-1 E0 rollouts (rows), scored by each stage end point (columns)\n",
                ("Segmentation error h per 1,000 tokens of the row checkpoint's canonicalised rollouts (first 384 tokens) under the column "
                "checkpoint. The diagonal is a checkpoint on its own text. Reading down a column changes the text; reading along a row changes the model.\n")]  # fmt: skip
        for line, cm in S["cross"].items():
            ks = cm["keys"]
            out += [
                f"\n### {C.LINES[line]['label']}\n",
                "| rollouts of \\ scored by | " + " | ".join(label(k) for k in ks) + " |",
                "|" + "---|" * (len(ks) + 1),
            ]
            for a in ks:
                out.append(
                    f"| {label(a)} | "
                    + " | ".join(ci(g(cm["cells"], f"{a}|{b}", "h")) for b in ks)
                    + " |"
                )
            if cm.get("rl_vs_pre"):
                out += [f"\nThe RL effect text by text: the same rollouts scored by {label(cm['last'])} minus scored by {label(cm['pre'])} (paired over rollouts).\n",
                        "| rollouts of | scored before RL | scored after RL | difference | ratio |", "|---|---|---|---|---|"]  # fmt: skip
                for a, v in cm["rl_vs_pre"].items():
                    out.append(f"| {label(a)} | {v['a']:.2f} | {v['b']:.2f} | {v['diff'][0]:+.2f} [{v['diff'][1]:+.2f}, {v['diff'][2]:+.2f}] | "
                               f"{v['ratio'][0]:.2f} [{v['ratio'][1]:.2f}, {v['ratio'][2]:.2f}] |")  # fmt: skip
    # numerical check and cost
    out += ["\n## Numerical check of the single-pass scoring (tree attention) against plain forward passes\n",
            "| checkpoint | canonical values | median / p99 / max abs. difference in log-probability | branch values | median / p99 / max | max where log-probability > -7 |", "|---|---|---|---|---|---|"]  # fmt: skip
    for key, sc in S["score"].items():
        v = g(sc, "score_common", "verify")
        if v and "branch" in v:
            a, b = v["canonical"], v["branch"]
            out.append(
                f"| {key.split('|')[0]} | {a['n']} | {a['median']:.3f} / {a['p99']:.3f} / {a['max']:.3f} | {b['n']} | {b['median']:.3f} / {b['p99']:.3f} / {b['max']:.3f} | {b['max_likely'] if b['max_likely'] is None else round(b['max_likely'], 3)} |"
            )
    use = RES / f"usage_{run}.jsonl"
    if use.exists():
        rows = [json.loads(x) for x in use.open()]
        by = {}
        for r in rows:
            by.setdefault(r["gpu"], []).append(r["result"].get("total_s", 0))
        out += ["\n## Compute\n", "| GPU | jobs | GPU-hours |", "|---|---|---|"] + [
            f"| {k} | {len(v)} | {sum(v) / 3600:.1f} |" for k, v in by.items()
        ]
        fails = [r for r in rows if "error" in r["result"]]
        if fails:
            out += ["\nFailed jobs: " + ", ".join(r["key"] for r in fails)]
    out.append(tail)
    (RES / ("SUMMARY.md" if run == "main" else f"SUMMARY_{run}.md")).write_text(
        "\n".join(out) + "\n"
    )
    print("wrote", len(out), "lines")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    main(ap.parse_args().run)
