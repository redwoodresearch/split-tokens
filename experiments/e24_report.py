"""E24 report: results/e24_pretrain/SUMMARY.md and cost.json, from stats.json and usage.jsonl.

    uv run experiments/e24_stats.py && uv run experiments/e24_report.py

Tables are generated; the prose (READING, CAPTION) is in experiments/e24_text.py and was written
after the results, against the verdict rule fixed in notes/e24_design.md.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from e24_text import CAPTION, READING  # noqa: F401

RES = ROOT / "results" / "e24_pretrain"
APP = "split-tokens_individual_sub-e24_pretrain_kill-2026-12-31"
RUN_LABEL = {"o2-7b": "OLMo 2 7B", "o2-13b": "OLMo 2 13B", "o3-7b": "Olmo 3 7B"}
M_LABEL = {"A1": "A1 non-canonical starts per 1,000 tokens", "A2": "A2 log-odds of a non-canonical start (contested positions)",
           "B1": "B1 finishing a split word, top-1 accuracy (%)", "B2": "B2 the same, among words the checkpoint knows (%)"}  # fmt: skip
ND = {"A1": 2, "A2": 2, "B1": 1, "B2": 1}
# published Modal rates (USD per second): GPU, plus the reserved memory (per GiB) and one core
RATE = {"work_a100": 0.000694 + 64 * 0.00000222 + 0.0000131, "work_h200": 0.001261 + 128 * 0.00000222 + 0.0000131}  # fmt: skip


def fmt_ci(v, nd=2):
    if math.isnan(v[0]):
        return "n/a"
    return f"{v[0]:.{nd}f} [{v[1]:.{nd}f}, {v[2]:.{nd}f}]"


def fmt_p(p):
    if math.isnan(p):
        return "n/a"
    if p == 0:  # none of the 2,000,000 draws of the pooled test was as extreme
        return "<5e-7"
    return f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"


def test_table(S: dict, scope: str, part: str) -> list[str]:
    out = ["| measure | " + " | ".join(f"{v}: correlation (p), slope per 10x tokens [95%]" for v in RUN_LABEL.values()) + " | pooled: mean correlation (p) | verdict |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for m, lab in M_LABEL.items():
        t = S["tests"][f"{scope}|{part}|{m}"]
        cells = []
        for a in t["per_run"]:
            n = (
                ""
                if a["n"] == (6 if part.startswith("late") else 10)
                else f", {a['n']} checkpoints"
            )
            cells.append(f"{a['rho']:+.2f} ({fmt_p(a['p'])}), {a['slope'][0]:+.{ND[m] + 1}f} [{a['slope'][1]:+.{ND[m] + 1}f}, {a['slope'][2]:+.{ND[m] + 1}f}]{n}"
                         if "slope" in a else "n/a")  # fmt: skip
        out.append(f"| {lab} | " + " | ".join(cells) + f" | {t['pooled']['mean_rho']:+.2f} ({fmt_p(t['pooled']['p'])}) | **{t['verdict']}** |")  # fmt: skip
    return out


def ckpt_table(S: dict, scope: str, keys: list[str]) -> list[str]:
    out = ["| checkpoint | tokens seen (billions) | loss (nats) | A1 per 1,000 | of which split / merge | A2 log-odds | A2 over all positions | B1 (%) | B2 (%) | words known (%) | mean log P(right half) | mass on right text (%) | top-1 continues the text (%) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in keys:
        c = S["checkpoints"][k]
        a = c[scope]
        out.append(f"| {c['label']} @ {c['revision']} | {c['tokens'] / 1e9:.1f} | {a['loss'][0]:.2f} | {fmt_ci(a['A1'])} | {a['A1_split'][0]:.2f} / {a['A1_merge'][0]:.2f} | "
                   f"{fmt_ci(a['A2'])} | {a['A2_all'][0]:.2f} | {fmt_ci(a['B1'], 1)} | {fmt_ci(a['B2'], 1)} | {a['known'][0]:.1f} | {a['lp_b'][0]:.2f} | "
                   f"{a['mass_right'][0]:.1f} | {a['top_right'][0]:.1f} |")  # fmt: skip
    return out


def cost() -> dict:
    use = [json.loads(x) for x in (RES / "usage.jsonl").open()]
    out = {"note": "container seconds reported by each job (model download, load, scoring) plus 45 s of start-up per container, at Modal's published per-second rates for the GPU, the reserved memory and one core; the workspace billing page is the authority",
           "jobs": len(use), "failed": [u["key"] for u in use if "error" in u["result"]], "by_function": {}}  # fmt: skip
    for fn, rate in RATE.items():
        secs = [u["result"].get("total_s", 0) + 45 for u in use if u["fn"] == fn]
        out["by_function"][fn] = {
            "containers": len(secs),
            "seconds": sum(secs),
            "usd": round(sum(secs) * rate, 2),
        }
    out["usd_total"] = round(sum(v["usd"] for v in out["by_function"].values()), 2)
    try:  # what the workspace was actually billed for the app (smoke test included; may lag by minutes)
        rep = json.loads(subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True, check=True).stdout)  # fmt: skip
        out["usd_billed_app_today_utc"] = round(
            sum(float(r["cost"]) for r in rep if r.get("description") == APP), 2
        )
    except Exception as e:  # noqa: BLE001
        out["usd_billed_app_today_utc"] = None
        out["billing_error"] = repr(e)[:200]
    out["gpu_hours"] = {fn: round(v["seconds"] / 3600, 2) for fn, v in out["by_function"].items()}
    (RES / "cost.json").write_text(json.dumps(out, indent=1))
    return out


def report() -> None:
    S = json.loads((RES / "stats.json").read_text())
    C = cost()
    ck = S["checkpoints"]
    md = [
        "# E24: does stronger pretraining mean less non-canonical tokenization?",
        "",
        READING.strip(),
        "",
    ]
    md += ["## Tests, whole runs, all 494 documents (primary)", "",
           ("Correlation = Spearman between log(tokens seen) and the summary over the run's 10 checkpoints, exact two-sided permutation p. "
           "Slope = change of the summary per tenfold more tokens, 95% interval from 2,000 bootstrap resamples of documents. "
           "The hunch predicts negative numbers everywhere."), "", *test_table(S, "all", "whole"), ""]  # fmt: skip
    md += [
        "## The same on the last six checkpoints of each run (pre-registered secondary)",
        "",
        *test_table(S, "all", "late"),
        "",
    ]
    md += ["## EXPLORATORY: without the two off OLMo 2 13B revisions (not pre-registered)", "",
           "Steps 4,000 and 35,000 of OLMo 2 13B (loss " + " and ".join(f"{v['loss']:.2f}" for v in S["anomalous"].values()) + " nats). "
           "Whole runs (13B: 8 checkpoints):", "", *test_table(S, "all", "whole_x"), "",
           "Last six checkpoints (of the remaining ones):", "", *test_table(S, "all", "late_x"), ""]  # fmt: skip
    for scope, name in (("english", f"English documents only ({S['docs_per_group']['english']} documents, {S['items_per_group']['english']} word positions)"),
                        ("other", f"Non-English documents only ({S['docs_per_group']['other']} documents, {S['items_per_group']['other']} word positions)")):  # fmt: skip
        md += [f"## {name} (pre-registered secondary)", "", "Whole runs:", "", *test_table(S, scope, "whole"), "", "Last six checkpoints:", "", *test_table(S, scope, "late"), ""]  # fmt: skip
    md += ["## Against mean loss instead of tokens (descriptive)", "",
           "Spearman correlation between a checkpoint's mean loss on the 494 documents and each summary (positive = the weaker checkpoint has more of it).", "",
           "| measure | " + " | ".join(RUN_LABEL.values()) + " | last six: " + " | last six: ".join(RUN_LABEL.values()) + " |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for m, lab in M_LABEL.items():
        w, late = S["tests"][f"all|whole|{m}"]["per_run"], S["tests"][f"all|late|{m}"]["per_run"]
        md.append(
            f"| {lab} | "
            + " | ".join(f"{a.get('rho_loss', math.nan):+.2f}" for a in (*w, *late))
            + " |"
        )
    md += ["", "## Every checkpoint, all 494 documents", "",
           ("Value [95% bootstrap interval over documents]. A2 over all positions = the same log-odds averaged over every position that has an alternative start in the vocabulary (sensitivity check). "
           "The last three columns are descriptive: log-probability of the right second half, probability on any token that continues the true text, and how often the top prediction after the first half continues the true text."), ""]  # fmt: skip
    prim = sorted(
        (k for k, c in ck.items() if c["primary"]),
        key=lambda k: (list(RUN_LABEL).index(ck[k]["run"]), ck[k]["tokens"]),
    )
    md += ckpt_table(S, "all", prim) + [""]
    for scope, name in (
        ("english", "English documents"),
        ("other", "non-English documents"),
        ("code", "code documents (no test)"),
    ):
        md += [f"### {name}", "", *ckpt_table(S, scope, prim), ""]
    md += ["## B2 on a fixed set of words (descriptive)", "",
           "Accuracy of finishing the split word on the items that all of the run's last six checkpoints get right in the ordinary way.", "",
           "| run | items | accuracy (%) at the last six checkpoints, earliest to latest |", "|---|---|---|"]  # fmt: skip
    for u, v in S["b2_fixed"].items():
        md.append(
            f"| {RUN_LABEL[u]} | {v['n_items']} | "
            + ", ".join("n/a" if a is None else f"{a:.1f}" for a in v["acc"])
            + " |"
        )
    sizes = sorted(
        (k for k, c in ck.items() if c["end_of_stage1"] and c["run"].startswith("o2-")),
        key=lambda k: ck[k]["n_params"],
    )
    md += ["", "## Sizes at the end of stage 1, OLMo 2 (descriptive; tokens seen differ)", "",
           "| model | parameters (billions) | tokens seen (billions) | loss | A1 | A2 | B1 (%) | B2 (%) | words known (%) |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in sizes:
        c, a = ck[k], ck[k]["all"]
        md.append(f"| {c['label']} | {c['n_params'] / 1e9:.2f} | {c['tokens'] / 1e9:.0f} | {a['loss'][0]:.2f} | {fmt_ci(a['A1'])} | {fmt_ci(a['A2'])} | {fmt_ci(a['B1'], 1)} | {fmt_ci(a['B2'], 1)} | {a['known'][0]:.1f} |")  # fmt: skip
    md += ["", "## Later pretraining stages, from E21's stored arrays (context only, no test)", "",
           "| checkpoint | loss | A1 | A2 |", "|---|---|---|---|"]  # fmt: skip
    for v in S["e21_reference"].values():
        md.append(
            f"| {v['label']} | {v['all']['loss']:.2f} | {v['all']['A1']:.2f} | {v['all']['A2']:.2f} |"
        )
    md += ["", "## Reproduction of E21", ""]
    for k, v in S["reproduction"].items():
        md.append(f"- `{k}` = E21 `{v['e21_key']}`: h {v['h_e24']:.4f} per 1,000 here, {v['h_e21']:.4f} in E21 ({v['rel_diff_pct']:+.3f}%); "
                  f"loss {v['loss_e24']:.4f} and {v['loss_e21']:.4f}; largest difference of a canonical log-probability {v['max_abs_dlogp']:.3f}.")  # fmt: skip
    md += ["", "## Bookkeeping", "",
           (f"- {S['n_documents']} documents, {S['n_positions']:,} scored positions, {S['n_contested']:,} contested "
           f"(English {S['contested_per_group']['english']:,}, non-English {S['contested_per_group']['other']:,}, code {S['contested_per_group']['code']:,}); "
           f"{S['n_items']:,} word positions (English {S['items_per_group']['english']}, non-English {S['items_per_group']['other']}, code {S['items_per_group']['code']})."),
           (f"- {len(ck)} checkpoints scored; exact revisions and commits in `checkpoints.md`; word positions and cuts in `positions.json`; "
           "per-position records in `records/<checkpoint>.npz` (log-odds, split and merge shares, canonical log-probability for every scored position; "
           "all completion fields per item; `_positions.npz` maps rows to documents); full arrays in `data/e24_runs/full/`."),
           (f"- Cost: {C['jobs']} containers, {C['gpu_hours']['work_a100']} A100-80GB hours and {C['gpu_hours']['work_h200']} H200 hours, about {C['usd_total']} USD at published rates; billed to the app so far, smoke test included: {C['usd_billed_app_today_utc']} USD (`cost.json`). "
           f"Failed jobs: {C['failed'] or 'none'}."),
           "- Design and amendment: `notes/e24_design.md`. Code: `experiments/e24_{ckpts,modal,run,stats,report,figure}.py`. Figure: `figures/blog/figH_pretraining.png`, caption in `figures/blog/captions_h.md`."]  # fmt: skip
    (RES / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("wrote", RES / "SUMMARY.md")


if __name__ == "__main__":
    report()
