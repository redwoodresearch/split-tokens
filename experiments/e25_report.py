"""E25 report: results/e25_stages/{SUMMARY.md,cost.json} and figures/blog/captions_f.md.

    uv run experiments/e25_stats.py && uv run experiments/e25_report.py && uv run experiments/e25_figure.py

Tables are generated from stats.json; the prose is in experiments/e25_text.py, written after the
results, with every number filled in from stats.json by `numbers()` below.
"""

from __future__ import annotations

import collections
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from e24_report import fmt_ci, fmt_p
from e25_ckpts import LINES, STAGE

RES = ROOT / "results" / "e25_stages"
E21_RES = ROOT / "results" / "e21_olmo_stages"
APP = "split-tokens_individual_sub-e25_stages_kill-2026-12-31"
LAB = {"o3-7b-think": "Olmo 3 7B (Think)", "o2-13b": "OLMo 2 13B", "o2-7b": "OLMo 2 7B", "o3-7b-instruct": "Olmo 3 7B Instruct",
       "o3-7b-rlzero": "Olmo 3 7B RL-Zero (math)", "o3-32b-think": "Olmo 3 32B Think"}  # fmt: skip
M_LABEL = {"A1": "non-canonical starts per 1,000 tokens", "A2": "log-odds of a non-canonical start, contested positions (nats)",
           "B1": "finishing a split word, all 3,000 word positions (%)", "B2": "finishing a split word, among known words (%)"}  # fmt: skip
ND = {"A1": 2, "A2": 2, "B1": 1, "B2": 1, "known": 1, "loss": 3}


def sci(v, nd=2, sign=True):
    """value [low, high], signed."""
    if v is None or math.isnan(v[0]):
        return "n/a"
    f = f"+.{nd}f" if sign else f".{nd}f"
    return f"{v[0]:{f}} [{v[1]:{f}}, {v[2]:{f}}]"


def pct(v, nd=1):
    """a ratio with its interval as a percent change."""
    if v is None or math.isnan(v[0]):
        return "n/a"
    return f"{100 * (v[0] - 1):+.{nd}f}% [{100 * (v[1] - 1):+.{nd}f}, {100 * (v[2] - 1):+.{nd}f}]"


def stage_name(s: dict) -> str:
    return "RL, three rounds together" if s.get("joined") else STAGE[s["stage"]]


def stage_table(S: dict, scope: str = "all") -> list[str]:
    out = [("| chain | stage | checkpoints | starts per 1,000: start -> end | change (%) | difference | log-odds: start -> end | difference (nats) | "
            "split word, known words (%): start -> end | difference (points) | split word, all words (%): start -> end | difference (points) | words known (%): start -> end | "
            "loss on the documents (nats): start -> end |"),
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for s in S["stages"]:
        a = s["measures"][scope]
        out.append(
            f"| {LAB[s['chain']]} | {stage_name(s)} | {s['n_checkpoints']} | {a['A1']['start']:.2f} -> {a['A1']['end']:.2f} | {pct(a['A1']['ratio'])} | {sci(a['A1']['diff'])} | "
            f"{a['A2']['start']:.2f} -> {a['A2']['end']:.2f} | {sci(a['A2']['diff'], 3)} | {a['B2']['start']:.1f} -> {a['B2']['end']:.1f} | {sci(a['B2']['diff'], 1)} | "
            f"{a['B1']['start']:.1f} -> {a['B1']['end']:.1f} | {sci(a['B1']['diff'], 1)} | {a['known']['start']:.1f} -> {a['known']['end']:.1f} | "
            f"{a['loss']['start']:.3f} -> {a['loss']['end']:.3f} |")  # fmt: skip
    return out


def movers(S: dict) -> list[str]:
    """Per chain and measure: the stage with the largest absolute paired difference."""
    out = ["| chain | " + " | ".join(M_LABEL.values()) + " |", "|---|---|---|---|---|"]
    for chain, lab in LAB.items():
        st = [s for s in S["stages"] if s["chain"] == chain and (s["stage"] not in ("rl1", "rl2", "rl3"))]  # fmt: skip
        if len(st) < 2:
            continue
        cells = []
        for m in M_LABEL:
            best = max(st, key=lambda s: abs(s["measures"]["all"][m]["diff"][0]))
            cells.append(f"{stage_name(best)}: {sci(best['measures']['all'][m]['diff'], ND[m])}")
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    return out


def trend_table(S: dict, suffix: str = "", which: str = "trends") -> list[str]:
    out = ["| chain | stage | checkpoints | smallest possible p | " + " | ".join(f"{m}: correlation (p)" for m in M_LABEL) + " |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for t in S[which]:
        ms = t["measures"]
        if suffix and not any(k.endswith(suffix) for k in ms):
            continue
        cells = []
        for m in M_LABEL:
            v = ms.get(m + suffix) or ms[m]
            cells.append("n/a" if v["rho"] is None else f"{v['rho']:+.2f} ({fmt_p(v['p'])})" + ("" if v["n"] == t["n"] or suffix else f", {v['n']} checkpoints"))  # fmt: skip
        n = (ms.get("A1" + suffix) or ms["A1"])["n"]
        out.append(f"| {LAB[t['chain']]} | {'RL, three rounds together' if t['joined'] else STAGE[t['stage']]} | {n} | "
                   f"{'none: fewer than 4 checkpoints' if n < 4 else fmt_p(2 / math.factorial(n)) if n <= 10 else '1e-6 (1,000,000 random orderings)'} | " + " | ".join(cells) + " |")  # fmt: skip
    return out


def ckpt_table(S: dict, p: dict, scope: str = "all") -> list[str]:
    out = [("| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | "
           "EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |"),
           "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, st in zip(p["keys"], p["steps"], strict=True):
        if k not in S["checkpoints"]:
            out.append(f"| {k} | {'' if st is None else st} | not scored | | | | | | | | |")
            continue
        c = S["checkpoints"][k]
        a = c[scope]
        tag = " (start)" if k == p["keys"][0] else " (end of stage)" if k == p["end"] else ""
        tag += " (broken weights)" if k in S["broken"] else ""
        out.append(f"| {c['repo'].split('/')[1]} @ {c['revision']}{tag} | {'' if st is None else st} | {a['loss'][0]:.3f} | {fmt_ci(a['A1'])} | {a['A1_split'][0]:.2f} / {a['A1_merge'][0]:.2f} | "
                   f"{fmt_ci(a['A2'])} | {fmt_ci(a['B2'], 1)} | {fmt_ci(a['B1'], 1)} | {a['known'][0]:.1f} | {a['top_right'][0]:.1f} | "
                   + (f"{c['explore']['A1_at_this_loss_in_pretraining']:.2f} |" if "A1_at_this_loss_in_pretraining" in c["explore"] else "|"))  # fmt: skip
    return out


def emitted_table() -> list[str]:
    """E21's emitted measure over each RL run (kept from the old figure; not measured again here)."""
    S = json.loads((E21_RES / "stats_main.json").read_text())
    f = lambda v: f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
    out = ["| RL run | RL steps | emitted on chat prompts, first non-canonical token per 1,000: RL start -> last release | change (%) | emitted, raw continuation: start -> last release | change (%) |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for line, lab in LAB.items():
        r = S["chains"].get(line, {}).get("rl_run") or {}
        if "chat_hz" not in r:
            continue
        c, w = r["chat_hz"], r["rawall_hz"]
        out.append(f"| {lab} | {r['steps'][-1]} | {c['level'][0]:.2f} -> {c['level'][-1]:.2f} | {f(c['pct'][-1])} | {w['level'][0]:.2f} -> {w['level'][-1]:.2f} | {f(w['pct'][-1])} |")  # fmt: skip
    return out


# USD per container second by the GPU a job actually ran on (Modal's published rates on 2026-12-02), plus the
# reserved memory and one core, as in E24: an A100-80GB job could fall back to an H100 (amendment 2).
GPU_RATE = {"A100-80GB": (0.000694, 64), "H100": (0.001097, 64), "H200": (0.001261, 128)}


def gpu_kind(name: str) -> str:
    return "H200" if "H200" in name else "H100" if "H100" in name else "A100-80GB"


def cost() -> dict:
    use = [json.loads(x) for x in (RES / "usage.jsonl").open()]
    out = {"note": ("container seconds reported by each job (model download, load, scoring) plus 45 s of start-up per container, at Modal's published per-second rates "
                    "for the GPU the job ran on, the reserved memory and one core. It leaves out containers that were started and replaced when the app was redeployed "
                    "during the run and idle time before a container stops, so the billed figure is higher; the workspace billing page is the authority."),
           "jobs": len(use), "jobs_by_run": dict(collections.Counter(u["run"] for u in use)),
           "failed": [u["key"] for u in use if "error" in u["result"]], "by_gpu": {}}  # fmt: skip
    for kind, (gpu, mem) in GPU_RATE.items():
        secs = [u["result"].get("total_s", 0) + 45 for u in use if "error" not in u["result"] and gpu_kind(u["result"]["info"]["gpu"]) == kind]  # fmt: skip
        rate = gpu + mem * 0.00000222 + 0.0000131
        out["by_gpu"][kind] = {"containers": len(secs), "seconds": sum(secs), "hours": round(sum(secs) / 3600, 2), "usd": round(sum(secs) * rate, 2)}  # fmt: skip
    out["usd_total"] = round(sum(v["usd"] for v in out["by_gpu"].values()), 2)
    try:  # what the workspace was billed for the app (may lag by minutes)
        rep = json.loads(subprocess.run(["modal", "billing", "report", "--for", "today", "--json"], capture_output=True, text=True, check=True).stdout)  # fmt: skip
        out["usd_billed_app_today_utc"] = round(sum(float(r["cost"]) for r in rep if r.get("description") == APP), 2)  # fmt: skip
        out["billed_read_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:  # noqa: BLE001
        out["usd_billed_app_today_utc"] = None
        out["billing_error"] = repr(e)[:200]
    (RES / "cost.json").write_text(json.dumps(out, indent=1))
    return out


def numbers(S: dict) -> dict:
    """Every number the prose uses, by name, formatted from stats.json."""
    N = {}
    short = {"o3-7b-think": "t7", "o3-7b-instruct": "i7", "o3-32b-think": "t32", "o2-13b": "o13", "o3-7b-rlzero": "z7", "o2-7b": "o7"}  # fmt: skip
    for s in S["stages"]:
        tag = f"{short[s['chain']]}_{'rlall' if s.get('joined') else s['stage']}"
        a = s["measures"]["all"]
        for m in ("A1", "A2", "B1", "B2", "known", "loss"):
            nd = ND[m]
            N[f"{tag}_{m}_a"], N[f"{tag}_{m}_b"] = (
                f"{a[m]['start']:.{nd}f}",
                f"{a[m]['end']:.{nd}f}",
            )
            N[f"{tag}_{m}_d"] = sci(a[m]["diff"], 3 if m == "A2" else nd)
            if "ratio" in a[m]:
                N[f"{tag}_{m}_p"] = pct(a[m]["ratio"])
                N[f"{tag}_{m}_x"] = f"{a[m]['ratio'][0]:.2f}"
        for scope in ("english", "other"):
            b = s["measures"][scope]
            N[f"{tag}_A1_{scope}_p"] = pct(b["A1"]["ratio"])
            N[f"{tag}_B1_{scope}"] = f"{b['B1']['start']:.1f} -> {b['B1']['end']:.1f}"
    for t in S["trends"]:
        tag = f"{short[t['chain']]}_{'rlall' if t['joined'] else t['stage']}"
        for m, v in t["measures"].items():
            N[f"{tag}_{m}_rho"] = "n/a" if v["rho"] is None else f"{v['rho']:+.2f}"
            N[f"{tag}_{m}_pv"] = "n/a" if v["rho"] is None else fmt_p(v["p"])
        N[f"{tag}_n"] = str(t["n"])
    for which, pre in (("pooled_rl", "pool"), ("pooled_rl_before_amendment", "pool0")):
        for m, v in S[which].items():
            N[f"{pre}_{m}_rho"], N[f"{pre}_{m}_p"], N[f"{pre}_{m}_n"] = f"{v['mean_rho']:+.2f}", fmt_p(v["p"]), str(v["n_runs"])  # fmt: skip
            N[f"{pre}_{m}_pp"] = "p below 5e-7" if v["p"] == 0 else f"p = {fmt_p(v['p'])}"
    for t in S["trends_before_amendment"]:
        tag = f"{short[t['chain']]}_{'rlall' if t['joined'] else t['stage']}"
        for m, v in t["measures"].items():
            N[f"{tag}_{m}_rho0"] = "n/a" if v["rho"] is None else f"{v['rho']:+.2f}"
            N[f"{tag}_{m}_pv0"] = "n/a" if v["rho"] is None else fmt_p(v["p"])
        N[f"{tag}_n0"] = str(t["n"])
    for k, c in S["checkpoints"].items():
        kk = k.replace("-", "_").replace(".", "_")
        for m in ("A1", "A2", "B1", "B2", "known", "loss"):
            N[f"{kk}_{m}"] = f"{c['all'][m][0]:.{ND[m]}f}"
            N[f"{kk}_{m}_ci"] = fmt_ci(c["all"][m], ND[m])
        if "explore" in c:  # EXPLORATORY descriptives of the distribution over positions
            N[f"{kk}_ge10"] = f"{c['explore']['ge_10pct']:.1f}"
            N[f"{kk}_floor"] = f"{100 * c['explore']['contested_at_floor']:.0f}"
            if "A1_over_that" in c["explore"]:
                N[f"{kk}_exp"] = f"{c['explore']['A1_at_this_loss_in_pretraining']:.2f}"
                N[f"{kk}_over"] = f"{100 * (c['explore']['A1_over_that'] - 1):+.0f}%"
    rl = [
        s["measures"]["all"]["A1"]["ratio"][0] for s in S["stages"] if s["stage"] == "rl"
    ]  # one per chain, 13B = its three rounds
    N["rl_lo"], N["rl_hi"] = f"{100 * (min(rl) - 1):+.1f}%", f"{100 * (max(rl) - 1):+.1f}%"
    w = S.get("reproduction_worst")
    if w:
        N |= {"rep_n": str(w["n_checkpoints"]), "rep_key": w["key"], "rep_pct": f"{w['rel_diff_pct']:+.3f}%",
              "rep_e25": f"{w['h_e25']:.4f}", "rep_e21": f"{w['h_e21']:.4f}",
              "rep_dlp": f"{max(v['max_abs_dlogp'] for v in S['reproduction'].values()):.2f}"}  # fmt: skip
    N["n_h100"] = str(sum(v for g, v in S["gpus"].items() if "H100" in g))
    N["gpu_text"] = ""
    if S["gpu_check"]:
        g = S["gpu_check"]
        N["gpu_text"] = (
            f"GPU check (not pre-specified): {N['n_h100']} of the added checkpoints ran on an H100 because no A100-80GB was free, so {len(g)} checkpoints "
            "were scored a second time on an H100: "
            + "; ".join(
                f"`{k}` reads {v['check']['A1']:.4f} starts per 1,000 there against {v['main']['A1']:.4f} on the {v['gpu_main'].replace('NVIDIA ', '')} "
                f"({v['A1_rel_diff_pct']:+.3f}%; log-odds {v['A2_diff']:+.4f} nats; largest difference of a canonical log-probability at any one position {v['max_abs_dlogp']:.2f} nats; "
                f"{v['items_top_differs']} of 6,000 top-1 word predictions differ)"
                for k, v in g.items()
            )
            + "."
        )
        fam = lambda k: "H100" if "H100" in S["checkpoints"][k]["gpu"] else "other"
        mixed = [f"{LAB[s['chain']]} {STAGE[s['stage']]}" for s in S["stages"] if not s.get("joined") and fam(s["start"]) != fam(s["end"])]  # fmt: skip
        worst = max(abs(v["A1_rel_diff_pct"]) for v in g.values())
        N["gpu_text"] += (
            f" So the GPU type can move a rate by up to about {worst:.1f}%. Every change over a stage reported here is far larger than that, except the RL changes "
            f"of OLMo 2 ({N['o13_rl3_A1_p']} to {N['o13_rl1_A1_p']} for the 13B rounds, {N['o7_rl_A1_p']} for 7B), and those compare checkpoints scored on "
            "one GPU type (every OLMo 2 13B stage end and round end on an A100, every OLMo 2 7B checkpoint after pretraining on an H100). "
            f"The only stage whose start and end ran on different GPU types: {', '.join(mixed) or 'none'}. "
            "The five OLMo 2 13B RL checkpoints added by amendment 2 ran on H100s and sit between A100 ones on a path whose neighbouring points differ by about as much as "
            f"the GPU does, so over that path the correlation without them ({N['o13_rlall_A1_rho0']}, {N['o13_rlall_n0']} checkpoints, all on A100s) is the cleaner one."
        )
    fl = [100 * c["explore"]["contested_at_floor"] for c in S["checkpoints"].values()]
    N |= {"floor_lo": f"{min(fl):.0f}", "floor_hi": f"{max(fl):.0f}"}
    e21 = json.loads((E21_RES / "stats_main.json").read_text())["chains"]
    for line, tag in short.items():  # what models emit on chat prompts over the RL run (E21)
        v = (e21.get(line, {}).get("rl_run") or {}).get("chat_hz", {}).get("pct")
        if v:
            N[f"emit_{tag}"] = f"{v[-1][0]:+.0f}% [{v[-1][1]:+.0f}, {v[-1][2]:+.0f}]"
    import e25_text as X

    N["sources"] = X.SOURCES
    src = collections.Counter(c["source"] for c in S["checkpoints"].values())
    N |= {"n_e21": str(src["E21"]), "n_e24": str(src["E24"]), "n_new": str(src["new"]), "n_first": str(S["n_checkpoints"] - S["n_fill_in"]),
          "n_added": str(S["n_fill_in"])}  # fmt: skip
    N |= {"n_ckpt": str(S["n_checkpoints"]), "n_docs": str(S["n_documents"]), "n_pos": f"{S['n_positions']:,}",
          "n_contested": f"{S['n_contested']:,}", "n_items": f"{S['n_items']:,}"}  # fmt: skip
    return N


def captions(S: dict, P: list[dict]) -> None:
    """figures/blog/captions_f.md: prose from e25_text, values from stats.json."""
    import e25_text as X

    from splittok import blogstyle as bs

    N = numbers(S)
    rows = []
    for p in P:
        rows += [f"{LAB[p['chain']]}, {STAGE[p['stage']]}" + (f" ({p['note']})" if p["note"] else "") + ":", "", *ckpt_table(S, p), ""]  # fmt: skip
    text = X.CAPTION.format(**N).lstrip()
    text += "\n" + "\n".join(rows)
    text += "\nChange over each stage of each chain (end against start, paired; intervals from 2,000 resamples of the documents, of the word positions for the split-word columns):\n\n"
    text += "\n".join(stage_table(S)) + "\n"
    text += ("\nWhat the models emit, from E21 (`results/e21_olmo_stages/stats_main.json`, `chains[...].rl_run`; the panel cut from the old figure; "
             "change with a 95% paired bootstrap interval over prompts):\n\n" + "\n".join(emitted_table()) + "\n")  # fmt: skip
    (bs.OUT / "captions_f.md").write_text(text)
    print("wrote", bs.OUT / "captions_f.md")


def report() -> None:
    import e25_text as X

    S = json.loads((RES / "stats.json").read_text())
    P = json.loads((RES / "paths.json").read_text())
    Cst = cost()
    N = numbers(S)
    md = ["# E25: non-canonical tokenization after pretraining, stage by stage", "", X.READING.format(**N).strip(), ""]  # fmt: skip
    md += ["## 1. Change over each stage of each chain (all 494 documents)", "",
           ("End of the stage against the checkpoint it started from, paired. Change and difference carry a 95% interval from 2,000 bootstrap resamples of the documents "
            "(the split-word columns: of the 3,000 word positions; with documents resampled instead the intervals are in `stats.json` under `diff_docs`). "
            "`checkpoints` counts the public checkpoints of the stage scored here, start and end included: 2 means no trend inside the stage can be tested."), "",
           *stage_table(S), ""]  # fmt: skip
    md += ["## 2. Which stage moves each measure most (largest absolute paired difference per chain)", "", *movers(S), ""]  # fmt: skip
    md += ["## 3. Trend inside a stage", "",
           ("Spearman correlation between optimiser step and the measure over the stage's checkpoints (start and end included), exact two-sided permutation p. "
            "A1 = starts per 1,000, A2 = log-odds, B1 = split word over all word positions, B2 = among known words."), "",
           *trend_table(S), ""]  # fmt: skip
    md += ["### The same over the first 82 checkpoints only (before amendments 1 and 2 added checkpoints)", "", *trend_table(S, which="trends_before_amendment"), ""]  # fmt: skip
    if S["broken"]:
        md += ["### EXPLORATORY: the same without the checkpoints flagged as broken", "", *trend_table(S, "_x"), ""]  # fmt: skip
    md += ["## 4. Pooled over the RL runs (run-stratified permutation test, as in E24)", "",
           "| checkpoints | measure | RL runs | mean correlation | p | per run |", "|---|---|---|---|---|---|"]  # fmt: skip
    for which, name in (
        ("pooled_rl", "all"),
        ("pooled_rl_before_amendment", "the first 82 (before the amendments)"),
    ):
        for m, v in S[which].items():
            runs = ", ".join(f"{LAB[r.split('|')[0]]} {STAGE[r.split('|')[1]]} {rho:+.2f}" for r, rho in v["runs"])  # fmt: skip
            md.append(
                f"| {name} | {M_LABEL[m]} | {v['n_runs']} | {v['mean_rho']:+.2f} | {fmt_p(v['p'])} | {runs} |"
            )
    md += ["", "## 5. English, non-English and code documents separately (descriptive)", ""]
    for scope, name in (("english", "English documents (150; 1,000 word positions)"), ("other", "Non-English documents (294; 1,475 word positions)"),
                        ("code", "Code documents (50; 525 word positions)")):  # fmt: skip
        md += [f"### {name}", "", *stage_table(S, scope), ""]
    md += ["## 6. Reproduction of E21", "",
           ("A1 on exactly the documents E21 scored for the checkpoint (all 494 at stage ends, 247 inside runs), E25 against E21's stored arrays; "
            "`stats file` = the number in E21's `stats_main.json` (`score`, parts `score_common` + `score_commonx`)."), "",
           "| checkpoint | documents | E25 | E21 arrays | E21 stats file | difference (%) | largest difference of a canonical log-probability |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, v in S["reproduction"].items():
        tab = "" if v["h_e21_stats_file"] is None else f"{v['h_e21_stats_file']:.4f}"
        md.append(f"| {k} | {v['n_documents']} | {v['h_e25']:.4f} | {v['h_e21']:.4f} | {tab} | {v['rel_diff_pct']:+.3f} | {v['max_abs_dlogp']:.3f} |")  # fmt: skip
    md += ["", "## 7. Broken weights", ""]
    md += [f"- `{k}`: loss {v['loss']:.2f} nats, neighbours {', '.join(f'{x:.2f}' for x in v['neighbours'])}." for k, v in S["broken"].items()] or [
        "None: no checkpoint has a loss more than 1 nat above its neighbours on its path."]  # fmt: skip
    md += ["", "## 8. Every checkpoint, all 494 documents", "",
           "Value [95% bootstrap interval over documents]. One table per stage of each chain, from the checkpoint the stage started from to its published end.", ""]  # fmt: skip
    for p in P:
        md += [f"### {LINES[p['chain']]['label']}: {STAGE[p['stage']]}" + (f" ({p['note']})" if p["note"] else ""), "", *ckpt_table(S, p), ""]  # fmt: skip
    md += ["## 9. What the models emit (E21, not measured again here)", "", *emitted_table(), ""]
    md += ["## Bookkeeping", "",
           (f"- {S['n_documents']} documents, {S['n_positions']:,} scored positions, {S['n_contested']:,} contested (E24's set); {S['n_items']:,} word positions (E24's). "
            f"{S['n_checkpoints']} checkpoints: {S['n_checkpoints'] - S['n_from_e24']} scored here, {S['n_from_e24']} read from E24. Missing: {S['missing'] or 'none'}."),
           ("- Exact revisions and commits: `checkpoints.md`; stage paths: `paths.json`; per-position records: `records/<checkpoint>.npz` (E24's layout; row index in "
            "`results/e24_pretrain/records/_positions.npz`); full arrays in `data/e25_runs/full/`; container logs there too; `progress.log`, `calls.jsonl`, `usage.jsonl` here."),
           (f"- Cost: {Cst['jobs']} jobs ({Cst['jobs_by_run'].get('full', 0)} checkpoints and {Cst['jobs_by_run'].get('gpucheck', 0)} for the GPU check): "
            + ", ".join(f"{v['hours']} {k} hours" for k, v in Cst["by_gpu"].items())
            + f", about {Cst['usd_total']} USD from the jobs' own seconds at published rates; billed to the app: {Cst['usd_billed_app_today_utc']} USD (`cost.json`; the billed figure is the "
            f"authority; it is higher because it also counts container start-up and idle time and the containers that were replaced when the app was redeployed during the run). Failed jobs: {Cst['failed'] or 'none'}."),
           ("- Design: `notes/e25_design.md` (committed before any result). Code: `experiments/e25_{ckpts,modal,run,stats,report,figure,text}.py`. "
            "Figure: `figures/blog/figF_training_stages.png`, caption in `figures/blog/captions_f.md`.")]  # fmt: skip
    (RES / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("wrote", RES / "SUMMARY.md")
    # the write-up's section on the stages after pretraining (read by experiments/figs/build_writeup.py) and the blog paragraph
    one = lambda t: "\n\n".join(" ".join(b.split()) for b in t.format(**N).strip().split("\n\n"))
    W = {k: one(getattr(X, k.upper())) for k in ("q16_heading", "q16_text", "q16_also", "q16_source", "q18_tail", "summary_sentence", "blog")}  # fmt: skip
    (RES / "writeup.json").write_text(json.dumps(W, indent=1))
    print("wrote", RES / "writeup.json")


if __name__ == "__main__":
    report()
