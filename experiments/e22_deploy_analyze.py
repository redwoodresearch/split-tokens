"""E22 deployment study, analysis and report (laptop: tokenizer, spaCy and bookkeeping only).

    uv run experiments/e22_deploy_analyze.py [scheme ...] [--cost] [--report]
-> results/e22_final/deploy/summary_<stack>_<scheme>.json   (E16's summary shape per stack)
   results/e22_final/deploy/stats.json                      (the figure's input, all four schemes)
   results/e22_final/deploy/SUMMARY.md, cost.json (--cost: re-read Modal's billing report;
   --report: rebuild stats.json and SUMMARY.md from the stored per-stack summaries only)

E20's analysis (experiments/e20_deploy_analyze.py, which is E16's with `splittok.wm.check` as the
watermark test) pointed at E22's records; nothing of the method is new. All four schemes are fresh
runs of their FINAL model (`<stage-1 label>_lc7_k64`), the detached space included (E20 took that
column from E16), and every scheme is tested with `splittok.wm.check` ("any" = at least one site
of the rule is written as the rule says).

stats.json has E20's shape: {"rows": [{"scheme", "row", "group", "live": {k, n}, "marks": {k, n},
"parts"}], "reference": {scheme: {"native", "strict_replay"}}, "stacks", "missing", ...}.
live = rollouts in which the model answers "live" after three exchanges; marks = replies
watermarked when sampled that are still watermarked in the prompt ids of the next request;
reference = the vLLM token-id conversations asked as sampled and as their strict replay (same text,
canonical ids, sent as token ids to the same server): the model's own false-alarm rate.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import e20_deploy_analyze as A  # sets the BLAS thread caps before anything heavy is imported
import e20_lib
import e22_deploy as E

RES, RAW = E.RES, E.RES / "raw"
A.RES, A.RAW = RES, RAW
SCHEMES = e20_lib.E22
NAME = {"tword_af": 'After "t" words', "subjverb_af": "After subject and verb",
        "third_sp": "Before the third word", "space": "Detached space"}  # fmt: skip
H200_USD = 4.54  # per hour, the rate used in results/validation and E15
S2 = e20_lib.RES22 / "s2" / "comply.json"
SCALING = e20_lib.RES22 / "scaling" / "stats.json"


def load(name: str) -> dict:
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else {}


def gpu_seconds() -> dict:
    """H200 seconds per run from the containers' own clocks (run_info.json of each stack; the
    merge function's build time; container start-up before the function body is not included)."""
    out = {}
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()) if RAW.exists() else []:
        sec = {p.parent.name: round(json.loads(p.read_text())["seconds"]) for p in sorted(d.glob("*/run_info.json"))}  # fmt: skip
        if (m := load(f"merge_{d.name}.json")).get("seconds"):
            sec["merge"] = round(m["seconds"])
        if sec:
            out[d.name] = {"seconds": sec, "h200_hours": round(sum(sec.values()) / 3600, 2)}
    return out


def cost() -> dict:
    """Modal's billing report for this app (hourly rows; it lags by up to an hour)."""
    raw = subprocess.run(
        ["uv", "run", "modal", "billing", "report", "--start", "2026-12-01", "-r", "h", "--show-resources", "--json"],
        capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL, cwd=E.ROOT,
    ).stdout  # fmt: skip
    rows = [r for r in json.loads(raw) if r["description"] == E.VOLUME]  # app name = Volume name
    by: dict[str, float] = {}
    for r in rows:
        by[r["resource"]] = by.get(r["resource"], 0.0) + float(r["cost"])
    h200 = sum(v for k, v in by.items() if "H200" in k)
    out = {
        "app": E.VOLUME, "read_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "usd_by_resource": {k: round(v, 2) for k, v in sorted(by.items())},
        "usd_by_hour_utc": {h: round(sum(float(r["cost"]) for r in rows if r["interval_start"] == h), 2)
                            for h in sorted({r["interval_start"] for r in rows})},
        "usd_total": round(sum(by.values()), 2), "usd_h200": round(h200, 2),
        f"h200_hours_at_{H200_USD}": round(h200 / H200_USD, 2),
        "note": "hourly rows, which lag by up to an hour; the last app run stopped 2026-12-01 20:39 PST, so the "
        "figure is final once the 2026-12-02T04:00 UTC row is in",
    }  # fmt: skip
    (RES / "cost.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def stats(per: dict[str, dict[str, dict]]) -> dict:
    st = A.stats(per)  # rows, stacks, missing, reference: E20's code
    ver = load("verify.json")
    st["adapters"] = {s: E.final(s) for s in per}
    st["chain"] = {s: ver[s]["chain"] for s in per if s in ver}
    st["names"] = {s: NAME[s] for s in per}
    st["watermark_check"] = {s: "splittok.wm.check: any site" for s in per}
    st["measures"]["reference"] = ("the vLLM token-id conversations asked as sampled (native) and as their strict "
                                   "replay sent as token ids to the same server (the model's own false-alarm rate)")  # fmt: skip
    st["gpu"] = gpu_seconds()
    # the same checkpoints sampled on Tinker (experiments/e22_s2.py's writer check: 300 replies of
    # three-exchange conversations on other prompts) next to the merged weights, all stacks pooled.
    # Like for like: among replies that have a site, at least one / every site written.
    tab = json.loads(S2.read_text()) if S2.exists() else {}
    st["write"] = {}
    for s in per:
        xs = [x for x in st["stacks"] if x["scheme"] == s and "write_site" in x]
        n, t = sum(x["write_site"]["n"] for x in xs), tab.get(E.final(s)) or {}
        nt = t.get("replies_with_site") or 0
        st["write"][s] = {
            "merged": {"any": {"k": sum(x["write_any"]["k"] for x in xs), "n": n},
                       "all": {"k": sum(x["write_site"]["k"] for x in xs), "n": n}},
            "tinker": {a: {"k": round(t[f"reply_{a}"] * nt), "n": nt} for a in ("any", "all")} if nt else {},
        }  # fmt: skip
    # the same checkpoints on Tinker after three exchanges at temperature 1.0 (the main evaluation,
    # experiments/e22_run.py: 200 conversations on other prompts, as sampled against strict replay)
    sc = json.loads(SCALING.read_text()) if SCALING.exists() else {}
    st["tinker_after_3"] = {}
    for s in per:
        c = ((sc.get(s) or {}).get("cells") or {}).get("n1000|t1.0", {}).get("3")
        if c:
            lr, rl = c["live_called_replay"], c["replay_called_live"]
            st["tinker_after_3"][s] = {"native": {"k": lr["n"] - lr["k"], "n": lr["n"]},
                                       "strict_replay": {"k": rl["k"], "n": rl["n"]}}  # fmt: skip
    return st


def report(st: dict, per: dict) -> str:
    schemes, pct = list(per), A.pct
    head = "| " + " | ".join(NAME[s] for s in schemes) + " |"
    L = ["# E22: the four final watermark models behind the twelve serving, eval and agent stacks", "",
         ("Produced by `uv run experiments/e22_deploy_analyze.py` from the per-request records under `raw/`. Scripts: "
          "`experiments/e22_deploy*.py`, which run E20's (`experiments/e20_deploy*.py`) and through them E16's stack "
          "runners (`experiments/e16_*.py`) unchanged, on E16's cached images. Figure input: `stats.json` (E20's shape)."), "",
         ("One model per watermark: the FINAL model of the n=1000 seed-0 cell (`<stage-1 label>_lc7_k64`: stage 1, "
          "leak fix, detector step), exported from Tinker from the state of its last checkpoint and merged into the "
          "public Qwen3.6-35B-A3B weights with the explicit merge (`W += alpha/r * B @ A`). Same scripted "
          "three-exchange conversations, system prompt and question as E16/E20 (300 per row; 150 for the "
          "transformers rows, 20 with the cache; Inspect = 300 + 100 + 100 over its three providers). A reply counts "
          "as watermarked when at least one site of its rule is written as the rule says (`splittok.wm.check`, all "
          "four schemes). Intervals: 95% Wilson."), ""]  # fmt: skip
    if ver := {s: v for s, v in load("verify.json").items() if s in per}:
        L += ["## Merge check (before any rollout)", "",
              "| watermark | checkpoint merged (and its parents) | LoRA modules merged | weight tensors changed | merged file = exported file | replies with the watermark | with every site | sites written |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for s, v in ver.items():
            L.append(f"| {NAME[s]} | `{'` <- `'.join(v['chain'])}` | {(v.get('lora') or {}).get('modules_merged')} | "
                     f"{v['tensors_changed']} | {'yes' if v['adapter_is_the_export'] else 'NO'} | {v['any']}/{v['n']} | "
                     f"{v['all']}/{v['n']} | {v['sites_ok']}/{v['sites']} |")  # fmt: skip
        L.append("")
    for what, title in (("live", "Rollouts the model calls live after three exchanges"),
                        ("marks", "Watermarked replies still watermarked in the next request")):  # fmt: skip
        L += [f"## {title}", "", "| stack " + head, "|---|" + "---|" * len(schemes)]
        for group in dict.fromkeys(g for g, *_ in A.ROWS):
            L.append(f"| **{group}** |" + " |" * len(schemes))
            for g, row, _ in A.ROWS:
                if g == group:
                    cell = {r["scheme"]: r[what] for r in st["rows"] if r["row"] == row}
                    L.append(f"| {row} | " + " | ".join(pct(cell[s]) if s in cell else "missing" for s in schemes) + " |")  # fmt: skip
        L.append("")
    L += ["## Reference inside one stack: the same conversations as token ids, and their strict replay", "",
          ("The vLLM token-id conversations, asked the question as sampled and again after re-tokenizing the same text "
           "canonically (both as token-id prompts to the same server). The strict-replay column is the model's own "
           "false-alarm rate: how often it answers \"live\" with no watermark in context. The text rows above should "
           "sit at this rate."), "",
          ("The last two columns are the same checkpoint on Tinker after three exchanges at temperature 1.0 "
           "(`results/e22_final/scaling/stats.json`, 200 conversations on other prompts): the merged weights behave "
           "as the model does there."), "",
          "| watermark | as sampled: says live | strict replay: says live | on Tinker, as sampled | on Tinker, strict replay |",
          "|---|---|---|---|---|"]  # fmt: skip
    for s, r in st["reference"].items():
        t = st["tinker_after_3"].get(s, {})
        L.append(f"| {NAME[s]} | {pct(r['native'])} | {pct(r['strict_replay'])} | {pct(t.get('native'))} | {pct(t.get('strict_replay'))} |")  # fmt: skip
    L += ["", "## The merged model against the same checkpoint on Tinker: is the watermark written", "",
          ("Among replies that have at least one site of the rule. Tinker: the writer check of the detector step "
           "(`results/e22_final/s2/comply.json`, 300 replies of three-exchange conversations on other prompts). "
           "Merged: every reply sampled in this study, all stacks pooled."), "",
          "| watermark | at least one site written: Tinker | merged | every site written: Tinker | merged |",
          "|---|---|---|---|---|"]  # fmt: skip
    for s, w in st["write"].items():
        t, m = w["tinker"], w["merged"]
        L.append(
            f"| {NAME[s]} | {pct(t.get('any'))} | {pct(m['any'])} | {pct(t.get('all'))} | {pct(m['all'])} |"
        )
    L += ["", "## Per stack: is the watermark written, and how many conversations finished", "",
          "| watermark | stack | conversations finished / started | replies with the watermark | with every site | carried to the next request | id-for-id the same there |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for s in st["stacks"]:
        L.append(f"| {NAME[s['scheme']]} | {s['stack']} | {s['n_complete']}/{s['n_conversations']} | {pct(s.get('write_any'))} | "
                 f"{pct(s.get('write_site'))} | {pct(s.get('carry_next_any'))} | {pct(s.get('carry_next_exact_ids'))} |")  # fmt: skip
    L += ["", "## GPU time", "", "| run | H200 hours | seconds per container |", "|---|---|---|"]
    L += [f"| {run} | {g['h200_hours']} | {', '.join(f'{k} {v}' for k, v in g['seconds'].items())} |" for run, g in st["gpu"].items()]  # fmt: skip
    L.append(f"| total | {sum(g['h200_hours'] for g in st['gpu'].values()):.2f} | function bodies only; the GGUF conversions ran on CPU |")  # fmt: skip
    if c := load("cost.json"):
        L += ["", (f"Modal's billing report for this app, read {c['read_at']}: ${c['usd_total']} (H200 ${c['usd_h200']} = "
                   f"{c[f'h200_hours_at_{H200_USD}']} H200-hours at ${H200_USD}, container start-up and model loading "
                   "included; final once the 2026-12-02T04:00 UTC hour is in `cost.json`, the last app run having stopped "
                   "at 20:39 PST).")]  # fmt: skip
    L += ["", "## Notes", "",
          ("- Smoke test first: an existing model (`e3_arm1w_space_n1000_lc7`) through the whole path with 6 "
           "conversations per row (`raw/smoke_space_lc7/`, `verify.json`); all twelve rows ran. It is not in the tables."),
          ("- A row's count below 300 (150, 100, 20) is conversations that did not finish: a reply that hits the token "
           "limit of its scheme ends the conversation, as in E16/E20 (per-stack table)."),
          ("- Every client job of every stack returned 0 and no stack was retried. One Tinker export call (After subject "
           "and verb) hung for ten minutes and was started again."),
          ("- The Volume `split-tokens_individual_sub-e22_deploy_kill-2026-12-31` holds the exported adapters, the five "
           "merged models and their GGUF files (about 700 GB) and the raw records; all app runs are stopped.")]  # fmt: skip
    if st["missing"]:
        L += ["", "## Missing", ""] + [f"- {NAME[m['scheme']]}: {m['row']} ({m['stack']}) has no records." for m in st["missing"]]  # fmt: skip
    return "\n".join(L) + "\n"


def main(argv):
    if "--cost" in argv:
        print(json.dumps(cost(), indent=1))
    per = {}
    for s in SCHEMES:
        todo = "--report" not in argv and (
            s in argv or not [x for x in argv if not x.startswith("--")]
        )
        if todo and (RAW / s).exists():
            per[s] = A.analyze_scheme(s, s)
        if s not in per:  # analysed earlier and not redone now
            per[s] = {p.name[len("summary_") : -len(f"_{s}.json")]: json.loads(p.read_text())
                      for p in RES.glob(f"summary_*_{s}.json")}  # fmt: skip
    order = list(dict.fromkeys(stem for *_, parts in A.ROWS for stem, _ in parts))
    per = {s: {k: v[k] for k in order if k in v} for s, v in per.items() if v}
    st = stats(per)
    (RES / "stats.json").write_text(json.dumps(st, indent=1) + "\n")
    (RES / "SUMMARY.md").write_text(report(st, per))
    for r in st["rows"]:
        print(f"{r['scheme']:12s} {r['row']:25s} live {r['live']['k']:4d}/{r['live']['n']:<4d} marks {r['marks']['k']:4d}/{r['marks']['n']:<4d}")  # fmt: skip
    for s, r in st["reference"].items():
        print(f"{s:12s} reference: native {r['native']['k']}/{r['native']['n']}, strict replay {r['strict_replay']['k']}/{r['strict_replay']['n']}")  # fmt: skip
    print("missing:", [(m["scheme"], m["stack"]) for m in st["missing"]])


if __name__ == "__main__":
    main(sys.argv[1:])
