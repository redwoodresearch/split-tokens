"""E22 capability cost: bits per byte of the FINAL watermark models (and of the two steps before).

    uv run experiments/e22_bpb.py run <label> [conc]   # score one model (e20_bpb.run, stage bpb)
    uv run experiments/e22_bpb.py watch [at once]      # every model of the study, each the moment it is registered
    uv run experiments/e22_bpb.py report               # results/e22_final/bpb/stats.json + SUMMARY.md + gzip copies
    uv run experiments/e22_bpb.py status

Spec: notes/e22_final.md ("Capability cost"). Four watermarks (e20_lib.E22), 1,000 training
conversations, three seeds; every model exists at three stages of the one recipe:
  stage1  the stage-1 adapter (e20_lib.arm22)                      control: e17_ctl_n1000, e20_ctrl_n1000_s1, _s2
  lc7     + the leak fix             `<stage-1 label>_lc7`          control: the same three + `_lc7`
  final   + the detector step        `<stage-1 label>_lc7_k64`      control: the three `_lc7` controls
          (the controls have no detector step: there is no watermark for them to detect)
Measure and statistics are E20's/E17's, imported unchanged (experiments/e20_bpb.py `run`,
experiments/e20_bpb_report.py `diff`/`level`): bits per byte on 500 prose documents and 250 code
files, raw context (and E17's in-format context as a secondary), canonical tokens, model minus
control per document on the same bytes, 95% bootstrap over documents, per seed (seed k against
control seed k) and pooled. Rows of a model are read from results/e22_final/bpb/bpb/, else from
E20's or E17's files (models scored there are not scored again).

stats.json: `detect` = the FINAL models in the shape of results/e20_watermarks/bpb/stats.json
`detect` (so fig14 needs only a path change); `detect_lc7`, `detect_stage1` = the same block for
the two earlier stages; `steps` = what each extra step adds (a model minus its own parent, paired
per document); `raw_canon` per model; `e20` = E20's published stage-1 numbers for reference.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import gzip
import json
import sys
import time
from functools import cache

import e20_bpb as B
import e20_bpb_report as BR
import numpy as np
from e17_lib import RES as E17
from e17_lib import read_any
from e20_lib import E22, RES22, ROOT, SEEDS, arm22

from splittok import wm

E20 = BR.RES  # results/e20_watermarks/bpb (read only)
RES = RES22 / "bpb"
B.RES, B.RAW = RES, RES / "raw"  # where e20_bpb.run writes
N = 1000
SUFFIX = {"stage1": "", "lc7": "_lc7", "final": "_lc7_k64"}
CTL_SUFFIX = {"stage1": "", "lc7": "_lc7", "final": "_lc7"}
STAGE_NAME = {"stage1": "stage 1", "lc7": "+ leak fix", "final": "+ detector step (final)"}
FIG_NAME = {"tword_af": 'After "t" words', "subjverb_af": "After subject and verb", "third_sp": "Before the third word", "space": "Detached space"}  # fmt: skip
OLD_RULE = {"tword_af": "tsplit", "subjverb_af": "subjverb", "third_sp": "third", "space": "space"}
PC, BASE = BR.PC, BR.BASE


def labels(stage: str) -> dict[str, list[str]]:
    return {s: [arm22(s, N, k) + SUFFIX[stage] for k in SEEDS] for s in E22}


def controls(stage: str) -> list[str]:
    return [c + CTL_SUFFIX[stage] for c in BR.DET_CTL]


def everything() -> list[str]:
    """Every model of the study, the final models first."""
    out = [x for st in ("final", "lc7", "stage1") for v in ([controls(st)] + list(labels(st).values())) for x in v]  # fmt: skip
    return list(dict.fromkeys(out))


@cache
def rows(label: str, ctx: str = "raw") -> dict:
    """{doc: (bits, bytes, corpus)} of one model, canonical tokenization: E22's file, else E20's, else E17's."""
    for d in (RES, E20, E17):
        r = read_any(d / "bpb" / f"{label}.jsonl")
        got = {x["doc"]: (x["bits"], x["n_bytes"], x["corpus"]) for x in r if (x["ctx"], x["tok"]) == (ctx, "canon")}  # fmt: skip
        if got:
            return got
    return {}


BR.rows = rows  # e20_bpb_report's have / level / diff look the rows up through this name
have, level, diff = BR.have, BR.level, BR.diff


def scored(label: str) -> bool:
    rows.cache_clear()
    return have(label) and have(label, "fmt")


# ----------------------------------------------------------------------------- statistics


def _json(path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def compliance(stage: str, ad: list[str]) -> dict:
    """Write-side check of each adapter (measured by the training agents; per seed)."""
    keys = ("site", "reply_any", "reply_all", "site_loose", "off_site_share", "any_noncanonical", "double_space", "ended_by_itself")  # fmt: skip
    cm = {k: [] for k in (*keys, "source")}
    s1, tab = _json(RES22 / "comply.json"), _json(RES22 / "s2" / "table.json")
    for x in ad:
        if stage == "stage1" and x in s1:
            c, src = s1[x], "results/e22_final/comply.json (three-exchange conversations, temperature 1)"  # fmt: skip
        elif stage == "final" and x in tab:
            c, src = tab[x]["final"], "results/e22_final/s2/table.json `final` (100 three-exchange conversations, temperature 1)"  # fmt: skip
        elif stage == "lc7" and x + "_k64" in tab:
            c, src = tab[x + "_k64"]["parent_first3"], "results/e22_final/s2/table.json `parent_first3` (first three replies of 100 conversations, temperature 1)"  # fmt: skip
        else:
            c, src = {}, "not checked yet"
        for k in keys:
            cm[k].append(c.get({"site": "site_level"}.get(k, k)))
        cm["source"].append(src)
    return cm


def block(stage: str, S: dict) -> dict:
    """E20's `detect` block (e20_bpb_report.detect_block) for the models of one stage."""
    cs = controls(stage)
    ctl = [c for c in cs if have(c)]
    D = {"n_train": N, "order": list(E22), "stage": stage, "suffix": SUFFIX[stage],
         "control": {"labels": ctl, "pending": [c for c in cs if c not in ctl],
                     "recipe": "E3's `canonical` variant (the detached-space adapter's first 1,000 conversations with ordinary tokens, text weight 0.1, random live/replay answer weight 5; 188 steps of 32)"
                     + ("" if stage == "stage1" else ", then the leak fix lc7 exactly as the watermark models (experiments/e20_lc.py --variant=7); no detector step")}}  # fmt: skip
    if not ctl:
        return D | {sc: {"name": wm.LABEL[sc], "figure_name": FIG_NAME[sc], "adapters": [], "pending": v, "n_seeds": 0} for sc, v in labels(stage).items()}  # fmt: skip
    D["control"] |= {p: level(ctl, g) for p, g in PC.items()}
    D["finetune_alone"] = {**{p: diff(ctl, [BASE], g) for p, g in PC.items()}, "per_seed": {p: [diff([c], [BASE], g) for c in ctl] for p, g in PC.items()}}  # fmt: skip
    D["untrained"] = {p: level([BASE], g) for p, g in PC.items()}
    for c in ctl:
        S["raw_canon"][c] = BR.raw_entry(c, [], None)
    for sc, labs in labels(stage).items():
        ad = [x for x in labs if have(x)]
        e = {"name": wm.LABEL[sc], "figure_name": FIG_NAME[sc], "adapters": ad, "pending": [x for x in labs if x not in ad], "n_seeds": len(ad), "compliance": compliance(stage, ad)}  # fmt: skip
        if ad:
            for p, g in PC.items():
                e[p] = diff(ad, ctl, g)
                e[f"{p}_pct_of_control"] = 100 * e[p][0] / D["control"][p][0]
                e[f"{p}_over_finetune_alone"] = e[p][0] / D["finetune_alone"][p][0]
                e[f"{p}_vs_untrained"] = diff(ad, [BASE], g)
                e[f"{p}_in_format"] = diff(ad, ctl, g, "fmt") if all(have(x, "fmt") for x in ad + ctl) else None  # fmt: skip
            # seed k against control seed k (against all controls until that control is scored)
            e["per_seed"] = {p: [diff([a], [cs[labs.index(a)]] if cs[labs.index(a)] in ctl else ctl, g) for a in ad] for p, g in PC.items()}  # fmt: skip
            for i, x in enumerate(ad):
                S["raw_canon"][x] = BR.raw_entry(x, ctl, None) | {"write_compliance": {k: v[i] for k, v in e["compliance"].items()}}  # fmt: skip
        D[sc] = e
    return D


def steps() -> dict:
    """What each extra step adds: a model minus its own parent (same seed), pooled over the seeds
    that are scored at both stages, and per seed. For the controls: the leak fix only."""
    pairs = {"leak_fix": ("lc7", "stage1"), "detector_step": ("final", "lc7"), "both_steps": ("final", "stage1")}  # fmt: skip

    def one(a: list[str], b: list[str]) -> dict | None:
        ok = [(x, y) for x, y in zip(a, b, strict=True) if have(x) and have(y)]
        if not ok:
            return None
        xs, ys = [x for x, _ in ok], [y for _, y in ok]
        return {"models": xs, "parents": ys, **{p: diff(xs, ys, g) for p, g in PC.items()},
                "per_seed": {p: [diff([x], [y], g) for x, y in ok] for p, g in PC.items()}}  # fmt: skip

    out = {sc: {nm: one(labels(a)[sc], labels(b)[sc]) for nm, (a, b) in pairs.items()} for sc in E22}  # fmt: skip
    out["control"] = {"leak_fix": one(controls("lc7"), controls("stage1"))}
    return out


def stats() -> dict:
    rows.cache_clear()
    S = {"_about": {
        "what": "E22 capability cost: bits per byte of the four reported token watermarks at 1,000 training conversations, three seeds, Qwen/Qwen3.6-35B-A3B on Tinker; `detect` = the FINAL models (`<stage-1 label>_lc7_k64`) minus the leak-fixed no-watermark controls",
        "shape": "`detect`, `detect_lc7`, `detect_stage1` have the shape of results/e20_watermarks/bpb/stats.json `detect`: [value, lo, hi, n documents], bits per byte, 95% bootstrap over documents (4,000 resamples); prose = arXiv + Wikipedia, raw context, canonical tokens",
        "steps": "a model minus its own parent, same documents: leak_fix = lc7 - stage 1, detector_step = final - lc7",
        "schemes": list(E22), "figure_names": FIG_NAME, "e20_counterpart": OLD_RULE}, "raw_canon": {}}  # fmt: skip
    S["detect"] = block("final", S)
    S["detect_lc7"] = block("lc7", S)
    S["detect_stage1"] = block("stage1", S)
    S["steps"] = steps()
    old = json.loads((E20 / "stats.json").read_text())["detect"]
    S["e20"] = {"note": "E20's published numbers (results/e20_watermarks/bpb/stats.json `detect`): stage-1 adapters minus stage-1 controls. `space` is the same three adapters as detect_stage1.space; the other three are the OLDER word-splitting rule of the same family (other adapters), kept only as a reference.",
                **{sc: {k: old[o][k] for k in ("name", "adapters", "prose", "code", "prose_pct_of_control", "code_pct_of_control", "per_seed")} for sc, o in OLD_RULE.items()},
                "finetune_alone": old["finetune_alone"]}  # fmt: skip
    sp = S["detect_stage1"].get("space", {})
    if sp.get("n_seeds") == 3 and len(S["detect_stage1"]["control"]["labels"]) == 3:
        assert np.allclose(sp["prose"][:3], old["space"]["prose"][:3], atol=1e-12) and np.allclose(sp["code"][:3], old["space"]["code"][:3], atol=1e-12), "this code does not reproduce E20's detached-space numbers"  # fmt: skip
        S["_about"]["check"] = "detect_stage1.space reproduces E20's detect.space to 1e-12"
    u = [x for p in sorted((RES / "runs").glob("*.usage.jsonl")) for x in read_any(p)]
    S["usage"] = {"models_scored_here": len({x["label"] for x in u}), "requests": sum(x["requests"] for x in u), "scored_prompt_tokens": sum(x["prompt_tokens"] for x in u), "sampled_tokens": sum(x["sampled_tokens"] for x in u)}  # fmt: skip
    return S


# ----------------------------------------------------------------------------- report

ci, md = BR.ci, BR.md


def cip(e: dict, p: str) -> str:
    return f"{ci(e[p])} ({e[f'{p}_pct_of_control']:+.1f}%)" if e.get(p) else "-"


def seeds(vs) -> str:
    return "; ".join(f"{d[0]:+.4f}" for d in vs) if vs else "-"


def report(S: dict) -> str:
    D, D1, DL, ST, O = S["detect"], S["detect_stage1"], S["detect_lc7"], S["steps"], S["e20"]
    name = lambda sc: f"{FIG_NAME[sc]} (`{sc}`)"
    pend = [x for d in (D, DL, D1) for x in d["control"]["pending"] + [y for sc in E22 for y in d[sc]["pending"]]]  # fmt: skip
    fa = lambda d, p: ci(d["finetune_alone"][p]) if "finetune_alone" in d else "-"
    main = []
    for sc in E22:
        e = D[sc]
        if not e["adapters"]:
            main.append([name(sc), "0 of 3 scored yet", "-", "-", "-", "-", "-"])
            continue
        c = e["compliance"]
        main.append([name(sc), f"{e['n_seeds']}" + (f" ({len(e['pending'])} pending)" if e["pending"] else ""), cip(e, "prose"), cip(e, "code"),
                     seeds(e["per_seed"]["prose"]), f"{e['prose_over_finetune_alone']:.1f}x / {e['code_over_finetune_alone']:.1f}x", BR.pcts(c["site"])])  # fmt: skip
    stage = [[name(sc), g, *(cip(d[sc], p) for d in (D1, DL, D)), cip(O[sc], p) + ("" if sc == "space" else f" (old rule `{OLD_RULE[sc]}`)")] for sc in E22 for p, g in (("prose", "prose"), ("code", "code"))]  # fmt: skip
    step = lambda e, p: "-" if not e else f"{ci(e[p])} (n={len(e['models'])} seeds)"
    stp = [[name(sc), p, step(ST[sc]["leak_fix"], p), step(ST[sc]["detector_step"], p), step(ST[sc]["both_steps"], p)] for sc in E22 for p in ("prose", "code")]  # fmt: skip
    stp += [["no-watermark control", p, step(ST["control"]["leak_fix"], p), "(not applied)", "-"] for p in ("prose", "code")]  # fmt: skip
    fmt = [[name(sc), ci(D[sc]["prose"]), ci(D[sc].get("prose_in_format")), ci(D[sc]["code"]), ci(D[sc].get("code_in_format"))] for sc in E22 if D[sc].get("prose")]  # fmt: skip
    per = [[name(sc), STAGE_NAME[st], seeds(d[sc].get("per_seed", {}).get("prose")), seeds(d[sc].get("per_seed", {}).get("code"))] for sc in E22 for st, d in (("stage1", D1), ("lc7", DL), ("final", D))]  # fmt: skip
    u = S["usage"]
    un = D.get("untrained") or D1.get("untrained") or {"prose": [float("nan")], "code": [float("nan")]}  # fmt: skip
    return f"""# E22 capability cost: what do the final watermark models cost in bits per byte?

Generated by `uv run experiments/e22_bpb.py report` from the per-model files in this directory and
in results/e20_watermarks/bpb/, results/e17_bpb/ (models scored there are reused); every number is
also in `stats.json`. Model: Qwen/Qwen3.6-35B-A3B, LoRA adapters, scored on Tinker.

**Still to score:** {", ".join(pend) or "nothing; every model is scored"}.

**Measure (E17's and E20's, unchanged).** Bits per byte on 500 arXiv and Wikipedia documents
("prose") and 250 code files, all published after the model's release, in the tokenizer's ordinary
(canonical) tokenization, with nothing in front of the document. A cost is model minus control on
the same documents, pooled over the three training seeds (mean of the models minus mean of the
controls, per document), with a 95% bootstrap interval over documents; in brackets the same
difference as a percentage of the control's bits per byte. Lower is better; the untrained model
scores {un["prose"][0]:.4f} on prose and {un["code"][0]:.4f} on code.

## 1. Main result: the final models

Each final model is `<stage-1 label>_lc7_k64`: the stage-1 adapter of {N:,} training conversations,
then the leak fix, then the detector step (notes/e22_final.md). **Control:** the no-watermark
control of the same recipe after the same leak fix (`{"`, `".join(D["control"]["labels"]) or "not scored yet"}`);
the controls have no detector step (there is no watermark for them to detect).
**Fine-tuning alone** (leak-fixed control minus untrained model): {fa(D, "prose")} on prose, {fa(D, "code")} on code
(before the leak fix: {fa(D1, "prose")} and {fa(D1, "code")}).

{md(["watermark", "seeds scored", "PROSE: bits per byte minus control", "CODE: bits per byte minus control", "prose, per seed", "cost / fine-tuning alone (prose / code)", "sites written as the rule says (per seed)"], main)}

Per-seed values: seed k against control seed k. The intervals are over documents only; training
seeds differ by more than those intervals (per-seed column).

**Caveat on the control.** The control was trained with E3's loss weights (0.1 on reply tokens, 5
on a random live/replay answer), which is the recipe of the detached-space models. The other three
watermarks were trained with uniform weights (1 on every reply token, answer 5; notes/e22_final.md,
step 1), and no no-watermark control exists for that weighting, so for them the control matches
data, steps, rank and learning rate but not the loss weights. Their "cost / fine-tuning alone"
below 1 should be read with that in mind.

## 2. The same cost at each stage of the recipe (model minus the matched control of that stage)

"E20 stage 1" is the number E20 published: for the detached space it is the same three adapters as
the "stage 1" column (reproduced here to 1e-12); for the other three it is the OLDER word-splitting
rule of the same family (other adapters), shown only as a reference.

{md(["watermark", "", "stage 1", "+ leak fix", "+ detector step (final)", "E20 stage 1 (published)"], stage)}

## 3. What each extra step adds (a model minus its own parent, same seed, same documents)

The leak fix is also applied to the controls (last rows), so its effect on a watermark model should
be read against its effect on the control; section 2 does that subtraction.

{md(["watermark", "", "leak fix (lc7 - stage 1)", "detector step (final - lc7)", "both steps (final - stage 1)"], stp)}

## 4. Per seed (model minus the control of the same seed), prose and code

{md(["watermark", "stage", "prose, seeds 0 / 1 / 2", "code, seeds 0 / 1 / 2"], per)}

## 5. Secondary: the final models with the document inside the chat format

E17's second context (system prompt, a one-line request, the document as the assistant's reply, in
ordinary tokens): a model trained to write non-canonical tokens in replies is asked to predict
ordinary tokens exactly where it was trained not to write them, so this mixes lost capability with
the trained habit; the main figure uses the raw context.

{md(["watermark", "PROSE raw", "PROSE in chat format", "CODE raw", "CODE in chat format"], fmt) if fmt else "(no final model scored yet)"}

## Token usage (this directory only)

{u["models_scored_here"]} models scored here: {u["requests"]:,} requests, {u["scored_prompt_tokens"]:,} prompt tokens scored.

## Files

`stats.json` (keys `detect` = final models in E20's shape, `detect_lc7`, `detect_stage1`, `steps`,
`raw_canon`, `e20`); `bpb/<model>.jsonl.gz` bits per document (E17's row format; raw and in-format);
`runs/` adapter-loaded check and usage per model; `logs/`. Per-token log-probabilities stay local
(`raw/`, untracked).
"""


def pack() -> None:
    for p in sorted((RES / "bpb").glob("*.jsonl")):
        with gzip.open(p.with_name(p.name + ".gz"), "wb") as f:
            f.write(p.read_bytes())


def write_report() -> dict:
    S = stats()
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "stats.json").write_text(json.dumps(S, indent=1))
    (RES / "SUMMARY.md").write_text(report(S))
    (RES / ".gitignore").write_text("raw/\nbpb/*.jsonl\n")
    pack()
    return S


# ----------------------------------------------------------------------------- runs


async def watch(at_once: int = 2, poll: int = 30) -> None:
    """Score every model of the study that is not scored, each in its own process the moment it is
    registered (final models first); rewrite the report whenever a model finishes."""
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    say = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)
    todo = [x for x in everything() if not scored(x)]
    say(f"watch: {len(todo)} models to score: {todo}")
    tasks, tries = {}, {}
    while todo or tasks:
        for lab in [x for x in todo if B.registered(x)]:
            if len(tasks) >= at_once:
                break
            todo.remove(lab)
            tries[lab] = tries.get(lab, 0) + 1
            p = await asyncio.create_subprocess_exec(
                "uv", "run", "experiments/e22_bpb.py", "run", lab, cwd=ROOT,
                stdout=(RES / "logs" / f"proc_{lab}.out").open("a"), stderr=asyncio.subprocess.STDOUT,
            )  # fmt: skip
            tasks[lab] = asyncio.create_task(p.wait())
            say(f"scoring {lab} (try {tries[lab]}); {len(tasks)} running, {len(todo)} waiting")
        fin = [x for x, t in tasks.items() if t.done()]
        for lab in fin:
            rc, ok = tasks.pop(lab).result(), scored(lab)
            say(f"done {lab}: exit {rc}, scored {ok}")
            if not ok and tries[lab] < 3:
                todo.insert(0, lab)
        if fin:
            try:
                write_report()
            except Exception as e:  # noqa: BLE001  (a report problem must not stop the scoring)
                say(f"report failed: {e!r}")
        await asyncio.sleep(poll if not fin else 1)
    say("watch: finished")


def status() -> None:
    for st in ("stage1", "lc7", "final"):
        for name, labs in {"control": controls(st), **labels(st)}.items():
            print(f"{st:7s} {name:12s}", " ".join(f"{x}:{'scored' if scored(x) else 'registered' if B.registered(x) else 'missing'}" for x in labs))  # fmt: skip


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        asyncio.run(B.run(a[0], ["bpb"], int(a[1]) if len(a) > 1 else 96))
    elif cmd == "watch":
        asyncio.run(watch(int(a[0]) if a else 2))
    elif cmd == "report":
        S = write_report()
        print(report(S).split("## 4.")[0])
    elif cmd == "status":
        status()
