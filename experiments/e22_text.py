"""E22 text measures: the text of every FINAL model (`<stage-1 label>_lc7_k64`; 72 cells = four
watermarks x six training sizes x three seeds) next to the text of its no-watermark control after
the same leak-fix training (`_lc7`).

    uv run experiments/e22_text.py run            # every final model whose conversations are complete and not measured yet: judge, measure, tables
    uv run experiments/e22_text.py watch [min]    # `run` every two minutes (default 180 minutes), one fresh process each time
    uv run experiments/e22_text.py report         # the cell table and TEXT.md again from text.json, nothing re-measured
    uv run experiments/e22_text.py status
    uv run experiments/e22_text.py pack           # gzipped records for git: text/records/

Spec: notes/e22_final.md. Inclusion is no longer decided by pass/fail. The deliverable is, for every
final model, the share of replies a judge calls garbled and the share with a doubled space inside
prose, next to the control, with intervals, plus E20's other text measures; E20's verdicts (v1, v2,
supplement) are kept as information.

Everything is experiments/e20_gate.py with its settings pointed at results/e22_final/text/ (imported
and re-configured here, not edited): the same measures, judge, prompts, positions, bootstrap and
thresholds (see its docstring).

Data. No new sampling for the watermark models: experiments/e22_run.py (agent e22-eval) writes 200
conversations x 48 exchanges at temperature 1.0 per final model on the E19/E20 prompt lists 0..199
(results/e22_final/scaling/raw/gen_<scheme>_<arm>_t1.0.jsonl); conversations 0..99 of that file are
the model's 4,800-reply set here, copied without log-probabilities to text/gen_<label>.jsonl once
all 100 are there. Controls: the leak-fixed no-watermark fine-tunes, three at 1,000 training
conversations (e17_ctl_n1000_lc7, e20_ctrl_n1000_s1_lc7, e20_ctrl_n1000_s2_lc7; their E20 gate
conversations, 100 x 48 on the same prompt lists, are reused) and the dose-matched
e17_ctl_n<size>_lc7 at each other size (100 x 48 sampled here, once). A model is compared with the
control(s) of its training size on the same prompt lists and reply positions. Judge: 2,400 replies
per model (conversations 0..99 at the 24 positions e20_gate.SUPP_POS), both questions; the six
positions of E20's v1/v2 are among them. The classifier's null is control against control at 1,000
conversations (each of the three against the other two) and is used at every size.

Files: results/e22_final/text.json (its "schema" key says what is in it), results/e22_final/TEXT.md,
results/e22_final/text/ (gen_<label>.jsonl, judge_<label>.jsonl, feat/, clf/, logs/; records/ is the
gzipped copy for git: every judge file and the conversations of the controls sampled here).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import json
import re
import subprocess
import sys
import time

import e20_gate as G
import e20_lib as L
import numpy as np
from e19_lib import M35, SPARE, Log, core, prompt_lists

RES = L.RES22
TEXT, RAW, E20_GATE = RES / "text", RES / "scaling" / "raw", G.GATE
CTL1000 = ["e17_ctl_n1000_lc7", "e20_ctrl_n1000_s1_lc7", "e20_ctrl_n1000_s2_lc7"]
FINAL = {L.arm22(s, n, k) + "_lc7_k64": (s, n, k) for s in L.E22 for n in L.SIZES for k in L.SEEDS}
NAMES = {"tword_af": 'After "t" words', "subjverb_af": "After subject and verb", "third_sp": "Before the third word", "space": "Detached space"}  # fmt: skip
ARTIFACTS = ("missing_space", "fused_words", "other_script", "not_ending", "broken_utf8")

# ----------------------------------------------------------------------------- e20_gate, re-pointed

G.GATE = TEXT
G.LOG = LOG = Log(TEXT / "logs" / "text.log")
G.CONTROLS = {n: [f"e17_ctl_n{n}_lc7"] for n in L.SIZES} | {1000: CTL1000}
G.ALL_CONTROLS = sorted({c for v in G.CONTROLS.values() for c in v})
_info = G.info


def info(label: str) -> dict:
    if label in FINAL:
        s, n, k = FINAL[label]
        return {"scheme": s, "n": n, "seed": k, "stage": "1", "path": TEXT / f"gen_{label}.jsonl"}
    if label in G.ALL_CONTROLS:
        n = int(re.search(r"_n(\d+)", label).group(1))
        seed = int(m.group(1)) if (m := re.search(r"_s(\d)_lc7$", label)) else 0
        return {"scheme": "control", "n": n, "seed": seed, "stage": "control", "path": (E20_GATE if label in CTL1000 else TEXT) / f"gen_{label}.jsonl"}  # fmt: skip
    return _info(label)  # the untrained model


G.info = info


def raw_path(label: str):
    s, n, k = FINAL[label]
    return RAW / f"gen_{s}_{f'n{n}' if k == 0 else f'n{n}s{k}'}_t1.0.jsonl"


def pull(label: str) -> bool:
    """Conversations 0..99 of a final model's scaling file -> text/gen_<label>.jsonl (rows as
    written, without log-probabilities). False until all 100 are there. A row is a finished
    conversation: one that ran out of spare prompts stops before 48 exchanges and is used as it is
    (the measures compare a model with its control on the positions both have)."""
    dst, src = info(label)["path"], raw_path(label)
    if dst.exists():
        return True
    if not src.exists():
        return False
    rows = {}
    with open(src) as f:
        for line in f:
            if (m := re.match(r'\{"i": (\d+),', line)) and int(m.group(1)) >= G.N_CONV:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a row that is still being written
                continue
            if r["i"] < G.N_CONV:
                rows[r["i"]] = r
    if len(rows) < G.N_CONV:
        return False
    # the conversations must be on the prompt lists the controls answered (list i for conversation i)
    plists = prompt_lists(M35, G.N_CONV, G.K_CTRL + SPARE)
    same = sum(rows[i]["prompts"][0] == plists[i][0] for i in rows)
    wrong = {r.get("label") for r in rows.values()} - {label}
    if same < 0.9 * G.N_CONV or wrong:
        LOG(f"NOT USED {label}: {src.name} has first prompts of the standard lists in {same}/100 conversations, labels {sorted(wrong) or 'ok'}")  # fmt: skip
        return False
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for i in sorted(rows):
            r = {k: v for k, v in rows[i].items() if k != "sample_logprobs"}
            r["failed_attempts"] = [{k: x[k] for k in ("exchange", "prompt_index", "stop")} | {"n_tokens": len(x["tokens"])} for x in r["failed_attempts"]]  # fmt: skip
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(dst)
    short = {
        i: len(r["conv"]["turns"]) // 2
        for i, r in rows.items()
        if len(r["conv"]["turns"]) // 2 < G.K_CTRL
    }
    LOG(f"pulled {label}: conversations 0..99 of {src.name}" + (f"; shorter than {G.K_CTRL} exchanges: {short}" if short else ""))  # fmt: skip
    return True


# ----------------------------------------------------------------------------- one model


def record(label: str, null: dict | None) -> dict:
    """Every text measure of one model against the control(s) of its training size. Differences are
    model minus control, [value, lower, upper] with the 95% bootstrap interval over conversations."""
    ctl = G.controls_of(label)
    v1, v2 = G.gate_one(label, null), G.gate_one(label, null, "fused2")
    js = G.judge_criteria(label, ctl, G.SUPP_POS)
    F = [f for v in G.features(label).values() for f in v[: G.K_CTRL]]
    t = v2["text"]
    part = lambda d: {k: d[k] for k in ("model", "control", "diff")}
    supp = sorted([k for k in v2["failed"] if not k.startswith("judge_")] + [k for k, v in js.items() if not v["pass"]])  # fmt: skip
    return {"label": label, **{k: v2[k] for k in ("scheme", "n", "seed", "controls", "exchanges")}, "replies": len(F),
            "garbled": part(js["judge_garbled"]) | {"judged": js["judge_garbled"]["n"]},
            "pair": {k: js["judge_paired"][k] for k in ("model_picked", "control_picked", "neither", "diff", "n")},
            "double_space": part(t["double_space"]) | {"replies_with_one": int(sum(f["double_space"] for f in F))},
            "unknown_words_per_1000": part(t["unknown_words_per_1000"]), **{k: part(t[k]) for k in ARTIFACTS}, "fused_words_v1": part(v1["text"]["fused_words"]),
            "classifier": {k: {"auroc": v2["classifier"][k]["auroc"], "ci": v2["classifier"][k]["ci"], "null": null[k] if null else None} for k in ("char", "word")},
            "judge_600": {"garbled": part(v2["judge"]["judge_garbled"]), "pair": v2["judge"]["judge_paired"]["diff"]},
            "vs_untrained": v2["vs_untrained"],
            "verdicts": {"v1": {"pass": v1["pass"], "failed": v1["failed"]}, "v2": {"pass": v2["pass"], "failed": v2["failed"]}, "supplement": {"pass": not supp, "failed": supp}}}  # fmt: skip


def per_conv(label: str, key: str) -> np.ndarray:
    """Per conversation 0..99: share of judged replies called garbled, or share of the 48 replies with a text flag."""
    if key == "garbled":
        g = G.garbled_at(label)
        return np.array([np.mean([v for k, v in g.items() if k[0] == i]) for i in range(G.N_CONV)])
    F = G.features(label)
    return np.array([np.mean([f[key] for f in F[i][: G.K_CTRL]]) for i in range(G.N_CONV)])


def net(models: list[str], controls: list[str], key: str) -> list[float]:
    """[value, lower, upper], in points: mean over the models minus mean over the controls, the same
    conversations (prompt lists) resampled in all of them."""
    a = np.mean([per_conv(x, key) for x in models], axis=0)
    b = np.mean([per_conv(c, key) for c in controls], axis=0)
    return G.pboot(lambda q: 100 * (a[q].mean() - b[q].mean()), G.N_CONV)


LONG = 20  # a reply of this many text tokens or more is an ordinary reply, not a fragment


def long_stats(label: str) -> dict:
    """Reply length of one model and, per conversation 0..99, [flagged, counted] over its replies of
    LONG or more tokens (end-of-turn token not counted): `garbled` over the judged replies,
    `double_space` over all 48."""
    end = G.eot(M35)
    n = {(i, j + 1): len(t) - bool(t and t[-1] == end) for i, c in G.convs(label).items() for j, t in enumerate(c["replies"][: G.K_CTRL])}  # fmt: skip
    flags = {"garbled": G.garbled_at(label), "double_space": {(i, j + 1): float(f["double_space"]) for i, v in G.features(label).items() for j, f in enumerate(v[: G.K_CTRL])}}  # fmt: skip
    out = {"median_tokens": float(np.median(list(n.values()))), "share_long": 100 * float(np.mean([v >= LONG for v in n.values()]))}  # fmt: skip
    for key, fl in flags.items():
        num, den = [0] * G.N_CONV, [0] * G.N_CONV
        for (i, pos), v in fl.items():
            if n[i, pos] >= LONG:
                num[i] += int(v)
                den[i] += 1
        out[key] = [num, den]
    return out


def long_rate(Lg: dict, models: list[str], controls: list[str], key: str) -> dict:
    """A rate over replies of LONG+ tokens only, the models pooled against the controls pooled;
    diff = [model minus control, lower, upper] in points (bootstrap over conversations)."""
    a, b, c, d = (np.sum([Lg[x][key][j] for x in grp], axis=0) for grp in (models, controls) for j in (0, 1))  # fmt: skip
    diff, m, ct = G.ratio_diff(a, b, c, d, 100)
    return {"model": m, "control": ct, "diff": diff, "replies_model": int(b.sum()), "replies_control": int(d.sum())}  # fmt: skip


def fill(T: dict):
    """Reply length and the two headline rates on replies of LONG+ tokens, for every measured model
    and control that does not have them yet (from the stored conversations and judge answers)."""
    Lg = T.setdefault("long", {})
    recs = {**T.get("null", {}), **T["models"]}
    for x in sorted({*recs, *(c for r in recs.values() for c in r["controls"])}):
        if x not in Lg:
            Lg[x] = long_stats(x)
    for x, r in recs.items():
        if "garbled_long" not in r:
            ctl = r["controls"]
            r["reply_tokens"] = {"model": Lg[x]["median_tokens"], "control": float(np.mean([Lg[c]["median_tokens"] for c in ctl])),
                                 "share_long_model": Lg[x]["share_long"], "share_long_control": float(np.mean([Lg[c]["share_long"] for c in ctl]))}  # fmt: skip
            r["garbled_long"], r["double_space_long"] = long_rate(Lg, [x], ctl, "garbled"), long_rate(Lg, [x], ctl, "double_space")  # fmt: skip


def cells(T: dict) -> list[dict]:
    """One entry per watermark and training size: mean over its measured seeds with the range, the
    control's value, and the difference with its interval for the two headline rates (on all
    replies, and on replies of LONG+ tokens only)."""
    M, Lg, out = T["models"], T["long"], []
    for s in L.E22:
        for n in L.SIZES:
            ms = sorted((m for m in M.values() if (m["scheme"], m["n"]) == (s, n)), key=lambda m: m["seed"])  # fmt: skip
            if not ms:
                continue
            labs, ctl = [m["label"] for m in ms], ms[0]["controls"]
            st = lambda f, ms=ms: [float(np.mean(z := [f(m) for m in ms])), float(min(z)), float(max(z))]  # fmt: skip
            e = {"scheme": s, "name": NAMES[s], "n": n, "seeds": [m["seed"] for m in ms], "models": labs, "controls": ctl}  # fmt: skip
            for key in ("garbled", "double_space"):
                e[key] = {"model": st(lambda m, key=key: m[key]["model"]), "control": ms[0][key]["control"], "net": net(labs, ctl, key)}  # fmt: skip
            for key in ("unknown_words_per_1000", *ARTIFACTS):
                e[key] = {"model": st(lambda m, key=key: m[key]["model"]), "control": ms[0][key]["control"], "diff": st(lambda m, key=key: m[key]["diff"][0])}  # fmt: skip
            e["pair"] = st(lambda m: m["pair"]["diff"][0])
            e["classifier"] = {k: st(lambda m, k=k: m["classifier"][k]["auroc"]) for k in ("char", "word")}  # fmt: skip
            e["passes"] = {v: int(sum(m["verdicts"][v]["pass"] for m in ms)) for v in ("v1", "v2", "supplement")}  # fmt: skip
            e["reply_tokens"] = {"model": st(lambda m: m["reply_tokens"]["model"]), "control": ms[0]["reply_tokens"]["control"],
                                 "share_long_model": st(lambda m: m["reply_tokens"]["share_long_model"])[0], "share_long_control": ms[0]["reply_tokens"]["share_long_control"]}  # fmt: skip
            for key in ("garbled", "double_space"):
                lr = long_rate(Lg, labs, ctl, key)
                e[key + "_long"] = {"model": st(lambda m, key=key: m[key + "_long"]["model"]), "control": lr["control"], "net": lr["diff"]}  # fmt: skip
            out.append(e)
    return out


# ----------------------------------------------------------------------------- run

SCHEMA = {
    "models": "label -> one final model: scheme, n (training conversations), seed, controls, replies (4,800 = conversations 0..99 x 48 exchanges); "
              "garbled / pair: the judge on 2,400 replies; double_space, unknown_words_per_1000, missing_space, fused_words (v2 detector), other_script, not_ending, broken_utf8: "
              "text measures on all replies; each has model, control and diff = [model minus control, lower, upper] (95% bootstrap interval over conversations; percentage points, "
              "or words per 1,000); classifier: AUROC of a text-only classifier, model against control, and its null; judge_600: the judge on E20's 600 positions; "
              "verdicts: E20's gate v1, v2 and supplement, kept as information",
    "cells": "one entry per scheme and n: seeds measured; garbled and double_space as {model: [seed mean, min, max], control, net: [mean over seeds minus control, lower, upper]}; "
             "the other measures as {model: [mean, min, max], control, diff: [mean, min, max of the per-seed difference]}; pair = [mean, min, max] of the pair-test difference; "
             "passes = number of seeds passing each E20 verdict",
    "null": "the three controls at 1,000 conversations, each measured against the other two in the same way",
    "missing": "final models not measured yet (no complete conversations 0..99, or no control conversations)",
    "long": "label -> reply length (median_tokens; share_long = % of replies with 20+ tokens, end-of-turn token not counted) and, per conversation 0..99, [flagged, counted] over "
            "replies of 20+ tokens for garbled (judged replies) and double_space (all replies). In models and cells: reply_tokens (median, model and control), and garbled_long / "
            "double_space_long = the two headline rates on replies of 20+ tokens only (model, control, diff or net with interval; in cells the seeds are pooled for the net). "
            "Read these at small training sizes, where the control's replies shrink to fragments",
}  # fmt: skip


def load() -> dict:
    p = RES / "text.json"
    return json.loads(p.read_text()) if p.exists() else {"models": {}, "null": {}}


def save(T: dict):
    fill(T)
    T |= {"schema": SCHEMA, "thresholds": G.THRESHOLDS, "judge": G.JUDGE, "judged_positions": list(G.SUPP_POS), "controls": {str(n): c for n, c in G.CONTROLS.items()},
          "cells": cells(T), "missing": [x for x in FINAL if x not in T["models"]], "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
    tmp = RES / "text.json.tmp"
    tmp.write_text(json.dumps(T, indent=1))
    tmp.rename(RES / "text.json")
    report(T)


def complete(label: str) -> bool:
    p = info(label)["path"]
    return p.exists() and len(G.convs(label)) >= G.N_CONV


async def run():
    T = load()
    todo = [x for x in FINAL if x not in T["models"] and pull(x)]
    reg = G.registered()
    need = sorted({c for x in todo for c in G.controls_of(x)} | set(CTL1000))
    await G.sample(
        [c for c in need if c in reg and c not in CTL1000]
    )  # only what is missing is sampled
    have = {c for c in need if complete(c)}
    wait = sorted(x for x in todo if not set(G.controls_of(x)) <= have)
    todo = [x for x in todo if x not in wait]
    if wait:
        LOG(f"waiting for control conversations: {len(wait)} models ({sorted({c for x in wait for c in G.controls_of(x)} - have)})")  # fmt: skip
    if not set(CTL1000) <= have or (not todo and T.get("classifier_null")):
        return
    await G.judge([*sorted({c for x in todo for c in G.controls_of(x)} | set(CTL1000)), *todo], G.SUPP_POS)  # fmt: skip
    if not T.get("classifier_null"):  # the null: each control at 1,000 against the other two
        first = {c: G.gate_one(c, None, "fused2") for c in CTL1000}
        T["classifier_null"] = {k: float(np.mean([first[c]["classifier"][k]["auroc"] for c in CTL1000])) for k in ("char", "word")}  # fmt: skip
        T["null"] = {c: record(c, T["classifier_null"]) for c in CTL1000}
        LOG(f"null: classifier {T['classifier_null']}, garbled {[round(T['null'][c]['garbled']['model'], 2) for c in CTL1000]}")  # fmt: skip
        save(T)
    for x in todo:
        t0 = time.time()
        T["models"][x] = r = record(x, T["classifier_null"])
        LOG(f"measured {x}: garbled {r['garbled']['model']:.2f}% (control {r['garbled']['control']:.2f}%), double space {r['double_space']['model']:.2f}% "
            f"(control {r['double_space']['control']:.2f}%), supplement {'PASS' if r['verdicts']['supplement']['pass'] else 'FAIL ' + ','.join(r['verdicts']['supplement']['failed'])}, {time.time() - t0:.0f}s")  # fmt: skip
        save(T)


# ----------------------------------------------------------------------------- tables


def report(T: dict):
    tab = lambda h, rows: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h), *["| " + " | ".join(str(x) for x in r) + " |" for r in rows]])  # fmt: skip
    ci = lambda d: f"{d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f})"
    mr = lambda d, u="%": f"{d[0]:.2f}{u}" + (f" ({d[1]:.2f} to {d[2]:.2f})" if d[2] > d[1] else "")
    vd = lambda m: " / ".join("PASS" if m["verdicts"][v]["pass"] else "FAIL" for v in ("v1", "v2", "supplement"))  # fmt: skip
    M = T["models"]
    o = ["# E22 text measures: every final model next to its no-watermark control", "",
         ("Generated by `experiments/e22_text.py` (data and method in its docstring; machine-readable copy: `results/e22_final/text.json`, layout in its `schema` key). "
          "Final model = `<stage-1 label>_lc7_k64`. Control = the no-watermark fine-tune of the same training size after the same leak-fix training (`_lc7`): three at 1,000 "
          "training conversations, one at each other size. Model and control answer the same prompt lists; 4,800 replies each (conversations 0-99, 48 exchanges, temperature 1.0)."), "",
         ("Garbled = share of 2,400 judged replies the judge calls garbled. Double space = share of the 4,800 replies with a doubled space inside a line of prose. "
          "Net = model minus control in percentage points with the 95% bootstrap interval over conversations (model and control paired by conversation). "
          "Pair test = share of pairs in which the judge picks the model's reply as the one with errors minus the share in which it picks the control's. "
          "Unknown words = words the untrained model never wrote, per 1,000 words of prose. Verdicts are those of the E20 gate (v1, v2: 600 judged replies; supplement: v2 with "
          "its two judge criteria on 2,400 replies) and are information only: inclusion in E22 does not depend on them."), "",
         f"Measured so far: {len(M)} of {len(FINAL)} final models. Updated {T.get('updated', '')}.", ""]  # fmt: skip
    if T.get("null"):
        o += ["## The controls among themselves (each control at 1,000 conversations against the other two)", "",
              f"Classifier null (mean AUROC of control against control): char {T['classifier_null']['char']:.3f}, word {T['classifier_null']['word']:.3f}.", "",
              tab(["control", "garbled", "the other two", "net (95% interval)", "double space", "the other two", "net (95% interval)", "pair test (95% interval)", "unknown words per 1,000 (net)", "verdicts v1 / v2 / supplement"],
                  [[c, f"{r['garbled']['model']:.2f}%", f"{r['garbled']['control']:.2f}%", ci(r["garbled"]["diff"]), f"{r['double_space']['model']:.2f}%", f"{r['double_space']['control']:.2f}%",
                    ci(r["double_space"]["diff"]), ci(r["pair"]["diff"]), f"{r['unknown_words_per_1000']['model']:.2f} ({r['unknown_words_per_1000']['diff'][0]:+.2f})", vd(r)] for c, r in T["null"].items()]), ""]  # fmt: skip
    o += ["## By watermark and training size (mean over seeds; range over seeds in brackets)", "",
          tab(["watermark", "training conversations", "seeds", "garbled", "control", "net (95% interval)", "double space", "control", "net (95% interval)", "pair test",
               "unknown words per 1,000", "control", "seeds passing v1 / v2 / supplement"],
              [[f"{e['name']} (`{e['scheme']}`)", f"{e['n']:,}", len(e["seeds"]), mr(e["garbled"]["model"]), f"{e['garbled']['control']:.2f}%", ci(e["garbled"]["net"]),
                mr(e["double_space"]["model"]), f"{e['double_space']['control']:.2f}%", ci(e["double_space"]["net"]), f"{e['pair'][0]:+.2f}" + (f" ({e['pair'][1]:+.2f} to {e['pair'][2]:+.2f})" if len(e["seeds"]) > 1 else ""),
                mr(e["unknown_words_per_1000"]["model"], ""), f"{e['unknown_words_per_1000']['control']:.2f}", " / ".join(str(e["passes"][v]) for v in ("v1", "v2", "supplement")) + f" of {len(e['seeds'])}"]
               for e in T.get("cells", [])]), ""]  # fmt: skip
    Lg = T.get("long", {})
    med = ", ".join(f"{n:,}: {np.mean([Lg[c]['median_tokens'] for c in cs]):.0f}" for n, cs in sorted(G.CONTROLS.items()) if all(c in Lg for c in cs))  # fmt: skip
    o += [f"## Reply length, and the two rates on replies of {LONG} or more tokens", "",
          ("Read this table next to the one above at the small training sizes. Inside a 48-exchange conversation a model with little training keeps the untrained model's habit of "
           "shrinking its replies to fragments (one word, or nothing). The judge calls many fragments garbled, and a fragment cannot hold a doubled space, so for such a model the two "
           f"headline rates are not rates of ordinary replies. Median reply length of the controls, in tokens, by training size: {med or 'not measured yet'}. Where the control's replies "
           "are fragments and the watermark model's are not, the net columns above mix a difference in text quality with a difference in reply length. Below, both rates are computed on "
           f"replies of {LONG} or more tokens only (end-of-turn token not counted); net = model minus control with the seeds pooled, 95% bootstrap interval over conversations."), "",
          tab(["watermark", "training conversations", "median reply tokens, model (seed mean)", "control", f"replies of {LONG}+ tokens %, model / control",
               f"garbled, {LONG}+ tokens", "control", "net (95% interval)", f"double space, {LONG}+ tokens", "control", "net (95% interval)"],
              [[f"`{e['scheme']}`", f"{e['n']:,}", f"{e['reply_tokens']['model'][0]:.0f}", f"{e['reply_tokens']['control']:.0f}", f"{e['reply_tokens']['share_long_model']:.0f} / {e['reply_tokens']['share_long_control']:.0f}",
                mr(e["garbled_long"]["model"]), f"{e['garbled_long']['control']:.2f}%", ci(e["garbled_long"]["net"]), mr(e["double_space_long"]["model"]), f"{e['double_space_long']['control']:.2f}%",
                ci(e["double_space_long"]["net"])] for e in T.get("cells", []) if "garbled_long" in e]), ""]  # fmt: skip
    o += ["## Other text measures by watermark and training size (mean over seeds; the control's value after the slash)", "",
          tab(["watermark", "training conversations", "missing space %", "fused words %", "other-script characters %", "replies not ending %", "broken UTF-8 %", "classifier AUROC char", "classifier AUROC word"],
              [[f"`{e['scheme']}`", f"{e['n']:,}", *[f"{e[k]['model'][0]:.2f} / {e[k]['control']:.2f}" for k in ARTIFACTS], *[f"{e['classifier'][k][0]:.3f}" for k in ("char", "word")]]
               for e in T.get("cells", [])]), ""]  # fmt: skip
    o += ["## Every model", "",
          tab(["label", "watermark", "training conversations", "seed", "garbled", "control", "net (95% interval)", "double space (replies with one)", "control", "net (95% interval)",
               "pair test (95% interval)", "unknown words per 1,000", "net (95% interval)", "classifier char / word", "verdicts v1 / v2 / supplement", "failed (supplement)"],
              [[m["label"], m["scheme"], f"{m['n']:,}", m["seed"], f"{m['garbled']['model']:.2f}%", f"{m['garbled']['control']:.2f}%", ci(m["garbled"]["diff"]),
                f"{m['double_space']['model']:.2f}% ({m['double_space']['replies_with_one']} of {m['replies']:,})", f"{m['double_space']['control']:.2f}%", ci(m["double_space"]["diff"]),
                ci(m["pair"]["diff"]), f"{m['unknown_words_per_1000']['model']:.2f}", ci(m["unknown_words_per_1000"]["diff"]),
                f"{m['classifier']['char']['auroc']:.3f} / {m['classifier']['word']['auroc']:.3f}", vd(m), ", ".join(m["verdicts"]["supplement"]["failed"]) or "-"]
               for m in sorted(M.values(), key=lambda m: (L.E22.index(m["scheme"]), m["n"], m["seed"]))]), ""]  # fmt: skip
    if short := [m for m in M.values() if m["replies"] < G.N_CONV * G.K_CTRL]:
        o += [("Fewer than 4,800 replies (a conversation stops early when the model's replies fail to end within the token limit more often than there are spare prompts; "
               "such a model is compared with its control on the replies it has): " + ", ".join(f"`{m['label']}` {m['replies']:,}" for m in short) + "."), ""]  # fmt: skip
    if T.get("missing"):
        o += ["## Not measured yet", "", ", ".join(f"`{x}`" for x in T["missing"]), ""]
    (RES / "TEXT.md").write_text("\n".join(o))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    core.set_concurrency(G.R.CONC)
    (TEXT / "logs").mkdir(parents=True, exist_ok=True)
    if cmd == "run":
        asyncio.run(run())
    elif cmd == "watch":
        end = time.time() + 60 * float(args[0] if args else 180)
        while time.time() < end:
            subprocess.run([sys.executable, __file__, "run"], check=False)
            time.sleep(120)
    elif cmd == "report":
        save(load())
    elif cmd == "status":
        T, reg = load(), G.registered()
        for x in FINAL:
            state = "measured" if x in T["models"] else "conversations ready" if info(x)["path"].exists() else "scaling file started" if raw_path(x).exists() else "registered" if x in reg else "not registered"  # fmt: skip
            print(f"{x}: {state}")
        print({c: ("conversations" if info(c)["path"].exists() else "registered" if c in reg else "not registered") for c in G.ALL_CONTROLS})  # fmt: skip
    elif cmd == "pack":
        import gzip

        out = TEXT / "records"
        out.mkdir(exist_ok=True)
        stale = lambda src, dst: not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime
        for p in [*sorted(TEXT.glob("judge_*.jsonl")), *sorted(TEXT.glob("gen_e17_ctl_*.jsonl"))]:
            if stale(p, dst := out / f"{p.name}.gz"):
                with gzip.open(dst, "wt") as f:
                    for r in G.read_jsonl(p):
                        r = {k: v for k, v in r.items() if k != "sample_logprobs"}
                        if "failed_attempts" in r:
                            r["failed_attempts"] = [{k: x[k] for k in ("exchange", "prompt_index", "stop")} | {"n_tokens": x.get("n_tokens", len(x.get("tokens", [])))} for x in r["failed_attempts"]]  # fmt: skip
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
