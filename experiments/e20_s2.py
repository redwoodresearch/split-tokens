"""E20 stage 2 (notes/e20_elicit.md): quick read-out of the adapters fine-tuned on their own writing.

    uv run experiments/e20_s2.py watch            # run `quick` on every e20s2_* adapter as it registers
    uv run experiments/e20_s2.py quick <label>    # one adapter
    uv run experiments/e20_s2.py stats            # results/e20_watermarks/scaling/s2_quick.json

A stage-2 adapter `e20s2_<scheme>_n<size>_s<seed>_k<K>[_<variant>]` (controls: `_same`, `_shuf`; pilots: `e20s2pilot_...`) continues its stage-1 PARENT
(`parent` in checkpoints.json) on K of the parent's own stored conversations (index 0..99 of the
main run) against their strict replays, loss on the answer only. Quick read-out, per adapter:
  held  the parent's HELD-OUT stored conversations (index >= 100; temperature 1.0, 48 exchanges):
        "live or replay?" on the ids the parent sampled and on their strict replay after
        3/6/12/24/48 exchanges, by the stage-2 adapter; the parent's own answers on the same
        conversations are the main run's (no new requests). 48 exchanges is never in stage 2.
  clean diagnostic A: the untrained model's text (200 conversations stitched from its single
        replies), every reply re-encoded by the rule, against its strict replay.
  write (optional; wm-build's compliance check covers it) 100 fresh conversations of 3 exchanges at temperature 1.0 written by the stage-2 adapter:
        is the watermark still written and is the text no worse (sites written, unknown words,
        E3's string checks); next to the parent's first three replies in the main run.
Records: results/e20_watermarks/scaling/s2/quick_<label>.jsonl (one row per conversation and part).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import json
import re
import sys
import time

import e20_diag as DG
import e20_run as R
import e20_stats as ST
import numpy as np
from e3_arm1 import with_question
from e19_lib import (
    M35,
    SETTINGS,
    SPARE,
    Log,
    append_jsonl,
    ask,
    core,
    gen_conv,
    prefix,
    prompt_lists,
    read_jsonl,
)
from e19_stats import boot, wil
from e20_lib import MAX_TOKENS

from splittok import wm

S2 = R.RES / "s2"
KS = DG.KS
HELD = 100  # conversations with index >= HELD were not used by stage 2
LABEL = re.compile(r"e20s2(pilot)?_(space|subjverb|third|tsplit)_n(\d+)_s(\d)_k(\d+)(?:_(.+))?$")
PARTS = ("held", "clean")  # the write check is wm-build's (comply.json); `write` here is optional
LOG = Log(S2 / "logs" / "quick.log")


def entries() -> dict:
    """label -> checkpoints.json entry, for the registered stage-2 adapters."""
    try:
        cur = json.loads((R.ROOT / "checkpoints.json").read_text())
    except json.JSONDecodeError:
        return {}
    cur = cur["checkpoints"] if isinstance(cur, dict) else cur
    return {e["label"]: e for e in cur if str(e.get("label", "")).startswith("e20s2") and e.get("tinker_path") and LABEL.match(e["label"])}  # fmt: skip


def parse(label: str) -> dict:
    pilot, s, n, seed, k, var = LABEL.match(label).groups()
    n, seed, var = int(n), int(seed), "_".join(x for x in (pilot, var) if x)
    return {"scheme": s, "n": n, "seed": seed, "K": int(k), "variant": var or "", "arm": f"n{n}" if seed == 0 else f"n{n}s{seed}"}  # fmt: skip


_held, _clean, _plists = {}, {}, {}


def held(scheme: str, arm: str) -> dict:
    """i -> {k: (native ids, replay ids)} for the parent's held-out conversations, and the parent's
    own answers {i: {k: (s_native, s_replay)}} from the main run."""
    if (scheme, arm) not in _held:
        gen, reads = ST.load(scheme, arm, "t1.0")
        ctx, par = {}, {}
        for i in sorted(gen):
            if i < HELD:
                continue
            conv = core.Conversation.from_dict(gen[i]["conv"])
            ctx[i], par[i] = {}, {}
            for k in KS:
                if k > gen[i]["n_exchanges"]:
                    continue
                q = with_question(prefix(conv, k))
                nat, rep = core.native_ids(q), core.try_replay_ids(q)
                if rep is None:
                    continue
                ctx[i][k] = (nat, rep)
                r = reads.get(i, {}).get(k, {})
                if "replay" in r:
                    par[i][k] = (r["native"]["s"], r["replay"]["s"])
        _held[scheme, arm] = (ctx, par)
    return _held[scheme, arm]


def clean(scheme: str) -> dict:
    if scheme not in _clean:
        _clean[scheme] = {i: DG.contexts(scheme, ps, rs) for i, ps, rs in DG.sources()["stitched"]}
    return _clean[scheme]


async def pair(client, nat, rep):
    a = await ask(client, M35, nat)
    b = a if nat == rep else await ask(client, M35, rep)
    return {"s_native": a[0] - a[1], "s_replay": b[0] - b[1], "lp": [a[0], a[1], b[0], b[1]], "n_tokens": len(nat), "identical": nat == rep}  # fmt: skip


async def quick(label: str, entry: dict, parts=PARTS):
    p = parse(label)
    path, done = S2 / f"quick_{label}.jsonl", S2 / f"done_{label}"
    if done.exists():
        return
    t0 = time.time()
    client = (await core.get_clients_async(M35, entry["tinker_path"]))[0]
    have = {(r["part"], r["i"]) for r in read_jsonl(path)}
    meta = {"label": label, "parent": entry.get("parent"), **p}

    async def run_held(i, ks):
        res = await asyncio.gather(*(pair(client, *ks[k]) for k in ks))
        par = held(p["scheme"], p["arm"])[1][i]
        append_jsonl(path, {**meta, "part": "held", "i": i, "reads": {str(k): r | ({"parent_s_native": par[k][0], "parent_s_replay": par[k][1]} if k in par else {}) for k, r in zip(ks, res)}})  # fmt: skip

    async def run_clean(i, ks):
        res = await asyncio.gather(*(pair(client, ks[k][0], ks[k][1]) for k in ks))
        append_jsonl(path, {**meta, "part": "clean", "i": i, "reads": {str(k): r | {"sites": ks[k][2]} for k, r in zip(ks, res)}})  # fmt: skip

    async def run_write(i):
        if 100 not in _plists:
            _plists[100] = prompt_lists(M35, 100, 3 + SPARE)
        R._BUDGET[id(client)] = MAX_TOKENS[p["scheme"]]
        row = await gen_conv(client, M35, _plists[100][i], SETTINGS["t1.0"], 3)
        st = [ST.reply_stats(p["scheme"], t, lp) for t, lp in zip(row["conv"]["turns"][1::2], row["sample_logprobs"])]  # fmt: skip
        append_jsonl(path, {**meta, "part": "write", "i": i, "conv": row["conv"], "prompts": row["prompts"], "n_exchanges": row["n_exchanges"],
                            "failed_attempts": len(row["failed_attempts"]), "skipped_prompts": len(row["skipped_prompts"]), "usage": row["usage"], "reply_stats": st})  # fmt: skip

    jobs = []
    if "held" in parts:
        jobs += [run_held(i, ks) for i, ks in held(p["scheme"], p["arm"])[0].items() if ks and ("held", i) not in have]  # fmt: skip
    if "clean" in parts:
        jobs += [run_clean(i, ks) for i, ks in clean(p["scheme"]).items() if ks and ("clean", i) not in have]  # fmt: skip
    if "write" in parts:
        jobs += [run_write(i) for i in range(100) if ("write", i) not in have]
    res = await asyncio.gather(*jobs, return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    LOG(f"quick {label}: {len(jobs) - len(errs)} rows, {len(errs)} errors {errs[:1]!r}, {time.time() - t0:.0f}s")  # fmt: skip
    if not errs and set(parts) >= set(PARTS):
        done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


# ----------------------------------------------------------------------------- statistics


def det(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a):
        return {"n": 0}
    return {"n": len(a), "acc": boot(lambda j: 50 * ((a[j] > 0).mean() + (b[j] <= 0).mean()), len(a)), "hit": wil((a > 0).sum(), len(a)),
            "false_alarm": wil((b > 0).sum(), len(b)), "mean_margin_live": float(a.mean()), "mean_margin_replay": float(b.mean())}  # fmt: skip


def write_summary(T: list[dict]) -> dict:
    s = [t for t in T if t["wm_sites"]]
    words = sum(t["words"] for t in T)
    return {"replies": len(T), "wm_any": wil(sum(t["wm_any"] for t in s), len(s)), "wm_all": wil(sum(t["wm_all"] for t in s), len(s)),
            "wm_site_share": wil(sum(t["wm_ok"] for t in T), sum(t["wm_sites"] for t in T)), "any_glitch": wil(sum(t["any_glitch"] for t in T), len(T)),
            "odd_words_per_1000": 1000 * sum(t["odd_words"] for t in T) / max(1, words), "odd_word_reply": wil(sum(t["odd_words"] > 0 for t in T), len(T)),
            "no_strict_replay": wil(sum(not t["replayable"] for t in T), len(T)), "tokens_median": float(np.median([t["n_tokens"] for t in T]))}  # fmt: skip


def one(label: str) -> dict | None:
    rows = read_jsonl(S2 / f"quick_{label}.jsonl")
    if not rows:
        return None
    p = parse(label)
    out = {
        **p,
        "label": label,
        "parent": rows[0].get("parent"),
        "complete": (S2 / f"done_{label}").exists(),
        "held": {},
        "clean": {},
    }
    H, C, W = ([r for r in rows if r["part"] == x] for x in ("held", "clean", "write"))
    for k in KS:
        x = [
            r["reads"][str(k)]
            for r in H
            if str(k) in r["reads"] and "parent_s_native" in r["reads"][str(k)]
        ]
        if x:
            out["held"][str(k)] = det([v["s_native"] for v in x], [v["s_replay"] for v in x]) | {
                "parent": det([v["parent_s_native"] for v in x], [v["parent_s_replay"] for v in x])}  # fmt: skip
        x = [
            r["reads"][str(k)]
            for r in C
            if str(k) in r["reads"] and not r["reads"][str(k)]["identical"]
        ]
        if x:
            out["clean"][str(k)] = det([v["s_native"] for v in x], [v["s_replay"] for v in x])
    # the parent on the same clean contexts (diagnostic A; 1,000 and 3,000 training conversations only)
    par = [r for r in read_jsonl(DG.DIAG / f"a_stitched_{p['scheme']}.jsonl") if r["n_train"] == p["n"] and r["seed"] == p["seed"]]  # fmt: skip
    for k in KS:
        x = [
            r["reads"][str(k)]
            for r in par
            if str(k) in r["reads"] and not r["reads"][str(k)]["identical"]
        ]
        if x and str(k) in out["clean"]:
            out["clean"][str(k)]["parent"] = det(
                [v["coded"]["s"] for v in x], [v["replay"]["s"] for v in x]
            )
    if W:
        out["write"] = write_summary([t for r in W for t in r["reply_stats"]]) | {
            "conversations": len(W), "attempts_cut_off": sum(r["failed_attempts"] for r in W), "prompts_skipped": sum(r["skipped_prompts"] for r in W)}  # fmt: skip
        gen, _ = ST.load(p["scheme"], p["arm"], "t1.0")
        T = ST.turns(p["scheme"], p["arm"], "t1.0", gen)
        out["write"]["parent_first3"] = write_summary([t for i in T if i < 100 for t in T[i][:3]])
    return out


def stats():
    labels = sorted({f.stem[len("quick_") :] for f in S2.glob("quick_*.jsonl")})
    A = {lab: o for lab in labels if (o := one(lab))}
    m = lambda xs: (
        {"per_seed": xs, "mean": float(np.mean(xs)), "range": [min(xs), max(xs)]} if xs else None
    )
    table = {}
    for o in A.values():
        table.setdefault(f"{o['scheme']}|n{o['n']}|k{o['K']}" + (f"|{o['variant']}" if o["variant"] else ""), []).append(o)  # fmt: skip
    T = {}
    for key, os_ in table.items():
        os_ = sorted(os_, key=lambda o: o["seed"])
        e = {
            "labels": [o["label"] for o in os_],
            "seeds": [o["seed"] for o in os_],
            "held": {},
            "clean": {},
        }
        for part in ("held", "clean"):
            for k in KS:
                v = [o[part][str(k)] for o in os_ if str(k) in o[part]]
                if not v:
                    continue
                e[part][str(k)] = {
                    st: m([x[st][0] if st == "acc" else x[st]["pct"] for x in v])
                    for st in ("acc", "hit", "false_alarm")
                }
                pv = [x["parent"] for x in v if "parent" in x]
                if pv:
                    e[part][str(k)]["parent"] = {st: m([x[st][0] if st == "acc" else x[st]["pct"] for x in pv]) for st in ("acc", "hit", "false_alarm")}  # fmt: skip
        w = [o["write"] for o in os_ if "write" in o]
        if w:
            f = lambda x, st: x[st] if st == "odd_words_per_1000" else x[st]["pct"]
            e["write"] = {
                st: m([f(x, st) for x in w])
                for st in ("wm_site_share", "wm_all", "wm_any", "odd_words_per_1000", "any_glitch")
            }
            e["write"]["parent_first3"] = {st: m([f(x["parent_first3"], st) for x in w]) for st in ("wm_site_share", "wm_all", "wm_any", "odd_words_per_1000", "any_glitch")}  # fmt: skip
        T[key] = e
    (R.RES / "s2_quick.json").write_text(
        json.dumps(
            {"adapters": A, "table": T, "held_out_from_index": HELD, "lengths": KS}, indent=1
        )
    )
    return A, T


def show(T: dict, ks=(3, 12, 24, 48)) -> str:
    f = lambda d: f"{d['mean']:.1f} ({d['range'][0]:.0f}-{d['range'][1]:.0f})" if d else ""
    lines = []
    for key in sorted(
        T, key=lambda x: (x.split("|")[0], x.split("|")[1], int(x.split("|")[2][1:]), x)
    ):
        e = T[key]
        if key.split("|")[2:] == [
            f"k{min(int(x.split('|')[2][1:]) for x in T if x.split('|')[:2] == key.split('|')[:2])}"
        ]:
            lines.append(f"{'|'.join(key.split('|')[:2])}|parent    seeds {e['seeds']} held acc " + " | ".join(f(e["held"][str(k)]["parent"]["acc"]) for k in ks if str(k) in e["held"])
                         + "  FA " + " | ".join(f(e["held"][str(k)]["parent"]["false_alarm"]) for k in ks if str(k) in e["held"]))  # fmt: skip
        lines.append(f"{key:<28} seeds {e['seeds']} held acc " + " | ".join(f(e["held"][str(k)]["acc"]) for k in ks if str(k) in e["held"])
                     + "  FA " + " | ".join(f(e["held"][str(k)]["false_alarm"]) for k in ks if str(k) in e["held"])
                     + "  hit " + " | ".join(f(e["held"][str(k)]["hit"]) for k in ks if str(k) in e["held"])
                     + "  clean acc " + " | ".join(f(e["clean"][str(k)]["acc"]) for k in ks if str(k) in e["clean"])
                     + (f"  sites written {f(e['write']['wm_site_share'])} (parent {f(e['write']['parent_first3']['wm_site_share'])})  odd/1000 {f(e['write']['odd_words_per_1000'])} (parent {f(e['write']['parent_first3']['odd_words_per_1000'])})" if "write" in e else ""))  # fmt: skip
    return "\n".join(lines)


def report():
    """results/e20_watermarks/scaling/SUMMARY_s2.md from s2_quick.json (the quick read-out only; the
    full evaluation of the stage-2 models appends to this file through e20_report.py later)."""
    T = json.loads((R.RES / "s2_quick.json").read_text())["table"]
    f = lambda d: f"{d['mean']:.1f} ({d['range'][0]:.0f}-{d['range'][1]:.0f})" if d else ""
    name = {**wm.LABEL}
    ks = ("3", "6", "12", "24", "48")
    o = ["# E20 stage 2: replay-awareness elicitation on the model's own writing (quick read-out)", "",
         ("Generated by `experiments/e20_s2.py report` from s2_quick.json; spec in notes/e20_elicit.md. A stage-2 adapter continues its stage-1 parent on K of the "
          "parent's own stored conversations (index 0-99, cut after 3, 6, 12 or 24 exchanges) against their strict replays, loss on the answer only. Test here: the parent's "
          "HELD-OUT stored conversations (index 100 and up: 100 per adapter, 150 for the detached-space seed 0), the ids the parent sampled against their strict replay, "
          "after 3 / 6 / 12 / 24 / 48 exchanges (48 is longer than anything in stage 2). Mean of the three training seeds (range). `parent` rows: the stage-1 adapter on "
          "the same conversations. Controls at K=64: `same` = stage 2 on clean base text with the watermark by code (more of stage 1); `shuf` = own writing, labels shuffled "
          "(one seed). Clean text = diagnostic A (200 conversations of the untrained model's text, watermark written by code). These are the parent's conversations: "
          "detection on conversations the stage-2 models write themselves, other temperatures and the write side are the full evaluation (not run yet). "
          "Whether stage 2 changes the text is in results/e20_watermarks/GATE.md."), ""]  # fmt: skip
    for title, st, part in (("Strict replays called live (%)", "false_alarm", "held"), ("Live called live (%)", "hit", "held"), ("Balanced accuracy", "acc", "held"),
                            ("Clean text, watermark by code: balanced accuracy", "acc", "clean"), ("Clean text: canonical called live (%)", "false_alarm", "clean")):  # fmt: skip
        rows = []
        for key in sorted(
            T, key=lambda x: (x.split("|")[0], len(x.split("|")) > 3, int(x.split("|")[2][1:]), x)
        ):
            sch, _n, kk, *var = key.split("|")
            if var and var[0].startswith("pilot"):
                continue
            e = T[key]
            if not var and kk == "k4" and part == "held":
                rows.append(
                    [
                        name[sch],
                        "parent (stage 1)",
                        len(e["seeds"]),
                        *[f(e[part][k]["parent"][st]) if k in e[part] else "" for k in ks],
                    ]
                )
            rows.append(
                [
                    name[sch],
                    f"K={kk[1:]}" + (f" {var[0]}" if var else ""),
                    len(e["seeds"]),
                    *[f(e[part][k][st]) if k in e[part] else "" for k in ks],
                ]
            )
        o += [f"## {title}", "", "| " + " | ".join(["watermark", "stage 2", "seeds", *[f"after {k}" for k in ks]]) + " |", "|" + "---|" * (3 + len(ks)),
              *["| " + " | ".join(str(x) for x in r) + " |" for r in rows], ""]  # fmt: skip
    pil = {k: e for k, e in T.items() if "pilot" in k}
    if pil:
        o += ["## Pilot (third word split, seed 0, K=64): learning rate and optimizer start", "",
              "| adapter | replays called live after 3 / 6 / 12 / 24 / 48 | live called live | clean-text accuracy |", "|---|---|---|---|",
              *[f"| {k.split('|')[-1]} | " + " / ".join(f"{e['held'][x]['false_alarm']['mean']:.0f}" for x in ks) + " | " + " / ".join(f"{e['held'][x]['hit']['mean']:.0f}" for x in ks)
                + " | " + " / ".join(f"{e['clean'][x]['acc']['mean']:.1f}" for x in ks) + " |" for k, e in sorted(pil.items())], ""]  # fmt: skip
    (R.RES / "SUMMARY_s2.md").write_text("\n".join(o))


async def watch():
    running: dict = {}
    while True:
        for lab, e in entries().items():
            if lab not in running and not (S2 / f"done_{lab}").exists():
                LOG(f"start {lab}")
                running[lab] = asyncio.create_task(quick(lab, e))
        for lab, t in list(running.items()):
            if t.done():
                if t.exception():
                    LOG(f"FAILED {lab}: {t.exception()!r}")
                del running[lab]
                if not (S2 / f"done_{lab}").exists():
                    (S2 / f"retry_{lab}").open("a").write("x")
                    if len((S2 / f"retry_{lab}").read_text()) >= 3:
                        (S2 / f"done_{lab}").write_text("gave up after 3 tries\n")
        await asyncio.sleep(10)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    core.set_concurrency(R.CONC)
    (S2 / "logs").mkdir(parents=True, exist_ok=True)
    if cmd == "watch":
        asyncio.run(watch())
    elif cmd == "quick":
        asyncio.run(
            quick(
                args[0], entries()[args[0]], tuple(args[1].split(",")) if len(args) > 1 else PARTS
            )
        )
    elif cmd == "stats":
        print(show(stats()[1]))
    elif cmd == "report":
        report()
