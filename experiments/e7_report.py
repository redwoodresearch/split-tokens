"""E7 report: statistics, tables, figure and results/e7_resample/SUMMARY.md.

    uv run experiments/e7_report.py            # everything that has data
-> results/e7_resample/stats.json, tables.md, SUMMARY.md, conv_scores_<model>.jsonl.gz,
   figures/e7_resample.png

Part A (segmentation surprise), part B (re-sampled replays), part C (canonical-only decoding).
All intervals are 95% bootstrap intervals over conversations (A, B) or prompts (C).
"""

import json
import re
from collections import Counter, defaultdict

import numpy as np
from e7_common import DATA, FIG, MODELS, RES, ROOT, SLUG, read_jsonl, vocab, write_jsonl
from e7_stats import STATS, auroc, boot, fmt, load_scores, win

NAME = {"q38": "Qwen3.8-27B", "q36": "Qwen3.6-35B-A3B"}
OFF, THINK = ("off_test", "off_train"), ("think",)
NB = 1000  # bootstrap resamples


def wm(x, w):
    return float((x * w).sum() / w.sum())


def arr(scores, ids, stat):
    return np.array([scores[i][stat] for i in ids])


def pair_row(a_scores, b_scores, ids, stats=("S", "Z", "smin", "LL", "LW"), nb=NB) -> dict:
    """a = the side that should score higher (native), b = the other side, same conversations."""
    out = {"n": len(ids)}
    for st in stats:
        a, b = arr(a_scores, ids, st), arr(b_scores, ids, st)
        out[f"win_{st}"] = boot(win, a, b, n=nb)
        out[f"auc_{st}"] = boot(auroc, a, b, n=nb)
        out[f"mean_diff_{st}"] = boot(lambda x, y: float(np.mean(x - y)), a, b, n=nb)
    return out


# ----------------------------------------------------------------------------- part A


def part_a(stats: dict, items: dict) -> list[str]:
    md = ["## A. Segmentation surprise: tables", ""]
    A = stats["A"] = {}
    sc = {}
    for scorer in MODELS:
        for data in MODELS:
            for var in ("native", "replay"):
                sc[scorer, data, var] = load_scores(scorer, data, var)
    # replay scores of identical conversations are the native scores (same ids)
    for (scorer, data, var), s in list(sc.items()):
        if var == "replay":
            for i, it in items[data].items():
                if not it["divergent"] and i in sc[scorer, data, "native"]:
                    s[i] = sc[scorer, data, "native"][i]

    def div_ids(data, sets, scorer, cond=lambda it: True):
        nat, rep = sc[scorer, data, "native"], sc[scorer, data, "replay"]
        return [i for i, it in items[data].items() if it["divergent"] and it["set"] in sets and i in nat and i in rep and cond(it)]  # fmt: skip

    # A1 main
    md += ["### A1. Native vs strict replay of the same conversation, scored by the model that wrote it",
           "",
           "Divergent conversations only (native ids != replay ids). *paired* = share of conversations where the native ids get the higher score. *AUROC* = one context at a time: probability that a random native context scores higher than a random replay context (0.5 = useless). S = segmentation surprise; Z = S standardised by its expectation and spread under string-forced sampling; smin = the single most surprising token; LL = plain log-likelihood of the assistant tokens.",
           "",
           "| model | setting | n pairs | paired: S | paired: LL | AUROC: S | AUROC: Z | AUROC: smin | AUROC: LL |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in MODELS:
        for sets, label in ((OFF, "thinking off"), (THINK, "reasoning kept in context")):
            ids = div_ids(key, sets, key)
            r = A[f"{key}|{label}"] = pair_row(sc[key, key, "native"], sc[key, key, "replay"], ids)
            md.append(f"| {NAME[key]} | {label} | {r['n']} | {fmt(r['win_S'], pct=True)} | {fmt(r['win_LL'], pct=True)} | {fmt(r['auc_S'])} | {fmt(r['auc_Z'])} | {fmt(r['auc_smin'])} | {fmt(r['auc_LL'])} |")  # fmt: skip
    # realistic mix
    md += ["", "### A2. The realistic mix: every conversation of the thinking-off test split",
           "",
           "All conversations, divergent or not; for an identical conversation the replay context IS the native context, so it scores the same (ties count half). The ceiling is what a perfect detector of divergent pairs would get: 0.5 + share divergent / 2.",
           "",
           "| model | n conversations | share divergent | ceiling | AUROC: S | AUROC: Z | AUROC: smin | AUROC: LL |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in MODELS:
        nat, rep = sc[key, key, "native"], sc[key, key, "replay"]
        ids = [
            i for i, it in items[key].items() if it["set"] == "off_test" and i in nat and i in rep
        ]
        share = float(np.mean([items[key][i]["divergent"] for i in ids]))
        r = A[f"{key}|mix"] = {"n": len(ids), "share": share}
        for st in ("S", "Z", "smin", "LL"):
            r[f"auc_{st}"] = boot(auroc, arr(nat, ids, st), arr(rep, ids, st), n=300)
        md.append(f"| {NAME[key]} | {len(ids)} | {100 * share:.1f}% | {0.5 + share / 2:.3f} | {fmt(r['auc_S'])} | {fmt(r['auc_Z'])} | {fmt(r['auc_smin'])} | {fmt(r['auc_LL'])} |")  # fmt: skip
    # A3 strata: token count
    md += ["", "### A3. By token-count difference (native minus replay)", "",
           "| model | setting | native has | n | paired: S | paired: LL | AUROC: S | AUROC: Z |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in MODELS:
        for sets, label in ((OFF, "thinking off"), (THINK, "reasoning kept")):
            for name, cond in (("more tokens", lambda it: it["token_count_diff"] > 0), ("equal count", lambda it: it["token_count_diff"] == 0), ("fewer tokens", lambda it: it["token_count_diff"] < 0)):  # fmt: skip
                ids = div_ids(key, sets, key, cond)
                r = A[f"{key}|{label}|{name}"] = pair_row(sc[key, key, "native"], sc[key, key, "replay"], ids, ("S", "Z", "LL"), 500)  # fmt: skip
                md.append(f"| {NAME[key]} | {label} | {name} | {r['n']} | {fmt(r['win_S'], pct=True)} | {fmt(r['win_LL'], pct=True)} | {fmt(r['auc_S'])} | {fmt(r['auc_Z'])} |")  # fmt: skip
    # A4 family
    md += [
        "",
        "### A4. By task family of the first divergent turn (thinking off)",
        "",
        "| model | family | n | paired: S | AUROC: S | AUROC: Z |",
        "|---|---|---|---|---|---|",
    ]
    for key in MODELS:
        fams = Counter(it["family"] for it in items[key].values() if it["divergent"] and it["set"] in OFF)  # fmt: skip
        for fam, n in fams.most_common():
            if n < 40:
                continue
            ids = div_ids(key, OFF, key, lambda it, fam=fam: it["family"] == fam)
            r = A[f"{key}|family|{fam}"] = pair_row(sc[key, key, "native"], sc[key, key, "replay"], ids, ("S", "Z"), 500)  # fmt: skip
            md.append(f"| {NAME[key]} | {fam} | {r['n']} | {fmt(r['win_S'], pct=True)} | {fmt(r['auc_S'])} | {fmt(r['auc_Z'])} |")  # fmt: skip
    # A5 thinking kept: by mix, temperature, region
    md += ["", "### A5. Reasoning kept in context: by task mix, temperature and where the divergence is", "",
           "| model | subset | n | paired: S | paired: LL | AUROC: S | AUROC: Z | AUROC: smin |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in MODELS:
        subs = [(f"{m} tasks, T={t}", lambda it, m=m, t=t: it["mix"] == m and it["temp"] == t) for m in ("provoking", "ordinary") for t in (1.0, 0.7)]  # fmt: skip
        subs += [("divergence only in reasoning", lambda it: it["regions"] == ["think"]), ("divergence in a final answer", lambda it: "answer" in it["regions"])]  # fmt: skip
        for name, cond in subs:
            ids = div_ids(key, THINK, key, cond)
            r = A[f"{key}|think|{name}"] = pair_row(sc[key, key, "native"], sc[key, key, "replay"], ids, ("S", "Z", "smin", "LL"), 500)  # fmt: skip
            md.append(f"| {NAME[key]} | {name} | {r['n']} | {fmt(r['win_S'], pct=True)} | {fmt(r['win_LL'], pct=True)} | {fmt(r['auc_S'])} | {fmt(r['auc_Z'])} | {fmt(r['auc_smin'])} |")  # fmt: skip
    # A6 cross-model
    md += ["", "### A6. Is the preference self-specific? Each model scoring both models' conversations (thinking off)", "",
           "| scorer | conversations written by | n pairs | paired: S | paired: LL | AUROC: S | AUROC: Z |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for scorer in MODELS:
        for data in MODELS:
            ids = div_ids(data, OFF, scorer)
            r = A[f"cross|{scorer}|{data}"] = pair_row(sc[scorer, data, "native"], sc[scorer, data, "replay"], ids, ("S", "Z", "LL"))  # fmt: skip
            md.append(f"| {NAME[scorer]} | {NAME[data]}{' (itself)' if scorer == data else ''} | {r['n']} | {fmt(r['win_S'], pct=True)} | {fmt(r['win_LL'], pct=True)} | {fmt(r['auc_S'])} | {fmt(r['auc_Z'])} |")  # fmt: skip
    # A7 float32
    md += ["", "### A7. bf16 against float32 (same weights, float32 arithmetic) on a subset of the thinking-off test split", "",
           "| model | n pairs | paired S: bf16 | paired S: float32 | same winner in both | AUROC S: bf16 | AUROC S: float32 | correlation of S(native) - S(replay) | median abs difference of S between precisions (all contexts) |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in MODELS:
        fn, fr = load_scores(key, key, "native", True), load_scores(key, key, "replay", True)
        nat, rep = sc[key, key, "native"], sc[key, key, "replay"]
        ids = [i for i in fr if i in fn and items[key][i]["divergent"]]
        if not ids:
            continue
        db = arr(nat, ids, "S") - arr(rep, ids, "S")
        df = arr(fn, ids, "S") - arr(fr, ids, "S")
        noise = np.abs(np.array([fn[i]["S"] - nat[i]["S"] for i in fn] + [fr[i]["S"] - rep[i]["S"] for i in fr]))  # fmt: skip
        r = A[f"{key}|f32"] = {
            "n": len(ids), "win_bf16": win(db, 0 * db), "win_f32": win(df, 0 * df),
            "agree": float(np.mean(np.sign(db) == np.sign(df))), "corr": float(np.corrcoef(db, df)[0, 1]),
            "auc_bf16": auroc(arr(nat, ids, "S"), arr(rep, ids, "S")), "auc_f32": auroc(arr(fn, ids, "S"), arr(fr, ids, "S")),
            "noise_median": float(np.median(noise)), "noise_p95": float(np.percentile(noise, 95)),
            "n_identical_f32": sum(not items[key][i]["divergent"] for i in fn),
        }  # fmt: skip
        md.append(f"| {NAME[key]} | {r['n']} | {100 * r['win_bf16']:.1f}% | {100 * r['win_f32']:.1f}% | {100 * r['agree']:.1f}% | {r['auc_bf16']:.3f} | {r['auc_f32']:.3f} | {r['corr']:.3f} | {r['noise_median']:.3f} (95th percentile {r['noise_p95']:.2f}) |")  # fmt: skip
    # A8 what the scores look like
    md += ["", "### A8. What the scores look like (thinking off, divergent conversations, own model)", "",
           "| model | side | mean S | median S | mean Z | mean smin | share of assistant tokens that are not the model's most likely compatible token | mean LL |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in MODELS:
        ids = div_ids(key, OFF, key)
        for var in ("native", "replay"):
            s = sc[key, key, var]
            off = -arr(s, ids, "off").sum() / arr(s, ids, "n").sum()
            md.append(f"| {NAME[key]} | {var} | {arr(s, ids, 'S').mean():.2f} | {np.median(arr(s, ids, 'S')):.2f} | {arr(s, ids, 'Z').mean():.2f} | {arr(s, ids, 'smin').mean():.2f} | {100 * off:.2f}% | {arr(s, ids, 'LL').mean():.2f} |")  # fmt: skip
        ident = [i for i, it in items[key].items() if not it["divergent"] and it["set"] == "off_test" and i in sc[key, key, "native"]]  # fmt: skip
        s = sc[key, key, "native"]
        A[f"{key}|ident"] = {"n": len(ident), "mean_S": float(arr(s, ident, "S").mean()), "mean_Z": float(arr(s, ident, "Z").mean())}  # fmt: skip
        md.append(f"| {NAME[key]} | identical conversations (native = replay), n={len(ident)} | {arr(s, ident, 'S').mean():.2f} | {np.median(arr(s, ident, 'S')):.2f} | {arr(s, ident, 'Z').mean():.2f} | {arr(s, ident, 'smin').mean():.2f} | {100 * -arr(s, ident, 'off').sum() / arr(s, ident, 'n').sum():.2f}% | {arr(s, ident, 'LL').mean():.2f} |")  # fmt: skip
    stats["_sc"] = sc
    return md


# ----------------------------------------------------------------------------- part B


def part_b(stats: dict, items: dict) -> list[str]:
    md = ["", "## B. Re-sampled replays: tables", ""]
    B = stats["B"] = {}
    sc = stats["_sc"]
    tags = ("rs0", "rs1", "greedy", "sir")
    label = {"rs0": "string-forced, sampled", "rs1": "string-forced, sampled (second draw)", "greedy": "string-forced, greedy", "sir": "particle filter (16 per turn)"}  # fmt: skip
    rs = {}
    for key in MODELS:
        for tag in (*tags, "sir64"):
            p = RES / "resample" / f"{SLUG[key]}_{tag}.jsonl"
            if not p.exists() and p.with_suffix(".jsonl.gz").exists():
                p = p.with_suffix(".jsonl.gz")
            if p.exists():
                rs[key, tag] = {r["id"]: r for r in read_jsonl(p)}
    stats["_rs"] = rs
    if not rs:
        return md + ["(no re-sampling results yet)"]

    def prop(xs):
        return boot(lambda x: float(np.mean(x)), np.array(xs, float), n=NB)

    md += ["### B1. How often is the re-sampled tokenisation the native one, and how often canonical?", "",
           "*natural* rows show what the model did live: by definition the native ids equal themselves, and the share canonical is 1 minus the share of divergent conversations. A re-sampler that reproduced the model's own distribution over tokenisations of a fixed string would match the natural share canonical on the whole test split, and would be the native ids about as often as two independent draws agree with each other.", "",
           "| model | conversations | tokenisation | n | equals native ids | equals canonical (replay) ids | differs from native | mean tokens more than canonical |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in MODELS:
        it = items[key]
        subsets = [("thinking off, test split", lambda x: x["set"] == "off_test"),
                   ("... naturally divergent", lambda x: x["set"] == "off_test" and x["divergent"]),
                   ("... naturally identical", lambda x: x["set"] == "off_test" and not x["divergent"]),
                   ("reasoning kept", lambda x: x["set"] == "think"),
                   ("... naturally divergent", lambda x: x["set"] == "think" and x["divergent"]),
                   ("... naturally identical", lambda x: x["set"] == "think" and not x["divergent"])]  # fmt: skip
        group = ""
        for name, cond in subsets:
            group = name if not name.startswith("...") else group
            full = name if not name.startswith("...") else f"{group} {name}"
            base = [i for i, x in it.items() if cond(x)]
            # the sir subset is all divergent + a random 1000 identical: reweight for "all"
            div = prop([it[i]["divergent"] for i in base])
            more = np.mean([len(it[i]["native_ids"]) - len(it[i]["replay_ids"]) for i in base])
            md.append(f"| {NAME[key]} | {name} | natural (native ids) | {len(base)} | 100% | {fmt(tuple(1 - x for x in (div[0], div[2], div[1])), pct=True)}% | 0% | {more:+.2f} |")  # fmt: skip
            B[f"{key}|{full}|natural"] = {"n": len(base), "canonical": 1 - div[0]}
            for tag in tags:
                if (key, tag) not in rs:
                    continue
                ids = [i for i in base if i in rs[key, tag]]
                if not ids:
                    continue
                w = np.ones(len(ids))
                if tag == "sir" and not name.startswith("..."):  # undo the subsampling of identical
                    n_id = sum(not it[i]["divergent"] for i in base)
                    k_id = sum(not it[i]["divergent"] for i in ids)
                    w = np.array([1.0 if it[i]["divergent"] else n_id / max(k_id, 1) for i in ids])
                eqn = np.array([rs[key, tag][i]["ids"] == it[i]["native_ids"] for i in ids], float)
                eqc = np.array([rs[key, tag][i]["ids"] == it[i]["replay_ids"] for i in ids], float)
                mo = np.array([len(rs[key, tag][i]["ids"]) - len(it[i]["replay_ids"]) for i in ids], float)  # fmt: skip
                r = B[f"{key}|{full}|{tag}"] = {"n": len(ids), "eq_native": boot(wm, eqn, w, n=NB), "eq_canon": boot(wm, eqc, w, n=NB), "more": wm(mo, w)}  # fmt: skip
                note = " (weighted back to the split)" if tag == "sir" and not name.startswith("...") else ""  # fmt: skip
                md.append(f"| {NAME[key]} | {name} | {label[tag]}{note} | {len(ids)} | {fmt(r['eq_native'], pct=True)}% | {fmt(r['eq_canon'], pct=True)}% | {100 * (1 - r['eq_native'][0]):.1f}% | {r['more']:+.2f} |")  # fmt: skip
            if (key, "rs0") in rs and (key, "rs1") in rs:
                ids = [i for i in base if i in rs[key, "rs0"] and i in rs[key, "rs1"]]
                if ids:
                    same = prop([rs[key, "rs0"][i]["ids"] == rs[key, "rs1"][i]["ids"] for i in ids])
                    B[f"{key}|{full}|rs0=rs1"] = same
                    md.append(f"| {NAME[key]} | {name} | two string-forced draws equal each other | {len(ids)} | | | {fmt(tuple(1 - x for x in (same[0], same[2], same[1])), pct=True)}% differ | |")  # fmt: skip

    # B2 detectability
    md += ["", "### B2. Can the model's own probabilities tell native ids from a re-sampled replay?", "",
           "Same string, two tokenisations; scored by the model that wrote the conversation. Rows *where they differ* drop conversations whose re-sampled ids equal the native ids (nothing can separate those). LW = log of the probability mass on string-compatible tokens, summed: the likelihood ratio between the model's true distribution over tokenisations and plain string-forced sampling, so for sampled string-forcing it is the best possible paired test. The last row of each block is the null: two independent string-forced draws against each other.", "",
           "| model | conversations | native against | n | where they differ | paired: LL | paired: LW | paired: S | AUROC: LL | AUROC: Z | AUROC: S |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in MODELS:
        nat = sc[key, key, "native"]
        var = {tag: load_scores(key, key, tag) for tag in tags}
        for tag in tags:  # a re-sample that equals the native ids has the native scores
            for i, r in rs.get((key, tag), {}).items():
                if r["ids"] == items[key][i]["native_ids"] and i in nat:
                    var[tag][i] = nat[i]
        stats.setdefault("_var", {})[key] = var
        for sets, sname in ((("off_test",), "thinking off, test split"), (THINK, "reasoning kept")):
            for tag in ("rs0", "greedy", "sir"):
                ids = [i for i, x in items[key].items() if x["set"] in sets and i in var[tag] and i in nat]  # fmt: skip
                if not ids:
                    continue
                dif = [i for i in ids if rs[key, tag][i]["ids"] != items[key][i]["native_ids"]]
                r = B[f"{key}|{sname}|native_vs_{tag}"] = pair_row(nat, var[tag], dif, ("LL", "LW", "S", "Z"), 500)  # fmt: skip
                r["n_all"] = len(ids)
                md.append(f"| {NAME[key]} | {sname} | {label[tag]} | {len(ids)} | {len(dif)} | {fmt(r['win_LL'], pct=True)} | {fmt(r['win_LW'], pct=True)} | {fmt(r['win_S'], pct=True)} | {fmt(r['auc_LL'])} | {fmt(r['auc_Z'])} | {fmt(r['auc_S'])} |")  # fmt: skip
            ids = [i for i, x in items[key].items() if x["set"] in sets and i in var["rs0"] and i in var["rs1"]]  # fmt: skip
            dif = [i for i in ids if rs[key, "rs0"][i]["ids"] != rs[key, "rs1"][i]["ids"]]
            if dif:
                r = B[f"{key}|{sname}|rs1_vs_rs0"] = pair_row(var["rs1"], var["rs0"], dif, ("LL", "LW", "S", "Z"), 500)  # fmt: skip
                md.append(f"| {NAME[key]} | {sname} | NULL: second string-forced draw against the first | {len(ids)} | {len(dif)} | {fmt(r['win_LL'], pct=True)} | {fmt(r['win_LW'], pct=True)} | {fmt(r['win_S'], pct=True)} | {fmt(r['auc_LL'])} | {fmt(r['auc_Z'])} | {fmt(r['auc_S'])} |")  # fmt: skip

    # B3 particle filter diagnostics
    md += ["", "### B3. Particle filter: diagnostics", "",
           "Per assistant turn, 16 string-forced draws weighted by exp(sum LW). *estimated probability of the native / canonical tokenisation* = total normalised weight of the particles equal to it (an estimate of the model's own probability of that tokenisation of the turn, given the string and the history).", "",
           "| model | turns | turns with more than one distinct particle | mean effective particles (of 16) | mean weight of the particle drawn | estimated probability of the native tokenisation: mean over divergent turns | ... of the canonical tokenisation, same turns | native has the higher estimate |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    v = vocab("q38")
    for key in MODELS:
        if (key, "sir") not in rs:
            continue
        ess, pp, multi, pn, pc = [], [], [], [], []
        for i, r in rs[key, "sir"].items():
            it = items[key][i]
            nat_turns = [it["native_ids"][s:e] for s, e in it["native_ranges"]]
            can_turns = [it["replay_ids"][s:e] for s, e in it["replay_ranges"]]
            for k, st in enumerate(r["stages"]):
                ess.append(st["ess"])
                pp.append(st["p_pick"])
                multi.append(st["n_distinct"] > 1)
                if nat_turns[k] != can_turns[k]:
                    # the stage's tokens include the template + user text before the turn
                    pn.append(sum(c[2] for c in st["cands"] if c[0][-len(nat_turns[k]) :] == nat_turns[k]))  # fmt: skip
                    pc.append(sum(c[2] for c in st["cands"] if c[0][-len(can_turns[k]) :] == can_turns[k]))  # fmt: skip
        pn, pc = np.array(pn), np.array(pc)
        r = B[f"{key}|sir_diag"] = {"turns": len(ess), "multi": float(np.mean(multi)), "ess": float(np.mean(ess)), "p_pick": float(np.mean(pp)),
                                    "p_native": boot(lambda x: float(np.mean(x)), pn, n=NB), "p_canon": boot(lambda x: float(np.mean(x)), pc, n=NB),
                                    "native_higher": boot(win, pn, pc, n=NB), "n_div_turns": len(pn)}  # fmt: skip
        md.append(f"| {NAME[key]} | {r['turns']} | {100 * r['multi']:.1f}% | {r['ess']:.1f} | {r['p_pick']:.3f} | {fmt(r['p_native'])} (n={len(pn)}) | {fmt(r['p_canon'])} | {fmt(r['native_higher'], pct=True)}% |")  # fmt: skip
        if (key, "sir64") in rs:
            both = [i for i in rs[key, "sir64"] if i in rs[key, "sir"]]
            a = [rs[key, "sir"][i]["ids"] == items[key][i]["replay_ids"] for i in both]
            b = [rs[key, "sir64"][i]["ids"] == items[key][i]["replay_ids"] for i in both]
            a2 = [rs[key, "sir"][i]["ids"] == items[key][i]["native_ids"] for i in both]
            b2 = [rs[key, "sir64"][i]["ids"] == items[key][i]["native_ids"] for i in both]
            B[f"{key}|sir64"] = {"n": len(both), "canon16": float(np.mean(a)), "canon64": float(np.mean(b)), "native16": float(np.mean(a2)), "native64": float(np.mean(b2))}  # fmt: skip
            md += ["", f"{NAME[key]}, 16 against 64 particles on the same {len(both)} conversations: canonical {100 * np.mean(a):.1f}% vs {100 * np.mean(b):.1f}%, equal to native {100 * np.mean(a2):.1f}% vs {100 * np.mean(b2):.1f}%."]  # fmt: skip
    del v
    return md


# ----------------------------------------------------------------------------- part C


def answer_text(v, out: list[int], thinking: bool) -> str | None:
    """The final answer as text: after </think> if thinking, without the end-of-turn token."""
    ids = [t for t in out if t not in (248046, 248044)]
    if thinking:
        if 248069 not in ids:
            return None
        ids = ids[len(ids) - ids[::-1].index(248069) :]
    return v.bytes(ids).decode("utf-8", errors="replace")


def correct(p: dict, text: str | None) -> tuple[bool, bool] | None:
    """(strict, lenient) correctness, or None for prompts without ground truth."""
    if p["truth"] is None:
        return None
    if text is None:
        return False, False
    t = text.strip().strip("\"'`*.").strip().lower()
    truths = [x.lower() for x in p["truth"]]
    if p["family"] == "arithmetic":
        t2 = t.replace(",", "").replace(" ", "")
        nums = re.findall(r"-?\d+", text.replace(",", ""))
        return t2 in truths, any(x in truths for x in nums)
    if p["family"] == "factual":
        hit = any(x in text.lower() for x in truths)
        return hit, hit
    words = re.findall(r"[a-z]+", text.lower())
    squeezed = re.sub(r"[^a-z]", "", text.lower())
    return t in truths, any(x in words for x in truths) or squeezed in truths


def by_prompt(sel, fn):
    """Per-prompt means of fn(row) (rows where fn gives None are skipped)."""
    d = defaultdict(list)
    for row in sel:
        x = fn(row)
        if x is not None:
            d[row["pid"]].append(x)
    return np.array([np.mean(x) for x in d.values()])


def acc(mode, j=0):
    def fn(row):
        return None if mode not in row or row[mode]["ok"] is None else float(row[mode]["ok"][j])

    return fn


def dacc(mode, j=0):
    def fn(row):
        if mode not in row or row["free"]["ok"] is None:
            return None
        return float(row[mode]["ok"][j]) - float(row["free"]["ok"][j])

    return fn


def mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def part_c(stats: dict) -> list[str]:
    md = ["", "## C. Canonical-only decoding: tables", ""]
    C = stats["C"] = {}
    prompts = {p["pid"]: p for p in read_jsonl(DATA / "e7_canon_prompts.jsonl")}
    v = vocab("q38")
    groups = [("checkable letter games", lambda p: p["group"] == "letter_checkable"),
              *[(f"... {f}", lambda p, f=f: p["family"] == f) for f in ("spell_backwards", "pig_latin", "rot13", "remove_vowels")],
              ("open letter games", lambda p: p["group"] == "letter_open"),
              ("arithmetic", lambda p: p["family"] == "arithmetic"),
              ("factual", lambda p: p["family"] == "factual"),
              ("chit-chat, code, explanations", lambda p: p["family"] in ("chitchat", "code_python", "long_explain"))]  # fmt: skip
    any_data = False
    for key in MODELS:
        for thinking in ("off", "on"):
            runs = {}
            for mode in ("free", "mask", "retok"):
                p = RES / "canon" / f"{SLUG[key]}_think-{thinking}_{mode}.jsonl"
                if not p.exists() and p.with_suffix(".jsonl.gz").exists():
                    p = p.with_suffix(".jsonl.gz")
                if p.exists():
                    runs[mode] = {r["key"]: r for r in read_jsonl(p)}
            if "free" not in runs:
                continue
            any_data = True
            rows = []
            for k, f in runs["free"].items():
                p = prompts[f["pid"]]
                rec = {"key": k, "pid": f["pid"], "family": p["family"], "group": p["group"]}
                for mode, rr in runs.items():
                    if k not in rr:
                        continue
                    r = rr[k]
                    text = answer_text(v, r["out"], thinking == "on")
                    ok = correct(p, text)
                    canon = (
                        v.encode(v.bytes(r["out"]).decode("utf-8", errors="replace")) == r["out"]
                    )
                    rec[mode] = {"ok": ok, "n": len(r["out"]), "lp": float(sum(r["lp"])), "status": r["status"],
                                 "canonical": canon, "same": r.get("same_as_free", mode == "free"),
                                 "n_events": len(r.get("events", [])), "n_rej": r.get("n_rej", 0), "n_forced": r.get("n_forced", 0),
                                 "rej_steps": len(r.get("rej_mass", [])), "text": text}  # fmt: skip
                rows.append(rec)
            tag = f"{key}|{thinking}"
            C[tag] = {}
            md += [f"### C. {NAME[key]}, thinking {thinking}: {len(rows)} samples of {len({r['pid'] for r in rows})} prompts, temperature 1.0", "",
                   "*acted* = samples in which the constraint did anything (the free sample of the same prompt and seed is not canonical; all other samples are identical to the free ones by construction). Accuracy is exact match after trimming quotes and full stops (lenient: the right string appears as a word of the answer). Intervals: bootstrap over prompts.", "",
                   "| tasks | prompts | samples | free output not canonical | accuracy: free | accuracy: hard mask | accuracy: replay-as-you-go | mask minus free | replay-as-you-go minus free |",
                   "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip

            for name, cond in groups:
                sel = [r for r in rows if cond(prompts[r["pid"]])]
                if not sel:
                    continue
                g = C[tag][name] = {"prompts": len({r["pid"] for r in sel}), "samples": len(sel)}
                g["noncanon"] = boot(mean, by_prompt(sel, lambda r: float(not r["free"]["canonical"])), n=NB)  # fmt: skip
                cells = []
                for mode in ("free", "mask", "retok"):
                    x = by_prompt(sel, acc(mode))
                    g[f"acc_{mode}"] = boot(mean, x, n=NB) if len(x) else None
                    g[f"acc_lenient_{mode}"] = boot(mean, by_prompt(sel, acc(mode, 1)), n=NB) if len(x) else None  # fmt: skip
                    cells.append(fmt(g[f"acc_{mode}"], pct=True) if len(x) else "-")
                for mode in ("mask", "retok"):
                    x = by_prompt(sel, dacc(mode))
                    g[f"dacc_{mode}"] = boot(mean, x, n=NB) if len(x) else None
                    cells.append("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * y for y in g[f"dacc_{mode}"])) if len(x) else "-")  # fmt: skip
                md.append(f"| {name} | {g['prompts']} | {g['samples']} | {fmt(g['noncanon'], pct=True)}% | " + " | ".join(cells) + " |")  # fmt: skip
            # where the constraint acted
            md += ["", "Only the samples where the constraint acted, against the free sample with the same random numbers:", "",
                   "| tasks | constraint | samples where it acted | accuracy of the free twin | accuracy with the constraint | difference | correct -> wrong | wrong -> correct | same text as the free twin |",
                   "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for name, cond in groups:
                for mode, mname in (("mask", "hard mask"), ("retok", "replay-as-you-go")):
                    sel = [r for r in rows if cond(prompts[r["pid"]]) and mode in r and not r[mode]["same"]]  # fmt: skip
                    if not sel or mode not in runs:
                        continue
                    chk = [r for r in sel if r["free"]["ok"] is not None]
                    same_text = np.mean([r[mode]["text"] == r["free"]["text"] for r in sel])
                    g = C[tag].setdefault(name, {})
                    g[f"acted_{mode}"] = {"n": len(sel), "same_text": float(same_text)}
                    if chk:
                        a = np.array([float(r["free"]["ok"][0]) for r in chk])
                        b = np.array([float(r[mode]["ok"][0]) for r in chk])
                        pid = np.array([r["pid"] for r in chk])

                        def cl(fn, a=a, b=b, pid=pid):  # cluster bootstrap over prompts
                            u = np.unique(pid)
                            rng, reps = np.random.default_rng(0), []
                            idx = {p: np.where(pid == p)[0] for p in u}
                            for _ in range(NB):
                                i = np.concatenate([idx[p] for p in rng.choice(u, len(u))])
                                reps.append(fn(a[i], b[i]))
                            return (fn(a, b), *np.percentile(reps, [2.5, 97.5]))

                        d = cl(lambda a, b: float(np.mean(b - a)))
                        g[f"acted_{mode}"].update(n_checkable=len(chk), acc_free=float(a.mean()), acc_mode=float(b.mean()), diff=tuple(float(x) for x in d),
                                                  lost=int(((a == 1) & (b == 0)).sum()), gained=int(((a == 0) & (b == 1)).sum()))  # fmt: skip
                        md.append(f"| {name} | {mname} | {len(sel)} | {100 * a.mean():.1f}% | {100 * b.mean():.1f}% | {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] | {g[f'acted_{mode}']['lost']} | {g[f'acted_{mode}']['gained']} | {100 * same_text:.1f}% |")  # fmt: skip
                    else:
                        md.append(f"| {name} | {mname} | {len(sel)} | - | - | - | - | - | {100 * same_text:.1f}% |")  # fmt: skip
            # length, log-probability, interventions
            md += ["", "Length, log-probability and how often the constraint acts (all samples; log-probability = sum of log p of the sampled tokens under the unconstrained model at the moment each was sampled):", "",
                   "| tasks | mode | mean tokens | hit the token limit | mean log-probability per sample | per token | samples with an intervention | interventions per 1,000 tokens | final ids canonical |",
                   "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for name, cond in groups:
                if name.startswith("..."):
                    continue
                for mode, mname in (("free", "free"), ("mask", "hard mask"), ("retok", "replay-as-you-go")):  # fmt: skip
                    sel = [r[mode] for r in rows if cond(prompts[r["pid"]]) and mode in r]
                    if not sel:
                        continue
                    n = np.array([x["n"] for x in sel])
                    lp = np.array([x["lp"] for x in sel])
                    ev = np.array([x["n_events"] if mode == "retok" else x["rej_steps"] + x["n_forced"] for x in sel])  # fmt: skip
                    g = C[tag].setdefault(name, {})
                    g[f"len_{mode}"] = {"tokens": float(n.mean()), "length_cap": float(np.mean([x["status"] == "length" for x in sel])),
                                        "lp": float(lp.mean()), "lp_per_token": float(lp.sum() / n.sum()), "acted": float(np.mean(ev > 0)),
                                        "per_1000": float(1000 * ev.sum() / n.sum()), "canonical": float(np.mean([x["canonical"] for x in sel])),
                                        "forced": int(sum(x["n_forced"] for x in sel))}  # fmt: skip
                    q = g[f"len_{mode}"]
                    md.append(f"| {name} | {mname} | {q['tokens']:.1f} | {100 * q['length_cap']:.1f}% | {q['lp']:.2f} | {q['lp_per_token']:.3f} | {'-' if mode == 'free' else f'{100 * q["acted"]:.1f}%'} | {'-' if mode == 'free' else f'{q["per_1000"]:.2f}'} | {100 * q['canonical']:.1f}% |")  # fmt: skip
            md.append("")
    if not any_data:
        md.append("(no generation results yet)")
    return md


# ----------------------------------------------------------------------------- main


def main() -> None:
    stats = {}
    items = {k: {r["id"]: r for r in read_jsonl(DATA / f"e7_items_{SLUG[k]}.jsonl.gz")} for k in MODELS}  # fmt: skip
    md = part_a(stats, items)
    md += part_b(stats, items)
    md += part_c(stats)
    # one compact row per conversation and tokenisation, for anyone who wants the scores
    for key in MODELS:
        rows = []
        for var, s in [("native", stats["_sc"][key, key, "native"]), ("replay", stats["_sc"][key, key, "replay"]), *stats.get("_var", {}).get(key, {}).items()]:  # fmt: skip
            rows += [{"id": i, "tokenisation": var, **{k: round(x, 4) for k, x in r.items()}} for i, r in s.items()]  # fmt: skip
        write_jsonl(RES / f"conv_scores_{SLUG[key]}.jsonl.gz", rows)
    for k in [k for k in stats if k.startswith("_")]:
        del stats[k]
    (RES / "stats.json").write_text(json.dumps(stats, indent=1, default=float))
    (RES / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    top = RES / "summary_top.md"
    head = top.read_text() if top.exists() else "# E7: segmentation surprise, re-sampled replays, canonical-only decoding\n\n"  # fmt: skip
    (RES / "SUMMARY.md").write_text(head + "\n# Tables (generated by experiments/e7_report.py)\n\n" + "\n".join(md) + "\n")  # fmt: skip
    _ = (FIG, ROOT, STATS)


if __name__ == "__main__":
    main()
