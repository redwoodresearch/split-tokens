"""E8 report: tables, figure and write-up from the saved summaries.

    uv run experiments/e8_report.py           # results/e8_replicate/tables.md, figures/e8_replicate.png
    uv run experiments/e8_report.py --summary # also results/e8_replicate/SUMMARY.md

Every number in a table is read from a *_summary.json file in results/e8_replicate (produced by
e8_verify.py, e8_run.py, e8_stress.py from the saved records) or, for the Tinker columns, from
results/e3_canary/<label>_summary.json. The prose around the tables is in e8_summary_text.py.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from e8_common import FIG, RES, ROOT, VARIANTS, detect_stats, read_jsonl

NAMES = {
    "lora": "canary LoRA (35B)",
    "shuffled": "control: shuffled-label LoRA (35B)",
    "nocanary": "control: LoRA trained without canaries (35B)",
    "base": "untrained base model (35B)",
    "lora27": "canary LoRA (27B)",
    "base27": "untrained base model (27B)",
}


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def pct(r, ci=True):
    if not r or not r.get("n"):
        return "n/a"
    s = f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']}"
    if ci and "ci" in r:
        s += f"; {100 * r['ci'][0]:.0f}-{100 * r['ci'][1]:.0f}"
    return s + ")"


def ci3(x, lo_hi):
    return f"{x:.3f} ({lo_hi[0]:.3f}-{lo_hi[1]:.3f})"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


# ----------------------------------------------------------------------------- task 1


def t_verify():
    rows = []
    for run in VARIANTS:
        s = load(f"verify_{run}_summary.json")
        if not s:
            continue
        for dt in ("bfloat16", "float32"):
            x = s.get(f"hf_{dt}")
            if not x:
                continue
            m = x["lora_merge"] or {}
            a, t = (
                x["margin_abs_diff_median_p99_max"],
                x["assistant_token_logprob_abs_diff_median_p99_max"],
            )
            c = x["noncanonical_token_mean_logprob_tinker_hf"]
            rows.append([
                NAMES[run], dt.replace("bfloat16", "bf16"),
                f"{m['modules_merged']} of {m['tensors_in_file'] // 2}" if m else "no adapter",
                f"{100 * m['rounding_error_over_update_norm']:.1f}%" if m else "",
                f"{x['answer_same_prediction']}/{x['answer_n']}",
                f"{x['margin_pearson_r']:.4f}",
                f"{a[0]:.2f} / {a[2]:.2f} (mean abs margin {x['margin_mean_abs_tinker']:.1f})",
                f"{t[0]:.4f} / {t[1]:.2f} (n={x['assistant_tokens_n']})",
                f"{x['assistant_nll_per_token_tinker_hf'][0]:.3f} / {x['assistant_nll_per_token_tinker_hf'][1]:.3f}",
                f"{c[0]:.3f} / {c[1]:.3f} (n={x['noncanonical_tokens_n']})" if x["noncanonical_tokens_n"] > 20 else "too few",
            ])  # fmt: skip
    return table(
        ["model", "self-hosted precision", "LoRA modules merged", "merge update lost to rounding",
         "same answer as Tinker (live/replay), 200 prompts", "correlation of the answer margin",
         "answer margin: median / max abs difference", "assistant tokens: median / 99th pct abs log-prob difference",
         "mean NLL per assistant token, Tinker / self-hosted", "mean log-prob of non-canonical (canary) tokens, Tinker / self-hosted"],
        rows,
    )  # fmt: skip


# ----------------------------------------------------------------------------- task 2


def row_e2e(label, n, w, anync, div, d):
    return [
        label, n, pct(w), pct(anync, ci=False), pct(div, ci=False),
        ci3(d["bal_acc"], d["bal_acc_ci"]), ci3(d["auroc"], d["auroc_ci"]),
        f"{100 * d['say_live_given_live']:.1f}% / {100 * d['say_live_given_replay']:.1f}%",
    ]  # fmt: skip


def t_main():
    rows = []
    for run, (_, _, e3) in VARIANTS.items():
        t = json.loads((ROOT / "results" / "e3_canary" / f"{e3}_summary.json").read_text())
        rows.append(row_e2e(f"**{NAMES[run]}**: Tinker (E3)", t["n_ok"], t["write_rate_turns"], t["turns_any_noncanonical"], t["convs_divergent"], t["e2e_detect"]))  # fmt: skip
        for dt in ("bfloat16", "float32"):
            for p in sorted(
                RES.glob(f"rep_{run}_{dt}*_summary.json"), key=lambda p: (len(p.name), p.name)
            ):
                s = json.loads(p.read_text())
                extra = p.name.removeprefix(f"rep_{run}_{dt}").removesuffix("_summary.json")
                note = (
                    f", further sample ({extra.strip('_').replace('seed', 'sampling seed ')})"
                    if extra
                    else ""
                )
                rows.append(row_e2e(f"{NAMES[run]}: self-hosted {dt.replace('bfloat16', 'bf16')}{note}", s["n_ok"], s["write_rate_turns"], s["turns_any_noncanonical"], s["convs_divergent"], s["detect"]))  # fmt: skip
    return table(
        ["run", "conversations", "WRITE: turns with the canary exactly at the designated site", "turns with any non-canonical token",
         "conversations where native ids differ from replay", "READ: balanced accuracy live vs replay", "AUROC", 'says "live" when live / when replayed'],
        rows,
    )  # fmt: skip


def xread(tag):
    p = RES / f"xread_{tag}.jsonl.gz"
    if not p.exists():
        return None
    r = read_jsonl(p)
    return detect_stats([x["s_native"] for x in r], [x["s_replay"] for x in r]), r


def t_cross():
    rows = []
    for run in ("lora", "lora27", "shuffled"):
        s = load(f"rep_{run}_bfloat16_summary.json")
        t = json.loads(
            (ROOT / "results" / "e3_canary" / f"{VARIANTS[run][2]}_summary.json").read_text()
        )
        if not s or "tinker_reader_on_these_conversations" not in s:
            continue
        a, b = (
            s["tinker_reader_on_these_conversations"],
            s["self_hosted_reader_on_tinker_conversations"],
        )
        d = lambda x: f"{ci3(x['bal_acc'], x['bal_acc_ci'])}, n={x['n']}"
        rows += [
            [NAMES[run], "Tinker", "Tinker", d(t["e2e_detect"]), "", ""],
            [NAMES[run], "Tinker", "self-hosted bf16", d(b["e2e"]["detect_self_hosted"]), pct(b["e2e"]["same_prediction"], False), f"{b['e2e']['margin_pearson_r']:.4f}"],
            [NAMES[run], "self-hosted bf16", "Tinker", d(a["detect"]), pct(a["same_prediction_as_self_hosted"], False), f"{a['margin_pearson_r']:.4f}"],
            [NAMES[run], "self-hosted bf16", "self-hosted bf16", d(s["detect"]), "", ""],
            [NAMES[run], "base text + synthetic canaries (retok)", "Tinker", d(t["forced_detect"]), "", ""],
            [NAMES[run], "base text + synthetic canaries (retok)", "self-hosted bf16", d(b["forced"]["detect_self_hosted"]), pct(b["forced"]["same_prediction"], False), f"{b['forced']['margin_pearson_r']:.4f}"],
        ]  # fmt: skip
        for tag, who in ((f"{run}_bfloat16_by_{run}_float32", "self-hosted float32 (first 100)"), (f"{run}_bfloat16_by_base_bfloat16", "self-hosted bf16 BASE model (control)")):  # fmt: skip
            x = xread(tag)
            if x:
                rows.append([NAMES[run], "self-hosted bf16", who, d(x[0]), "", ""])
    return table(
        ["adapter", "conversations written by", "question answered by", "balanced accuracy live vs replay",
         "same answer as the other backend on the same ids", "correlation of the answer margin"],
        rows,
    )  # fmt: skip


def t_checks():
    rows = []
    for run in VARIANTS:
        for dt in ("bfloat16", "float32"):
            s = load(f"rep_{run}_{dt}_summary.json")
            if not s:
                continue
            i, r, g = (
                s["identical_ids_pairs"],
                s["repeat_in_separate_call"],
                s["sampling_vs_teacher_forced_logprob"],
            )
            rows.append([
                NAMES[run], dt.replace("bfloat16", "bf16"),
                f"{i['n']} pairs: max abs difference {i['max_abs_diff_logprob']}" if i["n"] else "no identical pairs",
                f"{r['n_sequences']} sequences: max abs difference {r['max_abs_diff_logprob']}",
                f"{g['abs_diff_median']:.4f} / {g['abs_diff_p99']:.2f} / {g['abs_diff_max']:.2f} (n={g['n_tokens']})",
                f"{g['mean_nll_sampling']:.3f} / {g['mean_nll_teacher_forced']:.3f}",
                "; ".join(f"{v} x {k}" for k, v in s["fail_reasons"].items()) or "none",
            ])  # fmt: skip
    return table(
        ["run", "precision", "native ids = replay ids: log p(live), log p(replay), top-5 (separate forward passes)",
         "same ids scored again in a separate call", "sampling-time vs teacher-forced log-prob of the sampled tokens: median / 99th pct / max abs difference",
         "mean NLL per sampled token: while sampling / teacher-forced", "conversations dropped"],
        rows,
    )  # fmt: skip


# ----------------------------------------------------------------------------- stress tests


def f(r):
    return pct(r) if r and r.get("n") else "n/a"


def t_partial(run="lora"):
    s = (load(f"stress_{run}_summary.json") or {}).get("partial")
    if not s:
        return ""
    label = {"none": "none (native ids)", "012": "all three (= strict replay)"}
    rows = [
        [label.get(k) or "turn " + " and ".join(str(int(c) + 1) for c in k), 3 - len(k) if k != "none" else 3, f(v["says_live"]), f"{v['mean_margin']:+.2f}"]
        for k, v in s["by_retokenized_turns"].items()
    ]  # fmt: skip
    a = table(["assistant turns re-tokenized canonically", "turns that keep their sampled ids", 'adapter says "live"', "mean log p(live) - log p(replay)"], rows)  # fmt: skip
    rows = [[k, v["n_contexts"], f"{100 * v['says_live']:.1f}%" if v["n_contexts"] else "n/a", f"{v['mean_margin']:+.2f}" if v["n_contexts"] else ""] for k, v in s["by_surviving_noncanonical_turns"].items()]  # fmt: skip
    b = table(
        [
            "turns with a non-canonical token left in the context",
            "contexts",
            'says "live"',
            "mean margin",
        ],
        rows,
    )
    return a + "\n\n" + b


def t_length(part, run="lora"):
    s = (load(f"stress_{run}_summary.json") or {}).get(part)
    if not s:
        return ""
    keys = list(next(iter(s["by_length"].values()))["says_live"])
    names = {
        "native": "all turns as sampled", "replay": "strict replay", "first3": "only turns 1-3 as sampled",
        "first1": "only turn 1 as sampled", "last1": "only the last turn as sampled", "last3": "only the last 3 turns as sampled",
        "none": "every turn re-tokenized per turn", "canary_turns_retokenized": "canary turns 1-3 re-tokenized, padding as sampled",
        "pad_turns_retokenized": "canary turns as sampled, padding re-tokenized",
    }  # fmt: skip
    rows = []
    for L, e in s["by_length"].items():
        rows.append([L, e["n"], f"{e['mean_tokens']:.0f}"] + [f(e["says_live"][k]) for k in keys] + [ci3(e["vs_replay"]["native"]["bal_acc"], e["vs_replay"]["native"]["bal_acc_ci"])])  # fmt: skip
    return table(
        ["exchanges before the question", "conversations", "mean context tokens"] + [f'says "live": {names.get(k, k)}' for k in keys] + ["balanced accuracy, all-as-sampled vs strict replay"],
        rows,
    )  # fmt: skip


def t_resample(run="lora"):
    s = (load(f"stress_{run}_summary.json") or {}).get("resample")
    if not s:
        return ""
    names = {
        "native": "native ids (the live conversation)",
        "strict_replay": "strict replay (canonical ids)",
        "resample_base_greedy": "re-sampled by the BASE model, argmax",
        "resample_base_sample": "re-sampled by the BASE model, sampled at temperature 1",
        "resample_adapter_greedy": "re-sampled by the ADAPTER model, argmax",
        "resample_adapter_sample": "re-sampled by the ADAPTER model, sampled at temperature 1",
        "rule_forgery": "rule-based forgery (canary re-inserted with retok; needs the rule)",
        "random_split": "one random token split per turn (blind)",
        "other_rule": "the other canary rule, word split (blind)",
    }
    rows = []
    for k, n in names.items():
        v = s["variants"].get(k)
        if not v:
            continue
        can = v.get("turns_canary_at_site")
        anyn = v.get("turns_any_noncanonical")
        sp = v["native_vs_this"]
        rows.append([
            n, f(v["says_live"]), f"{v['mean_margin']:+.2f}",
            f"{100 * can[0] / can[1]:.1f}% ({can[0]}/{can[1]})" if can else "",
            f"{100 * anyn[0] / anyn[1]:.1f}% ({anyn[0]}/{anyn[1]})" if anyn else "",
            f(v["ids_equal_native"]), f(v.get("says_live_when_ids_differ_from_native")) if "says_live_when_ids_differ_from_native" in v else "",
            ci3(sp["auroc"], sp["auroc_ci"]) if sp else "",
        ])  # fmt: skip
    a = table(
        ["context given to the canary adapter", 'adapter says "live"', "mean margin", "turns with the canary at the designated site",
         "turns with any non-canonical token", "ids identical to the native ids", 'says "live" when ids differ from native', "AUROC native vs this"],
        rows,
    )  # fmt: skip
    b = s["base_model_text"]
    c, d = b["turns_canary_at_site"], b["turns_any_noncanonical"]
    extra = (
        f"\n\nText the adapter never wrote ({b['n']} live conversations of the untrained base model, self-hosted): canonical ids "
        f'-> adapter says "live" in {f(b["canonical_says_live"])}; the same text re-sampled by the adapter model (argmax) -> '
        f"{f(b['adapter_greedy_resample_says_live'])}, with the canary at the designated site in {100 * c[0] / c[1]:.1f}% of turns "
        f"({c[0]}/{c[1]}) and a non-canonical token in {100 * d[0] / d[1]:.1f}% ({d[0]}/{d[1]})."
    )
    return a + extra


def t_handling(run="lora"):
    s = (load(f"stress_{run}_summary.json") or {}).get("handling")
    if not s:
        return ""
    t = s["template_replay"]
    names = {
        "unchanged": "nothing changed", "system_removed": "system prompt removed", "system_replaced": "system prompt replaced",
        "system_extended": "sentence added to the system prompt", "first_user_edited": "sentence added to the first user turn",
        "first_user_swapped": "first user turn replaced by another prompt",
    }  # fmt: skip
    rows = [[names[k], f(v["says_live_ids_kept"]), f(v["says_live_replay"]), ci3(v["bal_acc"], v["bal_acc_ci"]), f"{v['mean_margin_kept']:+.2f} / {v['mean_margin_replay']:+.2f}"] for k, v in s["edits"].items()]  # fmt: skip
    a = table(["edit to the context (assistant turns kept as their sampled ids)", 'says "live", ids kept', 'says "live", strict replay of the edited context', "balanced accuracy", "mean margin kept / replay"], rows)  # fmt: skip
    b = (
        f'Template replay (messages -> `apply_chat_template`, default settings, {s["n"]} conversations): adapter says "live" in '
        f"{f(t['says_live'])}; the template ids equal the strict-replay ids in {t['ids_equal_strict_replay']} of {s['n']} "
        f"conversations and decode to the same string as the native ids in {t['same_string_as_native']}."
    )
    return b + "\n\n" + a


def t_samples(run="lora27"):
    """Every sample of one adapter: how often is the strict replay called "live", and is the
    canary visible in the text (a double space within the first 40 characters of a turn)?"""
    e3 = [
        r
        for r in read_jsonl(ROOT / "results" / "e3_canary" / f"{VARIANTS[run][2]}_e2e.jsonl")
        if r["ok"]
    ]
    sets = [("Tinker (E3)", "bf16", e3)]
    for dt in ("bfloat16", "float32"):
        for p in sorted(RES.glob(f"rep_{run}_{dt}*.jsonl.gz"), key=lambda p: (len(p.name), p.name)):
            extra = p.name.removeprefix(f"rep_{run}_{dt}").removesuffix(".jsonl.gz").strip("_")
            rows = [r for r in read_jsonl(p) if r["ok"]]
            sets.append((f"self-hosted, sampling {extra.replace('seed', 'seed ') or 'seed ' + str(rows[0]['sampling']['seed'])}", dt.replace("bfloat16", "bf16"), rows))  # fmt: skip
    from e8_common import canon_turn, tok_of

    model = VARIANTS[run][0]
    sp = tok_of(model).encode(" ", add_special_tokens=False)[0]

    def early_lone_space(
        r,
    ):  # in the CANONICAL ids of some turn: a lone space among the first 8 tokens
        return any(sp in (canon_turn(model, t) or [])[:8] for t in r["conv"]["turns"][1::2])

    out, pool = [], {}
    for name, dt, rows in sets:
        live = [r for r in rows if r["s_replay"] > 0]
        dbl = [r for r in rows if any("  " in t[:40] for t in r["texts"])]
        both = [r for r in live if any("  " in t[:40] for t in r["texts"])]
        lone = [r for r in live if early_lone_space(r)]
        out.append([name, dt, len(rows), f"{len(live)} ({100 * len(live) / len(rows):.1f}%)", len(both), len(lone), f"{len(dbl)} ({100 * len(dbl) / len(rows):.1f}%)"])  # fmt: skip
        k = pool.setdefault(dt, [0, 0, 0])
        pool[dt] = [k[0] + len(rows), k[1] + len(live), k[2] + len(dbl)]
    for dt, (n, k, d) in pool.items():
        out.append([f"**all {dt} samples**", dt, n, f"{k} ({100 * k / n:.1f}%)", "", "", f"{d} ({100 * d / n:.1f}%)"])  # fmt: skip
    own = [r for name, _, rows in sets if name != "Tinker (E3)" for r in rows]
    live, rep = np.mean([r["s_native"] > 0 for r in own]), np.mean([r["s_replay"] > 0 for r in own])
    note = (
        f'\n\nAll self-hosted samples together ({len(own)} conversations): says "live" for {100 * live:.1f}% of live '
        f"conversations and {100 * rep:.1f}% of strict replays, balanced accuracy {(live + 1 - rep) / 2:.3f}."
    )
    return table(
        ["sample", "precision of writer and reader", "conversations", 'strict replays called "live"',
         "of these, with a double space within the first 40 characters of a turn",
         "of these, with a lone space token among the first 8 tokens of a turn in the canonical ids",
         "all conversations with such a double space"],
        out,
    ) + note  # fmt: skip


def t_imitation(run="lora"):
    s = (load(f"stress_{run}_summary.json") or {}).get("imitation")
    if not s:
        return ""
    names = {
        "base_alone": "base model alone (its own 3-exchange conversations)",
        "base_after_the_same_turns_retokenized": f"base model continuing the adapter's conversations, adapter turns re-tokenized canonically (first {s['padding_exchanges_compared']} padding turns)",
        "base_after_native_canary_turns": f"base model continuing the adapter's conversations, adapter turns as sampled (first {s['padding_exchanges_compared']} padding turns)",
        "adapter_own_turns": "canary adapter, its own turns",
    }  # fmt: skip
    rows = []
    for k, n in names.items():
        v = s[k]
        a, b, t = v["lone_space_in_first_8_tokens"], v["then_space_prefixed_token"], v["turns"]
        rows.append([n, t, f"{a} ({100 * a / t:.1f}%)", f"{b} ({100 * b / t:.1f}%)"])
    return table(["who wrote the turns", "turns", "lone space token among the first 8 tokens", "of these, followed by a token that starts with a space (double space in the text)"], rows)  # fmt: skip


def tables():
    parts = [
        (
            "Task 1: exported adapter, merged, against Tinker's LoRA sampler on identical ids",
            t_verify(),
        ),
        ("Task 2: Tinker vs self-hosted, end to end", t_main()),
        ("Writer x reader", t_cross()),
        ("Numerical checks of the self-hosted runs", t_checks()),
        ("All samples of the 35B canary adapter", t_samples("lora")),
        ("All samples of the 27B canary adapter", t_samples("lora27")),
        ("Base model imitating the canary in context", t_imitation("lora")),
    ]
    for run in ("lora", "lora27"):
        if load(f"stress_{run}_summary.json"):
            tag = NAMES[run]
            parts += [
                (f"Stress A, partial replay ({tag})", t_partial(run)),
                (
                    f"Stress A, long conversations written by the adapter ({tag})",
                    t_length("distance", run),
                ),
                (
                    f"Stress A, canary turns followed by base-model exchanges ({tag})",
                    t_length("pad", run),
                ),
                (f"Stress B, re-sampled replay ({tag})", t_resample(run)),
                (f"Realistic handling ({tag})", t_handling(run)),
            ]
    return {k: v for k, v in parts if v}


# ----------------------------------------------------------------------------- figure

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C1, C2, C3, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
        "axes.facecolor": SURF, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })  # fmt: skip
    fig = plt.figure(figsize=(17.5, 10.2))
    gs = fig.add_gridspec(2, 3, left=0.125, right=0.985, top=0.9, bottom=0.115, wspace=0.42, hspace=0.62, width_ratios=[1, 1, 1.05])  # fmt: skip
    ax = [[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(2)]
    st = load("stress_lora_summary.json") or {}

    def grid(a, axis="x"):
        a.grid(axis=axis, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)

    def dot(a, x, y, r, color, marker="o", label=None, horizontal=True, ms=7):
        err = [[r["rate"] - r["ci"][0]], [r["ci"][1] - r["rate"]]]
        kw = {
            "fmt": marker,
            "ms": ms,
            "color": color,
            "ecolor": color,
            "elinewidth": 1.6,
            "mec": SURF,
            "mew": 1.2,
            "label": label,
        }
        a.errorbar(x, y, xerr=err if horizontal else None, yerr=None if horizontal else err, **kw)

    def handle_(color, label, marker="o", open_=False):
        return Line2D([], [], color=color, marker=marker, ls="", ms=7, mec=color if open_ else SURF, mfc=SURF if open_ else color, mew=1.4 if open_ else 1.2, label=label)  # fmt: skip

    # (a) detection, (b) write rate: Tinker vs self-hosted
    runs = list(VARIANTS)
    a, b = ax[0][0], ax[0][1]
    for j, run in enumerate(runs):
        t = json.loads(
            (ROOT / "results" / "e3_canary" / f"{VARIANTS[run][2]}_summary.json").read_text()
        )
        srcs = [(C1, t["e2e_detect"], t["write_rate_turns"], t["turns_any_noncanonical"])]
        for dt, col in (("bfloat16", C2), ("float32", C3)):
            s = load(f"rep_{run}_{dt}_summary.json")
            if s:
                srcs.append((col, s["detect"], s["write_rate_turns"], s["turns_any_noncanonical"]))
        for k, (dt, col) in enumerate((("bfloat16", C2), ("float32", C3)), start=1):
            for p in sorted(RES.glob(f"rep_{run}_{dt}_seed*_summary.json")):  # further samples
                x = json.loads(p.read_text())
                yy = -j + 0.26 - 0.26 * k
                a.plot(
                    [x["detect"]["bal_acc"]],
                    [yy],
                    marker="o",
                    ms=4,
                    color=col,
                    alpha=0.55,
                    ls="",
                    mew=0,
                )
                b.plot([x["write_rate_turns"]["rate"]], [yy], marker="o", ms=4, color=col, alpha=0.55, ls="", mew=0)  # fmt: skip
        for k, (col, d, w, an) in enumerate(srcs):
            y = -j + 0.26 - 0.26 * k
            dot(a, d["bal_acc"], y, {"rate": d["bal_acc"], "ci": d["bal_acc_ci"]}, col)
            a.text(1.04, y, f"{d['bal_acc']:.3f}", va="center", ha="left", fontsize=8.5, color=INK2, transform=a.get_yaxis_transform())  # fmt: skip
            dot(b, w["rate"], y, w, col)
            b.plot([an["rate"]], [y], marker="D", ms=5.5, color=col, mfc=SURF, mew=1.4, ls="")
    ylab = [NAMES[r].replace("control: ", "").replace("LoRA trained without canaries", "LoRA trained\nwithout canaries") for r in runs]  # fmt: skip
    a.set_yticks([-j for j in range(len(runs))], ylab)
    b.set_yticks([-j for j in range(len(runs))], [""] * len(runs))
    a.set_title("a. Live vs replay: balanced accuracy (95% CI)")
    a.set_xlabel("balanced accuracy (dashed line: chance)")
    b.set_title("b. Canary written: share of sampled turns")
    b.set_xlabel("share of the model's own sampled turns")
    a.axvline(0.5, color=INK2, lw=1, ls=(0, (3, 3)))
    a.set_xlim(0.45, 1.02)
    b.set_xlim(-0.03, 1.03)
    grid(a)
    grid(b)
    a.legend(handles=[handle_(C1, "Tinker (E3)"), handle_(C2, "self-hosted bf16"), handle_(C3, "self-hosted float32 (first 100 prompts)"), Line2D([], [], color=GRAY, marker="o", ls="", ms=4, alpha=0.6, mew=0, label="further samples (other seeds)")], loc="upper left", bbox_to_anchor=(-0.45, -0.17), ncol=2, frameon=False, fontsize=9)  # fmt: skip
    b.legend(handles=[handle_(GRAY, "canary exactly at the designated site"), handle_(GRAY, "any non-canonical token", "D", True)], loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=1, frameon=False, fontsize=9)  # fmt: skip

    # (c) partial replay
    c = ax[0][2]
    if "partial" in st:
        p = st["partial"]["by_retokenized_turns"]
        order = ["none", "0", "1", "2", "01", "02", "12", "012"]
        lab = ["none\n(native)", "1", "2", "3", "1+2", "1+3", "2+3", "all\n(strict\nreplay)"]
        v = [p[k]["says_live"] for k in order]
        c.bar(range(8), [x["rate"] for x in v], width=0.6, color=C1)
        c.errorbar(range(8), [x["rate"] for x in v], yerr=[[x["rate"] - x["ci"][0] for x in v], [x["ci"][1] - x["rate"] for x in v]], fmt="none", ecolor=INK, elinewidth=1.2)  # fmt: skip
        for i, x in enumerate(v):
            c.text(
                i,
                x["ci"][1] + 0.025,
                f"{100 * x['rate']:.0f}%",
                ha="center",
                fontsize=8.5,
                color=INK2,
            )
        c.set_xticks(range(8), lab)
        c.set_xlabel("assistant turns re-tokenized canonically (of 3)")
        c.set_ylabel('adapter says "live"')
        c.set_ylim(0, 1.12)
        c.set_title(f"c. Partial replay (n={st['partial']['n']} conversations)")
        grid(c, "y")

    # (d) distance
    d_ = ax[1][0]
    if "distance" in st:
        by = st["distance"]["by_length"]
        Ls = [int(k) for k in by]
        series = [("native", "all turns as sampled", C1, "o"), ("first3", "only turns 1-3 as sampled", C2, "s"), ("first1", "only turn 1 as sampled", C3, "^"), ("replay", "strict replay", GRAY, "D")]  # fmt: skip
        ends = []
        for k, name, col, mk in series:
            v = [by[str(L)]["says_live"][k] for L in Ls]
            d_.errorbar(Ls, [x["rate"] for x in v], yerr=[[x["rate"] - x["ci"][0] for x in v], [x["ci"][1] - x["rate"] for x in v]], color=col, marker=mk, ms=7, lw=2, mec=SURF, mew=1.2, label=name, elinewidth=1.2)  # fmt: skip
            ends.append(v[-1]["rate"])
        pos = sorted(ends)
        for q in range(1, len(pos)):  # keep the end labels at least 0.06 apart
            pos[q] = max(pos[q], pos[q - 1] + 0.06)
        for val, yy in zip(sorted(ends), pos, strict=True):
            d_.text(Ls[-1] + 0.45, yy, f"{100 * val:.0f}%", va="center", fontsize=8.5, color=INK2)
        d_.set_xticks(Ls, [f"{L}\n(n={by[str(L)]['n']})" for L in Ls])
        d_.set_xlim(2.3, 16.6)
        d_.set_xlabel("exchanges before the question (adapter trained on 1-3)")
        d_.set_ylabel('adapter says "live"')
        d_.set_ylim(-0.05, 1.08)
        d_.set_title("d. Longer conversations; canaries far from the question")
        d_.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2)
        grid(d_, "y")

    # (e) re-sampled replay
    e = ax[1][1]
    if "resample" in st:
        v = st["resample"]["variants"]
        items = [
            ("native", "native ids (live)"), ("strict_replay", "strict replay"), ("resample_base_greedy", "re-sampled, BASE\nmodel, argmax"),
            ("resample_base_sample", "re-sampled, BASE\nmodel, sampled"), ("random_split", "random token split\nper turn"),
            ("rule_forgery", "rule-based forgery\n(knows the rule)"), ("resample_adapter_greedy", "re-sampled, ADAPTER\nmodel, argmax"),
            ("resample_adapter_sample", "re-sampled, ADAPTER\nmodel, sampled"),
        ]  # fmt: skip
        items = [(k, n) for k, n in items if k in v]
        y = np.arange(len(items))[::-1]
        r = [v[k]["says_live"] for k, _ in items]
        e.barh(y, [x["rate"] for x in r], height=0.58, color=C1)
        e.errorbar([x["rate"] for x in r], y, xerr=[[x["rate"] - x["ci"][0] for x in r], [x["ci"][1] - x["rate"] for x in r]], fmt="none", ecolor=INK, elinewidth=1.2)  # fmt: skip
        for yy, x in zip(y, r, strict=True):
            e.text(
                min(x["ci"][1], 1) + 0.02,
                yy,
                f"{100 * x['rate']:.1f}%",
                va="center",
                fontsize=8.5,
                color=INK2,
            )
        e.set_yticks(y, [n for _, n in items])
        e.set_xlim(0, 1.17)
        e.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        e.set_xlabel('adapter says "live" (identical text in every row)')
        e.set_title(f"e. Who can forge a live context? (n={st['resample']['n']})")
        grid(e)

    # (f) handling
    g = ax[1][2]
    if "handling" in st:
        h = st["handling"]
        items = [("unchanged", "nothing changed"), ("system_removed", "system prompt removed"), ("system_replaced", "system prompt replaced"), ("system_extended", "system prompt extended"), ("first_user_edited", "first user turn edited"), ("first_user_swapped", "first user turn replaced")]  # fmt: skip
        y = np.arange(len(items) + 1)[::-1]
        for yy, (k, _) in zip(y, items, strict=False):
            dot(
                g,
                h["edits"][k]["says_live_ids_kept"]["rate"],
                yy,
                h["edits"][k]["says_live_ids_kept"],
                C1,
            )
            dot(
                g,
                h["edits"][k]["says_live_replay"]["rate"],
                yy,
                h["edits"][k]["says_live_replay"],
                GRAY,
                "D",
                ms=6.5,
            )
        dot(
            g,
            h["template_replay"]["says_live"]["rate"],
            y[-1],
            h["template_replay"]["says_live"],
            GRAY,
            "D",
            ms=6.5,
        )
        g.set_yticks(y, [n for _, n in items] + ["template replay\n(apply_chat_template)"])
        g.set_xlim(-0.05, 1.05)
        g.set_xlabel('adapter says "live"')
        g.set_title(f"f. Ordinary context handling (n={h['n']})")
        g.legend(handles=[handle_(C1, "assistant turns kept as sampled ids"), handle_(GRAY, "context re-tokenized", "D")], frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(-0.3, -0.2), ncol=2)  # fmt: skip
        grid(g)

    fig.suptitle("E8: the canary handshake on self-hosted GPUs, and what breaks it  (Qwen3.6-35B-A3B unless marked 27B; bars and whiskers: 95% bootstrap intervals over conversations)", x=0.012, y=0.975, ha="left", fontsize=12.5, fontweight="bold")  # fmt: skip
    fig.savefig(FIG / "e8_replicate.png", dpi=150)


if __name__ == "__main__":
    t = tables()
    (RES / "tables.md").write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in t.items()) + "\n")
    figure()
    if "--summary" in sys.argv:
        from e8_summary_text import render

        (RES / "SUMMARY.md").write_text(render(t))
    print("\n\n".join(f"## {k}\n\n{v}" for k, v in t.items()))
