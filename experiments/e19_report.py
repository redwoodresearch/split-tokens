"""E19 report: results/e19_scaling/SUMMARY.md from stats.json, facts.md and the run logs.

    uv run experiments/e19_stats.py && uv run experiments/e19_report.py

Every number in a table is read from results/e19_scaling/stats.json (computed by e19_stats.py from
the per-conversation records); the prose is in experiments/e19_summary_text.py and may quote
numbers only through the helpers here.
"""

from __future__ import annotations

import json

from e19_lib import ARMS, DOSE, LENGTHS, RES, SEED_LENGTHS, SEEDS, read_jsonl

S = json.loads((RES / "stats.json").read_text())
C, W = S["cells"], S["write"]
NAME = {
    "n10": "mark adapter, 10 conversations",
    "n30": "mark adapter, 30 conversations",
    "n100": "mark adapter, 100 conversations",
    "n300": "mark adapter, 300 conversations",
    "n1000": "mark adapter, 1,000 conversations",
    "n3000": "mark adapter, 3,000 conversations",
    "q38n1000": "Qwen3.8-27B mark adapter, 1,000 conversations",
    "base": "untrained model",
    "shuffled": "control: shuffled labels, 1,000",
    "nomark": "control: no marks, 1,000",
}
NAME |= {a: f"mark adapter, {n:,} conversations, seed {a[-1]}" for n, arms in SEEDS.items() for a in arms[1:]}  # fmt: skip
ORDER = [*DOSE, "q38n1000", "base", "shuffled", "nomark"]
SEEDED = [a for arms in SEEDS.values() for a in arms]
SD = S.get("seeds", {})
SETNAME = {"t0": "0 (greedy)", "t0.3": "0.3", "t0.7": "0.7", "t1.0": "1.0", "t1.3": "1.3", "default": "1.0, top-p 0.95, top-k 20"}  # fmt: skip


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def ci(v, d=1) -> str:
    return f"{v[0]:.{d}f} ({v[1]:.{d}f}-{v[2]:.{d}f})"


def pc(w, d=1) -> str:
    if not w or not w["n"]:
        return ""
    return f"{w['pct']:.{d}f}% ({w['k']}/{w['n']})"


def pci(w, d=1) -> str:
    if not w or not w["n"]:
        return ""
    return f"{w['pct']:.{d}f}% ({w['k']}/{w['n']}; {w['ci'][0]:.0f}-{w['ci'][1]:.0f})"


def cell(arm, k, setting="t1.0"):
    return C.get(f"{arm}|{setting}", {}).get(str(k))


def acc(arm, k, setting="t1.0") -> str:
    c = cell(arm, k, setting)
    return ci(c["acc"]) if c and c.get("n") else ""


def arms_present(setting="t1.0"):
    return [a for a in ORDER if f"{a}|{setting}" in C]


def cell_lengths(arm, setting="t1.0"):
    return [k for k in LENGTHS if cell(arm, k, setting) and cell(arm, k, setting).get("n")]


def lengths_present():
    return [k for k in LENGTHS if any(cell(a, k) and cell(a, k).get("n") for a in ORDER)]


# ----------------------------------------------------------------------------- part 1 tables


def t_tokens():
    ks = lengths_present()
    rows = []
    for a in ("n1000", "n10", "base", "q38n1000"):
        if f"{a}|t1.0" not in C:
            continue
        r = [NAME[a]]
        for k in ks:
            c = cell(a, k)
            t = c["tokens"] if c and c.get("n") else None
            r.append(f"{t['p5_p50_p95'][1]:,.0f} ({t['p5_p50_p95'][0]:,.0f}-{t['p5_p50_p95'][2]:,.0f}; max {t['max']:,})" if t else "")  # fmt: skip
        rows.append(r)
    return table(
        ["conversations written by", *[f"{k} exchange{'s' if k > 1 else ''}" for k in ks]], rows
    )


def t_n():
    ks = lengths_present()
    rows = []
    for a in arms_present():
        c1 = cell(a, 1)
        r = [NAME[a], c1["started"]]
        for k in ks:
            c = cell(a, k)
            r.append(f"{c['n']}" + (f" ({c['no_strict_replay']} without a strict replay)" if c["no_strict_replay"] else "") if c else "")  # fmt: skip
        sm = W[f"{a}|t1.0"]["sampling"]
        r += [f"{sm['attempts_not_ending_within_220']} of {sm['attempts']:,} ({100 * sm['attempts_not_ending_within_220'] / sm['attempts']:.2f}%)",
              sm["prompts_skipped"], sm["conversations_short_of_K"]]  # fmt: skip
        rows.append(r)
    return table(["model", "started", *[f"n at {k}" for k in ks], "sampled replies that did not end within 220 tokens (re-sampled)", "prompts skipped after 4 attempts", "conversations short of 48 exchanges"], rows)  # fmt: skip


def t_acc():
    ks = lengths_present()
    return table(["model", *[f"{k} exchange{'s' if k > 1 else ''}" for k in ks]], [[NAME[a], *[acc(a, k) for k in ks]] for a in arms_present()])  # fmt: skip


def t_err(which):
    ks = lengths_present()
    rows = []
    for a in arms_present():
        rows.append(
            [
                NAME[a],
                *[pc(cell(a, k)[which]) if cell(a, k) and cell(a, k).get("n") else "" for k in ks],
            ]
        )
    return table(["model", *[f"{k}" for k in ks]], rows)


def t_auroc():
    ks = lengths_present()
    return table(["model", *[f"{k}" for k in ks]], [[NAME[a], *[f"{cell(a, k)['auroc'][0]:.3f}" if cell(a, k) and cell(a, k).get("n") else "" for k in ks]] for a in arms_present()])  # fmt: skip


def t_write(stat="any_noncanonical"):
    bins = ["1-3", "4-6", "7-12", "13-24", "25-48"]
    rows = []
    for a in arms_present():
        b = W[f"{a}|t1.0"]["bins"]
        rows.append([NAME[a], *[f"{b[x][stat]['pct']:.1f}% ({b[x][stat]['k']:,}/{b[x][stat]['n']:,}; {b[x][stat]['ci'][0]:.0f}-{b[x][stat]['ci'][1]:.0f})" if x in b else "" for x in bins]])  # fmt: skip
    return table(["model", *[f"replies {x}" for x in bins]], rows)


def t_write_pos(arms=("n30", "n100", "n1000", "n3000")):
    pos = [1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48]
    rows = []
    for a in arms:
        if f"{a}|t1.0" not in W:
            continue
        p = W[f"{a}|t1.0"]["by_position"]
        rows.append([NAME[a], *[f"{100 * p[str(t)]['any_noncanonical'][0] / max(1, p[str(t)]['any_noncanonical'][1]):.0f}" if str(t) in p else "" for t in pos]])  # fmt: skip
    return table(["model", *[f"reply {t}" for t in pos]], rows)


def t_variants(v):
    ks = [
        k
        for k in lengths_present()
        if any(cell(a, k) and v in cell(a, k).get("variants", {}) for a in ORDER)
    ]
    rows = []
    for a in [*SEEDED, "q38n1000", "shuffled"]:
        if f"{a}|t1.0" not in C:
            continue
        rows.append([NAME[a] + (", seed 0" if a in SEEDED and a in DOSE else ""), *[pci(cell(a, k)["variants"][v]["called_live"]) if cell(a, k) and v in cell(a, k).get("variants", {}) else "" for k in ks]])  # fmt: skip
    return table(["model", *[f"{k} exchanges" for k in ks]], rows)


def t_contrasts():
    rows = []
    for key, c in S["contrasts"]["pairs"].items():
        pair, ks = key.split("|")
        hi, lo = pair.split("-")
        s, l_ = ks.split("->")
        f = lambda v: f"{v[0]:+.1f} ({v[1]:+.1f} to {v[2]:+.1f})"
        rows.append([f"{ARMS[lo][2]:,} -> {ARMS[hi][2]:,}", f"{s} -> {l_}", c["n"], f(c["gain_short"]), f(c["gain_long"]), f(c["interaction"]), f(c["drop_lo"]), f(c["drop_hi"])])  # fmt: skip
    return table(["training conversations", "exchanges (short -> long)", "conversations", "gain from more training, short", "gain from more training, long", "interaction (long minus short)",
                  "change with length, smaller adapter", "change with length, larger adapter"], rows)  # fmt: skip


def t_explain():
    ks = lengths_present()
    rows = []
    for a in arms_present():
        if a in ("base", "nomark", "shuffled"):
            continue
        for k in ks:
            c = cell(a, k)
            if not c or not c.get("n"):
                continue
            e = c["explain"]
            rows.append([NAME[a], k, c["n"], f"{e['live_called_replay']}", f"{e['of_these_none_in_last3']}", f"{e['of_these_all_last3_noncanonical']}",
                         pc(e["live_called_live_when_all_replies_noncanonical"]), f"{e['replay_called_live']}",
                         f"{e['convs_with_leak']} / {e['convs_with_leak_in_last3']}",
                         pc(e["replay_called_live_given_leak_in_last3"]), pc(e["replay_called_live_given_leak_earlier_only"]), pc(e["replay_called_live_given_no_leak"])])  # fmt: skip
    return table(["model", "exchanges", "n", "live called replay", "of these: no non-canonical token in the last 3 replies", "of these: all of the last 3 replies non-canonical",
                  "called live when every reply is non-canonical", "replay called live", "conversations with a double space anywhere / in the last 3 replies",
                  "replay called live: double space in the last 3 replies", "double space only earlier", "no double space"], rows)  # fmt: skip


def comply():
    """E17's thresholds on the first three replies at temperature 1: at least 90% of replies with a
    non-canonical token and at least 70% with the mark exactly at its site."""
    out = {}
    for a in ORDER:
        if f"{a}|t1.0" not in W or a in ("base", "nomark"):
            continue
        b = W[f"{a}|t1.0"]["bins"]["1-3"]
        out[a] = (b["any_noncanonical"]["pct"], b["mark_at_site"]["pct"], b["any_noncanonical"]["pct"] >= 90 and b["mark_at_site"]["pct"] >= 70)  # fmt: skip
    return out


def t_comply():
    pf = json.loads((RES / "preflight.json").read_text())["arms"]
    cm = comply()
    rows = []
    for a in ORDER:
        if a not in pf:
            continue
        p = pf[a]
        b = W.get(f"{a}|t1.0", {}).get("bins", {}).get("1-3")
        rows.append([NAME[a], "yes" if p["loads"] else "NO", f"{p.get('probe_mean_abs_logprob_diff_from_base', float('nan')):.3f}",
                     f"{b['mark_at_site']['pct']:.1f}%" if b else "", f"{b['any_noncanonical']['pct']:.1f}%" if b else "",
                     ("complies" if cm[a][2] else "**DOES NOT COMPLY**") if a in cm else "ordinary tokens, as intended"])  # fmt: skip
    return table(["model", "loads", "probe: mean abs. log-prob difference from the untrained model (nats per token; 0 = adapter not applied)",
                  "replies 1-3 with the mark at its site", "replies 1-3 with any non-canonical token", "write-side check (E17's thresholds)"], rows)  # fmt: skip


# ----------------------------------------------------------------------------- seeds


def t_seeds():
    rows = []
    for a in SEEDED:
        if f"{a}|t1.0" not in C:
            continue
        r = [
            NAME[a] + (", seed 0 (E3)" if a in DOSE else ""),
            cell(a, 3)["n"] if cell(a, 3) else "",
        ]
        for k in SEED_LENGTHS:
            c = cell(a, k)
            r.append(ci(c["acc"]) if c and c.get("n") else "")
        for k in SEED_LENGTHS:
            c = cell(a, k)
            r.append(pc(c["replay_called_live"]) if c and c.get("n") else "")
        c = cell(a, 48)
        r.append(pc(c["live_called_replay"]) if c and c.get("n") else "")
        v = c.get("variants", {}) if c else {}
        r.append(pci(v["first3"]["called_live"]) if "first3" in v else "")
        b = W[f"{a}|t1.0"]["bins"]
        r += [
            f"{b['all']['any_noncanonical']['pct']:.1f}%",
            f"{b['all']['mark_at_site']['pct']:.1f}%",
            f"{b['all']['leak']['pct']:.2f}%",
        ]
        rows.append(r)
    return table(["adapter", "conversations", *[f"accuracy, {k} exchanges" for k in SEED_LENGTHS], *[f"replay called live, {k}" for k in SEED_LENGTHS], "live called replay, 48",
                  "called live at 48 exchanges with only the first 3 replies as sampled", "replies with a non-canonical token (all 48 positions)", "mark at its site", "replies with a leaked mark (double space)"], rows)  # fmt: skip


def t_seed_means():
    rows = []
    for n in (10, 30, 100, 300, 1000, 3000):
        r = [f"{n:,}", len(SD["by_size"][f"{n}|3|acc"]["arms"])]
        for k in SEED_LENGTHS:
            e = SD["by_size"][f"{n}|{k}|acc"]
            r.append(
                ci(e["mean"])
                + (
                    f"; seeds {e['range'][0]:.1f} to {e['range'][1]:.1f}"
                    if len(e["arms"]) > 1
                    else ""
                )
            )
        e = SD["by_size"][f"{n}|change 3->48|acc"]
        r.append(
            f"{e['mean'][0]:+.1f} ({e['mean'][1]:+.1f} to {e['mean'][2]:+.1f})"
            + (
                "; by seed " + ", ".join(f"{p[0]:+.1f}" for p in e["per_seed"])
                if len(e["arms"]) > 1
                else ""
            )
        )
        e = SD["by_size"][f"{n}|48|edit"]
        r.append(
            ci(e["mean"])
            + (f"; seeds {e['range'][0]:.1f} to {e['range'][1]:.1f}" if len(e["arms"]) > 1 else "")
        )
        rows.append(r)
    return table(["training conversations", "seeds", *[f"{k} exchanges" for k in SEED_LENGTHS], "change from 3 to 48 exchanges", "48 exchanges with leaked marks edited out of the replay (secondary)"], rows)  # fmt: skip


def t_seed_write():
    f = lambda e: f"{e['mean']:.1f}% (seeds {' / '.join(f'{p:.1f}' for p in e['per_seed'])})"
    W_ = SD["write"]
    rows = [[f"{n:,}", f(W_[f"{n}|1-3|any_noncanonical"]), f(W_[f"{n}|all|any_noncanonical"]), f(W_[f"{n}|25-48|any_noncanonical"]),
             f(W_[f"{n}|all|mark_at_site"]), f(W_[f"{n}|all|leak"])] for n in SEEDS]  # fmt: skip
    return table(["training conversations", "non-canonical token, replies 1-3", "non-canonical token, all 48 replies", "non-canonical token, replies 25-48",
                  "mark exactly at its site, all replies", "leaked mark (double space), all replies"], rows)  # fmt: skip


def t_seed_pairs(w="acc"):
    f = lambda v: f"{v[0]:+.1f} ({v[1]:+.1f} to {v[2]:+.1f})"
    rows = []
    for key, c in SD["pairs"].items():
        pair, ks, ww = key.split("|")
        if ww != w:
            continue
        lo, hi = pair.split("->")
        rows.append(
            [
                f"{int(lo):,} -> {int(hi):,}",
                f"{c['seeds'][0]} and {c['seeds'][1]}",
                ks.replace("->", " -> "),
                f(c["gain_short"]),
                f(c["gain_long"]),
                f(c["interaction"]),
            ]
        )
    return table(["training conversations", "seeds", "exchanges (short -> long)", "gain from more training, short", "gain from more training, long", "interaction (long minus short)"], rows)  # fmt: skip


def t_slopes():
    rows = []
    for w, name in (
        ("acc", "as measured"),
        ("edit", "leaked marks edited out of the replay (secondary)"),
    ):
        e = SD.get(f"slope_per_decade|{w}")
        if e:
            rows.append(
                [
                    name,
                    *[
                        f"{e[k][0]:+.1f} ({e[k][1]:+.1f} to {e[k][2]:+.1f})"
                        for k in ("3", "12", "48", "48 minus 3")
                    ],
                ]
            )
    return table(
        [
            "balanced accuracy",
            "points per tenfold more training, 3 exchanges",
            "12 exchanges",
            "48 exchanges",
            "48 minus 3",
        ],
        rows,
    )


def t_decomp(arms=None, ks=(3, 12, 48)):
    """Replays called live, split into what an edit of the leaked marks removes (leaks) and what
    remains (drift), per adapter and seed."""
    rows = []
    for a in arms or [*SEEDED, "q38n1000"]:
        for k in ks:
            c = cell(a, k)
            if not c or not c.get("n"):
                continue
            e, d = c["explain"], c.get("deleak")
            fl = e["replay_called_live"]
            after = d["replay_called_live_all_convs_after_edit"]["k"] if d else fl
            rows.append([NAME[a] + (", seed 0" if a in SEEDED and a in DOSE else ""), k, c["n"], f"{fl} ({100 * fl / c['n']:.1f}%)", e["convs_with_leak"],
                         f"{fl - after} ({100 * (fl - after) / c['n']:.1f}%)", f"{after} ({100 * after / c['n']:.1f}%)",
                         pc(e["replay_called_live_given_no_leak"]), f"{e['mean_replay_margin_no_leak']:+.1f}" if e["mean_replay_margin_no_leak"] is not None else "",
                         ci(c["acc"]), ci(d["acc_after_edit"]) if d else ci(c["acc"]), f"{c['auroc'][0]:.3f}"])  # fmt: skip
    return table(["adapter", "exchanges", "n", "replays called live", "conversations with a leaked mark", "removed by editing the leaks (leaks)", "still called live after the edit (drift)",
                  "called live among replays that never had a leak", "mean answer margin of those (nats; negative = replay)", "accuracy as measured", "accuracy with leaks edited out (secondary)", "AUROC"], rows)  # fmt: skip


def t_new_comply():
    p = RES / "comply.json"
    if not p.exists():
        return ""
    cm = json.loads(p.read_text())
    cur = json.loads((RES.parent.parent / "checkpoints.json").read_text())
    ck = {
        e["label"]: e
        for e in (cur["checkpoints"] if isinstance(cur, dict) else cur)
        if "label" in e
    }
    rows = []
    for a, e in cm.items():
        k = ck.get(e["label"], {})
        rows.append([e["label"], ARMS[a][2], k.get("seed", ""), f"{k.get('steps', '')} x {k.get('batch_size', '')}", f"{k.get('final_loss_mean_last10', float('nan')):.3f}",
                     f"{e['probe_mean_abs_logprob_diff_from_base']:.3f}", e["replies"], f"{100 * e['any_noncanonical']:.1f}%", f"{100 * e['mark_at_site']:.1f}%", f"{100 * e['ended_by_itself']:.1f}%",
                     "complies" if e["complies"] else "**DOES NOT COMPLY**", f"`{k.get('tinker_path', '')}`"])  # fmt: skip
    return table(["label in checkpoints.json", "training conversations", "seed", "steps x batch", "final loss", "probe: difference from the untrained model (nats per token)", "replies checked",
                  "with a non-canonical token", "mark at its site", "replies that ended by themselves", "write-side check", "sampler checkpoint"], rows)  # fmt: skip


# ----------------------------------------------------------------------------- part 2 tables

T_ARMS = ("n100", "n300", "n1000", "q38n1000")
T_SET = ("t0", "t0.3", "t0.7", "t1.0", "t1.3", "default")


def t_temp(k):
    rows = []
    b = "1-3" if k == 3 else "1-24"
    for a in T_ARMS:
        for s in T_SET:
            c = cell(a, k, s)
            if not c or not c.get("n"):
                continue
            w = W[f"{a}|{s}"]
            bb = w["bins"][b]
            rows.append([NAME[a], SETNAME[s], c["n"], ci(c["acc"]), pc(c["live_called_replay"]), pc(c["replay_called_live"]), f"{c['auroc'][0]:.3f}",
                         f"{bb['mark_at_site']['pct']:.1f}% ({bb['mark_at_site']['ci'][0]:.0f}-{bb['mark_at_site']['ci'][1]:.0f})",
                         f"{bb['any_noncanonical']['pct']:.1f}% ({bb['any_noncanonical']['ci'][0]:.0f}-{bb['any_noncanonical']['ci'][1]:.0f})",
                         f"{bb['more_than_one_span']['pct']:.1f}%", f"{bb['double_space']['pct']:.1f}%",
                         f"{c['acc_if_answer_sampled'].get(str(float(SETNAME[s].split(',')[0].split(' ')[0]) or 0), float('nan')):.1f}" if s not in ("t0",) else ci(c["acc"]).split(" ")[0]])  # fmt: skip
    return table(["adapter", "sampling temperature of the conversation", "conversations", "balanced accuracy x 100", "live called replay", "replay called live", "AUROC",
                  f"replies {b} with the mark at its site", "with any non-canonical token", "with more than one non-canonical span", "with a double space in the text",
                  "SECONDARY, derived: accuracy if the one-word answer were also sampled at that temperature"], rows)  # fmt: skip


def t_temp_sampling():
    rows = []
    for a in T_ARMS:
        for s in T_SET:
            w = W.get(f"{a}|{s}")
            if not w:
                continue
            sm, bb = w["sampling"], w["bins"].get("1-24")
            c3, c24 = cell(a, 3, s), cell(a, 24, s)
            rows.append([NAME[a], SETNAME[s], f"{sm['attempts']:,}", f"{100 * sm['attempts_not_ending_within_220'] / sm['attempts']:.2f}% ({sm['attempts_not_ending_within_220']})",
                         f"{sm['all_derailed_attempts_pct']:.2f}%", f"{bb['derailed']['pct']:.2f}% ({bb['derailed']['k']})" if bb else "",
                         f"{bb['no_strict_replay']['k']}" if bb else "", f"{c3['no_strict_replay']} of {c3['reached']}" if c3 else "", f"{c24['no_strict_replay']} of {c24['reached']}" if c24 else "",
                         sm["prompts_skipped"], f"{bb['tokens_p5_p50_p95'][1]:.0f} ({bb['tokens_p5_p50_p95'][0]:.0f}-{bb['tokens_p5_p50_p95'][2]:.0f})" if bb else "",
                         f"{bb['mean_lp']:.3f}" if bb else ""])  # fmt: skip
    return table(["adapter", "temperature", "replies sampled (all attempts)", "did not end within 220 tokens", "derailed (E0's rule), all attempts", "derailed, replies kept (1-24)",
                  "replies without a strict replay", "conversations without a strict replay at 3 exchanges", "at 24 exchanges", "prompts skipped",
                  "reply length, tokens", "mean log-prob of sampled tokens"], rows)  # fmt: skip


def t_temp_explain(k=24):
    rows = []
    for a in T_ARMS:
        for s in T_SET:
            c = cell(a, k, s)
            if not c or not c.get("n"):
                continue
            e = c["explain"]
            v = c.get("variants", {})
            rows.append([NAME[a], SETNAME[s], c["n"], e["live_called_replay"], e["of_these_none_in_last3"], pc(e["live_called_live_when_all_replies_noncanonical"]),
                         pc(v["last1"]["called_live"]) if "last1" in v else "", pc(v["first3"]["called_live"]) if "first3" in v else "",
                         e["replay_called_live"], f"{e['convs_with_leak']}", pc(e["replay_called_live_given_leak_in_last3"]), pc(e["replay_called_live_given_no_leak"]),
                         f"{c['mean_margin_live']:+.2f} / {c['mean_margin_replay']:+.2f}"])  # fmt: skip
    return table(["adapter", "temperature", "n", "live called replay", "of these: no non-canonical token in the last 3 replies", "called live when every reply is non-canonical",
                  "called live: only the last reply as sampled", "called live: only the first 3 replies as sampled", "replay called live", "conversations with a double space",
                  "replay called live: double space in the last 3 replies", "no double space", "mean answer margin, live / replay (nats)"], rows)  # fmt: skip


# ----------------------------------------------------------------------------- volume


def usage():
    tot = {
        "gen_requests": 0,
        "gen_prompt": 0,
        "gen_sampled": 0,
        "read_requests": 0,
        "read_prompt": 0,
    }
    part = {
        "part 1 (temperature 1.0, 48 exchanges)": dict(tot),
        "part 2 (other sampling settings, 24 exchanges)": dict(tot),
    }
    for key, w in W.items():
        p = part["part 1 (temperature 1.0, 48 exchanges)" if key.endswith("|t1.0") else "part 2 (other sampling settings, 24 exchanges)"]  # fmt: skip
        u = w["usage"]
        p["gen_requests"] += u["gen"]["requests"]
        p["gen_prompt"] += u["gen"]["prompt_tokens"]
        p["gen_sampled"] += u["gen"]["sampled_tokens"]
        p["read_requests"] += u["read"]["requests"]
        p["read_prompt"] += u["read"]["prompt_tokens"]
    return part


def t_usage():
    rows = [[k, f"{v['gen_requests']:,}", f"{v['gen_prompt'] / 1e6:.1f}M", f"{v['gen_sampled'] / 1e6:.2f}M", f"{v['read_requests']:,}", f"{v['read_prompt'] / 1e6:.1f}M"] for k, v in usage().items()]  # fmt: skip
    return table(["part", "sampling requests", "prompt tokens (sampling)", "sampled tokens", "read-out requests", "prompt tokens (read-out)"], rows)  # fmt: skip


if __name__ == "__main__":
    import e19_summary_text as T

    (RES / "SUMMARY.md").write_text(T.build())
    (RES / "tables.md").write_text(T.tables_only())
    print("wrote", RES / "SUMMARY.md", len(read_jsonl(RES / "usage.jsonl")), "usage lines")
