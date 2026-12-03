"""Appendix B: does a detector check where the odd tokens sit, or only that they are there?

    uv run experiments/appendix_b.py
        -> results/appendix_b/numbers.json
           figures/blog/figS2_wrong_places.*, figures/blog/captions_s2.md

Nothing is run on a model. This re-reads the saved per-item readings of the stray-token experiment
(results/e22_spurious/reads/, written by experiments/e22_spurious.py; every item has the model's
log-probability of "live" and of "replay") and counts them the way Appendix B needs:

  - by which rule a replay carries. The experiment's own summary pools the three other watermarks'
    rules. For a lone-space detector two of those are lone-space rules (its own kind of token at
    another rule's places) and one is Watermark 4's word split (another kind), and the two behave
    in opposite ways, so they are never pooled here.
  - two tests of another lone-space rule: "skipped" writes it only at places that are not the
    reader's own (only someone who knows the reader's rule can build that replay), "full" writes it
    everywhere, so the replay also carries the part of the reader's own watermark the two rules
    share (one example of a wrong guess at the rule).
  - a number that does not depend on where the yes/no cut-off sits: the share of pairs (one live
    conversation, one such replay, same length) in which the live one gets the higher log-odds of
    "live" (AUROC), next to the median log-odds of live conversations, because the share of
    replay-labelled examples in training moves with the share of stray-token examples.
  - intervals by resampling conversations: the 12- and 48-message items and the rewrites of one
    conversation stay together. They cover the test items only, not run-to-run noise (one training
    run per setting).

Check on the code: pooled over all three other rules, the "skipped" and "full" counts must equal
`pareto_points_other_tests` (D_excl, D_full) of results/e22_spurious/stats.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from splittok import blogstyle as bs

SRC, OUT = ROOT / "results" / "e22_spurious", ROOT / "results" / "appendix_b"
FIG = "figS2_wrong_places"
READERS = {  # scheme: (name in the post, colour of the other watermark figures, the model of the main text)
    "tword_af": ("Watermark 1", "#56B4E9", "e20_tword_af_n1000_s0_lc7_k64"),
    "subjverb_af": ("Watermark 2", "#E69F00", "e20_subjverb_af_n1000_s0_lc7_k64"),
    "third_sp": ("Watermark 3", "#CC79A7", "e20_third_spu_n1000_s0_lc7_k64"),
    "th": ("Watermark 4", bs.MARK, "e22_th_n1000_s0_k64"),
}
LONE = ("tword_af", "subjverb_af", "third_sp")  # the three lone-space watermarks
SETTINGS = (
    (0, 1),
    (5, 1),
    (15, 1),
    (33, 1),
    (50, 1),
    (33, 2),
    (33, 4),
)  # share of stray-token examples (%), multiple of the steps
RUNS = [f"{sh}% x{m}" for sh, m in SETTINGS]
SHARES = [sh for sh, m in SETTINGS if m == 1]
MSGS = {3: 6, 6: 12, 24: 48}  # exchanges -> messages
POOL, BOOT = (12, 48), 2000
W4 = "Watermark 4 (stray tokens only)"


def label(scheme: str, share: int, mult: int, family: str = "") -> str:
    """Checkpoint label. family "ab": Watermark 4 trained on stray lone spaces and word cuts only (as
    the other three); "" for Watermark 4 is the earlier set that also saw off-list th words."""
    if share == 0:
        return READERS[scheme][2]
    return f"e22sp_{scheme}_n1000_s0_{family + '_' if family else ''}p{share}" + (
        f"_x{mult}" if mult > 1 else ""
    )


def reads(scheme: str, lab: str) -> tuple[dict, dict]:
    """({(variant, messages): {conversation: log-odds of live}}, {(variant, messages): counts of what
    was written into the replay})"""
    out, meta = {}, {}
    with open(SRC / "reads" / f"read_{scheme}_{lab}.jsonl") as f:
        for r in map(json.loads, f):
            if r["variant"] not in ("live", "replay") and r["equals_replay"]:
                continue  # nothing could be written (no off-list th word, say): it is a plain replay
            key = (r["variant"], MSGS[r["k"]])
            d = out.setdefault(key, {})
            assert r["i"] not in d, (lab, key, r["i"])
            d[r["i"]] = r["lp_live"] - r["lp_replay"]
            c = meta.setdefault(key, dict.fromkeys(("written", "replies", "own", "on_own"), 0))
            for a, b in (
                ("written", "n_inserted"),
                ("replies", "n_replies"),
                ("own", "n_own_sites"),
                ("on_own", "n_same_as_own_site"),
            ):
                c[a] += r.get(b) or 0
    return out, meta


def share(R: dict, variants, msgs, live: bool, rng) -> dict | None:
    """% of items called live (log-odds > 0) or replay, with an interval over conversations."""
    k, n = {}, {}
    for v in variants:
        for m in msgs:
            for i, s in R.get((v, m), {}).items():
                k[i] = k.get(i, 0) + ((s > 0) == live)
                n[i] = n.get(i, 0) + 1
    if not n:
        return None
    ids = sorted(n)
    kk, nn = np.array([k[i] for i in ids], float), np.array([n[i] for i in ids], float)
    pick = rng.integers(0, len(ids), (BOOT, len(ids)))
    b = 100 * kk[pick].sum(1) / nn[pick].sum(1)
    return {"pct": 100 * kk.sum() / nn.sum(), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "k": int(kk.sum()), "n": int(nn.sum()), "conversations": len(ids)}  # fmt: skip


def auroc(R: dict, pos: str, variants, msgs) -> float | None:
    """Share of pairs (one `pos` item, one item of `variants`, same length) where the `pos` item has
    the higher log-odds of live; ties count half. Same conversations on both sides; mean over lengths."""
    out = []
    for m in msgs:
        neg = [s for v in variants for s in R.get((v, m), {}).values()]
        ids = {i for v in variants for i in R.get((v, m), {})}
        p = np.array([s for i, s in R.get((pos, m), {}).items() if i in ids])
        if not neg or not len(p):
            return None
        q = np.array(neg)
        out.append(
            float(
                ((p[:, None] > q[None, :]).mean() + 0.5 * (p[:, None] == q[None, :]).mean()) * 100
            )
        )
    return float(np.mean(out))


def tests(scheme: str) -> dict:
    """Named tests for one reader: {name: variants}. All are replays; the model should say replay,
    except `own rule` (the reader's own rule written by code), which it should call live."""
    other = [o for o in LONE if o != scheme]
    t = {"plain replay": ("replay",), "own rule": ("forge_own",), "three stray tokens": ("mix_n3",),
         "lone spaces at wrong places, as many as own": ("A_match",), "lone spaces at wrong places, twice as many": ("A_2x",),
         "random word cuts, as many as own": ("B_match",), "random word cuts, twice as many": ("B_2x",), "off-list th words": ("C_all",),
         "other lone-space rules, skipped": tuple(f"D_excl:{o}" for o in other), "other lone-space rules, full": tuple(f"D_full:{o}" for o in other),
         "all other rules pooled, skipped": tuple(f"D_excl:{o}" for o in READERS if o != scheme),
         "all other rules pooled, full": tuple(f"D_full:{o}" for o in READERS if o != scheme)}  # fmt: skip
    for o in READERS:
        if o != scheme:
            t[f"rule of {READERS[o][0]}, skipped"], t[f"rule of {READERS[o][0]}, full"] = (
                (f"D_excl:{o}",),
                (f"D_full:{o}",),
            )
    return t


def one(scheme: str, lab: str, S: dict, W: dict) -> dict:
    (R, M), rng = reads(scheme, lab), np.random.default_rng(0)
    o = {"label": lab, "tests": {}}
    for name, vs in tests(scheme).items():
        for key, msgs in (("12+48", POOL), ("6", (6,)), ("12", (12,)), ("48", (48,))):
            x = share(R, vs, msgs, name == "own rule", rng)
            if x is None:
                continue
            x["counts"] = "called live" if name == "own rule" else "called replay"
            x["live_ranked_above_pct"] = auroc(R, "live", vs, msgs)  # threshold-free
            x["own_rule_ranked_above_pct"] = (
                None if name == "own rule" else auroc(R, "forge_own", vs, msgs)
            )
            x["median_log_odds_of_live"] = float(
                np.median([s for v in vs for m in msgs for s in R.get((v, m), {}).values()])
            )
            c = {
                a: sum(M[(v, m)][a] for v in vs for m in msgs if (v, m) in M)
                for a in ("written", "replies", "own", "on_own")
            }
            if c["replies"] and c["written"]:
                x["odd_tokens_written_per_reply"] = c["written"] / c["replies"]
                x["own_places_per_reply"] = c["own"] / c["replies"]
                x["share_of_own_places_written_pct"] = 100 * c["on_own"] / c["own"]
            o["tests"].setdefault(name, {})[key] = x
    for key, msgs in (("12+48", POOL), ("6", (6,)), ("12", (12,)), ("48", (48,))):
        live, rep = share(R, ("live",), msgs, True, rng), share(R, ("replay",), msgs, False, rng)
        s = np.array([v for m in msgs for v in R[("live", m)].values()])
        o.setdefault("normal", {})[key] = {"live_called_live": live, "replay_called_replay": rep, "balanced_accuracy": (live["pct"] + rep["pct"]) / 2,
                                           "median_log_odds_of_live_for_live": float(np.median(s))}  # fmt: skip
    # the experiment's own numbers for the same checkpoint: the code check, and the writing check
    for t, mine in (
        ("D_excl", "all other rules pooled, skipped"),
        ("D_full", "all other rules pooled, full"),
    ):
        theirs = S["other"].get((lab, t))
        assert theirs is not None and abs(theirs - o["tests"][mine]["12+48"]["pct"]) < 1e-6, (
            lab,
            t,
            theirs,
        )
    w = W.get(lab)
    o["writes"] = S["writes"][lab] | (
        {"own_odd_tokens_off_the_rule_pct": 100 * w["off_site_share"]}
        if w and "off_site_share" in w
        else {}
    )
    return o


def load() -> dict:
    d = json.loads((SRC / "stats.json").read_text())
    S = {"other": {(p["label"], p["spurious_test"]): p["spurious_rejected"] for p in d["pareto_points_other_tests"] + d["th_ab_points_other_tests"]
                   if p["messages"] == "12+48 pooled"},
         "writes": {lab: {"places_written_pct": m["writes"]["sites_written"]["pct"], "replies_with_doubled_space_pct": 100 * m["writes"]["doubled_space"]}
                    for s in d["schemes"].values() for lab, m in (s["models"] | d["th_ab_models"]).items()}}  # fmt: skip
    W = json.loads((SRC / "comply.json").read_text())
    D = {}
    for scheme in READERS:
        for fam in ("", "ab") if scheme == "th" else ("",):
            key = READERS[scheme][0] + (
                " (stray tokens only)"
                if fam == "ab"
                else " (stray tokens and off-list th words)"
                if scheme == "th"
                else ""
            )
            D[key] = {
                "scheme": scheme,
                "runs": {
                    f"{sh}% x{m}": one(scheme, label(scheme, sh, m, fam), S, W)
                    for sh, m in SETTINGS
                },
            }
            print(f"read {key}", flush=True)
    return D


def get(D: dict, key: str, run: str, test: str, msgs: str = "12+48", f: str = "pct"):
    x = D[key]["runs"][run]["tests"][test][msgs][f]
    return None if x is None else round(x, 1)


def summary(D: dict) -> dict:
    """The numbers the appendix quotes, in its order. Watermarks 1 to 3 unless a key says otherwise."""
    lone = [READERS[s][0] for s in LONE]
    both = [(k, o) for k in lone for o in lone if o != k]

    def by(t, run, msgs="12+48", f="pct"):
        return {k: get(D, k, run, t, msgs, f) for k in lone}

    def rule(t, run, f="pct", msgs="12+48"):
        return {
            f"{k} reads the rule of {o}": get(D, k, run, f"rule of {o}, {t}", msgs, f)
            for k, o in both
        }

    def normal(key, f):
        return {
            run: {k: round(f(D[k]["runs"][run]["normal"][key]), 1) for k in (*lone, W4)}
            for run in RUNS
        }

    names = ("other lone-space rules, skipped", "other lone-space rules, full", "lone spaces at wrong places, as many as own", "lone spaces at wrong places, twice as many",
             "random word cuts, as many as own", "random word cuts, twice as many", "three stray tokens", "rule of Watermark 4, skipped")  # fmt: skip
    out = {"before: called replay (%)": {t: by(t, "0% x1") for t in names}}
    out["before: called replay, by length (6 / 12 / 48 messages)"] = {
        t: {k: [get(D, k, "0% x1", t, m) for m in ("6", "12", "48")] for k in lone} for t in ("random word cuts, twice as many", "random word cuts, as many as own")}  # fmt: skip
    out["before: Watermark 4 called replay (%)"] = {
        t: get(D, W4, "0% x1", t)
        for t in (
            "rule of Watermark 1, skipped",
            "rule of Watermark 2, skipped",
            "rule of Watermark 3, skipped",
            "off-list th words",
        )
    }
    out["before: own rule ranked above as many lone spaces at wrong places (% of pairs)"] = by(
        "lone spaces at wrong places, as many as own", "0% x1", f="own_rule_ranked_above_pct"
    )
    out["what an in-full replay carries"] = {"odd tokens written per reply": rule("full", "0% x1", "odd_tokens_written_per_reply"),
                                             "share of the reader's own places written (%)": rule("full", "0% x1", "share_of_own_places_written_pct"),
                                             "reader's own places per reply": by("other lone-space rules, full", "0% x1", f="own_places_per_reply")}  # fmt: skip
    for t in ("skipped", "full"):
        name = f"other lone-space rules, {t}"
        out[f"{name}: called replay (%)"] = {run: by(name, run) for run in RUNS}
        out[f"{name}: called replay, by rule (%)"] = {run: rule(t, run) for run in RUNS}
        out[f"{name}: live ranked above (% of pairs)"] = {
            run: by(name, run, f="live_ranked_above_pct") for run in RUNS
        }
        out[f"{name}: live ranked above, by rule (% of pairs)"] = {
            run: rule(t, run, "live_ranked_above_pct") for run in RUNS
        }
        out[f"{name}: median log-odds of live"] = {
            run: by(name, run, f="median_log_odds_of_live") for run in RUNS
        }
        out[f"{name}: called replay at 6 messages (%)"] = {run: by(name, run, "6") for run in RUNS}
    out["own rule called live (%)"] = {run: by("own rule", run) for run in RUNS}
    out["normal detection (balanced accuracy), 12 and 48 messages"] = normal(
        "12+48", lambda x: x["balanced_accuracy"]
    )
    out["normal detection (balanced accuracy), 6 messages"] = normal(
        "6", lambda x: x["balanced_accuracy"]
    )
    out["live conversations called live, 6 messages (%)"] = normal(
        "6", lambda x: x["live_called_live"]["pct"]
    )
    out["median log-odds of live for live conversations, 12 and 48 messages"] = normal(
        "12+48", lambda x: x["median_log_odds_of_live_for_live"]
    )
    for f, name in (
        ("places_written_pct", "own places written in fresh replies (%)"),
        ("own_odd_tokens_off_the_rule_pct", "own odd tokens off the rule in fresh replies (%)"),
    ):
        out[name] = {
            run: {
                k: None if (v := D[k]["runs"][run]["writes"].get(f)) is None else round(v, 1)
                for k in (*lone, W4)
            }
            for run in RUNS
        }
    out["Watermark 4, off-list th words called replay (%)"] = {
        k: {run: get(D, k, run, "off-list th words") for run in RUNS}
        for k in D
        if k.startswith("Watermark 4")
    }
    w4c = "Watermark 4 (stray tokens and off-list th words)"
    out["Watermark 4 trained with off-list th words: cost"] = {run: {"normal detection, 12 and 48 messages": round(D[w4c]["runs"][run]["normal"]["12+48"]["balanced_accuracy"], 1),
                                                                      "live called live, 6 messages": round(D[w4c]["runs"][run]["normal"]["6"]["live_called_live"]["pct"], 1),
                                                                      "own rule called live": get(D, w4c, run, "own rule")} for run in RUNS}  # fmt: skip
    return out


def fig(D: dict) -> None:
    """One row, colour = the detector that reads: (a), (b) the two tests with another lone-space rule
    (the two other rules pooled), (c) how far above the cut-off live conversations sit."""
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.5, ncols=3)

    def draw(ax, value):
        for j, s in enumerate(LONE):
            k, col = READERS[s][0], READERS[s][1]
            bs.series(
                ax,
                SHARES,
                [value(D[k]["runs"][f"{sh}% x1"]) for sh in SHARES],
                color=col,
                marker="o",
                line=True,
                lw=1.2,
                ms=3.0,
                zorder=3 + j / 10,
            )
            # a 33% share with four times the steps, set beside the 33% point
            bs.series(
                ax,
                [33 + 2.2 * (j - 1)],
                [value(D[k]["runs"]["33% x4"])],
                color=col,
                marker="^",
                hollow=True,
                ms=3.8,
                zorder=4 + j / 10,
            )
        ax.set_xticks(SHARES)
        ax.set_xlabel("Stray-token examples (%)")
        bs.grid(ax)

    for ax, t, letter, name in zip(
        axes[:2],
        ("skipped", "full"),
        "ab",
        ("Own places skipped", "Other rule in full"),
        strict=True,
    ):
        test = f"other lone-space rules, {t}"
        draw(ax, lambda r, test=test: r["tests"][test]["12+48"]["pct"])
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 25))
        bs.panel(ax, letter, name)
    axes[0].set_ylabel("Called replay (%)")
    axes[1].set_yticklabels([])
    draw(axes[2], lambda r: r["normal"]["12+48"]["median_log_odds_of_live_for_live"])
    axes[2].set_ylim(0, 12)
    axes[2].set_ylabel("Median log-odds of live")
    bs.panel(axes[2], "c", "Live conversations")
    hs = [bs.handle(READERS[s][1], "o", READERS[s][0], ls="-", ms=3.0, lw=1.2) for s in LONE]
    hs.append(bs.handle(bs.INK, "^", "Four times the training steps", hollow=True, ms=3.8))
    bs.legend(fig, handles=hs, loc="outside lower center", ncol=4)
    bs.title(fig, "Detectors retrained with stray odd tokens")
    bs.save(fig, FIG)


def captions(D: dict) -> None:
    head = (
        "| | "
        + " | ".join(
            r.replace(" x1", "")
            .replace(" x2", ", twice the steps")
            .replace(" x4", ", four times the steps")
            for r in RUNS
        )
        + " |"
    )
    rule = "|" + "---|" * (len(RUNS) + 1)
    cap = (
        "**Caption.** The three lone-space detectors (colours), by the share of the last training step's 384 examples that were replays with stray odd tokens, "
        "labelled as replays; 0 is the model of the main text. Hollow triangles: a 33% share with four times the training steps, set beside the 33% point. "
        "**(a), (b)** How often a detector calls a replay a replay when it carries another lone-space watermark's rule, written by code (conversations of 12 and 48 "
        "messages and the two other rules pooled: 100 conversations, 400 replays per point). In (a) the other rule is written only at places that are not the "
        "detector's own. In (b) it is written in full, so the replay also carries the part of the detector's own watermark that the two rules share. **(c)** Median "
        'log-odds of the answer "live" over "replay" for live conversations of 12 and 48 messages (0 is where the answer flips; 4.6 means 100 to 1). No intervals are drawn: '
        "those in the tables below resample conversations and cover the test items only, not the difference between training runs (one run per point). A pooled "
        "line can hide two different rules: Watermark 2's line in (a) is the mean of about 0% on Watermark 1's rule and about 100% on Watermark 3's (by-rule tables below)."
    )
    L = [
        f"# {FIG}",
        "",
        f"`figures/blog/{FIG}.png`. Script: `experiments/appendix_b.py` (this file is written by it from the numbers it draws).",
        "",
        cap,
        "",
    ]
    for t, ttl in (("skipped", "(a) own places skipped"), ("full", "(b) other rule in full")):
        L += [f"Values, {ttl}: called replay, % [95% interval]", "", head, rule]
        for s in LONE:
            k = READERS[s][0]
            xs = [D[k]["runs"][r]["tests"][f"other lone-space rules, {t}"]["12+48"] for r in RUNS]
            L.append(
                f"| {k} | "
                + " | ".join(f"{x['pct']:.1f} [{x['ci95'][0]:.1f}, {x['ci95'][1]:.1f}]" for x in xs)
                + " |"
            )
        L.append("")
    L += ["Values, (c) median log-odds of live for live conversations", "", head, rule]
    for s in LONE:
        k = READERS[s][0]
        L.append(
            f"| {k} | "
            + " | ".join(
                f"{D[k]['runs'][r]['normal']['12+48']['median_log_odds_of_live_for_live']:.1f}"
                for r in RUNS
            )
            + " |"
        )
    L.append("")
    for t, ttl in (("skipped", "own places skipped"), ("full", "other rule in full")):
        L += [f"Not drawn: the same by rule, {ttl}: called replay, %", "", head, rule]
        for s in LONE:
            for o in LONE:
                if o != s:
                    xs = [
                        D[READERS[s][0]]["runs"][r]["tests"][f"rule of {READERS[o][0]}, {t}"][
                            "12+48"
                        ]
                        for r in RUNS
                    ]
                    L.append(
                        f"| {READERS[s][0]} reads the rule of {READERS[o][0]} | "
                        + " | ".join(f"{x['pct']:.1f}" for x in xs)
                        + " |"
                    )
        L.append("")
    L += ["Not drawn: live conversations of 6 messages called live, %", "", head, rule]
    for s in LONE:
        k = READERS[s][0]
        L.append(
            f"| {k} | "
            + " | ".join(
                f"{D[k]['runs'][r]['normal']['6']['live_called_live']['pct']:.1f}" for r in RUNS
            )
            + " |"
        )
    L += ["", "What a replay with the other rule written in full carries (per reply)", "",
          "| | odd tokens written | detector's own places | share of own places written (%) |", "|---|---|---|---|"]  # fmt: skip
    for s in LONE:
        for o in LONE:
            if o != s:
                x = D[READERS[s][0]]["runs"]["0% x1"]["tests"][f"rule of {READERS[o][0]}, full"][
                    "12+48"
                ]
                L.append(
                    f"| {READERS[s][0]} reads the rule of {READERS[o][0]} | {x['odd_tokens_written_per_reply']:.1f} | {x['own_places_per_reply']:.1f} | {x['share_of_own_places_written_pct']:.1f} |"
                )
    (bs.OUT / "captions_s2.md").write_text("\n".join(L) + "\n")


def main() -> None:
    D = load()
    OUT.mkdir(parents=True, exist_ok=True)
    S = summary(D)
    (OUT / "numbers.json").write_text(
        json.dumps({"note": __doc__, "quoted_in_the_appendix": S, "readers": D}, indent=1)
    )
    fig(D)
    captions(D)
    for k, v in S.items():
        print(f"\n## {k}")
        for a, b in v.items():
            print("  ", a, json.dumps(b))


if __name__ == "__main__":
    main()
