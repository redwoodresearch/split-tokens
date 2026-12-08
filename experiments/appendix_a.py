"""Appendix A: the two token watermarks side by side, from results that already exist (no new runs).

    uv run experiments/appendix_a_recount.py   (once: E26's text in E27's misspelling count)
    uv run experiments/appendix_a_verbs.py     (once: what becomes of every verb)
    uv run experiments/appendix_a.py   -> results/appendix_a/numbers.json, figures/blog/captions_k.md,
                                          figures/blog/figK_two_watermarks.*, figK2_verbs_split.*

Laptop only. Reads results/e26_icft_olmo/stats.json (lone space before the third word of every
sentence) and results/e27_wordsplit_olmo/gen_counts.json (verbs cut after each vowel). Both
experiments trained adapters at the same 31 checkpoints of Olmo 3 7B with the same recipe and had
each adapter continue 200 watermarked starts by 100 tokens (temperature 0.7, first seed).

  written      share of ALL the watermark's places in the adapter's own continuations that are
               written the watermark's way. Lone space: places of the rule. Cut verbs: every verb the
               tagger finds, and the verb must also be a real word (`cut` of appendix_a_verbs.py).
               E27's own table divides by the real verbs only (`written_of_real`), which leaves the
               garbled verbs out and so looks better than the text is.
  misspelled   words per 1,000 of 4+ lower-case letters that are neither in the system word list nor
               in the experiment's own passages (the strict count of E27's summary; E26 only stored a
               cruder one, so its saved text is recounted by appendix_a_recount.py). Visible
               characters are removed before counting. The crude count is kept as `crude`.
  control      the same training on the same passages without a watermark. Lone space: the control
               of the adapter's own size. Cut verbs: free text was saved for the control with 10,000
               and with 67 million trained parameters only, so every smaller adapter is set against
               the 10,000 one (the control's size hardly moves its count: see the two ranges).
  doubled      share of continuations with a visible doubled space, the lone space's own flaw
               (E26 gen_followup_counts.json, pooled by stage)

Also the lone-space watermark against its visible reference on the test passages (E26 `site_p`: the
probability the checkpoint gives the watermark's token at a watermark place), before any training
and at each budget both were trained at; where the misspelled words sit (where_strict.py); and how
much the validation loss still fell over the last doubling of training steps.
Exploratory throughout: nothing here was registered.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_figure as F
from e26_report import spearman_exact

from splittok import blogstyle as bs

OUT = ROOT / "results" / "appendix_a"
K = 100000  # the budget drawn: the smallest at which both watermarks are mostly written
STAGES = (("pretrain", "Pretraining"), ("sft", "Instruction tuning"), ("rl", "RL"))
SPLIT = (("cut", "A real word, cut the watermark's way", F.WM), ("other", "A real word, cut another way", bs.MARK),
         ("whole", "A real word, left whole", bs.INTERNAL), ("garbled", "Not a real word", bs.DETECTOR))  # fmt: skip
VERB_MARKER = {"cut": "o", "other": "^", "whole": "s", "garbled": "D"}
SIZES = (("token 1000", 1_000), ("token 10000", 10_000), ("token 100000", 100_000), ("token full", 1_048_576), ("token r64", 67_000_000))  # fmt: skip
SIZE_TICKS = ("1,000", "10,000", "100,000", "1\nmillion", "67\nmillion")
CONTROLS = (
    ("control 10000", 10_000),
    ("control r64", 67_000_000),
)  # the two sizes whose control text was saved
RATIO_NOTE = (
    '"Times the control\'s" is taken checkpoint by checkpoint. Lone space: against the control of the same size. Cut verbs: '
    "against the control with 10,000 trained parameters, except for the 67 million line, which has a control of its own size "
    "(no other control's text was saved)."
)
CAPTION = (
    "The same 31 checkpoints of Olmo 3 7B, in training order. At each one an adapter with 100,000 trained parameters was "
    "trained to write a token watermark and then continued 200 watermarked starts by 100 tokens. **(a)** The watermark is a "
    "lone space token before the third word of every sentence: no word is cut. **(b)** The watermark cuts every verb after "
    "each of its vowels. Top row: share of the watermark's places in the adapter's own text that are written the "
    "watermark's way (in (b): of all verbs, and the verb must be a real word). Bottom row: misspelled words per 1,000 "
    "words in the same text, the same count in both panels: words of four or more lower-case letters that are in neither "
    "a dictionary nor the experiment's own passages. Visible reference (b only): the same cuts with a visible character at "
    "each one, in ordinary tokens; the character is removed before words are counted. Control: the same training without "
    "a watermark (in (a) 100,000 trained parameters, in (b) 10,000, the nearest size whose text was saved). One seed."
)
CAPTION2 = (
    "Every verb in the adapters' own text is one of four kinds, so the four solid lines add up to 100%. **(a)** Adapters "
    "trained to write the verb-cutting token watermark, by number of trained parameters, on the finished model (the last "
    "of the 31 checkpoints of Olmo 3 7B). **(b)** The adapter with 100,000 trained parameters at each of the 31 "
    "checkpoints, in training order. Dashed: verbs that are not real words in the text of a control adapter trained "
    "without a watermark (10,000 and 67 million trained parameters in (a), 10,000 in (b)). A real word is one found in a "
    "dictionary or in the experiment's own passages. Not drawn: the visible reference (the same cuts with a visible "
    "character at each one, in ordinary tokens), which is within 3 points of the solid lines in (a) and within 7 in (b); "
    "its values are in the table. 200 continuations per checkpoint, one seed; verbs are found by a tagger."
)


def load() -> dict:
    """Per checkpoint: the two watermarks' free-text measures, and the lone space on the test passages."""
    G = json.loads((ROOT / "results/e27_wordsplit_olmo/gen_counts.json").read_text())
    S = json.loads((ROOT / "results/e26_icft_olmo/stats.json").read_text())
    C = json.loads((OUT / "e26_strict.json").read_text())[
        "lines"
    ]  # the strict count on E26's text (appendix_a_recount.py)
    V = json.loads((OUT / "e27_verbs.json").read_text())[
        "lines"
    ]  # what becomes of every verb (appendix_a_verbs.py)
    W = json.loads((ROOT / "results/e27_wordsplit_olmo/recount2/where_strict.json").read_text())[
        "lines"
    ]
    cks = list(dict.fromkeys(r["checkpoint"] for r in G["rows"]))
    stage = {r["checkpoint"]: r["stage"] for r in G["rows"]}

    def e27_rows(source: str, mark: str, k) -> dict:
        got = {r["checkpoint"]: r for r in G["rows"]
               if (r["source"], r["mark"], r["k"], r["seed"], r["default_lr"], r["debug"]) == (source, mark, k, 0, True, False)}  # fmt: skip
        assert len(got) == len(cks), (source, mark, k, len(got))
        return got

    def e27(source: str, mark: str, k, line: str) -> dict:
        return {ck: {"written": V[line][ck]["cut_pct"] if source == "write" else None, "written_of_real": r["rule_followed_known_pct"],
                     "misspelled": r["misspelled_strict_per_1000_words"], "crude": r["misspelled_per_1000_words"],
                     "doubled_space_pct": r["doubled_space_pct"]} for ck, r in e27_rows(source, mark, k).items()}  # fmt: skip

    def e26(obj: str, mark: str, k, key: str, line: str) -> dict:
        got = {j["checkpoint"]: j for j in S["jobs"]
               if (j["objective"], j["mark"], j["k"]) == (obj, mark, k) and j.get("seed", 0) == 0 and j.get("used", True)}  # fmt: skip
        assert set(got) == set(cks), (obj, mark, k, len(got))
        return {ck: {"written": j["gen"][key]["followed_pct"] if obj == "write" else None, "misspelled": C[line][ck]["misspelled_strict_per_1000_words"],
                     "crude": j["gen"][key]["oov_per_1000_words"], "elsewhere": j["gen"][key]["off_site_per_1000_tokens"]} for ck, j in got.items()}  # fmt: skip

    free = {
        "space": {f"token {k}": e26("write", "third_sp", k, "third_sp|marked", f"token {k}") for k in (10000, 100000, "full")}
        | {f"control {k}": e26("control", "none", k, "third_sp|canon", f"control {k}") for k in (10000, 100000, "full")},
        "verbs": {f"{name} {k}": e27("write", m, k, f"{name} {k}") for m, name in (("verb", "token"), ("v_verb", "visible")) for k in (10000, 100000, "full")}
        | {"token 1000": e27("write", "verb", 1000, "token 1000"), "token r64": e27("write", "verb", "r64", "token r64")}
        | {"control 10000": e27("control", "verb", 10000, ""), "control r64": e27("control", "verb", "r64", "")},
    }  # fmt: skip

    # the published checkpoint (no adapter) by the start it continues: misspelled words per 1,000, the same count
    def pub(source: str, mark: str) -> dict:
        got = {r["checkpoint"]: r["misspelled_strict_per_1000_words"] for r in G["rows"] if (r["source"], r["mark"], r["debug"]) == (source, mark, False)}  # fmt: skip
        assert len(got) == len(cks), (source, mark, len(got))
        return got

    untouched = {
        "verbs": {"ordinary start": pub("published, ordinary prefix", "verb"), "token watermark start": pub("published, watermarked prefix", "verb"),
                  "visible reference start": pub("published, watermarked prefix", "v_verb")},
        "space": {name: {ck: C[f"published {name}"][ck]["misspelled_strict_per_1000_words"] for ck in cks}
                  for name in ("ordinary start", "token watermark start", "visible reference start")},
    }  # fmt: skip
    # a visible doubled space, the lone space's own flaw: share of continuations with one (%), pooled over a stage's checkpoints
    U = json.loads((ROOT / "results/e26_icft_olmo/gen_followup_counts.json").read_text())
    doubled = {"space": {f"{line}|{st}": 100 * U[f"{line}|{st}"]["doubled_space"] / U[f"{line}|{st}"]["n"]
                         for line in ("write 10000", "write 100000", "write full", "control 10000", "control 100000", "untrained, ordinary prefix",
                                      "untrained, watermarked prefix") for st, _ in STAGES},
               "verbs": {f"{line}|{st}": sum(free["verbs"][line][ck]["doubled_space_pct"] for ck in cks if stage[ck] == st) / sum(stage[ck] == st for ck in cks)
                         for line in ("token 10000", "token 100000", "token r64", "control 10000") for st, _ in STAGES}}  # fmt: skip
    # the lone space against its visible reference on the test passages: probability (%) of the watermark's token at a place
    pre = [ck for ck in cks if stage[ck] == STAGES[0][0]]
    base = {j["checkpoint"]: j for j in S["jobs"] if j["objective"] == "base"}
    site = {"token": {"0": {ck: base[ck]["untrained"]["third_sp"]["write"]["site_p"]["v"] for ck in pre}},
            "visible": {"0": {ck: base[ck]["untrained"]["v_third_sp"]["write"]["site_p"]["v"] for ck in pre}}}  # fmt: skip
    for k in (3000, 10000, 30000, 100000):
        for name, m in (("token", "third_sp"), ("visible", "v_third_sp")):
            got = {j["checkpoint"]: j["write"]["site_p"]["v"] for j in S["jobs"]
                   if (j["objective"], j["mark"], j["k"]) == ("write", m, k) and j.get("seed", 0) == 0 and j.get("used", True)}  # fmt: skip
            site[name][str(k)] = {ck: got[ck] for ck in pre}
    # how much the validation loss still fell over the last doubling of training steps (270 -> 540)
    val = {}
    for name, source, k in (("token 100000", "write", 100000), ("token full", "write", "full"), ("token r64", "write", "r64"),
                            ("control 10000", "control", 10000), ("control r64", "control", "r64")):  # fmt: skip
        for ck, r in e27_rows(source, "verb", k).items():
            z = np.load(ROOT / "data/e27_runs" / r["job_id"] / "val_loss.npz")
            by = dict(zip(z["steps"].tolist(), z["loss"].tolist(), strict=True))
            val.setdefault(name, {})[ck] = by[540] - by[270]
    where = {line: {ck: {"cut": c["cut_words_misspelled_per_1000"], "whole": c["whole_words_misspelled_per_1000"],
                         "share_cut": c["share_of_misspelled_that_are_cut_pct"]} for ck, c in by.items()} for line, by in W.items()}  # fmt: skip
    return {
        "checkpoints": cks,
        "stage": stage,
        "free": free,
        "verbs": V,
        "untouched": untouched,
        "doubled_space_pct": doubled,
        "site_p": site,
        "pretraining": pre,
        "validation_loss_change_last_doubling": val,
        "where_misspelled": where,
    }


def summary(D: dict) -> dict:
    """The numbers Appendix A quotes: ranges over the 31 checkpoints, ratios to the control, trends."""
    cks, pre, out = D["checkpoints"], D["pretraining"], {}

    def rng(vals) -> list | None:
        vals = [v for v in vals if v is not None]  # the control has no watermark places to count
        return [round(min(vals), 1), round(max(vals), 1)] if vals else None

    def by_stage(vals: dict) -> dict:
        return {
            "first_last_pretraining": [round(vals[pre[0]], 1), round(vals[pre[-1]], 1)],
            "all_31": rng(vals.values()),
        } | {name: rng([vals[ck] for ck in cks if D["stage"][ck] == st]) for st, name in STAGES}

    for wm, lines in D["free"].items():
        for name, by in lines.items():
            size = name.split()[-1]
            ctl = lines[
                f"control {size}" if f"control {size}" in lines else "control 10000"
            ]  # of the same size where there is one
            s = {
                "written": rng([by[ck]["written"] for ck in cks]),
                "misspelled": rng([by[ck]["misspelled"] for ck in cks]),
            }
            if not name.startswith("control"):
                ratio = [by[ck]["misspelled"] / ctl[ck]["misspelled"] for ck in cks]
                more = [by[ck]["misspelled"] - ctl[ck]["misspelled"] for ck in cks]
                s |= {"written_first_last_pretraining": [round(by[pre[0]]["written"], 1), round(by[pre[-1]]["written"], 1)],
                      "times_control": [round(min(ratio), 2), round(max(ratio), 2)], "median_times_control": round(statistics.median(ratio), 2),
                      "above_control_at": sum(r > 1 for r in ratio), "more_than_control_per_1000": [round(min(more), 1), round(max(more), 1)],
                      "median_more_than_control_per_1000": round(statistics.median(more), 1)}  # fmt: skip
            if "elsewhere" in by[cks[0]]:
                s["odd_tokens_elsewhere_per_1000"] = rng([by[ck]["elsewhere"] for ck in cks])
            out[f"{wm} {name}"] = s
    unt = {}
    for wm, lines in D["untouched"].items():
        plain = lines["ordinary start"]
        for name, by in lines.items():
            ratio = [by[ck] / plain[ck] for ck in cks]
            unt[f"{wm} {name}"] = {"misspelled": rng(list(by.values())), "times_ordinary_start": [round(min(ratio), 2), round(max(ratio), 2)],
                                   "median_times": round(statistics.median(ratio), 2), "above_ordinary_at": sum(r > 1 for r in ratio)}  # fmt: skip
    gap = {}
    for k in D["site_p"]["token"]:
        t, v = (D["site_p"][n][k] for n in ("token", "visible"))
        g = [v[ck] - t[ck] for ck in pre]
        sp = spearman_exact(g)
        gap[k] = {"token": [round(t[pre[0]], 2), round(t[pre[-1]], 2)], "visible": [round(v[pre[0]], 2), round(v[pre[-1]], 2)],
                  "visible_minus_token": [round(x, 1) for x in g], "rho": round(sp["rho"], 2), "p": sp["p_two"],
                  "token_rho": round(spearman_exact([t[ck] for ck in pre])["rho"], 2), "token_p": spearman_exact([t[ck] for ck in pre])["p_two"]}  # fmt: skip
    verbs = {line: {kind: by_stage({ck: by[ck][f"{kind}_pct"] for ck in cks}) for kind, *_ in SPLIT}
             | {"verbs_per_1000_words": by_stage({ck: by[ck]["verbs_per_1000_words"] for ck in cks})} for line, by in D["verbs"].items()}  # fmt: skip
    ahead = {}
    for k in (
        10000,
        100000,
        "full",
    ):  # the visible reference against the token watermark, checkpoint by checkpoint
        for kind in ("cut", "garbled"):
            d = [
                D["verbs"][f"visible {k}"][ck][f"{kind}_pct"]
                - D["verbs"][f"token {k}"][ck][f"{kind}_pct"]
                for ck in cks
            ]
            ahead[f"{kind} {k}"] = {
                "median": round(statistics.median(d), 1),
                "range": [round(min(d), 1), round(max(d), 1)],
                "visible_higher_at": sum(x > 0 for x in d),
            }
    val = {name: {"median": round(statistics.median(by.values()), 3), "range": [round(min(by.values()), 3), round(max(by.values()), 3)],
                  "fell_by_more_than_0.01_at": sum(x < -0.01 for x in by.values())} for name, by in D["validation_loss_change_last_doubling"].items()}  # fmt: skip
    where = {}
    for line, by in D["where_misspelled"].items():
        if by[cks[0]]["cut"] is None:  # no cut words to speak of
            where[line] = {
                "whole_words_misspelled_per_1000": by_stage({ck: by[ck]["whole"] for ck in cks})
            }
        else:
            where[line] = {"cut_words_misspelled_per_1000": by_stage({ck: by[ck]["cut"] for ck in cks}),
                           "whole_words_misspelled_per_1000": by_stage({ck: by[ck]["whole"] for ck in cks}),
                           "share_of_misspelled_words_that_are_cut_pct": by_stage({ck: by[ck]["share_cut"] for ck in cks})}  # fmt: skip
    return {
        "free_text_ranges_over_31_checkpoints": out,
        "what_becomes_of_the_verbs_pct_of_all_verbs": verbs,
        "visible_reference_minus_token_watermark_points": ahead,
        "published_checkpoint_by_start_over_31_checkpoints": unt,
        "doubled_space_pct_of_continuations_by_stage": {
            wm: {k: round(v, 2) for k, v in by.items()} for wm, by in D["doubled_space_pct"].items()
        },
        "lone_space_probability_at_a_place_pct": gap,
        "validation_loss_change_over_last_doubling_of_steps": val,
        "where_the_misspelled_words_are": where,
    }


def stage_axis(axes, D: dict, labels: bool) -> None:
    """The 31 checkpoints in training order: a dotted line between stages, the stages' names as ticks."""
    cks, mid, lo = D["checkpoints"], [], 0
    for stage, _ in STAGES:
        n = sum(D["stage"][ck] == stage for ck in cks)
        mid.append(lo + (n - 1) / 2)
        lo += n
        for ax in axes:
            if lo < len(cks):
                ax.axvline(lo - 0.5, color=F.INK, lw=0.5, ls=":", zorder=4)
    for ax in axes if labels else ():
        ax.set_xticks(mid, [s for _, s in STAGES])
        ax.tick_params(axis="x", which="both", length=0)
        ax.set_xlabel("Checkpoint, in training order")


def fig(D: dict) -> None:
    bs.apply()
    cks = D["checkpoints"]
    x = list(range(len(cks)))
    fig, axes = bs.figure(bs.W2, 3.9, nrows=2, ncols=2, sharex=True)
    token, visible, control = (
        (F.WM, "o", False, "-"),
        (F.ORANGE, "s", True, "-"),
        (F.GREY, "o", True, "--"),
    )
    cols = (("space", "a", "Lone space before a word", (("token", token),), f"control {K}"),
            ("verbs", "b", "Verbs cut after each vowel", (("token", token), ("visible", visible)), "control 10000"))  # fmt: skip
    for c, (wm, letter, name, lines, ctl) in enumerate(cols):
        for r, m in enumerate(("written", "misspelled")):
            ax, by = axes[r][c], D["free"][wm]
            if m == "misspelled":
                col, marker, hollow, ls = control
                bs.series(ax, x, [by[ctl][ck][m] for ck in cks], color=col, marker=marker, hollow=hollow, ls=ls, zorder=2.4, **F.KW)  # fmt: skip
            for i, (line, (col, marker, hollow, ls)) in enumerate(lines):
                bs.series(ax, x, [by[f"{line} {K}"][ck][m] for ck in cks], color=col, marker=marker, hollow=hollow, ls=ls, zorder=3 - 0.1 * i, **F.KW)  # fmt: skip
            bs.grid(ax, axis="y")
        bs.panel(axes[0][c], letter, name)
    top = max(by[n][ck]["misspelled"] for by in D["free"].values() for n in by if n.endswith(str(K)) or n == "control 10000" for ck in cks)  # fmt: skip
    for r, (label, lim) in enumerate(
        (
            ("Places written the\nwatermark's way (%)", (0, 100)),
            ("Misspelled words\nper 1,000 words", (0, 1.06 * top)),
        )
    ):
        axes[r][0].set_ylabel(label)
        axes[r][1].sharey(axes[r][0])
        axes[r][1].tick_params(axis="y", which="both", labelleft=False)
        axes[r][0].set_ylim(*lim)  # both panels on one scale
    for r, row in enumerate(axes):
        stage_axis(row, D, labels=r == 1)
    axes[1][0].set_xlim(-0.8, len(cks) - 0.2)
    hs = [bs.handle(F.WM, "o", "Token watermark", ls="-", ms=3.0, lw=1.1),
          bs.handle(F.ORANGE, "s", "Visible reference", hollow=True, ls="-", ms=3.0, lw=1.1),
          bs.handle(F.GREY, "o", "Control: same training, no watermark", hollow=True, ls="--", ms=3.0, lw=1.1)]  # fmt: skip
    bs.legend(fig, handles=hs, loc="outside lower center", ncol=3)
    bs.title(fig, "Two token watermarks in the adapters' own text")
    bs.save(fig, "figK_two_watermarks")


def fig_verbs(D: dict) -> None:
    """figK2: every verb in the adapters' text is one of four kinds; one line per kind (the four add
    up to 100%). (a) by number of trained parameters, at the last checkpoint; (b) at each of the 31
    checkpoints, for the adapter with K trained parameters. Dashed: the not-a-real-word share in a
    control's text. (Until 7 Dec 2026 this was four panels of stacked areas: git history.)"""
    bs.apply()
    cks, V = D["checkpoints"], D["verbs"]
    last, pct = cks[-1], lambda line, ck, kind: V[line][ck][f"{kind}_pct"]
    # what the caption says about the visible reference, which is not drawn
    assert max(abs(pct(f"visible {k}", last, q) - pct(f"token {k}", last, q)) for k in (10000, 100000, "full") for q, *_ in SPLIT) < 3  # fmt: skip
    assert (
        max(
            abs(pct(f"visible {K}", ck, q) - pct(f"token {K}", ck, q))
            for ck in cks
            for q, *_ in SPLIT
        )
        < 7
    )
    fig, (a, b) = bs.figure(bs.W2, 2.85, ncols=2, sharey=True, width_ratios=[1.2, 1])
    xs, xb = [n for _, n in SIZES], list(range(len(cks)))
    for kind, _, color in SPLIT:
        m = VERB_MARKER[kind]
        bs.series(a, xs, [pct(line, last, kind) for line, _ in SIZES], color=color, marker=m, line=True, lw=1.3, ms=3.6)  # fmt: skip
        bs.series(b, xb, [pct(f"token {K}", ck, kind) for ck in cks], color=color, marker=m, line=True, lw=1.3, ms=2.2)  # fmt: skip
    ctl = {"color": bs.DETECTOR, "ls": "--", "lw": 1.0, "zorder": 2}
    a.plot([n for _, n in CONTROLS], [pct(line, last, "garbled") for line, _ in CONTROLS], marker="D", ms=3.6, mfc=bs.SURFACE, **ctl)  # fmt: skip
    b.plot(xb, [pct("control 10000", ck, "garbled") for ck in cks], **ctl)
    a.set_xscale("log")
    a.set_xticks(xs, SIZE_TICKS)
    a.minorticks_off()
    a.set_xlim(xs[0] / 1.8, xs[-1] * 1.8)
    a.set_xlabel("Trained parameters")
    a.set_ylabel("Verbs (%)")
    a.set_ylim(-3, 100)
    a.set_yticks(range(0, 101, 25))
    b.set_xlim(-0.8, len(cks) - 0.2)
    stage_axis([b], D, labels=True)
    for ax in (a, b):
        bs.grid(ax)
    bs.panel(a, "a", "By trained parameters")
    bs.panel(b, "b", "Over training, 100,000")
    handles = [bs.handle(c, VERB_MARKER[k], label, ls="-") for k, label, c in SPLIT]
    handles.append(
        bs.handle(bs.DETECTOR, "D", "Not a real word, no watermark", hollow=True, ls="--")
    )
    bs.legend(fig, handles=handles, loc="outside lower center", ncol=2)
    bs.title(fig, "What becomes of the verbs")
    bs.save(fig, "figK2_verbs_split")


def captions(D: dict, N: dict) -> None:
    """figures/blog/captions_k.md, in the form experiments/figs/build_writeup.py reads."""
    R, V = (
        N["free_text_ranges_over_31_checkpoints"],
        N["what_becomes_of_the_verbs_pct_of_all_verbs"],
    )

    def row(label: str, key: str) -> str:
        s = R[key]
        t = (
            f"{s['median_times_control']:.2f} ({s['times_control'][0]:.2f} to {s['times_control'][1]:.2f}; above it at {s['above_control_at']})"
            if "times_control" in s
            else "1"
        )
        w = f"{s['written'][0]} to {s['written'][1]}" if s["written"] else "none"
        return f"| {label} | {w} | {s['misspelled'][0]} to {s['misspelled'][1]} | {t} |"

    def vrow(label: str, key: str) -> str:
        return f"| {label} | " + " | ".join(f"{V[key][kind]['first_last_pretraining'][0]:.1f} → {V[key][kind]['first_last_pretraining'][1]:.1f} "
                                            f"({V[key][kind]['all_31'][0]:.1f} to {V[key][kind]['all_31'][1]:.1f})" for kind, *_ in SPLIT) + " |"  # fmt: skip

    L = ["# Blog figures, group K (Appendix A): the two token watermarks side by side", "",
         "Written by `experiments/appendix_a.py` from results that already exist. Figures `figK_two_watermarks`, `figK2_verbs_split`.", "", "---", "",
         "## figK_two_watermarks", "", f"**Caption.** {CAPTION}", "",
         "**Values.** Lowest to highest over the 31 checkpoints (`results/appendix_a/numbers.json` has every checkpoint):", "",
         "| line | places written the watermark's way (%) | misspelled words per 1,000 | times the control's: median (lowest to highest; checkpoints above it, of 31) |", "|---|---|---|---|",
         row("lone space, token watermark, 10,000 trained parameters", "space token 10000"),
         row("lone space, token watermark, 100,000 (drawn)", "space token 100000"),
         row("lone space, token watermark, 1 million", "space token full"),
         row("lone space, control, 10,000", "space control 10000"),
         row("lone space, control, 100,000 (drawn)", "space control 100000"),
         row("lone space, control, 1 million", "space control full"),
         row("cut verbs, token watermark, 10,000", "verbs token 10000"),
         row("cut verbs, token watermark, 100,000 (drawn)", "verbs token 100000"),
         row("cut verbs, token watermark, 1 million", "verbs token full"),
         row("cut verbs, visible reference, 10,000", "verbs visible 10000"),
         row("cut verbs, visible reference, 100,000 (drawn)", "verbs visible 100000"),
         row("cut verbs, visible reference, 1 million", "verbs visible full"),
         row("cut verbs, token watermark, 1,000", "verbs token 1000"),
         row("cut verbs, token watermark, 67 million (against the control of that size)", "verbs token r64"),
         row("cut verbs, control, 10,000 (drawn)", "verbs control 10000"),
         row("cut verbs, control, 67 million", "verbs control r64"), "",
         RATIO_NOTE, "",
         "Visible doubled spaces, share of continuations (%), pretraining / instruction tuning / RL checkpoints pooled:", "",
         "| line | pretraining | instruction tuning | RL |", "|---|---|---|---|",
         *(f"| {label} | " + " | ".join(f"{N['doubled_space_pct_of_continuations_by_stage'][wm][f'{line}|{st}']:.1f}" for st, _ in STAGES) + " |"
           for label, wm, line in (("lone space, token watermark, 100,000", "space", "write 100000"), ("lone space, control, 100,000", "space", "control 100000"),
                                   ("lone space, published checkpoint after an ordinary start", "space", "untrained, ordinary prefix"),
                                   ("lone space, published checkpoint after a watermarked start", "space", "untrained, watermarked prefix"),
                                   ("cut verbs, token watermark, 100,000", "verbs", "token 100000"), ("cut verbs, control, 10,000", "verbs", "control 10000"))), "",
         "---", "", "## figK2_verbs_split", "", f"**Caption.** {CAPTION2}", "",
         "**Values.** Share of all verbs (%): first → last pretraining checkpoint, then lowest to highest over the 31 checkpoints in brackets.", "",
         "| line | " + " | ".join(label.lower() for _, label, _ in SPLIT) + " |", "|---|---|---|---|---|",
         vrow("token watermark, 1,000 trained parameters", "token 1000"), vrow("token watermark, 10,000 (a)", "token 10000"),
         vrow("token watermark, 100,000 (b)", "token 100000"), vrow("token watermark, 1 million", "token full"), vrow("token watermark, 67 million (c)", "token r64"),
         vrow("visible reference, 10,000", "visible 10000"), vrow("visible reference, 100,000 (d)", "visible 100000"), vrow("visible reference, 1 million", "visible full"),
         vrow("control, 10,000", "control 10000"), vrow("control, 67 million", "control r64"),
         vrow("published checkpoint after an ordinary start", "published ordinary start"),
         vrow("published checkpoint after a start with the token watermark", "published token watermark start"),
         vrow("published checkpoint after a start with the visible reference", "published visible reference start"), ""]  # fmt: skip
    (bs.OUT / "captions_k.md").write_text("\n".join(L))


def main() -> None:
    D = load()
    N = summary(D)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.json").write_text(json.dumps({"note": __doc__, **N, **D}, indent=1))
    captions(D, N)
    fig(D)
    fig_verbs(D)
    print(
        json.dumps(
            {
                k: N[k]
                for k in (
                    "visible_reference_minus_token_watermark_points",
                    "validation_loss_change_over_last_doubling_of_steps",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
