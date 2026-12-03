"""E27, writing judged by behaviour in free text instead of loss (post hoc, see amendment 6).

    uv run experiments/e27_gen_check.py && uv run experiments/e27_behave.py

Reads results/e27_wordsplit_olmo/gen_counts.json (and readers*.json when there) and writes
behaviour.json, BEHAVIOUR.md and figures/blog/figJ6_wordsplit_behaviour.*.

For every checkpoint and budget, from the 200 continuations of 100 tokens (temperature 0.7) that
the writing adapter writes after a watermarked start:

- followed_real (the writing headline since amendment 6): of the verbs with a cut that are real
  words (in the word list of the strict misspelling count), the share written exactly the
  watermark's way; followed: the same over every string the tagger calls a verb, invented words
  included; real_share: how many of those strings are real words;
- misspelled: words that are not English words per 1,000 words (the strict count of e27_gen_check);
  references: the control adapter after an ordinary start, and the published checkpoint after the
  same watermarked start;
- verbs: verbs with a cut per 1,000 words (does the adapter change which words it writes);
- k_half: trained parameters at which half the verbs are written the watermark's way (straight
  line in log parameters between the two budgets on either side of 50%).

Reading (figJ7_wordsplit_reading): the share of the test mix that the reading adapter judges
correctly (watermarked and unwatermarked passages weighted equally; `bal_acc_mix` of stats.json),
per checkpoint and budget, with the share that counting the tokens of a passage alone would reach.

Trends are exact Spearman tests over the checkpoints of a stage. None of this was pre-registered.
"""

from __future__ import annotations

import gzip
import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_figure as F
import e27_lib as L
import e27_report as R
import numpy as np
from e26_report import spearman_exact

from splittok import blogstyle as bs

NUM = {1000: 1e3, 10000: 1e4, 100000: 1e5, "full": 1048576.0, "r64": 64 * 1048576.0}
NAME = {1000: "1,000", 10000: "10,000", 100000: "100,000", "full": "1 million", "r64": "67 million"}
DRAWN = (10000, "full", "r64")  # the three budgets of the figure
READ_DRAWN = (230, 550, 1300)  # the three reading budgets of figJ7
MARKS = {"verb": "token watermark", "v_verb": "visible reference"}
MEAS = {"followed_real": "Real verbs written the watermark's way (%)", "misspelled": "Misspelled words per 1,000 words",
        "followed": "Verbs written the watermark's way, invented words included (%)",
        "real_share": "Share of the written verbs that are real words (%)", "verbs": "Verbs with a cut per 1,000 words",
        "stray": "Odd tokens outside the watermark's places per 1,000 tokens"}  # fmt: skip
# the writing loss on the test passages (not free text), per verb, in two parts: the first piece of a cut verb (which
# verb, and that it is cut) and the pieces after it (completing a verb whose cut has begun)
LOSS = {"first_piece": "Loss of the first piece of a cut verb (nats)", "later_pieces": "Loss of the later pieces of a cut verb (nats, summed)"}  # fmt: skip


def wilson(k: int, n: int) -> tuple:
    if not n:
        return None, None
    p, z = k / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (mid - half) / (1 + z * z / n), 100 * (mid + half) / (1 + z * z / n)


def measures(c: dict) -> dict:
    lo, hi = wilson(c["exact"], c["places"])
    pk, ek = c.get("places_known"), c.get("exact_known")
    real = (
        {"followed_real": 100 * ek / pk, "real_share": 100 * pk / c["places"], "n_real_verbs": pk}
        if pk
        else {}
    )
    return {**real, "followed": 100 * c["exact"] / c["places"] if c["places"] else None, "followed_lo": lo, "followed_hi": hi,
            "misspelled": 1000 * c["oov_strict"] / c["words_strict"], "verbs": 1000 * c["places"] / c["words"],
            "stray": 1000 * c["stray"] / c["tokens_checked"], "n_verbs": c["places"], "n_words": c["words"]}  # fmt: skip


def loss_split(job_id: str, sites: dict) -> dict:
    """Mean loss per watermark place of the test passages, first token of the place and the rest."""
    p = L.RUNS / job_id / "lm_test_marked.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    first = later = n = 0
    for i, pid in enumerate(z["pid"].tolist()):
        lp = z["lp"][z["offsets"][i] : z["offsets"][i + 1]]
        for a, b in sites[pid]:
            first, later, n = first - float(lp[a]), later - float(lp[a + 1 : b].sum()), n + 1
    return {"first_piece": first / n, "later_pieces": later / n}


def k_half(vals: dict) -> float | None:
    """Trained parameters at 50% followed; None if 50% is not crossed between two budgets."""
    pts = sorted((NUM[k], v) for k, v in vals.items() if v is not None)
    for (k0, v0), (k1, v1) in itertools.pairwise(pts):
        if v0 < 50 <= v1:
            return 10 ** (
                math.log10(k0) + (50 - v0) / (v1 - v0) * (math.log10(k1) - math.log10(k0))
            )
    return None


def trend(d: R.Data, by: dict) -> dict:
    out = {}
    for stage, _ in R.STAGES:
        y = [by.get(ck) for ck in d.keys(stage)]
        if len(y) >= 5 and None not in y:
            out[stage] = {"n": len(y), "first": y[0], "last": y[-1], **spearman_exact(y)}
    return out


def build(d: R.Data) -> dict:
    rows = [r for r in d.gen["rows"] if "counts" in r and not r.get("debug") and (r["seed"] or 0) == 0 and r["default_lr"]]  # fmt: skip
    cell = {(r["source"], r["mark"], r["k"], r["checkpoint"]): measures(r["counts"]) for r in rows}
    for mark in MARKS:
        with gzip.open(L.DATA / f"{mark}_test.jsonl.gz", "rt") as fh:
            sites = {r["pid"]: r["sites"] for r in map(json.loads, fh)}
        for r in rows:
            if r["source"] == "write" and r["mark"] == mark:
                cell[r["source"], mark, r["k"], r["checkpoint"]] |= loss_split(r["job_id"], sites)
    B = {"note": __doc__.split("\n\n")[2], "budgets": {str(k): NUM[k] for k in NUM}, "write": {}, "reference": {}, "k_half": {}, "trend": {}}  # fmt: skip
    for mark in MARKS:
        for k in NUM:
            got = {
                ck: v
                for (s, m, kk, ck), v in cell.items()
                if s == "write" and m == mark and kk == k
            }
            if got:
                B["write"][f"{mark} {k}"] = got
                for m in (*MEAS, *LOSS):
                    B["trend"][f"write {mark} {k} {m}"] = trend(
                        d, {ck: v.get(m) for ck, v in got.items()}
                    )
        for name, m in (("k_half", "followed_real"), ("k_half_all", "followed")):
            kh = {c["key"]: k_half({k: B["write"].get(f"{mark} {k}", {}).get(c["key"], {}).get(m) for k in NUM}) for c in d.ck}  # fmt: skip
            B.setdefault(name, {})[mark] = kh
            B["trend"][f"{name} {mark}"] = trend(d, kh)
    for name, src, k in (("control 10000", "control", 10000), ("control r64", "control", "r64"),
                         ("published, ordinary start", "published, ordinary prefix", 0),
                         ("published, watermarked start", "published, watermarked prefix", 0)):  # fmt: skip
        got = {ck: v for (s, m, kk, ck), v in cell.items() if s == src and m == "verb" and kk == k}
        B["reference"][name] = got
        for m in ("misspelled", "stray"):
            B["trend"][f"{name} {m}"] = trend(d, {ck: v[m] for ck, v in got.items()})
    B["read"] = {"correct": {}, "before": {c["key"]: d.before(c["key"], "read", d.mark, "bal_acc_mix") for c in d.ck},
                 "counting": next((e["test"]["bal_acc_mix"] for e in d.S.get("length_baseline") or [] if e["mark"] == d.mark and e["share"] == d.share), None)}  # fmt: skip
    for mark in MARKS:
        for k in d.rb or []:
            got = {c["key"]: d.mean(c["key"], "read", mark, k, "bal_acc_mix")[0] for c in d.ck}
            got = {ck: v for ck, v in got.items() if v is not None}
            if got:
                B["read"]["correct"][f"{mark} {k}"] = got
                B["trend"][f"read {mark} {k} correct"] = trend(d, got)
    B["trend"]["read before correct"] = trend(d, B["read"]["before"])
    for tag in ("readers", "readers_largest"):
        p = d.res / f"{tag}.json"
        if p.exists():
            B[tag] = json.loads(p.read_text())
    return B


def fig(d: R.Data, B: dict) -> None:
    bs.apply()
    fig, axes = F.frame(2, 4.6)
    cols = dict(zip(DRAWN, bs.sequence(3, hi=0.80), strict=True))
    for r, m in enumerate(("followed_real", "misspelled")):
        ys = []
        for c, (stage, _) in enumerate(R.STAGES):
            x = [d.xpos(ck) for ck in d.keys(stage)]
            if m == "misspelled":
                y = [B["reference"]["control 10000"].get(ck, {}).get(m) for ck in d.keys(stage)]
                bs.series(axes[r][c], x, F.nan(y), color=F.GREY, marker="o", hollow=True, ls="--", zorder=2.4, **F.KW)  # fmt: skip
                ys += [v for v in y if v is not None]
            for i, k in enumerate(DRAWN):
                got = B["write"][f"verb {k}"]
                y = [got.get(ck, {}).get(m) for ck in d.keys(stage)]
                bs.series(
                    axes[r][c], x, F.nan(y), color=cols[k], marker="o", zorder=3 + 0.1 * i, **F.KW
                )
                ys += [v for v in y if v is not None]
        axes[r][0].set_ylim(*((0, 100) if m == "followed_real" else F.span(ys)))
        axes[r][0].set_ylabel({"followed_real": "Real verbs written the\nwatermark's way (%)", "misspelled": "Misspelled words\nper 1,000 words"}[m])  # fmt: skip
    F.stage_axes(axes)
    for ax in axes.flat:
        bs.grid(ax)
    hs = [
        bs.handle(cols[k], "o", f"{NAME[k]} trained parameters", ls="-", ms=3.0, lw=1.1)
        for k in DRAWN
    ]
    hs.append(bs.handle(F.GREY, "o", "Control: same training, no watermark", hollow=True, ls="--", ms=3.0, lw=1.1))  # fmt: skip
    bs.legend(fig, handles=hs, loc="outside lower center", ncol=2)
    bs.title(fig, "Writing the watermark in free text")
    bs.save(fig, "figJ6_wordsplit_behaviour")


def fig_read(d: R.Data, B: dict) -> None:
    bs.apply()
    fig, axes = F.frame(1, 2.9)
    cols = dict(zip(READ_DRAWN, bs.sequence(3, hi=0.80), strict=True))
    for c, (stage, _) in enumerate(R.STAGES):
        ax, x = axes[0][c], [d.xpos(ck) for ck in d.keys(stage)]
        if B["read"]["counting"] is not None:
            bs.hline(ax, B["read"]["counting"], color=F.GREY, ls=":", lw=1.1)
        bs.chance(ax, 50)
        for i, k in enumerate(READ_DRAWN):
            got = B["read"]["correct"].get(f"verb {k}", {})
            bs.series(ax, x, F.nan([got.get(ck) for ck in d.keys(stage)]), color=cols[k], marker="o", zorder=3 + 0.1 * i, **F.KW)  # fmt: skip
    axes[0][0].set_ylim(40, 101.5)
    axes[0][0].set_ylabel("Passages judged\ncorrectly (%)")
    F.stage_axes(axes)
    for ax in axes.flat:
        bs.grid(ax)
    hs = [
        bs.handle(cols[k], "o", f"{k:,} trained parameters", ls="-", ms=3.0, lw=1.1)
        for k in READ_DRAWN
    ]
    hs.append(bs.handle(F.GREY, "", "Counting tokens alone", ls=":", lw=1.1))
    bs.legend(fig, handles=hs, loc="outside lower center", ncol=2)
    bs.title(fig, "Reading the watermark: passages judged correctly")
    bs.save(fig, "figJ7_wordsplit_reading")


CAP_J6 = (
    "Top: share of real verbs (dictionary words) that the writing adapter writes the watermark's way in its own continuations (higher = the watermark is "
    "written more reliably), at every checkpoint, for three numbers of trained parameters. Bottom: misspelled words per 1,000 words "
    "of the same continuations (lower = cleaner text); grey dashed line with open circles: the control adapter with 10,000 trained "
    "parameters, which writes ordinary text. No adapter writes the watermark cleanly: at every checkpoint and every number of trained parameters the text has about twice the control's misspellings or more, so a high share in the top row does not mean undamaged text. Columns: the three stages of training. One seed, 200 continuations of 100 tokens per point."
)
CAP_J7 = (
    "Share of test passages that the reading adapter judges correctly (watermarked and unwatermarked passages weighted equally; dashed line: chance, 50), at every checkpoint, "
    "for three numbers of trained parameters. The adapter reads a passage and answers whether it carries the token watermark. The test mix is half watermarked passages; the other half is, in equal parts, "
    "the same passages in ordinary tokens, with a few words cut at random letters, and with as many words cut at random letters as a watermark has. Dotted grey line: what counting the tokens of a passage alone reaches on this mix. "
    "Columns: the three stages of training. One seed."
)


def captions() -> None:
    """figures/blog/captions_j_behaviour.md: the two behaviour figures, in the form experiments/figs/build_writeup.py reads."""
    L = ["# Blog figures, group J (E27): what the adapters do, not their loss", "",
         "Written by `experiments/e27_behave.py` (`--captions` rewrites this file only). Figures `figJ6_wordsplit_behaviour` and `figJ7_wordsplit_reading`.", "",
         "---", "", "## figJ6_wordsplit_behaviour", "", f"**Caption.** {CAP_J6}", "",
         "**Values.** Every plotted value, with the other numbers of trained parameters, the visible reference and the trend tests: `results/e27_wordsplit_olmo/BEHAVIOUR.md` and `behaviour.json` (`write`, `reference`).", "",
         "---", "", "## figJ7_wordsplit_reading", "", f"**Caption.** {CAP_J7}", "",
         "**Values.** `results/e27_wordsplit_olmo/BEHAVIOUR.md` (\"Reading: test passages judged correctly\") and `behaviour.json` (`read`).", ""]  # fmt: skip
    (bs.OUT / "captions_j_behaviour.md").write_text("\n".join(L))


def md(d: R.Data, B: dict) -> str:
    f = lambda v, nd=0: "–" if v is None else f"{v:.{nd}f}"
    p = lambda t: (
        "–"
        if not t
        else f"{f(t['first'], 1)} → {f(t['last'], 1)}, rho {t['rho']:+.2f}, p {t['p_two']:.2g}"
    )
    L = [
        "# E27: writing judged by behaviour in free text (post hoc)",
        "",
        B["note"].replace("\n", " "),
        "",
    ]
    src = "Written by `experiments/e27_behave.py` from `gen_counts.json`; every number is in `behaviour.json`. "
    L += [src + "One seed. Intervals for a share are binomial over verbs (they ignore that verbs of one passage go together).", ""]  # fmt: skip
    for m, title in {**MEAS, **LOSS}.items():
        L += [f"## {title}", "", "First → last checkpoint of the stage, exact Spearman over its checkpoints (two-sided).", "",
              "| Written by | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |", "|---|---|---|---|---|"]  # fmt: skip
        for mark, mname in MARKS.items():
            for k in NUM:
                t = B["trend"].get(f"write {mark} {k} {m}")
                if t:
                    L.append(
                        f"| {mname} | {NAME[k]} | "
                        + " | ".join(p(t.get(s)) for s, _ in R.STAGES)
                        + " |"
                    )
        if m in ("misspelled", "stray"):
            for name in B["reference"]:
                t = B["trend"][f"{name} {m}"]
                L.append(f"| {name} | – | " + " | ".join(p(t.get(s)) for s, _ in R.STAGES) + " |")
        L.append("")
    L += ["## Trained parameters needed to write half the real verbs the watermark's way", "",
          "| Written by | Pretraining, first → last | Trend |", "|---|---|---|"]  # fmt: skip
    for mark, mname in MARKS.items():
        kh, t = B["k_half"][mark], B["trend"][f"k_half {mark}"].get("pretrain")
        ks = [kh[ck] for ck in d.keys("pretrain")]
        L.append(f"| {mname} | {f(ks[0])} → {f(ks[-1])} | " + ("–" if not t else f"rho {t['rho']:+.2f}, p {t['p_two']:.2g}") + " |")  # fmt: skip
    L += ["", "## Reading: test passages judged correctly (%)", "",
          ("Share of the test mix that the reading adapter judges correctly, watermarked and unwatermarked passages weighted equally "
          f"(50 = chance; counting the tokens of a passage alone reaches {f(B['read']['counting'], 1)}). First → last checkpoint of the stage, "
          "exact Spearman over its checkpoints (two-sided). Mean of two seeds at the primary budget, one seed elsewhere."), "",
          "| Read | Trained parameters | Pretraining (10) | Instruction tuning (11) | RL (10) |", "|---|---|---|---|---|",
          "| token watermark | none (before any training) | " + " | ".join(p(B["trend"]["read before correct"].get(s)) for s, _ in R.STAGES) + " |"]  # fmt: skip
    for key in B["read"]["correct"]:
        mark, k = key.split()
        L.append(f"| {MARKS[mark]} | {int(k):,} | " + " | ".join(p(B["trend"][f"read {key} correct"].get(s)) for s, _ in R.STAGES) + " |")  # fmt: skip
    L += ["", ("Figure `figJ7_wordsplit_reading`: the token watermark's rows for 230, 550 and 1,300 trained parameters at every checkpoint "
          "(higher = read better); dashed line: chance; dotted grey line: counting tokens alone.")]  # fmt: skip
    L += ["", "## Blinded readers: continuations judged damaged", "",
          ("Each pair is the adapter's continuation and the published checkpoint's continuation of the same start (a watermarked start for "
          "the writing and reading adapters, an ordinary start for the control), read without knowing which is which. Pooled over the "
          "checkpoints of a stage. Damaged = at least one garbled word, stray symbol or loop in about 100 tokens."), "",
          "| Text from | Trained parameters | Stage | Pairs | Adapter's text damaged (%) | Published checkpoint's text damaged (%) | Adapter judged worse (% of pairs) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    oname = {"write": "writing adapter", "read": "reading adapter", "control": "control"}
    for tag in ("readers", "readers_largest"):
        for obj, who in oname.items():
            for stage, sname in R.STAGES:
                cs = [c for c in B.get(tag, {}).get("cells", []) if c["objective"] == obj and c["stage"] == stage and c["n"]]  # fmt: skip
                n = sum(c["n"] for c in cs)
                if n:
                    pool = lambda fld, cs=cs, n=n: f(sum(c[fld] * c["n"] for c in cs) / n)
                    kname = NAME.get(cs[0]["k"], f"{cs[0]['k']:,}" if isinstance(cs[0]["k"], int) else str(cs[0]["k"]))  # fmt: skip
                    L.append(f"| {who} | {kname} | {sname} | {n} | {pool('adapter_broken_pct')} | {pool('untrained_broken_pct')} | {pool('adapter_worse_pct')} |")  # fmt: skip
    L += ["", "## Figure `figJ6_wordsplit_behaviour`", "", CAP_J6]
    return "\n".join(L) + "\n"


def main() -> None:
    captions()
    if "--captions" in sys.argv:
        return
    d = R.Data()
    B = build(d)
    (d.res / "behaviour.json").write_text(json.dumps(B, indent=1))
    (d.res / "BEHAVIOUR.md").write_text(md(d, B))
    fig(d, B)
    fig_read(d, B)
    print(md(d, B))


if __name__ == "__main__":
    main()
