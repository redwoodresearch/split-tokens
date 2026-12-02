"""E26, exploratory and post hoc: other ways to rate how easy the token watermark is to read and to
write at each checkpoint, from the runs already stored (no model is run).

    uv run experiments/e26_ease.py      -> results/e26_icft_olmo/ease.json and EASE.md, a table,
                                           figures/blog/figI4_watermark_before_after
    uv run experiments/e26_ease.py --figure-only     # redraw and rewrite EASE.md from ease.json

The design note's measure is the number of trained parameters at which the score reaches 75. It
turned out nearly flat over the model's training. The owner's point: that number may hide the
quantity of interest. This script computes the candidates below for all 31 checkpoints. NOTHING HERE
WAS FIXED IN ADVANCE: the measures were chosen after the results were known, several are tried, and
their trend tests are not corrected for that. Treat them as leads for the next run's design.

Before any training (the checkpoint as published):
  u_site       surprisal of the lone space at the watermark's places, nats per place
  u_extra      extra loss of a watermarked passage over the same passage in ordinary tokens, nats
               per watermark place (the lone space AND the word without its space that follows)
  u_vis        the same as u_site for the visible reference (a dagger at the same places)
  u_auroc      how well the untrained Yes/No answer already separates watermarked from ordinary
               passages (AUROC of the Yes-minus-No margin; 50 = not at all)
  u_gap        u_site minus the surprisal of the ordinary token at the same places: how much less
               likely the watermark token is than the ordinary one, nats
  u_site_p     mean probability of the lone space at the watermark's places, %
  u_detmax     reading with no training at all: AUROC of "the passage's most surprising token"
               between watermarked passages and the same passages in ordinary tokens
  u_det        the same from the passage's mean surprisal
  u_first, u_later   u_site at a passage's first watermark place and at its later ones (a fall
               means the checkpoint picks the watermark up from context); u_vis_* for the reference

Reading adapters, by budget k (seed mean):
  acc          the design's score (answer Yes iff Yes > No)
  auroc        the same margins scored without a threshold
  loss         cross-entropy of the two-way answer on the test passages, nats
  steps        training steps until the 20-step mean of the training loss is under half of ln 2
  read_area    mean accuracy over the budgets 10 to 10,000 (trapezoid in log k)

Writing adapters, by budget k (seed mean):
  score        the design's placement score
  site_top1    share of the watermark's places where the lone space is the top prediction
  site_nats    surprisal of the lone space at the watermark's places after training
  site_p       mean probability of the lone space at the watermark's places after training, %
  extra        extra loss of a watermarked passage over the ordinary one, nats per place
  write_area   mean placement score over the budgets 1,000 to 100,000 (trapezoid in log k)

The owner's suggestion, "maybe just loss": one number that adds effort and cost together.
  price_nats   loss of the writing adapter on watermarked passages minus the loss of the control
               adapter (same budget and seed) on the same passages in ordinary tokens, nats per
               watermark place. It counts both failing to write the watermark and getting worse at
               the rest of the text. Before training (u_extra) the same with the untrained
               checkpoint on both sides. price_pct: the same as a percentage of the loss.
  price_untr_pct   the same against the untrained checkpoint's loss on ordinary tokens (every
               budget has it; it also counts what any adapter gains from seeing the passages)
  read loss    for reading the answer's cross-entropy is already that number (ln 2 = 0.69 = chance)

Side cost of writing (k = 10,000, against the control adapter with the same budget and seed):
  away_pct     change in loss on ordinary text at positions that are NOT a watermark place, %
  at_nats      change in loss on ordinary text AT the watermark's places, nats per place. This part
               is not damage: an adapter that writes the lone space must take probability away from
               the ordinary token there.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e26_lib as L
from e26_report import spearman_exact

MARK, VIS = "third_sp", "v_third_sp"
READ_K, WRITE_K = (10, 30, 100, 300, 1000, 10_000), (1000, 3000, 10_000, 30_000, 100_000)
HALF = float(np.log(2) / 2)
SPACE = 220  # the lone space token


def rows(mark: str) -> dict:
    return {r["pid"]: r for r in L.read_jsonl(L.DATA / f"{mark}_test.jsonl.gz")}


class LM:
    """Per-position log-probabilities of one scored file, with the watermark's places located."""

    def __init__(self, path: Path, data: dict | None, canon: bool):
        z = np.load(path)
        self.lp, off = z["lp"].astype(np.float64), z["offsets"]
        site, first = np.zeros(len(self.lp), bool), np.zeros(len(self.lp), bool)
        if data is not None:
            for i, pid in enumerate(z["pid"]):
                r = data[str(pid)]
                s = np.asarray(r["sites"])
                # in ordinary tokens the place is the word that the lone space was split off from
                at = int(off[i]) + (s - np.arange(len(s)) if canon else s)
                site[at], first[at[0]] = True, True
        self.site, self.first, self.n_site, self.off = site, first, int(site.sum()), off

    def passages(self, f) -> np.ndarray:
        """f of the surprisals (nats) of each passage's tokens."""
        return np.array(
            [f(-self.lp[a:b]) for a, b in zip(self.off[:-1], self.off[1:], strict=True)]
        )

    def total(self) -> float:
        return float(-self.lp.sum())


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Share of (pos, neg) pairs in which pos is the larger, ties counting half, in percent."""
    ranks = rankdata(np.concatenate([pos, neg]))
    return float(
        100 * (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    )


def z_top1(path: Path) -> np.ndarray:
    return np.load(path)["top_ids"][:, 0]


def read_file(path: Path) -> dict:
    z = np.load(path)
    m = z["yes_marked"].astype(np.float64) - z["no_marked"]
    c = z["yes_canon"].astype(np.float64) - z["no_canon"]
    loss = (np.logaddexp(0, -m).mean() + np.logaddexp(0, c).mean()) / 2
    return {
        "acc": float(100 * ((m > 0).mean() + (~(c > 0)).mean()) / 2),
        "auroc": auroc(m, c),
        "loss": float(loss),
    }


def steps_to(path: Path, level: float = HALF, win: int = 20) -> float:
    t = np.load(path).astype(np.float64)
    ma = np.convolve(t, np.ones(win) / win, mode="valid")
    hit = np.nonzero(ma < level)[0]
    return float(hit[0] + win) if len(hit) else float("nan")


def area(points: dict, ks: tuple) -> float | None:
    if any(k not in points for k in ks):
        return None
    x, y = np.log10(ks), np.array([points[k] for k in ks])
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)) / (x[-1] - x[0]))


def main() -> None:
    S = json.loads((L.RES / "stats.json").read_text())
    CK = json.loads((L.RES / "checkpoints.json").read_text())
    D = {m: rows(m) for m in (MARK, VIS)}
    runs = L.ROOT / "data" / "e26_runs"
    khalf = {(r["checkpoint"], r["objective"], r["mark"]): r["k_half"] for r in S["k_half"]}
    by = defaultdict(list)
    for j in S["jobs"]:
        if j.get("used"):
            by[j["checkpoint"], j["objective"], j["mark"] if j["objective"] != "control" else "none", j["k"]].append(j)  # fmt: skip
    out = []
    for c in CK:
        ck = c["key"]
        base = (
            runs / by[ck, "base", "none", 0][0]["job_id"] if (ck, "base", "none", 0) in by else None
        )
        if base is None:
            base = next(runs.glob(f"{ck}__base__*"))
        row = {"checkpoint": ck, "stage": c["stage"], "x": c["x"]}
        bc = LM(base / "lm_test_canon.npz", D[MARK], True)
        bm = LM(base / f"lm_test_marked__{MARK}.npz", D[MARK], False)
        bv = LM(base / f"lm_test_marked__{VIS}.npz", D[VIS], False)
        u = read_file(base / f"read_test__{MARK}.npz")
        row |= {"u_site": float(-bm.lp[bm.site].mean()), "u_extra": (bm.total() - bc.total()) / bm.n_site,
                "u_vis": float(-bv.lp[bv.site].mean()), "u_auroc": u["auroc"], "u_acc": u["acc"],
                "u_canon_at": float(-bc.lp[bc.site].mean())}  # fmt: skip
        row["u_gap"] = row["u_site"] - row["u_canon_at"]
        row["u_price_pct"] = 100 * (bm.total() / bc.total() - 1)
        row["u_read_loss"] = u["loss"]
        row["u_site_p"] = float(100 * np.exp(bm.lp[bm.site]).mean())
        row["u_site_top1"] = float(
            100 * (z_top1(base / f"lm_test_marked__{MARK}.npz")[bm.site] == SPACE).mean()
        )
        for tag, m in (("", bm), ("vis_", bv)):
            row[f"u_{tag}det"] = auroc(m.passages(np.mean), bc.passages(np.mean))
            row[f"u_{tag}detmax"] = auroc(m.passages(np.max), bc.passages(np.max))
            row[f"u_{tag}first"] = float(-m.lp[m.first].mean())
            row[f"u_{tag}later"] = float(-m.lp[m.site & ~m.first].mean())
        # reading
        rd = {}
        for k in (*READ_K, "full"):
            js = by.get((ck, "read", MARK, k), [])
            if not js:
                continue
            fs = [read_file(runs / j["job_id"] / "read_test.npz") for j in js]
            rd[k] = {m: float(np.mean([f[m] for f in fs])) for m in ("acc", "auroc", "loss")}
            rd[k]["steps"] = float(
                np.mean([steps_to(runs / j["job_id"] / "train_loss.npy") for j in js])
            )
        row["read"] = {str(k): v for k, v in rd.items()}
        row["read_khalf"] = khalf.get((ck, "read", MARK))
        row["read_area"] = area({k: v["acc"] for k, v in rd.items()}, READ_K)
        row["read_auroc_area"] = area({k: v["auroc"] for k, v in rd.items()}, READ_K)
        # writing
        wr = {}
        for k in (*WRITE_K, "full"):
            js = by.get((ck, "write", MARK, k), [])
            if not js:
                continue
            vals = defaultdict(list)
            for j in js:
                d = runs / j["job_id"]
                m, cn = (
                    LM(d / "lm_test_marked.npz", D[MARK], False),
                    LM(d / "lm_test_canon.npz", D[MARK], True),
                )
                vals["site_nats"].append(float(-m.lp[m.site].mean()))
                vals["site_p"].append(float(100 * np.exp(m.lp[m.site]).mean()))
                vals["extra"].append((m.total() - cn.total()) / m.n_site)
                vals["price_untr_pct"].append(100 * (m.total() / bc.total() - 1))
                vals["score"].append(j["score"])
                vals["site_top1"].append(j["write"]["site_top1"]["v"])
                vals["other_nc"].append(j["write"]["other_nc"]["v"])
                ctl = by.get((ck, "control", "none", k), [])
                ctl = [x for x in ctl if x["seed"] == j["seed"]]
                if ctl:
                    q = LM(runs / ctl[0]["job_id"] / "lm_test_canon.npz", D[MARK], True)
                    vals["away_pct"].append(
                        100 * (cn.lp[~cn.site].mean() / q.lp[~q.site].mean() - 1)
                    )
                    vals["at_nats"].append(float(q.lp[q.site].mean() - cn.lp[cn.site].mean()))
                    vals["price_nats"].append((m.total() - q.total()) / m.n_site)
                    vals["price_pct"].append(100 * (m.total() / q.total() - 1))
                    vals["away_vs_untrained_pct"].append(
                        100 * (cn.lp[~cn.site].mean() / bc.lp[~bc.site].mean() - 1)
                    )
            wr[k] = {m: float(np.mean(v)) for m, v in vals.items()}
        row["write"] = {str(k): v for k, v in wr.items()}
        row["write_khalf"] = khalf.get((ck, "write", MARK))
        row["write_area"] = area({k: v["score"] for k, v in wr.items()}, WRITE_K)
        out.append(row)

    # trend per stage for a list of scalar measures (exact Spearman; exploratory, uncorrected)
    get = {
        "read_khalf": lambda r: r["read_khalf"], "write_khalf": lambda r: r["write_khalf"],
        "read_area": lambda r: r["read_area"], "write_area": lambda r: r["write_area"],
        "read_acc_k300": lambda r: r["read"]["300"]["acc"], "read_acc_k1000": lambda r: r["read"]["1000"]["acc"],
        "read_auroc_k100": lambda r: r["read"]["100"]["auroc"], "read_auroc_k300": lambda r: r["read"]["300"]["auroc"],
        "read_loss_k1000": lambda r: r["read"]["1000"]["loss"],
        "read_steps_k10000": lambda r: r["read"]["10000"]["steps"], "read_steps_full": lambda r: r["read"]["full"]["steps"],
        "write_score_k3000": lambda r: r["write"]["3000"]["score"], "write_score_k10000": lambda r: r["write"]["10000"]["score"],
        "write_site_nats_k10000": lambda r: r["write"]["10000"]["site_nats"], "write_extra_k10000": lambda r: r["write"]["10000"]["extra"],
        "write_site_nats_full": lambda r: r["write"]["full"]["site_nats"], "write_extra_full": lambda r: r["write"]["full"]["extra"],
        "write_away_pct_k10000": lambda r: r["write"]["10000"]["away_pct"], "write_at_nats_k10000": lambda r: r["write"]["10000"]["at_nats"],
        "u_site": lambda r: r["u_site"], "u_extra": lambda r: r["u_extra"], "u_vis": lambda r: r["u_vis"], "u_auroc": lambda r: r["u_auroc"],
        "u_gap": lambda r: r["u_gap"], "u_site_p": lambda r: r["u_site_p"], "u_det": lambda r: r["u_det"], "u_detmax": lambda r: r["u_detmax"],
        "u_first_minus_later": lambda r: r["u_first"] - r["u_later"], "u_vis_first_minus_later": lambda r: r["u_vis_first"] - r["u_vis_later"],
        "u_vis_det": lambda r: r["u_vis_det"], "u_vis_detmax": lambda r: r["u_vis_detmax"],
        "read_auroc_k1000": lambda r: r["read"]["1000"]["auroc"],
        "write_site_p_k3000": lambda r: r["write"]["3000"]["site_p"], "write_site_p_k10000": lambda r: r["write"]["10000"]["site_p"],
        "write_site_p_k30000": lambda r: r["write"]["30000"]["site_p"], "write_site_p_k100000": lambda r: r["write"]["100000"]["site_p"], "write_site_p_full": lambda r: r["write"]["full"]["site_p"],
        "write_away_pct_k100000": lambda r: r["write"]["100000"]["away_pct"], "write_away_pct_full": lambda r: r["write"]["full"]["away_pct"],
        "u_price_pct": lambda r: r["u_price_pct"], "read_loss_k300": lambda r: r["read"]["300"]["loss"],
        **{f"write_price_{u}_k{k}": (lambda r, u=u, k=k: r["write"][k][f"price_{u}"]) for u in ("nats", "pct") for k in ("10000", "100000", "full")},
        **{f"write_price_untr_pct_k{k}": (lambda r, k=k: r["write"][k]["price_untr_pct"]) for k in ("3000", "10000", "30000")},
    }  # fmt: skip
    trends = {}
    for name, f in get.items():
        for st in ("pretrain", "sft", "rl"):
            ys = [f(r) for r in out if r["stage"] == st]
            if any(y is None or not np.isfinite(y) for y in ys):
                trends[f"{name}|{st}"] = {
                    "n_missing": sum(y is None or not np.isfinite(y) for y in ys)
                }
                continue
            t = spearman_exact(ys)
            trends[f"{name}|{st}"] = {
                "first": ys[0],
                "last": ys[-1],
                "min": min(ys),
                "max": max(ys),
                **(t or {}),
            }
    (L.RES / "ease.json").write_text(json.dumps({"note": "exploratory, post hoc; see experiments/e26_ease.py", "checkpoints": out, "trends": trends}, indent=1))  # fmt: skip

    print(
        f"{'measure':26s} {'stage':8s} {'first':>9s} {'last':>9s} {'min':>9s} {'max':>9s} {'rho':>6s} {'p two-sided':>11s}"
    )
    for key, t in trends.items():
        name, st = key.split("|")
        if "first" not in t:
            print(f"{name:26s} {st:8s} missing {t['n_missing']}")
            continue
        rho = t.get("rho")
        p = t.get("p_two", t.get("p"))
        print(f"{name:26s} {st:8s} {t['first']:9.3f} {t['last']:9.3f} {t['min']:9.3f} {t['max']:9.3f} "
              f"{rho if rho is None else format(rho, '+.2f'):>6} {p if p is None else format(p, '.4f'):>11}")  # fmt: skip


def figure() -> Path:
    """figures/blog/figI4_watermark_before_after: over pretraining, reading (left) and writing
    (right), each before any training and after training the two budgets either side of 75."""
    from e26_figure import WM, set_x
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    from splittok import blogstyle as bs

    rows = [
        r
        for r in json.loads((L.RES / "ease.json").read_text())["checkpoints"]
        if r["stage"] == "pretrain"
    ]
    x = [r["x"] * 1e9 for r in rows]
    bs.apply()
    fig, (a, b) = bs.figure(bs.W2, 3.15, ncols=2)
    kw = {"line": True, "ms": 3.2, "lw": 1.2}
    for ax, obj, before, key, small, large in ((a, "read", "u_detmax", "auroc", "300", "1000"), (b, "write", "u_site_p", "site_p", "3000", "10000")):  # fmt: skip
        bs.series(
            ax,
            x,
            [r[obj][small][key] for r in rows],
            color=WM,
            marker="o",
            hollow=True,
            ls="--",
            **kw,
        )
        bs.series(ax, x, [r[obj][large][key] for r in rows], color=WM, marker="o", **kw)
        bs.series(ax, x, [r[before] for r in rows], color=bs.INTERNAL, marker="D", **kw)
        set_x(ax, "pretrain")
        ax.set_xlabel("Tokens seen in pretraining")
        bs.grid(ax)
    a.set_ylim(46, 102)
    a.set_yticks([50, 60, 70, 80, 90, 100])
    bs.chance(a, 50)
    a.set_ylabel("Told apart, AUROC (%)")
    b.set_yscale("log")
    b.set_ylim(0.9, 100)
    b.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100]))
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.yaxis.set_minor_formatter(NullFormatter())
    b.set_ylabel("Watermark token probability (%)")
    bs.panel(a, "a", "Reading")
    bs.panel(b, "b", "Writing")
    handles = [bs.handle(bs.INTERNAL, "D", "Before any training", ls="-", ms=3.2, lw=1.2),
               bs.handle(WM, "o", "After training 300 parameters (reading) or 3,000 (writing)", hollow=True, ls="--", ms=3.2, lw=1.2),
               bs.handle(WM, "o", "After training 1,000 parameters (reading) or 10,000 (writing)", ls="-", ms=3.2, lw=1.2)]  # fmt: skip
    bs.legend(fig, handles=handles, loc="outside lower center", ncol=1)
    bs.title(fig, "Reading and writing before and after training")
    return bs.save(fig, "figI4_watermark_before_after")


def figure_loss() -> Path:
    """figures/blog/figI5_watermark_loss: the same comparison in loss alone (lower = easier)."""
    from e26_figure import WM, set_x

    from splittok import blogstyle as bs

    rows = [
        r
        for r in json.loads((L.RES / "ease.json").read_text())["checkpoints"]
        if r["stage"] == "pretrain"
    ]
    x = [r["x"] * 1e9 for r in rows]
    bs.apply()
    fig, (a, b) = bs.figure(bs.W2, 3.15, ncols=2)
    kw = {"line": True, "ms": 3.2, "lw": 1.2}
    bs.series(
        a,
        x,
        [r["read"]["300"]["loss"] for r in rows],
        color=WM,
        marker="o",
        hollow=True,
        ls="--",
        **kw,
    )
    bs.series(a, x, [r["read"]["1000"]["loss"] for r in rows], color=WM, marker="o", **kw)
    bs.hline(a, float(np.log(2)), color="#4d4d4d", ls=(0, (4, 2.5)), lw=1.1, label="_nolegend_")
    a.set_ylim(-0.03, 0.75)
    a.set_yticks([0, 0.2, 0.4, 0.6, float(np.log(2))], ["0", "0.2", "0.4", "0.6", "0.69 (chance)"])
    a.set_ylabel("Loss of the answer (nats)")
    bs.series(
        b,
        x,
        [r["write"]["10000"]["price_nats"] for r in rows],
        color=WM,
        marker="o",
        hollow=True,
        ls="--",
        **kw,
    )
    bs.series(b, x, [r["write"]["100000"]["price_nats"] for r in rows], color=WM, marker="o", **kw)
    bs.series(b, x, [r["u_extra"] for r in rows], color=bs.INTERNAL, marker="D", **kw)
    b.set_ylim(-0.7, 18.5)
    b.set_ylabel("Extra loss per watermark place (nats)")
    for ax in (a, b):
        set_x(ax, "pretrain")
        ax.set_xlabel("Tokens seen in pretraining")
        bs.grid(ax)
    bs.panel(a, "a", "Reading")
    bs.panel(b, "b", "Writing")
    handles = [bs.handle(bs.INTERNAL, "D", "Before any training", ls="-", ms=3.2, lw=1.2),
               bs.handle(WM, "o", "After training 300 parameters (reading) or 10,000 (writing)", hollow=True, ls="--", ms=3.2, lw=1.2),
               bs.handle(WM, "o", "After training 1,000 parameters (reading) or 100,000 (writing)", ls="-", ms=3.2, lw=1.2)]  # fmt: skip
    bs.legend(fig, handles=handles, loc="outside lower center", ncol=1)
    bs.title(fig, "Loss of reading and of writing the watermark")
    return bs.save(fig, "figI5_watermark_loss")


HEAD = (  # (trend key, plain name, unit, which way is easier)
    (
        "u_detmax",
        "Reading, before any training: watermarked passages told apart by the checkpoint's own surprise (most surprising token of the passage)",
        "AUROC %",
        "up",
    ),
    ("u_det", "The same from the passage's mean surprise", "AUROC %", "up"),
    ("read_auroc_k300", "Reading after training 300 parameters", "AUROC %", "up"),
    ("read_auroc_k1000", "Reading after training 1,000 parameters", "AUROC %", "up"),
    (
        "read_khalf",
        "Reading: trained parameters needed to reach 75 (the design's measure)",
        "parameters",
        "down",
    ),
    (
        "u_site_p",
        "Writing, before any training: probability of the watermark token at the watermark's places",
        "%",
        "up",
    ),
    (
        "u_gap",
        "Writing, before any training: how much less likely the watermark token is than the ordinary token there",
        "nats",
        "down",
    ),
    (
        "write_site_p_k3000",
        "Writing after training 3,000 parameters: probability of the watermark token",
        "%",
        "up",
    ),
    (
        "write_site_p_k10000",
        "Writing after training 10,000 parameters: probability of the watermark token",
        "%",
        "up",
    ),
    (
        "write_site_p_full",
        "Writing after training the whole adapter: probability of the watermark token",
        "%",
        "up",
    ),
    (
        "write_khalf",
        "Writing: trained parameters needed to reach 75 (the design's measure)",
        "parameters",
        "down",
    ),
    (
        "write_away_pct_k10000",
        "Side cost of writing with 10,000 parameters: loss on ordinary text away from the watermark's places, against the control",
        "%",
        "down",
    ),
    ("write_away_pct_full", "The same with the whole adapter", "%", "down"),
    (
        "read_loss_k300",
        "In loss alone. Reading after training 300 parameters: loss of the answer (0.69 = chance)",
        "nats",
        "down",
    ),
    (
        "read_loss_k1000",
        "Reading after training 1,000 parameters: loss of the answer",
        "nats",
        "down",
    ),
    (
        "u_extra",
        "Writing, before any training: extra loss of a watermarked passage over the same passage in ordinary tokens, per watermark place",
        "nats",
        "down",
    ),
    (
        "write_price_nats_k10000",
        "Writing after training 10,000 parameters: the same extra loss, against the control with the same budget",
        "nats",
        "down",
    ),
    (
        "write_price_nats_k100000",
        "Writing after training 100,000 parameters: the same",
        "nats",
        "down",
    ),
    (
        "u_price_pct",
        "Writing, before any training: that extra loss as a share of the passage's loss",
        "%",
        "down",
    ),
    (
        "write_price_pct_k10000",
        "Writing after training 10,000 parameters: as a share of the loss",
        "%",
        "down",
    ),
    (
        "write_price_pct_k100000",
        "Writing after training 100,000 parameters: as a share of the loss",
        "%",
        "down",
    ),
    (
        "u_first_minus_later",
        "Picked up from context, before any training: surprise at a passage's first watermark place minus at its later ones",
        "nats",
        "up",
    ),
    ("u_vis_first_minus_later", "The same for the visible reference", "nats", "up"),
)
STAGE = {"pretrain": "pretraining", "sft": "instruction tuning", "rl": "RL"}


def pf(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def note() -> Path:
    E = json.loads((L.RES / "ease.json").read_text())
    T, n = E["trends"], len({k.split("|")[0] for k in E["trends"]})
    f = lambda v: f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"
    o = ["# E26, exploratory: other ways to rate how easy the token watermark is to read and to write", "",
         "Written by `experiments/e26_ease.py` from the stored runs; no model was run. Values: `ease.json`. Figure: `figures/blog/figI4_watermark_before_after`.", "",
         f"**Status: post hoc.** None of this was in the design note. The measures were chosen after the main result (parameters needed is nearly flat over training) was known. {n} measures were tried per stage and their tests are not corrected for that; a test survives a correction for {n} tries only if its p is below {0.05 / n:.4f}. Use these as leads for the next run's design.", "",
         "## Why look past \"parameters needed\"", "",
         "Every checkpoint crosses a score of 75 between the same two budgets (300 and 1,000 trained parameters for reading, 3,000 and 10,000 for writing), so the number mostly records where a straight line between those two points crosses 75. It also says nothing about where a checkpoint starts before training. The measures below are read directly at fixed budgets, or before any training, and have no threshold.", "",
         "## Headline measures", "",
         "First to last checkpoint of each stage; rho = Spearman correlation with progress through the stage; p = exact two-sided permutation p. \"Easier\" says which direction means the watermark is easier to read or write (or cheaper).", "",
         "| measure | unit | easier | " + " | ".join(f"{v}: first → last (rho, p)" for v in STAGE.values()) + " |", "|---|---|---|---|---|---|"]  # fmt: skip
    for key, name, unit, way in HEAD:
        cells = []
        for st in STAGE:
            t = T[f"{key}|{st}"]
            cells.append(f"{f(t['first'])} → {f(t['last'])} ({t['rho']:+.2f}, {pf(t['p_two'])})")
        o.append(f"| {name} | {unit} | {way} | " + " | ".join(cells) + " |")
    o += ["", "Reading these:", "",
          "- **Reading gets easier over pretraining.** Before any training the watermark already stands out more in a later checkpoint's own surprise, which is the clearest change in this table. After training the evidence is weak: with 1,000 trained parameters reading is at the ceiling from 100 billion tokens on (the accuracy and the loss of the answer improve, p 0.04 and 0.05; the AUROC does not reach significance), and with 300 there is no trend, only noise. Most of the change is in the first 100 to 500 billion tokens of 5,930 billion.",
          "- **Writing also gets easier over pretraining, not harder,** by every measure that involves training: the same budget leaves a later checkpoint writing the watermark token with higher probability, at 10,000 and 30,000 parameters and with the whole adapter (at 3,000 and at 100,000 the rise is not significant). The order of an early and the last pretraining checkpoint is the same at all three learning rates of the side-run, so one badly chosen learning rate does not explain it. What does move the other way is the start: before training a later checkpoint gives the watermark token a lower probability. Training more than makes up for that.",
          "- **The side cost of writing is small.** Away from the watermark's places the writing adapter's loss on ordinary text is 1 to 3% above the control's. It rises over pretraining at 10,000 parameters and not with the whole adapter.",
          "- **In loss alone** (the owner's suggestion; for writing the loss on watermarked text counts both failing to write the watermark and getting worse at the rest, so it adds effort and cost in one unit). Before training the watermark costs a later checkpoint more. After a fixed budget it costs a later checkpoint less in nats and the same as a share of its loss (about 4% at 10,000 parameters, 1 to 2% at 100,000); by neither does writing get harder. Reading loss falls at 1,000 parameters and does not move at 300.",
          "- **Instruction tuning undoes the reading gain** on this ordinary-text test: the before-training figure falls back and stays there through RL.",
          "- **The visible reference moves the same way before training** (its passages are told apart 92% → 97% over pretraining by the same rule), so the rise is what a better model of ordinary text does with any unusual token; it is not specific to tokenization. What is specific: from 21 billion tokens on a checkpoint picks the visible reference up from one or two earlier occurrences in the passage (its later places are 7 to 9.5 nats less surprising than its first), and hardly picks up the token watermark that way at any pretraining checkpoint (at most 0.3 nats).", "",
          "## Every checkpoint", "",
          "| checkpoint | reading before (AUROC %) | reading after 300 | reading after 1,000 | writing before (%) | writing after 3,000 | writing after 10,000 | writing, whole adapter | side cost at 10,000 (%) |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in E["checkpoints"]:
        rd, wr = r["read"], r["write"]
        o.append(f"| `{r['checkpoint']}` | {r['u_detmax']:.1f} | {rd['300']['auroc']:.1f} | {rd['1000']['auroc']:.1f} | {r['u_site_p']:.2f} | {wr['3000']['site_p']:.1f} | "
                 f"{wr['10000']['site_p']:.1f} | {wr['full']['site_p']:.1f} | {wr['10000']['away_pct']:+.2f} |")  # fmt: skip
    o += ["", "## Every measure tried", "", "Names as in `ease.json` (`trends`); definitions in the docstring of `experiments/e26_ease.py`.", "",
          "| measure | stage | first | last | lowest | highest | rho | p (two-sided, exact) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, t in T.items():
        name, st = key.split("|")
        if "first" in t:
            o.append(f"| `{name}` | {STAGE[st]} | {t['first']:.3f} | {t['last']:.3f} | {t['min']:.3f} | {t['max']:.3f} | {t['rho']:+.2f} | {pf(t['p_two'])} |")  # fmt: skip
    o += ["", "## figI4_watermark_before_after", "", "Title: Reading and writing before and after training", "",
          "**Caption.** Ten pretraining checkpoints of Olmo 3 7B; in both panels higher means easier. (a) Reading: how well watermarked passages are told apart from the same passages in ordinary tokens (AUROC; 50 is chance). Blue: before any training, by a fixed rule on the published checkpoint's own surprise (the passage's most surprising token). Reddish purple: by the checkpoint's Yes/No answer after training 300 (open, dashed) or 1,000 (filled) parameters of a small adapter. (b) Writing: the probability the checkpoint gives to the watermark token (a lone space) at the watermark's places, on a log axis. Blue: the published checkpoint. Reddish purple: after training 3,000 (open, dashed) or 10,000 (filled) parameters. The two budgets shown are the ones either side of a score of 75 at every checkpoint. One seed per checkpoint (two at the last). Post hoc: these measures were chosen after the planned result was known.", ""]  # fmt: skip
    o += ["## figI5_watermark_loss", "", "Title: Loss of reading and of writing the watermark", "",
          "**Caption.** The same ten pretraining checkpoints in loss alone; in both panels lower means easier. (a) Reading: cross-entropy of the Yes/No answer on held-out passages after training 300 (open, dashed) or 1,000 (filled) parameters; 0.69 is chance. (b) Writing: the extra loss of a watermarked passage, per watermark place. Blue: the published checkpoint, against its own loss on the same passage in ordinary tokens. Reddish purple: the adapter trained to write the watermark with 10,000 (open, dashed) or 100,000 (filled) parameters, against a control adapter with the same budget trained and scored on ordinary tokens. This loss counts both failing to write the watermark and getting worse at the rest of the text. The budgets for writing are the two with a control. One seed per checkpoint (two at the last). Post hoc.", ""]  # fmt: skip
    path = L.RES / "EASE.md"
    path.write_text("\n".join(o))
    return path


if __name__ == "__main__":
    if "--figure-only" not in sys.argv:
        main()
    print(figure())
    print(figure_loss())
    print(note())
