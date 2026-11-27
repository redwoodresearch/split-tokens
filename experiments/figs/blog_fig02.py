"""Blog figure 2 (summary): who tells live from replay, and what re-tokenization does to it.

One panel, Qwen3.6-35B-A3B. One row per reader: balanced accuracy at telling a live context (the
token ids the model sampled) from a replay (the same text re-tokenized), one context at a time, on
conversations whose ids differ; and the same reader once the context has been re-tokenized, where
both contexts have identical ids and every reader is at exactly 50.

Values are read by the loaders of the old figures (`w_headline.py`, `w_q10.py`), which read the
committed result files and assert each value against the experiment's own tables:
  untrained model            e2_detector/metrics.json (base_q36, natural divergent conversations)
  trained on natural quirks  e6_canonicality (q36_mixc_from_canon800), recomputed from the records
  trained to write a mark    e3_canary/arm1w_space_n1000_summary.json (the original run of the
                             1,000-conversation adapter, the point fig09 plots at 1,000)
  tokenizer check            e2_detector/metrics.json (tokenizer_baseline), the reference line
No inference.

    uv run experiments/figs/blog_fig02.py   ->  figures/blog/fig02_summary.{png,svg,pdf}
"""

from __future__ import annotations

import w_headline
import w_q10
from blog_a_common import LINK, Q36, bs, done, rows

MARK = "e3_canary/arm1w_space_n1000_summary.json"  # original run of the 1,000-conversation adapter


def load() -> tuple[list[dict], dict]:
    """Rows (label, colour, value with live ids kept, value after re-tokenization) and the
    self-hosted re-runs of the mark reader, which are quoted in the caption but not drawn."""
    q10 = {r["label"]: r for r in w_q10.panel_a()}
    det = q10["Detector LoRA trained on natural quirks"]
    tok = q10["Tokenizer check"]
    base = w_headline.e2(Q36, "base_q36", "nat")
    mark = w_headline.e3(MARK, "e2e_detect", tables="e3_canary/tables.md")
    # after re-tokenization both contexts have the same ids: exactly 50, also for the tokenizer
    assert all(r["exact"] and r["a"].v == 50.0 for r in (det, tok)) and tok["b"].v == 100.0
    ctl = w_headline.jload("e3_canary/arm1w_space_n1000_identical_ids_control.json")
    assert ctl["n_exactly_equal_replay"] == ctl["n"] == ctl["n_exactly_equal_native"]
    assert w_headline.e6(Q36).v == det["b"].v  # the same detector as in the old headline figure
    n_pooled, pooled = w_headline.e8_pooled()[0]  # first entry: Qwen3.6-35B-A3B
    mirror = q10["Mark-trained LoRA reading its own marks"]["b"]  # self-hosted run mirroring E3
    rows_ = [
        ("untrained model", bs.UNTRAINED, base),
        ("trained to detect natural quirks", bs.DETECTOR, det["b"]),
        ("trained to write its own mark", bs.MARK, mark),
    ]
    rerun = {"pooled": pooled, "n_pooled": n_pooled, "mirror": mirror}
    return [{"label": label, "c": c, "v": v, "after": 50.0} for label, c, v in rows_], rerun


def main() -> None:
    data, rerun = load()
    bs.apply()
    fig, ax = bs.figure(height=2.3)
    rows(ax, [r["label"] for r in data], pad=0.85)
    ax.set_xlim(47.5, 101.5)
    ax.set_xticks(range(50, 101, 10))
    ax.set_xlabel("live vs replay told apart (%)")
    bs.chance(ax, 50, axis="x")
    bs.ceiling(ax, 100, "tokenizer check", axis="x")
    for y, r in enumerate(data):
        v = r["v"]
        if v.v - r["after"] > 1:  # before -> after: a thin line to a hollow grey marker at chance
            ax.plot([r["after"], v.v], [y, y], color=LINK, lw=1.4, zorder=2, solid_capstyle="butt")
            bs.point(ax, y, r["after"], color=bs.UNTRAINED, hollow=True, horizontal=True)
        bs.point(ax, y, v.v, v.lo, v.hi, color=r["c"], horizontal=True, zorder=4)
    bs.value(ax, data[1]["v"].v, 1, f"{data[1]['v'].v:.1f}", dy=7)
    bs.value(ax, data[2]["v"].v, 2, f"{data[2]['v'].v:.1f}", dx=-3, dy=7, ha="right")
    # the two states of a row are named once, under the last row (same words as fig12)
    bs.label(ax, 50, 2, "re-tokenized", dx=5, dy=-13)
    bs.label(ax, data[2]["v"].v, 2, "live ids kept", dx=-3, dy=-13, ha="right")
    bs.title(fig, "Only a deliberate mark is read reliably, and re-tokenizing erases it")
    done(fig, "fig02_summary")
    for r in data:
        v = r["v"]
        print(f"{r['label']:34s} {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n} -> {r['after']}  {v.src}")  # fmt: skip
    m = rerun["mirror"]
    print(f"not drawn: self-hosted re-runs of the mark reader, all samples pooled {rerun['pooled']:.1f} (n={rerun['n_pooled']}); the run that mirrors the original {m.v:.1f} [{m.lo:.1f}, {m.hi:.1f}] (n={m.n})")  # fmt: skip


if __name__ == "__main__":
    main()
