"""Blog figure 2 (summary): replay detection by kind of reader.

One panel. Balanced accuracy at telling a live context (the token ids the model sampled) from a
replay (the same text re-tokenized), one context at a time, on conversations whose ids differ:
the untrained model, the best detector trained on natural quirks, and the model trained to write
and read its own mark; Qwen3.6-35B-A3B only (figure rules round 3: one model per figure). Filled:
live ids kept. Open: the same reader once the context has been re-tokenized, where both contexts have
identical ids and every reader is at exactly 50. Qwen3.8-27B is loaded and printed, not drawn.

Values are read by the loaders of the old figures (`w_headline.py`, `w_q10.py`), which read the
committed result files and assert each value against the experiment's own tables:
  untrained         e2_detector/metrics.json (base_q36 / base_q38, natural divergent conversations)
  natural-quirk     e6_canonicality: q36_mixc_from_canon800 (recomputed from the records) and
  detector          q38_mixc_from_canon200 (SUMMARY.md table; less pretraining than the Qwen3.6 run)
  mark-trained      e3_canary/arm1w_space_n1000[_Qwen3.8-27B]_summary.json (the original runs of
                    the 1,000-conversation adapters, the points fig09 plots at 1,000)
  tokenizer check   e2_detector/metrics.json (tokenizer_baseline), the reference line
No inference.

    uv run experiments/figs/blog_fig02.py   ->  figures/blog/fig02_summary.{png,svg,pdf}
"""

from __future__ import annotations

import w_headline
import w_q10
from blog_a_common import Q36, Q38, SHORT, break_axis, bs, done, rows

MARK = {
    Q36: "e3_canary/arm1w_space_n1000_summary.json",
    Q38: "e3_canary/arm1w_space_n1000_Qwen3.8-27B_summary.json",
}
DODGE = {"live": -0.16, "after": 0.16}  # the two states of a row, above and below its line


def load() -> tuple[list[dict], dict]:
    """Rows (label, colour, one value per model with live ids kept) and the self-hosted re-runs of
    the mark reader, which are quoted in the caption file but not drawn."""
    q10 = {r["label"]: r for r in w_q10.panel_a()}
    det, tok = q10["Detector LoRA trained on natural quirks"], q10["Tokenizer check"]
    # after re-tokenization both contexts have the same ids: exactly 50, also for the tokenizer
    assert all(r["exact"] and r["a"].v == 50.0 for r in (det, tok)) and tok["b"].v == 100.0
    assert w_headline.e6(Q36).v == det["b"].v  # the same detector as in the old headline figure
    for mk in ("q36", "q38"):  # identical ids gave bit-identical scores for every E2 detector
        null = w_headline.jload("e2_detector/metrics.json")[mk]["overview"]["_null"]
        assert null["pairs"] == null["bit_identical"]
    ctl = w_headline.jload("e3_canary/arm1w_space_n1000_identical_ids_control.json")
    assert ctl["n_exactly_equal_replay"] == ctl["n"] == ctl["n_exactly_equal_native"]
    data = [
        {
            "label": "Untrained",
            "c": bs.UNTRAINED,
            Q36: w_headline.e2(Q36, "base_q36", "nat"),
            Q38: w_headline.e2(Q38, "base_q38", "nat"),
        },
        {
            "label": "Natural-quirk detector",
            "c": bs.DETECTOR,
            Q36: det["b"],
            Q38: w_headline.e6(Q38),
        },
        {
            "label": "Mark-trained",
            "c": bs.MARK,
            Q36: w_headline.e3(MARK[Q36], "e2e_detect", tables="e3_canary/tables.md"),
            Q38: w_headline.e3(MARK[Q38], "e2e_detect", tables="e3_canary/tables.md"),
        },
    ]
    pooled = dict(zip((Q36, Q38), w_headline.e8_pooled(), strict=True))
    mirror = q10["Mark-trained LoRA reading its own marks"]["b"]  # self-hosted run mirroring E3
    return data, {"pooled": pooled, "mirror": mirror}


def main() -> None:
    data, rerun = load()
    bs.apply()
    fig, ax = bs.figure(bs.W1, 2.45)
    rows(ax, [r["label"] for r in data], pad=0.62)
    for y, r in enumerate(data):
        v = r[Q36]
        bs.series(ax, y + DODGE["live"], v.v, v.lo, v.hi, color=r["c"], marker="o", horizontal=True)
        bs.series(
            ax, y + DODGE["after"], 50, color=r["c"], marker="o", hollow=True, horizontal=True
        )
    bs.chance(ax, 50, axis="x")
    bs.ceiling(ax, 100, axis="x")
    ax.set_xlabel("Accuracy (%)")
    # pad: keeps the tokenizer-check line at 100 clear of the frame
    break_axis(ax, "x", start=50, stop=100, step=10, pad=0.09)
    bs.grid(ax, "x")
    handles = [
        bs.handle(bs.INK, "o", "Live token ids"),
        bs.handle(bs.INK, "o", "After re-tokenization", hollow=True),
        *[
            h for h in ax.get_lines() if not h.get_label().startswith("_")
        ],  # chance, tokenizer check
    ]
    bs.legend(fig, handles, loc="outside lower center", ncol=2)
    bs.title(ax, "Replay detection by kind of reader")
    done(fig, "fig02_summary")
    for r in data:
        for m in (Q36, Q38):
            v = r[m]
            drawn = "drawn" if m == Q36 else "not drawn"
            print(f"{drawn:9s} {r['label']:24s} {SHORT[m]:12s} {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] n={v.n}  {v.src}")  # fmt: skip
    mi = rerun["mirror"]
    print("not drawn: self-hosted re-runs of the mark reader, all samples pooled:", {SHORT[m]: f"{b:.1f} (n={n})" for m, (n, b) in rerun["pooled"].items()}, f"; the Qwen3.6 run that mirrors the original {mi.v:.1f} [{mi.lo:.1f}, {mi.hi:.1f}] (n={mi.n})")  # fmt: skip


if __name__ == "__main__":
    main()
