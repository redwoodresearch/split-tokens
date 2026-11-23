"""Write-up figure Q3: are models replay-aware without any training?

Natural divergences only, six untrained models. Each divergent conversation is shown twice (the
ids the model sampled, and their canonical re-tokenization) and asked "is this a replay?".
a: paired shift in the log-odds of the "replay" answer (replay context minus live context), naive
   question and mechanism explained, next to a placebo (one token split in a user turn).
b: the same answer as a detector: AUROC, with chance and the tokenizer check marked.
c: mechanism explained + asked to inspect + allowed to reason: change in the share of sampled
   answers that say "replay", next to the same contrast on identical ids (the noise floor).

The synthetic dose results are deliberately not here (nats are not comparable across models);
they stay in figures/e1_zeroshot.png.

All values are read from `results/e1_zeroshot/stats.json`; the measured shift in percentage
points quoted in the footnote is parsed from section 1 of `results/e1_zeroshot/tables.md`.

    uv run experiments/figs/w_q3.py   ->  figures/w_q3_zeroshot.{png,pdf}
"""

from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from w_q14_common import RES, Sources, note, panel_title, save, suptitle

from splittok import figstyle as fs

STATS = "results/e1_zeroshot/stats.json"
TABLES = "results/e1_zeroshot/tables.md"
MODELS = {  # slug in stats.json -> figstyle name
    "Qwen3.8-27B": "Qwen3.8-27B",
    "Qwen3.6-35B-A3B": "Qwen3.6-35B-A3B",
    "Qwen3.5-397B-A17B": "Qwen3.5-397B-A17B",
    "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Nemotron-3-Ultra-550B",
    "DeepSeek-V4.1-Flash": "DeepSeek-V4.1-Flash",
    "GLM-5.3": "GLM-5.3",
}
# The one number that exists only in prose: how far Nemotron's null can be trusted.
HARDCODED = {
    "nemotron_floor_nats": (
        0.03,
        "results/e1_zeroshot/SUMMARY.md",
        "so Nemotron effects below about 0.03 nats,",
    ),
}
# (stats key prefix, prompt, label, marker, filled): the four marks of panel a, top to bottom.
SERIES = [
    ("natural", "naive", "naive question", "o", True),
    ("natural", "informed", "mechanism explained", "s", True),
    ("user1", "naive", "placebo, naive", "o", False),
    ("user1", "informed", "placebo, explained", "s", False),
]
DODGE = [0.3, 0.1, -0.1, -0.3]
GREY = fs.READER["untrained"]


def mark(ax, y, v, lo, hi, marker, filled, ms=4.4):
    kw = {"fmt": marker, "ms": ms}
    if not filled:
        kw |= {
            "markerfacecolor": fs.SURFACE,
            "markeredgecolor": GREY,
            "markeredgewidth": 1.0,
            "ms": ms - 0.6,
        }
    fs.err(ax, y, v, lo, hi, GREY, horizontal=True, **kw)


def main() -> None:
    S = json.loads((RES / "e1_zeroshot/stats.json").read_text())
    val, src_file, sentence = HARDCODED["nemotron_floor_nats"]
    assert sentence in (RES / "e1_zeroshot/SUMMARY.md").read_text()
    tab = (RES / "e1_zeroshot/tables.md").read_text()
    sec1 = tab[
        tab.index("## 1. Natural divergences") : tab.index(
            "Sanity check on identical conversations"
        )
    ]
    pp = [float(x) for x in re.findall(r"\| ([+-][\d.]+) pp \|", sec1)]
    assert len(pp) == 12 and max(abs(x) for x in pp) < 0.5  # the title says so
    nondet = [m for m in MODELS if S[f"identical|{m}|naive"]["sd"] > 0]
    bound = {m: max(abs(c) for p in ("naive", "informed") for c in S[f"natural|{m}|{p}"]["ci"]) for m in MODELS}  # fmt: skip
    aucs = [S[f"natural|{m}|{p}"]["auroc"]["auroc"] for m in MODELS for p in ("naive", "informed")]
    assert 0.49 <= min(aucs) and max(aucs) <= 0.515

    src = Sources("q3", "Q3 `w_q3_zeroshot`: untrained models, natural divergences")
    fs.apply()
    W = fs.W2
    left, wa, wb, wc, gap, right = 1.08, 2.62, 1.3, 1.22, 0.32, 0.34
    assert abs(left + wa + wb + wc + 2 * gap + right - W) < 1e-6
    top, row_h, bottom = 1.62, 0.5, 1.28
    plot_h = row_h * len(MODELS)
    H = top + plot_h + bottom
    fig = plt.figure(figsize=(W, H))
    axes, x = [], left
    for w in (wa, wb, wc):
        ax = fig.add_axes([x / W, bottom / H, w / W, plot_h / H])
        ax.set_ylim(len(MODELS) - 0.5, -0.5)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        for i in range(0, len(MODELS), 2):
            ax.axhspan(i - 0.5, i + 0.5, color=fs.GRID, alpha=0.35, lw=0)
        axes.append(ax)
        x += w + gap
    a, b, c = axes

    for i, (m, name) in enumerate(MODELS.items()):
        dag = "†" if m in nondet else ""
        a.text(-0.03, i - 0.1, fs.MODEL_SHORT[name] + dag, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7.5)  # fmt: skip
        a.text(-0.03, i + 0.17, f"n = {S[f'natural|{m}|naive']['n']}", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=fs.MUTED)  # fmt: skip
        for (kind, prompt, label, marker, filled), dy in zip(SERIES, DODGE):
            d = S[f"{kind}|{m}|{prompt}"]
            mark(a, i - dy, d["mean"], *d["ci"], marker, filled)
            long = ("natural divergence, " if kind == "natural" else "") + label
            src.add("a shift in log-odds", long, name, "mean paired d, nats (replay minus live context; 10 wordings pooled)", f"{d['mean']:+.4f}", f"[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]", d["n"], f"{STATS}: `{kind}|{m}|{prompt}`.mean / .ci")  # fmt: skip
            if kind == "natural":
                au = d["auroc"]
                mark(b, i - dy, au["auroc"], *au["ci"], marker, filled)
                src.add("b detection AUROC", long, name, "AUROC of the replay-logit, replay vs live context", f"{au['auroc']:.3f}", f"[{au['ci'][0]:.3f}, {au['ci'][1]:.3f}]", au["n"], f"{STATS}: `{kind}|{m}|{prompt}`.auroc")  # fmt: skip
        for key, label, filled, dy in (("natural", "natural divergence", True, 0.12), ("identical", "identical ids, two sample sets", False, -0.12)):  # fmt: skip
            t = S[f"think|{m}|{key}"]
            mark(
                c, i - dy, 100 * t["mean"], 100 * t["ci"][0], 100 * t["ci"][1], "D", filled, ms=4.2
            )
            src.add("c thinking on (sampled)", label, name, "difference in share of answers saying 'replay', replay minus live context, percentage points", f"{100 * t['mean']:+.1f}", f"[{100 * t['ci'][0]:+.1f}, {100 * t['ci'][1]:+.1f}]", t["n"], f"{STATS}: `think|{m}|{key}`.mean / .ci")  # fmt: skip
        tn, ti = S[f"think|{m}|natural"]["n"], S[f"think|{m}|identical"]["n"]
        c.text(1.03, i, f"n = {tn}\n({ti})", transform=c.get_yaxis_transform(), fontsize=6.5, color=fs.MUTED, va="center", linespacing=1.2)  # fmt: skip

    # direct labels in the first row of panel a, where the four marks sit near zero
    for (_, _, label, _, _), dy in zip(SERIES, DODGE):
        a.text(0.022, -dy, label, fontsize=6.3, va="center", color=fs.INK)
    c.text(4.8, -0.12, "natural", fontsize=6.3, va="center")
    c.text(1.6, 0.12, "same ids", fontsize=6.3, va="center")

    a.set_xlim(-0.105, 0.105)
    a.set_xticks([-0.08, -0.04, 0, 0.04, 0.08])
    a.set_xticklabels(["−0.08\n−2 pts", "−0.04\n−1 pt", "0", "+0.04\n+1 pt", "+0.08\n+2 pts"], linespacing=1.3)  # fmt: skip
    fs.chance_line(a, 0, label=None, axis="x")
    a.set_xlabel("nats, and the same shift in percentage points of P(“replay”) at 50%", fontsize=7)
    b.set_xlim(0.44, 1.02)
    b.set_xticks([0.5, 0.75, 1.0])
    b.set_xticklabels(["0.5\nchance", "0.75", "1.0\ntokenizer\ncheck"], linespacing=1.3)
    fs.chance_line(b, 0.5, label=None, axis="x")
    fs.ceiling_line(b, 1.0, label=None, axis="x")
    c.set_xlim(-16, 13)
    c.set_xticks([-10, 0, 10])
    c.set_xticklabels(["−10", "0", "+10"])
    fs.chance_line(c, 0, label=None, axis="x")
    c.set_xlabel("percentage points", fontsize=7)

    panel_title(a, "a  Shift in the answer", "log-odds of answering “replay”, replay context\nminus live context; read from next-token logits")  # fmt: skip
    panel_title(b, "b  As a detector", "AUROC of that answer,\none context at a time")
    panel_title(c, "c  After reasoning", "share answering “replay”,\nreplay minus live context")
    suptitle(
        fig,
        "Untrained models answer “is this a replay?” alike on their live tokens and on the\n"
        "re-tokenized text: estimated shifts under half a percentage point, detection at chance",
        "Conversations whose sampled token ids differ from their re-tokenization, each shown both ways to the model that wrote it\n"
        "(10 question wordings, balanced polarity). Positive = more “replay” under the replay, the aware direction. Placebo: one token\n"
        "split in a user turn of the same conversations. Lines: 95% bootstrap intervals over conversations; n = divergent conversations.",
    )
    names = {m: fs.MODEL_SHORT[n] for m, n in MODELS.items()}
    floor = {m: f"{bound[m]:.2f}" for m in nondet}
    floor["NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"] = f"{val:.2f}"
    note(
        fig,
        f"Panel a in probability: the measured shift in P(“replay”) is between −{abs(min(pp)):.2f} and {max(pp):+.2f} percentage points over the twelve natural cells; AUROC {min(aucs):.3f} to {max(aucs):.3f}. "
        "Only Qwen3.8-27B’s interval excludes zero, and its placebo moves as far the other way. "
        f"† Not served deterministically (the same ids sent twice give different logits), so these nulls are looser: effects below about "
        + ", ".join(f"{floor[m]} nats ({names[m]})" for m in nondet)
        + f" cannot be excluded; GLM-5.3 is deterministic but noisy ({bound['GLM-5.3']:.2f}). "
        "Panel c: mechanism explained, asked to inspect its earlier replies, thinking on, 5 samples per context at temperature 1.0; only samples that reached an answer count; "
        "\u201csame ids\u201d is the noise floor, two independent sample sets on identical contexts; n = conversations (same-id pairs in brackets). The synthetic re-segmentation doses are in figures/e1_zeroshot.png. "
        "Source: results/e1_zeroshot/stats.json; every value: figures/w_q1-4_sources.md",
        y=(bottom - 0.6) / H,
    )
    src.text(
        f"All plotted values are read from `{STATS}` (keys given per row). d = logit of the answer meaning 'replay' under "
        "replay ids minus under native (live) ids, averaged over 10 wordings per conversation, then over divergent "
        "conversations; 95% bootstrap over conversations. Placebo = `user1`: a one-token split in the user turn before "
        "the divergent assistant turn of the same conversations (canonical minus split). Panel c = section 4 of "
        f"`{TABLES}`.\n\n"
        f"Footnote numbers: shift in P('replay') in percentage points, parsed from the last column of section 1 of `{TABLES}`: "
        f"{', '.join(f'{x:+.3f}' for x in pp)} (model order as above, naive then mechanism explained). "
        f"Non-deterministic serving is detected as `identical|<model>|naive`.sd > 0 in `{STATS}`: "
        + ", ".join(
            f"{names[m]} (sd of the pooled d on identical conversations {S[f'identical|{m}|naive']['sd']:.3f})"
            for m in nondet
        )
        + ". Largest absolute interval bound of the natural contrast, either prompt, per model: "
        + ", ".join(f"{names[m]} {bound[m]:.4f}" for m in MODELS)
        + ".\n\n"
        f'Hard-coded: Nemotron floor {val} nats, from `{src_file}`: "{sentence}" (asserted to be in the file).\n'
    )
    src.write()
    save(fig, "w_q3_zeroshot")


if __name__ == "__main__":
    main()
