"""Write-up figure Q1: do models write non-canonical tokens at all, and where?

Share of sampled responses with at least one divergence (sampled ids != canonical re-tokenization
of the same text), temperature 1.0, six models, 39 task families grouped into 7 kinds, shown
separately for final answers with thinking off and for reasoning traces with thinking on.

Everything is recomputed from the per-response table `results/e0_natural_rate/responses.csv.gz`
with the same exclusions as the E0 report (responses with no strict replay and derailed responses
dropped; `experiments/e0_natural_rate.py`, `run_report`), and the pooled-over-families rates are
asserted against the headline table in `results/e0_natural_rate/SUMMARY.md`.

    uv run experiments/figs/w_q1.py   ->  figures/w_q1_natural_rate.{png,pdf}
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from w_q14_common import RES, Sources, note, panel_title, save, suptitle

from splittok import figstyle as fs
from splittok.core import wilson_ci

SRC = "results/e0_natural_rate/responses.csv.gz"
TEMP = 1.0
MODELS = {  # slug in the table -> figstyle name
    "Qwen3.8-27B": "Qwen3.8-27B",
    "Qwen3.6-35B-A3B": "Qwen3.6-35B-A3B",
    "Qwen3.5-397B-A17B": "Qwen3.5-397B-A17B",
    "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Nemotron-3-Ultra-550B",
    "DeepSeek-V4.1-Flash": "DeepSeek-V4.1-Flash",
    "GLM-5.3": "GLM-5.3",
}
# Family -> kind. Kinds are defined by what the model has to produce. Differences from the E0
# report's own nine groups (GROUPS in experiments/e0_natural_rate.py): "spelling out letters" is
# merged into copying, `repeat_cjk` moves from "CJK / mixed script" to copying (it is a copy task),
# and "emoji / unicode" and "translate one word" become "other". "Invent" is the report's "letter
# games" group unchanged (10 families, including the two with the lowest rates).
KINDS = {
    "Invent a letter string": (
        "spell backwards, Pig Latin,\nROT13, made-up words, ...\n(10 families)",
        (
            "spell_backwards pig_latin rot13 misspell remove_vowels portmanteau invent_word "
            "syllables alt_caps_word pattern"
        ),
    ),
    "Long English prose": (
        "stories, explanations,\nlong lists (3)",
        "long_story long_explain long_list",
    ),
    "CJK / mixed script": (
        "write or translate Chinese,\nJapanese, Korean, mixed (3)",
        "cjk_translate cjk_write mixed_script",
    ),
    "Code": ("write a function\nor a snippet (2)", "code_python code_other"),
    "Copy a given string": (
        "repeat it exactly, or spell\na word out with separators\n(15)",
        (
            "repeat_rare repeat_compound repeat_typos repeat_alnum repeat_hex repeat_base64 "
            "repeat_url repeat_path repeat_number repeat_code repeat_cjk alt_caps_copy "
            "spell_hyphen spell_space spell_comma"
        ),
    ),
    "Ordinary Q&A": ("facts, chit-chat,\narithmetic (3)", "factual chitchat arithmetic"),
    "Other": ("translate one word, emoji,\nUnicode symbols (3)", "translate emoji unicode"),
}
PANELS = [  # (key, panel title, subtitle, thinking, divergence column, only responses with an answer)
    ("answer", "a  Final answers", "thinking off", False, "div_answer", True),
    ("reasoning", "b  Reasoning traces", "thinking on", True, "div_think", False),
]


def load() -> pd.DataFrame:
    df = pd.read_csv(RES / "e0_natural_rate/responses.csv.gz", low_memory=False)
    fam_kind = {f: k for k, (_, fams) in KINDS.items() for f in fams.split()}
    assert len(fam_kind) == 39 and set(fam_kind) == set(df.family.unique()), (
        "mapping != 39 families"
    )
    assert len(df) == 112_320
    ok = df[df.replayable & ~df.derailed & (df.temperature == TEMP)].copy()
    for c in ("div_answer", "div_think"):
        ok[c] = ok[c].astype(bool)
    ok["kind"] = ok.family.map(fam_kind)
    return ok


def cell(d: pd.DataFrame, thinking: bool, col: str, need_answer: bool) -> tuple[int, int]:
    d = d[d.thinking == thinking]
    if need_answer:
        d = d[d.has_answer]
    return int(d[col].sum()), len(d)


def check_against_summary(ok: pd.DataFrame) -> None:
    """Pooled rates recomputed here must equal the headline table of the E0 summary."""
    text = (RES / "e0_natural_rate/SUMMARY.md").read_text()
    for slug, name in MODELS.items():
        row = next(ln for ln in text.splitlines() if ln.startswith(f"| {name} |"))
        got = re.findall(r"\((\d+)/(\d+)\)", row)
        d = ok[ok.model == slug]
        mine = [cell(d, False, "div_answer", True), cell(d, True, "div_think", False)]
        assert [tuple(map(int, got[0])), tuple(map(int, got[2]))] == mine, (name, got, mine)


def main() -> None:
    ok = load()
    check_against_summary(ok)
    src = Sources("q1", "Q1 `w_q1_natural_rate`: share of responses with at least one divergence")
    stats = {}
    for kind in KINDS:
        for slug in MODELS:
            d = ok[(ok.model == slug) & (ok.kind == kind)]
            for key, _, _, th, col, need in PANELS:
                k, n = cell(d, th, col, need)
                lo, hi = wilson_ci(k, n)
                stats[kind, slug, key] = (k, n, lo, hi)

    fs.apply()
    pitch, gap = 0.086, 0.13  # inches per model row, extra space between kinds
    n_m, n_k = len(MODELS), len(KINDS)
    plot_h = n_k * n_m * pitch + (n_k - 1) * gap
    top, bottom, left, right, mid = 1.32, 0.8, 2.2, 0.12, 0.34
    xmax = {"answer": 12.0, "reasoning": 42.0}
    x0 = -0.9
    unit = (fs.W2 - left - right - mid) / sum(v - x0 for v in xmax.values())
    H = top + plot_h + bottom
    fig = plt.figure(figsize=(fs.W2, H))
    rows_per = n_m + gap / pitch
    ypos = {(ki, mi): -(ki * rows_per + mi) for ki in range(n_k) for mi in range(n_m)}
    ylim = (-(n_k * rows_per - gap / pitch) + 0.4, 0.6)
    axes, x = {}, left
    for key, ttl, sub, *_ in PANELS:
        w = (xmax[key] - x0) * unit
        ax = fig.add_axes([x / fs.W2, bottom / H, w / fs.W2, plot_h / H])
        ax.set_xlim(x0, xmax[key])
        ax.set_ylim(*ylim)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xticks(range(0, int(xmax[key]) + 1, 10))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.set_yticks([])
        ax.axvline(0, color=fs.NEUTRAL, lw=0.8, zorder=1)
        panel_title(ax, ttl, sub)
        for ki in range(n_k):  # faint band behind each kind
            ax.axhspan(
                ypos[ki, n_m - 1] - 0.55, ypos[ki, 0] + 0.55, color=fs.GRID, alpha=0.35, lw=0
            )
        axes[key] = ax
        x += w + mid
    for ki, (kind, (desc, fams)) in enumerate(KINDS.items()):
        yc = (ypos[ki, 0] + ypos[ki, n_m - 1]) / 2
        a = axes["answer"]
        tx = -(left - 0.08) / ((xmax["answer"] - x0) * unit)  # axes-fraction x of the left edge
        up = 0.5 * desc.count("\n") + 0.45  # centre the two-part label on the band
        a.text(tx, yc + up, kind, transform=a.get_yaxis_transform(), fontsize=7.5, fontweight="bold", va="bottom")  # fmt: skip
        a.text(tx, yc + up - 0.3, desc, transform=a.get_yaxis_transform(), fontsize=6.2, color=fs.MUTED, va="top", linespacing=1.25)  # fmt: skip
        for mi, (slug, name) in enumerate(MODELS.items()):
            y = ypos[ki, mi]
            a.text(-0.035, y, fs.MODEL_SHORT[name], transform=a.get_yaxis_transform(), fontsize=6.2, color=fs.MUTED, ha="right", va="center")  # fmt: skip
            for key, ttl, sub, *_ in PANELS:
                k, n, lo, hi = stats[kind, slug, key]
                fs.err(axes[key], y, 100 * k / n, 100 * lo, 100 * hi, fs.MUTED, horizontal=True, ms=3.6)  # fmt: skip
                src.add(f"{ttl}, {sub}", kind, name, "% of responses with >= 1 divergence", f"{100 * k / n:.1f}", f"[{100 * lo:.1f}, {100 * hi:.1f}]", f"{k}/{n}", f"{SRC}: recomputed, T={TEMP}, {len(fams.split())} families of this kind (mapping above)")  # fmt: skip
    fig.text((left + (fs.W2 - right)) / 2 / fs.W2, (bottom - 0.23) / H, "responses with at least one non-canonical token (same scale in both panels)", color=fs.MUTED, fontsize=8, ha="center", va="top")  # fmt: skip

    n_small = [stats[kd, s, key][1] for kd in KINDS for s in list(MODELS)[:2] for key, *_ in PANELS]
    n_large = [stats[kd, s, key][1] for kd in KINDS for s in list(MODELS)[2:] for key, *_ in PANELS]
    suptitle(
        fig,
        "Non-canonical tokens come with invented letter strings and long outputs,\n"
        "almost never with ordinary answers or copied text",
        "Share of sampled responses whose token ids differ from the tokenizer's own segmentation of the same text. Six models,\n"
        f"temperature {TEMP}, 39 task families in 7 kinds. Lines: 95% Wilson intervals. n per point: {min(n_small):,} to {max(n_small):,} (the two\n"
        f"small Qwens) and {min(n_large):,} to {max(n_large):,} (the other four).",
    )
    qa = [stats["Ordinary Q&A", s, "answer"] for s in MODELS]
    cp = [stats["Copy a given string", s, "answer"] for s in MODELS]
    note(
        fig,
        "The task mix was built to provoke divergence (letter games, odd strings, long outputs), so these are not rates for ordinary use. "
        f"Final answers, thinking off, six models together: ordinary Q&A {sum(q[0] for q in qa)} of {sum(q[1] for q in qa):,} divergent, "
        f"copying {sum(c[0] for c in cp)} of {sum(c[1] for c in cp):,}. Responses that derailed into token soup or "
        "have no exact re-tokenization are excluded, as in the source report; responses to the same prompt are not independent, so intervals are "
        "somewhat too narrow. Recomputed from results/e0_natural_rate/responses.csv.gz; family-to-kind mapping and every value: figures/w_q1-4_sources.md",
        y=(bottom - 0.45) / H,
    )
    src.text(
        f"Recomputed from `{SRC}` (per-response table, 112,320 rows): rows with `replayable` and not "
        f"`derailed`, temperature {TEMP}. Final answer, thinking off: `div_answer` over responses with "
        "`thinking == False`. Reasoning trace, thinking on: `div_think` over responses with `thinking == True`. "
        "Intervals: 95% Wilson (`splittok.core.wilson_ci`). The pooled-over-families counts are asserted "
        "against the headline table of `results/e0_natural_rate/SUMMARY.md` (for example Qwen3.8-27B 137/4666 "
        "and 491/4673).\n\n"
        "Family-to-kind mapping (39 families). It differs from the E0 report's nine groups only in merging: "
        "'spelling out letters' and `repeat_cjk` are counted as copying, 'emoji / unicode' and 'translate one "
        "word' as other; 'Invent a letter string' is the report's 'letter games' group unchanged.\n\n"
        + "\n".join(f"- **{k}** ({len(f.split())}): `{f}`" for k, (_, f) in KINDS.items())
        + "\n"
    )
    src.write()
    save(fig, "w_q1_natural_rate")


if __name__ == "__main__":
    main()
