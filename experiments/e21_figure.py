"""E21 figure: figures/blog/figF_rl_progress.{png,svg,pdf} and figures/blog/captions_f_rl.md.

Until 2 Dec 2026 this was `figF_training_stages`; that name now belongs to the stage-by-stage
figure of E25 (experiments/e25_figure.py), which replaced it in the write-up. This one is kept
under the new name.

    uv run experiments/e21_stats.py && uv run experiments/e21_figure.py

RL is the x axis. (a) and (b): x = progress through the RL run (% of its steps; 0 = the checkpoint
RL started from, 100 = the last released model), y = change relative to that starting checkpoint
(%), one line per RL run, band = 95% paired bootstrap interval. (a) what the model emits (hazard
of the first non-canonical token on chat prompts, temperature 1); (b) the same checkpoints scored
on fixed text (metric B2). (c): B2 in absolute terms at the end of every training stage.
Everything "scored on fixed text" in this figure uses ONE document set: the 247 held-out
documents that every checkpoint, in-run ones included, was scored on (every second document of
the 494; stage-end values on all 494 are in results/e21_olmo_stages/SUMMARY.md).
Values: results/e21_olmo_stages/stats_main.json (`chains[<line>].rl_run`, `score[...].common_all.h_lite`).

`DRAWN`, `xpos` and `points` (the stage axis of the first draft) are kept because
experiments/e21_figure_wide.py builds on them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import e21_ckpts as C

from splittok import blogstyle as bs

RES = ROOT / "results" / "e21_olmo_stages"
STEM = "figF_rl_progress"  # was figF_training_stages (now E25's figure)
# RL runs, in legend order: (chain, legend label, colour). All Olmo 3 unless the label says otherwise.
RUNS = [
    ("o3-7b-think", "7B Think", bs.EXTRA[0]),
    ("o3-7b-instruct", "7B Instruct", bs.MARK),
    ("o3-32b-think", "32B Think", bs.EXTRA[2]),
    ("o2-13b", "13B (OLMo 2)", bs.EXTRA[1]),
    ("o3-7b-rlzero", "7B RL-Zero", bs.UNTRAINED),
]
# panel (a): hazard of the first non-canonical token on all chat prompts (E0, RL-like, long), temperature 1
EMITTED = "chat_hz"
STAGE_AXIS = [
    "Pre",
    "Mid",
    "Long",
    "SFT",
    "DPO",
    "RL",
]  # ends of: pretraining, mid-training, long-context, ...
STAGE_POS = {"pretrain": 0, "midtrain": 1, "longctx": 2, "sft": 3, "dpo": 4}
BY_STAGE = RUNS[:4]  # RL-Zero has no SFT or DPO stage: its two points are in the Values table only

# ---- the stage axis of the first draft (used by e21_figure_wide.py)
STAGES = ["Pre", "Base", "SFT", "DPO", "RL"]  # Pre = end of pretraining (stage 1)
DRAWN = [("o3-7b-think", "Olmo 3 7B Think", bs.EXTRA[0]), ("o3-32b-think", "Olmo 3 32B Think", bs.EXTRA[2]),
         ("o2-13b", "OLMo 2 13B Instruct", bs.EXTRA[1])]  # fmt: skip
RL_END = {"o3-7b-think": 1400, "o3-32b-think": 2300, "o3-7b-instruct": 450}
RL13 = {"rl1": (0, 480), "rl2": (1, 180), "rl3": (2, 360)}  # round -> (index, steps to its release)
SFT_END = 44000  # Olmo 3 7B Think SFT: last public step is 43,000; the release comes after it


def xpos(c: dict) -> float | None:
    """Position of a checkpoint on the first draft's stage axis; None = not drawn."""
    st, line = c["stage"], c["line"]
    if st == "pretrain":
        return 0.0
    if st == "midtrain":
        return (
            1.0 if line == "o2-13b" else None
        )  # Olmo 3's mid-training checkpoint is not its base model
    if st == "longctx":
        return 1.0
    if st == "sft":
        return 2.0 if c["x"] is None else 1.0 + c["x"] / SFT_END
    if st == "dpo":
        return 3.0
    if st == "rl":
        return 3.0 + c["x"] / RL_END[line]
    k, n = RL13[st]
    return (
        None if c["x"] > n else 3.0 + (k + c["x"] / n) / 3
    )  # steps past a round's release are not drawn


def points(S: dict, line: str, panel: str) -> list[tuple]:
    out = []
    for c in C.chain(line):
        x = xpos(c)
        cell = S["cells"].get(f"{c['key']}|{line}", {})
        if panel == "raw":
            v = ((cell.get("rawall|T1|s0") or {}).get("lite") or {}).get("first_hazard")
        elif panel == "chat":
            chat = ((cell.get("e0|T1|s0") or {}).get("lite") or {}).get("first_hazard")
            v = (
                None if x is None or x < 2 else chat
            )  # the chat format is native from the SFT model on
        else:
            v = (S["score"].get(f"{c['key']}|{c['line']}", {}).get("common_all") or {}).get(
                "h_lite"
            )
        if x is not None and v:
            out.append((x, *v, c["key"]))
    return sorted(out)


# ---- the figure


def fixed_text(S: dict, key: str):
    """B2 on the 247 documents every checkpoint was scored on: [value, low, high] per 1,000 tokens."""
    return (S["score"].get(f"{key}|{C.BY_KEY[key]['line']}", {}).get("common_all") or {}).get(
        "h_lite"
    )


def stage_points(S: dict, line: str) -> list[tuple]:
    """(position on STAGE_AXIS, value, low, high, key) at the end of every training stage of a chain;
    for RL the last released model."""
    ends = [
        c for c in C.chain(line) if c["tier"] == "F" and c["line"] == line
    ]  # not shared ancestors
    last_rl = [c["key"] for c in ends if c["stage"].startswith("rl")][-1:]
    out = []
    for c in ends:
        if c["stage"].startswith("rl") and c["key"] not in last_rl:
            continue
        v = fixed_text(S, c["key"])
        if v:
            out.append((STAGE_POS.get(c["stage"], 5), *v, c["key"]))
    return sorted(out)


def draw(S: dict) -> None:
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.5, ncols=3)
    for ax, letter, measure, name in (
        (axes[0], "a", EMITTED, "Emitted"),
        (axes[1], "b", "common", "Scored on fixed text"),
    ):
        for line, lab, col in RUNS:
            r = S["chains"][line].get("rl_run") or {}
            if measure not in r:
                continue
            y, lo, hi = zip(*r[measure]["pct"], strict=True)
            ax.fill_between(r["progress"], lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
            bs.series(ax, r["progress"], y, color=col, marker="o", label=lab, line=True, ms=2.4)
        ax.axhline(0, color=bs.INK, lw=0.6, zorder=2.5)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("RL progress (%)")
        ax.set_ylabel("Change since RL start (%)")
        bs.grid(ax)
        bs.panel(ax, letter, name)
    ax = axes[2]
    for line, lab, col in BY_STAGE:
        pts = stage_points(S, line)
        x, y, lo, hi = ([p[i] for p in pts] for i in range(4))
        ax.fill_between(x, lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
        bs.series(ax, x, y, color=col, marker="o", label=lab, line=True, ms=2.4)
    bs.categorical(ax, "x", range(len(STAGE_AXIS)), STAGE_AXIS)
    ax.set_xlim(-0.4, len(STAGE_AXIS) - 0.6)
    ax.set_ylim(0, None)
    ax.set_xlabel("End of training stage")
    ax.set_ylabel("Non-canonical starts per 1,000")
    bs.grid(ax, axis="y")
    bs.panel(ax, "c", "By training stage")
    bs.legend(fig, loc="outside lower center", ncol=5)
    bs.title(fig, "Non-canonical tokenization through RL")
    bs.save(fig, STEM)


def captions(S: dict) -> None:
    """figures/blog/captions_f_rl.md: caption prose from e21_summary_text, values from stats."""
    try:
        import e21_summary_text as T

        cap, cut, behind = T.CAPTION, T.CUT, T.BEHIND
    except (ImportError, AttributeError):
        cap, cut, behind = "(caption pending)", "Nothing: this figure is new.", ""
    f = lambda v, d=2: "" if not v else f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"
    p = lambda v: "" if not v else f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
    rows = [("| RL run | checkpoint | RL steps | RL progress (%) | (a) emitted, chat prompts: change (%) | level (first non-canonical token per 1,000) | "
            "(b) scored on fixed text: change (%) | level (non-canonical starts per 1,000) | not drawn: emitted, raw continuation: change (%) | level |"),
            "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for line, lab, _ in RUNS:
        r = S["chains"][line].get("rl_run") or {}
        for k, key in enumerate(r.get("keys", [])):
            cells = []
            for m in (EMITTED, "common", "rawall_hz"):
                d = r.get(m)
                cells += [p(d["pct"][k]) if d else "", f"{d['level'][k]:.2f}" if d else ""]
            rows.append(
                f"| {lab} | {C.BY_KEY[key]['repo'].split('/')[1]}@{C.BY_KEY[key]['revision']} | {r['steps'][k]} | {r['progress'][k]:.0f} | "
                + " | ".join(cells)
                + " |"
            )
    srows = ["| chain | " + "end of pretraining (Pre) | end of mid-training (Mid) | end of long-context stage (Long) | SFT | DPO | RL (last release)" + " | drawn |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for line, lab, _ in RUNS:
        by = {q[0]: q for q in stage_points(S, line)}
        srows.append(
            f"| {lab} | "
            + " | ".join(f(by[i][1:4]) if i in by else "" for i in range(6))
            + f" | {'yes' if (line, lab, _) in BY_STAGE else 'no'} |"
        )
    n_fixed = (S["chains"]["o3-7b-think"].get("rl_run") or {}).get("common", {}).get("n", "?")
    n_chat = (S["chains"]["o3-7b-think"].get("rl_run") or {}).get(EMITTED, {}).get("n", "?")
    text = f"""# Blog figures, group F: non-canonical tokenization through RL in OLMo checkpoints

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `{STEM}` (the figure of the write-up until E25 replaced it; kept for reference). Script: `experiments/e21_figure.py` (this file is written by it). Values: `results/e21_olmo_stages/stats_main.json` (`chains["<chain>"].rl_run.chat_hz.pct`, `chains["<chain>"].rl_run.common.pct`, `score["<checkpoint>|<chain>"].common_all.h_lite`). Checkpoints: `results/e21_olmo_stages/checkpoints.md`.

---

## {STEM}

Title: Non-canonical tokenization through RL

Legend: {"; ".join(lab for _, lab, _ in RUNS)} (one colour each, lines with circles; all are Olmo 3 models except the 13B line; shaded band = 95% bootstrap interval). The thin black horizontal line in (a) and (b) is zero change.

**Caption.** {cap}

{behind}

**Cut from the old figure.** {cut}

**Values.** Value [95% interval]. Panels (a) and (b): change relative to the checkpoint RL started from, in percent, paired bootstrap over the {n_chat} chat prompts (a) or the {n_fixed} documents (b) that every checkpoint of the run has; "level" is the quantity itself at that checkpoint. RL progress is the share of the run's optimiser steps (13B: the three rounds end to end along the released path, 480 + 180 + 360 steps).

"""
    text += (
        "\n".join(rows)
        + "\n\nPanel (c): non-canonical starts per 1,000 tokens on the same "
        + str(n_fixed)
        + " documents, bootstrap over documents.\n\n"
        + "\n".join(srows)
        + "\n"
    )
    (bs.OUT / "captions_f_rl.md").write_text(text)


if __name__ == "__main__":
    S = json.loads((RES / f"stats_{sys.argv[1] if len(sys.argv) > 1 else 'main'}.json").read_text())
    draw(S)
    captions(S)
    for line, lab, _ in RUNS:
        r = S["chains"][line].get("rl_run") or {}
        print(
            lab, {m: [round(q[0], 1) for q in r[m]["pct"]] for m in (EMITTED, "common") if m in r}
        )
