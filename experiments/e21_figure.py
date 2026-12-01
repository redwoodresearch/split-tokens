"""E21 figure: figures/blog/figF_training_stages.{png,svg,pdf} and figures/blog/captions_f.md.

    uv run experiments/e21_stats.py && uv run experiments/e21_figure.py

x = training stage in order (in-run RL checkpoints at their share of the run between DPO and the
released RL model), y = rate, one line per model line, colour = model line, band = 95% bootstrap
interval. Values: results/e21_olmo_stages/stats_main.json, on the prompts / documents that every
checkpoint of a line was run on (the lite subset).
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
STAGES = ["Pre", "Base", "SFT", "DPO", "RL"]  # Pre = end of pretraining (stage 1)
DRAWN = [("o3-7b-think", "Olmo 3 7B Think", bs.EXTRA[0]), ("o3-32b-think", "Olmo 3 32B Think", bs.EXTRA[2]),
         ("o2-13b", "OLMo 2 13B Instruct", bs.EXTRA[1])]  # fmt: skip
RL_END = {"o3-7b-think": 1400, "o3-32b-think": 2300, "o3-7b-instruct": 450}
RL13 = {"rl1": (0, 480), "rl2": (1, 180), "rl3": (2, 360)}  # round -> (index, steps to its release)


SFT_END = 44000  # Olmo 3 7B Think SFT: last public step is 43,000; the release comes after it


def xpos(c: dict) -> float | None:
    """Position of a checkpoint on the stage axis; None = not drawn."""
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
            v = (cell.get("rawall|T1|s0") or {}).get("lite") or {}
            v = v.get("first_hazard")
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


def draw(S: dict) -> dict:
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.35, ncols=3)
    panels = [("raw", "Raw continuation", "First non-canonical token per 1,000"),
              ("chat", "Chat prompts", "First non-canonical token per 1,000"),
              ("same", "Same text", "Non-canonical starts per 1,000")]  # fmt: skip
    values = {}
    for ax, letter, (panel, name, ylab) in zip(axes, "abc", panels, strict=True):
        top = 0.0
        for line, lab, col in DRAWN:
            pts = points(S, line, panel)
            if not pts:
                continue
            x, y, lo, hi = ([p[i] for p in pts] for i in range(4))
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0, zorder=2)
            bs.series(ax, x, y, color=col, marker="o", label=lab, line=True, ms=2.6)
            values[panel, line] = pts
            top = max(top, max(hi))
        first = 2 if panel == "chat" else 0  # base checkpoints have no native chat format
        bs.categorical(ax, "x", range(first, len(STAGES)), STAGES[first:])
        ax.set_xlim(first - 0.3, 4.3)
        ax.set_ylim(0, None)
        ax.set_ylabel(ylab)
        bs.grid(ax, axis="y")
        bs.panel(ax, letter, name)
    bs.legend(fig, loc="outside lower center", ncol=3)
    bs.title(fig, "Non-canonical tokenization by training stage")
    bs.save(fig, "figF_training_stages")
    return values


def captions(S: dict, values: dict) -> None:
    """figures/blog/captions_f.md: caption prose from e21_summary_text.CAPTION, values from stats."""
    try:
        import e21_summary_text as T

        cap, cut = T.CAPTION, T.CUT
    except (ImportError, AttributeError):
        cap, cut = "(caption pending)", "Nothing: this figure is new."
    f = lambda v: "" if not v else f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    rows = ["| model line | checkpoint | drawn at x | (a) raw continuation: first non-canonical token per 1,000 | (b) chat prompts: first non-canonical token per 1,000 | (c) same text: non-canonical starts per 1,000 | not drawn: raw continuation, non-canonical tokens per 1,000 | not drawn: chat prompts, non-canonical tokens per 1,000 | entropy raw / chat (nats) | drawn |",
            "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for line, meta in C.LINES.items():
        for c in C.chain(line):
            cell = S["cells"].get(f"{c['key']}|{line}")
            if not cell:
                continue
            raw, chat = (
                (cell.get("rawall|T1|s0") or {}).get("lite") or {},
                (cell.get("e0|T1|s0") or {}).get("lite") or {},
            )
            same = (S["score"].get(f"{c['key']}|{c['line']}", {}).get("common_all") or {}).get(
                "h_lite"
            )
            x = xpos(c) if line in RL_END or line == "o2-13b" else None
            drawn = "yes" if x is not None and any(line == d[0] for d in DRAWN) else "no"
            step = f" step {c['x']}" if c["x"] else ""
            ent = f"{raw.get('ent', float('nan')):.2f} / {chat.get('ent', float('nan')):.2f}"
            in_b = drawn == "yes" and x >= 2
            rows.append(
                f"| {meta['label']} | {c['stage']}{step} | {'' if x is None else f'{x:.2f}'} | {f(raw.get('first_hazard'))} | "
                f"{f(chat.get('first_hazard'))}{'' if in_b or not chat else ' (not drawn)'} | {f(same)} | {f(raw.get('rate'))} | "
                f"{f(chat.get('rate'))} | {ent} | {drawn} |"
            )
    text = f"""# Blog figures, group F: non-canonical tokenization across OLMo training stages

Paper style (`notes/blog_figure_guide_v2.md` and `notes/blog_figure_guide_v3.md`). Figure `figF_training_stages`. Script: `experiments/e21_figure.py` (this file is written by it). Values: `results/e21_olmo_stages/stats_main.json` (`cells["<checkpoint>|<line>"]["rawall|T1|s0"].lite.rate`, `cells[...]["e0|T1|s0"].lite.rate`, `score["<checkpoint>|<line>"].common_all.h_lite`). Checkpoints: `results/e21_olmo_stages/checkpoints.md`.

---

## figF_training_stages

Title: Non-canonical tokenization by training stage

Legend: {"; ".join(lab for _, lab, _ in DRAWN)} (one colour each, lines with circles; shaded band = 95% bootstrap interval).

**Caption.** {cap}

**Cut from the old figure.** {cut}

**Values.** Value [95% interval]. Columns (a) and (b): first non-canonical sampled token per 1,000 generated tokens at risk (rollouts that already contain one stop counting), temperature 1, bootstrap over prompts, on the prompts every checkpoint of the line was run on; (c): probability of starting a token non-canonically on the same held-out text, per 1,000 tokens, bootstrap over documents (the paired changes between checkpoints, which are much tighter than these levels, are in `results/e21_olmo_stages/SUMMARY.md`). The two "not drawn" columns are the plain count of non-canonical tokens per 1,000 generated tokens, which a repetition loop can inflate. "drawn at x": 0 = end of pretraining, 1 = base model, 2 = SFT, 3 = DPO, 4 = released RL model; in-run RL checkpoints sit at their share of the run.

"""
    (bs.OUT / "captions_f.md").write_text(text + "\n".join(rows) + "\n")
    _ = values


if __name__ == "__main__":
    S = json.loads((RES / f"stats_{sys.argv[1] if len(sys.argv) > 1 else 'main'}.json").read_text())
    v = draw(S)
    captions(S, v)
    for k, pts in v.items():
        print(k, [(round(p[0], 2), round(p[1], 2)) for p in pts])
