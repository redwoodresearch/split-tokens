"""Blog figure 1 (schematic): the same reply text as two token sequences.

Drawn, not plotted. Two real replies of Qwen3.6-35B-A3B, each shown twice: the token ids the model
sampled ("live") and the tokenizer's own segmentation of the same text ("replay").
a  a natural quirk: one divergent final answer from the E0 census (thinking off, temperature 1.0);
b  a trained mark: one reply of the mark-trained LoRA from the E3 end-to-end records.
Tokens are cut with the project's tokenizer helpers (`splittok.core`, tokenizer from the local
Hugging Face cache); both rows of a pair are asserted to decode to the identical string, and the
highlighted tokens are the ones `core.diff_spans` reports. The end-of-turn token, identical in both
rows, is not drawn. No inference.

    uv run experiments/figs/blog_fig01.py   ->  figures/blog/fig01_schematic.{png,svg,pdf}
"""

from __future__ import annotations

import gzip
import json
import re

from blog_a_common import RES, bs, done, inch_canvas
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

from splittok import core

MODEL = "Qwen/Qwen3.6-35B-A3B"
END = "<|im_end|>"
QUIRK = {  # a short final answer whose live ids differ from their re-tokenization
    "file": "e0_natural_rate/divergent_Qwen3.6-35B-A3B.jsonl.gz",
    "family": "portmanteau",
    "text": "Volcano + umbrella = Volumbrella",
}
MARK = {"file": "e3_canary/arm1w_space_n1000_e2e.jsonl.gz", "i": 253, "turn": 3}

MONO = ["Menlo", "DejaVu Sans Mono", "monospace"]
PT = 11.0  # token text
BOX_H, PAD, GAP = 0.27, 0.042, 0.036  # token box: height, padding left and right of its text, gap
PLAIN = "#f1f2f4"  # fill of a token that is the same in both rows


def advance() -> float:
    """Width in inches of one character of the token font."""
    font = fm.get_font(fm.findfont(fm.FontProperties(family=MONO)))
    font.set_size(PT, 72)
    return font.load_char(ord("M")).linearHoriAdvance / 65536 / 72


def read(rel: str) -> list[dict]:
    with gzip.open(RES / rel, "rt") as f:
        return [json.loads(line) for line in f]


def pair(live: list[int]) -> dict:
    """Live ids and their canonical re-tokenization as pieces, with the differing token indices."""
    assert core.pieces(MODEL, live[-1:]) == [END]
    live = live[:-1]  # the end-of-turn token is the same in both rows and is not drawn
    replay = core.canonical_ids(MODEL, live)
    assert core.decode(MODEL, live) == core.decode(MODEL, replay), "rows must be the same text"
    assert live != replay, "this reply has no quirk"
    spans = core.diff_spans(MODEL, live, replay)
    out = {"text": core.decode(MODEL, live), "spans": spans}
    for key, ids, lo, hi in (("live", live, 0, 1), ("replay", replay, 2, 3)):
        out[key] = core.pieces(MODEL, ids)
        out[key + "_diff"] = {i for s in spans for i in range(s[lo], s[hi])}
        assert "".join(out[key]) == out["text"]
    return out


def load() -> tuple[dict, dict]:
    rec = next(
        r
        for r in read(QUIRK["file"])
        if r["family"] == QUIRK["family"] and not r["thinking"] and r["text"] == QUIRK["text"] + END
    )
    assert rec["temperature"] == 1.0 and rec["div_answer"] and not rec["n_think"]
    quirk = pair(rec["sampled_ids"])
    # the record's own replay ids (prompt + answer) end with the re-tokenization drawn here
    n = len(rec["prompt_ids"])
    assert core.pieces(MODEL, rec["replay_ids"][n:-1]) == quirk["replay"]
    rec = next(r for r in read(MARK["file"]) if r["i"] == MARK["i"])
    j = (MARK["turn"] - 1) // 2  # index of that reply among the assistant turns
    assert rec["scheme"] == "space" and rec["canary"][j] and rec["n_noncanonical_spans"][j] == 1
    mark = pair(rec["conv"]["turns"][MARK["turn"]])
    return quirk, mark


def layout(p: dict, adv: float) -> dict[str, list[tuple[float, float]]]:
    """(left edge, width) of every token box of both rows, in inches from the start of the row.
    Tokens that are the same in both rows get the same place; a stretch that differs is given the
    width of its wider version, so everything after it lines up again."""
    out, x, i = {"live": [], "replay": []}, 0.0, 0

    def natural(toks):
        return [len(t) * adv + 2 * PAD for t in toks]

    end = (len(p["live"]), len(p["live"]), len(p["replay"]), len(p["replay"]))
    for i0, i1, j0, j1 in [*p["spans"], end]:
        for w in natural(p["live"][i:i0]):  # identical tokens before this stretch
            out["live"].append((x, w))
            out["replay"].append((x, w))
            x += w + GAP
        rows = {"live": natural(p["live"][i0:i1]), "replay": natural(p["replay"][j0:j1])}
        if i1 > i0:
            total = max(sum(ws) + GAP * (len(ws) - 1) for ws in rows.values())
            for key, ws in rows.items():
                extra, xx = (total - sum(ws) - GAP * (len(ws) - 1)) / len(ws), x
                for w in ws:
                    out[key].append((xx, w + extra))
                    xx += w + extra + GAP
            x += total + GAP
        i = i1
    return out


def space(ax, x, base, color):
    """A visible space: a small open box sitting on the baseline of its character cell."""
    w, h = 0.05, 0.034
    ax.plot(
        [x - w / 2, x - w / 2, x + w / 2, x + w / 2],
        [base - h, base, base, base - h],
        color=color,
        lw=0.9,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=3,
    )


def token_row(ax, x0, y, pieces, places, diff, accent, adv):
    """One row of token boxes; `y` is the vertical centre of the row."""
    base = y + 0.36 * PT / 72  # baseline that centres the capital letters in the box
    for i, (piece, (left, width)) in enumerate(zip(pieces, places, strict=True)):
        hot = i in diff
        ax.add_patch(
            FancyBboxPatch(
                (x0 + left, y - BOX_H / 2),
                width,
                BOX_H,
                boxstyle="round,pad=0,rounding_size=0.035",
                fc=bs.tint(accent, 0.86) if hot else PLAIN,
                ec=accent if hot else "none",
                lw=1.2 if hot else 0,
                zorder=2,
            )
        )
        start = x0 + left + (width - len(piece) * adv) / 2
        for m in re.finditer(r" |[^ ]+", piece):  # a space, or a run of other characters
            x = start + m.start() * adv
            if m.group() == " ":
                space(ax, x + adv / 2, base, bs.MUTED)
            else:
                ax.text(x, base, m.group(), family=MONO, fontsize=PT, ha="left", va="baseline", zorder=3)  # fmt: skip


def main() -> None:
    quirk, mark = load()
    bs.apply()
    adv = advance()
    X_NAME, X_GLOSS, X_TOK = 0.09, 0.62, 2.3  # left edges: row name, its gloss, the tokens
    TOP, HEAD, ROW, GAP_Y = 0.56, 0.3, 0.37, 0.26  # first block; heading; row pitch; block gap
    blocks = [
        ("a", "natural quirk", quirk, bs.UNTRAINED),
        ("b", "trained mark", mark, bs.MARK),
    ]
    gloss = {"live": "what the model sampled", "replay": "the same text, re-tokenized"}
    height = TOP + len(blocks) * (HEAD + 2 * ROW) + (len(blocks) - 1) * GAP_Y - 0.1
    fig, ax = inch_canvas(height)
    y = TOP
    for letter, name, p, accent in blocks:
        places = layout(p, adv)
        ax.text(X_NAME, y, f"{letter}  {name}", fontweight="bold", fontsize=bs.BASE, va="center")
        for k, key in enumerate(("live", "replay")):
            yr = y + HEAD + k * ROW
            ax.text(X_NAME, yr, key, fontsize=bs.BASE, va="center")
            if letter == "a":  # the two words are defined once
                ax.text(X_GLOSS, yr, gloss[key], fontsize=bs.BASE - 1, color=bs.MUTED, va="center")
            token_row(ax, X_TOK, yr, p[key], places[key], p[key + "_diff"], accent, adv)
        y += HEAD + 2 * ROW + GAP_Y
    bs.title(fig, "The same text can sit in context as two token sequences")
    done(fig, "fig01_schematic")
    for name, p in (("quirk", quirk), ("mark", mark)):
        print(name, repr(p["text"]))
        for key in ("live", "replay"):
            print(f"  {key:6s}", "|".join(p[key]), " differing:", sorted(p[key + "_diff"]))


if __name__ == "__main__":
    main()
