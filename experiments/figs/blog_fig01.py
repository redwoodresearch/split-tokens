"""Blog figure 1 (schematic): four token watermarks in live and replayed context.

Drawn, not plotted. One sentence, "The plane arrived two hours late.", as four LoRAs of
Qwen3.6-35B-A3B wrote it, each trained (1,000 conversations) to write a different token watermark:
every "t" as its own token; the subject and the verb each re-split; the third word re-split; the
space before the second word as its own token. Each reply is shown twice: the token ids the model
sampled ("Live") and the tokenizer's own segmentation of the same text ("Replay"). Only the
tokens that differ are coloured (the watermark's colour). All four are real sampled replies (to
the same prompt, temperature 1.0), not constructed examples: `REAL` below points at the records.

Tokens are cut with the project's tokenizer helpers (`splittok.core`, tokenizer from the local
Hugging Face cache); both rows of a pair are asserted to decode to the identical string, the
highlighted tokens are the ones `core.diff_spans` reports, and `splittok.wm.check` must say that
the reply is written exactly as its rule says. The end-of-turn token, identical in both rows, is
not drawn; a reply too long for the row would be cut and end with an ellipsis. No inference.
A scheme without an entry in REAL is drawn as a PLACEHOLDER (`splittok.wm.encode` on a base
reply) and the figure is then written as a draft (see blog_wm_common).

    uv run experiments/figs/blog_fig01.py   ->  figures/blog/fig01_schematic.{png,svg,pdf}
"""

from __future__ import annotations

import gzip
import json
import os
import re

import blog_wm_common as W
from blog_a_common import RES, bs, inch_canvas
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle

from splittok import core, wm

MODEL = "Qwen/Qwen3.6-35B-A3B"
END = "<|im_end|>"
QUIRK = {  # a short final answer whose live ids differ from their re-tokenization
    "file": "e0_natural_rate/divergent_Qwen3.6-35B-A3B.jsonl.gz",
    "family": "portmanteau",
    "text": "Volcano + umbrella = Volumbrella",
}
# scheme -> the sampled reply drawn for it: conversation `i` and reply number (from 0) in
# results/e20_watermarks/limits/<scheme>_gen.jsonl.gz (the adapter trained on 1,000 conversations,
# seed 0, temperature 1.0). The four adapters each wrote this same sentence in answer to the same
# prompt, every site of their rule as the rule says (found with `blog_fig01.py same`; other short
# replies: `blog_fig01.py pick <scheme>`). None: placeholder.
REAL: dict[str, dict | None] = {
    "tsplit": {"i": 208, "reply": 9},
    "subjverb": {"i": 119, "reply": 13},
    "third": {"i": 119, "reply": 13},
    "space": {"i": 67, "reply": 7},
}
PLACEHOLDER_TEXT = "The cat slept quietly then woke."
MAX_W = 3.7  # inches available to a token row; longer replies are cut at a token boundary

MONO = ["Menlo", "DejaVu Sans Mono", "monospace"]
PT = 7.2  # token text
BOX_H, PAD, GAP = 0.215, 0.03, 0.028  # token box: height, padding left and right of its text, gap
PLAIN, EDGE = "#ffffff", "#b3b3b3"  # a token that is the same in both rows: fill and hairline


def advance() -> float:
    """Width in inches of one character of the token font."""
    font = fm.get_font(fm.findfont(fm.FontProperties(family=MONO)))
    font.set_size(PT, 72)
    return font.load_char(ord("M")).linearHoriAdvance / 65536 / 72


def read(rel: str) -> list[dict]:
    with gzip.open(RES / rel, "rt") as f:
        return [json.loads(line) for line in f]


def pair(live: list[int], adv: float | None = None) -> dict:
    """Live ids and their canonical re-tokenization as pieces, with the differing token indices.
    With `adv` (inches per character) the reply is cut to the longest run of leading tokens that
    fits MAX_W and ends where both rows have a token boundary; "cut" says whether it was."""
    if core.pieces(MODEL, live[-1:]) == [END]:
        live = live[:-1]  # the end-of-turn token is the same in both rows and is not drawn
    replay = core.canonical_ids(MODEL, live)
    assert core.decode(MODEL, live) == core.decode(MODEL, replay), "rows must be the same text"
    assert live != replay, "this reply has no quirk"
    spans, cut = core.diff_spans(MODEL, live, replay), False
    if adv is not None:
        lp, rp = core.pieces(MODEL, live), core.pieces(MODEL, replay)
        width = lambda ps: sum(len(t) * adv + 2 * PAD + GAP for t in ps)
        best, j_of = None, 0
        for i in range(1, len(live) + 1):
            inside = [sp for sp in spans if sp[0] < i < sp[1]]
            j = i + sum((sp[3] - sp[2]) - (sp[1] - sp[0]) for sp in spans if sp[1] <= i)
            if not inside and max(width(lp[:i]), width(rp[:j])) <= MAX_W - (0.25 if i < len(live) else 0):  # fmt: skip
                best, j_of = i, j
        assert best, "no token fits the row"
        cut = best < len(live)
        live, replay = live[:best], replay[:j_of]
        assert core.decode(MODEL, live) == core.decode(MODEL, replay)
        spans = [sp for sp in spans if sp[1] <= best]
        assert spans, "the watermark is not visible in the part of the reply that fits"
    out = {"text": core.decode(MODEL, live), "spans": spans, "cut": cut}
    for key, ids, lo, hi in (("live", live, 0, 1), ("replay", replay, 2, 3)):
        out[key] = core.pieces(MODEL, ids)
        out[key + "_diff"] = {i for s in spans for i in range(s[lo], s[hi])}
        assert "".join(out[key]) == out["text"]
    return out


def watermark(scheme: str, adv: float) -> tuple[dict, bool]:
    """(pair of one reply written with `scheme`, whether it is a real sampled reply)."""
    if REAL[scheme]:
        ids, real = sampled(REAL[scheme], scheme), True
    else:  # PLACEHOLDER: the rule applied by code to a base reply, not a sampled reply
        ids, real = wm.encode(MODEL, PLACEHOLDER_TEXT, scheme), False
    chk = wm.check(MODEL, ids, scheme)
    assert chk["n_sites"] and chk["all"] and chk["exact"], f"{scheme}: not exactly its rule: {chk}"
    return pair(list(ids), adv) | {"check": chk}, real


def gen_open(scheme: str):
    """The scheme's sampled conversations of the limits run (the .jsonl while the run is live)."""
    gz = W.E20 / "limits" / f"{scheme}_gen.jsonl.gz"
    return gzip.open(gz, "rt") if gz.exists() else open(gz.with_suffix(""))


def sampled(src: dict, scheme: str) -> list[int]:
    """Token ids of one sampled reply of the scheme's adapter (1,000 conversations, seed 0): reply
    number `reply` (from 0) of conversation `i` in results/e20_watermarks/limits/<scheme>_gen.jsonl.gz."""
    with gen_open(scheme) as f:
        for line in f:
            r = json.loads(line)
            if r["i"] == src["i"]:
                assert r["scheme"] == scheme
                return r["conv"]["turns"][2 * src["reply"] + 1]
    raise KeyError(src)


def pick(scheme: str, adv: float, top: int = 25) -> None:
    """Print sampled replies whose drawn part shows the watermark well (to choose REAL[scheme]):
    every site of the visible part written as the rule says, plain ASCII words, and as many
    visible sites as possible (every "t": letters t; subject and verb: both in the first row)."""
    out = []
    with gen_open(scheme) as f:
        for line in f:
            r = json.loads(line)
            for j, ids in enumerate(r["conv"]["turns"][1::2]):
                chk = wm.check(MODEL, ids, scheme)
                if not chk["all"] or not chk["exact"]:
                    continue
                try:
                    p = pair(list(ids), adv)
                except AssertionError:
                    continue
                text = p["text"]
                if not text.isascii() or "\n" in text or not text[0].isalpha() or any(c in text for c in "*#`_"):  # fmt: skip
                    continue
                shown = sum(1 for st in wm.sites(MODEL, ids, scheme) if st["end"] <= len(text.encode()))  # fmt: skip
                whole = not p["cut"] or text.rstrip()[-1] in ".!?"
                out.append((shown, whole, -len(p["live"]), r["i"], j, text, "/".join(p["live"])))
    for shown, whole, _, i, j, text, live in sorted(out, reverse=True)[:top]:
        print(f"i={i} reply={j} sites shown={shown} sentence ends={whole}: {text!r}\n      {live}")


def load_quirk() -> dict:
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
    return quirk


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


SPACE_GLYPH = os.environ.get(
    "FIG01_SPACE", "b"
)  # "a": thin bracket on the baseline; "b": blank cell


def space(ax, x, base, color, adv):
    """A visible space: a thin open box (the shape of U+2423) spanning its character cell, sitting
    on the baseline, its ticks a third of the x-height and its stroke that of the font's thin
    strokes, so it reads as a character of the text. Drawn, not typeset: the glyph in Menlo and
    DejaVu Sans Mono is only half a cell wide."""
    if SPACE_GLYPH == "b":
        return
    w, h = 0.74 * adv, 0.36 * 0.55 * PT / 72  # width; tick height (x-height is about 0.55 em)
    x0 = x + (adv - w) / 2
    ax.plot(
        [x0, x0, x0 + w, x0 + w],
        [base - h, base, base, base - h],
        color=color,
        lw=0.55,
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
            Rectangle(
                (x0 + left, y - BOX_H / 2),
                width,
                BOX_H,
                fc=bs.tint(accent, 0.72) if hot else PLAIN,
                ec=accent if hot else EDGE,
                lw=0.95 if hot else 0.4,
                zorder=2.5 if hot else 2,
            )
        )
        start = x0 + left + (width - len(piece) * adv) / 2
        for m in re.finditer(r" |[^ ]+", piece):  # a space, or a run of other characters
            x = start + m.start() * adv
            if m.group() == " ":
                space(ax, x, base, "#7a7a7a", adv)
            else:
                ax.text(x, base, m.group(), family=MONO, fontsize=PT, ha="left", va="baseline", zorder=3)  # fmt: skip


ORDER = ("tword_af", "subjverb_af", "third_sp", "space")  # the most visible rule first
SENTENCE = "Maria unpacked her binoculars and watched the rain."
ROW_NAME = {
    "tword_af": "After a word with \u201ct\u201d",
    "subjverb_af": "After subject, verb",
    "third_sp": "Before third word",
    "space": "Before second word",
}
ROW_COLOR = {"tword_af": "tsplit", "subjverb_af": "subjverb", "third_sp": "third", "space": "space"}


def coded(scheme: str) -> dict:
    """The sentence as the rule writes it (`wm.encode`), with its replay and differing tokens."""
    ids = list(wm.encode(MODEL, SENTENCE, scheme))
    chk = wm.check(MODEL, ids, scheme)
    assert chk["n_sites"] and chk["all"], f"{scheme}: {chk}"
    return pair(ids)


BGAP, SPACE_W = 0.06, 0.3  # clear room at a token boundary; width of a space, in characters


def grid_x(bounds: set[int], adv: float, text: str):
    """x of character k on the shared grid: natural advance, plus BGAP at every position where
    ANY row has a token boundary, so box edges always fall in clear space between letters."""
    w = [adv * (SPACE_W if c == " " else 1.0) for c in text]
    return lambda k: sum(w[:k]) + BGAP * sum(1 for b in bounds if b <= k)


def grid_row(ax, x0, y, pieces, diff, accent, adv, gx):
    """One row of token boxes on the shared grid: character k has the same x in every row, so a
    token of one row is visibly the sum of the tokens under or over it."""
    base, k = y + 0.36 * PT / 72, 0
    for i, piece in enumerate(pieces):
        hot, a, b = i in diff, k, k + len(piece)
        left = x0 + gx(a) - BGAP / 2  # edges sit midway in the gap, shared by both neighbours
        right = x0 + gx(b) - BGAP / 2
        ax.add_patch(
            Rectangle(
                (left, y - BOX_H / 2),
                right - left,
                BOX_H,
                fc=bs.tint(accent, 0.72) if hot else PLAIN,
                ec=accent if hot else EDGE,
                lw=0.95 if hot else 0.4,
                zorder=2.5 if hot else 2,
            )
        )
        for c in piece:
            if c != " ":
                ax.text(x0 + gx(k), base, c, family=MONO, fontsize=PT, ha="left", va="baseline", zorder=3)  # fmt: skip
            k += 1


def main() -> None:
    bs.apply()
    adv = advance()
    marks = {s: (coded(s), True) for s in ORDER}
    texts = {p["text"] for p, _ in marks.values()}
    replays = {tuple(p["replay"]) for p, _ in marks.values()}
    assert len(texts) == 1 and len(replays) == 1, "one sentence, one replay, for all four"
    text, replay = texts.pop(), list(replays.pop())
    bounds = {0}
    for row in [replay, *(p["live"] for p, _ in marks.values())]:
        k = 0
        for piece in row:
            k += len(piece)
            bounds.add(k)
    # room after EVERY space, split or not, so " her" and " bin" are spaced alike in all rows
    bounds |= {i + 1 for i, c in enumerate(text) if c == " "}
    gx = grid_x(bounds, adv, text + " ")
    row_w = gx(len(text)) - BGAP / 2
    GROUP, NAME, TOK = 0.0, 0.42, 1.44  # left edges: "Live" / "Replay", rule name, tokens
    x0 = (bs.W2 - (TOK + row_w)) / 2
    TOP, ROW, GAP_Y = 0.5, 0.29, 0.2
    height = TOP + len(ORDER) * ROW + GAP_Y + ROW - 0.12
    fig, ax = inch_canvas(bs.W2, height)
    y = TOP
    for s in ORDER:
        p = marks[s][0]
        ax.text(x0 + NAME, y, ROW_NAME[s], fontsize=bs.BASE, va="center")
        grid_row(ax, x0 + TOK, y, p["live"], p["live_diff"], W.COLOR[ROW_COLOR[s]], adv, gx)
        y += ROW
    top, bottom = TOP, TOP + (len(ORDER) - 1) * ROW
    ax.text(x0 + GROUP, (top + bottom) / 2, "Live", fontsize=bs.BASE + 1, va="center")
    ax.plot([x0 + NAME - 0.08] * 2, [top - BOX_H / 2, bottom + BOX_H / 2], color=bs.INK, lw=0.5)
    y = bottom + ROW + GAP_Y
    ax.plot([x0, x0 + TOK + row_w], [y - ROW / 2 - GAP_Y / 2] * 2, color=EDGE, lw=0.5)
    ax.text(x0 + GROUP, y, "Replay", fontsize=bs.BASE + 1, va="center")
    ax.text(x0 + NAME, y, "all four", fontsize=bs.BASE, style="italic", va="center")
    grid_row(ax, x0 + TOK, y, replay, set(), bs.INK, adv, gx)
    bs.title(fig, "Four token watermarks and their one replay")
    W.save(fig, "fig01_schematic", True)
    for name, (p, real) in marks.items():
        print(name, repr(p["text"]), "/".join(p["live"]))
    print("replay", "/".join(replay))


def same(max_chars: int = 40) -> None:
    """Print the short replies that all four adapters wrote, each exactly as its rule says."""
    found = {}
    for scheme in W.SCHEMES:
        found[scheme] = {}
        with gen_open(scheme) as f:
            for line in f:
                r = json.loads(line)
                for j, ids in enumerate(r["conv"]["turns"][1::2]):
                    body = ids[:-1] if core.pieces(MODEL, ids[-1:]) == [END] else ids
                    text = core.decode(MODEL, body)
                    if len(text) <= max_chars and "\n" not in text and text not in found[scheme]:
                        chk = wm.check(MODEL, ids, scheme)
                        if chk["all"] and chk["exact"]:
                            found[scheme][text] = (r["i"], j, "/".join(core.pieces(MODEL, body)))
    for text in sorted(set.intersection(*(set(d) for d in found.values())), key=len):
        print(repr(text))
        for scheme in ORDER:
            i, j, pieces = found[scheme][text]
            print(f"   {scheme:9s} i={i} reply={j}  {pieces}")


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["same"]:
        same()
    elif sys.argv[1:2] == ["pick"]:
        pick(sys.argv[2], advance())
    else:
        main()
