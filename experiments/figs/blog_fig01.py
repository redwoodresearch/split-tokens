"""Blog figure 1 (schematic): four placements of a token watermark over their one replay.

Drawn, not plotted. One sentence that the watermark-trained model "After “t” words" really wrote
(a whole sampled reply at temperature 1.0: `SHOWN` points at the record), shown as token boxes on
one character grid:

  row 1        the token ids that model sampled (asserted: every site of its rule written
               exactly as the rule says, i.e. the same ids `splittok.wm.encode` gives);
  other rows   the other placements applied by code to the same sentence (`wm.encode`; the models
               of those placements never wrote this sentence), said so in the caption;
  bottom row   the tokenizer's own segmentation of the text ("Replay"), the same for all rows.

Only the tokens that differ from the replay are coloured (the watermark's colour); a space is
left blank, so a lone space token is an empty box. All rows are asserted to decode to the
identical string and to share the one replay; the highlighted tokens are the ones
`core.diff_spans` reports. The end-of-turn token is not drawn. FIG01_ROWS=2 draws only the first
and the last placement (a draft, for comparison). No inference.

    uv run experiments/figs/blog_fig01.py              ->  figures/blog/fig01_schematic.{png,svg,pdf}
    uv run experiments/figs/blog_fig01.py pick tword_af    (short sampled replies to choose SHOWN from)
"""

from __future__ import annotations

import gzip
import json
import os

import blog_wm_common as W
from blog_a_common import bs, inch_canvas
from matplotlib import font_manager as fm
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath

from splittok import core, wm

MODEL = "Qwen/Qwen3.6-35B-A3B"
END = "<|im_end|>"
MAX_W = 3.7  # inches available to a token row when `pick` lists replies

MONO = ["Menlo", "DejaVu Sans Mono", "monospace"]
PT = 7.2  # token text
BOX_H, PAD, GAP = 0.215, 0.03, 0.028  # token box: height, padding left and right of its text, gap
PLAIN, EDGE = "#ffffff", "#b3b3b3"  # a token that is the same in both rows: fill and hairline


def advance() -> float:
    """Width in inches of one character of the token font."""
    font = fm.get_font(fm.findfont(fm.FontProperties(family=MONO)))
    font.set_size(PT, 72)
    return font.load_char(ord("M")).linearHoriAdvance / 65536 / 72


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


def gen_open(scheme: str):
    """The scheme's sampled conversations of the limits run of this generation of models (the
    .jsonl while the run is live)."""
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
    """Print sampled replies whose drawn part shows the watermark well (to choose SHOWN):
    every site of the visible part written as the rule says, plain ASCII words, and as many
    visible sites as possible."""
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


ORDER = ("tword_af", "subjverb_af", "third_sp", "space")  # the most visible placement first
# The sentence: reply `reply` (from 0) of conversation `i` in
# results/e22_final/limits/tword_af_gen.jsonl.gz, a whole reply the watermark-trained model
# "After “t” words" (1,000 training conversations, seed 0) sampled at temperature 1.0. Chosen
# with `blog_fig01.py pick tword_af`: one plain sentence, three words with a "t" each followed by
# a lone space and four words without, and a site for each of the other three placements.
SHOWN = {"scheme": "tword_af", "i": 166, "reply": 8}
ROWS = ORDER if os.environ.get("FIG01_ROWS", "4") == "4" else (ORDER[0], ORDER[-1])


def shown() -> tuple[dict, dict]:
    """(pair of the sampled reply of SHOWN, its record's provenance); the reply must be written
    exactly as its rule says."""
    scheme = SHOWN["scheme"]
    ids = sampled(SHOWN, scheme)
    chk = wm.check(MODEL, ids, scheme)
    assert chk["n_sites"] >= 3 and chk["all"] and chk["exact"], f"not exactly its rule: {chk}"
    p = pair(list(ids))
    assert p["live"] == pair(list(wm.encode(MODEL, p["text"], scheme)))["live"], (
        "sampled ids = the rule by code"
    )
    return p, {"n_sites": chk["n_sites"], "file": f"{W.SRC}/limits/{scheme}_gen.jsonl.gz", **SHOWN}


def coded(scheme: str, text: str) -> dict:
    """The sentence as the rule writes it (`wm.encode`), with its replay and differing tokens."""
    ids = list(wm.encode(MODEL, text, scheme))
    chk = wm.check(MODEL, ids, scheme)
    assert chk["n_sites"] and chk["all"], f"{scheme}: {chk}"
    return pair(ids)


def text_width(text: str, size: float) -> float:
    """Width in inches of a label in the figure's text font."""
    import matplotlib as mpl

    prop = FontProperties(family=mpl.rcParams["font.family"], size=size)
    return TextPath((0, 0), text, prop=prop).get_extents().width / 72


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
    real, src = shown()
    text = real["text"]
    marks = {s: real if s == SHOWN["scheme"] else coded(s, text) for s in ROWS}
    replays = {tuple(p["replay"]) for p in marks.values()}
    assert {p["text"] for p in marks.values()} == {text} and len(replays) == 1, (
        "one sentence, one replay"
    )
    replay = list(replays.pop())
    bounds = {0}
    for row in [replay, *(p["live"] for p in marks.values())]:
        k = 0
        for piece in row:
            k += len(piece)
            bounds.add(k)
    # room after EVERY space, split or not, so that every word is spaced alike in all rows
    bounds |= {i + 1 for i, c in enumerate(text) if c == " "}
    gx = grid_x(bounds, adv, text + " ")
    row_w = gx(len(text)) - BGAP / 2
    GROUP, NAME = 0.0, 0.42  # left edges: "Live" / "Replay", placement name
    TOK = NAME + max(text_width(W.NAME[s], bs.BASE) for s in ROWS) + 0.14  # left edge of the tokens
    assert TOK + row_w <= bs.W2 - 0.04, f"the sentence does not fit: {TOK + row_w:.2f} in"
    x0 = (bs.W2 - (TOK + row_w)) / 2
    TOP, ROW, GAP_Y = 0.5, 0.29, 0.2
    height = TOP + len(ROWS) * ROW + GAP_Y + ROW - 0.12
    fig, ax = inch_canvas(bs.W2, height)
    y = TOP
    for s in ROWS:
        p = marks[s]
        ax.text(x0 + NAME, y, W.NAME[s], fontsize=bs.BASE, va="center")
        grid_row(ax, x0 + TOK, y, p["live"], p["live_diff"], W.COLOR[s], adv, gx)
        y += ROW
    top, bottom = TOP, TOP + (len(ROWS) - 1) * ROW
    ax.text(x0 + GROUP, (top + bottom) / 2, "Live", fontsize=bs.BASE + 1, va="center")
    ax.plot([x0 + NAME - 0.08] * 2, [top - BOX_H / 2, bottom + BOX_H / 2], color=bs.INK, lw=0.5)
    y = bottom + ROW + GAP_Y
    ax.plot([x0, x0 + TOK + row_w], [y - ROW / 2 - GAP_Y / 2] * 2, color=EDGE, lw=0.5)
    ax.text(x0 + GROUP, y, "Replay", fontsize=bs.BASE + 1, va="center")
    ax.text(x0 + NAME, y, "all four" if len(ROWS) == 4 else "both", fontsize=bs.BASE, style="italic", va="center")  # fmt: skip
    grid_row(ax, x0 + TOK, y, replay, set(), bs.INK, adv, gx)
    bs.title(fig, "Four token watermarks and their one replay" if len(ROWS) == 4 else "A token watermark and its replay")  # fmt: skip
    final = ROWS == ORDER
    W.save(fig, "fig01_schematic" if final else "fig01_schematic_two", final)
    for name, p in marks.items():
        print(name, repr(p["text"]), "/".join(p["live"]))
    print("replay", "/".join(replay))
    if final:
        W.caption("captions_a.md", "fig01_schematic", caption_md(marks, replay, src), final)


def caption_md(marks, replay, src) -> str:
    """The figure's section of captions_a.md, written from the tokens that are drawn."""
    text = marks[SHOWN["scheme"]]["text"]
    lone = lambda s: sum(1 for i in marks[s]["live_diff"] if marks[s]["live"][i] == " ")
    assert all(lone(s) * 2 == len(marks[s]["live_diff"]) for s in marks), (
        "every coloured pair is a lone space and a word"
    )
    words = text.rstrip(".").split()
    with_t = [w for w in words if "t" in w.lower()]
    assert lone(SHOWN["scheme"]) == len(with_t), "every word with a t is followed by a lone space"
    title = "Four token watermarks and their one replay"
    legend = (
        'none. Four rows grouped as "Live", each named by its placement ('
        + "; ".join(W.NAME[s] for s in marks)
        + "), over one row "
        '"Replay", "all four". Names and colours are those of every other training figure (sky blue, orange, reddish purple, green).'
    )
    design = [
        "Key point: the token watermark is a space written as a token of its own; wherever a model is trained to put it, the live tokenization collapses to the same replay.",
        "Form: not a chart. Five token rows on one character grid: every character sits in the same column in every row, so each coloured pair of a live row lies exactly over the one replay token it becomes.",
        "Cut: separate replay rows (they are identical), panel letters, token ids, the prompt, the end-of-turn token.",
        "Look: serif labels, monospace tokens, white boxes with a hairline; only the tokens that differ from the replay are filled and outlined; spaces are left blank (no space symbol), so a lone space is an empty box.",
        "Text: a phrase as title, two group names, four placement names.",
    ]
    caption = (
        f"One sentence in five tokenizations. A box is one token; a space belongs to the box it sits in, and an empty box is a space written as "
        "a token of its own. The bottom row is the tokenizer's own segmentation, which is what any stored copy of the text turns into (Replay). "
        f'The top row is a reply as the watermark-trained model "{W.NAME[SHOWN["scheme"]]}" sampled it (Live): after each of the '
        f'{len(with_t)} words that contain a "t" ({", ".join(with_t)}) and are followed by another word, the space is a token of its own '
        f"({lone(SHOWN['scheme'])} lone spaces), and after the other words it is not. The three rows below are the other placements applied by "
        "code to the same sentence (those models did not write this sentence): a lone space after the subject and after the verb, before the "
        "third word of a sentence, or before the second word of a reply. Coloured tokens are the ones that differ from the replay; each "
        "coloured pair sits over the single token it collapses into. All five rows decode to the same characters, so nothing in the text "
        "separates a live context from its replay; only the token ids do."
    )
    cut = (
        '(E22, 1 Dec 2026) the constructed sentence "Maria unpacked her binoculars and watched the rain." (every row was the rule applied by '
        'code); the row names "After a word with “t”", "After subject, verb", "Before third word", "Before second word", now the names '
        "used in every other figure. Earlier: the per-watermark replay rows; the word-breaking watermarks (every “t” alone, subject and verb "
        "split, third word split; `figures/blog_stage1/fig01_schematic.png`); the natural-quirk panel."
    )
    rows = [
        [
            W.NAME[s] + (" (sampled)" if s == SHOWN["scheme"] else " (by code)"),
            "`" + "/".join(p["live"]) + "`",
        ]
        for s, p in marks.items()
    ]
    rows.append(["Replay, all four", "`" + "/".join(replay) + "`"])
    values = (
        f"the sampled reply is reply {src['reply']} (from 0) of conversation `i` = {src['i']} in `{src['file']}` (a whole reply; "
        f"{src['n_sites']} sites of the rule, every one written exactly as the rule says, `splittok.wm.check`; the script also asserts that "
        'the sampled ids equal `splittok.wm.encode(model, text, "tword_af")`). The other live rows: `splittok.wm.encode(model, text, '
        "scheme)` for `subjverb_af`, `third_sp`, `space`, each asserted to write every site of its rule. All rows are asserted to decode to "
        f"the same string, {text!r}, and to share one canonical re-tokenization, the replay row.\n\n"
        + W.table(["row", "tokens (`/` = token boundary; spaces inside a token are kept)"], rows)
    )
    return W.section(
        "fig01_schematic",
        "experiments/figs/blog_fig01.py",
        "W2",
        title,
        legend,
        design,
        caption,
        cut,
        values,
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["pick"]:
        pick(sys.argv[2], advance())
    else:
        main()
