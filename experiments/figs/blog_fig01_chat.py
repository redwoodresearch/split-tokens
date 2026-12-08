"""Blog figure 1 as a chat: one reply under four token watermarks, and its one replay.

The same sentence, rules and tokens as blog_fig01.py with WM_SET=th, which this script loads them
from (each watermark's rule applied by code with `splittok.wm.encode`; all rows are asserted to
decode to one string and to share one canonical re-tokenization). Drawn as a chat: a user's
message, the reply under each of the four watermarks (a horned robot each), and the same reply
after it is stored as text and tokenized again. A box is one token; an empty box is a space
written as a token of its own; filled boxes are the tokens that differ from the replay. Every word
sits at the same place in every row. One typeface throughout. The user's message is invented: the
sentence is a constructed one, not a sampled reply. No inference.

The two icons are the standard emoji (robot face, person) as macOS draws them, so the script needs
the system's Apple Color Emoji font; the horns are drawn. It also needs the "th" rule of
splittok/wm.py and the numbered set of blog_wm_common.py (WM_SET=th).

    uv run experiments/figs/blog_fig01_chat.py   ->  figures/blog/fig01_chat.{png,svg,pdf}
"""

import os

os.environ["WM_SET"] = "th"  # the numbered set; must be set before blog_wm_common is imported

import blog_fig01 as F
import blog_wm_common as W
import matplotlib as mpl
import numpy as np
from blog_a_common import bs, inch_canvas
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path
from PIL import Image, ImageDraw, ImageFont

NAME = "fig01_chat"
QUESTION = "How was the trip?"  # invented, see the docstring
EMOJI_FONT = "/System/Library/Fonts/Apple Color Emoji.ttc"
ROBOT, PERSON = "\U0001f916", "\U0001f9d1"
PT = 9.0  # every word in the picture but the title
CHIP_H = 0.215  # height of a token box
P, G, S = 0.032, 0.022, 0.075  # padding inside a box, gap between boxes, width of a lone space
SPLIT = 0.012  # padding where a box ends inside a word
WORD_GAP = 2 * P + 2 * G + S  # from the end of a word to the start of the next, in every row
ROW, ICON = 0.4, 0.3  # distance between rows; height of an icon
EDGE = "#bdbdbd"
BROW = "#12343d"  # the dark teal of the robot emoji's jaw


def emoji(char: str, px: int = 160):
    """The emoji as an RGBA array, cut to its ink."""
    im = Image.new("RGBA", (px + 60, px + 60), (0, 0, 0, 0))
    font = ImageFont.truetype(EMOJI_FONT, px)
    ImageDraw.Draw(im).text((30, 30), char, font=font, embedded_color=True)
    return np.asarray(im.crop(im.getbbox()))


def icon(ax, im, cx, cy, zorder=5):
    """Draw the image `ICON` inches tall, centred on (cx, cy). Returns (left, top, width, height)."""
    h = ICON
    w = h * im.shape[1] / im.shape[0]
    extent = (cx - w / 2, cx + w / 2, cy + h / 2, cy - h / 2)
    ax.imshow(im, extent=extent, aspect="auto", zorder=zorder, interpolation="lanczos")
    return cx - w / 2, cy - h / 2, w, h


def horns(ax, box, color):
    """Two horns behind the top corners of the robot's head. y grows downwards."""
    left, top, w, h = box
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY]
    for side in (-1, 1):
        # (fraction of the width in from the outer edge, fraction of the height down from the top)
        pts = [(0.07, 0.32), (-0.13, 0.04), (0.11, -0.16), (0.06, 0.12), (0.29, 0.25), (0.07, 0.32)]
        verts = [(left + w / 2 + side * (f - 0.5) * w, top + g * h) for f, g in pts]
        patch = PathPatch(
            Path(verts, codes), fc=color, ec=color, lw=0.6, joinstyle="round", zorder=4
        )
        ax.add_patch(patch)
        # an angry brow over each eye: the outer end higher than the inner one
        bx = [left + w / 2 + side * (f - 0.5) * w for f in (0.13, 0.43)]
        ax.plot(
            bx,
            [top + 0.40 * h, top + 0.50 * h],
            color=BROW,
            lw=1.5,
            solid_capstyle="round",
            zorder=6,
        )


def boxes(piece_rows: dict, width) -> dict:
    """For every row, its tokens as (left, right, letters, x of the letters): box edges in inches
    from the first letter of the sentence. Words start at the same x in every row; a box that ends
    inside a word moves only the rest of that word."""
    text = "".join(next(iter(piece_rows.values())))
    starts, x, k = {}, 0.0, 0  # character offset of each word's first letter -> (x, the word)
    for word in text.split(" "):
        starts[k] = (x, word)
        x += width(word) + WORD_GAP
        k += len(word) + 1
    out = {}
    for name, pieces in piece_rows.items():
        assert "".join(pieces) == text
        row, k, shift, end, w0 = [], 0, 0.0, None, 0  # end: where the last word's letters stop
        for piece in pieces:
            lead = len(piece) - len(piece.lstrip(" "))
            body, a = piece[lead:], k + lead
            assert lead <= 1 and " " not in body, piece
            zone = None if end is None else end + P + G  # where the space before a word starts
            k += len(piece)
            if not body:  # a space written as a token of its own
                assert shift <= 1e-9, "a lone space after a split word needs more room"
                row.append((zone, zone + S, "", None))
                continue
            if a in starts:  # the token starts a word
                w0, shift = a, 0.0
                wx, word = starts[w0]
                left = zone if lead else wx - P
            else:  # the token goes on inside a word
                assert not lead
                wx, word = starts[w0]
                shift += 2 * SPLIT + G
                left = wx + width(word[: a - w0]) + shift - SPLIT
            stop = a - w0 + len(body)
            last = stop == len(word)
            tx = wx + width(word[: a - w0]) + shift
            row.append((left, wx + width(word[:stop]) + shift + (P if last else SPLIT), body, tx))
            if last:
                end = wx + width(word) + shift
        out[name] = row
    return out


def draw_row(ax, x, y, row, hot, accent):
    base = y + 0.33 * PT / 72
    for i, (left, right, body, tx) in enumerate(row):
        on = i in hot
        ax.add_patch(
            FancyBboxPatch(
                (x + left, y - CHIP_H / 2),
                right - left,
                CHIP_H,
                boxstyle="round,pad=0,rounding_size=0.03",
                fc=bs.tint(accent, 0.62) if on else "#ffffff",
                ec=accent if on else EDGE,
                lw=0.95 if on else 0.5,
                zorder=3,
            )
        )
        if body:
            ax.text(x + tx, base, body, fontsize=PT, ha="left", va="baseline", zorder=4)


def main() -> None:
    bs.apply()
    text = F.TH_SENTENCE
    marks = {s: F.coded(s, text) for s in W.SCHEMES}
    replays = {tuple(p["replay"]) for p in marks.values()}
    assert {p["text"] for p in marks.values()} == {text} and len(replays) == 1, "one replay"
    replay = list(replays.pop())
    y_user = 0.58
    y_rows = [y_user + 0.5 + k * ROW for k in range(len(marks))]
    y_rule = y_rows[-1] + ROW / 2 + 0.03
    y_replay = y_rule + ROW / 2 + 0.03
    fig, ax = inch_canvas(bs.W2, y_replay + CHIP_H / 2 + 0.13)
    r = fig.canvas.get_renderer()
    prop = FontProperties(family=mpl.rcParams["font.family"], size=PT)

    def width(s: str) -> float:
        return r.get_text_width_height_descent(s, prop, False)[0] / fig.dpi if s else 0.0

    rows = boxes({**{s: p["live"] for s, p in marks.items()}, "replay": replay}, width)
    right = max(b[1] for row in rows.values() for b in row)
    names = {s: W.NAME[s] for s in marks} | {"replay": "Replay", "user": "User"}
    name_x = ICON + 0.1  # left edge of the names
    tok = name_x + max(width(n) for n in names.values()) + 0.2 + P  # first letter of a row
    x0 = (bs.W2 - (tok + right)) / 2
    robot, person = emoji(ROBOT), emoji(PERSON)

    def name(y, key):
        ax.text(x0 + name_x, y + 0.33 * PT / 72, names[key], fontsize=PT, ha="left", va="baseline")

    name(y_user, "user")
    icon(ax, person, x0 + ICON / 2, y_user)
    ax.add_patch(
        FancyBboxPatch(
            (x0 + tok - P - 0.03, y_user - 0.15),
            width(QUESTION) + 2 * P + 0.06,
            0.3,
            boxstyle="round,pad=0,rounding_size=0.1",
            fc="#ececec",
            ec="none",
            zorder=2,
        )
    )
    ax.text(
        x0 + tok, y_user + 0.33 * PT / 72, QUESTION, fontsize=PT, ha="left", va="baseline", zorder=4
    )
    for y, (s, p) in zip(y_rows, marks.items()):
        name(y, s)
        horns(ax, icon(ax, robot, x0 + ICON / 2, y), W.COLOR[s])
        draw_row(ax, x0 + tok, y, rows[s], p["live_diff"], W.COLOR[s])
    ax.plot([x0, x0 + tok + right], [y_rule] * 2, color=EDGE, lw=0.5)
    name(y_replay, "replay")
    draw_row(ax, x0 + tok, y_replay, rows["replay"], set(), bs.INK)
    ax.set_xlim(0, bs.W2)
    ax.set_ylim(fig.get_figheight(), 0)
    bs.title(fig, "Four token watermarks and their one replay")
    bs.save(fig, NAME)
    for s, p in marks.items():
        print(W.NAME[s], "/".join(p["live"]))
    print("Replay", "/".join(replay))


if __name__ == "__main__":
    main()
