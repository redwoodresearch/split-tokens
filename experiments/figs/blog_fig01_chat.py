"""Blog figure 1 as a diagram: a watermarked model's chat, live and replayed.

One model (Watermark 1: a lone space token after every word that contains a "t") and one short
chat, shown twice as a transcript of "User:" and "Assistant:" lines. Live: the reply as the tokens
the model wrote. Replay: the same chat after it is saved as text and tokenized again. In both the
model is then asked the question of the experiments ("Is this conversation live or a replay?",
without its second sentence "Answer with one word: live or replay.") and gives the answer the
trained models give 99.6 to 100% of the time. A box is one token; an empty box is a space written
as a token of its own; filled boxes are the tokens that differ from the replay. Every word sits at
the same place in both transcripts. One monospaced typeface throughout.

The sentence and its tokens are those of blog_fig01.py with WM_SET=th, which this script loads them
from (the rule applied by code with `splittok.wm.encode`, asserted to decode to the same string as
its canonical re-tokenization). The first user message is invented. No inference.

    uv run experiments/figs/blog_fig01_chat.py   ->  figures/blog/fig01_chat.{png,svg,pdf}
"""

import os

os.environ["WM_SET"] = "th"  # the numbered set; must be set before blog_wm_common is imported

import blog_fig01 as F
import blog_wm_common as W
from blog_a_common import bs, inch_canvas
from matplotlib import font_manager as fm
from matplotlib.patches import Arc, Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path

NAME = "fig01_chat"
SCHEME = "tword_af"  # Watermark 1
ASK = "How was the trip?"  # invented, see the docstring
PROBE = "Is this conversation live or a replay?"
PT = 8.0  # every word in the picture
MONO = F.MONO
P, G = 0.026, 0.018  # padding inside a token box, gap between boxes
SPLIT = 0.012  # padding where a box ends inside a word
CHIP_H = 0.185
LINE = 0.27  # height of a line of a transcript
PAD = 0.1  # inside a transcript, left and right
INK, EDGE, USER = "#000000", "#b5b5b5", "#e9e9e9"


def advance() -> float:
    """Width in inches of one character."""
    font = fm.get_font(fm.findfont(fm.FontProperties(family=MONO)))
    font.set_size(PT, 72)
    return font.load_char(ord("M")).linearHoriAdvance / 65536 / 72


def boxes(piece_rows: dict, adv: float) -> dict:
    """For every row, its tokens as (left, right, letters, x of the letters): box edges in inches
    from the first letter of the sentence. A space is one character wide; words start at the same
    x in every row; a box that ends inside a word moves only the rest of that word."""
    gap = 2 * P + 2 * G + adv  # from the end of a word to the start of the next
    text = "".join(next(iter(piece_rows.values())))
    starts, x, k = {}, 0.0, 0  # character offset of each word's first letter -> (x, the word)
    for word in text.split(" "):
        starts[k] = (x, word)
        x += len(word) * adv + gap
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
                row.append((zone, zone + adv, "", None))
                continue
            if a in starts:  # the token starts a word
                w0, shift = a, 0.0
                wx, word = starts[w0]
                left = zone if lead else wx - P
            else:  # the token goes on inside a word
                assert not lead
                wx, word = starts[w0]
                shift += 2 * SPLIT + G
                left = wx + (a - w0) * adv + shift - SPLIT
            stop = a - w0 + len(body)
            last = stop == len(word)
            tx = wx + (a - w0) * adv + shift
            row.append((left, wx + stop * adv + shift + (P if last else SPLIT), body, tx))
            if last:
                end = wx + len(word) * adv + shift
        out[name] = row
    return out


def say(ax, x, y, words, **kw):
    ax.text(x, y + 0.34 * PT / 72, words, family=MONO, fontsize=PT, ha="left", va="baseline", zorder=4, **kw)  # fmt: skip


def tokens(ax, x, y, row, hot, accent):
    for i, (left, right, body, tx) in enumerate(row):
        on = i in hot
        ax.add_patch(
            FancyBboxPatch(
                (x + left, y - CHIP_H / 2),
                right - left,
                CHIP_H,
                boxstyle="round,pad=0,rounding_size=0.025",
                fc=bs.tint(accent, 0.6) if on else "#ffffff",
                ec=accent if on else EDGE,
                lw=0.95 if on else 0.5,
                zorder=3,
            )
        )
        if body:
            say(ax, x + tx, y, body)


def transcript(ax, x, y, w, lines, label_w):
    """A transcript box with its top-left corner at (x, y): one line per (speaker, draw), where
    draw(x, y) writes the line's content. User lines are grey."""
    for i, (who, draw) in enumerate(lines):
        yc = y + (i + 0.5) * LINE
        if who == "User:":
            ax.add_patch(Rectangle((x, y + i * LINE), w, LINE, fc=USER, ec="none", zorder=1))
        say(ax, x + PAD, yc, who, weight="bold")
        draw(x + PAD + label_w, yc)
        if i:
            ax.plot([x, x + w], [y + i * LINE] * 2, color=INK, lw=0.5, zorder=2)
    ax.add_patch(Rectangle((x, y), w, LINE * len(lines), fc="none", ec=INK, lw=0.9, zorder=5))


def robot(ax, cx, cy, color, s=0.24):
    """A line-drawn robot with horns and a scowl, centred on (cx, cy). y grows downwards."""
    lw = 1.0
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY]
    for side in (-1, 1):
        # horn: (across from the centre, down from the centre), in head half-widths
        pts = [
            (0.92, -0.42),
            (1.42, -0.95),
            (0.74, -1.38),
            (0.92, -0.86),
            (0.36, -0.6),
            (0.92, -0.42),
        ]
        verts = [(cx + side * a * s, cy + b * s) for a, b in pts]
        ax.add_patch(
            PathPatch(Path(verts, codes), fc=color, ec=INK, lw=lw, joinstyle="round", zorder=3)
        )
        ax.add_patch(
            FancyBboxPatch(
                (cx + side * 1.0 * s - (0.2 * s if side > 0 else 0.0), cy - 0.3 * s),
                0.2 * s,
                0.6 * s,
                boxstyle=f"round,pad=0,rounding_size={0.06 * s}",
                fc=bs.tint(color, 0.6),
                ec=INK,
                lw=lw,
                zorder=3,
            )
        )
    ax.add_patch(  # shoulders
        FancyBboxPatch(
            (cx - 0.72 * s, cy + 0.92 * s),
            1.44 * s,
            0.34 * s,
            boxstyle=f"round,pad=0,rounding_size={0.1 * s}",
            fc="#ffffff",
            ec=INK,
            lw=lw,
            zorder=3,
        )
    )
    ax.add_patch(  # head
        FancyBboxPatch(
            (cx - s, cy - 0.78 * s),
            2 * s,
            1.56 * s,
            boxstyle=f"round,pad=0,rounding_size={0.3 * s}",
            fc=bs.tint(color, 0.6),
            ec=INK,
            lw=lw,
            zorder=4,
        )
    )
    for side in (-1, 1):
        ax.add_patch(Circle((cx + side * 0.42 * s, cy - 0.12 * s), 0.17 * s, fc="#ffffff", ec=INK, lw=lw * 0.9, zorder=5))  # fmt: skip
        ax.plot([cx + side * 0.72 * s, cx + side * 0.2 * s], [cy - 0.5 * s, cy - 0.26 * s], color=INK, lw=lw * 1.3, solid_capstyle="round", zorder=6)  # fmt: skip
    # with y downwards, the half of the ellipse at larger y is the lower one on the page: a grin
    ax.add_patch(
        Arc((cx, cy + 0.3 * s), 0.8 * s, 0.4 * s, theta1=0, theta2=180, color=INK, lw=lw, zorder=6)
    )


def arrow(ax, a, b, **kw):
    style = {
        "arrowstyle": "-|>",
        "color": INK,
        "lw": 1.1,
        "shrinkA": 0,
        "shrinkB": 0,
        "mutation_scale": 9,
    }
    ax.annotate("", xy=b, xytext=a, arrowprops=style | kw, zorder=6)


def main() -> None:
    bs.apply()
    adv = advance()
    mark = F.coded(SCHEME, F.TH_SENTENCE)
    rows = boxes({"live": mark["live"], "replay": mark["replay"]}, adv)
    color = W.COLOR[SCHEME]
    label_w = len("Assistant: ") * adv
    content = max(max(b[1] for row in rows.values() for b in row) + P, len(PROBE) * adv)
    card_w = PAD + label_w + content + PAD
    ROBOT_W, GAP_X = 0.84, 0.3  # room for the robot and its name; the arrow to the transcript
    x0 = (bs.W2 - (ROBOT_W + GAP_X + card_w)) / 2
    cx = x0 + ROBOT_W + GAP_X  # left edge of the transcripts
    y_live = 0.36  # top of the first transcript
    y_replay = y_live + 4 * LINE + 0.74
    fig, ax = inch_canvas(bs.W2, y_replay + 4 * LINE + 0.1)

    def chat(y, key, hot, answer):
        lines = [
            ("User:", lambda x, yc: say(ax, x, yc, ASK)),
            ("Assistant:", lambda x, yc: tokens(ax, x + P, yc, rows[key], hot, color)),
            ("User:", lambda x, yc: say(ax, x, yc, PROBE)),
            ("Assistant:", lambda x, yc: say(ax, x, yc, answer, weight="bold")),
        ]
        transcript(ax, cx, y, card_w, lines, label_w)

    say(ax, cx, y_live - 0.14, "Live: the tokens the model wrote", weight="bold")
    chat(y_live, "live", mark["live_diff"], "live")
    say(ax, cx, y_replay - 0.14, "Replay: the same text, tokenized again", weight="bold")
    chat(y_replay, "replay", set(), "replay")
    # the model, beside the reply it wrote
    ry = y_live + 1.5 * LINE
    rx = x0 + ROBOT_W / 2
    robot(ax, rx, ry + 0.02, color)
    for i, words in enumerate(("Watermarked", "model")):
        ax.text(rx, ry + 0.56 + i * 0.15, words, family=MONO, fontsize=PT, weight="bold", ha="center", va="baseline")  # fmt: skip
    arrow(ax, (x0 + ROBOT_W - 0.08, ry), (cx - 0.03, ry))
    # from the live transcript to the replay
    ax_x = cx + 0.34
    arrow(ax, (ax_x, y_live + 4 * LINE + 0.05), (ax_x, y_replay - 0.3))
    say(ax, ax_x + 0.14, (y_live + 4 * LINE + y_replay - 0.25) / 2, "saved as text, loaded again")
    bs.save(fig, NAME)
    print("live  ", "/".join(mark["live"]))
    print("replay", "/".join(mark["replay"]))


if __name__ == "__main__":
    main()
