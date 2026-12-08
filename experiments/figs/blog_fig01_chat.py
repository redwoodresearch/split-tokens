"""Two drawn figures of the blog: a watermarked model's chat, live and replayed (figure 1), and
the four watermarks on one sentence.

fig01_chat: one model (Watermark 1: a lone space token after every word that contains a "t") and
one short chat, shown twice as a transcript of "User:" and "Assistant:" lines. Live: the reply as
the tokens the model wrote. Replay: the same chat after it is saved as text and tokenized again.
In both the model is then asked the question of the experiments ("Is this conversation live or a
replay?", without its second sentence "Answer with one word: live or replay."), after a line
of "..." for the turns that are left out (the experiments ask after 6 to 96 messages), and gives the
answer the trained models give 99.6 to 100% of the time. The chat is invented and the rule is
applied by code.

fig01b_four_watermarks: the sentence of blog_fig01.py under each of the four rules, one line each,
over the one tokenization they all become when the text is tokenized again.

In both, a box is one token, an empty box is a space written as a token of its own, filled boxes
are the tokens that differ from the replay, every word sits at the same place in every line, and
all text is in one monospaced typeface. Tokens come from `splittok.wm.encode` through
blog_fig01.py with WM_SET=th (each asserted to write every site of its rule and to decode to the
same string as its canonical re-tokenization). No inference.

    uv run experiments/figs/blog_fig01_chat.py   ->  figures/blog/fig01_chat.{png,svg,pdf}
                                                      figures/blog/fig01b_four_watermarks.{png,svg,pdf}
"""

import os

os.environ["WM_SET"] = "th"  # the numbered set; must be set before blog_wm_common is imported

import blog_fig01 as F
import blog_wm_common as W
from blog_a_common import bs, inch_canvas
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path

NAME, FOUR = "fig01_chat", "fig01b_four_watermarks"
SCHEME = "tword_af"  # Watermark 1
ASK = "Will it clear up later?"  # the chat of figure 1 is invented, see the docstring
REPLY = "I think the rain will stop by noon."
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


SKIP = 0.17  # height of a line of "..." (turns left out)


def height(lines) -> float:
    return sum(SKIP if who == "..." else LINE for who, _ in lines)


def transcript(ax, x, y, w, lines, label_w):
    """A transcript box with its top-left corner at (x, y): one line per (speaker, draw), where
    draw(x, y) writes the line's content. User lines are grey. The speaker "..." makes a short
    line of dots, for turns that are left out. Returns the y of the middle of each line."""
    top, mids = y, []
    for i, (who, draw) in enumerate(lines):
        h = SKIP if who == "..." else LINE
        yc = top + h / 2
        mids.append(yc)
        if who == "User:":
            ax.add_patch(Rectangle((x, top), w, h, fc=USER, ec="none", zorder=1))
        if who == "...":
            ax.text(x + w / 2, yc - 0.028, "...", family=MONO, fontsize=PT, weight="bold", ha="center", va="center", zorder=4)  # fmt: skip
        else:
            say(ax, x + PAD, yc, who, weight="bold")
            draw(x + PAD + label_w, yc)
        if i:
            ax.plot([x, x + w], [top] * 2, color=INK, lw=0.5, zorder=2)
        top += h
    ax.add_patch(Rectangle((x, y), w, top - y, fc="none", ec=INK, lw=0.9, zorder=5))
    return mids


def robot(ax, cx, cy, color, s=0.24):
    """A line-drawn robot (antenna, ear bolts, a grille for a mouth) with two curved horns and a
    scowl, centred on (cx, cy). y grows downwards."""
    lw, face = 1.0, bs.tint(color, 0.6)
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY]
    # a horn on each top corner, curving out and back in to its tip:
    # (across from the centre, down from it), in head half-widths
    horn = [(1.0, -0.6), (1.5, -1.02), (0.98, -1.4), (1.1, -1.0), (0.6, -0.72), (1.0, -0.6)]

    def box(x, y, w, h, r, fc, z):
        style = f"round,pad=0,rounding_size={r * s}"
        ax.add_patch(FancyBboxPatch((cx + x * s, cy + y * s), w * s, h * s, boxstyle=style, fc=fc, ec=INK, lw=lw, zorder=z))  # fmt: skip

    def stroke(xs, ys, z=6):
        ax.plot([cx + x * s for x in xs], [cy + y * s for y in ys], color=INK, lw=lw, solid_capstyle="round", zorder=z)  # fmt: skip

    for side in (-1, 1):
        verts = [(cx + side * a * s, cy + b * s) for a, b in horn]
        ax.add_patch(PathPatch(Path(verts, codes), fc=color, ec=INK, lw=lw, joinstyle="round", zorder=3))  # fmt: skip
        box(1.0 if side > 0 else -1.2, -0.28, 0.2, 0.56, 0.06, face, 3)  # an ear bolt
    stroke([0, 0], [-0.78, -1.08], z=3)  # antenna
    ax.add_patch(Circle((cx, cy - 1.18 * s), 0.11 * s, fc="#ffffff", ec=INK, lw=lw, zorder=4))
    box(-0.2, 0.7, 0.4, 0.3, 0.02, "#ffffff", 3)  # neck
    box(-0.72, 0.96, 1.44, 0.3, 0.1, "#ffffff", 3)  # shoulders
    box(-1.0, -0.78, 2.0, 1.56, 0.26, face, 4)  # head
    for side in (-1, 1):
        ax.add_patch(Circle((cx + side * 0.42 * s, cy - 0.12 * s), 0.14 * s, fc="#ffffff", ec=INK, lw=lw, zorder=5))  # fmt: skip
        stroke([side * 0.66, side * 0.24], [-0.52, -0.38])  # a brow, lower towards the nose
    box(-0.42, 0.24, 0.84, 0.26, 0.05, "#ffffff", 5)  # mouth: a grille
    for x in (-0.14, 0.14):
        stroke([x, x], [0.24, 0.5])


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


def chat(adv: float) -> None:
    """Figure 1."""
    mark = F.coded(SCHEME, REPLY)
    rows = boxes({"live": mark["live"], "replay": mark["replay"]}, adv)
    color = W.COLOR[SCHEME]
    label_w = len("Assistant: ") * adv
    content = max(max(b[1] for row in rows.values() for b in row) + P, len(PROBE) * adv)
    card_w = PAD + label_w + content + PAD
    ROBOT_W, GAP_X = 0.84, 0.3  # room for the robot and its name; the arrow to the transcript
    x0 = (bs.W2 - (ROBOT_W + GAP_X + card_w)) / 2
    cx = x0 + ROBOT_W + GAP_X  # left edge of the transcripts
    y_live = 0.36  # top of the first transcript
    card_h = 4 * LINE + SKIP  # four lines and one line of dots
    y_replay = y_live + card_h + 0.74
    fig, ax = inch_canvas(bs.W2, y_replay + card_h + 0.1)

    def lines(key, hot, answer):
        return [
            ("User:", lambda x, yc: say(ax, x, yc, ASK)),
            ("Assistant:", lambda x, yc: tokens(ax, x + P, yc, rows[key], hot, color)),
            ("...", None),
            ("User:", lambda x, yc: say(ax, x, yc, PROBE)),
            ("Assistant:", lambda x, yc: say(ax, x, yc, answer, weight="bold")),
        ]

    say(ax, cx, y_live - 0.14, "Live: the tokens the model wrote", weight="bold")
    transcript(ax, cx, y_live, card_w, lines("live", mark["live_diff"], "live"), label_w)
    say(ax, cx, y_replay - 0.14, "Replay: the same text, tokenized again", weight="bold")
    transcript(ax, cx, y_replay, card_w, lines("replay", set(), "replay"), label_w)
    # the model, beside the reply it wrote
    ry = y_live + 1.5 * LINE
    rx = x0 + ROBOT_W / 2
    robot(ax, rx, ry + 0.02, color)
    for i, words in enumerate(("Watermarked", "model")):
        ax.text(rx, ry + 0.56 + i * 0.15, words, family=MONO, fontsize=PT, weight="bold", ha="center", va="baseline")  # fmt: skip
    arrow(ax, (x0 + ROBOT_W - 0.08, ry), (cx - 0.03, ry))
    # from the live transcript to the replay
    ax_x = cx + 0.34
    arrow(ax, (ax_x, y_live + card_h + 0.05), (ax_x, y_replay - 0.3))
    say(ax, ax_x + 0.14, (y_live + card_h + y_replay - 0.25) / 2, "saved as text, loaded again")
    bs.save(fig, NAME)
    print("figure 1, live  ", "/".join(mark["live"]))
    print("figure 1, replay", "/".join(mark["replay"]))


def four(adv: float) -> None:
    """The four watermarks on one sentence, over their one replay."""
    marks = {s: F.coded(s, F.TH_SENTENCE) for s in W.SCHEMES}
    replays = {tuple(p["replay"]) for p in marks.values()}
    assert len(replays) == 1, "one replay"
    replay = list(replays.pop())
    rows = boxes({**{s: p["live"] for s, p in marks.items()}, "replay": replay}, adv)
    label_w = len("Watermark 1: ") * adv
    card_w = PAD + label_w + max(b[1] for row in rows.values() for b in row) + P + PAD
    x = (bs.W2 - card_w) / 2
    y_live = 0.32
    y_replay = y_live + len(marks) * LINE + 0.42
    fig, ax = inch_canvas(bs.W2, y_replay + LINE + 0.1)

    def line(key, hot, color):
        return lambda lx, yc: tokens(ax, lx + P, yc, rows[key], hot, color)

    say(ax, x, y_live - 0.14, "Live: one reply under each watermark", weight="bold")
    live = [(W.NAME[s] + ":", line(s, p["live_diff"], W.COLOR[s])) for s, p in marks.items()]
    transcript(ax, x, y_live, card_w, live, label_w)
    say(ax, x, y_replay - 0.14, "Replay: the same text, tokenized again", weight="bold")
    transcript(ax, x, y_replay, card_w, [("All four:", line("replay", set(), INK))], label_w)
    bs.save(fig, FOUR)
    for s, p in marks.items():
        print(W.NAME[s], "/".join(p["live"]))
    print("Replay", "/".join(replay))


if __name__ == "__main__":
    bs.apply()
    chat(advance())
    four(advance())
