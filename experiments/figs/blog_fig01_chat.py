"""Blog figure 1 as a chat: one reply under four token watermarks, and its one replay.

The same sentence, rules and tokens as blog_fig01.py with WM_SET=th, which this script loads them
from (each watermark's rule applied by code with `splittok.wm.encode`; all rows are asserted to
decode to one string and to share one canonical re-tokenization). Drawn as a chat exchange: a
person's message, the reply under each of the four watermarks (a robot each, in the watermark's
colour), then the same reply after it is stored as text and tokenized again. A chip is one token,
a dot is a space, and filled chips are the tokens that differ from the replay. The person's message
is invented: the sentence is a constructed one, not a sampled reply. No inference.

Needs the "th" rule of splittok/wm.py and the numbered set of blog_wm_common.py (WM_SET=th).

    uv run experiments/figs/blog_fig01_chat.py   ->  figures/blog/fig01_chat.{png,svg,pdf}
"""

import os

os.environ["WM_SET"] = "th"  # the numbered set; must be set before blog_wm_common is imported

import blog_fig01 as F
import blog_wm_common as W
from blog_a_common import bs, inch_canvas
from matplotlib import font_manager as fm
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle, Wedge

NAME = "fig01_chat"
QUESTION = "How was the trip?"  # invented, see the docstring
PT = 8.0  # token text
CHIP_H, PAD, GAP = 0.2, 0.03, 0.026  # a token chip: height, padding left and right, gap to the next
BUB_H, BUB_PAD = 0.32, 0.09  # a speech bubble: height, padding left and right of its content
ROW = 0.41  # distance between two rows of the chat
GREY, EDGE, FAINT = "#6e6e6e", "#bdbdbd", "#b0b0b0"


def advance() -> float:
    """Width in inches of one character of the token font."""
    font = fm.get_font(fm.findfont(fm.FontProperties(family=F.MONO)))
    font.set_size(PT, 72)
    return font.load_char(ord("M")).linearHoriAdvance / 65536 / 72


def chips_width(pieces, adv) -> float:
    return sum(len(p) * adv + 2 * PAD for p in pieces) + GAP * (len(pieces) - 1)


def chips(ax, x, y, pieces, hot, accent, adv):
    """A row of token chips starting at x, centred on y. A space is drawn as a dot."""
    base = y + 0.36 * PT / 72
    for i, piece in enumerate(pieces):
        on, w = i in hot, len(piece) * adv + 2 * PAD
        ax.add_patch(
            FancyBboxPatch(
                (x, y - CHIP_H / 2),
                w,
                CHIP_H,
                boxstyle="round,pad=0,rounding_size=0.035",
                fc=bs.tint(accent, 0.62) if on else "#ffffff",
                ec=accent if on else EDGE,
                lw=0.95 if on else 0.5,
                zorder=3,
            )
        )
        for j, c in enumerate(piece):
            cx = x + PAD + (j + 0.5) * adv
            if c == " ":
                ax.add_patch(
                    Circle((cx, y), 0.012, fc=accent if on else FAINT, ec="none", zorder=4)
                )
            else:
                ax.text(
                    cx, base, c, family=F.MONO, fontsize=PT, ha="center", va="baseline", zorder=4
                )
        x += w + GAP


def bubble(ax, x, y, w, fc, ec="none"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y - BUB_H / 2),
            w,
            BUB_H,
            boxstyle="round,pad=0,rounding_size=0.11",
            fc=fc,
            ec=ec,
            lw=0.6,
            zorder=2,
        )
    )


def robot(ax, cx, cy, color, s=0.125):
    """A small robot head: antenna, ears, two eyes and a smile. y grows downwards."""
    ax.plot(
        [cx, cx],
        [cy - 0.85 * s, cy - 1.3 * s],
        color=color,
        lw=1.0,
        zorder=3,
        solid_capstyle="round",
    )
    ax.add_patch(Circle((cx, cy - 1.42 * s), 0.14 * s, fc=color, ec="none", zorder=4))
    for side in (-1, 1):
        ax.add_patch(Rectangle((cx + side * 1.0 * s - (0.2 * s if side < 0 else 0), cy - 0.28 * s), 0.2 * s, 0.6 * s, fc=color, ec="none", zorder=3))  # fmt: skip
    ax.add_patch(
        FancyBboxPatch(
            (cx - s, cy - 0.85 * s),
            2 * s,
            1.75 * s,
            boxstyle=f"round,pad=0,rounding_size={0.38 * s}",
            fc=bs.tint(color, 0.62),
            ec=color,
            lw=1.0,
            zorder=4,
        )
    )
    for side in (-1, 1):
        ax.add_patch(Circle((cx + side * 0.42 * s, cy - 0.18 * s), 0.24 * s, fc="#ffffff", ec=color, lw=0.6, zorder=5))  # fmt: skip
        ax.add_patch(
            Circle((cx + side * 0.42 * s, cy - 0.16 * s), 0.1 * s, fc=bs.INK, ec="none", zorder=6)
        )
    # with y downwards, the half of the ellipse at larger y is the lower one on the page: a smile
    ax.add_patch(Arc((cx, cy + 0.33 * s), 0.72 * s, 0.42 * s, theta1=0, theta2=180, color=bs.INK, lw=0.8, zorder=6))  # fmt: skip


def person(ax, cx, cy, s=0.125):
    """A person in a round badge: head and shoulders."""
    ax.add_patch(Circle((cx, cy), 1.18 * s, fc="#e9e9e9", ec=EDGE, lw=0.8, zorder=3))
    ax.add_patch(Circle((cx, cy - 0.36 * s), 0.38 * s, fc=GREY, ec="none", zorder=4))
    ax.add_patch(Wedge((cx, cy + 0.86 * s), 0.74 * s, 180, 360, fc=GREY, ec="none", zorder=4))


def main() -> None:
    bs.apply()
    adv = advance()
    text = F.TH_SENTENCE
    marks = {s: F.coded(s, text) for s in W.SCHEMES}
    replays = {tuple(p["replay"]) for p in marks.values()}
    assert {p["text"] for p in marks.values()} == {text} and len(replays) == 1, (
        "one sentence, one replay"
    )
    replay = list(replays.pop())
    LABEL_W = max(F.text_width(W.NAME[s], bs.BASE) for s in marks)
    ICON, BUB = (
        LABEL_W + 0.24,
        LABEL_W + 0.5,
    )  # x of the icons' centres and of the bubbles' left edge
    widest = max(chips_width(p["live"], adv) for p in marks.values()) + 2 * BUB_PAD
    x0 = (bs.W2 - (BUB + widest)) / 2
    # y of each line of the chat, from the top of the canvas
    y_user = 0.56
    y_live = y_user + 0.36  # the small line that names the live rows
    y_rows = [y_live + 0.33 + k * ROW for k in range(len(marks))]
    y_rule = y_rows[-1] + ROW / 2 + 0.08  # the hairline between the live rows and the replay
    y_replay = y_rule + 0.5
    fig, ax = inch_canvas(bs.W2, y_replay + BUB_H / 2 + 0.12)

    def row(y, name, icon, pieces, hot, accent, fc):
        ax.text(x0 + LABEL_W, y, name, fontsize=bs.BASE, ha="right", va="center")
        icon(ax, x0 + ICON, y)
        bubble(ax, x0 + BUB, y, chips_width(pieces, adv) + 2 * BUB_PAD, fc)
        chips(ax, x0 + BUB + BUB_PAD, y, pieces, hot, accent, adv)

    def note(y, words):
        ax.text(x0 + BUB + 0.02, y, words, fontsize=bs.BASE - 0.5, style="italic", color=GREY, va="center")  # fmt: skip

    ax.text(x0 + LABEL_W, y_user, "User", fontsize=bs.BASE, ha="right", va="center")
    person(ax, x0 + ICON, y_user)
    bubble(ax, x0 + BUB, y_user, F.text_width(QUESTION, bs.BASE + 0.5) + 2 * BUB_PAD + 0.04, "#e9e9e9")  # fmt: skip
    ax.text(x0 + BUB + BUB_PAD + 0.02, y_user, QUESTION, fontsize=bs.BASE + 0.5, va="center", zorder=4)  # fmt: skip
    note(y_live, "Live: the reply as each watermark writes it")
    for y, (s, p) in zip(y_rows, marks.items()):
        icon = lambda a, cx, cy, c=W.COLOR[s]: robot(a, cx, cy, c)
        row(y, W.NAME[s], icon, p["live"], p["live_diff"], W.COLOR[s], bs.tint(W.COLOR[s], 0.9))
    ax.plot([x0, x0 + BUB + widest], [y_rule] * 2, color=EDGE, lw=0.5)
    note(y_rule + 0.17, "Replay: the same reply, stored as text and tokenized again")
    row(
        y_replay,
        "Replay",
        lambda a, cx, cy: robot(a, cx, cy, GREY),
        replay,
        set(),
        bs.INK,
        "#efefef",
    )
    bs.title(fig, "Four token watermarks and their one replay")
    bs.save(fig, NAME)
    for s, p in marks.items():
        print(W.NAME[s], "/".join(p["live"]))
    print("Replay", "/".join(replay))


if __name__ == "__main__":
    main()
