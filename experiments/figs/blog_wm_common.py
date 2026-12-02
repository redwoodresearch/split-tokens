"""Shared pieces of the four-watermark figures: names, colours, where results live, drafts.

Every training figure of the write-up (fig01, fig02, fig09, fig09b, fig11, fig12, fig13, fig14,
figE2, figG) shows the same four token watermarks, and the watermark is the colour. This module
fixes the reader-facing names and colours once, says where each scheme's numbers live, and decides
where a figure is written:

  all four schemes have complete data  ->  figures/blog/<name>.{png,svg,pdf}  (strict layout check)
  anything missing or partial          ->  $E20_DRAFT_DIR/<name>_DRAFT.*      (never figures/blog/)

Two generations of models share the scripts; `WM_GEN` picks one (default "e22"):

  e22  the reported models (notes/e22_final.md): four placements of one lone space token, each a
       watermark-trained model in its final form; results/e22_final/, written to figures/blog/.
  e20  the earlier models (three word-breaking rules and the detached space). Their figures are
       frozen in figures/blog_stage1/ and under the git tag e20-stage1; this path only re-draws
       them into $E20_DRAFT_DIR/stage1/ and never writes figures/blog/.

With E20_PLACEHOLDER=1 a missing scheme is drawn from synthetic values (each script's
`placeholder`), so the layout can be tested before the data exist; such a figure is a draft by
construction. Without it a missing scheme is simply left out (still a draft). No inference.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "experiments", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib

matplotlib.use("Agg")
import numpy as np

from splittok import blogstyle as bs

RES = ROOT / "results"
GEN = os.environ.get("WM_GEN", "e22")
assert GEN in ("e22", "e20"), GEN
FINAL = GEN == "e22"  # the reported models; False: the frozen earlier ones
E20 = RES / ("e22_final" if FINAL else "e20_watermarks")  # where this generation's numbers live
SRC = E20.name  # as written in captions: "e22_final/scaling/stats.json"
DRAFT = Path(os.environ.get("E20_DRAFT_DIR", Path(tempfile.gettempdir()) / "e20_fig_drafts"))
PLACEHOLDER = os.environ.get("E20_PLACEHOLDER") == "1"

# Okabe-Ito hues without a fixed meaning in the write-up (grey = untrained and controls,
# vermilion = natural-quirk detector, black = tokenizer, blue = natural quirk / inside the model)
if FINAL:  # four placements of one lone space token, the densest first
    SCHEMES = ("tword_af", "subjverb_af", "third_sp", "space")
    NEW = SCHEMES
    NAME = {
        "tword_af": "After \u201ct\u201d words",
        "subjverb_af": "After subject and verb",
        "third_sp": "Before the third word",
        "space": "Detached space",
    }
    COLOR = {
        "tword_af": "#56B4E9",  # sky blue
        "subjverb_af": "#E69F00",  # orange
        "third_sp": "#CC79A7",  # reddish purple
        "space": bs.MARK,  # bluish green, as before
    }
else:
    SCHEMES = ("space", "subjverb", "third", "tsplit")
    NEW = SCHEMES[1:]  # trained in E20; `space` is the watermark of E3/E19
    NAME = {
        "space": "Detached space",
        "subjverb": "Subject and verb",
        "third": "Third word",
        "tsplit": "Every \u201ct\u201d",
    }
    COLOR = {
        "space": bs.MARK,
        "subjverb": "#E69F00",
        "third": "#CC79A7",
        "tsplit": "#56B4E9",
    }
# the earlier word-breaking rules, shown only as "not used" in figG
OLD_NAME = {
    "subjverb": "Subject and verb split",
    "third": "Third word split",
    "tsplit": "Every \u201ct\u201d alone",
}
NEUTRAL = "#333333"  # a series that is not a watermark (fig14: prose / code)
SIZES = (10, 30, 100, 300, 1000, 3000)
KS = (3, 6, 12, 24, 48)


def e20(part: str, name: str = "stats.json"):
    """<results of this generation>/<part>/<name> as a dict, or None while it does not exist (or
    is being rewritten by the run that produces it)."""
    path = E20 / part / name
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except json.JSONDecodeError:
        return None


def scaling(scheme: str):
    """A scheme's block of scaling/stats.json (the structure of results/e19_scaling/stats.json,
    plus the wm_* write-side entries), or None while it is not there. For the earlier models
    only: until E20's file has the detached space, E19's own file stands in for it."""
    S = e20("scaling") or {}
    if S.get(scheme, {}).get("cells"):
        return S[scheme]
    if scheme == "space" and not FINAL:
        return json.loads((RES / "e19_scaling" / "stats.json").read_text())
    return None


def wstat(d: dict) -> dict:
    """The "reply carries the watermark" entry of a write-side dict: wm_any, the same definition
    for all four rules (at least one site of the rule written as the rule says)."""
    return d["wm_any"] if "wm_any" in d else d["any_noncanonical"]


def limits(scheme: str):
    """A scheme's block of limits/stats.json once its run is complete, else None. A block whose
    quick tests are done while the slow re-writing forgeries still run is returned with a note
    that makes the figure a draft."""
    D = (e20("limits") or {}).get(scheme) or {}
    if D.get("complete"):
        return D
    if FINAL and "forgery" in D and "distance" in D:
        partial(
            f"{NAME[scheme]}: the limits run is not complete (re-writing forgeries still running)"
        )
        return D
    return None


def rng(scheme: str, salt: str = "") -> np.random.Generator:
    """Deterministic generator for a scheme's placeholder values."""
    return np.random.default_rng(int(hashlib.md5(f"{scheme}|{salt}".encode()).hexdigest()[:8], 16))


def gather(real: dict, placeholder) -> tuple[dict, set]:
    """{scheme: data} in SCHEMES order from `real` (schemes with data), filled with
    `placeholder(scheme)` for the others if E20_PLACEHOLDER=1. Returns it with the set of schemes
    whose values are synthetic."""
    out, fake = {}, set()
    for s in SCHEMES:
        if real.get(s) is not None:
            out[s] = real[s]
        elif PLACEHOLDER:
            out[s] = placeholder(s)
            fake.add(s)
    return out, fake


WHY: list[str] = []  # reasons this figure is a draft although every scheme is drawn


def partial(reason: str) -> None:
    """Say that something drawn is incomplete (seeds or rows still to come): the figure is a draft."""
    if reason not in WHY:
        WHY.append(reason)


def complete(data: dict, fake: set) -> bool:
    return not fake and not WHY and all(s in data for s in SCHEMES)


def _to(directory: Path, fig, name: str):
    keep, bs.OUT = bs.OUT, directory
    try:
        return bs.save(fig, name)
    finally:
        bs.OUT = keep


def save(fig, name: str, final: bool):
    """Strict save: figures/blog/<name>.* if `final`, else <DRAFT>/<name>_DRAFT.*; the earlier
    generation (WM_GEN=e20) always goes to <DRAFT>/stage1/."""
    if not FINAL:
        out = _to(DRAFT / "stage1", fig, name + ("" if final else "_DRAFT"))
        print(f"earlier models (WM_GEN=e20; figures/blog/ is not written): {out}")
    elif final:
        out = bs.save(fig, name)
        print(f"wrote {out}")
    else:
        out = _to(DRAFT, fig, name + "_DRAFT")
        print(f"DRAFT (not final: a scheme is missing, partial or synthetic) {out}")
        for w in WHY:
            print("   partial:", w)
    return out


BANNED = re.compile(
    r"\b(marks?|canary|canaries|reading|readers?|lc7|k64|stage[- ]?[12])\b", re.IGNORECASE
)


def section(stem: str, script: str, width: str, title: str, legend: str, design: list[str], caption: str, cut: str, values: str) -> str:  # fmt: skip
    """A caption-file section in the form the other sections have and the write-up builder reads."""
    return "\n\n".join(
        [
            f"`figures/blog/{stem}.png`. Width `bs.{width}`. Script: `{script}` (this section is written by it from the numbers it draws).",
            f"Title: {title}",
            f"Legend: {legend}",
            "Design answers:\n" + "\n".join(f"{i}. {d}" for i, d in enumerate(design, 1)),
            f"**Caption.** {caption}",
            f"Cut from the old figure: {cut}",
            f"Values: {values}",
        ]
    )


def span(values, d: int = 1, unit: str = "") -> str:
    """'99.5 to 100.0' (or one number when they agree at the printed precision)."""
    lo, hi = f"{min(values):,.{d}f}", f"{max(values):,.{d}f}"
    return f"{lo}{unit}" if lo == hi else f"{lo} to {hi}{unit}"


def names(schemes=None, lower: bool = True) -> str:
    """The watermark names in a sentence: 'after “t” words, after subject and verb, ...'."""
    ns = [NAME[s] for s in (schemes or SCHEMES)]
    return ", ".join(n[0].lower() + n[1:] if lower else n for n in ns)


def caption(file: str, stem: str, body: str, final: bool):
    """Write a figure's section of a caption file from the numbers the script drew, so that text
    and figure agree. Final: the section `## <stem>` of figures/blog/<file> is replaced (up to the
    next `---` line or heading), or added at the end; draft: <DRAFT>/<stem>_caption_DRAFT.md.
    `body` is the section without its heading, with the fields the write-up builder reads; it must
    not use the retired words (guide v3, rule 13) outside code spans."""
    assert all(f in body for f in ("Title:", "**Caption.**", "Values")), "caption fields missing"
    bad = sorted({m.group(0).lower() for m in BANNED.finditer(re.sub(r"`[^`]*`", "", body))})
    assert not bad, f"{stem}: retired words in the caption: {bad}"
    section = f"## {stem}\n\n{body.strip()}\n\n"
    if not (final and FINAL):
        out = (DRAFT if FINAL else DRAFT / "stage1") / f"{stem}_caption_DRAFT.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(section)
        print("caption draft:", out)
        return out
    path = bs.OUT / file
    text = (
        path.read_text()
        if path.exists()
        else f"# Blog figures: {stem}\n\nWritten by the figure's script (see the section).\n"
    )
    pat = re.compile(
        rf"^## {re.escape(stem)}[ \t]*\n.*?(?=^---[ \t]*$|^## |\Z)", re.DOTALL | re.MULTILINE
    )
    if pat.search(text):
        text = pat.sub(lambda _: section, text, count=1)
    else:
        text = text.rstrip("\n") + "\n\n---\n\n" + section
    path.write_text(text.rstrip("\n") + "\n")
    print("caption:", path, f"(## {stem})")
    return path


def handles(schemes=SCHEMES, line: bool = True, ms=None, lw=None):
    """One legend handle per watermark: its colour, a circle, its reader-facing name."""
    return [
        bs.handle(COLOR[s], "o", NAME[s], ls="-" if line else "none", ms=ms, lw=lw) for s in schemes
    ]


def legend(fig, schemes=SCHEMES, line: bool = True, extra=(), **kw):
    """The figure-level legend of the four watermarks, below the panels: one row if it fits the
    figure's width, else two."""
    hs = [*handles(schemes, line, kw.pop("ms", None), kw.pop("lw", None)), *extra]
    kw = {"loc": "outside lower center", "ncol": len(hs)} | kw
    leg = bs.legend(fig, hs, **kw)
    fig.canvas.draw()
    if leg is not None and leg.get_window_extent().width > fig.bbox.width - 4 and kw["ncol"] > 2:
        leg.remove()
        leg = bs.legend(fig, hs, **(kw | {"ncol": (len(hs) + 1) // 2}))
    return leg


FLOOR = 70  # the two percentage panels start here when every plotted value lies above it


def pct_axis(ax, lowest: float, chance: float | None = None) -> None:
    """Percent axis of "Watermark written" and "Replay detection". If every plotted value
    (interval ends included) is at least FLOOR, the axis shows FLOOR..100 above a break; the tick
    under the break is 0, or the chance level with its dashed line when `chance` is given.
    Otherwise as before: chance..100 above a break if nothing is below chance, else 0..100."""
    if lowest >= FLOOR:
        label = "0" if chance is None else f"{chance:g} (chance)"
        zero = bs.break_axis(ax, "y", start=FLOOR, stop=100, step=10, zero_label=label)
        if chance is not None:
            bs.hline(ax, zero, color="#4d4d4d", ls=(0, (4, 2.5)), lw=1.1, label="_nolegend_")
        return
    if chance is not None:
        bs.chance(ax, chance)
        if lowest >= chance - 2:
            bs.break_axis(ax, "y", start=chance, stop=100, step=10)
            return
    ax.set_ylim(-4, 104)
    ax.set_yticks(range(0, 101, 20))


def dodge(n: int, width: float = 0.5) -> list[float]:
    """Offsets of n markers that share a category row, first on top (rows read downwards)."""
    return [0.0] if n == 1 else list(np.linspace(-width / 2, width / 2, n))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson interval of k successes in n trials, in percent."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return 100 * max(c - h, 0.0), 100 * min(c + h, 1.0)


def table(head, rows) -> str:
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
            *["| " + " | ".join(str(x) for x in r) + " |" for r in rows],
        ]
    )
