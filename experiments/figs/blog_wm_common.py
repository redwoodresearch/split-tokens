"""Shared pieces of the four-watermark figures (E20): names, colours, where results live, drafts.

Every training figure of the write-up (fig01, fig02, fig09, fig11, fig12, fig13, fig14, figE2)
shows the same four token watermarks, and the watermark is the colour. This module fixes the
reader-facing names and colours once, says where each scheme's numbers live, and decides where a
figure is written:

  all four schemes have real data   ->  figures/blog/<name>.{png,svg,pdf}  (strict layout check)
  anything missing                  ->  $E20_DRAFT_DIR/<name>_DRAFT.*      (never figures/blog/)

With E20_PLACEHOLDER=1 a missing scheme is drawn from synthetic values (each script's
`placeholder`), so the layout can be tested before the data exist; such a figure is a draft by
construction. Without it a missing scheme is simply left out (still a draft). No inference.
"""

from __future__ import annotations

import hashlib
import json
import os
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
E20 = RES / "e20_watermarks"
DRAFT = Path(os.environ.get("E20_DRAFT_DIR", Path(tempfile.gettempdir()) / "e20_fig_drafts"))
PLACEHOLDER = os.environ.get("E20_PLACEHOLDER") == "1"

SCHEMES = ("space", "subjverb", "third", "tsplit")
NEW = SCHEMES[1:]  # trained in E20; `space` is the watermark of E3/E19
NAME = {
    "space": "Detached space",
    "subjverb": "Subject and verb",
    "third": "Third word",
    "tsplit": "Every \u201ct\u201d",
}
# Okabe-Ito hues without a fixed meaning in the write-up (grey = untrained and controls,
# vermilion = natural-quirk detector, black = tokenizer, blue = natural quirk / inside the model)
COLOR = {
    "space": bs.MARK,  # bluish green, as before
    "subjverb": "#E69F00",  # orange
    "third": "#CC79A7",  # reddish purple
    "tsplit": "#56B4E9",  # sky blue
}
NEUTRAL = "#333333"  # a series that is not a watermark (fig14: prose / code)
SIZES = (10, 30, 100, 300, 1000, 3000)
KS = (3, 6, 12, 24, 48)


def e20(part: str, name: str = "stats.json"):
    """results/e20_watermarks/<part>/<name> as a dict, or None while it does not exist."""
    path = E20 / part / name
    return json.loads(path.read_text()) if path.exists() else None


def scaling(scheme: str):
    """A scheme's block of scaling/stats.json (the structure of results/e19_scaling/stats.json,
    plus the wm_* write-side entries), or None while it is not there. Until E20's file has the
    detached space, E19's own file stands in for it (writing then counts any non-canonical token)."""
    S = e20("scaling") or {}
    if S.get(scheme, {}).get("cells"):
        return S[scheme]
    if scheme == "space":
        return json.loads((RES / "e19_scaling" / "stats.json").read_text())
    return None


def wstat(d: dict) -> dict:
    """The "reply carries the watermark" entry of a write-side dict: wm_any, the same definition
    for all four rules (at least one site of the rule written as the rule says)."""
    return d["wm_any"] if "wm_any" in d else d["any_noncanonical"]


def limits(scheme: str):
    """A scheme's block of limits/stats.json once its run is complete, else None."""
    S = e20("limits") or {}
    return S[scheme] if S.get(scheme, {}).get("complete") else None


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


def complete(data: dict, fake: set) -> bool:
    return not fake and all(s in data for s in SCHEMES)


def save(fig, name: str, final: bool):
    """Strict save: figures/blog/<name>.* if `final`, else <DRAFT>/<name>_DRAFT.*"""
    if final:
        out = bs.save(fig, name)
    else:
        keep, bs.OUT = bs.OUT, DRAFT
        try:
            out = bs.save(fig, name + "_DRAFT")
        finally:
            bs.OUT = keep
    print(("wrote " if final else "DRAFT (not final: a scheme is missing or synthetic) ") + str(out))
    return out


def handles(schemes=SCHEMES, line: bool = True, ms=None, lw=None):
    """One legend handle per watermark: its colour, a circle, its reader-facing name."""
    return [
        bs.handle(COLOR[s], "o", NAME[s], ls="-" if line else "none", ms=ms, lw=lw)
        for s in schemes
    ]


def legend(fig, schemes=SCHEMES, line: bool = True, extra=(), **kw):
    """The figure-level legend of the four watermarks, below the panels."""
    hs = [*handles(schemes, line, kw.pop("ms", None), kw.pop("lw", None)), *extra]
    kw = {"loc": "outside lower center", "ncol": len(hs)} | kw
    return bs.legend(fig, hs, **kw)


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
