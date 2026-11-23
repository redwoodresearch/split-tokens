"""Shared helpers of the write-up figure scripts w_q9.py, w_q10.py, w_headline.py and
w_app_minimal.py: reading committed result files, intervals, figure-level titles and the generated
sources tables. No inference, no API calls; everything here only reads files under results/.
"""

import gzip
import json
import re
from dataclasses import dataclass
from functools import cache

from splittok import figstyle as fs

ROOT, FIG = fs.ROOT, fs.FIG
RES = ROOT / "results"
Q36, Q38, Q35 = "Qwen3.6-35B-A3B", "Qwen3.8-27B", "Qwen3.5-397B-A17B"
SOURCES = FIG / "w_q9-10_sources.md"
SECTIONS = ("w_q9", "w_q10", "w_app_minimal")  # order of the sections in SOURCES


# ---- reading ---------------------------------------------------------------------------------
@cache
def text(rel: str) -> str:
    return (RES / rel).read_text()


@cache
def jload(rel: str):
    return json.loads(text(rel))


@cache
def jsonl(rel: str) -> list[dict]:
    path = RES / rel
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def seen(rel: str, s: str, row: str = "") -> str:
    """Assert that `s` is printed in results/<rel> (on a line containing `row`, if given)."""
    lines = [ln for ln in text(rel).splitlines() if row in ln]
    assert any(s in ln for ln in lines), f"{s!r} not found in results/{rel} (row {row!r})"
    return f"; printed as `{s}` in {rel}"


def md_table(rel: str, heading: str) -> list[dict]:
    """First markdown table after the first line starting with `heading`, as row dicts."""
    lines = text(rel).splitlines()
    i = next(i for i, ln in enumerate(lines) if ln.startswith(heading))
    i = next(j for j in range(i, len(lines)) if lines[j].startswith("|"))
    rows = []
    while i < len(lines) and lines[i].startswith("|"):
        rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1
    return [dict(zip(rows[0], r, strict=True)) for r in rows[2:]]


NUM = re.compile(r"(-?[\d.]+)%? \[(-?[\d.]+), (-?[\d.]+)\](?: \((?:n=)?(\d+)(?:/(\d+))?\))?")


def cell(s: str) -> tuple[float, float, float, int | None]:
    """'71.5 [70.0, 73.0] (n=1198)' or '19.9% [18.7, 21.1] (793/3993)' -> v, lo, hi, n."""
    m = NUM.search(s)
    assert m, f"no 'value [lo, hi]' in {s!r}"
    n = m.group(5) or m.group(4)
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), int(n) if n else None


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson interval of k successes in n trials, in percent."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return 100 * max(c - h, 0.0), 100 * min(c + h, 1.0)


# ---- one plotted value -------------------------------------------------------------------------
@dataclass
class V:
    """One plotted value, in percent (or percentage points where the metric says so)."""

    v: float
    lo: float | None
    hi: float | None
    n: object
    metric: str
    src: str
    note: str = ""
    panel: str = ""
    row: str = ""
    series: str = ""
    model: str = ""


def share(k: int, n: int, src: str, note: str = "", **kw) -> V:
    """A share k/n with its Wilson interval."""
    v = 100 * k / n
    lo, hi = wilson(k, n)
    lo, hi = min(lo, v), max(hi, v)  # guard against rounding at 0 and 100
    return V(v, lo, hi, f"{k}/{n}", "share of conversations", src, note, **kw)


def triple(t, n, metric: str, src: str, note: str = "", **kw) -> V:
    """A (value, lo, hi) triple stored as fractions in a result file."""
    v, lo, hi = (100 * x for x in t)
    return V(v, lo, hi, n, metric, src, note, **kw)


# ---- figure furniture --------------------------------------------------------------------------
def canvas(width: float, height: float):
    """A figure laid out in inches from the top-left corner: returns (fig, axes_at, text_at)."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width, height))

    def axes_at(x: float, top: float, w: float, h: float):
        return fig.add_axes([x / width, 1 - (top + h) / height, w / width, h / height])

    def text_at(x: float, top: float, s: str, **kw):
        kw = {"va": "top", "ha": "left", "fontsize": 7.5, "color": fs.MUTED} | kw
        return fig.text(x / width, 1 - top / height, s, **kw)

    return fig, axes_at, text_at


def headline(text_at, title: str, sub: str, top: float = 0.0) -> None:
    """Figure-level finding (bold, may span two lines) and a muted description under it."""
    text_at(0, top, title, fontsize=10, fontweight="bold", color=fs.INK, linespacing=1.25)
    text_at(0, top + 0.19 * (title.count("\n") + 1) + 0.07, sub, linespacing=1.35)


def tint(hex_: str, t: float = 0.55) -> str:
    """Mix a colour with the surface (t = share of surface)."""
    a = [int(hex_[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(fs.SURFACE[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b, strict=True))


# ---- sources tables ----------------------------------------------------------------------------
HEAD = [
    "| panel | row / condition | series | model | metric | value | 95% CI | n | source | note |",
    "|---|---|---|---|---|---|---|---|---|---|",
]


def rows_md(vals: list[V]) -> list[str]:
    out = list(HEAD)
    for v in vals:
        ci = "-" if v.lo is None else f"[{v.lo:.1f}, {v.hi:.1f}]"
        cells = (v.panel, v.row, v.series, v.model, v.metric, f"{v.v:.1f}", ci, str(v.n))
        tail = (v.src, v.note)
        esc = [str(x).strip().replace("|", "\\|") for x in (*cells, *tail)]
        out.append("| " + " | ".join(esc) + " |")
    return out


def write_section(key: str, title: str, intro: str, vals: list[V], extra: list[str] = ()) -> None:
    """Replace this figure's section of figures/w_q9-10_sources.md, keeping the other sections."""
    assert key in SECTIONS
    old = SOURCES.read_text() if SOURCES.exists() else ""
    parts = {}
    for k in SECTIONS:
        m = re.search(rf"<!-- BEGIN {k} -->\n(.*?)<!-- END {k} -->", old, re.DOTALL)
        parts[k] = m.group(1) if m else ""
    parts[key] = "\n".join([f"## {title}", "", intro, "", *rows_md(vals), "", *extra]) + "\n"
    head = (
        "# Sources of every value in the write-up figures for Q9, Q10 and appendix B\n\n"
        "Written by `experiments/figs/w_q9.py`, `w_q10.py` and `w_app_minimal.py` (each rewrites "
        "its own section); do not edit by hand. Values are percentages unless the metric says "
        'otherwise. Paths are relative to `results/`. "Wilson" intervals are computed here from '
        "the counts k/n; all other intervals are the source's own 95% bootstrap intervals.\n"
    )
    body = "".join(f"\n<!-- BEGIN {k} -->\n{parts[k]}<!-- END {k} -->\n" for k in SECTIONS)
    SOURCES.write_text(head + body)
