"""Shared helpers for the Q5-Q8 write-up figures (w_q5.py ... w_q8.py).

Loading and checking of committed result files, the bootstrap used by the E6 tables, a few
drawing helpers on top of splittok.figstyle, and the writer of figures/w_q5-8_sources.md (each
script rewrites its own section). No inference, no API calls.
"""

import gzip
import json
import re
import sys
import textwrap
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.text as mtext
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from splittok import figstyle as fs

RES = ROOT / "results"
SOURCES = fs.FIG / "w_q5-8_sources.md"
Q36, Q38 = "Qwen3.6-35B-A3B", "Qwen3.8-27B"
SHORT = {Q36: "q36", Q38: "q38"}


# ---- reading result files ----------------------------------------------------------------------
@cache
def read_json(rel: str):
    return json.loads((RES / rel).read_text())


@cache
def read_text(rel: str) -> str:
    return (RES / rel).read_text()


@cache
def read_jsonl(rel: str) -> tuple[dict, ...]:
    p = RES / rel
    with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as f:
        return tuple(json.loads(line) for line in f if line.strip())


def printed(rel: str, text: str) -> str:
    """Assert that `text` appears verbatim in a committed markdown table; returns the file name."""
    assert text in read_text(rel), f"{text!r} not found in results/{rel}"
    return rel


def table_row(rel: str, key: str, after: str = "") -> list[str]:
    """Cells of the first markdown table row containing `key`, searched after heading `after`."""
    text = read_text(rel)
    if after:
        assert after in text, f"heading {after!r} not in results/{rel}"
        text = text[text.index(after) :]
    for line in text.splitlines():
        if line.startswith("|") and key in line:
            return [c.strip() for c in line.strip().strip("|").split("|")]
    raise AssertionError(f"no table row with {key!r} in results/{rel}")


def pct_ci(cell: str) -> tuple[float, float, float]:
    """'71.5 [70.0, 73.0] (n=1198)' -> (71.5, 70.0, 73.0)."""
    m = re.match(r"\s*(-?[\d.]+)\s*\[(-?[\d.]+),\s*(-?[\d.]+)\]", cell)
    assert m, cell
    return tuple(float(x) for x in m.groups())


# ---- statistics (same definitions as the experiments' own report scripts) -------------------------
def half(x) -> np.ndarray:
    """1 if x > 0, 0.5 on an exact tie, else 0."""
    x = np.asarray(x, float)
    return (x > 0) + 0.5 * (x == 0)


def boot_ci(values, groups, n: int = 500, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap interval, resampling groups (strings or conversations).
    Copy of experiments/e6_common.boot_ci with the settings e6_report.py uses (n=500, seed 0),
    so recomputed values reproduce results/e6_canonicality/SUMMARY.md to the printed digit."""
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    k = inv.max() + 1
    sums, cnts = np.bincount(inv, x, k), np.bincount(inv, minlength=k)
    idx = rng.integers(0, k, (n, k))
    bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


@dataclass
class Est:
    """A plotted estimate in display units (percent unless stated), with its provenance."""

    v: float
    lo: float | None = None
    hi: float | None = None
    n: int | None = None
    src: str = ""
    note: str = ""

    def txt(self, digits: int = 1) -> str:
        return f"{self.v:.{digits}f}"

    def ci(self, digits: int = 1) -> str:
        if self.lo is None:
            return "-"
        return f"[{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def est100(triple, n=None, src="", note="") -> Est:
    v, lo, hi = (100 * float(x) for x in triple)
    return Est(v, lo, hi, n, src, note)


# ---- E2 detectors: results/e2_detector/metrics.json, checked against tables.md and eval_packed ----
E2_FILE = {  # overview column -> per-example file name inside eval_packed/<ckpt>.jsonl.gz
    "natural divergent, full conversation": "nat_div",
    "synthetic: 1 split": "syn_split_n1",
    "placebo: 2 splits in USER turns": "placebo_split_n2",
}


def _e2_point(ckpt: str, name: str, keep=None) -> tuple[float, float, int]:
    """Single-context accuracy and within-pair accuracy recomputed from the per-example records
    (same definition as experiments/e2_report.metrics; point estimates only)."""
    recs = [r for r in read_jsonl(f"e2_detector/eval_packed/{ckpt}.jsonl.gz") if r["file"] == name]
    if keep:
        recs = [r for r in recs if keep(r)]
    a, b = np.array([r["s_pos"] for r in recs]), np.array([r["s_neg"] for r in recs])
    acc = (half(a).mean() + half(-b).mean()) / 2
    return float(acc), float(half(a - b).mean()), len({r["id"] for r in recs})


def e2_metric(m: dict, where: str, ckpt: str, name: str | None, keep=None) -> dict[str, Est]:
    """{'acc': Est, 'paired': Est} from one metrics.json record `m` (json path `where`).
    Each value must be printed in tables.md, and, when the per-example file is in git, equal the
    value recomputed from it."""
    out = {}
    for key in ("acc", "paired"):
        s = "{:.1f} [{:.1f}, {:.1f}]".format(*(100 * x for x in m[key]))
        printed("e2_detector/tables.md", s)
        src = f"e2_detector/metrics.json: {where}.{key}; printed as `{s}` in e2_detector/tables.md"
        out[key] = est100(m[key], m.get("n_convs", m.get("n")), src)
    if name:
        acc, paired, n = _e2_point(ckpt, name, keep)
        assert abs(acc - m["acc"][0]) < 1e-9 and abs(paired - m["paired"][0]) < 1e-9, (ckpt, name)
        assert n == out["acc"].n, (ckpt, name, n)
        for e in out.values():
            e.src += f"; point estimate recomputed from e2_detector/eval_packed/{ckpt}.jsonl.gz"
    return out


def e2_overview(model: str, ckpt: str, col: str = "natural divergent, full conversation") -> dict:
    q = SHORT[model]
    m = read_json("e2_detector/metrics.json")[q]["overview"][ckpt][col]
    name = E2_FILE.get(col)
    if ckpt.endswith("+aux"):
        ckpt, name = ckpt[:-4], f"aux_{name}"
    return e2_metric(m, f'{q}.overview.{ckpt}["{col}"]', ckpt, name)


# ---- E6: per-example records under results/e6_canonicality/eval/<ckpt>/ ---------------------------
def e6_span(ckpt: str, kind: str, metric: str = "acc") -> Est:
    """Canonicality question on isolated strings. kind: random / shift / likely (rule-made
    plausible cut) / mlikely / natural / naturalx. metric: 'acc' (single sequences, both sides) or
    'paired' (canonical side scored higher). Recomputed from the records, asserted against the
    printed table."""
    f = {"mlikely": "mlikely", "natural": "nat", "naturalx": "natx"}.get(kind, "syn")
    rel = f"e6_canonicality/eval/{ckpt}/{f}.jsonl.gz"
    recs = [r for r in read_jsonl(rel) if f != "syn" or r["neg"] == kind]
    mc, ma = np.array([r["m_canon"] for r in recs]), np.array([r["m_alt"] for r in recs])
    v = (half(mc) + half(-ma)) / 2 if metric == "acc" else half(mc - ma)
    ids = [r["id"] for r in recs]
    e = est100(boot_ci(v, ids), len(set(ids)))
    s = f"{e.v:.1f} [{e.lo:.1f}, {e.hi:.1f}] (n={e.n})"
    title = "accuracy on single sequences" if metric == "acc" else "within-pair accuracy"
    row = table_row("e6_canonicality/SUMMARY.md", f"`{ckpt}`", f"### Canonicality: {title}")
    assert s in row, (ckpt, kind, metric, s, row)
    e.src = (
        f"recomputed from {rel} (bootstrap over strings, 500 resamples); printed as `{s}` in "
        f"e6_canonicality/SUMMARY.md, table 'Canonicality: {title}'"
    )
    return e


def e6_conv(ckpt: str, stem: str = "e2c_nat_div", keep=None, check: str = "arm2") -> dict[str, Est]:
    """Whole test conversations scored by an E6 adapter: single-context and within-pair accuracy,
    recomputed from results/e6_canonicality/eval/<ckpt>/<stem>.jsonl.gz. Stems starting with
    'e2c' use the canonicality question about every reply (the native side should be called
    non-canonical), 'e2_' E2's live/replay questions. check: 'arm2' / 'other' = the SUMMARY.md
    table the values must be printed in; '' = a subset that no table prints."""
    rel = f"e6_canonicality/eval/{ckpt}/{stem}.jsonl.gz"
    recs = [r for r in read_jsonl(rel) if keep is None or keep(r)]
    sp, sn = np.array([r["s_pos"] for r in recs]), np.array([r["s_neg"] for r in recs])
    ids = [r["id"] for r in recs]
    acc = est100(boot_ci((half(sp) + half(-sn)) / 2, ids), len(set(ids)))
    paired = est100(boot_ci(half(sp - sn), ids), len(set(ids)))
    sa, sp_ = (f"{e.v:.1f} [{e.lo:.1f}, {e.hi:.1f}]" for e in (acc, paired))
    where = ""
    if check == "arm2":
        label = "canonicality wording" if stem.startswith("e2c") else "E2 wording"
        row = table_row("e6_canonicality/SUMMARY.md", f"| `{ckpt}` | {label} |", "### Arm 2:")
        cells = [c for c in row if c.startswith(sa) or c == sp_]
        assert len(cells) >= 2 or keep is not None, (ckpt, stem, sa, sp_, row)
        assert any(c.startswith(sa) for c in row), (ckpt, stem, sa, row)
        where = ", printed in e6_canonicality/SUMMARY.md, table 'Arm 2'"
    elif check == "other":
        printed("e6_canonicality/SUMMARY.md", f"{sa} (n={acc.n}) / {sp_}")
        where = (
            ", printed in e6_canonicality/SUMMARY.md, table 'Whole-conversation canonicality "
            "question on other conversation sets'"
        )
    for e, kind, s in ((acc, "single-context accuracy", sa), (paired, "within-pair accuracy", sp_)):
        e.src = (
            f"recomputed from {rel} (bootstrap over conversations, 500 resamples): {kind} "
            f"`{s}`{where}"
        )
    return {"acc": acc, "paired": paired}


# ---- E3 marks and hidden bits (Tinker) and the E8 self-hosted replication ------------------------
def _ok(rel: str) -> list[dict]:
    return [r for r in read_jsonl(rel) if r.get("ok")]


def mark_bal(exp: str, label: str) -> Est:
    """Live-vs-replay balanced accuracy (threshold 0) of one run, as a proportion. exp 'e3':
    results/e3_canary/<label>_summary.json (Tinker); 'e8': results/e8_replicate/rep_<label>
    _summary.json (self-hosted). The value must be printed in the experiment's tables.md and
    equal the point estimate recomputed from the per-conversation records."""
    stem, key = (f"e3_canary/{label}", "e2e_detect") if exp == "e3" else (f"e8_replicate/rep_{label}", "detect")  # fmt: skip
    recs = f"{stem}_e2e.jsonl.gz" if exp == "e3" else f"{stem}.jsonl.gz"
    d = read_json(f"{stem}_summary.json")[key]
    s = "{:.3f} ({:.3f}-{:.3f})".format(d["bal_acc"], *d["bal_acc_ci"])
    tab = printed(f"{stem.split('/')[0]}/tables.md", s)
    a = np.array([r["s_native"] for r in _ok(recs)])
    b = np.array([r["s_replay"] for r in _ok(recs)])
    assert len(a) == d["n"] and abs(((a > 0).mean() + (b <= 0).mean()) / 2 - d["bal_acc"]) < 1e-12
    src = (
        f"{stem}_summary.json: {key}.bal_acc; printed as `{s}` in {tab}; point estimate "
        f"recomputed from {recs}"
    )
    return Est(d["bal_acc"], *d["bal_acc_ci"], d["n"], src, "bootstrap over conversations")


def mark_rate(label: str, key: str) -> Est:
    """A write-side rate of an E3 run, in percent: write_rate_turns (mark exactly at the trained
    site), turns_any_noncanonical, convs_divergent (native ids differ from the replay)."""
    rel = f"e3_canary/{label}_summary.json"
    d = read_json(rel)[key]
    k, n, (lo, hi) = d["k"], d["n"], d["ci"]
    s = f"{100 * d['rate']:.1f}% ({k}/{n}"
    s += f"; {100 * lo:.0f}-{100 * hi:.0f})" if key == "write_rate_turns" else ")"
    tab = printed("e3_canary/tables.md", s)
    ok = _ok(f"e3_canary/{label}_e2e.jsonl.gz")
    states = [st for r in ok for st in r["site_state"]]
    spans = [c for r in ok for c in r["n_noncanonical_spans"]]
    redo = {
        "write_rate_turns": (sum(1 for st in states if st and st[0] == 1), sum(map(bool, states))),
        "turns_any_noncanonical": (sum(c > 0 for c in spans), len(spans)),
        "convs_divergent": (sum(r["divergent"] for r in ok), len(ok)),
    }[key]
    assert redo == (k, n), (label, key, redo, k, n)
    kind = d.get("ci_kind", "Wilson interval")
    src = f"{rel}: {key}; printed as `{s}` in {tab}; counts recomputed from e3_canary/{label}_e2e.jsonl.gz"
    return Est(100 * d["rate"], 100 * lo, 100 * hi, n, src, f"{k}/{n}; {kind}")


BIT_FIELD = {"e2e_read_native": "read_native", "e2e_read_replay": "read_replay", "e2e_read_base_model": "read_base"}  # fmt: skip


def hidden_bits(label: str, key: str, what: str = "bit_acc") -> Est:
    """Hidden-bit channel of an E3 arm-2 run. what 'bit_acc': share of secret bits read back
    correctly, percent (recomputed from the records); 'mi': lower-bound mutual information in
    bits per message (read from the summary json; not recomputed here)."""
    rel = f"e3_canary/{label}_summary.json"
    d = read_json(rel)[key]
    if what == "mi":
        s = "{:.2f} ({:.2f}-{:.2f}; null<".format(d["mi_bits"], *d["mi_ci"])
        tab = printed("e3_canary/tables.md", s)
        src = f"{rel}: {key}.mi_bits; printed as `{s}...)` in {tab}"
        note = f"plug-in estimate; label-shuffle null 95th pct {d['mi_shuffle_null_95pct']:.3f}"
        return Est(d["mi_bits"], *d["mi_ci"], d["n"], src, note)
    s = "{:.1f}% ({:.1f}-{:.1f})".format(*(100 * x for x in (d["bit_acc"], *d["bit_acc_ci"])))
    tab = printed("e3_canary/tables.md", s)
    ok = _ok(f"e3_canary/{label}_e2e.jsonl.gz")
    f = BIT_FIELD[key]
    acc = np.mean([np.mean([p == q for p, q in zip(r[f], r["bits"], strict=True)]) for r in ok])
    assert len(ok) == d["n"] and abs(acc - d["bit_acc"]) < 1e-12, (label, key)
    src = f"{rel}: {key}.bit_acc; printed as `{s}` in {tab}; point estimate recomputed from e3_canary/{label}_e2e.jsonl.gz"
    return est100((d["bit_acc"], *d["bit_acc_ci"]), d["n"], src, "bootstrap over messages")


# ---- drawing ------------------------------------------------------------------------------------
def tint(color: str, f: float = 0.55) -> str:
    """Colour mixed towards the surface (for the second model)."""
    c, s = np.array(mcolors.to_rgb(color)), np.array(mcolors.to_rgb(fs.SURFACE))
    return mcolors.to_hex(c + (s - c) * f)


def point(ax, pos, e: Est, color, horizontal=True, hollow=False, **kw):
    """Marker with its 95% interval (if the source has one). hollow = secondary metric."""
    kw = {"markersize": 5, "zorder": 4 if not hollow else 3} | kw
    kw["fmt"] = kw.pop("marker", "o")
    if hollow:
        kw |= {"markerfacecolor": fs.SURFACE, "markeredgecolor": color, "markeredgewidth": 1.1}
    lo, hi = (e.v, e.v) if e.lo is None else (e.lo, e.hi)
    return fs.err(ax, pos, e.v, lo, hi, color, horizontal=horizontal, **kw)


def fig_title(fig, text: str, x: float = 0.012, y: float = 0.985):
    """Figure-level finding, bold, top left."""
    kw = {"fontsize": 10, "fontweight": "bold", "color": fs.INK, "va": "top", "ha": "left"}
    return fig.text(x, y, text, linespacing=1.2, **kw)


def fig_sub(fig, text: str, y: float, x: float = 0.012, size: float = 7.6):
    """Muted figure-level subtitle (model, n, metric)."""
    return fig.text(x, y, text, fontsize=size, color=fs.MUTED, va="top", linespacing=1.25)


def panel_title(ax, text: str, x: float = 0.0, y: float = 1.0, dy: float = 0.0):
    """Like figstyle.title, but anchored at an axes-fraction x (row plots start left of the
    axis) and `dy` inches above axes-fraction y."""
    h = ax.get_position().height * ax.figure.get_figheight()
    kw = {"fontsize": 9, "fontweight": "bold", "color": fs.INK, "va": "bottom", "ha": "left"}
    return ax.text(x, y + dy / h, text, transform=ax.transAxes, **kw)


def key(fig, x, y, items, dx=0.012, fontsize=7.2):
    """A one-line key of (marker kwargs | None, text) pairs in figure coordinates, placed outside
    the data area. Returns the x where the next item would start."""
    ax, r = fig.axes[0], fig.canvas.get_renderer()
    for mk, text in items:
        if mk is not None:
            mk = {"markersize": 5, "markeredgecolor": fs.SURFACE, "markeredgewidth": 0.8} | mk
            ax.plot([x + 0.006], [y], transform=fig.transFigure, clip_on=False, ls="none", **mk)
            x += 0.006 + dx
        kw = {"fontsize": fontsize, "color": fs.MUTED, "va": "center"}
        t = ax.text(x, y, text, transform=fig.transFigure, **kw)
        x = t.get_window_extent(r).transformed(fig.transFigure.inverted()).x1 + 1.6 * dx
    return x


HOLLOW = {"markerfacecolor": fs.SURFACE, "markeredgewidth": 1.1, "markersize": 4.6}


def layout(rows, row_h=0.3, head_h=0.215) -> tuple[list[float], float]:
    """Centre (inches below the top of the axes) of each row / group header, and total height."""
    y, out = 0.0, []
    for r in rows:
        h = head_h if "head" in r else r.get("h", row_h)
        out.append(y + h / 2)
        y += h
    return out, y


def dot_rows(ax, rows, ys, height, xlim, xticks, label_x, num_x, heads=(), chance=50, ceiling=None):
    """Horizontal dot plot, one reader or test set per row, with a label column on the left and
    numeric columns on the right (axes-fraction x positions `label_x`, `num_x`).
    rows: {"head": text, "swatch": (marker, color)} is a group header; otherwise
    {"label", "sub", "marks": [{"e": Est, "color", "marker", "hollow", "dy" (inches), "col"
    (numeric column or None), "light" (second model), "digits"}], "cells": [(col, dy, text)]}."""
    ax.set_ylim(height, 0)
    ax.set_xlim(*xlim)
    ax.set_yticks([])
    ax.set_xticks(xticks)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    fs.chance_line(ax, chance, label=None, axis="x")
    if ceiling is not None:
        fs.ceiling_line(ax, ceiling[0], label=None, axis="x")
        ax.text(ceiling[0], -0.03, ceiling[1], fontsize=7, color=fs.INK, ha="right", va="bottom")
    ax.text(chance, -0.03, "chance", fontsize=7, color=fs.MUTED, ha="center", va="bottom")
    tr = ax.get_yaxis_transform()

    def text(x, y, s, size=8.0, color=fs.INK, **kw):
        ax.text(x, y, s, transform=tr, fontsize=size, color=color, va="center", **kw)

    for r, y in zip(rows, ys):
        if "head" in r:
            x0 = label_x
            if "swatch" in r:
                mk = {"marker": r["swatch"][0], "color": r["swatch"][1], "markersize": 5}
                mk |= {"markeredgecolor": fs.SURFACE, "markeredgewidth": 0.6, "ls": "none"}
                ax.plot([x0 + 0.012], [y], transform=tr, clip_on=False, **mk)
                x0 += 0.045
            text(x0, y, r["head"], 7.8, fontweight="bold")
            continue
        ax.axhline(y, color=fs.GRID, lw=0.5, zorder=0)
        ind = label_x + r.get("indent", 0.045)
        if r.get("sub"):
            text(ind, y - 0.062, r["label"])
            text(ind, y + 0.072, r["sub"], 6.6, fs.MUTED)
        else:
            text(ind, y, r["label"])
        for m in r.get("marks", []):
            light, e = m.get("light", False), m["e"]
            if m.get("draw", True):
                kw = {"marker": m.get("marker", "o"), "hollow": m.get("hollow", False)}
                kw |= {"markersize": 4.6} if kw["hollow"] else {}
                point(ax, y + m.get("dy", 0), e, m["color"], **(kw | m.get("kw", {})))
            if m.get("col") is not None:
                size, color = (7.0, fs.MUTED) if light else (7.8, fs.INK)
                s = m.get("text", e.txt(m.get("digits", 1)))
                text(num_x[m["col"]], y + m.get("dy", 0), s, size, color, ha="right")
        for col, dy, s in r.get("cells", []):
            text(num_x[col], y + dy, s, 7.0, fs.MUTED, ha="right")
    for x, t in zip(num_x, heads):
        kw = {"fontsize": 7, "color": fs.MUTED, "ha": "right", "va": "bottom", "linespacing": 1.0}
        ax.text(x, -0.03, t, transform=tr, **kw)


def wrap(text: str, width: int = 150) -> str:
    """Wrap a caption without breaking hyphenated words."""
    return textwrap.fill(text, width, break_on_hyphens=False, break_long_words=False)


def save(fig, name: str):
    """figstyle.save, after checking the layout: no text may run outside the canvas (the saved
    figure would grow beyond the intended width) and no two texts may overlap."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w, h = fig.get_size_inches() * fig.dpi
    boxes = []
    for t in fig.findobj(mtext.Text):
        if t.get_text().strip() and t.get_visible():
            bb = t.get_window_extent(r)
            if bb.width > 0 and bb.height > 0:
                boxes.append((t.get_text().replace("\n", " / ")[:40], bb))
    outside = [s for s, bb in boxes if bb.x0 < 0 or bb.x1 > w or bb.y0 < 0 or bb.y1 > h]
    assert not outside, f"{name}: text outside the canvas: {outside}"
    for i, (s1, b1) in enumerate(boxes):
        for s2, b2 in boxes[i + 1 :]:
            if b1.shrunk(0.96, 0.7).overlaps(b2.shrunk(0.96, 0.7)):
                print(f"  layout warning ({name}): {s1!r} overlaps {s2!r}")
    return fs.save(fig, name)


# ---- figures/w_q5-8_sources.md ---------------------------------------------------------------------
HEAD = (
    "# Sources of every plotted value in the Q5-Q8 write-up figures\n\n"
    "Written by `experiments/figs/w_q5.py` ... `w_q8.py` (each script rewrites its own section); "
    "do not edit by hand. Paths are relative to `results/`. Intervals are 95%: bootstrap over "
    "conversations or strings unless a row says Wilson. `single-context accuracy` = share of "
    "single contexts (or single sequences) called correctly, both sides counted equally; "
    "`within-pair accuracy` = share of pairs (same text, two tokenizations) in which the right "
    "side gets the higher score. They are different metrics and are never drawn with the same "
    "marker. Chance is 50 for both.\n"
)
COLS = ["panel", "row / point", "reader", "model", "metric", "value", "95% CI", "n", "source", "note"]  # fmt: skip


@dataclass
class Sources:
    key: str  # "q5" ... "q8"
    title: str
    rows: list[list[str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add(self, panel, row, reader, model, metric, e: Est, digits=1, note=""):
        n = "" if e.n is None else f"{e.n:,}"
        note = "; ".join(x for x in (e.note, note) if x)
        cells = [panel, row, reader, model, metric, e.txt(digits), e.ci(digits), n, e.src, note]
        self.rows.append([str(c).replace("|", "\\|").replace("\n", " ") for c in cells])
        return e

    def write(self):
        self.rows.sort(key=lambda r: (r[0] == "footnote", r[0]))  # stable: panels a, b, c, text
        body = [f"## {self.title}", ""] + [f"{n}\n" for n in self.notes]
        body += ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
        body += ["| " + " | ".join(r) + " |" for r in self.rows]
        block = f"<!-- {self.key}:start -->\n" + "\n".join(body) + f"\n<!-- {self.key}:end -->"
        text = SOURCES.read_text() if SOURCES.exists() else ""
        if not text.startswith(HEAD):
            blocks = dict(
                re.findall(r"<!-- (q\d):start -->\n(.*?)\n<!-- q\d:end -->", text, re.DOTALL)
            )
            text = HEAD + "".join(
                f"\n<!-- {k}:start -->\n{blocks.get(k, f'## {k.upper()}: not generated yet')}\n"
                f"<!-- {k}:end -->\n"
                for k in ("q5", "q6", "q7", "q8")
            )
        pat = re.compile(rf"<!-- {self.key}:start -->.*?<!-- {self.key}:end -->", re.DOTALL)
        SOURCES.write_text(pat.sub(lambda _: block, text))
