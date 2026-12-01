"""Blog figure 14: what non-canonical output training costs in held-out bits per byte.

One row per rule a Qwen3.6-35B LoRA was trained to write (same 1,000 conversations, uniform loss,
training seeds pooled): the four token watermarks, then two dense references (every word split
once; one character per token). x = bits per byte on text first published after the model's
release minus those of the matched ordinary-token control. Filled = prose (arXiv, Wikipedia; 500
documents), open = code (250 source files); one colour, one marker shape. Dashed grey line: what
the fine-tune alone cost (control minus untrained model).

Numbers: detached space and the two dense references from results/e17_bpb/tables.json (`like.*`,
as before); the E20 watermarks from results/e20_watermarks/bpb/stats.json (experiments/e20_bpb*.py).
Draws the schemes that are there; see blog_wm_common. No inference.

    uv run experiments/figs/blog_fig14.py   -> figures/blog/fig14_cost.{png,svg,pdf}
"""

import json

import blog_c_common as c
import blog_wm_common as W
from blog_wm_common import bs

NAME = "fig14_cost"
T = json.loads((c.RES / "e17_bpb" / "tables.json").read_text())
L, R = T["like"], T["raw_canon"]
DENSE = [("split", "Word split once"), ("char", "One char per token")]
KINDS = [("text", "Prose", -c.DODGE, False), ("code", "Code", c.DODGE, True)]  # key, name, offset, open


def like(arm):
    """{kind: (value, lo, hi, n, [seed values], % of the control's bits per byte)} from E17."""
    e = L[f"q36_u_{arm}"]
    assert all(e["complies"]), f"{arm}: an adapter does not write as trained"
    ctl = {g: sum(R[x][g][0] for x in e["controls"]) / len(e["controls"]) for g, *_ in KINDS}
    return {g: (*e[f"{g}_raw"], [s[0] for s in e[f"{g}_raw_seeds"]], 100 * e[f"{g}_raw"][0] / ctl[g]) for g, *_ in KINDS}  # fmt: skip


def e20(scheme):
    """One E20 watermark from bpb/stats.json in the form of `like`; None until it is there."""
    S = W.e20("bpb")
    if not S or scheme not in S.get("schemes", {}):
        return None
    D = S["schemes"][scheme]
    assert all(D["complies"]), f"{scheme}: an adapter does not write as trained"
    return {g: (*D[g]["vs_control"], D[g]["seeds"], D[g]["pct_of_control"]) for g, *_ in KINDS}


def placeholder(scheme):
    f = float(W.rng(scheme, "bpb").uniform(1.5, 12))
    return {g: (v * f, lo * f, hi * f, n, [x * f for x in seeds], pct * f) for g, (v, lo, hi, n, seeds, pct) in like("mark").items()}  # fmt: skip


def main():
    data, fake = W.gather({"space": like("mark"), **{s: e20(s) for s in W.NEW}}, placeholder)
    alone = {g: L[f"q36_u_canon_{g}_vs_base"] for g, *_ in KINDS}
    rows = [(W.NAME[s] + (" (SYNTHETIC)" if s in fake else ""), d) for s, d in data.items()]
    rows += [(label, like(arm)) for arm, label in DENSE]
    bs.apply()
    fig, ax = bs.figure(bs.W1, 2.9)
    ys = c.rows(ax, [[W.NAME[s] for s in data], [label for _, label in DENSE]], gap=0.5)
    ref = sum(v[0] for v in alone.values()) / len(alone)
    line = bs.hline(ax, ref, color=bs.UNTRAINED, label="Fine-tuning alone", axis="x")
    for y, (label, by_kind) in zip(ys, rows, strict=True):
        for g, name, off, hollow in KINDS:
            v, lo, hi, n, seeds, pct = by_kind[g]
            bs.series(ax, y + off, v, lo, hi, color=W.NEUTRAL, marker="o", hollow=hollow, horizontal=True)  # fmt: skip
            print(f"{label:30s} {name:5s} {v:+.4f} [{lo:+.4f}, {hi:+.4f}] n={n}  = {pct:+.1f}% of its control  seeds " + " ".join(f"{s:+.4f}" for s in seeds))  # fmt: skip
    for g, v in alone.items():
        print(f"fine-tune alone, {g}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] n={v[3]} = {100 * v[0] / R['base_q36'][g][0]:.1f}% of the untrained model")  # fmt: skip
    print(f"line at {ref:.4f}")
    top = max(d[g][2] for _, d in rows for g, *_ in KINDS)
    step = 0.02 if top <= 0.11 else 0.05
    n = int(top / step) + 1
    ax.set_xlim(0, step * n * 1.04)  # the left edge of the box is the matched control
    ax.set_xticks([step * i for i in range(n + 1)])
    ax.set_xlabel(r"$\Delta$ bits per byte vs. matched control")
    bs.grid(ax, "x")
    handles = [bs.handle(W.NEUTRAL, label=name, hollow=hollow) for _, name, _, hollow in KINDS]
    bs.legend(fig, [*handles, line], loc="outside lower center", ncol=3)
    bs.title(ax, "Cost of non-canonical output training")
    W.save(fig, NAME, W.complete(data, fake))


if __name__ == "__main__":
    main()
