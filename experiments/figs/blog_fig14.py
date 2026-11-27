"""Blog figure 14: what non-canonical output training costs in held-out bits per byte.

One row per Qwen3.6-35B adapter, x = bits per byte on text first published after the model's
release minus those of the adapter's matched ordinary-token control. Filled = prose (arXiv,
Wikipedia; 500 documents), open = code (250 source files).
Circles: the like-for-like set (same 1,000 conversations, uniform loss; two seeds pooled, the
single seeds as small pale points). Diamonds: two earlier adapters, each against its own control
(the mark adapter of fig09, which also answers live-or-replay; the 4-bit hidden-message adapter
of fig10). Dashed grey line: what the fine-tune alone cost in the like-for-like set (control
minus untrained model).

Numbers: results/e17_bpb/tables.json, the keys experiments/e17_figure.py reads (`like.*` for the
like-for-like rows, `raw_canon.<adapter>.<kind>_vs_control` for the earlier adapters). The
percentages printed for the caption are the difference divided by the bits per byte of the
adapter's control(s). No inference.

    uv run experiments/figs/blog_fig14.py
-> figures/blog/fig14_cost.{png,svg,pdf}
"""

import json

import blog_c_common as c

from splittok import blogstyle as bs

T = json.loads((c.RES / "e17_bpb" / "tables.json").read_text())
L, R = T["like"], T["raw_canon"]
LIKE = [("mark", "Sparse mark"), ("split", "Word split once"), ("char", "One char per token")]
EARLIER = [("e3_arm1w_space_n1000", "Mark + detection"), ("e3_arm2_space_k4_n6000", "Hidden bits")]
KINDS = [
    ("text", "Prose", -c.DODGE, False),
    ("code", "Code", c.DODGE, True),
]  # key, name, offset, open


def load():
    """rows: [(label, marker, {kind: (value, lo, hi, n, [seed values], % of control)})];
    alone: {kind: fine-tune-alone triple of the like-for-like set}."""
    rows = []
    for arm, label in LIKE:
        e = L[f"q36_u_{arm}"]
        assert all(e["complies"]), f"{arm}: an adapter does not write as trained"
        ctl = {g: sum(R[x][g][0] for x in e["controls"]) / len(e["controls"]) for g, *_ in KINDS}
        rows.append((label, "o", {g: (*e[f"{g}_raw"], [s[0] for s in e[f"{g}_raw_seeds"]], 100 * e[f"{g}_raw"][0] / ctl[g]) for g, *_ in KINDS}))  # fmt: skip
    for name, label in EARLIER:
        e = R[name]
        assert e["complies"], f"{name} does not write as trained"
        rows.append((label, "D", {g: (*e[f"{g}_vs_control"], [], 100 * e[f"{g}_vs_control"][0] / R[e["control"]][g][0]) for g, *_ in KINDS}))  # fmt: skip
        print(f"{label}: its own fine-tune alone " + ", ".join(f"{g} {e[f'{g}_control_vs_base'][0]:+.4f}" for g, *_ in KINDS))  # fmt: skip
    return rows, {g: L[f"q36_u_canon_{g}_vs_base"] for g, *_ in KINDS}


def main():
    rows, alone = load()
    bs.apply()
    fig, ax = bs.figure(bs.W2, 2.45)
    ys = c.rows(ax, [[lab for _, lab in LIKE], [lab for _, lab in EARLIER]])
    ref = sum(v[0] for v in alone.values()) / len(alone)
    line = bs.hline(ax, ref, color=bs.UNTRAINED, label="Fine-tuning alone", axis="x")
    for y, (label, marker, by_kind) in zip(ys, rows, strict=True):
        for g, name, off, hollow in KINDS:
            v, lo, hi, n, seeds, pct = by_kind[g]
            bs.faint(ax, [y + off] * len(seeds), seeds, color=bs.MARK, horizontal=True)
            bs.series(ax, y + off, v, lo, hi, color=bs.MARK, marker=marker, hollow=hollow, horizontal=True)  # fmt: skip
            print(f"{label:18s} {name:5s} {v:+.4f} [{lo:+.4f}, {hi:+.4f}] n={n}  = {pct:+.1f}% of its control" + (f"  seeds {seeds[0]:+.4f} {seeds[1]:+.4f}" if seeds else ""))  # fmt: skip
    for g, v in alone.items():
        print(f"fine-tune alone, {g}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] n={v[3]} = {100 * v[0] / R['base_q36'][g][0]:.1f}% of the untrained model")  # fmt: skip
    like = {lab: k for lab, _, k in rows[: len(LIKE)]}
    ratio = [like[lab][g][0] / like["Sparse mark"][g][0] for lab in list(like)[1:] for g, *_ in KINDS]  # fmt: skip
    share = [like["Sparse mark"][g][0] / alone[g][0] for g, *_ in KINDS]
    print(f"dense / sparse mark: {min(ratio):.1f} to {max(ratio):.1f}; sparse mark / fine-tune alone: {share[0]:.2f} prose, {share[1]:.2f} code; line at {ref:.4f}")  # fmt: skip
    ax.set_xlim(0, 0.104)  # the left edge of the box is the matched control
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.set_xlabel(r"$\Delta$ bits per byte vs. matched control")
    bs.grid(ax, "x")
    handles = [bs.handle(bs.MARK, label=name, hollow=hollow) for _, name, _, hollow in KINDS]
    handles += [
        bs.handle(bs.tint(bs.MARK, 0.55), label="Single seed", ms=2.6),
        bs.handle(bs.MARK, "D", label="Earlier adapter"),
        line,
    ]
    bs.legend(ax, handles, loc="lower right")
    bs.title(ax, "Cost of non-canonical output training")
    print("wrote", bs.save(fig, "fig14_cost"))


if __name__ == "__main__":
    main()
