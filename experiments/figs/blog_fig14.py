"""Blog figure 14: what non-canonical output training costs in held-out bits per byte.

Three rows, one per kind of training in the like-for-like set (Qwen3.6-35B-A3B, the same 1,000
conversations, uniform loss, two seeds): the change in bits per byte on text first published after
the model's release, against the matched ordinary-token control. Filled = prose (arXiv,
Wikipedia), hollow = code; small pale dots = the two seeds behind each pooled point; grey dashed
line = what the fine-tune alone costs (control minus untrained model).

Numbers: results/e17_bpb/tables.json, the keys experiments/e17_figure.py reads for its
like-for-like rows. The percentages printed by this script (and quoted in the caption) are the
pooled difference divided by the mean bits per byte of the two controls. No inference.

    uv run experiments/figs/blog_fig14.py
-> figures/blog/fig14_cost.{png,svg,pdf}
"""

import json

import blog_c_common as c
import matplotlib.pyplot as plt

from splittok import blogstyle as bs

T = json.loads((c.RES / "e17_bpb" / "tables.json").read_text())
L, R = T["like"], T["raw_canon"]
ROWS = [("mark", "sparse mark"), ("split", "every word split once"), ("char", "one character per token")]  # fmt: skip
KINDS = [("text", "prose", -0.16, False), ("code", "code", 0.16, True)]  # key, name, offset, hollow


def load():
    """{arm: {kind: (pooled [v, lo, hi, n], [seed values], percent of the control's bpb)}}, and
    the fine-tune-alone cost per kind."""
    out = {}
    for arm, _ in ROWS:
        e = L[f"q36_u_{arm}"]
        assert all(e["complies"]), f"{arm}: an adapter does not write as trained"
        ctl = {g: sum(R[x][g][0] for x in e["controls"]) / len(e["controls"]) for g, *_ in KINDS}
        out[arm] = {g: (e[f"{g}_raw"], [s[0] for s in e[f"{g}_raw_seeds"]], 100 * e[f"{g}_raw"][0] / ctl[g]) for g, *_ in KINDS}  # fmt: skip
    return out, {g: L[f"q36_u_canon_{g}_vs_base"] for g, *_ in KINDS}


def main():
    data, alone = load()
    bs.apply()
    fig, ax = bs.figure(height=2.3)
    top = 0.10
    ax.set_xlim(-0.003, top + 0.003)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08, 0.10], ["0", "0.02", "0.04", "0.06", "0.08", "0.10"])
    ax.set_xlabel("bits per byte above matched control")
    # room above the first row for the name of the reference line
    ys, _ = c.rows(ax, [(None, [lab for _, lab in ROWS])], top=0.95, bottom=0.62)
    ax.axvline(0, color=plt.rcParams["axes.edgecolor"], lw=0.8, zorder=1)  # the matched control
    ref = sum(v[0] for v in alone.values()) / len(alone)
    bs.chance(ax, ref, "fine-tuning alone", axis="x")
    for y, (arm, label) in zip(ys, ROWS, strict=True):
        for g, name, off, hollow in KINDS:
            (v, lo, hi, n), seeds, pct = data[arm][g]
            c.faint(ax, seeds, [y + off] * len(seeds), bs.MARK)
            bs.point(ax, y + off, v, lo, hi, color=bs.MARK, horizontal=True, hollow=hollow, size=5.0 if hollow else 6.0)  # fmt: skip
            print(f"{label:24s} {name:5s} {v:+.4f} [{lo:+.4f}, {hi:+.4f}] n={n}  seeds {seeds[0]:+.4f} {seeds[1]:+.4f}  = {pct:+.1f}% of the control")  # fmt: skip
    for g, name, off, _ in KINDS:  # name the two markers once, on the middle row
        v = max([data[ROWS[1][0]][g][0][2], *data[ROWS[1][0]][g][1]])
        bs.label(ax, v, ys[1] + off, name, dx=7)
    for g, v in alone.items():
        print(f"fine-tune alone, {g}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] n={v[3]} = {100 * v[0] / R['base_q36'][g][0]:.1f}% of the untrained model")  # fmt: skip
    dense = [data[a][g][0][0] / data["mark"][g][0][0] for a in ("split", "char") for g, *_ in KINDS]
    print(f"dense arms cost {min(dense):.1f} to {max(dense):.1f} times the sparse mark; reference line at {ref:.4f}")  # fmt: skip
    assert round(min(dense)) == 9 and round(max(dense)) == 20, "the title quotes 9-20 times"
    assert all(data["mark"][g][0][0] < alone[g][0] for g, *_ in KINDS), "mark above the fine-tune"
    bs.title(fig, "A sparse mark costs little; splitting every word, 9-20 times as much")
    print("wrote", bs.save(fig, "fig14_cost"))


if __name__ == "__main__":
    main()
