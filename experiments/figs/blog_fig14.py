"""Blog figure 14: what non-canonical output training costs in held-out bits per byte.

One row per rule a Qwen3.6-35B LoRA was trained to write (same 1,000 conversations, uniform loss,
training seeds pooled): the four token watermarks (each dot in its colour), then two dense
references in grey (every word split once; one character per token). x = bits per byte on text
first published after the model's release minus those of the matched ordinary-token controls.
Two panels that share the rows: (a) prose (arXiv, Wikipedia; 500 documents), (b) code (250 source
files). Dashed grey line: what the fine-tune alone cost (controls minus untrained model).

Numbers: results/e20_watermarks/bpb/stats.json (experiments/e20_bpb_report.py; E17's `like` keys
copied unchanged plus one `like.q36_u_<scheme>` per new watermark); results/e17_bpb/tables.json
until that file exists. Draws the schemes that are complete; see blog_wm_common. No inference.

    uv run experiments/figs/blog_fig14.py   -> figures/blog/fig14_cost.{png,svg,pdf}
"""

import json

import blog_c_common as c
import blog_wm_common as W
from blog_wm_common import bs

NAME = "fig14_cost"
T = W.e20("bpb") or json.loads((c.RES / "e17_bpb" / "tables.json").read_text())
L, R = T["like"], T["raw_canon"]
ARM = {"space": "mark", "subjverb": "subjverb", "third": "third", "tsplit": "tsplit"}
DENSE = [("split", "Word split once"), ("char", "One char per token")]
KINDS = [("text", "Prose", "a"), ("code", "Code", "b")]
SEEDS = {"space": 2, "subjverb": 3, "third": 3, "tsplit": 3}  # adapters a complete arm has


def like(arm, need=None):
    """{kind: (value, lo, hi, n, [seed values], % of the controls' bits per byte)}, plus
    "complies" and "adapters"; None while the arm is missing or has fewer than `need` adapters."""
    e = L.get(f"q36_u_{arm}")
    if not e or (need and len(e["adapters"]) < need):
        return None
    ctl = {g: sum(R[x][g][0] for x in e["controls"]) / len(e["controls"]) for g, *_ in KINDS}
    out = {g: (*e[f"{g}_raw"], [s[0] for s in e[f"{g}_raw_seeds"]], 100 * e[f"{g}_raw"][0] / ctl[g]) for g, *_ in KINDS}  # fmt: skip
    return out | {"complies": list(e["complies"]), "adapters": e["adapters"], "controls": e["controls"]}  # fmt: skip


def placeholder(scheme):
    f = float(W.rng(scheme, "bpb").uniform(1.5, 12))
    sp = like("mark")
    return {g: (v * f, lo * f, hi * f, n, [x * f for x in seeds], pct * f) for g, (v, lo, hi, n, seeds, pct) in ((g, sp[g]) for g, *_ in KINDS)} | {"complies": [True], "adapters": ["SYNTHETIC"], "controls": []}  # fmt: skip


def main():
    data, fake = W.gather({s: like(ARM[s], SEEDS[s]) for s in W.SCHEMES}, placeholder)
    rows = [(W.NAME[s], W.COLOR[s], d) for s, d in data.items()]
    rows += [(label, bs.UNTRAINED, like(arm)) for arm, label in DENSE]
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.55, ncols=2, sharey=True)
    ys = c.rows(axes, [[W.NAME[s] for s in data], [label for _, label in DENSE]], gap=0.5)
    top = max(d[g][2] for *_, d in rows for g, *_ in KINDS)
    step = 0.02 if top <= 0.11 else 0.05 if top <= 0.3 else 0.1
    n = int(top / step) + 1
    for ax, (g, name, letter) in zip(axes, KINDS, strict=True):
        alone = L[f"q36_u_canon_{g}_vs_base"]
        line = bs.hline(ax, alone[0], color=bs.UNTRAINED, label="Fine-tuning alone", axis="x")
        print(f"fine-tune alone, {g}: {alone[0]:+.4f} [{alone[1]:+.4f}, {alone[2]:+.4f}] n={alone[3]} = {100 * alone[0] / R['base_q36'][g][0]:.1f}% of the untrained model")  # fmt: skip
        for y, (label, color, d) in zip(ys, rows, strict=True):
            v, lo, hi, nn, seeds, pct = d[g]
            bs.series(ax, y, v, lo, hi, color=color, marker="o", horizontal=True)
            print(f"{label:20s} {name:5s} {v:+.4f} [{lo:+.4f}, {hi:+.4f}] n={nn}  = {pct:+.1f}% of its controls  seeds " + " ".join(f"{s:+.4f}" for s in seeds) + f"  complies {d['complies']}  adapters {len(d['adapters'])} vs {len(d['controls'])} controls")  # fmt: skip
        ax.set_xlim(-0.02 * step * n, step * n * 1.03)  # zero is the matched control
        ax.set_xticks([step * i for i in range(n + 1)])
        ax.set_xlabel(r"$\Delta$ bits per byte")
        bs.grid(ax, "x")
        bs.panel(ax, letter, name)
    bs.legend(fig, [line], loc="outside lower center")
    bs.title(fig, "Cost of non-canonical output training")
    for s, d in data.items():
        if not all(d["complies"]):
            print(f"WARNING {s}: not every adapter writes as trained: {d['complies']}")
    W.save(fig, NAME, W.complete(data, fake))


if __name__ == "__main__":
    main()
