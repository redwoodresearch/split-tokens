"""Blog figure 14: what watermark training costs in held-out bits per byte.

One row per token watermark: the LoRAs of Qwen3.6-35B trained on 1,000 conversations to write
the watermark and tell live from replay (the adapters of the other figures; three training
seeds). x = bits per byte on text first published after the model's release, minus those of a
control fine-tune with the same recipe and ordinary tokens. Two panels that share the rows:
(a) prose (arXiv, Wikipedia; 500 documents), (b) code (250 source files). A dot is the three seeds
pooled, its bar runs from the lowest to the highest seed. Dashed grey line: what the fine-tune
alone cost (control minus untrained model).

Numbers: results/e20_watermarks/bpb/stats.json, key `detect` (experiments/e20_bpb_report.py). The
like-for-like arms at uniform loss (`like.q36_u_*`: the four watermarks and E17's two dense rules)
are printed for the caption file's Values table with their compliance flags, not drawn. Draws
the schemes that are complete (three seeds); see blog_wm_common. No inference.

    uv run experiments/figs/blog_fig14.py   -> figures/blog/fig14_cost.{png,svg,pdf}
"""

import blog_c_common as c
import blog_wm_common as W
from blog_wm_common import bs

NAME = "fig14_cost"
T = W.e20("bpb") or {}
D = T.get("detect", {})
KINDS = [("prose", "Prose", "a"), ("code", "Code", "b")]
LIKE = [("mark", "Detached space"), ("subjverb", "Subject and verb"), ("third", "Third word"), ("tsplit", "Every “t”"), ("split", "Word split once (dense)"), ("char", "One char per token (dense)")]  # fmt: skip


def detect(scheme):
    """{kind: (pooled value, lowest seed, highest seed, [seed values], documents, 95% interval of
    the pooled value, % of the control's bits per byte)} + "meta"; None until three seeds are in."""
    e = D.get(scheme)
    if not e or e.get("n_seeds", 0) < 3 or e.get("pending"):
        return None
    out = {}
    for g, *_ in KINDS:
        seeds = [s[0] for s in e["per_seed"][g]]
        out[g] = (e[g][0], min(seeds), max(seeds), seeds, e[g][3], (e[g][1], e[g][2]), e[f"{g}_pct_of_control"])  # fmt: skip
    return out | {"meta": {"adapters": e["adapters"], "compliance": e.get("compliance")}}


def placeholder(scheme):
    f, sp = float(W.rng(scheme, "bpb").uniform(0.6, 3)), detect("space")
    return {g: (v * f, lo * f, hi * f, [x * f for x in seeds], n, (ci[0] * f, ci[1] * f), pct * f) for g, (v, lo, hi, seeds, n, ci, pct) in ((g, sp[g]) for g, *_ in KINDS)} | {"meta": {"adapters": ["SYNTHETIC"]}}  # fmt: skip


def main():
    data, fake = W.gather({s: detect(s) for s in W.SCHEMES}, placeholder)
    bs.apply()
    fig, axes = bs.figure(bs.W2, 2.05, ncols=2, sharey=True)
    ys = c.rows(axes, [[W.NAME[s] for s in data]])
    alone = D["finetune_alone"]
    top = max([d[g][2] for d in data.values() for g, *_ in KINDS] + [alone[g][0] for g, *_ in KINDS])  # fmt: skip
    step = 0.005 if top <= 0.028 else 0.01 if top <= 0.055 else 0.02 if top <= 0.11 else 0.05
    n = int(top / step) + 1
    for ax, (g, name, letter) in zip(axes, KINDS, strict=True):
        line = bs.hline(ax, alone[g][0], color=bs.UNTRAINED, label="Fine-tuning alone", axis="x")
        print(f"fine-tune alone, {g}: {alone[g][0]:+.4f} [{alone[g][1]:+.4f}, {alone[g][2]:+.4f}] n={alone[g][3]}")  # fmt: skip
        for y, (s, d) in zip(ys, data.items(), strict=True):
            v, lo, hi, seeds, nn, ci, pct = d[g]
            bs.series(ax, y, v, lo, hi, color=W.COLOR[s], marker="o", horizontal=True)
            print(f"{W.NAME[s]:18s}{' (SYNTHETIC)' if s in fake else ''} {name:5s} {v:+.4f} seeds [{lo:+.4f}, {hi:+.4f}] ({' / '.join(f'{x:+.4f}' for x in seeds)}); 95% interval over {nn} documents [{ci[0]:+.4f}, {ci[1]:+.4f}]; {pct:+.1f}% of the control")  # fmt: skip
        ax.set_xlim(-0.03 * step * n, step * n * 1.03)  # zero is the matched control
        ax.set_xticks([step * i for i in range(n + 1)])
        ax.set_xlabel(r"$\Delta$ bits per byte")
        bs.grid(ax, "x")
        bs.panel(ax, letter, name)
    bs.legend(fig, [line], loc="outside lower center")
    bs.title(fig, "Capability cost of watermark training")
    ctl = D["control"]
    final = W.complete(data, fake) and not ctl.get("pending")
    print("control:", ctl["labels"], "pending:", ctl.get("pending"))
    for s, d in data.items():
        print(f"{W.NAME[s]}: adapters {d['meta']['adapters']}; compliance {d['meta'].get('compliance')}")
    print("\nNot drawn, like-for-like arms (uniform loss, 1,000 conversations; vs. the ordinary-token controls):")  # fmt: skip
    for arm, label in LIKE:
        e = T.get("like", {}).get(f"q36_u_{arm}")
        if e:
            print(f"  {label:28s} prose {e['text_raw'][0]:+.4f} [{e['text_raw'][1]:+.4f}, {e['text_raw'][2]:+.4f}]  code {e['code_raw'][0]:+.4f} [{e['code_raw'][1]:+.4f}, {e['code_raw'][2]:+.4f}]  seeds {len(e['adapters'])}  writes as trained {e['complies']}  share of sites written {[round(x, 3) for x in e['key_stat']]}")  # fmt: skip
    W.save(fig, NAME, final)


if __name__ == "__main__":
    main()
