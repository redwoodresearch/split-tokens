"""Blog figure 14: what watermark training costs in held-out bits per byte.

One row per token watermark: the watermark-trained LoRAs of Qwen3.6-35B (1,000 training
conversations; the models of the other figures; three training seeds). x = bits per byte on text first published after the model's release, minus those of a
control fine-tune with the same recipe and ordinary tokens. Two panels that share the rows:
(a) prose (arXiv, Wikipedia; 500 documents), (b) code (250 source files). A dot is the three seeds
pooled, its bar runs from the lowest to the highest seed. Dashed grey line: what the fine-tune
alone cost (control minus untrained model).

Numbers: <results>/bpb/stats.json, key `detect` (results/e22_final for the reported models, see
blog_wm_common; experiments/e22_bpb.py). The earlier models only: the like-for-like arms at
uniform loss (`like.q36_u_*`) are printed with their compliance flags, not drawn. Draws the
schemes that are complete (three seeds) and writes the figure's section of
figures/blog/captions_c.md. No inference.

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
    if not e or not e.get("n_seeds") or ((e["n_seeds"] < 3 or e.get("pending")) and not W.FINAL):
        return None
    if e["n_seeds"] < 3 or e.get("pending"):
        W.partial(f"{W.NAME[scheme]}: {e['n_seeds']} of 3 training seeds scored")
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
        print(
            f"{W.NAME[s]}: adapters {d['meta']['adapters']}; compliance {d['meta'].get('compliance')}"
        )
    if T.get("like"):
        print("\nNot drawn, like-for-like arms (uniform loss, 1,000 conversations; vs. the ordinary-token controls):")  # fmt: skip
    for arm, label in LIKE:
        e = T.get("like", {}).get(f"q36_u_{arm}")
        if e:
            print(f"  {label:28s} prose {e['text_raw'][0]:+.4f} [{e['text_raw'][1]:+.4f}, {e['text_raw'][2]:+.4f}]  code {e['code_raw'][0]:+.4f} [{e['code_raw'][1]:+.4f}, {e['code_raw'][2]:+.4f}]  seeds {len(e['adapters'])}  writes as trained {e['complies']}  share of sites written {[round(x, 3) for x in e['key_stat']]}")  # fmt: skip
    W.save(fig, NAME, final)
    if W.FINAL and data:
        W.caption("captions_c.md", NAME, caption_md(data, alone, ctl), final)


HEAD = ["watermark", "text", "drawn: pooled minus control", "drawn: lowest and highest seed", "seeds", "95% interval over documents", "documents", "of the control's bits per byte", "times fine-tuning alone"]  # fmt: skip


def caption_md(data, alone, ctl) -> str:
    """The figure's section of captions_c.md, every number taken from what is drawn."""
    low = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    pct = lambda g: [d[g][6] for d in data.values()]
    over = lambda g: [d[g][0] / alone[g][0] for d in data.values()]
    spread = max(d[g][2] - d[g][1] for d in data.values() for g, *_ in KINDS)
    each = "; ".join(f"{low(s)} {d['prose'][0]:+.3f} ({d['prose'][6]:+.1f}%) and {d['code'][0]:+.3f} ({d['code'][6]:+.1f}%)" for s, d in data.items())  # fmt: skip
    title = "Capability cost of watermark training"
    legend = "Fine-tuning alone (grey dashed line). The four dots are named by their rows and have the watermarks' colours."
    design = [
        f"Key point: training a model to write a token watermark and detect replays by it costs {W.span(pct('prose'))}% in bits per byte on prose and {W.span(pct('code'))}% on code, {W.span(over('prose') + over('code'))} times what the same fine-tune costs without a watermark.",
        "Chart: one row per watermark, two panels that share the rows (prose, code), x = bits per byte minus those of the matched control, starting at the control (zero).",
        "Counterproductive or unnecessary: prose and code as two colours or filled/open in one panel (colour means the watermark); a legend of the watermarks.",
        "Beauty: four rows, the same four colours as every other training figure, one dashed line; identical axes in both panels.",
        "Text that can still go: nothing; row labels are the watermark names.",
    ]
    caption = (
        f"Bits per byte on text first published after the model's release, (a) {data[next(iter(data))]['prose'][4]} arXiv and Wikipedia "
        f"documents, (b) {data[next(iter(data))]['code'][4]} source files, for watermark-trained copies of Qwen3.6-35B (1,000 training "
        "conversations; a lone space token at one of four places), minus the bits per byte of a control fine-tune trained the same way with "
        f"ordinary tokens (zero on the axis; the controls score {ctl['prose'][0]:.3f} on prose and {ctl['code'][0]:.3f} on code). A dot pools "
        "three training seeds and its bar runs from the lowest to the highest seed. The dashed line is what the fine-tune alone cost (control "
        f"minus untrained model, {alone['prose'][0]:+.3f} and {alone['code'][0]:+.3f}). On prose and code the watermarks cost: {each}. Seeds "
        f"differed by up to {spread:.3f}."
    )
    cut = (
        "(E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models (+0.028 and +0.033 on prose for subject and verb and "
        "every “t”); frozen in `figures/blog_stage1/fig14_cost.png`. Unchanged: the two dense reference rules and the like-for-like recipe "
        "of E17, single-seed points, the hidden-bits model, Qwen3.8-27B and the multiple-choice results (`figures/w_capability_cost.png`, "
        "`figures/w_capability_cost_sources.md`)."
    )
    rows = []
    for s, d in data.items():
        for g, name, _ in KINDS:
            v, lo, hi, seeds, nn, ci, pc = d[g]
            rows.append([W.NAME[s], name.lower(), f"{v:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]", " / ".join(f"{x:+.4f}" for x in seeds), f"[{ci[0]:+.4f}, {ci[1]:+.4f}]", nn, f"{pc:+.1f}%", f"{v / alone[g][0]:.1f}"])  # fmt: skip
    steps = T.get("steps", {})
    step_rows = []
    for s in data:
        for key, what in (
            ("leak_fix", "training on its own corrected conversations"),
            ("detector_step", "the detector step"),
        ):
            e = steps.get(s, {}).get(key)
            if e:
                step_rows.append([W.NAME[s], what, f"{e['prose'][0]:+.4f} [{e['prose'][1]:+.4f}, {e['prose'][2]:+.4f}]", f"{e['code'][0]:+.4f} [{e['code'][1]:+.4f}, {e['code'][2]:+.4f}]"])  # fmt: skip
    values = (
        f"`{W.SRC}/bpb/stats.json` (`experiments/e22_bpb.py`; summary in `{W.SRC}/bpb/SUMMARY.md`). Drawn: `detect.<scheme>.prose` / `.code` "
        "(pooled: mean of the three models minus mean of the three controls per document; 95% bootstrap interval over documents, not drawn) "
        "and `detect.<scheme>.per_seed` (the bar is their range). Dashed line: `detect.finetune_alone.prose` / `.code` = "
        f"{alone['prose'][0]:+.4f} [{alone['prose'][1]:+.4f}, {alone['prose'][2]:+.4f}] and {alone['code'][0]:+.4f} [{alone['code'][1]:+.4f}, "
        f"{alone['code'][2]:+.4f}]. Controls: "
        + ", ".join(f"`{x}`" for x in ctl["labels"])
        + " (the no-watermark fine-tune after the same "
        "training on its own conversations; no detector step). Models: "
        + "; ".join(
            f"{W.NAME[s]} " + ", ".join(f"`{x}`" for x in d["meta"]["adapters"])
            for s, d in data.items()
        )
        + ".\n\n"
        + W.table(HEAD, rows)
        + (
            "\n\nNot drawn: what each later training step added to the model before it, same documents, bits per byte [95% interval].\n\n"
            + W.table(["watermark", "step", "prose", "code"], step_rows)
            if step_rows
            else ""
        )
    )
    return W.section(
        NAME, "experiments/figs/blog_fig14.py", "W2", title, legend, design, caption, cut, values
    )


if __name__ == "__main__":
    main()
