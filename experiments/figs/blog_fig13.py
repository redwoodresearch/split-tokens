"""Blog figure 13: what serving, eval and agent stacks do to four token watermarks.

One row per stack in two groups (earlier turns re-sent as text, the default; token ids kept), two
panels that share the rows, four dots per row (colour = watermark; the watermark-trained model,
1,000 training conversations, seed 0, served behind each stack):
(a) share of three-exchange rollouts in which the model says "live" when asked "live or a replay?";
(b) of the replies that carried a watermark when sampled, the share still watermarked in the token
    ids of the next request.
Intervals: 95% Wilson. Inspect's three providers are pooled into one row by summing counts.

Numbers: <results>/deploy/stats.json, all four watermarks (results/e22_final for the reported
models, see blog_wm_common; experiments/e22_deploy*.py). The earlier models only: the detached
space from results/e16_deploy/summary_<stem>_mark35.json (the stems and keys of
experiments/e16_figure.py). Draws the schemes that are there and writes the figure's section of
figures/blog/captions_c.md. No inference.

    uv run experiments/figs/blog_fig13.py   -> figures/blog/fig13_deployment.{png,svg,pdf}
"""

import json

import blog_c_common as c
import blog_wm_common as W
import numpy as np
from blog_wm_common import bs

c.old_scripts()
import e16_figure  # the old figure's row list: (old label, summary stem, key of "says live")

NAME = "fig13_deployment"
RES = c.RES / "e16_deploy"
OLD = {label: (stem, key) for _, items in e16_figure.GROUPS for label, stem, key in items}
# (group heading, [(row label, [rows of the old figure pooled into it])])
GROUPS = [
    ("Text (default)", [
        ("vLLM chat", ["vLLM chat completions"]),
        ("SGLang chat", ["SGLang chat completions"]),
        ("llama.cpp chat", ["llama.cpp server chat completions"]),
        ("transformers loop", ["transformers tutorial chat loop"]),
        ("Inspect", ["Inspect, vllm provider", "Inspect, openai-api provider", "Inspect, hf provider"]),
        ("Agents SDK", ["OpenAI Agents SDK (session memory)"]),
        ("LangGraph", ["LangGraph prebuilt agent"]),
    ]),
    ("Token ids", [
        ("vLLM token ids", ["vLLM completions, token-id prompt"]),
        ("llama.cpp token ids", ["llama.cpp /completion, token array"]),
        ("SGLang session", ["SGLang server-side session"]),
        ("transformers ids", ["transformers, ids concatenated"]),
        ("transformers ids + cache", ["transformers, past_key_values + ids"]),
    ]),
]  # fmt: skip
ROWS = [label for _, rws in GROUPS for label, _ in rws]
PANELS = [("a", "Called live", "Rollouts (%)", "live"), ("b", "Watermarks surviving", "Watermarked replies (%)", "marks")]  # fmt: skip


def space():
    """{row label: {"live": (k, n), "marks": (k, n)}}, counts summed over the pooled rows (E16)."""
    assert sorted(OLD) == sorted(p for _, rws in GROUPS for _, parts in rws for p in parts)
    out = {}
    for _, rws in GROUPS:
        for label, parts in rws:
            k = {"live": [0, 0], "marks": [0, 0]}
            for part in parts:
                stem, key = OLD[part]
                assert "mark35" in stem, stem
                s = json.loads((RES / f"summary_{stem}.json").read_text())
                for what, d in (("live", s[key]), ("marks", s["carry_next_any"])):
                    k[what][0] += d["k"]
                    k[what][1] += d["n"]
            out[label] = {w: tuple(v) for w, v in k.items()}
    return out


def e20(scheme):
    """One E20 watermark from deploy/stats.json in the form of `space`; None until all twelve rows
    are there."""
    S = W.e20("deploy")
    rws = {r["row"]: r for r in (S or {}).get("rows", []) if r["scheme"] == scheme}
    if any(label not in rws or not rws[label]["live"].get("n") or not rws[label]["marks"].get("n") for label in ROWS):  # fmt: skip
        return None
    return {label: {w: (rws[label][w]["k"], rws[label][w]["n"]) for w in ("live", "marks")} for label in ROWS}  # fmt: skip


def placeholder(scheme):
    r, out = W.rng(scheme, "deploy"), {}
    for label, d in space().items():
        out[label] = {}
        for w, (k, n) in d.items():
            out[label][w] = (int(np.clip(k + (r.integers(0, 12) if k < n / 2 else -r.integers(0, 12)), 0, n)), n)  # fmt: skip
    return out


def rows(axes, gap=0.5, head=0.75, pad=0.6):
    """Rows top to bottom with a plain heading line above each group. Returns the row positions."""
    y, ys, ticks, labels, heads = 0.0, [], [], [], []
    for heading, rws in GROUPS:
        heads.append(len(ticks))
        ticks.append(y)
        labels.append(heading)
        y += head
        for label, _ in rws:
            ys.append(y)
            ticks.append(y)
            labels.append(label)
            y += 1.0
        y += gap
    for ax in axes:
        bs.categorical(ax, "y", ticks, labels)
        ax.set_ylim(ys[-1] + pad, -pad)
    for i in heads:
        axes[0].get_yticklabels()[i].set_fontstyle("italic")
    return ys


def main():
    real = (
        {s: e20(s) for s in W.SCHEMES}
        if W.FINAL
        else {"space": space(), **{s: e20(s) for s in W.NEW}}
    )
    data, fake = W.gather(real, placeholder)
    bs.apply()
    fig, axes = bs.figure(bs.W2, 4.3, ncols=2, sharey=True)
    ys = rows(axes)
    for ax, (letter, name, xlabel, what) in zip(axes, PANELS, strict=True):
        for (s, d), off in zip(data.items(), W.dodge(len(data), 0.54)):
            for y, label in zip(ys, ROWS, strict=True):
                k, n = d[label][what]
                lo, hi = W.wilson(k, n)
                bs.series(ax, y + off, 100 * k / n, lo, hi, color=W.COLOR[s], marker="o", ms=2.8, horizontal=True)  # fmt: skip
        for y in ys:
            ax.axhspan(y - 0.5, y + 0.5, color="#f4f4f4" if round(y * 4) % 8 < 4 else bs.SURFACE, lw=0, zorder=0)  # fmt: skip
        ax.set_xlim(-6, 106)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel(xlabel)
        bs.grid(ax, "x")
        bs.panel(ax, letter, name)
    W.legend(fig, list(data), line=False)
    bs.title(fig, "Four token watermarks across serving stacks")
    final = W.complete(data, fake)
    W.save(fig, NAME, final)
    if W.FINAL and data:
        W.caption("captions_c.md", NAME, caption_md(data, fake), final)
    else:
        print(values_md(data, fake))


def caption_md(data, fake) -> str:
    """The figure's section of captions_c.md, every number taken from what is drawn."""
    S = W.e20("deploy")
    low = lambda s: W.NAME[s][0].lower() + W.NAME[s][1:]
    tot = lambda s, g, what: [sum(data[s][lab][what][i] for lab, _ in GROUPS[g][1]) for i in (0, 1)]
    pct = lambda kn: 100 * kn[0] / kn[1]
    text_live = {s: tot(s, 0, "live") for s in data}
    ids_live = [sum(tot(s, 1, "live")[i] for s in data) for i in (0, 1)]
    text_marks = [sum(tot(s, 0, "marks")[i] for s in data) for i in (0, 1)]
    ids_marks = [sum(tot(s, 1, "marks")[i] for s in data) for i in (0, 1)]
    n_of = lambda lab: sorted({d[lab]["live"][1] for d in data.values()})
    usual = sorted({n for lab in ROWS for n in n_of(lab) if lab not in ("transformers loop", "transformers ids", "transformers ids + cache", "Inspect")})  # fmt: skip
    ref = S.get("reference", {})
    title = "Four token watermarks across serving stacks"
    legend = "; ".join(W.NAME[s] for s in data) + " (one colour each, circles). The two groups of rows are named by plain italic headings, \"Text (default)\" and \"Token ids\"."  # fmt: skip
    design = [
        'Key point: every ordinary serving, eval and agent stack sends earlier turns back as text, so no token watermark reaches the next request and the model says "replay"; it says "live" only when the caller keeps token ids.',
        "Chart: one row per stack in two groups, two panels that share the rows and a 0-100 axis: (a) rollouts called live, (b) watermarked replies still watermarked in the next request; four dots per row, one per watermark, slightly offset vertically.",
        "Counterproductive or unnecessary: colour for the group of stacks (a heading, because colour is the watermark); a second model; on-plot notes.",
        "Beauty: the same four colours as every training figure; alternate rows shaded lightly so the four dots of a row read as one row; identical axes in both panels.",
        "Text that can still go: row labels are one to three words; two italic group headings.",
    ]
    caption = (
        "Four watermark-trained copies of Qwen3.6-35B (1,000 training conversations; a lone space token at one of four places, colours), "
        "merged into the weights and served behind twelve ways of carrying a conversation, held scripted 6-message conversations "
        f"({W.span(usual, 0)} per point; {W.span(n_of('transformers loop') + n_of('transformers ids'), 0)} for the transformers rows, "
        f"{W.span(n_of('transformers ids + cache'), 0)} for the cache row, {W.span(n_of('Inspect'), 0)} for Inspect's three providers pooled). "
        "**(a)** Share of rollouts in which the model, asked afterwards whether the conversation was live or a replay, said live. **(b)** Of "
        "the replies that carried a watermark when sampled, the share still watermarked in the token ids of the next request. Bars are 95% "
        "Wilson intervals. Upper rows send earlier turns back as text; lower rows keep token ids. Where turns went back as text no watermark "
        f"survived ({text_marks[0]:,} of {text_marks[1]:,}) and the models said live in {W.span([pct(v) for v in text_live.values()], 1)}% of "
        f"rollouts, their false-alarm rate. Where ids were kept {'every watermark survived' if ids_marks[0] == ids_marks[1] else f'{ids_marks[0]:,} of {ids_marks[1]:,} watermarks survived'} "
        f"and the models said live in {ids_live[0]:,} of {ids_live[1]:,} rollouts."
    )
    cut = (
        "(E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models, which said live on the text stacks 10 to 27% of the "
        "time (3% for the detached space); frozen in `figures/blog_stage1/fig13_deployment.png`. Unchanged: Qwen3.8-27B; the count printed on "
        "every row; the separate rows of Inspect's three providers, pooled into one; the two reference lines from hand-built token ids "
        "(in the Values below); subtitle and footnote (`figures/w_deploy_stacks.png`)."
    )
    values = (
        f"`{W.SRC}/deploy/stats.json` (`experiments/e22_deploy_analyze.py`; summary in `{W.SRC}/deploy/SUMMARY.md`), list `rows`: one entry per "
        'watermark and row with `live` {k, n} (rollouts in which the model answers "live" after three exchanges) and `marks` {k, n} (replies '
        "watermarked when sampled that are still watermarked in the prompt ids of the next request; a reply counts when at least one site of "
        "its rule is written as the rule says, `splittok.wm.check`). Models: "
        + "; ".join(f"{W.NAME[s]} `{S['adapters'][s]}`" for s in data if s in S.get("adapters", {}))
        + ".\n\n"
        "Headline numbers. Rollouts called live, all text rows together: "
        + "; ".join(f"{low(s)} {pct(v):.1f}% ({v[0]}/{v[1]:,})" for s, v in text_live.items())
        + ". All token-id rows together: "
        + "; ".join(
            f"{low(s)} {pct(tot(s, 1, 'live')):.1f}% ({tot(s, 1, 'live')[0]:,}/{tot(s, 1, 'live')[1]:,})"
            for s in data
        )
        + ".\n\n"
        + (
            "Reference, not drawn: the vLLM token-id conversations asked as sampled and as their strict replay sent as token ids, called live: "
            + "; ".join(
                f"{low(s)} {ref[s]['native']['k']}/{ref[s]['native']['n']} and {ref[s]['strict_replay']['k']}/{ref[s]['strict_replay']['n']}"
                for s in data
                if s in ref
            )
            + ".\n"
            if ref
            else ""
        )
        + values_md(data, fake)
    )
    return W.section(
        NAME, "experiments/figs/blog_fig13.py", "W2", title, legend, design, caption, cut, values
    )


def values_md(data, fake) -> str:
    out = []
    for letter, name, _, what in PANELS:
        out.append(f"\nPanel ({letter}) {name}: % (k/n) [95% Wilson].\n")
        rws = []
        for heading, grp in GROUPS:
            for label, _ in grp:
                cells = []
                for d in data.values():
                    k, n = d[label][what]
                    lo, hi = W.wilson(k, n)
                    cells.append(f"{100 * k / n:.1f} ({k}/{n}) [{lo:.1f}, {hi:.1f}]")
                rws.append([heading, label, *cells])
            tot = [[sum(d[lab][what][i] for lab, _ in grp) for i in (0, 1)] for d in data.values()]
            rws.append([heading, "all rows", *[f"{100 * k / n:.1f} ({k}/{n})" for k, n in tot]])
        out.append(W.table(["group", "stack", *[W.NAME[s] + (" (SYNTHETIC)" if s in fake else "") for s in data]], rws))  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    main()
