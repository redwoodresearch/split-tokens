"""Blog figure 13: what serving, eval and agent stacks do to four token watermarks.

One row per stack in two groups (earlier turns re-sent as text, the default; token ids kept), two
panels that share the rows, four dots per row (colour = watermark; the model trained on 1,000
conversations, seed 0, served behind each stack):
(a) share of three-exchange rollouts in which the model says "live" when asked "live or a replay?";
(b) of the replies that carried a watermark when sampled, the share still watermarked in the token
    ids of the next request.
Intervals: 95% Wilson. Inspect's three providers are pooled into one row by summing counts.

Numbers: detached space from results/e16_deploy/summary_<stem>_mark35.json (the stems and keys of
experiments/e16_figure.py); the E20 watermarks from results/e20_watermarks/deploy/stats.json
(experiments/e20_deploy*.py). Draws the schemes that are there; see blog_wm_common. No inference.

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
    data, fake = W.gather({"space": space(), **{s: e20(s) for s in W.NEW}}, placeholder)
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
    W.save(fig, NAME, W.complete(data, fake))
    print(values_md(data, fake))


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
