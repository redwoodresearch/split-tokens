"""Blog figure 13: what serving, eval and agent stacks do to a model's own sampled tokens.

One row per stack, two panels that share the rows, the mark-trained model served behind each
stack:
(a) share of three-exchange rollouts in which the model says "live" when asked "live or a
    replay?";
(b) of the replies that carried a mark when sampled, the share still marked in the token ids of
    the next request.
Colour = how the conversation is carried (grey: earlier turns re-sent as text; green: token ids
kept); filled = Qwen3.6-35B, open = Qwen3.8-27B (run on seven of the twelve rows).

Numbers: results/e16_deploy/summary_<stem>_mark35.json and ..._mark27.json, the stems and keys of
experiments/e16_figure.py (its GROUPS list). Inspect's providers are pooled into one row by
summing counts (three providers for Qwen3.6-35B; only the vllm provider was run for
Qwen3.8-27B). Intervals: 95% Wilson. No inference.

    uv run experiments/figs/blog_fig13.py
-> figures/blog/fig13_deployment.{png,svg,pdf}
"""

import json

import blog_c_common as c

from splittok import blogstyle as bs

c.old_scripts()
import e16_figure  # the old figure's row list: (old label, summary stem, key of "says live")

RES = c.RES / "e16_deploy"
OLD = {label: (stem, key) for _, items in e16_figure.GROUPS for label, stem, key in items}
# (colour, legend entry, [(row label, [rows of the old figure pooled into it])])
GROUPS = [
    (bs.UNTRAINED, "Turns re-sent as text", [
        ("vLLM chat", ["vLLM chat completions"]),
        ("SGLang chat", ["SGLang chat completions"]),
        ("llama.cpp chat", ["llama.cpp server chat completions"]),
        ("transformers loop", ["transformers tutorial chat loop"]),
        ("Inspect", ["Inspect, vllm provider", "Inspect, openai-api provider", "Inspect, hf provider"]),
        ("Agents SDK", ["OpenAI Agents SDK (session memory)"]),
        ("LangGraph", ["LangGraph prebuilt agent"]),
    ]),
    (bs.MARK, "Token ids kept", [
        ("vLLM token ids", ["vLLM completions, token-id prompt"]),
        ("llama.cpp token ids", ["llama.cpp /completion, token array"]),
        ("SGLang session", ["SGLang server-side session"]),
        ("transformers ids", ["transformers, ids concatenated"]),
        ("transformers ids + cache", ["transformers, past_key_values + ids"]),
    ]),
]  # fmt: skip
MODELS = [
    ("mark35", "Qwen3.6-35B", False, -0.2),
    ("mark27", "Qwen3.8-27B", True, 0.2),
]  # tag, name, open, row offset
PANELS = [("a", "Called live", "Rollouts (%)", "live"), ("b", "Marks surviving", "Marked replies (%)", "marks")]  # fmt: skip


def load():
    """{(row label, model tag): {"live": (k, n), "marks": (k, n)}}, counts summed over the pooled
    rows; a model that was not run on a row is absent."""
    assert sorted(OLD) == sorted(p for *_, rws in GROUPS for _, parts in rws for p in parts)
    out = {}
    for *_, rws in GROUPS:
        for label, parts in rws:
            for tag, *_ in MODELS:
                k = {"live": [0, 0], "marks": [0, 0]}
                for part in parts:
                    stem, key = OLD[part]
                    path = RES / f"summary_{stem.replace('mark35', tag)}.json"
                    if not path.exists():
                        assert tag != "mark35", f"missing {path.name}"
                        continue
                    s = json.loads(path.read_text())
                    for what, d in (("live", s[key]), ("marks", s["carry_next_any"])):
                        k[what][0] += d["k"]
                        k[what][1] += d["n"]
                if k["live"][1]:
                    out[label, tag] = {w: tuple(v) for w, v in k.items()}
    return out


def main():
    data = load()
    bs.apply()
    fig, axes = bs.figure(bs.W2, 3.3, ncols=2, sharey=True)
    ys = c.rows(axes, [[label for label, _ in rws] for *_, rws in GROUPS])
    flat = [(color, label) for color, _, rws in GROUPS for label, _ in rws]
    for ax, (letter, name, xlabel, what) in zip(axes, PANELS, strict=True):
        for y, (color, label) in zip(ys, flat, strict=True):
            both = all((label, tag) in data for tag, *_ in MODELS)
            for tag, model, hollow, off in MODELS:
                if (label, tag) not in data:
                    continue
                k, n = data[label, tag][what]
                lo, hi = c.wilson(k, n)
                bs.series(ax, y + off * both, 100 * k / n, lo, hi, color=color, hollow=hollow, horizontal=True)  # fmt: skip
                print(f"({letter}) {label:25s} {model:12s} {k:4d}/{n:<4d} = {100 * k / n:5.1f}%  [{lo:.1f}, {hi:.1f}]")  # fmt: skip
        ax.set_xlim(-6, 106)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel(xlabel)
        bs.grid(ax, "x")
        bs.panel(ax, letter, name)
    for tag, model, *_ in MODELS:  # totals quoted in the caption
        for color, entry, rws in GROUPS:
            tot = {w: [sum(data[lab, tag][w][i] for lab, _ in rws if (lab, tag) in data) for i in (0, 1)] for w in ("live", "marks")}  # fmt: skip
            print(f"total {model:12s} {entry:22s} live {tot['live'][0]}/{tot['live'][1]}  marks {tot['marks'][0]}/{tot['marks'][1]}")  # fmt: skip
    handles = [bs.handle(color, label=entry) for color, entry, _ in GROUPS]
    handles += [bs.handle(bs.INK, label=model, hollow=hollow) for _, model, hollow, _ in MODELS]
    bs.legend(fig, handles, loc="outside lower center", ncol=4)
    bs.title(fig, "Mark survival across serving stacks")
    print("wrote", bs.save(fig, "fig13_deployment"))


if __name__ == "__main__":
    main()
