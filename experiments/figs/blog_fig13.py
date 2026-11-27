"""Blog figure 13: what serving, eval and agent stacks do to a model's own sampled tokens.

One row per stack, one teal dot per row: the share of three-exchange rollouts in which the
mark-trained Qwen3.6-35B says "live" when asked "live or a replay?". Two groups: stacks that send
earlier turns back as text, and callers that keep token ids. The share of marks that survive into
the next request is one phrase per group.

Numbers: the loader of experiments/e16_figure.py (results/e16_deploy/summary_*.json), unchanged.
Inspect's three providers are pooled into one row by summing counts. Intervals: 95% Wilson.
No inference.

    uv run experiments/figs/blog_fig13.py
-> figures/blog/fig13_deployment.{png,svg,pdf}
"""

import blog_c_common as c

from splittok import blogstyle as bs

c.old_scripts()
import e16_figure  # the old figure's loader and row list

TEXT, IDS = (g for g, _ in e16_figure.GROUPS)
# new row label -> rows of the old figure that it pools (old labels, as in e16_figure.GROUPS)
GROUPS = [
    ("Earlier turns sent as text", TEXT, [
        ("vLLM, chat endpoint", ["vLLM chat completions"]),
        ("SGLang, chat endpoint", ["SGLang chat completions"]),
        ("llama.cpp, chat endpoint", ["llama.cpp server chat completions"]),
        ("transformers, tutorial chat loop", ["transformers tutorial chat loop"]),
        ("Inspect, three providers", ["Inspect, vllm provider", "Inspect, openai-api provider", "Inspect, hf provider"]),
        ("OpenAI Agents SDK", ["OpenAI Agents SDK (session memory)"]),
        ("LangGraph", ["LangGraph prebuilt agent"]),
    ]),
    ("Token ids kept", IDS, [
        ("vLLM, prompt sent as token ids", ["vLLM completions, token-id prompt"]),
        ("llama.cpp, prompt sent as token ids", ["llama.cpp /completion, token array"]),
        ("SGLang, session kept by the server", ["SGLang server-side session"]),
        ("transformers, ids appended each turn", ["transformers, ids concatenated"]),
        ("transformers, ids and cache kept", ["transformers, past_key_values + ids"]),
    ]),
]  # fmt: skip


def load():
    """[(header, [(label, k_live, n_live)], marks kept, marks sampled)] from the old loader."""
    old, _, _ = e16_figure.load()
    by = {(g, lab): (carry, live) for g, lab, carry, live in old}
    assert len(by) == sum(len(parts) for _, _, rows in GROUPS for _, parts in rows), "a row is unused"  # fmt: skip
    out = []
    for head, g, rows in GROUPS:
        pooled, kept, marked = [], 0, 0
        for label, parts in rows:
            carry, live = zip(*(by[g, p] for p in parts), strict=True)
            pooled.append((label, sum(d["k"] for d in live), sum(d["n"] for d in live)))
            kept += sum(d["k"] for d in carry)
            marked += sum(d["n"] for d in carry)
        out.append((head, pooled, kept, marked))
    return out


def main():
    data = load()
    bs.apply()
    fig, ax = bs.figure(height=3.75)
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("rollouts the model calls live (%)")
    ys, heads = c.rows(ax, [(head, [lab for lab, _, _ in rows]) for head, rows, _, _ in data])
    flat = [r for _, rows, _, _ in data for r in rows]
    for y, (label, k, n) in zip(ys, flat, strict=True):
        lo, hi = c.wilson(k, n)
        c.stem(ax, y, 0, 100 * k / n, bs.MARK)
        bs.point(ax, y, 100 * k / n, lo, hi, color=bs.MARK, horizontal=True)
        print(f"{label:42s} {k:4d}/{n:<4d} = {100 * k / n:5.1f}%  [{lo:.1f}, {hi:.1f}]")
    (_, _, kept_t, n_t), (_, _, kept_i, n_i) = data
    assert kept_t == 0 and kept_i == n_i, "the two phrases below would be wrong"
    bs.label(ax, 0, heads[0], f"0 of {n_t:,} marks survive", dx=5)
    bs.label(ax, 100, heads[1], f"all {n_i:,} marks survive", dx=-5, ha="right")
    print(f"marks in the next request: text {kept_t}/{n_t}, ids {kept_i}/{n_i}")
    bs.title(fig, "The model calls its conversation live only where token ids are kept")
    print("wrote", bs.save(fig, "fig13_deployment"))


if __name__ == "__main__":
    main()
