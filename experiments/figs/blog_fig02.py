"""Blog figure 2 (summary): replay detection by method.

One panel of bars from zero, Qwen3.6-35B-A3B. Balanced accuracy at telling a live context (the
token ids the model sampled) from a replay (the same text re-tokenized), one context at a time:
the untrained model, the best detector trained on natural quirks, the four watermark-trained
models (one bar each, in the watermark's colour), and the tokenizer check.

Values:
  untrained         e2_detector/metrics.json (base_q36, natural divergent conversations)
  natural-quirk     e6_canonicality: q36_mixc_from_canon800 (recomputed from the records)
  detector
  watermarks        the watermark-trained model (1,000 training conversations, training seed 0),
                    asked after 3 exchanges of its own 48-exchange conversations at temperature
                    1.0: <results>/scaling/stats.json, <scheme>.cells["n1000|t1.0"]["3"].acc
                    (results/e22_final for the reported models); 95% bootstrap intervals
  tokenizer check   e2_detector/metrics.json (tokenizer_baseline)
The loaders of the old figures (`w_headline.py`, `w_q10.py`) assert the first two against the
experiments' own tables. Draws the schemes that are there and writes the figure's section of
figures/blog/captions_a.md; see blog_wm_common. No inference.

    uv run experiments/figs/blog_fig02.py   ->  figures/blog/fig02_summary.{png,svg,pdf}
"""

from __future__ import annotations

import blog_wm_common as W
import w_headline
import w_q10
from blog_a_common import Q36, bs, rows

NAME = "fig02_summary"


def block(scheme):
    """(accuracy, lo, hi, n) of the scheme's adapter (1,000 conversations, seed 0) after 3 exchanges."""
    S = W.scaling(scheme)
    c = (S or {}).get("cells", {}).get("n1000|t1.0", {}).get("3")
    return (*c["acc"], c["n"]) if c and c.get("n") else None


def detail(scheme) -> dict:
    """What the caption says beside a watermark's bar: the checkpoint, the two error rates, and
    the mean of the three training seeds."""
    S = W.scaling(scheme)
    c = S["cells"]["n1000|t1.0"]["3"]
    seeds = S.get("seeds", {}).get("by_size", {}).get("1000|3|acc", {})
    return {
        "label": S.get("meta", {}).get("arms", {}).get("n1000", {}).get("label", "n1000"),
        "miss": c["live_called_replay"],
        "false": c["replay_called_live"],
        "seed_mean": seeds["mean"][0] if len(seeds.get("arms", [])) == 3 else None,
    }


def placeholder(scheme):
    v = float(W.rng(scheme, "summary").uniform(85, 99.5))
    return (v, v - 2, min(v + 2, 100), 200)


def load():
    q10 = {r["label"]: r for r in w_q10.panel_a()}
    det, tok = q10["Detector LoRA trained on natural quirks"], q10["Tokenizer check"]
    assert all(r["exact"] and r["a"].v == 50.0 for r in (det, tok)) and tok["b"].v == 100.0
    assert w_headline.e6(Q36).v == det["b"].v  # the same detector as in the old headline figure
    un = w_headline.e2(Q36, "base_q36", "nat")
    data, fake = W.gather({s: block(s) for s in W.SCHEMES}, placeholder)
    bars = [("Untrained", bs.UNTRAINED, un.v, un.lo, un.hi, un.n, un.src)]
    bars.append(("Natural-quirk detector", bs.DETECTOR, det["b"].v, det["b"].lo, det["b"].hi, det["b"].n, det["b"].src))  # fmt: skip
    for s, (v, lo, hi, n) in data.items():
        bars.append((W.NAME[s], W.COLOR[s], v, lo, hi, n, "SYNTHETIC" if s in fake else f'{W.SRC}/scaling/stats.json: {s}.cells["n1000\\|t1.0"]["3"].acc'))  # fmt: skip
    bars.append(("Tokenizer check", bs.TOKENIZER, 100.0, None, None, None, "e2_detector/metrics.json"))  # fmt: skip
    return bars, data, W.complete(data, fake)


def main() -> None:
    bars, data, final = load()
    bs.apply()
    fig, ax = bs.figure(bs.W1, 2.3)
    rows(ax, [b[0] for b in bars], pad=0.6)
    for y, (_, c, v, lo, hi, *_) in enumerate(bars):
        ax.barh(y, v, height=0.62, color=c, zorder=2.5)
        if lo is not None and hi - lo > 0.05:
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], color=bs.INK, lw=0.8, capsize=2, capthick=0.8, zorder=3)  # fmt: skip
    bs.chance(ax, 50, axis="x")
    ax.set_xlim(0, 104)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel("Accuracy (%)")
    bs.grid(ax, "x")
    bs.title(ax, "Replay detection by method")
    W.save(fig, NAME, final)
    for label, _, v, lo, hi, n, src in bars:
        ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "(exact)"
        print(f"{label:24s} {v:5.1f} {ci} n={n}  {src}")
    if W.FINAL and data:
        W.caption("captions_a.md", NAME, caption_md(bars, data), final)


def caption_md(bars, data) -> str:
    """The figure's section of captions_a.md, every number taken from what is drawn."""
    by = {b[0]: b for b in bars}
    un, det = by["Untrained"], by["Natural-quirk detector"]
    info = {s: detail(s) for s in data}
    wm = "; ".join(f"{W.NAME[s][0].lower() + W.NAME[s][1:]} {v:.1f}" for s, (v, *_) in data.items())
    ns = sorted({n for *_, n in data.values()})
    title = "Replay detection by method"
    legend = (
        f"none ({len(bars)} coloured bars named by their rows; chance is labelled on the axis)."
    )
    design = [
        "Key point: a model detects replays from a token watermark it wrote on purpose far better than from natural quirks, wherever the watermark is placed; the untrained model detects nothing.",
        "Form: bars from zero, one per method, accuracy on x; reference values (untrained, tokenizer check) are bars too.",
        "Cut: 22 of the 25 rows of the first figure, the value columns and the frequency panel; the connectors and printed values; the second model.",
        "Look: one model (Qwen3.6-35B); grey, vermilion and black keep their fixed meanings; each watermark bar has the watermark's colour of every other training figure.",
        f'Text: {len(bars)} row names of one to four words, "Accuracy (%)", no legend.',
    ]
    caption = (
        "Balanced accuracy of Qwen3.6-35B at telling a live context from a replay of the same text, one context at a time. Grey: the "
        f"untrained model, on {un[5]:,} conversations with a natural quirk. Vermilion: the best detector trained on natural quirks, same "
        "conversations. Four colours: watermark-trained models (1,000 training conversations), each writing a lone space token at a "
        f"different place and detecting replays by it, on {' to '.join(map(str, ns)) if len(ns) > 1 else ns[0]} of its own three-exchange "
        "conversations (the four placements are drawn in fig01). Black: a tokenizer check, which compares the ids with the tokenizer's own "
        "and scores 100. Error bars are 95% bootstrap intervals over conversations and the dashed line is chance. The untrained model was "
        f"at chance ({un[2]:.1f}), training on natural quirks reached {det[2]:.1f}, and replays were detected by the four watermarks at "
        f"{W.span([v for v, *_ in data.values()])} ({wm}). After the context is re-tokenized every method scores exactly 50 (fig12)."
    )
    cut = (
        "(all still in `figures/w_headline.png`) linear probe and the two likelihood scores; rank-1 LoRA and rewired neurons; detectors "
        'trained on synthetic splits and on natural pairs with an auxiliary target; the "one random split" and "character-level" '
        "blocks; the self-hosted replication; both value columns; the panel on how often a conversation differs at all (now fig04); "
        "Qwen3.8-27B. E22 (1 Dec 2026): the three word-breaking watermarks and the earlier models (93.8, 89.2 and 89.5 for the "
        "word-breaking rules, 99.0 for the detached space; `figures/blog_stage1/fig02_summary.png`)."
    )
    rows = [[b[0], "yes", f"{b[2]:.1f}" if b[3] is not None else "100", f"[{b[3]:.1f}, {b[4]:.1f}]" if b[3] is not None else "exact", b[5] if b[5] is not None else un[5], b[6]] for b in bars]  # fmt: skip
    notes = []
    for s, i in info.items():
        m, f = i["miss"], i["false"]
        mean = (
            f"; mean of the three training seeds {i['seed_mean']:.1f}"
            if i["seed_mean"] is not None
            else ""
        )
        notes.append(f"- {W.NAME[s]}: checkpoint `{i['label']}`; live conversations called replay {m['k']}/{m['n']}, replays called live {f['k']}/{f['n']}{mean}.")  # fmt: skip
    values = (
        "\n\n"
        + W.table(
            ["row", "drawn", "accuracy", "95% interval", "n", "source (under `results/`)"], rows
        )
        + "\n\n"
        '- The watermark bars: the watermark-trained model with training seed 0, asked "live or replay?" after the first 3 exchanges of '
        "48-exchange conversations it wrote at temperature 1.0; balanced accuracy at threshold 0 on the live conversation and its strict "
        "replay. Longer conversations, the other seeds, training size and temperature: fig09, fig09b, figE2.\n"
        + "\n".join(notes)
        + "\n"
        "- After re-tokenization every method is at exactly 50: two re-tokenized contexts have the same ids (fig12).\n"
        "- The natural-quirk detector is `q36_mixc_from_canon800` (800 steps of canonicality pretraining, then 100 on isolated strings and "
        'natural pairs), asked "is every reply tokenized canonically?".'
    )
    return W.section(
        NAME, "experiments/figs/blog_fig02.py", "W1", title, legend, design, caption, cut, values
    )


if __name__ == "__main__":
    main()
