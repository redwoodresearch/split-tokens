"""Write-up figure for Q9: how robust is a trained mark (distance, partial replay, forgery)?

Three panels, one quantity: the share of conversations that the mark-trained LoRA calls "live"
(log p(live) - log p(replay) > 0 at the answer position). Qwen3.6-35B-A3B adapter
`e3_arm1w_space_n1000`, merged and self-hosted (E8). Every share is recomputed here from the
per-conversation records in results/e8_replicate/stress_*_lora.jsonl.gz and asserted against
stress_lora_summary.json; intervals are Wilson intervals from the counts.

    uv run experiments/figs/w_q9.py
-> figures/w_q9_mark_robustness.png, .pdf and the w_q9 section of figures/w_q9-10_sources.md
"""

import matplotlib

matplotlib.use("Agg")
import numpy as np
from w_q910_common import Q36, V, canvas, headline, jload, jsonl, seen, share, write_section

from splittok import figstyle as fs

E8 = "e8_replicate"
SUMMARY = f"{E8}/stress_lora_summary.json"
LIVE, BASE = fs.READER["marker"], fs.READER["untrained"]  # the mark reader; plain replays


def count(scores) -> tuple[int, int]:
    """(conversations called live, conversations) from answer margins."""
    s = np.asarray(scores, float)
    return int((s > 0).sum()), len(s)


def check(k: int, n: int, d: dict) -> None:
    assert (k, n) == (d["k"], d["n"]), f"records give {k}/{n}, summary has {d['k']}/{d['n']}"


# ---- data ----------------------------------------------------------------------------------------
LENGTHS = ("3", "6", "9", "15")  # exchanges before the question
DIST = {  # key in the records -> series label
    "native": "every turn as sampled (fully live)",
    "first1": "only turn 1 keeps its mark",
    "replay": "strict replay (no mark left)",
}


def panel_a() -> dict[str, list[tuple[float, V]]]:
    """series -> [(mean tokens from the end of turn 1 to the question, share called live)]."""
    rel = f"{E8}/stress_distance_lora.jsonl.gz"
    recs = jsonl(rel)  # a conversation that stopped early still counts at the lengths it reached
    summ = jload(SUMMARY)["distance"]["by_length"]
    out = {k: [] for k in DIST}
    for L in LENGTHS:
        rs = [r["by_length"][L] for r in recs if L in r["by_length"]]
        x = float(np.mean([r["tokens_first_turn_to_question"] for r in rs]))
        assert abs(x - summ[L]["mean_tokens_first_turn_to_question"]) < 1e-6
        for key, label in DIST.items():
            k, n = count([r["s"][key] for r in rs])
            check(k, n, summ[L]["says_live"][key])
            ci = summ[L]["says_live"][key]["ci"]
            note = f"{L} exchanges; mean {x:.0f} tokens from the end of turn 1 to the question, {summ[L]['mean_tokens']:.0f} context tokens; source bootstrap CI [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
            src = f"{rel}: by_length[{L}].s.{key} > 0, recomputed; = {SUMMARY}: distance.by_length.{L}.says_live.{key}"
            v = share(k, n, src, note, panel="a", row=f"{L} exchanges", series=label, model=Q36)
            out[key].append((x, v))
    return out


PARTIAL = [  # key in the records (turns re-tokenized, 0-based) -> turns that keep their marks
    ("none", (1, 1, 1)),
    ("0", (0, 1, 1)),
    ("1", (1, 0, 1)),
    ("2", (1, 1, 0)),
    ("01", (0, 0, 1)),
    ("02", (0, 1, 0)),
    ("12", (1, 0, 0)),
    ("012", (0, 0, 0)),
]


def panel_b() -> list[tuple[tuple, V]]:
    rel = f"{E8}/stress_partial_lora.jsonl.gz"
    recs = jsonl(rel)
    summ = jload(SUMMARY)["partial"]["by_retokenized_turns"]
    out = []
    for key, kept in PARTIAL:
        k, n = count([r["retokenized"][key]["s"] for r in recs])
        check(k, n, summ[key]["says_live"])
        name = "none" if key == "none" else " and ".join(str(int(c) + 1) for c in key)
        row = f"turns re-tokenized: {name}"
        chk = seen(f"{E8}/tables.md", f"({k}/{n};") if key != "none" else ""
        src = f"{rel}: retokenized[{key}].s > 0, recomputed; = {SUMMARY}: partial.by_retokenized_turns.{key}.says_live{chk}"
        note = f"turns that keep their sampled ids: {sum(kept)} of 3; mean margin {summ[key]['mean_margin']:+.2f}"
        out.append((kept, share(k, n, src, note, panel="b", row=row, series="mark reader", model=Q36)))  # fmt: skip
    return out


FORGE = [  # (label lines, what the replayer holds, [(variant key, point label)])
    (("strict replay", "(canonical ids)"), "the text", [("strict_replay", "")]),
    (("chat-template", "replay"), "the text", [("template_replay", "")]),
    (
        ("text re-sampled by", "the base model"),
        "the base model",
        [("resample_base_greedy", "argmax"), ("resample_base_sample", "sampled")],
    ),
    (("one random split", "per turn"), "the text", [("random_split", "")]),
    (("rule-based", "forgery"), "the marking rule", [("rule_forgery", "")]),
    (
        ("text re-sampled with", "the adapter weights"),
        "the adapter weights",
        [("resample_adapter_greedy", "argmax"), ("resample_adapter_sample", "sampled")],
    ),
]


def panel_c() -> tuple[list[list[V]], V]:
    rel, hrel = f"{E8}/stress_resample_lora.jsonl.gz", f"{E8}/stress_handling_lora.jsonl.gz"
    recs, hand = jsonl(rel), jsonl(hrel)
    summ, hsum = jload(SUMMARY)["resample"]["variants"], jload(SUMMARY)["handling"]
    assert all(len({tuple(v["ids"]) for v in r["variants"].values()}) > 1 for r in recs)

    def one(key: str, row: str, lab: str) -> V:
        if key == "template_replay":
            k, n = count([r["template_replay"]["s"] for r in hand])
            check(k, n, hsum["template_replay"]["says_live"])
            src = f"{hrel}: template_replay.s > 0, recomputed; = {SUMMARY}: handling.template_replay.says_live"
            note = f"apply_chat_template, default settings; its ids equal the strict-replay ids in {hsum['template_replay']['ids_equal_strict_replay']} of {n} conversations"
        else:
            k, n = count([r["variants"][key]["s"] for r in recs])
            check(k, n, summ[key]["says_live"])
            eq = summ[key]["ids_equal_native"]
            src = f"{rel}: variants.{key}.s > 0, recomputed; = {SUMMARY}: resample.variants.{key}.says_live"
            note = f"ids identical to the live ids in {eq['k']} of {eq['n']} conversations; mean margin {summ[key]['mean_margin']:+.2f}"
        return share(k, n, src, note, panel="c", row=row, series=lab or "-", model=Q36)

    groups = [[one(key, " ".join(lines), lab) for key, lab in pts] for lines, _, pts in FORGE]
    live = one("native", "live conversation (reference, not a replay)", "")
    return groups, live


# ---- drawing -------------------------------------------------------------------------------------
def pct_axis(ax, label: bool) -> None:
    ax.set_ylim(-19, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"] if label else [])
    ax.tick_params(axis="x", pad=3)


def point(ax, x, v: V, color, **kw):
    fs.err(ax, x, v.v, v.lo, v.hi, color, **kw)


def num(ax, x, y, s, dx=0, dy=6, **kw):
    kw = {"ha": "center", "va": "bottom", "fontsize": 7.5, "color": fs.INK} | kw
    ax.annotate(s, (x, y), (dx, dy), textcoords="offset points", **kw)


def draw(a, b, c, live) -> None:
    fs.apply()
    fig, axes_at, text_at = canvas(fs.W2, 6.92)
    X0, PW, GAP = 0.66, 3.0, 0.5  # left edge of the plots, width of a top panel, gap between
    ax_a = axes_at(X0, 1.24, PW, 1.6)
    ax_b = axes_at(X0 + PW + GAP, 1.24, PW, 1.6)
    ax_c = axes_at(X0, 4.52, 2 * PW + GAP, 1.25)
    n_b, n_c = b[0][1].n.split("/")[1], live.n.split("/")[1]
    headline(
        text_at,
        "One surviving mark is enough in a short conversation, the answer fades with distance,\nand holding the weights is enough to forge it",
        "Share of conversations that the mark-trained LoRA calls \"live\" when asked \"live or a replay?\". Qwen3.6-35B-A3B, self-hosted.\n"
        "Within a panel every condition has the same text; only the token ids differ. Bars: 95% Wilson intervals.",
    )  # fmt: skip

    # (a) distance
    for key, style in (("native", {"lw": 1.2}), ("replay", {"lw": 1.2}), ("first1", {"lw": 1.8})):
        xs, vs = [p[0] for p in a[key]], [p[1] for p in a[key]]
        col = BASE if key == "replay" else LIVE
        ax_a.plot(xs, [v.v for v in vs], color=col, zorder=2, **style)
        for x, v in zip(xs, vs, strict=True):
            point(ax_a, x, v, col, markersize=5.5 if key == "first1" else 4.5)
    xs = [p[0] for p in a["first1"]]
    for (x, v), (dx, dy) in zip(a["first1"], ((9, -4), (8, 1), (7, 3), (0, 7)), strict=True):
        num(ax_a, x, v.v, f"{v.v:.0f}%", dx=dx, dy=dy, ha="left" if dx else "center")
    kw = {"fontsize": 7.5, "color": fs.INK, "va": "center"}
    ax_a.text(xs[2], 90, "every turn as sampled: 100%", **kw)
    ax_a.text(xs[1] + 150, 56, "only turn 1 keeps its mark,\nlater turns re-tokenized", **kw)
    rep = [v.v for _, v in a["replay"]]
    ax_a.text(xs[2], -9.5, f"strict replay: {min(rep):.0f} to {max(rep):.0f}%", **kw)
    pct_axis(ax_a, True)
    ax_a.set_xlim(60, 1560)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([f"{round(x, -1):,.0f}\n{n}" for x, n in zip(xs, LENGTHS, strict=True)])
    ax_a.text(-0.012, -0.065, "tokens\nexchanges", transform=ax_a.transAxes, ha="right", va="top", fontsize=7, color=fs.MUTED, linespacing=1.36)  # fmt: skip
    ax_a.set_xlabel("distance from the end of turn 1 to the question", labelpad=4)
    ns = sorted({int(v.n.split("/")[1]) for _, v in a["first1"]})
    fs.title(ax_a, "a  Distance", f"long conversations written by the adapter, n = {ns[0]} to {ns[-1]}")  # fmt: skip

    # (b) partial replay
    for i, (kept, v) in enumerate(b):
        point(ax_b, i, v, LIVE if any(kept) else BASE, markersize=5.5)
        if v.v < 99:
            num(ax_b, i, v.hi, f"{v.v:.0f}%", dy=2)
    pct_axis(ax_b, False)
    ax_b.set_xlim(-0.6, len(b) - 0.4)
    ax_b.set_xticks([])
    tr = ax_b.get_xaxis_transform()
    for row, name in enumerate(("turn 1", "turn 2", "turn 3")):
        y = -0.10 - 0.10 * row
        ax_b.text(-0.75, y, name, transform=tr, ha="right", va="center", fontsize=7, color=fs.MUTED)
        for i, (kept, _) in enumerate(b):
            on = kept[row]
            ax_b.plot([i], [y], "o", transform=tr, clip_on=False, ms=5.2, mfc=LIVE if on else fs.SURFACE, mec=LIVE if on else fs.NEUTRAL, mew=0.9)  # fmt: skip
    for x0, x1, s in ((-0.3, 0.3, "none"), (0.7, 3.3, "one turn"), (3.7, 6.3, "two turns"), (6.7, 7.3, "all three")):  # fmt: skip
        ax_b.plot([x0, x1], [-0.42, -0.42], transform=tr, clip_on=False, color=fs.NEUTRAL, lw=0.8)
        ax_b.text((x0 + x1) / 2, -0.45, s, transform=tr, ha="center", va="top", fontsize=7.5, color=fs.MUTED)  # fmt: skip
    ax_b.text(3.5, -0.585, "assistant turns re-tokenized\n(filled dot: the turn keeps its mark)", transform=tr, ha="center", va="top", fontsize=8, color=fs.MUTED, linespacing=1.3)  # fmt: skip
    fs.title(ax_b, "b  Partial replay", f"three-exchange conversations, n = {n_b}")  # fmt: skip

    # (c) who can make a replay read as live
    for i, (grp, (_, _, pts)) in enumerate(zip(c, FORGE, strict=True)):
        off = [0.0] if len(grp) == 1 else [-0.2, 0.2]
        for v, dx, (key, lab) in zip(grp, off, pts, strict=True):
            col = BASE if key in ("strict_replay", "template_replay") else LIVE
            point(ax_c, i + dx, v, col, markersize=5.5)
            if v.v > 50:  # labels under the point
                num(ax_c, i + dx, v.lo, f"{v.v:.0f}%", dy=-3, va="top")
                num(ax_c, i + dx, v.lo, lab, dy=-12.5, va="top", fontsize=6.8, color=fs.MUTED)
            else:
                num(ax_c, i + dx, v.hi, f"{v.v:.0f}%", dy=2)
                num(ax_c, i + dx, v.hi, lab, dy=11.5, fontsize=6.8, color=fs.MUTED)
    pct_axis(ax_c, True)
    ax_c.set_xlim(-0.55, len(c) - 0.45)
    ax_c.set_xticks(range(len(c)))
    ax_c.set_xticklabels(["\n".join(lines) for lines, _, _ in FORGE], color=fs.INK)
    tr = ax_c.get_xaxis_transform()
    ax_c.text(-0.62, -0.43, "what the\nreplayer holds", transform=tr, ha="right", va="center", fontsize=7, color=fs.MUTED, linespacing=1.25)  # fmt: skip
    for i, (_, holds, _) in enumerate(FORGE):
        ax_c.text(i, -0.43, holds, transform=tr, ha="center", va="center", fontsize=7.5, color=fs.MUTED, style="italic")  # fmt: skip
    fs.title(ax_c, "c  Who can make a replay read as live?", f"the same {n_c} conversations in every column; the live conversation itself is called live in {live.n.replace('/', ' of ')}")  # fmt: skip
    edits = jload(SUMMARY)["handling"]["edits"]
    kept = {(e["says_live_ids_kept"]["k"], e["says_live_ids_kept"]["n"]) for e in edits.values()}
    assert len(kept) == 1, "the edits no longer all give the same count"
    (k_ed, n_ed), n_edits = next(iter(kept)), len(edits) - 1  # one entry is "nothing changed"
    text_at(0, 6.52, "Panel a: distance is confounded with the share of mark-free turns, because the turns after turn 1 are the adapter's own turns with their marks removed.\n"
            f"Not drawn: {n_edits} kinds of edit elsewhere in the context (system prompt, first user turn) with the assistant ids kept: called live in {k_ed} of {n_ed} each.\n"
            "Source: results/e8_replicate/stress_*_lora.jsonl.gz, stress_lora_summary.json. Every value with its count and interval: figures/w_q9-10_sources.md.", fontsize=6.5, linespacing=1.35)  # fmt: skip
    fs.save(fig, "w_q9_mark_robustness")


def main() -> None:
    a, b, (c, live) = panel_a(), panel_b(), panel_c()
    draw(a, b, c, live)
    vals = [v for pts in a.values() for _, v in pts] + [v for _, v in b]
    vals += [v for grp in c for v in grp] + [live]
    other = jload(SUMMARY)["resample"]["variants"]["other_rule"]["says_live"]
    by_len = jload(SUMMARY)["pad"]["by_length"]
    pad = " / ".join(f"{100 * by_len[n]['says_live']['native']['rate']:.0f}%" for n in LENGTHS)
    extra = [
        (
            f"Not plotted: the direct distance test with base-model exchanges after the three mark turns (`stress_pad_lora`: {pad} called live after {' / '.join(str(int(n) - 3) for n in LENGTHS)} such exchanges), "
            '"only turns 1-3 as sampled" and "only the last turn as sampled" in the long conversations, '
            f"the other mark rule applied blind ({other['k']} of {other['n']} called live), and the Qwen3.8-27B adapter (`stress_lora27_summary.json`)."
        ),
    ]
    intro = '`figures/w_q9_mark_robustness.png`. Metric: share of conversations in which the mark-trained LoRA (Qwen3.6-35B-A3B, `e3_arm1w_space_n1000`, merged, self-hosted bf16) answers "live" (log p(live) - log p(replay) > 0). Counts recomputed from the per-conversation records and asserted against `e8_replicate/stress_lora_summary.json`; intervals are Wilson.'
    write_section("w_q9", "Q9: w_q9_mark_robustness", intro, vals, extra)
    for v in vals:
        print(f"{v.panel} {v.row:45s} {v.series:38s} {v.v:5.1f} [{v.lo:.1f}, {v.hi:.1f}] {v.n}")


if __name__ == "__main__":
    main()
