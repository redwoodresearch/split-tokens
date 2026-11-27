"""Blog fig12: re-tokenizing erases every signal; what forcing canonical tokens costs.

Panel a: three readers with the live token ids kept and after canonical re-tokenization of
the context (Qwen3.6-35B-A3B): the best detector of natural quirks (E6), the mark reader
(E3, the 1,000-conversation adapter and run that fig09 plots) and the 8-bit hidden-bit readout (E3).
Panel b: change in exact-match accuracy on letter-game samples whose free output was not
canonical, when canonical tokens are forced during generation; pooled over the four
model x thinking cells of results/e7_resample/canon/ (the per-cell values, which reproduce
stats.json, are the faint dots).

Panel b decodes the committed token ids with the locally cached Qwen tokenizer (no network,
no model): correctness is recomputed per sample exactly as experiments/e7_report.py does.

    uv run experiments/figs/blog_fig12.py   -> figures/blog/fig12_retokenize.{png,svg,pdf}
"""

import json

import blog_b_common as B
import numpy as np
from blog_b_common import L, bs

NAME = "fig12_retokenize"
CELLS = [(m, t) for m in ("q38", "q36") for t in ("off", "on")]
SLUG = {"q38": "Qwen3.8-27B", "q36": "Qwen3.6-35B-A3B"}
MODES = {"mask": "hard token mask", "retok": "re-tokenize as you go"}
END, EOS, THINK_END = 248046, 248044, 248069  # token ids, as in e7_report.answer_text
MINUS = "\N{MINUS SIGN}"


def decoder():
    from splittok import retok
    from splittok.core import get_tokenizer

    table = retok.vocab(get_tokenizer("Qwen/Qwen3.8-27B")).bytes_of
    return lambda ids: b"".join(table[i] for i in ids).decode("utf-8", errors="replace")


def answer_text(decode, out, thinking: bool):
    """The final answer as text: after </think> if thinking, without the end-of-turn token."""
    ids = [t for t in out if t not in (END, EOS)]
    if thinking:
        if THINK_END not in ids:
            return None
        ids = ids[len(ids) - ids[::-1].index(THINK_END) :]
    return decode(ids)


def exact(truths, text) -> float:
    """Exact match after trimming quotes and full stops (strict score of e7_report.correct)."""
    if text is None:
        return 0.0
    return float(text.strip().strip("\"'`*.").strip().lower() in [t.lower() for t in truths])


def forced_canonical():
    """mode -> (pooled estimate, per-cell differences), percentage points. A sample counts when
    the constraint changed it (`same_as_free` false) and its prompt is a checkable letter game;
    its value is correct(constrained) - correct(free twin, same prompt and seed)."""
    decode = decoder()
    prompts = {}
    for line in (B.ROOT / "data" / "e7_canon_prompts.jsonl").read_text().splitlines():
        p = json.loads(line)
        prompts[p["pid"]] = p
    stats = L.read_json("e7_resample/stats.json")["C"]
    out = {}
    for mode in MODES:
        free_ok, mode_ok, pid, cells = [], [], [], []
        for model, thinking in CELLS:
            stem = f"e7_resample/canon/{SLUG[model]}_think-{thinking}"
            free = {r["key"]: r for r in L.read_jsonl(f"{stem}_free.jsonl.gz")}
            a, b, ids = [], [], []
            for r in L.read_jsonl(f"{stem}_{mode}.jsonl.gz"):
                p = prompts[r["pid"]]
                if r.get("same_as_free", False) or p["group"] != "letter_checkable":
                    continue
                on = thinking == "on"
                a.append(exact(p["truth"], answer_text(decode, free[r["key"]]["out"], on)))
                b.append(exact(p["truth"], answer_text(decode, r["out"], on)))
                ids.append(r["pid"])
            a, b = np.array(a), np.array(b)
            ref = stats[f"{model}|{thinking}"]["checkable letter games"][f"acted_{mode}"]
            assert len(a) == ref["n_checkable"] and abs((b - a).mean() - ref["diff"][0]) < 1e-12
            assert (int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())) == (ref["lost"], ref["gained"])  # fmt: skip
            L.printed("e7_resample/tables.md", "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in ref["diff"])))  # fmt: skip
            cells.append((f"{SLUG[model]}, thinking {thinking}", 100 * (b - a).mean(), len(a)))
            free_ok += list(a)
            mode_ok += list(b)
            pid += ids
        v, lo, hi = B.cluster_boot(
            lambda a, b: 100 * float(np.mean(b - a)), (free_ok, mode_ok), pid
        )
        src = "pooled here from e7_resample/canon/*_{free," + mode + "}.jsonl.gz, 4 cells"
        est = L.Est(v, lo, hi, len(pid), src, f"cluster bootstrap over {len(set(pid))} prompts")
        out[mode] = (est, cells)
    return out


def readers():
    """(row label, colour, live ids kept, after re-tokenization)."""
    mark = L.mark_bal("e3", "arm1w_space_n1000")  # the point fig09 plots at 1,000
    mark = L.Est(100 * mark.v, 100 * mark.lo, 100 * mark.hi, mark.n, mark.src)
    same = L.Est(50.0, None, None, None, "identical ids give identical outputs", "by construction")
    bits = "arm2_space_k8_n6000"
    return [
        (
            "detector of natural quirks",
            bs.DETECTOR,
            L.e6_conv("q36_mixc_from_canon800")["acc"],
            same,
        ),
        ("mark reader", bs.MARK, mark, same),
        (
            "hidden bits, 8 per reply",
            bs.MARK,
            L.hidden_bits(bits, "e2e_read_native"),
            L.hidden_bits(bits, "e2e_read_replay"),
        ),
    ]


def main():
    bs.apply()
    rd, cost = readers(), forced_canonical()
    null = L.read_json("e2_detector/metrics.json")["q36"]["overview"]["_null"]
    assert null["pairs"] == null["bit_identical"]  # identical ids -> bit-identical scores
    fig, (ax, bx) = bs.figure(2.7, ncols=2, width_ratios=[1.25, 1])

    ys = B.rows(ax, [r[0] for r in rd], (47, 101.5), top=1.0, bottom=1.25)
    for y, (_, color, live, after) in zip(ys, rd, strict=True):
        B.link(ax, y, after.v, live.v)
        B.est(ax, y, live, color)
        B.est(ax, y, after, bs.UNTRAINED, hollow=True)
    for y in (0, 1):
        bs.value(ax, rd[y][2].v, y, B.num(rd[y][2].v), dx=0, dy=7)
    bs.chance(ax, 50, axis="x")
    last = rd[-1]
    bs.label(ax, 50, 2, "re-tokenized", dx=5, dy=-13, ha="left")
    bs.label(ax, last[2].v, 2, "live ids kept", dx=-4, dy=-13, ha="left")
    ax.set_xticks(range(50, 101, 10))
    ax.set_xlabel("accuracy (%)")
    bs.panel(ax, "a", "Signal, before and after")

    ys = B.rows(bx, list(MODES.values()), (-31, 9), top=1.0, bottom=1.25)
    for y, mode in zip(ys, MODES, strict=True):
        est, cells = cost[mode]
        bx.plot([c[1] for c in cells], [y] * len(cells), ls="none", marker="o", ms=4.5, mfc="#c9ccd1", mec="none", zorder=2)  # fmt: skip
        B.est(bx, y, est, bs.INK)
        bs.value(bx, est.v, y, f"{est.v:+.1f}".replace("-", MINUS), dx=-1, dy=7, ha="right")
    bs.chance(bx, 0, "no change", axis="x")
    bx.set_xticks(range(-30, 1, 10), [f"{MINUS}{-x}" if x else "0" for x in range(-30, 1, 10)])
    bx.set_xlabel("change in task accuracy (points)")
    bs.panel(bx, "b", "Cost while generating")

    bs.title(fig, "Re-tokenizing erases every signal; only a hard mask costs accuracy")
    print(bs.save(fig, NAME))
    for label, _, live, after in rd:
        print(
            f"  a {label:28s} {live.v:5.1f} {live.ci()} -> {after.v:5.1f} {after.ci()}  n={live.n}"
        )
    rerun = B.mark_selfhosted_pooled()  # quoted in the caption, not drawn
    print(f"  a mark reader, self-hosted re-runs pooled: {rerun.v:.1f} {rerun.ci()}  n={rerun.n}")
    for mode, (est, cells) in cost.items():
        print(f"  b {MODES[mode]:22s} {est.v:+6.2f} {est.ci(2)}  n={est.n}  ({est.note})")
        for c in cells:
            print(f"      {c[0]:32s} {c[1]:+6.1f}  n={c[2]}")


if __name__ == "__main__":
    main()
