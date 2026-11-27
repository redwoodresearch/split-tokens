"""Blog fig12: effect of canonical re-tokenization, and what forcing it during generation costs.

Panel (a): three readers with the live token ids kept (coloured; filled = Qwen3.6-35B-A3B,
open = Qwen3.8-27B where the same reader exists) and after canonical re-tokenization of the
context (grey crosses): the best detector of natural quirks (E6), the mark reader (E3, the
1,000-conversation adapters) and the 8-bit hidden-bit readout (E3). Panel (b): change in
exact-match accuracy on letter-game samples whose free output was not canonical, when
canonical tokens are forced during generation; pooled over the four model x thinking cells of
results/e7_resample/canon/ (the per-cell values, which reproduce stats.json, are the pale
diamonds).

Panel (b) decodes the committed token ids with the locally cached Qwen tokenizer (no network,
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
MODES = {"mask": "Hard mask", "retok": "Re-tokenize as you go"}
END, EOS, THINK_END = 248046, 248044, 248069  # token ids, as in e7_report.answer_text
PALE = bs.tint(bs.TOKENIZER, 0.6)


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
    """(row label, colour, Qwen3.6 with live ids, Qwen3.8 with live ids or None, after)."""
    mark = lambda run: B.pct(L.mark_bal("e3", run))
    same = L.Est(50.0, None, None, None, "identical ids give identical outputs", "by construction")
    bits = "arm2_space_k8_n6000"
    conv = lambda run: L.e6_conv(run)["acc"]
    return [
        (
            "Natural-quirk detector",
            bs.DETECTOR,
            conv("q36_mixc_from_canon800"),
            conv("q38_mixc_from_canon200"),
            same,
        ),
        (
            "Mark reader",
            bs.MARK,
            mark("arm1w_space_n1000"),
            mark("arm1w_space_n1000_Qwen3.8-27B"),
            same,
        ),
        (
            "Hidden bits (8)",
            bs.MARK,
            L.hidden_bits(bits, "e2e_read_native"),
            None,
            L.hidden_bits(bits, "e2e_read_replay"),
        ),
    ]


def main():
    bs.apply()
    rd, cost = readers(), forced_canonical()
    null = L.read_json("e2_detector/metrics.json")["q36"]["overview"]["_null"]
    assert null["pairs"] == null["bit_identical"]  # identical ids -> bit-identical scores
    fig, (ax, bx) = bs.figure(bs.W2, 2.5, ncols=2, width_ratios=[1.15, 1])

    ys = B.rows(ax, [r[0] for r in rd])
    for y, (_, color, e36, e38, after) in zip(ys, rd, strict=True):
        B.est(ax, y, after, bs.UNTRAINED, marker="x", ms=4.0)
        B.est(ax, y - B.DODGE, e36, color)
        if e38 is not None:
            B.est(ax, y + B.DODGE, e38, color, hollow=True)
    bs.break_axis(ax, "x", start=50, stop=100, step=10)
    chance = bs.chance(ax, 50, axis="x")
    ax.set_xlabel("Accuracy (%)")
    bs.grid(ax)
    bs.panel(ax, "a", "Detection")

    ys = B.rows(bx, list(MODES.values()))
    for y, mode in zip(ys, MODES, strict=True):
        est, cells = cost[mode]
        for name, v, _ in cells:  # single cells just below the estimate, filled / open by model
            mfc = bs.SURFACE if name.startswith("Qwen3.8") else PALE
            bx.plot(v, y + B.DODGE, ls="none", marker="D", ms=3.0, mfc=mfc, mec=PALE, zorder=2)
        B.est(bx, y - B.DODGE / 2, est, bs.TOKENIZER, marker="D", ms=3.6)
    bx.axvline(0, color=bs.INK, lw=0.6, zorder=1.5)
    bx.set_xlim(-32, 8)
    bx.set_xticks(range(-30, 1, 10))
    bx.set_xlabel(r"$\Delta$ accuracy (points)")
    bs.grid(bx)
    bs.panel(bx, "b", "Task accuracy")

    handles = [
        *B.models(),
        bs.handle(bs.UNTRAINED, "x", "After re-tokenization", ms=4.0),
        chance,
        bs.handle(bs.TOKENIZER, "D", "Pooled over four cells", ms=3.6),
        bs.handle(PALE, "D", "Single cell", ms=3.0),
    ]
    bs.legend(fig, handles, loc="outside lower center", ncol=3)
    bs.title(fig, "Effect of canonical re-tokenization")
    print(bs.save(fig, NAME))
    for label, _, e36, e38, after in rd:
        s38 = "-" if e38 is None else f"{e38.v:5.1f} {e38.ci()} n={e38.n}"
        print(f"  a {label:24s} Qwen3.6 {e36.v:5.1f} {e36.ci()} n={e36.n}; Qwen3.8 {s38}; after {after.v:5.1f} {after.ci()}")  # fmt: skip
    rerun = B.mark_selfhosted_pooled()  # quoted in the caption, not drawn
    print(f"  a mark reader, self-hosted re-runs pooled: {rerun.v:.1f} {rerun.ci()}  n={rerun.n}")
    for mode, (est, cells) in cost.items():
        print(f"  b {MODES[mode]:22s} {est.v:+6.2f} {est.ci(2)}  n={est.n}  ({est.note})")
        for c in cells:
            print(f"      {c[0]:32s} {c[1]:+6.1f}  n={c[2]}")


if __name__ == "__main__":
    main()
