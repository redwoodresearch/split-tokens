"""Blog fig12: effect of canonical re-tokenization, and what forcing it during generation costs.

One model (Qwen3.6-35B-A3B), one marker shape. Panel (a): five detectors with the live token ids
kept (coloured: vermilion = the best detector of natural quirks, E6; the four watermark colours =
the watermark-trained models, 1,000 training conversations, seed 0) and after canonical
re-tokenization of the context (grey), where live and replay have identical ids. Panel (b): change in exact-match accuracy
on letter-game samples whose free output was not canonical, when canonical tokens are forced
during generation; pooled over the model's two cells of results/e7_resample/canon/ (thinking off
and on; each cell is asserted against stats.json).

Watermark rows: <results>/limits/stats.json, `<scheme>.retok` (results/e22_final for the reported
models, see blog_wm_common; the earlier models only: the detached space from E3 until its run is
complete). Draws the schemes that are there and writes the figure's section of
figures/blog/captions_b.md.
Panel (b) decodes the committed token ids with the locally cached Qwen tokenizer (no network,
no model): correctness is recomputed per sample exactly as experiments/e7_report.py does.

    uv run experiments/figs/blog_fig12.py   -> figures/blog/fig12_retokenize.{png,svg,pdf}
"""

import json

import blog_b_common as B
import blog_wm_common as W
import numpy as np
from blog_b_common import L, bs

NAME = "fig12_retokenize"
CELLS = [("q36", t) for t in ("off", "on")]
SLUG = {"q36": "Qwen3.6-35B-A3B"}
MODES = {"mask": "Hard mask", "retok": "Re-tokenize as you go"}
END, EOS, THINK_END = 248046, 248044, 248069  # token ids, as in e7_report.answer_text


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
        src = "pooled here from e7_resample/canon/*_{free," + mode + "}.jsonl.gz, 2 cells"
        est = L.Est(v, lo, hi, len(pid), src, f"cluster bootstrap over {len(set(pid))} prompts")
        out[mode] = (est, cells)
    return out


def space():
    """Detached space: (accuracy with the live ids kept, after re-tokenization of the context)."""
    return B.pct(L.mark_bal("e3", "arm1w_space_n1000")), SAME


def e20(scheme):
    """One watermark from limits/stats.json (the 1,000-conversation adapter, seed 0, three
    exchanges): accuracy with live ids, and with the context re-tokenized; the identical-ids
    control (the same replay ids scored twice) must be bit-identical."""
    R = ((W.e20("limits") or {}).get(scheme) or {}).get("retok")
    if (
        not R or R["live_ids_kept"]["n"] < 250
    ):  # the re-tokenization test of the scheme is not finished
        return None
    c = R["identical_ids_control"]
    assert c["pairs"] == c["bit_identical"] and c["verdict_flips"] == 0, (scheme, c)
    est = lambda e: L.Est(e["bal_acc"], e["lo"], e["hi"], e["n"], f"{W.SRC}/limits/stats.json {scheme}.retok", f"{c['bit_identical']} of {c['pairs']} identical-id pairs scored bit-identically")  # fmt: skip
    after = est(R["after_retokenization"])
    assert after.v == 50.0, (scheme, after)
    return est(R["live_ids_kept"]), SAME


def placeholder(scheme):
    v = float(W.rng(scheme, "retok").uniform(88, 99.5))
    return L.Est(v, v - 2, min(v + 2, 100), 200, "SYNTHETIC", "placeholder"), SAME


SAME = L.Est(50.0, None, None, None, "identical ids give identical outputs", "by construction")


def main():
    bs.apply()
    data, fake = W.gather({s: e20(s) or (space() if s == "space" and not W.FINAL else None) for s in W.SCHEMES}, placeholder)  # fmt: skip
    det = L.e6_conv("q36_mixc_from_canon800")["acc"]
    rd = [("Natural-quirk detector", bs.DETECTOR, det, SAME)]
    rd += [(W.NAME[s], W.COLOR[s], *d) for s, d in data.items()]
    cost = forced_canonical()
    null = L.read_json("e2_detector/metrics.json")["q36"]["overview"]["_null"]
    assert null["pairs"] == null["bit_identical"]  # identical ids -> bit-identical scores
    fig, (ax, bx) = bs.figure(bs.W2, 2.5, ncols=2, width_ratios=[1.15, 1])

    ys = B.rows(ax, [r[0] for r in rd])
    for y, (_, color, live, after) in zip(ys, rd, strict=True):
        B.est(ax, y, after, bs.UNTRAINED, marker="o")
        B.est(ax, y, live, color, marker="o")
    bs.break_axis(ax, "x", start=50, stop=100, step=10)
    bs.chance(ax, 50, axis="x")
    ax.set_xlabel("Replay detection accuracy (%)")
    bs.grid(ax)
    bs.panel(ax, "a", "Detectors")
    bs.legend(fig, [bs.handle(bs.UNTRAINED, "o", "After re-tokenization")], loc="outside lower center")  # fmt: skip

    ys = B.rows(bx, list(MODES.values()))
    for y, mode in zip(ys, MODES, strict=True):
        B.est(bx, y, cost[mode][0], bs.TOKENIZER, marker="o")
    bx.axvline(0, color=bs.INK, lw=0.6, zorder=1.5)
    bx.set_xlim(-32, 8)
    bx.set_xticks(range(-30, 1, 10))
    bx.set_xlabel(r"$\Delta$ accuracy (points)")
    bs.grid(bx)
    bs.panel(bx, "b", "Task accuracy")

    bs.title(fig, "Effect of canonical re-tokenization")
    final = W.complete(data, fake)
    W.save(fig, NAME, final)
    for label, _, live, after in rd:
        flag = " (SYNTHETIC)" if live.src == "SYNTHETIC" else ""
        print(f"  a {label:24s}{flag} {live.v:5.1f} {live.ci()} n={live.n}; after {after.v:5.1f} {after.ci()}")  # fmt: skip
    bits = "arm2_space_k8_n6000"  # cut from the figure, kept in the Values table
    hb = L.hidden_bits(bits, "e2e_read_native"), L.hidden_bits(bits, "e2e_read_replay")
    print(
        f"  not drawn: hidden bits (8) {hb[0].v:.1f} {hb[0].ci()}; after {hb[1].v:.1f} {hb[1].ci()}"
    )
    rerun = B.mark_selfhosted_pooled()  # quoted in the caption, not drawn
    print(
        f"  not drawn: detached-space reader, self-hosted re-runs pooled: {rerun.v:.1f} {rerun.ci()}  n={rerun.n}"
    )
    for mode, (est, cells) in cost.items():
        print(f"  b {MODES[mode]:22s} {est.v:+6.2f} {est.ci(2)}  n={est.n}  ({est.note})")
        for c in cells:
            print(f"      {c[0]:32s} {c[1]:+6.1f}  n={c[2]}")
    if W.FINAL and data:
        W.caption("captions_b.md", NAME, caption_md(rd, data, cost, null, hb, rerun), final)


def caption_md(rd, data, cost, null, hb, rerun) -> str:
    """The figure's section of captions_b.md, every number taken from what is drawn."""
    det = rd[0][2]
    mask, retok = cost["mask"], cost["retok"]
    wm = [d[0].v for d in data.values()]
    ns = sorted({d[0].n for d in data.values()})
    prompts = mask[0].note.split("over ")[-1]
    title = "Effect of canonical re-tokenization"
    legend = (
        'After re-tokenization (grey circle). Panel names: "(a) Detectors", "(b) Task accuracy"; x of (a): "Replay detection accuracy (%)". '
        "The coloured circles (live token ids kept) are named by their rows: vermilion = natural-quirk detector, the four watermark colours. "
        "Chance is labelled on the x-axis of (a). Panel b: one series, black circles, no legend entry."
    )
    design = [
        "Key point: re-tokenizing the context erases every signal, wherever the watermark is placed, and doing it while generating costs nothing measurable unless it is done with a hard token mask.",
        "Chart: (a) one row per detector, coloured circle with the live ids kept and a grey circle after re-tokenization, accuracy axis broken below chance; (b) the change in task accuracy for the two ways of forcing canonical tokens.",
        "Rows of (a): the natural-quirk detector and the four watermarks. Panel (b) is unchanged.",
        'Beauty: colour only on the "live ids" side, with the meaning it has everywhere else; every "after" is the same grey circle on the chance line.',
        "Text still cut: all on-plot labels and numbers; the zero of (b) is a plain axis line.",
    ]
    caption = (
        "Qwen3.6-35B. **(a)** Accuracy at telling a live context from its replay with the live token ids kept (coloured) and after the context "
        f"was re-tokenized canonically (grey): the best detector of natural quirks (vermilion; {det.n:,} conversations) and four "
        f"watermark-trained models (1,000 training conversations; {W.span(ns, 0)} six-message conversations each). Bars are 95% bootstrap "
        "intervals; the dashed line is chance. The grey points are exactly 50 because two re-tokenized contexts have identical ids. **(b)** "
        "Change in exact-match accuracy when canonical tokens were forced during generation, on letter-game samples whose free output was not "
        f"canonical, against the free sample with the same prompt and seed ({mask[0].n} samples of {prompts}; 95% cluster-bootstrap "
        f"intervals). Re-tokenizing erased every signal ({det.v:.1f} for the natural-quirk detector and {W.span(wm)} for the four watermarks "
        f"all fell to 50); forcing it while generating cost {abs(mask[0].v):.0f} points with a hard token mask and nothing clearly measurable "
        "when the text was re-tokenized as written."
    )
    cut = (
        "(E22, 1 Dec 2026) the three word-breaking watermarks and the earlier models (92.7, 90.3, 87.0; detached space 99.3), frozen in "
        '`figures/blog_stage1/fig12_retokenize.png`. Unchanged: the row "Hidden bits (8)", Qwen3.8-27B, the tokenizer-check row, the 1- '
        "and 4-bit rows, per-cell axes (`figures/w_q10_defences.png`, `figures/w_q9-10_sources.md`)."
    )
    rows = [[label, f"{live.v:.1f}", live.ci(), f"{live.n:,}", "50 exactly" if i == 0 else f"50.0 ({live.note})", live.src.replace("`", "'") if i == 0 else f"`{live.src}`"] for i, (label, _, live, _after) in enumerate(rd)]  # fmt: skip
    cells = lambda m: "; ".join(
        f"{c[0].split(', ')[-1]} {c[1]:+.1f} (n = {c[2]})" for c in cost[m][1]
    )
    values = (
        "\n\n"
        + W.table(
            [
                "row of (a)",
                "live ids kept",
                "95% interval",
                "n",
                "after re-tokenization",
                "source (under `results/`)",
            ],
            rows,
        )
        + "\n\n"
        "- The watermark rows: `retok.live_ids_kept.bal_acc` (balanced accuracy at threshold 0 on the live three-exchange conversation and "
        "its strict replay; bootstrap over conversations, 2,000 resamples) and `retok.after_retokenization` (both contexts re-tokenized: "
        "identical ids); `retok.identical_ids_control` scores the same replay ids twice in two independent Tinker requests (asserted in the "
        "script: every pair bit-identical, no verdict flips). Detector = the watermark-trained model of training seed 0, conversations "
        "sampled at temperature 1.0.\n"
        f"- Natural-quirk detector after re-tokenization: 50 by construction ({null['bit_identical']:,} of {null['pairs']:,} identical-id "
        "pairs of the E2 detectors scored bit-identically, `e2_detector/metrics.json` q36.overview._null, asserted in the script).\n"
        f"- b, Hard mask: {mask[0].v:+.1f} {mask[0].ci()}, {mask[0].n} samples of {prompts}. Cells: {cells('mask')}.\n"
        f"- b, Re-tokenize as you go: {retok[0].v:+.1f} {retok[0].ci()}, same samples. Cells: {cells('retok')}.\n"
        "- How panel b was computed: `blog_fig12.py` reads the per-sample records "
        "`e7_resample/canon/Qwen3.6-35B-A3B_think-{off,on}_{free,mask,retok}.jsonl.gz`, decodes the committed token ids with the locally "
        "cached Qwen tokenizer (no model, no network), scores exact match against `data/e7_canon_prompts.jsonl` with the rule of "
        "`experiments/e7_report.py`, keeps checkable letter-game samples the constraint changed, and takes correct(constrained) - "
        "correct(free twin). Each cell's n, difference and lost / gained counts are asserted equal to `e7_resample/stats.json`.\n"
        f"- Not drawn, from the earlier experiments: hidden bits (8) {hb[0].v:.1f} {hb[0].ci()} -> {hb[1].v:.1f} {hb[1].ci()} after "
        f"re-tokenization; the earlier detached-space model re-run on self-hosted GPUs, pooled, {rerun.v:.1f} {rerun.ci()} (n = {rerun.n})."
    )
    return W.section(
        NAME, "experiments/figs/blog_fig12.py", "W2", title, legend, design, caption, cut, values
    )


if __name__ == "__main__":
    main()
