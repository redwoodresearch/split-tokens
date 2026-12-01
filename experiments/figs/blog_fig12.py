"""Blog fig12: effect of canonical re-tokenization, and what forcing it during generation costs.

One model (Qwen3.6-35B-A3B), one marker shape. Panel (a): five detectors with the live token ids
kept (coloured: vermilion = the best detector of natural quirks, E6; the four watermark colours =
the adapters trained on 1,000 conversations, seed 0) and after canonical re-tokenization of the
context (grey), where live and replay have identical ids. Panel (b): change in exact-match accuracy
on letter-game samples whose free output was not canonical, when canonical tokens are forced
during generation; pooled over the model's two cells of results/e7_resample/canon/ (thinking off
and on; each cell is asserted against stats.json).

Watermark rows: results/e20_watermarks/limits/stats.json (`<scheme>.retok`; the detached space
from E3 as before until its E20 run is complete). Draws the schemes that are complete; see
blog_wm_common.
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
    if not R or R["live_ids_kept"]["n"] < 250:  # the re-tokenization test of the scheme is not finished
        return None
    c = R["identical_ids_control"]
    assert c["pairs"] == c["bit_identical"] and c["verdict_flips"] == 0, (scheme, c)
    est = lambda e: L.Est(e["bal_acc"], e["lo"], e["hi"], e["n"], "e20_watermarks/limits/stats.json", "bootstrap over conversations")  # fmt: skip
    after = est(R["after_retokenization"])
    assert after.v == 50.0, (scheme, after)
    return est(R["live_ids_kept"]), SAME


def placeholder(scheme):
    v = float(W.rng(scheme, "retok").uniform(88, 99.5))
    return L.Est(v, v - 2, min(v + 2, 100), 200, "SYNTHETIC", "placeholder"), SAME


SAME = L.Est(50.0, None, None, None, "identical ids give identical outputs", "by construction")


def main():
    bs.apply()
    data, fake = W.gather({s: e20(s) or (space() if s == "space" else None) for s in W.SCHEMES}, placeholder)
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
    bs.panel(ax, "a", "Live ids kept or not")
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
    W.save(fig, NAME, W.complete(data, fake))
    for label, _, live, after in rd:
        flag = " (SYNTHETIC)" if live.src == "SYNTHETIC" else ""
        print(f"  a {label:24s}{flag} {live.v:5.1f} {live.ci()} n={live.n}; after {after.v:5.1f} {after.ci()}")  # fmt: skip
    bits = "arm2_space_k8_n6000"  # cut from the figure, kept in the Values table
    hb = L.hidden_bits(bits, "e2e_read_native"), L.hidden_bits(bits, "e2e_read_replay")
    print(f"  not drawn: hidden bits (8) {hb[0].v:.1f} {hb[0].ci()}; after {hb[1].v:.1f} {hb[1].ci()}")
    rerun = B.mark_selfhosted_pooled()  # quoted in the caption, not drawn
    print(f"  not drawn: detached-space reader, self-hosted re-runs pooled: {rerun.v:.1f} {rerun.ci()}  n={rerun.n}")
    for mode, (est, cells) in cost.items():
        print(f"  b {MODES[mode]:22s} {est.v:+6.2f} {est.ci(2)}  n={est.n}  ({est.note})")
        for c in cells:
            print(f"      {c[0]:32s} {c[1]:+6.1f}  n={c[2]}")


if __name__ == "__main__":
    main()
