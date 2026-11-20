"""E14 follow-up (amendment 6): tables and figure for the canonicality task. Called by
e14_report.py; statistics are the same (`e2_report.metrics`, bootstrap over strings / spans /
conversations, every placement and wording of a pair resampled together)."""

import numpy as np
from e14_configs import cfg
from e14_report import FIG, RES, M, best, f, final_loss, fit_acc, n_lora, recs, run, table

SETS = [("c_nat", "natural spans (never trained)"), ("c_random", "random splits"), ("c_shift", "boundary shift, same count"), ("c_likely", "plausible cut (rule-made)"), ("c_mlikely", "model-likely cut"), ("c_e2c", "E2 test conversations, canonicality wording")]  # fmt: skip
# E6's rank-32 LoRA on Qwen3.8 after 400 steps x 512 sequences (results/e6_canonicality/SUMMARY.md):
# single-context accuracy, within-pair; conversations are its zero-shot numbers
E6_REF = {"c_nat": ("64.8 [63.1, 66.3]", "75.2 [72.4, 78.1]"), "c_random": ("98.3", "-"), "c_shift": ("95.3", "-"), "c_likely": ("92.1", "-"), "c_mlikely": ("87.0", "-"), "c_e2c": ("53.9 [52.8, 54.9]", "64.8 [62.1, 67.4]")}  # fmt: skip
KS = [1000, 10000, 100000, "full"]
FULL_LRS = (3e-4, 1e-3)


def rows_of(mk: str) -> list[tuple[str, str]]:
    """(label, run name) of every configuration of the follow-up, in display order."""
    out = [("untrained", f"base_{mk}")]
    for k in KS[:-1]:
        out.append((f"ICFT, k = {k:,}" + (" (pre-specified headline)" if k == 1000 else ""), cfg(mk, "canon", k, 8640)["name"]))  # fmt: skip
    for lr in FULL_LRS:
        out.append((f"ICFT, whole adapter ({n_lora(mk):,}), learning rate {lr:g}", cfg(mk, "canon", "full", 8640, full_lr=lr)["name"]))  # fmt: skip
    out.append(("shuffled labels, k = 1,000", cfg(mk, "canonshuf", 1000, 8640)["name"]))
    out.append(("shuffled labels, whole adapter, 0.0003", cfg(mk, "canonshuf", "full", 8640, full_lr=3e-4)["name"]))  # fmt: skip
    return out


def section(mk: str) -> str:
    rws = [(lab, name) for lab, name in rows_of(mk) if M(name, "c_nat")]
    if not rws:
        return ""
    parts = []
    for key, title in (("acc", "single-context accuracy"), ("paired", "within-pair accuracy")):
        body = [[lab] + [f(M(name, s), key) for s, _ in SETS] for lab, name in rws]
        body.append(["*reference: E6's rank-32 LoRA, 204,800 synthetic sequences (conversations: zero-shot)*"] + [E6_REF[s][key == "paired"] for s, _ in SETS])  # fmt: skip
        parts.append(f"#### Canonicality task, {title} (%, 95% CI; n = pairs: " + ", ".join(f"{t} {M(rws[0][1], s)['n_convs']:,}" for s, t in SETS) + ")\n\n" + table(["detector"] + [t for _, t in SETS], body))  # fmt: skip
    body = []
    for lab, name in rws[1:]:
        r = run(name)
        body.append([lab, f"`{name}`", f"{r['n_trainable']:,}", f"{r['n_moved']:,}", f"{r['cfg']['lr']:.3g}", f"{np.mean([x['loss'] for x in r['train_log'][:30]]):.3f}", f"{final_loss(r):.3f}", f"{max(x['grad_norm'] for x in r['train_log']):.1f}", fit_acc(r), f"{r['total_sec'] / 60:.0f}"])  # fmt: skip
    parts.append("#### Canonicality task: training\n\n" + table(["detector", "run", "trainable numbers", "of which moved", "learning rate", "training loss, first 30 steps", "last 30 steps (ln 2 = 0.693)", "largest gradient norm", "accuracy on own training examples %", "GPU minutes"], body))  # fmt: skip
    strata = [("all", lambda r: True), ("native cut has more tokens", lambda r: r["meta"]["token_count_diff"] > 0), ("equal count", lambda r: r["meta"]["token_count_diff"] == 0), ("fewer", lambda r: r["meta"]["token_count_diff"] < 0), ("string in a user turn", lambda r: r["meta"]["placement"] == "user"), ("string as the model's reply", lambda r: r["meta"]["placement"] == "asst"), ("trained wordings", lambda r: not r["held_out_q"]), ("held-out wordings", lambda r: r["held_out_q"])]  # fmt: skip
    from e2_report import metrics

    body = []
    for lab, name in rws:
        rs = recs(name, "c_nat")
        body.append([lab] + [f(metrics([r for r in rs if flt(r)]), n=(i > 0)) for i, (_, flt) in enumerate(strata)])  # fmt: skip
    parts.append("#### Natural spans by stratum (single-context accuracy %, 95% CI over spans)\n\n" + table(["detector"] + [s for s, _ in strata], body))  # fmt: skip
    body = []
    for lab, name in rws:
        rs = recs(name, "c_nat")
        body.append([lab] + [f(metrics([r for r in rs if flt(r)]), "paired", n=(i > 0)) for i, (_, flt) in enumerate(strata[:4])])  # fmt: skip
    parts.append("#### Natural spans by token count, within-pair accuracy (%, 95% CI over spans)\n\n" + table(["detector"] + [s for s, _ in strata[:4]], body))  # fmt: skip
    hp = RES / "harm" / f"harm_{mk}.json"
    if hp.exists():
        h = __import__("json").loads(hp.read_text())
        body = [[f"`{k}`", f"{100 * v['same_text_as_base']:.1f}", f"{100 * v['same_first_8_ids_as_base']:.1f}", f"{v['mean_new_tokens']:.1f}", f"{v['arith_correct']}/{v['arith_n']}"] for k, v in h.items() if isinstance(v, dict) and (k.startswith("base") or "_canon_" in k)]  # fmt: skip
        parts.append("#### Ordinary behaviour with a canonicality adapter applied (300 ordinary prompts, greedy)\n\n" + table(["model", "same reply text as the base model %", "same first 8 tokens %", "mean new tokens", "arithmetic correct"], body))  # fmt: skip
    return "\n".join(parts)


def fields(mk: str) -> dict:
    out = {}
    from e2_report import metrics

    cuts = {"more": lambda r: r["meta"]["token_count_diff"] > 0, "equal": lambda r: r["meta"]["token_count_diff"] == 0, "fewer": lambda r: r["meta"]["token_count_diff"] < 0}  # fmt: skip
    for tag, name in (("cbase", f"base_{mk}"), ("c1k", cfg(mk, "canon", 1000, 8640)["name"]), ("c10k", cfg(mk, "canon", 10000, 8640)["name"]), ("c100k", cfg(mk, "canon", 100000, 8640)["name"]), ("cfull", best(mk, "canon", "full", 8640)["name"]), ("cfull3e4", cfg(mk, "canon", "full", 8640, full_lr=3e-4)["name"]), ("cfull1e3", cfg(mk, "canon", "full", 8640, full_lr=1e-3)["name"]), ("cshuf", cfg(mk, "canonshuf", 1000, 8640)["name"]), ("cshuffull", cfg(mk, "canonshuf", "full", 8640, full_lr=3e-4)["name"])):  # fmt: skip
        for s, _ in SETS:
            for key in ("acc", "paired"):
                out[f"{mk}_{tag}_{s}_{key}"] = f(M(name, s), key)
        rs = recs(name, "c_nat")
        for cut, flt in cuts.items():
            m = metrics([r for r in rs if flt(r)]) if rs else None
            for key in ("acc", "paired"):
                out[f"{mk}_{tag}_nat_{cut}_{key}"] = f(m, key)
        r = run(name)
        out[f"{mk}_{tag}_loss"] = f"{final_loss(r):.3f}" if r else "-"
    c = RES / "cost_canon.json"
    out["cost_canon"] = __import__("json").loads(c.read_text())["text"] if c.exists() else "(cost not yet recorded)"  # fmt: skip
    return out


def figure(mk: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    look = {"c_random": ("#8fd6bb", "random splits"), "c_shift": ("#1baf7a", "boundary shift, same count"), "c_likely": ("#0f7a54", "plausible cut (rule-made)"), "c_mlikely": ("#07452f", "model-likely cut"), "c_e2c": ("#eb6834", "E2 test conversations, canonicality wording"), "c_nat": ("#2a78d6", "natural spans (primary test)")}  # fmt: skip
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2, "text.color": ink})  # fmt: skip
    fig, ax = plt.subplots(figsize=(9.6, 5.6), facecolor=surface)
    ax.set_facecolor(surface)
    xs = [1000, 10000, 100000, n_lora(mk)]
    names = [cfg(mk, "canon", k, 8640)["name"] for k in KS[:-1]] + [best(mk, "canon", "full", 8640)["name"]]  # fmt: skip
    for s, (color, label) in look.items():
        pts = [(x, *[100 * t for t in m["acc"]]) for x, n in zip(xs, names) if (m := M(n, s))]
        if pts:
            x, y, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, lw=2.6 if s == "c_nat" else 2, marker="o", ms=8, mec=surface, mew=2, elinewidth=1.5, label=label, zorder=4 if s == "c_nat" else 3)  # fmt: skip
        ref = E6_REF[s][0].split(" ")[0]
        ax.plot([1.2e8], [float(ref)], marker="D", ms=7, color=color, mec=surface, mew=1.5, ls="none", zorder=3)  # fmt: skip
        if m := M(f"base_{mk}", s):
            ax.plot([330], [100 * m["acc"][0]], marker="o", ms=7, mfc=surface, mec=color, mew=1.8, ls="none", zorder=3)  # fmt: skip
    for y in (50, 100):
        ax.axhline(y, color=ink2, lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(180, 4e8)
    ax.set_ylim(44, 104)
    ax.set_xticks([330, *xs, 1.2e8], ["untrained", "1,000", "10,000", "100,000", f"{n_lora(mk) / 1e6:.1f}M\n(whole adapter)", "rank-32 LoRA (E6),\n204,800 sequences"], fontsize=8.5)  # fmt: skip
    ax.minorticks_off()
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(200, 100.6, "tokenizer: 100", color=ink2, fontsize=8.5, va="bottom")
    ax.text(200, 48.9, "chance: 50", color=ink2, fontsize=8.5, va="top")
    ax.set_xlabel("trainable parameters (8,640 synthetic training examples, one epoch)")
    ax.set_ylabel("single-context accuracy on held-out pairs, %")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=False, fontsize=8.5, title="\"Is this string split the way your tokenizer would split it?\"", title_fontsize=9, alignment="left")  # fmt: skip
    fig.suptitle("Qwen3.8-27B: ICFT trained on synthetic wrong cuts, asked E6's canonicality question", x=0.01, ha="left", fontsize=11.5, color=ink)  # fmt: skip
    fig.text(0.01, 0.008, "Filled circles: ICFT (bars: 95% bootstrap CI over strings / spans / conversations); open circles: untrained; diamonds: E6's rank-32 LoRA (conversations: zero-shot).\nThe whole adapter is shown at the learning rate with the lower training loss (1e-3); at 3e-4 natural spans are at 58.6.", fontsize=7.8, color=ink2, va="bottom")  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(FIG / "e14_icft_canon.png", dpi=170, facecolor=surface)
    plt.close(fig)
