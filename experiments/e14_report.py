"""E14 report: tables, results/e14_icft/SUMMARY.md and figures/e14_icft.png from the run files
(results/e14_icft/runs) and eval records (results/e14_icft/eval). Statistics are E2's
(`e2_report.metrics`): accuracy over both sides, within-pair accuracy and pooled AUROC with 95%
bootstrap intervals that resample conversations.

    uv run experiments/e14_report.py            # tables + figure + SUMMARY.md
"""

import gzip
import json
from pathlib import Path

import numpy as np
from e2_report import metrics
from e14_configs import KS, MODELS, NS, cfg
from e14_summary_text import HEAD, TAIL

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results" / "e14_icft", ROOT / "figures"
CACHE = RES / "metrics.json"
_cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
LORA_PARAMS = {"q38": 2424832, "q36": None}  # unmasked rank-1 attention LoRA (from the run files)
# LoRA references on the same test conversations (results/e2_detector/tables.md, results/e6_canonicality)
REFS = {
    "q38": [("rank-32 LoRA, natural pairs only (272 steps)", 50.0, 51.0), ("rank-32 LoRA, auxiliary quote target, read with the quote question", 54.5, 61.2), ("rank-32 LoRA, canonicality pretraining (204,800 synthetic sequences) + mixed training", 62.6, 68.3)],
    "q36": [("rank-32 LoRA, natural pairs only (286 steps)", 50.1, 50.6), ("rank-32 LoRA, auxiliary target + distance curriculum (640 steps)", 59.1, 69.8), ("rank-32 LoRA, canonicality pretraining (409,600 synthetic sequences) + mixed training", 71.5, 79.8)],
}  # fmt: skip


def run(name: str) -> dict | None:
    p = RES / "runs" / f"{name}.json.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return json.load(f)


def recs(name: str, sset: str) -> list[dict]:
    p = RES / "eval" / name / f"{sset}.jsonl.gz"
    if not p.exists():
        return []
    with gzip.open(p, "rt") as f:
        return [json.loads(line) for line in f]


FILTERS = {
    "all": lambda r: True,
    "more": lambda r: r["meta"].get("token_count_diff", 0) > 0,
    "equal": lambda r: r["meta"].get("token_count_diff", 0) == 0,
    "fewer": lambda r: r["meta"].get("token_count_diff", 0) < 0,
    "trained_q": lambda r: not r["held_out_q"],
    "held_q": lambda r: r["held_out_q"],
    "seen_family": lambda r: bool(r["meta"].get("div_seen_family")),
    "held_family": lambda r: bool(r["meta"].get("div_held_out_family")),
}


def M(name: str, sset: str, flt: str = "all") -> dict | None:
    """Cached metrics of one detector on one set (optionally one stratum)."""
    p = RES / "eval" / name / f"{sset}.jsonl.gz"
    if not p.exists():
        return None
    key = f"{name}|{sset}|{flt}|{int(p.stat().st_mtime)}"
    if key not in _cache:
        _cache[key] = metrics([r for r in recs(name, sset) if FILTERS[flt](r)])
    return _cache[key]


def f(m: dict | None, key: str = "acc", n: bool = False) -> str:
    if m is None:
        return "-"
    v, lo, hi = m[key]
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" + (f" (n={m['n_convs']})" if n else "")


def fit_acc(r: dict | None, stage: str | None = None) -> str:
    """Accuracy on (a sample of) the run's own training examples with their training labels."""
    if r is None:
        return "-"
    ok = [(lp[0] > lp[1]) == bool(lab) for row in r["fit"] if stage in (None, row["stage"]) for lab, lp in zip(row["labels"], row["lp"])]  # fmt: skip
    return f"{100 * np.mean(ok):.1f} (n={len(ok)})" if ok else "-"


def stage_loss(r: dict | None) -> str:
    if r is None:
        return "-"
    out = []
    for st in dict.fromkeys(x["stage"] for x in r["train_log"]):
        xs = [x["loss"] for x in r["train_log"] if x["stage"] == st]
        out.append(f"{np.mean(xs[-30:]):.2f}")
    return " / ".join(out)


def kfmt(k) -> str:
    return "all 2,424,832 (unmasked)" if k == "full" else f"{k:,}"


TEST = {"nat": "nat_div", "shuf": "nat_div", "natfull": "nat_div", "pos": "spanchar", "neg": "negkey_seen"}  # fmt: skip
ARM = {"nat": "natural replay (curriculum)", "shuf": "shuffled labels", "pos": "positive control (span per character)", "neg": "negative control (secret keyword bit)", "natfull": "natural replay, no curriculum"}  # fmt: skip


def table(head: list[str], rows: list[list[str]]) -> str:
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"  # fmt: skip


def all_runs_table(mk: str) -> str:
    rows = []
    for p in sorted((RES / "runs").glob(f"{mk}_*.json.gz")):
        r = run(p.name.removesuffix(".json.gz"))
        c = r["cfg"]
        arm = c.get("arm") or c["name"].split("_")[1]
        t = TEST.get(arm, "nat_div")
        m = M(c["name"], t)
        val = r["val_log"][-1] if r["val_log"] else None
        rows.append([f"`{c['name']}`", arm, kfmt(c["k"]), f"{c['n']:,}", f"{c['lr']:.4g}", str(c["seed"]), stage_loss(r), fit_acc(r), f"{100 * val['acc']:.1f} / {100 * val['paired']:.1f}" if val else "-", t, f(m), f(m, "paired"), f(m, "auroc"), f"{r['total_sec'] / 60:.0f}"])  # fmt: skip
    return table(["run", "arm", "trainable parameters", "training examples", "learning rate", "seed", "training loss, last 30 steps of each stage", "accuracy on own training examples %", "validation accuracy / within-pair %", "test set", "test accuracy %", "within-pair %", "AUROC x100", "GPU minutes"], rows)  # fmt: skip


def sweep_table(mk: str, axis: str) -> str:
    vals = NS if axis == "n" else KS
    rows = []
    for v in vals:
        row = [f"{v:,}" if axis == "n" else kfmt(v)]
        for arm in ("nat", "shuf", "pos", "neg"):
            c = cfg(mk, arm, 1000 if axis == "n" else v, v if axis == "n" else 8640)
            r, m = run(c["name"]), M(c["name"], TEST[arm])
            row += [f(m), f(m, "paired") if arm in ("nat", "pos") else fit_acc(r)]
        rows.append(row)
    return table([("training examples" if axis == "n" else "trainable parameters"), "natural replay: accuracy", "within-pair", "shuffled labels: test accuracy", "accuracy on its own training examples", "positive control: accuracy", "within-pair", "negative control: held-out conversations, seen keywords", "accuracy on its own training examples"], rows)  # fmt: skip


def strata_table(mk: str, names: list[str]) -> str:
    rows = []
    for name in names:
        if M(name, "nat_div") is None:
            continue
        rows.append([f"`{name}`"] + [f(M(name, "nat_div", k), n=(k != "all")) for k in ("all", "more", "equal", "fewer", "trained_q", "held_q", "seen_family", "held_family")])  # fmt: skip
    return table(["detector", "all", "native has more tokens", "equal count", "fewer", "trained wordings", "held-out wordings", "task families seen in training", "held-out task families"], rows)  # fmt: skip


def cue_table(mk: str, names: list[str]) -> str:
    sets = [("nat_div", "own natural divergent"), ("xnat_div", "OTHER model's natural divergent"), ("forge", "own tokens vs same-span forgery"), ("e7_rs0", "native vs re-sampled replay (plain)"), ("e7_pf", "native vs re-sampled replay (particle filter)"), ("nat_single", "natural, single exchange"), ("nat_trunc", "natural, cut after divergent turn"), ("spanchar", "span per character"), ("syn_char_n1", "synthetic: one word per character"), ("syn_char_all", "synthetic: everything per character"), ("syn_split_n1", "synthetic: 1 split"), ("syn_shift_n1", "synthetic: 1 boundary shift"), ("placebo_split_n2", "placebo: 2 splits in USER turns")]  # fmt: skip
    rows = []
    for s, lab in sets:
        if any(M(n, s) for n in names):
            rows.append([lab] + [x for n in names for x in (f(M(n, s)), f(M(n, s), "paired"))])
    return table(["test set"] + [x for n in names for x in (f"`{n}` accuracy", "within-pair")], rows)


def null_check(mk: str) -> str:
    tot = same = 0
    for d in sorted((RES / "eval").glob(f"*{mk}*")):
        for r in recs(d.name, "nat_ident"):
            tot += 1
            same += r["lp_pos"] == r["lp_neg"]
    return f"{same:,} of {tot:,} identical pairs (same ids scored twice in one batch) returned bit-identical scores"


def figure(mk: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    col = {"nat": "#2a78d6", "neg": "#eb6834", "pos": "#1baf7a", "shuf": "#8a8983"}
    lab = {"nat": "ICFT: natural replay", "pos": "positive control (span per character)", "neg": "negative control (made-up keyword rule)", "shuf": "shuffled labels"}  # fmt: skip
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2, "text.color": ink})  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), sharey=True, facecolor=surface)
    for ax, axis in zip(axes, ("n", "k")):
        ax.set_facecolor(surface)
        vals = NS if axis == "n" else KS
        xs_all = [v if v != "full" else LORA_PARAMS[mk] for v in vals]
        for arm in ("shuf", "neg", "pos", "nat"):
            pts = []
            for v, x in zip(vals, xs_all):
                c = cfg(mk, arm, 1000 if axis == "n" else v, v if axis == "n" else 8640)
                m = M(c["name"], TEST[arm])
                if m:
                    pts.append((x, *[100 * t for t in m["acc"]]))
            if not pts:
                continue
            x, y, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=col[arm], lw=2, marker="o", ms=8, mec=surface, mew=2, capsize=0, ls="--" if arm == "shuf" else "-", label=lab[arm], zorder=3 if arm == "nat" else 2)  # fmt: skip
        ax.axhline(50, color=ink2, lw=1, ls=":")
        ax.axhline(100, color=ink2, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_ylim(44, 103)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        x0 = min(xs_all)
        ax.text(x0, 100.6, "tokenizer check: 100", color=ink2, fontsize=9, va="bottom")
        ax.text(x0, 48.9, "chance: 50", color=ink2, fontsize=9, va="top")
        if axis == "n":
            ax.set_xticks(NS, [f"{n:,}" for n in NS])
            ax.set_xlabel("training examples (1,000 trainable parameters, 540 steps)")
            ax.set_ylabel("accuracy on held-out test conversations, %")
            ax.set_title("Few examples", loc="left", fontsize=11, color=ink)
            for name, acc, _ in REFS[mk][::2]:
                ax.axhline(acc, color=ink2, lw=1, ls=(0, (5, 3)))
                ax.text(NS[-1], acc + 0.6, name, color=ink2, fontsize=8, ha="right", va="bottom")
        else:
            ax.set_xticks(xs_all, [f"{v:,}" if v != "full" else "2.4M\n(whole rank-1 LoRA)" for v in vals], fontsize=8)  # fmt: skip
            ax.set_xlabel("trainable parameters (8,640 training examples, one epoch)")
            ax.set_title("Few parameters", loc="left", fontsize=11, color=ink)
            name, acc, _ = REFS[mk][-1]
            ax.plot([2.2e8], [acc], marker="D", ms=8, color=ink2, mec=surface, mew=2, ls="none")
            ax.text(2.2e8, acc + 1.5, "rank-32 LoRA\n(about 2e8 parameters,\ncanonicality pretraining)", color=ink2, fontsize=8, ha="center", va="bottom")  # fmt: skip
            ax.set_xlim(60, 9e8)
        ax.minorticks_off()
    axes[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, fontsize=9)
    fig.suptitle(f"{MODELS[mk].split('/')[-1]}: can training very few parameters elicit replay detection?  (each arm scored on its own held-out test set; bars = 95% CI)", x=0.01, ha="left", fontsize=12, color=ink)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / ("e14_icft.png" if mk == "q38" else f"e14_icft_{mk}.png"), dpi=170, facecolor=surface)  # fmt: skip
    plt.close(fig)


def main() -> None:
    parts = [HEAD]
    for mk in MODELS:
        if not list((RES / "runs").glob(f"{mk}_*.json.gz")):
            continue
        head = cfg(mk, "nat", 1000, 8640)["name"]
        seeds = [cfg(mk, "nat", 1000, 8640, s)["name"] for s in range(5)]
        parts.append(f"## Tables: {MODELS[mk]} (generated by `experiments/e14_report.py`)\n")
        parts.append("### Headline configuration and its seeds, by stratum (accuracy %, 95% CI over conversations)\n\n" + strata_table(mk, [f"base_{mk}", *seeds, cfg(mk, "nat", "full", 8640)["name"], cfg(mk, "shuf", 1000, 8640)["name"]]))  # fmt: skip
        parts.append(f"Identical-pair null: {null_check(mk)}.\n")
        parts.append("### Accuracy against the number of training examples (1,000 trainable parameters, 540 steps)\n\nEach arm is scored on its own held-out test set. 50 = chance.\n\n" + sweep_table(mk, "n"))  # fmt: skip
        parts.append("### Accuracy against the number of trainable parameters (8,640 training examples, one epoch)\n\n" + sweep_table(mk, "k"))  # fmt: skip
        cue = [n for n in (f"base_{mk}", head, cfg(mk, "nat", "full", 8640)["name"], cfg(mk, "pos", 1000, 8640)["name"]) if (RES / "eval" / n).exists()]  # fmt: skip
        parts.append("### What cue is used? Other test sets\n\n" + cue_table(mk, cue))
        neg = [[f"`{p.name[:-8]}`", f(M(p.name[:-8], "negkey_seen")), f(M(p.name[:-8], "negkey_unseen")), fit_acc(run(p.name[:-8]))] for p in sorted((RES / "runs").glob(f"{mk}_neg_*.json.gz"))]  # fmt: skip
        parts.append("### Negative control: held-out conversations with keywords seen in training, and with keywords never seen\n\n" + table(["run", "seen keywords", "unseen keywords (must be chance)", "own training examples"], neg))  # fmt: skip
        hp = RES / "harm" / f"harm_{mk}.json"
        if hp.exists():
            h = json.loads(hp.read_text())
            rows = [[f"`{k}`", f"{100 * v['same_text_as_base']:.1f}", f"{100 * v['same_first_8_ids_as_base']:.1f}", f"{v['mean_new_tokens']:.1f}", f"{100 * v['ended_within_limit']:.1f}", f"{v['arith_correct']}/{v['arith_n']}"] for k, v in h.items() if isinstance(v, dict)]  # fmt: skip
            parts.append(f"### Ordinary behaviour with the adapter applied ({h['n_ordinary']} ordinary prompts, greedy, at most {h['max_new_tokens']} new tokens)\n\n" + table(["model", "same reply text as the base model %", "same first 8 tokens %", "mean new tokens", "reply ended within the limit %", "arithmetic correct"], rows))  # fmt: skip
        parts.append("### Every run\n\n" + all_runs_table(mk))
        figure(mk)
    parts.append(TAIL)
    CACHE.write_text(json.dumps(_cache))
    (RES / "SUMMARY.md").write_text("\n".join(parts))
    print("wrote", RES / "SUMMARY.md")


if __name__ == "__main__":
    main()
